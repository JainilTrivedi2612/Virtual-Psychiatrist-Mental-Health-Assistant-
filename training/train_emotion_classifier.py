"""Fine-tune RoBERTa to recognise a student's emotion from what they write.

Pipeline
  1. Load labelled student messages (data/sessions.csv: student_first_dialogue -> student_emotion_before).
  2. Augment: one synonym and one back-translated copy per message, plus extra synonym, back-translation
     and contextual (BERT) copies for rare classes (< 10 examples), so every label has enough signal.
  3. Hold out a stratified test split (10%) that is never trained on.
  4. K-fold cross-validation on the rest, with class-weighted cross-entropy, AdamW and early stopping.
  5. Train the final model (early stopping on a validation slice, never on the test set), then evaluate
     once on the held-out test set.
  6. Save model.pth, labels.json, config.json, tokenizer files and metrics.json to the output folder.
     The backend loads that folder directly (backend/app/services/classifier.py), offline.

Usage (from the repository root, a GPU is strongly recommended):
  pip install -r training/requirements.txt
  python training/train_emotion_classifier.py
  python training/train_emotion_classifier.py --no-augment --folds 0 --epochs 3   # quick run
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import KFold, StratifiedKFold, train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.class_weight import compute_class_weight
from torch.optim import AdamW
from torch.utils.data import DataLoader, TensorDataset
from transformers import AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "backend"))
from app.services.emotion_model import EmotionClassifier  # noqa: E402  (same network the API serves)


# --------------------------------------------------------------------------- data
def load_dataset(csv_path: Path, limit: int | None = None) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    df = df.dropna(subset=["student_emotion_before", "student_first_dialogue"])
    df = df[df["student_first_dialogue"].map(lambda t: isinstance(t, str) and t.strip() != "")]
    df = df.rename(columns={"student_first_dialogue": "text", "student_emotion_before": "emotion"})
    if limit:
        df = df.head(limit)
    return df[["text", "emotion"]].reset_index(drop=True)


def build_augmenters(device: str):
    import nlpaug.augmenter.word as naw
    import nltk

    for pkg in ("wordnet", "omw-1.4", "averaged_perceptron_tagger_eng"):
        nltk.download(pkg, quiet=True)
    return {
        "synonym": naw.SynonymAug(aug_src="wordnet"),
        "back_translation": naw.BackTranslationAug(device=device),
        "contextual": naw.ContextualWordEmbsAug(model_path="bert-base-uncased", action="substitute", device=device),
    }


def _augment_once(augmenter, text: str) -> str:
    try:
        out = augmenter.augment(text)
        return out[0] if isinstance(out, (list, tuple)) and out else (out or text)
    except Exception as exc:  # augmentation is best effort
        print(f"  augmentation failed ({exc}); keeping original")
        return text


def augment(df: pd.DataFrame, augmenters: dict, rare_threshold: int = 10) -> pd.DataFrame:
    counts = Counter(df["label"])
    rows: list[tuple[str, int]] = []
    for text, label in zip(df["text"], df["label"]):
        rows.append((text, label))
        rows.append((_augment_once(augmenters["synonym"], text), label))
        rows.append((_augment_once(augmenters["back_translation"], text), label))
        if counts[label] < rare_threshold:  # oversample rare classes
            for _ in range(2):
                rows.append((_augment_once(augmenters["synonym"], text), label))
                rows.append((_augment_once(augmenters["back_translation"], text), label))
            rows.append((_augment_once(augmenters["contextual"], text), label))
    return pd.DataFrame(rows, columns=["text", "label"])


# --------------------------------------------------------------------------- training
def make_loader(tokenizer, texts, labels, batch_size: int, max_length: int, shuffle: bool) -> DataLoader:
    enc = tokenizer(list(texts), padding=True, truncation=True, max_length=max_length, return_tensors="pt")
    ds = TensorDataset(enc["input_ids"], enc["attention_mask"], torch.tensor(list(labels)))
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle)


def train_and_evaluate(model, train_loader, val_loader, class_weights, device, epochs: int, lr: float, patience: int = 3):
    """Train with early stopping on validation loss; restore the best weights before returning."""
    optimizer = AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    loss_fn = nn.CrossEntropyLoss(weight=torch.tensor(class_weights, dtype=torch.float, device=device))
    best_loss, best_state, bad_epochs = float("inf"), None, 0
    val_true: list[int] = []
    val_pred: list[int] = []

    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        for input_ids, mask, labels in train_loader:
            input_ids, mask, labels = input_ids.to(device), mask.to(device), labels.to(device)
            optimizer.zero_grad()
            loss = loss_fn(model(input_ids, mask), labels)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()

        model.eval()
        val_loss, preds, truth = 0.0, [], []
        with torch.no_grad():
            for input_ids, mask, labels in val_loader:
                input_ids, mask, labels = input_ids.to(device), mask.to(device), labels.to(device)
                logits = model(input_ids, mask)
                val_loss += loss_fn(logits, labels).item()
                preds.extend(logits.argmax(dim=1).cpu().tolist())
                truth.extend(labels.cpu().tolist())
        train_loss /= max(1, len(train_loader))
        val_loss /= max(1, len(val_loader))
        print(f"  epoch {epoch + 1}/{epochs}  train_loss={train_loss:.4f}  val_loss={val_loss:.4f}  "
              f"val_acc={accuracy_score(truth, preds):.4f}")

        if val_loss < best_loss:
            best_loss, bad_epochs = val_loss, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            val_true, val_pred = truth, preds
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                print("  early stopping")
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    return val_true, val_pred


def predict(model, loader, device) -> tuple[list[int], list[int]]:
    model.eval()
    truth, preds = [], []
    with torch.no_grad():
        for input_ids, mask, labels in loader:
            preds.extend(model(input_ids.to(device), mask.to(device)).argmax(dim=1).cpu().tolist())
            truth.extend(labels.tolist())
    return truth, preds


def summarize(name: str, truth, preds, class_names) -> dict:
    present = np.unique(np.concatenate([truth, preds])) if len(truth) else np.array([], dtype=int)
    acc = accuracy_score(truth, preds)
    macro_f1 = f1_score(truth, preds, average="macro", labels=present)
    print(f"\n{name}: accuracy={acc:.4f}  macro_f1={macro_f1:.4f}")
    print(confusion_matrix(truth, preds, labels=present))
    print(classification_report(truth, preds, labels=present, target_names=[class_names[i] for i in present], zero_division=0))
    return {"accuracy": round(float(acc), 4), "macro_f1": round(float(macro_f1), 4), "support": int(len(truth))}


def save_artifacts(model, tokenizer, class_names, out_dir: Path, metrics: dict) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out_dir / "model.pth")
    (out_dir / "labels.json").write_text(json.dumps([str(c) for c in class_names], indent=2))
    model.roberta.config.save_pretrained(out_dir)
    tokenizer.save_pretrained(out_dir)
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"\nSaved model, labels, config, tokenizer and metrics to {out_dir}")


# --------------------------------------------------------------------------- entry point
def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--csv", type=Path, default=REPO_ROOT / "data" / "sessions.csv")
    p.add_argument("--out", type=Path, default=REPO_ROOT / "models" / "emotion_classifier")
    p.add_argument("--base-model", default="roberta-base", help="Hugging Face id or local folder")
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--max-length", type=int, default=128)
    p.add_argument("--patience", type=int, default=3, help="early-stopping patience in epochs")
    p.add_argument("--folds", type=int, default=5, help="0 skips cross-validation")
    p.add_argument("--test-size", type=float, default=0.1)
    p.add_argument("--no-augment", action="store_true")
    p.add_argument("--limit", type=int, default=None, help="use only the first N rows (smoke tests)")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args(argv)


def main(argv=None) -> dict:
    args = parse_args(argv)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    started = time.time()

    df = load_dataset(args.csv, args.limit)
    le = LabelEncoder()
    df["label"] = le.fit_transform(df["emotion"])
    class_names = list(le.classes_)
    print(f"{len(df)} labelled messages, {len(class_names)} emotions")

    data = df[["text", "label"]] if args.no_augment else augment(df, build_augmenters(device.type))
    print(f"Training pool after augmentation: {len(data)}")

    train_val, test = train_test_split(data, test_size=args.test_size, stratify=data["label"], random_state=args.seed)
    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    weights = compute_class_weight("balanced", classes=np.arange(len(class_names)), y=train_val["label"]) \
        if set(train_val["label"]) == set(range(len(class_names))) else np.ones(len(class_names))

    metrics: dict = {"base_model": args.base_model, "labels": len(class_names), "augmented": not args.no_augment}

    if args.folds and args.folds > 1:
        min_class = train_val["label"].value_counts().min()
        splitter = StratifiedKFold(args.folds, shuffle=True, random_state=args.seed) if min_class >= args.folds \
            else KFold(args.folds, shuffle=True, random_state=args.seed)
        all_true, all_pred = [], []
        for fold, (tr, va) in enumerate(splitter.split(train_val, train_val["label"])):
            print(f"\nFold {fold + 1}/{args.folds}")
            tr_df, va_df = train_val.iloc[tr], train_val.iloc[va]
            model = EmotionClassifier(len(class_names), base_model=args.base_model).to(device)
            t, p = train_and_evaluate(
                model,
                make_loader(tokenizer, tr_df["text"], tr_df["label"], args.batch_size, args.max_length, True),
                make_loader(tokenizer, va_df["text"], va_df["label"], args.batch_size, args.max_length, False),
                weights, device, args.epochs, args.lr, args.patience,
            )
            all_true += t
            all_pred += p
        metrics["cross_validation"] = summarize("Cross-validation", np.array(all_true), np.array(all_pred), class_names)

    # Final model: early stopping uses a validation slice of the training data, never the test set,
    # so the held-out test score is an unbiased estimate.
    print("\nTraining final model")
    fit, val = train_test_split(train_val, test_size=0.1, stratify=train_val["label"], random_state=args.seed)
    model = EmotionClassifier(len(class_names), base_model=args.base_model).to(device)
    train_and_evaluate(
        model,
        make_loader(tokenizer, fit["text"], fit["label"], args.batch_size, args.max_length, True),
        make_loader(tokenizer, val["text"], val["label"], args.batch_size, args.max_length, False),
        weights, device, args.epochs, args.lr, args.patience,
    )
    t, p = predict(model, make_loader(tokenizer, test["text"], test["label"], args.batch_size, args.max_length, False), device)
    metrics["held_out_test"] = summarize("Held-out test", np.array(t), np.array(p), class_names)
    metrics["minutes"] = round((time.time() - started) / 60, 1)
    save_artifacts(model, tokenizer, class_names, args.out, metrics)
    return metrics


if __name__ == "__main__":
    main()
