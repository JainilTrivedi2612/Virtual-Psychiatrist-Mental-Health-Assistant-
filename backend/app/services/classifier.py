"""Emotion classification for each student message.

Primary: the fine-tuned RoBERTa classifier from training/train_emotion_classifier.py
(weights in EMOTION_MODEL_DIR/model.pth, label order in EMOTION_MODEL_DIR/labels.json).

Fallback (no weights / no torch installed): a similarity-weighted vote over the
nearest labelled sessions, so the app still works end to end on a laptop.
"""
from __future__ import annotations

import json
import logging
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from .retriever import SessionRetriever

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class EmotionPrediction:
    label: str
    confidence: float
    top: list[tuple[str, float]]
    source: str  # "roberta" | "retrieval"


class RobertaEmotionClassifier:
    """Serves the fine-tuned RoBERTa model saved by training/train_emotion_classifier.py.

    model_dir holds model.pth (state_dict), labels.json (label order) and, when saved by the
    training script, config.json + tokenizer files, which makes loading fully offline.
    """

    def __init__(self, model_dir: Path, base_model: str = "roberta-base", max_length: int = 128):
        import torch
        from transformers import AutoTokenizer, RobertaConfig

        from .emotion_model import EmotionClassifier

        self._torch = torch
        self.max_length = max_length
        self.labels: list[str] = json.loads((model_dir / "labels.json").read_text())
        config_src = str(model_dir) if (model_dir / "config.json").exists() else base_model
        tokenizer_src = str(model_dir) if (model_dir / "tokenizer_config.json").exists() else base_model

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_src)
        self.model = EmotionClassifier(len(self.labels), config=RobertaConfig.from_pretrained(config_src), pretrained=False)
        state = torch.load(model_dir / "model.pth", map_location=self.device, weights_only=True)
        self.model.load_state_dict(state)
        self.model.to(self.device).eval()

    def predict(self, text: str, top_k: int = 3) -> EmotionPrediction:
        torch = self._torch
        enc = self.tokenizer([text], padding=True, truncation=True, max_length=self.max_length, return_tensors="pt")
        with torch.no_grad():
            logits = self.model(enc["input_ids"].to(self.device), enc["attention_mask"].to(self.device))
            probs = torch.softmax(logits, dim=-1)[0].cpu().tolist()
        ranked = sorted(zip(self.labels, probs), key=lambda x: x[1], reverse=True)[:top_k]
        return EmotionPrediction(ranked[0][0], ranked[0][1], ranked, "roberta")


class RetrievalEmotionClassifier:
    def __init__(self, retriever: SessionRetriever, k: int = 7):
        self.retriever = retriever
        self.k = k

    def predict(self, text: str, top_k: int = 3) -> EmotionPrediction:
        matches = self.retriever.search(text, top_k=self.k)
        votes: dict[str, float] = defaultdict(float)
        for m in matches:
            votes[m.record.emotion] += max(m.score, 0.0) + 1e-6
        total = sum(votes.values()) or 1.0
        ranked = sorted(((e, v / total) for e, v in votes.items()), key=lambda x: x[1], reverse=True)[:top_k]
        if not ranked:
            return EmotionPrediction("Unknown", 0.0, [], "retrieval")
        return EmotionPrediction(ranked[0][0], ranked[0][1], ranked, "retrieval")


def build_classifier(model_dir: Path, retriever: SessionRetriever):
    if (model_dir / "model.pth").exists() and (model_dir / "labels.json").exists():
        try:
            clf = RobertaEmotionClassifier(model_dir)
            log.info("Loaded fine-tuned RoBERTa emotion classifier from %s", model_dir)
            return clf
        except Exception:
            log.exception("Could not load RoBERTa classifier; falling back to retrieval classifier")
    else:
        log.info("No RoBERTa weights in %s; using retrieval-based emotion classifier", model_dir)
    return RetrievalEmotionClassifier(retriever)
