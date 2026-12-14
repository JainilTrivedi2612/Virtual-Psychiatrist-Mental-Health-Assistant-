"""Train -> save -> serve, through the real training script, the RoBERTa inference class and the API.

Uses a tiny offline RoBERTa so it runs on CPU in seconds. Skipped when torch isn't installed
(CI runs it in the `ml` job with requirements-ml.txt)."""
import csv
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from fastapi.testclient import TestClient  # noqa: E402

from app.core.config import REPO_ROOT, Settings  # noqa: E402
from app.main import build_engine, create_app  # noqa: E402
from app.services.classifier import RobertaEmotionClassifier, build_classifier  # noqa: E402

from .tiny_roberta import build_tiny_roberta  # noqa: E402

sys.path.insert(0, str(REPO_ROOT / "training"))
import train_emotion_classifier as trainer  # noqa: E402

EMOTIONS = {
    "Loneliness": [
        "I feel so lonely at college, nobody talks to me",
        "I have no friends here and I eat alone every day",
        "Everyone has their group and I am always alone",
        "I miss home and I feel completely isolated and lonely",
    ],
    "Anxiety": [
        "My exams are next week and my heart keeps racing",
        "I panic every time I think about the test results",
        "I can't stop worrying that I will fail the exam",
        "My chest gets tight and I feel anxious before class",
    ],
    "Exhaustion": [
        "I am so tired, I can't sleep and I wake up exhausted",
        "I have no energy left, I sleep four hours a night",
        "I feel drained and worn out from working all night",
        "I am exhausted all the time and can't get out of bed",
    ],
}


@pytest.fixture(scope="module")
def trained_model(tmp_path_factory):
    root = tmp_path_factory.mktemp("roberta")
    rows = [(text, emotion) for emotion, texts in EMOTIONS.items() for text in texts * 4]  # 16 per class
    csv_path = root / "train.csv"
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["session_id", "student_emotion_before", "student_first_dialogue"])
        w.writerows((i, e, t) for i, (t, e) in enumerate(rows))
    base = build_tiny_roberta(root / "tiny-base", [t for t, _ in rows])
    out = root / "emotion_classifier"
    metrics = trainer.main([
        "--csv", str(csv_path), "--out", str(out), "--base-model", str(base), "--no-augment",
        "--folds", "2", "--epochs", "40", "--patience", "40", "--lr", "1e-3", "--batch-size", "8", "--test-size", "0.25",
    ])
    return out, metrics


def test_training_writes_everything_the_api_needs(trained_model):
    out, metrics = trained_model
    for name in ("model.pth", "labels.json", "config.json", "tokenizer_config.json", "metrics.json"):
        assert (out / name).exists(), name
    assert metrics["labels"] == 3
    assert "cross_validation" in metrics and "held_out_test" in metrics
    # the tiny model memorises this toy set; proves the loop actually learns
    assert metrics["held_out_test"]["accuracy"] >= 0.9


def test_inference_class_loads_offline_and_predicts(trained_model):
    out, _ = trained_model
    clf = RobertaEmotionClassifier(Path(out))
    assert sorted(clf.labels) == sorted(EMOTIONS)
    pred = clf.predict("I feel so lonely at college, nobody talks to me")
    assert pred.source == "roberta"
    assert pred.label == "Loneliness"
    assert abs(sum(c for _, c in clf.predict("hello", top_k=3).top) - 1.0) < 1e-4


def test_api_serves_roberta_and_tracks_emotion_per_turn(trained_model, monkeypatch):
    out, _ = trained_model
    monkeypatch.setenv("EMOTION_MODEL_DIR", str(out))
    cfg = Settings()
    engine = build_engine(cfg)
    assert isinstance(engine.classifier, RobertaEmotionClassifier)
    with TestClient(create_app(cfg, engine=engine)) as client:
        assert client.get("/api/health").json()["emotion_classifier"] == "roberta"
        first = client.post("/api/chat", json={"message": "My exams are next week and my heart keeps racing"}).json()
        assert first["emotion_source"] == "roberta"
        assert first["baseline_emotion"] == "Anxiety" and first["target_emotion"] == "Calmness"
        second = client.post("/api/chat", json={"session_id": first["session_id"],
                                                "message": "I am exhausted all the time and can't get out of bed"}).json()
        assert [p["emotion"] for p in second["timeline"]] == ["Anxiety", "Exhaustion"]
        assert second["baseline_emotion"] == "Anxiety"


def test_broken_weights_fall_back_to_retrieval(tmp_path, engine):
    (tmp_path / "model.pth").write_bytes(b"not a model")
    (tmp_path / "labels.json").write_text('["A"]')
    clf = build_classifier(tmp_path, engine.retriever)
    assert type(clf).__name__ == "RetrievalEmotionClassifier"
