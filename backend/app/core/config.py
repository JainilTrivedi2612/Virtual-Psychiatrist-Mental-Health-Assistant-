"""Runtime configuration, read from environment variables (and a local .env file)."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:  # python-dotenv is optional
    pass

REPO_ROOT = Path(__file__).resolve().parents[3]


def _bool(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    gemini_api_key: str = field(default_factory=lambda: os.getenv("GEMINI_API_KEY", ""))
    gemini_model: str = field(default_factory=lambda: os.getenv("GEMINI_MODEL", "gemini-2.5-pro"))

    dataset_path: Path = field(
        default_factory=lambda: Path(os.getenv("DATASET_PATH", REPO_ROOT / "data" / "sessions.csv"))
    )
    # Directory holding the fine-tuned RoBERTa weights produced by training/train_emotion_classifier.py
    model_dir: Path = field(
        default_factory=lambda: Path(os.getenv("EMOTION_MODEL_DIR", REPO_ROOT / "models" / "emotion_classifier"))
    )
    # "auto": sentence-transformers if installed, else TF-IDF. "tfidf" forces the lightweight retriever.
    retriever: str = field(default_factory=lambda: os.getenv("RETRIEVER", "auto"))

    elevenlabs_api_key: str = field(default_factory=lambda: os.getenv("ELEVENLABS_API_KEY", ""))
    elevenlabs_model: str = field(default_factory=lambda: os.getenv("ELEVENLABS_MODEL", "eleven_multilingual_v2"))
    tts_enabled: bool = field(default_factory=lambda: _bool("TTS_ENABLED", True))

    cors_origins: list[str] = field(
        default_factory=lambda: [
            o.strip() for o in os.getenv("CORS_ORIGINS", "http://localhost:5173").split(",") if o.strip()
        ]
    )
    max_turns_kept: int = field(default_factory=lambda: int(os.getenv("MAX_TURNS_KEPT", "20")))


settings = Settings()
