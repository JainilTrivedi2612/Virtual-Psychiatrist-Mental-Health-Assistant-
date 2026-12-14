import os

os.environ["GEMINI_API_KEY"] = ""
os.environ["ELEVENLABS_API_KEY"] = ""
os.environ["RETRIEVER"] = "tfidf"
os.environ["EMOTION_MODEL_DIR"] = "/nonexistent"
os.environ.setdefault("HF_HUB_OFFLINE", "1")  # tests never download models

import pytest
from fastapi.testclient import TestClient

from app.core.config import Settings
from app.main import build_engine, create_app


@pytest.fixture(scope="session")
def engine():
    return build_engine(Settings())


@pytest.fixture()
def client(engine):
    app = create_app(Settings(), engine=engine)
    with TestClient(app) as c:
        yield c
