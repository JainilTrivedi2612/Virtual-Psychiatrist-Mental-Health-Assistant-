"""Application factory: wires configuration, services and routes together."""
from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from .api.routes import router
from .core.config import REPO_ROOT, Settings, settings as default_settings
from .services.classifier import build_classifier
from .services.conversation import ConversationEngine
from .services.dataset import load_sessions
from .services.llm import build_responder
from .services.retriever import SessionRetriever

logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"))
log = logging.getLogger("mindheaven")


def build_engine(cfg: Settings) -> ConversationEngine:
    """Load the dataset once and build every model-backed service."""
    records = load_sessions(cfg.dataset_path)
    retriever = SessionRetriever(records, backend=cfg.retriever)
    classifier = build_classifier(cfg.model_dir, retriever)
    responder = build_responder(cfg.gemini_api_key, cfg.gemini_model)
    log.info(
        "Loaded %d sessions | retriever=%s | classifier=%s | llm=%s",
        len(records), retriever.backend, type(classifier).__name__, responder.mode,
    )
    return ConversationEngine(classifier, retriever, responder, max_turns_kept=cfg.max_turns_kept)


def create_app(cfg: Settings = default_settings, engine: ConversationEngine | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if app.state.engine is None:  # tests inject a pre-built engine
            app.state.engine = build_engine(cfg)
        yield

    app = FastAPI(title="MindHeaven AI API", version="1.0.0", lifespan=lifespan)
    app.state.engine = engine
    app.state.settings = cfg
    app.add_middleware(
        CORSMiddleware,
        allow_origins=cfg.cors_origins,
        allow_methods=["*"],
        allow_headers=["*"],
        expose_headers=["X-TTS-Provider"],
    )
    app.include_router(router)

    # Serve the built React app from the same origin when present (used by the Docker image).
    dist = Path(os.getenv("FRONTEND_DIST", REPO_ROOT / "frontend" / "dist"))
    if dist.is_dir():
        app.mount("/", StaticFiles(directory=dist, html=True), name="frontend")
    return app


app = create_app()
