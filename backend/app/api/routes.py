"""HTTP routes. Handlers stay thin: validate input, call the conversation engine or a service,
map the result to a response schema."""
from __future__ import annotations

import logging

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import Response
from starlette.concurrency import run_in_threadpool

from ..core.config import Settings
from ..domain.counsellors import COUNSELLORS, get_counsellor
from ..services.classifier import RobertaEmotionClassifier
from ..services.conversation import ConversationEngine
from ..services.tts import TTSError, synthesize
from .schemas import (
    ChatRequest,
    ChatResponse,
    CounsellorOut,
    EmotionRequest,
    EmotionResponse,
    EmotionScore,
    HealthResponse,
    TTSRequest,
)

log = logging.getLogger(__name__)
router = APIRouter(prefix="/api")


def _engine(request: Request) -> ConversationEngine:
    return request.app.state.engine


def _settings(request: Request) -> Settings:
    return request.app.state.settings


@router.get("/health", response_model=HealthResponse)
def health(request: Request):
    e, cfg = _engine(request), _settings(request)
    tts = "disabled"
    if cfg.tts_enabled:
        tts = "elevenlabs" if cfg.elevenlabs_api_key else "google-tts"
    return HealthResponse(
        status="ok",
        llm_mode=e.responder.mode,
        llm_model=cfg.gemini_model if e.responder.mode == "gemini" else None,
        emotion_classifier="roberta" if isinstance(e.classifier, RobertaEmotionClassifier) else "retrieval",
        retriever=e.retriever.backend,
        tts_provider=tts,
        sessions_in_dataset=len(e.retriever.records),
    )


@router.get("/counsellors", response_model=list[CounsellorOut])
def counsellors():
    return [c.public() for c in COUNSELLORS.values()]


@router.post("/chat", response_model=ChatResponse)
async def chat(body: ChatRequest, request: Request):
    message = body.message.strip()
    if not message:
        raise HTTPException(422, "Message is empty")
    try:
        r = await run_in_threadpool(_engine(request).respond, body.session_id, message, body.counsellor_id)
    except Exception as exc:
        log.exception("Chat turn failed")
        raise HTTPException(502, "The assistant could not respond right now. Please try again.") from exc
    return ChatResponse(
        session_id=r.session_id,
        reply=r.reply,
        turn=r.turn,
        phase=r.phase,
        emotion=EmotionScore(emotion=r.emotion.label, confidence=r.emotion.confidence),
        top_emotions=[EmotionScore(emotion=e, confidence=c) for e, c in r.emotion.top],
        emotion_source=r.emotion.source,
        baseline_emotion=r.baseline,
        target_emotion=r.target,
        timeline=r.timeline,
        crisis=r.crisis,
        resources=r.resources,
        mode=r.mode,
        counsellor_id=r.counsellor,
    )


@router.delete("/sessions/{session_id}", status_code=204)
def reset_session(session_id: str, request: Request):
    _engine(request).reset(session_id)
    return Response(status_code=204)


@router.post("/emotion", response_model=EmotionResponse)
async def classify(body: EmotionRequest, request: Request):
    p = await run_in_threadpool(_engine(request).classifier.predict, body.text)
    return EmotionResponse(
        emotion=EmotionScore(emotion=p.label, confidence=p.confidence),
        top_emotions=[EmotionScore(emotion=e, confidence=c) for e, c in p.top],
        source=p.source,
    )


@router.post("/tts")
async def tts(body: TTSRequest, request: Request):
    cfg = _settings(request)
    if not cfg.tts_enabled:
        raise HTTPException(503, "Text-to-speech is disabled")
    persona = get_counsellor(body.counsellor_id)
    try:
        audio, provider = await run_in_threadpool(
            synthesize,
            body.text,
            elevenlabs_api_key=cfg.elevenlabs_api_key,
            voice_id=persona.voice_id,
            model_id=cfg.elevenlabs_model,
            gtts_tld=persona.gtts_tld,
        )
    except TTSError as exc:
        raise HTTPException(503, str(exc)) from exc
    return Response(content=audio, media_type="audio/mpeg", headers={"X-TTS-Provider": provider})
