from __future__ import annotations

from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=4000)
    session_id: str | None = Field(default=None, max_length=64)
    counsellor_id: str | None = Field(default=None, max_length=32)


class EmotionScore(BaseModel):
    emotion: str
    confidence: float


class TimelinePoint(BaseModel):
    turn: int
    emotion: str
    confidence: float


class Resource(BaseModel):
    name: str
    contact: str


class ChatResponse(BaseModel):
    session_id: str
    reply: str
    turn: int
    phase: str
    emotion: EmotionScore
    top_emotions: list[EmotionScore]
    emotion_source: str
    baseline_emotion: str
    target_emotion: str
    timeline: list[TimelinePoint]
    crisis: bool
    resources: list[Resource]
    mode: str
    counsellor_id: str


class EmotionRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=4000)


class EmotionResponse(BaseModel):
    emotion: EmotionScore
    top_emotions: list[EmotionScore]
    source: str


class TTSRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=4000)
    counsellor_id: str | None = Field(default=None, max_length=32)


class CounsellorOut(BaseModel):
    id: str
    name: str
    title: str
    specialty: str
    approach: str
    style: str
    best_for: list[str]
    greeting: str


class HealthResponse(BaseModel):
    status: str
    llm_mode: str
    llm_model: str | None
    emotion_classifier: str
    retriever: str
    tts_provider: str
    sessions_in_dataset: int
