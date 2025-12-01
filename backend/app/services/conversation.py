"""Conversation engine: per-session memory, per-turn emotion tracking, RAG, safety and LLM reply."""
from __future__ import annotations

import threading
import time
import uuid
from dataclasses import dataclass, field

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage

from ..domain import prompts
from .classifier import EmotionPrediction
from ..domain.counsellors import get_counsellor
from ..domain.emotions import target_for
from .retriever import SessionRetriever
from ..domain.safety import CRISIS_MESSAGE, CRISIS_RESOURCES, is_crisis


@dataclass
class Session:
    id: str
    counsellor: str = "maya"
    history: list[BaseMessage] = field(default_factory=list)  # LangChain message memory
    timeline: list[dict] = field(default_factory=list)
    baseline: str = "Unknown"
    target: str = "Relief"
    reference: str = ""
    turn: int = 0
    updated_at: float = field(default_factory=time.time)


@dataclass
class TurnResult:
    session_id: str
    reply: str
    turn: int
    phase: str
    emotion: EmotionPrediction
    baseline: str
    target: str
    timeline: list[dict]
    crisis: bool
    resources: list[dict]
    mode: str
    counsellor: str = "maya"


class ConversationEngine:
    def __init__(self, classifier, retriever: SessionRetriever, responder, max_turns_kept: int = 20,
                 session_ttl_seconds: int = 6 * 3600):
        self.classifier = classifier
        self.retriever = retriever
        self.responder = responder
        self.max_messages = max_turns_kept * 2
        self.ttl = session_ttl_seconds
        self._sessions: dict[str, Session] = {}
        self._lock = threading.Lock()

    # -- session management -------------------------------------------------
    def get_or_create(self, session_id: str | None, counsellor: str | None = None) -> Session:
        with self._lock:
            self._evict_expired()
            if session_id and session_id in self._sessions:
                return self._sessions[session_id]
            sid = session_id or uuid.uuid4().hex
            session = Session(id=sid, counsellor=get_counsellor(counsellor).id)
            self._sessions[sid] = session
            return session

    def get(self, session_id: str) -> Session | None:
        return self._sessions.get(session_id)

    def reset(self, session_id: str) -> bool:
        with self._lock:
            return self._sessions.pop(session_id, None) is not None

    def _evict_expired(self) -> None:
        cutoff = time.time() - self.ttl
        for sid in [s for s, v in self._sessions.items() if v.updated_at < cutoff]:
            del self._sessions[sid]

    # -- a single turn ----------------------------------------------------------
    def respond(self, session_id: str | None, message: str, counsellor: str | None = None) -> TurnResult:
        session = self.get_or_create(session_id, counsellor)
        persona = get_counsellor(session.counsellor)
        session.turn += 1
        session.updated_at = time.time()

        emotion = self.classifier.predict(message)
        session.timeline.append(
            {"turn": session.turn, "emotion": emotion.label, "confidence": round(emotion.confidence, 4)}
        )

        if session.turn == 1:
            session.baseline = emotion.label
            session.target = target_for(emotion.label)
            session.reference = prompts.format_reference_cases(self.retriever.search(message, top_k=5))

        phase = prompts.phase_for_turn(session.turn)
        crisis = is_crisis(message)

        if crisis:
            reply = CRISIS_MESSAGE
        else:
            system_prompt = prompts.build_system_prompt(
                persona=persona.prompt,
                baseline=session.baseline,
                target=session.target,
                current=emotion.label,
                timeline=session.timeline,
                reference=session.reference,
                phase=phase,
            )
            reply = self.responder.reply(
                system_prompt,
                session.history[-self.max_messages:],
                message,
                phase=phase,
                current_emotion=emotion.label,
                target=session.target,
                counsellor=persona.id,
            )

        session.history.extend([HumanMessage(content=message), AIMessage(content=reply)])

        return TurnResult(
            session_id=session.id,
            reply=reply,
            turn=session.turn,
            phase=phase,
            emotion=emotion,
            baseline=session.baseline,
            target=session.target,
            timeline=list(session.timeline),
            crisis=crisis,
            resources=CRISIS_RESOURCES if crisis else [],
            mode=self.responder.mode,
            counsellor=persona.id,
        )
