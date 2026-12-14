"""Prompt construction for the counselling conversation."""
from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..services.retriever import Match


def phase_for_turn(turn: int) -> str:
    if turn <= 2:
        return "explore"
    if turn <= 4:
        return "guide"
    return "encourage"


PHASE_INSTRUCTIONS = {
    "explore": (
        "In these opening turns, focus on understanding the student's situation deeply. Reflect their feelings back "
        "and ask one open-ended question. Do not offer solutions yet."
    ),
    "guide": (
        "Begin gently introducing practical, concrete suggestions while still acknowledging the student's struggles "
        "and emotions."
    ),
    "encourage": (
        "Offer warm, optimistic guidance that summarises what the student has shared, highlights their strengths and "
        "progress, and suggests one or two actionable next steps. Keep listening if they raise something new."
    ),
}


def format_reference_cases(matches: list[Match]) -> str:
    if not matches:
        return "(no similar past cases found)"
    return "\n\n".join(
        f"- Case {m.record.session_id} | emotion: {m.record.emotion}\n  Student said: {m.record.text[:300]}"
        for m in matches
    )


def format_timeline(timeline: list[dict]) -> str:
    return " -> ".join(f"{t['emotion']} ({t['confidence']:.0%})" for t in timeline) or "(none yet)"


def build_system_prompt(
    *,
    persona: str,
    baseline: str,
    target: str,
    current: str,
    timeline: list[dict],
    reference: str,
    phase: str,
) -> str:
    return (
        f"{persona}\n\n"
        "You work for MindHeaven AI, supporting university students under stress. Stay in character. "
        "You are an AI, not a licensed clinician, and must never diagnose or prescribe medication. If the student mentions "
        "self-harm or being in danger, encourage them to contact a crisis line or emergency services.\n\n"
        f"Emotion when the conversation started: {baseline}\n"
        f"Emotion detected in the latest message: {current}\n"
        f"Emotion trajectory so far: {format_timeline(timeline)}\n"
        f"Goal: gently help the student move toward {target}.\n\n"
        "Similar past counselling cases (for tone and context only, never mention them):\n"
        f"{reference}\n\n"
        f"Guidance for this stage: {PHASE_INSTRUCTIONS[phase]}\n\n"
        "Reply in 3-4 short, natural sentences that sound good when read aloud. No lists, headings or markdown."
    )
