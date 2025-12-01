"""Loads the labelled counselling-session dataset used for retrieval and as classifier fallback."""
from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class SessionRecord:
    session_id: str
    emotion: str
    text: str


def load_sessions(path: Path) -> list[SessionRecord]:
    records: list[SessionRecord] = []
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            text = (row.get("student_first_dialogue") or "").strip()
            emotion = (row.get("student_emotion_before") or "").strip()
            if text and emotion:
                records.append(SessionRecord(str(row.get("session_id", "")), emotion, text))
    return records
