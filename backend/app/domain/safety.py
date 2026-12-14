"""Crisis detection. If a message suggests risk of self-harm, the bot replies with
helpline information instead of (and before) any generated advice."""
from __future__ import annotations

import re

_PATTERNS = [
    r"\bkill(ing)? myself\b",
    r"\bend(ing)? (my|it all|my life)\b",
    r"\bsuicid(e|al)\b",
    r"\bwant(ed)? to die\b",
    r"\bdon'?t want to (live|be alive|exist)\b",
    r"\bself[- ]?harm\b",
    r"\bhurt(ing)? myself\b",
    r"\bcut(ting)? myself\b",
    r"\bno reason to live\b",
    r"\bbetter off (dead|without me)\b",
    r"\boverdose\b",
]
_RE = re.compile("|".join(_PATTERNS), re.IGNORECASE)

CRISIS_RESOURCES = [
    {"name": "Tele-MANAS (India, 24x7)", "contact": "14416 or 1-800-891-4416"},
    {"name": "KIRAN Mental Health Helpline (India)", "contact": "1800-599-0019"},
    {"name": "988 Suicide & Crisis Lifeline (US)", "contact": "Call or text 988"},
    {"name": "Find a helpline in your country", "contact": "https://findahelpline.com"},
]

CRISIS_MESSAGE = (
    "I'm really glad you told me, and I'm concerned about your safety. You don't have to go through this alone. "
    "Please reach out right now to someone who can help: a crisis line below, a trusted person near you, "
    "or your local emergency number. If you're in immediate danger, please call emergency services. "
    "I'm still here to listen if you'd like to keep talking."
)


def is_crisis(text: str) -> bool:
    return bool(_RE.search(text or ""))
