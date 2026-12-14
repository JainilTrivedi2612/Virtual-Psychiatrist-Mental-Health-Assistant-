"""Emotion vocabulary shared by the classifier, the tracker and the prompt builder."""

# Maps the emotion a student arrives with to the state the conversation tries to guide them toward.
TARGET_EMOTION_MAP: dict[str, str] = {
    "Guilt": "Self-Forgiveness",
    "Exhaustion": "Restoration",
    "Overthinking": "Clarity",
    "Apathy": "Motivation",
    "Shame": "Self-Acceptance",
    "Isolation": "Reconnection",
    "Self-Doubt": "Confidence",
    "Regret": "Hope",
    "Stress": "Resilience",
    "Resentment": "Understanding",
    "Anxiety": "Calmness",
    "Heartbreak": "Healing",
    "Frustration": "Patience",
    "Loneliness": "Connection",
    "Nervousness": "Preparedness",
    "Pressure": "Confidence",
    "Hopelessness": "Purpose",
    "Overwhelm": "Clarity",
    "Worry": "Reassurance",
    "Hesitation": "Clarity",
    "Uncertainty": "Trust",
    "Sadness": "Hope",
    "Insecurity": "Self-Worth",
    "Disappointment": "Resilience",
    "Resistance": "Openness",
    "Confusion": "Understanding",
    "Comparison": "Self-Appreciation",
    "Discouragement": "Determination",
    "Doubt": "Conviction",
    "Burnout": "Clarity",
    "Hurt": "Forgiveness",
}

DEFAULT_TARGET = "Relief"


def target_for(emotion: str) -> str:
    return TARGET_EMOTION_MAP.get(emotion, DEFAULT_TARGET)
