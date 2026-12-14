"""LLM access through LangChain + Google Gemini, with an offline demo responder."""
from __future__ import annotations

import logging
from typing import Protocol

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage

log = logging.getLogger(__name__)


class Responder(Protocol):
    mode: str

    def reply(self, system_prompt: str, history: list[BaseMessage], user_message: str, *, phase: str,
              current_emotion: str, target: str, counsellor: str = "maya") -> str: ...


class GeminiResponder:
    mode = "gemini"

    def __init__(self, api_key: str, model: str):
        from langchain_google_genai import ChatGoogleGenerativeAI

        self.model_name = model
        self.llm = ChatGoogleGenerativeAI(model=model, google_api_key=api_key, temperature=0.7)

    def reply(self, system_prompt, history, user_message, **_):
        messages = [SystemMessage(content=system_prompt), *history, HumanMessage(content=user_message)]
        result = self.llm.invoke(messages)
        content = result.content
        if isinstance(content, list):  # some models return content parts
            content = "".join(p.get("text", "") if isinstance(p, dict) else str(p) for p in content)
        return str(content).strip()


class DemoResponder:
    """Used when GEMINI_API_KEY is not set so the full UI can still be demonstrated.
    Each counsellor keeps their own voice and approach."""

    mode = "demo"

    TEMPLATES = {
        "maya": {
            "explore": "It sounds like {f} has been taking up a lot of space in your mind. When that feeling shows up, what's the thought that usually comes with it?",
            "guide": "Let's test that thought for a moment. What evidence do you have for it, and what evidence goes against it? Often our mind picks the most frightening version of the story.",
            "encourage": "You've done good work today noticing your thoughts instead of just believing them. This week, try writing down one worrying thought a day and a more balanced alternative next to it. That's how we move toward {t}.",
        },
        "arjun": {
            "explore": "Thank you for sharing that. Let's pause for a second. Where do you feel this {f} in your body right now, maybe your chest, your shoulders, or your stomach?",
            "guide": "Let's try something small together. Breathe in for four counts, hold for four, and breathe out for six. Do that three times, slowly. Notice what shifts, even a little.",
            "encourage": "You've been really present with yourself today. Whenever things feel heavy, come back to the breath and to this moment. Step by step, you'll find your way to {t}.",
        },
        "elena": {
            "explore": "I'm really glad you told me. Feeling {f} can be exhausting. How have your sleep and energy been over the last couple of weeks?",
            "guide": "Our mood and our body are closely linked. A steady sleep and wake time, some daylight in the morning and regular meals can make a real difference. Which of these feels most manageable to start with?",
            "encourage": "You're taking your wellbeing seriously, and that matters. Be patient with yourself while you build these routines, and if this low feeling stays for weeks, please see a doctor or your campus counsellor in person. Healing toward {t} takes time.",
        },
        "sam": {
            "explore": "Ugh, that sounds really tough, honestly. Feeling {f} is way more common in college than people admit. What's been the hardest part for you?",
            "guide": "Okay, here's something that helped a lot of people I know. Pick one tiny thing this week, like texting one person or showing up to one club meeting. Small wins add up. Which one feels doable?",
            "encourage": "Seriously, you've been really open today and that takes guts. Keep taking those small steps, and don't hesitate to come back and talk. You're closer to {t} than you think.",
        },
    }

    def reply(self, system_prompt, history, user_message, *, phase, current_emotion, target, counsellor="maya"):
        feeling = current_emotion.lower() if current_emotion and current_emotion != "Unknown" else "all of this"
        templates = self.TEMPLATES.get(counsellor, self.TEMPLATES["maya"])
        return templates[phase].format(f=feeling, t=target.lower())


def build_responder(api_key: str, model: str) -> Responder:
    if api_key:
        try:
            return GeminiResponder(api_key, model)
        except Exception:
            log.exception("Could not initialise Gemini; falling back to demo responder")
    else:
        log.warning("GEMINI_API_KEY not set: running with the offline demo responder")
    return DemoResponder()
