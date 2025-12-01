"""LangChain + Gemini integration: the exact messages sent to the model, per counsellor and phase."""
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from app.services.classifier import RetrievalEmotionClassifier
from app.services.conversation import ConversationEngine
from app.services.llm import DemoResponder, GeminiResponder, build_responder


class RecordingChatModel:
    """Stands in for ChatGoogleGenerativeAI.invoke and records what LangChain would send."""

    def __init__(self, content="I hear you. What feels heaviest right now?"):
        self.calls = []
        self.content = content

    def invoke(self, messages):
        self.calls.append(messages)
        return AIMessage(content=self.content)


def gemini_with(model) -> GeminiResponder:
    r = GeminiResponder.__new__(GeminiResponder)
    r.model_name = "gemini-2.5-pro"
    r.llm = model
    return r


def test_build_responder_uses_gemini_when_key_present():
    r = build_responder("fake-key", "gemini-2.5-pro")
    assert isinstance(r, GeminiResponder)
    assert r.llm.model.endswith("gemini-2.5-pro")


def test_build_responder_falls_back_to_demo_without_key():
    assert isinstance(build_responder("", "gemini-2.5-pro"), DemoResponder)


def test_gemini_message_layout():
    model = RecordingChatModel()
    history = [HumanMessage(content="hi"), AIMessage(content="hello")]
    out = gemini_with(model).reply("SYSTEM", history, "I feel low", phase="explore", current_emotion="Sadness", target="Hope")
    assert out == "I hear you. What feels heaviest right now?"
    sent = model.calls[0]
    assert isinstance(sent[0], SystemMessage) and sent[0].content == "SYSTEM"
    assert sent[1:3] == history
    assert isinstance(sent[-1], HumanMessage) and sent[-1].content == "I feel low"


def test_gemini_content_parts_are_joined():
    model = RecordingChatModel(content=[{"type": "text", "text": "Part one. "}, {"type": "text", "text": "Part two."}])
    assert gemini_with(model).reply("S", [], "x", phase="guide", current_emotion="Stress", target="Resilience") == "Part one. Part two."


def make_engine(engine, model):
    return ConversationEngine(RetrievalEmotionClassifier(engine.retriever), engine.retriever, gemini_with(model))


def test_engine_prompt_carries_persona_emotions_and_phase(engine):
    model = RecordingChatModel()
    eng = make_engine(engine, model)
    first = eng.respond(None, "I keep procrastinating and feel so guilty about my assignments", "arjun")
    system = model.calls[0][0].content
    assert "Arjun Mehta" in system and "mindfulness" in system.lower()
    assert f"Emotion when the conversation started: {first.baseline}" in system
    assert f"move toward {first.target}" in system
    assert "Similar past counselling cases" in system and "Case " in system
    assert "Do not offer solutions yet" in system  # explore phase

    for _ in range(2):
        eng.respond(first.session_id, "I still can't focus", "arjun")
    system3 = model.calls[2][0].content
    assert "practical" in system3  # guide phase
    # history grows: system + 4 previous messages + new user message
    assert len(model.calls[2]) == 1 + 4 + 1


def test_crisis_message_never_reaches_llm(engine):
    model = RecordingChatModel()
    result = make_engine(engine, model).respond(None, "I want to end my life", "sam")
    assert result.crisis and not model.calls
    assert "14416" in str(result.resources)


def test_history_window_is_bounded(engine):
    model = RecordingChatModel()
    eng = ConversationEngine(RetrievalEmotionClassifier(engine.retriever), engine.retriever, gemini_with(model), max_turns_kept=2)
    sid = None
    for i in range(6):
        sid = eng.respond(sid, f"message {i} about stress", "maya").session_id
    assert len(model.calls[-1]) == 1 + 4 + 1  # only the last 2 turns are sent
