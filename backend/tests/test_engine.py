from app.services.classifier import RetrievalEmotionClassifier
from app.services.dataset import load_sessions
from app.core.config import Settings
from app.domain.emotions import TARGET_EMOTION_MAP, target_for
from app.domain.prompts import phase_for_turn
from app.domain.safety import is_crisis


def test_dataset_loads_all_labelled_sessions():
    records = load_sessions(Settings().dataset_path)
    assert len(records) > 400
    assert all(r.text and r.emotion for r in records)


def test_every_dataset_emotion_has_a_target():
    emotions = {r.emotion for r in load_sessions(Settings().dataset_path)}
    assert emotions <= set(TARGET_EMOTION_MAP)


def test_target_defaults_to_relief():
    assert target_for("Anxiety") == "Calmness"
    assert target_for("SomethingElse") == "Relief"


def test_phases():
    assert [phase_for_turn(t) for t in (1, 2, 3, 4, 5, 9)] == [
        "explore", "explore", "guide", "guide", "encourage", "encourage"]


def test_retrieval_classifier_finds_matching_emotion(engine):
    clf = engine.classifier
    assert isinstance(clf, RetrievalEmotionClassifier)
    record = engine.retriever.records[0]
    pred = clf.predict(record.text)
    assert pred.label == record.emotion
    assert 0 < pred.confidence <= 1


def test_crisis_detection():
    assert is_crisis("Sometimes I just want to die")
    assert is_crisis("I've been thinking about killing myself")
    assert not is_crisis("This exam is killing me but I'll manage")
    assert not is_crisis("I'm stressed about deadlines")


def test_retriever_ranks_the_exact_session_first(engine):
    record = engine.retriever.records[42]
    top = engine.retriever.search(record.text, top_k=3)
    assert top[0].record == record
    assert top[0].score >= top[1].score >= top[2].score


def test_every_counsellor_has_a_distinct_voice_and_prompt():
    from app.domain.counsellors import COUNSELLORS

    assert len({c.voice_id for c in COUNSELLORS.values()}) == 4
    assert len({c.prompt for c in COUNSELLORS.values()}) == 4
