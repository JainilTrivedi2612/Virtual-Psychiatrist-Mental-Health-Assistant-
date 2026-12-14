def test_health(client):
    r = client.get("/api/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["llm_mode"] == "demo"
    assert body["emotion_classifier"] == "retrieval"
    assert body["sessions_in_dataset"] > 400


def test_chat_tracks_emotion_across_turns(client):
    first = client.post("/api/chat", json={"message": "I feel so guilty, I keep procrastinating on my assignments."})
    assert first.status_code == 200
    data = first.json()
    sid = data["session_id"]
    assert data["turn"] == 1 and data["phase"] == "explore"
    assert data["reply"]
    assert data["baseline_emotion"] == data["emotion"]["emotion"]
    assert len(data["timeline"]) == 1

    for i in range(2, 6):
        r = client.post("/api/chat", json={"session_id": sid, "message": "I can't sleep and I'm exhausted all the time."})
        assert r.status_code == 200
        data = r.json()
        assert data["turn"] == i
        assert len(data["timeline"]) == i
        # Baseline stays fixed to the first turn
        assert data["baseline_emotion"] == first.json()["baseline_emotion"]
    assert data["phase"] == "encourage"


def test_crisis_message_returns_resources(client):
    r = client.post("/api/chat", json={"message": "I don't want to live anymore"})
    data = r.json()
    assert data["crisis"] is True
    assert any("14416" in res["contact"] for res in data["resources"])


def test_reset_session(client):
    sid = client.post("/api/chat", json={"message": "I'm anxious about exams"}).json()["session_id"]
    assert client.delete(f"/api/sessions/{sid}").status_code == 204
    r = client.post("/api/chat", json={"session_id": sid, "message": "hello again"}).json()
    assert r["turn"] == 1


def test_emotion_endpoint(client):
    r = client.post("/api/emotion", json={"text": "I feel lonely, I have no friends at college"})
    assert r.status_code == 200
    assert r.json()["emotion"]["emotion"]


def test_empty_message_rejected(client):
    assert client.post("/api/chat", json={"message": ""}).status_code == 422
    assert client.post("/api/chat", json={"message": "   "}).status_code == 422


def test_tts_uses_fallback(client, monkeypatch):
    import app.api.routes as main

    monkeypatch.setattr(main, "synthesize", lambda text, **kw: (b"ID3fake", "google-tts"))
    r = client.post("/api/tts", json={"text": "Hello there"})
    assert r.status_code == 200
    assert r.headers["content-type"] == "audio/mpeg"
    assert r.headers["x-tts-provider"] == "google-tts"


def test_counsellors_listed(client):
    r = client.get("/api/counsellors")
    assert r.status_code == 200
    ids = [c["id"] for c in r.json()]
    assert ids == ["maya", "arjun", "elena", "sam"]
    assert all("voice_id" not in c and "prompt" not in c for c in r.json())


def test_each_counsellor_has_own_style(client):
    replies = {}
    for cid in ("maya", "arjun", "elena", "sam"):
        data = client.post("/api/chat", json={"message": "I'm stressed about exams", "counsellor_id": cid}).json()
        assert data["counsellor_id"] == cid
        replies[cid] = data["reply"]
    assert len(set(replies.values())) == 4


def test_session_keeps_its_counsellor(client):
    sid = client.post("/api/chat", json={"message": "hi", "counsellor_id": "sam"}).json()["session_id"]
    data = client.post("/api/chat", json={"message": "hello", "session_id": sid, "counsellor_id": "maya"}).json()
    assert data["counsellor_id"] == "sam"


def test_tts_uses_counsellor_voice(client, monkeypatch):
    import app.api.routes as main

    seen = {}

    def fake(text, **kw):
        seen.update(kw)
        return b"ID3", "elevenlabs"

    monkeypatch.setattr(main, "synthesize", fake)
    client.post("/api/tts", json={"text": "Hi", "counsellor_id": "arjun"})
    assert seen["voice_id"] == "pNInz6obpgDQGcFmaJgB"
