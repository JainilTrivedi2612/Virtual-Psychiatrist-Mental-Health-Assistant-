"""ElevenLabs first, Google TTS fallback."""
import pytest

import app.services.tts as tts


class FakeResponse:
    def __init__(self, ok=True):
        self.ok = ok
        self.content = b"ELEVEN-MP3"

    def raise_for_status(self):
        if not self.ok:
            raise RuntimeError("401 Unauthorized")


class FakeGTTS:
    calls = []

    def __init__(self, text, lang, tld):
        FakeGTTS.calls.append((text, lang, tld))

    def write_to_fp(self, fp):
        fp.write(b"GOOGLE-MP3")


@pytest.fixture(autouse=True)
def fake_gtts(monkeypatch):
    import gtts

    FakeGTTS.calls = []
    monkeypatch.setattr(gtts, "gTTS", FakeGTTS)


def test_elevenlabs_used_when_key_present(monkeypatch):
    seen = {}

    def post(url, headers, json, timeout):
        seen.update(url=url, headers=headers, json=json)
        return FakeResponse()

    monkeypatch.setattr(tts.httpx, "post", post)
    audio, provider = tts.synthesize("Hello", elevenlabs_api_key="k", voice_id="VOICE1", model_id="eleven_multilingual_v2")
    assert (audio, provider) == (b"ELEVEN-MP3", "elevenlabs")
    assert seen["url"].endswith("/v1/text-to-speech/VOICE1")
    assert seen["headers"]["xi-api-key"] == "k"
    assert seen["json"]["model_id"] == "eleven_multilingual_v2"
    assert not FakeGTTS.calls


def test_falls_back_to_google_tts_when_elevenlabs_fails(monkeypatch):
    monkeypatch.setattr(tts.httpx, "post", lambda *a, **k: FakeResponse(ok=False))
    audio, provider = tts.synthesize("Hello", elevenlabs_api_key="bad", voice_id="v", model_id="m", gtts_tld="co.uk")
    assert (audio, provider) == (b"GOOGLE-MP3", "google-tts")
    assert FakeGTTS.calls == [("Hello", "en", "co.uk")]


def test_google_tts_without_elevenlabs_key(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("ElevenLabs must not be called without a key")

    monkeypatch.setattr(tts.httpx, "post", boom)
    assert tts.synthesize("Hi", elevenlabs_api_key="", voice_id="v", model_id="m")[1] == "google-tts"


def test_long_text_is_truncated(monkeypatch):
    tts.synthesize("a" * 5000, elevenlabs_api_key="", voice_id="v", model_id="m")
    assert len(FakeGTTS.calls[0][0]) == tts.MAX_TTS_CHARS


def test_empty_text_rejected():
    with pytest.raises(tts.TTSError):
        tts.synthesize("   ", elevenlabs_api_key="", voice_id="v", model_id="m")
