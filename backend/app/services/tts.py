"""Text-to-speech: ElevenLabs when an API key is configured, otherwise Google TTS (gTTS)."""
from __future__ import annotations

import io
import logging

import httpx

log = logging.getLogger(__name__)

MAX_TTS_CHARS = 2500


class TTSError(RuntimeError):
    pass


def synthesize(text: str, *, elevenlabs_api_key: str, voice_id: str, model_id: str, gtts_tld: str = "co.in") -> tuple[bytes, str]:
    """Return (mp3_bytes, provider_name)."""
    text = text.strip()[:MAX_TTS_CHARS]
    if not text:
        raise TTSError("Nothing to synthesize")

    if elevenlabs_api_key:
        try:
            resp = httpx.post(
                f"https://api.elevenlabs.io/v1/text-to-speech/{voice_id}",
                headers={"xi-api-key": elevenlabs_api_key, "accept": "audio/mpeg"},
                json={"text": text, "model_id": model_id,
                      "voice_settings": {"stability": 0.5, "similarity_boost": 0.75}},
                timeout=30,
            )
            resp.raise_for_status()
            return resp.content, "elevenlabs"
        except Exception as exc:
            log.warning("ElevenLabs TTS failed (%s); falling back to Google TTS", exc)

    try:
        from gtts import gTTS

        buf = io.BytesIO()
        gTTS(text=text, lang="en", tld=gtts_tld).write_to_fp(buf)
        return buf.getvalue(), "google-tts"
    except Exception as exc:
        raise TTSError(f"Text-to-speech unavailable: {exc}") from exc
