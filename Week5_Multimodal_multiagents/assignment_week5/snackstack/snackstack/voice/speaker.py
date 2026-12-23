"""OpenAI text-to-speech played through the default speaker."""

from __future__ import annotations

import io

import sounddevice as sd
import soundfile as sf

from snackstack.config import openai_client
from snackstack.logger import setup_logger

logger = setup_logger(__name__)

TTS_MODEL = "tts-1"
TTS_VOICE = "alloy"


def speak(text: str) -> None:
    """Synthesize ``text`` and block until playback finishes."""
    if not text.strip():
        return
    # Request WAV (not mp3) so soundfile can decode it in memory.
    response = openai_client.audio.speech.create(
        model=TTS_MODEL, voice=TTS_VOICE, input=text, response_format="wav"
    )
    data, samplerate = sf.read(io.BytesIO(response.content))
    try:
        sd.play(data, samplerate)
        sd.wait()
    except Exception:
        logger.exception("Audio playback failed")
