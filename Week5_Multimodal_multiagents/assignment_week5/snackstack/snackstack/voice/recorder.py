"""Microphone recording + Whisper speech-to-text."""

from __future__ import annotations

import io
import os

import sounddevice as sd
import soundfile as sf

from snackstack.config import openai_client
from snackstack.logger import setup_logger

logger = setup_logger(__name__)

SAMPLE_RATE = 16_000
RECORD_SECONDS = float(os.getenv("SNACKSTACK_RECORD_SECONDS", "5"))


def record(seconds: float = RECORD_SECONDS, samplerate: int = SAMPLE_RATE) -> io.BytesIO:
    """Record mono audio from the default mic and return it as an in-memory WAV."""
    audio = sd.rec(int(seconds * samplerate), samplerate=samplerate, channels=1, dtype="int16")
    sd.wait()
    buffer = io.BytesIO()
    sf.write(buffer, audio, samplerate, format="WAV", subtype="PCM_16")
    buffer.seek(0)
    buffer.name = "input.wav"  # the OpenAI SDK uses the name to detect the format
    return buffer


def transcribe(wav: io.BytesIO) -> str:
    result = openai_client.audio.transcriptions.create(model="whisper-1", file=wav)
    return result.text.strip()


def listen(seconds: float = RECORD_SECONDS) -> str:
    """Press Enter, speak for ``seconds``, get the transcript back."""
    input(f"[Press Enter and speak for {seconds:g}s] ")
    print("Listening...")
    text = transcribe(record(seconds))
    print(f"You (transcribed): {text}")
    logger.info("Transcribed: %r", text)
    return text
