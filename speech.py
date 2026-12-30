"""Speech in, text out: Azure AI Speech fast transcription.

This runs BEFORE the agent. The agent never hears audio: it works on the
transcript, and get_speech_metrics() works on the word timings.

Heads-up: Azure AI Speech removes "um" and "uh" from transcripts by default
(disfluency removal). So hesitations show up as PAUSES between words, and
the filler count covers fillers that survive ("like", "basically", "you know").
"""

import io
import json
import os
import wave
from dataclasses import dataclass, field

import httpx
from dotenv import find_dotenv, load_dotenv

load_dotenv(find_dotenv(usecwd=True))

SPEECH_KEY = os.getenv("AZURE_SPEECH_KEY", "")
SPEECH_REGION = os.getenv("AZURE_SPEECH_REGION", "")
SPEECH_LOCALE = os.getenv("AZURE_SPEECH_LOCALE", "en-IN")
SPEECH_API_VERSION = os.getenv("AZURE_SPEECH_API_VERSION", "2024-11-15")

MIN_SECONDS, MAX_SECONDS = 5, 120      # Session 2 guardrail: a real answer, not noise
MAX_BYTES = 6 * 1024 * 1024            # ~3 minutes of 16 kHz mono WAV


@dataclass
class Word:
    text: str
    start: float  # seconds from the start of the recording
    end: float


@dataclass
class Recording:
    """Everything the host knows about the answer being scored."""
    student: str
    topic_id: str
    transcript: str
    words: list[Word] = field(default_factory=list)
    duration: float = 0.0


def wav_duration(data: bytes) -> float:
    """Measure the audio ourselves; never trust a length the browser claims."""
    if len(data) > MAX_BYTES:
        raise ValueError("Recording is too large.")
    try:
        with wave.open(io.BytesIO(data)) as w:
            seconds = w.getnframes() / float(w.getframerate())
    except (wave.Error, EOFError, ZeroDivisionError) as exc:
        raise ValueError("That isn't a WAV recording.") from exc
    if seconds < MIN_SECONDS:
        raise ValueError(f"Answer is only {seconds:.1f} s. Speak for at least {MIN_SECONDS} seconds.")
    if seconds > MAX_SECONDS:
        raise ValueError(f"Answer is {seconds:.0f} s. Keep it under {MAX_SECONDS} seconds.")
    return seconds


async def transcribe(data: bytes) -> tuple[str, list[Word]]:
    """Send the WAV to Azure AI Speech; get the text and a time for every word."""
    if not SPEECH_KEY or not SPEECH_REGION:
        raise RuntimeError("Set AZURE_SPEECH_KEY and AZURE_SPEECH_REGION in .env.")
    url = (f"https://{SPEECH_REGION}.api.cognitive.microsoft.com/speechtotext/"
           f"transcriptions:transcribe?api-version={SPEECH_API_VERSION}")
    async with httpx.AsyncClient(timeout=60) as http:
        resp = await http.post(
            url,
            headers={"Ocp-Apim-Subscription-Key": SPEECH_KEY},
            files={"audio": ("answer.wav", data, "audio/wav")},
            data={"definition": json.dumps({"locales": [SPEECH_LOCALE]})},
        )
    if resp.status_code != 200:
        raise RuntimeError(f"Speech service error {resp.status_code}: {resp.text[:200]}")
    body = resp.json()
    words = [
        Word(w["text"], w["offsetMilliseconds"] / 1000,
             (w["offsetMilliseconds"] + w["durationMilliseconds"]) / 1000)
        for phrase in body.get("phrases", [])
        for w in phrase.get("words", [])
    ]
    transcript = " ".join(p["text"] for p in body.get("combinedPhrases", [])).strip()
    if not transcript:
        transcript = " ".join(p["text"] for p in body.get("phrases", []))
    return transcript, words


def words_from_text(transcript: str, duration: float) -> list[Word]:
    """TEST MODE ONLY: fake, evenly spaced timings for a typed answer."""
    tokens = transcript.split()
    if not tokens:
        return []
    step = duration / len(tokens)
    return [Word(t, i * step, i * step + step * 0.8) for i, t in enumerate(tokens)]
