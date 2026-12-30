"""Zodiac - the web app.

Run:  uvicorn app:app --reload --port 8000
Then open http://localhost:8000 in your browser (Chrome or Edge for recording).
In Docker the container already listens on all interfaces (UVICORN_HOST=0.0.0.0).
"""

import logging
import re
import time
from collections import defaultdict, deque
from pathlib import Path

from fastapi import FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.staticfiles import StaticFiles
from openai import APIError
from pydantic import BaseModel, Field

import speech
from agent import score_recording
from speech import Recording
from tools import _topics, save_attempt

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
app = FastAPI(title="Zodiac")

RATE_LIMIT, RATE_WINDOW = 10, 300          # Session 2 guardrail: 10 scorings per 5 minutes
_recent: dict[str, deque] = defaultdict(deque)


def check_student(student_id: str | None) -> str:
    """Who is asking. NOT real sign-in yet: Session 6 replaces this with identity."""
    sid = (student_id or "").strip().lower()
    if not re.fullmatch(r"[a-z0-9-]{3,32}", sid):
        raise HTTPException(400, "Enter a student id: 3-32 letters, digits or dashes.")
    hits = _recent[sid]
    now = time.time()
    while hits and now - hits[0] > RATE_WINDOW:
        hits.popleft()
    if len(hits) >= RATE_LIMIT:
        raise HTTPException(429, "Too many attempts. Take a breath and try again in a few minutes.")
    hits.append(now)
    return sid


def check_topic(topic_id: str) -> str:
    if topic_id not in _topics():
        raise HTTPException(400, "Pick one of the listed topics.")
    return topic_id


async def score(rec: Recording) -> dict:
    try:
        result = await score_recording(rec)
    except APIError as exc:
        raise HTTPException(502, f"Model error: {exc.message}") from exc
    except ValueError as exc:  # unreadable scorecard
        raise HTTPException(502, str(exc)) from exc
    except NotImplementedError as exc:  # starter code before TODO 2
        raise HTTPException(501, str(exc)) from exc
    except RuntimeError as exc:  # missing settings in .env
        raise HTTPException(500, str(exc)) from exc
    save_attempt(rec, result["scorecard"], result["metrics"])
    return {"transcript": rec.transcript, **result}


@app.get("/api/topics")
async def topics():
    return [{"id": t["id"], "title": t["title"]} for t in _topics().values()]


@app.post("/api/score")
async def score_audio(
    audio: UploadFile = File(...),
    topic_id: str = Form(...),
    x_student_id: str | None = Header(default=None),
):
    student = check_student(x_student_id)
    check_topic(topic_id)
    data = await audio.read()
    try:
        duration = speech.wav_duration(data)           # real-audio check, measured by us
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    try:
        transcript, words = await speech.transcribe(data)
    except RuntimeError as exc:
        raise HTTPException(502, str(exc)) from exc
    finally:
        del data                                         # privacy: the recording is never stored
    if len(transcript.split()) < 10:
        raise HTTPException(400, "We couldn't hear enough words. Speak a little louder and longer.")
    return await score(Recording(student, topic_id, transcript, words, duration))


class TypedAnswer(BaseModel):
    topic_id: str
    transcript: str = Field(min_length=20, max_length=3000)
    duration_seconds: float = Field(ge=speech.MIN_SECONDS, le=speech.MAX_SECONDS)


@app.post("/api/score-text")
async def score_text(body: TypedAnswer, x_student_id: str | None = Header(default=None)):
    """TEST MODE: a typed answer with a claimed duration (no microphone, no Speech)."""
    student = check_student(x_student_id)
    check_topic(body.topic_id)
    words = speech.words_from_text(body.transcript, body.duration_seconds)
    return await score(Recording(student, body.topic_id, body.transcript, words, body.duration_seconds))


@app.get("/api/health")
async def health():
    return {"ok": True}


app.mount("/", StaticFiles(directory=Path(__file__).parent / "static", html=True), name="static")
