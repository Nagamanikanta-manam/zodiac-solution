"""Tests that run WITHOUT Azure: a fake model and a fake speech service.

Run:  pytest -q            (add -m "not network" to skip the live Wikipedia test)
These are the seed of Session 9, where GitHub Actions runs them on every push.
"""

import io
import json
import wave

import httpx
import pytest
from fastapi.testclient import TestClient
from openai.types.chat import ChatCompletion

import agent
import app as webapp
import speech
import tools
from speech import Recording, Word

GOOD_CARD = {"clarity": 7, "structure": 6, "confidence": 7, "strength": "Clear opening.",
             "fix": "Add one number.", "better_opening": "I build data tools that save time.",
             "fact_checks": [], "progress_note": None, "message": None, "filler_words": 99}


def completion(content=None, tool_calls=None) -> ChatCompletion:
    msg = {"role": "assistant", "content": content}
    if tool_calls:
        msg["tool_calls"] = [{"id": f"call_{i}", "type": "function",
                              "function": {"name": n, "arguments": json.dumps(a)}}
                             for i, (n, a) in enumerate(tool_calls)]
    return ChatCompletion.model_validate({"id": "x", "object": "chat.completion", "created": 0, "model": "fake",
                                          "choices": [{"index": 0, "finish_reason": "stop", "message": msg}]})


class FakeModel:
    def __init__(self, script):
        self.script, self.calls = list(script), []
        self.chat = self.completions = self

    async def create(self, **kwargs):
        self.calls.append(json.loads(json.dumps(kwargs["messages"], default=str)))
        return self.script.pop(0)


def rec(transcript="I am Priya. I, like, built a dashboard. You know, it basically saved hours for my team every week.",
        student="demo", topic="intro") -> Recording:
    words = [Word(w, i * 0.4, i * 0.4 + 0.3) for i, w in enumerate(transcript.split())]
    if len(words) > 5:  # one 2-second hesitation after the 5th word
        for w in words[5:]:
            w.start += 2.0
            w.end += 2.0
    return Recording(student, topic, transcript, words, words[-1].end if words else 0)


def make_wav(seconds: float) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(16000)
        w.writeframes(b"\x00\x00" * int(16000 * seconds))
    return buf.getvalue()


@pytest.fixture
def fake(monkeypatch):
    def install(script):
        model = FakeModel(script)
        monkeypatch.setattr(agent, "get_client", lambda: model)
        return model
    return install


@pytest.fixture(autouse=True)
def temp_files(tmp_path, monkeypatch):
    monkeypatch.setattr(tools, "ATTEMPTS_FILE", tmp_path / "attempts.json")
    monkeypatch.setattr(tools, "REPORTS_FILE", tmp_path / "reports.json")
    webapp._recent.clear()


# ------------------------------------------------------------- speech metrics
def test_metrics_count_fillers_and_pauses():
    m = tools.speech_metrics(rec())
    assert m["filler_breakdown"] == {"you know": 1, "basically": 1, "like": 1}
    assert m["filler_words"] == 3
    assert m["long_pauses"] == 1 and m["longest_pause_seconds"] == 2.1


def test_like_as_a_verb_is_not_a_filler():
    assert tools.speech_metrics(rec("I like Python and I like solving problems for real users daily."))["filler_words"] == 0


def test_metrics_pace():
    r = rec(" ".join(["word"] * 150))
    r.words = [Word("word", i * 0.4, i * 0.4 + 0.3) for i in range(150)]  # 150 words in ~60 s
    m = tools.speech_metrics(r)
    assert 145 <= m["words_per_minute"] <= 155 and m["pace"] == "comfortable"


# ------------------------------------------------------------------ the loop
async def test_tool_then_scorecard(fake):
    model = fake([completion(tool_calls=[("get_speech_metrics", {})]), completion(json.dumps(GOOD_CARD))])
    out = await agent.score_recording(rec())
    assert out["trace"][0]["tool"] == "get_speech_metrics"
    assert out["trace"][0]["result"]["filler_words"] == 3
    assert out["scorecard"]["filler_words"] == 3            # code overwrote the model's 99
    assert model.calls[1][-1]["role"] == "tool" and model.calls[1][-1]["tool_call_id"] == "call_0"


async def test_scorecard_wrapped_in_prose_is_accepted(fake):
    fake([completion("Here you go:\n" + json.dumps(GOOD_CARD | {"clarity": 14}) + "\nGood luck!")])
    out = await agent.score_recording(rec())
    assert out["scorecard"]["clarity"] == 10                 # clamped to 1-10


async def test_garbage_output_is_refused(fake):
    fake([completion("I think this was pretty good overall.")])
    with pytest.raises(ValueError):
        await agent.score_recording(rec())


async def test_loop_always_stops(fake):
    fake([completion(tool_calls=[("get_speech_metrics", {})]) for _ in range(agent.MAX_STEPS)])
    with pytest.raises(ValueError, match="Could not finish"):
        await agent.score_recording(rec())


async def test_unknown_tool_is_refused(fake):
    fake([completion(tool_calls=[("delete_all_scores", {})]), completion(json.dumps(GOOD_CARD))])
    out = await agent.score_recording(rec())
    assert "Unknown tool" in out["trace"][0]["result"]["error"]


async def test_tools_see_the_current_recording_not_model_input(fake):
    fake([completion(tool_calls=[("get_speech_metrics", {"transcript": "made up"})]),
          completion(json.dumps(GOOD_CARD))])
    out = await agent.score_recording(rec())
    assert "Wrong arguments" in out["trace"][0]["result"]["error"]   # the model can't pass its own transcript


# ------------------------------------------------------------------ the tools
async def test_past_attempts_only_for_the_current_student():
    token = tools.CURRENT.set(rec(student="demo"))
    try:
        mine = await tools.get_past_attempts("intro")
    finally:
        tools.CURRENT.reset(token)
    token = tools.CURRENT.set(rec(student="someone-else"))
    try:
        theirs = await tools.get_past_attempts("intro")
    finally:
        tools.CURRENT.reset(token)
    assert mine["attempts"] == 3 and mine["best_clarity"] == 6
    assert theirs["attempts"] == 0


async def test_past_attempts_rejects_unknown_topic():
    token = tools.CURRENT.set(rec())
    try:
        assert "error" in await tools.get_past_attempts("salary")
    finally:
        tools.CURRENT.reset(token)


@pytest.mark.parametrize("student,ok", [("demo", True), ("new-student", False)])
async def test_report_needs_three_attempts(student, ok):
    token = tools.CURRENT.set(rec(student=student))
    try:
        result = await tools.request_readiness_report("Infosys")
    finally:
        tools.CURRENT.reset(token)
    assert result["ok"] is ok


async def test_company_name_checked_before_any_call():
    assert "error" in await tools.lookup_company("Infosys'); DROP TABLE x;--" * 3)


def test_schemas_match_functions():
    assert {s["function"]["name"] for s in tools.TOOL_SCHEMAS} == set(tools.TOOLS)


def _mock_http(monkeypatch, handler):
    real = httpx.AsyncClient
    monkeypatch.setattr(tools.httpx, "AsyncClient", lambda **kw: real(transport=httpx.MockTransport(handler), **kw))


async def test_lookup_rate_limited_gives_clear_error(monkeypatch):
    tools._company_cache.clear()
    _mock_http(monkeypatch, lambda req: httpx.Response(429, text="slow down"))
    assert "not responding" in (await tools.lookup_company("Infosys"))["error"]


async def test_lookup_is_cached_and_sends_contact(monkeypatch):
    tools._company_cache.clear()
    seen = []

    def handler(req):
        seen.append(req.headers["user-agent"])
        if req.url.path.endswith("api.php"):
            return httpx.Response(200, json=["Infosys", ["Infosys"], [""], [""]])
        return httpx.Response(200, json={"title": "Infosys", "description": "IT company", "extract": "Founded in 1981."})
    _mock_http(monkeypatch, handler)
    first = await tools.lookup_company("Infosys")
    second = await tools.lookup_company("infosys")
    assert first == second and "1981" in first["summary"]
    assert len(seen) == 2 and "@" in seen[0]          # 2 HTTP calls total, then served from cache


@pytest.mark.network
async def test_lookup_company_live():
    tools._company_cache.clear()
    result = await tools.lookup_company("Infosys")
    if "error" in result:
        pytest.skip("Wikipedia not reachable")
    assert result["found"] and "1981" in result["summary"]


# ------------------------------------------------------------- the web app
def test_short_recording_refused_before_any_ai():
    client = TestClient(webapp.app)
    res = client.post("/api/score", headers={"X-Student-Id": "demo"},
                      files={"audio": ("a.wav", make_wav(3), "audio/wav")}, data={"topic_id": "intro"})
    assert res.status_code == 400 and "at least 5 seconds" in res.json()["detail"]


def test_not_a_wav_refused():
    client = TestClient(webapp.app)
    res = client.post("/api/score", headers={"X-Student-Id": "demo"},
                      files={"audio": ("a.wav", b"hello", "audio/wav")}, data={"topic_id": "intro"})
    assert res.status_code == 400


def test_unknown_topic_and_bad_student_refused():
    client = TestClient(webapp.app)
    files = {"audio": ("a.wav", make_wav(8), "audio/wav")}
    assert client.post("/api/score", headers={"X-Student-Id": "demo"}, files=files,
                       data={"topic_id": "anything"}).status_code == 400
    assert client.post("/api/score", headers={"X-Student-Id": "x"}, files=files,
                       data={"topic_id": "intro"}).status_code == 400


def test_full_audio_path_saves_attempt(fake, monkeypatch):
    r = rec()

    async def fake_transcribe(data):
        return r.transcript, r.words
    monkeypatch.setattr(speech, "transcribe", fake_transcribe)
    fake([completion(tool_calls=[("get_speech_metrics", {})]), completion(json.dumps(GOOD_CARD))])
    client = TestClient(webapp.app)
    res = client.post("/api/score", headers={"X-Student-Id": "demo"},
                      files={"audio": ("a.wav", make_wav(8), "audio/wav")}, data={"topic_id": "intro"})
    assert res.status_code == 200, res.text
    body = res.json()
    assert body["scorecard"]["filler_words"] == 3 and body["trace"][0]["tool"] == "get_speech_metrics"
    saved = json.loads(tools.ATTEMPTS_FILE.read_text())
    assert saved[0]["student"] == "demo" and saved[0]["clarity"] == 7


def test_typed_test_mode(fake):
    fake([completion(json.dumps(GOOD_CARD))])
    client = TestClient(webapp.app)
    res = client.post("/api/score-text", headers={"X-Student-Id": "demo"},
                      json={"topic_id": "pitch", "transcript": "My startup helps farmers sell directly to cities.",
                            "duration_seconds": 30})
    assert res.status_code == 200 and res.json()["metrics"]["long_pauses"] == 0


def test_rate_limit(fake):
    client = TestClient(webapp.app)
    fake([completion(json.dumps(GOOD_CARD)) for _ in range(webapp.RATE_LIMIT)])
    body = {"topic_id": "pitch", "transcript": "My startup helps farmers sell directly to cities.", "duration_seconds": 30}
    codes = [client.post("/api/score-text", headers={"X-Student-Id": "demo"}, json=body).status_code
             for _ in range(webapp.RATE_LIMIT + 1)]
    assert codes[-1] == 429 and codes[0] == 200


def test_page_and_topics():
    client = TestClient(webapp.app)
    assert client.get("/").status_code == 200
    assert [t["id"] for t in client.get("/api/topics").json()] == ["intro", "why_company", "project", "teamwork", "pitch"]
