"""Zodiac - the agent loop.

Perceive -> Decide -> Act -> Check, written by hand in about 15 lines.
In Session 5, LangGraph replaces this loop. Writing it once yourself is
how you understand what LangGraph does for you.
"""

import json
import logging
from pathlib import Path

from pydantic import BaseModel, Field, ValidationError, field_validator

from llm import CHAT_MODEL, get_client
from speech import Recording
from tools import CURRENT, TOOL_SCHEMAS, _topics, run_tool, speech_metrics

log = logging.getLogger("zodiac")
SYSTEM_PROMPT = (Path(__file__).parent / "prompt.txt").read_text()
MAX_STEPS = 6  # guardrail: an agent must always stop


class Scorecard(BaseModel):
    """The output check from Session 2: whatever the model writes, this is what we accept."""
    clarity: int
    structure: int
    confidence: int
    strength: str = Field(max_length=400)
    fix: str = Field(max_length=400)
    better_opening: str = Field(max_length=400)
    fact_checks: list[str] = Field(default_factory=list, max_length=5)
    progress_note: str | None = Field(default=None, max_length=400)
    message: str | None = Field(default=None, max_length=600)

    @field_validator("clarity", "structure", "confidence")
    @classmethod
    def one_to_ten(cls, v: int) -> int:
        return min(10, max(1, int(v)))


def build_messages(rec: Recording) -> list[dict]:
    topic = _topics()[rec.topic_id]
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": (
            f"Topic ({rec.topic_id}): {topic['title']}\n"
            f"What a good answer does: {topic['good_answer']}\n\n"
            f"Transcript of the student's spoken answer:\n\"\"\"\n{rec.transcript}\n\"\"\""
        )},
    ]


async def run_agent(messages: list[dict]) -> tuple[str, list[dict]]:
    """Run the agent on the conversation so far.
    Returns the model's final text and a trace of every tool call (for the UI)."""
    trace: list[dict] = []
    client = get_client()
    for step in range(MAX_STEPS):
        # DECIDE: the model reads everything so far and picks the next step
        response = await client.chat.completions.create(
            model=CHAT_MODEL, messages=messages, tools=TOOL_SCHEMAS
        )
        msg = response.choices[0].message
        messages.append(msg.model_dump(exclude_none=True))

        # CHECK: no tool requested means the scorecard is ready
        if not msg.tool_calls:
            return msg.content or "", trace

        # ACT: run every tool the model asked for, feed the results back
        for call in msg.tool_calls:
            args = json.loads(call.function.arguments or "{}")
            result = await run_tool(call.function.name, args)
            log.info("step %d  %s(%s) -> %s", step, call.function.name, args, str(result)[:200])
            trace.append({"tool": call.function.name, "args": args, "result": result})
            messages.append({
                "role": "tool",
                "tool_call_id": call.id,
                "content": json.dumps(result),
            })

    return '{"error": "Could not finish scoring"}', trace


def parse_scorecard(text: str) -> Scorecard:
    """Accept only a well-formed scorecard (the model sometimes wraps JSON in prose)."""
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end == -1:
        raise ValueError("Zodiac did not return a scorecard.")
    try:
        data = json.loads(text[start:end + 1])
        if "error" in data:
            raise ValueError(data["error"])
        return Scorecard.model_validate(data)
    except (json.JSONDecodeError, ValidationError) as exc:
        raise ValueError("Zodiac returned a scorecard we couldn't read. Try again.") from exc


async def score_recording(rec: Recording) -> dict:
    """The whole job for one answer: agent loop, output check, facts from code."""
    token = CURRENT.set(rec)          # the host fills in what it already knows
    try:
        text, trace = await run_agent(build_messages(rec))
    finally:
        CURRENT.reset(token)
    scorecard = parse_scorecard(text).model_dump()
    metrics = speech_metrics(rec)
    scorecard["filler_words"] = metrics["filler_words"]   # rule 1: counts come from code
    return {"scorecard": scorecard, "metrics": metrics, "trace": trace}
