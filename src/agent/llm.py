"""
Model clients. GeminiModel calls the Interactions API of the official
google-genai SDK; ScriptedModel replays fixed turns for offline tests.
"""
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

KEY_FILE = Path.home() / ".config/scamline/env"

# USD per million tokens (input, cached input, output including thinking), paid tier, read from
# https://ai.google.dev/gemini-api/docs/pricing on 22 Dec 2026. 3.8 Flash doubles on 1 Jan 2027.
PRICES = {
    "gemini-3.8-flash": (0.75, 0.075, 3.75),
    "gemini-3.5-flash-lite": (0.30, 0.03, 2.50),
    "gemini-helium": (1.50, 0.075, 7.50),
    "scripted": (0.0, 0.0, 0.0),
    "claude-code-subagent": (0.0, 0.0, 0.0),   # runs on a Claude plan, which has no per-call price
}


class QuotaExhausted(RuntimeError):
    """The API refused more calls after every retry."""


@dataclass
class Turn:
    steps: list[dict]                       # raw model steps, resent unchanged next turn
    calls: list[dict]                       # [{"id", "name", "arguments"}]
    text: str = ""
    usage: dict[str, int] = field(default_factory=dict)
    waited_s: float = 0.0                   # time spent backing off, excluded from latency


def cost_usd(model: str, usage: dict[str, int]) -> float:
    price_in, price_cached, price_out = PRICES[model]
    cached = usage.get("cached", 0)
    return ((usage.get("input", 0) - cached) * price_in + cached * price_cached
            + (usage.get("output", 0) + usage.get("thought", 0)) * price_out) / 1e6


def load_key() -> str:
    """Read GEMINI_API_KEY from the environment or the user's key file. Never logged."""
    key = os.getenv("GEMINI_API_KEY")
    if not key and KEY_FILE.exists():
        for line in KEY_FILE.read_text().splitlines():
            name, _, value = line.strip().removeprefix("export ").partition("=")
            if name.strip() == "GEMINI_API_KEY":
                key = value.strip().strip("'\"")
    if not key:
        raise RuntimeError(f"GEMINI_API_KEY is not set and {KEY_FILE} does not provide it")
    return key


class GeminiModel:
    def __init__(self, name: str = "gemini-3.8-flash", thinking: str = "medium", max_output_tokens: int = 8000,
                 client: Any = None, attempts: int = 6):
        if client is None:
            from google import genai
            client = genai.Client(api_key=load_key())
        self.name, self.thinking, self.max_output_tokens = name, thinking, max_output_tokens
        self.client, self.attempts = client, attempts

    def turn(self, system: str, history: list[dict], tools: list[dict], only: str | None = None) -> Turn:
        """One stateless call. `only` forces a call to the named tool."""
        choice = {"allowed_tools": {"mode": "any", "tools": [only]}} if only else "auto"
        waited = 0.0
        for attempt in range(self.attempts):
            try:
                res = self.client.interactions.create(
                    model=self.name, system_instruction=system, input=history, tools=tools, store=False, timeout=120,
                    generation_config={"thinking_level": self.thinking, "tool_choice": choice,
                                       "max_output_tokens": self.max_output_tokens})
                break
            except Exception as e:
                code = getattr(e, "status_code", None)
                if code not in (408, 429, 500, 502, 503, 504) and "Connection" not in type(e).__name__ \
                        and "Timeout" not in type(e).__name__:
                    raise
                if attempt == self.attempts - 1:
                    if code == 429:
                        raise QuotaExhausted(str(e)[:300]) from e
                    raise
                pause = min(60, 4 * 2 ** attempt)
                time.sleep(pause)
                waited += pause
        steps = [s.model_dump(mode="json", exclude_none=True, by_alias=True) for s in res.steps or []]
        u = res.usage
        usage = {} if u is None else {"input": u.total_input_tokens or 0, "cached": u.total_cached_tokens or 0,
                                      "output": u.total_output_tokens or 0, "thought": u.total_thought_tokens or 0}
        calls = [{"id": s["id"], "name": s["name"], "arguments": s.get("arguments") or {}}
                 for s in steps if s.get("type") == "function_call"]
        text = "".join(c.get("text", "") for s in steps if s.get("type") == "model_output" for c in s.get("content") or [])
        return Turn(steps, calls, text, usage, waited)


class ScriptedModel:
    """Replays a list of turns. Each turn is a list of (tool, arguments), or a callable given the history."""
    name = "scripted"

    def __init__(self, turns: list):
        self.turns, self.i, self.forced = turns, 0, []

    def turn(self, system, history, tools, only=None) -> Turn:
        self.forced.append(only)
        plan = self.turns[min(self.i, len(self.turns) - 1)]
        plan = plan(history) if callable(plan) else plan
        self.i += 1
        if isinstance(plan, str):
            return Turn([{"type": "model_output", "content": [{"type": "text", "text": plan}]}], [], plan)
        calls = [{"id": f"c{self.i}-{n}", "name": name, "arguments": args} for n, (name, args) in enumerate(plan)]
        return Turn([{"type": "function_call", **c} for c in calls], calls, usage={"input": 100, "output": 20})
