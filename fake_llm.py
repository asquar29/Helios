"""A scripted stand-in for the model.

It lets us test the agent's plumbing (tool loop, guardrails, failure recovery)
without an API key, without cost, and without flaky results. It also powers the
offline demo mode. Of course it can't judge real conversation quality. That is
what the evaluation step with the real model is for.
"""
from __future__ import annotations

import copy
import uuid
from typing import Optional

from llm import LLMResponse, ToolUse


def say(text: str, **usage) -> LLMResponse:
    """A final text answer."""
    return LLMResponse(text=text, stop_reason="end_turn", model=usage.get("model", "fake"),
                       input_tokens=usage.get("input_tokens", 100), output_tokens=usage.get("output_tokens", 30),
                       latency_ms=usage.get("latency_ms", 5), raw_content=[{"type": "text", "text": text}])


def use(name: str, **args) -> LLMResponse:
    """The model asking to run a tool."""
    tid = f"toolu_{uuid.uuid4().hex[:8]}"
    return LLMResponse(text="", tool_uses=[ToolUse(tid, name, args)], stop_reason="tool_use", model="fake",
                       input_tokens=120, output_tokens=20, latency_ms=5,
                       raw_content=[{"type": "tool_use", "id": tid, "name": name, "input": args}])


class ScriptedLLM:
    """Returns the scripted steps in order. An Exception in the script is raised instead."""

    def __init__(self, steps: list):
        self.steps = list(steps)
        self.calls: list[dict] = []

    def complete(self, *, system: str, messages: list, tools: Optional[list] = None,
                 model: str = "fake", max_tokens: int = 700) -> LLMResponse:
        self.calls.append({"system": system, "messages": copy.deepcopy(messages), "model": model})
        if not self.steps:
            raise AssertionError("LLM was called more times than the script allows")
        step = self.steps.pop(0)
        if isinstance(step, Exception):
            raise step
        return step
