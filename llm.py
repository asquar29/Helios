"""A thin wrapper around the Claude API.

Why wrap it at all? Three reasons:
1. The agent only knows our small LLMResponse type, so swapping models or
   vendors later (we benchmark alternatives in step 7) touches one file.
2. Every call is timed and priced here, which feeds the cost and latency report.
3. Any API problem becomes one exception, LLMError, so the agent has exactly one
   failure to handle instead of a zoo of network errors.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Optional, Protocol

from config import settings

from logger import get_logger

log = get_logger("llm")


class LLMError(Exception):
    """The model or API could not give us an answer."""


@dataclass
class ToolUse:
    id: str
    name: str
    input: dict


@dataclass
class LLMResponse:
    text: str = ""
    tool_uses: list = field(default_factory=list)
    stop_reason: str = "end_turn"
    input_tokens: int = 0
    output_tokens: int = 0
    model: str = ""
    latency_ms: int = 0
    # The assistant turn exactly as the API wants it echoed back in the next request.
    raw_content: list = field(default_factory=list)

    @property
    def cost_usd(self) -> float:
        return estimate_cost(self.model, self.input_tokens, self.output_tokens)


def estimate_cost(model: str, input_tokens: int, output_tokens: int) -> float:
    price = settings.model_prices.get(model)
    if not price:
        return 0.0
    return (input_tokens * price[0] + output_tokens * price[1]) / 1_000_000


class LLMClient(Protocol):
    def complete(self, *, system: str, messages: list, tools: Optional[list] = None,
                 model: str, max_tokens: int = 700) -> LLMResponse: ...


class AnthropicClient:
    def __init__(self, api_key: Optional[str] = None, timeout: float = 30.0, max_retries: int = 2):
        key = api_key or settings.anthropic_api_key
        if not key:
            raise LLMError("ANTHROPIC_API_KEY is not set")
        import anthropic                      # imported here so tests run without the package
        self._anthropic = anthropic
        # The SDK already retries transient errors (rate limits, 5xx) with backoff.
        self._client = anthropic.Anthropic(api_key=key, timeout=timeout, max_retries=max_retries)

    def complete(self, *, system, messages, tools=None, model, max_tokens=700) -> LLMResponse:
        kwargs = dict(model=model, max_tokens=max_tokens, system=system, messages=messages)
        if tools:
            kwargs["tools"] = tools
        started = time.perf_counter()
        try:
            resp = self._client.messages.create(**kwargs)
        except self._anthropic.APIError as e:
            log.error("Claude API error (%s, model=%s): %s", type(e).__name__, model, str(e)[:200])
            raise LLMError(f"{type(e).__name__}: {e}") from e

        text_parts, tool_uses, raw = [], [], []
        for block in resp.content:
            if block.type == "text":
                text_parts.append(block.text)
                raw.append({"type": "text", "text": block.text})
            elif block.type == "tool_use":
                tool_uses.append(ToolUse(block.id, block.name, dict(block.input)))
                raw.append({"type": "tool_use", "id": block.id, "name": block.name, "input": dict(block.input)})
        out = LLMResponse(
            text="".join(text_parts).strip(), tool_uses=tool_uses, stop_reason=resp.stop_reason or "end_turn",
            input_tokens=resp.usage.input_tokens, output_tokens=resp.usage.output_tokens,
            model=model, latency_ms=int((time.perf_counter() - started) * 1000), raw_content=raw)
        log.info("Claude %s: %d in / %d out tokens, %d ms, $%.5f, stop=%s, tools=%s", model, out.input_tokens,
                 out.output_tokens, out.latency_ms, out.cost_usd, out.stop_reason, [t.name for t in tool_uses] or "-")
        return out
