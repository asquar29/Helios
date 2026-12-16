"""Step 8: what the live app needs around the agent to be safe and demo-able.

  Clock          one clock for every component, with a demo-only fast-forward
  ResilientLLM   wraps the real model client with:
                   - fault injection (demo switch: "AI down", "slow", "garbage")
                   - a circuit breaker: after 3 failures in a row, fail fast for 60 s instead of
                     making every customer wait for a 30 s timeout
                   - a daily budget cap: past it, the agent behaves as if the AI were down
                     (honest holding reply, queued resume), so a public demo can't run up a bill
  Catalog edits  change products, prices or knowledge entries while running; validated first,
                 then saved and hot-reloaded, so the very next reply uses them
  Rules edits    change the discount limit or contact hours while running

Everything here fails into the agent's existing recovery path (LLMError), so the customer
always gets an honest reply and nothing new had to be added to the agent itself.
"""
from __future__ import annotations

import dataclasses
import json
import os
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional

from config import settings
from llm import LLMError, LLMResponse
from models import utcnow

from logger import get_logger

log = get_logger("runtime")

HERE = Path(__file__).parent
DATA_DIR = Path(os.getenv("DATA_DIR", HERE / "data"))


# ===================================================================== clock
class Clock:
    """Real UTC time plus an offset. The offset exists only so a live demo can show
    'two days later, the follow-up goes out' without waiting two days."""

    def __init__(self):
        self.offset = timedelta(0)

    def now(self) -> datetime:
        return utcnow() + self.offset

    def advance(self, hours: float) -> datetime:
        self.offset += timedelta(hours=hours)
        log.warning("demo clock moved %+.2f h (now %+.1f h ahead of real time)", hours, self.offset.total_seconds() / 3600)
        return self.now()

    def reset(self) -> None:
        self.offset = timedelta(0)


# ================================================================ resilient llm
FAULT_MODES = ("off", "down", "slow", "garbage")


class ResilientLLM:
    def __init__(self, inner, repo=None, clock: Optional[Clock] = None, daily_budget_usd: Optional[float] = None,
                 breaker_threshold: int = 3, breaker_cooldown_s: float = 60.0):
        self.inner, self.repo, self.clock = inner, repo, clock or Clock()
        self.daily_budget = daily_budget_usd if daily_budget_usd is not None else float(os.getenv("DAILY_BUDGET_USD", "5"))
        self.fault = "off"
        self.threshold, self.cooldown = breaker_threshold, breaker_cooldown_s
        self.failures = 0
        self.open_until = 0.0
        self.stats = {"calls": 0, "failures": 0, "fast_failed": 0, "budget_blocked": 0}
        self._spend: dict[str, float] = {}                 # IST date -> USD actually spent by THIS process
        self._lock = threading.Lock()

    # ----------------------------------------------------------------- state
    @property
    def breaker_open(self) -> bool:
        return time.monotonic() < self.open_until

    def _day(self) -> str:
        from policy import to_ist
        return to_ist(self.clock.now()).strftime("%Y-%m-%d")

    def spent_today(self) -> float:
        """What this process has spent on the API today (chat, classifier, summaries, report).
        Counted from real responses, not from stored messages, so imported or synthetic history
        never eats the budget. Resets on restart, which errs on the side of spending."""
        return self._spend.get(self._day(), 0.0)

    def status(self) -> dict:
        return {"fault": self.fault, "breaker_open": self.breaker_open, "consecutive_failures": self.failures,
                "spent_today_usd": round(self.spent_today(), 4), "daily_budget_usd": self.daily_budget, **self.stats}

    def set_fault(self, mode: str) -> None:
        if mode not in FAULT_MODES:
            raise ValueError(f"fault must be one of {FAULT_MODES}")
        self.fault = mode
        (log.info if mode == "off" else log.warning)("AI fault injection set to %r", mode)
        if mode == "off":                                  # recovery: close the breaker at once
            self.failures, self.open_until = 0, 0.0

    # ------------------------------------------------------------------ call
    def complete(self, **kw) -> LLMResponse:
        with self._lock:
            self.stats["calls"] += 1
            if self.breaker_open:
                self.stats["fast_failed"] += 1
                log.warning("circuit open: failing fast without calling the model")
                raise LLMError("circuit open: the AI failed repeatedly, failing fast for a minute")
        if self.daily_budget and self.spent_today() >= self.daily_budget:
            self.stats["budget_blocked"] += 1
            log.error("daily AI budget $%.2f reached: model call blocked", self.daily_budget)
            raise LLMError(f"daily AI budget of ${self.daily_budget:g} reached")
        try:
            if self.fault == "down":
                raise LLMError("injected fault: APIConnectionError (demo switch)")
            if self.fault == "slow":
                time.sleep(float(os.getenv("FAULT_SLOW_SECONDS", "8")))
                raise LLMError("injected fault: APITimeoutError after waiting (demo switch)")
            resp = self.inner.complete(**kw)
            if self.fault == "garbage":                    # the model answers, but with junk
                resp = LLMResponse(text="", model=resp.model, input_tokens=resp.input_tokens,
                                   output_tokens=resp.output_tokens, raw_content=[])
        except LLMError:
            with self._lock:
                self.failures += 1
                self.stats["failures"] += 1
                if self.failures >= self.threshold:
                    self.open_until = time.monotonic() + self.cooldown
                    log.error("circuit breaker OPEN after %d failures in a row; cooling down %ds",
                              self.failures, self.cooldown)
            raise
        with self._lock:
            self.failures = 0
            self._spend[self._day()] = self._spend.get(self._day(), 0.0) + resp.cost_usd
        return resp


# ============================================================ live catalog edits
def catalog_paths() -> tuple[Path, Path]:
    """Edited copies live in DATA_DIR; the originals in the repo are the defaults."""
    p, k = DATA_DIR / "products.json", DATA_DIR / "knowledge.json"
    return (p if p.exists() else HERE / "products.json"), (k if k.exists() else HERE / "knowledge.json")


def validate_catalog(cat: dict) -> list[str]:
    errs = []
    prods = cat.get("products")
    if not isinstance(prods, list) or not prods:
        return ["catalog needs a non-empty 'products' list"]
    seen = set()
    for i, p in enumerate(prods):
        for k in ("id", "name", "price_inr"):
            if k not in p:
                errs.append(f"product {i}: missing '{k}'")
        if not isinstance(p.get("price_inr"), int) or p.get("price_inr", 0) <= 0:
            errs.append(f"product {p.get('id', i)}: price_inr must be a positive whole number of rupees")
        if p.get("id") in seen:
            errs.append(f"duplicate product id {p.get('id')}")
        seen.add(p.get("id"))
        b = p.get("ideal_monthly_bill_inr")
        if b is not None and (len(b) != 2 or b[0] >= b[1]):
            errs.append(f"product {p.get('id')}: ideal_monthly_bill_inr must be [low, high]")
    return errs


def save_catalog(cat: dict) -> None:
    errs = validate_catalog(cat)
    if errs:
        raise ValueError("; ".join(errs))
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    tmp = DATA_DIR / "products.json.tmp"
    tmp.write_text(json.dumps(cat, indent=1, ensure_ascii=False), encoding="utf-8")
    tmp.replace(DATA_DIR / "products.json")              # atomic: a crash never leaves half a catalog
    log.warning("catalog updated live: %s", ", ".join(f"{p['id']}=Rs {p['price_inr']:,}" for p in cat["products"]))


def save_knowledge(kn: dict) -> None:
    if not isinstance(kn.get("entries"), list) or any("id" not in e or "text" not in e for e in kn["entries"]):
        raise ValueError("knowledge needs an 'entries' list, each with 'id' and 'text'")
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    tmp = DATA_DIR / "knowledge.json.tmp"
    tmp.write_text(json.dumps(kn, indent=1, ensure_ascii=False), encoding="utf-8")
    tmp.replace(DATA_DIR / "knowledge.json")
    log.warning("knowledge base updated live: %d entries", len(kn["entries"]))


def reset_catalog() -> None:
    for name in ("products.json", "knowledge.json"):
        (DATA_DIR / name).unlink(missing_ok=True)


# ============================================================== live rule edits
def update_rules(**changes) -> dict:
    """Change business rules while running (e.g. a new discount limit). Validated, then applied
    everywhere at once: tools, grounding check and contact policy all read settings.rules."""
    allowed = {"max_agent_discount_pct", "contact_window_start_hour", "contact_window_end_hour",
               "max_unanswered_followups"}
    bad = set(changes) - allowed
    if bad:
        raise ValueError(f"unknown rule(s): {sorted(bad)}")
    new = dataclasses.replace(settings.rules, **changes)
    if not 0 <= new.max_agent_discount_pct <= 30:
        raise ValueError("discount limit must be between 0 and 30%")
    if not 0 <= new.contact_window_start_hour < new.contact_window_end_hour <= 24:
        raise ValueError("contact hours must satisfy 0 <= start < end <= 24")
    if not 1 <= new.max_unanswered_followups <= len(new.default_followup_gaps_hours):
        raise ValueError(f"follow-up limit must be 1-{len(new.default_followup_gaps_hours)}")
    object.__setattr__(settings, "rules", new)            # settings is frozen on purpose; this is the one door
    log.warning("business rules updated live: %s", changes)
    return dataclasses.asdict(new)
