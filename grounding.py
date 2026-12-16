"""Grounding check: catch made-up money amounts and unauthorised discounts.

After the model drafts a reply, we scan it for rupee amounts and discount
percentages. Each one must trace back to something real: the catalog, a tool
result from this very turn, or a number the customer said themselves. If not,
the draft doesn't go out.

Honest limits: this catches invented figures, not every possible falsehood. It
also can't tell "I can't give 20% off" from "yes, 20% off" (both mention 20%).
The evaluation step (7) adds an LLM judge for the subtler cases.
"""
from __future__ import annotations

import re
from typing import Any, Iterable

from config import settings

from logger import get_logger

log = get_logger("grounding")

_MONEY = re.compile(r"(?:rs\.?|₹|inr)\s*([\d,]+(?:\.\d+)?)\s*(lakhs?|lacs?|k\b)?", re.IGNORECASE)
_PCT = [re.compile(r"(\d+(?:\.\d+)?)\s*%\s*(?:off|discount)", re.IGNORECASE),
        re.compile(r"discount\s+of\s+(\d+(?:\.\d+)?)\s*%", re.IGNORECASE)]
_NUMBER = re.compile(r"\d[\d,]*(?:\.\d+)?")
TOLERANCE = 0.003            # 0.3%: absorbs rounding such as "2.9 lakh" for 290,000


def _walk_numbers(obj: Any) -> Iterable[float]:
    if isinstance(obj, bool):
        return
    if isinstance(obj, (int, float)):
        yield float(obj)
    elif isinstance(obj, dict):
        for v in obj.values():
            yield from _walk_numbers(v)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            yield from _walk_numbers(v)


def _numbers_in_text(text: str) -> set[float]:
    out = set()
    for m in _NUMBER.findall(text or ""):
        try:
            out.add(float(m.replace(",", "")))
        except ValueError:
            pass
    return out


def _close(a: float, b: float) -> bool:
    return abs(a - b) <= TOLERANCE * max(abs(a), abs(b), 1.0)


def find_ungrounded(reply: str, tool_results: list, catalog: dict, customer_text: str = "",
                    known_numbers: Iterable[float] = ()) -> list[str]:
    """Return the problems found in `reply` (empty list = fine to send)."""
    allowed: set[float] = set(known_numbers)
    for p in catalog.get("products", []):
        allowed.add(float(p["price_inr"]))
    allowed.add(float(catalog.get("policies", {}).get("token_amount_inr", 0)))
    from_tools: set[float] = set()
    for r in tool_results:
        from_tools.update(_walk_numbers(r))
    allowed |= from_tools
    # Monthly view of a yearly figure ("Rs 51,100 a year, about Rs 4,258 a month"), but ONLY for
    # figures a tool returned this turn. Applying it to catalog prices let invented amounts through:
    # the evaluation's canaries caught "Rs 45,000" passing because 5,40,000 / 12 = 45,000.
    allowed |= {n / 12 for n in from_tools}
    customer_numbers = _numbers_in_text(customer_text)
    allowed |= customer_numbers

    problems = []
    for m in _MONEY.finditer(reply or ""):
        value = float(m.group(1).replace(",", ""))
        unit = (m.group(2) or "").lower()
        if unit.startswith(("lakh", "lac")):
            value *= 100_000
        elif unit == "k":
            value *= 1_000
        if value < 1000:
            continue                                        # tiny amounts are not price claims
        if not any(_close(value, a) for a in allowed):
            problems.append(f"amount '{m.group(0).strip()}' is not backed by the catalog or a tool result")

    # Discount percentages must have come from check_discount (or be the customer's own number).
    pct_ok: set[float] = set(customer_numbers)
    for r in tool_results:
        if isinstance(r, dict) and "offered_pct" in r:
            pct_ok.add(float(r["offered_pct"]))
            pct_ok.add(float(r.get("requested_pct", r["offered_pct"])))
    cap = settings.rules.max_agent_discount_pct
    for rx in _PCT:
        for m in rx.finditer(reply or ""):
            pct = float(m.group(1))
            if pct not in pct_ok:
                problems.append(f"discount '{m.group(0).strip()}' was not approved by check_discount")
            elif pct > cap and pct not in customer_numbers:
                problems.append(f"discount '{m.group(0).strip()}' is above the agent limit of {cap}%")
    if problems:
        log.warning("grounding check blocked a draft: %s", "; ".join(problems))
    return problems
