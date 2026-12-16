"""Contact policy: the one place that answers "are we allowed to message this person?"

Step 5 (the follow-up engine) and step 3 (the callback tool) both ask this same
function. If the rules ever change, say quiet hours move to 8pm, we edit config
and nothing else.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Optional

from config import settings
from models import TERMINAL_STAGES, Channel, Lead, LeadStage

from logger import get_logger

log = get_logger("policy")

# India has no daylight saving, so a fixed offset is exact and needs no extra library.
IST = timezone(timedelta(hours=5, minutes=30))


@dataclass
class Decision:
    allowed: bool
    reason: str = ""


def to_ist(dt: datetime) -> datetime:
    """Treat naive datetimes as IST, which is what a person typing "5pm" means."""
    return dt.replace(tzinfo=IST) if dt.tzinfo is None else dt.astimezone(IST)


def in_contact_window(when: datetime) -> bool:
    r = settings.rules
    return r.contact_window_start_hour <= to_ist(when).hour < r.contact_window_end_hour


def next_window_start(when: datetime) -> datetime:
    """The nearest moment at or after `when` that is inside the contact window."""
    r = settings.rules
    t = to_ist(when)
    start_today = t.replace(hour=r.contact_window_start_hour, minute=0, second=0, microsecond=0)
    if in_contact_window(t):
        return t
    if t < start_today:
        return start_today
    return start_today + timedelta(days=1)


def can_contact(lead: Lead, channel: Channel, when: datetime, outbound: bool = True) -> Decision:
    """Check every rule, strictest first.

    outbound=False means the customer wrote to us first and we are replying.
    Replies are allowed any time (they asked), but never to someone who opted out.
    """
    if lead.consent.opted_out or lead.stage == LeadStage.OPTED_OUT:
        log.debug("contact blocked for %s: opted out", lead.id)
        return Decision(False, "customer has opted out")
    if not outbound:
        return Decision(True)

    if lead.stage in TERMINAL_STAGES:
        return Decision(False, f"lead is {lead.stage.value}, no more outreach needed")
    if lead.stage == LeadStage.ESCALATED:
        return Decision(False, "a human owns this lead now")
    if channel not in lead.consent.allowed_channels:
        return Decision(False, f"no consent recorded for {channel.value}")
    if lead.unanswered_followups >= settings.rules.max_unanswered_followups:
        return Decision(False, "follow-up limit reached, lead is cold")
    if not in_contact_window(when):
        log.debug("contact blocked for %s: outside contact hours", lead.id)
        r = settings.rules
        return Decision(False, f"outside contact hours ({r.contact_window_start_hour}:00-{r.contact_window_end_hour}:00 IST)")
    return Decision(True)
