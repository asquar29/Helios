"""Step 5: the autonomous follow-up engine.

The brief asks the agent to decide, on its own:

  * which customers need a follow-up      -> decide()       (looks at every open lead)
  * when to reach out next                -> _when()        (gap schedule + the hour they usually reply)
  * which channel to use                  -> choose_channel()
  * what context to carry forward         -> build_context()
  * when to stop pursuing a lead          -> decide(): 5 unanswered nudges, or a clear "no"
  * when a human should step in           -> decide(): hot lead gone quiet, discount waiting on a manager,
                                             or we failed 3 times to write a safe message

...while respecting consent, preferred channels and opt-outs. Those last rules are not
re-implemented here. Everything goes through policy.can_contact() and
SalesAgent.send_outbound(), the same gate the rest of the system uses.

How it runs: tick() = plan() + run_due(). plan() writes FollowUp rows ("nudge: ..."),
run_due() sends the ones that are due. A scheduler (scheduler.py) calls tick() every few
minutes. Every decision is written to the engine_decisions table with its reason, so
"why did the bot message me?" always has an answer, and step 6 can report on it.

decide() is a plain function of the lead's data and the clock. It makes no calls and
writes nothing, so it is easy to test, and it powers the dry run.
"""
from __future__ import annotations

import statistics
import uuid
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Callable, Optional

from config import settings
from models import (NUDGE_PREFIX, RESUME_PREFIX, TERMINAL_STAGES, Booking, Channel, Disposition,
                    EngineDecision, FollowUp, Intent, Lead, LeadStage, LossReason, Message, utcnow)
from policy import can_contact, in_contact_window, next_window_start, to_ist
from qualification import score_lead
from repository import Repository

from logger import get_logger

log = get_logger("followups")

CALLBACK_PREFIX = "callback:"      # written by the schedule_callback tool: a time the customer agreed to

# Channels we can start a conversation on. Voice and web chat are inbound only in this build.
OUTBOUND_CHANNELS = (Channel.WHATSAPP, Channel.SMS, Channel.EMAIL)

HOT_LEAD_SCORE = 0.6              # at or above this, a silent lead deserves a human call, not more texts
HOT_LEAD_SILENT_AFTER = 2         # ...after this many unanswered nudges
FIRST_CONTACT_DELAY = timedelta(minutes=5)
MAX_SEND_ATTEMPTS = 3             # model down / draft blocked this many times -> a human takes over
RETRY_DELAY = timedelta(minutes=30)
MAX_SENDS_PER_TICK = 25           # a safety brake against a bug sending to everyone at once

# What each follow-up is FOR. The text goes to the model as the "Purpose" of the outreach.
PURPOSES = {
    "first_contact": ("first contact: introduce yourself as Sunny from SunPeak Solar, mention they enquired "
                      "about rooftop solar, and ask ONE easy question (for example their monthly bill)"),
    "reply_owed": "their last message was never answered: apologise briefly for the delay and answer it",
    "checkin": "gentle check-in that picks up exactly where the last conversation stopped",
    "value": ("share ONE useful, relevant fact from your tools that addresses what was holding them back, "
              "then ask if it helps"),
    "next_step": "offer a free, no-obligation site survey, or a callback at a time they choose",
    "nudge": "short, low-pressure nudge; if this is a new channel, mention you had written on the other one",
    "final": ("final message: say you will not keep messaging, that the offer of a free survey stands, "
              "and that they can reply any time"),
}
# Nudge number (0-based) -> purpose key. The last one is always "final".
_LADDER = ["checkin", "value", "next_step", "nudge", "final"]


@dataclass
class Plan:
    """What decide() wants to happen to one lead. Nothing has happened yet."""
    action: str                     # schedule | wait | stop | escalate | none
    reason: str
    due_at: Optional[datetime] = None
    channel: Optional[Channel] = None
    purpose_key: str = ""
    context_note: str = ""
    loss_reason: Optional[LossReason] = None
    priority: str = "normal"


@dataclass
class TickReport:
    planned: int = 0
    sent: int = 0
    rescheduled: int = 0
    skipped: int = 0
    stopped: int = 0
    escalated: int = 0
    lines: list = field(default_factory=list)

    def summary(self) -> str:
        return (f"planned={self.planned} sent={self.sent} rescheduled={self.rescheduled} skipped={self.skipped} "
                f"stopped={self.stopped} escalated={self.escalated}")


# ============================================================ pure decisions
def _conversation(messages: list[Message]) -> list[Message]:
    return [m for m in messages if m.role in ("customer", "agent", "human")]


def _last(msgs: list[Message], role: str) -> Optional[Message]:
    for m in reversed(msgs):
        if m.role == role:
            return m
    return None


def _aware(dt: datetime) -> datetime:
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


def choose_channel(lead: Lead, conv: list[Message]) -> tuple[Optional[Channel], str]:
    """Pick a consented channel, and say why.

    Score = +3 if they last replied on it, +2 if it is their stated preference,
    -3 for every message of ours on it that has gone unanswered since they last wrote.
    So: stay where they talk to us, but after two ignored messages on one channel, try another.
    Ties go to the order the customer gave their consent in.
    """
    allowed = [c for c in lead.consent.allowed_channels if c in OUTBOUND_CHANNELS]
    if not allowed:
        return None, "no consent recorded for any channel we can message on"

    last_cust = _last(conv, "customer")
    replied_on = last_cust.channel if last_cust and last_cust.channel in allowed else None
    since = conv[conv.index(last_cust) + 1:] if last_cust else conv
    ignored = Counter(m.channel for m in since if m.role == "agent")

    def score(c: Channel) -> float:
        return (3 if c == replied_on else 0) + (2 if c == lead.consent.preferred_channel else 0) - 3 * ignored[c]

    best = max(allowed, key=lambda c: (score(c), -allowed.index(c)))
    why = [f"{best.value} (consented"]
    if best == replied_on:
        why.append("they last replied here")
    if best == lead.consent.preferred_channel:
        why.append("their preferred channel")
    switched_from = [c.value for c in allowed if c != best and ignored[c] >= 2]
    if switched_from:
        why.append(f"switched away from {', '.join(switched_from)} after {max(ignored.values())} unanswered messages")
    return best, "; ".join(why) + ")"


def preferred_hour(conv: list[Message]) -> Optional[int]:
    """The IST hour this customer usually writes to us, if it falls inside contact hours."""
    hours = [to_ist(_aware(m.created_at)).hour for m in conv if m.role == "customer"]
    if not hours:
        return None
    h = int(statistics.median(hours))
    r = settings.rules
    return h if r.contact_window_start_hour <= h < r.contact_window_end_hour else None


def _when(base: datetime, now: datetime, hour: Optional[int]) -> tuple[datetime, str]:
    """Earliest allowed moment at or after `base`, nudged to the customer's usual hour."""
    earliest = now + timedelta(minutes=1)
    t = max(base, earliest)
    why = ""
    if hour is not None:
        # The customer's usual hour may pull the nudge up to 3h EARLIER than the gap says
        # (gaps are a day or more, so that is harmless), or push it later, never by a full day.
        local = to_ist(t)
        candidate = local.replace(hour=hour, minute=0, second=0, microsecond=0)
        if candidate < to_ist(base) - timedelta(hours=3) or candidate < earliest:
            candidate += timedelta(days=1)
        t, why = candidate, f"around {hour}:00 IST, when they usually reply"
    t = next_window_start(t)
    return t.astimezone(timezone.utc), why or "first moment inside contact hours"


def build_context(lead: Lead, conv: list[Message], dispositions: list[Disposition]) -> str:
    """The short note the model reads before writing the follow-up."""
    parts = []
    if dispositions:
        parts.append(f"Last time: {dispositions[-1].summary}")
    objections = sorted({o for d in dispositions for o in d.objections})
    if objections:
        parts.append("Concerns raised: " + ", ".join(o.replace("_", " ") for o in objections))
    if lead.interested_product_ids:
        parts.append("Interested in: " + ", ".join(lead.interested_product_ids))
    last_cust = _last(conv, "customer")
    if last_cust:
        parts.append(f'Their last words: "{last_cust.text[:140]}"')
    if lead.unanswered_followups:
        parts.append(f"{lead.unanswered_followups} earlier follow-up(s) went unanswered, so keep it short")
    return ". ".join(parts) or "No conversation yet."


def _loss_reason(conv: list[Message]) -> LossReason:
    seen = {m.intent for m in conv if m.intent}
    if Intent.COMPARING_COMPETITOR in seen:
        return LossReason.COMPETITOR
    if Intent.OBJECTION in seen or Intent.DISCOUNT_REQUEST in seen:
        return LossReason.PRICE
    return LossReason.OTHER


def decide(lead: Lead, messages: list[Message], pending: list[FollowUp], bookings: list[Booking],
           dispositions: list[Disposition], now: datetime) -> Plan:
    """Decide what should happen next for one lead. Pure: no I/O, no side effects."""
    rules = settings.rules

    # --- Leads we must not, or need not, chase.
    if lead.consent.opted_out or lead.stage == LeadStage.OPTED_OUT:
        return Plan("none", "customer opted out")
    if lead.stage in TERMINAL_STAGES:
        return Plan("none", f"lead is {lead.stage.value}")
    if lead.stage == LeadStage.ESCALATED:
        return Plan("none", "a human owns this lead")
    if pending:
        nxt = min(pending, key=lambda f: f.due_at)
        return Plan("wait", f"already planned for {to_ist(_aware(nxt.due_at)):%a %d %b %H:%M} IST ({nxt.reason})")
    upcoming = [b for b in bookings if b.status == "booked" and _aware(b.slot_at) > now]
    if upcoming or lead.stage == LeadStage.SURVEY_BOOKED:
        return Plan("wait", "site survey booked; the survey team takes it from here")

    conv = _conversation(messages)
    last_cust, last_agent = _last(conv, "customer"), _last(conv, "agent")

    # --- A clear "no" ends the chase (but they can always write to us again).
    if last_cust and last_cust.intent == Intent.NOT_INTERESTED:
        return Plan("stop", f'customer said no: "{last_cust.text[:80]}"', loss_reason=_loss_reason(conv))

    channel, channel_why = choose_channel(lead, conv)
    if channel is None:
        return Plan("none", channel_why + "; we only reply if they write first")
    context = build_context(lead, conv, dispositions)
    hour = preferred_hour(conv)

    # --- Nobody has written yet: first contact, quickly (first-response time is a key metric).
    if last_agent is None and last_cust is None:
        due, when_why = _when(now + FIRST_CONTACT_DELAY, now, None)
        return Plan("schedule", f"new lead, never contacted; {channel_why}; {when_why}", due, channel,
                    "first_contact", context)

    # --- They wrote and we never answered (crash, outage, or an old import).
    if last_cust and (last_agent is None or _aware(last_cust.created_at) > _aware(last_agent.created_at)):
        due, when_why = _when(now, now, None)
        return Plan("schedule", f"customer's last message has no reply; {channel_why}; {when_why}", due,
                    channel, "reply_owed", context)

    n = lead.unanswered_followups
    last_out = _aware(last_agent.created_at)
    # Recomputed here: the stored score only updates when the customer writes.
    score = score_lead(lead, {m.intent for m in conv if m.intent})

    # --- When a human should step in instead of another message.
    if n >= HOT_LEAD_SILENT_AFTER and score >= HOT_LEAD_SCORE:
        return Plan("escalate", f"hot lead (score {score}) silent after {n} follow-ups: a personal call "
                                "is more likely to convert than another text", priority="high")
    if n >= 1 and dispositions and dispositions[-1].outcome == "discount_above_authority":
        return Plan("escalate", "customer asked for a discount above the agent's limit and went quiet: "
                                "a manager should decide and call")

    # --- When to give up.
    if n >= rules.max_unanswered_followups:
        quiet = now - last_out
        if quiet >= timedelta(hours=rules.default_followup_gaps_hours[-1]):
            return Plan("stop", f"no reply to {n} follow-ups over {(now - last_out).days} days since the last one",
                        loss_reason=LossReason.NO_RESPONSE)
        return Plan("wait", f"final follow-up sent; closing if still silent after "
                            f"{rules.default_followup_gaps_hours[-1] // 24} days")

    # --- Otherwise: plan the next nudge.
    gap_h = rules.default_followup_gaps_hours[min(n, len(rules.default_followup_gaps_hours) - 1)]
    key = "final" if n == rules.max_unanswered_followups - 1 else _LADDER[min(n, len(_LADDER) - 1)]
    due, when_why = _when(last_out + timedelta(hours=gap_h), now, hour)
    reason = (f"follow-up {n + 1} of {rules.max_unanswered_followups}: {gap_h}h after our last message; "
              f"{channel_why}; {when_why}")
    return Plan("schedule", reason, due, channel, key, context)


# ================================================================= the engine
class FollowUpEngine:
    def __init__(self, repo: Repository, agent, now_fn: Callable[[], datetime] = utcnow,
                 max_sends_per_tick: int = MAX_SENDS_PER_TICK, skip_sources: frozenset = frozenset()):
        self.repo, self.agent, self._now = repo, agent, now_fn
        self.max_sends = max_sends_per_tick
        # Leads from these sources are never messaged. The live app uses it for the synthetic
        # history behind the dashboard: it is there to be reported on, not to be chased.
        self.skip_sources = skip_sources

    # ----------------------------------------------------------------- plan
    def decide_for(self, lead: Lead) -> Plan:
        return decide(lead, self.repo.get_messages(lead.id), self.repo.pending_followups(lead.id),
                      self.repo.get_bookings(lead.id), self.repo.get_dispositions(lead.id), self._now())

    def plan(self, report: Optional[TickReport] = None, dry_run: bool = False) -> list[tuple[Lead, Plan]]:
        report = report or TickReport()
        out = []
        for lead in self.repo.list_leads():
            if lead.consent.opted_out or lead.stage in TERMINAL_STAGES or lead.stage == LeadStage.ESCALATED:
                continue                                    # cheap filter before reading messages
            if lead.source in self.skip_sources:
                continue
            p = self.decide_for(lead)
            out.append((lead, p))
            if not dry_run:
                self._apply(lead, p, report)
        return out

    def _apply(self, lead: Lead, p: Plan, report: TickReport) -> None:
        if p.action == "schedule":
            self.repo.add_followup(FollowUp(id=f"F-{uuid.uuid4().hex[:8]}", lead_id=lead.id, due_at=p.due_at,
                                            channel=p.channel, reason=f"{NUDGE_PREFIX} {p.purpose_key}",
                                            context_note=p.context_note))
            report.planned += 1
            self._log(lead.id, "plan", p.reason, p.channel, p.due_at, report)
        elif p.action == "stop":
            self.repo.mark_lost(lead.id, p.loss_reason or LossReason.OTHER)
            self.repo.add_disposition(Disposition(
                lead_id=lead.id, summary=f"Follow-ups stopped: {p.reason}.",
                outcome="lost_no_response" if p.loss_reason == LossReason.NO_RESPONSE else "lost_not_interested",
                next_action=None, created_at=self._now()))
            report.stopped += 1
            self._log(lead.id, "stop", p.reason, report=report)
        elif p.action == "escalate":
            self._escalate(lead.id, p.reason, p.priority, report)

    def _escalate(self, lead_id: str, reason: str, priority: str, report: TickReport) -> None:
        from tools import ToolBox                           # local import: tools pulls in the KB
        ToolBox(self.repo, self.agent.kb, lead_id, now_fn=self._now).run(
            "escalate_to_human", {"reason": f"follow-up engine: {reason}", "priority": priority})
        self.repo.add_disposition(Disposition(lead_id=lead_id, summary=f"Handed to a human: {reason}.",
                                              outcome="escalated_to_human", next_action="human to contact customer",
                                              created_at=self._now()))
        report.escalated += 1
        self._log(lead_id, "escalate", reason, report=report)

    # ----------------------------------------------------------------- send
    @staticmethod
    def _purpose(fu: FollowUp) -> tuple[str, bool]:
        """(purpose text for the model, does it count as an unanswered nudge?)"""
        if fu.reason.startswith(RESUME_PREFIX):
            return ("resume the conversation after a technical problem: apologise briefly and answer their "
                    "last message", False)
        if fu.reason.startswith(NUDGE_PREFIX):
            key = fu.reason[len(NUDGE_PREFIX):].strip()
            return PURPOSES.get(key, PURPOSES["checkin"]), key not in ("reply_owed",)
        if fu.reason.startswith(CALLBACK_PREFIX):
            why = fu.reason[len(CALLBACK_PREFIX):].strip()
            return f"the follow-up the customer agreed to ({why}); open with what they wanted to discuss", True
        # Anything else (older or imported rows): treat as an ordinary check-in.
        return PURPOSES["checkin"], True

    def run_due(self, report: Optional[TickReport] = None) -> TickReport:
        report = report or TickReport()
        now = self._now()
        for fu in self.repo.due_followups(now):
            if report.sent >= self.max_sends:
                report.lines.append(f"send limit of {self.max_sends} reached; the rest waits for the next tick")
                break
            if not self.repo.claim_followup(fu.id):
                continue                                    # another run took it
            lead = self.repo.get_lead(fu.lead_id)
            if lead is None or lead.source in self.skip_sources:
                continue

            verdict = can_contact(lead, fu.channel, now, outbound=True)
            if not verdict.allowed:
                if not in_contact_window(now) and "contact hours" in verdict.reason:
                    self._reschedule(fu, next_window_start(now), fu.attempts, "outside contact hours", report)
                else:
                    report.skipped += 1
                    self._log(lead.id, "skip", verdict.reason, fu.channel, report=report)
                continue

            purpose, counts = self._purpose(fu)
            r = self.agent.send_outbound(lead.id, purpose, fu.context_note, channel=fu.channel,
                                         count_as_followup=counts)
            if not r.suppressed:
                report.sent += 1
                self._log(lead.id, "send", f"{fu.reason} | {r.text[:80]}", fu.channel, report=report)
                continue

            if r.degraded or r.grounding_flags:             # our side failed, not a policy block
                attempts = fu.attempts + 1
                why = r.blocked_reason or "send failed"
                if attempts >= MAX_SEND_ATTEMPTS:
                    self._escalate(lead.id, f"could not write a safe follow-up after {attempts} tries ({why})",
                                   "normal", report)
                else:
                    self._reschedule(fu, next_window_start(now + RETRY_DELAY), attempts,
                                     f"attempt {attempts} failed: {why}", report)
            else:
                report.skipped += 1
                self._log(lead.id, "skip", r.blocked_reason, fu.channel, report=report)
        return report

    def _reschedule(self, fu: FollowUp, when: datetime, attempts: int, why: str, report: TickReport) -> None:
        new = fu.model_copy(update={"id": f"F-{uuid.uuid4().hex[:8]}", "due_at": when.astimezone(timezone.utc),
                                    "done": False, "attempts": attempts, "created_at": self._now()})
        self.repo.add_followup(new)
        report.rescheduled += 1
        self._log(fu.lead_id, "reschedule", why, fu.channel, new.due_at, report)

    # ----------------------------------------------------------------- tick
    def tick(self) -> TickReport:
        """One full pass: plan new follow-ups, then send what is due. Safe to run often."""
        report = TickReport()
        self.plan(report)
        self.run_due(report)
        log.info("follow-up tick: %s", report.summary())
        return report

    def _log(self, lead_id: str, action: str, reason: str, channel: Optional[Channel] = None,
             due_at: Optional[datetime] = None, report: Optional[TickReport] = None) -> None:
        self.repo.add_decision(EngineDecision(lead_id=lead_id, action=action, reason=reason, channel=channel,
                                              due_at=due_at, created_at=self._now()))
        (log.warning if action in ("escalate", "stop") else log.info)(
            "engine %s lead=%s channel=%s due=%s: %s", action, lead_id, channel.value if channel else "-",
            due_at.isoformat(timespec="minutes") if due_at else "-", reason[:160])
        if report is not None:
            when = f" @ {to_ist(due_at):%a %d %b %H:%M} IST" if due_at else ""
            ch = f" [{channel.value}]" if channel else ""
            report.lines.append(f"{action:10s} {lead_id}{ch}{when}: {reason}")
