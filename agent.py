"""The sales agent: one customer message in, one safe, useful reply out.

What happens on every inbound message, in order:

 1. Opted-out customers get no reply (we just log their message).
 2. Clear "stop" messages are handled by rules, with no model involved.
 3. The message is classified (intent + mood). Anger or legal talk goes to a human at once.
 4. The model answers, using tools for every fact and action. Its draft is scanned for
    invented prices or unapproved discounts, and given one chance to fix them.
 5. If the model or API fails, the customer still gets an honest reply and the
    conversation is queued to resume, instead of silence.
 6. The turn is logged: reply, cost, latency, a sales disposition and an updated lead score.

I kept this file as plain, readable Python on purpose. When someone asks "why did the
agent say that?", the answer should be findable in ten minutes.
"""
from __future__ import annotations

import json
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Callable, Optional

from classifier import Classification, IntentClassifier, is_opt_out
from config import settings
from grounding import find_ungrounded
from knowledge import KnowledgeBase
from llm import LLMClient, LLMError
from models import (NUDGE_PREFIX, RESUME_PREFIX, Channel, Disposition, Intent, Lead, LeadStage, Message,
                    utcnow)
from policy import can_contact, next_window_start, to_ist
from prompts import build_system_prompt
from qualification import advance_stage, missing_facts, score_lead
from repository import Repository
from tools import ToolBox

from logger import get_logger

log = get_logger("agent")

MAX_TOOL_STEPS = 6
HISTORY_LIMIT = 30

OPT_OUT_CONFIRMATION = "Understood. I won't contact you again. Thank you for your time, and sorry for the bother."
HOLDING_MESSAGE = "Thanks for your message. I've passed your case to my colleague, who will reply to you personally."
DEGRADED_RESUME = ("Sorry, I'm having a small technical problem and want to give you a proper answer. "
                   "I'll get back to you shortly.")
DEGRADED_HUMAN = ("Sorry, I'm having a technical problem right now. I've asked a colleague to "
                  "reach out to you personally.")
UNVERIFIED_FALLBACK = ("I want to be sure I give you the exact figures, so let me confirm them with a "
                       "colleague and come back to you.")


class AgentLoopError(Exception):
    """The model kept calling tools and never produced an answer."""


@dataclass
class AgentReply:
    text: str
    lead_id: str
    intent: Optional[Intent] = None
    sentiment: Optional[float] = None
    tools_used: list = field(default_factory=list)      # [{"name", "args", "ok"}]
    escalated: bool = False
    opted_out: bool = False
    suppressed: bool = False                            # True when we deliberately did not reply
    blocked_reason: str = ""
    degraded: bool = False                              # model/API failed, fallback used
    grounding_flags: list = field(default_factory=list)
    retries: int = 0
    latency_ms: int = 0
    cost_usd: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    llm_calls: int = 0


class _Meter:
    """Adds up tokens, cost and calls across everything one turn does."""

    def __init__(self):
        self.cost = 0.0
        self.tokens_in = 0
        self.tokens_out = 0
        self.calls = 0

    def add(self, resp) -> None:
        self.cost += resp.cost_usd
        self.tokens_in += resp.input_tokens
        self.tokens_out += resp.output_tokens
        self.calls += 1


def build_history(messages: list[Message]) -> list[dict]:
    """Turn stored messages into the alternating user/assistant list the API expects."""
    out: list[dict] = []
    for m in messages:
        if m.role == "system":
            continue
        role = "user" if m.role == "customer" else "assistant"
        if out and out[-1]["role"] == role:
            out[-1]["content"] += "\n" + m.text          # the API wants strict alternation
        else:
            out.append({"role": role, "content": m.text})
    if out and out[0]["role"] == "assistant":
        out.insert(0, {"role": "user", "content": "(conversation opened by SunPeak Solar)"})
    return out


def _gap_text(previous: Optional[datetime], now: datetime) -> Optional[str]:
    if previous is None:
        return None
    gap = now - (previous if previous.tzinfo else previous.replace(tzinfo=now.tzinfo))
    if gap < timedelta(hours=24):
        return None
    days = gap.days
    return f"{days} day{'s' if days != 1 else ''} ago"


class SalesAgent:
    def __init__(self, repo: Repository, kb: KnowledgeBase, llm: LLMClient, *,
                 classifier: Optional[IntentClassifier] = None,
                 summarizer: Optional[LLMClient] = None,
                 chat_model: Optional[str] = None,
                 now_fn: Callable[[], datetime] = utcnow):
        self.repo, self.kb, self.llm = repo, kb, llm
        self.classifier = classifier or IntentClassifier()       # rules-only unless given a model
        self.summarizer = summarizer
        self.model = chat_model or settings.chat_model
        self._now = now_fn
        self._last_stamp: Optional[datetime] = None

    # ------------------------------------------------------------- helpers
    def _stamp(self) -> datetime:
        """A strictly increasing timestamp, so a reply never sorts before the question."""
        t = self._now()
        if self._last_stamp is not None and t <= self._last_stamp:
            t = self._last_stamp + timedelta(milliseconds=1)
        self._last_stamp = t
        return t

    def _save(self, lead_id, role, text, channel, **extra) -> Message:
        msg = Message(id=f"M-{uuid.uuid4().hex[:10]}", lead_id=lead_id, role=role, channel=channel,
                      text=text, created_at=self._stamp(), **extra)
        return self.repo.add_message(msg)

    def _memory_notes(self, lead_id: str) -> list[str]:
        notes = []
        dispositions = self.repo.get_dispositions(lead_id)
        if dispositions:
            d = dispositions[-1]
            notes.append(f"Last logged summary: {d.summary}")
            if d.objections:
                notes.append("Objections raised before: " + ", ".join(d.objections))
            if d.next_action:
                notes.append(f"Planned next action: {d.next_action}")
        for b in self.repo.get_bookings(lead_id):
            if b.status == "booked":
                notes.append(f"Site survey booked for {to_ist(b.slot_at).strftime('%a %d %b, %H:%M IST')}")
        for f in self.repo.pending_followups(lead_id):
            notes.append(f"Follow-up planned for {to_ist(f.due_at).strftime('%a %d %b, %H:%M IST')}: {f.context_note}")
        return notes

    def _system_prompt(self, lead: Lead, gap: Optional[str], extra: str = "") -> str:
        now_text = to_ist(self._now()).strftime("%A %d %B %Y, %H:%M IST")
        return build_system_prompt(lead, missing_facts(lead), self._memory_notes(lead.id), now_text, gap, extra)

    # ------------------------------------------------------------ main flow
    def handle_message(self, lead_id: str, text: str, channel: Channel = Channel.WEB_CHAT) -> AgentReply:
        started = time.perf_counter()
        lead = self.repo.get_lead(lead_id)
        if lead is None:
            raise LookupError(f"unknown lead {lead_id}")
        previous_ts = self.repo.last_message_at(lead_id)
        gap = _gap_text(previous_ts, self._now())

        log.info("turn start: lead=%s stage=%s channel=%s", lead_id, lead.stage.value, channel.value)
        # 1. Someone who opted out gets nothing from us, even if they write to us.
        if lead.consent.opted_out:
            log.info("lead %s is opted out: message logged, no reply", lead_id)
            self._save(lead_id, "customer", text, channel)
            return AgentReply(text="", lead_id=lead_id, suppressed=True, blocked_reason="customer has opted out")

        lead.unanswered_followups = 0                    # they replied, so the follow-up clock resets
        self.repo.upsert_lead(lead)
        # Nudges we planned on our own are pointless now that they wrote, and so is a pending
        # "resume after outage" (we are answering right now). Callbacks they agreed to stay.
        self.repo.cancel_pending_followups(lead_id, reason_prefix=NUDGE_PREFIX)
        self.repo.cancel_pending_followups(lead_id, reason_prefix=RESUME_PREFIX)
        toolbox = ToolBox(self.repo, self.kb, lead_id, now_fn=self._now)

        # 2. Clear opt-out: rules only, no model, no delay.
        if is_opt_out(text):
            log.info("lead %s asked to stop: opting out by rule, no model call", lead_id)
            self._save(lead_id, "customer", text, channel, intent=Intent.OPT_OUT)
            toolbox.run("record_opt_out")
            reply = self._save(lead_id, "agent", OPT_OUT_CONFIRMATION, channel)
            self._log_disposition(self.repo.get_lead(lead_id), "Customer asked us to stop; opted out.", "opted_out",
                                  [Intent.OPT_OUT], [], None)
            return AgentReply(text=reply.text, lead_id=lead_id, intent=Intent.OPT_OUT, opted_out=True,
                              tools_used=[{"name": "record_opt_out", "args": {}, "ok": True}],
                              latency_ms=int((time.perf_counter() - started) * 1000))

        meter = _Meter()

        # 3. Classify, then store the customer's message with its labels.
        # Only real conversation: audit lines such as "DISCOUNT_CHECK ..." would confuse the classifier.
        recent = [m.text for m in self.repo.get_messages(lead_id, limit=8) if m.role != "system"][-4:]
        cls = self.classifier.classify(text, recent)
        meter.cost += cls.cost_usd
        self._save(lead_id, "customer", text, channel, intent=cls.intent, sentiment=cls.sentiment)
        log.info("lead %s classified: intent=%s sentiment=%s source=%s", lead_id, cls.intent.value, cls.sentiment,
                 cls.source)

        # A human already owns this lead: acknowledge, don't improvise.
        if lead.stage == LeadStage.ESCALATED:
            self._save(lead_id, "agent", HOLDING_MESSAGE, channel)
            return AgentReply(text=HOLDING_MESSAGE, lead_id=lead_id, intent=cls.intent, sentiment=cls.sentiment,
                              escalated=True, cost_usd=meter.cost,
                              latency_ms=int((time.perf_counter() - started) * 1000))

        tools_used: list = []
        extra = ""
        escalated = False
        if cls.intent == Intent.COMPLAINT or cls.sentiment <= -0.7:
            r = toolbox.run("escalate_to_human", {"reason": f"{cls.intent.value}, sentiment {cls.sentiment}: {text[:200]}",
                                                  "priority": "high"})
            tools_used.append({"name": "escalate_to_human", "args": {"auto": True}, "ok": r["ok"]})
            escalated = r["ok"]
            log.warning("lead %s escalated before answering (%s, sentiment %s)", lead_id, cls.intent.value, cls.sentiment)
            extra = ("This customer has just been escalated to a human colleague. Write a short, empathetic message: "
                     "acknowledge the problem, say a colleague will contact them personally. Do not argue, sell, or discuss details.")

        # 4. Let the model answer, with tools and a grounding check.
        lead = self.repo.get_lead(lead_id)
        system = self._system_prompt(lead, gap, extra)
        messages = build_history(self.repo.get_messages(lead_id, limit=HISTORY_LIMIT))
        reply_text, flags, retries, degraded = "", [], 0, False
        tool_results: list = []
        try:
            reply_text, tool_results = self._run_loop(system, messages, toolbox, meter, tools_used)
            flags = self._check(reply_text, tool_results, text, lead)
            if flags:
                retries = 1
                messages.append({"role": "assistant", "content": reply_text})
                messages.append({"role": "user", "content":
                                 "(internal check) Your draft has problems: " + "; ".join(flags) +
                                 ". Rewrite it using only figures confirmed by your tools, or say you will check with a colleague."})
                reply_text, more = self._run_loop(system, messages, toolbox, meter, tools_used)
                tool_results += more
                flags_after = self._check(reply_text, tool_results, text, lead)
                if flags_after:
                    log.error("lead %s: draft failed grounding twice, sending safe fallback", lead_id)
                    reply_text = UNVERIFIED_FALLBACK
                    flags = flags + ["fallback_used"]
                    if not escalated:
                        r = toolbox.run("escalate_to_human", {"reason": "Could not give verified figures: " + "; ".join(flags_after),
                                                              "priority": "normal"})
                        escalated = r["ok"]
        except (LLMError, AgentLoopError) as e:
            degraded = True
            log.error("lead %s: model failed (%s); recovering", lead_id, str(e)[:160])
            reply_text, escalated = self._recover(toolbox, str(e), escalated)

        # 5. Bookkeeping: lead facts, stage, score.
        lead = self.repo.get_lead(lead_id)
        advance_stage(lead)
        seen = {m.intent for m in self.repo.get_messages(lead_id) if m.intent}
        lead.score = score_lead(lead, seen)
        self.repo.upsert_lead(lead)

        latency_ms = int((time.perf_counter() - started) * 1000)
        self._save(lead_id, "agent", reply_text, channel, latency_ms=latency_ms, cost_usd=round(meter.cost, 6),
                   model=self.model, input_tokens=meter.tokens_in, output_tokens=meter.tokens_out,
                   llm_calls=meter.calls, grounding_flags=flags, retries=retries, degraded=degraded,
                   tools_used=[t["name"] for t in tools_used])
        outcome, objections, next_action = self._outcome(cls, tools_used, tool_results, escalated, degraded)
        log.info("turn done: lead=%s outcome=%s tools=%s retries=%d degraded=%s latency=%dms cost=$%.5f stage=%s",
                 lead_id, outcome, [t["name"] for t in tools_used] or "-", retries, degraded, latency_ms, meter.cost,
                 lead.stage.value)
        self._log_disposition(lead, self._summary(lead, text, reply_text, outcome), outcome,
                              [cls.intent], objections, next_action)
        return AgentReply(text=reply_text, lead_id=lead_id, intent=cls.intent, sentiment=cls.sentiment,
                          tools_used=tools_used, escalated=escalated or lead.stage == LeadStage.ESCALATED,
                          degraded=degraded, grounding_flags=flags, retries=retries, latency_ms=latency_ms,
                          cost_usd=round(meter.cost, 6), input_tokens=meter.tokens_in,
                          output_tokens=meter.tokens_out, llm_calls=meter.calls)

    # ------------------------------------------------------- agent starts it
    def send_outbound(self, lead_id: str, purpose: str, context_note: str = "",
                      channel: Optional[Channel] = None, count_as_followup: bool = True) -> AgentReply:
        """We reach out first (new lead or a follow-up). The consent and hours rules run before any model call.

        count_as_followup=False is for messages that are not a nudge, such as resuming a chat
        after an outage: the customer was waiting for us, so it must not count towards the
        "stop after 5 unanswered" limit.
        """
        started = time.perf_counter()
        lead = self.repo.get_lead(lead_id)
        if lead is None:
            raise LookupError(f"unknown lead {lead_id}")
        ch = channel or lead.consent.preferred_channel or Channel.WHATSAPP
        verdict = can_contact(lead, ch, self._now(), outbound=True)
        if not verdict.allowed:
            log.info("outbound to %s blocked: %s", lead_id, verdict.reason)
            return AgentReply(text="", lead_id=lead_id, suppressed=True, blocked_reason=verdict.reason)

        meter = _Meter()
        toolbox = ToolBox(self.repo, self.kb, lead_id, now_fn=self._now)
        gap = _gap_text(self.repo.last_message_at(lead_id), self._now())
        extra = (f"YOU are starting this message; the customer has not just written. Purpose: {purpose}. "
                 f"What to remember: {context_note or 'nothing special'}. Write ONE short, friendly message. "
                 "Do not repeat earlier pitches. Give them an easy way to reply or say they are not interested.")
        system = self._system_prompt(lead, gap, extra)
        messages = build_history(self.repo.get_messages(lead_id, limit=HISTORY_LIMIT))
        instruction = "(internal) Write the outreach message now."
        if messages and messages[-1]["role"] == "user":
            messages[-1]["content"] += "\n" + instruction
        else:
            messages.append({"role": "user", "content": instruction})

        tools_used: list = []
        try:
            text, results = self._run_loop(system, messages, toolbox, meter, tools_used)
            flags = self._check(text, results, "", lead)
            if flags:
                log.warning("outbound to %s not sent: draft failed the grounding check", lead_id)
                return AgentReply(text="", lead_id=lead_id, suppressed=True, grounding_flags=flags,
                                  blocked_reason="outreach draft failed the grounding check")
        except (LLMError, AgentLoopError) as e:
            log.error("outbound to %s failed: %s", lead_id, str(e)[:160])
            return AgentReply(text="", lead_id=lead_id, suppressed=True, degraded=True, blocked_reason=str(e))

        lead = self.repo.get_lead(lead_id)
        if count_as_followup:
            lead.unanswered_followups += 1
        advance_stage(lead)                              # a NEW lead we just wrote to is now CONTACTED
        self.repo.upsert_lead(lead)
        latency_ms = int((time.perf_counter() - started) * 1000)
        self._save(lead_id, "agent", text, ch, latency_ms=latency_ms, cost_usd=round(meter.cost, 6),
                   model=self.model, input_tokens=meter.tokens_in, output_tokens=meter.tokens_out,
                   llm_calls=meter.calls, outbound=True, tools_used=[t["name"] for t in tools_used])
        log.info("outbound sent: lead=%s channel=%s purpose=%s cost=$%.5f", lead_id, ch.value, purpose[:40], meter.cost)
        return AgentReply(text=text, lead_id=lead_id, tools_used=tools_used, latency_ms=latency_ms,
                          cost_usd=round(meter.cost, 6), input_tokens=meter.tokens_in,
                          output_tokens=meter.tokens_out, llm_calls=meter.calls)

    # --------------------------------------------------------------- internals
    def _run_loop(self, system, messages, toolbox, meter, tools_used) -> tuple[str, list]:
        results_this_run: list = []
        for _ in range(MAX_TOOL_STEPS):
            resp = self.llm.complete(system=system, messages=messages, tools=toolbox.schemas(),
                                     model=self.model, max_tokens=700)
            meter.add(resp)
            if not resp.tool_uses:
                if not resp.text:
                    raise AgentLoopError("model returned an empty answer")
                return resp.text, results_this_run
            messages.append({"role": "assistant", "content": resp.raw_content})
            blocks = []
            for tu in resp.tool_uses:
                out = toolbox.run(tu.name, tu.input)
                results_this_run.append(out)
                tools_used.append({"name": tu.name, "args": tu.input, "ok": bool(out.get("ok"))})
                blocks.append({"type": "tool_result", "tool_use_id": tu.id, "content": json.dumps(out)})
            messages.append({"role": "user", "content": blocks})
        raise AgentLoopError("tool loop did not finish")

    def _check(self, reply: str, tool_results: list, customer_text: str, lead: Lead) -> list[str]:
        known = [float(lead.monthly_bill_inr)] if lead.monthly_bill_inr else []
        return find_ungrounded(reply, tool_results, self.kb.catalog, customer_text, known)

    def _recover(self, toolbox: ToolBox, error: str, already_escalated: bool) -> tuple[str, bool]:
        """The model or API failed. Don't go silent: queue a resume, or hand over to a human."""
        if already_escalated:
            return DEGRADED_HUMAN, True
        when = next_window_start(self._now() + timedelta(minutes=30))
        r = toolbox.run("schedule_callback", {"when_iso": when.isoformat(), "reason": "AI unavailable, resume chat",
                                              "context_note": f"Previous reply failed ({error[:120]}). Pick up where the customer left off."})
        if r.get("ok"):
            return DEGRADED_RESUME, False
        toolbox.run("escalate_to_human", {"reason": f"AI unavailable and could not queue a retry: {error[:120]}", "priority": "normal"})
        return DEGRADED_HUMAN, True

    def _outcome(self, cls: Classification, tools_used, tool_results, escalated, degraded):
        names = [t["name"] for t in tools_used if t["ok"]]
        objections = []
        if cls.intent in (Intent.OBJECTION, Intent.COMPARING_COMPETITOR, Intent.DISCOUNT_REQUEST, Intent.UNDECIDED):
            objections.append(cls.intent.value)
        next_action = None
        if degraded:
            return "ai_failure_recovered", objections, "resume conversation after outage"
        if escalated:
            return "escalated_to_human", objections, "human to contact customer"
        if "book_site_survey" in names:
            return "survey_booked", objections, "site survey visit"
        if "schedule_callback" in names:
            return "callback_booked", objections, "follow up at the agreed time"
        if any(isinstance(r, dict) and r.get("decision") == "needs_human_approval" for r in tool_results):
            return "discount_above_authority", objections, "manager decision on discount"
        if cls.intent == Intent.NOT_INTERESTED:
            return "not_interested", objections, "close the lead unless they re-engage"
        mapping = {Intent.COMPARING_COMPETITOR: "comparing_competitor", Intent.UNDECIDED: "interested_undecided",
                   Intent.READY_TO_BUY: "ready_to_buy", Intent.OBJECTION: "objection_raised",
                   Intent.DISCOUNT_REQUEST: "discount_requested"}
        return mapping.get(cls.intent, "in_conversation"), objections, next_action

    def _summary(self, lead: Lead, customer_text: str, reply_text: str, outcome: str) -> str:
        template = (f"{lead.name or 'Lead'} ({lead.stage.value}): said \"{customer_text[:100]}\". "
                    f"Outcome: {outcome.replace('_', ' ')}.")
        if self.summarizer is None:
            return template
        try:
            resp = self.summarizer.complete(
                system="Write a 1-2 sentence sales-log summary of this exchange. Plain facts only.",
                model=settings.classifier_model, max_tokens=120,
                messages=[{"role": "user", "content": f"Customer: {customer_text}\nAgent: {reply_text}\nOutcome: {outcome}"}])
            return resp.text or template
        except LLMError:
            return template

    def _log_disposition(self, lead: Lead, summary: str, outcome: str, intents, objections, next_action) -> None:
        self.repo.add_disposition(Disposition(lead_id=lead.id, summary=summary, outcome=outcome,
                                              intents=intents, objections=objections, next_action=next_action,
                                              created_at=self._stamp()))
