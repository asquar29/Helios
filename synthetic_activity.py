"""Two weeks of synthetic sales activity, so the reports have something real to analyse.

Everything is invented and labelled as such; nothing here contacts anyone. Leads move
through realistic journeys (first contact, follow-ups, objections, surveys, quotes, token
payments, losses, opt-outs, escalations), and the agent's replies carry realistic cost,
latency and grounding signals.

A few patterns are PLANTED on purpose, so we can check that the report finds them by
itself instead of us reading them off a chart:
  1. Competitor objections cluster on the 5 kW system (SP-5K).
  2. Follow-up reply rates differ by channel: WhatsApp > SMS > email.
  3. Cities with frequent power cuts (Imphal, Guwahati, Lucknow) lean to the hybrid.
  4. A short AI/API outage in the last 24 hours.
  5. Some escalations are still waiting for a human.
"""
from __future__ import annotations

import random
import uuid
from datetime import datetime, timedelta, timezone

from agent import DEGRADED_RESUME, UNVERIFIED_FALLBACK
from config import settings
from llm import estimate_cost
from models import (Booking, Channel, Consent, Disposition, EngineDecision, FollowUp, Intent, Lead, LeadStage,
                    LossReason, Message, StageChange, utcnow)
from policy import next_window_start
from repository import Repository
from synthetic_leads import BILLS, CITIES, FIRST, LAST, SOURCES

from logger import get_logger

log = get_logger("synthetic_activity")

SYNTHETIC_SOURCE = "synthetic_history"      # the follow-up engine never messages these (see FollowUpEngine.skip_sources)
POWER_CUT_CITIES = {"Imphal", "Guwahati", "Lucknow"}
REPLY_RATE = {Channel.WHATSAPP: 0.22, Channel.SMS: 0.14, Channel.EMAIL: 0.04}
GAPS_H = settings.rules.default_followup_gaps_hours

CUSTOMER_LINES = {
    Intent.PRICE_QUESTION: ["How much would it cost for my house?", "What is the price of the 5 kW one?"],
    Intent.PRODUCT_QUESTION: ["Does it work in the monsoon?", "What warranty do the panels have?",
                              "How much roof space is needed?"],
    Intent.COMPARING_COMPETITOR: ["Another company quoted me much less.", "Why should I pick you over the local installer?"],
    Intent.OBJECTION: ["It's too expensive for us right now.", "Not sure it's worth it."],
    Intent.UNDECIDED: ["Let me think about it.", "I need to discuss with my family."],
    Intent.DISCOUNT_REQUEST: ["Can you give me 15% off?", "What's your best price? I want a discount."],
    Intent.NOT_INTERESTED: ["Not interested, thanks.", "No thank you, we decided against it."],
    Intent.OPT_OUT: ["Please stop messaging me."],
    Intent.COMPLAINT: ["Your team never came for the survey, this is the worst service."],
    Intent.READY_TO_BUY: ["Okay, let's go ahead."],
    Intent.CALLBACK_REQUEST: ["Please call me tomorrow evening."],
}


class _Gen:
    def __init__(self, repo: Repository, rng: random.Random, end: datetime):
        self.repo, self.rng, self.end = repo, rng, end

    # ------------------------------------------------------------------ helpers
    def msg(self, lead: Lead, role: str, text: str, at: datetime, ch: Channel, **kw) -> Message:
        m = Message(id=f"M-{uuid.uuid4().hex[:10]}", lead_id=lead.id, role=role, channel=ch, text=text,
                    created_at=at, **kw)
        self.repo.add_message(m)
        return m

    def agent_msg(self, lead: Lead, text: str, at: datetime, ch: Channel, outbound=False, **kw) -> Message:
        r = self.rng
        calls = r.choice([1, 2, 2, 3])
        tin, tout = calls * r.randint(2600, 4200), r.randint(60, 220) + (calls - 1) * 40
        model = settings.chat_model
        cost = estimate_cost(model, tin, tout) + (0 if outbound else estimate_cost(settings.classifier_model, 420, 25))
        lat = int(r.lognormvariate(8.0, 0.35)) + 600 * (calls - 1)          # ~3s median, long tail
        return self.msg(lead, "agent", text, at, ch, latency_ms=lat, cost_usd=round(cost, 6), model=model,
                        input_tokens=tin, output_tokens=tout, llm_calls=calls, outbound=outbound, **kw)

    def decision(self, lead: Lead, action: str, reason: str, at: datetime, ch: Channel | None = None):
        self.repo.add_decision(EngineDecision(lead_id=lead.id, action=action, reason=reason, channel=ch,
                                              created_at=at))

    def disp(self, lead: Lead, at: datetime, outcome: str, intents=(), objections=(), next_action=None, summary=""):
        self.repo.add_disposition(Disposition(lead_id=lead.id, summary=summary or f"{lead.name}: {outcome.replace('_', ' ')}.",
                                              outcome=outcome, intents=list(intents), objections=list(objections),
                                              next_action=next_action, created_at=at))

    def stage(self, lead: Lead, st: LeadStage, at: datetime):
        lead.stage = st
        lead.stage_history.append(StageChange(stage=st, at=at))

    def escalate(self, lead: Lead, at: datetime, reason: str, priority="normal"):
        self.stage(lead, LeadStage.ESCALATED, at)
        self.msg(lead, "system", f"ESCALATED priority={priority}: {reason}", at, Channel.WEB_CHAT)
        if self.rng.random() < 0.6:                                         # a human picked it up
            t = at + timedelta(hours=self.rng.uniform(1, 20))
            if t < self.end:
                self.msg(lead, "human", "Hi, this is Ravi from SunPeak. I'm taking over personally.", t, Channel.WHATSAPP)

    def window(self, t: datetime) -> datetime:
        return next_window_start(t).astimezone(timezone.utc)

    # ------------------------------------------------------------------ journey
    def lead(self, i: int) -> None:
        r, end = self.rng, self.end
        created = end - timedelta(days=r.uniform(0, 14))
        city = r.choice(CITIES)
        cuts = r.random() < (0.7 if city in POWER_CUT_CITIES else 0.1)
        consent = r.choice([[Channel.WHATSAPP, Channel.SMS]] * 5 + [[Channel.WHATSAPP]] * 2 +
                           [[Channel.EMAIL]] + [[Channel.SMS, Channel.EMAIL]] + [[]])
        name = f"{r.choice(FIRST)} {r.choice(LAST)}"
        r.choice(SOURCES)            # drawn but unused: keeps the random sequence (and the tested dataset) unchanged
        lead = Lead(id=f"L-syn-{i:03d}", name=name, city=city, source=SYNTHETIC_SOURCE,
                    phone=f"+9198{r.randint(10_000_000, 99_999_999)}", monthly_bill_inr=r.choice(BILLS),
                    consent=Consent(allowed_channels=consent, preferred_channel=consent[0] if consent else None),
                    created_at=created, stage_history=[StageChange(stage=LeadStage.NEW, at=created)])
        if not consent:
            self.repo.upsert_lead(lead)                                     # no consent: we wait for them
            return
        self.decision(lead, "plan", "new lead, never contacted", created, consent[0])
        t = self.window(created + timedelta(minutes=5))
        if t >= end:
            self.repo.upsert_lead(lead)
            return
        ch = consent[0]
        self.agent_msg(lead, f"Hi {name.split()[0]}, this is Sunny from SunPeak Solar. What's your monthly bill?",
                       t, ch, outbound=True)
        self.decision(lead, "send", "nudge: first_contact", t, ch)
        self.stage(lead, LeadStage.CONTACTED, t)

        # Did they reply to the first message, or to one of the follow-ups?
        replied_at = t + timedelta(hours=r.uniform(0.2, 6)) if r.random() < 0.55 else None
        sends, ignored = 0, {c: 0 for c in consent}
        while replied_at is None and sends < 5:
            t = self.window(t + timedelta(hours=GAPS_H[sends]))
            if t >= end:
                self.repo.add_followup(FollowUp(id=f"F-{uuid.uuid4().hex[:8]}", lead_id=lead.id, due_at=t,
                                                channel=ch, reason="nudge: checkin", context_note="synthetic"))
                break
            if ignored.get(ch, 0) >= 2 and len(consent) > 1:                # same rule as the engine
                ch = min(consent, key=lambda c: ignored[c])
            sends += 1
            self.agent_msg(lead, "Just checking in about your solar enquiry.", t, ch, outbound=True)
            self.decision(lead, "send", f"nudge: follow-up {sends}", t, ch)
            ignored[ch] = ignored.get(ch, 0) + 1
            if r.random() < REPLY_RATE[ch]:
                replied_at = t + timedelta(hours=r.uniform(0.3, 20))
        lead.unanswered_followups = 0 if replied_at else sends
        if replied_at is None:
            if sends >= 5 and t + timedelta(hours=GAPS_H[-1]) < end:
                self.decision(lead, "stop", "no reply to 5 follow-ups", t + timedelta(hours=GAPS_H[-1]))
                lead.loss_reason = LossReason.NO_RESPONSE
                self.stage(lead, LeadStage.LOST, t + timedelta(hours=GAPS_H[-1]))
                self.disp(lead, t + timedelta(hours=GAPS_H[-1]), "lost_no_response")
            self.repo.upsert_lead(lead)
            return
        if replied_at >= end:
            self.repo.upsert_lead(lead)
            return
        self.conversation(lead, replied_at, ch, cuts)
        self.repo.upsert_lead(lead)

    def conversation(self, lead: Lead, t: datetime, ch: Channel, cuts: bool) -> None:
        r, end = self.rng, self.end
        bill = lead.monthly_bill_inr
        product = ("SP-HYB5" if cuts and r.random() < 0.8 else
                   "SP-3K" if bill < 3500 else "SP-5K" if bill <= 6000 else "SP-8K")
        lead.interested_product_ids = [product]
        lead.has_frequent_power_cuts = cuts
        lead.owns_house = r.random() < 0.85

        # Opening exchange: a question, answered by the agent.
        q = r.choice([Intent.PRICE_QUESTION, Intent.PRODUCT_QUESTION])
        self.turn(lead, t, ch, q, "in_conversation")

        # The main reaction. Competitor objections are planted on SP-5K (pattern 1).
        w = {Intent.COMPARING_COMPETITOR: 0.60 if product == "SP-5K" else 0.08, Intent.OBJECTION: 0.16,
             Intent.UNDECIDED: 0.22, Intent.DISCOUNT_REQUEST: 0.12, Intent.READY_TO_BUY: 0.12,
             Intent.NOT_INTERESTED: 0.08, Intent.OPT_OUT: 0.04, Intent.COMPLAINT: 0.02}
        intent = r.choices(list(w), weights=list(w.values()))[0]
        t2 = t + timedelta(minutes=r.uniform(3, 90))
        if t2 >= end:
            return
        objection = intent.value if intent in (Intent.COMPARING_COMPETITOR, Intent.OBJECTION, Intent.UNDECIDED,
                                               Intent.DISCOUNT_REQUEST) else None

        if lead.owns_house:
            self.stage(lead, LeadStage.QUALIFIED, t2)
        if intent == Intent.OPT_OUT:
            self.msg(lead, "customer", CUSTOMER_LINES[intent][0], t2, ch, intent=intent)
            self.agent_msg(lead, "Understood. I won't contact you again.", t2 + timedelta(seconds=2), ch)
            lead.consent.opted_out, lead.consent.opted_out_at = True, t2
            self.stage(lead, LeadStage.OPTED_OUT, t2)
            self.disp(lead, t2, "opted_out", [intent])
            return
        if intent == Intent.COMPLAINT:
            self.turn(lead, t2, ch, intent, "escalated_to_human")
            self.escalate(lead, t2, "complaint, sentiment -0.8", "high")
            return
        if intent == Intent.NOT_INTERESTED:
            self.turn(lead, t2, ch, intent, "not_interested")
            lead.loss_reason = r.choice([LossReason.PRICE, LossReason.TIMING, LossReason.COMPETITOR, LossReason.OTHER])
            self.stage(lead, LeadStage.LOST, t2 + timedelta(hours=1))
            return
        if intent == Intent.DISCOUNT_REQUEST:
            self.msg(lead, "system", f"DISCOUNT_CHECK product={product} requested=15% decision=needs_human_approval "
                                     f"offered=3%", t2, Channel.WEB_CHAT)
            self.turn(lead, t2, ch, intent, "discount_above_authority", objection)
            if r.random() < 0.5:
                esc_at = t2 + timedelta(days=r.uniform(1, 3))
                if esc_at < end:                                 # history never reaches past its end
                    self.escalate(lead, esc_at, "customer insists on 15% off")
                return
        else:
            self.turn(lead, t2, ch, intent, {Intent.UNDECIDED: "callback_booked",
                                             Intent.COMPARING_COMPETITOR: "comparing_competitor",
                                             Intent.OBJECTION: "objection_raised",
                                             Intent.READY_TO_BUY: "ready_to_buy"}[intent], objection)

        if lead.stage != LeadStage.QUALIFIED:
            if r.random() < 0.5:
                lead.loss_reason = LossReason.NOT_ELIGIBLE
                self.stage(lead, LeadStage.LOST, t2 + timedelta(hours=2))
                self.disp(lead, t2 + timedelta(hours=2), "lost", summary=f"{lead.name}: tenant, owner not interested.")
            return

        # Survey -> quote -> token. Each step only if its date has already passed.
        p_survey = {Intent.READY_TO_BUY: 0.9, Intent.COMPARING_COMPETITOR: 0.3}.get(intent, 0.5)
        if r.random() > p_survey:
            if intent == Intent.UNDECIDED:
                self.repo.add_followup(FollowUp(id=f"F-{uuid.uuid4().hex[:8]}", lead_id=lead.id,
                                                due_at=max(end, t2) + timedelta(days=1), channel=ch,
                                                reason="callback: wants to think", context_note="synthetic"))
            return
        booked_at = t2 + timedelta(minutes=r.uniform(5, 60))
        if booked_at >= end:
            return
        slot = self.window(booked_at + timedelta(days=r.uniform(1, 3)))
        self.repo.add_booking(Booking(id=f"B-{uuid.uuid4().hex[:8]}", lead_id=lead.id, slot_at=slot))
        self.stage(lead, LeadStage.SURVEY_BOOKED, booked_at)
        self.disp(lead, booked_at, "survey_booked", next_action="site survey visit")
        quote_at = slot + timedelta(days=1)
        if quote_at >= end or r.random() > 0.85:
            return
        self.stage(lead, LeadStage.QUOTE_SENT, quote_at)
        self.disp(lead, quote_at, "quote_sent", next_action="follow up on the quote",
                  summary=f"{lead.name}: quote sent for {product}.")
        decided = quote_at + timedelta(days=r.uniform(1, 5))
        if decided >= end:
            return
        x = r.random()
        if x < 0.42:
            self.stage(lead, LeadStage.CONVERTED, decided)
            self.msg(lead, "system", f"TOKEN_PAID amount={settings.rules.token_amount_inr}", decided, Channel.WEB_CHAT)
            self.disp(lead, decided, "converted", next_action="installation")
        elif x < 0.72:
            lead.loss_reason = LossReason.COMPETITOR if intent == Intent.COMPARING_COMPETITOR else LossReason.PRICE
            self.stage(lead, LeadStage.LOST, decided)
            self.disp(lead, decided, "lost", summary=f"{lead.name}: chose not to proceed after the quote.")

    def turn(self, lead: Lead, t: datetime, ch: Channel, intent: Intent, outcome: str, objection=None):
        """One customer message and the agent's reply, with realistic AI quality signals."""
        r = self.rng
        self.msg(lead, "customer", r.choice(CUSTOMER_LINES[intent]), t, ch, intent=intent,
                 sentiment=-0.8 if intent == Intent.COMPLAINT else round(r.uniform(-0.2, 0.6), 2))
        at = t + timedelta(seconds=r.uniform(2, 9))
        x = r.random()
        if x < 0.01:
            self.agent_msg(lead, UNVERIFIED_FALLBACK, at, ch, retries=1,
                           grounding_flags=["amount 'Rs 2,50,000' is not backed by the catalog", "fallback_used"])
        elif x < 0.07:
            self.agent_msg(lead, "Here are the details you asked for.", at, ch, retries=1,
                           grounding_flags=["amount 'Rs 2,75,000' is not backed by the catalog or a tool result"])
        else:
            self.agent_msg(lead, "Here are the details you asked for.", at, ch)
        self.disp(lead, at, outcome, [intent], [objection] if objection else [],
                  summary=f"{lead.name} ({lead.stage.value}): {intent.value.replace('_', ' ')}. "
                          f"Outcome: {outcome.replace('_', ' ')}.")


    def outage(self, n: int = 5) -> None:
        """Pattern 4: a 40-minute model/API outage about 19 hours ago. Customers who wrote then got
        the honest holding message, and their chats were queued to resume."""
        start = self.end - timedelta(hours=19)
        for i in range(n):
            lead = Lead(id=f"L-syn-out-{i}", name=f"{self.rng.choice(FIRST)} {self.rng.choice(LAST)}",
                        city=self.rng.choice(CITIES), source=SYNTHETIC_SOURCE,
                        consent=Consent(allowed_channels=[Channel.WHATSAPP], preferred_channel=Channel.WHATSAPP),
                        created_at=start - timedelta(hours=2),
                        stage_history=[StageChange(stage=LeadStage.NEW, at=start - timedelta(hours=2))])
            t = start + timedelta(minutes=8 * i)
            self.msg(lead, "customer", "Hi, what does a 3 kW system cost?", t, Channel.WHATSAPP,
                     intent=Intent.PRICE_QUESTION)
            self.agent_msg(lead, DEGRADED_RESUME, t + timedelta(seconds=31), Channel.WHATSAPP, degraded=True)
            self.disp(lead, t, "ai_failure_recovered", [Intent.PRICE_QUESTION],
                      next_action="resume conversation after outage")
            self.stage(lead, LeadStage.CONTACTED, t)
            self.repo.upsert_lead(lead)


def build_activity(repo: Repository, n: int = 300, seed: int = 42, end: datetime | None = None) -> int:
    """Write n synthetic leads with up to 14 days of history ending at `end`, plus the planted outage."""
    g = _Gen(repo, random.Random(seed), end or utcnow())
    for i in range(n):
        g.lead(i)
    g.outage()
    log.info("synthetic activity built: %d leads, 14 days ending %s", n, g.end.isoformat(timespec="minutes"))
    return n
