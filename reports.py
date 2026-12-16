"""Step 6: the reporting layer. Turns conversations into numbers, numbers into insights,
and insights into a daily management report that arrives on its own.

Three layers, kept separate on purpose:

1. collect()   -> Report: plain numbers, all computed from the database. No opinions.
2. insights()  -> rules that look for patterns and problems in those numbers. Each insight
                  carries its evidence and ONE recommended action. Rules, not a model: a
                  manager can ask "why did it say that?" and get an exact answer, and the
                  same data always gives the same report.
3. summary     -> a short executive paragraph. Written from a template by default. If a model
                  is given, it writes the paragraph instead, and every number in its text must
                  appear in the report's own facts, otherwise we fall back to the template.

Time windows: "today" means the last 24 hours, compared with the average day of the 7
before it. Patterns (objections, channels, AI quality) use the last 7 days, which gives
enough data to mean something. The funnel is a snapshot of every lead in the system.
"""
from __future__ import annotations

import json
import os
import re
import smtplib
import statistics
import urllib.request
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta, timezone
from email.message import EmailMessage
from pathlib import Path
from typing import Optional

from config import settings
from models import (TERMINAL_STAGES, Channel, Intent, Lead, LeadStage, Message, utcnow)
from policy import to_ist
from qualification import score_lead
from repository import Repository

from logger import get_logger

log = get_logger("reports")

HERE = Path(__file__).parent

DAY = timedelta(days=1)
TREND_DAYS = 7
HISTORY_DAYS = 14
HOT_SCORE = 0.6

# The funnel, in order. "Replied" is not a stage: it means the customer wrote to us at least once.
STAGE_ORDER = [LeadStage.NEW, LeadStage.CONTACTED, LeadStage.QUALIFIED, LeadStage.SURVEY_BOOKED,
               LeadStage.QUOTE_SENT, LeadStage.NEGOTIATING, LeadStage.CONVERTED]
FUNNEL_STEPS = ["Leads", "Contacted", "Replied", "Qualified", "Survey booked", "Quote sent", "Converted"]

OBJECTION_LABELS = {"comparing_competitor": "Comparing a competitor", "objection": "Price / value doubt",
                    "undecided": "Undecided, needs time", "discount_request": "Asked for a discount"}
CHANNEL_LABELS = {"whatsapp": "WhatsApp", "sms": "SMS", "email": "Email", "voice": "Voice", "web_chat": "Web chat"}
LOSS_LABELS = {"price": "Price", "competitor": "Chose a competitor", "timing": "Timing", "not_eligible": "Not eligible",
               "no_response": "Never replied", "trust": "Trust", "other": "Other"}


def _aware(dt: datetime) -> datetime:
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


def _pct(a: float, b: float) -> Optional[float]:
    return round(100 * a / b, 1) if b else None


def fmt_wait(hours: float) -> str:
    return f"{hours / 24:.1f} days" if hours >= 48 else f"{hours:g}h"


def _fmt_pct(v: Optional[float]) -> str:
    return "n/a" if v is None else f"{v:g}%"


# ======================================================================= data
@dataclass
class Insight:
    severity: str              # high | medium | info
    title: str
    evidence: str
    action: str


@dataclass
class Report:
    generated_at: datetime
    period_start: datetime
    period_end: datetime
    data_note: str = ""
    kpis: list = field(default_factory=list)              # [{key,label,today,avg7,unit}]
    funnel: list = field(default_factory=list)            # [{step,count,rate_from_prev}]
    stages_now: dict = field(default_factory=dict)
    intents: list = field(default_factory=list)           # [(label, n)]
    objections: list = field(default_factory=list)        # [(key, label, n)]
    objections_by_product: dict = field(default_factory=dict)
    products: list = field(default_factory=list)          # [{id,name,interested,surveys,converted,discounts,competitor}]
    demand_by_city: dict = field(default_factory=dict)    # city -> {product: n}
    lost: list = field(default_factory=list)              # [(label, n)]
    opted_out_7d: int = 0
    followups: dict = field(default_factory=dict)
    ai: dict = field(default_factory=dict)
    waiting_for_human: list = field(default_factory=list)
    recommendations: list = field(default_factory=list)
    lead_rows: list = field(default_factory=list)
    daily: list = field(default_factory=list)             # [{date,new,conversations,surveys,conversions}]
    no_consent_leads: int = 0
    quotes_idle: list = field(default_factory=list)
    insights: list = field(default_factory=list)
    summary: str = ""
    summary_source: str = "template"

    def to_json(self) -> str:
        return json.dumps(asdict(self), default=str, indent=1)


# ==================================================================== collect
def _furthest(lead: Lead) -> int:
    stages = [s.stage for s in lead.stage_history] + [lead.stage]
    return max((STAGE_ORDER.index(s) for s in stages if s in STAGE_ORDER), default=0)


def _entered(lead: Lead, stage: LeadStage, start: datetime, end: datetime) -> bool:
    return any(s.stage == stage and start <= _aware(s.at) < end for s in lead.stage_history)


def collect(repo: Repository, now: Optional[datetime] = None, data_note: str = "") -> Report:
    now = now or utcnow()
    day0, trend0, hist0 = now - DAY, now - TREND_DAYS * DAY, now - HISTORY_DAYS * DAY
    leads = repo.list_leads()
    by_id = {l.id: l for l in leads}
    msgs = repo.messages_between(now - (HISTORY_DAYS + 1) * DAY, now)
    disps = repo.dispositions_between(hist0, now)
    decisions = [d for d in repo.get_decisions() if _aware(d.created_at) >= hist0 and _aware(d.created_at) < now]
    pending = repo.all_pending_followups()
    rep = Report(generated_at=now, period_start=day0, period_end=now, data_note=data_note)

    cust_msgs = [m for m in msgs if m.role == "customer"]
    agent_msgs = [m for m in msgs if m.role == "agent"]
    replied_ids = {m.lead_id for m in repo.messages_between(None, now) if m.role == "customer"}

    # ----------------------------------------------------------- KPIs: today vs average day
    def count_in(start, end):
        cm = [m for m in cust_msgs if start <= _aware(m.created_at) < end]
        sends = [d for d in decisions if d.action == "send" and start <= _aware(d.created_at) < end]
        cost = sum(m.cost_usd or 0 for m in agent_msgs if start <= _aware(m.created_at) < end)
        return {
            "new_leads": sum(start <= _aware(l.created_at) < end for l in leads),
            "conversations": len({m.lead_id for m in cm}),
            "followups_sent": len(sends),
            "qualified": sum(_entered(l, LeadStage.QUALIFIED, start, end) for l in leads),
            "surveys": sum(_entered(l, LeadStage.SURVEY_BOOKED, start, end) for l in leads),
            "conversions": sum(_entered(l, LeadStage.CONVERTED, start, end) for l in leads),
            "escalations": sum(_entered(l, LeadStage.ESCALATED, start, end) for l in leads),
            "opt_outs": sum(_entered(l, LeadStage.OPTED_OUT, start, end) for l in leads),
            "ai_cost": round(cost, 4),
        }
    today = count_in(day0, now)
    prev = [count_in(now - (i + 1) * DAY, now - i * DAY) for i in range(1, TREND_DAYS + 1)]
    labels = {"new_leads": "New leads", "conversations": "Customers who wrote", "followups_sent": "Follow-ups sent",
              "qualified": "Newly qualified", "surveys": "Site surveys booked", "conversions": "Token payments",
              "escalations": "Handed to a human", "opt_outs": "Opt-outs", "ai_cost": "AI cost (USD)"}
    for k, label in labels.items():
        avg = round(sum(p[k] for p in prev) / len(prev), 2 if k == "ai_cost" else 1)
        rep.kpis.append({"key": k, "label": label, "today": today[k], "avg7": avg})

    # --------------------------------------------------------------------- funnel snapshot
    reached = [len(leads),
               sum(_furthest(l) >= 1 for l in leads),
               sum(l.id in replied_ids or _furthest(l) >= 2 for l in leads),
               sum(_furthest(l) >= 2 for l in leads),
               sum(_furthest(l) >= 3 for l in leads),
               sum(_furthest(l) >= 4 for l in leads),
               sum(_furthest(l) >= 6 for l in leads)]
    for i, (step, n) in enumerate(zip(FUNNEL_STEPS, reached)):
        rep.funnel.append({"step": step, "count": n, "rate_from_prev": _pct(n, reached[i - 1]) if i else None})
    rep.stages_now = dict(Counter(l.stage.value for l in leads))

    # ------------------------------------------------------------- intents and objections (7d)
    cm7 = [m for m in cust_msgs if _aware(m.created_at) >= trend0]
    rep.intents = [(i.value.replace("_", " "), n) for i, n in Counter(m.intent for m in cm7 if m.intent).most_common()]
    d7 = [d for d in disps if _aware(d.created_at) >= trend0]
    obj = Counter(o for d in d7 for o in d.objections)
    rep.objections = [(k, OBJECTION_LABELS.get(k, k), n) for k, n in obj.most_common()]
    by_prod: dict = defaultdict(Counter)
    for d in d7:
        lead = by_id.get(d.lead_id)
        for o in d.objections:
            for p in (lead.interested_product_ids if lead else []) or ["unknown"]:
                by_prod[p][o] += 1
    rep.objections_by_product = {p: dict(c) for p, c in by_prod.items()}

    # ------------------------------------------------------------------- product demand
    from knowledge import KnowledgeBase                          # local: reading the catalog only here
    catalog = KnowledgeBase().products
    discounts = Counter()
    for m in msgs:
        if m.role == "system" and m.text.startswith("DISCOUNT_CHECK") and _aware(m.created_at) >= trend0:
            hit = re.search(r"product=(\S+)", m.text)
            if hit:
                discounts[hit.group(1)] += 1
    for pid, p in catalog.items():
        interested = [l for l in leads if pid in l.interested_product_ids]
        if not interested and pid == "SP-AMC":
            continue
        rep.products.append({
            "id": pid, "name": p["name"], "price_inr": p["price_inr"], "interested": len(interested),
            "surveys": sum(_furthest(l) >= 3 for l in interested),
            "converted": sum(_furthest(l) >= 6 for l in interested),
            "discount_requests_7d": discounts[pid],
            "competitor_objections_7d": rep.objections_by_product.get(pid, {}).get("comparing_competitor", 0)})
    rep.products.sort(key=lambda x: -x["interested"])
    city = defaultdict(Counter)
    for l in leads:
        for p in l.interested_product_ids:
            city[l.city or "unknown"][p] += 1
    rep.demand_by_city = {c: dict(v) for c, v in sorted(city.items(), key=lambda kv: -sum(kv[1].values()))}

    # ------------------------------------------------------------------- lost and opted out
    lost7 = [l for l in leads if _entered(l, LeadStage.LOST, trend0, now)]
    rep.lost = [(LOSS_LABELS.get(k, k), n) for k, n in
                Counter(l.loss_reason.value if l.loss_reason else "other" for l in lost7).most_common()]
    rep.opted_out_7d = sum(_entered(l, LeadStage.OPTED_OUT, trend0, now) for l in leads)
    rep.no_consent_leads = sum(1 for l in leads if l.stage == LeadStage.NEW and not l.consent.allowed_channels
                               and not l.consent.opted_out)

    # --------------------------------------------------------------------- follow-ups (7d)
    cust_times = defaultdict(list)
    for m in cust_msgs:
        cust_times[m.lead_id].append(_aware(m.created_at))
    by_ch = defaultdict(lambda: [0, 0])
    sends7 = [d for d in decisions if d.action == "send" and _aware(d.created_at) >= trend0]
    for d in sends7:
        t = _aware(d.created_at)
        ch = d.channel.value if d.channel else "unknown"
        by_ch[ch][0] += 1
        if any(t < c <= t + timedelta(hours=72) for c in cust_times[d.lead_id]):
            by_ch[ch][1] += 1
    sent, replied = sum(v[0] for v in by_ch.values()), sum(v[1] for v in by_ch.values())
    rep.followups = {
        "sent_7d": sent, "replied_within_72h": replied, "reply_rate": _pct(replied, sent),
        "by_channel": {ch: {"sent": s, "replied": r, "rate": _pct(r, s)} for ch, (s, r) in
                       sorted(by_ch.items(), key=lambda kv: -kv[1][0])},
        "stopped_7d": sum(1 for d in decisions if d.action == "stop" and _aware(d.created_at) >= trend0),
        "engine_escalations_7d": sum(1 for d in decisions if d.action == "escalate" and _aware(d.created_at) >= trend0),
        "due_next_24h": sum(1 for f in pending if _aware(f.due_at) < now + DAY),
        "pending_total": len(pending)}

    # ------------------------------------------------------------------- AI performance (7d)
    a7 = [m for m in agent_msgs if _aware(m.created_at) >= trend0]
    replies7 = [m for m in a7 if not m.outbound]
    lat = sorted(m.latency_ms for m in replies7 if m.latency_ms is not None)
    cost7 = sum(m.cost_usd or 0 for m in a7)
    conv7 = len({m.lead_id for m in cm7})
    qual7 = sum(_entered(l, LeadStage.QUALIFIED, trend0, now) for l in leads)
    won7 = sum(_entered(l, LeadStage.CONVERTED, trend0, now) for l in leads)
    caught = [m for m in replies7 if m.grounding_flags]
    a24 = [m for m in agent_msgs if _aware(m.created_at) >= day0 and not m.outbound]
    rep.ai = {
        "replies_7d": len(replies7), "outbound_7d": len(a7) - len(replies7),
        "latency_p50_ms": int(statistics.median(lat)) if lat else None,
        "latency_p95_ms": lat[min(len(lat) - 1, int(0.95 * len(lat)))] if lat else None,
        "cost_7d_usd": round(cost7, 3),
        "cost_per_message_usd": round(cost7 / len(a7), 4) if a7 else None,
        "cost_per_conversation_usd": round(cost7 / conv7, 4) if conv7 else None,
        "cost_per_qualified_usd": round(cost7 / qual7, 3) if qual7 else None,
        "cost_per_conversion_usd": round(cost7 / won7, 2) if won7 else None,
        "tokens_7d": sum((m.input_tokens or 0) + (m.output_tokens or 0) for m in a7),
        "degraded_7d": sum(m.degraded for m in replies7),
        "degraded_rate_7d": _pct(sum(m.degraded for m in replies7), len(replies7)),
        "degraded_24h": sum(m.degraded for m in a24), "replies_24h": len(a24),
        "degraded_rate_24h": _pct(sum(m.degraded for m in a24), len(a24)),
        "degraded_times_24h": [f"{to_ist(_aware(m.created_at)):%H:%M}" for m in a24 if m.degraded][:6],
        "grounding_caught_7d": len(caught), "grounding_rate_7d": _pct(len(caught), len(replies7)),
        "fallback_to_human_7d": sum("fallback_used" in m.grounding_flags for m in caught),
        "models": dict(Counter(m.model for m in a7 if m.model)),
    }

    # ------------------------------------------------------- escalations waiting for a person
    all_msgs_by_lead = defaultdict(list)
    for m in repo.messages_between(None, now):
        all_msgs_by_lead[m.lead_id].append(m)
    for l in leads:
        if l.stage != LeadStage.ESCALATED:
            continue
        lm = all_msgs_by_lead[l.id]
        esc = [m for m in lm if m.role == "system" and m.text.startswith("ESCALATED")]
        if not esc:
            continue
        t = _aware(esc[-1].created_at)
        if any(m.role == "human" and _aware(m.created_at) > t for m in lm):
            continue
        reason = esc[-1].text.split(":", 1)[-1].strip()
        rep.waiting_for_human.append({"lead_id": l.id, "name": l.name, "city": l.city, "reason": reason[:120],
                                      "priority": "high" if "priority=high" in esc[-1].text else "normal",
                                      "hours_waiting": round((now - t).total_seconds() / 3600, 1)})
    rep.waiting_for_human.sort(key=lambda w: (w["priority"] != "high", -w["hours_waiting"]))

    # ------------------------------------------------------------- recommendations (per lead)
    pend_by_lead = defaultdict(list)
    for f in pending:
        pend_by_lead[f.lead_id].append(f)
    last_activity = {lid: max(_aware(m.created_at) for m in ms) for lid, ms in all_msgs_by_lead.items() if ms}
    recs = []
    for w in rep.waiting_for_human:
        recs.append({"lead_id": w["lead_id"], "name": w["name"], "priority": "high" if w["hours_waiting"] > 24 else w["priority"],
                     "action": "Assign a person and call today",
                     "why": f"handed over {fmt_wait(w['hours_waiting'])} ago, no human reply yet ({w['reason'][:60]})"})
    for l in leads:
        if l.stage in TERMINAL_STAGES or l.stage == LeadStage.ESCALATED:
            continue
        lm = all_msgs_by_lead[l.id]
        intents = {m.intent for m in lm if m.intent}
        s = score_lead(l, intents)
        idle = (now - last_activity[l.id]).days if l.id in last_activity else None
        if l.stage == LeadStage.QUOTE_SENT and idle is not None and idle >= 5:
            rep.quotes_idle.append(l.id)
            recs.append({"lead_id": l.id, "name": l.name, "priority": "medium",
                         "action": "Sales call about the quote",
                         "why": f"quote sent, {idle} days without a reply (score {s})"})
        elif s >= HOT_SCORE and idle is not None and idle >= 3 and not pend_by_lead[l.id]:
            recs.append({"lead_id": l.id, "name": l.name, "priority": "medium",
                         "action": "Personal call: hot lead going cold",
                         "why": f"score {s}, quiet for {idle} days, nothing planned"})
    order = {"high": 0, "medium": 1, "normal": 1, "info": 2}
    rep.recommendations = sorted(recs, key=lambda r: order.get(r["priority"], 2))[:12]

    # ---------------------------------------------------------- lead-level summaries (7d active)
    last_disp = {}
    for d in repo.dispositions_between(None, now):
        last_disp[d.lead_id] = d
    objs_by_lead = defaultdict(set)
    for d in disps:
        objs_by_lead[d.lead_id].update(d.objections)
    waiting_ids = {w["lead_id"] for w in rep.waiting_for_human}
    for l in leads:
        if l.id not in last_activity or last_activity[l.id] < trend0:
            continue
        intents = {m.intent for m in all_msgs_by_lead[l.id] if m.intent}
        nxt = min(pend_by_lead[l.id], key=lambda f: f.due_at, default=None)
        if l.id in waiting_ids:
            next_action = "waiting for a human"
        elif nxt:
            next_action = f"{nxt.reason.split(':')[0]} {to_ist(_aware(nxt.due_at)):%a %d %b %H:%M}"
        elif l.stage in TERMINAL_STAGES:
            next_action = "closed"
        else:
            next_action = (last_disp[l.id].next_action if l.id in last_disp and last_disp[l.id].next_action else "-")
        rep.lead_rows.append({
            "lead_id": l.id, "name": l.name, "city": l.city, "stage": l.stage.value,
            "score": score_lead(l, intents) if l.stage not in TERMINAL_STAGES else None,
            "product": ", ".join(l.interested_product_ids) or "-",
            "objections": ", ".join(OBJECTION_LABELS.get(o, o) for o in sorted(objs_by_lead[l.id])) or "-",
            "summary": last_disp[l.id].summary if l.id in last_disp else "-",
            "disposition": last_disp[l.id].outcome.replace("_", " ") if l.id in last_disp else "-",
            "next_action": next_action,
            "last_activity": f"{to_ist(last_activity[l.id]):%d %b %H:%M}"})
    rep.lead_rows.sort(key=lambda r: (r["score"] is None, -(r["score"] or 0)))

    # ------------------------------------------------------------------ 14-day daily series
    for i in range(HISTORY_DAYS - 1, -1, -1):
        s, e = now - (i + 1) * DAY, now - i * DAY
        c = count_in(s, e)
        rep.daily.append({"date": f"{to_ist(e):%d %b}", "new": c["new_leads"], "conversations": c["conversations"],
                          "surveys": c["surveys"], "conversions": c["conversions"]})

    rep.insights = insights(rep)
    rep.summary = template_summary(rep)
    log.info("report collected: %d leads, %d insights (%s)", len(leads), len(rep.insights),
             ", ".join(i.severity for i in rep.insights) or "none")
    return rep


# =================================================================== insights
_OBJECTION_ACTIONS = {
    "comparing_competitor": ("Add a like-for-like comparison for {p} to the knowledge base (panel and inverter "
                             "warranty, what the price includes, AMC), and have sales check competitor pricing for {p}."),
    "objection": "Lead with payback and EMI, offer the smaller system, and get subsidy confirmed by an advisor faster.",
    "undecided": "Offer the free, no-obligation survey earlier in the chat, and let the customer pick the callback time.",
    "discount_request": ("Agree a manager-approved alternative to price cuts (for example, first-year AMC free) "
                         "so the agent can offer it without escalating."),
}
_FUNNEL_ACTIONS = {
    "Contacted": "Check consent capture on the lead forms and that the follow-up scheduler is running.",
    "Replied": "Test a shorter first message with one easy question, and send it at the hour leads usually reply.",
    "Qualified": "Ask for the monthly bill and home ownership earlier, one question at a time.",
    "Survey booked": "Offer two concrete survey slots in the same message as the recommendation.",
    "Quote sent": "Send quotes within 24 hours of the survey; track survey-to-quote time.",
    "Converted": "Call every customer 2 days after the quote; prepare EMI options before the call.",
}


def insights(r: Report) -> list[Insight]:
    out: list[Insight] = []
    kp = {k["key"]: k for k in r.kpis}

    # 1. People waiting on us: the most urgent thing a manager can fix today.
    if r.waiting_for_human:
        oldest = max(w["hours_waiting"] for w in r.waiting_for_human)
        out.append(Insight("high" if oldest > 24 else "medium",
                           f"{len(r.waiting_for_human)} customers are waiting for a human",
                           f"Oldest has waited {fmt_wait(oldest)}; "
                           f"{sum(w['priority'] == 'high' for w in r.waiting_for_human)} are high priority (complaints).",
                           "Assign an owner to each today. Target: every handover answered within 4 working hours."))

    # 2. AI outage in the last 24h.
    ai = r.ai
    if ai.get("degraded_24h", 0) >= 3 or (ai.get("degraded_rate_24h") or 0) >= 5:
        out.append(Insight("high", "AI failures in the last 24 hours",
                           f"{ai['degraded_24h']} of {ai['replies_24h']} replies ({_fmt_pct(ai['degraded_rate_24h'])}) "
                           f"fell back to the holding message, around {', '.join(ai['degraded_times_24h'][:3])} IST. "
                           "Each conversation was queued to resume automatically.",
                           "Check the provider status and error logs for that window; confirm the resumed chats "
                           "were answered. If it repeats, add a fallback model."))

    # 3. Top objection, and the product where it concentrates.
    total_obj = sum(n for _, _, n in r.objections)
    if total_obj >= 5:
        key, label, n = r.objections[0]
        share = n / total_obj
        if share >= 0.3:
            hot = None
            for p, c in r.objections_by_product.items():
                tot = sum(c.values())
                if tot >= 4 and c.get(key, 0) / tot >= 1.3 * share and c.get(key, 0) >= 3:
                    hot = (p, c[key], tot)
            where = f" It concentrates on {hot[0]}: {hot[1]} of {hot[2]} objections there." if hot else ""
            out.append(Insight("medium", f"Top objection: {label.lower()} ({round(100 * share)}%)",
                               f"{n} of {total_obj} objections in the last 7 days.{where}",
                               _OBJECTION_ACTIONS.get(key, "Review these conversations.").format(
                                   p=hot[0] if hot else "the most-quoted system")))

    # 3b. Objections that cluster on one product (not only the top objection overall).
    overall = Counter({k: n for k, _, n in r.objections})
    if total_obj >= 10:
        found = []
        for p, c in r.objections_by_product.items():
            tot = sum(c.values())
            for key, n in c.items():
                base = overall[key] / total_obj
                if tot >= 5 and n >= 4 and n / tot >= 1.5 * base:
                    found.append((n / tot / base, p, key, n, tot, base))
        mentioned = " ".join(i.evidence for i in out)
        shown = 0
        for lift, p, key, n, tot, base in sorted(found, reverse=True):
            if f"on {p}:" in mentioned and key == r.objections[0][0]:
                continue                                         # the top-objection insight already says it
            out.append(Insight("medium", f"{OBJECTION_LABELS.get(key, key)} concentrates on {p}",
                               f"{n} of {tot} objections from {p} leads ({round(100 * n / tot)}%), "
                               f"against {round(100 * base)}% across all products.",
                               _OBJECTION_ACTIONS.get(key, "Review these conversations.").format(p=p)))
            shown += 1
            if shown == 2:
                break

    # 4. Weakest step of the funnel.
    steps = [s for s in r.funnel[1:] if s["rate_from_prev"] is not None]
    prev_counts = {s["step"]: r.funnel[i]["count"] for i, s in enumerate(r.funnel[1:])}
    steps = [s for s in steps if prev_counts[s["step"]] >= 10]
    if steps:
        worst = min(steps, key=lambda s: s["rate_from_prev"])
        i = FUNNEL_STEPS.index(worst["step"])
        out.append(Insight("medium", f"Biggest funnel leak: {FUNNEL_STEPS[i - 1]} to {worst['step']}",
                           f"Only {worst['rate_from_prev']:g}% move on ({worst['count']} of {prev_counts[worst['step']]}).",
                           _FUNNEL_ACTIONS.get(worst["step"], "Review this step.")))

    # 5. Channels: where follow-ups actually get answered.
    chans = {c: v for c, v in r.followups.get("by_channel", {}).items() if v["sent"] >= 10 and v["rate"] is not None}
    if len(chans) >= 2:
        best = max(chans, key=lambda c: chans[c]["rate"])
        worst_c = min(chans, key=lambda c: chans[c]["rate"])
        b, w = chans[best]["rate"], chans[worst_c]["rate"]
        if b >= 2 * max(w, 0.1):
            out.append(Insight("medium", f"{CHANNEL_LABELS.get(best, best)} follow-ups get {b / max(w, 0.1):.0f}x the replies of {CHANNEL_LABELS.get(worst_c, worst_c)}",
                               f"Reply within 72h: {CHANNEL_LABELS.get(best, best)} {b:g}% ({chans[best]['sent']} sent), "
                               f"{CHANNEL_LABELS.get(worst_c, worst_c)} {w:g}% ({chans[worst_c]['sent']} sent).",
                               f"Ask {CHANNEL_LABELS.get(worst_c, worst_c)}-only leads for {CHANNEL_LABELS.get(best, best)} "
                               f"consent in the next message; keep {CHANNEL_LABELS.get(best, best)} as the default."))

    # 6. Grounding guardrail: hallucinations caught.
    if ai.get("grounding_caught_7d"):
        rate = ai.get("grounding_rate_7d") or 0
        out.append(Insight("medium" if rate >= 5 else "info",
                           f"Guardrail blocked {ai['grounding_caught_7d']} replies with unverified figures",
                           f"{_fmt_pct(rate)} of {ai['replies_7d']} replies in 7 days. "
                           f"{ai['fallback_to_human_7d']} could not be fixed and went to a human.",
                           "Review these in the evaluation set and add any missing facts to the knowledge base."))

    # 7. KPIs well below an average day (one insight, listing every measure that dropped).
    down = [kp[k] for k in ("new_leads", "conversations", "surveys", "conversions")
            if kp[k]["avg7"] >= 2 and kp[k]["today"] < 0.5 * kp[k]["avg7"]]
    if down:
        out.append(Insight("medium", "Below an average day: " + ", ".join(x["label"].lower() for x in down),
                           "; ".join(f"{x['label']} {x['today']} vs {x['avg7']:g}" for x in down) + ".",
                           "Check lead sources and ad spend first, then the follow-up scheduler."
                           if down[0]["key"] == "new_leads" else
                           "Look at today's conversations for a common objection or a broken step."))

    # 8. Regional demand: cities that want the hybrid (backup) system far more than the rest.
    all_int = Counter()
    for prods in r.demand_by_city.values():
        all_int.update(prods)
    base = all_int.get("SP-HYB5", 0) / max(1, sum(all_int.values()))
    hyb_cities = []
    for city, prods in r.demand_by_city.items():
        tot, h = sum(prods.values()), prods.get("SP-HYB5", 0)
        if tot >= 8 and h / tot >= max(0.3, 1.5 * base):
            hyb_cities.append((city, h, tot))
    if hyb_cities:
        names = ", ".join(c for c, _, _ in hyb_cities)
        out.append(Insight("info", f"Hybrid (battery) demand is high in {names}",
                           "; ".join(f"{c}: {h} of {t} interested leads" for c, h, t in hyb_cities) +
                           f", against {round(100 * base)}% overall.",
                           f"Check battery stock and installer capacity in {names}; open with backup, not savings."))

    # 9. Opt-outs.
    contacted = r.funnel[1]["count"] if len(r.funnel) > 1 else 0
    if r.opted_out_7d and contacted and r.opted_out_7d / contacted > 0.05:
        out.append(Insight("medium", "Opt-outs are high",
                           f"{r.opted_out_7d} opt-outs in 7 days.",
                           "Review the first message and follow-up frequency; make it easier to say 'not now'."))

    # 10. Quotes going stale.
    if len(r.quotes_idle) >= 3:
        out.append(Insight("medium", f"{len(r.quotes_idle)} quotes have had no reply for 5+ days",
                           "Leads at quote stage are the closest to paying the token.",
                           "A senior salesperson should call each of them this week."))

    # 11. Leads we cannot contact.
    if r.no_consent_leads >= 5:
        out.append(Insight("info", f"{r.no_consent_leads} leads cannot be contacted (no consent)",
                           "They submitted a form without choosing a channel, so we only answer if they write first.",
                           "Add a clear WhatsApp/SMS consent checkbox to the lead forms."))

    # 12. Latency.
    if (ai.get("latency_p95_ms") or 0) > 8000:
        out.append(Insight("medium", "Slow replies", f"95% of replies take under {ai['latency_p95_ms'] / 1000:.1f}s, "
                           "the slowest 5% take longer.", "Check tool-call loops; consider a faster model for simple turns."))

    rank = {"high": 0, "medium": 1, "info": 2}
    return sorted(out, key=lambda i: rank[i.severity])[:10]


# ==================================================================== summary
def template_summary(r: Report) -> str:
    k = {x["key"]: x for x in r.kpis}
    s = (f"Last 24 hours: customers who wrote {k['conversations']['today']}, site surveys booked "
         f"{k['surveys']['today']}, token payments {k['conversions']['today']} (an average day: "
         f"{k['conversations']['avg7']:g}, {k['surveys']['avg7']:g} and {k['conversions']['avg7']:g}).")
    if r.insights:
        s += f" Most important: {r.insights[0].title.lower()}. {r.insights[0].action}"
    return s


def _numbers(text: str) -> set[float]:
    return {float(x.replace(",", "")) for x in re.findall(r"\d[\d,]*(?:\.\d+)?", text)}


def ai_summary(r: Report, llm, model: str = "") -> tuple[str, str]:
    """Ask a model for the executive paragraph. Every number in it must exist in the report's
    facts; if not (or if the model fails), return the template. Returns (text, source)."""
    facts = {"kpis_last_24h_vs_average_day": r.kpis, "funnel": r.funnel,
             "insights": [asdict(i) for i in r.insights], "followups": r.followups,
             "ai": {k: v for k, v in r.ai.items() if k != "degraded_times_24h"}}
    facts_text = json.dumps(facts, default=str)
    try:
        resp = llm.complete(
            system=("You write the opening paragraph of a daily sales report for the manager of a rooftop-solar "
                    "company. 3 sentences, plain English, no headings. Use ONLY numbers that appear in the facts. "
                    "Say what changed, the biggest problem, and the one thing to do today."),
            messages=[{"role": "user", "content": facts_text}], model=model or settings.classifier_model,
            max_tokens=220)
        text = (resp.text or "").strip()
    except Exception as e:                                       # noqa: BLE001 - the report must still go out
        log.warning("AI summary failed, using template: %s", e)
        return template_summary(r), "template (model unavailable)"
    allowed = _numbers(facts_text) | _numbers(template_summary(r)) | {1, 2, 3, 4, 24}
    bad = [n for n in _numbers(text) if not any(abs(n - a) <= 0.01 * max(1, abs(a)) for a in allowed)]
    if not text or bad:
        log.warning("AI summary rejected (numbers not in facts: %s)", bad)
        return template_summary(r), "template (model summary failed the number check)"
    return text, "ai (numbers verified)"


# ================================================================== rendering
def _bars(rows: list[tuple[str, float]], unit: str = "", width: int = 520, row_h: int = 26) -> str:
    """A horizontal bar chart as inline SVG: one hue, direct value labels, a <title> tooltip per bar."""
    if not rows:
        return '<p class="muted">No data yet.</p>'
    label_w, value_w = 170, 60
    plot_w = width - label_w - value_w
    top = max(v for _, v in rows) or 1
    h = row_h * len(rows)
    parts = [f'<svg class="chart" viewBox="0 0 {width} {h}" width="100%" role="img" '
             f'aria-label="bar chart">']
    for i, (label, v) in enumerate(rows):
        y = i * row_h
        w = max(2, plot_w * v / top) if v else 0
        val = f"{v:g}{unit}"
        parts.append(f'<g><title>{_esc(label)}: {val}</title>'
                     f'<text x="{label_w - 8}" y="{y + row_h / 2 + 4}" text-anchor="end" class="lbl">{_esc(label)}</text>'
                     f'<rect x="{label_w}" y="{y + 5}" width="{w:.1f}" height="{row_h - 10}" rx="4" class="bar"/>'
                     f'<text x="{label_w + w + 6:.1f}" y="{y + row_h / 2 + 4}" class="val">{val}</text></g>')
    parts.append("</svg>")
    return "".join(parts)


def _columns(days: list[dict], key: str, width: int = 520, height: int = 120) -> str:
    """Daily columns for one measure over 14 days, with date labels on the first, middle and last."""
    if not days:
        return ""
    n = len(days)
    gap = 2
    col_w = (width - gap * (n - 1)) / n
    top = max(d[key] for d in days) or 1
    plot_h = height - 18
    parts = [f'<svg class="chart" viewBox="0 0 {width} {height}" width="100%" role="img" aria-label="{key} per day">']
    for i, d in enumerate(days):
        v = d[key]
        h = plot_h * v / top
        x = i * (col_w + gap)
        parts.append(f'<g><title>{d["date"]}: {v}</title>'
                     f'<rect x="{x:.1f}" y="{plot_h - h:.1f}" width="{col_w:.1f}" height="{max(h, 0):.1f}" rx="3" '
                     f'class="bar{" today" if i == n - 1 else ""}"/></g>')
        if i in (0, n // 2, n - 1):
            anchor = "start" if i == 0 else "end" if i == n - 1 else "middle"
            tx = x if i == 0 else x + col_w if i == n - 1 else x + col_w / 2
            parts.append(f'<text x="{tx:.1f}" y="{height - 4}" text-anchor="{anchor}" class="axis">{d["date"]}</text>')
    parts.append(f'<line x1="0" x2="{width}" y1="{plot_h}" y2="{plot_h}" class="base"/></svg>')
    return "".join(parts)


def _esc(s) -> str:
    return (str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace('"', "&quot;"))


def render_html(r: Report) -> str:
    from jinja2 import Environment, FileSystemLoader, select_autoescape
    env = Environment(loader=FileSystemLoader(HERE / "templates"), autoescape=select_autoescape(["html"]))
    funnel_rows = [(f["step"], f["count"]) for f in r.funnel]
    charts = {
        "funnel": _bars(funnel_rows),
        "objections": _bars([(label, n) for _, label, n in r.objections]),
        "intents": _bars(r.intents[:8]),
        "products": _bars([(f"{p['id']}", p["interested"]) for p in r.products]),
        "lost": _bars(r.lost),
        "channels": _bars([(CHANNEL_LABELS.get(ch, ch), v["rate"] or 0) for ch, v in r.followups.get("by_channel", {}).items()], unit="%"),
        "daily_conv": _columns(r.daily, "conversations"),
        "daily_new": _columns(r.daily, "new"),
    }
    env.filters["wait"] = fmt_wait
    env.filters["channel"] = lambda c: CHANNEL_LABELS.get(c, c)
    return env.get_template("report.html").render(r=r, charts=charts, ist=lambda d: to_ist(d),
                                                  token=settings.rules.token_amount_inr)


def render_markdown(r: Report) -> str:
    k = {x["key"]: x for x in r.kpis}
    L = [f"# SunPeak Solar: daily sales report, {to_ist(r.generated_at):%A %d %B %Y}",
         f"_Last 24 hours to {to_ist(r.generated_at):%H:%M} IST, compared with an average day of the previous 7. "
         f"{r.data_note}_", "", "## Summary", r.summary, "", "## Today at a glance",
         "| Measure | Last 24h | Average day |", "|---|---:|---:|"]
    L += [f"| {x['label']} | {x['today']} | {x['avg7']:g} |" for x in r.kpis]
    L += ["", "## What needs attention"]
    for i in r.insights:
        L += [f"**[{i.severity.upper()}] {i.title}.** {i.evidence}  ", f"Action: {i.action}", ""]
    if r.recommendations:
        L += ["## Follow-up recommendations (people)", "| Priority | Lead | Action | Why |", "|---|---|---|---|"]
        L += [f"| {x['priority']} | {x['name']} ({x['lead_id']}) | {x['action']} | {x['why']} |" for x in r.recommendations]
        L.append("")
    L += ["## Sales funnel (all leads)", "| Step | Leads | From previous step |", "|---|---:|---:|"]
    L += [f"| {f['step']} | {f['count']} | {_fmt_pct(f['rate_from_prev']) if f['rate_from_prev'] is not None else '-'} |"
          for f in r.funnel]
    L += ["", "## Objections (last 7 days)"]
    L += [f"- {label}: {n}" for _, label, n in r.objections] or ["- none recorded"]
    L += ["", "## Product demand", "| Product | Interested | Surveys | Converted | Discount asks (7d) | Competitor objections (7d) |",
          "|---|---:|---:|---:|---:|---:|"]
    L += [f"| {p['id']} {p['name']} | {p['interested']} | {p['surveys']} | {p['converted']} | "
          f"{p['discount_requests_7d']} | {p['competitor_objections_7d']} |" for p in r.products]
    L += ["", "## Lost sales (last 7 days)"]
    L += [f"- {label}: {n}" for label, n in r.lost] or ["- none"]
    L.append(f"- Opted out: {r.opted_out_7d}")
    f = r.followups
    L += ["", "## Follow-ups (last 7 days)",
          f"Sent {f['sent_7d']}, answered within 72h: {f['replied_within_72h']} ({_fmt_pct(f['reply_rate'])}). "
          f"Stopped (cold): {f['stopped_7d']}. Handed to a human by the engine: {f['engine_escalations_7d']}. "
          f"Due in the next 24h: {f['due_next_24h']}."]
    L += [f"- {CHANNEL_LABELS.get(ch, ch)}: {v['sent']} sent, {_fmt_pct(v['rate'])} replied" for ch, v in f["by_channel"].items()]
    a = r.ai
    L += ["", "## AI performance and cost (last 7 days)",
          f"- Replies: {a['replies_7d']}, outbound messages: {a['outbound_7d']}",
          f"- Latency: median {(a['latency_p50_ms'] or 0) / 1000:.1f}s, 95th percentile {(a['latency_p95_ms'] or 0) / 1000:.1f}s",
          f"- Cost: ${a['cost_7d_usd']} total; ${a['cost_per_conversation_usd']} per conversation; "
          f"${a['cost_per_qualified_usd']} per qualified lead; ${a['cost_per_conversion_usd']} per conversion",
          f"- Failures recovered: {a['degraded_7d']} ({_fmt_pct(a['degraded_rate_7d'])})",
          f"- Grounding guardrail caught {a['grounding_caught_7d']} replies ({_fmt_pct(a['grounding_rate_7d'])}); "
          f"{a['fallback_to_human_7d']} went to a human",
          "", f"_Summary written by: {r.summary_source}. Costs use the published per-token prices in config.py._"]
    return "\n".join(L)


# =================================================================== delivery
@dataclass
class Delivery:
    files: list = field(default_factory=list)
    email: str = "not configured (set SMTP_HOST, REPORT_TO)"
    webhook: str = "not configured (set REPORT_WEBHOOK_URL)"


def deliver(r: Report, out_dir: str | Path = "reports") -> Delivery:
    """Write the report to disk, then email it and post it to a chat webhook if configured.

    Writing to disk always happens, so the dashboard and an audit trail exist even when email
    is down. A delivery failure is logged and reported, never raised: the scheduler must not die.
    """
    d = Delivery()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    stamp = f"{to_ist(r.generated_at):%Y-%m-%d}"
    html, md = render_html(r), render_markdown(r)
    for name, body in [(f"daily-{stamp}.html", html), (f"daily-{stamp}.md", md),
                       (f"daily-{stamp}.json", r.to_json()), ("latest.html", html)]:
        (out / name).write_text(body, encoding="utf-8")
        d.files.append(str(out / name))
    log.info("report written to %s", out)

    host, to = os.getenv("SMTP_HOST"), os.getenv("REPORT_TO")
    if host and to:
        try:
            msg = EmailMessage()
            msg["Subject"] = f"SunPeak daily sales report: {to_ist(r.generated_at):%d %b %Y}"
            msg["From"] = os.getenv("REPORT_FROM", "reports@sunpeak.example")
            msg["To"] = to
            msg.set_content(md)
            msg.add_alternative(html, subtype="html")
            with smtplib.SMTP(host, int(os.getenv("SMTP_PORT", "587")), timeout=20) as s:
                s.starttls()
                if os.getenv("SMTP_USER"):
                    s.login(os.getenv("SMTP_USER"), os.getenv("SMTP_PASSWORD", ""))
                s.send_message(msg)
            d.email = f"sent to {to}"
            log.info("report emailed")
        except Exception as e:                                   # noqa: BLE001
            d.email = f"FAILED: {e}"
            log.error("report email failed: %s", e)

    hook = os.getenv("REPORT_WEBHOOK_URL")
    if hook:
        try:
            top = "\n".join(f"• [{i.severity}] {i.title}" for i in r.insights[:4])
            body = json.dumps({"text": f"*SunPeak daily report*\n{r.summary}\n{top}"}).encode()
            req = urllib.request.Request(hook, data=body, headers={"Content-Type": "application/json"})
            urllib.request.urlopen(req, timeout=10).read()
            d.webhook = "posted"
            log.info("report posted to webhook")
        except Exception as e:                                   # noqa: BLE001
            d.webhook = f"FAILED: {e}"
            log.error("report webhook failed: %s", e)
    return d


def run_daily_report(repo: Repository, llm=None, out_dir: str | Path = "reports",
                     now: Optional[datetime] = None, data_note: str = "") -> tuple[Report, Delivery]:
    """The scheduled job: collect, summarise, deliver."""
    r = collect(repo, now, data_note)
    if llm is not None:
        r.summary, r.summary_source = ai_summary(r, llm)
    return r, deliver(r, out_dir)
