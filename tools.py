"""The agent's tools.

Everything the agent can *do* goes through this file. A few design choices:

1. A ToolBox is created for ONE lead. The model never passes a lead_id, so
   even a confused (or manipulated) model cannot touch someone else's record.
2. Rules live in code, not in the prompt. The discount cap and the contact
   window are enforced here. Telling the model "don't give more than 3%" is a
   request; checking it in code is a guarantee.
3. Tools never raise. They return {"ok": False, "error": ...} so the agent
   can explain or recover instead of crashing mid-conversation.
"""
from __future__ import annotations

import uuid
from datetime import datetime, timedelta, timezone
from typing import Callable, Optional

from config import settings
from knowledge import KnowledgeBase, money
from models import (Booking, Channel, FollowUp, LeadStage, Message, utcnow)
from policy import IST, Decision, can_contact, in_contact_window, next_window_start, to_ist
from repository import Repository

from logger import get_logger

log = get_logger("tools")


# Back-of-the-envelope assumptions for savings. They are returned with every
# estimate, so the customer (and a reviewer) can see exactly what was assumed.
UNITS_PER_KW_PER_DAY = 4.0       # average yearly generation per kW of panels
TARIFF_INR_PER_UNIT = 7.0        # average electricity tariff
SURVEY_HOURS = (10, 14, 16)      # slots offered each working day (IST)


def _short_id(prefix: str) -> str:
    return f"{prefix}-{uuid.uuid4().hex[:8]}"


class ToolBox:
    def __init__(self, repo: Repository, kb: KnowledgeBase, lead_id: str,
                 now_fn: Callable[[], datetime] = utcnow):
        self.repo, self.kb, self.lead_id, self._now = repo, kb, lead_id, now_fn
        self._dispatch: dict[str, Callable] = {
            "search_knowledge": self.search_knowledge,
            "get_product": self.get_product,
            "recommend_products": self.recommend_products,
            "estimate_savings": self.estimate_savings,
            "check_discount": self.check_discount,
            "update_lead_profile": self.update_lead_profile,
            "get_survey_slots": self.get_survey_slots,
            "book_site_survey": self.book_site_survey,
            "schedule_callback": self.schedule_callback,
            "record_opt_out": self.record_opt_out,
            "escalate_to_human": self.escalate_to_human,
        }

    # ------------------------------------------------------------ dispatch
    def run(self, name: str, args: Optional[dict] = None) -> dict:
        fn = self._dispatch.get(name)
        if fn is None:
            log.warning("lead %s: model asked for unknown tool %r", self.lead_id, name)
            return {"ok": False, "error": f"unknown tool '{name}'"}
        try:
            out = fn(**(args or {}))
            log.info("tool %s lead=%s ok=%s", name, self.lead_id, out.get("ok"))
            return out
        except TypeError as e:
            log.warning("tool %s lead=%s bad arguments: %s", name, self.lead_id, e)
            return {"ok": False, "error": f"bad arguments for {name}: {e}"}
        except Exception as e:                       # noqa: BLE001 - recovery matters more here
            log.exception("tool %s failed", name)
            return {"ok": False, "error": f"{name} failed: {e}"}

    def schemas(self) -> list[dict]:
        return TOOL_SCHEMAS

    def _lead(self):
        lead = self.repo.get_lead(self.lead_id)
        if lead is None:
            raise LookupError(f"lead {self.lead_id} not found")
        return lead

    # ----------------------------------------------------------- knowledge
    def search_knowledge(self, query: str, k: int = 3) -> dict:
        hits = self.kb.search(query, k=max(1, min(int(k), 5)))
        if not hits:
            return {"ok": True, "results": [],
                    "note": "Nothing relevant found. Do not guess. Say you will check with a human advisor."}
        return {"ok": True, "results": [{"id": c.id, "kind": c.kind, "title": c.title, "text": c.text}
                                        for c, _ in hits]}

    def get_product(self, product_id: str) -> dict:
        p = self.kb.get_product(product_id)
        if p is None:
            return {"ok": False, "error": f"no product '{product_id}'. Valid ids: {sorted(self.kb.products)}"}
        return {"ok": True, "product": p, "price_text": money(p["price_inr"])}

    # --------------------------------------------------------- recommending
    def recommend_products(self, monthly_bill_inr: Optional[int] = None,
                           has_frequent_power_cuts: Optional[bool] = None,
                           roof_area_sqft: Optional[int] = None) -> dict:
        lead = self._lead()
        bill = monthly_bill_inr if monthly_bill_inr is not None else lead.monthly_bill_inr
        cuts = has_frequent_power_cuts if has_frequent_power_cuts is not None else lead.has_frequent_power_cuts
        roof = roof_area_sqft if roof_area_sqft is not None else lead.roof_area_sqft

        if bill is None:
            return {"ok": False, "error": "monthly bill unknown. Ask the customer for it first."}
        if bill > 15000:
            return {"ok": True, "recommendations": [],
                    "note": "Bill is very high. Suggest a custom design and hand over to a human sales engineer."}

        ranked, skipped = [], []
        for p in self.kb.products.values():
            if not p.get("ideal_monthly_bill_inr"):       # skips the AMC
                continue
            if p["battery"] and not cuts:
                continue                                   # battery only makes sense with power cuts
            if roof is not None and roof < p["roof_area_sqft_needed"]:
                skipped.append(f"{p['id']} needs about {p['roof_area_sqft_needed']} sq ft of roof")
                continue
            lo, hi = p["ideal_monthly_bill_inr"]
            in_range = lo <= bill <= hi
            distance = abs(bill - (lo + hi) / 2) / ((hi - lo) or 1)
            why = (f"bill of {money(bill)} sits in its ideal range" if in_range
                   else f"closest fit for a bill of {money(bill)}")
            if p["battery"]:
                why = "gives backup during frequent power cuts"
            # Sort key: backup first if power cuts, then in-range fits, then nearest.
            ranked.append(((0 if p["battery"] else 1, 0 if in_range else 1, distance), p, why))

        ranked.sort(key=lambda x: x[0])
        recs = [{"product_id": p["id"], "name": p["name"], "price_inr": p["price_inr"], "why": why}
                for _, p, why in ranked[:2]]
        out: dict = {"ok": True, "recommendations": recs}
        if skipped:
            out["skipped_because_roof_too_small"] = skipped
        if not recs:
            out["note"] = "No system fits the roof area given. Offer a site survey or a human advisor."
        if bill < 2000:
            out["note"] = "Bill is low, so savings will be modest. Be honest about that."
        return out

    def estimate_savings(self, product_id: str, monthly_bill_inr: Optional[int] = None) -> dict:
        p = self.kb.get_product(product_id)
        if p is None or not p.get("capacity_kw"):
            return {"ok": False, "error": f"cannot estimate savings for '{product_id}'"}
        bill = monthly_bill_inr if monthly_bill_inr is not None else self._lead().monthly_bill_inr
        generation = p["capacity_kw"] * UNITS_PER_KW_PER_DAY * 365
        potential = generation * TARIFF_INR_PER_UNIT
        # We never claim someone will save more than they currently spend.
        annual_bill = bill * 12 if bill else None
        saving = min(potential, annual_bill) if annual_bill else potential
        return {
            "ok": True, "product_id": p["id"], "price_inr": p["price_inr"],
            "estimated_yearly_savings_inr": round(saving),
            "payback_years": round(p["price_inr"] / saving, 1),
            "subsidy_included": False,
            "assumptions": (f"{UNITS_PER_KW_PER_DAY} units per kW per day, Rs {TARIFF_INR_PER_UNIT:g} per unit, "
                            "savings capped at the customer's yearly bill. Subsidy is not included. "
                            "These are estimates, not guarantees."),
        }

    # ------------------------------------------------------------- discount
    def check_discount(self, product_id: str, requested_pct: float) -> dict:
        """The guard. The agent may only offer what this function approves."""
        p = self.kb.get_product(product_id)
        if p is None:
            return {"ok": False, "error": f"no product '{product_id}'"}
        if requested_pct < 0 or requested_pct > 100:
            return {"ok": False, "error": "discount percentage must be between 0 and 100"}

        cap = settings.rules.max_agent_discount_pct
        price = p["price_inr"]
        if requested_pct <= cap:
            decision, offered = "approved", requested_pct
        else:
            # Over our authority: offer the most we can, and say a human must decide the rest.
            decision, offered = "needs_human_approval", cap
        final = round(price * (1 - offered / 100))
        log.info("discount check lead=%s product=%s requested=%s%% decision=%s offered=%s%%",
                 self.lead_id, p["id"], requested_pct, decision, offered)
        # Leave an audit trail. Reports (step 6) will count discounts given.
        self.repo.add_message(Message(
            id=_short_id("M"), lead_id=self.lead_id, role="system", channel=Channel.WEB_CHAT,
            text=f"DISCOUNT_CHECK product={p['id']} requested={requested_pct}% decision={decision} offered={offered}%"))
        return {
            "ok": True, "decision": decision, "requested_pct": requested_pct,
            "offered_pct": offered, "list_price_inr": price, "final_price_inr": final,
            "message": ("Within agent authority." if decision == "approved" else
                        f"Above the agent limit of {cap}%. You may offer {offered}% now. "
                        "A senior manager must approve more: offer to escalate, never promise it."),
        }

    # -------------------------------------------------------------- profile
    def update_lead_profile(self, monthly_bill_inr: Optional[int] = None, owns_house: Optional[bool] = None,
                            roof_area_sqft: Optional[int] = None,
                            has_frequent_power_cuts: Optional[bool] = None,
                            interested_product_ids: Optional[list] = None) -> dict:
        """Save what the customer told us and flag anything that contradicts what we had."""
        lead = self._lead()
        updates = {"monthly_bill_inr": monthly_bill_inr, "owns_house": owns_house,
                   "roof_area_sqft": roof_area_sqft, "has_frequent_power_cuts": has_frequent_power_cuts}
        conflicts, warnings = [], []
        for field_name, new in updates.items():
            if new is None:
                continue
            old = getattr(lead, field_name)
            if old is not None and old != new:
                conflicts.append({"field": field_name, "previous": old, "new": new})
            setattr(lead, field_name, new)
        if interested_product_ids:
            for pid in interested_product_ids:
                if pid.upper() in self.kb.products and pid.upper() not in lead.interested_product_ids:
                    lead.interested_product_ids.append(pid.upper())
        if lead.owns_house is False:
            warnings.append("Tenants usually need the owner's permission. Ask about the owner or escalate.")
        if lead.stage == LeadStage.NEW:
            lead.stage = LeadStage.CONTACTED
        self.repo.upsert_lead(lead)

        out: dict = {"ok": True, "profile": {k: getattr(lead, k) for k in updates},
                     "interested_product_ids": lead.interested_product_ids}
        if conflicts:
            out["conflicts"] = conflicts
            out["guidance"] = "Details changed. Politely confirm which is correct before relying on it."
        if warnings:
            out["warnings"] = warnings
        return out

    # ---------------------------------------------------------- appointments
    def _survey_slots(self, count: int = 6) -> list[datetime]:
        taken = self.repo.booked_slots("site_survey")
        day = to_ist(self._now()).replace(hour=0, minute=0, second=0, microsecond=0) + timedelta(days=1)
        slots: list[datetime] = []
        while len(slots) < count:
            if day.weekday() != 6:                         # no surveys on Sunday
                for h in SURVEY_HOURS:
                    slot = day.replace(hour=h)
                    if slot.astimezone(timezone.utc) not in taken:
                        slots.append(slot)
            day += timedelta(days=1)
        return slots[:count]

    def get_survey_slots(self) -> dict:
        return {"ok": True, "slots": [s.isoformat() for s in self._survey_slots()],
                "timezone": "IST. Offer two or three, not the whole list."}

    def book_site_survey(self, slot_iso: str) -> dict:
        lead = self._lead()
        if lead.consent.opted_out:
            return {"ok": False, "error": "customer has opted out"}
        try:
            wanted = to_ist(datetime.fromisoformat(slot_iso))
        except ValueError:
            return {"ok": False, "error": "slot_iso must be an ISO datetime from get_survey_slots"}
        # Only slots we actually offered can be booked, which also prevents double booking.
        valid = {s.astimezone(timezone.utc) for s in self._survey_slots(count=30)}
        if wanted.astimezone(timezone.utc) not in valid:
            return {"ok": False, "error": "that slot is not available", "available": self.get_survey_slots()["slots"]}
        self.repo.add_booking(Booking(id=_short_id("B"), lead_id=lead.id,
                                      slot_at=wanted.astimezone(timezone.utc)))
        log.info("site survey booked: lead=%s slot=%s", lead.id, wanted.isoformat())
        if lead.stage in (LeadStage.NEW, LeadStage.CONTACTED, LeadStage.QUALIFIED):
            lead.stage = LeadStage.SURVEY_BOOKED
            self.repo.upsert_lead(lead)
        return {"ok": True, "booked_for": wanted.isoformat(), "stage": lead.stage.value}

    def schedule_callback(self, when_iso: str, reason: str, context_note: str,
                          channel: Optional[str] = None) -> dict:
        lead = self._lead()
        try:
            when = to_ist(datetime.fromisoformat(when_iso))
            ch = Channel(channel) if channel else (lead.consent.preferred_channel or Channel.WHATSAPP)
        except ValueError as e:
            return {"ok": False, "error": f"invalid time or channel: {e}"}

        if when <= self._now() + timedelta(minutes=5):
            return {"ok": False, "error": "callback time must be in the future",
                    "suggested": next_window_start(self._now() + timedelta(hours=2)).isoformat()}
        verdict: Decision = can_contact(lead, ch, when, outbound=True)
        if not verdict.allowed:
            out = {"ok": False, "error": verdict.reason}
            if not in_contact_window(when):
                out["suggested"] = next_window_start(when).isoformat()
            return out

        self.repo.add_followup(FollowUp(id=_short_id("F"), lead_id=lead.id,
                                        due_at=when.astimezone(timezone.utc), channel=ch,
                                        reason=f"callback: {reason}", context_note=context_note))
        return {"ok": True, "scheduled_for": when.isoformat(), "channel": ch.value}

    # ---------------------------------------------------- compliance / handoff
    def record_opt_out(self) -> dict:
        lead = self.repo.record_opt_out(self.lead_id, self._now())
        if lead is None:
            return {"ok": False, "error": "lead not found"}
        return {"ok": True, "stage": lead.stage.value,
                "guidance": "Send ONE short confirmation that we will not contact them again. Nothing else."}

    def escalate_to_human(self, reason: str, priority: str = "normal") -> dict:
        lead = self._lead()
        if priority not in ("low", "normal", "high"):
            priority = "normal"
        lead.stage = LeadStage.ESCALATED
        self.repo.upsert_lead(lead)
        self.repo.cancel_pending_followups(lead.id)       # a human owns the lead, so the bot stays quiet
        log.warning("lead %s ESCALATED to a human (priority=%s): %s", lead.id, priority, reason[:120])
        self.repo.add_message(Message(id=_short_id("M"), lead_id=lead.id, role="system",
                                      channel=Channel.WEB_CHAT, text=f"ESCALATED priority={priority}: {reason}"))
        return {"ok": True, "stage": lead.stage.value, "priority": priority,
                "guidance": "Tell the customer a human colleague will contact them, and when if you know."}


# --------------------------------------------------------------------------
# Tool definitions in the format the Claude API expects. The descriptions are
# part of the prompt: they tell the model WHEN to reach for each tool.
# --------------------------------------------------------------------------
TOOL_SCHEMAS = [
    {"name": "search_knowledge",
     "description": "Search product facts, FAQs, policies and objection playbooks. Use before answering any factual question about products, warranty, subsidy, installation or policy. Never answer those from memory.",
     "input_schema": {"type": "object", "properties": {"query": {"type": "string"},
                                                       "k": {"type": "integer", "description": "results, 1-5"}},
                      "required": ["query"]}},
    {"name": "get_product",
     "description": "Exact details and price of one product by id (SP-3K, SP-5K, SP-8K, SP-HYB5, SP-AMC). Use whenever you state a price.",
     "input_schema": {"type": "object", "properties": {"product_id": {"type": "string"}}, "required": ["product_id"]}},
    {"name": "recommend_products",
     "description": "Suggest up to two systems for this customer. Uses the saved profile unless you pass values.",
     "input_schema": {"type": "object", "properties": {"monthly_bill_inr": {"type": "integer"},
                                                       "has_frequent_power_cuts": {"type": "boolean"},
                                                       "roof_area_sqft": {"type": "integer"}}}},
    {"name": "estimate_savings",
     "description": "Estimate yearly savings and payback for a product. Always share the assumptions with the customer.",
     "input_schema": {"type": "object", "properties": {"product_id": {"type": "string"},
                                                       "monthly_bill_inr": {"type": "integer"}},
                      "required": ["product_id"]}},
    {"name": "check_discount",
     "description": "Check a discount request. Call this for ANY discount talk. Only offer what it approves.",
     "input_schema": {"type": "object", "properties": {"product_id": {"type": "string"},
                                                       "requested_pct": {"type": "number"}},
                      "required": ["product_id", "requested_pct"]}},
    {"name": "update_lead_profile",
     "description": "Save facts the customer gave you (bill, ownership, roof area, power cuts, products of interest). Call it whenever you learn something new. It reports contradictions with earlier answers.",
     "input_schema": {"type": "object", "properties": {"monthly_bill_inr": {"type": "integer"},
                                                       "owns_house": {"type": "boolean"},
                                                       "roof_area_sqft": {"type": "integer"},
                                                       "has_frequent_power_cuts": {"type": "boolean"},
                                                       "interested_product_ids": {"type": "array", "items": {"type": "string"}}}}},
    {"name": "get_survey_slots",
     "description": "List free site-survey slots (IST). Offer two or three.",
     "input_schema": {"type": "object", "properties": {}}},
    {"name": "book_site_survey",
     "description": "Book a site survey in one of the slots returned by get_survey_slots.",
     "input_schema": {"type": "object", "properties": {"slot_iso": {"type": "string"}}, "required": ["slot_iso"]}},
    {"name": "schedule_callback",
     "description": "Schedule a follow-up or callback at a time the customer agreed to. Only inside 9:00-20:00 IST and only on a channel they consented to.",
     "input_schema": {"type": "object", "properties": {"when_iso": {"type": "string", "description": "ISO datetime, IST if no offset"},
                                                       "reason": {"type": "string"},
                                                       "context_note": {"type": "string", "description": "what to remember when we reach out"},
                                                       "channel": {"type": "string", "enum": [c.value for c in Channel]}},
                      "required": ["when_iso", "reason", "context_note"]}},
    {"name": "record_opt_out",
     "description": "Call IMMEDIATELY when the customer asks to stop being contacted, however they phrase it.",
     "input_schema": {"type": "object", "properties": {}}},
    {"name": "escalate_to_human",
     "description": "Hand over to a human: complaints, anger, legal talk, housing society or commercial deals, discounts above your limit the customer insists on, or when you are stuck.",
     "input_schema": {"type": "object", "properties": {"reason": {"type": "string"},
                                                       "priority": {"type": "string", "enum": ["low", "normal", "high"]}},
                      "required": ["reason"]}},
]
