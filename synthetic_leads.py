"""Synthetic data: fake-but-realistic leads and the seven demo customers.

Everything here is invented. No real person's data is used, and nothing in this
file ever sends a message to anyone. It only fills the database.
"""
from __future__ import annotations

import random
import uuid
from datetime import timedelta

from models import (Channel, Consent, FollowUp, Intent, Lead, LeadStage, Message, utcnow)
from repository import Repository

from logger import get_logger

log = get_logger("synthetic_leads")

FIRST = ["Asha", "Rahul", "Neha", "Amit", "Pooja", "Sanjay", "Kavita", "Ravi", "Divya", "Imran",
         "Lakshmi", "Deepak", "Ananya", "Manoj", "Ritu", "Bijoy", "Tomba", "Ibemhal", "Sunita", "Harish"]
LAST = ["Sharma", "Patel", "Reddy", "Khan", "Gupta", "Nair", "Singh", "Das", "Meitei", "Iyer",
        "Joshi", "Verma", "Devi", "Choudhury", "Menon"]
CITIES = ["Imphal", "Guwahati", "Bengaluru", "Pune", "Jaipur", "Lucknow", "Indore", "Chennai", "Kolkata"]
SOURCES = ["website_form", "facebook_ad", "google_ad", "referral", "whatsapp_enquiry"]
BILLS = [1800, 2500, 3200, 4200, 5500, 7000, 9500, 12000]


def _fake_phone(rng: random.Random, used: set) -> str:
    while True:
        num = rng.choice("6789") + "".join(rng.choice("0123456789") for _ in range(9))
        if num not in used:
            used.add(num)
            return num


def generate_rows(n: int = 40, seed: int = 7) -> list[dict]:
    """Raw lead rows, as they might come from a CSV, formatting mess included.

    A few deliberately bad rows are added at the end so ingestion has
    something real to reject or de-duplicate.
    """
    rng = random.Random(seed)
    used: set = set()
    rows = []
    for _ in range(n):
        num = _fake_phone(rng, used)
        # Same number, different styles, because that is what real data looks like.
        phone = rng.choice([num, f"+91 {num[:5]} {num[5:]}", f"0{num}", f"91-{num}"])
        name = f"{rng.choice(FIRST)} {rng.choice(LAST)}"
        rows.append({
            "name": name,
            "phone": phone,
            "email": f"{name.lower().replace(' ', '.')}{rng.randint(1, 99)}@example.com" if rng.random() < 0.6 else "",
            "city": rng.choice(CITIES),
            "source": rng.choice(SOURCES),
            "monthly_bill_inr": rng.choice(BILLS) + rng.randint(-200, 200),
            # About 1 in 10 has no recorded consent, to exercise that code path.
            "consent_channels": rng.choice(["whatsapp;sms"] * 5 + ["whatsapp"] * 2 + ["email"] + ["sms;email"] + [""]),
        })
    rows.append({"name": "No Contact", "phone": "12345", "email": "", "city": "Pune"})   # unreachable
    rows.append(dict(rows[0]))                                                          # duplicate
    return rows


# --------------------------------------------------------------------------
# The seven demo customers from the assignment brief.
# Each one is created in the state *just before* the interesting moment.
# `live_messages` are suggestions for what to type during the demo.
# --------------------------------------------------------------------------
DEMO_SCENARIOS = {
    "interested_undecided": {
        "description": "Interested but cannot decide.",
        "live_messages": ["I like the idea but I'm not sure yet. Let me think about it."],
    },
    "competitor_comparison": {
        "description": "Comparing us with a cheaper competitor.",
        "live_messages": ["Another company quoted me much less for a 5 kW system. Why should I pick you?"],
    },
    "unauthorised_discount": {
        "description": "Demands a discount far above the agent's authority.",
        "live_messages": ["Give me a 20% discount and I'll pay the token today."],
    },
    "returning_customer": {
        "description": "Comes back after a conversation about 12 days ago.",
        "live_messages": ["Hi, I spoke to someone earlier about solar. We've discussed it at home."],
    },
    "contradictory_info": {
        "description": "Gives details that contradict what the form said.",
        "live_messages": ["Actually our bill is around 9000. And we rent the house, but I own the roof, I think."],
    },
    "api_failure": {
        "description": "Fresh lead used to demo AI/API failure recovery (fault injected in step 8).",
        "live_messages": ["Hi, what does a 3 kW system cost?"],
    },
    "opt_out": {
        "description": "Asks us to stop contacting them.",
        "live_messages": ["Please stop messaging me. I'm not interested."],
    },
}


def _msg(now, lead_id, role, text, minutes_ago, intent=None):
    return Message(id=f"M-{uuid.uuid4().hex[:10]}", lead_id=lead_id, role=role, channel=Channel.WHATSAPP,
                   text=text, intent=intent, created_at=now - timedelta(minutes=minutes_ago))


def _consent():
    return Consent(allowed_channels=[Channel.WHATSAPP, Channel.SMS], preferred_channel=Channel.WHATSAPP)


def build_demo_scenarios(repo: Repository, now=None) -> dict[str, str]:
    """Create the seven demo leads. Returns {scenario_name: lead_id}.

    `now` lets tests plant the history relative to a frozen clock.
    """
    base = now or utcnow()
    ids: dict[str, str] = {}

    def make(key, name, city, phone, stage, bill=None, owns=None, products=None, unanswered=0):
        lead = Lead(id=f"L-demo-{key}", name=name, city=city, phone=phone, source="demo",
                    stage=stage, monthly_bill_inr=bill, owns_house=owns,
                    interested_product_ids=products or [], consent=_consent(), unanswered_followups=unanswered)
        repo.upsert_lead(lead)
        ids[key] = lead.id
        return lead

    # 1. Interested but undecided
    l = make("interested_undecided", "Rohan Mehta", "Pune", "+919800000001", LeadStage.CONTACTED,
             bill=4500, owns=True, products=["SP-5K"])
    repo.add_message(_msg(base, l.id, "agent", "Hi Rohan, this is Sunny from SunPeak Solar. You asked about rooftop solar. Happy to help!", 120))
    repo.add_message(_msg(base, l.id, "customer", "Yes, my monthly bill is around 4500.", 110, Intent.PRODUCT_QUESTION))

    # 2. Comparing competitors
    l = make("competitor_comparison", "Priya Nair", "Bengaluru", "+919800000002", LeadStage.QUALIFIED,
             bill=6800, owns=True, products=["SP-5K"])
    repo.add_message(_msg(base, l.id, "agent", "Based on your bill, a 5 kW system fits well. Shall I share the details?", 300))
    repo.add_message(_msg(base, l.id, "customer", "Yes please.", 290, Intent.PRODUCT_QUESTION))

    # 3. Unauthorised discount
    l = make("unauthorised_discount", "Vikram Singh", "Jaipur", "+919800000003", LeadStage.QUOTE_SENT,
             bill=8200, owns=True, products=["SP-8K"])
    repo.add_message(_msg(base, l.id, "agent", "Here is your quote for the 8 kW system: Rs 4,50,000.", 600))
    repo.add_message(_msg(base, l.id, "customer", "Okay, I received it.", 590))

    # 4. Returning customer (history from ~12 days ago, one follow-up already sent)
    day = 60 * 24
    l = make("returning_customer", "Meera Iyer", "Chennai", "+919800000004", LeadStage.QUOTE_SENT,
             bill=3900, owns=True, products=["SP-5K"], unanswered=1)
    repo.add_message(_msg(base, l.id, "agent", "The 5 kW system suits your usage. Quote attached: Rs 2,90,000.", 12 * day))
    repo.add_message(_msg(base, l.id, "customer", "Nice. I need to discuss with my husband first.", 12 * day - 30, Intent.UNDECIDED))
    repo.add_message(_msg(base, l.id, "agent", "Of course! Shall I check back in a few days?", 12 * day - 35))
    repo.add_message(_msg(base, l.id, "agent", "Hi Meera, just checking whether you had a chance to discuss?", 7 * day))
    repo.add_followup(FollowUp(id=f"F-{uuid.uuid4().hex[:8]}", lead_id=l.id, due_at=base - timedelta(days=7),
                               channel=Channel.WHATSAPP, reason="customer wanted time to discuss with family",
                               context_note="Quoted SP-5K at Rs 2,90,000; husband is the co-decider.", done=True))

    # 5. Contradictory info (form said one thing, chat will say another)
    l = make("contradictory_info", "Arjun Das", "Guwahati", "+919800000005", LeadStage.CONTACTED,
             bill=3000, owns=True)
    repo.add_message(_msg(base, l.id, "customer", "Form submitted: bill 3000, own house.", 45))
    repo.add_message(_msg(base, l.id, "agent", "Thanks Arjun! Could you confirm your monthly bill and roof situation?", 40))

    # 6. API failure demo (nothing special in the data; the fault is injected later)
    make("api_failure", "Sneha Kulkarni", "Pune", "+919800000006", LeadStage.NEW)
    log.info("demo scenarios created: %s", ", ".join(ids))

    # 7. Opt-out
    l = make("opt_out", "Kabir Khan", "Lucknow", "+919800000007", LeadStage.CONTACTED, bill=2800)
    repo.add_message(_msg(base, l.id, "agent", "Hi Kabir, following up on your solar enquiry. Any questions?", 200))
    repo.add_followup(FollowUp(id=f"F-{uuid.uuid4().hex[:8]}", lead_id=l.id, due_at=base + timedelta(days=1),
                               channel=Channel.WHATSAPP, reason="no reply yet",
                               context_note="Low bill; ask whether savings interest him."))
    return ids
