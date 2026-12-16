"""Lead qualification: what do we still need to know, and how warm is this lead?

The score here is a transparent rule-based one. That's deliberate: for the first
version I want a number I can explain line by line. In step 7 we can compare it
with a learned model and see whether the extra complexity earns its keep.
"""
from __future__ import annotations

from logger import get_logger
from models import Intent, Lead, LeadStage

log = get_logger("qualification")

# (field on Lead, how to say it in plain words)
REQUIRED_FACTS = [
    ("monthly_bill_inr", "monthly electricity bill"),
    ("owns_house", "whether they own the house"),
    ("roof_area_sqft", "free, shadow-free roof area"),
    ("has_frequent_power_cuts", "whether they face frequent power cuts"),
]


def missing_facts(lead: Lead) -> list[str]:
    return [label for attr, label in REQUIRED_FACTS if getattr(lead, attr) is None]


def is_qualified(lead: Lead) -> bool:
    """Qualified = we know the bill and they own the house. The rest can wait for the survey."""
    return lead.monthly_bill_inr is not None and lead.owns_house is True


def advance_stage(lead: Lead) -> Lead:
    """Move forward only. Never drag a quote-sent or escalated lead backwards."""
    before = lead.stage
    if lead.stage == LeadStage.NEW:
        lead.stage = LeadStage.CONTACTED
    if lead.stage == LeadStage.CONTACTED and is_qualified(lead):
        lead.stage = LeadStage.QUALIFIED
    if lead.stage != before:
        log.debug("lead %s stage %s -> %s", lead.id, before.value, lead.stage.value)
    return lead


def score_lead(lead: Lead, intents_seen: set) -> float:
    """0 to 1: rough likelihood to convert."""
    s = 0.10
    if lead.monthly_bill_inr is not None:
        s += 0.20
        if lead.monthly_bill_inr >= 3500:
            s += 0.05                      # bigger bills save more, so the pitch is stronger
    if lead.owns_house is True:
        s += 0.20
    elif lead.owns_house is False:
        s -= 0.30
    if lead.roof_area_sqft is not None:
        s += 0.05
    if lead.interested_product_ids:
        s += 0.10
    bonus = {Intent.READY_TO_BUY: 0.25, Intent.CALLBACK_REQUEST: 0.10, Intent.DISCOUNT_REQUEST: 0.10,
             Intent.UNDECIDED: 0.05, Intent.OBJECTION: -0.05}
    s += sum(v for k, v in bonus.items() if k in intents_seen)
    s += {LeadStage.SURVEY_BOOKED: 0.15, LeadStage.QUOTE_SENT: 0.10, LeadStage.NEGOTIATING: 0.15}.get(lead.stage, 0.0)
    return round(max(0.0, min(1.0, s)), 2)
