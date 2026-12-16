"""Data models: the vocabulary the whole system speaks.

If a concept (a lead, a message, a follow-up) is not modelled here, the
agent can't reason about it, so I keep this file small and explicit.
"""
from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class Channel(str, Enum):
    WHATSAPP = "whatsapp"
    SMS = "sms"
    EMAIL = "email"
    VOICE = "voice"
    WEB_CHAT = "web_chat"


class LeadStage(str, Enum):
    NEW = "new"
    CONTACTED = "contacted"
    QUALIFIED = "qualified"
    SURVEY_BOOKED = "survey_booked"
    QUOTE_SENT = "quote_sent"
    NEGOTIATING = "negotiating"
    CONVERTED = "converted"      # terminal: token paid
    LOST = "lost"                # terminal: needs a loss_reason
    OPTED_OUT = "opted_out"      # terminal: never contact again
    ESCALATED = "escalated"      # handed to a human


TERMINAL_STAGES = {LeadStage.CONVERTED, LeadStage.LOST, LeadStage.OPTED_OUT}

# FollowUp.reason prefixes. "nudge:" rows are planned by the follow-up engine on its own and are
# cancelled as soon as the customer writes. "callback:" rows were agreed with the customer and stay.
NUDGE_PREFIX = "nudge:"
RESUME_PREFIX = "callback: AI unavailable"


class Intent(str, Enum):
    PRODUCT_QUESTION = "product_question"
    PRICE_QUESTION = "price_question"
    READY_TO_BUY = "ready_to_buy"
    UNDECIDED = "undecided"
    COMPARING_COMPETITOR = "comparing_competitor"
    DISCOUNT_REQUEST = "discount_request"
    OBJECTION = "objection"
    CALLBACK_REQUEST = "callback_request"
    OPT_OUT = "opt_out"
    NOT_INTERESTED = "not_interested"   # a clear "no" (stop selling), but not "never contact me"
    COMPLAINT = "complaint"
    SMALL_TALK = "small_talk"
    UNKNOWN = "unknown"


class LossReason(str, Enum):
    PRICE = "price"
    COMPETITOR = "competitor"
    TIMING = "timing"
    NOT_ELIGIBLE = "not_eligible"      # e.g. rented house, shaded roof
    NO_RESPONSE = "no_response"
    TRUST = "trust"
    OTHER = "other"


class Consent(BaseModel):
    """What we are actually allowed to do with this person."""
    allowed_channels: list[Channel] = Field(default_factory=list)
    opted_out: bool = False
    opted_out_at: Optional[datetime] = None
    preferred_channel: Optional[Channel] = None


class StageChange(BaseModel):
    stage: LeadStage
    at: datetime


class Lead(BaseModel):
    id: str
    name: Optional[str] = None
    phone: Optional[str] = None
    email: Optional[str] = None
    city: Optional[str] = None
    source: str = "website_form"
    stage: LeadStage = LeadStage.NEW
    # Qualification facts. Optional because customers give them gradually,
    # and sometimes contradict themselves, so we store the latest and keep history in messages.
    monthly_bill_inr: Optional[int] = None
    owns_house: Optional[bool] = None
    roof_area_sqft: Optional[int] = None
    has_frequent_power_cuts: Optional[bool] = None
    interested_product_ids: list[str] = Field(default_factory=list)
    score: float = 0.0              # 0-1 likelihood to convert
    loss_reason: Optional[LossReason] = None
    consent: Consent = Field(default_factory=Consent)
    unanswered_followups: int = 0
    # Every stage the lead has been in, oldest first. The funnel report needs it: a LOST lead
    # tells you nothing about how far it got unless you know it once reached QUOTE_SENT.
    stage_history: list[StageChange] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=utcnow)
    updated_at: datetime = Field(default_factory=utcnow)


class Message(BaseModel):
    id: str
    lead_id: str
    role: str                       # "customer" | "agent" | "human" | "system"
    channel: Channel
    text: str
    intent: Optional[Intent] = None
    sentiment: Optional[float] = None   # -1 (angry) to +1 (happy)
    # Cost and speed tracking feed the AI performance report later.
    latency_ms: Optional[int] = None
    cost_usd: Optional[float] = None
    # Per-reply AI quality signals (agent messages only), for the AI performance report.
    model: Optional[str] = None
    input_tokens: Optional[int] = None
    output_tokens: Optional[int] = None
    llm_calls: Optional[int] = None
    grounding_flags: list[str] = Field(default_factory=list)   # problems the grounding check caught
    retries: int = 0                                           # rewrites forced by the grounding check
    degraded: bool = False                                     # model/API failed, a fallback was sent
    outbound: bool = False                                     # we started it (follow-up), not a reply
    tools_used: list[str] = Field(default_factory=list)        # tools the agent called for this reply
    created_at: datetime = Field(default_factory=utcnow)


class FollowUp(BaseModel):
    id: str
    lead_id: str
    due_at: datetime
    channel: Channel
    reason: str                     # why the agent decided to follow up
    context_note: str               # what to remember when the time comes
    done: bool = False
    attempts: int = 0               # how many times sending was tried and failed (model down, draft blocked)
    created_at: datetime = Field(default_factory=utcnow)


class Booking(BaseModel):
    """A fixed appointment, such as a site survey. Different from a follow-up:
    a follow-up is *us* reaching out, a booking is a slot the customer holds."""
    id: str
    lead_id: str
    kind: str = "site_survey"
    slot_at: datetime               # stored in UTC
    status: str = "booked"          # booked | cancelled
    created_at: datetime = Field(default_factory=utcnow)


class EngineDecision(BaseModel):
    """One decision the follow-up engine made about a lead, with its reason.

    Kept so that "why did the bot message me on SMS at 6pm?" has a written answer,
    and so the reports (step 6) can count what the engine did.
    """
    lead_id: str
    action: str                     # plan | send | skip | reschedule | stop | escalate
    reason: str
    channel: Optional[Channel] = None
    due_at: Optional[datetime] = None
    created_at: datetime = Field(default_factory=utcnow)


class Disposition(BaseModel):
    """The agent's own summary after an interaction, as a sales rep would log."""
    lead_id: str
    summary: str
    outcome: str                    # e.g. "interested_undecided", "callback_booked"
    intents: list[Intent] = Field(default_factory=list)
    objections: list[str] = Field(default_factory=list)
    next_action: Optional[str] = None
    created_at: datetime = Field(default_factory=utcnow)
