"""Central settings for the SunPeak sales agent.

Everything that a business owner might want to tweak lives here, so nobody
has to dig through the agent logic to change a discount limit.
"""
import os
from dataclasses import dataclass, field


@dataclass(frozen=True)
class BusinessRules:
    # Honest limit: the agent may offer up to this much off, nothing more.
    max_agent_discount_pct: float = 3.0
    # We only message people during sensible hours (IST).
    contact_window_start_hour: int = 9
    contact_window_end_hour: int = 20
    # After this many unanswered nudges we stop. Chasing forever is spam.
    max_unanswered_followups: int = 5
    # Gaps between follow-ups, in hours. The agent can pick differently later,
    # this is just the sensible default.
    default_followup_gaps_hours: tuple = (24, 48, 96, 168, 336)
    # Token amount that counts as a "conversion" (INR).
    token_amount_inr: int = 10_000


@dataclass(frozen=True)
class Settings:
    # Keys come from the environment so no secret ever lands in git.
    anthropic_api_key: str = field(default_factory=lambda: os.getenv("ANTHROPIC_API_KEY", ""))
    # A fast, cheap model for the conversation; we benchmark alternatives in a later step.
    chat_model: str = field(default_factory=lambda: os.getenv("CHAT_MODEL", "claude-sonnet-5-5"))
    # A tiny model for classification (intent / sentiment) to keep cost down.
    classifier_model: str = field(default_factory=lambda: os.getenv("CLASSIFIER_MODEL", "claude-haiku-5-5"))
    database_url: str = field(default_factory=lambda: os.getenv("DATABASE_URL", "sqlite:///sunpeak.db"))
    timezone: str = "Asia/Kolkata"
    # USD per million tokens as (input, output). These are PLACEHOLDERS for the cost
    # reports: replace them with the current published prices before trusting any
    # unit-economics number.
    model_prices: dict = field(default_factory=lambda: {
        "claude-sonnet-5-5": (3.0, 15.0),
        "claude-haiku-5-5": (1.0, 5.0),
    })
    rules: BusinessRules = field(default_factory=BusinessRules)


settings = Settings()
