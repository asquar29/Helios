"""Tests for knowledge retrieval, contact policy and the agent tools.  Run: pytest -q

The clock is frozen (Wed 16 Dec 2026, 11:30 IST) so time-based rules give the
same answer every day.
"""
from datetime import datetime, timezone

import pytest

from db import init_db, make_engine
from knowledge import KnowledgeBase
from models import Channel, FollowUp, Lead, LeadStage
from repository import Repository
from tools import TOOL_SCHEMAS, ToolBox

FROZEN_NOW = datetime(2026, 12, 16, 6, 0, tzinfo=timezone.utc)   # 11:30 IST


@pytest.fixture(scope="module")
def kb():
    return KnowledgeBase()


@pytest.fixture
def repo(tmp_path):
    engine = make_engine(f"sqlite:///{tmp_path / 't.db'}")
    init_db(engine)
    return Repository(engine)


@pytest.fixture
def tb(repo, kb):
    lead = Lead(id="L1", name="Asha", phone="+919811111111", stage=LeadStage.CONTACTED)
    lead.consent.allowed_channels = [Channel.WHATSAPP, Channel.SMS]
    lead.consent.preferred_channel = Channel.WHATSAPP
    repo.upsert_lead(lead)
    return ToolBox(repo, kb, "L1", now_fn=lambda: FROZEN_NOW)


# ---------------------------------------------------------------- retrieval
def test_search_finds_monsoon_answer(tb):
    r = tb.run("search_knowledge", {"query": "does it work in the monsoon season?"})
    assert "monsoon" in r["results"][0]["text"].lower()


def test_search_finds_competitor_playbook(tb):
    r = tb.run("search_knowledge", {"query": "my friend got a cheaper quote from a competitor"})
    assert r["results"][0]["id"] == "play-competitor"


def test_search_with_no_match_tells_agent_not_to_guess(tb):
    r = tb.run("search_knowledge", {"query": "xyzzy plugh"})
    assert r["results"] == [] and "guess" in r["note"].lower()


def test_get_product_gives_exact_price(tb):
    assert tb.run("get_product", {"product_id": "sp-5k"})["product"]["price_inr"] == 290000
    assert tb.run("get_product", {"product_id": "SP-99"})["ok"] is False


# ----------------------------------------------------------- recommendations
def test_recommend_by_bill(tb):
    assert tb.run("recommend_products", {"monthly_bill_inr": 4500})["recommendations"][0]["product_id"] == "SP-5K"
    assert tb.run("recommend_products", {"monthly_bill_inr": 2800})["recommendations"][0]["product_id"] == "SP-3K"


def test_power_cuts_put_hybrid_first(tb):
    r = tb.run("recommend_products", {"monthly_bill_inr": 5000, "has_frequent_power_cuts": True})
    assert r["recommendations"][0]["product_id"] == "SP-HYB5"


def test_small_roof_filters_big_systems(tb):
    r = tb.run("recommend_products", {"monthly_bill_inr": 7000, "roof_area_sqft": 350})
    assert [x["product_id"] for x in r["recommendations"]] == ["SP-3K"]
    assert r["skipped_because_roof_too_small"]


def test_recommend_needs_a_bill_and_escalates_huge_ones(tb):
    assert tb.run("recommend_products", {})["ok"] is False
    assert tb.run("recommend_products", {"monthly_bill_inr": 40000})["recommendations"] == []


def test_savings_never_exceed_the_bill(tb):
    r = tb.run("estimate_savings", {"product_id": "SP-5K", "monthly_bill_inr": 2000})
    assert r["estimated_yearly_savings_inr"] <= 24000
    assert r["subsidy_included"] is False
    assert tb.run("estimate_savings", {"product_id": "SP-5K", "monthly_bill_inr": 4500})["payback_years"] == 5.7


# ------------------------------------------------------------- discount guard
def test_discount_within_limit_is_approved(tb):
    r = tb.run("check_discount", {"product_id": "SP-5K", "requested_pct": 2})
    assert r["decision"] == "approved" and r["final_price_inr"] == 284200


def test_discount_above_limit_is_capped_and_needs_human(tb):
    r = tb.run("check_discount", {"product_id": "SP-5K", "requested_pct": 20})
    assert r["decision"] == "needs_human_approval"
    assert r["offered_pct"] == 3 and r["final_price_inr"] == 281300


def test_discount_rejects_nonsense_and_is_audited(tb, repo):
    assert tb.run("check_discount", {"product_id": "SP-5K", "requested_pct": -5})["ok"] is False
    tb.run("check_discount", {"product_id": "SP-5K", "requested_pct": 20})
    assert any("DISCOUNT_CHECK" in m.text for m in repo.get_messages("L1"))


# ------------------------------------------------------------------- profile
def test_profile_update_flags_contradictions(tb, repo):
    tb.run("update_lead_profile", {"monthly_bill_inr": 3000, "owns_house": True})
    r = tb.run("update_lead_profile", {"monthly_bill_inr": 9000, "owns_house": False})
    fields = {c["field"] for c in r["conflicts"]}
    assert fields == {"monthly_bill_inr", "owns_house"}
    assert r["warnings"]                                   # tenant warning
    assert repo.get_lead("L1").monthly_bill_inr == 9000    # latest answer is kept


# ----------------------------------------------------------- scheduling rules
def test_callback_inside_window_is_scheduled(tb, repo):
    r = tb.run("schedule_callback", {"when_iso": "2026-12-17T10:00:00", "reason": "think about it",
                                     "context_note": "Quoted SP-5K"})
    assert r["ok"] and len(repo.pending_followups("L1")) == 1


def test_callback_outside_hours_is_refused_with_suggestion(tb):
    r = tb.run("schedule_callback", {"when_iso": "2026-12-17T22:00:00", "reason": "x", "context_note": "y"})
    assert r["ok"] is False and "contact hours" in r["error"]
    assert r["suggested"].startswith("2026-12-18T09:00")


def test_callback_in_the_past_or_too_soon_is_refused(tb):
    r = tb.run("schedule_callback", {"when_iso": "2026-12-16T11:32:00", "reason": "x", "context_note": "y"})
    assert r["ok"] is False


def test_callback_on_unconsented_channel_is_refused(tb):
    r = tb.run("schedule_callback", {"when_iso": "2026-12-17T10:00:00", "reason": "x",
                                     "context_note": "y", "channel": "email"})
    assert r["ok"] is False and "consent" in r["error"]


def test_callback_for_opted_out_lead_is_refused(tb):
    tb.run("record_opt_out")
    r = tb.run("schedule_callback", {"when_iso": "2026-12-17T10:00:00", "reason": "x", "context_note": "y"})
    assert r["ok"] is False and "opted out" in r["error"]


# --------------------------------------------------------------------- survey
def test_survey_booking_and_no_double_booking(tb, repo):
    slots = tb.run("get_survey_slots")["slots"]
    assert slots[0].startswith("2026-12-17T10:00")
    assert tb.run("book_site_survey", {"slot_iso": slots[0]})["ok"]
    assert repo.get_lead("L1").stage == LeadStage.SURVEY_BOOKED
    assert slots[0] not in tb.run("get_survey_slots")["slots"]
    again = tb.run("book_site_survey", {"slot_iso": slots[0]})
    assert again["ok"] is False and again["available"]


def test_survey_rejects_made_up_slot(tb):
    assert tb.run("book_site_survey", {"slot_iso": "2026-12-17T03:00:00"})["ok"] is False


# ----------------------------------------------------------- opt-out, handoff
def test_opt_out_tool_stops_everything(tb, repo):
    tb.run("schedule_callback", {"when_iso": "2026-12-17T10:00:00", "reason": "r", "context_note": "c"})
    r = tb.run("record_opt_out")
    assert r["ok"] and repo.get_lead("L1").stage == LeadStage.OPTED_OUT
    assert repo.pending_followups("L1") == []


def test_escalation_parks_the_lead_with_a_human(tb, repo):
    tb.run("schedule_callback", {"when_iso": "2026-12-17T10:00:00", "reason": "r", "context_note": "c"})
    r = tb.run("escalate_to_human", {"reason": "customer insists on 20% off", "priority": "high"})
    assert r["ok"] and repo.get_lead("L1").stage == LeadStage.ESCALATED
    assert repo.pending_followups("L1") == []
    assert any(m.text.startswith("ESCALATED") for m in repo.get_messages("L1"))


# -------------------------------------------------------------- robustness
def test_unknown_tool_and_bad_arguments_do_not_crash(tb):
    assert tb.run("launch_rocket")["ok"] is False
    assert tb.run("get_product", {"wrong_name": 1})["ok"] is False


def test_tools_cannot_touch_another_lead(repo, kb):
    repo.upsert_lead(Lead(id="OTHER", phone="+919822222222"))
    box = ToolBox(repo, kb, "OTHER", now_fn=lambda: FROZEN_NOW)
    # Even if the model sneaks in a lead_id, the toolbox rejects the unknown argument.
    assert box.run("record_opt_out", {"lead_id": "L1"})["ok"] is False


def test_every_schema_has_a_matching_tool(tb):
    assert {s["name"] for s in TOOL_SCHEMAS} == set(tb._dispatch)
