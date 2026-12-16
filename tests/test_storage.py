"""Tests for storage and ingestion. Run with:  pytest -q

These focus on the rules that would hurt if they broke: consent, opt-outs,
duplicates and message order.
"""
from datetime import timedelta

import pytest

from db import init_db, make_engine
from ingest import ingest_rows, normalize_phone, parse_consent
from models import Channel, FollowUp, Lead, LeadStage, Message, utcnow
from repository import Repository
from synthetic_leads import DEMO_SCENARIOS, build_demo_scenarios, generate_rows


@pytest.fixture
def repo(tmp_path):
    engine = make_engine(f"sqlite:///{tmp_path / 'test.db'}")
    init_db(engine)
    return Repository(engine)


def test_lead_roundtrip(repo):
    repo.upsert_lead(Lead(id="L1", name="Asha", phone="+919811111111", monthly_bill_inr=4000))
    got = repo.get_lead("L1")
    assert got.name == "Asha" and got.monthly_bill_inr == 4000
    assert repo.find_by_phone("+919811111111").id == "L1"


@pytest.mark.parametrize("raw,expected", [
    ("9811111111", "+919811111111"),
    ("+91 98111 11111", "+919811111111"),
    ("09811111111", "+919811111111"),
    ("91-9811111111", "+919811111111"),
    ("12345", None),
    ("5811111111", None),      # Indian mobiles start with 6-9
    (None, None),
])
def test_phone_normalisation(raw, expected):
    assert normalize_phone(raw) == expected


def test_empty_consent_means_no_consent():
    assert parse_consent("") == []
    assert parse_consent("whatsapp;sms") == [Channel.WHATSAPP, Channel.SMS]
    assert parse_consent("carrier pigeon") == []


def test_ingest_rejects_and_dedupes(repo):
    rows = generate_rows(10, seed=1)
    report = ingest_rows(repo, rows)
    assert report.created == 10
    assert report.duplicates == 1
    assert len(report.rejected) == 1
    # Running the same file again must not create anyone twice.
    again = ingest_rows(repo, rows)
    assert again.created == 0


def test_opted_out_lead_is_not_revived_by_reingest(repo):
    report = ingest_rows(repo, [{"name": "Z", "phone": "9822222222", "consent_channels": "whatsapp"}])
    lead_id = report.created_ids[0]
    repo.record_opt_out(lead_id)
    again = ingest_rows(repo, [{"name": "Z", "phone": "98222 22222", "consent_channels": "whatsapp"}])
    assert again.created == 0 and again.blocked_opted_out == 1
    assert repo.get_lead(lead_id).stage == LeadStage.OPTED_OUT


def test_opt_out_cancels_followups_and_blocks_due_list(repo):
    repo.upsert_lead(Lead(id="L2", phone="+919833333333"))
    repo.add_followup(FollowUp(id="F1", lead_id="L2", due_at=utcnow() - timedelta(hours=1),
                               channel=Channel.WHATSAPP, reason="r", context_note="c"))
    assert [f.id for f in repo.due_followups()] == ["F1"]
    repo.record_opt_out("L2")
    assert repo.due_followups() == []
    assert repo.pending_followups("L2") == []


def test_due_followups_blocks_opted_out_even_if_not_cancelled(repo):
    """The safety net: flag set, follow-up left behind. It still must not be returned."""
    lead = Lead(id="L3", phone="+919844444444")
    lead.consent.opted_out = True
    repo.upsert_lead(lead)
    repo.add_followup(FollowUp(id="F2", lead_id="L3", due_at=utcnow() - timedelta(hours=1),
                               channel=Channel.SMS, reason="r", context_note="c"))
    assert repo.due_followups() == []


def test_future_followups_are_not_due(repo):
    repo.upsert_lead(Lead(id="L4", phone="+919855555555"))
    repo.add_followup(FollowUp(id="F3", lead_id="L4", due_at=utcnow() + timedelta(days=1),
                               channel=Channel.SMS, reason="r", context_note="c"))
    assert repo.due_followups() == []


def test_messages_come_back_in_conversation_order(repo):
    repo.upsert_lead(Lead(id="L5"))
    now = utcnow()
    for i, text in enumerate(["first", "second", "third"]):
        repo.add_message(Message(id=f"M{i}", lead_id="L5", role="customer", channel=Channel.WHATSAPP,
                                 text=text, created_at=now + timedelta(minutes=i)))
    assert [m.text for m in repo.get_messages("L5")] == ["first", "second", "third"]
    assert [m.text for m in repo.get_messages("L5", limit=2)] == ["second", "third"]


def test_demo_scenarios(repo):
    ids = build_demo_scenarios(repo)
    assert set(ids) == set(DEMO_SCENARIOS) and len(ids) == 7
    # The returning customer must arrive with real history, so the agent can "remember".
    returning = ids["returning_customer"]
    assert len(repo.get_messages(returning)) >= 3
    assert repo.get_lead(returning).stage == LeadStage.QUOTE_SENT
    # The opt-out customer has a pending follow-up that the opt-out must cancel.
    assert len(repo.pending_followups(ids["opt_out"])) == 1
