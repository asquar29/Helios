"""Tests for the follow-up engine (step 5), offline with a scripted model.  Run: pytest -q

Clock frozen at Wed 16 Dec 2026, 11:30 IST unless a test moves it.
"""
from datetime import datetime, timedelta, timezone

import pytest

from agent import SalesAgent
from classifier import heuristic_intent, is_opt_out
from db import init_db, make_engine
from fake_llm import ScriptedLLM, say
from followups import FollowUpEngine, PURPOSES, choose_channel, decide
from knowledge import KnowledgeBase
from llm import LLMError
from models import (Channel, Consent, Disposition, FollowUp, Intent, Lead, LeadStage, LossReason, Message)
from policy import to_ist
from repository import Repository
from synthetic_leads import build_demo_scenarios

FROZEN = datetime(2026, 12, 16, 6, 0, tzinfo=timezone.utc)          # 11:30 IST
NIGHT = datetime(2026, 12, 16, 17, 0, tzinfo=timezone.utc)          # 22:30 IST


@pytest.fixture(scope="module")
def kb():
    return KnowledgeBase()


@pytest.fixture
def repo(tmp_path):
    engine = make_engine(f"sqlite:///{tmp_path / 'f.db'}")
    init_db(engine)
    return Repository(engine)


def make_engine_with(repo, kb, steps, now=FROZEN):
    clock = {"now": now}
    llm = ScriptedLLM(steps)
    agent = SalesAgent(repo, kb, llm, now_fn=lambda: clock["now"])
    return FollowUpEngine(repo, agent, now_fn=lambda: clock["now"]), llm, clock


def lead(id="L1", channels=(Channel.WHATSAPP, Channel.SMS), **kw):
    return Lead(id=id, name="Asha", phone="+919811111111",
                consent=Consent(allowed_channels=list(channels), preferred_channel=channels[0] if channels else None),
                **kw)


def msg(role, text, at, channel=Channel.WHATSAPP, intent=None):
    return Message(id=f"M-{role}-{at.timestamp()}-{text[:5]}", lead_id="L1", role=role, channel=channel,
                   text=text, created_at=at, intent=intent)


# ================================================================ opt-out wording
@pytest.mark.parametrize("text", ["mujhe call mat karo", "message mat bhejo", "please messages band karo",
                                  "whatsapp pe message mat karo", "pareshan mat karo", "call na karo"])
def test_hinglish_opt_outs_still_detected(text):
    assert is_opt_out(text)


@pytest.mark.parametrize("text", ["tension mat karo, main soch raha hoon", "jaldi mat karo", "chinta mat karo",
                                  "light band karo", "bijli band ho jaati hai roz"])
def test_everyday_hinglish_is_not_an_opt_out(text):
    # These used to match the old rule, which would have silently lost the customer.
    assert not is_opt_out(text)


@pytest.mark.parametrize("text,intent", [
    ("I'm not interested, thanks", Intent.NOT_INTERESTED),
    ("No thank you, we already installed solar", Intent.NOT_INTERESTED),
    ("I'm not interested in the battery, just on-grid", Intent.PRODUCT_QUESTION),
])
def test_not_interested_intent(text, intent):
    assert heuristic_intent(text) == intent


# =================================================================== decide()
def test_new_lead_gets_first_contact_quickly():
    p = decide(lead(), [], [], [], [], FROZEN)
    assert p.action == "schedule" and p.purpose_key == "first_contact"
    assert p.channel == Channel.WHATSAPP and timedelta(0) < p.due_at - FROZEN <= timedelta(minutes=10)


def test_no_consent_means_we_wait_for_them():
    p = decide(lead(channels=()), [], [], [], [], FROZEN)
    assert p.action == "none" and "no consent" in p.reason


def test_new_lead_at_night_waits_for_morning():
    p = decide(lead(), [], [], [], [], NIGHT)
    assert to_ist(p.due_at).hour == 9


@pytest.mark.parametrize("stage", [LeadStage.ESCALATED, LeadStage.LOST, LeadStage.CONVERTED, LeadStage.OPTED_OUT])
def test_closed_or_human_owned_leads_are_left_alone(stage):
    assert decide(lead(stage=stage), [], [], [], [], FROZEN).action == "none"


def test_existing_plan_is_not_duplicated():
    fu = FollowUp(id="F", lead_id="L1", due_at=FROZEN + timedelta(days=1), channel=Channel.WHATSAPP,
                  reason="callback: think", context_note="")
    assert decide(lead(), [], [fu], [], [], FROZEN).action == "wait"


def test_unanswered_customer_message_is_answered_and_does_not_count():
    msgs = [msg("agent", "hi", FROZEN - timedelta(hours=3)), msg("customer", "bill is 4000", FROZEN - timedelta(hours=2))]
    p = decide(lead(stage=LeadStage.CONTACTED), msgs, [], [], [], FROZEN)
    assert p.action == "schedule" and p.purpose_key == "reply_owed"
    assert FollowUpEngine._purpose(FollowUp(id="x", lead_id="L1", due_at=FROZEN, channel=Channel.SMS,
                                            reason="nudge: reply_owed", context_note=""))[1] is False


def test_next_nudge_follows_the_gap_and_the_customers_usual_hour():
    sent = FROZEN - timedelta(hours=1)                                   # 10:30 IST today
    msgs = [msg("customer", "tell me more", FROZEN - timedelta(hours=8, minutes=30)),   # 03:00 UTC = 08:30 IST
            msg("customer", "ok", FROZEN - timedelta(hours=2)),                          # 09:30 IST
            msg("agent", "here you go", sent)]
    p = decide(lead(stage=LeadStage.CONTACTED, monthly_bill_inr=3000), msgs, [], [], [], FROZEN)
    assert p.action == "schedule" and p.purpose_key == "checkin"
    assert p.due_at >= sent + timedelta(hours=24)                        # first gap is 24h
    assert 9 <= to_ist(p.due_at).hour < 20                               # never outside contact hours
    assert "Their last words" in p.context_note


def test_usual_hour_never_delays_a_nudge_by_a_whole_day():
    from followups import _when
    base = datetime(2026, 12, 17, 9, 37, tzinfo=timezone.utc)           # Thu 15:07 IST
    due, _ = _when(base, FROZEN, hour=15)
    assert to_ist(due).strftime("%a %H:%M") == "Thu 15:00"


def test_channel_switches_after_two_ignored_messages():
    l = lead()
    msgs = [msg("customer", "hi", FROZEN - timedelta(days=5)),
            msg("agent", "a", FROZEN - timedelta(days=4)), msg("agent", "b", FROZEN - timedelta(days=2))]
    ch, why = choose_channel(l, msgs)
    assert ch == Channel.SMS and "switched away from whatsapp" in why
    ch1, _ = choose_channel(l, msgs[:2])
    assert ch1 == Channel.WHATSAPP                                       # one ignored message: stay put


def test_channel_is_never_one_without_consent():
    l = lead(channels=(Channel.WHATSAPP,))
    msgs = [msg("agent", "a", FROZEN - timedelta(days=4)), msg("agent", "b", FROZEN - timedelta(days=2))]
    assert choose_channel(l, msgs)[0] == Channel.WHATSAPP


def test_final_message_then_stop_after_quiet_period():
    last = FROZEN - timedelta(days=3)
    msgs = [msg("customer", "hi", last - timedelta(days=30)), msg("agent", "final", last)]
    l = lead(stage=LeadStage.CONTACTED, unanswered_followups=4)
    assert decide(l, msgs, [], [], [], FROZEN).purpose_key == "final"
    l.unanswered_followups = 5
    assert decide(l, msgs, [], [], [], FROZEN).action == "wait"
    p = decide(l, msgs, [], [], [], last + timedelta(days=15))
    assert p.action == "stop" and p.loss_reason == LossReason.NO_RESPONSE


def test_clear_no_stops_the_chase_with_a_reason():
    msgs = [msg("customer", "another company is cheaper", FROZEN - timedelta(hours=3), intent=Intent.COMPARING_COMPETITOR),
            msg("customer", "Not interested, going with them", FROZEN - timedelta(hours=2), intent=Intent.NOT_INTERESTED),
            msg("agent", "Understood, thank you", FROZEN - timedelta(hours=2))]
    p = decide(lead(stage=LeadStage.CONTACTED), msgs, [], [], [], FROZEN)
    assert p.action == "stop" and p.loss_reason == LossReason.COMPETITOR


def test_hot_silent_lead_goes_to_a_human():
    l = lead(stage=LeadStage.QUOTE_SENT, monthly_bill_inr=5000, owns_house=True, interested_product_ids=["SP-5K"],
             unanswered_followups=2)
    msgs = [msg("customer", "nice", FROZEN - timedelta(days=6)), msg("agent", "x", FROZEN - timedelta(days=2))]
    p = decide(l, msgs, [], [], [], FROZEN)
    assert p.action == "escalate" and p.priority == "high"


def test_cold_silent_lead_keeps_getting_nudges_not_a_human():
    l = lead(stage=LeadStage.CONTACTED, unanswered_followups=2)
    msgs = [msg("customer", "hi", FROZEN - timedelta(days=6)), msg("agent", "x", FROZEN - timedelta(days=5))]
    assert decide(l, msgs, [], [], [], FROZEN).action == "schedule"


def test_pending_discount_decision_goes_to_a_manager():
    l = lead(stage=LeadStage.CONTACTED, unanswered_followups=1)
    msgs = [msg("customer", "20% off?", FROZEN - timedelta(days=3)), msg("agent", "3% max", FROZEN - timedelta(days=2))]
    d = Disposition(lead_id="L1", summary="asked 20%", outcome="discount_above_authority")
    assert decide(l, msgs, [], [], [d], FROZEN).action == "escalate"


# ============================================================== the engine, end to end
def test_tick_plans_then_sends_and_logs_why(repo, kb):
    repo.upsert_lead(lead())
    engine, llm, clock = make_engine_with(repo, kb, [say("Hi Asha, this is Sunny from SunPeak Solar. What is your monthly bill?")])
    r = engine.tick()
    assert r.planned == 1 and r.sent == 0                               # due in 5 minutes, not yet
    clock["now"] = FROZEN + timedelta(minutes=10)
    r = engine.tick()
    assert r.sent == 1 and len(llm.calls) == 1
    assert "first contact" in llm.calls[0]["system"]
    l = repo.get_lead("L1")
    assert l.unanswered_followups == 1 and l.stage == LeadStage.CONTACTED
    assert [d.action for d in repo.get_decisions("L1")] == ["plan", "send"]
    assert repo.get_decisions("L1")[0].channel == Channel.WHATSAPP


def test_night_tick_reschedules_without_calling_the_model(repo, kb):
    repo.upsert_lead(lead())
    repo.add_followup(FollowUp(id="F1", lead_id="L1", due_at=NIGHT - timedelta(minutes=1), channel=Channel.WHATSAPP,
                               reason="nudge: checkin", context_note="c"))
    engine, llm, _ = make_engine_with(repo, kb, [], now=NIGHT)
    r = engine.run_due()
    assert r.rescheduled == 1 and llm.calls == []
    assert to_ist(repo.pending_followups("L1")[0].due_at).hour == 9


def test_opt_out_after_planning_means_nothing_is_sent(repo, kb):
    repo.upsert_lead(lead())
    engine, llm, clock = make_engine_with(repo, kb, [])
    engine.plan()
    repo.record_opt_out("L1")
    clock["now"] = FROZEN + timedelta(hours=1)
    r = engine.tick()
    assert r.sent == 0 and llm.calls == []


def test_opted_out_row_left_behind_is_still_never_sent(repo, kb):
    l = lead()
    l.consent.opted_out = True
    repo.upsert_lead(l)
    repo.add_followup(FollowUp(id="F1", lead_id="L1", due_at=FROZEN - timedelta(hours=1), channel=Channel.WHATSAPP,
                               reason="nudge: checkin", context_note="c"))
    engine, llm, _ = make_engine_with(repo, kb, [])
    assert engine.tick().sent == 0 and llm.calls == []


def test_model_failure_retries_then_hands_to_a_human(repo, kb):
    repo.upsert_lead(lead(stage=LeadStage.CONTACTED))
    repo.add_followup(FollowUp(id="F1", lead_id="L1", due_at=FROZEN - timedelta(minutes=1), channel=Channel.WHATSAPP,
                               reason="nudge: checkin", context_note="c"))
    engine, llm, clock = make_engine_with(repo, kb, [LLMError("down")] * 3)
    for i in range(3):
        r = engine.run_due()
        clock["now"] += timedelta(hours=1)
    assert r.escalated == 1 and repo.get_lead("L1").stage == LeadStage.ESCALATED
    assert repo.pending_followups("L1") == []
    assert [d.action for d in repo.get_decisions("L1")] == ["reschedule", "reschedule", "escalate"]


def test_failed_send_does_not_count_as_an_unanswered_follow_up(repo, kb):
    repo.upsert_lead(lead(stage=LeadStage.CONTACTED))
    repo.add_followup(FollowUp(id="F1", lead_id="L1", due_at=FROZEN - timedelta(minutes=1), channel=Channel.WHATSAPP,
                               reason="nudge: checkin", context_note="c"))
    engine, _, _ = make_engine_with(repo, kb, [LLMError("down")])
    engine.run_due()
    assert repo.get_lead("L1").unanswered_followups == 0


def test_not_interested_lead_is_closed_and_left_alone(repo, kb):
    repo.upsert_lead(lead(stage=LeadStage.CONTACTED))
    engine, llm, _ = make_engine_with(repo, kb, [say("Understood, thank you for letting me know. All the best!")])
    reply = engine.agent.handle_message("L1", "I'm not interested, thanks")
    assert reply.intent == Intent.NOT_INTERESTED
    assert repo.get_dispositions("L1")[-1].outcome == "not_interested"
    r = engine.tick()
    assert r.stopped == 1 and repo.get_lead("L1").stage == LeadStage.LOST
    assert engine.tick().planned == 0 and len(llm.calls) == 1


def test_customer_reply_cancels_planned_nudges_but_keeps_agreed_callbacks(repo, kb):
    repo.upsert_lead(lead(stage=LeadStage.CONTACTED))
    for fid, reason in [("N1", "nudge: checkin"), ("C1", "callback: wants Friday")]:
        repo.add_followup(FollowUp(id=fid, lead_id="L1", due_at=FROZEN + timedelta(days=1),
                                   channel=Channel.WHATSAPP, reason=reason, context_note="c"))
    engine, _, _ = make_engine_with(repo, kb, [say("Sure, happy to help.")])
    engine.agent.handle_message("L1", "hello again")
    assert [f.id for f in repo.pending_followups("L1")] == ["C1"]


def test_agreed_callback_is_sent_with_its_own_purpose(repo, kb):
    repo.upsert_lead(lead(stage=LeadStage.CONTACTED))
    repo.add_followup(FollowUp(id="C1", lead_id="L1", due_at=FROZEN - timedelta(minutes=1), channel=Channel.WHATSAPP,
                               reason="callback: wants to discuss with family", context_note="Liked SP-5K"))
    engine, llm, _ = make_engine_with(repo, kb, [say("Hi Asha, as promised I'm checking in. Did the family discussion help?")])
    assert engine.run_due().sent == 1
    assert "agreed to (wants to discuss with family)" in llm.calls[0]["system"] and "Liked SP-5K" in llm.calls[0]["system"]


def test_a_follow_up_can_only_be_claimed_once(repo):
    repo.upsert_lead(lead())
    repo.add_followup(FollowUp(id="F1", lead_id="L1", due_at=FROZEN, channel=Channel.WHATSAPP,
                               reason="nudge: checkin", context_note="c"))
    assert repo.claim_followup("F1") is True
    assert repo.claim_followup("F1") is False


def test_send_limit_per_tick(repo, kb):
    for i in range(4):
        repo.upsert_lead(lead(id=f"L{i}"))
        repo.add_followup(FollowUp(id=f"F{i}", lead_id=f"L{i}", due_at=FROZEN - timedelta(minutes=1),
                                   channel=Channel.WHATSAPP, reason="nudge: checkin", context_note="c"))
    engine, llm, _ = make_engine_with(repo, kb, [say("Hi!")] * 2)
    engine.max_sends = 2
    r = engine.run_due()
    assert r.sent == 2 and len(repo.due_followups(FROZEN)) == 2          # the rest wait for the next tick


def test_dry_run_writes_nothing(repo, kb):
    build_demo_scenarios(repo, now=FROZEN)
    engine, llm, _ = make_engine_with(repo, kb, [])
    plans = engine.plan(dry_run=True)
    assert plans and repo.get_decisions() == [] and llm.calls == []
    by_id = {l.id: p for l, p in plans}
    assert by_id["L-demo-opt_out"].action == "wait"                      # its follow-up is already planned
    assert by_id["L-demo-api_failure"].purpose_key == "first_contact"


def test_scheduler_registers_one_non_overlapping_job(repo, kb):
    from scheduler import make_scheduler
    engine, _, _ = make_engine_with(repo, kb, [])
    job = make_scheduler(engine, every_minutes=5).get_job("followups")
    assert job.max_instances == 1 and job.coalesce is True


def test_every_purpose_key_has_text():
    assert {"first_contact", "reply_owed", "checkin", "value", "next_step", "nudge", "final"} <= set(PURPOSES)
