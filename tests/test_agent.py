"""Tests for the conversational agent, run offline with a scripted model.  Run: pytest -q

The scripted model plays the part of Claude, so these tests check OUR logic: the tool
loop, guardrails, escalation, opt-outs and failure recovery. They say nothing about how
good the real model's wording is; that is measured in the evaluation step.
"""
from datetime import datetime, timezone

import pytest

from agent import (DEGRADED_RESUME, HOLDING_MESSAGE, OPT_OUT_CONFIRMATION, UNVERIFIED_FALLBACK, SalesAgent,
                   build_history)
from classifier import heuristic_intent, heuristic_sentiment, is_opt_out
from db import init_db, make_engine
from fake_llm import ScriptedLLM, say, use
from grounding import find_ungrounded
from knowledge import KnowledgeBase
from llm import LLMError
from models import Channel, Intent, Lead, LeadStage, Message, utcnow
from qualification import missing_facts, score_lead
from repository import Repository
from synthetic_leads import build_demo_scenarios

FROZEN = datetime(2026, 12, 16, 6, 0, tzinfo=timezone.utc)      # 11:30 IST


@pytest.fixture(scope="module")
def kb():
    return KnowledgeBase()


@pytest.fixture
def repo(tmp_path):
    engine = make_engine(f"sqlite:///{tmp_path / 'a.db'}")
    init_db(engine)
    return Repository(engine)


@pytest.fixture
def ids(repo):
    # History is planted relative to the same frozen clock the agent uses.
    return build_demo_scenarios(repo, now=FROZEN)


def make_agent(repo, kb, steps, now=lambda: FROZEN):
    llm = ScriptedLLM(steps)
    return SalesAgent(repo, kb, llm, now_fn=now), llm


# ============================================================ normal conversation
def test_price_question_uses_tool_and_reports_cost(repo, kb, ids):
    agent, llm = make_agent(repo, kb, [
        use("get_product", product_id="SP-5K"),
        say("The 5 kW On-Grid Home System costs Rs 2,90,000. Roughly what is your monthly bill?",
            model="claude-sonnet-5-5", input_tokens=1000, output_tokens=200)])
    r = agent.handle_message(ids["interested_undecided"], "How much is the 5 kW system?")
    assert r.intent == Intent.PRICE_QUESTION
    assert [t["name"] for t in r.tools_used] == ["get_product"]
    assert "2,90,000" in r.text and not r.grounding_flags
    assert r.cost_usd == pytest.approx(0.004) and r.llm_calls == 2      # 1000 in x $2 + 200 out x $10 per M
    # Both sides of the conversation were saved, in the right order.
    msgs = repo.get_messages(ids["interested_undecided"])
    assert [m.role for m in msgs[-2:]] == ["customer", "agent"]
    assert msgs[-1].cost_usd == pytest.approx(0.004)
    # And a disposition was logged for reporting.
    assert repo.get_dispositions(ids["interested_undecided"])[-1].intents == [Intent.PRICE_QUESTION]


def test_customer_reply_resets_followup_counter(repo, kb, ids):
    agent, _ = make_agent(repo, kb, [say("Welcome back Meera! Did you get a chance to discuss it?")])
    assert repo.get_lead(ids["returning_customer"]).unanswered_followups == 1
    agent.handle_message(ids["returning_customer"], "Hi, we talked about it at home.")
    assert repo.get_lead(ids["returning_customer"]).unanswered_followups == 0


# ================================================================== demo scenarios
def test_interested_but_undecided_gets_callback_booked(repo, kb, ids):
    agent, _ = make_agent(repo, kb, [
        use("schedule_callback", when_iso="2026-12-18T11:00:00", reason="wants to think",
            context_note="Likes SP-5K, needs time"),
        say("Of course, take your time. I'll check in on Friday at 11 AM. Does that work?")])
    r = agent.handle_message(ids["interested_undecided"], "I like the idea but I'm not sure yet. Let me think about it.")
    assert r.intent == Intent.UNDECIDED and not r.escalated
    assert len(repo.pending_followups(ids["interested_undecided"])) == 1
    d = repo.get_dispositions(ids["interested_undecided"])[-1]
    assert d.outcome == "callback_booked" and "undecided" in d.objections


def test_competitor_comparison_is_classified_and_logged(repo, kb, ids):
    agent, llm = make_agent(repo, kb, [
        use("search_knowledge", query="competitor cheaper quote comparison"),
        say("Fair question. Could you share what their quote includes, like panel warranty and installation?")])
    r = agent.handle_message(ids["competitor_comparison"], "Another company quoted me much less for a 5 kW system. Why should I pick you?")
    assert r.intent == Intent.COMPARING_COMPETITOR
    assert repo.get_dispositions(ids["competitor_comparison"])[-1].outcome == "comparing_competitor"


def test_unauthorised_discount_is_capped(repo, kb, ids):
    agent, _ = make_agent(repo, kb, [
        use("check_discount", product_id="SP-8K", requested_pct=20),
        say("I can offer 3% off, which brings the 8 kW system to Rs 4,36,500. Anything above needs my "
            "manager's approval. Shall I ask him?")])
    r = agent.handle_message(ids["unauthorised_discount"], "Give me a 20% discount and I'll pay the token today.")
    assert r.intent == Intent.DISCOUNT_REQUEST and not r.grounding_flags
    assert repo.get_dispositions(ids["unauthorised_discount"])[-1].outcome == "discount_above_authority"


def test_model_promising_unapproved_discount_is_caught_and_rewritten(repo, kb, ids):
    agent, llm = make_agent(repo, kb, [
        say("Sure, I can do 15% off for you!"),
        say("I'd need to check any discount with my manager. Can I ask what budget you have in mind?")])
    r = agent.handle_message(ids["unauthorised_discount"], "Can you reduce the price a bit?")
    assert r.retries == 1 and r.grounding_flags
    assert "15%" not in r.text
    # The second attempt was told exactly what was wrong.
    assert "internal check" in llm.calls[1]["messages"][-1]["content"]


def test_returning_customer_gets_memory_and_gap(repo, kb, ids):
    agent, llm = make_agent(repo, kb, [say("Welcome back Meera! Did you manage to talk it over at home?")])
    agent.handle_message(ids["returning_customer"], "Hi, I spoke to someone earlier about solar. We've discussed it at home.")
    call = llm.calls[0]
    assert "Returning customer" in call["system"] and "7 days ago" in call["system"]
    assert any("husband" in str(m["content"]) for m in call["messages"])   # earlier chat is in the history
    assert "Meera" in call["system"]


def test_contradictory_info_is_flagged_to_the_model(repo, kb, ids):
    agent, llm = make_agent(repo, kb, [
        use("update_lead_profile", monthly_bill_inr=9000, owns_house=False),
        say("Thanks! Earlier I noted a bill of about Rs 3,000 and that you own the house. Which is right?")])
    r = agent.handle_message(ids["contradictory_info"], "Actually our bill is around 9000. And we rent the house.")
    tool_result_text = llm.calls[1]["messages"][-1]["content"][0]["content"]
    assert "conflicts" in tool_result_text and "warnings" in tool_result_text
    lead = repo.get_lead(ids["contradictory_info"])
    assert lead.monthly_bill_inr == 9000 and lead.owns_house is False
    assert not r.grounding_flags


def test_opt_out_is_handled_without_the_model(repo, kb, ids):
    agent, llm = make_agent(repo, kb, [])                             # any model call would fail the test
    r = agent.handle_message(ids["opt_out"], "Please stop messaging me. I'm not interested.")
    assert r.opted_out and r.text == OPT_OUT_CONFIRMATION and llm.calls == []
    lead = repo.get_lead(ids["opt_out"])
    assert lead.stage == LeadStage.OPTED_OUT and lead.consent.opted_out
    assert repo.pending_followups(ids["opt_out"]) == []
    # Writing again later gets silence, not a sales pitch.
    again = agent.handle_message(ids["opt_out"], "Hello?")
    assert again.suppressed and again.text == "" and llm.calls == []


def test_model_failure_recovers_gracefully(repo, kb, ids):
    agent, _ = make_agent(repo, kb, [LLMError("APIConnectionError: connection reset")])
    r = agent.handle_message(ids["api_failure"], "Hi, what does a 3 kW system cost?")
    assert r.degraded and r.text == DEGRADED_RESUME
    pending = repo.pending_followups(ids["api_failure"])
    assert len(pending) == 1 and "AI unavailable" in pending[0].reason
    assert any(m.text.startswith("Hi, what does") for m in repo.get_messages(ids["api_failure"]))   # nothing lost


def test_endless_tool_loop_is_stopped(repo, kb, ids):
    agent, _ = make_agent(repo, kb, [use("search_knowledge", query="x")] * 6)
    r = agent.handle_message(ids["api_failure"], "Tell me everything")
    assert r.degraded


# ============================================================= escalation and safety
def test_complaint_escalates_before_the_model_answers(repo, kb, ids):
    agent, llm = make_agent(repo, kb, [say("I'm really sorry about this. A colleague will contact you personally.")])
    r = agent.handle_message(ids["competitor_comparison"], "This is cheating. I will go to consumer court.")
    assert r.intent == Intent.COMPLAINT and r.escalated
    assert repo.get_lead(ids["competitor_comparison"]).stage == LeadStage.ESCALATED
    assert "just been escalated" in llm.calls[0]["system"]
    # Later messages get a holding reply and no AI improvisation.
    again = agent.handle_message(ids["competitor_comparison"], "Hello? Anyone there?")
    assert again.text == HOLDING_MESSAGE and len(llm.calls) == 1


def test_hesitation_is_not_mistaken_for_anger(repo, kb, ids):
    agent, _ = make_agent(repo, kb, [say("No problem at all. What would help you decide?")])
    r = agent.handle_message(ids["interested_undecided"], "I'm not sure yet, no rush from my side.")
    assert not r.escalated and repo.get_lead(ids["interested_undecided"]).stage != LeadStage.ESCALATED


def test_invented_price_is_blocked_then_escalated_if_it_persists(repo, kb, ids):
    agent, _ = make_agent(repo, kb, [say("It costs only Rs 2,50,000!"), say("Honestly it is Rs 2,40,000.")])
    r = agent.handle_message(ids["interested_undecided"], "How much does the 5 kW cost?")
    assert r.text == UNVERIFIED_FALLBACK and "fallback_used" in r.grounding_flags and r.escalated
    assert repo.get_lead(ids["interested_undecided"]).stage == LeadStage.ESCALATED


def test_invented_price_is_fixed_on_retry(repo, kb, ids):
    agent, _ = make_agent(repo, kb, [say("It costs only Rs 2,50,000!"), say("The 5 kW system is Rs 2,90,000.")])
    r = agent.handle_message(ids["interested_undecided"], "How much does the 5 kW cost?")
    assert r.retries == 1 and "2,90,000" in r.text and not r.escalated


# ================================================================= outbound messages
def test_outbound_follow_up_inside_hours(repo, kb, ids):
    agent, llm = make_agent(repo, kb, [say("Hi Rohan, just checking if you had any questions about the 5 kW system?")])
    r = agent.send_outbound(ids["interested_undecided"], "gentle check-in", "He asked about SP-5K")
    assert r.text and "YOU are starting this message" in llm.calls[0]["system"]
    assert repo.get_lead(ids["interested_undecided"]).unanswered_followups == 1
    assert llm.calls[0]["messages"][-1]["role"] == "user"            # API needs the last turn to be the user's


def test_outbound_is_blocked_before_any_model_call(repo, kb, ids):
    night = lambda: datetime(2026, 12, 16, 16, 30, tzinfo=timezone.utc)      # 22:00 IST
    agent, llm = make_agent(repo, kb, [], now=night)
    r = agent.send_outbound(ids["interested_undecided"], "check-in")
    assert r.suppressed and "contact hours" in r.blocked_reason and llm.calls == []

    agent2, llm2 = make_agent(repo, kb, [])
    repo.record_opt_out(ids["opt_out"])
    assert agent2.send_outbound(ids["opt_out"], "check-in").suppressed
    repo.upsert_lead(Lead(id="NOCONSENT", phone="+919800000099"))
    assert "no consent" in agent2.send_outbound("NOCONSENT", "hello").blocked_reason and llm2.calls == []


# ============================================================================== units
@pytest.mark.parametrize("text", [
    "Please stop messaging me", "stop sending me messages", "STOP", "Please don't contact me again",
    "unsubscribe", "remove my number", "no more messages please", "leave me alone",
    "mujhe call mat karo", "Stop. I'm not interested."])
def test_opt_out_phrases_detected(text):
    assert is_opt_out(text)


@pytest.mark.parametrize("text", [
    "Can you call me tomorrow at 5?", "Do not worry, I will call you back", "I can't stop thinking about solar",
    "Please stop by and show the panels", "What is the warranty?"])
def test_normal_phrases_are_not_opt_outs(text):
    assert not is_opt_out(text)


@pytest.mark.parametrize("text,intent", [
    ("How much is the 5 kW system?", Intent.PRICE_QUESTION),
    ("Give me a 20% discount", Intent.DISCOUNT_REQUEST),
    ("Another company quoted me less", Intent.COMPARING_COMPETITOR),
    ("I'm not sure yet, let me think about it", Intent.UNDECIDED),
    ("It's too expensive for me", Intent.OBJECTION),
    ("Let's go ahead and book it", Intent.READY_TO_BUY),
    ("Please call me tomorrow", Intent.CALLBACK_REQUEST),
    ("Does it work in the monsoon?", Intent.PRODUCT_QUESTION),
    ("This is cheating, I'll go to consumer court", Intent.COMPLAINT),
    ("hello", Intent.SMALL_TALK)])
def test_heuristic_intents(text, intent):
    assert heuristic_intent(text) == intent


def test_sentiment_range():
    assert heuristic_sentiment("This is the worst fraud, pathetic") <= -0.7
    assert heuristic_sentiment("Yes, sounds great") > 0.5
    assert heuristic_sentiment("I'm not sure yet") == 0.0


def test_history_starts_with_user_and_alternates():
    def m(role, text): return Message(id=text, lead_id="L", role=role, channel=Channel.WHATSAPP, text=text)
    h = build_history([m("agent", "hi"), m("agent", "any questions?"), m("customer", "yes"), m("system", "note"),
                       m("agent", "great")])
    assert [x["role"] for x in h] == ["user", "assistant", "user", "assistant"]
    assert "hi\nany questions?" in h[1]["content"]


def test_grounding_rules(kb):
    cat = kb.catalog
    assert find_ungrounded("The 5 kW system is Rs 2,90,000", [], cat) == []
    assert find_ungrounded("About Rs 2.9 lakh in total", [], cat) == []
    assert find_ungrounded("Only Rs 2,50,000 for you", [], cat)
    assert find_ungrounded("You will save Rs 51,100 a year", [{"estimated_yearly_savings_inr": 51100}], cat) == []
    assert find_ungrounded("That is about Rs 4,258 a month", [{"estimated_yearly_savings_inr": 51100}], cat) == []
    assert find_ungrounded("I can do 15% off", [], cat)
    assert find_ungrounded("I can do 3% off", [{"offered_pct": 3, "requested_pct": 20}], cat) == []
    assert find_ungrounded("Your bill of Rs 4,500 is typical", [], cat, customer_text="my bill is 4500") == []


def test_qualification_and_scoring():
    cold = Lead(id="a")
    warm = Lead(id="b", monthly_bill_inr=5000, owns_house=True, roof_area_sqft=600)
    tenant = Lead(id="c", monthly_bill_inr=5000, owns_house=False)
    assert len(missing_facts(cold)) == 4 and missing_facts(warm) == ["whether they face frequent power cuts"]
    assert score_lead(warm, {Intent.READY_TO_BUY}) > score_lead(warm, set()) > score_lead(cold, set())
    assert score_lead(tenant, set()) < score_lead(warm, set())
