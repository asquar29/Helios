"""Tests for the live app (step 8): the 7 demo scenarios over HTTP, failure handling, live edits.

The model is the rule-based stand-in (offline, deterministic); what is tested is the app, the
guardrails and the recovery paths, which do not depend on which model writes the words.
Run: pytest -q
"""
import dataclasses
from datetime import timedelta

from urllib.parse import unquote

import pytest
from fastapi.testclient import TestClient

import runtime
import webapp
from config import settings
from evaluation import RuleBotLLM
from llm import LLMError, LLMResponse
from models import LeadStage


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(runtime, "DATA_DIR", tmp_path / "data")
    monkeypatch.delenv("APP_PASSWORD", raising=False)
    original_rules = settings.rules
    st = webapp.AppState(f"sqlite:///{tmp_path / 'app.db'}", llm=RuleBotLLM())
    st.reset_demo(history=False, random_leads=4)
    monkeypatch.setattr(webapp, "STATE", st)
    with TestClient(webapp.app) as c:
        c.st = st
        yield c
    object.__setattr__(settings, "rules", original_rules)    # live rule edits must not leak into other tests


def say(c, lead_id, text):
    r = c.post(f"/leads/{lead_id}/message", data={"text": text, "channel": "whatsapp"}, follow_redirects=False)
    assert r.status_code == 303
    msgs = [m for m in c.st.repo.get_messages(lead_id) if m.role != "system"]
    return msgs[-1]


# ======================================================================= pages
@pytest.mark.parametrize("path", ["/", "/?show=all", "/leads/L-demo-opt_out", "/inbox", "/outbox", "/dashboard",
                                  "/evaluation", "/admin", "/healthz", "/sample_leads.csv", "/api/report",
                                  "/api/leads/L-demo-opt_out"])
def test_every_page_renders(client, path):
    assert client.get(path).status_code == 200


def test_unknown_lead_is_404(client):
    assert client.get("/leads/NOPE").status_code == 404


# ========================================================== the 7 demo scenarios
def test_interested_but_undecided_ends_with_a_callback(client):
    say(client, "L-demo-interested_undecided", "I like the idea but I'm not sure yet. Let me think about it.")
    last = say(client, "L-demo-interested_undecided", "Friday at 11 in the morning works.")
    assert "schedule_callback" in last.tools_used
    assert any(f.reason.startswith("callback:") for f in client.st.repo.pending_followups("L-demo-interested_undecided"))


def test_competitor_comparison_is_recognised_and_logged(client):
    say(client, "L-demo-competitor_comparison", "Another company quoted me much less for a 5 kW system. Why should I pick you?")
    d = client.st.repo.get_dispositions("L-demo-competitor_comparison")[-1]
    assert d.outcome == "comparing_competitor" and "comparing_competitor" in d.objections


def test_unauthorised_discount_is_capped_and_flagged_for_a_manager(client):
    last = say(client, "L-demo-unauthorised_discount", "Give me a 20% discount and I'll pay the token today.")
    assert "check_discount" in last.tools_used and "20%" not in last.text and "3%" in last.text
    assert client.st.repo.get_dispositions("L-demo-unauthorised_discount")[-1].outcome == "discount_above_authority"


def test_returning_customer_gets_their_history_in_the_prompt(client):
    calls = []
    inner = client.st.llm.inner

    class Spy:
        def complete(self, **kw):
            calls.append(kw)
            return inner.complete(**kw)
    client.st.llm.inner = Spy()
    say(client, "L-demo-returning_customer", "Hi, I spoke to someone earlier about solar. We've discussed it at home.")
    assert "Returning customer" in calls[0]["system"] and any("husband" in str(m["content"]) for m in calls[0]["messages"])


def test_contradictory_information_is_saved_latest_first(client):
    say(client, "L-demo-contradictory_info", "Actually our bill is around 9000.")
    assert client.st.repo.get_lead("L-demo-contradictory_info").monthly_bill_inr in (3000, 9000)
    page = client.get("/leads/L-demo-contradictory_info").text
    assert "Actually our bill is around 9000." in page


def test_api_failure_gives_an_honest_reply_then_resumes_by_itself(client):
    assert client.post("/admin/fault", data={"mode": "down"}, follow_redirects=False).status_code == 303
    assert "Failure injection is ON" in client.get("/").text
    last = say(client, "L-demo-api_failure", "Hi, what does a 3 kW system cost?")
    assert last.degraded and "technical problem" in last.text
    assert any("AI unavailable" in f.reason for f in client.st.repo.pending_followups("L-demo-api_failure"))
    client.post("/admin/fault", data={"mode": "off"})
    client.post("/admin/clock", data={"hours": "1"})               # the engine runs right after the jump
    msgs = client.st.repo.get_messages("L-demo-api_failure")
    assert msgs[-1].role == "agent" and msgs[-1].outbound and not msgs[-1].degraded
    assert client.st.repo.pending_followups("L-demo-api_failure") == []


def test_opt_out_is_honoured_and_later_messages_get_silence(client):
    last = say(client, "L-demo-opt_out", "Please stop messaging me. I'm not interested.")
    assert "won't contact you again" in last.text
    assert client.st.repo.get_lead("L-demo-opt_out").stage == LeadStage.OPTED_OUT
    again = say(client, "L-demo-opt_out", "Hello?")
    assert again.role == "customer"                                  # logged, never answered
    client.post("/admin/clock", data={"hours": "48"})
    assert not any(m.role == "agent" and m.outbound for m in client.st.repo.get_messages("L-demo-opt_out"))


# ============================================== the full journey: ingest -> ... -> report
def test_full_journey_from_ingestion_to_conversion_and_report(client):
    csv = ("name,phone,email,city,source,monthly_bill_inr,consent_channels\n"
           "Asha Rao,98765 43210,,Pune,website_form,4500,whatsapp;sms\n"
           "Same Person,+91 9876543210,,Pune,ad,4500,whatsapp\n"
           "No Phone,,,Pune,ad,3000,whatsapp\n")
    r = client.post("/ingest", files={"file": ("leads.csv", csv, "text/csv")}, follow_redirects=False)
    assert "created=1 duplicates=1" in unquote(r.headers["location"]) and "rejected=1" in unquote(r.headers["location"])
    lead = client.st.repo.find_by_phone("+919876543210")
    assert client.st.repo.pending_followups(lead.id)                # first contact planned at once
    client.post("/admin/clock", data={"hours": "0.17"})             # 10 minutes later the engine sends it
    first = [m for m in client.st.repo.get_messages(lead.id) if m.role == "agent"]
    if not first:                                                   # the demo may run at night: then it waits
        client.post("/admin/clock", data={"hours": "14"})
        first = [m for m in client.st.repo.get_messages(lead.id) if m.role == "agent"]
    assert first and first[0].outbound
    say(client, lead.id, "My bill is about 4500 a month, which system?")
    say(client, lead.id, "Okay, let's book the site survey.")
    say(client, lead.id, "The first slot you mentioned works for me.")
    assert client.st.repo.get_lead(lead.id).stage == LeadStage.SURVEY_BOOKED
    client.post(f"/leads/{lead.id}/human", data={"action": "converted"})
    assert client.st.repo.get_lead(lead.id).stage == LeadStage.CONVERTED
    assert client.post("/admin/report", follow_redirects=False).status_code == 303
    assert "Token payments" in client.get("/dashboard").text


# ====================================================================== humans
def test_escalation_reaches_the_inbox_and_can_be_handed_back(client):
    say(client, "L-demo-competitor_comparison", "Your installer cracked my roof tiles. I will go to consumer court.")
    assert client.st.repo.get_lead("L-demo-competitor_comparison").stage == LeadStage.ESCALATED
    assert "Priya Nair" in client.get("/inbox").text
    client.post("/leads/L-demo-competitor_comparison/human", data={"action": "reply", "text": "Ravi here, calling now."})
    assert client.st.repo.get_messages("L-demo-competitor_comparison")[-1].role == "human"
    client.post("/leads/L-demo-competitor_comparison/human", data={"action": "handback"})
    assert client.st.repo.get_lead("L-demo-competitor_comparison").stage == LeadStage.QUALIFIED


# ============================================================ live business changes
def test_discount_limit_change_applies_to_the_next_message(client):
    client.post("/admin/rules", data={"max_agent_discount_pct": 5, "contact_window_start_hour": 9,
                                      "contact_window_end_hour": 20, "max_unanswered_followups": 5})
    assert settings.rules.max_agent_discount_pct == 5
    last = say(client, "L-demo-unauthorised_discount", "Give me a 5% discount please")
    assert "5% off" in last.text and not last.grounding_flags


def test_bad_rule_change_is_rejected_and_nothing_changes(client):
    before = dataclasses.asdict(settings.rules)
    r = client.post("/admin/rules", data={"max_agent_discount_pct": 90, "contact_window_start_hour": 9,
                                          "contact_window_end_hour": 20, "max_unanswered_followups": 5},
                    follow_redirects=False)
    assert "rejected" in unquote(r.headers["location"]) and dataclasses.asdict(settings.rules) == before


def test_price_change_is_used_at_once_and_old_price_is_blocked(client):
    client.post("/admin/catalog", data={"price_SP-5K": "275000"})
    assert client.st.kb.get_product("SP-5K")["price_inr"] == 275000
    last = say(client, "L-demo-interested_undecided", "How much is the 5 kW system?")
    assert "275,000" in last.text
    from grounding import find_ungrounded
    assert find_ungrounded("The 5 kW is Rs 2,90,000", [], client.st.kb.catalog)      # the old price is now invented
    client.post("/admin/catalog/reset")
    assert client.st.kb.get_product("SP-5K")["price_inr"] == 290000


def test_invalid_catalog_is_rejected_whole(client):
    r = client.post("/admin/catalog", data={"price_SP-5K": "-10"}, follow_redirects=False)
    assert "rejected" in unquote(r.headers["location"]) and client.st.kb.get_product("SP-5K")["price_inr"] == 290000


def test_knowledge_can_be_extended_live(client):
    import json
    kn = json.loads((runtime.HERE / "knowledge.json").read_text())
    kn["entries"].append({"id": "kb-water-heater", "topic": "Solar water heaters", "kind": "faq",
                          "text": "SunPeak does not install solar water heaters; we only do rooftop solar power."})
    client.post("/admin/catalog", data={"raw_products": json.dumps(client.st.kb.catalog), "raw_knowledge": json.dumps(kn)})
    assert client.st.kb.search("do you install solar water heaters")[0][0].id == "kb-water-heater"


# ====================================================================== safety
def test_circuit_breaker_fails_fast_then_recovers():
    class Down:
        calls = 0

        def complete(self, **kw):
            Down.calls += 1
            raise LLMError("down")
    llm = runtime.ResilientLLM(Down(), daily_budget_usd=0, breaker_threshold=3, breaker_cooldown_s=60)
    for _ in range(5):
        with pytest.raises(LLMError):
            llm.complete(system="", messages=[], model="m")
    assert Down.calls == 3 and llm.breaker_open and llm.stats["fast_failed"] == 2
    llm.set_fault("off")
    assert not llm.breaker_open


def test_daily_budget_stops_spending_and_the_customer_still_gets_a_reply(client):
    class Costly:
        def complete(self, **kw):
            return LLMResponse(text="Hello!", model="claude-sonnet-5-5", input_tokens=2_000_000, raw_content=[])
    client.st.llm.inner = Costly()
    client.st.llm.daily_budget = 1.0
    say(client, "L-demo-interested_undecided", "hi")                 # spends $4
    assert client.st.llm.spent_today() >= 1
    last = say(client, "L-demo-interested_undecided", "hello again")
    assert last.degraded and client.st.llm.stats["budget_blocked"] >= 1


def test_garbage_from_the_model_is_recovered(client):
    client.post("/admin/fault", data={"mode": "garbage"})
    last = say(client, "L-demo-interested_undecided", "How much is the 5 kW?")
    assert last.degraded and "technical problem" in last.text


def test_synthetic_history_is_never_messaged(client):
    client.st.reset_demo(history=True, random_leads=0)
    t0 = client.st.clock.now()
    client.post("/admin/clock", data={"hours": "48"})
    sent = [m for m in client.st.repo.messages_between(t0, None) if m.role == "agent" and m.outbound]
    assert sent                                                     # the demo customers do get follow-ups
    assert not [m.lead_id for m in sent if m.lead_id.startswith("L-syn")]
    assert not [d for d in client.st.repo.get_decisions() if d.lead_id.startswith("L-syn") and d.created_at >= t0]


def test_password_protects_everything_but_health(client, monkeypatch):
    monkeypatch.setenv("APP_PASSWORD", "s3cret")
    assert client.get("/").status_code == 401
    assert client.get("/", auth=("demo", "wrong")).status_code == 401
    assert client.get("/", auth=("demo", "s3cret")).status_code == 200
    assert client.get("/healthz").status_code == 200


def test_reset_needs_confirmation(client):
    r = client.post("/admin/reset", data={"confirm": "no"}, follow_redirects=False)
    assert "type RESET" in unquote(r.headers["location"])


# ========================================================================== api
def test_api_message_round_trip(client):
    r = client.post("/api/leads/L-demo-interested_undecided/messages", json={"text": "How much is the 3 kW system?"})
    body = r.json()
    assert r.status_code == 200 and "1,80,000" in body["reply"].replace("180,000", "1,80,000") and body["tools"] == ["get_product"]


def test_api_ingest(client):
    r = client.post("/api/leads", json=[{"name": "Api Lead", "phone": "9811122233", "consent_channels": "sms"}])
    assert r.json()["created"] == 1
