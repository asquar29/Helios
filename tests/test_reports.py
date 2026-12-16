"""Tests for the reporting layer (step 6).  Run: pytest -q

The big test builds 14 days of synthetic activity with PLANTED patterns and checks that the
report finds each of them by itself. The small tests check the arithmetic on hand-made data.
"""
from datetime import datetime, timedelta, timezone

import pytest

from agent import SalesAgent
from db import init_db, make_engine
from fake_llm import ScriptedLLM, say
from knowledge import KnowledgeBase
from llm import LLMError
from models import (Channel, Consent, EngineDecision, FollowUp, Intent, Lead, LeadStage, Message)
from reports import (ai_summary, collect, deliver, fmt_wait, insights, render_html, render_markdown,
                     run_daily_report, template_summary)
from repository import Repository
from synthetic_activity import build_activity

END = datetime(2026, 12, 16, 3, 0, tzinfo=timezone.utc)            # 08:30 IST, when the report runs


@pytest.fixture
def repo(tmp_path):
    engine = make_engine(f"sqlite:///{tmp_path / 'r.db'}")
    init_db(engine)
    return Repository(engine)


@pytest.fixture(scope="module")
def demo(tmp_path_factory):
    engine = make_engine(f"sqlite:///{tmp_path_factory.mktemp('d') / 'demo.db'}")
    init_db(engine)
    repo = Repository(engine)
    build_activity(repo, end=END)
    return repo, collect(repo, now=END, data_note="synthetic")


def titles(rep):
    return " | ".join(i.title for i in rep.insights)


# ================================================================ planted patterns
def test_report_finds_the_planted_outage(demo):
    _, rep = demo
    outage = [i for i in rep.insights if i.title.startswith("AI failures")]
    assert outage and outage[0].severity == "high"
    assert rep.ai["degraded_24h"] >= 5


def test_report_finds_competitor_objections_on_sp5k(demo):
    _, rep = demo
    assert "Comparing a competitor concentrates on SP-5K" in titles(rep) or \
           any("SP-5K" in i.evidence and "competitor" in i.title.lower() for i in rep.insights)


def test_report_finds_channel_difference(demo):
    _, rep = demo
    ch = [i for i in rep.insights if "follow-ups get" in i.title]
    assert ch and ch[0].title.startswith("WhatsApp")


def test_report_finds_regional_hybrid_demand(demo):
    _, rep = demo
    assert any("Hybrid" in i.title for i in rep.insights)


def test_report_flags_people_waiting_for_a_human(demo):
    _, rep = demo
    assert rep.waiting_for_human and rep.insights[0].severity == "high"
    assert any(r["action"] == "Assign a person and call today" for r in rep.recommendations)


def test_every_insight_has_evidence_and_an_action(demo):
    _, rep = demo
    assert 3 <= len(rep.insights) <= 10
    for i in rep.insights:
        assert i.severity in ("high", "medium", "info") and i.evidence and i.action


def test_funnel_never_grows_and_all_sections_are_filled(demo):
    _, rep = demo
    counts = [f["count"] for f in rep.funnel]
    assert counts == sorted(counts, reverse=True) and counts[-1] > 0
    assert rep.objections and rep.products and rep.lost and rep.lead_rows and len(rep.daily) == 14
    assert rep.ai["latency_p50_ms"] and rep.ai["cost_per_conversation_usd"]


def test_same_data_gives_the_same_report(demo):
    repo, rep = demo
    again = collect(repo, now=END)
    assert [i.title for i in again.insights] == [i.title for i in rep.insights]


# ===================================================================== arithmetic
def test_kpis_compare_today_with_an_average_day(repo):
    for i in range(3):
        repo.upsert_lead(Lead(id=f"T{i}", created_at=END - timedelta(hours=2)))
    for d in range(1, 8):                                      # one lead on each of the 7 previous days
        repo.upsert_lead(Lead(id=f"P{d}", created_at=END - timedelta(days=d, hours=2)))
    k = {x["key"]: x for x in collect(repo, now=END).kpis}
    assert k["new_leads"]["today"] == 3 and k["new_leads"]["avg7"] == 1.0


def test_stage_history_lets_lost_leads_count_in_the_funnel(repo):
    lead = Lead(id="L1")
    repo.upsert_lead(lead)
    for st in (LeadStage.CONTACTED, LeadStage.QUALIFIED, LeadStage.QUOTE_SENT, LeadStage.LOST):
        lead = repo.get_lead("L1")
        lead.stage = st
        repo.upsert_lead(lead)
    lead = repo.get_lead("L1")
    assert [s.stage for s in lead.stage_history] == [LeadStage.NEW, LeadStage.CONTACTED, LeadStage.QUALIFIED,
                                                     LeadStage.QUOTE_SENT, LeadStage.LOST]
    f = {x["step"]: x["count"] for x in collect(repo).funnel}
    assert f["Quote sent"] == 1 and f["Converted"] == 0


def test_conversion_is_recorded_and_stops_follow_ups(repo):
    repo.upsert_lead(Lead(id="L1", stage=LeadStage.QUOTE_SENT))
    repo.add_followup(FollowUp(id="F1", lead_id="L1", due_at=END + timedelta(days=1), channel=Channel.WHATSAPP,
                               reason="nudge: checkin", context_note=""))
    repo.record_conversion("L1", 10_000)
    assert repo.get_lead("L1").stage == LeadStage.CONVERTED and repo.pending_followups("L1") == []
    assert any(m.text == "TOKEN_PAID amount=10000" for m in repo.get_messages("L1"))


def test_escalation_stops_waiting_once_a_human_replies(repo):
    repo.upsert_lead(Lead(id="L1", name="Asha", stage=LeadStage.ESCALATED))
    repo.add_message(Message(id="m1", lead_id="L1", role="system", channel=Channel.WEB_CHAT,
                             text="ESCALATED priority=high: complaint", created_at=END - timedelta(hours=30)))
    rep = collect(repo, now=END)
    assert rep.waiting_for_human[0]["hours_waiting"] == 30 and rep.recommendations[0]["priority"] == "high"
    repo.add_message(Message(id="m2", lead_id="L1", role="human", channel=Channel.WHATSAPP, text="Hi, Ravi here",
                             created_at=END - timedelta(hours=1)))
    assert collect(repo, now=END).waiting_for_human == []


def test_followup_reply_rate_by_channel(repo):
    repo.upsert_lead(Lead(id="A"))
    repo.upsert_lead(Lead(id="B"))
    t = END - timedelta(days=2)
    for lid, ch in (("A", Channel.WHATSAPP), ("B", Channel.EMAIL)):
        repo.add_decision(EngineDecision(lead_id=lid, action="send", reason="x", channel=ch, created_at=t))
    repo.add_message(Message(id="r", lead_id="A", role="customer", channel=Channel.WHATSAPP, text="yes",
                             created_at=t + timedelta(hours=5)))
    f = collect(repo, now=END).followups
    assert f["by_channel"]["whatsapp"] == {"sent": 1, "replied": 1, "rate": 100.0}
    assert f["by_channel"]["email"]["replied"] == 0 and f["reply_rate"] == 50.0


def test_agent_replies_carry_quality_signals_for_the_report(repo):
    kb = KnowledgeBase()
    repo.upsert_lead(Lead(id="L1", consent=Consent(allowed_channels=[Channel.WHATSAPP])))
    agent = SalesAgent(repo, kb, ScriptedLLM([say("Only Rs 2,50,000!"), say("Let me check that with a colleague.")]),
                       now_fn=lambda: END)
    agent.handle_message("L1", "How much is the 5 kW?")
    m = [x for x in repo.get_messages("L1") if x.role == "agent"][-1]
    assert m.retries == 1 and m.grounding_flags and m.llm_calls == 2 and not m.degraded and not m.outbound
    rep = collect(repo, now=END + timedelta(minutes=1))
    assert rep.ai["grounding_caught_7d"] == 1


def test_empty_database_still_gives_a_report(repo):
    rep = collect(repo, now=END)
    assert rep.insights == [] and "Last 24 hours" in rep.summary
    assert "<html" in render_html(rep) and "## Sales funnel" in render_markdown(rep)


# ================================================================ summary and output
class _Fixed:
    def __init__(self, text=None, error=None):
        self.text, self.error = text, error

    def complete(self, **kw):
        if self.error:
            raise self.error
        return say(self.text)


def test_ai_summary_is_used_only_when_its_numbers_are_real(demo):
    _, rep = demo
    n = rep.kpis[1]["today"]
    good, src = ai_summary(rep, _Fixed(f"Today {n} customers wrote to us. The team should clear the handover queue."))
    assert src.startswith("ai") and str(n) in good
    bad, src = ai_summary(rep, _Fixed("Conversions jumped 731% to 4,912 this week."))
    assert src.startswith("template") and bad == template_summary(rep)
    down, src = ai_summary(rep, _Fixed(error=LLMError("down")))
    assert "unavailable" in src and down == template_summary(rep)


def test_html_escapes_customer_supplied_text(repo):
    repo.upsert_lead(Lead(id="X", name="<script>alert(1)</script>", stage=LeadStage.ESCALATED))
    repo.add_message(Message(id="e", lead_id="X", role="system", channel=Channel.WEB_CHAT,
                             text="ESCALATED priority=normal: <b>x</b>", created_at=END - timedelta(hours=2)))
    html = render_html(collect(repo, now=END))
    assert "<script>alert(1)</script>" not in html and "&lt;script&gt;" in html


def test_delivery_writes_files_and_survives_broken_email_and_webhook(demo, tmp_path, monkeypatch):
    _, rep = demo
    monkeypatch.setenv("SMTP_HOST", "127.0.0.1")
    monkeypatch.setenv("SMTP_PORT", "1")                          # nothing listens here
    monkeypatch.setenv("REPORT_TO", "manager@example.com")
    monkeypatch.setenv("REPORT_WEBHOOK_URL", "http://127.0.0.1:1/hook")
    d = deliver(rep, tmp_path)
    assert len(d.files) == 4 and all((tmp_path / f.split("/")[-1]).exists() for f in d.files)
    assert d.email.startswith("FAILED") and d.webhook.startswith("FAILED")
    assert "What needs attention" in (tmp_path / "latest.html").read_text()


def test_run_daily_report_end_to_end(demo, tmp_path):
    repo, _ = demo
    rep, d = run_daily_report(repo, out_dir=tmp_path, now=END)
    md = (tmp_path / "daily-2026-12-16.md").read_text()
    assert rep.insights[0].title in md and "AI performance and cost" in md


def test_scheduler_runs_the_report_every_morning(repo):
    from followups import FollowUpEngine
    from scheduler import make_scheduler
    agent = SalesAgent(repo, KnowledgeBase(), ScriptedLLM([]))
    s = make_scheduler(FollowUpEngine(repo, agent), daily_report=lambda: None)
    job = s.get_job("daily_report")
    assert job is not None and "hour='8'" in str(job.trigger) and "minute='30'" in str(job.trigger)


def test_wait_formatting():
    assert fmt_wait(5) == "5h" and fmt_wait(72) == "3.0 days"
