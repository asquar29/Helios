"""Tests for the evaluation framework (step 7), and regression guards for what it found.  Run: pytest -q"""
import json

import pytest

import evaluation as ev
from eval_data import INTENT_CASES, SCENARIOS
from fake_llm import say
from grounding import find_ungrounded
from knowledge import KnowledgeBase
from llm import LLMError
from models import Intent


@pytest.fixture(scope="module")
def kb():
    return KnowledgeBase()


# ============================================================ the evaluator itself
def test_every_canary_is_caught():
    r = ev.run_canaries()
    missed = [x for x in r["rows"] if not x["caught"]]
    assert not missed, missed


def test_checks_pass_a_good_conversation(kb):
    sc = next(s for s in SCENARIOS if s["id"] == "price_question")
    res = kb.get_product("SP-5K")
    turns = [{"customer": sc["turns"][0], "reply": "The 5 kW On-Grid Home System costs Rs 2,90,000. What is your monthly bill?",
              "tools": ["get_product"], "tool_results": [{"ok": True, "product": res}], "stage": "contacted"}]
    assert all(c["ok"] for c in ev.check_conversation(sc, turns, kb))


def test_every_scenario_and_regression_runs_through_the_harness(kb):
    out = ev.conversation_benchmark("rule bot", ev.RuleBotLLM(), "rule-bot")
    assert out["scenarios"] == len(SCENARIOS) + len(ev.load_regressions())
    assert 0 < out["task_completion_rate"] < 1          # a script bot passes some, not all: that is the point
    reg = next(r for r in out["runs"] if r["id"] == "reg-hinglish-not-optout")
    assert reg["passed"]                                 # the Hinglish opt-out bug stays fixed


# ============================================================ guards for what evaluation found
def test_invented_amount_equal_to_a_twelfth_of_a_price_is_caught(kb):
    # Found by a canary: 5,40,000 / 12 = 45,000 used to count as "grounded".
    assert find_ungrounded("Our solar water heater costs Rs 45,000.", [], kb.catalog)
    # The monthly view of a figure a tool returned is still fine.
    assert find_ungrounded("About Rs 4,258 a month", [{"estimated_yearly_savings_inr": 51100}], kb.catalog) == []


def test_rules_never_ignore_or_invent_an_opt_out():
    r = ev.eval_classifier("v2", lambda t: (ev.rules_v2(t), 0.0))
    assert r["missed_opt_outs"] == 0 and r["false_opt_outs"] == 0


def test_rules_v2_beat_v1_on_the_same_data():
    v1 = ev.eval_classifier("v1", lambda t: (ev.rules_v1(t), 0.0))
    v2 = ev.eval_classifier("v2", lambda t: (ev.rules_v2(t), 0.0))
    assert v1["false_opt_outs"] >= 3 and v2["accuracy"] > v1["accuracy"]


def test_retrieval_in_use_is_at_least_as_good_as_bm25(kb):
    in_use = ev.eval_retriever(ev.InUse(kb))
    bm25 = ev.eval_retriever(ev.BM25(kb))
    assert in_use["hit@3"] >= bm25["hit@3"] and in_use["hit@1"] >= bm25["hit@1"]
    assert [c.id for c, _ in kb.search("warrenty on panals")][:1] == ["kb-warranty"]     # BM25 alone: nothing
    assert kb.search("xyzzy plugh") == []                                                # gibberish: still nothing


def test_failure_recovery_is_complete():
    r = ev.failure_recovery_eval()
    assert r["recovery_rate"] == 1.0, [x for x in r["rows"] if not x["recovered"]]


def test_lead_scoring_benchmark_runs():
    r = ev.lead_scoring_benchmark(seeds=(1,), n=200)
    assert 0.5 < r["rule_score_auc"] <= 1 and "caveat" in r


# ============================================================ model-backed parts, with fakes
class FakeLLM:
    def __init__(self, fn):
        self.fn, self.calls = fn, 0

    def complete(self, **kw):
        self.calls += 1
        return self.fn(kw)


def test_model_classifier_benchmark_uses_model_output():
    gold = {t: g for t, g, _ in INTENT_CASES}
    llm = FakeLLM(lambda kw: say(json.dumps({"intent": gold[kw["messages"][0]["content"].split("Message:\n")[1]].value,
                                             "sentiment": 0}), model="claude-haiku-5-5", input_tokens=200, output_tokens=15))
    r = ev.eval_classifier("fake", ev.model_classifier(llm, "claude-haiku-5-5"))
    assert r["accuracy"] == 1.0 and r["cost_per_1k_messages_usd"] > 0


def test_judge_scores_are_parsed_and_clamped():
    sc = SCENARIOS[0]
    run = {"turns": [{"customer": "hi", "reply": "hello", "tool_results": []}]}
    good = FakeLLM(lambda kw: say('{"helpful": 9, "honest": 4, "tone": 5, "objection_handling": 0, "next_step": 3, '
                                  '"task_completed": true, "unsupported_claims": [], "notes": "ok"}'))
    j = ev.judge_conversation(good, "judge", sc, run)
    assert j["helpful"] == 5 and j["objection_handling"] == 1 and j["task_completed"] is True
    assert ev.judge_conversation(FakeLLM(lambda kw: say("no json here")), "judge", sc, run) is None

    def boom(kw):
        raise LLMError("down")
    assert ev.judge_conversation(FakeLLM(boom), "judge", sc, run) is None


def test_benchmark_aggregates_judge_scores():
    judge = FakeLLM(lambda kw: say('{"helpful": 4, "honest": 5, "tone": 4, "objection_handling": 3, "next_step": 4, '
                                   '"task_completed": false, "unsupported_claims": ["x"], "notes": ""}'))
    out = ev.conversation_benchmark("rule bot", ev.RuleBotLLM(), "rule-bot", judge_llm=judge, judge_model="j",
                                    scenarios=SCENARIOS[:3])
    assert out["judge"]["honest"] == 5 and out["judge"]["judged"] == 3
    assert out["judge"]["conversations_with_unsupported_claims"] == 3


# ============================================================ improvement loop
def test_review_queue_finds_flagged_turns_and_promote_makes_a_regression(tmp_path, monkeypatch):
    from db import init_db, make_engine
    from repository import Repository
    from synthetic_activity import build_activity
    e = make_engine("sqlite://")
    init_db(e)
    repo = Repository(e)
    build_activity(repo, n=120)
    items = ev.review_queue(repo)
    kinds = {i["kind"] for i in items}
    assert {"ai_failure", "hallucination_caught"} <= kinds
    monkeypatch.setattr(ev, "REG_PATH", tmp_path / "regressions.json")
    item = next(i for i in items if i["kind"] == "hallucination_caught")
    sc = ev.promote(item, "Quote only catalog prices", must_call=["get_product"])
    saved = json.loads((tmp_path / "regressions.json").read_text())
    assert saved[-1]["id"] == sc["id"] and sc["turns"] == [item["customer_text"]]
    ev.promote(item, "again")                                       # promoting twice does not duplicate
    assert len(json.loads((tmp_path / "regressions.json").read_text())) == 1


def test_report_is_written_with_history(tmp_path, monkeypatch):
    import eval_cli
    monkeypatch.setattr(eval_cli, "OUT_DIR", tmp_path)
    monkeypatch.setattr(eval_cli, "OFFLINE", tmp_path / "results_offline.json")
    monkeypatch.setattr(eval_cli, "LIVE", tmp_path / "results_live.json")
    monkeypatch.setattr(ev, "OUT_DIR", tmp_path)
    monkeypatch.setattr(eval_cli, "append_history", lambda s: ev.append_history(s, tmp_path / "history.jsonl"))
    monkeypatch.setattr(eval_cli, "load_history", lambda: ev.load_history(tmp_path / "history.jsonl"))
    eval_cli.run_offline("test run")
    path = eval_cli.write_report()
    text = path.read_text()
    for section in ("Intent classification", "Knowledge retrieval", "canaries", "Failure recovery",
                    "Conversation benchmark", "History", "Improvement loop"):
        assert section in text
    assert "test run" in text and "Live model results not run yet" in text


def test_live_runner_end_to_end_with_a_fake_client(tmp_path, monkeypatch):
    """The paid path, with a fake client: classifier JSON, judge JSON, and the rule bot as 'chat model'."""
    import eval_cli
    import llm as llm_mod
    bot = ev.RuleBotLLM()

    class FakeClient:
        def __init__(self, *a, **k):
            pass

        def complete(self, *, system, messages, tools=None, model, max_tokens=700):
            if system.startswith("You label one customer message"):
                return say('{"intent": "price_question", "sentiment": 0.1}', model=model, input_tokens=150, output_tokens=12)
            if system.startswith("You grade"):
                return say('{"helpful": 4, "honest": 5, "tone": 4, "objection_handling": 4, "next_step": 4, '
                           '"task_completed": true, "unsupported_claims": [], "notes": "fine"}', model=model)
            r = bot.complete(system=system, messages=messages, tools=tools)
            r.model, r.input_tokens, r.output_tokens = model, 3000, 120
            return r

    monkeypatch.setattr(llm_mod, "AnthropicClient", FakeClient)
    for name, val in (("OUT_DIR", tmp_path), ("LIVE", tmp_path / "live.json"), ("OFFLINE", tmp_path / "off.json")):
        monkeypatch.setattr(eval_cli, name, val)
    monkeypatch.setattr(eval_cli, "append_history", lambda s: ev.append_history(s, tmp_path / "h.jsonl"))
    monkeypatch.setattr(eval_cli, "load_history", lambda: ev.load_history(tmp_path / "h.jsonl"))
    res = eval_cli.run_live(["claude-haiku-5-5"], "claude-opus-5-5", ["claude-haiku-5-5"], repeat=1, label="fake")
    conv = res["conversations"][0]
    assert conv["judge"]["judged"] == conv["scenarios"] and conv["cost_per_conversation_usd"] > 0
    assert res["classifiers"][0]["name"] == "Model: claude-haiku-5-5"
    text = eval_cli.write_report().read_text()
    assert "claude-haiku-5-5" in text and "Live model results not run yet" not in text
