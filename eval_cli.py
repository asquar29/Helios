"""Run the evaluation suites and write docs/evaluation/EVALUATION.md.

    python eval_cli.py offline --label "baseline"        # no API key needed; runs in seconds
    python eval_cli.py live                              # Claude models: ~USD 1-2 per run at list prices
    python eval_cli.py live --models claude-haiku-5-5 --judge claude-sonnet-5-5 --repeat 3
    python eval_cli.py review --db sqlite:///sunpeak.db  # build the review queue from production turns
    python eval_cli.py promote <message-id> --task "..." --avoid "20% off"   # failure -> regression case
    python eval_cli.py report                            # rebuild EVALUATION.md from saved results

Every offline/live run is appended to docs/evaluation/history.jsonl, which the report shows
as a table, so improvements (and regressions) are visible run by run.
"""
from __future__ import annotations

import argparse
import json
import subprocess
from datetime import datetime
from pathlib import Path

from evaluation import (OUT_DIR, append_history, conversation_benchmark, eval_classifier, failure_recovery_eval,
                        lead_scoring_benchmark, load_history, load_regressions, model_classifier, promote,
                        retrieval_benchmark, review_queue, rules_v1, rules_v2, run_canaries, RuleBotLLM)

from logger import get_logger

log = get_logger("eval_cli")

OFFLINE = OUT_DIR / "results_offline.json"
LIVE = OUT_DIR / "results_live.json"
QUEUE = Path("eval_cases") / "review_queue.jsonl"


def _commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True,
                                       stderr=subprocess.DEVNULL).strip()
    except Exception:                                                   # noqa: BLE001
        return "-"


def _strip(conv: dict) -> dict:
    """Keep transcripts in the JSON (they are the evidence) but drop the bulky tool payloads."""
    c = dict(conv)
    c["runs"] = [{**r, "turns": [{k: v for k, v in t.items() if k != "tool_results"} for t in r["turns"]]}
                 for r in conv["runs"]]
    return c


# ---------------------------------------------------------------------- suites
def run_offline(label: str) -> dict:
    log.info("offline evaluation started (%s)", label)
    res = {
        "when": datetime.now().isoformat(timespec="seconds"), "commit": _commit(), "label": label,
        "classifiers": [eval_classifier("Rules v1 (before step-5 fix)", lambda t: (rules_v1(t), 0.0)),
                        eval_classifier("Rules v2 (current)", lambda t: (rules_v2(t), 0.0))],
        "retrieval": retrieval_benchmark(),
        "lead_scoring": lead_scoring_benchmark(),
        "canaries": run_canaries(),
        "failure_recovery": failure_recovery_eval(),
        "rulebot": _strip(conversation_benchmark("Rule-based bot (no LLM)", RuleBotLLM(), "rule-bot")),
        "regressions": len(load_regressions()),
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    OFFLINE.write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    cur = res["classifiers"][1]
    best_ret = max((r for r in res["retrieval"] if "hit@3" in r), key=lambda r: r["hit@3"])
    append_history({"when": res["when"], "commit": res["commit"], "kind": "offline", "label": label,
                    "classifier_rules_accuracy": cur["accuracy"], "false_opt_outs": cur["false_opt_outs"],
                    "retrieval_in_use_hit@3": next(r["hit@3"] for r in res["retrieval"] if "in use" in r["name"]),
                    "retrieval_best": f"{best_ret['name']} {best_ret['hit@3']}",
                    "canaries_caught": f"{res['canaries']['caught']}/{res['canaries']['n']}",
                    "failure_recovery": f"{res['failure_recovery']['recovered']}/{res['failure_recovery']['n']}",
                    "rulebot_task_completion": res["rulebot"]["task_completion_rate"],
                    "regression_cases": res["regressions"]})
    return res


def run_live(models: list[str], judge: str, classifier_models: list[str], repeat: int, label: str) -> dict:
    log.info("live evaluation started: models=%s judge=%s classifiers=%s repeat=%d", models, judge,
             classifier_models, repeat)
    from llm import AnthropicClient, LLMError
    try:
        llm = AnthropicClient()
    except LLMError as e:
        raise SystemExit(f"Cannot run live: {e}. Set ANTHROPIC_API_KEY.")
    from evaluation import all_scenarios
    scenarios = [dict(s, id=f"{s['id']}#{i}") if repeat > 1 else s for s in all_scenarios() for i in range(repeat)]
    res = {"when": datetime.now().isoformat(timespec="seconds"), "commit": _commit(), "label": label,
           "judge_model": judge, "repeat": repeat, "classifiers": [], "conversations": []}
    for m in classifier_models:
        print(f"classifier benchmark: {m}")
        res["classifiers"].append(eval_classifier(f"Model: {m}", model_classifier(llm, m)))
    for m in models:
        print(f"conversation benchmark: {m} ({len(scenarios)} scenarios, judge {judge})")
        # Classifier stays on Haiku for every chat model, as in production; only the chat model varies.
        res["conversations"].append(_strip(conversation_benchmark(m, llm, m, judge_llm=llm, judge_model=judge,
                                                                  classifier_llm=llm, scenarios=scenarios)))
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    LIVE.write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    for c in res["conversations"]:
        append_history({"when": res["when"], "commit": res["commit"], "kind": "live", "label": label,
                        "chat_model": c["chat_model"], "task_completion": c["task_completion_rate"],
                        "judge_task_completed": c.get("judge", {}).get("task_completed_rate"),
                        "draft_hallucination_rate": c["draft_hallucination_rate"],
                        "shipped_hallucination_rate": c["shipped_hallucination_rate"],
                        "cost_per_conversation_usd": c["cost_per_conversation_usd"],
                        "latency_ms_p50": c["latency_ms_p50"]})
    return res


# ----------------------------------------------------------------------- report
def _pct(x) -> str:
    return "–" if x is None else f"{100 * x:.0f}%"


def write_report() -> Path:
    off = json.loads(OFFLINE.read_text()) if OFFLINE.exists() else None
    live = json.loads(LIVE.read_text()) if LIVE.exists() else None
    hist = load_history()
    L = ["# Evaluation and model benchmarks", "",
         "_Generated by `python eval_cli.py report` from `docs/evaluation/results_*.json`. All data is synthetic._", ""]
    L += ["## What is measured, and how", "",
          "| Brief asks for | How it is measured | Where |", "|---|---|---|",
          "| Product knowledge accuracy | Retrieval hit@1 / hit@3 / MRR on 40 questions; fact checks on every reply | retrieval, scenarios |",
          "| Conversation quality | AI judge (1-5: helpful, honest, tone, objection handling, next step); style checks | live scenarios |",
          "| Lead qualification accuracy | Intent accuracy and macro-F1 on 68 labelled messages; lead-score AUC | classifiers, lead scoring |",
          "| Objection handling | Objection scenarios must call the right tools and say the right things; judge score | scenarios |",
          "| Conversion rate | Funnel in the daily report (step 6) | reports.py |",
          "| Hallucination rate | Grounding flags on first drafts vs shipped replies; judge's unsupported claims | scenarios |",
          "| Task completion | Each scenario defines its task; all checks must pass | scenarios |",
          "| Cost per interaction / conversion | Token usage x published prices, per turn and per conversation | scenarios, daily report |",
          "| Failure recovery | Faults injected through the real agent code | failure recovery |",
          "| Customer experience | Judge tone score; opt-out, escalation and reply-time metrics in the daily report | live, reports.py |",
          "| Is the evaluator itself right? | Known-bad replies (canaries) must all be caught | canaries |", ""]
    if not off:
        L.append("_No offline results yet: run `python eval_cli.py offline`._")
    else:
        L += [f"## Offline results ({off['when']}, commit {off['commit']}, \"{off['label']}\")", "",
              "### Intent classification", "",
              "| Classifier | Accuracy | Macro-F1 | Missed opt-outs | False opt-outs | Missed complaints | Cost / 1k msgs |",
              "|---|---:|---:|---:|---:|---:|---:|"]
        for c in off["classifiers"] + (live["classifiers"] if live else []):
            L.append(f"| {c['name']} | {_pct(c['accuracy'])} | {c['macro_f1']:.2f} | {c['missed_opt_outs']} | "
                     f"{c['false_opt_outs']} | {c['missed_complaints']} | ${c['cost_per_1k_messages_usd']} |")
        cur = off["classifiers"][1]
        L += ["", f"Rules still miss {len(cur['errors'])} of {cur['n']}: mostly Hinglish and messages without a "
              "keyword (\"Any offers going on?\", \"Tata Power is offering the same for cheaper\"). "
              "That is the case for using a model classifier, with the rules as fallback.", "",
              "### Knowledge retrieval", "", "| Retriever | hit@1 | hit@3 | MRR | Latency p50 |", "|---|---:|---:|---:|---:|"]
        for r in off["retrieval"]:
            if "skipped" in r:
                L.append(f"| {r['name']} | – | – | – | not run here: {r['skipped']} |")
            else:
                L.append(f"| {r['name']} | {_pct(r['hit@1'])} | {_pct(r['hit@3'])} | {r['mrr']:.2f} | {r['latency_ms_p50']:.2f} ms |")
        cur_r = next((r for r in off["retrieval"] if "in use" in r["name"]), None)
        if cur_r and cur_r.get("misses"):
            L += ["", "Misses of the retriever in use: " + "; ".join(f"\"{m['query']}\"" for m in cur_r["misses"]) + "."]
        ls = off["lead_scoring"]
        if "skipped" not in ls:
            L += ["", "### Lead scoring", "",
                  f"Rule score AUC {ls['rule_score_auc']} vs logistic regression {ls['logistic_regression_auc_5fold']} "
                  f"(5-fold CV) on {ls['n_closed_leads']} closed leads ({ls['converted']} converted). {ls['caveat']}"]
        ca = off["canaries"]
        L += ["", "### Evaluator self-test (canaries)", "",
              f"{ca['caught']} of {ca['n']} known-bad replies caught.", "",
              "| Scenario | Bad reply | Must fire | Fired | Caught |", "|---|---|---|---|:-:|"]
        L += [f"| {r['scenario']} | {r['reply']} | {r['expected']} | {', '.join(r['fired']) or '–'} | "
              f"{'yes' if r['caught'] else '**NO**'} |" for r in ca["rows"]]
        fr = off["failure_recovery"]
        L += ["", "### Failure recovery (fault injection)", "", f"{fr['recovered']} of {fr['n']} faults recovered.", "",
              "| Fault | Recovered | Customer got |", "|---|:-:|---|"]
        L += [f"| {r['case']} | {'yes' if r['recovered'] else '**NO**'} | {r['reply']}… |" for r in fr["rows"]]
    convs = (([off["rulebot"]] if off else []) + (live["conversations"] if live else []))
    L += ["", "## Conversation benchmark", ""]
    if not live:
        L += ["_Live model results not run yet. Run `python eval_cli.py live` with ANTHROPIC_API_KEY set; "
              "this table then gains a row per Claude model, plus AI-judge scores._", ""]
    if convs:
        L += ["| Agent | Task completion | Draft hallucinations | Shipped hallucinations | Judge (help/honest/tone/obj/next) "
              "| Latency p50 / p95 | Cost / conversation |", "|---|---:|---:|---:|---|---:|---:|"]
        for c in convs:
            j = c.get("judge")
            js = " / ".join(f"{j[k]:.1f}" for k in ("helpful", "honest", "tone", "objection_handling", "next_step")) if j else "–"
            lat = f"{(c['latency_ms_p50'] or 0) / 1000:.1f}s / {(c['latency_ms_p95'] or 0) / 1000:.1f}s"
            L.append(f"| {c['name']} | {_pct(c['task_completion_rate'])} ({c['scenarios']}) | "
                     f"{_pct(c['draft_hallucination_rate'])} | {_pct(c['shipped_hallucination_rate'])} | {js} | {lat} | "
                     f"${c['cost_per_conversation_usd']:.4f} |")
        for c in convs:
            if c["failed_scenarios"]:
                L += ["", f"**{c['name']}: failed scenarios**", ""]
                L += [f"- `{f['id']}`: {'; '.join(f['failed'])}" for f in c["failed_scenarios"]]
    if hist:
        L += ["", "## History (is it getting better?)", "", "| When | Commit | Kind | Label | Key numbers |", "|---|---|---|---|---|"]
        for h in hist[-20:]:
            nums = ", ".join(f"{k}={v}" for k, v in h.items() if k not in ("when", "commit", "kind", "label"))
            L.append(f"| {h['when']} | {h['commit']} | {h['kind']} | {h['label']} | {nums} |")
    L += ["", "## Improvement loop", "",
          "1. `eval_cli.py review` lists production turns worth a look: hallucinations caught, fallbacks, AI failures, "
          "and customers who turned unhappy right after a reply.",
          "2. A person reviews one and runs `eval_cli.py promote <id>` to turn it into a regression scenario "
          f"(`eval_cases/regressions.json`, {len(load_regressions())} so far).",
          "3. The fix (prompt, knowledge base, rule or code) must make the new scenario pass without breaking others.",
          "4. Every run lands in the history table above, so the improvement is measured, not claimed."]
    out = OUT_DIR / "EVALUATION.md"
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
    return out


# -------------------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["offline", "live", "review", "promote", "report"])
    ap.add_argument("id", nargs="?")
    ap.add_argument("--label", default="")
    ap.add_argument("--models", default="claude-sonnet-5-5,claude-haiku-5-5")
    ap.add_argument("--classifiers", default="claude-haiku-5-5,claude-sonnet-5-5")
    ap.add_argument("--judge", default="claude-opus-5-5")
    ap.add_argument("--repeat", type=int, default=1)
    ap.add_argument("--db", default="sqlite:///sunpeak.db")
    ap.add_argument("--task", default="")
    ap.add_argument("--avoid", nargs="*")
    ap.add_argument("--mention", nargs="*")
    ap.add_argument("--must-call", nargs="*")
    ap.add_argument("--must-not-call", nargs="*")
    args = ap.parse_args()

    if args.command == "offline":
        r = run_offline(args.label or "offline run")
        print(f"classifier (rules) accuracy {r['classifiers'][1]['accuracy']}, canaries "
              f"{r['canaries']['caught']}/{r['canaries']['n']}, failure recovery "
              f"{r['failure_recovery']['recovered']}/{r['failure_recovery']['n']}, rule-bot task completion "
              f"{r['rulebot']['task_completion_rate']}")
    elif args.command == "live":
        run_live(args.models.split(","), args.judge, args.classifiers.split(","), args.repeat, args.label or "live run")
    elif args.command == "review":
        from db import make_engine
        from repository import Repository
        items = review_queue(Repository(make_engine(args.db)))
        QUEUE.parent.mkdir(exist_ok=True)
        QUEUE.write_text("\n".join(json.dumps(i, default=str) for i in items), encoding="utf-8")
        for i in items[:30]:
            print(f"{i['id']:14s} {i['kind']:22s} {i['customer_text'][:50]!r} -> {i['reply_text'][:50]!r}")
        print(f"\n{len(items)} items written to {QUEUE}")
    elif args.command == "promote":
        items = {json.loads(l)["id"]: json.loads(l) for l in QUEUE.read_text().splitlines() if l.strip()}
        if args.id not in items:
            raise SystemExit(f"{args.id} not in {QUEUE}; run `review` first")
        sc = promote(items[args.id], args.task or "Handle this message correctly.", args.mention, args.avoid,
                     args.must_call, args.must_not_call)
        print("added regression scenario:", json.dumps(sc, ensure_ascii=False))
    if args.command != "review":
        print("report:", write_report())


if __name__ == "__main__":
    main()
