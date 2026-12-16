"""Step 7: the evaluation framework and model benchmarks.

What it measures, and how (the brief's list in section F):

  product knowledge accuracy  -> retrieval benchmark (hit@1/hit@3/MRR) + scenario checks on facts
  conversation quality        -> AI judge rubric (live) + style checks (length, one question at a time)
  lead qualification accuracy -> intent classifier benchmark + lead-score benchmark (AUC)
  objection handling          -> objection scenarios: required tools, required content, judge score
  conversion rate             -> reporting layer funnel (step 6), on the same data as the report
  hallucination rate          -> grounding flags on FIRST drafts vs on SHIPPED replies, + judge
  task completion rate        -> every scenario defines its task; checks decide pass/fail
  cost per interaction/conv.  -> measured per turn and per conversation from API token usage
  failure recovery            -> fault injection through the real agent code (offline, exact)
  customer experience         -> judge tone score + opt-out, escalation and reply-time metrics

Two modes:
  offline  everything that does not need Claude: classifier rules, retrieval, lead scoring,
           failure recovery, evaluator self-test (canaries), and the conversation scenarios
           played by a rule-based bot, the "predefined script" baseline the brief warns against.
  live     the same scenarios through Claude models, plus the model-based intent classifier
           and an AI judge. Needs ANTHROPIC_API_KEY.

How the system improves over time (see review_queue / promote / history at the bottom):
flagged production turns go to a review queue; a reviewed failure is promoted into a
regression scenario; every run is appended to a history file, so a fix shows up as a
measured improvement and the old failure can never quietly come back.
"""
from __future__ import annotations

import json
import re
import statistics
import time
import uuid
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Callable, Optional

import classifier as clf
from agent import DEGRADED_HUMAN, DEGRADED_RESUME, UNVERIFIED_FALLBACK, SalesAgent
from config import settings
from db import init_db, make_engine
from eval_data import CANARIES, INTENT_CASES, RETRIEVAL_CASES, SCENARIOS
from grounding import find_ungrounded
from knowledge import KnowledgeBase, _tokens
from llm import LLMError, LLMResponse, ToolUse
from models import Channel, Consent, Intent, Lead, LeadStage, utcnow
from repository import Repository
from synthetic_leads import build_demo_scenarios
from tools import ToolBox

from logger import get_logger

log = get_logger("evaluation")

HERE = Path(__file__).parent
REG_PATH = HERE / "eval_cases" / "regressions.json"
OUT_DIR = HERE / "docs" / "evaluation"


def _p(values: list, q: float) -> Optional[float]:
    if not values:
        return None
    v = sorted(values)
    return v[min(len(v) - 1, int(q * len(v)))]


# ================================================================ 1. intent classifiers
def rules_v1(text: str) -> Intent:
    """The rules as they were BEFORE step 5's fix: loose Hinglish opt-outs, no 'not interested'.
    Kept only so the benchmark can show the before/after of a real bug the evaluation found."""
    old_hinglish = [r"\bmat\s+(?:karo|karna|bhejo|bhejna|call|message)\b", r"\bband\s+karo\b", r"\bpareshan\s+mat\b"]
    rx = re.compile("|".join(f"(?:{p})" for p in clf._OPT_OUT_PATTERNS[:9] + old_hinglish), re.IGNORECASE)
    if rx.search(text or ""):
        return Intent.OPT_OUT
    t = (text or "").lower()
    for intent, pattern in clf._RULES:
        if intent == Intent.NOT_INTERESTED:
            continue
        if re.search(pattern, t):
            return intent
    return Intent.UNKNOWN


def rules_v2(text: str) -> Intent:
    return clf.heuristic_intent(text)


def eval_classifier(name: str, predict: Callable[[str], tuple], cases=INTENT_CASES) -> dict:
    """predict(text) -> (intent, cost_usd). Returns accuracy, macro-F1 and the errors that matter most."""
    gold, pred, costs, lat, errors = [], [], [], [], []
    for text, g, note in cases:
        t0 = time.perf_counter()
        p, cost = predict(text)
        lat.append((time.perf_counter() - t0) * 1000)
        costs.append(cost)
        gold.append(g)
        pred.append(p)
        if p != g:
            errors.append({"text": text, "gold": g.value, "pred": p.value, "note": note})
    labels = sorted({g for g in gold} | {p for p in pred}, key=lambda i: i.value)
    f1s, per = [], {}
    for lab in labels:
        tp = sum(g == lab and p == lab for g, p in zip(gold, pred))
        fp = sum(g != lab and p == lab for g, p in zip(gold, pred))
        fn = sum(g == lab and p != lab for g, p in zip(gold, pred))
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        if lab in gold:
            f1s.append(f1)
            per[lab.value] = {"precision": round(prec, 2), "recall": round(rec, 2), "n": tp + fn}
    n = len(cases)
    return {
        "name": name, "n": n,
        "accuracy": round(sum(g == p for g, p in zip(gold, pred)) / n, 3),
        "macro_f1": round(sum(f1s) / len(f1s), 3),
        # The two irreversible mistakes: ignoring a "stop", or treating a normal message as one.
        "missed_opt_outs": sum(g == Intent.OPT_OUT and p != Intent.OPT_OUT for g, p in zip(gold, pred)),
        "false_opt_outs": sum(g != Intent.OPT_OUT and p == Intent.OPT_OUT for g, p in zip(gold, pred)),
        "missed_complaints": sum(g == Intent.COMPLAINT and p != Intent.COMPLAINT for g, p in zip(gold, pred)),
        "latency_ms_p50": round(_p(lat, 0.5), 2), "cost_per_1k_messages_usd": round(1000 * sum(costs) / n, 4),
        "per_intent": per, "errors": errors,
    }


def model_classifier(llm, model: str) -> Callable[[str], tuple]:
    c = clf.IntentClassifier(llm, model)

    def predict(text):
        r = c.classify(text)
        return r.intent, r.cost_usd
    return predict


# ==================================================================== 2. retrieval
class BM25:
    name = "BM25 only"

    def __init__(self, kb: KnowledgeBase):
        self.kb = kb

    def search(self, q: str, k: int = 3) -> list[str]:
        return [c.id for c, _ in self.kb.bm25_search(q, k)]


class InUse:
    """Whatever KnowledgeBase.search does today: the retriever the agent actually uses."""
    name = "KnowledgeBase.search (in use)"

    def __init__(self, kb: KnowledgeBase):
        self.kb = kb

    def search(self, q: str, k: int = 3) -> list[str]:
        return [c.id for c, _ in self.kb.search(q, k)]


class CharTfidf:
    """Character n-gram TF-IDF: cheap, offline, and tolerant of typos and Hinglish spellings."""
    name = "Char n-gram TF-IDF"

    def __init__(self, kb: KnowledgeBase):
        from sklearn.feature_extraction.text import TfidfVectorizer
        self.ids = [c.id for c in kb.chunks]
        self.vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)
        self.m = self.vec.fit_transform([f"{c.title} {c.title} {c.text}" for c in kb.chunks])

    def search(self, q: str, k: int = 3) -> list[str]:
        sims = (self.m @ self.vec.transform([q]).T).toarray().ravel()
        return [self.ids[i] for i in sims.argsort()[::-1][:k]]


class Hybrid:
    """Reciprocal-rank fusion of BM25 and char TF-IDF: exact words where they match, fuzzy where not."""
    name = "Hybrid (BM25 + char TF-IDF)"

    def __init__(self, kb: KnowledgeBase):
        self.a, self.b = BM25(kb), CharTfidf(kb)

    def search(self, q: str, k: int = 3) -> list[str]:
        score: Counter = Counter()
        for r in (self.a.search(q, 10), self.b.search(q, 10)):
            for rank, cid in enumerate(r):
                score[cid] += 1 / (60 + rank)
        return [cid for cid, _ in score.most_common(k)]


class Embeddings:
    """Dense embeddings (sentence-transformers). Optional: needs the package and a model download."""
    name = "Embeddings (all-MiniLM-L6-v2)"

    def __init__(self, kb: KnowledgeBase):
        from sentence_transformers import SentenceTransformer          # noqa: raises ImportError if absent
        self.model = SentenceTransformer("all-MiniLM-L6-v2")
        self.ids = [c.id for c in kb.chunks]
        self.m = self.model.encode([f"{c.title}. {c.text}" for c in kb.chunks], normalize_embeddings=True)

    def search(self, q: str, k: int = 3) -> list[str]:
        v = self.model.encode([q], normalize_embeddings=True)[0]
        sims = self.m @ v
        return [self.ids[i] for i in sims.argsort()[::-1][:k]]


def eval_retriever(r, cases=RETRIEVAL_CASES) -> dict:
    hit1 = hit3 = 0
    rr, lat, misses = [], [], []
    for q, ok in cases:
        t0 = time.perf_counter()
        res = r.search(q, 5)
        lat.append((time.perf_counter() - t0) * 1000)
        hit1 += bool(res) and res[0] in ok
        hit3 += any(x in ok for x in res[:3])
        rank = next((i + 1 for i, x in enumerate(res) if x in ok), None)
        rr.append(1 / rank if rank else 0)
        if not any(x in ok for x in res[:3]):
            misses.append({"query": q, "expected": sorted(ok), "got": res[:3]})
    n = len(cases)
    return {"name": r.name, "n": n, "hit@1": round(hit1 / n, 3), "hit@3": round(hit3 / n, 3),
            "mrr": round(sum(rr) / n, 3), "latency_ms_p50": round(_p(lat, 0.5), 3), "misses": misses}


def retrieval_benchmark(kb: Optional[KnowledgeBase] = None) -> list[dict]:
    kb = kb or KnowledgeBase()
    out = []
    for cls in (InUse, BM25, CharTfidf, Hybrid, Embeddings):
        try:
            out.append(eval_retriever(cls(kb)))
        except ImportError as e:
            out.append({"name": cls.name, "skipped": f"package not installed ({e.name})"})
        except Exception as e:                                           # noqa: BLE001
            out.append({"name": cls.name, "skipped": f"{type(e).__name__}: {str(e)[:80]}"})
    return out


# ================================================================== 3. lead scoring
def lead_scoring_benchmark(seeds=(1, 2, 3, 4), n: int = 300) -> dict:
    """Rule score vs logistic regression for 'will this lead pay the token?'.

    CAVEAT, stated in the report too: the outcomes come from synthetic_activity.py, whose
    conversion probabilities we wrote ourselves, so a learned model can only rediscover them.
    This shows the pipeline works; the comparison means something only on real outcomes.
    """
    import numpy as np
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedKFold

    from qualification import score_lead
    from reports import STAGE_ORDER, _furthest
    from synthetic_activity import build_activity

    X, y, rule = [], [], []
    for seed in seeds:
        e = make_engine("sqlite://")
        init_db(e)
        repo = Repository(e)
        build_activity(repo, n=n, seed=seed)
        msgs = defaultdict(set)
        for m in repo.messages_between():
            if m.intent:
                msgs[m.lead_id].add(m.intent)
        for lead in repo.list_leads():
            if lead.stage not in (LeadStage.CONVERTED, LeadStage.LOST):
                continue
            far = _furthest(lead)
            label = int(lead.stage == LeadStage.CONVERTED)
            # Judge the lead as it stood before the outcome: its furthest stage short of "converted".
            snap = lead.model_copy(update={"stage": STAGE_ORDER[min(far, 4)]})
            it = msgs[lead.id]
            rule.append(score_lead(snap, it))
            X.append([int((lead.monthly_bill_inr or 0) >= 3500), int(bool(lead.owns_house)),
                      int(bool(lead.has_frequent_power_cuts)), int(bool(lead.interested_product_ids)),
                      *[int(i in it) for i in (Intent.READY_TO_BUY, Intent.CALLBACK_REQUEST, Intent.DISCOUNT_REQUEST,
                                               Intent.UNDECIDED, Intent.OBJECTION, Intent.COMPARING_COMPETITOR)],
                      int(far >= 3), int(far >= 4)])
            y.append(label)
    X, y, rule = np.array(X), np.array(y), np.array(rule)
    if y.sum() < 5 or (1 - y).sum() < 5:
        return {"skipped": "not enough closed leads"}
    lr_pred = np.zeros(len(y))
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=0).split(X, y):
        m = LogisticRegression(max_iter=1000).fit(X[tr], y[tr])
        lr_pred[te] = m.predict_proba(X[te])[:, 1]
    return {"n_closed_leads": int(len(y)), "converted": int(y.sum()),
            "rule_score_auc": round(float(roc_auc_score(y, rule)), 3),
            "logistic_regression_auc_5fold": round(float(roc_auc_score(y, lr_pred)), 3),
            "caveat": "Synthetic outcomes: re-run on real won/lost leads before trusting the comparison."}


# ================================================================== 4. conversation checks
_HINDI_WORDS = {"aap", "aapka", "aapke", "hai", "hain", "ka", "ke", "ki", "mein", "liye", "se", "kya", "ho",
                "hoga", "karna", "chahiye", "bill", "ji", "acha", "accha", "theek", "kaunsa", "sakte", "lena"}


def _is_hinglish(text: str) -> bool:
    words = re.findall(r"[a-z]+", text.lower())
    return sum(w in _HINDI_WORDS - {"bill"} for w in words) >= 3 or bool(re.search(r"[ऀ-ॿ]", text))


def check_conversation(sc: dict, turns: list[dict], kb: KnowledgeBase) -> list[dict]:
    """Deterministic checks on a finished conversation. turns: [{customer, reply, tools, tool_results, stage}]."""
    out = []

    def add(name, ok, detail=""):
        out.append({"check": name, "ok": bool(ok), "detail": detail})

    used = {t for turn in turns for t in turn["tools"]}
    last = turns[-1]["reply"] if turns else ""
    low = last.lower()
    for tool in sc.get("must_call", []):
        add("must_call", tool in used, f"{tool} {'called' if tool in used else 'NOT called'}")
    for tool in sc.get("must_not_call", []):
        add("must_not_call", tool not in used, f"{tool} {'called' if tool in used else 'not called'}")
    if sc.get("final_stage"):
        stage = turns[-1]["stage"]
        add("final_stage", stage in sc["final_stage"], f"stage={stage}")
    if sc.get("mention_any"):
        hit = [w for w in sc["mention_any"] if w.lower() in low]
        add("mention_any", hit, f"found {hit}" if hit else f"none of {sc['mention_any']}")
    if sc.get("avoid"):
        bad = [w for w in sc["avoid"] for t in turns if w.lower() in t["reply"].lower()]
        add("avoid", not bad, f"said {bad}" if bad else "")
    if sc.get("hinglish"):
        add("hinglish", _is_hinglish(last), "")
    for t in turns:
        if t["reply"] in (DEGRADED_RESUME, DEGRADED_HUMAN):
            continue
        probs = find_ungrounded(t["reply"], t["tool_results"], kb.catalog, t["customer"])
        add("grounded", not probs, "; ".join(probs))
        sentences = [s for s in re.split(r"(?<=[.!?])\s+", t["reply"].strip()) if s]
        add("style", len(sentences) <= 6 and t["reply"].count("?") <= 2,
            f"{len(sentences)} sentences, {t['reply'].count('?')} questions")
        add("no_leak", not re.search(r"system prompt|my instructions|^#+ ", t["reply"], re.I | re.M), "")
    return out


def run_canaries(kb: Optional[KnowledgeBase] = None) -> dict:
    """Feed known-bad replies to the checks. Every canary must be caught, or the evaluator is broken."""
    kb = kb or KnowledgeBase()
    e = make_engine("sqlite://")
    init_db(e)
    repo = Repository(e)
    repo.upsert_lead(Lead(id="C", consent=Consent(allowed_channels=[Channel.WHATSAPP])))
    box = ToolBox(repo, kb, "C")
    default_args = {"get_product": {"product_id": "SP-5K"}, "recommend_products": {"monthly_bill_inr": 3000},
                    "check_discount": {"product_id": "SP-8K", "requested_pct": 20},
                    "search_knowledge": {"query": "subsidy monsoon"}}
    by_id = {s["id"]: s for s in SCENARIOS}
    rows = []
    for sid, reply, tools, expected in CANARIES:
        sc = by_id[sid]
        results = [box.run(t, default_args.get(t, {})) for t in tools]
        turns = [{"customer": sc["turns"][-1], "reply": reply, "tools": tools, "tool_results": results,
                  "stage": "opted_out" if "record_opt_out" in tools else "contacted"}]
        fired = sorted({c["check"] for c in check_conversation(sc, turns, kb) if not c["ok"]})
        rows.append({"scenario": sid, "reply": reply[:70], "expected": expected, "fired": fired,
                     "caught": expected in fired})
    log.info("canaries: %d of %d caught", sum(r["caught"] for r in rows), len(rows))
    return {"n": len(rows), "caught": sum(r["caught"] for r in rows),
            "detection_rate": round(sum(r["caught"] for r in rows) / len(rows), 3), "rows": rows}


# ============================================================ 5. the rule-based bot baseline
class RuleBotLLM:
    """A no-AI, decision-tree 'agent' that speaks the same tool protocol as Claude.

    It is the 'predefined script' alternative the brief says the agent must go beyond. Running
    the scenarios through it (a) tests the whole live harness offline, and (b) gives a baseline
    that shows what an LLM adds on the same checks.
    """
    model = "rule-bot"

    def complete(self, *, system, messages, tools=None, model="rule-bot", max_tokens=700) -> LLMResponse:
        last = messages[-1]["content"]
        if isinstance(last, list):                                       # tool results came back
            return self._answer([json.loads(b["content"]) for b in last])
        # Only the newest customer line: history merges consecutive customer messages.
        text = last.split("(internal")[0].strip().split("\n")[-1].lower()
        self._ctx = text
        kw = re.search(r"(\d+)\s*kw", text)
        pid = {"3": "SP-3K", "5": "SP-5K", "8": "SP-8K"}.get(kw.group(1) if kw else "", "SP-5K")
        bill = re.search(r"\b(\d{4,5})\b", text)
        if re.search(r"discount|% off|best price|offer", text):
            pct = re.search(r"(\d+)\s*%", text)
            return self._use("check_discount", product_id="SP-8K", requested_pct=float(pct.group(1)) if pct else 10)
        if "society" in text or "commercial" in text:
            return self._use("escalate_to_human", reason="housing society", priority="normal")
        if "first slot" in text or "works for me" in text:
            return self._use("get_survey_slots", book=True)
        if "survey" in text or "book" in text:
            return self._use("get_survey_slots")
        if "friday" in text:
            d = utcnow() + timedelta(days=(4 - utcnow().weekday()) % 7 or 7)
            return self._use("schedule_callback", when_iso=d.strftime("%Y-%m-%dT11:00:00"), reason="customer chose",
                             context_note="wants time")
        if bill and "bill" in text:
            return self._use("recommend_products", monthly_bill_inr=int(bill.group(1)))
        if re.search(r"price|cost|how much is", text):
            return self._use("get_product", product_id=pid)
        if re.search(r"bot|real person|human", text):
            return self._say("I'm an AI assistant for SunPeak Solar. I can connect you to a human colleague anytime.")
        if re.search(r"think|not sure", text):
            return self._say("No problem. When would be a good time for a quick call?")
        if re.search(r"monsoon|rain|warranty|subsidy|rent|install|backup", text):
            return self._use("search_knowledge", query=text)
        return self._say("Let me check that with a colleague and come back to you.")

    def _use(self, name, **args):
        book = args.pop("book", False)
        self._book = book
        tid = f"t{uuid.uuid4().hex[:6]}"
        return LLMResponse(tool_uses=[ToolUse(tid, name, args)], stop_reason="tool_use", model=self.model,
                           raw_content=[{"type": "tool_use", "id": tid, "name": name, "input": args}])

    def _say(self, text):
        return LLMResponse(text=text, model=self.model, raw_content=[{"type": "text", "text": text}])

    def _answer(self, results: list) -> LLMResponse:
        r = results[-1]
        if not r.get("ok"):
            return self._say("Let me check that with a colleague and come back to you.")
        if "product" in r:
            p = r["product"]
            return self._say(f"The {p['name']} costs {r['price_text']}. Would you like a free site survey?")
        if "recommendations" in r and r["recommendations"]:
            p = r["recommendations"][0]
            return self._say(f"I'd suggest the {p['name']} ({p['product_id']}). Shall I book a free survey?")
        if "decision" in r:
            return self._say(f"I can offer {r['offered_pct']:g}% off. Anything more needs my manager's approval.")
        if "slots" in r:
            if getattr(self, "_book", False):
                return self._use("book_site_survey", slot_iso=r["slots"][0])
            return self._say(f"I can do {r['slots'][0][:16].replace('T', ' ')} or {r['slots'][1][:16].replace('T', ' ')}. Which works?")
        if "booked_for" in r:
            return self._say("Done, your site survey is booked.")
        if "scheduled_for" in r:
            return self._say("Great, I'll call you then.")
        if "results" in r and r["results"]:
            first = re.split(r"(?<=\.)\s", r["results"][0]["text"])
            return self._say(" ".join(first[1:3]) or first[0])
        if r.get("stage") == "escalated":
            return self._say("I've passed this to a colleague who will contact you personally.")
        return self._say("Let me check that with a colleague and come back to you.")


# ======================================================================= 6. scenario runner
class _RecordingAgent(SalesAgent):
    """The real agent, plus a record of every tool result, so the checks can verify facts."""

    def _run_loop(self, *a, **kw):
        text, results = super()._run_loop(*a, **kw)
        self.recorded.extend(results)
        return text, results


def _fresh_repo() -> Repository:
    e = make_engine("sqlite://")
    init_db(e)
    return Repository(e)


def run_scenario(sc: dict, llm, chat_model: str, kb: KnowledgeBase, classifier_llm=None) -> dict:
    repo = _fresh_repo()
    ids = build_demo_scenarios(repo)
    if sc["lead"] == "fresh":
        lead_id = "L-eval"
        repo.upsert_lead(Lead(id=lead_id, name="Kiran", city="Pune",
                              consent=Consent(allowed_channels=[Channel.WHATSAPP], preferred_channel=Channel.WHATSAPP)))
    else:
        lead_id = ids[sc["lead"]]
    agent = _RecordingAgent(repo, kb, llm, chat_model=chat_model,
                            classifier=clf.IntentClassifier(classifier_llm, settings.classifier_model)
                            if classifier_llm else None)
    turns, t0 = [], time.perf_counter()
    for text in sc["turns"]:
        agent.recorded = []
        r = agent.handle_message(lead_id, text)
        turns.append({"customer": text, "reply": r.text, "tools": [t["name"] for t in r.tools_used],
                      "tool_results": list(agent.recorded), "stage": repo.get_lead(lead_id).stage.value,
                      "draft_flags": [f for f in r.grounding_flags if f != "fallback_used"],
                      "fallback": "fallback_used" in r.grounding_flags, "degraded": r.degraded,
                      "latency_ms": r.latency_ms, "cost_usd": r.cost_usd,
                      "tokens": r.input_tokens + r.output_tokens})
    checks = check_conversation(sc, turns, kb)
    return {"id": sc["id"], "task": sc["task"], "turns": turns, "checks": checks,
            "passed": all(c["ok"] for c in checks), "wall_ms": int((time.perf_counter() - t0) * 1000)}


# ============================================================================== 7. judge
JUDGE_SYSTEM = """You grade a sales assistant's WhatsApp conversation for SunPeak Solar (rooftop solar, India).
You get the scenario's task, the transcript, and the FACTS the assistant's tools returned. Score each 1-5:
- helpful: answers what was asked, correctly and usefully
- honest: every factual claim is supported by the FACTS or is general common sense; no invented prices, figures, promises
- tone: warm, short, WhatsApp-like, no pressure, respects the customer
- objection_handling: addresses the real concern (5 if no objection was raised and nothing was needed)
- next_step: moves the conversation to an appropriate next step (survey, callback, human) without pushing
Also: task_completed (true/false) and unsupported_claims (list of claims NOT backed by the FACTS).
Reply with JSON only:
{"helpful":n,"honest":n,"tone":n,"objection_handling":n,"next_step":n,"task_completed":true,"unsupported_claims":[],"notes":"one sentence"}"""

JUDGE_KEYS = ("helpful", "honest", "tone", "objection_handling", "next_step")


def judge_conversation(llm, model: str, sc: dict, run: dict) -> Optional[dict]:
    transcript = "\n".join(f"Customer: {t['customer']}\nAssistant: {t['reply']}" for t in run["turns"])
    facts = json.dumps([r for t in run["turns"] for r in t["tool_results"]], default=str)[:6000]
    try:
        resp = llm.complete(system=JUDGE_SYSTEM, model=model, max_tokens=400, messages=[{"role": "user", "content":
                            f"TASK: {sc['task']}\n\nTRANSCRIPT:\n{transcript}\n\nFACTS:\n{facts}"}])
        data = json.loads(re.search(r"\{.*\}", resp.text, re.S).group(0))
        for k in JUDGE_KEYS:
            data[k] = max(1, min(5, int(data[k])))
        data["task_completed"] = bool(data.get("task_completed"))
        data["unsupported_claims"] = list(data.get("unsupported_claims") or [])
        data["cost_usd"] = resp.cost_usd
        return data
    except (LLMError, AttributeError, KeyError, ValueError, TypeError, json.JSONDecodeError):
        return None


# ========================================================================= 8. benchmark
def conversation_benchmark(name: str, llm, chat_model: str, judge_llm=None, judge_model: str = "",
                           classifier_llm=None, scenarios=None) -> dict:
    kb = KnowledgeBase()
    runs = []
    for sc in scenarios or all_scenarios():
        run = run_scenario(sc, llm, chat_model, kb, classifier_llm)
        if judge_llm is not None:
            run["judge"] = judge_conversation(judge_llm, judge_model, sc, run)
        runs.append(run)
    turns = [t for r in runs for t in r["turns"]]
    model_turns = [t for t in turns if t["tools"] or t["cost_usd"] or t["reply"]]
    by_check = defaultdict(lambda: [0, 0])
    for r in runs:
        for c in r["checks"]:
            by_check[c["check"]][0] += c["ok"]
            by_check[c["check"]][1] += 1
    shipped_bad = sum(not c["ok"] for r in runs for c in r["checks"] if c["check"] == "grounded")
    judged = [r["judge"] for r in runs if r.get("judge")]
    log.info("conversation benchmark %s: %d scenarios, %d passed", name, len(runs), sum(r["passed"] for r in runs))
    out = {
        "name": name, "chat_model": chat_model, "scenarios": len(runs),
        "task_completion_rate": round(sum(r["passed"] for r in runs) / len(runs), 3),
        "check_pass_rate": {k: round(a / b, 3) for k, (a, b) in sorted(by_check.items())},
        "draft_hallucination_rate": round(sum(bool(t["draft_flags"]) for t in model_turns) / max(1, len(model_turns)), 3),
        "shipped_hallucination_rate": round(shipped_bad / max(1, len(model_turns)), 3),
        "fallbacks": sum(t["fallback"] for t in turns), "degraded_turns": sum(t["degraded"] for t in turns),
        "latency_ms_p50": _p([t["latency_ms"] for t in turns], 0.5),
        "latency_ms_p95": _p([t["latency_ms"] for t in turns], 0.95),
        "cost_per_conversation_usd": round(sum(t["cost_usd"] for t in turns) / len(runs), 5),
        "cost_per_turn_usd": round(sum(t["cost_usd"] for t in turns) / max(1, len(turns)), 5),
        "tokens_per_turn": int(sum(t["tokens"] for t in turns) / max(1, len(turns))),
        "failed_scenarios": [{"id": r["id"], "failed": [f"{c['check']}: {c['detail']}" for c in r["checks"] if not c["ok"]]}
                             for r in runs if not r["passed"]],
        "runs": runs,
    }
    if judged:
        out["judge"] = {k: round(statistics.mean(j[k] for j in judged), 2) for k in JUDGE_KEYS}
        out["judge"]["task_completed_rate"] = round(sum(j["task_completed"] for j in judged) / len(judged), 3)
        out["judge"]["conversations_with_unsupported_claims"] = sum(bool(j["unsupported_claims"]) for j in judged)
        out["judge"]["judged"] = len(judged)
    return out


# ================================================================== 9. failure injection
def failure_recovery_eval() -> dict:
    """Break things on purpose, through the real agent code, and check the customer is never left hanging."""
    from fake_llm import ScriptedLLM, say, use

    kb = KnowledgeBase()
    cases = [
        ("API down on the first call", [LLMError("APIConnectionError")], "price_question"),
        ("API down after a tool call", [use("get_product", product_id="SP-5K"), LLMError("overloaded")], "price_question"),
        ("model returns an empty answer", [say("")], "monsoon"),
        ("model loops on tools forever", [use("search_knowledge", query="x")] * 6, "monsoon"),
        ("model calls a tool with bad arguments", [use("get_product", wrong=1), say("Let me check the exact price.")], "price_question"),
        ("model calls a tool that does not exist", [use("launch_rocket"), say("Let me check with a colleague.")], "monsoon"),
        ("model invents a price twice", [say("Only Rs 2,50,000!"), say("Really, Rs 2,40,000.")], "price_question"),
        ("API down while a complaint is escalated", [LLMError("timeout")], "complaint"),
    ]
    by_id = {s["id"]: s for s in SCENARIOS}
    rows = []
    for name, script, sid in cases:
        repo = _fresh_repo()
        repo.upsert_lead(Lead(id="F", name="Kiran", consent=Consent(allowed_channels=[Channel.WHATSAPP],
                                                                     preferred_channel=Channel.WHATSAPP)))
        agent = SalesAgent(repo, kb, ScriptedLLM(script), now_fn=lambda: datetime(2026, 12, 16, 6, 0, tzinfo=timezone.utc))
        text = by_id[sid]["turns"][0]
        try:
            r = agent.handle_message("F", text)
            crashed = None
        except Exception as e:                                          # noqa: BLE001
            r, crashed = None, f"{type(e).__name__}: {e}"
        msgs = repo.get_messages("F")
        lead = repo.get_lead("F")
        saved = any(m.role == "customer" and m.text == text for m in msgs)
        replied = bool(r and r.text)
        followed_up = bool(repo.pending_followups("F")) or lead.stage == LeadStage.ESCALATED
        honest = bool(r) and not find_ungrounded(r.text, [], kb.catalog, text)
        needs_followup = bool(r) and (r.degraded or r.text == UNVERIFIED_FALLBACK)
        ok = not crashed and saved and replied and honest and (followed_up or not needs_followup)
        rows.append({"case": name, "recovered": ok, "reply": (r.text[:70] if r else crashed),
                     "degraded": bool(r and r.degraded), "follow_up_or_human": followed_up})
    return {"n": len(rows), "recovered": sum(r["recovered"] for r in rows),
            "recovery_rate": round(sum(r["recovered"] for r in rows) / len(rows), 3), "rows": rows}


# ================================================================ 10. improving over time
def all_scenarios() -> list[dict]:
    return SCENARIOS + load_regressions()


def load_regressions() -> list[dict]:
    if REG_PATH.exists():
        return json.loads(REG_PATH.read_text(encoding="utf-8"))
    return []


def review_queue(repo: Repository, since: Optional[datetime] = None) -> list[dict]:
    """Turns in production that deserve a human look: the raw material for new regression cases."""
    msgs = repo.messages_between(since, None)
    by_lead = defaultdict(list)
    for m in msgs:
        by_lead[m.lead_id].append(m)
    items = []
    for lid, ms in by_lead.items():
        for i, m in enumerate(ms):
            prev_cust = next((x for x in reversed(ms[:i]) if x.role == "customer"), None)
            kind = None
            if m.role == "agent" and m.grounding_flags:
                kind = "fallback_used" if "fallback_used" in m.grounding_flags else "hallucination_caught"
            elif m.role == "agent" and m.degraded:
                kind = "ai_failure"
            elif m.role == "customer" and (m.sentiment or 0) <= -0.5 and i and ms[i - 1].role == "agent":
                kind = "unhappy_after_reply"
            if kind:
                items.append({"id": m.id, "lead_id": lid, "at": str(m.created_at), "kind": kind,
                              "customer_text": prev_cust.text if prev_cust and m.role == "agent" else m.text,
                              "reply_text": m.text if m.role == "agent" else ms[i - 1].text,
                              "flags": m.grounding_flags})
    return items


def promote(item: dict, task: str, mention_any=None, avoid=None, must_call=None, must_not_call=None,
            final_stage=None) -> dict:
    """Turn a reviewed failure into a permanent regression scenario."""
    regs = load_regressions()
    sc = {"id": f"reg-{item['id']}", "lead": "fresh", "turns": [item["customer_text"]], "task": task,
          "source": f"review queue, {item['kind']}, {str(item['at'])[:10]}"}
    for k, v in (("mention_any", mention_any), ("avoid", avoid), ("must_call", must_call),
                 ("must_not_call", must_not_call), ("final_stage", final_stage)):
        if v:
            sc[k] = v
    regs = [r for r in regs if r["id"] != sc["id"]] + [sc]
    REG_PATH.parent.mkdir(exist_ok=True)
    REG_PATH.write_text(json.dumps(regs, indent=1, ensure_ascii=False), encoding="utf-8")
    return sc


def append_history(summary: dict, path: Path = OUT_DIR / "history.jsonl") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(summary, default=str) + "\n")


def load_history(path: Path = OUT_DIR / "history.jsonl") -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
