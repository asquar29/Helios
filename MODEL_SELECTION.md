# Model selection: what each model does, what else was considered, and why

Prices are the published Claude API list prices, checked on 16 Dec 2026
(platform.claude.com/docs/en/about-claude/pricing): Sonnet 5.5 $2 / $10, Haiku 5.5 $0.10 / $0.50
(prompts under 100K tokens), Opus 5.5 $4 / $20, per million input / output tokens.

Every number below is marked as **measured** (run in this repo, reproducible with
`python eval_cli.py offline`) or **to measure** (needs `ANTHROPIC_API_KEY`: `python eval_cli.py live`).
Nothing is estimated and presented as measured. Full results: `docs/evaluation/EVALUATION.md`.

## Summary

| Job | Choice | Main alternative | Why this one |
|---|---|---|---|
| Conversation, tool use, objection handling | Claude Sonnet 5.5 (default; one env var to change) | Claude Haiku 5.5 | Quality decides here; cost is negligible either way (see below). The live benchmark decides whether Haiku is good enough. |
| Intent and sentiment | Claude Haiku 5.5, with rules as fallback | Rules only | Rules **measured** at 73.5% accuracy; they miss Hinglish and keyword-less messages. Haiku costs about $0.06 per 1,000 messages. |
| Opt-out detection | Rules only, never a model | Model classifier | Legal and trust matter: must work when the AI is down. **Measured**: 0 missed, 0 false opt-outs on 68 messages. |
| Knowledge retrieval | Hybrid: BM25 + character n-gram TF-IDF | BM25 only; dense embeddings | **Measured**: hit@1 85% vs 80% for BM25; never returns nothing on typos. Offline, under 1 ms, no extra service. |
| Lead score | Transparent rules | Logistic regression | **Measured** on synthetic outcomes: AUC 0.87 vs 0.87. Same accuracy, but rules explain themselves and need no training data. |
| Speech (STT / TTS) | Not used | Speech models for voice calls | The channel is WhatsApp text. Voice is a future step, listed under limitations. |
| AI judge (evaluation only) | Claude Opus 5.5 | The chat model judging itself | A stronger, different model reduces self-preference. To validate against 20 human-graded conversations. |

## 1. The conversational model

**What it does.** Reads the conversation, decides which tools to call (prices, recommendations,
discount check, booking, callback, opt-out, escalation), and writes a short WhatsApp reply.

**Candidates and trade-offs**

| | Haiku 5.5 | Sonnet 5.5 | Opus 5.5 | Rule-based bot (no LLM) |
|---|---|---|---|---|
| Cost per 4-turn conversation (estimate from prompt sizes: about 1,750 tokens of instructions and tools, 2 calls per turn) | about $0.002 | about $0.05 | about $0.10 | $0 |
| Task completion on 19 scenarios | to measure | to measure | to measure (optional) | **measured: 63%** |
| Judge scores, hallucination rate, latency | to measure | to measure | to measure | n/a |

**Why cost does not decide this.** A conversion is a Rs 10,000 token payment on a system worth
Rs 1.8 to 5.4 lakh. Even at Sonnet prices, fifty conversations cost about $2.50. One extra
conversion pays for thousands of conversations. So the rule is: **use the cheapest model whose
task completion and judge scores are within about 3 points of the best, with zero shipped
hallucinations.** If Haiku meets that bar in the live benchmark, switch to it (`CHAT_MODEL=claude-haiku-5-5`).
If it fails only on objection-heavy scenarios, route those turns to Sonnet.

**Why not the rule-based bot.** The brief asks for conversations "not limited to predefined
scripts". The benchmark shows why: the bot **measured** 63% task completion. It cannot reply in
Hinglish, recall an earlier conversation, handle a competitor comparison, or notice contradictions,
and it grabbed the wrong keyword in "do you install solar water heaters?". It is kept as a baseline.

**Other vendors** (GPT, Gemini, open-weight models) were not benchmarked. `llm.py` is the only file
that talks to the API, so adding one is one class plus a run of `eval_cli.py live`.

**Reliability.** The SDK retries rate limits and server errors twice with backoff, with a 30-second
timeout. Above that, the agent's own recovery (honest holding message, queued resume, or a human)
**measured** 8 of 8 injected faults recovered. Guardrails (discount cap, contact hours, consent,
grounding check) are code, so they hold whichever model is used.

## 2. Intent and sentiment classification

**Measured** on 68 labelled messages (`eval_data.py`, including Hinglish and deliberate traps):

| Classifier | Accuracy | Macro-F1 | False opt-outs | Cost / 1,000 messages |
|---|---:|---:|---:|---:|
| Rules v1 (before the step-5 fix) | 69% | 0.74 | 3 | $0 |
| Rules v2 (current fallback) | 73.5% | 0.83 | 0 | $0 |
| Claude Haiku 5.5 | to measure | to measure | n/a (opt-out is rules-only) | about $0.06 |
| Claude Sonnet 5.5 | to measure | to measure | n/a | about $1.15 |

Rules miss "Any offers going on?", "Tata Power is offering the same for cheaper", "Kitna kharcha
aayega?". A model should catch those. Haiku is the default because classification is short and
runs on every message. Sonnet is benchmarked to see what the extra cost buys. If the model is down
or returns junk, the rules answer instead (fault-tested).

## 3. Knowledge retrieval

**Measured** on 40 questions (typos and Hinglish included):

| Retriever | hit@1 | hit@3 | Notes |
|---|---:|---:|---|
| BM25 only (before step 7) | 80% | 85% | Returned nothing for "warrenty on panals", "barish mein chalega kya" |
| Character n-gram TF-IDF | 82.5% | 87.5% | Tolerates spelling; weaker on exact terms |
| **Hybrid (in use)** | **85%** | **87.5%** | Fusion of both; a similarity floor keeps gibberish returning nothing |
| Dense embeddings (MiniLM / Voyage) | to measure | to measure | Needs a model download or an API; expected to fix meaning-only misses |

Remaining misses are about meaning, not spelling: "loan facility" (EMI), "kiraye ka ghar hai"
(rented house), "when will I recover my money" (payback). That is the case for embeddings, the
next retriever to benchmark (the class is ready in `evaluation.py`).

**Considered: no retrieval at all.** The whole knowledge base is only about 1,400 tokens and could
sit in the prompt (cheap with prompt caching). Retrieval was kept because it scales as content
grows (city-specific subsidy rules, more products), and because tool results give the grounding
check a precise list of facts to verify replies against.

## 4. Lead scoring

**Measured** on 205 closed synthetic leads (5-fold cross-validation): rule score AUC 0.873,
logistic regression 0.868. **Caveat:** the outcomes come from our own simulator, so this only shows
the pipeline works. The rules stay because they are explainable line by line and need no labelled
history. Re-run `lead_scoring_benchmark()` once real won/lost outcomes exist. A learned model earns
its place only if it beats the rules there.

## 5. Speech

Not used. The agent runs on WhatsApp/SMS text, which is how the target customers already enquire.
A voice channel would add speech-to-text (Hinglish accuracy is the risk to test first) and
text-to-speech, plus a tighter latency budget (under about 1 s per turn). Listed as a future step.

## 6. How to finish the comparison

```
export ANTHROPIC_API_KEY=...
python eval_cli.py live                       # Sonnet + Haiku chat, Haiku + Sonnet classifiers, Opus judge
python eval_cli.py live --repeat 3            # three runs per scenario, to see variance
```
About $1 to $2 per run at list prices. The results fill the "to measure" cells in
`docs/evaluation/EVALUATION.md` and add a row to its history table.
