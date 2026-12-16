# SunPeak Solar: AI Sales Agent (FDE Assignment)

An end-to-end AI sales agent for a synthetic rooftop-solar business. It talks to leads,
qualifies them, handles objections, follows up on its own, and writes daily management reports.

## Build plan (one reviewed step at a time)
| Step | What | Status |
|------|------|--------|
| 1 | Business understanding, config, data models, product catalog | Done |
| 2 | Storage layer and synthetic lead ingestion | Done |
| 3 | Knowledge retrieval and tools (pricing, scheduling, discount guard) | Done |
| 4 | Core conversational agent (intent, qualification, objections, escalation) | Done |
| 5 | Autonomous follow-up engine with consent and opt-out handling | Done |
| 6 | Reporting layer, insights and daily report | Done |
| 7 | Evaluation framework and model benchmarking | Next |
| 8 | Failure handling, the 7 demo scenarios, deployment | |

## Setup
```
pip install -r requirements.txt
export ANTHROPIC_API_KEY=...   # never commit this
```

## Try it so far
```
python seed.py --reset --n 40   # random leads + the 7 demo customers
pytest -q                       # 154 tests, all offline (scripted model, no API key)
python chat_cli.py --scenario competitor_comparison   # live chat, needs ANTHROPIC_API_KEY

python followup_cli.py plan                 # dry run: what the engine would do for each lead, and why
python followup_cli.py tick                 # one real pass (plan + send what is due); add --offline for no key
python followup_cli.py run --every 5        # keep running on its own every 5 minutes
python followup_cli.py simulate --days 45   # fast-forward 45 days on a throwaway DB, offline
```
```
python report_cli.py --demo                 # 14 days of synthetic activity -> report in reports/latest.html
python report_cli.py                        # report on your own database; add --ai for a model-written summary
```
`followup_cli.py run` also sends the daily report every morning at 08:30 IST. Set SMTP_HOST,
SMTP_PORT, SMTP_USER, SMTP_PASSWORD and REPORT_TO to email it, or REPORT_WEBHOOK_URL to post it to
Slack/Teams. The files are always written, so a broken mail server never loses a report.

Note: `tick` and `run` also message the 7 demo customers. Run `python seed.py --reset` to
restore them to their starting state before a demo.

## Follow-up engine (step 5) in one paragraph
Every few minutes the engine looks at each open lead and decides: first contact for new
leads (within minutes), a reply if a customer message was never answered, or the next
nudge on a 24h / 48h / 4d / 7d / 14d ladder (check-in, useful fact, survey offer, nudge,
polite final message), timed near the hour the customer usually replies and always inside
9:00-20:00 IST. It picks a consented channel, staying where the customer talks and
switching after two ignored messages. It stops after 5 unanswered nudges plus 14 quiet
days, or at a clear "no", and hands to a human when a hot lead goes quiet, a discount
needs a manager, or it fails 3 times to write a safe message. Every decision and its
reason is stored in `engine_decisions`. Consent, hours and opt-outs are checked again at
send time through the same `policy.can_contact()` the rest of the system uses.

## Reporting (step 6) in one paragraph
`reports.collect()` computes everything from the database: today vs an average day, the funnel
(furthest stage each lead reached, from its stage history), intents and objections, product
demand by product and city, lost-sale reasons, follow-up reply rates by channel, AI latency,
cost, failures and hallucinations caught, people waiting for a human, and a summary per lead.
`reports.insights()` then applies explainable rules: each insight states its evidence and one
action. The executive summary is a template, or a model-written paragraph whose every number
must appear in the report's own facts. A sample report, built from synthetic data with five
planted patterns that the report finds on its own, is in `docs/sample_report/`.

## Code map
- `config.py`, `models.py`, `products.json`: settings, data models, catalog (step 1)
- `db.py`, `repository.py`: tables and the single gateway to the database
- `ingest.py`: phone/email cleaning, de-duplication, consent and opt-out rules
- `synthetic_leads.py`, `seed.py`: fake leads and the 7 demo scenarios
- `knowledge.json`, `knowledge.py`: FAQs and objection playbooks, BM25 retrieval (step 3)
- `policy.py`: one answer to "may we contact this lead now?" (consent, hours, opt-out, limits)
- `tools.py`: the 11 tools the agent acts through, bound to a single lead, with the rules enforced in code
- `llm.py`, `fake_llm.py`: Claude client (timing, cost, one error type) and a scripted stand-in for tests (step 4)
- `classifier.py`: intent and sentiment (model + rules fallback) and the rules-only opt-out detector
- `qualification.py`: what we still need to ask, lead stage and a transparent lead score
- `prompts.py`: the system prompt (judgement and tone; hard rules live in code)
- `grounding.py`: blocks invented prices and unapproved discounts before a reply goes out
- `agent.py`: the conversation loop, escalation, failure recovery, dispositions, outbound messages
- `chat_cli.py`: terminal chat against a demo customer
- `followups.py`: the follow-up engine: who, when, which channel, what context, when to stop or hand over (step 5)
- `scheduler.py`: runs the engine every few minutes with APScheduler, no human needed
- `followup_cli.py`: dry-run plan, single tick, always-on run (with the daily report), fast-forward simulation
- `reports.py`, `templates/report.html`: metrics, rule-based insights, summary, HTML dashboard, Markdown, delivery (step 6)
- `synthetic_activity.py`: 14 days of synthetic sales activity with planted patterns, for the demo report
- `report_cli.py`: build the report now (`--demo` for synthetic data, `--ai` for a model summary)

## Docs
- `business_understanding.md`: business, segments, objections, conversion, guardrails
- Architecture, model benchmarks, evaluation results and unit economics arrive in later steps.
