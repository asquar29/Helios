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
| 5 | Autonomous follow-up engine with consent and opt-out handling | Next |
| 6 | Reporting layer, insights and daily report | |
| 7 | Evaluation framework and model benchmarking | |
| 8 | Failure handling, the 7 demo scenarios, deployment | |

## Setup
```
pip install -r requirements.txt
export ANTHROPIC_API_KEY=...   # never commit this
```

## Try it so far
```
python seed.py --reset --n 40   # random leads + the 7 demo customers
pytest -q                       # 87 tests, all offline (scripted model, no API key)
python chat_cli.py --scenario competitor_comparison   # live chat, needs ANTHROPIC_API_KEY
```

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

## Docs
- `business_understanding.md`: business, segments, objections, conversion, guardrails
- Architecture, model benchmarks, evaluation results and unit economics arrive in later steps.
