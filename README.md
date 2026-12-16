# SunPeak Solar: AI Sales Agent (FDE Assignment)

An end-to-end AI sales agent for a synthetic rooftop-solar business. It talks to leads,
qualifies them, handles objections, follows up on its own, and writes daily management reports.

## Build plan (one reviewed step at a time)
| Step | What | Status |
|------|------|--------|
| 1 | Business understanding, config, data models, product catalog | Done |
| 2 | Storage layer and synthetic lead ingestion | Next |
| 3 | Knowledge retrieval and tools (pricing, scheduling, discount guard) | |
| 4 | Core conversational agent (intent, qualification, objections, escalation) | |
| 5 | Autonomous follow-up engine with consent and opt-out handling | |
| 6 | Reporting layer, insights and daily report | |
| 7 | Evaluation framework and model benchmarking | |
| 8 | Failure handling, the 7 demo scenarios, deployment | |

## Setup
```
pip install -r requirements.txt
export ANTHROPIC_API_KEY=...   # never commit this
```

## Docs
- `business_understanding.md`: business, segments, objections, conversion, guardrails
- Architecture, model benchmarks, evaluation results and unit economics arrive in later steps.
