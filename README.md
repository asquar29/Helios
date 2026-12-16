# SunPeak Solar: AI Sales Agent (FDE Assignment)

An end-to-end AI sales agent for a synthetic rooftop-solar business in India. It talks to leads,
qualifies them, handles objections, books site surveys and callbacks, follows up on its own,
hands over to humans when it should, and writes a daily management report. All customer data is
synthetic and no real customer is ever contacted.

**Start here:** `docs/SOLUTION.md` (problem, solution, where each part of the brief is met),
then `docs/DEMO_SCRIPT.md` (the live demo, step by step).

## Build plan (one reviewed step at a time)
| Step | What | Status |
|------|------|--------|
| 1 | Business understanding, config, data models, product catalog | Done |
| 2 | Storage layer and synthetic lead ingestion | Done |
| 3 | Knowledge retrieval and tools (pricing, scheduling, discount guard) | Done |
| 4 | Core conversational agent (intent, qualification, objections, escalation) | Done |
| 5 | Autonomous follow-up engine with consent and opt-out handling | Done |
| 6 | Reporting layer, insights and daily report | Done |
| 7 | Evaluation framework and model benchmarking | Done (live Claude run needs an API key) |
| 8 | Live app, failure handling, the 7 demo scenarios, deployment, docs | Done |

## Run it locally
```
pip install -r requirements.txt
export ANTHROPIC_API_KEY=...          # without it, a labelled rule-based stand-in answers
export APP_PASSWORD=choose-one        # optional locally; set it before going public
uvicorn webapp:app --port 8000        # open http://localhost:8000
```
On first start the app creates the 7 demo customers, a dozen new leads and 14 days of synthetic
history (for the dashboard). The follow-up engine runs every 5 minutes and the daily report at
08:30 IST, inside the same process. **Admin** has the demo controls: AI failure switch, demo
clock, run the engine or the report now, live business rules and catalog, reset.

## Deploy
- **Docker:** `docker build -t sunpeak . && docker run -p 8000:8000 -v sunpeak-data:/data -e ANTHROPIC_API_KEY=... -e APP_PASSWORD=... sunpeak`
- **Render:** New → Blueprint → this repo (`render.yaml`). Set `ANTHROPIC_API_KEY` and `APP_PASSWORD`
  in the dashboard. The health check is `/healthz`; data lives on the `/data` disk.
- Keep **one worker**: the scheduler runs in the process (see the Dockerfile comment).
- Settings: `.env.example`. `DAILY_BUDGET_USD` caps AI spend per day (default $5).

## Tests and evaluation
```
pytest -q                             # 204 tests, all offline (no API key, no network)
python eval_cli.py offline            # benchmarks that need no model: seconds
python eval_cli.py live               # Claude models + AI judge on 19 scenarios (~$1-2, needs the key)
```
Results: `docs/evaluation/EVALUATION.md`. Model choices and trade-offs: `docs/MODEL_SELECTION.md`.

## Command-line tools (useful without the web app)
```
python seed.py --reset --n 40                         # fresh database with demo data
python chat_cli.py --scenario competitor_comparison   # chat in the terminal
python followup_cli.py plan                           # what the engine would do for each lead, and why
python followup_cli.py simulate --days 45             # fast-forward the follow-up engine, offline
python report_cli.py --demo                           # daily report on 14 days of synthetic activity
python eval_cli.py review / promote <id>              # turn production failures into regression tests
```

## Documentation
| Document | What it covers |
|---|---|
| `docs/SOLUTION.md` | Business problem and solution; where each part of the brief is met |
| `business_understanding.md` | Products, segments, sales journey, objections, conversion, guardrails |
| `docs/ARCHITECTURE.md` | System diagram, request path, design decisions, modules, scaling path |
| `docs/MODEL_SELECTION.md` | Each model, alternatives, accuracy / latency / reliability / cost trade-offs |
| `docs/evaluation/EVALUATION.md` | What is measured, results, history of improvements |
| `docs/sample_report/` | A sample automated daily management report |
| `docs/UNIT_ECONOMICS.md` | AI cost per lead and per conversion, against the manual process |
| `docs/LIMITATIONS.md` | Known limitations and improvement opportunities |
| `docs/DEMO_SCRIPT.md` | The live demonstration, including the 7 required scenarios |

## Code map
| Area | Files |
|---|---|
| Settings, data models, catalog | `config.py`, `models.py`, `products.json`, `knowledge.json` |
| Storage and ingestion | `db.py`, `repository.py` (the only code that touches the database), `ingest.py` |
| Knowledge and tools | `knowledge.py` (hybrid search), `tools.py` (11 tools, bound to one lead), `policy.py` (may we contact this lead now?) |
| Agent | `agent.py`, `prompts.py`, `classifier.py`, `qualification.py`, `grounding.py`, `llm.py` |
| Follow-ups | `followups.py`, `scheduler.py` |
| Reporting | `reports.py`, `templates/report.html` |
| Evaluation | `eval_data.py`, `evaluation.py`, `eval_cli.py`, `eval_cases/regressions.json` |
| Live app | `webapp.py`, `runtime.py` (clock, failure switch, circuit breaker, budget, live edits), `templates/app/` |
| Synthetic data | `synthetic_leads.py` (demo customers), `synthetic_activity.py` (14 days of history) |
| Offline stand-ins | `fake_llm.py` (scripted model for tests), `evaluation.RuleBotLLM` (no-key demo mode) |
