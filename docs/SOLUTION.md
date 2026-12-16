# SunPeak Solar AI sales agent: problem and solution

## The business problem
SunPeak Solar (a synthetic rooftop-solar installer in India) sells 3 to 8 kW home systems,
a hybrid system with battery, and maintenance contracts. Today every lead is worked by hand: a
first call within 24 hours, a site survey, a quote, then 2 to 4 weeks of follow-ups, which is
where most leads are lost. Managers see the pipeline only through spreadsheets. Details:
`business_understanding.md`.

## What was built
An AI sales agent that does most of that workflow on its own, safely:

- **Talks to customers** in English and Hinglish: qualifies them, recommends a system from
  their bill, answers from a knowledge base, handles objections (price, competitor, "let me
  think", discounts, trust), books site surveys and callbacks, and remembers earlier conversations.
- **Follows up by itself:** decides who needs a follow-up, when, on which consented channel,
  with what context, when to stop, and when a human should call instead.
- **Stays inside the rules in code:** discount limit, contact hours, consent, instant opt-out,
  no invented prices, escalation of complaints, legal talk and housing societies.
- **Reports automatically:** a daily management report with the funnel, objections, demand,
  lost reasons, follow-up effectiveness, AI cost and quality, and concrete actions.
- **Measures itself:** an evaluation framework that already found and fixed two real problems.
- **Survives failures:** API down, timeouts, junk answers, endless tool loops, budget exhaustion.
  The customer always gets an honest reply and the conversation resumes.

## How the brief is covered

| Brief | Where |
|---|---|
| A. Business understanding | `business_understanding.md` |
| B. Model selection and integration | `docs/MODEL_SELECTION.md`, `llm.py`, `classifier.py`, `knowledge.py` |
| C. End-to-end agent | `agent.py`, `tools.py`, `prompts.py`, `grounding.py`; live at `/leads/{id}` |
| D. Autonomous follow-ups | `followups.py`, `scheduler.py`; live at `/outbox` |
| E. Reporting and BI | `reports.py`; live at `/dashboard`; sample in `docs/sample_report/` |
| F. Evaluation and reliability | `evaluation.py`, `docs/evaluation/EVALUATION.md`, `runtime.py` |
| Mandatory demo scenarios | `docs/DEMO_SCRIPT.md`; tested in `tests/test_webapp.py` |
| Deployed app | `webapp.py`, `Dockerfile`, `render.yaml` |
| Architecture | `docs/ARCHITECTURE.md` |
| Unit economics | `docs/UNIT_ECONOMICS.md` |
| Limitations | `docs/LIMITATIONS.md` |

## Measurable value (what to watch)
First-response time (24 h → minutes), share of leads with a timely follow-up, cost per qualified
lead and per conversion, share of losses with a reason, and hours of manual reporting saved. All
of these are in the daily report.
