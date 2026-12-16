# Architecture

One Python process (FastAPI) holds the web app, the agent, the follow-up scheduler and the daily
report. SQLite by default; Postgres by changing `DATABASE_URL`. The design aims for a system a new
engineer can read in a day: plain modules, one gateway to the database, rules in code.

```mermaid
flowchart LR
  subgraph In[Leads come in]
    CSV[CSV upload / form] --> ING[ingest.py<br/>clean phones, dedupe,<br/>consent, never revive opt-outs]
    API[POST /api/leads] --> ING
  end
  ING --> DB[(SQLite / Postgres<br/>repository.py)]

  subgraph Conv[Conversation]
    MSG[Customer message<br/>web chat / POST /api/leads/:id/messages] --> AG[agent.py]
    AG -->|1 opt-out? rules only| OPT[record_opt_out]
    AG -->|2 intent + mood| CLS[classifier.py<br/>Haiku, rules fallback]
    AG -->|3 tool loop| LLM[ResilientLLM<br/>runtime.py] --> CL[Claude API<br/>llm.py]
    AG --> TOOLS[tools.py<br/>11 tools, bound to one lead]
    TOOLS --> KB[knowledge.py<br/>hybrid retrieval]
    AG -->|4 check draft| GR[grounding.py<br/>no invented prices<br/>or discounts]
  end
  TOOLS --> DB
  AG --> DB

  subgraph Auto[Runs on its own]
    SCH[scheduler.py<br/>APScheduler] -->|every 5 min| FU[followups.py<br/>who, when, channel,<br/>context, stop, escalate]
    SCH -->|08:30 IST| REP[reports.py<br/>metrics, insights,<br/>dashboard, delivery]
    FU --> POL[policy.py<br/>consent, hours, opt-out]
    FU --> AG
  end
  FU --> DB
  REP --> DB
  REP --> OUT[reports/ files<br/>email / webhook]

  subgraph People
    INBOX[/inbox: humans reply,<br/>token paid, hand back/] --> DB
    ADMIN[/admin: failure switch,<br/>demo clock, live rules<br/>and catalog/] --> LLM
  end
```

## Request path: one customer message

1. **Opted out?** Log it, no reply (`agent.py` step 1).
2. **"Stop"?** Regex rules, no model, immediate opt-out (`classifier.is_opt_out`).
3. **Classify** intent and mood with Haiku, or rules if the model fails. Complaint or anger goes to a human first.
4. **Answer** with the chat model and tools (at most 6 tool rounds). All facts come from tools.
5. **Check** the draft for invented rupee amounts or unapproved discounts. If it fails: one
   rewrite, then a safe fallback and a human.
6. **If the model or API fails:** honest holding message, resume queued in 30 minutes, or a human.
7. **Log** the reply with cost, latency, tools, grounding flags; a disposition; stage and score.

## Design decisions

| Decision | Why |
|---|---|
| Hard rules in code, not the prompt | Discount cap, contact hours, consent, opt-out and grounding hold whatever the model writes. The prompt is for tone and judgement. |
| A ToolBox is bound to one lead | A confused or manipulated model cannot touch another customer's record. |
| Every failure becomes `LLMError` | One recovery path: API down, timeout, circuit open, daily budget hit, injected fault, empty or looping answer. |
| One process, one worker | The scheduler lives in the app; `claim_followup()` makes double sends impossible even if two runs overlap. |
| JSON column + indexed fields per table | The pydantic models are the single source of truth; adding a field needs no migration. |
| Stage history on every lead | The funnel can tell how far a lost lead got. |
| Decisions logged with reasons | `engine_decisions` answers "why did the bot message me on SMS at 6 pm?". |
| Synthetic history is tagged | `source=synthetic_history` leads feed the dashboard but are never messaged. |
| Delivery is simulated | The brief forbids contacting real customers. A WhatsApp/SMS provider plugs in at the outbox and at `POST /api/leads/{id}/messages`. |

## Modules

| Step | Files |
|---|---|
| 1 Business, models, catalog | `business_understanding.md`, `config.py`, `models.py`, `products.json` |
| 2 Storage, ingestion | `db.py`, `repository.py`, `ingest.py`, `synthetic_leads.py`, `seed.py` |
| 3 Knowledge, tools | `knowledge.json`, `knowledge.py`, `policy.py`, `tools.py` |
| 4 Agent | `llm.py`, `fake_llm.py`, `classifier.py`, `qualification.py`, `prompts.py`, `grounding.py`, `agent.py`, `chat_cli.py` |
| 5 Follow-ups | `followups.py`, `scheduler.py`, `followup_cli.py` |
| 6 Reporting | `reports.py`, `templates/report.html`, `synthetic_activity.py`, `report_cli.py` |
| 7 Evaluation | `eval_data.py`, `evaluation.py`, `eval_cli.py`, `eval_cases/` |
| 8 Live app | `runtime.py`, `webapp.py`, `templates/app/`, `Dockerfile`, `render.yaml` |

## Scaling path

SQLite and one process handle a demo and a small team comfortably. Beyond that: Postgres
(`DATABASE_URL`), the scheduler moved to its own worker, an inbound queue in front of the agent for
bursty WhatsApp traffic, and prompt caching for the fixed instruction block.
