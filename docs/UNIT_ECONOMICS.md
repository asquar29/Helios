# Unit economics

Everything here is computed from the code's own numbers (`config.py` prices, prompt sizes, the
synthetic funnel). Assumptions are marked; replace them with real data as it arrives. The daily
report measures the real cost per conversation and per conversion continuously, so these
estimates can be checked against reality from day one.

## 1. AI cost per unit (list prices, 16 Dec 2026)

Prices: Sonnet 5.5 $2 / $10, Haiku 5.5 $0.10 / $0.50 per million input / output tokens.
Prompt: about 1,750 tokens of instructions and tool definitions, plus history. A reply turn is
usually 2 model calls (tool call, then answer).

| Unit | Sonnet 5.5 (default) | Haiku 5.5 |
|---|---:|---:|
| One reply turn (2 calls) | $0.0122 | $0.0006 |
| One outbound follow-up (1 call) | $0.0062 | $0.0003 |
| Intent classification per message (always Haiku) | $0.00006 | $0.00006 |
| **One lead, whole lifecycle** (4 outbound messages; 55% reply, then about 6 turns) | **$0.066** | **$0.004** |

## 2. Cost per conversion

Conversion = token payment (Rs 10,000). The synthetic funnel converts 13 of 305 leads (4.3%).
Real rates are unknown, so here are three:

| Conversion rate | Sonnet: AI cost per conversion | Haiku: AI cost per conversion |
|---:|---:|---:|
| 2% | $3.28 | $0.18 |
| 4% | $1.64 | $0.09 |
| 8% | $0.82 | $0.05 |

The step-6 report on the synthetic data measures $0.69 per conversion over the last 7 days.
It uses the simulator's token counts, so it is a consistency check, not evidence.

**What this means:** even in the worst case, AI costs about $3 for a sale that starts with a
Rs 10,000 token on a Rs 1.8 to 5.4 lakh system. The model bill is not the constraint. Conversion
rate and human time are. That is why `MODEL_SELECTION.md` picks the chat model on quality first.

## 3. Against the human-led process today (assumptions to replace)

| | Human-led (today) | With the agent |
|---|---|---|
| First response | up to 24 h | under 1 minute (first contact planned 5 min after ingestion, inside 9:00 to 20:00 IST) |
| Qualification effort | about 20 min of a sales rep per lead *(assumption)* | about $0.07 of AI; humans only see escalations and hot leads |
| Follow-up discipline | leads forgotten (the brief's "biggest leak") | every lead on a 5-step ladder, stopped at 5 unanswered or a clear "no" |
| Reporting | manual spreadsheets | automatic daily report at 08:30 IST |

At 300 leads a month and 20 minutes each, qualification alone is 100 rep-hours a month. The
agent does the first pass for about $20 of AI ($0.066 x 300), and the reps spend those hours
only on the leads that need a person: escalations, hot leads going cold, surveys and quotes.

## 4. What is NOT included yet

- **WhatsApp / SMS provider fees.** Business-initiated WhatsApp templates are charged per
  message by Meta, at rates that vary by country and message category. Add them before quoting a
  real per-lead cost. They will likely exceed the AI cost per follow-up.
- **Hosting.** One small container and a 1 GB disk. Check your provider's current price.
- **Human time** for escalations, surveys and quotes.
- **Prompt caching.** The 1,750-token instruction block is identical on every call, and caching
  would cut most of the input cost (cache reads are $0.10 per million tokens on Sonnet 5.5). Not
  enabled yet: an easy saving once volume justifies it.

## 5. Guardrails on spend

`DAILY_BUDGET_USD` (default $5) caps what the app spends per day. Past it, the agent behaves as
if the AI were down: an honest holding reply, with the chat queued to resume. A public demo
therefore cannot run up a bill.
