# Known limitations and improvement opportunities

Honest list, ordered by how much each one matters.

## Not yet measured

1. **Claude has not been benchmarked in this build environment** (no API key there). The harness
   is complete and tested with a fake client; `python eval_cli.py live` fills in task completion,
   judge scores, hallucination rates, latency and cost per model, for about $1 to $2.
2. **The AI judge is not yet calibrated** against human grades. Next: grade 20 conversations by
   hand and check the judge agrees.
3. **All data is synthetic.** Funnel rates, lead-score AUC and the report's patterns come from a
   simulator we wrote. They prove the machinery, not the business results.

## Agent and guardrails

4. **The grounding check catches invented numbers, not every false statement.** It cannot tell
   "I can't do 20% off" from "yes, 20% off" when the customer said 20 (the scenario checks catch
   that case; the judge is the backstop). A wrong claim without a number, such as "installation
   takes one day", passes it.
5. **Retrieval misses meaning-only matches** ("loan facility" should find EMI, "kiraye ka ghar"
   should find rented house). Dense embeddings are the next retriever to try; the benchmark class
   is ready.
6. **Hinglish is handled, other Indian languages are not tested.** The prompt asks the model to
   reply in the customer's language; only English and Hinglish are in the evaluation set.
7. **Live rule changes reset on restart** (catalog edits persist in `DATA_DIR`, rules do not).
   Move rules to the database if business users will change them often.

## Channels and operations

8. **Delivery is simulated.** No WhatsApp/SMS provider is connected, as the brief requires for
   synthetic data. Connecting one needs Meta-approved message templates for business-initiated
   messages and their per-message fees (see `UNIT_ECONOMICS.md`).
9. **No voice channel.** Speech-to-text (Hinglish accuracy) and text-to-speech would be the next
   step for customers who prefer calls.
10. **One process, SQLite.** Fine for a demo and a small team. For more volume: Postgres, the
    scheduler in its own worker, and a queue for inbound messages.
11. **Basic auth only.** `APP_PASSWORD` protects the demo. A real deployment needs per-user
    accounts and roles (sales rep vs admin), and an audit of who changed rules or prices.
12. **The daily budget counter resets on restart** (it errs towards spending, not blocking).

## Business logic

13. **The lead score is hand-written rules.** On synthetic data a logistic regression did no
    better; on real outcomes it might. Re-run `lead_scoring_benchmark()` once there are a few
    hundred real won/lost leads.
14. **Subsidy and EMI are always handed to humans**, by design. A verified subsidy calculator per
    state would remove a common reason for handover.
15. **Quotes are human-made.** The agent books surveys; a quote generator after the survey would
    close the biggest leak the report finds (quote sent, no reply).
