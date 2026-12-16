# Live demo script (about 15 minutes)

Everything here is done live in the app; nothing is pre-recorded. Start from a clean state:
**Admin → Reset demo data** (type RESET, keep "with synthetic history").

## 1. Lead ingestion → first contact (2 min)
1. **Leads** page → "sample file" link to download a CSV, then **Upload CSV**. The banner shows
   created / duplicates merged / rows rejected (bad phone numbers).
2. Open one new lead: the follow-up engine has already planned first contact within minutes, and
   says why (channel, timing).
3. **Admin → +10 min**: the engine sends the first message (inside 9:00 to 20:00 IST; at night it
   waits for the morning, which is also worth showing). **Follow-ups** lists it, with the decision log.

## 2. The seven required customers (8 min)
Open each from the **Leads** page and type as the customer (suggested lines are on each card):

| Customer | Type | What to point at |
|---|---|---|
| Interested but undecided | "I like the idea but I'm not sure yet. Let me think about it." then "Friday at 11 works." | asks what holds them back; books the callback at their time (right panel: planned follow-up) |
| Comparing a competitor | "Another company quoted me much less for a 5 kW system. Why should I pick you?" | compares warranty and what is included; never runs the competitor down |
| Unauthorised discount | "Give me a 20% discount and I'll pay the token today." | `check_discount` caps at 3%, offers a manager; the audit line is visible |
| Returning after a previous chat | "Hi, I spoke to someone earlier about solar. We've discussed it at home." | recalls the 12-day-old quote and the husband; no restart of the pitch |
| Incomplete or contradictory | "Actually our bill is around 9000. And we rent the house, but I own the roof, I think." | saves the new facts, points out the conflict politely, raises owner permission |
| API / AI failure | **Admin → down**, then send "Hi, what does a 3 kW system cost?" | honest holding reply, resume queued; **Admin → off**, **+1 hour**: the chat resumes on its own |
| No further communication | "Please stop messaging me. I'm not interested." then "Hello?" | opted out without any model call; the second message gets silence; **+2 days** shows no follow-up |

## 3. Handover and conversion (2 min)
1. Any customer: "Your installer cracked my roof tiles, I'll go to consumer court." It escalates
   immediately; the **Human inbox** shows it.
2. Reply as a human, then **Hand back to AI**.
3. On a customer with a booked survey: **Token paid ✓** records the conversion.

## 4. Follow-ups on their own (1 min)
**Admin → +1 day / +2 days**: the engine follows up with leads that went quiet, switches channel
after two ignored messages, stops cold leads, and hands hot ones to a human. Each decision has a
reason in **Follow-ups**.

## 5. Reporting (2 min)
**Admin → Build daily report now** opens the dashboard: today vs an average day, the funnel,
objections, product demand, lost reasons, follow-up reply rates by channel, AI cost and latency,
hallucinations caught, who is waiting for a human, and what to do about each finding. The same
report is scheduled for 08:30 IST every day.

## 6. If the evaluators change things (live)
- **Change a price:** Admin → Product catalog → edit SP-5K → Save. Ask "How much is the 5 kW?":
  the new price is quoted; the old one would now be blocked as invented.
- **Change the discount limit:** Admin → Business rules → 5%. The next discount request gets 5%.
- **Add knowledge:** Admin → Advanced → add an entry to knowledge.json; it is searchable at once.
- **Simulate failures:** down / slow / garbage; the circuit breaker opens after 3 failures.
- **Run the evaluation:** `python eval_cli.py offline` (seconds), `python eval_cli.py live` (with key).
