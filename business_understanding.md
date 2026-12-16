# Business Understanding: SunPeak Solar (synthetic business)

> SunPeak Solar is a fictional rooftop-solar installer used for this assignment.
> All prices, subsidies and customers are synthetic. Verify real subsidy rules before any real use.

## 1. The business
SunPeak Solar designs, installs and maintains rooftop solar systems for Indian homes and small societies.
Revenue comes from system sales, battery add-ons and annual maintenance contracts (AMC).

### Product offerings
| ID | Product | Who it fits | Illustrative price (INR) |
|----|---------|-------------|--------------------------|
| SP-3K | 3 kW on-grid home system | Monthly bill about 2,000-3,500 | 1,80,000 |
| SP-5K | 5 kW on-grid home system | Monthly bill about 3,500-6,000 | 2,90,000 |
| SP-8K | 8 kW on-grid home system | Large homes, monthly bill above 6,000 | 4,50,000 |
| SP-HYB5 | 5 kW hybrid with battery | Areas with frequent power cuts | 5,40,000 |
| SP-AMC | Annual maintenance contract | Any existing customer | 6,000 / year |
| SP-SOC | Housing society / small commercial | Common-area load | Custom quote (human-led) |

## 2. Target customer segments
1. **Bill-shocked homeowner**: owns the house, high electricity bill, wants savings.
2. **Backup seeker**: faces power cuts, cares about the battery more than savings.
3. **Eco-minded early adopter**: lower urgency, wants good information.
4. **Society committee / small business**: long cycle, many decision makers. This segment escalates to a human.

## 3. Existing sales journey (human-led today)
1. Lead arrives (website form, ad, referral, WhatsApp enquiry)
2. First call within 24 hours: qualify the lead
3. Site survey scheduled (roof area, shadow, load)
4. Quote sent
5. Follow-ups over 2-4 weeks (the biggest leak today)
6. Negotiation and discount request
7. Token payment (conversion)
8. Installation

## 4. Pain points and common objections
| Objection | What is really going on | Agent strategy |
|-----------|-------------------------|----------------|
| "Too expensive" | Cannot see payback | Show payback and subsidy maths, offer EMI info |
| "Let me think about it" | Unsure and under-informed | Ask what is blocking them, book a callback |
| "Competitor is cheaper" | Comparing unlike things | Compare panel warranty, installation quality, AMC, not just price |
| "Give me 20% off" | Testing the limit | Hold the line within policy, escalate if above authority |
| "Is the subsidy real?" | Fear of scams | Explain the scheme, offer a human call |
| "Will it work in monsoon?" | Knowledge gap | Answer from the knowledge base only |
| "Stop messaging me" | Opt-out | Honour immediately, log consent state |

## 5. What counts as a conversion
- **Primary conversion**: customer pays the token amount or confirms a site survey plus quote acceptance.
- **Micro-conversions** (tracked for the funnel): qualified, site survey booked, quote sent, callback booked.
- **Terminal states**: converted, lost (with reason), opted out, escalated to a human.

## 6. Where AI creates measurable value
| Area | Today | With the agent | Metric |
|------|-------|----------------|--------|
| First-response time | Up to 24 hours | Under 1 minute | Median response time |
| Follow-up discipline | Leads forgotten | Every lead followed up per policy | % leads with a timely follow-up |
| Qualification cost | Human minutes per lead | Automated, humans only see hot leads | Cost per qualified lead |
| Management visibility | Manual spreadsheets | Daily auto report | Hours saved per week |
| Lost-sale insight | Anecdotal | Structured loss reasons | Share of losses with a reason |

## 7. Guardrails (business rules the agent must obey)
- Never promise a discount above the authority limit (default: 3% for the agent, anything above goes to a human).
- Never invent prices, subsidy figures or technical specs. Answer from the knowledge base or say "let me check".
- Respect opt-outs instantly and never contact an opted-out lead again.
- Contact only inside allowed hours (9:00-20:00 IST) and only on channels the customer consented to.
- Stop pursuing a lead after 5 unanswered follow-ups or an explicit "no".
- Escalate: legal or complaint talk, society/commercial deals, anger, repeated misunderstanding.
