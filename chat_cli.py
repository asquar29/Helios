"""Talk to the agent in your terminal, playing the customer.

Usage:
    export ANTHROPIC_API_KEY=...
    python chat_cli.py --scenario competitor_comparison
    python chat_cli.py --scenario returning_customer --fresh      # rebuild the demo data first

Type your messages as the customer. Type 'quit' to leave. After each reply you
will see which tools the agent used, plus the cost and latency of that turn.
"""
import argparse

from agent import SalesAgent
from classifier import IntentClassifier
from config import settings
from db import init_db, make_engine
from knowledge import KnowledgeBase
from llm import AnthropicClient, LLMError
from repository import Repository
from synthetic_leads import DEMO_SCENARIOS, build_demo_scenarios

from logger import get_logger

log = get_logger("chat_cli")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", choices=sorted(DEMO_SCENARIOS), default="interested_undecided")
    ap.add_argument("--db", default=settings.database_url)
    ap.add_argument("--fresh", action="store_true", help="wipe the database and rebuild the demo customers")
    args = ap.parse_args()

    try:
        llm = AnthropicClient()
    except LLMError as e:
        raise SystemExit(f"Cannot start: {e}. Set ANTHROPIC_API_KEY, or run the offline tests with `pytest -q`.")

    engine = make_engine(args.db)
    init_db(engine, reset=args.fresh)
    repo = Repository(engine)
    ids = build_demo_scenarios(repo)
    lead_id = ids[args.scenario]

    agent = SalesAgent(repo, KnowledgeBase(), llm,
                       classifier=IntentClassifier(llm, settings.classifier_model), summarizer=llm)
    lead = repo.get_lead(lead_id)
    print(f"\nScenario: {args.scenario}: {DEMO_SCENARIOS[args.scenario]['description']}")
    print(f"You are {lead.name} ({lead.city}). Suggested line: {DEMO_SCENARIOS[args.scenario]['live_messages'][0]!r}\n")

    while True:
        text = input("you > ").strip()
        if text.lower() in {"quit", "exit", ""}:
            break
        log.info("chat_cli turn on %s", lead_id)
        r = agent.handle_message(lead_id, text)
        print(f"\nSunny > {r.text or '(no reply: ' + r.blocked_reason + ')'}")
        used = ", ".join(t["name"] for t in r.tools_used) or "none"
        flags = f" | flags: {r.grounding_flags}" if r.grounding_flags else ""
        print(f"        [intent={r.intent.value if r.intent else '-'} tools={used} "
              f"latency={r.latency_ms}ms cost=${r.cost_usd:.4f}{flags}"
              f"{' | ESCALATED' if r.escalated else ''}{' | DEGRADED' if r.degraded else ''}]\n")
    print("lead stage:", repo.get_lead(lead_id).stage.value, "| score:", repo.get_lead(lead_id).score)


if __name__ == "__main__":
    main()
