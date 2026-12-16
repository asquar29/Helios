"""Drive the follow-up engine from the terminal.

    python followup_cli.py plan                     # dry run: what WOULD happen to each lead, and why
    python followup_cli.py tick                     # one real pass: plan + send what is due
    python followup_cli.py run --every 5            # follow-ups every 5 minutes + daily report at 08:30 IST
    python followup_cli.py simulate --days 45       # fast-forward time on a throwaway DB

Add --offline to use a stand-in model (no API key, no cost). `simulate` is always offline
and uses its own database file, so it never touches your demo data.
"""
from __future__ import annotations

import argparse
import logging
import time
from datetime import timedelta

from agent import SalesAgent
from config import settings
from db import init_db, make_engine
from fake_llm import OfflineLLM
from followups import FollowUpEngine
from ingest import ingest_rows
from knowledge import KnowledgeBase
from models import utcnow
from policy import to_ist
from repository import Repository
from synthetic_leads import build_demo_scenarios, generate_rows


def _llm(offline: bool):
    if offline:
        return OfflineLLM()
    from llm import AnthropicClient, LLMError
    try:
        return AnthropicClient()
    except LLMError as e:
        raise SystemExit(f"Cannot start: {e}. Set ANTHROPIC_API_KEY or add --offline.")


def cmd_plan(engine: FollowUpEngine) -> None:
    rows = engine.plan(dry_run=True)
    for lead, p in sorted(rows, key=lambda x: x[1].action):
        when = f" @ {to_ist(p.due_at):%a %d %b %H:%M}" if p.due_at else ""
        ch = f" [{p.channel.value}]" if p.channel else ""
        print(f"{p.action:9s} {lead.id:28s} {lead.name or '':16s}{ch}{when}  {p.reason}")
    print(f"\n{len(rows)} open leads looked at. Nothing was written (dry run).")


def cmd_simulate(days: int, step_hours: int, n: int) -> None:
    path = "sqlite:///followup_sim.db"
    eng = make_engine(path)
    init_db(eng, reset=True)
    repo = Repository(eng)
    clock = {"now": utcnow()}
    now_fn = lambda: clock["now"]
    ingest_rows(repo, generate_rows(n, seed=11))
    build_demo_scenarios(repo, now=clock["now"])
    agent = SalesAgent(repo, KnowledgeBase(), OfflineLLM(), now_fn=now_fn)
    engine = FollowUpEngine(repo, agent, now_fn=now_fn)
    print(f"Simulating {days} days in {step_hours}h steps on {path}. Nobody ever replies.\n")
    end = clock["now"] + timedelta(days=days)
    while clock["now"] < end:
        r = engine.tick()
        for line in r.lines:
            if not line.startswith("plan"):
                print(f"{to_ist(clock['now']):%d %b %H:%M}  {line[:150]}")
        clock["now"] += timedelta(hours=step_hours)
    print("\nleads by stage:", repo.counts_by_stage())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["plan", "tick", "run", "simulate"])
    ap.add_argument("--db", default=settings.database_url)
    ap.add_argument("--offline", action="store_true", help="use a stand-in model (no API key needed)")
    ap.add_argument("--every", type=int, default=5, help="minutes between runs for `run`")
    ap.add_argument("--days", type=int, default=45)
    ap.add_argument("--step-hours", type=int, default=6)
    ap.add_argument("--n", type=int, default=10, help="random leads for `simulate`")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    if args.command == "simulate":
        return cmd_simulate(args.days, args.step_hours, args.n)

    engine_db = make_engine(args.db)
    init_db(engine_db)
    repo = Repository(engine_db)
    agent = SalesAgent(repo, KnowledgeBase(), _llm(args.offline))
    engine = FollowUpEngine(repo, agent)

    if args.command == "plan":
        cmd_plan(engine)
    elif args.command == "tick":
        r = engine.tick()
        print("\n".join(r.lines) or "nothing to do")
        print("\n" + r.summary())
    else:
        from reports import run_daily_report
        from scheduler import make_scheduler
        sched = make_scheduler(engine, args.every, on_tick=lambda r: [print(x) for x in r.lines],
                               daily_report=lambda: run_daily_report(repo))
        sched.start()
        sched.modify_job("followups", next_run_time=utcnow())     # first run right away
        print(f"Follow-up engine running every {args.every} min; daily report at 08:30 IST. Ctrl+C to stop.")
        try:
            while True:
                time.sleep(1)
        except KeyboardInterrupt:
            sched.shutdown()


if __name__ == "__main__":
    main()
