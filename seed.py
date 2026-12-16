"""Fill the database with synthetic data.

Usage:
    python seed.py                 # add data to the configured database
    python seed.py --reset --n 60  # wipe everything first, then add 60 random leads
"""
import argparse

from config import settings
from db import init_db, make_engine
from ingest import ingest_rows
from repository import Repository
from synthetic_leads import DEMO_SCENARIOS, build_demo_scenarios, generate_rows

from logger import get_logger

log = get_logger("seed")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default=settings.database_url)
    ap.add_argument("--n", type=int, default=40, help="how many random leads to generate")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--reset", action="store_true", help="drop all tables first")
    args = ap.parse_args()

    engine = make_engine(args.db)
    init_db(engine, reset=args.reset)
    repo = Repository(engine)

    report = ingest_rows(repo, generate_rows(args.n, args.seed))
    print("ingest:", report.summary())
    for row_no, why in report.rejected:
        print(f"  rejected row {row_no}: {why}")

    ids = build_demo_scenarios(repo)
    print("\ndemo scenarios:")
    for key, lead_id in ids.items():
        print(f"  {key:24s} {lead_id:34s} {DEMO_SCENARIOS[key]['description']}")

    print("\nleads by stage:", repo.counts_by_stage())
    log.info("seed done: %s", repo.counts_by_stage())


if __name__ == "__main__":
    main()
