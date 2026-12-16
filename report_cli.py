"""Generate the daily management report.

    python report_cli.py                      # report on the configured database, written to reports/
    python report_cli.py --ai                 # let the model write the summary (numbers are checked)
    python report_cli.py --demo               # build 14 days of synthetic activity first (own DB), then report

The scheduler (scheduler.py) runs the same job every morning at 08:30 IST without anyone
running this. Email and chat delivery switch on when SMTP_HOST/REPORT_TO or
REPORT_WEBHOOK_URL are set; files are always written.
"""
import argparse

from config import settings
from db import init_db, make_engine
from repository import Repository
from reports import run_daily_report

from logger import get_logger

log = get_logger("report_cli")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default=settings.database_url)
    ap.add_argument("--out", default="reports")
    ap.add_argument("--ai", action="store_true", help="AI-written summary (needs ANTHROPIC_API_KEY)")
    ap.add_argument("--demo", action="store_true", help="fill a separate DB with 14 days of synthetic activity")
    args = ap.parse_args()

    note = ""
    db = args.db
    if args.demo:
        from synthetic_activity import build_activity
        db = "sqlite:///report_demo.db"
        e = make_engine(db)
        init_db(e, reset=True)
        n = build_activity(Repository(e))
        note = (f"Demo data: {n} synthetic leads with 14 days of simulated activity (synthetic_activity.py). "
                "No real customers.")
    engine = make_engine(db)
    init_db(engine)
    llm = None
    if args.ai:
        from llm import AnthropicClient, LLMError
        try:
            llm = AnthropicClient()
        except LLMError as e:
            print(f"AI summary off ({e}); using the template.")
    log.info("report_cli: building report (demo=%s, ai=%s)", args.demo, bool(llm))
    r, d = run_daily_report(Repository(engine), llm=llm, out_dir=args.out, data_note=note)
    print(r.summary, "\n")
    for i in r.insights:
        print(f"[{i.severity.upper():6s}] {i.title}")
    print("\nwritten:", *d.files, sep="\n  ")
    print("email:", d.email, "\nwebhook:", d.webhook)


if __name__ == "__main__":
    main()
