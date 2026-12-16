"""Runs the follow-up engine on its own, every few minutes. No human presses a button.

APScheduler's BackgroundScheduler lives inside the web app process (step 8 starts it from
FastAPI). `max_instances=1` and `coalesce=True` stop overlapping runs; even if two runs did
overlap, Repository.claim_followup() lets only one of them send each follow-up.

Step 6 adds the daily management report as a second job on the same scheduler.
"""
from __future__ import annotations

import logging
from typing import Callable

from apscheduler.schedulers.background import BackgroundScheduler

log = logging.getLogger("sunpeak.scheduler")


def make_scheduler(engine, every_minutes: int = 5, on_tick: Callable | None = None) -> BackgroundScheduler:
    def job():
        try:
            report = engine.tick()
            log.info("follow-up tick: %s", report.summary())
            if on_tick:
                on_tick(report)
        except Exception:                               # noqa: BLE001 - one bad run must not stop the schedule
            log.exception("follow-up tick failed; will try again next time")

    sched = BackgroundScheduler(timezone="Asia/Kolkata")
    sched.add_job(job, "interval", minutes=every_minutes, id="followups", max_instances=1, coalesce=True,
                  next_run_time=None)
    return sched
