"""Runs the follow-up engine on its own, every few minutes. No human presses a button.

APScheduler's BackgroundScheduler lives inside the web app process (step 8 starts it from
FastAPI). `max_instances=1` and `coalesce=True` stop overlapping runs; even if two runs did
overlap, Repository.claim_followup() lets only one of them send each follow-up.

The daily management report (step 6) is a second job on the same scheduler, at 08:30 IST.
"""
from __future__ import annotations

from typing import Callable

from apscheduler.schedulers.background import BackgroundScheduler

from logger import get_logger

log = get_logger("scheduler")



def make_scheduler(engine, every_minutes: int = 5, on_tick: Callable | None = None,
                   daily_report: Callable | None = None, report_hour: int = 8,
                   report_minute: int = 30) -> BackgroundScheduler:
    def job():
        try:
            report = engine.tick()
            log.info("follow-up tick: %s", report.summary())
            if on_tick:
                on_tick(report)
        except Exception:                               # noqa: BLE001 - one bad run must not stop the schedule
            log.exception("follow-up tick failed; will try again next time")

    sched = BackgroundScheduler(timezone="Asia/Kolkata")
    log.info("scheduler: follow-ups every %d min%s", every_minutes, ", daily report at %02d:%02d IST" % (
        report_hour, report_minute) if daily_report else "")
    sched.add_job(job, "interval", minutes=every_minutes, id="followups", max_instances=1, coalesce=True,
                  next_run_time=None)
    if daily_report is not None:
        def report_job():
            try:
                _, delivery = daily_report()
                log.info("daily report delivered: %s", delivery)
            except Exception:                           # noqa: BLE001
                log.exception("daily report failed; will try again tomorrow")
        # misfire_grace_time: if the server was down at 08:30, still send it when it comes back that morning.
        sched.add_job(report_job, "cron", hour=report_hour, minute=report_minute, id="daily_report",
                      max_instances=1, coalesce=True, misfire_grace_time=4 * 3600)
    return sched
