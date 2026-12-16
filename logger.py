"""One logger for the whole project.

Every module does:

    from logger import get_logger
    log = get_logger(__name__)

and everything lands in ONE place per run: logs/<timestamp>.log, plus the console. One run of
the app, a CLI or the tests gives a single file you can read top to bottom to follow a lead
through the whole pipeline: ingestion -> conversation -> tools -> follow-ups -> report.

Privacy: logs carry lead ids, intents, tools, costs and timings, never phone numbers, emails or
the text customers write. Anything personal stays in the database, behind the app's password.

Settings (environment):
    LOG_DIR      folder for log files            (default: ./logs)
    LOG_LEVEL    DEBUG / INFO / WARNING / ERROR  (default: INFO)
    LOG_TO_FILE  "0" to log to the console only  (default: on)
"""
import logging
import os
import sys
from datetime import datetime

LOG_FORMAT = "[ %(asctime)s ] %(lineno)d %(name)s - %(levelname)s - %(message)s"
ROOT = "sunpeak"

LOG_DIR = os.getenv("LOG_DIR", os.path.join(os.getcwd(), "logs"))
LOG_FILE = f"{datetime.now().strftime('%m_%d_%Y_%H_%M_%S')}.log"
# Fixed: the folder is LOG_DIR. Joining LOG_FILE into the folder path before makedirs()
# created a DIRECTORY named after the log file, with the file inside it.
LOG_FILE_PATH = os.path.join(LOG_DIR, LOG_FILE)

_configured = False


def setup_logging() -> logging.Logger:
    """Attach the file and console handlers once, to the 'sunpeak' logger tree."""
    global _configured
    root = logging.getLogger(ROOT)
    if _configured:
        return root
    root.setLevel(os.getenv("LOG_LEVEL", "INFO").upper())
    fmt = logging.Formatter(LOG_FORMAT)
    if os.getenv("LOG_TO_FILE", "1") != "0":
        os.makedirs(LOG_DIR, exist_ok=True)
        fh = logging.FileHandler(LOG_FILE_PATH, encoding="utf-8", delay=True)   # no empty files
        fh.setFormatter(fmt)
        root.addHandler(fh)
    ch = logging.StreamHandler(sys.stderr)
    ch.setFormatter(fmt)
    ch.setLevel(logging.WARNING if os.getenv("LOG_CONSOLE_QUIET") == "1" else logging.NOTSET)
    root.addHandler(ch)
    # Third-party loggers worth keeping in the same file (scheduler misfires, server errors).
    for name in ("apscheduler", "uvicorn.error"):
        lib = logging.getLogger(name)
        lib.setLevel(logging.WARNING)
        for h in root.handlers:
            lib.addHandler(h)
    _configured = True
    return root


def get_logger(name: str) -> logging.Logger:
    """A child of the project logger: get_logger('agent') -> 'sunpeak.agent'."""
    setup_logging()
    name = name.split(".")[-1] if name != "__main__" else "main"
    return logging.getLogger(f"{ROOT}.{name}")


def mask_phone(phone) -> str:
    """'+919876543210' -> '+91******3210', for the rare log line that must identify a contact."""
    s = str(phone or "")
    return s[:3] + "*" * max(0, len(s) - 7) + s[-4:] if len(s) > 7 else "***"


if __name__ == "__main__":
    get_logger(__name__).info("Logging has started")
    print(f"log file: {LOG_FILE_PATH}")
