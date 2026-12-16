"""Lead ingestion: turn messy incoming rows into clean, consent-aware leads.

Real lead lists are never tidy: phone numbers come in five formats, people are
submitted twice, and some have asked us to stop before. This module deals with
all of that before the agent ever sees a lead.
"""
from __future__ import annotations

import csv
import re
import uuid
from dataclasses import dataclass, field
from typing import Optional

from models import Channel, Consent, Lead
from repository import Repository

from logger import get_logger

log = get_logger("ingest")

EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


def normalize_phone(raw) -> Optional[str]:
    """Return an Indian mobile as +91XXXXXXXXXX, or None if it can't be one."""
    if not raw:
        return None
    digits = re.sub(r"\D", "", str(raw))
    if len(digits) == 12 and digits.startswith("91"):
        digits = digits[2:]
    elif len(digits) == 11 and digits.startswith("0"):
        digits = digits[1:]
    # Indian mobiles are 10 digits and start with 6-9. Anything else is junk.
    if len(digits) == 10 and digits[0] in "6789":
        return "+91" + digits
    return None


def normalize_email(raw) -> Optional[str]:
    if not raw:
        return None
    e = str(raw).strip().lower()
    return e if EMAIL_RE.match(e) else None


def _to_int(raw) -> Optional[int]:
    try:
        return int(re.sub(r"[^\d]", "", str(raw))) if raw not in (None, "") else None
    except ValueError:
        return None


def parse_consent(raw: str) -> list[Channel]:
    """Read "whatsapp;sms" style values. Unknown words are ignored, not guessed at.

    An empty value means NO consent was recorded. We deliberately do not assume
    it: such a lead can only be answered if they message us first.
    """
    channels = []
    for part in re.split(r"[;,|/ ]+", (raw or "").lower()):
        try:
            channels.append(Channel(part))
        except ValueError:
            continue
    return channels


@dataclass
class IngestReport:
    created: int = 0
    duplicates: int = 0
    blocked_opted_out: int = 0
    rejected: list = field(default_factory=list)   # (row_number, reason)
    created_ids: list = field(default_factory=list)

    def summary(self) -> str:
        return (f"created={self.created} duplicates={self.duplicates} "
                f"blocked_opted_out={self.blocked_opted_out} rejected={len(self.rejected)}")


def ingest_rows(repo: Repository, rows: list[dict]) -> IngestReport:
    report = IngestReport()
    for i, row in enumerate(rows, start=1):
        phone = normalize_phone(row.get("phone"))
        email = normalize_email(row.get("email"))

        # A lead we can't reach at all is useless, so reject it with a clear reason.
        if not phone and not email:
            report.rejected.append((i, "no valid phone or email"))
            log.warning("ingest row %d rejected: no valid phone or email", i)
            continue

        existing = (repo.find_by_phone(phone) if phone else None) or (repo.find_by_email(email) if email else None)
        if existing:
            # If this person said "stop" before, a fresh form fill must NOT revive them.
            if existing.consent.opted_out:
                report.blocked_opted_out += 1
                log.info("ingest row %d blocked: %s opted out earlier, not revived", i, existing.id)
            else:
                report.duplicates += 1
                log.info("ingest row %d is a duplicate of %s", i, existing.id)
            continue

        allowed = parse_consent(row.get("consent_channels", ""))
        lead = Lead(
            id=f"L-{uuid.uuid4().hex[:8]}",
            name=(row.get("name") or "").strip() or None,
            phone=phone,
            email=email,
            city=(row.get("city") or "").strip() or None,
            source=(row.get("source") or "unknown").strip(),
            monthly_bill_inr=_to_int(row.get("monthly_bill_inr")),
            consent=Consent(allowed_channels=allowed, preferred_channel=allowed[0] if allowed else None),
        )
        repo.upsert_lead(lead)
        report.created += 1
        report.created_ids.append(lead.id)
        log.info("lead %s created (source=%s, consent=%s)", lead.id, lead.source,
                 ",".join(c.value for c in allowed) or "none")
    log.info("ingest done: %s", report.summary())
    return report


def ingest_csv(repo: Repository, path: str) -> IngestReport:
    with open(path, newline="", encoding="utf-8") as f:
        return ingest_rows(repo, list(csv.DictReader(f)))
