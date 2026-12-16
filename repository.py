"""Repository: the only place that talks to the database.

The agent, scheduler and reports never write SQL. They call these methods.
That keeps the rules that really matter, like "an opted-out person must never
be contacted", enforced in exactly one spot instead of scattered everywhere.
"""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Optional

from sqlalchemy import func, select, update
from sqlalchemy.engine import Engine
from sqlalchemy.orm import sessionmaker

from db import BookingRow, DecisionRow, DispositionRow, FollowUpRow, LeadRow, MessageRow
from models import (Booking, Channel, Disposition, EngineDecision, FollowUp, Lead, LeadStage, LossReason, Message,
                    StageChange, TERMINAL_STAGES, utcnow)

from logger import get_logger

log = get_logger("repository")


def _naive_utc(dt: datetime) -> datetime:
    """SQLite drops timezones, so we store everything as naive UTC and convert at the edges."""
    if dt.tzinfo is not None:
        return dt.astimezone(timezone.utc).replace(tzinfo=None)
    return dt


def _aware_utc(dt: datetime) -> datetime:
    return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt


class Repository:
    def __init__(self, engine: Engine):
        # expire_on_commit=False so objects stay readable after the transaction closes.
        self._sf = sessionmaker(engine, expire_on_commit=False)

    # ---------------------------------------------------------------- leads
    def upsert_lead(self, lead: Lead) -> Lead:
        lead.updated_at = utcnow()
        # Record every stage change, so the funnel can tell how far a lead got before it was lost.
        if not lead.stage_history or lead.stage_history[-1].stage != lead.stage:
            lead.stage_history.append(StageChange(stage=lead.stage, at=lead.updated_at))
        with self._sf.begin() as s:
            row = s.get(LeadRow, lead.id)
            if row is None:
                row = LeadRow(id=lead.id)
                s.add(row)
            row.phone = lead.phone
            row.email = lead.email
            row.stage = lead.stage.value
            row.opted_out = lead.consent.opted_out
            row.updated_at = _naive_utc(lead.updated_at)
            row.data = lead.model_dump_json()
        return lead

    def get_lead(self, lead_id: str) -> Optional[Lead]:
        with self._sf() as s:
            row = s.get(LeadRow, lead_id)
            return Lead.model_validate_json(row.data) if row else None

    def find_by_phone(self, phone: str) -> Optional[Lead]:
        with self._sf() as s:
            row = s.scalars(select(LeadRow).where(LeadRow.phone == phone)).first()
            return Lead.model_validate_json(row.data) if row else None

    def find_by_email(self, email: str) -> Optional[Lead]:
        with self._sf() as s:
            row = s.scalars(select(LeadRow).where(LeadRow.email == email.lower())).first()
            return Lead.model_validate_json(row.data) if row else None

    def list_leads(self, stage: Optional[LeadStage] = None, limit: Optional[int] = None) -> list[Lead]:
        q = select(LeadRow).order_by(LeadRow.updated_at.desc())
        if stage is not None:
            q = q.where(LeadRow.stage == stage.value)
        if limit:
            q = q.limit(limit)
        with self._sf() as s:
            return [Lead.model_validate_json(r.data) for r in s.scalars(q)]

    def counts_by_stage(self) -> dict[str, int]:
        with self._sf() as s:
            rows = s.execute(select(LeadRow.stage, func.count()).group_by(LeadRow.stage)).all()
            return {stage: n for stage, n in rows}

    def record_opt_out(self, lead_id: str, when: Optional[datetime] = None) -> Optional[Lead]:
        """Honour "stop messaging me" right now, and cancel everything we had planned.

        Order matters: flag the lead first, then cancel follow-ups. If something
        crashes in between, due_followups() still filters out opted-out leads,
        so a half-finished opt-out can never lead to a message going out.
        """
        lead = self.get_lead(lead_id)
        if lead is None:
            return None
        lead.consent.opted_out = True
        lead.consent.opted_out_at = when or utcnow()
        lead.stage = LeadStage.OPTED_OUT
        self.upsert_lead(lead)
        n = self.cancel_pending_followups(lead_id)
        log.info("lead %s opted out; %d planned follow-ups cancelled", lead_id, n)
        return lead

    def mark_lost(self, lead_id: str, reason: LossReason) -> Optional[Lead]:
        """Close a lead as lost and cancel anything still planned for it."""
        lead = self.get_lead(lead_id)
        if lead is None:
            return None
        if lead.stage not in TERMINAL_STAGES:
            lead.stage = LeadStage.LOST
            lead.loss_reason = reason
            self.upsert_lead(lead)
            log.info("lead %s marked lost (%s)", lead_id, reason.value)
        self.cancel_pending_followups(lead_id)
        return lead

    def record_conversion(self, lead_id: str, amount_inr: int, when: Optional[datetime] = None) -> Optional[Lead]:
        """A human confirms the token payment: the primary conversion. Plans for the lead are cancelled."""
        lead = self.get_lead(lead_id)
        if lead is None:
            return None
        lead.stage = LeadStage.CONVERTED
        self.upsert_lead(lead)
        log.info("lead %s CONVERTED: token of Rs %s recorded", lead_id, amount_inr)
        self.cancel_pending_followups(lead_id)
        self.add_message(Message(id=f"M-conv-{lead_id}-{int((when or utcnow()).timestamp())}", lead_id=lead_id,
                                 role="system", channel=Channel.WEB_CHAT, created_at=when or utcnow(),
                                 text=f"TOKEN_PAID amount={amount_inr}"))
        return lead

    # ------------------------------------------------------------- messages
    def add_message(self, msg: Message) -> Message:
        with self._sf.begin() as s:
            s.add(MessageRow(id=msg.id, lead_id=msg.lead_id,
                             created_at=_naive_utc(msg.created_at), data=msg.model_dump_json()))
        return msg

    def get_messages(self, lead_id: str, limit: Optional[int] = None) -> list[Message]:
        """Oldest first, so the list reads like the actual conversation."""
        q = select(MessageRow).where(MessageRow.lead_id == lead_id).order_by(MessageRow.created_at, MessageRow.id)
        with self._sf() as s:
            msgs = [Message.model_validate_json(r.data) for r in s.scalars(q)]
        return msgs[-limit:] if limit else msgs

    def messages_between(self, start: Optional[datetime] = None, end: Optional[datetime] = None) -> list[Message]:
        """All messages (every lead) in a time window, oldest first. Used by the reports."""
        q = select(MessageRow).order_by(MessageRow.created_at, MessageRow.id)
        if start is not None:
            q = q.where(MessageRow.created_at >= _naive_utc(start))
        if end is not None:
            q = q.where(MessageRow.created_at < _naive_utc(end))
        with self._sf() as s:
            return [Message.model_validate_json(r.data) for r in s.scalars(q)]

    def last_message_at(self, lead_id: str) -> Optional[datetime]:
        with self._sf() as s:
            ts = s.scalar(select(func.max(MessageRow.created_at)).where(MessageRow.lead_id == lead_id))
            return _aware_utc(ts) if ts else None

    # ------------------------------------------------------------ follow-ups
    def add_followup(self, fu: FollowUp) -> FollowUp:
        with self._sf.begin() as s:
            s.add(FollowUpRow(id=fu.id, lead_id=fu.lead_id, due_at=_naive_utc(fu.due_at),
                              done=fu.done, data=fu.model_dump_json()))
        return fu

    def due_followups(self, now: Optional[datetime] = None, limit: int = 100) -> list[FollowUp]:
        """Follow-ups that are due AND still allowed to go out.

        This is the safety net: even if an opt-out somehow left a pending
        follow-up behind, it is filtered out here.
        """
        now_n = _naive_utc(now or utcnow())
        q = (select(FollowUpRow)
             .where(FollowUpRow.done.is_(False), FollowUpRow.due_at <= now_n)
             .order_by(FollowUpRow.due_at).limit(limit))
        out: list[FollowUp] = []
        with self._sf() as s:
            for row in s.scalars(q):
                lead = s.get(LeadRow, row.lead_id)
                if lead is None or lead.opted_out:
                    continue
                out.append(FollowUp.model_validate_json(row.data))
        return out

    def pending_followups(self, lead_id: str) -> list[FollowUp]:
        q = select(FollowUpRow).where(FollowUpRow.lead_id == lead_id, FollowUpRow.done.is_(False))
        with self._sf() as s:
            return [FollowUp.model_validate_json(r.data) for r in s.scalars(q.order_by(FollowUpRow.due_at))]

    def complete_followup(self, followup_id: str) -> None:
        with self._sf.begin() as s:
            row = s.get(FollowUpRow, followup_id)
            if row is None:
                return
            fu = FollowUp.model_validate_json(row.data)
            fu.done = True
            row.done = True
            row.data = fu.model_dump_json()

    def claim_followup(self, followup_id: str) -> bool:
        """Atomically mark a follow-up as taken. Returns False if someone else got it first.

        This is what stops two scheduler runs that overlap from messaging the same
        person twice: only one UPDATE can flip done from False to True.
        """
        with self._sf.begin() as s:
            res = s.execute(update(FollowUpRow)
                            .where(FollowUpRow.id == followup_id, FollowUpRow.done.is_(False))
                            .values(done=True))
            if res.rowcount != 1:
                log.debug("follow-up %s already claimed by another run", followup_id)
                return False
            row = s.get(FollowUpRow, followup_id)
            fu = FollowUp.model_validate_json(row.data)
            fu.done = True
            row.data = fu.model_dump_json()
            return True

    def cancel_pending_followups(self, lead_id: str, reason_prefix: Optional[str] = None) -> int:
        """Cancel planned follow-ups. With reason_prefix, only those whose reason starts with it."""
        with self._sf.begin() as s:
            rows = list(s.scalars(select(FollowUpRow).where(
                FollowUpRow.lead_id == lead_id, FollowUpRow.done.is_(False))))
            n = 0
            for row in rows:
                fu = FollowUp.model_validate_json(row.data)
                if reason_prefix and not fu.reason.startswith(reason_prefix):
                    continue
                fu.done = True
                row.done = True
                row.data = fu.model_dump_json()
                n += 1
            return n

    # ------------------------------------------------------- engine decisions
    def add_decision(self, d: EngineDecision) -> EngineDecision:
        with self._sf.begin() as s:
            s.add(DecisionRow(lead_id=d.lead_id, action=d.action, created_at=_naive_utc(d.created_at),
                              data=d.model_dump_json()))
        return d

    def get_decisions(self, lead_id: Optional[str] = None, action: Optional[str] = None) -> list[EngineDecision]:
        q = select(DecisionRow).order_by(DecisionRow.created_at, DecisionRow.id)
        if lead_id:
            q = q.where(DecisionRow.lead_id == lead_id)
        if action:
            q = q.where(DecisionRow.action == action)
        with self._sf() as s:
            return [EngineDecision.model_validate_json(r.data) for r in s.scalars(q)]

    # -------------------------------------------------------------- bookings
    def add_booking(self, b: Booking) -> Booking:
        with self._sf.begin() as s:
            s.add(BookingRow(id=b.id, lead_id=b.lead_id, slot_at=_naive_utc(b.slot_at),
                             status=b.status, data=b.model_dump_json()))
        return b

    def booked_slots(self, kind: str = "site_survey") -> set[datetime]:
        """Slots that are taken (UTC-aware), so two customers never get the same one."""
        with self._sf() as s:
            rows = s.scalars(select(BookingRow).where(BookingRow.status == "booked"))
            return {_aware_utc(r.slot_at) for r in rows
                    if Booking.model_validate_json(r.data).kind == kind}

    def get_bookings(self, lead_id: str) -> list[Booking]:
        with self._sf() as s:
            rows = s.scalars(select(BookingRow).where(BookingRow.lead_id == lead_id).order_by(BookingRow.slot_at))
            return [Booking.model_validate_json(r.data) for r in rows]

    # ---------------------------------------------------------- dispositions
    def add_disposition(self, d: Disposition) -> Disposition:
        with self._sf.begin() as s:
            s.add(DispositionRow(lead_id=d.lead_id, created_at=_naive_utc(d.created_at),
                                 data=d.model_dump_json()))
        return d

    def dispositions_between(self, start: Optional[datetime] = None,
                             end: Optional[datetime] = None) -> list[Disposition]:
        q = select(DispositionRow).order_by(DispositionRow.created_at, DispositionRow.id)
        if start is not None:
            q = q.where(DispositionRow.created_at >= _naive_utc(start))
        if end is not None:
            q = q.where(DispositionRow.created_at < _naive_utc(end))
        with self._sf() as s:
            return [Disposition.model_validate_json(r.data) for r in s.scalars(q)]

    def all_bookings(self) -> list[Booking]:
        with self._sf() as s:
            return [Booking.model_validate_json(r.data) for r in s.scalars(select(BookingRow))]

    def all_pending_followups(self) -> list[FollowUp]:
        q = select(FollowUpRow).where(FollowUpRow.done.is_(False)).order_by(FollowUpRow.due_at)
        with self._sf() as s:
            return [FollowUp.model_validate_json(r.data) for r in s.scalars(q)]

    def get_dispositions(self, lead_id: str) -> list[Disposition]:
        q = select(DispositionRow).where(DispositionRow.lead_id == lead_id).order_by(DispositionRow.created_at)
        with self._sf() as s:
            return [Disposition.model_validate_json(r.data) for r in s.scalars(q)]
