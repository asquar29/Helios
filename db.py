"""Database tables and engine setup.

Design choice worth explaining: each row keeps a few indexed columns (the ones
we filter on, like stage or due_at) plus a `data` column holding the full
pydantic model as JSON. That way the models in models.py stay the single source
of truth. When we add a field there, we don't need a database migration just to
carry it. SQLite is fine for the demo; swapping to Postgres later is a one-line
change in DATABASE_URL.
"""
from __future__ import annotations

from datetime import datetime
from typing import Optional

from sqlalchemy import Boolean, DateTime, Integer, String, Text, create_engine
from sqlalchemy.engine import Engine
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

from logger import get_logger

log = get_logger("db")


class Base(DeclarativeBase):
    pass


class LeadRow(Base):
    __tablename__ = "leads"

    id: Mapped[str] = mapped_column(String(40), primary_key=True)
    phone: Mapped[Optional[str]] = mapped_column(String(20), index=True)
    email: Mapped[Optional[str]] = mapped_column(String(200), index=True)
    stage: Mapped[str] = mapped_column(String(20), index=True)
    # Duplicated out of the JSON on purpose: we want to be able to filter
    # opted-out people with a plain query, never by parsing blobs.
    opted_out: Mapped[bool] = mapped_column(Boolean, default=False, index=True)
    updated_at: Mapped[datetime] = mapped_column(DateTime)
    data: Mapped[str] = mapped_column(Text)


class MessageRow(Base):
    __tablename__ = "messages"

    id: Mapped[str] = mapped_column(String(40), primary_key=True)
    lead_id: Mapped[str] = mapped_column(String(40), index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, index=True)
    data: Mapped[str] = mapped_column(Text)


class FollowUpRow(Base):
    __tablename__ = "followups"

    id: Mapped[str] = mapped_column(String(40), primary_key=True)
    lead_id: Mapped[str] = mapped_column(String(40), index=True)
    due_at: Mapped[datetime] = mapped_column(DateTime, index=True)
    done: Mapped[bool] = mapped_column(Boolean, default=False, index=True)
    data: Mapped[str] = mapped_column(Text)


class DispositionRow(Base):
    __tablename__ = "dispositions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    lead_id: Mapped[str] = mapped_column(String(40), index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, index=True)
    data: Mapped[str] = mapped_column(Text)


class DecisionRow(Base):
    """What the follow-up engine decided and why (step 5)."""
    __tablename__ = "engine_decisions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    lead_id: Mapped[str] = mapped_column(String(40), index=True)
    action: Mapped[str] = mapped_column(String(20), index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, index=True)
    data: Mapped[str] = mapped_column(Text)


class BookingRow(Base):
    __tablename__ = "bookings"

    id: Mapped[str] = mapped_column(String(40), primary_key=True)
    lead_id: Mapped[str] = mapped_column(String(40), index=True)
    slot_at: Mapped[datetime] = mapped_column(DateTime, index=True)
    status: Mapped[str] = mapped_column(String(12), index=True)
    data: Mapped[str] = mapped_column(Text)


def make_engine(url: str) -> Engine:
    # check_same_thread=False because FastAPI and the follow-up scheduler
    # (later steps) will touch the DB from different threads.
    connect_args = {"check_same_thread": False} if url.startswith("sqlite") else {}
    return create_engine(url, connect_args=connect_args)


def init_db(engine: Engine, reset: bool = False) -> None:
    if reset:
        log.warning("database reset: dropping all tables (%s)", engine.url.render_as_string(hide_password=True))
        Base.metadata.drop_all(engine)
    Base.metadata.create_all(engine)
