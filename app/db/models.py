"""Data model of the credit conveyor (docs/DATA_MODEL.md draws the same tables)."""
from __future__ import annotations

from datetime import datetime, timezone

from sqlalchemy import JSON, Boolean, DateTime, Float, ForeignKey, Integer, String, Text, UniqueConstraint
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


def now() -> datetime:
    return datetime.now(timezone.utc)


class Base(DeclarativeBase):
    pass


class Company(Base):
    __tablename__ = "companies"
    id: Mapped[int] = mapped_column(primary_key=True)
    inn: Mapped[str] = mapped_column(String(12), unique=True, index=True)
    name: Mapped[str] = mapped_column(String(200))
    short: Mapped[str] = mapped_column(String(80))
    demo_key: Mapped[str | None] = mapped_column(String(20), nullable=True)
    legal_form: Mapped[str] = mapped_column(String(8))
    okved: Mapped[str] = mapped_column(String(40))
    region: Mapped[str] = mapped_column(String(80))
    is_client: Mapped[bool] = mapped_column(Boolean, default=False)
    tenure_months: Mapped[int] = mapped_column(Integer, default=0)
    revenue_month: Mapped[float] = mapped_column(Float)
    profile: Mapped[dict] = mapped_column(JSON, default=dict)          # the full synthetic profile
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)


class Application(Base):
    __tablename__ = "applications"
    id: Mapped[int] = mapped_column(primary_key=True)
    number: Mapped[str] = mapped_column(String(20), unique=True, index=True)
    company_id: Mapped[int] = mapped_column(ForeignKey("companies.id"), index=True)
    status: Mapped[str] = mapped_column(String(32), index=True, default="draft")
    goal: Mapped[dict] = mapped_column(JSON)                          # type, what, amount, deadline, maxPay, noCol, noLease, why, over
    props: Mapped[dict] = mapped_column(JSON, default=dict)           # six properties as RedEngine read them
    engine_state: Mapped[dict] = mapped_column(JSON, default=dict)    # prio, op (client's pick), xi (transfer station)
    decision: Mapped[dict | None] = mapped_column(JSON, nullable=True)  # RedEngine output: the RedPriority path and the six moves
    route_key: Mapped[str | None] = mapped_column(String(80), nullable=True)
    red_op: Mapped[str | None] = mapped_column(String(16), nullable=True)
    scoring: Mapped[dict | None] = mapped_column(JSON, nullable=True)  # PD, approval, SHAP, step models, model version
    pd: Mapped[float | None] = mapped_column(Float, nullable=True)
    assignee: Mapped[str | None] = mapped_column(String(60), nullable=True)
    request_note: Mapped[str | None] = mapped_column(Text, nullable=True)
    presigned: Mapped[bool] = mapped_column(Boolean, default=False)   # signed before the conditions closed: money goes the moment they do
    version: Mapped[int] = mapped_column(Integer, default=1)          # optimistic locking: every transition bumps it
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now, onupdate=now)
    company: Mapped[Company] = relationship()
    steps: Mapped[list["RouteStep"]] = relationship(back_populates="application", order_by="RouteStep.position", cascade="all, delete-orphan")
    checks: Mapped[list["Check"]] = relationship(back_populates="application", cascade="all, delete-orphan")
    events: Mapped[list["Event"]] = relationship(back_populates="application", order_by="Event.id", cascade="all, delete-orphan")


class RouteStep(Base):
    __tablename__ = "route_steps"
    __table_args__ = (UniqueConstraint("application_id", "step_id"),)
    id: Mapped[int] = mapped_column(primary_key=True)
    application_id: Mapped[int] = mapped_column(ForeignKey("applications.id"), index=True)
    step_id: Mapped[str] = mapped_column(String(8))
    position: Mapped[int] = mapped_column(Integer)
    title: Mapped[str] = mapped_column(String(200))
    status: Mapped[str] = mapped_column(String(16), default="pending")    # pending → submitted → verified
    needs_review: Mapped[bool] = mapped_column(Boolean, default=False)    # documents a person checks
    due_day: Mapped[float] = mapped_column(Float, default=0)
    p: Mapped[float] = mapped_column(Float, default=0)
    verified_by: Mapped[str | None] = mapped_column(String(60), nullable=True)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now, onupdate=now)
    application: Mapped[Application] = relationship(back_populates="steps")


class Check(Base):
    __tablename__ = "checks"
    id: Mapped[int] = mapped_column(primary_key=True)
    application_id: Mapped[int] = mapped_column(ForeignKey("applications.id"), index=True)
    source: Mapped[str] = mapped_column(String(16))          # egrul | bki | fns | completeness
    result: Mapped[str] = mapped_column(String(8))           # ok | warn | stop
    summary: Mapped[str] = mapped_column(String(300))
    payload: Mapped[dict] = mapped_column(JSON, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)
    application: Mapped[Application] = relationship(back_populates="checks")


class Event(Base):
    __tablename__ = "events"
    id: Mapped[int] = mapped_column(primary_key=True)
    application_id: Mapped[int] = mapped_column(ForeignKey("applications.id"), index=True)
    ts: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)
    actor: Mapped[str] = mapped_column(String(60))           # client | system | manager login
    kind: Mapped[str] = mapped_column(String(32))
    from_status: Mapped[str | None] = mapped_column(String(32), nullable=True)
    to_status: Mapped[str | None] = mapped_column(String(32), nullable=True)
    message: Mapped[str] = mapped_column(Text, default="")
    application: Mapped[Application] = relationship(back_populates="events")


class User(Base):
    __tablename__ = "users"
    id: Mapped[int] = mapped_column(primary_key=True)
    login: Mapped[str] = mapped_column(String(60), unique=True)
    name: Mapped[str] = mapped_column(String(120))
    role: Mapped[str] = mapped_column(String(20))            # manager | underwriter
    password_hash: Mapped[str] = mapped_column(String(200))


class AIAnswer(Base):
    """What the language model said, once per (prompt version · model · task · company · goal): the screen, the application and
    the bank read the same words, also after a restart."""
    __tablename__ = "ai_answers"
    key: Mapped[str] = mapped_column(String(300), primary_key=True)
    task: Mapped[str] = mapped_column(String(16), index=True)           # goal | steps | summary | parse
    model: Mapped[str] = mapped_column(String(120))
    answer: Mapped[dict] = mapped_column(JSON)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)
