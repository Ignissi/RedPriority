from __future__ import annotations

from contextlib import contextmanager

from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

from .. import settings
from .models import AIAnswer, Base

engine = create_engine(settings.DATABASE_URL, pool_pre_ping=True,
                       connect_args={"check_same_thread": False} if settings.DATABASE_URL.startswith("sqlite") else {})
SessionLocal = sessionmaker(engine, expire_on_commit=False)


def init_db():
    Base.metadata.create_all(engine)


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


@contextmanager
def session() -> Session:
    db = SessionLocal()
    try:
        yield db
        db.commit()
    except Exception:
        db.rollback(); raise
    finally:
        db.close()


class AIStore:
    """The language model's answers in the database (app.llm.STORE)."""
    def get(self, key: str):
        with SessionLocal() as db:
            r = db.get(AIAnswer, key)
            return r.answer if r else None

    def put(self, key: str, task: str, model: str, answer: dict):
        with session() as db:
            db.merge(AIAnswer(key=key, task=task, model=model, answer=answer))
