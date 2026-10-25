"""A living queue for the first look: a few applications at different points of the conveyor (SEED_DEMO=0 turns it off)."""
from __future__ import annotations

import os

from sqlalchemy import func, select

from ..db.models import Application
from ..db.session import session
from . import service as svc

SCENARIOS = [
    # INN, goal, how far it goes
    ("7700000007", {"type": "equipment", "what": "Станок ЧПУ", "amount": 3000000, "deadline": 38, "why": "speed"}, "disbursed"),
    ("772900000014", {"type": "expand", "what": "Вторая точка", "amount": 4000000, "deadline": 60, "maxPay": 60000, "why": "queue"}, "in_progress"),
    ("7703000011", {"type": "working", "what": "Товар на сезон", "amount": 2500000, "deadline": 45, "maxPay": 50000, "why": "season"}, "route_offered"),
    ("7700000077", {"type": "working", "what": "Товар под сезон", "amount": 3000000, "deadline": 45}, "manual_review"),
    ("7801234567", {"type": "gap", "what": "Зарплата и налоги", "amount": 600000, "deadline": 10}, "decision"),
    ("7700000099", {"type": "equipment", "what": "Ноутбуки для офиса", "amount": 800000, "deadline": 30}, "policy_stop"),
]
MANAGER = "manager (Мария Соколова)"


def seed(force: bool = False) -> int:
    if os.getenv("SEED_DEMO", "1") == "0" and not force:
        return 0
    with session() as db:
        if db.scalar(select(func.count(Application.id))):
            return 0
    n = 0
    for inn, goal, target in SCENARIOS:
        with session() as db:
            app = svc.create(db, inn, goal, "client")
            svc.submit(db, app, {"prio": "balance"}, None, "client", run=False)
            app_id = app.id
        svc.pipeline(app_id, pause=False)
        with session() as db:
            app = db.get(Application, app_id)
            if target in ("in_progress", "disbursed") and app.status in ("approved", "route_offered"):
                todo = app.steps if target == "disbursed" else app.steps[:1]
                for st in todo:
                    svc.complete_step(db, app, st.step_id, "client")
                if target == "disbursed":
                    for st in app.steps:
                        if st.status == "submitted":
                            svc.verify_step(db, app, st.step_id, MANAGER)
                    if app.status == "conditions_confirmed":
                        svc.sign(db, app, "client")
            if target == "manual_review" and app.status == "manual_review":
                svc.manager_action(db, app, "take", "", MANAGER)
        n += 1
    return n
