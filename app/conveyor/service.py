"""The credit conveyor: from a goal to the money.

client:  goal (draft) → submit the RedPriority path → steps → sign
system:  completeness → enrichment (ЕГРЮЛ, БКИ, ФНС) → scoring (PD, approval) → credit decision
bank:    manual review (approve the path / request data / stop by policy) → verify documents → disbursement

Scoring and the credit decision are different things (the case insists): the PD model gives the risk; the decision adds
the product, the sum, the external checks and the bank's rules — and it is not binary: the usual non-direct answer is a
RedPriority path, a review by a person, a request for data, or a pause by policy with the condition that lifts it."""
from __future__ import annotations

import threading
import time
import uuid

from fastapi import HTTPException
from sqlalchemy import select
from sqlalchemy.orm import Session

from .. import settings
from ..db.models import Application, Check, Company, Event, RouteStep
from ..db.session import session
from .. import llm
from ..engine.goal_nb import GoalNotUnderstood, T, demo_label
from ..engine.redengine import Company as ECompany, Goal as EGoal, RedEngine, State as EState
from ..ml.runtime import scorer
from . import companies as C
from .states import STATUS, TRANSIENT, note, transition

STEP_TITLE = {"acc": "Открыть счёт в Альфе", "od": "Подключить овердрафт", "fk": "Факторинг дебиторки", "ls": "Оформить лизинг",
              "gr": "Поручительство собственника", "ob": "Перевести обороты в Альфу", "cr": "Получить кредит", "zl": "Оформить залог помещения",
              "gg": "Гарантия Корпорации МСП", "c1": "Экспресс-кредит", "pm": "Два платежа в срок", "c2": "Докредитование",
              "bg": "Банковская гарантия под контракт", "ord": "Подтвердить спрос"}
NEEDS_REVIEW = {"fk", "ls", "gr", "zl", "ord", "cr", "c2"}       # documents a person looks at; the rest the bank already sees


# ------------------------------------------------------------------ companies, scoring, RedEngine
def ensure_company(db: Session, inn: str) -> Company:
    if not C.valid_inn(inn):
        raise HTTPException(422, "ИНН — 10 цифр для ООО или 12 для ИП")
    co = db.scalar(select(Company).where(Company.inn == inn))
    if co:
        return co
    p = C.company_profile(inn)
    co = Company(inn=inn, name=p["name"], short=p["short"], demo_key=p["demo_key"], legal_form=p["legal_form"], okved=p["okved"],
                 region=p["region"], is_client=p["is_client"], tenure_months=p["tenure_months"], revenue_month=p["revenue_month"], profile=p)
    db.add(co); db.flush()
    return co


def norm_goal(g: dict) -> dict:
    return {"type": g["type"], "what": (g.get("what") or "").strip()[:60], "amount": float(g["amount"]), "deadline": int(g.get("deadline", 45)),
            "maxPay": float(g["maxPay"]) if g.get("maxPay") else None, "noCol": bool(g.get("noCol")), "noLease": bool(g.get("noLease")),
            "why": g.get("why") or None, "over": g.get("over") or {}, "newDir": bool(g.get("newDir")), "confirm": bool(g.get("confirm"))}


def score(inn: str, goal: dict, checks: dict | None = None) -> dict:
    if demo_label(goal["type"], goal.get("what", "")) is None:
        goal = semantic_goal(goal, goal_reading(inn, norm_goal(goal)))
    return scorer().score(C.ml_company(inn, checks), goal)


_bundles: dict[str, dict] = {}
_blk = threading.Lock()


def forget_model(inn: str) -> None:
    """A business re-described under the same INN: its models are computed again."""
    with _blk:
        _bundles.pop(inn, None)


def model(inn: str) -> dict:
    """Everything RedEngine needs from the models for one company (M2 steps, M1 as a formula, M3 curves and peers) — the same
    object the browser gets from /api/companies/{inn}/model, so both engines compute on the same numbers."""
    with _blk:
        b = _bundles.get(inn)
    if b is None:
        b = scorer().bundle(C.ml_company(inn))
        with _blk:
            if len(_bundles) > 256:
                _bundles.clear()
            _bundles[inn] = b
    return b


# ------------------------------------------------------------------ the language model: words for this company and goal
def ai_company(inn: str) -> dict:
    p = C.company_profile(inn)
    return {"inn": inn, "name": p["name"], "okved": p["okved"], "okved_title": p.get("okved_title") or C.OKVED_TITLE.get(p["okved"], p["okved"])}


def ai_goal(inn: str, goal: dict) -> dict:
    g = norm_goal(goal)
    return llm.understand_goal(ai_company(inn), g, confirm=g["confirm"])


def goal_reading(inn: str, g: dict) -> dict:
    """The reading the screen used: by the client's words alone, or — when the client insisted on the tile — under that tile."""
    key_tile = "confirm:" + g["type"] if g.get("confirm") else "-"
    a = llm.cached("goal", inn, key_tile, g["what"])
    if a is None:
        return llm.understand_goal(ai_company(inn), g, confirm=bool(g.get("confirm")))
    return dict(a, fits=a.get("type_hint") == g["type"]) if a.get("state") == "ok" else a


def ai_steps(inn: str, goal: dict) -> dict:
    g = norm_goal(goal)
    return llm.candidate_steps(ai_company(inn), g, goal_reading(inn, g))


def semantic_goal(g: dict, reading: dict | None) -> dict:
    """Keep the selected tile in the draft, but compute on the actual interpreted category."""
    if reading and reading.get("state") == "ok" and reading.get("valid") and reading.get("type_hint") in llm.TYPES:
        return dict(g, type=reading["type_hint"])
    return g


def _ai_used(inn: str, g: dict, ai: dict | None) -> dict:
    """The language model's answers the screen used for this goal — the server takes the same ones (cache first)."""
    out = {"goal": None, "steps": None}
    ai = ai or {}
    if ai.get("goal") or demo_label(g["type"], g["what"]) is None:   # a goal in the client's own words is always read by the model
        a = goal_reading(inn, g)
        out["goal"] = a if a.get("state") == "ok" else None
    if ai.get("steps"):
        a = llm.candidate_steps(ai_company(inn), g, out["goal"] or goal_reading(inn, g))
        out["steps"] = a if a.get("state") == "ok" else None
    return out


def _engine(inn: str, g: dict, st: dict, ml: dict | None, stmt: bool, client: bool | None, used: dict | None = None) -> RedEngine:
    p = C.company_profile(inn)
    is_client = client if (client is not None and (p["demo_key"] or p.get("custom"))) else p["is_client"]
    used = used or {}
    category = semantic_goal(g, used.get("goal"))["type"]
    return RedEngine(ECompany(p["demo_key"] or inn, p["revenue_month"], p["tenure_months"], is_client, stmt and not is_client, p["no_fk"]),
                     EGoal(g["type"], g["what"], g["amount"], g["deadline"], g["maxPay"], g["noCol"], g["noLease"], g["why"], g["over"]),
                     EState(prio=st.get("prio", "balance"), pin=st.get("pin"), xi=int(st.get("xi") or 0), op=st.get("op"),
                            refused=bool(st.get("refused")), gain=st.get("gain")),
                     ml or model(inn),
                     (used.get("steps") or {}).get("rows"), (used.get("goal") or {}).get("props"), semantic_type=category)


def plan(inn: str, goal: dict, state: dict | None = None, ml: dict | None = None, stmt: bool = False, client: bool | None = None) -> dict:
    """RedEngine on the server. `client` mirrors the screen's «Я клиент / Пока не клиент» switch and is honoured only for the
    demo businesses; for any other INN the bank's own records decide. state['ai'] says which of the language model's answers
    the screen used ({'goal': bool, 'steps': bool}); the server reads the same answers from its store."""
    g, state = norm_goal(goal), state or {}
    used = _ai_used(inn, g, state.get("ai"))
    if not used["goal"] and demo_label(g["type"], g["what"]) is None:
        raise HTTPException(503, "Языковая модель ещё не прочитала цель — уточнение свойств не заменяет проверку цели")
    if used["goal"] and used["goal"].get("valid") is False and not demo_label(g["type"], g["what"]):
        raise HTTPException(422, "ИИ не понял цель: " + (used["goal"].get("clarify") or "напишите, что покупаете и для чего"))
    if used["goal"] and used["goal"].get("related") is False and not g["newDir"] and not demo_label(g["type"], g["what"]):
        raise HTTPException(422, "Новое направление: " + (used["goal"].get("clarify") or "это не про нынешний бизнес") + " Подтвердите его на экране (newDir).")
    try:
        eng = _engine(inn, g, state, ml, stmt, client, used)
    except GoalNotUnderstood:
        raise HTTPException(503, "Языковая модель ещё не прочитала цель — без неё RedEngine не строит путь для цели своими словами")
    out = eng.plan()
    out["goal_type"] = eng.semantic_type
    out["props"] = dict(eng.gp)
    out["ai"] = {"goal": None if not used["goal"] else {k: used["goal"].get(k) for k in ("model", "version", "at", "props", "type_hint", "reading", "valid", "related", "fits", "confirmed", "category", "reasons", "clarify")},
                 "steps": None if not used["steps"] else {k: used["steps"].get(k) for k in ("model", "version", "at", "rows", "next")},
                 "words": eng.station_words()[0]}
    return out


def step_title(sid: str, d: dict, goal: dict) -> str:
    x, sp = d.get("xfer"), d.get("split")
    amt = lambda v: f"{v / 1e6:.1f}".replace(".", ",").replace(",0", "") + " млн ₽"
    if x and sid == "c1": return f"Пересадка: {x['what']}"
    if x and sid == "pm": return "Выручка растёт — три месяца оборотов в Альфе"
    if x and sid == "c2": return f"{'Лизинг' if d['props'].get('form') == 'asset' and d['props'].get('pledge') == 'self' else 'Гарантия' if d['props'].get('form') == 'guar' else 'Кредит'} {amt(goal['amount'])} на цель"
    if sp and sp.get("kind") == "cycle" and sid == "cr": return f"Открыть возобновляемую линию {amt(sp['L'])}"
    if sid == "cr" and sp: return f"Получить кредит {amt(sp['now'])}"
    return STEP_TITLE[sid]


# ------------------------------------------------------------------ applications
def create(db: Session, inn: str, goal: dict, actor: str) -> Application:
    co = ensure_company(db, inn); g = norm_goal(goal)
    app = Application(number="RP-" + uuid.uuid4().hex[:12], company_id=co.id, status="draft", goal=g, props=plan(inn, g)["props"])
    app.events.append(Event(actor=actor, kind="created", to_status="draft", message=f"Цель: {g['what'] or g['type']}, {g['amount']:,.0f} ₽".replace(",", " ")))
    db.add(app); db.flush()
    app.number = f"RP-{app.id:06d}"      # the number follows the id: no race between two clients on Postgres
    db.flush()
    return app


def update_goal(db: Session, app: Application, goal: dict, actor: str) -> Application:
    if app.status != "draft":
        raise HTTPException(409, "Цель меняется только в черновике — для новой цели создайте новую заявку")
    app.goal = norm_goal(goal); app.props = plan(app.company.inn, app.goal)["props"]; app.version += 1
    note(app, actor, "goal", "Цель изменена")
    return app


def submit(db: Session, app: Application, state: dict, client_key: str | None, actor: str, stmt: bool = False, client: bool | None = None,
           run: bool = True) -> Application:
    """The client takes the RedPriority path. The server recomputes it — it is the authority — and fixes the route."""
    if app.status != "draft":
        raise HTTPException(409, "Заявка уже подана")
    inn = app.company.inn
    sc = score(inn, app.goal)
    d = plan(inn, app.goal, state, None, stmt, client)
    if not d["red"]:
        raise HTTPException(422, "RedEngine не нашёл пути — измените сумму или срок")
    app.engine_state = {k: state.get(k) for k in ("prio", "op", "xi", "pin", "refused", "gain", "ai")} | {"stmt": stmt, "client": client}
    app.decision = d; app.route_key = d["red"]["key"]; app.red_op = d["op"]; app.props = d["props"]
    app.scoring = sc; app.pd = sc["pd"]
    app.steps = [RouteStep(step_id=s["id"], position=i, title=step_title(s["id"], d, app.goal), needs_review=s["id"] in NEEDS_REVIEW,
                           due_day=s["t1"], p=s["p"]) for i, s in enumerate(d["red"]["steps"])]
    transition(app, "submitted", actor, f"Путь RedPriority: «{d['op']}» · {' → '.join(STEP_TITLE.get(s, s) for s in d['red']['all'])}")
    if client_key and client_key != d["red"]["key"]:
        note(app, "system", "recomputed", f"Сервер пересчитал маршрут: {client_key} → {d['red']['key']}")
    db.flush()
    if run:
        run_async(pipeline, app.id)
    return app


def run_async(fn, *a, delay: float = 0.0):
    t = threading.Timer(delay, fn, args=a); t.daemon = True; t.start()


def _pause():
    time.sleep(settings.PIPELINE_DELAY_MS / 1000)


def pipeline(app_id: int, start: str = "completeness", pause: bool = True):
    """completeness → enrichment → scoring → decision; each stage is its own transaction, so the client sees it live."""
    stages = ["completeness", "enrichment", "scoring", "decision"]
    for st in stages[stages.index(start):]:
        if pause:
            _pause()
        with session() as db:
            app = db.get(Application, app_id)
            if st == "completeness":
                missing = [k for k in ("type", "amount", "deadline") if not app.goal.get(k)]
                app.checks.append(Check(source="completeness", result="ok" if not missing else "warn", summary="Цель, сумма, срок, ИНН — заполнены" if not missing else "Не хватает: " + ", ".join(missing), payload={"missing": missing}))
                if missing:
                    transition(app, "completeness", "system"); transition(app, "info_requested", "system", "Не хватает данных о цели"); return
                transition(app, "completeness", "system")
            elif st == "enrichment":
                transition(app, "enrichment", "system")
                inn = app.company.inn
                e, b, f = C.egrul(inn), C.bki(inn), C.fns(inn)
                app.checks.append(Check(source="egrul", result="ok" if e["status"] == "active" else "stop", summary=f"{e['status_title']} · ОКВЭД {e['okved']} · {e['registered_months_ago']} мес.", payload=e))
                app.checks.append(Check(source="bki", result="ok" if b["overdue_90d"] < 2 else "warn", summary=f"Балл {b['score']} · просрочек за 90 дней: {b['overdue_90d']}", payload=b))
                app.checks.append(Check(source="fns", result="warn" if f["tax_debt"] else "ok", summary=("Долг по налогам " + f"{f['tax_debt_rub']:,} ₽".replace(",", " ")) if f["tax_debt"] else "Долгов по налогам нет", payload=f))
            elif st == "scoring":
                if app.status != "scoring":
                    transition(app, "scoring", "system")
                ch = {c.source: c.payload for c in app.checks}
                sc = score(app.company.inn, app.goal, ch)
                app.scoring = sc; app.pd = sc["pd"]
                note(app, "system", "scored", f"PD {sc['pd'] * 100:.1f}% (класс {sc['pd_band']}) · шанс одобрения напрямую {sc['approval'] * 100:.0f}% · модель {sc['model_version']}")
            else:
                transition(app, "decision", "system")
                decide(app)
    run_async(summarize, app_id)


def summarize(app_id: int):
    """The language model writes the bank's card summary in words; the facts it gets are statuses and step names, no numbers."""
    with session() as db:
        app = db.get(Application, app_id)
        if not app or not app.decision:
            return
        res = {c.source: c.result for c in app.checks}
        card = {"inn": app.company.inn, "type": app.goal["type"], "what": app.goal.get("what") or "", "company": app.company.name,
                "route": " → ".join(STEP_TITLE.get(s, s) for s in (app.decision.get("red") or {}).get("all", [])),
                "move": app.red_op or "", "stage": "этап 1 из двух" if app.decision.get("partial") else "вся цель",
                "checks": "; ".join(f"{n} — {'норма' if res.get(k) == 'ok' else 'есть замечания' if res.get(k) == 'warn' else 'стоп' if res.get(k) == 'stop' else 'нет данных'}"
                                    for k, n in (("egrul", "ЕГРЮЛ"), ("bki", "БКИ"), ("fns", "ФНС"))),
                "status": STATUS[app.status][0]}
    a = llm.manager_summary(card) if llm.configured() else {"state": "off"}
    with session() as db:
        app = db.get(Application, app_id)
        d = dict(app.decision or {}); ai = dict(d.get("ai") or {})
        ai["summary"] = {k: a.get(k) for k in ("state", "model", "summary", "check", "reason", "at") if a.get(k) is not None}
        d["ai"] = ai; app.decision = d


def decide(app: Application):
    """The credit decision: risk from scoring + external checks + the bank's rules + what RedEngine found."""
    ch = {c.source: c for c in app.checks}
    pd = app.pd or 0
    if ch.get("egrul") and ch["egrul"].result == "stop":
        transition(app, "policy_stop", "system", "ЕГРЮЛ: компания в стадии ликвидации — маршрут откроется, когда статус изменится"); return
    if pd > settings.PD_STOP:
        transition(app, "policy_stop", "system", f"PD {pd * 100:.1f}% выше предела политики {settings.PD_STOP * 100:.0f}% — пересчёт по новым данным"); return
    reasons = []
    spread = (app.scoring or {}).get("pd_spread") or 0
    if pd > settings.PD_LIMIT: reasons.append(f"PD {pd * 100:.1f}% выше аппетита {settings.PD_LIMIT * 100:.0f}%")
    elif pd + 2 * spread > settings.PD_LIMIT:   # ROAR-style: the answer must hold on every model of the ensemble, not just on the main one
        reasons.append(f"модели расходятся: PD {pd * 100:.1f}% ± {spread * 100:.1f} п.п. задевает аппетит {settings.PD_LIMIT * 100:.0f}%")
    if app.goal["amount"] > settings.MANUAL_AMOUNT: reasons.append(f"сумма больше {settings.MANUAL_AMOUNT / 1e6:.0f} млн ₽")
    if ch.get("fns") and ch["fns"].result == "warn": reasons.append("долг по налогам (ФНС)")
    if ch.get("bki") and ch["bki"].result == "warn": reasons.append("просрочки в БКИ")
    if reasons:
        transition(app, "manual_review", "system", "Нужен менеджер: " + "; ".join(reasons)); return
    if app.red_op == "direct":
        transition(app, "approved", "system", "Одобрено условно: путь RedPriority — одной суммой, шаги подтверждают условия")
    else:
        transition(app, "route_offered", "system", f"Маршрут RedPriority через ход «{app.red_op}» — условное решение на всю цель")


def complete_step(db: Session, app: Application, step_id: str, actor: str) -> RouteStep:
    if app.status not in ("approved", "route_offered", "in_progress", "manual_review", "info_requested"):
        raise HTTPException(409, f"Шаги недоступны в статусе «{STATUS[app.status][1]}»")
    st = next((s for s in app.steps if s.step_id == step_id), None)
    if not st:
        raise HTTPException(404, "Такого шага нет в маршруте")
    if st.status != "pending":
        return st
    if st.needs_review:
        st.status = "submitted"; note(app, actor, "step", f"Документы по шагу «{st.title}» отправлены в банк")
        if settings.AUTO_VERIFY_SECONDS > 0:
            run_async(auto_verify, app.id, step_id, delay=settings.AUTO_VERIFY_SECONDS)
    else:
        st.status = "verified"; st.verified_by = "system"; note(app, actor, "step", f"Шаг «{st.title}» выполнен — данные банк видит сам")
    _maybe_confirm(app)
    return st


def verify_step(db: Session, app: Application, step_id: str, actor: str) -> RouteStep:
    st = next((s for s in app.steps if s.step_id == step_id), None)
    if not st or st.status != "submitted":
        raise HTTPException(409, "Шаг не ждёт проверки")
    st.status = "verified"; st.verified_by = actor
    note(app, actor, "verify", f"Документы по шагу «{st.title}» проверены")
    _maybe_confirm(app)
    return st


def auto_verify(app_id: int, step_id: str):
    with session() as db:
        app = db.get(Application, app_id)
        st = next((s for s in app.steps if s.step_id == step_id), None)
        if st and st.status == "submitted":
            st.status = "verified"; st.verified_by = "auto"
            note(app, "system", "verify", f"Документы по шагу «{st.title}» проверены автоматически (демо-режим)")
            _maybe_confirm(app)


def _maybe_confirm(app: Application):
    if app.status in ("approved", "route_offered") and any(s.status != "pending" for s in app.steps):
        transition(app, "in_progress", "system", "Клиент идёт по шагам")
    if app.status == "in_progress" and app.steps and all(s.status == "verified" for s in app.steps):
        transition(app, "conditions_confirmed", "system", "Все шаги пройдены — условное решение стало решением")
        if app.presigned:
            transition(app, "signing", "system", "Подпись клиента уже есть — запускаем выдачу")
            run_async(_disburse, app.id, delay=1.5)


SIGNABLE = ("approved", "route_offered", "in_progress", "manual_review", "info_requested")


def sign(db: Session, app: Application, actor: str) -> Application:
    """Signing. After the conditions close it starts the disbursement; before that it is a pre-signature —
    the money goes the moment the bank confirms the last step, without a second visit."""
    if app.status == "conditions_confirmed":
        transition(app, "signing", actor, "Документы подписаны простой электронной подписью (симуляция)")
        run_async(_disburse, app.id, delay=1.5)
        return app
    if app.status in SIGNABLE:
        if not app.presigned:
            app.presigned = True; app.version += 1
            note(app, actor, "presign", "Клиент подписал предварительно — выдача начнётся, когда банк подтвердит условия")
        return app
    raise HTTPException(409, f"Подписание недоступно в статусе «{STATUS[app.status][1]}»")


def _disburse(app_id: int):
    with session() as db:
        app = db.get(Application, app_id, with_for_update=True)
        if app is not None and app.status == "signing":
            d = app.decision or {}; sp = d.get("split") or {}
            rub = lambda v: f"{v:,.0f} ₽".replace(",", " ")
            if d.get("mode") == "split" and sp.get("now"):   # a part of the goal now: the bank's own amount, the rest stays in this application
                head = {"cycle": f"Линия {rub(sp['now'])} открыта", "stage": f"Очередь 1: выдано {rub(sp['now'])}"}.get(sp.get("kind"), f"Банк выдал {rub(sp['now'])}")
                rest = sp.get("left") or 0
                msg = head + " (симуляция)" + (f" · этап 2 — {rub(rest)} рассчитан в этой же заявке" if rest > 0 else "")
            else:
                msg = f"Деньги отправлены поставщику: {rub(app.goal['amount'])} (симуляция выдачи)"
            transition(app, "disbursed", "system", msg)


def recover_signing():
    """Resume persisted simulated disbursements after a single-worker server restarts."""
    with session() as db:
        ids = list(db.scalars(select(Application.id).where(Application.status == "signing")))
    for app_id in ids:
        _disburse(app_id)


def manager_action(db: Session, app: Application, action: str, comment: str, actor: str) -> Application:
    if action == "take":
        app.assignee = actor; note(app, actor, "assign", "Заявку взял в работу"); return app
    if app.status != "manual_review" and action in ("approve", "request_info", "stop"):
        raise HTTPException(409, "Решение принимается в статусе «Ручная проверка»")
    if action == "approve":
        transition(app, "approved" if app.red_op == "direct" else "route_offered", actor, "Менеджер одобрил путь RedPriority" + (f": {comment}" if comment else ""))
        _maybe_confirm(app)          # the client may have walked the steps while the manager was looking
    elif action == "request_info":
        app.request_note = comment or "Пришлите документы, подтверждающие выручку"
        transition(app, "info_requested", actor, "Запрошены данные: " + app.request_note)
    elif action == "stop":
        transition(app, "policy_stop", actor, "Остановлено по политике" + (f": {comment}" if comment else ""))
    else:
        raise HTTPException(422, "Неизвестное действие")
    return app


def withdraw(db: Session, app: Application, actor: str) -> Application:
    """The client took another path on the screen: the old application leaves the bank's queue with a trace."""
    if app.status in TRANSIENT:
        raise HTTPException(409, "Заявка сейчас на этапе конвейера — повторите через секунду")
    transition(app, "withdrawn", actor, "Клиент выбрал другой путь — заявка отозвана")
    return app


def provide_info(db: Session, app: Application, text: str, actor: str) -> Application:
    if app.status != "info_requested":
        raise HTTPException(409, "Банк не запрашивал данных")
    note(app, actor, "info", "Клиент отправил данные: " + (text or "документы"))
    transition(app, "scoring", actor, "Данные получены — пересчитываем риск")
    app.request_note = None
    db.flush()
    run_async(pipeline, app.id, "scoring")
    return app


CLIENT_KINDS = {"created", "status", "step", "verify", "info", "presign"}


def _client_events(app: Application) -> list[dict]:
    """What the client sees of the history: the stages and their own steps — not the bank's risk numbers or notes."""
    out = []
    for e in app.events:
        if e.kind not in CLIENT_KINDS:
            continue
        msg = e.message
        if e.kind == "status":
            msg = STATUS[e.to_status][1]
            if e.to_status == "info_requested" and app.request_note:
                msg += ": " + app.request_note
            if e.to_status == "policy_stop":
                eg = next((c for c in app.checks if c.source == "egrul"), None)
                msg += (" — по ЕГРЮЛ компания в стадии ликвидации; маршрут откроется, когда статус изменится" if eg and eg.result == "stop"
                        else " — менеджер свяжется и скажет, что нужно, чтобы продолжить")
        elif e.kind == "verify":
            msg = msg.replace(" автоматически (демо-режим)", "")
        out.append({"ts": e.ts.isoformat(), "kind": e.kind, "to": e.to_status, "message": msg})
    return out


def view(app: Application, who: str = "client") -> dict:
    co = app.company
    out = {"id": app.id, "number": app.number, "status": app.status, "status_title": STATUS[app.status][1 if who == "client" else 0],
           "transient": app.status in TRANSIENT, "version": app.version, "goal": app.goal, "props": app.props, "route_key": app.route_key,
           "red_op": app.red_op, "presigned": app.presigned, "request_note": app.request_note,
           "company": {"inn": co.inn, "name": co.name, "short": co.short, "is_client": co.is_client, "okved": co.okved,
                       "okved_title": C.OKVED_TITLE.get(co.okved, co.okved), "region": co.region},
           "steps": [{"step_id": s.step_id, "title": s.title, "status": s.status, "needs_review": s.needs_review, "due_day": s.due_day, "p": s.p, "verified_by": s.verified_by} for s in app.steps],
           "events": [{"ts": e.ts.isoformat(), "actor": e.actor, "kind": e.kind, "from": e.from_status, "to": e.to_status, "message": e.message}
                      for e in app.events] if who != "client" else _client_events(app),
           "created_at": app.created_at.isoformat(), "updated_at": app.updated_at.isoformat() if app.updated_at else None}
    if who != "client":
        out |= {"pd": app.pd, "scoring": app.scoring, "decision": app.decision, "assignee": app.assignee, "engine_state": app.engine_state,
                "checks": [{"source": c.source, "result": c.result, "summary": c.summary, "payload": c.payload} for c in app.checks]}
    else:
        out["checks"] = [{"source": c.source, "result": c.result, "summary": c.summary} for c in app.checks]
    return out
