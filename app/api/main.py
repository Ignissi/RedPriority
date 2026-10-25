"""RedPriority API — the client's cabinet, the bank's conveyor, the RedEngine and the models behind it.

Swagger: /docs · OpenAPI: /openapi.json · the screen: /"""
from __future__ import annotations

import re
from contextlib import asynccontextmanager
from collections import Counter
from pathlib import Path

from fastapi import Depends, FastAPI, HTTPException
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from sqlalchemy import select, text
from sqlalchemy.orm import Session

from .. import llm, settings
from ..conveyor import companies as C
from ..conveyor import service as svc
from ..conveyor.seed import seed
from ..conveyor.states import STATUS
from ..db.models import Application, Company, User
from ..db.session import SessionLocal, get_db, init_db
from ..engine.goal_nb import PROP, classify
from ..ml.runtime import scorer
from . import schemas as S
from .security import check_password, client_principal, hash_password, make_token, staff_principal

TAGS = [{"name": "client", "description": "Кабинет предпринимателя: цель → путь RedPriority → шаги → подписание"},
        {"name": "bank", "description": "Конвейер банка: очередь, ручная проверка, документы, выдача"},
        {"name": "engine", "description": "RedEngine и модели: свойства цели, скоринг, шесть ходов"},
        {"name": "mocks", "description": "Симуляторы внешних источников: ЕГРЮЛ, БКИ, ФНС"},
        {"name": "auth", "description": "Демо-вход: клиент по ИНН, сотрудник по логину"}]
STAFF = [("manager", "Мария Соколова", "manager"), ("risk", "Игорь Белов", "underwriter")]


@asynccontextmanager
async def lifespan(_app):
    startup()
    yield


def startup():
    init_db()
    with SessionLocal() as db:
        for login, name, role in STAFF:
            if not db.scalar(select(User).where(User.login == login)):
                db.add(User(login=login, name=name, role=role, password_hash=hash_password("demo123")))
        for inn in list(C.DEMO) + list(C.SPECIAL):
            svc.ensure_company(db, inn)
        db.commit()
    scorer()   # load the models once
    seed()


app = FastAPI(title="RedPriority API", version="1.0.0", openapi_tags=TAGS, lifespan=lifespan,
              description="Умный кредитный кабинет предпринимателя. Все данные синтетические, внешние сервисы — симуляторы.")
app.add_middleware(GZipMiddleware, minimum_size=1000)


# ------------------------------------------------------------------ service
@app.get("/health", tags=["engine"])
def health(db: Session = Depends(get_db)):
    db.execute(text("select 1"))
    return {"status": "ok", "db": settings.DATABASE_URL.split(":")[0], "model_version": scorer().version}


@app.get("/api/ml/metrics", tags=["engine"])
def ml_metrics():
    return scorer().metrics


# ------------------------------------------------------------------ auth
@app.post("/api/auth/client", tags=["auth"])
def auth_client(body: S.ClientAuth, db: Session = Depends(get_db)):
    co = svc.ensure_company(db, body.inn); db.commit()
    return {"token": make_token("client", co.inn, co.name), "company": {"inn": co.inn, "name": co.name, "short": co.short, "is_client": co.is_client}}


@app.post("/api/auth/login", tags=["auth"])
def auth_login(body: S.StaffAuth, db: Session = Depends(get_db)):
    u = db.scalar(select(User).where(User.login == body.login))
    if not u or not check_password(body.password, u.password_hash):
        raise HTTPException(401, "Неверный логин или пароль")
    return {"token": make_token(u.role, u.login, u.name), "user": {"login": u.login, "name": u.name, "role": u.role}}


# ------------------------------------------------------------------ companies and mocks
@app.get("/api/companies/demo", tags=["client"])
def demo_companies():
    rows = [{"inn": inn, "name": d["name"], "demo_key": d["demo_key"], "scenario": "демо-компания"} for inn, d in C.DEMO.items()]
    rows += [{"inn": inn, "name": d["name"], "demo_key": None, "scenario": "ручная проверка (долг ФНС, просрочки)" if inn == "7700000077" else "пауза по политике (ликвидация в ЕГРЮЛ)"} for inn, d in C.SPECIAL.items()]
    return rows


@app.get("/api/companies/{inn}", tags=["client"])
def company(inn: str):
    if not C.valid_inn(inn):
        raise HTTPException(422, "ИНН — 10 цифр для ООО или 12 для ИП")
    p = C.company_profile(inn); e = C.egrul(inn)
    return {"inn": inn, "name": p["name"], "short": p["short"], "legal_form": p["legal_form"], "okved": e["okved"], "okved_key": p["okved"],
            "okved_title": e["okved_title"], "egrul_status": e["status_title"], "egrul_active": e["status"] == "active", "is_client": p["is_client"],
            "tenure_months": p["tenure_months"], "age_months": p["age_months"], "revenue_month": p["revenue_month"], "demo_key": p["demo_key"]}


@app.get("/api/companies/{inn}/steps", tags=["engine"])
def company_steps(inn: str):
    """M2 for one company: success probability and duration (median, 80% conformal interval) of every route step.
    The screen's RedEngine takes these numbers instead of the product table — the server's RedEngine takes the same."""
    if not C.valid_inn(inn):
        raise HTTPException(422, "ИНН — 10 цифр для ООО или 12 для ИП")
    sc = svc.score(inn, {"type": "equipment", "what": "", "amount": 1e6, "deadline": 45})
    return {"inn": inn, "steps": sc["steps"], "model_version": sc["model_version"]}


@app.get("/api/mocks/egrul/{inn}", tags=["mocks"])
def mock_egrul(inn: str): return C.egrul(inn)


@app.get("/api/mocks/bki/{inn}", tags=["mocks"])
def mock_bki(inn: str): return C.bki(inn)


@app.get("/api/mocks/fns/{inn}", tags=["mocks"])
def mock_fns(inn: str): return C.fns(inn)


# ------------------------------------------------------------------ engine
@app.post("/api/goal/parse", tags=["engine"])
def goal_parse(body: S.ParseIn):
    """Six properties of a goal (naive Bayes on the client's words). With OLLAMA_URL set, a free-text goal is first parsed
    by an open-weights LLM into type, amount and deadline — the properties still come from the model, never from the LLM."""
    parsed = {}
    if body.text:
        parsed = _llm_parse(body.text) or _rule_parse(body.text)
    t = parsed.get("type") or body.type; what = parsed.get("what") or body.what
    nb = classify(t, body.why, what)
    return {"parsed": parsed, "type": t, "what": what,
            "props": {p["k"]: {"value": nb[p["k"]]["v"], "p": round(nb[p["k"]]["p"], 3), "title": p["n"]} for p in PROP}}


def _rule_parse(t: str) -> dict:
    s = t.lower()
    m = re.search(r"(\d+[.,]?\d*)\s*(млн|миллион|тыс|т\.)?", s)
    amount = None
    if m:
        v = float(m.group(1).replace(",", ".")); u = m.group(2) or ""
        amount = v * (1e6 if u.startswith("млн") or u.startswith("милл") else 1e3 if u.startswith("т") else 1)
    typ = ("tender" if re.search(r"тендер|контракт|гаранти", s) else "gap" if re.search(r"зарплат|налог|разрыв|аренд", s)
           else "working" if re.search(r"товар|сырь|сезон|закупк|партия|плит", s) else "expand" if re.search(r"точк|ремонт|помещен|филиал|магазин", s) else "equipment")
    return {"type": typ, "amount": amount, "what": t.strip()[:60], "engine": "rules"}


def _llm_parse(t: str) -> dict | None:
    d = llm.parse_goal(t)
    if not isinstance(d, dict) or d.get("type") not in ("equipment", "working", "expand", "tender", "gap"):
        return None
    return {"type": d["type"], "what": llm.words_only(d.get("what"), 40) or t.strip()[:40], "amount": d.get("amount") if isinstance(d.get("amount"), (int, float)) else None,
            "deadline_days": d.get("deadline_days") if isinstance(d.get("deadline_days"), (int, float)) else None, "engine": settings.OLLAMA_MODEL}


@app.post("/api/stations", tags=["engine"])
def api_stations(body: S.StationsIn):
    """The transfer stations for a company and a goal: the hand-written ones for a demo goal, the template — worded by the
    open-weights language model when OLLAMA_URL is set — for a goal in the client's own words. Words only: the numbers of
    every station come from the same template in both engines."""
    if not C.valid_inn(body.inn):
        raise HTTPException(422, "ИНН — 10 цифр для ООО или 12 для ИП")
    return svc.stations(body.inn, body.model_dump())


@app.post("/api/score", tags=["engine"])
def api_score(body: S.ScoreIn, p: dict = Depends(client_principal)):
    _own(p, body.inn)
    return svc.score(body.inn, body.goal.model_dump())


@app.post("/api/plan", tags=["engine"])
def api_plan(body: S.PlanIn, p: dict = Depends(client_principal)):
    """RedEngine: the RedPriority path and the verdict of each of the six moves, on the trained step models."""
    _own(p, body.inn)
    g = body.goal.model_dump()
    ml = svc.score(body.inn, g) if body.use_ml else None
    d = svc.plan(body.inn, g, body.state.model_dump(), ml, body.stmt, body.client)
    return {"decision": d, "ml": ml}


def _own(p: dict, inn: str):
    if p["sub"] != inn:
        raise HTTPException(403, "Токен выдан другой компании")


# ------------------------------------------------------------------ client: applications
def _app_for_client(db: Session, app_id: int, p: dict) -> Application:
    app = db.get(Application, app_id)
    if not app or app.company.inn != p["sub"]:
        raise HTTPException(404, "Заявка не найдена")
    return app


@app.post("/api/applications", tags=["client"], status_code=201)
def create_app(body: S.CreateApp, db: Session = Depends(get_db), p: dict = Depends(client_principal)):
    app = svc.create(db, p["sub"], body.goal.model_dump(), "client"); db.commit()
    return svc.view(app)


@app.get("/api/applications", tags=["client"])
def my_apps(db: Session = Depends(get_db), p: dict = Depends(client_principal)):
    co = db.scalar(select(Company).where(Company.inn == p["sub"]))
    rows = db.scalars(select(Application).where(Application.company_id == co.id).order_by(Application.id.desc())).all() if co else []
    return [{"id": a.id, "number": a.number, "status": a.status, "status_title": STATUS[a.status][1], "goal": a.goal} for a in rows]


@app.get("/api/applications/{app_id}", tags=["client"])
def get_app(app_id: int, db: Session = Depends(get_db), p: dict = Depends(client_principal)):
    return svc.view(_app_for_client(db, app_id, p))


@app.put("/api/applications/{app_id}/goal", tags=["client"])
def put_goal(app_id: int, body: S.CreateApp, db: Session = Depends(get_db), p: dict = Depends(client_principal)):
    app = svc.update_goal(db, _app_for_client(db, app_id, p), body.goal.model_dump(), "client"); db.commit()
    return svc.view(app)


@app.post("/api/applications/{app_id}/submit", tags=["client"])
def submit_app(app_id: int, body: S.SubmitIn, db: Session = Depends(get_db), p: dict = Depends(client_principal)):
    app = svc.submit(db, _app_for_client(db, app_id, p), body.state.model_dump(), body.route_key, "client", body.stmt, body.client); db.commit()
    return svc.view(app)


@app.post("/api/applications/{app_id}/steps/{step_id}/complete", tags=["client"])
def complete_step(app_id: int, step_id: str, db: Session = Depends(get_db), p: dict = Depends(client_principal)):
    app = _app_for_client(db, app_id, p); svc.complete_step(db, app, step_id, "client"); db.commit()
    return svc.view(app)


@app.post("/api/applications/{app_id}/info", tags=["client"])
def provide_info(app_id: int, body: S.InfoIn, db: Session = Depends(get_db), p: dict = Depends(client_principal)):
    app = svc.provide_info(db, _app_for_client(db, app_id, p), body.text, "client"); db.commit()
    return svc.view(app)


@app.post("/api/applications/{app_id}/withdraw", tags=["client"])
def withdraw_app(app_id: int, db: Session = Depends(get_db), p: dict = Depends(client_principal)):
    app = svc.withdraw(db, _app_for_client(db, app_id, p), "client"); db.commit()
    return svc.view(app)


@app.post("/api/applications/{app_id}/sign", tags=["client"])
def sign_app(app_id: int, db: Session = Depends(get_db), p: dict = Depends(client_principal)):
    app = svc.sign(db, _app_for_client(db, app_id, p), "client"); db.commit()
    return svc.view(app)


# ------------------------------------------------------------------ bank: the conveyor
@app.get("/api/bank/applications", tags=["bank"])
def bank_list(status: str | None = None, db: Session = Depends(get_db), p: dict = Depends(staff_principal)):
    q = select(Application).order_by(Application.updated_at.desc())
    if status:
        q = q.where(Application.status == status)
    rows = db.scalars(q.limit(200)).all()
    return [{"id": a.id, "number": a.number, "status": a.status, "status_title": STATUS[a.status][0], "company": a.company.name, "inn": a.company.inn,
             "goal": a.goal, "red_op": a.red_op, "pd": a.pd, "assignee": a.assignee, "version": a.version,
             "steps_done": sum(s.status == "verified" for s in a.steps), "steps": len(a.steps), "waiting_review": sum(s.status == "submitted" for s in a.steps),
             "updated_at": a.updated_at.isoformat() if a.updated_at else None} for a in rows]


@app.get("/api/bank/applications/{app_id}", tags=["bank"])
def bank_get(app_id: int, db: Session = Depends(get_db), p: dict = Depends(staff_principal)):
    app = db.get(Application, app_id)
    if not app:
        raise HTTPException(404, "Заявка не найдена")
    return svc.view(app, "bank")


@app.post("/api/bank/applications/{app_id}/actions", tags=["bank"])
def bank_action(app_id: int, body: S.ActionIn, db: Session = Depends(get_db), p: dict = Depends(staff_principal)):
    app = db.get(Application, app_id)
    if not app:
        raise HTTPException(404, "Заявка не найдена")
    if body.version is not None and body.version != app.version:
        raise HTTPException(409, "Заявка изменилась — обновите карточку")
    svc.manager_action(db, app, body.action, body.comment, f"{p['sub']} ({p['name']})"); db.commit()
    return svc.view(app, "bank")


@app.post("/api/bank/applications/{app_id}/steps/{step_id}/verify", tags=["bank"])
def bank_verify(app_id: int, step_id: str, db: Session = Depends(get_db), p: dict = Depends(staff_principal)):
    app = db.get(Application, app_id)
    if not app:
        raise HTTPException(404, "Заявка не найдена")
    svc.verify_step(db, app, step_id, f"{p['sub']} ({p['name']})"); db.commit()
    return svc.view(app, "bank")


@app.get("/api/bank/summary", tags=["bank"])
def bank_summary(db: Session = Depends(get_db), p: dict = Depends(staff_principal)):
    """Counts by status and the forward book: what the paths in progress will become, by week of the expected issue."""
    rows = db.scalars(select(Application)).all()
    by = Counter(a.status for a in rows)
    book: dict[int, float] = {}
    for a in rows:
        if a.status in ("approved", "route_offered", "in_progress", "conditions_confirmed", "manual_review") and a.decision and a.decision.get("red"):
            wk = int((a.decision["red"]["days"]) // 7)
            book[wk] = book.get(wk, 0) + a.goal["amount"]
    return {"by_status": {k: {"count": v, "title": STATUS[k][0]} for k, v in by.items()}, "forward_book_by_week": dict(sorted(book.items())),
            "total": len(rows)}


# ------------------------------------------------------------------ the screen
FRONT = settings.FRONTEND
if FRONT.exists():
    app.mount("/assets", StaticFiles(directory=FRONT / "assets", check_dir=False), name="assets")

    @app.get("/", include_in_schema=False)
    def index():
        return FileResponse(FRONT / "index.html")


# ------------------------------------------------------------------ Swagger: human titles
SUMMARY = {
    "health": "Живость сервиса, база, версия моделей", "ml_metrics": "Метрики моделей на отложенном периоде",
    "auth_client": "Вход клиента по ИНН (демо)", "auth_login": "Вход сотрудника банка",
    "demo_companies": "Демо-компании и тестовые ИНН", "company": "Компания по ИНН (ЕГРЮЛ-симулятор + профиль)",
    "company_steps": "M2: шансы и сроки каждого шага маршрута для компании",
    "mock_egrul": "Симулятор ЕГРЮЛ/ЕГРИП", "mock_bki": "Симулятор бюро кредитных историй", "mock_fns": "Симулятор ФНС «Прозрачный бизнес»",
    "goal_parse": "Шесть свойств цели (наивный Байес; свободный текст — LLM с открытыми весами)",
    "api_stations": "Пересадки для компании и цели: таблица, шаблон или формулировки LLM (только слова)",
    "api_score": "Скоринг: PD, одобрение напрямую, SHAP, шаги", "api_plan": "RedEngine: путь RedPriority и вердикт шести ходов",
    "my_apps": "Мои заявки", "create_app": "Создать заявку (черновик цели)", "get_app": "Заявка глазами клиента",
    "put_goal": "Изменить цель в черновике", "submit_app": "Подать: сервер пересчитывает и фиксирует путь, запускает конвейер",
    "complete_step": "Шаг маршрута выполнен", "provide_info": "Ответ на запрос банка", "withdraw_app": "Отозвать заявку",
    "sign_app": "Подписать (до подтверждения условий — подпись заранее)",
    "bank_list": "Очередь конвейера", "bank_get": "Карточка заявки: проверки, скоринг, RedEngine, журнал",
    "bank_action": "Решение сотрудника: взять, одобрить, запросить данные, остановить", "bank_verify": "Подтвердить документы шага",
    "bank_summary": "Сводка: статусы и будущие выдачи по неделям",
}
for _r in app.routes:
    if getattr(_r, "endpoint", None) is not None and _r.endpoint.__name__ in SUMMARY:
        _r.summary = SUMMARY[_r.endpoint.__name__]
