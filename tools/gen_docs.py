"""Generate the documents that must match the code: OpenAPI, the Postman collection, the state machine, the data model.

python tools/gen_docs.py   →   docs/openapi.json · docs/postman_collection.json · docs/STATE_MACHINE.md · docs/DATA_MODEL.md"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
DOCS = ROOT / "docs"

from app.api.main import app  # noqa: E402
from app.conveyor.states import EDGES, FINAL, STATUS, TRANSIENT  # noqa: E402
from app.db.models import Base  # noqa: E402

# who moves the application along each edge
ACTOR = {
    ("draft", "submitted"): "клиент: выбрал путь RedPriority",
    ("submitted", "completeness"): "система", ("completeness", "enrichment"): "система: данные полные",
    ("completeness", "info_requested"): "система: не хватает данных", ("enrichment", "scoring"): "система: ЕГРЮЛ, БКИ, ФНС",
    ("scoring", "decision"): "система: PD, одобрение", ("decision", "approved"): "решение: путь напрямую",
    ("decision", "route_offered"): "решение: маршрут RedPriority", ("decision", "manual_review"): "решение: PD > аппетита / сумма / ФНС / БКИ",
    ("decision", "policy_stop"): "решение: ЕГРЮЛ ликвидация / PD > предела",
    ("manual_review", "approved"): "менеджер: одобрил", ("manual_review", "route_offered"): "менеджер: одобрил путь",
    ("manual_review", "info_requested"): "менеджер: запросил данные", ("manual_review", "policy_stop"): "менеджер: остановил",
    ("info_requested", "scoring"): "клиент: прислал данные", ("approved", "in_progress"): "клиент: первый шаг",
    ("route_offered", "in_progress"): "клиент: первый шаг", ("in_progress", "conditions_confirmed"): "банк: все шаги подтверждены",
    ("approved", "conditions_confirmed"): "банк: шагов не осталось", ("route_offered", "conditions_confirmed"): "банк: шагов не осталось",
    ("conditions_confirmed", "signing"): "клиент: подпись (или подпись заранее)", ("signing", "disbursed"): "система: выдача (симуляция)",
}


def openapi():
    spec = app.openapi()
    (DOCS / "openapi.json").write_text(json.dumps(spec, ensure_ascii=False, indent=2), encoding="utf-8")
    return spec


def postman():
    def req(name, method, path, body=None, auth=None, tests=None, desc=""):
        r = {"name": name, "request": {"method": method, "header": [], "url": {"raw": "{{base}}" + path, "host": ["{{base}}"], "path": [p for p in path.strip("/").split("/")]}, "description": desc}}
        if body is not None:
            r["request"]["header"].append({"key": "Content-Type", "value": "application/json"})
            r["request"]["body"] = {"mode": "raw", "raw": json.dumps(body, ensure_ascii=False, indent=2)}
        if auth:
            r["request"]["auth"] = {"type": "bearer", "bearer": [{"key": "token", "value": "{{" + auth + "}}", "type": "string"}]}
        if tests:
            r["event"] = [{"listen": "test", "script": {"type": "text/javascript", "exec": tests}}]
        return r
    ok = ["pm.test('2xx', () => pm.expect(pm.response.code).to.be.below(300));"]
    # the conveyor runs in the background: repeat the request until it settles (Runner and newman follow setNextRequest)
    wait = ["const a = pm.response.json(), n = +(pm.collectionVariables.get('tries') || 0);",
            "if (a.transient && n < 30) { pm.collectionVariables.set('tries', n + 1); setTimeout(() => {}, 500); postman.setNextRequest(pm.info.requestName); }",
            "else { pm.collectionVariables.set('tries', 0); pm.test('конвейер дошёл до решения', () => pm.expect(a.transient).to.eql(false)); }"]
    goal = {"type": "equipment", "what": "Станок ЧПУ", "amount": 8000000, "deadline": 45}
    col = {
        "info": {"name": "RedPriority API", "schema": "https://schema.getpostman.com/json/collection/v2.1.0/collection.json",
                 "description": "Сквозной сценарий: клиент → конвейер → сотрудник банка → выдача. Запускать по порядку (Runner). base = http://localhost:8010"},
        "variable": [{"key": "base", "value": "http://localhost:8010"}, {"key": "inn", "value": "7700000007"}, {"key": "inn_review", "value": "7700000077"},
                     {"key": "client_token", "value": ""}, {"key": "review_token", "value": ""}, {"key": "staff_token", "value": ""},
                     {"key": "app_id", "value": ""}, {"key": "step_id", "value": ""}, {"key": "tries", "value": "0"}, {"key": "review_id", "value": ""}, {"key": "version", "value": ""}],
        "item": [
            {"name": "0. Сервис", "item": [
                req("Health", "GET", "/health", tests=ok),
                req("Метрики моделей", "GET", "/api/ml/metrics", tests=ok),
                req("Демо-компании и тестовые ИНН", "GET", "/api/companies/demo", tests=ok)]},
            {"name": "1. Клиент: путь к деньгам", "item": [
                req("Вход клиента по ИНН", "POST", "/api/auth/client", {"inn": "{{inn}}"}, tests=ok + ["pm.collectionVariables.set('client_token', pm.response.json().token);"]),
                req("Цель свободным текстом — читает ИИ (без модели 503, правил-заменителей нет)", "POST", "/api/goal/parse", {"text": "Нужны плита и фурнитура на сезон, 3 млн, через полтора месяца"}, tests=ok),
                req("Свой бизнес: ИИ относит бизнес к отрасли моделей, сервер даёт ИНН 98… и свои модели", "POST", "/api/companies/custom", {"about": "Ресторан грузинской кухни", "revenue_month": 2500000}, tests=ok),
                req("Шаги маршрута: шансы и сроки M2", "GET", "/api/companies/{{inn}}/steps", tests=ok),
                req("Модели компании для RedEngine: M2 · M1 формулой · M3 · M0 на сетке", "GET", "/api/companies/{{inn}}/model", tests=ok),
                req("ИИ на стенде?", "GET", "/api/ai/status", tests=ok),
                req("ИИ понимает цель (свойства и плитка — словами; state: ok · down · loading · error)", "POST", "/api/ai/goal", {"inn": "{{inn}}", "type": "equipment", "what": "Маникюрный стол"}, tests=ok),
                req("ИИ называет шаги пересадки и следующие цели (без чисел)", "POST", "/api/ai/steps", {"inn": "{{inn}}", "type": "equipment", "what": "Маникюрный стол"}, tests=ok),
                req("RedEngine: путь RedPriority и шесть ходов", "POST", "/api/plan", {"inn": "{{inn}}", "goal": {"type": "working", "what": "Плита и фурнитура на сезон", "amount": 20000000, "deadline": 45}}, "client_token", ok),
                req("Создать заявку (черновик)", "POST", "/api/applications", {"goal": goal}, "client_token", ok + ["pm.collectionVariables.set('app_id', pm.response.json().id);"]),
                req("Подать: сервер пересчитывает путь", "POST", "/api/applications/{{app_id}}/submit", {"state": {"prio": "balance"}}, "client_token", ok),
                req("Статус заявки (повторять, пока идёт конвейер)", "GET", "/api/applications/{{app_id}}", auth="client_token",
                    tests=ok + wait + ["if (a.steps.length) pm.collectionVariables.set('step_id', a.steps[0].step_id);"]),
                req("Шаг выполнен", "POST", "/api/applications/{{app_id}}/steps/{{step_id}}/complete", auth="client_token", tests=ok),
                req("Подписать (заранее, если условия ещё не закрыты)", "POST", "/api/applications/{{app_id}}/sign", auth="client_token", tests=ok)]},
            {"name": "2. Банк: ручная проверка", "item": [
                req("Вход клиента «Склад-М»", "POST", "/api/auth/client", {"inn": "{{inn_review}}"}, tests=ok + ["pm.collectionVariables.set('review_token', pm.response.json().token);"]),
                req("Заявка «Склад-М»", "POST", "/api/applications", {"goal": {"type": "working", "what": "Товар на сезон", "amount": 3000000, "deadline": 45}}, "review_token",
                    ok + ["pm.collectionVariables.set('review_id', pm.response.json().id);"]),
                req("Подать", "POST", "/api/applications/{{review_id}}/submit", {}, "review_token", ok),
                req("Дождаться решения конвейера", "GET", "/api/applications/{{review_id}}", auth="review_token", tests=ok + wait),
                req("Вход сотрудника (manager / demo123)", "POST", "/api/auth/login", {"login": "manager", "password": "demo123"}, tests=ok + ["pm.collectionVariables.set('staff_token', pm.response.json().token);"]),
                req("Очередь конвейера", "GET", "/api/bank/applications", auth="staff_token", tests=ok),
                req("Карточка: проверки, PD + SHAP, ходы RedEngine", "GET", "/api/bank/applications/{{review_id}}", auth="staff_token",
                    tests=ok + ["pm.collectionVariables.set('version', pm.response.json().version);"]),
                req("Взять в работу", "POST", "/api/bank/applications/{{review_id}}/actions", {"action": "take", "version": "{{version}}"}, "staff_token",
                    ok + ["pm.collectionVariables.set('version', pm.response.json().version);"]),
                req("Запросить данные", "POST", "/api/bank/applications/{{review_id}}/actions", {"action": "request_info", "comment": "Справка ФНС об отсутствии долга", "version": "{{version}}"}, "staff_token", ok),
                req("Клиент отвечает", "POST", "/api/applications/{{review_id}}/info", {"text": "Справка приложена"}, "review_token", ok),
                req("Карточка после пересчёта", "GET", "/api/bank/applications/{{review_id}}", auth="staff_token",
                    tests=ok + wait + ["pm.collectionVariables.set('version', a.version);"]),
                req("Одобрить путь", "POST", "/api/bank/applications/{{review_id}}/actions", {"action": "approve", "version": "{{version}}"}, "staff_token", ok),
                req("Сводка: статусы и будущие выдачи по неделям", "GET", "/api/bank/summary", auth="staff_token", tests=ok)]},
            {"name": "3. Симуляторы внешних источников", "item": [
                req("ЕГРЮЛ", "GET", "/api/mocks/egrul/7700000099", tests=ok), req("БКИ", "GET", "/api/mocks/bki/7700000077", tests=ok),
                req("ФНС «Прозрачный бизнес»", "GET", "/api/mocks/fns/7700000077", tests=ok)]},
        ],
    }
    (DOCS / "postman_collection.json").write_text(json.dumps(col, ensure_ascii=False, indent=2), encoding="utf-8")


def state_machine():
    lines = ["stateDiagram-v2", "    direction LR", "    [*] --> draft"]
    for a, tos in EDGES.items():
        for b in sorted(tos):
            lab = ACTOR.get((a, b), "клиент: выбрал другой путь" if b == "withdrawn" else "")
            lines.append(f"    {a} --> {b}" + (f": {lab}" if lab else ""))
    for s in sorted(FINAL):
        lines.append(f"    {s} --> [*]")
    rows = "\n".join(f"| `{k}` | {v[0]} | {v[1]} | {'да' if k in TRANSIENT else ''} | {'да' if k in FINAL else ''} | {', '.join(f'`{x}`' for x in sorted(EDGES.get(k, ()))) or '—'} |"
                     for k, v in STATUS.items())
    md = f"""# Диаграмма состояний заявки

Генерируется из кода (`app/conveyor/states.py`) командой `make docs` — диаграмма не может разойтись с машиной состояний.
Каждый переход идёт через `transition()`: проверяет допустимость ребра, повышает `version` (оптимистическая блокировка) и пишет событие в журнал `events`.

```mermaid
{chr(10).join(lines)}
```

| Статус | Для банка | Для клиента | Конвейер идёт сам | Финал | Куда можно |
|---|---|---|---|---|---|
{rows}

**Правила решения** (`decide()` в `app/conveyor/service.py`), по порядку:

1. ЕГРЮЛ: компания в стадии ликвидации → `policy_stop` (клиент видит «Маршрут на паузе» и условие, которое её снимет).
2. PD выше предела политики `PD_STOP` (25%) → `policy_stop`.
3. PD выше аппетита `PD_LIMIT` (12%), сумма больше `MANUAL_REVIEW_AMOUNT` (10 млн ₽), долг в ФНС или 2+ просрочки в БКИ → `manual_review`.
4. Иначе: путь RedPriority — одной суммой → `approved`; через другие ходы (собрать, по оборотам, очередями, пересадка) → `route_offered`.

Скоринг и решение разделены, как требует кейс: модель даёт риск, решение добавляет внешние проверки, сумму, продукт и правила банка — и оно не бинарное.

**Шаги маршрута** (`route_steps.status`): `pending → submitted → verified`. Шаги с документами (`fk, ls, gr, zl, ord, cr, c2`) проверяет человек
(в демо — автоматически через `AUTO_VERIFY_SECONDS`), остальные банк видит сам. Когда подтверждены все — `conditions_confirmed`.
Подпись до этого момента — «подпись заранее» (`presigned`): выдача стартует сама, как только банк подтвердит последний шаг.
"""
    (DOCS / "STATE_MACHINE.md").write_text(md, encoding="utf-8")


def data_model():
    tmap = {"INTEGER": "int", "VARCHAR": "string", "TEXT": "text", "FLOAT": "float", "BOOLEAN": "bool", "DATETIME": "timestamptz", "JSON": "json"}
    out = ["erDiagram"]
    for t in Base.metadata.sorted_tables:
        out.append(f"    {t.name} {{")
        for c in t.columns:
            ty = tmap.get(type(c.type).__name__.upper(), type(c.type).__name__.lower())
            key = "PK" if c.primary_key else "FK" if c.foreign_keys else "UK" if c.unique else ""
            out.append(f"        {ty} {c.name} {key}".rstrip())
        out.append("    }")
    out += ["    companies ||--o{ applications : подаёт", "    applications ||--o{ route_steps : маршрут",
            "    applications ||--o{ checks : проверки", "    applications ||--o{ events : журнал"]
    md = f"""# Модель данных

PostgreSQL 16 в Docker (SQLite — для локального запуска без Docker). SQLAlchemy 2, схема создаётся при старте. Генерируется из `app/db/models.py` (`make docs`).

```mermaid
{chr(10).join(out)}
```

| Таблица | Что хранит |
|---|---|
| `companies` | Компания по ИНН: демо-бизнесы экрана, тестовые сценарии и любая другая валидная компания (детерминированный синтетический профиль). `profile` — весь профиль, который видят модели. |
| `applications` | Заявка: цель (`goal`), шесть свойств цели (`props`), выбор клиента на экране (`engine_state`), полный вывод RedEngine (`decision`: путь RedPriority, вердикт каждого из шести ходов), скоринг (`scoring`: PD, одобрение, SHAP, шансы и сроки шагов, версия модели), статус, `version` для оптимистической блокировки, `presigned`. |
| `route_steps` | Шаги пути RedPriority, зафиксированные сервером при подаче: срок (`due_day`), шанс шага (`p`), статус `pending → submitted → verified`, кто подтвердил. |
| `checks` | Результаты внешних проверок: ЕГРЮЛ, БКИ, ФНС, полнота — `ok / warn / stop`, полный ответ симулятора в `payload`. |
| `events` | Журнал: каждый переход статуса и каждое действие (клиент, система, сотрудник). Клиенту отдаётся отфильтрованная версия без рисковых чисел банка. |
| `users` | Сотрудники банка: `manager`, `risk` (пароль `demo123`, хранится как PBKDF2). |

**Целостность.** Номер заявки `RP-000123` выводится из первичного ключа (нет гонки двух клиентов). Шаг уникален в пределах заявки (`UNIQUE(application_id, step_id)`).
Действие сотрудника несёт `version`, которую он видел: если заявка успела измениться — `409 Conflict`, карточка обновляется.
"""
    (DOCS / "DATA_MODEL.md").write_text(md, encoding="utf-8")


if __name__ == "__main__":
    DOCS.mkdir(exist_ok=True)
    spec = openapi(); postman(); state_machine(); data_model()
    print(f"openapi: {len(spec['paths'])} paths · postman · STATE_MACHINE.md · DATA_MODEL.md")
