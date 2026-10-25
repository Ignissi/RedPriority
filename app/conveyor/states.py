"""The application's state machine. Every change goes through transition(): it checks the edge, bumps the version
(optimistic locking) and writes an event — the history is complete and ordered."""
from __future__ import annotations

from fastapi import HTTPException

from ..db.models import Application, Event

# status → (title for the bank, title for the client)
STATUS = {
    "draft": ("Черновик", "Черновик цели"),
    "submitted": ("Подана", "Заявка подана"),
    "completeness": ("Проверка полноты", "Проверяем данные"),
    "enrichment": ("Обогащение: ЕГРЮЛ, БКИ, ФНС", "Сверяем с ЕГРЮЛ, БКИ и ФНС"),
    "scoring": ("Скоринг", "Оцениваем риск"),
    "decision": ("Кредитное решение", "Готовим решение"),
    "manual_review": ("Ручная проверка", "Проверяет менеджер банка"),
    "info_requested": ("Запрошены данные", "Нужны данные"),
    "approved": ("Одобрено напрямую", "Одобрено условно"),
    "route_offered": ("Маршрут RedPriority", "Маршрут готов"),
    "in_progress": ("Маршрут в работе", "Идём по шагам"),
    "conditions_confirmed": ("Условия подтверждены", "Банк подтвердил решение"),
    "signing": ("Подписание", "Подписание"),
    "disbursed": ("Выдано", "Деньги отправлены"),
    "policy_stop": ("Остановлено по политике", "Маршрут на паузе"),
    "withdrawn": ("Отозвана клиентом", "Заявка отозвана"),
}
EDGES = {
    "draft": {"submitted", "withdrawn"},
    "submitted": {"completeness"},
    "completeness": {"enrichment", "info_requested"},
    "enrichment": {"scoring"},
    "scoring": {"decision"},
    "decision": {"approved", "route_offered", "manual_review", "policy_stop"},
    "manual_review": {"route_offered", "approved", "info_requested", "policy_stop", "withdrawn"},
    "info_requested": {"scoring", "withdrawn"},
    "approved": {"in_progress", "conditions_confirmed", "withdrawn"},
    "route_offered": {"in_progress", "conditions_confirmed", "withdrawn"},
    "in_progress": {"conditions_confirmed", "withdrawn"},
    "conditions_confirmed": {"signing", "withdrawn"},
    "signing": {"disbursed"},
    "disbursed": set(),
    "policy_stop": set(),
    "withdrawn": set(),
}
TRANSIENT = {"submitted", "completeness", "enrichment", "scoring", "decision", "signing"}
FINAL = {"disbursed", "policy_stop", "withdrawn"}


def transition(app: Application, to: str, actor: str, message: str = "") -> Event:
    if to not in EDGES.get(app.status, set()):
        raise HTTPException(409, f"Переход {app.status} → {to} не разрешён")
    ev = Event(actor=actor, kind="status", from_status=app.status, to_status=to, message=message or STATUS[to][0])
    app.events.append(ev)
    app.status = to
    app.version += 1
    return ev


def note(app: Application, actor: str, kind: str, message: str) -> None:
    app.events.append(Event(actor=actor, kind=kind, message=message))
