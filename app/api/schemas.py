from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

GoalType = Literal["equipment", "working", "expand", "tender", "gap"]


class GoalIn(BaseModel):
    type: GoalType = Field(examples=["equipment"])
    what: str = Field("", max_length=60, examples=["Станок ЧПУ"])
    amount: float = Field(gt=0, le=5e8, examples=[3000000])
    deadline: int = Field(45, ge=1, le=365, description="Через сколько дней нужен результат")
    maxPay: float | None = Field(None, ge=0, description="Потолок платежа в месяц, ₽")
    noCol: bool = False
    noLease: bool = False
    why: str | None = Field(None, description="Ради чего: orders, season, queue, …")
    over: dict[str, str] = Field(default_factory=dict, description="Свойства цели, поправленные клиентом")
    newDir: bool = Field(False, description="Клиент подтвердил: цель — новое направление, не про нынешний бизнес (ИИ ответил related=false)")
    confirm: bool = Field(False, description="Клиент настоял на своей плитке («оставить»): ИИ читает цель под неё как подтверждённое намерение")


class AIUsed(BaseModel):
    goal: bool = Field(False, description="Свойства цели, как их понял ИИ")
    steps: bool = Field(False, description="Шаги пересадки и следующие цели, которые назвал ИИ")


class EngineState(BaseModel):
    prio: Literal["balance", "speed", "cost", "simple"] = "balance"
    op: Literal["direct", "compose", "cycle", "stage", "xfer", "watch"] | None = Field(None, description="Ход, который клиент выбрал сам")
    xi: int = Field(0, ge=0, le=2, description="Выбранная пересадка (0 — рекомендованная)")
    pin: str | None = Field(None, description="Путь, закреплённый клиентом (ключ маршрута)")
    refused: bool = False
    gain: float | None = None
    ai: AIUsed | None = Field(None, description="Какие ответы языковой модели экран использовал для этой цели — сервер берёт те же")



class ClientAuth(BaseModel):
    inn: str = Field(examples=["7700000007"])


class StaffAuth(BaseModel):
    login: str = Field(examples=["manager"])
    password: str = Field(examples=["demo123"])


class ScoreIn(BaseModel):
    inn: str
    goal: GoalIn


class PlanIn(BaseModel):
    inn: str
    goal: GoalIn
    state: EngineState = EngineState()
    stmt: bool = Field(False, description="Подключена выписка из другого банка (для не-клиентов)")
    client: bool | None = Field(None, description="Только для демо-компаний: «Пока не клиент» на экране — считать как нового клиента")
    use_ml: bool = Field(True, description="Модели этой компании (M1 · M2 · M3) с сервера; false — запечённые в экран для демо")


class CreateApp(BaseModel):
    goal: GoalIn


class SubmitIn(BaseModel):
    state: EngineState = EngineState()
    route_key: str | None = Field(None, description="Путь, который видел клиент; сервер пересчитывает и сверяет")
    stmt: bool = False
    client: bool | None = Field(None, description="Только для демо-компаний: переключатель «Я клиент Альфы / Пока не клиент»")


class InfoIn(BaseModel):
    text: str = Field("", max_length=500)


class ActionIn(BaseModel):
    action: Literal["take", "approve", "request_info", "stop"]
    comment: str = Field("", max_length=500)
    version: int | None = Field(None, description="Версия заявки, которую видел сотрудник (оптимистичная блокировка)")


class AIGoalIn(BaseModel):
    inn: str = Field(examples=["7700000007"])
    type: GoalType = "equipment"
    what: str = Field("", max_length=60, examples=["Маникюрный стол"])
    why: str | None = None
    confirm: bool = Field(False, description="Второе чтение: клиент настоял на плитке type — читать цель под неё")


class CustomCompanyIn(BaseModel):
    about: str = Field(min_length=3, max_length=80, description="Чем занимается бизнес — своими словами", examples=["Винодельня в Крыму"])
    revenue_month: float = Field(ge=1e5, le=5e8, description="Выручка в месяц, ₽", examples=[1800000])
    tenure_months: int = Field(12, ge=0, le=120, description="Сколько месяцев бизнес — клиент банка (0 — пока не клиент)")


class ParseIn(BaseModel):
    type: GoalType = "equipment"
    what: str = ""
    why: str | None = None
    text: str | None = Field(None, description="Цель свободным текстом: «Нужен станок за 3 млн к декабрю»")
