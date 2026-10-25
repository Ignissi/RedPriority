# Диаграмма состояний заявки

Генерируется из кода (`app/conveyor/states.py`) командой `make docs` — диаграмма не может разойтись с машиной состояний.
Каждый переход идёт через `transition()`: проверяет допустимость ребра, повышает `version` (оптимистическая блокировка) и пишет событие в журнал `events`.

```mermaid
stateDiagram-v2
    direction LR
    [*] --> draft
    draft --> submitted: клиент: выбрал путь RedPriority
    draft --> withdrawn: клиент: выбрал другой путь
    submitted --> completeness: система
    completeness --> enrichment: система: данные полные
    completeness --> info_requested: система: не хватает данных
    enrichment --> scoring: система: ЕГРЮЛ, БКИ, ФНС
    scoring --> decision: система: PD, одобрение
    decision --> approved: решение: путь напрямую
    decision --> manual_review: решение: PD > аппетита / сумма / ФНС / БКИ
    decision --> policy_stop: решение: ЕГРЮЛ ликвидация / PD > предела
    decision --> route_offered: решение: маршрут RedPriority
    manual_review --> approved: менеджер: одобрил
    manual_review --> info_requested: менеджер: запросил данные
    manual_review --> policy_stop: менеджер: остановил
    manual_review --> route_offered: менеджер: одобрил путь
    manual_review --> withdrawn: клиент: выбрал другой путь
    info_requested --> scoring: клиент: прислал данные
    info_requested --> withdrawn: клиент: выбрал другой путь
    approved --> conditions_confirmed: банк: шагов не осталось
    approved --> in_progress: клиент: первый шаг
    approved --> withdrawn: клиент: выбрал другой путь
    route_offered --> conditions_confirmed: банк: шагов не осталось
    route_offered --> in_progress: клиент: первый шаг
    route_offered --> withdrawn: клиент: выбрал другой путь
    in_progress --> conditions_confirmed: банк: все шаги подтверждены
    in_progress --> withdrawn: клиент: выбрал другой путь
    conditions_confirmed --> signing: клиент: подпись (или подпись заранее)
    conditions_confirmed --> withdrawn: клиент: выбрал другой путь
    signing --> disbursed: система: выдача (симуляция)
    disbursed --> [*]
    policy_stop --> [*]
    withdrawn --> [*]
```

| Статус | Для банка | Для клиента | Конвейер идёт сам | Финал | Куда можно |
|---|---|---|---|---|---|
| `draft` | Черновик | Черновик цели |  |  | `submitted`, `withdrawn` |
| `submitted` | Подана | Заявка подана | да |  | `completeness` |
| `completeness` | Проверка полноты | Проверяем данные | да |  | `enrichment`, `info_requested` |
| `enrichment` | Обогащение: ЕГРЮЛ, БКИ, ФНС | Сверяем с ЕГРЮЛ, БКИ и ФНС | да |  | `scoring` |
| `scoring` | Скоринг | Оцениваем риск | да |  | `decision` |
| `decision` | Кредитное решение | Готовим решение | да |  | `approved`, `manual_review`, `policy_stop`, `route_offered` |
| `manual_review` | Ручная проверка | Проверяет менеджер банка |  |  | `approved`, `info_requested`, `policy_stop`, `route_offered`, `withdrawn` |
| `info_requested` | Запрошены данные | Нужны данные |  |  | `scoring`, `withdrawn` |
| `approved` | Одобрено напрямую | Одобрено условно |  |  | `conditions_confirmed`, `in_progress`, `withdrawn` |
| `route_offered` | Маршрут RedPriority | Маршрут готов |  |  | `conditions_confirmed`, `in_progress`, `withdrawn` |
| `in_progress` | Маршрут в работе | Идём по шагам |  |  | `conditions_confirmed`, `withdrawn` |
| `conditions_confirmed` | Условия подтверждены | Банк подтвердил решение |  |  | `signing`, `withdrawn` |
| `signing` | Подписание | Подписание | да |  | `disbursed` |
| `disbursed` | Выдано | Деньги отправлены |  | да | — |
| `policy_stop` | Остановлено по политике | Маршрут на паузе |  | да | — |
| `withdrawn` | Отозвана клиентом | Заявка отозвана |  | да | — |

**Правила решения** (`decide()` в `app/conveyor/service.py`), по порядку:

1. ЕГРЮЛ: компания в стадии ликвидации → `policy_stop` (клиент видит «Маршрут на паузе» и условие, которое её снимет).
2. PD выше предела политики `PD_STOP` (25%) → `policy_stop`.
3. PD выше аппетита `PD_LIMIT` (12%), сумма больше `MANUAL_REVIEW_AMOUNT` (10 млн ₽), долг в ФНС или 2+ просрочки в БКИ → `manual_review`.
4. Иначе: путь RedPriority — одной суммой → `approved`; через другие ходы (собрать, по оборотам, очередями, пересадка) → `route_offered`.

Скоринг и решение разделены, как требует кейс: модель даёт риск, решение добавляет внешние проверки, сумму, продукт и правила банка — и оно не бинарное.

**Шаги маршрута** (`route_steps.status`): `pending → submitted → verified`. Шаги с документами (`fk, ls, gr, zl, ord, cr, c2`) проверяет человек
(в демо — автоматически через `AUTO_VERIFY_SECONDS`), остальные банк видит сам. Когда подтверждены все — `conditions_confirmed`.
Подпись до этого момента — «подпись заранее» (`presigned`): выдача стартует сама, как только банк подтвердит последний шаг.
