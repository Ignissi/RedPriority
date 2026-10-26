# API RedPriority

Базовый адрес стенда — `http://localhost:8010`. Интерактивная документация — `/docs` (Swagger UI), спецификация — `/openapi.json`
и [openapi.json](openapi.json). Коллекция запросов — [postman_collection.json](postman_collection.json): запускается по порядку
и проходит весь сценарий (33 запроса).

## Аутентификация

| Кто | Как | Токен |
|---|---|---|
| Клиент | `POST /api/auth/client {"inn": "7700000007"}` — демо-вход по ИНН | `Authorization: Bearer <token>`; видит только заявки своего ИНН |
| Сотрудник | `POST /api/auth/login {"login": "manager", "password": "demo123"}` | `Authorization: Bearer <token>`; роли `manager`, `underwriter` |

Токен — HMAC-SHA256 с `APP_SECRET`, живёт `TOKEN_TTL_SECONDS` (12 ч).

## Методы

### Сервис и модели

| Метод | Путь | Что делает |
|---|---|---|
| GET | `/health` | живость, тип базы, версия моделей |
| GET | `/api/ml/metrics` | метрики всех моделей на отложенном периоде |
| GET | `/api/companies/demo` | демо-компании и тестовые ИНН |
| GET | `/api/companies/{inn}` | компания по ИНН: название, ОКВЭД, статус ЕГРЮЛ, клиент ли банка |
| GET | `/api/companies/{inn}/steps` | M2: шанс `p`, срок `days` и интервал 80% `q10–q90` каждого из 11 шагов маршрута |
| GET | `/api/companies/{inn}/model` | всё, на чём считает RedEngine для компании, одним объектом: `steps` (M2), `appr` (M1 формулой по каждой цели) и `fidelity`, `eff` (M3: кривые роста выручки по видам шагов, интервал 80%, дни, число похожих компаний), `pd` (M0 на сетке сумм) |
| POST | `/api/goal/parse` | цель свободным текстом → тип, что, сумма, срок — читает только ИИ; без модели 503, правил-заменителей нет |
| POST | `/api/companies/custom` | «Свой бизнес»: `about` (словами), `revenue_month`, `tenure_months` → ИИ относит к отрасли моделей, ИНН 98…, свои M0–M3; без модели 503, бессмыслица 422 |

### Языковая модель (только слова)

| Метод | Путь | Что делает |
|---|---|---|
| GET | `/api/ai/status` | `state`: `ok` · `loading` (веса грузятся) · `down` · `off` (не настроена); модель |
| POST | `/api/ai/goal` | `{inn, type, what, confirm}` → `valid` (понятна ли финансируемая потребность бизнеса), `related` (про этот ли бизнес), `type_hint` (плитка по смыслу слов — плитка клиента в запрос не входит), `fits` (совпала ли с `type` — сравнивает код), `confirmed` (второе чтение действительно согласовано с подтверждённой плиткой; сам запрос `confirm=true` не гарантирует это), `about` (что получит бизнес), `props` (шесть свойств по смыслу), `labels` (фраза каждого варианта каждого свойства словами этого бизнеса), `reasons` + `reason_labels` (до четырёх причин «ради чего» из общего списка и их фразы), `type_hint` (плитка), `related` (про этот ли бизнес), `reading`, `clarify` |
| POST | `/api/ai/steps` | `{inn, type, what, why, confirm}` → `rows`: виды шагов пересадки (`op` ∈ part · rent · used · demand · bottleneck, `what`, `short`, `why`, `cond`, `unknown`, `fit`); `next`: три следующие цели по слотам банка (`now`, `after6`, `contract`) |

Ответ всегда HTTP 200 с полем `state`: `ok` — слова прошли проверку (цифры вырезаны, вид шага из списка), `down` — модель
недоступна, `error` — ответ не прошёл проверку. Числа в этих ответах не появляются никогда: размер шага, эффект, платёж и даты
считает RedEngine. Ответы хранятся в базе (`ai_answers`) и версионированы (`version` промпта + `model`); в `/api/plan` и при
подаче заявки экран передаёт `state.ai = {goal, steps}` — какие из них он использовал, и сервер берёт те же.
| POST | `/api/score` | PD, класс, разброс ансамбля, шанс одобрения напрямую, SHAP, шаги (нужен токен клиента) |
| POST | `/api/plan` | RedEngine: путь RedPriority, вердикты шести ходов, части/пересадка, какие ответы ИИ использованы (нужен токен клиента) |

### Клиент: заявка

| Метод | Путь | Что делает | Статус после |
|---|---|---|---|
| POST | `/api/applications` | черновик с целью | `draft` |
| PUT | `/api/applications/{id}/goal` | изменить цель черновика | `draft` |
| POST | `/api/applications/{id}/submit` | подать: сервер пересчитывает путь, фиксирует шаги, запускает конвейер | `submitted` → … → решение |
| GET | `/api/applications/{id}` | заявка глазами клиента: статус, этапы, шаги, проверки, история | — |
| GET | `/api/applications` | мои заявки | — |
| POST | `/api/applications/{id}/steps/{step}/complete` | шаг выполнен (документы — на проверку банку) | `in_progress` |
| POST | `/api/applications/{id}/info` | ответ на запрос банка | `scoring` → решение |
| POST | `/api/applications/{id}/sign` | подпись; до подтверждения условий — подпись заранее (`presigned`) | `signing` → `disbursed` |
| POST | `/api/applications/{id}/withdraw` | отозвать (клиент выбрал другой путь) | `withdrawn` |

### Банк: конвейер

| Метод | Путь | Что делает |
|---|---|---|
| GET | `/api/bank/applications?status=` | очередь: компания, цель, ход RedEngine, PD, статус, шаги, сколько ждут проверки |
| GET | `/api/bank/applications/{id}` | карточка: проверки с полными ответами источников, скоринг с SHAP, решение RedEngine, журнал |
| POST | `/api/bank/applications/{id}/actions` | `take` · `approve` · `request_info` · `stop`, с `version` для оптимистической блокировки |
| POST | `/api/bank/applications/{id}/steps/{step}/verify` | подтвердить документы шага |
| GET | `/api/bank/summary` | количество по статусам и будущие выдачи по неделям |

### Симуляторы внешних источников

| Метод | Путь | Источник |
|---|---|---|
| GET | `/api/mocks/egrul/{inn}` | ЕГРЮЛ/ЕГРИП |
| GET | `/api/mocks/bki/{inn}` | бюро кредитных историй |
| GET | `/api/mocks/fns/{inn}` | ФНС «Прозрачный бизнес» |

## Ошибки

| Код | Когда |
|---|---|
| 401 | нет токена, токен просрочен или подпись неверна; неверный логин/пароль |
| 403 | клиентский токен на банковском методе; токен другой компании в `/api/plan` |
| 404 | заявки нет или она чужая (чужие заявки неотличимы от несуществующих) |
| 409 | недопустимый переход статуса; устаревшая `version` в действии сотрудника; заявка на этапе конвейера |
| 422 | невалидный ИНН, цель или параметры; RedEngine не нашёл пути; ИИ прочитал цель как бессмыслицу (`ИИ не понял цель: …` с вопросом клиенту) |
| 503 | цель своими словами, а языковая модель её ещё не прочитала или недоступна — RedEngine не строит путь по догадке |
| 422 «Новое направление» | ИИ ответил `related=false`, а клиент не подтвердил: в цели нужно `newDir: true` (кнопка «Да, это новое направление») |

Тело ошибки: `{"detail": "текст по-русски"}`.

## Пример: сквозной путь в curl

```bash
B=http://localhost:8010
T=$(curl -s -X POST $B/api/auth/client -H 'Content-Type: application/json' -d '{"inn":"7700000007"}' | jq -r .token)

# путь RedPriority на числах моделей
curl -s -X POST $B/api/plan -H "Authorization: Bearer $T" -H 'Content-Type: application/json' \
  -d '{"inn":"7700000007","goal":{"type":"working","what":"Плита и фурнитура на сезон","amount":20000000,"deadline":45}}' | jq '.decision | {op, red: .red.key, days: .red.days, trace}'

# заявка → подача → решение
ID=$(curl -s -X POST $B/api/applications -H "Authorization: Bearer $T" -H 'Content-Type: application/json' \
  -d '{"goal":{"type":"equipment","what":"Станок ЧПУ","amount":3000000,"deadline":45}}' | jq .id)
curl -s -X POST $B/api/applications/$ID/submit -H "Authorization: Bearer $T" -H 'Content-Type: application/json' -d '{"state":{"prio":"balance"}}' | jq '{number, status}'
sleep 4; curl -s $B/api/applications/$ID -H "Authorization: Bearer $T" | jq '{status, status_title, steps: [.steps[] | {step_id, status}]}'

# сотрудник
S=$(curl -s -X POST $B/api/auth/login -H 'Content-Type: application/json' -d '{"login":"manager","password":"demo123"}' | jq -r .token)
curl -s $B/api/bank/applications/$ID -H "Authorization: Bearer $S" | jq '{status, pd, checks: [.checks[] | {source, result, summary}], shap: .scoring.shap_pd}'
```

## Формат решения RedEngine (`decision`)

Реальный ответ для «Цех № 7 · плита и фурнитура на сезон · 20 млн ₽ · 45 дней» (сокращён):

```json
{
  "op": "cycle", "own": "cycle", "forced": false, "partial": false, "mode": "split",
  "trace": {"direct": "fail", "compose": "fail", "cycle": "pick", "stage": "na", "xfer": "part", "watch": "on"},
  "red": {"key": "zl>cr", "all": ["ord", "zl", "cr"], "days": 22, "P": 0.659, "pay": 30600,
          "steps": [{"id": "ord", "t0": 0, "t1": 3, "p": 0.9425}, {"id": "zl", "t0": 3, "t1": 17, "p": 0.7767}, "…"]},
  "split": {"kind": "cycle", "now": 3400000, "L": 3400000, "n": 6, "covered": 20000000, "left": 0, "util": 0.6, "rate": 0.22, "payOk": true},
  "props": {"form": "liq", "split": "batches", "repeat": "cycle", "effect": "rev", "lag": "1", "pledge": "none"}
}
```

`op` — ход, который ведёт (`direct | compose | cycle | stage | xfer | watch`); `own` — ход, который выбрал бы сам RedEngine;
`forced` — клиент выбрал ход сам; `partial` — путь ведёт к этапу 1, цель целиком — при пересчёте; `mode` — `ok | split | xfer`.
Линия 3,4 млн ₽ за шесть оборотов покрывает 20 млн ₽ — `left: 0`.

Вердикты хода: `pick` — красный, ведёт к цели; `ppick` — красный, этап 1; `alt` — тоже ведёт; `part` — часть цели;
`fail` — посчитан, не прошёл; `na` — не про эту цель; `skip` — не понадобился; `on` — сопровождение до конца.

В v1.4.11 шаги используют принятое чтение цели. При `valid=false` возвращаются пустые `rows`/`next`, без запроса шагов к LLM. `/api/plan` возвращает `goal_type` — категорию, которую фактически использует расчёт; выбранная клиентом плитка в черновике сохраняется.
