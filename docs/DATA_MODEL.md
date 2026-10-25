# Модель данных

PostgreSQL 16 в Docker (SQLite — для локального запуска без Docker). SQLAlchemy 2, схема создаётся при старте. Генерируется из `app/db/models.py` (`make docs`).

```mermaid
erDiagram
    ai_answers {
        string key PK
        string task
        string model
        json answer
        timestamptz created_at
    }
    companies {
        int id PK
        string inn UK
        string name
        string short
        string demo_key
        string legal_form
        string okved
        string region
        bool is_client
        int tenure_months
        float revenue_month
        json profile
        timestamptz created_at
    }
    users {
        int id PK
        string login UK
        string name
        string role
        string password_hash
    }
    applications {
        int id PK
        string number UK
        int company_id FK
        string status
        json goal
        json props
        json engine_state
        json decision
        string route_key
        string red_op
        json scoring
        float pd
        string assignee
        text request_note
        bool presigned
        int version
        timestamptz created_at
        timestamptz updated_at
    }
    checks {
        int id PK
        int application_id FK
        string source
        string result
        string summary
        json payload
        timestamptz created_at
    }
    events {
        int id PK
        int application_id FK
        timestamptz ts
        string actor
        string kind
        string from_status
        string to_status
        text message
    }
    route_steps {
        int id PK
        int application_id FK
        string step_id
        int position
        string title
        string status
        bool needs_review
        float due_day
        float p
        string verified_by
        timestamptz updated_at
    }
    companies ||--o{ applications : подаёт
    applications ||--o{ route_steps : маршрут
    applications ||--o{ checks : проверки
    applications ||--o{ events : журнал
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
