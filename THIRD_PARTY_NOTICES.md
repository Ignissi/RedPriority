# THIRD_PARTY_NOTICES

Сторонние компоненты, модели, данные и сервисы, которые использует RedPriority, и интеграции, которые в прототипе смоделированы.
Библиотеки и используемые языковые модели имеют открытые лицензии. Внешний API модели может быть платным; стоимость и доступ определяет выбранный провайдер. Банковские интеграции ниже смоделированы.

## 1. Смоделированные интеграции (симуляторы, а не реальные сервисы)

Реальные системы Альфа-Банка и внешние источники не вызываются. Ответы детерминированно строятся по ИНН в `app/conveyor/companies.py`
и доступны отдельно: `/api/mocks/egrul/{inn}`, `/api/mocks/bki/{inn}`, `/api/mocks/fns/{inn}`.

| Что смоделировано | Где | Как |
|---|---|---|
| ЕГРЮЛ / ЕГРИП: статус, ОКВЭД, руководитель, дата регистрации | `companies.egrul()` | синтетический профиль по ИНН; ИНН 7700000099 — «в стадии ликвидации» |
| Бюро кредитных историй: балл, просрочки 90+ | `companies.bki()` | синтетика; ИНН 7700000077 — 2 просрочки |
| ФНС «Прозрачный бизнес»: налоговый долг, сотрудники, выручка, режим | `companies.fns()` | синтетика; ИНН 7700000077 — долг 184 000 ₽ |
| Данные банка о клиенте (обороты, стаж) | `companies.company_profile()` | три демо-компании экрана + детерминированная синтетика для любого ИНН |
| Подписание документов (Альфа-Бизнес, простая ЭП) | `service.sign()` | симуляция: переход статуса и запись в журнал |
| Выдача денег / оплата поставщику | `service._disburse()` | симуляция: статус `disbursed` |
| Проверка документов по шагам (лизинг, факторинг, поручительство, залог, гарантия МСП) | `service.verify_step()` | сотрудник в интерфейсе банка; в демо — автоподтверждение через `AUTO_VERIFY_SECONDS` |
| Альфа-Лизинг, Корпорация МСП, Госуслуги (упомянуты в тексте шагов) | экран | только описание шага, вызовов нет |
| Вход клиента и сотрудника | `app/api/security.py` | демо-аутентификация: клиент по ИНН, сотрудник по логину; токены HMAC-SHA256 |

## 2. Данные

Внешних датасетов нет. Обучающие данные синтетические: `app/ml/world.py` генерирует компании, заявки за 2023–2026 (с дрейфом)
и попытки шагов маршрута по скрытым правилам; `artifacts/sample_applications.csv` — выборка 2 000 строк. Компании, люди, ИНН и цифры вымышлены.

## 3. Модели

| Модель | Лицензия | Использование |
|---|---|---|
| CatBoost-модели RedPriority (PD, одобрение, успех шага, сроки q10/q50/q90, эффект шага пересадки q10/q50/q90 и срок эффекта, ансамбль PD ×5) | собственные, обучены на синтетике | `artifacts/*.cbm`, переобучение — `make train` |
| Наивный Байес свойств цели (74 размеченные цели) | собственный | `app/engine/goal_nb.py` и тот же классификатор в экране |
| Qwen3-4B-Instruct-2507 (Alibaba Cloud, Qwen Team), GGUF Q4_K_M — сборка `unsloth/Qwen3-4B-Instruct-2507-GGUF` | Apache-2.0, открытые веса | языковая модель стенда по умолчанию: понимает цель, называет шаги, пишет сводку — только слова; скачивается при первом старте сервиса `llm` |
| Qwen3.8-27B (Alibaba Cloud, Qwen Team) — локально GGUF UD-Q4_K_XL (`unsloth`), по API — `qwen/qwen3.8-27b` на OpenRouter | Apache-2.0, открытые веса (Hugging Face) | модель нашего демо и рекомендуемая для проверки (вариант A в README); её ответы по ~170 типовым целям лежат в `artifacts/ai_golden.json` |
| OpenRouter (openrouter.ai) — шлюз OpenAI-совместимого API | коммерческий сервис, оплата по токенам; не обязателен | один из способов подключить модель с открытыми весами без видеокарты; провайдер меняется переменными `LLM_URL`, `LLM_API_KEY`, `LLM_MODEL` |
| Любая другая GGUF-модель с открытыми весами по выбору (`LLM_HF`), например 27B на видеокарте | лицензия выбранной модели | то же назначение; проверяется `make eval-llm` |

## 4. Сервисы и образы (Docker)

| Компонент | Версия | Лицензия |
|---|---|---|
| PostgreSQL (`postgres:16.6-alpine`) | 16.6 | PostgreSQL License |
| Python (`python:3.11.11-slim-bookworm`) | 3.11.11 | PSF License; базовый образ Debian — свободные лицензии Debian |
| llama.cpp `llama-server` (`ghcr.io/ggml-org/llama.cpp:server`, `:server-cuda` для GPU) | плавающий тег, закрепляется `LLM_IMAGE=…:server-bNNNN` | MIT |

## 5. Шрифты (локальные копии, `frontend/assets/fonts`)

| Шрифт | Источник | Лицензия |
|---|---|---|
| Unbounded | @fontsource/unbounded 5.1.0 | SIL Open Font License 1.1 |
| Manrope | @fontsource/manrope 5.1.0 | SIL Open Font License 1.1 |
| JetBrains Mono | @fontsource/jetbrains-mono 5.1.0 | SIL Open Font License 1.1 |

Тексты лицензий лежат рядом со шрифтами (`LICENSE-*.txt`). Автономная версия экрана (артефакт) подключает те же шрифты с Google Fonts.

## 6. Инструменты разработки и тестов (не входят в образ)

| Компонент | Лицензия |
|---|---|
| pytest 8.3.4 | MIT |
| Playwright 1.49 (e2e в браузере) | Apache-2.0 |
| newman (прогон Postman-коллекции) | Apache-2.0 |
| Mermaid (диаграммы в документации, рендерит GitHub) | MIT |

## 7. Python-зависимости (точные версии из `requirements.lock`)

| Пакет | Версия | Лицензия | Проект |
|---|---|---|---|
| alembic | 1.20.1 | MIT | https://alembic.sqlalchemy.org |
| annotated-types | 0.8.0 | MIT | https://github.com/annotated-types/annotated-types |
| anyio | 4.15.1 | MIT | https://github.com/agronholm/anyio |
| catboost | 1.2.8 | Apache License, Version 2.0 | https://catboost.ai |
| certifi | 2026.10.23 | Mozilla Public License 2.0 (MPL 2.0) | https://github.com/certifi/python-certifi |
| click | 8.5.0 | BSD-3-Clause | https://github.com/pallets/click/ |
| colorlog | 6.12.0 | MIT License | https://github.com/borntyping/python-colorlog |
| contourpy | 1.3.3 | BSD License | https://github.com/contourpy/contourpy |
| cycler | 0.12.1 | BSD License | https://matplotlib.org/cycler/ |
| fastapi | 0.115.6 | MIT License | https://github.com/fastapi/fastapi |
| fonttools | 4.67.0 | MIT | http://github.com/fonttools/fonttools |
| graphviz | 0.21 | MIT | https://github.com/xflr6/graphviz |
| greenlet | 3.5.6 | MIT AND PSF-2.0 | https://greenlet.readthedocs.io |
| h11 | 0.16.0 | MIT License | https://github.com/python-hyper/h11 |
| httpcore | 1.0.9 | BSD-3-Clause | https://www.encode.io/httpcore/ |
| httptools | 0.9.0 | MIT | https://github.com/MagicStack/httptools |
| httpx | 0.28.1 | BSD License | https://github.com/encode/httpx |
| idna | 3.20 | BSD-3-Clause | https://github.com/kjd/idna |
| joblib | 1.4.2 | BSD License | https://joblib.readthedocs.io |
| kiwisolver | 1.5.1 | BSD License | https://github.com/nucleic/kiwi |
| Mako | 1.4.3 | MIT | https://www.makotemplates.org/ |
| MarkupSafe | 3.0.4 | BSD-3-Clause | https://github.com/pallets/markupsafe/ |
| matplotlib | 3.11.2 | Python Software Foundation License | https://matplotlib.org |
| narwhals | 2.27.1 | MIT | https://github.com/narwhals-dev/narwhals |
| networkx | 3.4.2 | BSD License | https://networkx.org/ |
| numpy | 1.26.4 | BSD License | https://numpy.org |
| optuna | 4.1.0 | MIT License | https://optuna.org/ |
| packaging | 26.3 | Apache-2.0 OR BSD-2-Clause | https://github.com/pypa/packaging |
| pandas | 2.2.3 | BSD License | https://pandas.pydata.org |
| pillow | 13.0.0 | MIT-CMU | https://python-pillow.org |
| plotly | 7.1.0 | MIT | https://plotly.com/python/ |
| psycopg | 3.2.3 | GNU Lesser General Public License v3 (LGPLv3) | https://psycopg.org/psycopg3/ |
| psycopg-binary | 3.2.3 | GNU Lesser General Public License v3 (LGPLv3) | https://psycopg.org/psycopg3/ |
| pydantic | 2.10.3 | MIT License | https://github.com/pydantic/pydantic |
| pydantic_core | 2.27.1 | MIT License | https://github.com/pydantic/pydantic-core |
| pyparsing | 3.3.3 | MIT | https://github.com/pyparsing/pyparsing/ |
| python-dateutil | 3.0.0 | BSD License, Apache Software License | https://github.com/dateutil/dateutil |
| python-dotenv | 1.2.4 | BSD-3-Clause | https://github.com/theskumar/python-dotenv |
| pytz | 2026.5 | MIT License | http://pythonhosted.org/pytz |
| PyYAML | 6.0.3 | MIT License | https://pyyaml.org/ |
| scikit-learn | 1.5.2 | BSD License | https://scikit-learn.org |
| scipy | 1.17.1 | BSD License | https://scipy.org/ |
| six | 1.17.0 | MIT License | https://github.com/benjaminp/six |
| SQLAlchemy | 2.0.36 | MIT License | https://www.sqlalchemy.org |
| starlette | 0.41.3 | BSD License | https://github.com/encode/starlette |
| threadpoolctl | 3.7.0 | BSD-3-Clause | https://github.com/joblib/threadpoolctl |
| tqdm | 4.70.1 | MPL-2.0 AND MIT | https://tqdm.github.io |
| typing_extensions | 4.16.0 | PSF-2.0 | https://github.com/python/typing_extensions |
| tzdata | 2026.5 | Apache-2.0 | https://github.com/python/tzdata |
| uvicorn | 0.32.1 | BSD License | https://www.uvicorn.org/ |
| uvloop | 0.23.0 | Apache Software License, MIT License |  |
| watchfiles | 1.3.0 | MIT License | https://github.com/samuelcolvin/watchfiles |
| websockets | 17.3 | BSD-3-Clause | https://github.com/python-websockets/websockets |

psycopg распространяется по LGPL-3.0 и используется как библиотека без изменений.

## 8. Товарные знаки

«Альфа-Банк», «Альфа-Бизнес», «Альфа-Лизинг» упоминаются как контекст кейса хакатона «Альфа-Будущее»; прототип не связан с реальными системами банка.

## Внешний API языковой модели

Рекомендуемая конфигурация демо: OpenRouter (`https://openrouter.ai/api/v1`), модель `qwen/qwen3.8-27b`. OpenRouter — внешний сервис маршрутизации API, а не включённая в репозиторий библиотека; применяются условия сервиса. Ключ предоставляет запускающий стенд. Провайдер, модель и ключ заменяются через `LLM_URL`, `LLM_MODEL`, `LLM_API_KEY`. Веса модели в репозитории не распространяются. Банковские данные синтетические.
