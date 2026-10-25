# RedPriority — everyday commands. Docker: `make up`. Without Docker: `make setup run`.
PY      ?= python3.11
VENV    ?= .venv
BIN      = $(VENV)/bin
URL     ?= http://localhost:8000

.PHONY: setup train train-gpu frontend docs test e2e audit golden run up down logs reset

setup:            ## venv with the locked dependencies + pytest
	$(PY) -m venv $(VENV) && $(BIN)/pip install -r requirements-dev.txt

train:            ## synthetic world → CatBoost models → artifacts/ (CPU, ~2–3 min)
	$(BIN)/python -m app.ml.pipeline --n 30000 --trials 20

train-gpu:        ## the same with CatBoost on CUDA (PD stays on CPU: monotone constraints are CPU-only)
	$(BIN)/python -m app.ml.pipeline --n 30000 --trials 20 --device gpu

frontend:         ## frontend/src/app.html → frontend/index.html (local fonts + online layer)
	$(BIN)/python tools/build_frontend.py

docs:             ## OpenAPI, Postman collection, state machine and data model diagrams
	$(BIN)/python tools/gen_docs.py

test:             ## RedEngine parity (5 749 cases) + API flows
	$(BIN)/python -m pytest -q

e2e:              ## browser end-to-end against a running stand (npm i once: playwright)
	node tests/e2e/online.e2e.js $(URL)

audit:            ## every button, field and slider on every page: does it change the screen? (~10 min) + 1 800 new inputs
	node tests/e2e/audit.e2e.js $(URL)
	node tests/e2e/inputs.e2e.js $(URL)

golden:           ## re-derive the engine tables and the 5 749 parity cases from the screen (node + playwright)
	node tools/extract_tables.js frontend/src/app.html app/engine/tables.json
	$(BIN)/python tools/golden_page.py frontend/src/app.html /tmp/rp_golden.html
	node tests/e2e/dump_golden.js /tmp/rp_golden.html tests/golden/engine_cases.json

run:              ## API + screen on SQLite, no Docker
	$(BIN)/uvicorn app.api.main:app --reload --port 8000

up:               ## the whole stand in Docker: PostgreSQL + app
	docker compose up --build -d && echo "→ $(URL)  ·  Swagger $(URL)/docs"

down:
	docker compose down

logs:
	docker compose logs -f app

reset:            ## drop the database volume — the demo queue is seeded again on start
	docker compose down -v
