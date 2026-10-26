# RedPriority — everyday commands. Docker: `make up`. Without Docker: `make setup run`.
PY      ?= python3.11
VENV    ?= .venv
BIN      = $(VENV)/bin
URL     ?= http://localhost:8010
IMG     ?= redpriority:1.4.12
-include .env
LLM_MODEL := $(strip $(LLM_MODEL))

.PHONY: setup train train-gpu bake frontend docs test e2e e2e-local eval-llm audit consistency golden run up up-gpu down logs reset check test-docker e2e-docker postman eval-llm-docker

setup:            ## venv with the locked dependencies + pytest
	$(PY) -m venv $(VENV) && $(BIN)/pip install -r requirements-dev.txt

train:            ## synthetic world → CatBoost models M0–M3 → artifacts/ (CPU, ~3 min); then `make bake golden`
	$(BIN)/python -m app.ml.pipeline --n 30000 --trials 20

train-gpu:        ## the same with CatBoost on CUDA (PD stays on CPU: monotone constraints are CPU-only)
	$(BIN)/python -m app.ml.pipeline --n 30000 --trials 20 --device gpu

bake:             ## the demo businesses' models (M1 formula · M2 steps · M3 curves) → into the screen and the engine tables
	$(BIN)/python -m tools.bake_ml
	node tools/extract_tables.js frontend/src/app.html app/engine/tables.json

frontend:         ## frontend/src/app.html → frontend/index.html (local fonts + online layer)
	$(BIN)/python tools/build_frontend.py

docs:             ## OpenAPI, Postman collection, state machine and data model diagrams
	$(BIN)/python tools/gen_docs.py

test:             ## RedEngine parity (6 120 cases) + API flows + language-model contract (fake server) + model bundle
	$(BIN)/python -m pytest -q

e2e:              ## browser end-to-end against a running stand (npm i once: playwright)
	node tests/e2e/online.e2e.js $(URL)

e2e-local:        ## the same on SQLite with a test-only fake language model (checks the wiring, not the model)
	node tests/e2e/fake_llm.js 8099 & FAKE=$$!; \
	DATABASE_URL=sqlite:///./e2e.db LLM_URL=http://127.0.0.1:8099/v1 LLM_MODEL=fake-llm PIPELINE_DELAY_MS=200 $(BIN)/uvicorn app.api.main:app --port 8001 & APP=$$!; \
	sleep 8; node tests/e2e/online.e2e.js http://localhost:8001 http://127.0.0.1:8099; R=$$?; kill $$APP $$FAKE; rm -f e2e.db; exit $$R

eval-llm:         ## the real language model on 300 labelled goals of small businesses (needs LLM_URL; see README)
	$(BIN)/python -m tools.eval_llm

consistency:      ## every combination of the screen's settings for the three demo businesses gives one coherent answer (~25 min; --quick ~10)
	node tests/e2e/consistency.e2e.js frontend/index.html

audit:            ## every button, field and slider on every page: does it change the screen? (~10 min) + 1 800 new inputs
	node tests/e2e/audit.e2e.js $(URL)
	node tests/e2e/inputs.e2e.js $(URL)

golden:           ## re-derive the engine tables and the parity cases from the screen (node + playwright)
	node tools/extract_tables.js frontend/src/app.html app/engine/tables.json
	$(BIN)/python tools/golden_page.py frontend/src/app.html /tmp/rp_golden.html
	node tests/e2e/dump_golden.js /tmp/rp_golden.html tests/golden/engine_cases.json

run:              ## API + screen on SQLite, no Docker
	$(BIN)/uvicorn app.api.main:app --reload --port 8010

check:            ## quick check of a running stand, nothing to install but Docker: health · the model · Python tests · browser e2e · Postman
	@echo "→ здоровье стенда" && curl -fsS $(URL)/health && echo
	@echo "→ языковая модель" && curl -fsS $(URL)/api/ai/status && echo
	$(MAKE) test-docker e2e-docker postman
	@echo "✓ стенд проверен"

test-docker:      ## the Python tests (parity, API, LLM contract, models) inside the app image — no local Python needed
	docker run --rm -v "$(CURDIR)":/srv -w /srv --user root $(IMG) sh -c "pip install -q pytest==8.3.4 && python -m pytest -q -p no:cacheprovider"

e2e-docker:       ## the browser end-to-end in the official Playwright image, against the running stand and its real model
	docker run --rm --network host -v "$(CURDIR)":/w -w /w mcr.microsoft.com/playwright:v1.49.1-jammy sh -c "npm i --no-audit --no-fund --silent && node tests/e2e/online.e2e.js $(URL)"

postman:          ## the Postman collection (37 requests, 40 checks) with newman, against the running stand
	docker run --rm --network host -v "$(CURDIR)/docs":/etc/newman postman/newman run postman_collection.json --env-var base=$(URL)

eval-llm-docker:  ## the real model on the labelled goals from the app image; LIMIT=40 for a quick look → artifacts/llm_eval.json
	docker run --rm --network host -v "$(CURDIR)":/srv -w /srv --user root -e LLM_URL=http://localhost:$${LLM_PORT:-8080}/v1 $(if $(LLM_MODEL),-e LLM_MODEL=$(LLM_MODEL)) $(IMG) python -m tools.eval_llm $(if $(LIMIT),--limit $(LIMIT)) --workers 2

up:               ## the whole stand in Docker: PostgreSQL + app + the language model (CPU)
	docker compose --profile local up --build -d && echo "→ $(URL)  ·  Swagger $(URL)/docs"

up-gpu:           ## the same with the language model on an NVIDIA GPU (LLM_HF / LLM_MODEL in .env for a bigger model)
	docker compose -f docker-compose.yml -f docker-compose.gpu.yml --profile local up --build -d && echo "→ $(URL)"

down:
	docker compose down

logs:
	docker compose logs -f app

reset:            ## drop the database volume — the demo queue is seeded again on start
	docker compose down -v
