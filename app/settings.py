"""Configuration from the environment (see .env.example)."""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATABASE_URL = os.getenv("DATABASE_URL", f"sqlite:///{ROOT / 'redpriority.db'}")
ARTIFACTS = Path(os.getenv("ARTIFACTS_DIR", ROOT / "artifacts"))
FRONTEND = Path(os.getenv("FRONTEND_DIR", ROOT / "frontend"))
SECRET = os.getenv("APP_SECRET", "dev-only-secret-change-me")
TOKEN_TTL = int(os.getenv("TOKEN_TTL_SECONDS", "43200"))
PIPELINE_DELAY_MS = int(os.getenv("PIPELINE_DELAY_MS", "700"))       # pause between conveyor stages, so the screen shows them
AUTO_VERIFY_SECONDS = float(os.getenv("AUTO_VERIFY_SECONDS", "6"))   # 0 — documents wait for the manager
PD_LIMIT = float(os.getenv("PD_LIMIT", "0.12"))                       # risk appetite: above it a person decides
PD_STOP = float(os.getenv("PD_STOP", "0.25"))                         # hard policy limit
MANUAL_AMOUNT = float(os.getenv("MANUAL_REVIEW_AMOUNT", "10000000"))  # large tickets always get a manager
# the language model — open weights, a required part of the stand (app/llm.py). Any OpenAI-compatible server (llama.cpp,
# LM Studio, vLLM, Ollama /v1) or Ollama's own API. Unreachable → the screen says «нужен ИИ», nothing is silently replaced.
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "ollama" if os.getenv("OLLAMA_URL") and not os.getenv("LLM_URL") else "openai")
LLM_URL = os.getenv("LLM_URL") or os.getenv("OLLAMA_URL", "")
LLM_MODEL = os.getenv("LLM_MODEL") or os.getenv("OLLAMA_MODEL", "qwen3-4b-instruct-2507")
LLM_LABEL = os.getenv("LLM_LABEL", "")                              # how the screen names the model; empty → LLM_MODEL
LLM_API_KEY = os.getenv("LLM_API_KEY", "")
LLM_TIMEOUT = float(os.getenv("LLM_TIMEOUT", "120"))                 # seconds per answer (a CPU stand is slow; a GPU answers in seconds)
LLM_WARM_WAIT = float(os.getenv("LLM_WARM_WAIT", "900"))             # how long the warm-up waits for the model to load
LLM_WARM_ENABLED = os.getenv("LLM_WARM_ENABLED", "1") == "1"         # disable bulk prefetch when sharing one model across stands
LLM_REQUIRED = os.getenv("LLM_REQUIRED", "1") == "1"                 # the stand does not start without the language model
LLM_START_WAIT = float(os.getenv("LLM_START_WAIT", "1800"))          # seconds the start waits for it (first start downloads the weights)
