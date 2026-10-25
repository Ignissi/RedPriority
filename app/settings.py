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
OLLAMA_URL = os.getenv("OLLAMA_URL", "")                              # optional open-weights LLM for free-text goals
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5:7b-instruct")
