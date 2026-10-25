# RedPriority: API + conveyor + models + the screen, one image.
FROM python:3.11.11-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
WORKDIR /srv

# libgomp: OpenMP runtime for CatBoost / scikit-learn
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*

COPY requirements.lock .
RUN pip install -r requirements.lock

COPY app ./app
COPY artifacts ./artifacts
COPY frontend ./frontend
COPY tools ./tools
RUN python tools/build_frontend.py

# TRAIN=1 retrains the models inside the build (≈2–3 min on a laptop CPU); by default the committed artifacts are used
ARG TRAIN=0
RUN if [ "$TRAIN" = "1" ]; then python -m app.ml.pipeline --n 30000 --trials 20 && rm -rf catboost_info; fi

RUN useradd --system --uid 10001 rp && chown -R rp /srv
USER rp
EXPOSE 8000
HEALTHCHECK --interval=10s --timeout=3s --start-period=30s --retries=6 \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=2).status == 200 else 1)"
CMD ["uvicorn", "app.api.main:app", "--host", "0.0.0.0", "--port", "8000", "--proxy-headers"]
