#!/usr/bin/env bash
# Проверка RedPriority с моделью по API (OpenRouter, qwen/qwen3.8-27b). Нужен только Docker.
#   bash CHECK_OPENROUTER.sh <ключ sk-or-...>          — 15 случаев проверки модели (≈ 3–6 мин), отчёт в native-checks/
#   bash CHECK_OPENROUTER.sh <ключ sk-or-...> full     — все 55 случаев
#   bash CHECK_OPENROUTER.sh <ключ sk-or-...> stand    — стенд с этой моделью: http://localhost:8011 (своя база, проект rp-openrouter)
#   bash CHECK_OPENROUTER.sh <ключ sk-or-...> down     — остановить этот стенд
set -euo pipefail
key="${1:-}"; mode="${2:-focus}"
[[ "$key" == sk-or-* ]] || { echo "Первым аргументом — ключ OpenRouter (начинается с sk-or-)"; exit 1; }
cd "$(dirname "$0")"
url=https://openrouter.ai/api/v1; model="${RP_OR_MODEL:-qwen/qwen3.8-27b}"
image="$(sed -n 's/^ *image: *\(redpriority:[^ ]*\) *$/\1/p' docker-compose.yml | head -n 1)"
case "$mode" in
  focus|full)
    docker image inspect "$image" >/dev/null 2>&1 || docker compose build app
    mkdir -p native-checks
    docker run --rm -i --user "$(id -u):$(id -g)" -v "$PWD:/srv:ro" -v "$PWD/native-checks:/reports" -w /srv \
      -e LLM_PROVIDER=openai -e LLM_URL="$url" -e LLM_API_KEY="$key" -e LLM_MODEL="$model" \
      -e LLM_TIMEOUT=120 -e LLM_REQUIRED=0 -e PYTHONDONTWRITEBYTECODE=1 -e PYTHONPATH=/srv \
      "$image" python -u tools/check_native_llm.py $([[ "$mode" == focus ]] && echo --focus) ;;
  stand)
    LLM_URL="$url" LLM_API_KEY="$key" LLM_MODEL="$model" LLM_TIMEOUT=120 PORT=127.0.0.1:8011 \
      docker compose -p rp-openrouter up --build -d db app
    echo "Стенд с $model: http://localhost:8011 · логи: docker compose -p rp-openrouter logs -f app" ;;
  down) docker compose -p rp-openrouter down ;;
  *) echo "Режим: focus (по умолчанию) · full · stand · down"; exit 1 ;;
esac
