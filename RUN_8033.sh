#!/usr/bin/env bash
# Linux: the same host-network Docker launch as the working stand, with persistent data.
set -euo pipefail
cd "$(dirname "$0")"
mode="${1:-start}"
[[ "$mode" == start || "$mode" == check ]] || { echo 'Usage: bash RUN_8033.sh [start|check]'; exit 2; }
docker_cmd=(docker)
if ! docker info >/dev/null 2>&1; then
  docker_cmd=(sudo docker)
  sudo -v
fi
image="${RP_IMAGE:-redpriority:1.4.13}"
if ! "${docker_cmd[@]}" image inspect "$image" >/dev/null 2>&1; then
  "${docker_cmd[@]}" build -t "$image" .
fi
if [[ "$mode" == start ]]; then
  python3 - <<'PY'
import socket
with socket.socket() as sock:
    try:
        sock.bind(('127.0.0.1', 8033))
    except OSError:
        raise SystemExit('Порт 8033 занят. Остановите предыдущий запуск на 8033 через Ctrl+C; другие стенды не трогайте.')
PY
fi
key="${LLM_API_KEY:-${KEY:-}}"
if [[ -z "$key" ]]; then
  read -r -s -p 'Ключ API модели (ввод скрыт): ' key
  printf '\n'
fi
[[ -n "$key" ]] || { echo 'Ключ пуст — запуск отменён.'; exit 1; }
umask 077
envfile="$(mktemp)"
trap 'rm -f "$envfile"' EXIT
printf '%s\n' "LLM_API_KEY=$key" > "$envfile"
unset key
mkdir -p .runtime native-checks
if [[ ! -s .runtime/app-secret ]]; then
  python3 -c 'import secrets; print(secrets.token_hex(32))' > .runtime/app-secret
fi
printf 'APP_SECRET=%s\n' "$(cat .runtime/app-secret)" >> "$envfile"
proxy="${RP_PROXY:-}"
args=(run --rm -i --network host --user "$(id -u):$(id -g)" --env-file "$envfile"
  -v "$PWD/app:/srv/app:ro" -v "$PWD/frontend:/srv/frontend:ro"
  -v "$PWD/artifacts:/srv/artifacts:ro" -v "$PWD/tools:/srv/tools:ro"
  -v "$PWD/.runtime:/data" -v "$PWD/native-checks:/reports"
  -e DATABASE_URL=sqlite:////data/rp.db
  -e LLM_PROVIDER=openai -e "LLM_URL=${LLM_URL:-https://openrouter.ai/api/v1}"
  -e "LLM_MODEL=${LLM_MODEL:-qwen/qwen3.8-27b}" -e LLM_TIMEOUT=120
  -e LLM_REQUIRED=0 -e LLM_WARM_ENABLED=0
  -e "HTTPS_PROXY=$proxy" -e "HTTP_PROXY=$proxy"
  -e "https_proxy=$proxy" -e "http_proxy=$proxy"
  -e ALL_PROXY= -e all_proxy= -e NO_PROXY=localhost,127.0.0.1 -e no_proxy=localhost,127.0.0.1)
if [[ "$mode" == check ]]; then
  echo '55 случаев на настоящей модели, без кеша. Отчёт: native-checks/'
  "${docker_cmd[@]}" "${args[@]}" "$image" python -u tools/check_native_llm.py --report-dir /reports
else
  echo 'RedPriority: http://localhost:8033 · Swagger: http://localhost:8033/docs'
  echo 'Ctrl+C остановит только этот запуск. Заявки сохранятся в .runtime/.'
  "${docker_cmd[@]}" "${args[@]}" "$image" uvicorn app.api.main:app --host 127.0.0.1 --port 8033
fi
