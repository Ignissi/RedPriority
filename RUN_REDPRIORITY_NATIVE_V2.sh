#!/usr/bin/env bash
# RedPriority native GPU launcher (llama-server on the host + the app in Docker). No changes to UI, ML weights or Docker installation.
set -euo pipefail
rp_mode="${1:-help}"
rp_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$rp_root"
# This release must coexist with the stands on 8004/8005, including shells with old RP_* exports.
rp_project="redpriority-v1-12"
rp_app_port=8010
rp_image="$(sed -n 's/^ *image: *\(redpriority:[^ ]*\) *$/\1/p' "$rp_root/docker-compose.yml" | head -n 1)"   # the tag compose builds
[[ -n "$rp_image" ]] || { printf 'Не найден образ приложения в docker-compose.yml\n' >&2; exit 1; }
rp_log_dir="$rp_root/native-checks"
rp_selection="$rp_log_dir/selected-model.json"
rp_port="${RP_NATIVE_PORT:-8081}"
rp_model_name=""   # which model answers is asked from the running server itself (rp_detect), never assumed
rp_label=""
rp_new_model="${RP_QWEN38_MODEL:-$HOME/ai/models/redpriority-qwen38/Qwen3.8-27B-UD-Q4_K_XL.gguf}"
rp_sha="3f227079003add2511437e5b1e94812e363385225bf6a9b47b0054a72bc8b01e"
rp_download="https://huggingface.co/unsloth/Qwen3.8-27B-GGUF/resolve/313447f257f7ebde0b968e4778feef774546ed81/Qwen3.8-27B-UD-Q4_K_XL.gguf"

case "$rp_mode" in
  download38|model38|model|check|app|build|down|logs|status) ;;
  *) printf '%s\n' \
       'Из папки redpriority (где лежит этот файл):' \
       '  bash RUN_REDPRIORITY_NATIVE_V2.sh download38 — скачать Qwen3.8 (можно при работающей Qwen3.5)' \
       '  bash RUN_REDPRIORITY_NATIVE_V2.sh model38    — Qwen3.8 27B на GPU в терминале 1 (основная)' \
       '  bash RUN_REDPRIORITY_NATIVE_V2.sh model      — прежняя Qwen3.5 27B на GPU (только для сравнения)' \
       '  bash RUN_REDPRIORITY_NATIVE_V2.sh check      — 55 случаев; --focus: 15; --compare-tiles: сравнение чтения' \
       '  bash RUN_REDPRIORITY_NATIVE_V2.sh app        — только v1_12 на localhost:8010; Qwen на 8081 уже работает' \
       '  bash RUN_REDPRIORITY_NATIVE_V2.sh status     — контейнеры только v1_12' \
       '  bash RUN_REDPRIORITY_NATIVE_V2.sh logs       — лог приложения только v1_12' \
       '  bash RUN_REDPRIORITY_NATIVE_V2.sh down       — остановить только v1_12, сохранив базу и Qwen'
     exit 0 ;;
esac
for rp_file in docker-compose.yml Dockerfile app/llm.py tools/check_native_llm.py; do
  [[ -f "$rp_file" ]] || { printf 'Нет %s. Перейдите в папку redpriority, где лежит этот файл.\n' "$rp_file" >&2; exit 1; }
done
mkdir -p "$rp_log_dir"

rp_download38() {
  mkdir -p "$(dirname "$rp_new_model")"
  command -v curl >/dev/null || { printf 'Нужен curl для скачивания.\n' >&2; exit 1; }
  command -v sha256sum >/dev/null || { printf 'Нужен sha256sum для проверки файла.\n' >&2; exit 1; }
  if [[ ! -f "$rp_new_model" ]]; then
    printf 'Скачиваем Qwen3.8-27B-UD-Q4_K_XL (~17.6 ГБ). Прерванная загрузка продолжится при повторном запуске.\n'
    curl --fail --location --retry 3 --connect-timeout 30 --continue-at - \
      --output "$rp_new_model.part" "$rp_download"
    printf '%s  %s\n' "$rp_sha" "$rp_new_model.part" | sha256sum --check -
    mv "$rp_new_model.part" "$rp_new_model"
  else
    printf 'Проверяем уже скачанные веса.\n'
    printf '%s  %s\n' "$rp_sha" "$rp_new_model" | sha256sum --check -
  fi
  printf 'Веса готовы: %s\n' "$rp_new_model"
}
if [[ "$rp_mode" == download38 ]]; then rp_download38; exit 0; fi
if [[ "$rp_mode" == model38 ]]; then rp_download38; fi

if [[ "$rp_mode" == check || "$rp_mode" == app || "$rp_mode" == build ]] && [[ -f "$rp_selection" ]]; then
  rp_config="$(python3 - "$rp_selection" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
assert d['alias'] in ('redpriority-qwen35-q4', 'redpriority-qwen38-udq4xl')
assert isinstance(d['port'], int) and 1024 <= d['port'] <= 65535
for k in ('alias', 'label', 'port'):
    v = str(d[k])
    assert '\n' not in v and '\r' not in v
    print(v)
PY
  )"
  mapfile -t rp_values <<< "$rp_config"
  rp_model_name="${rp_values[0]}"; rp_label="${rp_values[1]}"; rp_port="${rp_values[2]}"
fi
if [[ "$rp_mode" == model38 ]]; then
  rp_model_name="redpriority-qwen38-udq4xl"; rp_label="Qwen3.8-27B-UD-Q4_K_XL"
elif [[ "$rp_mode" == model ]]; then
  rp_model_name="redpriority-qwen35-q4"; rp_label="Qwen3.5-27B-Q4_K_M"
fi
rp_url="http://host.docker.internal:${rp_port}/v1"
command -v docker >/dev/null || { printf 'Docker не найден.\n' >&2; exit 1; }
rp_sudo=()
if ! docker info >/dev/null 2>&1; then rp_sudo=(sudo); fi
"${rp_sudo[@]}" docker info >/dev/null

rp_compose() {
  "${rp_sudo[@]}" env PORT="127.0.0.1:$rp_app_port" \
    LLM_URL="$rp_url" LLM_MODEL="$rp_model_name" LLM_LABEL="$rp_label" \
    LLM_PROVIDER=openai LLM_REQUIRED=1 LLM_TIMEOUT=120 LLM_START_WAIT=60 LLM_WARM_ENABLED=0 \
    docker compose -p "$rp_project" -f "$rp_root/docker-compose.yml" "$@"
}
case "$rp_mode" in
  down) rp_compose down; exit 0 ;;
  logs) rp_compose logs -f app; exit 0 ;;
  status) rp_compose ps; exit 0 ;;
esac
if [[ "$rp_mode" == build ]]; then rp_compose build app; exit 0; fi

# Which model is really answering on the port: asked from llama-server itself (its --alias), from inside Docker — the
# same way the app reaches it. A note left by an earlier launch in another folder is never trusted over the server.
rp_detect() {
  local alias
  alias="$("${rp_sudo[@]}" docker run --rm --add-host host.docker.internal:host-gateway "$rp_image" python -c "
import json, urllib.request
try:
    d = json.load(urllib.request.urlopen('http://host.docker.internal:${rp_port}/v1/models', timeout=5))
    print(d['data'][0]['id'])
except Exception as e:
    print('')
" 2>/dev/null | tail -n 1)"
  if [[ -z "$alias" ]]; then
    printf 'На порту %s модель не отвечает. Сначала в терминале 1: bash RUN_REDPRIORITY_NATIVE_V2.sh model38 и дождитесь «server is listening».\n' "$rp_port" >&2
    exit 1
  fi
  rp_model_name="$alias"
  case "$alias" in
    redpriority-qwen38-udq4xl) rp_label="Qwen3.8-27B-UD-Q4_K_XL" ;;
    redpriority-qwen35-q4)     rp_label="Qwen3.5-27B-Q4_K_M" ;;
    *)                         rp_label="$alias" ;;
  esac
  printf 'Модель, которая сейчас отвечает на порту %s: %s\n' "$rp_port" "$rp_label"
  [[ "$alias" == redpriority-qwen38-udq4xl ]] || printf 'Это не Qwen3.8. Для Qwen3.8: Ctrl+C в терминале 1, затем bash RUN_REDPRIORITY_NATIVE_V2.sh model38\n'
}

if [[ "$rp_mode" == model || "$rp_mode" == model38 ]]; then
  rp_bin="${RP_LLAMA_SERVER:-$HOME/ai/lab/src/llama.cpp-vanilla/build/bin/llama-server}"
  if [[ "$rp_mode" == model38 ]]; then
    rp_model="$rp_new_model"
  else
    rp_model="${RP_MODEL:-$HOME/ai/models/redpriority-qwen27b/models--lmstudio-community--Qwen3.5-27B-GGUF/snapshots/3b2745e699b00222112360a39f8854bf62774c1a/Qwen3.5-27B-Q4_K_M.gguf}"
  fi
  [[ -x "$rp_bin" ]] || { printf 'Не найден llama-server: %s\n' "$rp_bin" >&2; exit 1; }
  [[ -r "$rp_model" ]] || { printf 'Не найдены веса: %s\n' "$rp_model" >&2; exit 1; }
  rp_devices="$("$rp_bin" --list-devices 2>&1)"
  printf '%s\n' "$rp_devices"
  [[ "$rp_devices" == *"CUDA0:"* ]] || { printf 'CUDA0 отсутствует.\n' >&2; exit 1; }
  rp_compose build app
  rp_host="$(rp_compose run --rm --no-deps -T app python -c 'import socket; print(socket.gethostbyname("host.docker.internal"))')"
  python3 - "$rp_host" "$rp_port" "$rp_selection" "$rp_model_name" "$rp_label" "$rp_model" <<'PY'
import ipaddress, json, os, socket, sys
host, port = str(ipaddress.IPv4Address(sys.argv[1].strip())), int(sys.argv[2])
assert 1024 <= port <= 65535
with socket.socket() as s:
    try: s.bind((host, port))
    except OSError as exc:
        raise SystemExit(f'Адрес {host}:{port} занят или недоступен: {exc}. Остановите прежнюю Qwen через Ctrl+C в её терминале.')
path, alias, label, model = sys.argv[3:]
with open(path+'.tmp', 'w') as f:
    json.dump({'alias': alias, 'label': label, 'port': port, 'path': model}, f)
os.replace(path+'.tmp', path)
PY
  printf '\nМодель: %s\nВеса: %s\nАдрес: http://%s:%s\nТерминал оставить открытым.\n' "$rp_label" "$rp_model" "$rp_host" "$rp_port"
  "$rp_bin" -m "$rp_model" --device CUDA0 -ngl 999 -fa on -fit off \
    -c 8192 -b 512 -ub 256 -np 1 --threads 16 \
    --jinja --reasoning off --chat-template-kwargs '{"enable_thinking":false}' \
    --alias "$rp_model_name" --host "$rp_host" --port "$rp_port" --metrics -lv 4 \
    2>&1 | tee "$rp_log_dir/${rp_model_name}-$(date +%Y%m%d-%H%M%S).log"
  exit 0
fi

if [[ "$rp_mode" == check ]]; then
  "${rp_sudo[@]}" docker image inspect "$rp_image" >/dev/null 2>&1 || rp_compose build app
  rp_detect
  "${rp_sudo[@]}" docker run --rm -i \
    --add-host host.docker.internal:host-gateway \
    --user "$(id -u):$(id -g)" \
    -v "$rp_root:/srv:ro" -v "$rp_log_dir:/reports" -w /srv \
    -e LLM_PROVIDER=openai -e LLM_URL="$rp_url" -e LLM_MODEL="$rp_model_name" \
    -e LLM_LABEL="$rp_label" -e LLM_TIMEOUT=120 -e LLM_REQUIRED=0 \
    -e PYTHONDONTWRITEBYTECODE=1 -e PYTHONPATH=/srv \
    "$rp_image" python -u tools/check_native_llm.py "${@:2}"
  exit 0
fi

rp_compose build app
rp_detect
rp_compose up -d --wait db
rp_compose up -d --force-recreate --no-deps --wait --wait-timeout 120 app
printf '\nСайт: http://localhost:%s/?build=1.4.12\nПроект Docker: %s\nМодель: %s. Терминал модели оставить открытым.\n' "$rp_app_port" "$rp_project" "$rp_label"
rp_compose exec -T app python - "${rp_image#redpriority:}" <<'PY'
import json, sys, urllib.request
expected = sys.argv[1]   # the version compose built — the one tag in docker-compose.yml, never a number typed here
health = None
for path in ['/health', '/api/ai/status']:
    with urllib.request.urlopen('http://127.0.0.1:8000'+path, timeout=8) as response:
        result=json.load(response)
    print(path, json.dumps(result, ensure_ascii=False))
    if path == '/health': health = result
    if path.endswith('/status') and result.get('state') != 'ok':
        raise SystemExit('Связь приложения с Qwen не подтверждена.')
with urllib.request.urlopen('http://127.0.0.1:8000/', timeout=8) as response:
    page = response.read().decode('utf-8')
if not health or health.get('app_version') != expected or 'id="rp-online-code"' not in page:
    raise SystemExit(f'Версия страницы не совпала: ожидается {expected} со встроенным кодом подключения, сервер отдаёт {health and health.get("app_version")}.')
if f'data-rp-build="{health.get("ui_build")}"' not in page:
    raise SystemExit('Отпечаток страницы не совпал с сервером.')
print(f'Страница {expected} проверена: код подключения встроен, сборка', health['ui_build'])
PY
