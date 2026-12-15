#!/usr/bin/env bash
# Supervise one backend + DUNNO proxy as a single llama-swap model process.
# Usage:
#   run_with_dunno.sh --proxy-port PORT --ctx CTX --compact-limit LIMIT \
#     --model-profile generic|qwen4_moe|inkling2 --model-name LABEL \
#     [--loop-guard 0|1] [--startup-timeout SEC] -- <backend_cmd...>
set -euo pipefail

STACK_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
RUN_SH="$STACK_DIR/addons/dunno-proxy/run.sh"

PROXY_PORT=""
CTX=""
COMPACT_LIMIT=""
MODEL_PROFILE=""
MODEL_NAME=""
LOOP_GUARD=0
STARTUP_TIMEOUT=180

while [[ $# -gt 0 ]]; do
  case "$1" in
    --proxy-port) PROXY_PORT="${2:?value required}"; shift 2 ;;
    --ctx) CTX="${2:?value required}"; shift 2 ;;
    --compact-limit) COMPACT_LIMIT="${2:?value required}"; shift 2 ;;
    --model-profile) MODEL_PROFILE="${2:?value required}"; shift 2 ;;
    --model-name) MODEL_NAME="${2:?value required}"; shift 2 ;;
    --loop-guard) LOOP_GUARD="${2:?value required}"; shift 2 ;;
    --startup-timeout) STARTUP_TIMEOUT="${2:?value required}"; shift 2 ;;
    -h|--help) sed -n '2,5p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    --) shift; break ;;
    *) echo "unknown option: $1" >&2; exit 2 ;;
  esac
done

[[ -n "$PROXY_PORT" && -n "$CTX" && -n "$COMPACT_LIMIT" && -n "$MODEL_PROFILE" && -n "$MODEL_NAME" ]] || {
  echo "missing required option; use --help" >&2; exit 2;
}
(( $# > 0 )) || { echo "missing -- <backend_cmd...>" >&2; exit 2; }
has_backend_port=0
for arg in "$@"; do
  if [[ "$arg" == *"__BACKEND_PORT__"* ]]; then
    has_backend_port=1
    break
  fi
done
if (( ! has_backend_port )); then
  echo "[dunno-wrap] backend command must contain __BACKEND_PORT__" >&2
  exit 2
fi
case "$MODEL_PROFILE" in
  generic|qwen4_moe|inkling2) ;;
  *) echo "invalid --model-profile: $MODEL_PROFILE" >&2; exit 2 ;;
esac
case "$LOOP_GUARD" in
  0|1) ;;
  *) echo "invalid --loop-guard: $LOOP_GUARD" >&2; exit 2 ;;
esac

port_in_use() {
  python3 - "$1" <<'PY'
import socket, sys
s = socket.socket()
try:
    s.bind(("127.0.0.1", int(sys.argv[1])))
except OSError:
    sys.exit(0)
finally:
    s.close()
sys.exit(1)
PY
}

INTERNAL_PORT=$((PROXY_PORT + 10000))
if (( INTERNAL_PORT > 65000 )); then
  INTERNAL_PORT="$(python3 - <<'PY'
import socket
s = socket.socket()
s.bind(("127.0.0.1", 0))
print(s.getsockname()[1])
s.close()
PY
)"
fi
if port_in_use "$INTERNAL_PORT"; then
  echo "[dunno-wrap] internal port $INTERNAL_PORT is already in use" >&2
  exit 1
fi

BACKEND_CMD=()
for arg in "$@"; do
  BACKEND_CMD+=("${arg//__BACKEND_PORT__/$INTERNAL_PORT}")
done

BACKEND_PID=""
PROXY_PID=""
CLEANED=0

cleanup() {
  if (( CLEANED )); then return 0; fi
  CLEANED=1
  trap - EXIT INT TERM
  local pid alive
  for pid in "$PROXY_PID" "$BACKEND_PID"; do
    [[ -n "$pid" ]] || continue
    kill -TERM -- "-$pid" 2>/dev/null || kill -TERM "$pid" 2>/dev/null || true
  done
  for _ in $(seq 1 30); do
    alive=0
    for pid in "$PROXY_PID" "$BACKEND_PID"; do
      if [[ -n "$pid" ]] && kill -0 "$pid" 2>/dev/null; then alive=1; fi
    done
    (( alive == 0 )) && break
    sleep 0.2
  done
  for pid in "$PROXY_PID" "$BACKEND_PID"; do
    [[ -n "$pid" ]] || continue
    kill -9 -- "-$pid" 2>/dev/null || kill -9 "$pid" 2>/dev/null || true
  done
  wait 2>/dev/null || true
}
trap cleanup EXIT INT TERM

set +m  # keep the background child out of its own group so setsid never forks
if command -v setsid >/dev/null 2>&1; then
  setsid "${BACKEND_CMD[@]}" >&2 &
else
  ( "${BACKEND_CMD[@]}" ) >&2 &
fi
BACKEND_PID=$!

deadline=$((SECONDS + STARTUP_TIMEOUT))
while true; do
  if curl -fsS --max-time 2 "http://127.0.0.1:${INTERNAL_PORT}/health" >/dev/null 2>&1 \
     || curl -fsS --max-time 2 "http://127.0.0.1:${INTERNAL_PORT}/v1/models" >/dev/null 2>&1; then
    break
  fi
  if ! kill -0 "$BACKEND_PID" 2>/dev/null; then
    wait "$BACKEND_PID" 2>/dev/null || true
    echo "[dunno-wrap] backend exited before becoming ready" >&2
    exit 1
  fi
  if (( SECONDS >= deadline )); then
    echo "[dunno-wrap] backend not ready after ${STARTUP_TIMEOUT}s" >&2
    exit 1
  fi
  sleep 0.5
done

(
  export SM61_IGNORE_DOTENV=1
  export BACKEND_HOST=127.0.0.1 BACKEND_PORT="$INTERNAL_PORT"
  export PROXY_HOST=127.0.0.1 PROXY_PORT="$PROXY_PORT"
  export SM61_CTX="$CTX" SM61_COMPACT_LIMIT="$COMPACT_LIMIT"
  export SM61_MODEL_PROFILE="$MODEL_PROFILE" MODEL_NAME="$MODEL_NAME"
  export SM61_LOOP_GUARD="$LOOP_GUARD" SM61_MODE=minimal
  exec "$RUN_SH"
) &
PROXY_PID=$!

status=0
wait -n "$PROXY_PID" "$BACKEND_PID" || status=$?
exit "$status"
