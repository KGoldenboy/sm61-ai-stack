#!/usr/bin/env bash
# Probe VRAM & decode speed of ornith (ngram-mod, no drafter) at 64K and 128K.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ADDON_DIR="$(cd "$HERE/.." && pwd)"
STACK_DIR="$(cd "$ADDON_DIR/../.." && pwd)"
OUT_DIR="$ADDON_DIR/.runtime/ornith_longctx_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$OUT_DIR"

PORT="${SM61_BENCH_PORT:-18080}"
MAX_START_TEMP="${SM61_MAX_START_TEMP:-50}"
SERVER_PID=""
FAN_LOCKED=0

stop_server() {
  if [[ -n "$SERVER_PID" ]] && kill -0 "$SERVER_PID" 2>/dev/null; then
    kill "$SERVER_PID" 2>/dev/null || true
    for _ in $(seq 1 20); do kill -0 "$SERVER_PID" 2>/dev/null || break; sleep 0.25; done
    kill -9 "$SERVER_PID" 2>/dev/null || true
    wait "$SERVER_PID" 2>/dev/null || true
  fi
  SERVER_PID=""
  sleep 1
}

wait_cool() {
  local temp
  for _ in $(seq 1 60); do
    temp=$(nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader,nounits | head -1 | tr -d ' ')
    if [[ "$temp" -le "$MAX_START_TEMP" ]]; then return 0; fi
    printf '\r[thermal] %s C -> <= %s C... ' "$temp" "$MAX_START_TEMP"
    sleep 3
  done
}

cleanup() {
  stop_server
  if [[ "$FAN_LOCKED" -eq 1 ]] && command -v nvidia-fan-set >/dev/null 2>&1; then
    nvidia-fan-set auto >/dev/null 2>&1 || true
  fi
}
trap cleanup EXIT INT TERM

VRAM_USED=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1 | tr -d ' ')
(( VRAM_USED <= 400 )) || { echo "GPU busy (${VRAM_USED} MiB)"; exit 1; }

if command -v nvidia-fan-set >/dev/null 2>&1; then
  nvidia-fan-set 75 >/dev/null 2>&1 && FAN_LOCKED=1 || true
fi

for CTX in 65536 131072; do
  wait_cool
  echo -e "\n=== Probing ornith ngram-mod @ ctx=${CTX} ==="
  "$STACK_DIR/scripts/run_llama.sh" ornith --no-draft --port "$PORT" --ctx "$CTX" \
    --spec-type ngram-mod --spec-ngram-mod-n-match 12 --spec-ngram-mod-n-min 8 --spec-ngram-mod-n-max 16 \
    >"$OUT_DIR/ctx_${CTX}.log" 2>&1 &
  SERVER_PID=$!

  if python3 "$HERE/bench_stage2_spec.py" \
      --base-url "http://127.0.0.1:${PORT}" \
      --model ornith --arm "ngram_${CTX}" --run-idx 1 --ctx "$CTX" \
      --prompts code_refactor --out "$OUT_DIR/ctx_${CTX}.json"; then
    grep -E 'load_tensors|CUDA0|CPU|offloaded|buffer size' "$OUT_DIR/ctx_${CTX}.log" | tail -12 || true
  else
    echo "[probe] ctx=${CTX} failed or OOM (see $OUT_DIR/ctx_${CTX}.log)"
  fi
  stop_server
done
