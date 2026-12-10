#!/usr/bin/env bash
# Launch Qwen4-35B-A3B-OBLITERATED-UD-IQ4_XS (PersonneAdmin) on GTX 1080 (8 GB VRAM).
# Usage: ./run_qwen4.sh [strata-obliteratus|strata] [--port PORT] [extra args...]
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
STACK_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
source "$SCRIPT_DIR/check_gpu_free.sh"

STRATA_DIR="${STRATA_DIR:-$HOME/apps/strata-qwen4}"
CONFIG="${CONFIG:-$STACK_DIR/configs/strata/strata-qwen4-obliteratus.json}"

MODE="${1:-strata-obliteratus}"
if [[ $# -gt 0 ]]; then
  case "$MODE" in
    strata-obliteratus|strata-uncensored|strata) shift ;;
    -h|--help)
      sed -n '2,3p' "$0" | sed 's/^# \{0,1\}//'
      exit 0
      ;;
    *) MODE="strata-obliteratus" ;;
  esac
fi

PORT=8080
EXTRA=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --port)
      PORT="${2:?--port requires a value}"
      shift 2
      ;;
    --port=*)
      PORT="${1#--port=}"
      shift
      ;;
    *)
      EXTRA+=("$1")
      shift
      ;;
  esac
done

case "$MODE" in
  strata-obliteratus|strata-uncensored|strata)
    export STRATA_NO_ARENA_THP=1
    export STRATA_I8_PASCAL_GRID="${STRATA_I8_PASCAL_GRID:-0}"
    # pcie-frac 0 is in the config; keep the old tail-skip off (the pair cancels).
    export STRATA_ROUTE_TAIL_SKIP="${STRATA_ROUTE_TAIL_SKIP:-0}"
    export PYTHONPATH="$STRATA_DIR/terminal${PYTHONPATH:+:$PYTHONPATH}"
    [[ -f "$CONFIG" ]] || "$STACK_DIR/scripts/render-configs.sh"
    check_gpu_free || exit 1
    exec /usr/bin/python3 "$STRATA_DIR/terminal/serve/server.py" \
      --engine strata \
      --config "$CONFIG" \
      --host 127.0.0.1 \
      --port "$PORT" \
      --no-api-key \
      --offline \
      "${EXTRA[@]}"
    ;;
esac
