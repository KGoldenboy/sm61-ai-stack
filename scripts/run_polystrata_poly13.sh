#!/usr/bin/env bash
# Launch the poly.13 sm_61 build with one of the prepared Qwen4 configurations.
# Usage: run_polystrata_poly13.sh [sphere|mtp32k|mtp128k|dmtp32k|dmtp32k-noscreen|isvalorum] [--port PORT] [extra args...]
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
STACK_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
source "$SCRIPT_DIR/check_gpu_free.sh"

POLYSTRATA_DIR="${POLYSTRATA_DIR:-$HOME/apps/polystrata-poly13}"
CONFIG_DIR="$STACK_DIR/configs/polystrata"
MODE="${1:-sphere}"
if [[ $# -gt 0 ]]; then
  case "$MODE" in
    sphere|mtp32k|mtp128k|dmtp32k|dmtp32k-noscreen|isvalorum) shift ;;
    -h|--help)
      sed -n '2,3p' "$0" | sed 's/^# \{0,1\}//'
      exit 0
      ;;
    *) MODE="sphere" ;;
  esac
fi

PORT=8081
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
  sphere)   CFG="$CONFIG_DIR/polystrata-qwen4-poly13-basinkv-sphere-128k.json" ;;
  mtp32k)   CFG="$CONFIG_DIR/polystrata-qwen4-poly13-mtp-32k.json" ;;
  mtp128k)  CFG="$CONFIG_DIR/polystrata-qwen4-poly13-mtp-128k.json" ;;
  dmtp32k)  CFG="$CONFIG_DIR/polystrata-qwen4-poly13-dmtp-32k.json" ;;
  dmtp32k-noscreen) CFG="$CONFIG_DIR/polystrata-qwen4-poly13-dmtp-32k-noscreen.json" ;;
  isvalorum) CFG="$CONFIG_DIR/polystrata-qwen4-isvalorum-iq3s-128k.json" ;;
esac

CUDA_HOME="${CUDA_HOME:-$HOME/cuda-12.8}"
[[ -f "$CFG" ]] || { echo "missing config: $CFG" >&2; exit 1; }
[[ -x "${POLYSTRATA_DIR}/build-sm61-mmq/strata-poly" ]] || {
  echo "missing poly.13 binary; run scripts/build-polystrata-poly13.sh first" >&2
  exit 1
}
export LD_LIBRARY_PATH="$CUDA_HOME/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export STRATA_NO_ARENA_THP=1
export PYTHONPATH="$POLYSTRATA_DIR/terminal${PYTHONPATH:+:$PYTHONPATH}"
check_gpu_free || exit 1

exec /usr/bin/python3 "$POLYSTRATA_DIR/terminal/serve/server.py" \
  --engine strata \
  --config "$CFG" \
  --host 127.0.0.1 \
  --port "$PORT" \
  --no-api-key \
  --offline \
  "${EXTRA[@]}"
