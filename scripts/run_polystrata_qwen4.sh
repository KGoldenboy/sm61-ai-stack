#!/usr/bin/env bash
# Launch Qwen4-35B-A3B-OBLITERATED-UD-IQ4_XS (PersonneAdmin) via PolyStrata (strata-poly sm_61) on GTX 1080.
# Usage: ./run_polystrata_qwen4.sh [basinkv-dflash2|basinkv|32k] [--port PORT] [extra args...]
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
STACK_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
source "$SCRIPT_DIR/check_gpu_free.sh"

POLYSTRATA_DIR="${POLYSTRATA_DIR:-$HOME/apps/polystrata}"
CONFIG_DIR="$STACK_DIR/configs/polystrata"

MODE="${1:-basinkv-dflash2}"
if [[ $# -gt 0 ]]; then
  case "$MODE" in
    basinkv-dflash2|basinkv|32k) shift ;;
    -h|--help)
      sed -n '2,3p' "$0" | sed 's/^# \{0,1\}//'
      exit 0
      ;;
    *) MODE="basinkv-dflash2" ;;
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
  basinkv-dflash2) CFG="$CONFIG_DIR/polystrata-qwen4-obliteratus.json" ;;
  basinkv)         CFG="$CONFIG_DIR/polystrata-qwen4-obliteratus-basinkv-nodraft.json" ;;
  32k)             CFG="$CONFIG_DIR/polystrata-qwen4-obliteratus-32k.json" ;;
esac

CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-12.8}"
[[ -f "$CFG" ]] || "$STACK_DIR/scripts/render-configs.sh"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export STRATA_NO_ARENA_THP=1
export STRATA_POLY_DF2_QUANT="${STRATA_POLY_DF2_QUANT:-q4_0}"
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
