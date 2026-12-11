#!/usr/bin/env bash
# Run the missing Extensa 16K/32K post-x16 baselines under the cooperative GPU lease.
# Prompts are generated from mixed docs (not one repeated file).
# This script does not start any other engine and does not modify system settings.
set -euo pipefail

STACK="${STACK_DIR:-$HOME/apps/sm61-ai-stack}"
EXT="${EXTENSA_DIR:-$HOME/apps/extensa}"
BIN="${EXTENSA_BIN:-$EXT/build/extensa}"
MODEL="${EXTENSA_MODEL:-${QWEN4_ROOT:-$HOME/apps/qwen4-nvme}/extensa/qwen4-35b-a3b-nvfp4}"
DFLASH="${EXTENSA_DFLASH:-${QWEN4_ROOT:-$HOME/apps/qwen4-nvme}/extensa/qwen4-35b-a3b-dflash2}"
P16="${PROMPT16:-/tmp/opencode/extensa-bench/prompt16k-mixed.txt}"
P32="${PROMPT32:-/tmp/opencode/extensa-bench/prompt32k-mixed.txt}"
OUT="${OUT_DIR:-/tmp/opencode/extensa-bench}"
LOCK="$STACK/scripts/with-gpu-lock.sh"
GEN="$STACK/scripts/make-extensa-prompts.py"

test -x "$BIN" || { echo "missing binary: $BIN" >&2; exit 1; }
test -x "$LOCK" || { echo "missing GPU lock: $LOCK" >&2; exit 1; }
test -x "$GEN" || { echo "missing prompt generator: $GEN" >&2; exit 1; }
mkdir -p "$OUT"
if [[ ! -f "$P16" || ! -f "$P32" ]]; then
  python3 "$GEN" "$OUT"
fi
test -f "$P16" || { echo "missing 16K prompt: $P16" >&2; exit 1; }
test -f "$P32" || { echo "missing 32K prompt: $P32" >&2; exit 1; }

heavy=$(ps -eo stat=,comm= 2>/dev/null | awk '$1 !~ /^T/ && $2 ~ /^(cc1plus|cc1|g\+\+|gcc|ninja|cmake|make|llama-cli)$/ {print $2}' | sort -u | tr '\n' ' ')
if [[ -n "$heavy" ]]; then
  echo "refusing: heavy CPU process present: $heavy" >&2
  exit 79
fi
if ps -o stat=,pcpu= -C tumblerd 2>/dev/null | awk '$1 !~ /^T/ && $2 > 50 {f=1} END {exit !f}'; then
  echo "refusing: tumblerd is above 50% CPU; pause it before benchmarking" >&2
  exit 79
fi

run() {
  local ctx="$1" prompt="$2" log="$3"
  echo "=== Extensa ctx=$ctx $(date -Is) ==="
  "$LOCK" env \
    EXTENSA_CPU_THREADS=4 \
    EXTENSA_DISABLE_THP_PIN="${EXTENSA_DISABLE_THP_PIN:-1}" \
    LD_LIBRARY_PATH="$HOME/cuda-12.8/lib64" \
    "$BIN" generate "$MODEL" \
      --dflash "$DFLASH" \
      --prompt-file "$prompt" \
      --ctx "$ctx" \
      --max-tokens 256 \
      --temp 0 \
      --profile 2>&1 | tee "$log"
}

run 16384 "$P16" "$OUT/extensa-16k-int8.log"
run 32768 "$P32" "$OUT/extensa-32k-int8.log"
