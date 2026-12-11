#!/usr/bin/env bash
# A/B the ec6aa0a decode PCIe staging on Extensa 16K/32K.
# The actual ec6aa0a knob is EXTENSA_DECODE_PCIE_MIN_CNT (default 4); 0 disables
# the decode PCIe staging path. This script does not run until invoked.
set -euo pipefail

STACK="${STACK_DIR:-$HOME/apps/sm61-ai-stack}"
EXT="${EXTENSA_EC6AA0A_DIR:-$HOME/apps/extensa-ec6aa0a}"
BIN="${EXTENSA_EC6AA0A_BIN:-$EXT/build/extensa}"
MODEL="${EXTENSA_MODEL:-${QWEN4_ROOT:-$HOME/apps/qwen4-nvme}/extensa/qwen4-35b-a3b-nvfp4}"
DFLASH="${EXTENSA_DFLASH:-${QWEN4_ROOT:-$HOME/apps/qwen4-nvme}/extensa/qwen4-35b-a3b-dflash2}"
P16="${PROMPT16:-/tmp/opencode/extensa-bench/prompt16k-mixed.txt}"
P32="${PROMPT32:-/tmp/opencode/extensa-bench/prompt32k-mixed.txt}"
OUT="${OUT_DIR:-/tmp/opencode/extensa-bench}"
LOCK="$STACK/scripts/with-gpu-lock.sh"
GEN="$STACK/scripts/make-extensa-prompts.py"

test -x "$BIN" || { echo "missing ec6aa0a binary: $BIN" >&2; exit 1; }
test -x "$LOCK" || { echo "missing GPU lock: $LOCK" >&2; exit 1; }
mkdir -p "$OUT"
[[ -f "$P16" && -f "$P32" ]] || python3 "$GEN" "$OUT"

run() {
  local ctx="$1" prompt="$2" pcie="$3" log="$4"
  for i in $(seq 1 30); do
    t=$(nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader | tr -d ' ')
    echo "=== cooldown ctx=$ctx pcie=$pcie temp=${t}C ==="
    [[ "$t" -le 55 ]] && break
    sleep 10
  done
  echo "=== ec6aa0a ctx=$ctx decode_pcie_min_cnt=$pcie $(date -Is) ==="
  "$LOCK" env \
    EXTENSA_CPU_THREADS=4 \
    EXTENSA_DISABLE_THP_PIN=1 \
    EXTENSA_DECODE_PCIE_MIN_CNT="$pcie" \
    LD_LIBRARY_PATH="$HOME/cuda-12.8/lib64" \
    "$BIN" generate "$MODEL" \
      --dflash "$DFLASH" \
      --prompt-file "$prompt" \
      --ctx "$ctx" \
      --kv-mode int8 \
      --prefix-cache-disk-mib 0 \
      --max-tokens 256 \
      --temp 0 \
      --profile 2>&1 | tee "$log"
}

run 16384 "$P16" 4 "$OUT/ec6aa0a-16k-pcie4.log"
run 16384 "$P16" 0 "$OUT/ec6aa0a-16k-pcie0.log"
run 32768 "$P32" 0 "$OUT/ec6aa0a-32k-pcie0.log"
