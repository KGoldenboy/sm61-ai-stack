#!/usr/bin/env bash
# Extensa sm_61 profiling sweep (2 runs, fixed prompt, phase-column comparison).
set -u
BIN="${BIN:-$HOME/apps/extensa/build/extensa}"
MODEL="${MODEL:-${QWEN4_ROOT:-$HOME/apps/qwen4-nvme}/extensa/qwen4-35b-a3b-nvfp4}"
DFLASH="${DFLASH:-${QWEN4_ROOT:-$HOME/apps/qwen4-nvme}/extensa/qwen4-35b-a3b-dflash2}"
PROMPT="$(dirname "$0")/benchmark_prompt.txt"
OUT="${OUT:-/tmp/extensa-bench}"
mkdir -p "$OUT"
export LD_LIBRARY_PATH=$HOME/cuda-12.8/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
for i in 1 2; do
  EXTENSA_DISABLE_THP_PIN=1 EXTENSA_CPU_THREADS=4 \
    "$BIN" generate "$MODEL" --dflash "$DFLASH" --prompt-file "$PROMPT" \
    --ctx 131072 --max-tokens 224 --temp 0 --profile >"$OUT/run$i.out" 2>"$OUT/run$i.log"
  echo "== run$i done $(date +%H:%M:%S)"
done
grep -hE '^\[extensa\] (prefill|decode)|^\[dflash2 ms/round\]|^\[verify|^\[joins' "$OUT"/run*.log
