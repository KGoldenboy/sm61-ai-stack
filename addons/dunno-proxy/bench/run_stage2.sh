#!/usr/bin/env bash
# Stage 2A: sequential A/B/C/C/B/A native-speculation benchmark on ornith.
# Thermal protocol: start <= 50 C, fan 75 %, one GPU engine at a time.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ADDON_DIR="$(cd "$HERE/.." && pwd)"
STACK_DIR="$(cd "$ADDON_DIR/../.." && pwd)"
OUT_DIR="$ADDON_DIR/.runtime/stage2_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$OUT_DIR"

PORT="${SM61_BENCH_PORT:-18080}"
CTX="${SM61_BENCH_CTX:-16384}"
MAX_START_TEMP="${SM61_MAX_START_TEMP:-50}"
COOLDOWN_TIMEOUT="${SM61_COOLDOWN_TIMEOUT:-180}"
FAN_PCT="${SM61_FAN_PCT:-75}"
RUN_32K_PROBE="${SM61_RUN_32K_PROBE:-1}"

SERVER_PID=""
FAN_LOCKED=0

stop_server() {
  if [[ -n "$SERVER_PID" ]] && kill -0 "$SERVER_PID" 2>/dev/null; then
    kill "$SERVER_PID" 2>/dev/null || true
    for _ in $(seq 1 20); do
      kill -0 "$SERVER_PID" 2>/dev/null || break
      sleep 0.25
    done
    kill -9 "$SERVER_PID" 2>/dev/null || true
    wait "$SERVER_PID" 2>/dev/null || true
  fi
  SERVER_PID=""
  sleep 1
}

cleanup() {
  stop_server
  if [[ "$FAN_LOCKED" -eq 1 ]] && command -v nvidia-fan-set >/dev/null 2>&1; then
    echo "[thermal] Releasing nvidia-fan-set -> auto"
    nvidia-fan-set auto >/dev/null 2>&1 || true
  fi
}
trap cleanup EXIT INT TERM

wait_gpu_cool() {
  local t0 now temp
  t0=$(date +%s)
  while true; do
    temp=$(nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader,nounits | head -1 | tr -d ' ')
    if [[ "$temp" -le "$MAX_START_TEMP" ]]; then
      echo "[thermal] GPU ready at ${temp} C (<= ${MAX_START_TEMP} C)"
      return 0
    fi
    now=$(date +%s)
    if (( now - t0 >= COOLDOWN_TIMEOUT )); then
      echo "[thermal] WARN: cooldown timeout at ${temp} C (proceeding after ${COOLDOWN_TIMEOUT}s)"
      return 0
    fi
    printf "\r[thermal] Cooling GPU: %s C -> target <= %s C... " "$temp" "$MAX_START_TEMP"
    sleep 3
  done
}

VRAM_USED=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1 | tr -d ' ')
if [[ "$VRAM_USED" -gt 400 ]]; then
  echo "ERROR: GPU currently uses ${VRAM_USED} MiB. Stop llama-swap/other GPU jobs first." >&2
  exit 1
fi

if command -v nvidia-fan-set >/dev/null 2>&1; then
  echo "[thermal] Setting fan to ${FAN_PCT}% via nvidia-fan-set"
  if nvidia-fan-set "$FAN_PCT" >/dev/null 2>&1; then
    FAN_LOCKED=1
  else
    echo "[thermal] WARN: nvidia-fan-set failed; continuing without fan lock" >&2
  fi
fi

run_arm() {
  local run_idx="$1"
  local arm="$2"
  local ctx="$3"
  local prompts="$4"
  local log_file="$OUT_DIR/run${run_idx}_${arm}_server.log"
  local out_json="$OUT_DIR/run${run_idx}_${arm}.json"

  wait_gpu_cool

  local cmd=("$STACK_DIR/scripts/run_llama.sh" ornith --port "$PORT" --ctx "$ctx")
  case "$arm" in
    dflash)
      # Default ornith (DFlash 731 MiB).
      ;;
    ngram|ngram32k)
      cmd+=(--no-draft --spec-type ngram-mod --spec-ngram-mod-n-match 12 --spec-ngram-mod-n-min 8 --spec-ngram-mod-n-max 16)
      ;;
    nodraft)
      cmd+=(--no-draft)
      ;;
    *)
      echo "Unknown arm: $arm" >&2
      exit 1
      ;;
  esac

  echo -e "\n=== [Run ${run_idx}] arm=${arm} ctx=${ctx} ==="
  "${cmd[@]}" >"$log_file" 2>&1 &
  SERVER_PID=$!

  python3 "$HERE/bench_stage2_spec.py" \
    --base-url "http://127.0.0.1:${PORT}" \
    --model ornith \
    --arm "$arm" \
    --run-idx "$run_idx" \
    --ctx "$ctx" \
    --prompts "$prompts" \
    --out "$out_json"

  stop_server
}

ORDER=(dflash ngram nodraft nodraft ngram dflash)
for i in "${!ORDER[@]}"; do
  run_arm "$((i + 1))" "${ORDER[$i]}" "$CTX" "code_refactor,fresh_prose"
done

if [[ "$RUN_32K_PROBE" -eq 1 ]]; then
  run_arm 7 "ngram32k" 32768 "code_refactor" || echo "[probe32k] Failed/OOM at 32K (see run7_ngram32k_server.log)"
fi

python3 - "$OUT_DIR" <<'PY'
import glob
import json
import statistics
import sys
from collections import defaultdict

out_dir = sys.argv[1]
files = sorted(glob.glob(f"{out_dir}/run*.json"))
by_arm_prompt = defaultdict(list)
for fp in files:
    with open(fp, encoding="utf-8") as f:
        d = json.load(f)
    for pname, m in d["prompts"].items():
        by_arm_prompt[(d["arm"], pname)].append(m)

print("\n================ STAGE 2A SUMMARY (A/B/C/C/B/A) ================")
print(f"{'ARM':<10} {'PROMPT':<14} {'DECODE_MED':>10} {'TTFT_MED':>9} {'ACCEPT':>8} {'VRAM_MiB':>9} {'PEAK_C':>7} {'SHAs'}")
summary = {}
for (arm, pname), rows in sorted(by_arm_prompt.items()):
    dec = round(statistics.median(r["decode_tok_s"] for r in rows), 2)
    ttfts = [r["ttft_s"] for r in rows if r["ttft_s"] is not None]
    ttft = round(statistics.median(ttfts), 3) if ttfts else 0.0
    accs = [r["draft_accept_rate"] for r in rows if r["draft_accept_rate"] is not None]
    acc_s = f"{statistics.median(accs):.3f}" if accs else "-"
    vram = max((r["gpu"].get("peak_vram_mib", 0) for r in rows), default=0)
    peak_c = max((r["gpu"].get("peak_temp_c", 0) for r in rows), default=0)
    shas = sorted({r["output_sha256_12"] for r in rows})
    print(f"{arm:<10} {pname:<14} {dec:>8.2f}/s {ttft:>8.3f}s {acc_s:>8} {vram:>8}M {peak_c:>6}C {','.join(shas)}")
    summary[f"{arm}:{pname}"] = {
        "decode_tok_s_median": dec,
        "ttft_s_median": ttft,
        "draft_accept_median": round(statistics.median(accs), 3) if accs else None,
        "peak_vram_mib": vram,
        "peak_temp_c": peak_c,
        "output_sha256_12_set": shas,
    }

with open(f"{out_dir}/summary.json", "w", encoding="utf-8") as f:
    json.dump(summary, f, indent=2)
print(f"\nSanitized summary saved to: {out_dir}/summary.json")
PY
