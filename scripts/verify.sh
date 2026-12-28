#!/usr/bin/env bash
# Lightweight sanity check: binaries, configs, model manifest, GPU, scripts.
# With --lite only checks llama.cpp-stock llama-server, llama-swap config, scripts, GPU.
# Does not start any model or run a benchmark.
set -euo pipefail
STACK_DIR="$(cd "$(dirname "$0")/.." && pwd)"
HOME_DIR="${HOME:?HOME is not set}"
APPS_ROOT="${APPS_ROOT:-$HOME/apps}"
LITE=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --lite) LITE=1; shift ;;
    -h|--help) sed -n '2,5p' "$0"; exit 0 ;;
    *) echo "unknown option: $1" >&2; exit 2 ;;
  esac
done
fail=0
ok() { printf '  OK   %s\n' "$*"; }
warn() { printf '  WARN %s\n' "$*"; }
bad() { printf '  MISS %s\n' "$*"; fail=1; }

echo "[verify] stack=$STACK_DIR apps=$APPS_ROOT"
if (( LITE )); then
  echo "[verify] lite binaries"
  bin="$APPS_ROOT/llama-dflash2/build/bin/llama-server"
  [[ -x "$bin" ]] && ok "$bin" || bad "$bin"
  echo "[verify] configs"
  cfg="$STACK_DIR/configs/llama-swap.yaml"
  [[ -e "$cfg" ]] && ok "$cfg" || bad "$cfg (run scripts/render-configs.sh)"
else
  STRATA_DIR="${STRATA_DIR:-$APPS_ROOT/strata-qwen4}"
  if [[ ! -x "$STRATA_DIR/build-q4lite/strata" && -x "$APPS_ROOT/strata-qwen4-0177/build-q4lite/strata" ]]; then STRATA_DIR="$APPS_ROOT/strata-qwen4-0177"; fi
  POLYSTRATA_DIR="${POLYSTRATA_DIR:-$APPS_ROOT/polystrata}"
  if [[ ! -x "$POLYSTRATA_DIR/build-sm61-mmq/strata-poly" && -x "$APPS_ROOT/polystrata-main/build-sm61-mmq/strata-poly" ]]; then POLYSTRATA_DIR="$APPS_ROOT/polystrata-main"; fi
  echo "[verify] binaries"
  for bin in \
    "$APPS_ROOT/llama-dflash2/build/bin/llama-server" \
    "$APPS_ROOT/llama-qwen4/build/bin/llama-server" \
    "$STRATA_DIR/build-q4lite/strata" \
    "$POLYSTRATA_DIR/build-sm61-mmq/strata-poly" \
    "$APPS_ROOT/TTI/sd.cpp-sm61/build-sm61/bin/sd-cli" \
    "$APPS_ROOT/TTI/sd.cpp-sm61/build-sm61/bin/sd-server" \
    "$APPS_ROOT/TTI/sd.cpp/build-cuda/bin/sd-cli" \
    "$APPS_ROOT/TTI/sd.cpp/build-cuda/bin/sd-server"; do
    [[ -x "$bin" ]] && ok "$bin" || bad "$bin"
  done
  if [[ -x "$APPS_ROOT/llama-qwen4/build/bin/llama-quantize" ]]; then ok "llama-quantize"; elif [[ -x "$APPS_ROOT/llama-qwen4/build-quant/bin/llama-quantize" ]]; then ok "llama-quantize (build-quant)"; else bad "llama-quantize"; fi
  [[ -x "$APPS_ROOT/kindi/.venv/bin/python" ]] && ok "Kindi venv" || warn "Kindi venv missing (optional)"
  [[ -x "$APPS_ROOT/ASR/parakeet.cpp/build/libparakeet.so" ]] && ok "parakeet" || warn "parakeet missing (optional)"
  if [[ -x "$APPS_ROOT/OCR/build-fa72/bin/llama-server" ]]; then
    ok "OCR llama-server (build-fa72)"
  elif [[ -x "$APPS_ROOT/OCR/build-mmq/bin/llama-server" ]]; then
    ok "OCR llama-server (build-mmq fallback)"
  else
    warn "OCR build missing (optional)"
  fi
  [[ -x "$APPS_ROOT/TTS/newModels/tts/audio.cpp/build-cuda-sm61/bin/audiocpp_server" ]] && ok "audiocpp_server" || warn "audiocpp_server missing (optional)"

  echo "[verify] configs"
  for cfg in "$STACK_DIR"/configs/strata/*.json "$STACK_DIR"/configs/polystrata/*.json; do
    [[ -e "$cfg" ]] && ok "$cfg" || warn "not rendered: $cfg (run scripts/render-configs.sh)"
  done
  [[ -e "$HOME_DIR/.kindi/kindi.conf" ]] && ok "Kindi config" || warn "Kindi config missing"

  echo "[verify] models.lock"
  python3 - <<PY
import json, os, sys
lock=json.load(open('$STACK_DIR/models.lock'))
missing=[]
for m in lock['models']:
    if m['status'] in ('direct','verify'):
        p=os.path.expanduser('~/'+m['dest'])
        if not os.path.exists(p): missing.append((m['role'],p))
print(f'  {len(lock["models"])} entries; {len(missing)} direct/verify paths missing')
for role,p in missing[:20]: print('  MISS',role,p)
PY
fi

echo "[verify] scripts"
while IFS= read -r -d '' f; do
  bash -n "$f" || fail=1
done < <(find "$STACK_DIR/scripts" -type f -name '*.sh' -print0)
ok "bash syntax"

echo "[verify] gpu"
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=name,memory.total,memory.used,memory.free --format=csv,noheader
else
  warn "nvidia-smi not found"
fi

if (( fail )); then
  echo "[verify] FAIL"; exit 1
fi
echo "[verify] OK (no model started)"
