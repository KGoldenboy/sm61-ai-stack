#!/usr/bin/env bash
# Main setup: directories -> build -> models -> rendered configs -> verify.
# Usage:
#   ./scripts/bootstrap.sh [--apps-root DIR] [--skip-build] [--with-models] [--dry-run]
set -euo pipefail

STACK_DIR="$(cd "$(dirname "$0")/.." && pwd)"
APPS_ROOT="${APPS_ROOT:-$HOME/apps}"
SKIP_BUILD=0
SKIP_MODELS=1
DRY=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --apps-root) APPS_ROOT="${2:?value required}"; shift 2 ;;
    --apps-root=*) APPS_ROOT="${1#*=}"; shift ;;
    --skip-build) SKIP_BUILD=1; shift ;;
    --skip-models) SKIP_MODELS=1; shift ;;
    --with-models) SKIP_MODELS=0; shift ;;
    --dry-run) DRY=1; shift ;;
    -h|--help) sed -n '2,7p' "$0"; exit 0 ;;
    *) echo "unknown option: $1" >&2; exit 2 ;;
  esac
done

export APPS_ROOT
mkdir -p "$APPS_ROOT" "$APPS_ROOT/TTI/models" "$APPS_ROOT/qwen4-nvme/obliteratus"

run() {
  printf '[bootstrap] '; printf '%q ' "$@"; echo
  (( DRY )) || "$@"
}

for cmd in git cmake nvidia-smi python3; do
  command -v "$cmd" >/dev/null 2>&1 || { echo "missing: $cmd" >&2; exit 1; }
done
if [[ -z "${CUDA_HOME:-}" ]]; then
  for c in /usr/local/cuda-12.8 /usr/local/cuda "$HOME/cuda-12.8" "$HOME/cuda"; do
    [[ -x "$c/bin/nvcc" ]] && { export CUDA_HOME="$c"; break; }
  done
fi
[[ -n "${CUDA_HOME:-}" ]] || { echo "CUDA_HOME not found; install CUDA 12.8 or set CUDA_HOME" >&2; exit 1; }

if (( ! SKIP_BUILD )); then
  run "$STACK_DIR/scripts/build-all.sh"
fi
run "$STACK_DIR/scripts/render-configs.sh"
if (( ! SKIP_MODELS )); then
  run "$STACK_DIR/scripts/download-models.sh"
fi
run "$STACK_DIR/scripts/verify.sh"
echo "[bootstrap] done"
