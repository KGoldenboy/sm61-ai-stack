#!/usr/bin/env bash
# Run the DUNNO proxy in front of one OpenAI-compatible backend.
# Usage: ./run.sh [--dry-run]
#   SM61_MODE=minimal  (default, :18891)
#   SM61_MODE=consensus (opt-in, :18892)
#   SM61_LOOP_GUARD=1  (patched minimal mode, opt-in)
#   SM61_PRESET=router16k|router32k|long64k|long128k
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
if [[ "${SM61_IGNORE_DOTENV:-0}" != "1" && -f "$HERE/.env" ]]; then
  source "$HERE/.env"
fi
source "$HERE/env.example"

# Explicit preset wins over .env/env.example for context/port/loop-guard.
if [[ -n "${SM61_PRESET:-}" ]]; then
  PRESET_FILE="$HERE/presets/${SM61_PRESET}.env"
  if [[ ! -f "$PRESET_FILE" ]]; then
    echo "unknown SM61_PRESET=$SM61_PRESET; available: router16k router32k long64k long128k" >&2
    exit 2
  fi
  # shellcheck disable=SC1090
  source "$PRESET_FILE"
fi

PIN="2f7bcb8de6b3625740947993c08d28fb73c8cdc4"
MODE="${SM61_MODE:-minimal}"
DRY_RUN=0
for arg in "$@"; do
  case "$arg" in
    --dry-run) DRY_RUN=1 ;;
    -h|--help)
      sed -n '2,5p' "$0" | sed 's/^# \{0,1\}//'
      exit 0
      ;;
    *) echo "unknown option: $arg" >&2; exit 2 ;;
  esac
done

case "$MODE" in
  minimal)   PORT="${PROXY_PORT:-${SM61_PROXY_PORT_MINIMAL:-18891}}" ;;
  consensus) PORT="${PROXY_PORT:-${SM61_PROXY_PORT_CONSENSUS:-18892}}" ;;
  *) echo "SM61_MODE must be minimal or consensus, got: $MODE" >&2; exit 2 ;;
esac

if [[ ! -f "$DUNNO_VENDOR_DIR/proxy/dunno_proxy.py" ]]; then
  echo "upstream proxy not found in $DUNNO_VENDOR_DIR; run ./bootstrap.sh first" >&2
  exit 1
fi
actual="$(git -C "$DUNNO_VENDOR_DIR" rev-parse HEAD 2>/dev/null || true)"
if [[ "$actual" != "$PIN" ]]; then
  echo "vendor pin mismatch: expected $PIN, got ${actual:-<none>}" >&2
  echo "run ./bootstrap.sh to restore the pinned source" >&2
  exit 1
fi

PATCHED="$HERE/.runtime/dunno_proxy_sm61.py"
PATCH_ARGS=()
if [[ "${SM61_LOOP_GUARD:-0}" == "1" ]]; then
  PATCH_ARGS+=(--loop-guard)
fi
if (( DRY_RUN )); then
  echo "[dunno] would prepare sidecar (loop_guard=${SM61_LOOP_GUARD:-0})"
else
  python3 "$HERE/scripts/prepare_sidecar.py" "${PATCH_ARGS[@]}" \
    "$DUNNO_VENDOR_DIR/proxy/dunno_proxy.py" "$PATCHED"
fi
SRC="$PATCHED"

BACKEND="http://${BACKEND_HOST:-127.0.0.1}:${BACKEND_PORT:-18080}"
if (( ! DRY_RUN )); then
  if command -v curl >/dev/null 2>&1; then
    if ! curl -fsS --max-time 2 "$BACKEND/health" >/dev/null 2>&1 \
       && ! curl -fsS --max-time 2 "$BACKEND/v1/models" >/dev/null 2>&1; then
      echo "backend not reachable at $BACKEND (start llama-server or llama-swap first)" >&2
      exit 1
    fi
  else
    echo "[dunno] curl not found; skipping backend preflight" >&2
  fi

  if python3 - "${PROXY_HOST:-127.0.0.1}" "$PORT" <<'PY'
import socket, sys
s = socket.socket()
s.settimeout(0.2)
sys.exit(0 if s.connect_ex((sys.argv[1], int(sys.argv[2]))) == 0 else 1)
PY
  then
    echo "port $PORT is already in use" >&2
    exit 1
  fi
fi

ENV_ARGS=(
  "PROXY_MINIMAL_MODE=$([[ "$MODE" == "minimal" ]] && echo 1 || echo 0)"
  "CONTEXT_COMPACT=1"
  "CONTEXT_COMPACT_STEP=8"
  "CONTEXT_WINDOW=${SM61_CTX:-16384}"
  "CONTEXT_COMPACT_TOKEN_LIMIT=${SM61_COMPACT_LIMIT:-12000}"
)
if [[ -n "${SM61_EFFORT_OVERRIDE:-}" ]]; then
  ENV_ARGS+=("DEFAULT_EFFORT_OVERRIDE=$SM61_EFFORT_OVERRIDE")
fi
if [[ "$MODE" == "consensus" || "${SM61_LOOP_GUARD:-0}" == "1" ]]; then
  ENV_ARGS+=("LOOP_GUARD=1")
else
  ENV_ARGS+=("LOOP_GUARD=0")
fi
if [[ "$MODE" == "consensus" ]]; then
  ENV_ARGS+=(
    "NONTOOL_PY_TOOL=1"
    "PRESUBMIT_SPEC_CRITIQUE=0"
    "PRESUBMIT_AUDIT_ENABLE=0"
    "DISABLE_STUCK_QUORUM=1"
    "ANTI_REPEAT_ON_STUCK=1"
    "STUCK_ESCAPE_N=1"
    "ALLOW_ARBITER=0"
  )
fi

CMD=(
  python3 -u "$SRC"
  --profile mac-metal
  --model-profile "${SM61_MODEL_PROFILE:-generic}"
  --engine-has-0079 0
  --bind "${PROXY_HOST:-127.0.0.1}"
  --port "$PORT"
  --backend "$BACKEND"
  --backend-name "${MODEL_NAME:-ornith}"
)
if [[ "$MODE" == "minimal" ]]; then
  CMD+=(--minimal-mode)
else
  CMD+=(--consensus-mode)
fi
if [[ -n "${SM61_BACKEND_MODEL:-}" ]]; then
  CMD+=(--backend-model "$SM61_BACKEND_MODEL")
fi

echo "[dunno] mode=$MODE pin=$PIN"
echo "[dunno] $BACKEND -> http://${PROXY_HOST:-127.0.0.1}:$PORT (ctx=${SM61_CTX:-16384}, compact=${SM61_COMPACT_LIMIT:-12000})"
if (( DRY_RUN )); then
  printf '[dunno] would exec: env'
  printf ' %q' "${ENV_ARGS[@]}"
  printf ' %q' "${CMD[@]}"
  printf '\n'
  exit 0
fi
exec env "${ENV_ARGS[@]}" "${CMD[@]}"
