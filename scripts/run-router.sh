#!/usr/bin/env bash
# Routeur OpenAI unique (:8000) devant les moteurs sm_61 existants.
# Aucun modèle n'est chargé au démarrage ; le swap est à la demande.
set -euo pipefail
STACK_DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "$STACK_DIR"

LLAMA_SWAP="${LLAMA_SWAP:-$(command -v llama-swap || true)}"
[[ -n "$LLAMA_SWAP" ]] || LLAMA_SWAP="$HOME/.local/bin/llama-swap"
[[ -x "$LLAMA_SWAP" ]] || { echo "llama-swap not found; install it or set LLAMA_SWAP" >&2; exit 1; }

CONFIG="${ROUTER_CONFIG:-$STACK_DIR/configs/llama-swap.yaml}"
[[ -f "$CONFIG" ]] || { echo "missing $CONFIG; run scripts/render-configs.sh" >&2; exit 1; }

exec "$LLAMA_SWAP" --config "$CONFIG" --listen "${ROUTER_LISTEN:-127.0.0.1:8000}" "$@"
