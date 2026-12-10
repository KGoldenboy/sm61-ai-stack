#!/usr/bin/env bash
# Render @HOME@ / @STACK_DIR@ / @LUKS_MOUNT@ placeholders into usable configs.
set -euo pipefail
STACK_DIR="$(cd "$(dirname "$0")/.." && pwd)"
HOME_DIR="${HOME:?HOME is not set}"
LUKS_MOUNT="${LUKS_MOUNT:-/mnt/backup}"

render() {
  local src="$1" dst="$2"
  sed -e "s#@HOME@#${HOME_DIR}#g" \
      -e "s#@STACK_DIR@#${STACK_DIR}#g" \
      -e "s#@LUKS_MOUNT@#${LUKS_MOUNT}#g" "$src" > "$dst"
  printf '[render] %s -> %s\n' "$src" "$dst"
}

for src in "$STACK_DIR"/configs/strata/*.json.in "$STACK_DIR"/configs/polystrata/*.json.in; do
  [[ -e "$src" ]] || continue
  render "$src" "${src%.in}"
done

[[ -f "$STACK_DIR/configs/llama-swap.yaml.in" ]] && \
  render "$STACK_DIR/configs/llama-swap.yaml.in" "$STACK_DIR/configs/llama-swap.yaml"
[[ -f "$STACK_DIR/tts/gguf_reverb/server.json.in" ]] && \
  render "$STACK_DIR/tts/gguf_reverb/server.json.in" "$STACK_DIR/tts/gguf_reverb/server.json"

mkdir -p "$HOME_DIR/.kindi"
render "$STACK_DIR/configs/kindi/kindi.conf" "$HOME_DIR/.kindi/kindi.conf"

echo "[render] done"
