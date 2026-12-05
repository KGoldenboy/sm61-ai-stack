#!/usr/bin/env bash
# usage: ./run.sh gemma | aurum   (args après le nom = passe-plat, ex. --mmproj ...)
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
STACK_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
KOBOLD_DIR="${KOBOLD_DIR:-$HOME/apps/koboldcpp}"
cd "$KOBOLD_DIR"
source "$SCRIPT_DIR/check_gpu_free.sh"
case "${1:-gemma}" in
  gemma)  conf="$STACK_DIR/configs/kobold/gemma-4-12b.txt" ;;
  aurum)  conf="$STACK_DIR/configs/kobold/aurum-2b.txt" ;;
  *) sed -n '2p' "$STACK_DIR"/configs/kobold/*.txt; echo "usage: $0 {gemma|aurum}"; exit 1 ;;
esac
shift || true
args=( $(grep -vE '^[[:space:]]*(#|$)' "$conf") )   # word-split all non-comment lines

LUKS_MOUNT="${LUKS_MOUNT:-/mnt/backup}"
for token in "${args[@]}" "$@"; do
  val="${token#*=}"
  if [[ -L "$val" && ! -e "$val" ]]; then
    target="$(readlink "$val" || true)"
    if [[ "$target" == "$LUKS_MOUNT"* ]]; then
      echo "Erreur: disque externe LUKS non monté ($LUKS_MOUNT) pour '$val'." >&2
      echo "Déverrouillez et montez le disque externe de sauvegarde avant de relancer." >&2
      exit 1
    fi
  fi
done

check_gpu_free || exit 1
exec "${KOBOLD_BIN:-$KOBOLD_DIR/koboldcpp-linux-x64}" "${args[@]}" "$@"
