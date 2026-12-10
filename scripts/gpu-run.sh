#!/usr/bin/env bash
# Garde VRAM commun aux modèles llama-swap : attend jusqu'à 15 s que le moteur
# précédent rende ses MiB, puis exécute la commande demandée.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/check_gpu_free.sh"

min_free_mib="${GPU_MIN_FREE_MIB:-500}"
for _ in $(seq 1 15); do
  if check_gpu_free "$min_free_mib" 2>/dev/null; then
    exec "$@"
  fi
  sleep 1
done

check_gpu_free "$min_free_mib"
exit 1
