#!/usr/bin/env bash
# Refuse to start a heavy engine when less than min_free_mib (default 500 MiB) of VRAM is free,
# or when TTI sd-server is running in the background.
# Source this file; it defines check_gpu_free() and does not execute anything.
check_gpu_free() {
  local min_free_mib="${1:-500}"
  if [[ "${ALLOW_SD_SERVER:-0}" != "1" ]] && pgrep -x sd-server >/dev/null 2>&1; then
    echo "Erreur: sd-server (TTI) est actuellement actif en arrière-plan." >&2
    echo "Arrêtez-le d'abord avec : run-tti.sh stop" >&2
    return 1
  fi
  command -v nvidia-smi >/dev/null 2>&1 || return 0
  local line total used free_mib
  line=$(nvidia-smi --query-gpu=memory.total,memory.used --format=csv,noheader,nounits 2>/dev/null | head -n 1) || return 0
  [ -n "$line" ] || return 0
  total=${line%%,*}
  used=${line#*,}
  total=${total//[[:space:]]/}
  used=${used//[[:space:]]/}
  [[ "$total" =~ ^[0-9]+$ && "$used" =~ ^[0-9]+$ ]] || return 0
  free_mib=$((total - used))
  if (( free_mib < min_free_mib )); then
    echo "Erreur: ${free_mib} MiB de VRAM libre seulement (seuil ${min_free_mib} MiB)." >&2
    echo "Arrêtez l'autre moteur GPU lourd avant de lancer celui-ci." >&2
    return 1
  fi
  return 0
}
