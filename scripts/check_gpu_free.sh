#!/usr/bin/env bash
# Refuse to start a heavy engine when less than min_free_mib (default 500 MiB) of VRAM is free,
# or when TTI sd-server is running in the background.
# Source this file; it defines check_gpu_free() and does not execute anything.
check_gpu_free() {
  local min_free_mib="${1:-500}"
  if [[ "${ALLOW_SD_SERVER:-0}" != "1" ]] && pgrep -x sd-server >/dev/null 2>&1; then
    # TTI's warm server keeps a ~644 MiB CUDA context; Extensa/Strata leave
    # <150 MiB of margin on this card, so TTI_AUTOSTOP=1 hands the GPU over.
    if [[ "${TTI_AUTOSTOP:-0}" == "1" ]]; then
      echo "[gpu] sd-server (TTI) actif : arrêt pour libérer la VRAM (TTI_AUTOSTOP=1)." >&2
      "${TTI_DIR:-$HOME/apps/TTI}/run_tti.sh" stop >/dev/null 2>&1 || true
      for _ in $(seq 1 50); do
        pgrep -x sd-server >/dev/null 2>&1 || break
        sleep 0.1
      done
      if pgrep -x sd-server >/dev/null 2>&1; then
        echo "[gpu] sd-server n'a pas répondu à SIGTERM." >&2
        return 1
      fi
    else
      echo "Erreur: sd-server (TTI) est actuellement actif en arrière-plan." >&2
      echo "Arrêtez-le d'abord avec : ${TTI_DIR:-$HOME/apps/TTI}/run_tti.sh stop  (ou TTI_AUTOSTOP=1)" >&2
      return 1
    fi
  fi
  command -v nvidia-smi >/dev/null 2>&1 || return 0
  local line total used free_mib
  if ! line=$(nvidia-smi --query-gpu=memory.total,memory.used --format=csv,noheader,nounits 2>/dev/null | head -n 1); then
    echo "Erreur: nvidia-smi ne répond pas (driver NVIDIA non chargé, ou nvidia_rs actif)." >&2
    echo "Rechargez le driver 580 avant de lancer un moteur GPU." >&2
    return 1
  fi
  if [ -z "$line" ]; then
    echo "Erreur: nvidia-smi ne renvoie aucune carte (driver NVIDIA non chargé, ou nvidia_rs actif)." >&2
    return 1
  fi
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
