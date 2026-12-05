#!/usr/bin/env bash
# Configure un swapfile de 16 Go sur NVMe (ext4) et vm.swappiness=10 pour sécuriser
# les lancements avec 15+ GiB de RAM pinned (Strata / PolyStrata 128K).
set -euo pipefail

if [[ $EUID -ne 0 ]]; then
  echo "Usage: sudo ./scripts/swap-16g.sh" >&2
  exit 1
fi

SWAPFILE="/swapfile"
SYSCTL_CONF="/etc/sysctl.d/99-llm-swappiness.conf"

if ! swapon --show=NAME --noheadings | grep -qx "$SWAPFILE"; then
  if [[ ! -f "$SWAPFILE" ]]; then
    echo "[setup_swap_16g] Création de $SWAPFILE (16 Go)..."
    fallocate -l 16G "$SWAPFILE" || dd if=/dev/zero of="$SWAPFILE" bs=1M count=16384 status=progress
    chmod 600 "$SWAPFILE"
    mkswap "$SWAPFILE"
  else
    chmod 600 "$SWAPFILE"
  fi
  swapon "$SWAPFILE"
else
  echo "[setup_swap_16g] $SWAPFILE est déjà actif."
fi

if ! grep -qE '^/swapfile\s' /etc/fstab; then
  echo "/swapfile none swap defaults 0 0" >> /etc/fstab
  echo "[setup_swap_16g] Entrée ajoutée dans /etc/fstab."
fi

echo "vm.swappiness=10" > "$SYSCTL_CONF"
sysctl -w vm.swappiness=10

echo ""
free -h
swapon --show
sysctl vm.swappiness
