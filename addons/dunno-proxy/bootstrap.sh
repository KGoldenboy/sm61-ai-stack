#!/usr/bin/env bash
# Clone the pinned DUNNO Engine source used by the optional proxy add-on.
# No upstream source is committed to this repository.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
if [[ -f "$HERE/.env" ]]; then source "$HERE/.env"; else source "$HERE/env.example"; fi

PIN="dab1208b3d517b212a08603a6dc5857da0615461"
DRY_RUN=0
for arg in "$@"; do
  case "$arg" in
    --dry-run) DRY_RUN=1 ;;
    -h|--help)
      sed -n '2,3p' "$0" | sed 's/^# \{0,1\}//'
      exit 0
      ;;
    *) echo "unknown option: $arg" >&2; exit 2 ;;
  esac
done

command -v git >/dev/null 2>&1 || { echo "git is required" >&2; exit 1; }

echo "[dunno] vendor: $DUNNO_VENDOR_DIR"
echo "[dunno] pin:    $PIN (Apache-2.0, https://github.com/lotar/dunno-engine)"

if [[ ! -d "$DUNNO_VENDOR_DIR/.git" ]]; then
  if (( DRY_RUN )); then
    echo "[dunno] would clone https://github.com/lotar/dunno-engine"
    exit 0
  fi
  mkdir -p "$(dirname "$DUNNO_VENDOR_DIR")"
  git clone https://github.com/lotar/dunno-engine "$DUNNO_VENDOR_DIR"
fi

if (( DRY_RUN )); then
  echo "[dunno] would checkout $PIN"
  exit 0
fi

if ! git -C "$DUNNO_VENDOR_DIR" rev-parse --verify "${PIN}^{commit}" >/dev/null 2>&1; then
  git -C "$DUNNO_VENDOR_DIR" fetch origin "$PIN"
fi
git -C "$DUNNO_VENDOR_DIR" checkout --detach "$PIN"

actual="$(git -C "$DUNNO_VENDOR_DIR" rev-parse HEAD)"
if [[ "$actual" != "$PIN" ]]; then
  echo "pin mismatch: expected $PIN, got $actual" >&2
  exit 1
fi
echo "[dunno] ready: $actual"
