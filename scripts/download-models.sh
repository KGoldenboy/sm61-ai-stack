#!/usr/bin/env bash
# Download models from models.lock. Direct/verify entries use Hugging Face;
# search/derived entries print the manual step.
# Usage: ./scripts/download-models.sh [--list] [--only PREFIX] [--dry-run]
set -euo pipefail

STACK_DIR="$(cd "$(dirname "$0")/.." && pwd)"
LOCK="$STACK_DIR/models.lock"
HOME_DIR="${HOME:?HOME is not set}"
LIST=0
ONLY=""
DRY=0
CHECK=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --list) LIST=1; shift ;;
    --only) ONLY="${2:?value required}"; shift 2 ;;
    --only=*) ONLY="${1#*=}"; shift ;;
    --dry-run) DRY=1; shift ;;
    --check) CHECK=1; shift ;;
    -h|--help) sed -n '2,5p' "$0"; exit 0 ;;
    *) echo "unknown option: $1" >&2; exit 2 ;;
  esac
done

if (( CHECK )); then
  python3 - "$LOCK" <<'PY'
import json, sys
lock=json.load(open(sys.argv[1])); bad=[]
for m in lock['models']:
    if m.get('status') in ('direct','verify'):
        if not m.get('revision'): bad.append((m['role'],'missing revision'))
        if m.get('status')=='direct' and not m.get('sha256'): bad.append((m['role'],'missing sha256'))
for role, why in bad: print(f'[check] {role}: {why}')
print(f'[check] {len(lock["models"])} entries; {len(bad)} problems')
sys.exit(1 if bad else 0)
PY
  exit $?
fi

python3 - "$LOCK" "$ONLY" <<'PY' > /tmp/sm61-models.tsv
import json, sys
lock, only = sys.argv[1], sys.argv[2]
for m in json.load(open(lock))['models']:
    if only and not m['role'].startswith(only):
        continue
    print('|'.join(str(m.get(k,'')).replace('|','/') for k in ('role','status','repo','file','dest','search','recipe','revision','sha256')))
PY

if (( LIST )); then
  column -t -s '|' /tmp/sm61-models.tsv
  exit 0
fi

HF_CMD=""
if command -v hf >/dev/null 2>&1; then HF_CMD="hf"; elif command -v huggingface-cli >/dev/null 2>&1; then HF_CMD="huggingface-cli"; fi

while IFS='|' read -r role status repo file dest search recipe revision sha256; do
  [[ -n "$role" ]] || continue
  case "$status" in
    direct|verify)
      local_dest="$HOME_DIR/$dest"
      if [[ -e "$local_dest" ]]; then
        echo "[skip] $role exists: $local_dest"; continue
      fi
      if [[ -z "$HF_CMD" || -z "$repo" || -z "$file" ]]; then
        echo "[manual] $role -> $local_dest"; [[ -n "$search" ]] && echo "         $search"; continue
      fi
      mkdir -p "$(dirname "$local_dest")"
      echo "[download] $role <- $repo/$file"
      [[ -n "$revision" ]] || echo "[warn] $role is not pinned to a revision; set revision in models.lock" >&2
      (( DRY )) && continue
      hf_args=(download "$repo" "$file" --local-dir "$(dirname "$local_dest")")
      [[ -z "$revision" ]] || hf_args+=(--revision "$revision")
      if ! $HF_CMD "${hf_args[@]}"; then
        echo "[warn] download failed; verify the exact file in https://huggingface.co/$repo/tree/main" >&2
        continue
      fi
      [[ -e "$local_dest" ]] || {
        found="$(find "$(dirname "$local_dest")" -type f -name "$(basename "$local_dest")" | head -n 1 || true)"
        [[ -n "$found" ]] && mv "$found" "$local_dest"
      }
      if [[ -n "$sha256" ]]; then
        echo "$sha256  $local_dest" | sha256sum -c - || { echo "[error] hash mismatch: $role" >&2; exit 1; }
      fi
      ;;
    search)
      echo "[manual] $role -> $HOME_DIR/$dest"; [[ -n "$search" ]] && echo "         $search" ;;
    derived)
      echo "[derived] $role -> $HOME_DIR/$dest"; [[ -n "$recipe" ]] && echo "          $recipe" ;;
    *)
      echo "[skip] $role status=$status" ;;
  esac
done < /tmp/sm61-models.tsv

rm -f /tmp/sm61-models.tsv
echo "[download] done (manual/derived entries above)"
