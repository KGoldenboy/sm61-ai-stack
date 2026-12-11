#!/usr/bin/env bash
# Cooperative GPU lease for a single benchmark/run.
# It does NOT stop other users' processes and it is not NVIDIA exclusive mode.
# It refuses to start if the GPU or CPU is busy, and aborts if a foreign GPU
# compute app appears. `setsid -w` keeps the lease alive for the whole command.
# Usage: with-gpu-lock.sh <command> [args...]
set -euo pipefail

LOCK="${GPU_LOCK:-/tmp/opencode/gpu.lock}"
mkdir -p "$(dirname "$LOCK")"
exec 9>"$LOCK"
flock -n 9 || { echo "gpu-lock: another run holds $LOCK" >&2; exit 75; }

top_cpu() {
  ps -eo pcpu=,comm= --sort=-pcpu 2>/dev/null | head -5 | tr '\n' ';'
}

check_cpu() {
  local heavy
  heavy=$(ps -eo stat=,comm= 2>/dev/null | awk '$1 !~ /^T/ && $2 ~ /^(cc1plus|cc1|g\+\+|gcc|ninja|cmake|make|llama-cli)$/ {print $2}' | sort -u | tr '\n' ' ')
  if [[ -n "$heavy" ]]; then
    echo "gpu-lock: heavy CPU process present: $heavy" >&2
    return 1
  fi
  if ps -o stat=,pcpu= -C tumblerd 2>/dev/null | awk '$1 !~ /^T/ && $2 > 50 {f=1} END {exit !f}'; then
    echo "gpu-lock: tumblerd is above 50% CPU; pause it before benchmarking" >&2
    return 1
  fi
  echo "gpu-lock: load1=$(cut -d' ' -f1 /proc/loadavg) top=[$(top_cpu)]" >&2
}

check_idle() {
  local used apps
  used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -n1 | tr -d ' ')
  if [[ -z "$used" || "$used" -gt 100 ]]; then
    echo "gpu-lock: GPU not idle (${used:-?} MiB used)" >&2
    return 1
  fi
  apps=$(nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader || true)
  if [[ -n "$apps" ]]; then
    echo "gpu-lock: compute apps present:" >&2
    echo "$apps" >&2
    return 1
  fi
}

descendants() {
  local parent="$1" kids k
  echo "$parent"
  kids=$(ps -o pid= --ppid "$parent" 2>/dev/null || true)
  for k in $kids; do descendants "$k"; done
}

kill_tree() {
  local parent="$1" sig="${2:-TERM}" kids k
  kids=$(ps -o pid= --ppid "$parent" 2>/dev/null || true)
  for k in $kids; do kill_tree "$k" "$sig"; done
  kill -"$sig" "$parent" 2>/dev/null || true
}

check_cpu || exit 79
check_idle || exit 76

setsid -w "$@" &
child=$!
cleanup() {
  kill_tree "$child" TERM
  sleep 1
  kill_tree "$child" KILL
  wait "$child" 2>/dev/null || true
}
trap cleanup INT TERM EXIT

while kill -0 "$child" 2>/dev/null; do
  state=$(ps -o stat= -p "$child" 2>/dev/null || true)
  [[ "$state" == Z* ]] && break
  allowed=$(descendants "$child" | sort -u)
  foreign=""
  while IFS= read -r line; do
    [[ -z "$line" ]] && continue
    pid="${line%%,*}"
    pid="${pid//[[:space:]]/}"
    if ! grep -qx "$pid" <<<"$allowed"; then
      foreign+="$line"$'\n'
    fi
  done < <(nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader || true)
  if [[ -n "$foreign" ]]; then
    if kill -0 "$child" 2>/dev/null; then
      echo "gpu-lock: foreign GPU process detected:" >&2
      printf '%s' "$foreign" >&2
      exit 78
    fi
    break
  fi
  sleep 2
done

status=0
wait "$child" || status=$?
echo "gpu-lock: done status=$status load1=$(cut -d' ' -f1 /proc/loadavg) top=[$(top_cpu)]" >&2
trap - EXIT INT TERM
exit "$status"
