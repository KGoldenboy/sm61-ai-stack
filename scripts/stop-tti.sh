#!/usr/bin/env bash
# llama-swap cmdStop pour TTI : run_tti.sh exec sd-server, donc ${PID} est le
# leader du groupe. On tue le groupe, puis on rend le ventilo au firmware.
set -u

pid="${1:?usage: stop-tti.sh <pid>}"

kill -TERM -- "-$pid" 2>/dev/null || kill -TERM "$pid" 2>/dev/null || true
for _ in $(seq 1 100); do
  kill -0 "$pid" 2>/dev/null || break
  sleep 0.1
done
if kill -0 "$pid" 2>/dev/null; then
  kill -KILL -- "-$pid" 2>/dev/null || kill -KILL "$pid" 2>/dev/null || true
fi

if [[ "$(cat /tmp/sd-server.pid 2>/dev/null || true)" == "$pid" ]]; then
  rm -f /tmp/sd-server.pid /tmp/sd-server-profile
fi

sudo -n /usr/local/sbin/nvidia-fan-set auto >/dev/null 2>&1 || true
exit 0
