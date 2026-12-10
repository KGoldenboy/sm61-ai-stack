#!/bin/bash
# Warm-server Reverb timings: N requests through audiocpp_server, per-request latency.
# Usage: warm_bench.sh <audiocpp_server> [n]
set -eu
SRV="${1:?path to audiocpp_server}"
N="${2:-6}"
HERE="$(cd "$(dirname "$0")" && pwd)"
OUT="$HERE/out"; mkdir -p "$OUT"

TXT_EN="$(cat "$HERE/../test.txt")"
"$SRV" --config "$HERE/server.json" > "$OUT/server.log" 2>&1 &
SRVPID=$!
trap 'kill $SRVPID 2>/dev/null' EXIT

for i in $(seq 1 40); do
  curl -sf http://127.0.0.1:8095/health >/dev/null 2>&1 && break
  sleep 1
done
curl -sf http://127.0.0.1:8095/health >/dev/null || { echo "server never became healthy"; tail -20 "$OUT/server.log"; exit 1; }

nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -lms 200 > "$OUT/vram_warm.log" 2>/dev/null &
POLL=$!; trap 'kill $SRVPID $POLL 2>/dev/null' EXIT

echo "warm requests (preset en_female_narrator, same text):"
for i in $(seq 1 "$N"); do
  t=$(curl -s -o "$OUT/warm_$i.wav" -w '%{time_total}' \
    -X POST http://127.0.0.1:8095/v1/audio/speech \
    -H 'Content-Type: application/json' \
    -d "{\"model\":\"reverb\",\"input\":\"$TXT_EN\",\"voice\":\"en_female_narrator\"}")
  dur=$(ffprobe -v error -show_entries format=duration -of default=nw=1:nk=1 "$OUT/warm_$i.wav" 2>/dev/null || echo 0)
  echo "req $i: ${t}s for ${dur}s audio"
done
echo "peak VRAM MiB: $(sort -n "$OUT/vram_warm.log" | tail -1)"
