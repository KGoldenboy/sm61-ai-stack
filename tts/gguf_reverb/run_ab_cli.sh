#!/bin/bash
# audio.cpp (GGML Q8_0) Reverb A/B jobs: EN/FR preset + EN/FR clone.
# Usage: run_ab_cli.sh <path-to-audiocpp_cli>
set -eu
CLI="${1:?path to audiocpp_cli}"
HERE="$(cd "$(dirname "$0")" && pwd)"
REVERB_HOME="${REVERB_HOME:-$HOME/apps/TTS/newModels/tts}"
MODEL="$HERE/models/reverb-tts-q8_0.gguf"
OUT="$HERE/out"; mkdir -p "$OUT"

TXT_EN="$(cat "$REVERB_HOME/test.txt")"
TXT_FR="$(cat "$REVERB_HOME/test_fr.txt")"
REF_EN="${REF_EN:-$HERE/refs/voice_en.wav}"
REF_FR="${REF_FR:-$HERE/refs/voice_fr.wav}"
REF_EN_TXT="${REF_EN_TXT:-${REF_EN%.wav}.txt}"
REF_FR_TXT="${REF_FR_TXT:-${REF_FR%.wav}.txt}"
[[ -f "$REF_EN" && -f "$REF_FR" ]] || {
  echo "set REF_EN and REF_FR to two 24 kHz mono reference WAVs (with matching .txt)" >&2
  exit 2
}

nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -lms 200 > "$OUT/vram_cli.log" 2>/dev/null &
POLL=$!
trap 'kill $POLL 2>/dev/null' EXIT

run() { # label, extra args...
  local label="$1"; shift
  local t0=$(date +%s.%N)
  "$CLI" --backend cuda --family reverb --model "$MODEL" "$@" > "$OUT/${label}.log" 2>&1
  local t1=$(date +%s.%N)
  echo "$label wall=$(echo "$t1 - $t0" | bc)s"
}

run en_preset --task tts --text "$TXT_EN" \
  --request-option voice_id=en_female_narrator --out "$OUT/audiocpp_en_preset.wav"
run fr_preset --task tts --text "$TXT_FR" \
  --request-option voice_id=fr_female_standard --out "$OUT/audiocpp_fr_preset.wav"
run en_clone --task clon --text "$TXT_EN" --voice-ref "$REF_EN" \
  --request-option "reference_text=$REF_EN_TXT" --request-option language=en \
  --out "$OUT/audiocpp_en_clone.wav"
run fr_clone --task clon --text "$TXT_FR" --voice-ref "$REF_FR" \
  --request-option "reference_text=$REF_FR_TXT" --request-option language=fr \
  --out "$OUT/audiocpp_fr_clone.wav"

echo "peak VRAM MiB: $(sort -n "$OUT/vram_cli.log" | tail -1)"
ls -la "$OUT"/*.wav
