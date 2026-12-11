#!/usr/bin/env bash
# Phonon FR TTS: CUDA when the GPU has room, CPU streaming otherwise.
# Usage: tts-phonon.sh out.wav "text"
set -euo pipefail

AUDIO_HOME="${AUDIO_HOME:-$HOME/apps/TTS/newModels/tts/audio.cpp}"
CLI="${AUDIOCPP_CLI:-$AUDIO_HOME/build-gradium-cohere/bin/audiocpp_cli}"
MODEL="${PHONON_MODEL:-$AUDIO_HOME/models/Gradium-Phonon-GGUF/40m-fr}"
OUT="${1:?usage: tts-phonon.sh out.wav \"text\"}"
TEXT="${2:?usage: tts-phonon.sh out.wav \"text\"}"

free="$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | head -n 1 || true)"
backend=()
if [[ "${free:-0}" =~ ^[0-9]+$ ]] && (( free >= 250 )); then
  backend=(--backend cuda --mode streaming)
else
  backend=(--backend cpu --mode streaming)
fi

exec "$CLI" --task tts --family gradium_phonon --model "$MODEL" \
  "${backend[@]}" --threads 4 --text "$TEXT" --out "$OUT" --log
