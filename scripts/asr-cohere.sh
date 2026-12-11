#!/usr/bin/env bash
# Cohere Transcribe 2.0 fallback ASR. Nano Q8_0 by default, 2B with COHERE_MODEL=2b.
# Usage: asr-cohere.sh audio.wav [out_prefix]
set -euo pipefail

AUDIO_HOME="${AUDIO_HOME:-$HOME/apps/TTS/newModels/tts/audio.cpp}"
CLI="${AUDIOCPP_CLI:-$AUDIO_HOME/build-gradium-cohere/bin/audiocpp_cli}"
AUDIO="${1:?usage: asr-cohere.sh audio.wav [out_prefix]}"
PREFIX="${2:-${AUDIO%.*}}"

case "${COHERE_MODEL:-nano}" in
  2b|full) MODEL="$AUDIO_HOME/models/Cohere-Transcribe-2-GGUF/cohere-transcribe-2.0-q8_0.gguf" ;;
  *)       MODEL="$AUDIO_HOME/models/Cohere-Transcribe-2-GGUF/cohere-transcribe-2.0-nano-q8_0.gguf" ;;
esac

lang=()
[[ -z "${COHERE_LANG:-}" ]] || lang=(--language "$COHERE_LANG")

exec "$CLI" --task asr --family cohere_asr2 --model "$MODEL" \
  --backend "${COHERE_BACKEND:-cuda}" --threads 8 --audio "$AUDIO" "${lang[@]}" \
  --words-out "${PREFIX}.words.json" --text-out "${PREFIX}.txt" --log
