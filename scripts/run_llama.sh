#!/usr/bin/env bash
# Launch fast uncensored GGUF models via llama-server (sm_61 CUDA, GTX 1080 8 GB).
# Usage:
#   ./run_llama.sh list
#   ./run_llama.sh <profile> [--port PORT] [--ctx N] [--no-draft] [extra llama-server args...]
#
# Examples:
#   ./run_llama.sh spark --reasoning off
#   ./run_llama.sh minicpm5 --port 8085
#   ./run_llama.sh lfm25 --ctx 65536
#   ./run_llama.sh nanbeige --reasoning-budget 0   # borne le <think> (0 = réponse directe)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
source "$SCRIPT_DIR/check_gpu_free.sh"

LLAMA_SERVER="${LLAMA_SERVER:-$HOME/apps/llama-dflash2/build/bin/llama-server}"
MODELS_DIR="${MODELS_DIR:-$HOME/apps/koboldcpp/models}"
LUKS_MOUNT="${LUKS_MOUNT:-/mnt/backup}"

# Registry: profile|model_file|default_ctx|draft_file|spec_type|spec_n_max|mmproj_file|lora_file|extra_flags|description|server
PROFILES=(
  "spark|Spark-X2.6-4B-abliterated-Q4_K_M.gguf|65536|dspark-lite32K-Paretrix-Balanced.gguf|draft-dspark|3|||--reasoning-effort low --spec-draft-p-min 0.75|4.1B spark2_5 Q4_K_M + DSpark-lite32K (209 MiB) n-max3 p-min0.75 (1M native, tool calls)|"
  "minicpm5|MiniCPM5-2B-heretic-abliterated-Q6_K.gguf|32768|MiniCPM5-2B-DSpark-Q8_0.gguf|draft-dspark|7||||2.5B llama Q6_K + DSpark Q8_0 drafter (~100+ tok/s, ultra-low latency)|"
  "minico-m2|Minico-M2-1.7B-Q8_0.gguf|32768|||||||1.7B LFM2.5 reasoning Q8_0 (84-86 tok/s, 2.19 GiB, <think> levels)|"
  "minico-m2.1|Minico-M2.1-1.7B-Q6_K.gguf|32768||||||--no-reasoning-preserve|1.7B LFM3 Minico M2.1 Q6_K (100 tok/s, 1.96 GiB, low/medium/high reasoning)|"
  "unimerge-0.8b|unimerge-0.8b/gguf/Uni-Merge-Qwen3.5-0.8B-DomainMix-16in1-Q8_0.gguf|16384||||unimerge-0.8b/gguf/mmproj-F16.gguf|||0.8B Qwen3.5 16-in-1 Q8_0 + mmproj-F16 (1.6 GiB multimodal, 170 tok/s)|"
  "unimerge-9b|Uni-Merge-Qwen3.5-9B-DomainMix-16in1.i1-IQ4_XS.gguf|16384|Ornith-1.5-9B-DFlash-Q4_K_M.gguf|draft-dflash|3||||9B Qwen3.5 16-in-1 i1-IQ4_XS + Ornith DFlash (60.7/56.2 tok/s, 7.3 GiB)|"
  "dory2|dory2/Dory2.0-4B-Q4_K_M.gguf|32768||||||--override-kv dory2.num_loops=int:2,dory2.recurrent_kv_cache_mode=str:last_loop|4B Dory 2.0 Q4_K_M looped GDP (k=2, 37 tok/s, 3.45 GiB, EN-only)|$HOME/apps/llama-dory2/build-cuda/bin/llama-server"
  "nanbeige|nanbeige4.3-3b/Nanbeige4.3-3B-Q4_K_M.gguf|16384|new-dec26/nanbeige4.3-3b-dflash2/Nanbeige4.3-3B-Dflash2-Q4_K_M.gguf|draft-dflash2|7||||Nanbeige 3B looped Q4_K_M + DFlash2 Q4_K_M n-max7 (code ~55 tok/s, 5163 MiB, accept 0.44)"
  "lfm25|lfm25-8b-abliterated-Q4_K_M.gguf|131072|||||||8.3B/1.5B-active LFM2 MoE Q4_K_M (128K VRAM-resident, EN/FR)"
  "aurum|Aurum-2B-Q8_0.gguf|65536|||||||2B Qwen3.5 Q8_0 (2.2 GiB, 98+ tok/s, KV q8_0 at 64K/128K)"
  "nemotron-bolt|Nemotron-3.5-Bolt-E4B-Heretic-UD-Q4_K_XL.gguf|32768|Nemotron-3.5-Bolt-E4B-MTP-Q8_0.gguf|draft-mtp|4|||--chat-template-kwargs {\"conversational_mode\":true}|Gemma 4 E4B Heretic UD-Q4_K_XL + MTP Q8_0 (94 MiB, FR/EN, tools)"
  "ministral3|Ministral-3-8B-Uncensored.i1-Q4_K_M.gguf|16384|||||||8B Ministral 3 Uncensored i1-Q4_K_M (idiomatic FR/EN, zero CoT)"
  "aion|Aion-1.0-Instruct-2.3B-Uncensored-AD-Q6_K.gguf|32768|||||||2.3B Aion Uncensored AD-Q6_K (zero-think fast EN/FR, LUKS symlink)"
  "ornith|Ornith-1.5-9B-uncensored.i1-IQ4_XS.gguf|16384|Ornith-1.5-9B-DFlash-Q4_K_M.gguf|draft-dflash|5||||9B Qwen3.5 IQ4_XS + DFlash Q4_K_M drafter (coding, agents, reasoning; n-max5 +7.3%, spot-check prose/FR)"
  "ornith-32k|Ornith-1.5-9B-uncensored.i1-IQ4_XS.gguf|32768||||||--spec-type ngram-mod --spec-ngram-mod-n-match 12 --spec-ngram-mod-n-min 8 --spec-ngram-mod-n-max 16|9B Qwen3.5 IQ4_XS + ngram-mod, 32K, 0 MiB drafter (Stage 2A: 86.7 tok/s code, 5,397 MiB)"
  "ornith-64k|Ornith-1.5-9B-uncensored.i1-IQ4_XS.gguf|65536||||||--spec-type ngram-mod --spec-ngram-mod-n-match 12 --spec-ngram-mod-n-min 8 --spec-ngram-mod-n-max 16|9B Qwen3.5 IQ4_XS + ngram-mod, 64K, 0 MiB drafter (Stage 2 probe: 86.8 tok/s code, 6,101 MiB)"
  "ornith-128k|Ornith-1.5-9B-uncensored.i1-IQ4_XS.gguf|131072||||||--spec-type ngram-mod --spec-ngram-mod-n-match 12 --spec-ngram-mod-n-min 8 --spec-ngram-mod-n-max 16|9B Qwen3.5 IQ4_XS + ngram-mod, 128K, 0 MiB drafter (Stage 2 probe: 86.8 tok/s code, 7,509 MiB, ~683 MiB margin)"
  "ornith-vl|Ornith-1.5-9B-uncensored.i1-IQ4_XS.gguf|16384|Ornith-1.5-9B-DFlash-Q4_K_M.gguf|draft-dflash|3|Ornith-1.5-9B-uncensored.mmproj-Q8_0.gguf||-ctkd q4_0 -ctvd q4_0|9B Qwen3.5 IQ4_XS + DFlash Q4_K_M + mmproj Q8_0 (multimodal vision)"
  "twil|TwIL-8B-Q4_K_M-verbose-heretic.gguf|16384||||||--spec-type ngram-mod --spec-ngram-mod-n-match 12 --spec-ngram-mod-n-min 8 --spec-ngram-mod-n-max 16|8.8B Granite 4.2 Heretic Q4_K_M + ngram-mod (cyber, RE, STEM reasoning; KV q8_0 global)"
  "twil-hermes|TwIL-8B-Q4_K_M-verbose-heretic.gguf|16384|||||TwIL-8B-harbor-hermes-lora-F16.gguf|-ctk q4_0 -ctv q4_0|8.8B Granite 4.2 Heretic Q4_K_M + Harbor Hermes LoRA"
  "voltron-1.4|new-dec26/voltron-1.4-mini/voltron-1.4-mini-Q8_0.gguf|32768|||||||2.0B LFM3 Voltron 1.4 Mini Q8_0 (~75 tok/s, 2069 MiB, remplace 1.1)"
  "occ-4b|new-dec26/occ-4b/OCC-4B-Q6_K.gguf|16384|||||||4B OCC-4B Q6_K (RAG/tools, 3981 MiB, ~43 tok/s)"
  "minicpm5-15b|minicpm5-15b/MiniCPM5-15B-A2.5B-Q4_K_M.gguf|16384|minicpm5-15b/MiniCPM5-15B-A2.5B-DSpark.gguf|draft-dspark|4|||--n-cpu-moe 12 --chat-template-kwargs {\"enable_thinking\":false}|15B-A2.5B MoE Q4_K_M + DSpark (39.4 tok/s, 7233 MiB, thinking off)"
  "qwythos-9b|new-dec26/qwythos-9b-v2/Qwythos-9B-v2-MTP-Q4_K_M.gguf|16384||||||--spec-type draft-mtp --spec-draft-n-max 3|Qwen3.5-9B-v2 MTP Q4_K_M (35.2 tok/s, 5913 MiB, FR clean, accept 0.45)"
  "lfm3-atomic|LFM3-1.7B-Uncensored-AD-Q6_K.gguf|32768|||||||1.7B LFM3 Uncensored AD-Q6_K (AtomicChat, LUKS symlink)"
)

print_list() {
  printf "\n%-12s %-7s %s\n" "PROFILE" "CTX" "DESCRIPTION"
  printf "%-12s %-7s %s\n" "------------" "-------" "----------------------------------------------------------------"
  for entry in "${PROFILES[@]}"; do
    IFS='|' read -r prof model ctx draft stype snmax mmproj lora xflags desc server <<< "$entry"
    local missing=()
    [[ -e "$MODELS_DIR/$model" ]] || missing+=("$model")
    [[ -z "$draft" || -e "$MODELS_DIR/$draft" ]] || missing+=("$draft")
    [[ -z "$mmproj" || -e "$MODELS_DIR/$mmproj" ]] || missing+=("$mmproj")
    [[ -z "$lora" || -e "$MODELS_DIR/$lora" ]] || missing+=("$lora")
    local mark=""
    if (( ${#missing[@]} > 0 )); then
      mark=" [missing: ${missing[*]}]"
    fi
    printf "%-12s %-7s %s%s\n" "$prof" "$ctx" "$desc" "$mark"
  done
  echo ""
}

lookup_profile() {
  local want="$1"
  for entry in "${PROFILES[@]}"; do
    IFS='|' read -r prof _ <<< "$entry"
    if [[ "$prof" == "$want" ]]; then
      echo "$entry"
      return 0
    fi
  done
  return 1
}

if [[ "${1:-}" == "list" || "${1:-}" == "-l" || "${1:-}" == "--list" ]]; then
  print_list
  exit 0
fi

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" || -z "${1:-}" ]]; then
  sed -n '2,10p' "$0" | sed 's/^# \{0,1\}//'
  print_list
  exit 0
fi

PROFILE_ARG="$1"
shift

ENTRY="$(lookup_profile "$PROFILE_ARG")" || {
  echo "Erreur: profil inconnu '$PROFILE_ARG'." >&2
  print_list >&2
  exit 1
}

PORT=8082
CTX_OVERRIDE=""
NO_DRAFT=0
EXTRA=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --port)
      PORT="${2:?--port requiert une valeur}"
      shift 2
      ;;
    --port=*)
      PORT="${1#--port=}"
      shift
      ;;
    --ctx|-c|--ctx-size)
      CTX_OVERRIDE="${2:?$1 requiert une valeur}"
      shift 2
      ;;
    --ctx=*|--ctx-size=*)
      CTX_OVERRIDE="${1#*=}"
      shift
      ;;
    --no-draft)
      NO_DRAFT=1
      shift
      ;;
    *)
      EXTRA+=("$1")
      shift
      ;;
  esac
done

IFS='|' read -r PROF MODEL_FILE DEFAULT_CTX DRAFT_FILE SPEC_TYPE SPEC_N_MAX MMPROJ_FILE LORA_FILE XFLAGS DESC SERVER <<< "$ENTRY"
CTX="${CTX_OVERRIDE:-$DEFAULT_CTX}"
SERVER_BIN="${SERVER:-$LLAMA_SERVER}"

if [[ ! -x "$SERVER_BIN" ]]; then
  echo "Erreur: llama-server introuvable ou non exécutable : $SERVER_BIN" >&2
  exit 1
fi

check_file() {
  local path="$MODELS_DIR/$1"
  if [[ -L "$path" && ! -e "$path" ]]; then
    local target
    target="$(readlink "$path" || true)"
    if [[ "$target" == "$LUKS_MOUNT"* ]]; then
      echo "Erreur: disque externe LUKS non monté ($LUKS_MOUNT) pour '$path'." >&2
      echo "Déverrouillez et montez le disque externe de sauvegarde avant de relancer." >&2
      exit 1
    fi
  fi
  if [[ ! -f "$path" ]]; then
    echo "Erreur: fichier modèle introuvable : $path" >&2
    exit 1
  fi
}

check_file "$MODEL_FILE"
[[ -z "$MMPROJ_FILE" ]] || check_file "$MMPROJ_FILE"
[[ -z "$LORA_FILE" ]] || check_file "$LORA_FILE"

CMD=(
  "$SERVER_BIN"
  -m "$MODELS_DIR/$MODEL_FILE"
  -c "$CTX"
  # single slot: the server auto-defaults to 4, which multiplies recurrent/state buffers
  -np 1
  -ngl 999
  -fa on
  -ctk q8_0
  -ctv q8_0
  -t 4
  --jinja
  --host 127.0.0.1
  --port "$PORT"
)

if (( NO_DRAFT == 0 )) && [[ -n "$DRAFT_FILE" ]]; then
  check_file "$DRAFT_FILE"
  CMD+=(-md "$MODELS_DIR/$DRAFT_FILE" --spec-type "$SPEC_TYPE" -ngld 999)
  if [[ -n "$SPEC_N_MAX" ]]; then
    CMD+=(--spec-draft-n-max "$SPEC_N_MAX")
  fi
fi

if [[ -n "$MMPROJ_FILE" ]]; then
  CMD+=(--mmproj "$MODELS_DIR/$MMPROJ_FILE")
fi

if [[ -n "$LORA_FILE" ]]; then
  CMD+=(--lora "$MODELS_DIR/$LORA_FILE")
fi

if [[ -n "$XFLAGS" ]]; then
  read -r -a xarr <<< "$XFLAGS"
  CMD+=("${xarr[@]}")
fi

if (( ${#EXTRA[@]} > 0 )); then
  CMD+=("${EXTRA[@]}")
fi

echo "[run_llama] Profil: $PROF ($DESC) | Ctx: $CTX | Port: $PORT"
check_gpu_free || exit 1
exec "${CMD[@]}"
