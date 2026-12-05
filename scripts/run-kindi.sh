#!/usr/bin/env bash
# Launcher Kindi avec sélecteur de modèle (interactif ou CLI).
# Usage:
#   ./run_kindi.sh                              # menu interactif
#   ./run_kindi.sh list                         # affiche tous les modèles disponibles
#   ./run_kindi.sh <modele> [serve|chat|bench] [--ctx N] [args kindi...]
#
# Exemples:
#   ./run_kindi.sh voltron                      # lance `serve` (ctx 16384)
#   ./run_kindi.sh gemma-quasar serve --port 8080
#   ./run_kindi.sh bonsai bench --ctx 24576

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$(readlink -f "$0")")" && pwd)"
KINDI_DIR="${KINDI_DIR:-$HOME/apps/kindi}"
PY="$KINDI_DIR/.venv/bin/python"
MODELS_DIR="${MODELS_DIR:-$HOME/apps/koboldcpp/models}"
PACKS_DIR="${KINDI_PACKS_DIR:-$HOME/.kindi/packs}"

LUKS_MOUNT="${LUKS_MOUNT:-/mnt/backup}"
source "$SCRIPT_DIR/check_gpu_free.sh"

# Registre: id|gguf|ctx_defaut|pack_dir|description
REGISTRY=(
  "bonsai|Ternary-Bonsai-2.5-27B-Uncensored-PTQ1_0.gguf|65536|$HOME/.kindi/pack|27B ternaire (6.7 GiB, 28 tok/s, raisonnement lourd)"
  "gemma-quasar|gemma-4-12B-it-QUASAR-Q4_0.gguf|8192||12B dense Q4_0 (7.5 GiB, 26 tok/s)"
  "aurum|Aurum-2B-Q8_0.gguf|16384||2B Qwen3.5 Q8_0 (2.2 GiB, 98 tok/s)"
  "aurum-uncensored-q6|Aurum-2B-Uncensored.i1-Q6_K.gguf|16384||2B Qwen3.5 Uncensored i1-Q6_K (2.0 GiB, 105 tok/s)"
  "voltron|voltron-1-mini-abliterated.Q4_K_M.gguf|16384||1.7B LFM3 Q4_K_M (1.4 GiB, 139 tok/s)"
  "lfm3|LFM3-1.7B-Uncensored-Peymandc-V2.Q8_0.gguf|16384||1.7B LFM3 Q8_0 (2.3 GiB, 107 tok/s)"
  "zero-cool-iq2m|Zero-Cool-Mini-IQ2_M.gguf|12288|$HOME/.kindi/packs/zero-cool-iq2m|26B MoE Zero-Cool-Mini IQ2_M (7.4 GiB, uncensored ~29 tok/s gpu_full)"
  "lightning|Ternary-Nemotron-3.5-Lightning-30B-A3B-GGUF.gguf|16384|$HOME/.kindi/packs/lightning-30b|30B MoE ternaire (experts hôte, ~105 tok/s à 16K)"
)

print_list() {
  printf "\n%-3s %-18s %-6s %s\n" "#" "ID" "CTX" "DESCRIPTION"
  printf "%-3s %-18s %-6s %s\n" "---" "------------------" "------" "-----------------------------------------------"
  local idx=1
  for entry in "${REGISTRY[@]}"; do
    IFS='|' read -r id gguf ctx pdir desc <<< "$entry"
    local mark=""
    if [[ -n "$pdir" ]]; then
      [[ -f "$pdir/kindi_pack.json" ]] || mark=" [pack absent]"
    else
      [[ -f "$MODELS_DIR/$gguf" ]] || mark=" [GGUF absent]"
    fi
    printf "%2d) %-18s %-6s %s%s\n" "$idx" "$id" "$ctx" "$desc" "$mark"
    idx=$((idx + 1))
  done
  echo ""
}

lookup_model() {
  local want="$1"
  # Accepte aussi un numéro (1..N)
  if [[ "$want" =~ ^[0-9]+$ ]] && (( want >= 1 && want <= ${#REGISTRY[@]} )); then
    echo "${REGISTRY[$((want - 1))]}"
    return 0
  fi
  for entry in "${REGISTRY[@]}"; do
    IFS='|' read -r id _ <<< "$entry"
    if [[ "$id" == "$want" ]]; then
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

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
  sed -n '2,12p' "$0" | sed 's/^# \{0,1\}//'
  print_list
  exit 0
fi

MODEL_ARG="${1:-}"
ACTION="serve"
CTX_OVERRIDE=""
EXTRA_ARGS=()

if [[ -z "$MODEL_ARG" ]]; then
  print_list
  read -r -p "Choix du modèle (numéro ou ID) : " MODEL_ARG
  read -r -p "Action [serve/chat/bench] (défaut: serve) : " act_in
  [[ -n "$act_in" ]] && ACTION="$act_in"
else
  shift
  if [[ "${1:-}" =~ ^(serve|chat|bench|convert)$ ]]; then
    ACTION="$1"
    shift
  fi
  while [[ $# -gt 0 ]]; do
    case "$1" in
      --ctx)
        CTX_OVERRIDE="${2:?--ctx requiert une valeur}"
        shift 2
        ;;
      --ctx=*)
        CTX_OVERRIDE="${1#--ctx=}"
        shift
        ;;
      *)
        EXTRA_ARGS+=("$1")
        shift
        ;;
    esac
  done
fi

ENTRY="$(lookup_model "$MODEL_ARG")" || {
  echo "Erreur: modèle inconnu '$MODEL_ARG'." >&2
  print_list >&2
  exit 1
}

IFS='|' read -r ID GGUF DEFAULT_CTX CUSTOM_PACK DESC <<< "$ENTRY"
GGUF_PATH="$MODELS_DIR/$GGUF"
PACK_DIR="${CUSTOM_PACK:-$PACKS_DIR/$ID}"
CTX="${CTX_OVERRIDE:-$DEFAULT_CTX}"

export PYTHONPATH="$KINDI_DIR${PYTHONPATH:+:$PYTHONPATH}"

if [[ "$ACTION" == "convert" || ! -f "$PACK_DIR/kindi_pack.json" ]]; then
  if [[ -L "$GGUF_PATH" && ! -e "$GGUF_PATH" ]]; then
    target="$(readlink "$GGUF_PATH" || true)"
    if [[ "$target" == "$LUKS_MOUNT"* ]]; then
      echo "Erreur: disque externe LUKS non monté ($LUKS_MOUNT) pour $GGUF_PATH." >&2
      echo "Déverrouillez et montez le disque externe de sauvegarde avant de relancer." >&2
      exit 1
    fi
  fi
  if [[ ! -f "$GGUF_PATH" ]]; then
    echo "Erreur: fichier GGUF introuvable : $GGUF_PATH" >&2
    exit 1
  fi
  echo "[run_kindi] Préparation du pack '$ID' -> $PACK_DIR"
  "$PY" -m kindi convert "$GGUF_PATH" --out "$PACK_DIR"
  [[ "$ACTION" == "convert" ]] && exit 0
fi

if [[ "$ID" == "zero-cool-iq2m" ]]; then
  export KINDI_INKLING_SPEC="${KINDI_INKLING_SPEC:-0}"
fi

echo "[run_kindi] Modèle: $ID ($DESC) | Action: $ACTION | Ctx: $CTX | Pack: $PACK_DIR"
check_gpu_free || exit 1
exec "$PY" -m kindi --pack "$PACK_DIR" --ctx "$CTX" "$ACTION" "${EXTRA_ARGS[@]}"
