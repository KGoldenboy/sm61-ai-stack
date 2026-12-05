#!/usr/bin/env bash
# Lanceur multi-profils TTI via stable-diffusion.cpp (CUDA sm_61, f036d77).
#
# Usage:
#   ./run_tti.sh "prompt..."                              # défaut: profil 'fast' (TwinFlow 3 steps)
#   ./run_tti.sh <profil> "prompt..." [options sd-cli...]
#   ./run_tti.sh <profil> [--pup|--pup-cpu] [--tae] [--upscale] -p "prompt..." [options...]
#   ./run_tti.sh edit -r input.png "modif..." [options...]
#   ./run_tti.sh z-ctrl --control-image pose.png "prompt..." [options...]
#   ./run_tti.sh upscale -i input.png [-o out.png]         # RealESRGAN x4 sur une image existante
#   ./run_tti.sh serve [profil] [--listen-port 1234] [options sd-server...]
#   ./run_tti.sh stop                                     # arrête sd-server et libère la VRAM
#   ./run_tti.sh profiles                                 # liste les profils configurés
#   ./run_tti.sh --dry-run [profil] "prompt..."
#
# Profils : fast (défaut), z, z-nsfw, z-ctrl, turbo, edit, klein, klein2, anima, sdxl-nsfw, base
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$(readlink -f "$0")")" && pwd)"
TTI_DIR="${TTI_DIR:-$HOME/apps/TTI}"
BIN_DIR="$TTI_DIR/sd.cpp/build-cuda/bin"
SD_CLI="$BIN_DIR/sd-cli"
SD_SERVER="$BIN_DIR/sd-server"
MODELS_DIR="$TTI_DIR/models"
OUT_DIR="$TTI_DIR/outputs"
PID_FILE="/tmp/sd-server.pid"

GPU_CHECK_SCRIPT="$SCRIPT_DIR/check_gpu_free.sh"
LLAMA_SERVER="${LLAMA_SERVER:-$HOME/apps/llama-qwen4/build/bin/llama-server}"
PUP_MODEL="$MODELS_DIR/llm/FLUX-3-Image-Klein-pup-Uncensored-AD-IQ4_XS.gguf"
PUP_MMPROJ="$MODELS_DIR/llm/mmproj-FLUX-3-Image-Klein-pup-Uncensored-F16.gguf"
PUP_PROMPTS_JSON="$MODELS_DIR/prompts/system_prompts.json"
UPSCALE_MODEL="$MODELS_DIR/upscale/RealESRGAN_x4plus.pth"
Z_CONTROLNET="$MODELS_DIR/controlnet/Z-Image-Turbo-Fun-Controlnet-Union-2.1-lite-2602-8steps.safetensors"
TAEF1_MODEL="$MODELS_DIR/vae/taef1.safetensors"
TAEF2_MODEL="$MODELS_DIR/vae/taef2.safetensors"
TAEQI21_MODEL="$MODELS_DIR/vae/taeqi2_1.safetensors"
TAEW21_MODEL="$MODELS_DIR/vae/taew2_1.safetensors"
TAESDXL_MODEL="$MODELS_DIR/vae/taesdxl.safetensors"
FLUX2_SMALL_VAE="$MODELS_DIR/vae/flux2_small_decoder.safetensors"
QWEN3_4B_UNCENSORED="$MODELS_DIR/llm/flux2-klein-4b-uncensored-q4_k_m.gguf"
SDXL_NSFW_MODEL="$MODELS_DIR/checkpoints/bigaspv25-20250716.safetensors"
SDXL_DMD2_LORA="sdxl/dmd2_sdxl_4step_lora_fp16"

print_profiles() {
  cat <<'EOF'
Profils disponibles :
  fast    (défaut) TwinFlow-Z-Image-Turbo Q5_0  | 3 steps,  CFG 1.0, 1024x1024 | TE Qwen3-4B débridé (TAE: taef1)
  z                Z-Image-Turbo Q4_K           | 8 steps,  CFG 1.0, 1024x1024 | TE Qwen3-4B débridé (TAE: taef1)
  z-nsfw           Z-Image-Turbo + ZITnsfwLoRA  | 8 steps,  CFG 1.0, 1024x1024 | NSFW photoréaliste + TE débridé (TAE: taef1)
  z-ctrl           Z-Image-Turbo + ControlNet   | 8 steps,  CFG 1.0, 1024x1024 | Union 2.1 Lite (--control-image requis)
  turbo            Qwen-Image-2.1-Turbo AD-Q4_K | 8 steps,  CFG 1.0, 1024x1024 | Texte / fidélité (+ TE débridé, TAE: taeqi2_1)
  edit             Qwen-Image-2.1-Turbo + Vision| 8 steps,  CFG 1.0, 1024x1024 | Édition d'image (-r img.png)
  klein            FLUX.3 Image Klein AD-Q4_K   | 16 steps, CFG 1.0, easycache | VAE flux2_small_decoder (TAE: taef2)
  klein2           FLUX.2 Klein 4B Q5_K_M       | 4 steps,  CFG 1.0, 1024x1024 | Ultra-rapide + multi-ref (-r), TE débridé
  anima            Anima Turbo v1.2b Q8_0       | 10 steps, CFG 1.0, 1024x1024 | Anime / illustration / NSFW natif (TAE: taew2_1)
  sdxl-nsfw        BigASP v2.5 + DMD2 4-step    | 4 steps,  CFG 1.0, 1024x1024 | Photoréalisme NSFW ultra-rapide (TAE: taesdxl)
  base             Qwen-Image-2.1 base Q4_K_M   | 30 steps, CFG 6.0, spectrum  | Checkpoint de base historique (TAE: taeqi2_1)

Options wrapper supplémentaires :
  --tae, --fast-vae Utilise le Tiny AutoEncoder adapté au profil (remplace --vae + --vae-tiling)
  --no-cache        Désactive le --cache-mode par défaut (sur klein / base)
  --no-dmd          Désactive l'injection automatique du LoRA DMD2 4-step sur sdxl-nsfw
  --pup             Active le Prompt Upsampler local sur GPU (one-shot avant sd-cli, puis libère la VRAM)
  --pup-cpu         Active le Prompt Upsampler en RAM/CPU uniquement (-ngl 0 -t 4, 0 MiB VRAM)
  --i8              Active --linear-type dit=i8 (requantification INT8 runtime / dp4a sur Pascal sm_61)
  --upscale         Chaîne RealESRGAN_x4plus.pth (x4, tuiles 128) à la fin de la génération
  --dry-run         Affiche la commande complète sans l'exécuter
EOF
}

usage() {
  sed -n '2,12p' "$0" | sed 's/^# \{0,1\}//'
  echo ""
  print_profiles
}

stop_server() {
  local stopped=0 pid=""
  if [[ -f "$PID_FILE" ]]; then
    pid="$(cat "$PID_FILE" 2>/dev/null || true)"
    if [[ -n "$pid" ]] && kill -0 "$pid" 2>/dev/null; then
      kill -TERM "$pid" 2>/dev/null || true
      stopped=1
    fi
    rm -f "$PID_FILE"
  fi
  if pgrep -x sd-server >/dev/null 2>&1; then
    pkill -TERM -x sd-server 2>/dev/null || true
    stopped=1
  fi
  if [[ "$stopped" -eq 1 ]]; then
    for _ in $(seq 1 50); do
      pgrep -x sd-server >/dev/null 2>&1 || break
      sleep 0.1
    done
    if pgrep -x sd-server >/dev/null 2>&1; then
      pkill -KILL -x sd-server 2>/dev/null || true
      sleep 0.2
    fi
    echo "sd-server arrêté."
  else
    echo "Aucun sd-server actif."
  fi
  if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader
  fi
}

if [[ $# -eq 0 || "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
  usage
  exit 0
fi

case "${1:-}" in
  profiles|list)
    print_profiles
    exit 0
    ;;
  stop)
    stop_server
    exit 0
    ;;
  upscale)
    shift
    UP_DRY=0
    UP_ARGS=()
    while [[ $# -gt 0 ]]; do
      case "$1" in
        --dry-run) UP_DRY=1; shift ;;
        *) UP_ARGS+=("$1"); shift ;;
      esac
    done
    UP_CMD=("$SD_CLI" -M upscale --upscale-model "$UPSCALE_MODEL" --upscale-tile-size 128 "${UP_ARGS[@]}")
    if [[ "$UP_DRY" -eq 1 ]]; then
      printf '%q ' "${UP_CMD[@]}"
      echo ""
      exit 0
    fi
    if [[ -f "$GPU_CHECK_SCRIPT" ]]; then
      # shellcheck disable=SC1090
      source "$GPU_CHECK_SCRIPT"
      check_gpu_free 6500 || exit 1
    fi
    exec "${UP_CMD[@]}"
    ;;
esac

DRY_RUN=0
if [[ "${1:-}" == "--dry-run" ]]; then
  DRY_RUN=1
  shift
fi

MODE="cli"
if [[ "${1:-}" == "serve" ]]; then
  MODE="serve"
  shift
fi

PROFILE="fast"
if [[ $# -gt 0 ]]; then
  case "$1" in
    fast|z|z-nsfw|z-ctrl|turbo|edit|klein|klein2|anima|sdxl-nsfw|base)
      PROFILE="$1"
      shift
      ;;
  esac
fi

USE_PUP=0
PUP_CPU=0
USE_TAE=0
CUSTOM_TAE=""
NO_CACHE=0
NO_DMD=0
USE_I8=0
USE_UPSCALE=0
HAS_CONTROL_IMG=0
ARGS=()
REF_IMAGES=()
POSITIONAL_PROMPT=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    -h|--help)
      usage
      exit 0
      ;;
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    --pup)
      USE_PUP=1
      shift
      ;;
    --pup-cpu)
      USE_PUP=1
      PUP_CPU=1
      shift
      ;;
    --fast-vae)
      USE_TAE=1
      shift
      ;;
    --tae|--taesd)
      USE_TAE=1
      if [[ $# -ge 2 && "$2" != -* && ( -f "$2" || "$2" == *.safetensors || "$2" == *.pth || "$2" == *.gguf ) ]]; then
        CUSTOM_TAE="$2"
        shift 2
      else
        shift
      fi
      ;;
    --tae=*|--taesd=*)
      USE_TAE=1
      CUSTOM_TAE="${1#*=}"
      shift
      ;;
    --no-cache)
      NO_CACHE=1
      shift
      ;;
    --no-dmd)
      NO_DMD=1
      shift
      ;;
    --i8)
      USE_I8=1
      shift
      ;;
    --upscale)
      USE_UPSCALE=1
      shift
      ;;
    --control-image)
      [[ $# -ge 2 ]] || { echo "Erreur: $1 requiert un chemin d'image." >&2; exit 1; }
      HAS_CONTROL_IMG=1
      ARGS+=("$1" "$2")
      shift 2
      ;;
    --control-image=*)
      HAS_CONTROL_IMG=1
      ARGS+=("$1")
      shift
      ;;
    -r|--ref-image)
      [[ $# -ge 2 ]] || { echo "Erreur: $1 requiert un chemin d'image." >&2; exit 1; }
      REF_IMAGES+=("$2")
      ARGS+=("$1" "$2")
      shift 2
      ;;
    --ref-image=*)
      REF_IMAGES+=("${1#--ref-image=}")
      ARGS+=("$1")
      shift
      ;;
    -*)
      ARGS+=("$1")
      # Ne consomme pas l'argument suivant pour les flags booléens connus
      if [[ $# -ge 2 && "$2" != -* ]]; then
        case "$1" in
          --offload-to-cpu|--vae-tiling|--temporal-tiling|--fa|--diffusion-fa|--sage-attn|\
          --vae-conv-direct|--diffusion-conv-direct|--mmap|--eager-load|--disable-prefetch|\
          --disable-segmented-compute|--hires|--circular|--circularx|--circulary|\
          --disable-image-metadata|--disable-auto-resize-ref-image|--increase-ref-index|\
          --color|-v|--verbose|--clip-on-cpu|--vae-on-cpu|--control-net-cpu|--canny|\
          --convert-name|--preview-noisy|--taesd-preview-only|--no-media-view)
            ;;
          *)
            ARGS+=("$2")
            shift
            ;;
        esac
      fi
      shift
      ;;
    *)
      if [[ "$MODE" == "cli" && -z "$POSITIONAL_PROMPT" ]]; then
        POSITIONAL_PROMPT="$1"
      else
        ARGS+=("$1")
      fi
      shift
      ;;
  esac
done

has_arg() {
  local needle
  for needle in "$@"; do
    for a in "${ARGS[@]}"; do
      if [[ "$a" == "$needle" || "$a" == "$needle="* ]]; then
        return 0
      fi
    done
  done
  return 1
}

get_arg_val() {
  local default_val="$1"
  shift
  local i=0 a next
  while (( i < ${#ARGS[@]} )); do
    a="${ARGS[$i]}"
    for needle in "$@"; do
      if [[ "$a" == "$needle="* ]]; then
        echo "${a#*=}"
        return 0
      elif [[ "$a" == "$needle" ]] && (( i + 1 < ${#ARGS[@]} )); then
        echo "${ARGS[$((i + 1))]}"
        return 0
      fi
    done
    i=$((i + 1))
  done
  echo "$default_val"
}

run_pup() {
  local raw_prompt="$1" width="$2" height="$3"
  local port="18991"
  local pup_pid=""
  local pup_log="/tmp/tti_pup_${$}.log"

  cleanup_pup() {
    if [[ -n "$pup_pid" ]] && kill -0 "$pup_pid" 2>/dev/null; then
      kill -TERM "$pup_pid" 2>/dev/null || true
      for _ in $(seq 1 40); do
        kill -0 "$pup_pid" 2>/dev/null || break
        sleep 0.1
      done
      kill -KILL "$pup_pid" 2>/dev/null || true
    fi
    rm -f "$pup_log"
  }
  trap cleanup_pup EXIT INT TERM

  local pup_ngl=99
  local pup_mode="--pup"
  if [[ "$PUP_CPU" -eq 1 ]]; then
    pup_ngl=0
    pup_mode="--pup-cpu"
  fi

  local srv_cmd=(
    "$LLAMA_SERVER"
    -m "$PUP_MODEL"
    --jinja
    -ngl "$pup_ngl"
    -c 4096
    -t 4
    --port "$port"
    --host 127.0.0.1
    --no-webui
  )
  if (( ${#REF_IMAGES[@]} > 0 )); then
    srv_cmd+=(--mmproj "$PUP_MMPROJ")
  fi

  echo "[run_tti $pup_mode] Démarrage temporaire de FLUX-3-Image-Klein-pup sur :$port (ngl=$pup_ngl)..." >&2
  "${srv_cmd[@]}" >"$pup_log" 2>&1 &
  pup_pid=$!

  local ready=0
  for _ in $(seq 1 120); do
    if ! kill -0 "$pup_pid" 2>/dev/null; then
      echo "Erreur: llama-server --pup s'est arrêté prématurément :" >&2
      tail -n 25 "$pup_log" >&2 || true
      return 1
    fi
    if curl -fsS "http://127.0.0.1:${port}/health" >/dev/null 2>&1; then
      ready=1
      break
    fi
    sleep 0.5
  done
  if [[ "$ready" -ne 1 ]]; then
    echo "Erreur: timeout en attendant llama-server --pup." >&2
    return 1
  fi

  local expanded
  expanded="$(python3 - "$port" "$PUP_PROMPTS_JSON" "$raw_prompt" "$width" "$height" "${REF_IMAGES[@]}" <<'PY'
import base64, json, mimetypes, sys, urllib.request

port, prompts_path, raw_prompt, width, height = sys.argv[1:6]
ref_imgs = sys.argv[6:]
with open(prompts_path, "r", encoding="utf-8") as f:
    sys_prompts = json.load(f)

if ref_imgs:
    sys_prompt = sys_prompts["i2i"]
    presence_penalty = 0.0
    content = []
    for path in ref_imgs:
        mime, _ = mimetypes.guess_type(path)
        if not mime:
            mime = "image/png"
        with open(path, "rb") as imgf:
            b64 = base64.b64encode(imgf.read()).decode("ascii")
        content.append({"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}})
    content.append({"type": "text", "text": raw_prompt})
else:
    sys_prompt = sys_prompts["t2i"]
    presence_penalty = 1.5
    content = f"TARGET CANVAS: {width}:{height}\n{raw_prompt}"

payload = {
    "messages": [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": content},
    ],
    "temperature": 0.0,
    "presence_penalty": presence_penalty,
    "max_tokens": 512,
    "chat_template_kwargs": {"enable_thinking": False},
}
req = urllib.request.Request(
    f"http://127.0.0.1:{port}/v1/chat/completions",
    data=json.dumps(payload).encode("utf-8"),
    headers={"Content-Type": "application/json"},
)
with urllib.request.urlopen(req, timeout=180) as resp:
    data = json.loads(resp.read().decode("utf-8"))
text = data["choices"][0]["message"]["content"].strip()
if not text:
    raise RuntimeError("Empty caption returned by prompt upsampler")
print(text)
PY
)"

  cleanup_pup
  trap - EXIT INT TERM

  # Attente de la libération complète de la VRAM avant lancement de sd-cli (mode GPU uniquement)
  if [[ "$PUP_CPU" -eq 0 ]] && command -v nvidia-smi >/dev/null 2>&1; then
    for _ in $(seq 1 40); do
      local used
      used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -n 1 | tr -d '[:space:]')
      if [[ "$used" =~ ^[0-9]+$ ]] && (( used < 500 )); then
        break
      fi
      sleep 0.25
    done
  fi

  echo "[run_tti $pup_mode] Caption générée :" >&2
  echo "  $expanded" >&2
  printf '%s' "$expanded"
}

# Sélection du profil
FULL_MODEL=""
DIFF_MODEL=""
VAE_MODEL=""
TAE_MODEL=""
LLM_MODEL=""
LLM_VISION=""
PROFILE_ARGS=()
DEFAULT_STEPS=8
DEFAULT_CFG="1.0"
DEFAULT_SAMPLER="euler"
DEFAULT_W=1024
DEFAULT_H=1024

case "$PROFILE" in
  fast)
    DIFF_MODEL="$MODELS_DIR/diffusion/TwinFlow_Z_Image_Turbo_exp-Q5_0.gguf"
    LLM_MODEL="$QWEN3_4B_UNCENSORED"
    VAE_MODEL="$MODELS_DIR/vae/flux1_ae.safetensors"
    TAE_MODEL="$TAEF1_MODEL"
    DEFAULT_STEPS=3
    DEFAULT_CFG="1.0"
    DEFAULT_SAMPLER="euler"
    has_arg --scheduler || PROFILE_ARGS+=(--scheduler smoothstep)
    if [[ "$HAS_CONTROL_IMG" -eq 1 ]]; then
      has_arg --control-net || PROFILE_ARGS+=(--control-net "$Z_CONTROLNET")
      has_arg --control-strength || PROFILE_ARGS+=(--control-strength 0.8)
    fi
    ;;
  z)
    DIFF_MODEL="$MODELS_DIR/diffusion/z_image_turbo-Q4_K.gguf"
    LLM_MODEL="$QWEN3_4B_UNCENSORED"
    VAE_MODEL="$MODELS_DIR/vae/flux1_ae.safetensors"
    TAE_MODEL="$TAEF1_MODEL"
    DEFAULT_STEPS=8
    DEFAULT_CFG="1.0"
    DEFAULT_SAMPLER="euler"
    has_arg --lora-model-dir || PROFILE_ARGS+=(--lora-model-dir "$MODELS_DIR/lora")
    if [[ "$HAS_CONTROL_IMG" -eq 1 ]]; then
      has_arg --control-net || PROFILE_ARGS+=(--control-net "$Z_CONTROLNET")
      has_arg --control-strength || PROFILE_ARGS+=(--control-strength 0.8)
    fi
    ;;
  z-nsfw)
    DIFF_MODEL="$MODELS_DIR/diffusion/z_image_turbo-Q4_K.gguf"
    LLM_MODEL="$QWEN3_4B_UNCENSORED"
    VAE_MODEL="$MODELS_DIR/vae/flux1_ae.safetensors"
    TAE_MODEL="$TAEF1_MODEL"
    DEFAULT_STEPS=8
    DEFAULT_CFG="1.0"
    DEFAULT_SAMPLER="euler"
    has_arg --lora-model-dir || PROFILE_ARGS+=(--lora-model-dir "$MODELS_DIR/lora")
    if [[ "$HAS_CONTROL_IMG" -eq 1 ]]; then
      has_arg --control-net || PROFILE_ARGS+=(--control-net "$Z_CONTROLNET")
      has_arg --control-strength || PROFILE_ARGS+=(--control-strength 0.8)
    fi
    ;;
  z-ctrl)
    DIFF_MODEL="$MODELS_DIR/diffusion/z_image_turbo-Q4_K.gguf"
    LLM_MODEL="$QWEN3_4B_UNCENSORED"
    VAE_MODEL="$MODELS_DIR/vae/flux1_ae.safetensors"
    TAE_MODEL="$TAEF1_MODEL"
    DEFAULT_STEPS=8
    DEFAULT_CFG="1.0"
    DEFAULT_SAMPLER="euler"
    has_arg --lora-model-dir || PROFILE_ARGS+=(--lora-model-dir "$MODELS_DIR/lora")
    has_arg --control-net || PROFILE_ARGS+=(--control-net "$Z_CONTROLNET")
    has_arg --control-strength || PROFILE_ARGS+=(--control-strength 0.8)
    ;;
  turbo)
    DIFF_MODEL="$MODELS_DIR/diffusion/Qwen-Image-2.1-Turbo-AD-Q4_K.gguf"
    LLM_MODEL="$MODELS_DIR/llm/Qwen-Image-2.1-Turbo-Uncensored-AD-Q4_K.gguf"
    VAE_MODEL="$TTI_DIR/qwen_image_2.1_vae_bf16.safetensors"
    TAE_MODEL="$TAEQI21_MODEL"
    if (( ${#REF_IMAGES[@]} > 0 )) && ! has_arg --llm_vision --qwen2vl_vision; then
      LLM_VISION="$MODELS_DIR/llm/mmproj-Qwen-Image-2.1-Turbo-Uncensored-BF16.gguf"
    fi
    DEFAULT_STEPS=8
    DEFAULT_CFG="1.0"
    DEFAULT_SAMPLER="euler"
    has_arg --sigmas || PROFILE_ARGS+=(--sigmas qwen-image-2.1-turbo)
    ;;
  edit)
    DIFF_MODEL="$MODELS_DIR/diffusion/Qwen-Image-2.1-Turbo-AD-Q4_K.gguf"
    LLM_MODEL="$MODELS_DIR/llm/Qwen-Image-2.1-Turbo-Uncensored-AD-Q4_K.gguf"
    VAE_MODEL="$TTI_DIR/qwen_image_2.1_vae_bf16.safetensors"
    TAE_MODEL="$TAEQI21_MODEL"
    if ! has_arg --llm_vision --qwen2vl_vision; then
      LLM_VISION="$MODELS_DIR/llm/mmproj-Qwen-Image-2.1-Turbo-Uncensored-BF16.gguf"
    fi
    DEFAULT_STEPS=8
    DEFAULT_CFG="1.0"
    DEFAULT_SAMPLER="euler"
    has_arg --sigmas || PROFILE_ARGS+=(--sigmas qwen-image-2.1-turbo)
    ;;
  klein)
    DIFF_MODEL="$MODELS_DIR/diffusion/FLUX-3-Image-Klein-AD-Q4_K.gguf"
    LLM_MODEL="$MODELS_DIR/llm/Qwen3-VL-4B-Instruct-Uncensored-AD-Q4_K.gguf"
    VAE_MODEL="$FLUX2_SMALL_VAE"
    TAE_MODEL="$TAEF2_MODEL"
    DEFAULT_STEPS=16
    DEFAULT_CFG="1.0"
    DEFAULT_SAMPLER="euler"
    if [[ "$NO_CACHE" -eq 0 ]] && ! has_arg --cache-mode; then
      PROFILE_ARGS+=(--cache-mode easycache)
    fi
    ;;
  klein2)
    DIFF_MODEL="$MODELS_DIR/diffusion/flux-2-klein-4b-Q5_K_M.gguf"
    LLM_MODEL="$QWEN3_4B_UNCENSORED"
    VAE_MODEL="$FLUX2_SMALL_VAE"
    TAE_MODEL="$TAEF2_MODEL"
    DEFAULT_STEPS=4
    DEFAULT_CFG="1.0"
    DEFAULT_SAMPLER="euler"
    ;;
  anima)
    DIFF_MODEL="$MODELS_DIR/diffusion/anima-turbo-v1.2b-Q8_0.gguf"
    LLM_MODEL="$MODELS_DIR/llm/Qwen3-0.6B-Base.Q8_0.gguf"
    VAE_MODEL="$MODELS_DIR/vae/wan_2.1_vae.safetensors"
    TAE_MODEL="$TAEW21_MODEL"
    DEFAULT_STEPS=10
    DEFAULT_CFG="1.0"
    DEFAULT_SAMPLER="euler"
    has_arg --lora-model-dir || PROFILE_ARGS+=(--lora-model-dir "$MODELS_DIR/lora")
    ;;
  sdxl-nsfw)
    FULL_MODEL="$SDXL_NSFW_MODEL"
    TAE_MODEL="$TAESDXL_MODEL"
    DEFAULT_STEPS=4
    DEFAULT_CFG="1.0"
    DEFAULT_SAMPLER="lcm"
    has_arg --lora-model-dir || PROFILE_ARGS+=(--lora-model-dir "$MODELS_DIR/lora")
    ;;
  base)
    DIFF_MODEL="$TTI_DIR/qwen-image-2.1-Q4_K_M.gguf"
    LLM_MODEL="$MODELS_DIR/llm/Qwen-Image-2.1-Turbo-Uncensored-AD-Q4_K.gguf"
    VAE_MODEL="$TTI_DIR/qwen_image_2.1_vae_bf16.safetensors"
    TAE_MODEL="$TAEQI21_MODEL"
    DEFAULT_STEPS=30
    DEFAULT_CFG="6.0"
    DEFAULT_SAMPLER="euler"
    if [[ "$NO_CACHE" -eq 0 ]] && ! has_arg --cache-mode; then
      PROFILE_ARGS+=(--cache-mode spectrum)
    fi
    ;;
esac

W_VAL="$(get_arg_val "$DEFAULT_W" -W --width)"
H_VAL="$(get_arg_val "$DEFAULT_H" -H --height)"

set_prompt_arg() {
  local new_p="$1"
  local new_args=() i=0 a=""
  while (( i < ${#ARGS[@]} )); do
    a="${ARGS[$i]}"
    if [[ "$a" == "-p" || "$a" == "--prompt" ]] && (( i + 1 < ${#ARGS[@]} )); then
      new_args+=("$a" "$new_p")
      i=$((i + 2))
    elif [[ "$a" == -p=* || "$a" == --prompt=* ]]; then
      new_args+=("-p" "$new_p")
      i=$((i + 1))
    else
      new_args+=("$a")
      i=$((i + 1))
    fi
  done
  ARGS=("${new_args[@]}")
}

if [[ -n "$FULL_MODEL" ]]; then
  BASE_ARGS=(-m "$FULL_MODEL")
  if [[ "$USE_TAE" -eq 1 ]]; then
    BASE_ARGS+=(--tae "${CUSTOM_TAE:-$TAE_MODEL}")
  fi
else
  BASE_ARGS=(
    --diffusion-model "$DIFF_MODEL"
    --llm "$LLM_MODEL"
  )
  if [[ "$USE_TAE" -eq 1 ]]; then
    BASE_ARGS+=(--tae "${CUSTOM_TAE:-$TAE_MODEL}")
  else
    has_arg --vae || BASE_ARGS+=(--vae "$VAE_MODEL")
  fi
fi

if [[ "$USE_TAE" -eq 0 ]] && ! has_arg --vae-tiling; then
  if [[ "$MODE" == "serve" ]] || { [[ "$W_VAL" =~ ^[0-9]+$ && "$H_VAL" =~ ^[0-9]+$ ]] && (( W_VAL * H_VAL > 1048576 )); }; then
    BASE_ARGS+=(--vae-tiling)
    has_arg --vae-tile-size --vae-relative-tile-size || BASE_ARGS+=(--vae-tile-size 512x512)
    has_arg --vae-tile-overlap || BASE_ARGS+=(--vae-tile-overlap 0.25)
  fi
fi

[[ -n "$LLM_VISION" ]] && BASE_ARGS+=(--llm_vision "$LLM_VISION")
has_arg --offload-to-cpu --params-backend || BASE_ARGS+=(--offload-to-cpu)
has_arg --flash-attn --fa --diffusion-fa || BASE_ARGS+=(--flash-attn off,diffusion=on)
has_arg --mmap || BASE_ARGS+=(--mmap)
has_arg -t --threads || BASE_ARGS+=(-t 4)
if [[ "$USE_I8" -eq 1 ]] && ! has_arg --linear-type; then
  BASE_ARGS+=(--linear-type dit=i8)
fi
BASE_ARGS+=("${PROFILE_ARGS[@]}")

if [[ "$MODE" == "serve" ]]; then
  CMD=("$SD_SERVER" "${BASE_ARGS[@]}")
  has_arg --listen-ip -l || CMD+=(--listen-ip 127.0.0.1)
  has_arg --listen-port || CMD+=(--listen-port 1234)
  has_arg --output-dir || CMD+=(--output-dir "$OUT_DIR")
  CMD+=("${ARGS[@]}")

  if [[ "$DRY_RUN" -eq 1 ]]; then
    printf '%q ' "${CMD[@]}"
    echo ""
    exit 0
  fi

  if [[ -f "$GPU_CHECK_SCRIPT" ]]; then
    # shellcheck disable=SC1090
    source "$GPU_CHECK_SCRIPT"
    check_gpu_free 6500 || exit 1
  fi

  mkdir -p "$OUT_DIR"
  echo $$ >"$PID_FILE"
  trap 'rm -f "$PID_FILE"' EXIT
  exec "${CMD[@]}"
fi

# Mode CLI
if [[ "$PROFILE" == "z-ctrl" && "$HAS_CONTROL_IMG" -eq 0 ]]; then
  echo "Erreur: le profil 'z-ctrl' requiert une image de contrôle via '--control-image <image>'." >&2
  exit 1
fi
if [[ -n "$POSITIONAL_PROMPT" ]] && ! has_arg -p --prompt; then
  ARGS+=(-p "$POSITIONAL_PROMPT")
fi
if ! has_arg -p --prompt; then
  echo "Erreur: aucun prompt fourni. Utilisez '$0 [profil] \"votre prompt\"' ou '-p \"...\"'." >&2
  exit 1
fi

if [[ "$DRY_RUN" -eq 0 && "$USE_PUP" -eq 1 && "$PUP_CPU" -eq 1 ]]; then
  RAW_P="$(get_arg_val "" -p --prompt)"
  EXPANDED_P="$(run_pup "$RAW_P" "$W_VAL" "$H_VAL")"
  set_prompt_arg "$EXPANDED_P"
fi

if [[ "$DRY_RUN" -eq 0 ]]; then
  if [[ -f "$GPU_CHECK_SCRIPT" ]]; then
    # shellcheck disable=SC1090
    source "$GPU_CHECK_SCRIPT"
    check_gpu_free 6500 || exit 1
  fi
fi

# Prompt Upsampling (--pup GPU) avant sd-cli
if [[ "$USE_PUP" -eq 1 && "$PUP_CPU" -eq 0 && "$DRY_RUN" -eq 0 ]]; then
  RAW_P="$(get_arg_val "" -p --prompt)"
  EXPANDED_P="$(run_pup "$RAW_P" "$W_VAL" "$H_VAL")"
  set_prompt_arg "$EXPANDED_P"
fi

# Injection automatique du LoRA sur les profils z-nsfw / sdxl-nsfw si absent
if [[ "$PROFILE" == "z-nsfw" ]]; then
  CUR_P="$(get_arg_val "" -p --prompt)"
  if [[ "$CUR_P" != *"<lora:"* ]]; then
    set_prompt_arg "${CUR_P}, <lora:ZITnsfwLoRA:0.8>"
  fi
elif [[ "$PROFILE" == "sdxl-nsfw" && "$NO_DMD" -eq 0 ]]; then
  CUR_P="$(get_arg_val "" -p --prompt)"
  if [[ "$CUR_P" != *"<lora:"* ]]; then
    set_prompt_arg "${CUR_P}, <lora:${SDXL_DMD2_LORA}:1.0>"
  fi
fi

CMD=("$SD_CLI" "${BASE_ARGS[@]}")
has_arg --cfg-scale || CMD+=(--cfg-scale "$DEFAULT_CFG")
has_arg --sampling-method || CMD+=(--sampling-method "$DEFAULT_SAMPLER")
has_arg --steps || CMD+=(--steps "$DEFAULT_STEPS")
has_arg -W --width || CMD+=(-W "$DEFAULT_W")
has_arg -H --height || CMD+=(-H "$DEFAULT_H")
if ! has_arg -o --output; then
  mkdir -p "$OUT_DIR"
  OUT_PATH="$OUT_DIR/tti_${PROFILE}_$(date +%Y%m%d_%H%M%S).png"
  CMD+=(-o "$OUT_PATH")
else
  OUT_PATH="$(get_arg_val "$OUT_DIR/output.png" -o --output)"
fi
CMD+=("${ARGS[@]}")

if [[ "$DRY_RUN" -eq 1 ]]; then
  printf '%q ' "${CMD[@]}"
  echo ""
  if [[ "$USE_UPSCALE" -eq 1 ]]; then
    printf '%q ' "$SD_CLI" -M upscale --upscale-model "$UPSCALE_MODEL" --upscale-tile-size 128 -i "$OUT_PATH" -o "$OUT_PATH"
    echo ""
  fi
  exit 0
fi

if [[ "$USE_UPSCALE" -eq 1 ]]; then
  "${CMD[@]}"
  exec "$SD_CLI" -M upscale --upscale-model "$UPSCALE_MODEL" --upscale-tile-size 128 -i "$OUT_PATH" -o "$OUT_PATH"
fi

exec "${CMD[@]}"
