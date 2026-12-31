#!/usr/bin/env bash
# Lanceur multi-profils TTI via stable-diffusion.cpp (CUDA sm_61, f036d77).
#
# Usage:
#   ./run_tti.sh "prompt..."                              # défaut: profil 'klein2' (FLUX.2 Klein 4B)
#   ./run_tti.sh <profil> "prompt..." [options sd-cli...]
#   ./run_tti.sh <profil> [--pup|--pup-cpu] [--tae] [--upscale] -p "prompt..." [options...]
#   ./run_tti.sh edit -r input.png "modif..." [options...]
#   ./run_tti.sh z-ctrl --control-image pose.png "prompt..." [options...]
#   ./run_tti.sh upscale -i input.png [-o out.png]         # RealESRGAN x4 sur une image existante
#   ./run_tti.sh sr -i input.png [-o out.png] [--4x]       # Kandinsky ImageSR 2.0 (DGL, 2x par défaut)
#   ./run_tti.sh serve [profil] [--listen-port 1234] [options sd-server...]
#   ./run_tti.sh stop                                     # arrête sd-server et libère la VRAM
#   ./run_tti.sh profiles                                 # liste les profils configurés
#   ./run_tti.sh --dry-run [profil] "prompt..."
#   TTI_DISABLE_I8=1 ./run_tti.sh <profil> ...            # A/B raw vs --i8
#
# Profils : klein2 (défaut), z, z-nsfw, z-ctrl, turbo, omni, edit, fibo-edit, klein, anima, sdxl-nsfw, base, ideogram
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$(readlink -f "$0")")" && pwd)"
TTI_DIR="${TTI_DIR:-$HOME/apps/TTI}"
BIN_DIR="${TTI_BIN_DIR:-$TTI_DIR/sd.cpp-sm61/build-sm61/bin}"
SD_CLI="$BIN_DIR/sd-cli"
SD_SERVER="$BIN_DIR/sd-server"
MODELS_DIR="$TTI_DIR/models"
OUT_DIR="$TTI_DIR/outputs"
PID_FILE="/tmp/sd-server.pid"
SERVER_PROFILE_FILE="/tmp/sd-server-profile"
LUKS_MOUNT="${LUKS_MOUNT:-/mnt/backup}/backups/models"

# Fails only when a model actually used by this request still lives on the LUKS
# drive and that drive is not mounted (hot models are staged on NVMe).
check_luks_mount() {
  local path resolved
  for path in "$@"; do
    [[ -n "$path" ]] || continue
    resolved="$(readlink -f "$path" 2>/dev/null || true)"
    if [[ "$resolved" == "$LUKS_MOUNT"/* && ! -d "$LUKS_MOUNT" ]]; then
      echo "Erreur: LUKS non monté ($LUKS_MOUNT) et '$path' est sur ce disque." >&2
      exit 1
    fi
  done
}

# Fan ramp: the GTX 1080 needs ~75 % to stay at full clock, so raise it only while
# a generation runs and hand control back to the firmware on exit.
FAN_HELPER="${TTI_FAN_HELPER:-/usr/local/sbin/nvidia-fan-set}"
fan_on()  { [[ -x "$FAN_HELPER" ]] && sudo -n "$FAN_HELPER" "${TTI_FAN_PCT:-75}" >/dev/null 2>&1 || true; }
fan_off() { [[ -x "$FAN_HELPER" ]] && sudo -n "$FAN_HELPER" auto >/dev/null 2>&1 || true; }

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
FLUX3_AE="$MODELS_DIR/vae/flux3_ae.safetensors"
QWEN3_4B_UNCENSORED="$MODELS_DIR/llm/flux2-klein-4b-uncensored-q4_k_m.gguf"
SDXL_NSFW_MODEL="$MODELS_DIR/checkpoints/bigaspv25-20250716.safetensors"
SDXL_DMD2_LORA="sdxl/dmd2_sdxl_4step_lora_fp16"

print_profiles() {
  cat <<'EOF'
Profils disponibles :
  z                Z-Image-Turbo Q4_K           | 6 steps tae i8, CFG 1.0, 1024x1024 | TE Qwen3-4B débridé (TAE: taef1)
  z-nsfw           Z-Image-Turbo + ZITnsfwLoRA  | 8 steps,  CFG 1.0, 1024x1024 | NSFW photoréaliste + TE débridé (TAE: taef1)
  z-ctrl           Z-Image-Turbo + ControlNet   | 8 steps,  CFG 1.0, 1024x1024 | Union 2.1 Lite (--control-image requis)
  turbo            Qwen-Image-2.1-Turbo AD-Q4_K | 8 steps,  CFG 1.0, spectrum  | Texte / fidélité (+ TE débridé, TAE: taeqi2_1)
  omni             Qwen-Image-2.1 Omni Q4_K_M   | 2 steps i8, CFG 1.0, DMD2 v1_5 | Scènes riches + texte net (sigmas 1.0,0.5,0.0, 18.6 s @1024²)
  edit             Qwen-Image-2.1-Turbo + Vision| 8 steps,  CFG 1.0, 1024x1024 | Édition d'image (-r img.png)
  fibo-edit        Fibo 2.0 Edit-Turbo Q4_0       | 4 steps,  CFG 1.0, 512²      | Édition -r img.png, TE Qwen3-VL-4B + mmproj F16, VAE flux2 (29.9 s)
  klein            FLUX.3 Image Klein AD-Q4_K   | 12 steps, CFG 1.0, spectrum  | VAE flux2_small_decoder (TAE: taef2)
  klein2 (défaut)  FLUX.2 Klein 4B Q5_K_M       | 4 steps i8, CFG 1.0, 1024x1024 | Ultra-rapide + multi-ref (-r), TE débridé
  anima            Anima Turbo v1.2b Q8_0       | 8 steps i8, CFG 1.0, 1024x1024 | Anime / illustration / NSFW natif (TAE: taew2_1)
  sdxl-nsfw        BigASP v2.5 + DMD2 4-step    | 4 steps,  CFG 1.0, 1024x1024 | Photoréalisme NSFW ultra-rapide (TAE: taesdxl)
  base             Qwen-Image-2.1 base Q4_K_M   | 30 steps, CFG 6.0, spectrum  | Checkpoint de base historique (TAE: taeqi2_1)
  ideogram         Ideogram 4.6 Dev Q4_K_S      | 4 steps i8, CFG 1.0, TurboTime | TTI + édition -r, sm61-head, TE Qwen3-VL-8B abliterated v2 CPU (50.6 s @1024²)

Options wrapper supplémentaires :
  --tae, --fast-vae Utilise le Tiny AutoEncoder adapté au profil (remplace --vae + --vae-tiling)
  --no-cache        Désactive le --cache-mode par défaut (sur klein / base)
  --no-dmd          Désactive l'injection automatique du LoRA (sdxl-nsfw DMD2, ideogram TurboTime, omni DMD2)
  --pup             Active le Prompt Upsampler local sur GPU (one-shot avant sd-cli, puis libère la VRAM)
  --pup-cpu         Active le Prompt Upsampler en RAM/CPU uniquement (-ngl 0 -t 4, 0 MiB VRAM)
  --pup-extensa     Caption via un Extensa déjà lancé (:8087/:8080) au lieu de charger 5 GiB
  --hires-fast      Génère en demi-résolution puis hires-fix natif vers -W/-H (2 steps, force 0.45)
  --warm            Envoie la requête au sd-server déjà chaud sur :1234 (0 s de chargement, TE en cache)
  --i8              Active --linear-type dit=i8 (requantification INT8 runtime / dp4a sur Pascal sm_61)
  --upscale         Chaîne RealESRGAN_x4plus.pth (x4, tuiles 128) à la fin de la génération
  sr -i img.png [--4x]  Kandinsky ImageSR 2.0 via DGL (2x par défaut, --4x pour x4)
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
  fan_off
  if [[ -f "$PID_FILE" ]]; then
    pid="$(cat "$PID_FILE" 2>/dev/null || true)"
    if [[ -n "$pid" ]] && kill -0 "$pid" 2>/dev/null; then
      kill -TERM "$pid" 2>/dev/null || true
      stopped=1
    fi
    rm -f "$PID_FILE"
  fi
  rm -f "$SERVER_PROFILE_FILE"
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
    if [[ "$UP_DRY" -eq 0 ]]; then
      check_luks_mount "$UPSCALE_MODEL"
    fi
    UP_CMD=("$SD_CLI" -M upscale --upscale-model "$UPSCALE_MODEL" --upscale-tile-size 128 "${UP_ARGS[@]}")
    if [[ "$UP_DRY" -eq 1 ]]; then
      printf '%q ' "${UP_CMD[@]}"
      echo ""
      exit 0
    fi
    fan_on
    trap fan_off EXIT
    if [[ -f "$GPU_CHECK_SCRIPT" ]]; then
      # shellcheck disable=SC1090
      source "$GPU_CHECK_SCRIPT"
      check_gpu_free 6500 || exit 1
    fi
    "${UP_CMD[@]}"
    exit $?
    ;;
  sr)
    shift
    SR_IN=""; SR_OUT=""; SR_4X=0; SR_DRY=0
    while [[ $# -gt 0 ]]; do
      case "$1" in
        -i|--input) SR_IN="${2:?$1 requiert une valeur}"; shift 2 ;;
        --input=*) SR_IN="${1#*=}"; shift ;;
        -o|--output) SR_OUT="${2:?$1 requiert une valeur}"; shift 2 ;;
        --output=*) SR_OUT="${1#*=}"; shift ;;
        --4x) SR_4X=1; shift ;;
        --dry-run) SR_DRY=1; shift ;;
        -h|--help) echo "Usage: ./run_tti.sh sr -i input.png [-o output.png] [--4x] [--dry-run]"; exit 0 ;;
        *) echo "Erreur: option sr inconnue: $1" >&2; exit 1 ;;
      esac
    done
    [[ -n "$SR_IN" && -f "$SR_IN" ]] || { echo "Erreur: image introuvable: ${SR_IN:-<vide>}" >&2; exit 1; }
    SR_IN="$(readlink -f "$SR_IN")"
    if [[ -z "$SR_OUT" ]]; then
      SR_OUT="$OUT_DIR/sr_$(date +%Y%m%d_%H%M%S).png"
    fi
    mkdir -p "$(dirname "$SR_OUT")"
    SR_OUT="$(readlink -f "$(dirname "$SR_OUT")")/$(basename "$SR_OUT")"
    SR_DIT="$MODELS_DIR/new-dec26/kandinsky-imagesr-2.0/Kandinsky-ImageSR-2.0-x1-Q8_0.gguf"
    SR_VAE="$MODELS_DIR/vae/flux1_ae.safetensors"
    SR_HEAD="$TTI_DIR/sd.cpp-sm61-head/build-sm61/bin/sd-cli"
    [[ -x "$SR_HEAD" ]] || { echo "Erreur: sd.cpp-sm61-head introuvable: $SR_HEAD" >&2; exit 1; }
    check_luks_mount "$SR_DIT" "$SR_VAE"
    SR_TMPDIR="$(mktemp -d /tmp/kandinsky_sr_XXXXXX)"
    SR_SCRIPT="$SR_TMPDIR/sr.dgl"
    SR_BOOL="false"; [[ "$SR_4X" -eq 1 ]] && SR_BOOL="true"
    sed -e "s#^\( *\)dit_path = .*#\1dit_path = \"$SR_DIT\"#" \
        -e "s#^\( *\)vae_path = .*#\1vae_path = \"$SR_VAE\"#" \
        -e "s#^\( *\)input_path = .*#\1input_path = \"$SR_IN\"#" \
        -e "s#^\( *\)output_path = .*#\1output_path = \"$SR_TMPDIR/out_%05d.png\"#" \
        -e "s#^\( *\)upscale_4x = .*#\1upscale_4x = $SR_BOOL#" \
        "$SCRIPT_DIR/kandinsky_upscale.dgl" > "$SR_SCRIPT"
    SR_CMD=("$SR_HEAD" -M dgl --script "$SR_SCRIPT")
    if [[ "$SR_DRY" -eq 1 ]]; then
      printf '%q ' "${SR_CMD[@]}"
      echo ""
      rm -rf "$SR_TMPDIR"
      exit 0
    fi
    fan_on
    trap 'fan_off; rm -rf "$SR_TMPDIR"' EXIT
    if [[ -f "$GPU_CHECK_SCRIPT" ]]; then
      # shellcheck disable=SC1090
      source "$GPU_CHECK_SCRIPT"
      check_gpu_free 6500 || exit 1
    fi
    "${SR_CMD[@]}"
    SR_GOT="$(ls "$SR_TMPDIR"/out_*.png 2>/dev/null | head -n 1 || true)"
    if [[ -z "$SR_GOT" ]]; then
      echo "Erreur: Kandinsky ImageSR n'a produit aucune image." >&2
      exit 1
    fi
    mv "$SR_GOT" "$SR_OUT"
    echo "ImageSR -> $SR_OUT"
    exit 0
    ;;
esac

DRY_RUN=0
if [[ "${1:-}" == "--dry-run" ]]; then
  DRY_RUN=1
  shift
fi

# `preview [profil] "prompt"` = 512x512, `grid N [profil] "prompt"` = N seeds at once.
PREVIEW=0
GRID_N=""
if [[ "${1:-}" == "preview" ]]; then
  PREVIEW=1
  shift
elif [[ "${1:-}" == "grid" ]]; then
  shift
  if [[ $# -lt 1 || ! "${1:-}" =~ ^[0-9]+$ ]]; then
    echo "Erreur: 'grid' attend un nombre de seeds (ex: ./run_tti.sh grid 4 klein2 \"prompt\")." >&2
    exit 1
  fi
  GRID_N="$1"
  shift
fi

MODE="cli"
if [[ "${1:-}" == "serve" ]]; then
  MODE="serve"
  shift
fi

PROFILE="klein2"
if [[ $# -gt 0 ]]; then
  case "$1" in
    z|z-nsfw|z-ctrl|turbo|omni|edit|fibo-edit|klein|klein2|anima|sdxl-nsfw|base|ideogram)
      PROFILE="$1"
      shift
      ;;
    fast)
      echo "Profil 'fast' retiré (TwinFlow jugé inutile) : utiliser 'klein2' (défaut)." >&2
      exit 1
      ;;
  esac
fi

USE_PUP=0
PUP_CPU=0
PUP_EXTENSA=0
USE_HIRES_FAST=0
USE_WARM=0
USE_TAE=0
CUSTOM_TAE=""
NO_CACHE=0
SKIP_DEFAULT_FA=0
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
    --pup-extensa)
      USE_PUP=1
      PUP_EXTENSA=1
      shift
      ;;
    --hires-fast)
      USE_HIRES_FAST=1
      shift
      ;;
    --warm)
      USE_WARM=1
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

# Caption via any OpenAI-compatible /v1/chat/completions endpoint. Prints the caption.
pup_caption() {
  local port="$1" raw_prompt="$2" width="$3" height="$4"
  shift 4
  local refs=("$@")
  python3 - "$port" "$PUP_PROMPTS_JSON" "$raw_prompt" "$width" "$height" "${refs[@]}" <<'PY'
import base64, json, mimetypes, os, sys, urllib.request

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
if os.environ.get("PUP_MODEL"):
    payload["model"] = os.environ["PUP_MODEL"]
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
}

# Waits for whatever is holding VRAM (pup server, Extensa) to release it.
wait_for_vram() {
  local limit="$1" budget="${2:-40}" used
  command -v nvidia-smi >/dev/null 2>&1 || return 0
  for _ in $(seq 1 "$((budget * 2))"); do
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -n 1 | tr -d '[:space:]')
    if [[ "$used" =~ ^[0-9]+$ ]] && (( used < limit )); then
      return 0
    fi
    sleep 0.5
  done
  return 1
}

# Echoes the port of a warm sd-server, or nothing.
warm_server_port() {
  local port="${TTI_WARM_PORT:-1234}"
  if curl -fsS --max-time 2 "http://127.0.0.1:${port}/v1/models" >/dev/null 2>&1; then
    echo "$port"
  fi
}

# Submits a txt2img request to a warm sd-server and writes the PNG to $out.
# Uses the native SD API (the OpenAI-compatible route ignores steps/seed).
warm_generate() {
  local port="$1" out="$2" hires="${3:-0}"
  python3 - "$port" "$(get_arg_val "" -p --prompt)" "$(get_arg_val "" --negative-prompt)" "$W_VAL" "$H_VAL" \
    "$(get_arg_val "$DEFAULT_STEPS" --steps)" "$(get_arg_val "" -s --seed)" \
    "$(get_arg_val "$DEFAULT_CFG" --cfg-scale)" "$(get_arg_val "$DEFAULT_SAMPLER" --sampling-method)" \
    "$hires" "$out" <<'PY'
import base64, json, sys, urllib.request

(port, prompt, negative, width, height, steps, seed, cfg, sampler, hires, out) = sys.argv[1:12]
payload = {"prompt": prompt, "width": int(width), "height": int(height), "steps": int(steps)}
if negative:
    payload["negative_prompt"] = negative
if seed:
    payload["seed"] = int(seed)
if cfg:
    payload["cfg_scale"] = float(cfg)
if sampler:
    payload["sampler_name"] = sampler
if hires == "1":
    payload.update({"enable_hr": True, "hr_resize_x": int(width), "hr_resize_y": int(height),
                    "hr_steps": 2, "denoising_strength": 0.45, "hr_upscaler": "Latent"})
req = urllib.request.Request(
    f"http://127.0.0.1:{port}/sdapi/v1/txt2img",
    data=json.dumps(payload).encode("utf-8"),
    headers={"Content-Type": "application/json"},
)
with urllib.request.urlopen(req, timeout=3600) as resp:
    data = json.loads(resp.read().decode("utf-8"))
images = data.get("images") or []
if not images:
    raise RuntimeError(data.get("error", "empty response"))
for i, b64 in enumerate(images):
    path = out if i == 0 else f"{out.rsplit('.', 1)[0]}_{i}.png"
    if b64.startswith("data:"):
        b64 = b64.split(",", 1)[1]
    with open(path, "wb") as f:
        f.write(base64.b64decode(b64))
    print(f"[warm] image écrite: {path}")
PY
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
  expanded="$(pup_caption "$port" "$raw_prompt" "$width" "$height" "${REF_IMAGES[@]}")"

  cleanup_pup
  trap - EXIT INT TERM

  if [[ "$PUP_CPU" -eq 0 ]]; then
    wait_for_vram 500 10 || true
  fi

  echo "[run_tti $pup_mode] Caption générée :" >&2
  echo "  $expanded" >&2
  printf '%s' "$expanded"
}

# --pup-extensa: reuse a running Extensa (:8087, then :8080) instead of spawning
# the 5 GiB local upsampler. Extensa frees VRAM on its own --idle-sleep timer,
# so launch it with EXTENSA_IDLE_SLEEP=15 for a quick handoff.
run_pup_extensa() {
  local raw_prompt="$1" width="$2" height="$3"
  local port="${TTI_EXTENSA_PORT:-}"
  if [[ -z "$port" ]]; then
    local candidate
    for candidate in 8087 8080; do
      if curl -fsS --max-time 2 "http://127.0.0.1:${candidate}/health" >/dev/null 2>&1; then
        port="$candidate"
        break
      fi
    done
  fi
  if [[ -z "$port" ]]; then
    echo "Erreur: --pup-extensa demandé mais aucun serveur Extensa ne répond sur :8087/:8080." >&2
    echo "  Démarrez-le: EXTENSA_IDLE_SLEEP=15 $HOME/apps/extensa/run_extensa.sh" >&2
    echo "  ou utilisez --pup / --pup-cpu." >&2
    exit 1
  fi

  echo "[run_tti --pup-extensa] Caption via Extensa :$port ..." >&2
  local expanded
  expanded="$(PUP_MODEL="${PUP_MODEL:-qwen4-35b-a3b}" pup_caption "$port" "$raw_prompt" "$width" "$height" "${REF_IMAGES[@]}")"

  if ! wait_for_vram 700 "${TTI_EXTENSA_WAIT:-90}"; then
    echo "[run_tti --pup-extensa] Attention: Extensa n'a pas libéré la VRAM (idle-sleep trop long ?)." >&2
  fi

  echo "[run_tti --pup-extensa] Caption générée :" >&2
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
  z)
    DIFF_MODEL="$MODELS_DIR/diffusion/z_image_turbo-Q4_K.gguf"
    LLM_MODEL="$QWEN3_4B_UNCENSORED"
    VAE_MODEL="$MODELS_DIR/vae/flux1_ae.safetensors"
    TAE_MODEL="$TAEF1_MODEL"
    DEFAULT_STEPS=6
    DEFAULT_CFG="1.0"
    DEFAULT_SAMPLER="euler"
    USE_TAE=1
    USE_I8=1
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
    USE_I8=1
    has_arg --sigmas || PROFILE_ARGS+=(--sigmas qwen-image-2.1-turbo)
    has_arg --model-args || PROFILE_ARGS+=(--model-args qwen_image_2_1_prefix_cache_type=q8_0)
    if [[ "$NO_CACHE" -eq 0 ]] && ! has_arg --cache-mode; then
      PROFILE_ARGS+=(--cache-mode spectrum)
    fi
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
    USE_I8=1
    has_arg --sigmas || PROFILE_ARGS+=(--sigmas qwen-image-2.1-turbo)
    has_arg --model-args || PROFILE_ARGS+=(--model-args qwen_image_2_1_prefix_cache_type=q8_0)
    if [[ "$NO_CACHE" -eq 0 ]] && ! has_arg --cache-mode; then
      PROFILE_ARGS+=(--cache-mode spectrum)
    fi
    ;;
  klein)
    DIFF_MODEL="$MODELS_DIR/diffusion/FLUX-3-Image-Klein-AD-Q4_K.gguf"
    LLM_MODEL="$MODELS_DIR/llm/Qwen3-VL-4B-Instruct-Uncensored-AD-Q4_K.gguf"
    VAE_MODEL="$FLUX2_SMALL_VAE"
    TAE_MODEL="$TAEF2_MODEL"
    DEFAULT_STEPS=12
    DEFAULT_CFG="1.0"
    DEFAULT_SAMPLER="euler"
    USE_I8=1
    if [[ "$NO_CACHE" -eq 0 ]] && ! has_arg --cache-mode; then
      PROFILE_ARGS+=(--cache-mode spectrum)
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
    USE_I8=1
    ;;
  anima)
    DIFF_MODEL="$MODELS_DIR/diffusion/anima-turbo-v1.2b-Q8_0.gguf"
    LLM_MODEL="$MODELS_DIR/llm/Qwen3-0.6B-Base.Q8_0.gguf"
    VAE_MODEL="$MODELS_DIR/vae/wan_2.1_vae.safetensors"
    TAE_MODEL="$TAEW21_MODEL"
    DEFAULT_STEPS=8
    DEFAULT_CFG="1.0"
    DEFAULT_SAMPLER="euler"
    USE_I8=1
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
  fibo-edit)
    if [[ -x "$TTI_DIR/sd.cpp-sm61-head/build-sm61/bin/sd-cli" ]]; then
      SD_CLI="$TTI_DIR/sd.cpp-sm61-head/build-sm61/bin/sd-cli"
      SD_SERVER="$TTI_DIR/sd.cpp-sm61-head/build-sm61/bin/sd-server"
    fi
    DIFF_MODEL="$MODELS_DIR/new-dec26/fibo-2.0-edit-turbo/fibo2_edit_turbo-q4_0.gguf"
    LLM_MODEL="$MODELS_DIR/llm/Qwen3-VL-4B-Instruct-Uncensored-AD-Q4_K.gguf"
    LLM_VISION="$MODELS_DIR/new-dec26/text-encoders/qwen3-vl-4b/mmproj-F16.gguf"
    VAE_MODEL="$MODELS_DIR/ideogram-4.6/vae/flux2-vae.safetensors"
    DEFAULT_STEPS=4
    DEFAULT_CFG="1.0"
    DEFAULT_SAMPLER="euler"
    ;;
  omni)
    DIFF_MODEL="$MODELS_DIR/new-dec26/qwen-image-2.1-omni/qwen-image-2.1-step90000-Q4_K_M.gguf"
    LLM_MODEL="$MODELS_DIR/llm/Qwen-Image-2.1-Turbo-Uncensored-AD-Q4_K.gguf"
    VAE_MODEL="$TTI_DIR/qwen_image_2.1_vae_bf16.safetensors"
    TAE_MODEL="$TAEQI21_MODEL"
    DEFAULT_STEPS=2
    DEFAULT_CFG="1.0"
    DEFAULT_SAMPLER="euler"
    USE_I8=1
    USE_TAE=1
    if (( ${#REF_IMAGES[@]} > 0 )) && ! has_arg --llm_vision --qwen2vl_vision; then
      LLM_VISION="$MODELS_DIR/llm/mmproj-Qwen-Image-2.1-Turbo-Uncensored-BF16.gguf"
    fi
    PROFILE_ARGS+=(--lora-model-dir "$MODELS_DIR/new-dec26/qwen-image-2.1/dmd2-2steps")
    has_arg --sigmas || PROFILE_ARGS+=(--sigmas "1.0,0.5,0.0")
    has_arg --model-args || PROFILE_ARGS+=(--model-args qwen_image_2_1_prefix_cache_type=q8_0)
    ;;
  ideogram)
    if [[ -x "$TTI_DIR/sd.cpp-sm61-head/build-sm61/bin/sd-cli" ]]; then
      SD_CLI="$TTI_DIR/sd.cpp-sm61-head/build-sm61/bin/sd-cli"
      SD_SERVER="$TTI_DIR/sd.cpp-sm61-head/build-sm61/bin/sd-server"
    else
      SD_CLI="$TTI_DIR/sd.cpp-ideogram46/build-cuda/bin/sd-cli"
      SD_SERVER="$TTI_DIR/sd.cpp-ideogram46/build-cuda/bin/sd-server"
    fi
    DIFF_MODEL="$MODELS_DIR/ideogram-4.6/gguf_out/ideogram-4.6-dev-Q4_K_S.gguf"
    LLM_MODEL="$MODELS_DIR/new-dec26/text-encoders/qwen3-vl-8b-abliterated-v2/Qwen3-VL-8B-Instruct-abliterated-v2.0.Q4_K_M.gguf"
    VAE_MODEL="$MODELS_DIR/ideogram-4.6/vae/flux2-vae.safetensors"
    DEFAULT_STEPS=4
    DEFAULT_CFG="1.0"
    DEFAULT_SAMPLER="euler"
    USE_I8=1
    PROFILE_ARGS+=(--lora-model-dir "$MODELS_DIR/new-dec26/ideogram-4.6/turbotime")
    PROFILE_ARGS+=(--flash-attn on)
    SKIP_DEFAULT_FA=1
    [[ "$MODE" == "serve" ]] || PROFILE_ARGS+=(--vae-tiling)
    ;;
esac

if [[ "$DRY_RUN" -eq 0 ]]; then
  NEEDED_MODELS=("$FULL_MODEL" "$DIFF_MODEL" "$LLM_MODEL" "$VAE_MODEL" "$LLM_VISION")
  [[ "$USE_TAE" -eq 1 ]] && NEEDED_MODELS+=("${CUSTOM_TAE:-$TAE_MODEL}")
  check_luks_mount "${NEEDED_MODELS[@]}"
fi

W_VAL="$(get_arg_val "$DEFAULT_W" -W --width)"
H_VAL="$(get_arg_val "$DEFAULT_H" -H --height)"

if [[ "$PREVIEW" -eq 1 ]] && ! has_arg -W --width; then
  DEFAULT_W=512
  W_VAL=512
fi
if [[ "$PREVIEW" -eq 1 ]] && ! has_arg -H --height; then
  DEFAULT_H=512
  H_VAL=512
fi

# --hires-fast: sample the base pass at half resolution, then let the native
# highres fix (latent upscale + short second pass) reach the requested size.
if [[ "$USE_HIRES_FAST" -eq 1 ]]; then
  if ! has_arg -W --width; then
    DEFAULT_W=$((W_VAL / 2))
  fi
  if ! has_arg -H --height; then
    DEFAULT_H=$((H_VAL / 2))
  fi
  [[ -n "$GRID_N" ]] && GRID_N=""
  PROFILE_ARGS+=(--hires --hires-width "$W_VAL" --hires-height "$H_VAL" --hires-steps 2
                 --hires-denoising-strength 0.45 --hires-upscaler Latent)
fi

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
if (( SKIP_DEFAULT_FA == 0 )) && ! has_arg --flash-attn --fa --diffusion-fa; then
  BASE_ARGS+=(--flash-attn off,diffusion=on)
fi
has_arg --mmap || BASE_ARGS+=(--mmap)
has_arg -t --threads || BASE_ARGS+=(-t 4)
if [[ "$USE_I8" -eq 1 && "${TTI_DISABLE_I8:-0}" != 1 ]] && ! has_arg --linear-type; then
  BASE_ARGS+=(--linear-type dit=i8)
fi
BASE_ARGS+=("${PROFILE_ARGS[@]}")

if [[ "$MODE" == "serve" ]]; then
  CMD=("$SD_SERVER" "${BASE_ARGS[@]}")
  has_arg --listen-ip -l || CMD+=(--listen-ip 127.0.0.1)
  has_arg --listen-port || CMD+=(--listen-port 1234)
  has_arg --output-dir || CMD+=(--output-dir "$OUT_DIR")
  # Warm server: keep prompt conditionings so prompt tweaks skip the TE pass.
  has_arg --conditioning-cache-size || CMD+=(--conditioning-cache-size 16)
  if [[ -n "${TTI_IDLE_TTL:-}" ]] && ! has_arg --weight-residency-ttl; then
    CMD+=(--weight-residency-ttl "$TTI_IDLE_TTL")
  fi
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

  # A warm server idles between requests; `run_tti.sh stop` releases the fan.
  fan_on
  mkdir -p "$OUT_DIR"
  echo $$ >"$PID_FILE"
  echo "$PROFILE" >"$SERVER_PROFILE_FILE"
  trap 'rm -f "$PID_FILE" "$SERVER_PROFILE_FILE"' EXIT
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

if [[ "$DRY_RUN" -eq 0 && "$USE_PUP" -eq 1 && "$PUP_EXTENSA" -eq 1 ]]; then
  RAW_P="$(get_arg_val "" -p --prompt)"
  EXPANDED_P="$(run_pup_extensa "$RAW_P" "$W_VAL" "$H_VAL")"
  set_prompt_arg "$EXPANDED_P"
fi

if [[ "$DRY_RUN" -eq 0 && "$USE_PUP" -eq 1 && "$PUP_CPU" -eq 1 ]]; then
  RAW_P="$(get_arg_val "" -p --prompt)"
  EXPANDED_P="$(run_pup "$RAW_P" "$W_VAL" "$H_VAL")"
  set_prompt_arg "$EXPANDED_P"
fi

# --warm talks to the server that owns the GPU, so it must skip the "GPU busy" guard.
if [[ "$DRY_RUN" -eq 0 && "$USE_WARM" -eq 0 ]]; then
  if [[ -f "$GPU_CHECK_SCRIPT" ]]; then
    # shellcheck disable=SC1090
    source "$GPU_CHECK_SCRIPT"
    check_gpu_free 6500 || exit 1
  fi
fi

# Prompt Upsampling (--pup GPU) avant sd-cli
if [[ "$USE_PUP" -eq 1 && "$PUP_CPU" -eq 0 && "$PUP_EXTENSA" -eq 0 && "$DRY_RUN" -eq 0 ]]; then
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
elif [[ "$PROFILE" == "ideogram" && "$NO_DMD" -eq 0 ]]; then
  CUR_P="$(get_arg_val "" -p --prompt)"
  if [[ "$CUR_P" != *"<lora:"* ]]; then
    set_prompt_arg "${CUR_P}, <lora:ideogram_4_turbotime_v1:1.0>"
  fi
elif [[ "$PROFILE" == "omni" && "$NO_DMD" -eq 0 ]]; then
  CUR_P="$(get_arg_val "" -p --prompt)"
  if [[ "$CUR_P" != *"<lora:"* ]]; then
    set_prompt_arg "${CUR_P}, <lora:pytorch_lora_weights_v1_5:1.0>"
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
[[ -n "$GRID_N" ]] && CMD+=(-b "$GRID_N")
CMD+=("${ARGS[@]}")

if [[ "$USE_WARM" -eq 1 && "$DRY_RUN" -eq 0 ]]; then
  WARM_PORT="$(warm_server_port)"
  if [[ -z "$WARM_PORT" ]]; then
    echo "Aucun sd-server chaud sur :${TTI_WARM_PORT:-1234} -> génération à froid." >&2
  else
    if [[ "$USE_PUP" -eq 1 && "$PUP_EXTENSA" -eq 0 ]]; then
      echo "Erreur: --warm et --pup (GPU) sont incompatibles : le serveur chaud occupe déjà la VRAM." >&2
      echo "  Utilisez --pup-extensa ou --pup-cpu." >&2
      exit 1
    fi
    if [[ -f "$SERVER_PROFILE_FILE" && "$(cat "$SERVER_PROFILE_FILE")" != "$PROFILE" ]]; then
      echo "Erreur: le serveur chaud charge '$(cat "$SERVER_PROFILE_FILE")', pas '$PROFILE'." >&2
      echo "  ./run_tti.sh stop puis ./run_tti.sh serve $PROFILE --tae" >&2
      exit 1
    fi
    mkdir -p "$(dirname "$OUT_PATH")"
    warm_generate "$WARM_PORT" "$OUT_PATH" "$USE_HIRES_FAST"
    exit 0
  fi
fi

if [[ "$DRY_RUN" -eq 1 ]]; then
  printf '%q ' "${CMD[@]}"
  echo ""
  if [[ "$USE_UPSCALE" -eq 1 ]]; then
    printf '%q ' "$SD_CLI" -M upscale --upscale-model "$UPSCALE_MODEL" --upscale-tile-size 128 -i "$OUT_PATH" -o "$OUT_PATH"
    echo ""
  fi
  exit 0
fi

fan_on
trap fan_off EXIT

if [[ "$USE_UPSCALE" -eq 1 ]]; then
  "${CMD[@]}"
  "$SD_CLI" -M upscale --upscale-model "$UPSCALE_MODEL" --upscale-tile-size 128 -i "$OUT_PATH" -o "$OUT_PATH"
  exit $?
fi

"${CMD[@]}"
exit $?
