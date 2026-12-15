#!/usr/bin/env bash
# Lanceur vidéo (T2V / I2V / VACE / Upscale) via stable-diffusion.cpp (CUDA sm_61).
#
# Usage:
#   ./run_vid.sh "prompt..."                                      # défaut: profil 'fast' (640x384, 33f, 16fps)
#   ./run_vid.sh <profil> "prompt..." [options sd-cli...]
#   ./run_vid.sh i2v -i image.png "prompt..." [options sd-cli...]
#   ./run_vid.sh vace-fast "prompt..." [options sd-cli...]        # Wan2.1 SelfForcing VACE 1.3B 49f (4 steps + taew2_1)
#   ./run_vid.sh wan13b-i2v -i img.png "prompt..." [options...]   # Wan2.1-Fun-1.3B-InP (I2V & Start+End --end-img)
#   ./run_vid.sh wan13b-i2v-fast -i img.png "prompt..." [opt...] # Wan2.1-Fun-1.3B-InP + SelfForcing LoRA (4 steps, taew2_1)
#   ./run_vid.sh upscale -i video.mp4 [-o out.mp4] [--smooth]     # RelayVSR x2 temporellement cohérent (DGL)
#   ./run_vid.sh profiles                                         # liste les profils configurés
#   ./run_vid.sh --dry-run [profil] "prompt..."
#
# Profils : fast (défaut), fast-tae, fast-tae-hd, hd, i2v, vace, vace-fast, wan13b-i2v, wan13b-i2v-fast
set -euo pipefail

# FA2 sm61 (INT8 dp4a) is opt-in; the TTV visual checks are clean, TTI keeps the stock kernel.
export SD_SM61_FA2=1

SCRIPT_DIR="$(cd "$(dirname "$(readlink -f "$0")")" && pwd)"
TTI_DIR="${TTI_DIR:-$HOME/apps/TTI}"
BIN_DIR="${TTV_BIN_DIR:-$TTI_DIR/sd.cpp-sm61/build-sm61/bin}"
SD_CLI="$BIN_DIR/sd-cli"

# Fan ramp: raise the fan only while a generation runs, release it on exit.
FAN_HELPER="${TTI_FAN_HELPER:-/usr/local/sbin/nvidia-fan-set}"
fan_on()  { [[ -x "$FAN_HELPER" ]] && sudo -n "$FAN_HELPER" "${TTI_FAN_PCT:-75}" >/dev/null 2>&1 || true; }
fan_off() { [[ -x "$FAN_HELPER" ]] && sudo -n "$FAN_HELPER" auto >/dev/null 2>&1 || true; }
MODELS_DIR="$TTI_DIR/models"
OUT_DIR="$TTI_DIR/outputs"
LUKS_MOUNT="${LUKS_MOUNT:-/mnt/backup}/backups/models"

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

GPU_CHECK_SCRIPT="$SCRIPT_DIR/check_gpu_free.sh"
RELAYVSR_DGL="$SCRIPT_DIR/relayvsr_x2.dgl"
RIFE_BIN="$TTI_DIR/tools/rife-ncnn-vulkan/rife-ncnn-vulkan"
RIFE_MODEL_DIR="$TTI_DIR/tools/rife-ncnn-vulkan/rife-v4.6"

DIFF_MODEL="$MODELS_DIR/diffusion/FastWan2.2-TI2V-5B-q6_k.gguf"
T5_MODEL="$MODELS_DIR/llm/nsfw_wan_umt5-xxl-Q4_K.gguf"
VAE_MODEL="$MODELS_DIR/vae/wan2.2_vae.safetensors"
TAE_MODEL="$MODELS_DIR/vae/taew2_2.safetensors"

VACE_MODEL="$MODELS_DIR/diffusion/wan2.1-v3-vace-1.3b-q8_0.gguf"
VACE_FAST_MODEL="$MODELS_DIR/diffusion/Wan2.1_T2V_1.3B_SelfForcing_DMD_VACE-Q6_K.gguf"
WAN13B_I2V_MODEL="$MODELS_DIR/diffusion/wan2.1-fun-inpaint-1.3b-q8_0.gguf"
WAN13B_SF_LORA="wan21/Wan2.1_T2V_1.3B_SelfForcing_DMD-FP16-LoRA-Rank32"
CLIP_VISION_H="$MODELS_DIR/clip_vision/clip_vision_h.safetensors"
WAN21_VAE="$MODELS_DIR/vae/wan_2.1_vae.safetensors"
WAN21_TAE="$MODELS_DIR/vae/taew2_1.safetensors"
VACE_DEFAULT_NEG="色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，最差质量，低质量，JPEG压缩残留，丑陋的，残缺的，多余的手指，画得不好的手部，画得不好的脸部，畸形的，毁容的，形态畸形的肢体，手指融合，静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走"

print_profiles() {
  cat <<'EOF'
Profils vidéo disponibles (+ NSFW-Wan-UMT5-XXL Q4_K partagé, sortie .mp4 native) :
  fast      (défaut) FastWan2.2-TI2V-5B   | 640x384, 33f @ 16fps, 3 steps DMD | VAE complet + tiling
  fast-tae           FastWan2.2-TI2V-5B   | 640x384, 33f @ 16fps, 3 steps DMD | Tiny VAE taew2_2 (~16s)
  fast-tae-hd        FastWan2.2-TI2V-5B   | 768x448, 33f @ 16fps, 3 steps DMD | Tiny VAE taew2_2 (visages nets)
  hd                 FastWan2.2-TI2V-5B   | 832x480, 33f @ 16fps, 3 steps DMD | VAE complet + tiling
  i2v                FastWan2.2-TI2V-5B   | 640x384, 33f @ 16fps, 3 steps DMD | Exige -i / --init-img
  vace               Wan2.1-VACE-1.3B Q8_0| 640x384, 49f @ 16fps, 20 steps    | T2V / Ref2V (-i) / V2V (--control-video)
  vace-fast          SelfForcing VACE Q6_K| 640x384, 49f @ 16fps, 4 steps lcm  | Sigmas Self-Forcing + Tiny VAE taew2_1
  wan13b-i2v         Wan2.1-Fun-1.3B-InP  | 640x384, 49f @ 16fps, 20 steps    | I2V / Start+End (--end-img) + CLIP Vision
  wan13b-i2v-fast    Wan2.1-Fun-1.3B-InP  | 640x384, 49f @ 16fps, 4 steps lcm | SelfForcing DMD LoRA + Tiny VAE taew2_1
  upscale            RelayVSR x2 (DGL)    | -i <video|dossier> [-o out.mp4]  | Super-résolution 2x, window 17

Options wrapper supplémentaires :
  --tae, --fast-vae  Force le Tiny VAE adapté (taew2_2 ou taew2_1)
  --upscale          Chaîne RelayVSR x2 (DGL) à la fin de la génération
  --mp4              Encode la sortie en MP4 H.264 universel (si non déjà .mp4)
  --smooth           Interpolation 2x GPU via rife-ncnn-vulkan (rife-v4.6) -> MP4 H.264
  --smooth-cpu       Interpolation 32 fps CPU via ffmpeg minterpolate -> MP4 H.264
  --i8 / --no-i8     Force/désactive --linear-type dit=i8 (défaut: vace 20 steps)
  --no-cache         Désactive --cache-mode (aucun cache par défaut pour l'instant)
  --dry-run          Affiche la commande complète sans l'exécuter
EOF
}

usage() {
  sed -n '2,14p' "$0" | sed 's/^# \{0,1\}//'
  echo ""
  print_profiles
}

probe_fps() {
  local src="$1" raw=""
  if [[ -f "$src" ]] && command -v ffprobe >/dev/null 2>&1; then
    raw="$(ffprobe -v error -select_streams v:0 -show_entries stream=r_frame_rate -of default=nw=1:nk=1 "$src" 2>/dev/null || true)"
    if [[ -n "$raw" ]]; then
      python3 - "$raw" <<'PY' 2>/dev/null || echo "16"
import sys
s = sys.argv[1].strip()
if "/" in s:
    a, b = s.split("/", 1)
    v = round(float(a) / float(b)) if float(b) else 16
else:
    v = round(float(s))
print(max(1, v))
PY
      return 0
    fi
  fi
  echo "16"
}

detect_rife_gpu() {
  if [[ -n "${TTV_RIFE_GPU:-}" ]]; then
    echo "$TTV_RIFE_GPU"
    return 0
  fi
  if command -v vulkaninfo >/dev/null 2>&1; then
    local idx
    idx="$(vulkaninfo --summary 2>/dev/null | awk '
      /^[[:space:]]*GPU[0-9]+:/ { cur=$1; gsub(/[^0-9]/, "", cur) }
      /deviceName.*NVIDIA/ { if (cur != "") { print cur; exit } }
    ')"
    if [[ "$idx" =~ ^[0-9]+$ ]]; then
      echo "$idx"
      return 0
    fi
  fi
  echo "1"
}

run_ffmpeg_post() {
  local src="$1" dst="$2" smooth="$3" dry="$4" smooth_cpu="${5:-0}"
  if [[ "$smooth" -eq 1 && "$smooth_cpu" -eq 0 && -x "$RIFE_BIN" && -d "$RIFE_MODEL_DIR" ]]; then
    local src_fps dst_fps tmp_in tmp_out rife_gpu
    src_fps="$(probe_fps "$src")"
    dst_fps=$((src_fps * 2))
    rife_gpu="$(detect_rife_gpu)"
    tmp_in="/tmp/rife_in_${$}"
    tmp_out="/tmp/rife_out_${$}"
    if [[ "$dry" -eq 1 ]]; then
      printf '%q ' mkdir -p "$tmp_in" "$tmp_out" && echo ""
      printf '%q ' ffmpeg -y -i "$src" -q:v 1 "$tmp_in/%08d.jpg" && echo ""
      printf '%q ' "$RIFE_BIN" -i "$tmp_in" -o "$tmp_out" -m "$RIFE_MODEL_DIR" -g "$rife_gpu" -j 2:2:4 -f %08d.jpg && echo ""
      printf '%q ' ffmpeg -y -framerate "$dst_fps" -i "$tmp_out/%08d.jpg" -c:v libx264 -crf 18 -preset fast -pix_fmt yuv420p "$dst" && echo ""
      return 0
    fi
    mkdir -p "$tmp_in" "$tmp_out"
    trap 'rm -rf "'"$tmp_in"'" "'"$tmp_out"'"' RETURN
    echo "[run_vid] Interpolation GPU RIFE (gpu=${rife_gpu}, ${src_fps} -> ${dst_fps} fps) -> $dst ..." >&2
    ffmpeg -y -i "$src" -q:v 1 "$tmp_in/%08d.jpg" >/dev/null 2>&1
    "$RIFE_BIN" -i "$tmp_in" -o "$tmp_out" -m "$RIFE_MODEL_DIR" -g "$rife_gpu" -j 2:2:4 -f %08d.jpg >/dev/null 2>&1
    ffmpeg -y -framerate "$dst_fps" -i "$tmp_out/%08d.jpg" -c:v libx264 -crf 18 -preset fast -pix_fmt yuv420p "$dst" >/dev/null 2>&1
    return 0
  fi

  local ff_cmd=(ffmpeg -y -i "$src")
  if [[ "$smooth" -eq 1 ]]; then
    ff_cmd+=(-vf "minterpolate=fps=32:mi_mode=mci:mc_mode=aobmc:me_mode=bidir:vsbmc=1")
  fi
  ff_cmd+=(-c:v libx264 -crf 18 -preset fast -pix_fmt yuv420p "$dst")
  if [[ "$dry" -eq 1 ]]; then
    printf '%q ' "${ff_cmd[@]}"
    echo ""
    return 0
  fi
  echo "[run_vid] Post-traitement ffmpeg -> $dst ..." >&2
  "${ff_cmd[@]}"
}

run_relayvsr_upscale() {
  local in_path="$1" avi_out="$2" fps_val="$3" win_size="$4" seed_val="$5" dry="$6"
  local actual_in="$in_path"
  local tmp_frames=""
  local cleanup_tmp=0

  if [[ -f "$in_path" ]]; then
    case "${in_path,,}" in
      *.avi|*.webm|*.webp|*.mp4|*.mkv|*.mov) ;;
      *)
        tmp_frames="/tmp/relayvsr_frames_${$}"
        actual_in="$tmp_frames"
        cleanup_tmp=1
        ;;
    esac
  fi

  local dgl_cmd=(
    "$SD_CLI" -M dgl
    --script "$RELAYVSR_DGL"
    --dgl-arg "input_path=$actual_in"
    --dgl-arg "output_path=$avi_out"
    --dgl-arg "fps=$fps_val"
    --dgl-arg "window_size=$win_size"
    --dgl-arg "seed=$seed_val"
  )

  if [[ "$dry" -eq 1 ]]; then
    if [[ "$cleanup_tmp" -eq 1 ]]; then
      printf '%q ' mkdir -p "$tmp_frames" && echo ""
      printf '%q ' ffmpeg -y -i "$in_path" "$tmp_frames/frame_%05d.png" && echo ""
    fi
    printf '%q ' "${dgl_cmd[@]}"
    echo ""
    return 0
  fi

  if [[ "$cleanup_tmp" -eq 1 ]]; then
    mkdir -p "$tmp_frames"
    trap 'rm -rf "'"$tmp_frames"'"' RETURN
    ffmpeg -y -i "$in_path" "$tmp_frames/frame_%05d.png" >/dev/null 2>&1
  fi

  mkdir -p "$(dirname "$avi_out")"
  echo "[run_vid] RelayVSR x2 ($in_path -> $avi_out, fps=$fps_val, window=$win_size)..." >&2
  "${dgl_cmd[@]}"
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
  upscale)
    shift
    UP_DRY=0
    UP_IN=""
    UP_OUT=""
    UP_MP4=0
    UP_SMOOTH=0
    UP_SMOOTH_CPU=0
    UP_FPS=""
    UP_WIN=17
    UP_SEED=42
    while [[ $# -gt 0 ]]; do
      case "$1" in
        -h|--help) usage; exit 0 ;;
        --dry-run) UP_DRY=1; shift ;;
        -i|--input) [[ $# -ge 2 ]] || { echo "Erreur: $1 requiert un chemin." >&2; exit 1; }; UP_IN="$2"; shift 2 ;;
        -i=*|--input=*) UP_IN="${1#*=}"; shift ;;
        -o|--output) [[ $# -ge 2 ]] || { echo "Erreur: $1 requiert un chemin." >&2; exit 1; }; UP_OUT="$2"; shift 2 ;;
        -o=*|--output=*) UP_OUT="${1#*=}"; shift ;;
        --mp4) UP_MP4=1; shift ;;
        --smooth) UP_SMOOTH=1; UP_MP4=1; shift ;;
        --smooth-cpu) UP_SMOOTH=1; UP_SMOOTH_CPU=1; UP_MP4=1; shift ;;
        --fps) [[ $# -ge 2 ]] || { echo "Erreur: $1 requiert un entier." >&2; exit 1; }; UP_FPS="$2"; shift 2 ;;
        --fps=*) UP_FPS="${1#*=}"; shift ;;
        --window-size) [[ $# -ge 2 ]] || { echo "Erreur: $1 requiert un entier." >&2; exit 1; }; UP_WIN="$2"; shift 2 ;;
        --window-size=*) UP_WIN="${1#*=}"; shift ;;
        --seed|-s) [[ $# -ge 2 ]] || { echo "Erreur: $1 requiert un entier." >&2; exit 1; }; UP_SEED="$2"; shift 2 ;;
        *)
          if [[ -z "$UP_IN" && "$1" != -* ]]; then
            UP_IN="$1"
            shift
          else
            echo "Erreur: option inconnue pour upscale: $1" >&2
            exit 1
          fi
          ;;
      esac
    done
    [[ -n "$UP_IN" ]] || { echo "Erreur: './run_vid.sh upscale' requiert '-i <video_ou_dossier>'." >&2; exit 1; }
    if [[ "$UP_DRY" -eq 0 ]]; then
      check_luks_mount "$UP_IN"
    fi
    if [[ "$UP_DRY" -eq 0 && ! -e "$UP_IN" ]]; then
      echo "Erreur: entrée introuvable: $UP_IN" >&2
      exit 1
    fi
    if [[ -z "$UP_FPS" ]]; then
      UP_FPS="$(probe_fps "$UP_IN")"
    fi
    if [[ -z "$UP_OUT" ]]; then
      mkdir -p "$OUT_DIR"
      base_name="$(basename "${UP_IN%.*}")"
      if [[ "$UP_SMOOTH" -eq 1 ]]; then
        UP_OUT="$OUT_DIR/${base_name}_x2_32fps.mp4"
      elif [[ "$UP_MP4" -eq 1 ]]; then
        UP_OUT="$OUT_DIR/${base_name}_x2.mp4"
      else
        UP_OUT="$OUT_DIR/${base_name}_x2.avi"
      fi
    fi

    REMOVE_TMP_AVI=0
    if [[ "${UP_OUT,,}" == *.mp4 ]]; then
      UP_MP4=1
      AVI_OUT="${UP_OUT%.mp4}.tmp.avi"
      MP4_OUT="$UP_OUT"
      REMOVE_TMP_AVI=1
    else
      AVI_OUT="$UP_OUT"
      if [[ "$UP_SMOOTH" -eq 1 ]]; then
        MP4_OUT="${UP_OUT%.*}_32fps.mp4"
      else
        MP4_OUT="${UP_OUT%.*}.mp4"
      fi
    fi

    if [[ "$UP_DRY" -eq 0 ]]; then
      fan_on
      trap fan_off EXIT
    fi
    if [[ "$UP_DRY" -eq 0 && -f "$GPU_CHECK_SCRIPT" ]]; then
      # shellcheck disable=SC1090
      source "$GPU_CHECK_SCRIPT"
      check_gpu_free 6500 || exit 1
    fi

    run_relayvsr_upscale "$UP_IN" "$AVI_OUT" "$UP_FPS" "$UP_WIN" "$UP_SEED" "$UP_DRY"
    if [[ "$UP_MP4" -eq 1 || "$UP_SMOOTH" -eq 1 ]]; then
      run_ffmpeg_post "$AVI_OUT" "$MP4_OUT" "$UP_SMOOTH" "$UP_DRY" "$UP_SMOOTH_CPU"
      if [[ "$UP_DRY" -eq 0 && "$REMOVE_TMP_AVI" -eq 1 ]]; then
        rm -f "$AVI_OUT"
      fi
    fi
    exit 0
    ;;
esac

DRY_RUN=0
if [[ "${1:-}" == "--dry-run" ]]; then
  DRY_RUN=1
  shift
fi

PROFILE="fast"
if [[ $# -gt 0 ]]; then
  case "$1" in
    fast|fast-tae|fast-tae-hd|hd|i2v|vace|vace-fast|wan13b-i2v|wan13b-i2v-fast)
      PROFILE="$1"
      shift
      ;;
  esac
fi

USE_TAE=0
NO_VAE_TILING=0
CUSTOM_TAE=""
USE_UPSCALE=0
USE_MP4=0
USE_SMOOTH=0
USE_SMOOTH_CPU=0
USE_I8=0
I8_SET=0
NO_CACHE=0
HAS_INIT_IMG=0
ARGS=()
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
    --upscale)
      USE_UPSCALE=1
      shift
      ;;
    --i8)
      USE_I8=1
      I8_SET=1
      shift
      ;;
    --no-i8)
      USE_I8=0
      I8_SET=1
      shift
      ;;
    --no-cache)
      NO_CACHE=1
      shift
      ;;
    --mp4)
      USE_MP4=1
      shift
      ;;
    --smooth)
      USE_SMOOTH=1
      USE_MP4=1
      shift
      ;;
    --smooth-cpu)
      USE_SMOOTH=1
      USE_SMOOTH_CPU=1
      USE_MP4=1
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
    --no-vae-tiling)
      NO_VAE_TILING=1
      shift
      ;;
    -i|--init-img)
      [[ $# -ge 2 ]] || { echo "Erreur: $1 requiert un chemin d'image." >&2; exit 1; }
      HAS_INIT_IMG=1
      ARGS+=("$1" "$2")
      shift 2
      ;;
    --init-img=*)
      HAS_INIT_IMG=1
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
      if [[ -z "$POSITIONAL_PROMPT" ]]; then
        POSITIONAL_PROMPT="$1"
      else
        ARGS+=("$1")
      fi
      shift
      ;;
  esac
done

has_arg() {
  local needle a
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
  local i=0 a needle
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

if [[ ( "$PROFILE" == "i2v" || "$PROFILE" == "wan13b-i2v" || "$PROFILE" == "wan13b-i2v-fast" ) && "$HAS_INIT_IMG" -eq 0 ]]; then
  echo "Erreur: le profil '$PROFILE' requiert une image initiale via '-i <image>' ou '--init-img <image>'." >&2
  exit 1
fi

if [[ -n "$POSITIONAL_PROMPT" ]] && ! has_arg -p --prompt; then
  ARGS+=(-p "$POSITIONAL_PROMPT")
fi
if ! has_arg -p --prompt; then
  echo "Erreur: aucun prompt fourni. Utilisez '$0 [profil] \"votre prompt\"' ou '-p \"...\"'." >&2
  exit 1
fi
if [[ "$PROFILE" == "wan13b-i2v-fast" ]]; then
  i=0
  while (( i < ${#ARGS[@]} )); do
    if [[ "${ARGS[$i]}" == "-p" || "${ARGS[$i]}" == "--prompt" ]] && (( i + 1 < ${#ARGS[@]} )); then
      if [[ "${ARGS[$((i + 1))]}" != *"<lora:"* ]]; then
        ARGS[$((i + 1))]="${ARGS[$((i + 1))]}, <lora:${WAN13B_SF_LORA}:1.0>"
      fi
      break
    elif [[ "${ARGS[$i]}" == -p=* || "${ARGS[$i]}" == --prompt=* ]]; then
      if [[ "${ARGS[$i]}" != *"<lora:"* ]]; then
        ARGS[$i]="${ARGS[$i]}, <lora:${WAN13B_SF_LORA}:1.0>"
      fi
      break
    fi
    i=$((i + 1))
  done
fi

DEFAULT_W=640
DEFAULT_H=384
DEFAULT_FRAMES=33
DEFAULT_FPS=16
IS_WAN21=0
CLIP_VISION=""
DEFAULT_STEPS=3
DEFAULT_CFG="1.0"
DEFAULT_SAMPLER="lcm"
DEFAULT_FLOW_SHIFT="5.0"
DEFAULT_SIGMAS=""

case "$PROFILE" in
  fast|i2v)
    ;;
  fast-tae)
    USE_TAE=1
    ;;
  fast-tae-hd)
    USE_TAE=1
    DEFAULT_W=768
    DEFAULT_H=448
    ;;
  hd)
    DEFAULT_W=832
    DEFAULT_H=480
    ;;
  vace)
    IS_WAN21=1
    DIFF_MODEL="$VACE_MODEL"
    VAE_MODEL="$WAN21_VAE"
    TAE_MODEL="$WAN21_TAE"
    DEFAULT_FRAMES=49
    DEFAULT_STEPS=20
    DEFAULT_CFG="6.0"
    DEFAULT_SAMPLER="euler"
    DEFAULT_FLOW_SHIFT="3.0"
    ;;
  vace-fast)
    IS_WAN21=1
    DIFF_MODEL="$VACE_FAST_MODEL"
    VAE_MODEL="$WAN21_VAE"
    TAE_MODEL="$WAN21_TAE"
    has_arg --vae || USE_TAE=1
    DEFAULT_FRAMES=49
    DEFAULT_STEPS=4
    DEFAULT_CFG="1.0"
    DEFAULT_SAMPLER="lcm"
    DEFAULT_FLOW_SHIFT="5.0"
    DEFAULT_SIGMAS="1.0,0.9375,0.8333,0.625,0.0"
    ;;
  wan13b-i2v)
    IS_WAN21=1
    DIFF_MODEL="$WAN13B_I2V_MODEL"
    VAE_MODEL="$WAN21_VAE"
    TAE_MODEL="$WAN21_TAE"
    CLIP_VISION="$CLIP_VISION_H"
    DEFAULT_FRAMES=49
    DEFAULT_STEPS=20
    DEFAULT_CFG="6.0"
    DEFAULT_SAMPLER="euler"
    DEFAULT_FLOW_SHIFT="3.0"
    ;;
  wan13b-i2v-fast)
    IS_WAN21=1
    DIFF_MODEL="$WAN13B_I2V_MODEL"
    VAE_MODEL="$WAN21_VAE"
    TAE_MODEL="$WAN21_TAE"
    CLIP_VISION="$CLIP_VISION_H"
    has_arg --vae || USE_TAE=1
    DEFAULT_FRAMES=49
    DEFAULT_STEPS=4
    DEFAULT_CFG="1.0"
    DEFAULT_SAMPLER="lcm"
    DEFAULT_FLOW_SHIFT="5.0"
    DEFAULT_SIGMAS="1.0,0.9375,0.8333,0.625,0.0"
    ;;
esac

# Measured 20-step VACE: i8 gives ~15% sampling win; 3-step profiles keep it opt-in.
if [[ "$I8_SET" -eq 0 && "$PROFILE" == "vace" ]]; then
  USE_I8=1
fi

if [[ "$DRY_RUN" -eq 0 ]]; then
  REQ_DIFF="$(get_arg_val "$DIFF_MODEL" --diffusion-model)"
  REQ_T5="$(get_arg_val "$T5_MODEL" --t5xxl)"
  REQ_CLIP="$(get_arg_val "$CLIP_VISION" --clip_vision)"
  if [[ "$USE_TAE" -eq 1 ]]; then
    REQ_VAE="${CUSTOM_TAE:-$TAE_MODEL}"
  else
    REQ_VAE="$(get_arg_val "$VAE_MODEL" --vae)"
  fi
  check_luks_mount "$REQ_DIFF" "$REQ_T5" "$REQ_VAE" "$REQ_CLIP"
fi

W_VAL="$(get_arg_val "$DEFAULT_W" -W --width)"
H_VAL="$(get_arg_val "$DEFAULT_H" -H --height)"
F_VAL="$(get_arg_val "$DEFAULT_FRAMES" --video-frames)"
FPS_VAL="$(get_arg_val "$DEFAULT_FPS" --fps)"
SEED_VAL="$(get_arg_val "42" -s --seed)"

if [[ "$IS_WAN21" -eq 1 ]]; then
  if [[ "$W_VAL" =~ ^[0-9]+$ ]] && (( W_VAL % 16 != 0 )); then
    echo "Avertissement: largeur $W_VAL non multiple de 16 (recommandé pour Wan 2.1)." >&2
  fi
  if [[ "$H_VAL" =~ ^[0-9]+$ ]] && (( H_VAL % 16 != 0 )); then
    echo "Avertissement: hauteur $H_VAL non multiple de 16 (recommandé pour Wan 2.1)." >&2
  fi
else
  if [[ "$W_VAL" =~ ^[0-9]+$ ]] && (( W_VAL % 32 != 0 )); then
    echo "Avertissement: largeur $W_VAL non multiple de 32 (recommandé pour Wan 2.2 TI2V 5B)." >&2
  fi
  if [[ "$H_VAL" =~ ^[0-9]+$ ]] && (( H_VAL % 32 != 0 )); then
    echo "Avertissement: hauteur $H_VAL non multiple de 32 (recommandé pour Wan 2.2 TI2V 5B)." >&2
  fi
fi
if [[ "$F_VAL" =~ ^[0-9]+$ ]] && (( F_VAL < 1 || (F_VAL - 1) % 4 != 0 )); then
  echo "Avertissement: --video-frames $F_VAL n'est pas de la forme 4k+1 (ex: 17, 25, 33, 49, 65, 81)." >&2
fi

if [[ "$DRY_RUN" -eq 0 ]]; then
  if [[ -f "$GPU_CHECK_SCRIPT" ]]; then
    # shellcheck disable=SC1090
    source "$GPU_CHECK_SCRIPT"
    check_gpu_free 6500 || exit 1
  fi
fi

CMD=("$SD_CLI" -M vid_gen)
has_arg --diffusion-model || CMD+=(--diffusion-model "$DIFF_MODEL")
has_arg --t5xxl || CMD+=(--t5xxl "$T5_MODEL")
[[ -n "$CLIP_VISION" ]] && { has_arg --clip_vision || CMD+=(--clip_vision "$CLIP_VISION"); }
has_arg --lora-model-dir || CMD+=(--lora-model-dir "$MODELS_DIR/lora")

if [[ "$USE_TAE" -eq 1 ]]; then
  TAE_PATH="${CUSTOM_TAE:-$TAE_MODEL}"
  CMD+=(--tae "$TAE_PATH")
  # Wan 2.1 TAE encodes the full 49f source video (~8 GB); tile it by default.
  if [[ "$IS_WAN21" -eq 1 && "$NO_VAE_TILING" -eq 0 ]]; then
    has_arg --vae-tiling || CMD+=(--vae-tiling)
    has_arg --temporal-tiling || CMD+=(--temporal-tiling)
  fi
else
  has_arg --vae || CMD+=(--vae "$VAE_MODEL")
  if [[ "$IS_WAN21" -eq 0 ]]; then
    # Wan 2.2 VAE: larger tiles cut the 256x256/0.5 overlap cost ~1.7x on sm_61.
    VAE_TILE="384x384"
    if [[ "$W_VAL" =~ ^[0-9]+$ && "$H_VAL" =~ ^[0-9]+$ ]] && (( W_VAL >= 800 || H_VAL >= 450 )); then
      VAE_TILE="448x256"
    fi
    has_arg --vae-tiling || CMD+=(--vae-tiling)
    has_arg --vae-tile-size --vae-relative-tile-size || CMD+=(--vae-tile-size "$VAE_TILE")
    has_arg --vae-tile-overlap || CMD+=(--vae-tile-overlap 0.25)
    has_arg --temporal-tiling || CMD+=(--temporal-tiling)
    has_arg --extra-tiling-args || CMD+=(--extra-tiling-args temporal_tile_frames=4,temporal_decode_frames=1)
  else
    has_arg --vae-tiling || CMD+=(--vae-tiling)
    has_arg --temporal-tiling || CMD+=(--temporal-tiling)
  fi
fi

has_arg --cfg-scale || CMD+=(--cfg-scale "$DEFAULT_CFG")
has_arg --flow-shift || CMD+=(--flow-shift "$DEFAULT_FLOW_SHIFT")
has_arg --sampling-method || CMD+=(--sampling-method "$DEFAULT_SAMPLER")

if [[ "$IS_WAN21" -eq 1 ]]; then
  SIGMAS_ADDED=0
  if [[ -n "$DEFAULT_SIGMAS" ]] && ! has_arg --sigmas && ! has_arg --steps; then
    CMD+=(--sigmas "$DEFAULT_SIGMAS")
    SIGMAS_ADDED=1
  fi
  if [[ "$SIGMAS_ADDED" -eq 0 ]]; then
    has_arg --sigmas || { has_arg --steps || CMD+=(--steps "$DEFAULT_STEPS"); }
  fi
  has_arg -n --negative-prompt || CMD+=(-n "$VACE_DEFAULT_NEG")
else
  if ! has_arg --sigmas && ! has_arg --steps && ! has_arg --scheduler; then
    CMD+=(--sigmas 1.0,0.757,0.522,0.0)
  else
    if ! has_arg --sigmas && ! has_arg --scheduler; then
      CMD+=(--scheduler lcm)
    fi
    if ! has_arg --sigmas && ! has_arg --steps; then
      CMD+=(--steps 3)
    fi
  fi
fi

has_arg -W --width || CMD+=(-W "$DEFAULT_W")
has_arg -H --height || CMD+=(-H "$DEFAULT_H")
has_arg --video-frames || CMD+=(--video-frames "$DEFAULT_FRAMES")
has_arg --fps || CMD+=(--fps "$DEFAULT_FPS")

has_arg --offload-to-cpu --params-backend || CMD+=(--offload-to-cpu)
has_arg --flash-attn --fa --diffusion-fa || CMD+=(--flash-attn off,diffusion=on)
has_arg --mmap || CMD+=(--mmap)
has_arg -t --threads || CMD+=(-t 4)

if [[ "$USE_I8" -eq 1 ]] && ! has_arg --linear-type; then
  CMD+=(--linear-type dit=i8)
fi

CLEAN_GEN_AVI=0
if ! has_arg -o --output; then
  mkdir -p "$OUT_DIR"
  OUT_EXT="mp4"
  if [[ "$USE_UPSCALE" -eq 1 || "$USE_SMOOTH" -eq 1 ]]; then
    OUT_EXT="avi"
    USE_MP4=1
    CLEAN_GEN_AVI=1
  fi
  OUT_PATH="$OUT_DIR/vid_${PROFILE}_$(date +%Y%m%d_%H%M%S).${OUT_EXT}"
  CMD+=(-o "$OUT_PATH")
else
  OUT_PATH="$(get_arg_val "$OUT_DIR/output.mp4" -o --output)"
fi

CMD+=("${ARGS[@]}")

if [[ "$DRY_RUN" -eq 1 ]]; then
  printf '%q ' "${CMD[@]}"
  echo ""
  CUR_VID="$OUT_PATH"
  if [[ "$USE_UPSCALE" -eq 1 ]]; then
    UP_AVI="${CUR_VID%.*}_x2.avi"
    run_relayvsr_upscale "$CUR_VID" "$UP_AVI" "$FPS_VAL" 17 "$SEED_VAL" 1
    CUR_VID="$UP_AVI"
  fi
  if [[ "$USE_SMOOTH" -eq 1 ]]; then
    MP4_OUT="${CUR_VID%.*}_32fps.mp4"
    run_ffmpeg_post "$CUR_VID" "$MP4_OUT" 1 1 "$USE_SMOOTH_CPU"
  elif [[ "$USE_MP4" -eq 1 && "${CUR_VID,,}" != *.mp4 ]]; then
    MP4_OUT="${CUR_VID%.*}.mp4"
    run_ffmpeg_post "$CUR_VID" "$MP4_OUT" 0 1 0
  fi
  exit 0
fi

mkdir -p "$OUT_DIR" "$(dirname "$OUT_PATH")"
fan_on
trap fan_off EXIT

if [[ "$USE_UPSCALE" -eq 0 && "$USE_SMOOTH" -eq 0 ]] && { [[ "$USE_MP4" -eq 0 ]] || [[ "${OUT_PATH,,}" == *.mp4 ]]; }; then
  "${CMD[@]}"
  exit $?
fi

"${CMD[@]}"
CUR_VID="$OUT_PATH"
if [[ "$USE_UPSCALE" -eq 1 ]]; then
  UP_AVI="${CUR_VID%.*}_x2.avi"
  run_relayvsr_upscale "$CUR_VID" "$UP_AVI" "$FPS_VAL" 17 "$SEED_VAL" 0
  CUR_VID="$UP_AVI"
fi
if [[ "$USE_SMOOTH" -eq 1 ]]; then
  MP4_OUT="${CUR_VID%.*}_32fps.mp4"
  run_ffmpeg_post "$CUR_VID" "$MP4_OUT" 1 0 "$USE_SMOOTH_CPU"
elif [[ "$USE_MP4" -eq 1 && "${CUR_VID,,}" != *.mp4 ]]; then
  MP4_OUT="${CUR_VID%.*}.mp4"
  run_ffmpeg_post "$CUR_VID" "$MP4_OUT" 0 0 0
fi
if [[ "$CLEAN_GEN_AVI" -eq 1 ]]; then
  rm -f "$OUT_PATH" "$CUR_VID"
fi
