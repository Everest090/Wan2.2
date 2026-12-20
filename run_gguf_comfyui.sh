#!/usr/bin/env bash
# One-command setup + run for Wan2.2-TI2V-5B (GGUF) with ComfyUI.
# Works on CPU or NVIDIA GPU. Replaces the manual steps in RUN_ON_GPU.md.
#
# Examples:
#   bash Wan2.2/run_gguf_comfyui.sh --gpu --prompt "A red ball bouncing on a table"
#   bash Wan2.2/run_gguf_comfyui.sh --cpu --width 256 --height 160 --length 5 --steps 2
#   bash Wan2.2/run_gguf_comfyui.sh --gpu --width 704 --height 480 --length 81 --steps 30
#   bash Wan2.2/run_gguf_comfyui.sh --cpu --preset draft
#   bash Wan2.2/run_gguf_comfyui.sh --cpu --preset reel   # vertical 9:16-style
#   bash Wan2.2/run_gguf_comfyui.sh --cpu --preset long   # 17 frames (0.7 s)
#   bash Wan2.2/run_gguf_comfyui.sh --prompt-file prompts.txt --seeds 42,7,123
#   bash Wan2.2/run_gguf_comfyui.sh --prompt-file prompts.txt --manifest my_batch.json
#   bash Wan2.2/run_gguf_comfyui.sh --check       # verify only
#   bash Wan2.2/run_gguf_comfyui.sh --self-test   # fast check: setup, links, workflow
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"   # .../Wan2.2
WORKSPACE="$(dirname "$SCRIPT_DIR")"
WEIGHTS_DIR="$SCRIPT_DIR/Wan2.2-TI2V-5B-GGUF"
VENV="$SCRIPT_DIR/.venv"
COMFY="$WORKSPACE/ComfyUI"
MARKER="$VENV/.wan_comfyui_ready"

MODE="auto"          # auto | cpu | gpu
PRESET=""            # optional CPU preset: draft | standard | long | reel
PROMPT="Two anthropomorphic cats in comfy boxing gear and bright gloves fight intensely on a spotlighted stage."
IMAGE=""             # optional start image for TI2V (copied to ComfyUI/input)
IMAGE_NAME=""
WIDTH=1280
HEIGHT=704
WIDTH_SET=0         # 1 when --width was given on the command line
HEIGHT_SET=0        # 1 when --height was given on the command line
IMG_W=0             # pixel size of the start image (read when --image is used)
IMG_H=0
LENGTH=121
LENGTH_SET=0        # 1 when --length was given on the command line
STEPS=50
STEPS_SET=0         # 1 when --steps was given on the command line
CFG=5.0
CFG_SET=0           # 1 when --cfg was given on the command line
SHIFT=5.0
SEED=42
NEGATIVE=""          # optional negative prompt (node 5); empty by default
DRY_RUN=0            # 1 when --dry-run was given: print the plan, change nothing
CONTINUE_ON_ERROR=0  # 1 when --continue-on-error was given: keep going after a failed job
BATCH_FAILED=0       # number of failed jobs in this run
PROMPT_FILE=""       # optional file with one prompt per line (blank lines and # lines skipped)
SEEDS=""             # optional comma-separated seed list for a batch (default: --seed)
PROMPT_LIST=()       # prompts to run in sequence (set by load_prompts)
SEED_LIST=()         # seeds to run in sequence (set by load_seeds)
SUM_PROMPT=()        # batch summary rows (filled by --dry-run and by run_one)
SUM_SEED=()
SUM_FRAMES=()
SUM_MP4=()
SUM_TIME=()
MANIFEST=""          # optional path to the batch manifest JSON (--manifest)
MANIFEST_PATH=""     # manifest path used for this run
JOB_NUM=0            # job number for run_one (set by the caller)
PORT=8188
POLL_INTERVAL=10     # seconds between checks of a running job
POLL_TIMEOUT=120     # give up when the server gives no answer for this many seconds
RETRIES=1            # extra attempts after a network or poll failure (0 = no retry)
RAM_WARN_GB=14       # warn when available RAM is below this many GiB (0 = no warning)
KEEP_LAST=0          # keep only the newest N runs of frames and MP4s (0 = keep all)
KEEP_HELPER="$SCRIPT_DIR/cleanup_outputs.py"
KEEP_MP4_DIR="${WAN_KEEP_MP4_DIR:-$SCRIPT_DIR}"              # folder with the MP4 files
KEEP_FRAMES_DIR="${WAN_KEEP_FRAMES_DIR:-$COMFY/output/wan_run}"  # folder with the PNG frames
KEEP_SERVER=0
FORCE_SETUP=0
SETUP_ONLY=0
CHECK=0
SELF_TEST=0
EMIT_WORKFLOW=""

usage() {
  cat <<'EOF'
Usage: run_gguf_comfyui.sh [options]
  --cpu | --gpu        Force CPU or GPU mode (default: auto-detect)
  --preset NAME        CPU preset, all at cfg 5.0 (the model config value;
                       it recommends 50 steps): draft and standard (320x576,
                       9 frames, 6 steps, about 9 min warm), long (320x576, 17
                       frames, 6 steps, 0.7 s at 24 fps, about 16 min cold,
                       softer and more overexposed than the 9-frame clips; 33
                       frames drifts into mush), or reel (320x576, 9 frames, 8
                       steps, vertical, about 11.5 min warm). 1 step with cfg
                       1.0 gives a blurry picture. On a sunflower prompt, 6 and
                       8 steps both gave a clear clip; on a car prompt, both 6
                       and 8 steps gave a smear, so 6 steps is not proven clear
                       for every prompt and reel keeps 8 steps. Single-object
                       and face close-ups work best; wide scenes fail (see
                       CPU_COST.md). Explicit --width/--height/--length/
                       --steps/--cfg values override it.
  --prompt TEXT        Text prompt (default: the two-cat boxing prompt)
  --negative TEXT      Negative prompt (default: empty)
  --prompt-file PATH   Read prompts from PATH: one prompt per line. Blank lines and
                       lines that start with # are skipped. Each prompt runs in turn.
  --seeds LIST         Run several seeds in sequence, comma-separated (e.g. 42,7,123).
                       Every seed runs for every prompt. Default: the --seed value.
  --manifest PATH      Save a JSON batch manifest at PATH with each job's prompt,
                       seed, frames, MP4 path, time, and status. A job with status
                       "finished" whose MP4 is still on disk is skipped on a rerun.
                       Default: run_attempt_artifacts/manifests/batch_<plan hash>.json,
                       so a rerun of the same plan resumes without this option.
                       --dry-run only reports the manifest path and would-be skips.
  --image PATH         Start from an image (TI2V). The file is copied to ComfyUI/input
                       at run time; in --check/--self-test it is only validated.
                       If --width and/or --height are not given, that side is taken
                       from the image and rounded to the nearest multiple of 32.
  --width N            Video width  (default 1280, or from --image; multiple of 32)
  --height N           Video height (default 704, or from --image; multiple of 32)
  --length N           Frame count (default 121, must be 4n+1)
  --steps N            Sampling steps (default 50)
  --cfg F              Classifier-free guidance scale (default 5.0)
  --shift F            Sampling shift (default 5.0)
  --seed N             Random seed (default 42)
  --port N             ComfyUI port (default 8188)
  --poll-interval N    Seconds between checks of a running job (default 10)
  --poll-timeout N     Give up on a job when the server gives no answer for N seconds
                       (default 120). This stops a dead server from polling for hours.
  --retries N          Extra attempts after a network or poll failure (default 1;
                       0 = no retry). A model error or a failed output check is
                       not retried. Frames from a failed attempt are removed first.
  --ram-warn-gb F      Warn before the run when available RAM is below F GiB
                       (default 14; 0 = no warning). Measured CPU peak RAM is
                       11.6 GiB (draft at 6 steps) to 14.4 GiB (reel at 8 steps)
                       on this VM.
  --keep-last N        After each finished job, keep only the newest N runs of
                       frames (ComfyUI/output/wan_run) and MP4 files; delete older
                       ones. Default 0 = keep all. Files from the current run are
                       never deleted. --dry-run shows what would be removed.
  --keep-server        Leave ComfyUI running after the run
  --force-setup        Reinstall Python packages and re-clone ComfyUI
  --setup-only         Install weights, venv, packages, and ComfyUI, link the weights,
                       then exit (no server, no generation)
  --continue-on-error  If a job fails, record it as failed, print the error, and run
                       the remaining jobs. The script still exits 1 at the end and
                       prints the full batch summary table (failed rows say
                       "(failed)"). Without this option, a failed job stops the
                       batch and the partial summary table prints before exit 1.
  --dry-run            Check the options, print the planned jobs and a preview
                       of the batch summary table, then exit (no installs, no
                       server, no generation, no file changes)
  --check              Verify weights, packages, and CPU/GPU mode, then exit
  --self-test          Run --check plus setup, weight links, and workflow checks, then exit
                       (no installs, no server, no generation)
  --emit-workflow P    Print the workflow JSON with output prefix P and exit
  -h, --help           Show this help
EOF
}

while [ $# -gt 0 ]; do
  case "$1" in
    --cpu) MODE="cpu" ;;
    --gpu) MODE="gpu" ;;
    --preset) PRESET="$2"; shift ;;
    --prompt) PROMPT="$2"; shift ;;
    --negative) NEGATIVE="$2"; shift ;;
    --dry-run) DRY_RUN=1 ;;
    --continue-on-error) CONTINUE_ON_ERROR=1 ;;
    --prompt-file) PROMPT_FILE="$2"; shift ;;
    --seeds) SEEDS="$2"; shift ;;
    --manifest) MANIFEST="$2"; shift ;;
    --image) IMAGE="$2"; shift ;;
    --width) WIDTH="$2"; WIDTH_SET=1; shift ;;
    --height) HEIGHT="$2"; HEIGHT_SET=1; shift ;;
    --length) LENGTH="$2"; LENGTH_SET=1; shift ;;
    --steps) STEPS="$2"; STEPS_SET=1; shift ;;
    --cfg) CFG="$2"; CFG_SET=1; shift ;;
    --shift) SHIFT="$2"; shift ;;
    --seed) SEED="$2"; shift ;;
    --port) PORT="$2"; shift ;;
    --poll-interval) POLL_INTERVAL="$2"; shift ;;
    --poll-timeout) POLL_TIMEOUT="$2"; shift ;;
    --retries) RETRIES="$2"; shift ;;
    --ram-warn-gb) RAM_WARN_GB="$2"; shift ;;
    --keep-last) KEEP_LAST="$2"; shift ;;
    --keep-server) KEEP_SERVER=1 ;;
    --force-setup) FORCE_SETUP=1 ;;
    --setup-only) SETUP_ONLY=1 ;;
    --check) CHECK=1 ;;
    --self-test) SELF_TEST=1 ;;
    --emit-workflow) EMIT_WORKFLOW="$2"; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown option: $1" >&2; usage; exit 2 ;;
  esac
  shift
done

# Apply a preset only to settings that were not given explicitly on the command line.
if [ -n "$PRESET" ]; then
  case "$PRESET" in
    draft)    P_W=320; P_H=576; P_L=9; P_S=6; P_C=5.0 ;;
    standard) P_W=320; P_H=576; P_L=9; P_S=6; P_C=5.0 ;;
    long)     P_W=320; P_H=576; P_L=17; P_S=6; P_C=5.0 ;;
    reel)     P_W=320; P_H=576; P_L=9; P_S=8; P_C=5.0 ;;
    *) echo "Unknown --preset value: '$PRESET' (use draft, standard, long, or reel)" >&2; exit 2 ;;
  esac
  if [ "$WIDTH_SET" = "0" ]; then WIDTH="$P_W"; WIDTH_SET=1; fi
  if [ "$HEIGHT_SET" = "0" ]; then HEIGHT="$P_H"; HEIGHT_SET=1; fi
  if [ "$LENGTH_SET" = "0" ]; then LENGTH="$P_L"; fi
  if [ "$STEPS_SET" = "0" ]; then STEPS="$P_S"; fi
  if [ "$CFG_SET" = "0" ]; then CFG="$P_C"; fi
fi

if ! [[ "$POLL_INTERVAL" =~ ^[0-9]+$ ]] || [ "$POLL_INTERVAL" -lt 1 ]; then
  echo "Invalid --poll-interval value: '$POLL_INTERVAL' (use a whole number of seconds, 1 or more)" >&2; exit 2
fi
if ! [[ "$POLL_TIMEOUT" =~ ^[0-9]+$ ]] || [ "$POLL_TIMEOUT" -lt 1 ]; then
  echo "Invalid --poll-timeout value: '$POLL_TIMEOUT' (use a whole number of seconds, 1 or more)" >&2; exit 2
fi
if ! [[ "$RETRIES" =~ ^[0-9]+$ ]]; then
  echo "Invalid --retries value: '$RETRIES' (use a whole number, 0 or more)" >&2; exit 2
fi
if ! [[ "$RAM_WARN_GB" =~ ^[0-9]+([.][0-9]+)?$ ]]; then
  echo "Invalid --ram-warn-gb value: '$RAM_WARN_GB' (use a number, 0 or more)" >&2; exit 2
fi
if ! [[ "$KEEP_LAST" =~ ^[0-9]+$ ]]; then
  echo "Invalid --keep-last value: '$KEEP_LAST' (use a whole number, 0 or more)" >&2; exit 2
fi

if [ -n "$IMAGE" ]; then
  IMAGE_NAME="$(basename "$IMAGE")"
fi

log() { echo "[wan-run] $*"; }

# Warn when available RAM is below RAM_WARN_GB (default 14). CPU runs on this VM
# measured 11.6 GiB (draft, 6 steps) to 14.4 GiB (reel, 8 steps) peak server RAM, so a low-RAM
# machine can be killed for running out of memory. Linux /proc/meminfo only;
# prints nothing on other systems. 0 turns the warning off.
ram_warning() {
  local avail_kb total_kb avail_gb total_gb
  avail_kb=$(awk '/^MemAvailable:/ {print $2}' /proc/meminfo 2>/dev/null || true)
  total_kb=$(awk '/^MemTotal:/ {print $2}' /proc/meminfo 2>/dev/null || true)
  if [ -z "$avail_kb" ] || [ -z "$total_kb" ]; then return 0; fi
  avail_gb=$(awk -v k="$avail_kb" 'BEGIN {printf "%.1f", k / 1048576}')
  total_gb=$(awk -v k="$total_kb" 'BEGIN {printf "%.1f", k / 1048576}')
  if awk -v a="$avail_kb" -v w="$RAM_WARN_GB" 'BEGIN {exit !(a < w * 1048576)}'; then
    log "WARNING: low RAM: ${avail_gb} GiB available of ${total_gb} GiB total (warning limit ${RAM_WARN_GB} GiB)."
    log "WARNING: measured CPU peak RAM is 11.6 GiB (draft at 6 steps) to 14.4 GiB (reel at 8 steps), and a larger size or more frames needs more. The run may be killed for running out of memory."
  elif [ "$RAM_WARN_GB" != "0" ]; then
    log "RAM: ${avail_gb} GiB available of ${total_gb} GiB total (warning limit ${RAM_WARN_GB} GiB)."
  fi
}

# Old-output cleanup: keep only the newest KEEP_LAST runs of MP4s and frame sets.
# Arg 1: delete (default) | preview (changes nothing). TS $2 protects runs of the
# current batch (defaults to RUN_TS). Uses cleanup_outputs.py.
cleanup_old_outputs() {
  [ "$KEEP_LAST" -ge 1 ] || return 0
  local mode="${1:-delete}" protect="${2:-${RUN_TS:-}}" out
  if [ ! -f "$KEEP_HELPER" ]; then
    log "Warning: cleanup helper not found ($KEEP_HELPER); old outputs were not cleaned up."
    return 0
  fi
  local args=(--keep "$KEEP_LAST" --mp4-dir "$KEEP_MP4_DIR" --frames-dir "$KEEP_FRAMES_DIR" --protect "$protect")
  if [ "$mode" = "preview" ]; then args+=(--dry-run); fi
  if ! out="$(python3 "$KEEP_HELPER" "${args[@]}" 2>&1)"; then
    log "Warning: old-output cleanup failed: $out"
    return 0
  fi
  log "$out"
}

# Build the workflow JSON. Used by --self-test and by the real run.
emit_workflow() {
  local prefix="${1:-selftest}"
  WAN_PROMPT="$PROMPT" WAN_WIDTH="$WIDTH" WAN_HEIGHT="$HEIGHT" WAN_LENGTH="$LENGTH" \
  WAN_STEPS="$STEPS" WAN_CFG="$CFG" WAN_SHIFT="$SHIFT" WAN_SEED="$SEED" \
  WAN_PREFIX="$prefix" WAN_IMAGE_NAME="$IMAGE_NAME" WAN_NEGATIVE="$NEGATIVE" python3 - <<'PYEOF'
import json, os

e = os.environ
latent_inputs = {
    "vae": ["3", 0], "width": int(e["WAN_WIDTH"]), "height": int(e["WAN_HEIGHT"]),
    "length": int(e["WAN_LENGTH"]), "batch_size": 1}
image_name = e.get("WAN_IMAGE_NAME", "")
if image_name:
    latent_inputs["start_image"] = ["11", 0]
prompt = {
    "1": {"class_type": "UnetLoaderGGUF", "inputs": {"unet_name": "Wan2.2-TI2V-5B-Q4_K_M.gguf"}},
    "2": {"class_type": "CLIPLoader", "inputs": {"clip_name": "umt5_xxl_fp8_e4m3fn_scaled.safetensors", "type": "wan"}},
    "3": {"class_type": "VAELoader", "inputs": {"vae_name": "wan2.2_vae.safetensors"}},
    "4": {"class_type": "CLIPTextEncode", "inputs": {"text": e["WAN_PROMPT"], "clip": ["2", 0]}},
    "5": {"class_type": "CLIPTextEncode", "inputs": {"text": e["WAN_NEGATIVE"], "clip": ["2", 0]}},
    "6": {"class_type": "Wan22ImageToVideoLatent", "inputs": latent_inputs},
    "7": {"class_type": "ModelSamplingSD3", "inputs": {"model": ["1", 0], "shift": float(e["WAN_SHIFT"])}},
    "8": {"class_type": "KSampler", "inputs": {
        "model": ["7", 0], "seed": int(e["WAN_SEED"]), "steps": int(e["WAN_STEPS"]),
        "cfg": float(e["WAN_CFG"]), "sampler_name": "euler", "scheduler": "simple",
        "positive": ["4", 0], "negative": ["5", 0], "latent_image": ["6", 0], "denoise": 1.0}},
    "9": {"class_type": "VAEDecode", "inputs": {"samples": ["8", 0], "vae": ["3", 0]}},
    "10": {"class_type": "SaveImage", "inputs": {"images": ["9", 0], "filename_prefix": e["WAN_PREFIX"]}},
}
if image_name:
    prompt["11"] = {"class_type": "LoadImage", "inputs": {"image": image_name}}
print(json.dumps(prompt))
PYEOF
}

# Print "W H" for an image file (PNG, JPEG, GIF, BMP, WebP). Uses only the Python standard library.
image_size() {
  python3 - "$1" <<'PYEOF'
import struct, sys

def fail(msg):
    print(msg, file=sys.stderr)
    sys.exit(1)

try:
    with open(sys.argv[1], "rb") as f:
        d = f.read()
except OSError as e:
    fail(f"cannot read file: {e}")

def png(d):
    if d[:8] != b"\x89PNG\r\n\x1a\n" or d[12:16] != b"IHDR":
        return None
    return struct.unpack(">II", d[16:24])

def gif(d):
    if d[:6] not in (b"GIF87a", b"GIF89a"):
        return None
    return struct.unpack("<HH", d[6:10])

def bmp(d):
    if d[:2] != b"BM" or len(d) < 26:
        return None
    w, h = struct.unpack("<ii", d[18:26])
    return abs(w), abs(h)

def webp(d):
    if d[:4] != b"RIFF" or d[8:12] != b"WEBP":
        return None
    kind = d[12:16]
    if kind == b"VP8X":
        return 1 + int.from_bytes(d[24:27], "little"), 1 + int.from_bytes(d[27:30], "little")
    if kind == b"VP8 ":
        return (struct.unpack("<H", d[26:28])[0] & 0x3FFF,
                struct.unpack("<H", d[28:30])[0] & 0x3FFF)
    if kind == b"VP8L":
        bits = struct.unpack("<I", d[21:25])[0]
        return 1 + (bits & 0x3FFF), 1 + ((bits >> 14) & 0x3FFF)
    return None

def jpeg(d):
    if d[:2] != b"\xff\xd8":
        return None
    i, n = 2, len(d)
    while i + 4 <= n:
        if d[i] != 0xFF:
            i += 1
            continue
        while i < n and d[i] == 0xFF:
            i += 1
        if i >= n:
            break
        marker = d[i]
        i += 1
        if marker in (0xD8, 0xD9) or 0xD0 <= marker <= 0xD7:
            continue
        if i + 2 > n:
            break
        seglen = struct.unpack(">H", d[i:i+2])[0]
        if marker in (0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF):
            if i + 7 > n:
                break
            h, w = struct.unpack(">HH", d[i+3:i+7])
            return w, h
        i += seglen
    return None

for fn in (png, jpeg, gif, bmp, webp):
    size = fn(d)
    if size and size[0] > 0 and size[1] > 0:
        print(size[0], size[1])
        sys.exit(0)
fail("unsupported or damaged image (need PNG, JPEG, GIF, BMP, or WebP)")
PYEOF
}

# When --image is used and --width/--height are not given, take that side from the
# image. Round it to the nearest multiple of 32 (minimum 32) so the workflow is valid.
resolve_size_from_image() {
  local dims
  if ! dims="$(image_size "$IMAGE")"; then
    return 1
  fi
  read -r IMG_W IMG_H <<< "$dims"
  local r
  if [ "$WIDTH_SET" = "0" ]; then
    r=$(( (IMG_W + 16) / 32 * 32 )); [ "$r" -lt 32 ] && r=32; WIDTH="$r"
  fi
  if [ "$HEIGHT_SET" = "0" ]; then
    r=$(( (IMG_H + 16) / 32 * 32 )); [ "$r" -lt 32 ] && r=32; HEIGHT="$r"
  fi
  return 0
}

# Fill PROMPT_LIST: from --prompt-file (one prompt per line; blank lines and # comment
# lines are skipped), or the single --prompt value. Returns 1 with a message on stderr.
load_prompts() {
  PROMPT_LIST=()
  if [ -z "$PROMPT_FILE" ]; then
    PROMPT_LIST=("$PROMPT")
    return 0
  fi
  if [ ! -f "$PROMPT_FILE" ] || [ ! -r "$PROMPT_FILE" ]; then
    echo "Prompt file not found or not readable: $PROMPT_FILE" >&2
    return 1
  fi
  local line
  while IFS= read -r line || [ -n "$line" ]; do
    line="${line%$'\r'}"
    if [[ "$line" =~ ^[[:space:]]*$ ]] || [[ "$line" =~ ^[[:space:]]*# ]]; then continue; fi
    PROMPT_LIST+=("$line")
  done < "$PROMPT_FILE"
  if [ "${#PROMPT_LIST[@]}" -eq 0 ]; then
    echo "Prompt file has no prompts (empty, or only blank lines and # comments): $PROMPT_FILE" >&2
    return 1
  fi
  return 0
}

# Fill SEED_LIST: from --seeds "42,7,123", or the single --seed value.
# Returns 1 with a message on stderr when a seed is not a whole number.
load_seeds() {
  SEED_LIST=()
  if [ -z "$SEEDS" ]; then
    SEED_LIST=("$SEED")
    return 0
  fi
  if ! [[ "$SEEDS" =~ ^[0-9]+([[:space:]]*,[[:space:]]*[0-9]+)*$ ]]; then
    echo "Invalid --seeds value: '$SEEDS' (use non-negative whole numbers separated by commas, e.g. 42,7,123)" >&2
    return 1
  fi
  local item
  local IFS=','
  for item in $SEEDS; do
    item="${item//[[:space:]]/}"
    SEED_LIST+=("$item")
  done
  return 0
}

# Clean one prompt for a single table cell: no line breaks, no '|', max 48 chars.
summary_prompt() {
  local p="$1"
  p="${p//|//}"
  p="${p//$'\t'/ }"
  p="${p//$'\r'/ }"
  p="${p//$'\n'/ }"
  if [ "${#p}" -gt 48 ]; then p="${p:0:45}..."; fi
  printf '%s' "$p"
}

# Print the batch summary table from the SUM_* arrays. Arg 1: preview | final.
print_summary() {
  local mode="${1:-final}" p i
  if [ "$mode" = "preview" ]; then
    log "Batch summary (preview):"
  else
    log "Batch summary:"
  fi
  printf '  %-3s  %-48s  %-6s  %-6s  %-60s  %s\n' "Job" "Prompt" "Seed" "Frames" "MP4" "Time"
  for i in "${!SUM_PROMPT[@]}"; do
    p="$(summary_prompt "${SUM_PROMPT[$i]}")"
    printf '  %-3s  %-48s  %-6s  %-6s  %-60s  %s\n' \
      "$((i + 1))" "$p" "${SUM_SEED[$i]}" "${SUM_FRAMES[$i]}" "${SUM_MP4[$i]}" "${SUM_TIME[$i]}"
  done
}

# Manifest helpers: run batch_manifest.py with the current plan as arguments.
MANIFEST_HELPER="$SCRIPT_DIR/batch_manifest.py"
build_manifest_args() {
  MANIFEST_ARGS=("$WIDTH" "$HEIGHT" "$LENGTH" "$STEPS" "$CFG" "$SHIFT" "$NEGATIVE" "$IMAGE_NAME" \
    "${#PROMPT_LIST[@]}" "${PROMPT_LIST[@]}" "${#SEED_LIST[@]}" "${SEED_LIST[@]}")
}
resolve_manifest_path() {
  build_manifest_args
  if [ -n "$MANIFEST" ]; then
    MANIFEST_PATH="$MANIFEST"
  else
    local key
    key="$(python3 "$MANIFEST_HELPER" key "${MANIFEST_ARGS[@]}")" || return 1
    MANIFEST_PATH="$SCRIPT_DIR/run_attempt_artifacts/manifests/batch_${key}.json"
  fi
  return 0
}
manifest_init() {
  build_manifest_args
  python3 "$MANIFEST_HELPER" init "$MANIFEST_PATH" "${MANIFEST_ARGS[@]}" >/dev/null
}
# Return 0 when JOB (for PROMPT text $2 and SEED $3) is finished in the manifest and its
# recorded MP4 (if any) still exists. Sets JF_FRAMES, JF_MP4, JF_SECONDS, JF_LOG.
job_finished() {
  local job="$1" want_prompt="$2" want_seed="$3"
  JF_FRAMES=""; JF_MP4=""; JF_SECONDS=""; JF_LOG=""
  [ -f "$MANIFEST_PATH" ] || return 1
  local lines=()
  mapfile -t lines < <(python3 "$MANIFEST_HELPER" status "$MANIFEST_PATH" "$job" 2>/dev/null) || return 1
  [ "${#lines[@]}" -ge 7 ] || return 1
  [ "${lines[0]}" = "finished" ] || return 1
  [ "${lines[5]}" = "$want_prompt" ] || return 1
  [ "${lines[6]}" = "$want_seed" ] || return 1
  if [ -n "${lines[3]}" ] && [ ! -f "${lines[3]}" ]; then return 1; fi
  JF_FRAMES="${lines[1]}"; JF_SECONDS="${lines[2]}"; JF_MP4="${lines[3]}"; JF_LOG="${lines[4]}"
  return 0
}
# Add a summary table row for a skipped job (uses JF_* from job_finished).
record_skipped_row() {
  local mp4_disp="none"
  if [ -n "$JF_MP4" ]; then mp4_disp="$JF_MP4"; fi
  SUM_PROMPT+=("$2")
  SUM_SEED+=("$3")
  SUM_FRAMES+=("${JF_FRAMES:-0}")
  SUM_MP4+=("$mp4_disp")
  SUM_TIME+=("${JF_SECONDS:-0}s (skipped)")
}

for tool in python3 git curl; do
  command -v "$tool" >/dev/null 2>&1 || { echo "Missing required tool: $tool" >&2; exit 1; }
done

if [ -n "$EMIT_WORKFLOW" ]; then
  # stdout must stay pure JSON, so errors go to stderr.
  if [ -n "$IMAGE" ] && { [ "$WIDTH_SET" = "0" ] || [ "$HEIGHT_SET" = "0" ]; }; then
    if [ ! -f "$IMAGE" ] || [ ! -r "$IMAGE" ] || [ ! -s "$IMAGE" ]; then
      echo "Cannot read image size: $IMAGE not found, not readable, or empty" >&2
      exit 1
    fi
    if ! resolve_size_from_image; then
      echo "Cannot read image size: $IMAGE" >&2
      exit 1
    fi
  fi
  if [ -n "$PROMPT_FILE" ]; then
    if ! load_prompts; then exit 1; fi
    PROMPT="${PROMPT_LIST[0]}"
  fi
  if [ -n "$SEEDS" ]; then
    if ! load_seeds; then exit 1; fi
    SEED="${SEED_LIST[0]}"
  fi
  emit_workflow "$EMIT_WORKFLOW"
  exit 0
fi

# ---------- check / self-test mode: verify only, change nothing ----------
if [ "$CHECK" = "1" ] || [ "$SELF_TEST" = "1" ]; then
  FAIL=0
  if [ "$SELF_TEST" = "1" ]; then
    log "Self-test: verifying weights, packages, mode, setup, weight links, and workflow (no installs, no server, no generation)."
  else
    log "Check mode: verifying weights, packages, and mode (no installs, no server, no generation)."
  fi

  # prompt file and seed list (only checked when the option is given)
  PROMPT_LIST=()
  SEED_LIST=()
  if [ -n "$PROMPT_FILE" ]; then
    if load_prompts; then
      log "OK   prompt-file: $PROMPT_FILE (${#PROMPT_LIST[@]} prompt(s))"
    else
      echo "FAIL prompt-file: $PROMPT_FILE"
      FAIL=1
    fi
  fi
  if [ -n "$SEEDS" ]; then
    if load_seeds; then
      log "OK   seeds: ${#SEED_LIST[@]} seed(s): ${SEED_LIST[*]}"
    else
      echo "FAIL seeds: $SEEDS"
      FAIL=1
    fi
  fi
  if [ -n "$PRESET" ]; then
    log "OK   preset: $PRESET (${WIDTH}x${HEIGHT}, ${LENGTH} frames, ${STEPS} step(s), cfg ${CFG})"
  fi

  # weights against manifest.json
  if [ -f "$WEIGHTS_DIR/manifest.json" ]; then
    python3 - "$WEIGHTS_DIR" <<'PYEOF' || FAIL=1
import hashlib, json, os, sys
root = sys.argv[1]
man = json.load(open(os.path.join(root, "manifest.json")))
bad = 0
total = 0
for f in man["files"]:
    p = os.path.join(root, f["local_path"])
    if not os.path.exists(p):
        print(f"FAIL weights: missing {f['local_path']}"); bad += 1; continue
    sz = os.path.getsize(p)
    if sz != f["size_bytes"]:
        print(f"FAIL weights: size {f['local_path']} got {sz} expected {f['size_bytes']}"); bad += 1; continue
    if f.get("sha256"):
        h = hashlib.sha256()
        with open(p, "rb") as fh:
            for b in iter(lambda: fh.read(8 << 20), b""):
                h.update(b)
        if h.hexdigest() != f["sha256"]:
            print(f"FAIL weights: sha256 mismatch {f['local_path']}"); bad += 1; continue
    total += sz
    print(f"OK   weights: {f['local_path']} ({sz/1e9:.2f} GB)")
print(f"OK   weights total: {total/1e9:.2f} GB, {len(man['files'])} files")
sys.exit(1 if bad else 0)
PYEOF
  else
    echo "FAIL weights: $WEIGHTS_DIR/manifest.json not found (run without --check to download)"
    FAIL=1
  fi

  # Python packages in the venv
  if [ -x "$VENV/bin/python" ]; then
    "$VENV/bin/python" - <<'PYEOF' || FAIL=1
import importlib, sys
mods = ["torch", "torchvision", "torchaudio", "transformers", "tokenizers",
        "safetensors", "numpy", "cv2", "gguf", "sentencepiece", "imageio_ffmpeg"]
bad = 0
for name in mods:
    try:
        m = importlib.import_module(name)
        print(f"OK   package: {name} {getattr(m, '__version__', '')}")
    except Exception as e:
        print(f"FAIL package: {name}: {type(e).__name__}: {e}"); bad += 1
sys.exit(1 if bad else 0)
PYEOF
    if PC="$("$VENV/bin/python" -m pip check 2>&1)"; then
      log "OK   pip check: $PC"
    else
      echo "FAIL pip check: $PC"
      FAIL=1
    fi
  else
    echo "FAIL venv: $VENV not found (run without --check to create it)"
    FAIL=1
  fi

  # ComfyUI and the GGUF node
  if [ -d "$COMFY/.git" ]; then
    log "OK   ComfyUI: $COMFY"
  else
    echo "FAIL ComfyUI: not installed at $COMFY (run without --check to install)"
    FAIL=1
  fi
  if [ -d "$COMFY/custom_nodes/ComfyUI-GGUF" ]; then
    log "OK   ComfyUI-GGUF node present"
  else
    echo "FAIL ComfyUI-GGUF node missing"
    FAIL=1
  fi

  # optional TI2V start image
  if [ -n "$IMAGE" ]; then
    if [ ! -f "$IMAGE" ] || [ ! -r "$IMAGE" ] || [ ! -s "$IMAGE" ]; then
      echo "FAIL image: $IMAGE not found, not readable, or empty"
      FAIL=1
    elif python3 - "$IMAGE" <<'PYEOF'
import mimetypes, sys
p = sys.argv[1]
m, _ = mimetypes.guess_type(p, strict=False)
if not (m or "").startswith("image/"):
    print(f"FAIL image: {p} is not an image file type ({m or 'unknown'})")
    sys.exit(1)
print(f"OK   image: {p} ({m})")
PYEOF
    then
      if resolve_size_from_image; then
        if [ "$WIDTH_SET" = "0" ] || [ "$HEIGHT_SET" = "0" ]; then
          log "OK   size: ${WIDTH}x${HEIGHT} (image is ${IMG_W}x${IMG_H}; rounded to multiples of 32)"
        else
          log "OK   size: ${WIDTH}x${HEIGHT} (given; image is ${IMG_W}x${IMG_H})"
        fi
      else
        echo "FAIL image: cannot read the pixel size of $IMAGE (need PNG, JPEG, GIF, BMP, or WebP)"
        FAIL=1
      fi
    else FAIL=1; fi
  fi

  # CPU or GPU mode
  GPU_OK=0
  if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi -L >/dev/null 2>&1 \
     && [ -x "$VENV/bin/python" ] \
     && "$VENV/bin/python" -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)" >/dev/null 2>&1; then
    GPU_OK=1
  fi
  if [ "$GPU_OK" = "1" ]; then
    "$VENV/bin/python" -c "import torch; p=torch.cuda.get_device_properties(0); print(f'OK   GPU: {p.name}, {p.total_memory/2**30:.1f} GiB VRAM')"
    log "OK   mode: GPU available"
  elif [ "$MODE" = "gpu" ]; then
    echo "FAIL mode: --gpu requested but CUDA is not available (install a CUDA build of torch or use --cpu)"
    FAIL=1
  else
    log "OK   mode: CPU (no usable NVIDIA GPU detected)"
  fi

  # self-test extras: setup marker, weight links, and workflow
  if [ "$SELF_TEST" = "1" ]; then
    if [ -f "$MARKER" ] && [ -d "$COMFY/.git" ] && [ -d "$COMFY/custom_nodes/ComfyUI-GGUF" ]; then
      log "OK   setup: setup marker present and ComfyUI + ComfyUI-GGUF installed"
    else
      echo "FAIL setup: setup incomplete (marker, ComfyUI, or ComfyUI-GGUF missing; run without --self-test to install)"
      FAIL=1
    fi

    if [ -d "$COMFY/models" ]; then
      python3 - "$WEIGHTS_DIR" "$COMFY" <<'PYEOF' || FAIL=1
import os, sys
weights, comfy = sys.argv[1], sys.argv[2]
links = [
    ("diffusion_models", "Wan2.2-TI2V-5B-Q4_K_M.gguf"),
    ("text_encoders", "umt5_xxl_fp8_e4m3fn_scaled.safetensors"),
    ("vae", "wan2.2_vae.safetensors"),
]
bad = 0
for folder, name in links:
    link = os.path.join(comfy, "models", folder, name)
    target = os.path.realpath(os.path.join(weights, folder, name))
    if not os.path.islink(link) and not os.path.isfile(link):
        print(f"FAIL link: {folder}/{name} missing in ComfyUI models"); bad += 1; continue
    if not os.path.exists(link):
        print(f"FAIL link: {folder}/{name} points to a missing file"); bad += 1; continue
    if os.path.realpath(link) != target:
        print(f"FAIL link: {folder}/{name} points to {os.path.realpath(link)}, expected {target}"); bad += 1; continue
    print(f"OK   link: {folder}/{name} -> weights")
sys.exit(1 if bad else 0)
PYEOF
    else
      echo "FAIL link: $COMFY/models not found (run without --self-test to install and link)"
      FAIL=1
    fi

    if ! command -v python3 >/dev/null 2>&1; then
      FAIL=1
    else
      # Validate the workflow with the first prompt and first seed of the selected set.
      if [ "${#PROMPT_LIST[@]}" -gt 0 ]; then PROMPT="${PROMPT_LIST[0]}"; fi
      if [ "${#SEED_LIST[@]}" -gt 0 ]; then SEED="${SEED_LIST[0]}"; fi
      WAN_WORKFLOW="$(emit_workflow)" COMFY="$COMFY" WAN_IMAGE_PATH="$IMAGE" \
      WAN_EXPECT_PROMPT="$PROMPT" WAN_EXPECT_NEGATIVE="$NEGATIVE" WAN_EXPECT_SEED="$SEED" \
      WAN_EXPECT_WIDTH="$WIDTH" WAN_EXPECT_HEIGHT="$HEIGHT" WAN_EXPECT_LENGTH="$LENGTH" \
      WAN_EXPECT_STEPS="$STEPS" WAN_EXPECT_CFG="$CFG" python3 - <<'PYEOF' || FAIL=1
import json, os, sys

wf = json.loads(os.environ["WAN_WORKFLOW"])
comfy = os.environ["COMFY"]
img_path = os.environ.get("WAN_IMAGE_PATH", "")
bad = 0

# 0. start_image wiring: LoadImage only when --image is given, linked to the latent node
latent_nodes = [(cid, n) for cid, n in wf.items() if n["class_type"] == "Wan22ImageToVideoLatent"]
img_nodes = [(cid, n) for cid, n in wf.items() if n["class_type"] == "LoadImage"]
if img_path:
    want = os.path.basename(img_path)
    if len(img_nodes) != 1:
        print(f"FAIL workflow: expected one LoadImage node, found {len(img_nodes)}"); bad += 1
    else:
        img_id, img_node = img_nodes[0]
        got = img_node["inputs"].get("image")
        if got != want:
            print(f"FAIL workflow: LoadImage asks for {got}, expected {want}"); bad += 1
        else:
            print(f"OK   workflow: LoadImage node {img_id} uses {want}")
        for cid, node in latent_nodes:
            if node["inputs"].get("start_image") != [img_id, 0]:
                print(f"FAIL workflow: node {cid} start_image is not linked to LoadImage {img_id}"); bad += 1
            else:
                print(f"OK   workflow: node {cid} start_image <- LoadImage {img_id}")
else:
    if img_nodes:
        print("FAIL workflow: LoadImage node present but no --image given"); bad += 1
    for cid, node in latent_nodes:
        if "start_image" in node["inputs"]:
            print(f"FAIL workflow: node {cid} has start_image but no --image given"); bad += 1

# 1. sizes: width and height multiples of 32, length 4n+1, positive steps/cfg
for node in wf.values():
    if node["class_type"] == "Wan22ImageToVideoLatent":
        w, h, n = node["inputs"]["width"], node["inputs"]["height"], node["inputs"]["length"]
        if w % 32 or h % 32:
            print(f"FAIL workflow: size {w}x{h} is not a multiple of 32"); bad += 1
        if (n - 1) % 4:
            print(f"FAIL workflow: length {n} is not 4n+1"); bad += 1
    if node["class_type"] == "KSampler":
        if node["inputs"]["steps"] < 1:
            print(f"FAIL workflow: steps {node['inputs']['steps']} is below 1"); bad += 1
        if node["inputs"]["cfg"] <= 0:
            print(f"FAIL workflow: cfg {node['inputs']['cfg']} is not positive"); bad += 1

# 2. every input link points to a node that exists
for cid, node in wf.items():
    for key, val in node["inputs"].items():
        if isinstance(val, list) and len(val) == 2 and isinstance(val[0], str):
            if val[0] not in wf:
                print(f"FAIL workflow: node {cid}.{key} points to missing node {val[0]}"); bad += 1

# 3. every node class is defined or registered somewhere in ComfyUI / custom_nodes
chunks = []
for root, dirs, files in os.walk(comfy):
    dirs[:] = [d for d in dirs if d not in (".git", "output", "temp", "models", "venv", ".venv", "__pycache__")]
    for fn in files:
        if fn.endswith(".py"):
            try:
                with open(os.path.join(root, fn), encoding="utf-8", errors="ignore") as f:
                    chunks.append(f.read())
            except OSError:
                pass
source = "\n".join(chunks)
for cid, node in wf.items():
    ct = node["class_type"]
    if ct in source:
        print(f"OK   workflow: node {cid} {ct}")
    else:
        print(f"FAIL workflow: node {cid} class {ct} not found in ComfyUI source"); bad += 1

# 4. the file names the loaders ask for exist through the linked model folders
for ct, field, folder in [("UnetLoaderGGUF", "unet_name", "diffusion_models"),
                          ("CLIPLoader", "clip_name", "text_encoders"),
                          ("VAELoader", "vae_name", "vae")]:
    names = [n["inputs"].get(field) for n in wf.values() if n["class_type"] == ct]
    if not names:
        print(f"FAIL workflow: no {ct} node using {field}"); bad += 1
        continue
    for name in names:
        p = os.path.join(comfy, "models", folder, name)
        if os.path.exists(p):
            print(f"OK   workflow: {ct} finds models/{folder}/{name}")
        else:
            print(f"FAIL workflow: {ct} asks for models/{folder}/{name}, file not found"); bad += 1

# 5. the positive prompt, negative prompt, and seed match the selected values
want_prompt = os.environ["WAN_EXPECT_PROMPT"]
want_negative = os.environ.get("WAN_EXPECT_NEGATIVE", "")
want_seed = int(os.environ["WAN_EXPECT_SEED"])
for n in wf.values():
    if n["class_type"] == "KSampler":
        pos = wf[n["inputs"]["positive"][0]]["inputs"].get("text")
        neg = wf[n["inputs"]["negative"][0]]["inputs"].get("text")
        if pos != want_prompt:
            print("FAIL workflow: positive prompt text does not match the selected prompt"); bad += 1
        if neg != want_negative:
            print(f"FAIL workflow: negative prompt text is {neg!r}, expected {want_negative!r}"); bad += 1
        if n["inputs"].get("seed") != want_seed:
            print(f"FAIL workflow: KSampler seed is {n['inputs'].get('seed')}, expected {want_seed}"); bad += 1
        if pos == want_prompt and neg == want_negative and n["inputs"].get("seed") == want_seed:
            print(f"OK   workflow: prompt, negative prompt, and seed match the selected values (seed {want_seed})")

# 6. latent size/frame count and sampler steps/cfg match the selected values
want_w = int(os.environ["WAN_EXPECT_WIDTH"])
want_h = int(os.environ["WAN_EXPECT_HEIGHT"])
want_l = int(os.environ["WAN_EXPECT_LENGTH"])
want_s = int(os.environ["WAN_EXPECT_STEPS"])
want_c = float(os.environ["WAN_EXPECT_CFG"])
settings_ok = True
for cid, node in wf.items():
    if node["class_type"] == "Wan22ImageToVideoLatent":
        got = (node["inputs"]["width"], node["inputs"]["height"], node["inputs"]["length"])
        if got != (want_w, want_h, want_l):
            print(f"FAIL workflow: node {cid} is {got[0]}x{got[1]}, {got[2]} frames; expected {want_w}x{want_h}, {want_l} frames")
            bad += 1; settings_ok = False
    if node["class_type"] == "KSampler":
        got_s, got_c = node["inputs"]["steps"], float(node["inputs"]["cfg"])
        if got_s != want_s or abs(got_c - want_c) > 1e-9:
            print(f"FAIL workflow: node {cid} has {got_s} steps, cfg {got_c}; expected {want_s} steps, cfg {want_c}")
            bad += 1; settings_ok = False
if settings_ok:
    print(f"OK   workflow: settings match the selected values ({want_w}x{want_h}, {want_l} frames, {want_s} step(s), cfg {want_c})")

print(f"OK   workflow: {len(wf)} nodes validated" if not bad else f"FAIL workflow: {bad} problem(s)")
sys.exit(1 if bad else 0)
PYEOF
    fi
  fi

  if [ "$FAIL" = "0" ]; then
    log "CHECK PASSED"
    exit 0
  else
    log "CHECK FAILED"
    exit 1
  fi
fi

# Validate the start image before any setup work.
if [ -n "$IMAGE" ]; then
  if [ ! -f "$IMAGE" ] || [ ! -r "$IMAGE" ] || [ ! -s "$IMAGE" ]; then
    echo "Image not found, not readable, or empty: $IMAGE" >&2
    exit 1
  fi
  if ! python3 - "$IMAGE" <<'PYEOF'
import mimetypes, sys
m, _ = mimetypes.guess_type(sys.argv[1], strict=False)
sys.exit(0 if (m or "").startswith("image/") else 1)
PYEOF
  then
    echo "Not an image file type: $IMAGE" >&2
    exit 1
  fi
  if ! resolve_size_from_image; then
    echo "Cannot read the pixel size of $IMAGE (need PNG, JPEG, GIF, BMP, or WebP)" >&2
    exit 1
  fi
  if [ "$WIDTH_SET" = "0" ] || [ "$HEIGHT_SET" = "0" ]; then
    log "Size: ${WIDTH}x${HEIGHT} (from image ${IMG_W}x${IMG_H}; rounded to multiples of 32)"
  fi
fi

# Validate the prompt file and seed list before any setup work.
if ! load_prompts; then exit 1; fi
if ! load_seeds; then exit 1; fi
if [ -n "$PROMPT_FILE" ]; then log "Prompt file: $PROMPT_FILE (${#PROMPT_LIST[@]} prompt(s))"; fi
if [ -n "$SEEDS" ]; then log "Seeds: ${SEED_LIST[*]} (${#SEED_LIST[@]})"; fi

if [ -n "$PRESET" ]; then
  log "Preset: $PRESET (${WIDTH}x${HEIGHT}, ${LENGTH} frames, ${STEPS} step(s), cfg ${CFG})"
fi

# Pick the manifest path (does not write anything here).
if [ ! -f "$MANIFEST_HELPER" ]; then
  echo "Missing manifest helper: $MANIFEST_HELPER" >&2
  exit 1
fi
if ! resolve_manifest_path; then
  echo "Cannot build the batch manifest path" >&2
  exit 1
fi

# --dry-run stops here: print the plan, then exit. No setup, server, or files.
if [ "$DRY_RUN" = "1" ]; then
  TOTAL_RUNS=$(( ${#PROMPT_LIST[@]} * ${#SEED_LIST[@]} ))
  RUN_TS_PLAN="$(date +%Y%m%d_%H%M%S)"
  log "Dry run: no setup, no server, no generation, no file changes."
  log "Settings: ${WIDTH}x${HEIGHT}, ${LENGTH} frames, ${STEPS} steps, cfg ${CFG}, shift ${SHIFT}, port ${PORT}"
  log "Poll: every ${POLL_INTERVAL}s, give up after ${POLL_TIMEOUT}s with no answer, ${RETRIES} retry attempt(s)"
  ram_warning
  if [ "$KEEP_LAST" -ge 1 ]; then cleanup_old_outputs preview "$RUN_TS_PLAN"; fi
  if [ -n "$IMAGE" ]; then log "Start image: $IMAGE_NAME (TI2V)"; fi
  log "Negative prompt: ${NEGATIVE:-<empty>}"
  log "Jobs: ${#PROMPT_LIST[@]} prompt(s) x ${#SEED_LIST[@]} seed(s) = $TOTAL_RUNS run(s)"
  log "Manifest: $MANIFEST_PATH"
  PLAN_NUM=0
  PLAN_SKIPS=0
  for pi in "${!PROMPT_LIST[@]}"; do
    for si in "${!SEED_LIST[@]}"; do
      PLAN_NUM=$((PLAN_NUM + 1))
      if [ "$TOTAL_RUNS" -eq 1 ]; then
        PLAN_BASE="run_${RUN_TS_PLAN}"
      else
        PLAN_BASE="run_${RUN_TS_PLAN}_p$((pi + 1))_n$((si + 1))_seed${SEED_LIST[$si]}"
      fi
      log "Job $PLAN_NUM: prompt $((pi + 1)), seed ${SEED_LIST[$si]} -> prefix wan_run/${PLAN_BASE}, MP4 wan2.2_ti2v_5b_${PLAN_BASE}.mp4"
      log "  Prompt: ${PROMPT_LIST[$pi]}"
      if job_finished "$PLAN_NUM" "${PROMPT_LIST[$pi]}" "${SEED_LIST[$si]}"; then
        PLAN_SKIPS=$((PLAN_SKIPS + 1))
        log "  Finished in manifest; a real run would skip it ($JF_MP4, ${JF_SECONDS}s)"
      fi
      SUM_PROMPT+=("${PROMPT_LIST[$pi]}")
      SUM_SEED+=("${SEED_LIST[$si]}")
      SUM_FRAMES+=("$LENGTH")
      SUM_MP4+=("$SCRIPT_DIR/wan2.2_ti2v_5b_${PLAN_BASE}.mp4")
      SUM_TIME+=("(planned)")
    done
  done
  if [ "$PLAN_SKIPS" -gt 0 ]; then
    log "Resume: $PLAN_SKIPS of $TOTAL_RUNS job(s) already finished would be skipped."
  fi
  print_summary preview
  log "Dry run complete. Nothing was changed."
  exit 0
fi

# ---------- batch manifest ----------
# Create or update the manifest before setup. Finished rows that match are kept.
# --setup-only changes nothing here (no manifest, no generation).
TOTAL_RUNS=$(( ${#PROMPT_LIST[@]} * ${#SEED_LIST[@]} ))
if [ "$SETUP_ONLY" != "1" ]; then
  if ! manifest_init; then
    echo "Cannot write the batch manifest: $MANIFEST_PATH" >&2
    exit 1
  fi
  log "Manifest: $MANIFEST_PATH"

  # If every job is already finished, skip setup, the server, and generation.
  PENDING_RUNS=0
  CHECK_NUM=0
  for pi in "${!PROMPT_LIST[@]}"; do
    for si in "${!SEED_LIST[@]}"; do
      CHECK_NUM=$((CHECK_NUM + 1))
      job_finished "$CHECK_NUM" "${PROMPT_LIST[$pi]}" "${SEED_LIST[$si]}" || PENDING_RUNS=$((PENDING_RUNS + 1))
    done
  done
  if [ "$PENDING_RUNS" -eq 0 ]; then
    log "All $TOTAL_RUNS job(s) are already finished in the manifest; skipping setup, server, and generation."
    RUN_NUM=0
    for pi in "${!PROMPT_LIST[@]}"; do
      for si in "${!SEED_LIST[@]}"; do
        RUN_NUM=$((RUN_NUM + 1))
        job_finished "$RUN_NUM" "${PROMPT_LIST[$pi]}" "${SEED_LIST[$si]}"
        log "Skip job $RUN_NUM of $TOTAL_RUNS: already finished ($JF_MP4, ${JF_SECONDS}s)"
        record_skipped_row "$RUN_NUM" "${PROMPT_LIST[$pi]}" "${SEED_LIST[$si]}"
      done
    done
    print_summary final
    exit 0
  fi
fi

# ---------- 1. weights ----------
if [ ! -f "$WEIGHTS_DIR/manifest.json" ]; then
  log "Weights not found. Downloading Wan2.2-TI2V-5B GGUF set (11.6 GB) ..."
  python3 "$SCRIPT_DIR/download_ti2v5b_gguf.py"
fi
log "Weights: $WEIGHTS_DIR"

# ---------- 2. Python environment ----------
if [ ! -x "$VENV/bin/python" ]; then
  log "Creating virtual environment at $VENV ..."
  python3 -m venv "$VENV"
fi
# shellcheck disable=SC1091
source "$VENV/bin/activate"

# Fix the decord 0.6.0 wheel metadata so `pip check` exits 0 (safe to run again).
if [ -f "$SCRIPT_DIR/fix_decord_metadata.py" ]; then
  DECORD_FIX="$(python "$SCRIPT_DIR/fix_decord_metadata.py" 2>/dev/null || true)"
  if [ -n "$DECORD_FIX" ]; then log "$DECORD_FIX"; fi
fi

# ---------- 3. ComfyUI + packages ----------
if [ ! -f "$MARKER" ] || [ "$FORCE_SETUP" = "1" ]; then
  log "Installing Python packages and ComfyUI (first run only) ..."
  pip install -q --upgrade pip
  pip install -q torch torchvision torchaudio
  if [ ! -d "$COMFY/.git" ]; then
    git clone --depth 1 https://github.com/comfyanonymous/ComfyUI.git "$COMFY"
  fi
  if [ ! -d "$COMFY/custom_nodes/ComfyUI-GGUF/.git" ]; then
    git clone --depth 1 https://github.com/city96/ComfyUI-GGUF.git "$COMFY/custom_nodes/ComfyUI-GGUF"
  fi
  pip install -q gguf sentencepiece protobuf imageio-ffmpeg
  pip install -q -r "$COMFY/requirements.txt"
  # ComfyUI requirements may upgrade these; pin back to the versions the Wan repo expects.
  # `kernels` conflicts with the pinned huggingface-hub and is optional, so remove it (pip check stays clean).
  pip uninstall -y opencv-python opencv-python-headless kernels >/dev/null 2>&1 || true
  pip install -q "opencv-python-headless==4.11.0.86" "numpy==1.26.4" "transformers==4.51.3" \
    "huggingface-hub<2" "tokenizers<0.22" "scipy<1.16" "librosa<1.0" "pyarrow<21" "contourpy<1.4"
  touch "$MARKER"
  log "Setup done."
else
  log "Environment already set up (use --force-setup to redo)."
fi

# ---------- 4. link weights into ComfyUI ----------
mkdir -p "$COMFY/models/diffusion_models" "$COMFY/models/text_encoders" "$COMFY/models/vae"
ln -sfn "$WEIGHTS_DIR/diffusion_models/Wan2.2-TI2V-5B-Q4_K_M.gguf" "$COMFY/models/diffusion_models/"
ln -sfn "$WEIGHTS_DIR/text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors" "$COMFY/models/text_encoders/"
ln -sfn "$WEIGHTS_DIR/vae/wan2.2_vae.safetensors" "$COMFY/models/vae/"

# --setup-only stops here: no server, no generation.
if [ "$SETUP_ONLY" = "1" ]; then
  log "Setup only: weights, venv, packages, ComfyUI, and weight links are ready."
  log "No server started and no generation run. Use --check to verify, or run without --setup-only to generate."
  exit 0
fi

# Copy the start image (TI2V) into ComfyUI/input so LoadImage can read it.
if [ -n "$IMAGE" ]; then
  mkdir -p "$COMFY/input"
  SRC_REAL="$(readlink -f "$IMAGE")"
  DST_REAL="$COMFY/input/$IMAGE_NAME"
  if [ ! -f "$DST_REAL" ] || [ "$SRC_REAL" != "$(readlink -f "$DST_REAL")" ] || [ "$(stat -c %s "$IMAGE")" != "$(stat -c %s "$DST_REAL")" ]; then
    cp -f "$IMAGE" "$DST_REAL"
  fi
  log "Image: $IMAGE -> $COMFY/input/$IMAGE_NAME"
fi

# ---------- 5. pick CPU or GPU ----------
if [ "$MODE" = "auto" ]; then
  if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi -L >/dev/null 2>&1 \
     && python -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)" >/dev/null 2>&1; then
    MODE="gpu"
  else
    MODE="cpu"
  fi
fi
if [ "$MODE" = "gpu" ]; then
  if ! python -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)"; then
    echo "GPU mode requested, but torch.cuda.is_available() is False." >&2
    echo "Install a CUDA build of torch, e.g.:" >&2
    echo "  pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128" >&2
    exit 1
  fi
fi
log "Mode: $MODE"
ram_warning

# ---------- 6. start ComfyUI ----------
SERVER_PID=""
SERVER_LOG="$SCRIPT_DIR/comfyui_server.log"
cleanup() {
  if [ -n "$SERVER_PID" ] && [ "$KEEP_SERVER" = "0" ]; then
    kill "$SERVER_PID" 2>/dev/null || true
    wait "$SERVER_PID" 2>/dev/null || true
  fi
}
trap cleanup EXIT

if curl -s -o /dev/null "http://127.0.0.1:$PORT/system_stats"; then
  log "ComfyUI already running on port $PORT; reusing it."
else
  log "Starting ComfyUI on port $PORT (log: $SERVER_LOG) ..."
  SERVER_ARGS=(--listen 127.0.0.1 --port "$PORT")
  if [ "$MODE" = "cpu" ]; then SERVER_ARGS+=(--cpu); fi
  ( cd "$COMFY" && exec python main.py "${SERVER_ARGS[@]}" ) > "$SERVER_LOG" 2>&1 &
  SERVER_PID=$!
  for _ in $(seq 1 90); do
    if curl -s -o /dev/null "http://127.0.0.1:$PORT/system_stats"; then break; fi
    if ! kill -0 "$SERVER_PID" 2>/dev/null; then
      echo "ComfyUI exited during startup. Last log lines:" >&2
      tail -n 20 "$SERVER_LOG" >&2
      exit 1
    fi
    sleep 2
  done
  curl -s -o /dev/null "http://127.0.0.1:$PORT/system_stats" || { echo "ComfyUI did not start in time." >&2; tail -n 20 "$SERVER_LOG" >&2; exit 1; }
fi

# Mark the current job (JOB_NUM) as failed: update the manifest, add a "(failed)" row to
# the batch summary, print the error and job log tail, then continue with the next job
# (--continue-on-error) or print the partial table and exit 1.
# Uses these run_one locals: t_start, prefix, job_log.
# Arg 1: frames found on disk. Arg 2: output check reason (empty for a submit error).
finish_failed_job() {
  local frames_found="$1" reason="${2:-}" elapsed
  elapsed=$(( $(date +%s) - t_start ))
  python3 "$MANIFEST_HELPER" update "$MANIFEST_PATH" "$JOB_NUM" failed "$frames_found" "" "$elapsed" "$job_log" 2>/dev/null || true
  if [ -n "$reason" ]; then
    echo "Output check failed: $reason" >&2
  fi
  echo "Job failed: $prefix" >&2
  if [ -s "$job_log" ]; then
    echo "Server log for this job: $job_log" >&2
    tail -n 20 "$job_log" >&2
  fi
  SUM_PROMPT+=("$PROMPT")
  SUM_SEED+=("$SEED")
  SUM_FRAMES+=("$frames_found")
  SUM_MP4+=("none")
  SUM_TIME+=("${elapsed}s (failed)")
  if [ "$CONTINUE_ON_ERROR" = "1" ]; then
    log "Job $JOB_NUM failed; continuing with the remaining jobs (--continue-on-error)."
    return 1
  fi
  log "Job $JOB_NUM of $TOTAL_RUNS failed. Use --continue-on-error to run the remaining jobs."
  print_summary final
  exit 1
}

# ---------- 7. submit workflow and wait ----------
# Run one job: emit the workflow for PREFIX (which carries PROMPT and SEED), wait, and
# write the frames and the MP4. The job is marked finished only after the output
# check passes (expected frame count, non-empty frames, and an MP4 that decodes).
run_one() {
  local prefix="$1"
  local run_base out_dir mp4 workflow_json frames ffmpeg mp4_disp elapsed
  local t_start t_end
  t_start="$(date +%s)"
  run_base="$(basename "$prefix")"
  out_dir="$COMFY/output/$(dirname "$prefix")"
  mp4="$SCRIPT_DIR/wan2.2_ti2v_5b_${run_base}.mp4"
  local job_log="$SCRIPT_DIR/run_attempt_artifacts/run_logs/${run_base}.log"
  python3 "$MANIFEST_HELPER" update "$MANIFEST_PATH" "$JOB_NUM" running "" "" "" "$job_log" 2>/dev/null \
    || log "Warning: could not update the manifest for job $JOB_NUM"
  local log_offset=0
  if [ -f "$SERVER_LOG" ]; then log_offset=$(stat -c %s "$SERVER_LOG" 2>/dev/null || echo 0); fi
  log "Submitting: ${WIDTH}x${HEIGHT}, ${LENGTH} frames, ${STEPS} steps, cfg ${CFG}, shift ${SHIFT}, seed ${SEED}"
  if [ -n "$IMAGE" ]; then log "Start image: $IMAGE_NAME (TI2V)"; fi
  if [ -n "$NEGATIVE" ]; then log "Negative prompt: $NEGATIVE"; fi

  workflow_json="$(emit_workflow "$prefix")"
  # Submit the job and wait for it. Exit 0 = job ran, 1 = job error, 3 = network or
  # poll failure. On exit 3 the job is retried up to RETRIES extra times; frames and
  # an MP4 from the failed attempt are removed first so retries cannot mix.
  local attempt=1 max_attempts=$((RETRIES + 1)) poll_rc=0
  while :; do
    poll_rc=0
    # Save only the part of the server log written during this job.
    if WAN_SERVER="http://127.0.0.1:$PORT" WAN_WORKFLOW="$workflow_json" \
       WAN_POLL_INTERVAL="$POLL_INTERVAL" WAN_POLL_TIMEOUT="$POLL_TIMEOUT" \
       WAN_SERVER_LOG="$SERVER_LOG" WAN_LOG_OFFSET="$log_offset" WAN_STEPS="$STEPS" python - <<'PYEOF'
import json, os, re, sys, time, urllib.error, urllib.request, uuid

e = os.environ
prompt = json.loads(e["WAN_WORKFLOW"])
server = e["WAN_SERVER"]
interval = max(0.2, float(e.get("WAN_POLL_INTERVAL", "10")))
poll_timeout = float(e.get("WAN_POLL_TIMEOUT", "120"))
server_log = e.get("WAN_SERVER_LOG", "")
log_offset = int(e.get("WAN_LOG_OFFSET", "0") or 0)
steps_total = int(e.get("WAN_STEPS", "0") or 0)
PROGRESS_RE = re.compile(r"(\d+)/(\d+)\s*\[([0-9:]+)<([0-9:?]+),\s*([^\]]+)\]")

def parse_clock(s):
    if not s or s == "?":
        return None
    seconds = 0
    for part in s.split(":"):
        seconds = seconds * 60 + int(part)
    return seconds

def fmt_clock(seconds):
    seconds = int(seconds)
    if seconds >= 3600:
        return f"{seconds // 3600}:{seconds % 3600 // 60:02d}:{seconds % 60:02d}"
    return f"{seconds // 60}:{seconds % 60:02d}"

def read_progress():
    """Return (done, total, percent, left_seconds, rate) from the newest ComfyUI
    sampler progress bar in the part of the server log written for this job."""
    if not server_log:
        return None
    try:
        with open(server_log, "rb") as f:
            f.seek(log_offset)
            text = f.read().decode("utf-8", "ignore")
    except OSError:
        return None
    best = None
    for m in PROGRESS_RE.finditer(text):
        done, total = int(m.group(1)), int(m.group(2))
        if total <= 0 or done > total:
            continue
        if steps_total and total != steps_total:
            continue
        best = m
    if best is None:
        return None
    done, total = int(best.group(1)), int(best.group(2))
    elapsed = parse_clock(best.group(3))
    left = parse_clock(best.group(4))
    if left is None and elapsed is not None and done > 0:
        left = int(elapsed * (total - done) / done)
    return done, total, int(round(done * 100 / total)), left, best.group(5).strip()

body = json.dumps({"prompt": prompt, "client_id": str(uuid.uuid4())}).encode()
req = urllib.request.Request(f"{server}/prompt", data=body, headers={"Content-Type": "application/json"})
try:
    out = json.loads(urllib.request.urlopen(req, timeout=30).read())
except urllib.error.HTTPError as err:
    print("SUBMIT REJECTED:", err.code, err.read().decode()[:2000], flush=True)
    sys.exit(1)
except Exception as err:
    print(f"SUBMIT ERROR: {type(err).__name__}: {err}", flush=True)
    sys.exit(3)
print("SUBMITTED:", out.get("prompt_id"), flush=True)
pid = out["prompt_id"]
t0 = time.time()
last_ok = t0
while time.time() - t0 < 6 * 3600:
    prog = read_progress()
    if prog is not None:
        done, total, pct, left, rate = prog
        left_text = f"left about {fmt_clock(left)}" if left is not None else "time left unknown"
        print(f"progress: step {done}/{total} ({pct}%), {left_text}, {rate}, job elapsed {fmt_clock(time.time() - t0)}", flush=True)
    else:
        print(f"progress: waiting {int(time.time() - t0)}s, no sampler step yet ...", flush=True)
    time.sleep(interval)
    try:
        h = json.loads(urllib.request.urlopen(f"{server}/history/{pid}", timeout=15).read())
    except Exception as err:
        waited = int(time.time() - last_ok)
        print(f"poll error ({waited}s without an answer): {type(err).__name__}: {err}", flush=True)
        if time.time() - last_ok >= poll_timeout:
            print(f"POLL FAILED: server gave no answer for {waited}s (limit {poll_timeout:.0f}s); giving up on {pid}", flush=True)
            sys.exit(3)
        continue
    last_ok = time.time()
    if pid in h:
        rec = h[pid]
        status = rec.get("status", {})
        print("STATUS:", status.get("status_str"), flush=True)
        failed = False
        for m in status.get("messages", []):
            if m[0] in ("execution_error", "execution_interrupted"):
                print("ERROR EVENT:", m[0], json.dumps(m[1])[:2500], flush=True)
                failed = True
        files = [i["filename"] for o in rec.get("outputs", {}).values() for i in o.get("images", [])]
        print(f"OUTPUTS: {len(files)} frames", flush=True)
        if failed or status.get("status_str") != "success":
            sys.exit(1)
        break
else:
    print("TIMEOUT waiting for prompt", flush=True)
    sys.exit(1)
PYEOF
    then
      break
    else
      poll_rc=$?
    fi
    if [ "$poll_rc" = "3" ] && [ "$attempt" -lt "$max_attempts" ]; then
      log "Network or poll failure for job $JOB_NUM (attempt $attempt of $max_attempts)."
      attempt=$((attempt + 1))
      log "Retrying job $JOB_NUM (attempt $attempt of $max_attempts) ..."
      rm -f "$out_dir/${run_base}_"*.png "$mp4" 2>/dev/null || true
      sleep "$((attempt * 2))"
      continue
    fi
    break
  done
  if [ "$poll_rc" != "0" ]; then
    mkdir -p "$(dirname "$job_log")"
    if [ -f "$SERVER_LOG" ]; then tail -c +$((log_offset + 1)) "$SERVER_LOG" > "$job_log" 2>/dev/null || true; fi
    finish_failed_job 0 ""
    return 1
  fi
  mkdir -p "$(dirname "$job_log")"
  if [ -f "$SERVER_LOG" ]; then tail -c +$((log_offset + 1)) "$SERVER_LOG" > "$job_log" 2>/dev/null || true; fi
  log "Job log: $job_log"

  frames=$(find "$out_dir" -maxdepth 1 -name "${run_base}_*.png" 2>/dev/null | wc -l | tr -d ' ')
  log "Done. $frames frames in $out_dir (files ${run_base}_*.png)"

  # ---------- 8. optional MP4 ----------
  # Use ffmpeg on PATH, or the binary bundled with imageio-ffmpeg in the active venv.
  ffmpeg="$(command -v ffmpeg || true)"
  if [ -z "$ffmpeg" ]; then
    ffmpeg="$(python -c "import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())" 2>/dev/null || true)"
  fi
  if [ "$frames" -gt 1 ] && [ -x "$ffmpeg" ]; then
    if "$ffmpeg" -y -loglevel error -framerate 24 -pattern_type glob -i "$out_dir/${run_base}_*.png" \
        -c:v libx264 -pix_fmt yuv420p -crf 18 "$mp4"; then
      log "Video: $mp4"
    else
      log "MP4 conversion failed. Frames are in $out_dir (files ${run_base}_*.png)"
    fi
  else
    log "No ffmpeg (PATH or imageio-ffmpeg) or single frame. Frames are in $out_dir (files ${run_base}_*.png)"
  fi

  # ---------- 8b. verify the output before marking the job finished ----------
  # Pass only when the expected number of PNG frames exists, no frame is empty,
  # no frame is flat (blank or gray), the frames are not all identical (frozen),
  # and the MP4 exists and decodes with ffmpeg.
  local empty_frames verify_err=""
  empty_frames=$(find "$out_dir" -maxdepth 1 -name "${run_base}_*.png" -size 0 2>/dev/null | wc -l | tr -d ' ')
  if [ "$frames" -ne "$LENGTH" ]; then
    verify_err="expected $LENGTH PNG frame(s), found $frames"
  elif [ "$empty_frames" -ne 0 ]; then
    verify_err="$empty_frames PNG frame file(s) are empty"
  fi
  # Blank (flat) and frozen (all frames identical) frame check. Needs Pillow, which
  # the ComfyUI venv has; if Pillow is missing the check is skipped with a warning.
  if [ -z "$verify_err" ]; then
    local frame_err
    if ! frame_err="$(WAN_FRAMES_DIR="$out_dir" WAN_FRAME_PREFIX="${run_base}_" python - <<'PYEOF'
import glob, hashlib, os, sys
try:
    from PIL import Image
except Exception as exc:
    print(f"warning: Pillow not available ({exc}); blank/frozen frame check skipped", file=sys.stderr)
    sys.exit(0)
paths = sorted(glob.glob(os.path.join(os.environ["WAN_FRAMES_DIR"], os.environ["WAN_FRAME_PREFIX"] + "*.png")))
BLANK_RANGE = 8  # RGB pixel range (0-255) under this = flat, blank, or gray frame
sigs = []
for path in paths:
    try:
        with Image.open(path) as im:
            rgb = im.convert("RGB")
            ext = rgb.getextrema()
            lo = min(c[0] for c in ext)
            hi = max(c[1] for c in ext)
            sig = hashlib.sha256(rgb.tobytes()).hexdigest()
    except Exception as exc:
        print(f"frame {os.path.basename(path)} cannot be read: {type(exc).__name__}: {exc}")
        sys.exit(0)
    if hi - lo < BLANK_RANGE:
        print(f"frame {os.path.basename(path)} is blank or flat gray (pixel range {hi - lo})")
        sys.exit(0)
    sigs.append(sig)
if len(sigs) > 1 and all(s == sigs[0] for s in sigs[1:]):
    print(f"all {len(sigs)} frames are identical (frozen video: no frame differs from frame 1)")
PYEOF
)"; then
      frame_err="frame content check could not run"
    fi
    if [ -n "$frame_err" ]; then verify_err="$frame_err"; fi
  fi
  if [ -z "$verify_err" ]; then
    if [ ! -s "$mp4" ]; then
      verify_err="MP4 file is missing or empty: $mp4"
    elif [ -z "$ffmpeg" ] || [ ! -x "$ffmpeg" ]; then
      verify_err="cannot decode the MP4: ffmpeg not found"
    elif ! "$ffmpeg" -v error -xerror -i "$mp4" -f null - >/dev/null 2>&1; then
      verify_err="MP4 does not decode with ffmpeg: $mp4"
    fi
  fi
  if [ -n "$verify_err" ]; then
    finish_failed_job "$frames" "$verify_err"
    return 1
  fi
  log "Output check OK: $frames frames, all non-empty, none blank or frozen, MP4 decodes."

  # Record this job in the manifest and in the summary table printed after the run.
  t_end="$(date +%s)"
  elapsed=$((t_end - t_start))
  if [ -f "$mp4" ]; then mp4_disp="$mp4"; else mp4_disp=""; fi
  python3 "$MANIFEST_HELPER" update "$MANIFEST_PATH" "$JOB_NUM" finished "$frames" "$mp4_disp" "$elapsed" "$job_log" 2>/dev/null \
    || log "Warning: could not update the manifest for job $JOB_NUM"
  cleanup_old_outputs delete "$RUN_TS"
  if [ -n "$mp4_disp" ]; then mp4_disp="$mp4"; else mp4_disp="none"; fi
  SUM_PROMPT+=("$PROMPT")
  SUM_SEED+=("$SEED")
  SUM_FRAMES+=("$frames")
  SUM_MP4+=("$mp4_disp")
  SUM_TIME+=("${elapsed}s")
}

RUN_TS="$(date +%Y%m%d_%H%M%S)"
TOTAL_RUNS=$(( ${#PROMPT_LIST[@]} * ${#SEED_LIST[@]} ))
if [ "$TOTAL_RUNS" -eq 1 ]; then
  # One prompt and one seed: keep the plain run prefix used before.
  PROMPT="${PROMPT_LIST[0]}"
  SEED="${SEED_LIST[0]}"
  JOB_NUM=1
  if job_finished 1 "$PROMPT" "$SEED"; then
    log "Skip job 1 of 1: already finished in the manifest ($JF_MP4, ${JF_SECONDS}s)"
    record_skipped_row 1 "$PROMPT" "$SEED"
  else
    if ! run_one "wan_run/run_${RUN_TS}"; then BATCH_FAILED=$((BATCH_FAILED + 1)); fi
  fi
else
  log "Batch: ${#PROMPT_LIST[@]} prompt(s) x ${#SEED_LIST[@]} seed(s) = $TOTAL_RUNS run(s)"
  RUN_NUM=0
  for pi in "${!PROMPT_LIST[@]}"; do
    for si in "${!SEED_LIST[@]}"; do
      RUN_NUM=$((RUN_NUM + 1))
      PROMPT="${PROMPT_LIST[$pi]}"
      SEED="${SEED_LIST[$si]}"
      JOB_NUM=$RUN_NUM
      if job_finished "$RUN_NUM" "$PROMPT" "$SEED"; then
        log "Skip job $RUN_NUM of $TOTAL_RUNS: already finished in the manifest ($JF_MP4, ${JF_SECONDS}s)"
        record_skipped_row "$RUN_NUM" "$PROMPT" "$SEED"
        continue
      fi
      log "Run $RUN_NUM of $TOTAL_RUNS: prompt $((pi + 1)) of ${#PROMPT_LIST[@]}, seed $SEED"
      log "Prompt: $PROMPT"
      if ! run_one "wan_run/run_${RUN_TS}_p$((pi + 1))_n$((si + 1))_seed${SEED}"; then
        BATCH_FAILED=$((BATCH_FAILED + 1))
      fi
    done
  done
fi
print_summary final
if [ "$BATCH_FAILED" -gt 0 ]; then
  log "Batch finished with $BATCH_FAILED failed job(s). See the manifest or the job logs for details."
  exit 1
fi
