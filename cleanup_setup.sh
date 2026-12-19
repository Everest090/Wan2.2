#!/usr/bin/env bash
# Remove the ComfyUI setup made by run_gguf_comfyui.sh and restore the cleaned venv.
# Keeps the weights, the venv, and generated MP4 files.
# Usage: bash cleanup_setup.sh [--dry-run] [--yes]
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"   # .../Wan2.2
WORKSPACE="$(dirname "$SCRIPT_DIR")"
COMFY="$WORKSPACE/ComfyUI"
VENV="$SCRIPT_DIR/.venv"
MARKER="$VENV/.wan_comfyui_ready"
BASELINE="$SCRIPT_DIR/run_attempt_artifacts/venv_freeze_current.txt"
OPENCV="opencv-python==4.11.0.86"
PORT=8188

usage() {
  cat <<'EOF'
Usage: cleanup_setup.sh [options]
  --dry-run   Show what would be removed, then exit (changes nothing)
  --port N    ComfyUI port to check for a running server (default 8188)
  --yes, -y   Do not ask for confirmation
  -h, --help  Show this help

Removes the ComfyUI folder at the workspace root, the setup marker, and the
server log. Uninstalls the packages that setup added to Wan2.2/.venv, and
reinstalls opencv-python==4.11.0.86. Then checks the venv against the saved
baseline list (run_attempt_artifacts/venv_freeze_current.txt) and runs pip check.
EOF
}

DRY_RUN=0
YES=0
while [ $# -gt 0 ]; do
  case "$1" in
    --dry-run) DRY_RUN=1 ;;
    --port) PORT="$2"; shift ;;
    --yes|-y) YES=1 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown option: $1" >&2; usage; exit 2 ;;
  esac
  shift
done

if [ ! -x "$VENV/bin/python" ]; then
  echo "Venv not found at $VENV" >&2
  exit 1
fi
if [ ! -f "$BASELINE" ]; then
  echo "Baseline package list not found: $BASELINE" >&2
  exit 1
fi

# Packages now installed that are not in the saved cleaned baseline.
# Packaging tools (pip, setuptools, wheel) are never removed.
mapfile -t EXTRAS < <("$VENV/bin/python" - "$BASELINE" <<'PYEOF'
import importlib.metadata, re, sys
norm = lambda n: re.sub(r"[-_.]+", "-", n).lower()
keep = {"pip", "setuptools", "wheel"}
base = set()
for line in open(sys.argv[1]):
    line = line.strip()
    if line and "==" in line:
        base.add(norm(line.split("==", 1)[0]))
cur = {}
for d in importlib.metadata.distributions():
    name = d.metadata["Name"]
    if name and norm(name) not in keep:
        cur[norm(name)] = name
print("\n".join(sorted(cur[k] for k in set(cur) - base)))
PYEOF
)

if curl -s -m 2 -o /dev/null "http://127.0.0.1:$PORT/system_stats" 2>/dev/null; then
  echo "ComfyUI answers on port $PORT. Stop the server first." >&2
  exit 1
fi

echo "[cleanup] ComfyUI folder: $COMFY ($( [ -d "$COMFY" ] && echo present || echo absent ))"
echo "[cleanup] setup marker: $MARKER ($( [ -f "$MARKER" ] && echo present || echo absent ))"
echo "[cleanup] packages to uninstall: ${#EXTRAS[@]}"
for p in "${EXTRAS[@]}"; do echo "[cleanup]   $p"; done
echo "[cleanup] package to reinstall: $OPENCV"

if [ "$DRY_RUN" = "1" ]; then
  echo "[cleanup] Dry run: nothing changed."
  exit 0
fi

if [ "$YES" != "1" ]; then
  read -r -p "Type yes to remove ComfyUI and the setup packages: " answer
  if [ "$answer" != "yes" ]; then
    echo "Aborted. Nothing changed."
    exit 1
  fi
fi

if [ -d "$COMFY" ]; then
  if [ -d "$COMFY/.git" ] || [ -f "$COMFY/main.py" ]; then
    rm -rf -- "$COMFY"
    echo "[cleanup] removed $COMFY"
  else
    echo "$COMFY does not look like the ComfyUI install; not removed." >&2
    exit 1
  fi
else
  echo "[cleanup] $COMFY not present"
fi
rm -f -- "$MARKER" "$SCRIPT_DIR/comfyui_server.log"
echo "[cleanup] removed setup marker and server log (if present)"

if [ "${#EXTRAS[@]}" -gt 0 ]; then
  "$VENV/bin/python" -m pip uninstall -y "${EXTRAS[@]}"
fi
"$VENV/bin/python" -m pip install -q "$OPENCV"
if [ -f "$SCRIPT_DIR/fix_decord_metadata.py" ]; then
  "$VENV/bin/python" "$SCRIPT_DIR/fix_decord_metadata.py" || true
fi

echo "[cleanup] pip check:"
"$VENV/bin/python" -m pip check
if ! "$VENV/bin/python" - "$BASELINE" <<'PYEOF'
import importlib.metadata, re, sys
norm = lambda n: re.sub(r"[-_.]+", "-", n).lower()
keep = {"pip", "setuptools", "wheel"}
base = {}
for line in open(sys.argv[1]):
    line = line.strip()
    if line and "==" in line:
        n, v = line.split("==", 1)
        if norm(n) not in keep:
            base[norm(n)] = (n, v)
cur = {}
for d in importlib.metadata.distributions():
    name = d.metadata["Name"]
    if name and norm(name) not in keep:
        cur[norm(name)] = (name, d.version)
extra = sorted(cur[k][1] for k in set(cur) - set(base))
missing = sorted(base[k][1] for k in set(base) - set(cur))
diff = sorted(f"{cur[k][0]} {cur[k][1]} (baseline {base[k][1]})"
              for k in set(cur) & set(base) if cur[k][1] != base[k][1])
if extra or missing or diff:
    if extra:
        print("extra packages: " + "; ".join(extra))
    if missing:
        print("missing packages: " + "; ".join(missing))
    if diff:
        print("version differs: " + "; ".join(diff))
    sys.exit(1)
print(f"OK   venv: {len(cur)} packages match the baseline {sys.argv[1]}")
PYEOF
then
  echo "[cleanup] FAILED: the venv does not match the baseline." >&2
  exit 1
fi
echo "[cleanup] DONE: ComfyUI and setup packages removed. Weights and venv are kept."
