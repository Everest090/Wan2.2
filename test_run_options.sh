#!/usr/bin/env bash
# End-to-end option check for run_gguf_comfyui.sh and cleanup_setup.sh.
# Runs: --check, --self-test, --emit-workflow (plain and with --image),
# --setup-only, and cleanup_setup.sh --dry-run.
# Starts no server and runs no generation. Writes only to a temp folder.
# Usage: bash test_run_options.sh   (from the repo root or from Wan2.2/)
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"   # .../Wan2.2
RUN="$SCRIPT_DIR/run_gguf_comfyui.sh"
CLEANUP="$SCRIPT_DIR/cleanup_setup.sh"
IMAGE="$SCRIPT_DIR/examples/i2v_input.JPG"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

PASS=0
FAIL=0
ok()  { echo "[test-all] OK   $*"; PASS=$((PASS + 1)); }
bad() { echo "[test-all] FAIL $*"; FAIL=$((FAIL + 1)); }

# run_step NAME EXPECTED_TEXT COMMAND...
# Runs COMMAND, expects exit 0 and EXPECTED_TEXT in the output.
run_step() {
  local name="$1" want="$2"; shift 2
  local out="$TMP/$name.txt" rc=0
  "$@" > "$out" 2>&1 || rc=$?
  if [ "$rc" -ne 0 ]; then
    bad "$name: exit $rc (expected 0)"
    sed 's/^/    /' "$out"
    return
  fi
  if ! grep -qF -- "$want" "$out"; then
    bad "$name: output does not contain: $want"
    sed 's/^/    /' "$out"
    return
  fi
  ok "$name (exit 0, output has: $want)"
}

# check_workflow LABEL FILE WANT_IMAGE_NAME
# Checks the emitted workflow JSON: 10 nodes plain, 11 nodes with --image.
check_workflow() {
  local label="$1" file="$2" want_image="${3:-}"
  python3 - "$file" "$want_image" "$label" <<'PYEOF'
import json, sys

path, want_image, label = sys.argv[1], sys.argv[2], sys.argv[3]
wf = json.load(open(path))
img = [(cid, n) for cid, n in wf.items() if n["class_type"] == "LoadImage"]
lat = [(cid, n) for cid, n in wf.items() if n["class_type"] == "Wan22ImageToVideoLatent"]
save = [n for n in wf.values() if n["class_type"] == "SaveImage"]
bad = 0

if len(save) != 1 or save[0]["inputs"].get("filename_prefix") != label:
    print("SaveImage filename_prefix is not " + label)
    bad += 1
if len(lat) != 1:
    print(f"expected one Wan22ImageToVideoLatent node, found {len(lat)}")
    bad += 1

if want_image:
    if len(wf) != 11:
        print(f"node count {len(wf)}, expected 11")
        bad += 1
    if len(img) != 1:
        print(f"expected one LoadImage node, found {len(img)}")
        bad += 1
    else:
        img_id, node = img[0]
        if node["inputs"].get("image") != want_image:
            print(f"LoadImage uses {node['inputs'].get('image')}, expected {want_image}")
            bad += 1
        if len(lat) == 1 and lat[0][1]["inputs"].get("start_image") != [img_id, 0]:
            print(f"node {lat[0][0]} start_image is not linked to LoadImage {img_id}")
            bad += 1
else:
    if len(wf) != 10:
        print(f"node count {len(wf)}, expected 10")
        bad += 1
    if img:
        print("LoadImage node present but no --image given")
        bad += 1
    if len(lat) == 1 and "start_image" in lat[0][1]["inputs"]:
        print("start_image present but no --image given")
        bad += 1

sys.exit(1 if bad else 0)
PYEOF
}

echo "[test-all] Wan 2.2 run option checks (no server, no generation)"

# Remember if a server already runs, so we can check that we did not start one.
SERVER_BEFORE=0
if curl -s -m 2 -o /dev/null "http://127.0.0.1:8188/system_stats" 2>/dev/null; then
  SERVER_BEFORE=1
  echo "[test-all] Note: a ComfyUI server already answers on port 8188; this script does not use it."
fi

# 1. --check
run_step "check" "CHECK PASSED" bash "$RUN" --check

# 2. --self-test
run_step "self-test" "CHECK PASSED" bash "$RUN" --self-test

# 3. --emit-workflow without --image
if bash "$RUN" --emit-workflow test_all_plain > "$TMP/wf_plain.json" 2> "$TMP/wf_plain.err"; then
  if OUT="$(check_workflow test_all_plain "$TMP/wf_plain.json" 2>&1)"; then
    ok "--emit-workflow plain (10 nodes, no LoadImage)"
  else
    bad "--emit-workflow plain: $OUT"
  fi
else
  bad "--emit-workflow plain: command failed"
  sed 's/^/    /' "$TMP/wf_plain.err"
fi

# 4. --emit-workflow with --image
if [ ! -f "$IMAGE" ]; then
  bad "--emit-workflow --image: example image missing: $IMAGE"
elif bash "$RUN" --emit-workflow test_all_image --image "$IMAGE" > "$TMP/wf_image.json" 2> "$TMP/wf_image.err"; then
  if OUT="$(check_workflow test_all_image "$TMP/wf_image.json" "$(basename "$IMAGE")" 2>&1)"; then
    ok "--emit-workflow --image (11 nodes, LoadImage -> start_image)"
  else
    bad "--emit-workflow --image: $OUT"
  fi
else
  bad "--emit-workflow --image: command failed"
  sed 's/^/    /' "$TMP/wf_image.err"
fi

# 5. --setup-only (no server, no generation)
run_step "setup-only" "Setup only:" bash "$RUN" --setup-only

# 6. cleanup_setup.sh --dry-run (changes nothing)
run_step "cleanup-dry-run" "Dry run: nothing changed." bash "$CLEANUP" --dry-run

# 7. The script must not leave a server running.
if [ "$SERVER_BEFORE" = "0" ] && curl -s -m 2 -o /dev/null "http://127.0.0.1:8188/system_stats" 2>/dev/null; then
  bad "server: a ComfyUI server answers on port 8188 after the checks"
else
  ok "server: no ComfyUI server is running after the checks"
fi

echo "[test-all] $PASS passed, $FAIL failed"
if [ "$FAIL" -ne 0 ]; then
  echo "[test-all] TEST FAILED"
  exit 1
fi
echo "[test-all] TEST PASSED"
