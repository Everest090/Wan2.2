#!/usr/bin/env bash
# Light CI check for this fork: shell syntax, Python helper compile, --dry-run,
# --emit-workflow, the manifest helper, and the cleanup helper. Needs no model
# weights, no ComfyUI, no venv, and no GPU; starts no server and runs no generation.
# Usage: bash ci_check.sh   (from the repo root or from Wan2.2/)
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RUN="$ROOT/run_gguf_comfyui.sh"
IMAGE="$ROOT/examples/i2v_input.JPG"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT
PASS=0
FAIL=0
ok()  { echo "[ci] OK   $*"; PASS=$((PASS + 1)); }
bad() { echo "[ci] FAIL $*"; FAIL=$((FAIL + 1)); }

# Run a command, expect exit 0 and WANT in the output (saved in $TMP/<name>.txt).
step() {
  local name="$1" want="$2"; shift 2
  local out="$TMP/$name.txt" rc=0
  "$@" > "$out" 2>&1 || rc=$?
  if [ "$rc" -ne 0 ]; then
    bad "$name: exit $rc (expected 0)"
    sed 's/^/    /' "$out"
  elif ! grep -qF -- "$want" "$out"; then
    bad "$name: output does not contain: $want"
    sed 's/^/    /' "$out"
  else
    ok "$name"
  fi
}

# 1. Shell syntax
for f in run_gguf_comfyui.sh cleanup_setup.sh test_run_options.sh ci_check.sh; do
  if bash -n "$ROOT/$f" 2> "$TMP/syntax.txt"; then
    ok "bash -n $f"
  else
    bad "bash -n $f"
    sed 's/^/    /' "$TMP/syntax.txt"
  fi
done

# 2. Python helpers compile (no imports run, no weights needed)
for f in batch_manifest.py cleanup_outputs.py download_ti2v5b_gguf.py fix_decord_metadata.py; do
  if python3 -m py_compile "$ROOT/$f" 2> "$TMP/pyc.txt"; then
    ok "py_compile $f"
  else
    bad "py_compile $f"
    sed 's/^/    /' "$TMP/pyc.txt"
  fi
done

# 3. --dry-run prints the plan and writes nothing
step dry-run "Dry run complete. Nothing was changed." bash "$RUN" --dry-run --cpu \
  --preset reel --prompt "A red ball bounces on a wooden table." --manifest "$TMP/dry.json"
for want in "Preset: reel (320x576, 9 frames, 8 step(s), cfg 5.0)" \
            "Settings: 320x576, 9 frames, 8 steps, cfg 5.0, shift 5.0" \
            "Poll: every 10s, give up after 120s with no answer, 1 retry attempt(s)" \
            "Batch summary (preview):"; do
  if grep -qF -- "$want" "$TMP/dry-run.txt"; then ok "dry-run output has: $want"; else bad "dry-run output lacks: $want"; sed 's/^/    /' "$TMP/dry-run.txt"; fi
done
if [ ! -e "$TMP/dry.json" ]; then ok "dry-run wrote no manifest"; else bad "dry-run wrote $TMP/dry.json"; fi

# 4. --dry-run with a prompt file and seeds, and a bad preset name
printf '# comment\nFirst CI prompt\nSecond CI prompt\n' > "$TMP/prompts.txt"
step dry-run-batch "Jobs: 2 prompt(s) x 2 seed(s) = 4 run(s)" bash "$RUN" --dry-run --cpu \
  --prompt-file "$TMP/prompts.txt" --seeds "42,7" --preset draft --manifest "$TMP/dry.json"
for want in "Job 4: prompt 2, seed 7 -> prefix wan_run/run_" "Negative prompt: <empty>"; do
  if grep -qF -- "$want" "$TMP/dry-run-batch.txt"; then ok "dry-run-batch output has: $want"; else bad "dry-run-batch output lacks: $want"; sed 's/^/    /' "$TMP/dry-run-batch.txt"; fi
done
rc=0
bash "$RUN" --dry-run --preset turbo > "$TMP/bad-preset.txt" 2>&1 || rc=$?
if [ "$rc" = "2" ] && grep -qF "Unknown --preset value" "$TMP/bad-preset.txt"; then
  ok "bad preset exits 2 with Unknown --preset value"
else
  bad "bad preset: exit $rc, output lacks Unknown --preset value"
  sed 's/^/    /' "$TMP/bad-preset.txt"
fi

# 5. --emit-workflow: plain, --preset reel, and --image (size from the image)
emit_check() {  # emit_check NAME WANT_PYTHON_CHECK
  local name="$1" check="$2"
  if bash "$RUN" --emit-workflow "$name" "${@:3}" > "$TMP/$name.json" 2> "$TMP/$name.err"; then
    if OUT="$(python3 - "$TMP/$name.json" "$name" "$(basename "$IMAGE")" <<'PYEOF' 2>&1
import json, sys
wf = json.load(open(sys.argv[1]))
mode, want_image = sys.argv[2], sys.argv[3]
lat = [n for n in wf.values() if n["class_type"] == "Wan22ImageToVideoLatent"]
ks = [n for n in wf.values() if n["class_type"] == "KSampler"]
img = [n for n in wf.values() if n["class_type"] == "LoadImage"]
save = [n for n in wf.values() if n["class_type"] == "SaveImage"]
bad = 0
if len(lat) != 1 or len(ks) != 1 or len(save) != 1:
    print("expected one latent, KSampler, and SaveImage node"); bad += 1
if not save[0]["inputs"].get("filename_prefix"):
    print("SaveImage has no filename_prefix"); bad += 1
if mode == "image":
    if len(img) != 1:
        print("expected one LoadImage node"); bad += 1
elif img:
    print("LoadImage node present but --image was not given"); bad += 1
for cid, node in wf.items():
    for key, val in node["inputs"].items():
        if isinstance(val, list) and len(val) == 2 and isinstance(val[0], str) and val[0] not in wf:
            print(f"node {cid}.{key} points to missing node {val[0]}"); bad += 1
if len(lat) == 1:
    i = lat[0]["inputs"]
    w, h, n = i["width"], i["height"], i["length"]
    if w % 32 or h % 32:
        print(f"size {w}x{h} is not a multiple of 32"); bad += 1
    if (n - 1) % 4:
        print(f"length {n} is not 4n+1"); bad += 1
    if mode == "plain":
        if len(wf) != 10 or len(img) != 0 or "start_image" in i:
            print("plain workflow must have 10 nodes and no start_image"); bad += 1
    elif mode == "reel":
        if (w, h, n) != (320, 576, 9):
            print(f"reel latent is {w}x{h}, {n} frames; expected 320x576, 9"); bad += 1
        if ks[0]["inputs"]["steps"] != 8 or abs(float(ks[0]["inputs"]["cfg"]) - 5.0) > 1e-9:
            print("reel KSampler is not 8 steps, cfg 5.0"); bad += 1
    elif mode == "image":
        if len(wf) != 11 or len(img) != 1:
            print("image workflow must have 11 nodes and one LoadImage"); bad += 1
        else:
            if img[0]["inputs"].get("image") != want_image:
                print(f"LoadImage uses {img[0]['inputs'].get('image')}, expected {want_image}"); bad += 1
            if i.get("start_image") is None:
                print("latent node has no start_image"); bad += 1
        if (w, h) == (1280, 704):
            print("size is still the 1280x704 default"); bad += 1
sys.exit(1 if bad else 0)
PYEOF
)"; then
      ok "--emit-workflow $name (valid JSON, $check)"
    else
      bad "--emit-workflow $name: $OUT"
    fi
  else
    bad "--emit-workflow $name: command failed"
    sed 's/^/    /' "$TMP/$name.err"
  fi
}
emit_check plain "10 nodes, no LoadImage" --prompt "CI prompt"
emit_check reel "320x576, 9 frames, 8 steps, cfg 5.0" --preset reel --prompt "CI prompt"
emit_check image "11 nodes, LoadImage -> start_image, size from image" --image "$IMAGE" --prompt "CI prompt"

# 6. Manifest helper: key, init, status, update (temp folder only)
if python3 "$ROOT/batch_manifest.py" init "$TMP/m.json" 256 160 5 1 1.0 5.0 "" "" 1 "CI prompt" 1 42 > "$TMP/m.txt" 2>&1 \
   && [ "$(python3 "$ROOT/batch_manifest.py" status "$TMP/m.json" 1 | head -n 1)" = "pending" ] \
   && python3 "$ROOT/batch_manifest.py" update "$TMP/m.json" 1 finished 5 "$TMP/m.mp4" 12 "$TMP/m.log" \
   && [ "$(python3 "$ROOT/batch_manifest.py" status "$TMP/m.json" 1 | head -n 1)" = "finished" ] \
   && [ -n "$(python3 "$ROOT/batch_manifest.py" key 256 160 5 1 1.0 5.0 "" "" 1 "CI prompt" 1 42)" ]; then
  ok "batch_manifest.py key, init, status, update"
else
  bad "batch_manifest.py helper check failed"
  sed 's/^/    /' "$TMP/m.txt"
fi

# 7. Cleanup helper: keeps the newest N runs (temp folder only)
mkdir -p "$TMP/cm" "$TMP/cf"
for i in 1 2 3; do
  : > "$TMP/cm/wan2.2_ti2v_5b_run_2020010${i}_000000.mp4"
  touch -d "2020-01-0$i 00:00:00" "$TMP/cm/wan2.2_ti2v_5b_run_2020010${i}_000000.mp4"
  : > "$TMP/cf/run_2020010${i}_000000_00001_.png"
  touch -d "2020-01-0$i 00:00:00" "$TMP/cf/run_2020010${i}_000000_00001_.png"
done
if OUT="$(python3 "$ROOT/cleanup_outputs.py" --keep 2 --mp4-dir "$TMP/cm" --frames-dir "$TMP/cf" 2>&1)" \
   && [ "$OUT" = "Cleanup (keep last 2): removed 1 old MP4(s) and 1 old frame set(s); kept 2 MP4(s) and 2 frame set(s)." ] \
   && [ -f "$TMP/cm/wan2.2_ti2v_5b_run_20200103_000000.mp4" ] \
   && [ ! -f "$TMP/cm/wan2.2_ti2v_5b_run_20200101_000000.mp4" ]; then
  ok "cleanup_outputs.py keeps the newest 2 runs"
else
  bad "cleanup_outputs.py check failed: ${OUT:-no output}"
fi

echo "[ci] $PASS passed, $FAIL failed"
if [ "$FAIL" -ne 0 ]; then
  echo "[ci] CI CHECK FAILED"
  exit 1
fi
echo "[ci] CI CHECK PASSED"
