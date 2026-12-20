#!/usr/bin/env bash
# End-to-end option check for run_gguf_comfyui.sh and cleanup_setup.sh.
# Runs: --check, --self-test, --emit-workflow (plain, with --image, with a prompt file,
# seeds, and negative prompt), --self-test with a prompt file/seeds/negative,
# --dry-run (with the batch summary table preview and manifest resume preview),
# the batch manifest helper (init/status/update/resume), --setup-only,
# cleanup_setup.sh --dry-run, and bad-input failures.
# Also checks failed jobs and --continue-on-error, and output verification
# (good output, 0 frames, broken MP4) against a mock ComfyUI stub that writes
# test frames into ComfyUI/output/. It starts no ComfyUI server and runs no
# model generation. It writes only to a temp folder, plus test frames/MP4s/logs
# that it removes again before it ends.
# Usage: bash test_run_options.sh   (from the repo root or from Wan2.2/)
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"   # .../Wan2.2
RUN="$SCRIPT_DIR/run_gguf_comfyui.sh"
CLEANUP="$SCRIPT_DIR/cleanup_setup.sh"
IMAGE="$SCRIPT_DIR/examples/i2v_input.JPG"
TMP="$(mktemp -d)"
STUB_PID=""
trap 'if [ -n "$STUB_PID" ]; then kill "$STUB_PID" 2>/dev/null || true; fi; rm -rf "$TMP"' EXIT
printf '# comment line\n\nFirst test prompt\nSecond test prompt\n' > "$TMP/prompts.txt"

PASS=0
FAIL=0
ok()  { echo "[test-all] OK   $*"; PASS=$((PASS + 1)); }
bad() { echo "[test-all] FAIL $*"; FAIL=$((FAIL + 1)); }

# run_step NAME EXPECTED_TEXT COMMAND...
# Runs COMMAND, expects exit 0 and EXPECTED_TEXT in the output.
# The full output is kept in $TMP/NAME.txt for extra greps.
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

# output_has NAME TEXT
# Checks that the saved output of run_step NAME contains TEXT.
output_has() {
  local name="$1" want="$2"
  if grep -qF -- "$want" "$TMP/$name.txt" 2>/dev/null; then
    ok "$name output has: $want"
  else
    bad "$name output does not contain: $want"
    sed 's/^/    /' "$TMP/$name.txt"
  fi
}

# run_fail NAME EXPECTED_TEXT COMMAND...
# Runs COMMAND, expects a nonzero exit and EXPECTED_TEXT in the output.
run_fail() {
  local name="$1" want="$2"; shift 2
  local out="$TMP/$name.txt" rc=0
  "$@" > "$out" 2>&1 || rc=$?
  if [ "$rc" -eq 0 ]; then
    bad "$name: exit 0 (expected failure)"
    sed 's/^/    /' "$out"
    return
  fi
  if ! grep -qF -- "$want" "$out"; then
    bad "$name: output does not contain: $want"
    sed 's/^/    /' "$out"
    return
  fi
  ok "$name (exit $rc, output has: $want)"
}

# check_workflow LABEL FILE WANT_IMAGE_NAME
# Checks the emitted workflow JSON: 10 nodes plain, 11 nodes with --image.
# With --image, the size must be a multiple of 32 and not the 1280x704 default.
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
    if len(lat) == 1:
        w, h = lat[0][1]["inputs"]["width"], lat[0][1]["inputs"]["height"]
        if w % 32 or h % 32:
            print(f"size {w}x{h} is not a multiple of 32")
            bad += 1
        if (w, h) == (1280, 704):
            print("size is still the 1280x704 default; expected it from the image")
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
output_has "self-test" "OK   workflow: prompt, negative prompt, and seed match the selected values (seed 42)"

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

# 4. --emit-workflow with --image (size taken from the image, rounded to 32)
if [ ! -f "$IMAGE" ]; then
  bad "--emit-workflow --image: example image missing: $IMAGE"
elif bash "$RUN" --emit-workflow test_all_image --image "$IMAGE" > "$TMP/wf_image.json" 2> "$TMP/wf_image.err"; then
  if OUT="$(check_workflow test_all_image "$TMP/wf_image.json" "$(basename "$IMAGE")" 2>&1)"; then
    ok "--emit-workflow --image (11 nodes, LoadImage -> start_image, size from image)"
  else
    bad "--emit-workflow --image: $OUT"
  fi
else
  bad "--emit-workflow --image: command failed"
  sed 's/^/    /' "$TMP/wf_image.err"
fi

# 5. --emit-workflow with --prompt-file, --seeds, and --negative (first prompt and seed)
if bash "$RUN" --emit-workflow test_all_batch --prompt-file "$TMP/prompts.txt" \
     --seeds "7, 9" --negative "blurry" > "$TMP/wf_batch.json" 2> "$TMP/wf_batch.err"; then
  if OUT="$(python3 - "$TMP/wf_batch.json" <<'PYEOF' 2>&1
import json, sys
wf = json.load(open(sys.argv[1]))
bad = 0
if len(wf) != 10:
    print(f"node count {len(wf)}, expected 10"); bad += 1
for n in wf.values():
    if n["class_type"] == "KSampler":
        if n["inputs"].get("seed") != 7:
            print(f"seed {n['inputs'].get('seed')}, expected 7"); bad += 1
        pos = wf[n["inputs"]["positive"][0]]["inputs"].get("text")
        neg = wf[n["inputs"]["negative"][0]]["inputs"].get("text")
        if pos != "First test prompt":
            print(f"positive prompt {pos!r}, expected 'First test prompt'"); bad += 1
        if neg != "blurry":
            print(f"negative prompt {neg!r}, expected 'blurry'"); bad += 1
sys.exit(1 if bad else 0)
PYEOF
)"; then
    ok "--emit-workflow --prompt-file/--seeds/--negative (first prompt, first seed, negative)"
  else
    bad "--emit-workflow --prompt-file/--seeds/--negative: $OUT"
  fi
else
  bad "--emit-workflow --prompt-file/--seeds/--negative: command failed"
  sed 's/^/    /' "$TMP/wf_batch.err"
fi

# 6. --self-test with a prompt file, seeds, and a negative prompt
run_step "self-test-batch" "CHECK PASSED" bash "$RUN" --self-test \
  --prompt-file "$TMP/prompts.txt" --seeds "42, 7" --negative "blurry"
output_has "self-test-batch" "OK   prompt-file:"
output_has "self-test-batch" "2 prompt(s)"
output_has "self-test-batch" "OK   seeds: 2 seed(s): 42 7"
output_has "self-test-batch" "seed 42"

# 7. --dry-run prints the batch plan and runs nothing
run_step "dry-run" "Dry run complete. Nothing was changed." bash "$RUN" --dry-run \
  --prompt-file "$TMP/prompts.txt" --seeds "42, 7" --negative "blurry" \
  --width 256 --height 160 --length 5 --steps 1
output_has "dry-run" "Jobs: 2 prompt(s) x 2 seed(s) = 4 run(s)"
output_has "dry-run" "Job 4: prompt 2, seed 7 -> prefix wan_run/run_"
output_has "dry-run" "MP4 wan2.2_ti2v_5b_run_"
output_has "dry-run" "Negative prompt: blurry"
output_has "dry-run" "Batch summary (preview):"
if grep -qE '^  4 +Second test prompt +7 +5 +[^ ]*wan2\.2_ti2v_5b_run_[0-9_]+_p2_n2_seed7\.mp4 +\(planned\)$' "$TMP/dry-run.txt"; then
  ok "dry-run summary preview row 4 (prompt, seed, frames, MP4 path, planned time)"
else
  bad "dry-run summary preview row 4 is missing or wrong"
  sed 's/^/    /' "$TMP/dry-run.txt"
fi

# 7b. --dry-run reports the manifest path and writes no manifest file
MANIFEST_PY="$SCRIPT_DIR/batch_manifest.py"
run_step "dry-run-manifest" "Manifest: $TMP/dry_manifest.json" bash "$RUN" --dry-run \
  --manifest "$TMP/dry_manifest.json" --width 256 --height 160 --length 5 --steps 1
if [ ! -e "$TMP/dry_manifest.json" ]; then
  ok "dry-run-manifest: no manifest file was written"
else
  bad "dry-run-manifest: wrote $TMP/dry_manifest.json during a dry run"
fi

# 7c. batch manifest helper and resume preview in --dry-run
if python3 "$MANIFEST_PY" init "$TMP/resume_manifest.json" 256 160 5 1 1.0 5.0 "blurry" "" \
     1 "First test prompt" 2 42 7 > "$TMP/manifest_init.txt" 2>&1; then
  ok "manifest init (1 prompt x 2 seeds, 2 jobs pending)"
else
  bad "manifest init failed"
  sed 's/^/    /' "$TMP/manifest_init.txt"
fi
if [ "$(python3 "$MANIFEST_PY" status "$TMP/resume_manifest.json" 1 2>/dev/null | head -n 1)" = "pending" ]; then
  ok "manifest status: job 1 starts as pending"
else
  bad "manifest status: job 1 is not pending after init"
fi
touch "$TMP/fake_job1.mp4"
if python3 "$MANIFEST_PY" update "$TMP/resume_manifest.json" 1 finished 5 "$TMP/fake_job1.mp4" 12 "$TMP/fake.log" 2> "$TMP/manifest_update.txt"; then
  mapfile -t MSTAT < <(python3 "$MANIFEST_PY" status "$TMP/resume_manifest.json" 1 2>/dev/null)
  if [ "${MSTAT[0]:-}" = "finished" ] && [ "${MSTAT[1]:-}" = "5" ] && [ "${MSTAT[2]:-}" = "12" ] && [ "${MSTAT[3]:-}" = "$TMP/fake_job1.mp4" ]; then
    ok "manifest update: job 1 status, frames, seconds, and MP4 path recorded"
  else
    bad "manifest update: unexpected status fields: ${MSTAT[*]:-}"
  fi
else
  bad "manifest update failed"
  sed 's/^/    /' "$TMP/manifest_update.txt"
fi
run_step "dry-run-resume" "Resume: 1 of 2 job(s) already finished would be skipped." bash "$RUN" --dry-run \
  --manifest "$TMP/resume_manifest.json" --cpu --prompt "First test prompt" --seeds "42,7" \
  --negative "blurry" --width 256 --height 160 --length 5 --steps 1
output_has "dry-run-resume" "Finished in manifest; a real run would skip it ($TMP/fake_job1.mp4, 12s)"
if [ "$(grep -cF 'Finished in manifest' "$TMP/dry-run-resume.txt")" = "1" ]; then
  ok "dry-run-resume: pending job 2 is not marked as finished"
else
  bad "dry-run-resume: expected exactly one finished-in-manifest job"
  sed 's/^/    /' "$TMP/dry-run-resume.txt"
fi
rm -f "$TMP/fake_job1.mp4"
run_step "dry-run-missing-mp4" "Dry run complete. Nothing was changed." bash "$RUN" --dry-run \
  --manifest "$TMP/resume_manifest.json" --cpu --prompt "First test prompt" --seeds "42,7" \
  --negative "blurry" --width 256 --height 160 --length 5 --steps 1
if grep -qF "Finished in manifest" "$TMP/dry-run-missing-mp4.txt"; then
  bad "dry-run-missing-mp4: a finished job was skipped after its MP4 was removed"
else
  ok "dry-run-missing-mp4: a finished job with a missing MP4 is not skipped"
fi

# 7d. Failed job prints the partial summary table; --continue-on-error runs the rest;
# output verification (good output, 0 frames, broken MP4).
# A small Python HTTP stub stands in for ComfyUI: /system_stats answers, /prompt
# returns a prompt id, and /history reports an execution error for the chosen job.
# In "good" mode (and for job 2 in "fail-first" mode) it writes the expected number
# of small valid PNG frames for the workflow's SaveImage prefix into ComfyUI/output/,
# so the real script encodes the MP4 and runs its output check. "zero" writes no
# frames. All generated frames, MP4s, and job logs are removed at the end.
COMFY_DIR="$(dirname "$SCRIPT_DIR")/ComfyUI"
PRE_FRAMES="$TMP/pre_frames.txt"; PRE_MP4="$TMP/pre_mp4.txt"; PRE_LOGS="$TMP/pre_logs.txt"
find "$COMFY_DIR/output/wan_run" -maxdepth 1 -type f -name '*.png' 2>/dev/null | sort > "$PRE_FRAMES" || true
find "$SCRIPT_DIR" -maxdepth 1 -type f -name 'wan2.2_ti2v_5b_*.mp4' 2>/dev/null | sort > "$PRE_MP4" || true
find "$SCRIPT_DIR/run_attempt_artifacts/run_logs" -maxdepth 1 -type f -name '*.log' 2>/dev/null | sort > "$PRE_LOGS" || true
cleanup_new_outputs() {
  find "$COMFY_DIR/output/wan_run" -maxdepth 1 -type f -name '*.png' 2>/dev/null | sort | comm -13 "$PRE_FRAMES" - | while IFS= read -r f; do rm -f "$f"; done
  find "$SCRIPT_DIR" -maxdepth 1 -type f -name 'wan2.2_ti2v_5b_*.mp4' 2>/dev/null | sort | comm -13 "$PRE_MP4" - | while IFS= read -r f; do rm -f "$f"; done
  find "$SCRIPT_DIR/run_attempt_artifacts/run_logs" -maxdepth 1 -type f -name '*.log' 2>/dev/null | sort | comm -13 "$PRE_LOGS" - | while IFS= read -r f; do rm -f "$f"; done
}
cat > "$TMP/stub_comfy.py" <<'PYEOF'
import json, os, struct, sys, threading, time, zlib
from http.server import BaseHTTPRequestHandler, HTTPServer

port, mode, comfy = int(sys.argv[1]), sys.argv[2], sys.argv[3]
state = {"n": 0, "ready_at": 0.0}
SERVER_LOG = os.path.join(os.path.dirname(comfy), "Wan2.2", "comfyui_server.log")

def make_png(idx=0, flat=False, w=32, h=32):
    if flat:
        px = bytes((128, 128, 128))
    else:
        px = bytes((60 + (idx * 37) % 150, 40 + (idx * 23) % 150, 200 - (idx * 29) % 150))
    raw = (b"\x00" + px * w) * h
    def chunk(t, d):
        return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xffffffff)
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))

PNG_FLAT = make_png(flat=True)
PNG_FROZEN = make_png(1)

def write_frames(prompt, kind="good"):
    save = [n for n in prompt.values() if n.get("class_type") == "SaveImage"]
    lat = [n for n in prompt.values() if n.get("class_type") == "Wan22ImageToVideoLatent"]
    if not save or not lat:
        return
    prefix = save[0]["inputs"]["filename_prefix"]
    count = int(lat[0]["inputs"]["length"])
    out_dir = os.path.join(comfy, "output", os.path.dirname(prefix))
    os.makedirs(out_dir, exist_ok=True)
    base = os.path.basename(prefix)
    for i in range(1, count + 1):
        if kind == "blank":
            data = PNG_FLAT
        elif kind == "frozen":
            data = PNG_FROZEN
        else:
            data = make_png(i)
        with open(os.path.join(out_dir, f"{base}_{i:05d}_.png"), "wb") as f:
            f.write(data)

class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass
    def _send(self, code, obj):
        b = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)
    def do_GET(self):
        if self.path == "/system_stats":
            self._send(200, {})
        elif self.path.startswith("/history/"):
            pid = self.path.rsplit("/", 1)[-1]
            if mode == "progress" and time.time() < state["ready_at"]:
                self._send(200, {})
                return
            fail = mode == "fail" or (mode == "fail-first" and pid == "p1")
            if fail:
                rec = {"status": {"status_str": "error", "messages": [
                    ["execution_error", {"node_id": "8", "node_type": "KSampler",
                                          "exception_message": "mock job failure"}]]},
                       "outputs": {}}
            else:
                rec = {"status": {"status_str": "success", "messages": []}, "outputs": {}}
            self._send(200, {pid: rec})
        else:
            self._send(404, {})
    def do_POST(self):
        n = int(self.headers.get("Content-Length", "0"))
        body = self.rfile.read(n) if n else b"{}"
        state["n"] += 1
        if mode == "flaky" and state["n"] == 1:
            # Drop the first submit with no answer, like a network error.
            self.close_connection = True
            return
        pid = f"p{state['n']}"
        try:
            prompt = json.loads(body).get("prompt", {})
        except Exception:
            prompt = {}
        if mode in ("good", "flaky", "progress", "blank", "frozen") or (mode == "fail-first" and pid != "p1"):
            write_frames(prompt, mode if mode in ("blank", "frozen") else "good")
        self._send(200, {"prompt_id": pid, "number": state["n"]})
        if mode == "progress":
            # Append fake tqdm progress bars to the server log, one per second.
            def bar(text):
                with open(SERVER_LOG, "a", encoding="utf-8") as f:
                    f.write("\r" + text)
            bar(" 33%|###       | 1/3 [00:31<01:02, 31.20s/it]")
            def more():
                time.sleep(1.0)
                bar(" 67%|######    | 2/3 [01:02<00:31, 31.10s/it]")
                time.sleep(1.0)
                bar("100%|##########| 3/3 [01:33<00:00, 31.07s/it]")
            threading.Thread(target=more, daemon=True).start()
            state["ready_at"] = time.time() + 2.6
        if mode == "vanish":
            # The server dies right after it accepts the job, like a crash mid-run.
            threading.Timer(0.3, lambda: os._exit(0)).start()

HTTPServer(("127.0.0.1", port), H).serve_forever()
PYEOF
start_stub() {
  python3 "$TMP/stub_comfy.py" "$1" "$2" "$COMFY_DIR" > "$TMP/stub_$1.log" 2>&1 &
  STUB_PID=$!
  local _
  for _ in $(seq 1 25); do
    if curl -s -m 1 -o /dev/null "http://127.0.0.1:$1/system_stats"; then return 0; fi
    sleep 0.2
  done
  return 1
}
stop_stub() {
  if [ -n "$STUB_PID" ]; then kill "$STUB_PID" 2>/dev/null || true; wait "$STUB_PID" 2>/dev/null || true; STUB_PID=""; fi
}
if ! start_stub 8197 fail; then
  bad "stub: mock ComfyUI did not start on port 8197"
else
  ok "stub: mock ComfyUI started on port 8197 (always fails)"
fi
FAIL_RC=0
bash "$RUN" --cpu --port 8197 --manifest "$TMP/fail_single.json" --poll-interval 1 \
  --prompt "Failing job prompt" --seed 42 --width 256 --height 160 --length 5 --steps 1 \
  > "$TMP/fail-single.txt" 2>&1 || FAIL_RC=$?
if [ "$FAIL_RC" = "1" ]; then ok "fail-single: exit 1"; else bad "fail-single: exit $FAIL_RC (expected 1)"; fi
for want in "Job failed: wan_run/run_" "Job 1 of 1 failed" "Batch summary:"; do
  if grep -qF -- "$want" "$TMP/fail-single.txt"; then ok "fail-single output has: $want"; else bad "fail-single output lacks: $want"; sed 's/^/    /' "$TMP/fail-single.txt"; fi
done
if grep -qE '^  1 +Failing job prompt +42 +0 +none +[0-9]+s \(failed\)$' "$TMP/fail-single.txt"; then
  ok "fail-single: partial summary row 1 has seed, 0 frames, none, (failed)"
else
  bad "fail-single: partial summary row 1 is missing or wrong"
  sed 's/^/    /' "$TMP/fail-single.txt"
fi
if [ "$(python3 "$MANIFEST_PY" status "$TMP/fail_single.json" 1 2>/dev/null | head -n 1)" = "failed" ]; then
  ok "fail-single: manifest job 1 is marked failed"
else
  bad "fail-single: manifest job 1 is not marked failed"
fi
stop_stub
if ! start_stub 8196 fail-first; then
  bad "stub: mock ComfyUI did not start on port 8196"
else
  ok "stub: mock ComfyUI started on port 8196 (first job fails)"
fi
printf 'First failing prompt\nSecond good prompt\n' > "$TMP/continue_prompts.txt"
CONT_RC=0
bash "$RUN" --cpu --port 8196 --manifest "$TMP/continue.json" --continue-on-error --poll-interval 1 \
  --prompt-file "$TMP/continue_prompts.txt" --width 256 --height 160 --length 5 --steps 1 \
  > "$TMP/continue-on-error.txt" 2>&1 || CONT_RC=$?
if [ "$CONT_RC" = "1" ]; then ok "continue-on-error: exit 1 at the end"; else bad "continue-on-error: exit $CONT_RC (expected 1)"; fi
for want in "Job 1 failed; continuing with the remaining jobs (--continue-on-error)." \
            "Run 2 of 2" "Batch summary:" "Batch finished with 1 failed job(s)."; do
  if grep -qF -- "$want" "$TMP/continue-on-error.txt"; then ok "continue-on-error output has: $want"; else bad "continue-on-error output lacks: $want"; sed 's/^/    /' "$TMP/continue-on-error.txt"; fi
done
if grep -qE '^  1 +First failing prompt +42 +0 +none +[0-9]+s \(failed\)$' "$TMP/continue-on-error.txt"; then
  ok "continue-on-error: summary row 1 is marked (failed)"
else
  bad "continue-on-error: summary row 1 is missing or wrong"
  sed 's/^/    /' "$TMP/continue-on-error.txt"
fi
if grep -qE '^  2 +Second good prompt +42 +5 +[^ ]*wan2\.2_ti2v_5b_run_[0-9_]+_p2_n1_seed42\.mp4 +[0-9]+s$' "$TMP/continue-on-error.txt"; then
  ok "continue-on-error: summary row 2 ran after the failure and passed the output check"
else
  bad "continue-on-error: summary row 2 is missing or wrong"
  sed 's/^/    /' "$TMP/continue-on-error.txt"
fi
if [ "$(python3 "$MANIFEST_PY" status "$TMP/continue.json" 1 2>/dev/null | head -n 1)" = "failed" ] \
   && [ "$(python3 "$MANIFEST_PY" status "$TMP/continue.json" 2 2>/dev/null | head -n 1)" = "finished" ]; then
  ok "continue-on-error: manifest job 1 failed and job 2 finished"
else
  bad "continue-on-error: manifest statuses are wrong"
fi
stop_stub

# 7e. Output check passes for a good output (5 non-empty frames + decodable MP4)
if ! start_stub 8195 good; then
  bad "stub: mock ComfyUI did not start on port 8195"
else
  ok "stub: mock ComfyUI started on port 8195 (good output)"
fi
GOOD_RC=0
bash "$RUN" --cpu --port 8195 --manifest "$TMP/good_output.json" --poll-interval 1 --ram-warn-gb 9999 \
  --prompt "Good output prompt" --seed 42 --width 256 --height 160 --length 5 --steps 1 \
  > "$TMP/good-output.txt" 2>&1 || GOOD_RC=$?
if [ "$GOOD_RC" = "0" ]; then ok "good-output: exit 0"; else bad "good-output: exit $GOOD_RC (expected 0)"; sed 's/^/    /' "$TMP/good-output.txt"; fi
for want in "Output check OK: 5 frames, all non-empty, none blank or frozen, MP4 decodes." "STATUS: success" "Batch summary:" \
            "WARNING: low RAM:" "measured CPU peak RAM is 11.6 GiB (draft at 6 steps) to 14.4 GiB (reel at 8 steps)"; do
  if grep -qF -- "$want" "$TMP/good-output.txt"; then ok "good-output output has: $want"; else bad "good-output output lacks: $want"; sed 's/^/    /' "$TMP/good-output.txt"; fi
done
if grep -qE '^  1 +Good output prompt +42 +5 +[^ ]*wan2\.2_ti2v_5b_run_[0-9_]+\.mp4 +[0-9]+s$' "$TMP/good-output.txt"; then
  ok "good-output: summary row has 5 frames, MP4 path, and time (not failed)"
else
  bad "good-output: summary row is missing or wrong"
  sed 's/^/    /' "$TMP/good-output.txt"
fi
mapfile -t GST < <(python3 "$MANIFEST_PY" status "$TMP/good_output.json" 1 2>/dev/null)
if [ "${GST[0]:-}" = "finished" ] && [ "${GST[1]:-}" = "5" ] && [ -n "${GST[3]:-}" ] && [ -s "${GST[3]:-}" ]; then
  ok "good-output: manifest job 1 is finished with 5 frames and an existing MP4"
else
  bad "good-output: manifest job 1 is wrong (${GST[*]:-})"
fi
stop_stub

# 7f. Output check fails for 0 frames: job is marked failed and shown as (failed)
if ! start_stub 8194 zero; then
  bad "stub: mock ComfyUI did not start on port 8194"
else
  ok "stub: mock ComfyUI started on port 8194 (0 frames)"
fi
ZERO_RC=0
bash "$RUN" --cpu --port 8194 --manifest "$TMP/zero_output.json" --poll-interval 1 \
  --prompt "Zero frame prompt" --seed 42 --width 256 --height 160 --length 5 --steps 1 \
  > "$TMP/zero-output.txt" 2>&1 || ZERO_RC=$?
if [ "$ZERO_RC" = "1" ]; then ok "zero-output: exit 1"; else bad "zero-output: exit $ZERO_RC (expected 1)"; fi
for want in "Output check failed: expected 5 PNG frame(s), found 0" "Job failed: wan_run/run_" \
            "Job 1 of 1 failed" "Batch summary:"; do
  if grep -qF -- "$want" "$TMP/zero-output.txt"; then ok "zero-output output has: $want"; else bad "zero-output output lacks: $want"; sed 's/^/    /' "$TMP/zero-output.txt"; fi
done
if grep -qE '^  1 +Zero frame prompt +42 +0 +none +[0-9]+s \(failed\)$' "$TMP/zero-output.txt"; then
  ok "zero-output: summary row shows 0 frames, none, (failed)"
else
  bad "zero-output: summary row is missing or wrong"
  sed 's/^/    /' "$TMP/zero-output.txt"
fi
if [ "$(python3 "$MANIFEST_PY" status "$TMP/zero_output.json" 1 2>/dev/null | head -n 1)" = "failed" ]; then
  ok "zero-output: manifest job 1 is marked failed"
else
  bad "zero-output: manifest job 1 is not marked failed"
fi
stop_stub

# 7g. Output check fails for a broken MP4: frames exist, but ffmpeg cannot decode
REAL_FFMPEG="$("$SCRIPT_DIR/.venv/bin/python" -c 'import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())' 2>/dev/null || true)"
if [ -z "$REAL_FFMPEG" ] || [ ! -x "$REAL_FFMPEG" ]; then
  bad "broken-mp4: no real ffmpeg from imageio-ffmpeg to wrap"
else
  mkdir -p "$TMP/fakebin"
  cat > "$TMP/fakebin/ffmpeg" <<EOF
#!/usr/bin/env bash
for a in "\$@"; do
  if [ "\$a" = "null" ]; then echo "mock decode failure" >&2; exit 1; fi
done
exec "$REAL_FFMPEG" "\$@"
EOF
  chmod +x "$TMP/fakebin/ffmpeg"
  if ! start_stub 8193 good; then
    bad "stub: mock ComfyUI did not start on port 8193"
  else
    ok "stub: mock ComfyUI started on port 8193 (good frames, broken MP4 decode)"
  fi
  BROKEN_RC=0
  PATH="$TMP/fakebin:$PATH" bash "$RUN" --cpu --port 8193 --manifest "$TMP/broken_mp4.json" --poll-interval 1 \
    --prompt "Broken MP4 prompt" --seed 42 --width 256 --height 160 --length 5 --steps 1 \
    > "$TMP/broken-mp4.txt" 2>&1 || BROKEN_RC=$?
  if [ "$BROKEN_RC" = "1" ]; then ok "broken-mp4: exit 1"; else bad "broken-mp4: exit $BROKEN_RC (expected 1)"; fi
  for want in "Output check failed: MP4 does not decode with ffmpeg" "Job failed: wan_run/run_" "Batch summary:"; do
    if grep -qF -- "$want" "$TMP/broken-mp4.txt"; then ok "broken-mp4 output has: $want"; else bad "broken-mp4 output lacks: $want"; sed 's/^/    /' "$TMP/broken-mp4.txt"; fi
  done
  if grep -qE '^  1 +Broken MP4 prompt +42 +5 +none +[0-9]+s \(failed\)$' "$TMP/broken-mp4.txt"; then
    ok "broken-mp4: summary row shows 5 frames, none, (failed)"
  else
    bad "broken-mp4: summary row is missing or wrong"
    sed 's/^/    /' "$TMP/broken-mp4.txt"
  fi
  if [ "$(python3 "$MANIFEST_PY" status "$TMP/broken_mp4.json" 1 2>/dev/null | head -n 1)" = "failed" ]; then
    ok "broken-mp4: manifest job 1 is marked failed"
  else
    bad "broken-mp4: manifest job 1 is not marked failed"
  fi
  stop_stub
fi
cleanup_new_outputs

# 7h. --preset reel (vertical 320x576, 9 frames, 8 steps, cfg 5.0) and a bad preset name
run_step "dry-run-reel" "Dry run complete. Nothing was changed." bash "$RUN" --dry-run \
  --cpu --preset reel --manifest "$TMP/reel_dry.json"
output_has "dry-run-reel" "Preset: reel (320x576, 9 frames, 8 step(s), cfg 5.0)"
output_has "dry-run-reel" "Settings: 320x576, 9 frames, 8 steps, cfg 5.0, shift 5.0"
if [ ! -e "$TMP/reel_dry.json" ]; then
  ok "dry-run-reel: no manifest file was written"
else
  bad "dry-run-reel: wrote $TMP/reel_dry.json during a dry run"
fi
if bash "$RUN" --emit-workflow test_reel --preset reel > "$TMP/wf_reel.json" 2> "$TMP/wf_reel.err"; then
  if OUT="$(python3 - "$TMP/wf_reel.json" <<'PYEOF' 2>&1
import json, sys
wf = json.load(open(sys.argv[1]))
bad = 0
lat = [n for n in wf.values() if n["class_type"] == "Wan22ImageToVideoLatent"]
ks = [n for n in wf.values() if n["class_type"] == "KSampler"]
if len(lat) != 1:
    print("expected one latent node"); bad += 1
else:
    i = lat[0]["inputs"]
    if (i["width"], i["height"], i["length"]) != (320, 576, 9):
        print(f"latent is {i['width']}x{i['height']}, {i['length']} frames; expected 320x576, 9 frames"); bad += 1
if len(ks) != 1:
    print("expected one KSampler node"); bad += 1
else:
    i = ks[0]["inputs"]
    if i["steps"] != 8 or abs(float(i["cfg"]) - 5.0) > 1e-9:
        print(f"KSampler has {i['steps']} step(s), cfg {i['cfg']}; expected 8 steps, cfg 5.0"); bad += 1
sys.exit(1 if bad else 0)
PYEOF
)"; then
    ok "--emit-workflow --preset reel (320x576, 9 frames, 8 steps, cfg 5.0)"
  else
    bad "--emit-workflow --preset reel: $OUT"
  fi
else
  bad "--emit-workflow --preset reel: command failed"
  sed 's/^/    /' "$TMP/wf_reel.err"
fi
run_fail "check-bad-preset" "Unknown --preset value" bash "$RUN" --dry-run --preset turbo

# 7h-2. --preset draft, standard (320x576, 9 frames, 6 steps, cfg 5.0) and long (320x576, 17 frames, 6 steps, cfg 5.0)
run_step "dry-run-draft" "Dry run complete. Nothing was changed." bash "$RUN" --dry-run \
  --cpu --preset draft --manifest "$TMP/draft_dry.json"
output_has "dry-run-draft" "Preset: draft (320x576, 9 frames, 6 step(s), cfg 5.0)"
output_has "dry-run-draft" "Settings: 320x576, 9 frames, 6 steps, cfg 5.0, shift 5.0"
run_step "dry-run-standard" "Dry run complete. Nothing was changed." bash "$RUN" --dry-run \
  --cpu --preset standard --manifest "$TMP/standard_dry.json"
output_has "dry-run-standard" "Preset: standard (320x576, 9 frames, 6 step(s), cfg 5.0)"
output_has "dry-run-standard" "Settings: 320x576, 9 frames, 6 steps, cfg 5.0, shift 5.0"
run_step "dry-run-long" "Dry run complete. Nothing was changed." bash "$RUN" --dry-run \
  --cpu --preset long --manifest "$TMP/long_dry.json"
output_has "dry-run-long" "Preset: long (320x576, 17 frames, 6 step(s), cfg 5.0)"
output_has "dry-run-long" "Settings: 320x576, 17 frames, 6 steps, cfg 5.0, shift 5.0"
emit_preset_check() {  # emit_preset_check NAME W H L STEPS CFG
  local name="$1" w="$2" h="$3" l="$4" s="$5" c="$6"
  if bash "$RUN" --emit-workflow "test_$name" --preset "$name" > "$TMP/wf_$name.json" 2> "$TMP/wf_$name.err"; then
    if OUT="$(python3 - "$TMP/wf_$name.json" "$w" "$h" "$l" "$s" "$c" <<'PYEOF' 2>&1
import json, sys
wf = json.load(open(sys.argv[1]))
w, h, l, s, c = int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), float(sys.argv[6])
bad = 0
lat = [n for n in wf.values() if n["class_type"] == "Wan22ImageToVideoLatent"]
ks = [n for n in wf.values() if n["class_type"] == "KSampler"]
if len(lat) != 1:
    print("expected one latent node"); bad += 1
else:
    i = lat[0]["inputs"]
    if (i["width"], i["height"], i["length"]) != (w, h, l):
        print(f"latent is {i['width']}x{i['height']}, {i['length']} frames; expected {w}x{h}, {l} frames"); bad += 1
if len(ks) != 1:
    print("expected one KSampler node"); bad += 1
else:
    i = ks[0]["inputs"]
    if i["steps"] != s or abs(float(i["cfg"]) - c) > 1e-9:
        print(f"KSampler has {i['steps']} step(s), cfg {i['cfg']}; expected {s} steps, cfg {c}"); bad += 1
sys.exit(1 if bad else 0)
PYEOF
)"; then
      ok "--emit-workflow --preset $name ($w x $h, $l frames, $s steps, cfg $c)"
    else
      bad "--emit-workflow --preset $name: $OUT"
    fi
  else
    bad "--emit-workflow --preset $name: command failed"
    sed 's/^/    /' "$TMP/wf_$name.err"
  fi
}
emit_preset_check draft 320 576 9 6 5.0
emit_preset_check standard 320 576 9 6 5.0
emit_preset_check long 320 576 17 6 5.0

# 7i. Poll timeout and retries: a dead server fails fast, a network error is retried
run_step "dry-run-poll" "Poll: every 10s, give up after 120s with no answer, 1 retry attempt(s)" \
  bash "$RUN" --dry-run --cpu --preset draft --manifest "$TMP/poll_dry.json"
run_fail "check-bad-poll-timeout" "Invalid --poll-timeout value" bash "$RUN" --dry-run --poll-timeout 0
run_fail "check-bad-poll-interval" "Invalid --poll-interval value" bash "$RUN" --dry-run --poll-interval abc
run_fail "check-bad-retries" "Invalid --retries value" bash "$RUN" --dry-run --retries -1
# 7j. Live progress: read sampler step, percent, and time-left from the server log
ORIG_SERVER_LOG="$SCRIPT_DIR/comfyui_server.log"
HAD_SERVER_LOG=0
if [ -f "$ORIG_SERVER_LOG" ]; then cp -p "$ORIG_SERVER_LOG" "$TMP/orig_server_log.txt"; HAD_SERVER_LOG=1; fi
if ! start_stub 8189 progress; then
  bad "stub: mock ComfyUI did not start on port 8189 (progress bars)"
else
  ok "stub: mock ComfyUI started on port 8189 (progress bars)"
fi
PROG_RC=0
bash "$RUN" --cpu --port 8189 --manifest "$TMP/progress.json" --poll-interval 1 \
  --prompt "Progress bar prompt" --seed 42 --width 256 --height 160 --length 5 --steps 3 \
  > "$TMP/progress.txt" 2>&1 || PROG_RC=$?
if [ "$PROG_RC" = "0" ]; then ok "progress: exit 0"; else bad "progress: exit $PROG_RC (expected 0)"; sed 's/^/    /' "$TMP/progress.txt"; fi
for want in "progress: step 1/3 (33%), left about 1:02, 31.20s/it" \
            "progress: step 2/3 (67%), left about 0:31, 31.10s/it" \
            "progress: step 3/3 (100%), left about 0:00, 31.07s/it" \
            "Output check OK: 5 frames"; do
  if grep -qF -- "$want" "$TMP/progress.txt"; then ok "progress output has: $want"; else bad "progress output lacks: $want"; sed 's/^/    /' "$TMP/progress.txt"; fi
done
if grep -qF "progress: waiting" "$TMP/zero-output.txt" 2>/dev/null; then
  ok "progress: a job with no progress bar prints the waiting line"
else
  bad "progress: no waiting line in the zero-output run"
fi
NEW_JOB_LOG="$(find "$SCRIPT_DIR/run_attempt_artifacts/run_logs" -maxdepth 1 -type f -name '*.log' 2>/dev/null | sort | comm -13 "$PRE_LOGS" - | head -n 1)"
if [ -n "$NEW_JOB_LOG" ] && grep -qF "1/3 [00:31<01:02, 31.20s/it]" "$NEW_JOB_LOG"; then
  ok "progress: job log holds the server progress bar lines"
else
  bad "progress: job log does not hold the progress bar lines (${NEW_JOB_LOG:-no new log})"
fi
stop_stub
if [ "$HAD_SERVER_LOG" = "1" ]; then cp -p "$TMP/orig_server_log.txt" "$ORIG_SERVER_LOG"; else rm -f "$ORIG_SERVER_LOG"; fi
cleanup_new_outputs
# 7l. RAM warning before the run: printed in dry-run and before a real run
run_step "dry-run-ram" "RAM: " bash "$RUN" --dry-run --cpu --preset reel --manifest "$TMP/ram_dry.json"
if grep -qF "WARNING: low RAM:" "$TMP/dry-run-ram.txt"; then
  bad "dry-run-ram: warning printed with the default limit on a machine with enough free RAM"
else
  ok "dry-run-ram: no low-RAM warning with the default limit"
fi
output_has "dry-run-ram" "GiB available of "
run_step "dry-run-ram-warn" "WARNING: low RAM:" bash "$RUN" --dry-run --cpu --preset reel \
  --ram-warn-gb 9999 --manifest "$TMP/ram_dry.json"
output_has "dry-run-ram-warn" "measured CPU peak RAM is 11.6 GiB (draft at 6 steps) to 14.4 GiB (reel at 8 steps)"
run_step "dry-run-ram-off" "Dry run complete. Nothing was changed." bash "$RUN" --dry-run --cpu --preset reel \
  --ram-warn-gb 0 --manifest "$TMP/ram_dry.json"
if grep -qF "RAM: " "$TMP/dry-run-ram-off.txt" || grep -qF "WARNING: low RAM:" "$TMP/dry-run-ram-off.txt"; then
  bad "dry-run-ram-off: RAM lines printed with --ram-warn-gb 0"
else
  ok "dry-run-ram-off: no RAM line with --ram-warn-gb 0"
fi
run_fail "check-bad-ram-warn" "Invalid --ram-warn-gb value" bash "$RUN" --dry-run --ram-warn-gb abc

# 7m. Old-output cleanup (--keep-last): helper on temp folders, protect, dry-run preview,
# and a stub run that deletes older outputs through the script
KEEP_PY="$SCRIPT_DIR/cleanup_outputs.py"
make_old_outputs() {  # make_old_outputs DIR_MP4 DIR_FRAMES: 4 old runs numbered 1..4 (day 01..04)
  local dm="$1" df="$2" i j
  mkdir -p "$dm" "$df"
  for i in 1 2 3 4; do
    : > "$dm/wan2.2_ti2v_5b_run_2026010${i}_000000.mp4"
    touch -d "2026-01-0$i 00:00:00" "$dm/wan2.2_ti2v_5b_run_2026010${i}_000000.mp4"
    for j in 1 2; do
      : > "$df/run_2026010${i}_000000_0000${j}_.png"
      touch -d "2026-01-0$i 00:00:00" "$df/run_2026010${i}_000000_0000${j}_.png"
    done
  done
}
make_old_outputs "$TMP/keep_mp4" "$TMP/keep_frames"
if OUT="$(python3 "$KEEP_PY" --keep 2 --mp4-dir "$TMP/keep_mp4" --frames-dir "$TMP/keep_frames" 2>&1)"; then
  if [ "$OUT" = "Cleanup (keep last 2): removed 2 old MP4(s) and 2 old frame set(s); kept 2 MP4(s) and 2 frame set(s)." ]; then
    ok "keep-helper: keeps the 2 newest runs (removed 2 MP4s and 2 frame sets)"
  else
    bad "keep-helper: unexpected output: $OUT"
  fi
else
  bad "keep-helper: command failed: $OUT"
fi
if [ "$(ls "$TMP/keep_mp4" | wc -l | tr -d ' ')" = "2" ] && [ -f "$TMP/keep_mp4/wan2.2_ti2v_5b_run_20260104_000000.mp4" ] \
   && [ ! -f "$TMP/keep_mp4/wan2.2_ti2v_5b_run_20260101_000000.mp4" ] \
   && [ "$(ls "$TMP/keep_frames" | wc -l | tr -d ' ')" = "4" ] \
   && [ -f "$TMP/keep_frames/run_20260103_000000_00001_.png" ] \
   && [ ! -f "$TMP/keep_frames/run_20260101_000000_00001_.png" ]; then
  ok "keep-helper: newest 2 MP4s and newest 2 frame sets remain on disk"
else
  bad "keep-helper: wrong files remain"
  ls -l "$TMP/keep_mp4" "$TMP/keep_frames" | sed 's/^/    /'
fi
make_old_outputs "$TMP/protect_mp4" "$TMP/protect_frames"
if OUT="$(python3 "$KEEP_PY" --keep 1 --protect 20260101_000000 --mp4-dir "$TMP/protect_mp4" --frames-dir "$TMP/protect_frames" 2>&1)"; then
  if [ "$OUT" = "Cleanup (keep last 1): removed 2 old MP4(s) and 2 old frame set(s); kept 2 MP4(s) and 2 frame set(s)." ] \
     && [ -f "$TMP/protect_mp4/wan2.2_ti2v_5b_run_20260101_000000.mp4" ] \
     && [ -f "$TMP/protect_mp4/wan2.2_ti2v_5b_run_20260104_000000.mp4" ] \
     && [ ! -f "$TMP/protect_mp4/wan2.2_ti2v_5b_run_20260102_000000.mp4" ] \
     && [ -f "$TMP/protect_frames/run_20260101_000000_00001_.png" ]; then
    ok "keep-helper: a protected run (current batch) is never removed"
  else
    bad "keep-helper protect: unexpected result: $OUT"
  fi
else
  bad "keep-helper protect: command failed: $OUT"
fi
make_old_outputs "$TMP/preview_mp4" "$TMP/preview_frames"
run_step "dry-run-keep-last" "Cleanup (keep last 2) preview: would remove 2 old MP4(s) and 2 old frame set(s); kept 2 MP4(s) and 2 frame set(s)." \
  env WAN_KEEP_MP4_DIR="$TMP/preview_mp4" WAN_KEEP_FRAMES_DIR="$TMP/preview_frames" \
  bash "$RUN" --dry-run --cpu --preset draft --keep-last 2 --manifest "$TMP/keep_dry.json"
if [ "$(ls "$TMP/preview_mp4" | wc -l | tr -d ' ')" = "4" ] && [ "$(ls "$TMP/preview_frames" | wc -l | tr -d ' ')" = "8" ]; then
  ok "dry-run-keep-last: preview deleted nothing"
else
  bad "dry-run-keep-last: preview deleted files"
fi
run_fail "check-bad-keep-last" "Invalid --keep-last value" bash "$RUN" --dry-run --keep-last -1
mkdir -p "$TMP/run_mp4" "$TMP/run_frames"
for i in 1 2; do
  : > "$TMP/run_mp4/wan2.2_ti2v_5b_run_2020010${i}_000000.mp4"
  touch -d "2020-01-0$i 00:00:00" "$TMP/run_mp4/wan2.2_ti2v_5b_run_2020010${i}_000000.mp4"
  : > "$TMP/run_frames/run_2020010${i}_000000_00001_.png"
  touch -d "2020-01-0$i 00:00:00" "$TMP/run_frames/run_2020010${i}_000000_00001_.png"
done
if ! start_stub 8185 good; then
  bad "stub: mock ComfyUI did not start on port 8185 (keep-last run)"
else
  ok "stub: mock ComfyUI started on port 8185 (keep-last run)"
fi
KEEP_RC=0
WAN_KEEP_MP4_DIR="$TMP/run_mp4" WAN_KEEP_FRAMES_DIR="$TMP/run_frames" bash "$RUN" --cpu --port 8185 \
  --manifest "$TMP/keep_run.json" --poll-interval 1 --keep-last 1 \
  --prompt "Keep last prompt" --seed 42 --width 256 --height 160 --length 5 --steps 1 \
  > "$TMP/keep-run.txt" 2>&1 || KEEP_RC=$?
if [ "$KEEP_RC" = "0" ]; then ok "keep-last: exit 0"; else bad "keep-last: exit $KEEP_RC (expected 0)"; sed 's/^/    /' "$TMP/keep-run.txt"; fi
for want in "Cleanup (keep last 1): removed 1 old MP4(s) and 1 old frame set(s); kept 1 MP4(s) and 1 frame set(s)." \
            "Output check OK: 5 frames"; do
  if grep -qF -- "$want" "$TMP/keep-run.txt"; then ok "keep-last output has: $want"; else bad "keep-last output lacks: $want"; sed 's/^/    /' "$TMP/keep-run.txt"; fi
done
if [ -f "$TMP/run_mp4/wan2.2_ti2v_5b_run_20200102_000000.mp4" ] && [ ! -f "$TMP/run_mp4/wan2.2_ti2v_5b_run_20200101_000000.mp4" ] \
   && [ -f "$TMP/run_frames/run_20200102_000000_00001_.png" ] && [ ! -f "$TMP/run_frames/run_20200101_000000_00001_.png" ]; then
  ok "keep-last: older old MP4 and frame set deleted, newer old ones kept"
else
  bad "keep-last: wrong old files remain"
  ls -l "$TMP/run_mp4" "$TMP/run_frames" | sed 's/^/    /'
fi
stop_stub
cleanup_new_outputs

# 7k. Blank and frozen frame check: flat gray frames or identical frames fail
if ! start_stub 8187 blank; then
  bad "stub: mock ComfyUI did not start on port 8187 (blank gray frames)"
else
  ok "stub: mock ComfyUI started on port 8187 (blank gray frames)"
fi
BLANK_RC=0
bash "$RUN" --cpu --port 8187 --manifest "$TMP/blank.json" --poll-interval 1 \
  --prompt "Blank frame prompt" --seed 42 --width 256 --height 160 --length 5 --steps 1 \
  > "$TMP/blank.txt" 2>&1 || BLANK_RC=$?
if [ "$BLANK_RC" = "1" ]; then ok "blank-frames: exit 1"; else bad "blank-frames: exit $BLANK_RC (expected 1)"; sed 's/^/    /' "$TMP/blank.txt"; fi
for want in "Output check failed: frame run_" "is blank or flat gray (pixel range 0)" "Job failed: wan_run/run_" "Batch summary:"; do
  if grep -qF -- "$want" "$TMP/blank.txt"; then ok "blank-frames output has: $want"; else bad "blank-frames output lacks: $want"; sed 's/^/    /' "$TMP/blank.txt"; fi
done
if grep -qiF "none blank or frozen" "$TMP/blank.txt"; then
  bad "blank-frames: passed the output check with blank frames"
else
  ok "blank-frames: did not pass the output check (MP4 and frames left as failed)"
fi
if grep -qE '^  1 +Blank frame prompt +42 +5 +none +[0-9]+s \(failed\)$' "$TMP/blank.txt"; then
  ok "blank-frames: summary row shows 5 frames, none, (failed)"
else
  bad "blank-frames: summary row is missing or wrong"
  sed 's/^/    /' "$TMP/blank.txt"
fi
if [ "$(python3 "$MANIFEST_PY" status "$TMP/blank.json" 1 2>/dev/null | head -n 1)" = "failed" ]; then
  ok "blank-frames: manifest job 1 is marked failed"
else
  bad "blank-frames: manifest job 1 is not marked failed"
fi
stop_stub
if ! start_stub 8186 frozen; then
  bad "stub: mock ComfyUI did not start on port 8186 (identical frames)"
else
  ok "stub: mock ComfyUI started on port 8186 (identical frames)"
fi
FROZEN_RC=0
bash "$RUN" --cpu --port 8186 --manifest "$TMP/frozen.json" --poll-interval 1 \
  --prompt "Frozen frame prompt" --seed 42 --width 256 --height 160 --length 5 --steps 1 \
  > "$TMP/frozen.txt" 2>&1 || FROZEN_RC=$?
if [ "$FROZEN_RC" = "1" ]; then ok "frozen-frames: exit 1"; else bad "frozen-frames: exit $FROZEN_RC (expected 1)"; sed 's/^/    /' "$TMP/frozen.txt"; fi
for want in "Output check failed: all 5 frames are identical (frozen video: no frame differs from frame 1)" "Job failed: wan_run/run_" "Batch summary:"; do
  if grep -qF -- "$want" "$TMP/frozen.txt"; then ok "frozen-frames output has: $want"; else bad "frozen-frames output lacks: $want"; sed 's/^/    /' "$TMP/frozen.txt"; fi
done
if grep -qE '^  1 +Frozen frame prompt +42 +5 +none +[0-9]+s \(failed\)$' "$TMP/frozen.txt"; then
  ok "frozen-frames: summary row shows 5 frames, none, (failed)"
else
  bad "frozen-frames: summary row is missing or wrong"
  sed 's/^/    /' "$TMP/frozen.txt"
fi
if [ "$(python3 "$MANIFEST_PY" status "$TMP/frozen.json" 1 2>/dev/null | head -n 1)" = "failed" ]; then
  ok "frozen-frames: manifest job 1 is marked failed"
else
  bad "frozen-frames: manifest job 1 is not marked failed"
fi
stop_stub
cleanup_new_outputs
if ! start_stub 8192 vanish; then
  bad "stub: mock ComfyUI did not start on port 8192 (vanishes after submit)"
else
  ok "stub: mock ComfyUI started on port 8192 (vanishes after submit)"
fi
VANISH_RC=0
VANISH_T0=$(date +%s)
bash "$RUN" --cpu --port 8192 --manifest "$TMP/vanish.json" --poll-interval 1 --poll-timeout 2 --retries 0 \
  --prompt "Dead server prompt" --seed 42 --width 256 --height 160 --length 5 --steps 1 \
  > "$TMP/vanish.txt" 2>&1 || VANISH_RC=$?
VANISH_ELAPSED=$(( $(date +%s) - VANISH_T0 ))
if [ "$VANISH_RC" = "1" ]; then ok "vanish: exit 1"; else bad "vanish: exit $VANISH_RC (expected 1)"; sed 's/^/    /' "$TMP/vanish.txt"; fi
for want in "POLL FAILED: server gave no answer" "Job failed: wan_run/run_" "Batch summary:"; do
  if grep -qF -- "$want" "$TMP/vanish.txt"; then ok "vanish output has: $want"; else bad "vanish output lacks: $want"; sed 's/^/    /' "$TMP/vanish.txt"; fi
done
if [ "$VANISH_ELAPSED" -le 20 ]; then
  ok "vanish: dead server failed fast (${VANISH_ELAPSED}s, limit 20s)"
else
  bad "vanish: took ${VANISH_ELAPSED}s (expected 20s or less)"
fi
if [ "$(python3 "$MANIFEST_PY" status "$TMP/vanish.json" 1 2>/dev/null | head -n 1)" = "failed" ]; then
  ok "vanish: manifest job 1 is marked failed"
else
  bad "vanish: manifest job 1 is not marked failed"
fi
stop_stub
if ! start_stub 8191 vanish; then
  bad "stub: mock ComfyUI did not start on port 8191 (vanishes after submit)"
else
  ok "stub: mock ComfyUI started on port 8191 (vanishes after submit)"
fi
EXHAUST_RC=0
bash "$RUN" --cpu --port 8191 --manifest "$TMP/exhaust.json" --poll-interval 1 --poll-timeout 2 --retries 1 \
  --prompt "Retry then fail prompt" --seed 42 --width 256 --height 160 --length 5 --steps 1 \
  > "$TMP/retries-exhausted.txt" 2>&1 || EXHAUST_RC=$?
if [ "$EXHAUST_RC" = "1" ]; then ok "retries-exhausted: exit 1"; else bad "retries-exhausted: exit $EXHAUST_RC (expected 1)"; sed 's/^/    /' "$TMP/retries-exhausted.txt"; fi
for want in "Network or poll failure for job 1 (attempt 1 of 2)." "Retrying job 1 (attempt 2 of 2) ..." "SUBMIT ERROR:" "Job failed: wan_run/run_"; do
  if grep -qF -- "$want" "$TMP/retries-exhausted.txt"; then ok "retries-exhausted output has: $want"; else bad "retries-exhausted output lacks: $want"; sed 's/^/    /' "$TMP/retries-exhausted.txt"; fi
done
if [ "$(python3 "$MANIFEST_PY" status "$TMP/exhaust.json" 1 2>/dev/null | head -n 1)" = "failed" ]; then
  ok "retries-exhausted: manifest job 1 is marked failed"
else
  bad "retries-exhausted: manifest job 1 is not marked failed"
fi
stop_stub
if ! start_stub 8190 flaky; then
  bad "stub: mock ComfyUI did not start on port 8190 (first submit dropped)"
else
  ok "stub: mock ComfyUI started on port 8190 (first submit dropped)"
fi
FLAKY_RC=0
bash "$RUN" --cpu --port 8190 --manifest "$TMP/flaky.json" --poll-interval 1 --poll-timeout 5 --retries 1 \
  --prompt "Flaky network prompt" --seed 42 --width 256 --height 160 --length 5 --steps 1 \
  > "$TMP/flaky.txt" 2>&1 || FLAKY_RC=$?
if [ "$FLAKY_RC" = "0" ]; then ok "flaky: exit 0 after a retry"; else bad "flaky: exit $FLAKY_RC (expected 0)"; sed 's/^/    /' "$TMP/flaky.txt"; fi
for want in "SUBMIT ERROR:" "Retrying job 1 (attempt 2 of 2) ..." "Output check OK: 5 frames" "STATUS: success"; do
  if grep -qF -- "$want" "$TMP/flaky.txt"; then ok "flaky output has: $want"; else bad "flaky output lacks: $want"; sed 's/^/    /' "$TMP/flaky.txt"; fi
done
if grep -qE '^  1 +Flaky network prompt +42 +5 +[^ ]*wan2\.2_ti2v_5b_run_[0-9_]+\.mp4 +[0-9]+s$' "$TMP/flaky.txt"; then
  ok "flaky: summary row shows 5 frames and time (not failed)"
else
  bad "flaky: summary row is missing or wrong"
  sed 's/^/    /' "$TMP/flaky.txt"
fi
if [ "$(python3 "$MANIFEST_PY" status "$TMP/flaky.json" 1 2>/dev/null | head -n 1)" = "finished" ]; then
  ok "flaky: manifest job 1 is finished"
else
  bad "flaky: manifest job 1 is not finished"
fi
stop_stub
cleanup_new_outputs

# 8. Bad input fails without a server
run_fail "check-bad-seeds" "FAIL seeds" bash "$RUN" --check --seeds "1,x"
run_fail "self-test-missing-prompt-file" "FAIL prompt-file" bash "$RUN" --self-test --prompt-file "$TMP/missing.txt"

# 9. --setup-only (no server, no generation)
run_step "setup-only" "Setup only:" bash "$RUN" --setup-only

# 10. cleanup_setup.sh --dry-run (changes nothing), default port and --port
run_step "cleanup-dry-run" "Dry run: nothing changed." bash "$CLEANUP" --dry-run
run_step "cleanup-dry-run-port" "Dry run: nothing changed." bash "$CLEANUP" --dry-run --port 8199

# 11. The script must not leave a server running.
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
