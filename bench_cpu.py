#!/usr/bin/env python3
"""Rerun the five CPU benchmark settings from RUN_ATTEMPT.md.

Each setting runs the same workflow as run_gguf_comfyui.sh (cfg 1.0, shift 5.0,
seed 42, prompt "A red ball bouncing on a table") and saves the raw ComfyUI
server log for that run in run_attempt_artifacts/bench_cpu_<n>_<label>.txt.

Rows 1, 2, 3 and 4 share one server (row 1 is cold, rows 2-4 are warm).
Row 5 runs on a second cold server. Needs the setup made by
`bash Wan2.2/run_gguf_comfyui.sh --cpu` (venv, ComfyUI, linked weights).
Takes about 20 minutes on the 4 vCPU Freebuff VM.
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
import urllib.request
import uuid

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
WORKSPACE = os.path.dirname(SCRIPT_DIR)
VENV_PY = os.path.join(SCRIPT_DIR, ".venv", "bin", "python")
COMFY = os.path.join(WORKSPACE, "ComfyUI")
ARTIFACTS = os.path.join(SCRIPT_DIR, "run_attempt_artifacts")
RUN_SCRIPT = os.path.join(SCRIPT_DIR, "run_gguf_comfyui.sh")
FIX_SCRIPT = os.path.join(SCRIPT_DIR, "fix_decord_metadata.py")

PROMPT = "A red ball bouncing on a table"
CFG, SHIFT, SEED = 1.0, 5.0, 42

# n, label, width, height, frames, steps, cold (start a new server)
SETTINGS = [
    (1, "256x160_5f_1step_cold", 256, 160, 5, 1, True),
    (2, "256x160_5f_3step_warm", 256, 160, 5, 3, False),
    (3, "256x160_9f_1step_warm", 256, 160, 9, 1, False),
    (4, "512x320_5f_1step_warm", 512, 320, 5, 1, False),
    (5, "768x480_5f_1step_cold", 768, 480, 5, 1, True),
]

MODEL_LINKS = [
    ("diffusion_models", "Wan2.2-TI2V-5B-Q4_K_M.gguf"),
    ("text_encoders", "umt5_xxl_fp8_e4m3fn_scaled.safetensors"),
    ("vae", "wan2.2_vae.safetensors"),
]


def log(msg):
    print(f"[bench] {msg}", flush=True)


def http_json(url, body=None, timeout=30):
    data = json.dumps(body).encode() if body is not None else None
    headers = {"Content-Type": "application/json"} if body is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def server_up(port):
    try:
        http_json(f"http://127.0.0.1:{port}/system_stats", timeout=5)
        return True
    except Exception:
        return False


def check_setup():
    if os.access(VENV_PY, os.X_OK) and os.path.isfile(FIX_SCRIPT):
        out = subprocess.run([VENV_PY, FIX_SCRIPT], capture_output=True, text=True)
        if out.returncode != 0:
            sys.exit("fix_decord_metadata.py failed: " + (out.stderr or out.stdout).strip())
        if out.stdout.strip():
            log(out.stdout.strip())
    missing = []
    if not os.access(VENV_PY, os.X_OK):
        missing.append("venv python")
    if not os.path.isfile(os.path.join(COMFY, "main.py")):
        missing.append("ComfyUI")
    if not os.path.isdir(os.path.join(COMFY, "custom_nodes", "ComfyUI-GGUF")):
        missing.append("ComfyUI-GGUF node")
    for folder, name in MODEL_LINKS:
        p = os.path.join(COMFY, "models", folder, name)
        if not os.path.exists(p):
            missing.append(f"weight link models/{folder}/{name}")
    if missing:
        sys.exit(
            "Setup is incomplete: " + "; ".join(missing) + "\n"
            "Run `bash Wan2.2/run_gguf_comfyui.sh --cpu` once to set it up, then run this script again."
        )


def build_workflow(prefix, width, height, frames, steps):
    out = subprocess.check_output(
        [
            "bash", RUN_SCRIPT, "--emit-workflow", prefix,
            "--width", str(width), "--height", str(height),
            "--length", str(frames), "--steps", str(steps),
            "--cfg", str(CFG), "--shift", str(SHIFT), "--seed", str(SEED),
            "--prompt", PROMPT,
        ],
        text=True,
    )
    return json.loads(out)


def start_server(port, log_path):
    if server_up(port):
        sys.exit(f"Something is already listening on port {port}. Stop it or use --port.")
    logf = open(log_path, "wb")
    proc = subprocess.Popen(
        [VENV_PY, "main.py", "--cpu", "--listen", "127.0.0.1", "--port", str(port)],
        cwd=COMFY, stdout=logf, stderr=subprocess.STDOUT, start_new_session=True,
    )
    for _ in range(90):
        if server_up(port):
            return proc, logf
        if proc.poll() is not None:
            break
        time.sleep(2)
    stop_server(proc, logf)
    tail = ""
    try:
        tail = open(log_path, errors="replace").read()[-1500:]
    except OSError:
        pass
    sys.exit(f"ComfyUI did not start on port {port}. Last log lines:\n{tail}")


def stop_server(proc, logf):
    if proc is not None and proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
    if logf is not None:
        logf.close()


def read_vmhwm(pid):
    try:
        with open(f"/proc/{pid}/status") as f:
            for line in f:
                if line.startswith("VmHWM:"):
                    return int(line.split()[1])
    except OSError:
        pass
    return None


def reset_vmhwm(pid):
    try:
        with open(f"/proc/{pid}/clear_refs", "w") as f:
            f.write("5")
    except OSError:
        pass


def submit_job(port, workflow):
    out = http_json(
        f"http://127.0.0.1:{port}/prompt",
        {"prompt": workflow, "client_id": str(uuid.uuid4())},
        timeout=60,
    )
    return out["prompt_id"]


def wait_job(port, prompt_id, timeout, poll):
    t0 = time.time()
    while time.time() - t0 < timeout:
        time.sleep(poll)
        try:
            h = http_json(f"http://127.0.0.1:{port}/history/{prompt_id}", timeout=30)
        except Exception as err:
            log(f"poll error: {err}")
            continue
        if prompt_id in h:
            rec = h[prompt_id]
            status = rec.get("status", {})
            bad = [m for m in status.get("messages", []) if m[0] in ("execution_error", "execution_interrupted")]
            if bad or status.get("status_str") != "success":
                raise RuntimeError(f"job {prompt_id} failed: status={status.get('status_str')} messages={bad}")
            return
    raise RuntimeError(f"job {prompt_id} did not finish within {timeout} s")


def log_segment(log_path, offset):
    for _ in range(10):
        data = open(log_path, "rb").read()
        seg = data[offset:]
        if b"Prompt executed in" in seg or b"Traceback" in seg:
            break
        time.sleep(0.5)
    return seg.decode(errors="replace")


def prompt_line(text):
    for line in reversed(text.splitlines()):
        if "Prompt executed in" in line:
            return line.strip()
    return "(no Prompt executed line in log yet)"


def main():
    ap = argparse.ArgumentParser(description="Rerun the five CPU benchmark settings and save each raw server log.")
    ap.add_argument("--port", type=int, default=8188, help="ComfyUI port (default 8188)")
    ap.add_argument("--timeout", type=int, default=3600, help="seconds to wait for each job (default 3600)")
    ap.add_argument("--poll", type=float, default=5.0, help="seconds between /history polls (default 5)")
    ap.add_argument("--dry-run", action="store_true", help="print the five settings and exit")
    args = ap.parse_args()

    if args.dry_run:
        for n, label, w, h, frames, steps, cold in SETTINGS:
            kind = "cold server" if cold else "warm server"
            print(f"{n}. {label}: {w}x{h}, {frames} frames, {steps} steps, cfg {CFG}, {kind}")
        print("logs ->", os.path.join("run_attempt_artifacts", "bench_cpu_<n>_<label>.txt"))
        return 0

    check_setup()
    os.makedirs(ARTIFACTS, exist_ok=True)
    server = logf = None
    tmpdir = tempfile.mkdtemp(prefix="bench_cpu_")
    server_log = os.path.join(tmpdir, "server.log")
    failed = False
    try:
        for n, label, w, h, frames, steps, cold in SETTINGS:
            if cold:
                stop_server(server, logf)
                server, logf = start_server(args.port, server_log)
                start_at = 0
                kind = "cold"
            else:
                start_at = os.path.getsize(server_log)
                kind = "warm"
            reset_vmhwm(server.pid)
            log(f"{n}/5 {label} ({kind}): {w}x{h}, {frames} frames, {steps} steps ...")
            wf = build_workflow(f"bench/bench_{n}_{label}", w, h, frames, steps)
            t0 = time.time()
            pid = submit_job(args.port, wf)
            wait_job(args.port, pid, args.timeout, args.poll)
            wall = time.time() - t0
            text = log_segment(server_log, start_at)
            out_path = os.path.join(ARTIFACTS, f"bench_cpu_{n}_{label}.txt")
            with open(out_path, "w") as f:
                f.write(text)
            vmhwm = read_vmhwm(server.pid)
            mem = f"VmHWM {vmhwm} kB" if vmhwm is not None else "VmHWM n/a"
            log(f"  done in {wall:.1f} s, {mem}")
            log(f"  {prompt_line(text)}")
            log(f"  log: {os.path.relpath(out_path, WORKSPACE)}")
    except BaseException as err:
        failed = True
        if isinstance(err, KeyboardInterrupt):
            log("interrupted")
        else:
            log(f"ERROR: {err}")
            try:
                if os.path.exists(server_log):
                    log("last server log lines:")
                    print(open(server_log, errors="replace").read()[-1500:])
            except OSError:
                pass
    finally:
        stop_server(server, logf)
        for name in os.listdir(tmpdir):
            try:
                os.remove(os.path.join(tmpdir, name))
            except OSError:
                pass
        try:
            os.rmdir(tmpdir)
        except OSError:
            pass
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
