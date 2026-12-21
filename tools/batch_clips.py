#!/usr/bin/env python3
"""Make several short clips, one after another, from a plain shot list.

Usage (from the fork root):
    python3 tools/batch_clips.py --list tools/shot_list_sample.txt --out batch_out/sample

Input: a plain text or JSON shot list with one shot per entry.
  Text (one shot per line, fields separated by "|"; blank lines and lines
  that start with # are skipped):
      id | prompt | optional still image path | optional seed | optional preset
  JSON: a list of objects, or {"shots": [...]}, each with "id", "prompt",
  and optional "image", "seed", and "preset". Seed defaults to 42.
  Leave the image empty (two "|" in a row) to skip it when you set a seed.

Output: in the folder given with --out:
  <number>_<id>.mp4        the clip (number starts at 01)
  frames/<number>_<id>/    the PNG frames of that shot
  logs/<number>_<id>.log   the full run_gguf_comfyui.sh output for that shot

Without a preset, each shot runs with the tested clear CPU setting: 320x576,
9 frames, 6 steps, cfg 5.0. With a preset (draft, standard, long, or reel), the
shot runs with `--preset NAME` instead, so the script's own preset values apply
(for example, long = 320x576, 17 frames, 6 steps, cfg 5.0). The ComfyUI server
is started by the first shot, reused warm by the next shots, and stopped when
the script ends (also on error or Ctrl+C).
Exit code is 0 when every shot passes its output check, 1 otherwise.
"""
import argparse
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

WIDTH = 320
HEIGHT = 576
FRAMES = 9
STEPS = 6
CFG = "5.0"
DEFAULT_SEED = 42
ALLOWED_PRESETS = ("draft", "standard", "long", "reel")


def repo_root():
    return Path(__file__).resolve().parent.parent


def parse_text_list(text):
    shots = []
    for n, raw in enumerate(text.splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts = [p.strip() for p in line.split("|")]
        if len(parts) < 2 or len(parts) > 5:
            raise SystemExit(f"Shot list line {n}: need 2 to 5 fields separated by '|': {raw!r}")
        shot = {"id": parts[0], "prompt": parts[1]}
        if len(parts) >= 3 and parts[2]:
            shot["image"] = parts[2]
        if len(parts) >= 4 and parts[3]:
            shot["seed"] = parts[3]
        if len(parts) == 5 and parts[4]:
            shot["preset"] = parts[4]
        shots.append(shot)
    return shots


def parse_json_list(text):
    data = json.loads(text)
    if isinstance(data, dict) and "shots" in data:
        data = data["shots"]
    if not isinstance(data, list):
        raise SystemExit("JSON shot list must be a list of shots or {\"shots\": [...]}")
    return data


def load_shots(path):
    text = Path(path).read_text(encoding="utf-8")
    if Path(path).suffix.lower() == ".json":
        raw_shots = parse_json_list(text)
    else:
        raw_shots = parse_text_list(text)
    shots = []
    seen = set()
    for i, item in enumerate(raw_shots, 1):
        if not isinstance(item, dict):
            raise SystemExit(f"Shot {i}: each entry must be an object with id and prompt")
        sid = str(item.get("id", "")).strip()
        prompt = str(item.get("prompt", "")).strip()
        if not sid or not re.fullmatch(r"[A-Za-z0-9_.-]+", sid):
            raise SystemExit(f"Shot {i}: id {sid!r} must use only letters, digits, '_', '-', '.'")
        if not prompt:
            raise SystemExit(f"Shot {i} ({sid}): missing prompt")
        if sid in seen:
            raise SystemExit(f"Shot {i}: duplicate id {sid!r}")
        seen.add(sid)
        seed = item.get("seed", DEFAULT_SEED)
        try:
            seed = int(seed)
        except (TypeError, ValueError):
            raise SystemExit(f"Shot {i} ({sid}): seed {seed!r} is not a whole number")
        if seed < 0:
            raise SystemExit(f"Shot {i} ({sid}): seed must be 0 or more")
        image = item.get("image")
        if image is not None:
            image = str(image).strip()
            if not image:
                image = None
        preset = item.get("preset")
        if preset is not None:
            preset = str(preset).strip()
            if not preset:
                preset = None
        if preset is not None and preset not in ALLOWED_PRESETS:
            raise SystemExit(f"Shot {i} ({sid}): unknown preset {preset!r} (use {', '.join(ALLOWED_PRESETS)})")
        shots.append({"id": sid, "prompt": prompt, "image": image, "seed": seed, "preset": preset})
    if not shots:
        raise SystemExit("Shot list has no shots")
    return shots


def resolve_image(path_text, root):
    p = Path(path_text).expanduser()
    if p.is_absolute():
        return p if p.is_file() else None
    for base in (Path.cwd(), root):
        cand = (base / p).resolve()
        if cand.is_file():
            return cand
    return None


def server_pids(port):
    """Return PIDs of the ComfyUI server for this port, read from /proc."""
    pids = []
    proc = Path("/proc")
    if proc.is_dir():
        for entry in proc.iterdir():
            if not entry.name.isdigit():
                continue
            try:
                raw = (entry / "cmdline").read_bytes()
            except OSError:
                continue
            args = [a.decode("utf-8", "replace") for a in raw.split(b"\0") if a]
            if (len(args) >= 2 and args[0].startswith("python")
                    and (args[1] == "main.py" or args[1].endswith("/main.py"))
                    and "--listen" in args and "--port" in args):
                try:
                    if args[args.index("--port") + 1] == str(port):
                        pids.append(int(entry.name))
                except (IndexError, ValueError):
                    pass
    return pids


def stop_server(port, log):
    pids = server_pids(port)
    if not pids:
        return
    log(f"[batch] Stopping ComfyUI server on port {port} (PID {', '.join(map(str, pids))})")
    for pid in pids:
        try:
            os.kill(pid, signal.SIGTERM)
        except OSError:
            pass
    deadline = time.monotonic() + 20
    while time.monotonic() < deadline:
        if not server_pids(port):
            break
        time.sleep(0.5)
    for pid in server_pids(port):
        try:
            os.kill(pid, signal.SIGKILL)
        except OSError:
            pass
    time.sleep(0.5)
    if server_pids(port):
        log(f"[batch] WARNING: a ComfyUI server is still running on port {port}")
    else:
        log("[batch] ComfyUI server stopped")


def main():
    parser = argparse.ArgumentParser(
        description="Run a shot list as numbered clips through run_gguf_comfyui.sh (320x576, 9 frames, 6 steps, cfg 5.0).")
    parser.add_argument("--list", required=True, help="shot list file (.txt or .json)")
    parser.add_argument("--out", required=True, help="output folder for the numbered clips")
    parser.add_argument("--port", type=int, default=8192, help="ComfyUI port (default 8192)")
    parser.add_argument("--mode", choices=("cpu", "gpu"), default="cpu", help="run mode (default cpu)")
    args = parser.parse_args()

    root = repo_root()
    run_script = root / "run_gguf_comfyui.sh"
    if not run_script.is_file():
        raise SystemExit(f"Missing run script: {run_script}")
    shots = load_shots(args.list)

    # Check every still image before starting any run.
    for i, shot in enumerate(shots, 1):
        if shot["image"] is not None:
            resolved = resolve_image(shot["image"], root)
            if resolved is None:
                raise SystemExit(f"Shot {i} ({shot['id']}): still image not found: {shot['image']}")
            shot["image_path"] = str(resolved)

    out = Path(args.out)
    (out / "frames").mkdir(parents=True, exist_ok=True)
    (out / "logs").mkdir(parents=True, exist_ok=True)

    def log(msg):
        print(msg, flush=True)

    log(f"[batch] {len(shots)} shot(s), default {WIDTH}x{HEIGHT}, {FRAMES} frames, {STEPS} steps, cfg {CFG} "
        f"(or the shot's preset), mode {args.mode}, port {args.port}")
    log(f"[batch] Output folder: {out.resolve()}")

    failed = 0
    results = []
    try:
        for i, shot in enumerate(shots, 1):
            num = f"{i:02d}"
            name = f"{num}_{shot['id']}"
            log_path = out / "logs" / f"{name}.log"
            cmd = [
                "bash", str(run_script), f"--{args.mode}",
                "--seed", str(shot["seed"]),
                "--port", str(args.port),
                "--keep-server",
                "--prompt", shot["prompt"],
            ]
            if shot.get("preset"):
                cmd += ["--preset", shot["preset"]]
            else:
                cmd += [
                    "--width", str(WIDTH), "--height", str(HEIGHT), "--length", str(FRAMES),
                    "--steps", str(STEPS), "--cfg", CFG,
                ]
            if shot["image"] is not None:
                cmd += ["--image", shot["image_path"]]
            how = f"preset {shot['preset']}" if shot.get("preset") else f"{WIDTH}x{HEIGHT}, {FRAMES} frames, {STEPS} steps, cfg {CFG}"
            log(f"[batch] Shot {name}: starting ({how}; {shot['prompt']!r})")
            t0 = time.monotonic()
            with open(log_path, "w", encoding="utf-8") as lf:
                proc = subprocess.run(cmd, cwd=str(root), stdout=lf, stderr=subprocess.STDOUT)
            seconds = round(time.monotonic() - t0)
            text = log_path.read_text(encoding="utf-8", errors="replace")
            oks = "Output check OK:" in text
            m_vid = re.findall(r"\[wan-run\] Video: (.+\.mp4)\s*$", text, re.M)
            m_frames = re.findall(r"\[wan-run\] Done\. \d+ frames in (.+?) \(files (\S+)_\*\.png\)", text)
            ok = proc.returncode == 0 and oks and m_vid and Path(m_vid[-1].strip()).is_file()
            if ok:
                clip = out / f"{name}.mp4"
                shutil.copy2(m_vid[-1].strip(), clip)
                n_frames = 0
                if m_frames:
                    src_dir = Path(m_frames[-1][0])
                    prefix = m_frames[-1][1]
                    dst_dir = out / "frames" / name
                    if dst_dir.exists():
                        shutil.rmtree(dst_dir)
                    dst_dir.mkdir(parents=True)
                    for f in sorted(src_dir.glob(prefix + "_*.png")):
                        shutil.copy2(f, dst_dir / f.name)
                        n_frames += 1
                results.append((name, True, seconds, clip, n_frames))
                log(f"[batch] Shot {name}: OK in {seconds} s -> {clip} ({n_frames} frames)")
            else:
                failed += 1
                results.append((name, False, seconds, None, 0))
                log(f"[batch] Shot {name}: FAILED after {seconds} s (exit {proc.returncode}); "
                    f"log: {log_path}")
                tail = text.strip().splitlines()[-15:]
                for line in tail:
                    log(f"[batch]   {line}")
    finally:
        try:
            stop_server(args.port, log)
        except Exception as exc:  # keep the summary readable
            log(f"[batch] WARNING: could not stop the server cleanly: {exc}")

    log("[batch] Summary:")
    for name, ok, seconds, clip, n_frames in results:
        if ok:
            log(f"[batch]   {name}: OK, {seconds} s, {n_frames} frames, {clip}")
        else:
            log(f"[batch]   {name}: FAILED, {seconds} s (see {out / 'logs' / (name + '.log')})")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
