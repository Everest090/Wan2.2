#!/usr/bin/env python3
"""Submit a Wan2.2-TI2V-5B (GGUF) text-to-video job to a running ComfyUI server.
Usage: python submit_wan_gpu.py [prompt]
Edit the SETTINGS block below to change size, frames, steps, or cfg.
"""
import json
import sys
import time
import urllib.error
import urllib.request
import uuid

# ---------------- SETTINGS ----------------
SERVER = "http://127.0.0.1:8188"
PROMPT = sys.argv[1] if len(sys.argv) > 1 else "A red ball bouncing on a table"
WIDTH, HEIGHT = 1280, 704   # README 720p size for TI2V-5B
LENGTH = 121                # frames; must be 4n+1 (121 = 5 s at 24 fps)
STEPS = 50                  # README default
CFG = 5.0                   # README default guide scale
SHIFT = 5.0                 # README default sample shift
SEED = 42
PREFIX = "wan_gpu/video"
# ------------------------------------------

prompt = {
    "1": {"class_type": "UnetLoaderGGUF", "inputs": {"unet_name": "Wan2.2-TI2V-5B-Q4_K_M.gguf"}},
    "2": {"class_type": "CLIPLoader", "inputs": {"clip_name": "umt5_xxl_fp8_e4m3fn_scaled.safetensors", "type": "wan"}},
    "3": {"class_type": "VAELoader", "inputs": {"vae_name": "wan2.2_vae.safetensors"}},
    "4": {"class_type": "CLIPTextEncode", "inputs": {"text": PROMPT, "clip": ["2", 0]}},
    "5": {"class_type": "CLIPTextEncode", "inputs": {"text": "", "clip": ["2", 0]}},
    "6": {"class_type": "Wan22ImageToVideoLatent",
          "inputs": {"vae": ["3", 0], "width": WIDTH, "height": HEIGHT, "length": LENGTH, "batch_size": 1}},
    "7": {"class_type": "ModelSamplingSD3", "inputs": {"model": ["1", 0], "shift": SHIFT}},
    "8": {"class_type": "KSampler",
          "inputs": {"model": ["7", 0], "seed": SEED, "steps": STEPS, "cfg": CFG,
                     "sampler_name": "euler", "scheduler": "simple",
                     "positive": ["4", 0], "negative": ["5", 0], "latent_image": ["6", 0], "denoise": 1.0}},
    "9": {"class_type": "VAEDecode", "inputs": {"samples": ["8", 0], "vae": ["3", 0]}},
    "10": {"class_type": "SaveImage", "inputs": {"images": ["9", 0], "filename_prefix": PREFIX}},
}

body = json.dumps({"prompt": prompt, "client_id": str(uuid.uuid4())}).encode()
req = urllib.request.Request(f"{SERVER}/prompt", data=body, headers={"Content-Type": "application/json"})
try:
    out = json.loads(urllib.request.urlopen(req, timeout=60).read())
    print("SUBMITTED:", out, flush=True)
except urllib.error.HTTPError as e:
    print("SUBMIT REJECTED:", e.code, e.read().decode()[:2000])
    raise SystemExit(1)

pid = out["prompt_id"]
t0 = time.time()
while time.time() - t0 < 6 * 3600:
    time.sleep(10)
    try:
        h = json.loads(urllib.request.urlopen(f"{SERVER}/history/{pid}", timeout=30).read())
    except Exception as e:
        print("poll error:", e, flush=True)
        continue
    if pid in h:
        rec = h[pid]
        print("STATUS:", rec.get("status", {}).get("status_str"), flush=True)
        for m in rec.get("status", {}).get("messages", []):
            if m[0] in ("execution_error", "execution_interrupted"):
                print("ERROR EVENT:", m[0], json.dumps(m[1])[:2500], flush=True)
        files = [i["filename"] for o in rec.get("outputs", {}).values() for i in o.get("images", [])]
        print(f"OUTPUTS ({len(files)} frames):", files[:3], "...", files[-1:] if files else "", flush=True)
        break
    print(f"waiting {int(time.time() - t0)}s ...", flush=True)
else:
    print("TIMEOUT waiting for prompt", flush=True)
