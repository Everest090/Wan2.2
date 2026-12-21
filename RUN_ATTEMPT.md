# Wan2.2 run attempt on Freebuff (2026-12-18)

## Verdict

**Runs on this machine — but only on CPU through ComfyUI + ComfyUI-GGUF, at a tiny size and slow speed.**

- The repo's own `generate.py` does **not** run here: it calls CUDA at import time and fails with `RuntimeError: Found no NVIDIA driver on your system`.
- The downloaded Wan2.2-TI2V-5B GGUF set **does run**: a real ComfyUI workflow executed on CPU (`--cpu`), loaded the GGUF model (Q4_K_M), UMT5 text encoder, and Wan2.2 VAE, and produced image frames and an MP4 video. Six CPU generations succeeded in total: runs 1–3 are recorded below, two tests of the one-command script (Run 4, run twice: 256×160, 5 frames, 2 steps; prompt executed in 119.21 s once and 146.91 s on a re-run), and Run 5, a full run from a fresh venv that exited 0 and wrote a playable H.264 MP4 with the `imageio-ffmpeg` fallback. Later real CPU runs also succeeded on 2026-12-19: the five-row benchmark run twice (10 generations, logs in `run_attempt_artifacts/`), an image-to-video run with `--image` (5 frames, MP4, exit 0), the `--keep-server` reuse pair (2 generations on one server), a 2 prompts × 2 seeds batch run with `--negative` (4 generations, 4 MP4s, exit 0), and a final closeout single run (5 frames, MP4, exit 0, prompt time 150.40 s). In total, 24 real CPU generations succeeded in this workspace.

**Final verdict: YES, Wan 2.2 runs in Freebuff on this machine, on CPU with the GGUF + ComfyUI path, at small sizes (see Run 5 and "Final verdict" at the end).**

## Machine facts (observed)

| Item | Value |
|---|---|
| CPU | AMD Ryzen 7 3800X, 4 vCPU exposed (`nproc` = 4, x86_64) |
| RAM / swap | 15 GiB RAM (`total 15988 MB`), swap 0 |
| GPU | None. `/dev/nvidia*` absent, no `nvidia-smi`, no `nvcc`, no `/proc/driver/nvidia/version` |
| CUDA | `torch.cuda.is_available()` = `False`; torch 2.16.0+cu132 (built with CUDA 13.2, no driver here) |
| Disk | `/workspace` 32 G; 24 G free before, 11 G free during the runs, 12 G free after cleanup (then-observed `df` values); 7.4 G free at the closeout check on 2026-12-19 (`df -h /workspace`) |
| Python | 3.12.3 in `Wan2.2/.venv` |
| ML packages (during the runs) | diffusers 0.39.0, transformers 4.51.3, accelerate 1.16.0, safetensors 0.8.0, tokenizers 0.21.4, huggingface-hub 0.36.2, numpy 1.26.4, scipy 1.15.3, librosa 0.11.0, pyarrow 20.0.0, opencv-python-headless 4.11.0.86, `gguf` (installed), `flash_attn` NOT installed. After cleanup: `gguf` and the ComfyUI packages are gone, and `opencv-python 4.11.0.86` is back. On 2026-12-19 the setup was installed again on CPU and left installed: `gguf`, `sentencepiece`, `opencv-python-headless`, and the ComfyUI packages are present (`run_attempt_artifacts/venv_freeze_kept_installed.txt`, 190 packages) |
| Runner used | ComfyUI 0.49.0 (cloned at workspace root `ComfyUI/` for the attempt; removed after the 2026-12-18 cleanup; installed again and kept on 2026-12-19) + ComfyUI-GGUF custom node (city96) |

## Model files (unchanged and verified intact)

Location: `Wan2.2/Wan2.2-TI2V-5B-GGUF/` (11.60 GB total)

| File | Bytes | Verification |
|---|---|---|
| `diffusion_models/Wan2.2-TI2V-5B-Q4_K_M.gguf` | 3,433,116,000 | size + sha256 OK |
| `text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors` | 6,735,906,897 | size + sha256 OK |
| `vae/wan2.2_vae.safetensors` | 1,409,400,960 | size + sha256 OK |
| `tokenizer/spiece.model` | 4,548,313 | size + sha256 OK |
| `tokenizer/tokenizer.json` | 16,853,013 | size + sha256 OK |
| `tokenizer/tokenizer_config.json` | 6,841 | size + valid JSON OK (no hash published) |
| `tokenizer/special_tokens_map.json` | 6,623 | size + valid JSON OK (no hash published) |

Re-verified on 2026-12-18 by running `python3 Wan2.2/download_ti2v5b_gguf.py` against the files already on disk: exit 0, all 7 files present with the listed sizes, and all 5 published SHA-256 hashes matched. No weight file was modified (only `manifest.json` was rewritten with identical content). `manifest.json` lists all 7 files. The downloader also has a `--check` flag that verifies the files only: it downloads nothing, writes no `manifest.json`, and exits 1 on a missing file or hash mismatch. Re-verified again at closeout on 2026-12-19 with `python3 Wan2.2/download_ti2v5b_gguf.py --check`: exit 0, 7 files, 11.60 GB, 5 SHA-256 OK, 2 size OK, 24 s, no file changed, no `manifest.json` write (`run_attempt_artifacts/weights_check.txt`, rewritten with that run).

Structure check (same day, saved in `run_attempt_artifacts/weights_structure.txt`):
- The GGUF file starts with the magic bytes `GGUF`, version 3, 825 tensors, 3 metadata entries: `general.architecture = wan`, `general.quantization_version = 2`, `general.file_type = 15`. `patch_embedding.weight` has shape `(2, 2, 1, 48, 3072)`.
- Both safetensors files have valid JSON headers with 412 and 196 entries, and their sizes and SHA-256 match the table.
- The two size-only files are **not** GGUF files. They are tokenizer JSON files (`tokenizer_config.json`: 6,841 bytes, 11 keys; `special_tokens_map.json`: 6,623 bytes, 5 keys). Both parse with `json.load`; their first bytes are `{\n  "additional_`, not `GGUF`.

## Attempt 1 — repo `generate.py` (fails: no CUDA driver)

Command (in `Wan2.2/` with `.venv` active):

```sh
python generate.py --task ti2v-5B --size 704*1280 \
  --ckpt_dir ./Wan2.2-TI2V-5B-GGUF --offload_model True \
  --convert_model_dtype --t5_cpu --prompt "cats boxing"
```

Observed output (saved in `Wan2.2/run_attempt_repo.log`, local only — not in git, see "Artifacts kept"):

```
File "wan/modules/t5.py", line 478, in T5EncoderModel
    device=torch.cuda.current_device(),
RuntimeError: Found no NVIDIA driver on your system.
```

Reason: `wan/modules/t5.py` hard-codes `torch.cuda.current_device()` at class definition time. Also, this script expects the original `.pth` file names, not ComfyUI GGUF names.

## Attempt 2 — CPU path through ComfyUI + ComfyUI-GGUF (succeeds)

Setup commands (workspace root `/workspace/chats/406f182b391d0911ba0eb80b`):

```sh
git clone --depth 1 https://github.com/comfyanonymous/ComfyUI.git
git clone --depth 1 https://github.com/city96/ComfyUI-GGUF.git ComfyUI/custom_nodes/ComfyUI-GGUF
source Wan2.2/.venv/bin/activate
pip uninstall -y opencv-python
pip install opencv-python-headless gguf
pip install -r ComfyUI/requirements.txt
# symlink the downloaded weights into ComfyUI model folders
ln -sf "$PWD/Wan2.2/Wan2.2-TI2V-5B-GGUF/diffusion_models/Wan2.2-TI2V-5B-Q4_K_M.gguf" ComfyUI/models/diffusion_models/
ln -sf "$PWD/Wan2.2/Wan2.2-TI2V-5B-GGUF/text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors" ComfyUI/models/text_encoders/
ln -sf "$PWD/Wan2.2/Wan2.2-TI2V-5B-GGUF/vae/wan2.2_vae.safetensors" ComfyUI/models/vae/
cd ComfyUI && python main.py --cpu --listen 127.0.0.1 --port 8188
```

Environment obstacles found and fixed:
1. `import cv2` failed (`libGL.so.1: cannot open shared object file`). Fixed by replacing `opencv-python` with `opencv-python-headless`.
2. ComfyUI requirements upgraded numpy/transformers/huggingface-hub and broke the earlier pin. Fixed back to `numpy==1.26.4`, `transformers==4.51.3`, `huggingface-hub<2`, `tokenizers<0.22`, `opencv-python-headless==4.11.0.86`, plus scipy 1.15.3 / librosa 0.11.0 / pyarrow 20.0.0. ComfyUI still boots (`http=200`) and run 2 below succeeded under these versions.
3. During the attempt, the remaining `pip check` note was: optional `kernels 0.19.3` wants `huggingface-hub>=1.32.0` (not used on CPU). Everything else resolved. (`kernels` was removed in cleanup.)

Workflow submitted to `POST http://127.0.0.1:8188/prompt` (script saved at `Wan2.2/run_attempt_artifacts/submit_wan.py`):

`UnetLoaderGGUF` (Q4_K_M) → `ModelSamplingSD3` (shift 5.0) → `KSampler` (euler/simple, steps=2, cfg=1.0, seed=42) → `VAEDecode` → `SaveImage`
Text: `CLIPLoader` (`umt5_xxl_fp8_e4m3fn_scaled.safetensors`, type `wan`, device `cpu`) → `CLIPTextEncode` ("A red ball bouncing on a table", negative "")
Latent: `Wan22ImageToVideoLatent` 256×160, length 5, batch 1.

### Run 1 (before re-pinning packages)

- Status: `success`, `completed: True`
- ComfyUI log: `Prompt executed in 137.32 seconds`
- Text encoder: `Requested to load WanTEModel`, `loaded completely; 6419.48 MB loaded, full load: True`, `CLIP/text encoder model load device: cpu, offload device: cpu, current: cpu, dtype: torch.float16`
- Diffusion model: `gguf qtypes: F16 (524), Q4_K (210), Q6_K (90), F32 (1)`, `loaded completely; 3358.02 MB loaded, full load: True`
- Sampling: `100%|██████████| 2/2 [00:48<00:00, 24.41s/it]` (about 24.4 s per denoise step)
- VAE: `Requested to load WanVAE`, `loaded completely; 2688.17 MB loaded, full load: True`
- Memory: ComfyUI process RSS peaked at 10.65 GB (live `ps` sample during the run; it is not in the saved `comfy.log` and `comfy_run.log`, which are local only). A separate `free` sample showed ~8.4 GiB available, but it was taken at a different moment than the RSS peak, so the two numbers do not describe one snapshot and should not be added.
- Output: `ComfyUI/output/wan_attempt/tiny_00001_.png` … `tiny_00005_.png`, each 256×160 RGB

### Run 2 (after re-pinning to numpy 1.26.4 / transformers 4.51.3)

- Status: `success`, `completed: True`
- ComfyUI log: `Prompt executed in 118.06 seconds`
- Output: `ComfyUI/output/wan_attempt/tiny_00006_.png` … `tiny_00010_.png`
- A sample frame is saved at `Wan2.2/run_attempt_artifacts/sample_frame_final_env.png`. It is blurry colour content, as expected from 2 steps at 256×160.

## Run 3 — larger CPU test (320×192, 9 frames, 4 steps)

Same ComfyUI CPU setup and same workflow as run 2, only the size changed (script saved at `Wan2.2/run_attempt_artifacts/submit_wan_big.py`, log at `run_attempt_artifacts/comfy3.log`).

- Status: `success`, `completed: True`
- ComfyUI log: `Prompt executed in 173.96 seconds`
- Sampling: `100%|██████████| 4/4 [01:23<00:00, 20.92s/it]` (about 20.9 s per step, 83.7 s for 4 steps)
- Memory: ComfyUI process RSS peaked at 11.31 GB (live `ps` sample from that run session, not in `comfy3.log`, which is local only). A separate `free` sample showed 8.2–9.4 GiB available, but it was taken at a different moment than the RSS peak, so the two numbers do not describe one snapshot and should not be added.
- Output: `ComfyUI/output/wan_attempt/medium_00001_.png` … `medium_00009_.png`, each 320×192 RGB
- Sample frame: `Wan2.2/run_attempt_artifacts/sample_frame_medium_320x192.png`

### Scaling seen on this machine

| Test | Size | Frames | Steps | Total time | Time per step | Peak RSS |
|---|---|---|---|---|---|---|
| Tiny (run 2) | 256×160 | 5 | 2 | 118.06 s | 19.8 s | not recorded |
| Medium (run 3) | 320×192 | 9 | 4 | 173.96 s | 20.9 s | 11.31 GB |

Notes:
- Total time grows mostly with the number of steps. About 78–90 s of each run is fixed cost: the prompt total minus the sampling bar in the log (88.5 s in run 1, 78.4 s in run 2, 90.3 s in run 3). This covers loading and running the text encoder and the VAE decode.
- The medium test has 2.25× more latent tokens than the tiny test (1.5× pixels × 1.5× latent frames), yet the time per step barely changed (19.8 s → 20.9 s). On 4 CPU cores the per-step time is dominated by fixed overhead, not by token count, at these small sizes.
- Peak memory rose only 0.66 GB (10.65 GB in run 1 → 11.31 GB in run 3; both from live `ps` samples, not saved in the ComfyUI logs). Run 2 peak RSS was not recorded. Memory is mostly the three loaded models (text encoder 6.4 GB, GGUF model 3.4 GB, VAE 2.7 GB), not the video size.

## CPU performance measurements (2026-12-18)

These runs use a ComfyUI CPU server on this VM (4 vCPU, 15 GiB RAM), same workflow as the script, cfg 1.0 (one pass per step), seed 42, prompt "A red ball bouncing on a table". The first four rows shared one server, so the models stayed loaded ("warm"). The 768×480 row ran on a second server ("cold"). Step times come from the ComfyUI progress bar, prompt totals from the log line `Prompt executed in ... seconds`, and peak RSS from the server `VmHWM` (reset before each run).

| Size | Frames | Steps | Latent tokens | Time per step | Prompt total | Peak RSS |
|---|---|---|---|---|---|---|
| 256×160 | 5 | 1 | 80 | 62.7 s (cold first step) | 221.05 s (cold) | 11.2 GiB |
| 256×160 | 5 | 3 | 80 | 31.2 s average (93.7 s for 3 steps) | 109.57 s (warm) | 11.2 GiB |
| 256×160 | 9 | 1 | 120 | 28.6 s | 55.50 s (warm) | 10.0 GiB |
| 512×320 | 5 | 1 | 320 | 41.5 s | 97.87 s (warm) | 11.9 GiB |
| 768×480 | 5 | 1 | 720 | 87.8 s (68.7 s in a stopped try, see below) | 344.46 s (cold) | 12.0 GiB |

Latent tokens are DiT patch tokens per step, computed from the model file: `patch_embedding.weight` has shape `(2, 2, 1, 48, 3072)` (patch 2×2 in space, 1 in time, 16×16 spatial and 4× time VAE compression), so tokens = (width/32) × (height/32) × ((frames−1)/4+1). Example: 256×160, 5 frames → 8 × 5 × 2 = 80.

Each prompt total is explained by its step time(s) plus load and fixed cost:
- **256×160, 5 frames, 1 step (cold):** 142.4 s load (inferred) + 62.7 s step (measured) + 15.9 s fixed cost (measured in the next row) = 221.0 s, which matches 221.05 s.
- **256×160, 5 frames, 3 steps (warm):** 93.7 s sampling (3 steps, 31.2 s average; the bar shows running averages 33.6, 31.6, 30.8 s/it) + 15.9 s fixed cost (text encode, VAE decode, save; measured as 109.57 − 93.66) = 109.57 s.
- **256×160, 9 frames, 1 step (warm):** 28.6 s step + 26.9 s fixed cost (9 frames to decode; measured as 55.50 − 28.59) = 55.50 s.
- **512×320, 5 frames, 1 step (warm):** 41.5 s step + 56.4 s fixed cost (measured as 97.87 − 41.47) = 97.87 s.
- **768×480, 5 frames, 1 step (cold):** 142.4 s load (inferred, same as the 256×160 cold row) + 87.8 s step (measured) + 114.3 s fixed cost (inferred as the remainder; the 768×480 decode was not timed on its own) = 344.5 s, which matches 344.46 s. The 68.7 s step came from a first try on the warm server that the 5-minute command limit stopped during VAE decode, so that try has no prompt total and no peak RSS. The 12.0 GiB peak is from the completed 87.8 s run.

Notes:
- **Measured vs inferred:** all step times, prompt totals, peaks, and the 15.9 / 26.9 / 56.4 s fixed costs are measured. The 142.4 s cold load is inferred (221.05 − 62.72 − 15.9), not timed on its own. The 114.3 s 768×480 decode is inferred as a remainder.
- **Saved evidence:** the surviving raw output is in `run_attempt_artifacts/bench_measurements.txt` (the 9-frame `Prompt executed in 55.50 seconds` line; the 768×480 first try `68.66s/it`, the completed run `87.78s/it`, `Prompt executed in 344.46 seconds`, and `VmHWM: 12528656 kB`) and `run_attempt_artifacts/bench_server_768x480.txt` (the server log with `87.78s/it`, `Prompt executed in 344.46 seconds`, and the model load lines). The server log for the first four rows (except the 9-frame total line above) was deleted with ComfyUI in cleanup. The 256×160 1-step, 256×160 3-step and 512×320 values and the peaks of the first four rows come from the measurement output recorded in this session and cannot be re-checked from disk now.
- **Time grows linearly with steps once the models are loaded:** about 31 s per step at 256×160 and 5 frames, plus about 16 s fixed cost per prompt.
- **Time grows slower than size at these small sizes:** compared with the warm 31 s step at 256×160 and 5 frames, 9 frames (1.5× tokens) took 28.6 s (no real change), 512×320 (4× tokens) took 41.5 s (1.33×), and 768×480 (9× tokens) took 68.7 s and 87.8 s (2.2× and 2.8×).
- **Step time varies on this shared VM:** 256×160 5-frame steps measured 19.8–33.6 s across sessions (24.4 s in run 1, 19.8 s in run 2, about 31 s warm in the table), and 768×480 measured 68.7 and 87.8 s on two tries.
- **Not measured:** sizes above 768×480, the README settings (1280×704, 121 frames, 50 steps), more than 3 steps in one prompt, cfg above 1.0, GPU times, and memory above 768×480. The script default is cfg 5.0 (see `--help`), which runs two passes per step; expect about twice the time per step (not measured here).

### Rerun the five benchmark rows

`Wan2.2/bench_cpu.py` reruns the five settings in the table above and saves the raw ComfyUI server log for each run in `run_attempt_artifacts/bench_cpu_<n>_<label>.txt`.

First set up the environment once (for example a tiny CPU run), then run the benchmark:

```sh
bash Wan2.2/run_gguf_comfyui.sh --cpu --width 256 --height 160 --length 5 --steps 1
python3 Wan2.2/bench_cpu.py
```

Options: `--port` (default 8188), `--timeout` (seconds per job, default 3600), `--poll` (seconds between `/history` polls, default 5), `--dry-run` (print the five settings only).

What it does:
- Runs `fix_decord_metadata.py` with the venv python (no output when decord is absent or already fixed).
- Checks that the venv, ComfyUI, ComfyUI-GGUF, and the three weight links exist. If not, it stops and names what is missing.
- Starts its own ComfyUI CPU server for row 1 (cold) and keeps it for rows 2–4 (warm). It stops that server and starts a second one for row 5 (cold).
- Builds each workflow with the shared builder `bash run_gguf_comfyui.sh --emit-workflow PREFIX --width ... --height ... --length ... --steps ... --cfg 1.0 --shift 5.0 --seed 42`, so each row uses the same prompt, cfg 1.0, shift 5.0, and seed 42 as the table.
- Resets the server `VmHWM` before each job (`/proc/<pid>/clear_refs`), POSTs to `/prompt`, and polls `/history/<id>`.
- After each job, copies the new part of the server log to `bench_cpu_<n>_<label>.txt`: cold logs include the model load lines, and each warm log holds only its own run. It prints wall time, `VmHWM`, and the `Prompt executed in ...` line for each row, and stops the server at the end.

The five prompts took about 14 minutes in total before, plus two server startups, so expect about 20 minutes on this VM. The jobs write their output PNGs under `ComfyUI/output/bench/` (not in git).

### Rerun result (2026-12-19)

The five rows were run for real on this VM with `python3 Wan2.2/bench_cpu.py --port 8188` after a fresh `run_gguf_comfyui.sh --cpu` setup. All five rows finished and the script exited 0. The script's output is saved in `run_attempt_artifacts/bench_cpu_run_20261219.txt`, and the raw server log for each row is saved in `run_attempt_artifacts/bench_cpu_<n>_<label>.txt`. Cold logs (rows 1 and 5) include the model load lines (text encoder 6419.48 MB, DiT 3358.02 MB, VAE 2688.17 MB); warm logs (rows 2–4) hold only their own run.

| Row | Size | Frames | Steps | Server | Time per step (bar) | Prompt total | Wall time | VmHWM |
|---|---|---|---|---|---|---|---|---|
| 1 | 256×160 | 5 | 1 | cold | 40.2 s | 156.12 s | 160.9 s | 12,491,740 kB |
| 2 | 256×160 | 5 | 3 | warm | 28.5 s average (85.6 s for 3 steps) | 98.98 s | 100.1 s | 12,481,736 kB |
| 3 | 256×160 | 9 | 1 | warm | 28.9 s | 51.79 s | 55.0 s | 12,500,052 kB |
| 4 | 512×320 | 5 | 1 | warm | 37.6 s | 88.48 s | 90.0 s | 12,480,432 kB |
| 5 | 768×480 | 5 | 1 | cold | 81.3 s | 314.57 s | 315.3 s | 12,532,224 kB |

The prompt totals and step bars come from each saved log; `VmHWM` and wall time come from the saved script output. These numbers differ from the 2026-12-18 table above because this shared VM's speed changed between runs (step time on the same settings ranged from 19.8 to 33.6 s before, and rows 1–5 here took 28.9 to 81.3 s per step). Both sets are real measurements: the table above keeps the original run, and the raw logs for this rerun are on disk. Earlier `bench_cpu.py` was also tested with `--dry-run` and a stub ComfyUI server.

## Run 4 — one-command script test (`run_gguf_comfyui.sh`)

Command (from the workspace root, CPU mode):

```sh
bash Wan2.2/run_gguf_comfyui.sh --cpu --width 256 --height 160 --length 5 --steps 2 \
  --prompt "A red ball bouncing on a table"
```

The script did the whole path: cloned ComfyUI and ComfyUI-GGUF, installed packages, pinned numpy 1.26.4 / transformers 4.51.3 / opencv-python-headless 4.11.0.86, linked the weights, started ComfyUI with `--cpu`, submitted the workflow, and stopped the server.

### First test (found a script bug)

- Setup took about 45 s. ComfyUI log: `Prompt executed in 119.21 seconds`. (Setup and prompt times come from the run session; the ComfyUI server log was deleted in cleanup and is not among the saved artifacts.)
- ComfyUI reported `STATUS: success`, `OUTPUTS: 5 frames`, and listed 5 output PNGs (the frame folder was later removed with ComfyUI).
- But the script exited with code 2 after generation and did not print its `Done` line (exit code seen in the terminal; the saved log ends at `OUTPUTS: 5 frames` with no `Done` line). Cause: it treated the output filename prefix (`wan_run/run_<timestamp>`) as a folder, so the frame count failed under `set -e`.
- Fix: count frames with `find` in `ComfyUI/output/wan_run` using the `run_<timestamp>_*.png` pattern. Log: `run_attempt_artifacts/script_test_first_run.txt`.

### Re-test after the fix

- Environment already set up, so setup was skipped. ComfyUI log: `Prompt executed in 146.91 seconds` (from that session's server log, deleted in cleanup; the saved `script_test_final_run.txt` has the status and frame lines below).
- Script exit code: 0 (the saved log shows the normal end of the script with no error). Output lines:
  ```
  STATUS: success
  OUTPUTS: 5 frames
  [wan-run] Done. 5 frames in .../ComfyUI/output/wan_run (files run_20261218_111249_*.png)
  [wan-run] ffmpeg not found (or single frame). Frames are in .../ComfyUI/output/wan_run (files run_20261218_111249_*.png)
  ```
- The server stopped automatically after the run. Log: `run_attempt_artifacts/script_test_final_run.txt`.
- `ffmpeg` is not on PATH here, so no MP4 was made at that time. The 5 frames were in `ComfyUI/output/wan_run/`; that folder was removed with ComfyUI in cleanup (sample frames from runs 1–3 are kept in `run_attempt_artifacts/`). The script now falls back to the `imageio-ffmpeg` package in the venv, so a new run does make an MP4 without `ffmpeg` on PATH (see "MP4 without ffmpeg on PATH" below).

After this test, ComfyUI and the 37 packages it added were removed again, and `opencv-python 4.11.0.86` was restored.

### MP4 without ffmpeg on PATH (script change)

`ffmpeg` is not installed on this machine. To make the script produce an MP4 anyway:

- Setup now installs `imageio-ffmpeg` (`pip install -q ... imageio-ffmpeg`). That package ships a static `ffmpeg` binary.
- The MP4 step looks for `ffmpeg` on PATH first. If it is missing, it asks the venv: `python -c "import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())"`, and runs that binary with the same arguments as before (`-framerate 24 -pattern_type glob -i "$OUT_DIR/${RUN_BASE}_*.png" -c:v libx264 -pix_fmt yuv420p -crf 18`).
- The output file is the same: `Wan2.2/wan2.2_ti2v_5b_run_<timestamp>.mp4`.
- If the conversion fails, the script now prints a message and keeps the frames, instead of exiting with an error.
- `--check` now also checks the `imageio_ffmpeg` package. It no longer checks `diffusers` or `accelerate`, because setup does not install them.

Tested without a full generation: I made a temporary venv with only `imageio-ffmpeg`, copied one sample frame from `run_attempt_artifacts/` 5 times as `run_20261218_111249_*.png`, and ran the MP4 block from the script with `VENV` pointing at that venv. Result: `no ffmpeg on PATH`, `FFMPEG` resolved to the bundled binary, and a playable 5-frame MP4 (256×160, H.264) was written (temporary test before Run 5; no log of it was kept). Run 5 below then tested the whole script end to end.

## Run 5 — full run from a fresh venv with MP4 fallback (final test)

After a VM restore removed `Wan2.2/.venv` (the weights stayed on disk), I ran the script again from the workspace root, with `ffmpeg` absent from PATH:

```sh
command -v ffmpeg   # nothing printed: ffmpeg is not on PATH
bash Wan2.2/run_gguf_comfyui.sh --cpu --width 256 --height 160 --length 5 --steps 2 \
  --prompt "A red ball bouncing on a table"
```

- Log: `Wan2.2/run_attempt_artifacts/full_run_with_mp4.txt` (includes `SCRIPT_EXIT=0`).
- Setup (rebuild venv, install torch/ComfyUI packages, install `imageio-ffmpeg 0.8.2`, clone ComfyUI + ComfyUI-GGUF, link weights): about 6.5 minutes (wall-clock observation, not in the saved log). One pip note: optional `kernels 0.19.3` wants `huggingface-hub>=1.32.0` (not used on CPU).
- ComfyUI started with `--cpu` on port 8188, then `Prompt executed in 179.55 seconds` (256×160, 5 frames, 2 steps, prompt "A red ball bouncing on a table"). The 179.55 s line is from the ComfyUI server log, which was deleted in cleanup; `full_run_with_mp4.txt` shows polls up to `waiting 170s ...` and then `STATUS: success`.
- Script output: `STATUS: success`, `OUTPUTS: 5 frames`, `Done. 5 frames in .../ComfyUI/output/wan_run (files run_20261218_161506_*.png)`, `Video: .../Wan2.2/wan2.2_ti2v_5b_run_20261218_161506.mp4`.
- Script exit code: **0**. The server stopped automatically. Total time from start to exit: about 10 minutes (wall-clock observation, not in the saved log).
- **The fallback made the MP4.** `ffmpeg` was not on PATH; the MP4 step used the binary from `imageio_ffmpeg.get_ffmpeg_exe()` in the venv.
- MP4 check with `imageio_ffmpeg`: file `Wan2.2/wan2.2_ti2v_5b_run_20261218_161506.mp4`, 5,575 bytes, codec `h264`, size 256×160, 24 fps, 5 frames, 0.21 s, sha256 `fec00566432f1d4f6bd935e6f80d1ac6dd9140bf268561831ccc64776ab7fd88`. The frame reader opened it without errors, so the file is playable. Re-checked on 2026-12-18: same SHA-256, 5,575 bytes, H.264 High 256×160 24 fps 5 frames 0.21 s, ffmpeg decodes it with exit 0, decord reads 5 different frames (`run_attempt_artifacts/mp4_check.txt`).
- The 5 PNG frames were in `ComfyUI/output/wan_run/` and were removed with ComfyUI in the final cleanup. The MP4 is kept at `Wan2.2/wan2.2_ti2v_5b_run_20261218_161506.mp4`.

## Final verdict

**YES — Wan 2.2 can run in Freebuff on this VM, but only as a small CPU smoke test with the GGUF + ComfyUI path.**

Evidence:
- Hardware: 4 vCPU (AMD Ryzen 7 3800X), 15 GiB RAM, no GPU, no NVIDIA driver, 32 GB disk. `torch.cuda.is_available()` is `False`.
- The repo's own `generate.py` fails at import with `RuntimeError: Found no NVIDIA driver on your system`.
- The GGUF model set (11.60 GB, verified) runs through ComfyUI + ComfyUI-GGUF on CPU: runs 1–5 all returned `STATUS: success`.
- One command does the whole path: setup, generation, MP4 export, and server shutdown. Run 5: exit 0, 5 frames, 179.55 s prompt, H.264 MP4 written without `ffmpeg` on PATH, about 10 minutes total.
- Limits: realistic sizes are not practical here. README settings for TI2V-5B (1280×704, 121 frames, 50 steps) are about 341× the latent tokens of the 256×160 5-frame test. I did not measure the full size. The measured step time grows slower than token count at small sizes (see "CPU performance measurements"): 9× tokens took 69–88 s per step, so 341× tokens will take much more than that and 50 steps at cfg 5.0 (two passes per step) will take hours. Memory at full size will also exceed 15 GiB RAM (peak RSS was 10.0–12.0 GiB up to 768×480). For normal use, use a 24 GB+ NVIDIA GPU machine.

## Why it is only a smoke test

README settings for TI2V-5B are 1280×704, 121 frames, 50 steps, guide scale 5.0 (two forward passes per step). Compared with the test (256×160, 5 frames):

- spatial tokens: (1280×704) / (256×160) = 22×
- latent time steps: (121−1)/4+1 = 31 vs (5−1)/4+1 = 2 → 15.5×
- per-step cost: the full size is 341× the latent tokens of the test. This is not a linear scale: the measured 9× tokens case (768×480) took 69–88 s per step, 2.4–3.1× the 1-step 256×160 time. I did not measure 341× tokens; a linear turn of 341 × 30 s gives about 2.8 hours per step, and the true value could be lower, but even so 50 steps at cfg 5.0 (two passes per step) would take many hours
- memory at full size will also exceed 15 GiB RAM (measured peak RSS was 10.0–12.0 GiB up to 768×480; not measured at 1280×704)

So a real 720p video is not practical on this CPU-only 15 GiB machine, though the model does load and generate on it.

## Minimal requirements for normal use

- **NVIDIA GPU with a driver** (no GPU present here). TI2V-5B official README: ≥24 GB VRAM (e.g. RTX 4090) for 720p; A14B models: ≥80 GB VRAM or 8 GPUs with FSDP + Ulysses.
- For the repo's `generate.py` path: CUDA toolkit to build `flash_attn`, and the official 34.2 GB `Wan-AI/Wan2.2-TI2V-5B` weights.
- For this GGUF path: the files already downloaded here (11.60 GB) plus ComfyUI, ComfyUI-GGUF, and an NVIDIA GPU.

## Reproduce this attempt

On 2026-12-19 the setup was installed again in CPU mode and left installed: `ComfyUI/` (with `ComfyUI-GGUF`), the setup packages in `Wan2.2/.venv`, the setup marker, and the three weight links (`run_attempt_artifacts/venv_freeze_kept_installed.txt`, 190 packages). In this kept state `bash run_gguf_comfyui.sh --check --cpu` and `bash run_gguf_comfyui.sh --self-test --cpu` both exit 0 and print `CHECK PASSED` (`run_attempt_artifacts/check_kept_installed_cpu.txt`). `pip check` prints `No broken requirements found.` No server is left running. The one-command script sets up ComfyUI and the packages if they are missing, runs the tiny workflow, prints the frame folder, makes an MP4, and stops the server:

```sh
# from the workspace root (from the fork root, use `bash run_gguf_comfyui.sh ...`);
# setup takes about 6.5 minutes from a fresh venv (Run 5)
bash Wan2.2/run_gguf_comfyui.sh --cpu --width 256 --height 160 --length 5 --steps 2 \
  --prompt "A red ball bouncing on a table"
# output frames: ComfyUI/output/wan_run/run_<timestamp>_*.png
```

Tested here: the first run did setup in about 45 s and executed the prompt in 119.21 s. A later re-run with the environment already set up executed the prompt in 146.91 s. Both wrote 5 frames, stopped the server automatically, and exited 0. At that time the script had no MP4 fallback. Run 5 then ran the same command from a fresh venv with `ffmpeg` off PATH and wrote an H.264 MP4 through `imageio-ffmpeg` (exit 0).

To run the artefact script (`Wan2.2/run_attempt_artifacts/submit_wan.py`) by hand, first set up ComfyUI with steps 3–6 of `RUN_ON_GPU.md` (add `--cpu` to `python main.py`), then run it with the server at `127.0.0.1:8188`.

### Cleanup script (`cleanup_setup.sh`)

On 2026-12-19 I added `Wan2.2/cleanup_setup.sh`. It removes the ComfyUI folder at the workspace root (only if it has `.git` or `main.py`), the setup marker `.venv/.wan_comfyui_ready`, and `comfyui_server.log`. It uninstalls the packages in `.venv` that are not in `run_attempt_artifacts/venv_freeze_current.txt` (36 packages; `pip`, `setuptools`, and `wheel` are never removed), reinstalls `opencv-python==4.11.0.86`, runs `fix_decord_metadata.py`, then runs `pip check` and checks the venv against that baseline. It refuses to run if ComfyUI answers on port 8188, asks for confirmation unless `--yes` is given, and supports `--dry-run`. It keeps the weights, `.venv`, and generated MP4 files. Checked on 2026-12-19: `--dry-run` exited 0 and changed nothing (36 packages listed); `--yes` removed ComfyUI and the 36 packages, restored `opencv-python==4.11.0.86`, printed `pip check: No broken requirements found.` and `OK   venv: 153 packages match the baseline ...` (153 = the 154 baseline lines minus `pip`, which is ignored on both sides), and exited 0; then `run_gguf_comfyui.sh --check --cpu` reported the removed setup as FAIL as expected, and `download_ti2v5b_gguf.py --check` still passed; finally `run_gguf_comfyui.sh --setup-only --cpu --force-setup` reinstalled the kept CPU setup and the flagless `run_gguf_comfyui.sh --check` exited 0 with `CHECK PASSED`. Saved output: `run_attempt_artifacts/cleanup_check.txt`.

### Install only (`--setup-only`)

On 2026-12-19 `run_gguf_comfyui.sh` gained `--setup-only`. It does the same setup as a normal run (download weights if missing, create the venv if missing, fix the decord metadata, install the packages and ComfyUI + ComfyUI-GGUF, link the three weight files), then prints `Setup only: ...` and exits 0 before the mode pick, the server start, the image copy, and the generation. It starts no server and makes no output. Checked on 2026-12-19 on the kept CPU install: `bash run_gguf_comfyui.sh --setup-only --cpu` on the existing install exited 0 and printed `Environment already set up`; `bash run_gguf_comfyui.sh --setup-only --cpu --force-setup` ran the real install path (`Installing Python packages and ComfyUI`, `Setup done.`) and exited 0; the flagless `bash run_gguf_comfyui.sh --check` and `--self-test` then exited 0 with `CHECK PASSED`; `pip check` prints `No broken requirements found.`; no server was running and `ComfyUI/input/` was unchanged. Saved output: `run_attempt_artifacts/setup_only_check.txt`.

### Start from an image (`--image PATH`, TI2V)

On 2026-12-19 `run_gguf_comfyui.sh` gained `--image PATH` so the workflow can start from an image (TI2V) instead of text only. Workflow change: when `--image` is given, the workflow adds node `11` (`class_type: LoadImage`, `inputs.image` = the file name inside `ComfyUI/input/`) and sets `start_image` on node `6` (`Wan22ImageToVideoLatent`) to `["11", 0]`. Without `--image`, the workflow is unchanged (10 nodes, no `LoadImage`, no `start_image`). At run time the script checks the file (exists, readable, not empty, image file type from its extension), copies it to `ComfyUI/input/<name>`, and logs `Image: ... -> ...` and `Start image: <name> (TI2V)`. In `--check` and `--self-test` the script only validates: it does not copy the file and does not start a server. `--self-test --image PATH` also checks that the workflow has one `LoadImage` node with the right file name and that `start_image` links to it. `LoadImage` is a built-in ComfyUI node (`nodes.py`) and its output `IMAGE` (index 0) feeds `start_image`; the latent node upscales that image to `--width` x `--height` and encodes it with the Wan2.2 VAE. Checked on 2026-12-19 with a test PNG copied from `ComfyUI/input/example.png`: `--emit-workflow` gave 11 nodes with `start_image: ["11", 0]` and `LoadImage` node 11, and without `--image` the same 10 nodes as before; `--check --image` and `--self-test --image` exited 0 with `CHECK PASSED` and 11 nodes validated; a missing file failed `--check` with `FAIL image: ...` (exit 1); a non-image `.txt` file failed `--self-test` with `FAIL image: ...` (exit 1); flagless `--check` and `--self-test` still exit 0; `ComfyUI/input/` was unchanged and no server started. Saved output: `run_attempt_artifacts/check_image_selftest.txt`. A real image-to-video generation was then run on CPU on 2026-12-19: `bash run_gguf_comfyui.sh --cpu --image /tmp/ti2v_real_test.png --width 256 --height 160 --length 5 --steps 1 --prompt "A red ball bouncing on a table"` (start image copied from `ComfyUI/input/example.png`). The script logged `Image: /tmp/ti2v_real_test.png -> ComfyUI/input/ti2v_real_test.png` and `Start image: ti2v_real_test.png (TI2V)`, the job ended with `STATUS: success` and `OUTPUTS: 5 frames`, the script exited 0, and it wrote 5 frames in `ComfyUI/output/wan_run/run_20261219_030451_*.png` and the MP4 `Wan2.2/wan2.2_ti2v_5b_run_20261219_030451.mp4` (8,859 bytes, sha256 `065054e77eb09035b0cd2f5cb1369d837e3251262313ae07f556bfe904a7ba34`; `decord` reads 5 frames of 160×256×3). ComfyUI logged a 44.93 s step and `Prompt executed in 186.36 seconds`. The copied test image was then removed from `ComfyUI/input/`, the server stopped, and the run log was saved as `run_attempt_artifacts/image_run_20261219.txt`.

### Size from the image (`--image` without `--width`/`--height`)

On 2026-12-19 `run_gguf_comfyui.sh` changed so that `--image` without `--width` and/or `--height` no longer uses the 1280×704 default for that side. Instead it reads the image's own pixel size and rounds that side to the nearest multiple of 32, with a minimum of 32. The image size is read with the Python standard library (`image_size`): PNG, JPEG, GIF, BMP, and WebP are supported, and the file content is checked, not only the file extension. A side given with `--width` or `--height` is kept, and only the other side comes from the image. If the image size cannot be read, the script exits 1 with a message on stderr (in `--emit-workflow` stdout stays pure JSON). The plain workflow without `--image` keeps 1280×704.

Checked on 2026-12-19 with real commands. `bash run_gguf_comfyui.sh --self-test --image examples/i2v_input.JPG` printed `OK   size: 832x1120 (image is 832x1104; rounded to multiples of 32)`, validated 11 nodes, and exited 0 with `CHECK PASSED` (1104 is halfway between 1088 and 1120, so it rounds up). `--self-test --image /tmp/size_100x50.png` printed `OK   size: 96x64` and passed. `--emit-workflow` with temp PNGs gave 100×50 → 96×64, 1×1 → 32×32, 16×16 → 32×32, all with 11 nodes. `--emit-workflow --image examples/i2v_input.JPG` gave 832×1120 and `--width 512` gave 512×1120. Without `--image` the workflow stayed 1280×704 with 10 nodes. `--emit-workflow --image nope.png` exited 1 with empty stdout and `Cannot read image size: nope.png not found, not readable, or empty` on stderr. `--self-test --image nope.png` failed with `FAIL image: ...` (exit 1). `test_run_options.sh` passed again (7 of 7). No real generation was run with the derived size. Saved output: `run_attempt_artifacts/image_size_selftest.txt`.

### Prompt file and seed list (`--prompt-file`, `--seeds`)

On 2026-12-19 `run_gguf_comfyui.sh` gained `--prompt-file PATH` and `--seeds LIST` so several prompts and seeds can run in sequence with one command. `--prompt-file` reads one prompt per line. Blank lines and lines that start with `#` (with or without leading spaces) are skipped, and CRLF line endings are accepted. `--seeds 42,7,123` takes non-negative whole numbers separated by commas; spaces around commas are allowed. The run loop is prompt-major: prompt 1 with all seeds, then prompt 2 with all seeds. Each job in a batch gets its own file prefix `run_<time>_p<prompt>_n<seed index>_seed<seed>` in `ComfyUI/output/wan_run/` and its own MP4 `wan2.2_ti2v_5b_run_<time>_p<prompt>_n<seed index>_seed<seed>.mp4`, so frames from different runs do not mix and repeated seeds do not collide. A single prompt and single seed keeps the old prefix `run_<time>`. The server starts once for the whole batch, and the script stops with exit 1 if a run fails. The job code moved into a `run_one` function; single runs follow the same path as before.

In `--check` and `--self-test`, `--prompt-file` is checked for existence, read access, and at least one prompt, and `--seeds` is checked for valid numbers; failures print `FAIL prompt-file` or `FAIL seeds` and exit 1. `--self-test` builds the workflow with the first prompt and first seed and now also checks that the positive `CLIPTextEncode` text holds the selected prompt and that `KSampler.seed` holds the selected seed (this check runs for every self-test, and prints `OK   workflow: prompt and seed match the selected values (seed N)`). In `--emit-workflow`, the first prompt and first seed are used, and bad input exits 1 with a message on stderr and empty stdout.

Checked on 2026-12-19 without starting a server: `--check` and `--self-test` with no options still passed (seed 42, 10 nodes); `--check --prompt-file` on a test file with a CRLF comment line, a blank line, an indented comment, and a last line without a newline reported `OK   prompt-file: ... (2 prompt(s))` and `CHECK PASSED`; `--self-test --prompt-file ... --seeds "42, 7,123"` reported `OK   seeds: 3 seed(s): 42 7 123`, checked seed 42 in the workflow, and passed; `--self-test --image examples/i2v_input.JPG --prompt-file ... --seeds 7,9` passed with 11 nodes, size 832×1120, and seed 7; a missing prompt file, an empty/comment-only prompt file, and the seeds values `42,,7`, `-1`, `abc`, and `1,` each failed with exit 1 and the expected `FAIL` line. `--emit-workflow --prompt-file ... --seeds 7,9` gave 10 nodes, seed 7, and the first prompt as the positive text with an empty negative text. A real batch generation was later run on 2026-12-19 (see "Real batch run" below). Saved output: `run_attempt_artifacts/prompt_seeds_check.txt`.

### Real batch run on CPU (2026-12-19)

To prove the batch loop with a real server, I ran `bash run_gguf_comfyui.sh --cpu --prompt-file /tmp/batch_prompts.txt --seeds 42,7 --negative "blurry, low quality" --width 256 --height 160 --length 5 --steps 1` in the background. The prompt file had a `#` comment line and two prompts: `A red ball bounces on a wooden table.` and `A blue boat floats on a calm lake.` The run took about 7 minutes in total on this 4 vCPU VM. All 4 jobs ran in one server session and exited 0. The log shows `Batch: 2 prompt(s) x 2 seed(s) = 4 run(s)` and `Run 1 of 4` to `Run 4 of 4` in prompt-major order: prompt 1 with seed 42, prompt 1 with seed 7, prompt 2 with seed 42, prompt 2 with seed 7. Each job printed `STATUS: success`, `OUTPUTS: 5 frames`, `Done. 5 frames ...`, and its own `Video:` path. Four MP4 files were written (4,900 to 11,341 bytes each): `wan2.2_ti2v_5b_run_20261219_044727_p1_n1_seed42.mp4`, `..._p1_n2_seed7.mp4`, `..._p2_n1_seed42.mp4`, and `..._p2_n2_seed7.mp4`. The 20 frame files were separate per job (`ComfyUI/output/wan_run/run_20261219_044727_p1_n1_seed42_*.png` and so on), and the 20 frames were removed after the check; the four MP4s stay on disk (ignored by git). The server stopped by itself after job 4 (no server answered on port 8188, no `main.py --listen` process). Per-job logs were saved in `run_attempt_artifacts/run_logs/` (ignored by git): job 1 has 1,571 bytes with the 3 model load lines, and jobs 2–4 have 256 bytes each with no model load lines, so each log holds only its own job. The negative prompt was sent for every job (`Negative prompt: blurry, low quality`), and the frames are visibly different between jobs (4.9 KB to 11.3 KB MP4s). Saved console output: `run_attempt_artifacts/batch_run_20261219.txt`.

### End-to-end option test (`test_run_options.sh`)

On 2026-12-19 I added `Wan2.2/test_run_options.sh`. It runs `run_gguf_comfyui.sh --check`, `--self-test`, `--emit-workflow` plain, `--emit-workflow --image examples/i2v_input.JPG`, `--emit-workflow` with `--prompt-file`/`--seeds`/`--negative`, `--self-test` with a prompt file/seeds/negative, `--dry-run` with a 2×2 batch plan, two bad-input cases (`--seeds 1,x` and a missing prompt file), `--setup-only`, and `cleanup_setup.sh --dry-run` with the default port and with `--port 8199`. It checks the exit code and key output lines for each step. It checks the plain workflow (10 nodes, no `LoadImage`, no `start_image`), the image workflow (11 nodes, one `LoadImage` with the file name, `start_image` linked to it, size a multiple of 32 and not 1280×704), and the batch workflow (seed 7, first prompt as positive text, `blurry` as negative text). It also checks that no ComfyUI server answers on port 8188 at the end (when none was running before). It starts no server and runs no generation, and it writes only to a temp folder. Checked on 2026-12-19 on the kept CPU install: all 22 checks passed (`TEST PASSED`, exit 0). Saved output: `run_attempt_artifacts/test_all_check.txt`. It needs the installed setup to pass (run `--setup-only` first on a fresh machine), and the emitted workflow is validated, not run.

### Negative prompt, dry run, and per-job logs

On 2026-12-19 `run_gguf_comfyui.sh` also gained `--negative TEXT` (fills node `5`, the negative `CLIPTextEncode`; empty by default), `--dry-run` (does the same input checks as a real run, prints the settings and one line per planned job with its prefix and MP4 name, then exits before setup, server, or file writes), and per-job log saving. Each real job now records the server log size before it starts, wraps the submit/wait step, and copies only the bytes written during that job to `run_attempt_artifacts/run_logs/<run name>.log` (ignored by git). If a job fails, the script prints `Job failed: ...`, the log path, and the last 20 lines, then exits 1. The self-test workflow check now compares the positive text node linked from `KSampler.positive` with the selected prompt, the negative text node linked from `KSampler.negative` with `--negative`, and `KSampler.seed` with the selected seed, and prints `OK   workflow: prompt, negative prompt, and seed match the selected values (seed N)`. `cleanup_setup.sh` gained `--port N` so its running-server check uses the same port as the run script (default 8188). Checked on 2026-12-19 without a server: `test_run_options.sh` passed 22 of 22, including the `--negative`/`--dry-run` checks, `check-bad-seeds`, `self-test-missing-prompt-file`, and `cleanup_setup.sh --dry-run --port 8199`; a quick Python HTTP stub on port 8199 made `cleanup_setup.sh --dry-run --port 8199` refuse with `ComfyUI answers on port 8199. Stop the server first.` (exit 1) and the stub was then stopped. A single-job dry run printed `Settings: 256x160, 5 frames, 1 steps, cfg 5.0, shift 5.0, port 8188`, `Jobs: 1 prompt(s) x 1 seed(s) = 1 run(s)`, and `Job 1: prompt 1, seed 42 -> prefix wan_run/run_<time>, MP4 wan2.2_ti2v_5b_run_<time>.mp4`, then exited 0.

### Server reuse (`--keep-server`)

On 2026-12-19 I checked `--keep-server` for real on the kept CPU install. Two runs used `--cpu --keep-server --width 256 --height 160 --length 5 --steps 1` (prompts "A red ball bouncing on a table" and "A blue cup on a wooden table"). There was no server before run 1. Run 1 logged `Starting ComfyUI on port 8188`, finished with `STATUS: success` and `OUTPUTS: 5 frames`, wrote an MP4, and exited 0, and the server stayed up (PID 28623, `python main.py --listen 127.0.0.1 --port 8188 --cpu`, started 03:22:31, `/system_stats` answered HTTP 200). Run 2 logged `ComfyUI already running on port 8188; reusing it.` and did not log `Starting ComfyUI`. The only `main.py --listen` process before and after run 2 was still PID 28623. Run 2 finished with `STATUS: success`, `OUTPUTS: 5 frames`, wrote an MP4, and exited 0. ComfyUI logged `Prompt executed in 182.97 seconds` for run 1 (cold, models loaded) and `Prompt executed in 97.96 seconds` for run 2 (reused server, models warm). Both MP4s were readable by `decord` (5 frames of 160×256×3). Then I stopped the server with `kill -TERM 28623`: no `main.py` process remained and port 8188 was closed (`http=000`). I removed the two test MP4s and their 10 frames after the check. Saved output: `run_attempt_artifacts/keep_server_check.txt`.

### Final closeout verification (2026-12-19)

To close the mission, I re-checked the whole state from the workspace root (`/workspace/chats/406f182b391d0911ba0eb80b`) on 2026-12-19. First, one fresh real CPU run: `bash Wan2.2/run_gguf_comfyui.sh --cpu --prompt "A red ball bounces on a wooden table." --width 256 --height 160 --length 5 --steps 1` exited 0, printed `STATUS: success` and `OUTPUTS: 5 frames`, wrote 5 frames and `wan2.2_ti2v_5b_run_20261219_045946.mp4` (5,080 bytes, `decord`: 5 frames of 160×256×3), and its job log showed `Prompt executed in 150.40 seconds` and the three model load lines. The test MP4, its 5 frames, and that job log were removed after the check; the server stopped by itself. Then the checks below ran with no server running:

- `python3 Wan2.2/download_ti2v5b_gguf.py --check`: exit 0, 7 files, 11.60 GB, 5 SHA-256 OK, 2 size OK, 24 s, no file changed.
- `bash Wan2.2/run_gguf_comfyui.sh --check`: exit 0, `CHECK PASSED` (weights 7 files, 11 packages, `pip check: No broken requirements found.`, ComfyUI, ComfyUI-GGUF, CPU mode).
- `bash Wan2.2/run_gguf_comfyui.sh --self-test`: exit 0, `CHECK PASSED` (adds setup marker, the 3 weight links, 10 workflow nodes, model files, and `prompt, negative prompt, and seed match the selected values (seed 42)`).
- `bash Wan2.2/test_run_options.sh` (run from the workspace root): `22 passed, 0 failed`, `TEST PASSED`, exit 0.
- `bash Wan2.2/run_gguf_comfyui.sh --dry-run --cpu --prompt-file ... --seeds 42,7 --negative "blurry, low quality" --width 256 --height 160 --length 5 --steps 1`: exit 0, printed `Jobs: 2 prompt(s) x 2 seed(s) = 4 run(s)`, 4 planned job lines with prefixes and MP4 names, `Dry run complete. Nothing was changed.`
- `bash Wan2.2/run_gguf_comfyui.sh --check --gpu`: exit 1, `FAIL mode: --gpu requested but CUDA is not available` / `CHECK FAILED`, as designed on this GPU-less machine.
- `bash Wan2.2/cleanup_setup.sh --dry-run`: exit 0, `Dry run: nothing changed.` (36 setup packages listed).
- `Wan2.2/.venv/bin/python -m pip check`: `No broken requirements found.`, exit 0.
- No `main.py --listen` process and no answer on port 8188. Disk: 7.4 G free of 32 G.

Saved output: `run_attempt_artifacts/final_closeout_check.txt`.

### GPU mode was not tested

This machine has no GPU: `nvidia-smi` is not present and `torch.cuda.is_available()` is `False`. Only the CPU mode of `run_gguf_comfyui.sh` was run. I did not run `--gpu` on a GPU. On this machine, `bash Wan2.2/run_gguf_comfyui.sh --check --gpu` prints `FAIL mode: --gpu requested but CUDA is not available` and the check fails, as designed. In the kept setup state (2026-12-19) the same check fails only on that mode line; `--check --cpu` passes. In a cleaned state (setup removed) the check also reports `cv2`, `gguf`, `sentencepiece`, ComfyUI, and ComfyUI-GGUF as FAIL until the script is run again. The GPU branch of the script (no `--cpu` flag for the server, and the CUDA check before the server starts) was only read, not run. Saved check output: `run_attempt_artifacts/script_check.txt`.

## Known limits and out of scope

- **GPU mode is untested.** No NVIDIA GPU exists in this workspace (`nvidia-smi` absent, `torch.cuda.is_available()` False). `--check --gpu` fails here as designed; the GPU branch of `run_gguf_comfyui.sh` and the manual GPU steps in `RUN_ON_GPU.md` were read, not run. No GPU run was made for `--image`, `--prompt-file`, `--seeds`, `--negative`, `--dry-run`, or `--keep-server`.
- **CPU runs are small.** Script runs used 256×160, 5 frames, 1–3 steps; the benchmark added 9-frame and larger rows up to 768×480, 5 frames, 1 step. The README settings (1280×704, 121 frames, 50 steps) were not run on CPU.
- **The size taken from an image is run small.** `--self-test` and `--emit-workflow` verify the derived size (`examples/i2v_input.JPG` 832×1104 -> 832×1120). On 2026-12-20 a real CPU run with a 100×50 PNG and no `--width`/`--height` picked 96×64 (5 frames, 1 step, cfg 1.0, exit 0, 121 s, 96×64 MP4). The earlier real image run used `--width 256 --height 160`, and the large 832×1120 size was not run for real.
- **CPU presets have real runs.** On 2026-12-19 `--preset standard` (512×320, 5 frames, 1 step, cfg 1.0) ran a real single CPU run (exit 0, 5 frames, MP4, 131 s) and `--preset draft` (256×160, 5 frames, 1 step, cfg 1.0) ran a real 2-job CPU batch (exit 0, 2 MP4s, 131 s and 70 s, batch summary table). On 2026-12-20 `draft` and `standard` each ran cold then warm on a kept server (draft 131 s → 70 s, standard 161 s → 131 s), and a standard-preset run measured 69.22 s for its single step and 13.78 GiB peak server RAM (VmHWM). The `reel` preset (320×576, 9 frames) ran for real on CPU on 2026-12-20. With the first default (1 step, cfg 1.0): exit 0, 9 frames and a 320×576 MP4 (0.375 s), 271 s script time, 51.42 s step, 12.42 GiB peak RAM. The sunflower clip at 1 step was a blurry blur (not usable), so the default is now 8 steps, cfg 5.0; see the section "Reel preset quality fix (2026-12-20)" below. 320×576 is 5:9, close to 9:16; exact 9:16 in multiples of 32 (288×512) was not run. All three presets pass `--dry-run`, `--emit-workflow`, and `--self-test`. These are single runs on a shared VM, so times and peak RAM vary between sessions.
- **Output verification is tested on CPU and with a stub.** The 0-frame and broken-MP4 cases run against the mock ComfyUI stub, not a real failing ComfyUI run. One real CPU run passed the new check (5 non-empty frames, decodable MP4). No GPU run was made.
- **Not built (out of scope):** a `--ui` option, a batch CSV export (the batch manifest is JSON), a hash-pinned package lock file, other GGUF quant files, the official 34.2 GB non-GGUF weights (do not fit the 32 GB disk here), and multi-line prompts (one prompt per line).
- **Check and test scripts need the installed setup.** After `cleanup_setup.sh --yes` they report ComfyUI and the setup packages as FAIL until `--setup-only` or a run installs them again.
- **Weights, `ComfyUI/`, and `.venv` are local only.** They are not in git and do not survive a Freebuff workspace restore (4 GiB checkpoint limit); `EXAMPLES.md` has the rebuild steps.

## Cleanup after the attempt

ComfyUI and the packages it added to `Wan2.2/.venv` were removed after runs 1–4, so the frame paths `ComfyUI/output/wan_attempt/...` listed under runs 1–3 no longer exist; two sample frames are kept in `Wan2.2/run_attempt_artifacts/`. Run 5 rebuilt ComfyUI and `.venv` from scratch, so the earlier venv was replaced. A final cleanup removed ComfyUI and 38 Run 5 packages (the 37 ComfyUI/GGUF packages plus `imageio-ffmpeg`), installed `opencv-python 4.11.0.86`, and re-pinned `numpy 1.26.4`, `transformers 4.51.3`, `huggingface-hub 0.36.2`, `tokenizers 0.21.4`, `scipy 1.15.3`, `librosa 0.11.0`, `pyarrow 20.0.0`, and `contourpy 1.3.3`.

Then I restored the packages that the pre-Run-5 cleaned venv had and Run 5 dropped. The restore list was saved on 2026-12-18 as `/tmp/pre_run5_restore.txt` and is copied to `run_attempt_artifacts/venv_restore_packages.txt` (60 lines; the earlier 10:40 freeze it was derived from is not on disk). 60 packages were reinstalled, all at the listed versions and all import OK (`run_attempt_artifacts/env_check.txt`, `venv_freeze_current.txt`): `GitPython 3.2.1`, `HyperPyYAML 1.2.3`, `ImageIO 2.38.2`, `PySocks 1.7.1`, `accelerate 1.16.0`, `antlr4-python3-runtime 4.9.3`, `anyascii 0.3.3`, `beautifulsoup4 4.15.0`, `conformer 0.3.2`, `contractions 0.1.73`, `cryptography 51.0.1`, `cycler 0.12.1`, `dashscope 2.1.7`, `decord 0.6.0`, `diffusers 0.39.0`, `easydict 1.15`, `flatbuffers 26.12.11`, `fonttools 4.69.1`, `ftfy 6.3.1`, `gdown 7.0.0`, `gitdb 4.0.12`, `httpcore 1.0.9`, `httpx-sse 0.4.3`, `httpx 0.29.0`, `hydra-core 1.3.8`, `imageio-ffmpeg 0.8.2`, `importlib_metadata 10.2.0`, `inflect 7.6.0`, `jaraco.functools 4.6.0`, `kaldifst 1.9.2`, `kiwisolver 1.5.1`, `lazy-importer 0.1.0`, `lightning-utilities 0.15.3`, `lightning 2.6.6`, `matplotlib 3.11.2`, `modelscope-hub 0.7.3`, `modelscope 1.40.3`, `more-itertools 11.2.1`, `omegaconf 2.3.1`, `onnxruntime 1.32.0`, `openai-whisper 20250625`, `pyahocorasick 2.3.1`, `pyparsing 3.3.4`, `python-dateutil 4.0.0`, `pytorch-lightning 2.6.6`, `ruamel.yaml.clib 0.2.15`, `ruamel.yaml 0.18.17`, `smmap 5.0.3`, `soupsieve 4.1.5`, `tenacity 9.2.1`, `textsearch 0.0.24`, `tiktoken 0.14.0`, `torchmetrics 1.9.0`, `typeguard 4.7.0`, `tzdata 2026.6`, `wcwidth 0.9.6`, `websocket-client 1.9.2`, `wetext 0.2.1`, `wget 3.2`, `zipp 4.1.2`. `imageio-ffmpeg` was in the pre-Run-5 cleaned venv (from the repo `requirements.txt`), so it is back too. All of them import OK.

Things not reinstalled, and why:
- The 37 ComfyUI/GGUF packages removed after Run 4 (`gguf`, `sentencepiece`, `kornia`, `alembic`, `SQLAlchemy`, `Mako`, `av`, `blake3`, `kernels`, `simpleeval`, `spandrel`, `tomlkit`, `torchsde`, `trampoline`, `truststore`, `PyOpenGL`, `httpcore2`, `httpx2`, `pydantic-settings`, `python-dotenv`, `kornia_rs`, `comfy-*`, `comfyui-*`): the pre-Run-5 cleaned venv did not have them. `kernels` also conflicts with the pinned `huggingface-hub 0.36.2`, and it is not used on CPU.
- `flash_attn`: the repo `requirements.txt` lists it, but this machine has no CUDA, and it was not in the pre-Run-5 venv.
- `opencv-python-headless`: replaced by `opencv-python 4.11.0.86`, as in the pre-Run-5 state. So `import cv2` fails on `libGL.so.1` again, as before.

`decord 0.6.0` is installed from the official PyPI wheel `decord-0.6.0-py3-none-manylinux2010_x86_64.whl` (sha256 `51997f20be8958e23b7c4061ba45d0efcd86bffd5fe81c695d0befee0d442976`). That wheel is built for Python 3 (it loads `libdecord.so` through `ctypes`), but its own `WHEEL` file inside says `Tag: cp36-cp36m-manylinux2010_x86_64`. The metadata is wrong upstream. Because of that tag, `pip check` printed `decord 0.6.0 is not supported on this platform` and exited 1. A plain reinstall of the official wheel (`pip install --force-reinstall --no-deps --no-cache-dir decord==0.6.0` from PyPI) has the same tag. On 2026-12-19 the installed copy in `.venv` was fixed with `fix_decord_metadata.py`, which edits metadata only (no package code file changed): the `WHEEL` tag is now `py3-none-manylinux2010_x86_64`, which matches the wheel file name, and the `RECORD` lines for `WHEEL` and `top_level.txt` were updated to the correct sha256 and size. The `top_level.txt` file is `decord\n` (7 bytes, sha256 `2gcXRGxvur2Z1iLmIE4fxL6cmywVZYD__8rzDGIEZDM`); `RECORD` had said 17 bytes and a different hash. After this fix, `pip check` prints `No broken requirements found.` and exits 0. `import decord` still works, and `decord.VideoReader` still reads the Run 5 MP4 (5 frames, 160×256×3). A reinstall of `decord` brings the wrong tag back. `run_gguf_comfyui.sh` now runs `Wan2.2/fix_decord_metadata.py` on every run right after it activates `.venv`, so the next run repairs the metadata. The helper edits only the dist-info files above, does nothing when `decord` is absent or already fixed, and prints a line only when it changes something. The setup step also removes the optional `kernels` package after pinning, because `kernels 0.19.3` wants `huggingface-hub>=1.32.0` and conflicts with the pinned `huggingface-hub 0.36.2`. With both, `pip check` prints `No broken requirements found.` and exits 0 after setup as well as in the cleaned state. Checked end to end on 2026-12-19 with the decord metadata broken as after a reinstall: run 1 printed `decord metadata fixed: WHEEL tag, RECORD WHEEL, RECORD top_level.txt`, run 2 printed no fix line and left the metadata files unchanged, and `pip check` exited 0. Re-checked on 2026-12-19: the addendum in `run_attempt_artifacts/env_check.txt` shows the fixed tag, `RECORD` line, the end-to-end check, and `pip check` output.

The weights (7 files, 11.60 GB), the Run 5 MP4, and the Run 5 log were kept. Checked on 2026-12-18: no `ComfyUI/` folder, no `comfyui_server.log`, no setup marker, no package from the removed 37 is installed (`gguf`, `sentencepiece`, and `cv2` fail to import; `import imageio_ffmpeg` works), and the installed package list matches the pre-Run-5 cleaned set (`run_attempt_artifacts/venv_freeze_current.txt`, 154 packages, identical to the saved `/tmp/bench_before_freeze.txt`; `opencv-python 4.11.0.86` is installed in place of `opencv-python-headless`). That 2026-12-18 cleanup was undone on 2026-12-19: the setup was installed again on CPU and left installed so that more prompts can run without setup. The frozen list of that kept state is `run_attempt_artifacts/venv_freeze_kept_installed.txt` (190 packages), and `--check --cpu` passes (`run_attempt_artifacts/check_kept_installed_cpu.txt`). To clean up again, remove `ComfyUI/`, `.venv/.wan_comfyui_ready`, and the setup packages, then reinstall `opencv-python==4.11.0.86`. On 2026-12-19 the only edited metadata is the `decord 0.6.0` dist-info described above (`WHEEL` tag and two `RECORD` lines), fixed by `fix_decord_metadata.py`; no package code file is changed. `pip check` prints `No broken requirements found.` and exits 0, and `run_gguf_comfyui.sh --check` runs `pip check` as part of its package checks. Output: `run_attempt_artifacts/env_check.txt` (with the 2026-12-19 addendum). To run a prompt now, use `bash Wan2.2/run_gguf_comfyui.sh --cpu ...` (or `--gpu`) from the workspace root, or `bash run_gguf_comfyui.sh --cpu ...` from the fork root; ComfyUI and the extra packages are already installed, so it skips setup and starts the server.

## Note: Freebuff checkpoints and the weights

Freebuff checkpoints keep at most 4 GiB. The downloaded `Wan2.2-TI2V-5B-GGUF/` folder is 11.6 GB, and its largest file is 6.7 GB, so the weights will not survive a workspace restore (and they are git-ignored, so a git clone does not bring them back either). The same is true for `Wan2.2/.venv`.

To restore them after a restore or on a fresh copy, run the download script (needs Python 3 only, and about 12 GB free disk if the files are missing):

```sh
python3 Wan2.2/download_ti2v5b_gguf.py
# verify only, no downloads and no manifest.json write:
python3 Wan2.2/download_ti2v5b_gguf.py --check
```

It works on all 7 files in `Wan2.2/Wan2.2-TI2V-5B-GGUF/`: it downloads only what is missing or has the wrong size, verifies the size of every file, checks SHA-256 for the 5 files that have a published hash, and rewrites `manifest.json`. Existing intact files are not downloaded again — the log line `downloading <file>` is printed before each check even when the transfer is skipped. With `--check` it only verifies the files on disk: no downloads, no `manifest.json` write, and exit 1 on a missing file or hash mismatch. Running `--check` on the current workspace finished in 24 s at closeout on 2026-12-19 (8.4 s earlier; exit 0, saved in `run_attempt_artifacts/weights_check.txt`), changed no weight file, and wrote no `manifest.json`. Then recreate the environment with `bash Wan2.2/run_gguf_comfyui.sh --cpu` (or `--gpu`; from the fork root, `bash run_gguf_comfyui.sh --cpu`) or the steps in `RUN_ON_GPU.md`.

## Workspace restore simulation (2026-12-19)

To check the rebuild steps in `EXAMPLES.md`, I removed `ComfyUI/`, `Wan2.2/.venv/`, and `Wan2.2/Wan2.2-TI2V-5B-GGUF/` from this workspace, then ran the steps in order:

| Step | Result | Time |
|---|---|---|
| `python3 Wan2.2/download_ti2v5b_gguf.py` | 7 files, 11.60 GB, 5 SHA-256 OK, 2 size OK, exit 0 | 36 s |
| `bash Wan2.2/run_gguf_comfyui.sh --setup-only --cpu` | ComfyUI, ComfyUI-GGUF, venv, packages, and weight links ready, exit 0 | 108 s |
| `bash Wan2.2/run_gguf_comfyui.sh --check` | `CHECK PASSED`, exit 0 | 18.0 s |
| `bash Wan2.2/run_gguf_comfyui.sh --self-test` | `CHECK PASSED`, 10 nodes, exit 0 | 19.8 s |

`--check` and `--self-test` spend most of their time hashing the weights. `pip check` exits 0 after the rebuild. `--check --gpu` exits 1 with `FAIL mode: --gpu requested but CUDA is not available`, as designed on this machine (no NVIDIA GPU; see the GPU limit below). The setup time is much shorter than Run 5's 6.5 minutes; network and package-cache conditions changed. Saved output: `run_attempt_artifacts/workspace_restore_check.txt`.

## CPU presets (2026-12-19)

`run_gguf_comfyui.sh` gained `--preset NAME` with two CPU presets from the measured benchmark rows:
- `draft`: 256×160, 5 frames, 1 step, cfg 1.0. The measured cold 5-frame/1-step rows were 156.12 s (benchmark rerun) and 221.05 s (earlier).
- `standard`: 512×320, 5 frames, 1 step, cfg 1.0. The measured warm 5-frame/1-step rows were 88.48 s (benchmark rerun) and 97.87 s (earlier).

Explicit `--width`, `--height`, `--length`, `--steps`, and `--cfg` values override the preset in any order. A preset sets width and height, so it takes priority over the size from `--image`. A bad preset name exits 2 with `Unknown --preset value`.

Checked on 2026-12-19 without a server: both presets passed `--dry-run` (exit 0, correct settings lines); `--preset standard --width 768 --steps 3 --cfg 5.0` printed `768x320, 5 frames, 3 steps, cfg 5.0`; `--preset turbo` exited 2; `--emit-workflow --preset draft` emitted 256×160, 5 frames, 1 step, cfg 1.0; `--self-test --preset draft` and `--self-test --preset standard` exited 0 with `CHECK PASSED` and `OK   workflow: settings match the selected values ...`. The first `--self-test` took 105.9 s (cold disk cache) and the second took 11.2 s. No ComfyUI server process ran and port 8188 gave no answer after the checks. Saved output: `run_attempt_artifacts/preset_check.txt`.

Real runs with the presets: `--preset draft` ran a 2-job CPU batch (see the batch summary section below). `--preset standard` ran one real CPU generation on 2026-12-19: `bash Wan2.2/run_gguf_comfyui.sh --cpu --port 8191 --preset standard` (default prompt, seed 42, 512×320, 5 frames, 1 step, cfg 1.0). It exited 0, wrote 5 frames and the MP4 `wan2.2_ti2v_5b_run_20261219_224755.mp4`, and printed the single-row `Batch summary:` table with the prompt cut to `Two anthropomorphic cats in comfy boxing gear...` and a job time of 131 s. No ComfyUI server was left running. Saved output: `run_attempt_artifacts/standard_preset_run_20261219.txt`.

## Batch summary table (2026-12-19)

`run_gguf_comfyui.sh` now prints a batch summary table after a run. Each row has the job number, prompt (cut to 48 characters, line breaks and `|` changed to spaces and `/`), seed, frames written, MP4 path (`none` if no MP4 was made), and job time in seconds. A single run prints the table with one row. `--dry-run` prints the same table as `Batch summary (preview):` before the final line; the frame count is the planned `--length` and the Time column says `(planned)`. The table is printed only when all jobs succeed, because a failed job stops the script.

Checked on 2026-12-19:

- `bash Wan2.2/run_gguf_comfyui.sh --dry-run --cpu --prompt-file ... --seeds "42, 7" --negative "blurry" --width 256 --height 160 --length 5 --steps 1`: exit 0, printed `Batch summary (preview):` with 4 rows (job, prompt, seed, frames 5, planned MP4 path, `(planned)`), then `Dry run complete. Nothing was changed.`
- `bash Wan2.2/test_run_options.sh`: `24 passed, 0 failed`, `TEST PASSED` (exit 0). Two of the checks cover the preview table: the header and row 4 (prompt, seed, frames, MP4 path, `(planned)`). No server ran.
- A real 2-job CPU batch: `bash Wan2.2/run_gguf_comfyui.sh --cpu --port 8191 --preset draft --prompt-file /tmp/sum_real_prompts.txt --seed 42` (prompts "A red ball bounces on a wooden table." and "A blue boat floats on a calm lake.", 256×160, 5 frames, 1 step, cfg 1.0). Exit 0. The final table had 2 rows: job 1 prompt "A red ball bounces on a wooden table.", seed 42, 5 frames, MP4 `wan2.2_ti2v_5b_run_20261219_120059_p1_n1_seed42.mp4`, 131 s; job 2 prompt "A blue boat floats on a calm lake.", seed 42, 5 frames, MP4 `wan2.2_ti2v_5b_run_20261219_120059_p2_n1_seed42.mp4`, 70 s. This was also the first real generation with `--preset draft`. No server was left running on ports 8188 or 8191.

A first attempt at the real batch hit the 5-minute command limit and was stopped; a second attempt in a terminal panel stalled in ffmpeg because the background process read the terminal input. Re-running with input from `/dev/null` finished cleanly. These were test setup problems, not script errors.

Saved output: `run_attempt_artifacts/batch_summary_check.txt`.

## Batch manifest and resume (2026-12-19)

`run_gguf_comfyui.sh` now saves a JSON batch manifest with one row per job: prompt, seed, frames, MP4 path, time in seconds, and status (`pending`, `running`, `finished`, or `failed`). `batch_manifest.py` is the small helper that reads and writes it. The default path is `run_attempt_artifacts/manifests/batch_<16-char plan hash>.json`, where the hash covers the settings (width, height, length, steps, cfg, shift, negative, image) and the prompt and seed lists. `--manifest PATH` sets a custom path instead. Generated manifests are ignored by git.

A rerun with the same plan (or the same `--manifest` path) skips a job only when its row says `finished` and its recorded MP4 (if any) still exists on disk. Reset rules in `init`: finished rows that match the same job, prompt, and seed are kept; other states reset to `pending`; if the settings changed, all rows reset. The manifest is updated to `running` when a job starts, `finished` when it ends, and `failed` when it fails. If every job is finished, the script skips setup, the server, and generation. The final summary marks skipped rows `(skipped)` in the Time column. `--dry-run` reports the manifest path and the jobs that would be skipped, and writes no manifest; `--setup-only` writes no manifest either.

Checked on 2026-12-19:

- `--dry-run` for a 2 prompts × 2 seeds plan printed `Manifest: .../run_attempt_artifacts/manifests/batch_9507f5145fcbb678.json` and wrote no file (the manifests folder did not exist after the dry run).
- `bash Wan2.2/test_run_options.sh`: `34 passed, 0 failed`, `TEST PASSED` (exit 0). Ten new checks cover the manifest helper (init, status, update), the dry-run manifest report, the resume preview (one finished job shown, pending job not shown), and the missing-MP4 case (a finished job is not skipped after its MP4 is removed).
- Real run: `bash Wan2.2/run_gguf_comfyui.sh --cpu --port 8191 --preset draft --seed 4242 --prompt "A green kite flies over a sunny beach."`. Exit 0, 5 frames, MP4 `wan2.2_ti2v_5b_run_20261219_230159.mp4`, 191 s. The manifest row changed from `pending` to `running` during the job and then to `finished` with `frames: 5`, `mp4` path, `seconds: 191`, and the job log path.
- Same command again without `--manifest`: exit 0 in 0.36 s wall time. It found the same manifest, printed `All 1 job(s) are already finished in the manifest; skipping setup, server, and generation.`, printed the summary row with `191s (skipped)`, and started no server. `--dry-run` for the same plan printed `Resume: 1 of 1 job(s) already finished would be skipped.`
- `--setup-only` creates no manifest (found during this check: the first version did create one; fixed by skipping the manifest step in setup-only mode). No ComfyUI server was left running on ports 8188 or 8191.

Saved output: `run_attempt_artifacts/manifest_check.txt`.

## Failed jobs, partial summary, and --continue-on-error (2026-12-20)

`run_gguf_comfyui.sh` now records a failed job in the batch summary table and prints the table before it exits. The failed row shows `0` frames, `none` for the MP4 path, and `<seconds>s (failed)` in the Time column. Without a new option, a failed job still stops the batch: the script prints `Job <n> of <total> failed. Use --continue-on-error to run the remaining jobs.`, then the partial `Batch summary:` table, then exits 1. The manifest row is still set to `failed` with the elapsed time and the job log path. The new `--continue-on-error` option makes the script log `Job <n> failed; continuing with the remaining jobs (--continue-on-error).` and run the next job instead of stopping. At the end it prints the full table (with failed and finished rows) and `Batch finished with <n> failed job(s). ...`, then exits 1 if any job failed. A rerun of the same plan skips finished jobs and runs failed jobs again, as before. The `--help` text describes the option.

Checked on 2026-12-20 with `bash Wan2.2/test_run_options.sh`: `50 passed, 0 failed`, `TEST PASSED`, exit 0 (up from 34 checks). Eight new checks cover the option, the partial summary, and the continue path. They use a small Python HTTP stub that stands in for ComfyUI on ports 8197 and 8196 (`/system_stats` answers, `/prompt` returns a prompt id, `/history` reports an `execution_error` for the chosen job). With the stub always failing, a single run printed `Job failed: ...`, `Job 1 of 1 failed ...`, `Batch summary:`, and a row with seed 42, 0 frames, `none`, and `(failed)`; it exited 1 and the manifest row said `failed`. With the stub failing only the first job and `--continue-on-error` on a 2-prompt plan, the run printed `Run 2 of 2`, the continue line, the full table with row 1 `(failed)` and row 2 finished (regex-matched), `Batch finished with 1 failed job(s).`, exited 1, and the manifest said job 1 `failed`, job 2 `finished`. No real ComfyUI server was started or left running (no `main.py --listen` process, port 8188 gave no answer), and no real model generation was used for the failure path. Saved output: `run_attempt_artifacts/continue_on_error_check.txt`.

## Warm second-job preset times on CPU (2026-12-20)

I measured how much a kept server saves for each CPU preset. For each preset, job 1 started a new ComfyUI CPU server on port 8192 with `--keep-server` (cold), and job 2 reused that same server (warm). I stopped the server between the two presets and checked that port 8192 was closed (`after_stop_8192=000`, no `main.py --listen` process) before the standard pair. All four runs used seed 42, 5 frames, 1 step, cfg 1.0, and their own manifest path in `/tmp`, so none was skipped. The prompts were "A red ball bounces on a wooden table." (job 1) and "A blue boat floats on a calm lake." (job 2).

| Preset | Job | Server | Script time | ComfyUI `Prompt executed in` | MP4 |
|---|---|---|---|---|---|
| `draft` (256×160) | 1 | started, PID 5765 | 131 s | 123.40 s | `wan2.2_ti2v_5b_run_20261220_002127.mp4` (6,743 bytes) |
| `draft` (256×160) | 2 | reused, PID 5765 | 70 s | 61.64 s | `wan2.2_ti2v_5b_run_20261220_002342.mp4` (9,647 bytes) |
| `standard` (512×320) | 1 | started, PID 6149 | 161 s | 159.40 s | `wan2.2_ti2v_5b_run_20261220_002512.mp4` (27,101 bytes) |
| `standard` (512×320) | 2 | reused, PID 6149 | 131 s | 123.95 s | `wan2.2_ti2v_5b_run_20261220_002800.mp4` (30,692 bytes) |

Script time is the Time column of the script's batch summary table (whole seconds, from just before submit until the MP4 is written; the poll loop sleeps 10 s between checks). ComfyUI time is the server log line `Prompt executed in ... seconds`. Job 2 logged `ComfyUI already running on port 8192; reusing it.` and the same server PID as job 1. The warm second job took 61 s less for `draft` (131 s → 70 s, about 47% less) and 30 s less for `standard` (161 s → 131 s, about 19% less).

Every job exited 0, printed `STATUS: success` and `OUTPUTS: 5 frames`, and wrote 5 PNG frames and an MP4. The four MP4s decoded with the venv's imageio-ffmpeg ffmpeg 9.0.2 to 5 frames each at 24 fps (256×160 for draft, 512×320 for standard); sizes and SHA-256 hashes are in the evidence file. The four test MP4s and 20 frames were removed after the check, the manifests stayed in `/tmp`, and no server was left running. These are single runs on a shared VM, so times vary between sessions (earlier 256×160 warm rows measured 88–98 s). Saved output: `run_attempt_artifacts/warm_preset_times_20261220.txt`.

## Real size-from-image run on CPU (2026-12-20)

Earlier, `--image` without `--width`/`--height` was only checked by `--self-test` and `--emit-workflow`, and the real image run passed `--width 256 --height 160`. To run the derived-size path for real, I made a small test image `/tmp/size_real_100x50.png` (100×50 RGB PNG, 10,509 bytes, made with the Python standard library) and ran:

```sh
bash Wan2.2/run_gguf_comfyui.sh --cpu --port 8192 --image /tmp/size_real_100x50.png \
  --length 5 --steps 1 --cfg 1.0 --manifest /tmp/size_from_image_real.json \
  --prompt "A red ball bounces on a wooden table."
```

No `--width`, no `--height`, and no `--preset` were given, because a preset sets width and height. The dry run printed `Size: 96x64 (from image 100x50; rounded to multiples of 32)` and `Settings: 96x64, 5 frames, 1 steps, cfg 1.0, shift 5.0, port 8188`. The real run exited 0 and printed `Size: 96x64 (from image 100x50; rounded to multiples of 32)`, `Image: /tmp/size_real_100x50.png -> .../ComfyUI/input/size_real_100x50.png`, `Submitting: 96x64, 5 frames, 1 steps, cfg 1.0, shift 5.0, seed 42`, `Start image: size_real_100x50.png (TI2V)`, `STATUS: success`, and `OUTPUTS: 5 frames`. The batch summary table had one row with 5 frames and 121 s; ComfyUI logged `Prompt executed in 119.15 seconds`.

The run wrote `wan2.2_ti2v_5b_run_20261220_003254.mp4` (2,535 bytes, sha256 `ecbf3e7b10d6bb25601fc7944e93f3de2a14bc8d412f7f8d2fe54a211d30660a`), which the venv's imageio-ffmpeg ffmpeg 9.0.2 decoded to 5 frames at 96×64 and 24 fps. It also wrote 5 PNG frames in `ComfyUI/output/wan_run/run_20261220_003254_*.png`. The manifest in `/tmp` recorded `settings` with `width: 96`, `height: 64`, `length: 5`, `steps: 1`, `cfg: 1.0`, `image: "size_real_100x50.png"`, and job 1 `finished` with `frames: 5`, the MP4 path, and `seconds: 121`. The server stopped by itself (it was started without `--keep-server`): no `main.py --listen` process and port 8192 gave HTTP 000. I removed the test MP4, the 5 frames, the copied input image, and the job log after the check. The large example image size (832×1120) was still not run for real, and no GPU size-from-image run was made. Saved output: `run_attempt_artifacts/size_from_image_run_20261220.txt`.

## Standard-preset peak RAM and step time on CPU (2026-12-20)

To record memory use and step time for the `standard` preset, I ran one real CPU job:

```sh
bash Wan2.2/run_gguf_comfyui.sh --cpu --port 8192 --keep-server --preset standard \
  --manifest /tmp/standard_ram.json --prompt "A red ball bounces on a wooden table."
```

A first try in the foreground hit the 5-minute command limit during VAE decode (the step had finished at 61.26 s/it; no frames or MP4 were written). I reran it in a detached background session, and that rerun is measured here. The VM was slower and busier in that session. The run exited 0 and printed `STATUS: success` and `OUTPUTS: 5 frames`. The batch summary had one row with 5 frames and 512 s; ComfyUI logged `Prompt executed in 509.83 seconds`. The progress bar showed one step: `1/1 [01:09<00:00, 69.22s/it]`, so the step time was 69.22 s. The manifest recorded `standard` settings (512×320, 5 frames, 1 step, cfg 1.0, shift 5.0) and job 1 `finished` with 5 frames and 512 s.

Peak RAM was read from `/proc/<server PID>/status` after the job (server PID 8345, kept up with `--keep-server`): `VmHWM` (peak resident set) was 14,448,028 kB = **13.78 GiB** (14.45 GB) on this 15.6 GiB RAM VM (ComfyUI log: `Total VRAM 15988 MB, total RAM 15988 MB`, `Device: cpu`). `VmRSS` after the job was 11,432,232 kB (10.90 GiB). Sampled `VmHWM` during the run: 9.50 GiB at ~80 s, 12.02 GiB at ~180 s, 12.17 GiB at ~290 s, 13.54 GiB at ~400 s, then 13.78 GiB at the end. The server log shows the three loaded parts: text encoder 6419.48 MB, Wan2.2 3358.02 MB, VAE 2688.17 MB. `MemAvailable` at ~500 s (VAE decode) was 7,086,128 kB and 10,111,956 kB after the job.

The run wrote `wan2.2_ti2v_5b_run_20261220_004235.mp4` (27,101 bytes, sha256 `35fc90cff54dadf872786778179e2bba68224d2326fa1bb158540fb8b576ccbb`) and 5 PNG frames. The MP4 decoded with the venv's imageio-ffmpeg ffmpeg 9.0.2 to 5 frames at 512×320 and 24 fps. Its hash is the same as the earlier 512×320 cold standard job `002512` with the same prompt and seed. I stopped the server (port 8192 gave `000`, no `main.py --listen` process) and removed the test MP4, 5 frames, and job log; the manifest stayed in `/tmp`. Saved output: `run_attempt_artifacts/standard_ram_step_20261220.txt`.

These numbers differ from earlier standard runs on the same VM: 31.86 s/it cold (159.40 s prompt) and 35.40 s/it warm (123.95 s prompt) earlier on 2026-12-20, and the 2026-12-19 benchmark row of 41.5 s step, 97.87 s prompt (warm), 11.9 GiB peak RSS. Step time and peak RAM vary between sessions on this shared VM.

## Output verification before finished (2026-12-20)

Previously, a job was marked `finished` in the manifest whenever ComfyUI reported `STATUS: success`, even if it wrote 0 frames or a broken MP4. A rerun then skipped that job. `run_gguf_comfyui.sh` now runs an output check before it marks a job `finished`:

- the expected number of PNG frames exists (`--length`, e.g. 5);
- every frame file is non-empty (none has size 0);
- the MP4 exists, is non-empty, and decodes with ffmpeg (`ffmpeg -v error -xerror -i <mp4> -f null -`).

Only when all three pass does the script log `Output check OK: <n> frames, all non-empty, MP4 decodes.` and write `finished`. If any check fails, it prints `Output check failed: <reason>` (for example `expected 5 PNG frame(s), found 0`, `2 PNG frame file(s) are empty`, `MP4 file is missing or empty: ...`, or `MP4 does not decode with ffmpeg: ...`), marks the job `failed` in the manifest with the frames found, and adds a summary row with `none` for the MP4 and `(failed)` in the Time column. With `--continue-on-error` the remaining jobs still run; without it the partial table prints and the script exits 1, as for other job failures. The submit-error path now uses the same failure code.

Checked on 2026-12-20:

- `bash Wan2.2/test_run_options.sh`: `72 passed, 0 failed`, `TEST PASSED`, exit 0 (up from 50 checks). Twenty-two new checks cover the output check with a mock ComfyUI stub: good output (5 valid 32×32 PNG frames written for the workflow prefix, real MP4 encode, output check OK, exit 0, summary row with 5 frames and MP4 path, manifest `finished` with an existing MP4), 0 frames (no frames written: exit 1, `Output check failed: expected 5 PNG frame(s), found 0`, summary row `0` / `none` / `(failed)`, manifest `failed`), and broken MP4 (valid frames, MP4 is encoded, a fake ffmpeg wrapper fails the decode: exit 1, `Output check failed: MP4 does not decode with ffmpeg`, summary row `5` / `none` / `(failed)`, manifest `failed`). The existing `--continue-on-error` test now has its second job pass the output check (5 frames and an MP4) and the test removes the frames, MP4s, and job logs it creates.
- One real CPU run with the new check: `bash Wan2.2/run_gguf_comfyui.sh --cpu --port 8192 --preset draft --manifest /tmp/verify_real.json --prompt "A red ball bounces on a wooden table."` exited 0 with `Output check OK: 5 frames, all non-empty, MP4 decodes.` in 182 s (ComfyUI log 178.39 s, step 22.31 s/it). It wrote `wan2.2_ti2v_5b_run_20261220_011059.mp4` (6,743 bytes, sha256 `e533a5a28ed0d2013d97f949f6eb2cbc329297a7954250e3a099d5cdb34b91c8`; 5 frames at 256×160, 24 fps), 5 non-empty PNG frames, and a manifest row with status `finished`, frames 5, and 182 s. The server stopped by itself; no `main.py --listen` process and port 8192 gave 000. The test MP4, frames, and job log were removed after the check.

The 0-frame and broken-MP4 failure cases were tested with the stub, not with a real failing ComfyUI run. No GPU run was made. Saved output: `run_attempt_artifacts/output_verification_check.txt`.

## Vertical reel preset on CPU (2026-12-20)

`run_gguf_comfyui.sh` gained a third CPU preset, `reel`: 320×576, 9 frames, 1 step, cfg 1.0 (shift 5.0 default). The size is vertical and uses multiples of 32. 320×576 is 5:9, close to 9:16; exact 9:16 with multiples of 32 is 288×512 (not run yet). A preset still sets width and height, so explicit `--width`/`--height` override it, and `--preset reel` also sets the 9-frame length unless `--length` is given. The help text and the unknown-preset message list `reel`.

I ran one real CPU job:

```sh
bash Wan2.2/run_gguf_comfyui.sh --cpu --port 8192 --keep-server --preset reel \
  --manifest /tmp/reel_real.json --prompt "A red ball bounces on a wooden table."
```

It exited 0 with `STATUS: success`, `OUTPUTS: 9 frames`, and `Output check OK: 9 frames, all non-empty, MP4 decodes.` The batch summary had one row with 9 frames and 271 s. ComfyUI logged `Prompt executed in 263.54 seconds`, and the progress bar showed one step: `1/1 [00:51<00:00, 51.42s/it]`. Peak RAM from `/proc/<server PID>/status` (PID 12775, kept up with `--keep-server`) was `VmHWM` 13,027,264 kB = **12.42 GiB** (13.03 GB) on the 15.6 GiB RAM VM; `VmRSS` after the job was 9,235,004 kB (8.81 GiB). Sampled `VmHWM`: 12.38 GiB at ~90 s and 12.42 GiB at ~200 s. There was no out-of-memory kill. The manifest in `/tmp` recorded `settings` with `width: 320`, `height: 576`, `length: 9`, `steps: 1`, `cfg: 1.0` and job 1 `finished` with 9 frames and 271 s.

The run wrote `wan2.2_ti2v_5b_run_20261220_012145.mp4` (43,034 bytes, sha256 `12819f0a37199021604f5b1a5efe9481e49395860f4b6fcceb09fc71ef1cca8a`) and 9 non-empty PNG frames. The MP4 decoded with the venv's imageio-ffmpeg ffmpeg 9.0.2 to 9 frames at 320×576 and 24 fps (0.375 s). I stopped the server (port 8192 gave 000, no `main.py --listen` process) and removed the test MP4, 9 frames, and job log; the manifest stayed in `/tmp`. Saved output: `run_attempt_artifacts/reel_preset_run_20261220.txt`.

Verdict: a vertical 320×576, 9-frame clip works on CPU at 1 step and cfg 1.0. It took 271 s script time and 12.42 GiB peak RAM, so it fits this VM but leaves little memory headroom and takes about 4.5 minutes cold. The clip is 0.375 s long; slow or repeat it in the edit, or raise `--steps` or `--length` (not tested; time and memory grow with both). Compared with the 2026-12-19 benchmark 9-frame 256×160 row (55.50 s prompt, 28.6 s step, 10.0 GiB peak, warm), reel has 4.5× the pixels and measured much slower in a busier session. The preset is safe to keep: it passed the output check and stayed under the 15.6 GiB RAM limit in this run.

Tests: `bash Wan2.2/test_run_options.sh` passed `78 passed, 0 failed`, `TEST PASSED`, exit 0 (up from 72 checks). Six new checks cover `--dry-run --preset reel` (preset and settings lines, no manifest written), `--emit-workflow --preset reel` (320×576, 9 frames, 1 step, cfg 1.0), and a bad preset name (`--preset turbo` exits 2 with `Unknown --preset value`).

## Poll timeout and job retries (2026-12-20)

Before this change the submit/poll step polled `/history` every 10 s with no limit except 6 hours, and a failed poll only printed `poll error` and continued. A dead server could therefore keep a job waiting for hours, and a network error could lose a long run.

`run_gguf_comfyui.sh` now has three options:

- `--poll-interval N` — seconds between status checks (default 10, min 1).
- `--poll-timeout N` — give up when the server gives no answer for N seconds (default 120, min 1). Each poll request now also has a 15 s HTTP timeout (submit: 30 s).
- `--retries N` — extra attempts after a network or poll failure (default 1; 0 = no retry).

The submit/poll Python step now exits 3 on a network or poll failure (submit connection error, or no answer for `--poll-timeout` seconds) and 1 on a job error (HTTP rejection, `execution_error`, or the 6-hour cap). On exit 3 the script logs the failed attempt, removes any frames (`<out_dir>/<run>_*.png`) and MP4 from that attempt, waits `2 × attempt` seconds, and submits the job again with the same prefix. After the last attempt it marks the job failed as before. A model error or a failed output check is not retried. `--dry-run` prints `Poll: every 10s, give up after 120s with no answer, 1 retry attempt(s)`. Bad values exit 2 with an error.

Checked on 2026-12-20 with a mock ComfyUI stub (no model run) in `test_run_options.sh` section 7i:

- Dead server (`vanish` stub that accepts `/prompt` then exits): with `--poll-interval 1 --poll-timeout 2 --retries 0` the script printed `POLL FAILED: server gave no answer for 2s (limit 2s); giving up on p1`, marked the job failed, and exited 1 in 2 s (check limit 20 s).
- Retries exhausted (`vanish` stub, `--retries 1`): attempt 1 poll failed, the script logged `Retrying job 1 (attempt 2 of 2) ...`, attempt 2 submit failed with `SUBMIT ERROR`, the job was marked failed, exit 1.
- Flaky network (`flaky` stub that drops the first POST with no answer, then accepts the second and writes 5 valid frames): with `--retries 1` the script retried and exited 0 with `Output check OK: 5 frames`, `STATUS: success`, and a `finished` manifest row.
- `--dry-run` shows the poll line; `--poll-timeout 0`, `--poll-interval abc`, and `--retries -1` exit 2 with `Invalid --poll-timeout value`, `Invalid --poll-interval value`, and `Invalid --retries value`.

`bash Wan2.2/test_run_options.sh`: **104 passed, 0 failed**, `TEST PASSED`, exit 0 (up from 78 checks). The retry and timeout paths were tested with the stub only, not with a real server crash. The existing stub checks now pass `--poll-interval 1` so they poll each second. Saved output: `run_attempt_artifacts/poll_timeout_retries_check.txt`.

## Live progress and time-left estimate (2026-12-20)

Before this change a running job only printed `waiting 30s ...` every 10 s. Now the poll loop reads the part of `comfyui_server.log` written during the current job (from the byte offset taken at job start) and finds the newest ComfyUI sampler progress bar: `D/T [elapsed<left, rate]`, where `T` must equal `--steps`. Each poll (default every 10 s) prints:

- with a bar: `progress: step 2/3 (67%), left about 0:31, 31.10s/it, job elapsed 0:01`. Percent is rounded, `left about` comes from tqdm's remaining time, and `job elapsed` is the time since submit.
- with no bar yet: `progress: waiting 12s, no sampler step yet ...`.

If tqdm shows `?` for the remaining time, the script estimates it as `elapsed × (total − done) ÷ done`. The job log still holds the raw tqdm bar lines from the server log. The progress line does not replace the final `STATUS`, `OUTPUTS`, or output check lines.

Checked on 2026-12-20 with the mock ComfyUI stub (`progress` mode: it appends fake tqdm bars to `comfyui_server.log` at 1 s intervals and reports success after 2.6 s): `--poll-interval 1 --steps 3 --length 5` printed `progress: step 1/3 (33%), left about 1:02, 31.20s/it`, `progress: step 2/3 (67%), left about 0:31, 31.10s/it`, and `progress: step 3/3 (100%), left about 0:00, 31.07s/it`, then exited 0 with `Output check OK: 5 frames`. The test restores `comfyui_server.log` and removes the frames, MP4, and job log. The zero-frame stub run (no bar lines) printed the `progress: waiting` line. No real run was made for this step; the parser is tested against the same tqdm bar format the real 2026-12-20 reel run logged (`1/1 [00:51<00:00, 51.42s/it]`).

`bash Wan2.2/test_run_options.sh`: **112 passed, 0 failed**, `TEST PASSED`, exit 0 (up from 104 checks). Saved output: `run_attempt_artifacts/progress_check.txt`.

## Blank and frozen frame check (2026-12-20)

The output check now also rejects blank frames and a frozen clip. After the frame-count and empty-file checks, the script opens each PNG with Pillow from the venv and checks:

- **Blank frame:** the RGB pixel range (highest channel value minus lowest channel value in the frame) must be at least 8 of 255. A flat, solid, or gray frame fails with `Output check failed: frame <name> is blank or flat gray (pixel range <n>)`.
- **Frozen clip:** when there is more than one frame, not every frame may be identical to frame 1 (SHA-256 of the RGB pixels). A frozen clip fails with `Output check failed: all <n> frames are identical (frozen video: no frame differs from frame 1)`.

If Pillow is missing, the check prints a warning to stderr and is skipped. A failed frame check is handled like the other output-check failures: the job is marked `failed` in the manifest, the summary row shows the frames found, `none` for the MP4, and `(failed)`, and the script exits 1. The MP4 is made before the check, so a failed MP4 stays on disk with its frames. The passing message is now `Output check OK: <n> frames, all non-empty, none blank or frozen, MP4 decodes.` The check catches flat frames and fully frozen clips only; it does not catch short freezes, near-identical frames, or an MP4 that differs from the frames.

Checked on 2026-12-20 with the mock ComfyUI stub (`test_run_options.sh` section 7k; the stub now writes a different colored frame for each index in good mode):

- Blank mode (five flat gray 32×32 frames, RGB range 0): exit 1, `Output check failed: frame run_..._00001_.png is blank or flat gray (pixel range 0)`, summary row `5` / `none` / `(failed)`, manifest `failed`.
- Frozen mode (five copies of one non-gray frame, range 108): exit 1, `Output check failed: all 5 frames are identical (frozen video: no frame differs from frame 1)`, summary row `5` / `none` / `(failed)`, manifest `failed`.
- Good mode (five different colored frames): exit 0 with the new `Output check OK` line.

`bash Wan2.2/test_run_options.sh`: **128 passed, 0 failed**, `TEST PASSED`, exit 0 (up from 112 checks). The blank and frozen cases were tested with the stub; the first real run with this check is the vertical clip run below. Saved output: `run_attempt_artifacts/blank_frozen_frame_check.txt`.

## RAM warning before the run (2026-12-20)

The `reel` preset used 12.42 GiB peak RAM and the `standard` preset used 13.78 GiB on this 15.6 GiB RAM VM, so a low-memory machine can be killed by the out-of-memory killer. `run_gguf_comfyui.sh` now calls `ram_warning` before the server starts (step 5) and in `--dry-run`. It reads `MemAvailable` and `MemTotal` from `/proc/meminfo` (Linux only; prints nothing elsewhere) and logs one line:

- at or above the limit: `RAM: <avail> GiB available of <total> GiB total (warning limit <F> GiB).`
- below the limit: `WARNING: low RAM: <avail> GiB available of <total> GiB total (warning limit <F> GiB).` then `WARNING: measured CPU peak RAM is 12.4 GiB (draft) to 14.4 GiB (reel at 8 steps), and a larger size or more frames needs more. The run may be killed for running out of memory.` (The text first said `12.4 GiB (reel) to 13.8 GiB (standard)`; it changed after the 8-step `reel` run measured 14.40 GiB.)

`--ram-warn-gb F` sets the limit in GiB (default 14; 0 turns the warning and the normal RAM line off). A bad value exits 2 with `Invalid --ram-warn-gb value`. The warning is advisory: it does not stop the run.

Checked on 2026-12-20 with `test_run_options.sh` section 7l: `--dry-run --preset reel` printed the `RAM:` line and no warning with the default limit; `--ram-warn-gb 9999` printed `WARNING: low RAM:` and the measured-peak line; `--ram-warn-gb 0` printed no RAM line; `--ram-warn-gb abc` exited 2. The good-output stub run used `--ram-warn-gb 9999` and printed the warning before the server start while the job still passed. The real run flow (server start, job, output check) was exercised only with the stub; the first real run with the RAM line is the vertical clip run below.

`bash Wan2.2/test_run_options.sh`: **138 passed, 0 failed**, `TEST PASSED`, exit 0 (up from 128 checks). Saved output: `run_attempt_artifacts/ram_warning_check.txt`.

## Old-output cleanup with --keep-last (2026-12-20)

Every run adds PNG frames in `ComfyUI/output/wan_run/` and an MP4 in `Wan2.2/`, so old outputs pile up. `run_gguf_comfyui.sh` now takes `--keep-last N` (default 0 = keep all; a bad value exits 2 with `Invalid --keep-last value`). After each finished job (output check passed and manifest updated), it calls the new helper `cleanup_outputs.py`, which:

- keeps the newest N MP4s (`wan2.2_ti2v_5b_run_*.mp4`) and deletes the rest;
- groups frames in `ComfyUI/output/wan_run/` into frame sets by the run name before the 5-digit frame index (`run_<time>[_suffix]_<index>_.png`), keeps the newest N sets, and deletes the frames of the rest;
- orders each kind by file modification time (newest first);
- never deletes an item whose name contains the current run timestamp (`_<RUN_TS>`), so jobs of one batch do not delete each other.

`--dry-run --keep-last N` prints `Cleanup (keep last N) preview: would remove X old MP4(s) and Y old frame set(s); kept A MP4(s) and B frame set(s).` and deletes nothing. A failed job does not run the cleanup. In the test the output folders are pointed at temp folders with `WAN_KEEP_MP4_DIR` and `WAN_KEEP_FRAMES_DIR` so the real MP4s and frames stay safe; the default folders are `Wan2.2/` and `ComfyUI/output/wan_run/`.

Checked on 2026-12-20 (`test_run_options.sh` section 7m, temp folders and mock stub):

- Helper on 4 old runs, `--keep 2`: removed 2 old MP4s and 2 old frame sets, kept the newest 2 of each; the newest files remained on disk and the oldest were gone.
- Helper with `--keep 1 --protect 20260101_000000`: kept the newest run and the protected older run; removed the other 2.
- `--dry-run --keep-last 2` with 4 old runs: printed the preview line (would remove 2 and 2) and deleted nothing.
- `--keep-last -1`: exit 2, `Invalid --keep-last value`.
- Stub run with `--keep-last 1` on temp folders holding 2 old MP4s and 2 old frame sets: exit 0, `Output check OK`, `Cleanup (keep last 1): removed 1 old MP4(s) and 1 old frame set(s); kept 1 MP4(s) and 1 frame set(s).`, the older old files were gone and the newer old files remained.

After the checks the real output folders still held their 11 MP4s and 30 PNGs. No real generation was made for this step; `--keep-last` was run only with temp folders. `bash Wan2.2/test_run_options.sh`: **149 passed, 0 failed**, `TEST PASSED`, exit 0 (up from 138 checks). Saved output: `run_attempt_artifacts/keep_last_cleanup_check.txt`.

## Light CI check (2026-12-20)

The full option test `test_run_options.sh` needs the installed setup (weights, venv, ComfyUI), so it cannot run on a fresh checkout or in plain CI. I added `ci_check.sh` and a GitHub Actions workflow `.github/workflows/ci.yml` that runs it on push and pull request. The check needs only bash, python3, and the repo files: no model weights, no ComfyUI, no venv, and no GPU. It starts no server and runs no generation. It does:

- `bash -n` on `run_gguf_comfyui.sh`, `cleanup_setup.sh`, `test_run_options.sh`, and `ci_check.sh`;
- `python3 -m py_compile` on `batch_manifest.py`, `cleanup_outputs.py`, `download_ti2v5b_gguf.py`, and `fix_decord_metadata.py`;
- `--dry-run --cpu --preset reel --prompt ...`: checks the preset and settings lines, the poll line, the batch summary preview, and that no manifest file is written;
- `--dry-run` with a prompt file and two seeds: 4 planned jobs, job 4 line, empty negative prompt; a bad preset name exits 2;
- `--emit-workflow` plain (10 nodes, no LoadImage), `--preset reel` (320×576, 9 frames, 8 steps, cfg 5.0), and `--image examples/i2v_input.JPG` (11 nodes, LoadImage linked to `start_image`, size from the image); the JSON is checked for one latent/KSampler/SaveImage node, links to existing nodes, sizes that are multiples of 32, frame counts that are 4n+1, and the expected node values;
- the manifest helper (`key`, `init`, `status`, `update`) and the cleanup helper (`--keep 2` of 3 old runs) in temp folders.

Checked on 2026-12-20: `bash Wan2.2/ci_check.sh` passed **23 of 23**, `CI CHECK PASSED`, exit 0. I also copied only the scripts and `examples/` to a temp folder with no weights, `.venv`, or `ComfyUI`, and it passed 23 of 23 there too. `ci_check.sh` is not part of `test_run_options.sh`; the 149-check suite is unchanged. The GitHub Actions workflow was not run on GitHub, because these commits are local only. Saved output: `run_attempt_artifacts/ci_check.txt`.

## Real vertical clip with the reel preset (2026-12-20)

I made one real vertical clip on CPU with the `reel` preset and a real prompt:

```sh
bash Wan2.2/run_gguf_comfyui.sh --cpu --port 8192 --keep-server --preset reel \
  --manifest /tmp/reel_clip2.json \
  --prompt "A yellow sunflower sways in a gentle breeze in a sunny garden, close-up."
```

- **Result:** exit 0, `STATUS: success`, `OUTPUTS: 9 frames`, summary time 332 s. ComfyUI logged `Prompt executed in 327.35 seconds`; the step bar showed `1/1 [00:48<00:00, 48.69s/it]`. Most of the rest of the time was model load (about 1:30 before the step bar) and VAE decode (about 2:50 after the step).
- **Peak RAM:** `VmHWM` 12,824,980 kB = **12.23 GiB** on the 15.6 GiB VM (sampled during the run: 4.2 → 12.2 → 12.6 GB, flat at 12,824,980 kB from about 2:30 on); `VmRSS` before stop 9,232,076 kB = 8.80 GiB. No out-of-memory kill. The script printed `RAM: 15.1 GiB available of 15.6 GiB total (warning limit 14 GiB).` before the server started.
- **Output check:** `Output check OK: 9 frames, all non-empty, none blank or frozen, MP4 decodes.` The first real run to pass the new blank/frozen check. Frame statistics: average channel standard deviation 9.3–15.5, RGB range 88–132, mean absolute change from the previous frame 1.1–4.7 of 255. No frame is flat and the frames are not identical.
- **Progress output:** `progress: waiting Ns, no sampler step yet ...` every 10 s until 1:30; then `progress: step 0/1 (0%), time left unknown, ?it/s` (tqdm showed `?` before the step finished); then `progress: step 1/1 (100%), left about 0:00, 48.69s/it` every 10 s through the VAE decode until the job ended at job elapsed 5:20. The one-line `left about` estimate is only useful while a step is running; after the last step it stays at 0:00 while decode continues.
- **Outputs:** `wan2.2_ti2v_5b_run_20261220_024249.mp4` (53,458 bytes, sha256 `98ea947bcb15598b963dfe9ed90826019b0ac1e7388538302db60349d0f46b76`; H.264 High, yuv420p, 320×576, 24 fps, 0.375 s, decodes cleanly with ffmpeg 9.0.2) and 9 PNG frames `ComfyUI/output/wan_run/run_20261220_024249_00001_.png` … `_00009_.png`. The manifest in `/tmp` has job 1 `finished`, 9 frames, 332 s. `--keep-last` was not used.
- **Cleanup:** I stopped the server (`kill -TERM 27319`); port 8192 gave 000 and no `main.py --listen` process ran. This time I kept the MP4 and its 9 frames on disk as the clip itself. The job log is local only (`run_attempt_artifacts/run_logs/run_20261220_024249.log`, ignored by git).

**Does it look usable in an edit?** No. I opened frames 1, 5, and 9. Each is a soft, out-of-focus yellow-green blur: a brighter yellow patch in the upper-middle fading to olive-gray at the edges, with a fine diagonal weave pattern. There is no flower head, petal, stem, garden, or breeze motion that I can recognize. Across the 9 frames the yellow area only dims and shifts a little. The clip is 0.375 s long. At 1 step, 320×576, 9 frames on CPU, the output is too rough to use as a sunflower shot; at most it could pass as a blurred yellow/green background plate or a short transition. A usable vertical clip needs more steps (time grows with steps; not tested on CPU for `reel` beyond 1 step) or a GPU (still untested). The `reel` preset is still useful for fast checks, progress and RAM measurements, and rough background plates.

Saved output: `run_attempt_artifacts/reel_clip_20261220.txt` (command, console output, server log lines, RAM samples, MP4 hash and decode, frame statistics, manifest, visual notes, cleanup).

## Evidence on disk (updated 2026-12-20)

Saved check outputs in `Wan2.2/run_attempt_artifacts/` (these are in the pushed fork):
- `weights_check.txt` — `download_ti2v5b_gguf.py --check`: 7 files, 11.60 GB, 5 SHA-256 OK, 2 size OK, exit 0 (24 s at closeout on 2026-12-19; 8.4 s earlier), no manifest write.
- `final_closeout_check.txt` — closeout checks on 2026-12-19 (`download_ti2v5b_gguf.py --check`, `--check`, `--self-test`, `test_run_options.sh` 22/22, `--dry-run` batch, `--check --gpu` expected failure, `cleanup_setup.sh --dry-run`, `pip check`, process/port check) and the console log of the fresh real single CPU run.
- `workspace_restore_check.txt` — workspace restore simulation on 2026-12-19: download (36 s), `--setup-only --cpu` (108 s), `--check` (18.0 s), `--self-test` (19.8 s), and the expected `--check --gpu` failure.
- `preset_check.txt` — CPU preset checks on 2026-12-19: `--dry-run` for `draft`, `standard`, an override, and a bad name; `--emit-workflow`; `--self-test` for both presets; no server.
- `batch_summary_check.txt` — batch summary table checks on 2026-12-19: 4-row `--dry-run` preview, `test_run_options.sh` 24/24 summary lines, real 2-job CPU batch with `--preset draft` (`Batch summary:` table with 5 frames, MP4 paths, and 131 s / 70 s times), and no server after the runs.
- `standard_preset_run_20261219.txt` — weight check, `--check`, and the real single CPU run with `--preset standard` on 2026-12-19 (exit 0, 5 frames, MP4, single-row summary table, 131 s), and no server after the run.
- `manifest_check.txt` — batch manifest and resume checks on 2026-12-19: dry-run preview with a finished job, `test_run_options.sh` 34/34 manifest lines, real CPU run 1 with its manifest JSON, the automatic rerun skip (0.36 s, no server), and no server after the runs.
- `continue_on_error_check.txt` — failed-job summary and `--continue-on-error` checks on 2026-12-20: `test_run_options.sh` 50/50 and the stub-backed fail-single and continue-on-error lines (manifest statuses, partial and full summary rows, no server).
- `warm_preset_times_20261220.txt` — warm second-job preset timings on 2026-12-20: four real CPU runs (`draft` 131 s cold → 70 s warm; `standard` 161 s cold → 131 s warm) with commands, console output, server log lines, MP4 hashes and frame counts, and the cleanup note.
- `size_from_image_run_20261220.txt` — real CPU size-from-image run on 2026-12-20: 100×50 PNG gave 96×64, exit 0, 5 frames, 96×64 MP4, 121 s, manifest fields, and the cleanup note.
- `standard_ram_step_20261220.txt` — standard-preset CPU run on 2026-12-20: 69.22 s step, 509.83 s prompt (512 s script time), 13.78 GiB peak server RSS (VmHWM), sampled memory growth, MP4 hash, manifest, and the cleanup note.
- `output_verification_check.txt` — output verification checks on 2026-12-20: `test_run_options.sh` 72/72 (good output, 0 frames, broken MP4 with the stub; failed-job and continue rows) and the real draft CPU run that printed `Output check OK: 5 frames, all non-empty, MP4 decodes.` in 182 s.
- `reel_preset_run_20261220.txt` — vertical reel preset CPU run on 2026-12-20: dry run, real run (320×576, 9 frames, 271 s script time, 263.54 s prompt, 51.42 s step, 12.42 GiB peak VmHWM), MP4 hash and decode, manifest, cleanup note, and `test_run_options.sh` 78/78 reel checks.
- `poll_timeout_retries_check.txt` — poll timeout and retry checks on 2026-12-20: `test_run_options.sh` 104/104, the new section 7i stub checks (dead server fails fast in 2 s, retries exhausted, flaky submit retried, dry-run poll line, bad option values), and notes.
- `progress_check.txt` — live progress checks on 2026-12-20: `test_run_options.sh` 112/112, the section 7j stub progress lines (1/3, 2/3, 3/3 with time-left), waiting line, job log bar lines, and notes.
- `blank_frozen_frame_check.txt` — blank and frozen frame checks on 2026-12-20: `test_run_options.sh` 128/128, section 7k stub checks (flat gray frames and identical frames fail the output check with exit 1 and a failed manifest row; good frames pass with the new output line), and notes.
- `ram_warning_check.txt` — RAM warning checks on 2026-12-20: `test_run_options.sh` 138/138, section 7l checks (default RAM line, forced warning, off, bad value), the forced warning in the good-output stub run, current MemTotal/MemAvailable, and notes.
- `keep_last_cleanup_check.txt` — old-output cleanup checks on 2026-12-20: `test_run_options.sh` 149/149, section 7m checks (helper keeps newest N MP4s and frame sets, protected run kept, dry-run preview deletes nothing, bad value, stub run deletes older outputs in temp folders), real output counts after the checks, and notes.
- `ci_check.txt` — light CI check on 2026-12-20: `ci_check.sh` 23/23 in the repo and from a temp copy without weights, `.venv`, or `ComfyUI`, with the list of checks and a note that the GitHub Actions workflow was not run on GitHub.
- `reel_clip_20261220.txt` — real vertical clip with `--preset reel` on 2026-12-20 (sunflower prompt): command, console output (RAM line, waiting and step progress lines), server step bar and prompt time (327.35 s), 332 s script time, 12.23 GiB peak VmHWM, MP4 hash/size/decode, frame statistics, manifest, honest visual verdict (soft blur, not usable as a finished shot), and cleanup note.
- `weights_structure.txt` — GGUF magic/version/tensor count/metadata/`patch_embedding.weight` shape; safetensors header entries; JSON parse of the two size-only tokenizer files.
- `mp4_check.txt` — Run 5 MP4 hash, size, and ffmpeg/decord decode (H.264, 256×160, 24 fps, 5 frames, 0.21 s).
- `script_check.txt` — `run_gguf_comfyui.sh --check` and `--check --gpu` output and exit codes.
- `env_check.txt`, `venv_freeze_current.txt`, `venv_restore_packages.txt` — machine, Python/torch/CUDA, imports, `pip check`, decord metadata, installed package freeze, and the restore list.
- `script_test_first_run.txt`, `script_test_final_run.txt`, `full_run_with_mp4.txt` — script test logs and Run 5 script log.
- `bench_measurements.txt`, `bench_server_768x480.txt` — surviving raw CPU benchmark output from 2026-12-18.
- `bench_cpu_run_20261219.txt`, `bench_cpu_<n>_<label>.txt` — output and raw server logs of the five-row benchmark rerun on 2026-12-19.
- `sample_frame_final_env.png`, `sample_frame_medium_320x192.png` — sample frames (256×160 and 320×192, RGB).

Local only (on disk here, not in the pushed fork, because `.gitignore` ignores `*.log`):
- `comfy.log`, `comfy2.log`, `comfy3.log`, `comfy_run.log`, `comfy_run2.log`, `comfy_run3.log` — runs 1–3 logs (versions, load sizes, step bars, prompt totals, status, output list).

Numbers in this report that are **not** in any saved file on disk (they were observed in the run session and their raw log was deleted in cleanup): Run 1 and run 3 peak RSS and free RAM; the setup/total wall-clock times; the Run 4 prompt times (119.21 s, 146.91 s) and exit code 2; the Run 5 prompt time (179.55 s); the temporary imageio-ffmpeg MP4 test; and the 256×160 1-step, 256×160 3-step and 512×320 CPU table rows plus the peaks of the first four rows. Values derived by arithmetic from saved numbers (fixed costs, ratios, 341×, latent tokens) are marked in the text.

## Artifacts kept

Items marked "local only" are on disk in this workspace but are not in the pushed fork. Everything else is tracked in git.

- `Wan2.2/RUN_ATTEMPT.md` — this report
- `Wan2.2/run_attempt_repo.log` — local only (ignored by `*.log`); repo `generate.py` failure output
- `Wan2.2/run_attempt_artifacts/` — `submit_wan.py`, `submit_wan_big.py`, `submit_wan_gpu.py`, `script_test_first_run.txt`, `script_test_final_run.txt`, `full_run_with_mp4.txt` (Run 5), `bench_measurements.txt` and `bench_server_768x480.txt` (raw output of the 2026-12-18 CPU performance measurements), `bench_cpu_run_20261219.txt` and `bench_cpu_1_256x160_5f_1step_cold.txt` … `bench_cpu_5_768x480_5f_1step_cold.txt` (output and raw server logs of the 2026-12-19 five-row rerun), `weights_check.txt`, `weights_structure.txt`, `mp4_check.txt`, `script_check.txt`, `env_check.txt`, `venv_freeze_current.txt`, `venv_restore_packages.txt`, `check_kept_installed_cpu.txt` (flagless `--check --cpu` output on the kept install, 2026-12-19), `venv_freeze_kept_installed.txt` (package list of the kept install, 190 packages), `check_image_selftest.txt` (`--image` checks, 2026-12-19), `setup_only_check.txt` (`--setup-only` check, 2026-12-19), `cleanup_check.txt` (`cleanup_setup.sh` check, 2026-12-19), `image_run_20261219.txt` (real CPU image-to-video run, 2026-12-19), `keep_server_check.txt` (`--keep-server` reuse check, 2026-12-19), `test_all_check.txt` (`test_run_options.sh` check, 2026-12-19), `image_size_selftest.txt` (`--image` size-from-image checks, 2026-12-19), `prompt_seeds_check.txt` (`--prompt-file`/`--seeds` checks, 2026-12-19), `batch_run_20261219.txt` (real CPU 2×2 batch run, 2026-12-19), `final_closeout_check.txt` (final closeout checks and fresh real single run, 2026-12-19), `workspace_restore_check.txt` (workspace restore simulation, rebuild timings, and checks, 2026-12-19), `preset_check.txt` (CPU preset checks, 2026-12-19), `continue_on_error_check.txt` (failed-job summary and `--continue-on-error` checks, 2026-12-20), `warm_preset_times_20261220.txt` (warm second-job preset timings on CPU, 2026-12-20), `size_from_image_run_20261220.txt` (real CPU size-from-image run, 2026-12-20), `standard_ram_step_20261220.txt` (standard-preset CPU peak RAM and step time, 2026-12-20), `output_verification_check.txt` (output verification checks and real CPU run, 2026-12-20), `reel_preset_run_20261220.txt` (vertical reel preset CPU run and reel checks, 2026-12-20) (saved checks described under "Evidence on disk"), `sample_frame_final_env.png`, `sample_frame_medium_320x192.png`; also the six runs 1–3 ComfyUI logs (`comfy.log`, `comfy2.log`, `comfy3.log`, `comfy_run.log`, `comfy_run2.log`, `comfy_run3.log`), local only (ignored by `*.log`)
- `Wan2.2/wan2.2_ti2v_5b_run_20261218_161506.mp4` — local only (ignored by `.gitignore`); MP4 from Run 5 (5 frames, H.264, 256×160, made with the `imageio-ffmpeg` fallback)
- `Wan2.2/Wan2.2-TI2V-5B-GGUF/` — local only (ignored by `.gitignore`); downloaded weights + `manifest.json`
- `Wan2.2/run_gguf_comfyui.sh` — one-command setup and run script (CPU or GPU); only CPU mode was tested, GPU mode is untested
- `Wan2.2/fix_decord_metadata.py` — fixes the decord 0.6.0 dist-info metadata so `pip check` exits 0; `run_gguf_comfyui.sh` runs it automatically on every run
- `Wan2.2/cleanup_setup.sh` — removes ComfyUI, the setup marker, the server log, and the 36 setup packages, reinstalls `opencv-python==4.11.0.86`, and checks the venv against the cleaned baseline; keeps weights, `.venv`, and MP4 files
- `Wan2.2/wan2.2_ti2v_5b_run_20261219_030451.mp4` — local only (ignored by `.gitignore`); MP4 from the real CPU image-to-video run (5 frames, H.264, 256×160)
- `Wan2.2/wan2.2_ti2v_5b_run_20261219_044727_p1_n1_seed42.mp4`, `..._p1_n2_seed7.mp4`, `..._p2_n1_seed42.mp4`, `..._p2_n2_seed7.mp4` — local only (ignored by `.gitignore`); the four MP4s from the real CPU batch run (2 prompts × 2 seeds, 5 frames each, 256×160)
- `Wan2.2/wan2.2_ti2v_5b_run_20261219_120059_p1_n1_seed42.mp4`, `..._p2_n1_seed42.mp4` — local only (ignored by `.gitignore`); the two MP4s from the real 2-job CPU batch with `--preset draft` (5 frames each, 256×160)
- `Wan2.2/wan2.2_ti2v_5b_run_20261219_224755.mp4` — local only (ignored by `.gitignore`); the MP4 from the real CPU run with `--preset standard` (5 frames, 512×320)
- `Wan2.2/wan2.2_ti2v_5b_run_20261219_230159.mp4` — local only (ignored by `.gitignore`); the MP4 from the real CPU run that tested the batch manifest and resume (5 frames, 256×160)
- `Wan2.2/run_attempt_artifacts/manifests/` — local only (ignored by `.gitignore`); default batch manifest folder written by `run_gguf_comfyui.sh`
- `Wan2.2/run_attempt_artifacts/run_logs/` — local only (ignored by `*.log`); per-job server logs from the batch run (one file per job, only that job's log lines)
- `Wan2.2/bench_cpu.py` — reruns the five CPU benchmark rows and saves each raw server log as `run_attempt_artifacts/bench_cpu_<n>_<label>.txt`
- `Wan2.2/test_run_options.sh` — one command that checks the script options (`--check`, `--self-test`, `--emit-workflow` with and without `--image`, `--setup-only`, `cleanup_setup.sh --dry-run`) without a server or a generation
- `Wan2.2/RUN_ON_GPU.md` — GPU steps and one-command options
- `ComfyUI/` — installed at the workspace root for runs 1–5, removed in the 2026-12-18 cleanup, then installed again on 2026-12-19 and kept on CPU with the setup packages (local only, not in git). In this kept state `bash Wan2.2/run_gguf_comfyui.sh --check` (no flags) exits 0 and prints `CHECK PASSED`; no server is left running.

## Reel preset quality fix (2026-12-20)

David saw that the real `reel` clip (332 s on CPU) was a blurry yellow-green wash with no sunflower, because it used 1 step. Task: fix the quality problem, check whether the 1-step setting is the root cause, and test higher step counts on CPU.

**Cause.** Not a clamp. The `reel` preset itself set `P_S=1` and `P_C=1.0` (1 step, cfg 1.0); `--steps N` always reached the KSampler node. The model config (`wan/configs/wan_ti2v_5B.py`) uses `sample_steps = 50`, `sample_guide_scale = 5.0`, and `sample_shift = 5.0`. With 1 step and cfg 1.0, the Euler sampler goes from pure noise to the final image in one step with no guidance, so the picture is a blur.

**Fix.** `reel` now sets 320×576, 9 frames, 8 steps, cfg 5.0 (shift 5.0 default). `draft` and `standard` stay at 1 step, cfg 1.0 as fast smoke checks; `--steps` and `--cfg` still override any preset. The help text, the RAM warning text (measured peaks now `12.4 GiB (draft) to 14.4 GiB (reel at 8 steps)`), `ci_check.sh`, and `test_run_options.sh` expect the new `reel` values.

**Runs on CPU (same prompt: "A yellow sunflower sways in a gentle breeze in a sunny garden, close-up.", seed 42, 320×576, 9 frames).** The workspace restore had removed `.venv`, so I rebuilt it first with `bash run_gguf_comfyui.sh --setup-only` (8.1 GB). The machine has 15.6 GiB RAM. Peak RAM is the server VmHWM from `/proc/<pid>/status` (it includes mapped weight file pages; `free -m` showed about 6.5 GB used).

| Run | Steps, cfg | Server | Time | Peak RAM | Clip | Look |
|---|---|---|---|---|---|---|
| 0 (old default) | 1, 1.0 | cold | 332 s | 12.23 GiB | 0.375 s, 53,458 B | soft yellow-green blur, no flower (not usable) |
| 1 | 4, 1.0 | cold start | 362 s (45.75 s step) | 14.27 GiB | 0.375 s, 64,524 B | abstract yellow/olive blocks, no flower (not usable) |
| 2 | 8, 5.0 | warm (reused) | 692 s (683 s prompt, 73.80 s step) | 14.40 GiB | 0.375 s, 48,383 B | clear sunflower close-up, soft and oversaturated, small sway |

Run 2 is `wan2.2_ti2v_5b_run_20261220_121429.mp4` (9 frames in `ComfyUI/output/wan_run/run_20261220_121429_*.png`); run 1 is `wan2.2_ti2v_5b_run_20261220_120555.mp4`. All runs exited 0 and passed the output check (`Output check OK: 9 frames, all non-empty, none blank or frozen, MP4 decodes.`). Lowest `MemAvailable` in run 2 was 6.2 GiB during VAE decode; `free -m` showed about 6.5 GB used, so the run stayed inside the 15.6 GiB RAM limit.

**Verdict.** Run 2 shows a sunflower: yellow petals, a brown and orange seed center, a stem, and a soft green garden background. I opened frames 1, 3, 5, 7, and 9 (`run_attempt_artifacts/reel_8step_contact.png`). The flower head is clear. The petals and stem shift a little between frames (small sway; mean frame-to-frame pixel difference 7.41 of 255), and the clip is only 0.375 s. The image is soft and oversaturated like a painting, not photoreal. It is usable as a short vertical sunflower shot, not as a sharp, photoreal, or long clip. Run 1 shows that more steps with cfg 1.0 alone are not enough; cfg 5.0 (guidance) matters too.

Run 2 used `--steps 8 --cfg 5.0` explicitly, which equals the new preset values; `--dry-run` and `--emit-workflow --preset reel` confirm the preset itself now emits 8 steps, cfg 5.0. Full evidence: `run_attempt_artifacts/reel_more_steps_20261220.txt`.

**Tests.** `bash ci_check.sh`: 23 passed, 0 failed (`CI CHECK PASSED`). `bash test_run_options.sh`: 149 passed, 0 failed (`TEST PASSED`, exit 0). Both ran after the preset change.

**Still limited on CPU.** 50 steps (the model config value) would take about 50 × 74 s = 62 min of sampling plus VAE decode and was not run. A cold 8-step run adds the model load time. Resolution is 320×576, the clip is 9 frames (0.375 s), and the look is soft and oversaturated. `draft` and `standard` still output a blur because they use 1 step (pass `--steps`/`--cfg` for better output). GPU mode is still untested.

## Draft and standard preset fix (2026-12-20)

After the `reel` fix, `draft` (256×160, 5 frames) and `standard` (512×320, 5 frames) still used 1 step, cfg 1.0. Task: fix both presets so they do not give blurry clips, test `draft` with the same sunflower prompt and seed 42 (at most two `draft` runs), and if time allows run one 6-step, cfg 5.0 test.

**Runs on CPU.** Same prompt, seed 42, shift 5.0. Peak RAM is server VmHWM from `/proc/<pid>/status` (except where noted).

| Run | Settings | Server | Time | Peak RAM | Clip | Look |
|---|---|---|---|---|---|---|
| draft 1 | 256×160, 5 frames, 4 steps, cfg 5.0 | cold | 271 s (34.94 s step) | 10.38 GiB | 17,591 B, 5 frames | abstract yellow/green blocks, no flower (not usable) |
| draft 2 | 256×160, 5 frames, 6 steps, cfg 5.0 | cold | 311 s (33.41 s step) | 11.60 GiB | 21,093 B, 5 frames | abstract yellow/olive blocks, no flower (not usable) |
| 6-step test | 320×576, 9 frames, 6 steps, cfg 5.0 | warm (reused) | 552 s (74.81 s step) | 11.6 GiB (VmHWM; own VmRSS peak 11.51 GiB) | 60,132 B, 9 frames | clear sunflower close-up, small sway (usable) |
| reel (kept) | 320×576, 9 frames, 8 steps, cfg 5.0 | warm (reused) | 692 s (73.80 s step) | 14.40 GiB | 48,383 B, 9 frames | clear sunflower close-up, small sway (usable) |

All runs exited 0 and passed the output check. Lowest free RAM in the 6-step run was 5.94 GiB. Both `draft` runs at 256×160 were blurry (frames 1, 3, 5 opened: no flower). The 6-step, cfg 5.0 run at 320×576 (`wan2.2_ti2v_5b_run_20261220_133530.mp4`, frames `run_20261220_133530_*.png`) shows yellow petals, a detailed brown seed center, a stem, and a soft green background; it looks as clear as the 8-step clip and is 140 s faster (552 s vs 692 s), with a little more sway (mean frame-to-frame pixel difference 11.92 of 255 vs 7.41). The two blurry `draft` runs are kept as `wan2.2_ti2v_5b_run_20261220_132252.mp4` (4 steps) and `wan2.2_ti2v_5b_run_20261220_132916.mp4` (6 steps).

The clear 9-frame sunflower clip (60,132 B) can be downloaded from the fork at `run_attempt_artifacts/sunflower_9f.mp4`.

**Fix.** `draft` now sets 320×576, 9 frames, 6 steps, cfg 5.0 (the tested-clear 6-step setting, faster than the 8-step `reel`). `standard` now sets 512×320, 5 frames, 8 steps, cfg 5.0 (same steps and cfg as `reel`; not run with the new values). `reel` stays 320×576, 9 frames, 8 steps, cfg 5.0. The RAM warning text is now `11.6 GiB (draft at 6 steps) to 14.4 GiB (reel at 8 steps)` (was 12.4 GiB draft). The help text, README.md, EXAMPLES.md, RUN_ON_GPU.md, and `test_run_options.sh` were updated. `test_run_options.sh` now also checks `--dry-run` and `--emit-workflow` for the `draft` and `standard` presets.

**Tests.** `bash ci_check.sh`: 23 passed, 0 failed (`CI CHECK PASSED`, exit 0). `bash test_run_options.sh`: 157 passed, 0 failed (`TEST PASSED`, exit 0; up from 149 checks). Full evidence: `run_attempt_artifacts/draft_standard_presets_20261220.txt`.

**Still limited on CPU.** `draft` is no longer a tiny, fast smoke check: it is a 9-minute vertical clip on this CPU VM. 256×160 gave blurry clips at 4 and 6 steps, cfg 5.0, so the small size was dropped from `draft`. `standard` (512×320, 5 frames, 8 steps, cfg 5.0) was not run with the new values. 50 steps and GPU mode were not run.

## Standard preset test (2026-12-20)

Task: run `standard` with its new values (512×320, 5 frames, 8 steps, cfg 5.0) on the same sunflower prompt and seed 42, check the frames, raise steps if blurry (up to two more runs), compare it with `reel`, and change it to the clear 6-step setting if it is not worth its cost.

**Runs on CPU.** Same prompt, seed 42, shift 5.0. Peak RAM is server VmHWM from `/proc/<pid>/status`.

| Run | Settings | Server | Time | Peak RAM | Clip | Look |
|---|---|---|---|---|---|---|
| standard 1 | 512×320, 5 frames, 8 steps, cfg 5.0 | cold | 591 s (55.24 s step) | 11.60 GiB | 20,377 B, 5 frames | soft sunflower: petals and a smooth brown seed blob, no detail (blurry) |
| standard 2 | 512×320, 5 frames, 12 steps, cfg 5.0 | cold | 812 s (54.83 s step) | 11.59 GiB | 44,691 B, 5 frames | clear sunflower: yellow petals, dark brown seed center with fine seed texture, green background; petals slightly motion-blurred |

Both runs exited 0 and passed the output check. Lowest free RAM: 5.62 GiB (8 steps) and 5.76 GiB (12 steps). Frames 1, 3, and 5 were opened for each run. Files: `wan2.2_ti2v_5b_run_20261220_135529.mp4` (8 steps, frames `run_20261220_135529_*.png`) and `wan2.2_ti2v_5b_run_20261220_140700.mp4` (12 steps, frames `run_20261220_140700_*.png`).

**Comparison with `reel` and cost.** `reel` at 8 steps, cfg 5.0 gave a clear 9-frame, 320×576 clip in 692 s on a warm server (14.40 GiB peak RAM). The 6-step setting gave a clear 9-frame, 320×576 clip in 552 s on a warm server (11.6 GiB peak RAM). `standard` at 12 steps gave a clear 5-frame, 512×320 clip in 812 s on a cold server (about 750 s warm); it is landscape, but it gives fewer frames (5 vs 9; 0.208 s vs 0.375 s at 24 fps) in more time than `reel`, and less than half the frames per second. It is not better per second than `reel` or the 6-step setting, so it is not worth its cost.

**Fix.** `standard` now sets 320×576, 9 frames, 6 steps, cfg 5.0, the same as `draft`. Final presets: `draft` 320×576, 9 frames, 6 steps, cfg 5.0; `standard` 320×576, 9 frames, 6 steps, cfg 5.0; `reel` 320×576, 9 frames, 8 steps, cfg 5.0. The help text, README.md, EXAMPLES.md, RUN_ON_GPU.md, and `test_run_options.sh` were updated to match.

**Tests.** `bash ci_check.sh`: 23 passed, 0 failed (`CI CHECK PASSED`, exit 0). `bash test_run_options.sh`: 157 passed, 0 failed (`TEST PASSED`, exit 0). Full evidence: `run_attempt_artifacts/standard_preset_20261220.txt`.

**Still limited on CPU.** `draft` and `standard` are now the same setting (320×576, 9 frames, 6 steps, cfg 5.0); no preset gives a 512×320 landscape clip that is worth its cost on this CPU. 50 steps and GPU mode were not run.

## Reel 6-step test with a new prompt (2026-12-20)

Task: test whether `reel` can drop to 6 steps. Run `reel` at 6 steps (320×576, 9 frames, cfg 5.0) with a new prompt (not the sunflower), check the frames for clarity, compare it with the 8-step sunflower clip, and keep 8 steps if 6 steps is worse on the new prompt.

**Runs on CPU.** Prompt for both new runs: "A red sports car drives slowly along a winding mountain road, side view." Seed 42, shift 5.0, port 8192, cold server each time (the server was stopped between the runs). Peak RAM is server VmHWM from `/proc/<pid>/status`.

| Run | Settings | Server | Time | Peak RAM | Clip | Look |
|---|---|---|---|---|---|---|
| reel 6 steps | 320×576, 9 frames, 6 steps, cfg 5.0 | cold | 702 s (76.88 s step) | 11.56 GiB | 168,397 B, 9 frames | smear of colorful blocks, red band and dark circle near the bottom, no recognizable car (very blurry) |
| reel 8 steps | 320×576, 9 frames, 8 steps, cfg 5.0 | cold | 811 s (76.40 s step) | 11.54 GiB | 175,192 B, 9 frames | red car body and wheel a little more defined at the bottom, rest still a smear, no recognizable road or mountain scene (blurry) |

Both runs exited 0 and passed the output check. Lowest free RAM: 5.37 GiB (6 steps) and 5.93 GiB (8 steps). Frames 1, 3, 5, 7, and 9 were opened for both runs (`run_attempt_artifacts/reel_6step_car_contact.png`, `reel_8step_car_contact.png`), and frames 1 and 5 at full size. Frame-to-frame mean abs diff was 16.85 of 255 for 6 steps and 16.83 for 8 steps (more change than the sunflower clip's 7.41, and the changes are mostly smearing). Files: `wan2.2_ti2v_5b_run_20261220_150843.mp4` (6 steps, frames `run_20261220_150843_*.png`) and `wan2.2_ti2v_5b_run_20261220_152218.mp4` (8 steps, frames `run_20261220_152218_*.png`).

**Comparison and verdict.** On the sunflower prompt, 6 steps (552 s warm, 11.6 GiB) and 8 steps (692 s warm, 14.40 GiB) both gave a clear clip. On the car prompt, 6 steps gave a smear and was not clear. The same prompt at 8 steps also gave a smear, only slightly more defined, so the blur comes from the prompt plus the small, few-step CPU setting, not from 6 steps alone. 6 steps is not proven clear for other prompts, so `reel` stays at 8 steps. `draft`, `standard`, and `reel` do not use one setting.

**Change.** No preset value changed: `draft` 320×576, 9 frames, 6 steps, cfg 5.0; `standard` 320×576, 9 frames, 6 steps, cfg 5.0; `reel` 320×576, 9 frames, 8 steps, cfg 5.0. The help text, README.md, EXAMPLES.md, RUN_ON_GPU.md, and this file now state that the 6-step setting is only proven clear on the sunflower prompt. The `test_run_options.sh` checks still match the presets (unchanged).

**Tests.** `bash ci_check.sh`: 23 passed, 0 failed (`CI CHECK PASSED`, exit 0). `bash test_run_options.sh`: 157 passed, 0 failed (`TEST PASSED`, exit 0). Full evidence: `run_attempt_artifacts/reel_6step_test_20261220.txt`.

**Still limited on CPU.** A short prompt with one clear subject can still come out as a smear at both 6 and 8 steps (the car prompt). Only the sunflower prompt is proven clear. 50 steps and GPU mode were not run.

## Longer clips: 17 and 33 frames (2026-12-20)

Task: find out whether longer clips work on this CPU. Run 320×576, 6 steps, cfg 5.0 with the sunflower prompt at 17 frames; if 17 frames stays clear and the time is reasonable, run 33 frames at the same settings. Say plainly what the longest usable shot is.

**Runs on CPU.** Prompt for both: "A yellow sunflower sways in a gentle breeze in a sunny garden, close-up." Seed 42, shift 5.0, port 8192, cold server each time (the script stops the server when a run ends). Peak RAM is server VmHWM from `/proc/<pid>/status`.

| Run | Settings | Server | Time | Peak RAM | Lowest free RAM | Clip | Look |
|---|---|---|---|---|---|---|---|
| 17 frames | 320×576, 17 frames, 6 steps, cfg 5.0 | cold | 952 s = 15.9 min (110.56 s step; decode about 2 min) | 11.57 GiB | 5.25 GiB | 122,965 B, 17 frames, 0.708 s at 24 fps | bright, saturated sunflower close-up, visible petals, small sway; stable over all 17 frames, softer and more overexposed than the 9-frame clip (usable) |
| 33 frames | 320×576, 33 frames, 6 steps, cfg 5.0 | cold | 1713 s = 28.6 min (200.30 s step; decode about 6.5 min) | 11.56 GiB | 5.56 GiB | 153,765 B, 33 frames, 1.375 s at 24 fps | flower in the first few frames, then drifts into yellow-green smears with horizontal streaks (about frames 6–30), some petal shapes return in the last 3 frames (not usable) |

Both runs exited 0 and passed the output check. Frames 1, 5, 9, 13, and 17 were opened for the 17-frame run, and frames 1, 9, 17, 25, and 33 for the 33-frame run (`run_attempt_artifacts/long_17f_contact.png`, `long_33f_contact.png`), plus all frames in grids (`long_17f_all_frames.png`, `long_33f_all_frames.png`). Frame-to-frame mean abs diff was 7.36 of 255 for 17 frames (avg) and 5.15 for 33 frames. Sharpness (Laplacian variance) stayed between 120 and 239 over all 17 frames. For 33 frames it was 46–67 in frames 1–6, then dropped to 3–26 for frames 7–30, and rose to 31–84 in frames 31–33. Files: `wan2.2_ti2v_5b_run_20261220_154255.mp4` (17 frames, `run_20261220_154255_*.png`) and `wan2.2_ti2v_5b_run_20261220_160105.mp4` (33 frames, `run_20261220_160105_*.png`).

The clear 17-frame sunflower clip (122,965 B) can be downloaded from the fork at `run_attempt_artifacts/long_preset_sunflower_17f.mp4`.

**Verdict and limit.** The longest usable shot on this CPU is 17 frames = 0.708 s at 24 fps, at 320×576, 6 steps, cfg 5.0. It takes 952 s (15.9 min) on a cold server (warm reuse saves the 2–3 min model load) and 11.57 GiB peak RAM. It is softer and more overexposed than the 9-frame clips (0.375 s, 552 s warm, 11.6 GiB). 33 frames = 1.375 s is not usable at 6 steps: it drifts into mush in the middle and took 1713 s (28.6 min). Higher steps at 33 frames were not tested. Peak RAM stayed about the same (11.57 and 11.56 GiB), so time grows faster than RAM with frame count (112 s/it at 17 frames, 200 s/it at 33 frames).

**Change.** No preset was changed. A `long` preset at 320×576, 17 frames, 6 steps, cfg 5.0 (0.7 s, about 16 min cold) is proposed as an option; it was not added in this step. Full evidence: `run_attempt_artifacts/long_clips_20261220.txt`.

## Image-to-video test (2026-12-20)

Task: make one 320×576 still image, run image-to-video from it at 320×576, 9 frames, 6 steps, cfg 5.0 with a small motion prompt ("petals sway gently") and a big one ("camera pushes in and the flower turns"), same seed. Check whether the subject stays and whether it moves. Compare with the text-only clip of the same prompt.

**Still image.** `run_attempt_artifacts/i2v_start_sunflower_320x576.png`, copied from frame 1 of the 6-step sunflower clip (`ComfyUI/output/wan_run/run_20261220_133530_00001_.png`, 320×576 RGB): a clear sunflower with yellow petals, a brown seed center, a green stem, and a soft green background. No outside image service.

**How to run image-to-video on CPU.** Add `--image` to a normal run. The script copies the file to `ComfyUI/input/`, adds a `LoadImage` node, and links it to the video latent as the first frame (`start_image`). A preset sets 320×576, 9 frames, 6 steps, cfg 5.0; the still is already 320×576, so no resize is needed.

```sh
# from the fork root; about 11 min cold on this CPU VM
bash run_gguf_comfyui.sh --cpu --preset draft \
  --image run_attempt_artifacts/i2v_start_sunflower_320x576.png \
  --prompt "petals sway gently" --seed 42 --port 8192
```

**Runs on CPU.** Seed 42, shift 5.0, port 8192, 320×576, 9 frames, 6 steps, cfg 5.0. Peak RAM is server VmHWM from `/proc/<pid>/status`.

| Run | Mode and prompt | Server | Time | Peak RAM | Lowest free RAM | Clip | Look |
|---|---|---|---|---|---|---|---|
| A | image-to-video, "petals sway gently" | cold | 673 s = 11.2 min (75.91 s step) | 11.54 GiB | 5.67 GiB | 68,169 B, 9 frames | frame 1 is the still; from frame 2 the same sunflower is crisp and sharp (new clean render), petals and head shift a little (small sway) |
| B | image-to-video, "camera pushes in and the flower turns" | warm (reused) | 632 s = 10.5 min (78.48 s step) | 11.54 GiB | 5.28 GiB | 37,548 B, 9 frames | same soft sunflower as the still, only tiny shifts; no visible push-in or turn (near-freeze) |
| C | text-only, "petals sway gently" | cold | 662 s = 11.0 min (77.32 s step) | 11.53 GiB | 5.38 GiB | 52,910 B, 9 frames | abstract pale cream and green leaf-like petals radiating from a center; no sunflower |

All runs exited 0 and passed the output check. Frames 1, 3, 5, 7, and 9 were opened for runs A and B (`i2v_small_contact.png`, `i2v_big_contact.png`, with the still at left), plus frames 2 and 9 of run A and 5 and 9 of run B at full size. For run C, frames 1, 5, and 9 were opened (`i2v_text_only_contact.png`). Numbers: frame 1 of runs A and B is almost the still (mean abs diff 0.86 of 255). Run A: frame-to-frame mean abs diff avg 9.21 of 255; sharpness (Laplacian variance) rises from 34.8 (still) and 33.6 (frame 1) to 146–390 from frame 2. Run B: frame-to-frame avg 1.96 of 255; sharpness stays 32–35 (as soft as the still). Run C: frame-to-frame avg 8.19; sharpness 126–152. The 9-frame sunflower clip with the full text prompt (warm, 6 steps) took 552 s, 11.6 GiB peak, and had frame-to-frame avg 11.92. Files (MP4s are local only, ignored by git): `run_attempt_artifacts/wan2.2_ti2v_5b_run_20261220_163536.mp4` (run A, frames `run_20261220_163536_*.png`), `run_attempt_artifacts/wan2.2_ti2v_5b_run_20261220_164800.mp4` (run B, frames `run_20261220_164800_*.png`), `run_attempt_artifacts/wan2.2_ti2v_5b_run_20261220_170026.mp4` (run C, frames `run_20261220_170026_*.png`).

**Answers.** Does it keep the same subject as the still? Yes, in both image-to-video runs, in every frame: the same sunflower, framing, seed center, and stem. Does it move? With "petals sway gently", yes: a small sway and head turn, with a sudden sharpness jump from frame 1 to frame 2. With "camera pushes in and the flower turns", barely: frame-to-frame change 1.96 vs 9.21, no visible push-in or turn. The prompt wording did not control the amount of motion here. Text-only with the same short prompt gave an abstract plant pattern, not a sunflower.

**Reliability and time cost.** A still plus a short motion prompt is more reliable for keeping a chosen subject and framing: the still fixes the subject, so two or three words of motion are enough, while text-only needs a full subject prompt (the earlier full sunflower prompt worked, but the short one did not). It is not more reliable for controlling how much it moves: the small prompt moved more than the big one. Time cost: none. Image-to-video took 673 s cold and 632 s warm at the same settings; text-only took 662 s cold for the same short prompt (552 s warm for the full sunflower prompt in an earlier session). Peak RAM stayed 11.53–11.54 GiB in all runs, the same as text-only (11.6 GiB).

**Change.** No preset was added or changed. Full evidence: `run_attempt_artifacts/i2v_test_20261220.txt`.

## Prompt test set: person, product, food, room (2026-12-20)

Task: run four short prompts (a person talking, a product on a table, food, a room) at 320×576, 9 frames, 6 steps, cfg 5.0, seed 42, to learn what the model does well and badly on this CPU. Run 1 used a cold server; runs 2–4 reused it warm. No run was skipped (all were far under 25 minutes).

**Runs on CPU.** Preset draft (320×576, 9 frames, 6 steps, cfg 5.0), seed 42, shift 5.0, port 8192. Peak RAM is server VmHWM from `/proc/<pid>/status`, sampled every 10 s over all four runs on one kept server.

| Run | Prompt | Server | Time | Clip | Clarity, motion, drift |
|---|---|---|---|---|---|
| 1 | "A woman talks to the camera, close-up." | cold | 651 s = 10.9 min (77.65 s step) | 53,360 B, 9 frames | A woman's face fills the frame: eyes, nose, red lips clear; edge smears at left and lower left; soft, not mush. Small head and eye shifts, but the mouth stays closed (she does not talk). Same face over all 9 frames, no break. |
| 2 | "A red coffee mug sits on a wooden table." | warm | 571 s = 9.5 min (70.87 s step) | 61,163 B, 9 frames | A giant red mug with a white rim fills the frame on a yellow-brown wooden surface. Recognizable, but pure-red over-saturated with blocky, pixel-like edges. Small flicker, mostly still. Stays a red cup in all 9 frames. |
| 3 | "A fresh apple on a white plate." | warm | 621 s = 10.4 min (73.97 s step) | 32,265 B, 9 frames | A red and yellow striped apple with a stem on a pale plate against a bright white background. Cleanest clip of the set: clearly an apple, clean colors, no edge smear. Very small shimmer (almost a still photo). Stable over all 9 frames. |
| 4 | "A small bedroom with a window and a bed." | warm | 582 s = 9.7 min (71.01 s step) | 61,899 B, 9 frames | A jumble of vertical panels: a tall ribbed white column, a blue-framed glass panel, a dark window-like rectangle, a teal angle at the bottom. No clear bed; layout makes no sense. Shapes wobble and warp; by frame 9 the top turns orange. Does not settle into a bedroom. |

All runs exited 0 and passed the output check. Server peak VmHWM over the four runs: 12,118,084 kB = 11.56 GiB; lowest free RAM 5,689,852 kB = 5.43 GiB. Frame-to-frame mean abs diff: person 6.66 of 255 (sharpness 88–178), mug 7.13 (147–177), apple 2.57 (6–10; low because the background is flat white), room 9.52 (529–643). Frames 1, 3, 5, 7, and 9 were opened for each run (`prompts_person_contact.png`, `prompts_mug_contact.png`, `prompts_food_contact.png`, `prompts_room_contact.png`), plus frames 1 and 9 of the person and room clips and frame 5 of the mug clip at full size. Clips (local only, ignored by git): `run_attempt_artifacts/wan2.2_ti2v_5b_run_20261220_171704.mp4` (person), `run_attempt_artifacts/wan2.2_ti2v_5b_run_20261220_172806.mp4` (mug), `run_attempt_artifacts/wan2.2_ti2v_5b_run_20261220_173738.mp4` (apple), `run_attempt_artifacts/wan2.2_ti2v_5b_run_20261220_174800.mp4` (room). Frames: `ComfyUI/output/wan_run/run_20261220_171704_*.png`, `run_20261220_172806_*.png`, `run_20261220_173738_*.png`, `run_20261220_174800_*.png`.

**Verdict.** At 320×576, 9 frames, 6 steps, cfg 5.0, the model handles single-object close-ups with a plain background best: the apple on a white plate is the cleanest clip so far, and the red mug on a wooden table is recognizable though over-saturated and blocky. A single face close-up also works: clear eyes and lips, though soft with edge smears. Static or near-static shots keep the subject stable over all 9 frames. Motion is small in all four clips, and prompt words like "talks" do not make a mouth move. It fails or is weak on wide or multi-object scenes like a bedroom (a warped jumble of panels, no clear bed, drifts over the 9 frames), on fine color and edges (pure red, blocky edges), and on controlling motion from text. As earlier tests showed, the prompt also needs a clear subject noun: a short phrase without one ("petals sway gently") gave an abstract pattern. No preset was changed. Full evidence: `run_attempt_artifacts/prompts_test_20261220.txt`.

## Batch clips from a shot list (2026-12-20)

`tools/batch_clips.py` runs several short clips from one shot list file without watching each run. It uses only the Python standard library. The shot list is plain text (one shot per line: `id | prompt | optional still image path | optional seed | optional preset`; blank lines and `#` lines are skipped) or JSON (a list of objects with `id`, `prompt`, and optional `image`, `seed`, and `preset`). With a preset, the shot runs through `run_gguf_comfyui.sh --preset NAME`; without one it uses 320×576, 9 frames, 6 steps, cfg 5.0. From the fork root, run `python3 tools/batch_clips.py --list tools/shot_list_sample.txt --out batch_out/sample`. Each shot runs through `run_gguf_comfyui.sh` at the tested clear setting (320×576, 9 frames, 6 steps, cfg 5.0) with the seed from the list (default 42), one at a time. The first shot starts the ComfyUI server; the script keeps it warm for the remaining shots and stops it at the end (also on error or Ctrl+C). It writes `<number>_<id>.mp4` (for example `01_apple.mp4`), that shot's frames in `frames/<number>_<id>/`, and the full run output in `logs/<number>_<id>.log`, prints one line per shot with its time, and exits 1 if any shot fails (the rest still run). Options: `--list` and `--out` (required), `--port` (default 8192), `--mode cpu|gpu` (default cpu). The `batch_out*/` output folder is ignored by git.

**Real two-shot test (2026-12-20).** Sample list `tools/shot_list_sample.txt`: shot 1 `apple` with the prompt "A fresh apple on a white plate." seed 42 (cold server); shot 2 `sunflower_i2v` with the prompt "petals sway gently" and the still `run_attempt_artifacts/i2v_start_sunflower_320x576.png`, seed 42 (warm reused server). Both shots exited 0 and passed the output check (`Output check OK: 9 frames, all non-empty, none blank or frozen, MP4 decodes.`). Shot 1: wall time 660 s (11.0 min; job time 651 s), clip `01_apple.mp4` (32,265 B, 9 frames). Shot 2: wall time 602 s (10.0 min; job time 602 s), clip `02_sunflower_i2v.mp4` (68,169 B, 9 frames). The script stopped the server at the end (PID 20583); `pgrep` found no ComfyUI server after the run. Sample output is kept in `batch_out/sample/` (clips, `frames/01_apple/`, `frames/02_sunflower_i2v/`, and `logs/`), local only and ignored by git. Full evidence: `run_attempt_artifacts/batch_clips_20261220.txt`. No preset was changed.

## CPU cost note and the long preset (2026-12-20)

Added `CPU_COST.md`, a short honest cost note for a CPU-only machine. It says when the model is worth using (single-object close-ups with a plain background, a single face close-up, short motion accents inside a cut, a still plus two or three motion words, and batch runs hidden between other work) and when it is not (wide or multi-object scenes, long shots, real motion from text, sharp or photoreal detail, tight time or RAM). It has a plain summary paragraph and a table of measured runs: 9 frames at 6 steps took 552 s warm or 571–673 s cold and 702 s for the car smear, with 11.6 GiB peak RAM; 9 frames at 8 steps took 692 s warm with 14.4 GiB; 17 frames at 6 steps took 952 s cold (15.9 min) with 11.57 GiB; 33 frames at 6 steps took 1713 s cold (28.6 min) and drifted into mush. It also explains fitting the clips into a reel as 0.4–0.7 s motion accents with the slow wait hidden.

**Preset change.** Added the `long` preset next to the others in `run_gguf_comfyui.sh`: `long) P_W=320; P_H=576; P_L=17; P_S=6; P_C=5.0`. It is the tested 17-frame setting (0.708 s at 24 fps, 952 s cold, 11.57 GiB peak RAM, softer and more overexposed than the 9-frame clips; 33 frames fails). The `--preset` help text, the unknown-preset message, `README.md`, `EXAMPLES.md`, `RUN_ON_GPU.md`, and `test_run_options.sh` (dry-run and `--emit-workflow` checks for `long`, 161 checks now) were updated. Final presets: `draft` 320×576, 9 frames, 6 steps, cfg 5.0; `standard` 320×576, 9 frames, 6 steps, cfg 5.0; `long` 320×576, 17 frames, 6 steps, cfg 5.0; `reel` 320×576, 9 frames, 8 steps, cfg 5.0. The RAM warning text is unchanged (11.6 GiB draft at 6 steps to 14.4 GiB reel at 8 steps; the 17-frame run measured 11.57 GiB).

**Checks.** `bash run_gguf_comfyui.sh --dry-run --cpu --preset long` prints `Preset: long (320x576, 17 frames, 6 step(s), cfg 5.0)` and `Settings: 320x576, 17 frames, 6 steps, cfg 5.0, shift 5.0`. `bash ci_check.sh`: 23 passed, 0 failed (`CI CHECK PASSED`, exit 0). `bash test_run_options.sh`: 161 passed, 0 failed (`TEST PASSED`, exit 0; up from 157 checks). No ComfyUI server was running after the checks.

## Long preset end-to-end test (2026-12-20)

Gap: the `long` preset was added from the earlier `draft --length 17` measurement, but nobody had run it through the real script path as a preset. Task: run it once directly with the real entry point and once through `tools/batch_clips.py`, using the apple prompt that worked at 9 frames ("A fresh apple on a white plate."), and compare.

**Preset pass-through in `tools/batch_clips.py`.** The shot list now takes an optional preset: in plain text it is the 5th field (`id | prompt | image | seed | preset`), in JSON it is `"preset"`. Existing 2- to 4-field text lists still work exactly as before (default 320×576, 9 frames, 6 steps, cfg 5.0). With a preset, the script passes `--preset NAME` to `run_gguf_comfyui.sh` instead of explicit size/steps. The one-shot test list was `apple_long | A fresh apple on a white plate. | | 42 | long`. The batch log shows the preset reached the worker: `[wan-run] Preset: long (320x576, 17 frames, 6 step(s), cfg 5.0)` and `Submitting: 320x576, 17 frames, 6 steps, cfg 5.0, shift 5.0, seed 42`. So `long` is 17 frames and 6 steps through the batch path.

**Runs on CPU.** Both used 320×576, 17 frames, 6 steps, cfg 5.0, seed 42, cold server. Peak RAM is server VmHWM from `/proc/<pid>/status`.

| Run | Entry point | Server | Job time | Wall time | Per frame (wall) | Peak RAM | Lowest free RAM | Output |
|---|---|---|---|---|---|---|---|---|
| Direct | `bash run_gguf_comfyui.sh --cpu --preset long ... --keep-server` | cold | 1022 s (115.15 s step) | about 1098 s = 18.3 min | 64.6 s | 11.59 GiB | 5.66 GiB | 17 frames, MP4 104,918 B, sha256 b86a44d1…c5a6 |
| Batch | `python3 tools/batch_clips.py --list /tmp/long_apple_list.txt --out batch_out/long_apple` | cold (script started and stopped it) | 962 s (112.85 s step) | 973 s = 16.2 min | 57.2 s | 11.55 GiB | 5.12 GiB | 17 frames, MP4 104,918 B, sha256 b86a44d1…c5a6, frames in `batch_out/long_apple/frames/01_apple_long/` |

Both runs exited 0 and passed the output check (`Output check OK: 17 frames, all non-empty, none blank or frozen, MP4 decodes.`).

**Comparison.** The clips are the same: all three MP4 files (direct run, batch run, and a cached repeat) have the same size (104,918 B) and the same SHA-256 (`b86a44d1d2c1668290d72791ff2de8155c6502d2566cc20e396b5c7131d3c5a6`), and the PNG frames are pixel-identical (frames 1, 9, and 17 compared: max abs diff 0). The raw PNG file hashes differ because ComfyUI writes metadata (workflow and output name) into each PNG, but the images are the same. Wall time differs: 1098 s direct vs 973 s batch (125 s, 2.1 min). The logs show why: this session ran slightly slower during the direct run (step 1: 120.95 s/it vs 119.21 s/it; last step: 115.15 s/it vs 112.85 s/it; job elapsed at the end of sampling 16:50 vs 15:50). The RAM difference (11.59 vs 11.55 GiB) is the same model memory with different sampling windows. Batch output is deterministic for the same seed.

**Cache note.** A first batch attempt reused the just-finished direct run's kept server with the same prompt, seed, and settings. ComfyUI returned the cached workflow result in 11 s (job) instead of running again, with the same MP4 sha256. Because of that, the batch test was rerun on a cold server (real run, 973 s) and the report uses that. A repeat of the exact same shot on the same warm server is a cache hit, not a new generation.

**Clip verdict.** The 17-frame apple clip is NOT clean: it is a washed-out pink and cream image with a soft red blob in the middle, horizontal magenta banding, and blur; it does not read as a clear apple (mean RGB frame 1 [251, 212, 192], frame-to-frame mean abs diff avg 4.62 of 255, sharpness 30–135). Across all 17 frames it stays the same washed-out scene (no drift into another subject), but it is not usable for a reel intro or out point. By contrast, the 17-frame sunflower clip from the earlier test (same size, 6 steps) stayed a clear, soft sunflower over all 17 frames and is usable as a soft accent. So the `long` preset works mechanically through both entry points, but 17 frames at 6 steps is not reliable for every prompt: the 9-frame apple was clean, the 17-frame apple was not. Check the frames before using a 17-frame clip.

**Cost of the extra length.** 9 frames of the apple took 660 s wall (651 s job). 17 frames took 973 s wall (batch) to about 1098 s wall (direct), so about 5.2 to 7.3 extra minutes, roughly 6 extra minutes, for a 0.708 s clip instead of 0.375 s.

**Files.** Evidence contact sheets: `run_attempt_artifacts/long_preset_apple_contact.png` (frames 1, 5, 9, 13, 17) and `long_preset_apple_all_frames.png` (all 17). Clips kept (local only, gitignored): `run_attempt_artifacts/wan2.2_ti2v_5b_run_20261220_183332.mp4` (direct), `run_attempt_artifacts/wan2.2_ti2v_5b_run_20261220_191344.mp4` (batch run in ComfyUI output), `run_attempt_artifacts/wan2.2_ti2v_5b_run_20261220_185208.mp4` (cached repeat). Sample batch output: `batch_out/long_apple/` (ignored by git). No preset values were changed. No ComfyUI server was running after the runs.
