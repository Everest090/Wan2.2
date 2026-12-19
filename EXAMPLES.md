# Wan2.2 GGUF examples

Short copy-paste commands for the GGUF + ComfyUI path in this fork. Run them from the folder that contains `Wan2.2/`. In the Freebuff workspace that is the workspace root. Inside the fork root, drop the `Wan2.2/` prefix.

## Check the install

```sh
# verify weights, packages, ComfyUI, pip check, and CPU/GPU mode (seconds)
bash Wan2.2/run_gguf_comfyui.sh --check

# also check the setup marker, weight links, and the workflow (seconds)
bash Wan2.2/run_gguf_comfyui.sh --self-test

# check every script option in one command (no server, no generation)
bash Wan2.2/test_run_options.sh
```

## See the plan first

```sh
bash Wan2.2/run_gguf_comfyui.sh --dry-run --cpu \
  --prompt "A red ball bounces on a wooden table." \
  --width 256 --height 160 --length 5 --steps 1
```

Prints the size, settings, and planned job lines, then exits. No setup, no server, no generation.

## Small CPU run

On this 4 vCPU, 16 GB RAM VM: about 45 s per step at 256×160 with 1 step, plus model load time. A cold run takes about 3 minutes; a warm server about 2 minutes.

```sh
bash Wan2.2/run_gguf_comfyui.sh --cpu \
  --prompt "A red ball bounces on a wooden table." \
  --width 256 --height 160 --length 5 --steps 1
```

Frames go to `ComfyUI/output/wan_run/`. The MP4 is written next to the script as `wan2.2_ti2v_5b_run_<time>.mp4`.

## Start from an image

Width and height come from the image, rounded to the nearest multiple of 32. `--width`/`--height` override that.

```sh
bash Wan2.2/run_gguf_comfyui.sh --cpu --image examples/i2v_input.JPG \
  --width 256 --height 160 --length 5 --steps 1
```

Use `--width 256 --height 160` on CPU: without them, an 832×1104 image gives 832×1120, which is too slow on CPU.

## Batch: several prompts and seeds

`prompts.txt` has one prompt per line. Blank lines and lines that start with `#` are skipped.

```sh
cat > prompts.txt <<'EOF'
# my prompts
A red ball bounces on a wooden table.
A blue boat floats on a calm lake.
EOF

bash Wan2.2/run_gguf_comfyui.sh --cpu --prompt-file prompts.txt \
  --seeds 42,7 --negative "blurry, low quality" \
  --width 256 --height 160 --length 5 --steps 1
```

Runs prompt 1 with seed 42, prompt 1 with seed 7, prompt 2 with seed 42, then prompt 2 with seed 7. Each job has its own file prefix and MP4 name.

## On an NVIDIA GPU (24 GB VRAM or more)

The GPU path is untested because no GPU was available in this workspace.

```sh
bash Wan2.2/run_gguf_comfyui.sh --check --gpu
bash Wan2.2/run_gguf_comfyui.sh --gpu --width 704 --height 480 --length 81 --steps 30
bash Wan2.2/run_gguf_comfyui.sh --gpu \
  --prompt "A red ball bounces on a wooden table." \
  --width 1280 --height 704 --length 121 --steps 50
```

See `RUN_ON_GPU.md` for details and the manual steps.

## Keep the server for the next run

```sh
bash Wan2.2/run_gguf_comfyui.sh --cpu --keep-server --width 256 --height 160 --length 5 --steps 1
# the next run logs "ComfyUI already running on port 8188; reusing it."
bash Wan2.2/run_gguf_comfyui.sh --cpu --width 256 --height 160 --length 5 --steps 1
# stop it when done
pkill -f "main.py --listen"
```

## Install only, verify, then remove

```sh
bash Wan2.2/run_gguf_comfyui.sh --setup-only --cpu
bash Wan2.2/run_gguf_comfyui.sh --check

bash Wan2.2/cleanup_setup.sh --dry-run
bash Wan2.2/cleanup_setup.sh --yes
```

Cleanup keeps the weights, `.venv`, and MP4 files.

## After a Freebuff workspace reset

Freebuff checkpoints hold at most 4 GiB, so `Wan2.2/.venv/`, `ComfyUI/`, and `Wan2.2/Wan2.2-TI2V-5B-GGUF/` are not kept. The scripts, docs, logs, and MP4 files are kept. To rebuild:

```sh
# 1. download and verify the 11.6 GB weights (about 15-30 minutes here)
python3 Wan2.2/download_ti2v5b_gguf.py

# 2. recreate .venv, packages, ComfyUI, ComfyUI-GGUF, and weight links (about 3-5 minutes)
bash Wan2.2/run_gguf_comfyui.sh --setup-only --cpu

# 3. verify
bash Wan2.2/run_gguf_comfyui.sh --check
bash Wan2.2/run_gguf_comfyui.sh --self-test
```

The kept CPU package list is saved in `run_attempt_artifacts/venv_freeze_kept_installed.txt` (190 packages). `run_attempt_artifacts/venv_freeze_current.txt` is the smaller cleaned baseline used by `cleanup_setup.sh`.
