# Run Wan2.2-TI2V-5B on an NVIDIA GPU (24 GB VRAM or more)

This uses the GGUF weights and ComfyUI + ComfyUI-GGUF setup from this chat.
Tested on CPU here; the GPU steps below are the same commands without `--cpu`.

## One-command option

`run_gguf_comfyui.sh` does steps 1–6 below for you (downloads weights if missing, sets up the venv and ComfyUI, links the weights, starts the server, submits the job, stops the server) on CPU or GPU:

```sh
# GPU (auto-detects CUDA; use --gpu to force it)
bash Wan2.2/run_gguf_comfyui.sh --gpu --prompt "A red ball bouncing on a table"

# smaller/faster settings
bash Wan2.2/run_gguf_comfyui.sh --gpu --width 704 --height 480 --length 81 --steps 30

# CPU smoke test (same as the test runs)
bash Wan2.2/run_gguf_comfyui.sh --cpu --width 256 --height 160 --length 5 --steps 2

# verify weights, packages, and CPU/GPU mode only (no installs, no generation)
bash Wan2.2/run_gguf_comfyui.sh --check
```

Run `bash Wan2.2/run_gguf_comfyui.sh --help` for all options. The manual steps below remain for reference.

## Needs

- NVIDIA GPU with 24 GB VRAM or more (for example RTX 4090) and a working driver (`nvidia-smi` must work).
- Python 3.10–3.12, git, about 25 GB free disk.
- The weights folder `Wan2.2/Wan2.2-TI2V-5B-GGUF/` (11.6 GB). If you do not have it, step 2 downloads it.

## 1. Get the repo and the weights

```sh
git clone https://github.com/Wan-Video/Wan2.2.git
cd Wan2.2
# copy the Wan2.2-TI2V-5B-GGUF folder from this chat into ./Wan2.2-TI2V-5B-GGUF
# OR download it again (needs only Python 3):
python3 download_ti2v5b_gguf.py
```

Check the files:

```sh
ls -l Wan2.2-TI2V-5B-GGUF/diffusion_models Wan2.2-TI2V-5B-GGUF/text_encoders Wan2.2-TI2V-5B-GGUF/vae
```

## 2. Create the Python environment

```sh
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install torch torchvision torchaudio
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

The last line must print `True`. If it prints `False`, install the CUDA build that matches your driver, for example:

```sh
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128
```

## 3. Install ComfyUI and the GGUF node

```sh
cd ..
git clone --depth 1 https://github.com/comfyanonymous/ComfyUI.git
git clone --depth 1 https://github.com/city96/ComfyUI-GGUF.git ComfyUI/custom_nodes/ComfyUI-GGUF
source Wan2.2/.venv/bin/activate
pip install gguf sentencepiece protobuf
pip install -r ComfyUI/requirements.txt
```

If `import cv2` fails with `libGL.so.1`, run `pip uninstall -y opencv-python && pip install opencv-python-headless`.

## 4. Link the weights into ComfyUI

Run from the folder that contains `Wan2.2/` and `ComfyUI/`:

```sh
G="$PWD/Wan2.2/Wan2.2-TI2V-5B-GGUF"
ln -sf "$G/diffusion_models/Wan2.2-TI2V-5B-Q4_K_M.gguf" ComfyUI/models/diffusion_models/
ln -sf "$G/text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors" ComfyUI/models/text_encoders/
ln -sf "$G/vae/wan2.2_vae.safetensors" ComfyUI/models/vae/
```

## 5. Start ComfyUI on the GPU

```sh
source Wan2.2/.venv/bin/activate
cd ComfyUI
python main.py --listen 127.0.0.1 --port 8188
```

Open `http://127.0.0.1:8188` in a browser, or use the script in step 6.
Do not pass `--cpu`. If you run out of GPU memory, try `python main.py --lowvram --listen 127.0.0.1 --port 8188`.

## 6. Generate a video

In a second shell:

```sh
source Wan2.2/.venv/bin/activate
python Wan2.2/run_attempt_artifacts/submit_wan_gpu.py "Two anthropomorphic cats in comfy boxing gear and bright gloves fight intensely on a spotlighted stage."
```

This submits 1280×704, 121 frames, 50 steps, cfg 5.0, shift 5.0 (the README settings for TI2V-5B).
Edit the `SETTINGS` block at the top of the script to change size, frames, steps, or cfg.

Frames are saved to `ComfyUI/output/wan_gpu/`. Turn them into an MP4:

```sh
ffmpeg -framerate 24 -pattern_type glob -i 'ComfyUI/output/wan_gpu/video_*.png' \
  -c:v libx264 -pix_fmt yuv420p -crf 18 wan2.2_ti2v_5b.mp4
```

If 24 GB VRAM is not enough at 1280×704, lower the load in the script: `WIDTH, HEIGHT = 704, 480`, `LENGTH = 81`, `STEPS = 30`.
