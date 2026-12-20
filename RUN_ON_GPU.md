# Run Wan2.2-TI2V-5B on an NVIDIA GPU (24 GB VRAM or more)

This uses the GGUF weights and ComfyUI + ComfyUI-GGUF setup from this chat.
Only the CPU mode was tested here. This machine has no GPU, so no GPU run was made. The GPU steps below are the same commands without `--cpu`, and they are untested.

## One-command option

`run_gguf_comfyui.sh` does steps 1–6 below for you (downloads weights if missing, sets up the venv and ComfyUI, links the weights, starts the server, submits the job, stops the server) on CPU or GPU. On every run it also calls `fix_decord_metadata.py` after activating `.venv`, so `pip check` passes even after a `decord` reinstall. The examples below use the path `Wan2.2/run_gguf_comfyui.sh`: run them from the folder that contains the cloned `Wan2.2/` folder. From inside the fork root, use `bash run_gguf_comfyui.sh` instead.

```sh
# CPU presets (draft and standard: 320x576, 9 frames, 6 steps, cfg 5.0;
# long: 320x576, 17 frames, 6 steps, cfg 5.0; reel: 320x576, 9 frames, 8 steps, cfg 5.0)
bash Wan2.2/run_gguf_comfyui.sh --cpu --preset draft

# GPU (auto-detects CUDA; use --gpu to force it)
bash Wan2.2/run_gguf_comfyui.sh --gpu --prompt "A red ball bouncing on a table"

# smaller/faster settings
bash Wan2.2/run_gguf_comfyui.sh --gpu --width 704 --height 480 --length 81 --steps 30

# install only (weights, venv, packages, ComfyUI, weight links); no server, no generation
bash Wan2.2/run_gguf_comfyui.sh --setup-only --cpu

# remove the setup again and restore the cleaned venv (keeps weights and .venv)
bash Wan2.2/cleanup_setup.sh --dry-run
bash Wan2.2/cleanup_setup.sh --yes
# add --port N if the server used a port other than 8188

# start from an image (TI2V): the file is copied to ComfyUI/input at run time
bash Wan2.2/run_gguf_comfyui.sh --cpu --image /path/to/start.png --width 256 --height 160 --length 5 --steps 2

# CPU smoke test (same as the test runs)
bash Wan2.2/run_gguf_comfyui.sh --cpu --width 256 --height 160 --length 5 --steps 2

# verify weights, packages, ComfyUI, and CPU/GPU mode only (no installs, no generation)
bash Wan2.2/run_gguf_comfyui.sh --check

# several prompts from a file, run with several seeds in sequence
# (prints a batch summary table after the run; --dry-run prints a preview of it)
bash Wan2.2/run_gguf_comfyui.sh --cpu --prompt-file prompts.txt --seeds 42,7,123 --width 256 --height 160 --length 5 --steps 2

# print the planned jobs without setup, server, or generation
bash Wan2.2/run_gguf_comfyui.sh --dry-run --cpu --prompt-file prompts.txt --seeds 42,7 --negative "blurry, low quality" --width 256 --height 160 --length 5 --steps 2

# save a JSON batch manifest at a chosen path; a rerun with the same path skips finished jobs
bash Wan2.2/run_gguf_comfyui.sh --cpu --prompt-file prompts.txt --seeds 42,7 --preset draft --manifest my_batch.json

# keep going after a failed job; the full summary table prints and the exit code is 1
bash Wan2.2/run_gguf_comfyui.sh --cpu --prompt-file prompts.txt --seeds 42,7 --preset draft --continue-on-error

# fast self-test: --check plus setup, weight links, and the workflow (no installs, no generation)
bash Wan2.2/run_gguf_comfyui.sh --self-test

# check all options in one command (no server, no generation; needs the setup installed)
bash Wan2.2/test_run_options.sh

# light CI check (shell syntax, Python helpers, --dry-run, --emit-workflow; no weights or setup needed)
bash Wan2.2/ci_check.sh
```

`ci_check.sh` needs no model weights, ComfyUI, venv, or GPU, starts no server, and runs no generation. It checks shell syntax with `bash -n`, compiles the Python helpers, runs `--dry-run` (reel preset and a batch, no manifest written), validates `--emit-workflow` for plain, reel, and `--image`, and tests the manifest and cleanup helpers in temp folders. It passed 23 of 23 both in the repo and from a temp copy without weights, venv, or ComfyUI on 2026-12-20 (`run_attempt_artifacts/ci_check.txt`). GitHub Actions (`.github/workflows/ci.yml`) runs it on push and pull request; the workflow itself was not run on GitHub (local commits only).

`test_run_options.sh` runs 161 checks in one command: `--check`, `--self-test`, `--emit-workflow` plain, `--emit-workflow --image examples/i2v_input.JPG`, `--emit-workflow` with `--prompt-file`/`--seeds`/`--negative`, `--self-test` with a prompt file/seeds/negative, `--dry-run` on a 2×2 batch plan and its batch summary table preview, the batch manifest helper (init, status, update, and dry-run resume preview, including a missing-MP4 case), failed-job summary, `--continue-on-error`, and output verification checks (good output, 0 frames, broken MP4) against a small mock ComfyUI HTTP stub, `--preset reel`, `draft`, `standard`, and `long` dry-run/workflow checks, poll timeout and retry checks (dead server fails fast, a dropped first submit is retried and succeeds), live progress checks (step, percent, and time-left lines; waiting line), blank-frame and frozen-frame checks (flat gray frames, identical frames), RAM warning checks (default line, forced warning, off, bad value), old-output cleanup checks (`--keep-last` helper, protected run, dry-run preview, stub run), bad-input failures (`--seeds 1,x` and a missing prompt file), `--setup-only`, and `cleanup_setup.sh --dry-run` (default port and `--port 8199`). It checks each exit code and key output lines, checks the workflows (10 nodes plain; 11 nodes with `LoadImage` linked to `start_image` and a size from the image; batch prompt/seed/negative text), and checks that no ComfyUI server runs at the end. It writes only to a temp folder. All 157 checks passed on 2026-12-20 on the kept CPU install (`run_attempt_artifacts/draft_standard_presets_20261220.txt`; before the draft/standard preset checks were added the suite had 149 checks in `run_attempt_artifacts/keep_last_cleanup_check.txt`; earlier runs: 138 checks in `run_attempt_artifacts/ram_warning_check.txt`, 128 checks in `run_attempt_artifacts/blank_frozen_frame_check.txt`, 112 checks in `run_attempt_artifacts/progress_check.txt`, 104 checks in `run_attempt_artifacts/poll_timeout_retries_check.txt`, 78 checks in `run_attempt_artifacts/reel_preset_run_20261220.txt`).

With `--keep-last N` (default 0 = keep all), after each finished job the script runs `cleanup_outputs.py` and deletes older MP4s (`wan2.2_ti2v_5b_run_*.mp4`) and frame sets (`ComfyUI/output/wan_run/run_*`, grouped by run name) beyond the newest N of each kind, ordered by file time. Files whose name contains the current run timestamp are always kept, so jobs in one batch do not delete each other. `--dry-run --keep-last N` prints a preview and deletes nothing; a failed job does not run the cleanup. Checked with temporary folders and the mock stub (the test sets `WAN_KEEP_MP4_DIR` and `WAN_KEEP_FRAMES_DIR` to keep real outputs safe).

Before the server starts, and in `--dry-run`, the script prints one RAM line: `RAM: X GiB available of Y GiB total (warning limit 14 GiB).` When available RAM is under `--ram-warn-gb` (default 14; 0 = turns it off), it prints `WARNING: low RAM:` with the measured CPU peaks (11.6 GiB `draft` at 6 steps, 14.4 GiB `reel` at 8 steps) instead. The warning is advisory, does not stop the run, reads `/proc/meminfo` (Linux only), and was checked with `--ram-warn-gb 9999` to force it.

A job is marked `finished` only after the output check passes: the expected frame count, no empty frame file, no blank frame (flat gray or solid color: RGB pixel range under 8 of 255), no frozen clip (all frames identical to frame 1), and an MP4 that decodes with ffmpeg. The blank and frozen checks use Pillow from the venv; if Pillow is missing they are skipped with a warning. Checked with the mock stub only (flat gray frames failed with `frame ... is blank or flat gray (pixel range 0)`; identical frames failed with `all 5 frames are identical (frozen video: no frame differs from frame 1)`).

On each poll the script reads the part of `comfyui_server.log` written during the current job and prints the newest ComfyUI sampler progress bar as `progress: step D/T (P%), left about M:SS, RATE, job elapsed M:SS`. `left about` comes from tqdm's remaining time; if tqdm shows `?`, it is estimated from the elapsed time and steps done. Before the first bar exists it prints `progress: waiting Ns, no sampler step yet ...`. The step total must match `--steps`. Checked with the mock stub only (fake tqdm bars written to the server log).

`--poll-interval N` (default 10 s), `--poll-timeout N` (default 120 s), and `--retries N` (default 1) control how a running job is checked. When the server gives no answer for `--poll-timeout` seconds, or a submit/poll request fails on the network, the script retries the job up to `--retries` extra times (frames from the failed attempt are removed first) and then marks it failed. A model error or a failed output check is not retried. Checked with the mock stub only (dead server failed in 2 s with `--poll-timeout 2`; a dropped first submit was retried and finished).

With `--image PATH`, both `--check` and `--self-test` also check that the file exists, is readable, is not empty, and has an image file type. `--self-test` also checks that the workflow has one `LoadImage` node with that file name and that `Wan22ImageToVideoLatent.start_image` is linked to it. Neither mode copies the file or starts a server. A real CPU image-to-video run with `--image` (256×160, 5 frames, 1 step) succeeded on 2026-12-19 (exit 0, 5 frames, MP4). On 2026-12-20 a real CPU run used `--image` with a 100×50 PNG and no `--width`/`--height`; the script picked 96×64 and exited 0 with 5 frames and a 96×64 MP4 in 121 s (`run_attempt_artifacts/size_from_image_run_20261220.txt`). No GPU image-to-video run was made.

When `--image` is used and `--width` and/or `--height` are not given, the script reads the image's own pixel size and sets that side of the workflow to the nearest multiple of 32 (minimum 32). For example, `examples/i2v_input.JPG` is 832×1104, so the workflow gets 832×1120. If one side is given with `--width` or `--height`, only the other side comes from the image. The script reads the size with the Python standard library for PNG, JPEG, GIF, BMP, and WebP files. `--check` and `--self-test` print the chosen size, and `--self-test` checks the workflow size rules (multiple of 32). In `--emit-workflow` with `--image` and no size options, a missing or unreadable image exits 1 with a message on stderr. If both `--width` and `--height` are given, the image is not opened in `--emit-workflow`. A real CPU run on 2026-12-20 used a 100×50 PNG with no `--width`/`--height` and no preset: the log printed `Size: 96x64 (from image 100x50; rounded to multiples of 32)`, the run exited 0 in 121 s, and the MP4 has 5 frames at 96×64.

With `--prompt-file PATH`, the script reads prompts from a text file: one prompt per line. Blank lines and lines that start with `#` (spaces before `#` are allowed) are skipped, and Windows line endings (CRLF) are accepted. Each prompt is used as a whole line. With `--seeds 42,7,123`, the script runs each listed seed in turn; seeds are whole numbers separated by commas, and spaces around the commas are allowed. Every prompt runs with every seed, in this order: prompt 1 with all seeds, then prompt 2 with all seeds, and so on. Each run goes into the same `ComfyUI/output/wan_run/` folder with its own file prefix (`run_<time>_p<prompt>_n<seed index>_seed<seed>`), so the frame files do not mix, and each run writes its own MP4 `wan2.2_ti2v_5b_run_<time>_p<prompt>_n<seed index>_seed<seed>.mp4`. With one prompt and one seed (the default), the prefix and MP4 name stay `run_<time>` as before. The script logs `Batch: ... run(s)` and `Run 2 of 6: prompt ... seed ...` for a batch, and the server starts once for the whole batch. A job is marked `finished` only after the output check passes (expected frame count, non-empty frames, no blank frames, no frozen clip, and an MP4 that decodes with ffmpeg); if it fails, the script records it as `failed` in the manifest, prints `Output check failed: ...`, prints the partial batch summary table with the failed row marked `(failed)` in the Time column, and exits 1; add `--continue-on-error` to run the remaining jobs and still exit 1 at the end. `--check` and `--self-test` check the prompt file (exists, readable, at least one prompt) and the seed list (whole numbers only) without starting a server; `--self-test` builds and checks the workflow with the first prompt and first seed, and checks that the workflow holds that prompt and seed. `--emit-workflow` uses the first prompt and first seed and writes errors to stderr. Checked on 2026-12-19 with `--check`, `--self-test`, and `--emit-workflow` (`run_attempt_artifacts/prompt_seeds_check.txt`). A real CPU batch run with 2 prompts, 2 seeds, and `--negative` was made on 2026-12-19: 4 jobs, 4 MP4s, exit 0 (`run_attempt_artifacts/batch_run_20261219.txt` and `RUN_ATTEMPT.md`).

`--preset NAME` selects a CPU preset based on the measured benchmark rows: `draft` is 320×576, 9 frames, 6 steps, cfg 5.0 (552 s on a warm server, 11.6 GiB peak RAM); `standard` is 320×576, 9 frames, 6 steps, cfg 5.0 (the same as `draft`); `long` is 320×576, 17 frames, 6 steps, cfg 5.0 (0.708 s at 24 fps; 952 s cold, 11.57 GiB peak RAM; softer and more overexposed than the 9-frame clips; 33 frames drifts into mush); `reel` is 320×576 (vertical, close to 9:16), 9 frames, 8 steps, cfg 5.0 (692 s on a warm server, 14.4 GiB peak RAM). All four use cfg 5.0 (the model config value; it recommends 50 steps). `reel` stays at 8 steps: a 6-step run with a car prompt ("A red sports car drives slowly along a winding mountain road, side view.") gave a smear (702 s cold, 11.56 GiB peak RAM), and 8 steps on the same prompt also gave a smear (811 s cold, 11.54 GiB peak RAM), so the 6-step `draft`/`standard` setting is only proven clear on the sunflower prompt. The first presets (draft and standard at 1 step, cfg 1.0; reel at 1 step, cfg 1.0) gave blurry pictures. `draft` at its old 256×160 size stayed blurry at 4 steps (271 s, 10.38 GiB) and 6 steps (311 s, 11.60 GiB), so it now uses the clear 6-step, 320×576 setting. Explicit `--width`, `--height`, `--length`, `--steps`, and `--cfg` values override the preset in any order. A preset sets width and height, so it takes priority over the size from `--image`; explicit `--width`/`--height` override it. `--self-test` now also checks that the workflow has the selected size, frame count, steps, and cfg. A bad preset name exits 2 with `Unknown --preset value`. Checked on 2026-12-19 without a server: both presets passed `--dry-run`, `--emit-workflow`, and `--self-test` (saved in `run_attempt_artifacts/preset_check.txt`). On 2026-12-20 both presets (with the first 1-step values) ran cold then warm on the CPU with `--keep-server`: draft took 131 s cold and 70 s warm, standard took 161 s cold and 131 s warm (5 frames, 1 step, cfg 1.0, seed 42; `run_attempt_artifacts/warm_preset_times_20261220.txt`). A 1-step standard-preset run later on 2026-12-20 measured 69.22 s for its single step, 509.83 s of ComfyUI prompt time (512 s script time), and 13.78 GiB peak server RAM (VmHWM) on this 15.6 GiB RAM VM (`run_attempt_artifacts/standard_ram_step_20261220.txt`). The `reel` preset ran for real on CPU twice on 2026-12-20: first 271 s script time (263.54 s prompt, 51.42 s step), 12.42 GiB peak server RAM (`run_attempt_artifacts/reel_preset_run_20261220.txt`); then, with the sunflower prompt, 332 s script time (327.35 s prompt, 48.69 s step), 12.23 GiB peak server RAM, passing the blank/frozen check, but the clip is too blurred to use as a finished shot (`run_attempt_artifacts/reel_clip_20261220.txt`). After the preset fix (8 steps, cfg 5.0), the same sunflower prompt with 4 steps and cfg 1.0 took 362 s (45.75 s step, 14.27 GiB peak) and gave an abstract yellow/olive texture with no flower; 8 steps and cfg 5.0 on the warm server took 692 s (683 s prompt, 73.80 s step, 14.40 GiB peak) and gave a recognizable sunflower close-up with small sway, soft and oversaturated (`run_attempt_artifacts/reel_more_steps_20261220.txt`). After the next preset fix on 2026-12-20, the sunflower prompt with `draft` at its old 256×160 size gave 4 steps, cfg 5.0: 271 s, 10.38 GiB peak, blurry abstract blocks; 6 steps, cfg 5.0: 311 s, 11.60 GiB peak, still blurry. With 6 steps, cfg 5.0 at 320×576, 9 frames (warm reused server; now the `draft` preset): 552 s, 11.6 GiB peak server RAM, clear sunflower close-up as good as the 8-step clip (`run_attempt_artifacts/draft_standard_presets_20261220.txt`). At 512×320, 5 frames in between, `standard` at 8 steps, cfg 5.0 took 591 s (cold) and 11.60 GiB peak RAM and gave a blurry sunflower; at 12 steps, cfg 5.0 it took 812 s (cold), 11.59 GiB peak RAM, and gave a clear sunflower, but it gave 5 frames in more time than `reel` gives 9 frames, so `standard` was changed to the 6-step, 320×576 setting (`run_attempt_artifacts/standard_preset_20261220.txt`).

With `--negative TEXT`, the text is put in node `5` (`CLIPTextEncode` for the KSampler negative input). It is empty by default, which is the old behavior. `--self-test` checks that the positive and negative text nodes hold the selected prompt and negative prompt. `--dry-run` runs the same option checks as a real run (image size, prompt file, seeds) and then prints the size, settings, image, negative prompt, and one line per planned job with its file prefix and MP4 name. It then exits before setup, server start, or generation, and it writes no files. Each job of a real run saves the part of the ComfyUI server log written during that job as `run_attempt_artifacts/run_logs/<run name>.log` (ignored by git). If a job fails, the script prints the log path and the last 20 lines, then exits 1.

The `--self-test` mode is a fast pre-flight check for a machine that is already set up. It runs every `--check` test, then also checks:
- the setup marker, the ComfyUI checkout, and the ComfyUI-GGUF node are present;
- the three weight links in `ComfyUI/models/` point at the right files in `Wan2.2-TI2V-5B-GGUF/`;
- the workflow JSON is valid: sizes are a multiple of 32, the frame count is 4n+1, steps and cfg are positive, every link points to an existing node, and every node class exists in the ComfyUI source;
- the model file names in the loaders exist through the linked folders;
- the positive text node and negative text node linked from the `KSampler` hold the selected prompt and `--negative` text, and `KSampler.seed` holds the selected seed (first prompt and first seed when `--prompt-file`/`--seeds` are given).

It starts no server and runs no generation, so it finishes in seconds. It does not prove that a generation works; use a small `--cpu` run for that. In a cleaned state (no ComfyUI or removed packages), it reports those as FAIL until the script sets them up. Add `--keep-server` to a run to leave the ComfyUI server running after the script exits; the next run on the same port logs `ComfyUI already running on port 8188; reusing it.` and uses that server. Stop the server when done (for example `kill <pid>` from `pgrep -af 'main\.py --listen'`). Checked for real on CPU on 2026-12-19: run 2 reused PID 28623 from run 1, and run 2 executed in 97.96 s versus 182.97 s for the cold run 1 (`run_attempt_artifacts/keep_server_check.txt`). Checked again on 2026-12-20 with the presets: the warm second job took 70 s versus 131 s cold for `draft`, and 131 s versus 161 s cold for `standard` (`run_attempt_artifacts/warm_preset_times_20261220.txt`). On 2026-12-19 the setup was installed again on CPU and left installed, and both `--check --cpu` and `--self-test --cpu` pass (`run_attempt_artifacts/check_kept_installed_cpu.txt`).

Run `bash Wan2.2/run_gguf_comfyui.sh --help` for all options. Only CPU mode was tested. On this machine `bash Wan2.2/run_gguf_comfyui.sh --check --gpu` reports `FAIL mode: --gpu requested but CUDA is not available` and the check fails, as designed. In the kept CPU setup state (2026-12-19) it fails only on that mode line. In a cleaned state it also reports the removed setup (`cv2`, `gguf`, `sentencepiece`, ComfyUI, ComfyUI-GGUF) as FAIL until the script is run again. The GPU branch of the script was not run. The manual steps below remain for reference.

## CPU performance (measured on the 4 vCPU Freebuff VM)

These are real CPU numbers from this workspace: 4 vCPU, 15 GiB RAM, no GPU, ComfyUI CPU mode, GGUF Q4_K_M, cfg 1.0 (one pass per step), same workflow as the script. The first four rows shared one server ("warm", models loaded). The 768×480 row ran on a second server ("cold"). Step times come from the ComfyUI progress bar, totals from `Prompt executed in ... seconds`, and peak RSS from server `VmHWM` (reset before each run).

| Size | Frames | Steps | Time per step | Prompt total | Peak RSS |
|---|---|---|---|---|---|
| 256×160 | 5 | 1 | 62.7 s (cold first step) | 221.05 s (cold) | 11.2 GiB |
| 256×160 | 5 | 3 | 31.2 s average (93.7 s for 3 steps) | 109.57 s (warm) | 11.2 GiB |
| 256×160 | 9 | 1 | 28.6 s | 55.50 s (warm) | 10.0 GiB |
| 512×320 | 5 | 1 | 41.5 s | 97.87 s (warm) | 11.9 GiB |
| 768×480 | 5 | 1 | 87.8 s (68.7 s in a stopped try, see below) | 344.46 s (cold) | 12.0 GiB |

Saved raw output exists for the 9-frame total (55.50 s) and the full 768×480 row in `run_attempt_artifacts/bench_measurements.txt` and `bench_server_768x480.txt`; the other rows were recorded before their server log was deleted (see `RUN_ATTEMPT.md`). A separate 1-step standard-preset run on 2026-12-20 (512×320, 5 frames, 1 step, cfg 1.0) measured 69.22 s for its single step and 13.78 GiB peak server RAM (VmHWM), with 509.83 s of prompt time; that session was slower and busier than the benchmark (`run_attempt_artifacts/standard_ram_step_20261220.txt`).

How each total adds up:
- 256×160, 5 frames, 1 step: 142.4 s load (inferred) + 62.7 s step + 15.9 s fixed = 221.0 s (rounding; matches 221.05 s).
- 256×160, 5 frames, 3 steps: 93.7 s sampling (31.2 s average; bar running averages 33.6, 31.6, 30.8 s/it) + 15.9 s fixed (text encode, VAE decode, save) = 109.57 s.
- 256×160, 9 frames, 1 step: 28.6 s step + 26.9 s fixed = 55.50 s.
- 512×320, 5 frames, 1 step: 41.5 s step + 56.4 s fixed = 97.87 s.
- 768×480, 5 frames, 1 step: 142.4 s load (inferred) + 87.8 s step + 114.3 s fixed (inferred as the remainder; decode not timed on its own) = 344.5 s (rounding; matches 344.46 s). The 68.7 s step came from a first try on the warm server that the 5-minute command limit stopped during decode, so it has no total or peak. The 12.0 GiB peak is from the completed 87.8 s run.

- **Measured:** all step times, totals, peaks, and the 15.9 / 26.9 / 56.4 s fixed costs (total minus sampling). **Inferred:** the 142.4 s cold load (221.05 − 62.72 − 15.9) and the 114.3 s 768×480 decode (remainder).
- Time grows linearly with steps once models are loaded: about 31 s per step at 256×160 and 5 frames, plus about 16 s fixed per prompt.
- Time grows slower than size at these small sizes: against the warm 31 s step at 256×160 and 5 frames, 9 frames (1.5× tokens) took 28.6 s (no real change), 512×320 (4× tokens) took 41.5 s (1.33×), and 768×480 (9× tokens) took 68.7 s and 87.8 s (2.2× and 2.8×).
- Step time varies on this shared VM: 256×160 5-frame steps measured 19.8–33.6 s across sessions, and 768×480 measured 68.7 and 87.8 s on two tries.
- **Not measured:** sizes above 768×480, README settings (1280×704, 121 frames, 50 steps), more than 3 steps in one prompt, cfg above 1.0 (the script default 5.0 runs two passes per step, so expect about twice the time per step), GPU times, and memory above 768×480. Peak RSS was 10.0–12.0 GiB up to 768×480 in the benchmark; a standard-preset 512×320 run on 2026-12-20 measured 13.78 GiB peak RSS (VmHWM) on a 15.6 GiB RAM VM. Memory at full size is not measured; 15 GiB RAM will likely not be enough at full size.

## Needs

- NVIDIA GPU with 24 GB VRAM or more (for example RTX 4090) and a working driver (`nvidia-smi` must work).
- Python 3.10–3.12, git, about 25 GB free disk.
- The weights folder `Wan2.2/Wan2.2-TI2V-5B-GGUF/` (11.6 GB). If you do not have it, step 2 downloads it.

## 1. Get the repo and the weights

```sh
# clone this fork (it has download_ti2v5b_gguf.py and run_gguf_comfyui.sh)
git clone https://github.com/Everest090/Wan2.2.git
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
python fix_decord_metadata.py   # no-op if decord is absent; fixes decord 0.6.0 metadata if present
pip install --upgrade pip
pip install torch torchvision torchaudio
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

The last line must print `True`. If it prints `False`, install the CUDA build that matches your driver, for example:

```sh
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128
```

If you install `decord` later (for example from `requirements_s2v.txt`), run `python fix_decord_metadata.py` again with the venv active. Its wheel has a wrong platform tag, and this script fixes the metadata so `pip check` exits 0.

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
python Wan2.2/fix_decord_metadata.py   # no-op if missing or already fixed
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

## Known limits of the GPU path and the fork

- The GPU path was never run (no NVIDIA GPU in this workspace). The CUDA check, the server start without `--cpu`, and all options on GPU are untested.
- No GPU run was made for `--image`, `--prompt-file`, `--seeds`, `--negative`, `--dry-run`, or `--keep-server`.
- The 24 GB VRAM target and the 704×480 / 1280×704 settings are recommendations from the official model card, not measured here.
- Both CPU presets ran for real: on 2026-12-19 `--preset draft` in a 2-job CPU batch (exit 0, 2 MP4s, 131 s and 70 s) and `--preset standard` in a single CPU run (exit 0, 5 frames, MP4, 131 s). On 2026-12-20 draft and standard each ran cold then warm on a kept server: draft 131 s → 70 s, standard 161 s → 131 s. A later standard run measured 69.22 s for its single step and 13.78 GiB peak server RAM (VmHWM). The `reel` preset ran for real on CPU twice on 2026-12-20: 320×576, 9 frames, 271 s, 12.42 GiB peak RAM, 9 frames and a 320×576 MP4 (0.375 s) with the ball prompt; and 332 s, 12.23 GiB peak RAM, 9 frames and a 320×576 MP4 with the sunflower prompt, which passed the output check but is a soft blur, not usable as a finished shot. All three were also checked with `--dry-run`, `--emit-workflow`, and `--self-test`.
- Not built: a `--ui` option, a batch CSV export (the manifest is JSON), a hash-pinned lock file, other GGUF quant files, the official non-GGUF weights, and multi-line prompts.
- See the "Known limits and out of scope" section in `README.md` and the evidence in `RUN_ATTEMPT.md`.
