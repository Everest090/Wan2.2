# Wan2.2

<p align="center">
    <img src="assets/logo.png" width="400"/>
<p>

<p align="center">
    💜 <a href="https://wan.video"><b>Wan</b></a> &nbsp&nbsp ｜ &nbsp&nbsp 🖥️ <a href="https://github.com/Wan-Video/Wan2.2">GitHub</a> &nbsp&nbsp  | &nbsp&nbsp🤗 <a href="https://huggingface.co/Wan-AI/">Hugging Face</a>&nbsp&nbsp | &nbsp&nbsp🤖 <a href="https://modelscope.cn/organization/Wan-AI">ModelScope</a>&nbsp&nbsp | &nbsp&nbsp 📑 <a href="https://arxiv.org/abs/2503.20314">Paper</a> &nbsp&nbsp | &nbsp&nbsp 📑 <a href="https://wan.video/welcome?spm=a2ty_o02.30011076.0.0.6c9ee41eCcluqg">Blog</a> &nbsp&nbsp |  &nbsp&nbsp 💬  <a href="https://discord.gg/AKNgpMK4Yj">Discord</a>&nbsp&nbsp
    <br>
    📕 <a href="https://alidocs.dingtalk.com/i/nodes/jb9Y4gmKWrx9eo4dCql9LlbYJGXn6lpz">使用指南(中文)</a>&nbsp&nbsp | &nbsp&nbsp 📘 <a href="https://alidocs.dingtalk.com/i/nodes/EpGBa2Lm8aZxe5myC99MelA2WgN7R35y">User Guide(English)</a>&nbsp&nbsp | &nbsp&nbsp💬 <a href="https://gw.alicdn.com/imgextra/i2/O1CN01tqjWFi1ByuyehkTSB_!!6000000000015-0-tps-611-1279.jpg">WeChat(微信)</a>&nbsp&nbsp
<br>

-----

[**Wan: Open and Advanced Large-Scale Video Generative Models**](https://arxiv.org/abs/2503.20314) <be>


We are excited to introduce **Wan2.2**, a major upgrade to our foundational video models. With **Wan2.2**, we have focused on incorporating the following innovations:

- 👍 **Effective MoE Architecture**: Wan2.2 introduces a Mixture-of-Experts (MoE) architecture into video diffusion models. By separating the denoising process cross timesteps with specialized powerful expert models, this enlarges the overall model capacity while maintaining the same computational cost.

- 👍 **Cinematic-level Aesthetics**: Wan2.2 incorporates meticulously curated aesthetic data, complete with detailed labels for lighting, composition, contrast, color tone, and more. This allows for more precise and controllable cinematic style generation, facilitating the creation of videos with customizable aesthetic preferences.

- 👍 **Complex Motion Generation**: Compared to Wan2.1, Wan2.2 is trained on a significantly larger data, with +65.6% more images and +83.2% more videos. This expansion notably enhances the model's generalization across multiple dimensions such as motions,  semantics, and aesthetics, achieving TOP performance among all open-sourced and closed-sourced models. 

- 👍 **Efficient High-Definition Hybrid TI2V**:  Wan2.2 open-sources a 5B model built with our advanced Wan2.2-VAE that achieves a compression ratio of **16×16×4**. This model supports both text-to-video and image-to-video generation at 720P resolution with 24fps and can also run on consumer-grade graphics cards like 4090. It is one of the fastest **720P@24fps** models currently available, capable of serving both the industrial and academic sectors simultaneously.


## CPU and GGUF setup in this fork

This fork adds a GGUF (quantized) path for Wan2.2-TI2V-5B that runs through ComfyUI. The CPU path was tested in Freebuff; the NVIDIA GPU steps are untested. State after the preset fix on 2026-12-20: the 7 weight files (11.60 GB) verify, `--check`, `--self-test`, `test_run_options.sh` (161 of 161), `ci_check.sh` (23 of 23, no weights needed), and `--dry-run` pass, and real CPU runs cover the draft, standard, and reel presets, batches, resume, warm server reuse, output verification, and the size from an image. The `reel` preset (320×576, 9 frames, 8 steps, cfg 5.0) gave a clear sunflower close-up in 692 s on a warm server (14.40 GiB peak RAM); the `long` preset (320×576, 17 frames, 6 steps, cfg 5.0) gives a 0.708 s clip in 952 s on a cold server (11.57 GiB peak RAM), stable over all 17 frames but softer and more overexposed than the 9-frame clips, while 33 frames drifts into mush (1713 s cold); the `draft` preset now uses the same size at 6 steps, cfg 5.0 and gave a clear sunflower close-up in 552 s (11.6 GiB peak RAM); `standard` tested at 512×320, 5 frames: 8 steps, cfg 5.0 gave a blurry sunflower (591 s cold, 11.60 GiB peak RAM), and 12 steps, cfg 5.0 gave a clear one (812 s cold, 11.59 GiB peak RAM) but less per second than `reel`; so `standard` now uses the same clear setting as `draft` (320×576, 9 frames, 6 steps, cfg 5.0). A 6-step `reel` test with a new car prompt ("A red sports car drives slowly along a winding mountain road, side view.", seed 42) gave a smear at 6 steps (702 s cold, 11.56 GiB peak RAM) and also at 8 steps (811 s cold, 11.54 GiB peak RAM), so clear output depends on the prompt, `draft` and `standard` are only proven clear on the sunflower prompt, and `reel` stays at 8 steps. The early 1-step, cfg 1.0 presets gave blurry clips (see `RUN_ATTEMPT.md`).

- [RUN_ATTEMPT.md](RUN_ATTEMPT.md) — report of the CPU run in Freebuff: what worked, timings, and limits.
- [RUN_ON_GPU.md](RUN_ON_GPU.md) — GGUF setup steps for a GPU machine, plus the one-command options.
- [CPU_COST.md](CPU_COST.md) — plain cost note: when Wan2.2 on a CPU-only machine is worth it and when it is not, with the measured times.
- [tools/batch_clips.py](tools/batch_clips.py) — runs a shot list file (text or JSON) as numbered clips with one command, with a sample list in [tools/shot_list_sample.txt](tools/shot_list_sample.txt).
- [download_ti2v5b_gguf.py](download_ti2v5b_gguf.py) — downloads and verifies the 11.6 GB GGUF weight files. Add `--check` to verify existing files without downloading or writing `manifest.json`.
- [batch_manifest.py](batch_manifest.py) — small Python helper used by `run_gguf_comfyui.sh` to record each job in a JSON batch manifest (`key`, `init`, `status`, `update` commands). You normally do not call it by hand.
- [cleanup_outputs.py](cleanup_outputs.py) — small Python helper used by `run_gguf_comfyui.sh --keep-last N` to keep only the newest N runs of MP4s and frame sets. You normally do not call it by hand.
- [ci_check.sh](ci_check.sh) and [.github/workflows/ci.yml](.github/workflows/ci.yml) — light CI check (shell syntax, Python helper compile, `--dry-run`, `--emit-workflow` plain/reel/image, manifest and cleanup helpers in temp folders). It needs no model weights, no ComfyUI, no venv, and no GPU. Run `bash ci_check.sh` from the fork root; GitHub Actions runs the same script on push and pull request.
- [run_gguf_comfyui.sh](run_gguf_comfyui.sh) — one-command setup and run on CPU or GPU. From the fork root, run `bash run_gguf_comfyui.sh --check` to verify weights, packages, ComfyUI, `pip check`, and mode (after the first run; before setup it reports the missing packages and ComfyUI as FAIL). In the Freebuff workspace the repo sits in `Wan2.2/`, so the path there is `bash Wan2.2/run_gguf_comfyui.sh --check`. Add `--keep-server` to leave the ComfyUI server running after a run so the next run reuses it (stop it when done). On 2026-12-20, with the first 1-step presets, a second job on the kept CPU server took 70 s instead of 131 s with `--preset draft`, and 131 s instead of 161 s with `--preset standard`. A 1-step standard-preset CPU run on 2026-12-20 measured a 69.22 s step, 509.83 s of ComfyUI prompt time (512 s script time), and 13.78 GiB peak server RAM (VmHWM) on this 15.6 GiB RAM VM. Add `--setup-only` to install the weights, venv, packages, and ComfyUI, link the weights, and exit without starting a server or generating; add `--force-setup` with it to reinstall packages. Add `--image PATH` to start from an image (TI2V): the file is validated in `--check`/`--self-test` and copied to `ComfyUI/input/` at run time, and the workflow adds a `LoadImage` node linked to `Wan22ImageToVideoLatent.start_image`. When `--image` is used without `--width` or `--height`, the workflow takes that side from the image's own pixel size, rounded to the nearest multiple of 32 (minimum 32); `--width`/`--height` still override it. A real CPU run on 2026-12-20 used `--image` with a 100×50 PNG and no `--width`/`--height`: the script picked 96×64, ran 5 frames, 1 step, cfg 1.0, and wrote 5 frames and an MP4 in 121 s. Add `--prompt-file PATH` to read prompts from a file (one prompt per line; blank lines and lines that start with `#` are skipped) and run each prompt in turn. Add `--seeds 42,7,123` to run several seeds in turn. Every prompt runs with every seed (prompt 1 with all seeds, then prompt 2, and so on), and each run gets its own frames and MP4 file. Without these options, the single `--prompt` and `--seed` run as before. `--check` and `--self-test` validate the file and seed list and report `FAIL prompt-file` or `FAIL seeds` on bad input; `--self-test` builds the workflow with the first prompt and first seed. Add `--negative TEXT` to set the negative prompt (node 5); it is empty by default. Add `--preset draft`, `--preset standard`, `--preset long`, or `--preset reel` for CPU settings: `draft` is 320×576, 9 frames, 6 steps, cfg 5.0; `standard` is 320×576, 9 frames, 6 steps, cfg 5.0 (the same as `draft`); `long` is 320×576, 17 frames, 6 steps, cfg 5.0 (0.708 s at 24 fps; 952 s cold, 11.57 GiB peak RAM; softer than the 9-frame clips); `reel` is 320×576 (vertical, close to 9:16), 9 frames, 8 steps, cfg 5.0. All four use cfg 5.0 (the model config value; the config recommends 50 steps). The first presets (draft 256×160 and standard 512×320 at 1 step, cfg 1.0; reel at 1 step, cfg 1.0) gave blurry pictures. Real CPU runs with the sunflower prompt on 2026-12-20: the old 1-step `reel` run took 332 s and peaked at 12.23 GiB server RAM; `reel` at 8 steps, cfg 5.0 took 692 s on a warm server, peaked at 14.4 GiB, and wrote a recognizable sunflower clip (9 frames, decodable 320×576 MP4); 6 steps, cfg 5.0 at the same size (now the `draft` preset) took 552 s on the warm server, peaked at 11.6 GiB, and gave a clear sunflower close-up of the same quality; `draft` at its old 256×160 size stayed blurry at 4 steps (271 s, 10.38 GiB) and 6 steps (311 s, 11.60 GiB), so `draft` now uses the 320×576, 9 frames, 6 steps setting. At 512×320, 5 frames, `standard` at 8 steps (591 s cold, 11.60 GiB peak) gave a very soft sunflower; at 12 steps (812 s cold, 11.59 GiB peak) it was clear, but it gave 5 frames in more time than `reel` gives 9 frames, so `standard` now uses the 6-step, 320×576 setting (the same as `draft`). See `run_attempt_artifacts/reel_more_steps_20261220.txt`, `run_attempt_artifacts/draft_standard_presets_20261220.txt`, and `run_attempt_artifacts/standard_preset_20261220.txt`. Explicit `--width`, `--height`, `--length`, `--steps`, and `--cfg` values override the preset in any order. A preset sets width and height, so it takes priority over the size from `--image`. A bad preset name exits 2. Add `--dry-run` to check the options, print the planned jobs (size, settings, prompts, seeds, file prefixes, MP4 names), and exit with no setup, server, generation, or file changes. Each real job saves the part of the ComfyUI server log written during that job as `run_attempt_artifacts/run_logs/<run name>.log` (local only, ignored by git), and a failed job prints the log path and the last 20 lines. A real CPU batch run with 2 prompts, 2 seeds, and a negative prompt was made on 2026-12-19 (`RUN_ATTEMPT.md`). After a run, the script prints a batch summary table with one row per job: prompt (cut to 48 characters), seed, frames written, MP4 path (`none` if no MP4 was made), and job time in seconds. `--dry-run` prints a preview of the same table as `Batch summary (preview):` with the planned frame count and `(planned)` in the Time column. A single run prints the table with one row. A real 2-job CPU batch with `--preset draft` on 2026-12-19 printed the table with 2 rows (5 frames, MP4 path, and 131 s / 70 s per job) and exited 0. Add `--manifest PATH` to save a JSON batch manifest at PATH, or use the default `run_attempt_artifacts/manifests/batch_<plan hash>.json`. The manifest records each job's prompt, seed, frames, MP4 path, time, and status (`pending`, `running`, `finished`, or `failed`). On a rerun of the same plan (or with the same `--manifest` path), a job with status `finished` whose MP4 is still on disk is skipped, and the batch summary marks it `(skipped)`. If every job is finished, the script skips setup, the server, and generation. `--dry-run` shows the manifest path and which jobs would be skipped, and writes no manifest. Generated manifests are local only (ignored by git). A job is marked `finished` only after an output check passes: the expected number of PNG frames (`--length`) must exist, no frame file may be empty, and the MP4 must exist and decode with ffmpeg. If the check fails, the script prints `Output check failed: ...`, records the job as `failed` in the manifest (with the frames found), shows it in the summary table with `none` for the MP4 and `(failed)` in the Time column, and handles it like any failed job. If a job fails, the script prints the partial batch summary table and exits 1. Add `--continue-on-error` to run the remaining jobs after a failure; the full table prints at the end and the script still exits 1 if any job failed. A real CPU image-to-video run with `--image` (256×160, 5 frames, 1 step) exited 0 and wrote 5 frames and an MP4 on 2026-12-19. Add `--poll-interval N` (seconds between status checks, default 10), `--poll-timeout N` (give up when the server gives no answer for N seconds, default 120), and `--retries N` (extra attempts after a network or poll failure, default 1; 0 = no retry). Exit code 3 from the submit/poll step means a network or poll failure; the job is retried (frames from the failed attempt are removed first), and after the last attempt it fails as usual. A model error (`execution_error`) or a failed output check is not retried. A dead server now fails in about `--poll-timeout` seconds instead of polling for up to 6 hours. While a job runs, each poll prints a progress line from the newest ComfyUI sampler progress bar in the server log, for example `progress: step 2/3 (67%), left about 0:31, 31.10s/it, job elapsed 0:01`; before the first bar appears it prints `progress: waiting Ns, no sampler step yet ...`. It reads only the part of `comfyui_server.log` written during the current job. Before the server starts (and in `--dry-run`) the script prints one RAM line from `/proc/meminfo`: `RAM: X GiB available of Y GiB total (warning limit 14 GiB).` When available RAM is under `--ram-warn-gb` (default 14; 0 = no warning), it prints a `WARNING: low RAM:` line that names the measured CPU peaks (11.6 GiB for `draft` at 6 steps, 14.4 GiB for `reel` at 8 steps) and warns that the run may be killed for running out of memory. The warning does not stop the run, and it is printed only on Linux. Add `--keep-last N` (default 0 = keep all) to delete older outputs after each finished job: the script keeps the newest N MP4 files (`wan2.2_ti2v_5b_run_*.mp4`) and the newest N frame sets (`ComfyUI/output/wan_run/run_*`), ordered by file time, and never deletes files from the current run or batch. `--dry-run --keep-last N` prints `Cleanup (keep last N) preview: would remove ...` and deletes nothing. A failed job does not run the cleanup.
- [fix_decord_metadata.py](fix_decord_metadata.py) — fixes the decord 0.6.0 wheel metadata so `pip check` exits 0. `run_gguf_comfyui.sh` and the manual steps in `RUN_ON_GPU.md` run it for you.
- [cleanup_setup.sh](cleanup_setup.sh) — removes `ComfyUI/`, the setup marker, the server log, and the packages that setup added to the venv, reinstalls `opencv-python==4.11.0.86`, and checks the venv against the saved cleaned baseline. Weights, `.venv`, and generated MP4 files are kept. Use `--dry-run` to preview and `--yes` to skip the question. Use `--port N` if the server ran on a port other than 8188.
- [test_run_options.sh](test_run_options.sh) — one command that checks the script options end to end: `--check`, `--self-test`, `--emit-workflow` plain, with `--image`, and with `--prompt-file`/`--seeds`/`--negative`, `--self-test` with a prompt file/seeds/negative, `--dry-run` (and its batch summary preview), the batch manifest helper and resume preview, failed-job summary, `--continue-on-error`, and output verification checks (good output, 0 frames, and broken MP4, with a small mock ComfyUI stub and no model generation), poll timeout and retry checks (dead server fails fast, a dropped first submit is retried and succeeds, bad option values exit 2), live progress checks (step, percent, and time-left lines from fake tqdm bars in the server log; waiting line when no bar exists), blank-frame and frozen-frame checks (flat gray frames and identical frames fail the output check), RAM warning checks (default line, forced warning, `--ram-warn-gb 0`, bad value), old-output cleanup checks (`--keep-last` helper on temp folders, protected current run, dry-run preview, stub run that deletes older outputs, bad value), bad-input failures, `--setup-only`, and `cleanup_setup.sh --dry-run` (default port and `--port`). It starts no ComfyUI server and runs no generation. From the fork root, run `bash test_run_options.sh` (in the Freebuff workspace: `bash Wan2.2/test_run_options.sh`). It needs the installed setup to pass; run `--setup-only` first on a fresh machine.
- [EXAMPLES.md](EXAMPLES.md) — short copy-paste examples for common tasks, including rebuild steps after a workspace reset.

### Known limits and out of scope

- **GPU mode is untested.** This workspace has no NVIDIA GPU (`nvidia-smi` is absent, `torch.cuda.is_available()` is False). Only the CPU path of the script was run. On this machine `--check --gpu` fails with `FAIL mode: --gpu requested but CUDA is not available`, as designed. The GPU branch of `run_gguf_comfyui.sh` and the manual GPU steps in `RUN_ON_GPU.md` were read, not run. No GPU run was made for `--image`, `--prompt-file`, `--seeds`, `--negative`, `--dry-run`, or `--keep-server`.
- **CPU runs are small.** Real CPU generations used 256×160, 5 frames, and 1–3 steps, plus 320×576 with 9 frames at 1, 4, and 8 steps (and a few larger benchmark rows up to 768×480, 5 frames, 1 step). The README settings (1280×704, 121 frames, 50 steps) were not run on CPU: they need far more time and memory than this 4 vCPU, 15 GiB RAM machine has. The longest CPU run so far is `reel` at 8 steps, cfg 5.0: 692 s on a warm server (about 11.5 min) and 14.4 GiB peak server RAM (VmHWM).
- **The size taken from an image is run small.** `--image` without `--width`/`--height` is verified by `--self-test` and `--emit-workflow` (`examples/i2v_input.JPG`, 832×1104, gives 832×1120). On 2026-12-20 a real CPU run with a 100×50 PNG and no `--width`/`--height` picked 96×64 (5 frames, 1 step, cfg 1.0, seed 42), exited 0 in 121 s, and wrote 5 frames and a 96×64 MP4. The earlier real image run used `--width 256 --height 160`. No real generation used the large 832×1120 size.
- **CPU presets have real runs.** On 2026-12-19 `--preset draft` ran a real 2-job CPU batch (exit 0, 2 MP4s, 131 s and 70 s) and `--preset standard` ran a real single CPU run (exit 0, 5 frames, MP4, 131 s, 512×320, 5 frames, 1 step, cfg 1.0). On 2026-12-20 each preset ran twice with `--keep-server`: job 1 cold on a new server, job 2 warm on the same server. Draft went from 131 s to 70 s; standard went from 161 s to 131 s (5 frames, 5 PNGs, valid MP4 each). A standard-preset run later that day measured 69.22 s for its single step and 13.78 GiB peak server RAM (VmHWM; the VM has 15.6 GiB RAM). The `reel` preset (320×576, 9 frames) ran for real on CPU on 2026-12-20. With the old 1-step, cfg 1.0 default: the ball-prompt run took 271 s (263.54 s prompt, 51.42 s step) at 12.42 GiB peak server RAM, and the sunflower-prompt run took 332 s (327.35 s prompt, 48.69 s step) at 12.23 GiB; both passed the output check, but the sunflower clip was a soft yellow-green blur, not a usable shot. The cause was the 1-step, cfg 1.0 preset default (the model config recommends 50 steps, cfg 5.0; no value was clamped). The `reel` default is now 8 steps, cfg 5.0. Real runs with the sunflower prompt: 4 steps, cfg 1.0 took 362 s (45.75 s step, 14.27 GiB peak) and gave an abstract yellow/olive texture with no flower; 8 steps, cfg 5.0 on the warm server took 692 s (683 s prompt, 73.80 s step, 14.40 GiB peak) and gave a clearly recognizable sunflower close-up (yellow petals, brown seed center, green background). The 8-step clip is soft and oversaturated like a painting, the sway is small, and it is only 0.375 s (9 frames at 24 fps), but the subject is visible; details are in `run_attempt_artifacts/reel_more_steps_20261220.txt`. 320×576 is 5:9, close to 9:16; exact 9:16 in multiples of 32 would be 288×512, which was not run. All three presets pass `--dry-run`, `--emit-workflow`, and `--self-test`. These are single runs on a shared VM, so step time and peak RAM vary between sessions.
- **Output verification is tested on CPU and with a stub.** The output check passes only when the frame count matches `--length`, no frame file is empty, no frame is flat (RGB pixel range under 8 of 255: blank, solid, or gray), the frames are not all identical (frozen clip: every frame equal to frame 1), and the MP4 decodes with ffmpeg. The 0-frame, broken-MP4, blank-frame, and frozen-frame cases run against a mock ComfyUI stub, not a real failing ComfyUI run. The blank and frozen checks use Pillow from the venv and only catch flat frames and fully frozen clips, not short freezes or near-identical frames. One real CPU run with the frame-count and MP4 check passed (5 frames, non-empty, decodable MP4); the blank/frozen check was added after that run, and the 2026-12-20 real sunflower `reel` run in `RUN_ATTEMPT.md` passed it (9 frames, average channel standard deviation 9.3–15.5). No GPU run was made.
- **Not built (out of scope for this fork):** a `--ui` option to open the ComfyUI web UI, a batch CSV export (the batch manifest is JSON), a hash-pinned package lock file (only the package lists in `run_attempt_artifacts/venv_freeze_*.txt` are saved), other GGUF quant files or the official 34.2 GB non-GGUF weights (they do not fit the 32 GB disk here), and multi-line prompts (the prompt file is one prompt per line).
- **The check and test scripts need the installed setup.** `--self-test` and `test_run_options.sh` pass only after `--setup-only` (or a run) has installed ComfyUI and the packages; in a cleaned state they report the missing parts as FAIL.
- **Weights, ComfyUI, and `.venv` are local only.** `Wan2.2/Wan2.2-TI2V-5B-GGUF/` (11.6 GB), `ComfyUI/`, and `Wan2.2/.venv/` are not in git and do not survive a workspace restore (checkpoint limit 4 GiB). `EXAMPLES.md` has the rebuild steps.

## Video Demos

<div align="center">
  <video src="https://github.com/user-attachments/assets/b63bfa58-d5d7-4de6-a1a2-98970b06d9a7" width="70%" poster=""> </video>
</div>

## 🔥 Latest News!!
* Nov 13, 2025: 👋 Wan2.2-Animate-14B has been integrated into Diffusers ([PR](https://github.com/huggingface/diffusers/pull/12526),[Weights](https://huggingface.co/Wan-AI/Wan2.2-Animate-14B-Diffusers)). Thanks to all community contributors. Enjoy!

* Sep 19, 2025: 💃 We introduct **[Wan2.2-Animate-14B](https://humanaigc.github.io/wan-animate)**, an unified model for character animation and replacement with holistic movement and expression replication. We released the [model weights](#model-download) and [inference code](#run-wan-animate). And you can try it on [wan.video](https://wan.video/), [ModelScope Studio](https://www.modelscope.cn/studios/Wan-AI/Wan2.2-Animate) or [HuggingFace Space](https://huggingface.co/spaces/Wan-AI/Wan2.2-Animate)!
* Aug 26, 2025: 🎵 We introduce **[Wan2.2-S2V-14B](https://humanaigc.github.io/wan-s2v-webpage)**, an audio-driven cinematic video generation model, including [inference code](#run-speech-to-video-generation), [model weights](#model-download), and [technical report](https://humanaigc.github.io/wan-s2v-webpage/content/wan-s2v.pdf)! Now you can try it on [wan.video](https://wan.video/),  [ModelScope Gradio](https://www.modelscope.cn/studios/Wan-AI/Wan2.2-S2V) or [HuggingFace Gradio](https://huggingface.co/spaces/Wan-AI/Wan2.2-S2V)!
* Jul 28, 2025: 👋 We have open a [HF space](https://huggingface.co/spaces/Wan-AI/Wan-2.2-5B) using the TI2V-5B model. Enjoy!
* Jul 28, 2025: 👋 Wan2.2 has been integrated into ComfyUI ([CN](https://docs.comfy.org/zh-CN/tutorials/video/wan/wan2_2) | [EN](https://docs.comfy.org/tutorials/video/wan/wan2_2)). Enjoy!
* Jul 28, 2025: 👋 Wan2.2's T2V, I2V and TI2V have been integrated into Diffusers ([T2V-A14B](https://huggingface.co/Wan-AI/Wan2.2-T2V-A14B-Diffusers) | [I2V-A14B](https://huggingface.co/Wan-AI/Wan2.2-I2V-A14B-Diffusers) | [TI2V-5B](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B-Diffusers)). Feel free to give it a try!
* Jul 28, 2025: 👋 We've released the inference code and model weights of **Wan2.2**.
* Sep 5, 2025: 👋 We add text-to-speech synthesis support with [CosyVoice](https://github.com/FunAudioLLM/CosyVoice) for Speech-to-Video generation task.


## Community Works
If your research or project builds upon [**Wan2.1**](https://github.com/Wan-Video/Wan2.1) or [**Wan2.2**](https://github.com/Wan-Video/Wan2.2), and you would like more people to see it, please inform us.

- [Prompt Relay](https://github.com/GordonChen19/Prompt-Relay), a plug-and-play, inference-time method for temporal control in video generation. Prompt Relay improves video quality and gives users precise control over what happens at each moment in the video. Visit their [webpage](https://gordonchen19.github.io/Prompt-Relay/) for more details.
- [Helios](https://github.com/PKU-YuanGroup/Helios), a breakthrough video generation model base on **Wan2.1** that achieves minute-scale, high-quality video synthesis at 19.5 FPS on a single H100 GPU (about 10 FPS on a single Ascend NPU) —without relying on conventional long video anti-drifting strategies or standard video acceleration techniques. Visit their [webpage](https://pku-yuangroup.github.io/Helios-Page/) for more details.
- [LightX2V](https://github.com/ModelTC/LightX2V), a lightweight and efficient video generation framework that integrates **Wan2.1** and **Wan2.2**, supporting multiple engineering acceleration techniques for fast inference. [LightX2V-HuggingFace](https://huggingface.co/lightx2v), offers a variety of Wan-based step-distillation models, quantized models, and lightweight VAE models.
- [HuMo](https://github.com/Phantom-video/HuMo) proposed a unified, human-centric framework based on **Wan** to produce high-quality, fine-grained, and controllable human videos from multimodal inputs—including text, images, and audio. Visit their [webpage](https://phantom-video.github.io/HuMo/) for more details.
- [FastVideo](https://github.com/hao-ai-lab/FastVideo) includes distilled **Wan** models with sparse attention that significanly speed up the inference time. 
- [Cache-dit](https://github.com/vipshop/cache-dit) offers Fully Cache Acceleration support for **Wan2.2** MoE with DBCache, TaylorSeer and Cache CFG. Visit their [example](https://github.com/vipshop/cache-dit/blob/main/examples/pipeline/run_wan_2.2.py) for more details.
- [Kijai's ComfyUI WanVideoWrapper](https://github.com/kijai/ComfyUI-WanVideoWrapper) is an alternative implementation of **Wan** models for ComfyUI. Thanks to its Wan-only focus, it's on the frontline of getting cutting edge optimizations and hot research features, which are often hard to integrate into ComfyUI quickly due to its more rigid structure.
- [DiffSynth-Studio](https://github.com/modelscope/DiffSynth-Studio) provides comprehensive support for **Wan 2.2**, including low-GPU-memory layer-by-layer offload, FP8 quantization, sequence parallelism, LoRA training, full training.
- [TalkVerse](https://zhenzhiwang.github.io/talkverse/), built on **Wan2.2-TI2V-5B**, enables minute-long audio-driven human video generation. It provides a **[large-scale dataset](https://huggingface.co/datasets/zhenzhiwang/TalkVerse)**, together with [training and inference code and model weights](https://github.com/snap-research/TalkVerse), to support reproducible research and development, especially for researchers with limited computational budgets.


## 📑 Todo List
- Wan2.2 Text-to-Video
    - [x] Multi-GPU Inference code of the A14B and 14B models
    - [x] Checkpoints of the A14B and 14B models
    - [x] ComfyUI integration
    - [x] Diffusers integration
- Wan2.2 Image-to-Video
    - [x] Multi-GPU Inference code of the A14B model
    - [x] Checkpoints of the A14B model
    - [x] ComfyUI integration
    - [x] Diffusers integration
- Wan2.2 Text-Image-to-Video
    - [x] Multi-GPU Inference code of the 5B model
    - [x] Checkpoints of the 5B model
    - [x] ComfyUI integration
    - [x] Diffusers integration
- Wan2.2-S2V Speech-to-Video
    - [x] Inference code of Wan2.2-S2V
    - [x] Checkpoints of Wan2.2-S2V-14B
    - [x] ComfyUI integration
    - [x] Diffusers integration
- Wan2.2-Animate Character Animation and Replacement
    - [x] Inference code of Wan2.2-Animate
    - [x] Checkpoints of Wan2.2-Animate
    - [x] ComfyUI integration
    - [x] Diffusers integration

## Run Wan2.2

#### Installation
Clone the repo:
```sh
git clone https://github.com/Wan-Video/Wan2.2.git
cd Wan2.2
```

Install dependencies:
```sh
# Ensure torch >= 2.4.0
# If the installation of `flash_attn` fails, try installing the other packages first and install `flash_attn` last
pip install -r requirements.txt
# If you want to use CosyVoice to synthesize speech for Speech-to-Video Generation, please install requirements_s2v.txt additionally
pip install -r requirements_s2v.txt
```


#### Model Download

| Models              | Download Links                                                                                                                              | Description |
|--------------------|---------------------------------------------------------------------------------------------------------------------------------------------|-------------|
| T2V-A14B    | 🤗 [Huggingface](https://huggingface.co/Wan-AI/Wan2.2-T2V-A14B)    🤖 [ModelScope](https://modelscope.cn/models/Wan-AI/Wan2.2-T2V-A14B)    | Text-to-Video MoE model, supports 480P & 720P |
| I2V-A14B    | 🤗 [Huggingface](https://huggingface.co/Wan-AI/Wan2.2-I2V-A14B)    🤖 [ModelScope](https://modelscope.cn/models/Wan-AI/Wan2.2-I2V-A14B)    | Image-to-Video MoE model, supports 480P & 720P |
| TI2V-5B     | 🤗 [Huggingface](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B)     🤖 [ModelScope](https://modelscope.cn/models/Wan-AI/Wan2.2-TI2V-5B)     | High-compression VAE, T2V+I2V, supports 720P |
| S2V-14B     | 🤗 [Huggingface](https://huggingface.co/Wan-AI/Wan2.2-S2V-14B)     🤖 [ModelScope](https://modelscope.cn/models/Wan-AI/Wan2.2-S2V-14B)     | Speech-to-Video model, supports 480P & 720P |
| Animate-14B | 🤗 [Huggingface](https://huggingface.co/Wan-AI/Wan2.2-Animate-14B) 🤖 [ModelScope](https://www.modelscope.cn/models/Wan-AI/Wan2.2-Animate-14B)  | Character animation and replacement | |



> 💡Note: 
> The TI2V-5B model supports 720P video generation at **24 FPS**.


Download models using huggingface-cli:
``` sh
pip install "huggingface_hub[cli]"
huggingface-cli download Wan-AI/Wan2.2-T2V-A14B --local-dir ./Wan2.2-T2V-A14B
```

Download models using modelscope-cli:
``` sh
pip install modelscope
modelscope download Wan-AI/Wan2.2-T2V-A14B --local_dir ./Wan2.2-T2V-A14B
```

#### Run Text-to-Video Generation

This repository supports the `Wan2.2-T2V-A14B` Text-to-Video model and can simultaneously support video generation at 480P and 720P resolutions.


##### (1) Without Prompt Extension

To facilitate implementation, we will start with a basic version of the inference process that skips the [prompt extension](#2-using-prompt-extention) step.

- Single-GPU inference

``` sh
python generate.py  --task t2v-A14B --size 1280*720 --ckpt_dir ./Wan2.2-T2V-A14B --offload_model True --convert_model_dtype --prompt "Two anthropomorphic cats in comfy boxing gear and bright gloves fight intensely on a spotlighted stage."
```

> 💡 This command can run on a GPU with at least 80GB VRAM.

> 💡If you encounter OOM (Out-of-Memory) issues, you can use the `--offload_model True`, `--convert_model_dtype` and `--t5_cpu` options to reduce GPU memory usage.


- Multi-GPU inference using FSDP + DeepSpeed Ulysses

  We use [PyTorch FSDP](https://docs.pytorch.org/docs/stable/fsdp.html) and [DeepSpeed Ulysses](https://arxiv.org/abs/2309.14509) to accelerate inference.


``` sh
torchrun --nproc_per_node=8 generate.py --task t2v-A14B --size 1280*720 --ckpt_dir ./Wan2.2-T2V-A14B --dit_fsdp --t5_fsdp --ulysses_size 8 --prompt "Two anthropomorphic cats in comfy boxing gear and bright gloves fight intensely on a spotlighted stage."
```


##### (2) Using Prompt Extension

Extending the prompts can effectively enrich the details in the generated videos, further enhancing the video quality. Therefore, we recommend enabling prompt extension. We provide the following two methods for prompt extension:

- Use the Dashscope API for extension.
  - Apply for a `dashscope.api_key` in advance ([EN](https://www.alibabacloud.com/help/en/model-studio/getting-started/first-api-call-to-qwen) | [CN](https://help.aliyun.com/zh/model-studio/getting-started/first-api-call-to-qwen)).
  - Configure the environment variable `DASH_API_KEY` to specify the Dashscope API key. For users of Alibaba Cloud's international site, you also need to set the environment variable `DASH_API_URL` to 'https://dashscope-intl.aliyuncs.com/api/v1'. For more detailed instructions, please refer to the [dashscope document](https://www.alibabacloud.com/help/en/model-studio/developer-reference/use-qwen-by-calling-api?spm=a2c63.p38356.0.i1).
  - Use the `qwen-plus` model for text-to-video tasks and `qwen-vl-max` for image-to-video tasks.
  - You can modify the model used for extension with the parameter `--prompt_extend_model`. For example:
```sh
DASH_API_KEY=your_key torchrun --nproc_per_node=8 generate.py  --task t2v-A14B --size 1280*720 --ckpt_dir ./Wan2.2-T2V-A14B --dit_fsdp --t5_fsdp --ulysses_size 8 --prompt "Two anthropomorphic cats in comfy boxing gear and bright gloves fight intensely on a spotlighted stage" --use_prompt_extend --prompt_extend_method 'dashscope' --prompt_extend_target_lang 'zh'
```

- Using a local model for extension.

  - By default, the Qwen model on HuggingFace is used for this extension. Users can choose Qwen models or other models based on the available GPU memory size.
  - For text-to-video tasks, you can use models like `Qwen/Qwen2.5-14B-Instruct`, `Qwen/Qwen2.5-7B-Instruct` and `Qwen/Qwen2.5-3B-Instruct`.
  - For image-to-video tasks, you can use models like `Qwen/Qwen2.5-VL-7B-Instruct` and `Qwen/Qwen2.5-VL-3B-Instruct`.
  - Larger models generally provide better extension results but require more GPU memory.
  - You can modify the model used for extension with the parameter `--prompt_extend_model` , allowing you to specify either a local model path or a Hugging Face model. For example:

``` sh
torchrun --nproc_per_node=8 generate.py  --task t2v-A14B --size 1280*720 --ckpt_dir ./Wan2.2-T2V-A14B --dit_fsdp --t5_fsdp --ulysses_size 8 --prompt "Two anthropomorphic cats in comfy boxing gear and bright gloves fight intensely on a spotlighted stage" --use_prompt_extend --prompt_extend_method 'local_qwen' --prompt_extend_target_lang 'zh'
```


#### Run Image-to-Video Generation

This repository supports the `Wan2.2-I2V-A14B` Image-to-Video model and can simultaneously support video generation at 480P and 720P resolutions.


- Single-GPU inference
```sh
python generate.py --task i2v-A14B --size 1280*720 --ckpt_dir ./Wan2.2-I2V-A14B --offload_model True --convert_model_dtype --image examples/i2v_input.JPG --prompt "Summer beach vacation style, a white cat wearing sunglasses sits on a surfboard. The fluffy-furred feline gazes directly at the camera with a relaxed expression. Blurred beach scenery forms the background featuring crystal-clear waters, distant green hills, and a blue sky dotted with white clouds. The cat assumes a naturally relaxed posture, as if savoring the sea breeze and warm sunlight. A close-up shot highlights the feline's intricate details and the refreshing atmosphere of the seaside."
```

> This command can run on a GPU with at least 80GB VRAM.

> 💡For the Image-to-Video task, the `size` parameter represents the area of the generated video, with the aspect ratio following that of the original input image.


- Multi-GPU inference using FSDP + DeepSpeed Ulysses

```sh
torchrun --nproc_per_node=8 generate.py --task i2v-A14B --size 1280*720 --ckpt_dir ./Wan2.2-I2V-A14B --image examples/i2v_input.JPG --dit_fsdp --t5_fsdp --ulysses_size 8 --prompt "Summer beach vacation style, a white cat wearing sunglasses sits on a surfboard. The fluffy-furred feline gazes directly at the camera with a relaxed expression. Blurred beach scenery forms the background featuring crystal-clear waters, distant green hills, and a blue sky dotted with white clouds. The cat assumes a naturally relaxed posture, as if savoring the sea breeze and warm sunlight. A close-up shot highlights the feline's intricate details and the refreshing atmosphere of the seaside."
```

- Image-to-Video Generation without prompt

```sh
DASH_API_KEY=your_key torchrun --nproc_per_node=8 generate.py --task i2v-A14B --size 1280*720 --ckpt_dir ./Wan2.2-I2V-A14B --prompt '' --image examples/i2v_input.JPG --dit_fsdp --t5_fsdp --ulysses_size 8 --use_prompt_extend --prompt_extend_method 'dashscope'
```

> 💡The model can generate videos solely from the input image. You can use prompt extension to generate prompt from the image.

> The process of prompt extension can be referenced [here](#2-using-prompt-extention).

#### Run Text-Image-to-Video Generation

This repository supports the `Wan2.2-TI2V-5B` Text-Image-to-Video model and can support video generation at 720P resolutions.


- Single-GPU Text-to-Video inference
```sh
python generate.py --task ti2v-5B --size 1280*704 --ckpt_dir ./Wan2.2-TI2V-5B --offload_model True --convert_model_dtype --t5_cpu --prompt "Two anthropomorphic cats in comfy boxing gear and bright gloves fight intensely on a spotlighted stage"
```

> 💡Unlike other tasks, the 720P resolution of the Text-Image-to-Video task is `1280*704` or `704*1280`.

> This command can run on a GPU with at least 24GB VRAM (e.g, RTX 4090 GPU).

> 💡If you are running on a GPU with at least 80GB VRAM, you can remove the `--offload_model True`, `--convert_model_dtype` and `--t5_cpu` options to speed up execution.


- Single-GPU Image-to-Video inference
```sh
python generate.py --task ti2v-5B --size 1280*704 --ckpt_dir ./Wan2.2-TI2V-5B --offload_model True --convert_model_dtype --t5_cpu --image examples/i2v_input.JPG --prompt "Summer beach vacation style, a white cat wearing sunglasses sits on a surfboard. The fluffy-furred feline gazes directly at the camera with a relaxed expression. Blurred beach scenery forms the background featuring crystal-clear waters, distant green hills, and a blue sky dotted with white clouds. The cat assumes a naturally relaxed posture, as if savoring the sea breeze and warm sunlight. A close-up shot highlights the feline's intricate details and the refreshing atmosphere of the seaside."
```

> 💡If the image parameter is configured, it is an Image-to-Video generation; otherwise, it defaults to a Text-to-Video generation.

> 💡Similar to Image-to-Video, the `size` parameter represents the area of the generated video, with the aspect ratio following that of the original input image.


- Multi-GPU inference using FSDP + DeepSpeed Ulysses

```sh
torchrun --nproc_per_node=8 generate.py --task ti2v-5B --size 1280*704 --ckpt_dir ./Wan2.2-TI2V-5B --dit_fsdp --t5_fsdp --ulysses_size 8 --image examples/i2v_input.JPG --prompt "Summer beach vacation style, a white cat wearing sunglasses sits on a surfboard. The fluffy-furred feline gazes directly at the camera with a relaxed expression. Blurred beach scenery forms the background featuring crystal-clear waters, distant green hills, and a blue sky dotted with white clouds. The cat assumes a naturally relaxed posture, as if savoring the sea breeze and warm sunlight. A close-up shot highlights the feline's intricate details and the refreshing atmosphere of the seaside."
```

> The process of prompt extension can be referenced [here](#2-using-prompt-extention).

#### Run Speech-to-Video Generation

This repository supports the `Wan2.2-S2V-14B` Speech-to-Video model and can simultaneously support video generation at 480P and 720P resolutions.

- Single-GPU Speech-to-Video inference

```sh
python generate.py  --task s2v-14B --size 1024*704 --ckpt_dir ./Wan2.2-S2V-14B/ --offload_model True --convert_model_dtype --prompt "Summer beach vacation style, a white cat wearing sunglasses sits on a surfboard."  --image "examples/i2v_input.JPG" --audio "examples/talk.wav"
# Without setting --num_clip, the generated video length will automatically adjust based on the input audio length

# You can use CosyVoice to generate audio with --enable_tts
python generate.py  --task s2v-14B --size 1024*704 --ckpt_dir ./Wan2.2-S2V-14B/ --offload_model True --convert_model_dtype --prompt "Summer beach vacation style, a white cat wearing sunglasses sits on a surfboard."  --image "examples/i2v_input.JPG" --enable_tts --tts_prompt_audio "examples/zero_shot_prompt.wav" --tts_prompt_text "希望你以后能够做的比我还好呦。" --tts_text "收到好友从远方寄来的生日礼物，那份意外的惊喜与深深的祝福让我心中充满了甜蜜的快乐，笑容如花儿般绽放。"
```

> 💡 This command can run on a GPU with at least 80GB VRAM.

- Multi-GPU inference using FSDP + DeepSpeed Ulysses

```sh
torchrun --nproc_per_node=8 generate.py --task s2v-14B --size 1024*704 --ckpt_dir ./Wan2.2-S2V-14B/ --dit_fsdp --t5_fsdp --ulysses_size 8 --prompt "Summer beach vacation style, a white cat wearing sunglasses sits on a surfboard." --image "examples/i2v_input.JPG" --audio "examples/talk.wav"
```

- Pose + Audio driven generation

```sh
torchrun --nproc_per_node=8 generate.py --task s2v-14B --size 1024*704 --ckpt_dir ./Wan2.2-S2V-14B/ --dit_fsdp --t5_fsdp --ulysses_size 8 --prompt "a person is singing" --image "examples/pose.png" --audio "examples/sing.MP3" --pose_video "./examples/pose.mp4" 
```

> 💡For the Speech-to-Video task, the `size` parameter represents the area of the generated video, with the aspect ratio following that of the original input image.

> 💡The model can generate videos from audio input combined with reference image and optional text prompt.

> 💡The `--pose_video` parameter enables pose-driven generation, allowing the model to follow specific pose sequences while generating videos synchronized with audio input.

> 💡The `--num_clip` parameter controls the number of video clips generated, useful for quick preview with shorter generation time.

Please visit our project page to see more examples and learn about the scenarios suitable for this model.

#### Run Wan-Animate 

Wan-Animate takes a video and a character image as input, and generates a video in either "animation" or "replacement" mode. 

1. animation mode： The model generates a video of the character image that mimics the human motion in the input video.
2. replacement mode: The model replaces the character image with the input video.

Please visit our [project page](https://humanaigc.github.io/wan-animate) to see more examples and learn about the scenarios suitable for this model.

##### (1) Preprocessing 
The input video should be preprocessed into several materials before be feed into the inference process.  Please refer to the following processing flow, and more details about preprocessing can be found in [UserGuider](https://github.com/Wan-Video/Wan2.2/blob/main/wan/modules/animate/preprocess/UserGuider.md).

* For animation
```bash
python ./wan/modules/animate/preprocess/preprocess_data.py \
    --ckpt_path ./Wan2.2-Animate-14B/process_checkpoint \
    --video_path ./examples/wan_animate/animate/video.mp4 \
    --refer_path ./examples/wan_animate/animate/image.jpeg \
    --save_path ./examples/wan_animate/animate/process_results \
    --resolution_area 1280 720 \
    --retarget_flag \
    --use_flux
```
* For replacement
```bash
python ./wan/modules/animate/preprocess/preprocess_data.py \
    --ckpt_path ./Wan2.2-Animate-14B/process_checkpoint \
    --video_path ./examples/wan_animate/replace/video.mp4 \
    --refer_path ./examples/wan_animate/replace/image.jpeg \
    --save_path ./examples/wan_animate/replace/process_results \
    --resolution_area 1280 720 \
    --iterations 3 \
    --k 7 \
    --w_len 1 \
    --h_len 1 \
    --replace_flag
```
##### (2) Run in animation mode 

* Single-GPU inference 

```bash
python generate.py --task animate-14B --ckpt_dir ./Wan2.2-Animate-14B/ --src_root_path ./examples/wan_animate/animate/process_results/ --refert_num 1
```

* Multi-GPU inference using FSDP + DeepSpeed Ulysses

```bash
python -m torch.distributed.run --nnodes 1 --nproc_per_node 8 generate.py --task animate-14B --ckpt_dir ./Wan2.2-Animate-14B/ --src_root_path ./examples/wan_animate/animate/process_results/ --refert_num 1 --dit_fsdp --t5_fsdp --ulysses_size 8
```

* Diffusers Pipeline

```python
from diffusers import WanAnimatePipeline
from diffusers.utils import export_to_video, load_image, load_video

device = "cuda:0"
dtype = torch.bfloat16
model_id = "Wan-AI/Wan2.2-Animate-14B-Diffusers"
pipe = WanAnimatePipeline.from_pretrained(model_id torch_dtype=dtype)
pipe.to(device)

seed = 42
prompt = "People in the video are doing actions."

# Animation
image = load_image("/path/to/animate/reference/image/src_ref.png")
pose_video = load_video("/path/to/animate/pose/video/src_pose.mp4")
face_video = load_video("/path/to/animate/face/video/src_face.mp4")

animate_video = pipe(
    image=image,
    pose_video=pose_video,
    face_video=face_video,
    prompt=prompt,
    mode="animate",
    segment_frame_length=77,  # clip_len in original code
    prev_segment_conditioning_frames=1,  # refert_num in original code
    guidance_scale=1.0,
    num_inference_steps=20,
    generator=torch.Generator(device=device).manual_seed(seed),
).frames[0]
export_to_video(animate_video, "diffusers_animate.mp4", fps=30)
```

##### (3) Run in replacement mode 

* Single-GPU inference 

```bash
python generate.py --task animate-14B --ckpt_dir ./Wan2.2-Animate-14B/ --src_root_path ./examples/wan_animate/replace/process_results/ --refert_num 1 --replace_flag --use_relighting_lora 
```

* Multi-GPU inference using FSDP + DeepSpeed Ulysses

```bash
python -m torch.distributed.run --nnodes 1 --nproc_per_node 8 generate.py --task animate-14B --ckpt_dir ./Wan2.2-Animate-14B/ --src_root_path ./examples/wan_animate/replace/process_results/src_pose.mp4  --refert_num 1 --replace_flag --use_relighting_lora --dit_fsdp --t5_fsdp --ulysses_size 8
```

* Diffusers Pipeline

```python
# create pipeline as in the Animation code ☝️

# Replacement
image = load_image("/path/to/replace/reference/image/src_ref.png")
pose_video = load_video("/path/to/replace/pose/video/src_pose.mp4")
face_video = load_video("/path/to/replace/face/video/src_face.mp4")
background_video = load_video("/path/to/replace/background/video/src_bg.mp4")
mask_video = load_video("/path/to/replace/mask/video/src_mask.mp4")

replace_video = pipe(
    image=image,
    pose_video=pose_video,
    face_video=face_video,
    background_video=background_video,
    mask_video=mask_video,
    prompt=prompt,
    mode="replace",
    segment_frame_length=77,  # clip_len in original code
    prev_segment_conditioning_frames=1,  # refert_num in original code
    guidance_scale=1.0,
    num_inference_steps=20,
    generator=torch.Generator(device=device).manual_seed(seed),
).frames[0]
export_to_video(replace_video, "diffusers_replace.mp4", fps=30)
```

> 💡 If you're using **Wan-Animate**, we do not recommend using LoRA models trained on `Wan2.2`, since weight changes during training may lead to unexpected behavior.

## Computational Efficiency on Different GPUs

We test the computational efficiency of different **Wan2.2** models on different GPUs in the following table. The results are presented in the format: **Total time (s) / peak GPU memory (GB)**.


<div align="center">
    <img src="assets/comp_effic.png" alt="" style="width: 80%;" />
</div>

> The parameter settings for the tests presented in this table are as follows:
> (1) Multi-GPU: 14B: `--ulysses_size 4/8 --dit_fsdp --t5_fsdp`, 5B: `--ulysses_size 4/8 --offload_model True --convert_model_dtype --t5_cpu`; Single-GPU: 14B: `--offload_model True --convert_model_dtype`, 5B: `--offload_model True --convert_model_dtype --t5_cpu`
(--convert_model_dtype converts model parameter types to config.param_dtype);
> (2) The distributed testing utilizes the built-in FSDP and Ulysses implementations, with FlashAttention3 deployed on Hopper architecture GPUs;
> (3) Tests were run without the `--use_prompt_extend` flag;
> (4) Reported results are the average of multiple samples taken after the warm-up phase.


-------

## Introduction of Wan2.2

**Wan2.2** builds on the foundation of Wan2.1 with notable improvements in generation quality and model capability. This upgrade is driven by a series of key technical innovations, mainly including the Mixture-of-Experts (MoE) architecture, upgraded training data, and high-compression video generation.

##### (1) Mixture-of-Experts (MoE) Architecture

Wan2.2 introduces Mixture-of-Experts (MoE) architecture into the video generation diffusion model. MoE has been widely validated in large language models as an efficient approach to increase total model parameters while keeping inference cost nearly unchanged. In Wan2.2, the A14B model series adopts a two-expert design tailored to the denoising process of diffusion models: a high-noise expert for the early stages, focusing on overall layout; and a low-noise expert for the later stages, refining video details. Each expert model has about 14B parameters, resulting in a total of 27B parameters but only 14B active parameters per step, keeping inference computation and GPU memory nearly unchanged.

<div align="center">
    <img src="assets/moe_arch.png" alt="" style="width: 90%;" />
</div>

The transition point between the two experts is determined by the signal-to-noise ratio (SNR), a metric that decreases monotonically as the denoising step $t$ increases. At the beginning of the denoising process, $t$ is large and the noise level is high, so the SNR is at its minimum, denoted as ${SNR}_{min}$. In this stage, the high-noise expert is activated. We define a threshold step ${t}_{moe}$ corresponding to half of the ${SNR}_{min}$, and switch to the low-noise expert when $t<{t}_{moe}$.

<div align="center">
    <img src="assets/moe_2.png" alt="" style="width: 90%;" />
</div>

To validate the effectiveness of the MoE architecture, four settings are compared based on their validation loss curves. The baseline **Wan2.1** model does not employ the MoE architecture. Among the MoE-based variants, the **Wan2.1 & High-Noise Expert** reuses the Wan2.1 model as the low-noise expert while uses the  Wan2.2's high-noise expert, while the **Wan2.1 & Low-Noise Expert** uses Wan2.1 as the high-noise expert and employ the Wan2.2's low-noise expert. The **Wan2.2 (MoE)** (our final version) achieves the lowest validation loss, indicating that its generated video distribution is closest to ground-truth and exhibits superior convergence.


##### (2) Efficient High-Definition Hybrid TI2V
To enable more efficient deployment, Wan2.2 also explores a high-compression design. In addition to the 27B MoE models, a 5B dense model, i.e., TI2V-5B, is released. It is supported by a high-compression Wan2.2-VAE, which achieves a $T\times H\times W$ compression ratio of $4\times16\times16$, increasing the overall compression rate to 64 while maintaining high-quality video reconstruction. With an additional patchification layer, the total compression ratio of TI2V-5B reaches $4\times32\times32$. Without specific optimization, TI2V-5B can generate a 5-second 720P video in under 9 minutes on a single consumer-grade GPU, ranking among the fastest 720P@24fps video generation models. This model also natively supports both text-to-video and image-to-video tasks within a single unified framework, covering both academic research and practical applications.


<div align="center">
    <img src="assets/vae.png" alt="" style="width: 80%;" />
</div>



##### Comparisons to SOTAs
We compared Wan2.2 with leading closed-source commercial models on our new Wan-Bench 2.0, evaluating performance across multiple crucial dimensions. The results demonstrate that Wan2.2 achieves superior performance compared to these leading models.


<div align="center">
    <img src="assets/performance.png" alt="" style="width: 90%;" />
</div>

## Citation
If you find our work helpful, please cite us.

```
@article{wan2025,
      title={Wan: Open and Advanced Large-Scale Video Generative Models}, 
      author={Team Wan and Ang Wang and Baole Ai and Bin Wen and Chaojie Mao and Chen-Wei Xie and Di Chen and Feiwu Yu and Haiming Zhao and Jianxiao Yang and Jianyuan Zeng and Jiayu Wang and Jingfeng Zhang and Jingren Zhou and Jinkai Wang and Jixuan Chen and Kai Zhu and Kang Zhao and Keyu Yan and Lianghua Huang and Mengyang Feng and Ningyi Zhang and Pandeng Li and Pingyu Wu and Ruihang Chu and Ruili Feng and Shiwei Zhang and Siyang Sun and Tao Fang and Tianxing Wang and Tianyi Gui and Tingyu Weng and Tong Shen and Wei Lin and Wei Wang and Wei Wang and Wenmeng Zhou and Wente Wang and Wenting Shen and Wenyuan Yu and Xianzhong Shi and Xiaoming Huang and Xin Xu and Yan Kou and Yangyu Lv and Yifei Li and Yijing Liu and Yiming Wang and Yingya Zhang and Yitong Huang and Yong Li and You Wu and Yu Liu and Yulin Pan and Yun Zheng and Yuntao Hong and Yupeng Shi and Yutong Feng and Zeyinzi Jiang and Zhen Han and Zhi-Fan Wu and Ziyu Liu},
      journal = {arXiv preprint arXiv:2503.20314},
      year={2025}
}
```

## License Agreement
The models in this repository are licensed under the Apache 2.0 License. We claim no rights over the your generated contents, granting you the freedom to use them while ensuring that your usage complies with the provisions of this license. You are fully accountable for your use of the models, which must not involve sharing any content that violates applicable laws, causes harm to individuals or groups, disseminates personal information intended for harm, spreads misinformation, or targets vulnerable populations. For a complete list of restrictions and details regarding your rights, please refer to the full text of the [license](LICENSE.txt).


## Acknowledgements

We would like to thank the contributors to the [SD3](https://huggingface.co/stabilityai/stable-diffusion-3-medium), [Qwen](https://huggingface.co/Qwen), [umt5-xxl](https://huggingface.co/google/umt5-xxl), [diffusers](https://github.com/huggingface/diffusers) and [HuggingFace](https://huggingface.co) repositories, for their open research.



## Contact Us
If you would like to leave a message to our research or product teams, feel free to join our [Discord](https://discord.gg/AKNgpMK4Yj) or [WeChat groups](https://gw.alicdn.com/imgextra/i2/O1CN01tqjWFi1ByuyehkTSB_!!6000000000015-0-tps-611-1279.jpg)!

