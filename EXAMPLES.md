# Wan2.2 GGUF examples

Short copy-paste commands for the GGUF + ComfyUI path in this fork. Run them from the folder that contains `Wan2.2/`. In the Freebuff workspace that is the workspace root. Inside the fork root, drop the `Wan2.2/` prefix.

## Check the install

```sh
# verify weights, packages, ComfyUI, pip check, and CPU/GPU mode (about 10-20 s when cached; mostly weight hashing)
bash Wan2.2/run_gguf_comfyui.sh --check

# also check the setup marker, weight links, and the workflow (about 10-20 s when cached; one cold-cache run took 106 s)
bash Wan2.2/run_gguf_comfyui.sh --self-test

# check the main script options in one command (161 checks; no server, no generation; needs the installed setup)
bash Wan2.2/test_run_options.sh

# light CI check (shell syntax, --dry-run, --emit-workflow; needs no weights, ComfyUI, or venv)
bash Wan2.2/ci_check.sh
```

## See the plan first

```sh
bash Wan2.2/run_gguf_comfyui.sh --dry-run --cpu \
  --prompt "A red ball bounces on a wooden table." \
  --width 256 --height 160 --length 5 --steps 1
```

Prints the size, settings, and planned job lines, then exits. No setup, no server, no generation.

## CPU presets

All four presets use cfg 5.0 (the model config value; the config recommends 50 steps) and 6 or 8 steps. The first presets used 1 step, cfg 1.0, which gave a blurry picture. Clear output also depends on the prompt: on a car prompt on 2026-12-20, 6 steps (702 s cold, 11.56 GiB peak RAM) and 8 steps (811 s cold, 11.54 GiB peak RAM) both gave a smear, so `reel` stays at 8 steps and the 6-step `draft`/`standard` setting is only proven clear on the sunflower prompt. Explicit `--width`, `--height`, `--length`, `--steps`, and `--cfg` values override the preset, in any order.

| Preset | Size | Frames | Steps | cfg | Measured row |
|---|---|---|---|---|---|
| `draft` | 320×576 | 9 | 6 | 5.0 | 552 s on a warm reused server, 74.81 s step, 11.6 GiB peak server RAM (2026-12-20, sunflower prompt): clear sunflower close-up, same look as `reel` and 140 s faster |
| `standard` | 320×576 | 9 | 6 | 5.0 | same setting as `draft` (552 s on a warm server, 11.6 GiB peak, clear sunflower); the earlier 512×320, 5 frames setting was run at 8 steps (591 s, 11.60 GiB peak, blurry) and 12 steps (812 s cold, 11.59 GiB peak, clear) |
| `long` | 320×576 | 17 | 6 | 5.0 | 952 s cold (15.9 min), 110.56 s step, 11.57 GiB peak RAM (2026-12-20, sunflower prompt): 0.708 s at 24 fps; bright sunflower close-up, stable over all 17 frames, softer and more overexposed than the 9-frame clips. 33 frames drifts into mush (1713 s cold) |
| `reel` | 320×576 | 9 | 8 | 5.0 | 692 s on a warm server, 73.80 s step, 14.40 GiB peak RAM (2026-12-20, 8 steps, sunflower prompt): clear sunflower close-up; vertical, close to 9:16. Kept at 8 steps after a 6-step run with a car prompt gave a smear (702 s cold, 11.56 GiB peak RAM), as did 8 steps on that prompt (811 s cold, 11.54 GiB peak RAM) |

A preset sets width and height, so it takes priority over the size from `--image`. Pass `--width` or `--height` to change one side.

```sh
bash Wan2.2/run_gguf_comfyui.sh --cpu --preset draft
bash Wan2.2/run_gguf_comfyui.sh --cpu --preset standard
bash Wan2.2/run_gguf_comfyui.sh --cpu --preset long
bash Wan2.2/run_gguf_comfyui.sh --cpu --preset reel

# inspect or verify without a server
bash Wan2.2/run_gguf_comfyui.sh --dry-run --cpu --preset draft
bash Wan2.2/run_gguf_comfyui.sh --self-test --preset standard

# explicit options override the preset
bash Wan2.2/run_gguf_comfyui.sh --dry-run --cpu --preset standard --width 768 --steps 3 --cfg 5.0
```

A bad preset name exits 2 with `Unknown --preset value`. `--self-test` checks that the workflow has the preset size, frame count, steps, and cfg.

Measured on CPU on 2026-12-20 with `--keep-server`: for `draft`, job 1 on a new server took 131 s and job 2 on the same server took 70 s (ComfyUI prompt time 123.40 s and 61.64 s). For `standard`, job 1 on a new server took 161 s and job 2 on the same server took 131 s (159.40 s and 123.95 s). All four runs used 5 frames, 1 step, cfg 1.0, and seed 42. A later `standard` run on 2026-12-20 (same 512×320, 5 frames, 1 step, cfg 1.0, seed 42) measured 69.22 s for its one step, 509.83 s of ComfyUI prompt time (512 s script time), and 13.78 GiB peak server RAM (VmHWM): the server process reached 14,448,028 kB resident on this 15.6 GiB RAM VM. That session was slower and busier than the others (earlier standard steps were 31.86 s and 35.40 s, and the 2026-12-19 benchmark step was 41.5 s with a 11.9 GiB peak), so times and peak RAM vary between sessions.

After the preset fix on 2026-12-20 (all four runs below used the sunflower prompt, seed 42, on this 15.6 GiB RAM 4-vCPU VM; peak RAM is server VmHWM from `/proc/<pid>/status`). `draft` first ran at 256×160, 5 frames with 4 steps, cfg 5.0 on a cold server: exit 0, 271 s (34.94 s step), 10.38 GiB peak server RAM, 5 frames and a 17,591-byte MP4 (`wan2.2_ti2v_5b_run_20261220_132252.mp4`); I opened frames 1, 3, and 5: abstract yellow and green blocks, no flower. Raising only the steps to 6 at 256×160, 5 frames, cfg 5.0 on a cold server (kept running) took 311 s (33.41 s step), peaked at 11.60 GiB, and wrote 5 frames and a 21,093-byte MP4 (`wan2.2_ti2v_5b_run_20261220_132916.mp4`); frames 1, 3, and 5 were still abstract yellow and olive blocks with no flower. So 256×160 did not give a clear picture at 4 or 6 steps. `draft` now uses 320×576, 9 frames, 6 steps, cfg 5.0 (the `reel` size at 6 steps). A real run with those settings (`--preset reel --steps 6`, cfg 5.0, warm reused server) exited 0 in 552 s (74.81 s step), with 11.6 GiB peak server RAM (VmHWM 12,161,944 kB, already reached by the earlier 6-step run on the same server; the run's own VmRSS peaked at 12,070,028 kB = 11.51 GiB) and 5.9 GiB lowest free RAM; it wrote 9 frames and a 60,132-byte MP4 (`wan2.2_ti2v_5b_run_20261220_133530.mp4`). I opened frames 1, 3, 5, and 7: a clear sunflower close-up with yellow petals, a detailed brown seed center, a stem, and a soft green background. It looks as clear as the 8-step clip and is 140 s faster (552 s vs 692 s); the sway is a little larger (mean frame-to-frame pixel difference 11.92 of 255 vs 7.41). `standard` was then tested at 512×320, 5 frames, 8 steps, cfg 5.0 (cold server): exit 0 in 591 s (55.24 s step), 11.60 GiB peak server RAM, 5 frames and a 20,377-byte MP4 (`wan2.2_ti2v_5b_run_20261220_135529.mp4`). Frames 1, 3, and 5 show a sunflower, but it is very soft: the seed center is a smooth brown blob with no detail (blurry). Raising the steps to 12 (same size and frames, cold server, kept running) exited 0 in 812 s (54.83 s step), peaked at 11.59 GiB server RAM, and wrote 5 frames and a 44,691-byte MP4 (`wan2.2_ti2v_5b_run_20261220_140700.mp4`). Frames 1, 3, and 5 are clear: yellow petals, a dark brown seed center with fine seed texture, and a soft green background; the petals are slightly motion-blurred. Per second, `standard` at 12 steps gives less than `reel`: 5 frames (0.208 s at 24 fps) in 812 s (cold) or about 750 s (warm), vs 9 frames (0.375 s) in 692 s (warm) for `reel`, and 9 frames in 552 s for the 6-step setting. So `standard` now uses the 6-step setting: 320×576, 9 frames, 6 steps, cfg 5.0, the same as `draft`.

`reel` ran on CPU on 2026-12-20 (cold server, 320×576, 9 frames, 1 step, cfg 1.0, seed 42). The first run (ball prompt): exit 0, 271 s script time (ComfyUI prompt 263.54 s, step 51.42 s), 12.42 GiB peak server RAM (VmHWM 13,027,264 kB), 9 non-empty PNG frames, and a decodable 320×576 MP4. The second run used a real prompt (`A yellow sunflower sways in a gentle breeze in a sunny garden, close-up.`): exit 0, 332 s script time (prompt 327.35 s, step 48.69 s), 12.23 GiB peak server RAM (VmHWM 12,824,980 kB), 9 frames and a 53,458-byte MP4, and it passed the blank/frozen check (`Output check OK: 9 frames, all non-empty, none blank or frozen, MP4 decodes.`). The clip is 0.375 s at 24 fps. I opened frames 1, 5, and 9: they are a soft yellow-green blur with no recognizable sunflower, so the clip is not usable as a finished shot. That 1-step default was the cause (no value was clamped; the model config recommends 50 steps, cfg 5.0). The preset now uses 8 steps, cfg 5.0. With the same prompt, 4 steps and cfg 1.0 (362 s, 14.27 GiB peak) gave an abstract yellow/olive texture with no flower, and 8 steps and cfg 5.0 (692 s on the warm server, 73.80 s step, 14.40 GiB peak) gave a recognizable sunflower close-up: yellow petals, a brown and orange seed center, a stem, and a soft green garden background. I opened frames 1, 3, 5, 7, and 9: the flower head is clear, the image is soft and oversaturated like a painting, and the petals and stem shift a little between frames (small sway; mean frame-to-frame pixel difference about 7.4 of 255). It is usable as a short vertical shot of a sunflower, but not as a sharp, photoreal or long clip. The MP4 and its 9 frames are kept on disk (`wan2.2_ti2v_5b_run_20261220_121429.mp4`; the old 1-step clip is `wan2.2_ti2v_5b_run_20261220_024249.mp4`). 320×576 is 5:9, close to 9:16; exact 9:16 with multiples of 32 would be 288×512 (not run yet).

## Small CPU run

On this 4 vCPU, 16 GB RAM VM: a cold single run (256×160, 5 frames, 1 step) took 150.40 s of prompt time at closeout (about 3 minutes including server start), and a warm job on a reused server took 97.96 s. Step time at 256×160 was 29–63 s in the 2026-12-19 benchmark, depending on load on this shared VM.

```sh
bash Wan2.2/run_gguf_comfyui.sh --cpu \
  --prompt "A red ball bounces on a wooden table." \
  --width 256 --height 160 --length 5 --steps 1
```

This example uses 1 step, so the picture is a blur. Use `--preset draft` (6 steps, cfg 5.0) for a clear clip.

Frames go to `ComfyUI/output/wan_run/`. The MP4 is written next to the script as `wan2.2_ti2v_5b_run_<time>.mp4`. Each job also saves its own ComfyUI server log to `run_attempt_artifacts/run_logs/<run name>.log` (ignored by git).

## Start from an image

Width and height come from the image, rounded to the nearest multiple of 32. `--width`/`--height` override that.

```sh
bash Wan2.2/run_gguf_comfyui.sh --cpu --image examples/i2v_input.JPG \
  --width 256 --height 160 --length 5 --steps 1
```

Use `--width 256 --height 160` with the example image on CPU: without them, an 832×1104 image gives 832×1120, which is too slow on CPU. A small image works without `--width`/`--height`. On 2026-12-20 a 100×50 PNG gave 96×64, and a real CPU run with `--image` and no `--width`/`--height` (`--length 5 --steps 1 --cfg 1.0`) exited 0 in 121 s and wrote 5 frames and a 96×64 MP4.

```sh
# small start image, size taken from the image (100x50 -> 96x64)
bash Wan2.2/run_gguf_comfyui.sh --cpu --image /path/to/small.png \
  --length 5 --steps 1 --cfg 1.0
```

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

Runs prompt 1 with seed 42, prompt 1 with seed 7, prompt 2 with seed 42, then prompt 2 with seed 7. Each job has its own file prefix and MP4 name. A real 2×2 run like this took about 7 minutes here on 2026-12-19 and wrote 4 MP4s.

After the run, the script prints a batch summary table with one row per job: job number, prompt (cut to 48 characters), seed, frames written, MP4 path (`none` if no MP4 was made), and job time in seconds. A single run prints the same table with one row. If a job fails, the script still prints the table before it exits 1: the failed row shows `none` for the MP4 and `(failed)` in the Time column (with the frames found, `0` for a submit failure). Add `--continue-on-error` to run the remaining jobs after a failure; the full table prints at the end and the script still exits 1 if any job failed.

```sh
bash Wan2.2/run_gguf_comfyui.sh --dry-run --cpu --prompt-file prompts.txt --seeds 42,7 --preset draft
```

`--dry-run` prints the same table as `Batch summary (preview):` first. It shows the prompt, seed, planned frame count, planned MP4 path, and `(planned)` in the Time column.

### Batch manifest and resume

Each real run saves a JSON batch manifest with one row per job: prompt, seed, frames, MP4 path, time, and status (`pending`, `running`, `finished`, or `failed`). The default path is `Wan2.2/run_attempt_artifacts/manifests/batch_<plan hash>.json`, where the hash covers the settings, prompts, and seeds. To pick your own path, add `--manifest PATH`.

```sh
# first run: runs the jobs and records them in my_batch.json
bash Wan2.2/run_gguf_comfyui.sh --cpu --prompt-file prompts.txt --seeds 42,7 \
  --preset draft --manifest my_batch.json

# same command again: finished jobs are skipped (their MP4 is still on disk)
bash Wan2.2/run_gguf_comfyui.sh --cpu --prompt-file prompts.txt --seeds 42,7 \
  --preset draft --manifest my_batch.json

# preview the manifest path and the jobs that would be skipped (writes nothing)
bash Wan2.2/run_gguf_comfyui.sh --dry-run --cpu --prompt-file prompts.txt --seeds 42,7 \
  --preset draft --manifest my_batch.json
```

A job is marked `finished` only after an output check passes: the expected number of PNG frames (`--length`) must exist, each frame file must be non-empty, no frame may be blank (flat, solid, or gray: RGB pixel range under 8 of 255), the frames must not all be identical (frozen clip), and the MP4 must exist and decode with ffmpeg. If all checks pass the script logs `Output check OK: <n> frames, all non-empty, none blank or frozen, MP4 decodes.` If any check fails, the script prints `Output check failed: ...` with the reason (for example `expected 5 PNG frame(s), found 0`, `MP4 does not decode with ffmpeg`, `frame ... is blank or flat gray (pixel range 0)`, or `all 5 frames are identical (frozen video: no frame differs from frame 1)`), marks the job `failed` in the manifest, and shows it as `(failed)` in the summary table with `none` for the MP4. The blank and frozen checks use Pillow from the venv; if Pillow is missing, they are skipped with a warning. Before a run, a RAM line warns when available memory is low (see "Timeout and retries"), and `--keep-last N` cleans up old outputs (see "Clean up old outputs").

If you omit `--manifest`, a rerun of the same settings, prompts, and seeds finds the same manifest by itself. A job is skipped only when its status is `finished` and its MP4 (if it had one) is still on disk. A failed job, an output check failure, or a finished job whose MP4 was deleted runs again. Skipped rows in the final summary say `(skipped)` in the Time column. Failed rows say `(failed)`. If all jobs are skipped, the script skips setup and does not start the server. The manifest is written after each job starts, finishes, or fails.

```sh
# keep going after a failed job: the rest run, the full table prints, exit is 1
bash Wan2.2/run_gguf_comfyui.sh --cpu --prompt-file prompts.txt --seeds 42,7 \
  --preset draft --continue-on-error

# rerun the same command: finished jobs are skipped, failed jobs run again
bash Wan2.2/run_gguf_comfyui.sh --cpu --prompt-file prompts.txt --seeds 42,7 \
  --preset draft --continue-on-error
```

## Timeout and retries

While a job runs, the script checks the server every `--poll-interval` seconds (default 10). If the server gives no answer for `--poll-timeout` seconds (default 120), the job fails instead of waiting for hours. A network or poll failure is retried `--retries` extra times (default 1; 0 = no retry); frames from a failed attempt are removed before the retry. A model error or a failed output check is not retried.

Each check also prints live progress from the ComfyUI step bar, with a time-left estimate:

```
progress: step 1/3 (33%), left about 1:02, 31.20s/it, job elapsed 0:00
progress: step 2/3 (67%), left about 0:31, 31.10s/it, job elapsed 0:01
progress: step 3/3 (100%), left about 0:00, 31.07s/it, job elapsed 0:02
```

Before the first step bar appears, it prints `progress: waiting Ns, no sampler step yet ...`. A 1-step preset such as `reel` shows `step 1/1 (100%)` when the step ends.

Before the server starts (and in `--dry-run`), the script prints one RAM line:

```
RAM: 14.8 GiB available of 15.6 GiB total (warning limit 14 GiB).
```

If available RAM is below the limit (default 14 GiB), it prints a `WARNING: low RAM:` line that names the measured CPU peaks (11.6 GiB for `draft` at 6 steps, 14.4 GiB for `reel` at 8 steps). The warning does not stop the run. Set the limit with `--ram-warn-gb F`; `0` turns the warning off. The check reads `/proc/meminfo`, so it prints nothing on systems without it.

## Clean up old outputs

`--keep-last N` (default 0 = keep all) deletes older outputs after each finished job. It keeps the newest N MP4s (`wan2.2_ti2v_5b_run_*.mp4` in `Wan2.2/`) and the newest N frame sets (`ComfyUI/output/wan_run/run_*`), ordered by file time. Files from the current run or batch are never deleted.

```sh
# preview what would be removed (nothing is deleted)
bash Wan2.2/run_gguf_comfyui.sh --dry-run --cpu --preset reel --keep-last 3

# keep only the 3 newest MP4s and frame sets after each finished job
bash Wan2.2/run_gguf_comfyui.sh --cpu --preset reel --keep-last 3
```

```sh
# give up after 60 s with no answer and retry twice on a network error
bash Wan2.2/run_gguf_comfyui.sh --cpu --preset reel --poll-timeout 60 --retries 2
```

## Batch clips from a shot list

`tools/batch_clips.py` runs several short clips from one shot list file. Each shot runs with the tested clear CPU setting (320×576, 9 frames, 6 steps, cfg 5.0). The script starts the ComfyUI server on the first shot, reuses it warm for the rest, and stops it at the end. Clips are written as `<number>_<id>.mp4`, with frames in `frames/<number>_<id>/` and logs in `logs/`.

```sh
# from the fork root; about 20 min for these two CPU shots
python3 tools/batch_clips.py --list tools/shot_list_sample.txt --out batch_out/sample
```

Sample shot list (`tools/shot_list_sample.txt`): one shot per line, `id | prompt | optional still image path | optional seed | optional preset`. Blank lines and lines that start with `#` are skipped. A JSON list (`[{"id": ..., "prompt": ..., "image": ..., "seed": ..., "preset": ...}]`) works too. Without a preset, a shot uses 320×576, 9 frames, 6 steps, cfg 5.0; with a preset (`draft`, `standard`, `long`, or `reel`), the script passes `--preset NAME` and that preset's values apply (for example, `long` is 320×576, 17 frames, 6 steps, cfg 5.0).

```text
apple | A fresh apple on a white plate. | | 42
sunflower_i2v | petals sway gently | run_attempt_artifacts/i2v_start_sunflower_320x576.png | 42
apple_long | A fresh apple on a white plate. | | 42 | long
```

Options: `--list FILE` (required), `--out DIR` (required), `--port N` (default 8192), `--mode cpu|gpu` (default cpu). The script prints one line per shot with its time, and exits 1 if any shot fails (the rest still run).

## On an NVIDIA GPU (24 GB VRAM or more)

The GPU path is untested because no GPU was available in this workspace. On this machine the first command fails as designed with `FAIL mode: --gpu requested but CUDA is not available`.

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
bash Wan2.2/run_gguf_comfyui.sh --cpu --keep-server --preset draft
# the next run logs "ComfyUI already running on port 8188; reusing it."
bash Wan2.2/run_gguf_comfyui.sh --cpu --preset draft
# stop it when done (find the pid, then kill it)
pgrep -af 'main\.py --listen'
# kill <pid>
```

Reusing the server skips the model load. On 2026-12-20, with the first 1-step, cfg 1.0 presets, a warm second job took 70 s with `--preset draft` (131 s cold) and 131 s with `--preset standard` (161 s cold). With the new 6-step `draft` and `standard` presets (and 8-step `reel`), sampling takes longer; reuse still saves the model load. For a batch, `--keep-server` is not needed: one server serves all jobs of the batch.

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
# 1. download and verify the 11.6 GB weights (36 s on 2026-12-19; network dependent)
python3 Wan2.2/download_ti2v5b_gguf.py

# 2. recreate .venv, packages, ComfyUI, ComfyUI-GGUF, and weight links
# (108 s on 2026-12-19; Run 5 took about 6.5 minutes on 2026-12-18)
bash Wan2.2/run_gguf_comfyui.sh --setup-only --cpu

# 3. verify (18.0 s and 19.8 s on 2026-12-19, mostly weight hashing)
bash Wan2.2/run_gguf_comfyui.sh --check
bash Wan2.2/run_gguf_comfyui.sh --self-test
```

Restore simulation on 2026-12-19: I removed those three folders, then ran the commands above. The download took 36 s, setup took 108 s, `--check` took 18.0 s, and `--self-test` took 19.8 s. The network speed changes the first two times. Saved output: `run_attempt_artifacts/workspace_restore_check.txt`.

The kept CPU package list is saved in `run_attempt_artifacts/venv_freeze_kept_installed.txt` (190 packages). `run_attempt_artifacts/venv_freeze_current.txt` is the smaller cleaned baseline used by `cleanup_setup.sh`.

## Known limits and out of scope

- GPU mode is untested: this workspace has no NVIDIA GPU. Only the CPU path was run, and `--check --gpu` fails here as designed.
- CPU runs are small (`draft` and `standard` are 320×576 with 9 frames, 6 steps, cfg 5.0; `reel` is 320×576 with 9 frames, 8 steps, cfg 5.0; the benchmark went up to 768×480, 5 frames, 1 step). The longest CPU run was the 512×320, 5 frames `standard` test at 12 steps: 812 s on a cold server, 11.59 GiB peak RAM. `reel` at 8 steps took 692 s on a warm server with 14.4 GiB peak RAM; 6 steps at 320×576 took 552 s on a warm server with 11.6 GiB peak RAM. The README settings (1280×704, 121 frames, 50 steps) were not run on CPU.
- The size taken from an image (`--image` without `--width`/`--height`) was run for real once on CPU: a 100×50 PNG gave 96×64 (5 frames, 1 step, cfg 1.0, exit 0, 121 s, valid 96×64 MP4). The large example image (832×1104 -> 832×1120) was checked by `--self-test` and `--emit-workflow` only, not run.
- Both CPU presets ran for real: on 2026-12-19 `--preset draft` in a 2-job CPU batch (exit 0, 2 MP4s, 131 s and 70 s) and `--preset standard` in a single CPU run (exit 0, 5 frames, MP4, 131 s). On 2026-12-20 each preset ran cold then warm on a kept server: draft 131 s → 70 s, standard 161 s → 131 s. A later standard run measured 69.22 s for its single step and 13.78 GiB peak server RAM (VmHWM). The `reel` preset ran for real on CPU twice on 2026-12-20: 320×576, 9 frames, exit 0, 271 s and 12.42 GiB peak RAM (ball prompt), then 332 s and 12.23 GiB peak RAM (sunflower prompt), 9 frames and a 320×576 MP4 (0.375 s) each. The 1-step sunflower clip passed the output check but looks like a soft yellow-green blur, so it was not usable. After that preset fix, the same prompt with 4 steps and cfg 1.0 (362 s, 14.27 GiB peak) gave an abstract yellow/olive texture with no flower, and with 8 steps and cfg 5.0 (692 s on the warm server, 14.40 GiB peak) gave a recognizable sunflower close-up with small sway; the image is soft and oversaturated, and the clip is 0.375 s (`run_attempt_artifacts/reel_more_steps_20261220.txt`). In the next fix on 2026-12-20, `draft` ran twice at its old 256×160 size: 4 steps, cfg 5.0 (271 s, 10.38 GiB peak) and 6 steps, cfg 5.0 (311 s, 11.60 GiB peak). Both wrote blurry abstract blocks with no flower. `draft` now uses 320×576, 9 frames, 6 steps, cfg 5.0: a real run (`--preset reel --steps 6`, warm server) took 552 s, peaked at 11.6 GiB server RAM, and gave a clear sunflower close-up as good as the 8-step clip. `standard` was then run at 512×320, 5 frames, 8 steps, cfg 5.0 (591 s cold, 11.60 GiB peak): a very soft sunflower (blurry). At 12 steps, cfg 5.0 (812 s cold, 11.59 GiB peak) it was clear, but it gave 5 frames in more time than `reel` gives 9 frames. So `standard` now uses 320×576, 9 frames, 6 steps, cfg 5.0, the same as `draft`. All three presets pass `--dry-run`, `--emit-workflow`, and `--self-test` (`run_attempt_artifacts/draft_standard_presets_20261220.txt`, `run_attempt_artifacts/standard_preset_20261220.txt`).
- Output verification is tested on CPU and with a stub: the 0-frame, broken-MP4, blank-frame, and frozen-frame cases run against a mock ComfyUI stub, not a real failing ComfyUI run. One real CPU run passed the frame-count and MP4 check (5 non-empty frames, decodable MP4); the blank/frozen check is newer and was run on a real CPU clip in the 2026-12-20 vertical clip run (see `RUN_ATTEMPT.md`). The blank/frozen check catches flat frames and fully frozen clips only, not short freezes or near-identical frames.
- Not built: a `--ui` option, a batch CSV export (the manifest is JSON), a hash-pinned package lock file, other GGUF quant files, the official non-GGUF weights, and multi-line prompts (one prompt per line in `--prompt-file`).
- `--self-test` and `test_run_options.sh` pass only on an installed setup; run `--setup-only` first on a fresh machine or after a cleanup.
- Weights, `ComfyUI/`, and `.venv` are local only (not in git, not kept by a Freebuff workspace restore).
- More detail and saved evidence: `README.md`, `RUN_ON_GPU.md`, and `RUN_ATTEMPT.md`.
