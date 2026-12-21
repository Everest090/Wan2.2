# Wan2.2 on a CPU-only machine: the honest cost note

## Plain summary

On a CPU-only machine with 15.6 GiB of RAM, Wan2.2-TI2V-5B (the quantized GGUF
path in this fork) can make short, simple clips. It is slow: one small clip
takes about 10 to 11 minutes, because every step of the model runs on the CPU.
It is best for a single object or a single face in close-up, with a plain
background, shown as a short moving accent inside a cut. It is not a
replacement for a real video model on a graphics card: it fails on wide or
crowded scenes, the motion is small, and long clips break. Use it when a few
seconds of simple, cheap motion is enough and the machine can be left alone
while it works. Do not use it for long shots, complex scenes, or anything with
a deadline shorter than about ten minutes per clip.

## Measured numbers on this CPU VM

Machine: Freebuff CPU VM, 4 vCPU, 15.6 GiB RAM, no NVIDIA GPU, kept `.venv`
(8.1 GB). All clips are 320×576, vertical, 24 fps, seed 42, on a kept ComfyUI
server unless the table says cold. Peak RAM is the ComfyUI server's peak
resident memory (VmHWM from `/proc/<pid>/status`).

| Run | Frames | Seconds at 24 fps | Steps / cfg | Server | Time | Peak RAM |
|---|---|---|---|---|---|---|
| Sunflower, clear clip | 9 | 0.375 s | 6 / 5.0 | warm | 552 s | 11.6 GiB |
| Sunflower, clear clip | 9 | 0.375 s | 8 / 5.0 | warm | 692 s | 14.4 GiB |
| Car prompt (smear) | 9 | 0.375 s | 6 / 5.0 | cold | 702 s | 11.56 GiB |
| Apple on a white plate | 9 | 0.375 s | 6 / 5.0 | cold | 660 s | 11.6 GiB |
| Apple, `long` preset (direct run) | 17 | 0.708 s | 6 / 5.0 | cold | 1022 s job, about 1098 s wall (18.3 min) | 11.59 GiB |
| Apple, `long` preset (batch_clips.py) | 17 | 0.708 s | 6 / 5.0 | cold | 962 s job, 973 s wall (16.2 min) | 11.55 GiB |
| Red mug on a wooden table | 9 | 0.375 s | 6 / 5.0 | warm | 571 s | 11.6 GiB |
| Image-to-video from a still | 9 | 0.375 s | 6 / 5.0 | cold | 673 s | 11.54 GiB |
| Sunflower, longer clip | 17 | 0.708 s | 6 / 5.0 | cold | 952 s (15.9 min) | 11.57 GiB |
| Sunflower, too long | 33 | 1.375 s | 6 / 5.0 | cold | 1713 s (28.6 min) | 11.56 GiB |

The 33-frame clip drifts into yellow-green mush from about frame 6 to frame 30,
so it is not usable. The 17-frame sunflower clip stays stable over all 17 frames
but is softer and more overexposed than the 9-frame clips. The 17-frame apple
clip made with the `long` preset was not clean: a washed-out pink smear with
magenta banding, not a clear apple. The two apple runs (direct and through
`tools/batch_clips.py`) gave the same result: same frame pixels and MP4,
962–1022 s job time. Going from 9 to 17 frames adds about 5 to 7 minutes
(973–1098 s wall vs 660 s wall for 9 frames), so a 0.7 second clip costs about
16 to 18 minutes. The model config recommends 50 steps; that would take about
62 minutes of sampling on this CPU and was not run. GPU mode was not tested
here (no NVIDIA GPU).

## When it is worth using on a CPU-only machine

- **Single-object close-ups with a plain background.** A fresh apple on a white
  plate came out clean: clearly an apple, clean colors, no smear, stable for
  all 9 frames. A red mug on a wooden table was recognizable, though
  over-saturated and blocky at the edges.
- **A single face close-up.** Eyes, nose, and lips were clear (soft, with edge
  smears on one side). The mouth did not move for the prompt "talks".
- **Short motion accents.** A 9-frame clip (0.375 s) can sit inside a cut as a
  moving beat: the sunflower, apple, and red mug all stay stable and do not
  break over the clip. The small sway is enough for an accent. A 17-frame clip
  (0.708 s, `--preset long`) is only usable when its frames pass a look check:
  the sunflower stayed clear (soft and overexposed) over all 17 frames, but the
  apple came out as a washed-out pink smear.
- **A still plus two or three motion words.** Image-to-video from a still keeps
  the subject and framing in every frame, and a two- or three-word prompt
  ("petals sway gently") is enough, at the same time cost as text-only. It is
  the most reliable way to get a chosen subject on CPU.
- **When the slow wait is hidden.** A clip takes 10 to 11 minutes and the run
  needs about 11.6 GiB of free RAM. Run several shots in the background with
  `tools/batch_clips.py` (one shot list, one clip per shot), and do other work
  while the machine runs them.

## When it is not worth using

- **Wide or multi-object scenes.** A bedroom prompt gave a warped jumble of
  panels with no clear bed, and it warped more over the 9 frames. A car on a
  mountain road gave a smear at both 6 and 8 steps. If the scene needs a
  layout, several objects, or a sense of space, this model at this size fails.
- **Long shots.** 33 frames (1.375 s) drifts into mush and takes 28.6 minutes.
  The longest usable shot is 17 frames (0.708 s, about 16–18 minutes cold), and
  only for prompts that stay clean at that length (the sunflower did; the apple
  did not). Check every 17-frame clip before use.
- **Real motion from text.** "A woman talks to the camera" gave a closed mouth;
  "camera pushes in and the flower turns" moved less than "petals sway
  gently". Text prompts do not control motion size well, and a short prompt
  without a subject noun ("petals sway gently" as text-only) gave an abstract
  plant pattern.
- **Anything that needs sharp, photoreal detail or exact colors.** Results are
  soft and over-saturated, with blocky edges, like a painting.
- **When time or RAM is tight.** About 10 to 11 minutes per usable 9-frame
  clip, or 16 to 18 minutes for 17 frames, and about 11.6 GiB peak RAM (14.4 GiB
  for the 8-step `reel` preset). A deadline shorter than that, or a machine with
  less free RAM, is not a fit.

## Fitting it into a reel

Treat the model as a small motion accent, not the main footage. Make one
9-frame clip (0.375 s) or, for a longer beat, a 17-frame clip (0.708 s, `--preset
long`), then place it inside a cut where a short moving beat helps: a 0.4 to 0.7
second shot between longer clips, a background plate, or a repeated object. The
17-frame clip costs about 6 extra minutes over the 9-frame clip (about 16–18 min
vs 11 min), so use it only when the 9-frame version of that prompt is already
clean and you have checked the 17-frame result. The `long` preset works through
both the main script (`bash run_gguf_comfyui.sh --cpu --preset long ...`) and
`tools/batch_clips.py` (fifth field of a text shot line, or "preset" in JSON). Use a
still you already like as the first frame and add two or three motion words
("petals sway gently"); this keeps the subject and avoids the wide-scene
failures. Because each clip takes 10 to 16 minutes, start a small batch in the
background between other tasks and collect the clips when they finish. Do not
depend on it for back-to-back long cuts, and check every clip's frames before
using it: clarity depends on the prompt, and a smear can happen even at 8
steps.
