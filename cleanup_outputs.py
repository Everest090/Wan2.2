#!/usr/bin/env python3
"""Keep only the newest N runs of frames and MP4s for run_gguf_comfyui.sh.

Python 3 standard library only. Called by run_gguf_comfyui.sh after a job
passes its output check when --keep-last N (N >= 1) is given; also called in
preview mode by --dry-run.

It handles two kinds of output:
  - MP4 files:   <mp4-dir>/wan2.2_ti2v_5b_run_<time>[_suffix].mp4
  - frame sets:  <frames-dir>/run_<time>[_suffix]_<index>_.png (grouped by the
                 base name without the frame index)
The newest N items of each kind, ordered by file modification time (newest
first), are kept. Items whose name contains the protected run timestamp
(--protect TS, the run in progress) are always kept, so jobs of the same
batch never delete each other.

Options:
  --keep N          Number of newest runs to keep (must be 1 or more).
  --mp4-dir DIR     Folder with the MP4 files.
  --frames-dir DIR  Folder with the PNG frames (ComfyUI/output/wan_run).
  --protect TS      Keep every item whose name contains "_TS".
  --dry-run         Print what would be removed; delete nothing.
"""
import argparse
import glob
import os
import re
import sys

MP4_GLOB = "wan2.2_ti2v_5b_run_*.mp4"
FRAME_RE = re.compile(r"^(run_.+)_\d{5}_\.png$")


def collect_mp4s(mp4_dir):
    items = []
    for path in glob.glob(os.path.join(mp4_dir, MP4_GLOB)):
        try:
            mtime = os.path.getmtime(path)
        except OSError:
            continue
        items.append((mtime, path, os.path.basename(path)))
    return items


def collect_frame_sets(frames_dir):
    groups = {}
    for path in glob.glob(os.path.join(frames_dir, "run_*_*.png")):
        m = FRAME_RE.match(os.path.basename(path))
        if not m:
            continue
        base = m.group(1)
        try:
            mtime = os.path.getmtime(path)
        except OSError:
            continue
        group = groups.setdefault(base, {"mtime": 0.0, "paths": []})
        group["mtime"] = max(group["mtime"], mtime)
        group["paths"].append(path)
    return [(g["mtime"], base, g["paths"]) for base, g in groups.items()]


def main():
    ap = argparse.ArgumentParser(description="Keep the newest N runs of frames and MP4s.")
    ap.add_argument("--keep", type=int, required=True)
    ap.add_argument("--mp4-dir", required=True)
    ap.add_argument("--frames-dir", required=True)
    ap.add_argument("--protect", default="")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    if args.keep < 1:
        raise SystemExit("--keep must be 1 or more")

    def protected(name):
        return bool(args.protect) and f"_{args.protect}" in name

    mp4s = sorted(collect_mp4s(args.mp4_dir), key=lambda x: (x[0], x[2]), reverse=True)
    kept_mp4 = removed_mp4 = 0
    for mtime, path, name in mp4s:
        if kept_mp4 < args.keep or protected(name):
            kept_mp4 += 1
        elif args.dry_run:
            removed_mp4 += 1
        else:
            try:
                os.remove(path)
                removed_mp4 += 1
            except OSError:
                kept_mp4 += 1

    sets = sorted(collect_frame_sets(args.frames_dir), key=lambda x: (x[0], x[1]), reverse=True)
    kept_sets = removed_sets = 0
    for mtime, base, paths in sets:
        if kept_sets < args.keep or protected(base):
            kept_sets += 1
        elif args.dry_run:
            removed_sets += 1
        else:
            ok = True
            for path in paths:
                try:
                    os.remove(path)
                except OSError:
                    ok = False
            if ok:
                removed_sets += 1
            else:
                kept_sets += 1

    verb = "would remove" if args.dry_run else "removed"
    mode = " preview:" if args.dry_run else ":"
    print(f"Cleanup (keep last {args.keep}){mode} {verb} {removed_mp4} old MP4(s) and "
          f"{removed_sets} old frame set(s); kept {kept_mp4} MP4(s) and {kept_sets} frame set(s).")


if __name__ == "__main__":
    main()
