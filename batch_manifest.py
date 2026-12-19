#!/usr/bin/env python3
"""Batch manifest helper for run_gguf_comfyui.sh (Python 3 standard library only).

One JSON file records every job of a batch: prompt, seed, frames, MP4 path, time,
and status. A rerun skips jobs with status "finished" while their MP4 is on disk.

Commands:
  key W H L S C SHIFT NEG IMAGE NP prompt... NS seed...
      Print a short hash of the batch plan (settings, prompts, seeds).
  init MANIFEST W H L S C SHIFT NEG IMAGE NP prompt... NS seed...
      Create or update MANIFEST with a job row for every prompt x seed pair.
      Finished rows that match the same job, prompt, and seed are kept. Rows with
      other states are reset to "pending". If the settings changed, all rows reset.
  status MANIFEST JOB
      Print 7 lines for JOB: status, frames, seconds, mp4, log, prompt, seed.
      Exit 1 when the manifest or the job is missing.
  update MANIFEST JOB STATUS FRAMES MP4 SECONDS LOG
      Set the row for JOB. Empty FRAMES keeps the planned count. Empty SECONDS
      sets seconds to null. Writes the file.
"""
import datetime
import hashlib
import json
import os
import sys

VERSION = 1
STATES = ("pending", "running", "finished", "failed")


def now():
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def parse_plan(argv):
    if len(argv) < 10:
        raise SystemExit("missing plan arguments")
    width, height, length, steps = (int(x) for x in argv[:4])
    cfg, shift = (float(x) for x in argv[4:6])
    negative, image = argv[6], argv[7]
    nprompts = int(argv[8])
    rest = argv[9:]
    if len(rest) < nprompts + 1:
        raise SystemExit(f"expected {nprompts} prompt(s) and a seed count, got {len(rest)} value(s)")
    prompts = rest[:nprompts]
    nseeds = int(rest[nprompts])
    seeds = rest[nprompts + 1:]
    if len(seeds) != nseeds:
        raise SystemExit(f"expected {nseeds} seed(s), got {len(seeds)} value(s)")
    settings = {
        "width": width, "height": height, "length": length, "steps": steps,
        "cfg": cfg, "shift": shift, "negative": negative, "image": image,
    }
    return settings, prompts, seeds


def load(path):
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, dict) and isinstance(data.get("jobs"), list) and isinstance(data.get("settings"), dict):
            return data
    except (OSError, ValueError):
        pass
    return None


def save(path, data):
    parent = os.path.dirname(os.path.abspath(path))
    os.makedirs(parent, exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
        f.write("\n")
    os.replace(tmp, path)


def cmd_key(argv):
    settings, prompts, seeds = parse_plan(argv)
    canon = json.dumps({"settings": settings, "prompts": prompts, "seeds": seeds}, sort_keys=True)
    print(hashlib.sha256(canon.encode("utf-8")).hexdigest()[:16])


def cmd_init(argv):
    if len(argv) < 1:
        raise SystemExit("missing manifest path")
    path, plan = argv[0], argv[1:]
    settings, prompts, seeds = parse_plan(plan)
    old = load(path)
    old_jobs = {}
    same_settings = bool(old) and old.get("settings") == settings
    if same_settings:
        for row in old["jobs"]:
            old_jobs[row.get("job")] = row
    jobs = []
    number = 0
    for pi, prompt in enumerate(prompts):
        for si, seed in enumerate(seeds):
            number += 1
            row = {
                "job": number,
                "prompt_index": pi + 1,
                "seed_index": si + 1,
                "prompt": prompt,
                "seed": seed,
                "frames": settings["length"],
                "status": "pending",
                "mp4": "",
                "log": "",
                "seconds": None,
                "updated": now(),
            }
            prev = old_jobs.get(number)
            if (prev and prev.get("status") == "finished" and prev.get("prompt") == prompt
                    and str(prev.get("seed")) == str(seed)):
                row.update({
                    "frames": prev.get("frames", row["frames"]),
                    "status": "finished",
                    "mp4": prev.get("mp4", ""),
                    "log": prev.get("log", ""),
                    "seconds": prev.get("seconds"),
                    "updated": prev.get("updated", row["updated"]),
                })
            jobs.append(row)
    stamp = now()
    data = {
        "version": VERSION,
        "created": old.get("created", stamp) if (old and same_settings) else stamp,
        "updated": stamp,
        "settings": settings,
        "jobs": jobs,
    }
    save(path, data)
    kept = sum(1 for j in jobs if j["status"] == "finished")
    print(f"manifest ready: {len(jobs)} job(s), {kept} finished")


def find_job(data, number):
    for row in data["jobs"]:
        if str(row.get("job")) == str(number):
            return row
    return None


def cmd_status(argv):
    if len(argv) < 2:
        raise SystemExit("status needs MANIFEST and JOB")
    data = load(argv[0])
    if data is None:
        raise SystemExit(1)
    row = find_job(data, argv[1])
    if row is None:
        raise SystemExit(1)
    seconds = "" if row.get("seconds") is None else str(row.get("seconds"))
    frames = "" if row.get("frames") is None else str(row.get("frames"))
    for value in (row.get("status", "pending"), frames, seconds, row.get("mp4", ""),
                  row.get("log", ""), row.get("prompt", ""), str(row.get("seed", ""))):
        print(value)


def cmd_update(argv):
    if len(argv) < 7:
        raise SystemExit("update needs MANIFEST JOB STATUS FRAMES MP4 SECONDS LOG")
    path, number, status = argv[0], argv[1], argv[2]
    frames, mp4, seconds, log = argv[3], argv[4], argv[5], argv[6]
    if status not in STATES:
        raise SystemExit(f"bad status: {status}")
    data = load(path)
    if data is None:
        raise SystemExit(f"manifest not found or unreadable: {path}")
    row = find_job(data, number)
    if row is None:
        raise SystemExit(f"job {number} not in manifest")
    row["status"] = status
    if frames != "":
        try:
            row["frames"] = int(frames)
        except ValueError:
            pass
    if mp4 != "":
        row["mp4"] = mp4
    if status == "finished":
        row["seconds"] = int(seconds) if seconds.isdigit() else None
    row["log"] = log
    row["updated"] = now()
    data["updated"] = row["updated"]
    save(path, data)


def main():
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    cmd, argv = sys.argv[1], sys.argv[2:]
    if cmd == "key":
        cmd_key(argv)
    elif cmd == "init":
        cmd_init(argv)
    elif cmd == "status":
        cmd_status(argv)
    elif cmd == "update":
        cmd_update(argv)
    else:
        raise SystemExit(f"unknown command: {cmd}")


if __name__ == "__main__":
    main()
