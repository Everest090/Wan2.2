#!/usr/bin/env python3
"""Fix the decord 0.6.0 dist-info metadata so `pip check` exits 0.

The PyPI wheel is named decord-0.6.0-py3-none-manylinux2010_x86_64.whl, but
its WHEEL file says `Tag: cp36-cp36m-manylinux2010_x86_64`. With that tag,
`pip check` prints "decord 0.6.0 is not supported on this platform" and exits 1.
This script sets the tag to py3-none-manylinux2010_x86_64 and fixes the RECORD
hashes and sizes for WHEEL and top_level.txt. It edits only dist-info metadata,
does nothing when decord is absent or already fixed, and can run again safely.
It uses the venv of the Python that runs it (sys.prefix).
"""
import base64
import glob
import hashlib
import os
import sys

BAD_TAG = "Tag: cp36-cp36m-manylinux2010_x86_64"
GOOD_TAG = "Tag: py3-none-manylinux2010_x86_64"


def digest(path):
    data = open(path, "rb").read()
    h = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode()
    return f"sha256={h},{len(data)}"


def main():
    candidates = glob.glob(os.path.join(sys.prefix, "lib", "python*", "site-packages"))
    dist = None
    for sp in candidates:
        path = os.path.join(sp, "decord-0.6.0.dist-info")
        if os.path.isdir(path):
            dist = path
            break
    if dist is None:
        return 0
    wheel = os.path.join(dist, "WHEEL")
    record = os.path.join(dist, "RECORD")
    top_level = os.path.join(dist, "top_level.txt")
    changed = []

    if os.path.isfile(wheel):
        text = open(wheel).read()
        if BAD_TAG in text:
            with open(wheel, "w", newline="\n") as f:
                f.write(text.replace(BAD_TAG, GOOD_TAG))
            changed.append("WHEEL tag")

    if os.path.isfile(record):
        lines = open(record, newline="").read().splitlines(keepends=True)
        out = []
        record_changed = False
        for line in lines:
            name = line.rstrip("\r\n").split(",")[0]
            new = line
            if name == "decord-0.6.0.dist-info/WHEEL" and os.path.isfile(wheel):
                new = f"{name},{digest(wheel)}\r\n"
            elif name == "decord-0.6.0.dist-info/top_level.txt" and os.path.isfile(top_level):
                new = f"{name},{digest(top_level)}\r\n"
            if new != line:
                record_changed = True
                changed.append("RECORD " + os.path.basename(name))
                line = new
            out.append(line)
        if record_changed:
            with open(record, "w", newline="") as f:
                f.write("".join(out))

    if changed:
        print("decord metadata fixed: " + ", ".join(changed))
    return 0


if __name__ == "__main__":
    sys.exit(main())
