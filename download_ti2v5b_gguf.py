#!/usr/bin/env python3
"""Download a disk-friendly Wan2.2-TI2V-5B build (GGUF quant + text encoder + VAE + tokenizer)
and verify each file against the size and SHA-256 listed on Hugging Face."""
import hashlib
import json
import os
import sys
import time
import urllib.request

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "Wan2.2-TI2V-5B-GGUF")

# repo, repo path, local path (relative to ROOT), size (bytes), sha256 ("" = size check only)
FILES = [
    ("QuantStack/Wan2.2-TI2V-5B-GGUF", "Wan2.2-TI2V-5B-Q4_K_M.gguf",
     "diffusion_models/Wan2.2-TI2V-5B-Q4_K_M.gguf", 3433116000,
     "95b19697b7f98e65b0a543640e9ca7b4dfec32e2a6e3731e8e10708be52655e2"),
    ("Comfy-Org/Wan_2.2_ComfyUI_Repackaged",
     "split_files/text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors",
     "text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors", 6735906897,
     "c3355d30191f1f066b26d93fba017ae9809dce6c627dda5f6a66eaa651204f68"),
    ("Comfy-Org/Wan_2.2_ComfyUI_Repackaged", "split_files/vae/wan2.2_vae.safetensors",
     "vae/wan2.2_vae.safetensors", 1409400960,
     "e40321bd36b9709991dae2530eb4ac303dd168276980d3e9bc4b6e2b75fed156"),
    ("google/umt5-xxl", "spiece.model", "tokenizer/spiece.model", 4548313,
     "e3909a67b780650b35cf529ac782ad2b6b26e6d1f849d3fbb6a872905f452458"),
    ("google/umt5-xxl", "tokenizer.json", "tokenizer/tokenizer.json", 16853013,
     "af904105ce1071b1202bba0059a841f4a7b85b48b6ec179c4948e3483476e0dd"),
    ("google/umt5-xxl", "tokenizer_config.json", "tokenizer/tokenizer_config.json", 6841, ""),
    ("google/umt5-xxl", "special_tokens_map.json", "tokenizer/special_tokens_map.json", 6623, ""),
]


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(repo, repo_path, dst, size, sha, check=False):
    url = f"https://huggingface.co/{repo}/resolve/main/{repo_path}"
    if check:
        got = os.path.getsize(dst) if os.path.exists(dst) else 0
        if got != size:
            raise RuntimeError(f"size mismatch for {dst}: got {got}, expected {size} (run without --check to download)")
        if sha:
            log(f"hashing {os.path.basename(dst)} ...")
            got_sha = sha256_file(dst)
            if got_sha != sha:
                raise RuntimeError(f"sha256 mismatch for {dst}: got {got_sha}, expected {sha}")
            log(f"OK sha256 {os.path.basename(dst)}")
        else:
            log(f"OK size {os.path.basename(dst)} ({got} bytes, no sha256 published)")
        return
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    for attempt in range(5):
        have = os.path.getsize(dst) if os.path.exists(dst) else 0
        if have > size:
            os.remove(dst)
            have = 0
        if have == size:
            break
        headers = {"Range": f"bytes={have}-"} if have else {}
        req = urllib.request.Request(url, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                if have and r.status != 206:
                    have = 0  # server ignored Range; restart
                mode = "ab" if have else "wb"
                last = time.time()
                done = have
                with open(dst, mode) as f:
                    while True:
                        b = r.read(4 << 20)
                        if not b:
                            break
                        f.write(b)
                        done += len(b)
                        if time.time() - last > 2:
                            log(f"{os.path.basename(dst)}: {done/1e9:.2f}/{size/1e9:.2f} GB")
                            last = time.time()
        except Exception as e:
            log(f"retry {attempt+1} for {dst}: {e}")
            time.sleep(3)
    got = os.path.getsize(dst) if os.path.exists(dst) else 0
    if got != size:
        raise RuntimeError(f"size mismatch for {dst}: got {got}, expected {size}")
    if sha:
        log(f"hashing {os.path.basename(dst)} ...")
        got_sha = sha256_file(dst)
        if got_sha != sha:
            raise RuntimeError(f"sha256 mismatch for {dst}: got {got_sha}, expected {sha}")
        log(f"OK sha256 {os.path.basename(dst)}")
    else:
        log(f"OK size {os.path.basename(dst)} ({got} bytes, no sha256 published)")


def main():
    args = sys.argv[1:]
    if any(a in ("-h", "--help") for a in args):
        print(__doc__)
        print("Usage: python3 download_ti2v5b_gguf.py [--check]")
        print("  --check  verify the files on disk only: no downloads, no manifest.json write")
        return 0
    unknown = [a for a in args if a != "--check"]
    if unknown:
        log(f"unknown option: {unknown[0]} (try --help)")
        return 2
    check = "--check" in args
    log(f"target: {ROOT}")
    if check:
        log("check mode: verify only, no downloads, manifest.json not written")
    manifest = []
    for repo, repo_path, rel, size, sha in FILES:
        dst = os.path.join(ROOT, rel)
        if not check:
            log(f"downloading {rel} ({size/1e9:.2f} GB) from {repo}")
        else:
            log(f"checking {rel} ({size/1e9:.2f} GB)")
        try:
            download(repo, repo_path, dst, size, sha, check=check)
        except RuntimeError as e:
            log(f"CHECK FAILED: {e}" if check else f"FAILED: {e}")
            return 1
        manifest.append({"repo": repo, "repo_path": repo_path, "local_path": rel,
                         "size_bytes": size, "sha256": sha or None})
    if not check:
        with open(os.path.join(ROOT, "manifest.json"), "w") as f:
            json.dump({"model": "Wan2.2-TI2V-5B", "format": "GGUF-Q4_K_M + FP8 text encoder + FP8 VAE",
                       "files": manifest}, f, indent=2)
    total = sum(os.path.getsize(os.path.join(ROOT, x[2])) for x in FILES)
    log(f"ALL DONE: {len(FILES)} files, {total/1e9:.2f} GB" + (" (check only)" if check else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
