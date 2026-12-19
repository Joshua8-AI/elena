#!/usr/bin/env python3
"""Profile one prefill chunk at depth: warm a long prefix into the radix cache, then
profile a request that extends it by EXTRA new tokens. Prints GPU kernel time by name.

usage: profile_deep_prefill.py [prefix_k=256] [extra_tokens=8192]
Needs the server's profiler dir mounted: SGLANG_TORCH_PROFILER_DIR=/cache/profile (host
./cache/profile).
"""
import glob, gzip, json, os, sys, time, urllib.request
from collections import defaultdict

BASE = os.environ.get("M5_BASE", "http://127.0.0.1:30000")
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
HOST_DIR = os.path.join(ROOT, "cache", "profile")
WORDS = "alpha bravo charlie delta echo foxtrot golf hotel india juliet kilo lima".split()
TPL = 13.51  # tokens/line (bench/niah.py calibration)


def admin_key():
    for line in open(os.path.join(ROOT, ".env")):
        if line.startswith("ADMIN_KEY="):
            return line.split("=", 1)[1].strip()


def post(path, body, timeout=3600):
    hdr = {"Content-Type": "application/json", "Authorization": f"Bearer {admin_key()}"}
    req = urllib.request.Request(BASE + path, json.dumps(body).encode(), hdr)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def lines(a, b):
    return "\n".join(f"Line {i}: " + " ".join(WORDS[(i * 7 + j) % len(WORDS)] for j in range(6)) + "."
                     for i in range(a, b))


def gen(text):
    return post("/v1/completions", {"model": "mistral5-nano", "prompt": text, "max_tokens": 1, "temperature": 0})


def summarize(f, top=25):
    op = gzip.open if f.endswith(".gz") else open
    with op(f, "rt") as fh:
        ev = json.load(fh)["traceEvents"]
    tot = defaultdict(float); cnt = defaultdict(int)
    for e in ev:
        if e.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset") and "dur" in e:
            n = e["name"][:100]
            tot[n] += e["dur"]; cnt[n] += 1
    all_us = sum(tot.values())
    print(f"trace {os.path.basename(f)}: GPU busy {all_us / 1e3:.1f} ms")
    for n, us in sorted(tot.items(), key=lambda x: -x[1])[:top]:
        print(f"{us / 1e3:9.1f} ms {100 * us / all_us:5.1f}% x{cnt[n]:<5d} {n}")


def main():
    if len(sys.argv) > 1 and sys.argv[1].endswith(".gz"):
        return summarize(sys.argv[1])
    prefix_k = int(sys.argv[1]) if len(sys.argv) > 1 else 256
    extra = int(sys.argv[2]) if len(sys.argv) > 2 else 8192
    n_prefix = int(prefix_k * 1000 / TPL)
    n_extra = int(extra / TPL)
    prefix = lines(0, n_prefix)
    t = time.time(); gen(prefix); print(f"warm prefix {prefix_k}K: {time.time() - t:.1f}s")
    before = set(glob.glob(f"{HOST_DIR}/**/*.json*", recursive=True))
    post("/start_profile", {"output_dir": "/cache/profile", "activities": ["GPU"]})
    t = time.time(); gen(prefix + "\n" + lines(n_prefix, n_prefix + n_extra)); dt = time.time() - t
    post("/stop_profile", {})
    print(f"extend by ~{extra} tokens at depth {prefix_k}K: {dt:.2f}s  (~{extra / dt:.0f} tok/s)")
    for _ in range(60):
        new = set(glob.glob(f"{HOST_DIR}/**/*.json*", recursive=True)) - before
        if new:
            break
        time.sleep(2)
    time.sleep(5)
    if not new:
        print("no trace written"); return
    summarize(max(new, key=os.path.getmtime))

if __name__ == "__main__":
    main()
