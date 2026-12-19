#!/usr/bin/env python3
"""Prefill A/B: cold 32K and 128K prompts (unique salt, so no radix hits) and an 8K
extension at 256K depth (warm the 256K prefix first, time only the extension).
Each figure is prompt tokens / time-to-first-token with max_tokens=1."""
import os
import json, random, sys, time, urllib.request

URL = os.environ.get("M5_BASE", "http://127.0.0.1:30000") + "/v1/completions"
WORDS = "alpha bravo charlie delta echo foxtrot golf hotel india juliet kilo lima".split()
TPL = 13.51


def text(salt, a, b):
    return f"[{salt}]\n" + "\n".join(f"Line {i}: " + " ".join(WORDS[(i * 7 + j) % len(WORDS)] for j in range(6)) + "."
                                     for i in range(a, b))


def gen(prompt):
    body = {"model": "mistral5-nano", "prompt": prompt, "max_tokens": 1, "temperature": 0}
    req = urllib.request.Request(URL, json.dumps(body).encode(), {"Content-Type": "application/json"})
    t = time.time()
    with urllib.request.urlopen(req, timeout=3600) as r:
        u = json.load(r)["usage"]
    return u["prompt_tokens"], time.time() - t


def main():
    salt = random.randrange(1 << 30)
    res = []
    for k in (32, 128):
        n, dt = gen(text(f"{salt}-{k}", 0, int(k * 1000 / TPL)))
        res.append(f"cold {k}K: {n / dt:7.0f} tok/s ({dt:.1f}s)")
    pre = text(f"{salt}-deep", 0, int(256000 / TPL))
    gen(pre)
    extra = "\n" + "\n".join(f"Line x{i}: " + " ".join(WORDS[(i * 5 + j) % len(WORDS)] for j in range(6)) + "."
                             for i in range(int(8192 / TPL)))
    n0, _ = gen(pre)  # fully cached now: measures the cached-path overhead
    n, dt = gen(pre + extra)
    res.append(f"extend 8K@256K: {(n - n0) / dt:7.0f} tok/s ({dt:.2f}s)")
    print("prefill: " + " | ".join(res), flush=True)


if __name__ == "__main__":
    main()
