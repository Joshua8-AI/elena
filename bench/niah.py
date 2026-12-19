#!/usr/bin/env python3
"""Needle-in-a-haystack recall + prefill speed for Mistral 5 Nano (adapted from the
Penny Royal benchmark). Sequential, one request at a time.

usage: niah.py [sizes_k ...]     e.g.  niah.py 64 128 256 512 1000
Each size: needles at depths 0.1 / 0.5 / 0.9; prints TTFT (~ prefill), prefill tok/s, hit/miss.
"""
import os
import json, random, sys, time, urllib.request

URL = os.environ.get("M5_BASE", "http://127.0.0.1:30000") + "/v1/chat/completions"
MODEL = "mistral5-nano"
WORDS = "alpha bravo charlie delta echo foxtrot golf hotel india juliet kilo lima".split()
DEPTHS = [0.1, 0.5, 0.9]


def doc(nlines, needle_line, secret):
    out = []
    for i in range(nlines):
        if i == needle_line:
            out.append(f"Line {i}: the secret code is {secret} -- remember this exactly.")
        else:
            out.append(f"Line {i}: " + " ".join(WORDS[(i * 7 + j) % len(WORDS)] for j in range(6)) + ".")
    return "\n".join(out)


def ask(content, max_tokens=400):
    body = {"model": MODEL, "messages": [{"role": "user", "content": content}], "max_tokens": max_tokens,
            "temperature": 0, "reasoning_effort": "low", "stream": True,
            "stream_options": {"include_usage": True}}
    req = urllib.request.Request(URL, json.dumps(body).encode(), {"Content-Type": "application/json"})
    t0 = time.time(); ttft = None; text = ""; usage = None
    with urllib.request.urlopen(req, timeout=3600) as r:
        for raw in r:
            line = raw.decode().strip()
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            ev = json.loads(line[6:])
            if ev.get("usage"):
                usage = ev["usage"]
            for ch in ev.get("choices", []):
                d = ch.get("delta", {})
                piece = (d.get("content") or "") + (d.get("reasoning_content") or d.get("reasoning") or "")
                if piece and ttft is None:
                    ttft = time.time() - t0
                text += d.get("content") or ""
    return ttft, time.time() - t0, text, usage


def main():
    sizes = [int(x) for x in sys.argv[1:]] or [64, 128, 256]
    # tokens per line, calibrated once
    _, _, _, u = ask("Reply with OK.\n\n" + doc(2000, -1, "X"), max_tokens=1)
    tpl = u["prompt_tokens"] / 2000
    print(f"calibration: {tpl:.2f} tokens/line")
    random.seed(7)
    for k in sizes:
        nlines = int(k * 1000 / tpl) - 50
        for d in DEPTHS:
            secret = f"{random.randint(1000, 9999)}-{random.choice(['ZEBRA', 'OTTER', 'MAPLE', 'COBALT'])}"
            q = ("Below is a long document. One line states a secret code.\n\n" + doc(nlines, int(nlines * d), secret)
                 + "\n\nWhat is the secret code? Reply with the code only.")
            ttft, total, text, u = ask(q)
            hit = secret in text
            pt = u["prompt_tokens"] if u else 0
            print(f"{k:5d}K depth {d:.1f}: prompt {pt:8d} tok  TTFT {ttft:7.1f}s  prefill {pt / ttft:8.0f} tok/s  "
                  f"total {total:6.1f}s  {'HIT ' if hit else 'MISS'} {text.strip()[:40]!r}", flush=True)


if __name__ == "__main__":
    main()
