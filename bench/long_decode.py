#!/usr/bin/env python3
"""Decode speed with a long context: cold prompt of K thousand tokens, then 512 forced tokens.
usage: long_decode.py [k ...]   (server from M5_BASE, default :30000)"""
import json, os, sys, time, urllib.request
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import prefill  # noqa: E402
BASE = os.environ.get("M5_BASE", "http://127.0.0.1:30000")
for k in [int(x) for x in sys.argv[1:]] or [32, 256]:
    prompt = prefill.text(f"ld-{time.time()}", 0, int(k * 1000 / prefill.TPL)) + "\n\nNow write a long story about a lighthouse keeper."
    body = {"model": "mistral5-nano", "prompt": prompt, "max_tokens": 512, "ignore_eos": True, "temperature": 1.0,
            "top_p": 1.0, "seed": 1, "stream": True, "stream_options": {"include_usage": True}}
    req = urllib.request.Request(BASE + "/v1/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    t0 = time.time(); first = None; n = 0
    with urllib.request.urlopen(req, timeout=3600) as r:
        for raw in r:
            line = raw.decode().strip()
            if not line.startswith("data: ") or line.endswith("[DONE]"):
                continue
            ev = json.loads(line[6:])
            if ev.get("usage"):
                n = ev["usage"]["completion_tokens"]; p = ev["usage"]["prompt_tokens"]
            if first is None and any(c.get("text") for c in ev.get("choices", [])):
                first = time.time()
    t1 = time.time()
    print(f"context {p} tok: TTFT {first - t0:.1f}s, decode {(n - 1) / (t1 - first):.1f} tok/s ({n} tok)", flush=True)
