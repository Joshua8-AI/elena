#!/usr/bin/env python3
"""Profile single-request decode: start the torch profiler, generate N tokens, stop, then
rank GPU kernels and report time per verify cycle. usage: profile_decode.py [N]"""
import glob, json, os, sys, time, urllib.request
sys.path.insert(0, os.path.dirname(__file__))
from profile_deep_prefill import post, summarize, HOST_DIR

N = int(sys.argv[1]) if len(sys.argv) > 1 else 256
before = set(glob.glob(os.path.join(HOST_DIR, "*")))
body = {"model": "mistral5-nano", "max_tokens": N, "temperature": 1.0, "seed": 7, "reasoning_effort": "low",
        "messages": [{"role": "user", "content": "Write a Python function that merges overlapping intervals, with tests."}]}
post("/start_profile", {"output_dir": "/cache/profile", "activities": ["GPU"]})
t = time.time()
req = urllib.request.Request(os.environ.get("M5_BASE", "http://127.0.0.1:30000") + "/v1/chat/completions", json.dumps(body).encode(),
                             {"Content-Type": "application/json"})
u = json.load(urllib.request.urlopen(req, timeout=600))["usage"]
dt = time.time() - t
post("/stop_profile", {})
print(f"{u['completion_tokens']} tokens in {dt:.2f}s = {u['completion_tokens'] / dt:.1f} tok/s (incl. profiler overhead)")
for _ in range(60):
    new = set(glob.glob(os.path.join(HOST_DIR, "*.trace.json*"))) - before
    if new:
        time.sleep(3); break
    time.sleep(2)
summarize(max(new, key=os.path.getmtime), top=30)
