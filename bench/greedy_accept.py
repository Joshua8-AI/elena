#!/usr/bin/env python3
"""Greedy (temp 0) single-stream decode over the decode.py prompts; prints tok/s. Read acceptance from the
server (vLLM log / SGLang metrics) around it. usage: greedy_accept.py [temp]"""
import json, os, sys, time, urllib.request
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import decode  # noqa: E402
temp = float(sys.argv[1]) if len(sys.argv) > 1 else 0.0
decode.SAMPLING = {"temperature": temp, "top_p": 1.0}
out = []
for i, p in enumerate(decode.PROMPTS):
    decode.one(p, out, seed=i)
n = sum(o[0] for o in out); dt = sum(o[1] for o in out)
print(f"temp {temp}: {len(out)} req, {n} tok, per-request decode {sum(o[2] for o in out) / len(out):.1f} tok/s", flush=True)
