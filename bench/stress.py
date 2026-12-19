#!/usr/bin/env python3
"""Memory/robustness stress: N concurrent long prompts (distinct, uncached) while M
clients decode chat requests. Reports failures; the server must stay up.
usage: stress.py [n_long=4] [long_k=256] [n_chat=16]"""
import os
import json, random, sys, threading, time, urllib.request
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from prefill import text
from decode import PROMPTS

n_long = int(sys.argv[1]) if len(sys.argv) > 1 else 4
long_k = int(sys.argv[2]) if len(sys.argv) > 2 else 256
n_chat = int(sys.argv[3]) if len(sys.argv) > 3 else 16
errs = []; stats = []


def post(path, body, tag):
    try:
        t = time.time()
        req = urllib.request.Request(os.environ.get("M5_BASE", "http://127.0.0.1:30000") + path, json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
        d = json.load(urllib.request.urlopen(req, timeout=3600))
        stats.append((tag, d["usage"]["prompt_tokens"], d["usage"]["completion_tokens"], time.time() - t))
    except Exception as e:
        errs.append((tag, repr(e)[:200]))


salt = random.randrange(1 << 30)
ts = [threading.Thread(target=post, args=("/v1/completions", {"model": "mistral5-nano", "max_tokens": 32,
      "prompt": text(f"{salt}-{i}", 0, int(long_k * 1000 / 13.51)) + "\nSummarize the above in one line:"},
      f"long{i}")) for i in range(n_long)]
ts += [threading.Thread(target=post, args=("/v1/chat/completions", {"model": "mistral5-nano", "max_tokens": 768,
       "messages": [{"role": "user", "content": PROMPTS[i % len(PROMPTS)]}], "reasoning_effort": "low",
       "temperature": 1.0, "min_p": 0.005}, f"chat{i}")) for i in range(n_chat)]
t = time.time()
[x.start() for x in ts]; [x.join() for x in ts]
print(f"stress {n_long}x{long_k}K + {n_chat} chat: {len(stats)} ok, {len(errs)} failed, {time.time() - t:.0f}s")
for tag, p, c, dt in sorted(stats):
    if tag.startswith("long"):
        print(f"  {tag}: {p} prompt tok, {dt:.0f}s")
for e in errs[:5]:
    print("  ERR", e)
