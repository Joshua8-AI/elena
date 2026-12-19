#!/usr/bin/env python3
"""HiCache host-tier correctness: a needle prompt A is answered (greedy), evicted from the GPU
pool by N other long prompts, then asked again; the second answer must equal the first and
should be served from host RAM (TTFT far below cold). Repeats for several needles.
usage: hicache_check.py [size_k=200] [n_evict=3] [rounds=3]"""
import json, os, random, sys, time, urllib.request
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from prefill import text

K = int(sys.argv[1]) if len(sys.argv) > 1 else 200
N = int(sys.argv[2]) if len(sys.argv) > 2 else 3
R = int(sys.argv[3]) if len(sys.argv) > 3 else 3


def ask(prompt, max_tokens=24):
    body = {"model": "mistral5-nano", "prompt": prompt, "max_tokens": max_tokens, "temperature": 0}
    req = urllib.request.Request(os.environ.get("M5_BASE", "http://127.0.0.1:30000") + "/v1/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    t = time.time()
    d = json.load(urllib.request.urlopen(req, timeout=3600))
    return d["choices"][0]["text"], time.time() - t, (d["usage"].get("prompt_tokens_details") or {}).get("cached_tokens")


salt = random.randrange(1 << 30); lines = int(K * 1000 / 13.51); ok = 0
for r in range(R):
    code = f"{random.randrange(1000, 9999)}-{random.choice(['OTTER', 'ZEBRA', 'COBALT', 'MAPLE'])}"
    body = text(f"{salt}-A{r}", 0, lines).split("\n")
    body.insert(len(body) // 3, f"IMPORTANT: the secret code is {code}.")
    a = "\n".join(body) + "\n\nQuestion: what is the secret code? Answer: the secret code is"
    first, t1, _ = ask(a)
    for i in range(N):
        ask(text(f"{salt}-E{r}-{i}", 0, lines) + "\nSummarize:", 1)
    second, t2, cached = ask(a)
    same = first == second; hit = code in first
    ok += same and hit
    print(f"round {r}: needle {code} first {t1:5.1f}s hit={hit} | after {N} evictions {t2:5.1f}s "
          f"cached_tokens={cached} identical={same}  {first.strip()[:40]!r} / {second.strip()[:40]!r}", flush=True)
print(f"hicache_check {K}K x{R}: {ok}/{R} identical+hit")
