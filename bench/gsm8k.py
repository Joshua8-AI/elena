#!/usr/bin/env python3
"""GSM8K accuracy (first N test questions, greedy, reasoning_effort low, 8 concurrent).
usage: gsm8k.py [N] [effort]
Needs the GSM8K test split as JSONL (fields question/answer), e.g. from
https://huggingface.co/datasets/openai/gsm8k, at $GSM8K_JSONL (default bench/data/gsm8k_test.jsonl)."""
import os
import json, re, sys, threading, time, urllib.request

N = int(sys.argv[1]) if len(sys.argv) > 1 else 400
EFFORT = sys.argv[2] if len(sys.argv) > 2 else "low"
rows = [json.loads(l) for l in open(os.environ.get("GSM8K_JSONL", os.path.join(os.path.dirname(__file__), "data", "gsm8k_test.jsonl")))][:N]


def gold(a):
    return a.split("####")[-1].strip().replace(",", "")


def pred(text):
    m = re.findall(r"\\boxed\{([^}]*)\}", text) or re.findall(r"-?\d[\d,]*\.?\d*", text)
    if not m:
        return None
    v = m[-1].replace(",", "").replace("$", "").strip().rstrip(".")
    try:
        f = float(v); return str(int(f)) if f == int(f) else str(f)
    except ValueError:
        return v


res = [None] * len(rows); idx = [0]; lock = threading.Lock(); toks = [0]


def worker():
    while True:
        with lock:
            if idx[0] >= len(rows):
                return
            i = idx[0]; idx[0] += 1
        body = {"model": "mistral5-nano", "temperature": 0, "max_tokens": 4096, "reasoning_effort": EFFORT,
                "messages": [{"role": "user", "content": rows[i]["question"] +
                              "\nPut the final numeric answer in \\boxed{}."}]}
        req = urllib.request.Request(os.environ.get("M5_BASE", "http://127.0.0.1:30000") + "/v1/chat/completions", json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
        d = json.load(urllib.request.urlopen(req, timeout=900))
        p = pred(d["choices"][0]["message"]["content"] or "")
        with lock:
            toks[0] += d["usage"]["completion_tokens"]
        res[i] = p == gold(rows[i]["answer"])


t = time.time()
ts = [threading.Thread(target=worker) for _ in range(8)]
[x.start() for x in ts]; [x.join() for x in ts]
acc = sum(res) / len(res)
print(f"gsm8k n={len(res)} effort={EFFORT}: accuracy {acc:.4f} ({sum(res)}/{len(res)}), "
      f"{toks[0]} tokens, {time.time() - t:.0f}s", flush=True)
