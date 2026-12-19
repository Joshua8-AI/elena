#!/usr/bin/env python3
"""Decode throughput A/B harness. Fixed prompt mix, Mistral's recommended sampling
(temperature 1.0, top_p 1.0; min_p omitted, see SAMPLING), reasoning_effort low, max_tokens 512.

usage: decode.py [concurrency ...]   (default 1 4)
Prints per-concurrency: requests, output tokens, wall time, aggregate tok/s,
mean per-request tok/s (decode only, after first token), MTP accept length delta.
"""
import os
import json, re, statistics, sys, threading, time, urllib.request

URL = os.environ.get("M5_BASE", "http://127.0.0.1:30000")
PROMPTS = [
    "Write a Python function that parses an ISO-8601 duration string like 'P3DT4H5M' into seconds, with tests.",
    "Explain how a hash map handles collisions, comparing chaining and open addressing, in about 300 words.",
    "Write a bash script that finds the 10 largest files under a directory and prints their sizes in human-readable form.",
    "A shop sells pens at 3 for $2 and notebooks at $4 each. Ana buys 12 pens and 5 notebooks and pays with $50. How much change? Show steps.",
    "Summarize the causes and consequences of the 1929 stock market crash for a high-school student.",
    "Write a TypeScript React component for a paginated table with sortable columns.",
    "Translate into French and then German: 'The meeting has been moved to Thursday afternoon because the client is travelling.'",
    "Write a SQL query that returns, per customer, their most recent order and its total, using window functions. Explain it.",
]
# min_p dropped: SGLang 400s "min_p is not supported with EAGLE speculative decoding" (TODO: server fix)
SAMPLING = {"temperature": 1.0, "top_p": 1.0}


def spec_counters():
    """(generated tokens, verify steps) run totals from SGLang /metrics. The
    sglang:spec_accept_length gauge only covers the last ~40-step log window,
    so acceptance is taken from counter deltas instead."""
    try:
        m = urllib.request.urlopen(URL + "/metrics", timeout=10).read().decode()
        gen = sum(float(x) for x in re.findall(r'^sglang:generation_tokens_total\{[^}]*\} ([0-9.e+-]+)', m, re.M))
        v = re.search(r'^sglang:spec_verify_calls_total\{[^}]*\} ([0-9.e+-]+)', m, re.M)
        return (gen, float(v.group(1))) if v else None
    except Exception:
        return None


def accept_delta(a, b, nreq):
    """Tokens per verify step (bonus + accepted drafts); first tokens come from prefill."""
    if not a or not b or b[1] <= a[1]:
        return None
    return round((b[0] - a[0] - nreq) / (b[1] - a[1]), 3)


def one(prompt, out, seed=0):
    body = {"seed": seed, "model": "mistral5-nano", "messages": [{"role": "user", "content": prompt}], "max_tokens": 512,
            "reasoning_effort": "low", "stream": True, "stream_options": {"include_usage": True}, **SAMPLING}
    req = urllib.request.Request(URL + "/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    t0 = time.time(); first = None; usage = None
    with urllib.request.urlopen(req, timeout=900) as r:
        for raw in r:
            line = raw.decode().strip()
            if not line.startswith("data: ") or line.endswith("[DONE]"):
                continue
            ev = json.loads(line[6:])
            if ev.get("usage"):
                usage = ev["usage"]
            if first is None and any((c.get("delta", {}).get("content") or c.get("delta", {}).get("reasoning_content") or c.get("delta", {}).get("reasoning"))
                                     for c in ev.get("choices", [])):
                first = time.time()
    t1 = time.time()
    n = usage["completion_tokens"] if usage else 0
    out.append((n, t1 - t0, (n - 1) / (t1 - first) if first and t1 > first and n > 1 else 0.0, (first or t1) - t0))


def run(conc, rounds=3):
    jobs = [PROMPTS[i % len(PROMPTS)] for i in range(max(len(PROMPTS), conc) * rounds)]
    out = []; lock = threading.Lock(); idx = [0]

    def worker():
        while True:
            with lock:
                if idx[0] >= len(jobs):
                    return
                p = jobs[idx[0]]; seed = idx[0]; idx[0] += 1
            one(p, out, seed)

    a0 = spec_counters(); t = time.time()
    ts = [threading.Thread(target=worker) for _ in range(conc)]
    [x.start() for x in ts]; [x.join() for x in ts]
    wall = time.time() - t
    toks = sum(o[0] for o in out)
    per = statistics.mean(o[2] for o in out)
    ttft = statistics.median(o[3] for o in out)
    print(f"c={conc:2d}: {len(out)} req, {toks} out tok, {wall:6.1f}s, aggregate {toks / wall:7.1f} tok/s, "
          f"per-request decode {per:6.1f} tok/s, median TTFT {ttft * 1000:5.0f} ms, accept_len {accept_delta(a0, spec_counters(), len(out))}", flush=True)


if __name__ == "__main__":
    one(PROMPTS[0], [])  # warm
    for c in [int(x) for x in sys.argv[1:]] or [1, 4]:
        run(c)
