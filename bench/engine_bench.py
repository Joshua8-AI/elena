#!/usr/bin/env python3
"""Engine-neutral load test (same harness for SGLang and vLLM), stdlib only.

Each request: ~IN tokens of real text (largest stdlib .py files on THIS host, so both engines
get identical prompts) preceded by a unique line (defeats prefix caches), then an ask; exactly
OUT output tokens (ignore_eos), sampling temperature 1.0 / top_p 1.0 / min_p 0.005, fixed seeds.
Per concurrency level: median TTFT, median per-stream decode tok/s (first->last token),
total tok/s (all output tokens / level wall time). One uncounted warm-up per level.

usage: engine_bench.py URL [--kind code|prose] [--in-tokens 8000] [--out-tokens 1024] [--conc 1,8,32]
"""
import argparse, glob, json, random, statistics, threading, time, urllib.request

ASK = {
    "code": "Above is source code. Write a complete, new Python module (with classes, functions and "
            "docstrings) that reimplements its main ideas from scratch. Write code only.",
    "prose": "Above is source code. Write a long, detailed essay in plain English prose explaining what it "
             "does, how it is organised and what could be improved. No code blocks, no lists.",
}


def corpus(chars):
    files = sorted(glob.glob("/usr/lib/python3.12/*.py"), key=lambda p: (-len(open(p, "rb").read()), p))
    out, n = [], 0
    for p in files:
        t = open(p, encoding="utf-8", errors="replace").read()
        out.append(t); n += len(t)
        if n >= chars:
            break
    return "".join(out)[:chars]


def one(url, model, prompt, out_tokens, seed, effort):
    body = {"model": model, "messages": [{"role": "user", "content": prompt}], "max_tokens": out_tokens,
            "ignore_eos": True, "seed": seed, "temperature": 1.0, "top_p": 1.0, "min_p": 0.005,
            "stream": True, "stream_options": {"include_usage": True}}
    if effort:
        body["reasoning_effort"] = effort
    req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    t0 = time.time(); first = last = None; usage = None
    with urllib.request.urlopen(req, timeout=3600) as r:
        for raw in r:
            line = raw.decode().strip()
            if not line.startswith("data: ") or line.endswith("[DONE]"):
                continue
            ev = json.loads(line[6:])
            if ev.get("usage"):
                usage = ev["usage"]
            for c in ev.get("choices", []):
                d = c.get("delta", {})
                if d.get("content") or d.get("reasoning_content") or d.get("reasoning"):
                    now = time.time(); first = first or now; last = now
    out = usage["completion_tokens"]
    return {"ttft": first - t0, "out": out, "prompt": usage["prompt_tokens"],
            "decode": (out - 1) / (last - first) if last > first else 0.0}


def level(a, text, conc, rng):
    def prompt():
        return f"[{rng.randrange(1 << 40)}]\n" + text + "\n\n" + ASK[a.kind]
    one(a.url, a.model, prompt(), 64, 1, a.effort)  # warm-up
    n = conc * (a.rounds if conc == 1 else 1)
    res = []; lock = threading.Lock(); prompts = [prompt() for _ in range(n)]
    t = time.time()

    def run(i):
        r = one(a.url, a.model, prompts[i], a.out_tokens, 1000 + i, a.effort)
        with lock:
            res.append(r)
    if conc == 1:
        for i in range(n):
            run(i)
    else:
        ts = [threading.Thread(target=run, args=(i,)) for i in range(n)]
        [x.start() for x in ts]; [x.join() for x in ts]
    wall = time.time() - t
    med = lambda k: statistics.median(r[k] for r in res)
    print(f"{a.kind} conc={conc:2d}: {len(res)} req, prompt {int(med('prompt'))} tok, ttft {med('ttft'):.2f}s, "
          f"decode/stream {med('decode'):.1f} tok/s, total {sum(r['out'] for r in res) / wall:.1f} tok/s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("url"); ap.add_argument("--model", default="mistral5-nano")
    ap.add_argument("--kind", choices=sorted(ASK), default="code")
    ap.add_argument("--in-tokens", type=int, default=8000); ap.add_argument("--chars-per-token", type=float, default=3.6)
    ap.add_argument("--out-tokens", type=int, default=1024); ap.add_argument("--conc", default="1,8,32")
    ap.add_argument("--rounds", type=int, default=3); ap.add_argument("--effort", default="")
    ap.add_argument("--seed", type=int, default=20261218)
    a = ap.parse_args()
    text = corpus(int(a.in_tokens * a.chars_per_token)); rng = random.Random(a.seed)
    for c in [int(x) for x in a.conc.split(",")]:
        level(a, text, c, rng)


if __name__ == "__main__":
    main()
