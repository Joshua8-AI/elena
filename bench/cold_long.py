#!/usr/bin/env python3
"""One cold long prompt (unique salt), TTFT, with GPU power/clock sampled during. usage: cold_long.py [k_tokens=990]"""
import os, subprocess, sys, threading, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import prefill  # noqa: E402
k = int(sys.argv[1]) if len(sys.argv) > 1 else 990
samples, done = [], threading.Event()
def poll():
    while not done.is_set():
        o = subprocess.run(["nvidia-smi", "-i", "0", "--query-gpu=power.draw,clocks.sm,temperature.gpu",
                            "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout.strip()
        try: samples.append([float(x) for x in o.split(",")])
        except ValueError: pass
        time.sleep(2)
threading.Thread(target=poll, daemon=True).start()
n, dt = prefill.gen(prefill.text(f"cold-{time.time()}", 0, int(k * 1000 / prefill.TPL)))
done.set()
p = [s[0] for s in samples]; c = [s[1] for s in samples]; t = [s[2] for s in samples]
print(f"cold {n} tok: TTFT {dt:.1f}s = {n / dt:.0f} tok/s | power avg {sum(p)/len(p):.0f} W, SM clock avg {sum(c)/len(c):.0f} MHz (min {min(c):.0f}), temp max {max(t):.0f} C")
