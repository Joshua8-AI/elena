"""Draft acceptance on a verbatim copy task (greedy): a drafter that reads its
context correctly should accept nearly every draft. Prints the engine's
acceptance via the caller (logs/metrics); this script only drives load."""
import json, os, sys, time, urllib.request
BASE = os.environ.get("M5_BASE", "http://127.0.0.1:30000")
TEXT = ("The lighthouse keeper climbed the spiral stairs each evening at dusk, "
        "carrying a brass lantern, a notebook bound in green leather, and a thermos "
        "of black tea. On the landing he paused to count the gulls on the rocks below, "
        "wrote the number beside the date, and then lit the great lamp whose beam swept "
        "across the harbor, the fishing boats, the old customs house, and the narrow "
        "road that wound up the hill toward the village church. ") * 6
def ask(n):
    body = {"model": "mistral5-nano", "temperature": 0, "max_tokens": 900,
            "messages": [{"role": "user", "content":
              "Copy the following text exactly, with no commentary:\n\n" + TEXT}]}
    if len(sys.argv) > 1 and sys.argv[1] == "noreason":
        body["reasoning_effort"] = "none"
    req = urllib.request.Request(BASE + "/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    t = time.time(); r = json.load(urllib.request.urlopen(req, timeout=600)); dt = time.time() - t
    m = r["choices"][0]["message"]; out = (m.get("content") or "")
    u = r.get("usage", {})
    print(f"req {n}: {u.get('completion_tokens')} tok in {dt:.1f}s = {u.get('completion_tokens',0)/dt:.0f} tok/s; copied-prefix match {sum(1 for a,b in zip(out,TEXT) if a==b)/max(1,len(out)):.2f}")
for i in range(3): ask(i)
