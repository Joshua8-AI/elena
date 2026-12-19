"""Smoke test: correctness of reasoning, tool calls, and a rough decode speed."""
import json, sys, time, urllib.request

URL = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:30000/v1/chat/completions"


def chat(body):
    body = {"model": "mistral5-nano", "temperature": 0, **body}
    req = urllib.request.Request(URL, json.dumps(body).encode(), {"Content-Type": "application/json"})
    t = time.time()
    with urllib.request.urlopen(req, timeout=600) as r:
        out = json.load(r)
    return out, time.time() - t


out, dt = chat({"messages": [{"role": "user", "content": "A train travels 120 km in 1.5 hours. What is its average speed in km/h? Answer briefly."}],
                "reasoning_effort": "low", "max_tokens": 512})
m = out["choices"][0]["message"]
print("Q1 reasoning:", (m.get("reasoning_content") or "")[:200].replace("\n", " "))
print("Q1 answer   :", m["content"][:200], f"({dt:.1f}s)")

tools = [{"type": "function", "function": {"name": "get_weather", "description": "Get the current weather for a city.",
          "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]
out, dt = chat({"messages": [{"role": "user", "content": "What is the weather in Paris?"}], "tools": tools,
                "reasoning_effort": "low", "max_tokens": 512})
c = out["choices"][0]
print("Q2 finish   :", c["finish_reason"], [(t["function"]["name"], t["function"]["arguments"]) for t in c["message"].get("tool_calls") or []])

out, dt = chat({"messages": [{"role": "user", "content": "Write a Python function that returns the n-th Fibonacci number iteratively, with a docstring. Code only."}],
                "reasoning_effort": "low", "max_tokens": 1024})
u = out["usage"]
print("Q3 code     :", out["choices"][0]["message"]["content"][:400])
print(f"Q3 speed    : {u['completion_tokens']} tokens in {dt:.2f}s = {u['completion_tokens']/dt:.1f} tok/s (incl. prefill)")
