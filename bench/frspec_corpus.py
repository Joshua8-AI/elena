#!/usr/bin/env python3
"""Generate a self-distilled corpus for an FR-Spec draft vocabulary: the model's own
answers (reasoning + content) to templated prompts. No eval data is used.
usage: frspec_corpus.py OUT.jsonl [n_prompts] [concurrency]"""
import itertools, json, os, random, sys, threading, urllib.request

URL = os.environ.get("M5_BASE", "http://127.0.0.1:30000") + "/v1/chat/completions"
TOPICS = ["binary search trees", "the French Revolution", "photosynthesis", "TCP congestion control",
          "compound interest", "the immune system", "Kubernetes deployments", "climate feedback loops",
          "Roman architecture", "quantum entanglement", "supply and demand", "sourdough baking",
          "the Rust borrow checker", "SQL indexes", "plate tectonics", "jazz harmony", "vaccines",
          "neural network backpropagation", "the stock market", "medieval trade routes", "black holes",
          "React hooks", "Linux file permissions", "probability of dice games", "marathon training",
          "contract law basics", "CRISPR", "the water cycle", "Git rebasing", "electric car batteries",
          "Shakespeare's tragedies", "regular expressions", "inflation", "volcanoes", "Docker networking",
          "graph algorithms", "the Renaissance", "home networking", "public speaking", "chess openings"]
TASKS = ["Explain {t} to a curious teenager.", "Write a detailed technical overview of {t}.",
         "Give me five common misconceptions about {t} and correct them.",
         "Write a short story that involves {t}.", "Summarize the history of {t} in bullet points.",
         "Create a quiz with answers about {t}.", "Compare two different approaches to {t}.",
         "Write a Python program related to {t}, with comments and tests.",
         "Explain {t} in French.", "Explain {t} in German.", "Explain {t} in Spanish.",
         "What are the open problems or debates around {t}?",
         "Write a step-by-step tutorial on {t}.", "Draft an email to a colleague about {t}."]
MATH = ["A train leaves at {a}:00 going {b} km/h; another leaves at {c}:00 going {d} km/h on the same track. When does the second catch up?",
        "Solve for x: {a}x + {b} = {c}x - {d}. Show your work.",
        "What is the sum of all integers from {a} to {b}{c}? Explain.",
        "A rectangle has perimeter {b}{a} and its length is {c} more than its width. Find its area."]


def prompts(n):
    rnd = random.Random(1234)
    ps = [t.format(t=x) for x, t in itertools.product(TOPICS, TASKS)]
    ps += [m.format(a=rnd.randint(2, 9), b=rnd.randint(10, 99), c=rnd.randint(2, 9), d=rnd.randint(10, 99))
           for m in MATH for _ in range(15)]
    rnd.shuffle(ps)
    return ps[:n]


def main():
    out_path = sys.argv[1]
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 400
    conc = int(sys.argv[3]) if len(sys.argv) > 3 else 8
    jobs = list(enumerate(prompts(n)))
    lock = threading.Lock(); f = open(out_path, "w"); done = [0, 0]

    def worker():
        while True:
            with lock:
                if not jobs:
                    return
                i, p = jobs.pop()
            body = {"model": "mistral5-nano", "messages": [{"role": "user", "content": p}], "max_tokens": 1536,
                    "temperature": 1.0, "top_p": 1.0, "reasoning_effort": "high" if i % 3 == 0 else "low",
                    "seed": i}
            try:
                req = urllib.request.Request(URL, json.dumps(body).encode(), {"Content-Type": "application/json"})
                with urllib.request.urlopen(req, timeout=900) as r:
                    d = json.load(r)
                m = d["choices"][0]["message"]
                with lock:
                    f.write(json.dumps({"prompt": p, "reasoning": m.get("reasoning_content") or "",
                                        "content": m.get("content") or ""}) + "\n")
                    done[0] += 1; done[1] += d["usage"]["completion_tokens"]
                    if done[0] % 50 == 0:
                        print(f"{done[0]} done, {done[1]} tokens", flush=True)
            except Exception as e:
                print("err", i, e, flush=True)

    ts = [threading.Thread(target=worker) for _ in range(conc)]
    [t.start() for t in ts]; [t.join() for t in ts]
    print(f"total {done[0]} responses, {done[1]} completion tokens")


if __name__ == "__main__":
    main()
