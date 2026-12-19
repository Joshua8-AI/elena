"""Build an FR-Spec hot-token map (torch int64 tensor of token ids, saved .pt) for Mistral 5
from a frspec_corpus.py jsonl, tokenizing with Tekken (mistral_common). Always keeps the
special/control ids and the first BASE ids (Tekken ranks merges by frequency).
Run inside the sglang image: frspec_build.py corpus.jsonl out.pt SIZE [BASE]"""
import json, sys
from collections import Counter
import torch
from mistral_common.tokens.tokenizers.tekken import Tekkenizer

corpus, out, size = sys.argv[1], sys.argv[2], int(sys.argv[3])
base = int(sys.argv[4]) if len(sys.argv) > 4 else size // 2
tok = Tekkenizer.from_file("/model/tekken.json")
V = tok.n_words
nspecial = tok.num_special_tokens
cnt = Counter(); ntok = 0
for line in open(corpus):
    r = json.loads(line)
    for field in ("reasoning", "content"):
        if r[field]:
            ids = tok.encode(r[field], bos=False, eos=False)
            cnt.update(ids); ntok += len(ids)
chosen = set(range(min(V, max(base, nspecial))))
for t, _ in cnt.most_common():
    if len(chosen) >= size:
        break
    chosen.add(t)
ids = sorted(chosen)[:size]
covered = sum(c for t, c in cnt.items() if t in chosen)
torch.save(torch.tensor(ids, dtype=torch.int64), out)
json.dump({"corpus": corpus, "corpus_tokens": ntok, "distinct": len(cnt), "size": len(ids), "base": base,
           "special": nspecial, "vocab": V, "coverage": covered / max(ntok, 1)},
          open(out.rsplit(".", 1)[0] + ".manifest.json", "w"), indent=1)
print(f"{out}: {len(ids)} ids, corpus {ntok} tokens / {len(cnt)} distinct, coverage {covered / ntok:.4f}")
