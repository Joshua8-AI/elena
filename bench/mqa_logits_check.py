"""Check + time the unpadded SM120 DSA indexer logits kernel against the torch reference
and DeepGEMM's padded path. usage: mqa_logits_check.py [T] [S]"""
import sys, time
import torch
sys.path.insert(0, "/patches")
from dsa_mqa_logits_sm120 import fp8_mqa_logits_sm120
from sglang.srt.layers.attention.dsa.utils import _fp8_mqa_logits_torch
import deep_gemm

T = int(sys.argv[1]) if len(sys.argv) > 1 else 2048
S = int(sys.argv[2]) if len(sys.argv) > 2 else 65536
H, D = 4, 128
torch.manual_seed(0)
dev = "cuda"
q = (torch.randn(T, H, D, device=dev) * 0.5).to(torch.float8_e4m3fn)
k = (torch.randn(S, D, device=dev) * 0.5).to(torch.float8_e4m3fn)
ksc = torch.rand(S, device=dev) + 0.5
w = torch.randn(T, H, device=dev)
# causal-ish windows: token t sees [0, S - T + t + 1)
ks = torch.zeros(T, dtype=torch.int32, device=dev)
ke = (S - T + 1 + torch.arange(T, device=dev)).to(torch.int32)
ks[: T // 4] = 1000  # some rows with a nonzero start


def ref():
    return _fp8_mqa_logits_torch(q, (k, ksc), w, ks, ke)


def ours():
    return fp8_mqa_logits_sm120(q, (k, ksc), w, ks, ke)


def dg():
    qp = torch.nn.functional.pad(q, (0, 0, 0, 28))
    wp = torch.nn.functional.pad(w, (0, 28))
    return deep_gemm.fp8_mqa_logits(qp, (k, ksc), wp, ks, ke, clean_logits=False)


pos = torch.arange(S, device=dev)[None, :]
valid = (pos >= ks[:, None]) & (pos < ke[:, None])
r = ref()
for name, fn in (("triton-sm120", ours), ("deepgemm-pad32", dg)):
    o = fn()
    err = ((o - r).abs() * valid).max().item() / r.abs().max().item()
    torch.cuda.synchronize()
    for _ in range(3):
        fn()
    torch.cuda.synchronize(); t = time.time(); n = 10
    for _ in range(n):
        fn()
    torch.cuda.synchronize(); ms = (time.time() - t) / n * 1000
    print(f"{name:15s} T={T} S={S}: rel max err {err:.2e}  {ms:7.2f} ms  "
          f"({T * S * 4 / ms / 1e6:6.0f} GB/s logits)")
