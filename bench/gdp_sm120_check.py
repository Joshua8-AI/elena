"""Does FlashInfer's GDP (gated delta product) prefill run correctly on SM120?

Mistral 5 Nano GDP shape: H=24 heads, K=128, V=64, n=3 Householder steps.
SGLang's gdp_backend only allows cuDNN (SM100) or Cake (SM90) and refuses SM12x.
Each backend that runs here is checked against a naive FP32 PyTorch recurrence:

    per token t:  S <- alpha_t * S
                  for j in 1..n:  S <- S - beta_tj * (S k_tj) k_tj^T + beta_tj * v_tj k_tj^T
                  o_t = S q_t * K^-1/2          (q, k L2-normalised; S is [V, K])

Run on the GPU inside the image:  python3 /bench/gdp_sm120_check.py
"""

import sys

import torch
import torch.nn.functional as F

torch.manual_seed(0)
dev = "cuda"
H, K, V, N = 24, 128, 64, 3
SEQS = [1, 7, 64, 65, 300, 1031]  # odd lengths cross chunk boundaries
SLOTS = len(SEQS) + 2


def make_inputs():
    T = sum(SEQS)
    q = torch.randn(T, H, K, device=dev, dtype=torch.bfloat16)
    k = torch.randn(T, N, H, K, device=dev, dtype=torch.bfloat16)
    v = torch.randn(T, N, H, V, device=dev, dtype=torch.bfloat16) * 0.5
    alpha = torch.rand(T, H, device=dev).mul(0.15).add(0.85)  # decay in (0.85, 1)
    beta = torch.rand(T * N, H, device=dev)  # post-sigmoid
    state0 = torch.randn(SLOTS, H, V, K, device=dev) * 0.05
    slots = torch.randperm(SLOTS, device=dev)[: len(SEQS)].to(torch.int32)
    cu = torch.tensor([0] + SEQS, device=dev).cumsum(0).to(torch.int32)
    return q, k, v, alpha, beta, state0, slots, cu


def reference(q, k, v, alpha, beta, state0, slots, cu):
    qf = F.normalize(q.float(), dim=-1)
    kf = F.normalize(k.float(), dim=-1)
    vf = v.float()
    b = beta.view(-1, N, H)
    out = torch.empty(q.shape[0], H, V, device=dev)
    state = state0.clone()
    for i, s in enumerate(slots.tolist()):
        S = state[s].clone()  # [H, V, K]
        for t in range(cu[i].item(), cu[i + 1].item()):
            S = S * alpha[t][:, None, None]
            for j in range(N):
                kk = kf[t, j]  # [H, K]
                Sk = torch.einsum("hvk,hk->hv", S, kk)
                S = S + b[t, j][:, None, None] * torch.einsum(
                    "hv,hk->hvk", vf[t, j] - Sk, kk
                )
            out[t] = torch.einsum("hvk,hk->hv", S, qf[t]) * K**-0.5
        state[s] = S
    return out, state


def run_flashinfer(backend, q, k, v, alpha, beta, state0, slots, cu):
    from flashinfer import chunk_gated_delta_product

    T = q.shape[0]
    state = state0.clone()
    out = chunk_gated_delta_product(
        q=q,
        k=k.reshape(T * N, H, K),
        v=v.reshape(T * N, H, V),
        g=alpha,
        beta=beta,
        num_householder=N,
        initial_state=state,
        output_final_state=True,
        output_state=state,
        cu_seqlens=cu,
        use_qk_l2norm_in_kernel=True,
        state_indices=slots,
        backend=backend,
    )
    out = out[0] if isinstance(out, tuple) else out
    torch.cuda.synchronize()
    return out.float(), state


def run_sm120(q, k, v, alpha, beta, state0, slots, cu, mode="chunk"):
    sys.path.insert(0, "/patches")
    import os
    os.environ["SGLANG_GDP_SM120_PREFILL"] = mode
    import gdp_sm120

    state = state0.clone()
    out = gdp_sm120.gdp_prefill_sm120(
        query=q, key=k, value=v, alpha=alpha, beta=beta, ssm_states=state,
        cache_indices=slots, query_start_loc=cu)
    torch.cuda.synchronize()
    return out.float(), state


def check_decode_and_verify(inp, ref_out, ref_state):
    """Decode: feed each sequence one token at a time through gdp_recurrent with
    T=1 rows; must equal prefill. Verify: chain of D tokens, per-step snapshots
    into scratch rows, live slot untouched."""
    sys.path.insert(0, "/patches")
    import gdp_sm120

    q, k, v, alpha, beta, state0, slots, cu = inp
    # decode: all sequences in lockstep for the first min-length tokens
    L = min(SEQS)
    state = state0.clone()
    outs = []
    for t in range(L):
        rows = cu[:-1].long() + t
        o = gdp_sm120.gdp_recurrent(
            q[rows], k[rows], v[rows], alpha[rows],
            beta.view(-1, N, H)[rows].reshape(-1, H),
            torch.arange(len(SEQS) + 1, device=dev, dtype=torch.int32),
            state, slots, state_out=state, out_slots=slots)
        outs.append(o.float())
    e_dec = max(rel(outs[t], ref_out[cu[:-1].long() + t]) for t in range(L))
    # verify: D=4 draft tokens from sequence 2 (len 64), scratch rows 0..B-1
    D, i = 4, 2
    st = state0.clone()
    scratch = torch.zeros(len(SEQS), D, H, V, K, device=dev)
    rows = torch.arange(cu[i].item(), cu[i].item() + D, device=dev)
    o = gdp_sm120.gdp_recurrent(
        q[rows], k[rows], v[rows], alpha[rows],
        beta.view(-1, N, H)[rows].reshape(-1, H),
        torch.tensor([0, D], device=dev, dtype=torch.int32), st, slots[i:i + 1],
        step_out=scratch.view(-1, H, V, K),
        step_base=torch.tensor([3 * D], device=dev, dtype=torch.int32))
    # reference: prefill of exactly those D tokens
    sub = (q[rows], k[rows], v[rows], alpha[rows],
           beta.view(-1, N, H)[rows].reshape(-1, H), state0, slots[i:i + 1],
           torch.tensor([0, D], device=dev, dtype=torch.int32))
    r_out, r_state = reference(*sub)
    e_ver = rel(o.float(), r_out)
    e_snap = rel(scratch[3, D - 1], r_state[slots[i]])
    live_untouched = torch.equal(st, state0)
    good = e_dec < 2e-2 and e_ver < 2e-2 and e_snap < 2e-2 and live_untouched
    print(f"sm120 decode rel-err {e_dec:.2e}  verify out {e_ver:.2e}  last snapshot "
          f"{e_snap:.2e}  live slot untouched={live_untouched}  "
          f"{'PASS' if good else 'FAIL'}")
    return good


def rel(a, b):
    return ((a - b).norm() / b.norm().clamp_min(1e-12)).item()


def main():
    print(torch.cuda.get_device_name(), torch.cuda.get_device_capability())
    inp = make_inputs()
    ref_out, ref_state = reference(*inp)
    used = inp[6].long()
    ok = False
    for backend in ("sm120-chunk", "sm120-recurrent", "cake"):
        try:
            if backend.startswith("sm120"):
                out, state = run_sm120(*inp, mode=backend.split("-")[1])
            else:
                out, state = run_flashinfer(backend, *inp)
        except Exception as e:  # noqa: BLE001 - report every refusal
            print(f"{backend:16s} REFUSED: {type(e).__name__}: {str(e)[:300]}")
            continue
        e_out = rel(out, ref_out)
        e_state = rel(state[used], ref_state[used])
        untouched = torch.equal(
            state[[s for s in range(SLOTS) if s not in used.tolist()]],
            inp[5][[s for s in range(SLOTS) if s not in used.tolist()]],
        )
        good = e_out < 2e-2 and e_state < 2e-2 and untouched
        ok |= good
        print(
            f"{backend:6s} out rel-err {e_out:.2e}  state rel-err {e_state:.2e}  "
            f"other slots untouched={untouched}  {'PASS' if good else 'FAIL'}"
        )
    ok &= check_decode_and_verify(inp, ref_out, ref_state)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
