# SPDX-License-Identifier: Apache-2.0
"""Unpadded DSA indexer logits for SM120 (Mistral 5 Nano: 4 indexer heads x 128).

SGLang pads the indexer's 4 heads to 32 so DeepGEMM's SM120 fp8_mqa_logits can run
(block_q = 128 / num_heads must not exceed its seq-len alignment): 8x the MMA work, and
32% of GPU time in an 8K-token prefill chunk at 256K depth. This Triton kernel computes
the same thing at the real head count:

    logits[t, s] = k_scale[s] * sum_h w[t, h] * relu(q[t, h] . k[s])   for ks[t] <= s < ke[t]

Same contract as deep_gemm.fp8_mqa_logits(clean_logits=False): fp32 [T, S] (row stride
padded to a multiple of 4 for topk_v2), values outside [ks, ke) unspecified. Tiles that lie
entirely outside every row's window are skipped.
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _mqa_logits_kernel(q_ptr, k_ptr, ks_scale_ptr, w_ptr, ks_ptr, ke_ptr, out_ptr,
                       T, S, stride_qt, stride_qh, stride_kt, stride_wt, stride_ot,
                       H: tl.constexpr, D: tl.constexpr, BQ: tl.constexpr, BS: tl.constexpr):
    pid_s = tl.program_id(0)
    pid_q = tl.program_id(1)
    rq = pid_q * BQ + tl.arange(0, BQ)
    rs = pid_s * BS + tl.arange(0, BS)
    qmask = rq < T
    ks = tl.load(ks_ptr + rq, mask=qmask, other=2147483647)
    ke = tl.load(ke_ptr + rq, mask=qmask, other=0)
    lo = tl.min(ks, axis=0)
    hi = tl.max(ke, axis=0)
    s0 = pid_s * BS
    if s0 >= hi or s0 + BS <= lo:
        return
    rd = tl.arange(0, D)
    smask = rs < S
    k = tl.load(k_ptr + rs[:, None] * stride_kt + rd[None, :], mask=smask[:, None], other=0.0)
    kt = tl.trans(k)
    acc = tl.zeros((BQ, BS), dtype=tl.float32)
    for h in tl.static_range(H):
        q = tl.load(q_ptr + rq[:, None] * stride_qt + h * stride_qh + rd[None, :], mask=qmask[:, None], other=0.0)
        w = tl.load(w_ptr + rq * stride_wt + h, mask=qmask, other=0.0)
        s = tl.dot(q, kt)
        acc += tl.maximum(s, 0.0) * w[:, None]
    sc = tl.load(ks_scale_ptr + rs, mask=smask, other=0.0)
    acc = acc * sc[None, :]
    tl.store(out_ptr + rq[:, None] * stride_ot + rs[None, :], acc, mask=qmask[:, None] & smask[None, :])


def fp8_mqa_logits_sm120(q_fp8, kv, weights, ks, ke, clean_logits=False, max_seqlen_k=0, BQ=32, BS=256,
                         num_warps=4, num_stages=2):
    assert not clean_logits
    k_fp8, k_scale = kv
    T, H, D = q_fp8.shape
    S = k_fp8.shape[0]
    k2 = k_fp8.reshape(S, D)
    if k2.dtype != q_fp8.dtype:
        k2 = k2.view(q_fp8.dtype)
    scale = k_scale.reshape(S).float().contiguous()
    w = weights.float()
    if w.stride(-1) != 1:
        w = w.contiguous()
    Sp = (S + 3) // 4 * 4
    out = torch.empty(T, Sp, dtype=torch.float32, device=q_fp8.device)
    if T == 0 or S == 0:
        return out[:, :S]
    grid = (triton.cdiv(S, BS), triton.cdiv(T, BQ))
    _mqa_logits_kernel[grid](q_fp8, k2, scale, w, ks.to(torch.int32), ke.to(torch.int32), out,
                             T, S, q_fp8.stride(0), q_fp8.stride(1), k2.stride(0), w.stride(0), out.stride(0),
                             H=H, D=D, BQ=BQ, BS=BS, num_warps=num_warps, num_stages=num_stages)
    return out[:, :S]
