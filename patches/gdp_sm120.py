# SM12x (RTX PRO 6000 / RTX 50) Gated DeltaProduct kernels for Mistral 5.
#
# FlashInfer 0.7.7 ships GDP only as Cake exports for sm_90a/sm_100a/sm_103a/sm_107a
# and cuDNN engines for SM100-family parts, so SGLang refuses SM12x. This module is a
# Triton implementation of the same contract (flashinfer/cake_gdp.py,
# flashinfer/gdp_prefill.py), per batch row and head, state S [V=64, K=128] in FP32:
#
#     S *= alpha_t                                   (decay before the token's updates)
#     for j in 0..n-1:  k = l2norm(k_tj);  S += (beta_tj * (v_tj - S k)) (x) k
#     o_t = scale * S l2norm(q_t)                    (readout after the last update)
#
# l2norm(x) = x * rsqrt(sum(x^2) + 1e-6) in FP32, rounded to the input dtype (as Cake).
# Rows of S are independent under this update, so the grid splits V into BV-row blocks.
#
# One recurrent kernel serves prefill, decode and MTP verify. Prefill is sequential in
# tokens per (row, head, V-block): correct everywhere, slow for very long prompts; a
# chunked prefill is a separate step.

from __future__ import annotations

from typing import Optional

import torch
import triton
import triton.language as tl

_EPS = 1e-6


@triton.jit
def _gdp_recurrent_kernel(
    q_ptr, k_ptr, v_ptr, alpha_ptr, beta_ptr, out_ptr,
    state_in_ptr, state_out_ptr, step_out_ptr,
    cu_ptr, in_slot_ptr, out_slot_ptr, step_base_ptr,
    sq_t, sq_h,
    sk_t, sk_j, sk_h,
    sv_t, sv_j, sv_h,
    so_t, so_h,
    s_in_slot, s_out_slot, s_step_slot,
    H: tl.constexpr, K: tl.constexpr, V: tl.constexpr, N: tl.constexpr,
    BV: tl.constexpr, SCALE: tl.constexpr, EPS: tl.constexpr,
    WRITE_FINAL: tl.constexpr, WRITE_STEPS: tl.constexpr,
):
    b = tl.program_id(0)
    h = tl.program_id(1)
    vb = tl.program_id(2)
    start = tl.load(cu_ptr + b)
    end = tl.load(cu_ptr + b + 1)
    in_slot = tl.load(in_slot_ptr + b).to(tl.int64)

    offs_k = tl.arange(0, K)
    offs_v = vb * BV + tl.arange(0, BV)
    st_off = (h * V + offs_v[:, None]) * K + offs_k[None, :]  # within one slot

    if in_slot < 0:
        # Padding row: no state read, no recurrence; zero outputs.
        for t in range(start, end):
            tl.store(out_ptr + t * so_t + h * so_h + offs_v,
                     tl.zeros([BV], dtype=tl.float32).to(out_ptr.dtype.element_ty))
        return

    S = tl.load(state_in_ptr + in_slot * s_in_slot + st_off).to(tl.float32)
    if WRITE_STEPS:
        step_base = tl.load(step_base_ptr + b).to(tl.int64)
    else:
        step_base = 0

    for t in range(start, end):
        tt = t.to(tl.int64)
        qv = tl.load(q_ptr + tt * sq_t + h * sq_h + offs_k).to(tl.float32)
        qv = (qv * tl.rsqrt(tl.sum(qv * qv) + EPS)).to(q_ptr.dtype.element_ty).to(tl.float32)
        a = tl.load(alpha_ptr + tt * H + h)
        S = S * a
        for j in tl.static_range(N):
            kv = tl.load(k_ptr + tt * sk_t + j * sk_j + h * sk_h + offs_k).to(tl.float32)
            kv = (kv * tl.rsqrt(tl.sum(kv * kv) + EPS)).to(k_ptr.dtype.element_ty).to(tl.float32)
            bt = tl.load(beta_ptr + (tt * N + j) * H + h)
            vv = tl.load(v_ptr + tt * sv_t + j * sv_j + h * sv_h + offs_v).to(tl.float32)
            u = tl.sum(S * kv[None, :], axis=1)
            S = S + (bt * (vv - u))[:, None] * kv[None, :]
        o = tl.sum(S * qv[None, :], axis=1) * SCALE
        tl.store(out_ptr + tt * so_t + h * so_h + offs_v, o.to(out_ptr.dtype.element_ty))
        if WRITE_STEPS:
            tl.store(step_out_ptr + (step_base + (t - start)) * s_step_slot + st_off,
                     S.to(step_out_ptr.dtype.element_ty))

    if WRITE_FINAL:
        out_slot = tl.load(out_slot_ptr + b).to(tl.int64)
        if out_slot >= 0:
            tl.store(state_out_ptr + out_slot * s_out_slot + st_off,
                     S.to(state_out_ptr.dtype.element_ty))


def gdp_recurrent(
    q: torch.Tensor,  # [T, H, K]
    k: torch.Tensor,  # [T, N, H, K]
    v: torch.Tensor,  # [T, N, H, V]
    alpha: torch.Tensor,  # [T, H] fp32, linear decay
    beta: torch.Tensor,  # [T * N, H] fp32, post-sigmoid
    cu_seqlens: torch.Tensor,  # [B + 1]
    state_in: torch.Tensor,  # [P, H, V, K]
    in_slots: torch.Tensor,  # [B]; < 0 skips the row
    state_out: Optional[torch.Tensor] = None,  # final-state pool (None: no writeback)
    out_slots: Optional[torch.Tensor] = None,  # [B]; < 0 skips writeback
    step_out: Optional[torch.Tensor] = None,  # [R, H, V, K] per-token snapshots
    step_base: Optional[torch.Tensor] = None,  # [B]; token t -> row step_base[b] + t
    scale: Optional[float] = None,
    block_v: int = 8,
) -> torch.Tensor:
    T, H, K = q.shape
    N, V = k.shape[1], v.shape[-1]
    B = cu_seqlens.numel() - 1
    assert k.stride(-1) == 1 and v.stride(-1) == 1 and q.stride(-1) == 1
    assert V % block_v == 0
    alpha = alpha.float().contiguous()
    beta = beta.float().contiguous()
    state_in = state_in.contiguous() if not state_in.is_contiguous() else state_in
    out = torch.empty((T, H, V), dtype=q.dtype, device=q.device)
    write_final = state_out is not None
    write_steps = step_out is not None
    if not write_final:
        state_out, out_slots = state_in, in_slots
    if out_slots is None:
        out_slots = in_slots
    if not write_steps:
        step_out, step_base = state_in, in_slots
    if B == 0 or T == 0:
        return out
    grid = (B, H, V // block_v)
    _gdp_recurrent_kernel[grid](
        q, k, v, alpha, beta, out,
        state_in, state_out, step_out,
        cu_seqlens, in_slots, out_slots, step_base,
        q.stride(0), q.stride(1),
        k.stride(0), k.stride(1), k.stride(2),
        v.stride(0), v.stride(1), v.stride(2),
        out.stride(0), out.stride(1),
        state_in.stride(0), state_out.stride(0), step_out.stride(0),
        H=H, K=K, V=V, N=N, BV=block_v,
        SCALE=(K ** -0.5) if scale is None else scale, EPS=_EPS,
        WRITE_FINAL=write_final, WRITE_STEPS=write_steps,
        num_warps=4,
    )
    return out


def gates(A_log, dt_bias, a, b, num_householder):
    """alpha [T, H] = exp(-exp(A_log) * softplus(a + dt_bias)), beta [T*n, H] = sigmoid(b);
    FP32, softplus threshold 20 (torch default), as Cake fuses them."""
    H = A_log.shape[0]
    alpha = (-A_log.float().exp() * torch.nn.functional.softplus(
        a.reshape(-1, H).float() + dt_bias.float())).exp()
    beta = b.float().sigmoid().reshape(-1, H)
    assert beta.shape[0] == alpha.shape[0] * num_householder
    return alpha, beta


# ---- drop-ins for sglang.srt.layers.attention.linear.gdp_backend -----------------------


def gdp_decode_sm120(*, layer, query, key, value, a, b, ssm_states, cache_indices, **_):
    batch, n = key.shape[0], key.shape[1]
    alpha, beta = gates(layer.A_log, layer.dt_bias, a, b, n)
    slots = cache_indices[:batch].to(torch.int32).contiguous()
    cu = torch.arange(batch + 1, device=query.device, dtype=torch.int32)
    return gdp_recurrent(query, key, value, alpha, beta, cu, ssm_states, slots,
                         state_out=ssm_states, out_slots=slots)


def gdp_verify_sm120(*, layer, query, key, value, a, b, ssm_states, cache_indices,
                     scratch, scratch_rows, num_draft_tokens, **_):
    """Chain verify: the state after draft token t goes to
    scratch[scratch_rows[b], t]; the live pool slot is left untouched."""
    num_tokens, n = key.shape[0], key.shape[1]
    batch = num_tokens // num_draft_tokens
    alpha, beta = gates(layer.A_log, layer.dt_bias, a, b, n)
    slots = cache_indices[:batch].to(torch.int32).contiguous()
    cu = torch.arange(0, num_tokens + 1, num_draft_tokens, device=query.device,
                      dtype=torch.int32)
    flat = scratch.view(-1, *scratch.shape[2:])
    base = (scratch_rows[:batch].to(torch.int64) * num_draft_tokens).to(torch.int32)
    return gdp_recurrent(query, key, value, alpha, beta, cu, ssm_states, slots,
                         step_out=flat, step_base=base)


# ---- chunked prefill: GDP(n) == gated delta rule over n*T interleaved sub-tokens ---------
#
# Sub-token t*n+j carries (k_tj, v_tj, beta_tj); its log-decay is log(alpha_t) for j == 0
# and 0 otherwise (decay once, before the token's updates); q_t sits on sub-token
# t*n+n-1, where the readout follows the last update; the other sub-tokens get q = 0 and
# their outputs are discarded. Exact (bench/gdp_chunk_diag2.py: 1.8e-7 vs the GDP
# recurrence in FP32).
#
# Kernel: FlashInfer chunk_gated_delta_rule (SM120 path). NOT SGLang's Triton FLA chunk
# kernel: it is wrong (6-17% rel-err) when the decay sits on every 3rd row
# (bench/gdp_chunk_diag3.py). FlashInfer needs K == V, so V is zero-padded 64 -> 128,
# which is exact for the delta rule (padded state rows start at 0 and get v = 0).

import os

_CHUNK_MIN_TOKENS = int(os.environ.get("SGLANG_GDP_SM120_CHUNK_MIN_TOKENS", "64"))


def gdp_prefill_chunked(q, k, v, alpha, beta, cu_seqlens, ssm_states, slots):
    import flashinfer

    T, H, K = q.shape
    N, V = k.shape[1], v.shape[-1]
    TN = T * N
    B = slots.numel()
    q_sub = q.new_zeros(TN, H, K)
    q_sub.view(T, N, H, K)[:, N - 1].copy_(q)
    g_sub = torch.zeros(TN, H, device=q.device, dtype=torch.float32)
    g_sub.view(T, N, H)[:, 0].copy_(alpha.float().clamp_min(1e-30).log())
    k_sub = k.reshape(TN, H, K)
    v_sub = v.new_zeros(TN, H, K)
    v_sub[..., :V].copy_(v.reshape(TN, H, V))
    live = slots >= 0
    gather = slots.clamp_min(0).long()
    state = ssm_states.new_zeros(B, H, K, K, dtype=torch.float32)
    state[:, :, :V].copy_(ssm_states[gather])
    out = flashinfer.chunk_gated_delta_rule(
        q_sub, k_sub, v_sub, g=g_sub, beta=beta.float().reshape(TN, H),
        scale=K ** -0.5,
        initial_state=state, output_final_state=True, output_state=state,
        cu_seqlens=cu_seqlens.to(torch.int64) * N,
        use_qk_l2norm_in_kernel=True,
        state_indices=torch.arange(B, device=q.device, dtype=torch.int32),
        gate_domain="log",
    )
    o = out[0] if isinstance(out, tuple) else out
    idx = gather[live]
    ssm_states[idx] = state[live, :, :V].to(ssm_states.dtype)
    return o.view(T, N, H, K)[:, N - 1, :, :V]


def gdp_prefill_sm120(*, query, key, value, alpha, beta, ssm_states, cache_indices,
                      query_start_loc, **_):
    slots = cache_indices.to(torch.int32).contiguous()
    cu = query_start_loc.to(torch.int32).contiguous()
    if query.shape[0] >= _CHUNK_MIN_TOKENS and os.environ.get("SGLANG_GDP_SM120_PREFILL", "chunk") == "chunk":
        return gdp_prefill_chunked(query, key, value, alpha, beta, cu, ssm_states, slots)
    return gdp_recurrent(query, key, value, alpha, beta, cu, ssm_states, slots,
                         state_out=ssm_states, out_slots=slots, block_v=8)
