# SPDX-License-Identifier: Apache-2.0
"""Last-row-only draft attention for Mistral 5's MTP prompt extend.

The MTP draft layer attends densely (built with use_dsa=False). On a prompt extend it must
write K/V for every new token, but only each request's last row of attention output is ever
read (the LogitsProcessor takes the last token; CaptureHiddenMode.LAST). Stock SGLang still
runs causal attention for every row: 176 ms per 8K-token chunk at 256K depth (14% of the
chunk), growing linearly with depth. Here the backend stores K/V as usual and this computes
attention for the last row of each request only, with a chunked online softmax over that
request's KV pages. The other rows are left zero.
"""
import logging
import os

import torch

logger = logging.getLogger(__name__)
_CHUNK = int(os.environ.get("SGLANG_M5_MTP_LAST_ROW_CHUNK", "131072"))
_logged = False


def enabled() -> bool:
    return os.environ.get("SGLANG_M5_MTP_LAST_ROW", "1") == "1"


def applies(layer, forward_batch) -> bool:
    if not getattr(layer, "m5_last_row_only", False) or not enabled():
        return False
    from sglang.srt.model_executor.forward_batch_info import CaptureHiddenMode, ForwardMode

    fb = forward_batch
    return (
        fb.forward_mode == ForwardMode.EXTEND
        and not fb.return_logprob
        and fb.capture_hidden_mode != CaptureHiddenMode.FULL
        and fb.extend_seq_lens_cpu is not None
        and fb.seq_lens_cpu is not None
        and getattr(layer, "logit_cap", 0) in (0, None, 0.0)
        and getattr(layer, "sliding_window_size", -1) in (-1, None)
        and not getattr(layer, "is_cross_attention", False)
    )


@torch.no_grad()
def last_row_attention(q, layer, forward_batch, pool, req_to_token):
    global _logged
    hq, d, dv = layer.tp_q_head_num, layer.head_dim, layer.v_head_dim
    hk = layer.tp_k_head_num
    g = hq // hk
    q = q.view(-1, hq, d)
    out = torch.zeros(q.shape[0], hq, dv, dtype=q.dtype, device=q.device)
    k_buf = pool.get_key_buffer(layer.layer_id)
    v_buf = pool.get_value_buffer(layer.layer_id)
    fp8 = k_buf.dtype in (torch.float8_e4m3fn, torch.float8_e5m2)
    ks = float(layer.k_scale_float) if fp8 and layer.k_scale_float is not None else 1.0
    vs = float(layer.v_scale_float) if fp8 and layer.v_scale_float is not None else 1.0
    ext = list(forward_batch.extend_seq_lens_cpu)
    seqs = forward_batch.seq_lens_cpu.tolist()
    rpi = getattr(forward_batch, "req_pool_indices_cpu", None)
    rpi = rpi.tolist() if rpi is not None else forward_batch.req_pool_indices.tolist()
    row = 0
    for i, e in enumerate(ext):
        row += int(e)
        if e == 0:
            continue
        L = int(seqs[i])
        qi = q[row - 1].float().view(hk, g, d) * layer.scaling
        locs = req_to_token[rpi[i], :L]
        m = torch.full((hk, g, 1), float("-inf"), device=q.device)
        s = torch.zeros((hk, g, 1), device=q.device)
        acc = torch.zeros((hk, g, dv), device=q.device)
        for c0 in range(0, L, _CHUNK):
            idx = locs[c0:c0 + _CHUNK].long()
            kc = k_buf[idx].view(-1, hk, d)
            vc = v_buf[idx].view(-1, hk, dv)
            kc = kc.float() * ks if fp8 else kc.float()
            vc = vc.float() * vs if fp8 else vc.float()
            sc = torch.einsum("hgd,nhd->hgn", qi, kc)
            m_new = torch.maximum(m, sc.amax(-1, keepdim=True))
            p = torch.exp(sc - m_new)
            corr = torch.exp(m - m_new)
            s = s * corr + p.sum(-1, keepdim=True)
            acc = acc * corr + torch.einsum("hgn,nhd->hgd", p, vc)
            m = m_new
        out[row - 1] = (acc / s).view(hq, dv).to(out.dtype)
    if not _logged:
        _logged = True
        logger.info("mistral5: MTP prompt extend uses last-row-only draft attention (%d reqs, %d rows)",
                    len(ext), q.shape[0])
    return out.view(-1, hq * dv)
