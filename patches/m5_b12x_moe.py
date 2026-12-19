"""Mistral 5 routed experts on the b12x fused MoE (SM120, MXFP4 weights x MXFP8
activations, soft-clamped squared ReLU), ported from vLLM's B12xExperts.

Enabled by SGLANG_M5_B12X_MOE=1. The vendored b12x fork is imported as
``b12xf`` (vendor/b12xf on PYTHONPATH) so it cannot collide with the b12x copy
that ships inside SGLang's FlashInfer.

Weights: the layer's raw checkpoint tensors (uint8 E2M1 pairs [E, N, K/2] and
uint8 E8M0 scales [E, N, K/32]) are handed to b12x before SGLang's DeepGEMM
scale transform runs; the source parameters are then replaced by empty ones,
so the experts are held once.

Routing: topk weights carry routed_scaling_factor (fused into the router), and
b12x returns sum_k w_k * expert_k(x) directly in BF16.
"""

from __future__ import annotations

import logging
import os
import threading

import torch
from torch.nn import Parameter

logger = logging.getLogger(__name__)

_ENV = "SGLANG_M5_B12X_MOE"
_LOCK = threading.Lock()
_SCRATCH: dict[torch.device, torch.Tensor] = {}
_WARMED: set = set()


def enabled() -> bool:
    return os.environ.get(_ENV, "0").lower() in ("1", "true", "on")


def _fm():
    import b12xf.moe.fused_moe as fm  # vendored fork, see module docstring

    return fm


def _capturing() -> bool:
    return bool(torch.cuda.is_current_stream_capturing())


def _canonicalize_fp4_zero_signs_(packed: torch.Tensor) -> None:
    """Clear sign bits of packed FP4 zeros in place (as vLLM does for b12x)."""
    packed = packed.view(torch.uint8)
    magnitude = packed & 0x77
    nonzero = (magnitude | (magnitude >> 1) | (magnitude >> 2)) & 0x11
    packed.bitwise_and_(0x77 | (nonzero << 3))


def _empty_like_param(layer: torch.nn.Module, name: str) -> None:
    p = getattr(layer, name, None)
    if not isinstance(p, torch.Tensor):
        return
    empty = Parameter(torch.empty((0,), dtype=p.dtype, device=p.device), requires_grad=False)
    loader = getattr(p, "weight_loader", None)
    if loader is not None:
        empty.weight_loader = loader
    setattr(layer, name, empty)


def _max_tokens() -> int:
    """Largest MoE call: a full prefill chunk plus every running request's
    draft tokens riding in the same mixed batch."""
    try:
        from sglang.srt.runtime_context import get_schedule, get_spec

        sch, spec = get_schedule(), get_spec()
        chunk = int(sch.chunked_prefill_size or 0)
        running = int(sch.max_running_requests or 0)
        draft = int(spec.speculative_num_draft_tokens or 1)
        if chunk > 0:
            return chunk + running * draft
    except Exception as e:  # pragma: no cover
        logger.warning("b12x MoE: could not read schedule (%s); assuming 8192 tokens", e)
    return 8192


class _B12xState:
    def __init__(self, prepared, clamp: float, topk: int, latent: int, device):
        self.prepared = prepared
        self.clamp = float(clamp)
        self.topk = int(topk)
        self.latent = int(latent)
        self.device = device
        self.plans: dict[int, object] = {}

    def plan(self, tokens: int):
        p = self.plans.get(tokens)
        if p is None:
            fm = _fm()
            p = fm.plan(
                fm.Caps(
                    max_tokens=tokens,
                    num_topk=self.topk,
                    device=self.device,
                    weight_plan=self.prepared.plan,
                    core_token_counts=(tokens,),
                    route_num_experts=0,
                    quant_mode="w4a8_mx",
                    apply_router_weight_on_input=False,
                    swiglu_limit=None,
                    swiglu_alpha=None,
                    swiglu_beta=None,
                    relu2_clamp_scale=self.clamp,
                    frozen=True,
                )
            )
            self.plans[tokens] = p
        return p


def _scratch(device: torch.device, nbytes: int) -> torch.Tensor:
    buf = _SCRATCH.get(device)
    if buf is None or buf.numel() < nbytes:
        if _capturing():
            raise RuntimeError(
                f"b12x MoE scratch too small during CUDA graph capture "
                f"(need {nbytes} B, have {0 if buf is None else buf.numel()} B)"
            )
        buf = torch.empty((nbytes,), dtype=torch.uint8, device=device)
        _SCRATCH[device] = buf
    return buf


def prepare_layer(layer: torch.nn.Module) -> None:
    """Called from Mxfp4MoEMethod.process_weights_after_loading."""
    fm = _fm()
    w13, w2 = layer.w13_weight, layer.w2_weight
    s13 = layer.w13_weight_scale.data.view(torch.uint8)
    s2 = layer.w2_weight_scale.data.view(torch.uint8)
    w13 = w13.data.view(torch.uint8)
    w2 = w2.data.view(torch.uint8)
    if getattr(layer, "w13_weight_bias", None) is not None and torch.any(layer.w13_weight_bias):
        raise ValueError("b12x MoE port does not support expert biases")
    num_experts, inter, k_half = w13.shape
    hidden = k_half * 2
    if w2.shape != (num_experts, hidden, inter // 2):
        raise ValueError(f"unexpected expert shapes w13={tuple(w13.shape)} w2={tuple(w2.shape)}")
    cfg = layer.moe_runner_config
    clamp = getattr(cfg, "gemm1_clamp_limit", None)
    if clamp is None:
        raise ValueError("b12x MoE port expects a clamped relu2 (gemm1_clamp_limit)")
    _canonicalize_fp4_zero_signs_(w13)
    _canonicalize_fp4_zero_signs_(w2)
    device = w13.device
    one = torch.ones(num_experts, dtype=torch.float32, device=device)
    wplan = fm.plan_weights(
        quant_modes="w4a8_mx",
        source_format="fp4_e8m0_k32",
        activation="clamped_relu2",
        params_dtype=torch.bfloat16,
        num_experts=num_experts,
        hidden_size=hidden,
        intermediate_size=inter,
        w13_layout="w31",
    )
    prepared = fm.prepare_weights(
        plan=wplan,
        w1_fp4=w13,
        w1_blockscale=s13,
        w1_global_scale=one,
        a1_gscale=one,
        w2_fp4=w2,
        w2_blockscale=s2,
        w2_global_scale=one,
        a2_gscale=one,
        params_dtype=torch.bfloat16,
    )
    state = _B12xState(prepared, clamp, cfg.top_k, hidden, device)
    layer._m5_b12x_state = state
    for name in ("w13_weight_scale", "w2_weight_scale"):
        _empty_like_param(layer, name)
    if wplan.discards_source_parameters:
        for name in ("w13_weight", "w2_weight"):
            _empty_like_param(layer, name)
    layer._mxfp4_backend = "b12x"
    _warmup(state)
    torch.cuda.empty_cache()


def _warmup(state: _B12xState) -> None:
    """Compile every launch regime once per process and size the shared scratch,
    so nothing compiles or allocates inside CUDA graph capture or serving."""
    key = (state.device, state.latent, state.topk)
    max_t = _max_tokens()
    counts = sorted({1, 2, 3, 4, 8, 16, 24, 32, 48, 64, 96, 128, 192, 256, 512,
                     1024, 2048, 4096, 8192, 16384, max_t})
    counts = [t for t in counts if t <= max_t]
    need = max(_scratch_nbytes(state.plan(t)) for t in (max_t,))
    _scratch(state.device, need)
    if key in _WARMED:
        return
    with _LOCK:
        if key in _WARMED:
            return
        num_experts = int(state.prepared.num_experts)
        for t in counts:
            x = torch.zeros((t, state.latent), dtype=torch.bfloat16, device=state.device)
            ids = (torch.arange(t * state.topk, device=state.device, dtype=torch.int32)
                   % num_experts).view(t, state.topk).contiguous()
            w = torch.full((t, state.topk), 1.0 / state.topk, dtype=torch.float32,
                           device=state.device)
            _launch(state, x, ids, w)
        torch.cuda.synchronize()
        _WARMED.add(key)
        logger.info("b12x MoE warmed %d token counts up to %d; scratch %.0f MiB",
                    len(counts), max_t, _SCRATCH[state.device].numel() / 2**20)


def _scratch_nbytes(plan) -> int:
    specs = plan.scratch_specs()
    if len(specs) != 1:
        raise RuntimeError(f"expected one b12x scratch buffer, got {len(specs)}")
    return int(specs[0].shape[0])


def _launch(state: _B12xState, x, topk_ids, topk_weights) -> torch.Tensor:
    fm = _fm()
    tokens = int(x.shape[0])
    plan = state.plan(tokens)
    scratch = _scratch(state.device, _scratch_nbytes(plan))
    out = torch.empty((tokens, state.latent), dtype=torch.bfloat16, device=x.device)
    fm.run(
        binding=fm.bind(
            plan,
            scratch=scratch,
            a=x,
            experts=state.prepared,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            output=out,
            input_scales_static=True,
            unit_scale_contract=False,
        )
    )
    return out


def run(layer: torch.nn.Module, latent: torch.Tensor, topk_output) -> torch.Tensor:
    state: _B12xState = layer._m5_b12x_state
    if latent.shape[0] == 0:
        return latent.new_empty((0, state.latent))
    ids = topk_output.topk_ids
    w = topk_output.topk_weights
    if ids.dtype != torch.int32 or not ids.is_contiguous():
        ids = ids.to(torch.int32).contiguous()
    if w.dtype != torch.float32 or not w.is_contiguous():
        w = w.to(torch.float32).contiguous()
    x = latent if latent.is_contiguous() else latent.contiguous()
    return _launch(state, x, ids, w)
