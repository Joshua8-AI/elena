"""Standalone check of the b12x fused MoE (w4a8_mx, clamped relu2) on one real
Mistral 5 Nano routed-expert layer, against a BF16 dequantized reference.

Run inside the SGLang image with vendor/ on PYTHONPATH:
  python3 bench/b12x_moe_check.py [layer] [tokens...]
"""
import json, os, struct, sys, time

import torch
import b12xf.moe.fused_moe as fm

MODEL = os.environ.get("M5_MODEL", "/model")
LAYER = int(sys.argv[1]) if len(sys.argv) > 1 else 5
TOKENS = [int(x) for x in sys.argv[2:]] or [1, 4, 32, 96, 512, 4096, 16384]
E, TOPK, LAT, INTER, CLAMP = 512, 10, 768, 4096, 16.0
dev = torch.device("cuda", 0)


def load_layer(layer):
    idx = json.load(open(f"{MODEL}/consolidated.safetensors.index.json"))["weight_map"]
    want = {}
    for e in range(E):
        for w in ("w1", "w2"):
            for s in ("weight", "weight_scale"):
                k = f"layers.{layer}.experts.{e}.{w}.{s}"
                want.setdefault(idx[k], []).append(k)
    out = {}
    for fn, keys in want.items():
        with open(f"{MODEL}/{fn}", "rb") as fh:
            n = struct.unpack("<Q", fh.read(8))[0]
            hdr = json.loads(fh.read(n))
            base = 8 + n
            for k in keys:
                a, b = hdr[k]["data_offsets"]
                fh.seek(base + a)
                buf = bytearray(fh.read(b - a))
                out[k] = torch.frombuffer(buf, dtype=torch.uint8).view(hdr[k]["shape"])
    st = lambda w, s: torch.stack(
        [out[f"layers.{layer}.experts.{e}.{w}.{s}"] for e in range(E)]
    ).to(dev)
    return st("w1", "weight"), st("w1", "weight_scale"), st("w2", "weight"), st("w2", "weight_scale")


E2M1 = torch.tensor([0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6])


def dequant(w, s):  # w [N, K/2] u8, s [N, K/32] u8 -> [N, K] f32
    lut = E2M1.to(w.device)
    lo, hi = lut[(w & 0xF).long()], lut[(w >> 4).long()]
    v = torch.stack([lo, hi], -1).reshape(w.shape[0], -1)
    sc = torch.exp2(s.float() - 127).repeat_interleave(32, dim=1)
    return v * sc


def reference(x, ids, wts, w1, s1, w2, s2):
    out = torch.zeros(x.shape[0], LAT, dtype=torch.float32, device=dev)
    for e in ids.unique().tolist():
        rows, slot = (ids == e).nonzero(as_tuple=True)
        W1 = dequant(w1[e], s1[e]).bfloat16()
        W2 = dequant(w2[e], s2[e]).bfloat16()
        h = (x[rows] @ W1.t()).float()
        h = torch.relu(CLAMP * torch.tanh(h / CLAMP)) ** 2
        y = (h.bfloat16() @ W2.t()).float()
        out.index_add_(0, rows, y * wts[rows, slot, None])
    return out


def main():
    w1, s1, w2, s2 = load_layer(LAYER)
    print("loaded", tuple(w1.shape), tuple(s1.shape), tuple(w2.shape), tuple(s2.shape))
    keep = [t.clone() for t in (w1, s1, w2, s2)]  # reference copies (prepare may consume)
    wplan = fm.plan_weights(
        quant_modes="w4a8_mx", source_format="fp4_e8m0_k32", activation="clamped_relu2",
        params_dtype=torch.bfloat16, num_experts=E, hidden_size=LAT,
        intermediate_size=INTER, w13_layout="w31",
    )
    one = torch.ones(E, dtype=torch.float32, device=dev)
    t0 = time.time()
    prep = fm.prepare_weights(
        plan=wplan, w1_fp4=w1, w1_blockscale=s1, w1_global_scale=one, a1_gscale=one,
        w2_fp4=w2, w2_blockscale=s2, w2_global_scale=one, a2_gscale=one,
        params_dtype=torch.bfloat16,
    )
    print(f"prepare {time.time()-t0:.1f}s  discards_source={wplan.discards_source_parameters}",
          f"mem {torch.cuda.memory_allocated()/2**30:.2f} GiB")
    w1, s1, w2, s2 = keep
    torch.manual_seed(0)
    for T in TOKENS:
        x = (torch.randn(T, LAT, device=dev) * 0.5).bfloat16()
        ids = torch.stack([torch.randperm(E, device=dev)[:TOPK] for _ in range(T)]).int()
        wts = torch.softmax(torch.randn(T, TOPK, device=dev), -1) * 3.16
        plan = fm.plan(fm.Caps(
            max_tokens=T, num_topk=TOPK, device=dev, weight_plan=prep.plan,
            core_token_counts=(T,), route_num_experts=0, quant_mode="w4a8_mx",
            apply_router_weight_on_input=False, swiglu_limit=None, swiglu_alpha=None,
            swiglu_beta=None, relu2_clamp_scale=CLAMP, frozen=True,
        ))
        scratch = torch.empty(plan.scratch_specs()[0].shape[0], dtype=torch.uint8, device=dev)
        out = torch.empty(T, LAT, dtype=torch.bfloat16, device=dev)

        def run():
            fm.run(binding=fm.bind(
                plan, scratch=scratch, a=x, experts=prep, topk_weights=wts,
                topk_ids=ids, output=out, input_scales_static=True,
                unit_scale_contract=False,
            ))
        run(); torch.cuda.synchronize()
        if T <= 4096:
            ref = reference(x, ids, wts, w1, s1, w2, s2)
            err = (out.float() - ref).norm() / ref.norm()
            cos = torch.nn.functional.cosine_similarity(out.float().flatten(), ref.flatten(), 0)
            acc = f"rel_err {err:.4f} cos {cos:.5f}"
        else:
            acc = ""
        for _ in range(3): run()
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            run()
            with torch.cuda.graph(g, stream=s):
                for _ in range(10): run()
        torch.cuda.synchronize()
        g.replay(); torch.cuda.synchronize()
        ev = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
        ev[0].record()
        for _ in range(5): g.replay()
        ev[1].record(); torch.cuda.synchronize()
        ms = ev[0].elapsed_time(ev[1]) / 50
        nexp = ids.unique().numel()
        acc += f"  experts {nexp}"
        print(f"T={T:6d}  {ms*1000:9.1f} us  {acc}  sched={getattr(plan,'implementation',None)}")


main()
