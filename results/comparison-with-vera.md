# Mistral 5 Nano on RTX PRO 6000 Max-Q: vLLM (recipe, tuned) vs SGLang (Elena)

*Working notes. "vLLM" = Vera (vLLM recipe + patches, m5-0.x = Vera 0.x); "SGLang" = Elena (0.5 to 0.8). Correction at the end: MTP acceptance is level between engines.*
Same weights, same card, 1M max context, FP8 KV, MTP 2 draft tokens, same bench scripts.

## Prefill
| Test | vLLM recipe | vLLM tuned (m5-0.1) | SGLang final |
|---|---|---|---|
| cold 32K | 16.2K tok/s | 16.6-17.1K | 15.5K |
| cold 128K | 13.8K | 15.5-15.9K | 14.9K |
| 8K extend @256K | 6.7K | 9.6K | 11.1K |
| 256K TTFT (NIAH) | 23.1-25.3 s | 17.2-18.4 s | 17.6-18.3 s |
| 1.03M TTFT (NIAH) | 169-189 s | 103-119 s | 97-112 s |
| 32 x 6.8K code prompts at once, TTFT | - | 9.6 s | 14.1 s (8.6 s with mixed-chunk) |
NIAH: all hit on both engines.

## Decode (bench/decode.py chat mix, temp 1.0)
| conc | vLLM recipe | vLLM tuned | SGLang final |
|---|---|---|---|
| 1 (per stream) | 210 | 216 | 248 |
| 4 (total) | 486 | 502 | 543 |
| 8 | 681 | 691 | 708 |
| 16 | 983 | 1014 | 914-932 |
| 32 | 1455 | 1495 | 1319-1335 |
Neutral harness, code (6.8K in / 1024 forced out): vLLM c1 205/188 total, c8 622, c32 1071;
SGLang c1 216-232/197-206, c8 606, c32 964. (Prose run on vLLM hit the prefix cache from the code run: not comparable.)

## Other
- GSM8K-400 low effort: vLLM 95.25%, SGLang 94.25% (BF16-GDP SGLang 94.75%): within noise.
- GPU KV: vLLM 3.37M tokens (GDP state inside the block pool); SGLang 2.26M + 5.66M host-RAM (HiCache).
- Draft acceptance at c1: vLLM ~1.96 (probabilistic) / 1.86 (greedy); SGLang ~2.3. Per-step cost is
  the same (~9.2 ms), so the c1 gap is acceptance, cause not yet found.

## vLLM changes (m5-0.1)
1. Triton indexer logits at the real 4 heads (DeepGEMM SM120 path pads to 32): 547 -> 106 ms of the
   1273 ms 8K-at-256K chunk (now 835 ms). Correct to 1e-5 vs DeepGEMM.
2. max-num-batched-tokens 16384: +2-3% cold prefill.
3. draft_sample_method probabilistic: acceptance 1.86 -> 1.96, +2.5% c1.
Tried, no gain: top-k backends flashinfer/persistent; MTP 3 (worse); unquantized draft head (same
acceptance, slower).

## Remaining ideas
- vLLM: draft layer runs indexer + sparse attention + MoE over every prompt row (SGLang lane only
  attends the last row): est. 5-10% at depth. Hot-vocab draft head (~3%).
- Both: fused indexer logits + top-k (top-k is 16% of vLLM / 14% of SGLang deep prefill).

## Update 2026-12-19 early morning (vLLM m5-0.3, SGLang 0.6)
Prefill:
| Test | vLLM m5-0.1 | vLLM m5-0.3 | SGLang 0.6 |
|---|---|---|---|
| cold 32K / 128K | 16.6-17.1K / 15.5-15.9K | 17.0K / 16.0K tok/s | 15.5K / 14.9K |
| 8K extend @256K | 9.6K | 9.8K | 11.1K |
| 512K TTFT (NIAH) | - | 40.5-43.7 s | 28.7-44.8 s (v0.4) |
| cold ~1.02M prompt (cold_long.py, same method) | 108.1 s (fused off) | 104.1 s | 108.9 s |
Decode (c1 per stream): vLLM 218, SGLang 248 (temp 1); greedy vLLM 217 vs SGLang 264.
Decode with long context (512 forced tokens after a 4K/32K/128K/256K prompt):
vLLM 172/159/147/166, SGLang 197/203/166/181 tok/s. Neither falls off with context.
GPU KV: vLLM m5-0.3 2.79M tokens (CHUNK 16384, prefill graphs to 8192); 3.36M with CHUNK 8192.

vLLM m5-0.3 adds: draft-layer indexer ranks only last rows (cold 1M ~117 -> ~112 s); exact
fused logits + top-k for chunks >= 384K keys (16K extend at 1M depth 3.44 -> 2.82 s GPU,
cold 1M 108.1 -> 104.1 s). The card sits at its 300 W cap during long prefill (296 W,
1.5-1.75 GHz, 87-88 C), so GPU-time savings that trade memory traffic for recompute
shrink in wall time; the same fused path gives SGLang nothing (default off there).

Open: vLLM's MTP draft is weaker (greedy acceptance ~1.8 vs SGLang ~2.3; per-position
0.55/0.27). Not sampling (greedy too), not the NVFP4 draft head (BF16 same), not the
hidden-state norm (both feed the final-normed state). Cause not found.

## Update 2026-12-19 06:10: SGLang 0.7 (vLLM's b12x MoE ported)
| Test | vLLM m5-0.3 | SGLang 0.6 | SGLang 0.7 |
|---|---|---|---|
| cold 32K / 128K prefill | 17.0K / 16.0K | 15.5K / 14.9K | 16.4-16.7K / 15.9-16.2K tok/s |
| 8K extend @256K | 9.8K | 11.1K | 11.6-11.7K |
| cold ~1.02M prompt | 104.1 s | 108.9 s | 105.5 s |
| decode c1 / c4 | 218 / 513 | 248 / 543 | 251-255 / 560 |
| decode c8 / c16 / c32 aggregate | 691 / 1014 / 1495 (m5-0.1) | 707 / 932 / 1335 | 762 / 1042 / 1480 |
| GPU KV tokens | 2.79M | 2.26M | 2.21M |
| GSM8K-400 | 95.25% | 94.25% | 95.00% |

## Correction 2026-12-19: MTP acceptance is level
Earlier SGLang acceptance figures (2.3 greedy, 2.1-2.45 sampled) came from the
`sglang:spec_accept_length` gauge, which covers only the last ~40-step log window. From run
totals (generation tokens / verify calls): SGLang 2.03 greedy, 1.89-1.91 at temp 1; vLLM 1.98
greedy (per-position 0.63-0.66 / 0.31-0.37), 1.96 at temp 1. vLLM's drafter reads context
correctly (verbatim copy: 2.75, 0.93/0.82). Ruled out on the way: draft KV dtype (BF16 draft KV
gave no real gain, -220K KV tokens), draft MoE kernel (Marlin = b12x). The single-stream decode
gap is per-step time: ~7.6 ms (SGLang) vs ~9.0 ms (vLLM) per draft+verify cycle.
