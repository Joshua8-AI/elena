# Mistral 5 Nano on RTX PRO 6000 Max-Q (SM120, 300 W): SGLang engine, final state 2026-12-18

`docker compose up -d` -> OpenAI API on 127.0.0.1:30000 (8030 in these notes) (model `mistral5-nano`).
Image `mistral5-sglang:0.5` = `lmsysorg/sglang:mistral5` (pinned digest) + patches/ (6 patches, 4 modules).
Weights: Mistral's MXFP4/MXFP8 checkpoint (rev 8b1fcd46, same LFS shas as 734979ee).

## Defaults (config/start.sh; every knob overridable via .env)
1M context, FP8 KV (2.26M-token GPU pool), 32 running requests, MTP 2 steps + FR-Spec 32K hot map,
MXFP8 GDP projections, HiCache 48 GB host tier (5.66M KV tokens + 874 GDP states in RAM),
mem-fraction 0.87, deep_gemm MXFP4 MoE, flashinfer + Triton DSA attention, chunked prefill 8192.

## Local patches (all SM120 gaps or waste in the Day-0 image)
| # | What | Effect |
|---|---|---|
| gdp_sm120 + 0001 | GDP (gated delta product) kernels for SM12x: chunked prefill = FlashInfer GDR over interleaved sub-tokens (V padded 64->128), Triton recurrent decode/verify | image refused SM12x; chunked is 12x the recurrent path |
| 0002 | allow min_p with NEXTN (verify applies it) | Mistral's sampling no longer 400s |
| 0003/0005 + dsa_mqa_logits_sm120 | unpadded 4-head DSA indexer logits (stock pads to 32) | 407 -> 63 ms per 8K chunk @256K |
| 0004 + mtp_last_row | MTP draft prompt-extend attends for last rows only (stock: dense causal over whole context) | -176 ms per chunk @256K, linear in depth |
| 0006 | SGLANG_M5_GDP_MXFP8: BF16 GDP projections -> MXFP8 at load | decode +14% c1, +10% c4 |

## Results (single card)
Long context (NIAH, all 9 hit 32K-1M on final defaults):
| Context | v0.3 TTFT | final TTFT |
|---|---|---|
| 256K | 25.8 s | 17.6-18.3 s |
| 512K | 74.9 s | 28.7-44.8 s (v0.4) |
| 1.03M | 223 s | 97-112 s |
Cold prefill 32K 15.5K tok/s, 128K 14.9K tok/s; 8K extend at 256K depth 11.1K tok/s.

Decode (bench/decode.py chat mix, 512 out, temp 1.0): c1 248-250 tok/s, c4 540, c8 708, c16 914-937, c32 1319-1335 aggregate.
Path to c1 250: v0.3 176 -> FR-Spec 220 -> MTP2 216/c4 503 -> MXFP8 GDP 249.

Neutral harness (bench/engine_bench.py, ~6.8K-token stdlib-code prompts, 1024 forced out, min_p 0.005):
| | c1 decode/stream | c1 total | c8 total | c32 total | c32 TTFT |
|---|---|---|---|---|---|
| code | 216-232 | 197-206 | 606 | 964 | 14.1 s |
| prose | 216 | 198 | 568 | 904 | 15.0 s |

Accuracy: GSM8K first 400, greedy, effort low: 94.75% (BF16 GDP) / 94.25% (MXFP8 GDP), within noise.
Robustness: 4x264K + 32 chat and 2x1.035M + 16 chat concurrently, 0 failures, no OOM.
HiCache: host restore exact (3/3), 200K prompt re-served in 0.2 s vs 14.5 s cold.

## Tried, not adopted
- MTP 3 steps: = MTP 2 at c1 with FR-Spec, worse at c4. Adaptive steps: no gain; OOMed at mem 0.90.
- FR-Spec 16K / 53K maps: = 32K.
- Chunked prefill 16384: no change. Draft window 8192: no-op (short prompts).
- --enable-mixed-chunk: c32 TTFT 14.1 -> 8.6 s but per-stream decode 53 -> 41 tok/s; knob for agent loads.
- b12x fused MoE: not wired into SGLang (needs FlashInfer fork PRs 591-593); deferred.

## Remaining hot spots (8K extend @256K, 705 ms GPU)
dense MXFP8 GEMMs 21%, indexer top-k 14% (~2x its read bound; fusing logits+top-k would remove both
the 1 GB/chunk logits write and read, largest win at 1M), MoE 19%, indexer logits 9%.

## vLLM comparison: blocked
Stock vLLM nightly (recipe's pinned digest) cannot load the model ("Mistral DSA requires MLA + MoE");
it needs the recipe's patches. Building the recipe image (fetches local-inference-lab/flashinfer
@cb71676c from GitHub, applies community patches) was refused by auto mode; needs user approval.
Published recipe numbers on Max-Q: c1 coding 180-183, c8 659-666, c32 1278-1287 tok/s.
