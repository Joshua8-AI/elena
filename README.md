# Elena

A tuned [SGLang](https://github.com/sgl-project/sglang) build that serves Mistral 5 Nano,
[mistralai/NemoChonk-Nano-95B-A7B-Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview),
on a single RTX PRO 6000 Blackwell (96 GB, SM120) with docker compose. It uses Mistral's own
checkpoint: MXFP4 routed experts and MXFP8 dense layers, no requantization.

This repository is version **0.9**. Its twin sister [Vera](https://github.com/Joshua8-AI/vera)
is the same model on the same card with vLLM; we built her to have something to measure Elena
against.

## Credit

Elena follows **John Pezzulli's** [Penny Royal](https://github.com/jpezzulli/sglang-rtxpro6000):
pick one model and one GPU, then tune every kernel choice, memory budget and default for exactly
that pair. It is the third build of ours in that style, after
[Elsa](https://github.com/jhsmith409/sglang-elsa) and [Elise](https://github.com/Joshua8-AI/elise).

It starts from the Day-0 `lmsysorg/sglang:mistral5` image. The routed experts run on the b12x
fused MoE kernels from [local-inference-lab/flashinfer](https://github.com/local-inference-lab/flashinfer)
(commit `cb71676c` plus its pull requests 591, 592 and 593), the same kernels and pull requests that
**willyb23**'s vLLM recipe,
[NemoChonk-Nano-95B-RTX-PRO-6000-vLLM](https://huggingface.co/willyb23/NemoChonk-Nano-95B-RTX-PRO-6000-vLLM),
uses. That recipe is also where Vera starts.

## What it does

Measured 2026-12-18 and 19 on one RTX PRO 6000 **Max-Q** (300 W). `results/ab.log` holds every run.
The Day-0 image does not start on this card (its linear-attention layers have no SM120 kernels),
so the first column is the first version that ran.

|                                   | 0.3 (first to run) | 0.5      | **0.8**          |
|-----------------------------------|-------------------:|---------:|-----------------:|
| context                           | 1,048,576          | 1,048,576 | **1,048,576**   |
| KV cache on the GPU, tokens       | 1.71M (BF16)       | 2.26M (FP8) | **2.21M (FP8)** |
| prefill, cold 32K prompt (tok/s)  | 14.8K              | 15.5K    | **16.4–16.8K**   |
| prefill, cold 128K prompt         | 12.5K              | 14.9K    | **15.9–16.2K**   |
| prefill, 8K added to a 256K context | 7.6K             | 11.1K    | **11.6–11.7K**   |
| cold ~1M-token prompt             | 223 s              | 108.9 s  | **105.5 s**      |
| decode, 1 request (tok/s)         | 176                | 248      | **251–255**      |
| decode, 4 requests, aggregate     | 428                | 543      | **560–578**      |
| decode, 32 requests, aggregate    | –                  | 1,335    | **1,480**        |
| GSM8K, first 400, greedy          | –                  | 94.25%   | **95.00%**       |

Needle-in-a-haystack retrieval hits at every depth from 32K to 1M tokens. The card sits at its
300 W limit during long prefill, so a 600 W card should read long prompts faster.

Against Vera (vLLM, tuned): Elena is faster on decode at 1 to 16 requests, level at 32, faster at
reading new turns into a long context, and within 2–4% on cold 32K prompts. Vera holds more KV
(2.79M tokens). Both engines accept the same number of draft tokens per step (about 1.9–2.0).

## How it gets there

`build/Dockerfile` applies `patches/` to the pinned Day-0 image. Each patch with a switch is on by
default; set the variable to `0` to compare against the stock path.

| patch | variable | effect (measured) |
|---|---|---|
| `0001` + `gdp_sm120.py` | – | linear-attention (GDP) kernels for SM120: chunked prefill on FlashInfer's GDR kernel, Triton recurrent decode/verify. Required to start; the chunked path is 12x the recurrent one |
| `0002` | – | `min_p` allowed with MTP, so Mistral's recommended sampling does not return 400 |
| `0003`, `0005` + `dsa_mqa_logits_sm120.py` | `SGLANG_DSA_SM120_TRITON_LOGITS` | sparse-attention indexer scores at its real 4 heads instead of 32 padded ones: 407 → 63 ms per 8K chunk at 256K depth |
| `0004` + `mtp_last_row.py` | `SGLANG_M5_MTP_LAST_ROW` | the draft layer's prompt pass computes attention for each request's last row only: −176 ms per 8K chunk at 256K depth |
| `0006` | `SGLANG_M5_GDP_MXFP8` | GDP projections BF16 → MXFP8 at load: decode +14% (1 request), +10% (4) |
| `0008` + `m5_b12x_moe.py` | `SGLANG_M5_B12X_MOE` | routed experts on the b12x fused MoE (MXFP4 weights × MXFP8 activations, clamped squared ReLU): prefill +5–8%, 32-request decode +11% |
| `0009` | `SGLANG_M5_EFFORT_ALIAS` | `reasoning_effort` values the model does not define map to the nearest one it does (`none`/`minimal` → `low`, `medium` → `high`, `xhigh` → `max`) instead of returning 400, so clients written for other servers work unchanged |

Flags (`config/start.sh`, each an `.env` knob): FP8 KV cache, 32 running requests, MTP with
2 draft steps, a 32K FR-Spec hot-token map for the draft head (+25% single-request decode),
chunked prefill 8192, and a 48 GB HiCache tier in host RAM that serves an evicted 200K-token
prefix back in 0.2 s instead of 14.5 s. The header of `docker-compose.yml` also lists what was
tried and dropped.

## Run it

Needs an RTX PRO 6000 Blackwell (or another 96 GB SM120 card), the NVIDIA container runtime,
about 60 GB of free host RAM for HiCache (`HICACHE_GB=0` turns it off) and ~70 GB of disk.

```bash
# 1. model weights (Mistral's MXFP4/MXFP8 checkpoint)
uvx --from 'huggingface_hub[hf_xet]' hf download mistralai/NemoChonk-Nano-95B-A7B-Preview --local-dir model

# 2. settings: GPU, model path, admin key
cp .env.example .env        # then edit

# 3. image (fetches the b12x kernels from GitHub; nothing is compiled)
docker compose build

# 4. serve (OpenAI-compatible, model name mistral5-nano)
docker compose up -d
```

First start takes about 90 seconds plus a one-time kernel compile. The server has no API key and
listens on `127.0.0.1:30000` unless `.env` says otherwise. Thinking is on by default with short
traces; send `reasoning_effort` (`low`, `high` or `max`, the values the model defines; `none`, `minimal`,
`medium` and `xhigh` are mapped onto them) to change it per request.
Vision and tool calls work.

## Capping the model's thinking

Mistral 5 Nano always reasons before it answers, and on long documents it can use up the whole
output limit without answering. SGLang can cap it, but **out of the box it accepts a budget and
ignores it, with no error.** For this model it needs both `--enable-strict-thinking` and
`SGLANG_MAX_THINK_TOKENS`; the flag alone changes nothing. Set `THINK_BUDGETS=1` in `.env` to turn on
both, restart, and send a budget with the request:

```json
{"model": "mistral5-nano", "messages": [...], "max_tokens": 16384, "custom_params": {"thinking_budget": 1500}}
```

Measured 2026-12-21, one run per setting (`results/thinking-budget-20261221.md`):

- 32 review questions on 24K–69K-word documents, no budget: 21 used all 16,384 tokens and gave no
  answer. With a budget of 1,500 or 3,000: 48 of 48 answered.
- A tight budget costs accuracy. On 80 hard MATH-500 questions: 67 correct at 150 tokens against 79
  with no budget (low effort); 74 at 1,024 against 79 (high effort).
- Keep `max_tokens` as well. Now and then the model goes on reasoning in the visible answer.

It is off by default because we have not measured what it does to speed. To check a server, send a
hard question with a budget of 64 and read `usage.completion_tokens_details.reasoning_tokens`: 65
means it works.

## Layout

| path | contents |
|---|---|
| `docker-compose.yml` | the production configuration, with the reasoning in its header |
| `config/` | `start.sh` (every flag, each an `.env` knob) and the FR-Spec hot-token map |
| `build/` | `Dockerfile`, the b12x pull-request diffs, and `vendor_b12xf.py`, which renames the b12x package so it can sit beside the older copy inside SGLang's FlashInfer |
| `patches/` | the patches and the new modules they import |
| `bench/` | `decode.py`, `prefill.py`, `niah.py`, `gsm8k.py`, `smoke.py`, `stress.py`, `ab.sh` (boot one variant and bench it), kernel checks against reference implementations, and profilers |
| `results/` | the A/B log and the comparison with Vera |

## License

Apache-2.0. The patches and modules are derived from SGLang (Apache-2.0); the b12x kernels are
fetched from local-inference-lab/flashinfer (Apache-2.0) at build time. The model has its own
license on its Hugging Face page.
