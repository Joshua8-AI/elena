#!/usr/bin/env bash
# Elena: Mistral 5 Nano SGLang launch (mounted read-only at /config). Knobs come from the
# environment (docker-compose.yml passes .env through); EXTRA_ARGS is appended verbatim.
set -euo pipefail
HICACHE_GB="${HICACHE_GB:-48}"
if [ "$HICACHE_GB" != 0 ]; then
  HICACHE_ARGS="--enable-hierarchical-cache --hicache-size=$HICACHE_GB --hicache-write-policy=write_through --hicache-io-backend=kernel --hicache-mem-layout=page_first"
else
  HICACHE_ARGS=""
fi
args=(
  --model-path=/model
  --served-model-name=mistral5-nano
  --tp-size=1
  --context-length="${CTX:-1048576}"
  --mem-fraction-static="${MEM_FRAC:-0.87}"
  # deep_gemm: native MXFP4 experts on SM120 (triton dequantizes to BF16 = OOM).
  --moe-runner-backend="${MOE_BACKEND:-deep_gemm}"
  # SM120: trtllm_mha sparse MQA has no SM120 kernels; any other backend selects
  # Mistral5DsaTritonBackend (Triton sparse-MQA over this dense backend).
  --attention-backend="${ATTN_BACKEND:-flashinfer}"
  # FP8 KV: same speed as BF16 on this path (flashinfer/Triton DSA), pool 1.6M -> 2.6M tokens.
  --kv-cache-dtype="${KV_DTYPE:-fp8_e4m3}"
  --speculative-algorithm=NEXTN
  # MTP 2 steps: = 3 steps at c1 with FR-Spec, +8% at c4 (results/ab.log).
  --speculative-num-steps="${MTP_STEPS:-2}"
  --speculative-eagle-topk=1
  --speculative-num-draft-tokens="$(( ${MTP_STEPS:-2} + 1 ))"
  # FR-Spec: self-distilled 32K hot-token map for the draft lm_head (c1 176 -> 220 tok/s, +25%).
  --speculative-token-map="${TOKEN_MAP:-/config/frspec-hot-32k.pt}"
  --reasoning-parser=mistral
  --tool-call-parser=mistral
  --max-running-requests="${MAX_RUNNING:-32}"
  --chunked-prefill-size="${CHUNK:-8192}"
  # HiCache host-RAM tier: KV pages and GDP states of evicted prefixes kept in
  # host memory. Verified exact on DSA/GDP restore (bench/hicache_check.py: 3/3 identical).
  # HICACHE_GB=0 disables.
  ${HICACHE_ARGS:+$HICACHE_ARGS}
  --sleep-on-idle
  --enable-metrics
  --admin-api-key="${ADMIN_KEY:?set ADMIN_KEY in .env}"
  --watchdog-timeout=1800
  --host=0.0.0.0
  --port=30000
)
# Per-request thinking budgets (README.md). For this model SGLang enforces them only with BOTH the flag
# and SGLANG_MAX_THINK_TOKENS >= 0; with either missing it ignores a budget without an error. The
# variable is also a server-wide cap, so the default is a number no request reaches.
if [ "${THINK_BUDGETS:-0}" = 1 ]; then
  args+=(--enable-strict-thinking)
  export SGLANG_MAX_THINK_TOKENS="${MAX_THINK_TOKENS:-1000000}"
fi
# shellcheck disable=SC2206
extra=(${EXTRA_ARGS:-})
echo "launch: ${args[*]/--admin-api-key=*/--admin-api-key=<redacted>} ${extra[*]}"
exec python3 -m sglang.launch_server "${args[@]}" "${extra[@]}"
