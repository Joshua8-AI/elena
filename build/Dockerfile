# Elena: Mistral 5 Nano (mistralai/NemoChonk-Nano-95B-A7B-Preview) on SGLang for one
# RTX PRO 6000 Blackwell (SM120). See README.md and the docker-compose.yml header.
#
# Stage 1: the b12x MoE kernels from local-inference-lab/flashinfer @ cb71676c plus its
# pull requests 591, 592 and 593 (build/b12x/*.diff), the same source the vLLM recipe uses,
# renamed to the package b12xf by build/vendor_b12xf.py. Python only, nothing compiled.
FROM python:3.12-slim AS b12x
ARG FI_COMMIT=cb71676c433358f8b91d6ca1a12a052e9c7a73c1
RUN apt-get update -qq && apt-get install -y -qq --no-install-recommends curl patch ca-certificates >/dev/null
COPY build/b12x /tmp/b12x
COPY build/vendor_b12xf.py /tmp/vendor_b12xf.py
RUN set -eu; mkdir /tmp/fi; \
    curl -fsSL "https://github.com/local-inference-lab/flashinfer/archive/${FI_COMMIT}.tar.gz" \
      | tar -xz -C /tmp/fi --strip-components=1 --wildcards \
        '*/flashinfer/experimental/b12x/*' '*/tests/experimental/b12x/*' '*/_flashinfer_device_constants.py' '*/_flashinfer_filelock.py'; \
    cd /tmp/fi; for p in /tmp/b12x/*.diff; do patch -p1 --fuzz=0 --no-backup-if-mismatch < "$p"; done; \
    cp -r flashinfer/experimental/b12x /b12xf; python3 /tmp/vendor_b12xf.py /b12xf /tmp/fi

# Stage 2: the Day-0 SGLang image for Mistral 5, pinned, plus the patches in patches/.
FROM lmsysorg/sglang:mistral5@sha256:2a8851e6d4ebc37acedaa249d0925a0aec593659f161e90671016309179ae690
# The image ships ~10K files mode 600 (root); the server runs as an unprivileged user.
RUN find /sgl-workspace /opt -xdev \( ! -perm -o+r -o \( -type d ! -perm -o+x \) \) -exec chmod a+rX {} +
ARG SRT=/sgl-workspace/sglang/python/sglang/srt
# GDP (gated delta product) kernels for SM120: chunked prefill + recurrent decode/verify.
COPY patches/gdp_sm120.py ${SRT}/layers/attention/linear/gdp_sm120.py
# DSA indexer logits at the real 4 heads (the stock path pads to 32 for DeepGEMM).
COPY patches/dsa_mqa_logits_sm120.py ${SRT}/layers/attention/dsa/dsa_mqa_logits_sm120.py
# MTP draft prompt extend: attention for each request's last row only.
COPY patches/mtp_last_row.py ${SRT}/layers/attention/mtp_last_row.py
# Routed experts on the b12x fused MoE (MXFP4 weights x MXFP8 activations).
COPY --from=b12x /b12xf /opt/sglang/lib/python3.12/site-packages/b12xf
COPY patches/m5_b12x_moe.py ${SRT}/layers/moe/m5_b12x_moe.py
COPY patches/*.patch /tmp/patches/
RUN cd /sgl-workspace/sglang && for p in /tmp/patches/*.patch; do git apply --verbose "$p" || exit 1; done \
 && chmod a+r ${SRT}/layers/attention/linear/gdp_sm120.py ${SRT}/layers/attention/dsa/dsa_mqa_logits_sm120.py \
              ${SRT}/layers/attention/mtp_last_row.py ${SRT}/layers/moe/m5_b12x_moe.py \
 && chmod -R a+rX /opt/sglang/lib/python3.12/site-packages/b12xf \
 && /opt/sglang/bin/python3 -m compileall -q /opt/sglang/lib/python3.12/site-packages/b12xf ${SRT}/layers/moe/m5_b12x_moe.py
