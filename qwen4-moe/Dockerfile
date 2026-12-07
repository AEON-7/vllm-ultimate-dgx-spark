# syntax=docker/dockerfile:1
# AEON vLLM Ultimate 2026-12-07-v0.33.0-omni-dflash2-ngram-disk-qwen4
#
# Adds Qwen4 MoE (model_type qwen4_moe, Qwen4MoeForConditionalGeneration, e.g.
# Qwen/Qwen4-35B-A3B) on top of the 2026-11-25 ngram-disk image. Every earlier layer is
# kept as is: vLLM 0.33.0 + the aeon-v0.33.0 carry series (NVFP4_AWQ, NaN scrub, UMA clamp,
# align widening, reasoning_eos_policy, ...), vllm-omni + audio extra + resample gate,
# turboquant, NCCL 2.31.2, DFlash2 for qwen4_exp, file-backed n-gram/PLE disk offload and its
# tuning defaults.
#
# Qwen4 MoE is the release name of the qwen4_exp (Flash-Next) architecture: same weight
# names, 128 n-gram shards, hyper-connections, GDN + QSA, MTP, vision. Upstream
# (vllm/vllm-openai:qwen4, f247de72) maps the arch to vllm.models.qwen4_exp too. So the port
# is a small alias + config adapter + native-chat-encoder layer, not a model port:
# patches/aeon-qwen4moe.patch. No compiled code changes.
#
# Build context: repo root.  docker build -f qwen4-moe/Dockerfile -t <tag> .
ARG BASE=ghcr.io/aeon-7/aeon-vllm-ultimate:2026-11-25-v0.33.0-omni-dflash2-ngram-disk
FROM ${BASE} AS patched
SHELL ["/bin/bash", "-o", "pipefail", "-c"]
COPY patches/aeon-qwen4moe.patch /opt/aeon/patches/aeon-qwen4moe.patch
COPY qwen4-moe/qwen4_gate.py /opt/aeon/gates/qwen4_gate.py
RUN cd /opt/venv/lib/python3.12/site-packages \
    && patch -p1 --forward --no-backup-if-mismatch -r - < /opt/aeon/patches/aeon-qwen4moe.patch \
    && python -m compileall -q vllm/config vllm/model_executor/models/registry.py \
         vllm/model_executor/models/config.py vllm/transformers_utils/config.py \
         vllm/renderers vllm/parser vllm/reasoning vllm/tool_parsers vllm/tokenizers
# Gates: the original v0.33.0 runtime gates (versions, NCCL, registry, AEON carries,
# vllm-omni, audio 24k->16k resample, mistral_common), thread_local, NVFP4 KV layout, plus
# the new qwen4 gate. Any failure fails the build.
RUN mkdir -p /tmp/cuda-stub && ln -s /usr/local/cuda/lib64/stubs/libcuda.so /tmp/cuda-stub/libcuda.so.1 \
    && LD_LIBRARY_PATH=/tmp/cuda-stub python /opt/aeon/gates/gates.py \
    && python /opt/aeon/gates/thread_local_gate.py \
    && LD_LIBRARY_PATH=/tmp/cuda-stub python /opt/aeon/gates/nvfp4_kv_layout_gate.py \
    && LD_LIBRARY_PATH=/tmp/cuda-stub python /opt/aeon/gates/qwen4_gate.py \
    && rm -rf /tmp/cuda-stub /root/.cache /tmp/* \
    && find /opt/venv/lib/python3.12/site-packages/vllm -name "*.orig" -o -name "*.rej" | (! grep .)

# Diet: flatten base + DFlash2 + ngram-disk + qwen4 overlays into ONE layer, so files that
# overlays replaced are stored once and the image has no stacked history.
FROM scratch
COPY --from=patched / /
# Same environment as the base image, byte for byte (docker image inspect .Config.Env).
ENV PATH="/opt/venv/bin:/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin" \
    NVARCH="sbsa" \
    NVIDIA_REQUIRE_CUDA="cuda>=13.0 brand=unknown,driver>=535,driver<536 brand=grid,driver>=535,driver<536 brand=tesla,driver>=535,driver<536 brand=nvidia,driver>=535,driver<536 brand=quadro,driver>=535,driver<536 brand=quadrortx,driver>=535,driver<536 brand=nvidiartx,driver>=535,driver<536 brand=vapps,driver>=535,driver<536 brand=vpc,driver>=535,driver<536 brand=vcs,driver>=535,driver<536 brand=vws,driver>=535,driver<536 brand=cloudgaming,driver>=535,driver<536 brand=unknown,driver>=550,driver<551 brand=grid,driver>=550,driver<551 brand=tesla,driver>=550,driver<551 brand=nvidia,driver>=550,driver<551 brand=quadro,driver>=550,driver<551 brand=quadrortx,driver>=550,driver<551 brand=nvidiartx,driver>=550,driver<551 brand=vapps,driver>=550,driver<551 brand=vpc,driver>=550,driver<551 brand=vcs,driver>=550,driver<551 brand=vws,driver>=550,driver<551 brand=cloudgaming,driver>=550,driver<551 brand=unknown,driver>=565,driver<566 brand=grid,driver>=565,driver<566 brand=tesla,driver>=565,driver<566 brand=nvidia,driver>=565,driver<566 brand=quadro,driver>=565,driver<566 brand=quadrortx,driver>=565,driver<566 brand=nvidiartx,driver>=565,driver<566 brand=vapps,driver>=565,driver<566 brand=vpc,driver>=565,driver<566 brand=vcs,driver>=565,driver<566 brand=vws,driver>=565,driver<566 brand=cloudgaming,driver>=565,driver<566 brand=unknown,driver>=570,driver<571 brand=grid,driver>=570,driver<571 brand=tesla,driver>=570,driver<571 brand=nvidia,driver>=570,driver<571 brand=quadro,driver>=570,driver<571 brand=quadrortx,driver>=570,driver<571 brand=nvidiartx,driver>=570,driver<571 brand=vapps,driver>=570,driver<571 brand=vpc,driver>=570,driver<571 brand=vcs,driver>=570,driver<571 brand=vws,driver>=570,driver<571 brand=cloudgaming,driver>=570,driver<571 brand=unknown,driver>=575,driver<576 brand=grid,driver>=575,driver<576 brand=tesla,driver>=575,driver<576 brand=nvidia,driver>=575,driver<576 brand=quadro,driver>=575,driver<576 brand=quadrortx,driver>=575,driver<576 brand=nvidiartx,driver>=575,driver<576 brand=vapps,driver>=575,driver<576 brand=vpc,driver>=575,driver<576 brand=vcs,driver>=575,driver<576 brand=vws,driver>=575,driver<576 brand=cloudgaming,driver>=575,driver<576" \
    NV_CUDA_CUDART_VERSION="13.0.96-1" \
    CUDA_VERSION="13.0.2" \
    LD_LIBRARY_PATH="/usr/local/nvidia/lib:/usr/local/nvidia/lib64:/usr/local/cuda/lib64" \
    NVIDIA_VISIBLE_DEVICES="all" \
    NVIDIA_DRIVER_CAPABILITIES="compute,utility" \
    DEBIAN_FRONTEND="noninteractive" \
    PIP_DEFAULT_TIMEOUT="300" \
    PIP_RETRIES="8" \
    PIP_NO_CACHE_DIR="1" \
    PIP_DISABLE_PIP_VERSION_CHECK="1" \
    VIRTUAL_ENV="/opt/venv" \
    CUDA_HOME="/usr/local/cuda" \
    TRITON_PTXAS_PATH="/usr/local/cuda/bin/ptxas" \
    TORCH_CUDA_ARCH_LIST="12.1a" \
    VLLM_ENABLE_CUDA_COMPATIBILITY="0" \
    AEON_PLE_FILE_DIR="/ple" \
    AEON_PLE_FILE_HINT="willneed" \
    AEON_PLE_FILE_RSS_BUDGET_GB="0" \
    VLLM_ALLOW_LONG_MAX_MODEL_LEN="1"
WORKDIR /
SHELL ["/bin/bash", "-o", "pipefail", "-c"]
ENTRYPOINT ["/bin/bash"]
LABEL org.opencontainers.image.source="https://github.com/AEON-7/vllm-ultimate-dgx-spark" \
      org.opencontainers.image.documentation="https://github.com/AEON-7/vllm-ultimate-dgx-spark" \
      org.opencontainers.image.title="AEON vLLM Ultimate" \
      org.opencontainers.image.vendor="AEON-7" \
      org.opencontainers.image.licenses="Apache-2.0" \
      org.opencontainers.image.version="2026-12-07-v0.33.0-omni-dflash2-ngram-disk-qwen4" \
      org.opencontainers.image.created="2026-12-07" \
      org.opencontainers.image.description="AEON vLLM Ultimate v0.33.0 (DGX Spark sm_121a) + DFlash2 + file-backed n-gram/PLE disk offload + Qwen4 MoE (qwen4_moe)" \
      ai.aeon.hardware="NVIDIA DGX Spark GB10 sm_121a" \
      ai.aeon.vllm_base="vLLM v0.33.0 + aeon-v0.33.0 carry series (6 commits)" \
      ai.aeon.overlays="dflash2-qwen4exp, ngram-disk, qwen4moe"
