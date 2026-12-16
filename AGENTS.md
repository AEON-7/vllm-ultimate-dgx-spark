# AGENTS.md - AEON vLLM Ultimate (DGX Spark / Blackwell)

> **Current image (checked 2026-12-16):** `:latest` is `ghcr.io/aeon-7/aeon-vllm-ultimate:2026-12-15-v0.35.0-omni-dflash2-ngram-disk-qwen4-sm121-slim-attnin-lmfp8` (vLLM 0.35.0, digest `sha256:b6fefb133ea668ced7fdd276c5950cb0da07722870d95e53a2941d1540a9b95e`).

Instructions for autonomous agents (Claude Code, OpenAI Codex, Cursor,
Aider, custom harnesses) on how to **pull, configure, serve, and
benchmark** this container correctly on a DGX Spark.

## Current setup: Qwen4 on one DGX Spark

For Qwen4 models, follow [Qwen4 on DGX Spark (vLLM 0.35.0 image)](README.md#qwen4-on-dgx-spark-vllm-0350-image) in the README. It has the exact measured command. Full setup list (dedicated or shared single Spark, TP=2, TP=4, FP8, BF16), agent bring-up and troubleshooting: [AEON4 AGENTS.md](https://github.com/AEON-7/AEON4-35B-A3B-LIBERATED/blob/main/AGENTS.md).

- **Image:** `ghcr.io/aeon-7/aeon-vllm-ultimate:2026-12-15-v0.35.0-omni-dflash2-ngram-disk-qwen4-sm121-slim-attnin-lmfp8` (= `:latest`). vLLM 0.35.0 with the AEON fixes: DFlash2 speculative decoding, n-gram, upstream disk offload, Qwen4 support, SM121 (DGX Spark GB10), FP8 per-row lm heads. arm64 only.
- **Flagship model:** `AEON-7/AEON4-35B-A3B-LIBERATED-NVFP4`.
- **Drafter:** `incoai/Qwen4-35B-A3B-DFlash2`.
- **Recommended single-Spark config (S7):** `--gpu-memory-utilization 0.80`, `--max-num-seqs 64`, `--max-model-len 65536`, `--block-size 2304`, fitted DFlash schedule `[[1,1,6],[2,2,5],[3,3,4],[4,24,3],[25,64,2]]`, prefix caching on, `--moe-backend flashinfer_cutlass`, repetition_penalty 1.0, upstream disk offload (`--engram-config '{"disk_offload": true}'` with `AEON_PLE_FILE_DIR=` empty), `AEON_DRAFT_LMHEAD_FP8=1`, `AEON_TARGET_LMHEAD_FP8=1`.

### Measured: stock vLLM vs S7 on one GB10 (2026-12-16)

| Measured | Stock vLLM | S7 (AEON stack) |
|---|---|---|
| Single-stream decode, geomean over categories (tok/s) | 46.39 | 115.35 |
| Aggregate, 64 concurrent requests (tok/s) | 495.1 | 581.6 |
| Agentic single-stream, median (tok/s) | 46.81 | 246.83 |

- **Shared option (optional):** when the Spark also runs ComfyUI or other apps, use `--gpu-memory-utilization 0.55` and `--max-num-seqs 32` instead, all other flags unchanged. Disclaimer: performance and capacity are lower than the dedicated profile, to leave room for the other apps. Measured on gb10-01, 2026-12-16: about 49 GiB MemAvailable free at idle (dedicated about 17 GiB), at least 42 GiB under load (dedicated about 10-11 GiB), KV 676,295 tokens (dedicated 1,348,039), single-stream 113.28 tok/s (dedicated 115.35), 436.0 tok/s at 32 concurrent (dedicated 489.1). Details and command: [Shared option](README.md#qs-qwen4-shared). The dedicated S7 config stays the default.

**Multi-Spark (TP=2, TP=4):** We have not validated the new TP=2 and TP=4 configs yet. We plan to validate them by December 17, 2026.

## Hard requirements

- **Docker** with `nvidia-container-toolkit` configured
- **GPU**: NVIDIA GB10 (DGX Spark). This image is arm64 (aarch64) only.
- **Memory**: keep free unified memory; the watchdog floor is 8 GiB MemAvailable. Never run a node out of memory.

## Pull

```bash
docker pull ghcr.io/aeon-7/aeon-vllm-ultimate:2026-12-15-v0.35.0-omni-dflash2-ngram-disk-qwen4-sm121-slim-attnin-lmfp8
```

## Verify the image is healthy before serving

```bash
docker run --rm --gpus all --entrypoint python3 ghcr.io/aeon-7/aeon-vllm-ultimate:2026-12-15-v0.35.0-omni-dflash2-ngram-disk-qwen4-sm121-slim-attnin-lmfp8   -c "import vllm, torch; print('vllm:', vllm.__version__); print('torch:', torch.__version__); print('sm:', torch.cuda.get_device_capability())"
```

Expect `vllm:` to start with `0.35.0` and `sm: (12, 1)` on GB10.

## Earlier results (superseded)

The rest of the earlier version of this file held recipes for earlier builds (vLLM 0.27.1 era and older): the Qwen3.6 NVFP4 + DFlash + FP8 KV "canonical daily-driver" recipe, DSpark Markov-head speculation, MTP + NVFP4 KV, TurboQuant K8V4, B5 (Qwen3.8-27B + DFlash 2, then called the fastest single-node recipe measured), the dual-Spark TP=2 recipe over RoCE, the old benchmark recipe, and the vLLM-Omni 0.27.0rc1 appendix. Their commands are removed because `:latest` is now the 2026-12-15 vLLM 0.35.0 image and those setups have not been measured on it. The dated build notes are kept as history in the README ([History: earlier builds (changelog)](README.md#history-earlier-builds-changelog)) and in SOURCE.md.

Earlier numbers kept for reference, from those builds: B5 DFlash2 n=7 on Qwen3.8-27B measured 37 tok/s aggregate at c=1 and 322 at c=64 (n=3: 24 and 416), 3.39x the no-drafter baseline single-stream and 1.41x at 64 concurrent. The earlier dual-Spark TP=2 note measured cross-node CUDA graphs at +26% single-stream (33.7 vs 26.7 tok/s) versus eager.

## License + provenance

- vLLM Apache-2.0, PyTorch BSD-3-Clause, TurboQuant Apache-2.0, AEON patches MIT.
- Current image source: **vLLM v0.35.0 (`4cc0dd4`) plus the AEON carry series**, engine `0.35.0+aeon.sm121a`. Earlier builds: vLLM v0.27.1 compiled from source for sm_121a (`TORCH_CUDA_ARCH_LIST=12.1a`) as a 3-way merge that preserves the AEON spec-decode tree; carries open upstream PRs #44389 (Triton NVFP4 KV), #40898 (DFlash SWA), #41703 (Gemma-4 DFlash prefix-cache-safe) plus the in-tree DFlash high-concurrency fix (port of PR #43982). The earlier `:2026-06-04-pr44389` build pinned [`lesj0610/vllm@lesj/triton-nvfp4-kv-fork-20260602`](https://github.com/lesj0610/vllm/tree/lesj/triton-nvfp4-kv-fork-20260602) commit `e8c77b85` (historical).
- Patches + Dockerfile: [`AEON-7/vllm-ultimate-dgx-spark`](https://github.com/AEON-7/vllm-ultimate-dgx-spark).

## Support the work

Tips welcomed via the addresses in the README. No obligation; useful releases keep coming either way.
