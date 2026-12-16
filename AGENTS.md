# AGENTS.md - AEON vLLM Ultimate (DGX Spark / Blackwell)

> **Current image (checked 2026-12-16):** `:latest` is `ghcr.io/aeon-7/aeon-vllm-ultimate:2026-12-15-v0.35.0-omni-dflash2-ngram-disk-qwen4-sm121-slim-attnin-lmfp8` (vLLM 0.35.0, digest `sha256:b6fefb133ea668ced7fdd276c5950cb0da07722870d95e53a2941d1540a9b95e`).

Instructions for autonomous agents (Claude Code, OpenAI Codex, Cursor,
Aider, custom harnesses) on how to **pull, configure, serve, and
benchmark** this container correctly on a DGX Spark.

<a id="decision-dedicated-default-or-shared-hosting"></a>
## Decision: dedicated (default) or shared hosting

For Qwen4 models on one DGX Spark, the dedicated S7 config is the default. Before you start a server, decide whether the owner needs memory on this Spark for other apps.

1. Ask the owner: "Does this Spark also need to run other apps, such as ComfyUI, image or video generation, or other models, and do you need memory left free for them?"
2. Check what is using the GPU and how much memory is free:

```bash
nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv
free -g | awk '/Mem:/{print "mem_avail_gib="$7}'
```

3. Use the [shared hosting recipe](#shared-hosting-recipe) below only if the owner says they need memory for other apps on the same Spark, or if the owner says the free memory is too low for them. Also offer it if ComfyUI or another big GPU program is listed and the owner wants to keep it running. Otherwise use the dedicated S7 config.
4. If the owner is considering shared, or you are about to choose shared, first tell the owner the tradeoffs. Say this:

> "The default setup gives this model the whole Spark. If you need memory on this Spark for other apps, such as ComfyUI, image or video generation, or other models, I can use the shared hosting profile instead. The tradeoffs, measured on gb10-01 on 2026-12-16: the KV cache is about half as large (676,295 vs 1,348,039 tokens, room for about 10 full 64k-token requests instead of about 20). Single-stream speed is very slightly lower (113.3 vs 115.4 tok/s). At 32 concurrent requests it is about 11% lower (436 vs 489 tok/s), and the first token under that heavy load is slower (3.9 s vs 0.5 s). It runs at most 32 requests at once instead of 64. In return, it leaves about 49 GiB of memory free at idle and about 42 GiB under load, against about 17 GiB and 10 GiB for the default. Please keep the other apps well under about 30 GiB in total. Do you want the shared profile, or the default dedicated setup?"

5. Wait for the owner's answer. Use shared only if the owner agrees. If the owner does not answer or prefers the default, use dedicated. Do not stop ComfyUI or any other program without the owner's OK.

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

<a id="shared-hosting-recipe"></a>
### Shared hosting recipe (optional): one DGX Spark that also runs ComfyUI or other apps

> **Disclaimer: shared profile.** Use this only when the Spark also runs other apps, such as ComfyUI, and the owner agreed after hearing the tradeoffs in [Decision: dedicated (default) or shared hosting](#decision-dedicated-default-or-shared-hosting). Performance and capacity are lower than the dedicated profile, to leave room for the other apps. The dedicated S7 config stays the default.

The shared profile is the dedicated S7 command with two changes: `--gpu-memory-utilization 0.55` instead of 0.80, and `--max-num-seqs 32` instead of 64. Everything else is the same, including `--max-model-len 65536`.

| Measured (gb10-01, 2026-12-16) | Dedicated S7 (default) | **Shared** |
|---|---|---|
| util / max-num-seqs | 0.80 / 64 | **0.55 / 32** |
| KV cache (tokens) | 1,348,039 | **676,295** (about 10 full 65,536-token requests) |
| Single-stream decode, geomean over 7 categories (tok/s) | 115.35 | **113.28** |
| Aggregate, 32 concurrent requests (tok/s) | 489.1 | **436.0** |
| Median first token at 32 concurrent requests (s) | 0.53 | **3.91** |
| Max concurrent requests | 64 | **32** |
| Free unified memory, idle / lowest under load (GiB) | 16.8 / 10.2 | **48.9 / 42.3** |

1. **Set the variables.**

```bash
export AEON_IMAGE="ghcr.io/aeon-7/aeon-vllm-ultimate:2026-12-15-v0.35.0-omni-dflash2-ngram-disk-qwen4-sm121-slim-attnin-lmfp8"
export MODEL_DIR="$HOME/aeon-models/AEON4-35B-A3B-LIBERATED-NVFP4"
export DRAFT_DIR="$HOME/aeon-models/Qwen4-35B-A3B-DFlash2"
export PORT=8000
```

2. **Check the hardware and download the model and the drafter** as in [QuickStart: Qwen4 models on one DGX Spark](README.md#quickstart-qwen4-models-on-one-dgx-spark), steps 2 to 4.

3. **Start the server (shared profile).**

```bash
docker run -d --name aeon4 --restart unless-stopped --gpus all --ipc host --shm-size 16g \
  -p "$PORT":8000 \
  -v "$MODEL_DIR":/model:ro \
  -v "$DRAFT_DIR":/draft:ro \
  -e AEON_DRAFT_LMHEAD_FP8=1 -e AEON_TARGET_LMHEAD_FP8=1 -e AEON_PLE_FILE_DIR= \
  --entrypoint vllm "$AEON_IMAGE" \
  serve /model --served-model-name aeon4 --trust-remote-code \
    --gpu-memory-utilization 0.55 --max-model-len 65536 \
    --max-num-seqs 32 --max-num-batched-tokens 16384 \
    --enable-prefix-caching --moe-backend flashinfer_cutlass \
    --reasoning-parser qwen4 --enable-auto-tool-choice --tool-call-parser qwen4 \
    --override-generation-config '{"repetition_penalty":1.0}' \
    --host 0.0.0.0 --port 8000 --async-scheduling --block-size 2304 \
    --engram-config '{"disk_offload": true}' \
    --speculative-config '{"method":"dflash","model":"/draft","num_speculative_tokens":6,"num_speculative_tokens_per_batch_size":[[1,1,6],[2,2,5],[3,3,4],[4,24,3],[25,64,2]],"quantization":"fp8"}'
```

   Expect: one 64-character container id.

4. **Wait until healthy, then send a test message** as in the README QuickStart, steps 6 and 7. Expect `READY`, then `AEON4 online`.

5. **Check free memory.**

```bash
free -g | awk '/Mem:/{print "mem_avail_gib="$7}'
docker logs aeon4 2>&1 | grep "GPU KV cache size"
```

   Expect: `mem_avail_gib` around 49 with nothing else running (measured 48.9), and lower while the other apps use memory. It must stay 8 or more. `GPU KV cache size` is about 675,000 tokens (measured 674,474 to 676,295).

6. **Tell the owner** the server is ready at `http://<this-host>:8000/v1`, model name `aeon4`, and that this is the shared profile: performance and capacity are lower than the dedicated profile, to leave room for the other apps. At most 32 requests run at once. Keep the other apps well under about 30 GiB in total.

Stop: `docker rm -f aeon4`. Full step-by-step shared setup with troubleshooting: [AEON4 AGENTS.md, Setup SHARED](https://github.com/AEON-7/AEON4-35B-A3B-LIBERATED/blob/main/AGENTS.md#shared). More detail: [Shared option in the README](README.md#qs-qwen4-shared).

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
