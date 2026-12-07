# AEON vLLM Ultimate 2026-12-07-v0.33.0-omni-dflash2-ngram-disk-qwen4

Local tag (not pushed to GHCR): `aeon-vllm-ultimate:2026-12-07-v0.33.0-omni-dflash2-ngram-disk-qwen4`
Base: `ghcr.io/aeon-7/aeon-vllm-ultimate:2026-11-25-v0.33.0-omni-dflash2-ngram-disk`
(sha256:4749bd06...), which is `2026-11-23-v0.33.0-omni-dflash2` + file-backed n-gram offload,
which is the 2026-11-13 v0.33.0-omni source build (vLLM 0.33.0 + aeon-v0.33.0 carries).

## What changed

Qwen4 MoE support: `model_type: qwen4_moe`, `Qwen4MoeForConditionalGeneration`
(for example `Qwen/Qwen4-35B-A3B`).

Qwen4 MoE is the release name of the qwen4_exp (Qwen3.8-Flash-Next) architecture. The
checkpoint's weight-name layout matches Flash-Next exactly (same 99 tensor-name patterns,
hyper-connections hc_count 4, GatedDeltaNet + QSA, PLE n-gram table split into 128 shards,
routed experts + shared expert, MTP, vision). Upstream's `vllm/vllm-openai:qwen4` image
(f247de72) also maps `Qwen4MoeForConditionalGeneration` to `vllm.models.qwen4_exp`. So the
port is an alias and protocol layer, not a model port, and no compiled code changes.
`patches/aeon-qwen4moe.patch` (Python only, 15 files):

- `transformers_utils/config.py`: qwen4_moe config adapter (it rewrites the model types to
  qwen4_exp / qwen4_exp_text / qwen4_exp_vision, the same as upstream).
- Arch alias in `model_executor/models/registry.py`, the `MODELS_CONFIG_MAP`
  (Qwen4Exp hybrid-cache contract plus the AEON dflash method), `config/engram.py`
  (`ple_layer_ids`, so `--engram-config` works, including the AEON file-backed `/ple` table)
  and the breakable CUDA-graph set in `config/vllm.py`.
- Native Qwen4 chat encoding: `tokenizer_mode=qwen4` becomes the default for this arch, with
  `renderers/qwen4.py` (upstream Qwen4Renderer adapted to the v0.33.0 renderer API). It calls
  the checkpoint's own `Qwen4Tokenizer.apply_chat_template`, so it needs `--trust-remote-code`.
- `parser/qwen4.py` plus the `qwen4` reasoning parser and `qwen4` tool parser (upstream).
  They handle `thinking=False` and `reasoning_effort="off"`, and a tool call opens only on
  the `<tool_call>` token.

Everything earlier is unchanged and gated again in the build: the versions and NCCL 2.31.2
gate, the registry (DFlash/DFlash2/DSpark), the AEON carries (NVFP4_AWQ, NaN scrub, UMA
clamp, align widening, reasoning_eos_policy), vllm-omni, the audio 24 kHz to 16 kHz resample
gate, mistral_common, thread_local and the NVFP4 KV layout. The DFlash2 qwen4_exp hook, the
file-backed PLE backend and its ENV defaults are checked too (`qwen4-moe/qwen4_gate.py`).

Diet: the final stage is `FROM scratch` + `COPY --from=patched / /`, so base + DFlash2 +
ngram-disk + qwen4 become one layer. The ENV is copied byte for byte from the base.

Known deviations from upstream: v0.33.0 has no `normalize_for_jinja` switch, so multi-part
text tool results are joined with newlines before the native encoder (upstream keeps them as
parts). Upstream also rejects client `return_dict`/`return_tensors` in chat_template_kwargs,
and v0.33.0 has no server-owned-kwarg check. Upstream-only qwen4_exp kernel work (mega_moe,
host_staged_embedding, qsa_hisparse/fp8/nvfp4, QSA QAT NVFP4 KV) is NOT ported, because it
needs the newer vLLM core.

## Serve (1 Spark, bf16, n-gram table on NVMe)

```sh
docker run -d --name qwen4 --gpus all --ipc host --shm-size 16g -p 8000:8000 \
  -v /models/Qwen4-35B-A3B:/model:ro -v /models/qwen4-ple:/ple \
  --entrypoint vllm aeon-vllm-ultimate:2026-12-07-v0.33.0-omni-dflash2-ngram-disk-qwen4 \
  serve /model --trust-remote-code --language-model-only --engram-config '{"cpu_offload":true}' \
  --gpu-memory-utilization 0.72 --max-model-len 32768 --max-num-seqs 16 --enable-prefix-caching \
  --reasoning-parser qwen4 --tool-call-parser qwen4 --enable-auto-tool-choice \
  --override-generation-config '{"repetition_penalty":1.0}'
```

For LoRA, add `--enable-lora --max-lora-rank 8 --lora-modules name=/path`.

## Smoke (gb10-03, `qwen4-moe/smoke.sh`)

Results are in the PR thread.
