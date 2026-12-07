"""AEON build gate: Qwen4 MoE (qwen4_moe / Qwen4MoeForConditionalGeneration) on qwen4_exp.
CPU only. Any failure exits 1."""
import json, os, sys, tempfile

FAIL = []
def gate(name):
    def deco(fn):
        try:
            print(f"[gate PASS] {name}: {fn()}")
        except Exception as e:  # noqa: BLE001
            print(f"[gate FAIL] {name}: {type(e).__name__}: {e}"); FAIL.append(name)
        return fn
    return deco

@gate("registry alias")
def _():
    from vllm.model_executor.models import ModelRegistry
    archs = set(ModelRegistry.get_supported_archs())
    need = {"Qwen4MoeForConditionalGeneration", "Qwen4ExpForConditionalGeneration",
            "Qwen4ExpMTP", "DFlash2DraftModel"}
    assert need <= archs, need - archs
    from vllm.model_executor.models.registry import _VLLM_MODELS
    assert _VLLM_MODELS["Qwen4MoeForConditionalGeneration"] == _VLLM_MODELS["Qwen4ExpForConditionalGeneration"]
    return "Qwen4Moe -> " + str(_VLLM_MODELS["Qwen4MoeForConditionalGeneration"])

@gate("arch tables")
def _():
    from vllm.model_executor.models.config import MODELS_CONFIG_MAP
    from vllm.config.engram import _NGRAM_LAYER_FIELDS
    from vllm.config.vllm import DEFAULT_BREAKABLE_CUDAGRAPH_ARCHITECTURES as B
    a = "Qwen4MoeForConditionalGeneration"
    assert MODELS_CONFIG_MAP[a] is MODELS_CONFIG_MAP["Qwen4ExpForConditionalGeneration"]
    assert _NGRAM_LAYER_FIELDS[a] == "ple_layer_ids" and a in B
    return "config map, engram ple_layer_ids, breakable cudagraph"

@gate("qwen4_moe config adapter")
def _():
    from vllm.transformers_utils.config import get_config
    d = tempfile.mkdtemp()
    cfg = {"architectures": ["Qwen4MoeForConditionalGeneration"], "model_type": "qwen4_moe",
           "text_config": {"model_type": "qwen4_moe_text", "hidden_size": 2048, "num_hidden_layers": 40,
                           "num_experts": 256, "num_experts_per_tok": 8, "hc_count": 4,
                           "split_ngram_parts": 128, "vocab_size": 248320},
           "vision_config": {"model_type": "qwen4_moe_vision", "depth": 27, "hidden_size": 1152}}
    json.dump(cfg, open(os.path.join(d, "config.json"), "w"))
    c = get_config(d, trust_remote_code=False)
    assert type(c).__name__ == "Qwen4ExpConfig", type(c)
    t = c.get_text_config()
    assert t.model_type == "qwen4_exp_text" and t.hidden_size == 2048 and t.split_ngram_parts == 128
    assert c.architectures == ["Qwen4MoeForConditionalGeneration"]
    return f"{type(c).__name__} text={type(t).__name__}"

@gate("qwen4 renderer/tokenizer/parsers")
def _():
    from vllm.renderers.registry import RENDERER_REGISTRY
    from vllm.renderers.qwen4 import Qwen4Renderer  # noqa: F401
    from vllm.parser.qwen4 import Qwen4Parser, qwen4_config
    from vllm.reasoning import ReasoningParserManager
    from vllm.tool_parsers import ToolParserManager
    r = ReasoningParserManager.get_reasoning_parser("qwen4")
    t = ToolParserManager.get_tool_parser("qwen4")
    qwen4_config(True); qwen4_config(False)
    return f"renderer ok; reasoning={r.__name__}; tool={t.__name__}"

@gate("previous overlays intact (dflash2, ngram-disk)")
def _():
    import inspect
    import vllm.models.qwen4_exp.nvidia.model as m
    assert "AEON DFlash2 capture" in inspect.getsource(m)
    import vllm.model_executor.models.config as mc
    assert "AEON: DFlash2 via the qwen4_exp aux-hidden-state hook" in inspect.getsource(mc)
    import vllm.models.qwen4_exp.common.aeon_ple_file as pf  # noqa: F401
    assert os.environ.get("AEON_PLE_FILE_DIR") == "/ple"
    return "DFlash2 hook, dflash method, PLE file backend, /ple env"

if FAIL:
    print("[aeon] QWEN4 GATES FAILED:", FAIL); sys.exit(1)
print("[aeon] qwen4 gates passed")
