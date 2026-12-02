"""Config-time override declarations for glm_loop."""

import importlib.util
import logging
from typing import Any

from sglang.srt.arg_groups.model_override_base import _register_for, resolving_view
from sglang.srt.runtime_context import get_platform

logger = logging.getLogger(__name__)

_PRIMS_TS_MIN_LOCAL_HEADS = 64
_PRIMS_TS_MLA_DIMS = (512, 64)


def _prims_ts_available() -> bool:
    try:
        return importlib.util.find_spec("flashinfer.attention.prims_ts") is not None
    except ModuleNotFoundError:
        return False


def _use_sm103_h64_prims_ts_prefill(cfg: Any, text_config: Any) -> bool:
    """Select Prims-TS for SM103 raw-FP8 GLM-Loop prefill when local heads >= 64.

    Prims-TS shares the 576B raw-FP8 KV layout with trtllm decode while fusing
    dual-bank softmax in one CuTe-DSL launch; on SM103 it beats trtllm at H>=64
    (attention-DP 4P/DEP) and trails at H<=16 (TP4/TP8).
    """
    platform = get_platform()
    if not (platform.is_sm100 and platform.device_sm == 103):
        return False
    if (
        cfg.kv_cache_dtype != "fp8_e4m3"
        or cfg.enable_unified_memory
        or cfg.enable_hisparse
        or cfg.enable_prefill_cp
        or cfg.disaggregation_mode == "decode"
    ):
        return False
    if cfg.dsa_decode_backend not in (None, "trtllm", "prims_ts"):
        return False
    kv_lora_rank = getattr(text_config, "kv_lora_rank", None)
    qk_rope_head_dim = getattr(text_config, "qk_rope_head_dim", None)
    if (kv_lora_rank, qk_rope_head_dim) != _PRIMS_TS_MLA_DIMS:
        return False
    num_heads = getattr(text_config, "num_attention_heads", None)
    if not isinstance(num_heads, int) or num_heads <= 0:
        return False
    tp_size = getattr(cfg, "tp_size", 1) or 1
    attn_dp_size = getattr(cfg, "attn_dp_size", 1) or 1
    if tp_size <= 0 or attn_dp_size <= 0 or tp_size % attn_dp_size != 0:
        return False
    prefill_head_tp = tp_size // attn_dp_size
    if num_heads // prefill_head_tp < _PRIMS_TS_MIN_LOCAL_HEADS:
        return False
    return _prims_ts_available()


def _is_hopper_sm90() -> bool:
    platform = get_platform()
    return platform.is_cuda and (platform.is_sm90 or platform.device_sm == 90)


@_register_for("GlmLoopForConditionalGeneration")
def _glm_loop_overrides(server_args: Any, hf_config: Any) -> dict:
    """Default a repeated loop onto a route its dual-bank read runs on.

    The generic DSA defaults pair an fp8 KV cache with mixed backends on
    Blackwell; a later cycle's two-bank merge runs on flashmla_sparse with a
    bf16 cache (or packed fp8 on Hopper SM90), or on trtllm/prims_ts with fp8
    on SM100/SM103. An explicit fp8 KV cache defaults to flashmla_sparse on
    SM90, and on SM100/SM103 defaults decode to trtllm and prefill to prims_ts
    on SM103 with >=64 local heads (trtllm otherwise). The window sub-pool of
    the hybrid SWA layout is sized at 0.1 of the full one. Explicit values are
    left alone; ``glm_loop_hook`` rejects unsupported ones.
    """
    from sglang.srt.configs.glm_loop import glm_loop_window_slots, is_glm_loop_config

    cfg = resolving_view(server_args)
    if not is_glm_loop_config(hf_config) or cfg.encoder_only:
        return {}
    text_config = hf_config.text_config
    if text_config.loop_cycles <= 1:
        return {}
    backend = (
        "trtllm"
        if cfg.kv_cache_dtype == "fp8_e4m3" and not _is_hopper_sm90()
        else "flashmla_sparse"
    )
    prefill_backend = (
        "prims_ts"
        if cfg.dsa_prefill_backend is None
        and _use_sm103_h64_prims_ts_prefill(cfg, text_config)
        else backend
    )
    overrides = {}
    if cfg.dsa_prefill_backend is None:
        overrides["dsa_prefill_backend"] = prefill_backend
        if prefill_backend == "prims_ts":
            logger.info(
                "Use prims_ts as DSA prefill backend on sm103 for "
                "GlmLoopForConditionalGeneration (local_heads>=%d)",
                _PRIMS_TS_MIN_LOCAL_HEADS,
            )
    if cfg.dsa_decode_backend is None:
        overrides["dsa_decode_backend"] = backend
    if cfg.kv_cache_dtype == "auto":
        overrides["kv_cache_dtype"] = "bfloat16"
    if (
        glm_loop_window_slots(hf_config) is not None
        and not cfg.disable_hybrid_swa_memory
        and cfg.swa_full_tokens_ratio is None
    ):
        # A window slot holds about a window plus a page per running request
        # and per cached prefix tail, far below a full slot; 0.1 is what the
        # reference deployment of this layout uses.
        overrides["swa_full_tokens_ratio"] = 0.1
    return overrides
