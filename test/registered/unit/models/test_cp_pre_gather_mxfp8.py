"""Unit tests for DeepseekV2MoE.cp_pre_gather_mxfp8 boundary eligibility (CPU-only)."""

import sys
from types import SimpleNamespace

import pytest
import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import maybe_stub_sgl_kernel

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

maybe_stub_sgl_kernel()

import sglang.kernels.ops.gemm.mxfp8_quant_dual as mxfp8_quant_dual_mod
import sglang.srt.layers.cp.interleave as cp_interleave_mod
import sglang.srt.models.deepseek_v2 as deepseek_v2
from sglang.kernels.ops.moe import fp8_block_decode_moe
from sglang.srt.layers.moe.topk import StandardTopKOutput

_HIDDEN = 256
_TOP_K = 8
_MAX_TOK = 32768


def _make_moe(max_tok: int = _MAX_TOK, quant_method=None):
    backend = SimpleNamespace(is_flashinfer_trtllm_mxfp8_decode=lambda: True)
    if quant_method is None:
        quant_method = SimpleNamespace(use_mxfp8=True)
    return SimpleNamespace(
        experts=SimpleNamespace(
            moe_runner_config=SimpleNamespace(inplace=False),
            runner_backend=backend,
            quant_method=quant_method,
            supports_routed_deferred_finalize=True,
        ),
        shared_experts=SimpleNamespace(gate_up_proj=object()),
        num_fused_shared_experts=0,
        _shared_expert_tp1=False,
        _fuse_shared_experts_inside_sbo=False,
        _enable_a2a_moe=False,
        gate=SimpleNamespace(e_score_correction_bias_vl=None),
        _effective_deferred_finalize_max_tokens=lambda: max_tok,
        _gate_and_topk=lambda x, *a: StandardTopKOutput(
            topk_weights=torch.zeros((x.shape[0], _TOP_K), dtype=torch.float32),
            topk_ids=torch.zeros((x.shape[0], _TOP_K), dtype=torch.int32),
            router_logits=None,
        ),
    )


def _install_stubs(monkeypatch, cp_size: int):
    calls = {"quant": 0, "gather": 0}

    def fake_quant(x: torch.Tensor):
        calls["quant"] += 1
        m, k = x.shape
        return (
            torch.empty((m, k), dtype=torch.float8_e4m3fn),
            torch.empty((m, k // 32), dtype=torch.uint8),
            torch.empty((m * (k // 32),), dtype=torch.uint8),
        )

    def fake_gather(x: torch.Tensor):
        calls["gather"] += 1
        return torch.empty((x.shape[0] * cp_size, *x.shape[1:]), dtype=x.dtype)

    monkeypatch.setattr(deepseek_v2, "_is_cuda", True)
    monkeypatch.setattr(deepseek_v2, "get_is_capture_mode", lambda: False)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(
        deepseek_v2, "get_parallel", lambda: SimpleNamespace(attn_cp_size=cp_size)
    )
    monkeypatch.setattr(
        deepseek_v2, "get_forward", lambda: SimpleNamespace(defer_moe_finalize=False)
    )
    monkeypatch.setattr(deepseek_v2, "accepts_mxfp8_swizzled_input", lambda _: True)
    monkeypatch.setattr(
        mxfp8_quant_dual_mod, "can_use_mxfp8_quant_dual", lambda _: True
    )
    monkeypatch.setattr(mxfp8_quant_dual_mod, "mxfp8_quant_dual", fake_quant)
    monkeypatch.setattr(cp_interleave_mod, "attn_cp_interleave_gather", fake_gather)
    return calls


@pytest.mark.parametrize(
    "cp_size,m_local",
    [
        (2, fp8_block_decode_moe.MAX_TOKENS // 2),
        (1, 512),
        (8, _MAX_TOK // 8 + 128),
        (4, 0),
        (4, 64),
        (4, 192),
    ],
    ids=[
        "cp2_total_eq_decode_max_tokens",
        "cp1_disabled",
        "cp8_exceeds_max_tokens",
        "m_local_zero",
        "m_local_64_unaligned",
        "m_local_192_unaligned",
    ],
)
def test_cp_pre_gather_mxfp8_rejects_ineligible_boundaries(
    monkeypatch, cp_size, m_local
):
    calls = _install_stubs(monkeypatch, cp_size)
    moe = _make_moe()
    x = torch.empty((m_local, _HIDDEN), dtype=torch.bfloat16)

    out = deepseek_v2.DeepseekV2MoE.cp_pre_gather_mxfp8(
        moe, x, SimpleNamespace(mm_inputs=None)
    )

    assert out is None
    assert calls["quant"] == 0
    assert calls["gather"] == 0


@pytest.mark.parametrize(
    "quant_method",
    [
        SimpleNamespace(use_mxfp8=False),
        object(),
    ],
    ids=[
        "mixed_precision_block_fp8_routed",
        "quant_method_missing_use_mxfp8",
    ],
)
def test_cp_pre_gather_mxfp8_rejects_non_mxfp8_routed_experts(
    monkeypatch, quant_method
):
    calls = _install_stubs(monkeypatch, cp_size=2)
    moe = _make_moe(quant_method=quant_method)
    x = torch.empty((256, _HIDDEN), dtype=torch.bfloat16)

    out = deepseek_v2.DeepseekV2MoE.cp_pre_gather_mxfp8(
        moe, x, SimpleNamespace(mm_inputs=None)
    )

    assert out is None
    assert calls["quant"] == 0
    assert calls["gather"] == 0


@pytest.mark.parametrize(
    "cp_size,m_local,max_tok,expected_total",
    [
        (2, 256, _MAX_TOK, 512),
        (4, 128, _MAX_TOK, 512),
        (8, 128, _MAX_TOK, 1024),
        (8, _MAX_TOK // 8, _MAX_TOK, _MAX_TOK),
        (8, _MAX_TOK // 8 + 128, 0, _MAX_TOK + 1024),
        (8, _MAX_TOK // 8 + 128, -1, _MAX_TOK + 1024),
    ],
    ids=[
        "cp2_m256",
        "cp4_m128",
        "cp8_m128",
        "cp8_m4096_eq_cap",
        "cp8_m4224_cap_zero",
        "cp8_m4224_cap_negative",
    ],
)
def test_cp_pre_gather_mxfp8_admits_above_decode_max_tokens(
    monkeypatch, cp_size, m_local, max_tok, expected_total
):
    assert expected_total > fp8_block_decode_moe.MAX_TOKENS
    calls = _install_stubs(monkeypatch, cp_size)
    moe = _make_moe(max_tok=max_tok)
    x = torch.empty((m_local, _HIDDEN), dtype=torch.bfloat16)

    out = deepseek_v2.DeepseekV2MoE.cp_pre_gather_mxfp8(
        moe, x, SimpleNamespace(mm_inputs=None)
    )

    assert out is not None
    assert out.shape == (expected_total, _HIDDEN)
    assert out.dtype == torch.bfloat16
    assert not out.is_contiguous()
    assert calls["quant"] == 1
    assert calls["gather"] == 5

    (full_q, full_sf_lin), shared_swz, full_topk = out._mxfp8_cp_pre
    assert full_q.shape == (expected_total, _HIDDEN)
    assert full_q.dtype == torch.float8_e4m3fn
    assert full_sf_lin.shape == (expected_total, _HIDDEN // 32)
    assert shared_swz.data is full_q
    assert shared_swz.scales.shape == (expected_total * (_HIDDEN // 32),)
    assert full_topk.topk_weights.shape == (expected_total, _TOP_K)
    assert full_topk.topk_ids.shape == (expected_total, _TOP_K)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
