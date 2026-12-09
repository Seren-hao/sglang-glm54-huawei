"""Push-plane provider selection, fallback, and terminal residual ownership."""

import sys
from functools import partial
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from msgspec.structs import replace

from sglang.srt.layers.aux_hidden_states import AuxHiddenStateList
from sglang.srt.layers.layer_boundary import (
    NORM_QUANT_READOUT,
    PLAIN_ADD,
    Layout,
    UnreducedOutput,
)
from sglang.srt.layers.layer_boundary.fusions import custom_all_reduce_fusion as custom
from sglang.srt.layers.layer_boundary.fusions.moe_finalize import MoeDeferredFinalize
from sglang.srt.layers.layer_boundary.prepare import _run_entry, _update_read
from sglang.srt.layers.layer_boundary.residual import batch as residual_batch
from sglang.srt.layers.layer_boundary.residual.stream import ResidualStream
from sglang.srt.layers.layernorm import GemmaRMSNorm
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


def _norm(dtype=torch.bfloat16):
    return GemmaRMSNorm(8, eps=1e-6).to(dtype=dtype)


def _handoff(finish=None):
    return MoeDeferredFinalize(
        routed_output=torch.ones(4, 8, dtype=torch.bfloat16),
        expert_weights=torch.ones(2, 2),
        permuted_indices=torch.arange(4, dtype=torch.int32).view(2, 2),
        gated_shared_output=torch.ones(2, 8, dtype=torch.bfloat16),
        m=2,
        finish=finish or Mock(return_value=torch.ones(2, 8, dtype=torch.bfloat16)),
    )


@pytest.fixture
def provider(monkeypatch):
    """Real provider decisions with GPU kernels and process state replaced."""
    from sglang.srt import batch_invariant_ops

    group = SimpleNamespace(ranks=[0, 1, 2, 3])
    gates = SimpleNamespace(invariant=False, scattered=False, quant_comm=False)
    parallel = SimpleNamespace(tp_size=4, attn_tp_size=4, tp_group=group)
    monkeypatch.setattr(custom, "get_parallel", lambda: parallel)
    monkeypatch.setattr(
        custom,
        "get_exec",
        lambda: SimpleNamespace(
            comm=SimpleNamespace(enable_quant_communications=gates.quant_comm)
        ),
    )
    monkeypatch.setattr(
        custom,
        "get_attn_tp_context",
        lambda: SimpleNamespace(input_scattered=gates.scattered),
    )
    monkeypatch.setattr(custom, "is_in_breakable_cuda_graph", lambda: False)
    monkeypatch.setattr(
        batch_invariant_ops, "is_batch_invariant_mode_enabled", lambda: gates.invariant
    )
    monkeypatch.setattr(custom, "can_fuse_all_reduce", lambda m, h: True)
    plain = Mock(return_value=(torch.ones(2, 8), torch.full((2, 8), 2.0)))
    finalize = Mock(return_value=(torch.ones(2, 8), torch.full((2, 8), 3.0)))
    monkeypatch.setattr(custom.ar_fusion, "all_reduce_residual_norm", plain)
    monkeypatch.setattr(
        custom.ar_fusion, "moe_finalize_all_reduce_residual_norm", finalize
    )
    rows = Layout(frozenset())
    plan = SimpleNamespace(
        norm=_norm(),
        terminal=False,
        incoming_residual_rows=rows,
        fused_input_rows=lambda batch: rows,
    )
    batch = SimpleNamespace(
        forward_mode=ForwardMode.DECODE,
        can_run_tbo=False,
        input_ids=torch.zeros(2),
    )
    return SimpleNamespace(
        fusion=custom.CustomAllReduceFusion(hidden_size=8, defers_finalize=True),
        plan=plan,
        batch=batch,
        group=group,
        parallel=parallel,
        gates=gates,
        plain=plain,
        finalize=finalize,
    )


# Each gate is a batch the push-plane kernel would reduce wrongly or nondeterministically.


def test_attention_dp_declines_ffn_input_fusion(provider):
    """The FFN input sum stays inside one attention-TP group; under attention DP
    the TP plane spans groups whose rows hold different requests."""
    provider.parallel.attn_tp_size = 2
    assert provider.fusion.ffn_input_fusions(provider.plan) == ()


def test_declined_sum_completes_once_before_normal_read(provider):
    p = provider
    p.batch.forward_mode = ForwardMode.EXTEND
    finish = Mock(return_value=torch.ones(2, 8, dtype=torch.bfloat16))
    owed = UnreducedOutput(
        torch.zeros(2, 8, dtype=torch.bfloat16),
        group=SimpleNamespace(all_reduce=finish, ranks=p.group.ranks),
    )
    residual = torch.full((2, 8), 2.0, dtype=torch.bfloat16)

    def read(x, residual=None, post_residual_addition=None):
        updated = x + residual
        return updated * 2, updated

    # Keep the provider and entry path, replacing only the ordinary norm.
    p.plan.norm.forward = read
    result, updated = _run_entry(
        owed,
        residual,
        p.batch,
        p.plan.norm,
        is_plain_add=True,
        step=partial(
            _update_read,
            pre_move=None,
            enters_stack=False,
            read=NORM_QUANT_READOUT,
            update=PLAIN_ADD,
        ),
        carried_fusions=p.fusion.attn_input_fusions(p.plan),
    )
    assert finish.call_count == 1
    torch.testing.assert_close(result, torch.full_like(residual, 6))
    torch.testing.assert_close(updated, torch.full_like(residual, 3))
    p.plain.assert_not_called()
    p.finalize.assert_not_called()


def test_final_norm_capture_owns_the_updated_residual(provider):
    p = provider
    p.fusion.final_norm_eps = p.plan.norm.variance_epsilon
    finish = Mock()
    stream = ResidualStream(torch.zeros(2, 8, dtype=torch.bfloat16))
    output = stream.record(_handoff(finish), PLAIN_ADD)
    p.batch.residual_stream = stream
    captures = AuxHiddenStateList()
    result = residual_batch.final_norm(
        output,
        p.batch,
        p.plan.norm,
        finalize_norm=p.fusion,
        capture=captures.capture,
    )
    normed, updated = p.finalize.return_value
    assert result is normed
    assert p.batch.residual_stream is None
    finish.assert_not_called()
    assert len(captures) == 1
    torch.testing.assert_close(captures[0], updated)
    updated.zero_()
    torch.testing.assert_close(captures[0], torch.full_like(updated, 3))


@pytest.mark.parametrize("prefetch", [False, True])
def test_finalize_forwards_prefetch_metadata(provider, prefetch):
    p = provider
    handoff = replace(_handoff(), prefetch_metadata=prefetch)
    residual = torch.zeros(2, 8, dtype=torch.bfloat16)
    finalize, _ = p.fusion.attn_input_fusions(p.plan)
    finalize(handoff, residual, p.batch, None)
    p.finalize.assert_called_once()
    assert p.finalize.call_args.kwargs["prefetch_metadata"] is prefetch


def test_attn_input_fp8_is_scoped_to_published_tensor():
    normed_a = torch.zeros(2, 8, dtype=torch.bfloat16)
    normed_b = torch.zeros(2, 8, dtype=torch.bfloat16)
    res_a = torch.zeros(2, 8, dtype=torch.bfloat16)
    res_b = torch.zeros(2, 8, dtype=torch.bfloat16)
    quant_a = (torch.ones(2, 8), torch.ones(2, 1))
    quant_b = (torch.full((2, 8), 2.0), torch.full((2, 1), 2.0))

    out_a, _ = custom._publish((normed_a, res_a, quant_a[0], quant_a[1]))
    out_b, _ = custom._publish((normed_b, res_b, quant_b[0], quant_b[1]))

    # Publishing a second tensor does not clobber the first tensor's attachment,
    # and taking consumes it once without leaking across unrelated tensors.
    assert custom.take_attn_input_fp8(out_a) == quant_a
    assert custom.take_attn_input_fp8(out_a) is None
    assert custom.take_attn_input_fp8(out_b) == quant_b
    assert custom.take_attn_input_fp8(torch.zeros(2, 8, dtype=torch.bfloat16)) is None


def test_oproj_push_scope_is_instance_scoped_and_cleans_up(monkeypatch):
    fusion_a = custom.CustomAllReduceFusion(hidden_size=8, defers_finalize=False)
    fusion_b = custom.CustomAllReduceFusion(hidden_size=8, defers_finalize=False)
    pushed_a = torch.ones(2, 8, dtype=torch.bfloat16)
    pushed_b = torch.full((2, 8), 2.0, dtype=torch.bfloat16)
    seq = iter([pushed_a, pushed_b])
    monkeypatch.setattr(custom, "oproj_push", lambda o_proj, x: next(seq))

    attn_a = SimpleNamespace(o_proj_push=None)
    attn_b = SimpleNamespace(o_proj_push=None)
    with fusion_a.oproj_push_scope(attn_a, object()):
        out_a = attn_a.o_proj_push(torch.zeros(2, 8))
        with fusion_b.oproj_push_scope(attn_b, object()):
            out_b = attn_b.o_proj_push(torch.zeros(2, 8))
            assert fusion_b._take_oproj_pushed(out_b) is True
        assert attn_b.o_proj_push is None
        assert fusion_a._take_oproj_pushed(out_a) is True
    assert attn_a.o_proj_push is None

    # Unconsumed push raises on normal exit and clears state.
    monkeypatch.setattr(custom, "oproj_push", lambda o_proj, x: pushed_a)
    with pytest.raises(RuntimeError, match="no FFN-input boundary took"):
        with fusion_a.oproj_push_scope(attn_a, object()):
            attn_a.o_proj_push(torch.zeros(2, 8))
    assert attn_a.o_proj_push is None
    assert fusion_a._oproj_pushed is None

    # Exception inside scope drops pending push cleanly instead of masking it.
    with pytest.raises(ValueError, match="boom"):
        with fusion_a.oproj_push_scope(attn_a, object()):
            attn_a.o_proj_push(torch.zeros(2, 8))
            raise ValueError("boom")
    assert attn_a.o_proj_push is None
    assert fusion_a._oproj_pushed is None


def test_attn_cp_gather_override_is_scoped_to_forward_batch(monkeypatch):
    from sglang.srt.layers.layer_boundary import prepare as prep

    fb_a = SimpleNamespace(residual_stream=ResidualStream())
    fb_b = SimpleNamespace(residual_stream=ResidualStream())
    sentinel_a = torch.ones(2, 8)
    fallback_b = torch.full((2, 8), 9.0)
    monkeypatch.setattr(prep, "attn_cp_interleave_gather", lambda x: fallback_b)

    def _gather(h, r, fb, norm, **kw):
        return h, r

    with prep.attn_cp_gather_override(fb_a, lambda h, fb: sentinel_a):
        out_a, _ = prep._then_attn_cp_gather(
            torch.zeros(2, 8), torch.zeros(2, 8), fb_a, None, gather=_gather
        )
        out_b, _ = prep._then_attn_cp_gather(
            torch.zeros(2, 8), torch.zeros(2, 8), fb_b, None, gather=_gather
        )
    assert out_a is sentinel_a
    assert out_b is fallback_b
    assert fb_a.residual_stream.cp_gather_override is None


def test_litetopk_indexer_scratch_is_keyed_per_device(monkeypatch):
    from sglang.kernels.ops.attention.dsa.litetopk_prefill import (
        fp4_indexer,
        fp8_indexer,
    )

    monkeypatch.setattr(fp8_indexer, "_WORKSPACE", {})
    monkeypatch.setattr(fp8_indexer, "_SAMPLE_CODES", {})
    monkeypatch.setattr(fp8_indexer, "_num_sms", lambda dev: 1)
    monkeypatch.setattr(fp4_indexer, "_SCHED_WORKSPACE", {})

    def _fake_zeros(shape, dtype=None, device=None):
        n = shape[0] if isinstance(shape, tuple) else shape
        return SimpleNamespace(numel=lambda: n, dev=device)

    def _fake_empty(shape, dtype=None, device=None):
        return SimpleNamespace(numel=lambda: shape, dev=device)

    monkeypatch.setattr(fp8_indexer.torch, "zeros", _fake_zeros)
    monkeypatch.setattr(fp8_indexer.torch, "empty", _fake_empty)
    monkeypatch.setattr(fp4_indexer.torch, "zeros", _fake_zeros)

    dev0 = torch.device("cuda", 0)
    dev1 = torch.device("cuda", 1)
    w0 = fp8_indexer._workspace(dev0, 64)
    w1 = fp8_indexer._workspace(dev1, 64)
    assert w0 is not w1
    assert w0.dev == dev0 and w1.dev == dev1
    assert fp8_indexer._workspace(dev0, 64) is w0

    s0 = fp8_indexer._sample_codes(dev0)
    s1 = fp8_indexer._sample_codes(dev1)
    assert s0 is not s1
    assert s0.dev == dev0 and s1.dev == dev1

    f0 = fp4_indexer._sched_workspace(dev0)
    f1 = fp4_indexer._sched_workspace(dev1)
    assert f0 is not f1
    assert f0.dev == dev0 and f1.dev == dev1


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
