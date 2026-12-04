"""Plain push-AR boundaries use the multi-node row cap only when the TP lease spans nodes."""

from __future__ import annotations

import sys
from types import SimpleNamespace

import pytest

from sglang.srt.layers.layer_boundary.fusions import custom_all_reduce_fusion as carf
from sglang.srt.layers.quantization import mxfp4_flashinfer_trtllm_moe as mxfp4_moe
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


@pytest.mark.parametrize(
    "lease_multinode,expected_cap",
    [
        (None, 28),
        (False, 28),
        (True, 64),
    ],
)
def test_plain_max_rows_follows_multinode_lease(
    monkeypatch, lease_multinode, expected_cap
):
    """Single-node TP keeps max_rows=28; multi-node TP raises it to multinode_max_rows=64."""
    lease = (
        None if lease_multinode is None else SimpleNamespace(multinode=lease_multinode)
    )
    monkeypatch.setattr(mxfp4_moe, "_fused_all_reduce_lease", lease)
    fusion = carf.CustomAllReduceFusion(
        hidden_size=6144,
        defers_finalize=True,
        max_rows=28,
        multinode_max_rows=64,
        max_finalize_rows=64,
    )
    assert fusion._plain_max_rows() == expected_cap


def test_plain_max_rows_without_multinode_override_stays_at_max_rows(monkeypatch):
    """Models that do not opt into multinode_max_rows keep max_rows even on multi-node TP."""
    monkeypatch.setattr(
        mxfp4_moe, "_fused_all_reduce_lease", SimpleNamespace(multinode=True)
    )
    fusion = carf.CustomAllReduceFusion(
        hidden_size=6144,
        defers_finalize=True,
        max_rows=28,
        max_finalize_rows=64,
    )
    assert fusion._plain_max_rows() == 28


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
