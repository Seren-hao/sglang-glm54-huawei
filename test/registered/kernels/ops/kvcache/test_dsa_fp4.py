import sys

import pytest
import torch

from sglang.kernels.ops.kvcache.dsa_fp4 import gather_dsa_fp4, store_dsa_fp4
from sglang.srt.layers.quantization.kvfp4_tensor import FP4MXBlock16KVQuantizeUtil
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=15, stage="base-b-kernel-unit", runner_config="1-gpu-large")


def test_scatter_gather_graph():
    # Projected latent / RoPE inputs can share a strided source row. Include
    # exact rounding midpoints, signed underflow, +/- zero and a zero-scale block.
    n = 13
    # Attention DP can pad the projection batch beyond the number of write slots.
    src = torch.randn(n + 2, 1, 1184, dtype=torch.bfloat16, device="cuda")
    latent = src[:, :, 0:1024:2]
    rope = src[:, :, 1024:1152:2]
    latent[0, :, :16] = latent.new_tensor(
        [
            0,
            -0.0,
            0.125,
            -0.125,
            0.25,
            -0.25,
            0.75,
            -1.25,
            1.75,
            -2.5,
            3.5,
            -5,
            6,
            -6,
            1,
            2,
        ]
    )
    latent[1, :, 32:48] = 0
    slots = torch.tensor([11, 5, 1, 4, 2, 10, 12, 8, 7, 6, 3, -1, 0], device="cuda")
    read = torch.tensor([11, 7, -1, 12, 1, 11, 0], dtype=torch.int32, device="cuda")
    ids = torch.empty(n, 2, dtype=torch.int64, device="cuda")[:, 1]
    ids.copy_(slots)
    backing = torch.full((15, 1, 432), 31, dtype=torch.uint8, device="cuda")
    cache = backing[..., 8:424]
    payload, exponents = FP4MXBlock16KVQuantizeUtil.batched_quantize(
        latent[:n].contiguous()
    )
    packed = torch.cat(
        (payload, exponents.unsqueeze(1), rope[:n].contiguous().view(torch.uint8)),
        dim=-1,
    )
    rows = torch.cat(
        (FP4MXBlock16KVQuantizeUtil.batched_dequantize(payload, exponents), rope[:n]),
        dim=-1,
    )
    cache[0] = packed[1]

    store_dsa_fp4(cache, ids, latent, rope)
    gather_dsa_fp4(cache, read)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        store_dsa_fp4(cache, ids, latent, rope)
        output = gather_dsa_fp4(cache, read)

    for loc in (slots, slots.roll(3)):
        ids.copy_(loc)
        cache[1:].fill_(31)
        graph.replay()
        live = loc > 0
        expected = torch.full_like(cache, 31)
        expected[0] = packed[1]
        expected[loc[live]] = packed[live]
        torch.testing.assert_close(cache, expected, rtol=0, atol=0)
        assert (backing[..., :8] == 31).all() and (backing[..., 424:] == 31).all()
        dense = torch.zeros((15, 1, 576), dtype=latent.dtype, device="cuda")
        dense[0] = rows[1]
        dense[loc[live]] = rows[live]
        torch.testing.assert_close(output, dense[read.clamp_min(0)], rtol=0, atol=0)

    store_dsa_fp4(cache, ids[:0], latent[:0], rope[:0])
    assert gather_dsa_fp4(cache, read[:0]).shape == (0, 1, 576)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
