"""Push-plane all-reduce + residual add + RMSNorm, plain and MoE-finalize, against
an fp32 reference at each 1shot / 2shot geometry; every rank must match bit for bit.

Run with ``python <this file>``; it relaunches under torchrun on 4 GPUs.
"""

from __future__ import annotations

import atexit
import logging
import os

import pytest
import torch
import torch.distributed as dist

import sglang.srt.distributed.parallel_state as ps
from sglang.kernels.jit.utils import cache_once
from sglang.kernels.ops.communication import all_reduce_fusion
from sglang.kernels.ops.gemm import fp8_block_gemv as fg
from sglang.kernels.ops.quantization.fp8_kernel import sglang_per_token_group_quant_fp8
from sglang.srt.distributed.comm_cleanup import register_comm_cleanup
from sglang.srt.distributed.device_communicators.custom_all_reduce_v2 import (
    CustomAllReduceV2,
)
from sglang.srt.runtime_context import get_parallel
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.kernels.utils import multigpu_pytest_main

register_cuda_ci(est_time=150, stage="extra-b", runner_config="4-gpu-b200")

H = 6144
TOP_K = 8
EPS = 1e-6
# The last row count of each geometry bucket in `_TWO_SHOT_GEOMETRY` (ws=4), where
# its residency is tightest; 341 rows fill the 4 MB plane.
PLAIN_ROWS = [47, 272, 341]
FINALIZE_ROWS = [47, 208, 232, 341]


@cache_once
def _init():
    local_rank = int(os.environ["LOCAL_RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(local_rank)
    dist.init_process_group(backend="gloo")
    ps._WORLD = coord = ps.init_world_group(
        ranks=list(range(world_size)), local_rank=local_rank, backend="nccl"
    )
    get_parallel().override_permanently(world_group=coord)
    atexit.register(dist.destroy_process_group)
    logging.disable(logging.INFO)
    comm = CustomAllReduceV2(
        coord.cpu_group,
        torch.device(f"cuda:{local_rank}"),
        max_pull_size=0,
        max_pull_blocks=0,
        max_push_size=4 * 1024 * 1024,
        max_push_blocks=512,
    )
    assert not comm.disabled
    all_reduce_fusion.register_comm(lambda: comm.obj, world_size=comm.world_size)
    register_comm_cleanup(comm)
    return coord


def _gather(t: torch.Tensor) -> list[torch.Tensor]:
    coord = _init()
    out = [torch.empty_like(t) for _ in range(coord.world_size)]
    dist.all_gather(out, t, group=coord.device_group)
    return out


def _check(normed, residual_out, partials, residual, gamma):
    total = torch.stack([p.float() for p in _gather(partials)]).sum(0)
    ref_res = total + residual.float()
    ref_norm = ref_res * torch.rsqrt(ref_res.pow(2).mean(-1, keepdim=True) + EPS)
    ref_norm = ref_norm * gamma.float()
    torch.testing.assert_close(residual_out.float(), ref_res, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(normed.float(), ref_norm, rtol=2e-2, atol=2e-2)
    for name, t in (("normed", normed), ("residual_out", residual_out)):
        for i, other in enumerate(_gather(t)):
            assert torch.equal(other, t), f"{name} differs on rank {i}"


def _inputs(rows: int, seed: int):
    g = torch.Generator(device="cuda").manual_seed(seed)
    residual = torch.randn(rows, H, device="cuda", generator=g).bfloat16()
    gamma = (1 + 0.1 * torch.randn(H, device="cuda", generator=g)).bfloat16()
    return residual, gamma


@pytest.mark.parametrize("rows", PLAIN_ROWS)
def test_all_reduce_residual_norm(rows: int):
    coord = _init()
    residual, gamma = _inputs(rows, 0)
    partial = torch.randn(rows, H, device="cuda").bfloat16() * (coord.rank + 1) / 4
    normed, residual_out = all_reduce_fusion.all_reduce_residual_norm(
        partial,
        residual,
        gamma,
        EPS,
        world_size=coord.world_size,
        residual_out=torch.empty_like(residual),
    )
    torch.cuda.synchronize()
    _check(normed, residual_out, partial, residual, gamma)


@pytest.mark.parametrize("rows", FINALIZE_ROWS)
def test_moe_finalize_all_reduce_residual_norm(rows: int):
    coord = _init()
    residual, gamma = _inputs(rows, 1)
    permuted = rows * TOP_K + 64
    gemm2_out = torch.randn(permuted, H, device="cuda").bfloat16() / 4
    idx = torch.randperm(permuted, device="cuda")[: rows * TOP_K].int()
    idx[:: 2 * TOP_K + 1] = -1  # dropped slots contribute nothing
    weights = torch.rand(rows, TOP_K, device="cuda")
    shared = torch.randn(rows, H, device="cuda").bfloat16() / 4
    normed, residual_out = all_reduce_fusion.moe_finalize_all_reduce_residual_norm(
        gemm2_out,
        idx,
        weights,
        TOP_K,
        shared,
        residual,
        gamma,
        EPS,
        world_size=coord.world_size,
        hidden_dim=H,
        residual_out=torch.empty_like(residual),
    )
    torch.cuda.synchronize()
    rows_k = gemm2_out.float()[idx.clamp(min=0).long()].view(rows, TOP_K, H)
    w = weights * (idx.view(rows, TOP_K) >= 0)
    local = (rows_k * w.unsqueeze(-1)).sum(1) + shared.float()
    _check(normed, residual_out, local, residual, gamma)


@pytest.mark.parametrize("finalize", [False, True])
@pytest.mark.parametrize("rows", [24, 96])
def test_fp8_group_quant_epilogue(rows: int, finalize: bool):
    """The fused 1x128 FP8 quant equals per_token_group_quant_fp8 of the fused
    norm output bit for bit (data and packed UE8M0 scales), and the bf16 outputs
    equal the kernel without it. 24 rows run 1shot, 96 rows 2shot."""
    coord = _init()
    residual, gamma = _inputs(rows, 2)
    if finalize:
        permuted = rows * TOP_K + 64
        gemm2_out = torch.randn(permuted, H, device="cuda").bfloat16() / 4
        idx = torch.randperm(permuted, device="cuda")[: rows * TOP_K].int()
        weights = torch.rand(rows, TOP_K, device="cuda")
        shared = torch.randn(rows, H, device="cuda").bfloat16() / 4

        def run(fp8_quant):
            return all_reduce_fusion.moe_finalize_all_reduce_residual_norm(
                *(gemm2_out, idx, weights, TOP_K, shared, residual, gamma, EPS),
                world_size=coord.world_size,
                hidden_dim=H,
                residual_out=torch.empty_like(residual),
                fp8_quant=fp8_quant,
            )

    else:
        partial = torch.randn(rows, H, device="cuda").bfloat16() * (coord.rank + 1) / 4

        def run(fp8_quant):
            return all_reduce_fusion.all_reduce_residual_norm(
                partial,
                residual,
                gamma,
                EPS,
                world_size=coord.world_size,
                residual_out=torch.empty_like(residual),
                fp8_quant=fp8_quant,
            )

    normed, residual_out = run(False)
    normed_q, residual_out_q, (q, scales) = run(True)
    ref_q, ref_scales = sglang_per_token_group_quant_fp8(
        normed_q,
        128,
        column_major_scales=True,
        scale_tma_aligned=True,
        scale_ue8m0=True,
    )
    torch.cuda.synchronize()
    assert torch.equal(normed_q, normed) and torch.equal(residual_out_q, residual_out)
    assert torch.equal(q.view(torch.uint8), ref_q.view(torch.uint8))
    assert scales.shape == ref_scales.shape and scales.stride() == ref_scales.stride()
    assert torch.equal(scales, ref_scales)


def _gemv_weights(n: int, k: int):
    g = torch.Generator(device="cuda").manual_seed(11)
    mag = torch.randint(0, 0x77, (n, k), dtype=torch.uint8, device="cuda", generator=g)
    sign = (
        torch.randint(0, 2, (n, k), dtype=torch.uint8, device="cuda", generator=g) << 7
    )
    w = (mag | sign).view(torch.float8_e4m3fn)
    sfk = (k + 511) // 512
    sf = torch.randint(
        118, 122, (sfk, n, 4), dtype=torch.uint8, device="cuda", generator=g
    )
    return w, sf.view(torch.int32).view(sfk, n).t()


@pytest.mark.parametrize("rows", [1, 2, 4])
@pytest.mark.parametrize("fp8_quant", [False, True])
def test_fp8_block_gemv_push(rows: int, fp8_quant: bool):
    """fp8_block_gemv_push + all_reduce_residual_norm_prepushed against fp8_block_gemv
    + all_reduce_residual_norm: the GEMV output, the reduced residual, the normalized
    output and its 1x128 FP8 quant are bit-identical, round after round on the plane."""
    coord = _init()
    ws = coord.world_size
    k = 64 // ws * 256  # GLM-5.5 o_proj input per rank
    assert fg.can_use_fp8_block_gemv(rows, H, k)
    assert all_reduce_fusion.prepushed_one_shot(ws, rows, H)
    w, sf = _gemv_weights(H, k)
    g = torch.Generator(device="cuda").manual_seed(100 + coord.rank)
    gamma = (1 + 0.1 * torch.randn(H, device="cuda", generator=g)).bfloat16()
    for _ in range(3):  # both epochs of the plane, and back
        x = torch.randn(rows, k, device="cuda", generator=g).bfloat16()
        x[0, :7] = 0  # exact-zero outputs take the -0.0 remap
        residual = torch.randn(rows, H, device="cuda", generator=g).bfloat16()
        part = fg.fp8_block_gemv(x, w, sf)
        ref = all_reduce_fusion.all_reduce_residual_norm(
            part,
            residual,
            gamma,
            EPS,
            world_size=ws,
            residual_out=torch.empty_like(residual),
            fp8_quant=fp8_quant,
        )
        pushed = fg.fp8_block_gemv_push(
            x, w, sf, all_reduce_fusion.get_registered_comm(ws), ws
        )
        got = all_reduce_fusion.all_reduce_residual_norm_prepushed(
            pushed,
            residual,
            gamma,
            EPS,
            world_size=ws,
            residual_out=torch.empty_like(residual),
            fp8_quant=fp8_quant,
        )
        torch.cuda.synchronize()
        assert torch.equal(pushed, part)
        assert torch.equal(got[0], ref[0]) and torch.equal(got[1], ref[1])
        if fp8_quant:
            assert torch.equal(got[2][0].view(torch.uint8), ref[2][0].view(torch.uint8))
            assert torch.equal(got[2][1], ref[2][1])


if __name__ == "__main__":
    multigpu_pytest_main(__name__, __file__, num_gpus=(4,))
