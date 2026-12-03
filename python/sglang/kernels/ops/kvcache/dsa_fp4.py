"""GLM DSA cache rows with a block-16 MXFP4 latent and a BF16 RoPE tail."""

import torch
import triton
import triton.language as tl

from sglang.kernels.ops.attention.dsv4.dequant_k_cache import _e2m1_code_to_fp32
from sglang.kernels.ops.quantization.fp4_indexer_quant import _ceil_ue8m0_exp

DSA_FP4_ROW_BYTES = 512 // 2 + 512 // 16 + 64 * 2


@triton.jit
def _store_kernel(
    Cache,
    Loc,
    Nope,
    Rope,
    cache_stride: tl.constexpr,
    loc_stride: tl.constexpr,
    nope_stride: tl.constexpr,
    nope_col_stride: tl.constexpr,
    rope_stride: tl.constexpr,
    rope_col_stride: tl.constexpr,
):
    token = tl.program_id(0).to(tl.int64)
    slot = tl.load(Loc + token * loc_stride).to(tl.int64)
    if slot <= 0:
        return
    row = Cache + slot * cache_stride
    cols = tl.arange(0, 512)
    vals = tl.load(Nope + token * nope_stride + cols * nope_col_stride).to(tl.float32)
    blocks = vals.reshape((32, 16))
    amax = tl.max(tl.abs(blocks), axis=1)
    exp = _ceil_ue8m0_exp(tl.maximum(amax / 6.0, 1e-10))
    scale = (exp << 23).to(tl.float32, bitcast=True)
    scaled = tl.abs(blocks) / scale[:, None]
    # fp4_mx_block16 rounds midpoint magnitudes up and retains the sign of
    # negative values that quantize to zero.
    codes = (blocks < 0).to(tl.uint8) << 3
    bounds: tl.constexpr = (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)
    for bound in tl.static_range(7):
        codes += (scaled >= bounds[bound]).to(tl.uint8)
    lo, hi = tl.split(codes.reshape((256, 2)))
    tl.store(row + tl.arange(0, 256), lo | (hi << 4))
    tl.store(row + 256 + tl.arange(0, 32), exp.to(tl.uint8))
    r = tl.arange(0, 64)
    rope = tl.load(Rope + token * rope_stride + r * rope_col_stride)
    tl.store((row + 288).to(tl.pointer_type(tl.bfloat16)) + r, rope)


@triton.jit
def _gather_kernel(
    Cache,
    Slots,
    Out,
    n,
    cache_stride: tl.constexpr,
    slots_stride: tl.constexpr,
    ROWS: tl.constexpr,
):
    token = tl.program_id(0).to(tl.int64) * ROWS + tl.arange(0, ROWS)
    mask = token < n
    slot = tl.load(Slots + token * slots_stride, mask=mask, other=0).to(tl.int64)
    row = Cache + tl.maximum(slot, 0) * cache_stride
    b = tl.arange(0, 256)
    packed = tl.load(row[:, None] + b[None, :], mask=mask[:, None], other=0)
    exp = tl.load(row[:, None] + 256 + (b // 8)[None, :], mask=mask[:, None], other=0)
    # Store always writes a normal UE8M0 scale (the amax floor is 1e-10).
    scale = (exp.to(tl.int32) << 23).to(tl.float32, bitcast=True)
    even = _e2m1_code_to_fp32(packed & 15) * scale
    odd = _e2m1_code_to_fp32(packed >> 4) * scale
    dest = Out + token * 576
    tl.store(
        dest[:, None] + tl.arange(0, 512)[None, :],
        tl.interleave(even, odd),
        mask=mask[:, None],
    )
    r = tl.arange(0, 64)
    rope_ptr = (row + 288).to(tl.pointer_type(tl.bfloat16))
    rope = tl.load(rope_ptr[:, None] + r[None, :], mask=mask[:, None], other=0)
    tl.store(dest[:, None] + 512 + r[None, :], rope, mask=mask[:, None])


def _check_cache(cache: torch.Tensor, slots: torch.Tensor) -> None:
    assert cache.dtype == torch.uint8 and cache.shape[1:] == (1, DSA_FP4_ROW_BYTES)
    assert cache.stride(-1) == 1 and cache.stride(0) % 2 == 0
    assert cache.storage_offset() % 2 == 0
    assert slots.ndim == 1 and slots.dtype in (torch.int32, torch.int64)
    assert slots.device == cache.device


def store_dsa_fp4(
    cache: torch.Tensor, loc: torch.Tensor, k_nope: torch.Tensor, k_rope: torch.Tensor
) -> None:
    """Scatter 512 BF16 latent and 64 BF16 RoPE values per token, skipping padding."""
    _check_cache(cache, loc)
    n = loc.numel()
    assert k_nope.device == k_rope.device == cache.device
    assert k_nope.dtype == k_rope.dtype == torch.bfloat16
    assert k_nope.shape[0] >= n and k_nope.shape[1:] in ((512,), (1, 512))
    assert k_rope.shape[0] >= n and k_rope.shape[1:] in ((64,), (1, 64))
    if n:
        _store_kernel[(n,)](
            cache,
            loc,
            k_nope,
            k_rope,
            cache.stride(0),
            loc.stride(0),
            k_nope.stride(0),
            k_nope.stride(-1),
            k_rope.stride(0),
            k_rope.stride(-1),
        )


def gather_dsa_fp4(cache: torch.Tensor, slots: torch.Tensor) -> torch.Tensor:
    """Gather physical slots into BF16 [n, 1, 576]. Negative ids read reserved row 0."""
    _check_cache(cache, slots)
    n = slots.numel()
    out = torch.empty((n, 1, 576), dtype=torch.bfloat16, device=cache.device)
    if n:
        rows = 4
        _gather_kernel[(triton.cdiv(n, rows),)](
            cache, slots, out, n, cache.stride(0), slots.stride(0), rows
        )
    return out
