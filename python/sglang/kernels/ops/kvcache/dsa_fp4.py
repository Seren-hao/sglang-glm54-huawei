"""512-byte DSA row: 384-byte packed latent followed by 64 BF16 RoPE values.

The 256 E2M1 nibble bytes are followed by the block-16 UE8M0 exponents
and refinement bits. Byte 383 encodes the exponent width (1, 2, 3 or 8 bits)
and, for delta coding, the minimum exponent minus 95. All fields are little-endian.
"""

import torch
import triton
import triton.language as tl

from sglang.kernels.ops.quantization.fp4_indexer_quant import _ceil_ue8m0_exp

DSA_FP4_ROW_BYTES = 512
DSA_FP4_ROPE_OFFSET = tl.constexpr(DSA_FP4_ROW_BYTES - 64 * 2)


@triton.jit
def _interval(mag):
    # Intervals of the original round-half-up E2M1 encoder, clipped at amax/scale <= 6.
    left = tl.where(mag >= 1, 0.25, 0.0)
    left = tl.where(mag >= 2, 0.5 * mag - 0.25, left)
    left = tl.where(mag >= 5, mag - 2.5, left)
    left = tl.where(mag == 7, 5.0, left)
    width = tl.where(mag == 0, 0.25, tl.where(mag < 4, 0.5, 1.0))
    width = tl.where(mag == 4, 0.75, tl.where(mag == 6, 1.5, width))
    return left, width


@triton.jit
def _subdivision(mag, exp, budget):
    # Each 64-channel tile gets 127 - 4*exp_bits bits. A bit bisects the
    # widest remaining interval. Rank encodes the ordering of bin widths,
    # and a subdivision drops the rank by two. Break ties by channel index.
    width_rank = tl.where(mag == 0, -4, tl.where(mag < 4, -2, 0))
    width_rank = tl.where(mag == 4, -1, tl.where(mag == 6, 1, width_rank))
    rank = 2 * exp + width_rank
    # The 16 channels sharing the maximum exponent span at most five ranks.
    # At max_rank - 32 they alone exceed even the largest tile budget (123).
    cutoff = tl.max(rank, 1) - 32
    for step in tl.static_range(5):
        trial = cutoff + (16 >> step)
        count = tl.minimum(12, tl.maximum(0, (rank - trial[:, None] + 2) >> 1))
        cutoff = tl.where(tl.sum(count, 1) >= budget, trial, cutoff)
    depth = tl.minimum(12, tl.maximum(0, (rank - cutoff[:, None] + 1) >> 1))
    ties = (depth < 12) & ((rank - 2 * depth) == cutoff[:, None])
    remaining = budget - tl.sum(depth, 1)
    depth += (ties & (tl.cumsum(ties.to(tl.int32), 1) <= remaining[:, None])).to(
        tl.int32
    )
    return depth, tl.cumsum(depth, 1)


@triton.jit
def _store_refinements(row, block_exp, codes, scaled):
    lo = tl.min(block_exp, 0)
    span = tl.max(block_exp, 0) - lo
    compact = (lo >= 95) & (lo <= 158) & (span <= 7)
    mode = tl.where(compact, tl.where(span <= 1, 0, tl.where(span <= 3, 1, 2)), 3)
    exp_bits = tl.where(compact, mode + 1, 8)
    base = tl.where(compact, lo, 0)
    tl.store(row + DSA_FP4_ROPE_OFFSET - 1, (mode << 6) | tl.where(compact, lo - 95, 0))

    bit = tl.arange(0, 256)
    delta = tl.gather(block_exp - base, tl.minimum(bit // exp_bits, 31), 0)
    bits = ((delta >> (bit % exp_bits)) & 1).reshape((32, 8))
    field = tl.sum(bits << tl.arange(0, 8)[None, :], 1)
    byte = tl.arange(0, 32)
    tl.store(row + 256 + byte, field, mask=byte < 4 * exp_bits)

    mag = codes.reshape((512,)).to(tl.int32) & 7
    exp = tl.broadcast_to(block_exp[:, None], (32, 16)).reshape((512,))
    budget = 127 - 4 * exp_bits
    depth, end = _subdivision(mag.reshape((8, 64)), exp.reshape((8, 64)), budget)
    depth = depth.reshape((512,))
    end = (end + tl.arange(0, 8)[:, None] * budget).reshape((512,))
    left, width = _interval(mag)
    cells = 1 << depth
    unit = (scaled.reshape((512,)) - left) / width
    index = tl.minimum((unit * cells).to(tl.int32), cells - 1)
    # Find the owning channel of each output bit by its exclusive end offset.
    # Each tile has its own equal budget, so the search spans just 64 lanes.
    suffix_bit = tl.arange(0, 1024)
    pos = tl.minimum(suffix_bit, 8 * budget - 1)
    lane = (pos // budget) * 64
    for step in tl.static_range(6):
        hop = 32 >> step
        lane += tl.where(tl.gather(end, lane + hop - 1, 0) <= pos, hop, 0)
    start = tl.gather(end - depth, lane, 0)
    payload = (tl.gather(index, lane, 0) >> (pos - start)) & 1
    packed = tl.sum(payload.reshape((128, 8)) << tl.arange(0, 8)[None, :], 1)
    byte = tl.arange(0, 128)
    tl.store(row + 256 + 4 * exp_bits + byte, packed, mask=byte < budget)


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
    _store_refinements(row, exp, codes, scaled)
    r = tl.arange(0, 64)
    rope = tl.load(Rope + token * rope_stride + r * rope_col_stride)
    tl.store((row + DSA_FP4_ROPE_OFFSET).to(tl.pointer_type(tl.bfloat16)) + r, rope)


@triton.jit
def load_dsa_fp4_tiles(rows, tiles, valid):
    """Decode one 64-channel tile per (row pointer, tile index) into BF16."""
    n: tl.constexpr = tiles.shape[0]
    tag = tl.load(rows + DSA_FP4_ROPE_OFFSET - 1, mask=valid, other=0).to(tl.int32)
    mode = tag >> 6
    exp_bits = tl.where(mode == 3, 8, mode + 1)
    base = tl.where(mode == 3, 0, 95 + (tag & 63))
    groups = 4 * tiles[:, None] + tl.arange(0, 4)[None, :]
    bit = groups * exp_bits[:, None]
    ptr = rows[:, None] + 256 + bit // 8
    pair = tl.load(ptr, mask=valid[:, None], other=0).to(tl.int32)
    pair |= tl.load(ptr + 1, mask=valid[:, None], other=0).to(tl.int32) << 8
    group_exp = base[:, None] + ((pair >> (bit % 8)) & ((1 << exp_bits[:, None]) - 1))

    cols = 64 * tiles[:, None] + tl.arange(0, 64)[None, :]
    packed = tl.load(rows[:, None] + cols // 2, mask=valid[:, None], other=0)
    code = (packed.to(tl.int32) >> (4 * (cols % 2))) & 15
    mag = code & 7
    exp = tl.broadcast_to(group_exp[:, :, None], (n, 4, 16)).reshape((n, 64))
    budget = 127 - 4 * exp_bits
    depth, end = _subdivision(mag, exp, budget)
    start = end - depth + (tiles * budget)[:, None]
    byte = start // 8
    # A 12-bit index can straddle three bytes. Mask reads past the payload.
    payload = tl.full((n, 64), 0, tl.int32)
    for j in tl.static_range(3):
        part = tl.load(
            rows[:, None] + 256 + 4 * exp_bits[:, None] + byte + j,
            mask=valid[:, None] & (byte + j < budget[:, None]),
            other=0,
        )
        payload |= part.to(tl.int32) << (8 * j)
    index = (payload >> (start % 8)) & ((1 << depth) - 1)
    left, width = _interval(mag)
    value = left + (index + 0.5) * width / (1 << depth)
    # An all-zero group must reconstruct zero rather than its lowest bin midpoint.
    nonempty = tl.max(mag.reshape((n, 4, 16)), 2) != 0
    scale = tl.where(nonempty, group_exp << 23, 0).to(tl.float32, bitcast=True)
    value = (value.reshape((n, 4, 16)) * scale[:, :, None]).reshape((n, 64))
    return tl.where((code & 8) != 0, -value, value).to(tl.bfloat16)


@triton.jit
def _gather_kernel(
    Cache, Slots, Out, cache_stride: tl.constexpr, slots_stride: tl.constexpr
):
    token = tl.program_id(0).to(tl.int64)
    slot = tl.load(Slots + token * slots_stride).to(tl.int64)
    dest = Out + token * 576
    if slot <= 0:
        tl.store(dest + tl.arange(0, 512), 0)
        tl.store(dest + 512 + tl.arange(0, 64), 0)
        return
    row = Cache + slot * cache_stride
    tile = tl.arange(0, 8)
    values = load_dsa_fp4_tiles(tl.broadcast_to(row, (8,)), tile, tile >= 0)
    tl.store(dest + tl.arange(0, 512), values.reshape((512,)))
    r = tl.arange(0, 64)
    rope = tl.load((row + DSA_FP4_ROPE_OFFSET).to(tl.pointer_type(tl.bfloat16)) + r)
    tl.store(dest + 512 + r, rope)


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
    """Gather physical slots into BF16 [n, 1, 576]. Reserved or negative slots yield zeros."""
    _check_cache(cache, slots)
    n = slots.numel()
    out = torch.empty((n, 1, 576), dtype=torch.bfloat16, device=cache.device)
    if n:
        _gather_kernel[(n,)](cache, slots, out, cache.stride(0), slots.stride(0))
    return out
