"""GLM LoopLM dual-bank sparse attention on Ascend NPU.

A later-cycle loop slot attends two KV banks in one softmax:

* the prefix bank -- the paired cycle-0 slot's KV at the Top-K that slot
  selected (``layer.loop_prefix_layer_id``);
* the current bank -- this slot's own KV over the causal window
  ``[pos - loop_swa_window + 1, pos]`` (``layer.layer_id``).

Unlike the NVIDIA path, the Ascend sparse kernel takes **logical token
positions** in ``sparse_indices`` and maps them through ``block_table``; the
window therefore is ``positions + offsets``, not a ``req_to_token`` lookup.

The two banks live in different pools when hybrid SWA memory is on: a later
cycle slot is an SWA layer, so its own KV sits in the window sub-pool and is
addressed through ``block_tables_swa``; the paired cycle-0 slot stays a full
layer, so the prefix bank reads the full pool and ``block_tables``. The pool's
``layers_mapping`` is the authority on which side a layer belongs to.
"""

from __future__ import annotations

import logging
import os
from typing import TYPE_CHECKING, Optional

import torch

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from sglang.srt.layers.radix_attention import RadixAttention
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch

# The Ascend sparse kernel reads 128-aligned sparse-index rows (see
# ``ascend_dsv4_backend._dspark_sparse_width``); a window narrower than that is
# padded with the kernel's out-of-range sentinel ``-1``.
SPARSE_INDEX_ALIGN = 128

# Default: fused kernel. Set DUAL_BANK_USE_TWO_PASS=1 for the two-pass fallback.
_TWO_PASS_ENABLED = os.getenv("DUAL_BANK_USE_TWO_PASS", "0").strip().lower() in (
    "1",
    "true",
    "yes",
    "on",
)

_SPLIT_K_ENABLED = os.getenv("DUAL_BANK_SPLIT_K", "0").strip().lower() in (
    "1",
    "true",
    "yes",
    "on",
)

logger.info(
    "[GLM54_DEBUG_LOG] dsa_dual_bank: DUAL_BANK_USE_TWO_PASS=%r -> two-pass %s; "
    "DUAL_BANK_SPLIT_K=%r -> split-K %s",
    os.getenv("DUAL_BANK_USE_TWO_PASS", "<unset>"),
    "ENABLED" if _TWO_PASS_ENABLED else "disabled",
    os.getenv("DUAL_BANK_SPLIT_K", "<unset>"),
    "ENABLED" if _SPLIT_K_ENABLED else "disabled",
)


def layer_is_swa(backend, layer_id: int) -> bool:
    """Whether the KV pool keeps ``layer_id`` in the window sub-pool.

    ``SWAKVPool.layers_mapping`` is ``{global_layer_id: (sub_index, is_swa)}``;
    a plain pool has no mapping and every layer is full length.
    """
    pool = getattr(backend, "token_to_kv_pool", None)
    mapping = getattr(pool, "layers_mapping", None)
    if not mapping:
        return False
    entry = mapping.get(layer_id)
    return bool(entry[1]) if entry is not None else False


def dual_bank_applies(
    backend,
    layer: "RadixAttention",
    forward_batch: "ForwardBatch",
) -> bool:
    """Whether this sparse call is a later-cycle slot served by two banks.

    Tier 1 only: bf16 KV or the packed FP8/INT8 DSA record, no DCP, absorbed
    MLA output. Prefill CP is supported: the query and Top-K are rank-local
    while both banks read the CP-gathered full KV through per-local-row page
    tables. The prefix bank needs a full-length layer; an SWA prefix would only
    retain the window, so its Top-K reads recycled slots.
    """
    if getattr(layer, "loop_prefix_layer_id", None) is None:
        return False
    if getattr(layer, "loop_window", -1) is None or layer.loop_window <= 0:
        return False
    packed_kv = getattr(backend.token_to_kv_pool, "dsa_kv_cache_store_fp8", False)
    if backend.kv_cache_dtype != torch.bfloat16 and not packed_kv:
        return False
    if layer_is_swa(backend, layer.loop_prefix_layer_id):
        return False
    if layer_is_swa(backend, layer.layer_id) and getattr(
        backend.forward_metadata, "block_tables_swa", None
    ) is None:
        return False
    # A NoPE model synthesizes the current bank's rope, but the prefix bank would
    # read a zero-width rope buffer; leave those to the single-bank path.
    if backend.qk_rope_head_dim <= 0:
        return False
    if getattr(backend, "dsa_dcp_target", False) or backend.dcp_size > 1:
        return False
    # Prefill CP is supported: the prefix layer is full length (checked above),
    # its KV is CP-gathered full on every rank, and the per-rank Top-K rows are
    # local to this rank (see prepare_dsa_cp_metadata). The checks above already
    # pin the CP invariants: bf16 KV, a full prefix layer, and an SWA page table
    # for the current bank when it lives in the window sub-pool.
    from sglang.srt.layers.attention.dsa.utils import dsa_use_prefill_cp

    if dsa_use_prefill_cp(forward_batch) and not getattr(
        forward_batch, "dsa_cp_metadata_prepared", False
    ):
        # Reading global page tables against a rank-local query would silently
        # mix requests; wait for the sharded metadata.
        return False
    # Absorbed MLA: the attention output is the KV latent (kv_lora_rank wide).
    if layer.v_head_dim != backend.kv_lora_rank:
        return False
    return True


def build_window_indices(
    positions: torch.Tensor,
    window: int,
    num_rows: int,
    device: torch.device,
) -> torch.Tensor:
    """``[num_rows, window]`` logical token positions of each query's window.

    The valid part is ``[pos - valid_len + 1, pos]`` with
    ``valid_len = min(pos + 1, window)``; the remaining slots are the kernel's
    out-of-range sentinel ``-1``. The sentinel must be **trailing**: the Ascend
    kernel skips a trailing ``-1`` run but treats a ``-1`` that follows a valid
    index as a terminator, so a front-padded window would drop valid KV.
    Padding rows read position 0 throughout and their output is discarded by
    the caller.
    """
    pos = positions.reshape(-1)
    if pos.numel() < num_rows:
        pos = torch.nn.functional.pad(pos, (0, num_rows - pos.numel()))
    else:
        pos = pos[:num_rows]
    valid_len = torch.clamp(pos + 1, max=window)
    start = pos - valid_len + 1
    offsets = torch.arange(window, dtype=pos.dtype, device=device)
    logical = start.reshape(-1, 1) + offsets.reshape(1, -1)
    valid = offsets.reshape(1, -1) < valid_len.reshape(-1, 1)
    return torch.where(valid, logical, torch.full_like(logical, -1)).to(torch.int32)


def _valid_rows(
    forward_batch: "ForwardBatch",
    num_rows: int,
    out_cache_loc: Optional[torch.Tensor] = None,
) -> Optional[torch.Tensor]:
    """Rows that hold a real query; graph / DP padding rows read slot 0.

    KV slot 0 is the allocator's reserved dummy, so reading it cannot leak
    another request's keys; the merged output is discarded for these rows.

    Under prefill CP ``out_cache_loc`` stays global while the query holds this
    rank's shard, so the per-token flags are sharded and padded to the local
    row layout, exactly as the query was.
    """
    if out_cache_loc is None:
        out_cache_loc = getattr(forward_batch, "out_cache_loc", None)
    if out_cache_loc is None:
        return None
    from sglang.srt.layers.attention.dsa.dsa_loop import local_query_rows

    per_token = local_query_rows(forward_batch, out_cache_loc)
    valid = per_token.reshape(-1).ne(0)
    if valid.numel() < num_rows:
        return torch.nn.functional.pad(valid, (0, num_rows - valid.numel()))
    return valid[:num_rows]


def _lse_from_kernel(softmax_max: torch.Tensor, softmax_sum: torch.Tensor, rows: int):
    """Natural-log LSE ``[rows, heads]`` from the kernel's max/sum tensors.

    ``sgl_kernel_npu.sparse_flash_attention`` returns them as ``[H, T, 1]``;
    the DCP path permutes ``(1, 0, 2)`` to get token-major rows, and the same
    kernel backs both paths.
    """
    lse = softmax_max.float() + torch.log(softmax_sum.float())
    heads = lse.numel() // rows if rows else 0
    if lse.dim() == 3:
        # [H, T, 1] -> [T, H]
        lse = lse.permute(1, 0, 2).reshape(rows, heads)
    else:
        lse = lse.reshape(rows, heads)
    return lse


def _sparse_with_lse(
    backend,
    *,
    q_nope: torch.Tensor,
    q_pe: torch.Tensor,
    k_nope: torch.Tensor,
    k_pe: torch.Tensor,
    sparse_indices: torch.Tensor,
    block_table: torch.Tensor,
    layer: "RadixAttention",
    actual_seq_qlen: torch.Tensor,
    actual_seq_lengths_kv: torch.Tensor,
):
    """One bank: ``(out [T, H, D], natural-log lse [T, H])``."""
    from sgl_kernel_npu.operators.attention import sparse_flash_attention

    out, softmax_max, softmax_sum = sparse_flash_attention(
        query=q_nope,
        key=k_nope,
        value=k_nope,
        query_rope=q_pe,
        key_rope=k_pe,
        sparse_indices=sparse_indices,
        scale_value=layer.scaling,
        actual_seq_lengths_query=actual_seq_qlen.to(
            device=q_nope.device, dtype=torch.int32
        ),
        actual_seq_lengths_kv=actual_seq_lengths_kv.to(
            device=q_nope.device, dtype=torch.int32
        ),
        block_table=block_table,
        sparse_block_size=1,
        layout_query="TND",
        layout_kv="PA_BSND",
        # The indices already encode causal visibility (Top-K / window), so no
        # extra causal mask; the DCP sparse path uses the same mode.
        sparse_mode=0,
        attention_mode=2,
        return_softmax_lse=True,
    )
    return out, _lse_from_kernel(softmax_max, softmax_sum, out.shape[0])


def _quant_sparse_with_lse(
    backend,
    *,
    q_nope: torch.Tensor,
    q_pe: torch.Tensor,
    packed_kv: torch.Tensor,
    sparse_indices: torch.Tensor,
    block_table: torch.Tensor,
    layer: "RadixAttention",
    actual_seq_qlen: torch.Tensor,
    actual_seq_lengths_kv: torch.Tensor,
):
    """One packed-record bank through the FP8/INT8 sparse operator.

    ``packed_kv`` is the pool's one-byte DSA record (quantized latent | BF16
    RoPE | FP32 tile scales). On A5 the operator wants the E4M3 bytes as
    ``uint8``; A2/A3 use ``int8`` as stored.
    """
    from sgl_kernel_npu.operators.attention import (
        kv_quant_sparse_flash_attention,
    )

    if packed_kv.dtype != torch.int8:
        packed_kv = packed_kv.view(torch.uint8)
    out, softmax_max, softmax_sum = kv_quant_sparse_flash_attention(
        query=q_nope,
        query_rope=q_pe,
        packed_kv=packed_kv,
        sparse_indices=sparse_indices,
        block_table=block_table,
        actual_seq_lengths_query=actual_seq_qlen.to(
            device=q_nope.device, dtype=torch.int32
        ),
        actual_seq_lengths_kv=actual_seq_lengths_kv.to(
            device=q_nope.device, dtype=torch.int32
        ),
        scale_value=layer.scaling,
        return_softmax_lse=True,
    )
    return out, _lse_from_kernel(softmax_max, softmax_sum, out.shape[0])


def _merge_banks(
    out_a: torch.Tensor,
    lse_a: torch.Tensor,
    out_b: torch.Tensor,
    lse_b: torch.Tensor,
) -> torch.Tensor:
    """One softmax over both banks' real heads, via ``npu_attention_update``."""
    import torch_npu

    rows, heads, dim = out_a.shape
    merged, _ = torch_npu.npu_attention_update(
        (lse_a.reshape(-1), lse_b.reshape(-1)),
        (
            out_a.float().reshape(-1, dim),
            out_b.float().reshape(-1, dim),
        ),
        0,
    )
    return merged.to(out_a.dtype).reshape(rows, heads, dim)


def _forward_dual_bank_fused(
    backend,
    *,
    q_nope: torch.Tensor,
    q_pe: torch.Tensor,
    k_nope: torch.Tensor,
    k_pe: torch.Tensor,
    layer: "RadixAttention",
    prefix_block_table: torch.Tensor,
    current_block_table: torch.Tensor,
    window_idx: torch.Tensor,
    topk_indices: torch.Tensor,
    actual_seq_qlen: torch.Tensor,
    actual_seq_lengths_kv: torch.Tensor,
    num_heads: int,
    enable_split_k: bool = False,
) -> torch.Tensor:
    """Both banks in ONE fused kernel; returns ``[T, H, kv_lora_rank]``."""
    from sgl_kernel_npu.operators.attention import looplm_dual_bank_sparse_attention

    k_nope_pre, k_pe_pre = backend.token_to_kv_pool.get_kv_buffer(
        layer.loop_prefix_layer_id
    )
    device = q_nope.device

    topk_indices = topk_indices.contiguous()
    window_idx = window_idx.contiguous()
    prefix_block_table = prefix_block_table.contiguous()
    current_block_table = current_block_table.contiguous()
    if topk_indices.dtype != torch.int32:
        topk_indices = topk_indices.to(torch.int32)
    if window_idx.dtype != torch.int32:
        window_idx = window_idx.to(torch.int32)
    if actual_seq_qlen.dtype != torch.int32 or actual_seq_qlen.device != device:
        actual_seq_qlen = actual_seq_qlen.to(device=device, dtype=torch.int32)
    if actual_seq_lengths_kv.dtype != torch.int32 or actual_seq_lengths_kv.device != device:
        actual_seq_lengths_kv = actual_seq_lengths_kv.to(device=device, dtype=torch.int32)
    # The kernel requires exactly 64 heads; pad with the last head and slice
    # the padding off, the same way the two-pass path pads to a power of two.
    if num_heads < 64:
        extra = 64 - num_heads
        q_nope = torch.cat(
            (q_nope, q_nope[:, -1:, :].expand(-1, extra, -1)), dim=1
        ).contiguous()
        q_pe = torch.cat(
            (q_pe, q_pe[:, -1:, :].expand(-1, extra, -1)), dim=1
        ).contiguous()
    out = looplm_dual_bank_sparse_attention(
        q_nope,
        q_pe,
        k_nope_pre,
        k_pe_pre,
        k_nope,
        k_pe,
        topk_indices,
        window_idx,
        prefix_block_table,
        actual_seq_qlen,
        actual_seq_lengths_kv,
        float(layer.scaling),
        impl="auto",  # arch35 (950) -> cce; other arches -> torch_native
        current_block_table=current_block_table,
        return_stats=False,
        enable_split_k=enable_split_k,
    )
    return out[:, :num_heads] if num_heads != 64 else out


def forward_dual_bank_npu(
    backend,
    *,
    q_nope: torch.Tensor,
    q_pe: torch.Tensor,
    k_nope: torch.Tensor,
    k_pe: torch.Tensor,
    layer: "RadixAttention",
    forward_batch: "ForwardBatch",
    topk_indices: torch.Tensor,
    actual_seq_qlen: torch.Tensor,
    actual_seq_lengths_kv: torch.Tensor,
    dsa_token_shard_plan=None,
) -> torch.Tensor:
    """``[T, H, kv_lora_rank]`` from the prefix bank plus the current window.

    ``topk_indices`` is ``[T, 1, K]`` (the expanded physical-agnostic Top-K);
    the current bank's window is built from ``forward_batch.positions``.

    ``k_nope``/``k_pe`` are the current layer's buffer as returned by
    ``get_kv_buffer(layer.layer_id)``, so an SWA layer already hands over the
    window sub-pool; only its page table differs (``block_tables_swa``). The
    prefix layer is full length by ``dual_bank_applies`` and keeps
    ``block_tables``.
    """
    num_rows, num_heads = q_nope.shape[0], q_nope.shape[1]
    if num_rows == 0:
        # An idle DP rank still runs every slot for the MoE collectives; the
        # merge cannot launch a zero-row grid.
        return q_nope.new_empty((0, num_heads, backend.kv_lora_rank))

    window = int(layer.loop_window)
    # Under DSA token shard this rank's rows are a contiguous slice of the
    # batch, not its prefix: positions and out_cache_loc must come from the
    # same slice the query was redistributed from.
    # prepare_dsa_cp_metadata publishes this rank's padded local rows; under
    # prefill CP forward_batch.positions already points at the same tensor, but
    # the explicit attribute also covers callers that restore global positions.
    positions = getattr(forward_batch, "dsa_cp_local_positions", None)
    if positions is None:
        positions = forward_batch.positions
    out_cache_loc = getattr(forward_batch, "out_cache_loc", None)
    if dsa_token_shard_plan is not None:
        start = dsa_token_shard_plan.local_start
        stop = start + dsa_token_shard_plan.rows
        positions = positions[start:stop]
        if out_cache_loc is not None:
            out_cache_loc = out_cache_loc[start:stop]
    forward_metadata = backend.forward_metadata
    prefix_block_table = forward_metadata.block_tables
    current_block_table = (
        forward_metadata.block_tables_swa
        if layer_is_swa(backend, layer.layer_id)
        else prefix_block_table
    )
    window_idx = build_window_indices(positions, window, num_rows, q_nope.device)
    if window % SPARSE_INDEX_ALIGN:
        pad = SPARSE_INDEX_ALIGN - window % SPARSE_INDEX_ALIGN
        window_idx = torch.nn.functional.pad(window_idx, (0, pad), value=-1)
    valid_rows = _valid_rows(forward_batch, num_rows, out_cache_loc)
    if valid_rows is not None:
        # A padding row's position is meaningless; read the reserved slot 0 and
        # drop its output below instead of indexing a garbage position.
        window_idx = torch.where(
            valid_rows.reshape(-1, 1), window_idx, torch.zeros_like(window_idx)
        )
    window_idx = window_idx.unsqueeze(1)

    from sglang.srt.layers.attention.dsa.utils import dsa_use_prefill_cp

    if dsa_use_prefill_cp(forward_batch):
        # Under prefill CP both banks are read per local query row, and KV is
        # the CP-gathered full sequence: each row's causal length is its local
        # position + 1. Padding rows keep length 1 so the kernel stays valid.
        local_kv = positions.to(torch.int32) + 1
        if valid_rows is not None:
            local_kv = torch.where(valid_rows, local_kv, torch.ones_like(local_kv))
        actual_seq_lengths_kv = local_kv.clamp(min=1)

    if not _TWO_PASS_ENABLED:
        out = _forward_dual_bank_fused(
            backend,
            q_nope=q_nope,
            q_pe=q_pe,
            k_nope=k_nope,
            k_pe=k_pe,
            layer=layer,
            prefix_block_table=prefix_block_table,
            current_block_table=current_block_table,
            window_idx=window_idx,
            topk_indices=topk_indices,
            actual_seq_qlen=actual_seq_qlen,
            actual_seq_lengths_kv=actual_seq_lengths_kv,
            num_heads=num_heads,
            enable_split_k=_SPLIT_K_ENABLED,
        )
        # Under prefill CP the padded local rows are still counted as valid
        # queries by ``actual_seq_qlen`` (= arange over the physical rows), so
        # the fused kernel cannot mask them as trailing padding. Zero them
        # explicitly, the same way the two-pass path does, before they reach
        # the output projection / collectives.
        if valid_rows is not None:
            out = torch.where(valid_rows.reshape(-1, 1, 1), out, 0)
        return out

    k_nope_pre, k_pe_pre = backend.token_to_kv_pool.get_kv_buffer(
        layer.loop_prefix_layer_id
    )
    packed_kv = getattr(backend.token_to_kv_pool, "dsa_kv_cache_store_fp8", False)
    if packed_kv:
        # Both banks hold the one-byte packed record; the quantized sparse
        # operator returns the per-bank LSE needed for the merge.
        prefix_out, prefix_lse = _quant_sparse_with_lse(
            backend,
            q_nope=q_nope,
            q_pe=q_pe,
            packed_kv=k_nope_pre,
            sparse_indices=topk_indices,
            block_table=prefix_block_table,
            layer=layer,
            actual_seq_qlen=actual_seq_qlen,
            actual_seq_lengths_kv=actual_seq_lengths_kv,
        )
        current_out, current_lse = _quant_sparse_with_lse(
            backend,
            q_nope=q_nope,
            q_pe=q_pe,
            packed_kv=k_nope,
            sparse_indices=window_idx,
            block_table=current_block_table,
            layer=layer,
            actual_seq_qlen=actual_seq_qlen,
            actual_seq_lengths_kv=actual_seq_lengths_kv,
        )
        out = _merge_banks(prefix_out, prefix_lse, current_out, current_lse)
        if valid_rows is not None:
            out = torch.where(valid_rows.reshape(-1, 1, 1), out, 0)
        return out

    # The sparse kernel needs a power-of-two GQA group; pad the query heads the
    # same way the single-bank path does and slice the padding off after merge.
    from sglang.srt.utils import next_power_of_2

    pad_heads = next_power_of_2(num_heads)
    if pad_heads != num_heads:
        extra = pad_heads - num_heads
        q_nope = torch.cat(
            (q_nope, q_nope[:, -1:, :].expand(-1, extra, -1)), dim=1
        ).contiguous()
        q_pe = torch.cat(
            (q_pe, q_pe[:, -1:, :].expand(-1, extra, -1)), dim=1
        ).contiguous()

    prefix_out, prefix_lse = _sparse_with_lse(
        backend,
        q_nope=q_nope,
        q_pe=q_pe,
        k_nope=k_nope_pre,
        k_pe=k_pe_pre,
        sparse_indices=topk_indices,
        block_table=prefix_block_table,
        layer=layer,
        actual_seq_qlen=actual_seq_qlen,
        actual_seq_lengths_kv=actual_seq_lengths_kv,
    )
    current_out, current_lse = _sparse_with_lse(
        backend,
        q_nope=q_nope,
        q_pe=q_pe,
        k_nope=k_nope,
        k_pe=k_pe,
        sparse_indices=window_idx,
        block_table=current_block_table,
        layer=layer,
        actual_seq_qlen=actual_seq_qlen,
        actual_seq_lengths_kv=actual_seq_lengths_kv,
    )
    out = _merge_banks(prefix_out, prefix_lse, current_out, current_lse)
    if pad_heads != num_heads:
        out = out[:, :num_heads]
    if valid_rows is not None:
        out = torch.where(valid_rows.reshape(-1, 1, 1), out, 0)
    return out