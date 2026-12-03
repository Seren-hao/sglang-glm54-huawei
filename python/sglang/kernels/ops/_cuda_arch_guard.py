"""Stateless, device-aware CUDA compute-capability predicates (no process cache)."""

from __future__ import annotations

from typing import Optional

import torch


def _cuda_major(device: torch.device | int | None = None) -> Optional[int]:
    if (
        torch.version.cuda is None
        or getattr(torch.version, "hip", None) is not None
        or not torch.cuda.is_available()
    ):
        return None
    if isinstance(device, torch.device):
        if device.type != "cuda":
            return None
        device_index: Optional[int] = device.index
    else:
        device_index = device
    cap = (
        torch.cuda.get_device_capability()
        if device_index is None
        else torch.cuda.get_device_capability(device_index)
    )
    return cap[0]


def is_cuda_sm_at_least(
    min_major: int, device: torch.device | int | None = None
) -> bool:
    major = _cuda_major(device)
    return major is not None and major >= min_major


def is_cuda_sm(major: int, device: torch.device | int | None = None) -> bool:
    return _cuda_major(device) == major
