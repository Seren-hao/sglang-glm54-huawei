"""Architecture gates of kernel entry points, on faked architectures (no GPU)."""

import importlib.util
import math
import sys
from types import SimpleNamespace

import pytest
import torch

import sglang.kernels.arch as arch_module
from sglang.kernels.arch._cuda import CudaArch
from sglang.kernels.arch._hip import HipArch
from sglang.kernels.arch.base import DeviceArch
from sglang.kernels.ops.attention import (
    glm_loop_swa_window,
    inkling2_decode_attention_sm90,
    inkling2_rel_verify_mxfp8_sm120,
)
from sglang.kernels.ops.elementwise import glm_loop_region_entry
from sglang.kernels.ops.gemm import (
    bf16_bmm_small_m,
    bf16_fp32,
    bf16_gemv_small_m,
    hopper_bf16_gemv,
)
from sglang.kernels.ops.moe import inkling2_moe_lowm_sm120
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _cuda_arch(major: int, minor: int) -> CudaArch:
    arch = CudaArch()
    arch.props = SimpleNamespace(major=major, minor=minor)
    return arch


def _hip_arch(gcn_arch: str) -> HipArch:
    arch = HipArch()
    arch.props = SimpleNamespace(gcnArchName=gcn_arch)
    return arch


# What torch.cuda.get_device_capability() reports next to each architecture;
# ROCm answers too, and gfx950 answers (9, 5).
_ARCHS = {
    "sm90": (_cuda_arch(9, 0), (9, 0)),
    "sm100": (_cuda_arch(10, 0), (10, 0)),
    "sm103": (_cuda_arch(10, 3), (10, 3)),
    "sm120": (_cuda_arch(12, 0), (12, 0)),
    "sm121": (_cuda_arch(12, 1), (12, 1)),
    "sm122": (_cuda_arch(12, 2), (12, 2)),
    "sm130": (_cuda_arch(13, 0), (13, 0)),
    "gfx950": (_hip_arch("gfx950"), (9, 5)),
    "cpu": (DeviceArch(), None),
}


@pytest.fixture
def fake_arch(monkeypatch):
    def install(name: str) -> None:
        arch, capability = _ARCHS[name]
        monkeypatch.setattr(arch_module, "_DEVICE_ARCH", arch)
        monkeypatch.setattr(torch.cuda, "is_available", lambda: capability is not None)
        monkeypatch.setattr(
            torch.cuda, "get_device_capability", lambda device=None: capability
        )

    return install


@pytest.mark.parametrize(
    "arch,expected",
    [
        ("sm90", True),
        ("sm100", False),
        ("sm120", False),
        ("gfx950", False),
        ("cpu", False),
    ],
)
def test_hpc_bf16xfp32_gemm_needs_nvidia_sm9x(fake_arch, monkeypatch, arch, expected):
    """HPC-Ops ships sm90a kernels only: an installed ``hpc`` package must not
    enable them on gfx950, whose torch capability also has major 9."""
    real_find_spec = importlib.util.find_spec
    monkeypatch.setattr(
        importlib.util,
        "find_spec",
        lambda name, *args: object() if name == "hpc" else real_find_spec(name, *args),
    )
    fake_arch(arch)
    bf16_fp32._hpc_gemm_bf16xfp32_available.cache_clear()
    try:
        assert bf16_fp32._hpc_gemm_bf16xfp32_available() is expected
    finally:
        bf16_fp32._hpc_gemm_bf16xfp32_available.cache_clear()


def _swa_launch_config(batch: int, qlen: int, sms: int):
    # Inkling-2-Mini's SWA layers: 24 query heads over 8 KV heads, 128-token pages,
    # and a 1023-key window ahead of the qlen queries.
    heads_k, group = 8, 3
    return inkling2_decode_attention_sm90._sm12x_swa_launch_config(
        batch=batch,
        heads_k=heads_k,
        qlen=qlen,
        rows=max(16, 1 << (qlen * group - 1).bit_length()),
        head_dim=128,
        page_size=128,
        span=1023 + qlen,
        sms=sms,
        max_splits=max(1, min(2 * sms // (batch * heads_k), 64)),
    )


@pytest.mark.parametrize("arch", ["sm90", "sm100", "sm130", "gfx950", "cpu"])
def test_inkling2_swa_single_wave_tiles_are_family_12_only(fake_arch, arch):
    """The single-wave SWA tiles were sized for SM12x SM counts: SM90, which
    shares the kernel, keeps its own schedule."""
    fake_arch(arch)
    assert _swa_launch_config(batch=1, qlen=1, sms=132) is None


@pytest.mark.parametrize(
    "arch,expected",
    [
        ("sm90", False),
        ("sm100", True),
        ("sm103", True),
        ("sm120", False),
        ("sm130", False),
        ("gfx950", False),
        ("cpu", False),
    ],
)
def test_mxfp8_small_m_gemm_sm100_requires_cuda_sm100(fake_arch, arch, expected):
    from sglang.kernels.ops.gemm import mxfp8_small_m_gemm_sm100 as mx

    fake_arch(arch)
    assert mx.is_supported_arch() is expected

    dev = torch.device("cuda:0")
    x = _FakeTensor((4, 6144), dtype=torch.float8_e4m3fn, device=dev)
    w = _FakeTensor((2624, 6144), dtype=torch.float8_e4m3fn, device=dev)
    x_sf = _FakeTensor((48 * 512,), dtype=torch.uint8, device=dev)
    w_sf = _FakeTensor((21 * 48 * 512,), dtype=torch.uint8, device=dev)
    assert (
        mx.can_use_mxfp8_small_m_gemm_sm100(x, x_sf, w, w_sf) is not None
    ) is expected
    w_other = _FakeTensor(
        (2624, 6144), dtype=torch.float8_e4m3fn, device=torch.device("cuda:1")
    )
    assert mx.can_use_mxfp8_small_m_gemm_sm100(x, x_sf, w_other, w_sf) is None


@pytest.mark.parametrize(
    "arch,expected",
    [
        ("sm90", False),
        ("sm120", True),
        ("sm121", True),
        ("sm130", False),
        ("gfx950", False),
    ],
)
def test_hopper_bf16_gemv_sm12x_tuning_is_family_12_only(fake_arch, arch, expected):
    """The SM12x tile and thresholds were tuned on SM120; a later family must
    not inherit them through a ``major >= 12`` test."""
    fake_arch(arch)
    assert hopper_bf16_gemv._is_sm12x() is expected


@pytest.mark.parametrize(
    "arch,expected",
    [
        ("sm90", False),
        ("sm100", False),
        ("sm120", True),
        ("sm121", True),
        ("sm130", False),
        ("gfx950", False),
        ("cpu", False),
    ],
)
def test_inkling2_low_m_moe_is_family_12_only(fake_arch, arch, expected):
    """The low-M MoE kernels are SM12x-only JIT sources: every other
    architecture has to stay on its general expert path."""
    fake_arch(arch)
    usable = inkling2_moe_lowm_sm120.can_use_lowm_moe(
        tokens=8,
        experts=128,
        top_k=8,
        hidden_size=2304,
        intermediate_size=1152,
        device=torch.device("cuda"),
    )
    assert usable is expected


@pytest.mark.parametrize(
    "arch,expected",
    [
        ("sm90", False),
        ("sm100", False),
        ("sm120", True),
        ("sm121", True),
        ("sm122", False),
        ("sm130", False),
        ("gfx950", False),
        ("cpu", False),
    ],
)
def test_inkling2_rel_verify_mxfp8_is_sm120_sm121_only(fake_arch, arch, expected):
    fake_arch(arch)
    assert inkling2_rel_verify_mxfp8_sm120._is_supported_arch() is expected
    if not expected:
        with pytest.raises(RuntimeError, match="SM120 or SM121"):
            inkling2_rel_verify_mxfp8_sm120._require_sm12x()


@pytest.mark.parametrize(
    "arch,expected",
    [
        ("sm90", False),
        ("sm100", True),
        ("sm103", True),
        ("sm120", False),
        ("sm130", False),
        ("gfx950", False),
        ("cpu", False),
    ],
)
def test_mxfp8_small_m_gemm_push_sm100_requires_cuda_sm100(fake_arch, arch, expected):
    from sglang.kernels.ops.gemm import mxfp8_small_m_gemm_push_sm100 as mx_push

    fake_arch(arch)
    assert mx_push.is_supported_arch() is expected


class _FakeTensor:
    def __init__(
        self,
        shape: tuple[int, ...],
        *,
        dtype: torch.dtype,
        device: torch.device,
        strides: tuple[int, ...] | None = None,
        data_ptr: int = 1024,
        contiguous: bool = True,
    ):
        self.shape = shape
        self.ndim = len(shape)
        self.dtype = dtype
        self.device = device
        self.is_cuda = device.type == "cuda"
        if strides is None:
            s: list[int] = []
            acc = 1
            for dim in reversed(shape):
                s.append(acc)
                acc *= dim
            strides = tuple(reversed(s))
        self._strides = strides
        self._data_ptr = data_ptr
        self._contiguous = contiguous

    def stride(self, dim: int) -> int:
        return self._strides[dim]

    def data_ptr(self) -> int:
        return self._data_ptr

    def is_contiguous(self) -> bool:
        return self._contiguous

    def numel(self) -> int:
        return math.prod(self.shape)


_CUDA_RUNTIMES = {
    "sm80": ("12.8", None, True, (8, 0), torch.device("cuda:0")),
    "sm89": ("12.8", None, True, (8, 9), torch.device("cuda:0")),
    "hip": (None, "6.2", True, (9, 5), torch.device("cuda:0")),
    "cpu_tensor": ("12.8", None, True, (10, 0), torch.device("cpu")),
    "sm90": ("12.8", None, True, (9, 0), torch.device("cuda:0")),
    "sm90_unindexed": ("12.8", None, True, (9, 0), torch.device("cuda")),
    "sm100": ("12.8", None, True, (10, 0), torch.device("cuda:0")),
    "sm103": ("13.0", None, True, (10, 3), torch.device("cuda:0")),
}


def _install_cuda_runtime(monkeypatch, name: str) -> torch.device:
    cuda_ver, hip_ver, avail, cap, dev = _CUDA_RUNTIMES[name]
    monkeypatch.setattr(torch.version, "cuda", cuda_ver)
    monkeypatch.setattr(torch.version, "hip", hip_ver, raising=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: avail)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: cap)
    return dev


@pytest.mark.parametrize(
    "runtime,expected",
    [
        ("sm80", False),
        ("sm89", False),
        ("hip", False),
        ("cpu_tensor", False),
        ("sm90", True),
        ("sm90_unindexed", True),
        ("sm100", True),
        ("sm103", True),
    ],
)
def test_glm_loop_small_m_selectors_require_cuda_sm90(monkeypatch, runtime, expected):
    dev = _install_cuda_runtime(monkeypatch, runtime)

    x_bmm = _FakeTensor((1, 8, 192), dtype=torch.bfloat16, device=dev)
    w_bmm = _FakeTensor(
        (8, 192, 512), dtype=torch.bfloat16, device=dev, strides=(98304, 1, 192)
    )
    assert bf16_bmm_small_m.can_use_bf16_bmm_small_m(x_bmm, w_bmm) is expected

    x_bmm_mx = _FakeTensor((1, 16, 512), dtype=torch.bfloat16, device=dev)
    w_bmm_mx = _FakeTensor(
        (16, 512, 256), dtype=torch.bfloat16, device=dev, strides=(131072, 1, 512)
    )
    assert (
        bf16_bmm_small_m.can_use_bf16_bmm_small_m_mxfp8(x_bmm_mx, w_bmm_mx) is expected
    )

    hidden = _FakeTensor((4, 6144), dtype=torch.bfloat16, device=dev)
    residual = _FakeTensor((4, 6144), dtype=torch.bfloat16, device=dev)
    cycle_input = _FakeTensor((4, 6144), dtype=torch.bfloat16, device=dev)
    beta_in = _FakeTensor((4, 1), dtype=torch.bfloat16, device=dev)
    gate_w = _FakeTensor((1, 6144), dtype=torch.bfloat16, device=dev)
    gate_b = _FakeTensor((1,), dtype=torch.bfloat16, device=dev)
    assert (
        glm_loop_region_entry.can_use_glm_loop_region_entry(
            hidden, residual, cycle_input, beta_in, gate_w, gate_b
        )
        is expected
    )

    assert (
        glm_loop_swa_window.can_use_glm_loop_swa_window(
            req_to_token=_FakeTensor((16, 512), dtype=torch.int32, device=dev),
            req_pool_indices=_FakeTensor((4,), dtype=torch.int32, device=dev),
            positions=_FakeTensor((4,), dtype=torch.int64, device=dev),
            out_cache_loc=_FakeTensor((4,), dtype=torch.int64, device=dev),
            dtype=torch.int32,
            full_to_swa_map=_FakeTensor((4097,), dtype=torch.int32, device=dev),
        )
        is expected
    )


def test_bf16_bmm_small_m_rejects_non_cuda_or_mismatched_weight_device(monkeypatch):
    dev0 = _install_cuda_runtime(monkeypatch, "sm100")
    x = _FakeTensor((1, 8, 192), dtype=torch.bfloat16, device=dev0)
    w_cpu = _FakeTensor(
        (8, 192, 512),
        dtype=torch.bfloat16,
        device=torch.device("cpu"),
        strides=(98304, 1, 192),
    )
    w_other = _FakeTensor(
        (8, 192, 512),
        dtype=torch.bfloat16,
        device=torch.device("cuda:1"),
        strides=(98304, 1, 192),
    )
    assert not bf16_bmm_small_m.can_use_bf16_bmm_small_m(x, w_cpu)
    assert not bf16_bmm_small_m.can_use_bf16_bmm_small_m(x, w_other)

    x_mx = _FakeTensor((1, 16, 512), dtype=torch.bfloat16, device=dev0)
    w_mx_cpu = _FakeTensor(
        (16, 512, 256),
        dtype=torch.bfloat16,
        device=torch.device("cpu"),
        strides=(131072, 1, 512),
    )
    w_mx_other = _FakeTensor(
        (16, 512, 256),
        dtype=torch.bfloat16,
        device=torch.device("cuda:1"),
        strides=(131072, 1, 512),
    )
    assert not bf16_bmm_small_m.can_use_bf16_bmm_small_m_mxfp8(x_mx, w_mx_cpu)
    assert not bf16_bmm_small_m.can_use_bf16_bmm_small_m_mxfp8(x_mx, w_mx_other)


@pytest.mark.parametrize(
    "runtime,expected",
    [
        ("sm80", False),
        ("sm89", False),
        ("hip", False),
        ("cpu_tensor", False),
        ("sm90", True),
        ("sm100", True),
        ("sm103", True),
    ],
)
def test_bf16_bmm_small_m_mxfp8_h8_cluster_requires_cuda_sm90(
    monkeypatch, runtime, expected
):
    dev = _install_cuda_runtime(monkeypatch, runtime)
    x = _FakeTensor((1, 8, 512), dtype=torch.bfloat16, device=dev)
    w = _FakeTensor(
        (8, 512, 256), dtype=torch.bfloat16, device=dev, strides=(131072, 1, 512)
    )
    assert bf16_bmm_small_m.can_use_bf16_bmm_small_m_mxfp8(x, w) is expected


@pytest.mark.parametrize(
    "runtime,expected",
    [
        ("sm80", False),
        ("sm89", False),
        ("hip", False),
        ("cpu_tensor", False),
        ("sm90", False),
        ("sm100", True),
        ("sm103", True),
    ],
)
def test_bf16_gemv_small_m_requires_cuda_sm100(monkeypatch, runtime, expected):
    dev = _install_cuda_runtime(monkeypatch, runtime)
    x = _FakeTensor((1, 6144), dtype=torch.bfloat16, device=dev)
    w = _FakeTensor((19360, 6144), dtype=torch.bfloat16, device=dev)
    assert bf16_gemv_small_m.can_use_bf16_gemv_small_m(x, w) is expected


@pytest.mark.parametrize(
    "current_cap,tensor_cap,expected",
    [
        ((10, 0), (8, 0), False),
        ((8, 0), (10, 3), True),
    ],
    ids=["current_sm100_tensor_sm80", "current_sm80_tensor_sm103"],
)
def test_glm_loop_small_m_selectors_query_tensor_device_not_current(
    monkeypatch, current_cap, tensor_cap, expected
):
    """Selectors must check the input tensor's device capability rather than a
    process-global or current-device snapshot."""
    monkeypatch.setattr(torch.version, "cuda", "13.0")
    monkeypatch.setattr(torch.version, "hip", None, raising=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_capability",
        lambda device=None: tensor_cap if device == 1 else current_cap,
    )
    dev = torch.device("cuda:1")

    x_bmm = _FakeTensor((1, 8, 192), dtype=torch.bfloat16, device=dev)
    w_bmm = _FakeTensor(
        (8, 192, 512), dtype=torch.bfloat16, device=dev, strides=(98304, 1, 192)
    )
    assert bf16_bmm_small_m.can_use_bf16_bmm_small_m(x_bmm, w_bmm) is expected

    x_bmm_mx = _FakeTensor((1, 16, 512), dtype=torch.bfloat16, device=dev)
    w_bmm_mx = _FakeTensor(
        (16, 512, 256), dtype=torch.bfloat16, device=dev, strides=(131072, 1, 512)
    )
    assert (
        bf16_bmm_small_m.can_use_bf16_bmm_small_m_mxfp8(x_bmm_mx, w_bmm_mx) is expected
    )

    hidden = _FakeTensor((4, 6144), dtype=torch.bfloat16, device=dev)
    residual = _FakeTensor((4, 6144), dtype=torch.bfloat16, device=dev)
    cycle_input = _FakeTensor((4, 6144), dtype=torch.bfloat16, device=dev)
    beta_in = _FakeTensor((4, 1), dtype=torch.bfloat16, device=dev)
    gate_w = _FakeTensor((1, 6144), dtype=torch.bfloat16, device=dev)
    gate_b = _FakeTensor((1,), dtype=torch.bfloat16, device=dev)
    assert (
        glm_loop_region_entry.can_use_glm_loop_region_entry(
            hidden, residual, cycle_input, beta_in, gate_w, gate_b
        )
        is expected
    )

    assert (
        glm_loop_swa_window.can_use_glm_loop_swa_window(
            req_to_token=_FakeTensor((16, 512), dtype=torch.int32, device=dev),
            req_pool_indices=_FakeTensor((4,), dtype=torch.int32, device=dev),
            positions=_FakeTensor((4,), dtype=torch.int64, device=dev),
            out_cache_loc=_FakeTensor((4,), dtype=torch.int64, device=dev),
            dtype=torch.int32,
            full_to_swa_map=_FakeTensor((4097,), dtype=torch.int32, device=dev),
        )
        is expected
    )

    x_gemv = _FakeTensor((1, 6144), dtype=torch.bfloat16, device=dev)
    w_gemv = _FakeTensor((19360, 6144), dtype=torch.bfloat16, device=dev)
    assert bf16_gemv_small_m.can_use_bf16_gemv_small_m(x_gemv, w_gemv) is expected


def test_glm_loop_small_m_jit_guards_reflect_current_device_switch(monkeypatch):
    """Switching current device from SM100 to SM80 must cause all six JIT guards
    to reject cold specializations rather than reading a cached SM100 probe."""
    state = {"cap": (10, 0)}
    loaded: list[str] = []

    def fake_load_jit(name, *args, **kwargs):
        loaded.append(name)
        return SimpleNamespace(name=name)

    monkeypatch.setattr(torch.version, "cuda", "13.0")
    monkeypatch.setattr(torch.version, "hip", None, raising=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_capability",
        lambda device=None: state["cap"],
    )
    for mod in (
        glm_loop_swa_window,
        glm_loop_region_entry,
        bf16_bmm_small_m,
        bf16_gemv_small_m,
    ):
        monkeypatch.setattr(mod, "load_jit", fake_load_jit)
        monkeypatch.setattr(mod, "is_arch_support_pdl", lambda: True)

    calls = [
        lambda: glm_loop_swa_window._jit_swa_window_module.__wrapped__(
            False, False, False
        ),
        lambda: glm_loop_region_entry._jit_region_entry_module.__wrapped__(
            False, False, False
        ),
        lambda: bf16_bmm_small_m._jit_bmm_module.__wrapped__(1, 192, 6, 1, 1),
        lambda: bf16_bmm_small_m._jit_bmm_with_decode_prep_module.__wrapped__(
            1, 192, 6, 1, 1
        ),
        lambda: bf16_bmm_small_m._jit_bmm_mxfp8_module.__wrapped__(1, 512, 8, 2, False),
        lambda: bf16_gemv_small_m._jit_bf16_gemv_module.__wrapped__(1, 4, 2, False),
    ]

    for call in calls:
        call()
    assert len(loaded) == len(calls)

    state["cap"] = (8, 0)
    for call in calls:
        with pytest.raises(RuntimeError, match="requires SM90\\+"):
            call()
    assert len(loaded) == len(calls)


@pytest.mark.parametrize(
    "arch,expected",
    [
        ("sm90", False),
        ("sm100", True),
        ("sm103", True),
        ("sm120", False),
        ("sm130", False),
        ("gfx950", False),
        ("cpu", False),
    ],
)
def test_mxfp8_quant_dual_requires_cuda_sm100(fake_arch, arch, expected):
    from sglang.kernels.ops.gemm import mxfp8_quant_dual as mqd

    fake_arch(arch)
    assert mqd.is_supported_arch() is expected
    x = _FakeTensor((128, 6144), dtype=torch.bfloat16, device=torch.device("cuda:0"))
    assert mqd.can_use_mxfp8_quant_dual(x) is expected


@pytest.mark.parametrize(
    "is_sm100,is_sm90,expected",
    [
        (False, True, False),
        (True, False, True),
    ],
)
def test_dsa_indexer_bf16_and_mx_logits_require_sm100(
    monkeypatch, is_sm100, is_sm90, expected
):
    from sglang.srt.environ import envs
    from sglang.srt.layers.attention.dsa import utils as dsa_utils
    from sglang.srt.runtime_context import override_platform

    monkeypatch.setattr(dsa_utils, "is_cuda", lambda: True)
    with (
        envs.SGLANG_DSA_INDEXER_BF16_LOGITS.override(True),
        envs.SGLANG_DSA_INDEXER_MX_LOGITS.override(True),
        override_platform(is_sm100=is_sm100, is_sm90=is_sm90),
    ):
        assert dsa_utils.use_bf16_indexer_logits() is expected
        assert dsa_utils.use_mx_indexer_logits() is expected


@pytest.mark.parametrize(
    "arch,expected",
    [
        ("sm90", True),
        ("sm100", True),
        ("sm103", True),
        ("gfx950", False),
        ("cpu", False),
    ],
)
def test_sigmoid_topk_mega_pre_dispatch_requires_cuda(fake_arch, arch, expected):
    from sglang.kernels.ops.moe import sigmoid_topk_mega_pre_dispatch as fused

    fake_arch(arch)
    dev = torch.device("cuda:0")
    scores = _FakeTensor((4, 256), dtype=torch.float32, device=dev)
    bias = _FakeTensor((256,), dtype=torch.float32, device=dev)
    x = _FakeTensor((4, 6144), dtype=torch.bfloat16, device=dev)
    assert fused.covered(scores, bias, 8, x, None) is expected


@pytest.mark.parametrize(
    "platform_kwargs,expected",
    [
        (dict(is_cuda=True, is_hip=False, is_sm90=True, device_sm=90), True),
        (dict(is_cuda=True, is_hip=False, is_sm90=False, device_sm=90), True),
        (dict(is_cuda=True, is_hip=False, is_sm90=False, device_sm=80), False),
        (dict(is_cuda=True, is_hip=False, is_sm90=False, device_sm=89), False),
        (dict(is_cuda=True, is_hip=False, is_sm90=False, device_sm=100), False),
        (dict(is_cuda=True, is_hip=False, is_sm90=False, device_sm=103), False),
        (dict(is_cuda=False, is_hip=True, is_sm90=False, device_sm=90), False),
        (dict(is_cuda=False, is_hip=False, is_sm90=False, device_sm=90), False),
    ],
)
def test_glm_loop_hopper_sm90_requires_cuda_not_rocm_cap90(platform_kwargs, expected):
    from sglang.srt.arg_groups.model_overrides import glm_loop as glm_loop_overrides
    from sglang.srt.runtime_context import override_platform

    with override_platform(is_npu=False, is_xpu=False, **platform_kwargs):
        assert glm_loop_overrides._is_hopper_sm90() is expected


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
