#pragma once

#include <sgl_kernel/warp.cuh>

#include <sgl_kernel/deepseek_v4/fp8_utils.cuh>
#include <sgl_kernel/distributed/push/epilogue/common.cuh>

namespace sglang::device::distributed::push {

using tvm::ffi::TensorView, tvm::ffi::Optional;

/// `residual_out = bf16(x + residual)`, `out = rmsnorm(residual_out)`; with `kFp8G128`, also `out`'s 1x128 FP8 quant
/// with UE8M0 scales packed four to an int32, column-major and TMA-aligned (DeepGEMM's activation layout),
/// bit-identical to per_token_group_quant's packed path.
template <uint32_t kHiddenSize, bool kFp8G128 = false>
struct ResidualRMSNorm {
 public:
  using Vec = VecStorage<bf16_t>;
  template <uint32_t kClusterSize, uint32_t kNumWarps>
  using Smem = ClusterRowSum<kClusterSize, kNumWarps, 1>;
  static_assert(!kFp8G128 || kHiddenSize % 512 == 0, "a scale word holds 4 groups of 128 values");

  struct Params {
    bf16_t* out;                // [num_tokens, kHiddenSize]
    const bf16_t* residual;     // [num_tokens, kHiddenSize]
    bf16_t* residual_out;       // [num_tokens, kHiddenSize], may alias `residual`
    const bf16_t* norm_weight;  // [kHiddenSize]
    float eps;
    fp8_e4m3_t* quantized;     // [num_tokens, kHiddenSize] (kFp8G128)
    uint8_t* scales;           // int32 [num_tokens, kHiddenSize / 512], column-major, TMA-aligned (kFp8G128)
    uint32_t scale_col_bytes;  // byte stride between the scale columns (kFp8G128)
  };

  SGL_DEVICE ResidualRMSNorm(const Params& p, uint32_t row, uint32_t col, uint32_t vid)
      : m_params(p), m_row(row), m_col(col), m_vid(vid) {
    m_residual.load(assume_global(p.residual), m_vid);
    m_norm_weight.load(assume_global(p.norm_weight), col);
  }

  template <typename SmemT>
  SGL_DEVICE void store(const Vec& x, SmemT& smem) const {
    smem.wait_peers();
    Vec sum;
#pragma unroll
    for (uint32_t j = 0; j < kVecPairs<bf16_t>; ++j) {
      sum[j] = __hadd2(x[j], m_residual[j]);
    }
    sum.store(assume_global(m_params.residual_out), m_vid);
    const Vec normed = smem.rms_norm(sum, m_norm_weight, m_params.eps, 1.0f / kHiddenSize);
    normed.store(assume_global(m_params.out), m_vid);
    if constexpr (kFp8G128) quantize(normed);
  }

  static Params make_params(
      CallShape& shape,  //
      TensorView out,
      TensorView residual,
      TensorView residual_out,
      TensorView norm_weight,
      float eps,
      Optional<TensorView> quantized = {},
      Optional<TensorView> scales = {}) {
    CHECK_HOST(quantized.has_value() == kFp8G128 && scales.has_value() == kFp8G128);
    shape.verify_tensor(out, kHiddenSize);
    shape.verify_tensor(residual, kHiddenSize);
    shape.verify_tensor(residual_out, kHiddenSize);
    shape.verify_weight(norm_weight, kHiddenSize);
    uint32_t scale_col_bytes = 0;
    if constexpr (kFp8G128) {
      host::TensorMatcher({shape.m_tokens, kHiddenSize})  // quantized (output)
          .with_dtype<fp8_e4m3_t>()
          .with_device(shape.m_device)
          .ensure_alignment(16)
          .verify(*quantized);
      const int64_t num_tokens = shape.get_num_tokens();
      const int64_t padded_rows = (num_tokens + 3) / 4 * 4;
      const auto& sf = *scales;
      CHECK_HOST(
          sf.dim() == 2 && sf.size(0) == num_tokens && sf.size(1) == kHiddenSize / 512 && sf.stride(0) == 1 &&
          sf.stride(1) == padded_rows && sf.dtype().code == kDLInt && sf.dtype().bits == 32)
          << "scales must be the TMA-aligned column-major packed UE8M0 int32 [T, H / 512] view";
      scale_col_bytes = static_cast<uint32_t>(padded_rows * 4);
    }
    return {
        .out = get_pointer<bf16_t>(out),
        .residual = get_pointer<const bf16_t>(residual),
        .residual_out = get_pointer<bf16_t>(residual_out),
        .norm_weight = get_pointer<const bf16_t>(norm_weight),
        .eps = eps,
        .quantized = get_pointer<fp8_e4m3_t>(quantized),
        .scales = get_pointer<uint8_t>(scales),
        .scale_col_bytes = scale_col_bytes,
    };
  }

 private:
  /// A 128-group is 16 consecutive threads' vectors; the group's first thread writes its scale.
  SGL_DEVICE void quantize(const Vec& value) const {
    using deepseek_v4::fp8::cast_to_ue8m0;
    using deepseek_v4::fp8::inv_scale_ue8m0;
    bf16x2_t amax2 = math::abs(value[0]);
#pragma unroll
    for (uint32_t j = 1; j < kVecPairs<bf16_t>; ++j) {
      amax2 = math::max(amax2, math::abs(value[j]));
    }
    const auto amax2_f = cast<fp32x2_t>(warp::reduce_max<16>(amax2));
    const float amax = math::max(math::max(amax2_f.x, amax2_f.y), 1e-10f);
    const auto exp = cast_to_ue8m0(amax * (1.0f / DTypeTrait<fp8_e4m3_t>::kFloatMax));
    const float quant_scale = inv_scale_ue8m0(exp);
    const auto scale2 = cast<bf16x2_t>(fp32x2_t{quant_scale, quant_scale});
    AlignedVector<fp8x2_e4m3_t, kVecPairs<bf16_t>> q;
#pragma unroll
    for (uint32_t j = 0; j < kVecPairs<bf16_t>; ++j) {
      q[j] = static_cast<fp8x2_e4m3_t>(__hmul2(value[j], scale2));
    }
    q.store(m_params.quantized + static_cast<int64_t>(m_row) * kHiddenSize, m_col);
    if (m_col % 16 == 0) {
      const uint32_t g = m_col / 16;
      m_params.scales[(g / 4) * m_params.scale_col_bytes + m_row * 4 + g % 4] = static_cast<uint8_t>(exp);
    }
  }

  const Params& m_params;
  uint32_t m_row;
  uint32_t m_col;
  uint32_t m_vid;
  Vec m_residual;
  Vec m_norm_weight;
};

// MiniMax M3
static_assert(Epilogue<ResidualRMSNorm<6144>>);
// GLM-5
static_assert(Epilogue<ResidualRMSNorm<6144, true>>);

}  // namespace sglang::device::distributed::push
