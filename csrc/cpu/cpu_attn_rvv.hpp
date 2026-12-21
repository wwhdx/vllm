// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

#ifndef CPU_ATTN_RVV_HPP
#define CPU_ATTN_RVV_HPP

// RVV attention kernel using VLEN-agnostic RVVI() macros from
// cpu_types_riscv_defs.hpp.  The Mx8 tile GEMM uses 8 FP32 elements
// per vector (LMUL_256 bits of FP32 data), which maps to:
//   VLEN=128: m2 (256 bits = 8 x FP32)
//   VLEN=256: m1 (256 bits = 8 x FP32)
// Only VLEN=128 and VLEN=256 are supported; other VLENs (512, 1024)
// and scalar RISC-V builds fall back to VEC/VEC16.
#if defined(__riscv_v_min_vlen) && \
    (__riscv_v_min_vlen == 128 || __riscv_v_min_vlen == 256)

  #include "cpu_attn_impl.hpp"
  #include "cpu_types_riscv_defs.hpp"
  #include <riscv_vector.h>
  #include <type_traits>

  #ifdef VLLM_RVV_BF16_ATTN
bool cpu_has_rvv_bf16_fma();
  #endif

namespace cpu_attention {

  #ifdef VLLM_RVV_BF16_ATTN
extern "C" void cpu_attn_rvv_bf16_qk(const float* query, const void* key,
                                     float* logits, int32_t rows, int32_t cols,
                                     int32_t depth, int64_t lda, int64_t ldb,
                                     int64_t ldc);
    #if __riscv_v_min_vlen == 128
extern "C" void cpu_attn_rvv_bf16_qk2_partial(const float* query,
                                              const void* key, float* logits,
                                              int32_t cols, int64_t lda,
                                              int64_t ldb, int64_t ldc);
extern "C" void cpu_attn_rvv_bf16_qk2(const float* query, const void* key,
                                      float* logits, int64_t lda, int64_t ldc);
extern "C" void cpu_attn_rvv_bf16_pv2(const float* probability,
                                      const void* value, float* output,
                                      int32_t depth, int64_t lda, int64_t ldb,
                                      int64_t ldc, bool accumulate);
extern "C" void cpu_attn_rvv_bf16_pv8_partial(const float* probability,
                                              const void* value_cache,
                                              float* output, int32_t depth,
                                              int64_t ldc, bool accumulate);
extern "C" void cpu_attn_rvv_bf16_pv8_tiled(const float* probability,
                                            const void* value, float* output,
                                            int64_t ldc, bool accumulate);
    #endif
extern "C" void cpu_attn_rvv_bf16_pv16(const float* probability,
                                       const void* value, float* output,
                                       int32_t cols, int32_t depth, int64_t lda,
                                       int64_t ldb, int64_t ldc,
                                       bool accumulate);
  #endif

namespace {

  #define BLOCK_SIZE_ALIGNMENT 32
  #define HEAD_SIZE_ALIGNMENT 32
  #define MAX_Q_HEAD_NUM_PER_ITER 16

// ============================================================================
// B-matrix row loading: load 8 elements as FP32
// ============================================================================

template <typename kv_cache_t>
FORCE_INLINE fixed_fp32x8_t load_row8_B_as_f32(const kv_cache_t* p, size_t vl);

template <>
FORCE_INLINE fixed_fp32x8_t load_row8_B_as_f32<float>(const float* p,
                                                      size_t vl) {
  return RVVI(__riscv_vle32_v_f32, LMUL_256)(p, vl);
}

template <>
FORCE_INLINE fixed_fp32x8_t load_row8_B_as_f32<c10::Half>(const c10::Half* p,
                                                          size_t vl) {
  #ifdef __riscv_zvfh
  fixed_fp16x8_t h = RVVI(__riscv_vle16_v_f16, LMUL_128)(
      reinterpret_cast<const _Float16*>(p), vl);
  return RVVI(__riscv_vfwcvt_f_f_v_f32, LMUL_256)(h, vl);
  #else
  alignas(16) float tmp[8];
  for (size_t i = 0; i < vl; ++i) {
    tmp[i] = static_cast<float>(p[i]);
  }
  return RVVI(__riscv_vle32_v_f32, LMUL_256)(tmp, vl);
  #endif
}

template <>
FORCE_INLINE fixed_fp32x8_t
load_row8_B_as_f32<c10::BFloat16>(const c10::BFloat16* p, size_t vl) {
  #ifdef __riscv_zvfbfmin
  fixed_bf16x8_t bf = RVVI(__riscv_vle16_v_bf16, LMUL_128)(
      reinterpret_cast<const __bf16*>(p), vl);
  return RVVI(__riscv_vfwcvtbf16_f_f_v_f32, LMUL_256)(bf, vl);
  #else
  fixed_u16x8_t raw = RVVI(__riscv_vle16_v_u16, LMUL_128)(
      reinterpret_cast<const uint16_t*>(p), vl);
  fixed_u32x8_t wide = RVVI(__riscv_vzext_vf2_u32, LMUL_256)(raw, vl);
  fixed_u32x8_t shifted = RVVI(__riscv_vsll_vx_u32, LMUL_256)(wide, 16, vl);
  return RVVI4(__riscv_vreinterpret_v_u32, LMUL_256, _f32, LMUL_256)(shifted);
  #endif
}

// ============================================================================
// Micro kernel: Mx8 tile, K unrolled by 4, RVV scalar-broadcast FMA
// ============================================================================
//
// RVV has no lane-indexed FMA; instead we load A elements as scalars and
// use vfmacc_vf (scalar * vector + accumulator).
//
// The 8-column tile uses LMUL_256 bits of FP32 data:
//   VLEN=128: m2 (2 regs per accumulator), M=8 => 18 of 32 regs
//   VLEN=256: m1 (1 reg  per accumulator), M=8 =>  9 of 32 regs

template <int32_t M, typename kv_cache_t>
FORCE_INLINE void gemm_micro_rvv_fma_Mx8_Ku4(
    const float* __restrict A,       // [M x K]
    const kv_cache_t* __restrict B,  // [K x 8]
    float* __restrict C,             // [M x 8]
    int64_t lda, int64_t ldb, int64_t ldc, int32_t K, bool accumulate,
    size_t vl) {
  static_assert(1 <= M && M <= 8, "M must be in [1,8]");

  #define ROWS_APPLY(OP) OP(0) OP(1) OP(2) OP(3) OP(4) OP(5) OP(6) OP(7)
  #define IF_M(i) if constexpr (M > (i))

  #define DECL_A(i) const float* a##i = A + (i) * lda;
  ROWS_APPLY(DECL_A)
  #undef DECL_A

  #define DECL_ACC(i) fixed_fp32x8_t acc##i;
  ROWS_APPLY(DECL_ACC)
  #undef DECL_ACC

  #define INIT_ACC(i)                                                    \
    IF_M(i) {                                                            \
      if (accumulate) {                                                  \
        acc##i = RVVI(__riscv_vle32_v_f32, LMUL_256)(C + (i) * ldc, vl); \
      } else {                                                           \
        acc##i = RVVI(__riscv_vfmv_v_f_f32, LMUL_256)(0.f, vl);          \
      }                                                                  \
    }
  ROWS_APPLY(INIT_ACC)
  #undef INIT_ACC

  int32_t k = 0;

  for (; k + 3 < K; k += 4) {
    {
      fixed_fp32x8_t b =
          load_row8_B_as_f32<kv_cache_t>(B + (int64_t)(k + 0) * ldb, vl);
  #define STEP_K0(i)                                                          \
    IF_M(i) {                                                                 \
      acc##i = RVVI(__riscv_vfmacc_vf_f32, LMUL_256)(acc##i, *(a##i + k + 0), \
                                                     b, vl);                  \
    }
      ROWS_APPLY(STEP_K0)
  #undef STEP_K0
    }
    {
      fixed_fp32x8_t b =
          load_row8_B_as_f32<kv_cache_t>(B + (int64_t)(k + 1) * ldb, vl);
  #define STEP_K1(i)                                                          \
    IF_M(i) {                                                                 \
      acc##i = RVVI(__riscv_vfmacc_vf_f32, LMUL_256)(acc##i, *(a##i + k + 1), \
                                                     b, vl);                  \
    }
      ROWS_APPLY(STEP_K1)
  #undef STEP_K1
    }
    {
      fixed_fp32x8_t b =
          load_row8_B_as_f32<kv_cache_t>(B + (int64_t)(k + 2) * ldb, vl);
  #define STEP_K2(i)                                                          \
    IF_M(i) {                                                                 \
      acc##i = RVVI(__riscv_vfmacc_vf_f32, LMUL_256)(acc##i, *(a##i + k + 2), \
                                                     b, vl);                  \
    }
      ROWS_APPLY(STEP_K2)
  #undef STEP_K2
    }
    {
      fixed_fp32x8_t b =
          load_row8_B_as_f32<kv_cache_t>(B + (int64_t)(k + 3) * ldb, vl);
  #define STEP_K3(i)                                                          \
    IF_M(i) {                                                                 \
      acc##i = RVVI(__riscv_vfmacc_vf_f32, LMUL_256)(acc##i, *(a##i + k + 3), \
                                                     b, vl);                  \
    }
      ROWS_APPLY(STEP_K3)
  #undef STEP_K3
    }
  }

  for (; k < K; ++k) {
    fixed_fp32x8_t b = load_row8_B_as_f32<kv_cache_t>(B + (int64_t)k * ldb, vl);
  #define TAIL_ROW(i)                                                        \
    IF_M(i) {                                                                \
      acc##i =                                                               \
          RVVI(__riscv_vfmacc_vf_f32, LMUL_256)(acc##i, *(a##i + k), b, vl); \
    }
    ROWS_APPLY(TAIL_ROW)
  #undef TAIL_ROW
  }

  #define STORE_ROW(i) \
    IF_M(i) { RVVI(__riscv_vse32_v_f32, LMUL_256)(C + (i) * ldc, acc##i, vl); }
  ROWS_APPLY(STORE_ROW)
  #undef STORE_ROW

  #undef ROWS_APPLY
  #undef IF_M
}

// ============================================================================
// Macro kernel: dispatch M tiles of {8,4,2,1}, step N by 8
// ============================================================================

template <int32_t N, typename kv_cache_t>
FORCE_INLINE void gemm_macro_rvv_fma_Mx8_Ku4(
    const float* __restrict A, const kv_cache_t* __restrict B,
    float* __restrict C, int32_t M, int32_t K, int64_t lda, int64_t ldb,
    int64_t ldc, bool accumulate, int32_t cols = N) {
  static_assert(N % 8 == 0, "N must be a multiple of 8");
  for (int32_t m = 0; m < M;) {
    int32_t mb = (M - m >= 8) ? 8 : (M - m >= 4) ? 4 : (M - m >= 2) ? 2 : 1;
    const float* Ab = A + m * lda;
    float* Cb = C + m * ldc;

    for (int32_t n = 0; n < cols; n += 8) {
      const size_t vl = std::min(8, cols - n);
      const kv_cache_t* Bn = B + n;
      float* Cn = Cb + n;
      switch (mb) {
        case 8:
          gemm_micro_rvv_fma_Mx8_Ku4<8, kv_cache_t>(Ab, Bn, Cn, lda, ldb, ldc,
                                                    K, accumulate, vl);
          break;
        case 4:
          gemm_micro_rvv_fma_Mx8_Ku4<4, kv_cache_t>(Ab, Bn, Cn, lda, ldb, ldc,
                                                    K, accumulate, vl);
          break;
        case 2:
          gemm_micro_rvv_fma_Mx8_Ku4<2, kv_cache_t>(Ab, Bn, Cn, lda, ldb, ldc,
                                                    K, accumulate, vl);
          break;
        default:
          gemm_micro_rvv_fma_Mx8_Ku4<1, kv_cache_t>(Ab, Bn, Cn, lda, ldb, ldc,
                                                    K, accumulate, vl);
          break;
      }
    }
    m += mb;
  }
}

// ============================================================================
// TileGemm wrapper — plugs into AttentionMainLoop
// ============================================================================

template <typename kv_cache_t>
class TileGemmRVV {
 public:
  template <AttentionGemmPhase phase, int32_t k_size>
  FORCE_INLINE static void gemm(
      const int32_t m_size, float* __restrict__ a_tile,
      kv_cache_t* __restrict__ b_tile, float* __restrict__ c_tile,
      const int64_t lda, const int64_t ldb, const int64_t ldc,
      const int32_t block_size, const int32_t dynamic_k_size,
      const bool accum_c, [[maybe_unused]] const bool qk_bf16 = false,
      [[maybe_unused]] const void* packed_query = nullptr,
      int32_t valid_keys = BLOCK_SIZE_ALIGNMENT) {
    if constexpr (phase == AttentionGemmPhase::QK) {
      if (valid_keys < BLOCK_SIZE_ALIGNMENT) {
  #if defined(VLLM_RVV_BF16_ATTN) && __riscv_v_min_vlen == 128
        if constexpr (k_size == 256 &&
                      std::is_same_v<kv_cache_t, c10::BFloat16>) {
          if (m_size == 2 && !accum_c && __riscv_vlenb() == 16 &&
              cpu_has_rvv_bf16_fma()) {
            cpu_attn_rvv_bf16_qk2_partial(a_tile, b_tile, c_tile, valid_keys,
                                          lda, ldb, ldc);
            return;
          }
          if (packed_query != nullptr) {
            cpu_attn_rvv_bf16_qk32_packed_partial(packed_query, b_tile, c_tile,
                                                  m_size, valid_keys, ldb, ldc);
            return;
          }
        }
  #endif
        // Use a short VL for the final key group. The following tiled
        // softcap/ALiBi and mask passes still expect all logits initialized.
        gemm_macro_rvv_fma_Mx8_Ku4<BLOCK_SIZE_ALIGNMENT, kv_cache_t>(
            a_tile, b_tile, c_tile, m_size, k_size, lda, ldb, ldc, accum_c,
            valid_keys);
        for (int32_t row = 0; row < m_size; ++row) {
          std::fill(c_tile + row * ldc + valid_keys,
                    c_tile + row * ldc + BLOCK_SIZE_ALIGNMENT, 0.f);
        }
        return;
      }
  #ifdef VLLM_RVV_BF16_ATTN
      if constexpr (std::is_same_v<kv_cache_t, c10::BFloat16>) {
    #if __riscv_v_min_vlen == 128
        if (packed_query != nullptr) {
          cpu_attn_rvv_bf16_qk32_packed(packed_query, b_tile, c_tile, ldb, ldc);
          if (m_size == 16) {
            cpu_attn_rvv_bf16_qk32_packed(
                static_cast<const __bf16*>(packed_query) + 8 * k_size, b_tile,
                c_tile + 8 * ldc, ldb, ldc);
          }
          return;
        }
        if constexpr (k_size == 256 && BLOCK_SIZE_ALIGNMENT == 32) {
          if (m_size == 2 && ldb == 32 && !accum_c && !qk_bf16 &&
              __riscv_vlenb() == 16 && cpu_has_rvv_bf16_fma()) {
            cpu_attn_rvv_bf16_qk2(a_tile, b_tile, c_tile, lda, ldc);
            return;
          }
        }
    #endif
        if (qk_bf16 && !accum_c) {
          cpu_attn_rvv_bf16_qk(a_tile, b_tile, c_tile, m_size,
                               BLOCK_SIZE_ALIGNMENT, k_size, lda, ldb, ldc);
          return;
        }
      }
  #endif
      gemm_macro_rvv_fma_Mx8_Ku4<BLOCK_SIZE_ALIGNMENT, kv_cache_t>(
          a_tile, b_tile, c_tile, m_size, k_size, lda, ldb, ldc, accum_c);
    } else {
  #ifdef VLLM_RVV_BF16_ATTN
      if constexpr (std::is_same_v<kv_cache_t, c10::BFloat16>) {
    #if __riscv_v_min_vlen == 128
        if (m_size == 8 && lda == BLOCK_SIZE_ALIGNMENT &&
            ldb == RvvTiledValueWidth && ldc == 256 && cpu_has_rvv_bf16_fma()) {
          if (dynamic_k_size == BLOCK_SIZE_ALIGNMENT) {
            cpu_attn_rvv_bf16_pv8_tiled(a_tile, b_tile, c_tile, ldc, accum_c);
          } else {
            cpu_attn_rvv_bf16_pv8_partial(a_tile, b_tile, c_tile,
                                          dynamic_k_size, ldc, accum_c);
          }
          return;
        }
        if (m_size == 2 && cpu_has_rvv_bf16_fma()) {
          cpu_attn_rvv_bf16_pv2(a_tile, b_tile, c_tile, dynamic_k_size, lda,
                                ldb, ldc, accum_c);
          return;
        }
    #endif
        if (m_size == 16 && cpu_has_rvv_bf16_fma()) {
          cpu_attn_rvv_bf16_pv16(a_tile, b_tile, c_tile, HEAD_SIZE_ALIGNMENT,
                                 dynamic_k_size, lda, ldb, ldc, accum_c);
          return;
        }
      }
  #endif
      gemm_macro_rvv_fma_Mx8_Ku4<HEAD_SIZE_ALIGNMENT, kv_cache_t>(
          a_tile, b_tile, c_tile, m_size, dynamic_k_size, lda, ldb, ldc,
          accum_c);
    }
  }
};

}  // namespace

// ============================================================================
// AttentionImpl<ISA::RVV> — mirrors ISA::NEON specialization
// ============================================================================

template <typename scalar_t, int64_t head_dim, typename kv_cache_scalar_t>
class AttentionImpl<ISA::RVV, scalar_t, head_dim, kv_cache_scalar_t> {
 public:
  using query_t = scalar_t;
  using q_buffer_t = float;
  using kv_cache_t = scalar_t;
  using TileGemm = TileGemmRVV<kv_cache_t>;
  using logits_buffer_t = float;
  using partial_output_buffer_t = float;
  using prob_buffer_t = float;

  constexpr static int64_t BlockSizeAlignment = BLOCK_SIZE_ALIGNMENT;
  constexpr static int64_t HeadDimAlignment = HEAD_SIZE_ALIGNMENT;
  constexpr static int64_t MaxQHeadNumPerIteration = MAX_Q_HEAD_NUM_PER_ITER;
  constexpr static int64_t HeadDim = head_dim;
  constexpr static ISA ISAType = ISA::RVV;
  constexpr static bool scale_on_logits = false;

  static_assert(HeadDim % HeadDimAlignment == 0);
  static_assert(HeadDimAlignment % 8 == 0);
  static_assert(BlockSizeAlignment % 8 == 0);

 public:
  template <template <typename tile_gemm_t> typename attention>
  FORCE_INLINE void execute_attention(DEFINE_CPU_ATTENTION_PARAMS) {
    attention<TileGemm> attention_iteration;
    attention_iteration(CPU_ATTENTION_PARAMS);
  }

  constexpr static int64_t k_cache_token_group_stride(
      const int32_t block_size) {
    return BlockSizeAlignment;
  }

  constexpr static int64_t v_cache_token_group_stride(
      const int32_t block_size) {
    return head_dim * BlockSizeAlignment;
  }

  constexpr static int64_t v_cache_head_group_stride(const int32_t block_size) {
    return HeadDimAlignment;
  }

  static bool can_use_bf16_qk([[maybe_unused]] const float* q_buffer,
                              [[maybe_unused]] int64_t elements,
                              [[maybe_unused]] int32_t kv_tokens,
                              [[maybe_unused]] void* packed_query,
                              [[maybe_unused]] bool tiled_decode = false) {
  #ifdef VLLM_RVV_BF16_ATTN
    if constexpr (std::is_same_v<scalar_t, c10::BFloat16>) {
      // Short decode splits also use the packed 8-head kernel. Keep the
      // exactness check below for scales that cannot be represented in BF16.
      if (kv_tokens < 256 && !(tiled_decode && packed_query)) return false;
      if (!cpu_has_rvv_bf16_fma()) return false;
      // Check the scaled query once before reusing it across KV blocks.
      constexpr size_t vl = 16;
      auto bits = RVVI(__riscv_vmv_v_x_u32, LMUL_512)(0, vl);
      for (int64_t i = 0; i < elements; i += vl) {
        const auto values =
            RVVI(__riscv_vle32_v_f32, LMUL_512)(q_buffer + i, vl);
        const auto raw =
            RVVI4(__riscv_vreinterpret_v_f32, LMUL_512, _u32, LMUL_512)(values);
        bits = RVVI(__riscv_vor_vv_u32, LMUL_512)(bits, raw, vl);
    #if __riscv_v_min_vlen == 128
        if (packed_query != nullptr) {
          const auto narrow = __riscv_vnsrl_wx_u16m2(raw, 16, vl);
          __riscv_vse16_v_bf16m2(static_cast<__bf16*>(packed_query) + i,
                                 __riscv_vreinterpret_v_u16m2_bf16m2(narrow),
                                 vl);
        }
    #endif
      }
      const auto zero = __riscv_vmv_v_x_u32m1(0, 1);
      const auto combined =
          RVVI3(__riscv_vredor_vs_u32, LMUL_512, _u32m1)(bits, zero, vl);
      return (__riscv_vmv_x_s_u32m1_u32(combined) & 0xffffU) == 0;
    }
  #endif
    return false;
  }

  static void copy_q_heads_tile(scalar_t* __restrict__ src,
                                float* __restrict__ q_buffer,
                                const int32_t q_num,
                                const int32_t q_heads_per_kv,
                                const int64_t q_num_stride,
                                const int64_t q_head_stride, float scale) {
    static_assert(head_dim % 16 == 0);
    constexpr int32_t unroll_size = head_dim / 16;
    using load_vec_t = typename VecTypeTrait<scalar_t>::vec_t;

    vec_op::FP32Vec16 scale_vec(scale);
    for (int32_t q_num_idx = 0; q_num_idx < q_num; ++q_num_idx) {
      for (int32_t q_head_idx = 0; q_head_idx < q_heads_per_kv; ++q_head_idx) {
        scalar_t* __restrict__ curr_q =
            src + q_num_idx * q_num_stride + q_head_idx * q_head_stride;
        float* __restrict__ curr_q_buffer =
            q_buffer + q_num_idx * q_heads_per_kv * head_dim +
            q_head_idx * head_dim;

        vec_op::unroll_loop<int32_t, unroll_size>([&](int32_t i) {
          load_vec_t vec(curr_q);
          vec_op::FP32Vec16 fp32_vec(vec);
          fp32_vec = fp32_vec * scale_vec;
          fp32_vec.save(curr_q_buffer);

          curr_q += 16;
          curr_q_buffer += 16;
        });
      }
    }
  }

  static void reshape_and_cache(
      const scalar_t* __restrict__ key, const scalar_t* __restrict__ value,
      scalar_t* __restrict__ key_cache, scalar_t* __restrict__ value_cache,
      const int64_t* __restrict__ slot_mapping, const int64_t token_num,
      const int64_t key_token_num_stride, const int64_t value_token_num_stride,
      const int64_t head_num, const int64_t key_head_num_stride,
      const int64_t value_head_num_stride, const int64_t num_blocks,
      const int64_t num_blocks_stride, const int64_t cache_head_num_stride,
      const int64_t block_size, const int64_t block_size_stride,
      const float /*k_inv*/ = 0.0f, const float /*v_inv*/ = 0.0f,
      const bool tiled_kv = false) {
    // Keep small KV writes on the calling thread to avoid a team launch.
    const int64_t elements = token_num * head_num * head_dim;
    const int64_t key_pitch = tiled_kv ? BlockSizeAlignment : block_size;
  #pragma omp parallel for collapse(2) if (elements > 1024)
    for (int64_t token_idx = 0; token_idx < token_num; ++token_idx) {
      for (int64_t head_idx = 0; head_idx < head_num; ++head_idx) {
        const int64_t pos = slot_mapping[token_idx];
        if (pos < 0) {
          continue;
        }

        const int64_t block_idx = pos / block_size;
        const int64_t block_offset = pos % block_size;
        const int64_t tile_offset =
            block_offset / BlockSizeAlignment * BlockSizeAlignment * head_dim;
        const int64_t tile_lane = block_offset % BlockSizeAlignment;
        {
          const scalar_t* key_start_ptr = key +
                                          token_idx * key_token_num_stride +
                                          head_idx * key_head_num_stride;
          scalar_t* key_cache_start_ptr =
              key_cache + block_idx * num_blocks_stride +
              head_idx * cache_head_num_stride +
              (tiled_kv ? tile_offset + tile_lane : block_offset);

          {
            const ptrdiff_t byte_stride = key_pitch * sizeof(scalar_t);
            int64_t i = 0;
            for (; i < head_dim;) {
              size_t vl;
              if constexpr (std::is_same_v<scalar_t, float>) {
                vl = __riscv_vsetvl_e32m2(head_dim - i);
                vfloat32m2_t v = __riscv_vle32_v_f32m2(
                    reinterpret_cast<const float*>(key_start_ptr + i), vl);
                __riscv_vsse32_v_f32m2(reinterpret_cast<float*>(
                                           key_cache_start_ptr + i * key_pitch),
                                       byte_stride, v, vl);
              } else {
                vl = __riscv_vsetvl_e16m1(head_dim - i);
                vuint16m1_t v = __riscv_vle16_v_u16m1(
                    reinterpret_cast<const uint16_t*>(key_start_ptr + i), vl);
                __riscv_vsse16_v_u16m1(reinterpret_cast<uint16_t*>(
                                           key_cache_start_ptr + i * key_pitch),
                                       byte_stride, v, vl);
              }
              i += vl;
            }
          }
        }
        {
          const scalar_t* value_start_ptr = value +
                                            token_idx * value_token_num_stride +
                                            head_idx * value_head_num_stride;
          scalar_t* value_cache_start_ptr = value_cache +
                                            block_idx * num_blocks_stride +
                                            head_idx * cache_head_num_stride;
          if (tiled_kv) {
            for (int64_t col = 0; col < head_dim; col += RvvTiledValueWidth) {
              auto* dest = value_cache_start_ptr + tile_offset +
                           col * BlockSizeAlignment +
                           tile_lane * RvvTiledValueWidth;
              std::memcpy(dest, value_start_ptr + col,
                          RvvTiledValueWidth * sizeof(scalar_t));
            }
          } else {
            std::memcpy(value_cache_start_ptr + block_offset * head_dim,
                        value_start_ptr, sizeof(scalar_t) * head_dim);
          }
        }
      }
    }
  }
};

}  // namespace cpu_attention

  #undef BLOCK_SIZE_ALIGNMENT
  #undef HEAD_SIZE_ALIGNMENT
  #undef MAX_Q_HEAD_NUM_PER_ITER

#endif  // __riscv_v_min_vlen == 128 || 256

#endif  // CPU_ATTN_RVV_HPP
