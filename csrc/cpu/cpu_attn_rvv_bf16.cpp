// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

#include <bit>
#include <cstdint>

#include "cpu_types_riscv_defs.hpp"

namespace {

constexpr int32_t kColumns = 8;
constexpr int32_t kPVColumns = 16;

inline __bf16 exact_bf16(float value) {
  return std::bit_cast<__bf16>(
      static_cast<uint16_t>(std::bit_cast<uint32_t>(value) >> 16));
}

template <int32_t Rows>
inline void qk_tile(const float* __restrict query, const __bf16* __restrict key,
                    float* __restrict logits, int32_t depth, int64_t lda,
                    int64_t ldb, int64_t ldc) {
  const auto zero = RVVI(__riscv_vfmv_v_f_f32, LMUL_256)(0.f, kColumns);
#define QK_ROWS(Op) Op(0) Op(1) Op(2) Op(3) Op(4) Op(5) Op(6) Op(7)
#define INIT_ACC(i) fixed_fp32x8_t acc##i = zero;
  QK_ROWS(INIT_ACC)
#undef INIT_ACC
#pragma GCC unroll 4
  for (int32_t k = 0; k < depth; ++k) {
    const auto keys =
        RVVI(__riscv_vle16_v_bf16, LMUL_128)(key + k * ldb, kColumns);
#define ADD_ACC(i)                                                 \
  if constexpr (Rows > i) {                                        \
    acc##i = RVVI(__riscv_vfwmaccbf16_vf_f32, LMUL_256)(           \
        acc##i, exact_bf16(query[(i) * lda + k]), keys, kColumns); \
  }
    QK_ROWS(ADD_ACC)
#undef ADD_ACC
  }
#define STORE_ACC(i)                                                           \
  if constexpr (Rows > i) {                                                    \
    RVVI(__riscv_vse32_v_f32, LMUL_256)(logits + (i) * ldc, acc##i, kColumns); \
  }
  QK_ROWS(STORE_ACC)
#undef STORE_ACC
#undef QK_ROWS
}

#if __riscv_v_min_vlen == 128
constexpr int32_t kWideColumns = 16;
inline __bf16 exact_bf16(__bf16 value) { return value; }

template <int32_t Rows, typename Query>
inline void qk_wide_tile(const Query* __restrict query,
                         const __bf16* __restrict key, float* __restrict logits,
                         int32_t depth, int64_t lda, int64_t ldb, int64_t ldc) {
  const auto zero = RVVI(__riscv_vfmv_v_f_f32, LMUL_512)(0.f, kWideColumns);
  #define QK_ROWS(Op) Op(0) Op(1) Op(2) Op(3) Op(4) Op(5)
  #define INIT_ACC(i) fixed_fp32x16_t acc##i = zero;
  QK_ROWS(INIT_ACC)
  #undef INIT_ACC
  #pragma GCC unroll 4
  for (int32_t k = 0; k < depth; ++k) {
    const auto keys =
        RVVI(__riscv_vle16_v_bf16, LMUL_256)(key + k * ldb, kWideColumns);
  #define ADD_ACC(i)                                                     \
    if constexpr (Rows > i) {                                            \
      acc##i = RVVI(__riscv_vfwmaccbf16_vf_f32, LMUL_512)(               \
          acc##i, exact_bf16(query[(i) * lda + k]), keys, kWideColumns); \
    }
    QK_ROWS(ADD_ACC)
  #undef ADD_ACC
  }
  #define STORE_ACC(i)                                                \
    if constexpr (Rows > i) {                                         \
      RVVI(__riscv_vse32_v_f32, LMUL_512)(logits + (i) * ldc, acc##i, \
                                          kWideColumns);              \
    }
  QK_ROWS(STORE_ACC)
  #undef STORE_ACC
  #undef QK_ROWS
}
#endif

template <int32_t Rows>
inline void pv_tile(const float* __restrict probability,
                    const __bf16* __restrict value, float* __restrict output,
                    int32_t depth, int64_t lda, int64_t ldb, int64_t ldc,
                    bool accumulate) {
  const auto zero = RVVI(__riscv_vfmv_v_f_f32, LMUL_512)(0.f, kPVColumns);
#define PV_ROWS(Op) Op(0) Op(1) Op(2) Op(3) Op(4) Op(5)
#define INIT_ACC(i)                                                          \
  auto acc##i = zero;                                                        \
  if constexpr (Rows > i) {                                                  \
    if (accumulate) {                                                        \
      acc##i =                                                               \
          RVVI(__riscv_vle32_v_f32, LMUL_512)(output + i * ldc, kPVColumns); \
    }                                                                        \
  }
  PV_ROWS(INIT_ACC)
#undef INIT_ACC
#pragma GCC unroll 4
  for (int32_t k = 0; k < depth; ++k) {
    // Widen V once for the tile while retaining FP32 probabilities.
    const auto raw =
        RVVI(__riscv_vle16_v_bf16, LMUL_256)(value + k * ldb, kPVColumns);
    const auto values =
        RVVI(__riscv_vfwcvtbf16_f_f_v_f32, LMUL_512)(raw, kPVColumns);
#define ADD_ACC(i)                                             \
  if constexpr (Rows > i) {                                    \
    acc##i = RVVI(__riscv_vfmacc_vf_f32, LMUL_512)(            \
        acc##i, probability[i * lda + k], values, kPVColumns); \
  }
    PV_ROWS(ADD_ACC)
#undef ADD_ACC
  }
#define STORE_ACC(i)                                                           \
  if constexpr (Rows > i) {                                                    \
    RVVI(__riscv_vse32_v_f32, LMUL_512)(output + i * ldc, acc##i, kPVColumns); \
  }
  PV_ROWS(STORE_ACC)
#undef STORE_ACC
#undef PV_ROWS
}

}  // namespace

static void qk_base(const float* query, const void* key_cache, float* logits,
                    int32_t rows, int32_t cols, int32_t depth, int64_t lda,
                    int64_t ldb, int64_t ldc) {
  const auto* key = static_cast<const __bf16*>(key_cache);
  for (int32_t r = 0; r < rows;) {
    const int32_t remaining = rows - r;
    const int32_t count = remaining >= 8   ? 8
                          : remaining >= 4 ? 4
                          : remaining >= 2 ? 2
                                           : 1;
    const auto* a = query + r * lda;
    for (int32_t c = 0; c < cols; c += kColumns) {
      const auto* b = key + c;
      auto* out = logits + r * ldc + c;
      switch (count) {
        case 8:
          qk_tile<8>(a, b, out, depth, lda, ldb, ldc);
          break;
        case 4:
          qk_tile<4>(a, b, out, depth, lda, ldb, ldc);
          break;
        case 2:
          qk_tile<2>(a, b, out, depth, lda, ldb, ldc);
          break;
        default:
          qk_tile<1>(a, b, out, depth, lda, ldb, ldc);
          break;
      }
    }
    r += count;
  }
}

extern "C" void cpu_attn_rvv_bf16_pv16(const float* probability,
                                       const void* value_cache, float* output,
                                       int32_t cols, int32_t depth, int64_t lda,
                                       int64_t ldb, int64_t ldc,
                                       bool accumulate) {
  const auto* value = static_cast<const __bf16*>(value_cache);
  for (int32_t c = 0; c < cols; c += kPVColumns) {
    pv_tile<6>(probability, value + c, output + c, depth, lda, ldb, ldc,
               accumulate);
    pv_tile<6>(probability + 6 * lda, value + c, output + 6 * ldc + c, depth,
               lda, ldb, ldc, accumulate);
    pv_tile<4>(probability + 12 * lda, value + c, output + 12 * ldc + c, depth,
               lda, ldb, ldc, accumulate);
  }
}

#if __riscv_v_min_vlen == 128
namespace {

template <typename Query>
inline void qk_wide(const Query* query, const __bf16* key, float* out,
                    int32_t rows, int32_t cols, int32_t depth, int64_t lda,
                    int64_t ldb, int64_t ldc) {
  for (int32_t r = 0; r < rows;) {
    const int32_t remaining = rows - r;
    const int32_t count = remaining >= 6   ? 6
                          : remaining >= 4 ? 4
                          : remaining >= 2 ? 2
                                           : 1;
    const Query* a = query + r * lda;
    for (int32_t c = 0; c < cols; c += kWideColumns) {
      const auto* b = key + c;
      auto* dst = out + r * ldc + c;
      switch (count) {
        case 6:
          qk_wide_tile<6>(a, b, dst, depth, lda, ldb, ldc);
          break;
        case 4:
          qk_wide_tile<4>(a, b, dst, depth, lda, ldb, ldc);
          break;
        case 2:
          qk_wide_tile<2>(a, b, dst, depth, lda, ldb, ldc);
          break;
        default:
          qk_wide_tile<1>(a, b, dst, depth, lda, ldb, ldc);
          break;
      }
    }
    r += count;
  }
}

inline void pack_query(const float* source, __bf16* packed, long elements) {
  for (long i = 0; i < elements; i += 16) {
    const auto value = __riscv_vle32_v_f32m4(source + i, 16);
    const auto bits = __riscv_vreinterpret_v_f32m4_u32m4(value);
    const auto narrow = __riscv_vnsrl_wx_u16m2(bits, 16, 16);
    __riscv_vse16_v_bf16m2(packed + i,
                           __riscv_vreinterpret_v_u16m2_bf16m2(narrow), 16);
  }
}

}  // namespace
#endif

extern "C" void cpu_attn_rvv_bf16_qk(const float* query, const void* key_cache,
                                     float* logits, int32_t rows, int32_t cols,
                                     int32_t depth, int64_t lda, int64_t ldb,
                                     int64_t ldc) {
#if __riscv_v_min_vlen == 128
  // A wider key tile reduces scalar query loads while keeping each dot
  // product's FP32 accumulation order. The caller checks exact BF16 inputs.
  if (cols % kWideColumns == 0) {
    const auto* key = static_cast<const __bf16*>(key_cache);
    if (rows >= 12 && rows <= 16 && depth <= 256 && depth % 16 == 0) {
      // Larger query tiles amortize packing across the columns.
      alignas(64) __bf16 packed[16 * 256];
      if (lda == depth) {
        pack_query(query, packed, (int64_t)rows * depth);
      } else {
        for (int32_t row = 0; row < rows; ++row) {
          pack_query(query + row * lda, packed + row * depth, depth);
        }
      }
      qk_wide(packed, key, logits, rows, cols, depth, depth, ldb, ldc);
    } else {
      qk_wide(query, key, logits, rows, cols, depth, lda, ldb, ldc);
    }
    return;
  }
#endif
  qk_base(query, key_cache, logits, rows, cols, depth, lda, ldb, ldc);
}
