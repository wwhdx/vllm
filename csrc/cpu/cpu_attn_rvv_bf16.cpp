// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

#include <algorithm>
#include <bit>
#include <cstdint>

#include "cpu_types_riscv_defs.hpp"
#include "rvv/rvv_kv_layout.hpp"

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
constexpr int32_t kFullKeyLine = 32;
inline __bf16 exact_bf16(__bf16 value) { return value; }

template <int32_t Rows>
inline void qk_full_key_line(const __bf16* __restrict query,
                             const __bf16* __restrict key,
                             float* __restrict logits, int32_t depth,
                             int64_t lda, int64_t ldb, int64_t ldc,
                             size_t vl = kFullKeyLine) {
  static_assert(Rows == 2 || Rows == 3);
  const auto zero = __riscv_vfmv_v_f_f32m8(0.f, vl);
  auto first = zero;
  auto second = zero;
  auto third = zero;
  #pragma GCC unroll 2
  for (int32_t k = 0; k < depth; ++k) {
    const auto keys = __riscv_vle16_v_bf16m4(key + k * ldb, vl);
    first = __riscv_vfwmaccbf16_vf_f32m8(first, query[k], keys, vl);
    second = __riscv_vfwmaccbf16_vf_f32m8(second, query[lda + k], keys, vl);
    if constexpr (Rows == 3) {
      third = __riscv_vfwmaccbf16_vf_f32m8(third, query[2 * lda + k], keys, vl);
    }
  }
  __riscv_vse32_v_f32m8(logits, first, vl);
  __riscv_vse32_v_f32m8(logits + ldc, second, vl);
  if constexpr (Rows == 3) {
    __riscv_vse32_v_f32m8(logits + 2 * ldc, third, vl);
  }
}

// Keep three independent FMA chains when five query rows remain. Each pass
// computes two full rows and one disjoint half of the last row, so no dot
// product needs a partial-sum reduction or an extra key load.
template <int Half>
inline void qk_two_and_half_rows(const __bf16* query, const __bf16* last_query,
                                 const __bf16* key, float* logits,
                                 float* last_logits, int64_t ldb, int64_t ldc) {
  constexpr int depth = 256;
  auto first = __riscv_vfmv_v_f_f32m8(0.f, kFullKeyLine);
  auto second = first;
  auto half = __riscv_vfmv_v_f_f32m4(0.f, kWideColumns);
  #pragma GCC unroll 1
  for (int k = 0; k < depth; ++k) {
    const auto keys = __riscv_vle16_v_bf16m4(key + k * ldb, kFullKeyLine);
    const auto subset = __riscv_vget_v_bf16m4_bf16m2(keys, Half);
    first = __riscv_vfwmaccbf16_vf_f32m8(first, query[k], keys, kFullKeyLine);
    second = __riscv_vfwmaccbf16_vf_f32m8(second, query[depth + k], keys,
                                          kFullKeyLine);
    half =
        __riscv_vfwmaccbf16_vf_f32m4(half, last_query[k], subset, kWideColumns);
  }
  __riscv_vse32_v_f32m8(logits, first, kFullKeyLine);
  __riscv_vse32_v_f32m8(logits + ldc, second, kFullKeyLine);
  __riscv_vse32_v_f32m4(last_logits + Half * kWideColumns, half, kWideColumns);
}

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

__attribute__((always_inline)) inline void accumulate_pv_quartets(
    const float*& probability, const __bf16*& value, vfloat32m4_t& a0,
    vfloat32m4_t& a1, vfloat32m4_t& a2, vfloat32m4_t& a3, int positions) {
  const __bf16* next;
  constexpr int pitch = cpu_attention::RvvTiledValueWidth * sizeof(__bf16);

  // Four FP32 accumulators and four widened V rows fill the vector register
  // file. Keep one vtype for each set of four FMAs in KV order.
  asm volatile(
      "1:\n"
      "vl2re16.v v18, (%[value])\n"
      "addi %[next], %[value], %[row1]\n"
      "vl2re16.v v22, (%[next])\n"
      "addi %[next], %[value], %[row2]\n"
      "vl2re16.v v26, (%[next])\n"
      "addi %[next], %[value], %[row3]\n"
      "vl2re16.v v30, (%[next])\n"
      "vsetivli zero, 16, e16,m2,ta,ma\n"
      "vfwcvtbf16.f.f.v v16, v18\n"
      "vfwcvtbf16.f.f.v v20, v22\n"
      "vfwcvtbf16.f.f.v v24, v26\n"
      "vfwcvtbf16.f.f.v v28, v30\n"
      "vsetivli zero, 16, e32,m4,ta,ma\n"
      "flw ft0, 0(%[prob])\nflw ft1, 128(%[prob])\n"
      "flw ft2, 256(%[prob])\nflw ft3, 384(%[prob])\n"
      "vfmacc.vf %[a0], ft0, v16\nvfmacc.vf %[a1], ft1, v16\n"
      "vfmacc.vf %[a2], ft2, v16\nvfmacc.vf %[a3], ft3, v16\n"
      "flw ft0, 4(%[prob])\nflw ft1, 132(%[prob])\n"
      "flw ft2, 260(%[prob])\nflw ft3, 388(%[prob])\n"
      "vfmacc.vf %[a0], ft0, v20\nvfmacc.vf %[a1], ft1, v20\n"
      "vfmacc.vf %[a2], ft2, v20\nvfmacc.vf %[a3], ft3, v20\n"
      "flw ft0, 8(%[prob])\nflw ft1, 136(%[prob])\n"
      "flw ft2, 264(%[prob])\nflw ft3, 392(%[prob])\n"
      "vfmacc.vf %[a0], ft0, v24\nvfmacc.vf %[a1], ft1, v24\n"
      "vfmacc.vf %[a2], ft2, v24\nvfmacc.vf %[a3], ft3, v24\n"
      "flw ft0, 12(%[prob])\nflw ft1, 140(%[prob])\n"
      "flw ft2, 268(%[prob])\nflw ft3, 396(%[prob])\n"
      "vfmacc.vf %[a0], ft0, v28\nvfmacc.vf %[a1], ft1, v28\n"
      "vfmacc.vf %[a2], ft2, v28\nvfmacc.vf %[a3], ft3, v28\n"
      "addi %[prob], %[prob], 16\n"
      "add %[value], %[value], %[step]\n"
      "addi %[positions], %[positions], -1\nbnez %[positions], 1b\n"
      : [a0] "+&vr"(a0), [a1] "+&vr"(a1), [a2] "+&vr"(a2), [a3] "+&vr"(a3),
        [value] "+&r"(value), [prob] "+&r"(probability),
        [positions] "+&r"(positions), [next] "=&r"(next)
      : [row1] "i"(pitch), [row2] "i"(2 * pitch), [row3] "i"(3 * pitch),
        [step] "r"(4 * pitch)
      : "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25",
        "v26", "v27", "v28", "v29", "v30", "v31", "ft0", "ft1", "ft2", "ft3",
        "vl", "vtype", "memory");
}

__attribute__((always_inline)) inline void accumulate_pv_tiled_four_heads(
    const float* probability, const __bf16* value, vfloat32m4_t& a0,
    vfloat32m4_t& a1, vfloat32m4_t& a2, vfloat32m4_t& a3, int32_t depth = 32) {
  int positions = depth / 4;
  if (positions > 0) {
    accumulate_pv_quartets(probability, value, a0, a1, a2, a3, positions);
  }
  // The assembly updates both input pointers past the last complete quartet.
  for (int k = 0; k < depth % 4; ++k) {
    const auto raw = __riscv_vle16_v_bf16m2(
        value + k * cpu_attention::RvvTiledValueWidth, 16);
    const auto row = __riscv_vfwcvtbf16_f_f_v_f32m4(raw, 16);
    a0 = __riscv_vfmacc_vf_f32m4(a0, probability[k], row, 16);
    a1 = __riscv_vfmacc_vf_f32m4(a1, probability[32 + k], row, 16);
    a2 = __riscv_vfmacc_vf_f32m4(a2, probability[64 + k], row, 16);
    a3 = __riscv_vfmacc_vf_f32m4(a3, probability[96 + k], row, 16);
  }
}

void pv_tiled_four_heads(const float* probability, const __bf16* value,
                         float* output, int64_t ldc, bool accumulate,
                         int32_t depth = 32) {
  constexpr size_t cols = 16;
  const auto zero = __riscv_vfmv_v_f_f32m4(0.f, cols);
  auto a0 = accumulate ? __riscv_vle32_v_f32m4(output, cols) : zero;
  auto a1 = accumulate ? __riscv_vle32_v_f32m4(output + ldc, cols) : zero;
  auto a2 = accumulate ? __riscv_vle32_v_f32m4(output + 2 * ldc, cols) : zero;
  auto a3 = accumulate ? __riscv_vle32_v_f32m4(output + 3 * ldc, cols) : zero;
  accumulate_pv_tiled_four_heads(probability, value, a0, a1, a2, a3, depth);
  __riscv_vse32_v_f32m4(output, a0, cols);
  __riscv_vse32_v_f32m4(output + ldc, a1, cols);
  __riscv_vse32_v_f32m4(output + 2 * ldc, a2, cols);
  __riscv_vse32_v_f32m4(output + 3 * ldc, a3, cols);
}

}  // namespace

static inline void pv8_tiled(const float* probability, const void* value_cache,
                             float* output, int32_t depth, int64_t ldc,
                             bool accumulate) {
  const auto* value = static_cast<const __bf16*>(value_cache);
  for (int row = 0; row < 8; row += 4) {
    for (int col = 0; col < 32; col += 16) {
      pv_tiled_four_heads(probability + row * 32, value + col,
                          output + row * ldc + col, ldc, accumulate, depth);
    }
  }
}

extern "C" void cpu_attn_rvv_bf16_pv8_partial(const float* probability,
                                              const void* value_cache,
                                              float* output, int32_t depth,
                                              int64_t ldc, bool accumulate) {
  pv8_tiled(probability, value_cache, output, depth, ldc, accumulate);
}

extern "C" void cpu_attn_rvv_bf16_pv8_tiled(const float* probability,
                                            const void* value_cache,
                                            float* output, int64_t ldc,
                                            bool accumulate) {
  pv8_tiled(probability, value_cache, output, 32, ldc, accumulate);
}

namespace {

template <int heads, typename RescaleMask>
void pv_tiled_pair(const float (*probability)[heads * 32],
                   const void* const* value, const float (*rescale)[heads],
                   const RescaleMask* rescale_mask, float* output,
                   bool accumulate, int32_t last_tokens = 32) {
  constexpr int cols = 16;
  constexpr int head_dim = 256;
  constexpr int positions = 32;
  constexpr int tiled_width = cpu_attention::RvvTiledValueWidth;
  for (int head = 0; head < heads; head += 4) {
    for (int col = 0; col < head_dim; col += cols) {
      float* dst = output + head * head_dim + col;
      const auto zero = __riscv_vfmv_v_f_f32m4(0.f, cols);
      auto a0 = accumulate ? __riscv_vle32_v_f32m4(dst, cols) : zero;
      auto a1 = accumulate ? __riscv_vle32_v_f32m4(dst + head_dim, cols) : zero;
      auto a2 =
          accumulate ? __riscv_vle32_v_f32m4(dst + 2 * head_dim, cols) : zero;
      auto a3 =
          accumulate ? __riscv_vle32_v_f32m4(dst + 3 * head_dim, cols) : zero;
      const int offset =
          col / tiled_width * tiled_width * positions + col % tiled_width;
      for (int tile = 0; tile < 2; ++tile) {
        const uint8_t mask = (rescale_mask[tile] >> head) & 15;
        if (mask != 0) {
          const float* scale = rescale[tile] + head;
          if (mask & 1) a0 = __riscv_vfmul_vf_f32m4(a0, scale[0], cols);
          if (mask & 2) a1 = __riscv_vfmul_vf_f32m4(a1, scale[1], cols);
          if (mask & 4) a2 = __riscv_vfmul_vf_f32m4(a2, scale[2], cols);
          if (mask & 8) a3 = __riscv_vfmul_vf_f32m4(a3, scale[3], cols);
        }
        accumulate_pv_tiled_four_heads(
            probability[tile] + head * positions,
            static_cast<const __bf16*>(value[tile]) + offset, a0, a1, a2, a3,
            tile == 0 ? positions : last_tokens);
      }
      __riscv_vse32_v_f32m4(dst, a0, cols);
      __riscv_vse32_v_f32m4(dst + head_dim, a1, cols);
      __riscv_vse32_v_f32m4(dst + 2 * head_dim, a2, cols);
      __riscv_vse32_v_f32m4(dst + 3 * head_dim, a3, cols);
    }
  }
}

}  // namespace

namespace cpu_attention {

void cpu_attn_rvv_bf16_pv_pair_partial(const float (*probability)[8 * 32],
                                       const void* const* value,
                                       const float (*rescale)[8],
                                       const uint8_t* masks, float* output,
                                       int32_t last_tokens, bool accumulate) {
  pv_tiled_pair<8>(probability, value, rescale, masks, output, accumulate,
                   last_tokens);
}

void cpu_attn_rvv_bf16_pv_pair_partial(const float (*probability)[16 * 32],
                                       const void* const* value,
                                       const float (*rescale)[16],
                                       const uint16_t* masks, float* output,
                                       int32_t last_tokens, bool accumulate) {
  pv_tiled_pair<16>(probability, value, rescale, masks, output, accumulate,
                    last_tokens);
}

}  // namespace cpu_attention

extern "C" void cpu_attn_rvv_bf16_pv8_tiled_pair(
    const float (*probability)[8 * 32], const void* const* value,
    const float (*rescale)[8], const uint8_t* rescale_mask, float* output,
    bool accumulate) {
  pv_tiled_pair<8>(probability, value, rescale, rescale_mask, output,
                   accumulate);
}

extern "C" void cpu_attn_rvv_bf16_pv16_tiled_pair(
    const float (*probability)[16 * 32], const void* const* value,
    const float (*rescale)[16], const uint16_t* rescale_mask, float* output,
    bool accumulate) {
  pv_tiled_pair<16>(probability, value, rescale, rescale_mask, output,
                    accumulate);
}

namespace {

// A short QK tile and a two-row PV tile both multiply FP32 scalars by
// BF16 rows. Widen two rows per vtype change. Keep the short query in
// FP32 even when the long-context path packs queries as BF16.
// Partial QK uses VL-bounded loads for both strided key rows. Whole-register
// loads ignore VL and would consume padding after the last mapped slot.
template <bool Contiguous, bool Partial = false>
__attribute__((always_inline)) inline void accumulate_two_rows(
    const float* x0, const float* x1, const __bf16* weights, int depth,
    int64_t ldb, vfloat32m8_t& first, vfloat32m8_t& second, int32_t vl = 32) {
  const float* end = x0 + depth;
  const auto stride = ldb * sizeof(__bf16);
  asm volatile(
      R"(
      1:
      .irp i, 0,8,16,24
        .if %c[partial]
          vsetvli zero, %[cols], e16, m4, ta, ma
          vle16.v v24, (%[w])
          add %[w], %[w], %[stride]
          vle16.v v28, (%[w])
          add %[w], %[w], %[stride]
        .elseif %c[contiguous]
          vl8re16.v v24, (%[w])
          addi %[w], %[w], 128
        .else
          vl4re16.v v24, (%[w])
          add %[w], %[w], %[stride]
          vl4re16.v v28, (%[w])
          add %[w], %[w], %[stride]
        .endif
        .if !%c[partial]
          vsetvli t0, zero, e16, m4, ta, ma
        .endif
        vfwcvtbf16.f.f.v v16, v24
        vfwcvtbf16.f.f.v v24, v28
        flw ft0, \i(%[x0])
        flw ft1, \i(%[x1])
        flw ft2, 4+\i(%[x0])
        flw ft3, 4+\i(%[x1])
        vsetvli zero, zero, e32, m8, ta, ma
        vfmacc.vf %[a], ft0, v16
        vfmacc.vf %[b], ft1, v16
        vfmacc.vf %[a], ft2, v24
        vfmacc.vf %[b], ft3, v24
      .endr
      addi %[x0], %[x0], 32
      addi %[x1], %[x1], 32
      bne %[x0], %[end], 1b
    )"
      : [a] "+&vr"(first), [b] "+&vr"(second), [w] "+&r"(weights),
        [x0] "+&r"(x0), [x1] "+&r"(x1)
      : [end] "r"(end), [stride] "r"(stride), [contiguous] "i"(Contiguous),
        [partial] "i"(Partial), [cols] "r"(vl)
      : "t0", "ft0", "ft1", "ft2", "ft3", "vl", "vtype", "memory", "v16", "v17",
        "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27",
        "v28", "v29", "v30", "v31");
}

}  // namespace

extern "C" void cpu_attn_rvv_bf16_qk2_partial(const float* query,
                                              const void* key, float* logits,
                                              int32_t cols, int64_t lda,
                                              int64_t ldb, int64_t ldc) {
  const auto* keys = static_cast<const __bf16*>(key);
  auto first = __riscv_vfmv_v_f_f32m8(0.f, cols);
  auto second = first;
  accumulate_two_rows<false, true>(query, query + lda, keys, 256, ldb, first,
                                   second, cols);
  __riscv_vse32_v_f32m8(logits, first, cols);
  __riscv_vse32_v_f32m8(logits + ldc, second, cols);
  std::fill(logits + cols, logits + 32, 0.f);
  std::fill(logits + ldc + cols, logits + ldc + 32, 0.f);
}

extern "C" void cpu_attn_rvv_bf16_qk2(const float* query, const void* key,
                                      float* logits, int64_t lda, int64_t ldc) {
  auto first = __riscv_vfmv_v_f_f32m8(0.f, 32);
  auto second = first;
  accumulate_two_rows<true>(query, query + lda, static_cast<const __bf16*>(key),
                            256, 32, first, second);
  __riscv_vse32_v_f32m8(logits, first, 32);
  __riscv_vse32_v_f32m8(logits + ldc, second, 32);
}

extern "C" void cpu_attn_rvv_bf16_pv2(const float* __restrict probability,
                                      const void* __restrict value_cache,
                                      float* __restrict output, int32_t depth,
                                      int64_t lda, int64_t ldb, int64_t ldc,
                                      bool accumulate) {
  constexpr size_t cols = 32;
  const auto* value = static_cast<const __bf16*>(value_cache);
  auto first = accumulate ? __riscv_vle32_v_f32m8(output, cols)
                          : __riscv_vfmv_v_f_f32m8(0.f, cols);
  auto second = accumulate ? __riscv_vle32_v_f32m8(output + ldc, cols) : first;

  if (depth == 32 && __riscv_vlenb() == 16) {
    accumulate_two_rows<false>(probability, probability + lda, value, depth,
                               ldb, first, second);
  } else {
    // One widening load supplies all 32 output columns of both query heads.
    // Each lane still accumulates FP32 probabilities in KV token order.
  #pragma GCC unroll 4
    for (int32_t k = 0; k < depth; ++k) {
      const auto raw = __riscv_vle16_v_bf16m4(value + k * ldb, cols);
      const auto values = __riscv_vfwcvtbf16_f_f_v_f32m8(raw, cols);
      first = __riscv_vfmacc_vf_f32m8(first, probability[k], values, cols);
      second =
          __riscv_vfmacc_vf_f32m8(second, probability[lda + k], values, cols);
    }
  }
  __riscv_vse32_v_f32m8(output, first, cols);
  __riscv_vse32_v_f32m8(output + ldc, second, cols);
}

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

extern "C" void cpu_attn_rvv_bf16_qk32_packed_partial(
    const void* query, const void* key, float* logits, int32_t rows,
    int32_t cols, int64_t ldb, int64_t ldc) {
  constexpr int depth = 256;
  const auto* packed = static_cast<const __bf16*>(query);
  const auto* keys = static_cast<const __bf16*>(key);
  // A partial group must not read K lanes beyond the request. Preserve
  // the full 32-lane logits pitch used by masking and softmax.
  for (int row = 0; row < rows; row += 8) {
    for (int i = 0; i < 8; ++i) {
      std::fill(logits + i * ldc + cols, logits + i * ldc + 32, 0.f);
    }
    qk_full_key_line<3>(packed, keys, logits, depth, depth, ldb, ldc, cols);
    qk_full_key_line<3>(packed + 3 * depth, keys, logits + 3 * ldc, depth,
                        depth, ldb, ldc, cols);
    qk_full_key_line<2>(packed + 6 * depth, keys, logits + 6 * ldc, depth,
                        depth, ldb, ldc, cols);
    logits += 8 * ldc;
    packed += 8 * depth;
  }
}

extern "C" void cpu_attn_rvv_bf16_qk32_packed(const void* query,
                                              const void* key, float* logits,
                                              int64_t ldb, int64_t ldc) {
  constexpr int32_t depth = 256;
  const auto* packed = static_cast<const __bf16*>(query);
  const auto* keys = static_cast<const __bf16*>(key);
  // Three m8 accumulators leave registers for the 32 BF16 key positions.
  qk_full_key_line<3>(packed, keys, logits, depth, depth, ldb, ldc);
  if (__riscv_vlenb() == 16) {
    const auto* last_query = packed + 7 * depth;
    auto* last_logits = logits + 7 * ldc;
    qk_two_and_half_rows<0>(packed + 3 * depth, last_query, keys,
                            logits + 3 * ldc, last_logits, ldb, ldc);
    qk_two_and_half_rows<1>(packed + 5 * depth, last_query, keys,
                            logits + 5 * ldc, last_logits, ldb, ldc);
    return;
  }
  qk_full_key_line<3>(packed + 3 * depth, keys, logits + 3 * ldc, depth, depth,
                      ldb, ldc);
  qk_full_key_line<2>(packed + 6 * depth, keys, logits + 6 * ldc, depth, depth,
                      ldb, ldc);
}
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
    const bool full_key_line =
        rows == 8 && cols == kFullKeyLine && depth == 256;
    if (full_key_line ||
        (rows >= 12 && rows <= 16 && depth <= 256 && depth % 16 == 0)) {
      alignas(64) __bf16 packed[16 * 256];
      if (lda == depth) {
        pack_query(query, packed, (int64_t)rows * depth);
      } else {
        for (int32_t row = 0; row < rows; ++row) {
          pack_query(query + row * lda, packed + row * depth, depth);
        }
      }
      if (full_key_line) {
        cpu_attn_rvv_bf16_qk32_packed(packed, key, logits, ldb, ldc);
      } else {
        qk_wide(packed, key, logits, rows, cols, depth, depth, ldb, ldc);
      }
    } else {
      qk_wide(query, key, logits, rows, cols, depth, lda, ldb, ldc);
    }
    return;
  }
#endif
  qk_base(query, key_cache, logits, rows, cols, depth, lda, ldb, ldc);
}
