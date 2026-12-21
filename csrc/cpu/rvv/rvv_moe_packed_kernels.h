// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include <riscv_vector.h>

// Match the K-lane order used by rvv_pack_expert_weights_bf16.
static inline void pack_moe_input_row(const __bf16* source, __bf16* target,
                                      long k, long tile) {
  const long lanes = 2 * tile;
  const long steps = k / lanes;
  for (long lane = 0; lane < lanes; ++lane) {
    for (long col = 0; col < steps; col += tile) {
      const size_t vl = steps - col < tile ? steps - col : tile;
      const vbfloat16m2_t value = __riscv_vlse16_v_bf16m2(
          source + col * lanes + lane, lanes * sizeof(*source), vl);
      __riscv_vse16_v_bf16m2(target + lane * steps + col, value, vl);
    }
  }
  for (long col = lanes * steps; col < k; ++col) {
    target[col] = source[col];
  }
}

static inline void store_partial(float* sums, long lane, long tile,
                                 vfloat32m4_t value, size_t vl) {
  float* row = sums + (lane % tile) * tile;
  if (lane >= tile) {
    value = __riscv_vfadd_vv_f32m4(__riscv_vle32_v_f32m4(row, vl), value, vl);
  }
  __riscv_vse32_v_f32m4(row, value, vl);
}

#if defined(RVV_TARGET_EVB2)
static inline vfloat32m4_t reduce_k_lane(const float* first, size_t vl) {
  const long across_register = 4 * 16;
  const vfloat32m4_t a = __riscv_vle32_v_f32m4(first, vl);
  const vfloat32m4_t b = __riscv_vle32_v_f32m4(first + across_register, vl);
  const vfloat32m4_t c = __riscv_vle32_v_f32m4(first + 2 * across_register, vl);
  const vfloat32m4_t d = __riscv_vle32_v_f32m4(first + 3 * across_register, vl);
  return __riscv_vfadd_vv_f32m4(__riscv_vfadd_vv_f32m4(a, b, vl),
                                __riscv_vfadd_vv_f32m4(c, d, vl), vl);
}

// Reproduce EVB2's e32m4 vfredusum tree with contiguous output columns.
// V144 and V291 shortened prefill and grouped decode with this reduction.
static inline vfloat32m4_t reduce_output_columns(const float* sums, size_t vl) {
  vfloat32m4_t out = reduce_k_lane(sums, vl);
  for (long lane = 1; lane < 4; ++lane) {
    out = __riscv_vfadd_vv_f32m4(out, reduce_k_lane(sums + lane * 16, vl), vl);
  }
  return __riscv_vfadd_vf_f32m4(out, 0.0f, vl);
}
#endif

enum packed_moe_dtype {
  PACKED_MOE_BF16,
  PACKED_MOE_FP32_INPUT,
  PACKED_MOE_FP32_TILE,
};

// Reuse each packed weight vector across input rows and retain the two
// K accumulators per lane of the row-major dot product.
static inline __attribute__((always_inline)) void packed_tile_rows(
    const void* input, const void* weight, float* out, const int64_t* rows,
    long count, long row_divisor, long k, long n, long col, long tile,
    size_t vl, enum packed_moe_dtype dtype, bool permuted, long output_begin) {
  const bool fp32_input = dtype != PACKED_MOE_BF16;
  const bool fp32_weight = dtype == PACKED_MOE_FP32_TILE;
  const long accumulators = 2 * tile;
  const long steps = k / accumulators;
  const long vector_k = steps * accumulators;
  const long inc = permuted ? 1 : accumulators;
  const vfloat32m4_t zero = __riscv_vfmv_v_f_f32m4(0.0f, vl);
  const long i0 = (rows[0] / row_divisor) * k;
  const long i1 = count > 1 ? (rows[1] / row_divisor) * k : i0;
  const long i2 = count > 2 ? (rows[2] / row_divisor) * k : i0;
  const long i3 = count > 3 ? (rows[3] / row_divisor) * k : i0;
  const long i4 = count > 4 ? (rows[4] / row_divisor) * k : i0;
  const long i5 = count > 5 ? (rows[5] / row_divisor) * k : i0;
  // Each EVB2 partial sum spans 16 FP32 columns. Keep loads and stores of that
  // row within a single cache line.
  _Alignas(64) float partial[count][tile * tile];
  for (long lane = 0; lane < accumulators; ++lane) {
    vfloat32m4_t a0 = zero, a1 = zero, a2 = zero, a3 = zero, a4 = zero,
                 a5 = zero;
    const long weight_base = lane * steps * tile;
    const long first = permuted ? lane * steps : lane;
    if (fp32_input) {
      const float* x = input;
      for (long i = 0, j = first; i < steps; ++i, j += inc) {
        const long pos = weight_base + i * tile;
        const vfloat32m4_t w =
            fp32_weight
                ? __riscv_vle32_v_f32m4((const float*)weight + pos, vl)
                : __riscv_vfwcvtbf16_f_f_v_f32m4(
                      __riscv_vle16_v_bf16m2((const __bf16*)weight + pos, vl),
                      vl);
        a0 = __riscv_vfmacc_vf_f32m4(a0, x[i0 + j], w, vl);
        if (count > 1) a1 = __riscv_vfmacc_vf_f32m4(a1, x[i1 + j], w, vl);
        if (count > 2) a2 = __riscv_vfmacc_vf_f32m4(a2, x[i2 + j], w, vl);
        if (count > 3) a3 = __riscv_vfmacc_vf_f32m4(a3, x[i3 + j], w, vl);
        if (count > 4) a4 = __riscv_vfmacc_vf_f32m4(a4, x[i4 + j], w, vl);
        if (count > 5) a5 = __riscv_vfmacc_vf_f32m4(a5, x[i5 + j], w, vl);
      }
    } else {
      const __bf16* x = input;
      const __bf16* w_lane = (const __bf16*)weight + weight_base;
      for (long i = 0, j = first; i < steps; ++i, j += inc) {
        const vbfloat16m2_t w = __riscv_vle16_v_bf16m2(w_lane + i * tile, vl);
        a0 = __riscv_vfwmaccbf16_vf_f32m4(a0, x[i0 + j], w, vl);
        if (count > 1) a1 = __riscv_vfwmaccbf16_vf_f32m4(a1, x[i1 + j], w, vl);
        if (count > 2) a2 = __riscv_vfwmaccbf16_vf_f32m4(a2, x[i2 + j], w, vl);
        if (count > 3) a3 = __riscv_vfwmaccbf16_vf_f32m4(a3, x[i3 + j], w, vl);
        if (count > 4) a4 = __riscv_vfwmaccbf16_vf_f32m4(a4, x[i4 + j], w, vl);
        if (count > 5) a5 = __riscv_vfwmaccbf16_vf_f32m4(a5, x[i5 + j], w, vl);
      }
    }
    store_partial(partial[0], lane, tile, a0, vl);
    if (count > 1) store_partial(partial[1], lane, tile, a1, vl);
    if (count > 2) store_partial(partial[2], lane, tile, a2, vl);
    if (count > 3) store_partial(partial[3], lane, tile, a3, vl);
    if (count > 4) store_partial(partial[4], lane, tile, a4, vl);
    if (count > 5) store_partial(partial[5], lane, tile, a5, vl);
  }

  const vfloat32m1_t reduce_zero = __riscv_vfmv_v_f_f32m1(0.0f, 1);
  for (long r = 0; r < count; ++r) {
    const long output_row = output_begin < 0 ? rows[r] : output_begin + r;
#if defined(RVV_TARGET_EVB2)
    if (tile == 16 && vector_k == k) {
      __riscv_vse32_v_f32m4(out + output_row * n + col,
                            reduce_output_columns(partial[r], vl), vl);
      continue;
    }
#endif
    const long start = (rows[r] / row_divisor) * k;
    for (size_t channel = 0; channel < vl; ++channel) {
      const vfloat32m4_t sums = __riscv_vlse32_v_f32m4(
          partial[r] + channel, tile * sizeof(float), tile);
      float sum = __riscv_vfmv_f_s_f32m1_f32(
          __riscv_vfredusum_vs_f32m4_f32m1(sums, reduce_zero, tile));
      for (long i = vector_k; i < k; ++i) {
        const float x = fp32_input ? ((const float*)input)[start + i]
                                   : (float)((const __bf16*)input)[start + i];
        const long pos = i * tile + channel;
        const float w = fp32_weight ? ((const float*)weight)[pos]
                                    : (float)((const __bf16*)weight)[pos];
        sum += x * w;
      }
      out[output_row * n + col + channel] = sum;
    }
  }
}

static inline void packed_tile_with_output_order(
    const void* input, const void* weight, float* out, const int64_t* order,
    long begin, long end, long row_divisor, long k, long n, long col, long tile,
    size_t vl, enum packed_moe_dtype dtype, bool permuted, bool output_grouped) {
#if defined(RVV_TARGET_EVB2)
  // Specialize the full 16-column panels without changing the K-lane
  // reduction or the output permutation for grouped experts.
  if (permuted && tile == 16 && vl == 16) {
    if (dtype == PACKED_MOE_FP32_TILE && k == 512 && row_divisor == 1) {
      for (; end - begin >= 4; begin += 4) {
        packed_tile_rows(input, weight, out, order + begin, 4, 1, 512, n, col,
                         16, 16, PACKED_MOE_FP32_TILE, true,
                         output_grouped ? begin : -1);
      }
    }
    if (dtype == PACKED_MOE_BF16 && k == 2048) {
      // Reserve five-row groups for the remainder modulo four. Splitting
      // five rows into 4 + 1 would read the weight panel twice.
      const long tail = 5 * ((end - begin) % 4);
      for (; end - begin >= tail + 4; begin += 4) {
        packed_tile_rows(input, weight, out, order + begin, 4, row_divisor,
                         2048, n, col, 16, 16, PACKED_MOE_BF16, true,
                         output_grouped ? begin : -1);
      }
    }
  }
#endif
  if (dtype == PACKED_MOE_FP32_TILE) {
    for (; end - begin >= 6; begin += 6) {
      packed_tile_rows(input, weight, out, order + begin, 6, row_divisor, k, n,
                       col, tile, vl, dtype, permuted, output_grouped ? begin : -1);
    }
  }
  if (permuted) {
    for (; end - begin >= 5; begin += 5) {
      packed_tile_rows(input, weight, out, order + begin, 5, row_divisor, k, n,
                       col, tile, vl, dtype, true, output_grouped ? begin : -1);
    }
  }
  for (; end - begin >= 4; begin += 4) {
    packed_tile_rows(input, weight, out, order + begin, 4, row_divisor, k, n,
                     col, tile, vl, dtype, permuted, output_grouped ? begin : -1);
  }
  // Keep the row count constant so the tail performs only active FMAs.
  switch (end - begin) {
    case 1:
      packed_tile_rows(input, weight, out, order + begin, 1, row_divisor, k, n,
                       col, tile, vl, dtype, permuted, output_grouped ? begin : -1);
      break;
    case 2:
      packed_tile_rows(input, weight, out, order + begin, 2, row_divisor, k, n,
                       col, tile, vl, dtype, permuted, output_grouped ? begin : -1);
      break;
    case 3:
      packed_tile_rows(input, weight, out, order + begin, 3, row_divisor, k, n,
                       col, tile, vl, dtype, permuted, output_grouped ? begin : -1);
      break;
  }
}

static inline void packed_tile(const void* input, const void* weight,
                               float* out, const int64_t* order, long begin,
                               long end, long row_divisor, long k, long n,
                               long col, long tile, size_t vl,
                               enum packed_moe_dtype dtype, bool permuted) {
  packed_tile_with_output_order(input, weight, out, order, begin, end,
                                row_divisor, k, n, col, tile, vl, dtype,
                                permuted, false);
}
