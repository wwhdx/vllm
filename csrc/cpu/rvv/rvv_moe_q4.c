// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

#include <float.h>
#include <limits.h>
#include <stdbool.h>
#include <stdint.h>

#include <riscv_vector.h>

enum { q4_group = 32, q4_bytes = q4_group / 2, q4_max = 7 };

static inline vfloat32m4_t widen_bf16(vuint16m2_t bits) {
  return __riscv_vfwcvtbf16_f_f_v_f32m4(
      __riscv_vreinterpret_v_u16m2_bf16m2(bits), q4_bytes);
}

static inline vuint8m1_t quantize_half(vuint16m2_t bits, float scale,
                                       float inverse, bool divide) {
  const vfloat32m4_t value = widen_bf16(bits);
  const vfloat32m4_t normalized =
      divide ? __riscv_vfdiv_vf_f32m4(value, scale, q4_bytes)
             : __riscv_vfmul_vf_f32m4(value, inverse, q4_bytes);
  const vint32m4_t rounded =
      __riscv_vfcvt_x_f_v_i32m4_rm(normalized, __RISCV_FRM_RNE, q4_bytes);
  const vint16m2_t words = __riscv_vncvt_x_x_w_i16m2(rounded, q4_bytes);
  return __riscv_vreinterpret_v_i8m1_u8m1(
      __riscv_vncvt_x_x_w_i8m1(words, q4_bytes));
}

// Quantize each group of 32 along K with absmax/7. The low nibbles
// store its first 16 signed values, and the high nibbles the next 16.
int rvv_quantize_q4_bf16(const uint16_t* source, uint8_t* codes, float* scales,
                         long rows, long width) {
  if (!source || !codes || !scales || rows <= 0 || width <= 0 ||
      width % q4_group != 0 || rows > LONG_MAX / width) {
    return 0;
  }

  const long blocks = rows * (width / q4_group);
  int valid = 1;
#pragma omp parallel for schedule(static) reduction(&& : valid)
  for (long block = 0; block < blocks; ++block) {
    const uint16_t* input = source + block * q4_group;
    const vuint16m2_t first = __riscv_vle16_v_u16m2(input, q4_bytes);
    const vuint16m2_t second =
        __riscv_vle16_v_u16m2(input + q4_bytes, q4_bytes);
    const vuint16m2_t magnitude = __riscv_vmaxu_vv_u16m2(
        __riscv_vand_vx_u16m2(first, 0x7fff, q4_bytes),
        __riscv_vand_vx_u16m2(second, 0x7fff, q4_bytes), q4_bytes);
    const vuint16m1_t zero = __riscv_vmv_v_x_u16m1(0, 1);
    const uint16_t max_bits = __riscv_vmv_x_s_u16m1_u16(
        __riscv_vredmaxu_vs_u16m2_u16m1(magnitude, zero, q4_bytes));
    if (max_bits >= 0x7f80) {
      valid = 0;
      continue;
    }

    const uint32_t absmax_bits = (uint32_t)max_bits << 16;
    float absmax;
    __builtin_memcpy(&absmax, &absmax_bits, sizeof(absmax));
    const float scale = absmax / q4_max;
    scales[block] = scale;
    // A nonzero BF16 subnormal can yield a reciprocal outside FP32 range.
    const bool divide = scale != 0.0f && scale < FLT_MIN;
    const float inverse = scale >= FLT_MIN ? 1.0f / scale : 0.0f;
    const vuint8m1_t lo = __riscv_vand_vx_u8m1(
        quantize_half(first, scale, inverse, divide), 0xf, q4_bytes);
    const vuint8m1_t hi = __riscv_vsll_vx_u8m1(
        quantize_half(second, scale, inverse, divide), 4, q4_bytes);
    __riscv_vse8_v_u8m1(codes + block * q4_bytes,
                        __riscv_vor_vv_u8m1(lo, hi, q4_bytes), q4_bytes);
  }
  return valid;
}

static inline float reduce_q4(vfloat32m4_t sum) {
  const vfloat32m1_t zero = __riscv_vfmv_v_f_f32m1(0.0f, 1);
  return __riscv_vfmv_f_s_f32m1_f32(
      __riscv_vfredusum_vs_f32m4_f32m1(sum, zero, q4_bytes));
}

static inline vfloat32m4_t unpack_high_nibbles(vint8m1_t packed) {
  const vint8m1_t values = __riscv_vsra_vx_i8m1(packed, 4, q4_bytes);
  return __riscv_vfwcvt_f_x_v_f32m4(__riscv_vsext_vf2_i16m2(values, q4_bytes),
                                    q4_bytes);
}

static inline float dot_q4(const void* x, const uint8_t* codes,
                           const float* scales, long width, bool bf16_inputs) {
  vfloat32m4_t sum = __riscv_vfmv_v_f_f32m4(0.0f, q4_bytes);
  for (long i = 0, block = 0; i < width; i += q4_group, ++block) {
    const vint8m1_t packed =
        __riscv_vle8_v_i8m1((const int8_t*)codes + block * q4_bytes, q4_bytes);
    const vfloat32m4_t lo =
        unpack_high_nibbles(__riscv_vsll_vx_i8m1(packed, 4, q4_bytes));
    const vfloat32m4_t hi = unpack_high_nibbles(packed);
    const vfloat32m4_t a =
        bf16_inputs ? widen_bf16(__riscv_vle16_v_u16m2((const uint16_t*)x + i,
                                                       q4_bytes))
                    : __riscv_vle32_v_f32m4((const float*)x + i, q4_bytes);
    const vfloat32m4_t b =
        bf16_inputs
            ? widen_bf16(__riscv_vle16_v_u16m2(
                  (const uint16_t*)x + i + q4_bytes, q4_bytes))
            : __riscv_vle32_v_f32m4((const float*)x + i + q4_bytes, q4_bytes);
    const vfloat32m4_t first = __riscv_vfmul_vv_f32m4(lo, a, q4_bytes);
    const vfloat32m4_t partial =
        __riscv_vfmacc_vv_f32m4(first, hi, b, q4_bytes);
    sum = __riscv_vfmacc_vf_f32m4(sum, scales[block], partial, q4_bytes);
  }
  return reduce_q4(sum);
}

static inline float dot_quant_bf16(const __bf16* x, const uint8_t* codes,
                                   const float* scales, long width) {
  return dot_q4(x, codes, scales, width, true);
}

static inline float dot_quant_f32(const float* x, const uint8_t* codes,
                                  const float* scales, long width) {
  return dot_q4(x, codes, scales, width, false);
}

static inline vfloat32m4_t dot_q4_partial(const void* x, long i,
                                          vfloat32m4_t lo, vfloat32m4_t hi,
                                          bool bf16_inputs) {
  const vfloat32m4_t a =
      bf16_inputs
          ? widen_bf16(__riscv_vle16_v_u16m2((const uint16_t*)x + i, q4_bytes))
          : __riscv_vle32_v_f32m4((const float*)x + i, q4_bytes);
  const vfloat32m4_t b =
      bf16_inputs
          ? widen_bf16(__riscv_vle16_v_u16m2((const uint16_t*)x + i + q4_bytes,
                                             q4_bytes))
          : __riscv_vle32_v_f32m4((const float*)x + i + q4_bytes, q4_bytes);
  const vfloat32m4_t first = __riscv_vfmul_vv_f32m4(lo, a, q4_bytes);
  return __riscv_vfmacc_vv_f32m4(first, hi, b, q4_bytes);
}

static inline void dot_q4_pair(const void* x0, const void* x1,
                               const uint8_t* codes, const float* scales,
                               long width, float* y0, float* y1,
                               bool bf16_inputs) {
  vfloat32m4_t sum0 = __riscv_vfmv_v_f_f32m4(0.0f, q4_bytes);
  vfloat32m4_t sum1 = sum0;
#if defined(__clang__)
  #pragma clang loop unroll(disable)
#endif
  for (long i = 0, block = 0; i < width; i += q4_group, ++block) {
    const vint8m1_t packed =
        __riscv_vle8_v_i8m1((const int8_t*)codes + block * q4_bytes, q4_bytes);
    const vfloat32m4_t lo =
        unpack_high_nibbles(__riscv_vsll_vx_i8m1(packed, 4, q4_bytes));
    const vfloat32m4_t hi = unpack_high_nibbles(packed);
    // Share only the integer expansion. Each route uses the single-route
    // FP32 multiply, FMA, group scaling, and final reduction order.
    const float scale = scales[block];
    const vfloat32m4_t dot0 = dot_q4_partial(x0, i, lo, hi, bf16_inputs);
    sum0 = __riscv_vfmacc_vf_f32m4(sum0, scale, dot0, q4_bytes);
    const vfloat32m4_t dot1 = dot_q4_partial(x1, i, lo, hi, bf16_inputs);
    sum1 = __riscv_vfmacc_vf_f32m4(sum1, scale, dot1, q4_bytes);
  }
  *y0 = reduce_q4(sum0);
  *y1 = reduce_q4(sum1);
}

static inline void dot_quant_bf16_pair(const __bf16* x0, const __bf16* x1,
                                       const uint8_t* codes,
                                       const float* scales, long width,
                                       float* y0, float* y1) {
  dot_q4_pair(x0, x1, codes, scales, width, y0, y1, true);
}

static inline void dot_quant_f32_pair(const float* x0, const float* x1,
                                      const uint8_t* codes, const float* scales,
                                      long width, float* y0, float* y1) {
  dot_q4_pair(x0, x1, codes, scales, width, y0, y1, false);
}

#define RVV_MOE_CODE_DIVISOR 2
#define RVV_MOE_PAIRED_DOTS
// The paired route kernels amortize decoding across many pairs in prefill.
#define RVV_MOE_MIN_PAIRED_TOKENS 128
#include "rvv_moe_quantized.h"

int rvv_moe_q4_bf16(const uint16_t* x, const uint8_t* w13,
                    const float* scales13, const uint8_t* w2,
                    const float* scales2, const int32_t* ids,
                    const float* weights, uint16_t* output, float* act,
                    float* expert_output, int64_t* order, int64_t* offsets,
                    long tokens, long hidden, long intermediate, long topk,
                    long experts) {
  return run_quantized_moe((const __bf16*)x, w13, scales13, w2, scales2, ids,
                           weights, (__bf16*)output, act, expert_output, order,
                           offsets, tokens, hidden, intermediate, topk,
                           experts);
}
