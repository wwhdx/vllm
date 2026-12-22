// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

#include <limits.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include <riscv_vector.h>

enum { q8_group_size = 32, q8_max = 127 };

// Each weight row is stored as signed bytes, with one FP32 scale per K group.
int rvv_quantize_q8_bf16(const uint16_t* source, int8_t* codes, float* scales,
                         long rows, long k) {
  if (source == NULL || codes == NULL || scales == NULL || rows <= 0 ||
      k <= 0 || k % q8_group_size != 0 || rows > LONG_MAX / k) {
    return 0;
  }

  const long groups = rows * (k / q8_group_size);
  int valid = 1;
#pragma omp parallel for schedule(static) reduction(& : valid)
  for (long group = 0; group < groups; ++group) {
    const size_t vl = q8_group_size;
    const long offset = group * q8_group_size;
    const vuint16m4_t bits = __riscv_vle16_v_u16m4(source + offset, vl);
    const vuint16m4_t magnitude = __riscv_vand_vx_u16m4(bits, 0x7fff, vl);
    const vuint16m1_t zero = __riscv_vmv_v_x_u16m1(0, 1);
    const uint16_t max_bf16 = __riscv_vmv_x_s_u16m1_u16(
        __riscv_vredmaxu_vs_u16m4_u16m1(magnitude, zero, vl));
    if (max_bf16 >= 0x7f80) {
      valid = 0;
      continue;
    }

    const uint32_t max_bits = (uint32_t)max_bf16 << 16;
    float maximum;
    memcpy(&maximum, &max_bits, sizeof(maximum));
    const float scale = maximum / q8_max;
    scales[group] = scale;
    const vfloat32m8_t input = __riscv_vfwcvtbf16_f_f_v_f32m8(
        __riscv_vreinterpret_v_u16m4_bf16m4(bits), vl);
    const vfloat32m8_t normalized =
        __riscv_vfdiv_vf_f32m8(input, scale == 0.0f ? 1.0f : scale, vl);
    const vint16m4_t rounded = __riscv_vfncvt_x_f_w_i16m4_rm(normalized, 0, vl);
    __riscv_vse8_v_i8m2(codes + offset, __riscv_vncvt_x_x_w_i8m2(rounded, vl),
                        vl);
  }
  return valid;
}

static inline vfloat32m8_t load_q8_group(const uint8_t* codes, float scale,
                                         size_t vl) {
  const vint8m2_t compact = __riscv_vle8_v_i8m2((const int8_t*)codes, vl);
  const vint32m8_t expanded = __riscv_vsext_vf4_i32m8(compact, vl);
  return __riscv_vfmul_vf_f32m8(__riscv_vfcvt_f_x_v_f32m8(expanded, vl), scale,
                                vl);
}

static inline float sum_q8_group(vfloat32m8_t sum, size_t vl) {
  const vfloat32m1_t zero = __riscv_vfmv_v_f_f32m1(0.0f, 1);
  return __riscv_vfmv_f_s_f32m1_f32(
      __riscv_vfredusum_vs_f32m8_f32m1(sum, zero, vl));
}

static inline float dot_quant_f32(const float* x, const uint8_t* codes,
                                  const float* scales, long width) {
  const size_t vl = q8_group_size;
  vfloat32m8_t sum = __riscv_vfmv_v_f_f32m8(0.0f, vl);
  for (long offset = 0; offset < width; offset += q8_group_size) {
    const vfloat32m8_t values = __riscv_vle32_v_f32m8(x + offset, vl);
    const vfloat32m8_t weight =
        load_q8_group(codes + offset, scales[offset / q8_group_size], vl);
    sum = __riscv_vfmacc_vv_f32m8(sum, values, weight, vl);
  }
  return sum_q8_group(sum, vl);
}

static inline void dot_quant_f32_pair(const float* x0, const float* x1,
                                      const uint8_t* codes, const float* scales,
                                      long width, float* y0, float* y1) {
  const size_t vl = q8_group_size;
  vfloat32m8_t sum0 = __riscv_vfmv_v_f_f32m8(0.0f, vl), sum1 = sum0;
#pragma clang loop unroll(disable)
  for (long group = 0; group < width / q8_group_size; ++group) {
    const long offset = group * q8_group_size;
    const vfloat32m8_t weight =
        load_q8_group(codes + offset, scales[group], vl);
    sum0 = __riscv_vfmacc_vv_f32m8(sum0, __riscv_vle32_v_f32m8(x0 + offset, vl),
                                   weight, vl);
    sum1 = __riscv_vfmacc_vv_f32m8(sum1, __riscv_vle32_v_f32m8(x1 + offset, vl),
                                   weight, vl);
  }
  *y0 = sum_q8_group(sum0, vl);
  *y1 = sum_q8_group(sum1, vl);
}

static void dot_quant_f32_quad(const float* x0, const float* x1,
                               const float* x2, const float* x3,
                               const uint8_t* codes, const float* scales,
                               long width, float* y0, float* y1, float* y2,
                               float* y3) {
  // Two independent 16-lane passes keep the original 32 accumulation lanes.
  enum { half = q8_group_size / 2 };
  float partial[4][q8_group_size];
  for (long first = 0; first < q8_group_size; first += half) {
    const vfloat32m4_t zero = __riscv_vfmv_v_f_f32m4(0.0f, half);
    vfloat32m4_t s0 = zero, s1 = zero, s2 = zero, s3 = zero;
#pragma clang loop unroll(disable)
    for (long group = 0; group < width / q8_group_size; ++group) {
      const long k = group * q8_group_size + first;
      const vint8m1_t compact =
          __riscv_vle8_v_i8m1((const int8_t*)codes + k, half);
      const vint32m4_t expanded = __riscv_vsext_vf4_i32m4(compact, half);
      const vfloat32m4_t weight = __riscv_vfmul_vf_f32m4(
          __riscv_vfcvt_f_x_v_f32m4(expanded, half), scales[group], half);
      s0 = __riscv_vfmacc_vv_f32m4(s0, __riscv_vle32_v_f32m4(x0 + k, half),
                                   weight, half);
      s1 = __riscv_vfmacc_vv_f32m4(s1, __riscv_vle32_v_f32m4(x1 + k, half),
                                   weight, half);
      s2 = __riscv_vfmacc_vv_f32m4(s2, __riscv_vle32_v_f32m4(x2 + k, half),
                                   weight, half);
      s3 = __riscv_vfmacc_vv_f32m4(s3, __riscv_vle32_v_f32m4(x3 + k, half),
                                   weight, half);
    }
    __riscv_vse32_v_f32m4(partial[0] + first, s0, half);
    __riscv_vse32_v_f32m4(partial[1] + first, s1, half);
    __riscv_vse32_v_f32m4(partial[2] + first, s2, half);
    __riscv_vse32_v_f32m4(partial[3] + first, s3, half);
  }
  const size_t vl = q8_group_size;
  *y0 = sum_q8_group(__riscv_vle32_v_f32m8(partial[0], vl), vl);
  *y1 = sum_q8_group(__riscv_vle32_v_f32m8(partial[1], vl), vl);
  *y2 = sum_q8_group(__riscv_vle32_v_f32m8(partial[2], vl), vl);
  *y3 = sum_q8_group(__riscv_vle32_v_f32m8(partial[3], vl), vl);
}

#define RVV_MOE_CODE_DIVISOR 1
#define RVV_MOE_PAIRED_DOTS
#define RVV_MOE_FOUR_DOTS
#define RVV_MOE_STAGE_F32_INPUT
#include "rvv_moe_quantized.h"

int rvv_moe_q8_bf16(const uint16_t* x, const int8_t* w13, const float* scales13,
                    const int8_t* w2, const float* scales2, const int32_t* ids,
                    const float* weights, uint16_t* output, float* act,
                    float* expert_output, int64_t* order, int64_t* offsets,
                    long m, long hidden, long intermediate, long topk,
                    long experts) {
  return run_quantized_moe((const __bf16*)x, (const uint8_t*)w13, scales13,
                           (const uint8_t*)w2, scales2, ids, weights,
                           (__bf16*)output, act, expert_output, order, offsets,
                           m, hidden, intermediate, topk, experts);
}
