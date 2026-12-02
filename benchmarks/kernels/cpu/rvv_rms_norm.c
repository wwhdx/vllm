// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

#include <math.h>
#include <stddef.h>

#include <riscv_vector.h>

void rvv_rms_norm_bf16(const __bf16* x, const __bf16* residual,
                       const __bf16* weight, __bf16* out, __bf16* out_residual,
                       long rows, long width, float epsilon) {
  const size_t lanes = __riscv_vsetvlmax_e16m2();
#pragma omp parallel for schedule(static) if (rows * width >= 8192)
  for (long row = 0; row < rows; ++row) {
    const __bf16* src = x + row * width;
    __bf16* dst = out + row * width;
    const __bf16* res = residual ? residual + row * width : NULL;
    __bf16* res_out = residual ? out_residual + row * width : NULL;
    vfloat32m4_t ss = __riscv_vfmv_v_f_f32m4(0.0f, lanes);
    for (long i = 0; i < width; i += lanes) {
      size_t vl = (size_t)(width - i) < lanes ? (size_t)(width - i) : lanes;
      vfloat32m4_t val = __riscv_vfwcvtbf16_f_f_v_f32m4(
          __riscv_vle16_v_bf16m2(src + i, vl), vl);
      if (res) {
        vfloat32m4_t r = __riscv_vfwcvtbf16_f_f_v_f32m4(
            __riscv_vle16_v_bf16m2(res + i, vl), vl);
        val = __riscv_vfadd_vv_f32m4(val, r, vl);
      }
      ss = __riscv_vfmacc_vv_f32m4_tu(ss, val, val, vl);
    }
    vfloat32m1_t zero = __riscv_vfmv_v_f_f32m1(0.0f, 1);
    float sum = __riscv_vfmv_f_s_f32m1_f32(
        __riscv_vfredusum_vs_f32m4_f32m1(ss, zero, lanes));
    float scale = 1.0f / sqrtf(sum / width + epsilon);

    for (long i = 0; i < width; i += lanes) {
      size_t vl = (size_t)(width - i) < lanes ? (size_t)(width - i) : lanes;
      vfloat32m4_t val = __riscv_vfwcvtbf16_f_f_v_f32m4(
          __riscv_vle16_v_bf16m2(src + i, vl), vl);
      if (res) {
        vfloat32m4_t r = __riscv_vfwcvtbf16_f_f_v_f32m4(
            __riscv_vle16_v_bf16m2(res + i, vl), vl);
        val = __riscv_vfadd_vv_f32m4(val, r, vl);
        __riscv_vse16_v_bf16m2(res_out + i,
                               __riscv_vfncvtbf16_f_f_w_bf16m2(val, vl), vl);
      }
      val = __riscv_vfmul_vf_f32m4(val, scale, vl);
      vbfloat16m2_t norm = __riscv_vfncvtbf16_f_f_w_bf16m2(val, vl);
      if (weight) {
        // Round the normalized value to BF16 before multiplying by the weight.
        val = __riscv_vfwcvtbf16_f_f_v_f32m4(norm, vl);
        vfloat32m4_t w = __riscv_vfwcvtbf16_f_f_v_f32m4(
            __riscv_vle16_v_bf16m2(weight + i, vl), vl);
        norm = __riscv_vfncvtbf16_f_f_w_bf16m2(
            __riscv_vfmul_vv_f32m4(val, w, vl), vl);
      }
      __riscv_vse16_v_bf16m2(dst + i, norm, vl);
    }
  }
}
