// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

#include <math.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include <riscv_vector.h>

#include "rvv_gdn_kernels.h"

typedef struct {
  const __bf16* z;
  const float* silu;
  long heads;
  long token_stride;
} GdnGate;

static inline void rms_norm_row_bf16(
    const __bf16* src, const __bf16* res, const __bf16* weight,
    const float* weight_fp32, const float* row_gate, __bf16* dst,
    __bf16* res_out, long width, float epsilon, bool gemma,
    const __bf16* row_z, const float* silu_table, size_t lanes) {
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
    if (weight || weight_fp32) {
      vfloat32m4_t w = weight_fp32
                           ? __riscv_vle32_v_f32m4(weight_fp32 + i, vl)
                           : __riscv_vfwcvtbf16_f_f_v_f32m4(
                                 __riscv_vle16_v_bf16m2(weight + i, vl), vl);
      if (gemma) {
        w = __riscv_vfadd_vf_f32m4(w, 1.0f, vl);
      } else if (row_gate == NULL && row_z == NULL) {
        // The regular BF16 version rounds before multiplying by weight.
        val = __riscv_vfwcvtbf16_f_f_v_f32m4(
            __riscv_vfncvtbf16_f_f_w_bf16m2(val, vl), vl);
      }
      val = __riscv_vfmul_vv_f32m4(val, w, vl);
    }
    if (row_gate) {
      val = __riscv_vfmul_vv_f32m4(
          val, __riscv_vle32_v_f32m4(row_gate + i, vl), vl);
    } else if (row_z != NULL) {
      const vbfloat16m2_t z = __riscv_vle16_v_bf16m2(row_z + i, vl);
      const vuint16m2_t bits = __riscv_vreinterpret_v_bf16m2_u16m2(z);
      const vuint32m4_t indices =
          __riscv_vwmulu_vx_u32m4(bits, sizeof(float), vl);
      const vfloat32m4_t silu =
          __riscv_vluxei32_v_f32m4(silu_table, indices, vl);
      // The overlapping index and result registers faulted on EVB2.
      __asm__ volatile("" : : "vr"(indices), "vr"(silu));
      val = __riscv_vfmul_vv_f32m4(val, silu, vl);
    }
    __riscv_vse16_v_bf16m2(dst + i,
                          __riscv_vfncvtbf16_f_f_w_bf16m2(val, vl), vl);
  }
}

static void rms_norm_bf16(const __bf16* x, const __bf16* residual,
                          const __bf16* weight, const float* weight_fp32,
                          const float* gate, __bf16* out, __bf16* out_residual,
                          long rows, long width, float epsilon, bool gemma,
                          const GdnGate* gdn_gate) {
  const size_t lanes = __riscv_vsetvlmax_e16m2();
#pragma omp parallel for schedule(static) if (rows * width >= 8192)
  for (long row = 0; row < rows; ++row) {
    const __bf16* src = x + row * width;
    __bf16* dst = out + row * width;
    const __bf16* res = residual ? residual + row * width : NULL;
    __bf16* res_out = residual ? out_residual + row * width : NULL;
    const float* row_gate = gate ? gate + row * width : NULL;
    const __bf16* row_z =
        gdn_gate == NULL
            ? NULL
            : gdn_gate->z + (row / gdn_gate->heads) * gdn_gate->token_stride +
                  (row % gdn_gate->heads) * width;
    rms_norm_row_bf16(src, res, weight, weight_fp32, row_gate, dst, res_out,
                      width, epsilon, gemma, row_z,
                      gdn_gate == NULL ? NULL : gdn_gate->silu, lanes);
  }
}

void rvv_rms_norm_bf16(const __bf16* x, const __bf16* residual,
                       const __bf16* weight, __bf16* out, __bf16* out_residual,
                       long rows, long width, float epsilon) {
  rms_norm_bf16(x, residual, weight, NULL, NULL, out, out_residual, rows, width,
                 epsilon, false, NULL);
}

void rvv_gemma_rms_norm_bf16(const __bf16* x, const __bf16* residual,
                             const void* weight, __bf16* out,
                             __bf16* out_residual, long rows, long width,
                             float epsilon, long fp32_weight) {
  rms_norm_bf16(x, residual, fp32_weight ? NULL : weight,
                 fp32_weight ? weight : NULL, NULL, out, out_residual, rows,
                 width, epsilon, true, NULL);
}

void rvv_rms_norm_gated_bf16(const __bf16* x, const float* gate,
                             const void* weight, __bf16* out, long rows,
                             long width, float epsilon, long fp32_weight) {
  rms_norm_bf16(x, NULL, fp32_weight ? NULL : weight,
                 fp32_weight ? weight : NULL, gate, out, NULL, rows, width,
                 epsilon, false, NULL);
}

void rvv_gdn_rms_norm_silu_head_bf16(
    const __bf16* x, const __bf16* z, const void* weight, const float* silu,
    __bf16* out, long width, float epsilon, long fp32_weight, size_t lanes) {
  rms_norm_row_bf16(x, NULL, fp32_weight ? NULL : weight,
                    fp32_weight ? weight : NULL, NULL, out, NULL, width,
                    epsilon, false, z, silu, lanes);
}

void rvv_gdn_rms_norm_silu_bf16(
    const __bf16* x, const __bf16* z, const void* weight, const float* silu,
    __bf16* out, long tokens, long heads, long width, long z_stride,
    float epsilon, long fp32_weight) {
  const GdnGate gate = {z, silu, heads, z_stride};
  rms_norm_bf16(x, NULL, fp32_weight ? NULL : weight,
                 fp32_weight ? weight : NULL, NULL, out, NULL, tokens * heads,
                 width, epsilon, false, &gate);
}

void rvv_gemma_rms_norm_head_bf16(
    const __bf16* x, const void* weight, __bf16* out, long width,
    float epsilon, long fp32_weight, size_t lanes) {
  rms_norm_row_bf16(x, NULL, fp32_weight ? NULL : weight,
                    fp32_weight ? weight : NULL, NULL, out, NULL, width,
                    epsilon, true, NULL, NULL, lanes);
}
