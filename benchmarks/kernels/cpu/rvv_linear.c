// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

#include <math.h>
#include <stddef.h>

#include <riscv_vector.h>

void rvv_gemv_f32(const float* x, const float* weight, float* out, long k,
                  long n) {
  const size_t vl = __riscv_vsetvlmax_e32m4();
#pragma omp parallel for schedule(static)
  for (long col = 0; col < n; ++col) {
    const float* w = weight + col * k;
    vfloat32m4_t s0 = __riscv_vfmv_v_f_f32m4(0.0f, vl);
    vfloat32m4_t s1 = s0, s2 = s0, s3 = s0;
    long i = 0;
    for (; i + 4 * (long)vl <= k; i += 4 * vl) {
      vfloat32m4_t a0 = __riscv_vle32_v_f32m4(x + i, vl);
      vfloat32m4_t b0 = __riscv_vle32_v_f32m4(w + i, vl);
      s0 = __riscv_vfmacc_vv_f32m4(s0, a0, b0, vl);
      vfloat32m4_t a1 = __riscv_vle32_v_f32m4(x + i + vl, vl);
      vfloat32m4_t b1 = __riscv_vle32_v_f32m4(w + i + vl, vl);
      s1 = __riscv_vfmacc_vv_f32m4(s1, a1, b1, vl);
      vfloat32m4_t a2 = __riscv_vle32_v_f32m4(x + i + 2 * vl, vl);
      vfloat32m4_t b2 = __riscv_vle32_v_f32m4(w + i + 2 * vl, vl);
      s2 = __riscv_vfmacc_vv_f32m4(s2, a2, b2, vl);
      vfloat32m4_t a3 = __riscv_vle32_v_f32m4(x + i + 3 * vl, vl);
      vfloat32m4_t b3 = __riscv_vle32_v_f32m4(w + i + 3 * vl, vl);
      s3 = __riscv_vfmacc_vv_f32m4(s3, a3, b3, vl);
    }
    vfloat32m4_t sum =
        __riscv_vfadd_vv_f32m4(__riscv_vfadd_vv_f32m4(s0, s1, vl),
                               __riscv_vfadd_vv_f32m4(s2, s3, vl), vl);
    vfloat32m1_t zero = __riscv_vfmv_v_f_f32m1(0.0f, 1);
    float scalar = __riscv_vfmv_f_s_f32m1_f32(
        __riscv_vfredusum_vs_f32m4_f32m1(sum, zero, vl));
    for (; i < k; ++i) {
      scalar = fmaf(x[i], w[i], scalar);
    }
    out[col] = scalar;
  }
}

void rvv_gemv_bf16(const __bf16* x, const __bf16* weight, __bf16* out, long k,
                   long n) {
  const size_t vl = __riscv_vsetvlmax_e16m2();
#pragma omp parallel for schedule(static)
  for (long col = 0; col < n; ++col) {
    const __bf16* w = weight + col * k;
    vfloat32m4_t s0 = __riscv_vfmv_v_f_f32m4(0.0f, vl);
    vfloat32m4_t s1 = s0, s2 = s0, s3 = s0;
    long i = 0;
    for (; i + 4 * (long)vl <= k; i += 4 * vl) {
      vbfloat16m2_t a0 = __riscv_vle16_v_bf16m2(x + i, vl);
      vbfloat16m2_t b0 = __riscv_vle16_v_bf16m2(w + i, vl);
      s0 = __riscv_vfwmaccbf16_vv_f32m4(s0, a0, b0, vl);
      vbfloat16m2_t a1 = __riscv_vle16_v_bf16m2(x + i + vl, vl);
      vbfloat16m2_t b1 = __riscv_vle16_v_bf16m2(w + i + vl, vl);
      s1 = __riscv_vfwmaccbf16_vv_f32m4(s1, a1, b1, vl);
      vbfloat16m2_t a2 = __riscv_vle16_v_bf16m2(x + i + 2 * vl, vl);
      vbfloat16m2_t b2 = __riscv_vle16_v_bf16m2(w + i + 2 * vl, vl);
      s2 = __riscv_vfwmaccbf16_vv_f32m4(s2, a2, b2, vl);
      vbfloat16m2_t a3 = __riscv_vle16_v_bf16m2(x + i + 3 * vl, vl);
      vbfloat16m2_t b3 = __riscv_vle16_v_bf16m2(w + i + 3 * vl, vl);
      s3 = __riscv_vfwmaccbf16_vv_f32m4(s3, a3, b3, vl);
    }
    vfloat32m4_t sum =
        __riscv_vfadd_vv_f32m4(__riscv_vfadd_vv_f32m4(s0, s1, vl),
                               __riscv_vfadd_vv_f32m4(s2, s3, vl), vl);
    vfloat32m1_t zero = __riscv_vfmv_v_f_f32m1(0.0f, 1);
    float scalar = __riscv_vfmv_f_s_f32m1_f32(
        __riscv_vfredusum_vs_f32m4_f32m1(sum, zero, vl));
    for (; i < k; ++i) {
      scalar = fmaf((float)x[i], (float)w[i], scalar);
    }
    out[col] = (__bf16)scalar;
  }
}

long rvv_bf16_tile(void) { return (long)__riscv_vsetvlmax_e16m2(); }

// Pack [N,K] as [ceil(N/tile),K,tile] for contiguous vector loads over N.
void rvv_pack_bf16(const __bf16* weight, __bf16* packed, long k, long n) {
  const long tile = rvv_bf16_tile();
#pragma omp parallel for schedule(static)
  for (long col = 0; col < n; col += tile) {
    const size_t vl = n - col < tile ? n - col : tile;
    for (long i = 0; i < k; ++i) {
      vbfloat16m2_t w = __riscv_vlse16_v_bf16m2(weight + col * k + i,
                                                k * sizeof(*weight), vl);
      __riscv_vse16_v_bf16m2(packed + col * k + i * tile, w, vl);
    }
  }
}

// Four activation rows share each loaded weight vector and accumulate in FP32.
static inline void gemm_bf16_tile(const __bf16* x, const __bf16* packed,
                                  __bf16* out, long m, long k, long n, long col,
                                  long tile) {
  const size_t vl = n - col < tile ? n - col : tile;
  const __bf16* weights = packed + col * k;
  long row = 0;
  for (; row + 4 <= m; row += 4) {
    const __bf16* a = x + row * k;
    vfloat32m4_t c0 = __riscv_vfmv_v_f_f32m4(0.0f, vl);
    vfloat32m4_t c1 = c0, c2 = c0, c3 = c0;
    for (long i = 0; i < k; ++i) {
      vbfloat16m2_t w = __riscv_vle16_v_bf16m2(weights + i * tile, vl);
      c0 = __riscv_vfwmaccbf16_vf_f32m4(c0, a[i], w, vl);
      c1 = __riscv_vfwmaccbf16_vf_f32m4(c1, a[k + i], w, vl);
      c2 = __riscv_vfwmaccbf16_vf_f32m4(c2, a[2 * k + i], w, vl);
      c3 = __riscv_vfwmaccbf16_vf_f32m4(c3, a[3 * k + i], w, vl);
    }
    __bf16* dst = out + row * n + col;
    __riscv_vse16_v_bf16m2(dst, __riscv_vfncvtbf16_f_f_w_bf16m2(c0, vl), vl);
    __riscv_vse16_v_bf16m2(dst + n, __riscv_vfncvtbf16_f_f_w_bf16m2(c1, vl),
                           vl);
    __riscv_vse16_v_bf16m2(dst + 2 * n, __riscv_vfncvtbf16_f_f_w_bf16m2(c2, vl),
                           vl);
    __riscv_vse16_v_bf16m2(dst + 3 * n, __riscv_vfncvtbf16_f_f_w_bf16m2(c3, vl),
                           vl);
  }
  for (; row < m; ++row) {
    const __bf16* a = x + row * k;
    vfloat32m4_t c = __riscv_vfmv_v_f_f32m4(0.0f, vl);
    for (long i = 0; i < k; ++i) {
      vbfloat16m2_t w = __riscv_vle16_v_bf16m2(weights + i * tile, vl);
      c = __riscv_vfwmaccbf16_vf_f32m4(c, a[i], w, vl);
    }
    __riscv_vse16_v_bf16m2(out + row * n + col,
                           __riscv_vfncvtbf16_f_f_w_bf16m2(c, vl), vl);
  }
}

void rvv_gemm_bf16(const __bf16* x, const __bf16* packed, __bf16* out, long m,
                   long k, long n) {
  const long tile = rvv_bf16_tile();
  // Keep a smaller activation panel hot across output tiles on EVB2.
  const long panel = m > 128 && k == 1024 && n >= 4096 ? 64 : m;
#pragma omp parallel
  {
    for (long start = 0; start < m; start += panel) {
      const long rows = m - start < panel ? m - start : panel;
#pragma omp for schedule(static) nowait
      for (long col = 0; col < n; col += tile) {
        gemm_bf16_tile(x + start * k, packed, out + start * n, rows, k, n, col,
                       tile);
      }
    }
  }
}
