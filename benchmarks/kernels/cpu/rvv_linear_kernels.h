// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

#pragma once

#include <math.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include <riscv_vector.h>

enum { RVV_DECODE_STACK_ROWS = 64 };
#if defined(RVV_TARGET_EVB2)
enum { RVV_SMALL_BATCH_LIMIT = 384 };
#else
enum { RVV_SMALL_BATCH_LIMIT = RVV_DECODE_STACK_ROWS };
#endif

static inline __bf16 gemv_dot_bf16(const __bf16* x, const __bf16* w, long k,
                                   size_t vl) {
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
  return (__bf16)scalar;
}

static inline uint16_t bf16_bits(__bf16 value) {
  uint16_t bits;
  __builtin_memcpy(&bits, &value, sizeof(bits));
  return bits;
}

// Activation rows share each loaded weight vector and accumulate in FP32.
static inline void gemm_bf16_tile_rows(const __bf16* x, const __bf16* weights,
                                       __bf16* out, long m, long k, long n,
                                       long col, long tile,
                                       bool prefer_five_rows) {
  const size_t vl = n - col < tile ? n - col : tile;
  long row = 0;
  // Six rows reduce packed-weight passes while preserving the FP32 FMA order.
  if (!prefer_five_rows &&
      (m == 12 || m == 16 || m == 24 || m == 48 || m == 64)) {
    for (; row + 6 <= m; row += 6) {
      const __bf16* a = x + row * k;
      vfloat32m4_t c0 = __riscv_vfmv_v_f_f32m4(0.0f, vl);
      vfloat32m4_t c1 = c0, c2 = c0, c3 = c0, c4 = c0, c5 = c0;
      for (long i = 0; i < k; ++i) {
        const vbfloat16m2_t w = __riscv_vle16_v_bf16m2(weights + i * tile, vl);
        c0 = __riscv_vfwmaccbf16_vf_f32m4(c0, a[i], w, vl);
        c1 = __riscv_vfwmaccbf16_vf_f32m4(c1, a[k + i], w, vl);
        c2 = __riscv_vfwmaccbf16_vf_f32m4(c2, a[2 * k + i], w, vl);
        c3 = __riscv_vfwmaccbf16_vf_f32m4(c3, a[3 * k + i], w, vl);
        c4 = __riscv_vfwmaccbf16_vf_f32m4(c4, a[4 * k + i], w, vl);
        c5 = __riscv_vfwmaccbf16_vf_f32m4(c5, a[5 * k + i], w, vl);
      }
      __bf16* dst = out + row * n + col;
      __riscv_vse16_v_bf16m2(dst, __riscv_vfncvtbf16_f_f_w_bf16m2(c0, vl), vl);
      __riscv_vse16_v_bf16m2(dst + n, __riscv_vfncvtbf16_f_f_w_bf16m2(c1, vl),
                             vl);
      __riscv_vse16_v_bf16m2(dst + 2 * n,
                             __riscv_vfncvtbf16_f_f_w_bf16m2(c2, vl), vl);
      __riscv_vse16_v_bf16m2(dst + 3 * n,
                             __riscv_vfncvtbf16_f_f_w_bf16m2(c3, vl), vl);
      __riscv_vse16_v_bf16m2(dst + 4 * n,
                             __riscv_vfncvtbf16_f_f_w_bf16m2(c4, vl), vl);
      __riscv_vse16_v_bf16m2(dst + 5 * n,
                             __riscv_vfncvtbf16_f_f_w_bf16m2(c5, vl), vl);
    }
  }
  // Five rows give these decode shapes and long prefill more weight reuse.
  for (; (prefer_five_rows || m >= 128 || m == 9 || m == 10 || m == 15 ||
          m == 32) &&
         row + 5 <= m;
       row += 5) {
    const __bf16* a = x + row * k;
    vfloat32m4_t c0 = __riscv_vfmv_v_f_f32m4(0.0f, vl);
    vfloat32m4_t c1 = c0, c2 = c0, c3 = c0, c4 = c0;
    for (long i = 0; i < k; ++i) {
      vbfloat16m2_t w = __riscv_vle16_v_bf16m2(weights + i * tile, vl);
      c0 = __riscv_vfwmaccbf16_vf_f32m4(c0, a[i], w, vl);
      c1 = __riscv_vfwmaccbf16_vf_f32m4(c1, a[k + i], w, vl);
      c2 = __riscv_vfwmaccbf16_vf_f32m4(c2, a[2 * k + i], w, vl);
      c3 = __riscv_vfwmaccbf16_vf_f32m4(c3, a[3 * k + i], w, vl);
      c4 = __riscv_vfwmaccbf16_vf_f32m4(c4, a[4 * k + i], w, vl);
    }
    __bf16* dst = out + row * n + col;
    __riscv_vse16_v_bf16m2(dst, __riscv_vfncvtbf16_f_f_w_bf16m2(c0, vl), vl);
    __riscv_vse16_v_bf16m2(dst + n, __riscv_vfncvtbf16_f_f_w_bf16m2(c1, vl),
                           vl);
    __riscv_vse16_v_bf16m2(dst + 2 * n, __riscv_vfncvtbf16_f_f_w_bf16m2(c2, vl),
                           vl);
    __riscv_vse16_v_bf16m2(dst + 3 * n, __riscv_vfncvtbf16_f_f_w_bf16m2(c3, vl),
                           vl);
    __riscv_vse16_v_bf16m2(dst + 4 * n, __riscv_vfncvtbf16_f_f_w_bf16m2(c4, vl),
                           vl);
  }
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
  // Reuse each load across the tail rows while preserving the FP32 FMA order.
  // The three-row EVB2 QKVZ test fell from 627 to 447 us.
  const long tail = m - row;
  if (tail >= 2) {
    const __bf16* a = x + row * k;
    vfloat32m4_t c0 = __riscv_vfmv_v_f_f32m4(0.0f, vl);
    vfloat32m4_t c1 = c0, c2 = c0;
    for (long i = 0; i < k; ++i) {
      vbfloat16m2_t w = __riscv_vle16_v_bf16m2(weights + i * tile, vl);
      c0 = __riscv_vfwmaccbf16_vf_f32m4(c0, a[i], w, vl);
      c1 = __riscv_vfwmaccbf16_vf_f32m4(c1, a[k + i], w, vl);
      if (tail == 3) {
        c2 = __riscv_vfwmaccbf16_vf_f32m4(c2, a[2 * k + i], w, vl);
      }
    }
    __bf16* dst = out + row * n + col;
    __riscv_vse16_v_bf16m2(dst, __riscv_vfncvtbf16_f_f_w_bf16m2(c0, vl), vl);
    __riscv_vse16_v_bf16m2(dst + n, __riscv_vfncvtbf16_f_f_w_bf16m2(c1, vl),
                           vl);
    if (tail == 3) {
      __riscv_vse16_v_bf16m2(dst + 2 * n,
                             __riscv_vfncvtbf16_f_f_w_bf16m2(c2, vl), vl);
    }
  } else if (tail == 1) {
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

static inline void gemm_bf16_tile(const __bf16* x, const __bf16* packed,
                                  __bf16* out, long m, long k, long n, long col,
                                  long tile) {
  gemm_bf16_tile_rows(x, packed + col * k, out, m, k, n, col, tile, false);
}
