// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

#include "rvv_linear_kernels.h"
#include "rvv_moe_codec.h"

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
#pragma omp parallel for schedule(static) if(n * k >= 256 * 1024)
  for (long col = 0; col < n; ++col) {
    out[col] = gemv_dot_bf16(x, weight + col * k, k, vl);
  }
}

#if defined(__riscv_zvbb)
static inline __bf16 reduce_gemv32(vfloat32m8_t first, vfloat32m8_t second) {
  const size_t vl = 16;
  const vfloat32m4_t s01 = __riscv_vfadd_vv_f32m4(
      __riscv_vget_v_f32m8_f32m4(first, 0),
      __riscv_vget_v_f32m8_f32m4(first, 1), vl);
  const vfloat32m4_t s23 = __riscv_vfadd_vv_f32m4(
      __riscv_vget_v_f32m8_f32m4(second, 0),
      __riscv_vget_v_f32m8_f32m4(second, 1), vl);
  const vfloat32m4_t total = __riscv_vfadd_vv_f32m4(s01, s23, vl);
  const vfloat32m1_t zero = __riscv_vfmv_v_f_f32m1(0.0f, 1);
  return (__bf16)__riscv_vfmv_f_s_f32m1_f32(
      __riscv_vfredusum_vs_f32m4_f32m1(total, zero, vl));
}

void rvv_lm_head_gemv_codec(const __bf16* x, const rvv_codec_matrix* weight,
                           __bf16* out, long k, long n) {
  const size_t vl = 32;
#pragma omp parallel for schedule(static)
  for (long col = 0; col < n; ++col) {
    const PackedRow row = rvv_codec_row(weight, col, k);
    const uint8_t* source = row.payload;
    vfloat32m8_t s01 = __riscv_vfmv_v_f_f32m8(0.0f, vl), s23 = s01;
    for (long j = 0; j < k; j += RVV_CODEC_BLOCK) {
      const uint8_t base = row.headers[j / RVV_CODEC_BLOCK];
      vbfloat16m4_t first, second;
      if (base == RVV_CODEC_RAW) {
        first = __riscv_vle16_v_bf16m4((const __bf16*)source, vl);
        second = __riscv_vle16_v_bf16m4((const __bf16*)source + vl, vl);
        source += RVV_CODEC_RAW_BYTES;
      } else {
        const vuint8m2_t code = __riscv_vle8_v_u8m2(source + 64, vl);
        first = expand32(source, __riscv_vand_vx_u8m2(code, 15, vl), base);
        second = expand32(source + 32, __riscv_vsrl_vx_u8m2(code, 4, vl), base);
        source += RVV_CODEC_PACKED_BYTES;
      }
      s01 = __riscv_vfwmaccbf16_vv_f32m8(
          s01, __riscv_vle16_v_bf16m4(x + j, vl), first, vl);
      s23 = __riscv_vfwmaccbf16_vv_f32m8(
          s23, __riscv_vle16_v_bf16m4(x + j + vl, vl), second, vl);
    }
    out[col] = reduce_gemv32(s01, s23);
  }
}

void rvv_lm_head_gemm_codec(const __bf16* x, const rvv_codec_matrix* weight,
                           __bf16* out, long m, long k, long n) {
  // Unpack each weight tile once across the logits rows.
#pragma omp parallel
  {
    _Alignas(64) __bf16 tile[2048 * 16];
#pragma omp for schedule(static)
    for (long col = 0; col < n; col += 16) {
      unpack_tile(weight, col / 16, k * 16, tile, false);
      gemm_bf16_tile_rows(x, tile, out, m, k, n, col, 16, false);
    }
  }
}
#endif

void rvv_shared_expert_bf16(const __bf16* x, const __bf16* gate_up,
                            const __bf16* down, const __bf16* expert_gate,
                            const __bf16* silu, const __bf16* sigmoid,
                            __bf16* output, long hidden, long intermediate) {
  __bf16 activated[intermediate];
  __bf16 scale;
  const size_t vl = __riscv_vsetvlmax_e16m2();
#pragma omp parallel
  {
#pragma omp for schedule(static) nowait
    for (long i = 0; i < intermediate; ++i) {
      const __bf16 gate = gemv_dot_bf16(x, gate_up + i * hidden, hidden, vl);
      const __bf16 up =
          gemv_dot_bf16(x, gate_up + (intermediate + i) * hidden, hidden, vl);
      activated[i] = (__bf16)((float)silu[bf16_bits(gate)] * (float)up);
    }
    // The barrier also waits for every worker to finish its activation slice.
#pragma omp single
    {
      scale = sigmoid[bf16_bits(gemv_dot_bf16(x, expert_gate, hidden, vl))];
    }
#pragma omp for schedule(static)
    for (long i = 0; i < hidden; ++i) {
      const __bf16 value =
          gemv_dot_bf16(activated, down + i * intermediate, intermediate, vl);
      output[i] = (__bf16)((float)scale * (float)value);
    }
  }
}

long rvv_bf16_tile(void) { return (long)__riscv_vsetvlmax_e16m2(); }

long rvv_small_batch_limit(void) { return RVV_SMALL_BATCH_LIMIT; }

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

static void gemm_prefill_panels(const __bf16* x, const __bf16* packed,
                                __bf16* out, long m, long k, long n, long tile,
                                long row_panel, long col_panel) {
#pragma omp parallel for collapse(2) schedule(static)
  for (long row = 0; row < m; row += row_panel) {
    for (long first = 0; first < n; first += col_panel) {
      const long rows = m - row < row_panel ? m - row : row_panel;
      const long last = n - first < col_panel ? n : first + col_panel;
      for (long col = first; col < last; col += tile) {
        gemm_bf16_tile_rows(x + row * k, packed + col * k, out + row * n,
                            rows, k, n, col, tile, true);
      }
    }
  }
}

void rvv_gemm_bf16(const __bf16* x, const __bf16* packed, __bf16* out, long m,
                   long k, long n) {
  const long tile = rvv_bf16_tile();
  // Column-only scheduling gives the one-column shared expert gate one task.
  if (tile == 16 && m >= 512 && k == 2048 && n == 1) {
    gemm_prefill_panels(x, packed, out, m, k, n, tile, m < 1536 ? 20 : 10, 1);
    return;
  }
#if defined(RVV_TARGET_EVB2)
  // Row panels distribute the narrow B/A, router, and shared-expert
  // prefill projections across the team.
  if (tile == 16 && m >= 512 &&
      ((k == 2048 && (n == 64 || n == 256 || n == 1024)) ||
       (k == 512 && n == 2048))) {
    gemm_prefill_panels(x, packed, out, m, k, n, tile, 40, n == 64 ? 16 : 64);
    return;
  }
  // Use small panels for the GDN and full-attention output projections.
  // At 1152 rows this also limits concurrent first writes to output pages.
  if (tile == 16 && m >= 1152 && k == 4096 && n == 2048) {
    const long panel_rows = m < 1536 ? 40 : 30;
    const long panel_cols = m < 2048 ? 64 : 512;
    gemm_prefill_panels(x, packed, out, m, k, n, tile, panel_rows, panel_cols);
    return;
  }
#endif
  // V133's row panels speed up these projections with fresh output pages.
  // With reused pages at 993 or 1024 rows, columns alone ran faster.
  if (tile == 16 && m >= 1536 &&
      ((k == 2048 && (n == 9216 || n == 12288)) || (k == 4096 && n == 2048))) {
    gemm_prefill_panels(x, packed, out, m, k, n, tile, 60, 512);
    return;
  }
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
