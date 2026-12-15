// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include <riscv_vector.h>

#include "rvv_gdn_kernels.h"

#if defined(RVV_TARGET_EVB2) && defined(_OPENMP)
  #include <omp.h>
#endif

enum {
  GDN_STATE_WIDTH = 128,
  GDN_STATE_TILE = 16,
  GDN_HOST_PREFILL_MIN_ROWS = 32
};
static _Thread_local bool blocked_state_enabled;

int rvv_gdn_set_blocked_state(int enabled) {
  const int previous = blocked_state_enabled;
  blocked_state_enabled = enabled != 0;
  return previous;
}

bool rvv_gdn_state_uses_blocks(long width, long tile) {
  return blocked_state_enabled && width == GDN_STATE_WIDTH &&
         tile == GDN_STATE_TILE;
}

#if defined(RVV_TARGET_EVB2) && defined(_OPENMP)
typedef struct {
  void* dest;
  const void* src;
  size_t bytes;
} RvvGdnStateCopy;

static inline bool gdn_copy_ranges_overlap(const void* a, size_t a_bytes,
                                           const void* b, size_t b_bytes) {
  const uintptr_t start_a = (uintptr_t)a;
  const uintptr_t start_b = (uintptr_t)b;
  return start_a < start_b + b_bytes && start_b < start_a + a_bytes;
}

int rvv_gdn_copy_state_batch(const RvvGdnStateCopy* copies, long count) {
  if (count < 2 || count > 1024 || omp_get_max_threads() < 2) return 0;
  size_t total = 0;
  for (long i = 0; i < count; ++i) total += copies[i].bytes;
  if (total < 1024 * 1024) return 0;

  // Keep the caller's ordered memmoves for overlapping slots.
  for (long i = 0; i < count; ++i) {
    const RvvGdnStateCopy* current = copies + i;
    for (long j = 0; j < count; ++j) {
      const RvvGdnStateCopy* other = copies + j;
      if (gdn_copy_ranges_overlap(current->dest, current->bytes, other->src,
                                  other->bytes) ||
          (j < i && gdn_copy_ranges_overlap(current->dest, current->bytes,
                                            other->dest, other->bytes))) {
        return 0;
      }
    }
  }
#pragma omp parallel for schedule(static)
  for (long i = 0; i < count; ++i) {
    memcpy(copies[i].dest, copies[i].src, copies[i].bytes);
  }
  return 1;
}
#endif

int rvv_gdn_reorder_state_slots(float* cache, const int32_t* slots, long count,
                                long capacity, long stride, long heads,
                                long width, int to_key_major) {
  const long tile = (long)__riscv_vsetvlmax_e32m4();
  if (width != GDN_STATE_WIDTH || tile != GDN_STATE_TILE ||
      heads < 1 || heads > 256 || count < 0 || count > capacity ||
      stride < heads * width * width) {
    return 0;
  }
  for (long i = 0; i < count; ++i) {
    if (slots[i] < 0 || slots[i] >= capacity) return 0;
    for (long j = 0; j < i; ++j) {
      if (slots[i] == slots[j]) return 0;
    }
  }
  if (count == 0) return 1;
#pragma omp parallel
  {
    _Alignas(64) float scratch[GDN_STATE_WIDTH * GDN_STATE_WIDTH];
#pragma omp for collapse(2) schedule(static)
    for (long i = 0; i < count; ++i) {
      for (long head = 0; head < heads; ++head) {
        float* matrix = cache + slots[i] * stride + head * width * width;
        for (long col = 0; col < width; col += tile) {
          for (long row = 0; row < width; ++row) {
            const long key_major = row * width + col;
            const long blocked = col * width + row * tile;
            const long from = to_key_major ? blocked : key_major;
            const long to = to_key_major ? key_major : blocked;
            const vfloat32m4_t values = __riscv_vle32_v_f32m4(matrix + from, tile);
            __riscv_vse32_v_f32m4(scratch + to, values, tile);
          }
        }
        memcpy(matrix, scratch, sizeof(scratch));
      }
    }
  }
  return 1;
}

void rvv_gdn_apply_norm(float* x, const float* inverse, long rows, long width,
                         float scale) {
  const long tile = (long)__riscv_vsetvlmax_e32m4();
#pragma omp parallel for schedule(static)
  for (long row = 0; row < rows; ++row) {
    float* value = x + row * width;
    for (long offset = 0; offset < width; offset += tile) {
      const size_t vl = width - offset < tile ? width - offset : tile;
      vfloat32m4_t part = __riscv_vle32_v_f32m4(value + offset, vl);
      part = __riscv_vfmul_vf_f32m4(part, inverse[row], vl);
      part = __riscv_vfmul_vf_f32m4(part, scale, vl);
      const vbfloat16m2_t rounded = __riscv_vfncvtbf16_f_f_w_bf16m2(part, vl);
      part = __riscv_vfwcvtbf16_f_f_v_f32m4(rounded, vl);
      __riscv_vse32_v_f32m4(value + offset, part, vl);
    }
  }
}

// The FP32 destination holds squared values until ATen reduces each head.
void rvv_gdn_square_bf16(const __bf16* input, float* out, long tokens,
                         long row_width, long stride) {
  const long tile = (long)__riscv_vsetvlmax_e32m4();
#pragma omp parallel for schedule(static)
  for (long token = 0; token < tokens; ++token) {
    const __bf16* row = input + token * stride;
    float* dst = out + token * row_width;
    for (long offset = 0; offset < row_width; offset += tile) {
      const size_t vl = row_width - offset < tile ? row_width - offset : tile;
      const vbfloat16m2_t x = __riscv_vle16_v_bf16m2(row + offset, vl);
      const vfloat32m4_t value = __riscv_vfwcvtbf16_f_f_v_f32m4(x, vl);
      const vfloat32m4_t squared = __riscv_vfmul_vv_f32m4(value, value, vl);
      __riscv_vse32_v_f32m4(dst + offset, squared, vl);
    }
  }
}

void rvv_gdn_normalize_bf16(const __bf16* input, const float* inverse,
                            float* out, long tokens, long heads, long stride,
                            float scale) {
  const long tile = (long)__riscv_vsetvlmax_e32m4();
#pragma omp parallel for schedule(static)
  for (long token = 0; token < tokens; ++token) {
    for (long head = 0; head < heads; ++head) {
      const long row = token * heads + head;
      const __bf16* src = input + token * stride + head * GDN_STATE_WIDTH;
      float* dst = out + row * GDN_STATE_WIDTH;
      const float gain = inverse[row];
      for (long offset = 0; offset < GDN_STATE_WIDTH; offset += tile) {
        const size_t vl = GDN_STATE_WIDTH - offset < tile
                              ? GDN_STATE_WIDTH - offset
                              : tile;
        const vbfloat16m2_t x = __riscv_vle16_v_bf16m2(src + offset, vl);
        vfloat32m4_t value = __riscv_vfwcvtbf16_f_f_v_f32m4(x, vl);
        value = __riscv_vfmul_vf_f32m4(value, gain, vl);
        value = __riscv_vfmul_vf_f32m4(value, scale, vl);
        const vbfloat16m2_t rounded = __riscv_vfncvtbf16_f_f_w_bf16m2(value, vl);
        value = __riscv_vfwcvtbf16_f_f_v_f32m4(rounded, vl);
        __riscv_vse32_v_f32m4(dst + offset, value, vl);
      }
    }
  }
}

static inline void normalize_prefill_head(const __bf16* input, float* output,
                                           float eps, float scale) {
  enum { lanes = 32, sum_lanes = 8 };
  vfloat32m8_t sums = __riscv_vfmv_v_f_f32m8(0.0f, lanes);
  for (int col = 0; col < GDN_STATE_WIDTH; col += lanes) {
    const vbfloat16m4_t src = __riscv_vle16_v_bf16m4(input + col, lanes);
    const vfloat32m8_t values = __riscv_vfwcvtbf16_f_f_v_f32m8(src, lanes);
    const vfloat32m8_t squares = __riscv_vfmul_vv_f32m8(values, values, lanes);
    sums = __riscv_vfadd_vv_f32m8(sums, squares, lanes);
  }
  // Match ATen's RV64 FP32 sum for width 128: four groups of eight
  // lane sums, then an ordered reduction of the resulting eight lanes.
  vfloat32m2_t sum = __riscv_vget_v_f32m8_f32m2(sums, 0);
  sum = __riscv_vfadd_vv_f32m2(sum, __riscv_vget_v_f32m8_f32m2(sums, 1), sum_lanes);
  sum = __riscv_vfadd_vv_f32m2(sum, __riscv_vget_v_f32m8_f32m2(sums, 2), sum_lanes);
  sum = __riscv_vfadd_vv_f32m2(sum, __riscv_vget_v_f32m8_f32m2(sums, 3), sum_lanes);
  const vfloat32m1_t zero = __riscv_vfmv_v_f_f32m1(0.0f, 1);
  const vfloat32m1_t total = __riscv_vfredosum_vs_f32m2_f32m1(sum, zero, sum_lanes);
  const float gain = 1.0f / sqrtf(__riscv_vfmv_f_s_f32m1_f32(total) + eps);

  for (int col = 0; col < GDN_STATE_WIDTH; col += lanes) {
    const vbfloat16m4_t src = __riscv_vle16_v_bf16m4(input + col, lanes);
    vfloat32m8_t values = __riscv_vfwcvtbf16_f_f_v_f32m8(src, lanes);
    values = __riscv_vfmul_vf_f32m8(values, gain, lanes);
    values = __riscv_vfmul_vf_f32m8(values, scale, lanes);
    const vbfloat16m4_t rounded = __riscv_vfncvtbf16_f_f_w_bf16m4(values, lanes);
    values = __riscv_vfwcvtbf16_f_f_v_f32m8(rounded, lanes);
    __riscv_vse32_v_f32m8(output + col, values, lanes);
  }
}

// The caller selects VLEN128 so each LMUL2 subgroup contains eight FP32 lanes.
void rvv_gdn_prepare_prefill_bf16(
    const __bf16* query, const __bf16* key, const __bf16* value,
    float* q_out, float* k_out, __bf16* v_out, long tokens, long heads,
    long value_heads, long q_stride, long k_stride, long v_stride, float eps,
    float query_scale) {
  const long q_width = heads * GDN_STATE_WIDTH;
  const long v_width = value_heads * GDN_STATE_WIDTH;
#pragma omp parallel for schedule(static)
  for (long token = 0; token < tokens; ++token) {
    for (long head = 0; head < heads; ++head) {
      const long col = head * GDN_STATE_WIDTH;
      normalize_prefill_head(query + token * q_stride + col,
                             q_out + token * q_width + col, eps, query_scale);
      normalize_prefill_head(key + token * k_stride + col,
                             k_out + token * q_width + col, eps, 1.0f);
    }
    if (v_out != NULL) {
      memcpy(v_out + token * v_width, value + token * v_stride,
             v_width * sizeof(*v_out));
    }
  }
}

static inline void recurrent_step(const float* q, const float* k,
                                   const __bf16* value, float* state,
                                   __bf16* out, long width, size_t vl,
                                   long state_row_stride, float decay,
                                   float beta) {
  const vfloat32m4_t zero = __riscv_vfmv_v_f_f32m4(0.0f, vl);
  vfloat32m4_t prediction = zero;
  for (long j = 0; j < width; ++j) {
    const vfloat32m4_t s =
        __riscv_vle32_v_f32m4(state + j * state_row_stride, vl);
    prediction = __riscv_vfmacc_vf_f32m4(prediction, k[j], s, vl);
  }
  const vfloat32m4_t v = __riscv_vfwcvtbf16_f_f_v_f32m4(
      __riscv_vle16_v_bf16m2(value, vl), vl);
  vfloat32m4_t delta = __riscv_vfsub_vv_f32m4(
      v, __riscv_vfmul_vf_f32m4(prediction, decay, vl), vl);
  delta = __riscv_vfmul_vf_f32m4(delta, beta, vl);

  vfloat32m4_t result = zero;
  for (long j = 0; j < width; ++j) {
    float* row = state + j * state_row_stride;
    vfloat32m4_t s =
        __riscv_vfmul_vf_f32m4(__riscv_vle32_v_f32m4(row, vl), decay, vl);
    s = __riscv_vfmacc_vf_f32m4(s, k[j], delta, vl);
    __riscv_vse32_v_f32m4(row, s, vl);
    result = __riscv_vfmacc_vf_f32m4(result, q[j], s, vl);
  }
  __riscv_vse16_v_bf16m2(out, __riscv_vfncvtbf16_f_f_w_bf16m2(result, vl), vl);
}

#if defined(RVV_TARGET_EVB2)
// The two value heads share Q/K and keep independent FP32 accumulators.
static inline void recurrent_head_pair(
    const float* q, const float* k, const __bf16* value, float* state,
    __bf16* out, float decay0, float decay1, float beta0, float beta1) {
  const size_t vl = GDN_STATE_TILE;
  const vfloat32m4_t zero = __riscv_vfmv_v_f_f32m4(0.0f, vl);
  float* s0 = state;
  const __bf16* x0 = value;
  __bf16* y0 = out;
  vfloat32m4_t p0 = zero;
  float* s1 = state + GDN_STATE_WIDTH * GDN_STATE_WIDTH;
  const __bf16* x1 = value + GDN_STATE_WIDTH;
  __bf16* y1 = out + GDN_STATE_WIDTH;
  vfloat32m4_t p1 = zero;
  for (long j = 0; j < GDN_STATE_WIDTH; ++j) {
    const float kj = k[j];
    vfloat32m4_t v0 = __riscv_vle32_v_f32m4(s0 + j * vl, vl);
    p0 = __riscv_vfmacc_vf_f32m4(p0, kj, v0, vl);
    vfloat32m4_t v1 = __riscv_vle32_v_f32m4(s1 + j * vl, vl);
    p1 = __riscv_vfmacc_vf_f32m4(p1, kj, v1, vl);
  }
  vfloat32m4_t v0 = __riscv_vfwcvtbf16_f_f_v_f32m4(
      __riscv_vle16_v_bf16m2(x0, vl), vl);
  vfloat32m4_t d0 = __riscv_vfsub_vv_f32m4(
      v0, __riscv_vfmul_vf_f32m4(p0, decay0, vl), vl);
  d0 = __riscv_vfmul_vf_f32m4(d0, beta0, vl);
  vfloat32m4_t r0 = zero;
  vfloat32m4_t v1 = __riscv_vfwcvtbf16_f_f_v_f32m4(
      __riscv_vle16_v_bf16m2(x1, vl), vl);
  vfloat32m4_t d1 = __riscv_vfsub_vv_f32m4(
      v1, __riscv_vfmul_vf_f32m4(p1, decay1, vl), vl);
  d1 = __riscv_vfmul_vf_f32m4(d1, beta1, vl);
  vfloat32m4_t r1 = zero;
  for (long j = 0; j < GDN_STATE_WIDTH; ++j) {
    const float kj = k[j], qj = q[j];
    float* row0 = s0 + j * vl;
    vfloat32m4_t u0 = __riscv_vfmul_vf_f32m4(
        __riscv_vle32_v_f32m4(row0, vl), decay0, vl);
    u0 = __riscv_vfmacc_vf_f32m4(u0, kj, d0, vl);
    __riscv_vse32_v_f32m4(row0, u0, vl);
    r0 = __riscv_vfmacc_vf_f32m4(r0, qj, u0, vl);
    float* row1 = s1 + j * vl;
    vfloat32m4_t u1 = __riscv_vfmul_vf_f32m4(
        __riscv_vle32_v_f32m4(row1, vl), decay1, vl);
    u1 = __riscv_vfmacc_vf_f32m4(u1, kj, d1, vl);
    __riscv_vse32_v_f32m4(row1, u1, vl);
    r1 = __riscv_vfmacc_vf_f32m4(r1, qj, u1, vl);
  }
  __riscv_vse16_v_bf16m2(y0, __riscv_vfncvtbf16_f_f_w_bf16m2(r0, vl), vl);
  __riscv_vse16_v_bf16m2(y1, __riscv_vfncvtbf16_f_f_w_bf16m2(r1, vl), vl);
}

// Consume the updated state for the next prediction before it leaves registers.
// Each accumulator still visits key rows in the original FP32 FMA order.
static inline void recurrent_pipeline_single(
    const float* query, const float* key, const __bf16* value,
    const float* decay, const float* beta, float* state, __bf16* out,
    long start, long end, long heads, long value_heads, long head,
    long value_head, long col, long value_stride, size_t vl) {
  if (start == end) return;
  const long width = GDN_STATE_WIDTH;
  const float* first_key = key + (start * heads + head) * width;
  vfloat32m4_t prediction = __riscv_vfmv_v_f_f32m4(0.0f, vl);
  for (long j = 0; j < width; ++j) {
    const vfloat32m4_t s =
        __riscv_vle32_v_f32m4(state + j * GDN_STATE_TILE, vl);
    prediction = __riscv_vfmacc_vf_f32m4(prediction, first_key[j], s, vl);
  }
  for (long token = start; token < end; ++token) {
    const long qk = (token * heads + head) * width;
    const long next = token + (token + 1 < end);
    const float* next_key = key + (next * heads + head) * width;
    const float* q = query + qk;
    const float* k = key + qk;
    const long token_head = token * value_heads + value_head;
    const long pos = token_head * width + col;
    const long vpos = token * value_stride + value_head * width + col;
    const float rate = decay[token_head];
    const vfloat32m4_t x =
        __riscv_vfwcvtbf16_f_f_v_f32m4(__riscv_vle16_v_bf16m2(value + vpos, vl), vl);
    vfloat32m4_t delta =
        __riscv_vfsub_vv_f32m4(x, __riscv_vfmul_vf_f32m4(prediction, rate, vl), vl);
    delta = __riscv_vfmul_vf_f32m4(delta, beta[token_head], vl);
    prediction = __riscv_vfmv_v_f_f32m4(0.0f, vl);
    vfloat32m4_t result = prediction;
    for (long j = 0; j < width; ++j) {
      float* row = state + j * GDN_STATE_TILE;
      vfloat32m4_t s = __riscv_vfmul_vf_f32m4(__riscv_vle32_v_f32m4(row, vl), rate, vl);
      s = __riscv_vfmacc_vf_f32m4(s, k[j], delta, vl);
      __riscv_vse32_v_f32m4(row, s, vl);
      result = __riscv_vfmacc_vf_f32m4(result, q[j], s, vl);
      prediction = __riscv_vfmacc_vf_f32m4(prediction, next_key[j], s, vl);
    }
    __riscv_vse16_v_bf16m2(out + pos, __riscv_vfncvtbf16_f_f_w_bf16m2(result, vl), vl);
  }
}

static inline void recurrent_pipeline_pair(
    const float* query, const float* key, const __bf16* value,
    const float* decay, const float* beta, float* state, __bf16* out,
    long start, long end, long heads, long value_heads, long head,
    long value_head, long col, long value_stride) {
  if (start == end) return;
  const size_t vl = GDN_STATE_TILE;
  const long width = GDN_STATE_WIDTH;
  float* state1 = state + width * width;
  const float* first_key = key + (start * heads + head) * width;
  vfloat32m4_t p0 = __riscv_vfmv_v_f_f32m4(0.0f, vl);
  vfloat32m4_t p1 = p0;
  for (long j = 0; j < width; ++j) {
    const float coeff = first_key[j];
    p0 = __riscv_vfmacc_vf_f32m4(p0, coeff, __riscv_vle32_v_f32m4(state + j * vl, vl), vl);
    p1 = __riscv_vfmacc_vf_f32m4(p1, coeff, __riscv_vle32_v_f32m4(state1 + j * vl, vl), vl);
  }
  for (long token = start; token < end; ++token) {
    const long qk = (token * heads + head) * width;
    const long next = token + (token + 1 < end);
    const float* next_key = key + (next * heads + head) * width;
    const float* q = query + qk;
    const float* k = key + qk;
    const long token_head = token * value_heads + value_head;
    const long pos = token_head * width + col;
    const long vpos = token * value_stride + value_head * width + col;
    const float decay0 = decay[token_head], decay1 = decay[token_head + 1];
    const vfloat32m4_t x0 = __riscv_vfwcvtbf16_f_f_v_f32m4(
        __riscv_vle16_v_bf16m2(value + vpos, vl), vl);
    vfloat32m4_t d0 =
        __riscv_vfsub_vv_f32m4(x0, __riscv_vfmul_vf_f32m4(p0, decay0, vl), vl);
    d0 = __riscv_vfmul_vf_f32m4(d0, beta[token_head], vl);
    const vfloat32m4_t x1 = __riscv_vfwcvtbf16_f_f_v_f32m4(
        __riscv_vle16_v_bf16m2(value + vpos + width, vl), vl);
    vfloat32m4_t d1 =
        __riscv_vfsub_vv_f32m4(x1, __riscv_vfmul_vf_f32m4(p1, decay1, vl), vl);
    d1 = __riscv_vfmul_vf_f32m4(d1, beta[token_head + 1], vl);
    p0 = __riscv_vfmv_v_f_f32m4(0.0f, vl);
    p1 = p0;
    vfloat32m4_t r0 = p0, r1 = p0;
    for (long j = 0; j < width; ++j) {
      const float kj = k[j], qj = q[j], nkj = next_key[j];
      float* row0 = state + j * vl;
      vfloat32m4_t s0 = __riscv_vfmul_vf_f32m4(__riscv_vle32_v_f32m4(row0, vl), decay0, vl);
      s0 = __riscv_vfmacc_vf_f32m4(s0, kj, d0, vl);
      __riscv_vse32_v_f32m4(row0, s0, vl);
      r0 = __riscv_vfmacc_vf_f32m4(r0, qj, s0, vl);
      p0 = __riscv_vfmacc_vf_f32m4(p0, nkj, s0, vl);
      float* row1 = state1 + j * vl;
      vfloat32m4_t s1 = __riscv_vfmul_vf_f32m4(__riscv_vle32_v_f32m4(row1, vl), decay1, vl);
      s1 = __riscv_vfmacc_vf_f32m4(s1, kj, d1, vl);
      __riscv_vse32_v_f32m4(row1, s1, vl);
      r1 = __riscv_vfmacc_vf_f32m4(r1, qj, s1, vl);
      p1 = __riscv_vfmacc_vf_f32m4(p1, nkj, s1, vl);
    }
    __riscv_vse16_v_bf16m2(out + pos, __riscv_vfncvtbf16_f_f_w_bf16m2(r0, vl), vl);
    __riscv_vse16_v_bf16m2(out + pos + width, __riscv_vfncvtbf16_f_f_w_bf16m2(r1, vl), vl);
  }
}
#endif

#if defined(RVV_TARGET_EVB2) && defined(_OPENMP)
static inline void gdn_copy_half_tile(float* dest, const float* src, size_t lanes) {
  for (long row = 0; row < GDN_STATE_WIDTH; ++row) {
    const long pos = row * GDN_STATE_TILE;
    __riscv_vse32_v_f32m4(dest + pos, __riscv_vle32_v_f32m4(src + pos, lanes), lanes);
  }
}

static void gdn_recurrent_host_heads(
    const float* query, const float* key, const __bf16* value,
    const float* decay, const float* beta, float* state, __bf16* out,
    const int32_t* offsets, const int32_t* slots, long sequences, long heads,
    long value_heads, long slot_stride, long first_head, long value_stride,
    const int32_t* checkpoint_ranges, const RvvGdnCheckpoint* checkpoints) {
  // Spread each sequence's tiles over the whole team so short prompts
  // do not leave cores idle alongside a longer prompt. Rotate the
  // extra tiles among threads when the batch has several sequences.
  const long tiles = GDN_STATE_WIDTH / GDN_STATE_TILE;
  const long tasks = (value_heads - first_head) * tiles;
  const long total_rows = offsets[sequences] - offsets[0];
  const long dominant_rows = total_rows - total_rows / 4;
#pragma omp parallel
  {
    const long tid = omp_get_thread_num();
    const long threads = omp_get_num_threads();
    const long each = tasks / threads;
    const long remainder = tasks % threads;
    const long rotation = first_head == 0 && sequences >= 4 ? remainder : 1;
    for (long seq = 0; seq < sequences; ++seq) {
      const long rank = (tid + seq * rotation) % threads;
      const long begin = offsets[seq], end = offsets[seq + 1];
      if (begin == end) continue;
      float* initial = state + slots[seq] * slot_stride;
      const int32_t checkpoint_begin = checkpoint_ranges ? checkpoint_ranges[seq] : 0;
      const int32_t checkpoint_end = checkpoint_ranges ? checkpoint_ranges[seq + 1] : 0;
      // On the 31-core team the dominant sequence leaves a few full tiles
      // on its critical path. Keep complete head pairs in the common work.
      const bool split_tail = threads == 31 && each % 2 == 0 &&
                              end - begin >= 512 && end - begin >= dominant_rows;
      const long first =
          rank * each + (split_tail ? 0 : (rank < remainder ? rank : remainder));
      const long last = first + each + (!split_tail && rank < remainder);
      for (long task = first; task < last;) {
        const bool paired = task % 2 == 0 && task + 1 < last;
        const long head = first_head / 2 + task / (2 * tiles);
        const long value_head = 2 * head + task % 2;
        const long col = task / 2 % tiles * GDN_STATE_TILE;
        const long tile_offset = (value_head * GDN_STATE_WIDTH + col) * GDN_STATE_WIDTH;
        float* state_tile = initial + tile_offset;
        long start = begin;
        for (int32_t cp = checkpoint_begin; cp <= checkpoint_end; ++cp) {
          const long stop = cp == checkpoint_end ? end : checkpoints[cp].end;
          if (paired) {
            recurrent_pipeline_pair(query, key, value, decay, beta, state_tile,
                                    out, start, stop, heads, value_heads,
                                    head, value_head, col, value_stride);
          } else {
            recurrent_pipeline_single(query, key, value, decay, beta,
                                      state_tile, out, start, stop, heads,
                                      value_heads, head, value_head, col, value_stride,
                                      GDN_STATE_TILE);
          }
          if (cp < checkpoint_end) {
            float* dest = state + checkpoints[cp].slot * slot_stride + tile_offset;
            const size_t tile_bytes = GDN_STATE_WIDTH * GDN_STATE_TILE * sizeof(float);
            memcpy(dest, state_tile, tile_bytes);
            if (paired) {
              const long second = GDN_STATE_WIDTH * GDN_STATE_WIDTH;
              memcpy(dest + second, state_tile + second, tile_bytes);
            }
          }
          start = stop;
        }
        task += paired ? 2 : 1;
      }
      if (split_tail && rank < 2 * remainder) {
        const long task = tasks - remainder + rank / 2;
        const long head = first_head / 2 + task / (2 * tiles);
        const long value_head = 2 * head + task % 2;
        const long col = task / 2 % tiles * GDN_STATE_TILE;
        const size_t lanes = GDN_STATE_TILE / 2;
        const long shift = rank % 2 * lanes;
        const long tile_offset =
            (value_head * GDN_STATE_WIDTH + col) * GDN_STATE_WIDTH + shift;
        float* state_tile = initial + tile_offset;
        // A state row occupies one cache line. Update each half privately
        // across tokens, then write it back once.
        _Alignas(64) float local[GDN_STATE_WIDTH * GDN_STATE_TILE];
        gdn_copy_half_tile(local, state_tile, lanes);
        long start = begin;
        for (int32_t cp = checkpoint_begin; cp <= checkpoint_end; ++cp) {
          const long stop = cp == checkpoint_end ? end : checkpoints[cp].end;
          recurrent_pipeline_single(query, key, value, decay, beta, local, out,
                                    start, stop, heads, value_heads, head, value_head,
                                    col + shift, value_stride, lanes);
          if (cp < checkpoint_end) {
            float* dest = state + checkpoints[cp].slot * slot_stride + tile_offset;
            gdn_copy_half_tile(dest, local, lanes);
          }
          start = stop;
        }
        gdn_copy_half_tile(state_tile, local, lanes);
      }
    }
  }
}

// PACC handles the first 16 value heads of the blocked prefill.
void rvv_gdn_recurrent_tail_strided_bf16(
    const float* query, const float* key, const __bf16* value,
    const float* decay, const float* beta, float* state, __bf16* out,
    const int32_t* offsets, const int32_t* slots, long sequences,
    long slot_stride, long value_stride) {
  gdn_recurrent_host_heads(query, key, value, decay, beta, state, out, offsets,
                           slots, sequences, 16, 32, slot_stride, 16, value_stride,
                           NULL, NULL);
}

void rvv_gdn_recurrent_tail_bf16(
    const float* query, const float* key, const __bf16* value,
    const float* decay, const float* beta, float* state, __bf16* out,
    const int32_t* offsets, const int32_t* slots, long sequences,
    long slot_stride) {
  rvv_gdn_recurrent_tail_strided_bf16(query, key, value, decay, beta, state, out,
                                      offsets, slots, sequences, slot_stride,
                                      32 * GDN_STATE_WIDTH);
}

void rvv_gdn_recurrent_checkpoints_tail_strided_bf16(
    const float* query, const float* key, const __bf16* value,
    const float* decay, const float* beta, float* state, __bf16* out,
    const int32_t* offsets, const int32_t* slots, const int32_t* checkpoint_ranges,
    const RvvGdnCheckpoint* checkpoints, long sequences, long slot_stride,
    long value_stride) {
  gdn_recurrent_host_heads(query, key, value, decay, beta, state, out, offsets,
                          slots, sequences, 16, 32, slot_stride, 16, value_stride,
                          checkpoint_ranges, checkpoints);
}

int rvv_gdn_recurrent_checkpoints_strided_bf16(
    const float* query, const float* key, const __bf16* value,
    const float* decay, const float* beta, float* state, __bf16* out,
    const int32_t* offsets, const int32_t* slots, const int32_t* checkpoint_ranges,
    const RvvGdnCheckpoint* checkpoints, long sequences, long heads,
    long value_heads, long width, long slot_stride, long value_stride) {
  if (sequences < 1 || sequences > 8 || heads != 16 || value_heads != 32 ||
      !rvv_gdn_state_uses_blocks(width, __riscv_vsetvlmax_e32m4())) return 0;
  const long start = offsets[0];
  const long rows = offsets[sequences] - start;
  const long row_elements = value_heads * width;
  if (rows >= 512) {
    rvv_gdn_touch_prefill_output(out + start * row_elements,
                                 rows * row_elements * sizeof(*out));
  }
  gdn_recurrent_host_heads(query, key, value, decay, beta, state, out, offsets,
                           slots, sequences, heads, value_heads, slot_stride,
                           0, value_stride, checkpoint_ranges, checkpoints);
  return 1;
}
#endif

// Each task keeps one value-channel tile of the recurrent state hot across
// the full sequence. Blocked state stores that tile contiguously by key row.
// In Qwen3.6 each pair of value heads shares Q/K. V221 reused those scalar
// loads across two independent FMA chains for 29.85 to 23.78 ms at 2304 rows.
void rvv_gdn_recurrent_strided_bf16(
    const float* query, const float* key, const __bf16* value,
    const float* decay, const float* beta, float* state, __bf16* out,
    const int32_t* offsets, const int32_t* slots, long sequences, long heads,
    long value_heads, long width, long slot_stride, long value_stride) {
  const long start = offsets[0];
  const long rows = offsets[sequences] - start;
  if (rows >= 512) {
    const long row_elements = value_heads * width;
    rvv_gdn_touch_prefill_output(out + start * row_elements,
                                 rows * row_elements * sizeof(*out));
  }
  const long tile = (long)__riscv_vsetvlmax_e32m4();
  const bool blocked_state = rvv_gdn_state_uses_blocks(width, tile);
  const long state_row_stride = blocked_state ? tile : width;
#if defined(RVV_TARGET_EVB2) && defined(_OPENMP)
  if (blocked_state && heads == 16 && value_heads == 2 * heads &&
      (rows >= 512 || (sequences <= 8 && rows >= GDN_HOST_PREFILL_MIN_ROWS))) {
    gdn_recurrent_host_heads(query, key, value, decay, beta, state, out, offsets,
                             slots, sequences, heads, value_heads, slot_stride,
                             0, value_stride, NULL, NULL);
    return;
  }
#endif
#if defined(RVV_TARGET_EVB2)
  if (blocked_state && value_heads == 2 * heads && rows >= 512) {
#pragma omp parallel for collapse(3) schedule(static)
    for (long seq = 0; seq < sequences; ++seq) {
      for (long head = 0; head < heads; ++head) {
        for (long col = 0; col < GDN_STATE_WIDTH; col += GDN_STATE_TILE) {
          float* state_pair = state + slots[seq] * slot_stride +
                              head * 2 * GDN_STATE_WIDTH * GDN_STATE_WIDTH +
                              col * GDN_STATE_WIDTH;
          for (long token = offsets[seq]; token < offsets[seq + 1]; ++token) {
            const long token_head = token * value_heads + head * 2;
            const long qk = (token * heads + head) * GDN_STATE_WIDTH;
            const long pos = token_head * GDN_STATE_WIDTH + col;
            const long vpos = token * value_stride + head * 2 * GDN_STATE_WIDTH + col;
            recurrent_head_pair(query + qk, key + qk, value + vpos, state_pair,
                                out + pos, decay[token_head], decay[token_head + 1],
                                beta[token_head], beta[token_head + 1]);
          }
        }
      }
    }
    return;
  }
#endif
  const long head_group = value_heads / heads;
#pragma omp parallel for collapse(3) schedule(static)
  for (long seq = 0; seq < sequences; ++seq) {
    for (long head = 0; head < value_heads; ++head) {
      for (long col = 0; col < width; col += tile) {
        const size_t vl = width - col < tile ? width - col : tile;
        const long state_col = blocked_state ? col * width : col;
        float* state_tile =
            state + slots[seq] * slot_stride + head * width * width + state_col;
        for (long token = offsets[seq]; token < offsets[seq + 1]; ++token) {
          const long token_head = token * value_heads + head;
          const long qk = (token * heads + head / head_group) * width;
          const float* q = query + qk;
          const float* k = key + qk;
          const long pos = token_head * width + col;
          const long vpos = token * value_stride + head * width + col;
          recurrent_step(q, k, value + vpos, state_tile, out + pos, width, vl,
                         state_row_stride, decay[token_head], beta[token_head]);
        }
      }
    }
  }
}

void rvv_gdn_recurrent_bf16(
    const float* query, const float* key, const __bf16* value,
    const float* decay, const float* beta, float* state, __bf16* out,
    const int32_t* offsets, const int32_t* slots, long sequences, long heads,
    long value_heads, long width, long slot_stride) {
  rvv_gdn_recurrent_strided_bf16(query, key, value, decay, beta, state, out, offsets,
                                 slots, sequences, heads, value_heads, width,
                                 slot_stride, value_heads * width);
}

static inline void normalize_decode(const __bf16* src, float* dst, long width) {
  // The RV64 ATen CPU kernel uses eight FP32 lanes and an ordered sum.
  const long lanes = 8;
  vfloat32m4_t squares = __riscv_vfmv_v_f_f32m4(0.0f, lanes);
  for (long i = 0; i < width; i += lanes) {
    const size_t vl = width - i < lanes ? width - i : lanes;
    const vfloat32m4_t x = __riscv_vfwcvtbf16_f_f_v_f32m4(
        __riscv_vle16_v_bf16m2(src + i, vl), vl);
    __riscv_vse32_v_f32m4(dst + i, x, vl);
    squares = __riscv_vfmacc_vv_f32m4_tu(squares, x, x, vl);
  }
  const vfloat32m1_t zero = __riscv_vfmv_v_f_f32m1(0.0f, 1);
  const float sum = __riscv_vfmv_f_s_f32m1_f32(
      __riscv_vfredosum_vs_f32m4_f32m1(squares, zero, lanes));
  const float multiplier = 1.0f / sqrtf(sum + 1e-5f);
  for (long i = 0; i < width; ++i) dst[i] *= multiplier;
}

// Preserve the FP32 operation order and FMA contraction of the RV64 CPU op.
static inline void decode_step(const float* q, const float* k,
                                const __bf16* value, float* state, __bf16* out,
                                long width, size_t vl, long state_row_stride,
                                float decay, float beta, float scale) {
  const vfloat32m4_t zero = __riscv_vfmv_v_f_f32m4(0.0f, vl);
  vfloat32m4_t prediction = zero;
  for (long j = 0; j < width; ++j) {
    const vfloat32m4_t decayed =
        __riscv_vfmul_vf_f32m4(__riscv_vle32_v_f32m4(state + j * state_row_stride, vl),
                               decay, vl);
    prediction = __riscv_vfmacc_vf_f32m4(prediction, k[j], decayed, vl);
  }
  const vfloat32m4_t v = __riscv_vfwcvtbf16_f_f_v_f32m4(
      __riscv_vle16_v_bf16m2(value, vl), vl);
  const vfloat32m4_t delta = __riscv_vfmul_vf_f32m4(
      __riscv_vfsub_vv_f32m4(v, prediction, vl), beta, vl);
  vfloat32m4_t result = zero;
  // The default eight-way unroll spills m4 state vectors on EVB2.
#if defined(RVV_TARGET_EVB2) && defined(__clang__)
#pragma clang loop unroll_count(4)
#endif
  for (long j = 0; j < width; ++j) {
    float* row = state + j * state_row_stride;
    const vfloat32m4_t correction = __riscv_vfmul_vf_f32m4(delta, k[j], vl);
    const vfloat32m4_t s = __riscv_vfmacc_vf_f32m4(
        correction, decay, __riscv_vle32_v_f32m4(row, vl), vl);
    __riscv_vse32_v_f32m4(row, s, vl);
    const vfloat32m4_t product = __riscv_vfmul_vf_f32m4(s, q[j], vl);
    result = __riscv_vfmacc_vf_f32m4(result, scale, product, vl);
  }
  __riscv_vse16_v_bf16m2(out, __riscv_vfncvtbf16_f_f_w_bf16m2(result, vl), vl);
}

static inline float decode_decay(__bf16 a, float a_log, __bf16 dt_bias) {
  const float gate = (float)a + (float)dt_bias;
  const float softplus =
      gate > 20.0f ? gate : gate < -20.0f ? expf(gate) : log1pf(expf(gate));
  return expf(-expf(a_log) * softplus);
}

static inline float decode_beta(__bf16 b) {
  // The CPU decode expression rounds exp, add and reciprocal to BF16.
  const __bf16 exp_b = (__bf16)expf(-(float)b);
  const __bf16 denominator = (__bf16)(1.0f + (float)exp_b);
  return (float)(__bf16)(1.0f / (float)denominator);
}

void rvv_gdn_decode_head_bf16(
    const __bf16* query, const __bf16* key, const __bf16* value, __bf16 a,
    __bf16 b, float a_log, __bf16 dt_bias, float* state, __bf16* out, long width,
    long tile, float query_scale, bool blocked_state) {
  float q[width], k[width];
  normalize_decode(query, q, width);
  normalize_decode(key, k, width);
  const float decay = decode_decay(a, a_log, dt_bias);
  const float beta = decode_beta(b);
  const long state_row_stride = blocked_state ? tile : width;
  for (long col = 0; col < width; col += tile) {
    const size_t vl = width - col < tile ? width - col : tile;
    const long state_col = blocked_state ? col * width : col;
    decode_step(q, k, value + col, state + state_col, out + col, width, vl,
                state_row_stride, decay, beta, query_scale);
  }
}

static inline void decode_pair_tile(
    const float* q0, const float* k0, const __bf16* value0,
    const float* q1, const float* k1, const __bf16* value1,
    float* state, float* first_state, __bf16* out0, __bf16* out1,
    long stride, float decay0, float beta0, float decay1, float beta1,
    float scale) {
  const size_t lanes = GDN_STATE_TILE;
  const vfloat32m4_t zero = __riscv_vfmv_v_f_f32m4(0.0f, lanes);
  vfloat32m4_t prediction0 = zero;
  for (long j = 0; j < GDN_STATE_WIDTH; ++j) {
    const vfloat32m4_t before = __riscv_vle32_v_f32m4(state + j * stride, lanes);
    const vfloat32m4_t decayed = __riscv_vfmul_vf_f32m4(before, decay0, lanes);
    prediction0 = __riscv_vfmacc_vf_f32m4(prediction0, k0[j], decayed, lanes);
  }
  const vfloat32m4_t first_value = __riscv_vfwcvtbf16_f_f_v_f32m4(
      __riscv_vle16_v_bf16m2(value0, lanes), lanes);
  const vfloat32m4_t delta0 = __riscv_vfmul_vf_f32m4(
      __riscv_vfsub_vv_f32m4(first_value, prediction0, lanes), beta0, lanes);
  vfloat32m4_t result0 = zero;
  vfloat32m4_t prediction1 = zero;
  // Save the first position for rollback and use it in registers for the
  // second prediction. Both predictions follow the original key-row order.
  for (long j = 0; j < GDN_STATE_WIDTH; ++j) {
    const vfloat32m4_t before = __riscv_vle32_v_f32m4(state + j * stride, lanes);
    const vfloat32m4_t correction = __riscv_vfmul_vf_f32m4(delta0, k0[j], lanes);
    const vfloat32m4_t updated =
        __riscv_vfmacc_vf_f32m4(correction, decay0, before, lanes);
    __riscv_vse32_v_f32m4(first_state + j * stride, updated, lanes);
    const vfloat32m4_t product = __riscv_vfmul_vf_f32m4(updated, q0[j], lanes);
    result0 = __riscv_vfmacc_vf_f32m4(result0, scale, product, lanes);
    const vfloat32m4_t decayed = __riscv_vfmul_vf_f32m4(updated, decay1, lanes);
    prediction1 = __riscv_vfmacc_vf_f32m4(prediction1, k1[j], decayed, lanes);
  }
  const vfloat32m4_t second_value = __riscv_vfwcvtbf16_f_f_v_f32m4(
      __riscv_vle16_v_bf16m2(value1, lanes), lanes);
  const vfloat32m4_t delta1 = __riscv_vfmul_vf_f32m4(
      __riscv_vfsub_vv_f32m4(second_value, prediction1, lanes), beta1, lanes);
  vfloat32m4_t result1 = zero;
  for (long j = 0; j < GDN_STATE_WIDTH; ++j) {
    const vfloat32m4_t saved = __riscv_vle32_v_f32m4(first_state + j * stride, lanes);
    const vfloat32m4_t correction = __riscv_vfmul_vf_f32m4(delta1, k1[j], lanes);
    const vfloat32m4_t updated =
        __riscv_vfmacc_vf_f32m4(correction, decay1, saved, lanes);
    __riscv_vse32_v_f32m4(state + j * stride, updated, lanes);
    const vfloat32m4_t product = __riscv_vfmul_vf_f32m4(updated, q1[j], lanes);
    result1 = __riscv_vfmacc_vf_f32m4(result1, scale, product, lanes);
  }
  __riscv_vse16_v_bf16m2(
      out0, __riscv_vfncvtbf16_f_f_w_bf16m2(result0, lanes), lanes);
  __riscv_vse16_v_bf16m2(
      out1, __riscv_vfncvtbf16_f_f_w_bf16m2(result1, lanes), lanes);
}

void rvv_gdn_decode_pair_head_bf16(
    const __bf16* query0, const __bf16* key0, const __bf16* value0,
    const __bf16* query1, const __bf16* key1, const __bf16* value1,
    __bf16 a0, __bf16 b0, __bf16 a1, __bf16 b1, float a_log, __bf16 dt_bias,
    float* state, float* first_state, __bf16* out0, __bf16* out1,
    float query_scale, bool blocked_state) {
  const long width = GDN_STATE_WIDTH;
  const long tile = GDN_STATE_TILE;
  float q0[GDN_STATE_WIDTH], k0[GDN_STATE_WIDTH];
  float q1[GDN_STATE_WIDTH], k1[GDN_STATE_WIDTH];
  normalize_decode(query0, q0, width);
  normalize_decode(key0, k0, width);
  normalize_decode(query1, q1, width);
  normalize_decode(key1, k1, width);
  const float decay0 = decode_decay(a0, a_log, dt_bias);
  const float decay1 = decode_decay(a1, a_log, dt_bias);
  const float beta0 = decode_beta(b0);
  const float beta1 = decode_beta(b1);
  const long stride = blocked_state ? tile : width;
  for (long col = 0; col < width; col += tile) {
    const long offset = blocked_state ? col * width : col;
    decode_pair_tile(q0, k0, value0 + col, q1, k1, value1 + col,
                     state + offset, first_state + offset, out0 + col, out1 + col,
                     stride, decay0, beta0, decay1, beta1, query_scale);
  }
}

void rvv_gdn_decode_bf16(
    const __bf16* qkv, const __bf16* a, const __bf16* b, const float* a_log,
    const __bf16* dt_bias, float* state, __bf16* out, const int32_t* slots,
    long batch, long heads, long value_heads, long width, long slot_stride) {
  const long tile = (long)__riscv_vsetvlmax_e32m4();
  const bool blocked_state = rvv_gdn_state_uses_blocks(width, tile);
  const long head_group = value_heads / heads;
  const long key_dim = heads * width;
  const long qkv_dim = 2 * key_dim + value_heads * width;
  const float query_scale = (float)(1.0 / sqrt((double)width));
#pragma omp parallel for collapse(2) schedule(static)
  for (long seq = 0; seq < batch; ++seq) {
    for (long head = 0; head < value_heads; ++head) {
      const __bf16* q_src = qkv + seq * qkv_dim + (head / head_group) * width;
      const __bf16* value = qkv + seq * qkv_dim + 2 * key_dim + head * width;
      const long token_head = seq * value_heads + head;
      float* head_state =
          state + slots[seq] * slot_stride + head * width * width;
      rvv_gdn_decode_head_bf16(q_src, q_src + key_dim, value, a[token_head],
                               b[token_head], a_log[head], dt_bias[head],
                               head_state, out + token_head * width, width,
                               tile, query_scale, blocked_state);
    }
  }
}
