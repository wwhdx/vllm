// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

#include <fenv.h>
#include <float.h>
#include <math.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include <omp.h>
#include <riscv_vector.h>

#if defined(RVV_TARGET_EVB2)
#include "rvv_linear_kernels.h"
#endif
#include "rvv_moe_packed_kernels.h"
#include "rvv_moe_codec.h"
#include "rvv_moe_kernels.h"
#include "rvv_pacc_moe.h"

#if defined(RVV_USE_SKL_SWIGLU)
void skl_swiglu_f32_zve32f(float* out, const float* gate, const float* up,
                          float delta, size_t n);
#endif

static inline void pack_expert_weights(const __bf16* weight, __bf16* packed,
                                       long experts, long k, long n,
                                       rvv_pacc_w13_bounds* bounds) {
  const long tile = (long)__riscv_vsetvlmax_e16m2();
  const long blocks = (n + tile - 1) / tile;
  const long accumulators = 2 * tile;
  const long steps = k / accumulators;
  const long vector_k = steps * accumulators;
#pragma omp parallel for collapse(2) schedule(static)
  for (long expert = 0; expert < experts; ++expert) {
    for (long blk = 0; blk < blocks; ++blk) {
      const long col = blk * tile;
      const size_t vl = n - col < tile ? n - col : tile;
      const __bf16* src = weight + (expert * n + col) * k;
      __bf16* dst = packed + (expert * blocks + blk) * k * tile;
      vuint16m2_t minimum, maximum;
      if (bounds != NULL) {
        minimum = __riscv_vmv_v_x_u16m2(0x7fff, vl);
        maximum = __riscv_vmv_v_x_u16m2(0, vl);
      }
      for (long i = 0; i < k; ++i) {
        // Group K indices by their lane in the row-major dot product.
        const long index = i < vector_k
                               ? i / steps + (i % steps) * accumulators
                               : i;
        const vbfloat16m2_t w =
            __riscv_vlse16_v_bf16m2(src + index, k * sizeof(*src), vl);
        __riscv_vse16_v_bf16m2(dst + i * tile, w, vl);
        if (bounds != NULL) {
          vuint16m2_t bits = __riscv_vreinterpret_v_bf16m2_u16m2(w);
          bits = __riscv_vand_vx_u16m2(bits, 0x7fff, vl);
          maximum = __riscv_vmaxu_vv_u16m2(maximum, bits, vl);
          const vbool8_t nonzero = __riscv_vmsne_vx_u16m2_b8(bits, 0, vl);
          minimum = __riscv_vminu_vv_u16m2_mu(nonzero, minimum, minimum, bits, vl);
        }
      }
      if (bounds != NULL) {
        __riscv_vse8_v_u8m1(bounds[expert].minimum + col,
                            __riscv_vnsrl_wx_u8m1(minimum, 7, vl), vl);
        __riscv_vse8_v_u8m1(bounds[expert].maximum + col,
                            __riscv_vnsrl_wx_u8m1(maximum, 7, vl), vl);
      }
    }
  }
}

void rvv_pack_expert_weights_bf16(const __bf16* weight, __bf16* packed,
                                  long experts, long k, long n) {
  pack_expert_weights(weight, packed, experts, k, n, NULL);
}

#if defined(RVV_TARGET_EVB2)
void rvv_pack_expert_w13_with_bounds_bf16(const __bf16* weight, __bf16* packed,
                                          long experts,
                                          rvv_pacc_w13_bounds* bounds) {
  pack_expert_weights(weight, packed, experts, 2048, 1024, bounds);
}
#endif

static inline void project_gate_tile(
    const __bf16* input, const __bf16* weight, float* gate_up,
    const int64_t* order, long begin, long end, long topk, long hidden,
    long intermediate, long col, long tile, bool permuted) {
  // V213 measured 1.21–1.26 TFLOP/s for 1024-row EVB2 route replays.
  // Each K step loads one activation scalar per routed row. Reuse a
  // weight vector across those rows and avoid a second activation copy.
  const size_t vl = 2 * intermediate - col < tile
                        ? 2 * intermediate - col
                        : tile;
#if defined(RVV_TARGET_EVB2)
  const long rows = end - begin;
  // Six-row blocks save a weight pass for some small Qwen expert jobs.
  if (permuted && tile == 16 && hidden == 2048 && intermediate == 512 &&
      rows <= 24 && (rows + 5) / 6 < (rows + 4) / 5) {
    for (; end - begin >= 6; begin += 6) {
      packed_tile_rows(input, weight, gate_up, order + begin, 6, topk, hidden,
                       2 * intermediate, col, tile, vl, PACKED_MOE_BF16, true, -1);
    }
  }
#endif
  packed_tile(input, weight, gate_up, order, begin, end, topk, hidden,
              2 * intermediate, col, tile, vl, PACKED_MOE_BF16, permuted);
}

static inline void swiglu_row(const float* gate_up, float* act, long intermediate,
                              long lanes, long steps, bool permuted) {
#if defined(RVV_USE_SKL_SWIGLU)
  if (!permuted) {
    skl_swiglu_f32_zve32f(act, gate_up, gate_up + intermediate, 0, intermediate);
    return;
  }
  float values[intermediate];
  skl_swiglu_f32_zve32f(values, gate_up, gate_up + intermediate, 0, intermediate);
  for (long block = 0; block < steps; ++block) {
    for (long lane = 0, vl; lane < lanes; lane += vl) {
      vl = __riscv_vsetvl_e32m8(lanes - lane);
      vfloat32m8_t v = __riscv_vle32_v_f32m8(values + block * lanes + lane, vl);
      __riscv_vsse32_v_f32m8(act + lane * steps + block,
                             steps * sizeof(*act), v, vl);
    }
  }
  for (long col = lanes * steps; col < intermediate; ++col) act[col] = values[col];
#else
  for (long col = 0; col < intermediate; ++col) {
    const long lane = permuted && col < lanes * steps
                          ? (col % lanes) * steps + col / lanes
                          : col;
    const float gate = gate_up[col];
    act[lane] = (gate / (1.0f + expf(-gate))) * gate_up[col + intermediate];
  }
#endif
}

#if defined(RVV_TARGET_EVB2)
#if defined(RVV_USE_SKL_SWIGLU)
// Advertise the SwiGLU contract shared with the grouped PACC kernel.
bool rvv_moe_uses_skl_swiglu(void) { return true; }
#endif

static void swiglu_expert_unpermuted(float* act, const float* gate_up) {
  swiglu_row(gate_up, act, 512, 32, 16, false);
}
#endif

static inline void project_down_tile(
    const float* act, const __bf16* w2, float* expert_output,
    const int64_t* order, const rvv_codec_matrix* encoded_down, long index,
    long begin, long end, long intermediate, long hidden, long col, long tile,
    bool widen_down, bool permuted, bool output_grouped) {
#if !defined(__riscv_zvbb)
  (void)encoded_down;
#endif
  const size_t vl = hidden - col < tile ? hidden - col : tile;
  const long elements = intermediate * tile;
  const __bf16* weight = w2 == NULL ? NULL : w2 + index * elements;
  // Widen each busy expert's tile once for reuse across six-row groups.
  // V213 measured about 99% of the EVB2 FP32 FMA rate after subtracting
  // the tile expansion in 1024-row replays with compressed weights.
  if (widen_down && end - begin >= 12) {
    float widened[elements];
#if defined(__riscv_zvbb)
    if (encoded_down != NULL) {
      unpack_tile(encoded_down, index, elements, widened, true);
    } else
#endif
    {
      for (long i = 0; i < elements; i += tile) {
        const vbfloat16m2_t w = __riscv_vle16_v_bf16m2(weight + i, vl);
        const vfloat32m4_t fp32 = __riscv_vfwcvtbf16_f_f_v_f32m4(w, vl);
        __riscv_vse32_v_f32m4(widened + i, fp32, vl);
      }
    }
    packed_tile_with_output_order(
        act, widened, expert_output, order, begin, end, 1, intermediate,
        hidden, col, tile, vl, PACKED_MOE_FP32_TILE, true, output_grouped);
    return;
  }
#if defined(__riscv_zvbb)
  __bf16 decoded[encoded_down ? elements : 1];
  if (encoded_down != NULL) {
    unpack_tile(encoded_down, index, elements, decoded, false);
    weight = decoded;
  }
#endif
  packed_tile_with_output_order(
      act, weight, expert_output, order, begin, end, 1, intermediate,
      hidden, col, tile, vl, PACKED_MOE_FP32_INPUT, permuted, output_grouped);
}

#if defined(RVV_TARGET_EVB2)

typedef struct {
  long begin;
  long end;
  long expert_rows;
  long group;
  bool try_pacc;
} ExpertJob;

typedef struct {
  uint8_t minimum;
  uint8_t maximum;
} ExponentRange;

static ExponentRange activation_exponents(const __bf16* row) {
  const size_t vl = __riscv_vsetvlmax_e16m8();
  vuint16m8_t minimum = __riscv_vmv_v_x_u16m8(0x7fff, vl);
  vuint16m8_t maximum = __riscv_vmv_v_x_u16m8(0, vl);
  for (size_t col = 0; col < 2048; col += vl) {
    const vbfloat16m8_t x = __riscv_vle16_v_bf16m8(row + col, vl);
    const vuint16m8_t mag =
        __riscv_vand_vx_u16m8(__riscv_vreinterpret_v_bf16m8_u16m8(x), 0x7fff, vl);
    const vbool2_t nonzero = __riscv_vmsne_vx_u16m8_b2(mag, 0, vl);
    minimum = __riscv_vminu_vv_u16m8_mu(nonzero, minimum, minimum, mag, vl);
    maximum = __riscv_vmaxu_vv_u16m8(maximum, mag, vl);
  }
  const vuint16m1_t seed = __riscv_vmv_v_x_u16m1(0, 1);
  const vuint16m1_t lo = __riscv_vredminu_vs_u16m8_u16m1(
      minimum, __riscv_vmv_v_x_u16m1(0x7fff, 1), vl);
  const vuint16m1_t hi = __riscv_vredmaxu_vs_u16m8_u16m1(maximum, seed, vl);
  return (ExponentRange){__riscv_vmv_x_s_u16m1_u16(lo) >> 7,
                         __riscv_vmv_x_s_u16m1_u16(hi) >> 7};
}

// A 2048-term dot is bounded by 2048 times a power-of-two product bound.
// Clamp the latter at the FP32 subnormal quantum for XSfmm's round-to-odd.
static int dot_bound_exponent(int product_exponents) {
  const int exponent = product_exponents - 241;
  return exponent < -138 ? -138 : exponent;
}

static bool w13_group_is_exact(const rvv_pacc_w13_bounds* w, ExponentRange x) {
  if (x.maximum == 255) return false;
  for (int gate = 0; gate < 512; ++gate) {
    const int up = gate + 512;
    const int gate_max = x.maximum + w->maximum[gate];
    const int up_max = x.maximum + w->maximum[up];
    if (w->maximum[gate] == 255 || w->maximum[up] == 255 ||
        gate_max > 368 || up_max > 368) return false;
    if (w->minimum[gate] == 255 || w->minimum[up] == 255 || x.minimum == 255) continue;
    const int wmin = w->minimum[gate] < w->minimum[up] ? w->minimum[gate] : w->minimum[up];
    // One K step preserves the two BF16 significands in a normal FP32
    // product. Use a margin above the normal exponent boundary.
    if (x.minimum != 0 && wmin != 0 && x.minimum + wmin >= 142) continue;
    // The sigmoid factor is bounded by two, keeping the product below 2^-150.
    // W2 clears the sign of zero in its final reduction.
    if (dot_bound_exponent(gate_max) + dot_bound_exponent(up_max) > -152) return false;
  }
  return true;
}

long rvv_prepare_exact_w13(
    const __bf16* x, __bf16* packed_x, const int32_t* ids, const int64_t* order,
    const int64_t* offsets, long groups, long m, long minimum, long maximum,
    const rvv_pacc_w13_bounds* bounds, uint8_t* eligible, bool* input_ready) {
  if (fegetround() != FE_TONEAREST) return 0;
  bool has_candidate = false;
  for (long group = 0; group < groups; ++group) {
    const long rows = offsets[group + 1] - offsets[group];
    if (rows >= minimum && rows <= maximum) {
      has_candidate = true;
      break;
    }
  }
  if (!has_candidate) return 0;

  enum { hidden = 2048, topk = 8, tile = 16 };
  ExponentRange input_bounds[m];
#pragma omp parallel for schedule(static)
  for (long row = 0; row < m; ++row) {
    const __bf16* source = x + row * hidden;
    input_bounds[row] = activation_exponents(source);
    pack_moe_input_row(source, packed_x + row * hidden, hidden, tile);
  }
  *input_ready = true;
  long count = 0;
  for (long group = 0; group < groups; ++group) {
    eligible[group] = 0;
    const long begin = offsets[group], end = offsets[group + 1];
    if (end - begin < minimum || end - begin > maximum) continue;
    ExponentRange range = {255, 0};
    for (long route = begin; route < end; ++route) {
      const ExponentRange row = input_bounds[order[route] / topk];
      if (row.minimum < range.minimum) range.minimum = row.minimum;
      if (row.maximum > range.maximum) range.maximum = row.maximum;
    }
    eligible[group] = w13_group_is_exact(&bounds[ids[order[begin]]], range);
    count += eligible[group];
  }
  return count;
}

static int compare_expert_jobs(const void* left, const void* right) {
  const ExpertJob* a = left;
  const ExpertJob* b = right;
  const long a_rows = a->end - a->begin;
  const long b_rows = b->end - b->begin;
  if (a_rows != b_rows) return a_rows > b_rows ? -1 : 1;
  if (a->expert_rows != b->expert_rows) {
    return a->expert_rows > b->expert_rows ? -1 : 1;
  }
  return (a->begin > b->begin) - (a->begin < b->begin);
}

static long balanced_expert_split(long rows) {
  const long middle = rows / 2;
  long best = middle, best_passes = INT64_MAX, best_gap = INT64_MAX;
  // Both jobs decode the expert's weight tiles. Near the midpoint, favor
  // splits that need fewer five-row W13 and six-row W2 weight passes.
  for (long first = middle - 5; first <= middle + 5; ++first) {
    const long second = rows - first;
    const long passes = (first + 4) / 5 + (second + 4) / 5 +
                        (first + 5) / 6 + (second + 5) / 6;
    const long gap = labs(first - second);
    if (passes < best_passes || (passes == best_passes && gap < best_gap)) {
      best = first;
      best_passes = passes;
      best_gap = gap;
    }
  }
  return best;
}

#if defined(__riscv_zvbb)
// Decode each 64-value block directly into four 16-column FMA steps.
// This keeps the original K-lane accumulation and FP32 reduction order.
static inline __attribute__((always_inline)) void stream_four_or_less(
    const void* input, PackedRow row, float* output, const int64_t* order,
    long count, long row_divisor, long k, long width, long col,
    bool fp32, long output_begin) {
  enum { tile = 16, lanes = 32 };
  const long steps = k / lanes;
  const long i0 = order[0] / row_divisor * k;
  const long i1 = count > 1 ? order[1] / row_divisor * k : i0;
  const long i2 = count > 2 ? order[2] / row_divisor * k : i0;
  const long i3 = count > 3 ? order[3] / row_divisor * k : i0;
  const vfloat32m4_t zero = __riscv_vfmv_v_f_f32m4(0.0f, tile);
  float partial[count][tile * tile];
  const uint8_t* src = row.payload;
  const uint8_t* headers = row.headers;

#define STREAM_FMA(bits, step) do {                                                 \
    const vbfloat16m2_t value = (bits);                                              \
    if (fp32) {                                                                     \
      const float* x = input;                                                       \
      const vfloat32m4_t w = __riscv_vfwcvtbf16_f_f_v_f32m4(value, tile);            \
      a0 = __riscv_vfmacc_vf_f32m4(a0, x[i0 + (step)], w, tile);                    \
      if (count > 1) a1 = __riscv_vfmacc_vf_f32m4(a1, x[i1 + (step)], w, tile);    \
      if (count > 2) a2 = __riscv_vfmacc_vf_f32m4(a2, x[i2 + (step)], w, tile);    \
      if (count > 3) a3 = __riscv_vfmacc_vf_f32m4(a3, x[i3 + (step)], w, tile);    \
    } else {                                                                       \
      const __bf16* x = input;                                                      \
      a0 = __riscv_vfwmaccbf16_vf_f32m4(a0, x[i0 + (step)], value, tile);           \
      if (count > 1) a1 = __riscv_vfwmaccbf16_vf_f32m4(a1, x[i1 + (step)], value, tile); \
      if (count > 2) a2 = __riscv_vfwmaccbf16_vf_f32m4(a2, x[i2 + (step)], value, tile); \
      if (count > 3) a3 = __riscv_vfwmaccbf16_vf_f32m4(a3, x[i3 + (step)], value, tile); \
    }                                                                              \
  } while (0)

  for (long lane = 0; lane < lanes; ++lane) {
    vfloat32m4_t a0 = zero, a1 = zero, a2 = zero, a3 = zero;
    for (long j = lane * steps; j < (lane + 1) * steps; j += 4) {
      const uint8_t exponent = *headers++;
      if (exponent == RVV_CODEC_RAW) {
        const __bf16* raw = (const __bf16*)src;
        STREAM_FMA(__riscv_vle16_v_bf16m2(raw, tile), j);
        STREAM_FMA(__riscv_vle16_v_bf16m2(raw + tile, tile), j + 1);
        STREAM_FMA(__riscv_vle16_v_bf16m2(raw + 2 * tile, tile), j + 2);
        STREAM_FMA(__riscv_vle16_v_bf16m2(raw + 3 * tile, tile), j + 3);
        src += RVV_CODEC_RAW_BYTES;
      } else {
        const vuint8m2_t codes = __riscv_vle8_v_u8m2(src + 64, 32);
        const vbfloat16m4_t first =
            expand32(src, __riscv_vand_vx_u8m2(codes, 15, 32), exponent);
        STREAM_FMA(__riscv_vget_v_bf16m4_bf16m2(first, 0), j);
        STREAM_FMA(__riscv_vget_v_bf16m4_bf16m2(first, 1), j + 1);
        const vbfloat16m4_t second =
            expand32(src + 32, __riscv_vsrl_vx_u8m2(codes, 4, 32), exponent);
        STREAM_FMA(__riscv_vget_v_bf16m4_bf16m2(second, 0), j + 2);
        STREAM_FMA(__riscv_vget_v_bf16m4_bf16m2(second, 1), j + 3);
        src += RVV_CODEC_PACKED_BYTES;
      }
    }
    store_partial(partial[0], lane, tile, a0, tile);
    if (count > 1) store_partial(partial[1], lane, tile, a1, tile);
    if (count > 2) store_partial(partial[2], lane, tile, a2, tile);
    if (count > 3) store_partial(partial[3], lane, tile, a3, tile);
  }
#undef STREAM_FMA

  for (long r = 0; r < count; ++r) {
    const long dest = output_begin < 0 ? order[r] : output_begin + r;
    __riscv_vse32_v_f32m4(output + dest * width + col, reduce_output_columns(partial[r], tile), tile);
  }
}

static inline __attribute__((always_inline)) void stream_small_tile(
    const void* input, PackedRow row, float* output, const int64_t* order,
    long count, long divisor, long k, long width, long col, bool fp32, long dest) {
#define STREAM_COUNT(n) stream_four_or_less(input, row, output, order, n, divisor, k, width, col, fp32, dest)
  switch (count) {
    case 1: STREAM_COUNT(1); break;
    case 2: STREAM_COUNT(2); break;
    case 3: STREAM_COUNT(3); break;
    case 4: STREAM_COUNT(4); break;
  }
#undef STREAM_COUNT
}
#endif

static void run_expert_job(
    const ExpertJob* job, bool gate_ready, const __bf16* input,
    const __bf16* w13, const __bf16* w2, const int32_t* ids,
    float* gate_up, float* act, float* expert_output, const int64_t* order,
    const rvv_codec_matrix* down, const rvv_codec_matrix* encoded_gate,
    bool output_grouped) {
  // The split jobs are specific to Qwen3.6 on the VLEN128 host.
  enum { tile = 16, hidden = 2048, intermediate = 512, topk = 8 };
  const long begin = job->begin, end = job->end, expert = ids[order[begin]];
  const long gate_blocks = 2 * intermediate / tile, down_blocks = hidden / tile;
  const long gate_tile_elements = hidden * tile;
#if defined(__riscv_zvbb)
  const bool tiny = end - begin <= 4;
#endif
  if (!gate_ready) {
#if defined(__riscv_zvbb)
    const bool stream_gate = tiny && encoded_gate && encoded_gate->headers;
    _Alignas(64) __bf16 decoded[encoded_gate && !stream_gate ? gate_tile_elements : 1];
#else
    (void)encoded_gate;
#endif
    for (long blk = 0; blk < gate_blocks; ++blk) {
      const long index = expert * gate_blocks + blk;
#if defined(__riscv_zvbb)
      if (stream_gate) {
        const PackedRow row = rvv_codec_row(encoded_gate, index, gate_tile_elements);
        stream_small_tile(input, row, gate_up, order + begin, end - begin,
                          topk, hidden, 2 * intermediate, blk * tile, false, -1);
        continue;
      }
      const __bf16* weight = packed_bf16_tile(
          w13, encoded_gate, index, gate_tile_elements, decoded);
#else
      const __bf16* weight = w13 + index * gate_tile_elements;
#endif
      project_gate_tile(input, weight, gate_up, order, begin, end,
                        topk, hidden, intermediate, blk * tile, tile, true);
    }
  }
  for (long item = begin; item < end; ++item) {
    const long row = order[item];
    swiglu_row(gate_up + row * 2 * intermediate, act + row * intermediate,
               intermediate, 2 * tile, intermediate / (2 * tile), true);
  }
#if defined(__riscv_zvbb)
  const bool stream_down = tiny && down && down->headers;
#endif
  for (long blk = 0; blk < down_blocks; ++blk) {
    const long index = expert * down_blocks + blk;
#if defined(__riscv_zvbb)
    if (stream_down) {
      const PackedRow row = rvv_codec_row(down, index, tile * intermediate);
      stream_small_tile(act, row, expert_output, order + begin, end - begin,
                        1, intermediate, hidden, blk * tile, true, output_grouped ? begin : -1);
      continue;
    }
#endif
    project_down_tile(act, w2, expert_output, order, down, index, begin, end,
                      intermediate, hidden, blk * tile, tile, true, true, output_grouped);
  }
}

typedef struct {
  const rvv_pacc_expert_batch* batch;
  float* activations;
  bool grouped;
  const __bf16* raw_down;
} ExactW13Completion;

static void enqueue_exact_w2(void* context, long group) {
  const ExactW13Completion* completion = context;
  const rvv_pacc_expert_batch* batch = completion->batch;
  float* act = completion->activations;
  const bool grouped = completion->grouped;
  const __bf16* raw_down = completion->raw_down;
  const long begin = batch->offsets[group], end = batch->offsets[group + 1];
  const long expert = batch->ids[batch->order[begin]];
#pragma omp task firstprivate(batch, act, begin, end, expert, grouped, raw_down)
  {
    enum { tile = 16, hidden = 2048, intermediate = 512, blocks = hidden / tile };
#pragma omp taskloop grainsize(16)
    for (long item = begin; item < end; ++item) {
      const long row = batch->order[item];
      swiglu_row(batch->gate_up + row * 2 * intermediate, act + row * intermediate,
                 intermediate, 2 * tile, intermediate / (2 * tile), true);
    }
    // Keep each expanded W2 tile across every routed row of this expert.
#pragma omp taskloop grainsize(4)
    for (long block = 0; block < blocks; ++block) {
      project_down_tile(act, raw_down, batch->expert_output, batch->order, batch->down,
                        expert * blocks + block, begin, end, intermediate, hidden,
                        block * tile, tile, true, true, grouped);
    }
  }
  // The outer team joins the W2 tasks before merging the route outputs.
  batch->selected[group] = RVV_PACC_EXPERT_W2;
}

static long offload_experts(
    void* device, const rvv_pacc_expert_batch* batch, rvv_pacc_experts_fn regular,
    rvv_pacc_exact_w13_fn exact, bool early_w13, bool small_w13,
    const uint8_t* eligible, ExactW13Completion* completion,
    rvv_pacc_retained_experts_fn retained, const uint8_t* device_experts) {
  if (retained) return retained(device, batch, device_experts);
  if (early_w13) {
    return exact(device, batch, eligible, enqueue_exact_w2, completion);
  }
  long offloaded = regular(device, batch);
  if (small_w13) {
    offloaded += exact(device, batch, eligible, enqueue_exact_w2, completion);
  }
  return offloaded;
}

static void limit_small_offload(uint8_t* eligible, const int64_t* offsets, long groups,
                                long minimum, long excess) {
  // Keep the largest groups to amortize one device submission over more rows.
  for (long rows = minimum; excess > 0 && rows < RVV_PACC_MIN_EXPERT_ROWS; ++rows) {
    for (long group = 0; group < groups && excess > 0; ++group) {
      if (eligible[group] && offsets[group + 1] - offsets[group] == rows) {
        eligible[group] = 0;
        --excess;
      }
    }
  }
}
#endif

static long moe_packed_impl(
    const __bf16* x, const __bf16* w13, const __bf16* w2, const int32_t* ids,
    const float* weights, __bf16* output, float* gate_up, float* act,
    float* expert_output, const int64_t* order, int64_t* offsets,
    __bf16* packed_x, const rvv_codec_matrix* encoded_down,
    const rvv_codec_matrix* encoded_gate,
    long m, long hidden, long intermediate, long topk,
    rvv_pacc_w13_fn pacc_w13, rvv_pacc_experts_fn pacc_experts, void* pacc_device,
    long min_w2_rows, long* w2_groups, bool output_grouped,
    rvv_pacc_exact_w13_fn exact_w13, const rvv_pacc_w13_bounds* bounds,
    rvv_pacc_retained_experts_fn retained, const uint8_t* device_experts,
    float* device_output) {
  const long assignments = m * topk;
  const long tile = (long)__riscv_vsetvlmax_e16m2();
  const long gate_blocks = (2 * intermediate + tile - 1) / tile;
  const long down_blocks = (hidden + tile - 1) / tile;
  long groups = 0;
  for (long i = 0; i < assignments;) {
    offsets[groups++] = i;
    const int32_t expert = ids[order[i++]];
    while (i < assignments && ids[order[i]] == expert) ++i;
  }
  offsets[groups] = assignments;
  const long lanes = 2 * tile;
  const long act_steps = intermediate / lanes;
  const __bf16* gate_input = packed_x == NULL ? x : packed_x;
  const bool long_prefill = m >= 512 || retained;
#if defined(RVV_TARGET_EVB2)
  // Reuse widened W2 tiles as soon as Qwen leaves the fused CPU batch path.
  const bool medium_prefill =
      m > RVV_SMALL_BATCH_LIMIT && hidden == 2048 && topk == 8;
#else
  const bool medium_prefill = false;
#endif
  const bool widen_down =
      (long_prefill || medium_prefill) && tile == 16 && intermediate == 512 &&
      packed_x != NULL;
  long pacc_groups = 0;
  bool pacc_input_ready = false;
#if defined(RVV_TARGET_EVB2)
  const bool expert_jobs = widen_down && hidden == 2048 && topk == 8 && groups > 0;
  uint8_t eligible[groups > 0 ? groups : 1];
  long guard_groups = 0;
  const bool early = (m >= 385 && m < 512) ||
                     (w2 && exact_w13 && m >= 512 && m <= 1024);
  const bool can_mix = long_prefill && m <= 4096 && pacc_experts != NULL &&
                       min_w2_rows > 0 && output_grouped && exact_w13 != NULL && bounds != NULL;
  long regular_rows = 0;
  if (can_mix) {
    for (long group = 0; group < groups; ++group) {
      const long rows = offsets[group + 1] - offsets[group];
      if (rows >= RVV_PACC_MIN_EXPERT_ROWS) regular_rows += rows;
    }
  }
  // Give eligible CPU experts device time after the regular W13/W2 requests
  // in batches with remaining P870 work. Limit the extra launches near balance.
  const bool mixed = can_mix && regular_rows * 4 < assignments * 3;
  const long small_limit = regular_rows * 3 > assignments * 2 ? 8 : 0;

  if ((early || mixed) && expert_jobs && exact_w13 != NULL && bounds != NULL) {
    // With a dedicated submission team even a half tile can overlap
    // the CPU experts. Keep the exponent check for every extra group.
    const long mixed_minimum = m <= 1024 ? 32 : (m <= 1152 ? 48 : 64);
    const long minimum = mixed ? mixed_minimum : 32;
    const long maximum = mixed ? RVV_PACC_MIN_EXPERT_ROWS - 1 : assignments;
    guard_groups = rvv_prepare_exact_w13(x, packed_x, ids, order, offsets, groups,
                                         m, minimum, maximum, bounds, eligible,
                                         &pacc_input_ready);
    if (mixed && small_limit > 0 && guard_groups > small_limit) {
      limit_small_offload(eligible, offsets, groups, minimum, guard_groups - small_limit);
    }
  }
  const bool early_offload = early && guard_groups > 0;
  const bool small_offload = mixed && guard_groups > 0;
  // Real Qwen3.6 prefill routes can send all 1024 tokens to one expert.
  // Bound each job so several cores can work on that expert, while each
  // job keeps its own gate/up, SwiGLU and down intermediates together.
  const bool split_jobs = expert_jobs && (long_prefill || early_offload);
  const bool offload = early_offload || (split_jobs && (pacc_experts || retained));
  // Grouped CPU and PACC writers share the same output layout. Use the CPU
  // route if the inverse permutation cannot be allocated.
  int64_t* inverse = offload && output_grouped
      ? malloc((size_t)assignments * sizeof(*inverse)) : NULL;
  const bool grouped = inverse != NULL;
  if (retained && !grouped) return -1;
  const bool overlap = offload && (!output_grouped || grouped);
  if (grouped) {
    for (long item = 0; item < assignments; ++item) inverse[order[item]] = item;
  }
  uint8_t selected[groups > 0 ? groups : 1];
  if (split_jobs && (pacc_w13 != NULL || overlap)) {
    memset(selected, 0, sizeof(selected));
    if (!pacc_input_ready) {
#pragma omp parallel for schedule(static)
      for (long row = 0; row < m; ++row) {
        pack_moe_input_row(x + row * hidden, packed_x + row * hidden, hidden, tile);
      }
      pacc_input_ready = true;
    }
    if (!overlap) {
      pacc_groups = pacc_w13(pacc_device, (const uint16_t*)packed_x,
                            (const uint16_t*)w13, ids, order, offsets, groups,
                            gate_up, selected);
    }
  }
  // With vector SwiGLU the host can process more small experts while
  // the device runs. Bound the tail of the CPU queue for short prefills.
#if defined(RVV_USE_SKL_SWIGLU)
  const bool short_mixed = m > 512 && m <= 1024 && (can_mix || early_offload);
#else
  const bool short_mixed = false;
#endif
  const long job_rows = short_mixed ? 48 : 64;
  const long job_capacity =
      split_jobs ? groups + assignments / job_rows : 1;
  ExpertJob jobs[job_capacity];
  long job_count = 0;
  if (split_jobs) {
    for (long group = 0; group < groups; ++group) {
      const long first = offsets[group], last = offsets[group + 1];
      const bool try_pacc = retained
          ? device_experts[ids[order[first]]] != 0
          : ((early_offload || small_offload) && eligible[group]) ||
            (!early_offload && last - first >= RVV_PACC_MIN_EXPERT_ROWS);
      const long rows = last - first;
      if (overlap && !try_pacc && rows > job_rows && rows <= job_rows * 5 / 4) {
        const long middle = first + balanced_expert_split(rows);
        jobs[job_count++] = (ExpertJob){first, middle, rows, group, false};
        jobs[job_count++] = (ExpertJob){middle, last, rows, group, false};
        continue;
      }
      for (long begin = first; begin < last; begin += job_rows) {
        const long end = last - begin < job_rows
                             ? last
                             : begin + job_rows;
        jobs[job_count++] = (ExpertJob){begin, end, last - first, group, try_pacc};
      }
    }
    // Dispatch longer jobs first to reduce the tail at the team barrier.
    qsort(jobs, job_count, sizeof(*jobs), compare_expert_jobs);
  }
  atomic_long next_cpu_job = 0;
  const rvv_pacc_expert_batch batch = {
      .packed_x = (const uint16_t*)packed_x,
      .packed_w13 = (const uint16_t*)w13,
      .ids = ids,
      .order = order,
      .offsets = offsets,
      .groups = groups,
      .gate_up = gate_up,
      .selected = selected,
      .down = encoded_down,
      .expert_output = device_output ? device_output : expert_output,
      .swiglu = swiglu_expert_unpermuted,
      .min_w2_rows = min_w2_rows,
      .w2_groups = w2_groups,
  };
  ExactW13Completion exact_completion = {&batch, act, grouped, w2};
#else
  const bool grouped = false;
  int64_t* inverse = NULL;
  (void)encoded_gate;
  (void)output_grouped;
  (void)pacc_w13;
  (void)pacc_experts;
  (void)pacc_device;
  (void)min_w2_rows;
  (void)w2_groups;
  (void)exact_w13;
  (void)bounds;
  (void)device_experts;
  (void)device_output;
#endif

#pragma omp parallel
  {
    // Place activations in the same K-lane order as the packed weights.
    if (packed_x != NULL && !pacc_input_ready) {
#pragma omp for schedule(static)
      for (long row = 0; row < m; ++row) {
        pack_moe_input_row(x + row * hidden, packed_x + row * hidden, hidden, tile);
      }
    }
#if defined(RVV_TARGET_EVB2)
    if (overlap) {
      // Leave the master and helpers free for PACC input preparation
      // and the SwiGLU/W2 jobs that become ready. Those workers
      // can run tasks at the barrier while the others compute small experts.
      const int reserved = (device_output || early_offload || can_mix || m >= 1024) &&
          omp_get_num_threads() >= 16 ? (short_mixed ? 3 : 5) : 0;
      if (reserved && omp_get_thread_num() >= reserved) {
        for (long work = atomic_fetch_add_explicit(&next_cpu_job, 1, memory_order_relaxed);
             work < job_count;
             work = atomic_fetch_add_explicit(&next_cpu_job, 1, memory_order_relaxed)) {
          const ExpertJob* job = &jobs[work];
          if (job->try_pacc && !device_output) continue;
          run_expert_job(job, false, gate_input, w13, w2, ids, gate_up, act,
                         expert_output, order, encoded_down, encoded_gate, grouped);
        }
      }
#pragma omp master
      {
        if (reserved) {
          pacc_groups = offload_experts(pacc_device, &batch, pacc_experts, exact_w13,
                                        early_offload, small_offload, eligible, &exact_completion,
                                        retained, device_experts);
        }
        // Once PACC finishes, its workers can help with remaining CPU jobs.
        for (long i = 0;; ++i) {
          const long work = reserved
              ? atomic_fetch_add_explicit(&next_cpu_job, 1, memory_order_relaxed) : i;
          if (work >= job_count) break;
          const ExpertJob job = jobs[work];
          if (job.try_pacc && !device_output) continue;
#pragma omp task firstprivate(job)
          {
            run_expert_job(&job, false, gate_input, w13, w2, ids, gate_up, act,
                           expert_output, order, encoded_down, encoded_gate, grouped);
          }
        }
        if (!reserved) {
          pacc_groups = offload_experts(pacc_device, &batch, pacc_experts, exact_w13,
                                        early_offload, small_offload, eligible, &exact_completion,
                                        retained, device_experts);
        }
        for (long work = 0; !device_output && work < job_count; ++work) {
          const ExpertJob job = jobs[work];
          if (!job.try_pacc || selected[job.group] == RVV_PACC_EXPERT_W2) continue;
          const bool gate_ready = selected[job.group] == RVV_PACC_EXPERT_W13;
#pragma omp task firstprivate(job, gate_ready)
          {
            run_expert_job(&job, gate_ready, gate_input, w13, w2, ids, gate_up, act,
                           expert_output, order, encoded_down, encoded_gate, grouped);
          }
        }
      }
#pragma omp barrier
    } else if (job_count) {
      // Keep the activation rows for an expert on one worker through both
      // projections. Each job writes only its own route assignments.
#pragma omp for schedule(dynamic, 1)
      for (long work = 0; work < job_count; ++work) {
        const ExpertJob* job = &jobs[work];
        const bool gate_ready = pacc_groups > 0 && selected[job->group];
        run_expert_job(job, gate_ready, gate_input, w13, w2, ids, gate_up, act,
                       expert_output, order, encoded_down, encoded_gate, false);
      }
    } else
#endif
    {
#pragma omp for collapse(2) schedule(dynamic, 4)
      for (long group = 0; group < groups; ++group) {
        for (long blk = 0; blk < gate_blocks; ++blk) {
          const long begin = offsets[group], end = offsets[group + 1];
          const long expert = ids[order[begin]];
          const __bf16* weight =
              w13 + (expert * gate_blocks + blk) * hidden * tile;
          project_gate_tile(gate_input, weight, gate_up, order, begin, end,
                            topk, hidden, intermediate, blk * tile, tile,
                            packed_x != NULL);
        }
      }

#pragma omp for schedule(static)
      for (long row = 0; row < assignments; ++row) {
        swiglu_row(gate_up + row * 2 * intermediate, act + row * intermediate,
                   intermediate, lanes, act_steps, packed_x != NULL);
      }

#pragma omp for collapse(2) schedule(dynamic, 4)
      for (long group = 0; group < groups; ++group) {
        for (long blk = 0; blk < down_blocks; ++blk) {
          const long begin = offsets[group], end = offsets[group + 1];
          const long expert = ids[order[begin]];
          project_down_tile(act, w2, expert_output, order, encoded_down,
                            expert * down_blocks + blk, begin, end,
                            intermediate, hidden, blk * tile, tile,
                            widen_down, packed_x != NULL, false);
        }
      }
    }

    const long panel = 256;
#pragma omp for collapse(2) schedule(static)
    for (long row = 0; row < (output ? m : 0); ++row) {
      for (long col = 0; col < hidden; col += panel) {
        const long first = row * topk;
        const long end = hidden - col < panel ? hidden : col + panel;
        const float* source[topk];
        for (long j = 0; j < topk; ++j) {
          const long route = first + j;
          const long index = grouped ? inverse[route] : route;
          source[j] = expert_output + index * hidden;
        }
        for (long i = col, vl; i < end; i += vl) {
          vl = __riscv_vsetvl_e32m4(end - i);
          vfloat32m4_t sum = __riscv_vfmv_v_f_f32m4(0.0f, vl);
          for (long j = 0; j < topk; ++j) {
            const vfloat32m4_t value =
                __riscv_vle32_v_f32m4(source[j] + i, vl);
            sum = __riscv_vfmacc_vf_f32m4(sum, weights[first + j], value, vl);
          }
          __riscv_vse16_v_bf16m2(output + row * hidden + i,
                                 __riscv_vfncvtbf16_f_f_w_bf16m2(sum, vl), vl);
        }
      }
    }
  }
  free(inverse);
  return pacc_groups;
}

static long moe_packed(
    const __bf16* x, const __bf16* w13, const __bf16* w2, const int32_t* ids,
    const float* weights, __bf16* output, float* gate_up, float* act,
    float* expert_output, const int64_t* order, int64_t* offsets,
    __bf16* packed_x, const rvv_codec_matrix* encoded_down,
    const rvv_codec_matrix* encoded_gate,
    long m, long hidden, long intermediate, long topk,
    rvv_pacc_w13_fn pacc_w13, rvv_pacc_experts_fn pacc_experts, void* pacc_device,
    long min_w2_rows, long* w2_groups, bool output_grouped,
    rvv_pacc_exact_w13_fn exact_w13, const rvv_pacc_w13_bounds* bounds) {
  return moe_packed_impl(x, w13, w2, ids, weights, output, gate_up, act, expert_output,
                         order, offsets, packed_x, encoded_down, encoded_gate, m, hidden,
                         intermediate, topk, pacc_w13, pacc_experts, pacc_device,
                         min_w2_rows, w2_groups, output_grouped, exact_w13, bounds,
                         NULL, NULL, NULL);
}

void rvv_moe_packed_bf16(
    const __bf16* x, const __bf16* w13, const __bf16* w2, const int32_t* ids,
    const float* weights, __bf16* output, float* gate_up, float* act,
    float* expert_output, const int64_t* order, int64_t* offsets, long m,
    long hidden, long intermediate, long topk) {
  moe_packed(x, w13, w2, ids, weights, output, gate_up, act, expert_output,
             order, offsets, NULL, NULL, NULL, m, hidden, intermediate, topk,
             NULL, NULL, NULL, 0, NULL, false, NULL, NULL);
}

void rvv_moe_packed_activations_bf16(
    const __bf16* x, const __bf16* w13, const __bf16* w2, const int32_t* ids,
    const float* weights, __bf16* output, float* gate_up, float* act,
    float* expert_output, const int64_t* order, int64_t* offsets,
    __bf16* packed_x, long m, long hidden, long intermediate, long topk) {
  moe_packed(x, w13, w2, ids, weights, output, gate_up, act, expert_output,
             order, offsets, packed_x, NULL, NULL, m, hidden, intermediate, topk,
             NULL, NULL, NULL, 0, NULL, false, NULL, NULL);
}

#if defined(__riscv_zvbb)
void rvv_moe_packed_down_codec_bf16(
    const __bf16* x, const __bf16* w13, const rvv_codec_matrix* down,
    const int32_t* ids, const float* weights, __bf16* output, float* gate_up,
    float* act, float* expert_output, const int64_t* order, int64_t* offsets,
    __bf16* packed_x, long m, long hidden, long intermediate, long topk) {
  moe_packed(x, w13, NULL, ids, weights, output, gate_up, act, expert_output,
             order, offsets, packed_x, down, NULL, m, hidden, intermediate, topk,
             NULL, NULL, NULL, 0, NULL, false, NULL, NULL);
}

long rvv_moe_packed_down_codec_pacc_bf16(
    const __bf16* x, const __bf16* w13, const rvv_codec_matrix* down,
    const int32_t* ids, const float* weights, __bf16* output, float* gate_up,
    float* act, float* expert_output, const int64_t* order, int64_t* offsets,
    __bf16* packed_x, long m, long hidden, long intermediate, long topk,
    rvv_pacc_w13_fn pacc_w13, void* pacc_device) {
  return moe_packed(x, w13, NULL, ids, weights, output, gate_up, act,
                    expert_output, order, offsets, packed_x, down, NULL, m, hidden,
                    intermediate, topk, pacc_w13, NULL, pacc_device, 0, NULL,
                    false, NULL, NULL);
}

#if defined(RVV_TARGET_EVB2)
long rvv_moe_packed_down_codec_pacc_exact_w13_bf16(
    const __bf16* x, const __bf16* w13, const rvv_codec_matrix* down,
    const int32_t* ids, const float* weights, __bf16* output, float* gate_up,
    float* act, float* expert_output, const int64_t* order, int64_t* offsets,
    __bf16* packed_x, long m, long hidden, long intermediate, long topk,
    rvv_pacc_exact_w13_fn pacc_w13, void* pacc_device,
    const rvv_pacc_w13_bounds* bounds) {
  return moe_packed(x, w13, NULL, ids, weights, output, gate_up, act,
                    expert_output, order, offsets, packed_x, down, NULL, m, hidden,
                    intermediate, topk, NULL, NULL, pacc_device, 0, NULL, false,
                    pacc_w13, bounds);
}

// Uncompressed down weights stay on the host. The same exponent guard
// used for medium batches decides which W13 groups can move to XSfmm.
long rvv_moe_packed_raw_pacc_exact_w13_bf16(
    const __bf16* x, const __bf16* w13, const __bf16* down,
    const int32_t* ids, const float* weights, __bf16* output, float* gate_up,
    float* act, float* expert_output, const int64_t* order, int64_t* offsets,
    __bf16* packed_x, long m, long hidden, long intermediate, long topk,
    rvv_pacc_exact_w13_fn pacc_w13, void* pacc_device,
    const rvv_pacc_w13_bounds* bounds) {
  return moe_packed(x, w13, down, ids, weights, output, gate_up, act,
                    expert_output, order, offsets, packed_x, NULL, NULL, m, hidden,
                    intermediate, topk, NULL, NULL, pacc_device, 0, NULL, false,
                    pacc_w13, bounds);
}
#endif

long rvv_moe_packed_down_codec_pacc_experts_bf16(
    const __bf16* x, const __bf16* w13, const rvv_codec_matrix* down,
    const int32_t* ids, const float* weights, __bf16* output, float* gate_up,
    float* act, float* expert_output, const int64_t* order, int64_t* offsets,
    __bf16* packed_x, long m, long hidden, long intermediate, long topk,
    rvv_pacc_experts_fn pacc_experts, void* pacc_device, long min_w2_rows,
    long* w2_groups) {
  *w2_groups = 0;
  return moe_packed(x, w13, NULL, ids, weights, output, gate_up, act,
                    expert_output, order, offsets, packed_x, down, NULL, m, hidden,
                    intermediate, topk, NULL, pacc_experts, pacc_device,
                    min_w2_rows, w2_groups, false, NULL, NULL);
}

long rvv_moe_packed_down_codec_pacc_grouped_experts_bf16(
    const __bf16* x, const __bf16* w13, const rvv_codec_matrix* down,
    const int32_t* ids, const float* weights, __bf16* output, float* gate_up,
    float* act, float* expert_output, const int64_t* order, int64_t* offsets,
    __bf16* packed_x, long m, long hidden, long intermediate, long topk,
    rvv_pacc_experts_fn pacc_experts, void* pacc_device, long min_w2_rows,
    long* w2_groups) {
  *w2_groups = 0;
  return moe_packed(x, w13, NULL, ids, weights, output, gate_up, act,
                    expert_output, order, offsets, packed_x, down, NULL, m, hidden,
                    intermediate, topk, NULL, pacc_experts, pacc_device,
                    min_w2_rows, w2_groups, true, NULL, NULL);
}

long rvv_moe_packed_tile_codec_pacc_grouped_experts_bf16(
    const __bf16* x, const __bf16* w13, const rvv_expert_tile_codec* matrices,
    const int32_t* ids, const float* weights, __bf16* output, float* gate_up,
    float* act, float* expert_output, const int64_t* order, int64_t* offsets,
    __bf16* packed_x, long m, long hidden, long intermediate, long topk,
    rvv_pacc_experts_fn pacc_experts, void* pacc_device, long min_w2_rows,
    long* w2_groups) {
  const rvv_codec_matrix* gate = &matrices->compact.packed_gate;
  *w2_groups = 0;
  return moe_packed(x, w13, NULL, ids, weights, output, gate_up, act,
                    expert_output, order, offsets, packed_x, &matrices->packed_down,
                    gate->headers ? gate : NULL, m, hidden, intermediate, topk,
                    NULL, pacc_experts, pacc_device, min_w2_rows, w2_groups, true,
                    NULL, NULL);
}
#if defined(RVV_TARGET_EVB2)
long rvv_moe_packed_tile_codec_pacc_mixed_experts_bf16(
    const __bf16* x, const __bf16* w13, const rvv_expert_tile_codec* matrices,
    const int32_t* ids, const float* weights, __bf16* output, float* gate_up,
    float* act, float* expert_output, const int64_t* order, int64_t* offsets,
    __bf16* packed_x, long m, long hidden, long intermediate, long topk,
    rvv_pacc_experts_fn regular, rvv_pacc_exact_w13_fn exact, void* device,
    long min_w2_rows, long* w2_groups, const rvv_pacc_w13_bounds* bounds) {
  *w2_groups = 0;
  const rvv_codec_matrix* gate = &matrices->compact.packed_gate;
  return moe_packed(x, w13, NULL, ids, weights, output, gate_up, act,
                    expert_output, order, offsets, packed_x, &matrices->packed_down,
                    gate->headers ? gate : NULL, m, hidden, intermediate, topk,
                    NULL, regular, device, min_w2_rows, w2_groups, true,
                    exact, bounds);
}
#endif
#endif

#if defined(RVV_TARGET_EVB2)
long rvv_moe_packed_retained_bf16(
    const __bf16* x, const __bf16* w13, const rvv_expert_tile_codec* matrices,
    const int32_t* ids, const float* weights, __bf16* output, float* gate_up,
    float* act, float* expert_output, const int64_t* order, int64_t* offsets,
    __bf16* packed_x, long m, long hidden, long intermediate, long topk,
    rvv_pacc_retained_experts_fn retained, void* device, const uint8_t* device_experts,
    long* w2_groups) {
  *w2_groups = 0;
  if (m < 1 || m > 8 || hidden != 2048 || intermediate != 512 || topk != 8 ||
      !retained || !device_experts || !device || !packed_x || !matrices ||
      __riscv_vsetvlmax_e16m2() != 16) return -1;

  // CPU experts use the prefill reduction order even in this compact batch.
  const rvv_codec_matrix* gate = &matrices->compact.packed_gate;
  return moe_packed_impl(x, w13, NULL, ids, weights, output, gate_up, act,
                         expert_output, order, offsets, packed_x, &matrices->packed_down,
                         gate->headers ? gate : NULL, m, hidden, intermediate, topk,
                         NULL, NULL, device, 1, w2_groups, true, NULL, NULL,
                         retained, device_experts, NULL);
}

long rvv_moe_packed_retained_bounds_bf16(
    const __bf16* x, const __bf16* w13, const rvv_expert_tile_codec* matrices,
    const int32_t* ids, const float* weights, __bf16* lower, float* gate_up,
    float* act, float* expert_output, const int64_t* order, int64_t* offsets,
    __bf16* packed_x, long m, long hidden, long intermediate, long topk,
    rvv_pacc_retained_experts_fn retained, void* device, __bf16* upper,
    float* device_output, long* w2_groups) {
  *w2_groups = 0;
  if (m < 1 || m > 8 || hidden != 2048 || intermediate != 512 || topk != 8 ||
      !retained || !device || !packed_x || !matrices || !device_output ||
      __riscv_vsetvlmax_e16m2() != 16 || fegetround() != FE_TONEAREST) return -1;

  const long assignments = m * topk;
  int inverse[8 * 8];
  for (int i = 0; i < assignments; ++i) {
    if (!isfinite(weights[i]) || weights[i] < 0.f) return -1;
    inverse[order[i]] = i;
  }
  uint8_t device_experts[256];
  memset(device_experts, 1, sizeof(device_experts));
  const rvv_codec_matrix* gate = &matrices->compact.packed_gate;
  const long groups = moe_packed_impl(
      x, w13, NULL, ids, weights, NULL, gate_up, act, expert_output, order,
      offsets, packed_x, &matrices->packed_down, gate->headers ? gate : NULL,
      m, hidden, intermediate, topk, NULL, NULL, device, 1, w2_groups,
      true, NULL, NULL, retained, device_experts, device_output);
  if (groups <= 0 || groups > assignments || *w2_groups != groups ||
      offsets[groups] != assignments) return -1;

  // Both hardware paths use the same top-k weights and ordering. The
  // nonnegative weights make the fused multiply-add and rounding monotone.
  int valid = 1;
#pragma omp parallel for collapse(2) schedule(static) reduction(& : valid)
  for (long row = 0; row < m; ++row) {
    for (long col = 0; col < hidden; col += 256) {
      for (long i = col, vl; i < col + 256; i += vl) {
        vl = __riscv_vsetvl_e32m4(col + 256 - i);
        vfloat32m4_t lo = __riscv_vfmv_v_f_f32m4(0.f, vl);
        vfloat32m4_t hi = lo;
        for (long j = 0; j < topk; ++j) {
          const long route = row * topk + j;
          const long offset = inverse[route] * hidden + i;
          vfloat32m4_t a = __riscv_vle32_v_f32m4(expert_output + offset, vl);
          vfloat32m4_t b = __riscv_vle32_v_f32m4(device_output + offset, vl);
          const vfloat32m4_t small = __riscv_vfmin_vv_f32m4(a, b, vl);
          const vfloat32m4_t large = __riscv_vfmax_vv_f32m4(a, b, vl);
          lo = __riscv_vfmacc_vf_f32m4(lo, weights[route], small, vl);
          hi = __riscv_vfmacc_vf_f32m4(hi, weights[route], large, vl);
          a = __riscv_vfabs_v_f32m4(a, vl);
          b = __riscv_vfabs_v_f32m4(b, vl);
          const vbool8_t finite_a = __riscv_vmfle_vf_f32m4_b8(a, FLT_MAX, vl);
          const vbool8_t finite_b = __riscv_vmfle_vf_f32m4_b8(b, FLT_MAX, vl);
          valid &= (__riscv_vcpop_m_b8(
              __riscv_vmand_mm_b8(finite_a, finite_b, vl), vl) == vl);
        }
        const long offset = row * hidden + i;
        __riscv_vse16_v_bf16m2(lower + offset,
                               __riscv_vfncvtbf16_f_f_w_bf16m2(lo, vl), vl);
        __riscv_vse16_v_bf16m2(upper + offset,
                               __riscv_vfncvtbf16_f_f_w_bf16m2(hi, vl), vl);
      }
    }
  }
  return valid ? groups : -1;
}
#endif
