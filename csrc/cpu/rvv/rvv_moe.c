// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

#include <math.h>
#include <stddef.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdlib.h>

#include <omp.h>
#include <riscv_vector.h>

#include "rvv_linear_kernels.h"
#include "rvv_moe_kernels.h"
#include "rvv_moe_packed_kernels.h"
#include "rvv_pacc_moe.h"

static inline float dot_bf16(const __bf16* x, const __bf16* w, long k,
                             size_t vl) {
  vfloat32m4_t s0 = __riscv_vfmv_v_f_f32m4(0.0f, vl);
  vfloat32m4_t s1 = s0;
  long i = 0;
  for (; i + 2 * (long)vl <= k; i += 2 * vl) {
    const vbfloat16m2_t a0 = __riscv_vle16_v_bf16m2(x + i, vl);
    const vbfloat16m2_t b0 = __riscv_vle16_v_bf16m2(w + i, vl);
    s0 = __riscv_vfwmaccbf16_vv_f32m4(s0, a0, b0, vl);
    const vbfloat16m2_t a1 = __riscv_vle16_v_bf16m2(x + i + vl, vl);
    const vbfloat16m2_t b1 = __riscv_vle16_v_bf16m2(w + i + vl, vl);
    s1 = __riscv_vfwmaccbf16_vv_f32m4(s1, a1, b1, vl);
  }
  const vfloat32m1_t zero = __riscv_vfmv_v_f_f32m1(0.0f, 1);
  const vfloat32m4_t sum = __riscv_vfadd_vv_f32m4(s0, s1, vl);
  float result = __riscv_vfmv_f_s_f32m1_f32(
      __riscv_vfredusum_vs_f32m4_f32m1(sum, zero, vl));
  for (; i < k; ++i) {
    result += (float)x[i] * (float)w[i];
  }
  return result;
}

static inline float dot_mixed(const float* x, const __bf16* w, long k,
                              size_t vl) {
  vfloat32m4_t s0 = __riscv_vfmv_v_f_f32m4(0.0f, vl);
  vfloat32m4_t s1 = s0;
  long i = 0;
  for (; i + 2 * (long)vl <= k; i += 2 * vl) {
    const vfloat32m4_t a0 = __riscv_vle32_v_f32m4(x + i, vl);
    const vfloat32m4_t b0 = __riscv_vfwcvtbf16_f_f_v_f32m4(
        __riscv_vle16_v_bf16m2(w + i, vl), vl);
    s0 = __riscv_vfmacc_vv_f32m4(s0, a0, b0, vl);
    const vfloat32m4_t a1 = __riscv_vle32_v_f32m4(x + i + vl, vl);
    const vfloat32m4_t b1 = __riscv_vfwcvtbf16_f_f_v_f32m4(
        __riscv_vle16_v_bf16m2(w + i + vl, vl), vl);
    s1 = __riscv_vfmacc_vv_f32m4(s1, a1, b1, vl);
  }
  const vfloat32m1_t zero = __riscv_vfmv_v_f_f32m1(0.0f, 1);
  const vfloat32m4_t sum = __riscv_vfadd_vv_f32m4(s0, s1, vl);
  float result = __riscv_vfmv_f_s_f32m1_f32(
      __riscv_vfredusum_vs_f32m4_f32m1(sum, zero, vl));
  for (; i < k; ++i) {
    result += x[i] * (float)w[i];
  }
  return result;
}

static inline void dot_bf16_pair(const __bf16* x0, const __bf16* x1,
                                 const __bf16* w, long k, size_t vl,
                                 float* y0, float* y1) {
  vfloat32m4_t s00 = __riscv_vfmv_v_f_f32m4(0.0f, vl);
  vfloat32m4_t s01 = s00, s10 = s00, s11 = s00;
  long i = 0;
  // Use the same alternating accumulators as dot_bf16 for each row.
  for (; i + 2 * (long)vl <= k; i += 2 * vl) {
    const vbfloat16m2_t w0 = __riscv_vle16_v_bf16m2(w + i, vl);
    s00 = __riscv_vfwmaccbf16_vv_f32m4(
        s00, __riscv_vle16_v_bf16m2(x0 + i, vl), w0, vl);
    s10 = __riscv_vfwmaccbf16_vv_f32m4(
        s10, __riscv_vle16_v_bf16m2(x1 + i, vl), w0, vl);
    const vbfloat16m2_t w1 = __riscv_vle16_v_bf16m2(w + i + vl, vl);
    s01 = __riscv_vfwmaccbf16_vv_f32m4(
        s01, __riscv_vle16_v_bf16m2(x0 + i + vl, vl), w1, vl);
    s11 = __riscv_vfwmaccbf16_vv_f32m4(
        s11, __riscv_vle16_v_bf16m2(x1 + i + vl, vl), w1, vl);
  }
  const vfloat32m1_t zero = __riscv_vfmv_v_f_f32m1(0.0f, 1);
  const vfloat32m4_t s0 = __riscv_vfadd_vv_f32m4(s00, s01, vl);
  const vfloat32m4_t s1 = __riscv_vfadd_vv_f32m4(s10, s11, vl);
  float r0 = __riscv_vfmv_f_s_f32m1_f32(
      __riscv_vfredusum_vs_f32m4_f32m1(s0, zero, vl));
  float r1 = __riscv_vfmv_f_s_f32m1_f32(
      __riscv_vfredusum_vs_f32m4_f32m1(s1, zero, vl));
  for (; i < k; ++i) {
    const float weight = (float)w[i];
    r0 += (float)x0[i] * weight;
    r1 += (float)x1[i] * weight;
  }
  *y0 = r0;
  *y1 = r1;
}

static inline void dot_mixed_pair(const float* x0, const float* x1,
                                  const __bf16* w, long k, size_t vl,
                                  float* y0, float* y1) {
  vfloat32m4_t s00 = __riscv_vfmv_v_f_f32m4(0.0f, vl);
  vfloat32m4_t s01 = s00, s10 = s00, s11 = s00;
  long i = 0;
  for (; i + 2 * (long)vl <= k; i += 2 * vl) {
    const vfloat32m4_t w0 = __riscv_vfwcvtbf16_f_f_v_f32m4(
        __riscv_vle16_v_bf16m2(w + i, vl), vl);
    s00 = __riscv_vfmacc_vv_f32m4(
        s00, __riscv_vle32_v_f32m4(x0 + i, vl), w0, vl);
    s10 = __riscv_vfmacc_vv_f32m4(
        s10, __riscv_vle32_v_f32m4(x1 + i, vl), w0, vl);
    const vfloat32m4_t w1 = __riscv_vfwcvtbf16_f_f_v_f32m4(
        __riscv_vle16_v_bf16m2(w + i + vl, vl), vl);
    s01 = __riscv_vfmacc_vv_f32m4(
        s01, __riscv_vle32_v_f32m4(x0 + i + vl, vl), w1, vl);
    s11 = __riscv_vfmacc_vv_f32m4(
        s11, __riscv_vle32_v_f32m4(x1 + i + vl, vl), w1, vl);
  }
  const vfloat32m1_t zero = __riscv_vfmv_v_f_f32m1(0.0f, 1);
  const vfloat32m4_t s0 = __riscv_vfadd_vv_f32m4(s00, s01, vl);
  const vfloat32m4_t s1 = __riscv_vfadd_vv_f32m4(s10, s11, vl);
  float r0 = __riscv_vfmv_f_s_f32m1_f32(
      __riscv_vfredusum_vs_f32m4_f32m1(s0, zero, vl));
  float r1 = __riscv_vfmv_f_s_f32m1_f32(
      __riscv_vfredusum_vs_f32m4_f32m1(s1, zero, vl));
  for (; i < k; ++i) {
    const float weight = (float)w[i];
    r0 += x0[i] * weight;
    r1 += x1[i] * weight;
  }
  *y0 = r0;
  *y1 = r1;
}

static inline float swiglu(float gate, float up) {
  return (gate / (1.0f + expf(-gate))) * up;
}

typedef struct {
  const __bf16* values;
  const __bf16* scales;
} MoeSharedOutput;

static void merge_expert_output(const float* expert_output, const float* weights,
                               __bf16* output, long rows, long hidden, long topk,
                               const MoeSharedOutput* shared) {
  if (shared == NULL) {
#pragma omp for schedule(static)
    for (long i = 0; i < rows * hidden; ++i) {
      const long first = (i / hidden) * topk;
      const long channel = i % hidden;
      float sum = 0.0f;
      for (long j = first; j < first + topk; ++j) {
        sum += weights[j] * expert_output[j * hidden + channel];
      }
      output[i] = (__bf16)sum;
    }
    return;
  }
  const long lanes = (long)__riscv_vsetvlmax_e32m4();
#pragma omp for collapse(2) schedule(static) nowait
  for (long row = 0; row < rows; ++row) {
    for (long col = 0; col < hidden; col += lanes) {
      const size_t vl = hidden - col < lanes ? hidden - col : lanes;
      const long first = row * topk;
      vfloat32m4_t sum = __riscv_vfmv_v_f_f32m4(0.0f, vl);
      for (long j = first; j < first + topk; ++j) {
        const vfloat32m4_t value =
            __riscv_vle32_v_f32m4(expert_output + j * hidden + col, vl);
        sum = __riscv_vfmacc_vf_f32m4(sum, weights[j], value, vl);
      }
      const vbfloat16m2_t routed = __riscv_vfncvtbf16_f_f_w_bf16m2(sum, vl);
      const long pos = row * hidden + col;
      // Round routed and scaled shared contributions separately before adding.
      const vbfloat16m2_t values =
          __riscv_vle16_v_bf16m2(shared->values + pos, vl);
      const float scale = (float)shared->scales[row];
      const vfloat32m4_t scaled = __riscv_vfmul_vf_f32m4(
          __riscv_vfwcvtbf16_f_f_v_f32m4(values, vl), scale, vl);
      const vbfloat16m2_t rounded = __riscv_vfncvtbf16_f_f_w_bf16m2(scaled, vl);
      const vfloat32m4_t combined = __riscv_vfadd_vv_f32m4(
          __riscv_vfwcvtbf16_f_f_v_f32m4(routed, vl),
          __riscv_vfwcvtbf16_f_f_v_f32m4(rounded, vl), vl);
      const vbfloat16m2_t result = __riscv_vfncvtbf16_f_f_w_bf16m2(combined, vl);
      __riscv_vse16_v_bf16m2(output + pos, result, vl);
    }
  }
}

// Read only the routed experts from the checkpoint layout. Preserve the
// reference's FP32 SwiGLU, down projection, and top-k accumulation.
static void run_moe(const __bf16* x, const __bf16* w13, const __bf16* w2,
                    const int32_t* ids, const float* weights, __bf16* output,
                    float* act, float* expert_output, const int64_t* row_order,
                    const int64_t* offsets, long groups, long m, long hidden,
                    long intermediate, long topk, const MoeSharedOutput* shared) {
  omp_sched_t previous_schedule;
  int previous_chunk;
  omp_get_schedule(&previous_schedule, &previous_chunk);
  // Expert occupancies vary across a prefill. Balance contiguous output
  // channels across workers while keeping single-token streaming static.
  omp_set_schedule(offsets ? omp_sched_dynamic : omp_sched_static,
                   offsets ? 32 : 0);
#pragma omp parallel
  {
    const size_t vl = __riscv_vsetvlmax_e16m2();
#pragma omp for schedule(runtime)
    for (long i = 0; i < groups * intermediate; ++i) {
      const long group = i / intermediate;
      const long channel = i % intermediate;
      const long begin = offsets ? offsets[group] : group;
      const long end = offsets ? offsets[group + 1] : group + 1;
      const long expert = ids[row_order ? row_order[begin] : begin];
      const __bf16* gate_weight =
          w13 + (expert * 2 * intermediate + channel) * hidden;
      const __bf16* up_weight = gate_weight + intermediate * hidden;
      // Keep these two weight rows hot across all tokens for this expert.
      for (long row = begin; row < end; row += 2) {
        const long row0 = row_order ? row_order[row] : row;
        const __bf16* x0 = x + (row0 / topk) * hidden;
        if (row + 1 < end) {
          const long row1 = row_order[row + 1];
          const __bf16* x1 = x + (row1 / topk) * hidden;
          float gate0, gate1, up0, up1;
          dot_bf16_pair(x0, x1, gate_weight, hidden, vl, &gate0, &gate1);
          dot_bf16_pair(x0, x1, up_weight, hidden, vl, &up0, &up1);
          act[row0 * intermediate + channel] = swiglu(gate0, up0);
          act[row1 * intermediate + channel] = swiglu(gate1, up1);
        } else {
          const float gate = dot_bf16(x0, gate_weight, hidden, vl);
          const float up = dot_bf16(x0, up_weight, hidden, vl);
          act[row0 * intermediate + channel] = swiglu(gate, up);
        }
      }
    }

#pragma omp for schedule(runtime)
    for (long i = 0; i < groups * hidden; ++i) {
      const long group = i / hidden;
      const long channel = i % hidden;
      const long begin = offsets ? offsets[group] : group;
      const long end = offsets ? offsets[group + 1] : group + 1;
      const long expert = ids[row_order ? row_order[begin] : begin];
      const __bf16* weight =
          w2 + (expert * hidden + channel) * intermediate;
      for (long row = begin; row < end; row += 2) {
        const long row0 = row_order ? row_order[row] : row;
        const float* act0 = act + row0 * intermediate;
        float* out0 = expert_output + row0 * hidden + channel;
        if (row + 1 < end) {
          const long row1 = row_order[row + 1];
          dot_mixed_pair(act0, act + row1 * intermediate, weight, intermediate,
                         vl, out0, expert_output + row1 * hidden + channel);
        } else {
          *out0 = dot_mixed(act0, weight, intermediate, vl);
        }
      }
    }

    merge_expert_output(expert_output, weights, output, m, hidden, topk, shared);
  }
  omp_set_schedule(previous_schedule, previous_chunk);
}

enum { moe_hidden = 2048, moe_intermediate = 512, moe_experts = 256, moe_topk = 8 };

// These EVB2 decode batches already use parallel routing. Staging the W13
// rows and merging the shared expert in the same team pay off together.
static inline bool wide_moe_decode(long batch) {
#if defined(RVV_TARGET_EVB2)
  return batch >= 16 && batch <= 32;
#else
  return false;
#endif
}

#if defined(__riscv_zvbb)
static inline vbfloat16m4_t expand_codec_half(const uint8_t* source, uint8_t base) {
  const vuint8m1_t codes = __riscv_vle8_v_u8m1(source + 32, 16);
  const vuint8m1_t low = __riscv_vand_vx_u8m1(codes, 15, 16);
  const vuint8m1_t high = __riscv_vsrl_vx_u8m1(codes, 4, 16);
  const vuint8m2_t joined = __riscv_vset_v_u8m1_u8m2(
      __riscv_vlmul_ext_v_u8m1_u8m2(low), 1, high);
  return expand32(source, joined, base);
}

static __attribute__((noinline)) void unpack_codec_row(PackedRow row, long width,
                                                       __bf16* decoded) {
  const uint8_t* source = row.payload;
  for (long block = 0; block < width; block += RVV_CODEC_BLOCK) {
    const uint8_t base = row.headers[block / RVV_CODEC_BLOCK];
    if (base == RVV_CODEC_RAW) {
      memcpy(decoded + block, source, RVV_CODEC_RAW_BYTES);
      source += RVV_CODEC_RAW_BYTES;
    } else {
      const vbfloat16m4_t first = expand_codec_half(source, base);
      const vbfloat16m4_t second = expand_codec_half(source + 48, base);
      __riscv_vse16_v_bf16m4(decoded + block, first, 32);
      __riscv_vse16_v_bf16m4(decoded + block + 32, second, 32);
      source += RVV_CODEC_PACKED_BYTES;
    }
  }
}

static inline void codec_packed_down_tile(
    const float* act, const __bf16* weight, const rvv_codec_matrix* packed_down,
    float* expert_output, const int64_t* row_order, long begin, long end,
    long hidden, long intermediate, long index, long col) {
  enum { tile = 16 };
  const long count = end - begin;
  const long elements = intermediate * tile;
  if (packed_down && count >= 6) {
    float widened[elements];
    unpack_tile(packed_down, index, elements, widened, true);
    packed_tile(act, widened, expert_output, row_order, begin, end, 1,
                intermediate, hidden, col, tile, tile, PACKED_MOE_FP32_TILE,
                true);
  } else {
    __bf16 decoded[packed_down ? elements : 1];
    const __bf16* w = packed_bf16_tile(
        weight, packed_down, index, elements, decoded);
    packed_tile(act, w, expert_output, row_order, begin, end, 1,
                intermediate, hidden, col, tile, tile, PACKED_MOE_FP32_INPUT,
                true);
  }
}

#if defined(RVV_TARGET_EVB2)
typedef struct {
  const __bf16* packed_w2;
  const rvv_codec_matrix* encoded_w2;
  const int64_t* order;
  const int64_t* offsets;
  const int32_t* ids;
  const float* packed_gates;
  float* act;
  float* output;
  uint8_t* selected;
} FusedW2Completion;

static void fused_w13_ready(void* context, long group) {
  const FusedW2Completion* w2 = context;
  enum { tile = 16, hidden = 2048, intermediate = 512, lanes = 32,
         act_steps = intermediate / lanes, down_blocks = hidden / tile };
  const long begin = w2->offsets[group], end = w2->offsets[group + 1];
  const long first_tile = w2->ids[w2->order[begin]] * down_blocks;
#pragma omp task firstprivate(w2, begin, end, first_tile)
  {
#pragma omp taskloop grainsize(8)
    for (long i = begin; i < end; ++i) {
      const long r = w2->order[i];
      const float* gu = w2->packed_gates + r * 2 * intermediate;
      float* act = w2->act + r * intermediate;
      for (long c = 0; c < intermediate; ++c) {
        act[(c % lanes) * act_steps + c / lanes] = swiglu(gu[c], gu[c + intermediate]);
      }
    }
#pragma omp taskloop grainsize(8)
    for (long block = 0; block < down_blocks; ++block) {
      codec_packed_down_tile(w2->act, w2->packed_w2, w2->encoded_w2,
                             w2->output, w2->order, begin, end, hidden,
                             intermediate, first_tile + block, block * tile);
    }
  }
  // The first gate pass joins these tasks before the CPU merges the output.
  w2->selected[group] = RVV_PACC_EXPERT_W2;
}
#endif

static inline void codec_gate_channels(
    const __bf16* x, const rvv_expert_codec* codec, float* act,
    const int64_t* row_order, long begin, long end, long hidden,
    long intermediate, long topk, long expert_start, long col, long width,
    bool reuse, __bf16* gate_row, __bf16* up_row) {
  const long tile = 16;
  for (long channel = col; channel < col + width; ++channel) {
    const long index = expert_start + channel;
    const PackedRow g = rvv_codec_row(&codec->gate_up, index, hidden);
    const PackedRow u = rvv_codec_row(&codec->gate_up, index + intermediate,
                                     hidden);
    if (reuse) {
      unpack_codec_row(g, hidden, gate_row);
      unpack_codec_row(u, hidden, up_row);
    }
    for (long row = begin; row < end; row += 2) {
      const long r0 = row_order[row];
      const __bf16* x0 = x + (r0 / topk) * hidden;
      if (row + 1 < end) {
        const long r1 = row_order[row + 1];
        const __bf16* x1 = x + (r1 / topk) * hidden;
        float g0, g1, u0, u1;
        if (reuse) {
          dot_bf16_pair(x0, x1, gate_row, hidden, tile, &g0, &g1);
          dot_bf16_pair(x0, x1, up_row, hidden, tile, &u0, &u1);
        } else {
          dot_bf16_pair_12(x0, x1, g, hidden, &g0, &g1);
          dot_bf16_pair_12(x0, x1, u, hidden, &u0, &u1);
        }
        act[r0 * intermediate + channel] = swiglu(g0, u0);
        act[r1 * intermediate + channel] = swiglu(g1, u1);
      } else {
        const float gate = reuse ? dot_bf16(x0, gate_row, hidden, tile)
                                 : dot_bf16_12(x0, g, hidden);
        const float up = reuse ? dot_bf16(x0, up_row, hidden, tile)
                               : dot_bf16_12(x0, u, hidden);
        act[r0 * intermediate + channel] = swiglu(gate, up);
      }
    }
  }
}

// On EVB2, forcing this FP32 accumulation into the static worker produced
// intermittent W2 mismatches even with a single thread and identical W13.
static __attribute__((noinline)) void codec_down_channels(
    const float* act, const __bf16* w2, const rvv_expert_codec* codec,
    float* expert_output, const int64_t* row_order, long begin, long end,
    long hidden, long intermediate, long expert_start, long col,
    bool compressed_down, bool expand_down_rows, __bf16* down_row) {
  const long tile = 16;
  // Always stage paired rows on EVB2 to avoid intermittent compressed
  // FP32 dot errors. Staging single rows also reduces decode latency.
  const bool stage_down = compressed_down && expand_down_rows;
  const bool use_codec_dot = compressed_down && !stage_down;
  for (long channel = col; channel < col + tile; ++channel) {
    const long index = expert_start + channel;
    const PackedRow packed = compressed_down
        ? rvv_codec_row(&codec->down, index, intermediate)
        : (PackedRow){0};
    // Stage the BF16 row once and share it across all routed activations.
    // This keeps codec expansion outside the paired FP32 dot on EVB2.
    if (stage_down) unpack_codec_row(packed, intermediate, down_row);
    const __bf16* weight = use_codec_dot ? NULL
        : (stage_down ? down_row : w2 + index * intermediate);
    for (long row = begin; row < end; row += 2) {
      const long r0 = row_order[row];
      const float* a0 = act + r0 * intermediate;
      float* y0 = expert_output + r0 * hidden + channel;
      if (row + 1 < end) {
        const long r1 = row_order[row + 1];
        const float* a1 = act + r1 * intermediate;
        float* y1 = expert_output + r1 * hidden + channel;
        if (use_codec_dot) {
          dot_mixed_pair_12(a0, a1, packed, intermediate, y0, y1);
        } else {
          dot_mixed_pair(a0, a1, weight, intermediate, tile, y0, y1);
        }
      } else {
        *y0 = use_codec_dot ? dot_mixed_12(a0, packed, intermediate)
                             : dot_mixed(a0, weight, intermediate, tile);
      }
    }
  }
}

#if defined(RVV_TARGET_EVB2)
// For 2-4 tokens the routed weights use the row codec even for shared
// experts. Stripe each expert across the team to avoid both frequent
// dynamic claims and the imbalance of assigning whole experts to workers.
static void run_small_moe_codec(
    const __bf16* x, const __bf16* w2, const rvv_expert_codec* codec,
    const int32_t* ids, const float* weights, __bf16* output, float* act,
    float* expert_output, const int64_t* order, const int64_t* offsets,
    long groups, long m, const MoeSharedOutput* shared) {
  enum { tile = 16, down_tiles = moe_hidden / tile };
#pragma omp parallel
  {
    _Alignas(64) __bf16 gate[moe_hidden], up[moe_hidden], down[moe_intermediate];
    const long team = omp_get_num_threads(), worker = omp_get_thread_num();
    // On 31 workers, 512 output channels give 16 or 17 per worker.
    // Rotate the extra work so totals differ by at most one channel.
    const long up_base = moe_intermediate / team;
    const long up_extra = moe_intermediate % team;
    long up_slot = worker;
    for (long group = 0; group < groups; ++group) {
      const long begin = offsets[group], end = offsets[group + 1];
      const long expert = ids[order[begin]];
      const long count = up_base + (up_slot < up_extra);
      const long first =
          up_slot * up_base + (up_slot < up_extra ? up_slot : up_extra);
      codec_gate_channels(x, codec, act, order, begin, end, moe_hidden,
                          moe_intermediate, moe_topk,
                          expert * 2 * moe_intermediate, first, count,
                          end - begin >= 3, gate, up);
      up_slot -= up_extra;
      if (up_slot < 0) up_slot += team;
    }
#pragma omp barrier
    // Keep 16-channel W2 output tiles intact. On 31 workers each
    // contiguous range holds four or five tiles instead of four or eight.
    const long down_base = down_tiles / team, down_extra = down_tiles % team;
    long down_slot = worker;
    for (long group = 0; group < groups; ++group) {
      const long begin = offsets[group], end = offsets[group + 1];
      const long expert = ids[order[begin]];
      const long count = down_base + (down_slot < down_extra);
      const long first =
          down_slot * down_base + (down_slot < down_extra ? down_slot : down_extra);
      for (long t = first; t < first + count; ++t) {
        codec_down_channels(act, w2, codec, expert_output, order, begin, end,
                            moe_hidden, moe_intermediate, expert * moe_hidden,
                            t * tile, codec->down.headers != NULL, true, down);
      }
      down_slot -= down_extra;
      if (down_slot < 0) down_slot += team;
    }
#pragma omp barrier
    merge_expert_output(expert_output, weights, output, m, moe_hidden,
                        moe_topk, shared);
  }
}
#endif

static void run_moe_codec(
    const __bf16* x, const __bf16* w13, const __bf16* w2,
    const rvv_expert_codec* codec, const int32_t* ids, const float* weights,
    __bf16* output, float* act, float* expert_output, const int64_t* row_order,
    const int64_t* offsets, long groups, long m, long hidden, long intermediate,
    long topk, const rvv_expert_packed_codec* matrices,
    const rvv_codec_matrix* packed_gate, const rvv_codec_matrix* packed_down,
    rvv_pacc_moe_workspace* workspace, const MoeSharedOutput* shared) {
  const long tile = 16;
  const long up_blocks = intermediate / tile;
  const long down_blocks = hidden / tile;
#if defined(RVV_TARGET_EVB2)
  const bool expand_down_rows =
      hidden == moe_hidden && intermediate == moe_intermediate && topk == moe_topk;
  if (expand_down_rows && workspace == NULL && m >= 2 && m <= 4) {
    // The standalone paired API may include duplicate expert IDs.
    long g = 0;
    while (g < groups && offsets[g + 1] - offsets[g] <= m) ++g;
    if (g == groups) {
      run_small_moe_codec(x, w2, codec, ids, weights, output, act, expert_output,
                          row_order, offsets, groups, m, shared);
      return;
    }
  }
#else
  const bool expand_down_rows = false;
#endif
  const bool wide_decode = wide_moe_decode(m);
  const bool stage_gate_rows =
      expand_down_rows && (wide_decode || (m >= 3 && m <= 4));
  enum { packed_group_min = 3 };
  const long lanes = 2 * tile;
  const long act_steps = intermediate / lanes;
  const long gate_width = 2 * intermediate;
  float* packed_gates = NULL;
  __bf16* packed_x = NULL;
  // Late B64 decode sends 41-43% of its routes to 3-7 row groups (V122).
  // Reuse the prefill layout for those groups with row-specific tails.
  // V149 measured 31.8-33.4 GB of routed weights per late step on EVB2.
  // Unpack a compact gate/up tile once for the whole group to reduce reads.
  if (packed_down && packed_down->headers == NULL) packed_down = NULL;
  bool use_packed = m >= 32;
#if defined(RVV_TARGET_EVB2)
  // The compact tiles also pay off when a small Qwen batch shares an expert
  // across three or more requests.
  use_packed |= m >= 5 && m <= 16 && hidden == moe_hidden &&
                intermediate == moe_intermediate && topk == moe_topk &&
                packed_gate && packed_gate->headers && packed_down;
#endif
  if (use_packed && matrices && matrices->packed_gate_up &&
      (matrices->packed_down || packed_down)) {
    for (long group = 0; group < groups; ++group) {
      if (offsets[group + 1] - offsets[group] >= packed_group_min) {
        const size_t gate_count = (size_t)m * topk * gate_width;
        const size_t input_bytes = (size_t)m * hidden * sizeof(*packed_x);
        if (workspace != NULL) {
          packed_gates = workspace->gate_up;
          packed_x = workspace->packed_x;
        } else {
          packed_gates = malloc(gate_count * sizeof(*packed_gates) + input_bytes);
          if (packed_gates) packed_x = (__bf16*)(packed_gates + gate_count);
        }
        break;
      }
    }
  }
  // At B4 the full codec has lower latency on EVB2. Wider batches use
  // compressed rows when one unpack feeds the whole expert group.
  const long codec_group_limit = m <= 4 ? m : 2;
  const long tile_elements = hidden * tile;
  if (packed_x == NULL || (packed_gate && packed_gate->headers == NULL)) {
    packed_gate = NULL;
  }
  bool input_ready = false;
  long exact_groups = 0;
  uint8_t eligible[workspace ? groups : 1], selected[workspace ? groups : 1];
#if defined(RVV_TARGET_EVB2)
  if (workspace != NULL && packed_x != NULL) {
    exact_groups = rvv_prepare_exact_w13(x, packed_x, ids, row_order, offsets, groups,
                                           m, 48, m, workspace->bounds, eligible,
                                           &input_ready);
  }
#endif
  const bool use_exact = exact_groups > 0;
  long gate_chunk = 2, down_chunk = 2;
#if defined(RVV_TARGET_EVB2)
  // Claim more tiles per task in wide packed decode to reduce OpenMP
  // dispatch overhead. Smaller gate/up tasks balance heavily used experts.
  // At 32 distinct experts, 128 W2 tiles per expert leave enough work
  // for four-tile claims. Keep smaller or highly shared batches fine-grained.
  if (m >= 8 && m <= 32 && groups >= 32 && expand_down_rows && packed_down) {
    down_chunk = 4;
  }
  if (m >= 64 && hidden == moe_hidden && intermediate == moe_intermediate &&
      topk == moe_topk && packed_gate && packed_down) {
    gate_chunk = 4;
    down_chunk = 16;
  }
#endif
#if defined(RVV_TARGET_EVB2)
  FusedW2Completion completion = {
      .packed_w2 = matrices ? matrices->packed_down : NULL,
      .encoded_w2 = packed_down,
      .order = row_order,
      .offsets = offsets,
      .ids = ids,
      .packed_gates = packed_gates,
      .act = act,
      .output = expert_output,
      .selected = selected,
  };
#endif
#pragma omp parallel
  {
    _Alignas(64) __bf16 gate_row[stage_gate_rows ? hidden : 1];
    _Alignas(64) __bf16 up_row[stage_gate_rows ? hidden : 1];
    _Alignas(64) __bf16 down_row[expand_down_rows && codec->down.headers ? intermediate : 1];
    _Alignas(64) __bf16 weight_scratch[packed_gate ? tile_elements : 1];
    if (packed_x && !input_ready) {
#pragma omp for schedule(static)
      for (long row = 0; row < m; ++row) {
        pack_moe_input_row(x + row * hidden, packed_x + row * hidden, hidden, tile);
      }
    }
#if defined(RVV_TARGET_EVB2)
    if (use_exact) {
#pragma omp for schedule(static)
      for (long group = 0; group < groups; ++group) {
        selected[group] = RVV_PACC_EXPERT_CPU;
        if (!eligible[group]) continue;
        // Fault in the output pages before the accelerator uses them.
        for (long i = offsets[group]; i < offsets[group + 1]; ++i) {
          float* target = packed_gates + row_order[i] * gate_width;
          target[0] = target[gate_width - 1] = 0.0f;
        }
      }
#pragma omp master
      {
        const rvv_pacc_expert_batch batch = {
            .packed_x = (const uint16_t*)packed_x,
            .packed_w13 = (const uint16_t*)matrices->packed_gate_up,
            .ids = ids,
            .order = row_order,
            .offsets = offsets,
            .groups = groups,
            .gate_up = packed_gates,
            .selected = selected,
        };
        workspace->w13_groups = workspace->exact_w13(
            workspace->device, &batch, eligible, fused_w13_ready, &completion);
      }
    }
#endif
    // CPU W13 runs while the accelerator and ready W2 tasks are in flight.
    // Only experts that the device could not serve need a second gate pass.
    for (int pass = 0; pass <= use_exact; ++pass) {
      if (pass == 1 && workspace->w13_groups == exact_groups) break;
#pragma omp for schedule(dynamic, gate_chunk)
      for (long unit = 0; unit < groups * up_blocks; ++unit) {
        const long group = unit / up_blocks;
        if (use_exact && (eligible[group] != (pass == 1))) continue;
        if (pass == 1 && selected[group] == RVV_PACC_EXPERT_W2) continue;
        const long col = unit % up_blocks * tile;
        const long begin = offsets[group], end = offsets[group + 1];
        const long count = end - begin;
        const long expert = ids[row_order[begin]];
        const long expert_start = expert * gate_width;

        if (packed_x && count >= packed_group_min) {
          if (pass == 0 || !selected[group]) {
            const long gate_tile = (expert_start + col) / tile;
            const __bf16* g = packed_bf16_tile(
                matrices->packed_gate_up, packed_gate, gate_tile, tile_elements,
                weight_scratch);
            packed_tile(packed_x, g, packed_gates, row_order, begin, end, topk,
                        hidden, gate_width, col, tile, tile, PACKED_MOE_BF16, true);
            const __bf16* u = packed_bf16_tile(
                matrices->packed_gate_up, packed_gate, gate_tile + up_blocks,
                tile_elements, weight_scratch);
            packed_tile(packed_x, u, packed_gates, row_order, begin, end, topk,
                        hidden, gate_width, col + intermediate, tile, tile,
                        PACKED_MOE_BF16, true);
          }
          for (long row = begin; row < end; ++row) {
            const long r = row_order[row];
            const float* gu = packed_gates + r * gate_width;
            // The down projection reads these same rows in packed K order.
            for (long c = col; c < col + tile; ++c) {
              const long pos = (c % lanes) * act_steps + c / lanes;
              act[r * intermediate + pos] = swiglu(gu[c], gu[c + intermediate]);
            }
          }
          continue;
        }
        if (count <= codec_group_limit) {
          codec_gate_channels(x, codec, act, row_order, begin, end, hidden,
                              intermediate, topk, expert_start, col, tile,
                              stage_gate_rows && (wide_decode || count >= 3),
                              gate_row, up_row);
          continue;
        }
        // Reuse the original BF16 weight row from cache across token pairs.
        for (long channel = col; channel < col + tile; ++channel) {
          const __bf16* g = w13 + (expert_start + channel) * hidden;
          const __bf16* u = g + intermediate * hidden;
          for (long row = begin; row < end; row += 2) {
            const long r0 = row_order[row];
            const __bf16* x0 = x + (r0 / topk) * hidden;
            if (row + 1 < end) {
              const long r1 = row_order[row + 1];
              const __bf16* x1 = x + (r1 / topk) * hidden;
              float g0, g1, u0, u1;
              dot_bf16_pair(x0, x1, g, hidden, tile, &g0, &g1);
              dot_bf16_pair(x0, x1, u, hidden, tile, &u0, &u1);
              act[r0 * intermediate + channel] = swiglu(g0, u0);
              act[r1 * intermediate + channel] = swiglu(g1, u1);
            } else {
              const float gate = dot_bf16(x0, g, hidden, tile);
              const float up = dot_bf16(x0, u, hidden, tile);
              act[r0 * intermediate + channel] = swiglu(gate, up);
            }
          }
        }
      }
    }

    // A heavily used expert can leave other threads idle at the barrier.
    // V332 replay cut this phase by about 5% when the largest expert
    // covered half the batch or more. Dispatch large groups first in
    // that regime and check the effect on full decode steps.
#pragma omp for schedule(dynamic, down_chunk)
    for (long unit = 0; unit < groups * down_blocks; ++unit) {
      const long group = unit / down_blocks;
      if (use_exact && selected[group] == RVV_PACC_EXPERT_W2) continue;
      const long col = unit % down_blocks * tile;
      const long begin = offsets[group], end = offsets[group + 1];
      const long count = end - begin;
      const long expert_start = ids[row_order[begin]] * hidden;
      if (packed_x && count >= packed_group_min) {
        codec_packed_down_tile(act, matrices->packed_down, packed_down,
                               expert_output, row_order, begin, end, hidden,
                               intermediate, (expert_start + col) / tile, col);
        continue;
      }
      const int compressed_down =
          codec->down.headers != NULL && count <= codec_group_limit;
      codec_down_channels(
          act, w2, codec, expert_output, row_order, begin, end, hidden,
          intermediate, expert_start, col, compressed_down,
          expand_down_rows && (m <= 32 || count >= 2), down_row);
    }

    merge_expert_output(expert_output, weights, output, m, hidden, topk, shared);
  }
  if (workspace == NULL) free(packed_gates);
}
#endif

void rvv_moe_bf16(const __bf16* x, const __bf16* w13, const __bf16* w2,
                  const int32_t* ids, const float* weights, __bf16* output,
                  float* act, float* expert_output, long m, long hidden,
                  long intermediate, long topk) {
  run_moe(x, w13, w2, ids, weights, output, act, expert_output, NULL, NULL,
          m * topk, m, hidden, intermediate, topk, NULL);
}

static void moe_paired(
    const __bf16* x, const __bf16* w13, const __bf16* w2, const int32_t* ids,
    const float* weights, __bf16* output, float* act, float* expert_output,
    const int64_t* sorted_rows, int64_t* offsets, long m, long hidden,
    long intermediate, long topk, const rvv_expert_codec* codec,
    const rvv_expert_packed_codec* matrices, const rvv_codec_matrix* packed_gate,
    const rvv_codec_matrix* packed_down, rvv_pacc_moe_workspace* workspace,
    const MoeSharedOutput* shared) {
  const long assignments = m * topk;
  long groups = 0;
  for (long i = 0; i < assignments;) {
    offsets[groups++] = i;
    const int32_t expert = ids[sorted_rows[i++]];
    while (i < assignments && ids[sorted_rows[i]] == expert) ++i;
  }
  offsets[groups] = assignments;
#if defined(__riscv_zvbb)
  if (codec != NULL) {
    run_moe_codec(x, w13, w2, codec, ids, weights, output, act, expert_output,
                  sorted_rows, offsets, groups, m, hidden, intermediate, topk,
                  matrices, packed_gate, packed_down, workspace, shared);
    return;
  }
#else
  (void)codec;
  (void)matrices;
  (void)packed_gate;
  (void)packed_down;
  (void)workspace;
#endif
  run_moe(x, w13, w2, ids, weights, output, act, expert_output, sorted_rows,
          offsets, groups, m, hidden, intermediate, topk, shared);
}

void rvv_moe_paired_bf16(
    const __bf16* x, const __bf16* w13, const __bf16* w2, const int32_t* ids,
    const float* weights, __bf16* output, float* act, float* expert_output,
    const int64_t* sorted_rows, int64_t* offsets, long m, long hidden,
    long intermediate, long topk) {
  moe_paired(x, w13, w2, ids, weights, output, act, expert_output,
             sorted_rows, offsets, m, hidden, intermediate, topk,
             NULL, NULL, NULL, NULL, NULL, NULL);
}

#if defined(__riscv_zvbb)
static int codec_supported(const rvv_expert_codec* codec, long hidden,
                           long intermediate) {
  return codec != NULL && codec->gate_up.headers != NULL &&
         __riscv_vsetvlmax_e16m2() == 16 && hidden > 0 && intermediate > 0 &&
         hidden % RVV_CODEC_BLOCK == 0 && intermediate % RVV_CODEC_BLOCK == 0;
}

int rvv_moe_paired_codec_bf16(
    const __bf16* x, const __bf16* w13, const __bf16* w2, const int32_t* ids,
    const float* weights, __bf16* output, float* act, float* expert_output,
    const int64_t* sorted_rows, int64_t* offsets, long m, long hidden,
    long intermediate, long topk, const rvv_expert_codec* codec) {
  if (!codec_supported(codec, hidden, intermediate)) return 0;
  moe_paired(x, w13, w2, ids, weights, output, act, expert_output,
             sorted_rows, offsets, m, hidden, intermediate, topk,
             codec, NULL, NULL, NULL, NULL, NULL);
  return 1;
}
#endif

int rvv_moe_sort_routes(const int32_t* ids, int64_t* order, long assignments,
                       long experts) {
  if (assignments <= 0 || experts <= 0 || experts > moe_experts) return 0;
  long positions[moe_experts] = {0};
  for (long i = 0; i < assignments; ++i) {
    const int32_t expert = ids[i];
    if (expert < 0 || expert >= experts) return 0;
    ++positions[expert];
  }
  long offset = 0;
  for (long expert = 0; expert < experts; ++expert) {
    const long count = positions[expert];
    positions[expert] = offset;
    offset += count;
  }
  // Fill each expert's range in token order to match a stable argsort.
  for (long i = 0; i < assignments; ++i) {
    order[positions[ids[i]]++] = i;
  }
  return 1;
}

#if defined(RVV_TARGET_EVB2)
static _Atomic(rvv_topk_fn) parallel_router;

rvv_topk_fn rvv_moe_set_parallel_router(rvv_topk_fn route) {
  return atomic_exchange_explicit(&parallel_router, route, memory_order_relaxed);
}

static void shared_gate_rows_bf16(const __bf16* x, const __bf16* weight,
                                  __bf16* out, size_t rows) {
  vfloat32m2_t sum = __riscv_vfmv_v_f_f32m2(0.0f, rows);
  for (long i = 0; i < moe_hidden; ++i) {
    const vbfloat16m1_t inputs =
        __riscv_vlse16_v_bf16m1(x + i, moe_hidden * sizeof(*x), rows);
    sum = __riscv_vfwmaccbf16_vf_f32m2(sum, weight[i * 16], inputs, rows);
  }
  __riscv_vse16_v_bf16m1(out, __riscv_vfncvtbf16_f_f_w_bf16m1(sum, rows), rows);
}

static int project_shared_batch_parallel(
    const __bf16* x, const __bf16* router_weight, const __bf16* shared_w13,
    const __bf16* shared_w2, const __bf16* shared_gate, const __bf16* silu,
    __bf16* gate, __bf16* shared_out, int32_t* ids, float* weights,
    rvv_topk_fn route, long batch, long fp32_router) {
  enum { tile = 16, rows_per_tile = 16, gate_rows = 4 };
  enum { up = 2 * moe_intermediate, router_tiles = moe_experts / tile };
  __bf16 logits[batch * moe_experts], gate_up[batch * up];
  __bf16 shared_act[batch * moe_intermediate];
  int ok = 1;

#pragma omp parallel reduction(&& : ok)
  {
    // Overlap each router call with the shared W2 projection. On 32 EVB2
    // cores, hiding the router pays for a fifth tile on some workers.
    // For other team sizes, keep the original maximum W2 tile count.
    const long team = omp_get_num_threads(), worker = omp_get_thread_num();
    const long tiles = moe_hidden / tile;
    const long down_workers = team - batch;
    const bool overlap =
        batch <= gate_rows && team >= 30 &&
        (team == 32 || ((tiles + team - 1) / team) * down_workers >= tiles);
    if (overlap) {
      if (worker == 0) {
        shared_gate_rows_bf16(x, shared_gate, gate, batch);
      } else {
        for (long job = worker - 1; job < router_tiles + up / tile;
             job += team - 1) {
          const bool router = job < router_tiles;
          const __bf16* weight = router ? router_weight : shared_w13;
          const long n = router ? moe_experts : up;
          __bf16* output = router ? logits : gate_up;
          const long col = (router ? job : job - router_tiles) * tile;
          gemm_bf16_tile(x, weight, output, batch, moe_hidden, n, col, tile);
        }
      }
#pragma omp barrier
    } else {
      // Vectorize the one-column GEMM across requests. Each lane visits K in
      // order, and the other projections share this team.
#pragma omp for schedule(static) nowait
      for (long row = 0; row < batch; row += gate_rows) {
        const size_t rows = batch - row < gate_rows ? batch - row : gate_rows;
        shared_gate_rows_bf16(x + row * moe_hidden, shared_gate, gate + row,
                              rows);
      }
#pragma omp for collapse(2) schedule(static)
      for (long row = 0; row < batch; row += rows_per_tile) {
        for (long job = 0; job < router_tiles + up / tile; ++job) {
          const long rows =
              batch - row < rows_per_tile ? batch - row : rows_per_tile;
          const bool router = job < router_tiles;
          const __bf16* weight = router ? router_weight : shared_w13;
          const long n = router ? moe_experts : up;
          __bf16* output = router ? logits : gate_up;
          const long col = (router ? job : job - router_tiles) * tile;
          gemm_bf16_tile(x + row * moe_hidden, weight, output + row * n, rows,
                        moe_hidden, n, col, tile);
        }
      }
#pragma omp for schedule(static) nowait
      for (long row = 0; row < batch; ++row) {
        ok &= route(logits + row * moe_experts, ids + row * moe_topk,
                    weights + row * moe_topk, moe_experts, moe_topk,
                    fp32_router) != 0;
      }
    }
#pragma omp for schedule(static)
    for (long i = 0; i < batch * moe_intermediate; ++i) {
      const long pos = i / moe_intermediate * up + i % moe_intermediate;
      shared_act[i] = (__bf16)((float)silu[bf16_bits(gate_up[pos])] *
                               (float)gate_up[pos + moe_intermediate]);
    }
    if (overlap) {
      if (worker < batch) {
        const long row = worker;
        ok &= route(logits + row * moe_experts, ids + row * moe_topk,
                    weights + row * moe_topk, moe_experts, moe_topk,
                    fp32_router) != 0;
      } else {
        for (long t = worker - batch; t < tiles; t += down_workers) {
          gemm_bf16_tile(shared_act, shared_w2, shared_out, batch,
                         moe_intermediate, moe_hidden, t * tile, tile);
        }
      }
    } else {
#pragma omp for collapse(2) schedule(static) nowait
      for (long row = 0; row < batch; row += rows_per_tile) {
        for (long col = 0; col < moe_hidden; col += tile) {
          const long rows =
              batch - row < rows_per_tile ? batch - row : rows_per_tile;
          gemm_bf16_tile(shared_act + row * moe_intermediate, shared_w2,
                        shared_out + row * moe_hidden, rows, moe_intermediate,
                        moe_hidden, col, tile);
        }
      }
    }
  }
  return ok;
}

#if defined(__riscv_zvbb)
static int project_shared_pair(
    const __bf16* x, const __bf16* router, const __bf16* w13,
    const __bf16* w2, const __bf16* shared_gate, const __bf16* silu,
    __bf16* gate, __bf16* shared_out, int32_t* ids, float* weights,
    rvv_topk_fn route, long fp32_router) {
  enum { k = moe_hidden, f = moe_intermediate, e = moe_experts };
  __bf16 logits[2 * e], act[2 * f];
  const PackedRow raw = {0};
  const bool parallel =
      route == atomic_load_explicit(&parallel_router, memory_order_relaxed);
  int ok = 1;
#pragma omp parallel reduction(&& : ok)
  {
#pragma omp for schedule(static) nowait
    for (long col = 0; col < e; ++col) {
      gemv_dot_bf16_decode_pair(x, router + col * k, raw, k,
                               logits + col, logits + e + col);
    }
#pragma omp for schedule(static)
    for (long col = 0; col < f; ++col) {
      __bf16 g[2], u[2];
      gemv_dot_bf16_decode_pair(x, w13 + col * k, raw, k, g, g + 1);
      gemv_dot_bf16_decode_pair(x, w13 + (f + col) * k, raw, k, u, u + 1);
      for (long row = 0; row < 2; ++row) {
        act[row * f + col] = (__bf16)((float)silu[bf16_bits(g[row])] * (float)u[row]);
      }
    }
#pragma omp master
    {
      gemv_dot_bf16_decode_pair(x, shared_gate, raw, k, gate, gate + 1);
      if (!parallel) {
        for (long row = 0; row < 2; ++row) {
          ok &= route(logits + row * e, ids + row * moe_topk,
                      weights + row * moe_topk, e, moe_topk, fp32_router) != 0;
        }
      }
    }
    if (parallel) {
#pragma omp for schedule(static) nowait
      for (long row = 0; row < 2; ++row) {
        ok &= route(logits + row * e, ids + row * moe_topk,
                    weights + row * moe_topk, e, moe_topk, fp32_router) != 0;
      }
    }
#pragma omp for schedule(static) nowait
    for (long col = 0; col < k; ++col) {
      gemv_dot_bf16_decode_pair(act, w2 + col * f, raw, f,
                               shared_out + col, shared_out + k + col);
    }
  }
  return ok;
}
#endif
#endif

static int moe_batch_layer(
    const __bf16* x, const __bf16* router_weight, const __bf16* w13,
    const __bf16* w2, const __bf16* shared_w13, const __bf16* shared_w2,
    const __bf16* shared_gate, const __bf16* silu, const __bf16* sigmoid,
    __bf16* output, rvv_topk_fn route, long batch, long fp32_router,
    const rvv_expert_codec* codec, const rvv_expert_packed_codec* matrices,
    const rvv_codec_matrix* packed_gate, const rvv_codec_matrix* packed_down,
    rvv_pacc_moe_workspace* workspace, bool pair_gemv) {
  if (batch < 2 || batch > RVV_SMALL_BATCH_LIMIT) return 0;
  enum { hidden = moe_hidden, intermediate = moe_intermediate,
         experts = moe_experts, topk = moe_topk };
  const long tile = (long)__riscv_vsetvlmax_e16m2();
  const bool small_batch = batch <= 8;
  __bf16 gate[batch], shared_out[batch * hidden];
  int32_t ids[batch * topk];
  float weights[batch * topk];
  int ok = 1;

#if defined(RVV_TARGET_EVB2) && defined(__riscv_zvbb)
  if (pair_gemv) {
    ok = project_shared_pair(x, router_weight, shared_w13, shared_w2, shared_gate,
                             silu, gate, shared_out, ids, weights, route, fp32_router);
  } else
#else
  (void)pair_gemv;
#endif
#if defined(RVV_TARGET_EVB2)
  // The registered router uses thread-local buffers. For 2 to 8 requests,
  // distribute those rows across the same team as the shared projections.
  if ((small_batch || batch >= 16) && tile == 16 && route != NULL &&
      route == atomic_load_explicit(&parallel_router, memory_order_relaxed)) {
    ok = project_shared_batch_parallel(x, router_weight, shared_w13, shared_w2,
                                       shared_gate, silu, gate, shared_out, ids,
                                       weights, route, batch, fp32_router);
  } else
#endif
  {
    __bf16 logits[batch * experts], gate_up[batch * 2 * intermediate];
    __bf16 shared_act[batch * intermediate];
#pragma omp parallel
    {
#pragma omp for schedule(static) nowait
      for (long col = 0; col < experts; col += tile) {
        gemm_bf16_tile(x, router_weight, logits, batch, hidden, experts, col, tile);
      }
#pragma omp for schedule(static)
      for (long col = 0; col < 2 * intermediate; col += tile) {
        gemm_bf16_tile(x, shared_w13, gate_up, batch, hidden, 2 * intermediate,
                      col, tile);
      }
#pragma omp master
      {
        gemm_bf16_tile(x, shared_gate, gate, batch, hidden, 1, 0, tile);
        for (long row = 0; row < batch && ok; ++row) {
          ok = route(logits + row * experts, ids + row * topk,
                     weights + row * topk, experts, topk, fp32_router);
        }
      }
#pragma omp for schedule(static)
      for (long i = 0; i < batch * intermediate; ++i) {
        const long pos = i / intermediate * 2 * intermediate + i % intermediate;
        shared_act[i] = (__bf16)((float)silu[bf16_bits(gate_up[pos])] *
                                 (float)gate_up[pos + intermediate]);
      }
#pragma omp for schedule(static) nowait
      for (long col = 0; col < hidden; col += tile) {
        gemm_bf16_tile(shared_act, shared_w2, shared_out, batch, intermediate,
                       hidden, col, tile);
      }
    }
  }
  if (!ok) return 0;

  const long assignments = batch * topk;
  int64_t order[assignments], offsets[assignments + 1];
  // Counting removes insertion-sort shifts for wider batches.
  if (batch >= 8) {
    if (!rvv_moe_sort_routes(ids, order, assignments, experts)) return 0;
  } else {
    for (long i = 0; i < assignments; ++i) {
      if (ids[i] < 0 || ids[i] >= experts) return 0;
      long j = i;
      while (j > 0 && ids[order[j - 1]] > ids[i]) {
        order[j] = order[j - 1];
        --j;
      }
      order[j] = i;
    }
  }
  // A 256-row decode uses 20 MiB for expert scratch within the decoder call.
  const size_t scratch_count = (size_t)assignments * (intermediate + hidden);
  float stack_scratch[batch <= 32 ? scratch_count : 1];
  float* act = stack_scratch;
  if (workspace != NULL) {
    act = workspace->act;
  } else if (batch > 32) {
    act = malloc(scratch_count * sizeof(float));
    if (!act) return 0;
  }
  float* expert_out = workspace != NULL ? workspace->expert_output
                                        : act + assignments * intermediate;
  const bool merge_shared =
      small_batch || (codec != NULL && wide_moe_decode(batch));
  if (merge_shared) {
    for (long row = 0; row < batch; ++row) {
      gate[row] = sigmoid[bf16_bits(gate[row])];
    }
  }
  const MoeSharedOutput shared = {shared_out, gate};
  moe_paired(x, w13, w2, ids, weights, output, act, expert_out, order, offsets,
             batch, hidden, intermediate, topk, codec, matrices, packed_gate,
             packed_down, workspace, merge_shared ? &shared : NULL);
  if (workspace == NULL && act != stack_scratch) free(act);
  if (!merge_shared) {
#pragma omp parallel for schedule(static)
    for (long i = 0; i < batch * hidden; ++i) {
      const float scale = (float)sigmoid[bf16_bits(gate[i / hidden])];
      const __bf16 value = (__bf16)(scale * (float)shared_out[i]);
      output[i] = (__bf16)((float)output[i] + (float)value);
    }
  }
  return 1;
}

int rvv_moe_batch_layer_bf16(
    const __bf16* x, const __bf16* router_weight, const __bf16* w13,
    const __bf16* w2, const __bf16* shared_w13, const __bf16* shared_w2,
    const __bf16* shared_gate, const __bf16* silu, const __bf16* sigmoid,
    __bf16* output, rvv_topk_fn route, long batch, long fp32_router) {
  return moe_batch_layer(x, router_weight, w13, w2, shared_w13, shared_w2,
                         shared_gate, silu, sigmoid, output, route, batch,
                         fp32_router, NULL, NULL, NULL, NULL, NULL, false);
}

#if defined(__riscv_zvbb)
int rvv_moe_batch_layer_codec_bf16(
    const __bf16* x, const __bf16* router_weight, const __bf16* w13,
    const __bf16* w2, const __bf16* shared_w13, const __bf16* shared_w2,
    const __bf16* shared_gate, const __bf16* silu, const __bf16* sigmoid,
    __bf16* output, rvv_topk_fn route, long batch, long fp32_router,
    const rvv_expert_codec* codec) {
  if (!codec_supported(codec, 2048, 512)) return 0;
  return moe_batch_layer(x, router_weight, w13, w2, shared_w13, shared_w2,
                         shared_gate, silu, sigmoid, output, route, batch,
                         fp32_router, codec, NULL, NULL, NULL, NULL, false);
}

#if defined(RVV_TARGET_EVB2)
int rvv_moe_pair_layer_bf16(
    const __bf16* x, const __bf16* router_weight, const __bf16* w13,
    const __bf16* w2, const __bf16* shared_w13, const __bf16* shared_w2,
    const __bf16* shared_gate, const __bf16* silu, const __bf16* sigmoid,
    __bf16* output, rvv_topk_fn route, long fp32_router,
    const rvv_expert_codec* codec) {
  if (route == NULL || __riscv_vsetvlmax_e16m2() != 16 ||
      (codec != NULL && !codec_supported(codec, 2048, 512))) return 0;
  return moe_batch_layer(x, router_weight, w13, w2, shared_w13, shared_w2,
                         shared_gate, silu, sigmoid, output, route, 2,
                         fp32_router, codec, NULL, NULL, NULL, NULL, true);
}
#endif

int rvv_moe_batch_layer_packed_codec_bf16(
    const __bf16* x, const __bf16* router_weight, const __bf16* w13,
    const __bf16* w2, const __bf16* shared_w13, const __bf16* shared_w2,
    const __bf16* shared_gate, const __bf16* silu, const __bf16* sigmoid,
    __bf16* output, rvv_topk_fn route, long batch, long fp32_router,
    const rvv_expert_packed_codec* matrices) {
  if (!matrices || !codec_supported(&matrices->codec, 2048, 512)) return 0;
  return moe_batch_layer(x, router_weight, w13, w2, shared_w13, shared_w2,
                         shared_gate, silu, sigmoid, output, route, batch,
                         fp32_router, &matrices->codec, matrices, NULL, NULL, NULL, false);
}

int rvv_moe_batch_layer_compact_codec_bf16(
    const __bf16* x, const __bf16* router_weight, const __bf16* w13,
    const __bf16* w2, const __bf16* shared_w13, const __bf16* shared_w2,
    const __bf16* shared_gate, const __bf16* silu, const __bf16* sigmoid,
    __bf16* output, rvv_topk_fn route, long batch, long fp32_router,
    const rvv_expert_compact_codec* matrices) {
  if (!matrices || !codec_supported(&matrices->packed.codec, 2048, 512)) return 0;
  return moe_batch_layer(x, router_weight, w13, w2, shared_w13, shared_w2,
                         shared_gate, silu, sigmoid, output, route, batch,
                         fp32_router, &matrices->packed.codec, &matrices->packed,
                         &matrices->packed_gate, NULL, NULL, false);
}

int rvv_moe_batch_layer_tile_codec_bf16(
    const __bf16* x, const __bf16* router_weight, const __bf16* w13,
    const __bf16* w2, const __bf16* shared_w13, const __bf16* shared_w2,
    const __bf16* shared_gate, const __bf16* silu, const __bf16* sigmoid,
    __bf16* output, rvv_topk_fn route, long batch, long fp32_router,
    const rvv_expert_tile_codec* matrices) {
  if (!matrices || !codec_supported(&matrices->compact.packed.codec, 2048, 512))
    return 0;
  return moe_batch_layer(
      x, router_weight, w13, w2, shared_w13, shared_w2, shared_gate, silu,
      sigmoid, output, route, batch, fp32_router, &matrices->compact.packed.codec,
      &matrices->compact.packed, &matrices->compact.packed_gate,
      &matrices->packed_down, NULL, false);
}

#if defined(RVV_TARGET_EVB2)
int rvv_moe_batch_layer_pacc_w13_bf16(
    const __bf16* x, const __bf16* router_weight, const __bf16* w13,
    const __bf16* w2, const __bf16* shared_w13, const __bf16* shared_w2,
    const __bf16* shared_gate, const __bf16* silu, const __bf16* sigmoid,
    __bf16* output, rvv_topk_fn route, long batch, long fp32_router,
    const rvv_expert_tile_codec* matrices, rvv_pacc_moe_workspace* workspace) {
  if (batch < 192 || batch > 384 || !matrices || !workspace ||
      !workspace->device || !workspace->exact_w13 || !workspace->bounds ||
      !workspace->gate_up || !workspace->act || !workspace->expert_output ||
      !workspace->packed_x ||
      !codec_supported(&matrices->compact.packed.codec, moe_hidden, moe_intermediate)) {
    return 0;
  }
  workspace->w13_groups = 0;
  return moe_batch_layer(
      x, router_weight, w13, w2, shared_w13, shared_w2, shared_gate, silu,
      sigmoid, output, route, batch, fp32_router, &matrices->compact.packed.codec,
      &matrices->compact.packed, &matrices->compact.packed_gate,
      &matrices->packed_down, workspace, false);
}
#endif
#endif

static inline __bf16 shared_gate_up_channel(
    const __bf16* x, const __bf16* w13, const __bf16* silu,
    long channel, long hidden, long intermediate, size_t vl) {
  const __bf16 gate = gemv_dot_bf16(x, w13 + channel * hidden, hidden, vl);
  const __bf16 up =
      gemv_dot_bf16(x, w13 + (intermediate + channel) * hidden, hidden, vl);
  return (__bf16)((float)silu[bf16_bits(gate)] * (float)up);
}

static int select_moe_experts(
    const __bf16* x, const __bf16* logits, const __bf16* shared_gate,
    const __bf16* sigmoid, rvv_topk_fn select_experts, int32_t* ids,
    float* weights, __bf16* shared_scale, long hidden, long experts,
    long topk, long fp32_router, size_t vl) {
  int ok = select_experts(logits, ids, weights, experts, topk, fp32_router);
  for (long i = 0; i < topk && ok; ++i) {
    if (ids[i] < 0 || ids[i] >= experts) ok = 0;
  }
  *shared_scale = sigmoid[bf16_bits(gemv_dot_bf16(x, shared_gate, hidden, vl))];
  return ok;
}

// Keep ATen's top-k callback on the calling thread.
static int moe_layer(
    const __bf16* x, const __bf16* router_weight, const __bf16* w13,
    const __bf16* w2, const __bf16* shared_w13, const __bf16* shared_w2,
    const __bf16* shared_gate, const __bf16* silu_table,
    const __bf16* sigmoid_table, __bf16* output, rvv_topk_fn select_experts,
    long hidden, long intermediate, long experts, long topk, long fp32_router,
    const rvv_expert_codec* codec) {
#if !defined(__riscv_zvbb)
  (void)codec;
#endif
  const size_t vl = __riscv_vsetvlmax_e16m2();
  __bf16 logits[experts];
  __bf16 shared_act[intermediate], shared_down[hidden], shared_scale;
  int32_t ids[topk];
  int routed_ok = 0;
  atomic_int router_workers_ready = 0;
  float weights[topk], act[topk * intermediate], expert_out[topk * hidden];
#pragma omp parallel
  {
    const int threads = omp_get_num_threads();
#if defined(RVV_TARGET_EVB2)
    const bool decode_shape = hidden == moe_hidden &&
                              intermediate == moe_intermediate &&
                              experts == moe_experts && topk == moe_topk;
    const bool overlap_router = threads > 1 && decode_shape;
#else
    const bool overlap_router = false;
#endif
#pragma omp for schedule(static) nowait
    for (long i = 0; i < experts; ++i) {
      logits[i] = gemv_dot_bf16(x, router_weight + i * hidden, hidden, vl);
    }
    if (overlap_router) {
      // The other workers can start shared gate/up as soon as their own
      // router logits are ready. The calling thread waits for all logits.
      atomic_fetch_add_explicit(&router_workers_ready, 1, memory_order_acq_rel);
      const int worker = omp_get_thread_num();
      if (worker == 0) {
        while (atomic_load_explicit(&router_workers_ready, memory_order_acquire) != threads) {}
        routed_ok = select_moe_experts(
            x, logits, shared_gate, sigmoid_table, select_experts, ids,
            weights, &shared_scale, hidden, experts, topk, fp32_router, vl);
      } else {
        const long first = intermediate * (worker - 1) / (threads - 1);
        const long end = intermediate * worker / (threads - 1);
        for (long i = first; i < end; ++i) {
          shared_act[i] =
              shared_gate_up_channel(x, shared_w13, silu_table, i, hidden, intermediate, vl);
        }
      }
#pragma omp barrier
    } else {
#pragma omp for schedule(static)
      for (long i = 0; i < intermediate; ++i) {
        shared_act[i] =
            shared_gate_up_channel(x, shared_w13, silu_table, i, hidden, intermediate, vl);
      }
#pragma omp master
      {
        routed_ok = select_moe_experts(
            x, logits, shared_gate, sigmoid_table, select_experts, ids,
            weights, &shared_scale, hidden, experts, topk, fp32_router, vl);
      }
    }
#pragma omp for schedule(static) nowait
    for (long i = 0; i < hidden; ++i) {
      shared_down[i] = gemv_dot_bf16(
          shared_act, shared_w2 + i * intermediate, intermediate, vl);
    }
    if (!overlap_router) {
#pragma omp barrier
    }
    if (routed_ok) {
#pragma omp for schedule(static)
      for (long i = 0; i < topk * intermediate; ++i) {
        const long expert = ids[i / intermediate];
        const long channel = i % intermediate;
        const long g = expert * 2 * intermediate + channel;
        const long u = g + intermediate;
#if defined(__riscv_zvbb)
        if (codec != NULL) {
          const PackedRow gate = rvv_codec_row(&codec->gate_up, g, hidden);
          const PackedRow up = rvv_codec_row(&codec->gate_up, u, hidden);
  #if defined(RVV_TARGET_EVB2)
          if (decode_shape) {
            _Alignas(64) __bf16 row[moe_hidden];
            unpack_codec_row(gate, hidden, row);
            const float gate_value = dot_bf16(x, row, hidden, vl);
            unpack_codec_row(up, hidden, row);
            act[i] = swiglu(gate_value, dot_bf16(x, row, hidden, vl));
            continue;
          }
  #endif
          act[i] = swiglu(dot_bf16_12(x, gate, hidden), dot_bf16_12(x, up, hidden));
          continue;
        }
#endif
        const __bf16* gate_weight = w13 + g * hidden;
        const __bf16* up_weight = w13 + u * hidden;
        act[i] = swiglu(dot_bf16(x, gate_weight, hidden, vl),
                        dot_bf16(x, up_weight, hidden, vl));
      }
#pragma omp for schedule(static)
      for (long i = 0; i < topk * hidden; ++i) {
        const long group = i / hidden;
        const long expert = ids[group];
        const long channel = i % hidden;
        const long w = expert * hidden + channel;
        const float* value = act + group * intermediate;
#if defined(__riscv_zvbb)
        if (codec != NULL && codec->down.headers != NULL) {
          const PackedRow packed = rvv_codec_row(&codec->down, w, intermediate);
  #if defined(RVV_TARGET_EVB2)
          if (decode_shape) {
            _Alignas(64) __bf16 row[moe_intermediate];
            unpack_codec_row(packed, intermediate, row);
            expert_out[i] = dot_mixed(value, row, intermediate, vl);
            continue;
          }
  #endif
          expert_out[i] = dot_mixed_12(value, packed, intermediate);
          continue;
        }
#endif
        expert_out[i] = dot_mixed(value, w2 + w * intermediate, intermediate, vl);
      }
#pragma omp for schedule(static) nowait
      for (long col = 0; col < hidden; ++col) {
        float routed = 0.0f;
        for (long j = 0; j < topk; ++j) {
          routed += weights[j] * expert_out[j * hidden + col];
        }
        const __bf16 shared =
            (__bf16)((float)shared_scale * (float)shared_down[col]);
        output[col] = (__bf16)((float)(__bf16)routed + (float)shared);
      }
    }
  }
  return routed_ok;
}

int rvv_moe_layer_bf16(
    const __bf16* x, const __bf16* router_weight, const __bf16* w13,
    const __bf16* w2, const __bf16* shared_w13, const __bf16* shared_w2,
    const __bf16* shared_gate, const __bf16* silu_table,
    const __bf16* sigmoid_table, __bf16* output, rvv_topk_fn select_experts,
    long hidden, long intermediate, long experts, long topk, long fp32_router) {
  return moe_layer(x, router_weight, w13, w2, shared_w13, shared_w2,
                   shared_gate, silu_table, sigmoid_table, output,
                   select_experts, hidden, intermediate, experts, topk,
                   fp32_router, NULL);
}

#if defined(__riscv_zvbb)
int rvv_moe_layer_codec_bf16(
    const __bf16* x, const __bf16* router_weight, const __bf16* w13,
    const __bf16* w2, const __bf16* shared_w13, const __bf16* shared_w2,
    const __bf16* shared_gate, const __bf16* silu_table,
    const __bf16* sigmoid_table, __bf16* output, rvv_topk_fn select_experts,
    long hidden, long intermediate, long experts, long topk, long fp32_router,
    const rvv_expert_codec* codec) {
  if (!codec_supported(codec, hidden, intermediate)) return 0;
  return moe_layer(x, router_weight, w13, w2, shared_w13, shared_w2,
                   shared_gate, silu_table, sigmoid_table, output,
                   select_experts, hidden, intermediate, experts, topk,
                   fp32_router, codec);
}
#endif
