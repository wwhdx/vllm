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

// Read only the routed experts from the checkpoint layout. Preserve the
// reference's FP32 SwiGLU, down projection, and top-k accumulation.
static void run_moe(const __bf16* x, const __bf16* w13, const __bf16* w2,
                    const int32_t* ids, const float* weights, __bf16* output,
                    float* act, float* expert_output, const int64_t* row_order,
                    const int64_t* offsets, long groups, long m, long hidden,
                    long intermediate, long topk) {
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

#pragma omp for schedule(static)
    for (long i = 0; i < m * hidden; ++i) {
      const long first = (i / hidden) * topk;
      const long channel = i % hidden;
      float sum = 0.0f;
      for (long j = first; j < first + topk; ++j) {
        sum += weights[j] * expert_output[j * hidden + channel];
      }
      output[i] = (__bf16)sum;
    }
  }
  omp_set_schedule(previous_schedule, previous_chunk);
}

enum { moe_hidden = 2048, moe_intermediate = 512, moe_experts = 256, moe_topk = 8 };

#if defined(__riscv_zvbb)
static void run_moe_codec(
    const __bf16* x, const __bf16* w13, const __bf16* w2,
    const rvv_expert_codec* codec, const int32_t* ids, const float* weights,
    __bf16* output, float* act, float* expert_output, const int64_t* row_order,
    const int64_t* offsets, long groups, long m, long hidden, long intermediate,
    long topk, const rvv_expert_packed_codec* matrices,
    const rvv_codec_matrix* packed_gate, const rvv_codec_matrix* packed_down) {
  const long tile = 16;
  const long up_blocks = intermediate / tile;
  const long down_blocks = hidden / tile;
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
  if (m >= 32 && matrices && matrices->packed_gate_up &&
      (matrices->packed_down || packed_down)) {
    for (long group = 0; group < groups; ++group) {
      if (offsets[group + 1] - offsets[group] >= packed_group_min) {
        const size_t gate_count = (size_t)m * topk * gate_width;
        const size_t input_bytes = (size_t)m * hidden * sizeof(*packed_x);
        packed_gates = malloc(gate_count * sizeof(*packed_gates) + input_bytes);
        if (packed_gates) {
          packed_x = (__bf16*)(packed_gates + gate_count);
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
  long gate_chunk = 2, down_chunk = 2;
#if defined(RVV_TARGET_EVB2)
  // Claim more tiles per task in wide packed decode to reduce OpenMP
  // dispatch overhead. Smaller gate/up tasks balance heavily used experts.
  if (m >= 64 && hidden == moe_hidden && intermediate == moe_intermediate &&
      topk == moe_topk && packed_gate && packed_down) {
    gate_chunk = 4;
    down_chunk = 16;
  }
#endif
#pragma omp parallel
  {
    _Alignas(64) __bf16 weight_scratch[packed_gate ? tile_elements : 1];
    if (packed_x) {
#pragma omp for schedule(static)
      for (long row = 0; row < m; ++row) {
        pack_moe_input_row(x + row * hidden, packed_x + row * hidden, hidden, tile);
      }
    }
#pragma omp for schedule(dynamic, gate_chunk)
    for (long unit = 0; unit < groups * up_blocks; ++unit) {
      const long group = unit / up_blocks;
      const long col = unit % up_blocks * tile;
      const long begin = offsets[group], end = offsets[group + 1];
      const long count = end - begin;
      const long expert = ids[row_order[begin]];
      const long expert_start = expert * gate_width;

      if (packed_x && count >= packed_group_min) {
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
        for (long channel = col; channel < col + tile; ++channel) {
          const long index = expert_start + channel;
          const PackedRow g = rvv_codec_row(&codec->gate_up, index, hidden);
          const PackedRow u = rvv_codec_row(&codec->gate_up, index + intermediate,
                                           hidden);
          for (long row = begin; row < end; row += 2) {
            const long r0 = row_order[row];
            const __bf16* x0 = x + (r0 / topk) * hidden;
            if (row + 1 < end) {
              const long r1 = row_order[row + 1];
              const __bf16* x1 = x + (r1 / topk) * hidden;
              float g0, g1, u0, u1;
              dot_bf16_pair_12(x0, x1, g, hidden, &g0, &g1);
              dot_bf16_pair_12(x0, x1, u, hidden, &u0, &u1);
              act[r0 * intermediate + channel] = swiglu(g0, u0);
              act[r1 * intermediate + channel] = swiglu(g1, u1);
            } else {
              const float gate = dot_bf16_12(x0, g, hidden);
              const float up = dot_bf16_12(x0, u, hidden);
              act[r0 * intermediate + channel] = swiglu(gate, up);
            }
          }
        }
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

    // A heavily used expert can leave other threads idle at the barrier.
    // V332 replay cut this phase by about 5% when the largest expert
    // covered half the batch or more. Dispatch large groups first in
    // that regime and check the effect on full decode steps.
#pragma omp for schedule(dynamic, down_chunk)
    for (long unit = 0; unit < groups * down_blocks; ++unit) {
      const long group = unit / down_blocks;
      const long col = unit % down_blocks * tile;
      const long begin = offsets[group], end = offsets[group + 1];
      const long count = end - begin;
      const long expert_start = ids[row_order[begin]] * hidden;
      if (packed_x && count >= packed_group_min) {
        const long index = (expert_start + col) / tile;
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
              matrices->packed_down, packed_down, index, elements, decoded);
          packed_tile(act, w, expert_output, row_order, begin, end, 1,
                      intermediate, hidden, col, tile, tile, PACKED_MOE_FP32_INPUT,
                      true);
        }
        continue;
      }
      const int compressed_down =
          codec->down.headers != NULL && count <= codec_group_limit;
      for (long channel = col; channel < col + tile; ++channel) {
        const long index = expert_start + channel;
        const PackedRow packed = compressed_down
            ? rvv_codec_row(&codec->down, index, intermediate)
            : (PackedRow){0};
        const __bf16* weight = w2 + index * intermediate;
        for (long row = begin; row < end; row += 2) {
          const long r0 = row_order[row];
          const float* a0 = act + r0 * intermediate;
          float* y0 = expert_output + r0 * hidden + channel;
          if (row + 1 < end) {
            const long r1 = row_order[row + 1];
            const float* a1 = act + r1 * intermediate;
            float* y1 = expert_output + r1 * hidden + channel;
            if (compressed_down) {
              dot_mixed_pair_12(a0, a1, packed, intermediate, y0, y1);
            } else {
              dot_mixed_pair(a0, a1, weight, intermediate, tile, y0, y1);
            }
          } else {
            *y0 = compressed_down ? dot_mixed_12(a0, packed, intermediate)
                                  : dot_mixed(a0, weight, intermediate, tile);
          }
        }
      }
    }

#pragma omp for schedule(static)
    for (long i = 0; i < m * hidden; ++i) {
      const long first = (i / hidden) * topk;
      const long channel = i % hidden;
      float sum = 0.0f;
      for (long j = first; j < first + topk; ++j) {
        sum += weights[j] * expert_output[j * hidden + channel];
      }
      output[i] = (__bf16)sum;
    }
  }
  free(packed_gates);
}
#endif

void rvv_moe_bf16(const __bf16* x, const __bf16* w13, const __bf16* w2,
                  const int32_t* ids, const float* weights, __bf16* output,
                  float* act, float* expert_output, long m, long hidden,
                  long intermediate, long topk) {
  run_moe(x, w13, w2, ids, weights, output, act, expert_output, NULL, NULL,
          m * topk, m, hidden, intermediate, topk);
}

static void moe_paired(
    const __bf16* x, const __bf16* w13, const __bf16* w2, const int32_t* ids,
    const float* weights, __bf16* output, float* act, float* expert_output,
    const int64_t* sorted_rows, int64_t* offsets, long m, long hidden,
    long intermediate, long topk, const rvv_expert_codec* codec,
    const rvv_expert_packed_codec* matrices, const rvv_codec_matrix* packed_gate,
    const rvv_codec_matrix* packed_down) {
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
                  matrices, packed_gate, packed_down);
    return;
  }
#else
  (void)codec;
  (void)matrices;
  (void)packed_gate;
  (void)packed_down;
#endif
  run_moe(x, w13, w2, ids, weights, output, act, expert_output, sorted_rows,
          offsets, groups, m, hidden, intermediate, topk);
}

void rvv_moe_paired_bf16(
    const __bf16* x, const __bf16* w13, const __bf16* w2, const int32_t* ids,
    const float* weights, __bf16* output, float* act, float* expert_output,
    const int64_t* sorted_rows, int64_t* offsets, long m, long hidden,
    long intermediate, long topk) {
  moe_paired(x, w13, w2, ids, weights, output, act, expert_output,
             sorted_rows, offsets, m, hidden, intermediate, topk,
             NULL, NULL, NULL, NULL);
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
             codec, NULL, NULL, NULL);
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
    // Vectorize the one-column GEMM across requests. Each lane visits K in
    // order, and the other projections share this team.
#pragma omp for schedule(static) nowait
    for (long row = 0; row < batch; row += gate_rows) {
      const size_t rows = batch - row < gate_rows ? batch - row : gate_rows;
      shared_gate_rows_bf16(x + row * moe_hidden, shared_gate, gate + row, rows);
    }
#pragma omp for collapse(2) schedule(static)
    for (long row = 0; row < batch; row += rows_per_tile) {
      for (long job = 0; job < router_tiles + up / tile; ++job) {
        const long rows = batch - row < rows_per_tile ? batch - row : rows_per_tile;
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
                  weights + row * moe_topk, moe_experts, moe_topk, fp32_router) != 0;
    }
#pragma omp for schedule(static)
    for (long i = 0; i < batch * moe_intermediate; ++i) {
      const long pos = i / moe_intermediate * up + i % moe_intermediate;
      shared_act[i] = (__bf16)((float)silu[bf16_bits(gate_up[pos])] *
                               (float)gate_up[pos + moe_intermediate]);
    }
#pragma omp for collapse(2) schedule(static) nowait
    for (long row = 0; row < batch; row += rows_per_tile) {
      for (long col = 0; col < moe_hidden; col += tile) {
        const long rows = batch - row < rows_per_tile ? batch - row : rows_per_tile;
        gemm_bf16_tile(shared_act + row * moe_intermediate, shared_w2,
                      shared_out + row * moe_hidden, rows, moe_intermediate,
                      moe_hidden, col, tile);
      }
    }
  }
  return ok;
}
#endif

static int moe_batch_layer(
    const __bf16* x, const __bf16* router_weight, const __bf16* w13,
    const __bf16* w2, const __bf16* shared_w13, const __bf16* shared_w2,
    const __bf16* shared_gate, const __bf16* silu, const __bf16* sigmoid,
    __bf16* output, rvv_topk_fn route, long batch, long fp32_router,
    const rvv_expert_codec* codec, const rvv_expert_packed_codec* matrices,
    const rvv_codec_matrix* packed_gate, const rvv_codec_matrix* packed_down) {
  if (batch < 2 || batch > RVV_SMALL_BATCH_LIMIT) return 0;
  enum { hidden = moe_hidden, intermediate = moe_intermediate,
         experts = moe_experts, topk = moe_topk };
  const long tile = (long)__riscv_vsetvlmax_e16m2();
  __bf16 gate[batch], shared_out[batch * hidden];
  int32_t ids[batch * topk];
  float weights[batch * topk];
  int ok = 1;

#if defined(RVV_TARGET_EVB2)
  // V272 measured the wait for serial routing and the one-column gate at B64.
  if (batch >= 16 && tile == 16 && route != NULL &&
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
  float* act = batch <= 32 ? stack_scratch : malloc(scratch_count * sizeof(float));
  if (!act) return 0;
  float* expert_out = act + assignments * intermediate;
  moe_paired(x, w13, w2, ids, weights, output, act, expert_out, order,
             offsets, batch, hidden, intermediate, topk, codec, matrices,
             packed_gate, packed_down);
  if (act != stack_scratch) free(act);
#pragma omp parallel for schedule(static)
  for (long i = 0; i < batch * hidden; ++i) {
    const float scale = (float)sigmoid[bf16_bits(gate[i / hidden])];
    const __bf16 shared = (__bf16)(scale * (float)shared_out[i]);
    output[i] = (__bf16)((float)output[i] + (float)shared);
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
                         fp32_router, NULL, NULL, NULL, NULL);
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
                         fp32_router, codec, NULL, NULL, NULL);
}

int rvv_moe_batch_layer_packed_codec_bf16(
    const __bf16* x, const __bf16* router_weight, const __bf16* w13,
    const __bf16* w2, const __bf16* shared_w13, const __bf16* shared_w2,
    const __bf16* shared_gate, const __bf16* silu, const __bf16* sigmoid,
    __bf16* output, rvv_topk_fn route, long batch, long fp32_router,
    const rvv_expert_packed_codec* matrices) {
  if (!matrices || !codec_supported(&matrices->codec, 2048, 512)) return 0;
  return moe_batch_layer(x, router_weight, w13, w2, shared_w13, shared_w2,
                         shared_gate, silu, sigmoid, output, route, batch,
                         fp32_router, &matrices->codec, matrices, NULL, NULL);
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
                         &matrices->packed_gate, NULL);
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
      &matrices->packed_down);
}
#endif

// The router uses ATen's top-k ordering and softmax rounding through a callback
// on the calling thread. Other workers can finish the shared down projection.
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
  float weights[topk], act[topk * intermediate], expert_out[topk * hidden];
#pragma omp parallel
  {
#pragma omp for schedule(static) nowait
    for (long i = 0; i < experts; ++i) {
      logits[i] = gemv_dot_bf16(x, router_weight + i * hidden, hidden, vl);
    }
#pragma omp for schedule(static)
    for (long i = 0; i < intermediate; ++i) {
      const __bf16 gate =
          gemv_dot_bf16(x, shared_w13 + i * hidden, hidden, vl);
      const __bf16 up = gemv_dot_bf16(
          x, shared_w13 + (intermediate + i) * hidden, hidden, vl);
      shared_act[i] = (__bf16)((float)silu_table[bf16_bits(gate)] * (float)up);
    }
#pragma omp master
    {
      routed_ok =
          select_experts(logits, ids, weights, experts, topk, fp32_router);
      for (long i = 0; i < topk && routed_ok; ++i) {
        if (ids[i] < 0 || ids[i] >= experts) routed_ok = 0;
      }
      shared_scale = sigmoid_table[
          bf16_bits(gemv_dot_bf16(x, shared_gate, hidden, vl))];
    }
#pragma omp for schedule(static)
    for (long i = 0; i < hidden; ++i) {
      shared_down[i] = gemv_dot_bf16(
          shared_act, shared_w2 + i * intermediate, intermediate, vl);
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
