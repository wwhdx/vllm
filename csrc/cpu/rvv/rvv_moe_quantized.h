// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

#pragma once

#include <limits.h>
#include <math.h>
#include <stdint.h>

#include <omp.h>
#include <riscv_vector.h>

int rvv_moe_sort_routes(const int32_t* ids, int64_t* order, long assignments,
                        long experts);

#ifndef RVV_MOE_MIN_PAIRED_TOKENS
  #define RVV_MOE_MIN_PAIRED_TOKENS 1
#endif

#ifdef RVV_MOE_STAGE_F32_INPUT
typedef float ProjectionInput;
  #define dot_quant_input dot_quant_f32
  #define dot_quant_input_pair dot_quant_f32_pair
#else
typedef __bf16 ProjectionInput;
  #define dot_quant_input dot_quant_bf16
  #define dot_quant_input_pair dot_quant_bf16_pair
#endif

static inline float quantized_swiglu(float gate, float up) {
  return (gate / (1.0f + expf(-gate))) * up;
}

// Each format supplies dot products and the number of values per byte.
// Paired and four-input dots reuse a weight row across inputs. Fused gate/up
// reuses one input in the last or only assignment of an expert group.
static int run_quantized_moe(const __bf16* x, const uint8_t* w13,
                             const float* scales13, const uint8_t* w2,
                             const float* scales2, const int32_t* ids,
                             const float* weights, __bf16* output, float* act,
                             float* expert_output, int64_t* order,
                             int64_t* offsets, long tokens, long hidden,
                             long intermediate, long topk, long experts) {
  enum { group_size = 32 };
  if (!x || !w13 || !scales13 || !w2 || !scales2 || !ids || !weights ||
      !output || !act || !expert_output || !order || !offsets || tokens <= 0 ||
      topk <= 0 || experts <= 0 || hidden <= 0 || intermediate <= 0 ||
      hidden % group_size != 0 || intermediate % group_size != 0 ||
      intermediate > LONG_MAX / 2 / experts / hidden ||
      tokens > LONG_MAX / topk / hidden ||
      tokens > LONG_MAX / topk / intermediate) {
    return 0;
  }

  const long assignments = tokens * topk;
  if (!rvv_moe_sort_routes(ids, order, assignments, experts)) return 0;
  long groups = 0;
  for (long i = 0; i < assignments;) {
    offsets[groups++] = i;
    const int32_t expert = ids[order[i++]];
    while (i < assignments && ids[order[i]] == expert) ++i;
  }
  offsets[groups] = assignments;

  const long hidden_bytes = hidden / RVV_MOE_CODE_DIVISOR;
  const long intermediate_bytes = intermediate / RVV_MOE_CODE_DIVISOR;
  const long hidden_groups = hidden / group_size;
  const long intermediate_groups = intermediate / group_size;
  omp_sched_t previous_schedule;
  int previous_chunk;
  omp_get_schedule(&previous_schedule, &previous_chunk);
  omp_set_schedule(tokens == 1 ? omp_sched_static : omp_sched_dynamic,
                   tokens == 1 ? 0 : 16);
#pragma omp parallel
  {
#ifdef RVV_MOE_STAGE_F32_INPUT
    const ProjectionInput* projection_input = expert_output;
    const long input_elements = tokens * hidden;
    // Down projection output scratch is unused until after gate/up finishes.
  #pragma omp for schedule(static)
    for (long i = 0; i < input_elements; i += group_size) {
      const vbfloat16m4_t input = __riscv_vle16_v_bf16m4(x + i, group_size);
      __riscv_vse32_v_f32m8(expert_output + i,
                            __riscv_vfwcvtbf16_f_f_v_f32m8(input, group_size),
                            group_size);
    }
#else
    const ProjectionInput* projection_input = x;
#endif
#pragma omp for schedule(runtime)
    for (long unit = 0; unit < groups * intermediate; ++unit) {
      const long group = unit / intermediate;
      const long channel = unit % intermediate;
      const long begin = offsets[group], end = offsets[group + 1];
      const long expert = ids[order[begin]];
      const long gate = expert * 2 * intermediate + channel;
      const long up = gate + intermediate;
      const uint8_t* gate_codes = w13 + gate * hidden_bytes;
      const uint8_t* up_codes = w13 + up * hidden_bytes;
      const float* gate_scales = scales13 + gate * hidden_groups;
      const float* up_scales = scales13 + up * hidden_groups;
      long i = begin;
#ifdef RVV_MOE_FOUR_DOTS
      for (; i + 3 < end; i += 4) {
        const ProjectionInput* inputs[4];
        for (long j = 0; j < 4; ++j) {
          inputs[j] = projection_input + (order[i + j] / topk) * hidden;
        }
        float g[4], u[4];
        dot_quant_f32_quad(inputs[0], inputs[1], inputs[2], inputs[3],
                           gate_codes, gate_scales, hidden, g, g + 1, g + 2,
                           g + 3);
        dot_quant_f32_quad(inputs[0], inputs[1], inputs[2], inputs[3], up_codes,
                           up_scales, hidden, u, u + 1, u + 2, u + 3);
        for (long j = 0; j < 4; ++j) {
          act[order[i + j] * intermediate + channel] =
              quantized_swiglu(g[j], u[j]);
        }
      }
#endif
#ifdef RVV_MOE_PAIRED_DOTS
      for (; tokens >= RVV_MOE_MIN_PAIRED_TOKENS && i + 1 < end; i += 2) {
        const long r0 = order[i], r1 = order[i + 1];
        const ProjectionInput* x0 = projection_input + (r0 / topk) * hidden;
        const ProjectionInput* x1 = projection_input + (r1 / topk) * hidden;
        float g0, g1, u0, u1;
        dot_quant_input_pair(x0, x1, gate_codes, gate_scales, hidden, &g0, &g1);
        dot_quant_input_pair(x0, x1, up_codes, up_scales, hidden, &u0, &u1);
        act[r0 * intermediate + channel] = quantized_swiglu(g0, u0);
        act[r1 * intermediate + channel] = quantized_swiglu(g1, u1);
      }
#endif
      for (; i < end; ++i) {
        const long route = order[i];
        const ProjectionInput* input =
            projection_input + (route / topk) * hidden;
#ifdef RVV_MOE_FUSED_GATE_UP
        float g, u;
        dot_quant_gate_up(input, gate_codes, gate_scales, up_codes, up_scales,
                          hidden, &g, &u);
#else
        const float g = dot_quant_input(input, gate_codes, gate_scales, hidden);
        const float u = dot_quant_input(input, up_codes, up_scales, hidden);
#endif
        act[route * intermediate + channel] = quantized_swiglu(g, u);
      }
    }
#pragma omp for schedule(runtime)
    for (long unit = 0; unit < groups * hidden; ++unit) {
      const long group = unit / hidden;
      const long channel = unit % hidden;
      const long begin = offsets[group], end = offsets[group + 1];
      const long expert = ids[order[begin]];
      const long row = expert * hidden + channel;
      const uint8_t* codes = w2 + row * intermediate_bytes;
      const float* scales = scales2 + row * intermediate_groups;
      long i = begin;
#ifdef RVV_MOE_FOUR_DOTS
      for (; i + 3 < end; i += 4) {
        const long r0 = order[i], r1 = order[i + 1];
        const long r2 = order[i + 2], r3 = order[i + 3];
        dot_quant_f32_quad(act + r0 * intermediate, act + r1 * intermediate,
                           act + r2 * intermediate, act + r3 * intermediate,
                           codes, scales, intermediate,
                           expert_output + r0 * hidden + channel,
                           expert_output + r1 * hidden + channel,
                           expert_output + r2 * hidden + channel,
                           expert_output + r3 * hidden + channel);
      }
#endif
#ifdef RVV_MOE_PAIRED_DOTS
      for (; tokens >= RVV_MOE_MIN_PAIRED_TOKENS && i + 1 < end; i += 2) {
        const long r0 = order[i], r1 = order[i + 1];
        dot_quant_f32_pair(act + r0 * intermediate, act + r1 * intermediate,
                           codes, scales, intermediate,
                           expert_output + r0 * hidden + channel,
                           expert_output + r1 * hidden + channel);
      }
#endif
      for (; i < end; ++i) {
        const long route = order[i];
        expert_output[route * hidden + channel] = dot_quant_f32(
            act + route * intermediate, codes, scales, intermediate);
      }
    }

    const long lanes = (long)__riscv_vsetvlmax_e32m4();
#pragma omp for collapse(2) schedule(static)
    for (long row = 0; row < tokens; ++row) {
      for (long col = 0; col < hidden; col += lanes) {
        const size_t vl = hidden - col < lanes ? hidden - col : lanes;
        vfloat32m4_t sum = __riscv_vfmv_v_f_f32m4(0.0f, vl);
        for (long k = 0; k < topk; ++k) {
          const long route = row * topk + k;
          const vfloat32m4_t value =
              __riscv_vle32_v_f32m4(expert_output + route * hidden + col, vl);
          sum = __riscv_vfmacc_vf_f32m4(sum, weights[route], value, vl);
        }
        __riscv_vse16_v_bf16m2(output + row * hidden + col,
                               __riscv_vfncvtbf16_f_f_w_bf16m2(sum, vl), vl);
      }
    }
  }
  omp_set_schedule(previous_schedule, previous_chunk);
  return 1;
}

#undef dot_quant_input
#undef dot_quant_input_pair
