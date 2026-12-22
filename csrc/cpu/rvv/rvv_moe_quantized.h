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

// Instantiated by each weight format after defining its two dot products and
// the number of quantized values stored per byte (RVV_MOE_CODE_DIVISOR).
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
#pragma omp for schedule(runtime)
    for (long unit = 0; unit < groups * intermediate; ++unit) {
      const long group = unit / intermediate;
      const long channel = unit % intermediate;
      const long begin = offsets[group], end = offsets[group + 1];
      const long expert = ids[order[begin]];
      const long gate = expert * 2 * intermediate + channel;
      const long up = gate + intermediate;
      for (long i = begin; i < end; ++i) {
        const long route = order[i];
        const __bf16* input = x + (route / topk) * hidden;
        const float g = dot_quant_bf16(input, w13 + gate * hidden_bytes,
                                       scales13 + gate * hidden_groups, hidden);
        const float u = dot_quant_bf16(input, w13 + up * hidden_bytes,
                                       scales13 + up * hidden_groups, hidden);
        act[route * intermediate + channel] = (g / (1.0f + expf(-g))) * u;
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
      for (long i = begin; i < end; ++i) {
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
