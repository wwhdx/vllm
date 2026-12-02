// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

#include <math.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>

#include <riscv_vector.h>

#include "rvv_moe_packed_kernels.h"
#include "rvv_moe_codec.h"

void rvv_pack_expert_weights_bf16(const __bf16* weight, __bf16* packed,
                                  long experts, long k, long n) {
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
      for (long i = 0; i < k; ++i) {
        // Group K indices by their lane in the row-major dot product.
        const long index = i < vector_k
                               ? i / steps + (i % steps) * accumulators
                               : i;
        const vbfloat16m2_t w =
            __riscv_vlse16_v_bf16m2(src + index, k * sizeof(*src), vl);
        __riscv_vse16_v_bf16m2(dst + i * tile, w, vl);
      }
    }
  }
}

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
  packed_tile(input, weight, gate_up, order, begin, end, topk, hidden,
              2 * intermediate, col, tile, vl, PACKED_MOE_BF16, permuted);
}

static inline void swiglu_column(const float* gate_up, float* act, long column,
                                 long intermediate, long lanes, long steps,
                                 bool permuted) {
  const long lane = permuted && column < lanes * steps
                        ? (column % lanes) * steps + column / lanes
                        : column;
  const float gate = gate_up[column];
  act[lane] = (gate / (1.0f + expf(-gate))) * gate_up[column + intermediate];
}

static inline void project_down_tile(
    const float* act, const __bf16* w2, float* expert_output,
    const int64_t* order, const rvv_codec_matrix* encoded_down, long index,
    long begin, long end, long intermediate, long hidden, long col, long tile,
    bool widen_down, bool permuted) {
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
    packed_tile(act, widened, expert_output, order, begin, end, 1,
                intermediate, hidden, col, tile, vl, PACKED_MOE_FP32_TILE,
                true);
    return;
  }
#if defined(__riscv_zvbb)
  __bf16 decoded[encoded_down ? elements : 1];
  if (encoded_down != NULL) {
    unpack_tile(encoded_down, index, elements, decoded, false);
    weight = decoded;
  }
#endif
  packed_tile(act, weight, expert_output, order, begin, end, 1, intermediate,
              hidden, col, tile, vl, PACKED_MOE_FP32_INPUT, permuted);
}

#if defined(RVV_TARGET_EVB2)
enum { MAX_EXPERT_JOB_ROWS = 64 };

typedef struct {
  long begin;
  long end;
  long expert_rows;
} ExpertJob;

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
#endif

static void moe_packed(
    const __bf16* x, const __bf16* w13, const __bf16* w2, const int32_t* ids,
    const float* weights, __bf16* output, float* gate_up, float* act,
    float* expert_output, const int64_t* order, int64_t* offsets,
    __bf16* packed_x, const rvv_codec_matrix* encoded_down,
    long m, long hidden, long intermediate, long topk) {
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
  const bool widen_down =
      m >= 512 && tile == 16 && intermediate == 512 && packed_x != NULL;
#if defined(RVV_TARGET_EVB2)
  // Real Qwen3.6 prefill routes can send all 1024 tokens to one expert.
  // Bound each job so several cores can work on that expert, while each
  // job keeps its own gate/up, SwiGLU and down intermediates together.
  const bool split_jobs = widen_down && hidden == 2048 && topk == 8 && groups > 0;
  const long job_capacity =
      split_jobs ? groups + assignments / MAX_EXPERT_JOB_ROWS : 1;
  ExpertJob jobs[job_capacity];
  long job_count = 0;
  if (split_jobs) {
    for (long group = 0; group < groups; ++group) {
      const long first = offsets[group], last = offsets[group + 1];
      for (long begin = first; begin < last; begin += MAX_EXPERT_JOB_ROWS) {
        const long end = last - begin < MAX_EXPERT_JOB_ROWS
                             ? last
                             : begin + MAX_EXPERT_JOB_ROWS;
        jobs[job_count++] = (ExpertJob){begin, end, last - first};
      }
    }
    // Dispatch longer jobs first to reduce the tail at the team barrier.
    qsort(jobs, job_count, sizeof(*jobs), compare_expert_jobs);
  }
#endif

#pragma omp parallel
  {
    // Place activations in the same K-lane order as the packed weights.
    if (packed_x != NULL) {
#pragma omp for schedule(static)
      for (long row = 0; row < m; ++row) {
        pack_moe_input_row(x + row * hidden, packed_x + row * hidden, hidden, tile);
      }
    }
#if defined(RVV_TARGET_EVB2)
    if (job_count) {
      // Keep the activation rows for an expert on one worker through both
      // projections. Each job writes only its own route assignments.
#pragma omp for schedule(dynamic, 1)
      for (long work = 0; work < job_count; ++work) {
        const long begin = jobs[work].begin, end = jobs[work].end;
        const long expert = ids[order[begin]];
        for (long blk = 0; blk < gate_blocks; ++blk) {
          const __bf16* weight =
              w13 + (expert * gate_blocks + blk) * hidden * tile;
          project_gate_tile(gate_input, weight, gate_up, order, begin, end,
                            topk, hidden, intermediate, blk * tile, tile,
                            true);
        }
        for (long item = begin; item < end; ++item) {
          const long row = order[item];
          const float* gate = gate_up + row * 2 * intermediate;
          float* activation = act + row * intermediate;
          for (long col = 0; col < intermediate; ++col) {
            swiglu_column(gate, activation, col, intermediate, lanes,
                          act_steps, true);
          }
        }
        for (long blk = 0; blk < down_blocks; ++blk) {
          project_down_tile(act, w2, expert_output, order, encoded_down,
                            expert * down_blocks + blk, begin, end,
                            intermediate, hidden, blk * tile, tile,
                            widen_down, true);
        }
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
      for (long i = 0; i < assignments * intermediate; ++i) {
        const long row = i / intermediate;
        swiglu_column(gate_up + row * 2 * intermediate, act + row * intermediate,
                      i % intermediate, intermediate, lanes, act_steps,
                      packed_x != NULL);
      }

#pragma omp for collapse(2) schedule(dynamic, 4)
      for (long group = 0; group < groups; ++group) {
        for (long blk = 0; blk < down_blocks; ++blk) {
          const long begin = offsets[group], end = offsets[group + 1];
          const long expert = ids[order[begin]];
          project_down_tile(act, w2, expert_output, order, encoded_down,
                            expert * down_blocks + blk, begin, end,
                            intermediate, hidden, blk * tile, tile,
                            widen_down, packed_x != NULL);
        }
      }
    }

    // This pass streams every FP32 expert output. An RVV combine across
    // adjacent channels can keep the current accumulation order per channel.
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
}

void rvv_moe_packed_bf16(
    const __bf16* x, const __bf16* w13, const __bf16* w2, const int32_t* ids,
    const float* weights, __bf16* output, float* gate_up, float* act,
    float* expert_output, const int64_t* order, int64_t* offsets, long m,
    long hidden, long intermediate, long topk) {
  moe_packed(x, w13, w2, ids, weights, output, gate_up, act, expert_output,
             order, offsets, NULL, NULL, m, hidden, intermediate, topk);
}

void rvv_moe_packed_activations_bf16(
    const __bf16* x, const __bf16* w13, const __bf16* w2, const int32_t* ids,
    const float* weights, __bf16* output, float* gate_up, float* act,
    float* expert_output, const int64_t* order, int64_t* offsets,
    __bf16* packed_x, long m, long hidden, long intermediate, long topk) {
  moe_packed(x, w13, w2, ids, weights, output, gate_up, act, expert_output,
             order, offsets, packed_x, NULL, m, hidden, intermediate, topk);
}

#if defined(__riscv_zvbb)
void rvv_moe_packed_down_codec_bf16(
    const __bf16* x, const __bf16* w13, const rvv_codec_matrix* down,
    const int32_t* ids, const float* weights, __bf16* output, float* gate_up,
    float* act, float* expert_output, const int64_t* order, int64_t* offsets,
    __bf16* packed_x, long m, long hidden, long intermediate, long topk) {
  moe_packed(x, w13, NULL, ids, weights, output, gate_up, act, expert_output,
             order, offsets, packed_x, down, m, hidden, intermediate, topk);
}
#endif
