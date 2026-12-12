// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

#pragma once

#include <stdbool.h>
#include <stdint.h>

#include "rvv_moe_codec.h"

enum {
  RVV_PACC_MIN_EXPERT_ROWS = 128,
  RVV_PACC_EXPERT_CPU = 0,
  RVV_PACC_EXPERT_W13 = 1,
  RVV_PACC_EXPERT_W2 = 2,
};

// EVB2 Qwen3.6 layout: packed inputs and W13 use the CPU's K-lane order.
// The callback writes FP32 W13 outputs for selected expert groups. The CPU
// keeps its original SwiGLU, W2, and route-weight accumulation semantics.
typedef long (*rvv_pacc_w13_fn)(void* device, const uint16_t* packed_x,
                                const uint16_t* packed_w13, const int32_t* ids,
                                const int64_t* order, const int64_t* offsets,
                                long groups, float* gate_up, uint8_t* selected);

typedef struct {
  const uint16_t* packed_x;
  const uint16_t* packed_w13;
  const int32_t* ids;
  const int64_t* order;
  const int64_t* offsets;
  long groups;
  float* gate_up;
  uint8_t* selected;
  const rvv_codec_matrix* down;
  float* expert_output;
  void (*swiglu)(float* output, const float* gate_up);
  long min_w2_rows;
  long* w2_groups;
} rvv_pacc_expert_batch;

// Pair the grouped CPU and PACC entries to store W2 rows at positions in
// order. The original entries store W2 rows at the route IDs in order.
typedef long (*rvv_pacc_experts_fn)(void* device, const rvv_pacc_expert_batch* batch);

// The mask selects device experts using the full prefill group's route counts.
typedef long (*rvv_pacc_retained_experts_fn)(void* device,
    const rvv_pacc_expert_batch* batch, const uint8_t* device_experts);

typedef struct {
  uint64_t hits;
  uint64_t fills;
  uint64_t uncached;
  uint64_t capacity_bytes;
} rvv_pacc_w2_cache_counters;

// Per-column BF16 exponents in Qwen's packed W13. An all-zero column has
// minimum 255 and maximum 0.
typedef struct {
  uint8_t minimum[1024];
  uint8_t maximum[1024];
} rvv_pacc_w13_bounds;

typedef void (*rvv_pacc_w13_ready_fn)(void* context, long group);
typedef long (*rvv_pacc_exact_w13_fn)(void* device,
                                     const rvv_pacc_expert_batch* batch,
                                     const uint8_t* eligible,
                                     rvv_pacc_w13_ready_fn ready, void* context);

// Reuse the packed prefill buffers in the fused router and shared-expert path.
// The call borrows the workspace through the end of the OpenMP region.
typedef struct {
  void* device;
  rvv_pacc_exact_w13_fn exact_w13;
  const rvv_pacc_w13_bounds* bounds;
  float* gate_up;
  float* act;
  float* expert_output;
  __bf16* packed_x;
  long w13_groups;
} rvv_pacc_moe_workspace;

#if defined(RVV_TARGET_EVB2)
// The packed input uses the Qwen3.6 layout of 2048 features, top-8 and VLEN128.
long rvv_prepare_exact_w13(
    const __bf16* x, __bf16* packed_x, const int32_t* ids, const int64_t* order,
    const int64_t* offsets, long groups, long m, long minimum, long maximum,
    const rvv_pacc_w13_bounds* bounds, uint8_t* eligible, bool* input_ready);
#endif
