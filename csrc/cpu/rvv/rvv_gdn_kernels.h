// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <unistd.h>

struct rvv_gdn_projection_codec;

// Exclusive token offset in the flattened input and destination state slot.
typedef struct RvvGdnCheckpoint {
  int32_t end;
  int32_t slot;
} RvvGdnCheckpoint;

static inline void rvv_gdn_touch_prefill_output(void* buffer, long bytes) {
  const long page_size = sysconf(_SC_PAGESIZE);
  if (page_size <= 0 || bytes <= 0) return;
  // Strided head/channel tasks can fault on the same fresh output page
  // concurrently. Assign each first write to just one OpenMP worker.
  volatile unsigned char* output = (volatile unsigned char*)buffer;
#pragma omp parallel for schedule(static)
  for (long i = 0; i < bytes; i += page_size) {
    output[i] = 0;
  }
  output[bytes - 1] = 0;
}

void rvv_gdn_conv_decode_tile_bf16(const __bf16* x, const __bf16* weight,
                                   __bf16* history, __bf16* out,
                                   long channel_stride, long time_stride,
                                   size_t vl);

void rvv_gdn_conv_decode_pair_tile_bf16(__bf16* projected, const __bf16* weight,
                                        __bf16* history, __bf16* first_history,
                                        long position_stride,
                                        long channel_stride, long time_stride,
                                        size_t vl);

void rvv_gdn_conv_decode_rows_bf16(__bf16* projected, const __bf16* weight,
                                   __bf16* history_base, const int32_t* slots,
                                   long batch, long row_stride,
                                   long slot_stride, long channel_stride,
                                   long time_stride, size_t vl);

bool rvv_gdn_state_uses_blocks(long width, long tile);
int rvv_gdn_set_blocked_state(int enabled);
int rvv_gdn_reorder_state_slots(float* cache, const int32_t* slots, long count,
                                long capacity, long stride, long heads,
                                long width, int to_key_major);

void rvv_gdn_decode_head_bf16(const __bf16* q, const __bf16* k,
                              const __bf16* value, __bf16 a, __bf16 b,
                              float a_log, __bf16 dt_bias, float* state,
                              __bf16* out, long width, long tile,
                              float query_scale, bool blocked_state);

void rvv_gdn_decode_pair_head_bf16(const __bf16* query0, const __bf16* key0,
                                   const __bf16* value0, const __bf16* query1,
                                   const __bf16* key1, const __bf16* value1,
                                   __bf16 a0, __bf16 b0, __bf16 a1, __bf16 b1,
                                   float a_log, __bf16 dt_bias, float* state,
                                   float* first_state, __bf16* out0,
                                   __bf16* out1, float query_scale,
                                   bool blocked_state);

void rvv_gdn_apply_norm(float* x, const float* inverse, long rows, long width,
                        float scale);

void rvv_gdn_square_bf16(const __bf16* input, float* out, long tokens,
                         long row_width, long stride);

void rvv_gdn_normalize_bf16(const __bf16* input, const float* inverse,
                            float* out, long tokens, long heads, long stride,
                            float scale);

void rvv_rms_norm_gated_bf16(const __bf16* x, const float* gate,
                             const void* weight, __bf16* out, long rows,
                             long width, float epsilon, long fp32_weight);

void rvv_gdn_rms_norm_silu_head_bf16(const __bf16* x, const __bf16* z,
                                     const void* weight, const float* silu,
                                     __bf16* out, long width, float epsilon,
                                     long fp32_weight, size_t lanes);

void rvv_gdn_rms_norm_silu_bf16(const __bf16* x, const __bf16* z,
                                const void* weight, const float* silu,
                                __bf16* out, long tokens, long heads,
                                long width, long z_stride, float epsilon,
                                long fp32_weight);

void rvv_gemma_rms_norm_bf16(const __bf16* x, const __bf16* residual,
                             const void* weight, __bf16* out,
                             __bf16* out_residual, long rows, long width,
                             float epsilon, long fp32_weight);

void rvv_gemma_rms_norm_head_bf16(const __bf16* x, const void* weight,
                                  __bf16* out, long width, float epsilon,
                                  long fp32_weight, size_t lanes);

int rvv_gdn_layer_bf16(const __bf16* x, const __bf16* qkvz_weight,
                       const __bf16* ba_weight, const __bf16* conv_weight,
                       const float* a_log, const __bf16* dt_bias,
                       const void* norm_weight, const __bf16* out_weight,
                       const float* silu, __bf16* conv_cache,
                       float* state_cache, const int32_t* slots, __bf16* output,
                       long hidden, long heads, long value_heads, long width,
                       long slot_count, long conv_slot_stride,
                       long channel_stride, long time_stride,
                       long state_slot_stride, long fp32_norm, float epsilon);

int rvv_gdn_batch_bf16(const __bf16* x, const __bf16* qkvz_weight,
                       const __bf16* ba_weight, const __bf16* conv_weight,
                       const float* a_log, const __bf16* dt_bias,
                       const void* norm_weight, const __bf16* out_weight,
                       const float* silu, __bf16* conv_cache,
                       float* state_cache, const int32_t* slots, __bf16* output,
                       long hidden, long heads, long value_heads, long width,
                       long slot_count, long conv_slot_stride,
                       long channel_stride, long time_stride,
                       long state_slot_stride, long fp32_norm, long batch,
                       float epsilon);

int rvv_gdn_decode_layer_bf16(
    const __bf16* x, const __bf16* qkvz_weight, const __bf16* ba_weight,
    const __bf16* conv_weight, const float* a_log, const __bf16* dt_bias,
    const void* norm_weight, const __bf16* out_weight, const float* silu,
    __bf16* conv_cache, float* state_cache, const int32_t* slots,
    __bf16* output, long hidden, long heads, long value_heads, long width,
    long slot_count, long conv_slot_stride, long channel_stride,
    long time_stride, long state_slot_stride, long fp32_norm, long batch,
    float epsilon, const struct rvv_gdn_projection_codec* projections);

typedef struct RvvGdnDecodeCheckpoint {
  __bf16* conv;
  float* state;
  long conv_stride;
  long state_stride;
} RvvGdnDecodeCheckpoint;

// Each position occupies requests consecutive rows. The caller provides
// disjoint first-position buffers with the same layout within a slot.
int rvv_gdn_decode_pair_bf16(
    const __bf16* x, const __bf16* qkvz_weight, const __bf16* ba_weight,
    const __bf16* conv_weight, const float* a_log, const __bf16* dt_bias,
    const void* norm_weight, const __bf16* out_weight, const float* silu,
    __bf16* conv_cache, float* state_cache, const int32_t* slots,
    __bf16* output, long hidden, long heads, long value_heads, long width,
    long slot_count, long conv_slot_stride, long channel_stride,
    long time_stride, long state_slot_stride, long fp32_norm, long requests,
    float epsilon, const struct rvv_gdn_projection_codec* projections,
    const RvvGdnDecodeCheckpoint* checkpoint);

// Keep both positions in the cache allocation for each request. The input
// slots receive position two, and first_slots receive position one.
int rvv_gdn_decode_pair_slots_bf16(
    const __bf16* x, const __bf16* qkvz_weight, const __bf16* ba_weight,
    const __bf16* conv_weight, const float* a_log, const __bf16* dt_bias,
    const void* norm_weight, const __bf16* out_weight, const float* silu,
    __bf16* conv_cache, float* state_cache, const int32_t* slots,
    __bf16* output, long hidden, long heads, long value_heads, long width,
    long slot_count, long conv_slot_stride, long channel_stride,
    long time_stride, long state_slot_stride, long fp32_norm, long requests,
    float epsilon, const struct rvv_gdn_projection_codec* projections,
    const int32_t* first_slots);

int rvv_gdn_decode_pairs_layout_bf16(
    const __bf16* x, const __bf16* qkvz_weight, const __bf16* ba_weight,
    const __bf16* conv_weight, const float* a_log, const __bf16* dt_bias,
    const void* norm_weight, const __bf16* out_weight, const float* silu,
    __bf16* conv_cache, float* state_cache, const int32_t* slots,
    __bf16* output, long hidden, long heads, long value_heads, long width,
    long slot_count, long conv_slot_stride, long channel_stride,
    long time_stride, long state_slot_stride, long fp32_norm, long requests,
    float epsilon, const struct rvv_gdn_projection_codec* projections,
    const int32_t* first_slots, bool request_major);
