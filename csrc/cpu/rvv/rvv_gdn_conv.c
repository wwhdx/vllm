// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

#include <math.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include <riscv_vector.h>

#include "rvv_gdn_kernels.h"

enum conv_output {
  CONV_BF16,
  CONV_FP32,
  CONV_BF16_SILU,
  CONV_FP32_SILU,
};

static inline vfloat32m4_t gdn_conv_four_taps(
    vfloat32m4_t zero, vbfloat16m2_t w0, vbfloat16m2_t w1, vbfloat16m2_t w2,
    vbfloat16m2_t w3, vbfloat16m2_t s0, vbfloat16m2_t s1, vbfloat16m2_t s2,
    vbfloat16m2_t next, size_t vl) {
  vfloat32m4_t sum = __riscv_vfwmaccbf16_vv_f32m4(zero, w0, s0, vl);
  sum = __riscv_vfwmaccbf16_vv_f32m4(sum, w1, s1, vl);
  sum = __riscv_vfwmaccbf16_vv_f32m4(sum, w2, s2, vl);
  return __riscv_vfwmaccbf16_vv_f32m4(sum, w3, next, vl);
}

static inline void gdn_conv_tile(
    const __bf16* x, const __bf16* weight, __bf16* history, void* out,
    long start, long end, long channels, long input_stride, long col,
    long channel_stride, long time_stride, size_t vl, bool has_initial_state,
    enum conv_output output, const uint16_t* silu_table, __bf16* first_history) {
  const long stride_bytes = channel_stride * (long)sizeof(__bf16);
  const __bf16* w = weight + 4 * col;
  const long weight_stride = 4 * (long)sizeof(*weight);
  const vbfloat16m2_t w0 = __riscv_vlse16_v_bf16m2(w, weight_stride, vl);
  const vbfloat16m2_t w1 = __riscv_vlse16_v_bf16m2(w + 1, weight_stride, vl);
  const vbfloat16m2_t w2 = __riscv_vlse16_v_bf16m2(w + 2, weight_stride, vl);
  const vbfloat16m2_t w3 = __riscv_vlse16_v_bf16m2(w + 3, weight_stride, vl);
  const vfloat32m4_t zero = __riscv_vfmv_v_f_f32m4(0.0f, vl);
  vbfloat16m2_t s0 = __riscv_vfncvtbf16_f_f_w_bf16m2(zero, vl);
  vbfloat16m2_t s1 = s0, s2 = s0;
  if (has_initial_state) {
    s0 = __riscv_vlse16_v_bf16m2(history, stride_bytes, vl);
    s1 = __riscv_vlse16_v_bf16m2(history + time_stride, stride_bytes, vl);
    s2 = __riscv_vlse16_v_bf16m2(history + 2 * time_stride, stride_bytes, vl);
  }
  for (long token = start; token < end; ++token) {
    const long pos = token * channels + col;
    const vbfloat16m2_t next =
        __riscv_vle16_v_bf16m2(x + token * input_stride + col, vl);
    vfloat32m4_t sum = gdn_conv_four_taps(zero, w0, w1, w2, w3, s0, s1, s2,
                                         next, vl);
    if (output == CONV_FP32) {
      __riscv_vse32_v_f32m4((float*)out + pos, sum, vl);
    } else if (output == CONV_FP32_SILU) {
      float lanes[vl];
      __riscv_vse32_v_f32m4(lanes, sum, vl);
      for (size_t lane = 0; lane < vl; ++lane) {
        const float val = lanes[lane];
        lanes[lane] = val / (1.0f + expf(-val));
      }
      sum = __riscv_vle32_v_f32m4(lanes, vl);
      __riscv_vse16_v_bf16m2((__bf16*)out + pos,
                            __riscv_vfncvtbf16_f_f_w_bf16m2(sum, vl), vl);
    } else {
      const vbfloat16m2_t bf16 = __riscv_vfncvtbf16_f_f_w_bf16m2(sum, vl);
      if (output == CONV_BF16_SILU) {
        const vuint16m2_t bits = __riscv_vreinterpret_v_bf16m2_u16m2(bf16);
        const vuint32m4_t indexes = __riscv_vwmulu_vx_u32m4(bits, 2, vl);
        const vuint16m2_t activated =
            __riscv_vluxei32_v_u16m2(silu_table, indexes, vl);
        // Overlapping index and result registers faulted on EVB2 prefill.
        // Keep both values live after the gather to force disjoint registers.
        __asm__ volatile("" : : "vr"(indexes), "vr"(activated));
        __riscv_vse16_v_u16m2((uint16_t*)out + pos, activated, vl);
      } else {
        __riscv_vse16_v_bf16m2((__bf16*)out + pos, bf16, vl);
      }
    }
    s0 = s1;
    s1 = s2;
    s2 = next;
    if (first_history != NULL && token == start) {
      __riscv_vsse16_v_bf16m2(first_history, stride_bytes, s0, vl);
      __riscv_vsse16_v_bf16m2(first_history + time_stride, stride_bytes, s1, vl);
      __riscv_vsse16_v_bf16m2(first_history + 2 * time_stride, stride_bytes, s2, vl);
    }
  }
  __riscv_vsse16_v_bf16m2(history, stride_bytes, s0, vl);
  __riscv_vsse16_v_bf16m2(history + time_stride, stride_bytes, s1, vl);
  __riscv_vsse16_v_bf16m2(history + 2 * time_stride, stride_bytes, s2, vl);
}

void rvv_gdn_conv_decode_tile_bf16(
    const __bf16* x, const __bf16* weight, __bf16* history, __bf16* out,
    long channel_stride, long time_stride, size_t vl) {
  gdn_conv_tile(x, weight, history, out, 0, 1, vl, vl, 0, channel_stride,
                time_stride, vl, true, CONV_FP32_SILU, NULL, NULL);
}

void rvv_gdn_conv_decode_pair_tile_bf16(
    __bf16* projected, const __bf16* weight, __bf16* history,
    __bf16* first_history, long position_stride, long channel_stride,
    long time_stride, size_t vl) {
  gdn_conv_tile(projected, weight, history, projected, 0, 2, position_stride,
                position_stride, 0, channel_stride, time_stride, vl, true,
                CONV_FP32_SILU, NULL, first_history);
}

// Each projected row owns a distinct history slot. Keep the taps live
// while convolving the tile, then call scalar expf on its FP32 results.
void rvv_gdn_conv_decode_rows_bf16(
    __bf16* projected, const __bf16* weight, __bf16* history_base,
    const int32_t* slots, long batch, long row_stride, long slot_stride,
    long channel_stride, long time_stride, size_t vl) {
  const vbfloat16m2x4_t taps = __riscv_vlseg4e16_v_bf16m2x4(weight, vl);
  const vbfloat16m2_t w0 = __riscv_vget_v_bf16m2x4_bf16m2(taps, 0);
  const vbfloat16m2_t w1 = __riscv_vget_v_bf16m2x4_bf16m2(taps, 1);
  const vbfloat16m2_t w2 = __riscv_vget_v_bf16m2x4_bf16m2(taps, 2);
  const vbfloat16m2_t w3 = __riscv_vget_v_bf16m2x4_bf16m2(taps, 3);
  const long stride_bytes = channel_stride * (long)sizeof(*history_base);
  const bool interleaved = channel_stride == 3 && time_stride == 1;
  const bool contiguous = channel_stride == 1;
  const vfloat32m4_t zero = __riscv_vfmv_v_f_f32m4(0.0f, vl);
  float sums[batch * vl];
  for (long row = 0; row < batch; ++row) {
    const __bf16* input = projected + row * row_stride;
    __bf16* history = history_base + slots[row] * slot_stride;
    vbfloat16m2_t s0, s1, s2;
    vbfloat16m2x3_t segment;
    if (interleaved) {
      segment = __riscv_vlseg3e16_v_bf16m2x3(history, vl);
      s0 = __riscv_vget_v_bf16m2x3_bf16m2(segment, 0);
      s1 = __riscv_vget_v_bf16m2x3_bf16m2(segment, 1);
      s2 = __riscv_vget_v_bf16m2x3_bf16m2(segment, 2);
    } else if (contiguous) {
      s0 = __riscv_vle16_v_bf16m2(history, vl);
      s1 = __riscv_vle16_v_bf16m2(history + time_stride, vl);
      s2 = __riscv_vle16_v_bf16m2(history + 2 * time_stride, vl);
    } else {
      s0 = __riscv_vlse16_v_bf16m2(history, stride_bytes, vl);
      s1 = __riscv_vlse16_v_bf16m2(history + time_stride, stride_bytes, vl);
      s2 = __riscv_vlse16_v_bf16m2(history + 2 * time_stride, stride_bytes, vl);
    }
    const vbfloat16m2_t next = __riscv_vle16_v_bf16m2(input, vl);
    const vfloat32m4_t sum = gdn_conv_four_taps(
        zero, w0, w1, w2, w3, s0, s1, s2, next, vl);
    __riscv_vse32_v_f32m4(sums + row * vl, sum, vl);
    if (interleaved) {
      segment = __riscv_vset_v_bf16m2_bf16m2x3(segment, 0, s1);
      segment = __riscv_vset_v_bf16m2_bf16m2x3(segment, 1, s2);
      segment = __riscv_vset_v_bf16m2_bf16m2x3(segment, 2, next);
      __riscv_vsseg3e16_v_bf16m2x3(history, segment, vl);
    } else if (contiguous) {
      __riscv_vse16_v_bf16m2(history, s1, vl);
      __riscv_vse16_v_bf16m2(history + time_stride, s2, vl);
      __riscv_vse16_v_bf16m2(history + 2 * time_stride, next, vl);
    } else {
      __riscv_vsse16_v_bf16m2(history, stride_bytes, s1, vl);
      __riscv_vsse16_v_bf16m2(history + time_stride, stride_bytes, s2, vl);
      __riscv_vsse16_v_bf16m2(history + 2 * time_stride, stride_bytes, next, vl);
    }
  }
  for (size_t i = 0; i < batch * vl; ++i) {
    const float value = sums[i];
    sums[i] = value / (1.0f + expf(-value));
  }
  for (long row = 0; row < batch; ++row) {
    const vfloat32m4_t activated = __riscv_vle32_v_f32m4(sums + row * vl, vl);
    __riscv_vse16_v_bf16m2(projected + row * row_stride,
                         __riscv_vfncvtbf16_f_f_w_bf16m2(activated, vl), vl);
  }
}

static void gdn_conv(const __bf16* x, const __bf16* weight, __bf16* state,
                     void* out, const int32_t* offsets, const int32_t* slots,
                     const uint8_t* has_initial_state, long sequences,
                     long channels, long input_stride, long slot_stride,
                     long channel_stride, long time_stride, enum conv_output output,
                     const uint16_t* silu_table) {
  if (offsets) {
    const long start = offsets[0];
    const long rows = offsets[sequences] - start;
    if (rows >= 512) {
      const long element_size = output == CONV_FP32 ? sizeof(float) : sizeof(__bf16);
      const long row_bytes = channels * element_size;
      rvv_gdn_touch_prefill_output((char*)out + start * row_bytes,
                                   rows * row_bytes);
    }
  }
  const long tile = (long)__riscv_vsetvlmax_e16m2();
#pragma omp parallel for collapse(2) schedule(static)
  for (long seq = 0; seq < sequences; ++seq) {
    for (long col = 0; col < channels; col += tile) {
      const long start = offsets ? offsets[seq] : seq;
      const long end = offsets ? offsets[seq + 1] : seq + 1;
      if (start == end) continue;
      const long slot = slots ? slots[seq] : seq;
      const size_t vl = channels - col < tile ? channels - col : tile;
      __bf16* history = state + slot * slot_stride + col * channel_stride;
      const bool initial = has_initial_state ? has_initial_state[seq] : !offsets;
      gdn_conv_tile(x, weight, history, out, start, end, channels, input_stride, col,
                    channel_stride, time_stride, vl, initial, output,
                    silu_table, NULL);
    }
  }
}

// Four-tap depthwise convolution with channels contiguous in input/output.
// The state may be a strided view into a paged cache.
void rvv_gdn_conv_bf16(const __bf16* x, const __bf16* weight, __bf16* state,
                       void* out, const int32_t* offsets, const int32_t* slots,
                       const uint8_t* has_initial_state, long sequences,
                       long channels, long slot_stride, long channel_stride,
                       long time_stride, long fp32_output) {
  gdn_conv(x, weight, state, out, offsets, slots, has_initial_state, sequences,
           channels, channels, slot_stride, channel_stride, time_stride,
           fp32_output ? CONV_FP32 : CONV_BF16, NULL);
}

void rvv_gdn_conv_silu_bf16(
    const __bf16* x, const __bf16* weight, __bf16* state, __bf16* out,
    const int32_t* offsets, const int32_t* slots, const uint8_t* has_initial_state,
    const uint16_t* silu_table, long sequences, long channels, long slot_stride,
    long channel_stride, long time_stride) {
  gdn_conv(x, weight, state, out, offsets, slots, has_initial_state, sequences,
           channels, channels, slot_stride, channel_stride, time_stride,
           offsets ? CONV_BF16_SILU : CONV_FP32_SILU, silu_table);
}

// Prefill QKV can be a channel-contiguous view of the wider QKVZ projection.
void rvv_gdn_conv_silu_strided_bf16(
    const __bf16* x, const __bf16* weight, __bf16* state, __bf16* out,
    const int32_t* offsets, const int32_t* slots, const uint8_t* has_initial_state,
    const uint16_t* silu_table, long sequences, long channels, long input_stride,
    long slot_stride, long channel_stride, long time_stride) {
  gdn_conv(x, weight, state, out, offsets, slots, has_initial_state, sequences,
           channels, input_stride, slot_stride, channel_stride, time_stride,
           CONV_BF16_SILU, silu_table);
}
