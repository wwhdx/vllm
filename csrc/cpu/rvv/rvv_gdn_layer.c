// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

#include <stdlib.h>

#include "rvv_gdn_kernels.h"
#include "rvv_linear_kernels.h"

#if defined(RVV_TARGET_EVB2)
  #include <omp.h>
#endif

static inline void linear_tile(const __bf16* x, const __bf16* weight,
                               __bf16* output, long batch, long k, long n,
                               long col, long step, long tile,
                               bool prefer_five_rows) {
  if (batch == 1) {
    const long end = n - col < step ? n : col + step;
    for (long row = col; row < end; ++row) {
      output[row] = gemv_dot_bf16(x, weight + row * k, k, tile);
    }
  } else {
    gemm_bf16_tile_rows(x, weight + col * k, output, batch, k, n, col, tile,
                       prefer_five_rows);
  }
}

// Each row is one decode token at a distinct state slot. Use the same
// accumulation order as the separate single-row or packed projections.
static int gdn_layer_bf16(
    const __bf16* x, const __bf16* qkvz_weight, const __bf16* ba_weight,
    const __bf16* conv_weight, const float* a_log, const __bf16* dt_bias,
    const void* norm_weight, const __bf16* out_weight, const float* silu,
    __bf16* conv_cache, float* state_cache, const int32_t* slots, __bf16* output,
    long hidden, long heads, long value_heads, long width, long slot_count,
    long conv_slot_stride, long channel_stride, long time_stride,
    long state_slot_stride, long fp32_norm, long batch, float epsilon) {
  for (long i = 0; i < batch; ++i) {
    if (slots[i] <= 0 || slots[i] >= slot_count) return 0;
    for (long j = 0; j < i; ++j) {
      if (slots[i] == slots[j]) return 0;
    }
  }
  const long key_dim = heads * width;
  const long value_dim = value_heads * width;
  const long channels = 2 * key_dim + value_dim;
  const long projected_dim = channels + value_dim;
  const long ba_dim = 2 * value_heads;
  const long head_group = value_heads / heads;
  const long tile = (long)__riscv_vsetvlmax_e16m2();
  const bool blocked_state = rvv_gdn_state_uses_blocks(width, tile);
  const long linear_step = batch == 1 ? 1 : tile;
  const float scale = (float)(1.0 / sqrt((double)width));
#if defined(RVV_TARGET_EVB2)
  const bool qwen36_qkvz = tile == 16 && hidden == 2048 &&
                          projected_dim == 12288 && value_dim == 4096;
  // V286 saved 9–13 ms across 30 QKVZ projections and convolutions at
  // 80–112 requests. Reuse each packed weight load across five rows.
  const bool prefer_five_rows = batch >= 80 && batch < 128 && qwen36_qkvz;
  const bool interleave_qkvz = batch >= 128 && qwen36_qkvz;
#else
  const bool prefer_five_rows = false;
  const bool interleave_qkvz = false;
#endif
  const size_t projected_count = (size_t)batch * projected_dim;
  const size_t ba_count = (size_t)batch * ba_dim;
  const size_t elements = projected_count + ba_count + (size_t)batch * value_dim;
  // At 256 rows this workspace takes 8 MiB, in addition to the
  // decoder's normalization buffers on the same stack.
  const bool heap = batch > 128;
  __bf16 stack_space[heap ? 1 : elements];
  __bf16* workspace = heap ? malloc(elements * sizeof(*workspace)) : stack_space;
  if (workspace == NULL) return 0;
  __bf16* projected = workspace;
  __bf16* ba = projected + projected_count;
  __bf16* normalized = ba + ba_count;
#pragma omp parallel
  {
#pragma omp for schedule(static) nowait
    for (long col = 0; col < ba_dim; col += linear_step) {
      linear_tile(x, ba_weight, ba, batch, hidden, ba_dim, col, linear_step,
                  tile, false);
    }
#pragma omp for schedule(static)
    for (long offset = 0; offset < projected_dim; offset += tile) {
      long col = offset;
      if (interleave_qkvz) {
        // Mix two QKV tiles with one Z tile to distribute convolution work.
        const long index = offset / tile;
        const long group = (index / 3) * tile;
        const long part = index % 3;
        col = part == 2 ? channels + group : 2 * group + part * tile;
      }
      linear_tile(x, qkvz_weight, projected, batch, hidden, projected_dim,
                  col, tile, tile, prefer_five_rows);
      if (col < channels) {
        const size_t vl = channels - col < tile ? channels - col : tile;
#if defined(RVV_TARGET_EVB2)
        // V156 reduced B64 projection and convolution from ~2.73 to
        // ~2.45 ms per layer. Reuse the four taps across request rows.
        if (batch >= 32 && tile == 16) {
          rvv_gdn_conv_decode_rows_bf16(
              projected + col, conv_weight + 4 * col,
              conv_cache + col * channel_stride, slots, batch, projected_dim,
              conv_slot_stride, channel_stride, time_stride, vl);
          continue;
        }
#endif
        for (long seq = 0; seq < batch; ++seq) {
          __bf16* dst = projected + seq * projected_dim + col;
          __bf16* conv_state = conv_cache + slots[seq] * conv_slot_stride;
          rvv_gdn_conv_decode_tile_bf16(
              dst, conv_weight + 4 * col, conv_state + col * channel_stride,
              dst, channel_stride, time_stride, vl);
        }
      }
    }
#pragma omp for collapse(2) schedule(static)
    for (long seq = 0; seq < batch; ++seq) {
      for (long head = 0; head < value_heads; ++head) {
        // V270 measured ~62 ms across 30 layers at B64 for recurrence
        // and gating. Blocking FP32 state by value tile keeps both
        // passes through the key rows contiguous.
        const __bf16* row = projected + seq * projected_dim;
        const __bf16* q_src = row + (head / head_group) * width;
        const __bf16* value = row + 2 * key_dim + head * width;
        const __bf16* z = row + channels + head * width;
        const __bf16* ba_row = ba + seq * ba_dim;
        float* state = state_cache + slots[seq] * state_slot_stride;
        float norm_gate[width];
        __bf16 core[width];
        rvv_gdn_decode_head_bf16(
            q_src, q_src + key_dim, value, ba_row[value_heads + head],
            ba_row[head], a_log[head], dt_bias[head], state + head * width * width,
            core, width, tile, scale, blocked_state);
        // Z is BF16, and RMSNormGated applies SiLU in FP32.
        for (long i = 0; i < width; i += tile) {
          const size_t vl = width - i < tile ? width - i : tile;
          const vbfloat16m2_t values = __riscv_vle16_v_bf16m2(z + i, vl);
          const vuint16m2_t bits = __riscv_vreinterpret_v_bf16m2_u16m2(values);
          const vuint32m4_t indexes =
              __riscv_vwmulu_vx_u32m4(bits, sizeof(*silu), vl);
          const vfloat32m4_t activated =
              __riscv_vluxei32_v_f32m4(silu, indexes, vl);
          // Keep the groups disjoint. The overlapping gather faulted on EVB2.
          __asm__ volatile("" : : "vr"(indexes), "vr"(activated));
          __riscv_vse32_v_f32m4(norm_gate + i, activated, vl);
        }
        rvv_rms_norm_gated_bf16(
            core, norm_gate, norm_weight,
            normalized + seq * value_dim + head * width, 1, width, epsilon,
            fp32_norm);
      }
    }
    long balanced_cols = hidden;
#if defined(RVV_TARGET_EVB2)
    if (batch >= 16 && tile == 16 && hidden == 2048 && value_dim == 4096) {
      const long team_cols = omp_get_num_threads() * tile;
      balanced_cols = hidden / team_cols * team_cols;
    }
#endif
#pragma omp for schedule(static) nowait
    for (long col = 0; col < balanced_cols; col += linear_step) {
      linear_tile(normalized, out_weight, output, batch, value_dim, hidden,
                  col, linear_step, tile, prefer_five_rows);
    }
#if defined(RVV_TARGET_EVB2)
    if (balanced_cols < hidden) {
      // With 31 threads, four of the 128 output tiles add a fifth tile
      // to some workers. Split those four tiles across request rows.
      enum { row_block = 8 };
#pragma omp for collapse(2) schedule(static) nowait
      for (long row = 0; row < batch; row += row_block) {
        for (long col = balanced_cols; col < hidden; col += tile) {
          const long rows = batch - row < row_block ? batch - row : row_block;
          gemm_bf16_tile(normalized + row * value_dim, out_weight,
                         output + row * hidden, rows, value_dim, hidden, col,
                         tile);
        }
      }
    }
#endif
  }
  if (heap) free(workspace);
  return 1;
}

int rvv_gdn_layer_bf16(
    const __bf16* x, const __bf16* qkvz_weight, const __bf16* ba_weight,
    const __bf16* conv_weight, const float* a_log, const __bf16* dt_bias,
    const void* norm_weight, const __bf16* out_weight, const float* silu,
    __bf16* conv_cache, float* state_cache, const int32_t* slots, __bf16* output,
    long hidden, long heads, long value_heads, long width, long slot_count,
    long conv_slot_stride, long channel_stride, long time_stride,
    long state_slot_stride, long fp32_norm, float epsilon) {
  return gdn_layer_bf16(
      x, qkvz_weight, ba_weight, conv_weight, a_log, dt_bias, norm_weight,
      out_weight, silu, conv_cache, state_cache, slots, output, hidden, heads,
      value_heads, width, slot_count, conv_slot_stride, channel_stride,
      time_stride, state_slot_stride, fp32_norm, 1, epsilon);
}

int rvv_gdn_batch_bf16(
    const __bf16* x, const __bf16* qkvz_weight, const __bf16* ba_weight,
    const __bf16* conv_weight, const float* a_log, const __bf16* dt_bias,
    const void* norm_weight, const __bf16* out_weight, const float* silu,
    __bf16* conv_cache, float* state_cache, const int32_t* slots, __bf16* output,
    long hidden, long heads, long value_heads, long width, long slot_count,
    long conv_slot_stride, long channel_stride, long time_stride,
    long state_slot_stride, long fp32_norm, long batch, float epsilon) {
  if (batch < 2 || batch > RVV_SMALL_BATCH_LIMIT) return 0;
  // Bound the projected tensor size for EVB2's wider decode batches.
  if (batch > RVV_DECODE_STACK_ROWS &&
      (hidden != 2048 || heads != 16 || value_heads != 32 || width != 128)) {
    return 0;
  }
  return gdn_layer_bf16(
      x, qkvz_weight, ba_weight, conv_weight, a_log, dt_bias, norm_weight,
      out_weight, silu, conv_cache, state_cache, slots, output, hidden, heads,
      value_heads, width, slot_count, conv_slot_stride, channel_stride,
      time_stride, state_slot_stride, fp32_norm, batch, epsilon);
}
