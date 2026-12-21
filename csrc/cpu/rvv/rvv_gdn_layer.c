// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

#include <stdlib.h>

#include "rvv_gdn_kernels.h"
#include "rvv_linear_kernels.h"
#include "rvv_moe_codec.h"

#if defined(RVV_TARGET_EVB2)
  #include <omp.h>
#endif

#if defined(__riscv_zvbb)
// The EVB2 codec dispatch below guarantees K is a multiple of 128 and
// tile == 16. Keep FP32 sums live across chunks. A fixed row count removes
// the per-K row tests without keeping two full decoded blocks in registers.
static inline __attribute__((always_inline)) void linear_codec_small(
    const __bf16* x, PackedRow encoded, __bf16* out, long rows, long k,
    long n, __bf16* decoded) {
  vfloat32m4_t c0 = __riscv_vfmv_v_f_f32m4(0.0f, 16);
  vfloat32m4_t c1 = c0, c2 = c0, c3 = c0;
  const uint8_t* src = encoded.payload;
  for (long j = 0; j < k; j += 128) {
    src = unpack_codec_blocks(encoded.headers + j * 16 / RVV_CODEC_BLOCK,
                              src, 128 * 16, decoded, false);
#pragma clang loop unroll_count(4)
    for (long i = 0; i < 128; ++i) {
      const vbfloat16m2_t w = __riscv_vle16_v_bf16m2(decoded + i * 16, 16);
      c0 = __riscv_vfwmaccbf16_vf_f32m4(c0, x[j + i], w, 16);
      c1 = __riscv_vfwmaccbf16_vf_f32m4(c1, x[k + j + i], w, 16);
      if (rows >= 3) {
        c2 = __riscv_vfwmaccbf16_vf_f32m4(c2, x[2 * k + j + i], w, 16);
      }
      if (rows == 4) {
        c3 = __riscv_vfwmaccbf16_vf_f32m4(c3, x[3 * k + j + i], w, 16);
      }
    }
  }
  __riscv_vse16_v_bf16m2(out, __riscv_vfncvtbf16_f_f_w_bf16m2(c0, 16), 16);
  __riscv_vse16_v_bf16m2(out + n, __riscv_vfncvtbf16_f_f_w_bf16m2(c1, 16), 16);
  if (rows >= 3) {
    __riscv_vse16_v_bf16m2(out + 2 * n, __riscv_vfncvtbf16_f_f_w_bf16m2(c2, 16), 16);
  }
  if (rows == 4) {
    __riscv_vse16_v_bf16m2(out + 3 * n, __riscv_vfncvtbf16_f_f_w_bf16m2(c3, 16), 16);
  }
}

static inline void linear_codec_tile(
    const __bf16* x, PackedRow encoded, __bf16* output, long batch, long k,
    long n, long block_k, __bf16* decoded) {
  enum { tile = 16 };
  const uint8_t* src = encoded.payload;
  float partial[16 * tile];
  for (long start = 0; start < k; start += block_k) {
    const long count = k - start < block_k ? k - start : block_k;
    src = unpack_codec_blocks(encoded.headers + start * tile / RVV_CODEC_BLOCK,
                              src, count * tile, decoded, false);
    // Both groups use the same L1 buffer. Keep full FP32 sums between blocks.
    for (long row = 0; row < batch; row += 4) {
      const long rows = batch - row < 4 ? batch - row : 4;
      gemm_bf16_tile_row_block(x + row * k, decoded, output + row * n,
                              k, n, tile, tile, start, start + count, rows,
                              partial + row * tile);
    }
  }
}
#endif

int rvv_gdn_has_chunked_projection_codec(void) {
#if defined(RVV_TARGET_EVB2) && defined(__riscv_zvbb)
  return __riscv_vsetvlmax_e16m2() == 16;
#else
  return 0;
#endif
}

static inline void linear_tile(const __bf16* x, const __bf16* weight,
                               __bf16* output, long batch, long k, long n,
                               long col, long step, long tile,
                               bool prefer_five_rows,
                               const rvv_codec_matrix* encoded, __bf16* decoded,
                               long codec_block_k, bool paired_gemv) {
#if defined(__riscv_zvbb)
  if (paired_gemv) {
    const long end = n - col < step ? n : col + step;
    for (long row = col; row < end; ++row) {
      const PackedRow weights =
          encoded != NULL ? rvv_codec_row(encoded, row, k) : (PackedRow){0};
      const __bf16* raw = encoded == NULL ? weight + row * k : NULL;
      gemv_dot_bf16_decode_pair(x, raw, weights, k, output + row,
                               output + n + row);
    }
    return;
  }
#endif
  if (batch == 1) {
    const long end = n - col < step ? n : col + step;
#if defined(__riscv_zvbb)
    if (encoded != NULL) {
      for (long row = col; row < end; ++row) {
        output[row] = gemv_dot_bf16_codec(x, rvv_codec_row(encoded, row, k), k);
      }
      return;
    }
#endif
    for (long row = col; row < end; ++row) {
      output[row] = gemv_dot_bf16(x, weight + row * k, k, tile);
    }
  } else {
#if defined(__riscv_zvbb)
    if (encoded != NULL && codec_block_k) {
      const PackedRow row = rvv_codec_row(encoded, col / tile, k * tile);
      if (tile == 16 && codec_block_k == 128 && k % 128 == 0) {
        switch (batch) {
          case 2:
            linear_codec_small(x, row, output + col, 2, k, n, decoded);
            return;
          case 3:
            linear_codec_small(x, row, output + col, 3, k, n, decoded);
            return;
          case 4:
            linear_codec_small(x, row, output + col, 4, k, n, decoded);
            return;
        }
      }
      linear_codec_tile(x, row, output + col, batch, k, n, codec_block_k,
                        decoded);
      return;
    }
    const __bf16* packed = packed_bf16_tile(weight, encoded, col / tile, k * tile, decoded);
#else
    const __bf16* packed = weight + col * k;
#endif
    gemm_bf16_tile_rows(x, packed, output, batch, k, n, col, tile, prefer_five_rows);
  }
}

static int gdn_decode_layer(
    const __bf16* x, const __bf16* qkvz_weight, const __bf16* ba_weight,
    const __bf16* conv_weight, const float* a_log, const __bf16* dt_bias,
    const void* norm_weight, const __bf16* out_weight, const float* silu,
    __bf16* conv_cache, float* state_cache, const int32_t* slots, __bf16* output,
    long hidden, long heads, long value_heads, long width, long slot_count,
    long conv_slot_stride, long channel_stride, long time_stride,
    long state_slot_stride, long fp32_norm, long batch, float epsilon,
    const rvv_gdn_projection_codec* projections,
    const RvvGdnDecodeCheckpoint* checkpoint,
    const int32_t* checkpoint_slots, bool request_major) {
  if (batch < 1 || batch > RVV_SMALL_BATCH_LIMIT) return 0;
  if (batch > RVV_DECODE_STACK_ROWS &&
      (hidden != 2048 || heads != 16 || value_heads != 32 || width != 128)) {
    return 0;
  }
  const bool paired = checkpoint != NULL;
  const long requests = paired ? batch / 2 : batch;
  const long pair_stride = request_major ? 1 : requests;
  const bool paired_gemv = paired && requests == 1;
  for (long i = 0; i < requests; ++i) {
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
  const long linear_step = batch == 1 || paired_gemv ? 1 : tile;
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
  const rvv_codec_matrix* qkvz_codec = NULL;
  const rvv_codec_matrix* out_codec = NULL;
  long codec_block_k = 0;
#if defined(__riscv_zvbb)
  if (projections != NULL && requests <= 8 && tile == 16 && hidden == 2048 &&
      projected_dim == 12288 && value_dim == 4096) {
#if defined(RVV_TARGET_EVB2)
    if (requests >= 2 && requests <= 4) codec_block_k = 128;
    if (requests == 8) codec_block_k = 256;
#endif
    if (projections->qkvz.headers != NULL) qkvz_codec = &projections->qkvz;
    if ((requests == 1 || codec_block_k) && projections->out.headers != NULL) {
      out_codec = &projections->out;
    }
  }
#endif
  long decoded_elements = 1;
  if (codec_block_k && (qkvz_codec != NULL || out_codec != NULL)) {
    decoded_elements = codec_block_k * tile;
  } else if (requests > 1 && qkvz_codec != NULL) {
    decoded_elements = hidden * tile;
  }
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
    // Keep a single expanded weight tile per thread and reuse it across rows.
    _Alignas(64) __bf16 decoded[decoded_elements];
#pragma omp for schedule(static) nowait
    for (long col = 0; col < ba_dim; col += linear_step) {
      linear_tile(x, ba_weight, ba, batch, hidden, ba_dim, col, linear_step,
                  tile, false, NULL, NULL, 0, paired_gemv);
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
                  col, tile, tile, prefer_five_rows, qkvz_codec, decoded,
                  codec_block_k, paired_gemv);
      if (col < channels) {
        const size_t vl = channels - col < tile ? channels - col : tile;
        if (paired) {
          for (long seq = 0; seq < requests; ++seq) {
            const long first = request_major ? 2 * seq : seq;
            rvv_gdn_conv_decode_pair_tile_bf16(
                projected + first * projected_dim + col, conv_weight + 4 * col,
                conv_cache + slots[seq] * conv_slot_stride + col * channel_stride,
                checkpoint->conv + checkpoint_slots[seq] * checkpoint->conv_stride +
                    col * channel_stride,
                pair_stride * projected_dim, channel_stride, time_stride, vl);
          }
          continue;
        }
#if defined(RVV_TARGET_EVB2)
        // V156 reduced B64 projection and convolution from ~2.73 to
        // ~2.45 ms per layer. Reuse the four taps across request rows.
        // Batch small rows before the scalar FP32 SiLU loop as well.
        if ((batch <= 4 || batch >= 32) && tile == 16) {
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
    for (long seq = 0; seq < requests; ++seq) {
      for (long head = 0; head < value_heads; ++head) {
        // V270 measured ~62 ms across 30 layers at B64 for recurrence
        // and gating. Blocking FP32 state by value tile keeps both
        // passes through the key rows contiguous.
        const long first = request_major ? 2 * seq : seq;
        const __bf16* row = projected + first * projected_dim;
        const __bf16* q_src = row + (head / head_group) * width;
        const __bf16* value = row + 2 * key_dim + head * width;
        const __bf16* z = row + channels + head * width;
        const __bf16* ba_row = ba + first * ba_dim;
        float* state = state_cache + slots[seq] * state_slot_stride;
        __bf16 core[width];
        const long head_offset = head * width * width;
        if (paired) {
          const long second = first + pair_stride;
          const __bf16* q1 = q_src + pair_stride * projected_dim;
          const __bf16* ba1 = ba + second * ba_dim;
          __bf16 core1[width];
          rvv_gdn_decode_pair_head_bf16(
              q_src, q_src + key_dim, value, q1, q1 + key_dim,
              value + pair_stride * projected_dim, ba_row[value_heads + head],
              ba_row[head], ba1[value_heads + head], ba1[head], a_log[head],
              dt_bias[head], state + head_offset,
              checkpoint->state + checkpoint_slots[seq] * checkpoint->state_stride +
                  head_offset,
              core, core1, scale, blocked_state);
          rvv_gdn_rms_norm_silu_head_bf16(
              core1, z + pair_stride * projected_dim, norm_weight, silu,
              normalized + second * value_dim + head * width, width, epsilon,
              fp32_norm, tile);
        } else {
          rvv_gdn_decode_head_bf16(
              q_src, q_src + key_dim, value, ba_row[value_heads + head],
              ba_row[head], a_log[head], dt_bias[head], state + head_offset,
              core, width, tile, scale, blocked_state);
        }
        rvv_gdn_rms_norm_silu_head_bf16(
            core, z, norm_weight, silu,
            normalized + first * value_dim + head * width, width, epsilon,
            fp32_norm, tile);
      }
    }
    long balanced_cols = hidden;
#if defined(RVV_TARGET_EVB2)
    if (!paired && batch >= 16 && tile == 16 && hidden == 2048 && value_dim == 4096) {
      const long team_cols = omp_get_num_threads() * tile;
      balanced_cols = hidden / team_cols * team_cols;
    }
#endif
#pragma omp for schedule(static) nowait
    for (long col = 0; col < balanced_cols; col += linear_step) {
      linear_tile(normalized, out_weight, output, batch, value_dim, hidden,
                  col, linear_step, tile, prefer_five_rows, out_codec, decoded,
                  codec_block_k, paired_gemv);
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

// Each row is one decode token at a distinct state slot.
int rvv_gdn_decode_layer_bf16(
    const __bf16* x, const __bf16* qkvz_weight, const __bf16* ba_weight,
    const __bf16* conv_weight, const float* a_log, const __bf16* dt_bias,
    const void* norm_weight, const __bf16* out_weight, const float* silu,
    __bf16* conv_cache, float* state_cache, const int32_t* slots, __bf16* output,
    long hidden, long heads, long value_heads, long width, long slot_count,
    long conv_slot_stride, long channel_stride, long time_stride,
    long state_slot_stride, long fp32_norm, long batch, float epsilon,
    const rvv_gdn_projection_codec* projections) {
  return gdn_decode_layer(
      x, qkvz_weight, ba_weight, conv_weight, a_log, dt_bias, norm_weight,
      out_weight, silu, conv_cache, state_cache, slots, output, hidden, heads,
      value_heads, width, slot_count, conv_slot_stride, channel_stride,
      time_stride, state_slot_stride, fp32_norm, batch, epsilon, projections,
      NULL, NULL, false);
}

#if defined(RVV_TARGET_EVB2) && defined(__riscv_zvbb)
static int gdn_decode_pair(
    const __bf16* x, const __bf16* qkvz_weight, const __bf16* ba_weight,
    const __bf16* conv_weight, const float* a_log, const __bf16* dt_bias,
    const void* norm_weight, const __bf16* out_weight, const float* silu,
    __bf16* conv_cache, float* state_cache, const int32_t* slots, __bf16* output,
    long hidden, long heads, long value_heads, long width, long slot_count,
    long conv_slot_stride, long channel_stride, long time_stride,
    long state_slot_stride, long fp32_norm, long requests, float epsilon,
    const rvv_gdn_projection_codec* projections,
    const RvvGdnDecodeCheckpoint* checkpoint, const int32_t* checkpoint_slots,
    bool request_major) {
  const bool conv_layout = (channel_stride == 1 && time_stride == 8192) ||
                           (channel_stride == 3 && time_stride == 1);
  if (requests < 1 || requests > 8 || hidden != 2048 || heads != 16 ||
      value_heads != 32 || width != 128 || __riscv_vsetvlmax_e16m2() != 16 ||
      !conv_layout || conv_slot_stride < 3 * 8192 ||
      state_slot_stride < 32 * 128 * 128 ||
      checkpoint == NULL || checkpoint->conv == NULL || checkpoint->state == NULL ||
      checkpoint->conv_stride < 3 * 8192 ||
      checkpoint->state_stride < 32 * 128 * 128) {
    return 0;
  }
  return gdn_decode_layer(
      x, qkvz_weight, ba_weight, conv_weight, a_log, dt_bias, norm_weight,
      out_weight, silu, conv_cache, state_cache, slots, output, hidden, heads,
      value_heads, width, slot_count, conv_slot_stride, channel_stride,
      time_stride, state_slot_stride, fp32_norm, 2 * requests, epsilon,
      projections, checkpoint, checkpoint_slots, request_major);
}

int rvv_gdn_decode_pair_bf16(
    const __bf16* x, const __bf16* qkvz_weight, const __bf16* ba_weight,
    const __bf16* conv_weight, const float* a_log, const __bf16* dt_bias,
    const void* norm_weight, const __bf16* out_weight, const float* silu,
    __bf16* conv_cache, float* state_cache, const int32_t* slots, __bf16* output,
    long hidden, long heads, long value_heads, long width, long slot_count,
    long conv_slot_stride, long channel_stride, long time_stride,
    long state_slot_stride, long fp32_norm, long requests, float epsilon,
    const rvv_gdn_projection_codec* projections,
    const RvvGdnDecodeCheckpoint* checkpoint) {
  static const int32_t rows[] = {0, 1, 2, 3, 4, 5, 6, 7};
  return gdn_decode_pair(
      x, qkvz_weight, ba_weight, conv_weight, a_log, dt_bias, norm_weight,
      out_weight, silu, conv_cache, state_cache, slots, output, hidden, heads,
      value_heads, width, slot_count, conv_slot_stride, channel_stride,
      time_stride, state_slot_stride, fp32_norm, requests, epsilon, projections,
      checkpoint, rows, false);
}

int rvv_gdn_decode_pairs_layout_bf16(
    const __bf16* x, const __bf16* qkvz_weight, const __bf16* ba_weight,
    const __bf16* conv_weight, const float* a_log, const __bf16* dt_bias,
    const void* norm_weight, const __bf16* out_weight, const float* silu,
    __bf16* conv_cache, float* state_cache, const int32_t* slots, __bf16* output,
    long hidden, long heads, long value_heads, long width, long slot_count,
    long conv_slot_stride, long channel_stride, long time_stride,
    long state_slot_stride, long fp32_norm, long requests, float epsilon,
    const rvv_gdn_projection_codec* projections, const int32_t* first_slots,
    bool request_major) {
  if (requests < 1 || requests > 8 || slots == NULL || first_slots == NULL) {
    return 0;
  }
  for (long i = 0; i < requests; ++i) {
    const int32_t slot = first_slots[i];
    if (slot <= 0 || slot >= slot_count) return 0;
    for (long j = 0; j < requests; ++j) {
      if (slot == slots[j] || (j < i && slot == first_slots[j])) return 0;
    }
  }
  const RvvGdnDecodeCheckpoint checkpoint = {
      conv_cache, state_cache, conv_slot_stride, state_slot_stride,
  };
  return gdn_decode_pair(
      x, qkvz_weight, ba_weight, conv_weight, a_log, dt_bias, norm_weight,
      out_weight, silu, conv_cache, state_cache, slots, output, hidden, heads,
      value_heads, width, slot_count, conv_slot_stride, channel_stride,
      time_stride, state_slot_stride, fp32_norm, requests, epsilon, projections,
      &checkpoint, first_slots, request_major);
}

int rvv_gdn_decode_pair_slots_bf16(
    const __bf16* x, const __bf16* qkvz_weight, const __bf16* ba_weight,
    const __bf16* conv_weight, const float* a_log, const __bf16* dt_bias,
    const void* norm_weight, const __bf16* out_weight, const float* silu,
    __bf16* conv_cache, float* state_cache, const int32_t* slots, __bf16* output,
    long hidden, long heads, long value_heads, long width, long slot_count,
    long conv_slot_stride, long channel_stride, long time_stride,
    long state_slot_stride, long fp32_norm, long requests, float epsilon,
    const rvv_gdn_projection_codec* projections, const int32_t* first_slots) {
  return rvv_gdn_decode_pairs_layout_bf16(
      x, qkvz_weight, ba_weight, conv_weight, a_log, dt_bias, norm_weight,
      out_weight, silu, conv_cache, state_cache, slots, output, hidden, heads,
      value_heads, width, slot_count, conv_slot_stride, channel_stride,
      time_stride, state_slot_stride, fp32_norm, requests, epsilon, projections,
      first_slots, false);
}
#endif

int rvv_gdn_layer_bf16(
    const __bf16* x, const __bf16* qkvz_weight, const __bf16* ba_weight,
    const __bf16* conv_weight, const float* a_log, const __bf16* dt_bias,
    const void* norm_weight, const __bf16* out_weight, const float* silu,
    __bf16* conv_cache, float* state_cache, const int32_t* slots, __bf16* output,
    long hidden, long heads, long value_heads, long width, long slot_count,
    long conv_slot_stride, long channel_stride, long time_stride,
    long state_slot_stride, long fp32_norm, float epsilon) {
  return rvv_gdn_decode_layer_bf16(
      x, qkvz_weight, ba_weight, conv_weight, a_log, dt_bias, norm_weight,
      out_weight, silu, conv_cache, state_cache, slots, output, hidden, heads,
      value_heads, width, slot_count, conv_slot_stride, channel_stride,
      time_stride, state_slot_stride, fp32_norm, 1, epsilon, NULL);
}

int rvv_gdn_batch_bf16(
    const __bf16* x, const __bf16* qkvz_weight, const __bf16* ba_weight,
    const __bf16* conv_weight, const float* a_log, const __bf16* dt_bias,
    const void* norm_weight, const __bf16* out_weight, const float* silu,
    __bf16* conv_cache, float* state_cache, const int32_t* slots, __bf16* output,
    long hidden, long heads, long value_heads, long width, long slot_count,
    long conv_slot_stride, long channel_stride, long time_stride,
    long state_slot_stride, long fp32_norm, long batch, float epsilon) {
  if (batch < 2) return 0;
  return rvv_gdn_decode_layer_bf16(
      x, qkvz_weight, ba_weight, conv_weight, a_log, dt_bias, norm_weight,
      out_weight, silu, conv_cache, state_cache, slots, output, hidden, heads,
      value_heads, width, slot_count, conv_slot_stride, channel_stride,
      time_stride, state_slot_stride, fp32_norm, batch, epsilon, NULL);
}
