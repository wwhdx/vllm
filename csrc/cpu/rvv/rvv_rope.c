// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include <riscv_vector.h>

#include "rvv_gdn_kernels.h"
#include "rvv_linear_kernels.h"
#include "rvv_moe_codec.h"
#include "rvv_moe_kernels.h"

static inline vfloat32m4_t widen(const __bf16* x, size_t vl) {
  return __riscv_vfwcvtbf16_f_f_v_f32m4(__riscv_vle16_v_bf16m2(x, vl), vl);
}

static inline vfloat32m4_t product_bf16(vfloat32m4_t a, vfloat32m4_t b,
                                       size_t vl) {
  return __riscv_vfwcvtbf16_f_f_v_f32m4(__riscv_vfncvtbf16_f_f_w_bf16m2(
                                          __riscv_vfmul_vv_f32m4(a, b, vl), vl),
                                      vl);
}

static inline void rotate_head_bf16(const __bf16* src, __bf16* dst,
                                    const __bf16* cos, long rotary,
                                    long lanes) {
  const long split = rotary / 2;
  const __bf16* sin = cos + split;
  for (long d = 0; d < split; d += lanes) {
    const size_t vl = split - d < lanes ? split - d : lanes;
    const vfloat32m4_t left = widen(src + d, vl);
    const vfloat32m4_t right = widen(src + split + d, vl);
    const vfloat32m4_t c = widen(cos + d, vl);
    const vfloat32m4_t s = widen(sin + d, vl);
    // The eager BF16 path rounds each product before the add/subtract.
    const vfloat32m4_t l = __riscv_vfsub_vv_f32m4(
        product_bf16(left, c, vl), product_bf16(right, s, vl), vl);
    const vfloat32m4_t r = __riscv_vfadd_vv_f32m4(
        product_bf16(right, c, vl), product_bf16(left, s, vl), vl);
    __riscv_vse16_v_bf16m2(dst + d, __riscv_vfncvtbf16_f_f_w_bf16m2(l, vl), vl);
    __riscv_vse16_v_bf16m2(dst + split + d, __riscv_vfncvtbf16_f_f_w_bf16m2(r, vl), vl);
  }
}

// Text with repeated MRoPE positions can share one cos/sin cache row.
// Return zero before writing output when a token has distinct axis positions.
int rvv_text_rope_bf16(const __bf16* query, const __bf16* key,
                        const __bf16* cache, const int64_t* positions,
                        __bf16* q_out, __bf16* k_out, long tokens, long q_heads,
                        long k_heads, long width, long rotary, long token_stride,
                        long axis_stride, long cache_rows) {
  for (long t = 0; t < tokens; ++t) {
    const int64_t* pos = positions + t * token_stride;
    if (*pos < 0 || *pos >= cache_rows || pos[axis_stride] != *pos ||
        pos[2 * axis_stride] != *pos) {
      return 0;
    }
  }

  const long lanes = (long)__riscv_vsetvlmax_e16m2();
  const long heads = q_heads + k_heads;
#pragma omp parallel for collapse(2) schedule(static) if(tokens * heads * width >= 8192)
  for (long t = 0; t < tokens; ++t) {
    for (long head = 0; head < heads; ++head) {
      const __bf16* cos = cache + positions[t * token_stride] * rotary;
      const long offset = (head < q_heads ? t * q_heads + head
                                         : t * k_heads + head - q_heads) * width;
      const __bf16* src = (head < q_heads ? query : key) + offset;
      __bf16* dst = (head < q_heads ? q_out : k_out) + offset;
      rotate_head_bf16(src, dst, cos, rotary, lanes);
      for (long d = rotary; d < width; d += lanes) {
        const size_t vl = width - d < lanes ? width - d : lanes;
        __riscv_vse16_v_bf16m2(dst + d, __riscv_vle16_v_bf16m2(src + d, vl), vl);
      }
    }
  }
  return 1;
}

static inline void prepare_attention_head(
    const __bf16* qkv, __bf16* dst, const void* q_norm, const void* k_norm,
    const __bf16* cs, long head, long q_heads, long kv_heads, long width,
    long rotary, size_t tile, long fp_q, long fp_k, float q_epsilon,
    float k_epsilon) {
  const long q_size = q_heads * width;
  const long kv_size = kv_heads * width;
  if (head < q_heads) {
    const __bf16* q = qkv + 2 * head * width;
    __bf16* out = dst + head * width;
    rvv_gemma_rms_norm_bf16(q, NULL, q_norm, out, NULL, 1, width,
                            q_epsilon, fp_q);
    rotate_head_bf16(out, out, cs, rotary, tile);
    memcpy(dst + q_size + 2 * kv_size + head * width,
           q + width, width * sizeof(*q));
  } else if (head < q_heads + kv_heads) {
    const long d = (head - q_heads) * width;
    __bf16* out = dst + q_size + d;
    rvv_gemma_rms_norm_bf16(qkv + 2 * q_size + d, NULL, k_norm,
                            out, NULL, 1, width, k_epsilon, fp_k);
    rotate_head_bf16(out, out, cs, rotary, tile);
  } else {
    const long d = (head - q_heads - kv_heads) * width;
    memcpy(dst + q_size + kv_size + d, qkv + 2 * q_size + kv_size + d,
           width * sizeof(*qkv));
  }
}

// Q, K, V and the output gate occupy consecutive spans in each output row.
static int full_attention_input_bf16(
    const __bf16* input, const __bf16* wqkv, const void* q_norm,
    const void* k_norm, const int64_t* positions, const __bf16* cache,
    __bf16* dst, long hidden, long q_heads, long kv_heads, long width,
    long rotary, long cache_rows, long axis_stride, long fp_q, long fp_k,
    float q_epsilon, float k_epsilon, const rvv_codec_matrix* encoded) {
#if !defined(__riscv_zvbb)
  (void)encoded;
#endif
  const long pos = positions[0];
  if (pos < 0 || pos >= cache_rows || positions[axis_stride] != pos ||
      positions[2 * axis_stride] != pos) {
    return 0;
  }
  const long q_size = q_heads * width;
  const long kv_size = kv_heads * width;
  const long qkv_dim = 2 * (q_size + kv_size);
  const size_t tile = __riscv_vsetvlmax_e16m2();
  const __bf16* cs = cache + pos * rotary;
  __bf16 qkv[qkv_dim];
#pragma omp parallel
  {
#pragma omp for schedule(static)
    for (long i = 0; i < qkv_dim; ++i) {
#if defined(__riscv_zvbb)
      if (encoded != NULL) {
        qkv[i] = gemv_dot_bf16_codec(input, rvv_codec_row(encoded, i, hidden), hidden);
        continue;
      }
#endif
      qkv[i] = gemv_dot_bf16(input, wqkv + i * hidden, hidden, tile);
    }
#pragma omp for schedule(static) nowait
    for (long head = 0; head < q_heads + 2 * kv_heads; ++head) {
      prepare_attention_head(qkv, dst, q_norm, k_norm, cs, head, q_heads,
                             kv_heads, width, rotary, tile, fp_q, fp_k,
                             q_epsilon, k_epsilon);
    }
  }
  return 1;
}

int rvv_full_attention_input_bf16(
    const __bf16* input, const __bf16* wqkv, const void* q_norm,
    const void* k_norm, const int64_t* positions, const __bf16* cache,
    __bf16* dst, long hidden, long q_heads, long kv_heads, long width,
    long rotary, long cache_rows, long axis_stride, long fp_q, long fp_k,
    float q_epsilon, float k_epsilon) {
  return full_attention_input_bf16(
      input, wqkv, q_norm, k_norm, positions, cache, dst, hidden, q_heads,
      kv_heads, width, rotary, cache_rows, axis_stride, fp_q, fp_k, q_epsilon,
      k_epsilon, NULL);
}

#if defined(__riscv_zvbb)
int rvv_full_attention_input_codec_bf16(
    const __bf16* input, const __bf16* wqkv, const void* q_norm,
    const void* k_norm, const int64_t* positions, const __bf16* cache,
    __bf16* dst, long hidden, long q_heads, long kv_heads, long width,
    long rotary, long cache_rows, long axis_stride, long fp_q, long fp_k,
    float q_epsilon, float k_epsilon, const rvv_codec_matrix* encoded) {
  return full_attention_input_bf16(
      input, wqkv, q_norm, k_norm, positions, cache, dst, hidden, q_heads,
      kv_heads, width, rotary, cache_rows, axis_stride, fp_q, fp_k, q_epsilon,
      k_epsilon, encoded);
}

int rvv_full_attention_pair_input_bf16(
    const __bf16* input, const __bf16* wqkv, const void* q_norm,
    const void* k_norm, const int64_t* positions, const __bf16* cache,
    __bf16* dst, long hidden, long q_heads, long kv_heads, long width,
    long rotary, long cache_rows, long axis_stride, long fp_q, long fp_k,
    long token_stride, float q_epsilon, float k_epsilon,
    const rvv_codec_matrix* encoded) {
  if (__riscv_vsetvlmax_e16m2() != 16) return 0;
  for (long row = 0; row < 2; ++row) {
    const int64_t* pos = positions + row * token_stride;
    if (*pos < 0 || *pos >= cache_rows || pos[axis_stride] != *pos ||
        pos[2 * axis_stride] != *pos) {
      return 0;
    }
  }

  const long dim = 2 * (q_heads + kv_heads) * width;
  __bf16 qkv[2 * dim];
#pragma omp parallel
  {
#pragma omp for schedule(static)
    for (long col = 0; col < dim; ++col) {
      const PackedRow row = encoded != NULL ? rvv_codec_row(encoded, col, hidden)
                                             : (PackedRow){0};
      const __bf16* raw = encoded == NULL ? wqkv + col * hidden : NULL;
      gemv_dot_bf16_decode_pair(input, raw, row, hidden, qkv + col,
                               qkv + dim + col);
    }
#pragma omp for collapse(2) schedule(static) nowait
    for (long row = 0; row < 2; ++row) {
      for (long head = 0; head < q_heads + 2 * kv_heads; ++head) {
        const __bf16* cs = cache + positions[row * token_stride] * rotary;
        prepare_attention_head(qkv + row * dim, dst + row * dim, q_norm,
                               k_norm, cs, head, q_heads, kv_heads, width,
                               rotary, 16, fp_q, fp_k, q_epsilon, k_epsilon);
      }
    }
  }
  return 1;
}
#endif

int rvv_full_attention_batch_input_bf16(
    const __bf16* input, const __bf16* wqkv, const void* q_norm,
    const void* k_norm, const int64_t* positions, const __bf16* cache,
    __bf16* dst, long hidden, long q_heads, long kv_heads, long width,
    long rotary, long cache_rows, long axis_stride, long fp_q, long fp_k,
    long batch, long token_stride, float q_epsilon, float k_epsilon) {
  if (batch < 2 || batch > RVV_SMALL_BATCH_LIMIT) return 0;
  for (long row = 0; row < batch; ++row) {
    const int64_t* pos = positions + row * token_stride;
    if (*pos < 0 || *pos >= cache_rows || pos[axis_stride] != *pos ||
        pos[2 * axis_stride] != *pos) {
      return 0;
    }
  }
  const long qkv_dim = 2 * (q_heads + kv_heads) * width;
  const long tile = (long)__riscv_vsetvlmax_e16m2();
  const size_t elements = (size_t)batch * qkv_dim;
  // The 384-row QKV scratch alone needs almost 7 MiB.
  __bf16 stack_qkv[batch <= 256 ? elements : 1];
  __bf16* qkv = batch <= 256 ? stack_qkv : malloc(elements * sizeof(*qkv));
  if (qkv == NULL) return 0;
#pragma omp parallel
  {
#pragma omp for schedule(static)
    for (long col = 0; col < qkv_dim; col += tile) {
      gemm_bf16_tile(input, wqkv, qkv, batch, hidden, qkv_dim, col, tile);
    }
#pragma omp for collapse(2) schedule(static) nowait
    for (long row = 0; row < batch; ++row) {
      for (long head = 0; head < q_heads + 2 * kv_heads; ++head) {
        const __bf16* cs = cache + positions[row * token_stride] * rotary;
        prepare_attention_head(
            qkv + row * qkv_dim, dst + row * qkv_dim, q_norm, k_norm, cs, head,
            q_heads, kv_heads, width, rotary, tile, fp_q, fp_k, q_epsilon,
            k_epsilon);
      }
    }
  }
  if (qkv != stack_qkv) free(qkv);
  return 1;
}

static void full_attention_output_bf16(
    const __bf16* attn, const __bf16* gate, const __bf16* weight,
    const __bf16* sigmoid, __bf16* output, long k, long n,
    const rvv_codec_matrix* encoded) {
#if !defined(__riscv_zvbb)
  (void)encoded;
#endif
  const size_t tile = __riscv_vsetvlmax_e16m2();
  __bf16 gated[k];
#pragma omp parallel
  {
#pragma omp for schedule(static)
    for (long i = 0; i < k; ++i) {
      gated[i] = (__bf16)((float)attn[i] * (float)sigmoid[bf16_bits(gate[i])]);
    }
#pragma omp for schedule(static) nowait
    for (long i = 0; i < n; ++i) {
#if defined(__riscv_zvbb)
      if (encoded != NULL) {
        output[i] = gemv_dot_bf16_codec(gated, rvv_codec_row(encoded, i, k), k);
        continue;
      }
#endif
      output[i] = gemv_dot_bf16(gated, weight + i * k, k, tile);
    }
  }
}

void rvv_full_attention_output_bf16(
    const __bf16* attn, const __bf16* gate, const __bf16* weight,
    const __bf16* sigmoid, __bf16* output, long k, long n) {
  full_attention_output_bf16(attn, gate, weight, sigmoid, output, k, n, NULL);
}

#if defined(__riscv_zvbb)
void rvv_full_attention_output_codec_bf16(
    const __bf16* attn, const __bf16* gate, const __bf16* weight,
    const __bf16* sigmoid, __bf16* output, long k, long n,
    const rvv_codec_matrix* encoded) {
  full_attention_output_bf16(attn, gate, weight, sigmoid, output, k, n, encoded);
}

void rvv_full_attention_pair_output_bf16(
    const __bf16* attn, const __bf16* gate, const __bf16* weight,
    const __bf16* sigmoid, __bf16* output, long k, long n, long gate_stride,
    const rvv_codec_matrix* encoded) {
  __bf16 gated[2 * k];
#pragma omp parallel
  {
#pragma omp for collapse(2) schedule(static)
    for (long row = 0; row < 2; ++row) {
      for (long col = 0; col < k; ++col) {
        const __bf16 g = sigmoid[bf16_bits(gate[row * gate_stride + col])];
        gated[row * k + col] = (__bf16)((float)attn[row * k + col] * (float)g);
      }
    }
#pragma omp for schedule(static) nowait
    for (long col = 0; col < n; ++col) {
      const PackedRow row = encoded != NULL ? rvv_codec_row(encoded, col, k)
                                             : (PackedRow){0};
      const __bf16* raw = encoded == NULL ? weight + col * k : NULL;
      gemv_dot_bf16_decode_pair(gated, raw, row, k, output + col,
                               output + n + col);
    }
  }
}
#endif

void rvv_full_attention_batch_output_bf16(
    const __bf16* attn, const __bf16* gate, const __bf16* weight,
    const __bf16* sigmoid, __bf16* output, long k, long n, long batch,
    long gate_stride) {
  const long tile = (long)__riscv_vsetvlmax_e16m2();
  __bf16 gated[batch * k];
#pragma omp parallel
  {
    // Block by row and channel to avoid division in each gate lookup.
    // V160 measured 1.098 to 1.045 ms for gate and GEMM at B64.
#pragma omp for schedule(static)
    for (long i = 0; i < batch * k; ++i) {
      const long g = i / k * gate_stride + i % k;
      gated[i] = (__bf16)((float)attn[i] * (float)sigmoid[bf16_bits(gate[g])]);
    }
#pragma omp for schedule(static) nowait
    for (long col = 0; col < n; col += tile) {
      gemm_bf16_tile(gated, weight, output, batch, k, n, col, tile);
    }
  }
}

// Normalize and rotate each head in one OpenMP team using the packed QKV.
int rvv_prepare_attention_prefill_bf16(
    const __bf16* qkv, const void* q_norm, const void* k_norm,
    const int64_t* positions, const __bf16* cache, __bf16* q_out, __bf16* k_out,
    long tokens, long q_heads, long k_heads, long width, long rotary,
    long cache_rows, long token_stride, long axis_stride, long fp_q, long fp_k,
    float q_epsilon, float k_epsilon) {
  for (long t = 0; t < tokens; ++t) {
    const int64_t* pos = positions + t * token_stride;
    if (*pos < 0 || *pos >= cache_rows || pos[axis_stride] != *pos ||
        pos[2 * axis_stride] != *pos) {
      return 0;
    }
  }
  const long lanes = (long)__riscv_vsetvlmax_e16m2();
  const long q_size = q_heads * width;
  const long k_size = k_heads * width;
  const long stride = 2 * (q_size + k_size);
#pragma omp parallel for collapse(2) schedule(static)
  for (long t = 0; t < tokens; ++t) {
    for (long h = 0; h < q_heads + k_heads; ++h) {
      const __bf16* row = qkv + t * stride;
      const __bf16* cos = cache + positions[t * token_stride] * rotary;
      if (h < q_heads) {
        const __bf16* src = row + 2 * h * width;
        __bf16* dst = q_out + t * q_size + h * width;
        rvv_gemma_rms_norm_head_bf16(src, q_norm, dst, width,
                                    q_epsilon, fp_q, lanes);
        rotate_head_bf16(dst, dst, cos, rotary, lanes);
      } else {
        const long d = (h - q_heads) * width;
        __bf16* dst = k_out + t * k_size + d;
        rvv_gemma_rms_norm_head_bf16(row + 2 * q_size + d, k_norm, dst, width,
                                    k_epsilon, fp_k, lanes);
        rotate_head_bf16(dst, dst, cos, rotary, lanes);
      }
    }
  }
  return 1;
}

// Read the gate in place and multiply by the BF16 sigmoid from the lookup.
void rvv_apply_attention_gate_bf16(
    const __bf16* attention, const __bf16* gate, const uint16_t* sigmoid,
    __bf16* output, long tokens, long heads, long width, long gate_token_stride,
    long gate_head_stride) {
  const long lanes = (long)__riscv_vsetvlmax_e16m2();
#pragma omp parallel for collapse(2) schedule(static)
  for (long t = 0; t < tokens; ++t) {
    for (long h = 0; h < heads; ++h) {
      const long row = (t * heads + h) * width;
      const __bf16* g = gate + t * gate_token_stride + h * gate_head_stride;
      for (long col = 0; col < width; col += lanes) {
        const size_t vl = width - col < lanes ? width - col : lanes;
        const vbfloat16m2_t z = __riscv_vle16_v_bf16m2(g + col, vl);
        const vuint16m2_t bits = __riscv_vreinterpret_v_bf16m2_u16m2(z);
        const vuint32m4_t indices =
            __riscv_vwmulu_vx_u32m4(bits, sizeof(*sigmoid), vl);
        const vuint16m2_t from_table =
            __riscv_vluxei32_v_u16m2(sigmoid, indices, vl);
        // Keep the index and result register groups disjoint on EVB2.
        __asm__ volatile("" : : "vr"(indices), "vr"(from_table));
        const vbfloat16m2_t scale =
            __riscv_vreinterpret_v_u16m2_bf16m2(from_table);
        const vfloat32m4_t result = __riscv_vfmul_vv_f32m4(
            widen(attention + row + col, vl),
            __riscv_vfwcvtbf16_f_f_v_f32m4(scale, vl), vl);
        __riscv_vse16_v_bf16m2(output + row + col,
                              __riscv_vfncvtbf16_f_f_w_bf16m2(result, vl), vl);
      }
    }
  }
}

#if defined(__riscv_zvbb)
// Immutable weights only. Positions, rotary cache, residuals and KV state
// belong to the current step and must never be retained here.
typedef struct {
  const void *input_norm, *post_norm, *qkv, *out, *q_norm, *k_norm;
  const void* moe[6];
  const rvv_expert_tile_codec* experts;
  const rvv_codec_matrix *qkv_codec, *out_codec;
  long fp_input, fp_post, fp_q, fp_k, fp_router;
  float eps_input, eps_post, eps_q, eps_k;
} full_decode_plan;

static int full_decode_begin(
    const full_decode_plan* p, const __bf16* x, const __bf16* residual,
    const int64_t* positions, const __bf16* cache, __bf16* rows,
    __bf16* skip, long batch, long cache_rows, long axis_stride,
    long token_stride, bool verify) {
  if (batch < 1 || batch > (verify ? 16 : 8) || !residual) return 0;
  __bf16 normed[batch * 2048];
  rvv_gemma_rms_norm_bf16(x, residual, p->input_norm, normed, skip,
                          batch, 2048, p->eps_input, p->fp_input);
  if (batch == 1) {
    return full_attention_input_bf16(
        normed, p->qkv, p->q_norm, p->k_norm, positions, cache, rows, 2048,
        16, 2, 256, 64, cache_rows, axis_stride, p->fp_q, p->fp_k,
        p->eps_q, p->eps_k, p->qkv_codec);
  }
  if (verify && batch == 2) {
    return rvv_full_attention_pair_input_bf16(
        normed, p->qkv, p->q_norm, p->k_norm, positions, cache, rows, 2048,
        16, 2, 256, 64, cache_rows, axis_stride, p->fp_q, p->fp_k,
        token_stride, p->eps_q, p->eps_k, p->qkv_codec);
  }
  return rvv_full_attention_batch_input_bf16(
      normed, p->qkv, p->q_norm, p->k_norm, positions, cache, rows, 2048,
      16, 2, 256, 64, cache_rows, axis_stride, p->fp_q, p->fp_k,
      batch, token_stride, p->eps_q, p->eps_k);
}

static int full_decode_end(
    const full_decode_plan* p, const __bf16* attn, const __bf16* rows,
    const __bf16* skip, __bf16* out, __bf16* residual_out,
    const void* const* tables, rvv_topk_fn route, long batch, bool verify) {
  if (batch < 1 || batch > (verify ? 16 : 8)) return -1;
  __bf16 projected[batch * 2048], normed[batch * 2048];
  const __bf16* gate = rows + 5120;
  const bool pair_gemv = verify && batch == 2;
  if (pair_gemv) {
    rvv_full_attention_pair_output_bf16(attn, gate, p->out, tables[2],
                                        projected, 4096, 2048, 9216, p->out_codec);
  } else if (batch == 1) {
    full_attention_output_bf16(attn, gate, p->out, tables[2], projected,
                               4096, 2048, p->out_codec);
  } else {
    rvv_full_attention_batch_output_bf16(attn, gate, p->out, tables[2],
                                         projected, 4096, 2048, batch, 9216);
  }
  rvv_gemma_rms_norm_bf16(projected, skip, p->post_norm, normed, residual_out,
                          batch, 2048, p->eps_post, p->fp_post);
  const void* const* w = p->moe;
  int ok;
#if defined(RVV_TARGET_EVB2)
  if (pair_gemv) {
    ok = rvv_moe_pair_layer_bf16(
        normed, w[0], w[1], w[2], w[3], w[4], w[5], tables[1], tables[2],
        out, route, p->fp_router, &p->experts->compact.packed.codec);
  } else
#endif
  ok = batch == 1 ? rvv_moe_layer_codec_bf16(
            normed, w[0], w[1], w[2], w[3], w[4], w[5], tables[1], tables[2],
            out, route, 2048, 512, 256, 8, p->fp_router, &p->experts->compact.packed.codec)
      : rvv_moe_batch_layer_tile_codec_bf16(
            normed, w[0], w[1], w[2], w[3], w[4], w[5], tables[1], tables[2],
            out, route, batch, p->fp_router, p->experts);
  // KV was updated between begin and end. Resume only the MoE on failure.
  if (!ok) memcpy(out, normed, sizeof(normed));
  return ok;
}

int rvv_full_decode_begin_bf16(
    const full_decode_plan* p, const __bf16* x, const __bf16* residual,
    const int64_t* positions, const __bf16* cache, __bf16* rows,
    __bf16* skip, long batch, long cache_rows, long axis_stride,
    long token_stride) {
  return full_decode_begin(p, x, residual, positions, cache, rows, skip, batch,
                           cache_rows, axis_stride, token_stride, false);
}

int rvv_full_decode_end_bf16(
    const full_decode_plan* p, const __bf16* attn, const __bf16* rows,
    const __bf16* skip, __bf16* out, __bf16* residual_out,
    const void* const* tables, rvv_topk_fn route, long batch) {
  return full_decode_end(p, attn, rows, skip, out, residual_out, tables, route,
                         batch, false);
}

#if defined(RVV_TARGET_EVB2)
int rvv_full_verify_begin_bf16(
    const full_decode_plan* p, const __bf16* x, const __bf16* residual,
    const int64_t* positions, const __bf16* cache, __bf16* rows,
    __bf16* skip, long batch, long cache_rows, long axis_stride,
    long token_stride) {
  return full_decode_begin(p, x, residual, positions, cache, rows, skip, batch,
                           cache_rows, axis_stride, token_stride, true);
}

int rvv_full_verify_end_bf16(
    const full_decode_plan* p, const __bf16* attn, const __bf16* rows,
    const __bf16* skip, __bf16* out, __bf16* residual_out,
    const void* const* tables, rvv_topk_fn route, long batch) {
  return full_decode_end(p, attn, rows, skip, out, residual_out, tables, route,
                         batch, true);
}
#endif
#endif
