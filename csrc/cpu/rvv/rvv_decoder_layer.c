// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

#include <stdlib.h>
#include <string.h>

#include "rvv_gdn_kernels.h"
#include "rvv_linear_kernels.h"
#include "rvv_moe_kernels.h"

typedef struct {
  const void* const* norm;
  const void* const* gdn;
  const void* const* moe;
  __bf16* conv;
  float* state;
  long slot_count, conv_stride, conv_channels, conv_time, state_stride;
  long fp_input, fp_post, fp_gate, fp_router;
  float eps_input, eps_post, eps_gate;
} decoder_plan;

static int decode_block(
    const __bf16* x, const __bf16* residual, __bf16* out, __bf16* residual_out,
    const decoder_plan* p, const void* const* tables, const int32_t* slots,
    rvv_topk_fn route, long batch, const rvv_expert_codec* codec,
    const rvv_expert_packed_codec* matrices,
    const rvv_expert_compact_codec* compact,
    const rvv_expert_tile_codec* tiles,
    const rvv_gdn_projection_codec* projections, __bf16* workspace,
    const int32_t* first_slots) {
  const long hidden = 2048;
  const void* const* gdn = p->gdn;
  const void* const* moe = p->moe;
  const size_t elements = (size_t)batch * hidden;
  __bf16* normed = workspace;
  __bf16* residual_input = workspace + elements;
  __bf16* attention = workspace + 2 * elements;
  rvv_gemma_rms_norm_bf16(x, residual, p->norm[0], normed, residual_input,
                          batch, hidden, p->eps_input, p->fp_input);
  int updated;
#if defined(RVV_TARGET_EVB2) && defined(__riscv_zvbb)
  if (first_slots != NULL) {
    updated = rvv_gdn_decode_pairs_layout_bf16(
        normed, gdn[0], gdn[1], gdn[2], gdn[3], gdn[4], gdn[5], gdn[6],
        tables[0], p->conv, p->state, slots, attention, hidden, 16, 32, 128,
        p->slot_count, p->conv_stride, p->conv_channels, p->conv_time,
        p->state_stride, p->fp_gate, batch / 2, p->eps_gate, projections,
        first_slots, true);
  } else
#else
  (void)first_slots;
#endif
  updated = rvv_gdn_decode_layer_bf16(
      normed, gdn[0], gdn[1], gdn[2], gdn[3], gdn[4], gdn[5], gdn[6],
      tables[0], p->conv, p->state, slots, attention, hidden, 16, 32, 128,
      p->slot_count, p->conv_stride, p->conv_channels, p->conv_time,
      p->state_stride, p->fp_gate, batch, p->eps_gate, projections);
  if (!updated) return 0;
  rvv_gemma_rms_norm_bf16(
      attention, residual ? residual_input : x, p->norm[1], normed, residual_out,
      batch, hidden, p->eps_post, p->fp_post);
  int routed;
#if defined(RVV_TARGET_EVB2) && defined(__riscv_zvbb)
  if (first_slots != NULL && batch == 2) {
    routed = rvv_moe_pair_layer_bf16(
        normed, moe[0], moe[1], moe[2], moe[3], moe[4], moe[5], tables[1],
        tables[2], out, route, p->fp_router, codec);
  } else
#endif
#if defined(__riscv_zvbb)
  if (codec != NULL) {
    if (batch == 1) {
      routed = rvv_moe_layer_codec_bf16(
          normed, moe[0], moe[1], moe[2], moe[3], moe[4], moe[5], tables[1],
          tables[2], out, route, hidden, 512, 256, 8, p->fp_router, codec);
    } else if (tiles != NULL) {
      routed = rvv_moe_batch_layer_tile_codec_bf16(
          normed, moe[0], moe[1], moe[2], moe[3], moe[4], moe[5], tables[1],
          tables[2], out, route, batch, p->fp_router, tiles);
    } else if (compact != NULL) {
      routed = rvv_moe_batch_layer_compact_codec_bf16(
          normed, moe[0], moe[1], moe[2], moe[3], moe[4], moe[5], tables[1],
          tables[2], out, route, batch, p->fp_router, compact);
    } else if (matrices != NULL) {
      routed = rvv_moe_batch_layer_packed_codec_bf16(
          normed, moe[0], moe[1], moe[2], moe[3], moe[4], moe[5], tables[1],
          tables[2], out, route, batch, p->fp_router, matrices);
    } else {
      routed = rvv_moe_batch_layer_codec_bf16(
          normed, moe[0], moe[1], moe[2], moe[3], moe[4], moe[5], tables[1],
          tables[2], out, route, batch, p->fp_router, codec);
    }
  } else
#else
  (void)codec;
  (void)matrices;
  (void)compact;
  (void)tiles;
#endif
  {
    routed = batch == 1
      ? rvv_moe_layer_bf16(
            normed, moe[0], moe[1], moe[2], moe[3], moe[4], moe[5], tables[1],
            tables[2], out, route, hidden, 512, 256, 8, p->fp_router)
      : rvv_moe_batch_layer_bf16(
            normed, moe[0], moe[1], moe[2], moe[3], moe[4], moe[5], tables[1],
            tables[2], out, route, batch, p->fp_router);
  }
  if (!routed) {
    // GDN has committed recurrent state. Resume at MoE with its normalized input.
    memcpy(out, normed, elements * sizeof(*normed));
    return 2;
  }
  return 1;
}

int rvv_gdn_moe_decoder_bf16(
    const __bf16* x, const __bf16* residual, __bf16* out, __bf16* residual_out,
    const void* const* norm, const void* const* gdn, const void* const* moe,
    const void* const* tables, const int32_t* slot, __bf16* conv, float* state,
    rvv_topk_fn route, long slot_count, long conv_stride, long conv_channels,
    long conv_time, long state_stride, long fp_input, long fp_post,
    long fp_gate, long fp_router, float eps_input, float eps_post,
    float eps_gate) {
  const decoder_plan plan = {
      norm, gdn, moe, conv, state, slot_count, conv_stride, conv_channels,
      conv_time, state_stride, fp_input, fp_post, fp_gate, fp_router,
      eps_input, eps_post, eps_gate,
  };
  __bf16 workspace[3 * 2048];
  return decode_block(x, residual, out, residual_out, &plan, tables, slot, route,
                      1, NULL, NULL, NULL, NULL, NULL, workspace, NULL);
}

// A positive result counts completed blocks. A negative result identifies
// the block whose GDN state was updated and whose MoE needs an eager retry.
static int decode_chain(
    const __bf16* input, const __bf16* residual, __bf16* out, __bf16* residual_out,
    const decoder_plan* plans, const void* const* tables,
    const int32_t* const* slots, rvv_topk_fn route, long count, long batch,
    const rvv_expert_codec* const* codecs,
    const rvv_expert_packed_codec* const* packed_codecs,
    const rvv_expert_compact_codec* const* compact_codecs,
    const rvv_expert_tile_codec* const* tile_codecs,
    const rvv_gdn_projection_codec* projections,
    const int32_t* const* first_slots) {
  const long requests = first_slots != NULL ? batch / 2 : batch;
  for (long i = 0; i < count; ++i) {
    for (long row = 0; row < requests; ++row) {
      const int32_t slot = slots[i][row];
      if (slot <= 0 || slot >= plans[i].slot_count) return 0;
      for (long previous = 0; previous < row; ++previous) {
        if (slot == slots[i][previous]) return 0;
      }
    }
  }
  const size_t elements = (size_t)batch * 2048;
  const size_t bytes = elements * sizeof(__bf16);
  // Keep two hidden-state buffers, two residual buffers and three block buffers.
  __bf16 stack_workspace[batch <= RVV_DECODE_STACK_ROWS ? 7 * elements : 1];
  __bf16* workspace =
      batch <= RVV_DECODE_STACK_ROWS ? stack_workspace : malloc(7 * bytes);
  if (workspace == NULL) return 0;
  __bf16* hidden[2] = {workspace, workspace + elements};
  __bf16* resid[2] = {workspace + 2 * elements, workspace + 3 * elements};
  long completed = count;
  for (long i = 0; i < count; ++i) {
    __bf16* dst = i + 1 == count ? out : hidden[i % 2];
    __bf16* res = i + 1 == count ? residual_out : resid[i % 2];
    const rvv_expert_packed_codec* matrices =
        packed_codecs != NULL ? packed_codecs[i] : NULL;
    const rvv_expert_tile_codec* tiles = tile_codecs != NULL ? tile_codecs[i] : NULL;
    const rvv_expert_compact_codec* compact = tiles != NULL ? &tiles->compact
        : compact_codecs != NULL ? compact_codecs[i] : NULL;
    const rvv_expert_codec* codec = compact != NULL ? &compact->packed.codec
        : matrices != NULL ? &matrices->codec : codecs != NULL ? codecs[i] : NULL;
    const int status = decode_block(input, residual, dst, res, plans + i, tables,
                                    slots[i], route, batch, codec, matrices,
                                    compact, tiles,
                                    projections != NULL ? projections + i : NULL,
                                    workspace + 4 * elements,
                                    first_slots != NULL ? first_slots[i] : NULL);
    if (status == 0) {
      if (i > 0) {
        memcpy(out, input, bytes);
        memcpy(residual_out, residual, bytes);
      }
      completed = i;
      break;
    }
    if (status == 2) {
      if (dst != out) {
        memcpy(out, dst, bytes);
        memcpy(residual_out, res, bytes);
      }
      completed = -(i + 1);
      break;
    }
    input = dst;
    residual = res;
  }
  if (workspace != stack_workspace) free(workspace);
  return completed;
}

int rvv_gdn_moe_chain_bf16(
    const __bf16* input, const __bf16* residual, __bf16* out, __bf16* residual_out,
    const decoder_plan* plans, const void* const* tables,
    const int32_t* const* slots, rvv_topk_fn route, long count) {
  return decode_chain(input, residual, out, residual_out, plans, tables, slots,
                      route, count, 1, NULL, NULL, NULL, NULL, NULL, NULL);
}

int rvv_gdn_moe_chain_batch_bf16(
    const __bf16* input, const __bf16* residual, __bf16* out, __bf16* residual_out,
    const decoder_plan* plans, const void* const* tables,
    const int32_t* const* slots, rvv_topk_fn route, long count, long batch) {
  if (batch < 2 || batch > RVV_SMALL_BATCH_LIMIT) return 0;
  return decode_chain(input, residual, out, residual_out, plans, tables, slots,
                      route, count, batch, NULL, NULL, NULL, NULL, NULL, NULL);
}

#if defined(__riscv_zvbb)
int rvv_gdn_moe_chain_codec_bf16(
    const __bf16* input, const __bf16* residual, __bf16* out, __bf16* residual_out,
    const decoder_plan* plans, const void* const* tables,
    const int32_t* const* slots, rvv_topk_fn route, long count, long batch,
    const rvv_expert_codec* const* codecs) {
  if (batch < 1 || batch > RVV_SMALL_BATCH_LIMIT) return 0;
  return decode_chain(input, residual, out, residual_out, plans, tables, slots,
                      route, count, batch, codecs, NULL, NULL, NULL, NULL, NULL);
}

int rvv_gdn_moe_chain_packed_codec_bf16(
    const __bf16* input, const __bf16* residual, __bf16* out, __bf16* residual_out,
    const decoder_plan* plans, const void* const* tables,
    const int32_t* const* slots, rvv_topk_fn route, long count, long batch,
    const rvv_expert_packed_codec* const* packed_codecs) {
  if (batch < 1 || batch > RVV_SMALL_BATCH_LIMIT) return 0;
  return decode_chain(input, residual, out, residual_out, plans, tables, slots,
                      route, count, batch, NULL, packed_codecs, NULL, NULL, NULL,
                      NULL);
}

int rvv_gdn_moe_chain_compact_codec_bf16(
    const __bf16* input, const __bf16* residual, __bf16* out, __bf16* residual_out,
    const decoder_plan* plans, const void* const* tables,
    const int32_t* const* slots, rvv_topk_fn route, long count, long batch,
    const rvv_expert_compact_codec* const* compact_codecs) {
  if (batch < 1 || batch > RVV_SMALL_BATCH_LIMIT) return 0;
  return decode_chain(input, residual, out, residual_out, plans, tables, slots,
                      route, count, batch, NULL, NULL, compact_codecs, NULL, NULL,
                      NULL);
}

int rvv_gdn_moe_chain_tile_codec_bf16(
    const __bf16* input, const __bf16* residual, __bf16* out, __bf16* residual_out,
    const decoder_plan* plans, const void* const* tables,
    const int32_t* const* slots, rvv_topk_fn route, long count, long batch,
    const rvv_expert_tile_codec* const* tile_codecs) {
  if (batch < 1 || batch > RVV_SMALL_BATCH_LIMIT) return 0;
  return decode_chain(input, residual, out, residual_out, plans, tables, slots,
                      route, count, batch, NULL, NULL, NULL, tile_codecs, NULL,
                      NULL);
}

enum {
  RVV_EXPERT_ROWS = 1,
  RVV_EXPERT_PACKED = 2,
  RVV_EXPERT_COMPACT = 3,
  RVV_EXPERT_TILE = 4,
};

int rvv_gdn_moe_chain_projection_codec_bf16(
    const __bf16* input, const __bf16* residual, __bf16* out, __bf16* residual_out,
    const decoder_plan* plans, const void* const* tables,
    const int32_t* const* slots, rvv_topk_fn route, long count, long batch,
    const void* expert_codecs, long expert_layout,
    const rvv_gdn_projection_codec* projections) {
  if (batch < 1 || batch > RVV_SMALL_BATCH_LIMIT) return 0;
  return decode_chain(input, residual, out, residual_out, plans, tables, slots,
                      route, count, batch,
                      expert_layout == RVV_EXPERT_ROWS ? expert_codecs : NULL,
                      expert_layout == RVV_EXPERT_PACKED ? expert_codecs : NULL,
                      expert_layout == RVV_EXPERT_COMPACT ? expert_codecs : NULL,
                      expert_layout == RVV_EXPERT_TILE ? expert_codecs : NULL,
                      projections, NULL);
}

#if defined(RVV_TARGET_EVB2)
int rvv_gdn_moe_chain_verify_bf16(
    const __bf16* input, const __bf16* residual, __bf16* out, __bf16* residual_out,
    const decoder_plan* plans, const void* const* tables,
    const int32_t* const* slots, rvv_topk_fn route, long count, long batch,
    const void* expert_codecs, long expert_layout,
    const rvv_gdn_projection_codec* projections,
    const int32_t* const* first_slots) {
  if (batch < 2 || batch > 16 || batch % 2 || first_slots == NULL) return 0;
  return decode_chain(input, residual, out, residual_out, plans, tables, slots,
                      route, count, batch,
                      expert_layout == RVV_EXPERT_ROWS ? expert_codecs : NULL,
                      expert_layout == RVV_EXPERT_PACKED ? expert_codecs : NULL,
                      expert_layout == RVV_EXPERT_COMPACT ? expert_codecs : NULL,
                      expert_layout == RVV_EXPERT_TILE ? expert_codecs : NULL,
                      projections, first_slots);
}
#endif
#endif
