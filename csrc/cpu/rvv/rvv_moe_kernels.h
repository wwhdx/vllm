// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

#pragma once

#include <stdint.h>

#include "rvv_moe_codec.h"

typedef int (*rvv_topk_fn)(const void* logits, int32_t* ids, float* weights,
                           long experts, long topk, long fp32);

#if defined(RVV_TARGET_EVB2)
// Register a reentrant callback and return the previous callback.
rvv_topk_fn rvv_moe_set_parallel_router(rvv_topk_fn route);
#endif

typedef struct {
  rvv_expert_codec codec;
  const __bf16* packed_gate_up;
  const __bf16* packed_down;
} rvv_expert_packed_codec;

typedef struct {
  rvv_expert_packed_codec packed;
  rvv_codec_matrix packed_gate;
} rvv_expert_compact_codec;

typedef struct {
  rvv_expert_compact_codec compact;
  rvv_codec_matrix packed_down;
} rvv_expert_tile_codec;

int rvv_moe_layer_bf16(const __bf16* x, const __bf16* router_weight,
                       const __bf16* w13, const __bf16* w2,
                       const __bf16* shared_w13, const __bf16* shared_w2,
                       const __bf16* shared_gate, const __bf16* silu_table,
                       const __bf16* sigmoid_table, __bf16* output,
                       rvv_topk_fn select_experts, long hidden,
                       long intermediate, long experts, long topk,
                       long fp32_router);

int rvv_moe_batch_layer_bf16(const __bf16* x, const __bf16* router_weight,
                             const __bf16* w13, const __bf16* w2,
                             const __bf16* shared_w13, const __bf16* shared_w2,
                             const __bf16* shared_gate, const __bf16* silu,
                             const __bf16* sigmoid, __bf16* output,
                             rvv_topk_fn route, long batch, long fp32_router);

#if defined(__riscv_zvbb)
int rvv_moe_pair_layer_bf16(const __bf16* x, const __bf16* router_weight,
                            const __bf16* w13, const __bf16* w2,
                            const __bf16* shared_w13, const __bf16* shared_w2,
                            const __bf16* shared_gate, const __bf16* silu,
                            const __bf16* sigmoid, __bf16* output,
                            rvv_topk_fn route, long fp32_router,
                            const rvv_expert_codec* codec);

int rvv_moe_layer_codec_bf16(const __bf16* x, const __bf16* router_weight,
                             const __bf16* w13, const __bf16* w2,
                             const __bf16* shared_w13, const __bf16* shared_w2,
                             const __bf16* shared_gate,
                             const __bf16* silu_table,
                             const __bf16* sigmoid_table, __bf16* output,
                             rvv_topk_fn select_experts, long hidden,
                             long intermediate, long experts, long topk,
                             long fp32_router, const rvv_expert_codec* codec);

int rvv_moe_batch_layer_codec_bf16(
    const __bf16* x, const __bf16* router_weight, const __bf16* w13,
    const __bf16* w2, const __bf16* shared_w13, const __bf16* shared_w2,
    const __bf16* shared_gate, const __bf16* silu, const __bf16* sigmoid,
    __bf16* output, rvv_topk_fn route, long batch, long fp32_router,
    const rvv_expert_codec* codec);

int rvv_moe_batch_layer_packed_codec_bf16(
    const __bf16* x, const __bf16* router_weight, const __bf16* w13,
    const __bf16* w2, const __bf16* shared_w13, const __bf16* shared_w2,
    const __bf16* shared_gate, const __bf16* silu, const __bf16* sigmoid,
    __bf16* output, rvv_topk_fn route, long batch, long fp32_router,
    const rvv_expert_packed_codec* matrices);

int rvv_moe_batch_layer_compact_codec_bf16(
    const __bf16* x, const __bf16* router_weight, const __bf16* w13,
    const __bf16* w2, const __bf16* shared_w13, const __bf16* shared_w2,
    const __bf16* shared_gate, const __bf16* silu, const __bf16* sigmoid,
    __bf16* output, rvv_topk_fn route, long batch, long fp32_router,
    const rvv_expert_compact_codec* matrices);

int rvv_moe_batch_layer_tile_codec_bf16(
    const __bf16* x, const __bf16* router_weight, const __bf16* w13,
    const __bf16* w2, const __bf16* shared_w13, const __bf16* shared_w2,
    const __bf16* shared_gate, const __bf16* silu, const __bf16* sigmoid,
    __bf16* output, rvv_topk_fn route, long batch, long fp32_router,
    const rvv_expert_tile_codec* matrices);
#endif
