// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

#pragma once

#include <cstdint>

struct pacc;
struct RvvGdnCheckpoint;

using GdnHostTail = void (*)(const float*, const float*, const __bf16*,
                            const float*, const float*, float*, __bf16*,
                            const int32_t*, const int32_t*, long, long);
using GdnStridedHostTail = void (*)(const float*, const float*, const __bf16*,
                                   const float*, const float*, float*, __bf16*,
                                   const int32_t*, const int32_t*, long, long, long);
using GdnCheckpointHostTail = void (*)(
    const float*, const float*, const __bf16*, const float*, const float*,
    float*, __bf16*, const int32_t*, const int32_t*, const int32_t*,
    const RvvGdnCheckpoint*, long, long, long);
constexpr long kGdnPackedValueStride = 32 * 128;

bool run_pacc_gdn_recurrent(
    pacc* const* handles, GdnHostTail packed_tail, GdnStridedHostTail strided_tail,
    const float* query, const float* key, const __bf16* value,
    const float* decay, const float* beta, float* state, __bf16* out,
    const int32_t* offsets, const int32_t* slots, long sequences, long slot_stride,
    long value_stride, GdnCheckpointHostTail checkpoint_tail = nullptr,
    const int32_t* checkpoint_ranges = nullptr,
    const RvvGdnCheckpoint* checkpoints = nullptr);
