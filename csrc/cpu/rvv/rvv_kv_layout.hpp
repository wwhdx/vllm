// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#pragma once

#include <cstdint>

namespace cpu_attention {

// Private to an engine whose CPU and PACC kernels agree on this layout.
// In each 32-token tile, K is [D, 32] and V is [D / width, 32, width].
// One V row fills a 64-byte line of BF16 data.
inline constexpr int32_t RvvTiledValueWidth = 32;

}  // namespace cpu_attention
