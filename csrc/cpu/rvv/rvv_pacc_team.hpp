// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

#pragma once

#include <cstdint>

// All four physical harts still participate in vector copies and barriers.
// Only logical ranks [0, active) may execute matrix instructions. Kernels
// with two compute harts can therefore keep their original pipelines.
struct PaccMatrixTeam {
  static constexpr int size = 4;
  int active = size;
  uint8_t rank[size]{0, 1, 2, 3};

  constexpr explicit PaccMatrixTeam(unsigned failed) {
    int good = 0;
    for (int id = 0; id < size; ++id) {
      rank[id] = (failed & (1u << id)) ? --active : good++;
    }
  }
  constexpr PaccMatrixTeam() = default;
};
