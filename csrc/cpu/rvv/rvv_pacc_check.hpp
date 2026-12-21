// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#pragma once

#include <riscv_vector.h>

#include "pacc.h"

namespace {

struct alignas(PACC_DATA_ALIGN) PaccMatrixStatus {
  // Bits 0..2 report BF16, FP16 and FP32. Even a hart that fails all
  // three must finish the probe before it can participate in barriers.
  static constexpr unsigned complete = 1u << 3;
  static constexpr unsigned all_passed = complete | 7u;
  unsigned flags;
};

// One outer product per format. A = 2 - 2^-fraction_bits, B = 1, so
// the exact FP32 result is A for TK=1 and 2*A for TK=2. Broadcast both
// half-precision K lanes (v0/v4) and both halves of the FP32 row (v0/v1).
template <int FractionBits>
inline bool pacc_matrix_tile_ok() {
  static_assert(FractionBits == 7 || FractionBits == 10 || FractionBits == 23);
  constexpr bool single = FractionBits == 23;
  constexpr long a = single ? 0x3fffffff : 0x3fff;
  constexpr long b =
      single ? 0x3f800000 : (FractionBits == 7 ? 0x3f80 : 0x3c00);
  constexpr long expected =
      single ? a : (0x40800000 - (1L << (23 - FractionBits)));
  constexpr long edge = 64;
  constexpr long column = 1L << 24;
  long index = column, lanes, bad;
  asm volatile(R"(
      .option push
      .option arch, +xsfmm64t,+xsfmm32a16f,+xsfmm32a32f
      .if %[bits] == 23
        vsetvli %[bad], zero, e32, m2, ta, ma
      .else
        vsetvli %[bad], zero, e16, m8, ta, ma
      .endif
      vmv.v.x v0, %[a]
      vmv.v.x v16, %[b]
      .if %[bits] == 7
        sf.vsettnt zero, %[edge], e16alt, w2
      .elseif %[bits] == 10
        sf.vsettnt zero, %[edge], e16, w2
      .else
        sf.vsettnt zero, %[edge], e32, w1
      .endif
      sf.vsettm zero, %[edge]
      sf.vsettk zero, %[depth]
      sf.vtzero.t mt0
      sf.mm.f.f mt0, v0, v16
      sf.vsettnt %[lanes], %[edge], e32, w1
      vmv.v.i v12, 0
      1:
      sf.vtmv.v.t v8, %[index]
      vxor.vx v8, v8, %[expected]
      vor.vv v12, v12, v8
      addi %[index], %[index], 1
      bne %[index], %[end], 1b
      sf.vtdiscard
      vsetvli zero, %[edge], e32, m2, ta, ma
      vmsne.vi v0, v12, 0
      vfirst.m %[bad], v0
      .option pop
    )"
               : [index] "+&r"(index), [lanes] "=&r"(lanes), [bad] "=&r"(bad)
               : [bits] "i"(FractionBits), [edge] "r"(edge),
                 [depth] "r"(single ? 1 : 2), [end] "r"(column + edge),
                 [a] "r"(a), [b] "r"(b), [expected] "r"(expected)
               : "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9",
                 "v12", "v13", "v16", "v17", "v18", "v19", "v20", "v21", "v22",
                 "v23", "vl", "vtype", "memory");
  return lanes == edge && bad < 0;
}

__pacc_kernel__ void pacc_matrix_probe(const pacc_u* worker, void* arg) {
  const unsigned uid = worker->uid;
  if (uid >= 4 || __riscv_vlenb() != 128) return;
  unsigned passed = pacc_matrix_tile_ok<7>();
  passed |= unsigned(pacc_matrix_tile_ok<10>()) << 1;
  passed |= unsigned(pacc_matrix_tile_ok<23>()) << 2;
  auto* status = static_cast<PaccMatrixStatus*>(arg);
  __atomic_store_n(&status[uid].flags, PaccMatrixStatus::complete | passed,
                   __ATOMIC_RELEASE);
}

// Run as an isolated kernel after threadpool initialization, before any
// model jobs. A missing result or unsupported VLEN precludes even a
// loader-only role. Report it separately from matrix arithmetic failures.
static unsigned check_pacc_matrix(pacc* device, bool* complete = nullptr) {
  PaccMatrixStatus status[4]{};
  const auto ticket =
      pacc_launch_kernel_nowait(device, pacc_matrix_probe, status);
  pacc_wait_kernel(device, ticket);
  unsigned failed = 0;
  bool all_present = true;
  for (unsigned uid = 0; uid < 4; ++uid) {
    const unsigned flags =
        __atomic_load_n(&status[uid].flags, __ATOMIC_ACQUIRE);
    all_present &= (flags & PaccMatrixStatus::complete) != 0;
    if (flags != PaccMatrixStatus::all_passed) failed |= 1u << uid;
  }
  if (complete) *complete = all_present;
  return failed;
}

}  // namespace
