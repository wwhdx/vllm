// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

#include "rvv_pacc_gdn.h"

#include <algorithm>

#include <riscv_vector.h>

#include "pacc.h"
#include "rvv_gdn_kernels.h"

namespace {

constexpr int kDevices = 4;
constexpr int kWorkersPerDevice = 4;
constexpr int kWidth = 128;
constexpr int kHeadElements = kWidth * kWidth;
constexpr int kQueryHeads = 16;
constexpr int kValueHeads = 2 * kQueryHeads;
constexpr int kHostTile = 16;
constexpr int kColumns = 64;
constexpr int kPairColumns = 2 * kColumns;
constexpr int kWorkersPerQueryHead = kWidth / kColumns;
constexpr int kSramFloats = 256 * 1024 / sizeof(float);
constexpr int kPanelTokens = 63;
static_assert(kWidth * kPairColumns + 2 * (kPanelTokens + 1) * kWidth <= kSramFloats);

struct alignas(PACC_DATA_ALIGN) Job {
  const float* query;
  const float* key;
  const __bf16* value;
  const float* decay;
  const float* beta;
  float* state;
  __bf16* out;
  const int32_t* offsets;
  const int32_t* slots;
  long sequences;
  long slot_stride;
  long value_stride;
  const int32_t* checkpoint_ranges;
  const RvvGdnCheckpoint* checkpoints;
};

// Keep the host's blocked cache layout. SRAM holds both heads in each row.
template <bool ToSram>
void copy_state_pair(float* sram, float* host, int col) {
#pragma clang loop unroll(disable)
  for (int first_col = 0; first_col < kColumns; first_col += kHostTile) {
    for (int row = 0; row < kWidth; ++row) {
      auto* old = host + (col + first_col) * kWidth + row * kHostTile;
      auto* local = sram + row * kPairColumns + first_col;
      auto* old1 = old + kHeadElements;
      auto* local1 = local + kColumns;
      __riscv_vse32_v_f32m1(ToSram ? local : old,
                            __riscv_vle32_v_f32m1(ToSram ? old : local, kHostTile), kHostTile);
      __riscv_vse32_v_f32m1(ToSram ? local1 : old1,
                            __riscv_vle32_v_f32m1(ToSram ? old1 : local1, kHostTile), kHostTile);
    }
  }
}

vfloat32m4_t splat_pair(float first, float second) {
  auto a = __riscv_vfmv_v_f_f32m2(first, kColumns);
  auto b = __riscv_vfmv_v_f_f32m2(second, kColumns);
  auto f = __riscv_vset_v_f32m2_f32m4(__riscv_vundefined_f32m4(), 0, a);
  return __riscv_vset_v_f32m2_f32m4(f, 1, b);
}

template <bool SaveCheckpoints>
void recurrent_pair(const Job& job, float* state, int q_head, int col,
                    long seq, long start, long end, float* host) {
  auto* q_stage = state + kWidth * kPairColumns;
  auto* k_stage = q_stage + (kPanelTokens + 1) * kWidth;
  const auto* q = job.query + q_head * kWidth;
  const auto* k = job.key + q_head * kWidth;
  constexpr long q_stride = kQueryHeads * kWidth;
  constexpr size_t vl = kPairColumns;
  constexpr int row_bytes = kPairColumns * sizeof(float);
  copy_state_pair<true>(state, host, col);

  auto prediction = __riscv_vfmv_v_f_f32m4(0.0f, vl);
  const auto* first_k = k + start * q_stride;
  for (int j = 0; j < kWidth; ++j) {
    const auto row = __riscv_vle32_v_f32m4(state + j * kPairColumns, vl);
    prediction = __riscv_vfmacc_vf_f32m4(prediction, first_k[j], row, vl);
  }

  int32_t checkpoint = 0, checkpoint_end = 0;
  if constexpr (SaveCheckpoints) {
    checkpoint = job.checkpoint_ranges[seq];
    checkpoint_end = job.checkpoint_ranges[seq + 1];
  }
  for (long first = start; first < end;) {
    long last = std::min(first + kPanelTokens, end);
    if constexpr (SaveCheckpoints) {
      if (checkpoint < checkpoint_end) {
        last = std::min(last, static_cast<long>(job.checkpoints[checkpoint].end));
      }
    }
    for (long token = first; token < last; ++token) {
      const long pos = (token - first) * kWidth;
      const auto q_row = __riscv_vle32_v_f32m4(q + token * q_stride, kWidth);
      const auto k_row = __riscv_vle32_v_f32m4(k + token * q_stride, kWidth);
      __riscv_vse32_v_f32m4(q_stage + pos, q_row, kWidth);
      __riscv_vse32_v_f32m4(k_stage + pos, k_row, kWidth);
    }
    if (last < end) {
      const auto next = __riscv_vle32_v_f32m4(k + last * q_stride, kWidth);
      __riscv_vse32_v_f32m4(k_stage + (last - first) * kWidth, next, kWidth);
    }

    for (long token = first; token < last; ++token) {
      const long pos = (token - first) * kWidth;
      const float* qt = q_stage + pos;
      const float* kt = k_stage + pos;
      const float* kn = kt + (token + 1 < end ? kWidth : 0);
      const long h = token * kValueHeads + 2 * q_head;
      const auto* v = job.value + token * job.value_stride + 2 * q_head * kWidth + col;
      auto* out = job.out + h * kWidth + col;
      const auto decay = splat_pair(job.decay[h], job.decay[h + 1]);
      const auto beta = splat_pair(job.beta[h], job.beta[h + 1]);
      const auto v0 = __riscv_vle16_v_bf16m1(v, kColumns);
      const auto v1 = __riscv_vle16_v_bf16m1(v + kWidth, kColumns);
      auto both = __riscv_vset_v_bf16m1_bf16m2(__riscv_vundefined_bf16m2(), 0, v0);
      both = __riscv_vset_v_bf16m1_bf16m2(both, 1, v1);
      const auto vf = __riscv_vfwcvtbf16_f_f_v_f32m4(both, vl);
      auto delta = __riscv_vfsub_vv_f32m4(vf, __riscv_vfmul_vv_f32m4(prediction, decay, vl), vl);
      delta = __riscv_vfmul_vv_f32m4(delta, beta, vl);
      prediction = __riscv_vfmv_v_f_f32m4(0.0f, vl);
      auto result = prediction;
      auto* dst = state;
      vfloat32m4_t row0, row1;
      // Issue two row loads before scaling or updating either row. Both
      // predictions and both outputs accumulate in key-row order.
      asm volatile(
          "vsetvli zero, %[vl], e32, m4, ta, ma\n"
          "1:\n"
          "addi t0, %[dst], %[row_bytes]\n"
          "vle32.v %[r0], (%[dst])\n"
          "vle32.v %[r1], (t0)\n"
          "flw ft0, 0(%[kt])\n"
          "flw ft1, 0(%[qt])\n"
          "flw ft2, 0(%[kn])\n"
          "flw ft3, 4(%[kt])\n"
          "flw ft4, 4(%[qt])\n"
          "flw ft5, 4(%[kn])\n"
          "vfmul.vv %[r0], %[r0], %[decay]\n"
          "vfmul.vv %[r1], %[r1], %[decay]\n"
          "vfmacc.vf %[r0], ft0, %[delta]\n"
          "vfmacc.vf %[r1], ft3, %[delta]\n"
          "vse32.v %[r0], (%[dst])\n"
          "vse32.v %[r1], (t0)\n"
          "addi %[kt], %[kt], 8\n"
          "addi %[qt], %[qt], 8\n"
          "addi %[kn], %[kn], 8\n"
          "addi %[dst], %[dst], %[two_rows]\n"
          "vfmacc.vf %[result], ft1, %[r0]\n"
          "vfmacc.vf %[prediction], ft2, %[r0]\n"
          "vfmacc.vf %[result], ft4, %[r1]\n"
          "vfmacc.vf %[prediction], ft5, %[r1]\n"
          "bne %[dst], %[end], 1b\n"
          : [dst] "+&r"(dst), [kt] "+&r"(kt), [qt] "+&r"(qt), [kn] "+&r"(kn),
            [r0] "=&vr"(row0), [r1] "=&vr"(row1),
            [result] "+&vr"(result), [prediction] "+&vr"(prediction)
          : [vl] "r"(vl), [decay] "vr"(decay), [delta] "vr"(delta),
            [end] "r"(state + kWidth * kPairColumns),
            [row_bytes] "i"(row_bytes), [two_rows] "i"(2 * row_bytes)
          : "ft0", "ft1", "ft2", "ft3", "ft4", "ft5", "t0", "vl", "vtype", "memory");
      const auto result_bf16 = __riscv_vfncvtbf16_f_f_w_bf16m2(result, vl);
      __riscv_vse16_v_bf16m1(out, __riscv_vget_v_bf16m2_bf16m1(result_bf16, 0), kColumns);
      __riscv_vse16_v_bf16m1(out + kWidth, __riscv_vget_v_bf16m2_bf16m1(result_bf16, 1), kColumns);
    }
    if constexpr (SaveCheckpoints) {
      if (checkpoint < checkpoint_end && last == job.checkpoints[checkpoint].end) {
        auto* snapshot = job.state + job.checkpoints[checkpoint++].slot * job.slot_stride;
        // Continue with the SRAM state and the prediction for the next token.
        copy_state_pair<false>(state, snapshot + 2 * q_head * kHeadElements, col);
      }
    }
    first = last;
  }
  copy_state_pair<false>(state, host, col);
}

__pacc_kernel__ void recurrent(const pacc_u* worker, void* argument) {
  const auto& job = *static_cast<const Job*>(argument);
  const int core = worker->pacc_id * kWorkersPerDevice + worker->uid;
  const int q_head = core / kWorkersPerQueryHead;
  const int col = core % kWorkersPerQueryHead * kColumns;
  auto* sram = static_cast<float*>(worker->sram) + worker->uid * kSramFloats;
  for (long seq = 0; seq < job.sequences; ++seq) {
    const long start = job.offsets[seq], end = job.offsets[seq + 1];
    if (start == end) continue;
    auto* host = job.state + job.slots[seq] * job.slot_stride + 2 * q_head * kHeadElements;
    if (job.checkpoint_ranges != nullptr &&
        job.checkpoint_ranges[seq] != job.checkpoint_ranges[seq + 1]) {
      recurrent_pair<true>(job, sram, q_head, col, seq, start, end, host);
    } else {
      recurrent_pair<false>(job, sram, q_head, col, seq, start, end, host);
    }
  }
}

}  // namespace

bool run_pacc_gdn_recurrent(
    pacc* const* handles, GdnHostTail packed_tail, GdnStridedHostTail strided_tail,
    const float* query, const float* key, const __bf16* value,
    const float* decay, const float* beta, float* state, __bf16* out,
    const int32_t* offsets, const int32_t* slots, long sequences, long slot_stride,
    long value_stride, GdnCheckpointHostTail checkpoint_tail,
    const int32_t* checkpoint_ranges, const RvvGdnCheckpoint* checkpoints) {
  if (sequences < 1 || sequences > 8) return false;
  const long start = offsets[0];
  const long rows = offsets[sequences] - start;
  if (rows < 128) return false;

  constexpr long row_elements = kValueHeads * kWidth;
  rvv_gdn_touch_prefill_output(out + start * row_elements,
                              rows * row_elements * sizeof(*out));
  Job job{query, key, value, decay, beta, state, out, offsets, slots,
          sequences, slot_stride, value_stride, checkpoint_ranges, checkpoints};
  unsigned long tickets[kDevices];
  for (int d = 0; d < kDevices; ++d) {
    tickets[d] = pacc_launch_kernel_nowait(handles[d], recurrent, &job);
  }
  // X390 owns value heads 0–15. P870 updates the other half in place.
  if (checkpoint_tail != nullptr) {
    checkpoint_tail(query, key, value, decay, beta, state, out, offsets, slots,
                    checkpoint_ranges, checkpoints, sequences, slot_stride, value_stride);
  } else if (strided_tail != nullptr) {
    strided_tail(query, key, value, decay, beta, state, out, offsets, slots,
                 sequences, slot_stride, value_stride);
  } else {
    packed_tail(query, key, value, decay, beta, state, out, offsets, slots,
                sequences, slot_stride);
  }
  for (int d = 0; d < kDevices; ++d) {
    pacc_wait_kernel(handles[d], tickets[d]);
  }
  return true;
}
