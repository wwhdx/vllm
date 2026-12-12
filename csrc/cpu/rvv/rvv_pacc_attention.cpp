// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

#include "rvv_pacc_attention.h"

#include <algorithm>
#include <array>
#include <cerrno>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <new>
#include <vector>
#include <unistd.h>

#include <riscv_vector.h>

#include "pacc.h"

namespace {

constexpr int Devices = 4;
constexpr int Workers = 4;
constexpr int Bank = 256 * 1024;
constexpr int Width = 256;
constexpr int Heads = 16;
constexpr int Group = 8;
constexpr int Tile = 64;
constexpr int PanelKeys = 128;
constexpr int SoftmaxKeys = 32;
constexpr int ScoreStride = 2 * Tile;
constexpr int TokensPerTile = Tile / Group;
constexpr int TokensPerBlock = 4 * TokensPerTile;
constexpr int PipelineMinKvTokens = 8192;
// Move three full six-row PV tiles to the paired core.
constexpr int HelperPvRows = 18;
constexpr float QueryScale = 1.0f / 16.0f;

// In this range the scaled query and each single-step BF16 product are
// exactly representable. It also keeps the 256-step FP32 dot product away
// from overflow and subnormal rounding in XSfmm.
constexpr uint16_t MinMagnitude = (127 - 50) << 7;
constexpr uint16_t MaxMagnitude = ((127 + 50 + 1) << 7) - 1;

struct QueryBlock {
  int head;
  int begin;
  int tokens;
  int position;
};

struct alignas(64) Gate {
  int packed;
  int consumed;
};

struct alignas(64) PvGate {
  int ready;
  int done;
};

struct alignas(64) Work {
  PaccAttentionRequest attention;
  const QueryBlock* blocks;
  int count;
  Gate gates[2];
  PvGate pv_gates[2];
  bool valid[Workers];
  bool tiled_kv;
};

struct ComputeStorage {
  uint16_t q[2][Width * Tile];
  float partial[2 * Tile * Width];
  float score[PanelKeys * 2 * Tile];
};
static_assert(sizeof(ComputeStorage) == Bank);

struct Panel {
  uint16_t key[2][Width * Tile];
  __bf16 value[PanelKeys * Width];
  alignas(64) float coefficient[2][PanelKeys / SoftmaxKeys][2 * Tile];
  int rescale_mask[2];
  int pv_keys[2];
  alignas(64) float alternate_score[PanelKeys * ScoreStride];
};
static_assert(sizeof(Panel) <= Bank);

bool pack_query(const PaccAttentionRequest& attn, const QueryBlock& block,
                int offset, int rows, uint16_t* dst) {
  constexpr long mt2 = 2L << 27;
  constexpr long mt4 = 4L << 27;
  constexpr long mt6 = 6L << 27;
  constexpr long column = 1L << 24;
  asm volatile(
      ".option push\n.option arch, +xsfmm64t,+xsfmm32a16f\n"
      "sf.vsettnt zero, %[width], e16, w1\n"
      "sf.vsettm zero, %[width]\n"
      "sf.vtzero.t mt0\nsf.vtzero.t mt2\nsf.vtzero.t mt4\nsf.vtzero.t mt6\n"
      ".option pop\n" ::[width] "r"(Tile)
      : "vl", "vtype", "memory");
  for (long r = 0; r < rows; ++r) {
    const uint16_t* src =
        attn.query +
        long(block.begin + offset + r / Group) * attn.query_stride +
        long(block.head * Group + r % Group) * attn.query_head_stride;
    asm volatile(
        ".option push\n.option arch, +xsfmm64t,+xsfmm32a16f\n"
        "sf.vlte16 %[t0], (%[src0])\nsf.vlte16 %[t2], (%[src1])\n"
        "sf.vlte16 %[t4], (%[src2])\nsf.vlte16 %[t6], (%[src3])\n"
        ".option pop\n" ::[t0] "r"(r),
        [t2] "r"(mt2 + r), [t4] "r"(mt4 + r), [t6] "r"(mt6 + r),
        [src0] "r"(src), [src1] "r"(src + Tile), [src2] "r"(src + 2 * Tile),
        [src3] "r"(src + 3 * Tile)
        : "memory");
  }
  for (long d = 0; d < Tile; ++d) {
    uint16_t* out = dst + d * Tile;
    asm volatile(
        ".option push\n.option arch, +xsfmm64t,+xsfmm32a16f\n"
        "sf.vste16 %[t0], (%[out0])\nsf.vste16 %[t2], (%[out1])\n"
        "sf.vste16 %[t4], (%[out2])\nsf.vste16 %[t6], (%[out3])\n"
        ".option pop\n" ::[t0] "r"(column + d),
        [t2] "r"(mt2 + column + d), [t4] "r"(mt4 + column + d),
        [t6] "r"(mt6 + column + d), [out0] "r"(out),
        [out1] "r"(out + Tile * Tile), [out2] "r"(out + 2 * Tile * Tile),
        [out3] "r"(out + 3 * Tile * Tile)
        : "memory");
  }
  asm volatile(
      ".option push\n.option arch, "
      "+xsfmm64t,+xsfmm32a16f\nsf.vtdiscard\n.option pop\n" ::
          : "memory");
  auto* bf16 = reinterpret_cast<__bf16*>(dst);
  auto invalid = __riscv_vmclr_m_b4(Width);
  for (int offset = 0; offset < Width * Tile; offset += Width) {
    const auto narrow = __riscv_vle16_v_bf16m4(bf16 + offset, Width);
    const auto magnitude = __riscv_vand_vx_u16m4(
        __riscv_vreinterpret_v_bf16m4_u16m4(narrow), 0x7fff, Width);
    const auto small =
        __riscv_vmsltu_vx_u16m4_b4(magnitude, MinMagnitude, Width);
    const auto large =
        __riscv_vmsgtu_vx_u16m4_b4(magnitude, MaxMagnitude, Width);
    const auto nonzero = __riscv_vmsne_vx_u16m4_b4(magnitude, 0, Width);
    invalid = __riscv_vmor_mm_b4(
        invalid,
        __riscv_vmor_mm_b4(large, __riscv_vmand_mm_b4(small, nonzero, Width),
                           Width),
        Width);
    const auto wide = __riscv_vfwcvtbf16_f_f_v_f32m8(narrow, Width);
    const auto scaled = __riscv_vfmul_vf_f32m8(wide, QueryScale, Width);
    __riscv_vse16_v_bf16m4(
        bf16 + offset, __riscv_vfncvtbf16_f_f_w_bf16m4(scaled, Width), Width);
  }
  return __riscv_vfirst_m_b4(invalid, Width) < 0;
}

template <bool Validate>
bool pack_key(const PaccAttentionRequest& attn, const QueryBlock& block,
              Panel& panel, int first, int count, bool tiled_kv) {
  const long head = block.head * attn.cache_head_stride;
  bool valid = true;
  for (int half = 0; half < 2; ++half) {
    if (count <= half * Tile) break;
    const int keys = std::min(count - half * Tile, Tile);
    int copied = 0;
    while (copied < keys) {
      const int pos = first + half * Tile + copied;
      const int page_offset = pos % attn.page_size;
      const int pitch = tiled_kv ? SoftmaxKeys : attn.page_size;
      const int lane = tiled_kv ? page_offset % SoftmaxKeys : page_offset;
      const int take = std::min(pitch - lane, keys - copied);
      const int offset =
          tiled_kv ? page_offset / SoftmaxKeys * SoftmaxKeys * Width + lane
                   : page_offset;
      const uint16_t* page =
          attn.key + attn.pages[pos / attn.page_size] * attn.cache_stride +
          head + offset;
      auto invalid = __riscv_vmclr_m_b16(take);
      for (int d = 0; d < Width; ++d) {
        uint16_t* dst = panel.key[half] + d * Tile + copied;
        const auto key = __riscv_vle16_v_u16m1(page + int64_t(d) * pitch, take);
        if constexpr (Validate) {
          const auto magnitude = __riscv_vand_vx_u16m1(key, 0x7fff, take);
          const auto small =
              __riscv_vmsltu_vx_u16m1_b16(magnitude, MinMagnitude, take);
          const auto large =
              __riscv_vmsgtu_vx_u16m1_b16(magnitude, MaxMagnitude, take);
          const auto nonzero = __riscv_vmsne_vx_u16m1_b16(magnitude, 0, take);
          invalid = __riscv_vmor_mm_b16(
              invalid,
              __riscv_vmor_mm_b16(
                  large, __riscv_vmand_mm_b16(small, nonzero, take), take),
              take);
        }
        __riscv_vse16_v_u16m1(dst, key, take);
      }
      if constexpr (Validate) valid &= __riscv_vfirst_m_b16(invalid, take) < 0;
      copied += take;
    }
    if (keys < Tile) {
      const auto zero = __riscv_vmv_v_x_u16m1(0, Tile - keys);
      for (int d = 0; d < Width; ++d)
        __riscv_vse16_v_u16m1(panel.key[half] + d * Tile + keys, zero,
                              Tile - keys);
    }
  }
  return valid;
}

template <bool Validate>
bool pack_tiled_value(const PaccAttentionRequest& attn, const QueryBlock& block,
                      Panel& panel, int first, int count) {
  constexpr int Columns = Width / 2;
  const long head = block.head * attn.cache_head_stride;
  bool valid = true;
  for (int copied = 0; copied < count;) {
    const int pos = first + copied;
    const int offset = pos % attn.page_size;
    const int lane = offset % SoftmaxKeys;
    const int take = std::min(SoftmaxKeys - lane, count - copied);
    const auto* base = reinterpret_cast<const __bf16*>(attn.value) +
                       attn.pages[pos / attn.page_size] * attn.cache_stride +
                       head + (offset / SoftmaxKeys) * SoftmaxKeys * Width;
    for (int half = 0; half < 2; ++half) {
      const auto* src = base + (half * SoftmaxKeys + lane) * Columns;
      auto* out = panel.value + (half * PanelKeys + copied) * Columns;
      for (int i = 0, vl; i < take * Columns; i += vl) {
        vl = __riscv_vsetvl_e16m8(take * Columns - i);
        const auto values = __riscv_vle16_v_bf16m8(src + i, vl);
        if constexpr (Validate) {
          const auto bits = __riscv_vreinterpret_v_bf16m8_u16m8(values);
          const auto mag = __riscv_vand_vx_u16m8(bits, 0x7fff, vl);
          const auto nonfinite = __riscv_vmsgeu_vx_u16m8_b2(mag, 0x7f80, vl);
          valid &= __riscv_vfirst_m_b2(nonfinite, vl) < 0;
        }
        __riscv_vse16_v_bf16m8(out + i, values, vl);
      }
    }
    copied += take;
  }
  return valid;
}

template <bool Validate>
bool pack_value(const PaccAttentionRequest& attn, const QueryBlock& block,
                Panel& panel, int first, int count, bool tiled_kv) {
  if (tiled_kv)
    return pack_tiled_value<Validate>(attn, block, panel, first, count);
  const long head = block.head * attn.cache_head_stride;
  bool valid = true;
  int copied = 0;
  while (copied < count) {
    const int pos = first + copied;
    const int page_offset = pos % attn.page_size;
    const int take = std::min(attn.page_size - page_offset, count - copied);
    const __bf16* page = reinterpret_cast<const __bf16*>(attn.value) +
                         attn.pages[pos / attn.page_size] * attn.cache_stride +
                         head + page_offset * Width;
    __bf16* out = panel.value + copied * Width;
    for (int i = 0, vl; i < take * Width; i += vl) {
      vl = __riscv_vsetvl_e16m8(take * Width - i);
      const auto values = __riscv_vle16_v_bf16m8(page + i, vl);
      if constexpr (Validate) {
        const auto bits = __riscv_vreinterpret_v_bf16m8_u16m8(values);
        const auto magnitude = __riscv_vand_vx_u16m8(bits, 0x7fff, vl);
        const auto nonfinite =
            __riscv_vmsgeu_vx_u16m8_b2(magnitude, 0x7f80, vl);
        valid &= __riscv_vfirst_m_b2(nonfinite, vl) < 0;
      }
      __riscv_vse16_v_bf16m8(out + i, values, vl);
    }
    copied += take;
  }
  return valid;
}

#define MATRIX_BF16 ".option push\n.option arch, +xsfmm64t,+xsfmm32a16f\n"
#define MATRIX_END ".option pop\n"
#define VREGS                                                               \
  "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", \
      "v12", "v13", "v14", "v15", "v16", "v17", "v18", "v19", "v20", "v21", \
      "v22", "v23", "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31", \
      "vl", "vtype", "memory"

template <bool TwoQ, bool TwoK>
void qk(const uint16_t* a0, const uint16_t* a1, const Panel& panel,
        float* score0, float* score1) {
  const uint16_t* b0 = panel.key[0];
  const uint16_t* b1 = panel.key[1];
  int blocks = Width / 4;
  asm volatile(
      MATRIX_BF16
      "sf.vsettnt zero, %[edge], e16alt, w2\n"
      "sf.vsettm zero, %[edge]\n"
      "sf.vsettk zero, %[pair]\n"
      "sf.vtzero.t mt0\n"
      ".if %[two_k]\nsf.vtzero.t mt4\n.endif\n"
      ".if %[two_q]\nsf.vtzero.t mt8\n.endif\n"
      ".if %[two_q] && %[two_k]\nsf.vtzero.t mt12\n.endif\n"
      "1:\n"
      "vl4re16.v v0, (%[a0])\n"
      "addi %[a0], %[a0], 512\n"
      "vl4re16.v v16, (%[b0])\n"
      "addi %[b0], %[b0], 512\n"
      ".if %[two_k]\nvl4re16.v v24, (%[b1])\naddi %[b1], %[b1], 512\n.endif\n"
      ".if %[two_q]\nvl4re16.v v8, (%[a1])\naddi %[a1], %[a1], 512\n.endif\n"
      ".macro aq i,j,k,l\n"
      "sf.mm.f.f mt0, v\\i, v\\k\n"
      ".if %[two_k]\nsf.mm.f.f mt4, v\\i, v\\l\n.endif\n"
      ".if %[two_q]\nsf.mm.f.f mt8, v\\j, v\\k\n.endif\n"
      ".if %[two_q] && %[two_k]\nsf.mm.f.f mt12, v\\j, v\\l\n.endif\n"
      ".endm\n"
      "aq 0,8,16,24\naq 1,9,17,25\naq 2,10,18,26\naq 3,11,19,27\n"
      ".purgem aq\n"
      "addi %[blocks], %[blocks], -1\n"
      "bnez %[blocks], 1b\n" MATRIX_END
      : [a0] "+&r"(a0), [a1] "+&r"(a1), [b0] "+&r"(b0), [b1] "+&r"(b1),
        [blocks] "+&r"(blocks)
      : [edge] "r"(Tile), [pair] "r"(1), [two_q] "i"(TwoQ), [two_k] "i"(TwoK)
      : VREGS);

  long t0 = 1L << 24, t4 = t0 | (4L << 27);
  long t8 = t0 | (8L << 27), t12 = t0 | (12L << 27);
  long count = Tile;
  float* score_k1 = score0 + 2 * Tile * Tile;
  float* score_qk1 = score1 + 2 * Tile * Tile;
  asm volatile(
      MATRIX_BF16
      "sf.vsettnt zero, %[edge], e32, w1\n"
      "1:\n"
      "sf.vste32 %[t0], (%[score0])\n"
      "addi %[score0], %[score0], 512\n"
      "addi %[t0], %[t0], 1\n"
      ".if %[two_k]\n"
      "sf.vste32 %[t4], (%[score_k1])\n"
      "addi %[score_k1], %[score_k1], 512\naddi %[t4], %[t4], 1\n.endif\n"
      ".if %[two_q]\n"
      "sf.vste32 %[t8], (%[score1])\n"
      "addi %[score1], %[score1], 512\naddi %[t8], %[t8], 1\n.endif\n"
      ".if %[two_q] && %[two_k]\n"
      "sf.vste32 %[t12], (%[score_qk1])\n"
      "addi %[score_qk1], %[score_qk1], 512\naddi %[t12], %[t12], 1\n.endif\n"
      "addi %[count], %[count], -1\nbnez %[count], "
      "1b\nsf.vtdiscard\n" MATRIX_END
      : [score0] "+&r"(score0), [score1] "+&r"(score1),
        [score_k1] "+&r"(score_k1), [score_qk1] "+&r"(score_qk1),
        [count] "+&r"(count), [t0] "+&r"(t0), [t4] "+&r"(t4), [t8] "+&r"(t8),
        [t12] "+&r"(t12)
      : [edge] "r"(Tile), [two_q] "i"(TwoQ), [two_k] "i"(TwoK)
      : "vl", "vtype", "memory");
}

inline vfloat32m4_t prob_exp(vfloat32m4_t x, size_t rows) {
  const auto clipped = __riscv_vfmin_vf_f32m4(
      __riscv_vfmax_vf_f32m4(x, -87.3365447505f, rows), 88.7228391117f, rows);
  const auto scaled =
      __riscv_vfmul_vf_f32m4(clipped, 1.44269504088896341f, rows);
  const auto n = __riscv_vfcvt_x_f_v_i32m4(scaled, rows);
  const auto r =
      __riscv_vfsub_vv_f32m4(scaled, __riscv_vfcvt_f_x_v_f32m4(n, rows), rows);
  auto p = __riscv_vfmv_v_f_f32m4(0.001333355810164f, rows);
  p = __riscv_vfadd_vf_f32m4(__riscv_vfmul_vv_f32m4(p, r, rows),
                             0.009618129107628f, rows);
  p = __riscv_vfadd_vf_f32m4(__riscv_vfmul_vv_f32m4(p, r, rows),
                             0.055504108664821f, rows);
  p = __riscv_vfadd_vf_f32m4(__riscv_vfmul_vv_f32m4(p, r, rows),
                             0.240226506959101f, rows);
  p = __riscv_vfadd_vf_f32m4(__riscv_vfmul_vv_f32m4(p, r, rows),
                             0.693147180559945f, rows);
  p = __riscv_vfadd_vf_f32m4(__riscv_vfmul_vv_f32m4(p, r, rows), 1.0f, rows);
  const auto biased =
      __riscv_vmax_vx_i32m4(__riscv_vadd_vx_i32m4(n, 127, rows), 0, rows);
  const auto bits = __riscv_vsll_vx_i32m4(biased, 23, rows);
  return __riscv_vfmul_vv_f32m4(p, __riscv_vreinterpret_v_i32m4_f32m4(bits),
                                rows);
}

struct alignas(64) SoftmaxState {
  float max[2 * Tile];
  float sum[2 * Tile];
  float change[2 * Tile];
};

inline vfloat32m4_t exp_lane(float* scores, int lane, vfloat32m4_t maximum,
                             int rows) {
  float* p = scores + lane * ScoreStride;
  const auto x = __riscv_vle32_v_f32m4(p, rows);
  const auto probability = prob_exp(__riscv_vfsub_vv_f32m4(x, maximum, rows), rows);
  __riscv_vse32_v_f32m4(p, probability, rows);
  return probability;
}

inline vfloat32m4_t exp_pair(float* p, int lane, vfloat32m4_t maximum,
                             int rows) {
  const auto a = exp_lane(p, lane, maximum, rows);
  const auto b = exp_lane(p, lane + 16, maximum, rows);
  return __riscv_vfadd_vv_f32m4(a, b, rows);
}

inline vfloat32m4_t exp_sum_column(float* p, int column,
                                   vfloat32m4_t maximum, int rows) {
  const auto c0 = exp_pair(p, column, maximum, rows);
  const auto c1 = exp_pair(p, column + 4, maximum, rows);
  const auto a = __riscv_vfadd_vv_f32m4(c0, c1, rows);
  const auto c2 = exp_pair(p, column + 8, maximum, rows);
  const auto c3 = exp_pair(p, column + 12, maximum, rows);
  const auto b = __riscv_vfadd_vv_f32m4(c2, c3, rows);
  return __riscv_vfadd_vv_f32m4(a, b, rows);
}

bool softmax(float* score, SoftmaxState& state, int pos, int first_key,
             int slice, int rows, float* coefficients) {
  const float neg_inf = -std::numeric_limits<float>::infinity();
  float* probability = score + slice * ScoreStride;
  const auto old_max =
      first_key
          ? __riscv_vle32_v_f32m4(state.max, rows)
          : __riscv_vfmv_v_f_f32m4(std::numeric_limits<float>::lowest(), rows);
  const int dense = std::clamp(pos - first_key + 1, 0, SoftmaxKeys);
  const bool mask_lanes = dense != SoftmaxKeys;
  vuint32m4_t positions;
  if (mask_lanes) {
    positions = __riscv_vadd_vx_u32m4(
        __riscv_vsrl_vx_u32m4(__riscv_vid_v_u32m4(rows), 3, rows), pos, rows);
  }
  auto maximum = old_max;
  for (int k = 0; k < dense; ++k) {
    auto x = __riscv_vle32_v_f32m4(probability + k * ScoreStride, rows);
    maximum = __riscv_vfmax_vv_f32m4(maximum, x, rows);
  }
  for (int k = dense; k < SoftmaxKeys; ++k) {
    auto* score = probability + k * ScoreStride;
    auto x = __riscv_vle32_v_f32m4(score, rows);
    auto mask = __riscv_vmsltu_vx_u32m4_b8(positions, first_key + k, rows);
    x = __riscv_vfmerge_vfm_f32m4(x, neg_inf, mask, rows);
    __riscv_vse32_v_f32m4(score, x, rows);
    maximum = __riscv_vfmax_vv_f32m4(maximum, x, rows);
  }
  const auto change = __riscv_vfsub_vv_f32m4(old_max, maximum, rows);
  const auto rescale = __riscv_vmflt_vf_f32m4_b8(change, -8.0f, rows);
  maximum = __riscv_vmerge_vvm_f32m4(old_max, maximum, rescale, rows);
  __riscv_vse32_v_f32m4(state.max, maximum, rows);

  // Store probabilities for PV and reduce with the same FP32 sum tree.
  const auto c0 = exp_sum_column(probability, 0, maximum, rows);
  const auto c1 = exp_sum_column(probability, 1, maximum, rows);
  const auto c2 = exp_sum_column(probability, 2, maximum, rows);
  const auto c3 = exp_sum_column(probability, 3, maximum, rows);
  auto sum = __riscv_vfadd_vv_f32m4(
      __riscv_vfadd_vv_f32m4(c2, __riscv_vfadd_vv_f32m4(c1, c0, rows), rows),
      c3, rows);
  bool changed = false;
  if (first_key) {
    auto previous = __riscv_vle32_v_f32m4(state.sum, rows);
    changed = __riscv_vcpop_m_b8(rescale, rows) != 0;
    auto updated = __riscv_vfadd_vv_f32m4(sum, previous, rows);
    if (changed) {
      __riscv_vse32_v_f32m4(state.change, change, rows);
      for (int r = 0; r < rows; ++r) {
        const float delta = state.change[r];
        coefficients[r] =
            delta < -8.0f ? (delta < -104.0f ? 0.0f : std::exp(delta)) : 1.0f;
      }
      const auto factors = __riscv_vle32_v_f32m4(coefficients, rows);
      updated = __riscv_vfmacc_vv_f32m4(sum, previous, factors, rows);
    }
    if (mask_lanes) {
      const auto live = __riscv_vmsgeu_vx_u32m4_b8(positions, first_key, rows);
      sum = __riscv_vmerge_vvm_f32m4(previous, updated, live, rows);
    } else {
      sum = updated;
    }
  }
  __riscv_vse32_v_f32m4(state.sum, sum, rows);
  return changed;
}

template <bool Rescale, int Rows, bool TiledValue>
[[gnu::noinline]] void pv_rows(ComputeStorage& scratch, const float* score,
                               const Panel& panel, int owner, int first_key,
                               int keys, int first_row, int end_row, int col,
                               int rescale_mask) {
  constexpr int Vl = Width / 2;
  constexpr int ValuePitch = TiledValue ? Vl : Width;
  for (int r = first_row; r < end_row; r += Rows) {
    float* out = scratch.partial + r * Width + col;
    auto a0 = __riscv_vfmv_v_f_f32m4(0.0f, Vl);
    auto a1 = a0;
    auto a2 = a0;
    auto a3 = a0;
    auto a4 = a0;
    auto a5 = a0;
    if (first_key) {
      a0 = __riscv_vle32_v_f32m4(out + 0 * Width, Vl);
      a1 = __riscv_vle32_v_f32m4(out + 1 * Width, Vl);
      if constexpr (Rows >= 4) {
        a2 = __riscv_vle32_v_f32m4(out + 2 * Width, Vl);
        a3 = __riscv_vle32_v_f32m4(out + 3 * Width, Vl);
      }
      if constexpr (Rows == 6) {
        a4 = __riscv_vle32_v_f32m4(out + 4 * Width, Vl);
        a5 = __riscv_vle32_v_f32m4(out + 5 * Width, Vl);
      }
    }
    for (int slice = 0; slice < keys; slice += SoftmaxKeys) {
      if constexpr (Rescale) {
        const int subblock = slice / SoftmaxKeys;
        if (rescale_mask & (1 << subblock)) {
          const float* factors = panel.coefficient[owner][subblock] + r;
          a0 = __riscv_vfmul_vf_f32m4(a0, factors[0], Vl);
          a1 = __riscv_vfmul_vf_f32m4(a1, factors[1], Vl);
          if constexpr (Rows >= 4) {
            a2 = __riscv_vfmul_vf_f32m4(a2, factors[2], Vl);
            a3 = __riscv_vfmul_vf_f32m4(a3, factors[3], Vl);
          }
          if constexpr (Rows == 6) {
            a4 = __riscv_vfmul_vf_f32m4(a4, factors[4], Vl);
            a5 = __riscv_vfmul_vf_f32m4(a5, factors[5], Vl);
          }
        }
      }
      const float* p = score + slice * ScoreStride + r;
      const auto* b = panel.value + slice * ValuePitch +
                      (TiledValue ? col * PanelKeys : col);
      if constexpr (Rows == 6) {
        // Six e32,m4 accumulators leave two groups for widened V. Load pairs
        // into the upper half of each group and accumulate in ascending K.
        static_assert(ScoreStride * sizeof(float) == 512);
        int pairs = SoftmaxKeys / 2;
        const __bf16* next;
        asm volatile(
            "1:\n"
            "vl2re16.v v26, (%[values])\n"
            "addi %[next], %[values], %[value_step]\n"
            "vl2re16.v v30, (%[next])\n"
            "vsetvli zero, %[vl], e16,m2,ta,ma\n"
            "vfwcvtbf16.f.f.v v24, v26\n"
            "flw ft0, 0(%[prob])\nflw ft1, 4(%[prob])\n"
            "flw ft2, 8(%[prob])\nflw ft3, 12(%[prob])\n"
            "flw ft4, 16(%[prob])\nflw ft5, 20(%[prob])\n"
            "vfwcvtbf16.f.f.v v28, v30\n"
            "flw ft6, 512(%[prob])\nflw ft7, 516(%[prob])\n"
            "flw ft8, 520(%[prob])\nflw ft9, 524(%[prob])\n"
            "flw ft10, 528(%[prob])\nflw ft11, 532(%[prob])\n"
            "vsetvli zero, %[vl], e32,m4,ta,ma\n"
            "vfmacc.vf %[a0], ft0, v24\nvfmacc.vf %[a1], ft1, v24\n"
            "vfmacc.vf %[a2], ft2, v24\nvfmacc.vf %[a3], ft3, v24\n"
            "vfmacc.vf %[a4], ft4, v24\nvfmacc.vf %[a5], ft5, v24\n"
            "vfmacc.vf %[a0], ft6, v28\nvfmacc.vf %[a1], ft7, v28\n"
            "vfmacc.vf %[a2], ft8, v28\nvfmacc.vf %[a3], ft9, v28\n"
            "vfmacc.vf %[a4], ft10, v28\nvfmacc.vf %[a5], ft11, v28\n"
            "addi %[prob], %[prob], 1024\n"
            "addi %[values], %[values], %[value_pair]\n"
            "addi %[pairs], %[pairs], -1\nbnez %[pairs], 1b\n"
            : [a0] "+&vr"(a0), [a1] "+&vr"(a1), [a2] "+&vr"(a2),
              [a3] "+&vr"(a3), [a4] "+&vr"(a4), [a5] "+&vr"(a5),
              [prob] "+&r"(p), [values] "+&r"(b), [pairs] "+&r"(pairs),
              [next] "=&r"(next)
            : [vl] "r"(Vl), [value_step] "i"(ValuePitch * sizeof(__bf16)),
              [value_pair] "i"(2 * ValuePitch * sizeof(__bf16))
            : "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31", "ft0",
              "ft1", "ft2", "ft3", "ft4", "ft5", "ft6", "ft7", "ft8", "ft9",
              "ft10", "ft11", "vl", "vtype", "memory");
      } else {
#pragma clang loop unroll_count(2)
        for (int k = 0; k < SoftmaxKeys; ++k) {
          const auto bf = __riscv_vle16_v_bf16m2(b, Vl);
          const auto v = __riscv_vfwcvtbf16_f_f_v_f32m4(bf, Vl);
          a0 = __riscv_vfmacc_vf_f32m4(a0, p[0], v, Vl);
          a1 = __riscv_vfmacc_vf_f32m4(a1, p[1], v, Vl);
          if constexpr (Rows == 4) {
            a2 = __riscv_vfmacc_vf_f32m4(a2, p[2], v, Vl);
            a3 = __riscv_vfmacc_vf_f32m4(a3, p[3], v, Vl);
          }
          p += ScoreStride;
          b += ValuePitch;
        }
      }
    }
    __riscv_vse32_v_f32m4(out + 0 * Width, a0, Vl);
    __riscv_vse32_v_f32m4(out + 1 * Width, a1, Vl);
    if constexpr (Rows >= 4) {
      __riscv_vse32_v_f32m4(out + 2 * Width, a2, Vl);
      __riscv_vse32_v_f32m4(out + 3 * Width, a3, Vl);
    }
    if constexpr (Rows == 6) {
      __riscv_vse32_v_f32m4(out + 4 * Width, a4, Vl);
      __riscv_vse32_v_f32m4(out + 5 * Width, a5, Vl);
    }
  }
}

template <bool Rescale, bool TiledValue>
void pv_rows_with_tail(ComputeStorage& scratch, const float* score,
                       const Panel& panel, int owner, int first_key, int keys,
                       int begin, int end, int col, int rescale_mask) {
  const int bulk = begin + (end - begin) / 6 * 6;
  pv_rows<Rescale, 6, TiledValue>(scratch, score, panel, owner, first_key, keys,
                                  begin, bulk, col, rescale_mask);
  // Each query contributes Group rows, so the tail has two or four rows.
  if (end - bulk == 4) {
    pv_rows<Rescale, 4, TiledValue>(scratch, score, panel, owner, first_key,
                                    keys, bulk, end, col, rescale_mask);
  } else if (end != bulk) {
    pv_rows<Rescale, 2, TiledValue>(scratch, score, panel, owner, first_key,
                                    keys, bulk, end, col, rescale_mask);
  }
}

template <bool TiledValue>
void pv_panel_impl(ComputeStorage& scratch, const float* score,
                   const Panel& panel, int owner, int first_key, int keys,
                   int begin, int end, int col, int rescale_mask) {
  if (rescale_mask) {
    pv_rows_with_tail<true, TiledValue>(scratch, score, panel, owner, first_key,
                                        keys, begin, end, col, rescale_mask);
  } else {
    pv_rows_with_tail<false, TiledValue>(scratch, score, panel, owner,
                                         first_key, keys, begin, end, col,
                                         rescale_mask);
  }
}

void pv_panel(ComputeStorage& scratch, const float* score, const Panel& panel,
              int owner, int first_key, int keys, int begin, int end, int col,
              int rescale_mask, bool tiled_kv) {
  if (tiled_kv) {
    pv_panel_impl<true>(scratch, score, panel, owner, first_key, keys, begin,
                        end, col, rescale_mask);
  } else {
    pv_panel_impl<false>(scratch, score, panel, owner, first_key, keys, begin,
                         end, col, rescale_mask);
  }
}

void write_output(const PaccAttentionRequest& attn, const QueryBlock& block,
                  int begin, const float* partial, const float* sum, int rows) {
  for (int r = 0; r < rows; ++r) {
    auto* out = reinterpret_cast<__bf16*>(attn.output) +
                (long(block.begin + begin + r / Group) * Heads +
                 block.head * Group + r % Group) *
                    Width;
    const float inv = 1.0f / sum[r];
    auto v = __riscv_vle32_v_f32m8(partial + r * Width, Width);
    v = __riscv_vfmul_vf_f32m8(v, inv, Width);
    __riscv_vse16_v_bf16m4(out, __riscv_vfncvtbf16_f_f_w_bf16m4(v, Width),
                           Width);
  }
}

void prepare_scores(ComputeStorage& scratch, SoftmaxState& state, Panel& panel,
                    float* score, int owner, int position, int q0, int q1,
                    int first_key, int keys) {
  if (q1) {
    if (keys > Tile)
      qk<true, true>(scratch.q[0], scratch.q[1], panel, score, score + Tile);
    else
      qk<true, false>(scratch.q[0], scratch.q[1], panel, score, score + Tile);
  } else {
    if (keys > Tile)
      qk<false, true>(scratch.q[0], scratch.q[1], panel, score, score + Tile);
    else
      qk<false, false>(scratch.q[0], scratch.q[1], panel, score, score + Tile);
  }
  const int rows = q0 + q1;
  const int query_end = position + rows / Group;
  int local_keys = 0;
  int rescale_mask = 0;
  for (int slice = 0; slice < keys && first_key + slice < query_end;
       slice += SoftmaxKeys) {
    const int subblock = slice / SoftmaxKeys;
    if (softmax(score, state, position, first_key + slice, slice, rows,
                panel.coefficient[owner][subblock])) {
      rescale_mask |= 1 << subblock;
    }
    local_keys += SoftmaxKeys;
  }
  panel.pv_keys[owner] = local_keys;
  panel.rescale_mask[owner] = rescale_mask;
}

#undef VREGS
#undef MATRIX_BF16
#undef MATRIX_END

__pacc_kernel__ void attention_kernel(const pacc_u* worker, void* arg) {
  auto& job = *static_cast<Work*>(arg);
  const auto& attn = job.attention;
  const int role = worker->uid;
  const int owner = role % 2;
  const bool pipeline = job.tiled_kv && attn.kv_tokens >= PipelineMinKvTokens;
  auto& pv_gate = job.pv_gates[owner];
  auto* sram = static_cast<unsigned char*>(worker->sram);
  auto& scratch = *reinterpret_cast<ComputeStorage*>(sram + owner * Bank);
  auto& storage = *reinterpret_cast<Panel*>(sram + (2 + owner) * Bank);
  const auto scores_for = [&](int index) {
    return pipeline && index % 2 ? storage.alternate_score : scratch.score;
  };
  bool valid = true;
  int ordinal = 0;
  int checked_head = -1;
  int checked_keys = 0;
  for (int i = 0; i < job.count; ++i) {
    const auto& block = job.blocks[i];
    if (checked_head != block.head) {
      checked_head = block.head;
      checked_keys = 0;
    }
    const int max_key =
        (block.position + block.tokens + SoftmaxKeys - 1) & -SoftmaxKeys;
    const int tiles = (block.tokens + TokensPerTile - 1) / TokensPerTile;
    const int worker_tokens = ((tiles + 1) / 2) * TokensPerTile;
    const int q_offset = owner * worker_tokens;
    const int q_tokens = std::clamp(block.tokens - q_offset, 0, worker_tokens);
    const int q0 = std::min(q_tokens, TokensPerTile) * Group;
    const int q1 = std::max(0, q_tokens - TokensPerTile) * Group;
    const int rows = q0 + q1;
    const int moved_rows =
        pipeline ? std::min(std::max(0, rows - 32), HelperPvRows) : 0;
    const int position = block.position + q_offset;
    SoftmaxState state;
    if (role < 2 && q0) {
      valid &= pack_query(attn, block, q_offset, q0, scratch.q[0]);
      if (q1) {
        valid &=
            pack_query(attn, block, q_offset + TokensPerTile, q1, scratch.q[1]);
      }
    }
    for (int k = 0; k < max_key; k += PanelKeys, ++ordinal) {
      const int keys = std::min(max_key - k, PanelKeys);
      auto& panel = *reinterpret_cast<Panel*>(sram + (2 + ordinal % 2) * Bank);
      auto* score = scores_for(ordinal);
      auto& gate = job.gates[ordinal % 2];
      const int generation = (ordinal / 2) * 2;
      if (role >= 2) {
        // Preload the next panel before helping the paired core with current
        // PV.
        for (int ahead = k == 0 ? 0 : 1; ahead <= 1; ++ahead) {
          const int key_begin = k + ahead * PanelKeys;
          if (key_begin >= max_key) break;
          const int preparing = ordinal + ahead;
          auto& pack_gate = job.gates[preparing % 2];
          const int pack_generation = (preparing / 2) * 2;
          while (__atomic_load_n(&pack_gate.consumed, __ATOMIC_ACQUIRE) !=
                 pack_generation) {
          }
          auto& next_panel =
              *reinterpret_cast<Panel*>(sram + (2 + preparing % 2) * Bank);
          const int count = std::min(PanelKeys, max_key - key_begin);
          // Every block starts from key zero, and the cache is immutable for
          // the duration of this launch. Each loader validates new keys once.
          const bool check = !pipeline || key_begin + count > checked_keys;
          if (role == 2) {
            valid &= check ? pack_key<true>(attn, block, next_panel, key_begin,
                                            count, job.tiled_kv)
                           : pack_key<false>(attn, block, next_panel, key_begin,
                                             count, job.tiled_kv);
          } else {
            valid &= check ? pack_value<true>(attn, block, next_panel,
                                              key_begin, count, job.tiled_kv)
                           : pack_value<false>(attn, block, next_panel,
                                               key_begin, count, job.tiled_kv);
          }
          checked_keys = std::max(checked_keys, key_begin + count);
          __atomic_add_fetch(&pack_gate.packed, 1, __ATOMIC_ACQ_REL);
        }
        if (q0 && k < position + q_tokens) {
          while (__atomic_load_n(&pv_gate.ready, __ATOMIC_ACQUIRE) !=
                 ordinal + 1) {
          }
          const int mask = panel.rescale_mask[owner];
          const int local_keys = panel.pv_keys[owner];
          pv_panel(scratch, score, panel, owner, k, local_keys, 0, rows,
                   Width / 2, mask, job.tiled_kv);
          if (moved_rows) {
            pv_panel(scratch, score, panel, owner, k, local_keys,
                     rows - moved_rows, rows, 0, mask, job.tiled_kv);
          }
          __atomic_store_n(&pv_gate.done, ordinal + 1, __ATOMIC_RELEASE);
        }
      } else {
        while (__atomic_load_n(&gate.packed, __ATOMIC_ACQUIRE) !=
               generation + 2) {
        }
        if (q0 && k < position + q_tokens) {
          if (!pipeline || k == 0) {
            prepare_scores(scratch, state, panel, score, owner, position, q0,
                           q1, k, keys);
          }
          __atomic_store_n(&pv_gate.ready, ordinal + 1, __ATOMIC_RELEASE);
          pv_panel(scratch, score, panel, owner, k, panel.pv_keys[owner], 0,
                   rows - moved_rows, 0, panel.rescale_mask[owner],
                   job.tiled_kv);
          const int next_key = k + PanelKeys;
          if (pipeline && next_key < position + q_tokens) {
            // The paired core still uses this panel's probabilities. Prepare
            // the next panel in the separate score buffer while it finishes PV.
            const int next = ordinal + 1;
            auto& next_gate = job.gates[next % 2];
            const int next_packed = (next / 2) * 2 + 2;
            while (__atomic_load_n(&next_gate.packed, __ATOMIC_ACQUIRE) !=
                   next_packed) {
            }
            auto& next_panel =
                *reinterpret_cast<Panel*>(sram + (2 + next % 2) * Bank);
            prepare_scores(scratch, state, next_panel, scores_for(next), owner,
                           position, q0, q1, next_key,
                           std::min(max_key - next_key, PanelKeys));
          }
          while (__atomic_load_n(&pv_gate.done, __ATOMIC_ACQUIRE) !=
                 ordinal + 1) {
          }
        }
        __atomic_add_fetch(&gate.consumed, 1, __ATOMIC_ACQ_REL);
      }
    }
    if (role < 2 && q0) {
      write_output(attn, block, q_offset, scratch.partial, state.sum, q0);
      if (q1) {
        write_output(attn, block, q_offset + TokensPerTile,
                     scratch.partial + Tile * Width, state.sum + Tile, q1);
      }
    }
  }
  __atomic_store_n(job.valid + role, valid, __ATOMIC_RELEASE);
}

}  // namespace

// Measured causal work share for P870 alongside the four PACC devices.
extern "C" int rvv_pacc_attention_cpu_share() { return 38; }

extern "C" int rvv_pacc_attention_cpu_share_for_kv(int kv_tokens) {
  return kv_tokens >= PipelineMinKvTokens ? 37 : rvv_pacc_attention_cpu_share();
}

// CPU work fraction in thousandths with reusable packed queries on P870.
extern "C" int rvv_pacc_attention_cpu_share_with_packed_query() { return 385; }

extern "C" int rvv_pacc_attention_cpu_share_with_paired_pv() { return 400; }

struct PaccAttentionWorkspace {
  std::array<std::vector<QueryBlock>, Devices> blocks;
  std::array<Work, Devices> jobs{};
  std::array<unsigned long, Devices> tickets{};
  bool in_flight = false;
};

PaccAttentionWorkspace* create_pacc_attention_workspace() {
  return new (std::nothrow) PaccAttentionWorkspace;
}

void destroy_pacc_attention_workspace(PaccAttentionWorkspace* workspace) {
  delete workspace;
}

int submit_pacc_attention(PaccAttentionWorkspace& workspace,
                          pacc* const* handles,
                          const PaccAttentionRequest& request, bool tiled_kv) {
  if (workspace.in_flight) return -EBUSY;
  if (request.query_tokens <= 0 || request.kv_tokens < request.query_tokens ||
      request.kv_tokens > std::numeric_limits<int>::max() - PanelKeys ||
      request.page_size <= 0 || request.page_size % SoftmaxKeys != 0 ||
      (request.kv_tokens - request.query_tokens) % SoftmaxKeys != 0) {
    return -EINVAL;
  }
  const int prefix = request.kv_tokens - request.query_tokens;
  try {
    for (auto& queue : workspace.blocks) queue.clear();
    const int blocks =
        (request.query_tokens + TokensPerBlock - 1) / TokensPerBlock;
    const int tail = request.query_tokens - (blocks - 1) * TokensPerBlock;
    const bool split_tail = tiled_kv && request.kv_tokens >= PipelineMinKvTokens &&
                            blocks % 2 && tail >= 2 * TokensPerTile;
    int next = 0;
    for (int h = 0; h < Heads / Group; ++h) {
      // Start the second head two devices later so each device receives
      // one half tail across the two heads.
      if (split_tail) next = h * (Devices / 2);
      for (int q = 0; q < request.query_tokens; q += TokensPerBlock) {
        const int rows = std::min(TokensPerBlock, request.query_tokens - q);
        if (split_tail && q + rows == request.query_tokens) {
          const int first =
              (rows + TokensPerTile) / (2 * TokensPerTile) * TokensPerTile;
          workspace.blocks[next++ % Devices].push_back({h, q, first, prefix + q});
          workspace.blocks[next++ % Devices].push_back(
              {h, q + first, rows - first, prefix + q + first});
        } else {
          workspace.blocks[next++ % Devices].push_back({h, q, rows, prefix + q});
        }
      }
    }
  } catch (const std::bad_alloc&) {
    return -ENOMEM;
  }

  // First-touch the suffix output on the host before a device writes it.
  const int64_t total = int64_t(request.query_tokens) * Heads * Width;
  const long stride = sysconf(_SC_PAGESIZE) / sizeof(*request.output);
  for (int64_t i = 0; i < total; i += stride) request.output[i] = 0;
  request.output[total - 1] = 0;

  workspace.in_flight = true;
  for (int d = 0; d < Devices; ++d) {
    const auto& queue = workspace.blocks[d];
    if (queue.empty()) continue;
    auto& job = workspace.jobs[d];
    job = {};
    job.attention = request;
    job.tiled_kv = tiled_kv;
    job.blocks = queue.data();
    job.count = static_cast<int>(queue.size());
    workspace.tickets[d] =
        pacc_launch_kernel_nowait(handles[d], attention_kernel, &job);
  }
  return 0;
}

int wait_pacc_attention(PaccAttentionWorkspace& workspace,
                        pacc* const* handles) {
  if (!workspace.in_flight) return 0;
  bool valid = true;
  for (int d = 0; d < Devices; ++d) {
    if (workspace.blocks[d].empty()) continue;
    pacc_wait_kernel(handles[d], workspace.tickets[d]);
    for (int w = 0; w < Workers; ++w) {
      valid &= __atomic_load_n(workspace.jobs[d].valid + w, __ATOMIC_ACQUIRE);
    }
  }
  workspace.in_flight = false;
  return valid ? 0 : -ERANGE;
}
