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
#include <type_traits>
#include <vector>
#include <unistd.h>

#include <sifive_vector.h>

#include "pacc.h"
#include "rvv_kv_layout.hpp"
#include "rvv_pacc_team.hpp"

namespace {

constexpr int Devices = 4;
constexpr int Workers = PaccMatrixTeam::size;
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
constexpr int PipelineMinKvTokens = PanelKeys;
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
  PaccMatrixTeam team;
};

struct ComputeStorage {
  uint16_t q[2][Width * Tile];
  float partial[2 * Tile * Width];
  float score[PanelKeys * 2 * Tile];
};
static_assert(sizeof(ComputeStorage) == Bank);

struct Panel {
  uint16_t key[2][Width * Tile];
  union {
    __bf16 value[PanelKeys * Width];
    _Float16 half_value[PanelKeys * Width];
  };
  alignas(64) float peaks[2][PanelKeys / SoftmaxKeys][ScoreStride];
  bool fp16;
  alignas(64) float coefficient[2][PanelKeys / SoftmaxKeys][2 * Tile];
  int rescale_mask[2];
  int pv_keys[2];
  alignas(64) float alternate_score[PanelKeys * ScoreStride];
};
static_assert(sizeof(Panel) <= Bank);

// TK=2 consumes the two K lanes from register groups four registers
// apart. Apply the same permutation to each eight-row group of Q and K.
constexpr int matrix_row(int d) {
  return (d & ~7) + ((d & 1) << 2) + ((d & 7) >> 1);
}
static_assert(Width % 8 == 0 && SoftmaxKeys % 2 == 0);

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
    uint16_t* out = dst + matrix_row(d) * Tile;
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

// Each 32-key stripe holds two rows per X390 register. For every eight
// rows, vslideup joins the even rows and tail-undisturbed vslidedown
// joins the odd rows, giving two contiguous stores in matrix_row order.
// Check max(|x|) and min(|x|-1) over the *original* BF16 bits. Unsigned
// subtraction maps both signs of zero to 0xffff for the lower bound.
template <bool Validate>
inline bool pack_key_pair(const uint16_t* left, const uint16_t* right,
                          uint16_t* dst) {
  static_assert(Width == 256 && Tile == 64 && SoftmaxKeys == 32);
  static_assert(MinMagnitude > 0);
  long loops = Width / 8, length, bad;
  asm volatile(
      R"(
        .if %[check]
          vsetvli %[length], zero, e16, m4, ta, ma
          vmv.v.i v24, 0
          vmv.v.i v28, -1
        .endif
        1:
        vl4re16.v v0, (%[left])
        addi %[left], %[left], 512
        vl4re16.v v8, (%[right])
        addi %[right], %[right], 512
        .if %[check]
          vsetvli %[length], zero, e16, m4, ta, ma
          vand.vx v4, v0, %[mag]
          vand.vx v12, v8, %[mag]
          vmaxu.vv v24, v24, v4
          vadd.vi v4, v4, -1
          vmaxu.vv v24, v24, v12
          vadd.vi v12, v12, -1
          vminu.vv v28, v28, v4
          vminu.vv v28, v28, v12
        .endif
        vmv4r.v v16, v0
        vsetvli %[length], zero, e16, m1, ta, ma
        vslideup.vx v16, v8, %[vl]
        vslideup.vx v17, v9, %[vl]
        vslideup.vx v18, v10, %[vl]
        vslideup.vx v19, v11, %[vl]
        vs4r.v v16, (%[dst])
        addi %[dst], %[dst], 512
        vsetvli zero, %[vl], e16, m1, tu, ma
        vslidedown.vx v8, v0, %[vl]
        vslidedown.vx v9, v1, %[vl]
        vslidedown.vx v10, v2, %[vl]
        vslidedown.vx v11, v3, %[vl]
        vs4r.v v8, (%[dst])
        addi %[dst], %[dst], 512
        addi %[loops], %[loops], -1
        bnez %[loops], 1b
        .if %[check]
          vsetvli %[length], zero, e16, m4, ta, ma
          vmsgtu.vx v0, v24, %[high]
          vmsltu.vx v1, v28, %[low]
          vmor.mm v0, v0, v1
          vfirst.m %[bad], v0
        .endif
      )"
      : [left] "+&r"(left), [right] "+&r"(right), [dst] "+&r"(dst),
        [loops] "+&r"(loops), [length] "=&r"(length), [bad] "=&r"(bad)
      : [check] "i"(Validate), [vl] "r"(SoftmaxKeys),
        [mag] "r"(Validate ? 0x7fff : 0),
        [high] "r"(Validate ? MaxMagnitude : 0),
        [low] "r"(Validate ? MinMagnitude - 1 : 0)
      : "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10",
        "v11", "v12", "v13", "v14", "v15", "v16", "v17", "v18", "v19", "v24",
        "v25", "v26", "v27", "v28", "v29", "v30", "v31", "vl", "vtype",
        "memory");
  return !Validate || bad < 0;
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
      if (pitch == SoftmaxKeys && take == SoftmaxKeys && keys == Tile &&
          copied == 0 && __riscv_vlenb() == 128) {
        // Stripes can straddle nonconsecutive physical pages.
        const uint16_t* second =
            page_offset + SoftmaxKeys == attn.page_size
                ? attn.key +
                      attn.pages[pos / attn.page_size + 1] * attn.cache_stride +
                      head
                : page + SoftmaxKeys * Width;
        valid &= pack_key_pair<Validate>(page, second, panel.key[half]);
        copied += Tile;
        continue;
      }
      if constexpr (!Validate) {
        // A full X390 register holds two contiguous rows. Store the low then
        // high halves of each group of four registers in matrix_row order.
        if (pitch == SoftmaxKeys && take == SoftmaxKeys &&
            __riscv_vlenb() == 128) {
          static_assert(Width == 256 && Tile == 64 && SoftmaxKeys == 32);
          auto* src = page;
          auto* dst = panel.key[half] + copied;
          long loops = Width / 8;
          asm volatile(
              R"(
            vsetvli zero, %[vl], e16, m1, ta, ma
            1:
            vl4re16.v v0, (%[src])
            addi %[src], %[src], 512
            vslidedown.vx v4, v0, %[vl]
            vslidedown.vx v5, v1, %[vl]
            vslidedown.vx v6, v2, %[vl]
            vslidedown.vx v7, v3, %[vl]
            .irp v, v0,v1,v2,v3,v4,v5,v6,v7
              vse16.v \v, (%[dst])
              addi %[dst], %[dst], 128
            .endr
            addi %[loops], %[loops], -1
            bnez %[loops], 1b
          )"
              : [src] "+&r"(src), [dst] "+&r"(dst), [loops] "+&r"(loops)
              : [vl] "r"(SoftmaxKeys)
              : "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "vl", "vtype",
                "memory");
          copied += take;
          continue;
        }
      }
      auto invalid = __riscv_vmclr_m_b16(take);
      for (int d = 0; d < Width; ++d) {
        uint16_t* dst = panel.key[half] + matrix_row(d) * Tile + copied;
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
        __riscv_vse16_v_u16m1(panel.key[half] + matrix_row(d) * Tile + keys,
                              zero, Tile - keys);
    }
  }
  return valid;
}

// Join four V32 stripes into consecutive 128-column panel rows. Each X390
// register holds two input rows. For stripes A/B, slide up B's even row
// into A, then slide A's original odd row into the low half of B. Repeat
// for C/D so the eight registers can be converted and stored together.
template <bool Validate, bool Fp16>
inline bool pack_value_stripe(const __bf16* input, void* out) {
  static_assert(SoftmaxKeys == 32 && Width == 256);
  constexpr int Columns = cpu_attention::RvvTiledValueWidth;
  static_assert(Columns == 32);
  constexpr int stride = SoftmaxKeys * Columns;
  const auto* b = input + stride;
  const auto* c = input + 2 * stride;
  const auto* d = input + 3 * stride;
  // BF16 0x4780 is 65536, 0x7f80 is infinity. The shifted bits below
  // discard the sign before comparing against the first invalid value.
  constexpr int limit = (Fp16 ? 0x4780 : 0x7f80) << 1;
  long n, bad, loops = SoftmaxKeys / 4;
  asm volatile(
      R"(
          .if %[check]
            vsetvli %[n], zero, e16, m4, ta, ma
            vmv.v.i v12, 0
          .endif
          1:
          vl1re16.v v0, (%[a])
          vl1re16.v v1, (%[c])
          vl1re16.v v2, (%[b])
          vl1re16.v v3, (%[d])
          addi %[a], %[a], 128
          addi %[c], %[c], 128
          addi %[b], %[b], 128
          addi %[d], %[d], 128
          vl1re16.v v4, (%[a])
          vl1re16.v v5, (%[c])
          vl1re16.v v6, (%[b])
          vl1re16.v v7, (%[d])
          addi %[a], %[a], 128
          addi %[c], %[c], 128
          addi %[b], %[b], 128
          addi %[d], %[d], 128
          vmv2r.v v8, v0
          vmv2r.v v10, v4
          vsetvli %[n], zero, e16, m1, ta, ma
          vslideup.vx v0, v2, %[cols]
          vslideup.vx v1, v3, %[cols]
          vslideup.vx v4, v6, %[cols]
          vslideup.vx v5, v7, %[cols]
          vsetvli zero, %[cols], e16, m1, tu, ma
          vslidedown.vx v2, v8, %[cols]
          vslidedown.vx v3, v9, %[cols]
          vslidedown.vx v6, v10, %[cols]
          vslidedown.vx v7, v11, %[cols]
          .if %[fp] || %[check]
            vsetvli %[n], zero, e16, m4, ta, ma
          .endif
          .if %[fp]
            vfwcvtbf16.f.f.v v16, v0
            vfwcvtbf16.f.f.v v24, v4
          .endif
          .if %[check]
            vsll.vi v8, v0, 1
            vmaxu.vv v12, v8, v12
            vsll.vi v8, v4, 1
            vmaxu.vv v12, v8, v12
          .endif
          .if %[fp]
            vfncvt.f.f.w v0, v16
            vfncvt.f.f.w v4, v24
          .endif
          vs8r.v v0, (%[out])
          addi %[out], %[out], 1024
          addi %[loops], %[loops], -1
          bnez %[loops], 1b
          .if %[check]
            vmsgtu.vx v0, v12, %[threshold]
            vfirst.m %[bad], v0
          .endif
        )"
      : [a] "+&r"(input), [b] "+&r"(b), [c] "+&r"(c), [d] "+&r"(d),
        [out] "+&r"(out), [loops] "+&r"(loops), [n] "=&r"(n), [bad] "=&r"(bad)
      : [check] "i"(Validate), [fp] "i"(Fp16), [cols] "r"(Columns),
        [threshold] "r"(Validate ? limit - 1 : 0)
      : "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10",
        "v11", "v12", "v13", "v14", "v15", "v16", "v17", "v18", "v19", "v20",
        "v21", "v22", "v23", "v24", "v25", "v26", "v27", "v28", "v29", "v30",
        "v31", "vl", "vtype", "memory");
  return !Validate || bad < 0;
}

template <bool Validate, bool Fp16>
bool pack_tiled_value(const PaccAttentionRequest& attn, const QueryBlock& block,
                      Panel& panel, int first, int count) {
  constexpr int Columns = Width / 2;
  constexpr int Stripe = cpu_attention::RvvTiledValueWidth;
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
      const auto* src = base + half * SoftmaxKeys * Columns + lane * Stripe;
      const int offset_v = (half * PanelKeys + copied) * Columns;
      if (take == SoftmaxKeys && __riscv_vlenb() == 128) {
        void* out = Fp16 ? static_cast<void*>(panel.half_value + offset_v)
                         : static_cast<void*>(panel.value + offset_v);
        valid &= pack_value_stripe<Validate, Fp16>(src, out);
        continue;
      }
      // A complete 32-column row fits in e16,m4 even at VLEN=128.
      for (int col = 0; col < Columns; col += Stripe) {
        for (int row = 0; row < take; ++row) {
          const int dst = offset_v + row * Columns + col;
          const auto values = __riscv_vle16_v_bf16m4(
              src + col * SoftmaxKeys + row * Stripe, Stripe);
          if constexpr (Validate) {
            const auto bits = __riscv_vreinterpret_v_bf16m4_u16m4(values);
            const auto mag = __riscv_vand_vx_u16m4(bits, 0x7fff, Stripe);
            const auto bad =
                __riscv_vmsgeu_vx_u16m4_b4(mag, Fp16 ? 0x4780 : 0x7f80, Stripe);
            valid &= __riscv_vfirst_m_b4(bad, Stripe) < 0;
          }
          if constexpr (Fp16) {
            const auto wide = __riscv_vfwcvtbf16_f_f_v_f32m8(values, Stripe);
            __riscv_vse16_v_f16m4(panel.half_value + dst,
                                  __riscv_vfncvt_f_f_w_f16m4(wide, Stripe),
                                  Stripe);
          } else {
            __riscv_vse16_v_bf16m4(panel.value + dst, values, Stripe);
          }
        }
      }
    }
    copied += take;
  }
  return valid;
}

template <bool Validate>
bool pack_value(const PaccAttentionRequest& attn, const QueryBlock& block,
                Panel& panel, int first, int count, bool tiled_kv) {
  // pack_key already clears trailing lanes. Clear the corresponding V
  // lanes too, before converting the live rows. A masked probability
  // times a stale NaN still gives a NaN. Both 16-bit formats use +0.
  if (const int used = count % SoftmaxKeys) {
    const int padding = SoftmaxKeys - used;
    const int columns = tiled_kv ? Width / 2 : Width;
    for (int half = 0; half * columns < Width; ++half) {
      const int offset = (half * PanelKeys + count) * columns;
      __builtin_memset(panel.value + offset, 0,
                       padding * columns * sizeof(panel.value[0]));
    }
  }
  // Publish the panel format together with the packed data. Repack large V
  // in BF16 so finite outliers cannot overflow the FP16 matrix operands.
  panel.fp16 =
      tiled_kv && attn.kv_tokens >= PipelineMinKvTokens &&
      pack_tiled_value<Validate, true>(attn, block, panel, first, count);
  if (panel.fp16) return true;
  if (tiled_kv)
    return pack_tiled_value<Validate, false>(attn, block, panel, first, count);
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
inline void qk_tiles(const uint16_t* a0, const uint16_t* a1,
                     const Panel& panel) {
  const uint16_t* b0 = panel.key[0];
  const uint16_t* b1 = panel.key[1];
  int blocks = Width / 8;
  asm volatile(
      MATRIX_BF16
      "sf.vsettnt zero, %[edge], e16alt, w2\n"
      "sf.vsettm zero, %[edge]\n"
      "sf.vsettk zero, %[depth]\n"
      "sf.vtzero.t mt0\n"
      ".if %[two_k]\nsf.vtzero.t mt4\n.endif\n"
      ".if %[two_q]\nsf.vtzero.t mt8\n.endif\n"
      ".if %[two_q] && %[two_k]\nsf.vtzero.t mt12\n.endif\n"
      "1:\n"
      "vl8re16.v v0, (%[a0])\n"
      "addi %[a0], %[a0], 1024\n"
      "vl8re16.v v16, (%[b0])\n"
      "addi %[b0], %[b0], 1024\n"
      ".if %[two_k]\nvl8re16.v v24, (%[b1])\naddi %[b1], %[b1], 1024\n.endif\n"
      ".if %[two_q]\nvl8re16.v v8, (%[a1])\naddi %[a1], %[a1], 1024\n.endif\n"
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
      : [edge] "r"(Tile), [depth] "r"(2), [two_q] "i"(TwoQ), [two_k] "i"(TwoK)
      : VREGS);
}

template <bool TwoQ, bool TwoK>
void qk(const uint16_t* a0, const uint16_t* a1, const Panel& panel,
        float* score0, float* score1, float* peaks) {
  qk_tiles<TwoQ, TwoK>(a0, a1, panel);
  long t0 = 1L << 24, t4 = t0 | (4L << 27);
  long t8 = t0 | (8L << 27), t12 = t0 | (12L << 27);
  long count = Tile;
  float* score_k1 = score0 + 2 * Tile * Tile;
  float* score_qk1 = score1 + 2 * Tile * Tile;
  if constexpr (TwoQ && TwoK) {
    // Collect one maximum per 32 keys as we write the four score tiles.
    // Masked rows still take the causal scan in softmax.
    static_assert(SoftmaxKeys == 32 && ScoreStride == 128);
    long runs;
    const float neg = -std::numeric_limits<float>::infinity();
    asm volatile(MATRIX_BF16
                 "sf.vsettnt zero, %[edge], e32, w1\n"
                 "1:\n"
                 "vfmv.v.f v8, %[neg]\nvfmv.v.f v10, %[neg]\n"
                 "vfmv.v.f v12, %[neg]\nvfmv.v.f v14, %[neg]\n"
                 "li %[runs], 32\n"
                 "2:\n"
                 "sf.vtmv.v.t v0, %[t0]\nsf.vtmv.v.t v2, %[t8]\n"
                 "sf.vtmv.v.t v4, %[t4]\nsf.vtmv.v.t v6, %[t12]\n"
                 "addi %[t0], %[t0], 1\naddi %[t8], %[t8], 1\n"
                 "addi %[t4], %[t4], 1\naddi %[t12], %[t12], 1\n"
                 "vfmax.vv v8, v0, v8\nvfmax.vv v10, v2, v10\n"
                 "vfmax.vv v12, v4, v12\nvfmax.vv v14, v6, v14\n"
                 "vse32.v v0, (%[s0])\nvse32.v v2, (%[s1])\n"
                 "vse32.v v4, (%[s2])\nvse32.v v6, (%[s3])\n"
                 "addi %[s0], %[s0], 512\naddi %[s1], %[s1], 512\n"
                 "addi %[s2], %[s2], 512\naddi %[s3], %[s3], 512\n"
                 "addi %[runs], %[runs], -1\nbnez %[runs], 2b\n"
                 "vse32.v v8, (%[peak])\naddi %[peak], %[peak], 256\n"
                 "vse32.v v10, (%[peak])\naddi %[peak], %[peak], 768\n"
                 "vse32.v v12, (%[peak])\naddi %[peak], %[peak], 256\n"
                 "vse32.v v14, (%[peak])\naddi %[peak], %[peak], -768\n"
                 "addi %[count], %[count], -32\nbnez %[count], 1b\n"
                 "sf.vtdiscard\n" MATRIX_END
                 : [s0] "+&r"(score0), [s1] "+&r"(score1), [s2] "+&r"(score_k1),
                   [s3] "+&r"(score_qk1), [t0] "+&r"(t0), [t4] "+&r"(t4),
                   [t8] "+&r"(t8), [t12] "+&r"(t12), [runs] "=&r"(runs),
                   [peak] "+&r"(peaks), [count] "+&r"(count)
                 : [neg] "f"(neg), [edge] "r"(Tile)
                 : VREGS);
    return;
  }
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
  // X390 only. Keep the FP32 lower bound for masked scores.
  const auto clipped = __riscv_vfmax_vf_f32m4(x, -87.3365447505f, rows);
  return __riscv_sf_vfexp_v_f32m4(clipped, rows);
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
  const auto probability =
      prob_exp(__riscv_vfsub_vv_f32m4(x, maximum, rows), rows);
  __riscv_vse32_v_f32m4(p, probability, rows);
  return probability;
}

inline vfloat32m4_t exp_pair(float* p, int lane, vfloat32m4_t maximum,
                             int rows) {
  const auto a = exp_lane(p, lane, maximum, rows);
  const auto b = exp_lane(p, lane + 16, maximum, rows);
  return __riscv_vfadd_vv_f32m4(a, b, rows);
}

inline vfloat32m4_t exp_sum_column(float* p, int column, vfloat32m4_t maximum,
                                   int rows) {
  const auto c0 = exp_pair(p, column, maximum, rows);
  const auto c1 = exp_pair(p, column + 4, maximum, rows);
  const auto a = __riscv_vfadd_vv_f32m4(c0, c1, rows);
  const auto c2 = exp_pair(p, column + 8, maximum, rows);
  const auto c3 = exp_pair(p, column + 12, maximum, rows);
  const auto b = __riscv_vfadd_vv_f32m4(c2, c3, rows);
  return __riscv_vfadd_vv_f32m4(a, b, rows);
}

bool softmax(float* score, SoftmaxState& state, int pos, int first_key,
             int slice, int rows, float* coefficients, const float* peak) {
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
  if (peak && !mask_lanes) {
    maximum = __riscv_vfmax_vv_f32m4(maximum, __riscv_vle32_v_f32m4(peak, rows),
                                     rows);
  } else {
    for (int k = 0; k < dense; ++k) {
      auto x = __riscv_vle32_v_f32m4(probability + k * ScoreStride, rows);
      maximum = __riscv_vfmax_vv_f32m4(maximum, x, rows);
    }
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

template <bool Rescale, int Rows, bool TiledValue, bool Fp16>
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
      using Value = std::conditional_t<Fp16, _Float16, __bf16>;
      const Value* base;
      if constexpr (Fp16)
        base = panel.half_value;
      else
        base = panel.value;
      const auto* b =
          base + slice * ValuePitch + (TiledValue ? col * PanelKeys : col);
      if constexpr (Rows == 6) {
        // Six e32,m4 accumulators leave two groups for widened V. Load pairs
        // into the upper half of each group and accumulate in ascending K.
        static_assert(ScoreStride * sizeof(float) == 512);
        int pairs = SoftmaxKeys / 2;
        const Value* next;
        asm volatile(
            "1:\n"
            "vl2re16.v v26, (%[values])\n"
            "addi %[next], %[values], %[value_step]\n"
            "vl2re16.v v30, (%[next])\n"
            "vsetvli zero, %[vl], e16,m2,ta,ma\n"
            ".if %[fp16]\nvfwcvt.f.f.v v24, v26\n.else\nvfwcvtbf16.f.f.v v24, "
            "v26\n.endif\n"
            "flw ft0, 0(%[prob])\nflw ft1, 4(%[prob])\n"
            "flw ft2, 8(%[prob])\nflw ft3, 12(%[prob])\n"
            "flw ft4, 16(%[prob])\nflw ft5, 20(%[prob])\n"
            ".if %[fp16]\nvfwcvt.f.f.v v28, v30\n.else\nvfwcvtbf16.f.f.v v28, "
            "v30\n.endif\n"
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
            : [fp16] "i"(Fp16), [vl] "r"(Vl),
              [value_step] "i"(ValuePitch * sizeof(Value)),
              [value_pair] "i"(2 * ValuePitch * sizeof(Value))
            : "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31", "ft0",
              "ft1", "ft2", "ft3", "ft4", "ft5", "ft6", "ft7", "ft8", "ft9",
              "ft10", "ft11", "vl", "vtype", "memory");
      } else {
#pragma clang loop unroll_count(2)
        for (int k = 0; k < SoftmaxKeys; ++k) {
          vfloat32m4_t v;
          if constexpr (Fp16)
            v = __riscv_vfwcvt_f_f_v_f32m4(__riscv_vle16_v_f16m2(b, Vl), Vl);
          else
            v = __riscv_vfwcvtbf16_f_f_v_f32m4(__riscv_vle16_v_bf16m2(b, Vl),
                                               Vl);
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

template <bool Rescale, bool TiledValue, bool Fp16>
void pv_rows_with_tail(ComputeStorage& scratch, const float* score,
                       const Panel& panel, int owner, int first_key, int keys,
                       int begin, int end, int col, int rescale_mask) {
  const int bulk = begin + (end - begin) / 6 * 6;
  pv_rows<Rescale, 6, TiledValue, Fp16>(scratch, score, panel, owner, first_key,
                                        keys, begin, bulk, col, rescale_mask);
  // Each query contributes Group rows, so the tail has two or four rows.
  if (end - bulk == 4) {
    pv_rows<Rescale, 4, TiledValue, Fp16>(scratch, score, panel, owner,
                                          first_key, keys, bulk, end, col,
                                          rescale_mask);
  } else if (end != bulk) {
    pv_rows<Rescale, 2, TiledValue, Fp16>(scratch, score, panel, owner,
                                          first_key, keys, bulk, end, col,
                                          rescale_mask);
  }
}

template <bool TiledValue, bool Fp16>
void pv_panel_impl(ComputeStorage& scratch, const float* score,
                   const Panel& panel, int owner, int first_key, int keys,
                   int begin, int end, int col, int rescale_mask) {
  if (rescale_mask) {
    pv_rows_with_tail<true, TiledValue, Fp16>(scratch, score, panel, owner,
                                              first_key, keys, begin, end, col,
                                              rescale_mask);
  } else {
    pv_rows_with_tail<false, TiledValue, Fp16>(scratch, score, panel, owner,
                                               first_key, keys, begin, end, col,
                                               rescale_mask);
  }
}

// One worker owns 128 rows x 128 columns. The two
// halves of V are already packed in key-major order by pack_tiled_value.
template <bool Load>
inline void move_pv(float* p, long index) {
  float* q = p + Tile;
  long other = index + (4L << 27);
  int rows = Tile;
  asm volatile(MATRIX_BF16
               "sf.vsettnt zero, %[edge], e32, w1\n"
               "1:\n"
               ".if %[load]\n"
               "sf.vlte32 %[i], (%[p])\nsf.vlte32 %[j], (%[q])\n"
               ".else\n"
               "sf.vste32 %[i], (%[p])\nsf.vste32 %[j], (%[q])\n"
               ".endif\n"
               "addi %[p], %[p], 1024\naddi %[q], %[q], 1024\n"
               "addi %[i], %[i], 1\naddi %[j], %[j], 1\n"
               "addi %[n], %[n], -1\nbnez %[n], 1b\n" MATRIX_END
               : [p] "+&r"(p), [q] "+&r"(q), [i] "+&r"(index), [j] "+&r"(other),
                 [n] "+&r"(rows)
               : [edge] "r"(Tile), [load] "i"(Load)
               : "vl", "vtype", "memory");
}

inline void store_partial(float* out) {
  move_pv<false>(out, 0);
  move_pv<false>(out + Tile * Width, 8L << 27);
  asm volatile(MATRIX_BF16 "sf.vtdiscard\n" MATRIX_END ::: "memory");
}

// sf.vtzero clears only TM x TN. Set both dimensions explicitly even
// after vector packing or a discard of the previous accumulator.
inline void start_pv(float* out, bool zero) {
  asm volatile(MATRIX_BF16
               "sf.vsettnt zero, %0, e32, w1\nsf.vsettm zero, %0\n"
               "sf.vtzero.t mt0\nsf.vtzero.t mt4\n"
               "sf.vtzero.t mt8\nsf.vtzero.t mt12\n" MATRIX_END ::"r"(Tile)
               : "vl", "vtype", "memory");
  if (!zero) {
    move_pv<true>(out, 0);
    move_pv<true>(out + Tile * Width, 8L << 27);
  }
}

// Online softmax can change its maximum at a 32-key boundary. Rescale
// the active rows in place before processing the corresponding slice.
inline void scale_pv(const float* coeff, long first) {
  long other = first + (4L << 27);
  int rows = Tile;
  asm volatile(MATRIX_BF16
               "sf.vsettnt zero, %[edge], e32, w1\n"
               "1:\n"
               "flw ft0, 0(%[coeff])\n"
               "sf.vtmv.v.t v0, %[first]\nsf.vtmv.v.t v8, %[other]\n"
               "vfmul.vf v0, v0, ft0\nvfmul.vf v8, v8, ft0\n"
               "sf.vtmv.t.v %[first], v0\nsf.vtmv.t.v %[other], v8\n"
               "addi %[coeff], %[coeff], 4\n"
               "addi %[first], %[first], 1\naddi %[other], %[other], 1\n"
               "addi %[n], %[n], -1\nbnez %[n], 1b\n" MATRIX_END
               : [coeff] "+&r"(coeff), [first] "+&r"(first),
                 [other] "+&r"(other), [n] "+&r"(rows)
               : [edge] "r"(Tile)
               : "ft0", VREGS);
}

// Keep FP32 probabilities on the initial panel, on rescale, and when
// V did not fit FP16. Widen V without losing any more bits. A one-step
// XSfmm product rounds to FP32 before addition, unlike a vector FMA.
template <typename Value>
inline void pv_float(const float* p, const Value* v, int total, int mask,
                     const float (*coeff)[ScoreStride]) {
  static_assert(Tile == 64 && Width == 256 && ScoreStride == 128);
  static_assert(sizeof(Value) == 2 && SoftmaxKeys % 2 == 0);
  int start = 0;
  while (start < total) {
    if (mask & 1) {
      const float* factors = coeff[start / SoftmaxKeys];
      scale_pv(factors, 0);
      scale_pv(factors + Tile, 8L << 27);
    }
    // Bundle consecutive slices up to the next change of scale.
    int keys =
        mask > 1 ? SoftmaxKeys * (1 + __builtin_ctz(mask >> 1)) : total - start;
    start += keys;
    mask >>= keys / SoftmaxKeys;
    asm volatile(
        ".option push\n.option arch,+xsfmm64t,+xsfmm32a32f\n"
        "1:\n"
        "vsetvli zero, %[vl], e16, m2, ta, ma\n"
        "vl2re16.v v24, (%[v])\n"
        "vl4re32.v v0, (%[p])\n"
        "addi %[p], %[p], 512\naddi %[v], %[v], 256\n"
        "vl2re16.v v26, (%[v])\n"
        ".if %[fp16]\nvfwcvt.f.f.v v16, v24\n.else\nvfwcvtbf16.f.f.v v16, "
        "v24\n.endif\n"
        "vl4re32.v v4, (%[p])\n"
        "addi %[p], %[p], 512\naddi %[v], %[v], 256\n"
        ".if %[fp16]\nvfwcvt.f.f.v v20, v26\n.else\nvfwcvtbf16.f.f.v v20, "
        "v26\n.endif\n"
        "sf.vsettnt zero, %[tile], e32, w1\n"
        "sf.vsettm zero, %[tile]\n"
        "sf.vsettk zero, %[depth]\n"
        "sf.mm.f.f mt0, v0, v16\nsf.mm.f.f mt4, v0, v18\n"
        "sf.mm.f.f mt8, v2, v16\nsf.mm.f.f mt12, v2, v18\n"
        "sf.mm.f.f mt0, v4, v20\nsf.mm.f.f mt4, v4, v22\n"
        "sf.mm.f.f mt8, v6, v20\nsf.mm.f.f mt12, v6, v22\n"
        "addi %[n], %[n], -2\nbnez %[n], 1b\n" MATRIX_END
        : [p] "+&r"(p), [v] "+&r"(v), [n] "+&r"(keys)
        : [tile] "r"(Tile), [depth] "r"(1),
          [fp16] "i"(std::is_same_v<Value, _Float16>), [vl] "r"(2 * Tile)
        : VREGS);
  }
}

inline void pv_half(const float* p, const _Float16* v, int keys) {
  asm volatile(MATRIX_BF16
               "sf.vsettnt zero, %[tile], e16, w2\n"
               "sf.vsettm zero, %[tile]\nsf.vsettk zero, %[depth]\n"
               "1:\n"
               "vl2re16.v v0, (%[p])\nvl2re16.v v16, (%[v])\n"
               "addi %[p], %[p], 256\naddi %[v], %[v], 256\n"
               "vl2re16.v v4, (%[p])\nvl2re16.v v20, (%[v])\n"
               "sf.mm.f.f mt0, v0, v16\nsf.mm.f.f mt4, v0, v17\n"
               "sf.mm.f.f mt8, v1, v16\nsf.mm.f.f mt12, v1, v17\n"
               "addi %[p], %[p], 256\naddi %[v], %[v], 256\n"
               "addi %[n], %[n], -2\nbnez %[n], 1b\n" MATRIX_END
               : [p] "+&r"(p), [v] "+&r"(v), [n] "+&r"(keys)
               : [tile] "r"(Tile), [depth] "r"(2)
               : VREGS);
}

// The producer narrows the score buffer only for this exact case.
bool half_scores(const Panel& panel, int first_key, int mask, int rows) {
  return panel.fp16 && first_key && !mask && rows == 2 * Tile;
}

void matrix_pv(float* out, const float* score, const Panel& panel, int group,
               int first_key, int col, bool load, bool store) {
  if (load) start_pv(out, first_key == 0);
  const int mask = panel.rescale_mask[group];
  const int keys = panel.pv_keys[group];
  const int offset = col * PanelKeys;
  if (half_scores(panel, first_key, mask, 2 * Tile)) {
    pv_half(score, panel.half_value + offset, keys);
  } else if (panel.fp16) {
    pv_float(score, panel.half_value + offset, keys, mask,
             panel.coefficient[group]);
  } else {
    pv_float(score, panel.value + offset, keys, mask, panel.coefficient[group]);
  }
  if (store) store_partial(out);
}

void pv_panel(ComputeStorage& scratch, const float* score, const Panel& panel,
              int owner, int first_key, int keys, int begin, int end, int col,
              int rescale_mask, bool tiled_kv) {
  if (panel.fp16) {
    pv_panel_impl<true, true>(scratch, score, panel, owner, first_key, keys,
                              begin, end, col, rescale_mask);
  } else if (tiled_kv) {
    pv_panel_impl<true, false>(scratch, score, panel, owner, first_key, keys,
                               begin, end, col, rescale_mask);
  } else {
    pv_panel_impl<false, false>(scratch, score, panel, owner, first_key, keys,
                                begin, end, col, rescale_mask);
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

// Consume a 64 x 64 QK accumulator as two 32-key softmax slices. The
// register order matches exp_sum_column, including the FP32 sum tree.
// v16 holds the running max, v18 the largest positive delta, v20 the
// denominator, v22 the sum for this slice. Narrow only after reducing.
inline bool fold_scores(long base, const float* maximum, const float* sum,
                        float* updated, _Float16* out) {
  static_assert(Tile == 64 && ScoreStride == 128 && SoftmaxKeys == 32);
  long idx, bad, runs = Tile / SoftmaxKeys;
  auto* p0 = out;
  auto* p1 = out + 16 * ScoreStride;
  auto* p2 = out + 4 * ScoreStride;
  auto* p3 = out + 20 * ScoreStride;
  auto* p4 = out + 8 * ScoreStride;
  auto* p5 = out + 24 * ScoreStride;
  auto* p6 = out + 12 * ScoreStride;
  auto* p7 = out + 28 * ScoreStride;
  asm volatile(MATRIX_BF16 R"(
    sf.vsettnt zero, %[edge], e32, w1
    vle32.v v16, (%[max])
    vle32.v v20, (%[sum])
    vmv.v.i v18, 0
    1:
    .irp col, 0,1,2,3
      addi %[idx], %[base], 0+\col
      sf.vtmv.v.t v0, %[idx]
      addi %[idx], %[base], 16+\col
      sf.vtmv.v.t v2, %[idx]
      addi %[idx], %[base], 4+\col
      sf.vtmv.v.t v4, %[idx]
      addi %[idx], %[base], 20+\col
      sf.vtmv.v.t v6, %[idx]
      addi %[idx], %[base], 8+\col
      sf.vtmv.v.t v8, %[idx]
      addi %[idx], %[base], 24+\col
      sf.vtmv.v.t v10, %[idx]
      addi %[idx], %[base], 12+\col
      sf.vtmv.v.t v12, %[idx]
      addi %[idx], %[base], 28+\col
      sf.vtmv.v.t v14, %[idx]
      .irp reg, v0,v2,v4,v6,v8,v10,v12,v14
        vfsub.vv \reg, \reg, v16
      .endr
      # Use the sum temporaries before exp to shorten the max dependency.
      vfmax.vv v24, v0, v2
      vfmax.vv v26, v4, v6
      vfmax.vv v28, v8, v10
      vfmax.vv v30, v12, v14
      vfmax.vv v24, v24, v26
      vfmax.vv v28, v28, v30
      vfmax.vv v24, v24, v28
      vfmax.vv v18, v18, v24
      .irp reg, v0,v2,v4,v6,v8,v10,v12,v14
        vfmax.vf \reg, \reg, %[low]
      .endr
      .irp reg, v0,v2,v4,v6,v8,v10,v12,v14
        vfmin.vf \reg, \reg, %[high]
      .endr
      .irp reg, v0,v2,v4,v6,v8,v10,v12,v14
        sf.vfexp.v \reg, \reg
      .endr
      vfadd.vv v24, v0, v2
      vfadd.vv v26, v4, v6
      vfadd.vv v28, v8, v10
      vfadd.vv v30, v12, v14
      vfadd.vv v24, v24, v26
      vfadd.vv v28, v28, v30
      .if \col == 0
        vfadd.vv v22, v24, v28
      .else
        vfadd.vv v24, v24, v28
        .if \col == 3
          vfadd.vv v22, v22, v24
        .else
          vfadd.vv v22, v24, v22
        .endif
      .endif
      vsetvli zero, %[edge], e16, m1, ta, ma
      .irp reg, v0,v2,v4,v6,v8,v10,v12,v14
        vfncvt.f.f.w \reg, \reg
      .endr
      vse16.v v0, (%[p0])
      vse16.v v2, (%[p1])
      vse16.v v4, (%[p2])
      vse16.v v6, (%[p3])
      vse16.v v8, (%[p4])
      vse16.v v10, (%[p5])
      vse16.v v12, (%[p6])
      vse16.v v14, (%[p7])
      sf.vsettnt zero, %[edge], e32, w1
      .irp ptr, %[p0],%[p1],%[p2],%[p3],%[p4],%[p5],%[p6],%[p7]
        .if \col == 3
          add \ptr, \ptr, %[step]
        .else
          addi \ptr, \ptr, 256
        .endif
      .endr
    .endr
    vfadd.vv v20, v22, v20
    addi %[base], %[base], 32
    addi %[runs], %[runs], -1
    bnez %[runs], 1b
    vse32.v v20, (%[dst])
    vmfgt.vf v0, v18, %[high]
    vcpop.m %[bad], v0
  )" MATRIX_END
               : [base] "+&r"(base), [runs] "+&r"(runs), [idx] "=&r"(idx),
                 [bad] "=&r"(bad), [p0] "+&r"(p0), [p1] "+&r"(p1),
                 [p2] "+&r"(p2), [p3] "+&r"(p3), [p4] "+&r"(p4), [p5] "+&r"(p5),
                 [p6] "+&r"(p6), [p7] "+&r"(p7)
               : [edge] "r"(Tile), [max] "r"(maximum), [sum] "r"(sum),
                 [dst] "r"(updated),
                 [step] "r"((SoftmaxKeys - 3) * ScoreStride * sizeof(_Float16)),
                 [low] "f"(-87.3365447505f), [high] "f"(8.0f)
               : VREGS);
  return !bad;
}

// Clamp speculative exponents before narrowing. A delta above 8 means
// softmax must rescale. Recompute that panel using the ordinary QK path.
inline bool try_fused_softmax(SoftmaxState& state, _Float16* score) {
  static_assert(PanelKeys == 2 * Tile);
  alignas(64) float tmp[ScoreStride];
  bool valid = true;
  for (int h = 0; h < 2; ++h) {
    auto* out = score + h * Tile;
    float* next = tmp + h * Tile;
    const auto* maximum = state.max + h * Tile;
    const long base = (1L << 24) | (long(h * 8) << 27);
    valid &= fold_scores(base, maximum, state.sum + h * Tile, next, out);
    valid &= fold_scores(base | (4L << 27), maximum, next, next,
                         out + Tile * ScoreStride);
  }
  asm volatile(MATRIX_BF16 "sf.vtdiscard\n" MATRIX_END ::
                   : "vl", "vtype", "memory");
  if (valid) {
    auto sum = __riscv_vle32_v_f32m4(tmp, ScoreStride);
    __riscv_vse32_v_f32m4(state.sum, sum, ScoreStride);
  }
  return valid;
}

void prepare_scores(ComputeStorage& scratch, SoftmaxState& state, Panel& panel,
                    float* score, int owner, int position, int q0, int q1,
                    int first_key, int keys) {
  // Full, unmasked panels can publish FP16 probabilities straight from QK.
  // Leave the online state untouched until every tile passes the scale check.
  if (panel.fp16 && first_key && q0 == Tile && q1 == Tile &&
      keys == PanelKeys && position >= first_key + PanelKeys - 1) {
    qk_tiles<true, true>(scratch.q[0], scratch.q[1], panel);
    if (try_fused_softmax(state, reinterpret_cast<_Float16*>(score))) {
      panel.pv_keys[owner] = PanelKeys;
      panel.rescale_mask[owner] = 0;
      return;
    }
  }
  if (q1) {
    if (keys > Tile)
      qk<true, true>(scratch.q[0], scratch.q[1], panel, score, score + Tile,
                     panel.peaks[owner][0]);
    else
      qk<true, false>(scratch.q[0], scratch.q[1], panel, score, score + Tile,
                      panel.peaks[owner][0]);
  } else {
    if (keys > Tile)
      qk<false, true>(scratch.q[0], scratch.q[1], panel, score, score + Tile,
                      panel.peaks[owner][0]);
    else
      qk<false, false>(scratch.q[0], scratch.q[1], panel, score, score + Tile,
                       panel.peaks[owner][0]);
  }
  const int rows = q0 + q1;
  const int query_end = position + rows / Group;
  int local_keys = 0;
  int rescale_mask = 0;
  for (int slice = 0; slice < keys && first_key + slice < query_end;
       slice += SoftmaxKeys) {
    const int subblock = slice / SoftmaxKeys;
    if (softmax(score, state, position, first_key + slice, slice, rows,
                panel.coefficient[owner][subblock],
                q1 && keys > Tile ? panel.peaks[owner][subblock] : nullptr)) {
      rescale_mask |= 1 << subblock;
    }
    local_keys += SoftmaxKeys;
  }
  if (half_scores(panel, first_key, rescale_mask, rows)) {
    // The FP32 denominator is already complete. Compress in place before
    // publishing the probabilities to the other worker. The running maximum
    // is updated for increases above 8, so exp(score - max) fits FP16.
    for (int i = 0; i < local_keys * rows; i += ScoreStride) {
      auto x = __riscv_vle32_v_f32m4(score + i, ScoreStride);
      __riscv_vse16_v_f16m2(reinterpret_cast<_Float16*>(score) + i,
                            __riscv_vfncvt_f_f_w_f16m2(x, ScoreStride),
                            ScoreStride);
    }
  }
  panel.pv_keys[owner] = local_keys;
  panel.rescale_mask[owner] = rescale_mask;
}

#undef VREGS
#undef MATRIX_BF16
#undef MATRIX_END

// A team with three matrix-capable harts keeps the two QK producers.
// Rank 3 streams K and V using only vectors, and rank 2 accumulates both
// PV groups. The ordinary path keeps the two independent PV pipelines.
template <bool SharedPv>
__pacc_kernel__ void attention_kernel(const pacc_u* worker, void* arg) {
  auto& job = *static_cast<Work*>(arg);
  const auto& attn = job.attention;
  const int role = job.team.rank[worker->uid];
  const int owner = role % 2;
  const bool pipeline = job.tiled_kv && attn.kv_tokens >= PipelineMinKvTokens;
  auto& pv_gate = job.pv_gates[owner];
  auto* sram = static_cast<unsigned char*>(worker->sram);
  auto& scratch = *reinterpret_cast<ComputeStorage*>(sram + owner * Bank);
  const auto scores_for = [&](int index, int group) {
    if (pipeline && index % 2)
      return reinterpret_cast<Panel*>(sram + (2 + group) * Bank)
          ->alternate_score;
    return reinterpret_cast<ComputeStorage*>(sram + group * Bank)->score;
  };
  bool valid = true;
  int ordinal = 0;
  // A single outlier disables the FP16 validation shortcut for this head.
  bool all_half = true;
  int checked_head = -1;
  int checked_keys = 0;
  for (int i = 0; i < job.count; ++i) {
    const auto& block = job.blocks[i];
    if (checked_head != block.head) {
      all_half = true;
      checked_head = block.head;
      checked_keys = 0;
    }
    const int max_key =
        (block.position + block.tokens + SoftmaxKeys - 1) & -SoftmaxKeys;
    const int tiles = (block.tokens + TokensPerTile - 1) / TokensPerTile;
    const int worker_tokens = (tiles + 1) / 2 * TokensPerTile;
    const int q_offset = owner * worker_tokens;
    const int q_tokens = std::clamp(block.tokens - q_offset, 0, worker_tokens);
    const int q0 = std::min(q_tokens, TokensPerTile) * Group;
    const int q1 = std::max(0, q_tokens - TokensPerTile) * Group;
    const int rows = q0 + q1;
    const int position = block.position + q_offset;
    // A loader may hold one 128-column FP32 partial in mt0..mt15
    // across consecutive dense panels. Packing uses only vector registers.
    int retained = -1;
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
      const bool loader_owns_both = pipeline && rows == 2 * Tile;
      auto& panel = *reinterpret_cast<Panel*>(sram + (2 + ordinal % 2) * Bank);
      auto* score = scores_for(ordinal, owner);
      auto& gate = job.gates[ordinal % 2];
      const int generation = (ordinal / 2) * 2;
      if (role >= 2) {
        // Preload the next panel before helping the paired core with current
        // PV.
        const bool loader = !SharedPv || role == 3;
        for (int ahead = k == 0 ? 0 : 1; loader && ahead <= 1; ++ahead) {
          const int key_begin = k + ahead * PanelKeys;
          if (key_begin >= max_key) break;
          const int preparing = ordinal + ahead;
          auto& pack_gate = job.gates[preparing % 2];
          // All four harts release a slot after their last use. Packing
          // can overlap the next QK and softmax. On an eight-token tail,
          // the loader without PV rows can already have released its share
          // of this generation before its peer starts packing. The previous
          // generation is complete once all of its releases are visible.
          const int pack_generation = (preparing / 2) * Workers;
          while (__atomic_load_n(&pack_gate.consumed, __ATOMIC_ACQUIRE) <
                 pack_generation) {
          }
          auto& next_panel =
              *reinterpret_cast<Panel*>(sram + (2 + preparing % 2) * Bank);
          // The last aligned softmax slice can extend beyond the logical
          // sequence. Its unused cache slots need not have been written.
          const int count = std::min(
              PanelKeys, std::min(max_key, attn.kv_tokens) - key_begin);
          // Every block starts from key zero, and the cache is immutable for
          // the duration of this launch. Each loader validates new keys once.
          const bool check = !pipeline || key_begin + count > checked_keys;
          if (SharedPv || role == 2) {
            valid &= check ? pack_key<true>(attn, block, next_panel, key_begin,
                                            count, job.tiled_kv)
                           : pack_key<false>(attn, block, next_panel, key_begin,
                                             count, job.tiled_kv);
          }
          if (SharedPv || role == 3) {
            valid &= (check || !all_half)
                         ? pack_value<true>(attn, block, next_panel, key_begin,
                                            count, job.tiled_kv)
                         : pack_value<false>(attn, block, next_panel, key_begin,
                                             count, job.tiled_kv);
            all_half &= next_panel.fp16;
          }
          checked_keys = std::max(checked_keys, key_begin + count);
          __atomic_add_fetch(&pack_gate.packed, SharedPv ? 2 : 1,
                             __ATOMIC_ACQ_REL);
        }
        // Only full, 32-token-aligned blocks are assigned to shared PV.
        // Their owner groups have the same size and last key panel.
        const int groups = SharedPv ? (role == 2 ? 2 : 0) : 1;
        for (int slot = 0; slot < groups && q0 && k < position + q_tokens;
             ++slot) {
          // Alternate the order to consume the retained half before any
          // other group uses the matrix registers on the next iteration.
          const int group = SharedPv ? ((k / PanelKeys + slot) % 2) : owner;
          const bool keep =
              slot + 1 == groups && k + PanelKeys < position + q_tokens;
          auto& pv = job.pv_gates[group];
          auto& target =
              *reinterpret_cast<ComputeStorage*>(sram + group * Bank);
          const auto* weights = scores_for(ordinal, group);
          while (__atomic_load_n(&pv.ready, __ATOMIC_ACQUIRE) != ordinal + 1) {
          }
          if (loader_owns_both) {
            const int first = retained < 0 ? 0 : retained;
            const int second = Width / 2 - first;
            matrix_pv(target.partial + first, weights, panel, group, k, first,
                      retained < 0, true);
            matrix_pv(target.partial + second, weights, panel, group, k, second,
                      true, !keep);
            retained = keep ? second : -1;
          } else {
            pv_panel(target, weights, panel, group, k, panel.pv_keys[group], 0,
                     rows, Width / 2, panel.rescale_mask[group], job.tiled_kv);
          }
          __atomic_store_n(&pv.done, ordinal + 1, __ATOMIC_RELEASE);
        }
        __atomic_add_fetch(&gate.consumed, 1, __ATOMIC_ACQ_REL);
      } else {
        while (__atomic_load_n(&gate.packed, __ATOMIC_ACQUIRE) !=
               generation + 2) {
        }
        const bool active = q0 && k < position + q_tokens;
        if (active) {
          if (!pipeline || k == 0) {
            prepare_scores(scratch, state, panel, score, owner, position, q0,
                           q1, k, keys);
          }
          __atomic_store_n(&pv_gate.ready, ordinal + 1, __ATOMIC_RELEASE);
          // A dense worker can carry either half in matrix registers.
          // Only partial blocks and non-pipelined jobs split vector PV.
          if (!loader_owns_both) {
            pv_panel(scratch, score, panel, owner, k, panel.pv_keys[owner], 0,
                     rows, 0, panel.rescale_mask[owner], job.tiled_kv);
          }
        }
        __atomic_add_fetch(&gate.consumed, 1, __ATOMIC_ACQ_REL);
        if (active) {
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
            prepare_scores(scratch, state, next_panel, scores_for(next, owner),
                           owner, position, q0, q1, next_key,
                           std::min(max_key - next_key, PanelKeys));
          }
          while (__atomic_load_n(&pv_gate.done, __ATOMIC_ACQUIRE) !=
                 ordinal + 1) {
          }
        }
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

// Return -1 for a CPU-only request and zero for a device-only request.
// Eligible suffixes must start on a KV tile boundary. Work estimates use
// double throughout, even with INT_MAX input from a foreign caller.
extern "C" int rvv_pacc_attention_plan_prefix(int query, int kv) {
  constexpr int pair = 2 * TokensPerBlock;
  if (query < pair || query > kv ||
      kv > std::numeric_limits<int>::max() - PanelKeys ||
      (kv - query) % SoftmaxKeys)
    return -1;
  const double cached = kv - query;
  const double work = query * (2 * cached + query);
  if (work < PipelineMinKvTokens * PipelineMinKvTokens) return -1;

  // Short chunks cannot amortize a second host scheduler and its minimum
  // query tile, especially when that tile must visit a long cached prefix.
  if (query < 4 * PanelKeys ||
      (cached >= 8 * PanelKeys && query < 6 * PanelKeys))
    return 0;

  // A prefix of x rows contributes x*(2*cached+x) causal work. The CPU
  // handles roughly one ninth of the total. Short blocks need a margin
  // for host startup. Round down unless both dimensions are long enough
  // that a half-pair overshoot is small relative to the host work.
  const int target =
      static_cast<int>(std::sqrt(cached * cached + work / 9) - cached);
  int bias = 0;
  if (cached >= 32 * PanelKeys && query > 12 * PanelKeys) bias = pair / 2;
  if (cached == 0 && query < 8 * PanelKeys) bias = -pair / 4;
  const int offset = ((query - 1) / TokensPerBlock + 1) % 2 * TokensPerBlock;
  return std::max(0, target + bias - offset) / pair * pair + offset;
}

// Old workers interpret zero as a missing hint and cannot request a
// device-only launch. Do not expand their eligibility via this symbol.
extern "C" int rvv_pacc_attention_cpu_prefix(int query, int kv) {
  if (query < 512 || kv < 1024) return 0;
  return std::max(0, rvv_pacc_attention_plan_prefix(query, kv));
}

extern "C" int rvv_pacc_attention_cpu_share_for_kv(int kv_tokens) {
  return kv_tokens >= PipelineMinKvTokens ? 11 : rvv_pacc_attention_cpu_share();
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
                          pacc* const* handles, const PaccMatrixTeam* teams,
                          const PaccAttentionRequest& request, bool tiled_kv) {
  if (workspace.in_flight) return -EBUSY;
  // Devices independently write adjacent groups of heads. A shared
  // cache line can lose one device's stores on writeback. Decline before
  // touching the buffer so a contiguous but offset view can run on CPU.
  static_assert((Group * Width * sizeof(uint16_t)) % PACC_DATA_ALIGN == 0);
  if (!request.output ||
      reinterpret_cast<uintptr_t>(request.output) % PACC_DATA_ALIGN != 0) {
    return -EINVAL;
  }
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
    const bool split_tail = tiled_kv &&
                            request.kv_tokens >= PipelineMinKvTokens &&
                            blocks % 2 && tail >= 2 * TokensPerTile;
    int next = 0;
    const bool degraded =
        tiled_kv && request.kv_tokens >= PipelineMinKvTokens &&
        std::any_of(teams, teams + Devices,
                    [](const auto& t) { return t.active < Workers; });
    int64_t load[Devices]{};
    const auto enqueue = [&](QueryBlock block) {
      if (!degraded) {
        workspace.blocks[next++ % Devices].push_back(block);
        return;
      }
      // Weight by causal panel count. A shared PV worker costs about
      // 20% extra per dense panel and more on short, mostly masked blocks.
      const int panels =
          (block.position + block.tokens + PanelKeys - 1) / PanelKeys;
      int best = -1;
      int64_t finish = std::numeric_limits<int64_t>::max();
      for (int d = 0; d < Devices; ++d) {
        const bool shared = teams[d].active < Workers;
        if (shared && (teams[d].active < 3 || block.tokens != TokensPerBlock))
          continue;
        const int cost = shared ? (panels <= 32 ? 13 : 12) : 10;
        const int64_t finish_at = load[d] + int64_t(cost) * panels;
        if (finish_at < finish) {
          best = d;
          finish = finish_at;
        }
      }
      // Device initialization guarantees at least one complete team.
      load[best] = finish;
      workspace.blocks[best].push_back(block);
    };
    for (int h = 0; h < Heads / Group; ++h) {
      // Start the second head two devices later so each device receives
      // one half tail across the two heads.
      if (split_tail) next = h * (Devices / 2);
      for (int q = 0; q < request.query_tokens; q += TokensPerBlock) {
        const int rows = std::min(TokensPerBlock, request.query_tokens - q);
        if (split_tail && q + rows == request.query_tokens) {
          const int first =
              (rows + TokensPerTile) / (2 * TokensPerTile) * TokensPerTile;
          enqueue({h, q, first, prefix + q});
          enqueue({h, q + first, rows - first, prefix + q + first});
        } else {
          enqueue({h, q, rows, prefix + q});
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
    job.team = teams[d];
    job.blocks = queue.data();
    job.count = static_cast<int>(queue.size());
    // Without the FP16 pipeline both PV workers only use vector math.
    const bool shared = tiled_kv && request.kv_tokens >= PipelineMinKvTokens &&
                        teams[d].active < Workers;
    const auto kernel =
        shared ? attention_kernel<true> : attention_kernel<false>;
    workspace.tickets[d] = pacc_launch_kernel_nowait(handles[d], kernel, &job);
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
