// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

#include <string.h>

#include "rvv_moe_codec.h"

#if defined(__riscv_zvbb)

static inline uint16_t bf16_raw(const __bf16* src) {
  uint16_t bits;
  memcpy(&bits, src, sizeof(bits));
  return bits;
}

static inline uint8_t exponent_hi(const __bf16* src) {
  return (bf16_raw(src) >> 8) & 127;
}

static long scan_row(const __bf16* src, uint8_t* headers, long k) {
  long bytes = 0;
  for (long col = 0; col < k; col += RVV_CODEC_BLOCK) {
    uint8_t lo = 127, hi = 0;
    for (long j = 0; j < RVV_CODEC_BLOCK; ++j) {
      const uint8_t e = exponent_hi(src + col + j);
      if (e < lo) lo = e;
      if (e > hi) hi = e;
    }
    const int fits = hi - lo <= 7;
    headers[col / RVV_CODEC_BLOCK] = fits ? lo : RVV_CODEC_RAW;
    bytes += fits ? RVV_CODEC_PACKED_BYTES : RVV_CODEC_RAW_BYTES;
  }
  return bytes;
}

uint64_t rvv_plan_12bit_weights(const __bf16* weight, uint8_t* headers,
                                uint64_t* offsets, long rows, long k) {
  if (k <= 0 || k % RVV_CODEC_BLOCK || rows <= 0) return 0;
  const long blocks = k / RVV_CODEC_BLOCK;
  #pragma omp parallel for schedule(static)
  for (long row = 0; row < rows; ++row) {
    offsets[row + 1] = scan_row(weight + row * k, headers + row * blocks, k);
  }
  offsets[0] = 0;
  for (long row = 0; row < rows; ++row) offsets[row + 1] += offsets[row];
  return offsets[rows];
}

void rvv_encode_12bit_weights(const __bf16* weight, const uint8_t* headers,
                              uint8_t* payload, const uint64_t* offsets,
                              long rows, long k) {
  const long blocks = k / RVV_CODEC_BLOCK;
  #pragma omp parallel for schedule(static)
  for (long row = 0; row < rows; ++row) {
    uint8_t* dst = payload + offsets[row];
    const __bf16* src = weight + row * k;
    for (long block = 0; block < blocks; ++block, src += RVV_CODEC_BLOCK) {
      const uint8_t base = headers[row * blocks + block];
      if (base == RVV_CODEC_RAW) {
        memcpy(dst, src, RVV_CODEC_RAW_BYTES);
        dst += RVV_CODEC_RAW_BYTES;
        continue;
      }
      for (long group = 0; group < 2; ++group) {
        for (long lane = 0; lane < 16; ++lane) {
          const uint16_t w0 = bf16_raw(src + group * 32 + lane);
          const uint16_t w1 = bf16_raw(src + group * 32 + lane + 16);
          const uint8_t d0 = (((w0 >> 8) & 127) - base) * 2 + (w0 >> 15);
          const uint8_t d1 = (((w1 >> 8) & 127) - base) * 2 + (w1 >> 15);
          dst[lane] = (uint8_t)w0;
          dst[16 + lane] = (uint8_t)w1;
          dst[32 + lane] = d0 | (d1 << 4);
        }
        dst += 48;
      }
    }
  }
}

static inline vuint8m2_t packed_gate_code(vuint16m4_t bits, uint8_t base) {
  const vuint8m2_t high = __riscv_vnsrl_wx_u8m2(bits, 8, 32);
  const vuint8m2_t exponent = __riscv_vand_vx_u8m2(high, 127, 32);
  const vuint8m2_t delta = __riscv_vsub_vx_u8m2(exponent, base, 32);
  const vuint8m2_t sign = __riscv_vsrl_vx_u8m2(high, 7, 32);
  return __riscv_vor_vv_u8m2(__riscv_vsll_vx_u8m2(delta, 1, 32), sign, 32);
}

void rvv_encode_packed_gate_32(const __bf16* weight, const uint8_t* headers,
                               uint8_t* payload, const uint64_t* offsets,
                               long rows, long k) {
  const long blocks = k / RVV_CODEC_BLOCK;
#pragma omp parallel for schedule(static)
  for (long row = 0; row < rows; ++row) {
    uint8_t* dst = payload + offsets[row];
    const __bf16* src = weight + row * k;
    for (long block = 0; block < blocks; ++block, src += RVV_CODEC_BLOCK) {
      const uint8_t base = headers[row * blocks + block];
      if (base == RVV_CODEC_RAW) {
        memcpy(dst, src, RVV_CODEC_RAW_BYTES);
        dst += RVV_CODEC_RAW_BYTES;
        continue;
      }
      const vuint16m4_t first = __riscv_vreinterpret_v_bf16m4_u16m4(
          __riscv_vle16_v_bf16m4(src, 32));
      const vuint16m4_t second = __riscv_vreinterpret_v_bf16m4_u16m4(
          __riscv_vle16_v_bf16m4(src + 32, 32));
      const vuint8m2_t c0 = packed_gate_code(first, base);
      const vuint8m2_t c1 = packed_gate_code(second, base);
      __riscv_vse8_v_u8m2(dst, __riscv_vnsrl_wx_u8m2(first, 0, 32), 32);
      __riscv_vse8_v_u8m2(dst + 32, __riscv_vnsrl_wx_u8m2(second, 0, 32), 32);
      __riscv_vse8_v_u8m2(dst + 64, __riscv_vor_vv_u8m2(
          c0, __riscv_vsll_vx_u8m2(c1, 4, 32), 32), 32);
      dst += RVV_CODEC_PACKED_BYTES;
    }
  }
}

#endif
