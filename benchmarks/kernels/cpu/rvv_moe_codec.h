// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

#pragma once

#include <stdint.h>

typedef struct {
  const uint8_t* headers;
  const uint8_t* payload;
  const uint64_t* offsets;
} rvv_codec_matrix;

typedef struct {
  rvv_codec_matrix gate_up;
  rvv_codec_matrix down;
} rvv_expert_codec;

#if defined(__riscv_zvbb)

  #include <riscv_vector.h>
  #include <stdbool.h>
  #include <string.h>

// Each header stores the base exponent or marks a full BF16 block.
enum {
  RVV_CODEC_BLOCK = 64,
  RVV_CODEC_PACKED_BYTES = 96,
  RVV_CODEC_RAW_BYTES = 128,
  RVV_CODEC_RAW = 255
};

uint64_t rvv_plan_12bit_weights(const __bf16* weight, uint8_t* headers,
                                uint64_t* offsets, long rows, long k);
void rvv_encode_12bit_weights(const __bf16* weight, const uint8_t* headers,
                              uint8_t* payload, const uint64_t* offsets,
                              long rows, long k);
void rvv_encode_packed_gate_32(const __bf16* weight, const uint8_t* headers,
                               uint8_t* payload, const uint64_t* offsets,
                               long rows, long k);

typedef struct {
  const uint8_t* headers;
  const uint8_t* payload;
} PackedRow;

static inline PackedRow rvv_codec_row(const rvv_codec_matrix* matrix, long row,
                                      long k) {
  return (PackedRow){matrix->headers + row * (k / RVV_CODEC_BLOCK),
                     matrix->payload + matrix->offsets[row]};
}

static inline vbfloat16m4_t expand32(const uint8_t* low, vuint8m2_t code,
                                     uint8_t base) {
  const vuint8m2_t high =
      __riscv_vadd_vx_u8m2(__riscv_vror_vx_u8m2(code, 1, 32), base, 32);
  const vuint16m4_t shifted = __riscv_vwsll_vx_u16m4(high, 8, 32);
  return __riscv_vreinterpret_v_u16m4_bf16m4(
      __riscv_vwaddu_wv_u16m4(shifted, __riscv_vle8_v_u8m2(low, 32), 32));
}

static inline void store_tile_32(void* output, long index, vbfloat16m4_t bits,
                                 bool fp32) {
  if (fp32) {
    __riscv_vse32_v_f32m8((float*)output + index,
                          __riscv_vfwcvtbf16_f_f_v_f32m8(bits, 32), 32);
  } else {
    __riscv_vse16_v_bf16m4((__bf16*)output + index, bits, 32);
  }
}

static inline __attribute__((always_inline)) void unpack_tile(
    const rvv_codec_matrix* encoded, long index, long elements, void* decoded,
    bool fp32) {
  const PackedRow row = rvv_codec_row(encoded, index, elements);
  const uint8_t* source = row.payload;
  for (long block = 0; block < elements; block += RVV_CODEC_BLOCK) {
    const uint8_t base = row.headers[block / RVV_CODEC_BLOCK];
    vbfloat16m4_t first, second;
    if (base == RVV_CODEC_RAW) {
      if (!fp32) {
        memcpy((__bf16*)decoded + block, source, RVV_CODEC_RAW_BYTES);
        source += RVV_CODEC_RAW_BYTES;
        continue;
      }
      const __bf16* raw = (const __bf16*)source;
      first = __riscv_vle16_v_bf16m4(raw, 32);
      second = __riscv_vle16_v_bf16m4(raw + 32, 32);
      source += RVV_CODEC_RAW_BYTES;
    } else {
      const vuint8m2_t code = __riscv_vle8_v_u8m2(source + 64, 32);
      first = expand32(source, __riscv_vand_vx_u8m2(code, 15, 32), base);
      second = expand32(source + 32, __riscv_vsrl_vx_u8m2(code, 4, 32), base);
      source += RVV_CODEC_PACKED_BYTES;
    }
    store_tile_32(decoded, block, first, fp32);
    store_tile_32(decoded, block + 32, second, fp32);
  }
}

static inline const __bf16* packed_bf16_tile(const __bf16* raw,
                                             const rvv_codec_matrix* encoded,
                                             long index, long elements,
                                             __bf16* decoded) {
  if (encoded == NULL || encoded->headers == NULL)
    return raw + index * elements;
  unpack_tile(encoded, index, elements, decoded, false);
  return decoded;
}

// The compressed path restores the original BF16 bits before each FMA.

static inline vbfloat16m2_t expand16(const uint8_t* low, vuint8m1_t code,
                                     uint8_t base) {
  const vuint8m1_t high =
      __riscv_vadd_vx_u8m1(__riscv_vror_vx_u8m1(code, 1, 16), base, 16);
  const vuint16m2_t shifted = __riscv_vwsll_vx_u16m2(high, 8, 16);
  const vuint8m1_t lower = __riscv_vle8_v_u8m1(low, 16);
  return __riscv_vreinterpret_v_u16m2_bf16m2(
      __riscv_vwaddu_wv_u16m2(shifted, lower, 16));
}

static inline float dot_bf16_12(const __bf16* x0, PackedRow row, long k) {
  const size_t vl = 16;
  vfloat32m4_t s00 = __riscv_vfmv_v_f_f32m4(0.0f, vl), s01 = s00;
  const uint8_t* src = row.payload;
  for (long group = 0; group < k; group += RVV_CODEC_BLOCK) {
    const uint8_t base = row.headers[group / RVV_CODEC_BLOCK];
    if (base == RVV_CODEC_RAW) {
      for (long col = 0; col < RVV_CODEC_BLOCK; col += 32, src += 64) {
        const vbfloat16m2_t b0 = __riscv_vle16_v_bf16m2((const __bf16*)src, vl);
        const vbfloat16m2_t b1 =
            __riscv_vle16_v_bf16m2((const __bf16*)(src + 32), vl);
        s00 = __riscv_vfwmaccbf16_vv_f32m4(
            s00, __riscv_vle16_v_bf16m2(x0 + group + col, vl), b0, vl);
        s01 = __riscv_vfwmaccbf16_vv_f32m4(
            s01, __riscv_vle16_v_bf16m2(x0 + group + col + vl, vl), b1, vl);
      }
    } else {
      for (long col = 0; col < RVV_CODEC_BLOCK; col += 32, src += 48) {
        const vuint8m1_t packed = __riscv_vle8_v_u8m1(src + 32, vl);
        const vbfloat16m2_t b0 =
            expand16(src, __riscv_vand_vx_u8m1(packed, 15, vl), base);
        const vbfloat16m2_t b1 =
            expand16(src + 16, __riscv_vsrl_vx_u8m1(packed, 4, vl), base);
        s00 = __riscv_vfwmaccbf16_vv_f32m4(
            s00, __riscv_vle16_v_bf16m2(x0 + group + col, vl), b0, vl);
        s01 = __riscv_vfwmaccbf16_vv_f32m4(
            s01, __riscv_vle16_v_bf16m2(x0 + group + col + vl, vl), b1, vl);
      }
    }
  }
  const vfloat32m1_t zero = __riscv_vfmv_v_f_f32m1(0.0f, 1);
  return __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m4_f32m1(
      __riscv_vfadd_vv_f32m4(s00, s01, vl), zero, vl));
}

static inline void dot_bf16_pair_12(const __bf16* x0, const __bf16* x1,
                                    PackedRow row, long k, float* y0,
                                    float* y1) {
  const size_t vl = 16;
  vfloat32m4_t s00 = __riscv_vfmv_v_f_f32m4(0.0f, vl), s01 = s00;
  vfloat32m4_t s10 = s00, s11 = s00;
  const uint8_t* src = row.payload;
  for (long group = 0; group < k; group += RVV_CODEC_BLOCK) {
    const uint8_t base = row.headers[group / RVV_CODEC_BLOCK];
    if (base == RVV_CODEC_RAW) {
      for (long col = 0; col < RVV_CODEC_BLOCK; col += 32, src += 64) {
        const vbfloat16m2_t b0 = __riscv_vle16_v_bf16m2((const __bf16*)src, vl);
        const vbfloat16m2_t b1 =
            __riscv_vle16_v_bf16m2((const __bf16*)(src + 32), vl);
        s00 = __riscv_vfwmaccbf16_vv_f32m4(
            s00, __riscv_vle16_v_bf16m2(x0 + group + col, vl), b0, vl);
        s10 = __riscv_vfwmaccbf16_vv_f32m4(
            s10, __riscv_vle16_v_bf16m2(x1 + group + col, vl), b0, vl);
        s01 = __riscv_vfwmaccbf16_vv_f32m4(
            s01, __riscv_vle16_v_bf16m2(x0 + group + col + vl, vl), b1, vl);
        s11 = __riscv_vfwmaccbf16_vv_f32m4(
            s11, __riscv_vle16_v_bf16m2(x1 + group + col + vl, vl), b1, vl);
      }
    } else {
      for (long col = 0; col < RVV_CODEC_BLOCK; col += 32, src += 48) {
        const vuint8m1_t packed = __riscv_vle8_v_u8m1(src + 32, vl);
        const vbfloat16m2_t b0 =
            expand16(src, __riscv_vand_vx_u8m1(packed, 15, vl), base);
        const vbfloat16m2_t b1 =
            expand16(src + 16, __riscv_vsrl_vx_u8m1(packed, 4, vl), base);
        s00 = __riscv_vfwmaccbf16_vv_f32m4(
            s00, __riscv_vle16_v_bf16m2(x0 + group + col, vl), b0, vl);
        s10 = __riscv_vfwmaccbf16_vv_f32m4(
            s10, __riscv_vle16_v_bf16m2(x1 + group + col, vl), b0, vl);
        s01 = __riscv_vfwmaccbf16_vv_f32m4(
            s01, __riscv_vle16_v_bf16m2(x0 + group + col + vl, vl), b1, vl);
        s11 = __riscv_vfwmaccbf16_vv_f32m4(
            s11, __riscv_vle16_v_bf16m2(x1 + group + col + vl, vl), b1, vl);
      }
    }
  }
  const vfloat32m1_t zero = __riscv_vfmv_v_f_f32m1(0.0f, 1);
  *y0 = __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m4_f32m1(
      __riscv_vfadd_vv_f32m4(s00, s01, vl), zero, vl));
  *y1 = __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m4_f32m1(
      __riscv_vfadd_vv_f32m4(s10, s11, vl), zero, vl));
}

static inline float dot_mixed_12(const float* x0, PackedRow row, long k) {
  const size_t vl = 16;
  vfloat32m4_t s00 = __riscv_vfmv_v_f_f32m4(0.0f, vl), s01 = s00;
  const uint8_t* src = row.payload;
  for (long group = 0; group < k; group += RVV_CODEC_BLOCK) {
    const uint8_t base = row.headers[group / RVV_CODEC_BLOCK];
    if (base == RVV_CODEC_RAW) {
      for (long col = 0; col < RVV_CODEC_BLOCK; col += 32, src += 64) {
        const vbfloat16m2_t b0 = __riscv_vle16_v_bf16m2((const __bf16*)src, vl);
        const vbfloat16m2_t b1 =
            __riscv_vle16_v_bf16m2((const __bf16*)(src + 32), vl);
        const vfloat32m4_t w0 = __riscv_vfwcvtbf16_f_f_v_f32m4(b0, vl);
        s00 = __riscv_vfmacc_vv_f32m4(
            s00, __riscv_vle32_v_f32m4(x0 + group + col, vl), w0, vl);
        const vfloat32m4_t w1 = __riscv_vfwcvtbf16_f_f_v_f32m4(b1, vl);
        s01 = __riscv_vfmacc_vv_f32m4(
            s01, __riscv_vle32_v_f32m4(x0 + group + col + vl, vl), w1, vl);
      }
    } else {
      for (long col = 0; col < RVV_CODEC_BLOCK; col += 32, src += 48) {
        const vuint8m1_t packed = __riscv_vle8_v_u8m1(src + 32, vl);
        const vbfloat16m2_t b0 =
            expand16(src, __riscv_vand_vx_u8m1(packed, 15, vl), base);
        const vbfloat16m2_t b1 =
            expand16(src + 16, __riscv_vsrl_vx_u8m1(packed, 4, vl), base);
        const vfloat32m4_t w0 = __riscv_vfwcvtbf16_f_f_v_f32m4(b0, vl);
        s00 = __riscv_vfmacc_vv_f32m4(
            s00, __riscv_vle32_v_f32m4(x0 + group + col, vl), w0, vl);
        const vfloat32m4_t w1 = __riscv_vfwcvtbf16_f_f_v_f32m4(b1, vl);
        s01 = __riscv_vfmacc_vv_f32m4(
            s01, __riscv_vle32_v_f32m4(x0 + group + col + vl, vl), w1, vl);
      }
    }
  }
  const vfloat32m1_t zero = __riscv_vfmv_v_f_f32m1(0.0f, 1);
  return __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m4_f32m1(
      __riscv_vfadd_vv_f32m4(s00, s01, vl), zero, vl));
}

static inline void dot_mixed_pair_12(const float* x0, const float* x1,
                                     PackedRow row, long k, float* y0,
                                     float* y1) {
  const size_t vl = 16;
  vfloat32m4_t s00 = __riscv_vfmv_v_f_f32m4(0.0f, vl), s01 = s00;
  vfloat32m4_t s10 = s00, s11 = s00;
  const uint8_t* src = row.payload;
  for (long group = 0; group < k; group += RVV_CODEC_BLOCK) {
    const uint8_t base = row.headers[group / RVV_CODEC_BLOCK];
    if (base == RVV_CODEC_RAW) {
      for (long col = 0; col < RVV_CODEC_BLOCK; col += 32, src += 64) {
        const vbfloat16m2_t b0 = __riscv_vle16_v_bf16m2((const __bf16*)src, vl);
        const vbfloat16m2_t b1 =
            __riscv_vle16_v_bf16m2((const __bf16*)(src + 32), vl);
        const vfloat32m4_t w0 = __riscv_vfwcvtbf16_f_f_v_f32m4(b0, vl);
        s00 = __riscv_vfmacc_vv_f32m4(
            s00, __riscv_vle32_v_f32m4(x0 + group + col, vl), w0, vl);
        s10 = __riscv_vfmacc_vv_f32m4(
            s10, __riscv_vle32_v_f32m4(x1 + group + col, vl), w0, vl);
        const vfloat32m4_t w1 = __riscv_vfwcvtbf16_f_f_v_f32m4(b1, vl);
        s01 = __riscv_vfmacc_vv_f32m4(
            s01, __riscv_vle32_v_f32m4(x0 + group + col + vl, vl), w1, vl);
        s11 = __riscv_vfmacc_vv_f32m4(
            s11, __riscv_vle32_v_f32m4(x1 + group + col + vl, vl), w1, vl);
      }
    } else {
      for (long col = 0; col < RVV_CODEC_BLOCK; col += 32, src += 48) {
        const vuint8m1_t packed = __riscv_vle8_v_u8m1(src + 32, vl);
        const vbfloat16m2_t b0 =
            expand16(src, __riscv_vand_vx_u8m1(packed, 15, vl), base);
        const vbfloat16m2_t b1 =
            expand16(src + 16, __riscv_vsrl_vx_u8m1(packed, 4, vl), base);
        const vfloat32m4_t w0 = __riscv_vfwcvtbf16_f_f_v_f32m4(b0, vl);
        s00 = __riscv_vfmacc_vv_f32m4(
            s00, __riscv_vle32_v_f32m4(x0 + group + col, vl), w0, vl);
        s10 = __riscv_vfmacc_vv_f32m4(
            s10, __riscv_vle32_v_f32m4(x1 + group + col, vl), w0, vl);
        const vfloat32m4_t w1 = __riscv_vfwcvtbf16_f_f_v_f32m4(b1, vl);
        s01 = __riscv_vfmacc_vv_f32m4(
            s01, __riscv_vle32_v_f32m4(x0 + group + col + vl, vl), w1, vl);
        s11 = __riscv_vfmacc_vv_f32m4(
            s11, __riscv_vle32_v_f32m4(x1 + group + col + vl, vl), w1, vl);
      }
    }
  }
  const vfloat32m1_t zero = __riscv_vfmv_v_f_f32m1(0.0f, 1);
  *y0 = __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m4_f32m1(
      __riscv_vfadd_vv_f32m4(s00, s01, vl), zero, vl));
  *y1 = __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m4_f32m1(
      __riscv_vfadd_vv_f32m4(s10, s11, vl), zero, vl));
}

#endif
