// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

#include <fenv.h>
#include <limits.h>
#include <math.h>
#include <omp.h>
#include <stdatomic.h>
#include <stdint.h>

#include "rvv_linear_kernels.h"

enum {
  HEAD_K = 2048,
  HEAD_LANES = 16,
  HEAD_WORDS = HEAD_K / 4,
  HEAD_MAX_ROWS = 8,
  HEAD_CANDIDATES = 1024,
  HEAD_TILE_WORDS = HEAD_WORDS * HEAD_LANES,
  HEAD_TILE_BYTES_6 = HEAD_TILE_WORDS * 3,
};

typedef struct {
  float scale;
  float quant_norm;
  float error_norm;
} HeadWeightBounds;

typedef struct {
  double scale;
  double norm;
  double error_norm;
} HeadInputBounds;

typedef struct {
  int token;
  float score;
} HeadBest;

typedef uint32_t HeadDigits[HEAD_WORDS][2];
typedef int32_t HeadSums[2][HEAD_LANES];

static float quant_scale(float largest, int limit, int shift) {
  if (largest == 0.0f) return 1.0f;
  const float scale = ldexpf(1.0f, ilogbf(largest) - shift);
  return largest <= limit * scale ? scale : 2.0f * scale;
}

static int prepare_weights(const __bf16* weights, void* packed,
                           HeadWeightBounds* bounds, long n, bool compact) {
  if (n <= 0 || n % HEAD_LANES || n > INT_MAX) return 0;
  int invalid = 0;
#pragma omp parallel reduction(| : invalid)
  {
    if (fegetround() != FE_TONEAREST) invalid = 1;
#pragma omp for schedule(static)
    for (long row = 0; row < n; ++row) {
      const __bf16* w = weights + row * HEAD_K;
      float largest = 0.0f;
      for (int k = 0; k < HEAD_K; ++k) {
        const float abs_w = fabsf((float)w[k]);
        if (!isfinite(abs_w) || abs_w > 1e6f) {
          largest = INFINITY;
          break;
        }
        if (largest < abs_w) largest = abs_w;
      }
      if (!isfinite(largest)) {
        invalid = 1;
        continue;
      }

      const float scale =
          compact ? quant_scale(largest, 31, 4) : quant_scale(largest, 127, 6);
      const double inverse = 1.0 / scale;
      int squares = 0;
      double errors = 0.0;
      const long tile_bytes = compact ? HEAD_TILE_BYTES_6 : HEAD_TILE_WORDS * 4;
      uint8_t* tile = (uint8_t*)packed + row / HEAD_LANES * tile_bytes;
      const long lane = row % HEAD_LANES;
      for (int group = 0; group < HEAD_WORDS; ++group) {
        int code[4];
        for (int byte = 0; byte < 4; ++byte) {
          const double value = (float)w[group * 4 + byte];
          const int q = (int)lrint(value * inverse);
          code[byte] = q;
          squares += q * q;
          const double error = value - q * (double)scale;
          errors += error * error;
        }
        const int offset = group * HEAD_LANES + lane;
        if (compact) {
          // The first plane carries two complete codes and the top two bits
          // of each remaining code. The second carries the two low nibbles.
          ((uint16_t*)tile)[offset] =
              ((code[0] & 63) << 2) | ((code[1] & 63) << 10) |
              ((code[2] & 48) >> 4) | ((code[3] & 48) << 4);
          tile[2 * HEAD_TILE_WORDS + offset] =
              (code[2] & 15) | ((code[3] & 15) << 4);
        } else {
          uint32_t word = 0;
          for (int byte = 0; byte < 4; ++byte) {
            word |= (uint32_t)(uint8_t)code[byte] << (8 * byte);
          }
          ((uint32_t*)tile)[offset] = word;
        }
      }
      // Inflate the norms to cover rounding in their reduction and storage.
      bounds[row] = (HeadWeightBounds){
          compact ? scale * 0.25f : scale,
          (float)(sqrt(squares) * scale * 1.000001 + 0x1p-100),
          (float)(sqrt(errors) * 1.000001 + 0x1p-100)};
    }
  }
  return !invalid;
}

int rvv_prepare_lm_head_greedy_bf16(const __bf16* weights, uint32_t* packed,
                                    HeadWeightBounds* bounds, long n) {
  return prepare_weights(weights, packed, bounds, n, false);
}

int rvv_prepare_lm_head_greedy6_bf16(const __bf16* weights, uint8_t* packed,
                                     HeadWeightBounds* bounds, long n) {
  return prepare_weights(weights, packed, bounds, n, true);
}

static int pack_hidden(const __bf16* input, HeadDigits digits,
                       HeadInputBounds* bounds, bool compact) {
  float largest = 0.0f;
  double squares = 0.0;
  for (int k = 0; k < HEAD_K; ++k) {
    const float value = (float)input[k];
    const float abs_x = fabsf(value);
    if (!isfinite(abs_x) || abs_x > 1e14f) return 0;
    if (largest < abs_x) largest = abs_x;
    squares += (double)value * value;
  }
  if (largest == 0.0f) {
    *bounds = (HeadInputBounds){0};
    return 1;
  }
  // Concentrated activations can make the six-bit weight error bounds too
  // wide. Send them to the byte path before reading the compact vocabulary.
  if (compact && (double)largest * largest > 0.09 * squares) return -2;

  const float scale = quant_scale(largest, 32639, 14);
  const double inverse = 1.0 / scale;
  double errors = 0.0;
  for (int group = 0; group < HEAD_WORDS; ++group) {
    uint32_t high = 0, low = 0;
    for (int byte = 0; byte < 4; ++byte) {
      const double value = (float)input[group * 4 + byte];
      const int q = (int)lrint(value * inverse);
      // Bias the division into the nonnegative range. Both digits are signed.
      const int hi = (q + 32768 + 128) / 256 - 128;
      high |= (uint32_t)(uint8_t)hi << (8 * byte);
      low |= (uint32_t)(uint8_t)(q - hi * 256) << (8 * byte);
      const double error = value - q * (double)scale;
      errors += error * error;
    }
    digits[group][0] = high;
    digits[group][1] = low;
  }
  *bounds = (HeadInputBounds){scale, sqrt(squares) * 1.000001,
                              sqrt(errors) * 1.000001};
  return 1;
}

// SiFive sf.vqdot.vx accumulates four signed byte products into each i32 lane.
// Encode it directly so the library can still use the regular RVV toolchain.
#define HEAD_DOT_PAIR(high, low, x, reg, offset)                \
  "lw t0, (" #offset ")(%[a" #x "])\n"                         \
  "lw t1, (" #offset "+4)(%[a" #x "])\n"                       \
  ".insn r 0x57, 6, 0x59, " #high ", t0, " #reg "\n"           \
  ".insn r 0x57, 6, 0x59, " #low ", t1, " #reg "\n"
#define HEAD_DOT_ROWS(reg, offset)                              \
  HEAD_DOT_PAIR(v0, v4, 0, reg, offset)                         \
  ".if %c[rows] >= 2\n" HEAD_DOT_PAIR(v8, v12, 1, reg, offset) \
  ".endif\n"                                                   \
  ".if %c[rows] == 3\n" HEAD_DOT_PAIR(v16, v20, 2, reg, offset) \
  ".endif\n"

// Three hidden rows use six m4 accumulators. Further rows reuse the tile
// from the private cache in a second or third pass.
static inline __attribute__((always_inline)) void dot_rows(
    const uint32_t* weights, const HeadDigits* digits, HeadSums* sums,
    int rows) {
  const uint32_t* end = weights + HEAD_WORDS * HEAD_LANES;
  const uint32_t* x0 = digits[0][0];
  const uint32_t* x1 = digits[rows >= 2 ? 1 : 0][0];
  const uint32_t* x2 = digits[rows == 3 ? 2 : 0][0];
  __asm__ volatile(
      "vsetivli zero, 16, e32, m4, ta, ma\n"
      "vmv.v.i v0, 0\n"
      "vmv.v.i v4, 0\n"
      ".if %c[rows] >= 2\n"
      "vmv.v.i v8, 0\n"
      "vmv.v.i v12, 0\n"
      ".endif\n"
      ".if %c[rows] == 3\n"
      "vmv.v.i v16, 0\n"
      "vmv.v.i v20, 0\n"
      ".endif\n"
      "1:\n"
      // Each m8 load supplies two disjoint m4 sources. Advance the
      // digit pointers once per four weight groups.
      "vl8re32.v v24, (%[w])\n"
      "addi %[w], %[w], 128\n"
      HEAD_DOT_ROWS(v24, 0)
      HEAD_DOT_ROWS(v28, 8)
      "vl8re32.v v24, (%[w])\n"
      "addi %[w], %[w], 128\n"
      HEAD_DOT_ROWS(v24, 16)
      HEAD_DOT_ROWS(v28, 24)
      "addi %[a0], %[a0], 32\n"
      ".if %c[rows] >= 2\n"
      "addi %[a1], %[a1], 32\n"
      ".endif\n"
      ".if %c[rows] == 3\n"
      "addi %[a2], %[a2], 32\n"
      ".endif\n"
      "bne %[w], %[end], 1b\n"
      "vse32.v v0, (%[out])\n"
      "addi t0, %[out], 64\n"
      "vse32.v v4, (t0)\n"
      ".if %c[rows] >= 2\n"
      "addi t0, %[out], 128\n"
      "vse32.v v8, (t0)\n"
      "addi t0, %[out], 192\n"
      "vse32.v v12, (t0)\n"
      ".endif\n"
      ".if %c[rows] == 3\n"
      "addi t0, %[out], 256\n"
      "vse32.v v16, (t0)\n"
      "addi t0, %[out], 320\n"
      "vse32.v v20, (t0)\n"
      ".endif\n"
      : [w] "+&r"(weights), [a0] "+&r"(x0), [a1] "+&r"(x1), [a2] "+&r"(x2)
      : [end] "r"(end), [out] "r"(sums), [rows] "i"(rows)
      : "t0", "t1", "vl", "vtype", "memory", "v0", "v1", "v2", "v3", "v4",
        "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13", "v14",
        "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24",
        "v25", "v26", "v27", "v28", "v29", "v30", "v31");
}

#undef HEAD_DOT_ROWS
#undef HEAD_DOT_PAIR

// Single active row: consume each pair of unpacked words immediately.
// v8..15 hold the two signed-byte groups in the same order as unpack_tile6.
// Mask both halves of each e64 lane before switching back to e32,m4.
static inline void dot_compact_row(const uint8_t* packed, const HeadDigits* digits,
                                   HeadSums* sums) {
  const uint8_t* tail = packed + 2 * HEAD_TILE_WORDS;
  const uint8_t* end = tail;
  const uint32_t* x = (*digits)[0];
  __asm__ volatile(
      ".option push\n"
      ".option arch, +zvbc\n"
      "vsetivli zero, 16, e32, m4, ta, ma\n"
      "vmv.v.i v0, 0\n"
      "vmv.v.i v4, 0\n"
      "1:\n"
      "vsetvli zero, %[vl], e32, m8, ta, ma\n"
      "vle16.v v24, (%[p])\n"
      "vle8.v v28, (%[tail])\n"
      "addi %[p], %[p], 64\n"
      "addi %[tail], %[tail], 32\n"
      "vzext.vf2 v8, v24\n"
      "vzext.vf4 v16, v28\n"
      "lw t0, 0(%[x])\n"
      "lw t1, 4(%[x])\n"
      "vmul.vx v8, v8, %[mul]\n"
      "vand.vx v8, v8, %[hi]\n"
      "vsetivli zero, 16, e64, m8, ta, ma\n"
      "vclmul.vx v16, v16, %[spread]\n"
      "lw t2, 8(%[x])\n"
      "lw t3, 12(%[x])\n"
      "vand.vx v16, v16, %[lo]\n"
      "vor.vv v8, v8, v16\n"
      "addi %[x], %[x], 16\n"
      "vsetivli zero, 16, e32, m4, ta, ma\n"
      ".insn r 0x57, 6, 0x59, v0, t0, v8\n"
      ".insn r 0x57, 6, 0x59, v4, t1, v8\n"
      ".insn r 0x57, 6, 0x59, v0, t2, v12\n"
      ".insn r 0x57, 6, 0x59, v4, t3, v12\n"
      "bne %[p], %[end], 1b\n"
      "vse32.v v0, (%[out])\n"
      "addi t0, %[out], 64\n"
      "vse32.v v4, (t0)\n"
      ".option pop"
      : [p] "+&r"(packed), [tail] "+&r"(tail), [x] "+&r"(x)
      : [out] "r"(sums), [end] "r"(end), [vl] "r"(32), [mul] "r"(0x400001),
        [hi] "r"(0xc0c0fcfc), [spread] "r"(0x440000),
        [lo] "r"(UINT64_C(0x3c3c00003c3c0000))
      : "t0", "t1", "t2", "t3", "vl", "vtype", "memory", "v0", "v1", "v2",
        "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12",
        "v13", "v14", "v15", "v16", "v17", "v18", "v19", "v20", "v21",
        "v22", "v23", "v24", "v25", "v26", "v27", "v28", "v29");
}

static inline void unpack_tile6(const uint8_t* packed, uint32_t* unpacked) {
  enum { vl = 32 };
  const uint16_t* leading = (const uint16_t*)packed;
  const uint8_t* trailing = packed + 2 * HEAD_TILE_WORDS;
  for (int offset = 0; offset < HEAD_TILE_WORDS; offset += vl) {
    vuint32m8_t high = __riscv_vzext_vf2_u32m8(
        __riscv_vle16_v_u16m4(leading + offset, vl), vl);
    const vuint32m8_t low =
        __riscv_vzext_vf4_u32m8(__riscv_vle8_v_u8m2(trailing + offset, vl), vl);
    // Copy the first plane's two high-bit fields into the last two bytes.
    high = __riscv_vand_vx_u32m8(__riscv_vmul_vx_u32m8(high, 0x400001, vl),
                                 0xc0c0fcfc, vl);
    // A carryless product spreads the low nibbles without carries between
    // them. Two adjacent 32-bit lanes fit in each carryless 64-bit lane.
    vuint64m8_t pairs = __riscv_vreinterpret_v_u32m8_u64m8(low);
    __asm__ volatile(
        ".option push\n"
        ".option arch, +zvbc\n"
        "vsetivli zero, 16, e64, m8, ta, ma\n"
        "vclmul.vx %0, %0, %1\n"
        ".option pop"
        : "+vr"(pairs)
        : "r"(0x440000)
        : "vl", "vtype");
    const vuint32m8_t nibbles = __riscv_vand_vx_u32m8(
        __riscv_vreinterpret_v_u64m8_u32m8(pairs), 0x3c3c0000, vl);
    // Each reconstructed signed byte is four times its six-bit code.
    __riscv_vse32_v_u32m8(unpacked + offset,
                          __riscv_vor_vv_u32m8(high, nibbles, vl), vl);
  }
}

static inline float batch_score(const __bf16* x, const __bf16* w) {
  // Match the packed GEMM's sequential FP32 FMA order and BF16 output.
  float sum = 0.0f;
  for (int k = 0; k < HEAD_K; ++k) sum = fmaf((float)x[k], (float)w[k], sum);
  return (float)(__bf16)sum;
}

static inline float exact_score(const __bf16* x, const __bf16* w, long rows) {
  return rows == 1 ? (float)gemv_dot_bf16(x, w, HEAD_K, HEAD_LANES)
                   : batch_score(x, w);
}

static inline HeadBest better(HeadBest best, HeadBest candidate) {
  if (candidate.score > best.score ||
      (candidate.score == best.score && candidate.token < best.token)) {
    return candidate;
  }
  return best;
}

// Return 1 on success, 0 for unsupported inputs or rounding, -1 for too
// many candidates, and -2 for concentrated input on the compact path.
static int greedy_bf16(const __bf16* input, const __bf16* weights,
                       const void* packed, const HeadWeightBounds* bounds,
                       __bf16* upper, int64_t* winners, long n, long rows,
                       bool compact) {
  if (n <= 0 || n % HEAD_LANES || n > INT_MAX || rows < 1 ||
      rows > HEAD_MAX_ROWS || fegetround() != FE_TONEAREST ||
      __riscv_vsetvlmax_e32m4() != HEAD_LANES) {
    return 0;
  }

  _Alignas(64) HeadDigits digits[HEAD_MAX_ROWS];
  HeadInputBounds inputs[HEAD_MAX_ROWS];
  int input_row[HEAD_MAX_ROWS];
  int active = 0;
  for (int r = 0; r < rows; ++r) {
    const int input_status = pack_hidden(input + r * HEAD_K, digits[active],
                                         inputs + active, compact);
    if (input_status != 1) return input_status;
    if (inputs[active].norm == 0.0) {
      winners[r] = 0;
    } else {
      input_row[active++] = r;
    }
  }
  if (!active) return 1;

  const int max_threads = omp_get_max_threads();
  struct {
    _Alignas(64) HeadBest rows[HEAD_MAX_ROWS];
  } partial_threshold[max_threads];
  HeadBest partial_best[max_threads][HEAD_MAX_ROWS];
  HeadBest threshold[HEAD_MAX_ROWS];
  atomic_uint counts[HEAD_MAX_ROWS];
  int candidates[HEAD_MAX_ROWS][HEAD_CANDIDATES];
  int threads;
  int status = 1;
  for (int r = 0; r < active; ++r) atomic_init(counts + r, 0);
#pragma omp parallel
  {
    const int tid = omp_get_thread_num();
    const int team = omp_get_num_threads();
    const long start = n / HEAD_LANES * tid / team * HEAD_LANES;
    const long end = n / HEAD_LANES * (tid + 1) / team * HEAD_LANES;
    HeadBest* local_threshold = partial_threshold[tid].rows;
    HeadBest* local_best = partial_best[tid];
    if (fegetround() != FE_TONEAREST) {
#pragma omp atomic write
      status = 0;
    }
#pragma omp barrier
    if (status == 1) {
      _Alignas(64) uint32_t unpacked[HEAD_TILE_WORDS];
      for (int r = 0; r < active; ++r) {
        local_threshold[r] = (HeadBest){INT_MAX, -INFINITY};
      }
      for (long col = start; col < end; col += HEAD_LANES) {
        _Alignas(64) HeadSums sums[HEAD_MAX_ROWS];
        const uint8_t* source =
            (const uint8_t*)packed + col / HEAD_LANES * HEAD_TILE_BYTES_6;
        if (compact && active == 1) {
          dot_compact_row(source, digits, sums);
        } else {
          const uint32_t* tile;
          if (compact) {
            unpack_tile6(source, unpacked);
            tile = unpacked;
          } else {
            tile = (const uint32_t*)packed + col * HEAD_WORDS;
          }
          int r = 0;
          for (; r + 3 <= active; r += 3) {
            dot_rows(tile, digits + r, sums + r, 3);
          }
          if (active - r == 2) dot_rows(tile, digits + r, sums + r, 2);
          if (active - r == 1) dot_rows(tile, digits + r, sums + r, 1);
        }

        for (int r = 0; r < active; ++r) {
          const HeadInputBounds x = inputs[r];
          __bf16* limit = upper + r * n + col;
          HeadBest best = local_threshold[r];
          for (int lane = 0; lane < HEAD_LANES; ++lane) {
            const HeadWeightBounds w = bounds[col + lane];
            const double dot = 256.0 * sums[r][0][lane] + sums[r][1][lane];
            const double estimate = dot * x.scale * w.scale;
            // Cauchy–Schwarz for quantization and a conservative FP32
            // accumulation bound for both original BF16 projection orders.
            const double error =
                x.norm * w.error_norm + x.error_norm * w.quant_norm +
                x.norm * (w.quant_norm + w.error_norm) * 0x1p-11 + 0x1p-100;
            limit[lane] = (__bf16)(float)(estimate + error);
            const float lower = (float)(__bf16)(float)(estimate - error);
            if (best.score < lower) best = (HeadBest){(int)(col + lane), lower};
          }
          local_threshold[r] = best;
        }
      }

#pragma omp barrier
#pragma omp single
      {
        threads = team;
        for (int r = 0; r < active; ++r) {
          HeadBest lower = partial_threshold[0].rows[r];
          for (int t = 1; t < team; ++t) {
            lower = better(lower, partial_threshold[t].rows[r]);
          }
          threshold[r] = lower;
        }
      }

      if (compact) {
        // The score of the row with the highest lower bound is itself a
        // lower bound on the winning score. Tighten the shortlist with it.
#pragma omp for schedule(static)
        for (int r = 0; r < active; ++r) {
          const __bf16* x = input + input_row[r] * HEAD_K;
          const __bf16* w = weights + (long)threshold[r].token * HEAD_K;
          threshold[r].score =
              fmaxf(threshold[r].score, exact_score(x, w, rows));
        }
      }

      for (int r = 0; r < active; ++r) {
        const __bf16* limit = upper + r * n;
        const float lower = threshold[r].score;
        for (long col = start; col < end; ++col) {
          if ((float)limit[col] < lower) continue;
          if (atomic_load_explicit(counts + r, memory_order_relaxed) >
              HEAD_CANDIDATES)
            break;
          const unsigned slot =
              atomic_fetch_add_explicit(counts + r, 1, memory_order_relaxed);
          if (slot < HEAD_CANDIDATES) candidates[r][slot] = (int)col;
        }
      }

#pragma omp barrier
#pragma omp single
      {
        for (int r = 0; r < active; ++r) {
          const unsigned count =
              atomic_load_explicit(counts + r, memory_order_relaxed);
          if (count == 0 || count > HEAD_CANDIDATES) status = -1;
        }
      }

      if (status == 1) {
        for (int r = 0; r < active; ++r) {
          const unsigned count =
              atomic_load_explicit(counts + r, memory_order_relaxed);
          const __bf16* x = input + input_row[r] * HEAD_K;
          HeadBest best = {INT_MAX, -INFINITY};
          for (unsigned slot = tid; slot < count; slot += team) {
            const int token = candidates[r][slot];
            const __bf16* w = weights + (long)token * HEAD_K;
            const float score = exact_score(x, w, rows);
            best = better(best, (HeadBest){token, score});
          }
          local_best[r] = best;
        }
      }
    }
  }

  if (status != 1) return status;
  for (int r = 0; r < active; ++r) {
    HeadBest best = partial_best[0][r];
    for (int t = 1; t < threads; ++t) best = better(best, partial_best[t][r]);
    winners[input_row[r]] = best.token;
  }
  return 1;
}

int rvv_lm_head_greedy_bf16(const __bf16* input, const __bf16* weights,
                            const uint32_t* packed,
                            const HeadWeightBounds* bounds, __bf16* upper,
                            int64_t* winners, long n, long rows) {
  return greedy_bf16(input, weights, packed, bounds, upper, winners, n, rows,
                     false);
}

int rvv_lm_head_greedy6_bf16(const __bf16* input, const __bf16* weights,
                             const uint8_t* packed,
                             const HeadWeightBounds* bounds, __bf16* upper,
                             int64_t* winners, long n, long rows) {
  return greedy_bf16(input, weights, packed, bounds, upper, winners, n, rows,
                     true);
}
