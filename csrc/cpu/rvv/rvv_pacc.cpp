// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

#include <sys/mman.h>
#include <algorithm>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <new>
#include <omp.h>

#include <riscv_vector.h>

#include "pacc.h"
#include "rvv_pacc_attention.h"
#include "rvv_pacc_gdn.h"
#include "rvv_pacc_check.hpp"
#include "rvv_pacc_team.hpp"
#include "rvv_pacc_moe.h"

namespace {

constexpr int kDevices = 4;
constexpr int kWorkersPerDevice = PaccMatrixTeam::size;
constexpr int kExpertSlots = 3;
constexpr int kTile = 64;
constexpr int kExpertHidden = 2048;
constexpr int kExpertGate = 1024;
constexpr int kExpertIntermediate = 512;
constexpr int kExpertTopk = 8;
constexpr int kExperts = 256;
constexpr size_t kW2WeightBytes =
    kExpertHidden * kExpertIntermediate * sizeof(__bf16);
constexpr int kW2TileElements = kTile * kExpertIntermediate;
constexpr int kW2Panels = kExpertHidden / kTile;
constexpr int kW2CodecBlock = 512;
constexpr int kW2CodecHalf = kW2CodecBlock / 2;
constexpr int kW2CodecBlocks = kW2TileElements / kW2CodecBlock;
constexpr int kW2CacheGroupPanels = 4;
constexpr int kW2CacheGroupColumns = kW2CacheGroupPanels * kTile;
constexpr int kW2CacheGroups = kW2Panels / kW2CacheGroupPanels;

struct alignas(PACC_DATA_ALIGN) W2CachedPanelGroup {
  static constexpr size_t kBytes = kW2CacheGroupPanels * 53 * 1024;
  // Four adjacent panels share the payload budget. Both block formats have
  // a size divisible by kW2CodecHalf, the unit of these offsets.
  struct alignas(PACC_DATA_ALIGN) Header {
    uint16_t offsets[kW2CacheGroupPanels];
    uint8_t bases[kW2CacheGroupPanels][kW2CodecBlocks];
  } header;
  uint8_t payload[kBytes - sizeof(Header)];
};

static_assert(kW2Panels % kW2CacheGroupPanels == 0);
static_assert(kExpertHidden % (kDevices * kW2CacheGroupColumns) == 0);
static_assert(W2CachedPanelGroup::kBytes / kW2CodecHalf <= UINT16_MAX);
static_assert(sizeof(W2CachedPanelGroup) == W2CachedPanelGroup::kBytes);
constexpr size_t kW2CacheSlotBytes = kW2CacheGroups * sizeof(W2CachedPanelGroup);

constexpr int kBf16GemmCommand = 2;
constexpr int kFp32GemmCommand = 3;
constexpr int kReady = 1;
constexpr int kDeviceSramBytes = 1024 * 1024;

// EVB2 uses 2 MiB PMD mappings. Restrict the hint to complete, aligned
// pages owned by this allocation. Failure to promote leaves it usable.
constexpr size_t kExpertPageBytes = 2 * 1024 * 1024;
static_assert(kExpertPageBytes % PACC_DATA_ALIGN == 0);

void advise_expert_pages(void* data, size_t bytes) {
  const size_t whole = bytes / kExpertPageBytes * kExpertPageBytes;
  if (whole != 0) madvise(data, whole, MADV_HUGEPAGE);
}

void* allocate_expert_scratch(size_t bytes) {
  void* data = nullptr;
  if (posix_memalign(&data, kExpertPageBytes, bytes) != 0) {
    return std::aligned_alloc(PACC_DATA_ALIGN, bytes);
  }
  advise_expert_pages(data, bytes);
  return data;
}

struct ExpertWorkspace {
  uint16_t* expert_weight = nullptr;
  uint16_t* expert_input = nullptr;
  float* expert_output = nullptr;
  size_t workspace_rows = 0;

  ~ExpertWorkspace() {
    std::free(expert_weight);
    std::free(expert_input);
    std::free(expert_output);
  }
};

struct ExactW13Workspace {
  uint16_t* input = nullptr;
  size_t rows = 0;

  ~ExactW13Workspace() { std::free(input); }

  bool reserve(int count) {
    const size_t padded = ((count + kTile - 1) / kTile) * kTile;
    if (padded <= rows) return true;
    auto* next = static_cast<uint16_t*>(std::aligned_alloc(
        PACC_DATA_ALIGN, padded * kExpertHidden * sizeof(uint16_t)));
    if (next == nullptr) return false;
    std::free(input);
    input = next;
    rows = padded;
    return true;
  }
};

class W2WeightCache {
 public:
  struct Layer {
    rvv_codec_matrix matrix = {};
    uint32_t scores[kExperts] = {};
    int slots[kExperts];
    bool ready[kExperts] = {};
    bool oversized[kExperts] = {};

    Layer() { std::fill_n(slots, kExperts, -1); }
  };

  struct Lookup {
    W2CachedPanelGroup* data = nullptr;
    bool ready = false;
  };

  ~W2WeightCache() {
    std::free(storage_);
    delete[] layers_;
  }

  int configure(size_t layer_count, size_t budget) {
    if (layers_ != nullptr || layer_count == 0) return -EINVAL;
    const size_t slots = std::min<size_t>(
        kExperts, budget / kW2CacheSlotBytes / layer_count);
    if (slots == 0) return -EINVAL;
    const size_t bytes = layer_count * slots * kW2CacheSlotBytes;
    auto* layers = new (std::nothrow) Layer[layer_count];
    if (layers == nullptr) return -ENOMEM;
    void* storage = nullptr;
    if (posix_memalign(&storage, kExpertPageBytes, bytes) != 0) {
      delete[] layers;
      return -ENOMEM;
    }
    advise_expert_pages(storage, bytes);
    layers_ = layers;
    storage_ = static_cast<W2CachedPanelGroup*>(storage);
    layer_count_ = layer_count;
    slots_per_layer_ = slots;
    counters_.capacity_bytes = bytes;
    return 0;
  }

  Layer* prepare(const rvv_pacc_expert_batch& batch) {
    if (layers_ == nullptr || batch.down == nullptr || batch.min_w2_rows <= 0) {
      return nullptr;
    }
    Layer* layer = find_layer(*batch.down);
    if (layer == nullptr) return nullptr;

    // Give each layer its own quota. Recent route sizes rank experts without
    // evicting earlier layers on a long prefill through the entire model.
    for (uint32_t& score : layer->scores) score /= 2;
    const long minimum = std::max<long>(RVV_PACC_MIN_EXPERT_ROWS, batch.min_w2_rows);
    for (long group = 0; group < batch.groups; ++group) {
      const long begin = batch.offsets[group];
      const long rows = batch.offsets[group + 1] - begin;
      if (rows >= minimum) {
        const int expert = batch.ids[batch.order[begin]];
        if (expert >= 0 && expert < kExperts && !layer->oversized[expert]) {
          layer->scores[expert] += std::min<long>(rows, UINT32_MAX / 2);
        }
      }
    }
    int ranked[kExperts];
    for (int e = 0; e < kExperts; ++e) ranked[e] = e;
    std::partial_sort(ranked, ranked + slots_per_layer_, ranked + kExperts,
                      [layer](int a, int b) {
      if (layer->scores[a] != layer->scores[b]) return layer->scores[a] > layer->scores[b];
      if (layer->ready[a] != layer->ready[b]) return layer->ready[a];
      return a < b;
    });

    bool keep[kExperts] = {};
    bool used[kExperts] = {};
    for (size_t i = 0; i < slots_per_layer_; ++i) {
      const int expert = ranked[i];
      if (layer->scores[expert] == 0) break;
      keep[expert] = true;
      if (layer->slots[expert] >= 0) used[layer->slots[expert]] = true;
    }
    size_t free = 0;
    for (int expert = 0; expert < kExperts; ++expert) {
      if (!keep[expert]) {
        layer->slots[expert] = -1;
        layer->ready[expert] = false;
      } else if (layer->slots[expert] < 0) {
        while (used[free]) ++free;
        used[free] = true;
        layer->slots[expert] = free;
      }
    }
    return layer;
  }

  Lookup lookup(const Layer* layer, int expert) const {
    if (layer == nullptr || expert < 0 || expert >= kExperts || layer->slots[expert] < 0) {
      return {};
    }
    const size_t slot = (layer - layers_) * slots_per_layer_ + layer->slots[expert];
    return {storage_ + slot * kW2CacheGroups, layer->ready[expert]};
  }

  void record(Layer* layer, int expert, Lookup slot, bool packed) {
    if (layers_ == nullptr) return;
    if (slot.ready) {
      ++counters_.hits;
    } else if (packed) {
      layer->ready[expert] = true;
      ++counters_.fills;
    } else {
      if (slot.data) {
        // The weights are immutable. Release the slot on the next admission.
        layer->oversized[expert] = true;
        layer->scores[expert] = 0;
      }
      ++counters_.uncached;
    }
  }

  rvv_pacc_w2_cache_counters counters() const { return counters_; }

  Layer* find_existing(const rvv_codec_matrix& matrix) {
    // Codec storage is immutable for the worker lifetime. The caller can
    // reconstruct its descriptor for each dispatch.
    for (size_t i = 0; i < layers_used_; ++i) {
      const auto& cached = layers_[i].matrix;
      if (cached.headers == matrix.headers && cached.payload == matrix.payload &&
          cached.offsets == matrix.offsets) {
        return layers_ + i;
      }
    }
    return nullptr;
  }

 private:
  Layer* find_layer(const rvv_codec_matrix& matrix) {
    if (auto* existing = find_existing(matrix)) return existing;
    if (layers_used_ == layer_count_) return nullptr;
    Layer* layer = layers_ + layers_used_++;
    layer->matrix = matrix;
    return layer;
  }

  W2CachedPanelGroup* storage_ = nullptr;
  Layer* layers_ = nullptr;
  size_t layer_count_ = 0;
  size_t layers_used_ = 0;
  size_t slots_per_layer_ = 0;
  rvv_pacc_w2_cache_counters counters_ = {};
};

struct Devices {
  pacc* handles[kDevices] = {};
  PaccMatrixTeam teams[kDevices];
  // The opaque four-hart SDK kernel cannot remap its matrix workers.
  int full_devices[kDevices] = {};
  int full_count = 0;
  ExpertWorkspace slots[kExpertSlots];
  ExactW13Workspace w13_slots[2];
  ExactW13Workspace shared_w13_input;
  PaccAttentionWorkspace* attention = nullptr;
  W2WeightCache w2_weights;
};

// GEMM message ABI from the PACC Mini Demo SDK archive.
// The compatibility message prefix precedes the GEMM dimensions and strides.
struct alignas(PACC_DATA_ALIGN) MatrixMessage {
  int command;
  int status;
  int device;
  int rows;
  int columns;
  int depth;
  int m_stride;
  int n_stride;
  int k_stride;
  const void* a;
  const void* b;
  float* c;
};

static_assert(sizeof(MatrixMessage) == 64);
static_assert(offsetof(MatrixMessage, a) == 40);
static_assert(offsetof(MatrixMessage, c) == 56);

struct StagedGemmMessage {
  MatrixMessage gemm;
  alignas(PACC_DATA_ALIGN) int staged;
  const W2CachedPanelGroup* cached_weights = nullptr;
  bool compact_activation = false;
  PaccMatrixTeam team{};
};

struct alignas(PACC_DATA_ALIGN) PipelinePanel {
  int ready;
  int consumed;
  int read;
};

struct W2PipelineMessage {
  MatrixMessage gemm;
  bool activation_resident;
  const W2CachedPanelGroup* cached_weights;
  alignas(PACC_DATA_ALIGN) int arrivals;
  int phase;
  PipelinePanel panels[2];
  PaccMatrixTeam team{};
};

struct W2Tail {
  const float* activation;
  float* output;
  int rows;
  int first_column;
};

struct W2BufferedMessage {
  MatrixMessage gemm;
  W2Tail tail;
  const W2CachedPanelGroup* cached_weights;
  bool compact_activation;
  alignas(PACC_DATA_ALIGN) int arrivals;
  int phase;
  PipelinePanel panels[2][2];
  PaccMatrixTeam team{};
};

constexpr int kW2FixedPanel = 256;
constexpr int kW2StreamPanel = 128;
constexpr int kW2FixedElements = kW2FixedPanel * kExpertIntermediate;
constexpr int kW2StreamElements = kW2StreamPanel * kExpertIntermediate;
constexpr int kW2ComputeWorkers = 2;

static_assert((kW2FixedElements + 2 * kW2StreamElements) * sizeof(float) ==
              kDeviceSramBytes);

static_assert(kExpertHidden / kDevices * kExpertIntermediate * sizeof(float) <=
              kDeviceSramBytes);

extern "C" void __pacc_init_threadpool(int device);
extern "C" void run_mul_mat_4tm4tn_bf16(const pacc_u*, const MatrixMessage*,
                                        size_t output_pattern);
extern "C" void run_mul_mat_4tm4tn_fp32(const pacc_u*, const MatrixMessage*);
extern "C" void pacc_gemm_a1b01_f32pc_f32cp_f32_4th_tail_xsfmm32a32f(
    size_t m1, size_t n1, size_t k, const float* a, size_t rsa1,
    const float* b, size_t csb1, float* c, size_t rsc0, size_t rsc1,
    size_t csc1, bool accum, size_t tail_m, size_t tail_n, size_t ith);
extern "C" void __pacc_transpose_e16_zve32x(size_t rows, size_t columns,
                                            const uint16_t* input,
                                            size_t input_stride,
                                            uint16_t* output,
                                            size_t output_stride);
extern "C" void __pacc_transpose_e32_zve32x(size_t rows, size_t columns,
                                            const uint32_t* input,
                                            size_t input_stride,
                                            uint32_t* output,
                                            size_t output_stride);

__pacc_kernel__ void gemm_kernel(const pacc_u* worker, void* message) {
  constexpr size_t kRowMajorOutput = 0;
  run_mul_mat_4tm4tn_bf16(worker, static_cast<const MatrixMessage*>(message),
                          kRowMajorOutput);
}

void stage_w13_weights(uint16_t* out, const uint16_t* in0) {
  constexpr int kCpuTile = 16;
  const auto* in1 = in0 + kExpertHidden * kCpuTile;
  const auto* in2 = in1 + kExpertHidden * kCpuTile;
  const auto* in3 = in2 + kExpertHidden * kCpuTile;
  int blocks = kExpertHidden / 8;
  // Gather eight K rows from four RVV column tiles into a 64-column tile.
  // Place the even K rows before the odd rows for the paired XSfmm loads.
  asm volatile(
      "vsetvli zero, %[lanes], e64, m8, ta, ma\n"
      "vid.v v16\n"
      "vsrl.vi v24, v16, 2\nvand.vi v24, v24, 3\nvsll.vi v24, v24, 5\n"
      "vsrl.vi v8, v16, 4\nvand.vi v8, v8, 3\nvsll.vi v8, v8, 3\nvor.vv v24, v24, v8\n"
      "vsrl.vi v8, v16, 6\nvsll.vi v8, v8, 2\nvor.vv v24, v24, v8\n"
      "vand.vi v16, v16, 3\nvor.vv v16, v16, v24\n"
      "1:\n"
      "vl2re16.v v0, (%[in0])\nvl2re16.v v2, (%[in1])\n"
      "vl2re16.v v4, (%[in2])\nvl2re16.v v6, (%[in3])\n"
      "vrgather.vv v8, v0, v16\nvs8r.v v8, (%[out])\n"
      "addi %[in0], %[in0], 256\naddi %[in1], %[in1], 256\n"
      "addi %[in2], %[in2], 256\naddi %[in3], %[in3], 256\n"
      "addi %[out], %[out], 1024\n"
      "addi %[blocks], %[blocks], -1\n"
      "bnez %[blocks], 1b\n"
      : [out] "+&r"(out), [in0] "+&r"(in0), [in1] "+&r"(in1),
        [in2] "+&r"(in2), [in3] "+&r"(in3), [blocks] "+&r"(blocks)
      : [lanes] "r"(128L)
      : "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7",
        "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15",
        "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23",
        "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31",
        "vl", "vtype", "memory");
}

void widen_w2_weights(float* local, const __bf16* weight, int count) {
  for (int i = 0, vl; i < count; i += vl) {
    vl = __riscv_vsetvl_e16m4(count - i);
    const auto bits = __riscv_vle16_v_bf16m4(weight + i, vl);
    __riscv_vse32_v_f32m8(local + i, __riscv_vfwcvtbf16_f_f_v_f32m8(bits, vl), vl);
  }
}

static inline __attribute__((always_inline)) void decode_cached_w2_half(
    float* dest, const uint8_t* src, vuint8m2_t code, uint8_t base) {
  constexpr size_t vl = kW2CodecBlock / 2;
  const auto sign = __riscv_vsll_vx_u8m2(code, 7, vl);
  const auto delta = __riscv_vsrl_vx_u8m2(code, 1, vl);
  const auto high = __riscv_vadd_vx_u8m2(__riscv_vor_vv_u8m2(sign, delta, vl), base, vl);
  const auto upper = __riscv_vsll_vx_u16m4(__riscv_vwaddu_vx_u16m4(high, 0, vl), 8, vl);
  const auto bits = __riscv_vwaddu_wv_u16m4(upper, __riscv_vle8_v_u8m2(src, vl), vl);
  const auto fp32 = __riscv_vfwcvtbf16_f_f_v_f32m8(
      __riscv_vreinterpret_v_u16m4_bf16m4(bits), vl);
  __riscv_vse32_v_f32m8(dest, fp32, vl);
}

static void decode_cached_w2_panel(float* out,
                                  const uint8_t (&bases)[kW2CodecBlocks],
                                  const uint8_t* src) {
  constexpr size_t half = kW2CodecHalf;
  for (uint8_t base : bases) {
    if (base == RVV_CODEC_RAW) {
      widen_w2_weights(out, reinterpret_cast<const __bf16*>(src), kW2CodecBlock);
      src += kW2CodecBlock * sizeof(__bf16);
    } else {
      const auto code = __riscv_vle8_v_u8m2(src + kW2CodecBlock, half);
      decode_cached_w2_half(out, src, __riscv_vand_vx_u8m2(code, 15, half), base);
      decode_cached_w2_half(out + half, src + half, __riscv_vsrl_vx_u8m2(code, 4, half), base);
      src += kW2CodecBlock + half;
    }
    out += kW2CodecBlock;
  }
}

// Every device partition and SRAM load starts on a whole W2 column panel.
void load_w2_weights(float* local, const void* weight, const W2CachedPanelGroup* cached,
                     int offset, int count) {
  if (cached == nullptr) {
    widen_w2_weights(local, static_cast<const __bf16*>(weight) + offset, count);
    return;
  }
  int panel = offset / kW2TileElements;
  for (int i = 0; i < count; i += kW2TileElements, ++panel) {
    const auto& group = cached[panel / kW2CacheGroupPanels];
    const int index = panel % kW2CacheGroupPanels;
    decode_cached_w2_panel(local + i, group.header.bases[index],
                           group.payload + group.header.offsets[index] * kW2CodecHalf);
  }
}

void copy_w2_input(float* local, const float* input, int count) {
  for (int i = 0, vl; i < count; i += vl) {
    vl = __riscv_vsetvl_e32m8(count - i);
    __riscv_vse32_v_f32m8(local + i, __riscv_vle32_v_f32m8(input + i, vl), vl);
  }
}

template <class Message>
void w2_workers_barrier(Message& message) {
  const int phase = __atomic_load_n(&message.phase, __ATOMIC_ACQUIRE);
  if (__atomic_fetch_add(&message.arrivals, 1, __ATOMIC_ACQ_REL) == kWorkersPerDevice - 1) {
    __atomic_store_n(&message.arrivals, 0, __ATOMIC_RELAXED);
    __atomic_store_n(&message.phase, phase + 1, __ATOMIC_RELEASE);
  } else {
    while (__atomic_load_n(&message.phase, __ATOMIC_ACQUIRE) == phase) {}
  }
}

void w2_panel_gemm(const MatrixMessage& gemm, int rows, int columns, const float* a,
                   const float* b, float* c, int worker) {
  pacc_gemm_a1b01_f32pc_f32cp_f32_4th_tail_xsfmm32a32f(
      (rows + kTile - 1) / kTile, columns / kTile, kExpertIntermediate,
      a, kW2TileElements, b, kW2TileElements, c, gemm.n_stride,
      kTile * gemm.n_stride, kTile, false, rows % kTile, 0, worker);
}

__pacc_kernel__ void fp32_w2_pipeline_kernel(const pacc_u* worker, void* argument) {
  auto& message = *static_cast<W2PipelineMessage*>(argument);
  const auto& gemm = message.gemm;
  const auto* input = static_cast<const float*>(gemm.a);
  auto* output = gemm.c;
  auto* fixed = static_cast<float*>(worker->sram);
  auto* stream = fixed + kW2FixedElements;
  const int uid = message.team.rank[worker->uid];
  const bool fixed_a = message.activation_resident;
  const int outer = fixed_a ? gemm.rows : gemm.columns;
  const int inner = fixed_a ? gemm.columns : gemm.rows;

  for (int first = 0; first < outer; first += kW2FixedPanel) {
    const int extent = std::min(outer - first, kW2FixedPanel);
    const int copy = (extent + kTile - 1) / kTile * kW2TileElements / kWorkersPerDevice;
    const int offset = uid * copy;
    if (uid == 0) {
      for (auto& panel : message.panels) {
        panel.ready = panel.consumed = 0;
      }
    }
    if (fixed_a) {
      copy_w2_input(fixed + offset, input + static_cast<size_t>(first) * kExpertIntermediate + offset, copy);
    } else {
      load_w2_weights(fixed + offset, gemm.b, message.cached_weights,
                      first * kExpertIntermediate + offset, copy);
    }
    w2_workers_barrier(message);

    // The two loader harts fill the other SRAM bank while the two GEMM harts
    // use the current one. A slot can be reused after both consumers finish.
    for (int block = 0, pos = 0; pos < inner; ++block, pos += kW2StreamPanel) {
      const int count = std::min(inner - pos, kW2StreamPanel);
      auto& panel = message.panels[block % 2];
      auto* buffer = stream + (block % 2) * kW2StreamElements;
      const int prior = 2 * (block / 2);
      if (uid >= kW2ComputeWorkers) {
        while (__atomic_load_n(&panel.consumed, __ATOMIC_ACQUIRE) != prior) {}
        const int half = (count + kTile - 1) / kTile * kW2TileElements / 2;
        const int slice = (uid - kW2ComputeWorkers) * half;
        const size_t source = static_cast<size_t>(pos) * kExpertIntermediate + slice;
        if (fixed_a) {
          load_w2_weights(buffer + slice, gemm.b, message.cached_weights, source, half);
        } else {
          copy_w2_input(buffer + slice, input + source, half);
        }
        __atomic_add_fetch(&panel.ready, 1, __ATOMIC_ACQ_REL);
      } else {
        while (__atomic_load_n(&panel.ready, __ATOMIC_ACQUIRE) != prior + 2) {}
        if (fixed_a) {
          w2_panel_gemm(gemm, extent, count, fixed, buffer,
                        output + static_cast<size_t>(first) * gemm.n_stride + pos, uid);
        } else {
          auto* c = output + static_cast<size_t>(pos) * gemm.n_stride + first;
          w2_panel_gemm(gemm, count, extent, buffer, fixed, c, uid);
          if (count <= kTile) {
            w2_panel_gemm(gemm, count, extent, buffer, fixed, c, uid + kW2ComputeWorkers);
          }
        }
        __atomic_add_fetch(&panel.consumed, 1, __ATOMIC_ACQ_REL);
      }
    }
    w2_workers_barrier(message);
  }
}

#define W2_XSFMM_BEGIN ".option push\n.option arch, +xsfmm64t,+xsfmm32a32f\n"
#define W2_XSFMM_END ".option pop\n"

template <int row_tiles, int column_tiles>
__attribute__((always_inline)) inline void w2_accumulate_tiles(
    const float* a0, const float* a1, const float* b0, const float* b1,
    const float* a2 = nullptr, const float* a3 = nullptr, int active_rows = kTile) {
  static_assert(row_tiles <= 4 && (row_tiles < 3 || column_tiles == 1));
  const auto* extra = row_tiles == 4 ? a3 : b1;
  int loops = kExpertIntermediate / 4;
  asm volatile(
      W2_XSFMM_BEGIN
      "sf.vsettnt zero, %[edge], e32, w1\n"
      "sf.vsettm zero, %[active]\n"
      "sf.vsettk zero, %[one]\n"
      "sf.vtzero.t mt0\n"
      ".if %[columns] == 2 || %[rows] == 4\nsf.vtzero.t mt4\n.endif\n"
      ".if %[rows] >= 2\nsf.vtzero.t mt8\n.endif\n"
      ".if (%[rows] == 2 && %[columns] == 2) || %[rows] >= 3\n"
      "sf.vtzero.t mt12\n.endif\n"
      "1:\n"
      ".rept 4\n"
      "vle32.v v0, (%[a0])\n"
      "addi %[a0], %[a0], 256\n"
      ".if %[rows] >= 2\nvle32.v v8, (%[a1])\naddi %[a1], %[a1], 256\n.endif\n"
      "vle32.v v16, (%[b0])\n"
      "addi %[b0], %[b0], 256\n"
      ".if %[columns] == 2\nvle32.v v24, (%[extra])\naddi %[extra], %[extra], 256\n.endif\n"
      ".if %[rows] >= 3\nvle32.v v24, (%[a2])\naddi %[a2], %[a2], 256\n.endif\n"
      ".if %[rows] == 4\nvle32.v v4, (%[extra])\naddi %[extra], %[extra], 256\n.endif\n"
      "sf.mm.f.f mt0, v0, v16\n"
      ".if %[columns] == 2\nsf.mm.f.f mt4, v0, v24\n.endif\n"
      ".if %[rows] >= 2\nsf.mm.f.f mt8, v8, v16\n.endif\n"
      ".if %[rows] == 2 && %[columns] == 2\nsf.mm.f.f mt12, v8, v24\n.endif\n"
      ".if %[rows] >= 3\nsf.mm.f.f mt12, v24, v16\n.endif\n"
      ".if %[rows] == 4\nsf.mm.f.f mt4, v4, v16\n.endif\n"
      ".endr\n"
      "addi %[loops], %[loops], -1\n"
      "bnez %[loops], 1b\n"
      W2_XSFMM_END
      : [a0] "+&r"(a0), [a1] "+&r"(a1), [a2] "+&r"(a2),
        [b0] "+&r"(b0), [extra] "+&r"(extra),
        [loops] "+&r"(loops)
      : [edge] "r"(kTile), [active] "r"(active_rows), [one] "r"(1),
        [rows] "i"(row_tiles), [columns] "i"(column_tiles)
      : "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7",
        "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15",
        "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23",
        "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31",
        "vl", "vtype", "memory");
}

template <int row_tiles, int column_tiles>
__attribute__((always_inline)) inline void w2_store_tile_rows(float* c00, int active_rows = kTile) {
  constexpr int kStride = column_tiles * kTile * sizeof(float);
  auto* c01 = c00 + (row_tiles == 4 ? 3 * kTile * kTile : kTile);
  auto* c10 = c00 + kTile * kTile * column_tiles;
  auto* c11 = c10 + kTile;
  auto* c20 = c10 + kTile * kTile * column_tiles;
  long t0 = 0, t4 = 4L << 27, t8 = 8L << 27, t12 = 12L << 27;
  asm volatile(
      W2_XSFMM_BEGIN
      "sf.vsettnt zero, %[edge], e32, w1\n"
      "1:\n"
      "sf.vste32 %[t0], (%[c00])\n"
      "add %[c00], %[c00], %[stride]\n"
      ".if %[columns] == 2 || %[rows] == 4\n"
      "sf.vste32 %[t4], (%[c01])\n"
      "add %[c01], %[c01], %[stride]\n"
      "addi %[t4], %[t4], 1\n"
      ".endif\n"
      ".if %[rows] >= 2\n"
      "sf.vste32 %[t8], (%[c10])\n"
      "add %[c10], %[c10], %[stride]\n"
      "addi %[t8], %[t8], 1\n"
      ".endif\n"
      ".if %[rows] == 2 && %[columns] == 2\n"
      "sf.vste32 %[t12], (%[c11])\n"
      "add %[c11], %[c11], %[stride]\n"
      "addi %[t12], %[t12], 1\n"
      ".endif\n"
      ".if %[rows] >= 3\n"
      "sf.vste32 %[t12], (%[c20])\n"
      "add %[c20], %[c20], %[stride]\n"
      "addi %[t12], %[t12], 1\n"
      ".endif\n"
      "addi %[t0], %[t0], 1\n"
      "bne %[t0], %[active], 1b\n"
      "sf.vtdiscard\n"
      W2_XSFMM_END
      : [c00] "+&r"(c00), [c01] "+&r"(c01), [c10] "+&r"(c10), [c11] "+&r"(c11), [c20] "+&r"(c20),
        [t0] "+&r"(t0), [t4] "+&r"(t4), [t8] "+&r"(t8), [t12] "+&r"(t12)
      : [edge] "r"(kTile), [active] "r"(active_rows), [stride] "r"(kStride),
        [rows] "i"(row_tiles), [columns] "i"(column_tiles)
      : "vl", "vtype", "memory");
}

#undef W2_XSFMM_BEGIN
#undef W2_XSFMM_END

template <int column_tiles>
void w2_copy_tile_rows(float* output, const float* local, size_t stride, int rows) {
  constexpr int kWidth = column_tiles * kTile * sizeof(float);
  for (int row = 0; row < rows; ++row, output += stride, local += column_tiles * kTile) {
    asm volatile(
        ".if %[width] == 512\n"
        "vl4re32.v v0, (%[in])\n"
        "vs4r.v v0, (%[out])\n"
        ".else\n"
        "vl2re32.v v0, (%[in])\n"
        "vs2r.v v0, (%[out])\n"
        ".endif\n"
        :: [in] "r"(local), [out] "r"(output), [width] "i"(kWidth)
        : "v0", "v1", "v2", "v3", "memory");
  }
}

void unpack_compact_w2(const float* input, float* fixed, int rows, int uid) {
  constexpr int chunk = kExpertIntermediate / kWorkersPerDevice;
  const int column = uid * chunk;
  // The K-major SRAM view still has a 64-row pitch. Only the valid row
  // positions are read by W2 with its short TM.
  for (int row = 0; row < rows; ++row) {
    size_t vl = __riscv_vsetvl_e32m4(chunk);
    auto v = __riscv_vle32_v_f32m4(input + row * kExpertIntermediate + column, vl);
    __riscv_vsse32_v_f32m4(fixed + column * kTile + row, kTile * sizeof(float), v, vl);
  }
}

template <bool columns>
void w2_buffer_activations(const MatrixMessage& gemm, float* fixed,
                           int first, int extent, int uid) {
  const auto* input = static_cast<const float*>(gemm.a)
      + static_cast<size_t>(first) * kExpertIntermediate;
  if constexpr (columns) {
    const bool three = extent > 2 * kTile;
    const int tile = three ? uid : uid / 2;
    const int count = three ? kW2TileElements : kW2TileElements / 2;
    const int offset = three ? 0 : uid % 2 * count;
    if (tile * kTile < extent) {
      // Alternate the activation tiles between the two resident banks.
      const int bank_offset = tile % 2 * kW2StreamElements + tile / 2 * kW2TileElements;
      copy_w2_input(fixed + bank_offset + offset,
                    input + tile * kW2TileElements + offset, count);
    }
  } else {
    const int offset = uid * kW2TileElements;
    if (uid * kTile < extent) {
      copy_w2_input(fixed + offset, input + offset, kW2TileElements);
    } else {
      std::fill_n(fixed + offset, kW2TileElements, 0.0f);
    }
  }
}

inline bool w2_shares_tail(const W2Tail& tail, int block_column) {
  const int offset = block_column - tail.first_column;
  return static_cast<unsigned int>(offset) < kExpertHidden / kDevices;
}

template <bool columns, bool shared_tail = false>
void w2_buffered_gemm(const pacc_u* worker, W2BufferedMessage& message) {
  static_assert(!shared_tail || columns);
  constexpr int kLanes = kW2ComputeWorkers;
  constexpr int kCredits = columns ? 1 : kLanes;
  constexpr int kWorkerRows = kW2FixedPanel / kLanes;
  const auto& gemm = message.gemm;
  auto* fixed = static_cast<float*>(worker->sram);
  auto* stream = fixed + kW2FixedElements;
  const int uid = message.team.rank[worker->uid];
  const int lane = uid % kLanes;
  const int blocks = gemm.columns / kW2StreamPanel;
  for (int first = 0; first < gemm.rows; first += kW2FixedPanel) {
    const int extent = std::min(gemm.rows - first, kW2FixedPanel);
    if (first != 0 && uid == 0) {
      for (auto& slot : message.panels) {
        for (auto& panel : slot) panel = {};
      }
    }
    if (message.compact_activation) {
      unpack_compact_w2(static_cast<const float*>(gemm.a), fixed, extent, uid);
    } else {
      w2_buffer_activations<columns>(gemm, fixed, first, extent, uid);
    }
    if constexpr (shared_tail) {
      // The final activation tile uses the vacant slot after the two or
      // three complete row tiles. Each device computes its own tail columns.
      constexpr int kQuarterTile = kW2TileElements / kWorkersPerDevice;
      const int offset = uid * kQuarterTile;
      const int bank = extent > 2 * kTile ? kW2StreamElements : 0;
      copy_w2_input(fixed + bank + kW2TileElements + offset,
                    message.tail.activation + offset, kQuarterTile);
    }
    w2_workers_barrier(message);
    if (uid >= kLanes) {
      const int output_row = columns ? first : first + lane * kWorkerRows;
      const int output_rows = columns ? extent : std::clamp(extent - lane * kWorkerRows, 0, kWorkerRows);
      const int output_col = columns ? lane * kTile : 0;
      for (int block = 0; block < blocks + 2; ++block) {
        const int slot = block % 2;
        auto& panel = message.panels[slot][columns ? lane : 0];
        auto* buffer = stream + slot * kW2StreamElements + lane * kW2TileElements;
        if (block >= 2) {
          const int prior = kCredits * (block / 2);
          while (__atomic_load_n(&panel.consumed, __ATOMIC_ACQUIRE) != prior) {}
          if (output_rows != 0) {
            const int block_column = (block - 2) * kW2StreamPanel;
            const int col = block_column + output_col;
            w2_copy_tile_rows<columns ? 1 : 2>(
                gemm.c + size_t(output_row) * gemm.n_stride + col, buffer,
                gemm.n_stride, output_rows);
            if constexpr (shared_tail) {
              if (w2_shares_tail(message.tail, block_column)) {
                w2_copy_tile_rows<1>(
                    message.tail.output + (col - message.tail.first_column),
                    buffer + extent * kTile, gemm.n_stride, message.tail.rows);
              }
            }
          }
        }
        if (block < blocks) {
          const int col = block * kW2StreamPanel + lane * kTile;
          load_w2_weights(buffer, gemm.b, message.cached_weights,
                          col * kExpertIntermediate, kW2TileElements);
          __atomic_add_fetch(&panel.ready, 1, __ATOMIC_ACQ_REL);
        }
      }
    } else {
      for (int block = 0; block < blocks; ++block) {
        const int slot = block % 2;
        const int epoch = kCredits * (block / 2 + 1);
        auto& panel = message.panels[slot][columns ? lane : 0];
        auto* buffer = stream + slot * kW2StreamElements;
        auto* result = buffer + lane * kW2TileElements;
        while (__atomic_load_n(&panel.ready, __ATOMIC_ACQUIRE) != epoch) {}
        if constexpr (columns) {
          // Each worker owns its weight tile and can reclaim it independently.
          const auto* a1 = fixed + kW2StreamElements;
          const bool tail = shared_tail && w2_shares_tail(message.tail, block * kW2StreamPanel);
          const int compute_rows = extent + (tail ? kTile : 0);
          if (shared_tail && compute_rows > 3 * kTile) {
            w2_accumulate_tiles<4, 1>(fixed, a1, result, result,
                                     fixed + kW2TileElements, a1 + kW2TileElements);
            w2_store_tile_rows<4, 1>(result);
          } else if (compute_rows > 2 * kTile) {
            w2_accumulate_tiles<3, 1>(fixed, a1, result, result, fixed + kW2TileElements);
            w2_store_tile_rows<3, 1>(result);
          } else if (extent > kTile) {
            w2_accumulate_tiles<2, 1>(fixed, a1, result, result);
            w2_store_tile_rows<2, 1>(result);
          } else {
            const int active_rows = message.compact_activation ? extent : kTile;
            w2_accumulate_tiles<1, 1>(fixed, fixed, result, result, nullptr, nullptr,
                                      active_rows);
            w2_store_tile_rows<1, 1>(result, active_rows);
          }
        } else {
          const auto* a0 = fixed + lane * kW2StreamElements;
          const auto* b1 = buffer + kW2TileElements;
          const bool two_rows = extent > lane * kWorkerRows + kTile;
          if (two_rows) {
            w2_accumulate_tiles<2, 2>(a0, a0 + kW2TileElements, buffer, b1);
          } else {
            w2_accumulate_tiles<1, 2>(a0, a0, buffer, b1);
          }
          // Release both readers before either worker overwrites the weights.
          __atomic_add_fetch(&panel.read, 1, __ATOMIC_ACQ_REL);
          while (__atomic_load_n(&panel.read, __ATOMIC_ACQUIRE) != epoch) {}
          if (two_rows) {
            w2_store_tile_rows<2, 2>(result);
          } else {
            w2_store_tile_rows<1, 2>(result);
          }
        }
        __atomic_add_fetch(&panel.consumed, 1, __ATOMIC_ACQ_REL);
      }
    }
    w2_workers_barrier(message);
  }
}

__pacc_kernel__ void fp32_w2_buffered_kernel(const pacc_u* worker, void* argument) {
  auto& message = *static_cast<W2BufferedMessage*>(argument);
  if (message.tail.rows) {
    w2_buffered_gemm<true, true>(worker, message);
  } else if (message.gemm.rows <= 3 * kTile) {
    w2_buffered_gemm<true>(worker, message);
  } else {
    w2_buffered_gemm<false>(worker, message);
  }
}

__pacc_kernel__ void fp32_w2_kernel(const pacc_u* worker, void* argument) {
  auto* message = static_cast<StagedGemmMessage*>(argument);
  MatrixMessage gemm = message->gemm;
  // Each device owns 512 columns. Its expanded FP32 weights fit in local SRAM.
  const int chunk = gemm.columns * gemm.depth / kWorkersPerDevice;
  const int first = worker->uid * chunk;
  auto* local_weight = static_cast<float*>(worker->sram);
  load_w2_weights(local_weight + first, gemm.b, message->cached_weights, first, chunk);
  __atomic_add_fetch(&message->staged, 1, __ATOMIC_ACQ_REL);
  while (__atomic_load_n(&message->staged, __ATOMIC_ACQUIRE) != kWorkersPerDevice) {}
  gemm.b = local_weight;
  run_mul_mat_4tm4tn_fp32(worker, &gemm);
}

void pack(const uint16_t* input, uint16_t* packed, int rows, int k) {
#pragma omp parallel for schedule(static) if (rows >= 128)
  for (int row = 0; row < rows; row += kTile) {
    const int count = std::min(rows - row, kTile);
    auto* tile = packed + static_cast<size_t>(row) * k;
    if (count < kTile) std::fill_n(tile, kTile * k, uint16_t{0});
    __pacc_transpose_e16_zve32x(count, k, input + static_cast<size_t>(row) * k,
                                k, tile, kTile);
  }
}

void shared_swiglu_row(uint16_t* output, const uint16_t* gate,
                       const uint16_t* up, const uint16_t* silu, int channels) {
  for (int col = 0, vl; col < channels; col += vl) {
    vl = __riscv_vsetvl_e16m4(channels - col);
    const auto gate_bits = __riscv_vle16_v_u16m4(gate + col, vl);
    const auto index = __riscv_vzext_vf2_u32m8(gate_bits, vl);
    const auto byte_index = __riscv_vsll_vx_u32m8(index, 1, vl);
    // The lookup table holds the rounded BF16 result of ATen SiLU.
    const auto silu_bits = __riscv_vluxei32_v_u16m4(silu, byte_index, vl);
    const auto up_bits = __riscv_vle16_v_u16m4(up + col, vl);
    const auto a = __riscv_vfwcvtbf16_f_f_v_f32m8(
        __riscv_vreinterpret_v_u16m4_bf16m4(silu_bits), vl);
    const auto b = __riscv_vfwcvtbf16_f_f_v_f32m8(
        __riscv_vreinterpret_v_u16m4_bf16m4(up_bits), vl);
    const auto result = __riscv_vfncvtbf16_f_f_w_bf16m4(
        __riscv_vfmul_vv_f32m8(a, b, vl), vl);
    __riscv_vse16_v_u16m4(output + col,
                          __riscv_vreinterpret_v_bf16m4_u16m4(result), vl);
  }
}

void pack_shared_swiglu(const uint16_t* gate_up, uint16_t* packed,
                        const uint16_t* silu, int rows) {
  constexpr int kChannelBlock = 128;
  static_assert(kExpertIntermediate % kChannelBlock == 0);
#pragma omp parallel for schedule(static)
  for (int first = 0; first < rows; first += kTile) {
    alignas(64) uint16_t activated[kTile * kChannelBlock];
    const int count = std::min(rows - first, kTile);
    auto* tile = packed + size_t(first) * kExpertIntermediate;
    if (count < kTile) {
      std::fill_n(tile, kTile * kExpertIntermediate, uint16_t{0});
    }
    for (int col = 0; col < kExpertIntermediate; col += kChannelBlock) {
      for (int row = 0; row < count; ++row) {
        const auto* src = gate_up + size_t(first + row) * kExpertGate + col;
        shared_swiglu_row(activated + row * kChannelBlock, src,
                          src + kExpertIntermediate, silu, kChannelBlock);
      }
      __pacc_transpose_e16_zve32x(count, kChannelBlock, activated,
                                  kChannelBlock, tile + col * kTile, kTile);
    }
  }
}

constexpr int kWideDepth = 4096;
constexpr int kWideColumns = 2048;

template <bool paired>
inline void store_projection_input_columns(uint16_t* block, vuint16m1x8_t values,
                                          size_t vl) {
  // A whole-register load places even and odd K rows in separate groups.
  __riscv_vse16_v_u16m1(block, __riscv_vget_v_u16m1x8_u16m1(values, 0), vl);
  __riscv_vse16_v_u16m1(block + (paired ? 4 : 1) * kTile,
                       __riscv_vget_v_u16m1x8_u16m1(values, 1), vl);
  __riscv_vse16_v_u16m1(block + (paired ? 1 : 2) * kTile,
                       __riscv_vget_v_u16m1x8_u16m1(values, 2), vl);
  __riscv_vse16_v_u16m1(block + (paired ? 5 : 3) * kTile,
                       __riscv_vget_v_u16m1x8_u16m1(values, 3), vl);
  __riscv_vse16_v_u16m1(block + (paired ? 2 : 4) * kTile,
                       __riscv_vget_v_u16m1x8_u16m1(values, 4), vl);
  __riscv_vse16_v_u16m1(block + (paired ? 6 : 5) * kTile,
                       __riscv_vget_v_u16m1x8_u16m1(values, 5), vl);
  __riscv_vse16_v_u16m1(block + (paired ? 3 : 6) * kTile,
                       __riscv_vget_v_u16m1x8_u16m1(values, 6), vl);
  __riscv_vse16_v_u16m1(block + 7 * kTile,
                       __riscv_vget_v_u16m1x8_u16m1(values, 7), vl);
}

constexpr int kProjectionPackDepth = 128;

template <bool paired, int depth, bool grouped = false>
inline void transpose_projection_block(const uint16_t* input, uint16_t* packed,
                                       int rows) {
  if (rows < kTile) std::fill_n(packed, kProjectionPackDepth * kTile, uint16_t{0});
  for (int r = 0, vl; r < rows; r += vl) {
    vl = __riscv_vsetvl_e16m1(rows - r);
    const auto* src = input + size_t(r) * depth;
    if constexpr (grouped) {
      static_assert(paired && depth == kWideDepth);
      // Load all four segments of each 64-byte source row before storing
      // the transposed data. Four groups of eight consume all 32 registers.
      static_assert(kProjectionPackDepth % 32 == 0);
      for (int i = 0; i < kProjectionPackDepth; i += 32) {
        constexpr int stride = depth * sizeof(uint16_t);
        const auto a = __riscv_vlsseg8e16_v_u16m1x8(src + i, stride, vl);
        const auto b = __riscv_vlsseg8e16_v_u16m1x8(src + i + 8, stride, vl);
        const auto c = __riscv_vlsseg8e16_v_u16m1x8(src + i + 16, stride, vl);
        const auto d = __riscv_vlsseg8e16_v_u16m1x8(src + i + 24, stride, vl);
        auto* dst = packed + r + i * kTile;
        store_projection_input_columns<true>(dst, a, vl);
        store_projection_input_columns<true>(dst + 8 * kTile, b, vl);
        store_projection_input_columns<true>(dst + 16 * kTile, c, vl);
        store_projection_input_columns<true>(dst + 24 * kTile, d, vl);
      }
    } else {
      for (int i = 0; i < kProjectionPackDepth; i += 8) {
        const auto v =
            __riscv_vlsseg8e16_v_u16m1x8(src + i, depth * sizeof(uint16_t), vl);
        store_projection_input_columns<paired>(packed + r + i * kTile, v, vl);
      }
    }
  }
}

// Transpose cache-sized input blocks directly into their SDK or XSfmm layout.
template <bool paired, bool grouped = false>
void pack_output_projection_input(const uint16_t* input, uint16_t* output,
                                  int rows, __bf16* touch = nullptr) {
#pragma omp parallel for collapse(2) schedule(static)
  for (int first_row = 0; first_row < rows; first_row += kTile) {
    for (int first_k = 0; first_k < kWideDepth; first_k += kProjectionPackDepth) {
      const int count = std::min(rows - first_row, kTile);
      if (touch != nullptr && first_k == 0) {
        // One element in each output page, plus the end if the tensor is offset.
        for (int r = first_row; r < first_row + count; ++r) {
          touch[size_t(r) * kWideColumns] = 0;
        }
        if (first_row + count == rows) touch[size_t(rows) * kWideColumns - 1] = 0;
      }
      transpose_projection_block<paired, kWideDepth, grouped>(
          input + size_t(first_row) * kWideDepth + first_k,
          output + size_t(first_row) * kWideDepth + first_k * kTile, count);
    }
  }
}
void narrow(const float* input, __bf16* output, size_t elements) {
  constexpr size_t kChunk = 4096;
#pragma omp parallel for schedule(static) if (elements >= 65536)
  for (size_t offset = 0; offset < elements; offset += kChunk) {
    const size_t end = std::min(offset + kChunk, elements);
    for (size_t i = offset, vl; i < end; i += vl) {
      vl = __riscv_vsetvl_e32m4(end - i);
      const auto values = __riscv_vle32_v_f32m4(input + i, vl);
      __riscv_vse16_v_bf16m2(output + i,
                             __riscv_vfncvtbf16_f_f_w_bf16m2(values, vl), vl);
    }
  }
}

void launch_gemm(const Devices& devices, const uint16_t* packed_x,
                 const uint16_t* weight, float* fp32, int m, int k, int n,
                 int row_parts) {
  const int count = devices.full_count;
  if (count != kDevices) row_parts = 1;
  const int column_parts = count / row_parts;
  const int column_tiles = n / kTile;
  const int row_tiles = (m + kTile - 1) / kTile;
  MatrixMessage messages[kDevices];
  unsigned long tickets[kDevices];
  for (int d = 0; d < count; ++d) {
    const int panel = d / column_parts;
    const int first = kTile * (panel * row_tiles / row_parts);
    const int end = std::min(m, kTile * ((panel + 1) * row_tiles / row_parts));
    const int id = devices.full_devices[d];
    const int part = d % column_parts;
    const int col = kTile * (column_tiles * part / column_parts);
    const int columns =
        kTile * (column_tiles * (part + 1) / column_parts) - col;
    messages[d] = {kBf16GemmCommand,
                   kReady,
                   id,
                   end - first,
                   columns,
                   k,
                   k,
                   n,
                   k,
                   packed_x + size_t(first) * k,
                   weight + size_t(col) * k,
                   fp32 + size_t(first) * n + col};
    tickets[d] = pacc_launch_kernel_nowait(devices.handles[id], gemm_kernel,
                                           &messages[d]);
  }
  for (int d = 0; d < count; ++d) {
    pacc_wait_kernel(devices.handles[devices.full_devices[d]], tickets[d]);
  }
}

constexpr int kPairedProjectionDepth = 2048;
constexpr int kPairedProjectionTile = kTile * kPairedProjectionDepth;
constexpr int kProjectionRowPanel = kWorkersPerDevice * kTile;
static_assert(sizeof(uint16_t) * kPairedProjectionTile * kWorkersPerDevice == kDeviceSramBytes);

struct PairedProjectionPanel {
  const uint16_t* input;
  const uint16_t* weight;
  __bf16* output;
  int rows;
  int columns;
};

struct alignas(PACC_DATA_ALIGN) PairedProjectionMessage {
  PairedProjectionPanel main;
  PairedProjectionPanel tail;
  int stride;
  alignas(PACC_DATA_ALIGN) int arrivals;
  int phase;
  PaccMatrixTeam team{};
};

// Keep even K rows in registers 0..3 and their partners in 4..7, so one
// whole-register load supplies four consecutive BF16 matrix instructions.
template <int Depth>
void stage_paired_projection_input(uint16_t* out, const uint16_t* in) {
  int blocks = Depth / 8;
  asm volatile(
      "1:\n"
      "vl8re16.v v0, (%[in])\n"
      "addi %[in], %[in], 1024\n"
      "vs1r.v v0, (%[out])\naddi %[out], %[out], 128\n"
      "vs1r.v v2, (%[out])\naddi %[out], %[out], 128\n"
      "vs1r.v v4, (%[out])\naddi %[out], %[out], 128\n"
      "vs1r.v v6, (%[out])\naddi %[out], %[out], 128\n"
      "vs1r.v v1, (%[out])\naddi %[out], %[out], 128\n"
      "vs1r.v v3, (%[out])\naddi %[out], %[out], 128\n"
      "vs1r.v v5, (%[out])\naddi %[out], %[out], 128\n"
      "vs1r.v v7, (%[out])\naddi %[out], %[out], 128\n"
      "addi %[blocks], %[blocks], -1\nbnez %[blocks], 1b\n"
      : [in] "+&r"(in), [out] "+&r"(out), [blocks] "+&r"(blocks)
      :
      : "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "memory");
}

#define PROJECTION_XSFMM_BEGIN ".option push\n.option arch, +xsfmm64t,+xsfmm32a16f\n"
#define PROJECTION_XSFMM_END ".option pop\n"

template <int Depth, bool two_rows>
__attribute__((always_inline)) inline void accumulate_paired_projection(
    const uint16_t* a0, const uint16_t* b0) {
  const auto* a1 = two_rows ? a0 + (kTile * Depth) : a0;
  const auto* b1 = b0 + (kTile * Depth);
  int blocks = Depth / 8;
  asm volatile(
      PROJECTION_XSFMM_BEGIN
      "sf.vsettnt zero, %[edge], e16alt, w2\n"
      "sf.vsettm zero, %[edge]\n"
      "sf.vsettk zero, %[pair]\n"
      "sf.vtzero.t mt0\nsf.vtzero.t mt4\n"
      ".if %[two_rows]\nsf.vtzero.t mt8\nsf.vtzero.t mt12\n.endif\n"
      "1:\n"
      "vl8re16.v v0, (%[a0])\n"
      "addi %[a0], %[a0], 1024\n"
      "vl8re16.v v16, (%[b0])\n"
      "addi %[b0], %[b0], 1024\n"
      "vl8re16.v v24, (%[b1])\n"
      "addi %[b1], %[b1], 1024\n"
      ".if %[two_rows]\nvl8re16.v v8, (%[a1])\naddi %[a1], %[a1], 1024\n.endif\n"
      "sf.mm.f.f mt0, v0, v16\nsf.mm.f.f mt4, v0, v24\n"
      ".if %[two_rows]\nsf.mm.f.f mt8, v8, v16\nsf.mm.f.f mt12, v8, v24\n.endif\n"
      "sf.mm.f.f mt0, v1, v17\nsf.mm.f.f mt4, v1, v25\n"
      ".if %[two_rows]\nsf.mm.f.f mt8, v9, v17\nsf.mm.f.f mt12, v9, v25\n.endif\n"
      "sf.mm.f.f mt0, v2, v18\nsf.mm.f.f mt4, v2, v26\n"
      ".if %[two_rows]\nsf.mm.f.f mt8, v10, v18\nsf.mm.f.f mt12, v10, v26\n.endif\n"
      "sf.mm.f.f mt0, v3, v19\nsf.mm.f.f mt4, v3, v27\n"
      ".if %[two_rows]\nsf.mm.f.f mt8, v11, v19\nsf.mm.f.f mt12, v11, v27\n.endif\n"
      "addi %[blocks], %[blocks], -1\n"
      "bnez %[blocks], 1b\n"
      PROJECTION_XSFMM_END
      : [a0] "+&r"(a0), [a1] "+&r"(a1), [b0] "+&r"(b0), [b1] "+&r"(b1),
        [blocks] "+&r"(blocks)
      : [edge] "r"(kTile), [pair] "r"(2), [two_rows] "i"(two_rows)
      : "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7",
        "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15",
        "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23",
        "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31",
        "vl", "vtype", "memory");
}

// Keep one weight load live across three or four 64-row tiles. After issuing
// the first tile's four K pairs, its vector group can load the last activation
// tile.
template <int Depth, bool FourTiles>
__attribute__((always_inline)) inline void accumulate_paired_projection_rows(
    const uint16_t* a0, const uint16_t* b) {
  const auto* a1 = a0 + (kTile * Depth);
  const auto* a2 = a1 + (kTile * Depth);
  const auto* a3 = a2 + (kTile * Depth);
  int blocks = Depth / 8;
  asm volatile(
      PROJECTION_XSFMM_BEGIN
      "sf.vsettnt zero, %[edge], e16alt, w2\n"
      "sf.vsettm zero, %[edge]\n"
      "sf.vsettk zero, %[pair]\n"
      "sf.vtzero.t mt0\nsf.vtzero.t mt4\nsf.vtzero.t mt8\nsf.vtzero.t mt12\n"
      "1:\n"
      "vl8re16.v v24, (%[b])\n"
      "addi %[b], %[b], 1024\n"
      "vl8re16.v v0, (%[a0])\n"
      "addi %[a0], %[a0], 1024\n"
      "vl8re16.v v8, (%[a1])\n"
      "addi %[a1], %[a1], 1024\n"
      "vl8re16.v v16, (%[a2])\n"
      "addi %[a2], %[a2], 1024\n"
      "sf.mm.f.f mt0, v0, v24\n"
      "sf.mm.f.f mt4, v8, v24\n"
      "sf.mm.f.f mt0, v1, v25\n"
      "sf.mm.f.f mt4, v9, v25\n"
      "sf.mm.f.f mt0, v2, v26\n"
      "sf.mm.f.f mt4, v10, v26\n"
      "sf.mm.f.f mt0, v3, v27\n"
      "sf.mm.f.f mt4, v11, v27\n"
      ".if %[four]\nvl8re16.v v0, (%[a3])\n"
      "addi %[a3], %[a3], 1024\n.endif\n"
      "sf.mm.f.f mt8, v16, v24\n"
      ".if %[four]\nsf.mm.f.f mt12, v0, v24\n.endif\n"
      "sf.mm.f.f mt8, v17, v25\n"
      ".if %[four]\nsf.mm.f.f mt12, v1, v25\n.endif\n"
      "sf.mm.f.f mt8, v18, v26\n"
      ".if %[four]\nsf.mm.f.f mt12, v2, v26\n.endif\n"
      "sf.mm.f.f mt8, v19, v27\n"
      ".if %[four]\nsf.mm.f.f mt12, v3, v27\n.endif\n"
      "addi %[blocks], %[blocks], -1\n"
      "bnez %[blocks], 1b\n" PROJECTION_XSFMM_END
      : [a0] "+&r"(a0), [a1] "+&r"(a1), [a2] "+&r"(a2), [a3] "+&r"(a3),
        [b] "+&r"(b), [blocks] "+&r"(blocks)
      : [four] "i"(FourTiles), [edge] "r"(kTile), [pair] "r"(2)
      : "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10",
        "v11", "v12", "v13", "v14", "v15", "v16", "v17", "v18", "v19", "v20",
        "v21", "v22", "v23", "v24", "v25", "v26", "v27", "v28", "v29", "v30",
        "v31", "vl", "vtype", "memory");
}

template <bool paired_columns = true>
__attribute__((always_inline)) inline void store_paired_projection(
    __bf16* out, int stride, int rows, long first_tile) {
  long c0 = first_tile;
  long c1 = first_tile + (4L << 27);
  asm volatile(
      PROJECTION_XSFMM_BEGIN
      "1:\n"
      "sf.vsettnt zero, %[edge], e32, w1\n"
      "sf.vtmv.v.t v8, %[c0]\n"
      ".if %[paired_columns]\n"
      "sf.vtmv.v.t v16, %[c1]\n"
      ".endif\n"
      "vsetvli zero, %[edge], e16, m1, ta, ma\n"
      "vfncvtbf16.f.f.w v24, v8\n"
      ".if %[paired_columns]\n"
      "vfncvtbf16.f.f.w v25, v16\n"
      "vs2r.v v24, (%[out])\n"
      "addi %[c1], %[c1], 1\n"
      ".else\n"
      "vs1r.v v24, (%[out])\n"
      ".endif\n"
      "addi %[c0], %[c0], 1\n"
      "add %[out], %[out], %[stride]\n"
      "addi %[rows], %[rows], -1\n"
      "bnez %[rows], 1b\n"
      PROJECTION_XSFMM_END
      : [out] "+&r"(out), [c0] "+&r"(c0), [c1] "+&r"(c1), [rows] "+&r"(rows)
      : [edge] "r"(kTile), [stride] "r"(size_t(stride) * sizeof(__bf16)),
        [paired_columns] "i"(paired_columns)
      : "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15",
        "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23",
        "v24", "v25", "vl", "vtype", "memory");
}

template <int Depth>
void compute_paired_projection(const pacc_u* worker, PairedProjectionMessage& msg,
                               const PairedProjectionPanel& panel) {
  auto* local = static_cast<uint16_t*>(worker->sram);
  const int uid = msg.team.rank[worker->uid];
  for (int first = 0; first < panel.rows; first += kProjectionRowPanel) {
    const int extent = std::min(panel.rows - first, kProjectionRowPanel);
    if (uid * kTile < extent) {
      stage_paired_projection_input<Depth>(local + uid * (kTile * Depth),
          panel.input + size_t(first + uid * kTile) * Depth);
    }
    w2_workers_barrier(msg);

    // On a wide projection a three-tile tail reuses each weight load
    // across all three rows. For four tiles split by columns, clip just
    // the final store. A short, full-width row shard benefits from the
    // finer column-pair schedule below when it competes with full shards.
    const bool short_panel =
        Depth == kPairedProjectionDepth && extent > 2 * kTile &&
        (extent <= 3 * kTile || panel.columns < msg.stride);
    if (extent == kProjectionRowPanel || short_panel) {
      for (int col = uid * kTile; uid < msg.team.active && col < panel.columns;
           col += msg.team.active * kTile) {
        const auto* b = panel.weight + size_t(col) * Depth;
        if (extent > 3 * kTile) {
          accumulate_paired_projection_rows<Depth, true>(local, b);
        } else {
          accumulate_paired_projection_rows<Depth, false>(local, b);
        }
        auto* out = panel.output + size_t(first) * msg.stride + col;
        for (long tile = 0; tile * kTile < extent; ++tile) {
          store_paired_projection<false>(
              out + size_t(tile * kTile) * msg.stride, msg.stride,
              std::min(kTile, extent - static_cast<int>(tile) * kTile),
              tile * (4L << 27));
        }
        asm volatile(PROJECTION_XSFMM_BEGIN "sf.vtdiscard\n" PROJECTION_XSFMM_END ::: "memory");
      }
      w2_workers_barrier(msg);
      continue;
    }

    // A tail of more than two tiles uses two row groups per column pair.
    const bool split_rows = extent > 2 * kTile;
    const int tasks = (panel.columns / (2 * kTile)) * (split_rows ? 2 : 1);
    for (int task = uid; uid < msg.team.active && task < tasks;
         task += msg.team.active) {
      const int tile_row = split_rows ? (task % 2) * 2 : 0;
      const int row = first + tile_row * kTile;
      const int col = (split_rows ? task / 2 : task) * 2 * kTile;
      const auto* a = local + tile_row * (kTile * Depth);
      const int rows = std::min(extent - tile_row * kTile, 2 * kTile);
      const auto* b = panel.weight + size_t(col) * Depth;
      auto* out = panel.output + size_t(row) * msg.stride + col;
      if (rows > kTile) {
        accumulate_paired_projection<Depth, true>(a, b);
        store_paired_projection(out, msg.stride, kTile, 0);
        store_paired_projection(out + size_t(kTile) * msg.stride, msg.stride,
                                rows - kTile, 8L << 27);
      } else {
        accumulate_paired_projection<Depth, false>(a, b);
        store_paired_projection(out, msg.stride, rows, 0);
      }
      asm volatile(PROJECTION_XSFMM_BEGIN "sf.vtdiscard\n" PROJECTION_XSFMM_END ::: "memory");
    }
    w2_workers_barrier(msg);
  }
}

template <int Depth>
__pacc_kernel__ void paired_projection_kernel(const pacc_u* worker, void* argument) {
  auto& msg = *static_cast<PairedProjectionMessage*>(argument);
  compute_paired_projection<Depth>(worker, msg, msg.main);
  if (msg.tail.rows) {
    compute_paired_projection<Depth>(worker, msg, msg.tail);
  }
}

constexpr int kWideProjectionMinRows = 384;
static_assert(kWideProjectionMinRows >= kWorkersPerDevice * kTile);
constexpr int kWideDepthPanel = kPairedProjectionDepth;
constexpr int kWideSliceWords = kTile * kWideDepthPanel;
constexpr int kWideColumnPanel = 4 * kTile;
constexpr int kWideDeviceColumns = kWideColumns / kDevices;
static_assert(kWideDepth == 2 * kWideDepthPanel);
static_assert(kWideDeviceColumns % kWideColumnPanel == 0);
static_assert(sizeof(uint16_t) * kWorkersPerDevice * kWideSliceWords == kDeviceSramBytes);

struct alignas(PACC_DATA_ALIGN) WideProjectionMessage {
  const uint16_t* input;
  const uint16_t* weight;
  __bf16* output;
  float* partial;
  int rows;
  int first_col;
  alignas(PACC_DATA_ALIGN) int arrivals;
  int phase;
  PaccMatrixTeam team{};
};

template <bool load>
__attribute__((always_inline)) inline void transfer_projection_tiles(
    float* buffer, int rows, long first_tile, int row_stride = 2 * kTile) {
  long c0 = first_tile;
  long c1 = first_tile + (4L << 27);
  float* next = buffer + kTile;
  asm volatile(
      PROJECTION_XSFMM_BEGIN
      "sf.vsettnt zero, %[edge], e32, w1\n"
      "1:\n"
      ".if %[load]\n"
      "sf.vlte32 %[c0], (%[p])\nsf.vlte32 %[c1], (%[q])\n"
      ".else\n"
      "sf.vste32 %[c0], (%[p])\nsf.vste32 %[c1], (%[q])\n"
      ".endif\n"
      "add %[p], %[p], %[stride]\nadd %[q], %[q], %[stride]\n"
      "addi %[c0], %[c0], 1\naddi %[c1], %[c1], 1\n"
      "addi %[rows], %[rows], -1\nbnez %[rows], 1b\n"
      PROJECTION_XSFMM_END
      : [p] "+&r"(buffer), [q] "+&r"(next), [c0] "+&r"(c0),
        [c1] "+&r"(c1), [rows] "+&r"(rows)
      : [edge] "r"(kTile), [stride] "r"(row_stride * sizeof(float)), [load] "i"(load)
      : "vl", "vtype", "memory");
}

// One activation register group supplies four resident weight tiles.
#define LOAD_PROJECTION_K(reg, pointer) \
  ".if %[k_step] == 1\n" \
  "vl4re16.v " #reg ", (%[" #pointer "])\n" \
  ".else\n" \
  "vl8re16.v " #reg ", (%[" #pointer "])\n" \
  ".endif\n" \
  "addi %[" #pointer "], %[" #pointer "], %[step_bytes]\n"

template <bool init, int k_step = 2, bool pair_input = false,
          int Depth = kWideDepthPanel>
__attribute__((always_inline)) inline void accumulate_projection_four_columns(
    const uint16_t* a, const uint16_t* b0) {
  static_assert(k_step == 1 || k_step == 2);
  static_assert(!pair_input || k_step == 2);
  static_assert(Depth % (4 * k_step) == 0);
  const auto* b1 = b0 + kTile * Depth;
  const auto* b2 = b1 + kTile * Depth;
  const auto* b3 = b2 + kTile * Depth;
  int blocks = Depth / (4 * k_step);
  asm volatile(
      PROJECTION_XSFMM_BEGIN
      "sf.vsettnt zero, %[edge], e16alt, w2\n"
      "sf.vsettm zero, %[edge]\nsf.vsettk zero, %[pair]\n"
      ".if %[init]\nsf.vtzero.t mt0\nsf.vtzero.t mt4\n"
      "sf.vtzero.t mt8\nsf.vtzero.t mt12\n.endif\n"
      "1:\n"
      LOAD_PROJECTION_K(v0, a)
      // Match the packed weight's even/odd K order in registers. This
      // preserves the router's reusable K-major input in host memory.
      ".if %[shuffle]\n"
      "vmv1r.v v8,v1\nvmv1r.v v1,v2\nvmv1r.v v2,v4\nvmv1r.v v4,v8\n"
      "vmv1r.v v8,v3\nvmv1r.v v3,v6\nvmv1r.v v6,v5\nvmv1r.v v5,v8\n"
      ".endif\n"
      LOAD_PROJECTION_K(v8, b0)
      LOAD_PROJECTION_K(v16, b1)
      LOAD_PROJECTION_K(v24, b2)
      "sf.mm.f.f mt0, v0, v8\nsf.mm.f.f mt4, v0, v16\n"
      "sf.mm.f.f mt0, v1, v9\nsf.mm.f.f mt4, v1, v17\n"
      "sf.mm.f.f mt0, v2, v10\nsf.mm.f.f mt4, v2, v18\n"
      "sf.mm.f.f mt0, v3, v11\nsf.mm.f.f mt4, v3, v19\n"
      LOAD_PROJECTION_K(v8, b3)
      "sf.mm.f.f mt8, v0, v24\nsf.mm.f.f mt12, v0, v8\n"
      "sf.mm.f.f mt8, v1, v25\nsf.mm.f.f mt12, v1, v9\n"
      "sf.mm.f.f mt8, v2, v26\nsf.mm.f.f mt12, v2, v10\n"
      "sf.mm.f.f mt8, v3, v27\nsf.mm.f.f mt12, v3, v11\n"
      "addi %[blocks], %[blocks], -1\nbnez %[blocks], 1b\n"
      PROJECTION_XSFMM_END
      : [a] "+&r"(a), [b0] "+&r"(b0), [b1] "+&r"(b1), [b2] "+&r"(b2),
        [b3] "+&r"(b3), [blocks] "+&r"(blocks)
      : [edge] "r"(kTile), [pair] "r"(k_step), [k_step] "i"(k_step),
        [step_bytes] "i"(512 * k_step), [init] "i"(init), [shuffle] "i"(pair_input)
      : "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7",
        "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15",
        "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23",
        "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31",
        "vl", "vtype", "memory");
}

#undef LOAD_PROJECTION_K

// Each device can stage its entire share of a narrow projection in SRAM.
// All four harts copy their tiles, including harts excluded from XSfmm.
// Active ranks own disjoint 64-row by 256-column output panels.
template <int Depth, int Panels>
__pacc_kernel__ void resident_projection_kernel(const pacc_u* worker,
                                                void* argument) {
  auto& msg = *static_cast<PairedProjectionMessage*>(argument);
  const auto& panel = msg.main;
  const int rank = msg.team.rank[worker->uid];
  auto* sram = static_cast<uint16_t*>(worker->sram);
  constexpr int words = Panels * kTile * Depth;
  static_assert(words * sizeof(uint16_t) * kWorkersPerDevice <=
                kDeviceSramBytes);
  const int offset = rank * words;
  for (int i = 0, vl; i < words; i += vl) {
    vl = __riscv_vsetvl_e16m8(words - i);
    const auto data = __riscv_vle16_v_u16m8(panel.weight + offset + i, vl);
    __riscv_vse16_v_u16m8(sram + offset + i, data, vl);
  }
  w2_workers_barrier(msg);
  if (rank >= msg.team.active) return;
  const int tasks = ((panel.rows - 1) / kTile + 1) * Panels;
  for (int task = rank; task < tasks; task += msg.team.active) {
    const int r = task / Panels * kTile;
    const int c = task % Panels * kWideColumnPanel;
    const auto* a = panel.input + size_t(r) * Depth;
    accumulate_projection_four_columns<true, 2, true, Depth>(a,
                                                             sram + c * Depth);
    auto* dst = panel.output + size_t(r) * msg.stride + c;
    const int rows = std::min(panel.rows - r, kTile);
    store_paired_projection(dst, msg.stride, rows, 0);
    store_paired_projection(dst + 2 * kTile, msg.stride, rows, 8L << 27);
  }
  asm volatile(PROJECTION_XSFMM_BEGIN "sf.vtdiscard\n" PROJECTION_XSFMM_END ::
                   : "memory");
}

// Store all four adjacent tiles in a single row pass.
__attribute__((always_inline)) inline void store_wide_projection(__bf16* out,
                                                                 int rows) {
  long c0 = 0, c1 = 4L << 27, c2 = 8L << 27, c3 = 12L << 27;
  asm volatile(
      PROJECTION_XSFMM_BEGIN
      "1:\n"
      "sf.vsettnt zero, %[edge], e32, w1\n"
      "sf.vtmv.v.t v0, %[c0]\nsf.vtmv.v.t v8, %[c1]\n"
      "sf.vtmv.v.t v16, %[c2]\nsf.vtmv.v.t v24, %[c3]\n"
      "vsetvli zero, %[edge], e16, m1, ta, ma\n"
      "vfncvtbf16.f.f.w v4, v0\nvfncvtbf16.f.f.w v5, v8\n"
      "vfncvtbf16.f.f.w v6, v16\nvfncvtbf16.f.f.w v7, v24\n"
      "vs4r.v v4, (%[out])\n"
      "addi %[c0], %[c0], 1\naddi %[c1], %[c1], 1\n"
      "addi %[c2], %[c2], 1\naddi %[c3], %[c3], 1\n"
      "add %[out], %[out], %[stride]\n"
      "addi %[rows], %[rows], -1\nbnez %[rows], 1b\n" PROJECTION_XSFMM_END
      : [out] "+&r"(out), [c0] "+&r"(c0), [c1] "+&r"(c1), [c2] "+&r"(c2),
        [c3] "+&r"(c3), [rows] "+&r"(rows)
      : [edge] "r"(kTile), [stride] "r"(size_t(kWideColumns) * sizeof(__bf16))
      : "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10",
        "v11", "v12", "v13", "v14", "v15", "v16", "v17", "v18", "v19", "v20",
        "v21", "v22", "v23", "v24", "v25", "v26", "v27", "v28", "v29", "v30",
        "v31", "vl", "vtype", "memory");
}

template <bool last, bool carry = false>
__attribute__((always_inline)) inline void wide_multiply_row(
    const WideProjectionMessage& job, const uint16_t* a, const uint16_t* b,
    int row, int col, int rows) {
  constexpr int kWidth = 2 * kTile;
  // Store pairs of columns contiguously in the existing FP32 workspace.
  // Stride by the actual row count to keep an incomplete tile within bounds.
  auto* partial = job.partial + size_t(row) * kWideColumns + (job.first_col + col) * rows;
  if constexpr (last && !carry) {
    asm volatile(PROJECTION_XSFMM_BEGIN
                 "sf.vsettnt zero, %0, e32, w1\n"
                 "sf.vtzero.t mt0\nsf.vtzero.t mt4\n"
                 "sf.vtzero.t mt8\nsf.vtzero.t mt12\n"
                 PROJECTION_XSFMM_END
                 :: "r"(kTile) : "vl", "vtype", "memory");
    transfer_projection_tiles<true>(partial, rows, 0);
    transfer_projection_tiles<true>(partial + kWidth * rows, rows, 8L << 27);
  }
  accumulate_projection_four_columns<!last>(a, b);
  if constexpr (last) {
    auto* out = job.output + size_t(row) * kWideColumns + col;
    store_wide_projection(out, rows);
  } else if constexpr (!carry) {
    transfer_projection_tiles<false>(partial, rows, 0);
    transfer_projection_tiles<false>(partial + kWidth * rows, rows, 8L << 27);
  }
  if constexpr (last || !carry) {
    asm volatile(PROJECTION_XSFMM_BEGIN "sf.vtdiscard\n" PROJECTION_XSFMM_END ::
                     : "memory");
  }
}

__pacc_kernel__ void wide_projection_kernel(const pacc_u* worker, void* argument) {
  auto& job = *static_cast<WideProjectionMessage*>(argument);
  auto* sram = static_cast<uint16_t*>(worker->sram);
  const int uid = job.team.rank[worker->uid];
  // Each worker owns one full tile. Compute it last in slice 0 and first
  // in slice 1 so its FP32 partial never leaves the matrix registers. Only
  // RVV staging and scalar barriers may run while mt0/4/8/12 are live.
  const int step = job.team.active * kTile;
  const int first = uid * kTile;
  auto* local_weight = sram + uid * kWideSliceWords;
  const auto* held = job.input + size_t(first) * kWideDepth;
  for (int col = 0; col < kWideDeviceColumns; col += kWideColumnPanel) {
    const auto* weight = job.weight + size_t(col + first) * kWideDepth;
    stage_paired_projection_input<2048>(local_weight, weight);
    w2_workers_barrier(job);
    if (uid < job.team.active) {
      for (int row = first + step; row < job.rows; row += step) {
        const auto* a = job.input + size_t(row) * kWideDepth;
        wide_multiply_row<false>(job, a, sram, row, col,
                                 std::min(job.rows - row, kTile));
      }
      wide_multiply_row<false, true>(job, held, sram, first, col, kTile);
    }
    w2_workers_barrier(job);
    stage_paired_projection_input<2048>(local_weight, weight + kWideSliceWords);
    w2_workers_barrier(job);
    if (uid < job.team.active) {
      wide_multiply_row<true, true>(job, held + kWideSliceWords, sram, first,
                                    col, kTile);
      for (int row = first + step; row < job.rows; row += step) {
        const auto* a = job.input + size_t(row) * kWideDepth + kWideSliceWords;
        wide_multiply_row<true>(job, a, sram, row, col,
                                std::min(job.rows - row, kTile));
      }
    }
    w2_workers_barrier(job);
  }
}

void launch_wide_projection(const Devices& devices, const uint16_t* packed_x,
                            const uint16_t* weight, __bf16* output, float* partial,
                            int rows) {
  WideProjectionMessage messages[kDevices] = {};
  unsigned long tickets[kDevices];
  for (int d = 0; d < kDevices; ++d) {
    const int column = d * kWideDeviceColumns;
    auto& msg = messages[d];
    msg.input = packed_x;
    msg.weight = weight + size_t(column) * kWideDepth;
    msg.output = output + column;
    msg.partial = partial;
    msg.rows = rows;
    msg.first_col = column;
    msg.team = devices.teams[d];
    tickets[d] = pacc_launch_kernel_nowait(devices.handles[d], wide_projection_kernel, &msg);
  }
  for (int d = 0; d < kDevices; ++d) pacc_wait_kernel(devices.handles[d], tickets[d]);
}

__pacc_kernel__ void w13_gemm_kernel(const pacc_u* worker, void* argument) {
  auto& message = *static_cast<StagedGemmMessage*>(argument);
  const auto& gemm = message.gemm;
  constexpr int kWeightTile = kExpertHidden * kTile;
  static_assert(kWeightTile == kWideSliceWords);
  static_assert(kWeightTile * sizeof(uint16_t) * kWorkersPerDevice == kDeviceSramBytes);
  const int uid = message.team.rank[worker->uid];
  const int offset = uid * kWeightTile;
  auto* local = static_cast<uint16_t*>(worker->sram);
  stage_w13_weights(local + offset, static_cast<const uint16_t*>(gemm.b) + offset);
  __atomic_add_fetch(&message.staged, 1, __ATOMIC_ACQ_REL);
  while (__atomic_load_n(&message.staged, __ATOMIC_ACQUIRE) != kWorkersPerDevice) {}

  // Each hart handles whole row tiles and reuses each activation load across
  // the four weight tiles in SRAM. Write FP32 for the host SwiGLU.
  if (uid >= message.team.active) return;
  for (int row = uid * kTile; row < gemm.rows;
       row += message.team.active * kTile) {
    const auto* input = static_cast<const uint16_t*>(gemm.a) + size_t(row) * kExpertHidden;
    auto* output = gemm.c + size_t(row) * gemm.n_stride;
    const int count = std::min(gemm.rows - row, kTile);
    accumulate_projection_four_columns<true>(input, local);
    transfer_projection_tiles<false>(output, count, 0, gemm.n_stride);
    transfer_projection_tiles<false>(output + 2 * kTile, count, 8L << 27, gemm.n_stride);
  }
  asm volatile(PROJECTION_XSFMM_BEGIN "sf.vtdiscard\n" PROJECTION_XSFMM_END ::: "memory");
}

// Match SKL sigmoid_f32_zve32f with two X390 tile columns in e32m4.
__attribute__((always_inline)) inline vfloat32m4_t w13_swiglu(
    vfloat32m4_t gate, vfloat32m4_t up, size_t vl) {
  const auto negative = __riscv_vmflt_vf_f32m4_b8(gate, 0, vl);
  auto x = __riscv_vfsgnj_vf_f32m4(gate, -1, vl);
  x = __riscv_vfmax_vf_f32m4(x, -0x1.9fe36ap6f, vl);
  const auto z_i = __riscv_vfcvt_x_f_v_i32m4(
      __riscv_vfmul_vf_f32m4(x, 0x1.715476p0f, vl), vl);
  const auto z = __riscv_vfcvt_f_x_v_f32m4(z_i, vl);
  auto s = __riscv_vfnmsac_vf_f32m4(x, 0x1.62e4p-1f, z, vl);
  s = __riscv_vfnmsac_vf_f32m4(s, 0x1.7f7d1cp-20f, z, vl);
  auto u = __riscv_vfmacc_vf_f32m4(
      __riscv_vfmv_v_f_f32m4(0x1.123bccp-7f, vl), 0x1.6850e4p-10f, s, vl);
  u = __riscv_vfmadd_vv_f32m4(u, s, __riscv_vfmv_v_f_f32m4(0x1.555b98p-5f, vl), vl);
  u = __riscv_vfmadd_vv_f32m4(u, s, __riscv_vfmv_v_f_f32m4(0x1.55548ep-3f, vl), vl);
  u = __riscv_vfmadd_vv_f32m4(u, s, __riscv_vfmv_v_f_f32m4(0x1.fffff8p-2f, vl), vl);
  const auto one = __riscv_vfmv_v_f_f32m4(1.0f, vl);
  u = __riscv_vfmadd_vv_f32m4(u, s, one, vl);
  u = __riscv_vfmadd_vv_f32m4(u, s, one, vl);

  const auto exp = __riscv_vsll_vx_i32m4(__riscv_vadd_vx_i32m4(z_i, 24, vl), 23, vl);
  const auto k = __riscv_vadd_vv_i32m4(__riscv_vreinterpret_v_f32m4_i32m4(u), exp, vl);
  const auto e = __riscv_vfmul_vf_f32m4(__riscv_vreinterpret_v_i32m4_f32m4(k), 0x1p-24f, vl);
  const auto d = __riscv_vfadd_vf_f32m4(e, 1, vl);
  auto r = __riscv_vfrec7_v_f32m4(d, vl);
  auto t = __riscv_vfnmsub_vv_f32m4(d, r, one, vl);
  r = __riscv_vfmadd_vv_f32m4(r, t, r, vl);
  t = __riscv_vfmul_vv_f32m4(t, t, vl);
  r = __riscv_vfmadd_vv_f32m4(r, t, r, vl);
  auto result = __riscv_vfmul_vv_f32m4_mu(negative, r, r, e, vl);
  result = __riscv_vfmul_vv_f32m4(result, gate, vl);
  return __riscv_vfmul_vv_f32m4(result, __riscv_vfadd_vf_f32m4(up, 0, vl), vl);
}

__attribute__((always_inline)) inline void w13_activate_pair(float* output,
                                                           int tile, int active_rows) {
  constexpr long kColumnPattern = 1L << 24;
  const long gate_tile = kColumnPattern | (static_cast<long>(tile) << 27);
  const long up_tile = gate_tile | (4L << 27);
  for (long col = 0; col < kTile; col += 2) {
    register vfloat32m4_t gate asm("v8");
    register vfloat32m4_t up asm("v16");
    asm volatile(
        PROJECTION_XSFMM_BEGIN
        "sf.vsettnt zero, %[edge], e32, w1\n"
        "sf.vtmv.v.t %[gate], %[gate_tile]\n"
        "sf.vtmv.v.t %[up], %[up_tile]\n"
        "sf.vtmv.v.t v0, %[gate_next]\n"
        "sf.vtmv.v.t v24, %[up_next]\n"
        "vmv2r.v v10, v0\n"
        "vmv2r.v v18, v24\n"
        PROJECTION_XSFMM_END
        : [gate] "=vr"(gate), [up] "=vr"(up)
        : [edge] "r"(kTile), [gate_tile] "r"(gate_tile + col), [up_tile] "r"(up_tile + col),
          [gate_next] "r"(gate_tile + col + 1), [up_next] "r"(up_tile + col + 1)
        : "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v12", "v13", "v14", "v15",
          "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31",
          "vl", "vtype", "memory");
    __riscv_vse32_v_f32m4(output + col * kTile, w13_swiglu(gate, up, 2 * kTile), 2 * kTile);
  }
  if (active_rows < kTile) {
    for (int col = 0; col < kTile; ++col) {
      std::fill_n(output + col * kTile + active_rows, kTile - active_rows, 0.f);
    }
  }
}

__attribute__((always_inline)) inline void accumulate_w13_gate_up(
    const uint16_t* a, const uint16_t* gate, int rows) {
  const auto* up = gate + kWideSliceWords;
  int blocks = kExpertHidden / 8;
  asm volatile(
      PROJECTION_XSFMM_BEGIN
      "sf.vsettnt zero, %[edge], e16alt, w2\n"
      "sf.vsettm zero, %[rows]\nsf.vsettk zero, %[pair]\n"
      "sf.vtzero.t mt0\nsf.vtzero.t mt4\n"
      "1:\n"
      "vl8re16.v v0, (%[a])\naddi %[a], %[a], 1024\n"
      "vl8re16.v v8, (%[gate])\naddi %[gate], %[gate], 1024\n"
      "vl8re16.v v16, (%[up])\naddi %[up], %[up], 1024\n"
      "sf.mm.f.f mt0, v0, v8\nsf.mm.f.f mt4, v0, v16\n"
      "sf.mm.f.f mt0, v1, v9\nsf.mm.f.f mt4, v1, v17\n"
      "sf.mm.f.f mt0, v2, v10\nsf.mm.f.f mt4, v2, v18\n"
      "sf.mm.f.f mt0, v3, v11\nsf.mm.f.f mt4, v3, v19\n"
      "addi %[blocks], %[blocks], -1\nbnez %[blocks], 1b\n"
      PROJECTION_XSFMM_END
      : [a] "+&r"(a), [gate] "+&r"(gate), [up] "+&r"(up), [blocks] "+&r"(blocks)
      : [edge] "r"(kTile), [rows] "r"(rows), [pair] "r"(2)
      : "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7",
        "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15",
        "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23",
        "vl", "vtype", "memory");
}

// Extract only the active rows. The FP32 activation is still evaluated by the
// same SKL sigmoid sequence for every live element.
__attribute__((always_inline)) inline void w13_activate_rows(float* activation, int tile, int rows) {
  const long gate_tile = static_cast<long>(tile) << 27;
  const long up_tile = gate_tile | (4L << 27);
  for (int row = 0; row < rows; ++row) {
    register vfloat32m4_t gate asm("v8");
    register vfloat32m4_t up asm("v16");
    asm volatile(
        PROJECTION_XSFMM_BEGIN
        "sf.vsettnt zero, %[edge], e32, w1\n"
        "sf.vtmv.v.t %[gate], %[gate_row]\n"
        "sf.vtmv.v.t %[up], %[up_row]\n"
        PROJECTION_XSFMM_END
        : [gate] "=vr"(gate), [up] "=vr"(up)
        : [edge] "r"(kTile), [gate_row] "r"(gate_tile + row), [up_row] "r"(up_tile + row)
        : "v12", "v13", "v14", "v15", "v20", "v21", "v22", "v23", "vl", "vtype", "memory");
    __riscv_vse32_v_f32m4(activation + row * kExpertIntermediate,
                          w13_swiglu(gate, up, kTile), kTile);
  }
}

__pacc_kernel__ void w13_swiglu_kernel(const pacc_u* worker, void* argument) {
  auto& message = *static_cast<StagedGemmMessage*>(argument);
  const auto& gemm = message.gemm;
  constexpr int kWeightTile = kExpertHidden * kTile;
  static_assert(kWeightTile == kWideSliceWords);
  static_assert(kWeightTile * sizeof(uint16_t) * kWorkersPerDevice == kDeviceSramBytes);
  const int uid = message.team.rank[worker->uid];
  auto* local = static_cast<uint16_t*>(worker->sram);
  // Keep the corresponding gate and up tiles adjacent in SRAM.
  const int column = (uid / 2) * kTile + (uid % 2) * kExpertIntermediate;
  stage_w13_weights(local + uid * kWeightTile,
                    static_cast<const uint16_t*>(gemm.b) + column * kExpertHidden);
  __atomic_add_fetch(&message.staged, 1, __ATOMIC_ACQ_REL);
  while (__atomic_load_n(&message.staged, __ATOMIC_ACQUIRE) != kWorkersPerDevice) {}

  if (message.compact_activation) {
    // All four harts stage weights. The two computing harts each own
    // an independent gate/up pair and keep only the active token rows.
    if (uid < 2) {
      const auto* input = static_cast<const uint16_t*>(gemm.a);
      accumulate_w13_gate_up(input, local + uid * 2 * kWeightTile, gemm.rows);
      w13_activate_rows(gemm.c + uid * kTile, 0, gemm.rows);
      asm volatile(PROJECTION_XSFMM_BEGIN "sf.vtdiscard\n" PROJECTION_XSFMM_END ::: "memory");
    }
    return;
  }

  // Consume the FP32 accumulator tiles while they are live and write the
  // K-major activation panels read by W2.
  if (uid >= message.team.active) return;
  for (int row = uid * kTile; row < gemm.rows;
       row += message.team.active * kTile) {
    const auto* input = static_cast<const uint16_t*>(gemm.a) + size_t(row) * kExpertHidden;
    auto* output = gemm.c + size_t(row) * kExpertIntermediate;
    const int count = std::min(gemm.rows - row, kTile);
    accumulate_projection_four_columns<true>(input, local);
    w13_activate_pair(output, 0, count);
    w13_activate_pair(output + kTile * kTile, 8, count);
  }
  asm volatile(PROJECTION_XSFMM_BEGIN "sf.vtdiscard\n" PROJECTION_XSFMM_END ::: "memory");
}

// Narrow MoE router projection. Each device owns a row range and keeps
// all 256 weight columns in SRAM. Each row tile reads its activation once.
struct alignas(PACC_DATA_ALIGN) RouterProjectionMessage {
  const uint16_t* input;
  const uint16_t* weight;
  __bf16* output;
  int rows;
  int harts;
  alignas(PACC_DATA_ALIGN) int arrivals;
  int phase;
  PaccMatrixTeam team{};
};

__pacc_kernel__ void router_projection_kernel(const pacc_u* worker, void* argument) {
  auto& msg = *static_cast<RouterProjectionMessage*>(argument);
  const int uid = msg.team.rank[worker->uid];
  auto* local = static_cast<uint16_t*>(worker->sram);
  const int offset = uid * kWideSliceWords;
  const auto* weight = msg.weight + offset;
  for (int i = 0, vl; i < kWideSliceWords; i += vl) {
    vl = __riscv_vsetvl_e16m8(kWideSliceWords - i);
    __riscv_vse16_v_u16m8(local + offset + i,
                         __riscv_vle16_v_u16m8(weight + i, vl), vl);
  }
  w2_workers_barrier(msg);

  if (uid >= msg.harts) return;
  long rounding;
  asm volatile("fsrm %0, zero" : "=r"(rounding) :: "memory");
  constexpr int columns = 4 * kTile;
  for (int row = uid * kTile; row < msg.rows; row += msg.harts * kTile) {
    const auto* input = msg.input + size_t(row) * kWideDepthPanel;
    accumulate_projection_four_columns<true, 1>(input, local);
    auto* out = msg.output + size_t(row) * columns;
    const int count = std::min(msg.rows - row, kTile);
    store_paired_projection(out, columns, count, 0);
    store_paired_projection(out + 2 * kTile, columns, count, 8L << 27);
  }
  asm volatile(PROJECTION_XSFMM_BEGIN "sf.vtdiscard\n" PROJECTION_XSFMM_END
               "fsrm zero, %0" :: "r"(rounding) : "memory");
}

void launch_router_projection(const Devices& devices, const uint16_t* input,
                              const uint16_t* weight, __bf16* output,
                              int rows, int harts) {
  constexpr int columns = 4 * kTile;
  const int tiles = (rows + kTile - 1) / kTile;
  RouterProjectionMessage messages[kDevices] = {};
  unsigned long tickets[kDevices];
  for (int d = 0; d < kDevices; ++d) {
    const int first = tiles * d / kDevices * kTile;
    const int last = std::min(rows, tiles * (d + 1) / kDevices * kTile);
    messages[d] = {input + size_t(first) * kWideDepthPanel,
                   weight,
                   output + size_t(first) * columns,
                   last - first,
                   std::min(harts, devices.teams[d].active),
                   0,
                   0,
                   devices.teams[d]};
    tickets[d] =
        pacc_launch_kernel_nowait(devices.handles[d], router_projection_kernel, &messages[d]);
  }
  for (int d = 0; d < kDevices; ++d) pacc_wait_kernel(devices.handles[d], tickets[d]);
}

unsigned bf16_exponent_bounds(const uint16_t* values, size_t count) {
  unsigned lo = 0x7fff;
  unsigned hi = 0;
  constexpr size_t block = 16384;
#pragma omp parallel for schedule(static) reduction(min:lo) reduction(max:hi)
  for (size_t first = 0; first < count; first += block) {
    const size_t last = std::min(first + block, count);
    auto minimum = __riscv_vmv_v_x_u16m8(0x7fff, 64);
    auto maximum = __riscv_vmv_v_x_u16m8(0, 64);
    for (size_t offset = first; offset < last; offset += 64) {
      const auto x = __riscv_vle16_v_u16m8(values + offset, 64);
      const auto mag = __riscv_vand_vx_u16m8(x, 0x7fff, 64);
      const auto nonzero = __riscv_vmsne_vx_u16m8_b2(mag, 0, 64);
      minimum = __riscv_vminu_vv_u16m8_mu(nonzero, minimum, minimum, mag, 64);
      maximum = __riscv_vmaxu_vv_u16m8(maximum, mag, 64);
    }
    lo = std::min<unsigned>(lo, __riscv_vmv_x_s_u16m1_u16(
        __riscv_vredminu_vs_u16m8_u16m1(minimum, __riscv_vmv_v_x_u16m1(0x7fff, 1), 64)));
    hi = std::max<unsigned>(hi, __riscv_vmv_x_s_u16m1_u16(
        __riscv_vredmaxu_vs_u16m8_u16m1(maximum, __riscv_vmv_v_x_u16m1(0, 1), 64)));
  }
  return (lo >> 7) | ((hi >> 7) << 8);
}

static bool pack_guarded_router_input(const uint16_t* input, uint16_t* output,
                                      int rows, unsigned weight_bounds) {
  constexpr int depth = kWideDepthPanel;
  constexpr int block = kProjectionPackDepth;
  const unsigned wmin = weight_bounds & 255;
  const unsigned wmax = weight_bounds >> 8;
  if (wmax == 255) return false;
  // A normal FP32 product retains all 16 BF16 significand bits.
  // The upper exponent bound covers the sum of all 2048 terms.
  const unsigned emin = wmin == 0 ? 256 : wmin > 141 ? 1 : 142 - wmin;
  const unsigned emax = std::min<unsigned>(254, 368 - wmax);
  const uint16_t lower = emin <= emax ? static_cast<uint16_t>(emin << 7) : 0x8000;
  const uint16_t upper = emin <= emax ? static_cast<uint16_t>((emax + 1) * 128 - 1) : 0x8000;
  unsigned invalid = 0;
#pragma omp parallel for collapse(2) schedule(static) reduction(|:invalid)
  for (int first_row = 0; first_row < rows; first_row += kTile) {
    for (int first_k = 0; first_k < depth; first_k += block) {
      const int count = std::min(rows - first_row, kTile);
      auto* packed = output + size_t(first_row) * depth + first_k * kTile;
      transpose_projection_block<false, depth>(
          input + size_t(first_row) * depth + first_k, packed, count);

      // Check the just-written tile in the producing thread's cache.
      auto bad = __riscv_vmclr_m_b2(64);
      for (int i = 0; i < block * kTile; i += 64) {
        const auto value = __riscv_vle16_v_u16m8(packed + i, 64);
        const auto mag = __riscv_vand_vx_u16m8(value, 0x7fff, 64);
        const auto shifted = __riscv_vsub_vx_u16m8(mag, lower, 64);
        const auto outside = __riscv_vmsgtu_vx_u16m8_b2(shifted, upper - lower, 64);
        const auto nonzero = __riscv_vmsne_vx_u16m8_b2(mag, 0, 64);
        bad = __riscv_vmor_mm_b2(bad, __riscv_vmand_mm_b2(outside, nonzero, 64), 64);
      }
      invalid |= __riscv_vfirst_m_b2(bad, 64) >= 0;
    }
  }
  return invalid == 0;
}

#undef PROJECTION_XSFMM_BEGIN
#undef PROJECTION_XSFMM_END

bool supports_paired_projection(int k, int n) {
  return (k == 2048 && (n == 1024 || n == 9216 || n == 12288)) || (k == 512 && n == 2048);
}

void launch_paired_projection(const Devices& devices, const uint16_t* packed_x,
                              const uint16_t* weight, __bf16* output, int m, int depth, int n) {
  // Weight staging pays for itself once complete row groups can reuse
  // the local copy. The smaller depth needs two column panels per device.
  const bool resident =
      (depth == kWideDepthPanel && n == kDevices * kWideColumnPanel &&
       m > 2 * kTile) ||
      (depth == kExpertIntermediate && n == 2 * kDevices * kWideColumnPanel &&
       m >= kProjectionRowPanel);
  // Main rows of wide projections are integral 256-row panels split two
  // or four ways. Partition the residual across all devices by columns.
  // Splitting that residual by rows can create four partial panels.
  // A nearly full last tile needs no extra panel or barrier.
  constexpr int row_pair = 2 * kProjectionRowPanel;
  const int remainder = m % row_pair;
  const int tail_rows =
      !resident && m >= row_pair && remainder <= row_pair - kTile ? remainder
                                                                  : 0;
  const int main_rows = m - tail_rows;
  const int row_tiles = (main_rows - 1) / kTile + 1;
  int row_parts = 1;
  if (!resident) {
    if (row_tiles % (4 * kWorkersPerDevice) == 0) {
      row_parts = 4;
    } else if (row_tiles % (2 * kWorkersPerDevice) == 0) {
      row_parts = 2;
    }
  }
  const int column_parts = kDevices / row_parts;
  const int columns = n / column_parts;
  const int tail_columns = n / kDevices;
  const auto kernel =
      depth == kExpertIntermediate
          ? (resident ? resident_projection_kernel<kExpertIntermediate, 2>
                      : paired_projection_kernel<kExpertIntermediate>)
          : (resident ? resident_projection_kernel<kWideDepthPanel, 1>
                      : paired_projection_kernel<kWideDepthPanel>);
  PairedProjectionMessage messages[kDevices] = {};
  unsigned long tickets[kDevices];
  for (int d = 0; d < kDevices; ++d) {
    const int panel = d / column_parts;
    const int first = kTile * (panel * row_tiles / row_parts);
    const int end = std::min(main_rows, kTile * ((panel + 1) * row_tiles / row_parts));
    const int col = columns * (d % column_parts);
    auto& msg = messages[d];
    msg.main = {packed_x + size_t(first) * depth,
                weight + size_t(col) * depth,
                output + size_t(first) * n + col, end - first, columns};
    msg.stride = n;
    msg.team = devices.teams[d];
    if (tail_rows) {
      const int tail_col = d * tail_columns;
      msg.tail = {packed_x + size_t(main_rows) * depth,
                  weight + size_t(tail_col) * depth,
                  output + size_t(main_rows) * n + tail_col, tail_rows, tail_columns};
    }
    tickets[d] = pacc_launch_kernel_nowait(devices.handles[d], kernel, &messages[d]);
  }
  for (int d = 0; d < kDevices; ++d) {
    pacc_wait_kernel(devices.handles[d], tickets[d]);
  }
}

struct ExpertGateSubmission {
  StagedGemmMessage messages[kDevices]{};
  unsigned long tickets[kDevices];
};

void submit_expert_w13(const Devices& devices, const uint16_t* packed_x,
                       const uint16_t* weight, float* output, int rows,
                       ExpertGateSubmission& submission, bool fused_swiglu, bool compact = false) {
  constexpr int kColumns = kExpertGate / kDevices;
  static_assert(kColumns == kWorkersPerDevice * kTile);
  static_assert(kExpertGate == 2 * kExpertIntermediate);
  const int columns = fused_swiglu ? kColumns / 2 : kColumns;
  const auto kernel = fused_swiglu ? w13_swiglu_kernel : w13_gemm_kernel;
  for (int d = 0; d < kDevices; ++d) {
    const int col = d * columns;
    auto& message = submission.messages[d];
    message.team = devices.teams[d];
    message.compact_activation = compact;
    message.gemm = {kBf16GemmCommand, kReady, d, rows, kColumns, kExpertHidden,
                    kExpertHidden, kExpertGate, kExpertHidden, packed_x,
                    weight + col * kExpertHidden,
                    output + col * (fused_swiglu && !compact ? kTile : 1)};
    submission.tickets[d] = pacc_launch_kernel_nowait(devices.handles[d], kernel, &message);
  }
}

void wait_expert_w13(const Devices& devices, const ExpertGateSubmission& submission) {
  for (int d = 0; d < kDevices; ++d) {
    pacc_wait_kernel(devices.handles[d], submission.tickets[d]);
  }
}

void launch_buffered_w2(const Devices& devices, const float* packed_x,
                        const __bf16* weight, float* output, int rows,
                        int row_parts, const W2CachedPanelGroup* cached,
                        bool compact = false) {
  const int column_parts = kDevices / row_parts;
  const int columns = kExpertHidden / column_parts;
  const int tiles = (rows + kTile - 1) / kTile;
  const int tiles_per_part = tiles / row_parts;
  // Avoid assigning a full extra row tile to one device group. All devices
  // handle a column slice of that tile while streaming their usual weights.
  const bool shared_tail = row_parts > 1 && tiles % row_parts == 1 &&
      (tiles_per_part == 2 || tiles_per_part == 3);
  const int main_tiles = shared_tail ? tiles - 1 : tiles;
  W2BufferedMessage messages[kDevices] = {};
  unsigned long tickets[kDevices];
  for (int d = 0; d < kDevices; ++d) {
    const int row_group = d / column_parts;
    const int first = row_group * main_tiles / row_parts * kTile;
    const int last = std::min(rows, (row_group + 1) * main_tiles / row_parts * kTile);
    const int col = d % column_parts * columns;
    messages[d].gemm = {kFp32GemmCommand, kReady, d, last - first, columns, kExpertIntermediate,
                        kExpertIntermediate, kExpertHidden, kExpertIntermediate,
                        packed_x + static_cast<size_t>(first) * kExpertIntermediate,
                        weight ? weight + col * kExpertIntermediate : nullptr,
                        output + static_cast<size_t>(first) * kExpertHidden + col};
    messages[d].cached_weights = cached ? cached + col / kW2CacheGroupColumns : nullptr;
    messages[d].team = devices.teams[d];
    messages[d].compact_activation = compact;
    if (shared_tail) {
      const int tail_row = main_tiles * kTile;
      const int tail_col = row_group * (kExpertHidden / kDevices);
      messages[d].tail = {
          packed_x + static_cast<size_t>(tail_row) * kExpertIntermediate,
          output + static_cast<size_t>(tail_row) * kExpertHidden + col + tail_col,
          rows - tail_row, tail_col};
    }
    tickets[d] = pacc_launch_kernel_nowait(devices.handles[d], fp32_w2_buffered_kernel,
                                           &messages[d]);
  }
  for (int d = 0; d < kDevices; ++d) {
    pacc_wait_kernel(devices.handles[d], tickets[d]);
  }
}

void launch_vendor_w2(const Devices& devices, const float* packed_x,
                      const __bf16* weight, float* output, int rows,
                      const W2CachedPanelGroup* cached) {
  constexpr int kColumns = kExpertHidden / kDevices;
  unsigned long tickets[kDevices];
  const int row_tiles = (rows + kTile - 1) / kTile;
  // Split rows when each device receives a whole group of four row tiles.
  // This lets the device keep the activation panel while streaming more columns.
  const int row_parts = row_tiles % 16 == 0 ? 4 : row_tiles == 8 ? 2 : 1;
  const bool fixed_a = row_tiles == 4 || row_parts > 1;
  if (fixed_a || rows >= 512) {
    W2PipelineMessage messages[kDevices] = {};
    for (int d = 0; d < kDevices; ++d) {
      const int col_parts = kDevices / row_parts;
      const int columns = kExpertHidden / col_parts;
      const int row_group = d / col_parts;
      const int first = row_group * row_tiles / row_parts * kTile;
      const int last = std::min(rows, (row_group + 1) * row_tiles / row_parts * kTile);
      const int col = d % col_parts * columns;
      messages[d].gemm = {kFp32GemmCommand, kReady, d, last - first, columns, kExpertIntermediate,
                          kExpertIntermediate, kExpertHidden, kExpertIntermediate,
                          packed_x + static_cast<size_t>(first) * kExpertIntermediate,
                          weight ? weight + col * kExpertIntermediate : nullptr,
                          output + static_cast<size_t>(first) * kExpertHidden + col};
      messages[d].team = devices.teams[d];
      messages[d].activation_resident = fixed_a;
      messages[d].cached_weights = cached ? cached + col / kW2CacheGroupColumns : nullptr;
      tickets[d] = pacc_launch_kernel_nowait(devices.handles[d], fp32_w2_pipeline_kernel, &messages[d]);
    }
    for (int d = 0; d < kDevices; ++d) {
      pacc_wait_kernel(devices.handles[d], tickets[d]);
    }
    return;
  }
  // The SDK kernel assumes all four harts run matrix instructions.
  // Use the two-compute-hart implementation for this narrow tail too.
  if (devices.full_count != kDevices) {
    launch_buffered_w2(devices, packed_x, weight, output, rows, 1, cached);
    return;
  }
  StagedGemmMessage messages[kDevices] = {};
  for (int d = 0; d < kDevices; ++d) {
    const int col = d * kColumns;
    messages[d].gemm = {kFp32GemmCommand, kReady, d, rows, kColumns, kExpertIntermediate,
                        kExpertIntermediate, kExpertHidden, kExpertIntermediate,
                        packed_x, weight ? weight + col * kExpertIntermediate : nullptr,
                        output + col};
    messages[d].cached_weights = cached ? cached + col / kW2CacheGroupColumns : nullptr;
    tickets[d] = pacc_launch_kernel_nowait(devices.handles[d], fp32_w2_kernel, &messages[d]);
  }
  for (int d = 0; d < kDevices; ++d) {
    pacc_wait_kernel(devices.handles[d], tickets[d]);
  }
}

void launch_w2(const Devices& devices, const float* packed_x,
               const __bf16* weight, float* output, int rows,
               const W2CachedPanelGroup* cached, bool compact = false) {
  constexpr int kRowsInFourPanels = kW2FixedPanel * kDevices;
  constexpr int kRowsInTwoPanels = 2 * kW2FixedPanel;
  if (rows > kRowsInFourPanels && rows <= kRowsInFourPanels + kRowsInTwoPanels) {
    // Keep the full activation panels on four devices and give the tail its
    // own column split. The tail can then reuse the narrow row kernel.
    launch_buffered_w2(devices, packed_x, weight, output, kRowsInFourPanels, kDevices, cached);
    launch_w2(devices, packed_x + kRowsInFourPanels * kExpertIntermediate,
              weight, output + kRowsInFourPanels * kExpertHidden,
              rows - kRowsInFourPanels, cached);
  } else if ((rows <= 2 * kTile || rows > 2 * kTile + kTile / 2)
             && rows <= 2 * kRowsInFourPanels) {
    const int row_parts = rows <= 3 * kTile ? 1 : rows <= kRowsInTwoPanels ? 2 : kDevices;
    launch_buffered_w2(devices, packed_x, weight, output, rows, row_parts, cached, compact);
  } else {
    launch_vendor_w2(devices, packed_x, weight, output, rows, cached);
  }
}

bool reserve_expert_workspace(ExpertWorkspace& workspace, size_t rows) {
  if (workspace.expert_weight == nullptr) {
    workspace.expert_weight =
        static_cast<uint16_t*>(allocate_expert_scratch(kW2WeightBytes));
    if (workspace.expert_weight == nullptr) return false;
  }
  if (rows <= workspace.workspace_rows) return true;
  // Round capacity only. Logical rows and the number of device tiles do
  // not change. Each slot can then reuse whole pages for 128-512 rows.
  constexpr size_t kRowsPerPage =
      kExpertPageBytes / (kExpertHidden * sizeof(uint16_t));
  static_assert(kRowsPerPage % kTile == 0);
  const size_t padded =
      ((rows + kRowsPerPage - 1) / kRowsPerPage) * kRowsPerPage;
  const size_t bytes = padded * kExpertHidden * sizeof(uint16_t);
  const size_t output_bytes = padded * kExpertHidden * sizeof(float);
  auto* packed = static_cast<uint16_t*>(allocate_expert_scratch(bytes));
  auto* output = static_cast<float*>(allocate_expert_scratch(output_bytes));
  if (packed == nullptr || output == nullptr) {
    std::free(packed);
    std::free(output);
    return false;
  }
  std::memset(output, 0, output_bytes);
  std::free(workspace.expert_input);
  std::free(workspace.expert_output);
  workspace.expert_input = packed;
  workspace.expert_output = output;
  workspace.workspace_rows = padded;
  return true;
}

namespace exact_w13 {

constexpr int kSteps = 64;
constexpr int kGroups = 8;
constexpr int kPanel = 4 * kSteps * kTile;

static inline void group_lanes(int group, int (&lanes)[4]) {
  const int lane = group / 2 + group % 2 * 8;
  lanes[0] = lane;
  lanes[1] = lane + 16;
  lanes[2] = lane + 4;
  lanes[3] = lane + 20;
}

}  // namespace exact_w13

void pack_routed_w13_tile(const uint16_t* input, const int64_t* routes, int count,
                          uint16_t* tile) {
  constexpr int kDepthBlock = 128;
  static_assert(kExpertHidden % kDepthBlock == 0);
  uint64_t offsets[kTile];
  for (int row = 0; row < count; ++row) {
    offsets[row] = (routes[row] / kExpertTopk) * kExpertHidden * sizeof(uint16_t);
  }
  // Gather the routed rows directly into the paired layout used by X390.
  for (int depth = 0; depth < kExpertHidden; depth += kDepthBlock) {
    for (int row = 0, vl; row < count; row += vl) {
      vl = __riscv_vsetvl_e16m1(count - row);
      const auto indices = __riscv_vle64_v_u64m4(offsets + row, vl);
      auto* dst = tile + depth * kTile + row;
      const auto* src = input + depth;
      for (int col = 0; col < kDepthBlock; col += 8) {
        const auto values = __riscv_vluxseg8ei64_v_u16m1x8(src + col, indices, vl);
        store_projection_input_columns<true>(dst + col * kTile, values, vl);
      }
    }
  }
}

template <bool matrix_groups = false, bool defer = false, bool inline_pack = false>
void pack_expert_input(const uint16_t* input, const int64_t* routes,
                       int rows, uint16_t* packed) {
  const auto pack_rows = [=](int first) {
    const int count = std::min(rows - first, kTile);
    auto* tile = packed + first * kExpertHidden;
    if (count < kTile) std::fill_n(tile, kTile * kExpertHidden, uint16_t{0});
    if constexpr (matrix_groups) {
      alignas(PACC_DATA_ALIGN) uint16_t gathered[kTile * kExpertHidden];
      for (int row = 0; row < count; ++row) {
        const auto* src = input + (routes[first + row] / kExpertTopk) * kExpertHidden;
        std::copy_n(src, kExpertHidden, gathered + row * kExpertHidden);
      }
      for (int group = 0; group < exact_w13::kGroups; ++group) {
        int lanes[4];
        exact_w13::group_lanes(group, lanes);
        auto* panel = tile + group * exact_w13::kPanel;
        for (int lane = 0; lane < 4; ++lane) {
          __pacc_transpose_e16_zve32x(count, exact_w13::kSteps,
              gathered + lanes[lane] * exact_w13::kSteps, kExpertHidden,
              panel + lane * kTile, 4 * kTile);
        }
      }
    } else {
      pack_routed_w13_tile(input, routes + first, count, tile);
    }
  };
  if constexpr (inline_pack) {
    for (int first = 0; first < rows; first += kTile) pack_rows(first);
  } else if constexpr (defer) {
    // The caller joins these tasks before submitting the prepared input.
#pragma omp taskloop nogroup grainsize(1) priority(1)
    for (int first = 0; first < rows; first += kTile) pack_rows(first);
  } else if (omp_in_parallel()) {
#pragma omp taskloop grainsize(1)
    for (int first = 0; first < rows; first += kTile) pack_rows(first);
  } else {
#pragma omp parallel for schedule(static)
    for (int first = 0; first < rows; first += kTile) pack_rows(first);
  }
}

namespace exact_w13 {

constexpr int kInputTile = kExpertHidden * kTile;
constexpr int kWeightOffset = 2 * kInputTile;
constexpr int kPartialOffset = kWeightOffset + 2 * kPanel;
constexpr int kPartial = kTile * kTile;
constexpr int kDumpOffset = kPartialOffset + 4 * kPartial * sizeof(float) / sizeof(uint16_t);
constexpr int kDumpWords = 4 * kPartial * sizeof(float) / sizeof(uint16_t);
constexpr int kWeightCacheOffset = kDumpOffset + 4 * kDumpWords;
constexpr int kCachedWeightPanels = 4;
constexpr int kDeviceColumns = kExpertGate / kDevices;
constexpr int kColumnTiles = kDeviceColumns / kTile;
constexpr int kPanelsPerPair = kColumnTiles * kGroups;
static_assert((kWeightCacheOffset + kCachedWeightPanels * kPanel) * sizeof(uint16_t) <=
              kDeviceSramBytes);

struct alignas(PACC_DATA_ALIGN) Job {
  const uint16_t* input;
  const uint16_t* weight;
  float* output;
  const int64_t* routes;
  int rows;
  int ready[2];
  int consumed[2];
  int dump_ready[2][2];
  int dump_consumed[2][2];
  int input_ready;
  PaccMatrixTeam team{};
};

static inline uint16_t* weight_panel(uint16_t* sram, int panel) {
  const int within_pair = panel % kPanelsPerPair;
  return within_pair < kCachedWeightPanels
      ? sram + kWeightCacheOffset + within_pair * kPanel
      : sram + kWeightOffset + (panel % 2) * kPanel;
}

static inline float* dump_panel(uint16_t* sram, int slot, int hart) {
  return reinterpret_cast<float*>(sram + kDumpOffset + (2 * hart + slot) * kDumpWords);
}

static inline void copy_panel(const uint16_t* src, uint16_t* dest, int words) {
  for (int i = 0, vl; i < words; i += vl) {
    vl = __riscv_vsetvl_e16m8(words - i);
    __riscv_vse16_v_u16m8(dest + i, __riscv_vle16_v_u16m8(src + i, vl), vl);
  }
}

static inline void load_weight_panel(const uint16_t* weight, int panel, int half,
                                     uint16_t* dest) {
  constexpr int kCpuTile = 16;
  constexpr int kStripes = kTile / kCpuTile;
  constexpr int kHalfSteps = kSteps / 2;
  const int first_step = half * kHalfSteps;
  const int col_tile = panel / kGroups;
  int lanes[4];
  group_lanes(panel % kGroups, lanes);
  for (int stripe = 0; stripe < kStripes; ++stripe) {
    const auto* src = weight + (col_tile * kStripes + stripe) * kExpertHidden * kCpuTile;
    for (int lane = 0; lane < 4; ++lane) {
      const auto* in = src + (lanes[lane] * kSteps + first_step) * kCpuTile;
      auto* out = dest + (first_step * 4 + lane) * kTile + stripe * kCpuTile;
      // Copy each 16-column stripe directly into the SRAM panel's K-step order.
      const auto values = __riscv_vlseg4e64_v_u64m2x4(
          reinterpret_cast<const uint64_t*>(in), kHalfSteps);
      __riscv_vssseg4e64_v_u64m2x4(reinterpret_cast<uint64_t*>(out),
                                   4 * kTile * sizeof(uint16_t), values, kHalfSteps);
    }
  }
}

static inline void store_tiles(float* dump, long rows) {
  for (long row = 0; row < rows; ++row) {
    float* dest = dump + row * 4 * kTile;
    asm volatile(".option push\n.option arch,+xsfmm64t\n"
                 "sf.vste32 %[t0], (%[a])\nsf.vste32 %[t4], (%[b])\n"
                 "sf.vste32 %[t8], (%[c])\nsf.vste32 %[t12], (%[d])\n.option pop\n"
                 :: [t0] "r"(row), [t4] "r"((4L << 27) + row),
                    [t8] "r"((8L << 27) + row), [t12] "r"((12L << 27) + row),
                    [a] "r"(dest), [b] "r"(dest + kTile),
                    [c] "r"(dest + 2 * kTile), [d] "r"(dest + 3 * kTile)
                 : "memory");
  }
}

enum class Epilogue { first_half, first_pair, middle_pair, last_pair };

template <Epilogue stage>
static inline void reduce_rows(const Job& job, int first_row, int first_col, long rows,
                               const float* dump, float* left, float* total) {
  for (long row = 0; row < rows; ++row) {
    // Load the four tile rows into v0:v1, v2:v3, v4:v5, and v6:v7.
    asm volatile("vl8re32.v v0, (%0)\n"
                 "vfadd.vv v0, v0, v2\nvfadd.vv v4, v4, v6\nvfadd.vv v0, v0, v4\n"
                 :: "r"(dump + row * 4 * kTile)
                 : "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "memory");
    if constexpr (stage == Epilogue::first_half) {
      asm volatile("vse32.v v0, (%0)" :: "r"(left + row * kTile) : "memory");
    } else {
      asm volatile("vle32.v v8, (%0)\nvfadd.vv v0, v8, v0"
                   :: "r"(left + row * kTile) : "v0", "v1", "v8", "v9", "memory");
      if constexpr (stage != Epilogue::first_pair) {
        asm volatile("vle32.v v8, (%0)\nvfadd.vv v0, v8, v0"
                     :: "r"(total + row * kTile) : "v0", "v1", "v8", "v9", "memory");
      }
      if constexpr (stage == Epilogue::last_pair) {
        float* out = job.output + job.routes[first_row + row] * kExpertGate + first_col;
        asm volatile("fmv.w.x ft0, zero\nvfadd.vf v0, v0, ft0\nvse32.v v0, (%0)"
                     :: "r"(out) : "v0", "v1", "ft0", "memory");
      } else {
        asm volatile("vse32.v v0, (%0)" :: "r"(total + row * kTile) : "memory");
      }
    }
  }
}

static inline void finish_panel(Job& job, uint16_t* sram, int panel, int half) {
  const int slot = panel % 2, turn = panel / 2;
  while (__atomic_load_n(&job.dump_ready[half][slot], __ATOMIC_ACQUIRE) != turn + 1) {}
  const int first_row = (2 * (panel / kPanelsPerPair) + half) * kTile;
  const int rows = std::clamp(job.rows - first_row, 0, kTile);
  if (rows != 0) {
    const int first_col = ((panel / kGroups) % kColumnTiles) * kTile;
    const int group = panel % kGroups;
    auto* left = reinterpret_cast<float*>(sram + kPartialOffset) + half * 2 * kPartial;
    auto* total = left + kPartial;
    const auto* dump = dump_panel(sram, slot, half);
    asm volatile("vsetvli zero, %0, e32, m2, ta, ma" :: "r"(long{kTile}) : "vl", "vtype", "memory");
    if ((group & 1) == 0) {
      reduce_rows<Epilogue::first_half>(job, first_row, first_col, rows, dump, left, total);
    } else if (group == 1) {
      reduce_rows<Epilogue::first_pair>(job, first_row, first_col, rows, dump, left, total);
    } else if (group < kGroups - 1) {
      reduce_rows<Epilogue::middle_pair>(job, first_row, first_col, rows, dump, left, total);
    } else {
      reduce_rows<Epilogue::last_pair>(job, first_row, first_col, rows, dump, left, total);
    }
  }
  __atomic_store_n(&job.dump_consumed[half][slot], turn + 1, __ATOMIC_RELEASE);
}

__pacc_kernel__ void project(const pacc_u* worker, void* argument) {
  auto& job = *static_cast<Job*>(argument);
  auto* sram = static_cast<uint16_t*>(worker->sram);
  const int hart = job.team.rank[worker->uid];
  const int tiles = ((job.rows + 2 * kTile - 1) / (2 * kTile)) * kColumnTiles;
  unsigned long rounding;
  asm volatile("fsrmi %0, 0" : "=r"(rounding) :: "memory");
  const bool single_tile = job.rows <= kTile;
  if (single_tile && hart == 1) {
    // The second matrix hart can feed activations and reduce the first
    // hart's results when the expert has only one row tile.
    for (int panel = 0; panel < kPanelsPerPair; ++panel) {
      if (panel < kGroups) {
        const int offset = panel * kPanel;
        copy_panel(job.input + offset, sram + offset, kPanel);
        __atomic_store_n(&job.input_ready, panel + 1, __ATOMIC_RELEASE);
      }
      if (panel >= 2) finish_panel(job, sram, panel - 2, 0);
    }
    finish_panel(job, sram, kPanelsPerPair - 2, 0);
    finish_panel(job, sram, kPanelsPerPair - 1, 0);
    asm volatile("fsrm zero, %0" :: "r"(rounding) : "memory");
    return;
  }
  if (hart >= 2) {
    const int half = hart - 2;
    for (int panel = 0; panel < tiles * kGroups; ++panel) {
      const int slot = panel % 2, turn = panel / 2;
      const int readers = single_tile ? 1 : 2;
      while (__atomic_load_n(&job.consumed[slot], __ATOMIC_ACQUIRE) != readers * turn) {}
      const int within_pair = panel % kPanelsPerPair;
      const int row_tile = 2 * (panel / kPanelsPerPair) + half;
      if (!single_tile && within_pair < kGroups && row_tile * kTile < job.rows) {
        const int offset = within_pair * kPanel;
        copy_panel(job.input + row_tile * kInputTile + offset,
                   sram + half * kInputTile + offset, kPanel);
      }
      if (within_pair >= kCachedWeightPanels || panel == within_pair) {
        load_weight_panel(job.weight, within_pair, half, weight_panel(sram, panel));
      }
      __atomic_add_fetch(&job.ready[slot], 1, __ATOMIC_ACQ_REL);
      // Fill the weight slot before consuming the matching dump slot.
      // The matrix hart marks the weights consumed before waiting for that dump slot.
      if (!single_tile && panel >= 2) finish_panel(job, sram, panel - 2, half);
    }
    if (!single_tile) {
      finish_panel(job, sram, tiles * kGroups - 2, half);
      finish_panel(job, sram, tiles * kGroups - 1, half);
    }
    asm volatile("fsrm zero, %0" :: "r"(rounding) : "memory");
    return;
  }

  for (int tile = 0; tile < tiles; ++tile) {
    const int first_row = (2 * (tile / kColumnTiles) + hart) * kTile;
    const int rows = std::clamp(job.rows - first_row, 0, kTile);
    for (int group = 0; group < kGroups; ++group) {
      const int panel = tile * kGroups + group;
      const int slot = panel % 2, turn = panel / 2;
      while (__atomic_load_n(&job.ready[slot], __ATOMIC_ACQUIRE) != 2 * (turn + 1)) {}
      if (rows == 0) {
        __atomic_add_fetch(&job.consumed[slot], 1, __ATOMIC_ACQ_REL);
        // The empty half of a row pair still advances both rings.
        while (__atomic_load_n(&job.dump_consumed[hart][slot], __ATOMIC_ACQUIRE) != turn) {}
        __atomic_store_n(&job.dump_ready[hart][slot], turn + 1, __ATOMIC_RELEASE);
        continue;
      }
      if (single_tile && tile == 0) {
        while (__atomic_load_n(&job.input_ready, __ATOMIC_ACQUIRE) <= group) {}
      }
      const uint16_t* a = sram + hart * kInputTile + group * kPanel;
      const uint16_t* b = weight_panel(sram, panel);
      long remaining = kSteps;
      // A separate matrix accumulator for each of the four CPU K lanes.
      asm volatile(
          ".option push\n.option arch,+xsfmm64t,+xsfmm32a16f\n"
          "sf.vsettnt zero, %[width], e16alt, w2\n"
          "sf.vsettm zero, %[rows]\nsf.vsettk zero, %[one]\n"
          "sf.vtzero.t mt0\nsf.vtzero.t mt4\nsf.vtzero.t mt8\nsf.vtzero.t mt12\n"
          "1:\n"
          "vl4re16.v v0, (%[a])\nvl4re16.v v8, (%[b])\n"
          "sf.mm.f.f mt0, v0, v8\nsf.mm.f.f mt4, v1, v9\n"
          "sf.mm.f.f mt8, v2, v10\nsf.mm.f.f mt12, v3, v11\n"
          "addi %[a], %[a], 512\naddi %[b], %[b], 512\n"
          "addi %[steps], %[steps], -1\nbnez %[steps], 1b\n"
          ".option pop\n"
          : [a] "+&r"(a), [b] "+&r"(b), [steps] "+&r"(remaining)
          : [width] "r"(long{kTile}), [rows] "r"(long{rows}), [one] "r"(1L)
          : "v0", "v1", "v2", "v3", "v8", "v9", "v10", "v11", "vl", "vtype", "memory");
      __atomic_add_fetch(&job.consumed[slot], 1, __ATOMIC_ACQ_REL);
      asm volatile(".option push\n.option arch,+xsfmm64t\n"
                   "sf.vsettnt zero, %[width], e32, w1\n.option pop\n"
                   :: [width] "r"(long{kTile}) : "vl", "vtype", "memory");
      while (__atomic_load_n(&job.dump_consumed[hart][slot], __ATOMIC_ACQUIRE) != turn) {}
      store_tiles(dump_panel(sram, slot, hart), rows);
      __atomic_store_n(&job.dump_ready[hart][slot], turn + 1, __ATOMIC_RELEASE);
    }
  }
  asm volatile(".option push\n.option arch,+xsfmm64t\nsf.vtdiscard\n.option pop\n"
               "fsrm zero, %0" :: "r"(rounding) : "memory");
}

long run(Devices& devices, const rvv_pacc_expert_batch& batch, const uint8_t* eligible,
         rvv_pacc_w13_ready_fn ready, void* context) {
  struct Expert {
    long group;
    int rows;
    const int64_t* routes;
  };
  const auto find = [&](long first, ExactW13Workspace& workspace) {
    for (long group = first; group < batch.groups; ++group) {
      if (!eligible[group]) continue;
      const long start = batch.offsets[group];
      const int rows = static_cast<int>(batch.offsets[group + 1] - start);
      if (workspace.reserve(rows)) return Expert{group, rows, batch.order + start};
    }
    return Expert{batch.groups, 0, nullptr};
  };
  const auto enqueue_input = [&](const Expert& expert, ExactW13Workspace& workspace) {
    pack_expert_input<true, true>(batch.packed_x, expert.routes, expert.rows, workspace.input);
  };
  int slot = 0;
  auto expert = find(0, devices.w13_slots[slot]);
  long done = 0;
  if (expert.group == batch.groups) return done;
#pragma omp taskgroup
  enqueue_input(expert, devices.w13_slots[slot]);
  while (expert.group < batch.groups) {
    const auto& workspace = devices.w13_slots[slot];
    const int id = batch.ids[expert.routes[0]];
    const auto* weight = batch.packed_w13 + size_t(id) * kExpertGate * kExpertHidden;
    const int next_slot = 1 - slot;
    auto next = find(expert.group + 1, devices.w13_slots[next_slot]);
#pragma omp taskgroup
    {
      Job jobs[kDevices];
      unsigned long tickets[kDevices];
      for (int d = 0; d < kDevices; ++d) {
        jobs[d] = {workspace.input,
                   weight + d * kDeviceColumns * kExpertHidden,
                   batch.gate_up + d * kDeviceColumns,
                   expert.routes,
                   expert.rows,
                   {},
                   {},
                   {},
                   {},
                   0,
                   devices.teams[d]};
        tickets[d] = pacc_launch_kernel_nowait(devices.handles[d], project, &jobs[d]);
      }
      if (next.group < batch.groups) {
        if (next.rows < RVV_PACC_MIN_EXPERT_ROWS) {
          // Pack at most two row tiles while the current expert is on the
          // device. Queuing them can delay the next launch behind CPU W2 work.
          pack_expert_input<true, false, true>(
              batch.packed_x, next.routes, next.rows, devices.w13_slots[next_slot].input);
        } else {
          enqueue_input(next, devices.w13_slots[next_slot]);
        }
      }
      for (int d = 0; d < kDevices; ++d) pacc_wait_kernel(devices.handles[d], tickets[d]);
    }
    batch.selected[expert.group] = RVV_PACC_EXPERT_W13;
    ready(context, expert.group);
    ++done;
    expert = next;
    slot = next_slot;
  }
  return done;
}

}  // namespace exact_w13

void pack_w2_weight_panel(const rvv_codec_matrix* matrix, int first_tile,
                          __bf16* output) {
  constexpr int kCpuTile = 16;
  constexpr int kTilesPerPanel = kTile / kCpuTile;
  constexpr int kLanes = 2 * kCpuTile;
  constexpr int kSteps = kExpertIntermediate / kLanes;
  constexpr int kStride = kLanes * kTile;
  constexpr int kBlockRows = RVV_CODEC_BLOCK / kCpuTile;
  static_assert(kBlockRows == 4 && kSteps % kBlockRows == 0);
  PackedRow tiles[kTilesPerPanel];
  for (int col = 0; col < kTilesPerPanel; ++col) {
    tiles[col] = rvv_codec_row(matrix, first_tile + col, kCpuTile * kExpertIntermediate);
  }
  for (int block = 0; block < kExpertIntermediate / kBlockRows; ++block) {
    // The four K indices in a codec block stay within one group of kSteps.
    // Finish the cache lines for these four K rows before advancing the sources.
    const int encoded_k = block * kBlockRows;
    const int original_k = encoded_k / kSteps + (encoded_k % kSteps) * kLanes;
    for (int col = 0; col < kTilesPerPanel; ++col) {
      auto& source = tiles[col].payload;
      auto* target = output + original_k * kTile + col * kCpuTile;
      const uint8_t base = tiles[col].headers[block];
      if (base == RVV_CODEC_RAW) {
        const auto* raw = reinterpret_cast<const __bf16*>(source);
        for (int row = 0; row < kBlockRows; ++row) {
          __riscv_vse16_v_bf16m2(target + row * kStride,
              __riscv_vle16_v_bf16m2(raw + row * kCpuTile, kCpuTile), kCpuTile);
        }
        source += RVV_CODEC_RAW_BYTES;
        continue;
      }
      const auto code = __riscv_vle8_v_u8m2(source + 64, 32);
      const auto first = expand32(source, __riscv_vand_vx_u8m2(code, 15, 32), base);
      const auto second = expand32(source + 32, __riscv_vsrl_vx_u8m2(code, 4, 32), base);
      __riscv_vse16_v_bf16m2(target,
          __riscv_vget_v_bf16m4_bf16m2(first, 0), kCpuTile);
      __riscv_vse16_v_bf16m2(target + kStride,
          __riscv_vget_v_bf16m4_bf16m2(first, 1), kCpuTile);
      __riscv_vse16_v_bf16m2(target + 2 * kStride,
          __riscv_vget_v_bf16m4_bf16m2(second, 0), kCpuTile);
      __riscv_vse16_v_bf16m2(target + 3 * kStride,
          __riscv_vget_v_bf16m4_bf16m2(second, 1), kCpuTile);
      source += RVV_CODEC_PACKED_BYTES;
    }
  }
}

static inline vuint8m4_t w2_exponent_code(vuint8m4_t high, uint8_t base, size_t vl) {
  const auto delta = __riscv_vsub_vx_u8m4(__riscv_vand_vx_u8m4(high, 127, vl), base, vl);
  return __riscv_vor_vv_u8m4(__riscv_vsll_vx_u8m4(delta, 1, vl),
                             __riscv_vsrl_vx_u8m4(high, 7, vl), vl);
}

static inline __attribute__((always_inline)) bool encode_w2_cached_panel(
    uint8_t (&bases)[kW2CodecBlocks], uint8_t*& dst, const uint8_t* end,
    const __bf16* weight) {
  constexpr size_t half = kW2CodecHalf;
  const size_t lanes = __riscv_vsetvl_e16m8(64);
  const auto seed_min = __riscv_vmv_v_x_u16m1(0x7f00, 1);
  const auto seed_max = __riscv_vmv_v_x_u16m1(0, 1);
  for (uint8_t& base : bases) {
    auto minimum = __riscv_vmv_v_x_u16m8(0x7f00, lanes);
    auto maximum = __riscv_vmv_v_x_u16m8(0, lanes);
    for (size_t i = 0; i < kW2CodecBlock; i += lanes) {
      const auto bits = __riscv_vreinterpret_v_bf16m8_u16m8(
          __riscv_vle16_v_bf16m8(weight + i, lanes));
      const auto exponent = __riscv_vand_vx_u16m8(bits, 0x7f00, lanes);
      minimum = __riscv_vminu_vv_u16m8(minimum, exponent, lanes);
      maximum = __riscv_vmaxu_vv_u16m8(maximum, exponent, lanes);
    }
    const uint8_t lo = __riscv_vmv_x_s_u16m1_u16(
        __riscv_vredminu_vs_u16m8_u16m1(minimum, seed_min, lanes)) >> 8;
    const uint8_t hi = __riscv_vmv_x_s_u16m1_u16(
        __riscv_vredmaxu_vs_u16m8_u16m1(maximum, seed_max, lanes)) >> 8;
    const bool raw = hi - lo > 7;
    const size_t bytes = raw ? kW2CodecBlock * sizeof(__bf16) : kW2CodecBlock + half;
    if (static_cast<size_t>(end - dst) < bytes) return false;
    base = raw ? RVV_CODEC_RAW : lo;
    if (raw) {
      memcpy(dst, weight, bytes);
    } else {
      for (size_t i = 0; i < half; i += lanes) {
        const auto first = __riscv_vreinterpret_v_bf16m8_u16m8(
            __riscv_vle16_v_bf16m8(weight + i, lanes));
        __riscv_vse8_v_u8m4(dst + i, __riscv_vnsrl_wx_u8m4(first, 0, lanes), lanes);
        const auto lo_code = w2_exponent_code(__riscv_vnsrl_wx_u8m4(first, 8, lanes), lo, lanes);
        const auto second = __riscv_vreinterpret_v_bf16m8_u16m8(
            __riscv_vle16_v_bf16m8(weight + i + half, lanes));
        __riscv_vse8_v_u8m4(dst + i + half, __riscv_vnsrl_wx_u8m4(second, 0, lanes), lanes);
        const auto hi_code = w2_exponent_code(__riscv_vnsrl_wx_u8m4(second, 8, lanes), lo, lanes);
        const auto codes = __riscv_vor_vv_u8m4(lo_code, __riscv_vsll_vx_u8m4(hi_code, 4, lanes), lanes);
        __riscv_vse8_v_u8m4(dst + kW2CodecBlock + i, codes, lanes);
      }
    }
    weight += kW2CodecBlock;
    dst += bytes;
  }
  return true;
}

bool encode_w2_cached_group(W2CachedPanelGroup& group, const __bf16* weights) {
  auto* dst = group.payload;
  const auto* end = dst + sizeof(group.payload);
  for (int panel = 0; panel < kW2CacheGroupPanels; ++panel) {
    group.header.offsets[panel] = (dst - group.payload) / kW2CodecHalf;
    if (!encode_w2_cached_panel(group.header.bases[panel], dst, end,
                                weights + panel * kW2TileElements)) {
      return false;
    }
  }
  return true;
}

void pack_expert_w2(const rvv_codec_matrix* down, int expert, const float* gate,
                    int rows, float* input, __bf16* weight,
                    void (*swiglu)(float*, const float*)) {
  constexpr int kCpuTile = 16;
  constexpr int kElements = kCpuTile * kExpertIntermediate;
  constexpr int kColumns = kExpertHidden / kCpuTile;
  constexpr int kCpuTilesPerPaccTile = kTile / kCpuTile;
  constexpr int kLanes = 2 * kCpuTile;
  constexpr int kSteps = kExpertIntermediate / kLanes;
  // The panel path uses register-group splits at the 16-element boundaries.
  const bool direct = __riscv_vsetvlmax_e16m2() == kCpuTile;
  const auto pack_panel = [=](int panel) {
    pack_w2_weight_panel(down, expert * kColumns + panel * kCpuTilesPerPaccTile,
                         weight + panel * kTile * kExpertIntermediate);
  };
  const auto pack_column = [=](int index) {
    alignas(64) __bf16 decoded[kElements];
    unpack_tile(down, expert * kColumns + index, kElements, decoded, false);
    auto* target = weight + (index / kCpuTilesPerPaccTile) * kTile * kExpertIntermediate
                          + (index % kCpuTilesPerPaccTile) * kCpuTile;
    const size_t vl = __riscv_vsetvl_e16m2(kCpuTile);
    for (int k = 0; k < kExpertIntermediate; ++k) {
      // Restore the original K order to match the contiguous SwiGLU output.
      const int original_k = k / kSteps + (k % kSteps) * kLanes;
      __riscv_vse16_v_bf16m2(target + original_k * kTile,
          __riscv_vle16_v_bf16m2(decoded + k * kCpuTile, vl), vl);
    }
  };
  // One 64-row task would leave only two workers doing scalar expf at
  // 128 rows. Each sub-tile owns a cache line in every transposed row.
  constexpr int kActRows = 16;
  static_assert(kTile % kActRows == 0);
  const auto pack_rows = [=](int first) {
    alignas(64) float activated[kActRows * kExpertIntermediate];
    const int count = std::min(rows - first, kActRows);
    for (int i = 0; i < count; ++i) {
      swiglu(activated + i * kExpertIntermediate, gate + (first + i) * kExpertGate);
    }
    const int within = first % kTile;
    auto* packed = input + (first - within) * kExpertIntermediate + within;
    // Only the final task owns the padding. Clearing the whole tile here
    // would race with other tasks transposing into the same tile.
    if (first + count == rows && within + count < kTile) {
      for (int j = 0; j < kExpertIntermediate; ++j)
        std::fill_n(packed + j * kTile + count, kTile - within - count, 0.0f);
    }
    __pacc_transpose_e32_zve32x(count, kExpertIntermediate,
        reinterpret_cast<const uint32_t*>(activated), kExpertIntermediate,
        reinterpret_cast<uint32_t*>(packed), kTile);
  };
  const bool in_team = omp_in_parallel();
  if (in_team && direct) {
    // Queue activation tiles with the weight tasks so both inputs can be
    // prepared as soon as workers are available.
    constexpr int kPanelsPerTask = 4;
    static_assert(kColumns % (kCpuTilesPerPaccTile * kPanelsPerTask) == 0);
    constexpr int kWeightTasks = kColumns / kCpuTilesPerPaccTile / kPanelsPerTask;
    const int activation_tasks = (rows + kActRows - 1) / kActRows;
    const int tasks = activation_tasks + (weight == nullptr ? 0 : kWeightTasks);
#pragma omp taskloop grainsize(1)
    for (int task = 0; task < tasks; ++task) {
      if (task < activation_tasks) {
        pack_rows(task * kActRows);
      } else {
        const int first = (task - activation_tasks) * kPanelsPerTask;
        for (int panel = first; panel < first + kPanelsPerTask; ++panel) pack_panel(panel);
      }
    }
  } else if (in_team) {
#pragma omp taskgroup
    {
      if (weight != nullptr) {
#pragma omp taskloop grainsize(4) nogroup
        for (int col = 0; col < kColumns; ++col) pack_column(col);
      }
#pragma omp taskloop grainsize(1) nogroup
      for (int row = 0; row < rows; row += kActRows) pack_rows(row);
    }
  } else {
#pragma omp parallel
    {
      if (weight != nullptr && direct) {
#pragma omp for schedule(static) nowait
        for (int panel = 0; panel < kColumns / kCpuTilesPerPaccTile; ++panel) pack_panel(panel);
      } else if (weight != nullptr) {
#pragma omp for schedule(static) nowait
        for (int col = 0; col < kColumns; ++col) pack_column(col);
      }
#pragma omp for schedule(static)
      for (int row = 0; row < rows; row += kActRows) pack_rows(row);
    }
  }
}

}  // namespace

extern "C" int rvv_pacc_configure_w2_cache(Devices* devices, size_t layers,
                                             size_t budget_bytes) {
  return devices->w2_weights.configure(layers, budget_bytes);
}

extern "C" void rvv_pacc_get_w2_cache_counters(
    const Devices* devices, rvv_pacc_w2_cache_counters* result) {
  *result = devices->w2_weights.counters();
}

extern "C" void rvv_pacc_close(Devices* devices) {
  if (devices->attention != nullptr) {
    wait_pacc_attention(*devices->attention, devices->handles);
    destroy_pacc_attention_workspace(devices->attention);
  }
  for (auto* handle : devices->handles) {
    if (handle != nullptr) pacc_exit(handle);
  }
  delete devices;
}

extern "C" int rvv_pacc_open(Devices** result) {
  auto* devices = new (std::nothrow) Devices;
  if (devices == nullptr) return -ENOMEM;
  for (int d = 0; d < kDevices; ++d) {
    const int status = pacc_init(d, &devices->handles[d], DEFAULT_RING_SIZE);
    if (status != 0) {
      rvv_pacc_close(devices);
      return status;
    }
    __pacc_init_threadpool(d);
    bool complete = false;
    const unsigned failed = check_pacc_matrix(devices->handles[d], &complete);
    if (!complete) {
      std::fprintf(
          stderr,
          "PACC %d self-test incomplete, cannot use four-hart barriers.\n", d);
      rvv_pacc_close(devices);
      return -EIO;
    }
    devices->teams[d] = PaccMatrixTeam(failed);
    if (!failed) {
      devices->full_devices[devices->full_count++] = d;
    } else {
      std::fprintf(stderr,
                   "PACC %d matrix self-test failed (physical hart mask 0x%x), "
                   "excluding these harts from matrix work.\n",
                   d, failed);
    }
    // Both W2 and exact W13 need two independent matrix ranks. At least
    // one complete device is required for opaque SDK GEMMs.
    if (devices->teams[d].active < 2 ||
        (d == kDevices - 1 && !devices->full_count)) {
      rvv_pacc_close(devices);
      return -EIO;
    }
  }
  *result = devices;
  return 0;
}

static int submit_attention(Devices* devices, const PaccAttentionRequest* request,
                            bool tiled_kv) {
  if (devices->attention == nullptr) {
    devices->attention = create_pacc_attention_workspace();
    if (devices->attention == nullptr) return -ENOMEM;
  }
  return submit_pacc_attention(*devices->attention, devices->handles,
                               devices->teams, *request, tiled_kv);
}

extern "C" int rvv_pacc_attention_submit(Devices* devices,
                                         const PaccAttentionRequest* request) {
  return submit_attention(devices, request, false);
}

extern "C" int rvv_pacc_attention_submit_tiled_kv_v32(
    Devices* devices, const PaccAttentionRequest* request) {
  return submit_attention(devices, request, true);
}

extern "C" int rvv_pacc_attention_wait(Devices* devices) {
  if (devices->attention == nullptr) return 0;
  return wait_pacc_attention(*devices->attention, devices->handles);
}

extern "C" int rvv_pacc_gdn_recurrent_bf16(
    const Devices* devices, GdnHostTail host_tail, const float* query,
    const float* key, const __bf16* value, const float* decay,
    const float* beta, float* state, __bf16* out, const int32_t* offsets,
    const int32_t* slots, long sequences, long slot_stride) {
  return run_pacc_gdn_recurrent(devices->handles, host_tail, nullptr, query, key,
                                value, decay, beta, state, out, offsets, slots,
                                sequences, slot_stride, kGdnPackedValueStride);
}

extern "C" int rvv_pacc_gdn_recurrent_strided_bf16(
    const Devices* devices, GdnStridedHostTail host_tail, const float* query,
    const float* key, const __bf16* value, const float* decay,
    const float* beta, float* state, __bf16* out, const int32_t* offsets,
    const int32_t* slots, long sequences, long slot_stride, long value_stride) {
  return run_pacc_gdn_recurrent(devices->handles, nullptr, host_tail, query, key,
                                value, decay, beta, state, out, offsets, slots,
                                sequences, slot_stride, value_stride);
}

extern "C" int rvv_pacc_gdn_recurrent_checkpoints_strided_bf16(
    const Devices* devices, GdnCheckpointHostTail host_tail, const float* query,
    const float* key, const __bf16* value, const float* decay,
    const float* beta, float* state, __bf16* out, const int32_t* offsets,
    const int32_t* slots, const int32_t* checkpoint_ranges,
    const RvvGdnCheckpoint* checkpoints, long sequences, long slot_stride,
    long value_stride) {
  return run_pacc_gdn_recurrent(devices->handles, nullptr, nullptr, query, key,
                                value, decay, beta, state, out, offsets, slots,
                                sequences, slot_stride, value_stride, host_tail,
                                checkpoint_ranges, checkpoints);
}

extern "C" void rvv_pacc_pack_bf16(const uint16_t* weight, uint16_t* packed,
                                   int k, int n) {
  pack(weight, packed, n, k);
}

extern "C" void rvv_pacc_gemm_bf16(const Devices* devices, const uint16_t* x,
                                   const uint16_t* weight, __bf16* out,
                                   uint16_t* packed_x, float* fp32, int m,
                                   int k, int n) {
  if (k == kWideDepth && n == kWideColumns && m >= kTile) {
    const uintptr_t device_addresses = reinterpret_cast<uintptr_t>(out) |
        reinterpret_cast<uintptr_t>(fp32) | reinterpret_cast<uintptr_t>(packed_x) |
        reinterpret_cast<uintptr_t>(weight);
    // Keep the column partitions on separate cache lines during direct writes.
    if (m >= kWideProjectionMinRows &&
        device_addresses % PACC_DATA_ALIGN == 0) {
      // Group loads for long P870 transposes only. The smaller panels
      // retain the original load/store schedule.
      if (m >= 2048) {
        pack_output_projection_input<true, true>(x, packed_x, m, out);
      } else {
        pack_output_projection_input<true>(x, packed_x, m, out);
      }
      launch_wide_projection(*devices, packed_x, weight, out, fp32, m);
      return;
    }
    pack_output_projection_input<false>(x, packed_x, m);
  } else {
    pack(x, packed_x, m, k);
  }
  // Two row panels help the 512-token attention projections. Wider GDN
  // projections and short prefills prefer splitting only output columns.
  const int row_parts =
      m >= 384 && m <= 768 && (n == 2048 || n == 9216) ? 2 : 1;
  launch_gemm(*devices, packed_x, weight, fp32, m, k, n, row_parts);
  narrow(fp32, out, static_cast<size_t>(m) * n);
}

extern "C" unsigned rvv_pacc_router_weight_bounds_bf16(const uint16_t* data) {
  return bf16_exponent_bounds(data, size_t(kWideDepthPanel) * 4 * kTile);
}

extern "C" int rvv_pacc_gemm_router_bf16(
    const Devices* devices, const uint16_t* x, const uint16_t* weight, __bf16* out,
    uint16_t* packed_x, int rows, unsigned weight_bounds) {
  constexpr int columns = 4 * kTile;
  uint32_t rounding;
  asm volatile("frrm %0" : "=r"(rounding));
  if (rows < 4 * kTile || rounding != 0 || __riscv_vsetvlmax_e16m8() != 64 ||
      reinterpret_cast<uintptr_t>(out) % PACC_DATA_ALIGN != 0) return 1;
  if (!pack_guarded_router_input(x, packed_x, rows, weight_bounds)) return 1;
  const size_t count = size_t(rows) * columns;
  constexpr size_t page = 4096 / sizeof(__bf16);
  for (size_t i = 0; i < count; i += page) out[i] = 0;
  out[count - 1] = 0;
  launch_router_projection(*devices, packed_x, weight, out, rows, rows <= 3584 ? 4 : 2);
  return 0;
}

extern "C" int rvv_pacc_pack_paired_bf16(const uint16_t* weight, uint16_t* packed,
                                        int k, int n) {
  if (!supports_paired_projection(k, n)) return -EINVAL;
  pack(weight, packed, n, k);

  // Reorder each eight K rows in place to match the X390 whole-register load.
  const size_t vl = __riscv_vsetvl_e16m8(kTile);
  const size_t count = size_t(k) * n;
#pragma omp parallel for schedule(static)
  for (size_t i = 0; i < count; i += 8 * kTile) {
    auto* out = packed + i;
    const auto one = __riscv_vle16_v_u16m8(out + kTile, vl);
    const auto two = __riscv_vle16_v_u16m8(out + 2 * kTile, vl);
    __riscv_vse16_v_u16m8(out + kTile, two, vl);
    const auto four = __riscv_vle16_v_u16m8(out + 4 * kTile, vl);
    __riscv_vse16_v_u16m8(out + 2 * kTile, four, vl);
    __riscv_vse16_v_u16m8(out + 4 * kTile, one, vl);
    const auto three = __riscv_vle16_v_u16m8(out + 3 * kTile, vl);
    const auto six = __riscv_vle16_v_u16m8(out + 6 * kTile, vl);
    __riscv_vse16_v_u16m8(out + 3 * kTile, six, vl);
    const auto five = __riscv_vle16_v_u16m8(out + 5 * kTile, vl);
    __riscv_vse16_v_u16m8(out + 6 * kTile, five, vl);
    __riscv_vse16_v_u16m8(out + 5 * kTile, three, vl);
  }
  return 0;
}

static void run_paired_projection(const Devices& devices, const uint16_t* packed_x,
                                  const uint16_t* weight, __bf16* out,
                                  int m, int k, int n) {
  // First-touch the shared pages before an X390 writes them.
  constexpr size_t kPageElements = 4096 / sizeof(__bf16);
  const size_t count = size_t(m) * n;
#pragma omp parallel for schedule(static)
  for (size_t i = 0; i < count; i += kPageElements) out[i] = 0;
  out[count - 1] = 0;
  launch_paired_projection(devices, packed_x, weight, out, m, k, n);
}

extern "C" int rvv_pacc_gemm_paired_bf16(const Devices* devices, const uint16_t* x,
                                        const uint16_t* weight, __bf16* out,
                                        uint16_t* packed_x, int m, int k, int n) {
  if (m < kTile || !supports_paired_projection(k, n)) return -EINVAL;
  pack(x, packed_x, m, k);
  run_paired_projection(*devices, packed_x, weight, out, m, k, n);
  return 0;
}

extern "C" int rvv_pacc_gemm_shared_paired_bf16(
    const Devices* devices, const uint16_t* x, const uint16_t* weight, __bf16* out,
    uint16_t* packed_x, int m, int k, int n, bool reuse_input) {
  if (m <= 0 || !((n == 1024 && k == 2048) || (n == 2048 && k == 512)) ||
      reinterpret_cast<uintptr_t>(out) % PACC_DATA_ALIGN != 0) return -EINVAL;
  if (!reuse_input) pack(x, packed_x, m, k);
  run_paired_projection(*devices, packed_x, weight, out, m, k, n);
  return 0;
}

extern "C" int rvv_pacc_gemm_shared_down_swiglu_bf16(
    const Devices* devices, const uint16_t* gate_up, const uint16_t* weight,
    __bf16* out, uint16_t* packed_x, const uint16_t* silu, int rows) {
  uint32_t rounding;
  asm volatile("frrm %0" : "=r"(rounding));
  if (rows <= 0 || rounding != 0 ||
      reinterpret_cast<uintptr_t>(out) % PACC_DATA_ALIGN != 0) return -EINVAL;
  pack_shared_swiglu(gate_up, packed_x, silu, rows);
  run_paired_projection(*devices, packed_x, weight, out, rows,
                        kExpertIntermediate, kExpertHidden);
  return 0;
}

// Only groups with the same ordered token rows can use the same W13 tile.
constexpr int kMaxShortGroups = 8 * kExpertTopk;
struct ShortInputs {
  const uint16_t* packed[kMaxShortGroups] = {};
};

ShortInputs prepare_shared_w13(Devices& devices, const rvv_pacc_expert_batch& batch,
                              const uint8_t* active, bool pipeline) {
  ShortInputs result;
  struct Layout {
    uint64_t key;
    long group;
    int rows;
    int refs;
    uint16_t* tile;
  };
  Layout layouts[kMaxShortGroups]{};
  int index[kMaxShortGroups];
  std::fill_n(index, batch.groups, -1);
  int count = 0;
  for (long group = 0; group < batch.groups; ++group) {
    const long first = batch.offsets[group];
    const int rows = batch.offsets[group + 1] - first;
    const auto* routes = batch.order + first;
    if (!active[batch.ids[routes[0]]]) continue;
    uint64_t key = rows;
    for (int i = 0; i < rows; ++i) key = (key << 3) | (routes[i] / kExpertTopk);
    int slot = 0;
    while (slot < count && layouts[slot].key != key) ++slot;
    if (slot == count) layouts[count++] = {key, group, rows, 0, nullptr};
    ++layouts[slot].refs;
    index[group] = slot;
  }
  int repeated = 0;
  for (int slot = 0; slot < count; ++slot) repeated += layouts[slot].refs > 1;
  if (!repeated || !devices.shared_w13_input.reserve(repeated * kTile)) return result;
  auto* base = devices.shared_w13_input.input;
  for (int i = 0, tile = 0; i < count; ++i) {
    if (layouts[i].refs > 1) layouts[i].tile = base + tile++ * kTile * kExpertHidden;
  }
  const auto pack_layout = [&](int i) {
    const auto& layout = layouts[i];
    if (!layout.tile) return;
    pack_routed_w13_tile(batch.packed_x, batch.order + batch.offsets[layout.group],
                         layout.rows, layout.tile);
  };
  if (pipeline && repeated > 1) {
#pragma omp taskloop grainsize(1) shared(layouts)
    for (int i = 0; i < count; ++i) pack_layout(i);
  } else {
    for (int i = 0; i < count; ++i) pack_layout(i);
  }
  for (long group = 0; group < batch.groups; ++group) {
    if (index[group] >= 0) result.packed[group] = layouts[index[group]].tile;
  }
  return result;
}

static long run_experts(Devices& devices, const rvv_pacc_expert_batch* batch,
                        bool output_grouped, bool fuse_swiglu = false,
                        const uint8_t* retained = nullptr) {
  const bool pipeline = omp_in_parallel();
  // The fused activation lives in the expert scratch output. W2 needs a
  // separate aligned destination so all devices can read those activations.
  const bool can_fuse = fuse_swiglu && output_grouped && batch->expert_output &&
      reinterpret_cast<uintptr_t>(batch->expert_output) % PACC_DATA_ALIGN == 0;
  const auto shared_inputs = retained && can_fuse
      ? prepare_shared_w13(devices, *batch, retained, pipeline) : ShortInputs{};
  // Short scoring groups may read completed panels. Admit and fill panels
  // during the regular dense prefill, where they can be reused across tiles.
  // A short prefill rarely reuses its panels. Filling them competes
  // with the small expert jobs on the host. Qwen routes eight times per row.
  const bool short_batch = batch->groups > 0 &&
      batch->offsets[batch->groups] <= 1024 * 8;
  auto* cache_layer = retained || short_batch
      ? (batch->down ? devices.w2_weights.find_existing(*batch->down) : nullptr)
      : devices.w2_weights.prepare(*batch);
  const int minimum_rows = retained ? 1 : RVV_PACC_MIN_EXPERT_ROWS;
  long offloaded = 0;
  long w2_groups = 0;
  struct RoutedExpert {
    long group;
    int rows;
    int expert;
    const int64_t* routes;
    bool w2;
    bool fused_swiglu;
    W2WeightCache::Lookup cache;
  };
  const auto find_expert = [&](long first) {
    for (long group = first; group < batch->groups; ++group) {
      const auto begin = batch->offsets[group];
      const int rows = static_cast<int>(batch->offsets[group + 1] - begin);
      if (rows < minimum_rows) continue;
      const auto* routes = batch->order + begin;
      const int expert = batch->ids[routes[0]];
      if (retained && !retained[expert]) continue;
      const bool w2 = batch->down && batch->min_w2_rows > 0 && rows >= batch->min_w2_rows;
      auto cache = w2 ? devices.w2_weights.lookup(cache_layer, expert) : W2WeightCache::Lookup{};
      if (retained && !cache.ready) cache = {};
      return RoutedExpert{group, rows, expert, routes, w2, can_fuse && w2, cache};
    }
    return RoutedExpert{batch->groups, 0, 0, nullptr, false, false, {}};
  };
  const auto shared_for = [&](const RoutedExpert& job) {
    return retained ? shared_inputs.packed[job.group] : nullptr;
  };
  const auto prepare = [&](const RoutedExpert& job, ExpertWorkspace& scratch) {
    if (shared_for(job)) return;
    if (retained && job.fused_swiglu) {
      pack_routed_w13_tile(batch->packed_x, job.routes, job.rows, scratch.expert_input);
    } else {
      pack_expert_input(batch->packed_x, job.routes, job.rows, scratch.expert_input);
    }
  };
  const auto submit_gate = [&](const RoutedExpert& job, ExpertWorkspace& scratch,
                               ExpertGateSubmission& submission) {
    const auto* weight = batch->packed_w13 + size_t(job.expert) * kExpertGate * kExpertHidden;
    const auto* input = shared_for(job);
    submit_expert_w13(devices, input ? input : scratch.expert_input, weight,
                      scratch.expert_output, job.rows, submission, job.fused_swiglu,
                      retained && job.fused_swiglu);
  };
  const auto prepare_down = [&](const RoutedExpert& job, ExpertWorkspace& scratch) {
    if (!job.w2 || (job.fused_swiglu && job.cache.ready)) return;
    auto* weight = job.cache.ready ? nullptr : reinterpret_cast<__bf16*>(scratch.expert_weight);
    pack_expert_w2(batch->down, job.expert, scratch.expert_output,
                   job.fused_swiglu ? 0 : job.rows,
                   reinterpret_cast<float*>(scratch.expert_input), weight, batch->swiglu);
  };
  const auto finish = [&](const RoutedExpert& job, ExpertWorkspace& scratch) {
    float* grouped = output_grouped && job.w2
        ? batch->expert_output + size_t(batch->offsets[job.group]) * kExpertHidden : nullptr;
    if (job.w2) {
      const size_t elements = size_t(job.rows) * kExpertHidden;
      float* output = scratch.expert_output;
      if (grouped != nullptr && reinterpret_cast<uintptr_t>(grouped) % PACC_DATA_ALIGN == 0) {
        // First-touch the destination pages before a device writes them.
        constexpr size_t kPage = 4096 / sizeof(float);
        for (size_t offset = 0; offset < elements; offset += kPage) grouped[offset] = 0;
        grouped[elements - 1] = 0;
        output = grouped;
      }
      const auto* activation = job.fused_swiglu
          ? scratch.expert_output : reinterpret_cast<const float*>(scratch.expert_input);
      const auto* weight = job.cache.ready ? nullptr
          : reinterpret_cast<const __bf16*>(scratch.expert_weight);
      const auto launch = [&]() {
        launch_w2(devices, activation, weight, output, job.rows,
                  job.cache.ready ? job.cache.data : nullptr, retained && job.fused_swiglu);
      };
      bool packed = false;
      if (job.cache.data && !job.cache.ready) {
        bool fits[kW2CacheGroups];
        const auto encode = [&](int group) {
          fits[group] = encode_w2_cached_group(
              job.cache.data[group], weight + group * kW2CacheGroupPanels * kW2TileElements);
        };
        // Fill from the scratch weights while W2 consumes those same weights.
        // Join the tasks before publishing the entry or recycling the scratch.
        if (pipeline) {
#pragma omp taskgroup
          {
#pragma omp taskloop grainsize(1) nogroup
            for (int group = 0; group < kW2CacheGroups; ++group) encode(group);
            launch();
          }
        } else {
          launch();
#pragma omp parallel for schedule(static)
          for (int group = 0; group < kW2CacheGroups; ++group) encode(group);
        }
        packed = std::all_of(fits, fits + kW2CacheGroups, [](bool fit) { return fit; });
      } else {
        launch();
      }
      devices.w2_weights.record(cache_layer, job.expert, job.cache, packed);
      if (grouped != nullptr && output != grouped) {
        std::copy_n(output, elements, grouped);
      }
      ++w2_groups;
    }
    if (grouped == nullptr) {
      const int columns = job.w2 ? kExpertHidden : kExpertGate;
      float* into = job.w2 ? batch->expert_output : batch->gate_up;
      const auto scatter_row = [=, output = scratch.expert_output](int row) {
        const float* src = output + size_t(row) * columns;
        std::copy_n(src, columns, into + job.routes[row] * columns);
      };
      if (pipeline) {
#pragma omp taskloop grainsize(16)
        for (int row = 0; row < job.rows; ++row) scatter_row(row);
      } else {
#pragma omp parallel for schedule(static)
        for (int row = 0; row < job.rows; ++row) scatter_row(row);
      }
    }
    batch->selected[job.group] = job.w2 ? RVV_PACC_EXPERT_W2 : RVV_PACC_EXPERT_W13;
    ++offloaded;
  };
  const auto execute = [&](const RoutedExpert& job, ExpertWorkspace& scratch) {
    ExpertGateSubmission gate;
    submit_gate(job, scratch, gate);
    wait_expert_w13(devices, gate);
    prepare_down(job, scratch);
    finish(job, scratch);
  };

  const auto reserve = [&](long start, int slot) {
    auto job = find_expert(start);
    if (job.group != batch->groups &&
        !reserve_expert_workspace(devices.slots[slot], job.rows)) {
      job.group = batch->groups;
    }
    return job;
  };

  int slot = 0;
  auto current = reserve(0, slot);
  const bool overlap_down = pipeline && output_grouped && batch->down && batch->min_w2_rows > 0;
  if (current.group != batch->groups && overlap_down) {
    // The packed MoE caller reserves workers for preparation at this batch size.
    const bool look_ahead = omp_get_num_threads() >= 16 &&
        (retained || batch->offsets[batch->groups] >= 1024 * kExpertTopk) &&
        __riscv_vsetvlmax_e16m2() == 16;
    int input_ready[kExpertSlots] = {};
    int down_ready = 0;
    bool down_pending = false;
    const auto wait_down = [&]() {
      if (down_pending) {
#pragma omp taskwait depend(in: down_ready)
      } else {
        prepare_down(current, devices.slots[slot]);
      }
    };
    prepare(current, devices.slots[slot]);
    int next_slot = 1;
    auto next = reserve(current.group + 1, next_slot);
    ExpertGateSubmission first_gate;
    submit_gate(current, devices.slots[slot], first_gate);
#pragma omp taskgroup
    {
      if (next.group != batch->groups) {
#pragma omp task firstprivate(next, next_slot) shared(prepare, devices)
        prepare(next, devices.slots[next_slot]);
      }
      wait_expert_w13(devices, first_gate);
    }
    // Keep the next W13 in flight during the current W2 preparation.
    // The third slot lets the team pack the following input concurrently.
    while (next.group != batch->groups) {
      const int later_slot = (next_slot + 1) % kExpertSlots;
      const auto later = reserve(next.group + 1, later_slot);
      ExpertGateSubmission gate;
      submit_gate(next, devices.slots[next_slot], gate);
      if (look_ahead) {
        if (later.group != batch->groups) {
#pragma omp task firstprivate(later, later_slot) shared(prepare, devices) depend(out: input_ready[later_slot])
          prepare(later, devices.slots[later_slot]);
        }
        wait_down();
        wait_expert_w13(devices, gate);
        down_pending = current.w2 && next.w2 && (!next.fused_swiglu || !next.cache.ready);
        if (down_pending) {
          // Both gate projections have completed. Prepare the next expert in
          // its own slot while the current expert's down projection runs.
#pragma omp task firstprivate(next, next_slot) shared(prepare_down, devices) depend(out: down_ready)
          prepare_down(next, devices.slots[next_slot]);
        }
        finish(current, devices.slots[slot]);
        if (later.group != batch->groups) {
#pragma omp taskwait depend(in: input_ready[later_slot])
        }
      } else {
#pragma omp taskgroup
        {
          if (later.group != batch->groups) {
#pragma omp task firstprivate(later, later_slot) shared(prepare, devices)
            prepare(later, devices.slots[later_slot]);
          }
          prepare_down(current, devices.slots[slot]);
          wait_expert_w13(devices, gate);
          finish(current, devices.slots[slot]);
        }
      }
      current = next;
      slot = next_slot;
      next = later;
      next_slot = later_slot;
    }
    wait_down();
    finish(current, devices.slots[slot]);
  } else if (current.group != batch->groups) {
    prepare(current, devices.slots[0]);
    while (current.group != batch->groups) {
      auto next = find_expert(current.group + 1);
      const int next_slot = pipeline ? 1 - slot : slot;
      if (pipeline && next.group != batch->groups &&
          !reserve_expert_workspace(devices.slots[next_slot], next.rows)) {
        next.group = batch->groups;
      }
      if (pipeline) {
        // The next pack uses the other workspace. Join its tasks before
        // swapping slots so its inputs are ready for device submission.
#pragma omp taskgroup
        {
          if (next.group != batch->groups) {
#pragma omp task firstprivate(next, next_slot) shared(prepare, devices)
            prepare(next, devices.slots[next_slot]);
          }
          execute(current, devices.slots[slot]);
        }
      } else {
        execute(current, devices.slots[slot]);
        if (next.group != batch->groups) {
          if (reserve_expert_workspace(devices.slots[next_slot], next.rows)) {
            prepare(next, devices.slots[next_slot]);
          } else {
            next.group = batch->groups;
          }
        }
      }
      current = next;
      slot = next_slot;
    }
  }

  if (batch->w2_groups != nullptr) *batch->w2_groups = w2_groups;
  return offloaded;
}

extern "C" long rvv_pacc_moe_experts_bf16(void* device,
                                          const rvv_pacc_expert_batch* batch) {
  return run_experts(*static_cast<Devices*>(device), batch, false);
}

extern "C" long rvv_pacc_moe_grouped_experts_bf16(void* device,
                                                  const rvv_pacc_expert_batch* batch) {
  return run_experts(*static_cast<Devices*>(device), batch, true);
}

// The grouped SKL entry keeps the same batch ABI and SwiGLU rounding.
extern "C" long rvv_pacc_moe_grouped_skl_experts_bf16(
    void* device, const rvv_pacc_expert_batch* batch) {
  return run_experts(*static_cast<Devices*>(device), batch, true, true);
}

extern "C" long rvv_pacc_moe_exact_w13_bf16(void* device,
                                           const rvv_pacc_expert_batch* batch,
                                           const uint8_t* eligible,
                                           rvv_pacc_w13_ready_fn ready, void* context) {
  return exact_w13::run(*static_cast<Devices*>(device), *batch, eligible, ready, context);
}

extern "C" long rvv_pacc_moe_w13_bf16(void* device, const uint16_t* packed_x,
                                      const uint16_t* packed_w13,
                                      const int32_t* ids, const int64_t* order,
                                      const int64_t* offsets, long groups,
                                      float* gate_up, uint8_t* selected) {
  const rvv_pacc_expert_batch batch = {
      .packed_x = packed_x,
      .packed_w13 = packed_w13,
      .ids = ids,
      .order = order,
      .offsets = offsets,
      .groups = groups,
      .gate_up = gate_up,
      .selected = selected,
      .down = nullptr,
      .expert_output = nullptr,
      .swiglu = nullptr,
      .min_w2_rows = 0,
      .w2_groups = nullptr,
  };
  return rvv_pacc_moe_experts_bf16(device, &batch);
}

extern "C" long rvv_pacc_moe_grouped_retained_skl_bf16(
    void* device, const rvv_pacc_expert_batch* batch, const uint8_t* device_experts) {
  if (!device || !batch || !device_experts || batch->groups < 1 ||
      batch->groups > kMaxShortGroups || batch->offsets[batch->groups] > kMaxShortGroups) {
    return -EINVAL;
  }
  return run_experts(*static_cast<Devices*>(device), batch, true, true, device_experts);
}
