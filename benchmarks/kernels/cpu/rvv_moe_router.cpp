// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

#include <algorithm>
#include <array>
#include <cstdint>
#include <tuple>
#include <vector>

#include <ATen/native/TopKImpl.h>
#include <ATen/ops/_softmax_cpu_dispatch.h>
#include <ATen/ops/empty.h>
#include <ATen/ops/from_blob.h>
#include <ATen/ops/softmax.h>
#include <ATen/ops/topk.h>
#include <c10/core/InferenceMode.h>

namespace {
constexpr int64_t kExperts = 256;
constexpr int64_t kTopK = 8;

template <typename T>
int route_one_row(const T* scores, int32_t* ids, float* weights,
                  at::ScalarType dtype) {
  thread_local auto values = at::empty({1, kTopK}, at::dtype(dtype));
  thread_local auto probabilities = at::empty({1, kTopK}, at::dtype(dtype));
  std::array<int64_t, kTopK> indices;
  // Use ATen's CPU top-k loop directly to preserve its order for tied scores.
  char* data[] = {static_cast<char*>(values.mutable_data_ptr()),
                  reinterpret_cast<char*>(indices.data()),
                  reinterpret_cast<char*>(const_cast<T*>(scores))};
  const int64_t strides[] = {0, 0, 0};
  at::native::topk_impl_loop<T, float>(1, 1, 1, kTopK, kExperts, true, false,
                                       data, strides, 1);
  at::cpu::_softmax_out(probabilities, values, -1, false);
  const auto* p = probabilities.const_data_ptr<T>();
  for (int64_t i = 0; i < kTopK; ++i) {
    ids[i] = static_cast<int32_t>(indices[i]);
    weights[i] = static_cast<float>(p[i]);
  }
  return 1;
}

int route_with_tensor_ops(const void* logits, int32_t* ids, float* weights,
                          long experts, long topk, long fp32) noexcept {
  try {
    c10::InferenceMode guard;
    auto scores = at::from_blob(const_cast<void*>(logits), {1, experts},
                                at::dtype(at::kBFloat16));
    if (fp32) scores = scores.to(at::kFloat);
    auto [values, indices] = at::topk(scores, topk, -1, true, false);
    auto probabilities = at::softmax(values, -1);
    const auto* expert_ids = indices.const_data_ptr<int64_t>();
    if (fp32) {
      const auto* p = probabilities.const_data_ptr<float>();
      for (long j = 0; j < topk; ++j) {
        ids[j] = static_cast<int32_t>(expert_ids[j]);
        weights[j] = p[j];
      }
    } else {
      const auto* p = probabilities.const_data_ptr<at::BFloat16>();
      for (long j = 0; j < topk; ++j) {
        ids[j] = static_cast<int32_t>(expert_ids[j]);
        weights[j] = static_cast<float>(p[j]);
      }
    }
    return 1;
  } catch (...) {
    return 0;
  }
}
}  // namespace

extern "C" int rvv_torch_topk_softmax(const void* logits, int32_t* ids,
                                      float* weights, long experts, long topk,
                                      long fp32) noexcept {
  if (experts != kExperts || topk != kTopK) {
    return route_with_tensor_ops(logits, ids, weights, experts, topk, fp32);
  }
  try {
    c10::InferenceMode guard;
    const auto* scores = static_cast<const at::BFloat16*>(logits);
    if (!fp32) {
      return route_one_row(scores, ids, weights, at::kBFloat16);
    }
    std::array<float, kExperts> promoted;
    for (int64_t i = 0; i < kExperts; ++i) {
      promoted[i] = static_cast<float>(scores[i]);
    }
    return route_one_row(promoted.data(), ids, weights, at::kFloat);
  } catch (...) {
    return 0;
  }
}

// The fixed-shape router keeps its ATen scratch buffers in thread-local
// storage.
extern "C" auto rvv_moe_get_parallel_router() noexcept
    -> decltype(&rvv_torch_topk_softmax) {
  return &rvv_torch_topk_softmax;
}
