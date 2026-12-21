// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

#pragma once

#include <cstdint>

struct pacc;
struct PaccMatrixTeam;
struct PaccAttentionWorkspace;

// Kernel ABI for one contiguous suffix of a causal Qwen3.6 prefill.
struct PaccAttentionRequest {
  const uint16_t* query;
  const uint16_t* key;
  const uint16_t* value;
  uint16_t* output;
  const int32_t* pages;
  int64_t query_stride;
  int64_t query_head_stride;
  int64_t cache_stride;
  int64_t cache_head_stride;
  int32_t query_tokens;
  int32_t kv_tokens;
  int32_t page_size;
};

PaccAttentionWorkspace* create_pacc_attention_workspace();
void destroy_pacc_attention_workspace(PaccAttentionWorkspace* workspace);
int submit_pacc_attention(PaccAttentionWorkspace& workspace,
                          pacc* const* handles,
                          const PaccMatrixTeam* teams,
                          const PaccAttentionRequest& request, bool tiled_kv);
int wait_pacc_attention(PaccAttentionWorkspace& workspace,
                        pacc* const* handles);
