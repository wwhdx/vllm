#include "cpu_attn_dispatch_generated.h"

// Runtime check for AMX-FP8, implemented in cpu_isa.cpp.
extern bool runtime_has_amx_fp8();

// Maps kv_cache_dtype string to Fp8KVCacheDataType enum.
// "auto" -> kAuto(0); "fp8"/"fp8_e4m3" -> kFp8E4M3; "fp8_e5m2" -> kFp8E5M2.
static inline cpu_attention::Fp8KVCacheDataType parse_fp8_kv_dtype(
    const std::string& kv_cache_dtype) {
  if (kv_cache_dtype == "fp8_e5m2")
    return cpu_attention::Fp8KVCacheDataType::kFp8E5M2;
  if (kv_cache_dtype == "fp8_e4m3" || kv_cache_dtype == "fp8")
    return cpu_attention::Fp8KVCacheDataType::kFp8E4M3;
  return cpu_attention::Fp8KVCacheDataType::kAuto;
}

bool cpu_attn_has_isa(const std::string& isa) {
  if (isa == "rvv") {
#if defined(__riscv) && defined(__riscv_v_min_vlen) && \
    (__riscv_v_min_vlen == 128 || __riscv_v_min_vlen == 256)
    return true;
#else
    return false;
#endif
  }
  if (isa == "amx_fp8") {
#ifdef CPU_CAPABILITY_AMXFP8
    // Guard with runtime CPUID check: the binary may be compiled with
    // -mamx-fp8 (CPU_CAPABILITY_AMXFP8 defined) but run on a CPU that
    // has AMX-BF16 without AMX-FP8 (e.g. Sapphire Rapids, Emerald Rapids).
    return runtime_has_amx_fp8();
#else
    return false;
#endif
  }
  return false;
}

bool cpu_attn_supports_tiled_kv() {
#if defined(VLLM_RVV_BF16_ATTN) && defined(__riscv_v_min_vlen) && \
    __riscv_v_min_vlen == 128
  if (!cpu_has_rvv_bf16_fma()) return false;
  static const bool vlen_is_128 = __riscv_vsetvlmax_e8m1() == 16;
  return vlen_is_128;
#else
  return false;
#endif
}

int64_t cpu_attn_tiled_kv_value_width() {
  return cpu_attn_supports_tiled_kv() ? cpu_attention::RvvTiledValueWidth : 0;
}

// Let PACC dispatch detect a CPU extension with reusable packed queries.
extern "C" int cpu_attn_rvv_prefill_pack_available() {
  return cpu_attn_supports_tiled_kv();
}

extern "C" int cpu_attn_rvv_prefill_paired_pv_available() {
  return cpu_attn_supports_tiled_kv();
}

static bool is_rvv_tiled_cache(const torch::Tensor& key, const torch::Tensor& value) {
  return key.device().is_cpu() && value.device().is_cpu() &&
         key.scalar_type() == torch::kBFloat16 && value.scalar_type() == torch::kBFloat16 &&
         key.sizes() == value.sizes() && key.strides() == value.strides() &&
         key.size(1) == 2 && key.size(3) == 256 && key.stride(2) == 256 &&
         key.stride(3) == 1 && key.size(2) > 0 && key.size(2) % 32 == 0;
}

bool cpu_attn_supports_pacc_prefill(const torch::Tensor& scheduler_metadata) {
#if defined(__riscv) && defined(__riscv_v_min_vlen) && \
    __riscv_v_min_vlen == 128
  using cpu_attention::AttentionMetadata;
  if (!scheduler_metadata.device().is_cpu() ||
      scheduler_metadata.scalar_type() != torch::kInt8 ||
      !scheduler_metadata.is_contiguous() ||
      scheduler_metadata.numel() < static_cast<int64_t>(sizeof(AttentionMetadata))) {
    return false;
  }
  auto* data = scheduler_metadata.data_ptr();
  if (reinterpret_cast<uintptr_t>(data) % 64 != 0) return false;
  const auto& metadata = *static_cast<const AttentionMetadata*>(data);
  // The PACC path reproduces the RVV schedule's 32-token softmax blocks.
  return metadata.isa == cpu_attention::ISA::RVV &&
         metadata.reduction_item_num == 0 &&
         cpu_utils::get_available_l2_size() == 0;
#else
  return false;
#endif
}

torch::Tensor get_scheduler_metadata(
    const int64_t num_req, const int64_t num_heads_q,
    const int64_t num_heads_kv, const int64_t head_dim,
    const torch::Tensor& seq_lens, at::ScalarType dtype,
    const torch::Tensor& query_start_loc, const bool causal,
    const int64_t window_size, const std::string& isa_hint,
    const bool enable_kv_split,
    const std::optional<torch::Tensor>& dynamic_causal,
    const std::string& kv_cache_dtype) {
  cpu_attention::ISA isa;
  if (isa_hint == "amx") {
    isa = cpu_attention::ISA::AMX;
  } else if (isa_hint == "amx_fp8") {
    isa = cpu_attention::ISA::AMX_FP8;
  } else if (isa_hint == "vec") {
    isa = cpu_attention::ISA::VEC;
  } else if (isa_hint == "vec16") {
    isa = cpu_attention::ISA::VEC16;
  } else if (isa_hint == "neon") {
    isa = cpu_attention::ISA::NEON;
  } else if (isa_hint == "vxe") {
    isa = cpu_attention::ISA::VXE;
  } else if (isa_hint == "rvv") {
    isa = cpu_attention::ISA::RVV;
  } else if (isa_hint == "vsx") {
    isa = cpu_attention::ISA::VSX;
  } else {
    TORCH_CHECK(false, "Unsupported CPU attention ISA hint: " + isa_hint);
  }

  cpu_attention::AttentionScheduler::ScheduleInput input;
  input.num_reqs = num_req;
  input.num_heads_q = num_heads_q;
  input.num_heads_kv = num_heads_kv;
  input.head_dim = head_dim;
  input.query_start_loc = query_start_loc.data_ptr<int32_t>();
  input.seq_lens = seq_lens.data_ptr<int32_t>();

  input.sliding_window_size = window_size;
  input.causal = causal;
  input.isa = isa;
  input.enable_kv_split = enable_kv_split;
  input.rvv_bf16_decode = isa == cpu_attention::ISA::RVV &&
                          dtype == at::kBFloat16 &&
                          cpu_attn_supports_tiled_kv();
  input.dynamic_causal = dynamic_causal.has_value()
                             ? dynamic_causal->data_ptr<int32_t>()
                             : nullptr;

  const int64_t kv_cache_idx =
      static_cast<int64_t>(parse_fp8_kv_dtype(kv_cache_dtype));
  VLLM_DISPATCH_FLOATING_TYPES(dtype, "get_scheduler_metadata", [&]() {
    CPU_ATTN_DISPATCH(head_dim, isa, kv_cache_idx, [&]() {
      input.elem_size = sizeof(attn_impl::kv_cache_t);
      input.q_buffer_elem_size = sizeof(attn_impl::q_buffer_t);
      input.logits_buffer_elem_size = sizeof(attn_impl::logits_buffer_t);
      input.output_buffer_elem_size =
          sizeof(attn_impl::partial_output_buffer_t);
      input.max_num_q_per_iter = attn_impl::MaxQHeadNumPerIteration;
      input.kv_block_alignment = attn_impl::BlockSizeAlignment;
    });
  });

  cpu_attention::AttentionScheduler scheduler;
  torch::Tensor metadata = scheduler.schedule(input);
  return metadata;
}

void cpu_attn_reshape_and_cache(
    const torch::Tensor& key,    // [token_num, head_num, head_size]
    const torch::Tensor& value,  // [token_num, head_num, head_size]
    torch::Tensor&
        key_cache,  // [num_blocks, num_kv_heads, block_size, head_size]
    torch::Tensor&
        value_cache,  // [num_blocks, num_kv_heads, block_size, head_size]
    const torch::Tensor& slot_mapping, const std::string& isa,
    const double k_scale = 1.0, const double v_scale = 1.0,
    const std::string& kv_cache_dtype = "auto", const bool tiled_kv = false) {
  TORCH_CHECK_EQ(key.dim(), 3);
  TORCH_CHECK_EQ(value.dim(), 3);
  TORCH_CHECK_EQ(key_cache.dim(), 4);
  TORCH_CHECK_EQ(value_cache.dim(), 4);
  TORCH_CHECK_EQ(key.stride(2), 1);
  TORCH_CHECK_EQ(value.stride(2), 1);

  const int64_t kv_cache_idx =
      static_cast<int64_t>(parse_fp8_kv_dtype(kv_cache_dtype));
  const bool is_fp8 = (kv_cache_idx != 0);

  if (is_fp8) {
    TORCH_CHECK(key_cache.scalar_type() == at::ScalarType::Byte,
                "key_cache must be uint8 for FP8 path");
    TORCH_CHECK(value_cache.scalar_type() == at::ScalarType::Byte,
                "value_cache must be uint8 for FP8 path");
    TORCH_CHECK(k_scale > 0, "k_scale must be positive for FP8 path");
    TORCH_CHECK(v_scale > 0, "v_scale must be positive for FP8 path");
  }

  const float k_inv = is_fp8 ? 1.0f / static_cast<float>(k_scale) : 0.0f;
  const float v_inv = is_fp8 ? 1.0f / static_cast<float>(v_scale) : 0.0f;

  const int64_t token_num = key.size(0);
  const int64_t head_num = key.size(1);
  const int64_t head_dim = key.size(2);
  const int64_t num_blocks = key_cache.size(0);
  const int64_t num_blocks_stride = key_cache.stride(0);
  const int64_t cache_head_num_stride = key_cache.stride(1);
  const int64_t block_size = key_cache.size(2);
  const int64_t block_size_stride = key_cache.stride(2);

  if (tiled_kv) {
    TORCH_CHECK(cpu_attn_supports_tiled_kv() && isa == "rvv" && !is_fp8 &&
                    key.device().is_cpu() && value.device().is_cpu() &&
                    key.scalar_type() == torch::kBFloat16 &&
                    value.scalar_type() == torch::kBFloat16 &&
                    key.sizes() == value.sizes() && head_num == 2 && head_dim == 256 &&
                    is_rvv_tiled_cache(key_cache, value_cache),
                "Invalid tensors for the RVV tiled KV cache");
#if defined(VLLM_RVV_BF16_ATTN) && defined(__riscv_v_min_vlen) && \
    __riscv_v_min_vlen == 128
    using Impl = cpu_attention::AttentionImpl<
        cpu_attention::ISA::RVV, c10::BFloat16, 256, c10::BFloat16>;
    Impl::reshape_and_cache(
        key.data_ptr<c10::BFloat16>(), value.data_ptr<c10::BFloat16>(),
        key_cache.data_ptr<c10::BFloat16>(), value_cache.data_ptr<c10::BFloat16>(),
        slot_mapping.data_ptr<int64_t>(), token_num, key.stride(0), value.stride(0),
        head_num, key.stride(1), value.stride(1), num_blocks, num_blocks_stride,
        cache_head_num_stride, block_size, block_size_stride, 0.0f, 0.0f, true);
#endif
    return;
  }

  cpu_attention::ISA isa_tag = [&]() {
    if (isa == "amx") {
      return cpu_attention::ISA::AMX;
    } else if (isa == "amx_fp8") {
      return cpu_attention::ISA::AMX_FP8;
    } else if (isa == "vec") {
      return cpu_attention::ISA::VEC;
    } else if (isa == "vec16") {
      return cpu_attention::ISA::VEC16;
    } else if (isa == "neon") {
      return cpu_attention::ISA::NEON;
    } else if (isa == "vxe") {
      return cpu_attention::ISA::VXE;
    } else if (isa == "rvv") {
      return cpu_attention::ISA::RVV;
    } else if (isa == "vsx") {
      return cpu_attention::ISA::VSX;
    } else {
      TORCH_CHECK(false, "Invalid ISA type: " + isa);
    }
  }();

  if (is_fp8) {
    TORCH_CHECK(isa_tag == cpu_attention::ISA::AMX ||
                    isa_tag == cpu_attention::ISA::AMX_FP8 ||
                    isa_tag == cpu_attention::ISA::VEC,
                "FP8 KV cache is only supported on x86 (AMX_FP8/AMX/VEC) ISA");
  }

  VLLM_DISPATCH_FLOATING_TYPES(
      key.scalar_type(), "cpu_attn_reshape_and_cache", [&]() {
        CPU_ATTN_DISPATCH(head_dim, isa_tag, kv_cache_idx, [&]() {
          using kv_t = typename attn_impl::kv_cache_t;
          attn_impl::reshape_and_cache(
              key.data_ptr<scalar_t>(), value.data_ptr<scalar_t>(),
              reinterpret_cast<kv_t*>(key_cache.data_ptr()),
              reinterpret_cast<kv_t*>(value_cache.data_ptr()),
              slot_mapping.data_ptr<int64_t>(), token_num, key.stride(0),
              value.stride(0), head_num, key.stride(1), value.stride(1),
              num_blocks, num_blocks_stride, cache_head_num_stride, block_size,
              block_size_stride, k_inv, v_inv);
        });
      });
}

void cpu_attention_with_kv_cache(
    const torch::Tensor& query,  // [num_tokens, num_heads, head_size]
    const torch::Tensor&
        key_cache,  // [num_blocks, num_kv_heads, block_size, head_size]
    const torch::Tensor&
        value_cache,        // [num_blocks, num_kv_heads, block_size, head_size]
    torch::Tensor& output,  // [num_tokens, num_heads, head_size]
    const torch::Tensor& query_start_loc,  // [num_tokens + 1]
    const torch::Tensor& seq_lens,         // [num_tokens]
    const double scale, const bool causal,
    const std::optional<torch::Tensor>& alibi_slopes,  // [num_heads]
    const int64_t sliding_window,
    const torch::Tensor& block_table,  // [num_tokens, max_block_num]
    const double softcap, const torch::Tensor& scheduler_metadata,
    const std::optional<torch::Tensor>& s_aux,           // [num_heads]
    const std::optional<torch::Tensor>& dynamic_causal,  // [num_reqs]
    const double k_scale = 1.0, const double v_scale = 1.0,
    const std::string& kv_cache_dtype = "auto", const bool tiled_kv = false) {
  TORCH_CHECK_EQ(query.dim(), 3);
  TORCH_CHECK_EQ(query.stride(2), 1);
  TORCH_CHECK_EQ(key_cache.dim(), 4);
  TORCH_CHECK_EQ(value_cache.dim(), 4);

  const int64_t kv_cache_idx =
      static_cast<int64_t>(parse_fp8_kv_dtype(kv_cache_dtype));
  const bool is_fp8 = (kv_cache_idx != 0);
  if (is_fp8) {
    TORCH_CHECK(key_cache.scalar_type() == at::ScalarType::Byte,
                "key_cache must be uint8 for FP8 path");
    TORCH_CHECK(value_cache.scalar_type() == at::ScalarType::Byte,
                "value_cache must be uint8 for FP8 path");
    TORCH_CHECK(k_scale > 0, "k_scale must be positive for FP8 path");
    TORCH_CHECK(v_scale > 0, "v_scale must be positive for FP8 path");
  }

  cpu_attention::AttentionInput input;
  input.metadata = reinterpret_cast<cpu_attention::AttentionMetadata*>(
      scheduler_metadata.data_ptr());
  if (tiled_kv) {
    TORCH_CHECK(cpu_attn_supports_tiled_kv() && !is_fp8 &&
                    input.metadata->isa == cpu_attention::ISA::RVV &&
                    query.scalar_type() == torch::kBFloat16 && query.size(2) == 256 &&
                    is_rvv_tiled_cache(key_cache, value_cache),
                "Invalid tensors for the RVV tiled KV cache");
  }
  input.tiled_kv = tiled_kv;
  input.num_tokens = query.size(0);
  input.num_heads = query.size(1);
  input.num_kv_heads = key_cache.size(1);
  input.block_size = key_cache.size(2);
  input.query = query.data_ptr();
  input.query_num_tokens_stride = query.stride(0);
  input.query_num_heads_stride = query.stride(1);
  input.cache_num_blocks_stride = key_cache.stride(0);
  input.cache_num_kv_heads_stride = key_cache.stride(1);
  input.blt_num_tokens_stride = block_table.stride(0);
  input.key_cache = key_cache.data_ptr();
  input.value_cache = value_cache.data_ptr();
  input.output = output.data_ptr();
  input.query_start_loc = query_start_loc.data_ptr<int32_t>();
  input.seq_lens = seq_lens.data_ptr<int32_t>();
  input.block_table = block_table.data_ptr<int32_t>();
  input.alibi_slopes =
      alibi_slopes.has_value() ? alibi_slopes->data_ptr<float>() : nullptr;
  // Attention sinks may be bf16 (native path) or fp32. Anything that is not
  // bf16 must be provided as fp32 and is executed in full float precision.
  if (s_aux.has_value()) {
    TORCH_CHECK(s_aux->scalar_type() == at::ScalarType::BFloat16 ||
                    s_aux->scalar_type() == at::ScalarType::Float,
                "cpu_attention_with_kv_cache: s_aux (attention sinks) dtype ",
                s_aux->scalar_type(), " must be bfloat16 or float32");
    input.s_aux = s_aux->data_ptr();
    input.s_aux_is_bf16 = s_aux->scalar_type() == at::ScalarType::BFloat16;
  } else {
    input.s_aux = nullptr;
    input.s_aux_is_bf16 = false;
  }
  input.dynamic_causal = dynamic_causal.has_value()
                             ? dynamic_causal->data_ptr<int32_t>()
                             : nullptr;
  input.scale = scale;
  input.causal = causal;
  input.sliding_window_size = sliding_window;
  input.softcap = static_cast<float>(softcap);

  if (is_fp8) {
    input.k_scale_fp8 = static_cast<float>(k_scale);
    input.v_scale_fp8 = static_cast<float>(v_scale);
    TORCH_CHECK(input.metadata->isa == cpu_attention::ISA::AMX ||
                    input.metadata->isa == cpu_attention::ISA::AMX_FP8 ||
                    input.metadata->isa == cpu_attention::ISA::VEC,
                "FP8 KV cache is only supported on x86 (AMX_FP8/AMX/VEC) ISA");
  }

  VLLM_DISPATCH_FLOATING_TYPES(
      query.scalar_type(), "cpu_attention_with_kv_cache", [&]() {
        CPU_ATTN_DISPATCH(
            query.size(2), input.metadata->isa, kv_cache_idx, [&]() {
              TORCH_CHECK_EQ(input.block_size % attn_impl::BlockSizeAlignment,
                             0);
              cpu_attention::AttentionMainLoop<attn_impl> mainloop;
              mainloop(&input);
            });
      });
}

bool cpu_attn_rvv_decode_qkvg(
    const torch::Tensor& qkvg, torch::Tensor& kv_cache, torch::Tensor& output,
    const torch::Tensor& slot_mapping, const torch::Tensor& query_start_loc,
    const torch::Tensor& seq_lens, const torch::Tensor& block_table,
    const torch::Tensor& scheduler_metadata, double scale, bool tiled_kv) {
#if defined(__riscv_v_min_vlen) && \
    (__riscv_v_min_vlen == 128 || __riscv_v_min_vlen == 256)
  using cpu_attention::AttentionInput;
  using cpu_attention::AttentionMetadata;
  using cpu_attention::ISA;
  constexpr int64_t head_dim = 256;
  constexpr int64_t heads = 16;
  constexpr int64_t kv_heads = 2;
  constexpr int64_t q_cols = heads * head_dim;
  constexpr int64_t kv_cols = kv_heads * head_dim;
  const auto is_cpu_type = [](const torch::Tensor& tensor, at::ScalarType dtype) {
    return tensor.device().is_cpu() && tensor.scalar_type() == dtype;
  };
  if (!is_cpu_type(qkvg, torch::kBFloat16) || qkvg.dim() != 2 ||
      qkvg.size(1) != 2 * (q_cols + kv_cols) || qkvg.stride(1) != 1) {
    return false;
  }
  const int64_t batch = qkvg.size(0);
  if (batch < 1 || batch > 8 || !is_cpu_type(output, torch::kBFloat16) ||
      output.sizes() != c10::IntArrayRef{batch, q_cols} ||
      !output.is_contiguous() || !is_cpu_type(kv_cache, torch::kBFloat16) ||
      kv_cache.dim() != 4 || kv_cache.size(1) != kv_heads ||
      kv_cache.size(3) != head_dim * 2 || kv_cache.stride(2) != head_dim * 2 ||
      kv_cache.stride(3) != 1) {
    return false;
  }

  if (!is_cpu_type(slot_mapping, torch::kInt64) ||
      slot_mapping.sizes() != c10::IntArrayRef{batch} ||
      !slot_mapping.is_contiguous() ||
      !is_cpu_type(query_start_loc, torch::kInt32) ||
      query_start_loc.sizes() != c10::IntArrayRef{batch + 1} ||
      !query_start_loc.is_contiguous() || !is_cpu_type(seq_lens, torch::kInt32) ||
      seq_lens.sizes() != c10::IntArrayRef{batch} || !seq_lens.is_contiguous() ||
      !is_cpu_type(block_table, torch::kInt32) || block_table.dim() != 2 ||
      block_table.size(0) < batch || block_table.stride(1) != 1 ||
      !is_cpu_type(scheduler_metadata, torch::kInt8) ||
      !scheduler_metadata.is_contiguous() ||
      scheduler_metadata.numel() < static_cast<int64_t>(sizeof(AttentionMetadata)) ||
      reinterpret_cast<uintptr_t>(scheduler_metadata.data_ptr()) % 64 != 0) {
    return false;
  }

  auto* metadata = static_cast<AttentionMetadata*>(scheduler_metadata.data_ptr());
  using Impl =
      cpu_attention::AttentionImpl<ISA::RVV, c10::BFloat16, head_dim, c10::BFloat16>;
  const int64_t block_size = kv_cache.size(2);
  if ((tiled_kv && !cpu_attn_supports_tiled_kv()) ||
      metadata->isa != ISA::RVV ||
      metadata->thread_num != cpu_utils::get_max_threads() || block_size <= 0 ||
      block_size % Impl::BlockSizeAlignment != 0) {
    return false;
  }

  auto* rows = qkvg.data_ptr<c10::BFloat16>();
  auto* key_cache = kv_cache.data_ptr<c10::BFloat16>();
  // The key and value occupy consecutive spans within each paged KV head.
  auto* value_cache = key_cache + block_size * head_dim;
  const int64_t row_stride = qkvg.stride(0);
  const int64_t page_stride = kv_cache.stride(0);
  const int64_t cache_head_stride = kv_cache.stride(1);
  Impl::reshape_and_cache(
      rows + q_cols, rows + q_cols + kv_cols, key_cache, value_cache,
      slot_mapping.data_ptr<int64_t>(), batch, row_stride, row_stride,
      kv_heads, head_dim, head_dim, kv_cache.size(0), page_stride,
      cache_head_stride, block_size, head_dim, 0.0f, 0.0f, tiled_kv);

  AttentionInput input{};
  input.metadata = metadata;
  input.num_tokens = batch;
  input.num_heads = heads;
  input.num_kv_heads = kv_heads;
  input.block_size = block_size;
  input.query = rows;
  input.query_num_tokens_stride = row_stride;
  input.query_num_heads_stride = head_dim;
  input.cache_num_blocks_stride = page_stride;
  input.cache_num_kv_heads_stride = cache_head_stride;
  input.blt_num_tokens_stride = block_table.stride(0);
  input.key_cache = key_cache;
  input.value_cache = value_cache;
  input.output = output.data_ptr();
  input.query_start_loc = query_start_loc.data_ptr<int32_t>();
  input.seq_lens = seq_lens.data_ptr<int32_t>();
  input.block_table = block_table.data_ptr<int32_t>();
  input.scale = static_cast<float>(scale);
  input.causal = true;
  input.sliding_window_size = -1;
  input.tiled_kv = tiled_kv;
  input.packed_decode = true;
  cpu_attention::AttentionMainLoop<Impl>{}(&input);
  return true;
#else
  return false;
#endif
}
