# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Eager CPU worker for the Qwen3.6 RVV backend."""

import os
from contextlib import AbstractContextManager, nullcontext

from torch.nn import Module

from vllm.logger import init_logger
from vllm.triton_utils import HAS_TRITON
from vllm.utils.rvv_defaults import RVVDefaults, rvv_enabled
from vllm.utils.rvv_qwen36 import QWEN36, rvv_expert_quantization

from .rvv_base import RVVWorkerBase
from .rvv_decoder_backend import decoder_layer_dispatch
from .rvv_gdn_conv_backend import gdn_conv_dispatch
from .rvv_gdn_recurrent_backend import (
    bind_gdn_state_batch_copy,
    gdn_blocked_state_dispatch,
    gdn_decode_dispatch,
    gdn_layer_dispatch,
    gdn_prefill_checkpoint_dispatch,
    gdn_recurrent_dispatch,
)
from .rvv_linear_backend import model_dispatch, rms_norm_dispatch
from .rvv_mmap_experts import mmap_expert_weights
from .rvv_moe_backend import moe_decode_dispatch, moe_dispatch
from .rvv_rope_backend import rope_dispatch
from .rvv_sampling_backend import sampling_dispatch

logger = init_logger(__name__)


class RVVCPUWorker(RVVWorkerBase):
    rvv_profile = QWEN36

    def get_mtp_metrics(self):
        get_metrics = getattr(self.model_runner, "get_mtp_metrics", None)
        return get_metrics() if get_metrics is not None else None

    def reload_weights(self, *args, **kwargs) -> None:
        if self._rvv_calls.get("rvv_quantized_expert_layers"):
            raise ValueError("Restart the worker to reload quantized RVV experts")
        return super().reload_weights(*args, **kwargs)

    def load_model(self, *, load_dummy_weights: bool = False) -> None:
        quantization = rvv_expert_quantization()
        if quantization is not None and (
            load_dummy_weights
            or self.vllm_config.load_config.load_format not in ("auto", "safetensors")
            or self.vllm_config.speculative_config is not None
        ):
            raise ValueError(
                "RVV expert quantization requires BF16 Safetensors "
                "and speculative decoding disabled"
            )
        runtime = self.resolve_rvv_runtime(
            self.vllm_config, load_dummy_weights=load_dummy_weights
        )
        library = runtime.library
        router_path = runtime.router
        default_kernel = "1" if runtime.optimized else "0"
        cache = self.vllm_config.cache_config
        state_dtype = cache.mamba_ssm_cache_dtype
        if state_dtype == "auto":
            state_dtype = cache.mamba_cache_dtype
        options = RVVDefaults.resolve(
            library,
            optimized=runtime.optimized,
            fp32_state=state_dtype == "float32",
            aligned=cache.mamba_cache_mode == "align",
        )
        fuse_decoder = options.decoder and quantization is None
        compact_gate = options.gate and quantization is None
        compact_down = options.down and quantization is None
        compact_moe = compact_gate or compact_down
        blocked_state = options.blocked
        prefill_checkpoints = options.checkpoints
        if fuse_decoder and not router_path:
            raise ValueError("RVV_DECODER_LAYER requires RVV_MOE_ROUTER_LIBRARY")
        scheduler = self.vllm_config.scheduler_config
        # Size GDN scratch for the scheduled prefill, including cold requests.
        prefill_workspace_tokens = (
            scheduler.max_num_scheduled_tokens or scheduler.max_num_batched_tokens
        )
        with self._runtime_hooks() as runtime_hooks:
            pacc = None
            if runtime.pacc is not None:
                from .rvv_pacc_backend import PACCLinearBackend

                pacc = PACCLinearBackend(
                    runtime.pacc,
                    self._rvv_calls,
                    offload_moe=quantization is None
                    and os.environ.get("RVV_PACC_MOE", "1" if compact_down else "0")
                    == "1",
                    cpu_library=library,
                )
                runtime_hooks.callback(pacc.close)
                w2_cache_mib = int(os.environ.get("RVV_PACC_W2_CACHE_MIB", "0"))
                if w2_cache_mib:
                    pacc.configure_w2_cache(
                        self.model_config.get_total_num_hidden_layers(), w2_cache_mib
                    )
                logger.info("Qwen3.6 PACC BF16 projections enabled on four devices")
            gdn_state = nullcontext
            if blocked_state:
                gdn_state = runtime_hooks.enter_context(
                    gdn_blocked_state_dispatch(
                        library, self._rvv_calls, self.vllm_config
                    )
                )
            codec = expert_quantizer = None
            retained_moe = bounded_moe = None
            if quantization is not None:
                from .rvv_quantized_experts import QuantizedExperts

                expert_quantizer = QuantizedExperts(
                    library, quantization, self._rvv_calls
                )
            else:
                if compact_moe or os.environ.get("RVV_EXPERT_CODEC") == "1":
                    from .rvv_moe_codec import ExpertCodec

                    codec = ExpertCodec(
                        library,
                        self._rvv_calls,
                        compact_gate=compact_gate,
                        compact_down=compact_down,
                    )
                    runtime_hooks.enter_context(codec.prepare_weights())
                (
                    fused_moe_prefill,
                    retained_routed,
                    retained_bounds,
                ) = runtime_hooks.enter_context(
                    moe_dispatch(
                        library,
                        self._rvv_calls,
                        packed_prefill=compact_moe
                        or os.environ.get("RVV_PACKED_MOE") == "1",
                        codec=codec,
                        pacc=pacc,
                    )
                )
                if router_path or os.environ.get("RVV_DIRECT_MOE") == "1":
                    (
                        moe_bindings,
                        retained_moe,
                        bounded_moe,
                    ) = runtime_hooks.enter_context(
                        moe_decode_dispatch(
                            library,
                            self._rvv_calls,
                            router_path=router_path,
                            codec=codec,
                            fused_prefill=fused_moe_prefill,
                            retained_routed=retained_routed,
                            retained_bounds=retained_bounds,
                            pacc=pacc,
                        )
                    )
            if hasattr(library, "rvv_gdn_conv_bf16"):
                runtime_hooks.enter_context(
                    gdn_conv_dispatch(
                        library,
                        self._rvv_calls,
                        prefill_checkpoints=prefill_checkpoints,
                        prefill_workspace_tokens=prefill_workspace_tokens,
                    )
                )
            if hasattr(library, "rvv_gdn_recurrent_bf16"):
                runtime_hooks.enter_context(
                    gdn_recurrent_dispatch(
                        library,
                        self._rvv_calls,
                        prefill_checkpoints=prefill_checkpoints,
                        prefill_workspace_tokens=prefill_workspace_tokens,
                        pacc=pacc if blocked_state else None,
                    )
                )
            if os.environ.get("RVV_GDN_DECODE", default_kernel) == "1":
                runtime_hooks.enter_context(
                    gdn_decode_dispatch(library, self._rvv_calls)
                )
            gdn_bindings = None
            pair_projections: dict[tuple[Module, bool], int] | None = (
                {} if self.vllm_config.speculative_config is not None else None
            )
            if fuse_decoder or os.environ.get("RVV_GDN_LAYER", default_kernel) == "1":
                gdn_bindings = runtime_hooks.enter_context(
                    gdn_layer_dispatch(
                        library, self._rvv_calls, pair_projections=pair_projections
                    )
                )
            prepare_decoder = None
            if fuse_decoder:
                prepare_decoder = runtime_hooks.enter_context(
                    decoder_layer_dispatch(
                        library,
                        self._rvv_calls,
                        gdn_bindings,
                        moe_bindings,
                        codec=codec,
                        projection_codec=options.gdn_projection,
                        attention_projection_codec=options.attn_projection,
                        pair_projections=pair_projections,
                    )
                )
            if os.environ.get("RVV_ROPE", default_kernel) == "1":
                runtime_hooks.enter_context(rope_dispatch(library, self._rvv_calls))
            expert_weights: AbstractContextManager[None] = nullcontext()
            if expert_quantizer is not None:
                expert_weights = expert_quantizer.load_model(
                    self.model_config.get_total_num_hidden_layers()
                )
            elif not load_dummy_weights and options.mmap:
                expert_weights = mmap_expert_weights(self.vllm_config, self._rvv_calls)
            with (
                model_dispatch(
                    library,
                    self._rvv_calls,
                    bf16_gemv=True,
                    lm_head_codec=options.lm_codec,
                    pacc=pacc,
                ),
                rms_norm_dispatch(library, self._rvv_calls),
                gdn_prefill_checkpoint_dispatch(self.vllm_config)
                if prefill_checkpoints
                else nullcontext(),
                expert_weights,
            ):
                super().load_model(load_dummy_weights=load_dummy_weights)
            if not HAS_TRITON:
                sampler = getattr(self.model_runner, "sampler", None)
                runtime_hooks.enter_context(sampling_dispatch(sampler, self._rvv_calls))
            if blocked_state:
                from vllm.v1.worker.cpu.model_states.mamba_hybrid import (
                    MambaHybridModelState,
                )

                model_state = getattr(self.model_runner, "model_state", None)
                if isinstance(model_state, MambaHybridModelState):
                    model_state.copy_state_batch = bind_gdn_state_batch_copy(
                        library, self._rvv_calls
                    )
            if not load_dummy_weights and options.greedy:
                from .rvv_lm_head_greedy import greedy_lm_head_dispatch

                runtime_hooks.enter_context(
                    greedy_lm_head_dispatch(library, self.model_runner, self._rvv_calls)
                )
            if prepare_decoder is not None:
                prepare_decoder(self.get_model())
            if pacc is not None and fuse_decoder:
                from .rvv_final_prefill import final_prefill_dispatch

                runtime_hooks.enter_context(
                    final_prefill_dispatch(
                        self.model_runner,
                        library,
                        self._rvv_calls,
                        retained_moe,
                        bounded_moe,
                    )
                )
            if pacc is not None and rvv_enabled("RVV_PACC_ATTN", True):
                from .rvv_pacc_attention import pacc_attention_dispatch

                runtime_hooks.enter_context(
                    pacc_attention_dispatch(pacc, self.vllm_config)
                )
        self._rvv_gdn_state = gdn_state
        calls = self._rvv_calls
        if quantization is not None:
            logger.info(
                "RVV %s online quantization stored %d bytes in %d routed MoE layers",
                quantization,
                calls["rvv_quantized_expert_bytes"],
                calls["rvv_quantized_expert_layers"],
            )
        logger.info(
            "RVV runtime: decoder=%s packed_layers=%d gate=%d down=%d "
            "blocked_state=%s checkpoints=%s prefix_cache=%s mmap_tensors=%d "
            "GDN_projection_bytes=%d attention_projection_bytes=%d "
            "LM_codec_bytes=%d greedy_bytes=%d PACC=%s",
            fuse_decoder,
            calls.get("rvv_moe_packed_layers", 0),
            calls.get("rvv_compact_packed_gate_layers", 0),
            calls.get("rvv_compact_packed_down_layers", 0),
            blocked_state,
            prefill_checkpoints,
            cache.enable_prefix_caching,
            calls.get("rvv_mmap_expert_tensors", 0),
            calls.get("rvv_gdn_projection_codec_bytes", 0),
            calls.get("rvv_attn_projection_codec_bytes", 0),
            calls.get("rvv_lm_head_codec_bytes", 0),
            calls.get("rvv_lm_head_greedy_bytes", 0),
            pacc is not None,
        )
        if pacc is not None:
            logger.info(
                "PACC packed BF16 projection weights: %d bytes",
                self._rvv_calls.get("pacc_bf16_weight_bytes", 0),
            )
        if "rvv_mmap_expert_tensors" in self._rvv_calls:
            logger.info(
                "RVV worker retained %d mapped tensors (%d bytes)",
                self._rvv_calls["rvv_mmap_expert_tensors"],
                self._rvv_calls["rvv_mmap_expert_bytes"],
            )
        if codec is not None:
            logger.info(
                "RVV expert codec stores %d bytes across %d layers",
                self._rvv_calls.get("rvv_moe_codec_bytes", 0),
                self._rvv_calls.get("rvv_moe_codec_layers", 0),
            )
        if compact_gate:
            logger.info(
                "RVV packed gate codec stores %d bytes across %d layers",
                self._rvv_calls.get("rvv_compact_packed_gate_bytes", 0),
                self._rvv_calls.get("rvv_compact_packed_gate_layers", 0),
            )
        if compact_down:
            logger.info(
                "RVV packed down codec saves %d bytes across %d layers",
                self._rvv_calls.get("rvv_compact_packed_down_saved_bytes", 0),
                self._rvv_calls.get("rvv_compact_packed_down_layers", 0),
            )
        if "rvv_gdn_projection_codec_bytes" in self._rvv_calls:
            logger.info(
                "RVV GDN projection codec stores %d bytes in %d matrices",
                self._rvv_calls["rvv_gdn_projection_codec_bytes"],
                self._rvv_calls["rvv_gdn_projection_codec_matrices"],
            )
