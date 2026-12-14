# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Eager CPU worker for the Qwen3.6 RVV backend."""

import os
from contextlib import ExitStack, nullcontext
from pathlib import Path
from time import perf_counter_ns
from typing import TYPE_CHECKING, cast

from vllm.logger import init_logger
from vllm.utils.rvv_defaults import RVVDefaults, pacc_enabled, rvv_enabled
from vllm.utils.rvv_qwen36 import (
    bundled_qwen36_library_paths,
    supports_qwen36_rvv_hardware,
    supports_qwen36_rvv_model,
)
from vllm.v1.worker.cpu_worker import CPUWorker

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
from .rvv_linear_backend import load_library, model_dispatch, rms_norm_dispatch
from .rvv_mmap_experts import mmap_expert_weights
from .rvv_moe_backend import moe_decode_dispatch, moe_dispatch
from .rvv_rope_backend import rope_dispatch
from .rvv_sampling_backend import sampling_dispatch

if TYPE_CHECKING:
    from vllm.v1.worker.cpu.standalone_model_runner import StandaloneCPUModelRunner

logger = init_logger(__name__)


class RVVCPUWorker(CPUWorker):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._rvv_hooks = ExitStack()
        self._rvv_gdn_state = nullcontext
        self._rvv_calls: dict[str, int] = {}

    def load_model(self, *, load_dummy_weights: bool = False) -> None:
        if not self.model_config.enforce_eager:
            raise ValueError("The Qwen3.6 RVV worker requires --enforce-eager")
        bundled_library, bundled_router = bundled_qwen36_library_paths()
        library_override = os.environ.get("RVV_CPU_LIBRARY")
        if library_override is None and not supports_qwen36_rvv_hardware(
            bundled_library
        ):
            raise RuntimeError(
                "The bundled Qwen3.6 RVV library requires VLEN 128, Zvbb, and Zvfbfwma"
            )
        library = load_library(
            bundled_library if library_override is None else Path(library_override)
        )
        router_path = os.environ.get("RVV_MOE_ROUTER_LIBRARY")
        use_bundled_router = router_path is None and bundled_router.is_file()
        if use_bundled_router:
            router_path = str(bundled_router)
        default_kernel = (
            "1"
            if library_override is None
            and use_bundled_router
            and supports_qwen36_rvv_model(self.model_config)
            else "0"
        )
        config = self.vllm_config
        cache = config.cache_config
        state_dtype = cache.mamba_ssm_cache_dtype
        if state_dtype == "auto":
            state_dtype = cache.mamba_cache_dtype
        optimized = (
            default_kernel == "1"
            and not load_dummy_weights
            and config.parallel_config.world_size_across_dp == 1
            and config.speculative_config is None
            and config.kv_transfer_config is None
            and config.lora_config is None
        )
        options = RVVDefaults.resolve(
            library,
            optimized=optimized,
            fp32_state=state_dtype == "float32",
            aligned=cache.mamba_cache_mode == "align",
        )
        fuse_decoder = options.decoder
        compact_gate = options.gate
        compact_down = options.down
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
        self._rvv_hooks.close()
        self._rvv_gdn_state = nullcontext
        self._rvv_calls.clear()
        with ExitStack() as runtime_hooks:
            pacc = None
            path = Path(
                os.environ.get(
                    "RVV_PACC_LIBRARY",
                    str(bundled_library.with_name("rvv_qwen36_pacc.so")),
                )
            )
            if pacc_enabled(path, optimized=optimized):
                from .rvv_pacc_backend import PACCLinearBackend

                if not supports_qwen36_rvv_model(self.model_config):
                    raise ValueError(
                        "The PACC backend requires the Qwen3.6 BF16 profile"
                    )
                if self.vllm_config.parallel_config.world_size_across_dp != 1:
                    raise ValueError("The PACC backend requires a single worker")
                pacc = PACCLinearBackend(
                    path,
                    self._rvv_calls,
                    offload_moe=os.environ.get(
                        "RVV_PACC_MOE", "1" if compact_down else "0"
                    )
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
            codec = None
            if compact_moe or os.environ.get("RVV_EXPERT_CODEC") == "1":
                from .rvv_moe_codec import ExpertCodec

                codec = ExpertCodec(
                    library,
                    self._rvv_calls,
                    compact_gate=compact_gate,
                    compact_down=compact_down,
                )
                runtime_hooks.enter_context(codec.prepare_weights())
            runtime_hooks.enter_context(sampling_dispatch(self._rvv_calls))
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
            retained_moe = bounded_moe = None
            if router_path or os.environ.get("RVV_DIRECT_MOE") == "1":
                moe_bindings, retained_moe, bounded_moe = runtime_hooks.enter_context(
                    moe_decode_dispatch(
                        library,
                        self._rvv_calls,
                        router_path=Path(router_path) if router_path else None,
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
            if fuse_decoder or os.environ.get("RVV_GDN_LAYER", default_kernel) == "1":
                gdn_bindings = runtime_hooks.enter_context(
                    gdn_layer_dispatch(library, self._rvv_calls)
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
                    )
                )
            if os.environ.get("RVV_ROPE", default_kernel) == "1":
                runtime_hooks.enter_context(rope_dispatch(library, self._rvv_calls))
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
                mmap_expert_weights(self.vllm_config, self._rvv_calls)
                if not load_dummy_weights and options.mmap
                else nullcontext(),
            ):
                super().load_model(load_dummy_weights=load_dummy_weights)
            if blocked_state:
                from vllm.v1.worker.cpu.model_states.mamba_hybrid import (
                    MambaHybridModelState,
                )

                model_state = getattr(self.model_runner, "model_state", None)
                if isinstance(model_state, MambaHybridModelState):
                    model_state.copy_state_batch = bind_gdn_state_batch_copy(
                        library, self._rvv_calls
                    )
            if (
                not load_dummy_weights
                and options.greedy
                and supports_qwen36_rvv_model(self.model_config)
            ):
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
            self._rvv_hooks = runtime_hooks.pop_all()
            self._rvv_gdn_state = gdn_state
        calls = self._rvv_calls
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

    def execute_model(self, scheduler_output):
        with self._rvv_gdn_state():
            return super().execute_model(scheduler_output)

    def supports_layered_prefill(self) -> bool:
        supports = getattr(self.model_runner, "supports_layered_prefill", None)
        return supports is not None and supports()

    @property
    def _layered_runner(self) -> "StandaloneCPUModelRunner":
        # Only the standalone runner advertises layered prefill support.
        return cast("StandaloneCPUModelRunner", self.model_runner)

    def start_layered_prefill(self, scheduler_output, budget_ns: int) -> bool:
        start = perf_counter_ns()
        with self._rvv_gdn_state():
            self.model_runner.execute_model(scheduler_output, layered_prefill=True)
            if budget_ns:
                budget_ns = max(1, budget_ns - (perf_counter_ns() - start))
            return self._layered_runner.advance_layered_prefill(budget_ns)

    def advance_layered_prefill(self, budget_ns: int) -> bool:
        with self._rvv_gdn_state():
            return self._layered_runner.advance_layered_prefill(budget_ns)

    def discard_layered_prefill(self) -> None:
        self._layered_runner.discard_layered_prefill()

    def get_pacc_counters(self) -> dict[str, int]:
        return {
            name: count
            for name, count in self._rvv_calls.items()
            if name.startswith("pacc_")
        }

    def shutdown(self) -> None:
        try:
            super().shutdown()
        finally:
            self._rvv_hooks.close()
            logger.info("RVV kernel calls on worker %d: %s", self.rank, self._rvv_calls)
