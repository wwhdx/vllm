# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Opt-in eager CPU worker for serving with the RVV benchmark kernels."""

import os
from contextlib import ExitStack, nullcontext
from pathlib import Path

from vllm.logger import init_logger
from vllm.utils.rvv_qwen36 import (
    bundled_qwen36_library_paths,
    supports_qwen36_rvv_hardware,
    supports_qwen36_rvv_model,
)
from vllm.v1.worker.cpu_worker import CPUWorker

from .rvv_decoder_backend import decoder_layer_dispatch
from .rvv_gdn_conv_backend import gdn_conv_dispatch
from .rvv_gdn_recurrent_backend import (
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

logger = init_logger("vllm.benchmarks.rvv_worker")


class RVVCPUWorker(CPUWorker):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._rvv_hooks = ExitStack()
        self._rvv_gdn_state = nullcontext
        self._rvv_calls: dict[str, int] = {}

    def load_model(self, *, load_dummy_weights: bool = False) -> None:
        if not self.model_config.enforce_eager:
            raise ValueError("The RVV benchmark worker requires --enforce-eager")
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
        fuse_decoder = os.environ.get("RVV_DECODER_LAYER") == "1"
        compact_gate = os.environ.get("RVV_PACKED_GATE_CODEC") == "1"
        compact_down = os.environ.get("RVV_PACKED_DOWN_CODEC") == "1"
        compact_moe = compact_gate or compact_down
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
        blocked_state = os.environ.get("RVV_GDN_BLOCKED_STATE") == "1"
        prefill_checkpoints = os.environ.get("RVV_GDN_PREFILL_CHECKPOINT") == "1"
        if prefill_checkpoints and (
            not blocked_state or not hasattr(library, "rvv_gdn_recurrent_bf16")
        ):
            raise ValueError(
                "RVV GDN prefill checkpoints require blocked RVV GDN state"
            )
        if fuse_decoder and not router_path:
            raise ValueError("RVV_DECODER_LAYER requires RVV_MOE_ROUTER_LIBRARY")
        prefill_workspace_tokens = None
        if prefill_checkpoints:
            # Reuse GDN scratch for wide prefills up to the scheduler's token budget.
            scheduler = self.vllm_config.scheduler_config
            prefill_workspace_tokens = (
                scheduler.max_num_scheduled_tokens or scheduler.max_num_batched_tokens
            )
        self._rvv_hooks.close()
        self._rvv_gdn_state = nullcontext
        self._rvv_calls.clear()
        with ExitStack() as runtime_hooks:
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
            runtime_hooks.enter_context(
                moe_dispatch(
                    library,
                    self._rvv_calls,
                    packed_prefill=compact_moe
                    or os.environ.get("RVV_PACKED_MOE") == "1",
                    codec=codec,
                )
            )
            if router_path or os.environ.get("RVV_DIRECT_MOE") == "1":
                moe_bindings = runtime_hooks.enter_context(
                    moe_decode_dispatch(
                        library,
                        self._rvv_calls,
                        router_path=Path(router_path) if router_path else None,
                        codec=codec,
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
            if fuse_decoder:
                runtime_hooks.enter_context(
                    decoder_layer_dispatch(
                        library,
                        self._rvv_calls,
                        gdn_bindings,
                        moe_bindings,
                        codec=codec,
                    )
                )
            if os.environ.get("RVV_ROPE", default_kernel) == "1":
                runtime_hooks.enter_context(rope_dispatch(library, self._rvv_calls))
            with (
                model_dispatch(
                    library,
                    self._rvv_calls,
                    bf16_gemv=True,
                    lm_head_codec=os.environ.get("RVV_LM_HEAD_CODEC") == "1",
                ),
                rms_norm_dispatch(library, self._rvv_calls),
                gdn_prefill_checkpoint_dispatch(self.vllm_config)
                if prefill_checkpoints
                else nullcontext(),
                mmap_expert_weights(self.vllm_config, self._rvv_calls)
                if not load_dummy_weights and os.environ.get("RVV_MMAP_EXPERTS") == "1"
                else nullcontext(),
            ):
                super().load_model(load_dummy_weights=load_dummy_weights)
            self._rvv_hooks = runtime_hooks.pop_all()
            self._rvv_gdn_state = gdn_state
        logger.info(
            "RVV benchmark worker loaded the model with %d packed MoE layers",
            self._rvv_calls.get("rvv_moe_packed_layers", 0),
        )
        if self._rvv_gdn_state is not nullcontext:
            logger.info("RVV benchmark worker uses blocked FP32 GDN state")
        if "rvv_mmap_expert_tensors" in self._rvv_calls:
            logger.info(
                "RVV benchmark worker retained %d mapped tensors (%d bytes)",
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

    def execute_model(self, scheduler_output):
        with self._rvv_gdn_state():
            return super().execute_model(scheduler_output)

    def shutdown(self) -> None:
        try:
            super().shutdown()
        finally:
            self._rvv_hooks.close()
            logger.info("RVV kernel calls on worker %d: %s", self.rank, self._rvv_calls)
