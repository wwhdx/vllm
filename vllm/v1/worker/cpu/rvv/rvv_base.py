# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Worker-side checks and hook lifetime shared by RVV model adapters."""

import ctypes
import os
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager, nullcontext
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter_ns
from typing import TYPE_CHECKING, ClassVar, cast

from vllm.logger import init_logger
from vllm.utils.rvv_defaults import pacc_enabled
from vllm.utils.rvv_profile import (
    RVVProfile,
    is_rvv_mtp_speculation,
    supports_rvv_execution,
    supports_rvv_hardware,
)
from vllm.v1.worker.cpu_worker import CPUWorker

from .rvv_linear_backend import load_library

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.v1.worker.cpu.standalone_model_runner import StandaloneCPUModelRunner

logger = init_logger(__name__)


@dataclass(frozen=True)
class RVVRuntime:
    library: ctypes.CDLL
    router: Path | None
    pacc: Path | None
    optimized: bool


class RVVWorkerBase(CPUWorker):
    """Subclasses bind their profile's kernels during load_model."""

    rvv_profile: ClassVar[RVVProfile]

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._rvv_hooks = ExitStack()
        self._rvv_gdn_state = nullcontext
        self._rvv_calls: dict[str, int] = {}

    @classmethod
    def resolve_rvv_runtime(
        cls, config: "VllmConfig", *, load_dummy_weights: bool
    ) -> RVVRuntime:
        """Recheck model and device constraints in the worker process."""
        profile = cls.rvv_profile
        if not profile.matches(config.model_config):
            raise ValueError(f"The RVV worker requires the {profile.name} profile")
        if not config.model_config.enforce_eager:
            raise ValueError(f"The {profile.name} RVV worker requires --enforce-eager")
        spec = config.speculative_config
        spec_model = getattr(spec, "model", None) if spec is not None else None
        target_model = getattr(config.model_config, "model", None)
        target_weights = getattr(config.model_config, "model_weights", None)
        if spec_model in (target_model, target_weights):
            spec_model = None
        mtp = spec is not None and is_rvv_mtp_speculation(
            speculative_method=spec.method,
            num_speculative_tokens=spec.num_speculative_tokens,
            async_scheduling=bool(config.scheduler_config.async_scheduling),
            speculative_model=spec_model,
        )
        if not supports_rvv_execution(
            world_size=config.parallel_config.world_size_across_dp,
            speculative=spec is not None,
            speculative_method=spec.method if spec is not None else None,
            num_speculative_tokens=(
                spec.num_speculative_tokens if spec is not None else None
            ),
            speculative_model=spec_model,
            async_scheduling=bool(config.scheduler_config.async_scheduling),
            kv_transfer=config.kv_transfer_config is not None,
            lora=config.lora_config is not None,
        ):
            raise ValueError(
                "RVV requires one worker without KV transfer or LoRA, and "
                "only MTP with num_speculative_tokens=1 under synchronous "
                "scheduling is supported for speculation"
            )

        override = os.environ.get("RVV_CPU_LIBRARY")
        if override is None and not supports_rvv_hardware(profile.library):
            raise RuntimeError(
                f"Bundled {profile.name} requires VLEN 128, Zvbb and Zvfbfwma"
            )
        bundled = profile.has_bundled_libraries()
        prefix = config.cache_config.enable_prefix_caching
        chunked = config.scheduler_config.enable_chunked_prefill
        if mtp:
            if prefix or config.cache_config.mamba_cache_mode == "align":
                raise ValueError(
                    "MTP requires prefix caching and GDN boundary checkpoints "
                    "to be disabled for this RVV worker"
                )
        elif prefix != chunked:
            raise ValueError("Incompatible cache settings for this RVV worker")
        if prefix and not (profile.hybrid_cache and bundled):
            raise ValueError("Incompatible cache settings for this RVV worker")

        router = profile.router
        if router is not None:
            if "RVV_MOE_ROUTER_LIBRARY" in os.environ:
                router = Path(os.environ["RVV_MOE_ROUTER_LIBRARY"])
            elif not router.is_file():
                router = None
        optimized = bundled and not load_dummy_weights
        pacc = profile.pacc
        if pacc is not None:
            pacc = Path(os.environ.get("RVV_PACC_LIBRARY", str(pacc)))
            if not pacc_enabled(pacc, optimized=optimized):
                pacc = None
        library = load_library(profile.library if override is None else Path(override))
        return RVVRuntime(library, router, pacc, optimized)

    @contextmanager
    def _runtime_hooks(self) -> Iterator[ExitStack]:
        """Roll back partial installations and retain hooks only after a full load."""
        self._rvv_hooks.close()
        self._rvv_gdn_state = nullcontext
        self._rvv_calls.clear()
        with ExitStack() as hooks:
            yield hooks
            self._rvv_hooks = hooks.pop_all()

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
