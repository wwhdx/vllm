# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Choose the RISC-V CPU worker and cache policy together, before cache sizing."""

from dataclasses import dataclass
from typing import TYPE_CHECKING

from vllm.logger import init_logger
from vllm.utils.rvv_defaults import rvv_enabled
from vllm.utils.rvv_profile import RVVProfile, supports_rvv_execution
from vllm.utils.rvv_qwen36 import QWEN36

if TYPE_CHECKING:
    from vllm.config import ModelConfig, ParallelConfig
    from vllm.engine.arg_utils import EngineArgs

logger = init_logger(__name__)

# Keep adapters lightweight. Worker classes are imported in the worker process.
RVV_PROFILES = (QWEN36,)


@dataclass(frozen=True)
class RVVPlan:
    profile: RVVProfile | None = None
    hybrid_cache: bool = False

    def configure_worker(
        self,
        model: "ModelConfig",
        parallel: "ParallelConfig",
        *,
        speculative: bool,
    ) -> None:
        if self.profile is None:
            return
        # The final parallel and speculative configs are created after the cache.
        if parallel.world_size_across_dp != 1 or speculative:
            raise ValueError(
                "RVV requires a single worker without speculative decoding"
            )
        if parallel.worker_cls == "auto":
            parallel.worker_cls = self.profile.worker_cls
            model.enforce_eager = True
            logger.info(
                "Using the bundled %s RVV worker in eager mode.", self.profile.name
            )


def _supports_execution(args: "EngineArgs") -> bool:
    # --spec-* shorthand is folded into speculative_config later.
    return supports_rvv_execution(
        world_size=(
            args.tensor_parallel_size
            * args.pipeline_parallel_size
            * args.prefill_context_parallel_size
            * args.data_parallel_size
        ),
        speculative=any(
            v is not None
            for v in (
                args.speculative_config,
                args.spec_method,
                args.spec_model,
                args.spec_tokens,
            )
        ),
        kv_transfer=args.kv_transfer_config is not None,
        lora=args.enable_lora,
    )


def resolve_rvv_plan(
    args: "EngineArgs",
    model: "ModelConfig",
    *,
    profiles: tuple[RVVProfile, ...] = RVV_PROFILES,
) -> RVVPlan:
    """Resolve after applying the model's chunked prefill and prefix cache defaults."""
    cache_requested = rvv_enabled("RVV_HYBRID_CACHE_PROBE", True)
    auto = args.worker_cls == "auto"
    candidates = [p for p in profiles if auto or args.worker_cls == p.worker_cls]
    matches = [p for p in candidates if p.matches(model)]
    if len(matches) != 1:
        if not auto and candidates:
            if len(candidates) == 1:
                raise ValueError(
                    f"{args.worker_cls} requires the {candidates[0].name} profile"
                )
            raise ValueError(f"No unique RVV profile for {args.worker_cls}")
        logger.debug(
            "Skipping bundled RVV worker with %d matching profiles.", len(matches)
        )
        return RVVPlan()

    profile = matches[0]
    if not auto and not args.enforce_eager:
        raise ValueError(f"The {profile.name} RVV worker requires --enforce-eager")
    if not _supports_execution(args):
        if not auto:
            raise ValueError(
                "RVV requires one worker without speculation, KV transfer or LoRA"
            )
        logger.debug("Unsupported execution settings for the bundled RVV worker.")
        return RVVPlan()

    if args.enforce_eager is False or args.compilation_config.mode is not None:
        logger.debug("Skipping bundled RVV defaults due to compilation settings.")
        return RVVPlan()
    if not profile.bundled_available():
        logger.debug("Bundled %s RVV libraries or hardware unavailable.", profile.name)
        return RVVPlan()

    hybrid_cache = bool(
        profile.hybrid_cache
        and cache_requested
        and args.enable_chunked_prefill
        and args.enable_prefix_caching
    )
    return RVVPlan(profile, hybrid_cache)
