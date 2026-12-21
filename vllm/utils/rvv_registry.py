# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Choose the RISC-V CPU worker and cache policy together, before cache sizing."""

from dataclasses import dataclass
from typing import TYPE_CHECKING

from vllm.logger import init_logger
from vllm.utils.rvv_defaults import rvv_enabled
from vllm.utils.rvv_profile import (
    RVVProfile,
    is_rvv_mtp_speculation,
    supports_rvv_execution,
)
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
    mtp: bool = False

    def configure_worker(
        self,
        model: "ModelConfig",
        parallel: "ParallelConfig",
        *,
        speculative: bool,
        speculative_config=None,
        async_scheduling: bool = False,
    ) -> None:
        if self.profile is None:
            return
        # The final parallel and speculative configs are created after the cache.
        if parallel.world_size_across_dp != 1:
            raise ValueError("RVV requires a single worker")
        if speculative:
            if speculative_config is None:
                if not self.mtp:
                    raise ValueError(
                        "RVV requires a single worker without speculative decoding"
                    )
            elif not is_rvv_mtp_speculation(
                speculative_method=speculative_config.method,
                num_speculative_tokens=speculative_config.num_speculative_tokens,
                async_scheduling=async_scheduling,
                speculative_model=(
                    None
                    if getattr(speculative_config, "model", None)
                    in (
                        getattr(model, "model", None),
                        getattr(model, "model_weights", None),
                    )
                    else getattr(speculative_config, "model", None)
                ),
            ):
                raise ValueError(
                    "RVV speculative decoding requires method='mtp' with "
                    "num_speculative_tokens=1 and synchronous scheduling"
                )
            if not self.mtp and self.hybrid_cache:
                # A plan resolved with the hybrid prefix cache cannot switch
                # to MTP later, because MTP requires prefix caching disabled.
                raise ValueError(
                    "The RVV hybrid-cache plan cannot enable MTP speculation"
                )
        if parallel.worker_cls == "auto":
            parallel.worker_cls = self.profile.worker_cls
            model.enforce_eager = True
            logger.info(
                "Using the bundled %s RVV worker in eager mode.", self.profile.name
            )


def _speculative_settings(
    args: "EngineArgs",
) -> tuple[bool, str | None, int | None, str | None, bool]:
    spec = args.speculative_config
    if isinstance(spec, str):
        import json

        spec = json.loads(spec)
    spec = spec or {}
    method = args.spec_method if args.spec_method is not None else spec.get("method")
    tokens = (
        args.spec_tokens
        if args.spec_tokens is not None
        else spec.get("num_speculative_tokens")
    )
    model = args.spec_model if args.spec_model is not None else spec.get("model")
    if model is not None and model == args.model:
        model = None
    present = any(
        v is not None
        for v in (
            args.speculative_config,
            args.spec_method,
            args.spec_model,
            args.spec_tokens,
        )
    )
    async_scheduling = bool(args.async_scheduling)
    return present, method, tokens, model, async_scheduling


def _supports_execution(args: "EngineArgs") -> bool:
    # --spec-* shorthand is folded into speculative_config later.
    speculative, method, tokens, model, async_scheduling = _speculative_settings(args)
    return supports_rvv_execution(
        world_size=(
            args.tensor_parallel_size
            * args.pipeline_parallel_size
            * args.prefill_context_parallel_size
            * args.data_parallel_size
        ),
        speculative=speculative,
        speculative_method=method,
        num_speculative_tokens=tokens,
        speculative_model=model,
        async_scheduling=async_scheduling,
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

    speculative, method, tokens, model, async_scheduling = _speculative_settings(args)
    mtp = bool(
        speculative
        and is_rvv_mtp_speculation(
            speculative_method=method,
            num_speculative_tokens=tokens,
            async_scheduling=async_scheduling,
            speculative_model=model,
        )
    )
    # The first MTP stage disables prefix caching and GDN boundary
    # checkpoints. Keep chunked prefill available for long prompts.
    hybrid_cache = bool(
        not mtp
        and profile.hybrid_cache
        and cache_requested
        and args.enable_chunked_prefill
        and args.enable_prefix_caching
    )
    return RVVPlan(profile, hybrid_cache, mtp)
