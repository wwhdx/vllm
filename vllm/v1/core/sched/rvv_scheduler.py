# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from itertools import islice
from typing import Any, Literal

from vllm.v1.core.sched.interface import PauseState
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.core.sched.request_queue import SchedulingPolicy
from vllm.v1.core.sched.scheduler import Scheduler

MIN_LAYERED_PREFILL_TOKENS = 1024


class RVVPhaseScheduler(Scheduler):
    """Keep long prefill and token-at-a-time decode in separate forwards.

    Select with --scheduler-cls. The prefill schedule interval controls
    how many decode steps run between isolated prefill steps.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._separate_prefill = (
            self.need_mamba_block_aligned_split
            and self.scheduler_config.enable_chunked_prefill
            and not self.scheduler_config.async_scheduling
            and self.parallel_config.world_size == 1
            and self.parallel_config.data_parallel_size == 1
            and self.vllm_config.speculative_config is None
            and self.connector is None
            and self.ec_connector is None
            and self.aux_output_connector is None
            and self.policy == SchedulingPolicy.FCFS
        )
        self._decode_steps = 0
        self._retry_unrestricted = False
        self.layered_prefill_enabled = False

    def has_ready_decode(self) -> bool:
        return any(
            not request.is_prefill_chunk
            and not request.num_in_flight_tokens
            and request.num_tokens - request.num_computed_tokens == 1
            for request in self.running
        )

    def _has_long_prefill(self) -> bool:
        if any(
            request.is_prefill_chunk
            and request.num_prompt_tokens >= MIN_LAYERED_PREFILL_TOKENS
            for request in self.running
        ):
            return True
        slots = self.max_num_active_reqs - len(self.running)
        slots -= self.num_waiting_for_streaming_input
        if self.waiting and slots > 0:
            return (
                self.waiting.peek_request().num_prompt_tokens
                >= MIN_LAYERED_PREFILL_TOKENS
            )
        return False

    def _phase(self, throttle_prefills: bool) -> Literal["decode", "prefill"] | None:
        if (
            not self._separate_prefill
            or throttle_prefills
            or self._pause_state != PauseState.UNPAUSED
            or self._retry_unrestricted
        ):
            self._retry_unrestricted = False
            return None

        if not self.has_ready_decode():
            self._decode_steps = 0
            return None

        if not self._has_long_prefill():
            self._decode_steps = 0
            return None
        if self._decode_steps < self.local_prefill_interval:
            self._decode_steps += 1
            return "decode"
        self._decode_steps = 0
        return "prefill"

    def schedule(self, throttle_prefills: bool = False) -> SchedulerOutput:
        phase = self._phase(throttle_prefills)
        output = super().schedule(
            throttle_prefills,
            phase=phase,
            defer_prefill_cache=self.layered_prefill_enabled and phase == "prefill",
        )
        if phase is not None and not output.total_num_scheduled_tokens:
            self._retry_unrestricted = True
        return output


class RVVLayeredPrefillScheduler(RVVPhaseScheduler):
    """Run decode between layer groups of one isolated RVV prefill batch."""

    max_decode_gap_ns = 900_000_000

    def supports_layered_prefill(self) -> bool:
        return self._separate_prefill and not self.defer_block_free

    def _has_long_prefill(self) -> bool:
        if super()._has_long_prefill():
            return True
        if not self.layered_prefill_enabled:
            return False
        # A burst of short prompts can occupy the same forward as a long prompt.
        running_tokens = sum(
            max(0, request.num_prompt_tokens - request.num_computed_tokens)
            for request in self.running
            if request.is_prefill_chunk
        )
        slots = self.max_num_active_reqs - len(self.running)
        slots -= self.num_waiting_for_streaming_input
        waiting_tokens = sum(
            request.num_prompt_tokens for request in islice(self.waiting, max(0, slots))
        )
        return running_tokens + waiting_tokens >= MIN_LAYERED_PREFILL_TOKENS

    def can_yield_prefill(self, output: SchedulerOutput) -> bool:
        if (
            not output.defer_prefill_cache
            or output.total_num_scheduled_tokens < MIN_LAYERED_PREFILL_TOKENS
            or not self.has_ready_decode()
        ):
            return False
        return all(
            not request.resumable
            and not request.has_encoder_inputs
            and request.num_computed_tokens <= request.num_prompt_tokens
            for request in (self.requests[rid] for rid in output.num_scheduled_tokens)
        )

    def schedule_decode_between_layers(self) -> SchedulerOutput:
        # Skip admission and preemption while prefill owns its KV slots.
        return Scheduler.schedule(self, phase="decode")
