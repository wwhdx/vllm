# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from collections import deque
from statistics import median
from time import perf_counter_ns
from typing import TYPE_CHECKING

from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.core.sched.rvv_scheduler import RVVLayeredPrefillScheduler

if TYPE_CHECKING:
    from vllm.v1.engine import EngineCoreOutputs
    from vllm.v1.engine.core import EngineCore


def _worker_supports_layered_prefill(worker) -> bool:
    supports = getattr(worker, "supports_layered_prefill", None)
    return supports is not None and supports()


def create_layered_prefill(core: "EngineCore") -> "LayeredPrefillExecutor | None":
    scheduler = core.scheduler
    if (
        not isinstance(scheduler, RVVLayeredPrefillScheduler)
        or not scheduler.supports_layered_prefill()
        or core.is_pooling_model
        or core.is_mm_encoder_only
    ):
        return None
    if core.collective_rpc(_worker_supports_layered_prefill) != [True]:
        return None
    scheduler.layered_prefill_enabled = True
    return LayeredPrefillExecutor(scheduler)


class LayeredPrefillExecutor:
    """Keep one prepared prefill batch live while regular decode steps run."""

    def __init__(self, scheduler: RVVLayeredPrefillScheduler):
        self.scheduler = scheduler
        self.output: SchedulerOutput | None = None
        self._aborted: set[str] = set()
        self._prefill_ns = 0
        self._decode_blocked = False
        self._decode_ns: deque[int] = deque(maxlen=5)

    def defer_aborts(self, core: "EngineCore", request_ids: list[str]) -> list[str]:
        if self.output is None:
            return request_ids
        active = self.output.num_scheduled_tokens.keys()
        self._aborted.update(active & request_ids)
        immediate = [rid for rid in request_ids if rid not in active]
        if self._aborted.issuperset(active):
            immediate.extend(self._aborted)
            self.discard(core)
        return immediate

    def discard(self, core: "EngineCore") -> None:
        if self.output is not None:
            core.collective_rpc("discard_layered_prefill")
            self.output = None
        self._aborted.clear()

    def step(
        self, core: "EngineCore", new_output: SchedulerOutput | None = None
    ) -> tuple[dict[int, "EngineCoreOutputs"], bool]:
        if new_output is not None:
            assert self.output is None
            self.output = new_output
            self._prefill_ns = 0
            self._decode_blocked = False

        output = self.output
        assert output is not None
        budget_ns = 0
        if not self._decode_blocked and self.scheduler.has_ready_decode():
            decode_ns = int(median(self._decode_ns)) if self._decode_ns else 160_000_000
            budget_ns = max(
                1, self.scheduler.max_decode_gap_ns - decode_ns - 20_000_000
            )

        start = perf_counter_ns()
        with core.log_error_detail(output):
            if new_output is not None:
                (done,) = core.collective_rpc(
                    "start_layered_prefill", args=(output, budget_ns)
                )
            else:
                (done,) = core.collective_rpc(
                    "advance_layered_prefill", args=(budget_ns,)
                )
        self._prefill_ns += perf_counter_ns() - start

        if done:
            start = perf_counter_ns()
            with (
                core.capture_iteration_details(output) as iteration_details,
                core.log_error_detail(output),
            ):
                grammar = self.scheduler.get_grammar_bitmask(output)
                model_output = core.model_executor.sample_tokens(grammar)
            self._prefill_ns += perf_counter_ns() - start
            if iteration_details is not None:
                iteration_details.elapsed_ms = self._prefill_ns / 1e6
            self.output = None
            if self._aborted:
                core.abort_requests(list(self._aborted))
                self._aborted.clear()
            return core._commit_scheduled_step(output, model_output, iteration_details)

        core._process_aborts_queue()
        if self.output is None:
            return {}, True
        start = perf_counter_ns()
        decode_output = self.scheduler.schedule_decode_between_layers()
        outputs, executed = core._execute_scheduled_step(decode_output)
        if executed:
            self._decode_ns.append(perf_counter_ns() - start)
        else:
            # A decoder could have finished, aborted, or run out of free KV.
            self._decode_blocked = True
        return outputs, True
