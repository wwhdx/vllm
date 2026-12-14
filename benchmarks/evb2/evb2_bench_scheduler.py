# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Phase isolation for the synchronous, fixed-group EVB2 offline benchmark."""

from vllm.v1.core.sched.interface import PauseState
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.core.sched.scheduler import Scheduler


class PhaseScheduler(Scheduler):
    """Hold completed prompts until all other sequences have their KV."""

    def schedule(self, throttle_prefills: bool = False, **kwargs) -> SchedulerOutput:
        if kwargs:
            raise ValueError("PhaseScheduler controls the phase of each benchmark step")
        running, waiting = self.get_request_counts()
        if self.pause_state != PauseState.UNPAUSED or not (running or waiting):
            return super().schedule(throttle_prefills)

        prefill = waiting or any(r.is_prefill_chunk for r in self.running)
        output = super().schedule(phase="prefill" if prefill else "decode")
        # A phase barrier cannot make progress by evicting another lane.
        if not output.total_num_scheduled_tokens:
            raise RuntimeError(
                "EVB2 phase benchmark stalled. Check the batch and KV cache budgets."
            )
        if not prefill and (
            len(output.num_scheduled_tokens) != running
            or any(n != 1 for n in output.num_scheduled_tokens.values())
        ):
            raise RuntimeError("Expected one decode token for every active sequence")
        return output
