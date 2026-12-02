# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Run the RVV BF16 kernels in an opt-in CPU worker."""

import os
from contextlib import ExitStack
from pathlib import Path

from vllm.logger import init_logger
from vllm.v1.worker.cpu_worker import CPUWorker

from .rvv_linear_backend import load_library, model_dispatch, rms_norm_dispatch
from .rvv_moe_backend import moe_decode_dispatch, moe_dispatch

logger = init_logger(__name__)


class RVVCPUWorker(CPUWorker):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._rvv_hooks = ExitStack()
        self._rvv_calls: dict[str, int] = {}

    def load_model(self, *, load_dummy_weights: bool = False) -> None:
        if not self.model_config.enforce_eager:
            raise ValueError("The RVV benchmark worker requires --enforce-eager")
        library = load_library(Path(os.environ["RVV_CPU_LIBRARY"]))
        router_path = os.environ.get("RVV_MOE_ROUTER_LIBRARY")
        self._rvv_hooks.close()
        self._rvv_calls.clear()
        with ExitStack() as hooks:
            hooks.enter_context(
                moe_dispatch(
                    library,
                    self._rvv_calls,
                    packed_prefill=os.environ.get("RVV_PACKED_MOE") == "1",
                )
            )
            if router_path or os.environ.get("RVV_DIRECT_MOE") == "1":
                hooks.enter_context(
                    moe_decode_dispatch(
                        library,
                        self._rvv_calls,
                        router_path=Path(router_path) if router_path else None,
                    )
                )
            with (
                model_dispatch(library, self._rvv_calls, bf16_gemv=True),
                rms_norm_dispatch(library, self._rvv_calls),
            ):
                super().load_model(load_dummy_weights=load_dummy_weights)
            self._rvv_hooks = hooks.pop_all()
        logger.info(
            "RVV benchmark worker loaded the model with %d packed MoE layers",
            self._rvv_calls.get("rvv_moe_packed_layers", 0),
        )
