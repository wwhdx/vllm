# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Compatibility import for benchmark commands that specify the RVV worker."""

from vllm.v1.worker.cpu.rvv.rvv_worker import RVVCPUWorker

__all__ = ["RVVCPUWorker"]
