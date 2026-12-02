# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Compare CPU linear implementations on Qwen3-0.6B projection shapes."""

import argparse
import json
import os
import statistics
import time
from functools import partial
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--shape", type=int, nargs=3, action="append", metavar=("M", "K", "N")
    )
    parser.add_argument("--dtype", choices=("float32", "bfloat16"), default="float32")
    parser.add_argument(
        "--backend",
        nargs="+",
        choices=("onednn", "torch", "numpy", "rvv-gemv", "rvv-gemm"),
        default=["onednn", "torch"],
    )
    parser.add_argument("--iters", type=int, default=9)
    parser.add_argument("--rvv-library", type=Path)
    args = parser.parse_args()
    if "numpy" in args.backend and args.dtype != "float32":
        parser.error("The NumPy backend only supports float32")
    shapes = args.shape or [
        [1, 1024, 4096],
        [1, 2048, 1024],
        [1, 1024, 6144],
        [1, 3072, 1024],
        [4, 1024, 6144],
        [16, 1024, 6144],
        [32, 1024, 6144],
        [256, 1024, 6144],
        [1024, 1024, 6144],
        [1, 1024, 151936],
        [4, 1024, 151936],
        [16, 1024, 151936],
    ]
    if min(args.iters, *(min(shape) for shape in shapes)) < 1:
        parser.error("All dimensions and the iteration count must be positive")
    if (
        "rvv-gemv" in args.backend or "rvv-gemm" in args.backend
    ) and not args.rvv_library:
        parser.error("The RVV backends require --rvv-library")
    if "rvv-gemv" in args.backend and any(m != 1 for m, _, _ in shapes):
        parser.error("The rvv-gemv backend requires M=1")
    if "rvv-gemm" in args.backend and args.dtype != "bfloat16":
        parser.error("The rvv-gemm backend requires bfloat16")

    import torch

    from vllm import _cpu_ops

    if args.rvv_library:
        from benchmarks.kernels.cpu.rvv_linear_backend import RVVLinear, load_library

        library = load_library(args.rvv_library)

    dtype = getattr(torch, args.dtype)
    torch.manual_seed(0)

    with torch.inference_mode():
        for m, k, n in shapes:
            x = (torch.randn(m, k) * k**-0.5).to(dtype)
            weight = torch.randn(n, k, dtype=dtype)
            columns = torch.linspace(0, n - 1, steps=min(64, n)).long()
            reference = x.double() @ weight[columns].double().t()
            for backend in args.backend:
                start = time.perf_counter_ns()
                if backend == "onednn":
                    handler = _cpu_ops.create_onednn_mm(weight.t(), 32)
                    run = partial(_cpu_ops.onednn_mm, handler, x, None)
                elif backend == "torch":
                    run = partial(torch.nn.functional.linear, x, weight)
                elif backend == "numpy":
                    import numpy as np

                    run = partial(np.matmul, x.numpy(), weight.numpy().T)
                else:
                    linear = RVVLinear(library, weight, packed=backend == "rvv-gemm")
                    run = partial(linear, x)
                setup_ms = (time.perf_counter_ns() - start) / 1e6

                actual = torch.as_tensor(run())[:, columns].double()
                rounded_reference = reference.to(dtype).double()
                torch.testing.assert_close(
                    actual,
                    rounded_reference,
                    rtol=0.008 if dtype == torch.bfloat16 else 2e-4,
                    atol=3e-4 if dtype == torch.bfloat16 else 1e-5,
                )
                for _ in range(2):
                    run()
                elapsed_ms = []
                for _ in range(args.iters):
                    start = time.perf_counter_ns()
                    run()
                    elapsed_ms.append((time.perf_counter_ns() - start) / 1e6)
                median_ms = statistics.median(elapsed_ms)
                row = {
                    "m": m,
                    "k": k,
                    "n": n,
                    "dtype": args.dtype,
                    "backend": backend,
                    "torch_threads": torch.get_num_threads(),
                    "affinity": sorted(os.sched_getaffinity(0)),
                    "setup_ms": setup_ms,
                    "samples_ms": elapsed_ms,
                    "median_ms": median_ms,
                    "gflops": 2 * m * k * n / (median_ms * 1e6),
                    "weight_gb_s": k * n * dtype.itemsize / (median_ms * 1e6),
                    "sample_max_abs_error": (actual - rounded_reference)
                    .abs()
                    .max()
                    .item(),
                }
                print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
