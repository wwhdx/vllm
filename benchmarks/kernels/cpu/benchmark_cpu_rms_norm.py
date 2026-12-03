# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Measure the RVV BF16 RMSNorm prototype against vLLM's native CPU path."""

import argparse
import json
import statistics
import time
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rvv-library", type=Path, required=True)
    parser.add_argument(
        "--shape", nargs=2, action="append", type=int, metavar=("ROWS", "WIDTH")
    )
    parser.add_argument("--iters", type=int, default=17)
    args = parser.parse_args()
    shapes = args.shape or [[1, 1024], [16, 128], [4096, 128], [256, 1024], [7, 159]]
    if min(args.iters, *(min(shape) for shape in shapes)) < 1:
        parser.error("All dimensions and the iteration count must be positive")

    import torch

    from vllm.ir.ops import fused_add_rms_norm, rms_norm
    from vllm.v1.worker.cpu.rvv.rvv_linear_backend import bind_rms_norm, load_library

    norm = bind_rms_norm(load_library(args.rvv_library))
    eps = 1e-6
    torch.manual_seed(7)
    with torch.inference_mode():
        for rows, width in shapes:
            x = torch.randn(rows, width, dtype=torch.bfloat16)
            weight = torch.randn(width, dtype=x.dtype)
            residual = torch.randn_like(x)
            out = torch.empty_like(x)
            residual_out = torch.empty_like(x)
            for fused in (False, True):
                for weighted in (False, True):
                    w = weight if weighted else None
                    ir_op = fused_add_rms_norm if fused else rms_norm
                    native = ir_op.impls["native"].impl_fn
                    native_args = (x, residual, w, eps) if fused else (x, w, eps)
                    native_result = native(*native_args)
                    if fused:
                        reference, reference_residual = native_result
                    else:
                        reference = native_result
                    rvv_args = (
                        x.data_ptr(),
                        residual.data_ptr() if fused else None,
                        w.data_ptr() if w is not None else None,
                        out.data_ptr(),
                        residual_out.data_ptr() if fused else None,
                        rows,
                        width,
                        eps,
                    )
                    norm(*rvv_args)
                    torch.testing.assert_close(out, reference, rtol=0.008, atol=3e-4)
                    if fused:
                        torch.testing.assert_close(
                            residual_out, reference_residual, rtol=0, atol=0
                        )
                    row = {
                        "rows": rows,
                        "width": width,
                        "fused": fused,
                        "weight": weighted,
                        "torch_threads": torch.get_num_threads(),
                        "exact_fraction": (out == reference).float().mean().item(),
                    }
                    for name, op, op_args in (
                        ("native", native, native_args),
                        ("rvv", norm, rvv_args),
                    ):
                        for _ in range(3):
                            op(*op_args)
                        samples = []
                        for _ in range(args.iters):
                            start = time.perf_counter_ns()
                            op(*op_args)
                            samples.append((time.perf_counter_ns() - start) / 1000)
                        row[f"{name}_us"] = statistics.median(samples)
                    print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
