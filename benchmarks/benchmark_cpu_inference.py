# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Measure eager CPU prefill and decode steps with fixed token batches."""

import argparse
import json
import os
import resource
import time
from contextlib import ExitStack
from functools import partial
from pathlib import Path
from unittest.mock import patch


def profile_batch(generate, core, trace_path):
    from torch.profiler import ProfilerActivity, profile, record_function

    from vllm.model_executor.layers.activation import SiluAndMul
    from vllm.model_executor.layers.layernorm import RMSNorm
    from vllm.v1.utils import compute_iteration_details

    def stage(name, run):
        def profiled(*args, **kwargs):
            with record_function(name):
                return run(*args, **kwargs)

        return profiled

    executor = core.model_executor
    execute = executor.execute_model

    def execute_by_phase(output, *args, **kwargs):
        details = compute_iteration_details(output)
        if not output.total_num_scheduled_tokens:
            phase = "empty"
        elif details.num_ctx_tokens and details.num_generation_tokens:
            phase = "mixed"
        elif details.num_ctx_tokens:
            phase = "prefill"
        else:
            phase = "decode"
        with record_function(f"vllm.cpu.model.{phase}"):
            return execute(output, *args, **kwargs)

    with ExitStack() as stack:
        for obj, method, name in (
            (core, "step_fn", "step"),
            (core.scheduler, "schedule", "schedule"),
            (executor, "sample_tokens", "sample"),
            (RMSNorm, "forward", "rms_norm"),
            (SiluAndMul, "forward", "silu_and_mul"),
        ):
            run = stage(f"vllm.cpu.{name}", getattr(obj, method))
            stack.enter_context(patch.object(obj, method, run))
        stack.enter_context(patch.object(executor, "execute_model", execute_by_phase))
        trace = stack.enter_context(
            profile(activities=[ProfilerActivity.CPU], record_shapes=True)
        )
        generate()
    trace.export_chrome_trace(str(trace_path))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--case", nargs=2, type=int, action="append", metavar=("BATCH", "PROMPT_TOKENS")
    )
    parser.add_argument("--output-tokens", type=int, default=8)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--dtype", default="float32")
    parser.add_argument("--kv-cache-memory-bytes", type=int, default=512 * 2**20)
    parser.add_argument(
        "--profile-case", nargs=2, type=int, metavar=("BATCH", "PROMPT_TOKENS")
    )
    parser.add_argument("--logprobs", type=int)
    parser.add_argument("--language-model-only", action="store_true")
    parser.add_argument("--worker-cls", default="auto")
    parser.add_argument("--rvv-library", type=Path, help="Standalone RVV prototype")
    parser.add_argument("--rvv-rms-norm", action="store_true")
    args = parser.parse_args()
    cases = args.case or [[1, 32], [1, 256], [4, 32], [4, 256], [16, 32]]
    if args.profile_case and args.profile_case not in cases:
        parser.error("--profile-case must match one of the measured cases")
    if min(args.repeats, args.output_tokens, *(min(case) for case in cases)) < 1:
        parser.error("Batch sizes, token counts, and repeats must be positive")
    if args.rvv_rms_norm and (not args.rvv_library or args.dtype != "bfloat16"):
        parser.error("--rvv-rms-norm requires --rvv-library and --dtype bfloat16")
    args.output_dir.mkdir(parents=True)
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"

    import torch

    import vllm
    from vllm import LLM, SamplingParams
    from vllm.platforms import current_platform

    if not current_platform.is_cpu():
        parser.error("This benchmark requires the vLLM CPU backend")
    rvv_calls: dict[str, int] = {}
    with ExitStack() as stack:
        if args.rvv_library:
            from benchmarks.kernels.cpu.rvv_linear_backend import (
                load_library,
                model_dispatch,
                rms_norm_dispatch,
            )

            library = load_library(args.rvv_library)
            stack.enter_context(model_dispatch(library, rvv_calls))
            if args.rvv_rms_norm:
                stack.enter_context(rms_norm_dispatch(library, rvv_calls))
        start = time.perf_counter()
        llm = LLM(
            model=str(args.model.resolve()),
            dtype=args.dtype,
            enforce_eager=True,
            enable_prefix_caching=False,
            enable_chunked_prefill=False,
            async_scheduling=False,
            distributed_executor_backend="uni",
            language_model_only=args.language_model_only,
            worker_cls=args.worker_cls,
            disable_log_stats=False,
            enable_logging_iteration_details=True,
            max_num_seqs=max(batch for batch, _ in cases),
            max_model_len=max(length for _, length in cases) + args.output_tokens,
            max_num_batched_tokens=max(
                max(length for _, length in cases) + args.output_tokens,
                max(batch * length for batch, length in cases),
            ),
            kv_cache_memory_bytes=args.kv_cache_memory_bytes,
        )
    startup_s = time.perf_counter() - start
    core = llm.llm_engine.engine_core.engine_core
    rvv_calls = getattr(
        core.model_executor.driver_worker.worker, "_rvv_calls", rvv_calls
    )
    step = core.step_fn
    sampling = SamplingParams(
        temperature=0,
        ignore_eos=True,
        detokenize=False,
        max_tokens=args.output_tokens,
        logprobs=args.logprobs,
    )
    token_ids = llm.get_tokenizer().encode(
        "RISC-V vector instructions and memory bandwidth affect language model "
        "inference. Measure performance at several batch sizes and sequence lengths.",
        add_special_tokens=False,
    )
    steps = []

    def timed_step():
        start = time.perf_counter()
        outputs, executed = step()
        elapsed_ms = (time.perf_counter() - start) * 1000
        if executed:
            details = outputs[0].scheduler_stats.iteration_details
            steps.append(
                {
                    "prefill_tokens": details.num_ctx_tokens,
                    "decode_tokens": details.num_generation_tokens,
                    "step_ms": elapsed_ms,
                }
            )
        return outputs, executed

    results = {
        "model": str(args.model),
        "dtype": args.dtype,
        "torch": torch.__version__,
        "vllm_source": vllm.__file__,
        "torch_threads": torch.get_num_threads(),
        "omp_bind": os.environ.get("VLLM_CPU_OMP_THREADS_BIND"),
        "output_tokens": args.output_tokens,
        "startup_s": startup_s,
        "rvv_library": str(args.rvv_library) if args.rvv_library else None,
        "rvv_calls": rvv_calls,
        "cases": [],
    }
    for batch, length in cases:
        prompts = []
        for offset in range(batch):
            offset %= len(token_ids)
            rotated = token_ids[offset:] + token_ids[:offset]
            prompts.append(
                {
                    "prompt_token_ids": (rotated * ((length - 1) // len(rotated) + 1))[
                        :length
                    ],
                }
            )

        generate = partial(llm.generate, prompts, sampling, use_tqdm=False)
        generate()
        expected = [(batch * length, 0)] + [(0, batch)] * (args.output_tokens - 1)
        trials = []
        with patch.object(core, "step_fn", timed_step):
            for _ in range(args.repeats):
                steps.clear()
                start = time.perf_counter()
                outputs = generate()
                e2e_ms = (time.perf_counter() - start) * 1000
                observed = [
                    (step["prefill_tokens"], step["decode_tokens"]) for step in steps
                ]
                if observed != expected:
                    raise RuntimeError(f"Scheduled {observed}, expected {expected}")
                trials.append(
                    {
                        "e2e_ms": e2e_ms,
                        "ttft_ms": [
                            out.metrics.first_token_latency * 1000 for out in outputs
                        ],
                        "steps": steps.copy(),
                        "token_ids": [
                            list(out.outputs[0].token_ids) for out in outputs
                        ],
                    }
                )
                if args.logprobs is not None:
                    trials[-1]["logprobs"] = [
                        [
                            {key: item.logprob for key, item in row.items()}
                            for row in out.outputs[0].logprobs
                        ]
                        for out in outputs
                    ]
        results["cases"].append(
            {"batch": batch, "prompt_tokens": length, "trials": trials}
        )
        results["peak_rss_mib"] = (
            resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
        )
        (args.output_dir / "results.json").write_text(
            json.dumps(results, indent=2) + "\n"
        )
        print(f"batch={batch} prompt_tokens={length} completed", flush=True)
        if [batch, length] == args.profile_case:
            profile_batch(generate, core, args.output_dir / "inference.trace.json.gz")


if __name__ == "__main__":
    main()
