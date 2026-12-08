# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Run EVB2 prefill and decode cases with a single offline vLLM engine."""

import argparse
import logging
import os
import sys
from functools import partial
from typing import NamedTuple

MAX_MODEL_LEN = 131072
MAX_REQUESTS = 4
DECODE_INPUT_LEN = 512


class Case(NamedTuple):
    requests: int
    input_tokens: int
    output_tokens: int


def lengths(value):
    try:
        return tuple(int(token) for token in value.split(","))
    except ValueError:
        raise argparse.ArgumentTypeError("use comma-separated integers") from None


def case_spec(value):
    fields = lengths(value)
    if len(fields) != 3:
        raise argparse.ArgumentTypeError("expected REQUESTS,INPUT,OUTPUT")
    return Case(*fields)


def parse_cases():
    parser = argparse.ArgumentParser(description="EVB2 offline benchmark")
    parser.add_argument(
        "--case",
        action="append",
        type=case_spec,
        metavar="REQUESTS,INPUT,OUTPUT",
        help="repeat for cases that report both phase summaries",
    )
    parser.add_argument(
        "-p",
        "--prefill",
        type=lengths,
        metavar="TOKENS",
        help="comma-separated prefill lengths (default 128,512)",
    )
    parser.add_argument(
        "-n",
        "--decode",
        type=lengths,
        metavar="TOKENS",
        help="comma-separated output lengths after a 512-token prompt (default 32,128)",
    )
    parser.add_argument(
        "--requests",
        type=int,
        choices=range(1, MAX_REQUESTS + 1),
        help="requests per case for -p/-n (default 4)",
    )
    args = parser.parse_args()
    if args.case:
        if any(
            value is not None for value in (args.prefill, args.decode, args.requests)
        ):
            parser.error("--case cannot be combined with -p, -n, or --requests")
        cases = args.case
    else:
        requests = args.requests or MAX_REQUESTS
        decode_lengths = args.decode or (32, 128)
        if min(decode_lengths) < 2:
            parser.error("decode output lengths must be at least 2")
        cases = [Case(requests, size, 1) for size in (args.prefill or (128, 512))]
        cases += [Case(requests, DECODE_INPUT_LEN, size) for size in decode_lengths]

    for requests, input_tokens, output_tokens in cases:
        if not 1 <= requests <= MAX_REQUESTS:
            parser.error(f"requests per case must be between 1 and {MAX_REQUESTS}")
        if min(input_tokens, output_tokens) < 1:
            parser.error("input and output lengths must be positive")
        if input_tokens + output_tokens > MAX_MODEL_LEN:
            parser.error(f"input + output must be at most {MAX_MODEL_LEN} tokens")
    return cases


def summarize_phase(phase, unit, shape, steps, tokens, mixed_input_tokens=0):
    seconds = sum(step.elapsed_ms for step in steps) / 1000
    coverage = ""
    if mixed_input_tokens:
        coverage = f", {mixed_input_tokens} input tokens in mixed steps"
    if seconds <= 0 or tokens == 0:
        return f"{phase} N/A ({shape}, no matching steps{coverage})"
    return (
        f"{phase} {tokens / seconds:.2f} {unit} tok/s "
        f"({shape}, {tokens} measured tokens in {seconds:.3f} s{coverage})"
    )


def summarize_case(case, shape, iterations):
    prefill_steps = [
        step
        for step in iterations
        if step.num_ctx_tokens > 0 and step.num_generation_requests == 0
    ]
    prefill_tokens = sum(step.num_ctx_tokens for step in prefill_steps)
    mixed_input_tokens = case.requests * case.input_tokens - prefill_tokens
    prefill = summarize_phase(
        "Prefill",
        "input",
        shape,
        prefill_steps,
        prefill_tokens,
        mixed_input_tokens=mixed_input_tokens,
    )
    if case.output_tokens == 1:
        return prefill, f"Decode N/A ({shape}, first token only)"

    pure_decode_steps = [
        step
        for step in iterations
        if step.num_ctx_tokens == 0 and step.num_generation_requests > 0
    ]
    decode_steps = [
        step
        for step in pure_decode_steps
        if step.num_generation_requests == case.requests
    ]
    decode_shape = shape
    if not decode_steps and pure_decode_steps:
        decode_steps = pure_decode_steps
        concurrency = sorted({step.num_generation_requests for step in decode_steps})
        active_counts = "/".join(map(str, concurrency))
        decode_shape += f", measured decode concurrency {active_counts}"
    decode_tokens = sum(step.num_generation_tokens for step in decode_steps)
    decode = summarize_phase(
        "Decode", "output", decode_shape, decode_steps, decode_tokens
    )
    return prefill, decode


def main():
    cases = parse_cases()

    from vllm import EngineArgs, LLMEngine, SamplingParams
    from vllm.benchmarks.datasets import RandomDataset
    from vllm.sampling_params import RequestOutputKind
    from vllm.usage.usage_lib import UsageContext
    from vllm.v1.metrics.loggers import StatLoggerBase

    iterations = []

    class IterationRecorder(StatLoggerBase):
        def __init__(self, vllm_config, engine_index, *, records):
            self.records = records

        def record(
            self, scheduler_stats, iteration_stats, mm_cache_stats=None, engine_idx=0
        ):
            if scheduler_stats is not None:
                detail = scheduler_stats.iteration_details
                if detail is not None and not detail.is_dummy:
                    self.records.append(detail)

        def log_engine_initialized(self):
            pass

    model = os.environ.get("EVB2_MODEL_DIR") or os.path.expanduser(
        "~/models/Qwen3.6-35B-A3B-BF16"
    )
    engine = LLMEngine.from_engine_args(
        EngineArgs(
            model=model,
            language_model_only=True,
            max_model_len=MAX_MODEL_LEN,
            max_num_seqs=max(case.requests for case in cases),
            max_num_batched_tokens=1152,
            kv_cache_memory_bytes=4 * 1024**3,
            enable_prefix_caching=True,
            enable_chunked_prefill=True,
            disable_log_stats=False,
            enable_logging_iteration_details=True,
        ),
        usage_context=UsageContext.LLM_CLASS,
        stat_loggers=[partial(IterationRecorder, records=iterations)],
    )
    logging.getLogger("vllm.v1.metrics.loggers").setLevel(logging.WARNING)
    tokenizer = engine.get_tokenizer()

    def run_case(case, seed=0):
        # Clear cached prefixes while keeping the initialized model.
        if not engine.reset_prefix_cache():
            raise RuntimeError("could not reset the prefix cache")
        iterations.clear()
        requests = RandomDataset(random_seed=seed).sample(
            tokenizer=tokenizer,
            num_requests=case.requests,
            input_len=case.input_tokens,
            output_len=case.output_tokens,
        )
        params = SamplingParams(
            max_tokens=case.output_tokens,
            ignore_eos=True,
            detokenize=False,
            output_kind=RequestOutputKind.FINAL_ONLY,
        )
        for request in requests:
            engine.add_request(request.request_id, request.prompt, params)

        completed = []
        while engine.has_unfinished_requests():
            completed.extend(output for output in engine.step() if output.finished)
        if len(completed) != case.requests or any(
            len(output.prompt_token_ids) != case.input_tokens
            or len(output.outputs[0].token_ids) != case.output_tokens
            for output in completed
        ):
            raise RuntimeError("completed requests did not match the benchmark shape")
        context_tokens = sum(step.num_ctx_tokens for step in iterations)
        if context_tokens != case.requests * case.input_tokens:
            raise RuntimeError("iteration logs did not account for all input tokens")

    print("Warming up the offline engine once", file=sys.stderr, flush=True)
    run_case(Case(1, DECODE_INPUT_LEN, 128), seed=1)
    summaries = []
    for case in cases:
        shape = (
            f"{case.requests} requests, {case.input_tokens} input, "
            f"{case.output_tokens} output"
        )
        print(f"Running case with {shape}", file=sys.stderr, flush=True)
        run_case(case)
        summaries.extend(summarize_case(case, shape, iterations))

    for summary in summaries:
        print(summary)


if __name__ == "__main__":
    main()
