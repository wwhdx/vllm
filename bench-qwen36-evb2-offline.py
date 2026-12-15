# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Run EVB2 prefill and decode cases with a single offline vLLM engine."""

import argparse
import json
import logging
import os
import random
import sys
from functools import partial
from pathlib import Path
from statistics import mean, median, stdev
from time import perf_counter
from typing import NamedTuple

MAX_MODEL_LEN = 131072
DEFAULT_REQUESTS = 4
MAX_REQUESTS = 8
DECODE_INPUT_LEN = 512
CONTEXT_INPUTS = (512, 2048, 4096, 16384, 32768, 131072)
CONTEXT_OUTPUT = 1024
CONTEXT_CONCURRENCIES = (1, 2, 4)
RVV_WORKER = "vllm.v1.worker.cpu.rvv.rvv_worker.RVVCPUWorker"


class Case(NamedTuple):
    requests: int
    input_tokens: int
    output_tokens: int


class PhaseCase(NamedTuple):
    requests: int
    pp: int
    tg: int
    test: str

    @property
    def input_tokens(self):
        # A cold TG run starts with a single input token at position zero.
        return max(1, self.pp)

    @property
    def output_tokens(self):
        # A nonempty prompt produces a seed output before the TG timer.
        return self.tg + int(self.pp > 0)


def phase_cases(args, parser):
    if args.requests is not None or args.logprobs is not None:
        parser.error("phase benchmarks use -npl for concurrency and no logprobs")
    single_options = any(
        v is not None for v in (args.prefill, args.decode, args.depth, args.pg)
    )
    batch_options = any(v is not None for v in (args.npp, args.ntg, args.npl))
    if args.llama_bench and batch_options:
        parser.error("-npp/-ntg/-npl require --llama-batched-bench")
    if args.llama_batched_bench and single_options:
        parser.error("use -npp/-ntg/-npl with --llama-batched-bench")
    if (args.case or args.context_matrix) and (single_options or batch_options):
        parser.error("use either --case/--context-matrix or explicit length lists")
    if args.case:
        cases = [
            PhaseCase(*case, "pg" if args.llama_bench else "batch")
            for case in args.case
        ]
    elif args.llama_batched_bench or args.context_matrix:
        sizes = args.npp or (CONTEXT_INPUTS if args.context_matrix else (512,))
        gens = args.ntg or ((CONTEXT_OUTPUT,) if args.context_matrix else (128,))
        widths = args.npl or (CONTEXT_CONCURRENCIES if args.context_matrix else (1,))
        cases = [
            PhaseCase(c, p, g, "pg" if args.llama_bench else "batch")
            for p in sizes
            for g in gens
            for c in widths
            if not args.llama_bench or c == 1
        ]
    elif args.pg is not None:
        if (
            len(args.pg) != 2
            or any(args.prefill or ())
            or any(args.decode or ())
            or args.depth is not None
        ):
            parser.error("use -pg PP,TG alone")
        cases = [PhaseCase(1, *args.pg, "pg")]
    else:
        prompts = args.prefill or ((0,) if args.depth is not None else (512,))
        gens = args.decode or (128,)
        if min(*prompts, *gens, args.depth or 0) < 0:
            parser.error("lengths cannot be negative")
        if args.depth and any(prompts):
            parser.error("-d sets the prior context for TG only. Use -p 0")
        cases = [PhaseCase(1, p, 0, "pp") for p in prompts if p]
        cases += [PhaseCase(1, args.depth or 0, g, "tg") for g in gens if g]

    if not cases:
        parser.error("select at least one PP or TG workload")
    for case in cases:
        if args.llama_bench and case.requests != 1:
            parser.error("--llama-bench is single sequence")
        if not 1 <= case.requests <= MAX_REQUESTS:
            parser.error(f"parallel sequences must be between 1 and {MAX_REQUESTS}")
        if case.pp < 0 or case.tg < 0 or (case.test != "tg" and not case.pp):
            parser.error("expected a positive prompt and nonnegative TG length")
        if case.requests > args.max_num_scheduled_tokens:
            parser.error("token budget cannot run all lanes in one step")
        if case.input_tokens + case.output_tokens > args.max_model_len:
            parser.error("allow room for PP + TG + one seed token in --max-model-len")
    return cases


def phase_metrics(case, steps):
    """Use synchronized engine iterations, never prorate a mixed step."""
    pp_ms = tg_ms = 0.0
    pp_count = tg_steps = 0
    for step in steps:
        ms = step.elapsed_ms
        if not 0 < ms < float("inf"):
            raise RuntimeError("Missing or invalid step time")
        if step.num_ctx_tokens:
            if tg_steps or step.num_generation_tokens or step.num_generation_requests:
                raise RuntimeError("Prefill and decode were not isolated")
            if case.pp:
                pp_ms += ms
                pp_count += step.num_ctx_tokens
            elif step.num_ctx_tokens == 1 and case.requests == 1:
                tg_ms += ms
                tg_steps += 1
            else:
                raise RuntimeError("Invalid cold TG seed step")
        else:
            if not (
                step.num_generation_requests
                == step.num_generation_tokens
                == case.requests
            ):
                raise RuntimeError("Decode did not run at full width")
            tg_ms += ms
            tg_steps += 1
    if pp_count != case.pp * case.requests or tg_steps != case.tg:
        raise RuntimeError("Phase token counts do not match the requested shape")
    # -d preloads KV outside the timed TG window.
    depth = case.pp if case.test == "tg" else 0
    if depth:
        pp_count = 0
        pp_ms = 0.0
    tg_count = case.requests * case.tg
    return {
        "test": case.test,
        "pp": case.pp - depth,
        "tg": case.tg,
        "pl": case.requests,
        "depth": depth,
        "t_pp": pp_ms / 1000,
        "t_tg": tg_ms / 1000,
        "t": (pp_ms + tg_ms) / 1000,
        "speed_pp": pp_count * 1000 / pp_ms if pp_ms else None,
        "speed_tg": tg_count * 1000 / tg_ms if tg_ms else None,
        "speed": (pp_count + tg_count) * 1000 / (pp_ms + tg_ms),
    }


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
    phase = parser.add_mutually_exclusive_group()
    phase.add_argument(
        "--llama-bench",
        action="store_true",
        help="single-sequence -p PP and -n TG tests (0 disables), or -pg PP,TG",
    )
    phase.add_argument(
        "--llama-batched-bench",
        "--llama-batch-bench",
        action="store_true",
        help="finish all prompts before full-width decode; --case means PL,PP,TG",
    )
    parser.add_argument(
        "-d", "--depth", type=int, help="untimed prior context for single-sequence TG"
    )
    parser.add_argument(
        "-pg", type=lengths, metavar="PP,TG", help="combined single-sequence test"
    )
    parser.add_argument("-npp", type=lengths, help="batched prompt lengths")
    parser.add_argument("-ntg", type=lengths, help="batched decode step counts")
    parser.add_argument("-npl", type=lengths, help="parallel sequence counts")
    parser.add_argument(
        "--case",
        action="append",
        type=case_spec,
        metavar="REQUESTS,INPUT,OUTPUT",
        help="repeat for cases that report both phase summaries",
    )
    parser.add_argument(
        "--context-matrix",
        action="store_true",
        help="run 512 to 128K input and 1K output at concurrency 1, 2, 4; "
        "use --case to select cases under the same runtime configuration",
    )
    parser.add_argument(
        "-p",
        "--prefill",
        type=lengths,
        metavar="TOKENS",
        help="prefill lengths (default 128,512 or 512 for --llama-bench)",
    )
    parser.add_argument(
        "-n",
        "--decode",
        type=lengths,
        metavar="TOKENS",
        help="output lengths after 512 tokens (default 32,128), "
        "or independent TG lengths for --llama-bench (default 128)",
    )
    parser.add_argument(
        "--requests",
        type=int,
        choices=range(1, MAX_REQUESTS + 1),
        help="requests per case for -p/-n (default 4)",
    )
    parser.add_argument(
        "-r", "--repeats", type=int, default=1, help="timed trials per case"
    )
    parser.add_argument("--greedy", action="store_true", help="use greedy sampling")
    parser.add_argument("--logprobs", type=int, help="record top log probabilities")
    parser.add_argument(
        "--max-num-batched-tokens",
        type=int,
        help="batch buffer size (default 1152, or 4104 for the context matrix)",
    )
    parser.add_argument(
        "--max-num-scheduled-tokens",
        type=int,
        help="scheduler token budget per step (default 4096 for the context matrix)",
    )
    parser.add_argument("--max-model-len", type=int, help="maximum input plus output")
    parser.add_argument("--kv-cache-mib", type=int, help="KV cache capacity in MiB")
    parser.add_argument("--worker-cls", help="fully qualified vLLM worker class")
    parser.add_argument(
        "--output-jsonl",
        type=Path,
        help="write each completed trial to a new JSON Lines file",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        help="write per-trial wall times, scheduler steps, and generated token IDs",
    )
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    if args.logprobs is not None and args.logprobs < 0:
        parser.error("--logprobs must be nonnegative")
    if (
        args.output_json
        and args.output_jsonl
        and args.output_json.resolve() == args.output_jsonl.resolve()
    ):
        parser.error("--output-json and --output-jsonl require different paths")
    args.phase_bench = args.llama_bench or args.llama_batched_bench
    if not args.phase_bench and any(
        v is not None for v in (args.depth, args.pg, args.npp, args.ntg, args.npl)
    ):
        parser.error("select --llama-bench or --llama-batched-bench")
    matrix = args.context_matrix or args.phase_bench
    if args.max_model_len is None:
        args.max_model_len = (
            CONTEXT_INPUTS[-1] + CONTEXT_OUTPUT + int(args.phase_bench)
            if matrix
            else MAX_MODEL_LEN
        )
    if args.kv_cache_mib is None:
        args.kv_cache_mib = 16384 if matrix else 4096
    if args.max_num_batched_tokens is None:
        args.max_num_batched_tokens = 4104 if matrix else 1152
    if args.max_num_scheduled_tokens is None and matrix:
        args.max_num_scheduled_tokens = min(4096, args.max_num_batched_tokens)
    if args.worker_cls is None and matrix:
        args.worker_cls = RVV_WORKER
    for option in ("max_model_len", "kv_cache_mib", "max_num_batched_tokens"):
        if getattr(args, option) < 1:
            parser.error(f"--{option.replace('_', '-')} must be positive")
    if args.max_num_scheduled_tokens is not None and not (
        1 <= args.max_num_scheduled_tokens <= args.max_num_batched_tokens
    ):
        parser.error("--max-num-scheduled-tokens must be within the batch buffer size")
    if args.phase_bench:
        cases = phase_cases(args, parser)
        # Reuse the matrix's deterministic input IDs and atomic group admission.
        args.context_matrix = True
        args.greedy = True
        return cases, args
    if (args.case or matrix) and any(
        value is not None for value in (args.prefill, args.decode, args.requests)
    ):
        parser.error(
            "--case and --context-matrix cannot be combined with -p, -n, or --requests"
        )
    if args.case:
        cases = args.case
    elif matrix:
        cases = [
            Case(requests, size, CONTEXT_OUTPUT)
            for size in CONTEXT_INPUTS
            for requests in CONTEXT_CONCURRENCIES
        ]
    else:
        requests = args.requests or DEFAULT_REQUESTS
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
        if input_tokens + output_tokens > args.max_model_len:
            parser.error(f"input + output must be at most {args.max_model_len} tokens")
    return cases, args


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


def stream_metrics(case, start, first_times, last_times, steps):
    prefill_steps = [step for step in steps if step.num_ctx_tokens]
    prefill_ms = sum(step.elapsed_ms for step in prefill_steps)
    generated_after_first = case.output_tokens - 1
    decode_window = max(last_times) - min(first_times)
    return {
        "ttft_ms": median((first - start) * 1000 for first in first_times),
        "prefill_input_tok_s": (
            1000 * sum(step.num_ctx_tokens for step in prefill_steps) / prefill_ms
            if prefill_ms
            else None
        ),
        "tpot_ms": (
            median(
                (last - first) * 1000 / generated_after_first
                for first, last in zip(first_times, last_times, strict=True)
            )
            if generated_after_first
            else None
        ),
        "decode_output_tok_s": (
            case.requests * generated_after_first / decode_window
            if generated_after_first and decode_window > 0
            else None
        ),
    }


def print_context_matrix(records):
    def format_tokens(count):
        thousands, remainder = divmod(count, 1024)
        return f"{thousands}K" if thousands and not remainder else str(count)

    measurements = {}
    workloads = set()
    trials_by_concurrency = {}
    for record in records:
        workload = (record["input_tokens"], record["output_tokens"])
        workloads.add(workload)
        requests = record["requests"]
        trials = measurements.setdefault((requests, workload), [])
        trials.append(record["metrics"])
        trials_by_concurrency[requests] = max(
            trials_by_concurrency.get(requests, 0), len(trials)
        )

    workloads = sorted(workloads)
    show_trial = any(count > 1 for count in trials_by_concurrency.values())
    columns = ["Concurrency"]
    if show_trial:
        columns.append("Trial")
    columns.extend(
        f"in{format_tokens(prompt)}-out{format_tokens(output)}"
        for prompt, output in workloads
    )
    metrics = (
        ("TTFT (s)", "ttft_ms", 1000, 3),
        ("Prefill (input tok/s)", "prefill_input_tok_s", 1, 1),
        ("TPOT (ms)", "tpot_ms", 1, 2),
        ("Decode (group output tok/s)", "decode_output_tok_s", 1, 2),
    )
    for title, key, scale, decimals in metrics:
        print(f"\n### {title}\n")
        print(f"| {' | '.join(columns)} |")
        print("|" + "---:|" * len(columns))
        for requests, trial_count in sorted(trials_by_concurrency.items()):
            for trial in range(trial_count):
                cells = [str(requests)]
                if show_trial:
                    cells.append(str(trial + 1))
                for workload in workloads:
                    trials = measurements.get((requests, workload), ())
                    if trial >= len(trials):
                        cells.append("—")
                        continue
                    value = trials[trial][key]
                    cells.append(
                        f"{value / scale:.{decimals}f}" if value is not None else "N/A"
                    )
                print(f"| {' | '.join(cells)} |")


def run_benchmark(cases, args, journal):
    measure_pacc = (args.output_json is not None or journal is not None) and (
        os.environ.get("RVV_PACC") == "1"
        or (args.worker_cls == RVV_WORKER and os.environ.get("RVV_PACC") != "0")
    )

    from vllm import EngineArgs, LLMEngine, SamplingParams
    from vllm.benchmarks.datasets import RandomDataset
    from vllm.sampling_params import RequestOutputKind
    from vllm.usage.usage_lib import UsageContext
    from vllm.v1.engine.core_client import SyncMPClient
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
    runtime = {}
    if args.worker_cls:
        runtime.update(worker_cls=args.worker_cls, enforce_eager=True)
    if args.context_matrix:
        runtime.update(enforce_eager=True, async_scheduling=False)
    if args.phase_bench:
        # The launcher uses -P. Expose only the benchmark plugin to spawned
        # engine processes, keeping vLLM itself in the deployed wheel.
        sys.path.insert(0, str(Path(__file__).resolve().parent / "benchmarks" / "evb2"))
        runtime["scheduler_cls"] = "evb2_bench_scheduler.PhaseScheduler"
    max_requests = max(case.requests for case in cases)
    if args.context_matrix:
        max_requests = max(max_requests, max(CONTEXT_CONCURRENCIES))
    engine = LLMEngine.from_engine_args(
        EngineArgs(
            model=model,
            language_model_only=True,
            max_model_len=args.max_model_len,
            max_num_seqs=max_requests,
            max_num_batched_tokens=args.max_num_batched_tokens,
            max_num_scheduled_tokens=args.max_num_scheduled_tokens,
            kv_cache_memory_bytes=args.kv_cache_mib * 1024**2,
            enable_prefix_caching=True,
            enable_chunked_prefill=True,
            disable_log_stats=False,
            enable_logging_iteration_details=True,
            **runtime,
        ),
        usage_context=UsageContext.LLM_CLASS,
        stat_loggers=[partial(IterationRecorder, records=iterations)],
    )
    logging.getLogger("vllm.v1.metrics.loggers").setLevel(logging.WARNING)
    tokenizer = engine.get_tokenizer()

    def run_case(case, seed=0, progress=False):
        # Clear cached prefixes while keeping the initialized model.
        if not engine.reset_prefix_cache():
            raise RuntimeError("could not reset the prefix cache")
        iterations.clear()
        if args.context_matrix:
            requests = []
            # Use ordinary Qwen vocabulary IDs, away from added control tokens.
            vocabulary = range(1000, min(tokenizer.vocab_size, 75000))
            for lane in range(case.requests):
                rng = random.Random(seed + lane)
                prompt = rng.choices(vocabulary, k=case.input_tokens)
                requests.append((f"bench-{lane}", {"prompt_token_ids": prompt}))
        else:
            samples = RandomDataset(random_seed=seed).sample(
                tokenizer=tokenizer,
                num_requests=case.requests,
                input_len=case.input_tokens,
                output_len=case.output_tokens,
            )
            requests = [(sample.request_id, sample.prompt) for sample in samples]
        params = SamplingParams(
            max_tokens=case.output_tokens,
            ignore_eos=True,
            detokenize=False,
            temperature=0.0 if args.greedy else 1.0,
            logprobs=args.logprobs,
            output_kind=(
                RequestOutputKind.DELTA
                if args.context_matrix
                else RequestOutputKind.FINAL_ONLY
            ),
        )
        token_ids = {request_id: [] for request_id, _ in requests}
        logprobs = {request_id: [] for request_id, _ in requests}
        first_times = {}
        last_times = {}
        completed = set()
        gate = (
            args.context_matrix
            and case.requests > 1
            and isinstance(engine.engine_core, SyncMPClient)
        )
        if gate:
            engine.engine_core.call_utility("pause_scheduler", "keep", False)
        start = perf_counter()
        next_report = start + 30
        try:
            for request_id, prompt in requests:
                engine.add_request(request_id, prompt, params)
        finally:
            if gate:
                engine.engine_core.call_utility("resume_scheduler")
        while engine.has_unfinished_requests():
            outputs = engine.step()
            now = perf_counter()
            for output in outputs:
                request_id = output.request_id
                generated = output.outputs[0]
                token_ids[request_id].extend(generated.token_ids)
                if generated.logprobs is not None:
                    logprobs[request_id].extend(generated.logprobs)
                if generated.token_ids:
                    first_times.setdefault(request_id, now)
                    last_times[request_id] = now
                if output.finished:
                    if len(output.prompt_token_ids) != case.input_tokens:
                        raise RuntimeError(
                            "completed request had an unexpected prompt length"
                        )
                    completed.add(request_id)
            if progress and now >= next_report:
                prefilled = sum(step.num_ctx_tokens for step in iterations)
                decoded = sum(len(tokens) for tokens in token_ids.values())
                print(
                    f"Progress {now - start:.0f} s, "
                    f"input {prefilled}/{case.requests * case.input_tokens}, "
                    f"output {decoded}/{case.requests * case.output_tokens}",
                    file=sys.stderr,
                    flush=True,
                )
                next_report = now + 30
        wall_seconds = perf_counter() - start
        if len(completed) != case.requests or any(
            len(tokens) != case.output_tokens for tokens in token_ids.values()
        ):
            raise RuntimeError("completed requests did not match the benchmark shape")
        context_tokens = sum(step.num_ctx_tokens for step in iterations)
        if context_tokens != case.requests * case.input_tokens:
            raise RuntimeError("iteration logs did not account for all input tokens")
        result = {
            "wall_seconds": wall_seconds,
            "steps": [
                {
                    "elapsed_ms": step.elapsed_ms,
                    "context_tokens": step.num_ctx_tokens,
                    "decode_requests": step.num_generation_requests,
                    "decode_tokens": step.num_generation_tokens,
                }
                for step in iterations
            ],
            "token_ids": list(token_ids.values()),
        }
        if isinstance(case, PhaseCase) and case.pp and case.tg:
            barrier = max(first_times.values())
            result["phase_wall_s"] = {
                "submit_to_all_seed": barrier - start,
                "all_seed_to_last": max(last_times.values()) - barrier,
            }
        if args.context_matrix and not args.phase_bench:
            result["metrics"] = stream_metrics(
                case,
                start,
                [first_times[request_id] for request_id, _ in requests],
                [last_times[request_id] for request_id, _ in requests],
                iterations,
            )
            result["requests_timing"] = [
                {
                    "first_token_seconds": first_times[request_id] - start,
                    "last_token_seconds": last_times[request_id] - start,
                }
                for request_id, _ in requests
            ]
        if args.logprobs is not None:
            result["logprobs"] = [
                [
                    {token: item.logprob for token, item in sample.items()}
                    for sample in samples
                ]
                for samples in logprobs.values()
            ]
        return result

    print("Warming up the offline engine once", file=sys.stderr, flush=True)
    warm_input = min(DECODE_INPUT_LEN, args.max_model_len - 1)
    run_case(
        Case(1, warm_input, min(128, args.max_model_len - warm_input)),
        seed=100 if args.context_matrix else 1,
    )
    summaries = []
    records = []
    for case in cases:
        shape = (
            f"{case.requests} requests, {case.input_tokens} input, "
            f"{case.output_tokens} output"
        )
        if args.phase_bench:
            shape = f"{case.test} PL={case.requests} input={case.pp} TG={case.tg}"
        phase_trials = []
        for repeat in range(1, args.repeats + 1):
            trial = shape if args.repeats == 1 else f"{shape}, trial {repeat}"
            print(f"Running case with {trial}", file=sys.stderr, flush=True)
            before = (
                engine.collective_rpc("get_pacc_counters", timeout=30)
                if measure_pacc
                else []
            )
            result = run_case(case, progress=args.context_matrix)
            if before:
                after = engine.collective_rpc("get_pacc_counters", timeout=30)
                result["pacc_calls"] = [
                    {
                        name: count - previous.get(name, 0)
                        for name, count in current.items()
                        if count != previous.get(name, 0)
                    }
                    for previous, current in zip(before, after, strict=True)
                ]
            if args.phase_bench:
                result["phases"] = phase_metrics(case, iterations)
                phase_trials.append(result["phases"])
            else:
                summaries.extend(summarize_case(case, trial, iterations))
                wall = result["wall_seconds"]
                output_rate = case.requests * case.output_tokens / wall
                summaries.append(
                    f"End to end {output_rate:.2f} output tok/s ({trial}, {wall:.3f} s)"
                )
            record = {
                "requests": case.requests,
                "input_tokens": case.input_tokens,
                "output_tokens": case.output_tokens,
                "trial": repeat,
                **result,
            }
            if journal is not None:
                line = json.dumps(record, separators=(",", ":"))
                print(line, file=journal, flush=True)
            if args.context_matrix:
                stats = result["phases" if args.phase_bench else "metrics"]
                print(f"Completed {trial} {json.dumps(stats)}", flush=True)
            records.append(record)
        if phase_trials:
            for field in ("speed_pp", "speed_tg", "speed"):
                values = [
                    trial[field] for trial in phase_trials if trial[field] is not None
                ]
                if not values:
                    continue
                deviation = stdev(values) if len(values) > 1 else 0
                summaries.append(
                    f"{shape} {field} = {mean(values):.2f} ± {deviation:.2f} tok/s"
                )

    if args.output_json is not None:
        args.output_json.write_text(json.dumps(records, indent=2) + "\n")
    for summary in summaries:
        print(summary)
    if args.context_matrix and not args.phase_bench:
        print_context_matrix(records)


def main():
    cases, args = parse_cases()
    if args.output_jsonl is None:
        run_benchmark(cases, args, None)
    else:
        with args.output_jsonl.open("x", encoding="utf-8") as journal:
            run_benchmark(cases, args, journal)


if __name__ == "__main__":
    main()
