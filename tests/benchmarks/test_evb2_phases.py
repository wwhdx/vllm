# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import contextlib
import io
import runpy
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
bench = runpy.run_path(str(ROOT / "bench-qwen36-evb2-offline.py"))
metrics = bench["phase_metrics"]


def parse(options):
    with patch.object(sys, "argv", ["bench", *options.split()]):
        return bench["parse_cases"]()


def step(ms, ctx=0, tg=0):
    return SimpleNamespace(
        elapsed_ms=ms,
        num_ctx_tokens=ctx,
        num_generation_tokens=tg,
        num_generation_requests=tg,
    )


class TestPhases(unittest.TestCase):
    def test_matrix(self):
        old, _ = parse("--context-matrix")
        new, args = parse("--llama-batched-bench --context-matrix")
        self.assertEqual(len(new), 18)
        self.assertEqual([(c.requests, c.pp, c.tg) for c in new], old)
        self.assertEqual(new[-1].output_tokens, 1025)
        self.assertGreaterEqual(args.max_model_len, 131072 + 1025)

    def test_single(self):
        (pp, cold), _ = parse("--llama-bench -p 512 -n 2")
        self.assertEqual(pp.output_tokens, 1)
        self.assertEqual(metrics(pp, [step(100, 512)])["speed_pp"], 5120)
        self.assertEqual(cold.output_tokens, 2)
        self.assertEqual(metrics(cold, [step(10, 1), step(10, tg=1)])["speed_tg"], 100)

    def test_depth(self):
        (tg,), _ = parse("--llama-bench -p 0 -d 32768 -n 1")
        result = metrics(tg, [step(50000, 32768), step(20, tg=1)])
        self.assertIsNone(result["speed_pp"])
        self.assertEqual(result["depth"], 32768)
        self.assertEqual(result["speed"], 50)

    def test_batch(self):
        cases, _ = parse("--llama-batch-bench -npp 512,1024 -ntg 2 -npl 1,4")
        self.assertEqual(len(cases), 4)
        case = cases[1]
        result = metrics(
            case, [step(500, 1024), step(500, 1024), step(25, tg=4), step(25, tg=4)]
        )
        self.assertEqual(result["speed_pp"], 2048)
        self.assertEqual(result["speed_tg"], 160)
        self.assertAlmostEqual(result["speed"], 2056 / 1.05)
        for steps in (
            [step(100, 2048, 1)],
            [step(100, 2048), step(10, tg=3)],
            [step(0, 2048)],
            [step(100, 2048)],
        ):
            with self.assertRaises(RuntimeError):
                metrics(case, steps)

    def test_combined(self):
        (case,), _ = parse("--llama-bench -p 0 -n 0 -pg 512,1024")
        self.assertEqual(case, (1, 512, 1024, "pg"))

    def test_invalid(self):
        for options in (
            "--llama-bench --case 4,512,1",
            "--llama-bench -n 0 -p 0",
            "--llama-batched-bench --case 4,512,1 --max-num-scheduled-tokens 3",
            "--llama-bench -pg 512,1 --max-model-len 513",
            "--llama-bench --output-json a --output-jsonl a",
        ):
            with (
                contextlib.redirect_stderr(io.StringIO()),
                self.assertRaises(SystemExit),
            ):
                parse(options)


if __name__ == "__main__":
    unittest.main()
