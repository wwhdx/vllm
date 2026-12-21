# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import ctypes
import unittest
from pathlib import Path
from threading import Lock
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

import vllm
from vllm import _cpu_ops as ops
from vllm.v1.attention.backends.cpu_attn import CPUAttentionMetadata
from vllm.v1.worker.cpu.rvv.rvv_pacc_attention import (
    PACCAttentionBackend,
    _tiled_kv_submit,
)


class TestTiledKVLayout(unittest.TestCase):
    def test_cpu_and_pacc_abi_pairs(self):
        # These stand in only for the two native libraries' export tables.
        symbols = {
            32: "rvv_pacc_attention_submit_tiled_kv_v32",
            128: "rvv_pacc_attention_submit_tiled_kv",
        }
        for legacy, width, expected in (
            (None, None, 0),
            (False, None, 0),
            (True, None, 128),
            (None, 32, 32),
            (False, 32, 32),
            (False, 128, 128),
            (True, 32, 32),
            (True, 0, 0),
            (True, 64, 0),
        ):
            cpu = SimpleNamespace()
            if legacy is not None:
                cpu.cpu_attn_supports_tiled_kv = lambda flag=legacy: flag
            if width is not None:
                cpu.cpu_attn_tiled_kv_value_width = lambda tile=width: tile

            for available in ((), (32,), (128,), (32, 128)):
                with self.subTest(legacy=legacy, width=width, pacc=available):
                    library = SimpleNamespace()
                    for tile in available:
                        setattr(library, symbols[tile], lambda *args, v=tile: v)
                    submit, actual = _tiled_kv_submit(
                        cpu, library, kv_transfer=False, dtype=torch.bfloat16
                    )
                    if expected in available:
                        self.assertEqual(actual, expected)
                        self.assertEqual(submit(), expected)
                    else:
                        self.assertIsNone(submit)
                        self.assertEqual(actual, 0)

    def test_shared_pages_and_other_dtypes_stay_untiled(self):
        def unexpected_probe():
            self.fail("Tiling must be disabled before querying private page formats")

        cpu = SimpleNamespace(cpu_attn_tiled_kv_value_width=unexpected_probe)
        library = SimpleNamespace(rvv_pacc_attention_submit_tiled_kv_v32=lambda: 32)
        for transfer, dtype in ((True, torch.bfloat16), (False, torch.float16)):
            with self.subTest(kv_transfer=transfer, dtype=dtype):
                self.assertEqual(
                    _tiled_kv_submit(cpu, library, kv_transfer=transfer, dtype=dtype),
                    (None, 0),
                )


class TestPrefillSplit(unittest.TestCase):
    def setUp(self):
        # The RVV scheduler op is unavailable on non-RISC-V test hosts.
        self.scheduler = Mock(return_value=torch.ones(1))
        self.enterContext(
            patch.object(ops, "cpu_attn_get_scheduler_metadata", self.scheduler)
        )

    def backend(
        self, prefix=None, tiled=True, supports_prefill=lambda _: True, planner=None
    ):
        library = SimpleNamespace(
            rvv_pacc_attention_cpu_prefix=prefix,
            rvv_pacc_attention_plan_prefix=planner,
        )
        return PACCAttentionBackend(
            SimpleNamespace(library=library), Mock(), Mock(), supports_prefill, tiled
        )

    @staticmethod
    def metadata(lengths=(31104,), offsets=(0, 3456)):
        return CPUAttentionMetadata(
            query_start_loc=torch.tensor(offsets),
            seq_lens=torch.tensor(lengths),
            num_actual_tokens=offsets[-1],
            max_query_len=max(b - a for a, b in zip(offsets, offsets[1:])),
            max_seq_len=max(lengths),
            block_table=torch.zeros((len(lengths), 114), dtype=torch.int32),
            slot_mapping=torch.arange(offsets[-1]),
            scheduler_metadata=torch.ones(1),
        )

    def test_tuned_single_request(self):
        for q, kv, cut in ((3456, 31104, 384), (3200, 131072, 384)):
            with self.subTest(q=q, kv=kv):
                prefix = Mock(return_value=cut)
                backend = self.backend(prefix)
                plan = backend._plan(self.metadata((kv,), (0, q)))
                self.assertEqual(plan.queries, slice(cut, q))
                self.assertEqual(plan.cpu_spans[0].queries, slice(0, cut))
                self.assertEqual(plan.cpu_spans[0].seq_lens.tolist(), [kv - q + cut])
                prefix.assert_called_once_with(q, kv)

    def test_device_only(self):
        planner = Mock(return_value=0)
        backend = self.backend(planner=planner)
        plan = backend._plan(self.metadata((512,), (0, 512)))
        self.assertEqual(plan.queries, slice(0, 512))
        self.assertEqual(plan.cpu_spans, ())
        planner.assert_called_once_with(512, 512)
        self.scheduler.assert_not_called()

    def test_device_only_with_neighbors(self):
        planner = Mock(side_effect=[-1, 0, 0, -1])
        backend = self.backend(planner=planner)
        first, last = backend._plan(
            self.metadata((1, 128, 4096, 1), (0, 1, 129, 385, 386))
        )
        self.assertEqual(first.queries, slice(1, 129))
        self.assertEqual(first.cpu_spans[0].queries, slice(0, 1))
        self.assertEqual(last.queries, slice(129, 385))
        self.assertEqual(last.cpu_spans[0].queries, slice(385, 386))

    def test_new_plan_guards(self):
        for cut in (-1, 1, 31, 128, 160):
            backend = self.backend(planner=Mock(return_value=cut))
            self.assertIsNone(backend._plan(self.metadata((128,), (0, 128))))
        planner = Mock(return_value=0)
        plain = self.backend(planner=planner, tiled=False)
        self.assertIsNone(plain._plan(self.metadata((128,), (0, 128))))
        tiled = self.backend(planner=planner)
        self.assertIsNone(tiled._plan(self.metadata((129,), (0, 128))))
        planner.assert_not_called()

    def test_bundled_prefix(self):
        path = Path(vllm.__file__).parent / "rvv_qwen36_pacc.so"
        if not path.exists():
            self.skipTest("Requires a wheel with the RVV PACC backend")
        lib = ctypes.CDLL(str(path))
        prefix = lib.rvv_pacc_attention_plan_prefix
        prefix.argtypes = [ctypes.c_int, ctypes.c_int]
        prefix.restype = ctypes.c_int
        for q, kv, cut in (
            (1, 8193, -1),
            (32, 4128, -1),
            (64, 64, -1),
            (64, 192, 0),
            (127, 127, -1),
            (128, 128, 0),
            (256, 4096, 0),
            (511, 8191, 0),
            (128, 129, -1),
            (1025, 1024, -1),
            (512, 512, 128),
            (640, 4096, 0),
            (1024, 1024, 320),
            (2048, 2048, 640),
            (3456, 3456, 1152),
            (3456, 6912, 512),
            (3456, 31104, 384),
            (3456, 127872, 384),
            (3200, 131072, 384),
            (3200, 16384, 384),
            (1664, 32768, 192),
            (2147483647, 2147483647, -1),
        ):
            with self.subTest(q=q, kv=kv):
                self.assertEqual(prefix(q, kv), cut)
        legacy = lib.rvv_pacc_attention_cpu_prefix
        legacy.argtypes = [ctypes.c_int, ctypes.c_int]
        legacy.restype = ctypes.c_int
        self.assertEqual(legacy(1023, 1023), 0)
        self.assertEqual(legacy(3456, 31104), 384)

    def test_legacy_or_invalid_hint(self):
        metadata = self.metadata()
        legacy = self.backend()._plan(metadata).queries
        self.assertNotEqual(legacy.start, 832)
        for value in (0, -32, 833, 3456, 3488):
            backend = self.backend(Mock(return_value=value))
            self.assertEqual(backend._plan(metadata).queries, legacy)
        # Accept the request, reject its hinted split, then accept the fallback.
        backend = self.backend(
            Mock(return_value=832),
            supports_prefill=Mock(side_effect=[True, False, True]),
        )
        self.assertEqual(backend._plan(metadata).queries, legacy)

    def test_multiple_suffixes_with_short_neighbors(self):
        metadata = self.metadata(
            (4097, 2048, 17, 16384, 1025), (0, 1, 2049, 2066, 3346, 3347)
        )
        prefix = Mock(side_effect=[704, 128])
        with patch("vllm.envs.VLLM_CPU_ATTN_SPLIT_KV", True):
            a, b = self.backend(prefix)._plan(metadata)
        self.assertEqual((a.request, a.queries), (1, slice(705, 2049)))
        self.assertEqual((b.request, b.queries), (3, slice(2194, 3346)))
        self.assertEqual(
            [c.args for c in prefix.call_args_list], [(2048, 2048), (1280, 16384)]
        )
        spans = (*a.cpu_spans, *b.cpu_spans)
        self.assertEqual(len(spans), 3)
        for span, rows, first, offsets, lengths in (
            (spans[0], slice(0, 705), 0, [0, 1, 705], [4097, 704]),
            (spans[1], slice(2049, 2194), 2, [0, 17, 145], [17, 15232]),
            (spans[2], slice(3346, 3347), 4, [0, 1], [1025]),
        ):
            self.assertEqual(span.queries, rows)
            self.assertEqual(span.offsets.tolist(), offsets)
            self.assertEqual(span.seq_lens.tolist(), lengths)
            self.assertEqual(span.pages.shape[0], len(lengths))
            self.assertEqual(
                span.pages.data_ptr(), metadata.block_table[first].data_ptr()
            )
        for call in self.scheduler.call_args_list:
            self.assertFalse(call.kwargs["enable_kv_split"])

    def test_unusable_batch_hint_keeps_single_launch(self):
        metadata = self.metadata((2048, 2048), (0, 2048, 4096))
        for prefix, supports in (
            (Mock(side_effect=[704, 7]), lambda _: True),
            (Mock(return_value=704), Mock(side_effect=[True, True, False, True])),
        ):
            backend = self.backend(prefix, supports_prefill=supports)
            backend.cpu_share = 38
            plan = backend._plan(metadata)
            self.assertEqual(len(plan.cpu_spans), 1)
            self.assertEqual(plan.queries, slice(2048, 4096))
            self.assertEqual(plan.cpu_spans[0].queries, slice(0, 2048))

    def test_invalid_metadata(self):
        for lengths, offsets in (
            ((1024,), (0, 1024, 2048)),
            ((1024, 1024), (0, 1024)),
            ((1024,), (0, 1025)),
            ((1024,), (1, 1024)),
            ((1024, 1024), (0, 1024, 1024)),
        ):
            self.assertIsNone(self.backend()._plan(self.metadata(lengths, offsets)))

    def test_launch_order_and_cleanup(self):
        q = torch.empty(2048, 16, 256, dtype=torch.bfloat16)
        key = torch.empty(2, 2, 1024, 256, dtype=q.dtype)
        for fail, order in (
            ("", "scwscw"),
            ("submit", "scws"),
            ("wait", "scw"),
            ("cpu", "scwscw"),
        ):
            with self.subTest(fail=fail):
                self._check_launch_order(q, key, fail, order)

    def _check_launch_order(self, q, key, fail, order):
        metadata = self.metadata((1024, 1024), (0, 1024, 2048))
        backend = self.backend(Mock(return_value=384))
        backend.pacc.lock = Lock()
        backend.pacc.devices = 0
        backend.pacc.calls = {}
        events: list[str] = []

        def submit(devices, request):
            self.assertTrue(backend.pacc.lock.locked())
            index = events.count("s")
            self.assertEqual(request._obj.query, q[index * 1024 + 384].data_ptr())
            self.assertEqual(request._obj.pages, metadata.block_table[index].data_ptr())
            events.append("s")
            return int(fail == "submit" and index == 1)

        def cpu(**kwargs):
            events.append("c")
            if fail == "cpu" and events.count("c") == 2:
                raise ValueError("CPU span failed")

        def wait(devices):
            events.append("w")
            return int(fail == "wait")

        backend.submit, backend.wait = submit, wait
        args = q, key, key, torch.empty_like(q), metadata
        with patch.object(ops, "cpu_attention_with_kv_cache", side_effect=cpu):
            if fail == "cpu":
                with self.assertRaisesRegex(ValueError, "CPU span failed"):
                    backend.run(*args)
            else:
                self.assertEqual(backend.run(*args), not fail)
        self.assertFalse(backend.pacc.lock.locked())
        self.assertEqual("".join(events), order)
        self.assertEqual(
            backend.pacc.calls, {} if fail else {"pacc_hybrid_attention": 2}
        )

    def test_ordinary_or_mixed_batch(self):
        prefix = Mock(return_value=832)
        self.backend(prefix, tiled=False)._plan(self.metadata())
        self.backend(prefix)._plan(self.metadata((31104, 1024), (0, 3456, 3457)))
        self.backend(prefix)._plan(self.metadata((31105,)))
        prefix.assert_not_called()


if __name__ == "__main__":
    unittest.main()
