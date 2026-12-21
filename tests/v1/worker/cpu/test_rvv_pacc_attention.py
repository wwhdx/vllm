# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import ctypes
import unittest
from pathlib import Path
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
        self.enterContext(
            patch.object(
                ops, "cpu_attn_get_scheduler_metadata", return_value=torch.ones(1)
            )
        )

    def backend(self, prefix=None, tiled=True, supports_prefill=lambda _: True):
        library = SimpleNamespace(rvv_pacc_attention_cpu_prefix=prefix)
        return PACCAttentionBackend(
            SimpleNamespace(library=library), Mock(), Mock(), supports_prefill, tiled
        )

    @staticmethod
    def metadata(lengths=(31104,), offsets=(0, 3456)):
        return CPUAttentionMetadata(
            query_start_loc=torch.tensor(offsets),
            seq_lens=torch.tensor(lengths),
            num_actual_tokens=offsets[-1],
            max_query_len=offsets[1],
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

    def test_bundled_prefix(self):
        path = Path(vllm.__file__).parent / "rvv_qwen36_pacc.so"
        if not path.exists():
            self.skipTest("Requires a wheel with the RVV PACC backend")
        prefix = ctypes.CDLL(str(path)).rvv_pacc_attention_cpu_prefix
        prefix.argtypes = [ctypes.c_int, ctypes.c_int]
        prefix.restype = ctypes.c_int
        for q, kv, cut in (
            (3456, 6912, 0),
            (3456, 8192, 384),
            (3456, 127872, 384),
            (3200, 131072, 384),
            (3200, 16384, 0),
            (1664, 32768, 0),
        ):
            with self.subTest(q=q, kv=kv):
                self.assertEqual(prefix(q, kv), cut)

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

    def test_ordinary_or_mixed_batch(self):
        prefix = Mock(return_value=832)
        self.backend(prefix, tiled=False)._plan(self.metadata())
        self.backend(prefix)._plan(self.metadata((31104, 1024), (0, 3456, 3457)))
        self.backend(prefix)._plan(self.metadata((31105,)))
        prefix.assert_not_called()


if __name__ == "__main__":
    unittest.main()
