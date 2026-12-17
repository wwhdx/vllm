# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""RISC-V worker selection and cache policy, without model weights or an EVB2."""

import ctypes
import json
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock

import pytest

from vllm.engine.arg_utils import EngineArgs
from vllm.utils.rvv_qwen36 import QWEN36, RVV_QWEN36_WORKER, supports_qwen36_rvv_model
from vllm.utils.rvv_registry import resolve_rvv_plan

pytestmark = pytest.mark.cpu_test


@pytest.fixture
def model_args(tmp_path, monkeypatch):
    for name in ("RVV_CPU_LIBRARY", "RVV_MOE_ROUTER_LIBRARY", "RVV_HYBRID_CACHE_PROBE"):
        monkeypatch.delenv(name, raising=False)

    def build(**text_overrides):
        config = {
            "architectures": ["Qwen3_5MoeForConditionalGeneration"],
            "model_type": "qwen3_5_moe",
            "text_config": {
                "model_type": "qwen3_5_moe_text",
                "dtype": "bfloat16",
                "attn_output_gate": True,
                **text_overrides,
            },
        }
        (tmp_path / "config.json").write_text(json.dumps(config))
        return dict(
            model=str(tmp_path),
            language_model_only=True,
            skip_tokenizer_init=True,
            dtype="bfloat16",
            max_model_len=512,
            enable_chunked_prefill=True,
            enable_prefix_caching=True,
        )

    return build


def test_incompatible_kv_heads_do_not_select_qwen36(model_args):
    args = EngineArgs(**model_args(num_key_value_heads=4))
    assert not supports_qwen36_rvv_model(args.create_model_config())


def test_force_cache_cannot_bypass_worker_selection(model_args, monkeypatch):
    monkeypatch.setattr("platform.machine", lambda: "riscv64")
    monkeypatch.setenv("RVV_HYBRID_CACHE_PROBE", "1")
    args = EngineArgs(**model_args(num_key_value_heads=4))
    config = args.create_engine_config()
    assert config.parallel_config.worker_cls == "vllm.v1.worker.cpu_worker.CPUWorker"
    assert not config.cache_config.enable_prefix_caching
    assert not config.scheduler_config.enable_chunked_prefill


def test_explicit_worker_rejects_incompatible_model(model_args, monkeypatch):
    from vllm import LLM

    monkeypatch.setattr("platform.machine", lambda: "riscv64")
    # Reject the incompatible worker before scheduler validation or weight loading.
    opts = model_args(num_key_value_heads=4)
    opts.update(enable_chunked_prefill=False, max_num_batched_tokens=128)
    with pytest.raises(ValueError, match="requires the Qwen3.6-35B-A3B"):
        LLM(**opts, enforce_eager=True, worker_cls=RVV_QWEN36_WORKER)


@pytest.fixture
def evb2(monkeypatch):
    """Simulate only the OS and native library boundary."""
    monkeypatch.setattr("platform.machine", lambda: "riscv64")
    monkeypatch.setenv("RVV_PACC", "0")
    is_file = Path.is_file
    read_text = Path.read_text
    library = Mock()
    library.rvv_bf16_tile.return_value = 16

    def read(path, *args, **kwargs):
        if path == Path("/proc/cpuinfo"):
            return "isa : rv64imafdcv_zvbb_zvfbfwma\n"
        return read_text(path, *args, **kwargs)

    class DeviceLibrary(ctypes.CDLL):
        def __new__(cls, name, *args, **kwargs):
            if name == str(QWEN36.library):
                return library
            return super().__new__(cls)

    monkeypatch.setattr(Path, "read_text", read)
    monkeypatch.setattr(
        Path,
        "is_file",
        lambda path: path in (QWEN36.library, QWEN36.router) or is_file(path),
    )
    monkeypatch.setattr(ctypes, "CDLL", DeviceLibrary)
    return library


@pytest.mark.parametrize("explicit", [False, True])
def test_configure_qwen36_worker(model_args, evb2, explicit):
    from vllm.v1.worker.cpu.rvv.rvv_worker import RVVCPUWorker

    opts = model_args()
    if explicit:
        opts.update(worker_cls=RVV_QWEN36_WORKER, enforce_eager=True)
    config = EngineArgs(**opts).create_engine_config()
    assert config.parallel_config.worker_cls == RVV_QWEN36_WORKER
    assert config.model_config.enforce_eager
    assert config.cache_config.enable_prefix_caching
    assert config.scheduler_config.enable_chunked_prefill
    runtime = RVVCPUWorker.resolve_rvv_runtime(config, load_dummy_weights=False)
    assert runtime.library is evb2
    assert runtime.router == QWEN36.router
    assert runtime.optimized and runtime.pacc is None


@pytest.mark.parametrize(
    "change",
    [
        {"num_attention_heads": 32},
        {"hidden_act": "gelu"},
        {"head_dim": 128},
        {"attn_output_gate": False},
        {"attention_bias": True},
        {"num_experts_per_tok": 4},
        {"shared_expert_intermediate_size": 1024},
        {"linear_num_value_heads": 48},
        {"linear_conv_kernel_dim": 8},
        {"layer_types": ["full_attention"] * 40},
    ],
)
def test_incompatible_layer_shape(model_args, change):
    model = EngineArgs(**model_args(**change)).create_model_config()
    assert not supports_qwen36_rvv_model(model)


@pytest.mark.parametrize(
    "change",
    [
        {"enforce_eager": False},
        {"worker_cls": "vllm.v1.worker.cpu_worker.CPUWorker"},
        {"enable_lora": True},
        {"compilation_config": {"mode": 1}},
        {
            "kv_transfer_config": {
                "kv_connector": "ExampleConnector",
                "kv_role": "kv_both",
            }
        },
        {"speculative_config": {"method": "ngram"}},
        {"spec_tokens": 2},
        {"spec_method": "ngram"},
        {"spec_model": "draft"},
        {"tensor_parallel_size": 2},
        {"pipeline_parallel_size": 2},
        {"prefill_context_parallel_size": 2},
        {"data_parallel_size": 2},
        {"dtype": "float16"},
        {"language_model_only": False},
    ],
)
def test_force_cache_respects_execution_settings(model_args, evb2, monkeypatch, change):
    monkeypatch.setenv("RVV_HYBRID_CACHE_PROBE", "1")
    args = EngineArgs(**(model_args() | change))
    plan = resolve_rvv_plan(args, args.create_model_config())
    assert plan.profile is None and not plan.hybrid_cache


@pytest.mark.parametrize(
    "option", ["enable_prefix_caching", "enable_chunked_prefill", "env"]
)
def test_cache_opt_out_keeps_worker(model_args, evb2, monkeypatch, option):
    opts = model_args()
    if option == "env":
        monkeypatch.setenv("RVV_HYBRID_CACHE_PROBE", "0")
    else:
        opts[option] = False
    config = EngineArgs(**opts).create_engine_config()
    assert config.parallel_config.worker_cls == RVV_QWEN36_WORKER
    assert not config.cache_config.enable_prefix_caching
    assert not config.scheduler_config.enable_chunked_prefill


@pytest.mark.parametrize("override", ["RVV_CPU_LIBRARY", "RVV_MOE_ROUTER_LIBRARY"])
def test_library_override_disables_bundled_defaults(
    model_args, evb2, monkeypatch, override
):
    from vllm.v1.worker.cpu.rvv.rvv_worker import RVVCPUWorker

    args = EngineArgs(**model_args())
    config = args.create_engine_config()
    monkeypatch.setenv(override, "/other/library.so")
    assert resolve_rvv_plan(args, config.model_config).profile is None
    # The worker must not silently change a previously selected cache layout.
    with pytest.raises(ValueError, match="cache settings"):
        RVVCPUWorker.resolve_rvv_runtime(config, load_dummy_weights=False)


@pytest.mark.parametrize(
    ("opts", "error"),
    [({}, "--enforce-eager"), ({"enforce_eager": True, "enable_lora": True}, "LoRA")],
)
def test_explicit_worker_checks_execution(model_args, evb2, opts, error):
    args = EngineArgs(**model_args(), worker_cls=RVV_QWEN36_WORKER, **opts)
    with pytest.raises(ValueError, match=error):
        args.create_engine_config()


def test_ambiguous_or_missing_profile_falls_back(model_args, evb2):
    args = EngineArgs(**model_args())
    model = args.create_model_config()
    for profiles in ((), (QWEN36, replace(QWEN36, worker_cls="another.Worker"))):
        plan = resolve_rvv_plan(args, model, profiles=profiles)
        assert plan.profile is None and not plan.hybrid_cache


def test_router_is_profile_specific(model_args, evb2, tmp_path):
    args = EngineArgs(**model_args())
    model = args.create_model_config()
    missing = replace(QWEN36, router=tmp_path / "missing.so")
    assert resolve_rvv_plan(args, model, profiles=(missing,)).profile is None
    no_router = replace(QWEN36, router=None, hybrid_cache=False)
    plan = resolve_rvv_plan(args, model, profiles=(no_router,))
    assert plan.profile is no_router and not plan.hybrid_cache


def test_hardware_rechecked_in_worker(model_args, evb2):
    from vllm.v1.worker.cpu.rvv.rvv_worker import RVVCPUWorker

    args = EngineArgs(**model_args())
    config = args.create_engine_config()
    evb2.rvv_bf16_tile.return_value = 32
    with pytest.raises(RuntimeError, match="VLEN 128"):
        RVVCPUWorker.resolve_rvv_runtime(config, load_dummy_weights=False)
    plan = resolve_rvv_plan(args, config.model_config)
    assert plan.profile is None and not plan.hybrid_cache
