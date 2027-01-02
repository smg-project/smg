"""Tests for vLLM servicer start defaults (``SMG_VLLM_SERVICER_DEFAULTS``)."""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import dataclasses
import enum
import importlib.machinery
import io
import json
import logging
import sys
import types

import pytest
from smg_grpc_servicer.rust_lifecycle import ServicerConfigError
from smg_grpc_servicer.vllm import capture_cap, launcher_switch, plugin, rust, start_defaults
from smg_grpc_servicer.vllm.start_defaults import (
    DEFAULT_MAX_NUM_SEQS_MULTI_TP,
    DEFAULT_MAX_NUM_SEQS_TP1,
    START_DEFAULTS_ENV,
    apply_start_defaults,
    default_max_num_seqs_cap,
    start_defaults_enabled,
)

GIB = 1024**3


class _CUDAGraphMode(enum.Enum):
    NONE = (0, 0)
    FULL_AND_PIECEWISE = (1, 1)


class _KVRole(enum.Enum):
    PRODUCER = "kv_producer"


@dataclasses.dataclass
class _CompilationConfig:
    cudagraph_mode: object = None
    cudagraph_capture_sizes: list[int] | None = None
    max_cudagraph_capture_size: int | None = None


def _ns(**overrides) -> argparse.Namespace:
    values = {
        "max_num_seqs": 1024,
        "tensor_parallel_size": 1,
        "pipeline_parallel_size": 1,
        "max_num_batched_tokens": None,
        "enforce_eager": False,
        "speculative_config": None,
        "compilation_config": _CompilationConfig(),
        "kv_transfer_config": None,
        "ec_transfer_config": None,
        "runner": "auto",
        "task": "auto",
        "convert": "auto",
    }
    values.update(overrides)
    return argparse.Namespace(**values)


def _mock_cuda_platform(
    monkeypatch,
    *,
    is_cuda=True,
    memory=80 * GIB,
    capability=(9, 0),
    device_name="NVIDIA H100 80GB HBM3",
    capability_family_100=None,
):
    class _Platform:
        def is_cuda(self):
            return is_cuda

        def get_device_total_memory(self):
            if isinstance(memory, BaseException):
                raise memory
            return memory

        def get_device_capability(self):
            if isinstance(capability, BaseException):
                raise capability
            return capability

        def get_device_name(self):
            if isinstance(device_name, BaseException):
                raise device_name
            return device_name

        def is_device_capability_family(self, family):
            if capability_family_100 is not None:
                return family == 100 and capability_family_100
            if isinstance(capability, BaseException):
                raise capability
            major = capability.major if hasattr(capability, "major") else capability[0]
            return int(major) * 10 == family

    if memory is None:
        delattr(_Platform, "get_device_total_memory")
    if capability_family_100 is False:
        delattr(_Platform, "is_device_capability_family")
    plat_mod = types.ModuleType("vllm.platforms")
    plat_mod.current_platform = _Platform()
    if "vllm" not in sys.modules:
        pkg = types.ModuleType("vllm")
        pkg.__path__ = []
        monkeypatch.setitem(sys.modules, "vllm", pkg)
    monkeypatch.setattr(sys.modules["vllm"], "platforms", plat_mod, raising=False)
    monkeypatch.setitem(sys.modules, "vllm.platforms", plat_mod)


@pytest.fixture(autouse=True)
def _reset_logged(monkeypatch, mock_vllm_runner_resolver):
    monkeypatch.setattr(start_defaults, "_logged", set())
    monkeypatch.delenv(START_DEFAULTS_ENV, raising=False)
    _mock_cuda_platform(monkeypatch)
    mock_vllm_runner_resolver(lambda _args: "generate")
    loggers = (logging.getLogger("vllm"), logging.getLogger("smg_grpc_servicer"))
    saved = [(lg, list(lg.handlers), lg.level, lg.propagate) for lg in loggers]
    for lg in loggers:
        lg.handlers = []
        lg.setLevel(logging.NOTSET)
        lg.propagate = True
    try:
        yield
    finally:
        for lg, handlers, level, propagate in saved:
            lg.handlers = handlers
            lg.setLevel(level)
            lg.propagate = propagate


# ---------------------------------------------------------------------------
# Environment control
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("raw", [None, "", "auto", " Auto ", "on", "1", "true", "yes"])
def test_env_enabled_values(raw):
    env = {} if raw is None else {START_DEFAULTS_ENV: raw}
    assert start_defaults_enabled(env) is True


@pytest.mark.parametrize("raw", ["off", " OFF ", "engine", "0", "false", "no"])
def test_env_disabled_values(raw):
    assert start_defaults_enabled({START_DEFAULTS_ENV: raw}) is False


@pytest.mark.parametrize("raw", ["bogus", "maybe", "2", "disable"])
def test_env_invalid_value_raises_config_error(raw):
    with pytest.raises(ServicerConfigError) as exc:
        start_defaults_enabled({START_DEFAULTS_ENV: raw})
    assert isinstance(exc.value, ValueError)
    assert START_DEFAULTS_ENV in str(exc.value)
    assert repr(raw) in str(exc.value)


# ---------------------------------------------------------------------------
# Cap selection, unstated defaults, opt-outs, and never-raise invariant
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("tp", "want"),
    [
        (None, DEFAULT_MAX_NUM_SEQS_TP1),
        (1, DEFAULT_MAX_NUM_SEQS_TP1),
        ("1", DEFAULT_MAX_NUM_SEQS_TP1),
        (2, DEFAULT_MAX_NUM_SEQS_MULTI_TP),
        ("2", DEFAULT_MAX_NUM_SEQS_MULTI_TP),
        (4, DEFAULT_MAX_NUM_SEQS_MULTI_TP),
        (8, DEFAULT_MAX_NUM_SEQS_MULTI_TP),
    ],
)
def test_unstated_default_1024_caps_by_tp_and_logs_once(caplog, tp, want):
    ns = _ns(max_num_seqs=1024, tensor_parallel_size=tp)
    with caplog.at_level(logging.INFO, logger="smg_grpc_servicer"):
        applied = apply_start_defaults(ns, environ={})
        again = apply_start_defaults(ns, environ={})
        fresh = _ns(max_num_seqs=1024, tensor_parallel_size=tp)
        fresh_applied = apply_start_defaults(fresh, environ={})
    assert default_max_num_seqs_cap(ns) == want
    assert applied == {"max_num_seqs": want}
    assert again == {}
    assert fresh_applied == {"max_num_seqs": want}
    assert ns.max_num_seqs == want
    assert fresh.max_num_seqs == want
    assert not any(k.startswith("_smg_") for k in vars(ns))
    lines = [r.getMessage() for r in caplog.records if "Start default:" in r.getMessage()]
    assert len(lines) == 1
    assert f"--max-num-seqs {want}" in lines[0]
    assert "1024" in lines[0]
    assert "--max-num-seqs" in lines[0]
    assert f"{START_DEFAULTS_ENV}=off" in lines[0]


@pytest.mark.parametrize(
    ("argv", "max_num_seqs", "tp"),
    [
        (["--max-num-seqs", "1024"], 1024, 1),
        (["--max-num-seqs=1024"], 1024, 2),
        (["--max_num_seqs", "1024"], 1024, 1),
        (["--max_num_seqs=1024"], 1024, 2),
        (["--max-num-seqs", "512"], 512, 1),
        (["--max-num-seqs", "64"], 64, 1),
    ],
)
def test_explicit_cli_max_num_seqs_never_overridden(caplog, argv, max_num_seqs, tp):
    ns = _ns(max_num_seqs=max_num_seqs, tensor_parallel_size=tp)
    before = dict(vars(ns))
    with caplog.at_level(logging.INFO, logger="smg_grpc_servicer"):
        applied = apply_start_defaults(ns, argv=argv, environ={})
    assert applied == {}
    assert vars(ns) == before
    assert not [r for r in caplog.records if "Start default:" in r.getMessage()]


def test_explicit_via_flag_never_overridden():
    ns_flag = _ns(max_num_seqs=1024)
    assert apply_start_defaults(ns_flag, explicit=True, environ={}) == {}
    assert ns_flag.max_num_seqs == 1024


def test_flag_after_double_dash_or_similar_prefix_still_caps():
    ns_dash = _ns(max_num_seqs=1024)
    assert apply_start_defaults(ns_dash, argv=["--", "--max-num-seqs", "1024"], environ={}) == {
        "max_num_seqs": 160
    }
    ns_prefix = _ns(max_num_seqs=1024)
    assert apply_start_defaults(ns_prefix, argv=["--max-num-seqs-extra", "1024"], environ={}) == {
        "max_num_seqs": 160
    }


@pytest.mark.parametrize("off", ["off", "0", "false", "no", "engine"])
def test_opt_out_env_leaves_default_untouched(caplog, off):
    ns = _ns(max_num_seqs=1024)
    with caplog.at_level(logging.INFO, logger="smg_grpc_servicer"):
        applied = apply_start_defaults(ns, environ={START_DEFAULTS_ENV: off})
    assert applied == {}
    assert ns.max_num_seqs == 1024
    assert not [r for r in caplog.records if "Start default:" in r.getMessage()]


@pytest.mark.parametrize(
    ("max_num_seqs", "tp"),
    [
        (128, 1),
        (160, 1),
        (64, 1),
        (128, 2),
        (256, 2),
        (0, 1),
        (-4, 1),
        (True, 1),
    ],
)
def test_already_smaller_or_invalid_default_is_never_raised(caplog, max_num_seqs, tp):
    ns = _ns(max_num_seqs=max_num_seqs, tensor_parallel_size=tp)
    with caplog.at_level(logging.INFO, logger="smg_grpc_servicer"):
        applied = apply_start_defaults(ns, environ={})
    assert applied == {}
    assert ns.max_num_seqs is max_num_seqs
    assert not [r for r in caplog.records if "Start default:" in r.getMessage()]


def test_unstated_256_caps_tp1_but_keeps_tp2():
    tp1 = _ns(max_num_seqs=256, tensor_parallel_size=1)
    tp2 = _ns(max_num_seqs=256, tensor_parallel_size=2)
    assert apply_start_defaults(tp1, environ={}) == {"max_num_seqs": 160}
    assert apply_start_defaults(tp2, environ={}) == {}
    assert (tp1.max_num_seqs, tp2.max_num_seqs) == (160, 256)


@pytest.mark.parametrize(
    ("step", "tp", "want"),
    [
        (128, 1, 1024),
        (160, 1, 1024),
        (256, 2, 1024),
        (512, 1, 160),
        (512, 2, 256),
    ],
)
def test_small_max_num_batched_tokens_skips_cap(step, tp, want):
    ns = _ns(max_num_seqs=1024, tensor_parallel_size=tp, max_num_batched_tokens=step)
    apply_start_defaults(ns, environ={})
    assert ns.max_num_seqs == want


# ---------------------------------------------------------------------------
# Platform default detection when parsed.max_num_seqs is None (vLLM 0.28+)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("is_cuda", "memory", "device_name", "want_default"),
    [
        (True, 180 * GIB, "NVIDIA H200", 1024),
        (True, 180 * GIB, "NVIDIA A100-180GB", 1024),
        (True, 80 * GIB, "NVIDIA H100 80GB HBM3", 1024),
        (True, 80 * GIB, "NVIDIA A100-SXM4-80GB", 256),
        (True, 48 * GIB, "NVIDIA L40S", 256),
        (True, 24 * GIB, "NVIDIA L4", 256),
        (True, 16 * GIB, "Tesla T4", 256),
        (False, 80 * GIB, "CPU", None),
        (True, None, "NVIDIA H100 80GB HBM3", None),
        (True, 0, "NVIDIA H100 80GB HBM3", None),
        (True, RuntimeError("nvml"), "NVIDIA H100 80GB HBM3", None),
        (True, 80 * GIB, RuntimeError("nvml-name"), None),
        (True, 80 * GIB, "", None),
    ],
)
def test_platform_memory_tiers_through_apply_start_defaults(
    monkeypatch, caplog, is_cuda, memory, device_name, want_default
):
    _mock_cuda_platform(
        monkeypatch, is_cuda=is_cuda, memory=memory, capability=(9, 0), device_name=device_name
    )
    tp1 = _ns(max_num_seqs=None, tensor_parallel_size=1)
    tp2 = _ns(max_num_seqs=None, tensor_parallel_size=2)
    with caplog.at_level(logging.INFO, logger="smg_grpc_servicer"):
        r1 = apply_start_defaults(tp1, environ={})
        r2 = apply_start_defaults(tp2, environ={})
    if want_default == 1024:
        assert (r1, tp1.max_num_seqs) == ({"max_num_seqs": 160}, 160)
        assert (r2, tp2.max_num_seqs) == ({"max_num_seqs": 256}, 256)
        assert any("default was 1024" in r.getMessage() for r in caplog.records)
    elif want_default == 256:
        assert (r1, tp1.max_num_seqs) == ({"max_num_seqs": 160}, 160)
        assert (r2, tp2.max_num_seqs) == ({}, None)
        assert any("default was 256" in r.getMessage() for r in caplog.records)
    else:
        assert (r1, tp1.max_num_seqs) == ({}, None)
        assert (r2, tp2.max_num_seqs) == ({}, None)


def test_missing_vllm_platforms_leaves_none_default_unset(monkeypatch, caplog):
    monkeypatch.delitem(sys.modules, "vllm.platforms", raising=False)
    pkg = types.ModuleType("vllm")
    pkg.__path__ = []
    monkeypatch.setitem(sys.modules, "vllm", pkg)
    ns = _ns(max_num_seqs=None, tensor_parallel_size=1)
    with caplog.at_level(logging.WARNING, logger="smg_grpc_servicer"):
        assert apply_start_defaults(ns, environ={}) == {}
    assert ns.max_num_seqs is None
    assert any("vllm.platforms" in r.getMessage() for r in caplog.records)


def test_none_default_uses_platform_inference_and_never_raises(monkeypatch):
    _mock_cuda_platform(monkeypatch, memory=80 * GIB)
    tp1 = _ns(max_num_seqs=None, tensor_parallel_size=1)
    tp2 = _ns(max_num_seqs=None, tensor_parallel_size=2)
    assert apply_start_defaults(tp1, environ={}) == {"max_num_seqs": 160}
    assert apply_start_defaults(tp2, environ={}) == {"max_num_seqs": 256}

    _mock_cuda_platform(monkeypatch, memory=48 * GIB, capability=(8, 9), device_name="NVIDIA L40S")
    med_tp1 = _ns(max_num_seqs=None, tensor_parallel_size=1)
    med_tp2 = _ns(max_num_seqs=None, tensor_parallel_size=2)
    assert apply_start_defaults(med_tp1, environ={}) == {"max_num_seqs": 160}
    assert apply_start_defaults(med_tp2, environ={}) == {}
    assert med_tp2.max_num_seqs is None

    _mock_cuda_platform(monkeypatch, is_cuda=False)
    non_cuda = _ns(max_num_seqs=None, tensor_parallel_size=1)
    assert apply_start_defaults(non_cuda, environ={}) == {}
    assert non_cuda.max_num_seqs is None


# ---------------------------------------------------------------------------
# Eligibility: PD roles, eager mode, PP, pooling runners, missing/frozen fields
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "overrides",
    [
        {"kv_transfer_config": types.SimpleNamespace(kv_role="kv_producer")},
        {"kv_transfer_config": types.SimpleNamespace(kv_role=_KVRole.PRODUCER)},
        {"kv_transfer_config": {"kv_role": "KV_PRODUCER"}},
        {"kv_transfer_config": '{"kv_role": "kv_producer"}'},
        {"ec_transfer_config": types.SimpleNamespace(ec_role="ec_producer")},
        {"ec_transfer_config": {"ec_role": "ec_producer"}},
        {"enforce_eager": True},
        {"speculative_config": {"method": "ngram"}},
        {"speculative_config": types.SimpleNamespace(method="eagle3")},
        {"compilation_config": _CompilationConfig(cudagraph_mode="NONE")},
        {"compilation_config": _CompilationConfig(cudagraph_mode=0)},
        {"compilation_config": _CompilationConfig(cudagraph_mode=_CUDAGraphMode.NONE)},
        {
            "compilation_config": _CompilationConfig(
                cudagraph_mode=types.SimpleNamespace(name="NONE")
            )
        },
        {"compilation_config": '{"cudagraph_mode": "NONE"}'},
        {"cudagraph_mode": "NONE"},
        {"cudagraph_mode": _CUDAGraphMode.NONE},
        {
            "cudagraph_mode": "FULL_AND_PIECEWISE",
            "compilation_config": _CompilationConfig(cudagraph_mode="NONE"),
        },
        {
            "cudagraph_mode": _CUDAGraphMode.FULL_AND_PIECEWISE,
            "compilation_config": _CompilationConfig(cudagraph_mode=_CUDAGraphMode.NONE),
        },
        {
            "cudagraph_mode": "NONE",
            "compilation_config": _CompilationConfig(cudagraph_mode="FULL_AND_PIECEWISE"),
        },
        {"pipeline_parallel_size": 2},
        {"runner": "pooling"},
        {"task": "embed"},
        {"convert": "embed"},
    ],
)
def test_ineligible_roles_and_modes_stay_untouched(caplog, overrides):
    ns = _ns(**overrides)
    before = dict(vars(ns))
    with caplog.at_level(logging.INFO, logger="smg_grpc_servicer"):
        applied = apply_start_defaults(ns, environ={})
    assert applied == {}
    assert vars(ns) == before
    assert not [r for r in caplog.records if "Start default:" in r.getMessage()]


@pytest.mark.parametrize(
    "overrides",
    [
        {"kv_transfer_config": types.SimpleNamespace(kv_role="kv_consumer")},
        {"kv_transfer_config": {"kv_role": "kv_consumer"}},
        {"kv_transfer_config": '{"kv_role": "kv_both"}'},
        {"kv_transfer_config": "{not json"},
        {"compilation_config": _CompilationConfig(cudagraph_mode=False)},
        {"compilation_config": _CompilationConfig(cudagraph_mode="FULL_AND_PIECEWISE")},
        {
            "compilation_config": _CompilationConfig(
                cudagraph_mode=_CUDAGraphMode.FULL_AND_PIECEWISE
            )
        },
        {"runner": "generate", "task": "generate", "convert": "none"},
    ],
)
def test_eligible_pd_decode_and_generation_modes_are_capped(overrides):
    ns = _ns(**overrides)
    assert apply_start_defaults(ns, environ={}) == {"max_num_seqs": 160}
    assert ns.max_num_seqs == 160


def test_missing_field_and_readonly_namespace_handled_cleanly(caplog):
    bare = argparse.Namespace(tensor_parallel_size=1)
    assert apply_start_defaults(bare, environ={}) == {}
    assert not hasattr(bare, "max_num_seqs")

    @dataclasses.dataclass(frozen=True)
    class _Frozen:
        max_num_seqs: int = 1024
        tensor_parallel_size: int = 1

    frozen = _Frozen()
    with caplog.at_level(logging.WARNING, logger="smg_grpc_servicer"):
        assert apply_start_defaults(frozen, environ={}) == {}
    assert any(
        "--max-num-seqs" in r.getMessage() and "keeping" in r.getMessage() for r in caplog.records
    )


# ---------------------------------------------------------------------------
# Plugin parse integration and ordering before capture_cap
# ---------------------------------------------------------------------------

_LAUNCHER = launcher_switch.LAUNCHERS[0].name


def _main_module(spec_name: str | None) -> types.ModuleType:
    mod = types.ModuleType("__main__")
    mod.__spec__ = None if spec_name is None else importlib.machinery.ModuleSpec(spec_name, None)
    return mod


@pytest.fixture
def parser_class(monkeypatch):
    class FlexibleArgumentParser(argparse.ArgumentParser):
        pass

    for name in ("vllm", "vllm.utils", "vllm.utils.argparse_utils"):
        mod = types.ModuleType(name)
        mod.__path__ = []
        monkeypatch.setitem(sys.modules, name, mod)
    sys.modules["vllm.utils.argparse_utils"].FlexibleArgumentParser = FlexibleArgumentParser
    monkeypatch.setenv("SMG_VLLM_SERVICER_IMPL", "python")
    monkeypatch.delenv(capture_cap.CAPTURE_CAP_ENV, raising=False)
    monkeypatch.setattr(plugin, "add_mm_arguments_to_grpc_parser", lambda parser: [])
    monkeypatch.setattr(plugin, "handoff_mm_flags", lambda parser, parsed: None)
    monkeypatch.setattr(capture_cap, "_logged", set())
    monkeypatch.setitem(sys.modules, "__main__", _main_module("vllm.entrypoints.cli.main"))
    for name in launcher_switch.LAUNCHER_MODULES:
        monkeypatch.delitem(sys.modules, name, raising=False)
    plugin.register()
    return FlexibleArgumentParser


def _serve_parser(parser_class, *, seq_default: int | None = None) -> argparse.ArgumentParser:
    parser = parser_class(prog="vllm serve")
    parser.add_argument("model", nargs="?")
    parser.add_argument("--grpc", action="store_true", default=False)
    parser.add_argument("--headless", action="store_true", default=False)
    parser.add_argument("--nnodes", type=int, default=1)
    parser.add_argument("--node-rank", type=int, default=0)
    parser.add_argument("--data-parallel-size", "-dp", type=int, default=1)
    parser.add_argument("--data-parallel-size-local", type=int, default=None)
    parser.add_argument("--data-parallel-start-rank", type=int, default=None)
    parser.add_argument("--data-parallel-rank", type=int, default=None)
    parser.add_argument("--data-parallel-hybrid-lb", action="store_true", default=False)
    parser.add_argument("--data-parallel-external-lb", action="store_true", default=False)
    parser.add_argument("--data-parallel-address", default=None)
    parser.add_argument("--data-parallel-rpc-port", type=int, default=None)
    parser.add_argument("--data-parallel-backend", default="mp")
    parser.add_argument("--distributed-executor-backend", default=None)
    parser.add_argument("--master-addr", default=None)
    parser.add_argument("--headless-client-handshake-address", default=None)
    parser.add_argument("--runner", default="auto")
    parser.add_argument("--max-num-seqs", type=int, default=seq_default)
    parser.add_argument("--tensor-parallel-size", "-tp", type=int, default=1)
    parser.add_argument("--pipeline-parallel-size", "-pp", type=int, default=1)
    parser.add_argument("--max-num-batched-tokens", type=int, default=None)
    parser.add_argument("--enforce-eager", action="store_true", default=False)
    parser.add_argument("--speculative-config", type=json.loads, default=None)
    parser.add_argument("--kv-transfer-config", type=json.loads, default=None)
    parser.add_argument("--max-cudagraph-capture-size", type=int, default=None)
    parser.add_argument("--compilation-config", default=_CompilationConfig())
    return parser


def test_plugin_grpc_serve_caps_before_capture_cap_on_vllm_default_none(parser_class, monkeypatch):
    _mock_cuda_platform(monkeypatch, memory=80 * GIB, capability=(8, 0))
    tp1 = _serve_parser(parser_class, seq_default=None).parse_args(["--grpc", "m"])
    assert tp1.max_num_seqs == 160
    # Running before handoff_capture_cap keeps capture cap at 512 instead of shrinking to 320.
    assert tp1.max_cudagraph_capture_size == 512

    tp2 = _serve_parser(parser_class, seq_default=None).parse_args(["--grpc", "m", "-tp", "2"])
    assert tp2.max_num_seqs == 256


def test_plugin_speculative_config_stays_untouched(parser_class, monkeypatch):
    _mock_cuda_platform(monkeypatch, memory=80 * GIB, capability=(8, 0))
    spec = '{"method":"eagle3","num_speculative_tokens":5}'
    none_parsed = _serve_parser(parser_class, seq_default=None).parse_args(
        ["--grpc", "m", "--speculative-config", spec]
    )
    assert none_parsed.max_num_seqs is None
    assert none_parsed.max_cudagraph_capture_size is None

    concrete = _serve_parser(parser_class, seq_default=1024).parse_args(
        ["--grpc", "m", "--speculative-config", spec]
    )
    assert concrete.max_num_seqs == 1024
    assert concrete.max_cudagraph_capture_size is None


def test_plugin_grpc_serve_respects_explicit_value_equal_to_parser_default(parser_class):
    parser = _serve_parser(parser_class, seq_default=1024)
    unstated = parser.parse_args(["--grpc", "m"])
    explicit_1024 = parser.parse_args(["--grpc", "m", "--max-num-seqs", "1024"])
    explicit_512 = parser.parse_args(["--grpc", "m", "--max-num-seqs", "512"])
    explicit_64 = parser.parse_args(["--grpc", "m", "--max-num-seqs", "64"])
    pre_ns = argparse.Namespace(max_num_seqs=1024)
    parser.parse_args(["--grpc", "m"], namespace=pre_ns)
    assert unstated.max_num_seqs == 160
    assert explicit_1024.max_num_seqs == 1024
    assert explicit_512.max_num_seqs == 512
    assert explicit_64.max_num_seqs == 64
    assert pre_ns.max_num_seqs == 1024

    # Default=None parser (vLLM 0.28+): non-None value (e.g. from --config YAML) is kept.
    none_parser = _serve_parser(parser_class, seq_default=None)
    assert none_parser.parse_args(["--grpc", "m", "--max-num-seqs", "1024"]).max_num_seqs == 1024
    cfg_ns = argparse.Namespace(max_num_seqs=1024)
    none_parser.parse_args(["--grpc", "m"], namespace=cfg_ns)
    assert cfg_ns.max_num_seqs == 1024

    # --config action populating namespace during parse (namespace=None, no --max-num-seqs in argv)
    # must be recognized via the parser-default difference check, not pre_stated.
    class _ConfigAction(argparse.Action):
        def __call__(self, parser, namespace, values, option_string=None):
            namespace.max_num_seqs = 1024

    none_parser.add_argument("--config", action=_ConfigAction)
    assert none_parser.parse_args(["--grpc", "m", "--config", "f.yaml"]).max_num_seqs == 1024

    # One-shot iterator passed to parse_known_args still detects explicit --max-num-seqs.
    iter_parsed, _ = parser.parse_known_args(iter(["--grpc", "m", "--max-num-seqs", "1024"]))
    assert iter_parsed.max_num_seqs == 1024


def test_plugin_stock_launcher_reads_sys_argv_when_args_is_none(parser_class, monkeypatch):
    monkeypatch.setitem(sys.modules, "__main__", _main_module(_LAUNCHER))
    stock = parser_class(prog="grpc_server")
    stock.add_argument("--port", type=int, default=50051)
    stock.add_argument("--max-num-seqs", type=int, default=1024)
    stock.add_argument("--tensor-parallel-size", type=int, default=1)
    monkeypatch.setattr(sys, "argv", ["grpc_server", "--max-num-seqs", "1024"])
    assert stock.parse_args().max_num_seqs == 1024
    monkeypatch.setattr(sys, "argv", ["grpc_server"])
    assert stock.parse_args().max_num_seqs == 160


def test_plugin_headless_and_stock_launcher_cap_while_http_stays_untouched(
    parser_class, monkeypatch, caplog
):
    _mock_cuda_platform(monkeypatch, memory=80 * GIB)
    headless_auto = _serve_parser(parser_class).parse_args(["--headless", "m", "-tp", "2"])
    assert headless_auto.max_num_seqs is None

    monkeypatch.setenv(START_DEFAULTS_ENV, "on")
    headless_on = _serve_parser(parser_class).parse_args(["--headless", "m", "-tp", "2"])
    assert headless_on.max_num_seqs == 256
    monkeypatch.delenv(START_DEFAULTS_ENV, raising=False)

    caplog.clear()
    with caplog.at_level(logging.INFO, logger="smg_grpc_servicer"):
        http = _serve_parser(parser_class, seq_default=1024).parse_args(["m"])
    assert http.max_num_seqs == 1024
    assert not [r for r in caplog.records if "Start default:" in r.getMessage()]

    monkeypatch.setitem(sys.modules, "__main__", _main_module(_LAUNCHER))
    stock = parser_class(prog="grpc_server")
    stock.add_argument("--port", type=int, default=50051)
    stock.add_argument("--max-num-seqs", type=int, default=None)
    stock.add_argument("--tensor-parallel-size", type=int, default=1)
    assert stock.parse_args([]).max_num_seqs == 160


def test_plugin_grpc_serve_opt_out_and_other_commands_untouched(parser_class, monkeypatch, caplog):
    _mock_cuda_platform(monkeypatch, memory=80 * GIB)
    monkeypatch.setenv(START_DEFAULTS_ENV, "off")
    with caplog.at_level(logging.INFO, logger="smg_grpc_servicer"):
        off_default = _serve_parser(parser_class, seq_default=1024).parse_args(["--grpc", "m"])
        off_none = _serve_parser(parser_class, seq_default=None).parse_args(["--grpc", "m"])
    assert off_default.max_num_seqs == 1024
    assert off_none.max_num_seqs is None
    assert not [r for r in caplog.records if "Start default:" in r.getMessage()]

    monkeypatch.delenv(START_DEFAULTS_ENV, raising=False)
    bench = parser_class(prog="vllm bench")
    bench.add_argument("--max-num-seqs", type=int, default=1024)
    assert bench.parse_args([]).max_num_seqs == 1024


def test_plugin_invalid_env_exits_2_on_grpc_and_is_ignored_on_http(
    parser_class, monkeypatch, capsys
):
    monkeypatch.setenv(START_DEFAULTS_ENV, "bogus")
    # Validated even when --max-num-seqs is explicitly given on a gRPC launch.
    with pytest.raises(SystemExit) as exc:
        _serve_parser(parser_class).parse_args(["--grpc", "m", "--max-num-seqs", "64"])
    assert exc.value.code == 2
    assert f"{START_DEFAULTS_ENV}='bogus'" in capsys.readouterr().err

    # HTTP launch is not owned by this package and ignores the variable.
    http = _serve_parser(parser_class, seq_default=1024).parse_args(["m"])
    assert http.max_num_seqs == 1024


@contextlib.contextmanager
def _no_handlers_anywhere():
    loggers = (
        logging.getLogger(),
        logging.getLogger("vllm"),
        logging.getLogger("smg_grpc_servicer"),
    )
    saved = [(list(lg.handlers), lg.level, lg.propagate) for lg in loggers]
    try:
        for lg in loggers:
            lg.handlers = []
            lg.setLevel(logging.WARNING if lg is loggers[0] else logging.NOTSET)
            lg.propagate = True
        yield
    finally:
        for lg, (handlers, level, propagate) in zip(loggers, saved, strict=True):
            lg.handlers = handlers
            lg.setLevel(level)
            lg.propagate = propagate


def test_start_default_log_replays_through_vllm_handlers_after_parse(parser_class, monkeypatch):
    monkeypatch.delenv("VLLM_LOGGING_LEVEL", raising=False)
    _mock_cuda_platform(monkeypatch, memory=80 * GIB)
    stream = io.StringIO()

    async def serve_grpc(_args):
        raise AssertionError("rust switch should intercept")

    async def serve_rust(_args):
        return 0

    monkeypatch.setattr(rust, "serve_rust", serve_rust)
    with _no_handlers_anywhere():
        parsed = _serve_parser(parser_class).parse_args(["--grpc", "m"])
        assert parsed.max_num_seqs == 160
        assert stream.getvalue() == ""
        handler = logging.StreamHandler(stream)
        handler.setFormatter(
            logging.Formatter("%(levelname)s [%(filename)s:%(lineno)d] %(message)s")
        )
        vllm_logger = logging.getLogger("vllm")
        vllm_logger.handlers = [handler]
        vllm_logger.setLevel(logging.INFO)
        parsed.servicer_impl = "rust"
        with pytest.raises(SystemExit):
            asyncio.run(launcher_switch.with_servicer_switch(serve_grpc)(parsed))
        lines = stream.getvalue().splitlines()

    sd_lines = [line for line in lines if "Start default: --max-num-seqs 160" in line]
    assert len(sd_lines) == 1
    assert sd_lines[0].startswith("INFO [start_defaults.py:")


def test_plugin_auto_pooling_embedding_model_stays_untouched(
    parser_class, monkeypatch, mock_vllm_runner_resolver
):
    _mock_cuda_platform(monkeypatch, memory=80 * GIB, capability=(9, 0))
    calls = []

    def _resolve(args):
        calls.append(args.model)
        return "pooling" if "embedding" in (args.model or "").lower() else "generate"

    mock_vllm_runner_resolver(_resolve)
    # Positional model_tag (real `vllm serve` CLI shape) without --runner.
    parser = parser_class(prog="vllm serve")
    parser.add_argument("model_tag", nargs="?")
    parser.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--grpc", action="store_true", default=False)
    parser.add_argument("--runner", default="auto")
    parser.add_argument("--max-num-seqs", type=int, default=None)
    parser.add_argument("--tensor-parallel-size", "-tp", type=int, default=1)
    parser.add_argument("--max-cudagraph-capture-size", type=int, default=None)
    parser.add_argument("--compilation-config", default=_CompilationConfig())

    embed = parser.parse_args(["--grpc", "Qwen/Qwen3-Embedding-0.6B"])
    assert embed.max_num_seqs is None
    assert embed.max_cudagraph_capture_size is None
    # start_defaults resolves runner_type once and shares it with capture_cap.
    assert calls == ["Qwen/Qwen3-Embedding-0.6B"]

    gen = parser.parse_args(["--grpc", "Qwen/Qwen3-8B"])
    assert gen.max_num_seqs == 160
    assert gen.max_cudagraph_capture_size == 1024
    assert calls == ["Qwen/Qwen3-Embedding-0.6B", "Qwen/Qwen3-8B"]

    # Even with start defaults opted out, capture_cap still probes and skips pooling models.
    monkeypatch.setenv(START_DEFAULTS_ENV, "off")
    embed_off = parser.parse_args(["--grpc", "Qwen/Qwen3-Embedding-0.6B"])
    assert embed_off.max_num_seqs is None
    assert embed_off.max_cudagraph_capture_size is None
    assert calls == ["Qwen/Qwen3-Embedding-0.6B", "Qwen/Qwen3-8B", "Qwen/Qwen3-Embedding-0.6B"]


def test_failed_memory_probe_logs_warning_and_leaves_window_unset(monkeypatch, caplog):
    _mock_cuda_platform(monkeypatch, memory=RuntimeError("nvml"), capability=(9, 0))
    with caplog.at_level(logging.WARNING, logger="smg_grpc_servicer"):
        ns = _ns(max_num_seqs=None, tensor_parallel_size=1)
        assert apply_start_defaults(ns, environ={}) == {}
    assert ns.max_num_seqs is None
    assert any(
        "probe failed" in r.getMessage() and "nvml" in r.getMessage() for r in caplog.records
    )


def test_plugin_config_action_equal_to_concrete_parser_default_preserved(parser_class, monkeypatch):
    _mock_cuda_platform(monkeypatch, memory=80 * GIB, capability=(9, 0))

    class _ConfigAction(argparse.Action):
        def __call__(self, parser, namespace, values, option_string=None):
            namespace.max_num_seqs = 1024

    for seq_default in (1024, None):
        parser = _serve_parser(parser_class, seq_default=seq_default)
        parser.add_argument("--config", action=_ConfigAction)
        from_cfg = parser.parse_args(["--grpc", "m", "--config", "f.yaml"])
        assert from_cfg.max_num_seqs == 1024
        unstated = parser.parse_args(["--grpc", "m"])
        assert unstated.max_num_seqs == 160


def test_plugin_nonpositive_explicit_capture_size_preserved(parser_class, monkeypatch):
    _mock_cuda_platform(monkeypatch, memory=80 * GIB, capability=(9, 0))
    for bad in (0, -1):
        parsed = _serve_parser(parser_class, seq_default=None).parse_args(
            ["--grpc", "m", "--max-cudagraph-capture-size", str(bad)]
        )
        assert parsed.max_cudagraph_capture_size == bad
        assert parsed.max_num_seqs is None

    cc_json = '{"max_cudagraph_capture_size": -1}'
    parsed_cc = _serve_parser(parser_class, seq_default=None).parse_args(
        ["--grpc", "m", "--compilation-config", cc_json]
    )
    assert parsed_cc.compilation_config == cc_json
    assert parsed_cc.max_cudagraph_capture_size is None


def test_plugin_multinode_http_and_grpc_pods_agree(parser_class, monkeypatch, capsys):
    _mock_cuda_platform(monkeypatch, memory=80 * GIB, capability=(9, 0))
    flags = ["m", "-tp", "16", "--nnodes", "2"]

    # Default (auto): HTTP leader and --headless worker both stay uncapped; multi-node gRPC too.
    http_leader = _serve_parser(parser_class).parse_args([*flags, "--node-rank", "0"])
    worker = _serve_parser(parser_class).parse_args([*flags, "--node-rank", "1", "--headless"])
    grpc_leader = _serve_parser(parser_class).parse_args(["--grpc", *flags, "--node-rank", "0"])
    assert http_leader.max_num_seqs is None
    assert worker.max_num_seqs is None
    assert grpc_leader.max_num_seqs is None

    # Multi-node DP (no --nnodes), including API-only head (--data-parallel-size-local 0).
    dp_api_head = _serve_parser(parser_class).parse_args(
        ["--grpc", "m", "-dp", "16", "--data-parallel-size-local", "0"]
    )
    dp_leader = _serve_parser(parser_class).parse_args(
        ["--grpc", "m", "-dp", "16", "--data-parallel-size-local", "8"]
    )
    dp_worker = _serve_parser(parser_class).parse_args(
        [
            "--headless",
            "m",
            "-dp",
            "16",
            "--data-parallel-size-local",
            "8",
            "--data-parallel-start-rank",
            "8",
        ]
    )
    assert dp_api_head.max_num_seqs is None
    assert dp_api_head.max_cudagraph_capture_size is None
    assert dp_leader.max_num_seqs is None
    assert dp_leader.max_cudagraph_capture_size is None
    assert dp_worker.max_num_seqs is None
    assert dp_worker.max_cudagraph_capture_size is None

    # External-LB / explicitly ranked DP (no --data-parallel-size-local): rank 0 matches rank 1.
    for tp_flags in ([], ["-tp", "2"]):
        rank0 = _serve_parser(parser_class).parse_args(
            ["--grpc", "m", "-dp", "2", "--data-parallel-rank", "0", *tp_flags]
        )
        rank1 = _serve_parser(parser_class).parse_args(
            ["--grpc", "m", "-dp", "2", "--data-parallel-rank", "1", *tp_flags]
        )
        assert (rank0.max_num_seqs, rank1.max_num_seqs) == (None, None)
        assert (rank0.max_cudagraph_capture_size, rank1.max_cudagraph_capture_size) == (None, None)
    for lb_flag in ("--data-parallel-hybrid-lb", "--data-parallel-external-lb"):
        lb_pod = _serve_parser(parser_class).parse_args(["--grpc", "m", "-dp", "2", lb_flag])
        assert lb_pod.max_num_seqs is None

    # Explicit =on on every multi-node gRPC pod caps both leader and --headless worker identically.
    monkeypatch.setenv(START_DEFAULTS_ENV, "on")
    grpc_on = _serve_parser(parser_class).parse_args(["--grpc", *flags, "--node-rank", "0"])
    worker_on = _serve_parser(parser_class).parse_args([*flags, "--node-rank", "1", "--headless"])
    assert (grpc_on.max_num_seqs, worker_on.max_num_seqs) == (256, 256)
    rank0_on = _serve_parser(parser_class).parse_args(
        ["--grpc", "m", "-dp", "2", "--data-parallel-rank", "0"]
    )
    rank1_on = _serve_parser(parser_class).parse_args(
        ["--grpc", "m", "-dp", "2", "--data-parallel-rank", "1"]
    )
    assert (rank0_on.max_num_seqs, rank1_on.max_num_seqs) == (160, 160)

    _mock_cuda_platform(monkeypatch, memory=RuntimeError("nvml"), capability=(9, 0))
    for rank in ("0", "1"):
        with pytest.raises(SystemExit) as exc:
            _serve_parser(parser_class).parse_args(
                ["--grpc", "m", "-dp", "2", "--data-parallel-rank", rank]
            )
        assert exc.value.code == 2
        assert "nvml" in capsys.readouterr().err


def test_plugin_sm10x_blackwell_stays_uncapped_preserving_1024_ceiling(parser_class, monkeypatch):
    _mock_cuda_platform(
        monkeypatch, memory=180 * GIB, capability=(10, 0), device_name="NVIDIA B200"
    )
    tp1 = _serve_parser(parser_class, seq_default=None).parse_args(["--grpc", "m"])
    tp2 = _serve_parser(parser_class, seq_default=None).parse_args(["--grpc", "m", "-tp", "2"])
    assert (tp1.max_num_seqs, tp1.max_cudagraph_capture_size) == (None, None)
    assert (tp2.max_num_seqs, tp2.max_cudagraph_capture_size) == (None, None)


def test_detect_engine_default_matches_vllm_batch_defaults_a100_and_small_gpu(monkeypatch, caplog):
    _mock_cuda_platform(
        monkeypatch, memory=80 * GIB, capability=(8, 0), device_name="NVIDIA A100-SXM4-80GB"
    )
    with caplog.at_level(logging.INFO, logger="smg_grpc_servicer"):
        tp2 = _ns(max_num_seqs=None, tensor_parallel_size=2)
        assert apply_start_defaults(tp2, environ={}) == {}
        assert tp2.max_num_seqs is None
        assert not [r for r in caplog.records if "Start default:" in r.getMessage()]
        tp1 = _ns(max_num_seqs=None, tensor_parallel_size=1)
        assert apply_start_defaults(tp1, environ={}) == {"max_num_seqs": 160}
    assert any("default was 256" in r.getMessage() for r in caplog.records)

    _mock_cuda_platform(monkeypatch, memory=16 * GIB, capability=(7, 5), device_name="Tesla T4")
    t4_tp1 = _ns(max_num_seqs=None, tensor_parallel_size=1)
    t4_tp2 = _ns(max_num_seqs=None, tensor_parallel_size=2)
    assert apply_start_defaults(t4_tp1, environ={}) == {"max_num_seqs": 160}
    assert apply_start_defaults(t4_tp2, environ={}) == {}
    assert t4_tp2.max_num_seqs is None


def test_runner_probe_failure_and_missing_arg_utils_fail_closed(
    monkeypatch, caplog, mock_vllm_runner_resolver
):
    _mock_cuda_platform(monkeypatch, memory=80 * GIB, capability=(9, 0))
    mock_vllm_runner_resolver(lambda _args: RuntimeError("hf-offline"))
    with caplog.at_level(logging.WARNING, logger="smg_grpc_servicer"):
        ns = _ns(max_num_seqs=None, runner="auto")
        assert apply_start_defaults(ns, environ={}) == {}
    assert ns.max_num_seqs is None
    assert any("hf-offline" in r.getMessage() for r in caplog.records)

    monkeypatch.setitem(sys.modules, "vllm.engine.arg_utils", None)
    auto_ns = _ns(max_num_seqs=None, runner="auto")
    assert apply_start_defaults(auto_ns, environ={}) == {}
    explicit_gen = _ns(max_num_seqs=None, runner="generate")
    assert apply_start_defaults(explicit_gen, environ={}) == {"max_num_seqs": 160}


def test_sm10x_capability_tuple_fallback_and_capability_error(monkeypatch, caplog):
    _mock_cuda_platform(
        monkeypatch,
        memory=180 * GIB,
        capability=(10, 0),
        device_name="NVIDIA B200",
        capability_family_100=False,
    )
    b200 = _ns(max_num_seqs=None, tensor_parallel_size=1)
    assert apply_start_defaults(b200, environ={}) == {}

    _mock_cuda_platform(
        monkeypatch,
        memory=80 * GIB,
        capability=RuntimeError("cc-err"),
        capability_family_100=False,
    )
    with caplog.at_level(logging.WARNING, logger="smg_grpc_servicer"):
        err_ns = _ns(max_num_seqs=None, tensor_parallel_size=1)
        assert apply_start_defaults(err_ns, environ={}) == {}
    assert any("cc-err" in r.getMessage() for r in caplog.records)


def test_plugin_sentinel_restores_caller_namespace_on_parse_exit(parser_class):
    parser = _serve_parser(parser_class, seq_default=1024)
    empty_ns = argparse.Namespace()
    with pytest.raises(SystemExit):
        parser.parse_known_args(["--grpc", "--help"], namespace=empty_ns)
    assert not hasattr(empty_ns, "max_num_seqs")

    none_ns = argparse.Namespace(max_num_seqs=None)
    with pytest.raises(SystemExit):
        parser.parse_known_args(["--grpc", "--max-num-seqs", "notanint"], namespace=none_ns)
    assert none_ns.max_num_seqs is None


def test_platform_import_oserror_does_not_abort_and_logs_warning(parser_class, monkeypatch, caplog):
    class _BrokenPlatforms(types.ModuleType):
        def __getattr__(self, name):
            if name == "current_platform":
                raise OSError("libcuda.so missing")
            raise AttributeError(name)

    monkeypatch.setitem(sys.modules, "vllm.platforms", _BrokenPlatforms("vllm.platforms"))
    with caplog.at_level(logging.WARNING, logger="smg_grpc_servicer"):
        parsed = _serve_parser(parser_class, seq_default=1024).parse_args(["--grpc", "m"])
        ns_none = _ns(max_num_seqs=None, tensor_parallel_size=1)
        assert apply_start_defaults(ns_none, environ={}) == {}
    assert parsed.max_num_seqs == 1024
    assert ns_none.max_num_seqs is None
    assert any("libcuda.so missing" in r.getMessage() for r in caplog.records)


def test_missing_or_non_cuda_platform_does_not_cap_concrete_default(monkeypatch, caplog):
    monkeypatch.delitem(sys.modules, "vllm.platforms", raising=False)
    pkg = types.ModuleType("vllm")
    pkg.__path__ = []
    monkeypatch.setitem(sys.modules, "vllm", pkg)
    with caplog.at_level(logging.WARNING, logger="smg_grpc_servicer"):
        unknown = _ns(max_num_seqs=1024, tensor_parallel_size=1)
        assert apply_start_defaults(unknown, environ={}) == {}
    assert unknown.max_num_seqs == 1024
    assert any("probe failed" in r.getMessage() for r in caplog.records)

    _mock_cuda_platform(monkeypatch, is_cuda=False)
    non_cuda = _ns(max_num_seqs=1024, tensor_parallel_size=1)
    assert apply_start_defaults(non_cuda, environ={}) == {}
    assert non_cuda.max_num_seqs == 1024


def test_plugin_opted_in_multinode_rejects_indeterminate_probes(
    parser_class, monkeypatch, capsys, mock_vllm_runner_resolver
):
    monkeypatch.setenv(START_DEFAULTS_ENV, "on")
    flags = ["m", "-tp", "16", "--nnodes", "2"]

    _mock_cuda_platform(monkeypatch, memory=80 * GIB, capability=(9, 0))
    leader = _serve_parser(parser_class, seq_default=1024).parse_args(
        ["--grpc", *flags, "--node-rank", "0"]
    )
    assert leader.max_num_seqs == 256

    # Worker-only capability failure must exit 2 instead of leaving 1024 while leader uses 256.
    _mock_cuda_platform(
        monkeypatch, memory=80 * GIB, capability=RuntimeError("cc-err"), capability_family_100=False
    )
    with pytest.raises(SystemExit) as exc:
        _serve_parser(parser_class, seq_default=1024).parse_args(
            [*flags, "--node-rank", "1", "--headless"]
        )
    assert exc.value.code == 2
    err = capsys.readouterr().err
    assert "cc-err" in err
    assert "--max-num-seqs" in err
    assert START_DEFAULTS_ENV in err

    # Worker where is_device_capability_family returns False because capability is None.
    _mock_cuda_platform(monkeypatch, memory=80 * GIB, capability=None, capability_family_100=False)
    sys.modules["vllm.platforms"].current_platform.is_device_capability_family = lambda _f: False
    with pytest.raises(SystemExit) as exc_none_cc:
        _serve_parser(parser_class, seq_default=1024).parse_args(
            [*flags, "--node-rank", "1", "--headless"]
        )
    assert exc_none_cc.value.code == 2
    assert "--max-num-seqs" in capsys.readouterr().err

    # Worker memory failure with seq_default=None also fails fast.
    _mock_cuda_platform(monkeypatch, memory=RuntimeError("nvml"), capability=(9, 0))
    with pytest.raises(SystemExit) as exc_mem:
        _serve_parser(parser_class, seq_default=None).parse_args(
            [*flags, "--node-rank", "1", "--headless"]
        )
    assert exc_mem.value.code == 2
    assert "nvml" in capsys.readouterr().err

    # Worker runner probe failure with --runner auto also fails fast.
    _mock_cuda_platform(monkeypatch, memory=80 * GIB, capability=(9, 0))
    mock_vllm_runner_resolver(lambda _args: RuntimeError("hf-offline"))
    with pytest.raises(SystemExit) as exc_run:
        _serve_parser(parser_class, seq_default=1024).parse_args(
            [*flags, "--node-rank", "1", "--headless"]
        )
    assert exc_run.value.code == 2
    assert "hf-offline" in capsys.readouterr().err

    # Worker with missing vllm.platforms also fails fast (with healthy runner restored).
    mock_vllm_runner_resolver(lambda _args: "generate")
    monkeypatch.delitem(sys.modules, "vllm.platforms", raising=False)
    monkeypatch.delattr(sys.modules["vllm"], "platforms", raising=False)
    with pytest.raises(SystemExit) as exc_imp:
        _serve_parser(parser_class, seq_default=1024).parse_args(
            [*flags, "--node-rank", "1", "--headless"]
        )
    assert exc_imp.value.code == 2
    imp_err = capsys.readouterr().err
    assert "vllm.platforms" in imp_err
    assert "--max-num-seqs" in imp_err

    # Explicit shared --max-num-seqs bypasses probing and succeeds on the failing worker.
    explicit = _serve_parser(parser_class, seq_default=1024).parse_args(
        [*flags, "--node-rank", "1", "--headless", "--max-num-seqs", "256"]
    )
    assert explicit.max_num_seqs == 256

    # Default auto mode leaves multi-node launches untouched without probing.
    monkeypatch.setenv(START_DEFAULTS_ENV, "auto")
    auto_worker = _serve_parser(parser_class, seq_default=1024).parse_args(
        [*flags, "--node-rank", "1", "--headless"]
    )
    assert auto_worker.max_num_seqs == 1024


def test_plugin_standalone_zmq_headless_warns_on_probe_failure(
    parser_class, monkeypatch, caplog, capsys
):
    zmq_base = [
        "m",
        "--headless",
        "--data-parallel-size",
        "1",
        "--data-parallel-size-local",
        "1",
        "--data-parallel-address",
        "127.0.0.1",
        "--data-parallel-rpc-port",
        "24321",
    ]
    # Conservative headless exclusion stays active under default auto mode.
    _mock_cuda_platform(monkeypatch, memory=80 * GIB, capability=(9, 0))
    assert _serve_parser(parser_class, seq_default=None).parse_args(zmq_base).max_num_seqs is None

    # Under explicit =on, a healthy probe caps standalone ZMQ workers normally.
    monkeypatch.setenv(START_DEFAULTS_ENV, "on")
    assert _serve_parser(parser_class, seq_default=None).parse_args(zmq_base).max_num_seqs == 160
    assert (
        _serve_parser(parser_class, seq_default=None)
        .parse_args([*zmq_base, "-tp", "2"])
        .max_num_seqs
        == 256
    )

    # Under =on, a failed probe warns and preserves the engine default on confirmed single-node
    # headless launches (dp=1, grouped dp=2, IPv6 loopback, localhost).
    _mock_cuda_platform(monkeypatch, memory=RuntimeError("nvml"), capability=(9, 0))
    for extra_args in (
        zmq_base,
        [
            "m",
            "--headless",
            "--data-parallel-size",
            "2",
            "--data-parallel-size-local",
            "2",
            "--data-parallel-address",
            "127.0.0.1",
            "--data-parallel-rpc-port",
            "24321",
        ],
        [
            "m",
            "--headless",
            "--data-parallel-size",
            "1",
            "--data-parallel-size-local",
            "1",
            "--data-parallel-address",
            "::1",
            "--data-parallel-rpc-port",
            "24321",
        ],
        [
            "m",
            "--headless",
            "--data-parallel-size",
            "1",
            "--data-parallel-size-local",
            "1",
            "--data-parallel-address",
            "[::1]",
            "--master-addr",
            "127.0.0.1",
            "--headless-client-handshake-address",
            "tcp://127.0.0.1:5555",
        ],
        [
            "m",
            "--headless",
            "--data-parallel-size",
            "1",
            "--data-parallel-size-local",
            "1",
            "--data-parallel-address",
            "localhost",
            "--headless-client-handshake-address",
            "ipc:///tmp/smg.sock",
        ],
    ):
        caplog.clear()
        with caplog.at_level(logging.WARNING, logger="smg_grpc_servicer"):
            parsed = _serve_parser(parser_class, seq_default=None).parse_args(extra_args)
        assert parsed.max_num_seqs is None
        assert any("nvml" in r.getMessage() for r in caplog.records)

    # Remote or unconfirmed headless launches still exit 2 on probe failure under =on.
    for remote_args in (
        [
            "m",
            "--headless",
            "--data-parallel-size",
            "1",
            "--data-parallel-size-local",
            "1",
            "--data-parallel-address",
            "10.0.0.1",
            "--data-parallel-rpc-port",
            "24321",
        ],
        ["m", "--headless", "-tp", "2"],
        [
            "m",
            "--headless",
            "--data-parallel-size",
            "1",
            "--data-parallel-size-local",
            "1",
            "--data-parallel-address",
            "[127.0.0.1",
        ],
        [*zmq_base, "--master-addr", "10.0.0.1"],
        [*zmq_base, "--headless-client-handshake-address", "tcp://10.0.0.1:5555"],
        [*zmq_base, "--data-parallel-backend", "ray"],
        [*zmq_base, "--distributed-executor-backend", "ray"],
        [*zmq_base, "--nnodes", "2"],
        [
            "m",
            "--headless",
            "--data-parallel-size",
            "2",
            "--data-parallel-size-local",
            "1",
            "--data-parallel-address",
            "127.0.0.1",
        ],
    ):
        with pytest.raises(SystemExit) as exc:
            _serve_parser(parser_class, seq_default=None).parse_args(remote_args)
        assert exc.value.code == 2
        assert "nvml" in capsys.readouterr().err


def test_plugin_standalone_headless_probe_warning_reaches_stderr_without_root_handler(
    parser_class, monkeypatch, capsys
):
    zmq_base = [
        "m",
        "--headless",
        "--data-parallel-size",
        "1",
        "--data-parallel-size-local",
        "1",
        "--data-parallel-address",
        "127.0.0.1",
        "--data-parallel-rpc-port",
        "24321",
    ]
    monkeypatch.setenv(START_DEFAULTS_ENV, "on")
    _mock_cuda_platform(monkeypatch, memory=RuntimeError("nvml"), capability=(9, 0))
    pkg_logger = logging.getLogger("smg_grpc_servicer")

    with _no_handlers_anywhere():
        capsys.readouterr()
        parsed = _serve_parser(parser_class, seq_default=None).parse_args(zmq_base)
        err = capsys.readouterr().err
        held_messages = [
            rec.getMessage() for h in pkg_logger.handlers for rec in getattr(h, "records", ())
        ]
    assert parsed.max_num_seqs is None
    assert "Start default probe failed (nvml)" in err
    assert "--max-num-seqs" in err
    assert not any("Start default probe failed" in m for m in held_messages)

    with _no_handlers_anywhere():
        capsys.readouterr()
        ns = _ns(
            max_num_seqs=None,
            headless=True,
            data_parallel_size=1,
            data_parallel_size_local=1,
            data_parallel_address="127.0.0.1",
        )
        assert apply_start_defaults(ns, environ={START_DEFAULTS_ENV: "on"}) == {}
        direct_err = capsys.readouterr().err
        direct_handlers = list(pkg_logger.handlers)
    assert "Start default probe failed (nvml)" in direct_err
    assert direct_handlers == []

    stream = io.StringIO()
    with _no_handlers_anywhere():
        capsys.readouterr()
        vllm_logger = logging.getLogger("vllm")
        vllm_logger.handlers = [logging.StreamHandler(stream)]
        vllm_logger.setLevel(logging.INFO)
        parsed_vllm = _serve_parser(parser_class, seq_default=None).parse_args(zmq_base)
        vllm_err = capsys.readouterr().err
    assert parsed_vllm.max_num_seqs is None
    assert "Start default probe failed (nvml)" in stream.getvalue()
    assert vllm_err == ""


def test_dead_detect_wrapper_removed():
    assert not hasattr(start_defaults, "detect_engine_default_max_num_seqs")


def test_plugin_multinode_runner_handoff_asymmetric_ranks_agree(
    parser_class, monkeypatch, mock_vllm_runner_resolver
):
    monkeypatch.setenv(START_DEFAULTS_ENV, "on")
    monkeypatch.setenv(capture_cap.CAPTURE_CAP_ENV, "1024")
    mock_vllm_runner_resolver(
        lambda args: "pooling" if "embedding" in (args.model or "").lower() else "generate"
    )

    api_head_argv = [
        "--grpc",
        "Qwen/Qwen3-Embedding-0.6B",
        "-dp",
        "16",
        "--data-parallel-size-local",
        "0",
    ]
    worker_argv = [
        "--headless",
        "Qwen/Qwen3-Embedding-0.6B",
        "-dp",
        "16",
        "--data-parallel-size-local",
        "8",
        "--data-parallel-start-rank",
        "8",
    ]
    leader_argv = [
        "--grpc",
        "Qwen/Qwen3-Embedding-0.6B",
        "-dp",
        "16",
        "--data-parallel-size-local",
        "8",
    ]

    # Auto runner: inferred pooling from SM90 start_defaults must not diverge from non-CUDA / SM10.
    _mock_cuda_platform(monkeypatch, is_cuda=False)
    api_head = _serve_parser(parser_class).parse_args(api_head_argv)
    _mock_cuda_platform(monkeypatch, memory=80 * GIB, capability=(9, 0))
    worker = _serve_parser(parser_class).parse_args(worker_argv)
    _mock_cuda_platform(
        monkeypatch, memory=180 * GIB, capability=(10, 0), device_name="NVIDIA B200"
    )
    sm10_leader = _serve_parser(parser_class).parse_args(leader_argv)
    assert (api_head.max_num_seqs, worker.max_num_seqs, sm10_leader.max_num_seqs) == (
        None,
        None,
        None,
    )
    assert (
        api_head.max_cudagraph_capture_size,
        worker.max_cudagraph_capture_size,
        sm10_leader.max_cudagraph_capture_size,
    ) == (1024, 1024, 1024)

    # Explicit --runner pooling still skips capture cap on every rank regardless of platform.
    _mock_cuda_platform(monkeypatch, is_cuda=False)
    api_head_exp = _serve_parser(parser_class).parse_args([*api_head_argv, "--runner", "pooling"])
    _mock_cuda_platform(monkeypatch, memory=80 * GIB, capability=(9, 0))
    worker_exp = _serve_parser(parser_class).parse_args([*worker_argv, "--runner", "pooling"])
    _mock_cuda_platform(
        monkeypatch, memory=180 * GIB, capability=(10, 0), device_name="NVIDIA B200"
    )
    leader_exp = _serve_parser(parser_class).parse_args([*leader_argv, "--runner", "pooling"])
    assert (
        api_head_exp.max_cudagraph_capture_size,
        worker_exp.max_cudagraph_capture_size,
        leader_exp.max_cudagraph_capture_size,
    ) == (None, None, None)


def test_plugin_blank_model_tag_resolves_same_runner_with_and_without_start_defaults(
    parser_class, monkeypatch, mock_vllm_runner_resolver
):
    _mock_cuda_platform(monkeypatch, memory=80 * GIB, capability=(9, 0))
    seen = []

    def _resolve(args):
        seen.append(args.model)
        return "pooling" if "embedding" in (args.model or "").lower() else "generate"

    mock_vllm_runner_resolver(_resolve)

    def _parser():
        parser = parser_class(prog="vllm serve")
        parser.add_argument("model_tag", nargs="?")
        parser.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
        parser.add_argument("--grpc", action="store_true", default=False)
        parser.add_argument("--runner", default="auto")
        parser.add_argument("--max-num-seqs", type=int, default=None)
        parser.add_argument("--tensor-parallel-size", "-tp", type=int, default=1)
        parser.add_argument("--max-cudagraph-capture-size", type=int, default=None)
        parser.add_argument("--compilation-config", default=_CompilationConfig())
        return parser

    argv = ["--grpc", "   ", "--model", "Qwen/Qwen3-Embedding-0.6B"]
    with_sd = _parser().parse_args(argv)
    monkeypatch.setenv(START_DEFAULTS_ENV, "off")
    without_sd = _parser().parse_args(argv)
    assert (with_sd.max_num_seqs, with_sd.max_cudagraph_capture_size) == (None, None)
    assert (without_sd.max_num_seqs, without_sd.max_cudagraph_capture_size) == (None, None)
    assert seen == ["Qwen/Qwen3-Embedding-0.6B", "Qwen/Qwen3-Embedding-0.6B"]


def test_plugin_failed_runner_lookup_not_retried_by_capture_cap(
    parser_class, monkeypatch, caplog, mock_vllm_runner_resolver
):
    _mock_cuda_platform(monkeypatch, memory=80 * GIB, capability=(9, 0))
    calls = []

    def _fail(args):
        calls.append(args.model)
        raise RuntimeError("hf-offline")

    mock_vllm_runner_resolver(_fail)
    with caplog.at_level(logging.INFO, logger="smg_grpc_servicer"):
        parsed = _serve_parser(parser_class).parse_args(["--grpc", "Qwen/Qwen3-8B"])
    assert parsed.max_num_seqs is None
    assert parsed.max_cudagraph_capture_size == 1024
    assert len(calls) == 1
    assert any(
        "CUDA-graph capture cap:" in r.getMessage()
        and "runner type unresolved (RuntimeError: hf-offline); treated as generate"
        in r.getMessage()
        for r in caplog.records
    )

    # When start_defaults fails during platform memory probe before looking up runner_type,
    # capture_cap still probes once and skips pooling checkpoints.
    _mock_cuda_platform(monkeypatch, memory=RuntimeError("nvml"), capability=(9, 0))
    embed_calls = []

    def _resolve_embed(args):
        embed_calls.append(args.model)
        return "pooling"

    mock_vllm_runner_resolver(_resolve_embed)
    embed = _serve_parser(parser_class).parse_args(["--grpc", "Qwen/Qwen3-Embedding-0.6B"])
    assert embed.max_num_seqs is None
    assert embed.max_cudagraph_capture_size is None
    assert embed_calls == ["Qwen/Qwen3-Embedding-0.6B"]


def test_plugin_external_launcher_multinode_agrees_across_ranks(
    parser_class, monkeypatch, capsys, mock_vllm_runner_resolver
):
    _mock_cuda_platform(monkeypatch, memory=80 * GIB, capability=(9, 0))
    argv = ["--grpc", "m", "--distributed-executor-backend", "external_launcher"]

    # Default auto mode: external_launcher is multi-node, so healthy and probe-failing ranks agree.
    mock_vllm_runner_resolver(lambda _args: "generate")
    ok_rank = _serve_parser(parser_class).parse_args(argv)
    mock_vllm_runner_resolver(lambda _args: RuntimeError("hf-offline"))
    fail_rank = _serve_parser(parser_class).parse_args(argv)
    assert (ok_rank.max_num_seqs, ok_rank.max_cudagraph_capture_size) == (None, None)
    assert (fail_rank.max_num_seqs, fail_rank.max_cudagraph_capture_size) == (None, None)

    # Explicit =on: healthy rank caps with multi-node 512 ceiling, failing rank fails fast (exit 2).
    monkeypatch.setenv(START_DEFAULTS_ENV, "on")
    mock_vllm_runner_resolver(lambda _args: "generate")
    on_ok = _serve_parser(parser_class).parse_args(argv)
    assert (on_ok.max_num_seqs, on_ok.max_cudagraph_capture_size) == (160, 512)
    mock_vllm_runner_resolver(lambda _args: RuntimeError("hf-offline"))
    with pytest.raises(SystemExit) as exc:
        _serve_parser(parser_class).parse_args(argv)
    assert exc.value.code == 2
    assert "hf-offline" in capsys.readouterr().err


def test_plugin_standalone_headless_preserves_pooling_handoff_while_unconfirmed_ignores(
    parser_class, monkeypatch, caplog, mock_vllm_runner_resolver
):
    _mock_cuda_platform(monkeypatch, memory=80 * GIB, capability=(9, 0))
    monkeypatch.setenv(START_DEFAULTS_ENV, "on")
    monkeypatch.setenv(capture_cap.CAPTURE_CAP_ENV, "1024")
    mock_vllm_runner_resolver(
        lambda args: "pooling" if "embedding" in (args.model or "").lower() else "generate"
    )

    standalone_base = [
        "Qwen/Qwen3-Embedding-0.6B",
        "--headless",
        "--data-parallel-size",
        "1",
        "--data-parallel-size-local",
        "1",
        "--data-parallel-address",
        "127.0.0.1",
        "--data-parallel-rpc-port",
        "24321",
    ]
    for standalone_argv in (
        standalone_base,
        [
            "Qwen/Qwen3-Embedding-0.6B",
            "--headless",
            "--data-parallel-size",
            "2",
            "--data-parallel-size-local",
            "2",
            "--data-parallel-address",
            "127.0.0.1",
        ],
        [
            "Qwen/Qwen3-Embedding-0.6B",
            "--headless",
            "--data-parallel-size",
            "1",
            "--data-parallel-size-local",
            "1",
            "--data-parallel-address",
            "[::1]",
            "--headless-client-handshake-address",
            "ipc:///tmp/smg.sock",
        ],
    ):
        parsed = _serve_parser(parser_class).parse_args(standalone_argv)
        assert (parsed.max_num_seqs, parsed.max_cudagraph_capture_size) == (None, None)

    # Without start_defaults, capture_cap still probes confirmed standalone headless workers.
    monkeypatch.setenv(START_DEFAULTS_ENV, "off")
    off_parsed = _serve_parser(parser_class).parse_args(standalone_base)
    assert (off_parsed.max_num_seqs, off_parsed.max_cudagraph_capture_size) == (None, None)

    # Distributed or unconfirmed headless launches still ignore inferred pooling handoffs.
    monkeypatch.setenv(START_DEFAULTS_ENV, "on")
    for non_standalone_argv in (
        ["Qwen/Qwen3-Embedding-0.6B", "--headless"],
        [
            "Qwen/Qwen3-Embedding-0.6B",
            "--headless",
            "--data-parallel-size",
            "1",
            "--data-parallel-size-local",
            "1",
            "--data-parallel-address",
            "10.0.0.1",
        ],
        [
            "Qwen/Qwen3-Embedding-0.6B",
            "--headless",
            "--data-parallel-size",
            "2",
            "--data-parallel-size-local",
            "1",
            "--data-parallel-address",
            "127.0.0.1",
        ],
        [*standalone_base, "--nnodes", "2"],
        [*standalone_base, "--master-addr", "10.0.0.1"],
        [*standalone_base, "--headless-client-handshake-address", "tcp://10.0.0.1:5555"],
        [*standalone_base, "--distributed-executor-backend", "ray"],
        [*standalone_base, "--distributed-executor-backend", "external_launcher"],
    ):
        distributed = _serve_parser(parser_class).parse_args(non_standalone_argv)
        assert (distributed.max_num_seqs, distributed.max_cudagraph_capture_size) == (None, 1024)

    # Explicit --runner pooling still skips capture cap on unconfirmed headless launches.
    explicit_pool = _serve_parser(parser_class).parse_args(
        ["Qwen/Qwen3-Embedding-0.6B", "--headless", "--runner", "pooling"]
    )
    assert explicit_pool.max_cudagraph_capture_size is None

    # Confirmed standalone headless worker with failed runner probe is not retried by capture_cap.
    calls = []

    def _fail(args):
        calls.append(args.model)
        raise RuntimeError("hf-offline")

    mock_vllm_runner_resolver(_fail)
    caplog.clear()
    with caplog.at_level(logging.INFO, logger="smg_grpc_servicer"):
        failed = _serve_parser(parser_class).parse_args(standalone_base)
    assert (failed.max_num_seqs, failed.max_cudagraph_capture_size) == (None, 1024)
    assert len(calls) == 1
    assert any(
        "CUDA-graph capture cap:" in r.getMessage()
        and "(multi-node default); runner type unresolved (RuntimeError: hf-offline); "
        "treated as generate"
        in r.getMessage()
        for r in caplog.records
    )

    # Standalone headless workers keep the multi-node GPU default (512) on SM 9.0 without knob.
    monkeypatch.delenv(capture_cap.CAPTURE_CAP_ENV, raising=False)
    mock_vllm_runner_resolver(lambda _args: "generate")
    headless_gen = _serve_parser(parser_class).parse_args(
        [
            "Qwen/Qwen3-8B",
            "--headless",
            "--data-parallel-size",
            "1",
            "--data-parallel-size-local",
            "1",
            "--data-parallel-address",
            "127.0.0.1",
            "--max-num-seqs",
            "64",
        ]
    )
    assert headless_gen.max_cudagraph_capture_size == 512


def test_plugin_multiline_runner_exception_flattens_capture_cap_line_and_logs_debug_traceback(
    parser_class, monkeypatch, caplog, mock_vllm_runner_resolver
):
    _mock_cuda_platform(monkeypatch, memory=80 * GIB, capability=(9, 0))
    mock_vllm_runner_resolver(lambda _args: ValueError("bad config\r\ncheck\tmodel"))

    with caplog.at_level(logging.DEBUG, logger="smg_grpc_servicer"):
        parsed = _serve_parser(parser_class).parse_args(["--grpc", "Qwen/Qwen3-8B"])
    assert parsed.max_num_seqs is None
    assert parsed.max_cudagraph_capture_size == 1024

    info_lines = [
        r.getMessage()
        for r in caplog.records
        if r.levelno == logging.INFO and r.getMessage().startswith("CUDA-graph capture cap:")
    ]
    assert len(info_lines) == 1
    assert "\n" not in info_lines[0] and "\r" not in info_lines[0] and "\t" not in info_lines[0]
    assert (
        "runner type unresolved (ValueError: bad config check model); treated as generate"
        in info_lines[0]
    )

    debug_tb = [
        r
        for r in caplog.records
        if r.levelno == logging.DEBUG
        and r.name == "smg_grpc_servicer.vllm.start_defaults"
        and r.exc_info is not None
    ]
    assert len(debug_tb) == 1
    assert isinstance(debug_tb[0].exc_info[1], ValueError)
    assert "bad config\r\ncheck\tmodel" in str(debug_tb[0].exc_info[1])


def test_plugin_standalone_headless_capture_cap_runner_probe_failure_warns_stderr(
    parser_class, monkeypatch, capsys, mock_vllm_runner_resolver
):
    _mock_cuda_platform(monkeypatch, memory=80 * GIB, capability=(9, 0))
    calls: list[str | None] = []

    def _fail(args):
        calls.append(args.model)
        raise OSError("hub 429")

    mock_vllm_runner_resolver(_fail)
    pkg_logger = logging.getLogger("smg_grpc_servicer")
    note = "runner type unresolved (OSError: hub 429); treated as generate"

    # Default auto mode: start_defaults skips headless, capture_cap probes and warns once with cap.
    argv_auto = ["--headless", "m", "--data-parallel-address", "127.0.0.1", "--max-num-seqs", "32"]
    with _no_handlers_anywhere():
        capsys.readouterr()
        parsed = _serve_parser(parser_class).parse_args(argv_auto)
        parsed_again = _serve_parser(parser_class).parse_args(argv_auto)
        err = capsys.readouterr().err
        handlers = list(pkg_logger.handlers)
    err_lines = err.splitlines()
    assert parsed.max_cudagraph_capture_size == 512
    assert parsed_again.max_cudagraph_capture_size == 512
    assert len(err_lines) == 1
    assert "CUDA-graph capture cap: 512," in err_lines[0] and note in err_lines[0]
    assert handlers == [] and calls == ["m", "m"]

    # Default auto mode with explicit cap env override also emits the applied 1024 cap on stderr.
    calls.clear()
    capture_cap._logged.clear()
    monkeypatch.setenv(capture_cap.CAPTURE_CAP_ENV, "1024")
    with _no_handlers_anywhere():
        capsys.readouterr()
        parsed_env = _serve_parser(parser_class, seq_default=None).parse_args(
            ["--headless", "m", "--data-parallel-address", "127.0.0.1"]
        )
        env_err = capsys.readouterr().err
    env_lines = env_err.splitlines()
    assert parsed_env.max_cudagraph_capture_size == 1024
    assert len(env_lines) == 1
    assert "CUDA-graph capture cap: 1024," in env_lines[0] and note in env_lines[0]
    assert calls == ["m"]

    # Explicit start_defaults=on: failed handoff warns once about applied capture cap on stderr.
    calls.clear()
    capture_cap._logged.clear()
    monkeypatch.setenv(START_DEFAULTS_ENV, "on")
    argv_handed = ["--headless", "m", "--data-parallel-address", "127.0.0.1"]
    with _no_handlers_anywhere():
        capsys.readouterr()
        handed = _serve_parser(parser_class, seq_default=None).parse_args(argv_handed)
        handed_again = _serve_parser(parser_class, seq_default=None).parse_args(argv_handed)
        handed_err = capsys.readouterr().err
        handed_handlers = list(pkg_logger.handlers)
    assert (handed.max_num_seqs, handed.max_cudagraph_capture_size) == (None, 1024)
    assert (handed_again.max_num_seqs, handed_again.max_cudagraph_capture_size) == (None, 1024)
    assert calls == ["m", "m"]
    assert "Start default probe failed (hub 429)" in handed_err
    cap_lines = [line for line in handed_err.splitlines() if "CUDA-graph capture cap:" in line]
    assert len(cap_lines) == 1
    assert "CUDA-graph capture cap: 1024," in cap_lines[0] and note in cap_lines[0]
    assert handed_handlers == []
