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
    detect_engine_default_max_num_seqs,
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


def _mock_cuda_platform(monkeypatch, *, is_cuda=True, memory=80 * GIB, capability=(9, 0)):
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

    if memory is None:
        delattr(_Platform, "get_device_total_memory")
    plat_mod = types.ModuleType("vllm.platforms")
    plat_mod.current_platform = _Platform()
    if "vllm" not in sys.modules:
        pkg = types.ModuleType("vllm")
        pkg.__path__ = []
        monkeypatch.setitem(sys.modules, "vllm", pkg)
    monkeypatch.setitem(sys.modules, "vllm.platforms", plat_mod)


@pytest.fixture(autouse=True)
def _reset_logged(monkeypatch):
    monkeypatch.setattr(start_defaults, "_logged", set())
    monkeypatch.delenv(START_DEFAULTS_ENV, raising=False)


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
    ("is_cuda", "memory", "capability", "want_default"),
    [
        (True, 80 * GIB, (9, 0), 1024),
        (True, 80 * GIB, (8, 0), 1024),
        (True, 48 * GIB, (8, 9), 256),
        (True, 24 * GIB, (8, 6), 256),
        (True, 16 * GIB, (7, 5), None),
        (False, 80 * GIB, (9, 0), None),
        (True, None, (9, 0), 1024),
        (True, RuntimeError("nvml"), (10, 0), 1024),
        (True, None, (12, 0), None),
        (True, None, (8, 0), None),
        (True, RuntimeError("nvml"), RuntimeError("nvml"), None),
    ],
)
def test_detect_engine_default_max_num_seqs(monkeypatch, is_cuda, memory, capability, want_default):
    _mock_cuda_platform(monkeypatch, is_cuda=is_cuda, memory=memory, capability=capability)
    assert detect_engine_default_max_num_seqs() == want_default


def test_detect_engine_default_when_vllm_platforms_missing(monkeypatch):
    monkeypatch.delitem(sys.modules, "vllm.platforms", raising=False)
    pkg = types.ModuleType("vllm")
    pkg.__path__ = []
    monkeypatch.setitem(sys.modules, "vllm", pkg)
    assert detect_engine_default_max_num_seqs() is None


def test_none_default_uses_platform_inference_and_never_raises_small_gpu(monkeypatch):
    _mock_cuda_platform(monkeypatch, memory=80 * GIB)
    tp1 = _ns(max_num_seqs=None, tensor_parallel_size=1)
    tp2 = _ns(max_num_seqs=None, tensor_parallel_size=2)
    assert apply_start_defaults(tp1, environ={}) == {"max_num_seqs": 160}
    assert apply_start_defaults(tp2, environ={}) == {"max_num_seqs": 256}

    _mock_cuda_platform(monkeypatch, memory=48 * GIB)
    med_tp1 = _ns(max_num_seqs=None, tensor_parallel_size=1)
    med_tp2 = _ns(max_num_seqs=None, tensor_parallel_size=2)
    assert apply_start_defaults(med_tp1, environ={}) == {"max_num_seqs": 160}
    assert apply_start_defaults(med_tp2, environ={}) == {}
    assert med_tp2.max_num_seqs is None

    _mock_cuda_platform(monkeypatch, memory=16 * GIB)
    small = _ns(max_num_seqs=None, tensor_parallel_size=1)
    assert apply_start_defaults(small, environ={}) == {}
    assert small.max_num_seqs is None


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
    headless = _serve_parser(parser_class).parse_args(["--headless", "m", "-tp", "2"])
    assert headless.max_num_seqs == 256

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
