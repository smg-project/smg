"""The CUDA-graph capture cap a gRPC launch derives from the admission step
(``smg_grpc_servicer.vllm.capture_cap``): the derivation table, the engine's
grid, the opt-out, and the plugin's parse step that puts the value where the
launcher builds the engine from."""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import copy
import dataclasses
import importlib.machinery
import io
import json
import logging
import sys
import types

import pytest
from smg_grpc_servicer.vllm import capture_cap, launcher_switch, plugin, rust
from smg_grpc_servicer.vllm.capture_cap import (
    CAPTURE_CAP_ENV,
    DEFAULT_CEILING,
    Probe,
    apply_capture_cap,
    capture_sizes,
    ceiling_from_setting,
    derive_capture_cap,
    grid_floor,
)

# ---------------------------------------------------------------------------
# The engine's grid and the ceiling knob
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("size", "floor"),
    [
        (0, 0),
        (1, 1),
        (3, 2),
        (7, 4),
        (8, 8),
        (100, 96),
        (248, 248),
        (255, 248),
        (256, 256),
        (300, 288),
        (512, 512),
        (1000, 992),
        (1024, 1024),
    ],
)
def test_the_grid_is_the_engines_capture_list(size, floor):
    """1, 2, 4, multiples of 8 up to 248, multiples of 16 from 256: the
    engine's own list rule, so a value on it is kept by the engine as it is."""
    assert grid_floor(size) == floor
    if floor:
        assert floor in capture_sizes(max(floor, 1))


def test_the_capture_list_sizes_say_what_a_cap_costs():
    assert capture_sizes(64) == [1, 2, 4, 8, 16, 24, 32, 40, 48, 56, 64]
    assert len(capture_sizes(64)) == 11
    assert len(capture_sizes(512)) == 51
    assert len(capture_sizes(1024)) == 83
    assert capture_sizes(512)[-3:] == [480, 496, 512]


@pytest.mark.parametrize(
    ("setting", "ceiling"),
    [
        (None, DEFAULT_CEILING),
        ("", DEFAULT_CEILING),
        ("auto", DEFAULT_CEILING),
        (" Auto ", DEFAULT_CEILING),
        ("engine", None),
        ("ENGINE", None),
        ("1024", 1024),
        ("1000", 992),
        ("256", 256),
        ("1", 1),
    ],
)
def test_the_knob_takes_auto_engine_or_a_ceiling_on_the_grid(setting, ceiling):
    assert ceiling_from_setting(setting) == ceiling


@pytest.mark.parametrize("setting", ["0", "-5", "lots", "512 tokens", "1.5"])
def test_the_knob_refuses_anything_else_by_name(setting):
    with pytest.raises(ValueError) as error:
        ceiling_from_setting(setting)
    assert CAPTURE_CAP_ENV in str(error.value)
    assert repr(setting) in str(error.value)


# ---------------------------------------------------------------------------
# The derivation table
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("max_num_seqs", "step", "setting", "cap"),
    [
        # The drill's setting: the engine's 64 becomes 512, the ceiling.
        (32, 16384, None, 512),
        # A step size under the ceiling is the cap itself: the engine captures
        # max_num_batched_tokens when it fits under the cap, grid or not.
        (32, 300, None, 300),
        (32, 100, None, 100),
        # A step the engine's default covers already: nothing to raise.
        (32, 64, None, None),
        (32, 48, None, None),
        # No step size: unbounded (the engine's own defaults are 2048 or more).
        (32, None, None, 512),
        # A window of 256 or more: the engine's default is the ceiling already.
        (256, 16384, None, None),
        (1024, 16384, None, None),
        (255, 16384, None, 512),
        # The opt-out, and the ceiling as a number.
        (32, 16384, "engine", None),
        (32, 16384, "auto", 512),
        (32, 16384, "1024", 1024),
        (32, 16384, "1000", 992),
        (32, 16384, "256", 256),
        (32, 16384, "48", None),
        (256, 16384, "1024", 1024),
        (32, 700, "1024", 700),
    ],
)
def test_the_cap_is_the_admission_step_under_the_ceiling_where_that_raises_the_default(
    max_num_seqs, step, setting, cap
):
    decision = derive_capture_cap(
        max_num_seqs=max_num_seqs, max_num_batched_tokens=step, setting=setting
    )
    assert decision.cap == cap
    assert decision.derived is (cap is not None)
    if cap is not None:
        assert decision.source == "derived"
        assert str(cap) in decision.detail
        assert f"--max-num-seqs {max_num_seqs}" in decision.detail


def test_a_derived_cap_is_the_step_size_or_on_the_grid():
    """What the engine keeps as given: its grid, or its own step size."""
    for max_num_seqs in (1, 4, 32, 100, 255):
        for step in (None, 5, 37, 100, 300, 512, 777, 16384):
            for setting in (None, "1000", "4096"):
                decision = derive_capture_cap(
                    max_num_seqs=max_num_seqs, max_num_batched_tokens=step, setting=setting
                )
                if decision.cap is None:
                    continue
                assert decision.cap > min(2 * max_num_seqs, 512)
                assert decision.cap == step or grid_floor(decision.cap) == decision.cap


def test_no_window_leaves_the_engines_default():
    decision = derive_capture_cap(max_num_seqs=None, max_num_batched_tokens=16384)
    assert decision.cap is None
    assert decision.source == "window"


@pytest.mark.parametrize(
    ("max_num_seqs", "step", "setting", "cap", "mentions"),
    [
        # A window of 255: the engine's list ends 510 at 496, so a ceiling of
        # 500 (496 on the grid) raises nothing and 512 does.
        (255, 16384, "500", None, "default 496 (twice --max-num-seqs 255, on the capture grid)"),
        (255, 16384, "512", 512, "default was 496 (twice --max-num-seqs 255, on the capture grid)"),
        # The step under twice the window: the engine's own cap is the step.
        (
            255,
            500,
            None,
            None,
            "default 500 (twice --max-num-seqs 255, at most the admission step)",
        ),
        (
            255,
            500,
            "1024",
            None,
            "default 500 (twice --max-num-seqs 255, at most the admission step)",
        ),
        # A window of 33: 66 ends at 64 on the grid, and at the step under it.
        (33, 16384, None, 512, "default was 64 (twice --max-num-seqs 33, on the capture grid)"),
        (33, 65, None, None, "default 65 (twice --max-num-seqs 33, at most the admission step)"),
    ],
)
def test_the_engines_default_is_read_as_its_list_ends_it(
    max_num_seqs, step, setting, cap, mentions
):
    """The engine truncates a default that is not its list's last entry (to
    the grid), and appends the step size where that fits under the default
    (the step is the cap then): the derivation compares against that value."""
    decision = derive_capture_cap(
        max_num_seqs=max_num_seqs, max_num_batched_tokens=step, setting=setting
    )
    assert decision.cap == cap
    assert mentions in decision.detail


PLATFORM_PAIR = "512 or 1024 by platform (--max-num-seqs unset"


@pytest.mark.parametrize(
    ("step", "setting", "cap", "mentions"),
    [
        (16384, "2048", 2048, f"default was {PLATFORM_PAIR}"),
        (16384, "1024", 1024, f"default was {PLATFORM_PAIR}"),
        (None, "2048", 2048, f"default was {PLATFORM_PAIR}"),
        # A ceiling under 1024 could lower the engine's own 1024 on the platform
        # whose default ceiling that is: kept out, and the line says so.
        (16384, "1000", None, "could lower it on the platform whose default ceiling is 1024"),
        (16384, "768", None, "could lower it on the platform whose default ceiling is 1024"),
        # The step under the default ceiling: the engine's own cap is the step.
        (300, "2048", None, "default 300 (--max-num-seqs unset"),
        (300, "2048", None, "at most the admission step) covers the admission step"),
        # The step between the two platform defaults: the 1024 one is the step.
        (700, "2048", 700, "512 or 700 by platform (--max-num-seqs unset"),
        (700, "2048", 700, "reach the default ceiling, at most the admission step)"),
        # A ceiling at or under the engine's default ceiling raises nothing.
        (16384, "512", None, f"default {PLATFORM_PAIR}"),
        (16384, "auto", None, f"default {PLATFORM_PAIR}"),
        (16384, None, None, f"default {PLATFORM_PAIR}"),
    ],
)
def test_a_recipes_ceiling_applies_when_the_window_is_left_to_the_engine(
    step, setting, cap, mentions
):
    """A recipe that leaves --max-num-seqs to the engine still gets the ceiling
    it set where that raises the engine's default on every platform (512, or
    1024 on one): a ceiling of 1024 or more applies; `auto` keeps the engine's
    default as before."""
    decision = derive_capture_cap(max_num_seqs=None, max_num_batched_tokens=step, setting=setting)
    assert decision.cap == cap
    assert mentions in decision.detail
    if cap is None:
        assert decision.source == "window"
    else:
        assert decision.source == "derived"
        assert str(cap) in decision.detail


def test_a_step_between_the_two_platform_defaults_is_named_as_the_step():
    """A window of 300 with a step of 550: 512, or 550 on the 1024 platform
    (the engine ends its list at the step there); a ceiling of 540 is kept and
    the line names the step, not the grid."""
    decision = derive_capture_cap(max_num_seqs=300, max_num_batched_tokens=550, setting="540")
    assert decision.cap is None
    assert "512 or 550 by platform (twice --max-num-seqs 300, at most the admission step" in (
        decision.detail
    )
    assert "on the capture grid" not in decision.detail


@pytest.mark.parametrize(
    ("max_num_seqs", "setting", "cap", "mentions"),
    [
        # A window of 512: the engine's default is 512, or 1024 on one platform.
        (512, "768", None, "512 or 1024 by platform (twice --max-num-seqs 512"),
        (512, "768", None, "could lower it on the platform whose default ceiling is 1024"),
        (512, "1024", 1024, "default was 512 or 1024 by platform"),
        (512, "2048", 2048, "default was 512 or 1024 by platform"),
        (512, None, None, "covers the admission step"),
        # A window of 300: 512, or 600 on the 1024 platform, which the engine's
        # list ends at 592; 768 raises both, and so does 600 (592 on the grid).
        (300, "768", 768, "default was 512 or 592 by platform (twice --max-num-seqs 300"),
        (300, "600", 592, "default was 512 or 592 by platform (twice --max-num-seqs 300, on the"),
        (300, "576", None, "could lower it on the platform whose default ceiling is 1024"),
        # A window of 511: 1022 ends at 1008 on the grid; 1008 raises 512 and equals it.
        (
            511,
            "1008",
            1008,
            "default was 512 or 1008 by platform (twice --max-num-seqs 511, on the",
        ),
        (
            511,
            "1000",
            None,
            "a cap of 992 (--max-num-batched-tokens 16384, ceiling 992) could lower",
        ),
        # A window of 256 or less: one default on every platform, as before.
        (256, "768", 768, "default was 512 (twice --max-num-seqs 256)"),
        (32, "768", 768, "default was 64 (twice --max-num-seqs 32)"),
    ],
)
def test_a_ceiling_never_lowers_the_engines_default_on_the_platform_with_the_higher_ceiling(
    max_num_seqs, setting, cap, mentions
):
    decision = derive_capture_cap(
        max_num_seqs=max_num_seqs, max_num_batched_tokens=16384, setting=setting
    )
    assert decision.cap == cap
    assert mentions in decision.detail


@pytest.mark.parametrize(
    ("kwargs", "source", "mentions"),
    [
        ({"explicit_cap": 128}, "operator", "max_cudagraph_capture_size=128"),
        ({"explicit_sizes": [8, 1, 4, 2]}, "operator", "cudagraph_capture_sizes=[1, 2, 4, 8]"),
        ({"enforce_eager": True}, "eager", "--enforce-eager"),
        ({"cudagraph_mode": "NONE"}, "eager", "cudagraph_mode NONE"),
        ({"cudagraph_mode": 0}, "eager", "cudagraph_mode NONE"),
        ({"cudagraph_mode": types.SimpleNamespace(name="NONE")}, "eager", "cudagraph_mode NONE"),
        ({"speculative": True}, "speculative", "speculative decoding"),
    ],
)
def test_an_operator_value_and_the_settings_that_make_the_default_better_are_kept(
    kwargs, source, mentions
):
    decision = derive_capture_cap(max_num_seqs=32, max_num_batched_tokens=16384, **kwargs)
    assert decision.cap is None
    assert decision.source == source
    assert mentions in decision.detail


@pytest.mark.parametrize(
    "mode", [None, "FULL_AND_PIECEWISE", 3, types.SimpleNamespace(name="FULL")]
)
def test_a_cudagraph_mode_with_graphs_derives(mode):
    decision = derive_capture_cap(
        max_num_seqs=32, max_num_batched_tokens=16384, cudagraph_mode=mode
    )
    assert decision.cap == 512


def test_the_opt_out_wins_over_everything_else():
    decision = derive_capture_cap(
        max_num_seqs=32, max_num_batched_tokens=16384, explicit_cap=128, setting="engine"
    )
    assert decision.cap is None
    assert decision.source == "engine"


# ---------------------------------------------------------------------------
# The namespace: where the value is read and where it is put
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class CompilationConfig:
    """The engine's compilation config, as far as the derivation reads it."""

    cudagraph_mode: object = None
    cudagraph_capture_sizes: list | None = None
    max_cudagraph_capture_size: int | None = None


def _namespace(**values) -> argparse.Namespace:
    defaults = {
        "max_num_seqs": 32,
        "max_num_batched_tokens": 16384,
        "max_cudagraph_capture_size": None,
        "cudagraph_capture_sizes": None,
        "compilation_config": CompilationConfig(),
        "enforce_eager": False,
        "speculative_config": None,
    }
    defaults.update(values)
    return argparse.Namespace(**defaults)


def test_a_derived_cap_goes_to_the_engines_top_level_flag():
    """The namespace carries the engine's own `--max-cudagraph-capture-size`:
    the derived cap is what that flag would have set, and the compilation
    config object (the parser's default, shared by every parse) is untouched."""
    parsed = _namespace()
    decision = apply_capture_cap(parsed, environ={})
    assert decision.cap == 512
    assert parsed.max_cudagraph_capture_size == 512
    assert parsed.compilation_config == CompilationConfig()


def test_a_derived_cap_goes_to_a_copy_of_the_compilation_config_without_the_flag():
    default = CompilationConfig()
    parsed = argparse.Namespace(
        max_num_seqs=32, max_num_batched_tokens=16384, compilation_config=default
    )
    decision = apply_capture_cap(parsed, environ={})
    assert decision.cap == 512
    assert parsed.compilation_config.max_cudagraph_capture_size == 512
    assert parsed.compilation_config is not default
    assert default.max_cudagraph_capture_size is None


def test_a_derived_cap_goes_into_a_dict_compilation_config():
    parsed = argparse.Namespace(
        max_num_seqs=32, max_num_batched_tokens=16384, compilation_config={}
    )
    assert apply_capture_cap(parsed, environ={}).cap == 512
    assert parsed.compilation_config == {"max_cudagraph_capture_size": 512}


def test_a_namespace_without_any_capture_field_gets_the_top_level_one():
    parsed = argparse.Namespace(max_num_seqs=32, max_num_batched_tokens=16384)
    assert apply_capture_cap(parsed, environ={}).cap == 512
    assert parsed.max_cudagraph_capture_size == 512


@pytest.mark.parametrize(
    "values",
    [
        {"max_cudagraph_capture_size": 128},
        {"cudagraph_capture_sizes": [1, 2, 4]},
        {"compilation_config": CompilationConfig(max_cudagraph_capture_size=128)},
        {"compilation_config": CompilationConfig(cudagraph_capture_sizes=[8])},
        {"compilation_config": {"max_cudagraph_capture_size": 128}},
        {"compilation_config": '{"max_cudagraph_capture_size": 128}'},
        {"compilation_config": CompilationConfig(cudagraph_mode="NONE")},
        {"enforce_eager": True},
        {"speculative_config": {"method": "ngram"}},
        {"max_num_seqs": None},
    ],
)
def test_the_operators_settings_on_the_namespace_are_kept(values):
    parsed = _namespace(**values)
    before = dict(vars(parsed))
    decision = apply_capture_cap(parsed, environ={})
    assert decision.cap is None
    assert vars(parsed) == before


def test_the_opt_out_is_read_from_the_environment():
    parsed = _namespace()
    decision = apply_capture_cap(parsed, environ={CAPTURE_CAP_ENV: "engine"})
    assert decision.cap is None
    assert parsed.max_cudagraph_capture_size is None
    assert apply_capture_cap(_namespace(), environ={CAPTURE_CAP_ENV: "1024"}).cap == 1024


def test_a_compilation_config_string_the_engine_would_refuse_is_left_to_it():
    parsed = _namespace(compilation_config="{not json")
    assert apply_capture_cap(parsed, environ={}).cap == 512
    assert parsed.compilation_config == "{not json"


# ---------------------------------------------------------------------------
# The plugin's parse step
# ---------------------------------------------------------------------------

OLD = launcher_switch.LAUNCHERS[-1].name


def _main_module(spec_name: str | None) -> types.ModuleType:
    main = types.ModuleType("__main__")
    main.__spec__ = None if spec_name is None else importlib.machinery.ModuleSpec(spec_name, None)
    return main


@pytest.fixture(autouse=True)
def python_servicer(monkeypatch, request):
    """These parses derive the Python servicer's capture cap: since the Rust
    servicer became the default, the Python one is an explicit choice (a test
    that sets the flag to rust still does so on its namespace). Pin GPU
    capability detection to None so hardware-agnostic cases stay deterministic
    on GPU runners."""
    monkeypatch.setenv("SMG_VLLM_SERVICER_IMPL", "python")
    if "detect_compute_capability" not in request.node.name:
        monkeypatch.setattr(
            capture_cap, "detect_compute_capability", lambda: Probe(), raising=False
        )
    if "mock_vllm_runner_resolver" not in request.fixturenames:
        monkeypatch.setattr(
            capture_cap, "detect_runner_type", lambda _parsed: "generate", raising=False
        )
    monkeypatch.setattr(capture_cap, "_logged", set())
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


@pytest.fixture
def parser_class(monkeypatch):
    """vLLM's parser class as the plugin wraps it, in a process without vLLM;
    the media flags' handoff (it writes to the environment) and the launcher
    modules are not this file's. One line per decision, per process: the
    record of logged decisions starts empty for every test."""

    class FlexibleArgumentParser(argparse.ArgumentParser):
        pass

    for name in ("vllm", "vllm.utils", "vllm.utils.argparse_utils"):
        module = types.ModuleType(name)
        module.__path__ = []
        monkeypatch.setitem(sys.modules, name, module)
    sys.modules["vllm.utils.argparse_utils"].FlexibleArgumentParser = FlexibleArgumentParser
    monkeypatch.setattr(plugin, "add_mm_arguments_to_grpc_parser", lambda parser: [])
    monkeypatch.setattr(plugin, "handoff_mm_flags", lambda parser, parsed: None)
    monkeypatch.setattr(plugin, "handoff_start_defaults", lambda *_a, **_k: None)
    monkeypatch.setitem(sys.modules, "__main__", _main_module("vllm.entrypoints.cli.main"))
    for name in launcher_switch.LAUNCHER_MODULES:
        monkeypatch.delitem(sys.modules, name, raising=False)
    monkeypatch.delenv(CAPTURE_CAP_ENV, raising=False)
    monkeypatch.setattr(capture_cap, "_logged", set())
    plugin.register()
    return FlexibleArgumentParser


def _serve_parser(
    parser_class, with_top_level_flag: bool = True, config_cls: type = CompilationConfig
) -> argparse.ArgumentParser:
    """`vllm serve`'s parser, as far as the derivation reads it: the engine's
    flags with their types and defaults (the compilation config's default is
    one object, built when the flag is defined)."""
    parser = parser_class(prog="vllm serve")
    parser.add_argument("model", nargs="?")
    parser.add_argument("--grpc", action="store_true", default=False)
    parser.add_argument("--headless", action="store_true", default=False)
    parser.add_argument("--nnodes", type=int, default=1)
    parser.add_argument("--node-rank", type=int, default=0)
    parser.add_argument("--data-parallel-size", type=int, default=None)
    parser.add_argument("--data-parallel-size-local", type=int, default=None)
    parser.add_argument("--data-parallel-start-rank", type=int, default=None)
    parser.add_argument("--data-parallel-address", default=None)
    parser.add_argument("--distributed-executor-backend", default=None)
    parser.add_argument("--runner", default="auto")
    parser.add_argument("--task", default="auto")
    parser.add_argument("--convert", default="auto")
    parser.add_argument("--max-num-seqs", type=int, default=None)
    parser.add_argument("--max-num-batched-tokens", type=int, default=None)
    parser.add_argument("--enforce-eager", action="store_true", default=False)
    parser.add_argument("--speculative-config", type=json.loads, default=None)
    parser.add_argument(
        "--compilation-config",
        type=lambda text: config_cls(**json.loads(text)),
        default=config_cls(),
    )
    if with_top_level_flag:
        parser.add_argument("--max-cudagraph-capture-size", type=int, default=None)
        parser.add_argument("--cudagraph-capture-sizes", type=int, nargs="+", default=None)
    return parser


DRILL = ["m", "--max-num-seqs", "32", "--max-num-batched-tokens", "16384"]


def test_a_grpc_serve_parse_carries_the_derived_cap(parser_class, caplog):
    parser = _serve_parser(parser_class)
    with caplog.at_level(logging.INFO, logger="smg_grpc_servicer"):
        parsed = parser.parse_args(["--grpc", *DRILL])
    assert parsed.max_cudagraph_capture_size == 512
    assert parsed.compilation_config == CompilationConfig()
    lines = [
        record.getMessage() for record in caplog.records if "capture cap" in record.getMessage()
    ]
    assert len(lines) == 1
    assert "512, derived from the admission step (--max-num-batched-tokens 16384" in lines[0]
    assert "default was 64 (twice --max-num-seqs 32)" in lines[0]


def test_a_headless_serve_parse_carries_the_same_cap(parser_class):
    parsed = _serve_parser(parser_class).parse_args(["--headless", *DRILL])
    assert parsed.max_cudagraph_capture_size == 512


def test_an_http_serve_parse_keeps_the_engines_default(parser_class, caplog):
    with caplog.at_level(logging.INFO, logger="smg_grpc_servicer"):
        parsed = _serve_parser(parser_class).parse_args(DRILL)
    assert parsed.max_cudagraph_capture_size is None
    assert not [record for record in caplog.records if "capture cap" in record.getMessage()]


def test_the_stock_launchers_own_parse_carries_the_derived_cap(parser_class, monkeypatch):
    """The stock gRPC launcher's parser defines no --grpc: the process's
    __main__ is the launcher module, and gRPC is all it serves."""
    monkeypatch.setitem(sys.modules, "__main__", _main_module(OLD))
    parser = parser_class(prog="grpc_server")
    parser.add_argument("--port", type=int, default=50051)
    parser.add_argument("--max-num-seqs", type=int, default=None)
    parser.add_argument("--max-num-batched-tokens", type=int, default=None)
    parser.add_argument("--max-cudagraph-capture-size", type=int, default=None)
    parsed = parser.parse_args(DRILL[1:])
    assert parsed.max_cudagraph_capture_size == 512


@pytest.mark.parametrize(
    ("argv", "top_level", "config"),
    [
        (["--max-cudagraph-capture-size", "128"], 128, CompilationConfig()),
        (["--cudagraph-capture-sizes", "1", "8"], None, CompilationConfig()),
        (
            ["--compilation-config", '{"max_cudagraph_capture_size": 128}'],
            None,
            CompilationConfig(max_cudagraph_capture_size=128),
        ),
        (
            ["--compilation-config", '{"cudagraph_capture_sizes": [8, 16]}'],
            None,
            CompilationConfig(cudagraph_capture_sizes=[8, 16]),
        ),
        (["--enforce-eager"], None, CompilationConfig()),
        (["--speculative-config", '{"method": "ngram"}'], None, CompilationConfig()),
    ],
)
def test_an_operators_capture_setting_on_the_command_line_is_kept(
    parser_class, caplog, argv, top_level, config
):
    with caplog.at_level(logging.INFO, logger="smg_grpc_servicer"):
        parsed = _serve_parser(parser_class).parse_args(["--grpc", *DRILL, *argv])
    assert parsed.max_cudagraph_capture_size == top_level
    assert parsed.compilation_config == config
    lines = [
        record.getMessage() for record in caplog.records if "capture cap" in record.getMessage()
    ]
    assert len(lines) == 1
    assert "derived" not in lines[0]


def test_the_opt_out_variable_keeps_the_engines_default(parser_class, monkeypatch, caplog):
    monkeypatch.setenv(CAPTURE_CAP_ENV, "engine")
    with caplog.at_level(logging.INFO, logger="smg_grpc_servicer"):
        parsed = _serve_parser(parser_class).parse_args(["--grpc", *DRILL])
    assert parsed.max_cudagraph_capture_size is None
    lines = [
        record.getMessage() for record in caplog.records if "capture cap" in record.getMessage()
    ]
    assert lines == [
        "CUDA-graph capture cap: the engine's own default (SMG_VLLM_CUDAGRAPH_CAPTURE_CAP=engine: "
        "twice --max-num-seqs, at most 512)"
    ]


def test_a_ceiling_in_the_variable_bounds_the_derived_cap(parser_class, monkeypatch):
    monkeypatch.setenv(CAPTURE_CAP_ENV, "1000")
    parsed = _serve_parser(parser_class).parse_args(["--grpc", *DRILL])
    assert parsed.max_cudagraph_capture_size == 992


def test_a_recipe_without_the_window_flag_gets_the_ceiling_it_set(
    parser_class, monkeypatch, caplog
):
    """The recipe's ceiling is applied with --max-num-seqs left to the engine,
    and the line says what the engine's default was bounded by."""
    monkeypatch.setenv(CAPTURE_CAP_ENV, "2048")
    with caplog.at_level(logging.INFO, logger="smg_grpc_servicer"):
        parsed = _serve_parser(parser_class).parse_args(
            ["--grpc", "m", "--max-num-batched-tokens", "16384"]
        )
    assert parsed.max_cudagraph_capture_size == 2048
    lines = [
        record.getMessage() for record in caplog.records if "capture cap" in record.getMessage()
    ]
    assert len(lines) == 1
    assert (
        "2048, derived from the admission step (--max-num-batched-tokens 16384, ceiling 2048)"
        in lines[0]
    )
    assert "default was 512 or 1024 by platform (--max-num-seqs unset" in lines[0]


def test_a_bad_variable_value_is_a_usage_error_that_names_it(parser_class, monkeypatch, capsys):
    monkeypatch.setenv(CAPTURE_CAP_ENV, "lots")
    with pytest.raises(SystemExit) as exit_info:
        _serve_parser(parser_class).parse_args(["--grpc", *DRILL])
    assert exit_info.value.code == 2
    assert f"{CAPTURE_CAP_ENV}='lots'" in capsys.readouterr().err


def test_a_second_parse_derives_again_from_a_fresh_namespace_and_logs_nothing_new(
    parser_class, caplog
):
    parser = _serve_parser(parser_class)
    with caplog.at_level(logging.INFO, logger="smg_grpc_servicer"):
        first = parser.parse_args(["--grpc", *DRILL])
        second = parser.parse_args(["--grpc", *DRILL])
        third = parser.parse_args(["--grpc", *DRILL[:-1], "300"])
    assert (first.max_cudagraph_capture_size, second.max_cudagraph_capture_size) == (512, 512)
    assert third.max_cudagraph_capture_size == 300
    assert parser.get_default("compilation_config") == CompilationConfig()
    lines = [
        record.getMessage() for record in caplog.records if "capture cap" in record.getMessage()
    ]
    assert len(lines) == 2


def test_without_the_top_level_flag_the_parsers_default_config_is_never_written(parser_class):
    parser = _serve_parser(parser_class, with_top_level_flag=False)
    parsed = parser.parse_args(["--grpc", *DRILL])
    assert parsed.compilation_config.max_cudagraph_capture_size == 512
    assert parser.get_default("compilation_config").max_cudagraph_capture_size is None
    again = parser.parse_args(["--grpc", *DRILL])
    assert again.compilation_config.max_cudagraph_capture_size == 512


# ---------------------------------------------------------------------------
# The line's way out: vLLM's handlers, configured before the parse (0.28
# through 0.30: at import) or after it (0.31: the launcher, after parse_args)
# ---------------------------------------------------------------------------


@contextlib.contextmanager
def _no_handlers_anywhere():
    """A launcher process before vLLM configures logging: no handler on vLLM's
    logger, on the package's, or on the root logger they propagate to (where
    the test runner's own capture handler sits)."""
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


def _vllm_configures_logging(stream: io.StringIO) -> None:
    """What vLLM's configure_logging_from_args(args) does on 0.31, and its import
    did before: one handler on its own logger, a format with file and line."""
    handler = logging.StreamHandler(stream)
    handler.setFormatter(logging.Formatter("%(levelname)s [%(filename)s:%(lineno)d] %(message)s"))
    vllm_logger = logging.getLogger("vllm")
    vllm_logger.handlers = [handler]
    vllm_logger.setLevel(logging.INFO)


def _the_launcher_runs_serve_grpc(parsed: argparse.Namespace, monkeypatch) -> None:
    """The launcher's ``uvloop.run(serve_grpc(args))`` after its parse, with the
    switch bound over ``serve_grpc`` and the Rust path a stand-in that returns."""

    async def serve_grpc(args):
        raise AssertionError("the Rust selection never reaches the launcher's own coroutine")

    async def serve_rust(args):
        return 0

    monkeypatch.setattr(rust, "serve_rust", serve_rust)
    parsed.servicer_impl = "rust"
    with pytest.raises(SystemExit):
        asyncio.run(launcher_switch.with_servicer_switch(serve_grpc)(parsed))


def test_the_decision_logged_at_a_parse_before_vllm_configures_logging_comes_out_once_it_has(
    parser_class, monkeypatch
):
    """vLLM 0.31: the launcher parses, then configures logging, then runs
    serve_grpc. The line logged at the parse has no handler then; it comes out
    at the switch's first act, through vLLM's handlers, under its own file."""
    monkeypatch.delenv("VLLM_LOGGING_LEVEL", raising=False)
    stream = io.StringIO()
    with _no_handlers_anywhere():
        parsed = _serve_parser(parser_class).parse_args(["--grpc", *DRILL])
        assert parsed.max_cudagraph_capture_size == 512
        assert stream.getvalue() == ""
        _vllm_configures_logging(stream)
        _the_launcher_runs_serve_grpc(parsed, monkeypatch)
        lines = stream.getvalue().splitlines()
    # The switch's own start-up line (the implementation and its origin) comes
    # out through the same handlers; the held capture-cap line comes out once.
    announced = [line for line in lines if "Servicer implementation:" in line]
    lines = [line for line in lines if "Servicer implementation:" not in line]
    assert len(announced) == 1 and len(lines) == 1
    assert lines[0].startswith("INFO [capture_cap.py:")
    assert (
        "CUDA-graph capture cap: 512, derived from the admission step (--max-num-batched-tokens 16384"
        in lines[0]
    )


def test_the_decision_prints_at_the_parse_where_vllm_configured_logging_before_it_and_never_twice(
    parser_class, monkeypatch
):
    """vLLM 0.28 through 0.30 configured logging at import: the line prints at
    the parse, as before, and the switch's first act replays nothing."""
    monkeypatch.delenv("VLLM_LOGGING_LEVEL", raising=False)
    stream = io.StringIO()
    with _no_handlers_anywhere():
        _vllm_configures_logging(stream)
        parsed = _serve_parser(parser_class).parse_args(["--grpc", *DRILL])
        at_the_parse = stream.getvalue().splitlines()
        _the_launcher_runs_serve_grpc(parsed, monkeypatch)
        lines = stream.getvalue().splitlines()
    assert len(at_the_parse) == 1 and "512, derived" in at_the_parse[0]
    # The switch adds its start-up line (the implementation and its origin)
    # and replays nothing else.
    assert [line for line in lines if "Servicer implementation:" not in line] == at_the_parse
    assert sum("Servicer implementation:" in line for line in lines) == 1


def test_the_python_path_ends_a_hold_nothing_released_before_the_launchers_coroutine(
    parser_class, monkeypatch, capsys
):
    """A launcher that configured no logging at all, Python servicer: the
    switch ends the hold before the launcher's own coroutine runs, so the
    package's warnings and errors reach stderr from there as without the hold
    (the held INFO line has nowhere to go, as before)."""
    monkeypatch.delenv("VLLM_LOGGING_LEVEL", raising=False)
    monkeypatch.setattr(rust, "require_python_media_mode", lambda args: None)
    monkeypatch.setattr(rust, "default_kv_events_config", lambda args, exclude=(): None)
    pkg_logger = logging.getLogger("smg_grpc_servicer")

    async def serve_grpc(args):
        logging.getLogger("smg_grpc_servicer.vllm.servicer").error("from the launcher's coroutine")
        return "python ran"

    with _no_handlers_anywhere():
        parsed = _serve_parser(parser_class).parse_args(["--grpc", *DRILL])
        assert len(pkg_logger.handlers) == 1  # the hold, with the capture-cap line
        parsed.servicer_impl = "python"
        result = asyncio.run(launcher_switch.with_servicer_switch(serve_grpc)(parsed))
        assert result == "python ran"
        assert pkg_logger.handlers == []
    # The explicit python choice is announced as deprecated (a warning, so it
    # reaches stderr like the coroutine's error); the held INFO line does not.
    from smg_grpc_servicer import rust_lifecycle

    assert capsys.readouterr().err.splitlines() == [
        rust_lifecycle.DEPRECATION_LINE % rust.SERVICER_IMPL_ENV,
        "from the launcher's coroutine",
    ]


# ---------------------------------------------------------------------------
# SM 9.0+ compute-capability default ceiling (1024) and vLLM 0.35.0 fields
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class CompilationConfigV035:
    """vLLM 0.35.0 CompilationConfig with both split and legacy capture fields."""

    cudagraph_mode: object = None
    cudagraph_capture_sizes: list | None = None
    max_cudagraph_capture_size: int | None = None
    prefill_cudagraph_capture_token_sizes: list | None = None
    max_prefill_cudagraph_capture_tokens: object = None
    decode_cudagraph_capture_request_sizes: list | None = None
    max_decode_cudagraph_capture_requests: object = None
    max_decode_cudagraph_capture_tokens: object = None


@dataclasses.dataclass
class CompilationConfigSplitOnly:
    """Future CompilationConfig with only split capture fields."""

    cudagraph_mode: object = None
    prefill_cudagraph_capture_token_sizes: list | None = None
    max_prefill_cudagraph_capture_tokens: int | None = None
    decode_cudagraph_capture_request_sizes: list | None = None
    max_decode_cudagraph_capture_requests: int | None = None


@pytest.mark.parametrize(
    ("capability", "max_num_seqs", "step", "setting", "cap", "source"),
    [
        ((9, 0), None, None, None, 1024, "derived"),
        ((9, 0), None, 16384, None, 1024, "derived"),
        ((9, 0), None, None, "auto", 1024, "derived"),
        ((12, 0), None, 16384, None, 1024, "derived"),
        ((9, 0), None, 768, None, 768, "derived"),
        ((9, 0), None, 300, None, None, "window"),
        ((9, 0), 160, None, None, 1024, "derived"),
        ((9, 0), 256, 16384, None, 1024, "derived"),
        ((9, 0), 512, 16384, None, 1024, "derived"),
        ((9, 0), 32, 16384, None, 1024, "derived"),
        ((9, 0), None, None, "engine", None, "engine"),
        ((9, 0), None, None, "512", None, "window"),
        ((9, 0), 32, 16384, "512", 512, "derived"),
        ((9, 0), None, None, "2048", 2048, "derived"),
    ],
)
def test_sm90_and_above_raises_default_ceiling_to_1024_even_without_max_num_seqs(
    capability, max_num_seqs, step, setting, cap, source
):
    decision = derive_capture_cap(
        max_num_seqs=max_num_seqs,
        max_num_batched_tokens=step,
        setting=setting,
        compute_capability=capability,
    )
    assert decision.cap == cap
    assert decision.source == source


@pytest.mark.parametrize("capability", [(8, 0), (8, 6), (8, 9), (7, 5), None])
def test_pre_sm90_and_undetected_gpus_keep_512_default_ceiling(capability):
    assert ceiling_from_setting(None, compute_capability=capability) == 512
    assert ceiling_from_setting("auto", compute_capability=capability) == 512
    unset = derive_capture_cap(
        max_num_seqs=None, max_num_batched_tokens=None, compute_capability=capability
    )
    assert unset.cap is None
    assert unset.source == "window"
    small = derive_capture_cap(
        max_num_seqs=32, max_num_batched_tokens=16384, compute_capability=capability
    )
    assert small.cap == 512
    assert small.source == "derived"


def test_ceiling_from_setting_uses_1024_default_on_sm90_and_names_it_in_errors():
    assert ceiling_from_setting(None, compute_capability=(9, 0)) == 1024
    assert ceiling_from_setting("auto", compute_capability=(10, 0)) == 1024
    assert ceiling_from_setting("engine", compute_capability=(9, 0)) is None
    assert ceiling_from_setting("512", compute_capability=(9, 0)) == 512
    with pytest.raises(ValueError) as error:
        ceiling_from_setting("bad", compute_capability=(9, 0))
    assert CAPTURE_CAP_ENV in str(error.value)
    assert "1024 by default" in str(error.value)


def _install_fake_vllm_platform(monkeypatch, *, is_cuda: bool, capability: object, error=None):
    def _get_capability():
        if error is not None:
            raise error
        return capability

    vllm_mod = types.ModuleType("vllm")
    vllm_mod.__path__ = []
    platforms_mod = types.ModuleType("vllm.platforms")
    platforms_mod.current_platform = types.SimpleNamespace(
        is_cuda=lambda: is_cuda,
        get_device_capability=_get_capability,
    )
    monkeypatch.setitem(sys.modules, "vllm", vllm_mod)
    monkeypatch.setitem(sys.modules, "vllm.platforms", platforms_mod)


def _install_fake_torch(monkeypatch, *, hip=None, available=True, capability=(9, 0), error=None):
    def _get_capability():
        if error is not None:
            raise error
        return capability

    fake_torch = types.ModuleType("torch")
    fake_torch.version = types.SimpleNamespace(hip=hip)
    fake_torch.cuda = types.SimpleNamespace(
        is_available=lambda: available,
        get_device_capability=_get_capability,
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)


def test_detect_compute_capability_prefers_vllm_platform_and_rejects_non_cuda(monkeypatch):
    _install_fake_torch(monkeypatch, hip=None, available=True, capability=(9, 4))

    _install_fake_vllm_platform(
        monkeypatch, is_cuda=True, capability=types.SimpleNamespace(major=9, minor=0)
    )
    assert capture_cap.detect_compute_capability() == Probe((9, 0))

    _install_fake_vllm_platform(monkeypatch, is_cuda=True, capability=(10, 0))
    assert capture_cap.detect_compute_capability() == Probe((10, 0))

    _install_fake_vllm_platform(monkeypatch, is_cuda=True, capability=(8, 0))
    assert capture_cap.detect_compute_capability() == Probe((8, 0))

    _install_fake_vllm_platform(monkeypatch, is_cuda=True, capability=None)
    assert capture_cap.detect_compute_capability() == Probe()

    # Non-CUDA vLLM platforms (ROCm/CPU/TPU) must never fall through to torch.cuda.
    _install_fake_vllm_platform(monkeypatch, is_cuda=False, capability=(9, 4))
    assert capture_cap.detect_compute_capability() == Probe(None, None, True)

    _install_fake_vllm_platform(
        monkeypatch, is_cuda=True, capability=None, error=RuntimeError("nvml failed")
    )
    assert capture_cap.detect_compute_capability() == Probe(
        None, "GPU probe failed (RuntimeError: nvml failed)", False
    )


def test_detect_compute_capability_falls_back_to_loaded_torch_cuda_excluding_rocm(monkeypatch):
    vllm_mod = types.ModuleType("vllm")
    vllm_mod.__path__ = []
    monkeypatch.setitem(sys.modules, "vllm", vllm_mod)
    monkeypatch.delitem(sys.modules, "vllm.platforms", raising=False)

    monkeypatch.delitem(sys.modules, "torch", raising=False)
    assert capture_cap.detect_compute_capability() == Probe()

    _install_fake_torch(monkeypatch, hip=None, available=True, capability=(9, 0))
    assert capture_cap.detect_compute_capability() == Probe((9, 0))

    _install_fake_torch(monkeypatch, hip="6.2.0", available=True, capability=(9, 4))
    assert capture_cap.detect_compute_capability() == Probe(None, None, True)

    _install_fake_torch(monkeypatch, hip=None, available=False, capability=(9, 0))
    assert capture_cap.detect_compute_capability() == Probe()

    _install_fake_torch(
        monkeypatch, hip=None, available=True, error=RuntimeError("cuda unavailable")
    )
    assert capture_cap.detect_compute_capability() == Probe(
        None, "GPU probe failed (RuntimeError: cuda unavailable)", False
    )


@pytest.mark.parametrize("capability", [(9, 0), (12, 0)])
def test_sm90_parse_derives_1024_without_max_num_seqs_and_respects_opt_outs(
    parser_class, monkeypatch, capability
):
    monkeypatch.setattr(
        capture_cap, "detect_compute_capability", lambda: Probe(capability), raising=False
    )

    grpc_parsed = _serve_parser(parser_class).parse_args(["--grpc", "m"])
    assert grpc_parsed.max_cudagraph_capture_size == 1024

    headless_parsed = _serve_parser(parser_class).parse_args(["--headless", "m"])
    assert headless_parsed.max_cudagraph_capture_size is None

    http_parsed = _serve_parser(parser_class).parse_args(["m"])
    assert http_parsed.max_cudagraph_capture_size is None

    monkeypatch.setenv(CAPTURE_CAP_ENV, "engine")
    opt_out = _serve_parser(parser_class).parse_args(["--grpc", "m"])
    assert opt_out.max_cudagraph_capture_size is None

    monkeypatch.setenv(CAPTURE_CAP_ENV, "512")
    capped_512 = _serve_parser(parser_class).parse_args(["--grpc", "m"])
    assert capped_512.max_cudagraph_capture_size is None


@pytest.mark.parametrize("capability", [(8, 0), (8, 9), None])
def test_pre_sm90_parse_keeps_512_ceiling_and_leaves_unstated_window_to_engine(
    parser_class, monkeypatch, capability
):
    monkeypatch.setattr(
        capture_cap, "detect_compute_capability", lambda: Probe(capability), raising=False
    )

    unset = _serve_parser(parser_class).parse_args(["--grpc", "m"])
    assert unset.max_cudagraph_capture_size is None

    small = _serve_parser(parser_class).parse_args(["--grpc", *DRILL])
    assert small.max_cudagraph_capture_size == 512


def test_vllm_035_compilation_config_sets_split_fields_without_deprecated_cap(monkeypatch):
    monkeypatch.setattr(
        capture_cap, "detect_compute_capability", lambda: Probe((9, 0)), raising=False
    )
    default_v035 = CompilationConfigV035()
    parsed = _namespace(
        max_num_seqs=None, max_num_batched_tokens=None, compilation_config=default_v035
    )
    decision = apply_capture_cap(parsed, environ={})
    assert decision.cap == 1024
    assert parsed.max_cudagraph_capture_size is None
    assert parsed.compilation_config is not default_v035
    assert parsed.compilation_config.max_prefill_cudagraph_capture_tokens == 1024
    assert parsed.compilation_config.max_decode_cudagraph_capture_requests == 1024
    assert parsed.compilation_config.max_cudagraph_capture_size is None
    assert default_v035.max_prefill_cudagraph_capture_tokens is None
    assert default_v035.max_decode_cudagraph_capture_requests is None


def test_vllm_split_only_config_and_top_level_and_dict_work_without_legacy_field(monkeypatch):
    monkeypatch.setattr(
        capture_cap, "detect_compute_capability", lambda: Probe((9, 0)), raising=False
    )

    default_split = CompilationConfigSplitOnly()
    split_only = argparse.Namespace(
        max_num_seqs=None, max_num_batched_tokens=None, compilation_config=default_split
    )
    assert apply_capture_cap(split_only, environ={}).cap == 1024
    assert split_only.compilation_config is not default_split
    assert split_only.compilation_config.max_prefill_cudagraph_capture_tokens == 1024
    assert split_only.compilation_config.max_decode_cudagraph_capture_requests == 1024
    assert not hasattr(split_only, "max_cudagraph_capture_size")
    assert default_split.max_prefill_cudagraph_capture_tokens is None

    top_level = argparse.Namespace(
        max_num_seqs=None,
        max_num_batched_tokens=None,
        max_prefill_cudagraph_capture_tokens=None,
        max_decode_cudagraph_capture_requests=None,
        compilation_config=CompilationConfigV035(),
    )
    assert apply_capture_cap(top_level, environ={}).cap == 1024
    assert top_level.max_prefill_cudagraph_capture_tokens == 1024
    assert top_level.max_decode_cudagraph_capture_requests == 1024
    assert top_level.compilation_config == CompilationConfigV035()

    raw_dict = {
        "max_prefill_cudagraph_capture_tokens": None,
        "max_decode_cudagraph_capture_requests": None,
    }
    dict_parsed = argparse.Namespace(
        max_num_seqs=None, max_num_batched_tokens=None, compilation_config=raw_dict
    )
    assert apply_capture_cap(dict_parsed, environ={}).cap == 1024
    assert dict_parsed.compilation_config == {
        "max_prefill_cudagraph_capture_tokens": 1024,
        "max_decode_cudagraph_capture_requests": 1024,
    }
    assert raw_dict["max_prefill_cudagraph_capture_tokens"] is None


def test_older_vllm_config_still_uses_max_cudagraph_capture_size_on_sm90(monkeypatch):
    monkeypatch.setattr(
        capture_cap, "detect_compute_capability", lambda: Probe((9, 0)), raising=False
    )

    with_flag = _namespace(max_num_seqs=None, max_num_batched_tokens=None)
    assert apply_capture_cap(with_flag, environ={}).cap == 1024
    assert with_flag.max_cudagraph_capture_size == 1024
    assert with_flag.compilation_config == CompilationConfig()

    default_old = CompilationConfig()
    without_flag = argparse.Namespace(
        max_num_seqs=None, max_num_batched_tokens=None, compilation_config=default_old
    )
    assert apply_capture_cap(without_flag, environ={}).cap == 1024
    assert without_flag.compilation_config.max_cudagraph_capture_size == 1024
    assert default_old.max_cudagraph_capture_size is None


@pytest.mark.parametrize("max_num_seqs", [None, 32])
@pytest.mark.parametrize(
    "values",
    [
        {"max_cudagraph_capture_size": 256},
        {"cudagraph_capture_sizes": [1, 2, 4]},
        {"compilation_config": CompilationConfig(max_cudagraph_capture_size=256)},
        {"compilation_config": CompilationConfig(cudagraph_capture_sizes=[8])},
        {"compilation_config": CompilationConfigV035(max_prefill_cudagraph_capture_tokens=256)},
        {"compilation_config": CompilationConfigV035(max_decode_cudagraph_capture_requests=128)},
        {"compilation_config": CompilationConfigV035(max_decode_cudagraph_capture_tokens=256)},
        {
            "compilation_config": CompilationConfigV035(
                prefill_cudagraph_capture_token_sizes=[1, 2, 4]
            )
        },
        {
            "compilation_config": CompilationConfigV035(
                decode_cudagraph_capture_request_sizes=[1, 2, 4]
            )
        },
        {"compilation_config": '{"max_prefill_cudagraph_capture_tokens": 256}'},
        {"compilation_config": '{"max_decode_cudagraph_capture_requests": 128}'},
        {"max_prefill_cudagraph_capture_tokens": 256},
        {"max_decode_cudagraph_capture_requests": 128},
        {"compilation_config": CompilationConfigV035(cudagraph_mode="NONE")},
        {"enforce_eager": True},
        {"speculative_config": {"method": "ngram"}},
    ],
)
def test_sm90_never_overrides_explicit_legacy_or_vllm_035_operator_settings(
    monkeypatch, max_num_seqs, values
):
    monkeypatch.setattr(
        capture_cap, "detect_compute_capability", lambda: Probe((9, 0)), raising=False
    )
    parsed = _namespace(max_num_seqs=max_num_seqs, max_num_batched_tokens=16384, **values)
    before = copy.deepcopy(vars(parsed))
    decision = apply_capture_cap(parsed, environ={})
    assert decision.cap is None
    assert vars(parsed) == before


@pytest.mark.parametrize("capability", [(10, 0), (10, 3)])
@pytest.mark.parametrize(
    ("max_num_seqs", "step", "setting", "expected_cap", "expected_source"),
    [
        (None, None, None, None, "window"),
        (None, 16384, None, None, "window"),
        (32, 16384, None, None, "default"),
        (2048, 16384, None, None, "default"),
        (32, 512, None, None, "default"),
        (None, 16384, "2048", None, "window"),
        (None, 16384, "8192", None, "window"),
        (16384, 16384, "10000", None, "default"),
        (None, 16384, "16384", 16384, "derived"),
        (2048, 16384, "16384", 16384, "derived"),
    ],
)
def test_sm10x_vllm_035_split_config_never_lowers_engine_default(
    monkeypatch, capability, max_num_seqs, step, setting, expected_cap, expected_source
):
    monkeypatch.setattr(
        capture_cap, "detect_compute_capability", lambda: Probe(capability), raising=False
    )
    default_v035 = CompilationConfigV035()
    parsed = _namespace(
        max_num_seqs=max_num_seqs,
        max_num_batched_tokens=step,
        compilation_config=default_v035,
    )
    environ = {} if setting is None else {CAPTURE_CAP_ENV: setting}
    decision = apply_capture_cap(parsed, environ=environ)
    assert decision.cap == expected_cap
    assert decision.source == expected_source
    assert parsed.compilation_config.max_prefill_cudagraph_capture_tokens == expected_cap
    assert parsed.compilation_config.max_decode_cudagraph_capture_requests == expected_cap
    assert parsed.max_cudagraph_capture_size is None
    if expected_cap is None:
        assert parsed.compilation_config is default_v035


def test_sm10x_legacy_config_keeps_engine_default_when_window_covers_1024():
    unset = derive_capture_cap(
        max_num_seqs=None, max_num_batched_tokens=None, compute_capability=(10, 0)
    )
    assert unset.cap is None and unset.source == "window"
    wide = derive_capture_cap(
        max_num_seqs=512, max_num_batched_tokens=16384, compute_capability=(10, 0)
    )
    assert wide.cap is None and wide.source == "default"
    small = derive_capture_cap(
        max_num_seqs=32, max_num_batched_tokens=16384, compute_capability=(10, 0)
    )
    assert small.cap == 1024 and small.source == "derived"


@pytest.mark.parametrize(
    ("leader_argv", "follower_argv", "env", "expected_cap"),
    [
        (
            ["--grpc", "m", "--nnodes", "2", "--node-rank", "0", "--max-num-seqs", "256"],
            ["--headless", "m", "--nnodes", "2", "--node-rank", "1", "--max-num-seqs", "256"],
            {},
            None,
        ),
        (
            ["--grpc", *DRILL, "--nnodes", "2", "--node-rank", "0"],
            ["--headless", *DRILL, "--nnodes", "2", "--node-rank", "1"],
            {},
            512,
        ),
        (
            [
                "--grpc",
                "m",
                "--data-parallel-size",
                "16",
                "--data-parallel-size-local",
                "8",
                "--max-num-seqs",
                "256",
            ],
            [
                "--headless",
                "m",
                "--data-parallel-size",
                "16",
                "--data-parallel-size-local",
                "8",
                "--data-parallel-start-rank",
                "8",
                "--max-num-seqs",
                "256",
            ],
            {},
            None,
        ),
        (
            [
                "--grpc",
                "m",
                "--data-parallel-size",
                "16",
                "--data-parallel-size-local",
                "0",
            ],
            [
                "--headless",
                "m",
                "--data-parallel-size",
                "16",
                "--data-parallel-size-local",
                "8",
                "--data-parallel-start-rank",
                "8",
            ],
            {},
            None,
        ),
        (
            [
                "--grpc",
                *DRILL,
                "--data-parallel-size",
                "16",
                "--data-parallel-size-local",
                "0",
            ],
            [
                "--headless",
                *DRILL,
                "--data-parallel-size",
                "16",
                "--data-parallel-size-local",
                "8",
                "--data-parallel-start-rank",
                "8",
            ],
            {},
            512,
        ),
        (
            ["--grpc", "m", "--distributed-executor-backend", "external_launcher"],
            ["--grpc", "m", "--distributed-executor-backend", "external_launcher"],
            {},
            None,
        ),
        (
            ["--grpc", "m", "--nnodes", "2", "--node-rank", "0", "--max-num-seqs", "256"],
            ["--headless", "m", "--nnodes", "2", "--node-rank", "1", "--max-num-seqs", "256"],
            {CAPTURE_CAP_ENV: "1024"},
            1024,
        ),
    ],
)
def test_multinode_asymmetric_gpu_probes_derive_identical_capture_grids(
    parser_class, monkeypatch, leader_argv, follower_argv, env, expected_cap
):
    for key, val in env.items():
        monkeypatch.setenv(key, val)

    monkeypatch.setattr(
        capture_cap, "detect_compute_capability", lambda: Probe((9, 0)), raising=False
    )
    leader = _serve_parser(parser_class).parse_args(leader_argv)

    monkeypatch.setattr(capture_cap, "detect_compute_capability", lambda: Probe(), raising=False)
    follower = _serve_parser(parser_class).parse_args(follower_argv)

    assert leader.max_cudagraph_capture_size == expected_cap
    assert follower.max_cudagraph_capture_size == expected_cap


@pytest.mark.parametrize(
    ("values", "expected_field"),
    [
        (
            {"compilation_config": CompilationConfigV035(max_prefill_cudagraph_capture_tokens=-1)},
            "max_prefill_cudagraph_capture_tokens=-1",
        ),
        (
            {"compilation_config": CompilationConfigV035(max_decode_cudagraph_capture_requests=0)},
            "max_decode_cudagraph_capture_requests=0",
        ),
        (
            {
                "compilation_config": CompilationConfigV035(
                    max_decode_cudagraph_capture_requests=False
                )
            },
            "max_decode_cudagraph_capture_requests=False",
        ),
        (
            {
                "compilation_config": CompilationConfigV035(
                    max_prefill_cudagraph_capture_tokens=True
                )
            },
            "max_prefill_cudagraph_capture_tokens=True",
        ),
        (
            {
                "compilation_config": CompilationConfigV035(
                    max_prefill_cudagraph_capture_tokens="bad"
                )
            },
            "max_prefill_cudagraph_capture_tokens='bad'",
        ),
        (
            {"compilation_config": CompilationConfigV035(max_prefill_cudagraph_capture_tokens=1.5)},
            "max_prefill_cudagraph_capture_tokens=1.5",
        ),
        (
            {
                "compilation_config": {
                    "max_prefill_cudagraph_capture_tokens": -1,
                    "max_decode_cudagraph_capture_requests": None,
                }
            },
            "max_prefill_cudagraph_capture_tokens=-1",
        ),
        (
            {"compilation_config": '{"max_prefill_cudagraph_capture_tokens": -1}'},
            "max_prefill_cudagraph_capture_tokens=-1",
        ),
        (
            {
                "max_prefill_cudagraph_capture_tokens": -1,
                "max_decode_cudagraph_capture_requests": None,
                "compilation_config": CompilationConfigV035(),
            },
            "max_prefill_cudagraph_capture_tokens=-1",
        ),
        (
            {"max_cudagraph_capture_size": -1},
            "max_cudagraph_capture_size=-1",
        ),
    ],
)
def test_invalid_explicit_split_and_legacy_caps_are_preserved_for_validation(
    monkeypatch, values, expected_field
):
    monkeypatch.setattr(
        capture_cap, "detect_compute_capability", lambda: Probe((9, 0)), raising=False
    )
    parsed = _namespace(max_num_seqs=None, max_num_batched_tokens=None, **values)
    before = copy.deepcopy(vars(parsed))
    decision = apply_capture_cap(parsed, environ={})
    assert decision.cap is None
    assert decision.source == "operator"
    assert expected_field in decision.detail
    assert vars(parsed) == before


@pytest.mark.parametrize(
    ("values", "expected_field"),
    [
        (
            {"compilation_config": CompilationConfigV035(prefill_cudagraph_capture_token_sizes=[])},
            "prefill_cudagraph_capture_token_sizes=[]",
        ),
        (
            {
                "compilation_config": CompilationConfigV035(
                    decode_cudagraph_capture_request_sizes=[]
                )
            },
            "decode_cudagraph_capture_request_sizes=[]",
        ),
        (
            {"cudagraph_capture_sizes": [], "compilation_config": CompilationConfigV035()},
            "cudagraph_capture_sizes=[]",
        ),
        (
            {"compilation_config": CompilationConfigV035(cudagraph_capture_sizes=[])},
            "cudagraph_capture_sizes=[]",
        ),
    ],
)
def test_vllm_035_empty_split_size_lists_are_kept_as_explicit_operator_settings(
    monkeypatch, values, expected_field
):
    monkeypatch.setattr(
        capture_cap, "detect_compute_capability", lambda: Probe((9, 0)), raising=False
    )
    parsed = _namespace(max_num_seqs=None, max_num_batched_tokens=None, **values)
    before = copy.deepcopy(vars(parsed))
    decision = apply_capture_cap(parsed, environ={})
    assert decision.cap is None
    assert decision.source == "operator"
    assert expected_field in decision.detail
    assert vars(parsed) == before


@pytest.mark.parametrize(
    ("values", "expected_label"),
    [
        (
            {
                "compilation_config": CompilationConfigV035(
                    max_decode_cudagraph_capture_requests=128
                )
            },
            "max_decode_cudagraph_capture_requests=128",
        ),
        (
            {"compilation_config": CompilationConfigV035(max_prefill_cudagraph_capture_tokens=256)},
            "max_prefill_cudagraph_capture_tokens=256",
        ),
        (
            {"compilation_config": CompilationConfigV035(max_decode_cudagraph_capture_tokens=512)},
            "max_decode_cudagraph_capture_tokens=512",
        ),
        (
            {
                "compilation_config": CompilationConfigV035(
                    prefill_cudagraph_capture_token_sizes=[8, 1, 4]
                )
            },
            "prefill_cudagraph_capture_token_sizes=[1, 4, 8]",
        ),
        (
            {
                "compilation_config": CompilationConfigV035(
                    decode_cudagraph_capture_request_sizes=[4, 2]
                )
            },
            "decode_cudagraph_capture_request_sizes=[2, 4]",
        ),
        (
            {"cudagraph_capture_sizes": [8, 2]},
            "cudagraph_capture_sizes=[2, 8]",
        ),
        (
            {"max_cudagraph_capture_size": 128},
            "max_cudagraph_capture_size=128",
        ),
    ],
)
def test_explicit_split_cap_and_size_field_names_are_preserved_in_decision_log(
    monkeypatch, values, expected_label
):
    monkeypatch.setattr(
        capture_cap, "detect_compute_capability", lambda: Probe((9, 0)), raising=False
    )
    parsed = _namespace(max_num_seqs=32, max_num_batched_tokens=16384, **values)
    decision = apply_capture_cap(parsed, environ={})
    assert decision.cap is None
    assert decision.source == "operator"
    assert f"the operator's {expected_label} is kept" == decision.detail


def test_detect_compute_capability_logs_exception_and_startup_distinguishes_probe_failure(
    monkeypatch, caplog
):
    _install_fake_vllm_platform(
        monkeypatch, is_cuda=True, capability=None, error=RuntimeError("nvml failed")
    )
    with caplog.at_level(logging.DEBUG, logger="smg_grpc_servicer.vllm.capture_cap"):
        failed = apply_capture_cap(_namespace(), environ={})
    assert failed.cap == 512
    assert "GPU probe failed (RuntimeError: nvml failed)" in failed.detail
    debug_records = [r for r in caplog.records if r.levelno == logging.DEBUG]
    assert any(
        "nvml failed" in r.getMessage() and "512" in r.getMessage() and r.exc_info is not None
        for r in debug_records
    )

    _install_fake_vllm_platform(monkeypatch, is_cuda=True, capability=(8, 0))
    sm80 = apply_capture_cap(_namespace(), environ={})
    assert sm80.cap == 512
    assert "SM 8.0" in sm80.detail

    _install_fake_vllm_platform(monkeypatch, is_cuda=True, capability=None)
    undetected = apply_capture_cap(_namespace(), environ={})
    assert undetected.cap == 512
    assert "GPU capability undetected" in undetected.detail

    _install_fake_vllm_platform(monkeypatch, is_cuda=False, capability=None)
    non_cuda = apply_capture_cap(_namespace(), environ={})
    assert non_cuda.cap == 512
    assert "non-CUDA platform" in non_cuda.detail
    assert len({failed.detail, sm80.detail, undetected.detail, non_cuda.detail}) == 4


@pytest.mark.parametrize(
    ("flags", "env", "expected_cap"),
    [
        (["--max-num-seqs", "32", "--max-num-batched-tokens", "16384"], {}, None),
        (["--max-num-seqs", "32"], {}, None),
        (["--max-num-seqs", "64", "--max-num-batched-tokens", "16384"], {}, None),
        (["--max-num-batched-tokens", "16384"], {CAPTURE_CAP_ENV: "1024"}, None),
        (["--max-num-batched-tokens", "16384"], {CAPTURE_CAP_ENV: "2048"}, None),
        (
            ["--max-num-seqs", "16384", "--max-num-batched-tokens", "16384"],
            {CAPTURE_CAP_ENV: "10000"},
            None,
        ),
        (["--max-num-seqs", "32", "--max-num-batched-tokens", "513"], {}, None),
        (["--max-num-seqs", "32", "--max-num-batched-tokens", "512"], {}, 512),
        (["--max-num-seqs", "32", "--max-num-batched-tokens", "300"], {}, 300),
        (
            ["--max-num-seqs", "32", "--max-num-batched-tokens", "16384"],
            {CAPTURE_CAP_ENV: "8192"},
            8192,
        ),
        (["--max-num-batched-tokens", "16384"], {CAPTURE_CAP_ENV: "8192"}, 8192),
        (
            ["--max-num-seqs", "16384", "--max-num-batched-tokens", "16384"],
            {CAPTURE_CAP_ENV: "16384"},
            16384,
        ),
    ],
)
def test_multinode_vllm_035_split_defaults_are_preserved_across_both_ranks(
    parser_class, monkeypatch, flags, env, expected_cap
):
    for key, val in env.items():
        monkeypatch.setenv(key, val)

    monkeypatch.setattr(
        capture_cap, "detect_compute_capability", lambda: Probe((10, 0)), raising=False
    )
    leader = _serve_parser(parser_class, config_cls=CompilationConfigV035).parse_args(
        ["--grpc", "m", "--nnodes", "2", "--node-rank", "0", *flags]
    )

    monkeypatch.setattr(capture_cap, "detect_compute_capability", lambda: Probe(), raising=False)
    follower = _serve_parser(parser_class, config_cls=CompilationConfigV035).parse_args(
        ["--headless", "m", "--nnodes", "2", "--node-rank", "1", *flags]
    )

    for rank in (leader, follower):
        assert rank.max_cudagraph_capture_size is None
        assert rank.compilation_config.max_prefill_cudagraph_capture_tokens == expected_cap
        assert rank.compilation_config.max_decode_cudagraph_capture_requests == expected_cap


def test_detect_compute_capability_failed_probe_preserves_vllm_035_split_defaults(monkeypatch):
    _install_fake_vllm_platform(
        monkeypatch, is_cuda=True, capability=None, error=RuntimeError("nvml failed")
    )
    default_v035 = CompilationConfigV035()
    parsed = _namespace(
        max_num_seqs=64, max_num_batched_tokens=16384, compilation_config=default_v035
    )
    decision = apply_capture_cap(parsed, environ={})
    assert decision.cap is None
    assert decision.source == "default"
    assert "8192" in decision.detail
    assert "GPU probe failed (RuntimeError: nvml failed)" in decision.detail
    assert parsed.compilation_config is default_v035
    assert parsed.compilation_config.max_prefill_cudagraph_capture_tokens is None
    assert parsed.compilation_config.max_decode_cudagraph_capture_requests is None


@pytest.mark.parametrize(
    ("values", "expected_label"),
    [
        (
            {
                "compilation_config": CompilationConfigV035(
                    max_prefill_cudagraph_capture_tokens=128,
                    decode_cudagraph_capture_request_sizes=[1, "bad"],
                )
            },
            "max_prefill_cudagraph_capture_tokens=128",
        ),
        (
            {
                "compilation_config": CompilationConfigV035(
                    decode_cudagraph_capture_request_sizes=[1, "bad"]
                )
            },
            "decode_cudagraph_capture_request_sizes=[1, 'bad']",
        ),
        (
            {
                "compilation_config": CompilationConfigV035(
                    prefill_cudagraph_capture_token_sizes=[{"a": 1}, 2]
                )
            },
            "prefill_cudagraph_capture_token_sizes=[{'a': 1}, 2]",
        ),
        (
            {
                "compilation_config": CompilationConfigV035(
                    decode_cudagraph_capture_request_sizes=[True, 1]
                )
            },
            "decode_cudagraph_capture_request_sizes=[True, 1]",
        ),
        (
            {
                "compilation_config": (
                    '{"max_prefill_cudagraph_capture_tokens": 128, '
                    '"decode_cudagraph_capture_request_sizes": [1, "bad"]}'
                )
            },
            "max_prefill_cudagraph_capture_tokens=128",
        ),
        (
            {"compilation_config": {"cudagraph_capture_sizes": [1, "bad"]}},
            "cudagraph_capture_sizes=[1, 'bad']",
        ),
    ],
)
def test_malformed_explicit_size_lists_do_not_crash_startup_logging(
    monkeypatch, values, expected_label
):
    monkeypatch.setattr(
        capture_cap, "detect_compute_capability", lambda: Probe((9, 0)), raising=False
    )
    parsed = _namespace(max_num_seqs=32, max_num_batched_tokens=16384, **values)
    before = copy.deepcopy(vars(parsed))
    decision = apply_capture_cap(parsed, environ={})
    assert decision.cap is None
    assert decision.source == "operator"
    assert f"the operator's {expected_label} is kept" == decision.detail
    assert vars(parsed) == before


@pytest.mark.parametrize(
    ("max_num_seqs", "step", "env", "expected_cap", "expected_source"),
    [
        (32, 16384, {}, 512, "derived"),
        (128, 2048, {}, 512, "derived"),
        (32, 16384, {CAPTURE_CAP_ENV: "1024"}, 1024, "derived"),
        (None, 16384, {CAPTURE_CAP_ENV: "2048"}, 2048, "derived"),
        (None, None, {}, None, "window"),
    ],
)
def test_detect_compute_capability_non_cuda_vllm_035_split_config_derives_cap(
    monkeypatch, max_num_seqs, step, env, expected_cap, expected_source
):
    _install_fake_vllm_platform(monkeypatch, is_cuda=False, capability=(9, 4))
    default_v035 = CompilationConfigV035()
    parsed = _namespace(
        max_num_seqs=max_num_seqs,
        max_num_batched_tokens=step,
        compilation_config=default_v035,
    )
    decision = apply_capture_cap(parsed, environ=env)
    assert decision.cap == expected_cap
    assert decision.source == expected_source
    assert "non-CUDA platform" in decision.detail
    assert "8192" not in decision.detail
    assert "GPU capability undetected" not in decision.detail
    assert parsed.compilation_config.max_prefill_cudagraph_capture_tokens == expected_cap
    assert parsed.compilation_config.max_decode_cudagraph_capture_requests == expected_cap
    assert parsed.max_cudagraph_capture_size is None
    if expected_cap is None:
        assert parsed.compilation_config is default_v035
    else:
        assert parsed.compilation_config is not default_v035
        assert default_v035.max_prefill_cudagraph_capture_tokens is None


def test_detect_compute_capability_torch_hip_and_unknown_cuda_vllm_035_split_config(monkeypatch):
    vllm_mod = types.ModuleType("vllm")
    vllm_mod.__path__ = []
    monkeypatch.setitem(sys.modules, "vllm", vllm_mod)
    monkeypatch.delitem(sys.modules, "vllm.platforms", raising=False)

    # Known ROCm via loaded torch.version.hip derives 512 and honors knobs below 8192.
    _install_fake_torch(monkeypatch, hip="6.2.0", available=True, capability=(9, 4))
    hip_parsed = _namespace(
        max_num_seqs=32, max_num_batched_tokens=16384, compilation_config=CompilationConfigV035()
    )
    hip_dec = apply_capture_cap(hip_parsed, environ={})
    assert hip_dec.cap == 512
    assert "non-CUDA platform" in hip_dec.detail
    assert hip_parsed.compilation_config.max_prefill_cudagraph_capture_tokens == 512
    assert hip_parsed.compilation_config.max_decode_cudagraph_capture_requests == 512

    hip_1024 = _namespace(
        max_num_seqs=32, max_num_batched_tokens=16384, compilation_config=CompilationConfigV035()
    )
    assert apply_capture_cap(hip_1024, environ={CAPTURE_CAP_ENV: "1024"}).cap == 1024

    # Subsequent unknown-capability paths must reset non-CUDA state and preserve the SM 10.x floor.
    monkeypatch.delitem(sys.modules, "torch", raising=False)
    no_torch = _namespace(
        max_num_seqs=32, max_num_batched_tokens=16384, compilation_config=CompilationConfigV035()
    )
    no_torch_dec = apply_capture_cap(no_torch, environ={})
    assert no_torch_dec.cap is None
    assert "8192" in no_torch_dec.detail
    assert "GPU capability undetected" in no_torch_dec.detail

    _install_fake_torch(monkeypatch, hip=None, available=False, capability=(9, 0))
    unavail = _namespace(
        max_num_seqs=32, max_num_batched_tokens=16384, compilation_config=CompilationConfigV035()
    )
    assert apply_capture_cap(unavail, environ={}).cap is None

    _install_fake_vllm_platform(monkeypatch, is_cuda=True, capability=None)
    cuda_none = _namespace(
        max_num_seqs=32, max_num_batched_tokens=16384, compilation_config=CompilationConfigV035()
    )
    cuda_none_dec = apply_capture_cap(cuda_none, environ={})
    assert cuda_none_dec.cap is None
    assert "8192" in cuda_none_dec.detail
    assert "GPU capability undetected" in cuda_none_dec.detail

    # Multi-node skips GPU probing even when current_platform.is_cuda() is False.
    _install_fake_vllm_platform(monkeypatch, is_cuda=False, capability=None)
    mn = _namespace(
        max_num_seqs=32,
        max_num_batched_tokens=16384,
        nnodes=2,
        compilation_config=CompilationConfigV035(),
    )
    mn_dec = apply_capture_cap(mn, environ={})
    assert mn_dec.cap is None
    assert "multi-node default" in mn_dec.detail
    assert "8192" in mn_dec.detail


@pytest.mark.parametrize(
    "values",
    [
        {"cudagraph_capture_sizes": [], "compilation_config": CompilationConfigV035()},
        {"compilation_config": CompilationConfigV035(cudagraph_capture_sizes=[])},
    ],
)
def test_detect_compute_capability_non_cuda_empty_legacy_sizes_are_kept_on_vllm_035(
    monkeypatch, values
):
    _install_fake_vllm_platform(monkeypatch, is_cuda=False, capability=(9, 4))
    parsed = _namespace(max_num_seqs=32, max_num_batched_tokens=16384, **values)
    before = copy.deepcopy(vars(parsed))
    decision = apply_capture_cap(parsed, environ={})
    assert decision.cap is None
    assert decision.source == "operator"
    assert decision.detail == "the operator's cudagraph_capture_sizes=[] is kept"
    assert vars(parsed) == before


def test_patched_probe_record_stands_in_for_non_cuda_on_vllm_035_split_config(monkeypatch):
    monkeypatch.setattr(
        capture_cap, "detect_compute_capability", lambda: Probe(None, None, True), raising=False
    )
    parsed = _namespace(
        max_num_seqs=32, max_num_batched_tokens=16384, compilation_config=CompilationConfigV035()
    )
    decision = apply_capture_cap(parsed, environ={})
    assert decision.cap == 512
    assert decision.source == "derived"
    assert "non-CUDA platform" in decision.detail
    assert parsed.compilation_config.max_prefill_cudagraph_capture_tokens == 512
    assert parsed.compilation_config.max_decode_cudagraph_capture_requests == 512


def test_api_only_dp_head_zero_local_is_multinode_on_legacy_and_vllm_035_split(monkeypatch):
    monkeypatch.setattr(
        capture_cap, "detect_compute_capability", lambda: Probe((9, 0)), raising=False
    )
    for dp in (16, 1, None):
        for loc in (0, "0"):
            default_v035 = CompilationConfigV035()
            parsed = _namespace(
                max_num_seqs=None,
                max_num_batched_tokens=None,
                data_parallel_size=dp,
                data_parallel_size_local=loc,
                compilation_config=default_v035,
            )
            decision = apply_capture_cap(parsed, environ={})
            assert decision.cap is None
            assert "multi-node default" in decision.detail
            assert parsed.compilation_config is default_v035

    # Invalid or boolean local counts do not misclassify a single-node launch as multi-node.
    for bad_loc in (-1, False, "bad"):
        single = _namespace(
            max_num_seqs=None,
            max_num_batched_tokens=None,
            data_parallel_size=1,
            data_parallel_size_local=bad_loc,
        )
        assert apply_capture_cap(single, environ={}).cap == 1024


@pytest.mark.parametrize(
    ("overrides", "expected_label"),
    [
        ({"runner": "pooling"}, "--runner pooling"),
        ({"runner": " POOLING "}, "--runner pooling"),
        ({"runner": types.SimpleNamespace(value="pooling")}, "--runner pooling"),
        ({"runner": "draft"}, "--runner draft"),
        ({"task": "embed"}, "--task embed"),
        ({"task": "classify"}, "--task classify"),
        ({"task": "score"}, "--task score"),
        ({"task": "reward"}, "--task reward"),
        ({"convert": "embed"}, "--convert embed"),
        ({"convert": "classify"}, "--convert classify"),
        ({"runner": "generate", "convert": "embed"}, "--convert embed"),
        ({"runner_type": "pooling"}, "pooling"),
    ],
)
def test_explicit_non_generate_runner_flags_skip_capture_cap_on_sm90_legacy_and_split(
    monkeypatch, overrides, expected_label
):
    monkeypatch.setattr(
        capture_cap, "detect_compute_capability", lambda: Probe((9, 0)), raising=False
    )
    probed = []
    monkeypatch.setattr(capture_cap, "detect_runner_type", lambda p: probed.append(p) or "generate")

    for cfg in (CompilationConfig(), CompilationConfigV035()):
        parsed = _namespace(
            max_num_seqs=None, max_num_batched_tokens=None, compilation_config=cfg, **overrides
        )
        before = copy.deepcopy(vars(parsed))
        decision = apply_capture_cap(parsed, environ={})
        assert decision.cap is None
        assert decision.source == "runner"
        assert f"non-generate runner ({expected_label})" in decision.detail
        assert "derived" not in decision.detail
        assert vars(parsed) == before
        assert parsed.compilation_config is cfg

    # Knob ceiling still skips non-generate runners, while invalid knob values still fail fast.
    parsed_knob = _namespace(max_num_seqs=32, max_num_batched_tokens=16384, **overrides)
    assert apply_capture_cap(parsed_knob, environ={CAPTURE_CAP_ENV: "1024"}).source == "runner"
    with pytest.raises(ValueError, match=CAPTURE_CAP_ENV):
        apply_capture_cap(parsed_knob, environ={CAPTURE_CAP_ENV: "bad"})

    # Operator explicit caps and opt-out still report their own precedence before runner.
    assert (
        apply_capture_cap(
            _namespace(max_cudagraph_capture_size=128, **overrides), environ={}
        ).source
        == "operator"
    )
    assert apply_capture_cap(parsed_knob, environ={CAPTURE_CAP_ENV: "engine"}).source == "engine"
    assert probed == []


def test_auto_runner_probe_skips_pooling_checkpoints_and_preserves_case(
    parser_class, monkeypatch, caplog, mock_vllm_runner_resolver
):
    monkeypatch.setattr(
        capture_cap, "detect_compute_capability", lambda: Probe((9, 0)), raising=False
    )
    seen = []

    def _resolve(args):
        seen.append(args.model)
        return "pooling" if "Embedding" in (args.model or "") else "generate"

    mock_vllm_runner_resolver(_resolve)

    # Positional model_tag overrides default --model and preserves exact case.
    default_v035 = CompilationConfigV035()
    embed = _namespace(
        model_tag="Qwen/Qwen3-Embedding-0.6B",
        model="Qwen/Qwen2.5-1.5B-Instruct",
        runner="auto",
        max_num_seqs=None,
        max_num_batched_tokens=None,
        compilation_config=default_v035,
    )
    dec = apply_capture_cap(embed, environ={})
    assert dec.cap is None
    assert dec.source == "runner"
    assert "non-generate runner (pooling)" in dec.detail
    assert embed.compilation_config is default_v035
    assert seen == ["Qwen/Qwen3-Embedding-0.6B"]

    # Blank model_tag falls back to --model.
    embed_flag = _namespace(
        model_tag="   ",
        model="Qwen/Qwen3-Embedding-0.6B",
        runner="auto",
        max_num_seqs=64,
        max_num_batched_tokens=16384,
    )
    assert apply_capture_cap(embed_flag, environ={}).cap is None
    assert embed_flag.max_cudagraph_capture_size is None
    assert seen[-1] == "Qwen/Qwen3-Embedding-0.6B"

    # Auto-probed generate checkpoint still writes the derived cap without an unresolved note.
    gen_auto = _namespace(
        model="Qwen/Qwen3-8B",
        runner="auto",
        max_num_seqs=None,
        max_num_batched_tokens=None,
    )
    gen_auto_dec = apply_capture_cap(gen_auto, environ={})
    assert gen_auto_dec.cap == 1024
    assert gen_auto.max_cudagraph_capture_size == 1024
    assert "runner type unresolved" not in gen_auto_dec.detail
    assert seen[-1] == "Qwen/Qwen3-8B"

    # Explicit --runner generate or pre-resolved runner_type skips redundant probing.
    gen_explicit = _namespace(
        model="Qwen/Qwen3-Embedding-0.6B",
        runner="generate",
        max_num_seqs=None,
        max_num_batched_tokens=None,
    )
    before_calls = len(seen)
    assert apply_capture_cap(gen_explicit, environ={}).cap == 1024
    assert (
        apply_capture_cap(
            _namespace(
                model="Qwen/Qwen3-Embedding-0.6B",
                runner="auto",
                max_num_seqs=None,
                max_num_batched_tokens=None,
            ),
            environ={},
            runner_type="generate",
        ).cap
        == 1024
    )
    assert len(seen) == before_calls

    # Multi-node launches ignore inferred runner results and skip per-process runner probing so
    # ranks never diverge, while explicit --runner pooling still skips derivation on every rank.
    mn_auto = _namespace(
        model="Qwen/Qwen3-Embedding-0.6B",
        runner="auto",
        nnodes=2,
        max_num_seqs=32,
        max_num_batched_tokens=16384,
    )
    assert apply_capture_cap(mn_auto, environ={}).cap == 512
    assert (
        apply_capture_cap(
            _namespace(
                model="Qwen/Qwen3-Embedding-0.6B",
                runner="auto",
                nnodes=2,
                max_num_seqs=None,
                max_num_batched_tokens=None,
            ),
            environ={CAPTURE_CAP_ENV: "1024"},
            runner_type="pooling",
        ).cap
        == 1024
    )
    assert len(seen) == before_calls
    mn_explicit = _namespace(
        model="Qwen/Qwen3-Embedding-0.6B",
        runner="pooling",
        nnodes=2,
        max_num_seqs=32,
        max_num_batched_tokens=16384,
    )
    assert apply_capture_cap(mn_explicit, environ={}).cap is None

    # Failed runner probe (exception or empty runner_type) reports the fallback in decision detail
    # and never leaks a ValueError out of handoff_capture_cap as a bad env var.
    mock_vllm_runner_resolver(lambda _args: RuntimeError("hf-offline"))
    with caplog.at_level(logging.DEBUG, logger="smg_grpc_servicer.vllm.capture_cap"):
        failed_probe = _namespace(
            model="Qwen/Qwen3-8B", runner="auto", max_num_seqs=None, max_num_batched_tokens=None
        )
        failed_dec = apply_capture_cap(failed_probe, environ={})
        assert failed_dec.cap == 1024
        assert (
            "runner type unresolved (RuntimeError: hf-offline); treated as generate"
            in failed_dec.detail
        )
    assert any("hf-offline" in r.getMessage() for r in caplog.records)

    mock_vllm_runner_resolver(lambda _args: "")
    empty_dec = apply_capture_cap(
        _namespace(
            model="Qwen/Qwen3-8B", runner="auto", max_num_seqs=None, max_num_batched_tokens=None
        ),
        environ={},
    )
    assert empty_dec.cap == 1024
    assert (
        "runner type unresolved (ValueError: unusable runner_type); treated as generate"
        in empty_dec.detail
    )
    parsed_empty = _serve_parser(parser_class).parse_args(["--grpc", "Qwen/Qwen3-8B"])
    assert parsed_empty.max_cudagraph_capture_size == 1024

    # Plugin parse with --runner pooling skips capture cap on SM 9.0+.
    parsed_pool = _serve_parser(parser_class).parse_args(["--grpc", "m", "--runner", "pooling"])
    assert parsed_pool.max_cudagraph_capture_size is None


def test_multiline_runner_probe_exception_flattens_info_line_and_keeps_debug_traceback(
    monkeypatch, caplog, mock_vllm_runner_resolver
):
    from smg_grpc_servicer.vllm import start_defaults

    monkeypatch.setattr(
        capture_cap, "detect_compute_capability", lambda: Probe((9, 0)), raising=False
    )
    mock_vllm_runner_resolver(lambda _args: ValueError("bad config\r\ncheck\tmodel"))

    with caplog.at_level(logging.DEBUG, logger="smg_grpc_servicer.vllm.capture_cap"):
        ns = _namespace(
            model="Qwen/Qwen3-8B", runner="auto", max_num_seqs=None, max_num_batched_tokens=None
        )
        dec = apply_capture_cap(ns, environ={})
        capture_cap.log_capture_cap(dec)

    assert dec.cap == 1024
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

    debug_tb = [r for r in caplog.records if r.levelno == logging.DEBUG and r.exc_info is not None]
    assert len(debug_tb) == 1
    assert isinstance(debug_tb[0].exc_info[1], ValueError)
    assert "bad config\r\ncheck\tmodel" in str(debug_tb[0].exc_info[1])
    assert (
        start_defaults.RunnerProbeFailed(RuntimeError("  \n\t ")).note
        == "runner type unresolved (RuntimeError); treated as generate"
    )


def test_standalone_headless_runner_probe_failure_warns_to_stderr_without_handlers(
    parser_class, monkeypatch, capsys, mock_vllm_runner_resolver
):
    from smg_grpc_servicer.vllm import start_defaults

    monkeypatch.delenv("VLLM_LOGGING_LEVEL", raising=False)
    mock_vllm_runner_resolver(lambda _args: OSError("hub 429"))
    argv = ["--headless", "m", "--data-parallel-address", "127.0.0.1", "--max-num-seqs", "32"]
    pkg_logger = logging.getLogger("smg_grpc_servicer")
    note = "runner type unresolved (OSError: hub 429); treated as generate"

    with _no_handlers_anywhere():
        capsys.readouterr()
        parsed = _serve_parser(parser_class).parse_args(argv)
        parsed_again = _serve_parser(parser_class).parse_args(argv)
        err = capsys.readouterr().err
        pkg_handlers = list(pkg_logger.handlers)
    err_lines = err.splitlines()
    assert parsed.max_cudagraph_capture_size == 512
    assert parsed_again.max_cudagraph_capture_size == 512
    assert len(err_lines) == 1
    assert "CUDA-graph capture cap: 512," in err_lines[0] and note in err_lines[0]
    assert pkg_handlers == []

    def _headless_ns():
        return _namespace(
            model="m",
            headless=True,
            data_parallel_address="127.0.0.1",
            runner="auto",
            max_num_seqs=32,
            max_num_batched_tokens=None,
        )

    capture_cap._logged.clear()
    with _no_handlers_anywhere():
        capsys.readouterr()
        dec = apply_capture_cap(_headless_ns(), environ={})
        assert capture_cap.log_capture_cap(dec) is False
        dec_again = apply_capture_cap(_headless_ns(), environ={})
        assert capture_cap.log_capture_cap(dec_again) is False
        direct_err = capsys.readouterr().err
        direct_handlers = list(pkg_logger.handlers)
    direct_lines = direct_err.splitlines()
    assert dec.cap == 512 and dec_again.cap == 512
    assert len(direct_lines) == 1
    assert "CUDA-graph capture cap: 512," in direct_lines[0] and note in direct_lines[0]
    assert direct_handlers == []

    capture_cap._logged.clear()
    handed = start_defaults.RunnerProbeFailed(OSError("hub 429"))
    with _no_handlers_anywhere():
        capsys.readouterr()
        dec_handed = apply_capture_cap(_headless_ns(), environ={}, runner_type=handed)
        assert capture_cap.log_capture_cap(dec_handed) is False
        dec_handed_again = apply_capture_cap(_headless_ns(), environ={}, runner_type=handed)
        assert capture_cap.log_capture_cap(dec_handed_again) is False
        handed_err = capsys.readouterr().err
        handed_handlers = list(pkg_logger.handlers)
    handed_lines = handed_err.splitlines()
    assert dec_handed.cap == 512 and dec_handed_again.cap == 512
    assert len(handed_lines) == 1
    assert "CUDA-graph capture cap: 512," in handed_lines[0] and note in handed_lines[0]
    assert handed_handlers == []

    with _no_handlers_anywhere():
        capsys.readouterr()
        res = capture_cap.detect_runner_type(_headless_ns())
        detect_err = capsys.readouterr().err
        detect_handlers = list(pkg_logger.handlers)
    assert isinstance(res, start_defaults.RunnerProbeFailed)
    assert res.note == note and detect_err == "" and detect_handlers == []

    capture_cap._logged.clear()
    stream = io.StringIO()
    with _no_handlers_anywhere():
        capsys.readouterr()
        _vllm_configures_logging(stream)
        parsed_vllm = _serve_parser(parser_class).parse_args(argv)
        vllm_err = capsys.readouterr().err
    vllm_lines = stream.getvalue().splitlines()
    assert parsed_vllm.max_cudagraph_capture_size == 512
    assert len(vllm_lines) == 1
    assert "CUDA-graph capture cap: 512," in vllm_lines[0] and note in vllm_lines[0]
    assert vllm_err == ""

    capture_cap._logged.clear()
    stream_grpc = io.StringIO()
    with _no_handlers_anywhere():
        capsys.readouterr()
        parsed_grpc = _serve_parser(parser_class).parse_args(
            ["--grpc", "m", "--max-num-seqs", "32"]
        )
        grpc_err = capsys.readouterr().err
        _vllm_configures_logging(stream_grpc)
        _the_launcher_runs_serve_grpc(parsed_grpc, monkeypatch)
    assert parsed_grpc.max_cudagraph_capture_size == 512
    assert grpc_err == ""
    assert any(
        "CUDA-graph capture cap: 512," in line and note in line
        for line in stream_grpc.getvalue().splitlines()
    )
