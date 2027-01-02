"""Tests for SGLang servicer start defaults (``SMG_SGLANG_SERVICER_DEFAULTS``)."""

from __future__ import annotations

import argparse
import asyncio
import importlib.util
import json
import pickle
import sys
import threading
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
from smg_grpc_servicer.sglang import rust, start_defaults


class _SealedArgs:
    """Minimal stand-in for SGLang's sealed ``ServerArgs``."""

    def __init__(self, *, resolved: dict, **raw):
        self._resolved_overrides = [("sglang.resolve_once", dict(resolved))]
        self._resolution_finished = False
        self._launch_command = raw.pop("_launch_command", None)
        for key, value in raw.items():
            object.__setattr__(self, key, value)

    def resolve_once(self) -> None:
        self._resolution_finished = True

    def check_server_args(self) -> None:
        pass

    def __setattr__(self, name: str, value) -> None:
        if not name.startswith("_") and getattr(self, "_resolution_finished", False):
            raise AttributeError(f"server_args.{name} assigned after resolution")
        object.__setattr__(self, name, value)


def _view(args):
    vals = {k: v for k, v in vars(args).items() if not k.startswith("_")}
    for _, declared in getattr(args, "_resolved_overrides", ()):
        vals.update(declared)
    return SimpleNamespace(**vals)


def _mod(name: str, **attrs) -> ModuleType:
    m = ModuleType(name)
    for k, v in attrs.items():
        setattr(m, k, v)
    return m


def _setup_env(monkeypatch, *, resolved_overrides=None, **raw_overrides):
    def declare(args, source, **fields):
        args._resolved_overrides.append((source, dict(fields)))

    for name, attrs in (
        ("sglang", {}),
        ("sglang.srt", {}),
        ("sglang.srt.arg_groups", {}),
        ("sglang.srt.arg_groups.model_override_base", {"resolved_view": _view}),
        ("sglang.srt.arg_groups.overrides", {"declare_resolution": declare}),
    ):
        monkeypatch.setitem(sys.modules, name, _mod(name, **attrs))

    cfg = SimpleNamespace(
        dtype="torch.bfloat16",
        context_len=4096,
        vocab_size=1024,
        is_generation=True,
        is_multimodal=False,
        hf_eos_token_id={2},
        hf_config=SimpleNamespace(
            model_type="qwen4",
            architectures=["Qwen4ExpForConditionalGeneration"],
            pad_token_id=0,
            bos_token_id=1,
            id2label=None,
            num_labels=0,
        ),
        get_default_sampling_params=lambda: {},
    )
    monkeypatch.setattr(rust, "_model_config", lambda _a: cfg)
    monkeypatch.setattr(rust, "resolve_auto_parsers", lambda _a: None)

    raw = {
        "model_path": "org/hybrid",
        "tokenizer_path": None,
        "served_model_name": "hybrid",
        "weight_version": None,
        "preferred_sampling_params": None,
        "max_running_requests": None,
        "dp_size": 1,
        "attn_dp_size": 1,
        "enable_dp_attention": False,
        "pp_size": 1,
        "host": "127.0.0.1",
        "port": 30011,
        "revision": None,
        "disaggregation_mode": "null",
        "encoder_only": False,
        "disable_radix_cache": False,
        "disable_overlap_schedule": False,
        "prefill_decode_interval": None,
        "mamba_radix_cache_strategy": "auto",
        "kv_events_config": None,
        "enable_metrics": False,
        **raw_overrides,
    }
    resolved = {
        "prefill_decode_interval": (
            0 if raw["prefill_decode_interval"] is None else raw["prefill_decode_interval"]
        ),
        "uses_mamba_radix_cache": True,
        "mamba_radix_cache_strategy": (
            "extra_buffer"
            if raw["mamba_radix_cache_strategy"] == "auto"
            else raw["mamba_radix_cache_strategy"]
        ),
        "pp_size": raw["pp_size"],
        "disable_radix_cache": raw["disable_radix_cache"],
        "disable_overlap_schedule": raw["disable_overlap_schedule"],
        "disaggregation_mode": raw["disaggregation_mode"],
        "encoder_only": raw["encoder_only"],
        **(resolved_overrides or {}),
    }
    return _SealedArgs(resolved=resolved, **raw)


def _run_cli(monkeypatch, argv, args, serve_coro):
    monkeypatch.delenv("SMG_SGLANG_EPD", raising=False)
    for name, attrs in (
        ("sglang.srt.plugins", {"load_plugins": lambda: None}),
        ("sglang.srt.server_args", {"prepare_server_args": lambda _a: args}),
        (
            "sglang.srt.utils",
            {"configure_logger": lambda _a: None, "kill_process_tree": lambda *_a, **_k: None},
        ),
        ("smg_grpc_servicer.sglang.server", {"serve_grpc": serve_coro}),
    ):
        monkeypatch.setitem(sys.modules, name, _mod(name, **attrs))
    from smg_grpc_servicer.sglang.__main__ import main

    main(argv)


def test_hybrid_applies_both_defaults_advertises_and_logs_once(monkeypatch, caplog):
    args = _setup_env(monkeypatch)
    launcher = rust.SglangLauncher()
    with caplog.at_level("INFO"):
        facts = launcher.facts(args)
        launcher.facts(args)  # idempotent: second pass adds no duplicate log line

    view = _view(args)
    assert (view.prefill_decode_interval, view.mamba_radix_cache_strategy) == (
        2,
        "extra_buffer_lazy",
    )
    assert args._resolved_overrides[0][0] == "sglang.resolve_once"
    assert getattr(args, "prefill_decode_interval") is None
    assert getattr(args, "mamba_radix_cache_strategy") == "auto"
    advertised = json.loads(facts["server_args_json"])
    assert advertised["prefill_decode_interval"] == 2
    assert advertised["mamba_radix_cache_strategy"] == "extra_buffer_lazy"
    lines = [r.message for r in caplog.records if "Start default:" in r.message]
    assert len(lines) == 2
    assert any("--prefill-decode-interval 2" in line for line in lines)
    assert any("--mamba-radix-cache-strategy extra_buffer_lazy" in line for line in lines)


@pytest.mark.parametrize(
    ("raw", "res", "want_interval", "want_strategy"),
    [
        ({}, {"uses_mamba_radix_cache": False, "mamba_radix_cache_strategy": "auto"}, 2, "auto"),
        ({}, {"mamba_radix_cache_strategy": "no_buffer"}, 2, "no_buffer"),
        ({"disable_overlap_schedule": True}, {}, 2, "extra_buffer"),
        ({"pp_size": 2}, {}, 2, "extra_buffer"),
        ({"disaggregation_mode": "prefill"}, {}, 0, "extra_buffer"),
        ({"disaggregation_mode": "decode"}, {}, 0, "extra_buffer"),
        ({}, {"is_embedding": True}, 0, "extra_buffer"),
        (
            {},
            {"prefill_decode_interval": 22, "mamba_radix_cache_strategy": "extra_buffer_lazy"},
            22,
            "extra_buffer_lazy",
        ),
    ],
)
def test_unapplicable_models_and_modes_skip_defaults(
    monkeypatch, raw, res, want_interval, want_strategy
):
    args = _setup_env(monkeypatch, resolved_overrides=res, **raw)
    rust.SglangLauncher().facts(args)
    view = _view(args)
    assert (view.prefill_decode_interval, view.mamba_radix_cache_strategy) == (
        want_interval,
        want_strategy,
    )


@pytest.mark.parametrize(
    ("argv", "raw", "want_interval", "want_strategy"),
    [
        (
            ["--model-path", "m", "--prefill-decode-interval", "0", "--api-key", "secret"],
            {"prefill_decode_interval": 0},
            0,
            "extra_buffer_lazy",
        ),
        (
            ["--model-path", "m", "--mamba-radix-cache-strategy", "extra_buffer"],
            {"mamba_radix_cache_strategy": "extra_buffer"},
            2,
            "extra_buffer",
        ),
        (["--model-path", "m", "--mamba-radix-cache-strategy", "auto"], {}, 2, "extra_buffer"),
        # Unit check of _launch_command token matching (underscore/hyphen normalization);
        # real YAML parsing is verified in test_yaml_config_explicit_auto_vs_omitted_with_sglang_installed.
        (
            ["--model-path", "m", "--config", "c.yaml"],
            {"_launch_command": "--mamba_radix_cache_strategy auto --model-path m"},
            2,
            "extra_buffer",
        ),
    ],
)
def test_stated_settings_kept_on_cli_and_config(
    monkeypatch, argv, raw, want_interval, want_strategy
):
    args = _setup_env(monkeypatch, **raw)

    async def fake_serve(parsed):
        rust.SglangLauncher().facts(parsed)

    _run_cli(monkeypatch, argv, args, fake_serve)
    view = _view(args)
    assert (view.prefill_decode_interval, view.mamba_radix_cache_strategy) == (
        want_interval,
        want_strategy,
    )
    assert "secret" not in repr(vars(args))


@pytest.mark.parametrize("off", ["off", "0", "engine"])
def test_opt_out_env_disables_all_defaults(monkeypatch, caplog, off):
    args = _setup_env(monkeypatch)
    monkeypatch.setenv("SMG_SGLANG_SERVICER_DEFAULTS", off)
    with caplog.at_level("INFO"):
        rust.SglangLauncher().facts(args)
    view = _view(args)
    assert (view.prefill_decode_interval, view.mamba_radix_cache_strategy) == (0, "extra_buffer")
    assert not any("Start default:" in r.message for r in caplog.records)


def test_invalid_defaults_env_exits_2(monkeypatch, caplog):
    args = _setup_env(monkeypatch)
    monkeypatch.setenv("SMG_SGLANG_SERVICER_DEFAULTS", "bogus")
    launched = []

    async def fake_serve(_parsed):
        launched.append(True)

    with caplog.at_level("ERROR"), pytest.raises(SystemExit) as exc:
        _run_cli(monkeypatch, ["--model-path", "m"], args, fake_serve)
    assert exc.value.code == 2 and "SMG_SGLANG_SERVICER_DEFAULTS" in caplog.text and not launched


def test_python_servicer_applies_start_defaults(monkeypatch):
    args = _setup_env(monkeypatch)
    monkeypatch.setenv("SMG_SGLANG_SERVICER_IMPL", "python")
    seen = []

    class _Stop(Exception):
        pass

    def fake_publish(a, *, role):
        seen.append((role, _view(a)))
        raise _Stop

    for name, attrs in (
        ("grpc", {"aio": SimpleNamespace()}),
        ("grpc_health", {}),
        ("grpc_health.v1", {"health_pb2_grpc": SimpleNamespace()}),
        ("grpc_reflection", {}),
        ("grpc_reflection.v1alpha", {"reflection": SimpleNamespace()}),
        ("sglang.srt.configs", {}),
        ("sglang.srt.configs.model_config", {"ModelConfig": object}),
        ("sglang.srt.disaggregation", {}),
        (
            "sglang.srt.disaggregation.utils",
            {"FAKE_BOOTSTRAP_HOST": "2.2.2.2", "DisaggregationMode": object},
        ),
        ("sglang.srt.managers", {}),
        ("sglang.srt.managers.disagg_service", {"start_disagg_service": lambda _a=None: None}),
        ("sglang.srt.runtime_context", {"publish": fake_publish}),
        ("sglang.srt.server_args", {"PortArgs": object, "ServerArgs": object}),
        ("sglang.srt.utils", {"kill_process_tree": lambda _p: None}),
        (
            "smg_grpc_proto",
            {
                "sglang_scheduler_pb2": SimpleNamespace(),
                "sglang_scheduler_pb2_grpc": SimpleNamespace(),
            },
        ),
        ("smg_grpc_servicer.sglang.health_servicer", {"SGLangHealthServicer": object}),
        (
            "smg_grpc_servicer.sglang.request_manager",
            {"GrpcRequestManager": object, "init_request_tracing": lambda: False},
        ),
        (
            "smg_grpc_servicer.sglang.scheduler_launcher",
            {
                "SchedulerStartError": RuntimeError,
                "launch_scheduler_process_only": lambda **_k: None,
                "terminate_scheduler_processes": lambda _p: None,
            },
        ),
        ("smg_grpc_servicer.sglang.servicer", {"SGLangSchedulerServicer": object}),
    ):
        monkeypatch.setitem(sys.modules, name, _mod(name, **attrs))

    path = Path(__file__).parents[1] / "smg_grpc_servicer" / "sglang" / "server.py"
    spec = importlib.util.spec_from_file_location("test_sglang_defaults_server", path)
    assert spec is not None and spec.loader is not None
    server_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(server_mod)
    monkeypatch.setattr(server_mod, "default_kv_events_config", lambda *_a, **_k: None)
    monkeypatch.setattr(server_mod, "prepare_model_metadata", lambda _a: None)
    monkeypatch.setattr(server_mod, "resolve_auto_parsers", lambda _a: None)

    with pytest.raises(_Stop):
        asyncio.run(server_mod.serve_grpc(args))
    assert seen[0][0] == "tokenizer"
    assert (seen[0][1].prefill_decode_interval, seen[0][1].mamba_radix_cache_strategy) == (
        2,
        "extra_buffer_lazy",
    )


def test_multinode_follower_off_main_thread_passes_defaults_to_headless(monkeypatch, caplog):
    args = _setup_env(
        monkeypatch, nnodes=2, node_rank=1, tp_size=4, dist_init_addr="10.0.0.1:29500"
    )
    plan = rust.resolve_multinode_plan(args)
    assert plan is not None
    received = []

    class _DoneEngine:
        def poll(self):
            return 0

        def terminate(self):
            pass

        def wait(self, timeout=None):
            return 0

        def kill(self):
            pass

        def kill_descendants(self):
            pass

    def fake_headless(server_args, *, handshake_port=0, handshake_address=None):
        received.append((server_args, _view(server_args), handshake_address))
        return _DoneEngine()

    monkeypatch.setattr(rust, "launch_headless_scheduler", fake_headless)
    monkeypatch.setattr(rust, "serve_scheduler_metrics", lambda _a: None)
    errors = []

    def run_off_thread():
        try:
            asyncio.run(rust.serve_follower(args, plan, poll_secs=0.01))
        except BaseException as exc:
            errors.append(exc)

    with caplog.at_level("INFO"):
        worker = threading.Thread(target=run_off_thread)
        worker.start()
        worker.join(timeout=5.0)

    assert not errors and len(received) == 1
    _raw, view, _addr = received[0]
    assert (view.prefill_decode_interval, view.mamba_radix_cache_strategy) == (
        2,
        "extra_buffer_lazy",
    )
    assert len([r for r in caplog.records if "Start default:" in r.message]) == 2


def test_standalone_headless_applies_defaults_and_respects_cli_auto(monkeypatch):
    pytest.importorskip("msgspec")
    pytest.importorskip("zmq")
    from smg_grpc_servicer.sglang import headless

    for argv, want_strategy in (
        (["--model-path", "m"], "extra_buffer_lazy"),
        (["--model-path", "m", "--mamba-radix-cache-strategy", "auto"], "extra_buffer"),
    ):
        args = _setup_env(monkeypatch)
        published = []

        class _Stop(Exception):
            pass

        def fake_publish(a, *, role):
            published.append(_view(a))
            raise _Stop

        for name, attrs in (
            ("sglang.srt.entrypoints", {}),
            (
                "sglang.srt.entrypoints.engine",
                {"Engine": object, "_set_envs_and_config": lambda _a: None},
            ),
            ("sglang.srt.managers", {}),
            ("sglang.srt.managers.scheduler", {"run_scheduler_process": lambda *_a: None}),
            ("sglang.srt.plugins", {"load_plugins": lambda: None}),
            ("sglang.srt.runtime_context", {"publish": fake_publish}),
            (
                "sglang.srt.server_args",
                {"PortArgs": object, "prepare_server_args": lambda _a: args},
            ),
            (
                "sglang.srt.utils",
                {"configure_logger": lambda _a: None, "kill_process_tree": lambda *_a, **_k: None},
            ),
            (
                "smg_grpc_servicer.sglang.scheduler_launcher",
                {"terminate_scheduler_processes": lambda _p: None},
            ),
        ):
            monkeypatch.setitem(sys.modules, name, _mod(name, **attrs))
        monkeypatch.setattr(
            "smg_grpc_servicer.rust_lifecycle.ensure_spawn_start_method", lambda _w: None
        )
        monkeypatch.setattr("smg_grpc_servicer.sglang.compat.resolve_auto_parsers", lambda _a: None)

        ours = argparse.Namespace(zmq_handshake_address="tcp://127.0.0.1:9999", zmq_engine_index=0)
        with pytest.raises(_Stop):
            headless.launch(ours, argv)
        assert (published[0].prefill_decode_interval, published[0].mamba_radix_cache_strategy) == (
            2,
            want_strategy,
        )


def test_already_published_args_warns_once_per_refused_setting(monkeypatch, caplog):
    args = _setup_env(monkeypatch)
    args.resolve_once()

    def refuse_published(_a, _src, **_fields):
        raise ValueError("already published")

    monkeypatch.setitem(
        sys.modules,
        "sglang.srt.arg_groups.overrides",
        _mod("sglang.srt.arg_groups.overrides", declare_resolution=refuse_published),
    )
    monkeypatch.setitem(
        sys.modules,
        "sglang.srt.runtime_context",
        _mod("sglang.srt.runtime_context", get_context=lambda: SimpleNamespace(server_args=args)),
    )

    with caplog.at_level("WARNING"):
        first = start_defaults.apply_start_defaults(args)
        second = start_defaults.apply_start_defaults(args)

    assert first == {} and second == {}
    view = _view(args)
    assert (view.prefill_decode_interval, view.mamba_radix_cache_strategy) == (0, "extra_buffer")
    warnings = [r.message for r in caplog.records if r.levelname == "WARNING"]
    assert len(warnings) == 2
    assert any("--prefill-decode-interval" in w and "keeping 0" in w for w in warnings)
    assert any(
        "--mamba-radix-cache-strategy" in w and "keeping 'extra_buffer'" in w for w in warnings
    )


@pytest.mark.parametrize("already_published", [False, True])
def test_off_thread_headless_handoff_matches_advertised_defaults(monkeypatch, already_published):
    pytest.importorskip("msgspec")
    pytest.importorskip("zmq")
    from smg_grpc_servicer.sglang import headless

    args = _setup_env(monkeypatch)
    if already_published:
        args.resolve_once()

        def refuse_when_published(target, source, **fields):
            if target is args:
                raise ValueError("already published")
            target._resolved_overrides.append((source, dict(fields)))

        monkeypatch.setitem(
            sys.modules,
            "sglang.srt.arg_groups.overrides",
            _mod("sglang.srt.arg_groups.overrides", declare_resolution=refuse_when_published),
        )
        monkeypatch.setitem(
            sys.modules,
            "sglang.srt.runtime_context",
            _mod(
                "sglang.srt.runtime_context",
                get_context=lambda: SimpleNamespace(server_args=args),
            ),
        )

    facts = rust.SglangLauncher().facts(args)
    advertised = json.loads(facts["server_args_json"])
    want = (advertised["prefill_decode_interval"], advertised["mamba_radix_cache_strategy"])

    # Simulate spawning headless.run in a fresh process where nothing is published yet.
    child_args = pickle.loads(pickle.dumps(args))
    assert child_args is not args
    published = []

    class _Stop(Exception):
        pass

    def fake_publish(a, *, role):
        published.append(_view(a))
        raise _Stop

    def child_get_context():
        raise ValueError("config not published")

    for name, attrs in (
        ("sglang.srt.entrypoints", {}),
        (
            "sglang.srt.entrypoints.engine",
            {"Engine": object, "_set_envs_and_config": lambda _a: None},
        ),
        ("sglang.srt.managers", {}),
        ("sglang.srt.managers.scheduler", {"run_scheduler_process": lambda *_a: None}),
        ("sglang.srt.plugins", {"load_plugins": lambda: None}),
        (
            "sglang.srt.runtime_context",
            {"publish": fake_publish, "get_context": child_get_context},
        ),
        ("sglang.srt.server_args", {"PortArgs": object}),
        (
            "sglang.srt.utils",
            {"configure_logger": lambda _a: None, "kill_process_tree": lambda *_a, **_k: None},
        ),
        (
            "smg_grpc_servicer.sglang.scheduler_launcher",
            {"terminate_scheduler_processes": lambda _p: None},
        ),
    ):
        monkeypatch.setitem(sys.modules, name, _mod(name, **attrs))
    monkeypatch.setattr(
        "smg_grpc_servicer.rust_lifecycle.ensure_spawn_start_method", lambda _w: None
    )
    monkeypatch.setattr("smg_grpc_servicer.sglang.compat.resolve_auto_parsers", lambda _a: None)

    with pytest.raises(_Stop):
        headless.run(child_args, "tcp://127.0.0.1:9999")
    assert (published[0].prefill_decode_interval, published[0].mamba_radix_cache_strategy) == want
    if already_published:
        assert want == (0, "extra_buffer")
    else:
        assert want == (2, "extra_buffer_lazy")


def test_yaml_config_explicit_auto_vs_omitted_with_sglang_installed(tmp_path):
    sa_mod = pytest.importorskip("sglang.srt.server_args")
    overrides_mod = pytest.importorskip("sglang.srt.arg_groups.overrides")
    view_mod = pytest.importorskip("sglang.srt.arg_groups.model_override_base")

    explicit_yaml = tmp_path / "explicit.yaml"
    explicit_yaml.write_text("model-path: dummy\nmamba-radix-cache-strategy: auto\n")
    omitted_yaml = tmp_path / "omitted.yaml"
    omitted_yaml.write_text("model-path: dummy\n")

    explicit_args = sa_mod.prepare_server_args(["--config", str(explicit_yaml)])
    omitted_args = sa_mod.prepare_server_args(["--config", str(omitted_yaml)])
    for parsed in (explicit_args, omitted_args):
        parsed._resolution_finished = True
        overrides_mod.declare_resolution(
            parsed,
            "test",
            prefill_decode_interval=0,
            uses_mamba_radix_cache=True,
            mamba_radix_cache_strategy="extra_buffer",
        )
        start_defaults.apply_start_defaults(parsed)

    assert view_mod.resolved_view(explicit_args).mamba_radix_cache_strategy == "extra_buffer"
    assert view_mod.resolved_view(omitted_args).mamba_radix_cache_strategy == "extra_buffer_lazy"
    assert view_mod.resolved_view(explicit_args).prefill_decode_interval == 2
    assert view_mod.resolved_view(omitted_args).prefill_decode_interval == 2


def test_native_server_args_pickle_preserves_refused_decision_with_sglang_installed(monkeypatch):
    ServerArgs = pytest.importorskip("sglang.srt.server_args").ServerArgs
    overrides_mod = pytest.importorskip("sglang.srt.arg_groups.overrides")
    validation_hook = pytest.importorskip("sglang.srt.arg_groups.validation_hook")
    runtime_ctx = pytest.importorskip("sglang.srt.runtime_context")
    utils_mod = pytest.importorskip("sglang.srt.utils")
    pytest.importorskip("msgspec")
    pytest.importorskip("zmq")
    from smg_grpc_servicer.sglang import headless

    args = ServerArgs(model_path="dummy")
    args.resolve_once()
    overrides_mod.declare_resolution(
        args,
        "test",
        prefill_decode_interval=0,
        uses_mamba_radix_cache=True,
        mamba_radix_cache_strategy="extra_buffer",
    )

    def parent_ctx():
        return SimpleNamespace(server_args=args)

    monkeypatch.setattr(runtime_ctx, "get_context", parent_ctx)
    monkeypatch.setattr(overrides_mod, "get_context", parent_ctx)
    assert start_defaults.apply_start_defaults(args) == {}
    advertised = json.loads(rust.server_facts(args)["server_args_json"])
    assert (advertised["prefill_decode_interval"], advertised["mamba_radix_cache_strategy"]) == (
        0,
        "extra_buffer",
    )

    child_args = pickle.loads(pickle.dumps(args))
    assert child_args is not args

    def child_ctx():
        raise ValueError("config not published")

    published = []

    class _Stop(Exception):
        pass

    def fake_publish(a, *, role):
        published.append(a.resolved_dict())
        raise _Stop

    # Stub modules headless.run imports for the first time so none binds patched names.
    for name, attrs in (
        (
            "sglang.srt.entrypoints.engine",
            {"Engine": object, "_set_envs_and_config": lambda _a: None},
        ),
        ("sglang.srt.managers.scheduler", {"run_scheduler_process": lambda *_a: None}),
        ("sglang.srt.plugins", {"load_plugins": lambda: None}),
        (
            "smg_grpc_servicer.sglang.scheduler_launcher",
            {"terminate_scheduler_processes": lambda _p: None},
        ),
    ):
        monkeypatch.setitem(sys.modules, name, _mod(name, **attrs))
    monkeypatch.setattr(runtime_ctx, "get_context", child_ctx)
    monkeypatch.setattr(overrides_mod, "get_context", child_ctx)
    monkeypatch.setattr(runtime_ctx, "publish", fake_publish)
    monkeypatch.setattr(utils_mod, "configure_logger", lambda _a: None)
    monkeypatch.setattr(validation_hook, "check_server_args", lambda _a: None)
    monkeypatch.setattr(
        "smg_grpc_servicer.rust_lifecycle.ensure_spawn_start_method", lambda _w: None
    )
    monkeypatch.setattr("smg_grpc_servicer.sglang.compat.resolve_auto_parsers", lambda _a: None)

    with pytest.raises(_Stop):
        headless.run(child_args, "tcp://127.0.0.1:9999")
    assert (
        published[0]["prefill_decode_interval"],
        published[0]["mamba_radix_cache_strategy"],
    ) == (0, "extra_buffer")


def test_server_facts_advertises_resolved_mamba_cache_fields(monkeypatch):
    hybrid = _setup_env(
        monkeypatch,
        uses_mamba_radix_cache=False,
        mamba_max_states_per_path=1,
        hybrid_cache_checkpoints_level=3,
        resolved_overrides={
            "uses_mamba_radix_cache": True,
            "mamba_max_states_per_path": None,
            "hybrid_cache_checkpoints_level": 3,
            "hybrid_cache_checkpoint_policy": "decode",
        },
    )
    assert getattr(hybrid, "uses_mamba_radix_cache") is False
    assert getattr(hybrid, "mamba_max_states_per_path") == 1
    hybrid_advertised = json.loads(rust.server_facts(hybrid)["server_args_json"])
    assert hybrid_advertised["uses_mamba_radix_cache"] is True
    assert "mamba_max_states_per_path" not in hybrid_advertised
    assert "mamba_path_state_cap" not in hybrid_advertised
    assert hybrid_advertised["hybrid_cache_checkpoints_level"] == 3
    assert hybrid_advertised["hybrid_cache_checkpoint_policy"] == "decode"

    plain = _setup_env(
        monkeypatch,
        uses_mamba_radix_cache=True,
        mamba_max_states_per_path=1,
        resolved_overrides={
            "uses_mamba_radix_cache": False,
            "hybrid_cache_checkpoint_policy": "both",
            "mamba_max_states_per_path": -1,
        },
    )
    assert getattr(plain, "uses_mamba_radix_cache") is True
    plain_advertised = json.loads(rust.server_facts(plain)["server_args_json"])
    assert plain_advertised["uses_mamba_radix_cache"] is False
    assert "mamba_path_state_cap" not in plain_advertised
    assert plain_advertised["hybrid_cache_checkpoint_policy"] == "both"
    assert plain_advertised["mamba_max_states_per_path"] == -1
