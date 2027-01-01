"""Tests for TokenSpeed servicer start defaults (``SMG_TOKENSPEED_SERVICER_DEFAULTS``)."""

from __future__ import annotations

import asyncio
import dataclasses
import enum
import importlib.util
import json
import logging
import pickle
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest
from smg_grpc_servicer import rust_lifecycle
from smg_grpc_servicer.tokenspeed import rust


class _DisaggMode(enum.Enum):
    NULL = "null"
    PREFILL = "prefill"
    DECODE = "decode"
    ENCODE = "encode"


@dataclasses.dataclass
class _ServerArgs:
    """Stand-in for TokenSpeed's mutable ``ServerArgs`` dataclass."""

    model: str = "org/m"
    tokenizer: str | None = None
    served_model_name: str | None = "served"
    host: str = "127.0.0.1"
    port: int = 50051
    max_num_seqs: int | None = 160
    preferred_sampling_params: str | None = None
    kv_events_config: str | None = None
    mapping: SimpleNamespace = dataclasses.field(
        default_factory=lambda: SimpleNamespace(
            attn=SimpleNamespace(dp_size=1, has_dp=False), rank=None
        )
    )
    enable_memory_saver: bool = False
    zmq_msgpack: bool = False
    skip_tokenizer_init: bool = False
    hf_token: str | None = None
    data_parallel_address: str = "127.0.0.1"
    data_parallel_rpc_port: int = 30500
    zmq_engine_index: int = 0
    disaggregation_mode: object = "null"
    disaggregation_bootstrap_port: int = 8998
    disaggregation_transfer_backend: str = "mooncake"
    prefill_decode_interval: object = 0


@dataclasses.dataclass
class _NullableIntervalArgs(_ServerArgs):
    """Stand-in for a TokenSpeed ``ServerArgs`` whose field default is ``None``."""

    prefill_decode_interval: object = None


@dataclasses.dataclass
class _NonZeroDefaultIntervalArgs(_ServerArgs):
    """Stand-in for a future TokenSpeed ``ServerArgs`` with a non-zero engine default."""

    prefill_decode_interval: object = 3


@dataclasses.dataclass
class _LegacyServerArgs:
    """Stand-in for an older TokenSpeed ``ServerArgs`` lacking ``prefill_decode_interval``."""

    model: str = "org/m"
    host: str = "127.0.0.1"
    port: int = 50051
    disaggregation_mode: str = "null"


@dataclasses.dataclass(frozen=True)
class _FrozenServerArgs:
    """Stand-in for a read-only ``ServerArgs`` refusing attribute mutation."""

    model: str = "org/m"
    disaggregation_mode: str = "null"
    prefill_decode_interval: int = 0


def _mod(name: str, **attrs) -> ModuleType:
    module = ModuleType(name)
    for key, value in attrs.items():
        setattr(module, key, value)
    return module


def _stub_servicer_helpers(monkeypatch) -> None:
    class _Servicer:
        @staticmethod
        def _static_supported_modalities(_model_config, _hf_config):
            return []

    def make_json_serializable(obj):
        if obj is None or isinstance(obj, (bool, int, float, str)):
            return obj
        if isinstance(obj, dict):
            return {str(k): make_json_serializable(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [make_json_serializable(v) for v in obj]
        return str(obj)

    monkeypatch.setitem(
        sys.modules,
        "smg_grpc_servicer.tokenspeed.servicer",
        _mod(
            "smg_grpc_servicer.tokenspeed.servicer",
            TokenSpeedSchedulerServicer=_Servicer,
            _make_json_serializable=make_json_serializable,
            _shm_namespace_id=lambda: "boot:1",
        ),
    )


def _run_cli(monkeypatch, argv: list[str], args: object, *, serve_rust_cb, serve_grpc_cb=None):
    def prepare_server_args(_rest):
        return args

    for name, attrs in (
        ("tokenspeed", {}),
        ("tokenspeed.runtime", {}),
        ("tokenspeed.runtime.utils", {}),
        (
            "tokenspeed.runtime.utils.server_args",
            {"prepare_server_args": prepare_server_args, "ServerArgs": type(args)},
        ),
        (
            "smg_grpc_servicer.tokenspeed.server",
            {"serve_grpc": serve_grpc_cb or (lambda _a: asyncio.sleep(0))},
        ),
    ):
        monkeypatch.setitem(sys.modules, name, _mod(name, **attrs))

    path = Path(rust.__file__).with_name("__main__.py")
    spec = importlib.util.spec_from_file_location("test_tokenspeed_defaults_main", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "serve_rust", serve_rust_cb)
    monkeypatch.setattr(module, "uvloop", None)
    module.main(argv)


def _serve_rust_recording(monkeypatch, tmp_path, args: object) -> dict:
    recorded: dict = {}

    class FakeServer:
        def __init__(self, **kwargs):
            self.address = kwargs["bind_address"]
            self.running = True
            self.last_error = None
            self.engine_ready = True
            recorded["server_kwargs"] = kwargs

        def set_serving(self, _serving: bool) -> None:
            pass

        def stop(self, _timeout: float) -> None:
            pass

    monkeypatch.setitem(sys.modules, "smg", _mod("smg"))
    monkeypatch.setitem(
        sys.modules,
        "smg.servicer",
        _mod(
            "smg.servicer",
            TokenSpeedGrpcServer=FakeServer,
            init_servicer_tracing=lambda: None,
        ),
    )
    _stub_servicer_helpers(monkeypatch)
    monkeypatch.setattr(
        rust,
        "_model_config",
        lambda _a: SimpleNamespace(
            hf_config=SimpleNamespace(
                model_type="qwen3",
                architectures=["Qwen3ForCausalLM"],
                eos_token_id=2,
                pad_token_id=0,
                bos_token_id=1,
            ),
            hf_text_config=None,
            context_len=4096,
            vocab_size=1024,
            dtype="torch.bfloat16",
        ),
    )
    monkeypatch.setattr(rust, "default_kv_events_config", lambda *_a, **_k: None)
    monkeypatch.setattr(rust, "tokenizer_dir_for", lambda _a: str(tmp_path))
    monkeypatch.setattr(rust, "prefill_bootstrap_server_is_the_launchers", lambda _a: False)
    monkeypatch.setattr(rust, "kv_bootstrap_server", lambda _a: None)
    monkeypatch.setattr(rust_lifecycle, "free_port", lambda exclude=(): 24321)
    monkeypatch.setattr(rust_lifecycle, "default_socket_dir", lambda: str(tmp_path / "sockets"))
    monkeypatch.setenv(rust.WARMUP_ENV, "off")
    monkeypatch.delenv(rust.HANDSHAKE_PORT_ENV, raising=False)

    def fake_launch(headless):
        recorded["headless"] = headless
        return SimpleNamespace(poll=lambda: 0, terminate=lambda: None, kill_descendants=lambda: 0)

    async def fake_supervise(_server, _engine, **_kwargs):
        return 0

    monkeypatch.setattr(rust, "launch_scheduler_ranks", fake_launch)
    monkeypatch.setattr(rust_lifecycle, "supervise", fake_supervise)

    assert asyncio.run(rust.serve_rust(args)) == 0
    return recorded


async def _run_python_serve_grpc(monkeypatch, args: object) -> list:
    launched: list = []

    class _Stop(Exception):
        pass

    def fake_launch_engine(server_args):
        launched.append(server_args.prefill_decode_interval)
        raise _Stop

    scheduler_pb2 = SimpleNamespace(
        DESCRIPTOR=SimpleNamespace(
            services_by_name={"TokenSpeedScheduler": SimpleNamespace(full_name="test.Scheduler")}
        ),
        GenerateResponse=object,
    )
    stubs = {
        "grpc": _mod("grpc", aio=SimpleNamespace()),
        "grpc_health": _mod("grpc_health"),
        "grpc_health.v1": _mod("grpc_health.v1", health_pb2_grpc=SimpleNamespace()),
        "grpc_reflection": _mod("grpc_reflection"),
        "grpc_reflection.v1alpha": _mod("grpc_reflection.v1alpha", reflection=SimpleNamespace()),
        "smg_grpc_proto": _mod("smg_grpc_proto", tokenspeed_scheduler_pb2_grpc=SimpleNamespace()),
        "smg_grpc_proto.generated": _mod(
            "smg_grpc_proto.generated", tokenspeed_scheduler_pb2=scheduler_pb2
        ),
        "tokenspeed": _mod("tokenspeed"),
        "tokenspeed.runtime": _mod("tokenspeed.runtime"),
        "tokenspeed.runtime.utils": _mod("tokenspeed.runtime.utils"),
        "tokenspeed.runtime.utils.server_args": _mod(
            "tokenspeed.runtime.utils.server_args", ServerArgs=type(args)
        ),
        "smg_grpc_servicer.tokenspeed.health_servicer": _mod(
            "smg_grpc_servicer.tokenspeed.health_servicer", TokenSpeedHealthServicer=object
        ),
        "smg_grpc_servicer.tokenspeed.scheduler_launcher": _mod(
            "smg_grpc_servicer.tokenspeed.scheduler_launcher", launch_engine=fake_launch_engine
        ),
        "smg_grpc_servicer.tokenspeed.servicer": _mod(
            "smg_grpc_servicer.tokenspeed.servicer", TokenSpeedSchedulerServicer=object
        ),
    }
    for name, module in stubs.items():
        monkeypatch.setitem(sys.modules, name, module)

    path = Path(rust.__file__).with_name("server.py")
    spec = importlib.util.spec_from_file_location("test_tokenspeed_defaults_server", path)
    assert spec is not None and spec.loader is not None
    server_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(server_mod)
    monkeypatch.setattr(server_mod, "default_kv_events_config", lambda *_a, **_k: None)
    monkeypatch.setattr(
        server_mod,
        "EngineProcessWatch",
        lambda _cb: SimpleNamespace(
            start=Mock(), stop=Mock(), freeze=Mock(), terminate_seen=Mock()
        ),
    )

    with pytest.raises(_Stop):
        await server_mod.serve_grpc(args)
    return launched


def test_plain_tokenspeed_applies_interval_2_advertises_launches_and_logs_once(
    monkeypatch, tmp_path, caplog
):
    args = _ServerArgs()
    with caplog.at_level(logging.INFO):
        recorded = _serve_rust_recording(monkeypatch, tmp_path, args)
        # Re-running prepare on the same args is idempotent and logs no duplicate line.
        rust.TokenSpeedLauncher().prepare(args)

    assert args.prefill_decode_interval == 2
    advertised = json.loads(recorded["server_kwargs"]["server_args_json"])
    assert advertised["prefill_decode_interval"] == 2
    assert "_smg_start_defaults_decided" not in advertised
    assert "_smg_prefill_decode_interval_stated" not in advertised
    assert recorded["headless"].prefill_decode_interval == 2
    # Spawned headless children receive pickled ServerArgs with the defaulted value intact.
    assert pickle.loads(pickle.dumps(recorded["headless"])).prefill_decode_interval == 2

    lines = [r.message for r in caplog.records if "Start default:" in r.message]
    assert len(lines) == 1
    assert "--prefill-decode-interval 2" in lines[0]
    assert "--prefill-decode-interval 0" in lines[0]
    assert "SMG_TOKENSPEED_SERVICER_DEFAULTS=off" in lines[0]


@pytest.mark.parametrize(
    ("mode", "args_cls", "init_kwargs"),
    [
        ("null", _ServerArgs, {}),
        ("NULL", _ServerArgs, {}),
        (None, _ServerArgs, {}),
        ("", _ServerArgs, {}),
        (_DisaggMode.NULL, _ServerArgs, {}),
        ("null", _NullableIntervalArgs, {}),
        ("null", _ServerArgs, {"prefill_decode_interval": None}),
    ],
)
def test_plain_variants_and_none_default_get_interval_2(
    monkeypatch, mode, args_cls, init_kwargs, caplog
):
    from smg_grpc_servicer.tokenspeed import start_defaults

    args = args_cls(disaggregation_mode=mode, **init_kwargs)
    with caplog.at_level(logging.INFO):
        applied = start_defaults.apply_start_defaults(args)

    assert applied == {"prefill_decode_interval": 2}
    assert args.prefill_decode_interval == 2
    assert len([r for r in caplog.records if "Start default:" in r.message]) == 1


@pytest.mark.parametrize(
    ("argv", "raw_interval", "want"),
    [
        (["--model", "org/m"], 0, 2),
        (["--model", "org/m", "--prefill-decode-interval", "0", "--hf-token", "secret"], 0, 0),
        (["--model", "org/m", "--prefill-decode-interval=0"], 0, 0),
        (["--model", "org/m", "--prefill_decode_interval", "0"], 0, 0),
        (["--model", "org/m", "--prefill_decode_interval=0"], 0, 0),
        (["--model", "org/m", "--prefill-decode-interval", "1"], 1, 1),
        (["--model", "org/m", "--prefill-decode-interval", "4"], 4, 4),
        # Tokens after `--` are not options; unrelated prefix flags are not a match.
        (["--model", "org/m", "--", "--prefill-decode-interval", "0"], 0, 2),
        (["--model", "org/m", "--prefill-decode-interval-extra", "0"], 0, 2),
    ],
)
def test_cli_explicit_interval_never_overridden_and_secrets_not_stored(
    monkeypatch, argv, raw_interval, want
):
    args = _ServerArgs(prefill_decode_interval=raw_interval)

    async def fake_serve_rust(parsed):
        rust.TokenSpeedLauncher().prepare(parsed)
        return 0

    with pytest.raises(SystemExit) as exc:
        _run_cli(monkeypatch, argv, args, serve_rust_cb=fake_serve_rust)
    assert exc.value.code == 0
    assert args.prefill_decode_interval == want
    assert "secret" not in repr(vars(args))


@pytest.mark.parametrize(
    ("args_factory", "want"),
    [
        (lambda: _ServerArgs(prefill_decode_interval=1), 1),
        (lambda: _ServerArgs(prefill_decode_interval=4), 4),
        (lambda: _ServerArgs(prefill_decode_interval=-1), -1),
        # Explicit 0 on a dataclass whose own field default is None or non-zero.
        (lambda: _NullableIntervalArgs(prefill_decode_interval=0), 0),
        (lambda: _NonZeroDefaultIntervalArgs(prefill_decode_interval=0), 0),
        # Explicit 0 recorded in _launch_command (e.g. expanded config file).
        (
            lambda: SimpleNamespace(
                disaggregation_mode="null",
                prefill_decode_interval=0,
                _launch_command="--model org/m --prefill_decode_interval 0",
            ),
            0,
        ),
        (
            lambda: SimpleNamespace(
                disaggregation_mode="null",
                prefill_decode_interval=0,
                _launch_command=["--model", "org/m", "--prefill-decode-interval=0"],
            ),
            0,
        ),
    ],
)
def test_server_args_explicit_values_never_overridden(args_factory, want, caplog):
    from smg_grpc_servicer.tokenspeed import start_defaults

    args = args_factory()
    with caplog.at_level(logging.INFO):
        applied = start_defaults.apply_start_defaults(args)

    assert applied == {}
    assert args.prefill_decode_interval == want
    assert not any("Start default:" in r.message for r in caplog.records)


@pytest.mark.parametrize(
    "overrides",
    [
        {"disaggregation_mode": "prefill"},
        {"disaggregation_mode": "decode"},
        {"disaggregation_mode": "encode"},
        {"disaggregation_mode": "PREFILL"},
        {"disaggregation_mode": " Decode "},
        {"disaggregation_mode": _DisaggMode.PREFILL},
        {"disaggregation_mode": _DisaggMode.DECODE},
        {"disaggregation_mode": _DisaggMode.ENCODE},
        {"disaggregation_mode": "hybrid_pd"},
        {"encoder_only": True},
        {"is_embedding": True},
    ],
)
def test_disaggregated_pd_and_non_generation_modes_skip_default(overrides, caplog):
    from smg_grpc_servicer.tokenspeed import start_defaults

    args = SimpleNamespace(
        **{"disaggregation_mode": "null", "prefill_decode_interval": 0, **overrides}
    )
    with caplog.at_level(logging.INFO):
        applied = start_defaults.apply_start_defaults(args)

    assert applied == {}
    assert args.prefill_decode_interval == 0
    assert not any("Start default:" in r.message for r in caplog.records)


@pytest.mark.parametrize("role", ["prefill", "decode"])
def test_serve_rust_disaggregated_pd_does_not_inject_interval(monkeypatch, tmp_path, role, caplog):
    args = _ServerArgs(disaggregation_mode=role)
    with caplog.at_level(logging.INFO):
        recorded = _serve_rust_recording(monkeypatch, tmp_path, args)

    assert args.prefill_decode_interval == 0
    assert json.loads(recorded["server_kwargs"]["server_args_json"])["prefill_decode_interval"] == 0
    assert recorded["headless"].prefill_decode_interval == 0
    assert not any("Start default:" in r.message for r in caplog.records)


@pytest.mark.parametrize("off", ["off", "0", "engine", "false", "no", " OFF "])
def test_opt_out_env_disables_default_cleanly(monkeypatch, off, caplog):
    from smg_grpc_servicer.tokenspeed import start_defaults

    args = _ServerArgs()
    monkeypatch.setenv("SMG_TOKENSPEED_SERVICER_DEFAULTS", off)
    with caplog.at_level(logging.INFO):
        applied = start_defaults.apply_start_defaults(args)

    assert applied == {}
    assert args.prefill_decode_interval == 0
    assert not any("Start default:" in r.message for r in caplog.records)


@pytest.mark.parametrize("on", ["", "auto", "on", "1", "true", "yes", " AUTO "])
def test_opt_in_env_values_enable_default(monkeypatch, on):
    from smg_grpc_servicer.tokenspeed import start_defaults

    args = _ServerArgs()
    monkeypatch.setenv("SMG_TOKENSPEED_SERVICER_DEFAULTS", on)
    assert start_defaults.apply_start_defaults(args) == {"prefill_decode_interval": 2}
    assert args.prefill_decode_interval == 2


def test_invalid_defaults_env_exits_2_on_cli_before_launch(monkeypatch, caplog):
    args = _ServerArgs()
    monkeypatch.setenv("SMG_TOKENSPEED_SERVICER_DEFAULTS", "bogus")
    launched = []

    async def fake_serve_rust(_parsed):
        launched.append("rust")
        return 0

    async def fake_serve_grpc(_parsed):
        launched.append("python")

    with caplog.at_level(logging.ERROR), pytest.raises(SystemExit) as exc:
        _run_cli(
            monkeypatch,
            ["--model", "org/m"],
            args,
            serve_rust_cb=fake_serve_rust,
            serve_grpc_cb=fake_serve_grpc,
        )
    assert exc.value.code == 2
    assert "SMG_TOKENSPEED_SERVICER_DEFAULTS" in caplog.text
    assert not launched


@pytest.mark.parametrize("role", ["null", "decode"])
def test_invalid_defaults_env_refused_in_serve_rust_before_server_binds(
    monkeypatch, tmp_path, role
):
    created: dict = {}

    class FakeServer:
        def __init__(self, **kwargs):
            created.update(kwargs)

    monkeypatch.setitem(sys.modules, "smg", _mod("smg"))
    monkeypatch.setitem(
        sys.modules,
        "smg.servicer",
        _mod("smg.servicer", TokenSpeedGrpcServer=FakeServer, init_servicer_tracing=lambda: None),
    )
    monkeypatch.setattr(rust_lifecycle, "default_socket_dir", lambda: str(tmp_path / "sockets"))
    monkeypatch.setenv("SMG_TOKENSPEED_SERVICER_DEFAULTS", "bogus")

    with pytest.raises(
        rust_lifecycle.ServicerConfigError, match="SMG_TOKENSPEED_SERVICER_DEFAULTS"
    ):
        asyncio.run(rust.serve_rust(_ServerArgs(disaggregation_mode=role)))
    assert created == {}


def test_missing_prefill_decode_interval_degrades_gracefully(caplog):
    from smg_grpc_servicer.tokenspeed import start_defaults

    for legacy in (_LegacyServerArgs(), SimpleNamespace(model="org/m", disaggregation_mode="null")):
        with caplog.at_level(logging.INFO):
            applied = start_defaults.apply_start_defaults(legacy)
        assert applied == {}
        assert not hasattr(legacy, "prefill_decode_interval")
    assert not any(r.levelno >= logging.WARNING for r in caplog.records)
    assert not any("Start default:" in r.message for r in caplog.records)


def test_frozen_server_args_and_bool_interval_degrade_without_error(caplog):
    from smg_grpc_servicer.tokenspeed import start_defaults

    frozen = _FrozenServerArgs()
    with caplog.at_level(logging.WARNING):
        assert start_defaults.apply_start_defaults(frozen) == {}
    assert frozen.prefill_decode_interval == 0
    warnings = [r.message for r in caplog.records if r.levelno == logging.WARNING]
    assert any("--prefill-decode-interval 2" in w and "keeping 0" in w for w in warnings)

    caplog.clear()
    bool_args = SimpleNamespace(disaggregation_mode="null", prefill_decode_interval=False)
    with caplog.at_level(logging.INFO):
        assert start_defaults.apply_start_defaults(bool_args) == {}
    assert bool_args.prefill_decode_interval is False
    assert not any("Start default:" in r.message for r in caplog.records)


@pytest.mark.parametrize(
    ("mode", "env_val", "argv", "want"),
    [
        ("null", None, ["--servicer-impl", "python", "--model", "org/m"], 2),
        (
            "null",
            None,
            ["--servicer-impl", "python", "--model", "org/m", "--prefill-decode-interval", "0"],
            0,
        ),
        ("decode", None, ["--servicer-impl", "python", "--model", "org/m"], 0),
        ("null", "off", ["--servicer-impl", "python", "--model", "org/m"], 0),
    ],
)
def test_python_servicer_parity(monkeypatch, mode, env_val, argv, want):
    args = _ServerArgs(disaggregation_mode=mode)
    if env_val is not None:
        monkeypatch.setenv("SMG_TOKENSPEED_SERVICER_DEFAULTS", env_val)

    seen: list = []

    async def fake_serve_grpc(parsed):
        seen.extend(await _run_python_serve_grpc(monkeypatch, parsed))

    _run_cli(
        monkeypatch,
        argv,
        args,
        serve_rust_cb=lambda _a: asyncio.sleep(0),
        serve_grpc_cb=fake_serve_grpc,
    )
    assert seen == [want]
    assert args.prefill_decode_interval == want


def test_python_servicer_refuses_invalid_defaults_env_with_exit_2(monkeypatch, caplog):
    args = _ServerArgs()
    monkeypatch.setenv("SMG_TOKENSPEED_SERVICER_DEFAULTS", "bogus")
    with caplog.at_level(logging.ERROR), pytest.raises(SystemExit) as exc:
        asyncio.run(_run_python_serve_grpc(monkeypatch, args))
    assert exc.value.code == 2
    assert "SMG_TOKENSPEED_SERVICER_DEFAULTS" in caplog.text
