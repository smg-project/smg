"""Tests for TokenSpeed servicer start defaults (``SMG_TOKENSPEED_SERVICER_DEFAULTS``)."""

from __future__ import annotations

import _thread
import asyncio
import dataclasses
import enum
import gc
import importlib.util
import inspect
import json
import logging
import pickle
import signal
import sys
import threading
import time
import weakref
from contextlib import suppress
from pathlib import Path
from types import MethodType, ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest
from smg_grpc_servicer import rust_lifecycle
from smg_grpc_servicer.tokenspeed import rust


@pytest.fixture(autouse=True)
def _pin_gpu_capability(monkeypatch, request):
    """Pin GPU capability and scheduler compatibility so tests do not depend on host installs."""
    from smg_grpc_servicer.tokenspeed import start_defaults

    if "detect_compute_capability" not in request.node.name:
        monkeypatch.setattr(
            start_defaults, "detect_compute_capability", lambda: None, raising=False
        )

    class _CompatibleSchedulerConfig:
        prefill_decode_interval = 0
        max_consecutive_prefill_rounds = 0
        prefill_interval_min_decoding = 0

    pkg = _mod("tokenspeed_engine")
    pkg.__path__ = []
    sched = _mod("tokenspeed_engine.scheduler", SchedulerConfig=_CompatibleSchedulerConfig)
    monkeypatch.setitem(sys.modules, "tokenspeed_engine", pkg)
    monkeypatch.setitem(sys.modules, "tokenspeed_engine.scheduler", sched)


_DEFAULT_APPLIED = {
    "prefill_decode_interval": 2,
    "max_consecutive_prefill_rounds": 4,
    "prefill_interval_min_decoding": 48,
}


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
    nnodes: int | None = 1
    node_rank: int = 0
    prefill_attempt_interval: int | None = None
    prefill_any_attempt_interval: int | None = None
    prefill_single_round: bool = False
    prefill_decode_interval: object = 0
    prefill_decode_min_interval: object = 0
    max_consecutive_prefill_rounds: object = 0
    prefill_interval_min_decoding: object = 0


@dataclasses.dataclass
class _OlderIntervalServerArgs:
    """Stand-in for an older TokenSpeed ``ServerArgs`` lacking ``prefill_interval_min_decoding``."""

    model: str = "org/m"
    host: str = "127.0.0.1"
    port: int = 50051
    disaggregation_mode: str = "null"
    prefill_decode_interval: object = 0


@dataclasses.dataclass(slots=True)
class _SlottedServerArgs:
    """Stand-in for a mutable slotted ``ServerArgs`` refusing private attributes."""

    model: str = "org/m"
    disaggregation_mode: str = "null"
    prefill_decode_interval: int = 0


@dataclasses.dataclass(slots=True)
class _SlottedValidatingArgs:
    """Stand-in for a slotted ``ServerArgs`` carrying a custom ``validate_prefill_delay``."""

    disaggregation_mode: str = "null"
    prefill_decode_interval: object = 0
    validate_prefill_delay: object = None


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
    from smg_grpc_servicer.tokenspeed import start_defaults

    args = _ServerArgs()
    start_defaults.remember_cli_argv(args, ["--model", "org/m"])
    with caplog.at_level(logging.INFO):
        recorded = _serve_rust_recording(monkeypatch, tmp_path, args)
        # Re-running prepare on the same args is idempotent and logs no duplicate line.
        rust.TokenSpeedLauncher().prepare(args)

    assert args.prefill_decode_interval == 2
    assert args.max_consecutive_prefill_rounds == 4
    assert args.prefill_interval_min_decoding == 48
    advertised = json.loads(recorded["server_kwargs"]["server_args_json"])
    assert advertised["prefill_decode_interval"] == 2
    assert advertised["max_consecutive_prefill_rounds"] == 4
    assert advertised["prefill_interval_min_decoding"] == 48
    assert "_smg_start_defaults_decided" not in advertised
    assert "_smg_prefill_decode_interval_stated" not in advertised
    assert recorded["headless"].prefill_decode_interval == 2
    assert recorded["headless"].max_consecutive_prefill_rounds == 4
    assert recorded["headless"].prefill_interval_min_decoding == 48
    # Spawned headless children receive pickled ServerArgs with the defaulted value intact.
    unpickled = pickle.loads(pickle.dumps(recorded["headless"]))
    assert unpickled.prefill_decode_interval == 2
    assert unpickled.max_consecutive_prefill_rounds == 4
    assert unpickled.prefill_interval_min_decoding == 48

    lines = [r.message for r in caplog.records if "Start default:" in r.message]
    assert len(lines) == 1
    assert "--prefill-decode-interval 2" in lines[0]
    assert "--prefill-decode-interval 0" in lines[0]
    assert "--max-consecutive-prefill-rounds 4" in lines[0]
    assert "--prefill-interval-min-decoding 48" in lines[0]
    assert "SMG_TOKENSPEED_SERVICER_DEFAULTS=off" in lines[0]


@pytest.mark.parametrize(
    ("mode", "args_cls", "init_kwargs", "cli_argv", "want_applied"),
    [
        ("null", _ServerArgs, {}, ["--model", "org/m"], _DEFAULT_APPLIED),
        ("NULL", _ServerArgs, {}, ["--model", "org/m"], _DEFAULT_APPLIED),
        (None, _ServerArgs, {}, ["--model", "org/m"], _DEFAULT_APPLIED),
        ("", _ServerArgs, {}, ["--model", "org/m"], _DEFAULT_APPLIED),
        (_DisaggMode.NULL, _ServerArgs, {}, ["--model", "org/m"], _DEFAULT_APPLIED),
        ("null", _NullableIntervalArgs, {}, ["--model", "org/m"], _DEFAULT_APPLIED),
        ("null", _NullableIntervalArgs, {}, None, {"prefill_decode_interval": 2}),
        (
            "null",
            _ServerArgs,
            {"prefill_decode_interval": None},
            None,
            {"prefill_decode_interval": 2},
        ),
    ],
)
def test_plain_variants_and_none_default_get_interval_2(
    mode, args_cls, init_kwargs, cli_argv, want_applied, caplog
):
    from smg_grpc_servicer.tokenspeed import start_defaults

    args = args_cls(disaggregation_mode=mode, **init_kwargs)
    if cli_argv is not None:
        start_defaults.remember_cli_argv(args, cli_argv)
    with caplog.at_level(logging.INFO):
        applied = start_defaults.apply_start_defaults(args)

    assert applied == want_applied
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


def test_direct_serve_rust_and_apply_preserve_zero_without_cli_omission_proof(
    monkeypatch, tmp_path, caplog
):
    from smg_grpc_servicer.tokenspeed import start_defaults

    args = _ServerArgs(prefill_decode_interval=0)
    with caplog.at_level(logging.INFO):
        recorded = _serve_rust_recording(monkeypatch, tmp_path, args)

    assert args.prefill_decode_interval == 0
    assert json.loads(recorded["server_kwargs"]["server_args_json"])["prefill_decode_interval"] == 0
    assert recorded["headless"].prefill_decode_interval == 0
    assert not any("Start default:" in r.message for r in caplog.records)

    py_args = _ServerArgs(prefill_decode_interval=0)
    assert asyncio.run(_run_python_serve_grpc(monkeypatch, py_args)) == [0]
    assert py_args.prefill_decode_interval == 0

    direct = _ServerArgs(prefill_decode_interval=0)
    assert start_defaults.apply_start_defaults(direct) == {}
    assert direct.prefill_decode_interval == 0


@pytest.mark.parametrize(
    ("argv", "want"),
    [
        (["--model", "org/m", "--prefill-decode-interval", "0"], 0),
        (["--model", "org/m", "--prefill-decode-interval=0"], 0),
        (["--model", "org/m"], 2),
    ],
)
def test_slotted_dataclass_cli_provenance_preserves_explicit_zero_and_defaults_omitted(
    monkeypatch, argv, want
):
    from smg_grpc_servicer.tokenspeed import start_defaults

    args = _SlottedServerArgs(prefill_decode_interval=0)

    async def fake_serve_rust(parsed):
        rust.TokenSpeedLauncher().prepare(parsed)
        return 0

    with pytest.raises(SystemExit) as exc:
        _run_cli(monkeypatch, argv, args, serve_rust_cb=fake_serve_rust)
    assert exc.value.code == 0
    assert args.prefill_decode_interval == want
    assert start_defaults._LAUNCH_STATE.get() == ()

    direct = _SlottedServerArgs(prefill_decode_interval=0)
    assert start_defaults.apply_start_defaults(direct) == {}
    assert direct.prefill_decode_interval == 0


@pytest.mark.parametrize(
    ("args_factory", "want"),
    [
        (lambda: _ServerArgs(prefill_decode_interval=1), 1),
        (lambda: _ServerArgs(prefill_decode_interval=4), 4),
        (lambda: _ServerArgs(prefill_decode_interval=-1), -1),
        # Explicit 0 on a dataclass whose own field default is None or non-zero.
        (lambda: _NullableIntervalArgs(prefill_decode_interval=0), 0),
        (lambda: _NonZeroDefaultIntervalArgs(prefill_decode_interval=0), 0),
    ],
)
def test_server_args_explicit_values_never_overridden(args_factory, want, caplog):
    from smg_grpc_servicer.tokenspeed import start_defaults

    args = args_factory()
    start_defaults.remember_cli_argv(args, ["--model", "org/m"])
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
    with start_defaults.launch_context(args, ["--model", "org/m"]), caplog.at_level(logging.INFO):
        applied = start_defaults.apply_start_defaults(args)

    assert applied == {}
    assert args.prefill_decode_interval == 0
    assert not any("Start default:" in r.message for r in caplog.records)


@pytest.mark.parametrize(
    "overrides",
    [
        {"prefill_attempt_interval": 4, "prefill_any_attempt_interval": 8},
        {"prefill_attempt_interval": 4},
        {"prefill_any_attempt_interval": 8},
        {"prefill_single_round": True},
    ],
)
def test_prefill_delay_gate_skips_default(overrides, caplog):
    from smg_grpc_servicer.tokenspeed import start_defaults

    args = _ServerArgs(**overrides)
    start_defaults.remember_cli_argv(args, ["--model", "org/m"])
    with caplog.at_level(logging.INFO):
        applied = start_defaults.apply_start_defaults(args)

    assert applied == {}
    assert args.prefill_decode_interval == 0
    assert not any("Start default:" in r.message for r in caplog.records)


@pytest.mark.parametrize("initial", [0, None])
def test_validate_prefill_delay_rejection_rolls_back_default(initial, caplog):
    from smg_grpc_servicer.tokenspeed import start_defaults

    @dataclasses.dataclass
    class _ValidatingArgs(_ServerArgs):
        calls: int = 0

        def validate_prefill_delay(self) -> None:
            self.calls += 1
            if self.prefill_decode_interval:
                raise ValueError("--prefill-decode-interval cannot be combined with gate")

    args = _ValidatingArgs(prefill_decode_interval=initial)
    start_defaults.remember_cli_argv(args, ["--model", "org/m"])
    with caplog.at_level(logging.INFO):
        applied = start_defaults.apply_start_defaults(args)
        # Explicitly handled ValueError marks the decision complete; retry does not revalidate.
        retry = start_defaults.apply_start_defaults(args)

    assert applied == {}
    assert retry == {}
    assert args.calls == 1
    assert args.prefill_decode_interval == initial
    assert args.max_consecutive_prefill_rounds == 0
    assert args.prefill_interval_min_decoding == 0
    assert not any("Start default:" in r.message for r in caplog.records)
    assert (
        len(
            [
                r
                for r in caplog.records
                if "Skipping start default --prefill-decode-interval 2" in r.message
            ]
        )
        == 1
    )


@pytest.mark.parametrize("initial", [0, None])
def test_validate_prefill_delay_runtime_error_restores_and_retries(initial, caplog):
    from smg_grpc_servicer.tokenspeed import start_defaults

    @dataclasses.dataclass
    class _FlakyValidatingArgs(_ServerArgs):
        failures_left: int = 2
        calls: int = 0

        def validate_prefill_delay(self) -> None:
            self.calls += 1
            if self.failures_left > 0:
                self.failures_left -= 1
                raise RuntimeError("transient validation error")

    args = _FlakyValidatingArgs(prefill_decode_interval=initial)
    start_defaults.remember_cli_argv(args, ["--model", "org/m"])
    with caplog.at_level(logging.INFO):
        with pytest.raises(RuntimeError, match="transient validation error"):
            start_defaults.apply_start_defaults(args)
        assert args.prefill_decode_interval == initial
        assert args.max_consecutive_prefill_rounds == 0
        assert args.prefill_interval_min_decoding == 0
        assert args.calls == 1

        # Second call must retry and revalidate rather than returning with an unvalidated value.
        with pytest.raises(RuntimeError, match="transient validation error"):
            start_defaults.apply_start_defaults(args)
        assert args.prefill_decode_interval == initial
        assert args.max_consecutive_prefill_rounds == 0
        assert args.prefill_interval_min_decoding == 0
        assert args.calls == 2
        assert not any("Start default:" in r.message for r in caplog.records)

        # Once validation succeeds, the default applies and subsequent calls become idempotent.
        assert start_defaults.apply_start_defaults(args) == _DEFAULT_APPLIED
        assert args.prefill_decode_interval == 2
        assert args.max_consecutive_prefill_rounds == 4
        assert args.prefill_interval_min_decoding == 48
        assert args.calls == 3
        assert start_defaults.apply_start_defaults(args) == {}
        assert args.calls == 3


def test_non_weakref_idempotency_survives_many_intervening_preparations(monkeypatch):
    from smg_grpc_servicer.tokenspeed import start_defaults

    monkeypatch.setattr(start_defaults, "_WEAK_STATE", {})

    state = start_defaults.StartDefaultsState()
    args = SimpleNamespace(disaggregation_mode="null", prefill_decode_interval=None)
    assert (
        start_defaults.apply_start_defaults(
            args, environ={start_defaults.START_DEFAULTS_ENV: "off"}, state=state
        )
        == {}
    )
    assert args.prefill_decode_interval is None

    # 70 intervening preparations sharing state neither evict earlier entries nor leak globally.
    for _ in range(70):
        assert start_defaults.apply_start_defaults(
            SimpleNamespace(disaggregation_mode="null", prefill_decode_interval=None),
            state=state,
        ) == {"prefill_decode_interval": 2}

    assert (
        start_defaults.apply_start_defaults(
            args, environ={start_defaults.START_DEFAULTS_ENV: "auto"}, state=state
        )
        == {}
    )
    assert args.prefill_decode_interval is None
    assert set(vars(args)) == {"disaggregation_mode", "prefill_decode_interval"}
    assert start_defaults._LAUNCH_STATE.get() == ()

    # 70 simultaneously live SimpleNamespace objects in the same state keep the decision intact.
    live_others = [
        SimpleNamespace(disaggregation_mode="null", prefill_decode_interval=None) for _ in range(70)
    ]
    for other in live_others:
        assert start_defaults.apply_start_defaults(other, state=state) == {
            "prefill_decode_interval": 2
        }
    assert (
        start_defaults.apply_start_defaults(
            args, environ={start_defaults.START_DEFAULTS_ENV: "auto"}, state=state
        )
        == {}
    )
    assert args.prefill_decode_interval is None
    live_others.clear()

    # Unscoped CLI provenance and slotted idempotency survive 70 intervening preparations.
    remembered = SimpleNamespace(disaggregation_mode="null", prefill_decode_interval=0)
    slotted = _SlottedServerArgs(prefill_decode_interval=0)
    start_defaults.remember_cli_argv(remembered, ["--model", "org/m"], state=state)
    start_defaults.remember_cli_argv(slotted, ["--model", "org/m"], state=state)
    assert (
        start_defaults.apply_start_defaults(
            slotted, environ={start_defaults.START_DEFAULTS_ENV: "off"}, state=state
        )
        == {}
    )
    for _ in range(70):
        other_slot = _SlottedServerArgs(prefill_decode_interval=0)
        with start_defaults.launch_context(other_slot, ["--model", "org/m"], state=state):
            assert start_defaults.apply_start_defaults(other_slot, state=state) == {
                "prefill_decode_interval": 2
            }
    assert len(state._entries) == 213
    assert start_defaults.apply_start_defaults(remembered, state=state) == {
        "prefill_decode_interval": 2
    }
    assert remembered.prefill_decode_interval == 2
    # Re-record omitted CLI flag before retrying so losing the cached decision would apply 2.
    start_defaults.remember_cli_argv(slotted, ["--model", "org/m"], state=state)
    assert (
        start_defaults.apply_start_defaults(
            slotted, environ={start_defaults.START_DEFAULTS_ENV: "auto"}, state=state
        )
        == {}
    )
    assert slotted.prefill_decode_interval == 0
    # Caller-owned state also bridges separate launch_context scopes for programmatic retries.
    with start_defaults.launch_context(slotted, ["--model", "org/m"], state=state):
        assert (
            start_defaults.apply_start_defaults(
                slotted, environ={start_defaults.START_DEFAULTS_ENV: "auto"}
            )
            == {}
        )
    assert slotted.prefill_decode_interval == 0
    assert start_defaults._LAUNCH_STATE.get() == ()
    assert start_defaults._WEAK_STATE == {}


def test_direct_launcher_prepare_retry_preserves_non_weakref_decision(monkeypatch):
    from smg_grpc_servicer.tokenspeed import start_defaults

    monkeypatch.setattr(start_defaults, "_WEAK_STATE", {})

    launcher = rust.TokenSpeedLauncher()
    args = SimpleNamespace(disaggregation_mode="null", prefill_decode_interval=None)
    monkeypatch.setenv(start_defaults.START_DEFAULTS_ENV, "off")
    launcher.prepare(args)
    assert args.prefill_decode_interval is None

    monkeypatch.setenv(start_defaults.START_DEFAULTS_ENV, "auto")
    launcher.prepare(args)
    assert args.prefill_decode_interval is None
    assert start_defaults._LAUNCH_STATE.get() == ()


@pytest.mark.parametrize(
    "args_factory",
    [
        lambda: _ServerArgs(prefill_decode_interval=0),
        lambda: SimpleNamespace(disaggregation_mode="null", prefill_decode_interval=0),
        lambda: _SlottedServerArgs(prefill_decode_interval=0),
    ],
)
def test_nested_launch_context_preserves_outer_provenance_and_shares_decision(
    monkeypatch, args_factory
):
    from smg_grpc_servicer.tokenspeed import start_defaults

    monkeypatch.setattr(start_defaults, "_WEAK_STATE", {})

    # Inner empty argv must not erase outer explicit --prefill-decode-interval=0.
    args = args_factory()
    with start_defaults.launch_context(args, ["--prefill-decode-interval=0"]):
        with start_defaults.launch_context(args, []):
            pass
        assert start_defaults.apply_start_defaults(args) == {}
    assert args.prefill_decode_interval == 0
    assert start_defaults._LAUNCH_STATE.get() == ()

    # Inner explicit 0 must not erase outer omission provenance.
    omitted = args_factory()
    want_applied = (
        _DEFAULT_APPLIED
        if hasattr(omitted, "prefill_interval_min_decoding")
        else {"prefill_decode_interval": 2}
    )
    with start_defaults.launch_context(omitted, ["--model", "org/m"]):
        with start_defaults.launch_context(omitted, ["--prefill-decode-interval=0"]):
            pass
        assert start_defaults.apply_start_defaults(omitted) == want_applied
    assert omitted.prefill_decode_interval == 2

    # Inner argv must not leak omission provenance back to an outer argv=None context.
    no_argv = args_factory()
    with start_defaults.launch_context(no_argv):
        with start_defaults.launch_context(no_argv, ["--model", "org/m"]):
            pass
        assert start_defaults.apply_start_defaults(no_argv) == {}
    assert no_argv.prefill_decode_interval == 0

    # Exception exiting inner context still restores outer provenance.
    errored = args_factory()
    with start_defaults.launch_context(errored, ["--prefill-decode-interval=0"]):
        with pytest.raises(RuntimeError, match="inner failure"):
            with start_defaults.launch_context(errored, []):
                raise RuntimeError("inner failure")
        assert start_defaults.apply_start_defaults(errored) == {}
    assert errored.prefill_decode_interval == 0

    # Completed decision made inside inner context remains shared with outer context.
    shared = args_factory()
    with start_defaults.launch_context(shared, ["--model", "org/m"]):
        with start_defaults.launch_context(shared, ["--model", "org/m"]):
            assert (
                start_defaults.apply_start_defaults(
                    shared, environ={start_defaults.START_DEFAULTS_ENV: "off"}
                )
                == {}
            )
        assert (
            start_defaults.apply_start_defaults(
                shared, environ={start_defaults.START_DEFAULTS_ENV: "auto"}
            )
            == {}
        )
    assert shared.prefill_decode_interval == 0

    # Pre-recorded provenance in caller-owned or weak state survives a nested launch_context.
    pre_state = start_defaults.StartDefaultsState()
    pre = args_factory()
    start_defaults.remember_cli_argv(pre, ["--prefill-decode-interval=0"], state=pre_state)
    with start_defaults.launch_context(pre, [], state=pre_state):
        pass
    assert start_defaults.apply_start_defaults(pre, state=pre_state) == {}
    assert pre.prefill_decode_interval == 0
    assert start_defaults._LAUNCH_STATE.get() == ()


@pytest.mark.parametrize(
    ("args_factory", "validating_factory"),
    [
        (
            lambda interval: SimpleNamespace(
                disaggregation_mode="null", prefill_decode_interval=interval
            ),
            lambda interval, validator: SimpleNamespace(
                disaggregation_mode="null",
                prefill_decode_interval=interval,
                validate_prefill_delay=validator,
            ),
        ),
        (
            lambda interval: _SlottedServerArgs(prefill_decode_interval=interval),
            lambda interval, validator: _SlottedValidatingArgs(
                prefill_decode_interval=interval, validate_prefill_delay=validator
            ),
        ),
    ],
)
def test_launch_context_shares_decisions_with_supplied_state_and_scopes_provenance(
    monkeypatch, args_factory, validating_factory
):
    from smg_grpc_servicer.tokenspeed import start_defaults

    monkeypatch.setattr(start_defaults, "_WEAK_STATE", {})

    # Decision made inside launch_context(args) reaches explicitly supplied state outside it.
    state = start_defaults.StartDefaultsState()
    scoped_first = args_factory(None)
    with start_defaults.launch_context(scoped_first):
        assert (
            start_defaults.apply_start_defaults(
                scoped_first, environ={start_defaults.START_DEFAULTS_ENV: "off"}, state=state
            )
            == {}
        )
    assert (
        start_defaults.apply_start_defaults(
            scoped_first, environ={start_defaults.START_DEFAULTS_ENV: "auto"}, state=state
        )
        == {}
    )
    assert scoped_first.prefill_decode_interval is None

    # Decision recorded in state outside launch_context is respected inside an active context.
    unscoped_first = args_factory(None)
    assert (
        start_defaults.apply_start_defaults(
            unscoped_first, environ={start_defaults.START_DEFAULTS_ENV: "off"}, state=state
        )
        == {}
    )
    with start_defaults.launch_context(unscoped_first, ["--model", "org/m"]):
        assert (
            start_defaults.apply_start_defaults(
                unscoped_first, environ={start_defaults.START_DEFAULTS_ENV: "auto"}, state=state
            )
            == {}
        )
        assert (
            start_defaults.apply_start_defaults(
                unscoped_first, environ={start_defaults.START_DEFAULTS_ENV: "auto"}
            )
            == {}
        )
    assert unscoped_first.prefill_decode_interval is None

    # CLI omission provenance stays scoped to launch_context and never leaks into supplied state.
    scoped_only = args_factory(0)
    with start_defaults.launch_context(scoped_only, ["--model", "org/m"], state=state):
        pass
    assert start_defaults.apply_start_defaults(scoped_only, state=state) == {}
    assert scoped_only.prefill_decode_interval == 0

    pre_explicit = args_factory(0)
    start_defaults.remember_cli_argv(pre_explicit, ["--prefill-decode-interval=0"], state=state)
    with start_defaults.launch_context(pre_explicit, ["--model", "org/m"]):
        pass
    assert start_defaults.apply_start_defaults(pre_explicit, state=state) == {}
    assert pre_explicit.prefill_decode_interval == 0

    # Validation failure inside launch_context leaves supplied state unscoped and undecided.
    def always_fail() -> None:
        raise RuntimeError("boom")

    failing = validating_factory(0, always_fail)
    with (
        start_defaults.launch_context(failing, ["--model", "org/m"]),
        pytest.raises(RuntimeError, match="boom"),
    ):
        start_defaults.apply_start_defaults(failing, state=state)
    assert failing.prefill_decode_interval == 0
    assert start_defaults.apply_start_defaults(failing, state=state) == {}
    assert failing.prefill_decode_interval == 0

    calls = 0

    def fail_once() -> None:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise RuntimeError("boom")

    retried = validating_factory(None, fail_once)
    with (
        start_defaults.launch_context(retried, ["--model", "org/m"]),
        pytest.raises(RuntimeError, match="boom"),
    ):
        start_defaults.apply_start_defaults(retried, state=state)
    assert retried.prefill_decode_interval is None
    assert start_defaults.apply_start_defaults(retried, state=state) == {
        "prefill_decode_interval": 2
    }
    assert retried.prefill_decode_interval == 2
    assert calls == 2

    # Weakrefable args never populate StartDefaultsState.
    weak_state = start_defaults.StartDefaultsState()
    weak_args = _ServerArgs(prefill_decode_interval=0)
    with start_defaults.launch_context(weak_args, ["--model", "org/m"], state=weak_state):
        assert start_defaults.apply_start_defaults(weak_args, state=weak_state) == _DEFAULT_APPLIED
    assert weak_state._entries == {}
    assert start_defaults._LAUNCH_STATE.get() == ()


@pytest.mark.parametrize(
    "args_factory",
    [
        lambda: _ServerArgs(prefill_decode_interval=0),
        lambda: SimpleNamespace(disaggregation_mode="null", prefill_decode_interval=0),
        lambda: _SlottedServerArgs(prefill_decode_interval=0),
    ],
)
def test_remember_cli_argv_inside_launch_context_targets_active_frame(monkeypatch, args_factory):
    from smg_grpc_servicer.tokenspeed import start_defaults

    monkeypatch.setattr(start_defaults, "_WEAK_STATE", {})

    state = start_defaults.StartDefaultsState()
    preserved = args_factory()
    start_defaults.remember_cli_argv(preserved, ["--prefill-decode-interval=0"], state=state)
    with start_defaults.launch_context(preserved, state=state):
        start_defaults.remember_cli_argv(preserved, [], state=state)
    assert start_defaults.apply_start_defaults(preserved, state=state) == {}
    assert preserved.prefill_decode_interval == 0

    applied_inside = args_factory()
    want_applied = (
        _DEFAULT_APPLIED
        if hasattr(applied_inside, "prefill_interval_min_decoding")
        else {"prefill_decode_interval": 2}
    )
    start_defaults.remember_cli_argv(applied_inside, ["--prefill-decode-interval=0"], state=state)
    with start_defaults.launch_context(applied_inside, state=state):
        start_defaults.remember_cli_argv(applied_inside, [], state=state)
        assert start_defaults.apply_start_defaults(applied_inside, state=state) == want_applied
    assert applied_inside.prefill_decode_interval == 2

    nested = args_factory()
    with start_defaults.launch_context(nested, ["--prefill-decode-interval=0"], state=state):
        with start_defaults.launch_context(nested, state=state):
            start_defaults.remember_cli_argv(nested, [], state=state)
        assert start_defaults.apply_start_defaults(nested, state=state) == {}
    assert nested.prefill_decode_interval == 0

    fresh_state = start_defaults.StartDefaultsState()
    unpinned = args_factory()
    with start_defaults.launch_context(unpinned):
        start_defaults.remember_cli_argv(unpinned, [], state=fresh_state)
    assert fresh_state._entries == {}
    assert start_defaults.apply_start_defaults(unpinned, state=fresh_state) == {}
    assert unpinned.prefill_decode_interval == 0


@pytest.mark.parametrize(
    "mode",
    [
        "weakref",
        "state",
        "launch_context_state",
        "unscoped_to_state",
        "slotted_launch_context_state",
    ],
)
def test_reentrant_validator_does_not_suppress_retry_after_failure(monkeypatch, mode):
    from smg_grpc_servicer.tokenspeed import start_defaults

    monkeypatch.setattr(start_defaults, "_WEAK_STATE", {})

    calls = 0
    reentrant_results: list[dict[str, object]] = []
    other = SimpleNamespace(disaggregation_mode="null", prefill_decode_interval=None)
    state = None if mode == "weakref" else start_defaults.StartDefaultsState()

    def validate() -> None:
        nonlocal calls
        calls += 1
        if calls == 1:
            reentrant_results.append(start_defaults.apply_start_defaults(args, state=state))
            assert start_defaults.apply_start_defaults(other, state=state) == {
                "prefill_decode_interval": 2
            }
            raise RuntimeError("transient validation error")

    if mode == "weakref":

        @dataclasses.dataclass
        class _ReentrantArgs(_NullableIntervalArgs):
            def validate_prefill_delay(self) -> None:
                validate()

        args: object = _ReentrantArgs(prefill_decode_interval=None)
    elif mode == "slotted_launch_context_state":
        args = _SlottedValidatingArgs(prefill_decode_interval=None, validate_prefill_delay=validate)
    else:
        args = SimpleNamespace(
            disaggregation_mode="null",
            prefill_decode_interval=None,
            validate_prefill_delay=validate,
        )

    with pytest.raises(RuntimeError, match="transient validation error"):
        if mode == "launch_context_state":
            with start_defaults.launch_context(args):
                start_defaults.apply_start_defaults(args)
        elif mode == "slotted_launch_context_state":
            with start_defaults.launch_context(args, state=state):
                start_defaults.apply_start_defaults(args, state=state)
        elif mode == "unscoped_to_state":
            start_defaults.apply_start_defaults(args)
        else:
            start_defaults.apply_start_defaults(args, state=state)

    assert args.prefill_decode_interval is None
    assert reentrant_results == [{}]
    assert start_defaults.apply_start_defaults(args, state=state) == {"prefill_decode_interval": 2}
    assert args.prefill_decode_interval == 2
    assert calls == 2
    assert start_defaults.apply_start_defaults(args, state=state) == {}
    assert calls == 2
    assert start_defaults._ACTIVE.pending == {}


@pytest.mark.parametrize("shape", ["namespace", "slotted", "weakref"])
@pytest.mark.parametrize("reenter_via", ["state", "launch_context_state"])
@pytest.mark.parametrize("outcome", ["value_error", "success", "runtime_error"])
def test_reentrant_state_shares_completed_decisions_but_not_propagated_errors(
    monkeypatch, shape, reenter_via, outcome
):
    from smg_grpc_servicer.tokenspeed import start_defaults

    monkeypatch.setattr(start_defaults, "_WEAK_STATE", {})

    calls = 0
    reentrant_results: list[dict[str, object]] = []
    reentrant_state = start_defaults.StartDefaultsState()

    def validate() -> None:
        nonlocal calls
        calls += 1
        if calls == 1:
            if reenter_via == "state":
                reentrant_results.append(
                    start_defaults.apply_start_defaults(args, state=reentrant_state)
                )
            else:
                with start_defaults.launch_context(args, state=reentrant_state):
                    reentrant_results.append(start_defaults.apply_start_defaults(args))
            if outcome == "value_error":
                raise ValueError("rejected once")
            if outcome == "runtime_error":
                raise RuntimeError("transient validation error")

    if shape == "weakref":

        @dataclasses.dataclass
        class _ReentrantArgs(_NullableIntervalArgs):
            def validate_prefill_delay(self) -> None:
                validate()

        args: object = _ReentrantArgs(prefill_decode_interval=None)
    elif shape == "slotted":
        args = _SlottedValidatingArgs(prefill_decode_interval=None, validate_prefill_delay=validate)
    else:
        args = SimpleNamespace(
            disaggregation_mode="null",
            prefill_decode_interval=None,
            validate_prefill_delay=validate,
        )

    if outcome == "runtime_error":
        with (
            start_defaults.launch_context(args),
            pytest.raises(RuntimeError, match="transient validation error"),
        ):
            start_defaults.apply_start_defaults(args)
        assert args.prefill_decode_interval is None
        assert reentrant_results == [{}]
        if reenter_via == "state" or shape == "weakref":
            assert reentrant_state._entries == {}
        assert start_defaults.apply_start_defaults(args, state=reentrant_state) == {
            "prefill_decode_interval": 2
        }
        assert args.prefill_decode_interval == 2
        assert calls == 2
    elif outcome == "value_error":
        with start_defaults.launch_context(args):
            assert start_defaults.apply_start_defaults(args) == {}
        assert args.prefill_decode_interval is None
        assert reentrant_results == [{}]
        assert start_defaults.apply_start_defaults(args, state=reentrant_state) == {}
        assert args.prefill_decode_interval is None
        assert calls == 1
    else:
        with start_defaults.launch_context(args):
            assert start_defaults.apply_start_defaults(args) == {"prefill_decode_interval": 2}
        assert args.prefill_decode_interval == 2
        assert reentrant_results == [{}]
        args.prefill_decode_interval = None
        assert start_defaults.apply_start_defaults(args, state=reentrant_state) == {}
        assert args.prefill_decode_interval is None
        assert calls == 1

    if shape == "weakref":
        assert reentrant_state._entries == {}


@pytest.mark.parametrize("mode", ["weakref", "state", "cross_scope", "disjoint_scopes"])
def test_concurrent_apply_serializes_per_argument_through_validation_rollback(monkeypatch, mode):
    from smg_grpc_servicer.tokenspeed import start_defaults

    monkeypatch.setattr(start_defaults, "_WEAK_STATE", {})

    entered = threading.Event()
    release = threading.Event()
    calls = 0

    def validate() -> None:
        nonlocal calls
        calls += 1
        if calls == 1:
            assert start_defaults.apply_start_defaults(args, state=state) == {}
            entered.set()
            assert release.wait(timeout=5.0)
            raise RuntimeError("transient validation error")

    if mode == "weakref":

        @dataclasses.dataclass
        class _ConcurrentArgs(_NullableIntervalArgs):
            def validate_prefill_delay(self) -> None:
                validate()

        args: object = _ConcurrentArgs(prefill_decode_interval=None)
        state = None
    else:
        args = SimpleNamespace(
            disaggregation_mode="null",
            prefill_decode_interval=None,
            validate_prefill_delay=validate,
        )
        state = start_defaults.StartDefaultsState()

    other = SimpleNamespace(disaggregation_mode="null", prefill_decode_interval=None)
    first_error: list[BaseException] = []
    second_result: list[dict[str, object]] = []
    second_started = threading.Event()
    second_done = threading.Event()

    def run_first() -> None:
        try:
            if mode == "cross_scope":
                with start_defaults.launch_context(args):
                    start_defaults.apply_start_defaults(args, state=state)
            elif mode == "disjoint_scopes":
                with start_defaults.launch_context(args):
                    start_defaults.apply_start_defaults(args)
            else:
                start_defaults.apply_start_defaults(args, state=state)
        except BaseException as exc:  # noqa: BLE001
            first_error.append(exc)

    def run_second() -> None:
        second_started.set()
        second_result.append(start_defaults.apply_start_defaults(args, state=state))
        second_done.set()

    t1 = threading.Thread(target=run_first)
    t2 = threading.Thread(target=run_second)
    try:
        t1.start()
        assert entered.wait(timeout=5.0)
        # Disjoint argument sharing the same state proceeds without waiting on args.
        assert start_defaults.apply_start_defaults(other, state=state) == {
            "prefill_decode_interval": 2
        }
        t2.start()
        assert second_started.wait(timeout=5.0)
        assert not second_done.wait(timeout=0.05)
    finally:
        release.set()
        t1.join(timeout=5.0)
        if t2.ident is not None:
            t2.join(timeout=5.0)

    assert not t1.is_alive() and not t2.is_alive()
    assert len(first_error) == 1 and isinstance(first_error[0], RuntimeError)
    assert second_result == [{"prefill_decode_interval": 2}]
    assert args.prefill_decode_interval == 2
    assert calls == 2
    assert start_defaults.apply_start_defaults(args, state=state) == {}
    assert calls == 2
    assert start_defaults._ARG_LOCKS == {}


@pytest.mark.parametrize("reenter_via", ["state", "launch_context_state"])
def test_overlapping_reentrant_state_serializes_through_concurrent_rollback(
    monkeypatch, reenter_via
):
    from smg_grpc_servicer.tokenspeed import start_defaults

    monkeypatch.setattr(start_defaults, "_WEAK_STATE", {})

    state = start_defaults.StartDefaultsState()
    t1_after_read = threading.Event()
    release_t1 = threading.Event()
    t2_started = threading.Event()
    t2_done = threading.Event()
    t1_error: list[BaseException] = []
    t2_result: list[dict[str, object]] = []
    reentrant_results: list[dict[str, object]] = []
    calls = 0

    class _PausingArgs:
        __slots__ = ("prefill_decode_interval", "_paused_once")

        def __init__(self) -> None:
            self.prefill_decode_interval: object = None
            self._paused_once = False

        @property
        def disaggregation_mode(self) -> str:
            if not self._paused_once:
                self._paused_once = True
                t1_after_read.set()
                assert release_t1.wait(timeout=5.0)
            return "null"

        def validate_prefill_delay(self) -> None:
            nonlocal calls
            calls += 1
            if threading.current_thread() is t1:
                raise RuntimeError("transient validation error")
            if reenter_via == "state":
                reentrant_results.append(start_defaults.apply_start_defaults(args, state=state))
            else:
                with start_defaults.launch_context(args, state=state):
                    reentrant_results.append(start_defaults.apply_start_defaults(args))

    args = _PausingArgs()

    def run_first() -> None:
        try:
            start_defaults.apply_start_defaults(args, state=state)
        except BaseException as exc:  # noqa: BLE001
            t1_error.append(exc)

    def run_second() -> None:
        t2_started.set()
        with start_defaults.launch_context(args):
            t2_result.append(start_defaults.apply_start_defaults(args))
        t2_done.set()

    t1 = threading.Thread(target=run_first)
    t2 = threading.Thread(target=run_second)
    t2_interleaved = False
    try:
        t1.start()
        assert t1_after_read.wait(timeout=5.0)
        t2.start()
        assert t2_started.wait(timeout=5.0)
        t2_interleaved = t2_done.wait(timeout=0.05)
    finally:
        release_t1.set()
        t1.join(timeout=5.0)
        if t2.ident is not None:
            t2.join(timeout=5.0)

    assert not t1.is_alive() and not t2.is_alive()
    assert not t2_interleaved
    assert len(t1_error) == 1 and isinstance(t1_error[0], RuntimeError)
    assert t2_result == [{"prefill_decode_interval": 2}]
    assert reentrant_results == [{}]
    assert args.prefill_decode_interval == 2
    assert calls == 2
    args.prefill_decode_interval = None
    assert start_defaults.apply_start_defaults(args, state=state) == {}
    assert args.prefill_decode_interval is None
    assert calls == 2
    assert start_defaults._ARG_LOCKS == {}
    assert start_defaults._ACTIVE.pending == {}


def test_concurrent_mutually_reentrant_validators_reject_deadlock_and_roll_back(monkeypatch):
    from smg_grpc_servicer.tokenspeed import start_defaults

    monkeypatch.setattr(start_defaults, "_WEAK_STATE", {})

    state_a = start_defaults.StartDefaultsState()
    state_b = start_defaults.StartDefaultsState()
    both_validating = threading.Barrier(2, timeout=5.0)
    both_attempted = threading.Barrier(2, timeout=5.0)
    calls_a = 0
    calls_b = 0
    errors_a: list[BaseException] = []
    errors_b: list[BaseException] = []
    thread_locks: list[dict[int, int]] = []
    thread_pending: list[dict[int, object]] = []

    def validate_a() -> None:
        nonlocal calls_a
        calls_a += 1
        if calls_a == 1:
            both_validating.wait()
            try:
                start_defaults.apply_start_defaults(args_b, state=state_b)
            finally:
                both_attempted.wait()

    def validate_b() -> None:
        nonlocal calls_b
        calls_b += 1
        if calls_b == 1:
            both_validating.wait()
            try:
                start_defaults.apply_start_defaults(args_a, state=state_a)
            finally:
                both_attempted.wait()

    args_a = SimpleNamespace(
        disaggregation_mode="null",
        prefill_decode_interval=None,
        validate_prefill_delay=validate_a,
    )
    args_b = SimpleNamespace(
        disaggregation_mode="null",
        prefill_decode_interval=None,
        validate_prefill_delay=validate_b,
    )

    def run_a() -> None:
        try:
            start_defaults.apply_start_defaults(args_a, state=state_a)
        except BaseException as exc:  # noqa: BLE001
            errors_a.append(exc)
        finally:
            thread_locks.append(dict(start_defaults._ACTIVE.locks))
            thread_pending.append(dict(start_defaults._ACTIVE.pending))

    def run_b() -> None:
        try:
            start_defaults.apply_start_defaults(args_b, state=state_b)
        except BaseException as exc:  # noqa: BLE001
            errors_b.append(exc)
        finally:
            thread_locks.append(dict(start_defaults._ACTIVE.locks))
            thread_pending.append(dict(start_defaults._ACTIVE.pending))

    t1 = threading.Thread(target=run_a, daemon=True)
    t2 = threading.Thread(target=run_b, daemon=True)
    try:
        t1.start()
        t2.start()
        t1.join(timeout=5.0)
        t2.join(timeout=5.0)
    finally:
        both_validating.abort()
        both_attempted.abort()

    assert not t1.is_alive() and not t2.is_alive()
    assert len(errors_a) == 1 and type(errors_a[0]) is RuntimeError
    assert "contended nested argument lock" in str(errors_a[0])
    assert len(errors_b) == 1 and type(errors_b[0]) is RuntimeError
    assert "contended nested argument lock" in str(errors_b[0])
    assert args_a.prefill_decode_interval is None
    assert args_b.prefill_decode_interval is None
    assert thread_locks == [{}, {}]
    assert thread_pending == [{}, {}]
    assert start_defaults._ARG_LOCKS == {}
    assert start_defaults._ACTIVE.pending == {}
    assert start_defaults._ACTIVE.locks == {}
    assert start_defaults.apply_start_defaults(args_a, state=state_a) == {
        "prefill_decode_interval": 2
    }
    assert start_defaults.apply_start_defaults(args_b, state=state_b) == {
        "prefill_decode_interval": 2
    }
    assert args_a.prefill_decode_interval == 2
    assert args_b.prefill_decode_interval == 2
    assert calls_a == 2
    assert calls_b == 2
    assert start_defaults._ARG_LOCKS == {}
    assert start_defaults._ACTIVE.locks == {}


def _assert_rlock_unowned(lock) -> None:
    probe: list[bool] = []

    def try_acquire() -> None:
        got = lock.acquire(blocking=False)
        if got:
            try:
                probe.append(True)
            finally:
                lock.release()
        else:
            probe.append(False)

    helper = threading.Thread(target=try_acquire, daemon=True)
    helper.start()
    helper.join(timeout=5.0)
    assert not helper.is_alive()
    assert probe == [True]


def test_interrupted_lock_handoff_releases_arg_lock(monkeypatch):
    from smg_grpc_servicer.tokenspeed import start_defaults

    monkeypatch.setattr(start_defaults, "_WEAK_STATE", {})

    t1_entered = threading.Event()
    ready_to_interrupt = threading.Event()
    release_t1 = threading.Event()
    t1_result: list[dict[str, object]] = []
    t2_result: list[dict[str, object]] = []
    t1_errors: list[BaseException] = []
    t2_errors: list[BaseException] = []
    coord_errors: list[BaseException] = []

    def validate() -> None:
        t1_entered.set()
        release_t1.wait(timeout=5.0)
        if ready_to_interrupt.is_set():
            _thread.interrupt_main()

    args = SimpleNamespace(
        disaggregation_mode="null",
        prefill_decode_interval=None,
        validate_prefill_delay=validate,
    )

    def run_t1() -> None:
        try:
            t1_result.append(start_defaults.apply_start_defaults(args))
        except BaseException as exc:  # noqa: BLE001
            t1_errors.append(exc)

    def run_t2() -> None:
        try:
            t2_result.append(start_defaults.apply_start_defaults(args))
        except BaseException as exc:  # noqa: BLE001
            t2_errors.append(exc)

    def wait_for_refs(target: int) -> None:
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            slot = start_defaults._ARG_LOCKS.get(id(args))
            if slot is not None and slot.refs >= target:
                return
            time.sleep(0.002)
        raise TimeoutError(f"timed out waiting for _ARG_LOCKS refs >= {target}")

    t1 = threading.Thread(target=run_t1, daemon=True)
    t2 = threading.Thread(target=run_t2, daemon=True)

    def coordinate() -> None:
        try:
            wait_for_refs(2)
            time.sleep(0.01)
            t2.start()
            wait_for_refs(3)
            time.sleep(0.01)
            ready_to_interrupt.set()
        except BaseException as exc:  # noqa: BLE001
            coord_errors.append(exc)
        finally:
            release_t1.set()

    coordinator = threading.Thread(target=coordinate, daemon=True)
    orig_lock = None
    prev_sigint = signal.signal(signal.SIGINT, signal.default_int_handler)
    try:
        try:
            t1.start()
            assert t1_entered.wait(timeout=5.0)
            orig_lock = start_defaults._ARG_LOCKS[id(args)].lock
            coordinator.start()
            with pytest.raises(KeyboardInterrupt):
                start_defaults.apply_start_defaults(args)
            coordinator.join(timeout=5.0)
            t1.join(timeout=5.0)
            t2.join(timeout=1.0)
            assert not coordinator.is_alive()
            assert coord_errors == []
            assert not t1.is_alive()
            assert not t2.is_alive()
            _assert_rlock_unowned(orig_lock)
        finally:
            ready_to_interrupt.clear()
            release_t1.set()
            if orig_lock is not None:
                with suppress(RuntimeError):
                    orig_lock.release()
            if t2.is_alive():
                if (leaked := start_defaults._ARG_LOCKS.get(id(args))) is not None:
                    with suppress(RuntimeError):
                        leaked.lock.release()
                t2.join(timeout=2.0)
            if coordinator.ident is not None:
                coordinator.join(timeout=5.0)
            if t1.ident is not None:
                t1.join(timeout=5.0)
    finally:
        signal.signal(signal.SIGINT, prev_sigint)

    assert t1_errors == []
    assert t2_errors == []
    assert t1_result == [{"prefill_decode_interval": 2}]
    assert t2_result == [{}]
    assert args.prefill_decode_interval == 2
    assert start_defaults._ARG_LOCKS == {}
    assert start_defaults._ACTIVE.pending == {}
    assert start_defaults._ACTIVE.locks == {}


def test_nested_arg_lock_interrupt_after_acquire_releases_lock(monkeypatch):
    from smg_grpc_servicer.tokenspeed import start_defaults

    monkeypatch.setattr(start_defaults, "_WEAK_STATE", {})

    args_a = SimpleNamespace(disaggregation_mode="null", prefill_decode_interval=None)
    args_b = SimpleNamespace(disaggregation_mode="null", prefill_decode_interval=None)
    arg_lock_code = inspect.unwrap(start_defaults._arg_lock).__code__
    triggered = False
    nested_lock = None

    def trace(frame, event, _arg):
        nonlocal triggered, nested_lock
        if (
            event == "line"
            and not triggered
            and frame.f_code is arg_lock_code
            and frame.f_locals.get("args") is args_b
            and frame.f_locals.get("acquired") is True
        ):
            triggered = True
            nested_lock = frame.f_locals["slot"].lock
            raise KeyboardInterrupt
        return None if triggered else trace

    def validate_a() -> None:
        prev_trace = sys.gettrace()
        sys.settrace(trace)
        try:
            start_defaults.apply_start_defaults(args_b)
        finally:
            sys.settrace(prev_trace)

    args_a.validate_prefill_delay = validate_a

    with pytest.raises(KeyboardInterrupt):
        start_defaults.apply_start_defaults(args_a)

    assert triggered
    assert nested_lock is not None
    try:
        _assert_rlock_unowned(nested_lock)
    finally:
        with suppress(RuntimeError):
            nested_lock.release()

    assert args_a.prefill_decode_interval is None
    assert args_b.prefill_decode_interval is None
    assert start_defaults._ARG_LOCKS == {}
    assert start_defaults._ACTIVE.pending == {}
    assert start_defaults._ACTIVE.locks == {}
    assert start_defaults.apply_start_defaults(args_b) == {"prefill_decode_interval": 2}


def test_nested_arg_lock_interrupt_at_acquire_return_releases_lock(monkeypatch):
    from smg_grpc_servicer.tokenspeed import start_defaults

    monkeypatch.setattr(start_defaults, "_WEAK_STATE", {})

    args_a = SimpleNamespace(disaggregation_mode="null", prefill_decode_interval=None)
    args_b = SimpleNamespace(disaggregation_mode="null", prefill_decode_interval=None)
    arg_lock_code = inspect.unwrap(start_defaults._arg_lock).__code__
    triggered = False
    acquired_before_raise = None
    nested_lock = None

    def profile(frame, event, arg):
        nonlocal triggered, acquired_before_raise, nested_lock
        slot = start_defaults._ARG_LOCKS.get(id(args_b))
        # Where a pending SIGINT lands: after the nested acquire returns, before the store.
        if (
            event == "c_return"
            and not triggered
            and frame.f_code is arg_lock_code
            and getattr(arg, "__name__", None) == "acquire"
            and slot is not None
            and getattr(arg, "__self__", None) is slot.lock
        ):
            triggered = True
            acquired_before_raise = frame.f_locals.get("acquired")
            nested_lock = slot.lock
            raise KeyboardInterrupt

    def validate_a() -> None:
        prev_profile = sys.getprofile()
        sys.setprofile(profile)
        try:
            start_defaults.apply_start_defaults(args_b)
        finally:
            sys.setprofile(prev_profile)

    args_a.validate_prefill_delay = validate_a

    with pytest.raises(KeyboardInterrupt):
        start_defaults.apply_start_defaults(args_a)

    assert triggered
    assert acquired_before_raise is False
    assert nested_lock is not None
    try:
        _assert_rlock_unowned(nested_lock)
    finally:
        with suppress(RuntimeError):
            nested_lock.release()

    assert args_a.prefill_decode_interval is None
    assert args_b.prefill_decode_interval is None
    assert start_defaults._ARG_LOCKS == {}
    assert start_defaults._ACTIVE.pending == {}
    assert start_defaults._ACTIVE.locks == {}
    assert start_defaults.apply_start_defaults(args_b) == {"prefill_decode_interval": 2}


def test_cyclic_non_weakref_args_do_not_leak_after_gc(monkeypatch):
    from smg_grpc_servicer.tokenspeed import start_defaults

    monkeypatch.setattr(start_defaults, "_WEAK_STATE", {})

    class _Marker:
        pass

    validated = 0

    def _validate(self) -> None:
        nonlocal validated
        assert self.prefill_decode_interval == 2
        validated += 1

    def _make_cyclic(initial: int | None) -> tuple[SimpleNamespace, weakref.ref[_Marker]]:
        marker = _Marker()
        ns = SimpleNamespace(
            disaggregation_mode="null", prefill_decode_interval=initial, marker=marker
        )
        ns.validate_prefill_delay = MethodType(_validate, ns)
        return ns, weakref.ref(marker)

    def _run_direct() -> list[weakref.ref[_Marker]]:
        refs: list[weakref.ref[_Marker]] = []
        for _ in range(128):
            ns, ref = _make_cyclic(None)
            refs.append(ref)
            assert start_defaults.apply_start_defaults(ns) == {"prefill_decode_interval": 2}
        return refs

    def _run_scoped() -> list[weakref.ref[_Marker]]:
        refs: list[weakref.ref[_Marker]] = []
        for _ in range(128):
            ns, ref = _make_cyclic(0)
            refs.append(ref)
            with start_defaults.launch_context(ns, ["--model", "org/m"]):
                assert start_defaults.apply_start_defaults(ns) == {"prefill_decode_interval": 2}
        return refs

    def _run_with_state() -> list[weakref.ref[_Marker]]:
        refs: list[weakref.ref[_Marker]] = []
        state = start_defaults.StartDefaultsState()
        for _ in range(128):
            ns, ref = _make_cyclic(0)
            refs.append(ref)
            start_defaults.remember_cli_argv(ns, ["--model", "org/m"], state=state)
            assert start_defaults.apply_start_defaults(ns, state=state) == {
                "prefill_decode_interval": 2
            }
        return refs

    def _run_launcher() -> weakref.ref[_Marker]:
        ns, ref = _make_cyclic(None)
        rust.TokenSpeedLauncher().prepare(ns)
        assert ns.prefill_decode_interval == 2
        return ref

    def _run_cli_cyclic() -> weakref.ref[_Marker]:
        ns, ref = _make_cyclic(0)

        async def fake_serve_rust(parsed):
            rust.TokenSpeedLauncher().prepare(parsed)
            return 0

        with pytest.MonkeyPatch.context() as cli_mp, pytest.raises(SystemExit) as exc:
            _run_cli(cli_mp, ["--model", "org/m"], ns, serve_rust_cb=fake_serve_rust)
        assert exc.value.code == 0
        assert ns.prefill_decode_interval == 2
        return ref

    def _run_cyclic_dataclass() -> weakref.ref[_Marker]:
        @dataclasses.dataclass
        class _CyclicArgs(_ServerArgs):
            marker: object = None
            validate_prefill_delay: object = None

        marker = _Marker()
        dc = _CyclicArgs(marker=marker)
        dc.validate_prefill_delay = MethodType(_validate, dc)
        start_defaults.remember_cli_argv(dc, ["--model", "org/m"])
        assert start_defaults.apply_start_defaults(dc) == _DEFAULT_APPLIED
        return weakref.ref(marker)

    refs = [
        *_run_direct(),
        *_run_scoped(),
        *_run_with_state(),
        _run_launcher(),
        _run_cli_cyclic(),
        _run_cyclic_dataclass(),
    ]
    gc.collect()

    assert validated == 387
    assert sum(r() is not None for r in refs) == 0
    assert start_defaults._LAUNCH_STATE.get() == ()
    assert start_defaults._WEAK_STATE == {}
    assert start_defaults._ARG_LOCKS == {}


@pytest.mark.parametrize(
    "overrides",
    [
        {"nnodes": 2},
        {
            "nnodes": None,
            "mapping": SimpleNamespace(attn=SimpleNamespace(dp_size=1, has_dp=False), nnodes=2),
        },
        {"nnodes": 1, "node_rank": 1},
    ],
)
def test_multi_node_skips_default_for_rank_scheduler_parity(overrides, caplog):
    from smg_grpc_servicer.tokenspeed import start_defaults

    args = _ServerArgs(**overrides)
    start_defaults.remember_cli_argv(args, ["--model", "org/m"])
    with caplog.at_level(logging.INFO):
        applied = start_defaults.apply_start_defaults(args)

    assert applied == {}
    assert args.prefill_decode_interval == 0
    assert not any("Start default:" in r.message for r in caplog.records)


def test_multi_node_leader_keeps_engine_default_matching_worker_pods(monkeypatch, tmp_path, caplog):
    from smg_grpc_servicer.tokenspeed import start_defaults

    leader = _ServerArgs(nnodes=2, node_rank=0)
    start_defaults.remember_cli_argv(
        leader, ["--model", "org/m", "--nnodes", "2", "--node-rank", "0"]
    )
    with caplog.at_level(logging.INFO):
        recorded = _serve_rust_recording(monkeypatch, tmp_path, leader)

    # Worker pods launch via TokenSpeed's own headless CLI at engine default 0; leader must agree.
    assert leader.prefill_decode_interval == 0
    assert json.loads(recorded["server_kwargs"]["server_args_json"])["prefill_decode_interval"] == 0
    assert recorded["headless"].prefill_decode_interval == 0
    assert not any("Start default:" in r.message for r in caplog.records)

    single = _ServerArgs(nnodes=1, node_rank=0)
    start_defaults.remember_cli_argv(single, ["--model", "org/m"])
    assert start_defaults.apply_start_defaults(single) == _DEFAULT_APPLIED
    assert single.prefill_decode_interval == 2
    assert single.max_consecutive_prefill_rounds == 4
    assert single.prefill_interval_min_decoding == 48


@pytest.mark.parametrize("role", ["prefill", "decode"])
def test_serve_rust_disaggregated_pd_does_not_inject_interval(monkeypatch, tmp_path, role, caplog):
    from smg_grpc_servicer.tokenspeed import start_defaults

    args = _ServerArgs(disaggregation_mode=role)
    start_defaults.remember_cli_argv(args, ["--model", "org/m", "--disaggregation-mode", role])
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
    start_defaults.remember_cli_argv(args, ["--model", "org/m"])
    monkeypatch.setenv("SMG_TOKENSPEED_SERVICER_DEFAULTS", off)
    with caplog.at_level(logging.INFO):
        applied = start_defaults.apply_start_defaults(args)

    assert applied == {}
    assert args.prefill_decode_interval == 0
    assert not any("Start default:" in r.message for r in caplog.records)


def test_relaunch_validates_env_before_idempotency_guard():
    from smg_grpc_servicer.tokenspeed import start_defaults

    args = _ServerArgs()
    start_defaults.remember_cli_argv(args, ["--model", "org/m"])
    assert (
        start_defaults.apply_start_defaults(
            args, environ={start_defaults.START_DEFAULTS_ENV: "off"}
        )
        == {}
    )
    # Second call with a valid env remains idempotent and does not mutate.
    assert (
        start_defaults.apply_start_defaults(
            args, environ={start_defaults.START_DEFAULTS_ENV: "auto"}
        )
        == {}
    )
    assert args.prefill_decode_interval == 0
    # Invalid env is still rejected on the already-decided args object.
    with pytest.raises(
        rust_lifecycle.ServicerConfigError, match="SMG_TOKENSPEED_SERVICER_DEFAULTS"
    ):
        start_defaults.apply_start_defaults(
            args, environ={start_defaults.START_DEFAULTS_ENV: "bogus"}
        )


@pytest.mark.parametrize("on", ["", "auto", "on", "1", "true", "yes", " AUTO "])
def test_opt_in_env_values_enable_default(monkeypatch, on):
    from smg_grpc_servicer.tokenspeed import start_defaults

    args = _ServerArgs()
    start_defaults.remember_cli_argv(args, ["--model", "org/m"])
    monkeypatch.setenv("SMG_TOKENSPEED_SERVICER_DEFAULTS", on)
    assert start_defaults.apply_start_defaults(args) == _DEFAULT_APPLIED
    assert args.prefill_decode_interval == 2
    assert args.max_consecutive_prefill_rounds == 4
    assert args.prefill_interval_min_decoding == 48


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
        with (
            start_defaults.launch_context(legacy, ["--model", "org/m"]),
            caplog.at_level(logging.INFO),
        ):
            applied = start_defaults.apply_start_defaults(legacy)
        assert applied == {}
        assert not hasattr(legacy, "prefill_decode_interval")
    assert not any(r.levelno >= logging.WARNING for r in caplog.records)
    assert not any("Start default:" in r.message for r in caplog.records)


def test_frozen_server_args_and_bool_interval_degrade_without_error(caplog):
    from smg_grpc_servicer.tokenspeed import start_defaults

    frozen = _FrozenServerArgs()
    start_defaults.remember_cli_argv(frozen, ["--model", "org/m"])
    with caplog.at_level(logging.WARNING):
        assert start_defaults.apply_start_defaults(frozen) == {}
        # Repeated call stays idempotent without emitting a second warning.
        assert start_defaults.apply_start_defaults(frozen) == {}
    assert frozen.prefill_decode_interval == 0
    warnings = [r.message for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 1
    assert "--prefill-decode-interval 2" in warnings[0] and "keeping 0" in warnings[0]

    caplog.clear()
    bool_args = SimpleNamespace(disaggregation_mode="null", prefill_decode_interval=False)
    with (
        start_defaults.launch_context(bool_args, ["--model", "org/m"]),
        caplog.at_level(logging.INFO),
    ):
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


def _install_fake_tokenspeed_platform(
    monkeypatch, *, is_nvidia: bool, arch_version: object = None, error: BaseException | None = None
) -> None:
    def _current_platform():
        if error is not None:
            raise error
        return SimpleNamespace(is_nvidia=is_nvidia, arch_version=arch_version)

    pkg = _mod("tokenspeed_kernel")
    pkg.__path__ = []
    plat = _mod("tokenspeed_kernel.platform", current_platform=_current_platform)
    monkeypatch.setitem(sys.modules, "tokenspeed_kernel", pkg)
    monkeypatch.setitem(sys.modules, "tokenspeed_kernel.platform", plat)


def _install_fake_torch(
    monkeypatch,
    *,
    hip: str | None = None,
    initialized: bool = True,
    available: bool = True,
    capability: object = (9, 0),
    error: BaseException | None = None,
) -> None:
    def _get_capability():
        if error is not None:
            raise error
        return capability

    fake_torch = _mod(
        "torch",
        version=SimpleNamespace(hip=hip),
        cuda=SimpleNamespace(
            is_initialized=lambda: initialized,
            is_available=lambda: available,
            get_device_capability=_get_capability,
        ),
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)


def test_detect_compute_capability_prefers_tokenspeed_platform_and_rejects_non_nvidia(
    monkeypatch, caplog
):
    from smg_grpc_servicer.tokenspeed import start_defaults

    _install_fake_torch(monkeypatch, hip=None, available=True, capability=(10, 0))

    _install_fake_tokenspeed_platform(
        monkeypatch, is_nvidia=True, arch_version=SimpleNamespace(major=10, minor=0)
    )
    assert start_defaults.detect_compute_capability() == (10, 0)

    _install_fake_tokenspeed_platform(
        monkeypatch, is_nvidia=True, arch_version=SimpleNamespace(major=10, minor=3)
    )
    assert start_defaults.detect_compute_capability() == (10, 3)

    _install_fake_tokenspeed_platform(
        monkeypatch, is_nvidia=True, arch_version=SimpleNamespace(major=9, minor=0)
    )
    assert start_defaults.detect_compute_capability() == (9, 0)

    _install_fake_tokenspeed_platform(
        monkeypatch, is_nvidia=True, arch_version=SimpleNamespace(major=0, minor=0)
    )
    assert start_defaults.detect_compute_capability() is None

    _install_fake_tokenspeed_platform(monkeypatch, is_nvidia=True, arch_version=(True, 0))
    assert start_defaults.detect_compute_capability() is None

    # Non-NVIDIA TokenSpeed platforms (ROCm/NPU/CPU) must never fall through to torch.cuda.
    _install_fake_tokenspeed_platform(
        monkeypatch, is_nvidia=False, arch_version=SimpleNamespace(major=10, minor=0)
    )
    assert start_defaults.detect_compute_capability() is None

    _install_fake_tokenspeed_platform(
        monkeypatch, is_nvidia=True, error=RuntimeError("platform probe failed")
    )
    with caplog.at_level(logging.DEBUG):
        assert start_defaults.detect_compute_capability() is None
    assert "platform probe failed" in caplog.text


def test_detect_compute_capability_falls_back_to_loaded_torch_cuda_excluding_rocm(monkeypatch):
    from smg_grpc_servicer.tokenspeed import start_defaults

    monkeypatch.setitem(sys.modules, "tokenspeed_kernel", None)
    monkeypatch.setitem(sys.modules, "tokenspeed_kernel.platform", None)

    monkeypatch.delitem(sys.modules, "torch", raising=False)
    assert start_defaults.detect_compute_capability() is None
    assert "torch" not in sys.modules

    _install_fake_torch(monkeypatch, hip=None, available=True, capability=(10, 0))
    assert start_defaults.detect_compute_capability() == (10, 0)

    _install_fake_torch(monkeypatch, hip=None, available=True, capability=(9, 0))
    assert start_defaults.detect_compute_capability() == (9, 0)

    _install_fake_torch(monkeypatch, hip="6.2.0", available=True, capability=(10, 3))
    assert start_defaults.detect_compute_capability() is None

    _install_fake_torch(monkeypatch, hip=None, available=False, capability=(10, 0))
    assert start_defaults.detect_compute_capability() is None

    _install_fake_torch(
        monkeypatch, hip=None, available=True, error=RuntimeError("cuda unavailable")
    )
    assert start_defaults.detect_compute_capability() is None


def test_detect_compute_capability_torch_fallback_skips_uninitialized_cuda(monkeypatch):
    from smg_grpc_servicer.tokenspeed import start_defaults

    monkeypatch.setitem(sys.modules, "tokenspeed_kernel", None)
    monkeypatch.setitem(sys.modules, "tokenspeed_kernel.platform", None)

    is_available = Mock(side_effect=AssertionError("is_available must not run before CUDA init"))
    get_cap = Mock(
        side_effect=AssertionError("get_device_capability must not run before CUDA init")
    )
    fake_torch = _mod(
        "torch",
        version=SimpleNamespace(hip=None),
        cuda=SimpleNamespace(
            is_initialized=lambda: False,
            is_available=is_available,
            get_device_capability=get_cap,
        ),
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    assert start_defaults.detect_compute_capability() is None
    assert start_defaults.default_prefill_interval_min_decoding() == 48
    assert is_available.call_count == 0
    assert get_cap.call_count == 0


@pytest.mark.parametrize(
    ("capability", "want_min"),
    [
        ((10, 0), 64),
        ((10, 3), 64),
        ((11, 0), 48),
        ((12, 0), 48),
        ((12, 1), 48),
        ((9, 0), 48),
        ((8, 9), 48),
        ((8, 0), 48),
        (None, 48),
    ],
)
def test_min_decoding_default_scales_by_cuda_capability(monkeypatch, capability, want_min, caplog):
    from smg_grpc_servicer.tokenspeed import start_defaults

    monkeypatch.setattr(start_defaults, "detect_compute_capability", lambda: capability)
    args = _ServerArgs()
    start_defaults.remember_cli_argv(args, ["--model", "org/m"])
    with caplog.at_level(logging.INFO):
        applied = start_defaults.apply_start_defaults(args)

    assert applied == {
        "prefill_decode_interval": 2,
        "max_consecutive_prefill_rounds": 4,
        "prefill_interval_min_decoding": want_min,
    }
    assert args.prefill_decode_interval == 2
    assert args.max_consecutive_prefill_rounds == 4
    assert args.prefill_interval_min_decoding == want_min
    lines = [r.message for r in caplog.records if "Start default:" in r.message]
    assert len(lines) == 1
    assert f"--prefill-interval-min-decoding {want_min}" in lines[0]
    assert "--max-consecutive-prefill-rounds 4" in lines[0]


def test_sm100_serve_rust_advertises_and_launches_with_min_decoding_64(
    monkeypatch, tmp_path, caplog
):
    from smg_grpc_servicer.tokenspeed import start_defaults

    monkeypatch.setattr(start_defaults, "detect_compute_capability", lambda: (10, 0))
    args = _ServerArgs()
    start_defaults.remember_cli_argv(args, ["--model", "org/m"])
    with caplog.at_level(logging.INFO):
        recorded = _serve_rust_recording(monkeypatch, tmp_path, args)

    advertised = json.loads(recorded["server_kwargs"]["server_args_json"])
    assert advertised["prefill_decode_interval"] == 2
    assert advertised["max_consecutive_prefill_rounds"] == 4
    assert advertised["prefill_interval_min_decoding"] == 64
    assert recorded["headless"].prefill_interval_min_decoding == 64
    assert recorded["headless"].max_consecutive_prefill_rounds == 4
    unpickled = pickle.loads(pickle.dumps(recorded["headless"]))
    assert unpickled.prefill_interval_min_decoding == 64
    assert unpickled.max_consecutive_prefill_rounds == 4


@pytest.mark.parametrize("device", ["cpu", "npu", "xpu"])
def test_non_cuda_device_arg_uses_48_without_probing_gpu(monkeypatch, device):
    from smg_grpc_servicer.tokenspeed import start_defaults

    probe = Mock(side_effect=AssertionError("local GPU must not be probed on non-CUDA device"))
    monkeypatch.setattr(start_defaults, "detect_compute_capability", probe)

    args = SimpleNamespace(
        disaggregation_mode="null",
        device=device,
        prefill_decode_interval=0,
        max_consecutive_prefill_rounds=0,
        prefill_interval_min_decoding=0,
    )
    with start_defaults.launch_context(args, ["--model", "org/m", "--device", device]):
        applied = start_defaults.apply_start_defaults(args)

    assert applied == {
        "prefill_decode_interval": 2,
        "max_consecutive_prefill_rounds": 4,
        "prefill_interval_min_decoding": 48,
    }
    assert probe.call_count == 0


@pytest.mark.parametrize(
    "overrides",
    [
        {"nnodes": 2},
        {
            "nnodes": None,
            "mapping": SimpleNamespace(attn=SimpleNamespace(dp_size=1, has_dp=False), nnodes=2),
        },
        {"nnodes": 1, "node_rank": 1},
    ],
)
def test_min_decoding_multinode_skips_local_gpu_probe_for_rank_agreement(monkeypatch, overrides):
    from smg_grpc_servicer.tokenspeed import start_defaults

    probe = Mock(side_effect=AssertionError("multi-node launch must not probe local GPU"))
    monkeypatch.setattr(start_defaults, "detect_compute_capability", probe)

    args = _ServerArgs(**overrides)
    assert start_defaults.default_prefill_interval_min_decoding(args) == 48
    start_defaults.remember_cli_argv(args, ["--model", "org/m"])
    assert start_defaults.apply_start_defaults(args) == {}
    assert args.prefill_decode_interval == 0
    assert args.max_consecutive_prefill_rounds == 0
    assert args.prefill_interval_min_decoding == 0
    assert probe.call_count == 0


@pytest.mark.parametrize(
    ("argv", "init_kwargs", "want_pdi", "want_consec", "want_min"),
    [
        # Explicit --prefill-interval-min-decoding 0 disables gating while keeping pdi=2.
        (["--model", "org/m", "--prefill-interval-min-decoding", "0"], {}, 2, 0, 0),
        (["--model", "org/m", "--prefill-interval-min-decoding=0"], {}, 2, 0, 0),
        (["--model", "org/m", "--prefill_interval_min_decoding", "0"], {}, 2, 0, 0),
        (["--model", "org/m", "--prefill_interval_min_decoding=0"], {}, 2, 0, 0),
        # Explicit custom pacer flags are preserved together without servicer overrides.
        (
            [
                "--model",
                "org/m",
                "--prefill-decode-interval",
                "2",
                "--max-consecutive-prefill-rounds",
                "2",
                "--prefill-interval-min-decoding",
                "32",
            ],
            {
                "prefill_decode_interval": 2,
                "max_consecutive_prefill_rounds": 2,
                "prefill_interval_min_decoding": 32,
            },
            2,
            2,
            32,
        ),
        # Nonzero --prefill-decode-min-interval stays unconditional; explicit 0 still gets companions.
        (
            ["--model", "org/m", "--prefill-decode-min-interval", "1"],
            {"prefill_decode_min_interval": 1},
            2,
            0,
            0,
        ),
        (
            ["--model", "org/m", "--prefill-decode-min-interval", "0"],
            {"prefill_decode_min_interval": 0},
            2,
            4,
            64,
        ),
        # Explicit --max-consecutive-prefill-rounds 0 keeps both companion flags at 0 so
        # TokenSpeed never receives min-decoding > 0 without max-consecutive-prefill-rounds > 0.
        (["--model", "org/m", "--max-consecutive-prefill-rounds", "0"], {}, 2, 0, 0),
        (["--model", "org/m", "--max-consecutive-prefill-rounds=0"], {}, 2, 0, 0),
        (["--model", "org/m", "--max_consecutive_prefill_rounds", "0"], {}, 2, 0, 0),
        (["--model", "org/m", "--max_consecutive_prefill_rounds=0"], {}, 2, 0, 0),
        # Explicit --prefill-decode-interval leaves min-decoding and consecutive rounds untouched.
        (["--model", "org/m", "--prefill-decode-interval", "0"], {}, 0, 0, 0),
        (
            ["--model", "org/m", "--prefill-decode-interval", "2"],
            {"prefill_decode_interval": 2},
            2,
            0,
            0,
        ),
        (
            ["--model", "org/m", "--prefill-decode-interval", "4"],
            {"prefill_decode_interval": 4},
            4,
            0,
            0,
        ),
        # Tokens after `--` and unrelated prefix flags do not suppress defaulting.
        (["--model", "org/m", "--", "--prefill-interval-min-decoding", "0"], {}, 2, 4, 64),
        (["--model", "org/m", "--prefill-interval-min-decoding-extra", "0"], {}, 2, 4, 64),
        (["--model", "org/m", "--max-consecutive-prefill-rounds-extra", "0"], {}, 2, 4, 64),
    ],
)
def test_min_decoding_respects_explicit_cli_flags_and_custom_values(
    monkeypatch, argv, init_kwargs, want_pdi, want_consec, want_min
):
    from smg_grpc_servicer.tokenspeed import start_defaults

    monkeypatch.setattr(start_defaults, "detect_compute_capability", lambda: (10, 0))
    args = _ServerArgs(**init_kwargs)

    async def fake_serve_rust(parsed):
        rust.TokenSpeedLauncher().prepare(parsed)
        return 0

    with pytest.raises(SystemExit) as exc:
        _run_cli(monkeypatch, argv, args, serve_rust_cb=fake_serve_rust)
    assert exc.value.code == 0
    assert args.prefill_decode_interval == want_pdi
    assert args.max_consecutive_prefill_rounds == want_consec
    assert args.prefill_interval_min_decoding == want_min


def test_min_decoding_preserves_existing_positive_max_consecutive_and_nonzero_defaults(monkeypatch):
    from smg_grpc_servicer.tokenspeed import start_defaults

    monkeypatch.setattr(start_defaults, "detect_compute_capability", lambda: (10, 0))

    # Existing positive max_consecutive_prefill_rounds is kept while min_decoding defaults to 64.
    args = _ServerArgs(
        prefill_decode_interval=None,
        max_consecutive_prefill_rounds=8,
        prefill_interval_min_decoding=None,
    )
    applied = start_defaults.apply_start_defaults(args)
    assert applied == {"prefill_decode_interval": 2, "prefill_interval_min_decoding": 64}
    assert args.max_consecutive_prefill_rounds == 8
    assert args.prefill_interval_min_decoding == 64

    # Existing positive cap and min_decoding are both preserved while interval defaults to 2.
    custom_min = _ServerArgs(
        prefill_decode_interval=None,
        max_consecutive_prefill_rounds=2,
        prefill_interval_min_decoding=32,
    )
    assert start_defaults.apply_start_defaults(custom_min) == {"prefill_decode_interval": 2}
    assert custom_min.prefill_decode_interval == 2
    assert custom_min.max_consecutive_prefill_rounds == 2
    assert custom_min.prefill_interval_min_decoding == 32

    # Non-zero dataclass default explicitly set to 0 is preserved.
    @dataclasses.dataclass
    class _NonZeroMinDecodingArgs(_ServerArgs):
        prefill_interval_min_decoding: object = 32

    nz_min = _NonZeroMinDecodingArgs(prefill_interval_min_decoding=0)
    start_defaults.remember_cli_argv(nz_min, ["--model", "org/m"])
    assert start_defaults.apply_start_defaults(nz_min) == {"prefill_decode_interval": 2}
    assert nz_min.prefill_interval_min_decoding == 0
    assert nz_min.max_consecutive_prefill_rounds == 0

    @dataclasses.dataclass
    class _NonZeroConsecArgs(_ServerArgs):
        max_consecutive_prefill_rounds: object = 6

    nz_consec = _NonZeroConsecArgs(max_consecutive_prefill_rounds=0)
    start_defaults.remember_cli_argv(nz_consec, ["--model", "org/m"])
    assert start_defaults.apply_start_defaults(nz_consec) == {"prefill_decode_interval": 2}
    assert nz_consec.max_consecutive_prefill_rounds == 0
    assert nz_consec.prefill_interval_min_decoding == 0


def test_min_decoding_skips_gpu_probe_on_opt_out_disaggregation_explicit_pdi_and_older_args(
    monkeypatch, caplog
):
    from smg_grpc_servicer.tokenspeed import start_defaults

    probe = Mock(side_effect=AssertionError("GPU probe should not run when gating is skipped"))
    monkeypatch.setattr(start_defaults, "detect_compute_capability", probe)

    # SMG_TOKENSPEED_SERVICER_DEFAULTS=off
    off_args = _ServerArgs()
    start_defaults.remember_cli_argv(off_args, ["--model", "org/m"])
    assert (
        start_defaults.apply_start_defaults(
            off_args, environ={start_defaults.START_DEFAULTS_ENV: "off"}
        )
        == {}
    )
    assert off_args.prefill_interval_min_decoding == 0
    assert off_args.max_consecutive_prefill_rounds == 0

    # Disaggregation modes
    for role in ("prefill", "decode", "encode"):
        pd_args = _ServerArgs(disaggregation_mode=role)
        start_defaults.remember_cli_argv(
            pd_args, ["--model", "org/m", "--disaggregation-mode", role]
        )
        assert start_defaults.apply_start_defaults(pd_args) == {}
        assert pd_args.prefill_interval_min_decoding == 0
        assert pd_args.max_consecutive_prefill_rounds == 0

    # Explicit --prefill-decode-interval
    exp_args = _ServerArgs(prefill_decode_interval=2)
    start_defaults.remember_cli_argv(
        exp_args, ["--model", "org/m", "--prefill-decode-interval", "2"]
    )
    assert start_defaults.apply_start_defaults(exp_args) == {}
    assert exp_args.prefill_interval_min_decoding == 0
    assert exp_args.max_consecutive_prefill_rounds == 0

    # Older TokenSpeed ServerArgs lacking prefill_interval_min_decoding
    older = _OlderIntervalServerArgs()
    start_defaults.remember_cli_argv(older, ["--model", "org/m"])
    with caplog.at_level(logging.INFO):
        assert start_defaults.apply_start_defaults(older) == {"prefill_decode_interval": 2}
    assert older.prefill_decode_interval == 2
    assert not hasattr(older, "prefill_interval_min_decoding")
    assert not hasattr(older, "max_consecutive_prefill_rounds")
    assert not any(r.levelno >= logging.WARNING for r in caplog.records)

    # Explicit --prefill-decode-min-interval > 0 skips companions without probing GPU.
    min_iv_args = _ServerArgs(prefill_decode_min_interval=1)
    start_defaults.remember_cli_argv(
        min_iv_args, ["--model", "org/m", "--prefill-decode-min-interval", "1"]
    )
    assert start_defaults.apply_start_defaults(min_iv_args) == {"prefill_decode_interval": 2}
    assert min_iv_args.prefill_decode_interval == 2
    assert min_iv_args.max_consecutive_prefill_rounds == 0
    assert min_iv_args.prefill_interval_min_decoding == 0
    assert probe.call_count == 0


def test_older_scheduler_config_without_min_decoding_keeps_interval_only(monkeypatch):
    from smg_grpc_servicer.tokenspeed import start_defaults

    class _OldSchedulerConfig:
        prefill_decode_interval = 0

    pkg = _mod("tokenspeed_engine")
    pkg.__path__ = []
    sched = _mod("tokenspeed_engine.scheduler", SchedulerConfig=_OldSchedulerConfig)
    monkeypatch.setitem(sys.modules, "tokenspeed_engine", pkg)
    monkeypatch.setitem(sys.modules, "tokenspeed_engine.scheduler", sched)
    monkeypatch.setattr(start_defaults, "detect_compute_capability", lambda: (10, 0))

    args = _ServerArgs()
    start_defaults.remember_cli_argv(args, ["--model", "org/m"])
    assert start_defaults.apply_start_defaults(args) == {"prefill_decode_interval": 2}
    assert args.prefill_decode_interval == 2
    assert args.max_consecutive_prefill_rounds == 0
    assert args.prefill_interval_min_decoding == 0


def test_absent_scheduler_modules_apply_companion_defaults(monkeypatch):
    from smg_grpc_servicer.tokenspeed import start_defaults

    for mod_name in (
        "tokenspeed_engine",
        "tokenspeed_engine.scheduler",
        "tokenspeed_scheduler",
        "tokenspeed_scheduler.tokenspeed_scheduler_ext",
    ):
        monkeypatch.setitem(sys.modules, mod_name, None)
    monkeypatch.setattr(start_defaults, "detect_compute_capability", lambda: (10, 0))

    args = _ServerArgs()
    start_defaults.remember_cli_argv(args, ["--model", "org/m"])
    assert start_defaults.apply_start_defaults(args) == {
        "prefill_decode_interval": 2,
        "max_consecutive_prefill_rounds": 4,
        "prefill_interval_min_decoding": 64,
    }


@pytest.mark.parametrize(
    "import_error",
    [
        ModuleNotFoundError(
            "No module named 'tokenspeed_engine._host'", name="tokenspeed_engine._host"
        ),
        ImportError("libtokenspeed.so: cannot open shared object file"),
    ],
)
def test_broken_scheduler_import_propagates_with_module_name_and_allows_retry(
    monkeypatch, import_error
):
    from smg_grpc_servicer.tokenspeed import start_defaults

    real_import = start_defaults.importlib.import_module
    broken = True

    def fake_import(name: str, package: str | None = None):
        if broken and name == "tokenspeed_engine.scheduler":
            raise import_error
        return real_import(name, package)

    monkeypatch.setattr(start_defaults.importlib, "import_module", fake_import)
    monkeypatch.setattr(start_defaults, "detect_compute_capability", lambda: (10, 0))
    assert rust._import_optional_module is start_defaults._import_optional_module

    args = _ServerArgs()
    start_defaults.remember_cli_argv(args, ["--model", "org/m"])
    with pytest.raises(ImportError, match="tokenspeed_engine\\.scheduler") as exc:
        start_defaults.apply_start_defaults(args)
    if import_error.name is not None:
        assert exc.value.name == import_error.name
    assert args.prefill_decode_interval == 0
    assert args.max_consecutive_prefill_rounds == 0
    assert args.prefill_interval_min_decoding == 0

    broken = False
    assert start_defaults.apply_start_defaults(args) == {
        "prefill_decode_interval": 2,
        "max_consecutive_prefill_rounds": 4,
        "prefill_interval_min_decoding": 64,
    }
    assert args.prefill_decode_interval == 2
    assert args.max_consecutive_prefill_rounds == 4
    assert args.prefill_interval_min_decoding == 64


def test_interrupted_min_decoding_write_rolls_back_all_fields_and_retries():
    from smg_grpc_servicer.tokenspeed import start_defaults

    class _InterruptAfterMinWrite:
        disaggregation_mode = "null"
        prefill_decode_interval = 0
        max_consecutive_prefill_rounds = 0
        prefill_interval_min_decoding = 0
        _tripped = False

        def __setattr__(self, name: str, value: object) -> None:
            object.__setattr__(self, name, value)
            if name == "prefill_interval_min_decoding" and value and not self._tripped:
                object.__setattr__(self, "_tripped", True)
                raise KeyboardInterrupt("interrupted after min write")

    args = _InterruptAfterMinWrite()
    start_defaults.remember_cli_argv(args, ["--model", "org/m"])
    with pytest.raises(KeyboardInterrupt):
        start_defaults.apply_start_defaults(args)
    assert args.prefill_decode_interval == 0
    assert args.max_consecutive_prefill_rounds == 0
    assert args.prefill_interval_min_decoding == 0

    assert start_defaults.apply_start_defaults(args) == _DEFAULT_APPLIED
    assert args.prefill_decode_interval == 2
    assert args.max_consecutive_prefill_rounds == 4
    assert args.prefill_interval_min_decoding == 48


def test_failing_min_decoding_setter_skips_unchanged_rollback_and_restores_others():
    from smg_grpc_servicer.tokenspeed import start_defaults

    class _FailingUnchangedMinSetter:
        disaggregation_mode = "null"
        prefill_decode_interval = 0
        max_consecutive_prefill_rounds = 0

        def __init__(self) -> None:
            self._min = 0
            self.fail = True
            self.min_writes = 0
            self.validated = 0

        @property
        def prefill_interval_min_decoding(self) -> int:
            return self._min

        @prefill_interval_min_decoding.setter
        def prefill_interval_min_decoding(self, value: int) -> None:
            self.min_writes += 1
            if self.fail:
                raise RuntimeError("min setter failed")
            self._min = value

        def validate_prefill_delay(self) -> None:
            self.validated += 1

    args = _FailingUnchangedMinSetter()
    start_defaults.remember_cli_argv(args, ["--model", "org/m"])
    with pytest.raises(RuntimeError, match="min setter failed"):
        start_defaults.apply_start_defaults(args)
    assert args.min_writes == 1
    assert args.prefill_decode_interval == 0
    assert args.max_consecutive_prefill_rounds == 0
    assert args.prefill_interval_min_decoding == 0
    assert args.validated == 0

    args.fail = False
    assert start_defaults.apply_start_defaults(args) == _DEFAULT_APPLIED
    assert args.prefill_decode_interval == 2
    assert args.max_consecutive_prefill_rounds == 4
    assert args.prefill_interval_min_decoding == 48
    assert args.validated == 1

    class _MutatingFailingRestoreSetter:
        disaggregation_mode = "null"
        prefill_decode_interval = 0
        max_consecutive_prefill_rounds = 0

        def __init__(self) -> None:
            self._min = 0

        @property
        def prefill_interval_min_decoding(self) -> int:
            return self._min

        @prefill_interval_min_decoding.setter
        def prefill_interval_min_decoding(self, value: int) -> None:
            if value == 0:
                raise RuntimeError("restore failed")
            self._min = value
            raise RuntimeError("write failed")

    dirty = _MutatingFailingRestoreSetter()
    start_defaults.remember_cli_argv(dirty, ["--model", "org/m"])
    with pytest.raises(RuntimeError, match="restore failed") as exc:
        start_defaults.apply_start_defaults(dirty)
    assert isinstance(exc.value.__cause__, RuntimeError)
    assert str(exc.value.__cause__) == "write failed"
    assert dirty.prefill_decode_interval == 0
    assert dirty.max_consecutive_prefill_rounds == 0
    assert dirty.prefill_interval_min_decoding == 48


def test_validation_rollback_error_restores_others_propagates_and_does_not_cache(caplog):
    from smg_grpc_servicer.tokenspeed import start_defaults

    class _IntOnlyInitiallyNoneMin:
        disaggregation_mode = "null"
        prefill_decode_interval = 0
        max_consecutive_prefill_rounds = 0

        def __init__(self) -> None:
            self._min: int | None = None
            self.reject_none = True
            self.reject_validation = True

        @property
        def prefill_interval_min_decoding(self) -> int | None:
            return self._min

        @prefill_interval_min_decoding.setter
        def prefill_interval_min_decoding(self, value: object) -> None:
            if self.reject_none and not isinstance(value, int):
                raise TypeError("int required")
            self._min = value  # type: ignore[assignment]

        def validate_prefill_delay(self) -> None:
            if self.reject_validation:
                raise ValueError("rejected")

    args = _IntOnlyInitiallyNoneMin()
    start_defaults.remember_cli_argv(args, ["--model", "org/m"])
    with caplog.at_level(logging.INFO):
        with pytest.raises(TypeError, match="int required") as exc:
            start_defaults.apply_start_defaults(args)
    assert isinstance(exc.value.__cause__, ValueError)
    assert args.prefill_decode_interval == 0
    assert args.max_consecutive_prefill_rounds == 0
    assert args.prefill_interval_min_decoding == 48
    assert not any("Skipping start default" in r.message for r in caplog.records)

    args.reject_none = False
    args.prefill_interval_min_decoding = None
    args.reject_validation = False
    with pytest.raises(RuntimeError, match="dirty"):
        start_defaults.apply_start_defaults(args)
    assert args.prefill_interval_min_decoding is None

    fresh = _IntOnlyInitiallyNoneMin()
    fresh.reject_none = False
    fresh.reject_validation = False
    start_defaults.remember_cli_argv(fresh, ["--model", "org/m"])
    assert start_defaults.apply_start_defaults(fresh) == _DEFAULT_APPLIED
    assert fresh.prefill_decode_interval == 2
    assert fresh.max_consecutive_prefill_rounds == 4
    assert fresh.prefill_interval_min_decoding == 48

    # Companion read-only rollback that fails to restore an earlier field also rolls back interval.
    class _IntOnlyNoneCapReadOnlyMin:
        disaggregation_mode = "null"
        prefill_decode_interval = 0

        def __init__(self) -> None:
            self._cap: int | None = None

        @property
        def max_consecutive_prefill_rounds(self) -> int | None:
            return self._cap

        @max_consecutive_prefill_rounds.setter
        def max_consecutive_prefill_rounds(self, value: object) -> None:
            if not isinstance(value, int):
                raise TypeError("cap int required")
            self._cap = value

        @property
        def prefill_interval_min_decoding(self) -> int:
            return 0

    ro_args = _IntOnlyNoneCapReadOnlyMin()
    start_defaults.remember_cli_argv(ro_args, ["--model", "org/m"])
    with pytest.raises(TypeError, match="cap int required"):
        start_defaults.apply_start_defaults(ro_args)
    assert ro_args.prefill_decode_interval == 0
    assert ro_args.max_consecutive_prefill_rounds == 4


def test_companion_rollback_restores_known_write_when_readback_raises_value_error(caplog):
    from smg_grpc_servicer.tokenspeed import start_defaults

    class _CapGetterRejects4With0ReadOnlyMin:
        disaggregation_mode = "null"
        prefill_decode_interval = 0

        def __init__(self) -> None:
            self._cap = 0
            self.validated = 0

        @property
        def max_consecutive_prefill_rounds(self) -> int:
            if self._cap == 4 and self.prefill_interval_min_decoding == 0:
                raise ValueError("cap 4 needs min decoding")
            return self._cap

        @max_consecutive_prefill_rounds.setter
        def max_consecutive_prefill_rounds(self, value: int) -> None:
            self._cap = value

        @property
        def prefill_interval_min_decoding(self) -> int:
            return 0

        def validate_prefill_delay(self) -> None:
            self.validated += 1

    args = _CapGetterRejects4With0ReadOnlyMin()
    start_defaults.remember_cli_argv(args, ["--model", "org/m"])
    with caplog.at_level(logging.INFO):
        assert start_defaults.apply_start_defaults(args) == {"prefill_decode_interval": 2}
    assert args.prefill_decode_interval == 2
    assert args._cap == 0
    assert args.max_consecutive_prefill_rounds == 0
    assert args.prefill_interval_min_decoding == 0
    assert args.validated == 1
    assert not any("Skipping start default" in r.message for r in caplog.records)
    warnings = [r.message for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 1
    assert "--prefill-interval-min-decoding 48" in warnings[0]


def test_restore_attr_force_and_readback_error_fallback_paths():
    from smg_grpc_servicer.tokenspeed import start_defaults

    class _MaskedCapGetter:
        disaggregation_mode = "null"
        prefill_decode_interval = 0
        prefill_interval_min_decoding = 0

        def __init__(self) -> None:
            self._cap = 0

        @property
        def max_consecutive_prefill_rounds(self) -> int:
            return 0 if self.prefill_interval_min_decoding == 0 else self._cap

        @max_consecutive_prefill_rounds.setter
        def max_consecutive_prefill_rounds(self, value: int) -> None:
            self._cap = value

        def validate_prefill_delay(self) -> None:
            raise ValueError("rejected")

    masked = _MaskedCapGetter()
    start_defaults.remember_cli_argv(masked, ["--model", "org/m"])
    assert start_defaults.apply_start_defaults(masked) == {}
    assert masked.prefill_decode_interval == 0
    assert masked.prefill_interval_min_decoding == 0
    assert masked._cap == 0

    class _MutatingRaisingMinWithRejectingGetter:
        disaggregation_mode = "null"
        prefill_decode_interval = 0
        max_consecutive_prefill_rounds = 0

        def __init__(self) -> None:
            self._min = 0

        @property
        def prefill_interval_min_decoding(self) -> int:
            if self._min == 48:
                raise ValueError("stored min invalid")
            return self._min

        @prefill_interval_min_decoding.setter
        def prefill_interval_min_decoding(self, value: int) -> None:
            self._min = value
            if value != 0:
                raise TypeError("write rejected")

    raising = _MutatingRaisingMinWithRejectingGetter()
    start_defaults.remember_cli_argv(raising, ["--model", "org/m"])
    assert start_defaults.apply_start_defaults(raising) == {"prefill_decode_interval": 2}
    assert raising.prefill_decode_interval == 2
    assert raising.max_consecutive_prefill_rounds == 0
    assert raising._min == 0
    assert raising.prefill_interval_min_decoding == 0

    class _BoolFalseMutatingMinSetter:
        disaggregation_mode = "null"
        prefill_decode_interval = 0
        max_consecutive_prefill_rounds = 0

        def __init__(self) -> None:
            self._min: int | bool = 0

        @property
        def prefill_interval_min_decoding(self) -> int | bool:
            return self._min

        @prefill_interval_min_decoding.setter
        def prefill_interval_min_decoding(self, value: int) -> None:
            if value != 0:
                self._min = False
                raise TypeError("bool stored before failing")
            self._min = value

    bool_mut = _BoolFalseMutatingMinSetter()
    start_defaults.remember_cli_argv(bool_mut, ["--model", "org/m"])
    assert start_defaults.apply_start_defaults(bool_mut) == {"prefill_decode_interval": 2}
    assert type(bool_mut._min) is int
    assert bool_mut._min == 0


def test_incomplete_rollback_taints_args_and_rejects_every_retry():
    from smg_grpc_servicer.tokenspeed import start_defaults

    class _MutatingFailingRestoreSetter:
        disaggregation_mode = "null"
        prefill_decode_interval = 0
        max_consecutive_prefill_rounds = 0

        def __init__(self) -> None:
            self._min = 0
            self.fail_write = True
            self.fail_restore = True

        @property
        def prefill_interval_min_decoding(self) -> int:
            return self._min

        @prefill_interval_min_decoding.setter
        def prefill_interval_min_decoding(self, value: int) -> None:
            if value == 0 and self.fail_restore:
                raise RuntimeError("restore failed")
            self._min = value
            if value != 0 and self.fail_write:
                raise RuntimeError("write failed")

    dirty = _MutatingFailingRestoreSetter()
    start_defaults.remember_cli_argv(dirty, ["--model", "org/m"])
    with pytest.raises(RuntimeError, match="restore failed") as exc:
        start_defaults.apply_start_defaults(dirty)
    assert isinstance(exc.value.__cause__, RuntimeError)
    assert str(exc.value.__cause__) == "write failed"
    assert dirty.prefill_decode_interval == 0
    assert dirty.max_consecutive_prefill_rounds == 0
    assert dirty.prefill_interval_min_decoding == 48

    # Unchanged and opt-out retries fail closed rather than adopting the leftover threshold.
    with pytest.raises(RuntimeError, match="dirty"):
        start_defaults.apply_start_defaults(dirty)
    assert dirty.prefill_decode_interval == 0
    assert dirty.max_consecutive_prefill_rounds == 0
    assert dirty.prefill_interval_min_decoding == 48

    with pytest.raises(RuntimeError, match="dirty"):
        start_defaults.apply_start_defaults(
            dirty, environ={start_defaults.START_DEFAULTS_ENV: "off"}
        )
    assert dirty.prefill_interval_min_decoding == 48

    # Even after setters recover, the tainted instance stays rejected; fresh args succeed.
    dirty.fail_restore = False
    dirty.fail_write = False
    with pytest.raises(RuntimeError, match="dirty"):
        start_defaults.apply_start_defaults(dirty)
    assert dirty.prefill_interval_min_decoding == 48

    fresh = _MutatingFailingRestoreSetter()
    fresh.fail_restore = False
    fresh.fail_write = False
    start_defaults.remember_cli_argv(fresh, ["--model", "org/m"])
    assert start_defaults.apply_start_defaults(fresh) == _DEFAULT_APPLIED
    assert fresh.prefill_decode_interval == 2
    assert fresh.max_consecutive_prefill_rounds == 4
    assert fresh.prefill_interval_min_decoding == 48
    assert start_defaults.apply_start_defaults(fresh) == {}

    # Non-weakrefable slotted args also track dirty state via StartDefaultsState and launch_context.
    class _SlottedMutatingFailingRestoreSetter:
        __slots__ = (
            "disaggregation_mode",
            "prefill_decode_interval",
            "max_consecutive_prefill_rounds",
            "_min",
            "fail_write",
            "fail_restore",
        )

        def __init__(self) -> None:
            self.disaggregation_mode = "null"
            self.prefill_decode_interval = None
            self.max_consecutive_prefill_rounds = None
            self._min: int | None = None
            self.fail_write = True
            self.fail_restore = True

        @property
        def prefill_interval_min_decoding(self) -> int | None:
            return self._min

        @prefill_interval_min_decoding.setter
        def prefill_interval_min_decoding(self, value: int | None) -> None:
            if value is None and self.fail_restore:
                raise RuntimeError("slotted restore failed")
            self._min = value
            if value is not None and self.fail_write:
                raise RuntimeError("slotted write failed")

    slotted = _SlottedMutatingFailingRestoreSetter()
    state = start_defaults.StartDefaultsState()
    with (
        start_defaults.launch_context(slotted, ["--model", "org/m"], state=state),
        pytest.raises(RuntimeError, match="slotted restore failed"),
    ):
        start_defaults.apply_start_defaults(slotted, state=state)
    assert slotted.prefill_decode_interval is None
    assert slotted.max_consecutive_prefill_rounds is None
    assert slotted.prefill_interval_min_decoding == 48

    with pytest.raises(RuntimeError, match="dirty"):
        start_defaults.apply_start_defaults(slotted, state=state)
    assert slotted.prefill_decode_interval is None
    assert slotted.prefill_interval_min_decoding == 48

    slotted.fail_restore = False
    slotted.fail_write = False
    with pytest.raises(RuntimeError, match="dirty"):
        start_defaults.apply_start_defaults(slotted, state=state)
    assert slotted.prefill_interval_min_decoding == 48

    fresh_slotted = _SlottedMutatingFailingRestoreSetter()
    fresh_slotted.fail_restore = False
    fresh_slotted.fail_write = False
    assert start_defaults.apply_start_defaults(fresh_slotted, state=state) == _DEFAULT_APPLIED
    assert fresh_slotted.prefill_decode_interval == 2
    assert fresh_slotted.max_consecutive_prefill_rounds == 4
    assert fresh_slotted.prefill_interval_min_decoding == 48
    assert start_defaults.discard_dirty_args(slotted) is True


def test_dirty_rollback_rejects_retry_without_overwriting_caller_settings():
    from smg_grpc_servicer.tokenspeed import start_defaults

    class _MutatingFailingRestoreSetter:
        disaggregation_mode = "null"
        prefill_decode_interval = 0
        max_consecutive_prefill_rounds = 0

        def __init__(self) -> None:
            self._min = 0
            self.fail_write = True
            self.fail_restore = True

        @property
        def prefill_interval_min_decoding(self) -> int:
            return self._min

        @prefill_interval_min_decoding.setter
        def prefill_interval_min_decoding(self, value: int) -> None:
            if value == 0 and self.fail_restore:
                raise RuntimeError("restore failed")
            self._min = value
            if value != 0 and self.fail_write:
                raise RuntimeError("write failed")

    # Retrying tainted args with manual edits fails closed without overwriting 3/2/32.
    for env in ({start_defaults.START_DEFAULTS_ENV: "off"}, None):
        args = _MutatingFailingRestoreSetter()
        start_defaults.remember_cli_argv(args, ["--model", "org/m"])
        with pytest.raises(RuntimeError, match="restore failed"):
            start_defaults.apply_start_defaults(args)
        assert args.prefill_interval_min_decoding == 48

        args.fail_write = False
        args.fail_restore = False
        args.prefill_decode_interval = 3
        args.max_consecutive_prefill_rounds = 2
        args.prefill_interval_min_decoding = 32
        with pytest.raises(RuntimeError, match="dirty"):
            start_defaults.apply_start_defaults(args, environ=env)
        assert (
            args.prefill_decode_interval,
            args.max_consecutive_prefill_rounds,
            args.prefill_interval_min_decoding,
        ) == (3, 2, 32)

    fresh = _MutatingFailingRestoreSetter()
    fresh.fail_write = False
    fresh.fail_restore = False
    fresh.prefill_decode_interval = 3
    fresh.max_consecutive_prefill_rounds = 2
    fresh.prefill_interval_min_decoding = 32
    assert (
        start_defaults.apply_start_defaults(
            fresh, environ={start_defaults.START_DEFAULTS_ENV: "off"}
        )
        == {}
    )
    assert (
        fresh.prefill_decode_interval,
        fresh.max_consecutive_prefill_rounds,
        fresh.prefill_interval_min_decoding,
    ) == (3, 2, 32)


def test_dirty_taint_shared_across_reentrant_and_multi_state_owners():
    from smg_grpc_servicer.tokenspeed import start_defaults

    class _SlottedCapRestoreFail:
        __slots__ = (
            "disaggregation_mode",
            "prefill_decode_interval",
            "_cap",
            "_min",
            "fail_cap_restore",
            "fail_min_write",
            "fail_min_restore",
            "fail_validate",
            "reenter_state",
            "reenter_ctx_state",
        )

        def __init__(
            self,
            reenter_state: start_defaults.StartDefaultsState | None = None,
            reenter_ctx_state: start_defaults.StartDefaultsState | None = None,
        ) -> None:
            self.disaggregation_mode = "null"
            self.prefill_decode_interval = 0
            self._cap = 0
            self._min = 0
            self.fail_cap_restore = False
            self.fail_min_write = False
            self.fail_min_restore = False
            self.fail_validate = False
            self.reenter_state = reenter_state
            self.reenter_ctx_state = reenter_ctx_state

        @property
        def max_consecutive_prefill_rounds(self) -> int:
            return self._cap

        @max_consecutive_prefill_rounds.setter
        def max_consecutive_prefill_rounds(self, value: int) -> None:
            if value == 0 and self.fail_cap_restore:
                raise RuntimeError("cap restore failed")
            self._cap = value

        @property
        def prefill_interval_min_decoding(self) -> int:
            return self._min

        @prefill_interval_min_decoding.setter
        def prefill_interval_min_decoding(self, value: int) -> None:
            if value == 0 and self.fail_min_restore:
                raise RuntimeError("min restore failed")
            self._min = value
            if value != 0 and self.fail_min_write:
                raise RuntimeError("min write failed")

        def validate_prefill_delay(self) -> None:
            if self.reenter_ctx_state is not None:
                with start_defaults.launch_context(self, state=self.reenter_ctx_state):
                    start_defaults.apply_start_defaults(self)
            if self.reenter_state is not None:
                start_defaults.apply_start_defaults(self, state=self.reenter_state)
            if self.fail_validate:
                raise ValueError("validation failed")

    # Re-entrant pending states (direct and launch_context owner) share dirty taint with state A.
    state_a = start_defaults.StartDefaultsState()
    state_b = start_defaults.StartDefaultsState()
    state_c = start_defaults.StartDefaultsState()
    reentrant = _SlottedCapRestoreFail(reenter_state=state_b, reenter_ctx_state=state_c)
    reentrant.fail_cap_restore = True
    reentrant.fail_validate = True
    with (
        start_defaults.launch_context(reentrant, ["--model", "org/m"], state=state_a),
        pytest.raises(RuntimeError, match="cap restore failed"),
    ):
        start_defaults.apply_start_defaults(reentrant, state=state_a)
    assert (
        reentrant.prefill_decode_interval,
        reentrant.max_consecutive_prefill_rounds,
        reentrant.prefill_interval_min_decoding,
    ) == (0, 4, 0)

    reentrant.reenter_state = None
    reentrant.reenter_ctx_state = None
    reentrant.fail_cap_restore = False
    reentrant.fail_validate = False
    for owner in (state_a, state_b, state_c):
        for env in (None, {start_defaults.START_DEFAULTS_ENV: "off"}):
            with pytest.raises(RuntimeError, match="dirty"):
                start_defaults.apply_start_defaults(reentrant, state=owner, environ=env)
        assert (
            reentrant.prefill_decode_interval,
            reentrant.max_consecutive_prefill_rounds,
            reentrant.prefill_interval_min_decoding,
        ) == (0, 4, 0)

    # Direct two-state sharing and transitive taint to a clean third owner joining either one.
    s1, s2, s3 = (start_defaults.StartDefaultsState() for _ in range(3))
    pair = _SlottedCapRestoreFail()
    pair.fail_min_write = True
    pair.fail_min_restore = True
    with (
        start_defaults.launch_context(pair, ["--model", "org/m"], state=s1),
        pytest.raises(RuntimeError, match="min restore failed"),
    ):
        start_defaults.apply_start_defaults(pair, state=s2)
    assert (
        pair.prefill_decode_interval,
        pair.max_consecutive_prefill_rounds,
        pair.prefill_interval_min_decoding,
    ) == (0, 0, 48)
    pair.fail_min_write = False
    pair.fail_min_restore = False
    with (
        start_defaults.launch_context(pair, ["--model", "org/m"], state=s1),
        pytest.raises(RuntimeError, match="dirty"),
    ):
        start_defaults.apply_start_defaults(pair, state=s3)
    for owner in (s1, s2, s3):
        with pytest.raises(RuntimeError, match="dirty"):
            start_defaults.apply_start_defaults(pair, state=owner)
    assert (
        pair.prefill_decode_interval,
        pair.max_consecutive_prefill_rounds,
        pair.prefill_interval_min_decoding,
    ) == (0, 0, 48)
    assert start_defaults.discard_dirty_args(reentrant) is True
    assert start_defaults.discard_dirty_args(pair) is True


def test_non_validation_value_errors_propagate_and_do_not_cache(monkeypatch, caplog):
    from smg_grpc_servicer.tokenspeed import start_defaults

    monkeypatch.setattr(start_defaults, "detect_compute_capability", lambda: (10, 0))

    class _CompanionRollbackValueError:
        disaggregation_mode = "null"
        prefill_decode_interval = 0
        max_consecutive_prefill_rounds = 0

        def __init__(self) -> None:
            self._min = 0
            self.fail_write = True
            self.fail_restore = True

        @property
        def prefill_interval_min_decoding(self) -> int:
            return self._min

        @prefill_interval_min_decoding.setter
        def prefill_interval_min_decoding(self, value: int) -> None:
            if value == 0 and self.fail_restore:
                raise ValueError("restore rejected")
            self._min = value
            if value != 0 and self.fail_write:
                raise TypeError("write rejected")

    args = _CompanionRollbackValueError()
    start_defaults.remember_cli_argv(args, ["--model", "org/m"])
    with caplog.at_level(logging.INFO):
        with pytest.raises(ValueError, match="restore rejected") as exc:
            start_defaults.apply_start_defaults(args)
    assert isinstance(exc.value.__cause__, TypeError)
    assert args.prefill_decode_interval == 0
    assert args.max_consecutive_prefill_rounds == 0
    assert args.prefill_interval_min_decoding == 64
    assert not any("Skipping start default" in r.message for r in caplog.records)

    with pytest.raises(RuntimeError, match="dirty"):
        start_defaults.apply_start_defaults(args)
    assert args.prefill_decode_interval == 0
    assert args.max_consecutive_prefill_rounds == 0
    assert args.prefill_interval_min_decoding == 64

    args.fail_restore = False
    args.fail_write = False
    with pytest.raises(RuntimeError, match="dirty"):
        start_defaults.apply_start_defaults(args)

    fresh = _CompanionRollbackValueError()
    fresh.fail_restore = False
    fresh.fail_write = False
    start_defaults.remember_cli_argv(fresh, ["--model", "org/m"])
    assert start_defaults.apply_start_defaults(fresh) == {
        "prefill_decode_interval": 2,
        "max_consecutive_prefill_rounds": 4,
        "prefill_interval_min_decoding": 64,
    }
    assert fresh.prefill_decode_interval == 2
    assert fresh.max_consecutive_prefill_rounds == 4
    assert fresh.prefill_interval_min_decoding == 64


def test_scheduler_import_value_error_propagates_and_does_not_cache(monkeypatch, caplog):
    from smg_grpc_servicer.tokenspeed import start_defaults

    monkeypatch.setattr(start_defaults, "detect_compute_capability", lambda: (10, 0))
    real_import = start_defaults.importlib.import_module
    broken = True

    def fake_import(name: str, package: str | None = None):
        if broken and name == "tokenspeed_engine.scheduler":
            raise ValueError("numpy.dtype size changed")
        return real_import(name, package)

    monkeypatch.setattr(start_defaults.importlib, "import_module", fake_import)
    imp_args = _ServerArgs()
    start_defaults.remember_cli_argv(imp_args, ["--model", "org/m"])
    with caplog.at_level(logging.INFO):
        with pytest.raises(ValueError, match="numpy\\.dtype size changed"):
            start_defaults.apply_start_defaults(imp_args)
    assert imp_args.prefill_decode_interval == 0
    assert imp_args.max_consecutive_prefill_rounds == 0
    assert imp_args.prefill_interval_min_decoding == 0
    assert not any("Skipping start default" in r.message for r in caplog.records)

    broken = False
    assert start_defaults.apply_start_defaults(imp_args) == {
        "prefill_decode_interval": 2,
        "max_consecutive_prefill_rounds": 4,
        "prefill_interval_min_decoding": 64,
    }
    assert imp_args.prefill_decode_interval == 2
    assert imp_args.max_consecutive_prefill_rounds == 4
    assert imp_args.prefill_interval_min_decoding == 64


def test_min_decoding_without_max_consecutive_attr_and_readonly_rollback(monkeypatch, caplog):
    from smg_grpc_servicer.tokenspeed import start_defaults

    monkeypatch.setattr(start_defaults, "detect_compute_capability", lambda: (10, 0))

    # Minimal args carrying prefill_interval_min_decoding without max_consecutive_prefill_rounds.
    minimal = SimpleNamespace(
        disaggregation_mode="null",
        prefill_decode_interval=0,
        prefill_interval_min_decoding=0,
    )
    with start_defaults.launch_context(minimal, ["--model", "org/m"]):
        assert start_defaults.apply_start_defaults(minimal) == {
            "prefill_decode_interval": 2,
            "prefill_interval_min_decoding": 64,
        }
    assert minimal.prefill_decode_interval == 2
    assert minimal.prefill_interval_min_decoding == 64
    assert not hasattr(minimal, "max_consecutive_prefill_rounds")

    # Read-only prefill_interval_min_decoding rolls back max_consecutive_prefill_rounds cleanly.
    class _ReadOnlyMinDecoding:
        disaggregation_mode = "null"
        prefill_decode_interval = 0
        max_consecutive_prefill_rounds = 0

        @property
        def prefill_interval_min_decoding(self) -> int:
            return 0

    ro = _ReadOnlyMinDecoding()
    start_defaults.remember_cli_argv(ro, ["--model", "org/m"])
    with caplog.at_level(logging.WARNING):
        assert start_defaults.apply_start_defaults(ro) == {"prefill_decode_interval": 2}
    assert ro.prefill_decode_interval == 2
    assert ro.max_consecutive_prefill_rounds == 0
    assert ro.prefill_interval_min_decoding == 0
    warnings = [r.message for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 1
    assert "--prefill-interval-min-decoding 64" in warnings[0]

    # Read-only max_consecutive_prefill_rounds keeps prefill_decode_interval intact and logs it.
    class _ReadOnlyMaxConsecutive:
        disaggregation_mode = "null"
        prefill_decode_interval = 0
        prefill_interval_min_decoding = 0

        @property
        def max_consecutive_prefill_rounds(self) -> int:
            return 0

    caplog.clear()
    ro_consec = _ReadOnlyMaxConsecutive()
    start_defaults.remember_cli_argv(ro_consec, ["--model", "org/m"])
    with caplog.at_level(logging.INFO):
        assert start_defaults.apply_start_defaults(ro_consec) == {"prefill_decode_interval": 2}
    assert ro_consec.prefill_decode_interval == 2
    assert ro_consec.max_consecutive_prefill_rounds == 0
    assert ro_consec.prefill_interval_min_decoding == 0
    consec_warnings = [r.message for r in caplog.records if r.levelno == logging.WARNING]
    assert len(consec_warnings) == 1
    assert "--max-consecutive-prefill-rounds 4" in consec_warnings[0]
    info_lines = [r.message for r in caplog.records if "Start default:" in r.message]
    assert len(info_lines) == 1
    assert "--prefill-decode-interval 2" in info_lines[0]


@pytest.mark.parametrize(
    ("capability", "argv", "want_pdi", "want_consec", "want_min"),
    [
        ((10, 0), ["--servicer-impl", "python", "--model", "org/m"], 2, 4, 64),
        ((9, 0), ["--servicer-impl", "python", "--model", "org/m"], 2, 4, 48),
        (
            (10, 0),
            [
                "--servicer-impl",
                "python",
                "--model",
                "org/m",
                "--prefill-interval-min-decoding",
                "0",
            ],
            2,
            0,
            0,
        ),
    ],
)
def test_python_servicer_parity_with_min_decoding(
    monkeypatch, capability, argv, want_pdi, want_consec, want_min
):
    from smg_grpc_servicer.tokenspeed import start_defaults

    monkeypatch.setattr(start_defaults, "detect_compute_capability", lambda: capability)
    args = _ServerArgs()

    async def fake_serve_grpc(parsed):
        await _run_python_serve_grpc(monkeypatch, parsed)

    _run_cli(
        monkeypatch,
        argv,
        args,
        serve_rust_cb=lambda _a: asyncio.sleep(0),
        serve_grpc_cb=fake_serve_grpc,
    )
    assert args.prefill_decode_interval == want_pdi
    assert args.max_consecutive_prefill_rounds == want_consec
    assert args.prefill_interval_min_decoding == want_min


def test_dirty_rollback_rejects_explicit_retry_without_erasing_cap():
    from smg_grpc_servicer.tokenspeed import start_defaults

    class _BothCompanionRestoreFail:
        disaggregation_mode = "null"
        prefill_decode_interval = 0

        def __init__(self) -> None:
            self._cap = 0
            self._min = 0
            self.fail_restore = True
            self.fail_validate = True

        @property
        def max_consecutive_prefill_rounds(self) -> int:
            return self._cap

        @max_consecutive_prefill_rounds.setter
        def max_consecutive_prefill_rounds(self, value: int) -> None:
            if value == 0 and self.fail_restore:
                raise RuntimeError("cap restore failed")
            self._cap = value

        @property
        def prefill_interval_min_decoding(self) -> int:
            return self._min

        @prefill_interval_min_decoding.setter
        def prefill_interval_min_decoding(self, value: int) -> None:
            if value == 0 and self.fail_restore:
                raise RuntimeError("min restore failed")
            self._min = value

        def validate_prefill_delay(self) -> None:
            if self.fail_validate:
                raise ValueError("rejected")

    explicit_argv = [
        "--model",
        "org/m",
        "--prefill-decode-interval",
        "3",
        "--max-consecutive-prefill-rounds",
        "4",
        "--prefill-interval-min-decoding",
        "32",
    ]
    for env in (None, {start_defaults.START_DEFAULTS_ENV: "off"}):
        args = _BothCompanionRestoreFail()
        start_defaults.remember_cli_argv(args, ["--model", "org/m"])
        with pytest.raises(RuntimeError, match="restore failed"):
            start_defaults.apply_start_defaults(args)
        assert (
            args.prefill_decode_interval,
            args.max_consecutive_prefill_rounds,
            args.prefill_interval_min_decoding,
        ) == (0, 4, 48)

        args.fail_restore = False
        args.fail_validate = False
        args.prefill_decode_interval = 3
        args.max_consecutive_prefill_rounds = 4
        args.prefill_interval_min_decoding = 32
        start_defaults.remember_cli_argv(args, explicit_argv)
        with pytest.raises(RuntimeError, match="dirty"):
            start_defaults.apply_start_defaults(args, environ=env)
        assert (
            args.prefill_decode_interval,
            args.max_consecutive_prefill_rounds,
            args.prefill_interval_min_decoding,
        ) == (3, 4, 32)

    fresh = _BothCompanionRestoreFail()
    fresh.fail_restore = False
    fresh.fail_validate = False
    fresh.prefill_decode_interval = 3
    fresh.max_consecutive_prefill_rounds = 4
    fresh.prefill_interval_min_decoding = 32
    start_defaults.remember_cli_argv(fresh, explicit_argv)
    assert start_defaults.apply_start_defaults(fresh) == {}
    assert (
        fresh.prefill_decode_interval,
        fresh.max_consecutive_prefill_rounds,
        fresh.prefill_interval_min_decoding,
    ) == (3, 4, 32)


def test_dirty_rollback_rejects_partial_write_retry():
    from smg_grpc_servicer.tokenspeed import start_defaults

    class _PartialWriteFailingRestore:
        disaggregation_mode = "null"
        prefill_decode_interval = 0
        max_consecutive_prefill_rounds = 0

        def __init__(self) -> None:
            self._min = 0

        @property
        def prefill_interval_min_decoding(self) -> int:
            return self._min

        @prefill_interval_min_decoding.setter
        def prefill_interval_min_decoding(self, value: int) -> None:
            if value == 0:
                raise RuntimeError("restore failed")
            self._min = 32
            raise RuntimeError("rejected 48 after storing 32")

    args = _PartialWriteFailingRestore()
    start_defaults.remember_cli_argv(args, ["--model", "org/m"])
    with pytest.raises(RuntimeError, match="restore failed"):
        start_defaults.apply_start_defaults(args)
    assert (
        args.prefill_decode_interval,
        args.max_consecutive_prefill_rounds,
        args.prefill_interval_min_decoding,
    ) == (0, 0, 32)

    for env in (None, {start_defaults.START_DEFAULTS_ENV: "off"}):
        with pytest.raises(RuntimeError, match="dirty"):
            start_defaults.apply_start_defaults(args, environ=env)
        assert (
            args.prefill_decode_interval,
            args.max_consecutive_prefill_rounds,
            args.prefill_interval_min_decoding,
        ) == (0, 0, 32)


def test_dirty_rollback_rejects_all_owners_and_sorts_fields_independent_of_order(monkeypatch):
    from smg_grpc_servicer.tokenspeed import start_defaults

    class _SlottedConflictingRestoreFail:
        __slots__ = (
            "disaggregation_mode",
            "_pdi",
            "_cap",
            "_min",
            "fail_pdi_restore",
            "fail_cap_restore",
            "fail_min_write",
            "fail_min_type_error",
            "fail_min_restore",
            "fail_validate",
        )

        def __init__(self) -> None:
            self.disaggregation_mode = "null"
            self._pdi = 0
            self._cap = 0
            self._min = 0
            self.fail_pdi_restore = False
            self.fail_cap_restore = False
            self.fail_min_write = False
            self.fail_min_type_error = False
            self.fail_min_restore = False
            self.fail_validate = False

        @property
        def prefill_decode_interval(self) -> int:
            return self._pdi

        @prefill_decode_interval.setter
        def prefill_decode_interval(self, value: int) -> None:
            if value == 0 and self.fail_pdi_restore:
                raise RuntimeError("pdi restore failed")
            self._pdi = value

        @property
        def max_consecutive_prefill_rounds(self) -> int:
            return self._cap

        @max_consecutive_prefill_rounds.setter
        def max_consecutive_prefill_rounds(self, value: int) -> None:
            if value == 0 and self.fail_cap_restore:
                raise RuntimeError("cap restore failed")
            self._cap = value

        @property
        def prefill_interval_min_decoding(self) -> int:
            return self._min

        @prefill_interval_min_decoding.setter
        def prefill_interval_min_decoding(self, value: int) -> None:
            if value == 0 and self.fail_min_restore:
                raise RuntimeError("min restore failed")
            self._min = value
            if value != 0 and self.fail_min_type_error:
                raise TypeError("min write rejected")
            if value != 0 and self.fail_min_write:
                raise RuntimeError("min write failed")

        def validate_prefill_delay(self) -> None:
            if self.fail_validate:
                raise ValueError("validation failed")

    # 1. Once tainted under s_old, s_new and either owner order fail with the same error.
    messages: list[str] = []
    for reverse_order in (False, True):
        args = _SlottedConflictingRestoreFail()
        s_old, s_new = start_defaults.StartDefaultsState(), start_defaults.StartDefaultsState()
        args.fail_min_write = True
        args.fail_min_restore = True
        monkeypatch.setattr(start_defaults, "detect_compute_capability", lambda: (9, 0))
        with (
            start_defaults.launch_context(args, ["--model", "org/m"], state=s_old),
            pytest.raises(RuntimeError, match="min restore failed"),
        ):
            start_defaults.apply_start_defaults(args, state=s_old)
        assert args.prefill_interval_min_decoding == 48

        args.fail_min_write = False
        args.fail_min_restore = False
        monkeypatch.setattr(start_defaults, "detect_compute_capability", lambda: (10, 0))
        with (
            start_defaults.launch_context(args, ["--model", "org/m"], state=s_new),
            pytest.raises(RuntimeError, match="dirty"),
        ):
            start_defaults.apply_start_defaults(args, state=s_new)

        first, second = (s_new, s_old) if reverse_order else (s_old, s_new)
        with (
            start_defaults.launch_context(args, ["--model", "org/m"], state=first),
            pytest.raises(RuntimeError, match="dirty") as exc,
        ):
            start_defaults.apply_start_defaults(args, state=second)
        messages.append(str(exc.value))
        assert (
            args.prefill_decode_interval,
            args.max_consecutive_prefill_rounds,
            args.prefill_interval_min_decoding,
        ) == (0, 0, 48)
        assert start_defaults.discard_dirty_args(args) is True
    assert messages[0] == messages[1]

    # 2. Multiple failed restorations sort field names identically regardless of owner order.
    diff_msgs: list[str] = []
    for reverse_order in (False, True):
        args = _SlottedConflictingRestoreFail()
        s_cap, s_min = start_defaults.StartDefaultsState(), start_defaults.StartDefaultsState()
        args.fail_cap_restore = True
        args.fail_min_restore = True
        args.fail_validate = True
        with (
            start_defaults.launch_context(args, ["--model", "org/m"], state=s_cap),
            pytest.raises(RuntimeError, match="min restore failed"),
        ):
            start_defaults.apply_start_defaults(args, state=s_cap)
        args.fail_cap_restore = False
        args.fail_min_restore = False
        args.fail_validate = False
        first, second = (s_min, s_cap) if reverse_order else (s_cap, s_min)
        with (
            start_defaults.launch_context(args, ["--model", "org/m"], state=first),
            pytest.raises(RuntimeError, match="dirty") as exc,
        ):
            start_defaults.apply_start_defaults(args, state=second)
        diff_msgs.append(str(exc.value))
        assert start_defaults.discard_dirty_args(args) is True
    assert diff_msgs[0] == diff_msgs[1]
    assert "max_consecutive_prefill_rounds, prefill_interval_min_decoding" in diff_msgs[0]

    # 3. Companion rollback failure followed by outer pdi rollback failure merges both dirty fields.
    merged = _SlottedConflictingRestoreFail()
    merged.fail_min_type_error = True
    merged.fail_min_restore = True
    merged.fail_pdi_restore = True
    with (
        start_defaults.launch_context(merged, ["--model", "org/m"]),
        pytest.raises(RuntimeError, match="pdi restore failed") as exc,
    ):
        start_defaults.apply_start_defaults(merged)
    assert isinstance(exc.value.__cause__, RuntimeError)
    assert "min restore failed" in str(exc.value.__cause__)
    with (
        start_defaults.launch_context(merged, ["--model", "org/m"]),
        pytest.raises(RuntimeError, match="prefill_decode_interval, prefill_interval_min_decoding"),
    ):
        start_defaults.apply_start_defaults(merged)
    assert start_defaults.discard_dirty_args(merged) is True

    # 4. Decided clean owner still fails closed once the same args fail rollback under another state.
    for reverse_order in (False, True):
        args = _SlottedConflictingRestoreFail()
        s_clean, s_dirty = start_defaults.StartDefaultsState(), start_defaults.StartDefaultsState()
        with start_defaults.launch_context(args, ["--model", "org/m"], state=s_clean):
            assert start_defaults.apply_start_defaults(args, state=s_clean) == {
                "prefill_decode_interval": 2,
                "max_consecutive_prefill_rounds": 4,
                "prefill_interval_min_decoding": 64,
            }
        args.prefill_decode_interval = 0
        args.max_consecutive_prefill_rounds = 0
        args.prefill_interval_min_decoding = 0
        args.fail_cap_restore = True
        args.fail_validate = True
        with (
            start_defaults.launch_context(args, ["--model", "org/m"], state=s_dirty),
            pytest.raises(RuntimeError, match="cap restore failed"),
        ):
            start_defaults.apply_start_defaults(args, state=s_dirty)
        first, second = (s_dirty, s_clean) if reverse_order else (s_clean, s_dirty)
        with (
            start_defaults.launch_context(args, ["--model", "org/m"], state=first),
            pytest.raises(RuntimeError, match="dirty"),
        ):
            start_defaults.apply_start_defaults(args, state=second)
        with pytest.raises(RuntimeError, match="dirty"):
            start_defaults.apply_start_defaults(args, state=s_clean)
        assert start_defaults.discard_dirty_args(args) is True


def test_dirty_args_reject_fresh_owner_at_entry_without_reentry_or_writes(caplog):
    from smg_grpc_servicer.tokenspeed import start_defaults

    class _SlottedReentrantDirty:
        __slots__ = (
            "disaggregation_mode",
            "_pdi",
            "_cap",
            "_min",
            "fail_cap_restore",
            "fail_min_write",
            "fail_min_restore",
            "fail_validate",
            "reenter_state",
            "reenter_called",
            "reenter_in_pdi_getter",
        )

        def __init__(self) -> None:
            self.disaggregation_mode = "null"
            self._pdi = 0
            self._cap = 0
            self._min = 0
            self.fail_cap_restore = False
            self.fail_min_write = False
            self.fail_min_restore = False
            self.fail_validate = False
            self.reenter_state: start_defaults.StartDefaultsState | None = None
            self.reenter_called = False
            self.reenter_in_pdi_getter = False

        @property
        def prefill_decode_interval(self) -> int:
            if self.reenter_in_pdi_getter and self.reenter_state is not None:
                self.reenter_called = True
                start_defaults.apply_start_defaults(self, state=self.reenter_state)
            return self._pdi

        @prefill_decode_interval.setter
        def prefill_decode_interval(self, value: int) -> None:
            self._pdi = value

        @property
        def max_consecutive_prefill_rounds(self) -> int:
            return self._cap

        @max_consecutive_prefill_rounds.setter
        def max_consecutive_prefill_rounds(self, value: int) -> None:
            if value == 0 and self.fail_cap_restore:
                raise RuntimeError("cap restore failed")
            self._cap = value

        @property
        def prefill_interval_min_decoding(self) -> int:
            return self._min

        @prefill_interval_min_decoding.setter
        def prefill_interval_min_decoding(self, value: int) -> None:
            if value == 0 and self.fail_min_restore:
                raise RuntimeError("min restore failed")
            self._min = value
            if value != 0 and self.fail_min_write:
                raise RuntimeError("min write failed")

        def validate_prefill_delay(self) -> None:
            if not self.reenter_in_pdi_getter and self.reenter_state is not None:
                self.reenter_called = True
                start_defaults.apply_start_defaults(self, state=self.reenter_state)
            if self.fail_validate:
                raise ValueError("validation failed")

    # 1. Cap leftover: fresh owner rejects at entry without calling validate or logging.
    p1, p2, fresh = (start_defaults.StartDefaultsState() for _ in range(3))
    args = _SlottedReentrantDirty()
    args.fail_cap_restore = True
    args.fail_validate = True
    with (
        start_defaults.launch_context(args, ["--model", "org/m"], state=p1),
        pytest.raises(RuntimeError, match="cap restore failed"),
    ):
        start_defaults.apply_start_defaults(args, state=p2)
    assert (
        args.prefill_decode_interval,
        args.max_consecutive_prefill_rounds,
        args.prefill_interval_min_decoding,
    ) == (0, 4, 0)

    args.fail_cap_restore = False
    args.fail_validate = False
    args.reenter_state = p2
    caplog.clear()
    with (
        caplog.at_level(logging.INFO),
        start_defaults.launch_context(args, ["--model", "org/m"], state=fresh),
        pytest.raises(RuntimeError, match="dirty"),
    ):
        start_defaults.apply_start_defaults(args, state=fresh)
    assert not args.reenter_called
    assert (
        args.prefill_decode_interval,
        args.max_consecutive_prefill_rounds,
        args.prefill_interval_min_decoding,
    ) == (0, 4, 0)
    assert not any("Start default:" in r.message for r in caplog.records)
    assert not any("Skipping start default" in r.message for r in caplog.records)

    for owner in (p1, p2, fresh, None):
        with (
            start_defaults.launch_context(args, ["--model", "org/m"], state=owner),
            pytest.raises(RuntimeError, match="dirty"),
        ):
            start_defaults.apply_start_defaults(args, state=owner)
        assert (
            args.prefill_decode_interval,
            args.max_consecutive_prefill_rounds,
            args.prefill_interval_min_decoding,
        ) == (0, 4, 0)

    # 2. Threshold leftover: fresh owner rejects at entry without defaulting pdi to 2/0/48.
    p1, p2, fresh = (start_defaults.StartDefaultsState() for _ in range(3))
    min_args = _SlottedReentrantDirty()
    min_args.fail_min_write = True
    min_args.fail_min_restore = True
    with (
        start_defaults.launch_context(min_args, ["--model", "org/m"], state=p1),
        pytest.raises(RuntimeError, match="min restore failed"),
    ):
        start_defaults.apply_start_defaults(min_args, state=p2)
    assert (
        min_args.prefill_decode_interval,
        min_args.max_consecutive_prefill_rounds,
        min_args.prefill_interval_min_decoding,
    ) == (0, 0, 48)
    min_args.fail_min_write = False
    min_args.fail_min_restore = False
    with (
        start_defaults.launch_context(min_args, ["--model", "org/m"], state=fresh),
        pytest.raises(RuntimeError, match="dirty"),
    ):
        start_defaults.apply_start_defaults(min_args, state=fresh)
    assert (
        min_args.prefill_decode_interval,
        min_args.max_consecutive_prefill_rounds,
        min_args.prefill_interval_min_decoding,
    ) == (0, 0, 48)

    # 3. Defaults-off retry with fresh owner still rejects at entry before reading attributes.
    p1, p2, fresh = (start_defaults.StartDefaultsState() for _ in range(3))
    off_args = _SlottedReentrantDirty()
    off_args.fail_cap_restore = True
    off_args.fail_validate = True
    with (
        start_defaults.launch_context(off_args, ["--model", "org/m"], state=p1),
        pytest.raises(RuntimeError, match="cap restore failed"),
    ):
        start_defaults.apply_start_defaults(off_args, state=p2)
    off_args.fail_cap_restore = False
    off_args.fail_validate = False
    off_args.reenter_state = p2
    off_args.reenter_in_pdi_getter = True
    with (
        start_defaults.launch_context(off_args, ["--model", "org/m"], state=fresh),
        pytest.raises(RuntimeError, match="dirty"),
    ):
        start_defaults.apply_start_defaults(
            off_args, state=fresh, environ={start_defaults.START_DEFAULTS_ENV: "off"}
        )
    assert not off_args.reenter_called
    assert start_defaults.discard_dirty_args(args) is True
    assert start_defaults.discard_dirty_args(min_args) is True
    assert start_defaults.discard_dirty_args(off_args) is True


def test_reentrant_call_during_rollback_preserves_restoration(caplog):
    from smg_grpc_servicer.tokenspeed import start_defaults

    class _SlottedRollbackReentry:
        __slots__ = (
            "disaggregation_mode",
            "_pdi",
            "_cap",
            "_min",
            "fail_pdi_type_error",
            "fail_min_type_error",
            "fail_min_restore",
            "fail_validate",
            "pdi_restore_reenter",
            "cap_restore_reenter",
            "validate_calls",
        )

        def __init__(self) -> None:
            self.disaggregation_mode = "null"
            self._pdi = 0
            self._cap = 0
            self._min = 0
            self.fail_pdi_type_error = False
            self.fail_min_type_error = False
            self.fail_min_restore = False
            self.fail_validate = False
            self.pdi_restore_reenter: start_defaults.StartDefaultsState | None = None
            self.cap_restore_reenter: start_defaults.StartDefaultsState | None = None
            self.validate_calls = 0

        @property
        def prefill_decode_interval(self) -> int:
            return self._pdi

        @prefill_decode_interval.setter
        def prefill_decode_interval(self, value: int) -> None:
            if value == 0 and self.pdi_restore_reenter is not None:
                start_defaults.apply_start_defaults(self, state=self.pdi_restore_reenter)
            self._pdi = value
            if value != 0 and self.fail_pdi_type_error:
                raise TypeError("pdi read-only")

        @property
        def max_consecutive_prefill_rounds(self) -> int:
            return self._cap

        @max_consecutive_prefill_rounds.setter
        def max_consecutive_prefill_rounds(self, value: int) -> None:
            if value == 0 and self.cap_restore_reenter is not None:
                start_defaults.apply_start_defaults(self, state=self.cap_restore_reenter)
            self._cap = value

        @property
        def prefill_interval_min_decoding(self) -> int:
            return self._min

        @prefill_interval_min_decoding.setter
        def prefill_interval_min_decoding(self, value: int) -> None:
            if value == 0 and self.fail_min_restore:
                raise RuntimeError("min restore failed")
            self._min = value
            if value != 0 and self.fail_min_type_error:
                raise TypeError("min read-only")

        def validate_prefill_delay(self) -> None:
            self.validate_calls += 1
            if self.fail_validate:
                raise ValueError("rejected")

    # 1. Re-entry during clean validation rollback restores 0/0/0 and skips without tainting args.
    args = _SlottedRollbackReentry()
    fresh, clean_rb = start_defaults.StartDefaultsState(), start_defaults.StartDefaultsState()
    args.fail_validate = True
    args.pdi_restore_reenter = clean_rb
    caplog.clear()
    with (
        caplog.at_level(logging.INFO),
        start_defaults.launch_context(args, ["--model", "org/m"], state=fresh),
    ):
        assert start_defaults.apply_start_defaults(args, state=fresh) == {}
    assert (
        args.prefill_decode_interval,
        args.max_consecutive_prefill_rounds,
        args.prefill_interval_min_decoding,
    ) == (0, 0, 0)
    assert any("Skipping start default" in r.message for r in caplog.records)

    # 2. Failed min restore + re-entrant pdi setter still restores cap/pdi to 0 and taints args.
    args = _SlottedRollbackReentry()
    fresh, clean_rb, brand_new = (start_defaults.StartDefaultsState() for _ in range(3))
    args.fail_validate = True
    args.fail_min_restore = True
    args.pdi_restore_reenter = clean_rb
    caplog.clear()
    with (
        caplog.at_level(logging.INFO),
        start_defaults.launch_context(args, ["--model", "org/m"], state=fresh),
        pytest.raises(RuntimeError, match="min restore failed") as exc,
    ):
        start_defaults.apply_start_defaults(args, state=fresh)
    assert isinstance(exc.value.__cause__, ValueError)
    assert (
        args.prefill_decode_interval,
        args.max_consecutive_prefill_rounds,
        args.prefill_interval_min_decoding,
    ) == (0, 0, 48)
    assert not any("Skipping start default" in r.message for r in caplog.records)
    args.fail_validate = False
    args.fail_min_restore = False
    args.pdi_restore_reenter = None
    for owner in (fresh, clean_rb, brand_new, None):
        with pytest.raises(RuntimeError, match="dirty"):
            start_defaults.apply_start_defaults(args, state=owner)
    assert start_defaults.discard_dirty_args(args) is True

    # 3. Companion rollback failing min restore with re-entrant cap/pdi restores cap/pdi cleanly.
    args = _SlottedRollbackReentry()
    fresh, clean_rb, brand_new = (start_defaults.StartDefaultsState() for _ in range(3))
    args.fail_min_type_error = True
    args.fail_min_restore = True
    args.cap_restore_reenter = clean_rb
    args.pdi_restore_reenter = clean_rb
    caplog.clear()
    with (
        caplog.at_level(logging.INFO),
        start_defaults.launch_context(args, ["--model", "org/m"], state=fresh),
        pytest.raises(RuntimeError, match="min restore failed") as exc,
    ):
        start_defaults.apply_start_defaults(args, state=fresh)
    assert isinstance(exc.value.__cause__, TypeError)
    assert (
        args.prefill_decode_interval,
        args.max_consecutive_prefill_rounds,
        args.prefill_interval_min_decoding,
    ) == (0, 0, 48)
    assert not any("cannot be set" in r.message for r in caplog.records)
    assert not any("Start default:" in r.message for r in caplog.records)
    args.fail_min_type_error = False
    args.fail_min_restore = False
    args.cap_restore_reenter = None
    args.pdi_restore_reenter = None
    for owner in (fresh, clean_rb, brand_new, None):
        with pytest.raises(RuntimeError, match="dirty"):
            start_defaults.apply_start_defaults(args, state=owner)
    assert start_defaults.discard_dirty_args(args) is True

    # 4. pdi TypeError rollback with re-entrant pdi setter restores pdi cleanly and logs warning.
    args = _SlottedRollbackReentry()
    fresh, clean_rb = start_defaults.StartDefaultsState(), start_defaults.StartDefaultsState()
    args.fail_pdi_type_error = True
    args.pdi_restore_reenter = clean_rb
    caplog.clear()
    with (
        caplog.at_level(logging.WARNING),
        start_defaults.launch_context(args, ["--model", "org/m"], state=fresh),
    ):
        assert start_defaults.apply_start_defaults(args, state=fresh) == {}
    assert args.prefill_decode_interval == 0
    assert any("cannot be set" in r.message for r in caplog.records)


def test_dirty_args_reject_at_entry_before_any_reads_writes_or_validation(caplog):
    from smg_grpc_servicer.tokenspeed import start_defaults

    class _SlottedHookedReentry:
        __slots__ = (
            "_pdi",
            "_cap",
            "_min",
            "fail_cap_restore",
            "fail_min_restore",
            "fail_validate",
            "writes",
            "min_reads",
            "validate_calls",
        )

        def __init__(self) -> None:
            self._pdi = 0
            self._cap = 0
            self._min = 0
            self.fail_cap_restore = False
            self.fail_min_restore = False
            self.fail_validate = False
            self.writes: list[tuple[str, int]] = []
            self.min_reads = 0
            self.validate_calls = 0

        @property
        def disaggregation_mode(self) -> str:
            return "null"

        @property
        def prefill_decode_interval(self) -> int:
            return self._pdi

        @prefill_decode_interval.setter
        def prefill_decode_interval(self, value: int) -> None:
            self.writes.append(("pdi", value))
            self._pdi = value

        @property
        def max_consecutive_prefill_rounds(self) -> int:
            return self._cap

        @max_consecutive_prefill_rounds.setter
        def max_consecutive_prefill_rounds(self, value: int) -> None:
            if value == 0 and self.fail_cap_restore:
                raise RuntimeError("cap restore failed")
            self.writes.append(("cap", value))
            self._cap = value

        @property
        def prefill_interval_min_decoding(self) -> int:
            self.min_reads += 1
            return self._min

        @prefill_interval_min_decoding.setter
        def prefill_interval_min_decoding(self, value: int) -> None:
            if value == 0 and self.fail_min_restore:
                raise RuntimeError("min restore failed")
            self.writes.append(("min", value))
            self._min = value

        def validate_prefill_delay(self) -> None:
            self.validate_calls += 1
            if self.fail_validate:
                raise ValueError("validation failed")

    p1, p2, fresh = (start_defaults.StartDefaultsState() for _ in range(3))
    args = _SlottedHookedReentry()
    args.fail_cap_restore = True
    args.fail_validate = True
    with (
        start_defaults.launch_context(args, ["--model", "org/m"], state=p1),
        pytest.raises(RuntimeError, match="cap restore failed"),
    ):
        start_defaults.apply_start_defaults(args, state=p2)
    args.fail_cap_restore = False
    args.fail_validate = False
    args.max_consecutive_prefill_rounds = 0
    args.writes.clear()
    args.min_reads = 0
    args.validate_calls = 0
    args.fail_min_restore = True

    caplog.clear()
    for owner in (fresh, None):
        with (
            caplog.at_level(logging.INFO),
            start_defaults.launch_context(args, ["--model", "org/m"], state=owner),
            pytest.raises(RuntimeError, match="dirty"),
        ):
            start_defaults.apply_start_defaults(args, state=owner)
    assert args.writes == []
    assert args.min_reads == 0
    assert args.validate_calls == 0
    assert (
        args.prefill_decode_interval,
        args.max_consecutive_prefill_rounds,
        args.prefill_interval_min_decoding,
    ) == (0, 0, 0)
    assert not any("Start default:" in r.message for r in caplog.records)
    assert start_defaults.discard_dirty_args(args) is True


def test_success_logging_failure_rolls_back_and_tainted_args_reject_before_logging():
    from smg_grpc_servicer.tokenspeed import start_defaults

    class _SlottedLogReentry:
        __slots__ = (
            "disaggregation_mode",
            "prefill_decode_interval",
            "max_consecutive_prefill_rounds",
            "_min",
            "fail_min_write",
            "fail_min_restore",
        )

        def __init__(self) -> None:
            self.disaggregation_mode = "null"
            self.prefill_decode_interval = 0
            self.max_consecutive_prefill_rounds = 0
            self._min = 0
            self.fail_min_write = False
            self.fail_min_restore = False

        @property
        def prefill_interval_min_decoding(self) -> int:
            return self._min

        @prefill_interval_min_decoding.setter
        def prefill_interval_min_decoding(self, value: int) -> None:
            if value == 0 and self.fail_min_restore:
                raise RuntimeError("min restore failed")
            self._min = value
            if value != 0 and self.fail_min_write:
                raise RuntimeError("min write failed")

        def validate_prefill_delay(self) -> None:
            pass

    class _ReenterFilter(logging.Filter):
        def __init__(self, cb) -> None:
            super().__init__()
            self._cb = cb
            self.calls = 0

        def filter(self, record: logging.LogRecord) -> bool:
            if "Start default:" in record.getMessage():
                self.calls += 1
                self._cb()
            return True

    # 1. Tainted args (0/0/48 or reset to 0/0/0) reject at entry before writing or logging.
    for reset_min in (False, True):
        p1, p2, fresh = (start_defaults.StartDefaultsState() for _ in range(3))
        args = _SlottedLogReentry()
        args.fail_min_write = True
        args.fail_min_restore = True
        with (
            start_defaults.launch_context(args, ["--model", "org/m"], state=p1),
            pytest.raises(RuntimeError, match="min restore failed"),
        ):
            start_defaults.apply_start_defaults(args, state=p2)
        assert (
            args.prefill_decode_interval,
            args.max_consecutive_prefill_rounds,
            args.prefill_interval_min_decoding,
        ) == (0, 0, 48)
        args.fail_min_write = False
        args.fail_min_restore = False
        if reset_min:
            args.prefill_interval_min_decoding = 0
        want = (0, 0, 0) if reset_min else (0, 0, 48)

        log = logging.getLogger(f"{__name__}.log_reentry.{reset_min}")
        log.setLevel(logging.INFO)
        flt = _ReenterFilter(lambda: None)
        log.addFilter(flt)
        try:
            with (
                start_defaults.launch_context(args, ["--model", "org/m"], state=fresh),
                pytest.raises(RuntimeError, match="dirty"),
            ):
                start_defaults.apply_start_defaults(args, log=log, state=fresh)
        finally:
            log.removeFilter(flt)
        assert flt.calls == 0
        assert (
            args.prefill_decode_interval,
            args.max_consecutive_prefill_rounds,
            args.prefill_interval_min_decoding,
        ) == want
        assert start_defaults.discard_dirty_args(args) is True

    # 2. Non-dirty ValueError from success logging rolls back and propagates without caching.
    args = _SlottedLogReentry()
    fresh = start_defaults.StartDefaultsState()
    log = logging.getLogger(f"{__name__}.log_value_error")
    log.setLevel(logging.INFO)

    def _raise_val_err() -> None:
        raise ValueError("log sink failed")

    flt = _ReenterFilter(_raise_val_err)
    log.addFilter(flt)
    try:
        with (
            start_defaults.launch_context(args, ["--model", "org/m"], state=fresh),
            pytest.raises(ValueError, match="log sink failed"),
        ):
            start_defaults.apply_start_defaults(args, log=log, state=fresh)
    finally:
        log.removeFilter(flt)
    assert (
        args.prefill_decode_interval,
        args.max_consecutive_prefill_rounds,
        args.prefill_interval_min_decoding,
    ) == (0, 0, 0)
    with start_defaults.launch_context(args, ["--model", "org/m"], state=fresh):
        assert start_defaults.apply_start_defaults(args, log=log, state=fresh) == _DEFAULT_APPLIED
    assert (
        args.prefill_decode_interval,
        args.max_consecutive_prefill_rounds,
        args.prefill_interval_min_decoding,
    ) == (2, 4, 48)


def test_failed_rollback_taints_slotted_args_across_fresh_context_and_new_state():
    from smg_grpc_servicer.tokenspeed import start_defaults

    class _SlottedFailedRestore:
        __slots__ = (
            "disaggregation_mode",
            "prefill_decode_interval",
            "max_consecutive_prefill_rounds",
            "_min",
            "fail_min_write",
            "fail_min_restore",
        )

        def __init__(self) -> None:
            self.disaggregation_mode = "null"
            self.prefill_decode_interval = 0
            self.max_consecutive_prefill_rounds = 0
            self._min = 0
            self.fail_min_write = False
            self.fail_min_restore = False

        @property
        def prefill_interval_min_decoding(self) -> int:
            return self._min

        @prefill_interval_min_decoding.setter
        def prefill_interval_min_decoding(self, value: int) -> None:
            if value == 0 and self.fail_min_restore:
                raise RuntimeError("min restore failed")
            self._min = value
            if value != 0 and self.fail_min_write:
                raise RuntimeError("min write failed")

    class _RaisingInfoFilter(logging.Filter):
        def filter(self, record: logging.LogRecord) -> bool:
            if "Start default:" in record.getMessage():
                raise RuntimeError("log sink failed")
            return True

    # 1. Failed success-log rollback in an unowned launch_context stays tainted across fresh retries.
    args = _SlottedFailedRestore()
    args.fail_min_restore = True
    log = logging.getLogger(f"{__name__}.unowned_log_rollback")
    log.setLevel(logging.INFO)
    flt = _RaisingInfoFilter()
    log.addFilter(flt)
    try:
        with (
            start_defaults.launch_context(args, ["--model", "org/m"]),
            pytest.raises(RuntimeError, match="min restore failed"),
        ):
            start_defaults.apply_start_defaults(args, log=log)
    finally:
        log.removeFilter(flt)
    assert (
        args.prefill_decode_interval,
        args.max_consecutive_prefill_rounds,
        args.prefill_interval_min_decoding,
    ) == (0, 0, 48)

    args.fail_min_restore = False
    with (
        start_defaults.launch_context(args, ["--model", "org/m"]),
        pytest.raises(RuntimeError, match="dirty"),
    ):
        start_defaults.apply_start_defaults(args, log=log)
    assert (
        args.prefill_decode_interval,
        args.max_consecutive_prefill_rounds,
        args.prefill_interval_min_decoding,
    ) == (0, 0, 48)

    fresh_state = start_defaults.StartDefaultsState()
    with (
        start_defaults.launch_context(args, ["--model", "org/m"], state=fresh_state),
        pytest.raises(RuntimeError, match="dirty"),
    ):
        start_defaults.apply_start_defaults(args, state=fresh_state)
    with pytest.raises(RuntimeError, match="dirty"):
        start_defaults.apply_start_defaults(args)
    with pytest.raises(RuntimeError, match="dirty"):
        start_defaults.apply_start_defaults(
            args, environ={start_defaults.START_DEFAULTS_ENV: "off"}
        )
    assert (
        args.prefill_decode_interval,
        args.max_consecutive_prefill_rounds,
        args.prefill_interval_min_decoding,
    ) == (0, 0, 48)
    assert start_defaults.discard_dirty_args(args) is True

    # 2. Failed write+restore under one StartDefaultsState rejects retries with a brand-new state.
    s1, s2 = start_defaults.StartDefaultsState(), start_defaults.StartDefaultsState()
    owned = _SlottedFailedRestore()
    owned.fail_min_write = True
    owned.fail_min_restore = True
    with (
        start_defaults.launch_context(owned, ["--model", "org/m"], state=s1),
        pytest.raises(RuntimeError, match="min restore failed"),
    ):
        start_defaults.apply_start_defaults(owned, state=s1)
    assert (
        owned.prefill_decode_interval,
        owned.max_consecutive_prefill_rounds,
        owned.prefill_interval_min_decoding,
    ) == (0, 0, 48)

    owned.fail_min_write = False
    owned.fail_min_restore = False
    with (
        start_defaults.launch_context(owned, ["--model", "org/m"], state=s2),
        pytest.raises(RuntimeError, match="dirty"),
    ):
        start_defaults.apply_start_defaults(owned, state=s2)
    assert (
        owned.prefill_decode_interval,
        owned.max_consecutive_prefill_rounds,
        owned.prefill_interval_min_decoding,
    ) == (0, 0, 48)
    assert start_defaults.discard_dirty_args(owned) is True

    # 3. Weakrefable tainted args release their dirty-map entry on garbage collection.
    class _WeakFailedRestore:
        disaggregation_mode = "null"
        prefill_decode_interval = 0
        max_consecutive_prefill_rounds = 0

        def __init__(self) -> None:
            self._min = 0

        @property
        def prefill_interval_min_decoding(self) -> int:
            return self._min

        @prefill_interval_min_decoding.setter
        def prefill_interval_min_decoding(self, value: int) -> None:
            if value == 0:
                raise RuntimeError("weak restore failed")
            self._min = value
            raise RuntimeError("weak write failed")

    weak_args = _WeakFailedRestore()
    weak_id = id(weak_args)
    weak_ref = weakref.ref(weak_args)
    start_defaults.remember_cli_argv(weak_args, ["--model", "org/m"])
    with pytest.raises(RuntimeError, match="weak restore failed"):
        start_defaults.apply_start_defaults(weak_args)
    assert weak_id in start_defaults._DIRTY_ARGS
    del weak_args
    gc.collect()
    assert weak_ref() is None
    assert weak_id not in start_defaults._DIRTY_ARGS


def test_restore_written_interrupt_leaves_no_active_marker_and_taints_unrestored():
    from smg_grpc_servicer.tokenspeed import start_defaults

    class _SlottedInterruptRestore:
        __slots__ = (
            "disaggregation_mode",
            "prefill_decode_interval",
            "max_consecutive_prefill_rounds",
            "_min",
            "fail_validate",
            "min_restored",
        )

        def __init__(self) -> None:
            self.disaggregation_mode = "null"
            self.prefill_decode_interval = 0
            self.max_consecutive_prefill_rounds = 0
            self._min = 0
            self.fail_validate = True
            self.min_restored = False

        @property
        def prefill_interval_min_decoding(self) -> int:
            return self._min

        @prefill_interval_min_decoding.setter
        def prefill_interval_min_decoding(self, value: int) -> None:
            self._min = value
            if value == 0:
                self.min_restored = True

        def validate_prefill_delay(self) -> None:
            if self.fail_validate:
                raise ValueError("validation failed")

    # 1. Inject KeyboardInterrupt at the try: line of _restore_written (line-event tracer).
    source_lines, start_line = inspect.getsourcelines(start_defaults._restore_written)
    try_line = next(
        start_line + offset for offset, text in enumerate(source_lines) if text.strip() == "try:"
    )

    fired = False

    def _trace_try(frame, event, _arg):
        nonlocal fired
        if (
            not fired
            and event == "line"
            and frame.f_code is start_defaults._restore_written.__code__
            and frame.f_lineno == try_line
        ):
            fired = True
            raise KeyboardInterrupt("injected at _restore_written try")
        return _trace_try

    args = _SlottedInterruptRestore()
    prev_trace = sys.gettrace()
    sys.settrace(_trace_try)
    try:
        with (
            start_defaults.launch_context(args, ["--model", "org/m"]),
            pytest.raises(KeyboardInterrupt, match="injected at _restore_written try"),
        ):
            start_defaults.apply_start_defaults(args)
    finally:
        sys.settrace(prev_trace)

    assert fired
    assert start_defaults._ACTIVE.pending == {}
    assert start_defaults._ACTIVE.locks == {}
    assert (
        args.prefill_decode_interval,
        args.max_consecutive_prefill_rounds,
        args.prefill_interval_min_decoding,
    ) == (2, 4, 48)
    with (
        start_defaults.launch_context(args, ["--model", "org/m"]),
        pytest.raises(RuntimeError, match="dirty"),
    ):
        start_defaults.apply_start_defaults(args)

    # 2. Interrupting midway after min is restored taints only unrestored cap and pdi.
    mid = _SlottedInterruptRestore()
    loop_line = next(
        start_line + offset
        for offset, text in enumerate(source_lines)
        if text.strip().startswith("for item in reversed(")
    )
    fired_mid = False

    def _trace_mid(frame, event, _arg):
        nonlocal fired_mid
        if (
            mid.min_restored
            and not fired_mid
            and event == "line"
            and frame.f_code is start_defaults._restore_written.__code__
            and frame.f_lineno == loop_line
        ):
            fired_mid = True
            raise KeyboardInterrupt("injected mid rollback")
        return _trace_mid

    prev_trace = sys.gettrace()
    sys.settrace(_trace_mid)
    try:
        with (
            start_defaults.launch_context(mid, ["--model", "org/m"]),
            pytest.raises(KeyboardInterrupt, match="injected mid rollback"),
        ):
            start_defaults.apply_start_defaults(mid)
    finally:
        sys.settrace(prev_trace)

    assert fired_mid
    assert mid.prefill_interval_min_decoding == 0
    assert (mid.prefill_decode_interval, mid.max_consecutive_prefill_rounds) == (2, 4)
    with (
        start_defaults.launch_context(mid, ["--model", "org/m"]),
        pytest.raises(
            RuntimeError, match="max_consecutive_prefill_rounds, prefill_decode_interval"
        ) as exc,
    ):
        start_defaults.apply_start_defaults(mid)
    assert "prefill_interval_min_decoding" not in str(exc.value)
    assert start_defaults.discard_dirty_args(args) is True
    assert start_defaults.discard_dirty_args(mid) is True


def test_interrupted_companion_rollback_preserves_dirty_taint_and_restores_interval():
    from smg_grpc_servicer.tokenspeed import start_defaults

    class _SlottedCompanionFail:
        __slots__ = (
            "disaggregation_mode",
            "prefill_decode_interval",
            "max_consecutive_prefill_rounds",
            "_min",
            "fail_min_write",
            "fail_min_restore",
            "min_restore_calls",
        )

        def __init__(self) -> None:
            self.disaggregation_mode = "null"
            self.prefill_decode_interval = 0
            self.max_consecutive_prefill_rounds = 0
            self._min = 0
            self.fail_min_write = True
            self.fail_min_restore = True
            self.min_restore_calls = 0

        @property
        def prefill_interval_min_decoding(self) -> int:
            return self._min

        @prefill_interval_min_decoding.setter
        def prefill_interval_min_decoding(self, value: int) -> None:
            if value == 0:
                self.min_restore_calls += 1
                if self.fail_min_restore:
                    raise RuntimeError("min restore failed")
                self._min = 0
                return
            self._min = value
            if self.fail_min_write:
                raise TypeError("min write rejected")

    source_lines, start_line = inspect.getsourcelines(start_defaults._restore_written)
    try_line = next(
        start_line + offset for offset, text in enumerate(source_lines) if text.strip() == "try:"
    )
    raise_check_line = next(
        start_line + offset
        for offset, text in enumerate(source_lines)
        if text.strip() == "if first_err is not None:"
    )

    # 1. Interrupting companion _restore_written at try: keeps companion writes in written so
    # outer rollback still restores cap and interval while tainting only the failed minimum.
    state = start_defaults.StartDefaultsState()
    args = _SlottedCompanionFail()
    fired_try = False

    def _trace_try(frame, event, _arg):
        nonlocal fired_try
        if (
            not fired_try
            and event == "line"
            and frame.f_code is start_defaults._restore_written.__code__
            and frame.f_lineno == try_line
        ):
            fired_try = True
            raise KeyboardInterrupt("injected at companion restore try")
        return _trace_try

    prev_trace = sys.gettrace()
    sys.settrace(_trace_try)
    try:
        with (
            start_defaults.launch_context(args, ["--model", "org/m"], state=state),
            pytest.raises(RuntimeError, match="min restore failed"),
        ):
            start_defaults.apply_start_defaults(args, state=state)
    finally:
        sys.settrace(prev_trace)

    assert fired_try
    assert args.min_restore_calls == 1
    assert (
        args.prefill_decode_interval,
        args.max_consecutive_prefill_rounds,
        args.prefill_interval_min_decoding,
    ) == (0, 0, 48)
    args.fail_min_write = False
    args.fail_min_restore = False
    with (
        start_defaults.launch_context(args, ["--model", "org/m"], state=state),
        pytest.raises(RuntimeError, match="prefill_interval_min_decoding") as exc,
    ):
        start_defaults.apply_start_defaults(args, state=state)
    assert "max_consecutive_prefill_rounds" not in str(exc.value)
    assert "prefill_decode_interval" not in str(exc.value)

    # 2. Interrupting companion _restore_written after min failed and cap restored keeps min in
    # written so outer rollback restores pdi without re-attempting min and taints min.
    state2 = start_defaults.StartDefaultsState()
    args2 = _SlottedCompanionFail()
    fired_after = False

    def _trace_after(frame, event, _arg):
        nonlocal fired_after
        if (
            not fired_after
            and event == "line"
            and frame.f_code is start_defaults._restore_written.__code__
            and frame.f_lineno == raise_check_line
        ):
            fired_after = True
            raise KeyboardInterrupt("injected after companion restore failure")
        return _trace_after

    prev_trace = sys.gettrace()
    sys.settrace(_trace_after)
    try:
        with (
            start_defaults.launch_context(args2, ["--model", "org/m"], state=state2),
            pytest.raises(KeyboardInterrupt, match="injected after companion restore failure"),
        ):
            start_defaults.apply_start_defaults(args2, state=state2)
    finally:
        sys.settrace(prev_trace)

    assert fired_after
    assert args2.min_restore_calls == 1
    assert (
        args2.prefill_decode_interval,
        args2.max_consecutive_prefill_rounds,
        args2.prefill_interval_min_decoding,
    ) == (0, 0, 48)
    args2.fail_min_write = False
    args2.fail_min_restore = False
    with (
        start_defaults.launch_context(args2, ["--model", "org/m"], state=state2),
        pytest.raises(RuntimeError, match="prefill_interval_min_decoding") as exc2,
    ):
        start_defaults.apply_start_defaults(args2, state=state2)
    assert "max_consecutive_prefill_rounds" not in str(exc2.value)
    assert "prefill_decode_interval" not in str(exc2.value)

    # 3. Uninterrupted companion rollback failure still restores cap and pdi, preserves the
    # TypeError cause, attempts min restoration once, and taints only min.
    state3 = start_defaults.StartDefaultsState()
    args3 = _SlottedCompanionFail()
    with (
        start_defaults.launch_context(args3, ["--model", "org/m"], state=state3),
        pytest.raises(RuntimeError, match="min restore failed") as exc3,
    ):
        start_defaults.apply_start_defaults(args3, state=state3)
    assert isinstance(exc3.value.__cause__, TypeError)
    assert args3.min_restore_calls == 1
    assert (
        args3.prefill_decode_interval,
        args3.max_consecutive_prefill_rounds,
        args3.prefill_interval_min_decoding,
    ) == (0, 0, 48)
    args3.fail_min_write = False
    args3.fail_min_restore = False
    with (
        start_defaults.launch_context(args3, ["--model", "org/m"], state=state3),
        pytest.raises(RuntimeError, match="prefill_interval_min_decoding"),
    ):
        start_defaults.apply_start_defaults(args3, state=state3)

    # 4. Interrupting after companion rollback succeeds restores pdi cleanly without tainting.
    state4 = start_defaults.StartDefaultsState()
    args4 = _SlottedCompanionFail()
    args4.fail_min_restore = False
    apply_lines, apply_start = inspect.getsourcelines(start_defaults._apply_min_decoding)
    warn_line = next(
        apply_start + offset
        for offset, text in enumerate(apply_lines)
        if text.strip().startswith("log.warning(")
    )
    fired_warn = False

    def _trace_warn(frame, event, _arg):
        nonlocal fired_warn
        if (
            not fired_warn
            and event == "line"
            and frame.f_code is start_defaults._apply_min_decoding.__code__
            and frame.f_lineno == warn_line
        ):
            fired_warn = True
            raise KeyboardInterrupt("injected on companion warning")
        return _trace_warn

    prev_trace = sys.gettrace()
    sys.settrace(_trace_warn)
    try:
        with (
            start_defaults.launch_context(args4, ["--model", "org/m"], state=state4),
            pytest.raises(KeyboardInterrupt, match="injected on companion warning"),
        ):
            start_defaults.apply_start_defaults(args4, state=state4)
    finally:
        sys.settrace(prev_trace)

    assert fired_warn
    assert args4.min_restore_calls == 1
    assert (
        args4.prefill_decode_interval,
        args4.max_consecutive_prefill_rounds,
        args4.prefill_interval_min_decoding,
    ) == (0, 0, 0)
    args4.fail_min_write = False
    with start_defaults.launch_context(args4, ["--model", "org/m"], state=state4):
        assert start_defaults.apply_start_defaults(args4, state=state4) == _DEFAULT_APPLIED
    assert start_defaults.discard_dirty_args(args) is True
    assert start_defaults.discard_dirty_args(args2) is True
    assert start_defaults.discard_dirty_args(args3) is True


def test_non_weakref_dirty_args_do_not_leak_and_support_explicit_disposal():
    from smg_grpc_servicer.tokenspeed import start_defaults

    class _Marker:
        pass

    class _SlottedPayload:
        __slots__ = (
            "disaggregation_mode",
            "prefill_decode_interval",
            "max_consecutive_prefill_rounds",
            "_min",
            "fail_min_restore",
            "marker",
            "owner_ref",
        )

        def __init__(self, marker: _Marker) -> None:
            self.disaggregation_mode = "null"
            self.prefill_decode_interval: int | None = 0
            self.max_consecutive_prefill_rounds = 0
            self._min = 0
            self.fail_min_restore = True
            self.marker = marker
            self.owner_ref: object = None

        @property
        def prefill_interval_min_decoding(self) -> int:
            return self._min

        @prefill_interval_min_decoding.setter
        def prefill_interval_min_decoding(self, value: int) -> None:
            if value == 0 and self.fail_min_restore:
                raise RuntimeError("min restore failed")
            self._min = value
            if value != 0 and self.fail_min_restore:
                raise RuntimeError("min write failed")

    class _DictNonWeakPayload:
        __slots__ = ("__dict__",)

        def __init__(self, marker: _Marker) -> None:
            self.disaggregation_mode = "null"
            self.prefill_decode_interval = 0
            self.max_consecutive_prefill_rounds = 0
            self._min = 0
            self.fail_min_restore = True
            self.marker = marker

        @property
        def prefill_interval_min_decoding(self) -> int:
            return self._min

        @prefill_interval_min_decoding.setter
        def prefill_interval_min_decoding(self, value: int) -> None:
            if value == 0 and self.fail_min_restore:
                raise RuntimeError("min restore failed")
            self._min = value
            if value != 0 and self.fail_min_restore:
                raise RuntimeError("min write failed")

    # 1. 128 slot-only failed payloads owned by StartDefaultsState stay rejected across owner
    # collection and release on explicit discard_dirty_args() (including cyclic state references).
    def _run_slotted_states() -> tuple[
        list[weakref.ref[_Marker]], list[weakref.ref[start_defaults.StartDefaultsState]]
    ]:
        refs: list[weakref.ref[_Marker]] = []
        owner_refs: list[weakref.ref[start_defaults.StartDefaultsState]] = []
        for idx in range(128):
            state = start_defaults.StartDefaultsState()
            owner_refs.append(weakref.ref(state))
            marker = _Marker()
            refs.append(weakref.ref(marker))
            args = _SlottedPayload(marker)
            if idx % 2 == 0:
                args.owner_ref = state
            with (
                start_defaults.launch_context(args, ["--model", "org/m"], state=state),
                pytest.raises(RuntimeError, match="min restore failed"),
            ):
                start_defaults.apply_start_defaults(args, state=state)
            del state
            args.fail_min_restore = False
            with (
                start_defaults.launch_context(args, ["--model", "org/m"]),
                pytest.raises(RuntimeError, match="dirty"),
            ):
                start_defaults.apply_start_defaults(args)
            assert start_defaults.discard_dirty_args(args) is True
        return refs, owner_refs

    state_refs, owner_state_refs = _run_slotted_states()
    gc.collect()
    assert sum(r() is not None for r in state_refs) == 0
    assert sum(r() is not None for r in owner_state_refs) == 0

    # 2. 128 non-weakrefable dict-backed payloads use an instance-local marker with no global
    # registry retention and release automatically on GC even without StartDefaultsState.
    def _run_dict_non_weak() -> list[weakref.ref[_Marker]]:
        refs: list[weakref.ref[_Marker]] = []
        for _ in range(128):
            marker = _Marker()
            refs.append(weakref.ref(marker))
            args = _DictNonWeakPayload(marker)
            with pytest.raises(TypeError):
                weakref.ref(args)
            with (
                start_defaults.launch_context(args, ["--model", "org/m"]),
                pytest.raises(RuntimeError, match="min restore failed"),
            ):
                start_defaults.apply_start_defaults(args)
            assert id(args) not in start_defaults._DIRTY_ARGS
            args.fail_min_restore = False
            with (
                start_defaults.launch_context(args, ["--model", "org/m"]),
                pytest.raises(RuntimeError, match="dirty"),
            ):
                start_defaults.apply_start_defaults(args)
            assert start_defaults.discard_dirty_args(args) is False
            with pytest.raises(RuntimeError, match="dirty"):
                start_defaults.apply_start_defaults(args)
        return refs

    dict_refs = _run_dict_non_weak()
    gc.collect()
    assert sum(r() is not None for r in dict_refs) == 0

    # 3. Closing or collecting all owning StartDefaultsState objects still keeps slot-only taint
    # active until explicit discard_dirty_args().
    marker_multi = _Marker()
    ref_multi = weakref.ref(marker_multi)
    s1, s2 = start_defaults.StartDefaultsState(), start_defaults.StartDefaultsState()
    multi = _SlottedPayload(marker_multi)
    with (
        start_defaults.launch_context(multi, ["--model", "org/m"], state=s1),
        pytest.raises(RuntimeError, match="min restore failed"),
    ):
        start_defaults.apply_start_defaults(multi, state=s1)
    multi.fail_min_restore = False
    with pytest.raises(RuntimeError, match="dirty"):
        start_defaults.apply_start_defaults(multi, state=s2)
    s1.close()
    s2.close()
    del s1, s2
    gc.collect()
    with (
        start_defaults.launch_context(multi, ["--model", "org/m"]),
        pytest.raises(RuntimeError, match="dirty"),
    ):
        start_defaults.apply_start_defaults(multi)
    multi_id = id(multi)
    assert start_defaults.discard_dirty_args(multi) is True
    assert start_defaults.discard_dirty_args(multi) is False
    del marker_multi, multi
    gc.collect()
    assert ref_multi() is None
    assert multi_id not in start_defaults._DIRTY_ARGS

    # 4. Unowned slot-only args preserve rejection across ordinary launch_context exits and
    # release via explicit terminal disposal discard_dirty_args().
    marker_unowned = _Marker()
    ref_unowned = weakref.ref(marker_unowned)
    unowned = _SlottedPayload(marker_unowned)
    with (
        start_defaults.launch_context(unowned, ["--model", "org/m"]),
        pytest.raises(RuntimeError, match="min restore failed"),
    ):
        start_defaults.apply_start_defaults(unowned)
    unowned.fail_min_restore = False
    with (
        start_defaults.launch_context(unowned, ["--model", "org/m"]),
        pytest.raises(RuntimeError, match="dirty"),
    ):
        start_defaults.apply_start_defaults(unowned)
    unowned_id = id(unowned)
    assert unowned_id in start_defaults._DIRTY_ARGS
    assert start_defaults.discard_dirty_args(unowned) is True
    assert start_defaults.discard_dirty_args(unowned) is False
    del marker_unowned, unowned
    gc.collect()
    assert ref_unowned() is None
    assert unowned_id not in start_defaults._DIRTY_ARGS

    # 5. Non-weakrefable object whose __setattr__ drops unknown attributes falls back safely to
    # _DIRTY_ARGS and supports discard_dirty_args().
    class _DropUnknownAttrs:
        __slots__ = (
            "disaggregation_mode",
            "prefill_decode_interval",
            "max_consecutive_prefill_rounds",
            "_min",
            "fail_min_restore",
        )

        def __init__(self) -> None:
            object.__setattr__(self, "disaggregation_mode", "null")
            object.__setattr__(self, "prefill_decode_interval", 0)
            object.__setattr__(self, "max_consecutive_prefill_rounds", 0)
            object.__setattr__(self, "_min", 0)
            object.__setattr__(self, "fail_min_restore", True)

        def __setattr__(self, name: str, value: object) -> None:
            if name == "prefill_interval_min_decoding":
                if value == 0 and self.fail_min_restore:
                    raise RuntimeError("min restore failed")
                object.__setattr__(self, "_min", value)
                if value != 0 and self.fail_min_restore:
                    raise RuntimeError("min write failed")
                return
            if name in self.__slots__:
                object.__setattr__(self, name, value)

        @property
        def prefill_interval_min_decoding(self) -> int:
            return self._min

    dropped = _DropUnknownAttrs()
    with (
        start_defaults.launch_context(dropped, ["--model", "org/m"]),
        pytest.raises(RuntimeError, match="min restore failed"),
    ):
        start_defaults.apply_start_defaults(dropped)
    dropped.fail_min_restore = False
    with (
        start_defaults.launch_context(dropped, ["--model", "org/m"]),
        pytest.raises(RuntimeError, match="dirty"),
    ):
        start_defaults.apply_start_defaults(dropped)
    assert start_defaults.discard_dirty_args(dropped) is True

    # 6. Weakrefable tainted args ignore discard_dirty_args() and release automatically on GC.
    class _WeakFailed:
        disaggregation_mode = "null"
        prefill_decode_interval = 0
        max_consecutive_prefill_rounds = 0

        def __init__(self) -> None:
            self._min = 0
            self.fail = True

        @property
        def prefill_interval_min_decoding(self) -> int:
            return self._min

        @prefill_interval_min_decoding.setter
        def prefill_interval_min_decoding(self, value: int) -> None:
            if value == 0 and self.fail:
                raise RuntimeError("weak restore failed")
            self._min = value
            if value != 0 and self.fail:
                raise RuntimeError("weak write failed")

    weak_obj = _WeakFailed()
    weak_obj_ref = weakref.ref(weak_obj)
    with (
        start_defaults.launch_context(weak_obj, ["--model", "org/m"]),
        pytest.raises(RuntimeError, match="weak restore failed"),
    ):
        start_defaults.apply_start_defaults(weak_obj)
    assert start_defaults.discard_dirty_args(weak_obj) is False
    weak_obj.fail = False
    with pytest.raises(RuntimeError, match="dirty"):
        start_defaults.apply_start_defaults(weak_obj)
    del weak_obj
    gc.collect()
    assert weak_obj_ref() is None

    # 7. discard_dirty_args() on a state-owned slot-only arg preserves clean siblings in that state.
    shared_state = start_defaults.StartDefaultsState()
    clean_sibling = _SlottedPayload(_Marker())
    clean_sibling.fail_min_restore = False
    with start_defaults.launch_context(clean_sibling, ["--model", "org/m"], state=shared_state):
        assert start_defaults.apply_start_defaults(clean_sibling, state=shared_state) == (
            _DEFAULT_APPLIED
        )
    dirty_marker = _Marker()
    dirty_ref = weakref.ref(dirty_marker)
    dirty_sibling = _SlottedPayload(dirty_marker)
    with (
        start_defaults.launch_context(dirty_sibling, ["--model", "org/m"], state=shared_state),
        pytest.raises(RuntimeError, match="min restore failed"),
    ):
        start_defaults.apply_start_defaults(dirty_sibling, state=shared_state)
    assert start_defaults.discard_dirty_args(clean_sibling) is False
    assert start_defaults.discard_dirty_args(dirty_sibling) is True
    del dirty_marker, dirty_sibling
    gc.collect()
    assert dirty_ref() is None
    clean_sibling.prefill_decode_interval = None
    assert start_defaults.apply_start_defaults(clean_sibling, state=shared_state) == {}
    assert clean_sibling.prefill_decode_interval is None
    shared_state.close()


def test_slotted_dirty_args_stay_rejected_after_owner_state_collected():
    from smg_grpc_servicer.tokenspeed import start_defaults

    class _Marker:
        pass

    class _SlottedCompanionFail:
        __slots__ = (
            "disaggregation_mode",
            "prefill_decode_interval",
            "max_consecutive_prefill_rounds",
            "_min",
            "fail_min_write",
            "fail_min_restore",
            "marker",
        )

        def __init__(self, marker: _Marker) -> None:
            self.disaggregation_mode = "null"
            self.prefill_decode_interval = 0
            self.max_consecutive_prefill_rounds = 0
            self._min = 0
            self.fail_min_write = True
            self.fail_min_restore = True
            self.marker = marker

        @property
        def prefill_interval_min_decoding(self) -> int:
            return self._min

        @prefill_interval_min_decoding.setter
        def prefill_interval_min_decoding(self, value: int) -> None:
            if value == 0:
                if self.fail_min_restore:
                    raise RuntimeError("min restore failed")
                self._min = 0
                return
            self._min = value
            if self.fail_min_write:
                raise TypeError("min write rejected")

    # 1. Collecting the first StartDefaultsState inside the same launch_context must keep
    # still-live slot-only args rejected instead of caching 2/0/48.
    marker = _Marker()
    marker_ref = weakref.ref(marker)
    args = _SlottedCompanionFail(marker)
    state = start_defaults.StartDefaultsState()
    state_ref = weakref.ref(state)
    with start_defaults.launch_context(args, ["--model", "org/m"]):
        with pytest.raises(RuntimeError, match="min restore failed"):
            start_defaults.apply_start_defaults(args, state=state)
        assert (
            args.prefill_decode_interval,
            args.max_consecutive_prefill_rounds,
            args.prefill_interval_min_decoding,
        ) == (0, 0, 48)
        del state
        gc.collect()
        assert state_ref() is None
        args.fail_min_write = False
        args.fail_min_restore = False
        with pytest.raises(RuntimeError, match="dirty"):
            start_defaults.apply_start_defaults(args)
        assert (
            args.prefill_decode_interval,
            args.max_consecutive_prefill_rounds,
            args.prefill_interval_min_decoding,
        ) == (0, 0, 48)

    # 2. Retry in a fresh launch_context or with a new (or closed) StartDefaultsState also fails
    # closed until explicit discard_dirty_args(args).
    next_state = start_defaults.StartDefaultsState()
    with (
        start_defaults.launch_context(args, ["--model", "org/m"], state=next_state),
        pytest.raises(RuntimeError, match="dirty"),
    ):
        start_defaults.apply_start_defaults(args, state=next_state)
    next_state.close()
    with (
        start_defaults.launch_context(args, ["--model", "org/m"]),
        pytest.raises(RuntimeError, match="dirty"),
    ):
        start_defaults.apply_start_defaults(args)
    assert (
        args.prefill_decode_interval,
        args.max_consecutive_prefill_rounds,
        args.prefill_interval_min_decoding,
    ) == (0, 0, 48)

    # 3. Explicit disposal releases both _DIRTY_ARGS and any live state reference.
    still_live_state = start_defaults.StartDefaultsState()
    with (
        start_defaults.launch_context(args, ["--model", "org/m"], state=still_live_state),
        pytest.raises(RuntimeError, match="dirty"),
    ):
        start_defaults.apply_start_defaults(args, state=still_live_state)
    args_id = id(args)
    assert start_defaults.discard_dirty_args(args) is True
    assert start_defaults.discard_dirty_args(args) is False
    del marker, args
    gc.collect()
    assert marker_ref() is None
    assert args_id not in start_defaults._DIRTY_ARGS
    still_live_state.close()


def test_failed_serve_launches_dispose_slotted_dirty_args_without_weakening_context_guard(
    monkeypatch, tmp_path
):
    from smg_grpc_servicer.tokenspeed import start_defaults

    class _Marker:
        pass

    class _SlottedFailedLaunchArgs:
        __slots__ = (
            "disaggregation_mode",
            "prefill_decode_interval",
            "max_consecutive_prefill_rounds",
            "_min",
            "fail_min_write",
            "fail_min_restore",
            "marker",
        )

        def __init__(self, marker: _Marker, *, initial: int | None) -> None:
            self.disaggregation_mode = "null"
            self.prefill_decode_interval = initial
            self.max_consecutive_prefill_rounds = initial
            self._min: int | None = initial
            self.fail_min_write = True
            self.fail_min_restore = True
            self.marker = marker

        @property
        def prefill_interval_min_decoding(self) -> int | None:
            return self._min

        @prefill_interval_min_decoding.setter
        def prefill_interval_min_decoding(self, value: int | None) -> None:
            if value in (None, 0):
                if self.fail_min_restore:
                    raise RuntimeError("slotted launch restore failed")
                self._min = value
                return
            self._min = value
            if self.fail_min_write:
                raise RuntimeError("slotted launch write failed")

    monkeypatch.setitem(sys.modules, "smg", _mod("smg"))
    monkeypatch.setitem(
        sys.modules,
        "smg.servicer",
        _mod("smg.servicer", init_servicer_tracing=lambda: None),
    )
    monkeypatch.setattr(rust_lifecycle, "default_socket_dir", lambda: str(tmp_path / "sockets"))
    monkeypatch.setenv(rust.WARMUP_ENV, "off")
    monkeypatch.delenv(rust.HANDSHAKE_PORT_ENV, raising=False)

    # 1. 128 failed isolated serve_rust launches leave 0 slot-only args retained after GC.
    def _run_failed_serve_rust_isolated() -> list[weakref.ref[_Marker]]:
        refs: list[weakref.ref[_Marker]] = []
        for _ in range(128):
            marker = _Marker()
            refs.append(weakref.ref(marker))
            args = _SlottedFailedLaunchArgs(marker, initial=None)
            with pytest.raises(RuntimeError, match="slotted launch restore failed"):
                asyncio.run(rust.serve_rust(args))
        return refs

    isolated_refs = _run_failed_serve_rust_isolated()
    gc.collect()
    assert sum(r() is not None for r in isolated_refs) == 0
    assert start_defaults._DIRTY_ARGS == {}

    # 2. 128 failed serve_rust launches inside launch_context (CLI shape) also leave 0 retained.
    def _run_failed_serve_rust_in_context() -> list[weakref.ref[_Marker]]:
        refs: list[weakref.ref[_Marker]] = []
        for _ in range(128):
            marker = _Marker()
            refs.append(weakref.ref(marker))
            args = _SlottedFailedLaunchArgs(marker, initial=0)
            with (
                start_defaults.launch_context(args, ["--model", "org/m"]),
                pytest.raises(RuntimeError, match="slotted launch restore failed"),
            ):
                asyncio.run(rust.serve_rust(args))
        return refs

    ctx_refs = _run_failed_serve_rust_in_context()
    gc.collect()
    assert sum(r() is not None for r in ctx_refs) == 0
    assert start_defaults._DIRTY_ARGS == {}

    # 3. 128 failed Python servicer serve_grpc launches also leave 0 slot-only args retained.
    scheduler_pb2 = SimpleNamespace(
        DESCRIPTOR=SimpleNamespace(
            services_by_name={"TokenSpeedScheduler": SimpleNamespace(full_name="test.Scheduler")}
        ),
        GenerateResponse=object,
    )
    for name, module in {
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
            "tokenspeed.runtime.utils.server_args", ServerArgs=_SlottedFailedLaunchArgs
        ),
        "smg_grpc_servicer.tokenspeed.health_servicer": _mod(
            "smg_grpc_servicer.tokenspeed.health_servicer", TokenSpeedHealthServicer=object
        ),
        "smg_grpc_servicer.tokenspeed.scheduler_launcher": _mod(
            "smg_grpc_servicer.tokenspeed.scheduler_launcher", launch_engine=Mock()
        ),
        "smg_grpc_servicer.tokenspeed.servicer": _mod(
            "smg_grpc_servicer.tokenspeed.servicer", TokenSpeedSchedulerServicer=object
        ),
    }.items():
        monkeypatch.setitem(sys.modules, name, module)
    path = Path(rust.__file__).with_name("server.py")
    spec = importlib.util.spec_from_file_location("test_tokenspeed_defaults_server_leak", path)
    assert spec is not None and spec.loader is not None
    server_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(server_mod)

    def _run_failed_serve_grpc() -> list[weakref.ref[_Marker]]:
        refs: list[weakref.ref[_Marker]] = []
        for _ in range(128):
            marker = _Marker()
            refs.append(weakref.ref(marker))
            args = _SlottedFailedLaunchArgs(marker, initial=None)
            with pytest.raises(RuntimeError, match="slotted launch restore failed"):
                asyncio.run(server_mod.serve_grpc(args))
        return refs

    grpc_refs = _run_failed_serve_grpc()
    gc.collect()
    assert sum(r() is not None for r in grpc_refs) == 0
    assert start_defaults._DIRTY_ARGS == {}

    # 4. Retries inside the same launch_context before disposal remain rejected, then release on
    # context exit; ordinary launcher/state collection does not clear the guard either.
    ctx_marker = _Marker()
    ctx_marker_ref = weakref.ref(ctx_marker)
    ctx_args = _SlottedFailedLaunchArgs(ctx_marker, initial=0)
    with start_defaults.launch_context(ctx_args, ["--model", "org/m"]):
        with pytest.raises(RuntimeError, match="slotted launch restore failed"):
            asyncio.run(rust.serve_rust(ctx_args))
        ctx_args.fail_min_write = False
        ctx_args.fail_min_restore = False
        with pytest.raises(RuntimeError, match="dirty"):
            start_defaults.apply_start_defaults(ctx_args)
        with pytest.raises(RuntimeError, match="dirty"):
            asyncio.run(rust.serve_rust(ctx_args))
        assert (
            ctx_args.prefill_decode_interval,
            ctx_args.max_consecutive_prefill_rounds,
            ctx_args.prefill_interval_min_decoding,
        ) == (0, 0, 48)
    del ctx_marker, ctx_args
    gc.collect()
    assert ctx_marker_ref() is None
    assert start_defaults._DIRTY_ARGS == {}

    prep_marker = _Marker()
    prep_marker_ref = weakref.ref(prep_marker)
    prep_args = _SlottedFailedLaunchArgs(prep_marker, initial=0)
    launcher = rust.TokenSpeedLauncher()
    launcher_ref = weakref.ref(launcher)
    with start_defaults.launch_context(prep_args, ["--model", "org/m"]):
        with pytest.raises(RuntimeError, match="slotted launch restore failed"):
            launcher.prepare(prep_args)
        del launcher
        gc.collect()
        assert launcher_ref() is None
        prep_args.fail_min_write = False
        prep_args.fail_min_restore = False
        with pytest.raises(RuntimeError, match="dirty"):
            start_defaults.apply_start_defaults(prep_args)
        # Already-dirty args passed into serve_rust stay rejected without clearing the guard.
        with pytest.raises(RuntimeError, match="dirty"):
            asyncio.run(rust.serve_rust(prep_args))
    with (
        start_defaults.launch_context(prep_args, ["--model", "org/m"]),
        pytest.raises(RuntimeError, match="dirty"),
    ):
        start_defaults.apply_start_defaults(prep_args)
    assert start_defaults.discard_dirty_args(prep_args) is True
    del prep_marker, prep_args
    gc.collect()
    assert prep_marker_ref() is None
    assert start_defaults._DIRTY_ARGS == {}


def test_interrupted_discard_dirty_args_with_two_live_owners_can_be_retried():
    from smg_grpc_servicer.tokenspeed import start_defaults

    class _Marker:
        pass

    class _SlottedDirtyPayload:
        __slots__ = (
            "disaggregation_mode",
            "prefill_decode_interval",
            "max_consecutive_prefill_rounds",
            "_min",
            "fail_min_restore",
            "marker",
        )

        def __init__(self, marker: _Marker) -> None:
            self.disaggregation_mode = "null"
            self.prefill_decode_interval = 0
            self.max_consecutive_prefill_rounds = 0
            self._min = 0
            self.fail_min_restore = True
            self.marker = marker

        @property
        def prefill_interval_min_decoding(self) -> int:
            return self._min

        @prefill_interval_min_decoding.setter
        def prefill_interval_min_decoding(self, value: int) -> None:
            if value == 0 and self.fail_min_restore:
                raise RuntimeError("min restore failed")
            self._min = value
            if value != 0 and self.fail_min_restore:
                raise RuntimeError("min write failed")

    marker = _Marker()
    marker_ref = weakref.ref(marker)
    args = _SlottedDirtyPayload(marker)
    owner1 = start_defaults.StartDefaultsState()
    owner2 = start_defaults.StartDefaultsState()
    with (
        start_defaults.launch_context(args, ["--model", "org/m"], state=owner1),
        start_defaults.launch_context(args, state=owner2),
        pytest.raises(RuntimeError, match="min restore failed"),
    ):
        start_defaults.apply_start_defaults(args, state=owner1)

    key = id(args)
    assert key in owner1._entries and key in owner2._entries
    assert key in start_defaults._DIRTY_ARGS

    interrupted = False

    def _trace(frame, event, _arg):
        nonlocal interrupted
        if (
            not interrupted
            and event == "line"
            and frame.f_code is start_defaults.discard_dirty_args.__code__
            and sum(key in st._entries for st in (owner1, owner2)) == 1
        ):
            interrupted = True
            raise KeyboardInterrupt("interrupted mid-disposal")
        return _trace

    prev_trace = sys.gettrace()
    sys.settrace(_trace)
    try:
        with pytest.raises(KeyboardInterrupt, match="interrupted mid-disposal"):
            start_defaults.discard_dirty_args(args)
    finally:
        sys.settrace(prev_trace)

    assert interrupted
    assert sum(key in st._entries for st in (owner1, owner2)) == 1
    assert key in start_defaults._DIRTY_ARGS

    args.fail_min_restore = False
    with (
        start_defaults.launch_context(args, ["--model", "org/m"]),
        pytest.raises(RuntimeError, match="dirty"),
    ):
        start_defaults.apply_start_defaults(args)

    assert start_defaults.discard_dirty_args(args) is True
    assert key not in owner1._entries and key not in owner2._entries
    assert key not in start_defaults._DIRTY_ARGS
    assert start_defaults.discard_dirty_args(args) is False

    del marker, args
    gc.collect()
    assert marker_ref() is None
    owner1.close()
    owner2.close()
