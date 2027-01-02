"""Unit tests for TokenSpeed KV-event port range reservation and collision checks.

Covers multi-rank attention-DP port blocks ``[base, base + dp_size)`` across
auto-allocation and explicit ``--kv-events-config`` validation on both the Rust
and Python servicer paths, without requiring a TokenSpeed install.
"""

from __future__ import annotations

import asyncio
import dataclasses
import importlib.util
import json
import logging
import socket
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest

pytest.importorskip("smg_grpc_proto")

from smg_grpc_servicer import rust_lifecycle  # noqa: E402
from smg_grpc_servicer.tokenspeed import kv_events, rust  # noqa: E402


@dataclasses.dataclass
class _Args:
    model: str = "org/m"
    tokenizer: str | None = None
    served_model_name: str | None = "served"
    host: str = "127.0.0.1"
    port: int = 50051
    grpc_port: int | None = None
    max_num_seqs: int | None = 64
    kv_events_config: str | None = None
    mapping: SimpleNamespace = dataclasses.field(
        default_factory=lambda: SimpleNamespace(
            attn=SimpleNamespace(dp_size=1, has_dp=False), rank=None
        )
    )
    disaggregation_mode: str = "null"
    disaggregation_bootstrap_port: int = 8998
    disaggregation_transfer_backend: str = "mooncake"
    peer_prefix_port: int | None = None
    enable_metrics: bool = False
    metrics_port: int | None = None
    metrics_reporters: list[str] | None = None
    dist_init_addr: str | None = None
    node_rank: int | None = None


def _dp(dp_size: int) -> SimpleNamespace:
    return SimpleNamespace(attn=SimpleNamespace(dp_size=dp_size, has_dp=dp_size > 1), rank=None)


def _kv_cfg(**kwargs: object) -> str:
    return json.dumps(kwargs)


def _no_model_guard(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(rust, "kv_events_unpublishable", lambda _args, _mc=None: None)
    monkeypatch.delenv(rust.KV_EVENTS_ENV, raising=False)


# ---------------------------------------------------------------------------
# Auto-allocation: disjoint [base, base + dp_size) and bindable on loopback
# ---------------------------------------------------------------------------


def test_default_kv_events_config_skips_bootstrap_port_for_dp4(monkeypatch):
    """Auto-allocation for DP=4 skips any base whose [base, base + 4) block
    overlaps --disaggregation-bootstrap-port on a prefill launch."""
    _no_model_guard(monkeypatch)
    monkeypatch.setattr(rust_lifecycle, "_ephemeral_low", lambda: 32768)
    monkeypatch.setattr(rust_lifecycle, "_bindable", lambda _port: True)
    # bootstrap_port = 20007 -> bases 20004..20007 all overlap 20007 for dp_size=4.
    draws = iter([20005, 20004, 20007, 20100, 20006, 20102, 20200])
    monkeypatch.setattr(rust_lifecycle._port_draw, "randrange", lambda _lo, _hi: next(draws))

    args = _Args(
        port=20000,
        mapping=_dp(4),
        disaggregation_mode="prefill",
        disaggregation_bootstrap_port=20007,
    )
    applied = rust.default_kv_events_config(args, environ={})
    assert applied is not None
    parsed = json.loads(applied)
    assert parsed["endpoint"] == "tcp://*:20100"
    assert parsed["replay_endpoint"] == "tcp://*:20200"


def test_reserved_ports_and_auto_allocation_cover_peer_prefix_metrics_dist_init_and_grpc(
    monkeypatch,
):
    """All fixed TokenSpeed launch ports are excluded from auto KV-event blocks
    and exposed by TokenSpeedLauncher.listener_ports."""
    _no_model_guard(monkeypatch)
    monkeypatch.setattr(rust_lifecycle, "_ephemeral_low", lambda: 32768)
    monkeypatch.setattr(rust_lifecycle, "_bindable", lambda _port: True)

    args = _Args(
        port=20000,
        grpc_port=20010,
        mapping=_dp(4),
        disaggregation_mode="prefill",
        disaggregation_bootstrap_port=20020,
        peer_prefix_port=20030,
        enable_metrics=True,
        metrics_port=20040,
        dist_init_addr="127.0.0.1:20050",
    )
    assert set(rust.TokenSpeedLauncher().listener_ports(args)) == {
        20010,
        20020,
        20030,
        20040,
        20050,
    }

    # Reserved ports are spaced 10 apart (> dp_size=4) so each candidate overlaps
    # exactly one reservation and fails if that single exclusion is missing.
    draws = iter(
        [
            19997,  # 19997..20000 -> collides only with --port (20000)
            20007,  # 20007..20010 -> collides only with --grpc-port (20010)
            20017,  # 20017..20020 -> collides only with --disaggregation-bootstrap-port (20020)
            20027,  # 20027..20030 -> collides only with --peer-prefix-port (20030)
            20037,  # 20037..20040 -> collides only with --metrics-port (20040)
            20047,  # 20047..20050 -> collides only with --dist-init-addr (20050)
            20100,  # clean publisher block 20100..20103
            20008,  # replay collides only with --grpc-port (20010)
            20018,  # replay collides only with --disaggregation-bootstrap-port (20020)
            20028,  # replay collides only with --peer-prefix-port (20030)
            20048,  # replay collides only with --dist-init-addr (20050)
            20102,  # replay collides only with publisher block (20100..20103)
            20200,  # clean replay block 20200..20203
        ]
    )
    monkeypatch.setattr(rust_lifecycle._port_draw, "randrange", lambda _lo, _hi: next(draws))

    applied = rust.default_kv_events_config(args, environ={})
    assert applied is not None
    parsed = json.loads(applied)
    assert parsed["endpoint"] == "tcp://*:20100"
    assert parsed["replay_endpoint"] == "tcp://*:20200"


@pytest.mark.parametrize(
    ("kwargs", "expected"),
    [
        ({"dist_init_addr": "[::1]:29500"}, (29500,)),
        ({"dist_init_addr": "tcp://127.0.0.1:29500"}, (29500,)),
        ({"dist_init_addr": "leader.svc:29500", "node_rank": 0}, (29500,)),
        ({"dist_init_addr": "leader.svc:29500", "node_rank": 1}, ()),
        ({"dist_init_addr": "2001:db8::1"}, ()),
        ({"dist_init_addr": "env://"}, ()),
        ({"dist_init_addr": "127.0.0.1:0"}, ()),
        ({"peer_prefix_port": 7100, "disaggregation_mode": "encode"}, ()),
        ({"peer_prefix_port": 0}, ()),
        ({"peer_prefix_port": 65536}, ()),
        ({"peer_prefix_port": True}, ()),
    ],
)
def test_listener_ports_edge_cases(kwargs, expected):
    assert rust.TokenSpeedLauncher().listener_ports(_Args(**kwargs)) == expected


def test_default_kv_events_config_skips_loopback_bound_port_in_dp_range(monkeypatch):
    """Auto-allocation verifies every port in [base, base + dp_size) is free
    and skips a block when a real loopback listener holds base + 2."""
    _no_model_guard(monkeypatch)
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as holder:
        holder.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        holder.bind(("127.0.0.1", 0))
        holder.listen(1)
        held = int(holder.getsockname()[1])
        # First draw aims [held - 2, held + 1] straight at the live listener;
        # subsequent draws fall back to the real random generator.
        real_randrange = rust_lifecycle._port_draw.randrange
        probed = False

        def scripted_randrange(low: int, high: int) -> int:
            nonlocal probed
            if not probed:
                probed = True
                return held - 2
            return real_randrange(low, high)

        monkeypatch.setattr(rust_lifecycle._port_draw, "randrange", scripted_randrange)
        args = _Args(mapping=_dp(4))
        applied = rust.default_kv_events_config(args, environ={})
        assert applied is not None
        assert probed is True
        parsed = json.loads(applied)
        pub_base = int(parsed["endpoint"].rpartition(":")[2])
        rep_base = int(parsed["replay_endpoint"].rpartition(":")[2])
        assert held not in range(pub_base, pub_base + 4)
        assert held not in range(rep_base, rep_base + 4)
        assert set(range(pub_base, pub_base + 4)).isdisjoint(range(rep_base, rep_base + 4))
        assert all(rust_lifecycle._bindable(p) for p in range(pub_base, pub_base + 4))
        assert all(rust_lifecycle._bindable(p) for p in range(rep_base, rep_base + 4))


def test_default_kv_events_config_single_rank_non_colliding_unchanged(monkeypatch):
    """Single-rank non-colliding launches keep default auto-allocation intact."""
    _no_model_guard(monkeypatch)
    args = _Args(port=50051, mapping=_dp(1))
    applied = rust.default_kv_events_config(args, environ={})
    assert applied is not None
    parsed = json.loads(applied)
    pub_port = int(parsed["endpoint"].rpartition(":")[2])
    rep_port = int(parsed["replay_endpoint"].rpartition(":")[2])
    assert parsed["endpoint"].startswith("tcp://*:")
    assert parsed["replay_endpoint"].startswith("tcp://*:")
    assert pub_port != rep_port
    assert 50051 not in (pub_port, rep_port)


# ---------------------------------------------------------------------------
# Explicit --kv-events-config validation
# ---------------------------------------------------------------------------


def test_explicit_kv_events_dp4_colliding_with_bootstrap_port_fails_fast(monkeypatch):
    """DP=4 with bootstrap_port = kv_port + 2 collides on rank 2 and fails fast;
    DP=1 with the same base is disjoint and allowed; DP=1 on the exact port fails."""
    _no_model_guard(monkeypatch)
    # DP=4 collision: endpoint 20005..20008 hits bootstrap port 20007.
    colliding_dp4 = _Args(
        port=20000,
        mapping=_dp(4),
        disaggregation_mode="prefill",
        disaggregation_bootstrap_port=20007,
        kv_events_config=_kv_cfg(
            enable_kv_cache_events=True, publisher="zmq", endpoint="tcp://*:20005"
        ),
    )
    with pytest.raises(rust_lifecycle.ServicerConfigError) as exc_info:
        rust.default_kv_events_config(colliding_dp4, environ={})
    msg = str(exc_info.value)
    assert "20005..20008" in msg
    assert "20007" in msg
    assert "--disaggregation-bootstrap-port" in msg

    # DP=1 with the same base (20005 vs bootstrap 20007) does NOT collide.
    ok_dp1 = _Args(
        port=20000,
        mapping=_dp(1),
        disaggregation_mode="prefill",
        disaggregation_bootstrap_port=20007,
        kv_events_config=_kv_cfg(
            enable_kv_cache_events=True, publisher="zmq", endpoint="tcp://*:20005"
        ),
    )
    assert rust.default_kv_events_config(ok_dp1, environ={}) is None

    # DP=1 directly on bootstrap port 20007 DOES collide.
    colliding_dp1 = _Args(
        port=20000,
        mapping=_dp(1),
        disaggregation_mode="prefill",
        disaggregation_bootstrap_port=20007,
        kv_events_config=_kv_cfg(
            enable_kv_cache_events=True, publisher="zmq", endpoint="tcp://*:20007"
        ),
    )
    with pytest.raises(rust_lifecycle.ServicerConfigError, match="--disaggregation-bootstrap-port"):
        rust.default_kv_events_config(colliding_dp1, environ={})

    # Decode and plain launches do not bind --disaggregation-bootstrap-port.
    for role in ("decode", "null"):
        non_prefill = _Args(
            port=20000,
            mapping=_dp(4),
            disaggregation_mode=role,
            disaggregation_bootstrap_port=20007,
            kv_events_config=_kv_cfg(
                enable_kv_cache_events=True, publisher="zmq", endpoint="tcp://*:20005"
            ),
        )
        assert rust.default_kv_events_config(non_prefill, environ={}) is None


@pytest.mark.parametrize(
    ("args_kwargs", "cfg_kwargs", "exclude", "expected_text"),
    [
        (
            {"port": 20008, "mapping": _dp(4)},
            {"enable_kv_cache_events": True, "endpoint": "tcp://*:20005"},
            (),
            "--port",
        ),
        (
            {"port": 50051, "grpc_port": 20006, "mapping": _dp(4)},
            {"enable_kv_cache_events": True, "endpoint": "tcp://*:20005"},
            (),
            "--grpc-port",
        ),
        (
            {"port": 50051, "peer_prefix_port": 20006, "mapping": _dp(4)},
            {"enable_kv_cache_events": True, "endpoint": "tcp://*:20005"},
            (),
            "--peer-prefix-port",
        ),
        (
            {"port": 50051, "enable_metrics": True, "metrics_port": 20007, "mapping": _dp(4)},
            {"enable_kv_cache_events": True, "endpoint": "tcp://*:20005"},
            (),
            "--metrics-port",
        ),
        (
            {"port": 50051, "dist_init_addr": "127.0.0.1:20005", "mapping": _dp(4)},
            {"enable_kv_cache_events": True, "endpoint": "tcp://*:20005"},
            (),
            "--dist-init-addr",
        ),
        (
            {"port": 50051, "dist_init_addr": "[::1]:20008", "mapping": _dp(4)},
            {"enable_kv_cache_events": True, "endpoint": "tcp://[::]:20005"},
            (),
            "--dist-init-addr",
        ),
        (
            {"port": 50051, "mapping": _dp(4)},
            {"enable_kv_cache_events": True, "endpoint": "tcp://*:20005"},
            (20007,),
            r"20007.*SMG_TOKENSPEED_SERVICER_HANDSHAKE_PORT / --servicer-metrics-port",
        ),
        (
            {
                "port": 50051,
                "mapping": _dp(4),
                "disaggregation_mode": "prefill",
                "disaggregation_bootstrap_port": 20012,
            },
            {
                "enable_kv_cache_events": True,
                "endpoint": "tcp://*:20100",
                "replay_endpoint": "tcp://*:20010",
            },
            (),
            "replay_endpoint",
        ),
        (
            {
                "port": 50051,
                "mapping": _dp(4),
                "disaggregation_mode": "prefill",
                "disaggregation_bootstrap_port": 5559,
            },
            {"enable_kv_cache_events": True},
            (),
            "5559",
        ),
    ],
    ids=[
        "port",
        "grpc-port",
        "peer-prefix-port",
        "engine-metrics-port",
        "dist-init-ipv4",
        "dist-init-ipv6",
        "caller-exclude",
        "replay-bootstrap",
        "implicit-default-5557",
    ],
)
def test_explicit_kv_events_colliding_with_each_reserved_port_kind(
    monkeypatch, args_kwargs, cfg_kwargs, exclude, expected_text
):
    _no_model_guard(monkeypatch)
    args = _Args(kv_events_config=_kv_cfg(**cfg_kwargs), **args_kwargs)
    with pytest.raises(rust_lifecycle.ServicerConfigError, match=expected_text):
        rust.default_kv_events_config(args, environ={rust.KV_EVENTS_ENV: "0"}, exclude=exclude)


def test_explicit_kv_events_endpoint_and_replay_overlap_and_port_overflow(monkeypatch):
    _no_model_guard(monkeypatch)
    # Publisher 20005..20008 overlaps replay 20007..20010 on [20007, 20008].
    overlap = _Args(
        mapping=_dp(4),
        kv_events_config=_kv_cfg(
            enable_kv_cache_events=True,
            endpoint="tcp://*:20005",
            replay_endpoint="tcp://*:20007",
        ),
    )
    with pytest.raises(rust_lifecycle.ServicerConfigError, match=r"\[20007, 20008\]"):
        rust.default_kv_events_config(overlap, environ={})

    # Adjacent disjoint blocks 20005..20008 and 20009..20012 pass cleanly.
    disjoint = _Args(
        mapping=_dp(4),
        kv_events_config=_kv_cfg(
            enable_kv_cache_events=True,
            endpoint="tcp://*:20005",
            replay_endpoint="tcp://*:20009",
        ),
    )
    assert rust.default_kv_events_config(disjoint, environ={}) is None

    # Port overflow above 65535 on endpoint or replay_endpoint.
    overflow_pub = _Args(
        mapping=_dp(4),
        kv_events_config=_kv_cfg(enable_kv_cache_events=True, endpoint="tcp://*:65534"),
    )
    with pytest.raises(rust_lifecycle.ServicerConfigError, match="65534..65537"):
        rust.default_kv_events_config(overflow_pub, environ={})

    overflow_rep = _Args(
        mapping=_dp(2),
        kv_events_config=_kv_cfg(
            enable_kv_cache_events=True,
            endpoint="tcp://*:20000",
            replay_endpoint="tcp://*:65535",
        ),
    )
    with pytest.raises(rust_lifecycle.ServicerConfigError, match="65535..65536"):
        rust.default_kv_events_config(overflow_rep, environ={})


@pytest.mark.parametrize(
    ("dp_size", "cfg_kwargs", "expected_field"),
    [
        (1, {"enable_kv_cache_events": True, "endpoint": "tcp://*:65536"}, "endpoint"),
        (
            1,
            {
                "enable_kv_cache_events": True,
                "endpoint": "tcp://*:20000",
                "replay_endpoint": "tcp://*:70000",
            },
            "replay_endpoint",
        ),
        (1, {"enable_kv_cache_events": True, "endpoint": "tcp://[::]:65536"}, "endpoint"),
        (1, {"enable_kv_cache_events": True, "endpoint": "tcp://*:-1"}, "endpoint"),
        (1, {"enable_kv_cache_events": True, "endpoint": f"tcp://*:{'9' * 70}"}, "endpoint"),
        (4, {"enable_kv_cache_events": True, "endpoint": "tcp://*:65536"}, "endpoint"),
    ],
    ids=[
        "dp1-endpoint-65536",
        "dp1-replay-70000",
        "dp1-ipv6-65536",
        "dp1-negative-port",
        "dp1-oversized-digits",
        "dp4-endpoint-65536",
    ],
)
def test_explicit_kv_events_rejects_out_of_range_numeric_tcp_bases(
    monkeypatch, dp_size, cfg_kwargs, expected_field
):
    """Explicit numeric TCP base ports outside 0..65535 fail fast for both
    endpoint and replay_endpoint, including at DP=1."""
    _no_model_guard(monkeypatch)
    args = _Args(mapping=_dp(dp_size), kv_events_config=_kv_cfg(**cfg_kwargs))
    with pytest.raises(rust_lifecycle.ServicerConfigError, match=expected_field):
        rust.default_kv_events_config(args, environ={})


def test_explicit_kv_events_boundary_port_65535_and_wildcard_at_dp1(monkeypatch):
    """At DP=1, port 65535 on endpoint or replay_endpoint and non-numeric ZMQ
    wildcard ports pass cleanly without false rejection."""
    _no_model_guard(monkeypatch)
    for cfg in (
        _kv_cfg(enable_kv_cache_events=True, endpoint="tcp://*:65535"),
        _kv_cfg(
            enable_kv_cache_events=True,
            endpoint="tcp://*:20000",
            replay_endpoint="tcp://*:65535",
        ),
        _kv_cfg(enable_kv_cache_events=True, endpoint="tcp://*:*", replay_endpoint="tcp://*:*"),
    ):
        assert (
            rust.default_kv_events_config(_Args(mapping=_dp(1), kv_events_config=cfg), environ={})
            is None
        )


def test_quiet_log_is_silent_logger_with_full_interface(monkeypatch, caplog):
    """_QUIET_LOG implements the full logging.Logger API without emitting."""
    assert isinstance(kv_events._QUIET_LOG, logging.Logger)
    monkeypatch.setattr(
        kv_events._QUIET_LOG,
        "handlers",
        [*kv_events._QUIET_LOG.handlers, caplog.handler],
    )
    with caplog.at_level(logging.DEBUG):
        kv_events._QUIET_LOG.debug("d")
        kv_events._QUIET_LOG.info("i")
        kv_events._QUIET_LOG.warning("w")
        kv_events._QUIET_LOG.error("e")
        kv_events._QUIET_LOG.critical("c")
        cfg = _kv_cfg(enable_kv_cache_events=True, endpoint="tcp://*:20005")
        resolved = kv_events.resolve_kv_events_config(_Args(kv_events_config=cfg), log=False)
    assert resolved is not None and resolved.endpoint == "tcp://*:20005"
    assert caplog.records == []
    assert not kv_events._QUIET_LOG.isEnabledFor(logging.CRITICAL)


@pytest.mark.parametrize(
    "cfg",
    [
        _kv_cfg(
            enable_kv_cache_events=True,
            endpoint="ipc:///tmp/tokenspeed-kv.sock",
            replay_endpoint="ipc:///tmp/tokenspeed-kv-rep.sock",
        ),
        _kv_cfg(enable_kv_cache_events=True, endpoint="inproc://tokenspeed-kv"),
        _kv_cfg(enable_kv_cache_events=True, endpoint="tcp://*:0", replay_endpoint="tcp://*:0"),
        _kv_cfg(enable_kv_cache_events=False, endpoint="tcp://*:20007"),
        _kv_cfg(enable_kv_cache_events=True, publisher="null", endpoint="tcp://*:20007"),
    ],
    ids=["ipc", "inproc", "ephemeral-port-0", "disabled", "non-zmq"],
)
def test_explicit_kv_events_non_tcp_ipc_ephemeral_and_disabled_left_untouched(
    monkeypatch, caplog, cfg
):
    """Non-TCP / IPC / ephemeral / disabled explicit configs are left untouched
    with no error and no duplicate KV-events enabled log."""
    _no_model_guard(monkeypatch)
    args = _Args(
        port=20007,
        mapping=_dp(4),
        disaggregation_mode="prefill",
        disaggregation_bootstrap_port=20007,
        kv_events_config=cfg,
    )
    with caplog.at_level(logging.INFO):
        assert rust.default_kv_events_config(args, environ={}) is None
    assert args.kv_events_config == cfg
    assert "TokenSpeed KV events enabled:" not in caplog.text


def test_explicit_kv_events_encode_and_follower_dist_init_not_rejected(monkeypatch):
    """Encode workers run no KV publisher and follower nodes (node_rank > 0) do
    not bind --dist-init-addr locally."""
    _no_model_guard(monkeypatch)
    encode = _Args(
        port=20007,
        mapping=_dp(4),
        disaggregation_mode="encode",
        disaggregation_bootstrap_port=20007,
        kv_events_config=_kv_cfg(enable_kv_cache_events=True, endpoint="tcp://*:20005"),
    )
    assert rust.TokenSpeedLauncher().kv_events_default(encode) is None
    assert rust.default_kv_events_config(encode, environ={}) is None

    follower = _Args(
        port=50051,
        mapping=_dp(4),
        dist_init_addr="leader.svc:20007",
        node_rank=1,
        kv_events_config=_kv_cfg(enable_kv_cache_events=True, endpoint="tcp://*:20005"),
    )
    assert rust.default_kv_events_config(follower, environ={}) is None


# ---------------------------------------------------------------------------
# End-to-end launcher integration: Rust serve_rust and Python serve_grpc
# ---------------------------------------------------------------------------


def test_serve_rust_rejects_colliding_explicit_kv_events_before_server_bind(monkeypatch, tmp_path):
    """On the Rust servicer path, colliding explicit DP KV-event ports fail fast
    before the gRPC server binds, before ModelConfig loads, and before ranks launch."""
    built: list[object] = []

    class FakeServer:
        def __init__(self, **kwargs):
            built.append(kwargs)

    fake_mod = ModuleType("smg.servicer")
    fake_mod.TokenSpeedGrpcServer = FakeServer  # type: ignore[attr-defined]
    fake_mod.init_servicer_tracing = lambda: None  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "smg", ModuleType("smg"))
    monkeypatch.setitem(sys.modules, "smg.servicer", fake_mod)
    monkeypatch.delenv(rust.KV_EVENTS_ENV, raising=False)
    monkeypatch.delenv(rust.HANDSHAKE_PORT_ENV, raising=False)
    monkeypatch.delenv(rust.METRICS_PORT_ENV, raising=False)
    monkeypatch.setenv(rust.WARMUP_ENV, "off")
    monkeypatch.setattr(rust_lifecycle, "default_socket_dir", lambda: str(tmp_path / "sockets"))
    monkeypatch.setattr(
        rust,
        "_model_config",
        lambda _args: pytest.fail("ModelConfig must not load on invalid KV-events ports"),
    )
    monkeypatch.setattr(
        rust,
        "launch_scheduler_ranks",
        lambda _args: pytest.fail("scheduler must not launch on invalid KV-events ports"),
    )

    # 1. Collision with --disaggregation-bootstrap-port
    args = _Args(
        port=20000,
        mapping=_dp(4),
        disaggregation_mode="prefill",
        disaggregation_bootstrap_port=20007,
        kv_events_config=_kv_cfg(enable_kv_cache_events=True, endpoint="tcp://*:20005"),
    )
    with pytest.raises(rust_lifecycle.ServicerConfigError, match="--disaggregation-bootstrap-port"):
        asyncio.run(rust.serve_rust(args))
    assert built == []

    # 2. Collision with explicit servicer handshake port knob
    monkeypatch.setenv(rust.HANDSHAKE_PORT_ENV, "20008")
    plain_args = _Args(
        port=20000,
        mapping=_dp(4),
        kv_events_config=_kv_cfg(enable_kv_cache_events=True, endpoint="tcp://*:20005"),
    )
    with pytest.raises(
        rust_lifecycle.ServicerConfigError,
        match=rf"20008.*{rust.HANDSHAKE_PORT_ENV}",
    ):
        asyncio.run(rust.serve_rust(plain_args))
    assert built == []

    # 3. Collision with --servicer-metrics-port / SMG_TOKENSPEED_SERVICER_METRICS_PORT
    monkeypatch.delenv(rust.HANDSHAKE_PORT_ENV, raising=False)
    monkeypatch.setenv(rust.METRICS_PORT_ENV, "20006")
    with pytest.raises(
        rust_lifecycle.ServicerConfigError,
        match=rf"20006.*{rust.METRICS_PORT_FLAG}",
    ):
        asyncio.run(rust.serve_rust(plain_args))
    assert built == []


def test_serve_rust_auto_allocates_excluding_all_reserved_launch_ports(monkeypatch, tmp_path):
    """End-to-end through serve_rust: both KV-event and handshake draws receive
    peer_prefix_port, dist_init_addr, bootstrap_port, metrics_port, and grpc_port."""
    kv_excludes: list[set[int | None]] = []
    handshake_excludes: list[set[int | None]] = []

    def fake_kv_pair(ranks=1, exclude=()):
        assert ranks == 4
        kv_excludes.append(set(exclude))
        return "tcp://*:29200", "tcp://*:29300"

    def fake_free_port(exclude=()):
        handshake_excludes.append(set(exclude))
        return 24321

    class FakeServer:
        def __init__(self, **kwargs):
            self.address = kwargs["bind_address"]

        def set_ready(self, _ready: bool) -> None:
            pass

    fake_mod = ModuleType("smg.servicer")
    fake_mod.TokenSpeedGrpcServer = FakeServer  # type: ignore[attr-defined]
    fake_mod.init_servicer_tracing = lambda: None  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "smg", ModuleType("smg"))
    monkeypatch.setitem(sys.modules, "smg.servicer", fake_mod)
    monkeypatch.delenv(rust.KV_EVENTS_ENV, raising=False)
    monkeypatch.delenv(rust.HANDSHAKE_PORT_ENV, raising=False)
    monkeypatch.delenv(rust.METRICS_PORT_ENV, raising=False)
    monkeypatch.setenv(rust.WARMUP_ENV, "off")
    monkeypatch.setattr(rust_lifecycle, "_free_kv_events_endpoint_pair", fake_kv_pair)
    monkeypatch.setattr(rust_lifecycle, "free_port", fake_free_port)
    monkeypatch.setattr(rust_lifecycle, "default_socket_dir", lambda: str(tmp_path / "sockets"))
    monkeypatch.setattr(rust, "_model_config", lambda _args: SimpleNamespace(hf_config=None))
    monkeypatch.setattr(rust, "kv_events_unpublishable", lambda _args, _mc=None: None)
    monkeypatch.setattr(rust, "model_facts", lambda args, _mc=None: {"model_path": args.model})
    monkeypatch.setattr(
        rust,
        "server_facts",
        lambda _args, **_: {
            "server_args_json": "{}",
            "data_parallel_size": 4,
            "kv_events_endpoint": "tcp://*:29200",
            "kv_events_replay_endpoint": "tcp://*:29300",
        },
    )
    monkeypatch.setattr(rust, "tokenizer_dir_for", lambda _args: str(tmp_path))
    monkeypatch.setattr(rust, "prefill_bootstrap_server_is_the_launchers", lambda _args: False)
    monkeypatch.setattr(rust, "kv_bootstrap_server", lambda _args: None)
    monkeypatch.setattr(rust, "launch_scheduler_ranks", lambda _headless: "engine-handle")

    async def fake_supervise(*_args, **_kwargs):
        return 0

    monkeypatch.setattr(rust_lifecycle, "supervise", fake_supervise)

    args = _Args(
        port=20001,
        grpc_port=20002,
        mapping=_dp(4),
        disaggregation_mode="prefill",
        disaggregation_bootstrap_port=20007,
        peer_prefix_port=20010,
        enable_metrics=True,
        metrics_port=20020,
        dist_init_addr="127.0.0.1:20030",
    )
    assert asyncio.run(rust.serve_rust(args)) == 0
    expected = {20001, 20002, 20007, 20010, 20020, 20030}
    assert len(kv_excludes) == 1 and expected <= kv_excludes[0]
    assert len(handshake_excludes) == 1 and expected <= handshake_excludes[0]


def test_serve_grpc_python_path_rejects_colliding_explicit_kv_events_with_exit_2(
    monkeypatch, caplog
):
    """On the Python servicer path, colliding explicit DP KV-event ports exit 2
    with one named ERROR line before launching the engine."""

    def _module(name: str, **attrs: object) -> ModuleType:
        mod = ModuleType(name)
        for key, value in attrs.items():
            setattr(mod, key, value)
        return mod

    launched = Mock()
    stubs = {
        "grpc": _module("grpc", aio=SimpleNamespace(server=Mock()), insecure_channel=Mock()),
        "grpc_health": _module("grpc_health"),
        "grpc_health.v1": _module(
            "grpc_health.v1",
            health_pb2_grpc=SimpleNamespace(add_HealthServicer_to_server=Mock()),
        ),
        "grpc_reflection": _module("grpc_reflection"),
        "grpc_reflection.v1alpha": _module(
            "grpc_reflection.v1alpha",
            reflection=SimpleNamespace(SERVICE_NAME="reflection", enable_server_reflection=Mock()),
        ),
        "smg_grpc_proto": _module(
            "smg_grpc_proto",
            tokenspeed_scheduler_pb2_grpc=SimpleNamespace(
                add_TokenSpeedSchedulerServicer_to_server=Mock(),
                TokenSpeedSchedulerStub=Mock(),
            ),
        ),
        "smg_grpc_proto.generated": _module(
            "smg_grpc_proto.generated",
            tokenspeed_scheduler_pb2=SimpleNamespace(
                DESCRIPTOR=SimpleNamespace(services_by_name={}),
                GenerateResponse=object,
            ),
        ),
        "tokenspeed": _module("tokenspeed"),
        "tokenspeed.runtime": _module("tokenspeed.runtime"),
        "tokenspeed.runtime.utils": _module("tokenspeed.runtime.utils"),
        "tokenspeed.runtime.utils.server_args": _module(
            "tokenspeed.runtime.utils.server_args", ServerArgs=_Args
        ),
        "smg_grpc_servicer.tokenspeed.health_servicer": _module(
            "smg_grpc_servicer.tokenspeed.health_servicer",
            TokenSpeedHealthServicer=Mock(),
        ),
        "smg_grpc_servicer.tokenspeed.scheduler_launcher": _module(
            "smg_grpc_servicer.tokenspeed.scheduler_launcher",
            launch_engine=launched,
        ),
        "smg_grpc_servicer.tokenspeed.servicer": _module(
            "smg_grpc_servicer.tokenspeed.servicer",
            TokenSpeedSchedulerServicer=Mock(),
        ),
    }
    for name, mod in stubs.items():
        monkeypatch.setitem(sys.modules, name, mod)
    path = Path(__file__).parents[1] / "smg_grpc_servicer" / "tokenspeed" / "server.py"
    spec = importlib.util.spec_from_file_location("test_ts_kv_ports_server", path)
    assert spec is not None and spec.loader is not None
    server_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(server_mod)

    args = _Args(
        port=20000,
        mapping=_dp(4),
        disaggregation_mode="prefill",
        disaggregation_bootstrap_port=20007,
        kv_events_config=_kv_cfg(enable_kv_cache_events=True, endpoint="tcp://*:20005"),
    )
    caplog.set_level(logging.ERROR)
    with pytest.raises(SystemExit) as raised:
        asyncio.run(server_mod.serve_grpc(args))
    assert raised.value.code == 2
    assert "--disaggregation-bootstrap-port" in caplog.text
    assert "20007" in caplog.text
    launched.assert_not_called()

    # Also verify serve_grpc forwards peer_prefix_port, metrics_port, and dist_init_addr.
    seen_exclude: list[set[int | None]] = []

    def record_exclude(_args, exclude=()):
        seen_exclude.append(set(exclude))
        raise rust_lifecycle.ServicerConfigError("stop after capture")

    monkeypatch.setattr(server_mod, "default_kv_events_config", record_exclude)
    extra_args = _Args(
        port=20000,
        disaggregation_mode="prefill",
        disaggregation_bootstrap_port=20007,
        peer_prefix_port=20010,
        enable_metrics=True,
        metrics_port=20020,
        dist_init_addr="127.0.0.1:20030",
        grpc_port=20040,
    )
    with pytest.raises(SystemExit):
        asyncio.run(server_mod.serve_grpc(extra_args))
    assert seen_exclude == [{20007, 20010, 20020, 20030, 20040}]
