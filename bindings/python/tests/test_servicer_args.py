"""The three engine servicer classes take the servicer's own arguments the same way.

What every servicer starts with, whichever engine it serves (the listener, the
engines' IPC base and handshake endpoints, the engine count, the tokenizer
directory, the two start-up bounds and the engine-silence bound), is one block
in the Rust crate; each
class adds the model facts its engine advertises. These tests pin the three
constructors to that block: the same parameter names and defaults, the same
refusal with the same message for a bad value, before anything is bound or
dialled, and a start and stop on the block alone.
"""

from __future__ import annotations

import inspect

import pytest
from smg.servicer import SglangGrpcServer, TokenSpeedGrpcServer, VllmGrpcServer

SERVERS = [VllmGrpcServer, TokenSpeedGrpcServer, SglangGrpcServer]


def test_sglang_native_media_requires_tokenizer_before_starting():
    """Reject native preprocessing without a tokenizer before starting a server."""
    with pytest.raises(ValueError, match="requires tokenizer_dir"):
        SglangGrpcServer(
            **GOOD,
            smg_media_processor={"model_dir": "/nonexistent/model", "model_id": "model"},
        )


def test_sglang_native_media_refuses_overflowing_concurrency_before_loading():
    """Reject semaphore overflow before attempting model loading."""
    with pytest.raises(ValueError, match="exceeds the semaphore limit"):
        SglangGrpcServer(
            **GOOD,
            smg_media_processor={
                "model_dir": "/nonexistent/model",
                "model_id": "model",
                "max_inflight": 2**63,
            },
        )


# The servicer's own parameters and the default every constructor gives them
# (``inspect.Parameter.empty``: required).
SHARED_DEFAULTS = {
    "bind_address": inspect.Parameter.empty,
    "ipc_base_url": inspect.Parameter.empty,
    "handshake_address": inspect.Parameter.empty,
    "engine_count": 1,
    "tokenizer_dir": None,
    "engine_startup_timeout_secs": None,
    "engine_startup_ceiling_secs": None,
    "engine_silence_timeout_secs": None,
    "engine_prefill_tokens_per_sec": None,
    "metrics_bind_address": None,
    "warmup_nonce": None,
    "tls": None,
}
# A call that passes the servicer's block and a model path only. The bad values
# below are refused before anything is bound or dialled, so the endpoints need
# not exist.
GOOD = {
    "bind_address": "127.0.0.1:0",
    "ipc_base_url": "ipc:///nonexistent/engine",
    "handshake_address": "ipc:///nonexistent/handshake",
    "model_path": "/nonexistent/model",
}
# The listener's TLS as the ``tls`` keyword takes it. The files need not
# exist for a refusal: the settings are checked before anything is read.
TLS = {
    "cert_path": "/nonexistent/chain.pem",
    "key_path": "/nonexistent/key.pem",
    "ca_cert_paths": ["/nonexistent/roots.pem"],
    "callers": [("spiffe://example/router", ["/vllm.grpc.engine.VllmEngine/Generate"])],
}
REFUSED = [
    ("bind_address", "nope", "invalid servicer config: bind_address must be host:port"),
    (
        "ipc_base_url",
        "/nonexistent/engine",
        "invalid servicer config: ipc_base_url must be ipc://<path> or tcp://<host>:<port>",
    ),
    (
        "ipc_base_url",
        "tcp://10.0.0.5:13345",
        "invalid servicer config: handshake_address must match tcp:// ipc_base_url",
    ),
    (
        "handshake_address",
        "udp://127.0.0.1:1",
        "invalid servicer config: handshake_address must be tcp://host:port or ipc://<path>",
    ),
    ("engine_count", 0, "invalid servicer config: engine_count must be positive"),
    (
        "engine_startup_timeout_secs",
        -1.0,
        "engine_startup_timeout_secs must be positive, got -1",
    ),
    (
        "engine_startup_ceiling_secs",
        -1.0,
        "engine_startup_ceiling_secs must be positive, or 0 for no ceiling, got -1",
    ),
    (
        "engine_silence_timeout_secs",
        0.0,
        "engine_silence_timeout_secs must be positive, got 0",
    ),
    (
        "engine_prefill_tokens_per_sec",
        -1,
        "engine_prefill_tokens_per_sec must be 0 or more, got -1",
    ),
    (
        "metrics_bind_address",
        "nope",
        "invalid servicer config: metrics_bind_address must be host:port",
    ),
    (
        "warmup_nonce",
        "a-b",
        "invalid servicer config: warmup_nonce must be ASCII letters and digits",
    ),
    (
        "tls",
        {**TLS, "callers": []},
        "invalid servicer config: tls.callers must name at least one client",
    ),
    (
        "tls",
        {**TLS, "callers": [("spiffe://example/router", ["Generate"])]},
        'invalid servicer config: tls.callers: "spiffe://example/router": "Generate" is no '
        "full method name (/package.Service/Method)",
    ),
]


def class_name(cls: type) -> str:
    return cls.__name__


@pytest.mark.parametrize("server", SERVERS, ids=class_name)
def test_every_class_takes_the_servicers_parameters_under_one_name_and_default(server):
    parameters = inspect.signature(server).parameters
    assert {name: parameters[name].default for name in SHARED_DEFAULTS} == SHARED_DEFAULTS
    # The positional ones come first, in one order.
    assert list(parameters)[:4] == [
        "bind_address",
        "ipc_base_url",
        "handshake_address",
        "model_path",
    ]


@pytest.mark.parametrize("server", SERVERS, ids=class_name)
@pytest.mark.parametrize(("name", "value", "message"), REFUSED, ids=[case[0] for case in REFUSED])
def test_a_bad_servicer_argument_is_refused_with_one_message_by_every_class(
    server, name, value, message
):
    with pytest.raises(ValueError) as refused:
        server(**{**GOOD, name: value})
    assert str(refused.value) == message


@pytest.mark.parametrize("server", SERVERS, ids=class_name)
def test_every_class_starts_and_stops_on_the_servicers_block_alone(server, tmp_path):
    """All bindings expose an empty request count before and during drain."""
    # The listener is bound and the engine's handshake endpoint opened under
    # the test's own directory; no engine dials in, and ``stop`` ends the wait.
    started = server(
        "127.0.0.1:0",
        f"ipc://{tmp_path}/engine",
        f"ipc://{tmp_path}/handshake",
        "/nonexistent/model",
        engine_startup_timeout_secs=60.0,
    )
    try:
        host, port = started.address.rsplit(":", 1)
        assert host == "127.0.0.1"
        assert int(port) > 0
        assert started.running
        assert not started.engine_ready
        assert started.active_requests == 0
        assert started.metrics_address is None
        started.set_serving(False)
        assert started.active_requests == 0
    finally:
        started.stop(timeout_secs=5.0)
    assert not started.running


@pytest.mark.parametrize("server", SERVERS, ids=class_name)
def test_every_class_serves_metrics_when_asked(server, tmp_path):
    """With ``metrics_bind_address`` every class binds a metrics listener
    beside the gRPC one and reports where; ``stop`` closes both."""
    import urllib.request

    started = server(
        "127.0.0.1:0",
        f"ipc://{tmp_path}/engine",
        f"ipc://{tmp_path}/handshake",
        "/nonexistent/model",
        engine_startup_timeout_secs=60.0,
        metrics_bind_address="127.0.0.1:0",
    )
    try:
        address = started.metrics_address
        assert address is not None and address != started.address
        with urllib.request.urlopen(f"http://{address}/metrics", timeout=10) as response:
            body = response.read().decode()
        assert response.status == 200
        assert "smg_servicer_state{" in body
        assert 'state="starting"} 1' in body
    finally:
        started.stop(timeout_secs=5.0)
    assert not started.running


@pytest.mark.parametrize(
    ("parallel_config", "engine_count", "message"),
    [
        (
            {
                "data_parallel_master_ip": "   ",
                "data_parallel_master_port": 31005,
                "data_parallel_size": 2,
            },
            2,
            "parallel_config data_parallel_master_ip must not be empty",
        ),
        (
            {
                "data_parallel_master_ip": "10.0.0.5",
                "data_parallel_master_port": 0,
                "data_parallel_size": 2,
            },
            2,
            "parallel_config data_parallel_master_port must be 1..65535, got 0",
        ),
        (
            {
                "data_parallel_master_ip": "10.0.0.5",
                "data_parallel_master_port": 65536,
                "data_parallel_size": 2,
            },
            2,
            "parallel_config data_parallel_master_port must be 1..65535, got 65536",
        ),
        (
            {
                "data_parallel_master_ip": "10.0.0.5",
                "data_parallel_master_port": -1,
                "data_parallel_size": 2,
            },
            2,
            "parallel_config data_parallel_master_port must be 1..65535, got -1",
        ),
        (
            {
                "data_parallel_master_ip": "10.0.0.5",
                "data_parallel_master_port": 31005,
                "data_parallel_size": 4,
            },
            2,
            "parallel_config data_parallel_size (4) must match engine_count (2)",
        ),
        (
            {
                "data_parallel_master_ip": "10.0.0.5",
                "data_parallel_master_port": 31005,
                "data_parallel_size": -1,
            },
            2,
            "parallel_config data_parallel_size (-1) must match engine_count (2)",
        ),
        (
            {
                "data_parallel_master_ip": "10.0.0.5",
                "data_parallel_master_port": 31005,
                "_data_parallel_master_port_list": [],
                "data_parallel_size": 2,
            },
            2,
            "parallel_config _data_parallel_master_port_list must not be empty",
        ),
        (
            {
                "data_parallel_master_ip": "10.0.0.5",
                "data_parallel_master_port": 31005,
                "_data_parallel_master_port_list": [31001, 0],
                "data_parallel_size": 2,
            },
            2,
            "parallel_config _data_parallel_master_port_list ports must be 1..65535, got 0",
        ),
        (
            {
                "data_parallel_master_ip": "10.0.0.5",
                "data_parallel_master_port": 31005,
                "_data_parallel_master_port_list": [31001, 65536],
                "data_parallel_size": 2,
            },
            2,
            "parallel_config _data_parallel_master_port_list ports must be 1..65535, got 65536",
        ),
        (
            {
                "data_parallel_master_ip": "10.0.0.5",
                "data_parallel_master_port": 31005,
                "_data_parallel_master_port_list": [-1],
                "data_parallel_size": 2,
            },
            2,
            "parallel_config _data_parallel_master_port_list ports must be 1..65535, got -1",
        ),
        (
            {
                "data_parallel_master_ip": "10.0.0.5",
                "data_parallel_master_port": 31005,
                "_coord_store_port": 65536,
                "data_parallel_size": 2,
            },
            2,
            "parallel_config _coord_store_port must be 0..65535, got 65536",
        ),
        (
            {
                "data_parallel_master_ip": "10.0.0.5",
                "data_parallel_master_port": 31005,
                "_coord_store_port": -1,
                "data_parallel_size": 2,
            },
            2,
            "parallel_config _coord_store_port must be 0..65535, got -1",
        ),
        (
            {
                "data_parallel_master_ip": "10.0.0.5",
                "data_parallel_master_port": 2**70,
                "data_parallel_size": 2,
            },
            2,
            f"parallel_config data_parallel_master_port must be 1..65535, got {2**70}",
        ),
        (
            {
                "data_parallel_master_ip": "10.0.0.5",
                "data_parallel_master_port": 31005,
                "_data_parallel_master_port_list": [31001, 2**70],
                "data_parallel_size": 2,
            },
            2,
            f"parallel_config _data_parallel_master_port_list ports must be 1..65535, got {2**70}",
        ),
        (
            {
                "data_parallel_master_ip": "10.0.0.5",
                "data_parallel_master_port": 31005,
                "_coord_store_port": 2**70,
                "data_parallel_size": 2,
            },
            2,
            f"parallel_config _coord_store_port must be 0..65535, got {2**70}",
        ),
        (
            {
                "data_parallel_master_ip": "10.0.0.5",
                "data_parallel_master_port": 31005,
                "data_parallel_size": 2**70,
            },
            2,
            f"parallel_config data_parallel_size ({2**70}) must match engine_count (2)",
        ),
    ],
)
def test_vllm_parallel_config_refuses_invalid_rendezvous(parallel_config, engine_count, message):
    """Invalid DP rendezvous fields are refused with the offending field name."""
    with pytest.raises(ValueError) as refused:
        VllmGrpcServer(**GOOD, engine_count=engine_count, parallel_config=parallel_config)
    assert str(refused.value) == message


@pytest.mark.parametrize(
    ("parallel_config", "message"),
    [
        (
            {
                "data_parallel_master_ip": "10.0.0.5",
                "data_parallel_master_port": "31005",
                "data_parallel_size": 2,
            },
            "parallel_config data_parallel_master_port must be an int, got str",
        ),
        (
            {
                "data_parallel_master_ip": "10.0.0.5",
                "data_parallel_master_port": True,
                "data_parallel_size": 2,
            },
            "parallel_config data_parallel_master_port must be an int, got bool",
        ),
        (
            {
                "data_parallel_master_ip": "10.0.0.5",
                "data_parallel_master_port": 31005,
                "_data_parallel_master_port_list": [31001, "31002"],
                "data_parallel_size": 2,
            },
            "parallel_config _data_parallel_master_port_list entry must be an int, got str",
        ),
        (
            {
                "data_parallel_master_ip": "10.0.0.5",
                "data_parallel_master_port": 31005,
                "_coord_store_port": False,
                "data_parallel_size": 2,
            },
            "parallel_config _coord_store_port must be an int, got bool",
        ),
        (
            {
                "data_parallel_master_ip": "10.0.0.5",
                "data_parallel_master_port": 31005,
                "data_parallel_size": True,
            },
            "parallel_config data_parallel_size must be an int, got bool",
        ),
    ],
)
def test_vllm_parallel_config_refuses_non_int_and_bool_fields(parallel_config, message):
    """Non-int and bool values in numeric DP rendezvous fields raise a
    field-named TypeError."""
    with pytest.raises(TypeError) as refused:
        VllmGrpcServer(**GOOD, engine_count=2, parallel_config=parallel_config)
    assert str(refused.value) == message


def test_vllm_parallel_config_accepts_minimal_and_full_rendezvous(tmp_path):
    """Both the minimal 3-field rendezvous (older vLLM) and the full 5-field
    rendezvous (with `_coord_store_port=0`) start cleanly."""
    for idx, parallel_config in enumerate(
        (
            {
                "data_parallel_master_ip": "10.0.0.5",
                "data_parallel_master_port": 31005,
                "data_parallel_size": 2,
            },
            {
                "data_parallel_master_ip": "10.0.0.5",
                "data_parallel_master_port": 31005,
                "_data_parallel_master_port_list": [31001, 31002],
                "_coord_store_port": 0,
                "data_parallel_size": 2,
            },
        )
    ):
        case_dir = tmp_path / f"case-{idx}"
        case_dir.mkdir()
        started = VllmGrpcServer(
            "127.0.0.1:0",
            f"ipc://{case_dir}/engine",
            f"ipc://{case_dir}/handshake",
            "/nonexistent/model",
            engine_count=2,
            parallel_config=parallel_config,
            engine_startup_timeout_secs=60.0,
        )
        try:
            assert started.running
        finally:
            started.stop(timeout_secs=5.0)


@pytest.mark.parametrize("server", SERVERS, ids=class_name)
def test_every_class_takes_the_listeners_tls(server):
    """The ``tls`` keyword reaches the servicer's settings: a mapping without a
    part the listener needs is refused by its key, the engine's wire must stay
    on the host under TLS, and a whole one goes on to read its files."""
    with pytest.raises((KeyError, TypeError), match="callers"):
        server(**GOOD, tls={name: value for name, value in TLS.items() if name != "callers"})
    with pytest.raises(ValueError) as refused:
        server(
            **{
                **GOOD,
                "ipc_base_url": "tcp://10.0.0.5:13345",
                "handshake_address": "tcp://10.0.0.5:13345",
            },
            tls=TLS,
        )
    assert str(refused.value) == (
        "invalid servicer config: ipc_base_url must be ipc://<path> or a loopback tcp:// "
        "address when the servicer serves under TLS: the engine's wire is plain text"
    )
    # A whole mapping passes the settings' checks; the start then reads the
    # files, which are not there.
    with pytest.raises(RuntimeError, match="the TLS files of the gRPC listener"):
        server(**GOOD, tls={**TLS, "deny_list_path": None, "allow_list_path": None})
