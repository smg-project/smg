"""The Rust servicer's metrics endpoint on the three launchers, with distinct
TokenSpeed flags to leave the engine's metrics alone. The flag takes precedence
over the environment, and neither enables an endpoint by default. The tests also
cover gRPC port clashes, Python-servicer refusals, and the Rust server's bind
address."""

from __future__ import annotations

import argparse
import asyncio
import os
import sys
import types
from types import SimpleNamespace

import pytest
from smg_grpc_servicer import metrics_flag, rust_lifecycle
from smg_grpc_servicer.sglang import rust as sglang_rust
from smg_grpc_servicer.tokenspeed import rust as tokenspeed_rust
from smg_grpc_servicer.vllm import rust as vllm_rust

LAUNCHERS = [
    pytest.param(vllm_rust.VllmLauncher, "SMG_VLLM_SERVICER_METRICS", id="vllm"),
    pytest.param(sglang_rust.SglangLauncher, "SMG_SGLANG_SERVICER_METRICS", id="sglang"),
]


@pytest.fixture(autouse=True)
def nothing_of_the_metrics_flags_in_the_environment(monkeypatch):
    for name in (
        "SMG_VLLM_SERVICER_METRICS_PORT",
        "SMG_VLLM_SERVICER_METRICS_HOST",
        "SMG_SGLANG_SERVICER_METRICS_PORT",
        "SMG_SGLANG_SERVICER_METRICS_HOST",
        "SMG_TOKENSPEED_SERVICER_METRICS_PORT",
        "SMG_TOKENSPEED_SERVICER_METRICS_HOST",
    ):
        monkeypatch.delenv(name, raising=False)


@pytest.mark.parametrize(("launcher_class", "prefix"), LAUNCHERS)
def test_metrics_port_flag_env_and_default_per_launcher(launcher_class, prefix):
    """The same precedence on every launcher: the flag, else the variable,
    else no endpoint; the host from its flag, its variable, else the gRPC
    host; an IPv6 host bracketed; 0 an ephemeral port."""
    launcher = launcher_class()
    assert launcher.metrics_port_env == f"{prefix}_PORT"
    assert launcher.metrics_host_env == f"{prefix}_HOST"
    grpc = SimpleNamespace(host="10.0.0.7", port=50051)
    assert launcher.metrics_bind_address(grpc, environ={}) is None
    assert launcher.metrics_bind_address(grpc, environ={f"{prefix}_PORT": ""}) is None
    assert (
        launcher.metrics_bind_address(grpc, environ={f"{prefix}_PORT": "29100"}) == "10.0.0.7:29100"
    )
    flag = SimpleNamespace(host="10.0.0.7", port=50051, metrics_port=29101, metrics_host=None)
    assert (
        launcher.metrics_bind_address(flag, environ={f"{prefix}_PORT": "29100"}) == "10.0.0.7:29101"
    )
    # The host: its flag, else its variable, else the gRPC host.
    assert (
        launcher.metrics_bind_address(
            flag, environ={f"{prefix}_PORT": "29100", f"{prefix}_HOST": "127.0.0.1"}
        )
        == "127.0.0.1:29101"
    )
    hosted = SimpleNamespace(host="10.0.0.7", port=50051, metrics_port=29101, metrics_host="::")
    assert (
        launcher.metrics_bind_address(hosted, environ={f"{prefix}_HOST": "127.0.0.1"})
        == "[::]:29101"
    )
    # A launcher without a host binds every interface, as the gRPC listener does.
    assert (
        launcher.metrics_bind_address(SimpleNamespace(port=50051, metrics_port=0), environ={})
        == "0.0.0.0:0"
    )
    # A value the servicer cannot use names its source.
    with pytest.raises(rust_lifecycle.ServicerConfigError, match=f"{prefix}_PORT"):
        launcher.metrics_bind_address(grpc, environ={f"{prefix}_PORT": "many"})
    with pytest.raises(rust_lifecycle.ServicerConfigError, match="--metrics-port"):
        launcher.metrics_bind_address(
            SimpleNamespace(host="h", port=50051, metrics_port=70000), environ={}
        )


@pytest.mark.parametrize(("launcher_class", "prefix"), LAUNCHERS)
def test_metrics_port_equal_to_grpc_port_is_refused_before_the_engine_starts(
    launcher_class, prefix
):
    launcher = launcher_class()
    clash = SimpleNamespace(host="127.0.0.1", port=50051, metrics_port=50051)
    with pytest.raises(rust_lifecycle.ServicerConfigError, match="is the gRPC port"):
        launcher.metrics_bind_address(clash, environ={})
    with pytest.raises(rust_lifecycle.ServicerConfigError, match="is the gRPC port"):
        launcher.metrics_bind_address(
            SimpleNamespace(host="127.0.0.1", port=50051), environ={f"{prefix}_PORT": "50051"}
        )
    # Port 0 never clashes: it is an ephemeral one.
    assert (
        launcher.metrics_bind_address(
            SimpleNamespace(host="127.0.0.1", port=0, metrics_port=0), environ={}
        )
        == "127.0.0.1:0"
    )


def test_a_metrics_port_under_the_python_servicer_is_refused():
    check = rust_lifecycle.check_metrics_port_needs_rust
    env = "X_SERVICER_METRICS_PORT"
    check("python", SimpleNamespace(), env, environ={})
    check("rust", SimpleNamespace(metrics_port=29100), env, environ={})
    check("rust", SimpleNamespace(), env, environ={env: "29100"})
    with pytest.raises(rust_lifecycle.ServicerConfigError, match="needs --servicer-impl rust"):
        check("python", SimpleNamespace(metrics_port=29100), env, environ={})
    with pytest.raises(rust_lifecycle.ServicerConfigError, match="needs --servicer-impl rust"):
        check("python", SimpleNamespace(), env, environ={env: "29100"})


def test_the_flags_join_a_parser_once_and_export_their_variables(monkeypatch):
    """The flags' actions export their values under the launcher's variables,
    which is how a launcher whose namespace keeps only the engine's own
    fields (SGLang, TokenSpeed) reads a flag; a parse without them leaves the
    environment alone."""
    monkeypatch.delenv("X_PORT", raising=False)
    monkeypatch.delenv("X_HOST", raising=False)
    parser = argparse.ArgumentParser()
    assert (
        metrics_flag.add_metrics_arguments(
            parser, port_env="X_PORT", host_env="X_HOST", server_class="S"
        )
        is True
    )
    assert (
        metrics_flag.add_metrics_arguments(
            parser, port_env="X_PORT", host_env="X_HOST", server_class="S"
        )
        is False
    )
    parsed = parser.parse_args([])
    assert (parsed.metrics_port, parsed.metrics_host) == (None, None)
    assert "X_PORT" not in os.environ and "X_HOST" not in os.environ
    parsed = parser.parse_args(["--metrics-port", "29100", "--metrics-host", "::"])
    assert (parsed.metrics_port, parsed.metrics_host) == (29100, "::")
    assert (os.environ["X_PORT"], os.environ["X_HOST"]) == ("29100", "::")
    monkeypatch.delenv("X_PORT")
    monkeypatch.delenv("X_HOST")
    with pytest.raises(SystemExit):
        parser.parse_args(["--metrics-port", "many"])
    assert "--metrics-port" in parser.format_help()


def test_the_three_launchers_register_their_metrics_flags():
    """The vLLM plugin adds the flags to a parser that serves gRPC, the SGLang
    plugin and the TokenSpeed launcher to theirs, once."""
    from smg_grpc_servicer.sglang import plugin as sglang_plugin
    from smg_grpc_servicer.vllm import plugin as vllm_plugin

    grpc_parser = argparse.ArgumentParser()
    grpc_parser.add_argument("--grpc", action="store_true")
    for add, parser, flags in (
        (vllm_plugin.add_metrics_arguments, grpc_parser, {"--metrics-port", "--metrics-host"}),
        (
            sglang_plugin.add_metrics_arguments,
            argparse.ArgumentParser(),
            {"--metrics-port", "--metrics-host"},
        ),
        (
            tokenspeed_rust.add_metrics_arguments,
            argparse.ArgumentParser(),
            {"--servicer-metrics-port", "--servicer-metrics-host"},
        ),
    ):
        assert add(parser) is True
        assert add(parser) is False
        actions = parser._option_string_actions  # noqa: SLF001 — argparse's registry
        assert flags <= set(actions)
    # A parser of another vLLM command is left alone.
    plain = argparse.ArgumentParser()
    assert vllm_plugin.add_metrics_arguments(plain) is False
    assert "--metrics-port" not in plain._option_string_actions  # noqa: SLF001 — argparse's registry


def _install(monkeypatch, name: str, **attrs) -> types.ModuleType:
    module = types.ModuleType(name)
    for key, value in attrs.items():
        setattr(module, key, value)
    monkeypatch.setitem(sys.modules, name, module)
    parent, _, child = name.rpartition(".")
    if parent:
        parent_module = sys.modules.get(parent) or _install(monkeypatch, parent)
        monkeypatch.setattr(parent_module, child, module, raising=False)
    return module


class _Launcher(rust_lifecycle.RustLauncher):
    """The lifecycle with every engine-specific hook stubbed: what `serve`
    hands the Rust server is the only thing under test."""

    engine = "Test"
    started = "engine"
    counted = "engine"
    server_class = "TestGrpcServer"
    ipc_prefix = "test-servicer"
    handshake_port_env = "X_HANDSHAKE_PORT"
    drain_secs_env = "X_DRAIN_SECS"
    startup_timeout_secs_env = "X_STARTUP_TIMEOUT_SECS"
    startup_ceiling_secs_env = "X_STARTUP_CEILING_SECS"
    silence_timeout_secs_env = "X_SILENCE_TIMEOUT_SECS"
    prefill_tokens_per_sec_env = "X_PREFILL_TOKENS_PER_SEC"
    kv_events_env = "X_KV_EVENTS"
    metrics_port_env = "X_METRICS_PORT"
    metrics_host_env = "X_METRICS_HOST"
    without_tokenizer = "nothing"

    def kv_events_default(self, args, exclude=()):
        return None

    def facts(self, args):
        return {"data_parallel_size": 1, "kv_events_endpoint": "", "model_path": "org/m"}

    def tokenizer_dir(self, args):
        return None

    def launch(self, args, handshake_port, facts):
        raise RuntimeError("the launch is where this test stops")


@pytest.mark.parametrize(
    ("args", "environ", "expected"),
    [
        (SimpleNamespace(host="127.0.0.1", port=50051), {}, None),
        (SimpleNamespace(host="127.0.0.1", port=50051), {"X_METRICS_PORT": "0"}, "127.0.0.1:0"),
        (
            SimpleNamespace(host="127.0.0.1", port=50051, metrics_port=29100, metrics_host="::1"),
            {},
            "[::1]:29100",
        ),
    ],
    ids=["off", "env", "flags"],
)
def test_serve_passes_the_metrics_bind_address_to_the_rust_server(
    monkeypatch, tmp_path, args, environ, expected
):
    created: dict = {}
    stopped: list = []

    class FakeServer:
        def __init__(self, **kwargs):
            created.update(kwargs)
            self.address = kwargs["bind_address"]
            self.metrics_address = kwargs["metrics_bind_address"]

        def stop(self, timeout_secs=5.0):
            stopped.append(timeout_secs)

    for name, value in environ.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setenv("SMG_ZMQ_SOCKET_DIR", str(tmp_path))
    _install(monkeypatch, "smg")
    _install(
        monkeypatch,
        "smg.servicer",
        TestGrpcServer=FakeServer,
        init_servicer_tracing=lambda level=None: None,
    )
    with pytest.raises(RuntimeError, match="the launch is where this test stops"):
        asyncio.run(_Launcher().serve(args))
    assert created["bind_address"] == "127.0.0.1:50051"
    assert created["metrics_bind_address"] == expected
    assert stopped, "a launch that fails stops the already bound server"


class _WarmingLauncher(_Launcher):
    """A launcher with a planned warm-up, which counts the times it was asked
    for the plan's inputs."""

    warmup_env = "X_WARMUP"
    planned = 0

    def warmup_inputs(self, args, facts):
        self.planned += 1
        return None


@pytest.mark.parametrize("under_tls", [False, True], ids=["plain", "tls"])
def test_serve_passes_the_listeners_tls_and_plans_no_warmup_under_it(
    monkeypatch, tmp_path, caplog, under_tls
):
    """The TLS of the listener reaches the Rust server as the environment
    gives it. Under it no warm-up is planned: the warm-up dials the servicer's
    own listener with no certificate, and the launcher says so once."""
    created: dict = {}

    class FakeServer:
        def __init__(self, **kwargs):
            created.update(kwargs)
            self.address = kwargs["bind_address"]
            self.metrics_address = kwargs["metrics_bind_address"]

        def stop(self, timeout_secs=5.0):
            pass

    for name in rust_lifecycle.TLS_ENVS:
        monkeypatch.delenv(name, raising=False)
    if under_tls:
        monkeypatch.setenv("SMG_SERVICER_TLS_CERT_PATH", "/tls/chain.pem")
        monkeypatch.setenv("SMG_SERVICER_TLS_KEY_PATH", "/tls/key.pem")
        monkeypatch.setenv("SMG_SERVICER_TLS_CA_CERT_PATHS", "/tls/roots.pem")
        monkeypatch.setenv(
            "SMG_SERVICER_TLS_CALLERS", "spiffe://example/router=/pkg.Engine/Generate"
        )
    monkeypatch.delenv("X_WARMUP", raising=False)
    monkeypatch.setenv("SMG_ZMQ_SOCKET_DIR", str(tmp_path))
    _install(monkeypatch, "smg")
    _install(
        monkeypatch,
        "smg.servicer",
        TestGrpcServer=FakeServer,
        init_servicer_tracing=lambda level=None: None,
    )
    launcher = _WarmingLauncher()
    caplog.set_level("WARNING")
    with pytest.raises(RuntimeError, match="the launch is where this test stops"):
        asyncio.run(launcher.serve(SimpleNamespace(host="127.0.0.1", port=50051)))
    said = "Planned warm-up off: the servicer's listener is under TLS"
    if under_tls:
        assert created["tls"] == {
            "cert_path": "/tls/chain.pem",
            "key_path": "/tls/key.pem",
            "ca_cert_paths": ["/tls/roots.pem"],
            "deny_list_path": None,
            "allow_list_path": None,
            "callers": [("spiffe://example/router", ["/pkg.Engine/Generate"])],
        }
        assert launcher.planned == 0
        assert caplog.text.count(said) == 1
    else:
        assert "tls" not in created, "a plain listener names no TLS to the binding"
        assert launcher.planned == 1
        assert said not in caplog.text


@pytest.mark.parametrize("under_tls", [False, True], ids=["plain", "tls"])
def test_serve_with_a_binding_from_before_the_tls_keyword(monkeypatch, tmp_path, under_tls):
    """A binding from before the ``tls`` keyword still builds a plain server.
    Asked for TLS it has none to give, and the launch is refused by name: a
    servicer meant for TLS does not come up plain."""
    built: list = []

    class OlderServer:
        """The keywords the launcher passed before the listener's TLS, and
        no other."""

        def __init__(
            self,
            *,
            bind_address,
            ipc_base_url,
            handshake_address,
            engine_count,
            tokenizer_dir,
            engine_startup_timeout_secs,
            engine_startup_ceiling_secs,
            engine_silence_timeout_secs,
            engine_prefill_tokens_per_sec,
            metrics_bind_address,
            warmup_nonce,
            data_parallel_size,
            kv_events_endpoint,
            model_path,
        ):
            built.append(bind_address)
            self.address = bind_address
            self.metrics_address = metrics_bind_address

        def stop(self, timeout_secs=5.0):
            pass

    for name in rust_lifecycle.TLS_ENVS:
        monkeypatch.delenv(name, raising=False)
    if under_tls:
        monkeypatch.setenv("SMG_SERVICER_TLS_CERT_PATH", "/tls/chain.pem")
        monkeypatch.setenv("SMG_SERVICER_TLS_KEY_PATH", "/tls/key.pem")
        monkeypatch.setenv("SMG_SERVICER_TLS_CA_CERT_PATHS", "/tls/roots.pem")
        monkeypatch.setenv(
            "SMG_SERVICER_TLS_CALLERS", "spiffe://example/router=/pkg.Engine/Generate"
        )
    monkeypatch.setenv("SMG_ZMQ_SOCKET_DIR", str(tmp_path))
    _install(monkeypatch, "smg")
    _install(
        monkeypatch,
        "smg.servicer",
        TestGrpcServer=OlderServer,
        init_servicer_tracing=lambda level=None: None,
    )
    args = SimpleNamespace(host="127.0.0.1", port=50051)
    if under_tls:
        with pytest.raises(rust_lifecycle.ServicerConfigError, match="takes no TLS"):
            asyncio.run(_Launcher().serve(args))
        assert not built
    else:
        with pytest.raises(RuntimeError, match="the launch is where this test stops"):
            asyncio.run(_Launcher().serve(args))
        assert built == ["127.0.0.1:50051"]


@pytest.mark.parametrize(
    ("refusal", "said"),
    [
        (
            "invalid servicer config: kv_events_endpoint must be ipc://<path> when the "
            "servicer serves under TLS",
            "--kv-events-config endpoint: invalid servicer config: kv_events_endpoint must be",
        ),
        (
            "invalid servicer config: kv_events_replay_endpoint must be ipc://<path>",
            "--kv-events-config replay_endpoint: invalid servicer config: kv_events_replay_endpoint",
        ),
        (
            "invalid servicer config: tls.callers: 'spiffe://example/router': 'Generate' is no "
            "full method name (/package.Service/Method)",
            "SMG_SERVICER_TLS_CALLERS: invalid servicer config: tls.callers: ",
        ),
        (
            "invalid servicer config: a language-only worker cannot serve under TLS",
            "invalid servicer config: a language-only worker cannot serve under TLS",
        ),
    ],
    ids=["kv-endpoint", "kv-replay-endpoint", "callers", "no-field"],
)
def test_serve_answers_a_setting_the_rust_server_refuses_as_a_configuration_error(
    monkeypatch, tmp_path, refusal, said
):
    """The Rust server refuses a setting as it is built, with a
    ``ValueError`` that names its own field. The launch ends as it does for
    any other knob: a :class:`ServicerConfigError`, which the entry points
    answer with one line and exit code 2. The line leads with the flag or the
    variable the operator set, where the server's name is another."""

    def refuses(**kwargs):
        raise ValueError(refusal)

    for name in rust_lifecycle.TLS_ENVS:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("SMG_ZMQ_SOCKET_DIR", str(tmp_path))
    _install(monkeypatch, "smg")
    _install(
        monkeypatch,
        "smg.servicer",
        TestGrpcServer=refuses,
        init_servicer_tracing=lambda level=None: None,
    )
    with pytest.raises(rust_lifecycle.ServicerConfigError) as refused:
        asyncio.run(_Launcher().serve(SimpleNamespace(host="127.0.0.1", port=50051)))
    assert str(refused.value).startswith(said), str(refused.value)
    assert isinstance(refused.value.__cause__, ValueError)


TLS_FILES_ERROR = "servicer failed to start: the TLS files of the gRPC listener: "


@pytest.mark.parametrize(
    ("failure", "said"),
    [
        (
            TLS_FILES_ERROR + "the peer TLS files do not read: /tls/key.pem: No such file or "
            "directory (os error 2)",
            "SMG_SERVICER_TLS_KEY_PATH: servicer failed to start: the TLS files of the gRPC "
            "listener: the peer TLS files do not read: /tls/key.pem: No such file",
        ),
        (
            TLS_FILES_ERROR + "the peer TLS files do not read: /tls/more-roots.pem: holds no "
            "certificate",
            "SMG_SERVICER_TLS_CA_CERT_PATHS: servicer failed to start: ",
        ),
        (
            TLS_FILES_ERROR + "the peer TLS files do not read: /tls/key.pem.denied: Permission "
            "denied",
            "SMG_SERVICER_TLS_DENY_LIST_PATH: servicer failed to start: ",
        ),
        (
            TLS_FILES_ERROR + "the peer TLS configuration does not build: no key the provider "
            "takes",
            "SMG_SERVICER_TLS_CERT_PATH: servicer failed to start: ",
        ),
    ],
    ids=["key", "second-root", "longest-path", "no-path"],
)
def test_serve_answers_tls_files_that_do_not_read_as_a_configuration_error(
    monkeypatch, tmp_path, failure, said
):
    """The Rust server reads its TLS files as it starts, and a file that
    does not read is a ``RuntimeError`` that names its path. The launch ends
    as it does for any other knob: a :class:`ServicerConfigError`, which the
    entry points answer with one line and exit code 2, not a traceback. The
    line leads with the variable the path was set with: the longest path the
    error holds, where one path starts another."""

    def fails(**kwargs):
        raise RuntimeError(failure)

    for name in rust_lifecycle.TLS_ENVS:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("SMG_SERVICER_TLS_CERT_PATH", "/tls/chain.pem")
    monkeypatch.setenv("SMG_SERVICER_TLS_KEY_PATH", "/tls/key.pem")
    monkeypatch.setenv("SMG_SERVICER_TLS_CA_CERT_PATHS", "/tls/roots.pem, /tls/more-roots.pem")
    monkeypatch.setenv("SMG_SERVICER_TLS_CALLERS", "spiffe://example/router=/pkg.Engine/Generate")
    # The key's path starts the deny list's.
    monkeypatch.setenv("SMG_SERVICER_TLS_DENY_LIST_PATH", "/tls/key.pem.denied")
    monkeypatch.setenv("SMG_ZMQ_SOCKET_DIR", str(tmp_path))
    _install(monkeypatch, "smg")
    _install(
        monkeypatch,
        "smg.servicer",
        TestGrpcServer=fails,
        init_servicer_tracing=lambda level=None: None,
    )
    with pytest.raises(rust_lifecycle.ServicerConfigError) as refused:
        asyncio.run(_Launcher().serve(SimpleNamespace(host="127.0.0.1", port=50051)))
    assert str(refused.value).startswith(said), str(refused.value)
    assert isinstance(refused.value.__cause__, RuntimeError)


@pytest.mark.parametrize("under_tls", [False, True], ids=["plain", "tls"])
def test_serve_leaves_any_other_start_error_of_the_rust_server_as_it_is(
    monkeypatch, tmp_path, under_tls
):
    """A start error that is not of the TLS files is no configuration error:
    a port that is taken, say. It stays a ``RuntimeError``, under TLS too.
    And with no TLS asked for, an error that names TLS files is not read as
    the launch's own."""
    failure = (
        "servicer failed to start: bind 127.0.0.1:50051: Address already in use"
        if under_tls
        else TLS_FILES_ERROR + "the peer TLS files do not read: /tls/key.pem"
    )

    def fails(**kwargs):
        raise RuntimeError(failure)

    for name in rust_lifecycle.TLS_ENVS:
        monkeypatch.delenv(name, raising=False)
    if under_tls:
        monkeypatch.setenv("SMG_SERVICER_TLS_CERT_PATH", "/tls/chain.pem")
        monkeypatch.setenv("SMG_SERVICER_TLS_KEY_PATH", "/tls/key.pem")
        monkeypatch.setenv("SMG_SERVICER_TLS_CA_CERT_PATHS", "/tls/roots.pem")
        monkeypatch.setenv(
            "SMG_SERVICER_TLS_CALLERS", "spiffe://example/router=/pkg.Engine/Generate"
        )
    monkeypatch.setenv("SMG_ZMQ_SOCKET_DIR", str(tmp_path))
    _install(monkeypatch, "smg")
    _install(
        monkeypatch,
        "smg.servicer",
        TestGrpcServer=fails,
        init_servicer_tracing=lambda level=None: None,
    )
    with pytest.raises(RuntimeError) as raised:
        asyncio.run(_Launcher().serve(SimpleNamespace(host="127.0.0.1", port=50051)))
    assert not isinstance(raised.value, rust_lifecycle.ServicerConfigError)
    assert str(raised.value) == failure


def test_serve_leaves_a_configuration_error_of_the_launchers_own_as_it_is(monkeypatch, tmp_path):
    """A hook of the launcher that refuses a knob says so in its own words:
    they are not read as the Rust server's."""

    class Refusing(_Launcher):
        def server_extras(self, args, tokenizer_dir):
            raise rust_lifecycle.ServicerConfigError("X_KNOB=7: kv_events_endpoint is not for it")

    for name in rust_lifecycle.TLS_ENVS:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("SMG_ZMQ_SOCKET_DIR", str(tmp_path))
    _install(monkeypatch, "smg")
    _install(
        monkeypatch,
        "smg.servicer",
        TestGrpcServer=lambda **kwargs: None,
        init_servicer_tracing=lambda level=None: None,
    )
    with pytest.raises(rust_lifecycle.ServicerConfigError) as refused:
        asyncio.run(Refusing().serve(SimpleNamespace(host="127.0.0.1", port=50051)))
    assert str(refused.value) == "X_KNOB=7: kv_events_endpoint is not for it"


def test_serve_refuses_a_part_of_the_listeners_tls_before_the_server_is_built(
    monkeypatch, tmp_path
):
    """A certificate with no key is a servicer meant for TLS: it is refused
    with the launcher's other knobs, and no server is built."""
    built: list = []
    for name in rust_lifecycle.TLS_ENVS:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("SMG_SERVICER_TLS_CERT_PATH", "/tls/chain.pem")
    monkeypatch.setenv("SMG_ZMQ_SOCKET_DIR", str(tmp_path))
    _install(monkeypatch, "smg")
    _install(
        monkeypatch,
        "smg.servicer",
        TestGrpcServer=lambda **kwargs: built.append(kwargs),
        init_servicer_tracing=lambda level=None: None,
    )
    with pytest.raises(rust_lifecycle.ServicerConfigError, match="also needs"):
        asyncio.run(_Launcher().serve(SimpleNamespace(host="127.0.0.1", port=50051)))
    assert not built


def test_serve_draws_the_handshake_port_clear_of_the_grpc_and_metrics_ports(monkeypatch, tmp_path):
    created: dict = {}
    excluded: list = []

    class FakeServer:
        def __init__(self, **kwargs):
            created.update(kwargs)
            self.address = kwargs["bind_address"]
            self.metrics_address = kwargs["metrics_bind_address"]

        def stop(self, timeout_secs=5.0):
            pass

    def drawn(exclude=()):
        excluded.append(set(exclude))
        return 41234

    monkeypatch.setattr(rust_lifecycle, "free_port", drawn)
    monkeypatch.setenv("SMG_ZMQ_SOCKET_DIR", str(tmp_path))
    _install(monkeypatch, "smg")
    _install(
        monkeypatch,
        "smg.servicer",
        TestGrpcServer=FakeServer,
        init_servicer_tracing=lambda level=None: None,
    )
    args = SimpleNamespace(host="127.0.0.1", port=50051, metrics_port=29100)
    with pytest.raises(RuntimeError, match="the launch is where this test stops"):
        asyncio.run(_Launcher().serve(args))
    assert created["handshake_address"] == "tcp://127.0.0.1:41234"
    assert {50051, 29100} <= excluded[0]


def test_serve_excludes_the_metrics_port_the_launcher_resolved(monkeypatch, tmp_path):
    """A launcher that resolves its own metrics port (TokenSpeed: the flag is
    the engine's, the servicer's port comes from the variable) has that port
    kept off the handshake draw."""
    created: dict = {}
    excluded: list = []

    class FakeServer:
        def __init__(self, **kwargs):
            created.update(kwargs)
            self.address = kwargs["bind_address"]
            self.metrics_address = kwargs["metrics_bind_address"]

        def stop(self, timeout_secs=5.0):
            pass

    def drawn(exclude=()):
        excluded.append(set(exclude))
        return 41234

    class _OwnPortLauncher(_Launcher):
        def metrics_bind_address(self, args, environ=None):
            return "127.0.0.1:50072"

    monkeypatch.setattr(rust_lifecycle, "free_port", drawn)
    monkeypatch.setenv("SMG_ZMQ_SOCKET_DIR", str(tmp_path))
    _install(monkeypatch, "smg")
    _install(
        monkeypatch,
        "smg.servicer",
        TestGrpcServer=FakeServer,
        init_servicer_tracing=lambda level=None: None,
    )
    args = SimpleNamespace(host="127.0.0.1", port=50051, metrics_port=29100)
    with pytest.raises(RuntimeError, match="the launch is where this test stops"):
        asyncio.run(_OwnPortLauncher().serve(args))
    assert created["metrics_bind_address"] == "127.0.0.1:50072"
    assert {50051, 50072} <= excluded[0]


def test_serve_draws_the_kv_events_ports_clear_of_the_ports_it_binds(monkeypatch, tmp_path):
    """The KV event publishers' ports are drawn before the gRPC and metrics
    listeners bind, and before the launcher binds its own beside the engine
    (``listener_ports``): serve hands every one of them to the draw, and the
    handshake draw keeps clear of the launcher's too."""
    kv_excluded: list = []
    handshake_excluded: list = []

    class FakeServer:
        def __init__(self, **kwargs):
            self.address = kwargs["bind_address"]
            self.metrics_address = kwargs["metrics_bind_address"]

        def stop(self, timeout_secs=5.0):
            pass

    def drawn(exclude=()):
        handshake_excluded.append(set(exclude))
        return 41234

    class _KvLauncher(_Launcher):
        def kv_events_default(self, args, exclude=()):
            kv_excluded.append(set(exclude))
            return None

        def listener_ports(self, args):
            return (30001,)

    monkeypatch.setattr(rust_lifecycle, "free_port", drawn)
    monkeypatch.setenv("SMG_ZMQ_SOCKET_DIR", str(tmp_path))
    _install(monkeypatch, "smg")
    _install(
        monkeypatch,
        "smg.servicer",
        TestGrpcServer=FakeServer,
        init_servicer_tracing=lambda level=None: None,
    )
    args = SimpleNamespace(host="127.0.0.1", port=30000, metrics_port=29100)
    with pytest.raises(RuntimeError, match="the launch is where this test stops"):
        asyncio.run(_KvLauncher().serve(args))
    assert {30000, 29100, 30001} <= kv_excluded[0]
    assert {30000, 29100, 30001} <= handshake_excluded[0]


def test_serve_draws_the_kv_events_ports_clear_of_a_handshake_port_given_by_its_knob(
    monkeypatch, tmp_path
):
    """A handshake port named by its knob is not drawn, and the server binds it
    before the engine starts: the publishers' draw keeps clear of it."""
    excluded: list = []

    class FakeServer:
        def __init__(self, **kwargs):
            self.address = kwargs["bind_address"]
            self.metrics_address = kwargs["metrics_bind_address"]

        def stop(self, timeout_secs=5.0):
            pass

    class _KvLauncher(_Launcher):
        def kv_events_default(self, args, exclude=()):
            excluded.append(set(exclude))
            return None

    monkeypatch.setenv("X_HANDSHAKE_PORT", "20000")
    monkeypatch.setenv("SMG_ZMQ_SOCKET_DIR", str(tmp_path))
    _install(monkeypatch, "smg")
    _install(
        monkeypatch,
        "smg.servicer",
        TestGrpcServer=FakeServer,
        init_servicer_tracing=lambda level=None: None,
    )
    args = SimpleNamespace(host="127.0.0.1", port=50051)
    with pytest.raises(RuntimeError, match="the launch is where this test stops"):
        asyncio.run(_KvLauncher().serve(args))
    assert 20000 in excluded[0]


def test_serve_keeps_the_handshake_draw_clear_of_the_kv_events_block(monkeypatch, tmp_path):
    """The publishers bind once the engine starts, after the handshake port
    was bound: on a host whose ephemeral range starts low their block can sit
    inside it, so the handshake draw keeps clear of every rank's port too."""
    excluded: list = []

    class FakeServer:
        def __init__(self, **kwargs):
            self.address = kwargs["bind_address"]
            self.metrics_address = kwargs["metrics_bind_address"]

        def stop(self, timeout_secs=5.0):
            pass

    def drawn(exclude=()):
        excluded.append(set(exclude))
        return 41234

    class _PublishingLauncher(_Launcher):
        def facts(self, args):
            return {
                "data_parallel_size": 2,
                "kv_events_endpoint": "tcp://*:20000",
                "model_path": "org/m",
            }

    monkeypatch.setattr(rust_lifecycle, "free_port", drawn)
    monkeypatch.setenv("SMG_ZMQ_SOCKET_DIR", str(tmp_path))
    _install(monkeypatch, "smg")
    _install(
        monkeypatch,
        "smg.servicer",
        TestGrpcServer=FakeServer,
        init_servicer_tracing=lambda level=None: None,
    )
    args = SimpleNamespace(host="127.0.0.1", port=50051, metrics_port=29100)
    with pytest.raises(RuntimeError, match="the launch is where this test stops"):
        asyncio.run(_PublishingLauncher().serve(args))
    assert {50051, 29100, 20000, 20001} <= excluded[0]


def test_serve_refuses_a_metrics_port_equal_to_the_grpc_port_before_the_server_binds(
    monkeypatch, tmp_path
):
    created: list = []

    class FakeServer:
        def __init__(self, **kwargs):
            created.append(kwargs)

    monkeypatch.setenv("SMG_ZMQ_SOCKET_DIR", str(tmp_path))
    _install(monkeypatch, "smg")
    _install(
        monkeypatch,
        "smg.servicer",
        TestGrpcServer=FakeServer,
        init_servicer_tracing=lambda level=None: None,
    )
    with pytest.raises(rust_lifecycle.ServicerConfigError, match="is the gRPC port"):
        asyncio.run(
            _Launcher().serve(SimpleNamespace(host="127.0.0.1", port=50051, metrics_port=50051))
        )
    assert created == [], "nothing was bound"
