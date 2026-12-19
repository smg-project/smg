"""
Unit tests for the serve command's two-pass argument parsing.

Tests cover parse_serve_args, add_serve_args, _import_backend_args,
and the backend registry (BACKEND_ARG_ADDERS, BACKEND_CHOICES, DEFAULT_BACKEND).
"""

import argparse
import importlib
import os
import signal
import socket
import subprocess
import sys
import tempfile
import types
from unittest.mock import MagicMock, patch

import pytest
from smg.router_args import RouterArgs
from smg.serve import (
    _SERVICER_TLS_ENV_PREFIX,
    BACKEND_ARG_ADDERS,
    BACKEND_CHOICES,
    BACKEND_LAUNCHERS,
    DEFAULT_BACKEND,
    ServeOrchestrator,
    SglangWorkerLauncher,
    TokenspeedWorkerLauncher,
    TrtllmWorkerLauncher,
    VllmWorkerLauncher,
    _add_trtllm_stub_args,
    _add_vllm_frontend_args,
    _find_available_ports,
    _grpc_health_check,
    _http_health_check,
    _import_backend_args,
    _is_ipc_socket_free,
    _is_port_available,
    _zmq_handshake_port,
    _zmq_ipc_url,
    add_serve_args,
    parse_serve_args,
)


@pytest.fixture(autouse=True)
def _no_inherited_environment(monkeypatch):
    # Variables from the developer's shell would change what parses, how the
    # gateway's secrets resolve and which ports the workers take.
    for name in (
        "SMG_API_KEY",
        "SMG_API_KEY_FILE",
        "VLLM_API_KEY",
        "SMG_POSTGRES_DB_URL",
        "SMG_POSTGRES_DB_URL_FILE",
        "POSTGRES_DB_URL",
        "SMG_REDIS_URL",
        "SMG_REDIS_URL_FILE",
        "REDIS_URL",
        *(f"SMG_{backend.upper()}_SERVICER_METRICS_PORT" for backend in BACKEND_LAUNCHERS),
        # One of the servicer's TLS variables with a value refuses every launch.
        *(name for name in os.environ if name.startswith(_SERVICER_TLS_ENV_PREFIX)),
    ):
        monkeypatch.delenv(name, raising=False)


class TestBackendRegistry:
    """Test the backend registry constants."""

    def test_default_backend_is_sglang(self):
        assert DEFAULT_BACKEND == "sglang"

    def test_backend_choices_match_registry(self):
        assert BACKEND_CHOICES == list(BACKEND_ARG_ADDERS.keys())

    def test_all_backends_registered(self):
        assert "sglang" in BACKEND_ARG_ADDERS
        assert "vllm" in BACKEND_ARG_ADDERS
        assert "trtllm" in BACKEND_ARG_ADDERS
        assert "tokenspeed" in BACKEND_ARG_ADDERS

    def test_registry_values_are_callable(self):
        for name, adder in BACKEND_ARG_ADDERS.items():
            assert callable(adder), f"Backend {name} adder is not callable"


class TestBackendLauncherRegistry:
    """Test the BACKEND_LAUNCHERS registry."""

    def test_all_backends_have_launchers(self):
        assert "sglang" in BACKEND_LAUNCHERS
        assert "vllm" in BACKEND_LAUNCHERS
        assert "trtllm" in BACKEND_LAUNCHERS
        assert "tokenspeed" in BACKEND_LAUNCHERS

    def test_launcher_classes(self):
        assert BACKEND_LAUNCHERS["sglang"] is SglangWorkerLauncher
        assert BACKEND_LAUNCHERS["vllm"] is VllmWorkerLauncher
        assert BACKEND_LAUNCHERS["trtllm"] is TrtllmWorkerLauncher


class TestAddServeArgs:
    """Test add_serve_args populates parser correctly."""

    def test_adds_backend_arg(self):
        parser = argparse.ArgumentParser()
        add_serve_args(parser)
        args = parser.parse_args(["--backend", "vllm"])
        assert args.backend == "vllm"

    def test_backend_default_is_sglang(self):
        parser = argparse.ArgumentParser()
        add_serve_args(parser)
        args = parser.parse_args([])
        assert args.backend == "sglang"

    def test_backend_rejects_invalid_choice(self):
        parser = argparse.ArgumentParser()
        add_serve_args(parser)
        with pytest.raises(SystemExit):
            parser.parse_args(["--backend", "nonexistent"])

    def test_adds_data_parallel_size(self):
        parser = argparse.ArgumentParser()
        add_serve_args(parser)
        args = parser.parse_args(["--dp-size", "4"])
        assert args.data_parallel_size == 4

    def test_data_parallel_size_default(self):
        parser = argparse.ArgumentParser()
        add_serve_args(parser)
        args = parser.parse_args([])
        assert args.data_parallel_size == 1

    def test_adds_connection_mode(self):
        parser = argparse.ArgumentParser()
        add_serve_args(parser)
        args = parser.parse_args(["--connection-mode", "http"])
        assert args.connection_mode == "http"

    def test_connection_mode_default_is_grpc(self):
        parser = argparse.ArgumentParser()
        add_serve_args(parser)
        args = parser.parse_args([])
        assert args.connection_mode == "grpc"

    def test_adds_worker_host(self):
        parser = argparse.ArgumentParser()
        add_serve_args(parser)
        args = parser.parse_args(["--worker-host", "0.0.0.0"])
        assert args.worker_host == "0.0.0.0"

    def test_worker_host_default(self):
        parser = argparse.ArgumentParser()
        add_serve_args(parser)
        args = parser.parse_args([])
        assert args.worker_host == "127.0.0.1"

    def test_adds_worker_base_port(self):
        parser = argparse.ArgumentParser()
        add_serve_args(parser)
        args = parser.parse_args(["--worker-base-port", "40000"])
        assert args.worker_base_port == 40000

    def test_worker_base_port_default(self):
        parser = argparse.ArgumentParser()
        add_serve_args(parser)
        args = parser.parse_args([])
        assert args.worker_base_port == 31000

    def test_adds_worker_startup_timeout(self):
        parser = argparse.ArgumentParser()
        add_serve_args(parser)
        args = parser.parse_args(["--worker-startup-timeout", "600"])
        assert args.worker_startup_timeout == 600

    def test_worker_startup_timeout_default(self):
        parser = argparse.ArgumentParser()
        add_serve_args(parser)
        args = parser.parse_args([])
        assert args.worker_startup_timeout == 300

    def test_host_default_is_localhost(self):
        parser = argparse.ArgumentParser()
        add_serve_args(parser)
        args = parser.parse_args([])
        assert args.host == "127.0.0.1"

    def test_enable_token_usage_details_default_false(self):
        parser = argparse.ArgumentParser()
        add_serve_args(parser)
        args = parser.parse_args([])
        assert args.enable_token_usage_details is False

    def test_enable_token_usage_details_enabled(self):
        parser = argparse.ArgumentParser()
        add_serve_args(parser)
        args = parser.parse_args(["--enable-token-usage-details"])
        assert args.enable_token_usage_details is True


class TestImportBackendArgs:
    """Test _import_backend_args for each backend."""

    def test_trtllm_adds_model_arg(self):
        parser = argparse.ArgumentParser()
        _import_backend_args("trtllm", parser)
        args, backend_args = parser.parse_known_args(
            ["--model", "/path/to/model", "--config", "/path/to/config.yml"]
        )
        assert args.model_path == "/path/to/model"
        assert "--config" in backend_args
        assert "/path/to/config.yml" in backend_args

    def test_sglang_import_error(self):
        """sglang is not installed in test env, so parser.error should be called."""
        parser = argparse.ArgumentParser()
        with pytest.raises(SystemExit) as exc_info:
            _import_backend_args("sglang", parser)
        assert exc_info.value.code == 2

    def test_vllm_import_error(self):
        """vllm is not installed in test env, so parser.error should be called."""
        parser = argparse.ArgumentParser()
        with pytest.raises(SystemExit) as exc_info:
            _import_backend_args("vllm", parser)
        assert exc_info.value.code == 2


class TestAddVllmFrontendArgs:
    """FrontendArgs is found wherever the installed vLLM release keeps it."""

    @staticmethod
    def _fake_vllm_modules(frontend_module: str) -> dict:
        class FrontendArgs:
            @classmethod
            def add_cli_args(cls, parser):
                parser.add_argument("--tool-call-parser")

        modules = {}
        names = ["vllm", "vllm.entrypoints", f"vllm.entrypoints.{frontend_module}"]
        for name in names:
            module = types.ModuleType(name)
            module.__path__ = []
            modules[name] = module
        cli_args = types.ModuleType(f"vllm.entrypoints.{frontend_module}.cli_args")
        setattr(cli_args, "FrontendArgs", FrontendArgs)
        modules[cli_args.__name__] = cli_args
        setattr(modules["vllm"], "entrypoints", modules["vllm.entrypoints"])
        setattr(modules["vllm.entrypoints"], frontend_module, modules[names[2]])
        setattr(modules[names[2]], "cli_args", cli_args)
        return modules

    @staticmethod
    def _without_real_vllm():
        for name in [n for n in sys.modules if n == "vllm" or n.startswith("vllm.")]:
            del sys.modules[name]

    @pytest.mark.parametrize("frontend_module", ["common", "launchers", "openai"])
    def test_registers_frontend_flags(self, frontend_module):
        fake = self._fake_vllm_modules(frontend_module)
        with patch.dict(sys.modules):
            self._without_real_vllm()
            sys.modules.update(fake)
            parser = argparse.ArgumentParser()
            _add_vllm_frontend_args(parser)
        args = parser.parse_args(["--tool-call-parser", "hermes"])
        assert args.tool_call_parser == "hermes"

    def test_no_vllm_registers_nothing(self):
        with patch.dict(sys.modules):
            self._without_real_vllm()
            sys.modules["vllm"] = None  # type: ignore[assignment]
            parser = argparse.ArgumentParser()
            _add_vllm_frontend_args(parser)
        assert parser.parse_args([]) == argparse.Namespace()

    def test_installed_vllm_without_frontend_args_warns(self, caplog):
        """A vLLM that moved FrontendArgs again is named, not left to "unrecognized arguments"."""
        fake = self._fake_vllm_modules("common")
        del fake["vllm.entrypoints.common.cli_args"]
        with patch.dict(sys.modules), caplog.at_level("WARNING", logger="smg.serve"):
            self._without_real_vllm()
            sys.modules.update(fake)
            _add_vllm_frontend_args(argparse.ArgumentParser())
        assert "vllm.entrypoints.common.cli_args" in caplog.text

    def test_fault_inside_frontend_module_propagates(self):
        """A dependency missing inside an installed frontend module is not "absent"."""
        fake = self._fake_vllm_modules("common")
        broken = ModuleNotFoundError("No module named 'some_dep'", name="some_dep")
        real_import = importlib.import_module

        def _import(name, *a, **kw):
            if name == "vllm.entrypoints.common.cli_args":
                raise broken
            return real_import(name, *a, **kw)

        with patch.dict(sys.modules), patch("smg.serve.importlib.import_module", _import):
            self._without_real_vllm()
            sys.modules.update(fake)
            with pytest.raises(ModuleNotFoundError) as exc_info:
                _add_vllm_frontend_args(argparse.ArgumentParser())
        assert exc_info.value is broken


class TestAddTrtllmStubArgs:
    """Test the TRT-LLM stub argument group."""

    def test_adds_model_arg(self):
        parser = argparse.ArgumentParser()
        _add_trtllm_stub_args(parser)
        args = parser.parse_args(["--model", "/tmp/model"])
        assert args.model_path == "/tmp/model"

    def test_model_default_is_none(self):
        parser = argparse.ArgumentParser()
        _add_trtllm_stub_args(parser)
        args = parser.parse_args([])
        assert args.model_path is None


class TestParseServeArgs:
    """Test the two-pass parse_serve_args function."""

    def test_trtllm_basic(self):
        backend, args, backend_args = parse_serve_args(
            ["--backend", "trtllm", "--model", "/tmp/m", "--config", "/tmp/config.yml"]
        )
        assert backend == "trtllm"
        assert args.backend == "trtllm"
        assert args.model_path == "/tmp/m"
        assert "--config" in backend_args  # config should be in backend_args
        assert "/tmp/config.yml" in backend_args

    def test_trtllm_defaults(self):
        backend, args, _ = parse_serve_args(["--backend", "trtllm"])
        assert backend == "trtllm"
        assert args.data_parallel_size == 1
        assert args.worker_host == "127.0.0.1"
        assert args.worker_base_port == 31000
        assert args.worker_startup_timeout == 300
        assert args.connection_mode == "grpc"

    def test_trtllm_with_serve_args(self):
        backend, args, backend_args = parse_serve_args(
            [
                "--backend",
                "trtllm",
                "--dp-size",
                "8",
                "--worker-host",
                "0.0.0.0",
                "--worker-base-port",
                "35000",
                "--worker-startup-timeout",
                "600",
            ]
        )
        assert backend == "trtllm"
        assert args.data_parallel_size == 8
        assert args.worker_host == "0.0.0.0"
        assert args.worker_base_port == 35000
        assert args.worker_startup_timeout == 600

    def test_trtllm_includes_router_args(self):
        """Router args should be included with --router- prefix."""
        backend, args, backend_args = parse_serve_args(
            [
                "--backend",
                "trtllm",
                "--router-policy",
                "round_robin",
            ]
        )
        assert args.router_policy == "round_robin"

    def test_trtllm_accepts_router_disable_arg_fallback_flag(self):
        """--router-disable-arg-fallback should parse and be available on the namespace."""
        _, args, _ = parse_serve_args(
            [
                "--backend",
                "trtllm",
                "--router-disable-arg-fallback",
            ]
        )
        assert args.router_disable_arg_fallback is True

    def test_trtllm_router_args_defaults(self):
        """Router args should have sensible defaults."""
        _, args, _ = parse_serve_args(["--backend", "trtllm"])
        # The parser holds no default: the launcher tells an unset policy from
        # a given one, and builds cache_aware from an unset one.
        assert args.router_policy is None
        assert args.router_pd_disaggregation is False
        assert args.router_disable_retries is False

    @pytest.mark.parametrize("backend", ["trtllm", "tokenspeed"])
    @pytest.mark.parametrize("switch", ["--router-print-policy-spec", "--print-policy-spec"])
    def test_a_policy_spec_switch_is_refused_and_reaches_no_worker(self, backend, switch, capsys):
        # These backends hand unknown tokens to the worker command.
        with pytest.raises(SystemExit) as refused:
            parse_serve_args(["--backend", backend, switch])
        assert refused.value.code == 2
        assert f"{switch} is taken by smg launch alone" in capsys.readouterr().err

    @pytest.mark.parametrize("mode", ["grpc", "http"])
    def test_the_servicers_tls_variables_are_refused_before_any_worker(
        self, mode, capsys, monkeypatch
    ):
        # The workers would inherit the variables and serve under TLS, and
        # this command dials them in plain text.
        monkeypatch.setenv("SMG_SERVICER_TLS_KEY_PATH", "/tls/key.pem")
        with pytest.raises(SystemExit) as refused:
            parse_serve_args(["--backend", "trtllm", "--connection-mode", mode])
        assert refused.value.code == 2
        said = capsys.readouterr().err
        assert "SMG_SERVICER_TLS_KEY_PATH is set" in said
        assert "dials the workers it starts in plain text" in said
        # A variable set to nothing asks for no TLS.
        monkeypatch.setenv("SMG_SERVICER_TLS_KEY_PATH", " ")
        backend, _, _ = parse_serve_args(["--backend", "trtllm", "--connection-mode", mode])
        assert backend == "trtllm"

    def test_default_backend_is_sglang_exits(self):
        """Default backend (sglang) is not installed, so should exit with error."""
        with pytest.raises(SystemExit) as exc_info:
            parse_serve_args([])
        assert exc_info.value.code == 2

    def test_sglang_explicit_exits(self):
        with pytest.raises(SystemExit) as exc_info:
            parse_serve_args(["--backend", "sglang"])
        assert exc_info.value.code == 2

    def test_vllm_explicit_exits(self):
        with pytest.raises(SystemExit) as exc_info:
            parse_serve_args(["--backend", "vllm"])
        assert exc_info.value.code == 2

    def test_vllm_http_accepts_frontend_args(self):
        def _mock_vllm_args(backend, parser):
            if backend == "vllm":
                parser.add_argument("--model", type=str)
            else:
                _import_backend_args(backend, parser)

        def _mock_vllm_frontend_args(parser):
            parser.add_argument("--enable-auto-tool-choice", action="store_true")
            parser.add_argument("--tool-call-parser", type=str)

        with (
            patch("smg.serve._import_backend_args", side_effect=_mock_vllm_args),
            patch("smg.serve._add_vllm_frontend_args", side_effect=_mock_vllm_frontend_args),
        ):
            backend, args, backend_args = parse_serve_args(
                [
                    "--backend",
                    "vllm",
                    "--connection-mode",
                    "http",
                    "--model",
                    "/tmp/model",
                    "--enable-auto-tool-choice",
                    "--tool-call-parser",
                    "minimax_m2",
                ]
            )

        assert backend == "vllm"
        assert args.connection_mode == "http"
        assert args.model == "/tmp/model"
        assert args.enable_auto_tool_choice is True
        assert args.tool_call_parser == "minimax_m2"
        assert "--enable-auto-tool-choice" in backend_args
        assert "--tool-call-parser" in backend_args
        assert "minimax_m2" in backend_args

    def test_vllm_http_frontend_keeps_gateway_listener_and_one_api_key(self):
        """The vLLM frontend's own --host/--port and list --api-key do not reach the gateway."""

        def _mock_vllm_args(backend, parser):
            parser.add_argument("--model", type=str)

        def _mock_vllm_frontend_args(parser):
            # The shapes vLLM 0.31 registers.
            parser.add_argument("--host", type=str, default=None)
            parser.add_argument("--port", type=int, default=8000)
            parser.add_argument("--api-key", type=str, nargs="+", default=None)

        argv = ["--backend", "vllm", "--connection-mode", "http", "--model", "/tmp/model"]
        with (
            patch("smg.serve._import_backend_args", side_effect=_mock_vllm_args),
            patch("smg.serve._add_vllm_frontend_args", side_effect=_mock_vllm_frontend_args),
        ):
            _, args, _ = parse_serve_args(argv)
            _, keyed, _ = parse_serve_args([*argv, "--api-key", "k1", "k2"])

        assert (args.host, args.port) == ("127.0.0.1", 8080)
        router_args = RouterArgs.from_cli_args(args, use_router_prefix=True)
        assert (router_args.host, router_args.port) == ("127.0.0.1", 8080)
        assert RouterArgs.from_cli_args(keyed, use_router_prefix=True).api_key == "k1"

    def test_sglang_keeps_gateway_listener_defaults(self):
        """SGLang's own --host/--port defaults do not replace the gateway's."""

        def _mock_sglang_args(backend, parser):
            # The shapes SGLang registers for its server.
            parser.add_argument("--model-path", type=str)
            parser.add_argument("--host", type=str, default="127.0.0.1")
            parser.add_argument("--port", type=int, default=30000)

        argv = ["--backend", "sglang", "--model-path", "/tmp/model"]
        with patch("smg.serve._import_backend_args", side_effect=_mock_sglang_args):
            _, args, _ = parse_serve_args(argv)
            _, given, _ = parse_serve_args([*argv, "--port", "9000"])

        assert (args.host, args.port) == ("127.0.0.1", 8080)
        assert given.port == 9000

    @pytest.mark.parametrize(
        ("keys", "gateway_key", "accepted"),
        [
            (["k1", "k2"], "k2", True),
            (["k1", "k2"], "other", False),
            ([], "other", True),
        ],
    )
    def test_vllm_http_gateway_key_must_be_a_worker_key(self, keys, gateway_key, accepted):
        """A gateway key the workers reject would fail every request with 401."""

        def _mock_vllm_args(backend, parser):
            parser.add_argument("--model", type=str)

        def _mock_vllm_frontend_args(parser):
            parser.add_argument("--api-key", type=str, nargs="+", default=None)

        argv = ["--backend", "vllm", "--connection-mode", "http", "--model", "/tmp/model"]
        argv += ["--router-api-key", gateway_key]
        if keys:
            argv += ["--api-key", *keys]
        with (
            patch("smg.serve._import_backend_args", side_effect=_mock_vllm_args),
            patch("smg.serve._add_vllm_frontend_args", side_effect=_mock_vllm_frontend_args),
        ):
            if accepted:
                _, args, _ = parse_serve_args(argv)
                assert args.router_api_key == gateway_key
            else:
                with pytest.raises(SystemExit):
                    parse_serve_args(argv)

    @pytest.mark.parametrize(
        ("extra", "env", "accepted"),
        [
            # The gateway key from the environment, with no fallback to --api-key.
            (["--router-disable-arg-fallback", "--api-key", "a", "b"], {"SMG_API_KEY": "z"}, False),
            (["--router-disable-arg-fallback", "--api-key", "a", "b"], {"SMG_API_KEY": "b"}, True),
            # No gateway key: its registration read of /v1/models would get 401.
            (["--router-disable-arg-fallback", "--api-key", "a", "b"], {}, False),
            # The worker's key from its own environment.
            ([], {"VLLM_API_KEY": "w"}, False),
            (["--router-api-key", "z"], {"VLLM_API_KEY": "w"}, False),
            (["--router-api-key", "w"], {"VLLM_API_KEY": "w"}, True),
            # An explicit --api-key list wins over VLLM_API_KEY, as in vLLM; one
            # with no usable entry leaves the worker without keys.
            (["--api-key", ""], {"VLLM_API_KEY": "w"}, True),
            # The gateway's own sources replace the borrowed worker key.
            (["--api-key", "a", "b"], {"SMG_API_KEY": "z"}, False),
            (["--api-key", "a", "b"], {"SMG_API_KEY": "b"}, True),
            # No key a client could present, the worker's or the gateway's own.
            (["--api-key", " a"], {}, False),
            (["--api-key", "valid", "k\u00e4"], {"SMG_API_KEY": "k\u00e4"}, False),
        ],
    )
    def test_vllm_http_gateway_key_from_any_source(self, extra, env, accepted, monkeypatch):
        """The gateway key is checked as it resolves, not only as the flag gives it."""
        for name, value in env.items():
            monkeypatch.setenv(name, value)
        argv = ["--backend", "vllm", "--connection-mode", "http", "--model", "/tmp/model", *extra]
        with (
            patch("smg.serve._import_backend_args", side_effect=self._mock_model_arg),
            patch("smg.serve._add_vllm_frontend_args", side_effect=self._mock_api_key_arg),
        ):
            if accepted:
                parse_serve_args(argv)
            else:
                with pytest.raises(SystemExit):
                    parse_serve_args(argv)

    @pytest.mark.parametrize(
        "file_flags",
        [
            ["--router-tenant-api-keys-file"],
            ["--router-control-plane-api-keys-file"],
            ["--router-history-backend", "redis", "--router-redis-url-file"],
            ["--router-history-backend", "postgres", "--router-postgres-db-url-file"],
        ],
    )
    def test_http_parsing_reads_no_secret_file(self, file_flags):
        """The gateway reads its secret files once, when it starts: a pipe still holds them after parsing."""
        read_end, write_end = os.pipe()
        os.write(write_end, b"a\n")
        os.close(write_end)
        secret_file = f"/dev/fd/{read_end}"
        argv = ["--backend", "vllm", "--connection-mode", "http", "--model", "/tmp/model"]
        argv += ["--api-key", "a", *file_flags, secret_file]
        try:
            with (
                patch("smg.serve._import_backend_args", side_effect=self._mock_model_arg),
                patch("smg.serve._add_vllm_frontend_args", side_effect=self._mock_api_key_arg),
            ):
                parse_serve_args(argv)
            assert os.read(read_end, 16) == b"a\n"
        finally:
            os.close(read_end)

    @pytest.mark.parametrize(
        ("file_key", "extra", "env", "accepted"),
        [
            ("a", ["--api-key", "a", "b"], {}, True),
            ("z", ["--api-key", "a", "b"], {}, False),
            ("w", [], {"VLLM_API_KEY": "w"}, True),
            ("z", [], {"VLLM_API_KEY": "w"}, False),
            ("k\u00e4", ["--api-key", "valid", "k\u00e4"], {}, False),
        ],
    )
    def test_vllm_http_gateway_key_file_must_hold_a_worker_key(
        self, file_key, extra, env, accepted, tmp_path, monkeypatch
    ):
        """With keyed workers, the key the gateway's file holds is checked like any other."""
        key_file = tmp_path / "key"
        key_file.write_text(f"{file_key}\n", encoding="utf-8")
        for name, value in env.items():
            monkeypatch.setenv(name, value)
        argv = ["--backend", "vllm", "--connection-mode", "http", "--model", "/tmp/model", *extra]
        argv += ["--router-api-key-file", str(key_file)]
        with (
            patch("smg.serve._import_backend_args", side_effect=self._mock_model_arg),
            patch("smg.serve._add_vllm_frontend_args", side_effect=self._mock_api_key_arg),
        ):
            if accepted:
                parse_serve_args(argv)
            else:
                with pytest.raises(SystemExit):
                    parse_serve_args(argv)

    def test_vllm_http_gateway_starts_with_the_key_file_value_it_checked(self, monkeypatch):
        """One read: the gateway gets the value checked against the workers, not the file again."""
        read_end, write_end = os.pipe()
        os.write(write_end, b"a\n")
        os.close(write_end)
        monkeypatch.setenv("SMG_API_KEY_FILE", f"/dev/fd/{read_end}")
        argv = ["--backend", "vllm", "--connection-mode", "http", "--model", "/tmp/model"]
        argv += ["--api-key", "a", "--data-parallel-size", "1"]
        try:
            with (
                patch("smg.serve._import_backend_args", side_effect=self._mock_model_arg),
                patch("smg.serve._add_vllm_frontend_args", side_effect=self._mock_api_key_arg),
            ):
                _, args, _ = parse_serve_args(argv)
            orch = ServeOrchestrator("vllm", args, [])
            orch.workers = [(MagicMock(), 31000)]
            router_args = orch._build_router_args()
        finally:
            os.close(read_end)
        assert (router_args.api_key, router_args.api_key_file) == ("a", None)

    @pytest.mark.parametrize(("key_at_start", "accepted"), [("a", True), ("b", True), ("c", False)])
    def test_vllm_http_gateway_starts_with_the_checked_key_beside_its_key_file(
        self, key_at_start, accepted, tmp_path
    ):
        """The gateway starts with its key file's key read last, if the workers accept it."""
        key_file = tmp_path / "key"
        key_file.write_text("a\n", encoding="utf-8")
        argv = ["--backend", "vllm", "--connection-mode", "http", "--model", "/tmp/model"]
        argv += ["--api-key", "a", "b", "--router-api-key-file", str(key_file)]
        argv += ["--data-parallel-size", "1"]
        with (
            patch("smg.serve._import_backend_args", side_effect=self._mock_model_arg),
            patch("smg.serve._add_vllm_frontend_args", side_effect=self._mock_api_key_arg),
        ):
            _, args, _ = parse_serve_args(argv)
        key_file.write_text(f"{key_at_start}\n", encoding="utf-8")
        orch = ServeOrchestrator("vllm", args, [])
        orch.workers = [(MagicMock(), 31000)]
        if accepted:
            router_args = orch._build_router_args()
            assert (router_args.api_key, router_args.api_key_file) == (key_at_start, str(key_file))
        else:
            with pytest.raises(ValueError, match="no longer holds a key the workers accept"):
                orch._build_router_args()

    def test_sglang_http_ignores_vllm_api_key(self, monkeypatch):
        """VLLM_API_KEY is vLLM's; an SGLang worker does not read it."""
        monkeypatch.setenv("VLLM_API_KEY", "w")

        def _mock_sglang_args(backend, parser):
            parser.add_argument("--model-path", type=str)

        argv = ["--backend", "sglang", "--connection-mode", "http", "--model-path", "/tmp/model"]
        with patch("smg.serve._import_backend_args", side_effect=_mock_sglang_args):
            parse_serve_args(argv)

    @pytest.mark.parametrize(
        ("given", "env", "api_key", "api_key_file"),
        [
            # The worker keys lend the first one a client could present.
            ({"api_key": [None, "", "k2"]}, {}, "k2", None),
            ({"api_key": [" k1", "k1 ", "k2"]}, {}, "k2", None),
            ({"api_key": ["k\n1", "k\u00e41", "k2"]}, {}, "k2", None),
            ({"api_key": "k1"}, {}, "k1", None),
            # Any source of the gateway's own replaces the borrowed key.
            ({"api_key": ["k1"], "router_api_key": "g"}, {}, "g", None),
            ({"api_key": ["k1"]}, {"SMG_API_KEY": "e"}, "e", None),
            ({"api_key": ["k1"], "router_api_key_file": "/run/key"}, {}, None, "/run/key"),
            ({"api_key": ["k1"]}, {"SMG_API_KEY_FILE": "/run/key"}, None, "/run/key"),
        ],
    )
    def test_gateway_key_source(self, given, env, api_key, api_key_file, monkeypatch):
        """The gateway's key: its own source first, else the first worker key a client can present."""
        for name, value in env.items():
            monkeypatch.setenv(name, value)
        args = argparse.Namespace(connection_mode="http", **given)
        router_args = RouterArgs.from_cli_args(args, use_router_prefix=True)
        assert (router_args.api_key, router_args.api_key_file) == (api_key, api_key_file)

    @pytest.mark.parametrize(
        ("given", "env", "named"),
        [
            (
                {"api_key": ["k1"], "router_api_key": "g", "router_api_key_file": "/run/key"},
                {},
                "by --router-api-key (or SMG_API_KEY) and by --router-api-key-file",
            ),
            (
                {"router_api_key": "g"},
                {"SMG_API_KEY_FILE": "/run/key"},
                "by --router-api-key (or SMG_API_KEY) and by --router-api-key-file",
            ),
            (
                {"router_tenant_api_key": ["t:k"], "router_tenant_api_keys_file": "/run/t"},
                {},
                "by --router-tenant-api-key (or SMG_TENANT_API_KEYS) and by"
                " --router-tenant-api-keys-file",
            ),
        ],
    )
    def test_key_given_twice_names_the_flags_serve_takes(self, given, env, named, monkeypatch):
        """A key given twice is refused by serve's --router-* names, not the worker's --api-key."""
        for name, value in env.items():
            monkeypatch.setenv(name, value)
        args = argparse.Namespace(connection_mode="http", **given)
        with pytest.raises(ValueError, match="given twice") as refusal:
            RouterArgs.from_cli_args(args, use_router_prefix=True)
        assert named in str(refusal.value)

    @pytest.mark.parametrize(
        ("given", "env"),
        [
            # The worker keys, none of which a client can send.
            ({"api_key": [" k1"]}, {}),
            ({"api_key": " k1"}, {}),
            ({"api_key": " "}, {}),
            ({"api_key": ["k\n1", "k\u00e41"]}, {}),
            # The gateway's own key, from each of its sources.
            ({"api_key": ["k\u00e4"], "router_api_key": "k\u00e4"}, {}),
            ({"api_key": ["valid", "k\u00e4"]}, {"SMG_API_KEY": "k\u00e4"}),
            ({"router_api_key": " g"}, {}),
            ({}, {"SMG_API_KEY": " "}),
        ],
    )
    def test_keys_no_client_can_present_are_refused(self, given, env, monkeypatch):
        """Whatever its source, the gateway's key is one a client can send as a bearer token."""
        for name, value in env.items():
            monkeypatch.setenv(name, value)
        args = argparse.Namespace(connection_mode="grpc", **given)
        with pytest.raises(ValueError, match="Bearer"):
            RouterArgs.from_cli_args(args, use_router_prefix=True)

    def test_unpresentable_worker_keys_are_fixed_at_the_worker_first(self):
        """HTTP workers are sent the gateway's key, so only a worker key a client can send helps."""
        args = argparse.Namespace(connection_mode="http", api_key=[" padded"])
        with pytest.raises(ValueError, match="give the workers one"):
            RouterArgs.from_cli_args(args, use_router_prefix=True)

    @pytest.mark.parametrize("store", ["redis", "postgres"])
    def test_unreadable_store_url_file_names_the_flag_serve_takes(self, store, tmp_path):
        """The refusal names serve's --router-* flag, not the unprefixed one serve lacks."""
        flag = {"redis": "redis-url-file", "postgres": "postgres-db-url-file"}[store]
        args = argparse.Namespace(
            connection_mode="http",
            router_history_backend=store,
            **{f"router_{flag.replace('-', '_')}": str(tmp_path / "missing")},
        )
        with pytest.raises(ValueError, match=f"^--router-{flag} "):
            RouterArgs.from_cli_args(args, use_router_prefix=True)

    @pytest.mark.parametrize("connection_mode", ["grpc", "http"])
    def test_sglang_unpresentable_worker_key_stops_serve(self, connection_mode, capsys):
        """In every mode, the refusal comes before the workers launch."""

        def _mock_sglang_args(backend, parser):
            parser.add_argument("--model-path", type=str)
            parser.add_argument("--api-key", type=str)

        argv = ["--backend", "sglang", "--connection-mode", connection_mode]
        argv += ["--model-path", "/tmp/model", "--api-key", " "]
        with (
            patch("smg.serve._import_backend_args", side_effect=_mock_sglang_args),
            pytest.raises(SystemExit) as exc_info,
        ):
            parse_serve_args(argv)
        assert exc_info.value.code == 2
        assert "--api-key" in capsys.readouterr().err

    @staticmethod
    def _mock_model_arg(backend, parser):
        parser.add_argument("--model", type=str)

    @staticmethod
    def _mock_api_key_arg(parser):
        parser.add_argument("--api-key", type=str, nargs="+", default=None)

    @staticmethod
    def _parse_vllm_http(extra):
        def _mock_vllm_args(backend, parser):
            parser.add_argument("--model", type=str)

        def _mock_vllm_frontend_args(parser):
            parser.add_argument("--ssl-keyfile", type=str, default=None)
            parser.add_argument("--ssl-certfile", type=str, default=None)
            parser.add_argument("--chat-template", type=str, default=None)
            parser.add_argument("--uds", type=str, default=None)
            parser.add_argument("--grpc-mode", action="store_true")

        argv = ["--backend", "vllm", "--connection-mode", "http", "--model", "/tmp/model"]
        with (
            patch("smg.serve._import_backend_args", side_effect=_mock_vllm_args),
            patch("smg.serve._add_vllm_frontend_args", side_effect=_mock_vllm_frontend_args),
        ):
            return parse_serve_args([*argv, *extra])

    @pytest.mark.parametrize(
        ("extra", "hint"),
        [
            (["--ssl-keyfile", "/tmp/x.pem"], "--router-tls-cert-path"),
            (["--ssl-certfile", "/tmp/x.pem"], "--router-tls-cert-path"),
            (["--uds", "/tmp/s"], "drop --uds"),
            (["--grpc-mode"], "--connection-mode grpc"),
        ],
    )
    def test_http_worker_off_tcp_address_is_rejected(self, extra, hint, capsys):
        """The launcher probes and routes HTTP workers over plain http on TCP."""
        flag = extra[0]
        with pytest.raises(SystemExit) as exc_info:
            self._parse_vllm_http(extra)
        assert exc_info.value.code == 2
        err = capsys.readouterr().err
        assert flag in err
        assert hint in err

    @pytest.mark.parametrize("flag", ["--grpc-mode", "--smg-grpc-mode"])
    def test_sglang_http_worker_in_grpc_mode_is_rejected(self, flag, capsys):
        """Either SGLang gRPC mode flag starts its gRPC servicer in place of the HTTP server."""

        def _mock_sglang_args(backend, parser):
            # The shapes SGLang registers: two separate store_true options.
            parser.add_argument("--model-path", type=str)
            parser.add_argument("--grpc-mode", action="store_true")
            parser.add_argument("--smg-grpc-mode", action="store_true")

        argv = ["--backend", "sglang", "--connection-mode", "http", "--model-path", "/tmp/model"]
        with (
            patch("smg.serve._import_backend_args", side_effect=_mock_sglang_args),
            pytest.raises(SystemExit) as exc_info,
        ):
            parse_serve_args([*argv, flag])
        assert exc_info.value.code == 2
        assert f"error: {flag}:" in capsys.readouterr().err

    def test_inline_chat_template_stays_with_the_worker(self, tmp_path):
        """The gateway takes a backend chat template only when it names a file."""
        _, inline, _ = self._parse_vllm_http(["--chat-template", "{{ messages }}"])
        assert RouterArgs.from_cli_args(inline, use_router_prefix=True).chat_template is None

        template = tmp_path / "template.jinja"
        template.write_text("{{ messages }}")
        _, from_file, _ = self._parse_vllm_http(["--chat-template", str(template)])
        router_args = RouterArgs.from_cli_args(from_file, use_router_prefix=True)
        assert router_args.chat_template == str(template)

    def test_gateway_rendered_chat_template_is_kept(self):
        """Where the gateway renders prompts, a non-file template reaches config validation."""
        for mode in ("grpc", "zmq"):
            args = argparse.Namespace(connection_mode=mode, chat_template="chatml")
            router_args = RouterArgs.from_cli_args(args, use_router_prefix=True)
            assert router_args.chat_template == "chatml"

    def test_vllm_grpc_rejects_frontend_args(self):
        def _mock_vllm_args(backend, parser):
            if backend == "vllm":
                parser.add_argument("--model", type=str)
            else:
                _import_backend_args(backend, parser)

        with (
            patch("smg.serve._import_backend_args", side_effect=_mock_vllm_args),
            patch("smg.serve._add_vllm_frontend_args") as mock_frontend_args,
        ):
            with pytest.raises(SystemExit) as exc_info:
                parse_serve_args(
                    [
                        "--backend",
                        "vllm",
                        "--connection-mode",
                        "grpc",
                        "--model",
                        "/tmp/model",
                        "--enable-auto-tool-choice",
                        "--tool-call-parser",
                        "minimax_m2",
                    ]
                )

        assert exc_info.value.code == 2
        mock_frontend_args.assert_not_called()

    def test_invalid_backend_exits(self):
        with pytest.raises(SystemExit):
            parse_serve_args(["--backend", "nonexistent"])

    def test_none_argv_uses_default(self):
        """parse_serve_args(None) should behave like empty list (default backend)."""
        with pytest.raises(SystemExit) as exc_info:
            parse_serve_args(None)
        assert exc_info.value.code == 2

    def test_help_exits_zero(self):
        """--help should display help and exit with code 0."""
        with pytest.raises(SystemExit) as exc_info:
            parse_serve_args(["--backend", "trtllm", "--help"])
        assert exc_info.value.code == 0

    def test_two_pass_extracts_backend_first(self):
        """Backend-specific args should not cause errors during pass 1."""
        # --model is only valid for trtllm; pass 1 should ignore it
        backend, args, backend_args = parse_serve_args(
            [
                "--backend",
                "trtllm",
                "--model",
                "/some/path",
            ]
        )
        assert backend == "trtllm"
        assert args.model_path == "/some/path"

    def test_unknown_arg_rejected_in_pass2(self):
        """Unknown args should be rejected by the full parser in pass 2."""
        with pytest.raises(SystemExit):
            parse_serve_args(["--backend", "sglang", "--totally-unknown-flag"])


# ---------------------------------------------------------------------------
# Worker launcher tests
# ---------------------------------------------------------------------------


def _vllm_args_without_vllm(backend: str, parser: argparse.ArgumentParser) -> None:
    """The second parse pass adds the backend's own arguments; for vllm that
    imports vLLM, absent here, so the two it needs are added by hand."""
    if backend == "vllm":
        parser.add_argument("--tensor-parallel-size", type=int, default=1)
        parser.add_argument("--model", type=str)
    else:
        _import_backend_args(backend, parser)


class TestWorkerLauncherGpuEnv:
    """Test GPU assignment via _get_tp_size() and gpu_env().

    Integration tests go through parse_serve_args to verify that CLI flags
    actually produce the correct attribute names for each launcher.
    """

    # -- Integration: CLI flags → _get_tp_size → gpu_env ---------------------

    @pytest.mark.parametrize(
        "backend, cli_flag, tp_value, expected_devices",
        [
            ("sglang", "--tp-size", "4", "0,1,2,3"),
            ("sglang", "--tensor-parallel-size", "2", "0,1"),
        ],
    )
    def test_sglang_tp_from_cli(self, backend, cli_flag, tp_value, expected_devices):
        """CLI --tp-size / --tensor-parallel-size flows through to CUDA_VISIBLE_DEVICES."""

        def _mock_sglang_args(b, parser):
            if b == "sglang":
                parser.add_argument("--tensor-parallel-size", "--tp-size", type=int, default=1)
                parser.add_argument("--model-path", type=str)
            else:
                _import_backend_args(b, parser)

        with patch("smg.serve._import_backend_args", side_effect=_mock_sglang_args):
            _, args, _ = parse_serve_args(
                ["--backend", backend, "--model-path", "/tmp/m", cli_flag, tp_value]
            )
        launcher = SglangWorkerLauncher()
        env = launcher.gpu_env(args, dp_rank=0, env={})
        assert env["CUDA_VISIBLE_DEVICES"] == expected_devices

    @pytest.mark.parametrize(
        "cli_flag, tp_value, expected_devices",
        [
            ("--tensor-parallel-size", "2", "0,1"),
        ],
    )
    def test_vllm_tp_from_cli(self, cli_flag, tp_value, expected_devices):
        """CLI --tensor-parallel-size flows through to CUDA_VISIBLE_DEVICES for vllm."""

        def _mock_vllm_args(b, parser):
            if b == "vllm":
                parser.add_argument("--tensor-parallel-size", type=int, default=1)
                parser.add_argument("--model", type=str)
            else:
                _import_backend_args(b, parser)

        with patch("smg.serve._import_backend_args", side_effect=_mock_vllm_args):
            _, args, _ = parse_serve_args(
                ["--backend", "vllm", "--model", "/tmp/m", cli_flag, tp_value]
            )
        launcher = VllmWorkerLauncher()
        env = launcher.gpu_env(args, dp_rank=0, env={})
        assert env["CUDA_VISIBLE_DEVICES"] == expected_devices

    def test_the_default_servicer_parses_without_the_servicer_package(self, monkeypatch):
        """`smg serve --backend vllm` with nothing chosen runs the servicer
        package's default (the Rust servicer): a host without the package
        parses (the worker's own entrypoint needs the package for either
        servicer and says so itself); an explicit `--servicer-impl rust` is
        refused here."""
        import builtins

        real_import = builtins.__import__

        def no_servicer_package(name, *args, **kwargs):
            if name.startswith("smg_grpc_servicer"):
                raise ImportError(name)
            return real_import(name, *args, **kwargs)

        monkeypatch.setattr(builtins, "__import__", no_servicer_package)
        with patch("smg.serve._import_backend_args", side_effect=_vllm_args_without_vllm):
            _, args, _ = parse_serve_args(["--backend", "vllm", "--model", "/tmp/m"])
            assert args.servicer_impl is None
            _, args, _ = parse_serve_args(
                ["--backend", "vllm", "--model", "/tmp/m", "--servicer-impl", "python"]
            )
            assert args.servicer_impl == "python"
            with pytest.raises(SystemExit):
                parse_serve_args(
                    ["--backend", "vllm", "--model", "/tmp/m", "--servicer-impl", "rust"]
                )

    def test_the_hook_is_checked_for_the_default_and_the_explicit_rust_choice(self, monkeypatch):
        """The vLLM hook check runs whenever the Rust servicer is the effective
        choice: softly on the default (a missing package is the worker's to
        report), hard on an explicit rust; never for an explicit python."""
        checks: list[bool] = []
        monkeypatch.setattr(
            "smg.serve._require_rust_servicer_hook", lambda explicit=True: checks.append(explicit)
        )
        with patch("smg.serve._import_backend_args", side_effect=_vllm_args_without_vllm):
            parse_serve_args(["--backend", "vllm", "--model", "/tmp/m"])
            parse_serve_args(["--backend", "vllm", "--model", "/tmp/m", "--servicer-impl", "rust"])
            parse_serve_args(
                ["--backend", "vllm", "--model", "/tmp/m", "--servicer-impl", "python"]
            )
        assert checks == [False, True]

    def test_the_hook_check_follows_an_inherited_servicer_variable_like_the_worker(
        self, monkeypatch
    ):
        """With the flag unset the worker honours an exported
        `SMG_VLLM_SERVICER_IMPL`, so the parse-time check reads the same
        choice: an inherited python skips the hook check, an inherited rust
        runs it as an explicit choice, and the flag still wins over the
        variable."""
        checks: list[bool] = []
        monkeypatch.setattr(
            "smg.serve._require_rust_servicer_hook", lambda explicit=True: checks.append(explicit)
        )
        with patch("smg.serve._import_backend_args", side_effect=_vllm_args_without_vllm):
            monkeypatch.setenv("SMG_VLLM_SERVICER_IMPL", "python")
            parse_serve_args(["--backend", "vllm", "--model", "/tmp/m"])
            assert checks == []
            parse_serve_args(["--backend", "vllm", "--model", "/tmp/m", "--servicer-impl", "rust"])
            assert checks == [True]
            monkeypatch.setenv("SMG_VLLM_SERVICER_IMPL", " RUST ")
            parse_serve_args(["--backend", "vllm", "--model", "/tmp/m"])
            assert checks == [True, True]
            parse_serve_args(
                ["--backend", "vllm", "--model", "/tmp/m", "--servicer-impl", "python"]
            )
            assert checks == [True, True]

    def test_trtllm_tp_from_cli(self):
        """CLI --tp_size flows through to CUDA_VISIBLE_DEVICES for trtllm."""
        _, args, _ = parse_serve_args(
            ["--backend", "trtllm", "--model-path", "/tmp/m", "--tp_size", "4"]
        )
        launcher = TrtllmWorkerLauncher()
        env = launcher.gpu_env(args, dp_rank=0, env={})
        assert env["CUDA_VISIBLE_DEVICES"] == "0,1,2,3"

    # -- Unit: _get_tp_size with direct Namespace (TRT-LLM config paths) ------

    @pytest.mark.parametrize(
        "launcher_class, args, expected_tp",
        [
            (TrtllmWorkerLauncher, argparse.Namespace(tp_size=8), 8),
            (TrtllmWorkerLauncher, argparse.Namespace(tensor_parallel_size=8), 8),
            (TrtllmWorkerLauncher, argparse.Namespace(), 1),
        ],
    )
    def test_get_tp_size_trtllm(self, launcher_class, args, expected_tp):
        """TRT-LLM _get_tp_size supports both tp_size and tensor_parallel_size attrs."""
        launcher = launcher_class()
        assert launcher._get_tp_size(args) == expected_tp

    # -- Unit: gpu_env math ---------------------------------------------------

    def test_gpu_env_dp_rank_0_tp_2(self):
        launcher = SglangWorkerLauncher()
        args = argparse.Namespace(tensor_parallel_size=2)
        env = launcher.gpu_env(args, dp_rank=0, env={})
        assert env["CUDA_VISIBLE_DEVICES"] == "0,1"

    def test_gpu_env_dp_rank_1_tp_2(self):
        launcher = SglangWorkerLauncher()
        args = argparse.Namespace(tensor_parallel_size=2)
        env = launcher.gpu_env(args, dp_rank=1, env={})
        assert env["CUDA_VISIBLE_DEVICES"] == "2,3"

    def test_gpu_env_dp_rank_2_tp_4(self):
        launcher = VllmWorkerLauncher()
        args = argparse.Namespace(tensor_parallel_size=4)
        env = launcher.gpu_env(args, dp_rank=2, env={})
        assert env["CUDA_VISIBLE_DEVICES"] == "8,9,10,11"

    def test_gpu_env_tp_1_default(self):
        launcher = TrtllmWorkerLauncher()
        args = argparse.Namespace()  # no tp_size → default 1
        env = launcher.gpu_env(args, dp_rank=3, env={})
        assert env["CUDA_VISIBLE_DEVICES"] == "3"

    def test_gpu_env_preserves_existing_env(self):
        launcher = SglangWorkerLauncher()
        args = argparse.Namespace(tensor_parallel_size=1)
        base_env = {"PATH": "/usr/bin", "HOME": "/root"}
        env = launcher.gpu_env(args, dp_rank=0, env=base_env)
        assert env["PATH"] == "/usr/bin"
        assert env["HOME"] == "/root"
        assert env["CUDA_VISIBLE_DEVICES"] == "0"

    def test_gpu_env_does_not_mutate_input(self):
        launcher = SglangWorkerLauncher()
        args = argparse.Namespace(tensor_parallel_size=1)
        base_env = {"FOO": "bar"}
        env = launcher.gpu_env(args, dp_rank=0, env=base_env)
        assert "CUDA_VISIBLE_DEVICES" not in base_env
        assert "CUDA_VISIBLE_DEVICES" in env

    def test_gpu_env_none_copies_os_environ(self):
        launcher = SglangWorkerLauncher()
        args = argparse.Namespace(tensor_parallel_size=1)
        with patch.dict("os.environ", {"TEST_VAR": "123"}, clear=False):
            env = launcher.gpu_env(args, dp_rank=0)
        assert env["TEST_VAR"] == "123"
        assert env["CUDA_VISIBLE_DEVICES"] == "0"

    # -- Unit: gpu_env respects existing CUDA_VISIBLE_DEVICES ----------------

    @pytest.mark.parametrize(
        "visible, tp, dp_rank, expected",
        [
            ("4", 1, 0, "4"),
            ("4,5,6,7", 2, 0, "4,5"),
            ("4,5,6,7", 2, 1, "6,7"),
            ("4,5,6,7", 1, 3, "7"),
        ],
    )
    def test_gpu_env_indexes_into_visible_pool(self, visible, tp, dp_rank, expected):
        launcher = SglangWorkerLauncher()
        args = argparse.Namespace(tensor_parallel_size=tp)
        env = launcher.gpu_env(args, dp_rank=dp_rank, env={"CUDA_VISIBLE_DEVICES": visible})
        assert env["CUDA_VISIBLE_DEVICES"] == expected

    def test_gpu_env_visible_pool_vllm(self):
        launcher = VllmWorkerLauncher()
        args = argparse.Namespace(tensor_parallel_size=2)
        env = launcher.gpu_env(args, dp_rank=1, env={"CUDA_VISIBLE_DEVICES": "4,5,6,7"})
        assert env["CUDA_VISIBLE_DEVICES"] == "6,7"

    # -- Unit: gpu_env bounds check on visible pool --------------------------

    @pytest.mark.parametrize(
        "visible, tp, dp_rank",
        [
            ("4,5", 2, 1),  # 2 GPUs, need index 2..3
            ("4", 1, 1),  # 1 GPU, need index 1
        ],
    )
    def test_gpu_env_raises_on_insufficient_visible_gpus(self, visible, tp, dp_rank):
        launcher = SglangWorkerLauncher()
        args = argparse.Namespace(tensor_parallel_size=tp)
        with pytest.raises(ValueError, match="CUDA_VISIBLE_DEVICES has"):
            launcher.gpu_env(args, dp_rank=dp_rank, env={"CUDA_VISIBLE_DEVICES": visible})

    def test_gpu_env_raises_on_invalid_tp_size(self):
        launcher = SglangWorkerLauncher()
        args = argparse.Namespace(tensor_parallel_size=0)
        with pytest.raises(ValueError, match="tp_size must be positive"):
            launcher.gpu_env(args, dp_rank=0, env={})

    def test_gpu_env_empty_visible_falls_back(self):
        launcher = SglangWorkerLauncher()
        args = argparse.Namespace(tensor_parallel_size=2)
        env = launcher.gpu_env(args, dp_rank=0, env={"CUDA_VISIBLE_DEVICES": ""})
        assert env["CUDA_VISIBLE_DEVICES"] == "0,1"


class TestFilterBackendArgs:
    """Test _filter_backend_args handles both --key value and --key=value."""

    def test_filters_key_value_pair(self):
        launcher = SglangWorkerLauncher()
        backend_args = ["--model-path", "/tmp/m", "--trust-remote-code"]
        result = launcher._filter_backend_args(backend_args, ["--model-path"])
        assert result == ["--trust-remote-code"]

    def test_filters_key_equals_value(self):
        launcher = SglangWorkerLauncher()
        backend_args = ["--model-path=/tmp/m", "--trust-remote-code"]
        result = launcher._filter_backend_args(backend_args, ["--model-path"])
        assert result == ["--trust-remote-code"]

    def test_filters_multiple_keys(self):
        launcher = SglangWorkerLauncher()
        backend_args = ["--model", "/tmp/m", "--host", "0.0.0.0", "--extra-flag"]
        result = launcher._filter_backend_args(backend_args, ["--model", "--host"])
        assert result == ["--extra-flag"]

    def test_empty_backend_args(self):
        launcher = SglangWorkerLauncher()
        assert launcher._filter_backend_args([], ["--model"]) == []

    def test_no_filter_args(self):
        launcher = SglangWorkerLauncher()
        backend_args = ["--foo", "bar"]
        assert launcher._filter_backend_args(backend_args, []) == ["--foo", "bar"]

    def test_filtered_boolean_flag_does_not_swallow_next_flag(self):
        # A filtered boolean flag has no value; the following flag must survive.
        launcher = SglangWorkerLauncher()
        backend_args = ["--trust-remote-code", "--tp-size", "2"]
        result = launcher._filter_backend_args(backend_args, ["--trust-remote-code"])
        assert result == ["--tp-size", "2"]

    def test_filtered_boolean_flag_at_end_of_args(self):
        launcher = SglangWorkerLauncher()
        backend_args = ["--tp-size", "2", "--trust-remote-code"]
        result = launcher._filter_backend_args(backend_args, ["--trust-remote-code"])
        assert result == ["--tp-size", "2"]

    def test_filtered_key_value_keeps_following_flag(self):
        launcher = SglangWorkerLauncher()
        backend_args = ["--model-path", "/tmp/m", "--trust-remote-code"]
        result = launcher._filter_backend_args(backend_args, ["--model-path"])
        assert result == ["--trust-remote-code"]


class TestZmqHandshakePort:
    """Handshake-port derivation must mirror derive_handshake_port in sockets.rs."""

    def test_matches_pinned_rust_vectors(self):
        # These MUST equal derive_handshake_port() in sockets.rs for the same path.
        assert _zmq_handshake_port("ipc:///tmp/smg-zmq/ts0.ipc") == 25152
        assert _zmq_handshake_port("ipc:///tmp/smg-zmq/ts1.ipc") == 22735
        assert _zmq_handshake_port("ipc:///tmp/smg-zmq/engine-31000") == 22714
        # The path after ipc:// is what gets hashed, so the bare path matches.
        assert _zmq_handshake_port("/tmp/smg-zmq/ts0.ipc") == 25152
        assert _zmq_handshake_port("ts0.ipc") == 23912

    def test_always_in_band(self):
        for port in range(30000, 30050):
            hp = _zmq_handshake_port(_zmq_ipc_url(port))
            assert 20000 <= hp <= 29999


class TestSglangWorkerLauncher:
    """Test SglangWorkerLauncher.build_command()."""

    def test_build_command_grpc_mode_default(self):
        """Default connection_mode is grpc, so --grpc-mode should be present."""
        launcher = SglangWorkerLauncher()
        args = argparse.Namespace(model_path="/tmp/model", connection_mode="grpc")
        backend_args = ["--model-path", "/tmp/model", "--trust-remote-code"]
        cmd = launcher.build_command(args, backend_args, "127.0.0.1", 31000)
        assert "--model-path" in cmd
        assert "/tmp/model" in cmd
        assert "--host" in cmd
        assert "127.0.0.1" in cmd
        assert "--port" in cmd
        assert "31000" in cmd
        assert "--grpc-mode" in cmd
        for arg in backend_args:
            assert arg in cmd

    def test_build_command_http_mode(self):
        """When connection_mode is http, --grpc-mode should not be present."""
        launcher = SglangWorkerLauncher()
        args = argparse.Namespace(model_path="/tmp/model", connection_mode="http")
        backend_args = ["--trust-remote-code"]
        cmd = launcher.build_command(args, backend_args, "127.0.0.1", 31000)
        assert "--grpc-mode" not in cmd
        for arg in backend_args:
            assert arg in cmd
        assert "--enable-cache-report" not in cmd

    def test_build_command_http_mode_with_token_usage_details(self):
        """When connection_mode is http and enable_token_usage_details is True,
        --enable-cache-report should be present."""
        launcher = SglangWorkerLauncher()
        args = argparse.Namespace(
            model_path="/tmp/model", connection_mode="http", enable_token_usage_details=True
        )
        backend_args = ["--trust-remote-code"]
        cmd = launcher.build_command(args, backend_args, "127.0.0.1", 31000)
        assert "--grpc-mode" not in cmd
        for arg in backend_args:
            assert arg in cmd
        assert "--enable-cache-report" in cmd

    def test_build_zmq_command_launches_headless_and_refuses_dp(self):
        launcher = SglangWorkerLauncher()
        args = argparse.Namespace(model_path="/tmp/model", connection_mode="zmq")
        cmd = launcher.build_command(args, ["--mem-fraction-static", "0.5"], "127.0.0.1", 31000)
        assert "smg_grpc_servicer.sglang.headless" in cmd
        expected_port = _zmq_handshake_port(_zmq_ipc_url(31000))
        assert cmd[cmd.index("--zmq-handshake-address") + 1] == f"tcp://127.0.0.1:{expected_port}"
        assert cmd[cmd.index("--model-path") + 1] == "/tmp/model"
        assert "--mem-fraction-static" in cmd and "--grpc-mode" not in cmd
        # DP over the SGLang ZMQ wire is not wired yet: refuse rather than
        # start ranks the gateway will not await.
        for flag in ("--dp-size", "--data-parallel-size"):
            with pytest.raises(ValueError, match="dp-size"):
                launcher.build_command(args, [flag, "2"], "127.0.0.1", 31000)

    def test_worker_url_grpc_mode(self):
        launcher = SglangWorkerLauncher()
        args = argparse.Namespace(connection_mode="grpc")
        assert launcher.worker_url(args, "127.0.0.1", 31000) == "grpc://127.0.0.1:31000"

    def test_worker_url_http_mode(self):
        launcher = SglangWorkerLauncher()
        args = argparse.Namespace(connection_mode="http")
        assert launcher.worker_url(args, "127.0.0.1", 31000) == "http://127.0.0.1:31000"

    def test_health_check_grpc_mode(self):
        launcher = SglangWorkerLauncher()
        args = argparse.Namespace(connection_mode="grpc")
        with patch("smg.serve._grpc_health_check", return_value=True) as mock:
            result = launcher.health_check(args, "127.0.0.1", 31000, 5.0)
        assert result is True
        mock.assert_called_once_with("127.0.0.1", 31000, 5.0)

    def test_health_check_http_mode(self):
        launcher = SglangWorkerLauncher()
        args = argparse.Namespace(connection_mode="http")
        with patch("smg.serve._http_health_check", return_value=True) as mock:
            result = launcher.health_check(args, "127.0.0.1", 31000, 5.0)
        assert result is True
        mock.assert_called_once_with("http://127.0.0.1:31000/health", 5.0)


class TestVllmWorkerLauncher:
    """Test VllmWorkerLauncher.build_command()."""

    def test_build_command(self):
        launcher = VllmWorkerLauncher()
        args = argparse.Namespace(model="/tmp/model", connection_mode="grpc")
        backend_args = ["--trust-remote-code"]
        cmd = launcher.build_command(args, backend_args, "0.0.0.0", 32000)
        assert "vllm.entrypoints.grpc_server" in cmd
        assert "--model" in cmd
        assert "/tmp/model" in cmd
        assert "--host" in cmd
        assert "0.0.0.0" in cmd
        assert "--port" in cmd
        assert "32000" in cmd
        for arg in backend_args:
            assert arg in cmd

    def test_rust_servicer_is_a_worker_env_flag_not_a_command(self):
        """servicer-impl rust keeps upstream's gRPC entrypoint as the command and
        selects the Rust path through the servicer package's flag in the env."""
        launcher = VllmWorkerLauncher()
        args = argparse.Namespace(model="/tmp/model", connection_mode="grpc", servicer_impl="rust")
        cmd = launcher.build_command(args, ["--max-model-len", "4096"], "0.0.0.0", 32000)
        assert "vllm.entrypoints.grpc_server" in cmd
        assert "--impl" not in cmd and "--servicer-impl" not in cmd
        env = launcher.gpu_env(args, 0, {"CUDA_VISIBLE_DEVICES": "3"})
        assert env["SMG_VLLM_SERVICER_IMPL"] == "rust"
        assert env["CUDA_VISIBLE_DEVICES"] == "3"

    def test_an_explicit_servicer_flag_overrides_an_inherited_value(self):
        """The CLI flag is authoritative: `--servicer-impl python` travels as
        python even when the operator's shell exported `rust`, an unset flag
        leaves the operator's export alone (the package default decides when
        nothing is exported), and an HTTP worker carries no servicer flag."""
        launcher = VllmWorkerLauncher()
        inherited = {"CUDA_VISIBLE_DEVICES": "0", "SMG_VLLM_SERVICER_IMPL": "rust"}
        python = argparse.Namespace(
            model="/tmp/model", connection_mode="grpc", servicer_impl="python"
        )
        env = launcher.gpu_env(python, 0, dict(inherited))
        assert env["SMG_VLLM_SERVICER_IMPL"] == "python"
        assert env["CUDA_VISIBLE_DEVICES"] == "0"
        unset = argparse.Namespace(model="/tmp/model", connection_mode="grpc", servicer_impl=None)
        assert launcher.gpu_env(unset, 0, dict(inherited))["SMG_VLLM_SERVICER_IMPL"] == "rust"
        assert "SMG_VLLM_SERVICER_IMPL" not in launcher.gpu_env(
            unset, 0, {"CUDA_VISIBLE_DEVICES": "0"}
        )
        http = argparse.Namespace(model="/tmp/model", connection_mode="http", servicer_impl="rust")
        assert "SMG_VLLM_SERVICER_IMPL" not in launcher.gpu_env(http, 0, dict(inherited))

    @pytest.mark.parametrize(
        ("mode", "version", "cap", "refused"),
        [
            ("zmq", "0.35.0", None, False),
            ("zmq", "0.35.0", "128", False),
            ("zmq", "0.35.0", " 1_28 ", False),
            ("zmq", "0.35.0", "256", True),
            ("zmq", "0.35.0", "64", True),
            ("zmq", "0.35.0", "", True),
            ("zmq", "0.34.1rc0", "64", True),
            ("zmq", "dev", "64", True),
            ("zmq", None, "64", True),
            ("zmq", "0.34.0", "64", False),
            ("zmq", "0.31.0+cu129", "64", False),
            ("grpc", "0.35.0", "256", False),
            ("http", "0.35.0", "256", False),
        ],
    )
    def test_a_direct_zmq_engine_reading_a_stop_id_cap_is_launched_only_at_128(
        self, monkeypatch, mode, version, cap, refused
    ):
        """The gateway's direct ZMQ link holds an engine of a release past 0.34.0, or of
        none it can read, to 128 stop ids."""
        import sys
        import types

        module = None if version is None else types.SimpleNamespace(__version__=version)
        monkeypatch.setitem(sys.modules, "vllm.version", module)
        launcher = VllmWorkerLauncher()
        args = argparse.Namespace(model="/tmp/model", connection_mode=mode)
        env = {"CUDA_VISIBLE_DEVICES": "0"}
        if cap is not None:
            env["VLLM_MAX_STOP_TOKEN_IDS"] = cap
        if refused:
            with pytest.raises(ValueError, match="--connection-mode grpc"):
                launcher.gpu_env(args, 0, env)
        else:
            assert launcher.gpu_env(args, 0, env).get("VLLM_MAX_STOP_TOKEN_IDS") == cap

    @pytest.mark.parametrize(
        ("engine_has_flag", "wire_dtype", "operator_args", "passed", "warned"),
        [
            (True, None, [], "--no-mm-device-do-normalize", False),
            (True, "float32", [], "--no-mm-device-do-normalize", False),
            (True, "uint8", [], "--mm-device-do-normalize", False),
            (True, " U8 ", [], "--mm-device-do-normalize", False),
            (True, None, ["--no-mm-device-do-normalize"], "--no-mm-device-do-normalize", False),
            (True, None, ["--mm-device-do-normalize"], "--no-mm-device-do-normalize", True),
            (True, "uint8", ["--no-mm-device-do-normalize"], "--mm-device-do-normalize", True),
            (False, None, [], None, False),
            (False, None, ["--no-mm-device-do-normalize"], "--no-mm-device-do-normalize", False),
            (False, "float32", [], None, False),
            (False, "uint8", [], ValueError, False),
            (False, "u8", ["--mm-device-do-normalize"], ValueError, False),
            (None, None, [], None, False),
            (None, "uint8", [], ValueError, False),
        ],
    )
    def test_a_zmq_engine_normalizes_pixels_on_device_exactly_when_the_gateway_sends_raw_bytes(
        self, monkeypatch, caplog, engine_has_flag, wire_dtype, operator_args, passed, warned
    ):
        """`engine_has_flag` None: vLLM cannot be imported. ValueError: the launch is refused."""
        import logging
        import sys
        import types

        fields = {"mm_device_do_normalize": None} if engine_has_flag else {}
        engine_args = types.SimpleNamespace(EngineArgs=type("EngineArgs", (), fields))
        monkeypatch.setitem(
            sys.modules, "vllm.engine.arg_utils", None if engine_has_flag is None else engine_args
        )
        if wire_dtype is None:
            monkeypatch.delenv("SMG_VLLM_ENCODER_INPUT_DTYPE", raising=False)
        else:
            monkeypatch.setenv("SMG_VLLM_ENCODER_INPUT_DTYPE", wire_dtype)
        args = argparse.Namespace(model="/tmp/model", connection_mode="zmq")
        backend_args = [*operator_args, "--max-model-len", "2048"]
        if passed is ValueError:
            with pytest.raises(ValueError, match="SMG_VLLM_ENCODER_INPUT_DTYPE"):
                VllmWorkerLauncher().build_command(args, backend_args, "127.0.0.1", 31000)
            return
        with caplog.at_level(logging.WARNING, logger="smg.serve"):
            cmd = VllmWorkerLauncher().build_command(args, backend_args, "127.0.0.1", 31000)
        assert [arg for arg in cmd if "device-do-normalize" in arg] == ([passed] if passed else [])
        assert cmd[cmd.index("--max-model-len") + 1] == "2048"
        assert ("Dropping" in caplog.text) == warned

    def test_build_zmq_command_defaults_to_single_engine(self):
        launcher = VllmWorkerLauncher()
        args = argparse.Namespace(model="/tmp/model", connection_mode="zmq")
        cmd = launcher.build_command(args, [], "127.0.0.1", 31000)
        assert cmd[cmd.index("--data-parallel-size") + 1] == "1"
        assert cmd[cmd.index("--data-parallel-size-local") + 1] == "1"

    def test_build_zmq_command_grouped_engine_dp(self):
        """Engine-level --data-parallel-size N launches a grouped worker:
        the launcher owns both dp flags (operator's copy is filtered) and
        emits N for size and size-local."""
        launcher = VllmWorkerLauncher()
        args = argparse.Namespace(model="/tmp/model", connection_mode="zmq")
        cmd = launcher.build_command(args, ["--data-parallel-size", "2"], "127.0.0.1", 31000)
        assert cmd.count("--data-parallel-size") == 1
        assert cmd[cmd.index("--data-parallel-size") + 1] == "2"
        assert cmd[cmd.index("--data-parallel-size-local") + 1] == "2"

    def test_build_zmq_command_grouped_engine_dp_equals_form(self):
        launcher = VllmWorkerLauncher()
        args = argparse.Namespace(model="/tmp/model", connection_mode="zmq")
        cmd = launcher.build_command(args, ["--data-parallel-size=4"], "127.0.0.1", 31000)
        assert cmd[cmd.index("--data-parallel-size") + 1] == "4"

    def test_worker_url(self):
        launcher = VllmWorkerLauncher()
        args = argparse.Namespace(connection_mode="grpc")
        assert launcher.worker_url(args, "127.0.0.1", 32000) == "grpc://127.0.0.1:32000"

    def test_health_check_delegates_to_grpc(self):
        launcher = VllmWorkerLauncher()
        args = argparse.Namespace(connection_mode="grpc")
        with patch("smg.serve._grpc_health_check", return_value=True) as mock:
            result = launcher.health_check(args, "127.0.0.1", 32000, 5.0)
        assert result is True
        mock.assert_called_once_with("127.0.0.1", 32000, 5.0)

    def test_build_command_http_mode(self):
        """When connection_mode is http, --grpc-mode should not be present."""
        launcher = VllmWorkerLauncher()
        args = argparse.Namespace(model_path="/tmp/model", connection_mode="http")
        backend_args = ["--trust-remote-code"]
        cmd = launcher.build_command(args, backend_args, "127.0.0.1", 31000)
        assert "vllm.entrypoints.openai.api_server" in cmd
        assert "vllm.entrypoints.grpc_server" not in cmd
        for arg in backend_args:
            assert arg in cmd
        assert "--enable-prompt-tokens-details" not in cmd

    def test_build_command_http_mode_with_token_usage_details(self):
        """When connection_mode is http and enable_token_usage_details is True,
        --enable-prompt-tokens-details should be present."""
        launcher = VllmWorkerLauncher()
        args = argparse.Namespace(
            model="/tmp/model", connection_mode="http", enable_token_usage_details=True
        )
        backend_args = ["--trust-remote-code"]
        cmd = launcher.build_command(args, backend_args, "127.0.0.1", 31000)
        assert "vllm.entrypoints.openai.api_server" in cmd
        assert "vllm.entrypoints.grpc_server" not in cmd
        for arg in backend_args:
            assert arg in cmd
        assert "--enable-prompt-tokens-details" in cmd


class TestTokenspeedWorkerLauncher:
    """Test TokenspeedWorkerLauncher (ZMQ direct-backend only)."""

    def test_build_zmq_command(self):
        launcher = TokenspeedWorkerLauncher()
        args = argparse.Namespace(model="/tmp/model", connection_mode="zmq")
        backend_args = ["--mem-fraction-static", "0.8"]
        cmd = launcher.build_command(args, backend_args, "127.0.0.1", 31000)

        assert "tokenspeed.cli" in cmd
        assert "serve" in cmd
        assert "--headless" in cmd
        assert "--model" in cmd
        assert "/tmp/model" in cmd
        assert "--data-parallel-address" in cmd
        assert "127.0.0.1" in cmd
        # The engine dials the handshake port SMG derives from the worker's
        # ipc:// URL; both sides must agree without a side channel.
        expected_port = _zmq_handshake_port(_zmq_ipc_url(31000))
        assert "--data-parallel-rpc-port" in cmd
        assert str(expected_port) in cmd
        assert "--zmq-engine-index" in cmd
        assert "0" in cmd
        # The launcher owns the engine's control-plane port layout: --port
        # seeds the derived cluster per worker, --dist-init-addr pins the
        # torch.distributed store at TokenSpeed's own dp==1 derivation
        # (port + 233) so dp==1 and dp>1 share one layout.
        assert cmd[cmd.index("--port") + 1] == "31000"
        assert cmd[cmd.index("--dist-init-addr") + 1] == "127.0.0.1:31233"
        for arg in backend_args:
            assert arg in cmd

    def test_build_zmq_command_passes_dp_size_through(self):
        # DP is the engine's flag: the launcher forwards it untouched and the
        # ranks each dial the shared socket set with their own identity.
        launcher = TokenspeedWorkerLauncher()
        args = argparse.Namespace(model="/tmp/model", connection_mode="zmq")
        cmd = launcher.build_command(args, ["--data-parallel-size", "2"], "127.0.0.1", 31000)

        assert cmd[cmd.index("--data-parallel-size") + 1] == "2"
        # dp>1 hard-requires the explicit store address the launcher always passes.
        assert cmd[cmd.index("--dist-init-addr") + 1] == "127.0.0.1:31233"

    def test_build_zmq_command_reflects_dist_port_below_u16_ceiling(self):
        launcher = TokenspeedWorkerLauncher()
        args = argparse.Namespace(model="/tmp/model", connection_mode="zmq")
        cmd = launcher.build_command(args, [], "127.0.0.1", 65500)

        assert cmd[cmd.index("--dist-init-addr") + 1] == f"127.0.0.1:{65500 - 233}"

    def test_dist_port_never_enters_the_handshake_band(self):
        # The handshake port is a hash of the ipc path folded into
        # 20000..=29999, so a dist port inside that band can land on some
        # worker's rpc listener — which port collides depends on the socket
        # dir (uid). The launcher must keep the dist port out of the band
        # entirely; that also implies it never equals this worker's own
        # rpc port. Sweep every worker port whose naive +233 derivation
        # lands in the band, plus the band edges and the u16 reflection.
        launcher = TokenspeedWorkerLauncher()
        args = argparse.Namespace(model="/tmp/model", connection_mode="zmq")
        ports = [*range(19767, 29767), 19766, 29767, 31000, 65500]
        for port in ports:
            cmd = launcher.build_command(args, [], "127.0.0.1", port)
            dist_port = int(cmd[cmd.index("--dist-init-addr") + 1].rsplit(":", 1)[1])
            rpc_port = _zmq_handshake_port(_zmq_ipc_url(port))
            assert not 20000 <= dist_port <= 29999, (port, dist_port)
            assert dist_port != rpc_port, (port, dist_port)
            assert dist_port != port, (port, dist_port)
            assert 1 <= dist_port <= 65535, (port, dist_port)

    def test_build_zmq_command_filters_launcher_owned_flags(self):
        launcher = TokenspeedWorkerLauncher()
        args = argparse.Namespace(model="/tmp/model", connection_mode="zmq")
        backend_args = [
            "--model",
            "/tmp/other-model",
            "--data-parallel-rpc-port",
            "1234",
            "--zmq-engine-index",
            "7",
            "--mem-fraction-static",
            "0.8",
        ]
        cmd = launcher.build_command(args, backend_args, "127.0.0.1", 31000)

        # Launcher-owned flags from backend_args must not duplicate/override.
        assert "/tmp/other-model" not in cmd
        assert "1234" not in cmd
        assert "7" not in cmd
        assert "--mem-fraction-static" in cmd
        assert "0.8" in cmd

    def test_build_zmq_command_enables_constraint_enforcement(self):
        # TokenSpeed defaults its grammar backend to none and drops wire
        # constraints without complaint, so tool_choice=required and
        # response_format=json_schema would answer as freeform text.
        launcher = TokenspeedWorkerLauncher()
        args = argparse.Namespace(model="/tmp/model", connection_mode="zmq")
        cmd = launcher.build_command(args, [], "127.0.0.1", 31000)

        assert cmd[cmd.index("--grammar-backend") + 1] == "xgrammar"
        assert "--enable-output-logprobs" in cmd

    def test_build_zmq_command_defaults_yield_to_the_operator(self):
        launcher = TokenspeedWorkerLauncher()
        args = argparse.Namespace(model="/tmp/model", connection_mode="zmq")
        cmd = launcher.build_command(args, ["--grammar-backend", "llguidance"], "127.0.0.1", 31000)

        assert cmd.count("--grammar-backend") == 1
        assert cmd[cmd.index("--grammar-backend") + 1] == "llguidance"
        # An override of one default leaves the others in place.
        assert "--enable-output-logprobs" in cmd

    def test_build_zmq_command_default_honors_equals_form(self):
        launcher = TokenspeedWorkerLauncher()
        args = argparse.Namespace(model="/tmp/model", connection_mode="zmq")
        cmd = launcher.build_command(args, ["--grammar-backend=none"], "127.0.0.1", 31000)

        assert "--grammar-backend=none" in cmd
        assert "xgrammar" not in cmd

    def test_build_command_rejects_non_zmq_modes(self):
        launcher = TokenspeedWorkerLauncher()
        for mode in ("grpc", "http"):
            args = argparse.Namespace(model="/tmp/model", connection_mode=mode)
            with pytest.raises(ValueError, match="only supports --connection-mode zmq"):
                launcher.build_command(args, [], "127.0.0.1", 31000)

    def test_worker_url_is_ipc(self):
        launcher = TokenspeedWorkerLauncher()
        args = argparse.Namespace(connection_mode="zmq")
        url = launcher.worker_url(args, "127.0.0.1", 31000)
        assert url == _zmq_ipc_url(31000)
        assert url.startswith("ipc://")

    def test_health_check_zmq_always_proceeds(self):
        # SMG binds the sockets and the engine dials in; there is nothing to
        # probe, the router's own health checker gates readiness.
        launcher = TokenspeedWorkerLauncher()
        args = argparse.Namespace(connection_mode="zmq")
        assert launcher.health_check(args, "127.0.0.1", 31000, 5.0) is True

    def test_get_tp_size(self):
        launcher = TokenspeedWorkerLauncher()
        assert launcher._get_tp_size(argparse.Namespace(tensor_parallel_size=4)) == 4
        assert launcher._get_tp_size(argparse.Namespace()) == 1


class TestTokenspeedServeParsing:
    """parse_serve_args for the tokenspeed backend (stub args, zmq guard)."""

    def test_tokenspeed_zmq_parses(self):
        backend, args, backend_args = parse_serve_args(
            [
                "--backend",
                "tokenspeed",
                "--connection-mode",
                "zmq",
                "--model",
                "/tmp/model",
                "--mem-fraction-static",
                "0.8",
            ]
        )
        assert backend == "tokenspeed"
        assert args.connection_mode == "zmq"
        assert args.model == "/tmp/model"
        # Unknown engine flags stay in backend_args for verbatim passthrough.
        assert "--mem-fraction-static" in backend_args
        assert "0.8" in backend_args

    def test_zmq_still_rejected_for_sglang_and_trtllm(self):
        for backend in ("sglang", "trtllm"):
            with pytest.raises(SystemExit) as exc_info:
                parse_serve_args(["--backend", backend, "--connection-mode", "zmq"])
            assert exc_info.value.code == 2


class TestTrtllmWorkerLauncher:
    """Test TrtllmWorkerLauncher.build_command()."""

    def test_build_command(self):
        launcher = TrtllmWorkerLauncher()
        args = argparse.Namespace(model_path="/tmp/model", connection_mode="grpc")
        backend_args = ["--config", "/tmp/config.yml"]
        cmd = launcher.build_command(args, backend_args, "0.0.0.0", 50051)
        assert "tensorrt_llm.commands.serve" in cmd
        assert "/tmp/model" in cmd
        assert "--grpc" in cmd
        assert "--host" in cmd
        assert "0.0.0.0" in cmd
        assert "--port" in cmd
        assert "50051" in cmd
        for arg in backend_args:
            assert arg in cmd

    def test_build_command_rejects_http_mode(self):
        launcher = TrtllmWorkerLauncher()
        args = argparse.Namespace(model_path="/tmp/model", connection_mode="http")
        backend_args = ["--config", "/tmp/config.yml"]
        with pytest.raises(ValueError, match="TensorRT-LLM backend only supports grpc"):
            launcher.build_command(args, backend_args, "0.0.0.0", 50051)

    def test_worker_url(self):
        launcher = TrtllmWorkerLauncher()
        args = argparse.Namespace(connection_mode="grpc")
        assert launcher.worker_url(args, "127.0.0.1", 50051) == "grpc://127.0.0.1:50051"

    def test_health_check_delegates_to_grpc(self):
        launcher = TrtllmWorkerLauncher()
        args = argparse.Namespace(connection_mode="grpc")
        with patch("smg.serve._grpc_health_check", return_value=True) as mock:
            result = launcher.health_check(args, "127.0.0.1", 50051, 5.0)
        assert result is True
        mock.assert_called_once_with("127.0.0.1", 50051, 5.0)

    def test_get_tp_size_from_config_tensor_parallel_size(self, tmp_path):
        """_get_tp_size reads tensor_parallel_size from config YAML when no args set."""
        config_file = tmp_path / "config.yaml"
        config_file.write_text("tensor_parallel_size: 4\n")
        launcher = TrtllmWorkerLauncher()
        args = argparse.Namespace(config=str(config_file))
        assert launcher._get_tp_size(args) == 4

    def test_get_tp_size_from_config_tp_size(self, tmp_path):
        """_get_tp_size reads tp_size from config YAML when tensor_parallel_size not present."""
        config_file = tmp_path / "config.yaml"
        config_file.write_text("tp_size: 2\n")
        launcher = TrtllmWorkerLauncher()
        args = argparse.Namespace(config=str(config_file))
        assert launcher._get_tp_size(args) == 2

    def test_get_tp_size_from_config_tensor_parallel_size_takes_precedence(self, tmp_path):
        """When both keys exist in config, tensor_parallel_size is used."""
        config_file = tmp_path / "config.yaml"
        config_file.write_text("tensor_parallel_size: 8\ntp_size: 2\n")
        launcher = TrtllmWorkerLauncher()
        args = argparse.Namespace(config=str(config_file))
        assert launcher._get_tp_size(args) == 8

    def test_get_tp_size_from_config_read_fails_raises(self):
        """When config file does not exist, FileNotFoundError propagates."""
        launcher = TrtllmWorkerLauncher()
        args = argparse.Namespace(config="/nonexistent/config.yaml")
        with pytest.raises(FileNotFoundError):
            launcher._get_tp_size(args)

    def test_get_tp_size_from_config_empty_or_no_keys_returns_default(self, tmp_path):
        """When config has no tp keys or is empty, warn and return default 1."""
        config_file = tmp_path / "config.yaml"
        config_file.write_text("other_key: 42\n")
        launcher = TrtllmWorkerLauncher()
        args = argparse.Namespace(config=str(config_file))
        with patch("smg.serve.logger") as mock_logger:
            result = launcher._get_tp_size(args)
        assert result == 1
        mock_logger.warning.assert_called_once()
        assert (
            "does not contain tensor_parallel_size or tp_size"
            in mock_logger.warning.call_args[0][0]
        )

    def test_get_tp_size_from_config_malformed_yaml_raises(self, tmp_path):
        """When config file contains invalid YAML, error propagates."""
        config_file = tmp_path / "bad.yaml"
        config_file.write_text("{{invalid yaml")
        launcher = TrtllmWorkerLauncher()
        args = argparse.Namespace(config=str(config_file))
        import yaml

        with pytest.raises(yaml.YAMLError):
            launcher._get_tp_size(args)


# ---------------------------------------------------------------------------
# Health check utility tests
# ---------------------------------------------------------------------------


class TestHttpHealthCheck:
    """Test _http_health_check with mocked urllib."""

    def test_returns_true_on_200(self):
        mock_resp = MagicMock()
        mock_resp.status = 200
        mock_resp.__enter__ = MagicMock(return_value=mock_resp)
        mock_resp.__exit__ = MagicMock(return_value=False)
        with patch("urllib.request.urlopen", return_value=mock_resp):
            assert _http_health_check("http://localhost:31000/health", 5.0) is True

    def test_returns_false_on_error(self):
        with patch("urllib.request.urlopen", side_effect=ConnectionError):
            assert _http_health_check("http://localhost:31000/health", 5.0) is False

    def test_returns_false_on_non_200(self):
        mock_resp = MagicMock()
        mock_resp.status = 503
        mock_resp.__enter__ = MagicMock(return_value=mock_resp)
        mock_resp.__exit__ = MagicMock(return_value=False)
        with patch("urllib.request.urlopen", return_value=mock_resp):
            assert _http_health_check("http://localhost:31000/health", 5.0) is False


class TestGrpcHealthCheck:
    """Test _grpc_health_check with mocked grpc and health stub."""

    def test_returns_true_on_serving(self):
        from grpc_health.v1 import health_pb2, health_pb2_grpc

        mock_channel = MagicMock()
        mock_stub = MagicMock()
        mock_response = MagicMock()
        mock_response.status = health_pb2.HealthCheckResponse.SERVING
        mock_stub.Check.return_value = mock_response

        with (
            patch("grpc.insecure_channel", return_value=mock_channel),
            patch.object(health_pb2_grpc, "HealthStub", return_value=mock_stub),
        ):
            assert _grpc_health_check("127.0.0.1", 31000, 5.0) is True
        mock_stub.Check.assert_called_once()

    def test_returns_false_on_error(self):
        with patch("grpc.insecure_channel", side_effect=ConnectionError):
            assert _grpc_health_check("127.0.0.1", 31000, 5.0) is False

    def test_returns_false_on_non_serving(self):
        from grpc_health.v1 import health_pb2, health_pb2_grpc

        mock_channel = MagicMock()
        mock_stub = MagicMock()
        mock_response = MagicMock()
        mock_response.status = health_pb2.HealthCheckResponse.NOT_SERVING
        mock_stub.Check.return_value = mock_response

        with (
            patch("grpc.insecure_channel", return_value=mock_channel),
            patch.object(health_pb2_grpc, "HealthStub", return_value=mock_stub),
        ):
            assert _grpc_health_check("127.0.0.1", 31000, 5.0) is False

    def test_returns_true_when_unimplemented_then_channel_ready(self):
        import grpc
        from grpc_health.v1 import health_pb2_grpc

        class UnimplementedRpcError(grpc.RpcError):
            def code(self):
                return grpc.StatusCode.UNIMPLEMENTED

        mock_channel = MagicMock()
        mock_stub = MagicMock()
        mock_stub.Check.side_effect = UnimplementedRpcError()
        mock_ready_future = MagicMock()

        with (
            patch("grpc.insecure_channel", return_value=mock_channel),
            patch.object(health_pb2_grpc, "HealthStub", return_value=mock_stub),
            patch("grpc.channel_ready_future", return_value=mock_ready_future),
        ):
            assert _grpc_health_check("127.0.0.1", 31000, 5.0) is True
        mock_ready_future.result.assert_called_once_with(timeout=5.0)

    def test_returns_false_when_unimplemented_and_channel_ready_fails(self):
        import grpc
        from grpc_health.v1 import health_pb2_grpc

        class UnimplementedRpcError(grpc.RpcError):
            def code(self):
                return grpc.StatusCode.UNIMPLEMENTED

        mock_channel = MagicMock()
        mock_stub = MagicMock()
        mock_stub.Check.side_effect = UnimplementedRpcError()
        mock_ready_future = MagicMock()
        mock_ready_future.result.side_effect = OSError("connection refused")

        with (
            patch("grpc.insecure_channel", return_value=mock_channel),
            patch.object(health_pb2_grpc, "HealthStub", return_value=mock_stub),
            patch("grpc.channel_ready_future", return_value=mock_ready_future),
        ):
            assert _grpc_health_check("127.0.0.1", 31000, 5.0) is False


# ---------------------------------------------------------------------------
# Port discovery tests
# ---------------------------------------------------------------------------


class TestFindAvailablePorts:
    """Test _find_available_ports returns correct count of ports."""

    def test_returns_requested_count(self):
        with patch("smg.serve._is_port_available", return_value=True):
            ports = _find_available_ports(31000, 3)
        assert len(ports) == 3

    def test_first_port_is_base(self):
        with patch("smg.serve._is_port_available", return_value=True):
            ports = _find_available_ports(31000, 1)
        assert ports[0] == 31000

    def test_skips_unavailable_ports(self):
        # First call: port 31000 unavailable, then 31001 available
        call_count = 0

        def mock_available(port):
            nonlocal call_count
            call_count += 1
            return port != 31000

        with patch("smg.serve._is_port_available", side_effect=mock_available):
            ports = _find_available_ports(31000, 1)
        assert ports[0] == 31001

    def test_ports_are_unique(self):
        with patch("smg.serve._is_port_available", return_value=True):
            ports = _find_available_ports(31000, 5)
        assert len(set(ports)) == 5

    def test_raises_when_no_ports_available(self):
        with patch("smg.serve._is_port_available", return_value=False):
            with pytest.raises(RuntimeError, match="Could not find"):
                _find_available_ports(65530, 10)

    @pytest.mark.parametrize(
        ("base_port", "count", "command_ports", "busy_sockets", "step", "expected"),
        [
            # A port the command of an earlier worker names.
            (31000, 2, lambda port: (port // 2,), (), 1, [31000, 31002]),
            # A port named twice by one command.
            (31000, 1, lambda port: (port, 31000), (), 1, [31001]),
            # An ipc socket a live listener holds.
            (31000, 1, lambda port: (port,), ("/s/31000",), 1, [31001]),
            # The search ends with the last port found, even next to the ceiling.
            (65535, 1, lambda port: (port,), (), 5, [65535]),
        ],
    )
    def test_a_candidate_is_taken_only_when_its_ports_and_sockets_are_its_own(
        self, base_port, count, command_ports, busy_sockets, step, expected
    ):
        with (
            patch("smg.serve._is_port_available", return_value=True),
            patch("smg.serve._is_ipc_socket_free", side_effect=lambda p: p not in busy_sockets),
            patch("smg.serve.random.randint", return_value=step),
        ):
            ports = _find_available_ports(
                base_port,
                count,
                command_ports=command_ports,
                ipc_sockets=lambda port: (f"/s/{port}",),
            )
        assert ports == expected

    def test_ipc_socket_is_free_unless_a_listener_holds_it(self):
        # A short directory: a socket path has a length limit (104 bytes on macOS).
        with tempfile.TemporaryDirectory(dir="/tmp") as directory:
            path = os.path.join(directory, "s")
            assert _is_ipc_socket_free(path)
            listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            listener.bind(path)
            listener.listen()
            assert not _is_ipc_socket_free(path)
            listener.close()
            assert _is_ipc_socket_free(path)

    def test_ipc_socket_path_holding_no_socket_is_not_free(self):
        """The gateway refuses to unlink anything but a socket at its ipc path."""
        with tempfile.TemporaryDirectory(dir="/tmp") as directory:
            regular_file = os.path.join(directory, "f")
            open(regular_file, "w").close()
            dangling_link = os.path.join(directory, "l")
            os.symlink(os.path.join(directory, "absent"), dangling_link)
            for path in (regular_file, directory, dangling_link):
                assert not _is_ipc_socket_free(path), path


class TestIsPortAvailable:
    """Test _is_port_available socket check."""

    def test_available_port(self):
        # Port 0 lets the OS pick a free port; we test a high ephemeral port
        # that is almost certainly free
        assert isinstance(_is_port_available(39999), bool)

    def test_occupied_port(self):
        import socket

        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
        try:
            assert _is_port_available(port) is False
        finally:
            s.close()


# ---------------------------------------------------------------------------
# ServeOrchestrator tests
# ---------------------------------------------------------------------------


def _make_args(**overrides):
    """Create a minimal argparse.Namespace for orchestrator tests."""
    defaults = {
        "backend": "sglang",
        "data_parallel_size": 2,
        "connection_mode": "grpc",
        "worker_host": "127.0.0.1",
        "worker_base_port": 31000,
        "worker_startup_timeout": 10,
        "model_path": "/tmp/model",
        "host": "127.0.0.1",
        "port": 8080,
        # router args with router_ prefix
        "router_policy": "cache_aware",
        "router_pd_disaggregation": False,
        "router_disable_retries": False,
        "router_disable_circuit_breaker": False,
    }
    defaults.update(overrides)
    return argparse.Namespace(**defaults)


class TestServeOrchestrator:
    """Test ServeOrchestrator lifecycle methods."""

    def test_build_router_args_keeps_listener_without_fallback(self):
        """--host/--port have no --router-* form, so disabling fallback keeps them."""
        args = _make_args(
            data_parallel_size=1, host="10.0.0.5", port=9100, router_disable_arg_fallback=True
        )
        orch = ServeOrchestrator("sglang", args, [])
        orch.workers = [(MagicMock(), 31000)]
        result = orch._build_router_args()
        assert (result.host, result.port) == ("10.0.0.5", 9100)

    def test_build_router_args_keeps_the_key_file_for_reload(self, tmp_path):
        """The gateway keeps its key file as the source, so it can reload a rotated key."""
        key_file = tmp_path / "key"
        key_file.write_text("a\n")
        args = _make_args(data_parallel_size=1, router_api_key_file=str(key_file))
        orch = ServeOrchestrator("vllm", args, [])
        orch.workers = [(MagicMock(), 31000)]
        result = orch._build_router_args()
        assert result.api_key_file == str(key_file)

    def test_build_router_args_injects_worker_urls_grpc(self):
        args = _make_args(data_parallel_size=2, connection_mode="grpc")
        backend_args = ["--model-path", "/tmp/model"]
        orch = ServeOrchestrator("sglang", args, backend_args)
        # Simulate workers already launched
        mock_proc1 = MagicMock()
        mock_proc2 = MagicMock()
        orch.workers = [(mock_proc1, 31000), (mock_proc2, 31003)]

        with patch("smg.serve.RouterArgs.from_cli_args") as mock_from_cli:
            mock_router_args = MagicMock()
            mock_from_cli.return_value = mock_router_args
            result = orch._build_router_args()

        mock_from_cli.assert_called_once_with(args, use_router_prefix=True)
        assert mock_router_args.worker_urls == [
            "grpc://127.0.0.1:31000",
            "grpc://127.0.0.1:31003",
        ]
        assert result is mock_router_args

    def test_build_router_args_http_mode(self):
        args = _make_args(data_parallel_size=2, connection_mode="http")
        backend_args = ["--model-path", "/tmp/model"]
        orch = ServeOrchestrator("sglang", args, backend_args)
        mock_proc = MagicMock()
        orch.workers = [(mock_proc, 31000), (mock_proc, 31003)]

        with patch("smg.serve.RouterArgs.from_cli_args") as mock_from_cli:
            mock_router_args = MagicMock()
            mock_from_cli.return_value = mock_router_args
            orch._build_router_args()

        assert mock_router_args.worker_urls == [
            "http://127.0.0.1:31000",
            "http://127.0.0.1:31003",
        ]

    def test_build_router_args_vllm_grpc_urls(self):
        args = _make_args(
            backend="vllm", data_parallel_size=2, model="/tmp/m", connection_mode="grpc"
        )
        backend_args = ["--model", "/tmp/m"]
        orch = ServeOrchestrator("vllm", args, backend_args)
        mock_proc = MagicMock()
        orch.workers = [(mock_proc, 32000), (mock_proc, 32003)]

        with patch("smg.serve.RouterArgs.from_cli_args") as mock_from_cli:
            mock_router_args = MagicMock()
            mock_from_cli.return_value = mock_router_args
            orch._build_router_args()

        assert mock_router_args.worker_urls == [
            "grpc://127.0.0.1:32000",
            "grpc://127.0.0.1:32003",
        ]

    def test_build_router_args_zmq_forwards_backend(self):
        """ZMQ workers cannot be runtime-probed: serve's --backend must reach
        RouterArgs so the Rust side stamps the startup workers' runtime."""
        from types import SimpleNamespace

        for backend in ("vllm", "tokenspeed"):
            args = _make_args(backend=backend, data_parallel_size=1, connection_mode="zmq")
            orch = ServeOrchestrator(backend, args, [])
            orch.workers = [(MagicMock(), 31000)]

            router_args = SimpleNamespace(
                backend="sglang",
                disable_retries=True,
                disable_circuit_breaker=True,
                policy="passthrough",
            )
            with patch("smg.serve.RouterArgs.from_cli_args", return_value=router_args):
                result = orch._build_router_args()

            assert result.backend == backend
            assert result.worker_urls == [_zmq_ipc_url(31000)]

    def test_build_router_args_engine_count_from_engine_dp(self):
        """Engine-level --data-parallel-size groups N engines on one socket set
        for both ZMQ runtimes, so the router must await N engines."""
        from types import SimpleNamespace

        for backend in ("vllm", "tokenspeed"):
            args = _make_args(backend=backend, data_parallel_size=1, connection_mode="zmq")
            orch = ServeOrchestrator(backend, args, ["--data-parallel-size", "2"])
            orch.workers = [(MagicMock(), 31000)]

            router_args = SimpleNamespace(
                backend="sglang",
                engine_count=None,
                disable_retries=True,
                disable_circuit_breaker=True,
                policy="passthrough",
            )
            with patch("smg.serve.RouterArgs.from_cli_args", return_value=router_args):
                result = orch._build_router_args()

            assert result.engine_count == 2, backend

    def test_build_router_args_engine_count_unset_without_engine_dp(self):
        """An ungrouped ZMQ launch leaves engine_count alone (defaults to 1)."""
        from types import SimpleNamespace

        args = _make_args(backend="tokenspeed", data_parallel_size=1, connection_mode="zmq")
        orch = ServeOrchestrator("tokenspeed", args, [])
        orch.workers = [(MagicMock(), 31000)]

        router_args = SimpleNamespace(
            backend="sglang",
            engine_count=None,
            disable_retries=True,
            disable_circuit_breaker=True,
            policy="passthrough",
        )
        with patch("smg.serve.RouterArgs.from_cli_args", return_value=router_args):
            result = orch._build_router_args()

        assert result.engine_count is None

    def test_build_router_args_grpc_keeps_router_backend(self):
        """Off the ZMQ path the router backend stays whatever --router-backend
        chose (gRPC/HTTP workers keep runtime auto-detection)."""
        from types import SimpleNamespace

        args = _make_args(backend="vllm", data_parallel_size=1, connection_mode="grpc")
        orch = ServeOrchestrator("vllm", args, [])
        orch.workers = [(MagicMock(), 31000)]

        router_args = SimpleNamespace(
            backend="sglang",
            disable_retries=True,
            disable_circuit_breaker=True,
            policy="passthrough",
        )
        with patch("smg.serve.RouterArgs.from_cli_args", return_value=router_args):
            result = orch._build_router_args()

        assert result.backend == "sglang"

    def test_build_router_args_dp1_disables_retries_and_cb(self):
        """With dp<=1, router-level retries and circuit breaker are auto-disabled."""
        from types import SimpleNamespace

        args = _make_args(data_parallel_size=1)
        orch = ServeOrchestrator("sglang", args, ["--model-path", "/tmp/model"])
        orch.workers = [(MagicMock(), 31000)]

        router_args = SimpleNamespace(
            disable_retries=False, disable_circuit_breaker=False, policy="cache_aware"
        )
        with patch("smg.serve.RouterArgs.from_cli_args", return_value=router_args):
            result = orch._build_router_args()

        assert result.disable_retries is True
        assert result.disable_circuit_breaker is True
        assert result.worker_urls == ["grpc://127.0.0.1:31000"]

    def test_build_router_args_dp2_preserves_retries_and_cb(self):
        """With dp>1, router-level retries and circuit breaker are left untouched."""
        from types import SimpleNamespace

        args = _make_args(data_parallel_size=2)
        orch = ServeOrchestrator("sglang", args, ["--model-path", "/tmp/model"])
        orch.workers = [(MagicMock(), 31000), (MagicMock(), 31003)]

        router_args = SimpleNamespace(
            disable_retries=False, disable_circuit_breaker=False, policy="cache_aware"
        )
        with patch("smg.serve.RouterArgs.from_cli_args", return_value=router_args):
            result = orch._build_router_args()

        assert result.disable_retries is False
        assert result.disable_circuit_breaker is False

    def test_build_router_args_dp1_respects_explicit_disable(self):
        """dp=1 auto-disable is a no-op when user already disabled retries/cb."""
        from types import SimpleNamespace

        args = _make_args(data_parallel_size=1)
        orch = ServeOrchestrator("sglang", args, ["--model-path", "/tmp/model"])
        orch.workers = [(MagicMock(), 31000)]

        router_args = SimpleNamespace(
            disable_retries=True, disable_circuit_breaker=True, policy="cache_aware"
        )
        with patch("smg.serve.RouterArgs.from_cli_args", return_value=router_args):
            result = orch._build_router_args()

        assert result.disable_retries is True
        assert result.disable_circuit_breaker is True

    def test_build_router_args_dp1_forces_passthrough_policy(self):
        """dp<=1 overrides an explicit --policy with passthrough (single backend)."""
        from types import SimpleNamespace

        args = _make_args(data_parallel_size=1)
        orch = ServeOrchestrator("sglang", args, ["--model-path", "/tmp/model"])
        orch.workers = [(MagicMock(), 31000)]

        # User explicitly asked for cache_aware; dp<=1 must override it.
        router_args = SimpleNamespace(
            disable_retries=False, disable_circuit_breaker=False, policy="cache_aware"
        )
        with patch("smg.serve.RouterArgs.from_cli_args", return_value=router_args):
            result = orch._build_router_args()

        assert result.policy == "passthrough"

    def test_build_router_args_dp2_preserves_policy(self):
        """dp>1 leaves the chosen policy untouched."""
        from types import SimpleNamespace

        args = _make_args(data_parallel_size=2)
        orch = ServeOrchestrator("sglang", args, ["--model-path", "/tmp/model"])
        orch.workers = [(MagicMock(), 31000), (MagicMock(), 31003)]

        router_args = SimpleNamespace(
            disable_retries=False, disable_circuit_breaker=False, policy="cache_aware"
        )
        with patch("smg.serve.RouterArgs.from_cli_args", return_value=router_args):
            result = orch._build_router_args()

        assert result.policy == "cache_aware"

    def test_cleanup_workers_handles_already_dead_process(self):
        args = _make_args()
        backend_args = ["--model-path", "/tmp/model"]
        orch = ServeOrchestrator("sglang", args, backend_args)
        mock_proc = MagicMock()
        mock_proc.pid = 99999
        mock_proc.wait.return_value = 0
        orch.workers = [(mock_proc, 31000)]

        # killpg raises ProcessLookupError (process already dead)
        with patch("os.killpg", side_effect=ProcessLookupError):
            orch._cleanup_workers()  # should not raise

        mock_proc.wait.assert_called_once()

    def test_cleanup_workers_sigkill_on_timeout(self):
        args = _make_args()
        backend_args = ["--model-path", "/tmp/model"]
        orch = ServeOrchestrator("sglang", args, backend_args)
        mock_proc = MagicMock()
        mock_proc.pid = 12345
        mock_proc.wait.side_effect = subprocess.TimeoutExpired(cmd="test", timeout=30)
        orch.workers = [(mock_proc, 31000)]

        with patch("os.killpg") as mock_killpg:
            orch._cleanup_workers()

        # First call is SIGTERM, second is SIGKILL after timeout
        assert mock_killpg.call_count == 2
        mock_killpg.assert_any_call(12345, signal.SIGTERM)
        mock_killpg.assert_any_call(12345, signal.SIGKILL)

    def test_cleanup_workers_empty_list(self):
        args = _make_args()
        backend_args = ["--model-path", "/tmp/model"]
        orch = ServeOrchestrator("sglang", args, backend_args)
        orch.workers = []
        # Should be a no-op
        orch._cleanup_workers()

    def test_signal_handler_sets_guard_flag(self):
        args = _make_args()
        backend_args = ["--model-path", "/tmp/model"]
        orch = ServeOrchestrator("sglang", args, backend_args)
        orch.workers = []

        assert orch._shutting_down is False
        with pytest.raises(SystemExit) as exc_info:
            orch._signal_handler(signal.SIGINT, None)
        assert exc_info.value.code == 128 + signal.SIGINT
        assert orch._shutting_down is True

    def test_signal_handler_guard_prevents_reentry(self):
        args = _make_args()
        backend_args = ["--model-path", "/tmp/model"]
        orch = ServeOrchestrator("sglang", args, backend_args)
        orch._shutting_down = True

        # Should return immediately without calling sys.exit
        orch._signal_handler(signal.SIGINT, None)

    def test_trtllm_orchestrator_launches_grpc_workers(self):
        args = _make_args(
            backend="trtllm", data_parallel_size=1, model="/tmp/m", connection_mode="grpc"
        )
        backend_args = ["--config", "/tmp/config.yml"]
        orch = ServeOrchestrator("trtllm", args, backend_args)

        with patch("smg.serve._find_available_ports", return_value=[50051]):
            with patch.object(orch.launcher, "launch") as mock_launch:
                mock_launch.return_value = MagicMock(pid=1234)
                orch._launch_workers()

        assert len(orch.workers) == 1
        assert orch.workers[0][1] == 50051

    @pytest.mark.parametrize(
        ("backend", "mode", "listeners", "busy", "base_port", "workers", "worker_ports"),
        [
            ("vllm", "http", {"port": 8080}, (), 8080, 1, [8081]),
            ("vllm", "http", {"port": 8080}, (), 8079, 2, [8079, 8081]),
            ("vllm", "http", {"port": 8080}, (), 31000, 2, [31000, 31001]),
            (
                "vllm",
                "http",
                {"port": 28999, "router_prometheus_port": 29000},
                (),
                28999,
                1,
                [29001],
            ),
            ("vllm", "http", {"router_admin_port": 31000}, (), 31000, 1, [31001]),
            ("vllm", "http", {"router_health_check_port": 31000}, (), 31000, 1, [31001]),
            (
                "vllm",
                "http",
                {"router_enable_mesh": True, "router_mesh_port": 31000},
                (),
                31000,
                1,
                [31001],
            ),
            ("vllm", "http", {"router_mesh_port": 31000}, (), 31000, 1, [31000]),
            ("vllm", "http", {}, (31000,), 31000, 1, [31001]),
            # ZMQ, socket directory pinned: handshakes 26477 -> 28993, 31000 -> 25567.
            ("vllm", "zmq", {"port": 26477}, (), 26477, 1, [26477]),
            ("vllm", "zmq", {"port": 28993}, (), 26477, 1, [26478]),
            ("vllm", "zmq", {}, (25567,), 31000, 1, [31001]),
            ("sglang", "zmq", {"port": 31000}, (), 31000, 1, [31001]),
            ("sglang", "zmq", {}, (25567,), 31000, 1, [31001]),
            # TokenSpeed's store port for 31000 is 31233.
            ("tokenspeed", "zmq", {"router_prometheus_port": 31233}, (), 31000, 1, [31001]),
            ("tokenspeed", "zmq", {}, (31233,), 31000, 1, [31001]),
            ("tokenspeed", "zmq", {}, (25567,), 31000, 1, [31001]),
        ],
    )
    def test_launch_workers_takes_no_port_a_listener_or_another_process_holds(
        self, backend, mode, listeners, busy, base_port, workers, worker_ports, monkeypatch
    ):
        """No TCP port a worker's command names is a gateway listener or already in use."""
        monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
        monkeypatch.delenv("VLLM_MAX_STOP_TOKEN_IDS", raising=False)
        monkeypatch.setattr("smg.serve._ZMQ_SOCKET_DIR", "/tmp/smg-zmq-test")
        args = _make_args(
            backend=backend,
            connection_mode=mode,
            worker_base_port=base_port,
            data_parallel_size=workers,
            **listeners,
        )
        orch = ServeOrchestrator(backend, args, [])
        with (
            patch("smg.serve._is_port_available", side_effect=lambda port: port not in busy),
            patch("smg.serve._is_ipc_socket_free", return_value=True),
            patch("smg.serve.random.randint", return_value=1),
            patch.object(orch.launcher, "launch", return_value=MagicMock(pid=1)),
        ):
            orch._launch_workers()
        assert [port for _, port in orch.workers] == worker_ports

    @pytest.mark.parametrize(
        ("backend", "mode", "worker_args", "environ", "worker_ports"),
        [
            # The store port of TokenSpeed's worker on 31000 is 31233; its handshake is 25567.
            (
                "tokenspeed",
                "zmq",
                ["--kv-events-config", '{"endpoint":"tcp://*:31233"}'],
                {},
                [31001],
            ),
            ("tokenspeed", "zmq", ["--some-port=31233"], {}, [31001]),
            ("sglang", "zmq", ["--disaggregation-bootstrap-port", "25567"], {}, [31001]),
            ("sglang", "zmq", ["--dist-init-addr", "127.0.0.1:31000"], {}, [31001]),
            ("sglang", "grpc", [], {"SMG_SGLANG_SERVICER_METRICS_PORT": "31000"}, [31001]),
            ("trtllm", "grpc", [], {"SMG_TRTLLM_SERVICER_METRICS_PORT": "31000"}, [31001]),
            # Only a gRPC worker starts the servicer that binds the metrics port.
            ("vllm", "http", [], {"SMG_VLLM_SERVICER_METRICS_PORT": "31000"}, [31000]),
            ("sglang", "zmq", [], {"SMG_SGLANG_SERVICER_METRICS_PORT": "31000"}, [31000]),
            ("tokenspeed", "zmq", [], {"SMG_TOKENSPEED_SERVICER_METRICS_PORT": "31000"}, [31000]),
            # A value read as a port though it is none only skips a candidate.
            (
                "vllm",
                "grpc",
                ["--served-model-name", "checkpoint:31000"],
                {"SMG_VLLM_SERVICER_METRICS_PORT": "31001"},
                [31002],
            ),
        ],
    )
    def test_launch_workers_takes_no_port_a_listener_of_the_worker_holds(
        self, backend, mode, worker_args, environ, worker_ports, monkeypatch
    ):
        """No port a worker's options or environment give its own listeners is a worker's port."""
        monkeypatch.setattr("smg.serve._ZMQ_SOCKET_DIR", "/tmp/smg-zmq-test")
        for name, value in environ.items():
            monkeypatch.setenv(name, value)
        args = _make_args(
            backend=backend, connection_mode=mode, worker_base_port=31000, data_parallel_size=1
        )
        orch = ServeOrchestrator(backend, args, worker_args)
        with (
            patch("smg.serve._is_port_available", return_value=True),
            patch("smg.serve._is_ipc_socket_free", return_value=True),
            patch("smg.serve.random.randint", return_value=1),
            patch.object(orch.launcher, "launch", return_value=MagicMock(pid=1)),
        ):
            orch._launch_workers()
        assert [port for _, port in orch.workers] == worker_ports

    @pytest.mark.parametrize(
        ("backend", "mode"),
        [
            ("sglang", "http"),
            ("sglang", "grpc"),
            ("sglang", "zmq"),
            ("vllm", "http"),
            ("vllm", "grpc"),
            ("vllm", "zmq"),
            ("tokenspeed", "zmq"),
            ("trtllm", "grpc"),
        ],
    )
    def test_command_ports_are_the_tcp_ports_the_command_names(self, backend, mode):
        """The port check covers exactly the ports a worker's command line hands it."""
        args = _make_args(backend=backend, connection_mode=mode)
        launcher = BACKEND_LAUNCHERS[backend]()
        cmd = launcher.build_command(args, [], "127.0.0.1", 31000)
        port_flags = {
            "--port",
            "--data-parallel-rpc-port",
            "--dist-init-addr",
            "--zmq-handshake-address",
        }
        named = {
            int(value.rsplit(":", 1)[-1]) for flag, value in zip(cmd, cmd[1:]) if flag in port_flags
        }
        assert set(launcher.command_ports(args, 31000)) == named

    def test_launch_workers_passes_gpu_env(self):
        """_launch_workers passes CUDA_VISIBLE_DEVICES via gpu_env for each dp_rank."""
        args = _make_args(data_parallel_size=2, tensor_parallel_size=2, connection_mode="grpc")
        backend_args = ["--model-path", "/tmp/model"]
        orch = ServeOrchestrator("sglang", args, backend_args)

        launched_envs = []

        def capture_launch(a, b, host, port, env):
            launched_envs.append(env)
            mock_proc = MagicMock()
            mock_proc.pid = 1000 + port
            return mock_proc

        with patch("smg.serve._find_available_ports", return_value=[31000, 31003]):
            with patch.object(orch.launcher, "launch", side_effect=capture_launch):
                orch._launch_workers()

        assert len(launched_envs) == 2
        assert launched_envs[0]["CUDA_VISIBLE_DEVICES"] == "0,1"
        assert launched_envs[1]["CUDA_VISIBLE_DEVICES"] == "2,3"
        assert launched_envs[0]["PYTHONUNBUFFERED"] == "1"
        assert launched_envs[1]["PYTHONUNBUFFERED"] == "1"


class TestIpv6WorkerHosts:
    """Worker URLs, health-check targets and the port probe handle an IPv6 worker host."""

    @pytest.mark.parametrize(("mode", "scheme"), [("grpc", "grpc"), ("http", "http")])
    def test_worker_url_brackets_ipv6_literals(self, mode, scheme):
        launcher = VllmWorkerLauncher()
        args = argparse.Namespace(connection_mode=mode)
        assert launcher.worker_url(args, "::1", 31000) == f"{scheme}://[::1]:31000"
        assert launcher.worker_url(args, "fd00::1", 31000) == f"{scheme}://[fd00::1]:31000"
        assert launcher.worker_url(args, "[::1]", 31000) == f"{scheme}://[::1]:31000"
        assert launcher.worker_url(args, "127.0.0.1", 31000) == f"{scheme}://127.0.0.1:31000"
        assert launcher.worker_url(args, "localhost", 31000) == f"{scheme}://localhost:31000"

    def test_http_health_check_url_brackets_ipv6_literals(self):
        launcher = VllmWorkerLauncher()
        args = argparse.Namespace(connection_mode="http")
        with patch("smg.serve._http_health_check", return_value=True) as check:
            assert launcher.health_check(args, "fd00::1", 8000, 1.0)
            assert launcher.health_check(args, "127.0.0.1", 8000, 1.0)
        assert [c.args[0] for c in check.call_args_list] == [
            "http://[fd00::1]:8000/health",
            "http://127.0.0.1:8000/health",
        ]

    def test_grpc_health_check_dials_a_bracketed_target(self):
        pytest.importorskip("grpc")
        with patch("grpc.insecure_channel", side_effect=RuntimeError("stop")) as channel:
            assert _grpc_health_check("::1", 31000, 1.0) is False
            assert _grpc_health_check("worker-0", 31000, 1.0) is False
        assert [c.args[0] for c in channel.call_args_list] == ["[::1]:31000", "worker-0:31000"]

    def test_port_busy_on_ipv6_loopback_is_not_available(self):
        import socket

        try:
            holder = socket.socket(socket.AF_INET6, socket.SOCK_STREAM)
            holder.bind(("::1", 0))
        except OSError:
            pytest.skip("no IPv6 loopback on this host")
        with holder:
            port = holder.getsockname()[1]
            assert _is_port_available(port) is False

    def test_port_busy_on_ipv4_loopback_is_not_available(self):
        import socket

        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as holder:
            holder.bind(("127.0.0.1", 0))
            port = holder.getsockname()[1]
            assert _is_port_available(port) is False

    def test_free_port_is_available(self):
        import socket

        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
            probe.bind(("127.0.0.1", 0))
            port = probe.getsockname()[1]
        assert _is_port_available(port) is True


class TestWorkerLaunchLog:
    """The logged worker launch never shows an option value."""

    def test_launch_log_has_no_option_values(self, caplog):
        args = argparse.Namespace(model="/tmp/model", connection_mode="http")
        backend_args = [
            "--api-k",
            "k1",
            "k2",
            "--api-key=k3",
            "--chat-template",
            "--- {{ secret_template }}",
        ]
        with patch("smg.serve.subprocess.Popen"), caplog.at_level("INFO", logger="smg.serve"):
            VllmWorkerLauncher().launch(args, backend_args, "127.0.0.1", 31000, env={})
        logged = caplog.text
        assert "Launching worker:" in logged
        for secret in ("k1", "k2", "k3", "secret_template", "/tmp/model", "127.0.0.1"):
            assert secret not in logged
