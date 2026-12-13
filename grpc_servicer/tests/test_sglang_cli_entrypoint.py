"""Tests for the standalone SGLang gRPC servicer CLI entrypoint."""

from __future__ import annotations

import os
import subprocess
import sys
import types
from pathlib import Path
from unittest.mock import Mock

import pytest


def _install_stubs(
    monkeypatch,
    *,
    server_args=None,
    serve_grpc_coro=None,
    epd_run_server=None,
    servicer_impl: str = "rust",
):
    calls: list[tuple] = []
    sentinel_args = (
        server_args if server_args is not None else types.SimpleNamespace(enable_metrics=False)
    )

    sglang_pkg = types.ModuleType("sglang")
    srt_pkg = types.ModuleType("sglang.srt")
    plugins_mod = types.ModuleType("sglang.srt.plugins")
    server_args_mod = types.ModuleType("sglang.srt.server_args")
    utils_mod = types.ModuleType("sglang.srt.utils")
    servicer_server_mod = types.ModuleType("smg_grpc_servicer.sglang.server")
    servicer_rust_mod = types.ModuleType("smg_grpc_servicer.sglang.rust")
    epd_launcher_mod = types.ModuleType("smg_grpc_servicer.sglang.epd_launcher")

    def fake_kill(pid, *, include_parent):
        calls.append(("kill", pid, include_parent))

    kill_mock = Mock(side_effect=fake_kill)

    def fake_load_plugins():
        calls.append(("load_plugins",))

    def fake_prepare_server_args(argv):
        calls.append(("prepare_server_args", list(argv)))
        return sentinel_args

    def fake_configure_logger(args):
        calls.append(("configure_logger", args))

    if serve_grpc_coro is None:

        async def serve_grpc_coro(args):
            calls.append(("serve_grpc", args))

    if epd_run_server is None:

        def epd_run_server(args):
            calls.append(("epd_run_server", args))

    plugins_mod.load_plugins = fake_load_plugins
    server_args_mod.prepare_server_args = fake_prepare_server_args
    utils_mod.configure_logger = fake_configure_logger
    utils_mod.kill_process_tree = kill_mock
    servicer_server_mod.serve_grpc = serve_grpc_coro
    servicer_rust_mod.servicer_impl_source = lambda _args: (servicer_impl, "flag")
    epd_launcher_mod.run_server = epd_run_server

    for name, mod in (
        ("sglang", sglang_pkg),
        ("sglang.srt", srt_pkg),
        ("sglang.srt.plugins", plugins_mod),
        ("sglang.srt.server_args", server_args_mod),
        ("sglang.srt.utils", utils_mod),
        ("smg_grpc_servicer.sglang.server", servicer_server_mod),
        ("smg_grpc_servicer.sglang.rust", servicer_rust_mod),
        ("smg_grpc_servicer.sglang.epd_launcher", epd_launcher_mod),
    ):
        monkeypatch.setitem(sys.modules, name, mod)

    return calls, sentinel_args, kill_mock


def test_sglang_cli_main_loads_plugins_configures_logger_and_runs_serve_grpc(monkeypatch):
    monkeypatch.delenv("SMG_SGLANG_EPD", raising=False)
    calls, sentinel_args, kill_mock = _install_stubs(monkeypatch)

    from smg_grpc_servicer.sglang.__main__ import main

    main(["--model-path", "test-model", "--port", "50051", "--servicer-impl", "rust"])

    assert calls[:4] == [
        ("load_plugins",),
        (
            "prepare_server_args",
            ["--model-path", "test-model", "--port", "50051", "--servicer-impl", "rust"],
        ),
        ("configure_logger", sentinel_args),
        ("serve_grpc", sentinel_args),
    ]
    kill_mock.assert_called_once_with(os.getpid(), include_parent=False)


def test_sglang_cli_main_cleans_up_process_tree_on_system_exit(monkeypatch):
    monkeypatch.delenv("SMG_SGLANG_EPD", raising=False)

    async def failing_serve_grpc(_server_args):
        raise SystemExit(2)

    _, _, kill_mock = _install_stubs(monkeypatch, serve_grpc_coro=failing_serve_grpc)

    from smg_grpc_servicer.sglang.__main__ import main

    with pytest.raises(SystemExit) as exc_info:
        main(["--model-path", "test-model"])

    assert exc_info.value.code == 2
    kill_mock.assert_called_once_with(os.getpid(), include_parent=False)


def test_sglang_cli_main_delegates_to_managed_epd_when_enabled(monkeypatch):
    monkeypatch.setenv("SMG_SGLANG_EPD", "1")
    monkeypatch.delenv("SGLANG_PLUGINS", raising=False)
    calls, sentinel_args, kill_mock = _install_stubs(monkeypatch)

    from smg_grpc_servicer.sglang.__main__ import main

    main(["--model-path", "test-model", "--disaggregation-mode", "prefill"])

    assert ("epd_run_server", sentinel_args) in calls
    assert not any(call[0] == "serve_grpc" for call in calls)
    kill_mock.assert_called_once_with(os.getpid(), include_parent=False)


def test_sglang_cli_main_allows_managed_epd_when_plugin_in_allowlist(monkeypatch):
    monkeypatch.setenv("SMG_SGLANG_EPD", "1")
    monkeypatch.setenv("SGLANG_PLUGINS", "smg-zmq, smg-managed-epd")
    calls, sentinel_args, kill_mock = _install_stubs(monkeypatch)

    from smg_grpc_servicer.sglang.__main__ import main

    main(["--model-path", "test-model", "--disaggregation-mode", "prefill"])

    assert ("epd_run_server", sentinel_args) in calls
    assert not any(call[0] == "serve_grpc" for call in calls)
    kill_mock.assert_called_once_with(os.getpid(), include_parent=False)


def test_sglang_cli_main_rejects_managed_pd_when_epd_plugin_excluded(monkeypatch, caplog):
    monkeypatch.setenv("SMG_SGLANG_EPD", "1")
    monkeypatch.setenv("SGLANG_PLUGINS", "smg-zmq")
    calls, _, kill_mock = _install_stubs(monkeypatch)

    from smg_grpc_servicer.sglang.__main__ import main

    with caplog.at_level("ERROR"), pytest.raises(SystemExit) as exc_info:
        main(["--model-path", "test-model", "--disaggregation-mode", "prefill"])

    assert exc_info.value.code == 2
    assert "[smg-managed-epd]" in caplog.text
    assert not any(call[0] == "epd_run_server" for call in calls)
    assert not any(call[0] == "serve_grpc" for call in calls)
    kill_mock.assert_called_once_with(os.getpid(), include_parent=False)


def test_sglang_cli_main_rejects_managed_epd_when_plugin_excluded(monkeypatch, caplog):
    monkeypatch.setenv("SMG_SGLANG_EPD", "1")
    monkeypatch.setenv("SGLANG_PLUGINS", "smg-servicer")
    calls, _, kill_mock = _install_stubs(monkeypatch)

    from smg_grpc_servicer.sglang.__main__ import main

    with caplog.at_level("ERROR"), pytest.raises(SystemExit) as exc_info:
        main(["--model-path", "test-model", "--disaggregation-mode", "prefill"])

    assert exc_info.value.code == 2
    assert "smg-managed-epd" in caplog.text
    assert "smg-zmq" in caplog.text
    assert not any(call[0] == "epd_run_server" for call in calls)
    assert not any(call[0] == "serve_grpc" for call in calls)
    kill_mock.assert_called_once_with(os.getpid(), include_parent=False)


def test_sglang_cli_main_rejects_managed_pd_when_zmq_plugin_excluded(monkeypatch, caplog):
    monkeypatch.setenv("SMG_SGLANG_EPD", "1")
    monkeypatch.setenv("SGLANG_PLUGINS", "smg-servicer,smg-managed-epd")
    calls, _, kill_mock = _install_stubs(monkeypatch)

    from smg_grpc_servicer.sglang.__main__ import main

    with caplog.at_level("ERROR"), pytest.raises(SystemExit) as exc_info:
        main(["--model-path", "test-model", "--disaggregation-mode", "prefill"])

    assert exc_info.value.code == 2
    assert "smg-zmq" in caplog.text
    assert not any(call[0] == "epd_run_server" for call in calls)
    kill_mock.assert_called_once_with(os.getpid(), include_parent=False)


def test_sglang_cli_main_allows_managed_encoder_without_zmq_plugin(monkeypatch):
    monkeypatch.setenv("SMG_SGLANG_EPD", "1")
    monkeypatch.setenv("SGLANG_PLUGINS", "smg-managed-epd")
    args = types.SimpleNamespace(enable_metrics=False, encoder_only=True)
    calls, _, kill_mock = _install_stubs(monkeypatch, server_args=args)

    from smg_grpc_servicer.sglang.__main__ import main

    main(["--model-path", "test-model", "--encoder-only"])

    assert ("epd_run_server", args) in calls
    kill_mock.assert_called_once_with(os.getpid(), include_parent=False)


def test_sglang_cli_main_exits_2_on_managed_epd_servicer_config_error(monkeypatch):
    from smg_grpc_servicer.rust_lifecycle import ServicerConfigError

    monkeypatch.setenv("SMG_SGLANG_EPD", "1")
    monkeypatch.delenv("SGLANG_PLUGINS", raising=False)

    def bad_epd_run_server(_args):
        raise ServicerConfigError("invalid SMG_SGLANG_SERVICER_IMPL")

    _, _, kill_mock = _install_stubs(monkeypatch, epd_run_server=bad_epd_run_server)

    from smg_grpc_servicer.sglang.__main__ import main

    with pytest.raises(SystemExit) as exc_info:
        main(["--model-path", "test-model", "--disaggregation-mode", "prefill"])

    assert exc_info.value.code == 2
    kill_mock.assert_called_once_with(os.getpid(), include_parent=False)


def test_sglang_cli_main_defaults_tokenizer_path_to_model_path(monkeypatch):
    monkeypatch.delenv("SMG_SGLANG_EPD", raising=False)
    args = types.SimpleNamespace(
        model_path="Qwen/Qwen3-0.6B", tokenizer_path=None, enable_metrics=False
    )
    _install_stubs(monkeypatch, server_args=args)

    from smg_grpc_servicer.sglang.__main__ import main

    main(["--model-path", "Qwen/Qwen3-0.6B"])

    assert args.tokenizer_path == "Qwen/Qwen3-0.6B"


def test_sglang_cli_main_preserves_explicit_tokenizer_path(monkeypatch):
    monkeypatch.delenv("SMG_SGLANG_EPD", raising=False)
    args = types.SimpleNamespace(
        model_path="Qwen/Qwen3-0.6B", tokenizer_path="custom/tokenizer", enable_metrics=False
    )
    _install_stubs(monkeypatch, server_args=args)

    from smg_grpc_servicer.sglang.__main__ import main

    main(["--model-path", "Qwen/Qwen3-0.6B", "--tokenizer-path", "custom/tokenizer"])

    assert args.tokenizer_path == "custom/tokenizer"


def test_sglang_cli_main_rejects_python_servicer_with_enable_metrics(monkeypatch):
    monkeypatch.delenv("SMG_SGLANG_EPD", raising=False)
    args = types.SimpleNamespace(enable_metrics=True)
    calls, _, kill_mock = _install_stubs(monkeypatch, server_args=args, servicer_impl="python")

    from smg_grpc_servicer.sglang.__main__ import main

    with pytest.raises(SystemExit) as exc_info:
        main(["--model-path", "test-model", "--servicer-impl", "python", "--enable-metrics"])

    assert exc_info.value.code == 2
    assert not any(call[0] == "serve_grpc" for call in calls)
    kill_mock.assert_called_once_with(os.getpid(), include_parent=False)


def test_sglang_cli_help_lists_smg_plugin_flags_when_sglang_installed():
    pytest.importorskip("sglang")
    env = dict(os.environ)
    root = str(Path(__file__).resolve().parents[1])
    env["PYTHONPATH"] = os.pathsep.join(
        p for p in (root, env.get("SMG_GRPC_PROTO_PATH", ""), env.get("PYTHONPATH", "")) if p
    )
    result = subprocess.run(
        [sys.executable, "-m", "smg_grpc_servicer.sglang", "--help"],
        capture_output=True,
        text=True,
        check=False,
        env=env,
    )
    assert result.returncode == 0, result.stderr
    for flag in ("--servicer-impl", "--metrics-port", "--metrics-host"):
        assert flag in result.stdout
