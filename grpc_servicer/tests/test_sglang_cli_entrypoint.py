"""Tests for the standalone SGLang gRPC servicer CLI entrypoint."""

from __future__ import annotations

import sys
import types


def test_sglang_cli_main_loads_plugins_parses_args_and_runs_serve_grpc(monkeypatch):
    calls: list[tuple] = []
    sentinel_args = object()

    sglang_pkg = types.ModuleType("sglang")
    srt_pkg = types.ModuleType("sglang.srt")
    plugins_mod = types.ModuleType("sglang.srt.plugins")
    server_args_mod = types.ModuleType("sglang.srt.server_args")
    utils_mod = types.ModuleType("sglang.srt.utils")
    servicer_server_mod = types.ModuleType("smg_grpc_servicer.sglang.server")

    def fake_load_plugins():
        calls.append(("load_plugins",))

    def fake_prepare_server_args(argv):
        calls.append(("prepare_server_args", list(argv)))
        return sentinel_args

    def fake_kill_process_tree(pid, include_parent=False):
        calls.append(("kill_process_tree", pid, include_parent))

    async def fake_serve_grpc(server_args):
        calls.append(("serve_grpc", server_args))

    plugins_mod.load_plugins = fake_load_plugins
    server_args_mod.prepare_server_args = fake_prepare_server_args
    utils_mod.kill_process_tree = fake_kill_process_tree
    servicer_server_mod.serve_grpc = fake_serve_grpc

    for name, mod in (
        ("sglang", sglang_pkg),
        ("sglang.srt", srt_pkg),
        ("sglang.srt.plugins", plugins_mod),
        ("sglang.srt.server_args", server_args_mod),
        ("sglang.srt.utils", utils_mod),
        ("smg_grpc_servicer.sglang.server", servicer_server_mod),
    ):
        monkeypatch.setitem(sys.modules, name, mod)

    from smg_grpc_servicer.sglang.__main__ import main

    main(["--model-path", "test-model", "--port", "50051", "--servicer-impl", "rust"])

    assert calls[0] == ("load_plugins",)
    assert calls[1] == (
        "prepare_server_args",
        ["--model-path", "test-model", "--port", "50051", "--servicer-impl", "rust"],
    )
    assert calls[2] == ("serve_grpc", sentinel_args)
    assert calls[3][0] == "kill_process_tree"
    assert calls[3][2] is False


def test_sglang_cli_main_cleans_up_process_tree_on_system_exit(monkeypatch):
    cleaned_up: list[tuple[int, bool]] = []

    sglang_pkg = types.ModuleType("sglang")
    srt_pkg = types.ModuleType("sglang.srt")
    plugins_mod = types.ModuleType("sglang.srt.plugins")
    server_args_mod = types.ModuleType("sglang.srt.server_args")
    utils_mod = types.ModuleType("sglang.srt.utils")
    servicer_server_mod = types.ModuleType("smg_grpc_servicer.sglang.server")

    plugins_mod.load_plugins = lambda: None
    server_args_mod.prepare_server_args = lambda argv: object()
    utils_mod.kill_process_tree = lambda pid, include_parent=False: cleaned_up.append(
        (pid, include_parent)
    )

    async def fake_serve_grpc(_server_args):
        raise SystemExit(2)

    servicer_server_mod.serve_grpc = fake_serve_grpc

    for name, mod in (
        ("sglang", sglang_pkg),
        ("sglang.srt", srt_pkg),
        ("sglang.srt.plugins", plugins_mod),
        ("sglang.srt.server_args", server_args_mod),
        ("sglang.srt.utils", utils_mod),
        ("smg_grpc_servicer.sglang.server", servicer_server_mod),
    ):
        monkeypatch.setitem(sys.modules, name, mod)

    from smg_grpc_servicer.sglang.__main__ import main

    try:
        main(["--model-path", "test-model"])
    except SystemExit as exc:
        assert exc.code == 2
    else:
        raise AssertionError("expected SystemExit(2)")

    assert len(cleaned_up) == 1
    assert cleaned_up[0][1] is False
