"""Unit tests for the Rust request path of the vLLM servicer
(``smg_grpc_servicer.vllm.rust``).

Everything vLLM-shaped is lazy in the module, so these run without vLLM:
``serve_rust`` gets stub ``vllm`` modules, a fake Rust server class and a fake
engine launch; the lifecycle loop gets fake handles.
"""

from __future__ import annotations

import argparse
import asyncio
import dataclasses
import inspect
import json
import logging
import os
import re
import subprocess
import sys
import time
import types
from pathlib import Path
from types import SimpleNamespace

import pytest
from smg_grpc_servicer import constrained_decoding as cd
from smg_grpc_servicer import rust_lifecycle
from smg_grpc_servicer.vllm import rust


def _install(monkeypatch, name: str, **attrs) -> types.ModuleType:
    module = types.ModuleType(name)
    for key, value in attrs.items():
        setattr(module, key, value)
    monkeypatch.setitem(sys.modules, name, module)
    parent, _, child = name.rpartition(".")
    if parent:
        parent_module = sys.modules.get(parent) or _install(monkeypatch, parent)
        # Undone with the test: the parent is the real package where an engine is installed.
        monkeypatch.setattr(parent_module, child, module, raising=False)
    return module


def _install_fake_servicer(monkeypatch, server, init_servicer_tracing=None):
    """A fake ``smg.servicer`` binding under a fake ``smg`` package: the
    installed package, where there is one, keeps its own ``servicer`` module."""
    _install(monkeypatch, "smg")
    return _install(
        monkeypatch,
        "smg.servicer",
        VllmGrpcServer=server,
        init_servicer_tracing=init_servicer_tracing or (lambda: None),
    )


def test_package_exposes_the_flag_and_the_rust_entry_points():
    import smg_grpc_servicer.vllm as pkg

    assert pkg.SERVICER_IMPL_ENV == "SMG_VLLM_SERVICER_IMPL"
    assert pkg.resolve_servicer_impl is rust.resolve_servicer_impl
    assert pkg.serve_rust is rust.serve_rust


def test_resolve_servicer_impl_prefers_the_launcher_flag_then_the_env():
    assert rust.resolve_servicer_impl(environ={}) == "rust"
    assert rust.resolve_servicer_impl(environ={"SMG_VLLM_SERVICER_IMPL": "python"}) == "python"
    assert rust.resolve_servicer_impl(environ={"SMG_VLLM_SERVICER_IMPL": " Rust "}) == "rust"
    args = argparse.Namespace(servicer_impl="rust")
    assert rust.resolve_servicer_impl(args, environ={}) == "rust"
    # An unset launcher flag falls through to the env.
    args = argparse.Namespace(servicer_impl=None)
    assert rust.resolve_servicer_impl(args, environ={"SMG_VLLM_SERVICER_IMPL": "rust"}) == "rust"
    with pytest.raises(ValueError, match="SMG_VLLM_SERVICER_IMPL"):
        rust.resolve_servicer_impl(environ={"SMG_VLLM_SERVICER_IMPL": "go"})


def test_a_launcher_flag_decision_is_written_back_for_the_python_guard():
    # `--servicer-impl python` with `rust` still exported: the hook picks
    # Python, and the servicer's guard must see that decision, not the env.
    environ = {"SMG_VLLM_SERVICER_IMPL": "rust"}
    args = argparse.Namespace(servicer_impl="python")
    assert rust.resolve_servicer_impl(args, environ=environ) == "python"
    assert environ["SMG_VLLM_SERVICER_IMPL"] == "python"
    rust.require_python_impl(environ=environ)
    # Without a flag in hand nothing is written.
    environ = {}
    assert rust.resolve_servicer_impl(environ=environ) == "rust"
    assert environ == {}


def test_python_servicer_refuses_to_start_under_the_servicers_tls_variables():
    """A launcher the switch never ran in (one run as a file path) reaches
    the Python servicer with the switch's refusal skipped. Chosen explicitly,
    it is refused here under the TLS variables: it would come up in plain
    text, and the launch that asked for TLS would not be told. Nothing in
    such a launcher reads the switch's flag, so the way out it names is the
    launch that does."""
    chosen = {"SMG_VLLM_SERVICER_IMPL": "python"}
    rust.require_python_impl(environ=chosen)
    for name in rust_lifecycle.TLS_ENVS:
        with pytest.raises(rust_lifecycle.ServicerConfigError) as refused:
            rust.require_python_impl(environ={**chosen, name: "/tls/value"})
        assert str(refused.value) == (
            f"{name} is set, and vLLM's Python servicer serves no TLS: it would come up in "
            "plain text. Start through `vllm serve <model> --grpc` with --servicer-impl rust, "
            "which serves TLS, or unset the variable"
        )


def test_python_servicer_refuses_to_start_when_the_flag_asks_for_rust():
    rust.require_python_impl(environ={"SMG_VLLM_SERVICER_IMPL": "python"})
    # Nothing exported: the default is the Rust servicer, so a Python servicer
    # starting here ran without the switch; the guard names the explicit choice.
    with pytest.raises(RuntimeError, match="the Rust servicer is the default"):
        rust.require_python_impl(environ={})
    with pytest.raises(RuntimeError, match="never ran"):
        rust.require_python_impl(environ={"SMG_VLLM_SERVICER_IMPL": "rust"})


def test_upstream_hook_is_detected_in_the_launcher_source(tmp_path):
    launcher = tmp_path / "vllm" / "entrypoints" / "launchers"
    launcher.mkdir(parents=True)
    launcher.joinpath("grpc_server.py").write_text("async def serve_grpc(args):\n    pass\n")
    assert rust.upstream_hook_installed(vllm_root=str(tmp_path / "vllm")) is False
    launcher.joinpath("grpc_server.py").write_text(
        "from smg_grpc_servicer.vllm import resolve_servicer_impl, serve_rust\n"
    )
    assert rust.upstream_hook_installed(vllm_root=str(tmp_path / "vllm")) is True
    # A moved launcher is found anywhere under entrypoints/.
    launcher.joinpath("grpc_server.py").unlink()
    (tmp_path / "vllm" / "entrypoints" / "serve_grpc.py").write_text("resolve_servicer_impl\n")
    assert rust.upstream_hook_installed(vllm_root=str(tmp_path / "vllm")) is True
    assert rust.upstream_hook_installed(vllm_root=str(tmp_path / "nowhere")) is False


def test_require_upstream_hook_names_the_fix(monkeypatch):
    monkeypatch.setattr(rust, "upstream_hook_installed", lambda: False)
    with pytest.raises(RuntimeError, match="consults this package's flag") as explicit:
        rust.require_upstream_hook()
    # An explicit rust is refused under the variable's name; the default under
    # its own, the operator having set nothing; the way out names the Python
    # servicer's flag and variable in both.
    assert str(explicit.value).startswith("SMG_VLLM_SERVICER_IMPL=rust needs")
    with pytest.raises(RuntimeError, match="consults this package's flag") as default:
        rust.require_upstream_hook(explicit=False)
    assert str(default.value).startswith(
        "the Rust servicer (the default; --servicer-impl rust / SMG_VLLM_SERVICER_IMPL=rust) needs"
    )
    for refusal in (explicit.value, default.value):
        assert str(refusal).endswith(
            "select the deprecated Python servicer with --servicer-impl python / "
            "SMG_VLLM_SERVICER_IMPL=python."
        )
    monkeypatch.setattr(rust, "upstream_hook_installed", lambda: True)
    rust.require_upstream_hook()
    rust.require_upstream_hook(explicit=False)


def test_launcher_switch_binds_serve_grpc_during_the_launchers_import(monkeypatch):
    """vLLM's launcher imports this package before it defines serve_grpc; that
    import hooks the module so the first attribute access after the import
    (the CLI's `from ... import serve_grpc`) binds the switch, in the module
    dict too, where the launcher's own main() reads it."""
    from smg_grpc_servicer.vllm import launcher_switch

    name = "vllm.entrypoints.launchers.grpc_server"
    module = types.ModuleType(name)
    monkeypatch.setitem(sys.modules, name, module)
    assert launcher_switch.install_launcher_switch() == [name]
    calls = []

    async def serve_grpc(args):
        calls.append(args)
        return "python ran"

    module.__dict__["serve_grpc"] = serve_grpc  # the launcher's own `async def`, after our import
    switched = module.serve_grpc
    assert switched is not serve_grpc and module.__dict__["serve_grpc"] is switched
    assert switched.__name__ == "serve_grpc"
    python_args = argparse.Namespace(servicer_impl="python")
    assert asyncio.run(switched(python_args)) == "python ran" and calls == [python_args]
    rust_calls = []

    async def fake_serve_rust(args):
        rust_calls.append(args)
        return 7

    monkeypatch.setattr(rust, "serve_rust", fake_serve_rust)
    with pytest.raises(SystemExit) as exit_:
        asyncio.run(switched(argparse.Namespace(servicer_impl="rust")))
    assert exit_.value.code == 7 and len(rust_calls) == 1
    # Idempotent, and stable across accesses and re-installs.
    assert launcher_switch.install_launcher_switch() == [name]
    assert module.serve_grpc is switched
    # A launcher that imported this package after defining serve_grpc is rebound at once.
    late = types.ModuleType("vllm.entrypoints.grpc_server")
    late.__dict__["serve_grpc"] = serve_grpc
    monkeypatch.setitem(sys.modules, "vllm.entrypoints.grpc_server", late)
    assert set(launcher_switch.install_launcher_switch()) == {name, "vllm.entrypoints.grpc_server"}
    assert late.__dict__["serve_grpc"] is not serve_grpc


def test_launcher_import_of_this_package_satisfies_the_hook_check(tmp_path):
    launcher = tmp_path / "vllm" / "entrypoints" / "launchers"
    launcher.mkdir(parents=True)
    path = launcher / "grpc_server.py"
    # Upstream's shape: the servicer imports inside a module-level try.
    path.write_text(
        "try:\n"
        "    import grpc\n"
        "    from smg_grpc_servicer.vllm.health_servicer import VllmHealthServicer\n"
        "    from smg_grpc_servicer.vllm.servicer import VllmEngineServicer\n"
        "except ImportError as e:\n"
        "    raise ImportError('gRPC mode requires smg-grpc-servicer') from e\n"
        "async def serve_grpc(args):\n"
        "    pass\n"
    )
    assert rust.upstream_hook_installed(vllm_root=str(tmp_path / "vllm")) is True
    # Imported only inside serve_grpc, the switch would bind too late.
    path.write_text(
        "async def serve_grpc(args):\n"
        "    from smg_grpc_servicer.vllm.servicer import VllmEngineServicer\n"
    )
    assert rust.upstream_hook_installed(vllm_root=str(tmp_path / "vllm")) is False


def test_plugin_adds_the_servicer_impl_flag_to_grpc_parsers(monkeypatch):
    """vLLM loads this package's general plugin while it builds the serve
    parser; the flag joins any parser that defines --grpc, as it parses."""
    pytest.importorskip("vllm")
    from smg_grpc_servicer.vllm import plugin
    from vllm.utils.argparse_utils import FlexibleArgumentParser

    # Recorded, so teardown undoes the value the parse step exports.
    monkeypatch.setenv(rust.SERVICER_IMPL_ENV, "python")
    plugin.register()
    plugin.register()  # idempotent: one wrap of the parse step
    parser = FlexibleArgumentParser(prog="vllm serve")
    parser.add_argument("--grpc", action="store_true")
    args = parser.parse_args(["--grpc", "--servicer-impl", "rust"])
    assert (args.grpc, args.servicer_impl) == (True, "rust")
    assert parser.parse_args(["--grpc"]).servicer_impl is None
    assert "--servicer-impl" in parser.format_help()
    with pytest.raises(SystemExit):
        parser.parse_args(["--grpc", "--servicer-impl", "go"])
    # The parsed flag decides ahead of the environment.
    assert rust.resolve_servicer_impl(args, environ={"SMG_VLLM_SERVICER_IMPL": "python"}) == "rust"
    # Parsers without --grpc (vllm bench, offline LLM args) are untouched.
    plain = FlexibleArgumentParser(prog="vllm bench")
    plain.add_argument("--model")
    assert not hasattr(plain.parse_args(["--model", "m"]), "servicer_impl")


def test_plugin_defines_the_mm_flags_on_grpc_launcher_parsers(monkeypatch):
    """The stock gRPC launcher's parser defines no --mm-* flag, so the media
    mode was selectable there through the environment only: the plugin adds
    the flags when the process's __main__ is that launcher module, and to a
    `vllm serve` parser (--grpc) that lacks them; other commands' parsers and
    a __main__ without a spec (a console script) are left alone."""
    from smg_grpc_servicer.vllm import plugin

    def launcher_parser():
        parser = argparse.ArgumentParser(prog="grpc_server")
        parser.add_argument("--host")
        parser.add_argument("--port", type=int, default=50051)
        parser.add_argument("--model")
        return parser

    def main_module(name):
        spec = None if name is None else types.SimpleNamespace(name=name)
        return types.SimpleNamespace(__spec__=spec)

    monkeypatch.setitem(sys.modules, "__main__", main_module("vllm.entrypoints.cli.main"))
    assert plugin.add_mm_arguments_to_grpc_parser(launcher_parser()) == []
    serve = launcher_parser()
    serve.add_argument("--grpc", action="store_true")
    assert plugin.add_mm_arguments_to_grpc_parser(serve)[0] == "--mm-processor"
    for name in ("vllm.entrypoints.grpc_server", "vllm.entrypoints.launchers.grpc_server"):
        monkeypatch.setitem(sys.modules, "__main__", main_module(name))
        parser = launcher_parser()
        assert plugin.add_mm_arguments_to_grpc_parser(parser)[0] == "--mm-processor"
        args = parser.parse_args(["--model", "m", "--mm-processor", "smg", "--mm-max-items", "2"])
        assert (args.mm_processor, args.mm_max_items) == ("smg", 2)
        assert plugin.add_mm_arguments_to_grpc_parser(parser) == []  # once
    monkeypatch.setitem(sys.modules, "__main__", main_module(None))
    assert plugin.add_mm_arguments_to_grpc_parser(launcher_parser()) == []


def test_plugin_hands_the_mm_flags_over_on_every_grpc_parse(monkeypatch):
    """The handoff to a servicer built without the namespace follows the
    parser serving gRPC, not this parse having defined the flags: a parser
    that has them already (a `vllm serve` with its own, a second parse of the
    same parser) hands its values over too, and the latest parse wins; a
    parser of another command hands nothing over."""
    from smg_grpc_servicer.vllm import mm_processor, plugin

    monkeypatch.setattr(mm_processor, "_launcher_settings", None)
    monkeypatch.setattr(mm_processor, "_environ_before_carry", None)
    monkeypatch.setenv("SMG_VLLM_MM_PROCESSOR", "off")
    monkeypatch.delenv("SMG_VLLM_MM_MAX_ITEMS", raising=False)
    monkeypatch.setitem(
        sys.modules,
        "__main__",
        types.SimpleNamespace(__spec__=types.SimpleNamespace(name="vllm.entrypoints.grpc_server")),
    )
    parser = argparse.ArgumentParser(prog="grpc_server")
    parser.add_argument("--port", type=int, default=50051)
    assert plugin.add_mm_arguments_to_grpc_parser(parser)  # the flags are on it now
    assert plugin.add_mm_arguments_to_grpc_parser(parser) == []  # a second parse adds none...
    kept = plugin.handoff_mm_flags(
        parser, parser.parse_args(["--mm-processor", "inprocess", "--mm-max-items", "4"])
    )
    assert kept is mm_processor.launcher_settings()  # ...and still hands the values over
    assert kept.processor == "inprocess" and kept.resolve(env={}).source == "flag"
    assert os.environ["SMG_VLLM_MM_PROCESSOR"] == "inprocess"
    assert os.environ["SMG_VLLM_MM_MAX_ITEMS"] == "4"
    # The latest parse wins in the slot and in the environment: a flag the
    # first parse set and the second dropped is gone from both.
    again = plugin.handoff_mm_flags(parser, parser.parse_args(["--mm-processor", "redis"]))
    assert mm_processor.launcher_settings() is again and again.processor == "redis"
    assert "SMG_VLLM_MM_MAX_ITEMS" not in os.environ
    assert (
        again.resolve(env=os.environ).max_items
        == mm_processor.MmSettings().resolve(env={}).max_items
    )
    # A parser of another command: nothing kept, the slot untouched.
    other = argparse.ArgumentParser(prog="bench")
    other.add_argument("--model")
    assert plugin.handoff_mm_flags(other, other.parse_args(["--model", "m"])) is None
    assert mm_processor.launcher_settings() is again


def test_plugin_parses_the_mm_flags_and_exports_them_for_the_python_servicer(monkeypatch):
    """With vLLM installed: the stock launcher's parse step grows the flags and
    carries their values into the environment, where a servicer built without
    the namespace (upstream's launcher) reads them."""
    pytest.importorskip("vllm")
    from smg_grpc_servicer.vllm import mm_processor, plugin
    from smg_grpc_servicer.vllm.mm_processor import MmSettings
    from vllm.utils.argparse_utils import FlexibleArgumentParser

    # Recorded, so teardown undoes what the parse step exports...
    monkeypatch.setenv("SMG_VLLM_MM_PROCESSOR", "off")
    monkeypatch.setenv("SMG_VLLM_MM_MAX_ITEMS", "1")
    # ...and the settings it keeps for a servicer built without the namespace.
    monkeypatch.setattr(mm_processor, "_launcher_settings", None)
    monkeypatch.setitem(
        sys.modules,
        "__main__",
        types.SimpleNamespace(__spec__=types.SimpleNamespace(name="vllm.entrypoints.grpc_server")),
    )
    plugin.register()
    parser = FlexibleArgumentParser(prog="grpc_server")
    parser.add_argument("--host")
    parser.add_argument("--port", type=int, default=50051)
    args = parser.parse_args(["--mm-processor", "smg", "--mm-max-items", "4"])
    assert (args.mm_processor, args.mm_max_items) == ("smg", 4)
    assert os.environ["SMG_VLLM_MM_PROCESSOR"] == "smg"
    assert os.environ["SMG_VLLM_MM_MAX_ITEMS"] == "4"
    assert mm_processor.launcher_settings() == MmSettings.from_args(args)
    assert "--mm-processor" in parser.format_help()
    resolved = MmSettings.from_args(args).resolve(env={})
    assert (resolved.processor, resolved.max_items, resolved.source) == ("smg", 4, "flag")
    with pytest.raises(SystemExit):
        parser.parse_args(["--mm-processor", "sidecar"])


def test_plugin_entry_point_is_declared():
    pyproject = (Path(__file__).resolve().parents[1] / "pyproject.toml").read_text()
    assert 'smg-servicer = "smg_grpc_servicer.vllm.plugin:register"' in pyproject
    assert '[project.entry-points."vllm.general_plugins"]' in pyproject


def test_launcher_imported_after_this_package_is_switched_as_it_loads(tmp_path):
    """Something imported the servicer first (or the launcher imports it
    lazily): the meta-path finder binds the switch when the launcher loads,
    in a fresh interpreter so the real vLLM, if installed, stays out of it."""
    pkg = tmp_path / "vllm" / "entrypoints" / "launchers"
    pkg.mkdir(parents=True)
    for d in (tmp_path / "vllm", tmp_path / "vllm" / "entrypoints", pkg):
        (d / "__init__.py").write_text("")
    (pkg / "grpc_server.py").write_text("async def serve_grpc(args):\n    return 'python ran'\n")
    script = (
        "import sys\n"
        "from smg_grpc_servicer.vllm.launcher_switch import install_launcher_switch\n"
        f"sys.path.insert(0, {str(tmp_path)!r})\n"
        "assert install_launcher_switch() == []  # no launcher yet\n"
        "import vllm.entrypoints.launchers.grpc_server as launcher\n"
        "print(getattr(launcher.__dict__['serve_grpc'], '__smg_servicer_switch__', False))\n"
    )
    env = {**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[1])}
    out = subprocess.run(
        [sys.executable, "-c", script], env=env, capture_output=True, text=True, timeout=120
    )
    assert out.returncode == 0, out.stderr[-800:]
    assert out.stdout.strip() == "True"


def test_plugin_exports_the_parsed_flag_for_the_python_guard(monkeypatch):
    pytest.importorskip("vllm")
    from smg_grpc_servicer.vllm import plugin
    from vllm.utils.argparse_utils import FlexibleArgumentParser

    plugin.register()
    monkeypatch.setenv(
        rust.SERVICER_IMPL_ENV, "python"
    )  # recorded, so teardown undoes the plugin's write
    parser = FlexibleArgumentParser(prog="vllm serve")
    parser.add_argument("--grpc", action="store_true")
    parser.parse_args(["--grpc", "--servicer-impl", "rust"])
    # A switch that never bound would start the Python servicer, whose guard
    # reads only the environment: the flag is there.
    assert os.environ[rust.SERVICER_IMPL_ENV] == "rust"
    with pytest.raises(RuntimeError, match="never ran"):
        rust.require_python_impl()
    assert set(plugin.SERVICER_IMPL_CHOICES) == set(rust.IMPLS)


def test_launcher_scan_ignores_type_checking_and_accepts_the_package_names(tmp_path):
    launcher = tmp_path / "vllm" / "entrypoints" / "launchers"
    launcher.mkdir(parents=True)
    path = launcher / "grpc_server.py"
    path.write_text(
        "from typing import TYPE_CHECKING\n"
        "if TYPE_CHECKING:\n"
        "    from smg_grpc_servicer.vllm.servicer import VllmEngineServicer\n"
        "async def serve_grpc(args):\n"
        "    from smg_grpc_servicer.vllm.servicer import VllmEngineServicer\n"
    )
    assert rust.upstream_hook_installed(vllm_root=str(tmp_path / "vllm")) is False
    path.write_text("from smg_grpc_servicer.vllm import VllmEngineServicer, VllmHealthServicer\n")
    assert rust.upstream_hook_installed(vllm_root=str(tmp_path / "vllm")) is True


# ---------------------------------------------------------------------------
# Model / server info
# ---------------------------------------------------------------------------


def _config(**overrides):
    model_config = SimpleNamespace(
        model="org/m",
        served_model_name=["served-a", "served-b"],
        tokenizer="org/m-tok",
        runner_type="generate",
        is_multimodal_model=False,
        max_model_len=4096,
        get_vocab_size=lambda: 1024,
        hf_config=SimpleNamespace(
            model_type="qwen3", eos_token_id=[151645, 151643], pad_token_id=None, bos_token_id=1
        ),
        architectures=["Qwen3ForCausalLM"],
        try_get_generation_config=lambda: {"eos_token_id": [151643, 7], "temperature": 0.6},
        get_diff_sampling_param=lambda: {
            "temperature": 0.6,
            "top_p": 0.95,
            "top_k": None,
            "max_new_tokens": 10,
        },
    )
    for key, value in overrides.items():
        setattr(model_config, key, value)
    return SimpleNamespace(
        model_config=model_config,
        parallel_config=SimpleNamespace(data_parallel_size=2),
    )


def test_smg_media_options_follow_the_engine_config(tmp_path, monkeypatch):
    """Propagate engine settings and default media download budgets to Rust."""
    from smg_grpc_servicer.vllm import mm_processor
    from smg_grpc_servicer.vllm.mm_processor import MmSettings

    # The loader's default frame count is vLLM's to tell; none installed here.
    monkeypatch.setattr(mm_processor, "vllm_default_video_frames", lambda: None)
    settings = MmSettings(processor="smg", max_inflight=3, max_items=2, max_item_bytes=10).resolve(
        env={}
    )
    config = _config(
        is_multimodal_model=True,
        dtype="torch.bfloat16",
        multimodal_config=SimpleNamespace(mm_device_do_normalize=True),
    )
    assert rust.smg_media_options(config, settings, str(tmp_path)) == {
        "model_dir": str(tmp_path),
        "model_id": "org/m",
        "raw_pixels": True,
        "encoder_dtype": "bfloat16",
        "processor_kwargs_json": None,
        "max_inflight": 3,
        "max_items": 2,
        "engine_item_limits": None,
        "engine_encoder_budget": None,
        "max_item_bytes": 10,
        "fetch_timeout_ms": 10000,
        "video_fetch_timeout_ms": 30000,
        "fetch_max_retries": 0,
        "fetch_initial_backoff_ms": 50,
        "fetch_max_backoff_ms": 5000,
        "video_frame_budget": None,
        "video_loader_rule": None,
        "turbojpeg": None,
        "source": "flag",
    }
    # The engine's encoder budget rides along as the launcher derived it (0,
    # an engine that could not tell, leaves the pipeline without one).
    assert (
        rust.smg_media_options(config, settings, str(tmp_path), encoder_budget=192000)[
            "engine_encoder_budget"
        ]
        == 192000
    )
    assert (
        rust.smg_media_options(config, settings, str(tmp_path), encoder_budget=0)[
            "engine_encoder_budget"
        ]
        is None
    )
    # A policy the launcher was given travels; one it was not given is left
    # to the pipeline's own SMG_MM_TURBOJPEG (None above).
    required = MmSettings(processor="smg", turbojpeg="require").resolve(env={})
    assert rust.smg_media_options(config, required, str(tmp_path))["turbojpeg"] == "require"
    # The engine's own per-prompt limits ride along for the pipeline to enforce.
    config.model_config.multimodal_config = SimpleNamespace(
        mm_device_do_normalize=True,
        get_limit_per_prompt=lambda modality: {"image": 8, "video": 2, "audio": 1}[modality],
    )
    assert rust.smg_media_options(config, settings, str(tmp_path))["engine_item_limits"] == {
        "image": 8,
        "video": 2,
        "audio": 1,
    }
    # The engine's video frame budget rides along: its media kwargs when set
    # (a non-positive count meaning every frame), else the loader's default,
    # under the same SMG_VLLM_MM_MAX_VIDEO_FRAMES cap as the other processors.
    monkeypatch.setattr(mm_processor, "vllm_default_video_frames", lambda: 32)
    monkeypatch.setenv(mm_processor.ENV_MAX_VIDEO_FRAMES, "0")  # no cap
    assert rust.smg_media_options(config, settings, str(tmp_path))["video_frame_budget"] == 32
    config.model_config.multimodal_config.media_io_kwargs = {"video": {"num_frames": 16}}
    assert rust.smg_media_options(config, settings, str(tmp_path))["video_frame_budget"] == 16
    config.model_config.multimodal_config.media_io_kwargs = {"video": {"num_frames": -1}}
    assert rust.smg_media_options(config, settings, str(tmp_path))["video_frame_budget"] == 0
    # The cap bounds a set count, the loader's default and an unbounded count alike.
    monkeypatch.setenv(mm_processor.ENV_MAX_VIDEO_FRAMES, "8")
    assert rust.smg_media_options(config, settings, str(tmp_path))["video_frame_budget"] == 8
    config.model_config.multimodal_config.media_io_kwargs = {"video": {"num_frames": 16}}
    assert rust.smg_media_options(config, settings, str(tmp_path))["video_frame_budget"] == 8
    config.model_config.multimodal_config.media_io_kwargs = {"video": {"num_frames": 4}}
    assert rust.smg_media_options(config, settings, str(tmp_path))["video_frame_budget"] == 4
    config.model_config.multimodal_config.media_io_kwargs = {}
    assert rust.smg_media_options(config, settings, str(tmp_path))["video_frame_budget"] == 8
    # A loader of its own (video_backend in the kwargs or the environment) or a
    # sampling key an engine loader reads (fps, max_frames, min_frames,
    # temporal_patch_size), whatever its value: rules the pipeline cannot
    # follow go along by name, and the pipeline refuses them per family. The
    # budget rides along regardless.

    def rule():
        return rust.smg_media_options(config, settings, str(tmp_path))["video_loader_rule"]

    config.model_config.multimodal_config.media_io_kwargs = {"video": {"video_backend": "x"}}
    assert rule() == "--media-io-kwargs video.video_backend=x"
    assert rust.smg_media_options(config, settings, str(tmp_path))["video_frame_budget"] == 8
    config.model_config.multimodal_config.media_io_kwargs = {"video": {"video_backend": "opencv"}}
    assert rule() == "--media-io-kwargs video.video_backend=opencv", (
        "an explicit kwarg is reported whatever its value: it swaps a per-class loader"
    )
    config.model_config.multimodal_config.media_io_kwargs = {"video": {"fps": 1}}
    assert rule() == "--media-io-kwargs video.fps=1"
    # A non-positive rate goes along as well: the default loader reads it as no
    # rate, the per-class loaders clamp every clip to min_frames; which it is
    # the pipeline tells per family.
    for rate in (-1, 0, "0"):
        config.model_config.multimodal_config.media_io_kwargs = {"video": {"fps": rate}}
        assert rule() == f"--media-io-kwargs video.fps={rate}"
    # The keys the per-class loaders read go along as given, in the launcher's
    # key order; num_frames is the frame budget, not a rule.
    config.model_config.multimodal_config.media_io_kwargs = {
        "video": {"temporal_patch_size": 4, "num_frames": 16, "max_frames": 64, "min_frames": 8}
    }
    assert rule() == (
        "--media-io-kwargs video.max_frames=64; --media-io-kwargs video.min_frames=8; "
        "--media-io-kwargs video.temporal_patch_size=4"
    )
    config.model_config.multimodal_config.media_io_kwargs = {}
    monkeypatch.setenv("VLLM_VIDEO_LOADER_BACKEND", "opencv_dynamic")
    assert rule() == "VLLM_VIDEO_LOADER_BACKEND=opencv_dynamic"
    config.model_config.multimodal_config.media_io_kwargs = {"video": {"fps": 2}}
    assert rule() == "VLLM_VIDEO_LOADER_BACKEND=opencv_dynamic; --media-io-kwargs video.fps=2"
    # vLLM takes the kwarg over the environment: a kwarg naming opencv silences
    # a fleet-wide VLLM_VIDEO_LOADER_BACKEND (the kwarg itself is the one rule),
    # and a foreign kwarg is the rule whatever the environment says.
    config.model_config.multimodal_config.media_io_kwargs = {"video": {"video_backend": "opencv"}}
    assert rule() == "--media-io-kwargs video.video_backend=opencv"
    monkeypatch.setenv("VLLM_VIDEO_LOADER_BACKEND", "opencv")
    config.model_config.multimodal_config.media_io_kwargs = {"video": {"video_backend": "x"}}
    assert rule() == "--media-io-kwargs video.video_backend=x"
    config.model_config.multimodal_config.media_io_kwargs = {}
    assert rule() is None
    assert rust.smg_media_options(config, settings, str(tmp_path))["video_frame_budget"] == 8
    monkeypatch.delenv("VLLM_VIDEO_LOADER_BACKEND", raising=False)
    monkeypatch.delenv(mm_processor.ENV_MAX_VIDEO_FRAMES, raising=False)
    # A local model directory with its config is the pipeline's config source.
    (tmp_path / "config.json").write_text("{}")
    config.model_config.model = str(tmp_path)
    options = rust.smg_media_options(config, settings, None)
    assert options["model_dir"] == str(tmp_path) and options["model_id"] == str(tmp_path)
    # An engine that normalizes on the CPU takes normalized pixels in its dtype.
    config.model_config.multimodal_config = SimpleNamespace(mm_device_do_normalize=False)
    assert rust.smg_media_options(config, settings, None)["raw_pixels"] is False
    # The engine's processor kwargs ride along from its multimodal section,
    # where the engine keeps them, less where its own processor runs.
    config.model_config.multimodal_config.mm_processor_kwargs = {
        "max_pixels": 1000,
        "device": "cuda",
    }
    assert (
        rust.smg_media_options(config, settings, None)["processor_kwargs_json"]
        == '{"max_pixels": 1000}'
    )
    # A text model takes no media: the mode is ignored, as the Python processors ignore it.
    assert rust.smg_media_options(_config(), settings, None) is None


@dataclasses.dataclass
class _EngineModelConfig:
    """The engine's layout of the processor kwargs: ``mm_processor_kwargs`` is
    an init-only field whose value ``__post_init__`` moves into the multimodal
    section; the attribute on the instance reads as the class default, None,
    whatever the launcher was given."""

    model: str = "org/m"
    dtype: str = "torch.bfloat16"
    is_multimodal_model: bool = True
    mm_processor_kwargs: dataclasses.InitVar[dict | None] = None
    multimodal_config: SimpleNamespace | None = None

    def __post_init__(self, mm_processor_kwargs):
        self.multimodal_config = SimpleNamespace(
            mm_device_do_normalize=True, mm_processor_kwargs=mm_processor_kwargs
        )

    def get_multimodal_config(self):
        return self.multimodal_config


def _engine_config(**kwargs):
    return SimpleNamespace(
        model_config=_EngineModelConfig(**kwargs),
        parallel_config=SimpleNamespace(data_parallel_size=1),
    )


def test_smg_media_options_carry_the_processor_kwargs_from_where_the_engine_keeps_them(
    tmp_path, monkeypatch
):
    """The pipeline's options are built from an engine-shaped config: the
    kwargs the launcher was given (`--mm-processor-kwargs`) are in the
    multimodal section, the model config's own attribute reads None, and the
    options object the binding builds the pipeline from carries them."""
    from smg_grpc_servicer.vllm import mm_processor
    from smg_grpc_servicer.vllm.mm_processor import MmSettings

    monkeypatch.setattr(mm_processor, "vllm_default_video_frames", lambda: None)
    monkeypatch.delenv("VLLM_VIDEO_LOADER_BACKEND", raising=False)
    monkeypatch.delenv(mm_processor.ENV_MAX_VIDEO_FRAMES, raising=False)
    settings = MmSettings(processor="smg", max_inflight=3, max_items=2, max_item_bytes=10).resolve(
        env={}
    )
    given = {"max_pixels": 100_000, "do_resize": False, "device": "cuda"}
    config = _engine_config(mm_processor_kwargs=given)
    assert config.model_config.mm_processor_kwargs is None, "the init-only field reads None"
    options = rust.smg_media_options(config, settings, str(tmp_path))
    assert options == {
        "model_dir": str(tmp_path),
        "model_id": "org/m",
        "raw_pixels": True,
        "encoder_dtype": "bfloat16",
        "processor_kwargs_json": '{"do_resize": false, "max_pixels": 100000}',
        "max_inflight": 3,
        "max_items": 2,
        "engine_item_limits": None,
        "engine_encoder_budget": None,
        "max_item_bytes": 10,
        "fetch_timeout_ms": 10000,
        "video_fetch_timeout_ms": 30000,
        "fetch_max_retries": 0,
        "fetch_initial_backoff_ms": 50,
        "fetch_max_backoff_ms": 5000,
        "video_frame_budget": None,
        "video_loader_rule": None,
        "turbojpeg": None,
        "source": "flag",
    }
    assert json.loads(options["processor_kwargs_json"]) == {
        "do_resize": False,
        "max_pixels": 100000,
    }
    assert config.model_config.multimodal_config.mm_processor_kwargs == given, "read, not edited"
    # A launch without the flag sends none: the pipeline runs the family's defaults.
    bare = rust.smg_media_options(_engine_config(), settings, str(tmp_path))
    assert bare["processor_kwargs_json"] is None
    # The engine's processor device alone is no override of the pipeline.
    device_only = rust.smg_media_options(
        _engine_config(mm_processor_kwargs={"device": "cuda"}), settings, str(tmp_path)
    )
    assert device_only["processor_kwargs_json"] is None


def test_server_extras_hand_the_binding_the_engines_processor_kwargs(tmp_path, monkeypatch):
    """From the launcher's namespace to the keyword the Rust server takes: the
    `smg` processor's options carry the engine's kwargs for the binding to lay
    over the preprocessor configs."""
    from smg_grpc_servicer.vllm import mm_processor

    monkeypatch.setattr(mm_processor, "vllm_default_video_frames", lambda: None)
    for name in ("PROCESSOR", "MAX_INFLIGHT", "MAX_ITEM_BYTES", "MAX_ITEMS"):
        monkeypatch.delenv(f"SMG_VLLM_MM_{name}", raising=False)
    launcher = rust.VllmLauncher()
    launcher.vllm_config = _engine_config(mm_processor_kwargs={"max_pixels": 100_000})
    extras = launcher.server_extras(argparse.Namespace(mm_processor="smg"), str(tmp_path))
    assert extras["media_processor"] is None
    assert extras["smg_media_processor"]["processor_kwargs_json"] == '{"max_pixels": 100000}'
    assert extras["smg_media_processor"]["source"] == "flag"


def test_server_extras_count_the_leaders_ranks_only_to_a_binding_that_takes_it(
    tmp_path, monkeypatch
):
    """A multi-node leader tells the binding how many ranks it launched; an
    older binding, whose constructor has no such keyword, is not told."""
    from smg_grpc_servicer.vllm import mm_processor

    monkeypatch.setattr(mm_processor, "vllm_default_video_frames", lambda: None)
    for name in ("PROCESSOR", "MAX_INFLIGHT", "MAX_ITEM_BYTES", "MAX_ITEMS"):
        monkeypatch.delenv(f"SMG_VLLM_MM_{name}", raising=False)
    launcher = rust.VllmLauncher()
    launcher.vllm_config = _engine_config()
    launcher.multinode_launch = (
        argparse.Namespace(data_parallel_size_local=2),
        launcher.vllm_config,
    )

    class OlderBinding:
        def __init__(self, *, bind_address): ...

    class Binding:
        def __init__(self, *, bind_address, data_parallel_size_local=None): ...

    for binding, told in ((OlderBinding, None), (Binding, 2)):
        _install_fake_servicer(monkeypatch, binding)
        extras = launcher.server_extras(argparse.Namespace(mm_processor="smg"), str(tmp_path))
        assert extras.get("data_parallel_size_local") == told, binding


def test_model_info_advertises_device_side_normalization():
    assert rust.model_info_from_config(_config())["mm_device_do_normalize"] is False
    config = _config(
        is_multimodal_model=True,
        multimodal_config=SimpleNamespace(mm_device_do_normalize=True),
    )
    assert rust.model_info_from_config(config)["mm_device_do_normalize"] is True


def test_model_info_advertises_the_engines_item_limits():
    # A text model has none: the Router keeps its own caps.
    assert rust.model_info_from_config(_config())["mm_item_limits"] == ""
    config = _config(
        is_multimodal_model=True,
        multimodal_config=SimpleNamespace(
            mm_device_do_normalize=False,
            get_limit_per_prompt=lambda modality: {"image": 8, "video": 2, "audio": 1}[modality],
        ),
    )
    assert rust.model_info_from_config(config)["mm_item_limits"] == "audio=1,image=8,video=2"


def test_model_info_advertises_the_engines_encoder_budget():
    # A text model has none; a budget the launcher derived is advertised as given.
    assert rust.model_info_from_config(_config())["mm_encoder_budget"] == 0
    config = _config(is_multimodal_model=True)
    assert rust.model_info_from_config(config, encoder_budget=192000)["mm_encoder_budget"] == 192000


def test_model_info_carries_where_the_engine_starts_a_grammar():
    # The Rust servicer advertises the engine's reasoning parser and where its
    # grammar starts on a thinking prompt, as the Python servicer does; a
    # config without the structured-outputs section advertises neither.
    info = rust.model_info_from_config(_config())
    assert info["engine_reasoning_parser"] == ""
    assert info["constrained_decoding_start"] == ""
    config = _config()
    config.structured_outputs_config = SimpleNamespace(
        backend="xgrammar", reasoning_parser="glm45", enable_in_reasoning=False
    )
    info = rust.model_info_from_config(config)
    assert info["structured_outputs_backend"] == "xgrammar"
    assert info["engine_reasoning_parser"] == "glm45"
    assert info["constrained_decoding_start"] == "after_reasoning"
    config.structured_outputs_config = SimpleNamespace(backend="auto", reasoning_parser="")
    info = rust.model_info_from_config(config)
    assert info["engine_reasoning_parser"] == ""
    assert info["constrained_decoding_start"] == "first_token"


def test_model_info_carries_the_stats_flag():
    # The servicer is told whether the engine cores run with their scheduler
    # statistics on (the wire then reports every step); unsaid, it classifies
    # the wire by what it shows.
    assert rust.model_info_from_config(_config())["log_stats"] is None
    assert rust.model_info_from_config(_config(), log_stats=True)["log_stats"] is True
    assert rust.model_info_from_config(_config(), log_stats=False)["log_stats"] is False


def test_model_info_carries_the_running_window():
    # The Rust servicer advertises the launcher's `--max-num-seqs` as the
    # Python servicer does; a config without one leaves the handshake's.
    assert rust.model_info_from_config(_config())["max_num_seqs"] == 0
    config = _config()
    config.scheduler_config = SimpleNamespace(max_num_seqs=64)
    assert rust.model_info_from_config(config)["max_num_seqs"] == 64


def test_model_info_mirrors_the_python_servicer(monkeypatch):
    monkeypatch.setenv("SMG_PAIRING_PROTOCOL", " nixl ")
    info = rust.model_info_from_config(_config())
    assert info["model_path"] == "org/m"
    assert info["served_model_name"] == "served-a"
    assert info["tokenizer_path"] == "org/m-tok"
    assert info["is_generation"] is True
    assert info["max_context_length"] == 4096
    assert info["vocab_size"] == 1024
    # A text model: vLLM's own multimodal check says no.
    assert info["supports_vision"] is False
    assert info["model_type"] == "qwen3"
    assert info["architectures"] == ["Qwen3ForCausalLM"]
    # Model config ids first (the primary EOS), generation-config extras after, deduped.
    assert info["eos_token_ids"] == [151645, 151643, 7]
    assert info["pad_token_id"] == 0
    assert info["bos_token_id"] == 1
    # None values and non-sampling keys are dropped, as the Python servicer does.
    assert json.loads(info["default_sampling_params_json"]) == {"temperature": 0.6, "top_p": 0.95}
    assert info["data_parallel_size"] == 2
    assert info["pairing_protocol"] == "nixl"
    # No KV connector configured: the PD identity is empty, as in Python.
    assert (info["kv_connector"], info["kv_role"], info["kv_engine_id"]) == ("", "", "")
    assert info["runs_mooncake"] is False
    assert info["block_size"] == 0 and info["model_dtype"] == ""
    # No KV-event publisher configured, backend unset, and the host's shm id.
    assert info["kv_events_endpoint"] == "" and info["kv_events_topic"] == ""
    assert info["structured_outputs_backend"] == "auto"
    assert isinstance(info["shm_namespace_id"], str)
    # No pooler config on a generation model.
    assert info["pooler_use_activation"] is None and info["pooler_dimensions"] is None


def test_model_info_leaves_the_encoder_dtype_to_the_rust_servicer():
    """`server_facts` carries the multimodal encoder dtype for the Python
    servicer's GetServerInfo; the Rust servicer derives it from `model_dtype`
    itself, by the same rule, and its binding takes no such keyword (smg-lab#169)."""
    config = _config()
    assert "multimodal_encoder_dtype" in rust.server_facts(config)
    assert "multimodal_encoder_dtype" not in rust.model_info_from_config(config)


def test_model_info_carries_the_pooler_config():
    config = _config(
        runner_type="pooling",
        pooler_config=SimpleNamespace(use_activation=False, dimensions=256, pooling_type="MEAN"),
    )
    info = rust.model_info_from_config(config)
    assert info["is_generation"] is False
    assert info["pooler_use_activation"] is False
    assert info["pooler_dimensions"] == 256
    config = _config(pooler_config=SimpleNamespace(use_activation=None, dimensions=None))
    info = rust.model_info_from_config(config)
    assert info["pooler_use_activation"] is None and info["pooler_dimensions"] is None


def test_model_info_names_the_mooncake_mover_the_rust_servicer_withholds_the_notice_on():
    """The Rust servicer withholds a PD decode side's rejection notice on the
    Mooncake connector by the name the launcher hands it, so a wrapper whose
    mover is Mooncake is handed ``MooncakeConnector`` too (the mover's engine
    id with it), as ``GetServerInfo`` reports the pair."""
    config = _config()
    config.kv_transfer_config = SimpleNamespace(
        kv_connector="MultiConnector",
        kv_role="kv_consumer",
        engine_id="eng-d",
        kv_connector_extra_config={
            "connectors": [
                {"kv_connector": "MooncakeConnector", "engine_id": "decode-engine"},
                {"kv_connector": "SharedStorageConnector"},
            ]
        },
    )
    info = rust.model_info_from_config(config)
    assert (info["kv_connector"], info["kv_role"], info["kv_engine_id"]) == (
        "MooncakeConnector",
        "kv_consumer",
        "decode-engine",
    )
    assert info["runs_mooncake"] is True


@pytest.mark.parametrize(
    "connectors",
    [
        # a second P2P child beside it: the projection stays at the wrapper
        [
            {"kv_connector": "NixlConnector", "engine_id": "decode-engine"},
            {"kv_connector": "MooncakeConnector", "engine_id": "decode-engine"},
        ],
        # an empty child engine id: the projection stays at the wrapper
        [{"kv_connector": "MooncakeConnector", "engine_id": ""}],
        # a malformed sibling: the projection stays at the wrapper
        [{"kv_connector": "MooncakeConnector", "engine_id": "decode-engine"}, "not a child"],
        # a wrapper inside the wrapper (vLLM builds each child from its own dict):
        # the Mooncake grandchild counts, the projection stays at the wrapper
        [
            {
                "kv_connector": "MultiConnector",
                "engine_id": "decode-engine",
                "kv_connector_extra_config": {
                    "connectors": [
                        {"kv_connector": "MooncakeConnector", "engine_id": "decode-engine"},
                        {"kv_connector": "SharedStorageConnector"},
                    ]
                },
            },
        ],
    ],
    ids=["second-p2p-child", "empty-engine-id", "malformed-sibling", "nested-wrapper"],
)
def test_model_info_flags_a_mooncake_child_the_projection_does_not_name(connectors):
    """A Mooncake child under a wrapper whose projection stays at the wrapper,
    at any depth, is flagged off the raw config: the Rust servicer withholds
    the notice on the flag, not on the projected name it reports."""
    config = _config()
    config.kv_transfer_config = SimpleNamespace(
        kv_connector="MultiConnector",
        kv_role="kv_consumer",
        engine_id="eng-d",
        kv_connector_extra_config={"connectors": connectors},
    )
    info = rust.model_info_from_config(config)
    assert (info["kv_connector"], info["kv_engine_id"]) == ("MultiConnector", "eng-d")
    assert info["runs_mooncake"] is True


def test_model_info_leaves_the_mooncake_flag_off_without_a_mooncake_connector():
    """A plain NIXL engine and a wrapper without a Mooncake child (NIXL beside
    a store) keep the flag off: the notice stays on those paths."""
    plain = _config()
    plain.kv_transfer_config = SimpleNamespace(
        kv_connector="NixlConnector", kv_role="kv_consumer", engine_id="eng-d"
    )
    assert rust.model_info_from_config(plain)["runs_mooncake"] is False
    wrapper = _config()
    wrapper.kv_transfer_config = SimpleNamespace(
        kv_connector="MultiConnector",
        kv_role="kv_consumer",
        engine_id="eng-d",
        kv_connector_extra_config={
            "connectors": [
                {"kv_connector": "NixlConnector", "engine_id": "decode-engine"},
                {"kv_connector": "SharedStorageConnector"},
            ]
        },
    )
    info = rust.model_info_from_config(wrapper)
    assert info["kv_connector"] == "NixlConnector"
    assert info["runs_mooncake"] is False


def test_model_info_reports_the_tail_a_pd_decode_side_computes_itself():
    """A decode side computes its last prompt token itself after the pull, and
    the drafter's prefill lookahead where that is longer (vLLM 0.31+'s
    ``num_prefill_lookahead_tokens``, which NIXL pulls short of); an older
    config without the property, or one without a drafter, reports the last
    token alone."""
    config = _config()
    assert rust.model_info_from_config(config)["pd_local_tail"] == 1
    config.num_prefill_lookahead_tokens = 0
    assert rust.model_info_from_config(config)["pd_local_tail"] == 1
    config.num_prefill_lookahead_tokens = 3
    assert rust.model_info_from_config(config)["pd_local_tail"] == 3


def test_model_info_projects_a_multi_connector_onto_the_child_that_moves_the_kv():
    """The Rust servicer reports the connector the launcher hands it, so the
    launcher hands it the wrapper's mover: the one P2P child whatever rides
    along, else the one store child; the child's engine id when it names one,
    the parent's otherwise."""
    config = _config()
    config.kv_transfer_config = SimpleNamespace(
        kv_connector="MultiConnector",
        kv_role="kv_producer",
        engine_id="eng-a",
        kv_connector_extra_config={
            "connectors": [
                {"kv_connector": "MooncakeStoreConnector"},
                {"kv_connector": "NixlConnector", "engine_id": "child-engine"},
            ]
        },
    )
    info = rust.model_info_from_config(config)
    assert (info["kv_connector"], info["kv_role"], info["kv_engine_id"]) == (
        "NixlConnector",
        "kv_producer",
        "child-engine",
    )
    config.kv_transfer_config.kv_connector_extra_config = {
        "connectors": [
            {"kv_connector": "OffloadingConnector"},
            {"kv_connector": "MooncakeStoreConnector"},
        ]
    }
    info = rust.model_info_from_config(config)
    assert (info["kv_connector"], info["kv_role"], info["kv_engine_id"]) == (
        "MooncakeStoreConnector",
        "kv_producer",
        "eng-a",
    )


def test_model_info_reports_the_pd_identity_and_pairing_facts():
    config = _config(dtype="torch.bfloat16")
    config.kv_transfer_config = SimpleNamespace(
        kv_connector="NixlConnector", kv_role="kv_producer", engine_id="eng-a"
    )
    config.cache_config = SimpleNamespace(cache_dtype="auto", block_size=16)
    config.attention_config = SimpleNamespace(backend=SimpleNamespace(name="FLASH_ATTN"))
    info = rust.model_info_from_config(config)
    assert info["kv_connector"] == "NixlConnector"
    assert info["kv_role"] == "kv_producer"
    assert info["kv_engine_id"] == "eng-a"
    # The same labels the Python servicer's GetServerInfo derives.
    assert info["kv_cache_dtype"] == "auto"
    assert info["block_size"] == 16
    assert info["attention_backend"] == "FLASH_ATTN"
    assert info["model_dtype"] == "torch.bfloat16"


def test_model_info_reports_vision_from_vllms_own_check():
    config = _config(supports_multimodal_inputs=True, is_multimodal_model=True)
    assert rust.model_info_from_config(config)["supports_vision"] is True
    # `--language-model-only` drops the encoder: vLLM says no, so do we.
    config = _config(supports_multimodal_inputs=False, is_multimodal_model=True)
    assert rust.model_info_from_config(config)["supports_vision"] is False


@pytest.mark.parametrize("modalities", [("image", "video"), ("image", "video", "audio")])
@pytest.mark.parametrize(
    "limits,expected", [({"video": 0}, True), ({"image": 0, "video": 0}, False)]
)
def test_model_info_respects_effective_multimodal_limits(monkeypatch, limits, expected, modalities):
    _install(
        monkeypatch,
        "vllm.multimodal",
        MULTIMODAL_REGISTRY=SimpleNamespace(
            get_processing_info=lambda mc: SimpleNamespace(
                supported_mm_limits=dict.fromkeys(modalities)
            )
        ),
    )
    config = _config(
        supports_multimodal_inputs=True,
        is_multimodal_model=True,
        multimodal_config=SimpleNamespace(
            enable_mm_embeds=True,
            language_model_only=False,
            get_limit_per_prompt=lambda modality: limits.get(modality, 999),
        ),
    )
    assert rust.model_info_from_config(config)["supports_vision"] is expected


def test_model_info_reports_kv_events_and_the_structured_backend():
    config = _config()
    config.structured_outputs_config = SimpleNamespace(backend="xgrammar")
    config.kv_events_config = SimpleNamespace(
        enable_kv_cache_events=True,
        publisher="zmq",
        endpoint="tcp://*:5557",
        replay_endpoint="tcp://*:5558",
        topic="kv",
    )
    info = rust.model_info_from_config(config)
    assert info["structured_outputs_backend"] == "xgrammar"
    assert info["kv_events_endpoint"] == "tcp://*:5557"
    assert info["kv_events_replay_endpoint"] == "tcp://*:5558"
    assert info["kv_events_topic"] == "kv"
    # A non-ZMQ publisher (or disabled events) leaves the relay off.
    config.kv_events_config.publisher = "null"
    assert rust.model_info_from_config(config)["kv_events_endpoint"] == ""
    config.kv_events_config.publisher = "zmq"
    config.kv_events_config.enable_kv_cache_events = False
    assert rust.model_info_from_config(config)["kv_events_endpoint"] == ""


def test_model_info_with_scalar_eos_and_no_generation_config():
    config = _config(
        hf_config=SimpleNamespace(
            model_type="llama", eos_token_id=2, pad_token_id=0, bos_token_id=1
        ),
        try_get_generation_config=lambda: None,
        get_diff_sampling_param=lambda: {},
        served_model_name=None,
    )
    info = rust.model_info_from_config(config)
    assert info["eos_token_ids"] == [2]
    assert info["served_model_name"] == "org/m"
    assert info["default_sampling_params_json"] == ""


# ---------------------------------------------------------------------------
# Headless engine launch
# ---------------------------------------------------------------------------


def _stub_frontend_args(monkeypatch, module="vllm.entrypoints.launchers.cli_args"):
    @dataclasses.dataclass
    class FrontendArgs:
        host: str | None = None
        port: int = 8000
        reasoning_parser_plugin: str = ""
        middleware: list = dataclasses.field(default_factory=list)

    _install(monkeypatch, "vllm")
    _install(monkeypatch, "vllm.entrypoints")
    if module != "vllm.entrypoints.common.cli_args":
        # A layout without the 0.33+ module: the import falls through to `module`.
        monkeypatch.setitem(sys.modules, "vllm.entrypoints.common.cli_args", None)
    _install(monkeypatch, module.rpartition(".")[0])
    _install(monkeypatch, module, FrontendArgs=FrontendArgs)


def _stub_engine_exceptions(monkeypatch):
    """What `serve_rust`'s media bridge import needs from vLLM's exceptions."""
    _install(
        monkeypatch,
        "vllm.exceptions",
        VLLMNotFoundError=type("VLLMNotFoundError", (Exception,), {}),
        VLLMClientError=type("VLLMClientError", (Exception,), {}),
    )
    _install(monkeypatch, "vllm.v1")
    _install(monkeypatch, "vllm.v1.engine")
    _install(
        monkeypatch,
        "vllm.v1.engine.exceptions",
        EngineGenerateError=type("EngineGenerateError", (Exception,), {}),
    )


def test_headless_namespace_is_built_from_the_parsed_args_not_argv(monkeypatch):
    """The `python -m vllm.entrypoints.grpc_server` namespace: engine args
    stay as parsed, the frontend fields it lacks get defaults, and the
    data-parallel group is pinned to this host and the handshake port."""
    _stub_frontend_args(monkeypatch)
    monkeypatch.setattr(sys, "argv", ["vllm", "serve", "org/m", "--grpc", "--port", "50051"])
    args = argparse.Namespace(host="127.0.0.1", port=50051, model="org/m", max_model_len=4096)
    ns = rust.headless_namespace(args, handshake_port=24321, data_parallel_size=2)
    assert ns.model == "org/m" and ns.model_tag is None
    assert ns.max_model_len == 4096
    assert ns.headless is True and ns.grpc is False and ns.api_server_count == 0
    assert ns.data_parallel_size == 2 and ns.data_parallel_size_local == 2
    assert ns.data_parallel_address == "127.0.0.1"
    assert ns.data_parallel_rpc_port == 24321
    assert ns.data_parallel_start_rank is None
    assert ns.data_parallel_hybrid_lb is False and ns.data_parallel_external_lb is False
    # Frontend defaults filled for `run_headless`; parsed values untouched.
    assert ns.reasoning_parser_plugin == "" and ns.middleware == []
    assert ns.host == "127.0.0.1" and ns.port == 50051
    # The launcher's own namespace is not mutated.
    assert not hasattr(args, "headless")


def test_frontend_defaults_come_from_the_vllm_0_33_module(monkeypatch):
    """vLLM 0.33+ keeps `FrontendArgs` in `vllm.entrypoints.common.cli_args`;
    the frontend fields `run_headless` reads still get their defaults."""
    _stub_frontend_args(monkeypatch, module="vllm.entrypoints.common.cli_args")
    ns = argparse.Namespace(model="org/m", port=50051)
    rust._fill_frontend_defaults(ns)
    assert ns.reasoning_parser_plugin == "" and ns.middleware == []
    assert ns.host is None and ns.port == 50051


def test_headless_namespace_sets_the_client_handshake_address(monkeypatch):
    """vLLM 0.34+ `run_headless` reads `headless_client_handshake_address`,
    which only the `vllm serve` parser defines: a namespace without it gets
    upstream's default `None`; a value already parsed is kept."""
    _stub_frontend_args(monkeypatch, module="vllm.entrypoints.common.cli_args")
    args = argparse.Namespace(model="org/m")
    ns = rust.headless_namespace(args, handshake_port=24321, data_parallel_size=2)
    assert ns.headless_client_handshake_address is None
    assert not hasattr(args, "headless_client_handshake_address")

    args = argparse.Namespace(
        model="org/m", headless_client_handshake_address="tcp://10.0.0.1:5555"
    )
    ns = rust.headless_namespace(args, handshake_port=24321, data_parallel_size=2)
    assert ns.headless_client_handshake_address == "tcp://10.0.0.1:5555"


def test_headless_namespace_from_the_vllm_serve_grpc_form(monkeypatch):
    """`vllm serve org/m --grpc`: the positional is already on `args.model`;
    `--grpc` is cleared so the child never re-enters the gRPC path, and every
    frontend field is already present."""
    _stub_frontend_args(monkeypatch)
    args = argparse.Namespace(
        model_tag="org/m",
        model="org/m",
        grpc=True,
        headless=False,
        api_server_count=None,
        host=None,
        port=8000,
        reasoning_parser_plugin="",
        middleware=[],
        tensor_parallel_size=2,
    )
    ns = rust.headless_namespace(args, handshake_port=24321, data_parallel_size=1)
    assert ns.grpc is False and ns.headless is True and ns.model_tag is None
    assert ns.model == "org/m" and ns.tensor_parallel_size == 2
    assert ns.api_server_count == 0
    assert ns.data_parallel_rpc_port == 24321 and ns.data_parallel_size_local == 1


def test_engine_process_is_popen_shaped():
    class Proc:
        pid = 4242
        exitcode = None
        events: list[str] = []

        def terminate(self):
            self.events.append("terminate")

        def kill(self):
            self.events.append("kill")

        def join(self, timeout=None):
            self.events.append(f"join:{timeout}")

    proc = Proc()
    engine = rust.EngineProcess(proc)
    assert engine.pid == 4242 and engine.poll() is None
    with pytest.raises(subprocess.TimeoutExpired):
        engine.wait(timeout=0.1)
    proc.exitcode = 0
    assert engine.wait() == 0 and engine.poll() == 0
    engine.terminate()
    engine.kill()
    assert proc.events == ["join:0.1", "join:None", "terminate", "kill"]


def test_launch_headless_engine_spawns_a_fresh_interpreter(monkeypatch):
    recorded: dict = {}

    class Process:
        def __init__(self, target, args, name):
            recorded["target"] = target
            recorded["args"] = args
            recorded["name"] = name
            self.pid = 7
            self.exitcode = None

        def start(self):
            recorded["started"] = True

    monkeypatch.setattr(
        rust.multiprocessing,
        "get_context",
        lambda method: recorded.setdefault("method", method) and SimpleNamespace(Process=Process),
    )
    ns = argparse.Namespace(model="org/m")
    engine = rust.launch_headless_engine(ns)
    assert recorded["method"] == "spawn"
    assert recorded["target"] is rust._run_headless
    assert recorded["args"] == (ns,)
    assert recorded["started"] is True
    assert engine.pid == 7


# The fake cores' pids lie above the kernel's PID_MAX_LIMIT (2^22): never a
# live process on the test host, so the process-tree passes over the fakes
# (at construction, on poll, before a kill) find nothing real to record, and
# nothing real is signalled when a fake group is killed.
_FAKE_CORE_PID = 4_194_304 + 1000


class _FakeCore:
    """A `multiprocessing`-shaped engine-core process the fake manager started."""

    def __init__(self, pid: int):
        self.pid = pid
        self.name = f"EngineCore_DP{pid}"
        self.exitcode: int | None = None
        self.events: list[str] = []

    def terminate(self) -> None:
        self.events.append("terminate")
        self.exitcode = -15

    def kill(self) -> None:
        self.events.append("kill")
        self.exitcode = -9

    def join(self, timeout=None) -> None:
        self.events.append(f"join:{timeout}")


class _FakeManager:
    """vLLM's `CoreEngineProcManager` as the launch sees it: the keyword
    arguments, the processes it started (in this process), one-shot shutdown."""

    instances: list[_FakeManager] = []

    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.started_in = os.getpid()
        self.processes = [
            _FakeCore(_FAKE_CORE_PID + i) for i in range(kwargs["local_engine_count"])
        ]
        self.events: list[str] = []
        _FakeManager.instances.append(self)

    def shutdown(self, timeout=None) -> None:
        self.events.append(f"shutdown:{timeout}")
        for core in self.processes:
            if core.exitcode is None:
                core.terminate()


def _parallel(**overrides) -> SimpleNamespace:
    """The parallel config `create_engine_config(headless=True)` yields for the
    headless namespace: every engine local, pinned to the handshake port."""
    parallel = SimpleNamespace(
        data_parallel_size=2,
        data_parallel_size_local=2,
        data_parallel_rank=0,
        data_parallel_master_ip="127.0.0.1",
        data_parallel_rpc_port=24321,
        data_parallel_backend="mp",
        node_rank_within_dp=0,
    )
    for key, value in overrides.items():
        setattr(parallel, key, value)
    return parallel


def _stub_engine_core_launch(
    monkeypatch, parallel: SimpleNamespace, *, is_moe: bool = True
) -> dict:
    """Stub what `launch_engine_cores` imports from vLLM; returns the record
    of `create_engine_config` calls and the headless config it hands out."""
    recorded: dict = {"configs": []}
    headless_config = SimpleNamespace(
        model_config=SimpleNamespace(is_moe=is_moe),
        parallel_config=parallel,
        shutdown_timeout=0,
    )
    recorded["headless_config"] = headless_config

    class EngineArgs:
        disable_log_stats = False

        def __init__(self, args):
            self.args = args

        def create_engine_config(self, usage_context, headless=False):
            recorded["configs"].append((self.args, usage_context, headless))
            return headless_config if headless else _config()

    class AsyncEngineArgs:
        @staticmethod
        def from_cli_args(args):
            return EngineArgs(args)

    class Executor:
        @staticmethod
        def get_class(vllm_config):
            recorded["executor_config"] = vllm_config
            return Executor

    _stub_frontend_args(monkeypatch)
    _install(monkeypatch, "vllm.engine.arg_utils", AsyncEngineArgs=AsyncEngineArgs)
    _install(monkeypatch, "vllm.usage.usage_lib", UsageContext=SimpleNamespace(OPENAI_API_SERVER=1))
    _install(
        monkeypatch, "vllm.utils.network_utils", get_tcp_uri=lambda ip, port: f"tcp://{ip}:{port}"
    )
    _install(monkeypatch, "vllm.v1.engine.utils", CoreEngineProcManager=_FakeManager)
    _install(monkeypatch, "vllm.v1.executor", Executor=Executor)
    monkeypatch.setattr(_FakeManager, "instances", [])
    recorded["Executor"] = Executor
    return recorded


def test_launch_engine_cores_builds_the_manager_in_this_process_as_run_headless_does(monkeypatch):
    """smg-lab#43: the cores are started by `CoreEngineProcManager` from the
    servicer process, from the headless config of the same namespace, with
    the arguments vLLM's `run_headless` passes for the head node; no
    `multiprocessing` child runs the launcher."""
    recorded = _stub_engine_core_launch(monkeypatch, _parallel())

    def no_launcher_child(method):
        raise AssertionError(f"a {method} child was started for the engine launch")

    monkeypatch.setattr(rust.multiprocessing, "get_context", no_launcher_child)
    args = argparse.Namespace(model="org/m", host=None, port=50051, max_model_len=4096)
    ns = rust.headless_namespace(args, handshake_port=24321, data_parallel_size=2)

    engine = rust.launch_engine_cores(ns)

    assert isinstance(engine, rust_lifecycle.EngineProcessGroup)
    (manager,) = _FakeManager.instances
    assert manager.started_in == os.getpid()
    assert manager.kwargs == {
        "local_engine_count": 2,
        "start_index": 0,
        "local_start_index": 0,
        "vllm_config": recorded["headless_config"],
        "local_client": False,
        "handshake_address": "tcp://127.0.0.1:24321",
        "executor_class": recorded["Executor"],
        "log_stats": True,
    }
    assert recorded["executor_config"] is recorded["headless_config"]
    # The config is the headless one, from the launcher's namespace re-aimed
    # at the handshake port (not from argv).
    ((config_args, usage_context, headless),) = recorded["configs"]
    assert config_args is ns and usage_context == 1 and headless is True
    assert ns.headless is True and ns.data_parallel_rpc_port == 24321
    assert (
        engine.pids == [_FAKE_CORE_PID, _FAKE_CORE_PID + 1]
        and engine.pid == _FAKE_CORE_PID
        and engine.poll() is None
    )


class _ManagerFromVllm035(_FakeManager):
    """`CoreEngineProcManager` from vLLM 0.35 (vllm-project/vllm#68674): its
    stats keyword is `collect_stats`, no longer `log_stats`."""

    def __init__(self, *, collect_stats, **kwargs):
        super().__init__(collect_stats=collect_stats, **kwargs)


def test_launch_engine_cores_passes_the_stats_switch_as_collect_stats_on_vllm_035(monkeypatch):
    """vLLM 0.35 renamed the manager's `log_stats` to `collect_stats`: the
    launch passes `not disable_log_stats` under the new name, so the cores
    start. The run_headless test above covers `log_stats` on older vLLM."""
    _stub_engine_core_launch(monkeypatch, _parallel())
    _install(monkeypatch, "vllm.v1.engine.utils", CoreEngineProcManager=_ManagerFromVllm035)
    args = argparse.Namespace(model="org/m", host=None, port=50051)
    ns = rust.headless_namespace(args, handshake_port=24321, data_parallel_size=2)

    rust.launch_engine_cores(ns)

    (started,) = _FakeManager.instances
    assert "log_stats" not in started.kwargs
    assert started.kwargs["collect_stats"] is True


@pytest.mark.parametrize(
    "overrides", [{"node_rank_within_dp": 1}, {"data_parallel_backend": "ray"}]
)
def test_launch_engine_cores_leaves_worker_ranks_and_ray_to_the_spawned_launcher(
    monkeypatch, overrides
):
    """The launcher alone serves a multi-node engine's worker ranks and the
    ray backend: those still go through the spawned `run_headless`, unchanged."""
    _stub_engine_core_launch(monkeypatch, _parallel(**overrides))
    launched: list[argparse.Namespace] = []
    fallback = FakeEngine()

    def fake_launch(ns):
        launched.append(ns)
        return fallback

    monkeypatch.setattr(rust, "launch_headless_engine", fake_launch)
    ns = rust.headless_namespace(
        argparse.Namespace(model="org/m", host=None, port=50051),
        handshake_port=24321,
        data_parallel_size=2,
    )
    assert rust.launch_engine_cores(ns) is fallback
    assert launched == [ns] and _FakeManager.instances == []


def test_serve_rust_starts_the_engine_cores_from_this_process(monkeypatch, tmp_path):
    """smg-lab#43 end to end: `serve_rust` builds the servicer's config, binds
    the server, then starts the cores in this process against the server's
    handshake port; the supervisor gets the cores' handle."""
    recorded = _stub_engine_core_launch(monkeypatch, _parallel())
    _stub_engine_exceptions(monkeypatch)
    _install_fake_servicer(monkeypatch, FakeServer)
    monkeypatch.setattr(rust.multiprocessing, "get_context", lambda method: pytest.fail(method))
    monkeypatch.setattr(rust, "resolve_tokenizer_dir", lambda *a, **k: str(tmp_path))
    monkeypatch.setattr(rust_lifecycle, "free_port", lambda exclude=(): 24321)
    monkeypatch.setenv("SMG_ZMQ_SOCKET_DIR", str(tmp_path))
    supervised: dict = {}

    async def fake_supervise(server, engine, *, drain_secs, **_kwargs):
        supervised["server"], supervised["engine"] = server, engine
        return 0

    monkeypatch.setattr(rust_lifecycle, "supervise", fake_supervise)
    args = argparse.Namespace(
        model_tag="org/m", model="org/m", grpc=True, host=None, port=50051, max_model_len=4096
    )
    assert asyncio.run(rust.serve_rust(args)) == 0

    engine = supervised["engine"]
    assert isinstance(engine, rust_lifecycle.EngineProcessGroup)
    (manager,) = _FakeManager.instances
    assert manager.started_in == os.getpid()
    assert manager.kwargs["handshake_address"] == supervised["server"].kwargs["handshake_address"]
    assert manager.kwargs["local_engine_count"] == supervised["server"].kwargs["engine_count"] == 2
    # Two configs in this process: the servicer's own, then the headless one.
    assert [(call[1], call[2]) for call in recorded["configs"]] == [(1, False), (1, True)]
    assert recorded["configs"][0][0] is args and recorded["configs"][1][0].headless is True


def test_serve_rust_fakes_leave_the_installed_package_untouched():
    """The fakes `_install_fake_servicer` installs (the helper every `serve_rust`
    test here goes through) go under a fake ``smg`` package, so the installed
    one keeps its own ``servicer`` module once a test is over. Skipped where the
    `smg` wheel is not installed."""
    servicer = pytest.importorskip("smg.servicer")
    package = sys.modules["smg"]
    with pytest.MonkeyPatch.context() as monkeypatch:
        _install_fake_servicer(monkeypatch, FakeServer)
    assert sys.modules["smg"] is package
    assert package.servicer is servicer


def test_install_undoes_a_fake_under_a_real_package():
    """A fake installed under a real package is undone with the test, the
    attribute on the package like the ``sys.modules`` entry, so a later
    ``from smg_grpc_servicer.vllm import servicer`` gets the real module."""
    from smg_grpc_servicer import vllm as package

    name = "smg_grpc_servicer.vllm.servicer"
    before = (vars(package).get("servicer"), sys.modules.get(name))
    with pytest.MonkeyPatch.context() as monkeypatch:
        fake = _install(monkeypatch, name)
        assert package.servicer is fake and sys.modules[name] is fake
    assert (vars(package).get("servicer"), sys.modules.get(name)) == before


def test_every_rust_binding_reports_its_in_flight_requests():
    """The drain waits on the in-flight count; a wheel built without it would
    leave every launcher on the timed drain without a word. Skipped where the
    `smg` wheel is not installed."""
    servicer = pytest.importorskip("smg.servicer")
    for name in (
        "VllmGrpcServer",
        "SglangGrpcServer",
        "TokenSpeedGrpcServer",
        "TrtllmGrpcServer",
    ):
        assert hasattr(getattr(servicer, name), "active_requests"), name


def test_serve_rust_constructs_the_server_with_keywords_the_binding_takes(monkeypatch, tmp_path):
    """The keyword set `serve_rust` hands the Rust server is bound against the
    compiled binding's constructor: a fact the launcher gains without a
    parameter on the binding fails here, not at the engine's start
    (smg-lab#169). Skipped where the `smg` wheel is not installed."""
    servicer = pytest.importorskip("smg.servicer")
    signature = inspect.signature(servicer.VllmGrpcServer)
    _stub_engine_core_launch(monkeypatch, _parallel())
    _stub_engine_exceptions(monkeypatch)
    _install_fake_servicer(monkeypatch, FakeServer)
    monkeypatch.setattr(rust, "resolve_tokenizer_dir", lambda *a, **k: str(tmp_path))
    monkeypatch.setattr(rust_lifecycle, "free_port", lambda exclude=(): 24321)
    monkeypatch.setenv("SMG_ZMQ_SOCKET_DIR", str(tmp_path))
    constructed: dict = {}

    async def fake_supervise(server, engine, *, drain_secs, **_kwargs):
        constructed["kwargs"] = server.kwargs
        return 0

    monkeypatch.setattr(rust_lifecycle, "supervise", fake_supervise)
    args = argparse.Namespace(
        model_tag="org/m", model="org/m", grpc=True, host=None, port=50051, max_model_len=4096
    )
    assert asyncio.run(rust.serve_rust(args)) == 0

    kwargs = constructed["kwargs"]
    unexpected = sorted(set(kwargs) - set(signature.parameters))
    assert not unexpected, f"keywords the binding's constructor does not take: {unexpected}"
    # The required parameters are all given too; pyo3 refuses the call otherwise.
    signature.bind(**kwargs)


def test_serve_rust_multinode_constructs_the_server_with_keywords_the_binding_takes(
    monkeypatch, tmp_path
):
    """Multi-node MoE `serve_rust` also binds its `parallel_config` keyword
    against the compiled binding's signature."""
    servicer = pytest.importorskip("smg.servicer")
    signature = inspect.signature(servicer.VllmGrpcServer)
    parallel = _parallel(
        data_parallel_size=4,
        data_parallel_size_local=2,
        data_parallel_rank=0,
        data_parallel_master_ip="10.0.0.5",
        data_parallel_master_port=31005,
        _data_parallel_master_port_list=[31001, 31002],
        _coord_store_port=0,
        data_parallel_rpc_port=13345,
    )
    _stub_engine_core_launch(monkeypatch, parallel, is_moe=True)
    _stub_engine_exceptions(monkeypatch)

    class Binding(FakeServer):
        __signature__ = signature

    _install_fake_servicer(monkeypatch, Binding)
    monkeypatch.setattr(rust, "resolve_tokenizer_dir", lambda *a, **k: str(tmp_path))
    base_facts = rust.model_info_from_config(_config())
    monkeypatch.setattr(
        rust,
        "model_info_from_config",
        lambda *_a, **_k: {
            **base_facts,
            "data_parallel_size": 4,
            "kv_events_endpoint": "",
        },
    )
    constructed: dict = {}

    async def fake_supervise(server, engine, *, drain_secs, **_kwargs):
        constructed["kwargs"] = server.kwargs
        return 0

    monkeypatch.setattr(rust_lifecycle, "supervise", fake_supervise)
    args = argparse.Namespace(
        model_tag="org/m",
        model="org/m",
        grpc=True,
        host="0.0.0.0",
        port=50051,
        data_parallel_size=4,
        data_parallel_size_local=2,
        data_parallel_address="10.0.0.5",
        data_parallel_rpc_port=13345,
        data_parallel_start_rank=0,
        kv_events_config=None,
    )
    assert asyncio.run(rust.serve_rust(args)) == 0

    kwargs = constructed["kwargs"]
    assert "parallel_config" in kwargs
    takes_the_count = "data_parallel_size_local" in signature.parameters
    assert kwargs.get("data_parallel_size_local") == (2 if takes_the_count else None)
    unexpected = sorted(set(kwargs) - set(signature.parameters))
    assert not unexpected, f"keywords the binding's constructor does not take: {unexpected}"
    signature.bind(**kwargs)


def test_serve_rust_holds_readiness_for_the_planned_warm_up(monkeypatch, tmp_path):
    """With a warm-up planned (the default knob, a generation model whose
    resolved config carries a running window and an admission step), the
    server's readiness is held before the engine cores start through the
    health-only setter (admission stays open for the pass's own requests; the
    drain switch is never touched) and the supervisor is handed the pass,
    which flips SERVING when it ran; with the knob off, neither happens."""
    config = _config()
    config.scheduler_config = SimpleNamespace(max_num_seqs=8, max_num_batched_tokens=512)
    engine_args = SimpleNamespace(
        create_engine_config=lambda usage_context: config, disable_log_stats=False
    )
    _stub_frontend_args(monkeypatch)
    _stub_engine_exceptions(monkeypatch)
    _install(
        monkeypatch,
        "vllm.engine.arg_utils",
        AsyncEngineArgs=SimpleNamespace(from_cli_args=lambda args: engine_args),
    )
    _install(monkeypatch, "vllm.usage.usage_lib", UsageContext=SimpleNamespace(OPENAI_API_SERVER=1))
    _install_fake_servicer(monkeypatch, FakeServer)
    monkeypatch.setattr(rust, "launch_engine_cores", lambda ns: FakeEngine())
    monkeypatch.setattr(rust, "resolve_tokenizer_dir", lambda *a, **k: str(tmp_path))
    monkeypatch.setattr(rust_lifecycle, "free_port", lambda exclude=(): 24321)
    monkeypatch.setenv("SMG_ZMQ_SOCKET_DIR", str(tmp_path))
    recorded: dict = {}

    async def fake_supervise(server, engine, *, drain_secs, **kwargs):
        recorded["server"], recorded["supervise_kwargs"] = server, kwargs
        return 0

    monkeypatch.setattr(rust_lifecycle, "supervise", fake_supervise)
    args = argparse.Namespace(
        model_tag="org/m", model="org/m", grpc=True, host=None, port=50051, max_model_len=4096
    )
    assert asyncio.run(rust.serve_rust(args)) == 0
    assert recorded["server"].events == ["ready:False"]
    assert callable(recorded["supervise_kwargs"]["warmup"])
    # The server and the plan share the process's nonce: the hold admits the
    # pass's own ids and nothing a client could spell.
    nonce = recorded["server"].kwargs["warmup_nonce"]
    assert re.fullmatch(r"[0-9a-z]+", nonce)
    plan = recorded["supervise_kwargs"]["warmup"].args[0]
    ids = [request.request_id for step in plan.steps for request in step.requests]
    assert ids and all(request_id.startswith(f"smg-warmup-{nonce}-") for request_id in ids)

    monkeypatch.setenv(rust.WARMUP_ENV, "off")
    assert asyncio.run(rust.serve_rust(args)) == 0
    assert recorded["server"].events == []
    assert "warmup" not in recorded["supervise_kwargs"]
    assert recorded["supervise_kwargs"]["linger_secs"] == rust_lifecycle.DRAIN_LINGER_SECS


# ---------------------------------------------------------------------------
# Lifecycle
# ---------------------------------------------------------------------------


class FakeServer:
    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.address = "127.0.0.1:50051"
        self.engine_ready = False
        self.last_error = None
        self.running = True
        self.events: list[str] = []
        self.alive_reports = 0

    def note_engine_alive(self) -> None:
        self.alive_reports += 1

    def set_serving(self, serving: bool) -> None:
        self.events.append(f"serving:{serving}")

    def set_ready(self, ready: bool) -> None:
        self.events.append(f"ready:{ready}")

    def stop(self, timeout: float) -> None:
        self.events.append(f"stop:{timeout}")


class FakeEngine:
    def __init__(self, *_args, **_kwargs):
        self.returncode = None
        self.pid = 99
        self.events: list[str] = []

    def poll(self):
        return self.returncode

    def terminate(self) -> None:
        self.events.append("terminate")
        self.returncode = -15

    def wait(self, timeout=None):
        return self.returncode

    def kill(self) -> None:
        self.events.append("kill")

    def kill_descendants(self) -> int:
        return 0  # the straggler sweep finds nothing behind a fake


def _run_supervise(server, engine, *, before, drain_secs=0.0):
    async def run():
        stop = asyncio.Event()
        task = asyncio.create_task(
            rust_lifecycle.supervise(
                server,
                engine,
                drain_secs=drain_secs,
                stop_timeout=1.0,
                stop_event=stop,
                poll_secs=0.01,
            )
        )
        await asyncio.sleep(0.05)
        before(stop)
        return await task

    return asyncio.run(run())


def test_supervise_exits_nonzero_when_the_engine_dies():
    server, engine = FakeServer(), FakeEngine()

    def engine_dies(_stop):
        engine.returncode = 3

    assert _run_supervise(server, engine, before=engine_dies) == 1
    assert server.events == ["serving:False", "stop:1.0"]
    assert engine.events == []


def test_supervise_exits_nonzero_on_a_server_error_and_terminates_the_engine():
    server, engine = FakeServer(), FakeEngine()

    def server_fails(_stop):
        server.last_error = "engine connection failed: handshake timed out"

    assert _run_supervise(server, engine, before=server_fails) == 1
    assert server.events == ["serving:False", "stop:1.0"]
    assert engine.events == ["terminate"]


def test_supervise_drains_then_stops_on_a_signal():
    server, engine = FakeServer(), FakeEngine()
    server.engine_ready = True
    assert _run_supervise(server, engine, before=lambda stop: stop.set(), drain_secs=0.01) == 0
    # Draining is announced before the stop, with the engine still up for it.
    assert server.events == ["serving:False", "stop:1.0"]
    assert engine.events == ["terminate"]


class CountingServer(FakeServer):
    """A server that reports its in-flight streams: ``counts`` is what
    successive reads return (the last value repeats)."""

    def __init__(self, counts):
        super().__init__()
        self.engine_ready = True
        self._counts = list(counts)
        self.reads: list[int] = []  # every count the drain read, in order

    @property
    def active_requests(self) -> int:
        count = self._counts.pop(0) if len(self._counts) > 1 else self._counts[0]
        self.reads.append(count)
        return count


# A wait timed on a large monotonic clock can come out a rounding step under its bound.
_CLOCK_SLACK = 1e-6


def _drain_time(server, engine, drain_secs, linger_secs=0.0):
    async def run():
        loop = asyncio.get_running_loop()
        started = loop.time()
        await rust_lifecycle.drain_server(server, engine, drain_secs, 0.01, linger_secs=linger_secs)
        return loop.time() - started

    return asyncio.run(run())


def test_drain_ends_at_once_when_nothing_is_in_flight():
    assert _drain_time(CountingServer([0]), FakeEngine(), drain_secs=30.0) < 0.5


def test_drain_waits_for_in_flight_streams_and_ends_when_they_finish():
    # Three reads with streams open, then none: done long before the bound,
    # and not before the count reached zero.
    server = CountingServer([2, 2, 1, 0])
    elapsed = _drain_time(server, FakeEngine(), drain_secs=30.0)
    assert server.reads == [2, 2, 1, 0]
    assert elapsed < 1.0


def test_drain_lingers_after_the_last_stream_within_the_bound():
    assert (
        0.2 - _CLOCK_SLACK
        <= _drain_time(CountingServer([0]), FakeEngine(), 30.0, linger_secs=0.2)
        < 1.0
    )
    # The linger never stretches the bound.
    assert _drain_time(CountingServer([1, 0]), FakeEngine(), 0.05, linger_secs=5.0) < 0.5


def test_the_linger_ends_when_the_engine_exits(caplog):
    """The linger watches the engine like the rest of the drain: an engine
    that exits meanwhile is not waited on for the rest of the linger."""
    engine = FakeEngine()

    async def run():
        loop = asyncio.get_running_loop()
        loop.call_later(0.1, setattr, engine, "returncode", -9)
        started = loop.time()
        failed = not await rust_lifecycle.drain_server(
            CountingServer([0]), engine, 30.0, 0.01, linger_secs=30.0
        )
        return failed, loop.time() - started

    with caplog.at_level(logging.WARNING, logger=rust_lifecycle.logger.name):
        failed, elapsed = asyncio.run(run())
    assert failed and 0.1 - _CLOCK_SLACK <= elapsed < 1.0
    assert "Engine exited with code -9 during drain" in caplog.text


def test_drain_stops_at_the_bound_and_warns_with_the_streams_it_cuts(caplog):
    with caplog.at_level(logging.WARNING, logger=rust_lifecycle.logger.name):
        elapsed = _drain_time(CountingServer([3]), FakeEngine(), drain_secs=0.1)
    assert 0.1 - _CLOCK_SLACK <= elapsed < 1.0
    assert "3 request(s) still in flight" in caplog.text


def test_drain_ends_when_the_engine_exits():
    engine = FakeEngine()
    engine.returncode = -9
    assert _drain_time(CountingServer([5]), engine, drain_secs=30.0) < 0.5


def test_drain_without_an_in_flight_count_waits_the_whole_bound():
    assert 0.1 - _CLOCK_SLACK <= _drain_time(FakeServer(), FakeEngine(), drain_secs=0.1) < 1.0


class UnreadableAfter(CountingServer):
    """Reports ``counts``, then a getter that ``fails`` (raises) or reports
    nothing."""

    def __init__(self, counts, *, fails):
        super().__init__(counts)
        self._reads, self._fails = len(counts), fails

    @property
    def active_requests(self):
        if self._reads:
            self._reads -= 1
            return CountingServer.active_requests.fget(self)
        if self._fails:
            raise RuntimeError("binding lost its registry")
        return None


@pytest.mark.parametrize("fails", [True, False], ids=["getter-raises", "getter-returns-none"])
def test_drain_waits_out_the_bound_when_the_count_turns_unreadable(caplog, fails):
    """A count that cannot be read mid-drain is unknown, not zero: the rest
    of the bound is waited out instead of stopping on streams in flight."""
    server = UnreadableAfter([2, 2], fails=fails)
    with caplog.at_level(logging.WARNING, logger=rust_lifecycle.logger.name):
        elapsed = _drain_time(server, FakeEngine(), drain_secs=0.3)
    assert 0.3 - _CLOCK_SLACK <= elapsed < 1.0
    assert "became unreadable during the drain" in caplog.text
    assert "waiting out the remaining" in caplog.text


def test_drain_reports_what_it_waits_on_periodically(monkeypatch, caplog):
    monkeypatch.setattr(rust_lifecycle, "_DRAIN_LOG_SECS", 0.05)
    with caplog.at_level(logging.INFO, logger=rust_lifecycle.logger.name):
        _drain_time(CountingServer([4]), FakeEngine(), drain_secs=0.2)
    assert "Draining: 4 request(s) in flight, waiting up to 0.2s" in caplog.text
    assert "Draining: 4 request(s) in flight after 0s" in caplog.text


@pytest.mark.parametrize(
    "server",
    [CountingServer([3]), CountingServer([0]), FakeServer()],
    ids=["busy", "linger", "timed"],
)
def test_a_second_signal_cuts_the_drain_short(caplog, server):
    """Whatever the drain waits on (streams, the linger, a timed drain), a
    second signal ends it and the stop proceeds."""

    async def run():
        loop = asyncio.get_running_loop()
        cut = asyncio.Event()
        loop.call_later(0.1, cut.set)
        started = loop.time()
        await rust_lifecycle.drain_server(
            server, FakeEngine(), 30.0, 0.01, linger_secs=30.0, cut=cut
        )
        return loop.time() - started

    with caplog.at_level(logging.WARNING, logger=rust_lifecycle.logger.name):
        assert asyncio.run(run()) < 1.0
    assert "A second shutdown signal ended the drain" in caplog.text


def test_the_signal_handler_starts_the_drain_then_cuts_it():
    stop, cut = asyncio.Event(), asyncio.Event()
    on_signal = rust_lifecycle.shutdown_signal_handler(stop, cut)
    on_signal()
    assert stop.is_set() and not cut.is_set()
    on_signal()
    assert cut.is_set()
    on_signal()  # a third changes nothing
    assert stop.is_set() and cut.is_set()


def test_supervise_stops_at_once_on_a_second_signal_during_the_drain():
    server, engine = CountingServer([5]), FakeEngine()

    async def run():
        stop, cut = asyncio.Event(), asyncio.Event()
        on_signal = rust_lifecycle.shutdown_signal_handler(stop, cut)
        task = asyncio.create_task(
            rust_lifecycle.supervise(
                server,
                engine,
                drain_secs=30.0,
                stop_timeout=1.0,
                stop_event=stop,
                poll_secs=0.01,
                drain_cut=cut,
            )
        )
        await asyncio.sleep(0.05)
        on_signal()  # the drain begins: five streams in flight, 30 s bound
        await asyncio.sleep(0.1)
        assert not task.done()
        on_signal()
        return await asyncio.wait_for(task, 1.0)

    assert asyncio.run(run()) == 0
    assert server.events == ["serving:False", "stop:1.0"]
    assert engine.events == ["terminate"]


def test_supervise_passes_its_linger_to_the_drain():
    server, engine = CountingServer([0]), FakeEngine()

    async def run():
        stop = asyncio.Event()
        task = asyncio.create_task(
            rust_lifecycle.supervise(
                server,
                engine,
                drain_secs=30.0,
                stop_timeout=1.0,
                stop_event=stop,
                poll_secs=0.01,
                linger_secs=0.3,
            )
        )
        await asyncio.sleep(0.02)
        stop.set()
        # On the loop's clock, which keeps the linger: a loop clock of whole milliseconds
        # (uvloop's) ends it up to a tick early by `time.monotonic()`.
        loop = asyncio.get_running_loop()
        started = loop.time()
        await task
        return loop.time() - started

    assert 0.3 - _CLOCK_SLACK <= asyncio.run(run()) < 1.0


@pytest.mark.parametrize(
    "config, linger",
    [
        (None, rust_lifecycle.DRAIN_LINGER_SECS),
        ("", rust_lifecycle.DRAIN_LINGER_SECS),
        (SimpleNamespace(kv_role="kv_producer"), rust.KV_PRODUCER_DRAIN_LINGER_SECS),
        (
            {"kv_connector": "NixlConnector", "kv_role": "kv_both"},
            rust.KV_PRODUCER_DRAIN_LINGER_SECS,
        ),
        ('{"kv_connector": "NixlConnector", "kv_role": "kv_producer"}', 5.0),
        ('{"kv_connector": "NixlConnector", "kv_role": "kv_consumer"}', 1.0),
        ("not json", rust_lifecycle.DRAIN_LINGER_SECS),
    ],
)
def test_a_kv_producer_lingers_longer_after_the_drain(config, linger):
    """A PD prefill engine's stream ends with its prefill; the decode worker
    pulls the KV afterwards, so the engine stays up longer by default."""
    args = argparse.Namespace(kv_transfer_config=config)
    assert rust.default_drain_linger_secs(args) == linger
    assert rust.VllmLauncher().default_drain_linger_secs(args) == linger


def test_the_linger_is_read_with_the_launcher_knobs(tmp_path):
    names = dict(
        handshake_port_env="X_HS",
        drain_secs_env="X_DRAIN",
        startup_timeout_secs_env="X_START",
        startup_ceiling_secs_env="X_CEIL",
        silence_timeout_secs_env="X_SILENCE",
        prefill_tokens_per_sec_env="X_PREFILL",
        drain_linger_secs_env=rust.DRAIN_LINGER_SECS_ENV,
    )
    socket_dir = {"SMG_ZMQ_SOCKET_DIR": str(tmp_path)}
    read = rust_lifecycle.read_launcher_knobs
    assert read(**names, environ=socket_dir).drain_linger_secs == rust_lifecycle.DRAIN_LINGER_SECS
    producer = read(**names, default_drain_linger_secs=5.0, environ=socket_dir)
    assert producer.drain_linger_secs == 5.0
    env = {rust.DRAIN_LINGER_SECS_ENV: "0", **socket_dir}
    assert read(**names, default_drain_linger_secs=5.0, environ=env).drain_linger_secs == 0.0
    with pytest.raises(rust_lifecycle.ServicerConfigError, match="must be at least 0"):
        read(**names, environ={rust.DRAIN_LINGER_SECS_ENV: "-1", **socket_dir})


def test_an_unset_drain_knob_is_thirty_seconds(tmp_path):
    """The drain bound's default is what the chart's termination grace is
    sized for: 30 s when the launcher's variable is unset."""
    launcher = rust.VllmLauncher()
    knobs = rust_lifecycle.read_launcher_knobs(
        handshake_port_env=launcher.handshake_port_env,
        drain_secs_env=launcher.drain_secs_env,
        startup_timeout_secs_env=launcher.startup_timeout_secs_env,
        startup_ceiling_secs_env=launcher.startup_ceiling_secs_env,
        silence_timeout_secs_env=launcher.silence_timeout_secs_env,
        prefill_tokens_per_sec_env=launcher.prefill_tokens_per_sec_env,
        drain_linger_secs_env=launcher.drain_linger_secs_env,
        environ={"SMG_ZMQ_SOCKET_DIR": str(tmp_path)},
    )
    assert rust.DRAIN_SECS_ENV == "SMG_VLLM_SERVICER_DRAIN_SECS"
    assert knobs.drain_secs == 30.0


def test_supervise_stops_an_idle_server_without_waiting_out_the_drain_bound():
    server, engine = CountingServer([0]), FakeEngine()
    started = time.monotonic()
    assert _run_supervise(server, engine, before=lambda stop: stop.set(), drain_secs=30.0) == 0
    assert time.monotonic() - started < rust_lifecycle.DRAIN_LINGER_SECS + 1.0
    assert server.events == ["serving:False", "stop:1.0"]
    assert engine.events == ["terminate"]


def test_supervise_reports_the_engine_alive_while_its_handshake_runs():
    """Every poll that finds the engine process alive before the handshake
    completed is a sign of life for the server's startup bound; a connected
    engine needs no more reports."""
    server, engine = FakeServer(), FakeEngine()
    assert _run_supervise(server, engine, before=lambda stop: stop.set()) == 0
    assert server.alive_reports >= 1

    connected, engine = FakeServer(), FakeEngine()
    connected.engine_ready = True
    assert _run_supervise(connected, engine, before=lambda stop: stop.set()) == 0
    assert connected.alive_reports == 0

    class ServerWithoutReports(FakeServer):
        note_engine_alive = None  # an older binding: the supervisor does without

    assert _run_supervise(ServerWithoutReports(), FakeEngine(), before=lambda stop: stop.set()) == 0


def test_supervise_exits_nonzero_when_an_engine_core_dies_and_shuts_the_others_down():
    """One core's exit code ends the engine: the loop exits 1, the manager
    shuts the surviving cores down, nothing is terminated twice."""
    manager = _FakeManager(local_engine_count=2)
    server, engine = FakeServer(), rust_lifecycle.EngineProcessGroup(manager)

    def core_dies(_stop):
        manager.processes[1].exitcode = 3

    assert _run_supervise(server, engine, before=core_dies) == 1
    assert server.events == ["serving:False", "stop:1.0"]
    assert manager.events == ["shutdown:None"]
    assert [core.events for core in manager.processes] == [["terminate"], []]
    # The exit code is the one that ended the engine, not the sibling's.
    assert engine.poll() == 3 and engine.wait() == 3


def test_supervise_terminates_the_engine_cores_through_the_manager_on_a_signal():
    manager = _FakeManager(local_engine_count=2)
    server = FakeServer()
    server.engine_ready = True
    engine = rust_lifecycle.EngineProcessGroup(manager, shutdown_timeout=7.0)
    assert _run_supervise(server, engine, before=lambda stop: stop.set(), drain_secs=0.01) == 0
    assert server.events == ["serving:False", "stop:1.0"]
    assert manager.events == ["shutdown:7.0"]
    # Terminated once each through the manager, waited for, never killed.
    assert [_signals(core) for core in manager.processes] == [["terminate"], ["terminate"]]


def test_engine_process_group_is_popen_shaped():
    manager = _FakeManager(local_engine_count=2)
    engine = rust_lifecycle.EngineProcessGroup(manager)
    assert engine.pid == _FAKE_CORE_PID and engine.pids == [_FAKE_CORE_PID, _FAKE_CORE_PID + 1]
    assert engine.poll() is None and manager.events == []
    with pytest.raises(subprocess.TimeoutExpired):
        engine.wait(timeout=0.1)
    # `kill` reaches every core directly; the manager's one-shot shutdown is
    # not relied on for it, and nothing is left for it to do.
    engine.kill()
    assert [_signals(core) for core in manager.processes] == [["kill"], ["kill"]]
    assert engine.wait() == -9 and engine.poll() == -9 and manager.events == []
    assert engine.kill_descendants() == 0


def _signals(core: _FakeCore) -> list[str]:
    return [event for event in core.events if not event.startswith("join")]


def test_configure_logging_gives_the_package_a_handler(monkeypatch, capsys):
    """No handler anywhere (vLLM configured none, no launcher of its own did):
    the Rust path's lifecycle lines get a plain stderr handler, and what the
    package logged before (the plugin's parse step) comes out through it first."""
    import logging

    from smg_grpc_servicer.vllm import attach_vllm_logging

    root = logging.getLogger()
    pkg = logging.getLogger("smg_grpc_servicer")
    monkeypatch.setattr(root, "handlers", [])
    monkeypatch.setattr(pkg, "handlers", [])
    monkeypatch.setattr(logging.getLogger("vllm"), "handlers", [])
    monkeypatch.delenv("VLLM_LOGGING_LEVEL", raising=False)
    level_before = root.level
    try:
        assert attach_vllm_logging() is False  # the hold, as at the parse
        logging.getLogger("smg_grpc_servicer.vllm.capture_cap").info(
            "CUDA-graph capture cap: held until a handler exists"
        )
        rust.configure_logging()
        assert root.handlers
        assert pkg.handlers == []  # the hold is over
        logging.getLogger("smg_grpc_servicer.vllm.rust").info("listening")
    finally:
        root.setLevel(level_before)
    err = capsys.readouterr().err
    assert err.index("CUDA-graph capture cap: held until a handler exists") < err.index("listening")


# vLLM's own default for its ZMQ publisher's endpoint: one fixed port, which
# the Rust path no longer leaves in place (a second engine on the host, or a
# publisher a process left behind, held it, and the engine died at its bind).
KV_EVENTS_ENDPOINT = "tcp://*:5557"


def _kv_events(config):
    """``(enable_kv_cache_events, publisher, endpoint, replay_endpoint)`` as
    vLLM ends up seeing them, from either form ``default_kv_events_config``
    returns: the JSON dict the launcher's parser takes when ``vllm.config`` is
    not importable (the unit-test job without an engine), or vLLM's own
    ``KVEventsConfig`` when it is (the engine-gated job, where the engine args
    hold the typed form)."""
    if isinstance(config, dict):
        config = SimpleNamespace(**config)
    return (
        config.enable_kv_cache_events,
        config.publisher,
        config.endpoint,
        getattr(config, "replay_endpoint", None),
    )


def _publisher_ports(config) -> tuple[int, int]:
    """Assert ``config`` enables ZMQ KV events at a free port on this
    host, never vLLM's fixed default, paired with a distinct free replay port."""
    enabled, publisher, endpoint, replay_endpoint = _kv_events(config)
    assert (enabled, publisher) == (True, "zmq")
    assert endpoint.startswith("tcp://*:") and endpoint != KV_EVENTS_ENDPOINT
    assert replay_endpoint is not None and replay_endpoint.startswith("tcp://*:")
    assert replay_endpoint != endpoint
    port = int(endpoint.rpartition(":")[2])
    replay_port = int(replay_endpoint.rpartition(":")[2])
    assert rust_lifecycle._bindable(port)
    assert rust_lifecycle._bindable(replay_port)
    return port, replay_port


def _publisher_port(config) -> int:
    return _publisher_ports(config)[0]


def test_kv_event_publishing_is_on_by_default_under_the_rust_servicer(monkeypatch):
    """A launcher without --kv-events-config left vLLM publishing nothing and
    the router's cache-aware routing blind (smg-lab #1): the Rust path turns
    the ZMQ publisher on itself unless told otherwise, at a free port of this
    host (one per data-parallel engine) rather than vLLM's fixed default."""
    # Nothing given: the typed form when vllm.config is importable, else the
    # JSON form the parser takes; what vLLM sees is the same.
    args = argparse.Namespace(model="org/m")
    applied = rust.default_kv_events_config(args, environ={})
    _publisher_port(applied)
    assert args.kv_events_config is applied
    args = argparse.Namespace(model="org/m", kv_events_config=None)
    _publisher_port(rust.default_kv_events_config(args, environ={}))
    # Three data-parallel engines publish on three consecutive ports with a
    # disjoint three-port replay block: all free.
    args = argparse.Namespace(model="org/m", data_parallel_size=3)
    base, replay_base = _publisher_ports(rust.default_kv_events_config(args, environ={}))
    assert all(rust_lifecycle._bindable(base + rank) for rank in range(3))
    assert all(rust_lifecycle._bindable(replay_base + rank) for rank in range(3))
    assert set(range(base, base + 3)).isdisjoint(range(replay_base, replay_base + 3))
    # The opt-out.
    for value in ("0", "false", "No", " off "):
        args = argparse.Namespace(model="org/m", kv_events_config=None)
        assert rust.default_kv_events_config(args, environ={rust.KV_EVENTS_ENV: value}) is None
        assert args.kv_events_config is None
    args = argparse.Namespace(model="org/m")
    _publisher_port(rust.default_kv_events_config(args, environ={rust.KV_EVENTS_ENV: "1"}))
    # An explicit configuration is kept as given: off, and one that names the
    # fixed default endpoint, which is then the operator's.
    for given in (
        SimpleNamespace(enable_kv_cache_events=False, publisher="null"),
        SimpleNamespace(enable_kv_cache_events=True, publisher="zmq", endpoint=KV_EVENTS_ENDPOINT),
    ):
        args = argparse.Namespace(model="org/m", kv_events_config=given)
        assert rust.default_kv_events_config(args, environ={}) is None
        assert args.kv_events_config is given

    # vLLM's own dataclass once vllm.config is importable, in vLLM 0.31's
    # shape: the typed form carries the two settings and the endpoint, and
    # leaves the rest at vLLM's defaults.
    @dataclasses.dataclass
    class KVEventsConfig:
        enable_kv_cache_events: bool = False
        publisher: str | None = None
        endpoint: str = KV_EVENTS_ENDPOINT
        replay_endpoint: str | None = None
        buffer_steps: int = 10_000
        hwm: int = 100_000
        max_queue_size: int = 100_000
        topic: str = ""

        def __post_init__(self):
            if self.publisher is None:
                self.publisher = "zmq" if self.enable_kv_cache_events else "null"

    _install(monkeypatch, "vllm.config", KVEventsConfig=KVEventsConfig)
    args = argparse.Namespace(model="org/m")
    applied = rust.default_kv_events_config(args, environ={})
    assert isinstance(applied, KVEventsConfig)
    _publisher_port(applied)
    assert applied == KVEventsConfig(
        enable_kv_cache_events=True,
        publisher="zmq",
        endpoint=applied.endpoint,
        replay_endpoint=applied.replay_endpoint,
    )
    assert args.kv_events_config is applied


def test_serve_rust_wires_the_server_the_engine_and_the_supervisor(monkeypatch, tmp_path):
    """The upstream hook hands `serve_rust` its parsed namespace: the Rust
    server binds the launcher's host/port, the engine cores are launched
    from that same namespace (plus the handshake), and both are supervised.
    argv is never consulted, so the `vllm serve <model> --grpc` form works."""
    recorded: dict = {}

    class AsyncEngineArgs:
        @staticmethod
        def from_cli_args(args):
            recorded["engine_args_from"] = args
            return SimpleNamespace(
                create_engine_config=lambda usage_context: _config(),
                disable_log_stats=False,
            )

    _stub_frontend_args(monkeypatch)
    _stub_engine_exceptions(monkeypatch)
    _install(monkeypatch, "vllm.engine.arg_utils", AsyncEngineArgs=AsyncEngineArgs)
    _install(monkeypatch, "vllm.usage.usage_lib", UsageContext=SimpleNamespace(OPENAI_API_SERVER=1))
    _install_fake_servicer(monkeypatch, FakeServer, lambda: recorded.setdefault("tracing", True))
    launched: list[argparse.Namespace] = []

    def fake_launch(ns):
        launched.append(ns)
        return FakeEngine()

    monkeypatch.setattr(rust, "launch_engine_cores", fake_launch)
    monkeypatch.setattr(rust, "resolve_tokenizer_dir", lambda *a, **k: str(tmp_path))
    monkeypatch.setattr(rust_lifecycle, "free_port", lambda exclude=(): 24321)
    monkeypatch.setattr(sys, "argv", ["vllm", "serve", "org/m", "--grpc", "--port", "50051"])
    monkeypatch.setenv("SMG_ZMQ_SOCKET_DIR", str(tmp_path))
    monkeypatch.setenv("SMG_VLLM_SERVICER_DRAIN_SECS", "0")

    async def fake_supervise(server, engine, *, drain_secs, **_kwargs):
        recorded["supervised"] = (server, engine, drain_secs)
        return 0

    monkeypatch.setattr(rust_lifecycle, "supervise", fake_supervise)

    args = argparse.Namespace(
        model_tag="org/m", model="org/m", grpc=True, host=None, port=50051, max_model_len=4096
    )
    assert asyncio.run(rust.serve_rust(args)) == 0

    server, engine, drain_secs = recorded["supervised"]
    assert isinstance(server, FakeServer) and isinstance(engine, FakeEngine)
    assert drain_secs == 0.0
    assert recorded["tracing"] is True

    # A launch that fails stops the already-bound server before propagating.
    servers: list[FakeServer] = []

    def recording_server(**kwargs):
        servers.append(FakeServer(**kwargs))
        return servers[-1]

    _install_fake_servicer(monkeypatch, recording_server)

    def failing_launch(ns):
        raise RuntimeError("engine would not start")

    monkeypatch.setattr(rust, "launch_engine_cores", failing_launch)
    with pytest.raises(RuntimeError, match="engine would not start"):
        asyncio.run(rust.serve_rust(args))
    assert servers[0].events == ["serving:False", "stop:5.0"]
    assert recorded["engine_args_from"] is args
    kwargs = server.kwargs
    # `vllm serve` leaves host unset; upstream binds every interface then.
    assert kwargs["bind_address"] == "0.0.0.0:50051"
    assert kwargs["ipc_base_url"] == f"ipc://{tmp_path}/servicer-{os.getpid()}"
    assert kwargs["handshake_address"] == "tcp://127.0.0.1:24321"
    assert kwargs["engine_count"] == 2
    assert kwargs["tokenizer_dir"] == str(tmp_path)
    assert kwargs["engine_startup_timeout_secs"] == rust_lifecycle.DEFAULT_STARTUP_TIMEOUT_SECS
    assert kwargs["engine_startup_ceiling_secs"] == rust_lifecycle.DEFAULT_STARTUP_CEILING_SECS
    assert kwargs["engine_silence_timeout_secs"] == rust_lifecycle.DEFAULT_SILENCE_TIMEOUT_SECS
    assert kwargs["engine_prefill_tokens_per_sec"] == rust_lifecycle.DEFAULT_PREFILL_TOKENS_PER_SEC
    assert kwargs["served_model_name"] == "served-a"
    assert kwargs["eos_token_ids"] == [151645, 151643, 7]
    assert kwargs["kv_connector"] == ""
    # The engine cores run with their statistics on: the servicer is told.
    assert kwargs["log_stats"] is True

    (ns,) = launched
    assert ns.model == "org/m" and ns.model_tag is None and ns.grpc is False
    assert ns.headless is True and ns.max_model_len == 4096
    assert ns.data_parallel_rpc_port == 24321
    assert ns.data_parallel_size == 2 and ns.data_parallel_size_local == 2
    # No --kv-events-config was given: the engine args and the engine cores
    # both see the publisher on at the same free port, in whichever form
    # vllm.config's presence decides (the typed one in the engine-gated job).
    port = _publisher_port(recorded["engine_args_from"].kv_events_config)
    assert _publisher_port(ns.kv_events_config) == port


# ── the knobs are validated before the bind (smg-lab #292) ─────────────────────


@pytest.mark.parametrize(
    "name, value, text",
    [
        ("SMG_VLLM_SERVICER_DRAIN_SECS", "abc", "is not a number"),
        ("SMG_VLLM_SERVICER_DRAIN_SECS", "-5", "must be at least 0"),
        ("SMG_VLLM_SERVICER_STARTUP_TIMEOUT_SECS", "abc", "is not a number"),
        ("SMG_VLLM_SERVICER_STARTUP_TIMEOUT_SECS", "-1", "must be greater than 0"),
        ("SMG_VLLM_SERVICER_HANDSHAKE_PORT", "70000", "must be between 1 and 65535"),
        ("SMG_VLLM_SERVICER_HANDSHAKE_PORT", "abc", "is not a port number"),
    ],
)
def test_serve_rust_refuses_a_bad_knob_before_any_engine_work(
    monkeypatch, tmp_path, name, value, text
):
    """smg-lab #292: the knobs are validated before the engine config is
    built, the server constructed (the port bound) or the engine launched;
    nothing of vLLM is imported before the verdict, so none of it is stubbed
    here. The drain was read only once the engine ran."""
    monkeypatch.setenv("SMG_ZMQ_SOCKET_DIR", str(tmp_path))
    monkeypatch.setenv(name, value)
    args = argparse.Namespace(model="org/m", grpc=True, host=None, port=50051)
    with pytest.raises(rust_lifecycle.ServicerConfigError, match=f"{name}='{value}' {text}"):
        asyncio.run(rust.serve_rust(args))


def test_serve_rust_refuses_a_socket_dir_that_is_a_file_before_any_engine_work(
    monkeypatch, tmp_path
):
    a_file = tmp_path / "a-file"
    a_file.write_text("not a directory")
    monkeypatch.setenv("SMG_ZMQ_SOCKET_DIR", str(a_file))
    args = argparse.Namespace(model="org/m", grpc=True, host=None, port=50051)
    with pytest.raises(
        rust_lifecycle.ServicerConfigError, match="SMG_ZMQ_SOCKET_DIR=.*not a directory"
    ):
        asyncio.run(rust.serve_rust(args))


def test_the_switch_answers_a_configuration_error_with_exit_code_2(monkeypatch, caplog):
    """smg-lab #292: through the launcher's switch, a knob the servicer cannot
    use is one ERROR line naming it and exit code 2, not the launcher's
    "Server failed" traceback; the Python path never runs."""
    import logging

    from smg_grpc_servicer.vllm import launcher_switch

    calls = []

    async def serve_grpc(args):
        calls.append(args)

    switched = launcher_switch.with_servicer_switch(serve_grpc)
    caplog.set_level(logging.ERROR)
    with pytest.raises(SystemExit) as raised:
        asyncio.run(switched(argparse.Namespace(servicer_impl="bogus")))
    assert raised.value.code == 2 and calls == []
    assert "SMG_VLLM_SERVICER_IMPL must be one of" in caplog.text

    async def failing_serve_rust(args):
        raise rust_lifecycle.ServicerConfigError(
            "SMG_VLLM_SERVICER_DRAIN_SECS='abc' is not a number"
        )

    monkeypatch.setattr(rust, "serve_rust", failing_serve_rust)
    with pytest.raises(SystemExit) as raised:
        asyncio.run(switched(argparse.Namespace(servicer_impl="rust")))
    assert raised.value.code == 2 and calls == []
    assert "SMG_VLLM_SERVICER_DRAIN_SECS='abc' is not a number" in caplog.text


def test_the_switch_refuses_the_rust_pipeline_before_the_python_launcher_builds_the_engine(
    monkeypatch, caplog
):
    """`--mm-processor smg` on the Python servicer: the servicer's own refusal
    comes after the engine is built and the model loaded (a crash loop under a
    restart policy, a full load per turn); the switch refuses it first, from
    the flags and the environment, with the servicer's message, one ERROR line
    and exit code 2, and the launcher's coroutine never runs."""
    import logging

    from smg_grpc_servicer.vllm import launcher_switch
    from smg_grpc_servicer.vllm.mm_processor import SMG_MODE_REFUSAL

    monkeypatch.delenv("SMG_VLLM_MM_PROCESSOR", raising=False)
    calls = []

    async def serve_grpc(args):
        calls.append(args)
        return "python ran"

    switched = launcher_switch.with_servicer_switch(serve_grpc)
    caplog.set_level(logging.ERROR)
    # The flag form.
    with pytest.raises(SystemExit) as raised:
        asyncio.run(switched(argparse.Namespace(servicer_impl="python", mm_processor="smg")))
    assert raised.value.code == 2 and calls == []
    assert SMG_MODE_REFUSAL in caplog.text
    # The environment form, on a launcher without the flag.
    monkeypatch.setenv("SMG_VLLM_MM_PROCESSOR", "smg")
    with pytest.raises(SystemExit) as raised:
        asyncio.run(switched(argparse.Namespace(servicer_impl="python")))
    assert raised.value.code == 2 and calls == []
    # Any other `--mm-*` value the servicer would refuse is refused here too.
    with pytest.raises(SystemExit) as raised:
        asyncio.run(switched(argparse.Namespace(servicer_impl="python", mm_max_inflight=0)))
    assert raised.value.code == 2 and calls == []
    assert "--mm-max-inflight=0 must be positive" in caplog.text
    # A mode the Python servicer serves runs the launcher's coroutine; the flag
    # wins over an exported `smg`.
    inprocess = argparse.Namespace(servicer_impl="python", mm_processor="inprocess")
    assert asyncio.run(switched(inprocess)) == "python ran" and calls == [inprocess]
    # The Rust path serves `smg`: not refused there.
    rust_calls = []

    async def fake_serve_rust(args):
        rust_calls.append(args)
        return 0

    monkeypatch.setattr(rust, "serve_rust", fake_serve_rust)
    smg_on_rust = argparse.Namespace(servicer_impl="rust", mm_processor="smg")
    with pytest.raises(SystemExit) as raised:
        asyncio.run(switched(smg_on_rust))
    assert raised.value.code == 0 and rust_calls == [smg_on_rust] and calls == [inprocess]


def test_require_python_media_mode_is_the_servicers_refusal_as_a_configuration_error():
    with pytest.raises(rust_lifecycle.ServicerConfigError, match="Rust servicer") as refused:
        rust.require_python_media_mode(argparse.Namespace(mm_processor="smg"), environ={})
    from smg_grpc_servicer.vllm.mm_processor import SMG_MODE_REFUSAL

    assert str(refused.value) == SMG_MODE_REFUSAL
    with pytest.raises(rust_lifecycle.ServicerConfigError, match="Rust servicer"):
        rust.require_python_media_mode(None, environ={"SMG_VLLM_MM_PROCESSOR": "smg"})
    assert rust.require_python_media_mode(argparse.Namespace(), environ={}) == "off"
    assert rust.require_python_media_mode(None, environ={"SMG_VLLM_MM_PROCESSOR": "redis"}) == (
        "redis"
    )
    # A launcher namespace without the flags (no plugin loaded) reads the environment.
    assert rust.require_python_media_mode(argparse.Namespace(model="org/m"), environ={}) == "off"


def test_the_switch_refuses_a_host_with_no_free_publisher_port_as_the_rust_path_does(
    monkeypatch, caplog
):
    """The default's endpoint is a port found free on the host; a host with no
    free block of them is a configuration error, and the switch answers it as
    the Rust path does: one ERROR line naming the knob and exit code 2, and
    the launcher's coroutine never runs, not a traceback out of it."""
    import logging

    from smg_grpc_servicer.vllm import launcher_switch

    monkeypatch.setenv(rust.SERVICER_IMPL_ENV, "python")
    monkeypatch.delenv(rust.KV_EVENTS_ENV, raising=False)
    refusal = "no block of 1 consecutive free ports for the KV event publishers"

    def no_block(ranks=1, exclude=()):
        raise rust_lifecycle.ServicerConfigError(
            f"{refusal} after 64 draws; pass --kv-events-config with an endpoint"
        )

    monkeypatch.setattr(rust_lifecycle, "_free_kv_events_endpoint_pair", no_block)
    served = []

    async def serve_grpc(args):
        served.append(args)

    switched = launcher_switch.with_servicer_switch(serve_grpc)
    caplog.set_level(logging.ERROR)
    with pytest.raises(SystemExit) as raised:
        asyncio.run(
            switched(argparse.Namespace(servicer_impl=None, model="org/m", kv_events_config=None))
        )
    assert raised.value.code == 2 and served == []
    assert refusal in caplog.text and "--kv-events-config" in caplog.text


def test_the_switch_refuses_the_python_servicer_under_the_tls_variables(monkeypatch, caplog):
    """The launcher's own listener is plain. A launch that set the servicer's
    TLS variables and selected the Python servicer is one ERROR line and exit
    code 2 before the launcher's serve_grpc runs, not a plain listener."""
    import logging

    from smg_grpc_servicer.vllm import launcher_switch

    served = []

    async def serve_grpc(args):
        served.append(args)

    switched = launcher_switch.with_servicer_switch(serve_grpc)
    monkeypatch.setenv(rust.SERVICER_IMPL_ENV, "python")
    monkeypatch.setenv("SMG_SERVICER_TLS_CERT_PATH", "/tls/chain.pem")
    caplog.set_level(logging.ERROR)
    with pytest.raises(SystemExit) as raised:
        asyncio.run(
            switched(argparse.Namespace(servicer_impl=None, model="org/m", kv_events_config=None))
        )
    assert raised.value.code == 2 and served == []
    assert (
        "SMG_SERVICER_TLS_CERT_PATH is set, and vLLM's Python servicer serves no TLS" in caplog.text
    )


def test_the_switch_turns_the_kv_event_publisher_on_for_the_python_servicer_too(
    monkeypatch, caplog
):
    """A launcher without --kv-events-config left vLLM publishing nothing under
    the Python servicer, while the Rust path turned the publisher on by itself:
    the switch applies the same default to the namespace before the launcher's
    own serve_grpc builds the engine from it, with the same opt-out and the
    same log line, and hands a Rust-path namespace over as parsed (that path
    applies its own)."""
    import logging

    from smg_grpc_servicer.vllm import launcher_switch

    served = []

    async def serve_grpc(args):
        served.append(args)

    switched = launcher_switch.with_servicer_switch(serve_grpc)
    monkeypatch.setenv(rust.SERVICER_IMPL_ENV, "python")
    monkeypatch.delenv(rust.KV_EVENTS_ENV, raising=False)
    # Nothing given: the launcher builds the engine from a namespace with the
    # publisher on (in whichever form the engine takes it: the typed one once
    # vllm.config is importable, the JSON form otherwise), and the operator
    # reads why and how to decide otherwise.
    args = argparse.Namespace(servicer_impl=None, model="org/m", kv_events_config=None)
    with caplog.at_level(logging.INFO):
        asyncio.run(switched(args))
    assert served == [args]
    _publisher_port(args.kv_events_config)
    assert (
        "KV event publishing enabled: no --kv-events-config was given, so vLLM's ZMQ "
        "publisher is on at a port found free on this host and SubscribeKvEvents relays "
        f"it; pass --kv-events-config to name the endpoint, or set {rust.KV_EVENTS_ENV}=0 to leave it off"
    ) in caplog.text
    # The opt-out: the namespace reaches the launcher as parsed, and nothing is said.
    caplog.clear()
    monkeypatch.setenv(rust.KV_EVENTS_ENV, "off")
    args = argparse.Namespace(servicer_impl=None, model="org/m", kv_events_config=None)
    with caplog.at_level(logging.INFO):
        asyncio.run(switched(args))
    assert served[-1] is args and args.kv_events_config is None
    assert "KV event publishing" not in caplog.text
    # An explicit configuration is kept as given, off included.
    monkeypatch.delenv(rust.KV_EVENTS_ENV)
    given = {"enable_kv_cache_events": False, "publisher": "null"}
    args = argparse.Namespace(servicer_impl=None, model="org/m", kv_events_config=given)
    asyncio.run(switched(args))
    assert served[-1] is args and args.kv_events_config is given
    # The Rust path: its launcher applies the default itself, so the switch
    # hands the namespace over as parsed.
    handed = []

    async def serve_rust(args):
        handed.append(args.kv_events_config)
        return 0

    monkeypatch.setattr(rust, "serve_rust", serve_rust)
    args = argparse.Namespace(servicer_impl="rust", model="org/m", kv_events_config=None)
    with pytest.raises(SystemExit):
        asyncio.run(switched(args))
    assert handed == [None] and served[-1] is not args


@pytest.mark.parametrize("source", ["flag", "env"])
def test_smg_media_options_forward_download_timeouts(source, monkeypatch):
    """Pass each resolved timeout through the actual launcher-to-Rust options."""
    from smg_grpc_servicer.vllm import mm_processor

    monkeypatch.setattr(mm_processor, "vllm_default_video_frames", lambda: None)
    parser = argparse.ArgumentParser()
    mm_processor.add_mm_arguments(parser)
    flags = ["--mm-fetch-timeout-ms", "60000", "--mm-video-fetch-timeout-ms", "120000"]
    env = {"SMG_VLLM_MM_FETCH_TIMEOUT_MS": "60000", "SMG_VLLM_MM_VIDEO_FETCH_TIMEOUT_MS": "120000"}
    settings = mm_processor.MmSettings.from_args(
        parser.parse_args(flags if source == "flag" else [])
    ).resolve(env=env)
    options = rust.smg_media_options(
        _config(is_multimodal_model=True), settings, None, encoder_budget=0
    )
    assert options["fetch_timeout_ms"] == 60000
    assert options["video_fetch_timeout_ms"] == 120000


@pytest.mark.parametrize("source", ["flag", "env"])
def test_smg_media_options_forward_fetch_retry_settings(source, monkeypatch):
    """Pass resolved media fetch retry settings through launcher-to-Rust options."""
    from smg_grpc_servicer.vllm import mm_processor

    monkeypatch.setattr(mm_processor, "vllm_default_video_frames", lambda: None)
    parser = argparse.ArgumentParser()
    mm_processor.add_mm_arguments(parser)
    flags = [
        "--mm-fetch-max-retries",
        "3",
        "--mm-fetch-initial-backoff-ms",
        "100",
        "--mm-fetch-max-backoff-ms",
        "2000",
    ]
    env = {
        "SMG_VLLM_MM_FETCH_MAX_RETRIES": "3",
        "SMG_VLLM_MM_FETCH_INITIAL_BACKOFF_MS": "100",
        "SMG_VLLM_MM_FETCH_MAX_BACKOFF_MS": "2000",
    }
    settings = mm_processor.MmSettings.from_args(
        parser.parse_args(flags if source == "flag" else [])
    ).resolve(env=env)
    options = rust.smg_media_options(
        _config(is_multimodal_model=True), settings, None, encoder_budget=0
    )
    assert options["fetch_max_retries"] == 3
    assert options["fetch_initial_backoff_ms"] == 100
    assert options["fetch_max_backoff_ms"] == 2000


def test_model_info_carries_the_structural_tag_vocabulary_of_an_older_xgrammar(monkeypatch):
    # The Rust servicer advertises the vocabulary of structural-tag nodes the
    # engine's xgrammar takes, read off the installed distribution: `older`
    # below 0.1.33 (the first release with the optional, plus, star and token
    # nodes) under `xgrammar` and under `auto`, which runs xgrammar for a
    # structural tag; nothing for a current one or another backend.
    monkeypatch.setattr(cd, "installed_xgrammar_version", lambda: "0.1.32")
    info = rust.model_info_from_config(_config())
    assert info["structured_outputs_backend"] == "auto"
    assert info["structural_tag_vocabulary"] == "older"
    config = _config()
    config.structured_outputs_config = SimpleNamespace(backend="xgrammar", reasoning_parser="")
    info = rust.model_info_from_config(config)
    assert info["structured_outputs_backend"] == "xgrammar"
    assert info["structural_tag_vocabulary"] == "older"
    config.structured_outputs_config = SimpleNamespace(backend="guidance", reasoning_parser="")
    assert rust.model_info_from_config(config)["structural_tag_vocabulary"] == ""
    monkeypatch.setattr(cd, "installed_xgrammar_version", lambda: "0.2.7")
    assert rust.model_info_from_config(_config())["structural_tag_vocabulary"] == ""


def test_model_info_advertises_the_encoder_cache_connector():
    # Without an encoder-cache connector the four fields are bare (and the
    # Rust servicer refuses a request that names one).
    bare = rust.model_info_from_config(_config())
    assert (
        bare["supports_ec_transfer"],
        bare["ec_connector"],
        bare["ec_role"],
        bare["ec_zmq_addrs"],
    ) == (False, "", "", [])
    # A Mooncake consumer names one ZMQ address per data-parallel rank, as the
    # Python servicer does: ec_port + rank * tensor_parallel_size on ec_ip.
    config = _config()
    config.parallel_config = SimpleNamespace(data_parallel_size=2, tensor_parallel_size=4)
    config.ec_transfer_config = SimpleNamespace(
        ec_connector="ECMooncakeConnector",
        ec_role="ec_consumer",
        is_ec_consumer=True,
        ec_ip="10.0.0.9",
        ec_port=14579,
    )
    info = rust.model_info_from_config(config)
    assert (info["supports_ec_transfer"], info["ec_connector"], info["ec_role"]) == (
        True,
        "ECMooncakeConnector",
        "ec_consumer",
    )
    assert info["ec_zmq_addrs"] == ["tcp://10.0.0.9:14579", "tcp://10.0.0.9:14583"]
    # A producer, or a CPU connector, names no address.
    config.ec_transfer_config = SimpleNamespace(
        ec_connector="ECCPUConnector",
        ec_role="ec_producer",
        is_ec_consumer=False,
        ec_ip="10.0.0.9",
        ec_port=14579,
    )
    info = rust.model_info_from_config(config)
    assert (info["supports_ec_transfer"], info["ec_role"], info["ec_zmq_addrs"]) == (
        True,
        "ec_producer",
        [],
    )


def test_resolve_multinode_dp_returns_none_for_same_host_launches():
    """Single-rank and single-node DP launches stay on the same-host ipc:// wire."""
    for args in (
        argparse.Namespace(model="org/m"),
        argparse.Namespace(model="org/m", data_parallel_size=4),
        argparse.Namespace(model="org/m", data_parallel_size=4, data_parallel_size_local=4),
        argparse.Namespace(
            model="org/m",
            data_parallel_size=1,
            tensor_parallel_size=2,
            nnodes=2,
            node_rank=1,
        ),
        argparse.Namespace(
            model="org/m",
            data_parallel_size=4,
            data_parallel_size_local=4,
            data_parallel_backend="ray",
        ),
        argparse.Namespace(
            model="org/m",
            data_parallel_size=4,
            data_parallel_size_local=4,
            data_parallel_start_rank=0,
            data_parallel_address="127.0.0.1",
            data_parallel_rpc_port=13345,
        ),
    ):
        assert rust.resolve_multinode_dp(args) is None


@pytest.mark.parametrize(
    ("address", "expected_host"),
    [
        ("10.0.0.5", "10.0.0.5"),
        ("leader.vllm.svc", "leader.vllm.svc"),
        ("fd00::5", "fd00::5"),
        ("[fd00::5]", "fd00::5"),
    ],
)
def test_resolve_multinode_dp_resolves_leader_plan_for_ipv4_hostname_and_ipv6(
    address, expected_host
):
    """IPv4, hostnames, and bare/bracketed IPv6 resolve into a normalized plan."""
    args = argparse.Namespace(
        model="org/m",
        data_parallel_size=8,
        data_parallel_size_local=4,
        data_parallel_address=address,
        data_parallel_rpc_port=13345,
        data_parallel_start_rank=0,
    )
    plan = rust.resolve_multinode_dp(args)
    assert plan == rust.MultinodeDpPlan(
        data_parallel_size=8,
        data_parallel_size_local=4,
        data_parallel_address=expected_host,
        data_parallel_rpc_port=13345,
    )
    # Matching env handshake port is accepted; omitted CLI port falls back to env.
    matching = rust.resolve_multinode_dp(args, handshake_port=13345)
    assert matching == plan
    args_without_port = argparse.Namespace(
        model="org/m",
        data_parallel_size=8,
        data_parallel_size_local=4,
        data_parallel_address=address,
        data_parallel_start_rank=0,
    )
    from_env = rust.resolve_multinode_dp(args_without_port, handshake_port=23456)
    assert from_env is not None and from_env.data_parallel_rpc_port == 23456
    # Conflicting env handshake port and CLI --data-parallel-rpc-port fail fast.
    with pytest.raises(
        rust.ServicerConfigError,
        match=rf"{rust.HANDSHAKE_PORT_ENV}=23456 conflicts with --data-parallel-rpc-port 13345",
    ):
        rust.resolve_multinode_dp(args, handshake_port=23456)


@pytest.mark.parametrize(
    ("kwargs", "pattern"),
    [
        ({"data_parallel_hybrid_lb": True}, "data-parallel-hybrid-lb"),
        ({"data_parallel_external_lb": True}, "data-parallel-external-lb"),
        ({"data_parallel_rank": 0}, "data-parallel-rank"),
        ({"data_parallel_rank": 2}, "data-parallel-rank"),
        ({"data_parallel_start_rank": 4}, "leader node"),
        ({"data_parallel_size": 4, "data_parallel_size_local": 0}, "positive integer"),
        ({"data_parallel_size": 4, "data_parallel_size_local": 8}, "cannot exceed"),
        ({"data_parallel_size": 4, "nnodes": 0}, "--nnodes must be a positive integer"),
        ({"data_parallel_size": 4, "nnodes": 3}, "evenly divisible by --nnodes"),
        (
            {"data_parallel_size": 8, "data_parallel_size_local": 4},
            "reachable non-loopback --data-parallel-address",
        ),
        (
            {
                "data_parallel_size": 8,
                "data_parallel_size_local": 4,
                "data_parallel_address": "127.0.0.1",
                "data_parallel_rpc_port": 13345,
            },
            "reachable non-loopback --data-parallel-address",
        ),
        (
            {
                "data_parallel_size": 8,
                "data_parallel_size_local": 4,
                "data_parallel_address": "localhost",
                "data_parallel_rpc_port": 13345,
            },
            "reachable non-loopback --data-parallel-address",
        ),
        (
            {
                "data_parallel_size": 8,
                "data_parallel_size_local": 4,
                "data_parallel_address": "::1",
                "data_parallel_rpc_port": 13345,
            },
            "reachable non-loopback --data-parallel-address",
        ),
        (
            {
                "data_parallel_size": 8,
                "data_parallel_size_local": 4,
                "data_parallel_address": "*",
                "data_parallel_rpc_port": 13345,
            },
            "reachable non-loopback --data-parallel-address",
        ),
        (
            {
                "data_parallel_size": 8,
                "data_parallel_size_local": 4,
                "data_parallel_address": "0.0.0.0",
                "data_parallel_rpc_port": 13345,
            },
            "reachable non-loopback --data-parallel-address",
        ),
        (
            {
                "data_parallel_size": 8,
                "data_parallel_size_local": 4,
                "data_parallel_address": "::",
                "data_parallel_rpc_port": 13345,
            },
            "reachable non-loopback --data-parallel-address",
        ),
        (
            {
                "data_parallel_size": 8,
                "data_parallel_size_local": 4,
                "data_parallel_address": "user@10.0.0.5",
                "data_parallel_rpc_port": 13345,
            },
            "without userinfo",
        ),
        (
            {
                "data_parallel_size": 8,
                "data_parallel_size_local": 4,
                "data_parallel_address": "tcp://10.0.0.5",
                "data_parallel_rpc_port": 13345,
            },
            "no scheme or path",
        ),
        (
            {
                "data_parallel_size": 8,
                "data_parallel_size_local": 4,
                "data_parallel_address": "10.0.0.5:13345",
                "data_parallel_rpc_port": 13345,
            },
            "without a port",
        ),
        (
            {
                "data_parallel_size": 8,
                "data_parallel_size_local": 4,
                "data_parallel_address": "[not-ipv6]",
                "data_parallel_rpc_port": 13345,
            },
            "IPv6 literal",
        ),
        (
            {
                "data_parallel_size": 8,
                "data_parallel_size_local": 4,
                "data_parallel_address": "[fd00::5",
                "data_parallel_rpc_port": 13345,
            },
            "malformed brackets",
        ),
        (
            {
                "data_parallel_size": 8,
                "data_parallel_size_local": 4,
                "data_parallel_address": "10.0.0.5 extra",
                "data_parallel_rpc_port": 13345,
            },
            "no scheme or path",
        ),
        (
            {
                "data_parallel_size": 8,
                "data_parallel_size_local": 4,
                "data_parallel_address": "[::1]",
                "data_parallel_rpc_port": 13345,
            },
            "reachable non-loopback --data-parallel-address",
        ),
        (
            {
                "data_parallel_size": 8,
                "data_parallel_size_local": 4,
                "data_parallel_address": "[::]",
                "data_parallel_rpc_port": 13345,
            },
            "reachable non-loopback --data-parallel-address",
        ),
        (
            {
                "data_parallel_size": 8,
                "data_parallel_size_local": 4,
                "data_parallel_address": "10.0.0.5",
            },
            "--data-parallel-rpc-port",
        ),
        (
            {
                "data_parallel_size": 8,
                "data_parallel_size_local": 4,
                "data_parallel_address": "10.0.0.5",
                "data_parallel_rpc_port": 0,
            },
            "1..65535",
        ),
        (
            {
                "data_parallel_size": 8,
                "data_parallel_size_local": 4,
                "data_parallel_address": "10.0.0.5",
                "data_parallel_rpc_port": -1,
            },
            "1..65535",
        ),
        (
            {
                "data_parallel_size": 8,
                "data_parallel_size_local": 4,
                "data_parallel_address": "10.0.0.5",
                "data_parallel_rpc_port": 70000,
            },
            "1..65535",
        ),
        (
            {
                "data_parallel_size": 8,
                "data_parallel_size_local": 4,
                "data_parallel_address": "10.0.0.5",
                "data_parallel_rpc_port": "abc",
            },
            "1..65535",
        ),
        (
            {
                "data_parallel_size": 8,
                "data_parallel_size_local": 4,
                "data_parallel_address": "10.0.0.5",
                "data_parallel_rpc_port": 50051,
            },
            "must differ from the gRPC and metrics ports",
        ),
        (
            {
                "data_parallel_size": 2,
                "tensor_parallel_size": 2,
                "nnodes": 4,
                "node_rank": 1,
                "data_parallel_address": "10.0.0.5",
                "data_parallel_rpc_port": 13345,
            },
            "--node-rank 0 or unset, got 1",
        ),
        (
            {
                "data_parallel_size": 4,
                "data_parallel_size_local": 2,
                "node_rank": "bad",
                "data_parallel_address": "10.0.0.5",
                "data_parallel_rpc_port": 13345,
            },
            "--node-rank must be 0 or unset",
        ),
        (
            {
                "data_parallel_size": 2,
                "nnodes": 4,
                "data_parallel_address": "10.0.0.5",
                "data_parallel_rpc_port": 13345,
            },
            "total parallel world size.*divisible by --nnodes",
        ),
        (
            {
                "data_parallel_size": 8,
                "data_parallel_size_local": 4,
                "data_parallel_backend": "ray",
                "data_parallel_address": "10.0.0.5",
                "data_parallel_rpc_port": 13345,
            },
            "--data-parallel-backend ray",
        ),
        (
            {
                "data_parallel_size": 8,
                "data_parallel_size_local": 4,
                "data_parallel_backend": " RAY ",
                "data_parallel_address": "10.0.0.5",
                "data_parallel_rpc_port": 13345,
            },
            "--data-parallel-backend ray",
        ),
    ],
)
def test_resolve_multinode_dp_refuses_unsupported_and_invalid_flags(kwargs, pattern):
    """Unsupported LB modes, invalid ranks, unreachable addresses, and bad ports fail fast."""
    args = argparse.Namespace(model="org/m", **kwargs)
    with pytest.raises(rust.ServicerConfigError, match=pattern):
        rust.resolve_multinode_dp(args, excluded_ports=(50051, 29100))


@pytest.mark.parametrize(
    "kv_events_config",
    [
        None,
        "",
        {"enable_kv_cache_events": False, "publisher": "zmq", "endpoint": "tcp://*:5557"},
        {"enable_kv_cache_events": True, "publisher": "null", "endpoint": "tcp://*:5557"},
        {"enable_kv_cache_events": True, "publisher": "zmq", "endpoint": "tcp://*:0"},
        {"enable_kv_cache_events": True, "endpoint": "tcp://*:0"},
        {
            "enable_kv_cache_events": True,
            "publisher": "zmq",
            "endpoint": "tcp://*:0",
            "replay_endpoint": "tcp://*:0",
        },
        json.dumps({"enable_kv_cache_events": True, "publisher": "zmq", "endpoint": "tcp://*:0"}),
        SimpleNamespace(
            enable_kv_cache_events=True,
            publisher="zmq",
            endpoint="tcp://*:0",
            replay_endpoint=None,
        ),
        {
            "enable_kv_cache_events": True,
            "publisher": "zmq",
            "endpoint": "tcp://*:0",
            "replay_endpoint": "tcp://10.0.0.5:6557",
        },
        {
            "enable_kv_cache_events": True,
            "publisher": "zmq",
            "endpoint": "tcp://*:0",
            "replay_endpoint": "tcp://10.0.0.6:13345",
        },
    ],
)
def test_resolve_multinode_dp_accepts_routable_and_ephemeral_kv_events_config(kv_events_config):
    """Multi-node DP accepts `tcp://*:0` (vLLM's bind-and-resolve-IP mode),
    reachable per-node addresses, and disabled/non-ZMQ configs."""
    args = argparse.Namespace(
        model="org/m",
        data_parallel_size=8,
        data_parallel_size_local=4,
        data_parallel_address="10.0.0.5",
        data_parallel_rpc_port=13345,
        kv_events_config=kv_events_config,
    )
    assert rust.resolve_multinode_dp(args) is not None


@pytest.mark.parametrize(
    ("kv_events_config", "pattern"),
    [
        (
            {"enable_kv_cache_events": True},
            r"tcp://\*:0",
        ),
        (
            json.dumps({"enable_kv_cache_events": True}),
            r"tcp://\*:0",
        ),
        (
            json.dumps({"enable_kv_cache_events": True, "endpoint": "tcp://*:5557"}),
            r"wildcard or loopback.*endpoint.*tcp://\*:0",
        ),
        (
            {"enable_kv_cache_events": True, "publisher": "zmq", "endpoint": "tcp://10.0.0.5:5557"},
            r"connects instead of binding.*tcp://\*:0",
        ),
        (
            {
                "enable_kv_cache_events": True,
                "publisher": "zmq",
                "endpoint": "tcp://leader.vllm.svc:5557",
            },
            r"connects instead of binding.*tcp://\*:0",
        ),
        (
            {"enable_kv_cache_events": True, "publisher": "zmq"},
            r"tcp://\*:0",
        ),
        (
            json.dumps({"enable_kv_cache_events": True, "publisher": "zmq"}),
            r"tcp://\*:0",
        ),
        (
            {"enable_kv_cache_events": True, "publisher": "zmq", "endpoint": "tcp://*:5557"},
            r"wildcard or loopback.*endpoint.*tcp://\*:0",
        ),
        (
            {"enable_kv_cache_events": True, "publisher": "zmq", "endpoint": "tcp://0.0.0.0:5557"},
            r"wildcard or loopback.*endpoint",
        ),
        (
            {"enable_kv_cache_events": True, "publisher": "zmq", "endpoint": "tcp://[::]:5557"},
            r"wildcard or loopback.*endpoint",
        ),
        (
            {"enable_kv_cache_events": True, "publisher": "zmq", "endpoint": "tcp://[::]:0"},
            r"wildcard or loopback.*endpoint",
        ),
        (
            {"enable_kv_cache_events": True, "publisher": "zmq", "endpoint": "tcp://:::5557"},
            r"wildcard or loopback.*endpoint",
        ),
        (
            {
                "enable_kv_cache_events": True,
                "publisher": "zmq",
                "endpoint": "tcp://127.0.0.1:5557",
            },
            r"wildcard or loopback.*endpoint",
        ),
        (
            {
                "enable_kv_cache_events": True,
                "publisher": "zmq",
                "endpoint": "tcp://localhost:5557",
            },
            r"wildcard or loopback.*endpoint",
        ),
        (
            {"enable_kv_cache_events": True, "publisher": "zmq", "endpoint": "tcp://[::1]:5557"},
            r"wildcard or loopback.*endpoint",
        ),
        (
            {"enable_kv_cache_events": True, "publisher": "zmq", "endpoint": "ipc:///tmp/kv.sock"},
            r"node-local.*endpoint",
        ),
        (
            {"enable_kv_cache_events": True, "publisher": "zmq", "endpoint": "inproc://kv"},
            r"node-local.*endpoint",
        ),
        (
            {
                "enable_kv_cache_events": True,
                "publisher": "zmq",
                "endpoint": "tcp://*:0",
                "replay_endpoint": "tcp://*:6557",
            },
            r"wildcard or loopback.*replay_endpoint",
        ),
        (
            SimpleNamespace(
                enable_kv_cache_events=True,
                publisher="zmq",
                endpoint="tcp://*:0",
                replay_endpoint="tcp://127.0.0.1:6557",
            ),
            r"wildcard or loopback.*replay_endpoint",
        ),
        (
            {
                "enable_kv_cache_events": True,
                "publisher": "zmq",
                "endpoint": "tcp://*:0",
                "replay_endpoint": "tcp://10.0.0.8:0",
            },
            r"ephemeral port 0.*replay_endpoint.*tcp://\*:0",
        ),
        (
            {
                "enable_kv_cache_events": True,
                "publisher": "zmq",
                "endpoint": "tcp://*:0",
                "replay_endpoint": "tcp://[fd00::5]:0",
            },
            r"ephemeral port 0.*replay_endpoint.*tcp://\*:0",
        ),
        (
            {
                "enable_kv_cache_events": True,
                "publisher": "zmq",
                "endpoint": "tcp://[fd00::5]:0",
            },
            r"ephemeral port 0.*endpoint.*tcp://\*:0",
        ),
        (
            {
                "enable_kv_cache_events": True,
                "publisher": "zmq",
                "endpoint": "tcp://[fd00::5]:5557",
            },
            r"fixed IPv6.*ZMQ_IPV6.*tcp://\*:0",
        ),
        (
            {
                "enable_kv_cache_events": True,
                "publisher": "zmq",
                "endpoint": "tcp://*:0",
                "replay_endpoint": "tcp://[fd00::5]:6557",
            },
            r"fixed IPv6.*ZMQ_IPV6.*tcp://\*:0",
        ),
        (
            {
                "enable_kv_cache_events": True,
                "publisher": "zmq",
                "endpoint": "tcp://*:0",
                "replay_endpoint": "tcp://10.0.0.5:13345",
            },
            r"conflicts with the leader data-parallel handshake.*10\.0\.0\.5:13345",
        ),
        (
            {
                "enable_kv_cache_events": True,
                "publisher": "zmq",
                "endpoint": "tcp://*:0",
                "replay_endpoint": "tcp://10.0.0.5:13342",
            },
            r"ports 13342\.\.13345.*conflicts with the leader data-parallel handshake",
        ),
        (
            {
                "enable_kv_cache_events": True,
                "publisher": "zmq",
                "endpoint": "tcp://*:0",
                "replay_endpoint": "tcp://10.0.0.5:50050",
            },
            r"ports 50050\.\.50053.*conflicts with the leader gRPC/metrics listener",
        ),
        (
            {
                "enable_kv_cache_events": True,
                "publisher": "zmq",
                "endpoint": "tcp://*:0",
                "replay_endpoint": "tcp://10.0.0.5:29098",
            },
            r"ports 29098\.\.29101.*conflicts with the leader gRPC/metrics listener",
        ),
        (
            {
                "enable_kv_cache_events": True,
                "publisher": "zmq",
                "endpoint": "tcp://*:0",
                "replay_endpoint": "tcp://10.0.0.5:65533",
            },
            r"spans ports 65533\.\.65536, exceeding 65535",
        ),
        (
            {
                "enable_kv_cache_events": True,
                "publisher": "zmq",
                "endpoint": " tcp://*:0 ",
            },
            r"endpoint.*leading or trailing whitespace",
        ),
        (
            {
                "enable_kv_cache_events": True,
                "publisher": "zmq",
                "endpoint": "tcp://*:0",
                "replay_endpoint": " tcp://*:0 ",
            },
            r"replay_endpoint.*leading or trailing whitespace",
        ),
        (
            {
                "enable_kv_cache_events": True,
                "publisher": "zmq",
                "endpoint": "udp://10.0.0.5:5557",
            },
            r"requires a tcp://.*endpoint",
        ),
        (
            {
                "enable_kv_cache_events": True,
                "publisher": "zmq",
                "endpoint": "tcp://*:0",
                "replay_endpoint": "tcp://10.0.0.5:bogus",
            },
            r"numeric port 1\.\.65535",
        ),
        (
            {
                "enable_kv_cache_events": True,
                "publisher": "zmq",
                "endpoint": "tcp://*:0",
                "replay_endpoint": "tcp://10.0.0.5",
            },
            r"numeric port 1\.\.65535",
        ),
    ],
)
def test_resolve_multinode_dp_refuses_unroutable_kv_events_config(kv_events_config, pattern):
    """Fixed-port wildcards, loopback, node-local/non-tcp schemes, missing or
    non-numeric ports, whitespace-padded endpoints, colliding/overflowing
    replay port ranges, and omitted endpoints in `--kv-events-config` fail
    fast on multi-node DP (even in `prepare`)."""
    args = argparse.Namespace(
        model="org/m",
        data_parallel_size=8,
        data_parallel_size_local=4,
        data_parallel_address="10.0.0.5",
        data_parallel_rpc_port=13345,
        kv_events_config=kv_events_config,
    )
    with pytest.raises(rust.ServicerConfigError, match=pattern):
        rust.resolve_multinode_dp(args, excluded_ports=(50051, 29100), require_port=False)


def test_resolve_multinode_dp_refuses_hostname_vs_ip_replay_port_overlap():
    """When the leader handshake uses a hostname and replay uses a literal IP
    (or vice versa), overlapping port ranges are refused conservatively without
    DNS lookups."""
    args = argparse.Namespace(
        model="org/m",
        data_parallel_size=4,
        data_parallel_size_local=2,
        data_parallel_address="leader.vllm.svc",
        data_parallel_rpc_port=13345,
        kv_events_config={
            "enable_kv_cache_events": True,
            "publisher": "zmq",
            "endpoint": "tcp://*:0",
            "replay_endpoint": "tcp://10.0.0.5:13344",
        },
    )
    with pytest.raises(
        rust.ServicerConfigError,
        match=r"ports 13344\.\.13345.*conflicts with the leader data-parallel handshake",
    ):
        rust.resolve_multinode_dp(args, require_port=False)


def test_resolve_multinode_dp_rejects_invalid_rpc_port_even_before_env_or_require_port():
    """An invalid CLI `--data-parallel-rpc-port` is rejected even when optional or overridden."""
    for bad_port in (0, -1, 70000, "abc"):
        args = argparse.Namespace(
            model="org/m",
            data_parallel_size=8,
            data_parallel_size_local=4,
            data_parallel_address="10.0.0.5",
            data_parallel_rpc_port=bad_port,
        )
        with pytest.raises(rust.ServicerConfigError, match="1..65535"):
            rust.resolve_multinode_dp(args, require_port=False)
        with pytest.raises(rust.ServicerConfigError, match="1..65535"):
            rust.resolve_multinode_dp(args, handshake_port=13345)


def test_headless_namespace_preserves_multinode_dp_plan(monkeypatch):
    """Multi-node DP preserves local rank count, address, port, and start rank 0."""
    _stub_frontend_args(monkeypatch)
    args = argparse.Namespace(
        model="org/m",
        host="0.0.0.0",
        port=50051,
        data_parallel_size=8,
        data_parallel_size_local=4,
        data_parallel_address="10.0.0.5",
        data_parallel_rpc_port=13345,
    )
    plan = rust.resolve_multinode_dp(args)
    assert plan is not None
    ns = rust.headless_namespace(
        args, handshake_port=13345, data_parallel_size=8, multinode_dp=plan
    )
    assert ns.data_parallel_size == 8
    assert ns.data_parallel_size_local == 4
    assert ns.data_parallel_address == "10.0.0.5"
    assert ns.data_parallel_rpc_port == 13345
    assert ns.data_parallel_start_rank == 0
    assert ns.data_parallel_hybrid_lb is False and ns.data_parallel_external_lb is False


def test_the_kv_events_warning_under_tls_sends_no_data_parallel_launch_to_a_path(caplog):
    """Under the servicer's TLS the default publisher stays off, and the warning
    names what turns one on. One engine is told of an ``ipc://`` path. Several
    data-parallel engines are not: the path reaches the first alone, vLLM's
    publisher only connects to a ``tcp://`` address of one host, and the Rust
    server would refuse the launch that followed either."""
    under_tls = {"SMG_SERVICER_TLS_CA_CERT_PATHS": "/tls/roots.pem"}
    for size, said in (
        (1, "pass --kv-events-config with an endpoint on this host (ipc://<path>)"),
        (2, "no endpoint on this host serves the engine's 2 data-parallel ranks under TLS"),
    ):
        caplog.clear()
        args = argparse.Namespace(model="org/m", data_parallel_size=size)
        with caplog.at_level("WARNING", logger=rust_lifecycle.logger.name):
            assert rust.default_kv_events_config(args, environ=under_tls) is None
        assert said in caplog.text, caplog.text
        assert ("ipc://<path>" in caplog.text) == (size == 1)


def test_default_kv_events_config_skips_auto_publisher_for_multinode_dp_but_keeps_explicit(
    monkeypatch,
):
    """The Rust launcher skips automatic KV events on multi-node DP while
    preserving explicit config; the legacy Python servicer call keeps its
    default port-probing behavior."""
    monkeypatch.delenv(rust.KV_EVENTS_ENV, raising=False)
    multi = argparse.Namespace(
        model="org/m",
        data_parallel_size=8,
        data_parallel_size_local=4,
        kv_events_config=None,
    )
    assert rust.VllmLauncher().kv_events_default(multi) is None
    assert multi.kv_events_config is None
    assert rust.default_kv_events_config(multi, environ={}, skip_multinode=True) is None
    assert multi.kv_events_config is None

    # Default (Python servicer) path keeps probing when skip_multinode=False.
    python_multi = argparse.Namespace(
        model="org/m",
        data_parallel_size=8,
        data_parallel_size_local=4,
        kv_events_config=None,
    )
    assert rust.default_kv_events_config(python_multi, environ={}) is not None
    assert python_multi.kv_events_config is not None

    explicit = {
        "enable_kv_cache_events": True,
        "publisher": "zmq",
        "endpoint": "tcp://*:0",
    }
    multi_explicit = argparse.Namespace(
        model="org/m",
        data_parallel_size=8,
        data_parallel_size_local=4,
        kv_events_config=explicit,
    )
    assert rust.VllmLauncher().kv_events_default(multi_explicit) is None
    assert multi_explicit.kv_events_config is explicit


def test_serve_rust_wires_tcp_transport_and_local_engine_count_for_multinode_dp(
    monkeypatch, tmp_path
):
    """Multi-node MoE DP end to end on the leader: the Rust server binds
    `tcp://<dp_address>:<rpc_port>` waiting for all global DP ranks, forwards
    the leader's rendezvous `parallel_config`, and reuses one headless config
    so `CoreEngineProcManager` spawns only the leader's local ranks."""
    parallel = _parallel(
        data_parallel_size=4,
        data_parallel_size_local=2,
        data_parallel_rank=0,
        data_parallel_master_ip="10.0.0.5",
        data_parallel_master_port=31005,
        _data_parallel_master_port_list=[31001, 31002, 31003, 31004],
        _coord_store_port=0,
        data_parallel_rpc_port=13345,
    )
    recorded = _stub_engine_core_launch(monkeypatch, parallel)
    _stub_engine_exceptions(monkeypatch)
    _install_fake_servicer(monkeypatch, FakeServer)
    monkeypatch.setattr(rust, "resolve_tokenizer_dir", lambda *a, **k: str(tmp_path))
    base_facts = rust.model_info_from_config(_config())
    # Ensure model_info_from_config reports the global data_parallel_size=4.
    monkeypatch.setattr(
        rust,
        "model_info_from_config",
        lambda *_a, **_k: {
            **base_facts,
            "data_parallel_size": 4,
            "kv_events_endpoint": "",
        },
    )
    supervised: dict = {}

    async def fake_supervise(server, engine, *, drain_secs, **_kwargs):
        supervised["server"], supervised["engine"] = server, engine
        return 0

    monkeypatch.setattr(rust_lifecycle, "supervise", fake_supervise)
    args = argparse.Namespace(
        model_tag="org/m",
        model="org/m",
        grpc=True,
        host="0.0.0.0",
        port=50051,
        data_parallel_size=4,
        data_parallel_size_local=2,
        data_parallel_address="10.0.0.5",
        data_parallel_rpc_port=13345,
        data_parallel_start_rank=0,
        kv_events_config=None,
    )
    assert asyncio.run(rust.serve_rust(args)) == 0

    server_kwargs = supervised["server"].kwargs
    assert server_kwargs["ipc_base_url"] == "tcp://10.0.0.5:13345"
    assert server_kwargs["handshake_address"] == "tcp://10.0.0.5:13345"
    assert server_kwargs["engine_count"] == 4
    (manager,) = _FakeManager.instances
    assert server_kwargs["parallel_config"] == {
        "data_parallel_master_ip": "10.0.0.5",
        "data_parallel_master_port": 31005,
        "_data_parallel_master_port_list": [31001, 31002, 31003, 31004],
        "_coord_store_port": 0,
        "data_parallel_size": 4,
    }
    assert manager.kwargs["vllm_config"] is recorded["headless_config"]
    assert sum(headless for _, _, headless in recorded["configs"]) == 1
    assert manager.kwargs["local_engine_count"] == 2
    assert manager.kwargs["start_index"] == 0
    assert manager.kwargs["handshake_address"] == "tcp://10.0.0.5:13345"


def test_dp_rendezvous_config_handles_missing_optional_fields_and_copies_port_list():
    """Older vLLM releases may omit `_data_parallel_master_port_list` or
    `_coord_store_port` (or leave them `None`); required fields are still
    extracted, absent optional fields are omitted, and port lists are copied so
    subsequent pops on the live config cannot mutate the snapshot."""
    older = SimpleNamespace(
        parallel_config=SimpleNamespace(
            data_parallel_master_ip="10.0.0.5",
            data_parallel_master_port=31005,
            data_parallel_size=4,
        )
    )
    assert rust._dp_rendezvous_config(older) == {
        "data_parallel_master_ip": "10.0.0.5",
        "data_parallel_master_port": 31005,
        "data_parallel_size": 4,
    }

    ports = [31001, 31002]
    newer = SimpleNamespace(
        parallel_config=SimpleNamespace(
            data_parallel_master_ip="10.0.0.5",
            data_parallel_master_port=31005,
            _data_parallel_master_port_list=ports,
            _coord_store_port=None,
            data_parallel_size=4,
        )
    )
    snapshot = rust._dp_rendezvous_config(newer)
    ports.pop(0)
    assert snapshot == {
        "data_parallel_master_ip": "10.0.0.5",
        "data_parallel_master_port": 31005,
        "_data_parallel_master_port_list": [31001, 31002],
        "data_parallel_size": 4,
    }


def test_serve_rust_omits_parallel_config_for_multinode_dense_dp(monkeypatch, tmp_path):
    """Dense multi-node DP ranks call `reconfigure_for_independent_dp_rank()`
    before handshake; the leader must omit `parallel_config` from INIT so
    ranks keep independent `dp_size=1, dp_rank=0` instead of deadlocking."""
    parallel = _parallel(
        data_parallel_size=4,
        data_parallel_size_local=2,
        data_parallel_rank=0,
        data_parallel_master_ip="10.0.0.5",
        data_parallel_master_port=31005,
        _data_parallel_master_port_list=[31001, 31002, 31003, 31004],
        _coord_store_port=0,
        data_parallel_rpc_port=13345,
    )
    _stub_engine_core_launch(monkeypatch, parallel, is_moe=False)
    _stub_engine_exceptions(monkeypatch)
    _install_fake_servicer(monkeypatch, FakeServer)
    monkeypatch.setattr(rust, "resolve_tokenizer_dir", lambda *a, **k: str(tmp_path))
    base_facts = rust.model_info_from_config(_config())
    monkeypatch.setattr(
        rust,
        "model_info_from_config",
        lambda *_a, **_k: {
            **base_facts,
            "data_parallel_size": 4,
            "kv_events_endpoint": "",
        },
    )
    supervised: dict = {}

    async def fake_supervise(server, engine, *, drain_secs, **_kwargs):
        supervised["server"], supervised["engine"] = server, engine
        return 0

    monkeypatch.setattr(rust_lifecycle, "supervise", fake_supervise)
    args = argparse.Namespace(
        model_tag="org/m",
        model="org/m",
        grpc=True,
        host="0.0.0.0",
        port=50051,
        data_parallel_size=4,
        data_parallel_size_local=2,
        data_parallel_address="10.0.0.5",
        data_parallel_rpc_port=13345,
        data_parallel_start_rank=0,
        kv_events_config=None,
    )
    assert asyncio.run(rust.serve_rust(args)) == 0

    server_kwargs = supervised["server"].kwargs
    assert server_kwargs["ipc_base_url"] == "tcp://10.0.0.5:13345"
    assert server_kwargs["engine_count"] == 4
    assert "parallel_config" not in server_kwargs


def test_needs_dp_rendezvous_matches_vllm_coordinated_dp_gate():
    """Rendezvous is sent only when `dp_size > 1` and the model is MoE."""
    assert (
        rust._needs_dp_rendezvous(
            SimpleNamespace(
                model_config=SimpleNamespace(is_moe=True),
                parallel_config=SimpleNamespace(data_parallel_size=2),
            )
        )
        is True
    )
    assert (
        rust._needs_dp_rendezvous(
            SimpleNamespace(
                model_config=SimpleNamespace(is_moe=False),
                parallel_config=SimpleNamespace(data_parallel_size=2),
            )
        )
        is False
    )
    assert (
        rust._needs_dp_rendezvous(
            SimpleNamespace(
                model_config=SimpleNamespace(is_moe=True),
                parallel_config=SimpleNamespace(data_parallel_size=1),
            )
        )
        is False
    )
    assert (
        rust._needs_dp_rendezvous(
            SimpleNamespace(
                model_config=SimpleNamespace(get_num_experts=lambda: 64),
                parallel_config=SimpleNamespace(data_parallel_size=4),
            )
        )
        is True
    )
    assert (
        rust._needs_dp_rendezvous(
            SimpleNamespace(
                model_config=SimpleNamespace(get_num_experts=lambda: 0),
                parallel_config=SimpleNamespace(data_parallel_size=4),
            )
        )
        is False
    )
    assert (
        rust._needs_dp_rendezvous(
            SimpleNamespace(parallel_config=SimpleNamespace(data_parallel_size=4))
        )
        is False
    )


def test_vllm_launcher_facts_normalizes_bracketed_ipv6_dp_address(monkeypatch):
    """Bracketed IPv6 `--data-parallel-address` is unbracketed before
    `AsyncEngineArgs.from_cli_args` without mutating the caller's namespace."""
    seen: list[argparse.Namespace] = []

    class EngineArgs:
        disable_log_stats = False

        def __init__(self, args):
            seen.append(args)

        def create_engine_config(self, usage_context):
            return _config()

    _install(
        monkeypatch,
        "vllm.engine.arg_utils",
        AsyncEngineArgs=SimpleNamespace(from_cli_args=lambda args: EngineArgs(args)),
    )
    _install(monkeypatch, "vllm.usage.usage_lib", UsageContext=SimpleNamespace(OPENAI_API_SERVER=1))
    args = argparse.Namespace(
        model="org/m",
        data_parallel_size=4,
        data_parallel_size_local=2,
        data_parallel_address="[fd00::5]",
        data_parallel_rpc_port=13345,
    )
    launcher = rust.VllmLauncher()
    launcher.facts(args)
    assert len(seen) == 1
    assert seen[0].data_parallel_address == "fd00::5"
    assert args.data_parallel_address == "[fd00::5]"


@pytest.mark.parametrize(
    "ec_transfer_config",
    [
        {"ec_connector": "ECMooncakeConnector", "ec_role": "ec_consumer"},
        {"ec_connector": "ECMooncakeConnector", "ec_role": "ec_both"},
        json.dumps({"ec_connector": "ECMooncakeConnector", "ec_role": "ec_consumer"}),
        SimpleNamespace(
            ec_connector="ECMooncakeConnector", ec_role="ec_consumer", is_ec_consumer=True
        ),
    ],
)
def test_resolve_multinode_dp_refuses_ec_mooncake_consumer(ec_transfer_config):
    """Multi-node DP fails fast on ECMooncakeConnector consumers whose remote
    rank endpoints cannot be derived from the leader's ec_ip."""
    args = argparse.Namespace(
        model="org/m",
        data_parallel_size=8,
        data_parallel_size_local=4,
        data_parallel_address="10.0.0.5",
        data_parallel_rpc_port=13345,
        ec_transfer_config=ec_transfer_config,
    )
    with pytest.raises(rust.ServicerConfigError, match="ECMooncakeConnector"):
        rust.resolve_multinode_dp(args, require_port=False)


@pytest.mark.parametrize(
    "ec_transfer_config",
    [
        None,
        "",
        {"ec_connector": "ECMooncakeConnector", "ec_role": "ec_producer"},
        {"ec_connector": "ECCPUConnector", "ec_role": "ec_consumer"},
        SimpleNamespace(
            ec_connector="ECMooncakeConnector", ec_role="ec_producer", is_ec_consumer=False
        ),
    ],
)
def test_resolve_multinode_dp_allows_non_mooncake_consumer_ec_configs(ec_transfer_config):
    """Producers and non-Mooncake EC connectors remain allowed on multi-node DP."""
    args = argparse.Namespace(
        model="org/m",
        data_parallel_size=8,
        data_parallel_size_local=4,
        data_parallel_address="10.0.0.5",
        data_parallel_rpc_port=13345,
        ec_transfer_config=ec_transfer_config,
    )
    assert rust.resolve_multinode_dp(args) is not None


def test_resolve_multinode_dp_derives_local_size_from_nnodes():
    """When `--data-parallel-size-local` is omitted and `--nnodes > 1`,
    multi-node DP derives `dp_local` from `nnodes` (and leaves `dp_size=1`
    multi-node TP/PP on the same-host wire)."""
    dp4_2nodes = argparse.Namespace(
        model="org/m",
        data_parallel_size=4,
        nnodes=2,
        data_parallel_address="10.0.0.5",
        data_parallel_rpc_port=13345,
        kv_events_config=None,
    )
    assert rust._is_multinode_dp_args(dp4_2nodes) is True
    assert rust.default_kv_events_config(dp4_2nodes, environ={}, skip_multinode=True) is None
    assert rust.resolve_multinode_dp(dp4_2nodes) == rust.MultinodeDpPlan(
        data_parallel_size=4,
        data_parallel_size_local=2,
        data_parallel_address="10.0.0.5",
        data_parallel_rpc_port=13345,
    )

    dp2_4nodes = argparse.Namespace(
        model="org/m",
        data_parallel_size=2,
        tensor_parallel_size=2,
        nnodes=4,
        node_rank=0,
        data_parallel_address="10.0.0.5",
        data_parallel_rpc_port=13345,
    )
    assert rust.resolve_multinode_dp(dp2_4nodes) == rust.MultinodeDpPlan(
        data_parallel_size=2,
        data_parallel_size_local=1,
        data_parallel_address="10.0.0.5",
        data_parallel_rpc_port=13345,
    )

    # Single DP rank spanning 2 nodes (multi-node TP/PP, not multi-node DP).
    dp1_2nodes = argparse.Namespace(model="org/m", data_parallel_size=1, nnodes=2)
    assert rust._is_multinode_dp_args(dp1_2nodes) is False
    assert rust.resolve_multinode_dp(dp1_2nodes) is None


def test_vllm_launcher_engine_endpoints_refuses_vllm_config_ec_mooncake_consumer():
    """Even when `args.ec_transfer_config` is absent, a resolved
    `vllm_config.ec_transfer_config` with an ECMooncakeConnector consumer is
    rejected before launching multi-node DP."""
    launcher = rust.VllmLauncher()
    launcher.vllm_config = SimpleNamespace(
        ec_transfer_config=SimpleNamespace(
            ec_connector="ECMooncakeConnector", ec_role="ec_consumer", is_ec_consumer=True
        )
    )
    args = argparse.Namespace(
        model="org/m",
        port=50051,
        data_parallel_size=4,
        data_parallel_size_local=2,
        data_parallel_address="10.0.0.5",
        data_parallel_rpc_port=13345,
    )
    knobs = SimpleNamespace(handshake_port=None)
    with pytest.raises(rust.ServicerConfigError, match="ECMooncakeConnector"):
        launcher.engine_endpoints(
            args, knobs, {"data_parallel_size": 4}, listener_ports=(50051, None)
        )


def test_a_multinode_dp_leader_is_refused_under_the_servicers_tls(monkeypatch):
    """The engine cores of the other nodes dial the leader over plain TCP,
    across hosts, which the listener's TLS does not cover. The Rust servicer
    would refuse the address by its own name for it, ``ipc_base_url``. The
    launcher refuses first, before it builds the headless config, and names
    the flag the operator set."""
    for name in rust_lifecycle.TLS_ENVS:
        monkeypatch.delenv(name, raising=False)
    plan = rust.MultinodeDpPlan(
        data_parallel_size=4,
        data_parallel_size_local=2,
        data_parallel_address="fd00::5",
        data_parallel_rpc_port=13345,
    )
    # With no TLS asked for, the plan stands as it did.
    rust.refuse_multinode_dp_under_tls(plan)
    rust.refuse_multinode_dp_under_tls(plan, environ={})
    with pytest.raises(rust.ServicerConfigError) as refused:
        rust.refuse_multinode_dp_under_tls(
            plan, environ={rust_lifecycle.TLS_KEY_PATH_ENV: "/etc/smg/tls/key.pem"}
        )
    assert str(refused.value).startswith(
        f"{rust_lifecycle.TLS_KEY_PATH_ENV} is set, and multi-node data parallelism joins its "
        "nodes at tcp://[fd00::5]:13345 (--data-parallel-address) in plain text"
    )

    monkeypatch.setenv(rust_lifecycle.TLS_CERT_PATH_ENV, "/etc/smg/tls/chain.pem")
    launcher = rust.VllmLauncher()
    launcher.vllm_config = SimpleNamespace(ec_transfer_config=None)
    args = argparse.Namespace(
        model="org/m",
        port=50051,
        data_parallel_size=4,
        data_parallel_size_local=2,
        data_parallel_address="10.0.0.5",
        data_parallel_rpc_port=13345,
    )
    with pytest.raises(rust.ServicerConfigError) as refused:
        launcher.engine_endpoints(
            args,
            SimpleNamespace(handshake_port=None),
            {"data_parallel_size": 4},
            listener_ports=(50051, None),
        )
    message = str(refused.value)
    assert rust_lifecycle.TLS_CERT_PATH_ENV in message
    assert "tcp://10.0.0.5:13345 (--data-parallel-address) in plain text" in message
    assert "ipc_base_url" not in message


def test_the_launchers_kv_events_default_hands_its_exclusions_to_the_draw(monkeypatch):
    """``serve`` names the ports it is about to bind (the metrics port among
    them, which ``target.port`` does not cover): the launcher passes them on
    to the publishers' draw."""
    asked: list = []

    def endpoint_pair(ranks=1, exclude=()):
        asked.append(set(exclude))
        return "tcp://*:20000", "tcp://*:20100"

    monkeypatch.delenv(rust.KV_EVENTS_ENV, raising=False)
    monkeypatch.setattr(rust_lifecycle, "_free_kv_events_endpoint_pair", endpoint_pair)
    args = argparse.Namespace(model="org/m", port=50051)
    assert rust.VllmLauncher().kv_events_default(args, exclude=(29100,)) is not None
    assert len(asked) == 1 and {50051, 29100} <= asked[0]


@pytest.mark.parametrize(
    ("overrides", "ports"),
    [
        ({}, ()),
        ({"data_parallel_size": 1}, ()),
        ({"data_parallel_size": 2}, (rust.DEFAULT_DATA_PARALLEL_RPC_PORT,)),
        ({"data_parallel_size": 2, "data_parallel_rpc_port": 20000}, (20000,)),
        ({"enable_elastic_ep": True}, (rust.DEFAULT_DATA_PARALLEL_RPC_PORT,)),
    ],
    ids=["no-dp", "dp-1", "dp-default-port", "dp-named-port", "elastic-ep"],
)
def test_the_engine_handshake_port_is_named_under_data_parallelism(overrides, ports):
    """vLLM's frontend binds its engine handshake on the data-parallel RPC
    port over TCP when an engine is off this host or the group is elastic,
    after the publishers' ports were drawn; without data parallelism the
    handshake is IPC and nothing is named."""
    args = argparse.Namespace(model="org/m", port=50051, **overrides)
    assert rust.engine_handshake_ports(args) == ports


def test_the_switch_draws_the_publishers_clear_of_the_engine_handshake(monkeypatch):
    """Under the Python servicer the switch hands the TCP engine handshake's
    port to the publishers' draw, beside the gRPC port the rule keeps clear."""
    from smg_grpc_servicer.vllm import launcher_switch

    asked: list = []

    def endpoint_pair(ranks=1, exclude=()):
        asked.append(set(exclude))
        return "tcp://*:20000", "tcp://*:20100"

    monkeypatch.setenv(rust.SERVICER_IMPL_ENV, "python")
    monkeypatch.delenv(rust.KV_EVENTS_ENV, raising=False)
    monkeypatch.setattr(rust_lifecycle, "_free_kv_events_endpoint_pair", endpoint_pair)
    monkeypatch.setattr(rust, "require_python_media_mode", lambda args: None)
    served = []

    async def serve_grpc(args):
        served.append(args)

    switched = launcher_switch.with_servicer_switch(serve_grpc)
    asyncio.run(
        switched(
            argparse.Namespace(
                servicer_impl=None,
                model="org/m",
                port=50051,
                kv_events_config=None,
                data_parallel_size=2,
                data_parallel_rpc_port=29550,
            )
        )
    )
    assert len(served) == 1
    assert len(asked) == 1 and {50051, 29550} <= asked[0]
