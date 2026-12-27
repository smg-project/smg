"""Unit tests for preserving operator SGLANG_VLM_CACHE_SIZE_MB across ServerArgs init."""

from __future__ import annotations

import logging
import os
import sys
import types
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from smg_grpc_servicer.sglang import epd_encoder, epd_launcher, epd_plugin


def test_register_hooks_server_args_init_targets_when_managed_epd_enabled(monkeypatch):
    """Launcher and encoder registration wrap available ServerArgs init/resolve hooks."""
    registered = []
    monkeypatch.setitem(
        sys.modules,
        "sglang.srt.plugins.hook_registry",
        SimpleNamespace(
            HookRegistry=SimpleNamespace(register=lambda *a: registered.append(a)),
            HookType=SimpleNamespace(AROUND="around", AFTER="after"),
        ),
    )
    monkeypatch.delenv(epd_plugin.ROLE_ENV, raising=False)
    monkeypatch.setattr(epd_plugin, "_registered_role", None)

    monkeypatch.delenv(epd_plugin.ENABLE_ENV, raising=False)
    epd_plugin.register()
    assert not registered

    monkeypatch.setenv(epd_plugin.ENABLE_ENV, "0")
    epd_plugin.register()
    assert not registered

    # Without sglang.srt.server_args loaded, fallback registers both __post_init__ and resolve_once.
    monkeypatch.setitem(sys.modules, "sglang.srt.server_args", None)
    monkeypatch.setenv(epd_plugin.ENABLE_ENV, "1")
    epd_plugin.register()
    assert (
        "sglang.srt.server_args.ServerArgs.__post_init__",
        epd_plugin.preserve_encoder_vlm_cache_env,
        "around",
    ) in registered
    assert (
        "sglang.srt.server_args.ServerArgs.resolve_once",
        epd_plugin.preserve_encoder_vlm_cache_env,
        "around",
    ) in registered
    assert any(
        hook is epd_plugin.native_launch and kind == "around" for _, hook, kind in registered
    )

    # Legacy ServerArgs with only __post_init__ registers only __post_init__.
    registered.clear()

    class _LegacyServerArgs:
        def __post_init__(self):
            pass

    monkeypatch.setitem(
        sys.modules,
        "sglang.srt.server_args",
        SimpleNamespace(ServerArgs=_LegacyServerArgs),
    )
    epd_plugin.register()
    assert (
        "sglang.srt.server_args.ServerArgs.__post_init__",
        epd_plugin.preserve_encoder_vlm_cache_env,
        "around",
    ) in registered
    assert all("resolve_once" not in target for target, _, _ in registered)

    # Modern ServerArgs (v0.5.23+/v1.0.1) with resolve_once registers both on launcher & encoder.
    registered.clear()

    class _ModernServerArgs:
        def __post_init__(self):
            pass

        def resolve_once(self):
            pass

    monkeypatch.setitem(
        sys.modules,
        "sglang.srt.server_args",
        SimpleNamespace(ServerArgs=_ModernServerArgs),
    )
    monkeypatch.setenv(epd_plugin.ROLE_ENV, "encoder")
    epd_plugin.register()
    assert (
        "sglang.srt.server_args.ServerArgs.resolve_once",
        epd_plugin.preserve_encoder_vlm_cache_env,
        "around",
    ) in registered


def test_preserve_encoder_vlm_cache_env_ignores_sglang_hopper_override_on_encoder(monkeypatch):
    """SGLang's Hopper Qwen3-VL override must not disable managed encoder item cache."""
    monkeypatch.setenv(epd_plugin.ENABLE_ENV, "1")
    monkeypatch.delenv(epd_encoder.ITEM_CACHE_MB_ENV, raising=False)
    monkeypatch.delenv(epd_plugin.SGLANG_VLM_CACHE_MB_ENV, raising=False)
    monkeypatch.setattr(epd_launcher, "available_memory_bytes", lambda: 256 * 1024**3)

    def simulate_hopper_override(_server_args):
        if epd_plugin.SGLANG_VLM_CACHE_MB_ENV not in os.environ:
            monkeypatch.setenv(epd_plugin.SGLANG_VLM_CACHE_MB_ENV, "0")
        return "ok"

    encoder_args = SimpleNamespace(encoder_only=True, rl_on_policy_target=None)
    result = epd_plugin.preserve_encoder_vlm_cache_env(simulate_hopper_override, encoder_args)
    assert result == "ok"
    assert epd_plugin.SGLANG_VLM_CACHE_MB_ENV not in os.environ
    assert epd_encoder._item_cache_budget_bytes() == 16384 * 1024 * 1024

    # Restoration also runs if ServerArgs.__post_init__ raises after mutating the env.
    monkeypatch.delenv(epd_plugin.SGLANG_VLM_CACHE_MB_ENV, raising=False)

    def mutate_then_fail(_server_args):
        monkeypatch.setenv(epd_plugin.SGLANG_VLM_CACHE_MB_ENV, "0")
        raise ValueError("invalid arg")

    with pytest.raises(ValueError, match="invalid arg"):
        epd_plugin.preserve_encoder_vlm_cache_env(mutate_then_fail, encoder_args)
    assert epd_plugin.SGLANG_VLM_CACHE_MB_ENV not in os.environ


def test_preserve_encoder_vlm_cache_env_honors_explicit_operator_and_rl_settings(monkeypatch):
    """Explicit operator settings and SGLang's rl_on_policy_target guard are preserved."""
    monkeypatch.setenv(epd_plugin.ENABLE_ENV, "1")
    monkeypatch.delenv(epd_encoder.ITEM_CACHE_MB_ENV, raising=False)
    monkeypatch.setattr(epd_launcher, "available_memory_bytes", lambda: 256 * 1024**3)
    encoder_args = SimpleNamespace(encoder_only=True, rl_on_policy_target=None)

    def hopper_default_if_unset(_server_args):
        if epd_plugin.SGLANG_VLM_CACHE_MB_ENV not in os.environ:
            monkeypatch.setenv(epd_plugin.SGLANG_VLM_CACHE_MB_ENV, "0")

    def rl_deterministic_disable(_server_args):
        monkeypatch.setenv(epd_plugin.SGLANG_VLM_CACHE_MB_ENV, "0")

    # Explicit operator SGLANG_VLM_CACHE_SIZE_MB="0" stays disabled.
    monkeypatch.setenv(epd_plugin.SGLANG_VLM_CACHE_MB_ENV, "0")
    epd_plugin.preserve_encoder_vlm_cache_env(hopper_default_if_unset, encoder_args)
    assert os.environ.get(epd_plugin.SGLANG_VLM_CACHE_MB_ENV) == "0"
    assert epd_encoder._item_cache_budget_bytes() == 0

    # Explicit operator SGLANG_VLM_CACHE_SIZE_MB="256" is kept when Hopper override checks is_set().
    monkeypatch.setenv(epd_plugin.SGLANG_VLM_CACHE_MB_ENV, "256")
    epd_plugin.preserve_encoder_vlm_cache_env(hopper_default_if_unset, encoder_args)
    assert os.environ.get(epd_plugin.SGLANG_VLM_CACHE_MB_ENV) == "256"
    assert epd_encoder._item_cache_budget_bytes() == 256 * 1024 * 1024

    # SGLang's rl_on_policy_target determinism guard unconditionally sets "0" and must stick.
    rl_encoder_args = SimpleNamespace(encoder_only=True, rl_on_policy_target="sglang")
    monkeypatch.delenv(epd_plugin.SGLANG_VLM_CACHE_MB_ENV, raising=False)
    epd_plugin.preserve_encoder_vlm_cache_env(rl_deterministic_disable, rl_encoder_args)
    assert os.environ.get(epd_plugin.SGLANG_VLM_CACHE_MB_ENV) == "0"
    assert epd_encoder._item_cache_budget_bytes() == 0

    monkeypatch.setenv(epd_plugin.SGLANG_VLM_CACHE_MB_ENV, "256")
    epd_plugin.preserve_encoder_vlm_cache_env(rl_deterministic_disable, rl_encoder_args)
    assert os.environ.get(epd_plugin.SGLANG_VLM_CACHE_MB_ENV) == "0"
    assert epd_encoder._item_cache_budget_bytes() == 0

    # prepare_server_args_preserving_cache_env also honors rl_on_policy_target.
    def prepare_rl_args(_argv):
        monkeypatch.setenv(epd_plugin.SGLANG_VLM_CACHE_MB_ENV, "0")
        return rl_encoder_args

    monkeypatch.delenv(epd_plugin.SGLANG_VLM_CACHE_MB_ENV, raising=False)
    epd_plugin.prepare_server_args_preserving_cache_env(
        prepare_rl_args,
        ["--model-path", "Qwen/Qwen3-VL-30B-A3B-Instruct", "--encoder-only"],
    )
    assert os.environ.get(epd_plugin.SGLANG_VLM_CACHE_MB_ENV) == "0"
    assert epd_encoder._item_cache_budget_bytes() == 0

    # Explicit SMG_SGLANG_ENCODER_ITEM_CACHE_MB always takes top precedence.
    monkeypatch.delenv(epd_plugin.SGLANG_VLM_CACHE_MB_ENV, raising=False)
    monkeypatch.setenv(epd_encoder.ITEM_CACHE_MB_ENV, "0")
    epd_plugin.preserve_encoder_vlm_cache_env(hopper_default_if_unset, encoder_args)
    assert epd_plugin.SGLANG_VLM_CACHE_MB_ENV not in os.environ
    assert epd_encoder._item_cache_budget_bytes() == 0

    monkeypatch.setenv(epd_encoder.ITEM_CACHE_MB_ENV, "512")
    monkeypatch.setenv(epd_plugin.SGLANG_VLM_CACHE_MB_ENV, "0")
    epd_plugin.preserve_encoder_vlm_cache_env(lambda _a: None, encoder_args)
    assert epd_encoder._item_cache_budget_bytes() == 512 * 1024 * 1024


def test_preserve_encoder_vlm_cache_env_leaves_prefill_decode_and_legacy_untouched(monkeypatch):
    """Non-encoder roles and non-EPD launches keep SGLang's ServerArgs env mutation intact."""

    def set_zero(_server_args):
        monkeypatch.setenv(epd_plugin.SGLANG_VLM_CACHE_MB_ENV, "0")

    # Managed prefill/decode (encoder_only=False) must keep SGLang's override.
    monkeypatch.setenv(epd_plugin.ENABLE_ENV, "1")
    monkeypatch.delenv(epd_plugin.SGLANG_VLM_CACHE_MB_ENV, raising=False)
    epd_plugin.preserve_encoder_vlm_cache_env(set_zero, SimpleNamespace(encoder_only=False))
    assert os.environ.get(epd_plugin.SGLANG_VLM_CACHE_MB_ENV) == "0"

    # Legacy or invalid SMG_SGLANG_EPD must not restore the override.
    monkeypatch.delenv(epd_plugin.ROLE_ENV, raising=False)
    for raw_enable in (None, "0", "2"):
        if raw_enable is None:
            monkeypatch.delenv(epd_plugin.ENABLE_ENV, raising=False)
        else:
            monkeypatch.setenv(epd_plugin.ENABLE_ENV, raw_enable)
        monkeypatch.delenv(epd_plugin.SGLANG_VLM_CACHE_MB_ENV, raising=False)
        epd_plugin.preserve_encoder_vlm_cache_env(set_zero, SimpleNamespace(encoder_only=True))
        assert os.environ.get(epd_plugin.SGLANG_VLM_CACHE_MB_ENV) == "0"


def test_prepare_server_args_failed_parse_restores_env_for_retry(monkeypatch):
    """A failed standalone prepare_server_args restores env so an in-process retry succeeds."""
    monkeypatch.setenv(epd_plugin.ENABLE_ENV, "1")
    monkeypatch.delenv(epd_plugin.ROLE_ENV, raising=False)
    monkeypatch.delenv(epd_encoder.ITEM_CACHE_MB_ENV, raising=False)
    monkeypatch.delenv(epd_plugin.SGLANG_VLM_CACHE_MB_ENV, raising=False)
    monkeypatch.setattr(epd_launcher, "available_memory_bytes", lambda: 256 * 1024**3)

    attempts = 0

    def flaky_prepare(_argv):
        nonlocal attempts
        attempts += 1
        if epd_plugin.SGLANG_VLM_CACHE_MB_ENV not in os.environ:
            monkeypatch.setenv(epd_plugin.SGLANG_VLM_CACHE_MB_ENV, "0")
        if attempts == 1:
            raise ValueError("bad flag")
        return SimpleNamespace(encoder_only=True, rl_on_policy_target=None)

    with pytest.raises(ValueError, match="bad flag"):
        epd_plugin.prepare_server_args_preserving_cache_env(flaky_prepare, ["--bad"])
    assert epd_plugin.SGLANG_VLM_CACHE_MB_ENV not in os.environ

    server_args = epd_plugin.prepare_server_args_preserving_cache_env(
        flaky_prepare, ["--encoder-only"]
    )
    assert server_args.encoder_only is True
    assert epd_plugin.SGLANG_VLM_CACHE_MB_ENV not in os.environ
    assert epd_encoder._item_cache_budget_bytes() == 16384 * 1024 * 1024


def test_deferred_resolve_once_after_prepare_server_args_preserves_cache_budget(monkeypatch):
    """SGLang v0.5.23+ deferred resolve_once() mutation after prepare_server_args() is undone."""
    monkeypatch.setenv(epd_plugin.ENABLE_ENV, "1")
    monkeypatch.delenv(epd_plugin.ROLE_ENV, raising=False)
    monkeypatch.delenv(epd_encoder.ITEM_CACHE_MB_ENV, raising=False)
    monkeypatch.delenv(epd_plugin.SGLANG_VLM_CACHE_MB_ENV, raising=False)
    monkeypatch.setattr(epd_launcher, "available_memory_bytes", lambda: 256 * 1024**3)

    class _DeferredServerArgs:
        def __init__(self, *, encoder_only: bool):
            self.encoder_only = encoder_only
            self.resolved = False

        def resolve_once(self):
            if epd_plugin.SGLANG_VLM_CACHE_MB_ENV not in os.environ:
                monkeypatch.setenv(epd_plugin.SGLANG_VLM_CACHE_MB_ENV, "0")
            self.resolved = True
            return self

    raw_resolve = _DeferredServerArgs.resolve_once
    _DeferredServerArgs.resolve_once = lambda self, *a, **kw: (
        epd_plugin.preserve_encoder_vlm_cache_env(raw_resolve, self, *a, **kw)
    )

    # prepare_server_args returns an unresolved ServerArgs; resolve_once runs later in launch_server.
    args = epd_plugin.prepare_server_args_preserving_cache_env(
        lambda _argv: _DeferredServerArgs(encoder_only=True),
        ["--model-path", "Qwen/Qwen3-VL-30B-A3B-Instruct", "--encoder-only"],
    )
    assert not args.resolved
    assert epd_plugin.SGLANG_VLM_CACHE_MB_ENV not in os.environ

    resolved = args.resolve_once()
    assert resolved is args and args.resolved
    assert epd_plugin.SGLANG_VLM_CACHE_MB_ENV not in os.environ
    assert epd_encoder._item_cache_budget_bytes() == 16384 * 1024 * 1024

    # Explicit operator "0" remains disabled after resolve_once().
    monkeypatch.setenv(epd_plugin.SGLANG_VLM_CACHE_MB_ENV, "0")
    args_disabled = _DeferredServerArgs(encoder_only=True)
    args_disabled.resolve_once()
    assert os.environ.get(epd_plugin.SGLANG_VLM_CACHE_MB_ENV) == "0"
    assert epd_encoder._item_cache_budget_bytes() == 0


@pytest.mark.parametrize(
    ("initial_vlm_env", "encoder_only", "expected_vlm_env", "expect_positive_budget"),
    [
        (None, True, None, True),
        ("0", True, "0", False),
        (None, False, "0", False),
    ],
)
def test_cli_main_preserves_vlm_cache_env_without_plugin_hook(
    monkeypatch,
    initial_vlm_env,
    encoder_only,
    expected_vlm_env,
    expect_positive_budget,
):
    """CLI entrypoint preserves operator VLM cache env even when plugin hooks are absent."""
    monkeypatch.setenv(epd_plugin.ENABLE_ENV, "1")
    monkeypatch.delenv("SGLANG_PLUGINS", raising=False)
    monkeypatch.delenv(epd_encoder.ITEM_CACHE_MB_ENV, raising=False)
    if initial_vlm_env is None:
        monkeypatch.delenv(epd_plugin.SGLANG_VLM_CACHE_MB_ENV, raising=False)
    else:
        monkeypatch.setenv(epd_plugin.SGLANG_VLM_CACHE_MB_ENV, initial_vlm_env)
    monkeypatch.setattr(epd_launcher, "available_memory_bytes", lambda: 256 * 1024**3)

    observed = {}
    sentinel_args = SimpleNamespace(
        enable_metrics=False,
        encoder_only=encoder_only,
        model_path="Qwen/Qwen3-VL-30B-A3B-Instruct",
        tokenizer_path=None,
    )

    sglang_pkg = types.ModuleType("sglang")
    srt_pkg = types.ModuleType("sglang.srt")
    plugins_mod = types.ModuleType("sglang.srt.plugins")
    server_args_mod = types.ModuleType("sglang.srt.server_args")
    utils_mod = types.ModuleType("sglang.srt.utils")
    servicer_server_mod = types.ModuleType("smg_grpc_servicer.sglang.server")
    servicer_rust_mod = types.ModuleType("smg_grpc_servicer.sglang.rust")
    epd_launcher_mod = types.ModuleType("smg_grpc_servicer.sglang.epd_launcher")

    def fake_prepare_server_args(_argv):
        if epd_plugin.SGLANG_VLM_CACHE_MB_ENV not in os.environ:
            monkeypatch.setenv(epd_plugin.SGLANG_VLM_CACHE_MB_ENV, "0")
        return sentinel_args

    def fake_run_server(_args):
        observed["vlm_env"] = os.environ.get(epd_plugin.SGLANG_VLM_CACHE_MB_ENV)
        observed["budget"] = epd_encoder._item_cache_budget_bytes()

    plugins_mod.load_plugins = lambda: None
    server_args_mod.prepare_server_args = fake_prepare_server_args
    utils_mod.configure_logger = lambda _args: None
    utils_mod.kill_process_tree = Mock()
    servicer_server_mod.serve_grpc = Mock()
    servicer_rust_mod.servicer_impl_source = lambda _args: ("rust", "flag")
    epd_launcher_mod.run_server = fake_run_server
    epd_launcher_mod.available_memory_bytes = lambda: 256 * 1024**3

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

    from smg_grpc_servicer.sglang.__main__ import main

    main(["--model-path", "Qwen/Qwen3-VL-30B-A3B-Instruct"])

    assert observed["vlm_env"] == expected_vlm_env
    if expect_positive_budget:
        assert observed["budget"] == 16384 * 1024 * 1024
    else:
        assert observed["budget"] == 0


def test_real_sglang_hook_registry_patches_server_args_post_init(monkeypatch, caplog):
    """Real SGLang HookRegistry resolves and wraps ServerArgs.__post_init__ without errors."""
    import pkgutil

    pytest.importorskip("sglang")
    from sglang.srt.plugins.hook_registry import HookRegistry
    from sglang.srt.server_args import ServerArgs

    HookRegistry.reset()
    monkeypatch.delenv(epd_plugin.ROLE_ENV, raising=False)
    monkeypatch.setenv(epd_plugin.ENABLE_ENV, "1")
    monkeypatch.setattr(epd_plugin, "_registered_role", None)
    try:
        epd_plugin.register()
        expected_targets = set(HookRegistry._hooks)
        target = "sglang.srt.server_args.ServerArgs.__post_init__"
        assert target in expected_targets
        for hook_target in expected_targets:
            owner_path, attr_name = hook_target.rsplit(".", 1)
            owner = pkgutil.resolve_name(owner_path)
            raw_attr = (
                owner.__dict__[attr_name]
                if isinstance(owner, type) and attr_name in owner.__dict__
                else getattr(owner, attr_name)
            )
            monkeypatch.setattr(owner, attr_name, raw_attr)

        original_post_init = ServerArgs.__post_init__
        original_resolve_once = getattr(ServerArgs, "resolve_once", None)
        caplog.clear()
        with caplog.at_level(logging.ERROR, logger="sglang.srt.plugins.hook_registry"):
            HookRegistry.apply_hooks()
        hook_errors = [
            record
            for record in caplog.records
            if record.name == "sglang.srt.plugins.hook_registry" and record.levelno >= logging.ERROR
        ]
        assert not hook_errors, f"unexpected hook errors: {[r.message for r in hook_errors]}"
        assert expected_targets.issubset(HookRegistry._patched)
        assert getattr(ServerArgs.__post_init__, "__wrapped__", None) is original_post_init
        if callable(original_resolve_once):
            assert "sglang.srt.server_args.ServerArgs.resolve_once" in expected_targets
            assert getattr(ServerArgs.resolve_once, "__wrapped__", None) is original_resolve_once
    finally:
        HookRegistry.reset()
