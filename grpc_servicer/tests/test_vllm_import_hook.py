"""Tests for the shared post-exec MetaPathFinder / Loader helper used by vLLM hooks."""

from __future__ import annotations

import importlib
import importlib.abc
import importlib.machinery
import importlib.util
import sys
import types
from collections.abc import Iterator
from typing import Any

import pytest
from smg_grpc_servicer.vllm import import_hook, launcher_switch, plugin

_LAUNCHER_TARGET = "vllm.entrypoints.launchers.grpc_server"
_ENGINE_CORE_TARGET = "vllm.v1.engine.core"


class _FakeKVEventBatch:
    def __init__(self, ts: float, events: list[Any]) -> None:
        self.ts = ts
        self.events = events


@pytest.fixture(autouse=True)
def _isolate_import_state(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    before_meta_path = list(sys.meta_path)
    monkeypatch.setattr(plugin, "_flush_fallback_logged", set())
    try:
        yield
    finally:
        sys.meta_path[:] = before_meta_path


def _install_parent_packages(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in (
        "vllm",
        "vllm.entrypoints",
        "vllm.entrypoints.launchers",
        "vllm.v1",
        "vllm.v1.engine",
        "vllm.distributed",
    ):
        pkg = types.ModuleType(name)
        pkg.__path__ = []
        monkeypatch.setitem(sys.modules, name, pkg)

    kv_mod = types.ModuleType("vllm.distributed.kv_events")
    kv_mod.KVEventBatch = _FakeKVEventBatch  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "vllm.distributed.kv_events", kv_mod)

    for target in (*launcher_switch.LAUNCHER_MODULES, _ENGINE_CORE_TARGET):
        monkeypatch.delitem(sys.modules, target, raising=False)


def _populate_target(kind: str, module: types.ModuleType) -> None:
    if kind == "launcher_switch":

        async def serve_grpc(args: Any) -> str:
            return "original"

        module.serve_grpc = serve_grpc  # type: ignore[attr-defined]
    else:

        class EngineCore:
            def reset_prefix_cache(
                self, reset_running_requests: bool = False, reset_connector: bool = False
            ) -> bool:
                return True

        module.EngineCore = EngineCore  # type: ignore[attr-defined]


def _assert_hook_applied(kind: str, module: types.ModuleType) -> None:
    if kind == "launcher_switch":
        assert getattr(module.serve_grpc, "__smg_servicer_switch__", False) is True
    else:
        assert getattr(module.EngineCore.reset_prefix_cache, "_smg_kv_flush_hook", False) is True


def _install_hook(kind: str) -> str:
    if kind == "launcher_switch":
        launcher_switch.install_launcher_switch()
        return _LAUNCHER_TARGET
    plugin.install_kv_flush_hook()
    return _ENGINE_CORE_TARGET


class _ExecLoader(importlib.abc.Loader):
    def __init__(self, kind: str, *, custom_module: bool = False) -> None:
        self._kind = kind
        self._custom_module = custom_module
        self.created: list[types.ModuleType] = []
        self.executed: list[types.ModuleType] = []

    def create_module(self, spec: importlib.machinery.ModuleSpec) -> types.ModuleType | None:
        if not self._custom_module:
            return None

        class _CustomModule(types.ModuleType):
            pass

        mod = _CustomModule(spec.name)
        self.created.append(mod)
        return mod

    def exec_module(self, module: types.ModuleType) -> None:
        self.executed.append(module)
        _populate_target(self._kind, module)

    def get_source(self, fullname: str) -> str:
        return f"# source for {fullname}"


class _LegacyLoader:
    """Loader implementing only legacy load_module (no exec_module)."""

    def __init__(self, kind: str) -> None:
        self._kind = kind
        self.loaded: list[str] = []

    def load_module(self, fullname: str) -> types.ModuleType:
        self.loaded.append(fullname)
        module = sys.modules.setdefault(fullname, types.ModuleType(fullname))
        module.__loader__ = self  # type: ignore[assignment]
        _populate_target(self._kind, module)
        return module


class _StaticSpecFinder(importlib.abc.MetaPathFinder):
    def __init__(self, target: str, loader: Any) -> None:
        self._target = target
        self._loader = loader

    def find_spec(
        self, fullname: str, path: Any = None, target: Any = None
    ) -> importlib.machinery.ModuleSpec | None:
        if fullname != self._target:
            return None
        return importlib.machinery.ModuleSpec(fullname, self._loader)


@pytest.mark.parametrize("kind", ["launcher_switch", "plugin"])
def test_meta_path_mutation_during_find_spec_does_not_skip_downstream_finder(
    monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    """A finder that removes itself from sys.meta_path during find_spec must not
    cause the post-exec finder to skip the real finder right after it."""
    _install_parent_packages(monkeypatch)
    sys.meta_path.clear()
    target = _install_hook(kind)
    installed_finder = sys.meta_path[0]

    class _SelfRemovingFinder(importlib.abc.MetaPathFinder):
        def __init__(self) -> None:
            self.calls = 0

        def find_spec(self, fullname: str, path: Any = None, target: Any = None) -> None:
            if fullname == target_name:
                self.calls += 1
                if self in sys.meta_path:
                    sys.meta_path.remove(self)
            return None

    target_name = target
    mutator = _SelfRemovingFinder()
    loader = _ExecLoader(kind)
    real_finder = _StaticSpecFinder(target, loader)
    sys.meta_path[:] = [installed_finder, mutator, real_finder]

    module = importlib.import_module(target)
    assert mutator.calls == 1
    assert loader.executed == [module]
    _assert_hook_applied(kind, module)


@pytest.mark.parametrize("kind", ["launcher_switch", "plugin"])
def test_loader_without_exec_module_is_left_unwrapped(
    monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    """A legacy loader lacking exec_module must not be wrapped into a loader
    whose exec_module raises AttributeError."""
    _install_parent_packages(monkeypatch)
    sys.meta_path.clear()
    target = _install_hook(kind)
    installed_finder = sys.meta_path[0]

    legacy_loader = _LegacyLoader(kind)
    sys.meta_path[:] = [installed_finder, _StaticSpecFinder(target, legacy_loader)]

    spec = importlib.util.find_spec(target)
    assert spec is not None
    assert spec.loader is legacy_loader

    module = importlib.import_module(target)
    assert legacy_loader.loaded == [target]
    assert sys.modules[target] is module


@pytest.mark.parametrize("kind", ["launcher_switch", "plugin"])
def test_reentrant_find_spec_does_not_recurse(monkeypatch: pytest.MonkeyPatch, kind: str) -> None:
    """A downstream finder that re-enters importlib.util.find_spec for the same
    target module must not trigger infinite recursion."""
    _install_parent_packages(monkeypatch)
    sys.meta_path.clear()
    target = _install_hook(kind)
    installed_finder = sys.meta_path[0]

    class _ReentrantFinder(importlib.abc.MetaPathFinder):
        def __init__(self) -> None:
            self.nested_spec: Any = None
            self.entered = False

        def find_spec(self, fullname: str, path: Any = None, target: Any = None) -> None:
            if fullname != target_name or self.entered:
                return None
            self.entered = True
            try:
                self.nested_spec = importlib.util.find_spec(fullname)
            finally:
                self.entered = False
            return None

    target_name = target
    reentrant = _ReentrantFinder()
    loader = _ExecLoader(kind)
    sys.meta_path[:] = [installed_finder, reentrant, _StaticSpecFinder(target, loader)]

    module = importlib.import_module(target)
    assert reentrant.nested_spec is not None
    assert reentrant.nested_spec.loader is loader
    assert loader.executed == [module]
    _assert_hook_applied(kind, module)


@pytest.mark.parametrize("kind", ["launcher_switch", "plugin"])
def test_normal_post_exec_hook_and_loader_delegation(
    monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    """Both hooks invoke post-exec after exec_module, delegate create_module,
    and forward attribute lookups to the wrapped loader."""
    _install_parent_packages(monkeypatch)
    sys.meta_path.clear()
    target = _install_hook(kind)
    installed_finder = sys.meta_path[0]

    loader = _ExecLoader(kind, custom_module=True)
    sys.meta_path[:] = [installed_finder, _StaticSpecFinder(target, loader)]

    spec = importlib.util.find_spec(target)
    assert spec is not None and spec.loader is not None
    assert spec.loader.get_source(target) == f"# source for {target}"  # type: ignore[attr-defined]

    module = importlib.import_module(target)
    assert loader.created == [module]
    assert loader.executed == [module]
    _assert_hook_applied(kind, module)


def test_launcher_switch_and_plugin_finders_coexist_idempotently(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Installing both hooks registers one PostExecFinder each without duplicates,
    and both post-exec hooks fire when their respective modules import."""
    _install_parent_packages(monkeypatch)
    sys.meta_path.clear()

    launcher_switch.install_launcher_switch()
    plugin.install_kv_flush_hook()
    launcher_switch.install_launcher_switch()
    plugin.install_kv_flush_hook()

    finders = [f for f in sys.meta_path if isinstance(f, import_hook.PostExecFinder)]
    assert len(finders) == 2

    sys.meta_path.extend(
        [
            _StaticSpecFinder(_LAUNCHER_TARGET, _ExecLoader("launcher_switch")),
            _StaticSpecFinder(_ENGINE_CORE_TARGET, _ExecLoader("plugin")),
        ]
    )

    launcher_mod = importlib.import_module(_LAUNCHER_TARGET)
    core_mod = importlib.import_module(_ENGINE_CORE_TARGET)
    _assert_hook_applied("launcher_switch", launcher_mod)
    _assert_hook_applied("plugin", core_mod)


def test_install_uninstall_reinstall_and_identity_removal(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """install_post_exec_finder is idempotent, uninstall removes by identity
    without calling __eq__ on sibling finders, and reinstall works cleanly."""
    _install_parent_packages(monkeypatch)
    sys.meta_path.clear()

    class _StrictEqFinder:
        def __eq__(self, other: object) -> bool:
            raise AssertionError("uninstall must compare by identity, not ==")

    sibling = _StrictEqFinder()
    sys.meta_path.append(sibling)  # type: ignore[arg-type]

    seen: list[types.ModuleType] = []

    def hook(mod: types.ModuleType) -> None:
        seen.append(mod)

    finder = import_hook.install_post_exec_finder(_LAUNCHER_TARGET, hook)
    assert finder.targets == frozenset({_LAUNCHER_TARGET})
    assert import_hook.install_post_exec_finder((_LAUNCHER_TARGET,), hook) is finder
    assert sum(isinstance(f, import_hook.PostExecFinder) for f in sys.meta_path) == 1

    assert import_hook.uninstall_post_exec_finder(finder) is True
    assert import_hook.uninstall_post_exec_finder(finder) is False
    assert sys.meta_path == [sibling]

    # Importing after uninstall does not invoke hook.
    sys.meta_path.append(_StaticSpecFinder(_LAUNCHER_TARGET, _ExecLoader("launcher_switch")))
    importlib.import_module(_LAUNCHER_TARGET)
    assert seen == []

    # Reinstalling restores post-exec invocation.
    monkeypatch.delitem(sys.modules, _LAUNCHER_TARGET)
    reinstalled = import_hook.install_post_exec_finder(_LAUNCHER_TARGET, hook)
    assert reinstalled is not finder
    mod = importlib.import_module(_LAUNCHER_TARGET)
    assert seen == [mod]


def test_overlapping_finders_compose_without_recursion_or_double_wrap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Two distinct PostExecFinders targeting the same module compose without
    recursing, and a cached spec whose loader already wraps a hook is not wrapped twice."""
    _install_parent_packages(monkeypatch)
    sys.meta_path.clear()

    order: list[str] = []

    def first(mod: types.ModuleType) -> None:
        order.append("first")

    def second(mod: types.ModuleType) -> None:
        order.append("second")

    import_hook.install_post_exec_finder(_LAUNCHER_TARGET, first)
    import_hook.install_post_exec_finder(_LAUNCHER_TARGET, second)
    cached_spec = importlib.machinery.ModuleSpec(_LAUNCHER_TARGET, _ExecLoader("launcher_switch"))

    class _CachingFinder(importlib.abc.MetaPathFinder):
        def find_spec(
            self, fullname: str, path: Any = None, target: Any = None
        ) -> importlib.machinery.ModuleSpec | None:
            return cached_spec if fullname == _LAUNCHER_TARGET else None

    sys.meta_path.append(_CachingFinder())

    # Repeated find_spec against the same cached spec must not double-wrap.
    spec1 = importlib.util.find_spec(_LAUNCHER_TARGET)
    spec2 = importlib.util.find_spec(_LAUNCHER_TARGET)
    assert spec1 is cached_spec and spec2 is cached_spec

    importlib.import_module(_LAUNCHER_TARGET)
    assert order == ["first", "second"]


def test_loader_and_finder_edge_cases(monkeypatch: pytest.MonkeyPatch) -> None:
    """Namespace specs (loader=None), non-callable exec_module, legacy finders
    without find_spec, and exceptions in find_spec/exec_module behave safely."""
    _install_parent_packages(monkeypatch)
    sys.meta_path.clear()

    called: list[types.ModuleType] = []

    def hook(mod: types.ModuleType) -> None:
        called.append(mod)

    finder = import_hook.install_post_exec_finder(_LAUNCHER_TARGET, hook)

    # Namespace spec (loader=None) and legacy finder without find_spec.
    class _NoFindSpecFinder:
        pass

    sys.meta_path[:] = [
        finder,
        _NoFindSpecFinder(),  # type: ignore[list-item]
        _StaticSpecFinder(_LAUNCHER_TARGET, None),
    ]
    ns_spec = finder.find_spec(_LAUNCHER_TARGET)
    assert ns_spec is not None and ns_spec.loader is None

    # Loader with non-callable exec_module is left unwrapped.
    non_callable_loader = types.SimpleNamespace(exec_module=None)
    sys.meta_path[:] = [finder, _StaticSpecFinder(_LAUNCHER_TARGET, non_callable_loader)]
    spec = finder.find_spec(_LAUNCHER_TARGET)
    assert spec is not None and spec.loader is non_callable_loader

    # Exception during find_spec clears the active re-entry guard for later calls.
    should_fail = True

    class _FlakyFinder(importlib.abc.MetaPathFinder):
        def find_spec(self, fullname: str, path: Any = None, target: Any = None) -> None:
            if should_fail:
                raise RuntimeError("boom")
            return None

    sys.meta_path[:] = [
        finder,
        _FlakyFinder(),
        _StaticSpecFinder(_LAUNCHER_TARGET, _ExecLoader("launcher_switch")),
    ]
    with pytest.raises(RuntimeError, match="boom"):
        finder.find_spec(_LAUNCHER_TARGET)
    should_fail = False
    recovered = finder.find_spec(_LAUNCHER_TARGET)
    assert recovered is not None and isinstance(recovered.loader, import_hook.PostExecLoader)

    # Exception inside inner.exec_module skips post_exec.
    class _FailingExecLoader(importlib.abc.Loader):
        def exec_module(self, module: types.ModuleType) -> None:
            raise RuntimeError("exec failed")

    wrapped = import_hook.PostExecLoader(_FailingExecLoader(), hook)
    with pytest.raises(RuntimeError, match="exec failed"):
        wrapped.exec_module(types.ModuleType(_LAUNCHER_TARGET))
    assert called == []
