"""Shared post-exec meta-path finder and delegating loader for vLLM import hooks."""

from __future__ import annotations

import copy
import importlib.abc
import importlib.machinery
import os
import sys
import threading
import types
from collections.abc import Callable, Iterable, Sequence
from typing import Any

PostExecHook = Callable[[types.ModuleType], Any]
# Orders SMG's own install/uninstall calls; other code writes sys.meta_path without it.
_META_PATH_LOCK = threading.RLock()


def _reset_meta_path_lock() -> None:
    global _META_PATH_LOCK
    _META_PATH_LOCK = threading.RLock()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_reset_meta_path_lock)


def _normalize_targets(targets: str | Iterable[str]) -> frozenset[str]:
    if isinstance(targets, str):
        return frozenset((targets,))
    return frozenset(targets)


def _same_hook(left: PostExecHook, right: PostExecHook) -> bool:
    return left is right or left == right


def _already_wrapped(loader: Any, post_exec: PostExecHook) -> bool:
    current = loader
    while isinstance(current, PostExecLoader):
        if _same_hook(current.post_exec, post_exec):
            return True
        current = current.inner
    return False


class PostExecLoader(importlib.abc.Loader):
    """Delegating loader that invokes ``post_exec(module)`` after ``inner.exec_module``."""

    def __init__(self, inner: Any, post_exec: PostExecHook) -> None:
        self.inner = inner
        self.post_exec = post_exec

    def create_module(self, spec: importlib.machinery.ModuleSpec) -> types.ModuleType | None:
        create = getattr(self.inner, "create_module", None)
        return create(spec) if callable(create) else None

    def exec_module(self, module: types.ModuleType) -> None:
        self.inner.exec_module(module)
        self.post_exec(module)

    def __getattr__(self, name: str) -> Any:
        return getattr(self.inner, name)


class PostExecFinder(importlib.abc.MetaPathFinder):
    """Meta-path finder that delegates target lookups and wraps loaders with ``post_exec``."""

    def __init__(self, targets: str | Iterable[str], post_exec: PostExecHook) -> None:
        self.targets: frozenset[str] = _normalize_targets(targets)
        self.post_exec = post_exec
        self._state = threading.local()

    def _active(self) -> set[str]:
        active: set[str] | None = getattr(self._state, "active", None)
        if active is None:
            active = set()
            self._state.active = active
        return active

    def find_spec(
        self,
        fullname: str,
        path: Sequence[str] | None = None,
        target: types.ModuleType | None = None,
    ) -> importlib.machinery.ModuleSpec | None:
        if fullname not in self.targets:
            return None
        active = self._active()
        # Two finders on one target would otherwise call each other without end.
        if fullname in active:
            return None
        active.add(fullname)
        try:
            for finder in list(sys.meta_path):
                if finder is self:
                    continue
                find_spec = getattr(finder, "find_spec", None)
                if not callable(find_spec):
                    continue
                spec = find_spec(fullname, path, target)
                if spec is not None:
                    loader = spec.loader
                    if (
                        loader is not None
                        and callable(getattr(loader, "exec_module", None))
                        and not _already_wrapped(loader, self.post_exec)
                    ):
                        spec = copy.copy(spec)
                        spec.loader = PostExecLoader(loader, self.post_exec)
                    return spec
            return None
        finally:
            active.discard(fullname)


def install_post_exec_finder(
    targets: str | Iterable[str],
    post_exec: PostExecHook,
) -> PostExecFinder:
    """Install a :class:`PostExecFinder` at ``sys.meta_path[0]``, idempotently."""
    target_set = _normalize_targets(targets)
    with _META_PATH_LOCK:
        for finder in list(sys.meta_path):
            if (
                isinstance(finder, PostExecFinder)
                and finder.targets == target_set
                and _same_hook(finder.post_exec, post_exec)
            ):
                return finder
        finder = PostExecFinder(target_set, post_exec)
        sys.meta_path.insert(0, finder)
        return finder


def uninstall_post_exec_finder(finder: PostExecFinder) -> bool:
    """Remove ``finder`` from ``sys.meta_path`` by identity; returns whether it was present."""
    removed = False
    with _META_PATH_LOCK:
        while True:
            for index, entry in enumerate(list(sys.meta_path)):
                if entry is not finder:
                    continue
                try:
                    if sys.meta_path[index] is not finder:
                        break
                    popped = sys.meta_path.pop(index)
                except IndexError:
                    break
                if popped is finder:
                    removed = True
                else:
                    restore_at = index
                    for current_index, current in enumerate(list(sys.meta_path)):
                        if current is finder:
                            restore_at = (
                                current_index + 1 if current_index < index else current_index
                            )
                            break
                    sys.meta_path.insert(restore_at, popped)
                break
            else:
                return removed
