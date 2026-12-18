"""Tests for the vLLM EngineCore KV-cache flush publishing hook."""

from __future__ import annotations

import argparse
import collections
import importlib
import inspect
import logging
import os
import subprocess
import sys
import time
import types
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import msgspec
import pytest
from smg_grpc_servicer.vllm import plugin


class _EventBatch(msgspec.Struct, array_like=True, omit_defaults=True, gc=False):
    ts: float
    events: list[Any]
    data_parallel_rank: int | None = None


class _KVCacheEvent(msgspec.Struct, omit_defaults=True, gc=False, tag=True):
    pass


class _BlockStored(_KVCacheEvent):
    block_hashes: list[int]


class _AllBlocksCleared(_KVCacheEvent):
    pass


class _KVEventBatch(_EventBatch):
    events: list[_BlockStored | _AllBlocksCleared]


class _FakeBlockPool:
    def __init__(self, *, enable_kv_cache_events: bool = True) -> None:
        self.enable_kv_cache_events = enable_kv_cache_events
        self.kv_event_queue: list[_KVCacheEvent] = []
        self.busy = False

    def store(self, block_hash: int) -> None:
        if self.enable_kv_cache_events:
            self.kv_event_queue.append(_BlockStored(block_hashes=[block_hash]))

    def reset_prefix_cache(self) -> bool:
        if self.busy:
            return False
        if self.enable_kv_cache_events:
            self.kv_event_queue.append(_AllBlocksCleared())
        return True

    def take_events(self) -> list[_KVCacheEvent]:
        if not self.enable_kv_cache_events:
            return []
        events = self.kv_event_queue
        self.kv_event_queue = []
        return events


class _FakeKVCacheManager:
    def __init__(self, *, enable_kv_cache_events: bool = True) -> None:
        self.block_pool = _FakeBlockPool(enable_kv_cache_events=enable_kv_cache_events)

    def reset_prefix_cache(self) -> bool:
        return self.block_pool.reset_prefix_cache()

    def take_events(self) -> list[_KVCacheEvent]:
        return self.block_pool.take_events()


class _FakePublisher:
    def __init__(self, dp_rank: int = 0) -> None:
        self._dp_rank = dp_rank
        self._next_seq = 0
        self.published: list[tuple[int, _KVEventBatch]] = []

    def publish(self, events: _KVEventBatch) -> None:
        if events.data_parallel_rank is None:
            events.data_parallel_rank = self._dp_rank
        seq = self._next_seq
        self._next_seq += 1
        self.published.append((seq, events))


class _FakeScheduler:
    """Mimics vLLM v0.35.0 Scheduler: queues AllBlocksCleared on reset, publishes on step only."""

    def __init__(
        self,
        *,
        enable_kv_cache_events: bool = True,
        connector: Any = None,
        publish_on_reset: bool = False,
    ) -> None:
        self.kv_cache_manager = _FakeKVCacheManager(enable_kv_cache_events=enable_kv_cache_events)
        self.kv_event_publisher = _FakePublisher()
        self.connector = connector
        self._publish_on_reset = publish_on_reset
        self.reset_calls: list[tuple[bool, bool]] = []

    def step_store(self, block_hash: int) -> None:
        self.kv_cache_manager.block_pool.store(block_hash)
        events = self.kv_cache_manager.take_events()
        if self.connector is not None:
            connector_events = self.connector.take_events()
            if connector_events:
                events.extend(connector_events)
        if events:
            self.kv_event_publisher.publish(_KVEventBatch(ts=time.time(), events=events))

    def reset_prefix_cache(
        self, reset_running_requests: bool = False, reset_connector: bool = False
    ) -> bool:
        self.reset_calls.append((reset_running_requests, reset_connector))
        reset_successful = self.kv_cache_manager.reset_prefix_cache()
        if reset_connector and self.connector is not None:
            reset_successful = self.connector.reset_cache() and reset_successful
        if reset_successful and self._publish_on_reset:
            events = self.kv_cache_manager.take_events()
            if events:
                self.kv_event_publisher.publish(_KVEventBatch(ts=time.time(), events=events))
        return reset_successful


class _FakeConnector:
    def __init__(self, *, reset_event: _KVCacheEvent | None = None) -> None:
        self.events: list[_KVCacheEvent] = []
        self._reset_event: _KVCacheEvent = (
            _AllBlocksCleared() if reset_event is None else reset_event
        )

    def reset_cache(self) -> bool:
        self.events.append(self._reset_event)
        return True

    def take_events(self) -> list[_KVCacheEvent]:
        events = self.events
        self.events = []
        return events


def _make_engine_core_class() -> type:
    class EngineCore:
        def __init__(self, scheduler: Any) -> None:
            self.scheduler = scheduler

        def reset_prefix_cache(
            self, reset_running_requests: bool = False, reset_connector: bool = False
        ) -> bool:
            return self.scheduler.reset_prefix_cache(reset_running_requests, reset_connector)

    return EngineCore


def _install_fake_vllm(
    monkeypatch: pytest.MonkeyPatch,
    *,
    engine_core_cls: Any = None,
    include_core: bool = True,
    batch_cls: Any = _KVEventBatch,
    include_kv_events: bool = True,
) -> tuple[types.ModuleType | None, type | None]:
    class FlexibleArgumentParser(argparse.ArgumentParser):
        pass

    for name in (
        "vllm",
        "vllm.utils",
        "vllm.utils.argparse_utils",
        "vllm.v1",
        "vllm.v1.engine",
        "vllm.distributed",
    ):
        mod = types.ModuleType(name)
        mod.__path__ = []
        monkeypatch.setitem(sys.modules, name, mod)
    sys.modules["vllm.utils.argparse_utils"].FlexibleArgumentParser = FlexibleArgumentParser

    if include_kv_events:
        kv_mod = types.ModuleType("vllm.distributed.kv_events")
        if batch_cls is not None:
            kv_mod.KVEventBatch = batch_cls
        monkeypatch.setitem(sys.modules, "vllm.distributed.kv_events", kv_mod)
    else:
        monkeypatch.delitem(sys.modules, "vllm.distributed.kv_events", raising=False)

    if include_core:
        core_mod = types.ModuleType("vllm.v1.engine.core")
        cls = _make_engine_core_class() if engine_core_cls is None else engine_core_cls
        if cls is not False:
            core_mod.EngineCore = cls
        monkeypatch.setitem(sys.modules, "vllm.v1.engine.core", core_mod)
        return core_mod, cls if isinstance(cls, type) else None

    monkeypatch.delitem(sys.modules, "vllm.v1.engine.core", raising=False)
    return None, None


@pytest.fixture(autouse=True)
def _clean_flush_state(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    if hasattr(plugin, "_flush_fallback_logged"):
        monkeypatch.setattr(plugin, "_flush_fallback_logged", set())
    before = list(sys.meta_path)
    loggers = (logging.getLogger("vllm"), logging.getLogger("smg_grpc_servicer"))
    saved = [(lg, list(lg.handlers), lg.level, lg.propagate) for lg in loggers]
    for lg in loggers:
        lg.handlers = []
        lg.setLevel(logging.NOTSET)
        lg.propagate = True
    try:
        yield
    finally:
        sys.meta_path[:] = before
        for lg, handlers, level, propagate in saved:
            lg.handlers = handlers
            lg.setLevel(level)
            lg.propagate = propagate


def test_reset_prefix_cache_publishes_all_blocks_cleared_in_sequence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When EngineCore.reset_prefix_cache returns True, the queued AllBlocksCleared
    is published immediately with its own sequence number between pre- and post-flush batches."""
    _, engine_core_cls = _install_fake_vllm(monkeypatch)
    assert engine_core_cls is not None

    class EngineCoreProc(engine_core_cls):
        pass

    plugin.register()

    scheduler = _FakeScheduler()
    engine = EngineCoreProc(scheduler)
    publisher = scheduler.kv_event_publisher

    # Utility RPC arg conversion inspects the bound method signature.
    sig = inspect.signature(engine.reset_prefix_cache)
    assert list(sig.parameters) == ["reset_running_requests", "reset_connector"]

    scheduler.step_store(100)
    assert [seq for seq, _ in publisher.published] == [0]

    assert engine.reset_prefix_cache(False, False) is True
    assert scheduler.reset_calls == [(False, False)]
    # The clear must be published right away, without waiting for another step.
    assert len(publisher.published) == 2
    assert publisher.published[1][0] == 1
    assert publisher.published[1][1].events == [_AllBlocksCleared()]
    assert scheduler.kv_cache_manager.block_pool.kv_event_queue == []

    scheduler.step_store(200)
    assert [(seq, batch.events) for seq, batch in publisher.published] == [
        (0, [_BlockStored(block_hashes=[100])]),
        (1, [_AllBlocksCleared()]),
        (2, [_BlockStored(block_hashes=[200])]),
    ]


def test_reset_prefix_cache_false_does_not_drain_or_publish(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A refused reset leaves queued events and publisher untouched."""
    _, engine_core_cls = _install_fake_vllm(monkeypatch)
    assert engine_core_cls is not None
    plugin.register()

    scheduler = _FakeScheduler()
    scheduler.kv_cache_manager.block_pool.store(100)
    scheduler.kv_cache_manager.block_pool.busy = True
    engine = engine_core_cls(scheduler)

    assert engine.reset_prefix_cache() is False
    assert scheduler.kv_event_publisher.published == []
    assert scheduler.kv_cache_manager.block_pool.kv_event_queue == [
        _BlockStored(block_hashes=[100])
    ]


def test_reset_prefix_cache_with_events_disabled_or_already_drained_publishes_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """No empty batch is published when events are off, and no duplicate clear
    is emitted if a future vLLM already drained the queue inside reset_prefix_cache."""
    _, engine_core_cls = _install_fake_vllm(monkeypatch)
    assert engine_core_cls is not None
    plugin.register()

    disabled = _FakeScheduler(enable_kv_cache_events=False)
    assert engine_core_cls(disabled).reset_prefix_cache() is True
    assert disabled.kv_event_publisher.published == []

    already_drained = _FakeScheduler(publish_on_reset=True)
    assert engine_core_cls(already_drained).reset_prefix_cache() is True
    assert [(seq, batch.events) for seq, batch in already_drained.kv_event_publisher.published] == [
        (0, [_AllBlocksCleared()])
    ]


def test_reset_prefix_cache_drains_connector_events_too(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Pending KV-connector events are drained alongside block-pool events in
    vLLM's update_from_output order (block pool first, then connector)."""
    _, engine_core_cls = _install_fake_vllm(monkeypatch)
    assert engine_core_cls is not None
    plugin.register()

    connector = _FakeConnector(reset_event=_BlockStored(block_hashes=[999]))
    scheduler = _FakeScheduler(connector=connector)
    engine = engine_core_cls(scheduler)

    assert engine.reset_prefix_cache(reset_connector=True) is True
    assert len(scheduler.kv_event_publisher.published) == 1
    assert scheduler.kv_event_publisher.published[0][1].events == [
        _AllBlocksCleared(),
        _BlockStored(block_hashes=[999]),
    ]
    assert connector.events == []


def test_register_is_idempotent_on_engine_core(monkeypatch: pytest.MonkeyPatch) -> None:
    """Repeated plugin.register() calls wrap EngineCore.reset_prefix_cache once."""
    _, engine_core_cls = _install_fake_vllm(monkeypatch)
    assert engine_core_cls is not None
    plugin.register()
    wrapped = engine_core_cls.reset_prefix_cache
    plugin.register()
    assert engine_core_cls.reset_prefix_cache is wrapped

    scheduler = _FakeScheduler()
    assert engine_core_cls(scheduler).reset_prefix_cache() is True
    assert len(scheduler.kv_event_publisher.published) == 1


def _write_fake_vllm_tree(tmp_path: Path, *, core_prefix: str = "") -> None:
    for rel in (
        "vllm",
        "vllm/utils",
        "vllm/distributed",
        "vllm/v1",
        "vllm/v1/engine",
    ):
        d = tmp_path / rel
        d.mkdir(parents=True, exist_ok=True)
        (d / "__init__.py").write_text("")
    (tmp_path / "vllm/utils/argparse_utils.py").write_text(
        "import argparse\nclass FlexibleArgumentParser(argparse.ArgumentParser):\n    pass\n"
    )
    (tmp_path / "vllm/distributed/kv_events.py").write_text(
        "class KVEventBatch:\n"
        "    def __init__(self, ts, events):\n"
        "        self.ts = ts\n"
        "        self.events = events\n"
    )
    (tmp_path / "vllm/v1/engine/core.py").write_text(
        f"{core_prefix}"
        "class EngineCore:\n"
        "    def __init__(self, scheduler):\n"
        "        self.scheduler = scheduler\n"
        "    def reset_prefix_cache(self, reset_running_requests=False, reset_connector=False):\n"
        "        return self.scheduler.reset_prefix_cache(reset_running_requests, reset_connector)\n"
    )


def test_deferred_import_wraps_engine_core_without_eager_import(tmp_path: Path) -> None:
    """plugin.register() before vllm.v1.engine.core is imported does not import
    EngineCore eagerly, and still wraps it once vllm.v1.engine.core loads."""
    _write_fake_vllm_tree(tmp_path)
    script = (
        "import sys, types\n"
        f"sys.path.insert(0, {str(tmp_path)!r})\n"
        "from smg_grpc_servicer.vllm import plugin\n"
        "plugin.register()\n"
        "assert 'vllm.v1.engine.core' not in sys.modules\n"
        "from vllm.v1.engine.core import EngineCore\n"
        "published = []\n"
        "class Mgr:\n"
        "    def __init__(self):\n"
        "        self.block_pool = types.SimpleNamespace(enable_kv_cache_events=True, kv_event_queue=[])\n"
        "    def reset_prefix_cache(self): self.block_pool.kv_event_queue.append('CLEAR'); return True\n"
        "    def take_events(self):\n"
        "        ev = self.block_pool.kv_event_queue\n"
        "        self.block_pool.kv_event_queue = []\n"
        "        return ev\n"
        "class Pub:\n"
        "    def publish(self, batch): published.append(batch.events)\n"
        "class Sched:\n"
        "    def __init__(self):\n"
        "        self.kv_cache_manager = Mgr()\n"
        "        self.kv_event_publisher = Pub()\n"
        "        self.connector = None\n"
        "    def reset_prefix_cache(self, *_): return self.kv_cache_manager.reset_prefix_cache()\n"
        "assert EngineCore(Sched()).reset_prefix_cache(False, False) is True\n"
        "assert published == [['CLEAR']], published\n"
        "print('OK')\n"
    )
    env = {**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[1])}
    out = subprocess.run(
        [sys.executable, "-c", script], env=env, capture_output=True, text=True, timeout=60
    )
    assert out.returncode == 0, out.stderr[-1200:]
    assert out.stdout.strip() == "OK"


def test_mid_import_registration_binds_after_engine_core_finishes_loading(tmp_path: Path) -> None:
    """First plugin.register() during an in-progress EngineCore import still binds once
    the module finishes initializing."""
    _write_fake_vllm_tree(
        tmp_path,
        core_prefix="from smg_grpc_servicer.vllm import plugin\nplugin.register()\n",
    )
    script = (
        "import sys, types\n"
        f"sys.path.insert(0, {str(tmp_path)!r})\n"
        "from vllm.v1.engine.core import EngineCore\n"
        "assert type(sys.modules['vllm.v1.engine.core']) is types.ModuleType\n"
        "published = []\n"
        "class Mgr:\n"
        "    def __init__(self):\n"
        "        self.block_pool = types.SimpleNamespace(enable_kv_cache_events=True, kv_event_queue=[])\n"
        "    def reset_prefix_cache(self): self.block_pool.kv_event_queue.append('CLEAR'); return True\n"
        "    def take_events(self):\n"
        "        ev = self.block_pool.kv_event_queue\n"
        "        self.block_pool.kv_event_queue = []\n"
        "        return ev\n"
        "class Pub:\n"
        "    def publish(self, batch): published.append(batch.events)\n"
        "class Sched:\n"
        "    def __init__(self):\n"
        "        self.kv_cache_manager = Mgr()\n"
        "        self.kv_event_publisher = Pub()\n"
        "        self.connector = None\n"
        "    def reset_prefix_cache(self, *_): return self.kv_cache_manager.reset_prefix_cache()\n"
        "assert EngineCore(Sched()).reset_prefix_cache(False, False) is True\n"
        "assert published == [['CLEAR']], published\n"
        "print('OK')\n"
    )
    env = {**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[1])}
    out = subprocess.run(
        [sys.executable, "-c", script], env=env, capture_output=True, text=True, timeout=60
    )
    assert out.returncode == 0, out.stderr[-1200:]
    assert out.stdout.strip() == "OK"


def test_connector_failure_preserves_reset_result_and_queued_clear(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A raising connector.take_events() must neither fail reset_prefix_cache nor drop
    the queued AllBlocksCleared event before the next scheduler step."""
    _, engine_core_cls = _install_fake_vllm(monkeypatch)
    assert engine_core_cls is not None
    plugin.register()

    class _FlakyConnector(_FakeConnector):
        def __init__(self) -> None:
            super().__init__()
            self.fail_next = True

        def take_events(self) -> list[_KVCacheEvent]:
            if self.fail_next:
                self.fail_next = False
                raise RuntimeError("connector failed")
            return super().take_events()

    connector = _FlakyConnector()
    scheduler = _FakeScheduler(connector=connector)
    scheduler.kv_cache_manager.block_pool.store(100)
    engine = engine_core_cls(scheduler)

    with caplog.at_level(logging.WARNING, logger="smg_grpc_servicer"):
        assert engine.reset_prefix_cache(False, False) is True

    assert any(r.levelno == logging.WARNING for r in caplog.records)
    assert scheduler.kv_event_publisher.published == []
    assert scheduler.kv_cache_manager.block_pool.kv_event_queue == [
        _BlockStored(block_hashes=[100]),
        _AllBlocksCleared(),
    ]

    scheduler.step_store(200)
    assert [(seq, batch.events) for seq, batch in scheduler.kv_event_publisher.published] == [
        (
            0,
            [
                _BlockStored(block_hashes=[100]),
                _AllBlocksCleared(),
                _BlockStored(block_hashes=[200]),
            ],
        )
    ]


def test_publisher_failure_restores_unsent_events_in_order_and_preserves_reset_result(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A raising publisher restores drained events in original order and keeps True."""
    _, engine_core_cls = _install_fake_vllm(monkeypatch)
    assert engine_core_cls is not None
    plugin.register()

    connector_event = _BlockStored(block_hashes=[999])
    connector = _FakeConnector(reset_event=connector_event)
    scheduler = _FakeScheduler(connector=connector)
    scheduler.kv_cache_manager.block_pool.store(100)
    original_publish = scheduler.kv_event_publisher.publish
    failed_once = False

    def flaky_publish(events: _KVEventBatch) -> None:
        nonlocal failed_once
        if not failed_once:
            failed_once = True
            raise RuntimeError("publisher closed")
        original_publish(events)

    scheduler.kv_event_publisher.publish = flaky_publish  # type: ignore[method-assign]
    engine = engine_core_cls(scheduler)

    with caplog.at_level(logging.WARNING, logger="smg_grpc_servicer"):
        assert engine.reset_prefix_cache(False, True) is True

    assert any(r.levelno == logging.WARNING for r in caplog.records)
    assert scheduler.kv_event_publisher.published == []
    assert scheduler.kv_cache_manager.block_pool.kv_event_queue == [
        _BlockStored(block_hashes=[100]),
        _AllBlocksCleared(),
        connector_event,
    ]

    scheduler.step_store(200)
    assert [(seq, batch.events) for seq, batch in scheduler.kv_event_publisher.published] == [
        (
            0,
            [
                _BlockStored(block_hashes=[100]),
                _AllBlocksCleared(),
                connector_event,
                _BlockStored(block_hashes=[200]),
            ],
        )
    ]


def test_missing_rollback_queue_leaves_connector_and_manager_untouched(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Without an accessible block_pool.kv_event_queue rollback list, neither connector
    nor manager is drained, so a manager failure cannot drop connector events."""
    _, engine_core_cls = _install_fake_vllm(monkeypatch)
    assert engine_core_cls is not None
    plugin.register()

    connector_event = _BlockStored(block_hashes=[999])
    connector = _FakeConnector(reset_event=connector_event)

    class _MgrWithoutBlockPool:
        def __init__(self) -> None:
            self.q: list[_KVCacheEvent] = []

        def reset_prefix_cache(self) -> bool:
            self.q.append(_AllBlocksCleared())
            return True

        def take_events(self) -> list[_KVCacheEvent]:
            raise RuntimeError("manager failed")

    mgr = _MgrWithoutBlockPool()
    scheduler = _FakeScheduler(connector=connector)
    scheduler.kv_cache_manager = mgr  # type: ignore[assignment]
    engine = engine_core_cls(scheduler)

    with caplog.at_level(logging.INFO, logger="smg_grpc_servicer"):
        assert engine.reset_prefix_cache(False, True) is True
        assert engine.reset_prefix_cache(False, True) is True

    assert connector.events == [connector_event, connector_event]
    assert mgr.q == [_AllBlocksCleared(), _AllBlocksCleared()]
    assert scheduler.kv_event_publisher.published == []
    assert [r.levelno for r in caplog.records] == [logging.INFO]


def test_publish_failure_warning_reaches_stderr_without_configured_handlers(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """When no logging handlers are configured after startup, a hook failure settles
    logging so the warning prints to stderr instead of buffering in _HeldRecords."""
    _, engine_core_cls = _install_fake_vllm(monkeypatch)
    assert engine_core_cls is not None
    plugin.register()

    scheduler = _FakeScheduler()

    def failing_publish(events: _KVEventBatch) -> None:
        raise RuntimeError("publisher closed")

    scheduler.kv_event_publisher.publish = failing_publish  # type: ignore[method-assign]
    engine = engine_core_cls(scheduler)

    loggers = (
        logging.getLogger(),
        logging.getLogger("vllm"),
        logging.getLogger("smg_grpc_servicer"),
    )
    saved = [(lg, list(lg.handlers), lg.level, lg.propagate) for lg in loggers]
    try:
        for lg in loggers:
            lg.handlers.clear()
            lg.setLevel(logging.NOTSET)
            lg.propagate = True
        capsys.readouterr()
        assert engine.reset_prefix_cache(False, False) is True
        err = capsys.readouterr().err
        pkg_handlers = list(logging.getLogger("smg_grpc_servicer").handlers)
    finally:
        for lg, handlers, level, propagate in saved:
            lg.handlers[:] = handlers
            lg.setLevel(level)
            lg.propagate = propagate

    assert "vLLM KV flush event publishing failed" in err
    assert "publisher closed" in err
    assert pkg_handlers == []
    assert scheduler.kv_cache_manager.block_pool.kv_event_queue == [_AllBlocksCleared()]


def test_manager_failure_with_rollback_queue_appends_connector_events_in_order(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """When block_pool.kv_event_queue is present and kv_cache_manager.take_events()
    raises after draining the connector, connector events are appended after the
    manager's pending events."""
    _, engine_core_cls = _install_fake_vllm(monkeypatch)
    assert engine_core_cls is not None
    plugin.register()

    connector_event = _BlockStored(block_hashes=[999])
    connector = _FakeConnector(reset_event=connector_event)
    scheduler = _FakeScheduler(connector=connector)
    scheduler.kv_cache_manager.block_pool.store(100)
    original_take = scheduler.kv_cache_manager.take_events
    failed_once = False

    def flaky_take_events() -> list[_KVCacheEvent]:
        nonlocal failed_once
        if not failed_once:
            failed_once = True
            raise RuntimeError("manager failed")
        return original_take()

    scheduler.kv_cache_manager.take_events = flaky_take_events  # type: ignore[method-assign]
    engine = engine_core_cls(scheduler)

    with caplog.at_level(logging.WARNING, logger="smg_grpc_servicer"):
        assert engine.reset_prefix_cache(False, True) is True

    assert any(r.levelno == logging.WARNING for r in caplog.records)
    assert scheduler.kv_event_publisher.published == []
    assert scheduler.kv_cache_manager.block_pool.kv_event_queue == [
        _BlockStored(block_hashes=[100]),
        _AllBlocksCleared(),
        connector_event,
    ]

    scheduler.step_store(200)
    assert [(seq, batch.events) for seq, batch in scheduler.kv_event_publisher.published] == [
        (
            0,
            [
                _BlockStored(block_hashes=[100]),
                _AllBlocksCleared(),
                connector_event,
                _BlockStored(block_hashes=[200]),
            ],
        )
    ]


def test_generator_connector_failure_requeues_events_it_already_yielded(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A generator connector (like vLLM's MultiConnector) that raises midway has
    already handed over earlier events; those events are appended to the rollback queue."""
    _, engine_core_cls = _install_fake_vllm(monkeypatch)
    assert engine_core_cls is not None
    plugin.register()

    yielded = _BlockStored(block_hashes=[999])

    class _MultiLikeConnector(_FakeConnector):
        def take_events(self) -> Iterator[_KVCacheEvent]:  # type: ignore[override]
            yield yielded
            raise RuntimeError("second child failed")

    scheduler = _FakeScheduler(connector=_MultiLikeConnector())
    with caplog.at_level(logging.WARNING, logger="smg_grpc_servicer"):
        assert engine_core_cls(scheduler).reset_prefix_cache(False, False) is True

    assert any(
        r.levelno == logging.WARNING and "restored 1 pending event(s)" in r.getMessage()
        for r in caplog.records
    )
    assert scheduler.kv_event_publisher.published == []
    assert scheduler.kv_cache_manager.block_pool.kv_event_queue == [
        _AllBlocksCleared(),
        yielded,
    ]


def test_hook_binds_the_installed_vllm(monkeypatch: pytest.MonkeyPatch) -> None:
    """Engine-gated check: the hook binds real vLLM's EngineCore and KV event internals."""
    pytest.importorskip("vllm")
    core = importlib.import_module("vllm.v1.engine.core")
    kv_events = importlib.import_module("vllm.distributed.kv_events")
    kv_mgr = importlib.import_module("vllm.v1.core.kv_cache_manager")
    kv_cfg = importlib.import_module("vllm.v1.kv_cache_interface")

    original = getattr(
        core.EngineCore.reset_prefix_cache,
        "__wrapped__",
        core.EngineCore.reset_prefix_cache,
    )
    monkeypatch.setattr(core.EngineCore, "reset_prefix_cache", original)
    assert plugin.install_kv_flush_hook() is True
    for cls in (core.EngineCore, core.EngineCoreProc, core.DPEngineCoreProc):
        assert getattr(cls.reset_prefix_cache, "_smg_kv_flush_hook", False), cls
    batch = kv_events.KVEventBatch(ts=0.0, events=[kv_events.AllBlocksCleared()])
    assert len(batch.events) == 1
    assert plugin._accepts_call(kv_mgr.KVCacheManager.take_events, None)
    assert plugin._accepts_call(kv_events.ZmqEventPublisher.publish, None, batch)

    # Exercise the hooked reset_prefix_cache with a real event-enabled manager
    # so a renamed block_pool or non-list kv_event_queue fails this test.
    manager = kv_mgr.KVCacheManager(
        kv_cache_config=kv_cfg.KVCacheConfig(num_blocks=2, kv_cache_tensors=[], kv_cache_groups=[]),
        max_model_len=16,
        scheduler_block_size=16,
        hash_block_size=16,
        enable_caching=False,
        enable_kv_cache_events=True,
    )
    assert isinstance(manager.block_pool.kv_event_queue, list)

    published: list[Any] = []

    class _RecordingPublisher:
        def publish(self, events: Any) -> None:
            published.append(events)

    scheduler = types.SimpleNamespace(
        kv_cache_manager=manager,
        kv_event_publisher=_RecordingPublisher(),
        connector=None,
        reset_prefix_cache=lambda *_args, **_kwargs: manager.block_pool.reset_prefix_cache(),
    )
    engine = object.__new__(core.EngineCore)
    engine.scheduler = scheduler
    assert engine.reset_prefix_cache(False, False) is True
    assert len(published) == 1
    assert isinstance(published[0], kv_events.KVEventBatch)
    assert [type(event) for event in published[0].events] == [kv_events.AllBlocksCleared]
    assert manager.block_pool.kv_event_queue == []


@pytest.mark.parametrize(
    "case",
    [
        "missing_engine_core",
        "missing_reset_method",
        "missing_kv_events_module",
        "missing_batch_class",
        "incompatible_batch_signature",
    ],
)
def test_bind_time_fallback_logs_once_at_info_when_internals_absent(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    case: str,
) -> None:
    """Missing or incompatible module-level internals log once at INFO and skip wrapping."""
    if case == "missing_engine_core":
        _install_fake_vllm(monkeypatch, engine_core_cls=False)
    elif case == "missing_reset_method":

        class EmptyEngineCore:
            pass

        _install_fake_vllm(monkeypatch, engine_core_cls=EmptyEngineCore)
    elif case == "missing_kv_events_module":
        _install_fake_vllm(monkeypatch, include_kv_events=False)
        monkeypatch.setattr(
            importlib,
            "import_module",
            lambda name: (_ for _ in ()).throw(ModuleNotFoundError(name)),
        )
    elif case == "missing_batch_class":
        _install_fake_vllm(monkeypatch, batch_cls=None)
    elif case == "incompatible_batch_signature":

        class ChangedBatch:
            def __init__(self, ts: float, events: list[Any], required_extra: int) -> None:
                pass

        _install_fake_vllm(monkeypatch, batch_cls=ChangedBatch)

    with caplog.at_level(logging.INFO, logger="smg_grpc_servicer"):
        plugin.register()
        plugin.register()

    info_records = [r for r in caplog.records if r.levelno == logging.INFO]
    assert len(info_records) == 1
    core_mod = sys.modules["vllm.v1.engine.core"]
    engine_core_cls = getattr(core_mod, "EngineCore", None)
    if engine_core_cls is not None and hasattr(engine_core_cls, "reset_prefix_cache"):
        assert not getattr(engine_core_cls.reset_prefix_cache, "_smg_kv_flush_hook", False)


@pytest.mark.parametrize(
    "case",
    [
        "missing_scheduler",
        "missing_kv_cache_manager",
        "changed_take_events_signature",
        "non_list_rollback_queue",
        "missing_publisher",
        "changed_publish_signature",
        "connector_without_take_events",
    ],
)
def test_runtime_fallback_logs_once_at_info_and_leaves_queue_untouched(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    case: str,
) -> None:
    """Missing or incompatible runtime internals log once at INFO without draining the queue."""
    _, engine_core_cls = _install_fake_vllm(monkeypatch)
    assert engine_core_cls is not None
    plugin.register()

    scheduler = _FakeScheduler()
    engine = engine_core_cls(scheduler)

    if case == "missing_scheduler":

        class CoreWithoutScheduler:
            def reset_prefix_cache(self, *args: Any, **kwargs: Any) -> bool:
                return True

        _install_fake_vllm(monkeypatch, engine_core_cls=CoreWithoutScheduler)
        plugin.register()
        engine = CoreWithoutScheduler()
    elif case == "missing_kv_cache_manager":
        del scheduler.kv_cache_manager
        scheduler.reset_prefix_cache = lambda *_: True
    elif case == "changed_take_events_signature":
        scheduler.kv_cache_manager.take_events = lambda required_arg: []
    elif case == "non_list_rollback_queue":
        scheduler.kv_cache_manager.block_pool.kv_event_queue = collections.deque()  # type: ignore[assignment]
    elif case == "missing_publisher":
        scheduler.kv_event_publisher = None
    elif case == "changed_publish_signature":
        scheduler.kv_event_publisher.publish = lambda batch, extra: None
    elif case == "connector_without_take_events":
        scheduler.connector = types.SimpleNamespace(reset_cache=lambda: True)

    with caplog.at_level(logging.INFO, logger="smg_grpc_servicer"):
        assert engine.reset_prefix_cache() is True
        assert engine.reset_prefix_cache() is True

    info_records = [r for r in caplog.records if r.levelno == logging.INFO]
    assert len(info_records) == 1
    if case in (
        "changed_take_events_signature",
        "non_list_rollback_queue",
        "missing_publisher",
        "changed_publish_signature",
        "connector_without_take_events",
    ):
        assert list(scheduler.kv_cache_manager.block_pool.kv_event_queue) == [
            _AllBlocksCleared(),
            _AllBlocksCleared(),
        ]
