"""Tests for capturing per-rank KV cache capacity from vLLM's MPClient ready handshake."""

from __future__ import annotations

import argparse
import dataclasses
import importlib
import inspect
import logging
import os
import subprocess
import sys
import types
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace as NS
from typing import Any

import msgspec
import pytest
from smg_grpc_proto import vllm_engine_pb2 as pb
from smg_grpc_servicer.vllm import plugin, ready_capacity, scheduler_loads


@dataclasses.dataclass(slots=True)
class _FakeReadyResponse:
    """Matches vLLM's EngineCoreReadyResponse fields relevant to KV capacity."""

    data_parallel_rank: int
    kv_cache_size_tokens: int | None = None
    num_gpu_blocks: int = 0
    block_size: int = 16


@dataclasses.dataclass(slots=True)
class _LegacyReadyResponse:
    """Matches pre-0.27 EngineCoreReadyResponse before data_parallel_rank existed."""

    kv_cache_size_tokens: int | None = None
    num_gpu_blocks: int = 0


def _make_mp_client_class(ready_cls: type = _FakeReadyResponse, *, fail_on_apply: bool = False):
    class MPClient:
        def __init__(self, vllm_config: Any, engine_ranks_managed: list[int]) -> None:
            self.vllm_config = vllm_config
            self.engine_ranks_managed = list(engine_ranks_managed)

        def _apply_ready_response(self, payload: bytes) -> None:
            """Mirror upstream MPClient._apply_ready_response: first non-None scalar wins."""
            if fail_on_apply:
                raise AssertionError("DP engines reported different KV cache groups")
            if not payload:
                return
            response = msgspec.msgpack.decode(payload, type=ready_cls)
            cache = self.vllm_config.cache_config
            cache.num_gpu_blocks = (cache.num_gpu_blocks or 0) + response.num_gpu_blocks
            if getattr(cache, "kv_cache_size_tokens", None) is None:
                cache.kv_cache_size_tokens = response.kv_cache_size_tokens

    return MPClient


def _install_fake_vllm_core_client(
    monkeypatch: pytest.MonkeyPatch,
    *,
    mp_client_cls: Any = None,
    ready_cls: Any = _FakeReadyResponse,
    include_core_client: bool = True,
) -> tuple[types.ModuleType | None, type | None]:
    class FlexibleArgumentParser(argparse.ArgumentParser):
        pass

    for name in (
        "vllm",
        "vllm.utils",
        "vllm.utils.argparse_utils",
        "vllm.v1",
        "vllm.v1.engine",
    ):
        mod = types.ModuleType(name)
        mod.__path__ = []
        monkeypatch.setitem(sys.modules, name, mod)
    sys.modules["vllm.utils.argparse_utils"].FlexibleArgumentParser = FlexibleArgumentParser
    if ready_cls is not False:
        sys.modules["vllm.v1.engine"].EngineCoreReadyResponse = ready_cls

    if include_core_client:
        mod = types.ModuleType("vllm.v1.engine.core_client")
        mod.msgspec = msgspec
        cls = _make_mp_client_class(ready_cls) if mp_client_cls is None else mp_client_cls
        if cls is not False:
            mod.MPClient = cls
        if ready_cls is not False:
            mod.EngineCoreReadyResponse = ready_cls
        monkeypatch.setitem(sys.modules, "vllm.v1.engine.core_client", mod)
        return mod, cls if isinstance(cls, type) else None

    monkeypatch.delitem(sys.modules, "vllm.v1.engine.core_client", raising=False)
    return None, None


def _make_engine(client: Any, stats_by_rank: dict[int, Any]) -> Any:
    return NS(
        engine_core=client,
        vllm_config=client.vllm_config,
        logger_manager=NS(
            engine_indexes=list(client.engine_ranks_managed),
            stat_loggers=[NS(last_scheduler_stats_dict=stats_by_rank)],
        ),
    )


def _stats(running: int, usage: float) -> Any:
    return NS(
        num_running_reqs=running,
        num_waiting_reqs=0,
        num_skipped_waiting_reqs=0,
        kv_cache_usage=usage,
    )


@pytest.fixture(autouse=True)
def _clean_ready_capacity_state(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.setattr(ready_capacity, "_fallback_logged", set())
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


@pytest.mark.parametrize(
    "arrival_order",
    [
        pytest.param([(0, 1000), (1, 3000)], id="rank0_then_rank1"),
        pytest.param([(1, 3000), (0, 1000)], id="rank1_then_rank0"),
    ],
)
def test_apply_ready_response_captures_unequal_rank_capacities_for_poll_and_push(
    monkeypatch: pytest.MonkeyPatch,
    arrival_order: list[tuple[int, int]],
) -> None:
    """Upstream keeps only the first rank's scalar; the hook preserves every rank's capacity."""
    _, mp_cls = _install_fake_vllm_core_client(monkeypatch)
    assert mp_cls is not None
    assert ready_capacity.install_ready_capacity_hook() is True

    vllm_config = NS(
        cache_config=NS(kv_cache_size_tokens=None, num_gpu_blocks=None),
        scheduler_config=NS(max_num_seqs=64),
        parallel_config=NS(data_parallel_size=2),
    )
    client = mp_cls(vllm_config, [0, 1])
    for rank, cap in arrival_order:
        payload = msgspec.msgpack.encode(
            _FakeReadyResponse(data_parallel_rank=rank, kv_cache_size_tokens=cap, num_gpu_blocks=50)
        )
        client._apply_ready_response(payload)

    # Upstream vllm_config.cache_config kept only the first arrival's value.
    assert vllm_config.cache_config.kv_cache_size_tokens == arrival_order[0][1]

    eng = _make_engine(client, {0: _stats(1, 0.5), 1: _stats(2, 0.25)})
    polled = scheduler_loads.build_loads_response(eng, pb.GetLoadsRequest())
    assert [
        (load.dp_rank, load.max_total_num_tokens, load.num_used_tokens) for load in polled.loads
    ] == [
        (0, 1000, 500),
        (1, 3000, 750),
    ]

    for rank, expected_cap, expected_used in ((0, 1000, 500), (1, 3000, 750)):
        pinned = scheduler_loads.build_loads_response(eng, pb.GetLoadsRequest(dp_rank=rank))
        assert [(load.max_total_num_tokens, load.num_used_tokens) for load in pinned.loads] == [
            (expected_cap, expected_used)
        ]

    lookup = scheduler_loads.load_record_lookup(eng)
    assert (lookup(0).max_total_num_tokens, lookup(0).num_used_tokens) == (1000, 500)
    assert (lookup(1).max_total_num_tokens, lookup(1).num_used_tokens) == (3000, 750)


def test_servicer_push_methods_publish_unequal_per_rank_capacities(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """VllmEngineServicer._load_record and _load_snapshot agree on per-rank capacities."""
    import ast
    from types import MethodType

    from smg_grpc_proto.generated import common_pb2
    from smg_grpc_servicer import load_record as load_record_mod

    _, mp_cls = _install_fake_vllm_core_client(monkeypatch)
    assert mp_cls is not None
    assert ready_capacity.install_ready_capacity_hook() is True

    vllm_config = NS(
        cache_config=NS(kv_cache_size_tokens=None, num_gpu_blocks=None),
        scheduler_config=NS(max_num_seqs=64),
    )
    client = mp_cls(vllm_config, [0, 1])
    for rank, cap in ((0, 1000), (1, 4000)):
        client._apply_ready_response(
            msgspec.msgpack.encode(
                _FakeReadyResponse(data_parallel_rank=rank, kv_cache_size_tokens=cap)
            )
        )
    eng = _make_engine(client, {0: _stats(1, 0.5), 1: _stats(2, 0.25)})

    source = Path(__file__).parents[1] / "smg_grpc_servicer" / "vllm" / "servicer.py"
    wanted = {"_load_record", "_load_snapshot"}
    defs = [
        node
        for node in ast.walk(ast.parse(source.read_text()))
        if isinstance(node, ast.FunctionDef) and node.name in wanted
    ]
    namespace = {
        "common_pb2": common_pb2,
        "vllm_engine_pb2": pb,
        "dp_rank_mask": load_record_mod.dp_rank_mask,
        "engine_load_from": load_record_mod.engine_load_from,
        "stamp_dp_ranks": load_record_mod.stamp_dp_ranks,
        "build_loads_response": scheduler_loads.build_loads_response,
        "load_record_lookup": scheduler_loads.load_record_lookup,
        "managed_ranks": scheduler_loads.managed_ranks,
        "LoadSource": load_record_mod.LoadSource,
    }
    exec(compile(ast.Module(body=defs, type_ignores=[]), str(source), "exec"), namespace)

    servicer = NS(engine=eng, _loads=None)
    for name in wanted:
        setattr(servicer, name, MethodType(namespace[name], servicer))

    snapshot = servicer._load_snapshot()
    for rank, expected_cap, expected_used in ((0, 1000, 500), (1, 4000, 1000)):
        single = servicer._load_record(rank)
        batched = snapshot(rank)
        assert single == batched
        assert (single.max_total_num_tokens, single.num_used_tokens) == (
            expected_cap,
            expected_used,
        )


@pytest.mark.parametrize(
    "arrival_order",
    [
        pytest.param([(0, None), (1, 2000)], id="none_then_positive"),
        pytest.param([(1, 2000), (0, None)], id="positive_then_none"),
    ],
)
def test_rank_reporting_none_capacity_never_inherits_peer_scalar(
    monkeypatch: pytest.MonkeyPatch,
    arrival_order: list[tuple[int, int | None]],
) -> None:
    """When one rank sends kv_cache_size_tokens=None, it reports 0 even though cache_config has 2000."""
    _, mp_cls = _install_fake_vllm_core_client(monkeypatch)
    assert mp_cls is not None
    assert ready_capacity.install_ready_capacity_hook() is True

    vllm_config = NS(
        cache_config=NS(kv_cache_size_tokens=None, num_gpu_blocks=None),
        scheduler_config=NS(max_num_seqs=64),
        parallel_config=NS(data_parallel_size=2),
    )
    client = mp_cls(vllm_config, [0, 1])
    for rank, cap in arrival_order:
        client._apply_ready_response(
            msgspec.msgpack.encode(
                _FakeReadyResponse(data_parallel_rank=rank, kv_cache_size_tokens=cap)
            )
        )

    assert vllm_config.cache_config.kv_cache_size_tokens == 2000

    eng = _make_engine(client, {0: _stats(1, 0.5), 1: _stats(1, 0.5)})
    polled = scheduler_loads.build_loads_response(eng, pb.GetLoadsRequest())
    assert [
        (load.dp_rank, load.max_total_num_tokens, load.num_used_tokens) for load in polled.loads
    ] == [
        (0, 0, 0),
        (1, 2000, 1000),
    ]
    lookup = scheduler_loads.load_record_lookup(eng)
    assert (lookup(0).max_total_num_tokens, lookup(0).num_used_tokens) == (0, 0)
    assert (lookup(1).max_total_num_tokens, lookup(1).num_used_tokens) == (2000, 1000)


def test_elastic_ep_scale_up_records_new_and_updated_rank_capacities(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Subsequent ready responses (elastic EP scale-up) add new ranks and refresh existing ones."""
    _, mp_cls = _install_fake_vllm_core_client(monkeypatch)
    assert mp_cls is not None
    ready_capacity.install_ready_capacity_hook()

    vllm_config = NS(
        cache_config=NS(kv_cache_size_tokens=None, num_gpu_blocks=None),
        scheduler_config=NS(max_num_seqs=64),
    )
    client = mp_cls(vllm_config, [0, 1])
    client._apply_ready_response(
        msgspec.msgpack.encode(_FakeReadyResponse(data_parallel_rank=0, kv_cache_size_tokens=1000))
    )
    client._apply_ready_response(
        msgspec.msgpack.encode(_FakeReadyResponse(data_parallel_rank=1, kv_cache_size_tokens=2000))
    )
    # Elastic EP adds rank 2 and re-profiles rank 1.
    client.engine_ranks_managed.append(2)
    client._apply_ready_response(
        msgspec.msgpack.encode(_FakeReadyResponse(data_parallel_rank=2, kv_cache_size_tokens=4000))
    )
    client._apply_ready_response(
        msgspec.msgpack.encode(_FakeReadyResponse(data_parallel_rank=1, kv_cache_size_tokens=2400))
    )

    eng = _make_engine(client, {0: _stats(0, 0.5), 1: _stats(0, 0.5), 2: _stats(0, 0.5)})
    polled = scheduler_loads.build_loads_response(eng, pb.GetLoadsRequest())
    assert [load.max_total_num_tokens for load in polled.loads] == [1000, 2400, 4000]


def test_hook_wraps_once_and_preserves_signature_and_keyword_payload(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Repeated registration wraps MPClient._apply_ready_response once and accepts keyword payload."""
    _, mp_cls = _install_fake_vllm_core_client(monkeypatch)
    assert mp_cls is not None

    plugin.register()
    wrapped = mp_cls._apply_ready_response
    plugin.register()
    assert mp_cls._apply_ready_response is wrapped

    client = mp_cls(NS(cache_config=NS(kv_cache_size_tokens=None, num_gpu_blocks=None)), [0])
    assert list(inspect.signature(client._apply_ready_response).parameters) == ["payload"]
    client._apply_ready_response(
        payload=msgspec.msgpack.encode(
            _FakeReadyResponse(data_parallel_rank=0, kv_cache_size_tokens=1600)
        )
    )
    assert getattr(client, ready_capacity.READY_CAPACITY_ATTR) == {0: 1600}


def test_older_ready_response_without_dp_rank_falls_back_to_frontend_capacity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Pre-0.27 EngineCoreReadyResponse without data_parallel_rank leaves per-rank map absent."""
    _, mp_cls = _install_fake_vllm_core_client(monkeypatch, ready_cls=_LegacyReadyResponse)
    assert mp_cls is not None
    assert ready_capacity.install_ready_capacity_hook() is True

    vllm_config = NS(
        cache_config=NS(kv_cache_size_tokens=None, num_gpu_blocks=None),
        scheduler_config=NS(max_num_seqs=32),
    )
    client = mp_cls(vllm_config, [0, 1])
    client._apply_ready_response(
        msgspec.msgpack.encode(_LegacyReadyResponse(kv_cache_size_tokens=2048))
    )
    assert not hasattr(client, ready_capacity.READY_CAPACITY_ATTR)

    eng = _make_engine(client, {0: _stats(1, 0.5), 1: _stats(1, 0.25)})
    polled = scheduler_loads.build_loads_response(eng, pb.GetLoadsRequest())
    assert [load.max_total_num_tokens for load in polled.loads] == [2048, 2048]


def test_original_exception_propagates_without_recording_capacity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When upstream _apply_ready_response raises, nothing is recorded and the error propagates."""
    failing_cls = _make_mp_client_class(fail_on_apply=True)
    _install_fake_vllm_core_client(monkeypatch, mp_client_cls=failing_cls)
    assert ready_capacity.install_ready_capacity_hook() is True

    client = failing_cls(NS(cache_config=NS(kv_cache_size_tokens=None, num_gpu_blocks=None)), [0])
    payload = msgspec.msgpack.encode(
        _FakeReadyResponse(data_parallel_rank=0, kv_cache_size_tokens=1000)
    )
    with pytest.raises(AssertionError, match="different KV cache groups"):
        client._apply_ready_response(payload)
    assert not hasattr(client, ready_capacity.READY_CAPACITY_ATTR)


def test_empty_or_unparseable_payload_never_breaks_ready_handshake(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Empty payloads are ignored and unexpected decode failures log once without raising."""

    class LenientMPClient:
        def __init__(self) -> None:
            self.seen: list[Any] = []

        def _apply_ready_response(self, payload: bytes) -> None:
            self.seen.append(payload)

    _install_fake_vllm_core_client(monkeypatch, mp_client_cls=LenientMPClient)
    assert ready_capacity.install_ready_capacity_hook() is True

    client = LenientMPClient()
    with caplog.at_level(logging.WARNING, logger=ready_capacity.logger.name):
        client._apply_ready_response(b"")
        client._apply_ready_response(b"\xff\xffnot-valid-msgpack")
        client._apply_ready_response(b"\xff\xffstill-not-valid")
        client._apply_ready_response(object())  # type: ignore[arg-type]

    assert len(client.seen) == 4
    assert not hasattr(client, ready_capacity.READY_CAPACITY_ATTR)
    warnings = [r for r in caplog.records if "per-rank KV capacity capture failed" in r.message]
    assert len(warnings) == 2
    assert all(r.exc_info is not None for r in warnings)


def test_malformed_dp_rank_logs_warning_once_and_does_not_record(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A present but out-of-range data_parallel_rank warns once instead of failing silently."""
    _, mp_cls = _install_fake_vllm_core_client(monkeypatch)
    assert mp_cls is not None
    assert ready_capacity.install_ready_capacity_hook() is True

    vllm_config = NS(
        cache_config=NS(kv_cache_size_tokens=None, num_gpu_blocks=None),
        scheduler_config=NS(max_num_seqs=32),
    )
    client = mp_cls(vllm_config, [0])
    bad_payload = msgspec.msgpack.encode(
        _FakeReadyResponse(data_parallel_rank=-1, kv_cache_size_tokens=1000)
    )
    with caplog.at_level(logging.WARNING, logger=ready_capacity.logger.name):
        client._apply_ready_response(bad_payload)
        client._apply_ready_response(bad_payload)

    assert not hasattr(client, ready_capacity.READY_CAPACITY_ATTR)
    assert sum("invalid data_parallel_rank" in r.message for r in caplog.records) == 1


@pytest.mark.parametrize(
    ("mp_client_cls", "ready_cls"),
    [
        pytest.param(False, _FakeReadyResponse, id="missing_mp_client"),
        pytest.param(type("MPClient", (), {}), _FakeReadyResponse, id="missing_apply_method"),
        pytest.param(None, False, id="missing_ready_response_cls"),
    ],
)
def test_missing_core_client_symbols_log_once_and_return_false(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    mp_client_cls: Any,
    ready_cls: Any,
) -> None:
    """Incompatible vLLM layouts disable capture cleanly with one info log."""
    _install_fake_vllm_core_client(monkeypatch, mp_client_cls=mp_client_cls, ready_cls=ready_cls)
    with caplog.at_level(logging.INFO, logger=ready_capacity.logger.name):
        assert ready_capacity.install_ready_capacity_hook() is False
        assert ready_capacity.install_ready_capacity_hook() is False
    assert sum("per-rank KV capacity capture disabled" in r.message for r in caplog.records) == 1


def test_clients_keep_isolated_maps_and_accept_decoded_response_from_engine_module(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Two MPClient instances stay isolated, already-decoded responses are captured, and
    EngineCoreReadyResponse falls back to vllm.v1.engine when absent on core_client."""

    class DecodedPayloadClient:
        def _apply_ready_response(self, payload: Any) -> None:
            pass

    mod, _ = _install_fake_vllm_core_client(monkeypatch, mp_client_cls=DecodedPayloadClient)
    assert mod is not None
    delattr(mod, "EngineCoreReadyResponse")

    assert ready_capacity.install_ready_capacity_hook() is True
    client_a = DecodedPayloadClient()
    client_b = DecodedPayloadClient()
    client_a._apply_ready_response(
        _FakeReadyResponse(data_parallel_rank=0, kv_cache_size_tokens=1100)
    )
    client_b._apply_ready_response(
        _FakeReadyResponse(data_parallel_rank=0, kv_cache_size_tokens=2200)
    )
    assert getattr(client_a, ready_capacity.READY_CAPACITY_ATTR) == {0: 1100}
    assert getattr(client_b, ready_capacity.READY_CAPACITY_ATTR) == {0: 2200}


def test_servicer_module_installs_ready_capacity_hook_at_import_time() -> None:
    """servicer.py invokes install_ready_capacity_hook() at module top level so capture
    still works when VLLM_PLUGINS excludes smg-servicer."""
    import ast

    source = Path(__file__).parents[1] / "smg_grpc_servicer" / "vllm" / "servicer.py"
    tree = ast.parse(source.read_text())
    top_level_calls = [
        node.value.func.id
        for node in tree.body
        if isinstance(node, ast.Expr)
        and isinstance(node.value, ast.Call)
        and isinstance(node.value.func, ast.Name)
    ]
    assert "install_ready_capacity_hook" in top_level_calls


def test_hook_binds_the_installed_vllm(monkeypatch: pytest.MonkeyPatch) -> None:
    """Engine-gated check: the hook binds real vLLM's MPClient and EngineCoreReadyResponse."""
    import re

    vllm = pytest.importorskip("vllm")
    core_client = importlib.import_module("vllm.v1.engine.core_client")
    engine_mod = importlib.import_module("vllm.v1.engine")

    match = re.match(r"^\s*v?(\d+)\.(\d+)", str(getattr(vllm, "__version__", "") or ""))
    release = (int(match.group(1)), int(match.group(2))) if match is not None else None

    mp_client = getattr(core_client, "MPClient", None)
    apply_ready = getattr(mp_client, "_apply_ready_response", None)
    if release is not None and release < (0, 20) and not callable(apply_ready):
        assert ready_capacity.install_ready_capacity_hook() is False
        return

    assert callable(apply_ready), "expected MPClient._apply_ready_response on vLLM >= 0.20"
    original = getattr(apply_ready, "__wrapped__", apply_ready)
    monkeypatch.setattr(mp_client, "_apply_ready_response", original)
    assert ready_capacity.install_ready_capacity_hook() is True
    for cls_name in ("MPClient", "AsyncMPClient", "DPAsyncMPClient", "DPLBAsyncMPClient"):
        cls = getattr(core_client, cls_name, None)
        if cls is not None:
            assert getattr(cls._apply_ready_response, "_smg_ready_capacity_hook", False), cls_name

    assert "payload" in inspect.signature(mp_client._apply_ready_response).parameters
    if release is not None and release < (0, 27):
        return

    ready_cls = engine_mod.EngineCoreReadyResponse
    if dataclasses.is_dataclass(ready_cls):
        field_names = {f.name for f in dataclasses.fields(ready_cls)}
    else:
        field_names = set(getattr(ready_cls, "__struct_fields__", ()))
    assert {"data_parallel_rank", "kv_cache_size_tokens"} <= field_names


def _write_fake_vllm_tree(root: Path, *, core_client_prefix: str = "") -> None:
    (root / "vllm" / "utils").mkdir(parents=True)
    (root / "vllm" / "v1" / "engine").mkdir(parents=True)
    (root / "vllm" / "__init__.py").write_text("")
    (root / "vllm" / "utils" / "__init__.py").write_text("")
    (root / "vllm" / "utils" / "argparse_utils.py").write_text(
        "import argparse\nclass FlexibleArgumentParser(argparse.ArgumentParser): pass\n"
    )
    (root / "vllm" / "v1" / "__init__.py").write_text("")
    (root / "vllm" / "v1" / "engine" / "__init__.py").write_text(
        "import dataclasses\n"
        "@dataclasses.dataclass(slots=True)\n"
        "class EngineCoreReadyResponse:\n"
        "    data_parallel_rank: int\n"
        "    kv_cache_size_tokens: int | None = None\n"
    )
    (root / "vllm" / "v1" / "engine" / "core_client.py").write_text(
        f"{core_client_prefix}"
        "import msgspec\n"
        "from vllm.v1.engine import EngineCoreReadyResponse\n"
        "class MPClient:\n"
        "    def __init__(self, vllm_config):\n"
        "        self.vllm_config = vllm_config\n"
        "    def _apply_ready_response(self, payload: bytes) -> None:\n"
        "        if not payload:\n"
        "            return\n"
        "        response = msgspec.msgpack.decode(payload, type=EngineCoreReadyResponse)\n"
        "        cache = self.vllm_config.cache_config\n"
        "        if cache.kv_cache_size_tokens is None:\n"
        "            cache.kv_cache_size_tokens = response.kv_cache_size_tokens\n"
    )


def _subprocess_env() -> dict[str, str]:
    paths = [str(Path(__file__).resolve().parents[1])]
    proto_path = os.environ.get("SMG_GRPC_PROTO_PATH")
    if proto_path:
        paths.append(proto_path)
    existing = os.environ.get("PYTHONPATH")
    if existing:
        paths.append(existing)
    return {**os.environ, "PYTHONPATH": os.pathsep.join(paths)}


def test_deferred_import_wraps_core_client_without_eager_import(tmp_path: Path) -> None:
    """plugin.register() arms the hook without importing vllm.v1.engine.core_client eagerly."""
    _write_fake_vllm_tree(tmp_path)
    script = (
        "import sys, types, msgspec\n"
        f"sys.path.insert(0, {str(tmp_path)!r})\n"
        "from smg_grpc_servicer.vllm import plugin, ready_capacity\n"
        "plugin.register()\n"
        "assert 'vllm.v1.engine.core_client' not in sys.modules\n"
        "from vllm.v1.engine import EngineCoreReadyResponse\n"
        "from vllm.v1.engine.core_client import MPClient\n"
        "cfg = types.SimpleNamespace(cache_config=types.SimpleNamespace(kv_cache_size_tokens=None))\n"
        "client = MPClient(cfg)\n"
        "client._apply_ready_response(msgspec.msgpack.encode(EngineCoreReadyResponse(0, 1000)))\n"
        "client._apply_ready_response(msgspec.msgpack.encode(EngineCoreReadyResponse(1, 2500)))\n"
        "assert getattr(client, ready_capacity.READY_CAPACITY_ATTR) == {0: 1000, 1: 2500}\n"
        "print('OK')\n"
    )
    out = subprocess.run(
        [sys.executable, "-c", script],
        env=_subprocess_env(),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert out.returncode == 0, out.stderr[-1200:]
    assert out.stdout.strip() == "OK"


def test_mid_import_registration_wraps_core_client_after_init(tmp_path: Path) -> None:
    """Installing the hook mid-import still wraps MPClient once core_client finishes loading."""
    _write_fake_vllm_tree(
        tmp_path,
        core_client_prefix="from smg_grpc_servicer.vllm import plugin\nplugin.register()\n",
    )
    script = (
        "import sys, types, msgspec\n"
        f"sys.path.insert(0, {str(tmp_path)!r})\n"
        "from vllm.v1.engine import EngineCoreReadyResponse\n"
        "from vllm.v1.engine.core_client import MPClient\n"
        "assert type(sys.modules['vllm.v1.engine.core_client']) is types.ModuleType\n"
        "from smg_grpc_servicer.vllm import ready_capacity\n"
        "cfg = types.SimpleNamespace(cache_config=types.SimpleNamespace(kv_cache_size_tokens=None))\n"
        "client = MPClient(cfg)\n"
        "client._apply_ready_response(msgspec.msgpack.encode(EngineCoreReadyResponse(0, 1200)))\n"
        "client._apply_ready_response(msgspec.msgpack.encode(EngineCoreReadyResponse(1, 3400)))\n"
        "assert getattr(client, ready_capacity.READY_CAPACITY_ATTR) == {0: 1200, 1: 3400}\n"
        "print('OK')\n"
    )
    out = subprocess.run(
        [sys.executable, "-c", script],
        env=_subprocess_env(),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert out.returncode == 0, out.stderr[-1200:]
    assert out.stdout.strip() == "OK"
