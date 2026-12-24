"""The SGLang bridge's KV-event wiring: every DP rank's publisher goes through
the shared relay (its protocol has its own tests in ``test_kv_relay.py``)."""

import ast
import asyncio
from collections.abc import AsyncIterator
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("smg_grpc_proto")
grpc = pytest.importorskip("grpc")
pytest.importorskip("zmq")
pytest.importorskip("msgspec")
from smg_grpc_proto.generated import common_pb2  # noqa: E402
from smg_grpc_servicer.sglang import kv_events as transport  # noqa: E402

_SERVICER = Path(__file__).parents[1] / "smg_grpc_servicer" / "sglang" / "servicer.py"


def test_one_source_per_data_parallel_rank():
    config = SimpleNamespace(endpoint="tcp://*:5557", replay_endpoint="tcp://*:5558", topic="")
    assert transport.dp_rank_count(SimpleNamespace(dp_size=3)) == 3
    assert transport.dp_rank_count(SimpleNamespace(dp_size=None)) == 1
    assert transport.dp_rank_count(SimpleNamespace()) == 1
    sources = transport.sources(config, SimpleNamespace(dp_size=2))
    assert [(s.rank, s.endpoint, s.replay_endpoint) for s in sources] == [
        (0, "tcp://127.0.0.1:5557", "tcp://127.0.0.1:5558"),
        (1, "tcp://127.0.0.1:5558", "tcp://127.0.0.1:5559"),
    ]
    without_replay = transport.sources(
        SimpleNamespace(endpoint="tcp://*:6000"), SimpleNamespace(dp_size=1)
    )
    assert without_replay[0].replay_endpoint is None


def test_one_source_per_scheduler_on_either_release():
    """The engine's newer releases resolve --dp-size N --enable-dp-attention
    into attn_dp_size=N, dp_size=1: still N schedulers, N publishers (the
    engine runs one of the two widths at 1, so the product is its own
    num_dp_ranks); plain data parallelism on those releases carries
    attn_dp_size=1."""
    rewritten = SimpleNamespace(attn_dp_size=8, dp_size=1, enable_dp_attention=False)
    assert transport.dp_rank_count(rewritten) == 8
    pinned = SimpleNamespace(dp_size=8, enable_dp_attention=True)
    assert transport.dp_rank_count(pinned) == 8
    replicas = SimpleNamespace(dp_size=4, attn_dp_size=1, enable_dp_attention=False)
    assert transport.dp_rank_count(replicas) == 4
    config = SimpleNamespace(endpoint="tcp://*:5557", replay_endpoint="tcp://*:5558", topic="")
    sources = transport.sources(config, SimpleNamespace(attn_dp_size=3, dp_size=1))
    assert [(s.rank, s.endpoint, s.replay_endpoint) for s in sources] == [
        (0, "tcp://127.0.0.1:5557", "tcp://127.0.0.1:5558"),
        (1, "tcp://127.0.0.1:5558", "tcp://127.0.0.1:5559"),
        (2, "tcp://127.0.0.1:5559", "tcp://127.0.0.1:5560"),
    ]


def _subscribe_method(namespace):
    # The real RPC method without importing SGLang/torch.
    tree = ast.parse(_SERVICER.read_text())
    method = next(
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.AsyncFunctionDef) and node.name == "SubscribeKvEvents"
    )
    namespace.update({"AsyncIterator": AsyncIterator, "common_pb2": common_pb2, "grpc": grpc})
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(_SERVICER), "exec"), namespace)
    return namespace["SubscribeKvEvents"]


@pytest.mark.asyncio
async def test_servicer_hands_config_resolved_server_args_and_cursor_to_the_relay():
    calls = []

    async def fake_subscribe(
        config,
        server_args,
        start,
        context,
        *,
        load_source=None,
        load_records_before_first_batch=False,
        requested_incarnation=0,
    ):
        calls.append(
            (
                config,
                server_args,
                start,
                context,
                load_source,
                load_records_before_first_batch,
                requested_incarnation,
            )
        )
        yield common_pb2.KvEventBatch(sequence_number=1)

    def resolve(args):
        assert args is server_args
        return resolved

    method = _subscribe_method(
        {"subscribe_kv_events": fake_subscribe, "resolved_server_args": resolve}
    )
    config = SimpleNamespace(endpoint="tcp://*:5557", topic="kv")
    server_args = SimpleNamespace(dp_size=1)
    resolved = SimpleNamespace(dp_size=2)

    def load_record(dp_rank):
        return None

    servicer = SimpleNamespace(
        _kv_events_config=config, server_args=server_args, _load_source=lambda: load_record
    )
    context = SimpleNamespace()
    request = common_pb2.SubscribeKvEventsRequest(
        start_sequence_number=7,
        load_records_before_first_batch=True,
        publisher_incarnation=42,
    )
    batches = [batch async for batch in method(servicer, request, context)]
    assert [b.sequence_number for b in batches] == [1]
    # The servicer's load record rides the stream: its source goes to the relay.
    assert calls == [(config, resolved, 7, context, load_record, True, 42)]


@pytest.mark.asyncio
@pytest.mark.parametrize("has_kv_config", [False, True])
async def test_servicer_serves_loads_only_without_kv_events(has_kv_config):
    from smg_grpc_servicer import load_record as load_record_mod

    aborted = []
    delivered = 0

    class Context:
        def cancelled(self):
            return delivered >= 2

        async def send_initial_metadata(self, metadata):
            pass

        async def abort(self, code, message):
            aborted.append((code, message))
            raise asyncio.CancelledError

    async def fake_subscribe(
        config,
        server_args,
        start,
        context,
        *,
        load_source=None,
        load_records_before_first_batch=False,
        requested_incarnation=0,
    ):
        yield common_pb2.KvEventBatch(
            sequence_number=1,
            events=[common_pb2.KvCacheEvent(event_id=1, cleared=common_pb2.KvCacheCleared())],
        )

    method = _subscribe_method(
        {
            "subscribe_kv_events": fake_subscribe,
            "resolved_server_args": lambda args: args,
            "dp_rank_count": transport.dp_rank_count,
            "stream_load_records": load_record_mod.stream_load_records,
        }
    )

    def load_record(dp_rank):
        return common_pb2.EngineLoad(running_requests=dp_rank + 1, token_usage=0.5)

    config = SimpleNamespace(endpoint="tcp://*:5557", topic="kv") if has_kv_config else None
    servicer = SimpleNamespace(
        _kv_events_config=config,
        server_args=SimpleNamespace(dp_size=2),
        request_manager=SimpleNamespace(load_snapshot_reader=object()),
        _load_source=lambda: load_record,
    )
    request = common_pb2.SubscribeKvEventsRequest(loads_only=True)
    batches = []
    async for batch in method(servicer, request, Context()):
        delivered += 1
        batches.append(batch)

    assert aborted == []
    assert [(b.dp_rank, b.sequence_number, list(b.events)) for b in batches] == [
        (0, 0, []),
        (1, 0, []),
    ]
    assert all(b.load.load_only for b in batches)
    assert [b.load.running_requests for b in batches] == [1, 2]


@pytest.mark.asyncio
async def test_servicer_without_a_publisher_is_unimplemented():
    aborted = []

    class Context:
        async def abort(self, code, message):
            aborted.append((code, message))
            raise asyncio.CancelledError  # grpc's abort never returns

    method = _subscribe_method({"subscribe_kv_events": None})
    servicer = SimpleNamespace(_kv_events_config=None, server_args=SimpleNamespace(dp_size=1))
    with pytest.raises(asyncio.CancelledError):
        async for _ in method(servicer, common_pb2.SubscribeKvEventsRequest(), Context()):
            pass
    assert aborted[0][0] == grpc.StatusCode.UNIMPLEMENTED
    assert "--kv-events-config" in aborted[0][1]


@pytest.mark.asyncio
async def test_servicer_rejects_loads_only_without_snapshot_reader():
    from smg_grpc_servicer import load_record as load_record_mod

    aborted = []
    metadata_sent = []

    class Context:
        def cancelled(self):
            return True

        async def send_initial_metadata(self, metadata):
            metadata_sent.append(metadata)

        async def abort(self, code, message):
            aborted.append((code, message))
            raise asyncio.CancelledError

    method = _subscribe_method(
        {
            "resolved_server_args": lambda args: args,
            "dp_rank_count": transport.dp_rank_count,
            "stream_load_records": load_record_mod.stream_load_records,
        }
    )
    servicer = SimpleNamespace(
        _kv_events_config=None,
        server_args=SimpleNamespace(dp_size=2),
        request_manager=SimpleNamespace(),
        _load_source=lambda: lambda dp_rank: None,
    )
    with pytest.raises(asyncio.CancelledError):
        async for _ in method(
            servicer, common_pb2.SubscribeKvEventsRequest(loads_only=True), Context()
        ):
            pass

    assert metadata_sent == []
    assert aborted and aborted[0][0] == grpc.StatusCode.UNIMPLEMENTED


@pytest.mark.asyncio
async def test_subscribe_kv_events_forwards_load_records_before_first_batch(monkeypatch):
    seen = []

    async def fake_relay(sources, engine, start, context, **options):
        seen.append((sources, engine, start, context, options))
        yield common_pb2.KvEventBatch(sequence_number=1)

    monkeypatch.setattr(transport, "relay", fake_relay)
    config = SimpleNamespace(endpoint="tcp://*:5557", topic="kv")
    context = SimpleNamespace()
    batches = [
        batch
        async for batch in transport.subscribe_kv_events(
            config,
            SimpleNamespace(dp_size=1),
            3,
            context,
            load_records_before_first_batch=True,
            requested_incarnation=42,
        )
    ]
    assert [b.sequence_number for b in batches] == [1]
    assert seen[0][4]["load_records_before_first_batch"] is True
    assert seen[0][4]["requested_incarnation"] == 42


@pytest.mark.asyncio
async def test_load_tick_reads_sglang_snapshots_once_across_all_ranks():
    """One LoadRecorder tick across N DP ranks must call read_all() once and
    scan each snapshot once (O(N)), not once per rank (O(N^2))."""
    from types import MethodType

    from smg_grpc_servicer import load_record as load_record_mod
    from smg_grpc_servicer.sglang import loads as sglang_loads

    tree = ast.parse(_SERVICER.read_text())
    wanted = {"SubscribeKvEvents", "_load_record", "_load_snapshot", "_load_source"}
    defs = [
        node
        for node in ast.walk(tree)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name in wanted
    ]
    namespace = {
        "AsyncIterator": AsyncIterator,
        "common_pb2": common_pb2,
        "grpc": grpc,
        "resolved_server_args": lambda args: args,
        "dp_rank_count": transport.dp_rank_count,
        "dp_rank_mask": load_record_mod.dp_rank_mask,
        "stamp_dp_ranks": load_record_mod.stamp_dp_ranks,
        "stream_load_records": load_record_mod.stream_load_records,
        "load_record": sglang_loads.load_record,
        "load_record_lookup": getattr(sglang_loads, "load_record_lookup", None),
        "LoadSource": load_record_mod.LoadSource,
        "SnapshotLoadSource": getattr(load_record_mod, "SnapshotLoadSource", None),
    }
    exec(compile(ast.Module(body=defs, type_ignores=[]), str(_SERVICER), "exec"), namespace)

    num_ranks = 8
    published_ranks = [r for r in range(num_ranks) if r != 5]
    raw_snapshots = [
        SimpleNamespace(
            dp_rank=rank,
            num_running_reqs=rank + 1,
            num_waiting_reqs=rank,
            num_used_tokens=100 * (rank + 1),
            max_total_num_tokens=1000,
            token_usage=(rank + 1) / 10.0,
            gen_throughput=50.0 * (rank + 1),
            cache_hit_rate=0.25,
            utilization=(rank + 1) / 10.0,
            max_running_requests=32,
            num_waiting_uncached_tokens=10 * rank,
            memory=None,
            speculative=None,
            lora=None,
            disaggregation=None,
            queues=None,
        )
        for rank in published_ranks
    ]
    read_all_calls = 0
    items_iterated = 0

    def read_all():
        nonlocal read_all_calls

        def _iter():
            nonlocal items_iterated
            for snap in raw_snapshots:
                items_iterated += 1
                yield snap

        read_all_calls += 1
        return list(_iter())

    servicer = SimpleNamespace(
        _kv_events_config=None,
        server_args=SimpleNamespace(dp_size=num_ranks),
        request_manager=SimpleNamespace(load_snapshot_reader=SimpleNamespace(read_all=read_all)),
        _rank_count=lambda: num_ranks,
    )
    for name in ("_load_record", "_load_snapshot", "_load_source"):
        if name in namespace:
            setattr(servicer, name, MethodType(namespace[name], servicer))

    source = servicer._load_source() if hasattr(servicer, "_load_source") else servicer._load_record
    now = 100.0
    recorder = load_record_mod.LoadRecorder(
        source,
        load_tick=0.1,
        heartbeat_interval=1.0,
        heartbeat_backoff=5.0,
        records_before_first_batch=True,
        ranks=range(num_ranks),
        clock=lambda: now,
    )

    first_tick = recorder.heartbeats()
    tick1_reads, tick1_items = read_all_calls, items_iterated
    now += 0.1
    idle_tick = recorder.heartbeats()
    tick2_reads, tick2_items = read_all_calls - tick1_reads, items_iterated - tick1_items

    assert [b.dp_rank for b in first_tick] == published_ranks
    assert idle_tick == []
    assert tick1_reads == 1
    assert tick2_reads == 1
    assert tick1_items == len(published_ranks)
    assert tick2_items == len(published_ranks)

    # Record equivalence against single-rank _load_record() outside the sweep,
    # plus fixed-value assertions independent of both paths.
    for batch in first_tick:
        if "dp_rank_count" in batch.load.DESCRIPTOR.fields_by_name:
            assert batch.load.dp_rank_count == num_ranks
        if "dp_rank_mask" in batch.load.DESCRIPTOR.fields_by_name:
            assert batch.load.dp_rank_mask == (1 << num_ranks) - 1
        expected = servicer._load_record(batch.dp_rank)
        got = common_pb2.EngineLoad()
        got.CopyFrom(batch.load)
        got.ClearField("sample")
        got.ClearField("load_only")
        assert got == expected
    assert servicer._load_record(5) is None
    assert servicer._load_record(None) == servicer._load_record(0)

    # Single-rank _load_record(0) must stop at the first matching snapshot, not index every rank.
    inspected_ranks: list[int] = []

    class CountedSnapshot:
        def __init__(self, inner):
            self._inner = inner

        @property
        def dp_rank(self):
            inspected_ranks.append(self._inner.dp_rank)
            return self._inner.dp_rank

        def __getattr__(self, attr):
            return getattr(self._inner, attr)

    counted_snaps = [CountedSnapshot(s) for s in raw_snapshots]
    servicer.request_manager.load_snapshot_reader.read_all = lambda: counted_snaps
    single = servicer._load_record(0)
    assert single is not None and single.running_requests == 1
    assert set(inspected_ranks) == {0}
    servicer.request_manager.load_snapshot_reader.read_all = read_all

    # Verify SubscribeKvEvents(loads_only=True) wires the one-read-per-tick source.
    read_all_calls = 0
    delivered = 0

    class Context:
        def cancelled(self):
            return delivered >= len(published_ranks)

        async def send_initial_metadata(self, metadata):
            pass

        async def abort(self, code, message):
            raise AssertionError(f"unexpected abort: {code} {message}")

    streamed = []
    async for batch in namespace["SubscribeKvEvents"](
        servicer, common_pb2.SubscribeKvEventsRequest(loads_only=True), Context()
    ):
        delivered += 1
        streamed.append(batch)
    assert [b.dp_rank for b in streamed] == published_ranks
    assert read_all_calls == 1
