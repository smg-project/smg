"""Unit tests for vLLM KV-event conversion helpers (engine-free, no vLLM required).

Run with: pytest grpc_servicer/tests/test_vllm_kv_events.py -v
"""

import importlib.util
from pathlib import Path

import pytest

pytest.importorskip("smg_grpc_proto")

# Import the module directly to avoid pulling vllm via the package __init__.
_MODULE_PATH = Path(__file__).parents[1] / "smg_grpc_servicer" / "vllm" / "kv_events.py"
_spec = importlib.util.spec_from_file_location("vllm_kv_events", _MODULE_PATH)
kv_events = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(kv_events)


# --- Fake vLLM event objects (dispatch is by class name, so names matter) ---
class BlockStored:
    def __init__(self, block_hashes, parent_block_hash, token_ids, block_size, lora_id=None):
        self.block_hashes = block_hashes
        self.parent_block_hash = parent_block_hash
        self.token_ids = token_ids
        self.block_size = block_size
        self.lora_id = lora_id


class BlockRemoved:
    def __init__(self, block_hashes):
        self.block_hashes = block_hashes


class AllBlocksCleared:
    pass


class KVEventBatch:
    def __init__(self, ts, events, data_parallel_rank=None):
        self.ts = ts
        self.events = events
        self.data_parallel_rank = data_parallel_rank


class TestToInt64:
    def test_small_positive_unchanged(self):
        assert kv_events.to_int64(42) == 42

    def test_value_above_i64_max_wraps_to_negative(self):
        # 2**63 wraps to the minimum signed 64-bit value.
        assert kv_events.to_int64(2**63) == -(2**63)

    def test_full_256bit_hash_reduced_deterministically(self):
        h = 0xDEADBEEFCAFEBABE_1122334455667788  # 128-bit
        out = kv_events.to_int64(h)
        assert -(2**63) <= out < 2**63
        assert out == kv_events.to_int64(h)  # deterministic
        # Equals the low 64 bits, reinterpreted as signed.
        low = h & 0xFFFFFFFFFFFFFFFF
        assert out == (low - 2**64 if low >= 2**63 else low)

    def test_bytes_hash_interpreted_big_endian(self):
        assert kv_events.to_int64((1).to_bytes(8, "big")) == 1
        assert kv_events.to_int64(b"\x00" * 8) == 0

    def test_bytes_hash_wraps_to_int64_like_int_path(self):
        # bytes path must produce the same identity as the equivalent int.
        wide = 0xDEADBEEFCAFEBABE
        assert kv_events.to_int64(wide.to_bytes(8, "big")) == kv_events.to_int64(wide)
        assert kv_events.to_int64((2**63).to_bytes(8, "big")) == -(2**63)


class TestEndpointForRank:
    def test_bind_star_becomes_loopback(self):
        assert kv_events.endpoint_for_rank("tcp://*:5557", 0) == "tcp://127.0.0.1:5557"

    def test_rank_offsets_port(self):
        assert kv_events.endpoint_for_rank("tcp://*:5557", 3) == "tcp://127.0.0.1:5560"

    def test_explicit_host_preserved(self):
        assert kv_events.endpoint_for_rank("tcp://10.0.0.2:6000", 0) == "tcp://10.0.0.2:6000"

    def test_ipc_endpoint_passthrough(self):
        assert kv_events.endpoint_for_rank("ipc:///tmp/kv", 0) == "ipc:///tmp/kv"

    def test_portless_tcp_wildcard_no_crash(self):
        assert kv_events.endpoint_for_rank("tcp://*", 2) == "tcp://127.0.0.1"

    def test_zero_host_becomes_loopback(self):
        # 0.0.0.0 is not connectable on macOS/Windows; must rewrite to 127.0.0.1.
        assert kv_events.endpoint_for_rank("tcp://0.0.0.0:5557", 0) == "tcp://127.0.0.1:5557"
        assert kv_events.endpoint_for_rank("tcp://0.0.0.0:5557", 2) == "tcp://127.0.0.1:5559"


class TestResolveKvEventsConfig:
    class _Cfg:
        def __init__(self, enable, publisher, endpoint="tcp://*:5557", topic=""):
            self.enable_kv_cache_events = enable
            self.publisher = publisher
            self.endpoint = endpoint
            self.topic = topic

    class _Engine:
        def __init__(self, cfg):
            self.vllm_config = type("VC", (), {"kv_events_config": cfg})()

    def test_none_when_no_vllm_config(self):
        engine = type("E", (), {})()  # no vllm_config attr
        assert kv_events.resolve_kv_events_config(engine) is None

    def test_none_when_disabled(self):
        engine = self._Engine(self._Cfg(enable=False, publisher="zmq"))
        assert kv_events.resolve_kv_events_config(engine) is None

    def test_none_when_publisher_not_zmq(self):
        engine = self._Engine(self._Cfg(enable=True, publisher="null"))
        assert kv_events.resolve_kv_events_config(engine) is None

    def test_returns_cfg_when_enabled_zmq(self):
        cfg = self._Cfg(enable=True, publisher="zmq")
        engine = self._Engine(cfg)
        assert kv_events.resolve_kv_events_config(engine) is cfg


class TestConvertEvent:
    @pytest.mark.parametrize(
        "hashes,tokens,block_size",
        [
            ([4, 8, 10, 12], list(range(1, 13)), 2),  # Leading and interior holes.
            ([2, 6], list(range(1, 7)), 2),  # Interior hole.
            ([1, 2], [1, 2], 2),  # More hashes than token blocks.
            ([1], [1, 2, 3], 2),  # Partial token block.
            ([1], [], 0),
            ([1], [], -1),
        ],
    )
    def test_unaligned_store_is_skipped(self, hashes, tokens, block_size, caplog):
        ev = BlockStored(hashes, None, tokens, block_size)
        assert kv_events.convert_event(ev, event_id=7) is None
        assert "Skipping BlockStored" in caplog.text

    def test_block_stored_single_block(self):
        ev = BlockStored(
            block_hashes=[111], parent_block_hash=None, token_ids=[1, 2, 3, 4], block_size=4
        )
        out = kv_events.convert_event(ev, event_id=7)
        assert out.event_id == 7
        assert out.WhichOneof("data") == "stored"
        assert len(out.stored.blocks) == 1
        assert out.stored.blocks[0].block_hash == 111
        assert list(out.stored.blocks[0].token_ids) == [1, 2, 3, 4]
        assert out.stored.blocks[0].block_size == 4
        assert not out.stored.HasField("parent_block_hash")

    def test_block_stored_multi_block_slices_tokens(self):
        ev = BlockStored(
            block_hashes=[10, 20],
            parent_block_hash=9,
            token_ids=[1, 2, 3, 4, 5, 6, 7, 8],
            block_size=4,
        )
        out = kv_events.convert_event(ev, event_id=1)
        assert [b.block_hash for b in out.stored.blocks] == [10, 20]
        assert list(out.stored.blocks[0].token_ids) == [1, 2, 3, 4]
        assert list(out.stored.blocks[1].token_ids) == [5, 6, 7, 8]
        assert out.stored.parent_block_hash == 9

    def test_block_stored_with_lora(self):
        ev = BlockStored(
            block_hashes=[1], parent_block_hash=None, token_ids=[1, 2], block_size=2, lora_id=5
        )
        out = kv_events.convert_event(ev, event_id=1)
        assert out.stored.blocks[0].lora_id == 5

    def test_block_stored_wide_hashes_reduced_to_int64(self):
        ev = BlockStored(
            block_hashes=[2**63],
            parent_block_hash=2**63,
            token_ids=[1, 2],
            block_size=2,
            lora_id=2**63,
        )
        out = kv_events.convert_event(ev, event_id=1)
        assert out.stored.blocks[0].block_hash == -(2**63)
        assert out.stored.parent_block_hash == -(2**63)
        assert out.stored.blocks[0].lora_id == -(2**63)

    def test_block_stored_bytes_block_hash(self):
        ev = BlockStored(
            block_hashes=[(5).to_bytes(8, "big")],
            parent_block_hash=None,
            token_ids=[1, 2],
            block_size=2,
        )
        out = kv_events.convert_event(ev, event_id=1)
        assert out.stored.blocks[0].block_hash == 5

    def test_block_removed(self):
        out = kv_events.convert_event(BlockRemoved(block_hashes=[1, 2, 3]), event_id=2)
        assert out.WhichOneof("data") == "removed"
        assert list(out.removed.block_hashes) == [1, 2, 3]

    def test_all_blocks_cleared(self):
        out = kv_events.convert_event(AllBlocksCleared(), event_id=3)
        assert out.WhichOneof("data") == "cleared"

    def test_unknown_event_returns_none(self):
        class Mystery:
            pass

        assert kv_events.convert_event(Mystery(), event_id=4) is None


class TestConvertBatch:
    def test_skipped_store_preserves_batch_and_later_events(self):
        batch = KVEventBatch(
            ts=12.5,
            events=[
                BlockStored([4, 8, 10, 12], None, list(range(1, 13)), 2),
                BlockStored([14], None, [13, 14], 2),
            ],
            data_parallel_rank=2,
        )
        proto, next_id = kv_events.convert_batch(batch, seq_num=99, event_id_start=10)
        assert (proto.sequence_number, proto.timestamp, proto.dp_rank) == (99, 12.5, 2)
        assert [e.event_id for e in proto.events] == [12]
        assert next_id == 12
        block = proto.events[0].stored.blocks[0]
        assert (block.block_hash, list(block.token_ids), block.block_size) == (14, [13, 14], 2)

    def test_seq_timestamp_and_event_ids(self):
        batch = KVEventBatch(
            ts=12.5,
            events=[
                BlockStored(
                    block_hashes=[1], parent_block_hash=None, token_ids=[1, 2], block_size=2
                ),
                BlockRemoved(block_hashes=[1]),
            ],
        )
        proto, next_id = kv_events.convert_batch(batch, seq_num=99, event_id_start=0)
        assert proto.sequence_number == 99
        assert abs(proto.timestamp - 12.5) < 1e-9
        assert [e.event_id for e in proto.events] == [1, 2]
        assert next_id == 2
        assert not proto.HasField("dp_rank")

    def test_dp_rank_set_when_present(self):
        batch = KVEventBatch(ts=1.0, events=[], data_parallel_rank=2)
        proto, _ = kv_events.convert_batch(batch, seq_num=1, event_id_start=0)
        assert proto.dp_rank == 2

    def test_unknown_events_skipped_but_counter_advances(self):
        class Mystery:
            pass

        batch = KVEventBatch(ts=1.0, events=[Mystery(), BlockRemoved(block_hashes=[5])])
        proto, next_id = kv_events.convert_batch(batch, seq_num=1, event_id_start=10)
        # One event emitted (the BlockRemoved), but the id counter advanced past both.
        assert len(proto.events) == 1
        assert proto.events[0].event_id == 12
        assert next_id == 12


@pytest.mark.usefixtures("the_python_vllm_servicer_chosen")
class TestServicerWiring:
    def test_servicer_resolves_config_from_engine(self):
        pytest.importorskip("vllm")
        from smg_grpc_servicer.vllm.servicer import VllmEngineServicer

        class _Cfg:
            enable_kv_cache_events = True
            publisher = "zmq"
            endpoint = "tcp://*:5557"
            topic = ""

        class _Engine:
            vllm_config = type("VC", (), {"kv_events_config": _Cfg()})()

        servicer = VllmEngineServicer(_Engine(), start_time=0.0)
        assert servicer._kv_events_config is not None
        assert hasattr(servicer, "SubscribeKvEvents")


# --- The servicer hands its load record to the relay (no vLLM import) ---


def _subscribe_method(namespace):
    """The real ``SubscribeKvEvents`` method of the vLLM servicer, compiled on
    its own (the servicer module imports the engine)."""
    import ast
    from collections.abc import AsyncIterator

    import grpc
    from smg_grpc_proto.generated import common_pb2

    source_path = Path(__file__).parents[1] / "smg_grpc_servicer" / "vllm" / "servicer.py"
    tree = ast.parse(source_path.read_text())
    method = next(
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.AsyncFunctionDef) and node.name == "SubscribeKvEvents"
    )
    namespace.update({"AsyncIterator": AsyncIterator, "common_pb2": common_pb2, "grpc": grpc})
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(source_path), "exec"), namespace)
    return namespace["SubscribeKvEvents"]


@pytest.mark.asyncio
async def test_servicer_hands_its_load_record_to_the_relay():
    from types import SimpleNamespace

    from smg_grpc_proto.generated import common_pb2

    calls = []

    async def fake_relay(sources, engine, start, context, **options):
        calls.append((sources, engine, start, context, options))
        yield common_pb2.KvEventBatch(sequence_number=1)

    method = _subscribe_method(
        {
            "relay": fake_relay,
            "rank_sources_for": lambda config, engine: ["rank-0"],
            "Engine": SimpleNamespace(VLLM="vllm"),
        }
    )
    config = SimpleNamespace(endpoint="tcp://*:5557", topic="kv", hwm=None)

    def load_record(dp_rank):
        return None

    servicer = SimpleNamespace(
        _kv_events_config=config, engine=object(), _load_source=lambda: load_record
    )
    context = SimpleNamespace()
    request = common_pb2.SubscribeKvEventsRequest(
        start_sequence_number=0, load_records_before_first_batch=True
    )
    batches = [batch async for batch in method(servicer, request, context)]
    assert [b.sequence_number for b in batches] == [1]
    ((sources, engine, start, got_context, options),) = calls
    assert (sources, engine, start, got_context) == (["rank-0"], "vllm", 0, context)
    assert options["topic"] == "kv" and options["load_source"] is load_record
    assert options["load_records_before_first_batch"] is True


@pytest.mark.asyncio
@pytest.mark.parametrize("has_kv_config", [False, True])
async def test_servicer_serves_loads_only_without_kv_events(has_kv_config):
    import asyncio
    from types import SimpleNamespace

    from smg_grpc_proto.generated import common_pb2
    from smg_grpc_servicer import load_record as load_record_mod
    from smg_grpc_servicer.vllm import scheduler_loads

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

    async def fake_relay(sources, engine, start, context, **options):
        yield common_pb2.KvEventBatch(
            sequence_number=1,
            events=[common_pb2.KvCacheEvent(event_id=1, cleared=common_pb2.KvCacheCleared())],
        )

    method = _subscribe_method(
        {
            "relay": fake_relay,
            "rank_sources_for": lambda config, engine: ["rank-0"],
            "Engine": SimpleNamespace(VLLM="vllm"),
            "managed_ranks": scheduler_loads.managed_ranks,
            "supports_load_records": scheduler_loads.supports_load_records,
            "stream_load_records": load_record_mod.stream_load_records,
        }
    )

    def load_record(dp_rank):
        return common_pb2.EngineLoad(running_requests=dp_rank, token_usage=0.25)

    config = (
        SimpleNamespace(endpoint="tcp://*:5557", topic="kv", hwm=None) if has_kv_config else None
    )
    engine = SimpleNamespace(
        logger_manager=SimpleNamespace(
            stat_loggers=[SimpleNamespace(last_scheduler_stats_dict={})],
            engine_indexes=[4, 5],
        )
    )
    servicer = SimpleNamespace(
        _kv_events_config=config, engine=engine, _load_source=lambda: load_record
    )
    request = common_pb2.SubscribeKvEventsRequest(loads_only=True)
    batches = []
    async for batch in method(servicer, request, Context()):
        delivered += 1
        batches.append(batch)

    assert aborted == []
    assert [(b.dp_rank, b.sequence_number, list(b.events)) for b in batches] == [
        (4, 0, []),
        (5, 0, []),
    ]
    assert all(b.load.load_only for b in batches)
    assert [b.load.running_requests for b in batches] == [4, 5]


@pytest.mark.asyncio
async def test_servicer_rejects_loads_only_when_scheduler_stats_disabled():
    import asyncio
    from types import SimpleNamespace

    import grpc
    from smg_grpc_proto.generated import common_pb2
    from smg_grpc_servicer import load_record as load_record_mod
    from smg_grpc_servicer.vllm import scheduler_loads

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
            "managed_ranks": scheduler_loads.managed_ranks,
            "supports_load_records": scheduler_loads.supports_load_records,
            "stream_load_records": load_record_mod.stream_load_records,
        }
    )
    disabled_engine = SimpleNamespace(
        logger_manager=None,
        vllm_config=SimpleNamespace(parallel_config=SimpleNamespace(data_parallel_size=1)),
    )
    servicer = SimpleNamespace(
        _kv_events_config=None,
        engine=disabled_engine,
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
async def test_servicer_retries_loads_only_when_snapshot_temporarily_unavailable():
    from types import SimpleNamespace

    from smg_grpc_proto.generated import common_pb2
    from smg_grpc_servicer import load_record as load_record_mod
    from smg_grpc_servicer.vllm import scheduler_loads

    metadata_sent = []
    delivered = 0
    calls = 0

    class Context:
        def cancelled(self):
            return delivered >= 1

        async def send_initial_metadata(self, metadata):
            metadata_sent.append(metadata)

        async def abort(self, code, message):
            raise AssertionError(f"unexpected abort: {code} {message}")

    def fast_stream(*args, **kwargs):
        return load_record_mod.stream_load_records(*args, load_tick=0.005, **kwargs)

    method = _subscribe_method(
        {
            "managed_ranks": scheduler_loads.managed_ranks,
            "supports_load_records": scheduler_loads.supports_load_records,
            "stream_load_records": fast_stream,
        }
    )
    empty_engine = SimpleNamespace(
        logger_manager=SimpleNamespace(
            stat_loggers=[SimpleNamespace(last_scheduler_stats=None, aggregated=False)],
            engine_indexes=[0],
        ),
    )

    def load_record(dp_rank):
        nonlocal calls
        calls += 1
        if calls == 1:
            return None
        return common_pb2.EngineLoad(running_requests=3, token_usage=0.25)

    servicer = SimpleNamespace(
        _kv_events_config=None, engine=empty_engine, _load_source=lambda: load_record
    )
    batches = []
    async for batch in method(
        servicer, common_pb2.SubscribeKvEventsRequest(loads_only=True), Context()
    ):
        delivered += 1
        batches.append(batch)

    assert metadata_sent == [()]
    assert calls >= 2
    assert [(b.dp_rank, b.sequence_number, b.load.running_requests) for b in batches] == [(0, 0, 3)]


# --- The servicer's record is the batch's rank's own (no vLLM import) ---


def _servicer_over(stat_logger, managed=(0,)):
    """Bind the real push method without importing the optional vLLM engine."""
    import ast
    from types import MethodType, SimpleNamespace

    from smg_grpc_proto import vllm_engine_pb2
    from smg_grpc_proto.generated import common_pb2
    from smg_grpc_servicer.load_record import dp_rank_mask, engine_load_from, stamp_dp_ranks
    from smg_grpc_servicer.vllm.loads import LoadTracker
    from smg_grpc_servicer.vllm.scheduler_loads import build_loads_response, managed_ranks

    source = Path(__file__).parents[1] / "smg_grpc_servicer" / "vllm" / "servicer.py"
    method = next(
        node
        for node in ast.walk(ast.parse(source.read_text()))
        if isinstance(node, ast.FunctionDef) and node.name == "_load_record"
    )
    namespace = dict(
        common_pb2=common_pb2,
        vllm_engine_pb2=vllm_engine_pb2,
        dp_rank_mask=dp_rank_mask,
        engine_load_from=engine_load_from,
        stamp_dp_ranks=stamp_dp_ranks,
        build_loads_response=build_loads_response,
        managed_ranks=managed_ranks,
    )
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(source), "exec"), namespace)
    engine = SimpleNamespace(
        logger_manager=SimpleNamespace(stat_loggers=[stat_logger], engine_indexes=managed),
        vllm_config=SimpleNamespace(
            cache_config=SimpleNamespace(kv_cache_size_tokens=8000),
            scheduler_config=SimpleNamespace(max_num_seqs=32),
        ),
    )
    servicer = SimpleNamespace(engine=engine, _loads=LoadTracker())
    servicer._load_record = MethodType(namespace["_load_record"], servicer)
    return servicer


def _stats(running, waiting, usage):
    """Build an engine-free scheduler snapshot."""
    from types import SimpleNamespace

    return SimpleNamespace(num_running_reqs=running, num_waiting_reqs=waiting, kv_cache_usage=usage)


@pytest.mark.parametrize("shape", ["aggregated_logger", "per_engine_loggers"])
def test_pushed_loads_match_polled_loads_for_each_global_rank(shape):
    """Push and poll share global ranks, runnable queues and rank-local estimates."""
    from types import SimpleNamespace

    from smg_grpc_proto import vllm_engine_pb2
    from smg_grpc_servicer.load_record import engine_load_from
    from smg_grpc_servicer.vllm.scheduler_loads import build_loads_response, load_record_lookup

    stats = {4: _stats(3, 2, 0.25), 5: _stats(5, 1, 0.5)}
    stats[5].num_skipped_waiting_reqs = 2
    if shape == "aggregated_logger":
        logger = SimpleNamespace(last_scheduler_stats_dict=stats)
    else:
        logger = SimpleNamespace(
            per_engine_stat_loggers={
                rank: SimpleNamespace(last_scheduler_stats=value) for rank, value in stats.items()
            }
        )
    servicer = _servicer_over(logger, managed=(4, 5))
    servicer._loads.submitted("a", 100, rank=4)
    servicer._loads.submitted("b", 300, rank=5)
    response = build_loads_response(
        servicer.engine, vllm_engine_pb2.GetLoadsRequest(), trackers=servicer._loads
    )
    lookup = load_record_lookup(servicer.engine, trackers=servicer._loads)
    for load in response.loads:
        expected = engine_load_from(load, queued_token_work=True)
        if "dp_rank_count" in expected.DESCRIPTOR.fields_by_name:
            expected.dp_rank_count = response.dp_rank_count
        if "dp_rank_mask" in expected.DESCRIPTOR.fields_by_name:
            expected.dp_rank_mask = (1 << 4) | (1 << 5)
        assert servicer._load_record(load.dp_rank) == expected
        assert lookup(load.dp_rank) == expected
    assert servicer._load_record(4).waiting_requests == 2
    assert servicer._load_record(5).waiting_requests == 1
    assert servicer._load_record(4).waiting_uncached_tokens == 100
    assert servicer._load_record(5).waiting_uncached_tokens == 300
    assert servicer._load_record(None) is None
    assert servicer._load_record(0) is None

    # Any managed rank >= 64 omits dp_rank_mask while preserving dp_rank_count.
    high_servicer = _servicer_over(
        SimpleNamespace(last_scheduler_stats_dict={0: _stats(1, 0, 0.1), 64: _stats(2, 0, 0.2)}),
        managed=(0, 64),
    )
    high_lookup = load_record_lookup(high_servicer.engine, trackers=high_servicer._loads)
    for high_rec in (high_servicer._load_record(0), high_lookup(0)):
        assert high_rec is not None
        if "dp_rank_count" in high_rec.DESCRIPTOR.fields_by_name:
            assert high_rec.dp_rank_count == 2
        if "dp_rank_mask" in high_rec.DESCRIPTOR.fields_by_name:
            assert not high_rec.HasField("dp_rank_mask")


@pytest.mark.parametrize("stats", [None, _stats(1, 0, float("nan"))])
def test_missing_or_invalid_push_snapshot_is_not_idle(stats):
    """Unavailable telemetry must never synthesize an idle pushed record."""
    from types import SimpleNamespace

    servicer = _servicer_over(SimpleNamespace(last_scheduler_stats=stats))
    assert servicer._load_record(None) is None
    assert servicer._load_record(0) is None


def test_single_rank_push_can_attribute_an_unnamed_batch():
    """An unnamed batch is unambiguous on a single nonzero managed rank."""
    from types import SimpleNamespace

    servicer = _servicer_over(SimpleNamespace(last_scheduler_stats=_stats(3, 2, 0.25)), (5,))
    assert servicer._load_record(None) == servicer._load_record(5)
    assert servicer._load_record(5).running_requests == 3
    assert servicer._load_record(0) is None


def test_multi_rank_push_rejects_scalar_aggregate():
    """A scalar frontend aggregate cannot describe either managed DP rank."""
    from types import SimpleNamespace

    servicer = _servicer_over(SimpleNamespace(last_scheduler_stats=_stats(3, 2, 0.25)), (4, 5))
    assert servicer._load_record(4) is None
    assert servicer._load_record(5) is None


def _routing_methods():
    """Compile upstream request-rank readers without importing vLLM."""
    import ast

    from smg_grpc_servicer.vllm.config_view import EngineConfigView

    source = Path(__file__).parents[1] / "smg_grpc_servicer" / "vllm" / "servicer.py"
    wanted = {"_managed_ranks", "_first_rank", "_rank_in_flight", "_routed_rank", "_request_rank"}
    defs = [
        node
        for node in ast.walk(ast.parse(source.read_text()))
        if isinstance(node, ast.FunctionDef) and node.name in wanted
    ]
    assert {node.name for node in defs} == wanted
    namespace = {"EngineConfigView": EngineConfigView}
    exec(compile(ast.Module(body=defs, type_ignores=[]), str(source), "exec"), namespace)
    return namespace


def test_a_request_is_credited_to_the_rank_the_engine_routed_it_to():
    """The rank of a request, for the tracker: the engine client's own
    in-flight table, keyed by the engine's internal request id (the output
    processor maps the caller's id to it) and valued with the two-byte
    identity that is the rank; else the pin the request named; else the
    servicer's first rank."""
    from types import SimpleNamespace

    namespace = _routing_methods()
    request_rank, routed_rank = namespace["_request_rank"], namespace["_routed_rank"]
    engine = SimpleNamespace(
        engine_core=SimpleNamespace(
            reqs_in_flight={"routed-ab12cd34": (1).to_bytes(2, "little")},
            engine_ranks_managed=[0, 1],
        ),
        output_processor=SimpleNamespace(external_req_ids={"routed": ["routed-ab12cd34"]}),
    )
    assert request_rank(engine, "routed", None) == 1
    # The table wins over the pin (the client lists a pinned request too).
    assert request_rank(engine, "routed", 0) == 1
    # The caller's id is not a key of the table: the map is what finds it.
    engine.output_processor.external_req_ids = {}
    assert request_rank(engine, "routed", None) == 0
    # A request the table no longer lists: the pin, else the first rank.
    assert request_rank(engine, "finished", 1) == 1
    assert request_rank(engine, "finished", None) == 0
    # Each choice of an n > 1 request is routed on its own; its id starts
    # with its index.
    engine.output_processor.external_req_ids = {"fan": ["0_fan-ab12cd34", "1_fan-ab12cd34"]}
    engine.engine_core.reqs_in_flight = {
        "0_fan-ab12cd34": (0).to_bytes(2, "little"),
        "1_fan-ab12cd34": (1).to_bytes(2, "little"),
    }
    assert (request_rank(engine, "fan", None, 0), request_rank(engine, "fan", None, 1)) == (0, 1)
    # A choice already retired reads as its sibling's rank rather than none.
    del engine.engine_core.reqs_in_flight["0_fan-ab12cd34"]
    assert request_rank(engine, "fan", None, 0) == 1
    # A request the engine has retired from both tables (a non-streamed
    # request's only output is its last): what the tracker learned while
    # it was queued, before the pin and the first rank.
    engine.engine_core.reqs_in_flight = {}
    engine.output_processor.external_req_ids = {}
    assert request_rank(engine, "gone", None, 0, remembered=1) == 1
    assert request_rank(engine, "gone", 0, 0, remembered=1) == 1
    assert request_rank(engine, "gone", None, 0) == 0
    # Not routed yet: its queued prompt counts nowhere; a client without a
    # table (one engine) routes everything to the first rank.
    assert routed_rank(engine, "pending") is None
    one_engine = SimpleNamespace(engine_core=SimpleNamespace())
    assert routed_rank(one_engine, "r") == 0
    assert request_rank(one_engine, "r", None) == 0
    # A pin cannot name another rank on a client with one engine.
    assert request_rank(SimpleNamespace(), "r", 3) == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("shape", ["aggregated_logger", "per_engine_loggers"])
async def test_load_tick_collects_vllm_stats_once_across_all_ranks(shape):
    """One LoadRecorder tick across N managed DP ranks must read each rank's
    scheduler stats once (O(N)), not once per rank per call (O(N^2))."""
    import ast
    from collections.abc import AsyncIterator, Mapping
    from types import MethodType, SimpleNamespace

    import grpc
    from smg_grpc_proto import vllm_engine_pb2
    from smg_grpc_proto.generated import common_pb2
    from smg_grpc_servicer import load_record as load_record_mod
    from smg_grpc_servicer.vllm import scheduler_loads
    from smg_grpc_servicer.vllm.loads import LoadTracker

    class CountingMapping(Mapping):
        def __init__(self, data):
            self._data = dict(data)
            self.lookups = 0

        def __getitem__(self, key):
            self.lookups += 1
            return self._data[key]

        def __iter__(self):
            return iter(self._data)

        def __len__(self):
            return len(self._data)

    source_path = Path(__file__).parents[1] / "smg_grpc_servicer" / "vllm" / "servicer.py"
    tree = ast.parse(source_path.read_text())
    wanted = {"SubscribeKvEvents", "_load_record", "_load_snapshot", "_load_source"}
    defs = [
        node
        for node in ast.walk(tree)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name in wanted
    ]
    namespace = {
        "AsyncIterator": AsyncIterator,
        "common_pb2": common_pb2,
        "vllm_engine_pb2": vllm_engine_pb2,
        "grpc": grpc,
        "dp_rank_mask": load_record_mod.dp_rank_mask,
        "engine_load_from": load_record_mod.engine_load_from,
        "stamp_dp_ranks": load_record_mod.stamp_dp_ranks,
        "build_loads_response": scheduler_loads.build_loads_response,
        "load_record_lookup": scheduler_loads.load_record_lookup,
        "managed_ranks": scheduler_loads.managed_ranks,
        "supports_load_records": scheduler_loads.supports_load_records,
        "stream_load_records": load_record_mod.stream_load_records,
        "LoadSource": load_record_mod.LoadSource,
        "SnapshotLoadSource": getattr(load_record_mod, "SnapshotLoadSource", None),
    }
    exec(compile(ast.Module(body=defs, type_ignores=[]), str(source_path), "exec"), namespace)

    managed = tuple(range(8))
    raw_stats = {rank: _stats(rank + 1, rank, (rank + 1) / 10.0) for rank in managed}
    raw_stats[4].num_skipped_waiting_reqs = 2
    raw_stats[6] = _stats(1, 0, float("nan"))  # invalid stats must still be omitted
    valid_ranks = [r for r in managed if r != 6]

    stats_reads = 0

    class CountingStatsLogger:
        def __init__(self, value):
            self._value = value

        @property
        def last_scheduler_stats(self):
            nonlocal stats_reads
            stats_reads += 1
            return self._value

    if shape == "aggregated_logger":
        counted = CountingMapping(raw_stats)
        stat_logger = SimpleNamespace(last_scheduler_stats_dict=counted)
    else:
        counted = CountingMapping(
            {rank: CountingStatsLogger(val) for rank, val in raw_stats.items()}
        )
        stat_logger = SimpleNamespace(per_engine_stat_loggers=counted)

    engine = SimpleNamespace(
        logger_manager=SimpleNamespace(stat_loggers=[stat_logger], engine_indexes=list(managed)),
        vllm_config=SimpleNamespace(
            cache_config=SimpleNamespace(kv_cache_size_tokens=8000),
            scheduler_config=SimpleNamespace(max_num_seqs=32),
        ),
    )
    tracker = LoadTracker()
    tracker.submitted("req-4", 250, rank=4)
    servicer = SimpleNamespace(_kv_events_config=None, engine=engine, _loads=tracker)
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
        ranks=lambda: scheduler_loads.managed_ranks(engine),
        clock=lambda: now,
    )

    first_tick = recorder.heartbeats()
    tick1_lookups = counted.lookups
    tick1_stats_reads = stats_reads
    now += 0.1
    idle_tick = recorder.heartbeats()
    tick2_lookups = counted.lookups - tick1_lookups
    tick2_stats_reads = stats_reads - tick1_stats_reads

    assert [b.dp_rank for b in first_tick] == valid_ranks
    assert idle_tick == []
    assert tick1_lookups <= len(managed)
    assert tick2_lookups <= len(managed)
    if shape == "per_engine_loggers":
        assert tick1_stats_reads == len(managed)
        assert tick2_stats_reads == len(managed)

    # Record equivalence against single-rank _load_record() outside the sweep.
    for batch in first_tick:
        expected = servicer._load_record(batch.dp_rank)
        got = common_pb2.EngineLoad()
        got.CopyFrom(batch.load)
        got.ClearField("sample")
        got.ClearField("load_only")
        assert got == expected
    assert servicer._load_record(6) is None
    assert servicer._load_record(None) is None
    assert servicer._load_record(99) is None

    # Verify SubscribeKvEvents(loads_only=True) wires the one-read-per-tick source.
    delivered = 0

    class Context:
        def cancelled(self):
            return delivered >= len(valid_ranks)

        async def send_initial_metadata(self, metadata):
            nonlocal stats_reads
            counted.lookups = 0
            stats_reads = 0

        async def abort(self, code, message):
            raise AssertionError(f"unexpected abort: {code} {message}")

    streamed = []
    async for batch in namespace["SubscribeKvEvents"](
        servicer, common_pb2.SubscribeKvEventsRequest(loads_only=True), Context()
    ):
        delivered += 1
        streamed.append(batch)
    assert [b.dp_rank for b in streamed] == valid_ranks
    assert counted.lookups <= len(managed)
    if shape == "per_engine_loggers":
        assert stats_reads == len(managed)


def test_vllm_snapshot_conversion_failure_on_one_rank_preserves_siblings_and_avoids_flapping(
    caplog,
    monkeypatch,
):
    """One vLLM rank failing protobuf conversion during a tick must not drop
    healthy sibling ranks or make stamped relay ranks flap warning/recovery logs."""
    import ast
    import logging
    from types import MethodType, SimpleNamespace

    from smg_grpc_proto import vllm_engine_pb2
    from smg_grpc_proto.generated import common_pb2
    from smg_grpc_servicer import load_record as load_record_mod
    from smg_grpc_servicer.vllm import scheduler_loads
    from smg_grpc_servicer.vllm.loads import LoadTracker

    source_path = Path(__file__).parents[1] / "smg_grpc_servicer" / "vllm" / "servicer.py"
    tree = ast.parse(source_path.read_text())
    wanted = {"_load_record", "_load_snapshot", "_load_source"}
    defs = [
        node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef) and node.name in wanted
    ]
    namespace = {
        "common_pb2": common_pb2,
        "vllm_engine_pb2": vllm_engine_pb2,
        "dp_rank_mask": load_record_mod.dp_rank_mask,
        "engine_load_from": load_record_mod.engine_load_from,
        "stamp_dp_ranks": load_record_mod.stamp_dp_ranks,
        "build_loads_response": scheduler_loads.build_loads_response,
        "load_record_lookup": getattr(scheduler_loads, "load_record_lookup", None),
        "managed_ranks": scheduler_loads.managed_ranks,
        "LoadSource": load_record_mod.LoadSource,
        "SnapshotLoadSource": load_record_mod.SnapshotLoadSource,
    }
    exec(compile(ast.Module(body=defs, type_ignores=[]), str(source_path), "exec"), namespace)

    managed = (0, 1, 2)
    raw_stats = {
        0: _stats(2, 0, 0.2),
        1: _stats(1, 1, 0.5),
        2: _stats(3, 0, 0.3),
    }
    engine = SimpleNamespace(
        logger_manager=SimpleNamespace(
            stat_loggers=[SimpleNamespace(last_scheduler_stats_dict=raw_stats)],
            engine_indexes=list(managed),
        ),
        vllm_config=SimpleNamespace(
            cache_config=SimpleNamespace(kv_cache_size_tokens=8000),
            scheduler_config=SimpleNamespace(max_num_seqs=32),
        ),
    )

    class RankOneEstimateFails(LoadTracker):
        """Rank 1's load cannot be converted; ranks 0 and 2 can."""

        def estimate(self, num_waiting_reqs, *, rank, now=None):
            if rank == 1:
                raise ValueError("rank 1 load cannot be converted")
            return super().estimate(num_waiting_reqs, rank=rank, now=now)

    tracker = RankOneEstimateFails()

    servicer = SimpleNamespace(engine=engine, _loads=tracker)
    for name in wanted:
        setattr(servicer, name, MethodType(namespace[name], servicer))

    now = 100.0
    recorder = load_record_mod.LoadRecorder(
        servicer._load_source(),
        load_tick=0.1,
        heartbeat_interval=1.0,
        heartbeat_backoff=5.0,
        records_before_first_batch=True,
        ranks=lambda: scheduler_loads.managed_ranks(engine),
        clock=lambda: now,
    )

    monkeypatch.setattr(logging.getLogger("smg_grpc_servicer"), "propagate", True)
    with caplog.at_level(logging.INFO, logger=load_record_mod.logger.name):
        first_tick = recorder.heartbeats()
        stamped = recorder.stamp(common_pb2.KvEventBatch(sequence_number=1, dp_rank=0))
        now += 1.0
        second_tick = recorder.heartbeats()

    assert [b.dp_rank for b in first_tick] == [0, 2]
    assert [b.dp_rank for b in second_tick] == [0, 2]
    assert stamped.HasField("load")
    assert stamped.load.running_requests == 2

    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    infos = [r.getMessage() for r in caplog.records if r.levelno == logging.INFO]
    assert len(warnings) == 1
    assert "rank 1" in warnings[0]
    assert infos == []


def test_pushed_vllm_records_carry_active_token_usage():
    """Pushed vLLM EngineLoad records populate active_token_usage across idle, pull, and busy."""
    from types import SimpleNamespace

    from smg_grpc_proto import vllm_engine_pb2
    from smg_grpc_servicer.vllm.scheduler_loads import load_record_lookup

    has_active = "active_token_usage" in vllm_engine_pb2.SchedulerLoad.DESCRIPTOR.fields_by_name
    raw = {0: _stats(0, 0, 0.0), 1: _stats(0, 1, 0.25), 2: _stats(3, 0, 0.5)}
    servicer = _servicer_over(SimpleNamespace(last_scheduler_stats_dict=raw), managed=(0, 1, 2))
    lookup = load_record_lookup(servicer.engine, trackers=servicer._loads)
    for rank, expected in ((0, 0.0), (1, 0.25), (2, 0.5)):
        for record in (servicer._load_record(rank), lookup(rank)):
            assert record is not None
            if has_active:
                assert record.HasField("active_token_usage")
                assert record.active_token_usage == expected
            elif "active_token_usage" in record.DESCRIPTOR.fields_by_name:
                assert not record.HasField("active_token_usage")
