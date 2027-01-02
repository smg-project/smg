"""The load record the KV-event stream carries (``smg_grpc_servicer.load_record``):
the conversion from each engine's ``GetLoads`` message and the recorder that
numbers and paces one stream's records as the Rust servicer's relay does. No
engine needed."""

from __future__ import annotations

import logging

import pytest

pytest.importorskip("smg_grpc_proto")

from smg_grpc_proto import (  # noqa: E402
    sglang_scheduler_pb2,
    tokenspeed_scheduler_pb2,
    vllm_engine_pb2,
)
from smg_grpc_proto.generated import common_pb2  # noqa: E402
from smg_grpc_servicer import load_record  # noqa: E402


def _record(**fields) -> common_pb2.EngineLoad:
    return common_pb2.EngineLoad(**fields)


class Clock:
    def __init__(self):
        self.now = 100.0

    def __call__(self):
        return self.now


# ---------------------------------------------------------------------------
# engine_load_from: the record from each engine's GetLoads message
# ---------------------------------------------------------------------------


def test_the_vllm_report_gives_the_core_the_hit_rate_and_the_token_counts():
    load = vllm_engine_pb2.SchedulerLoad(
        num_running_reqs=3,
        num_waiting_reqs=2,
        num_total_reqs=5,
        num_used_tokens=4_096,
        max_total_num_tokens=65_536,
        token_usage=0.0625,
        gen_throughput=410.5,
        cache_hit_rate=0.3,
        utilization=0.0625,
        max_running_requests=256,
        num_waiting_uncached_tokens=1_500,
    )
    record = load_record.engine_load_from(load, queued_token_work=True)
    assert (record.running_requests, record.waiting_requests) == (3, 2)
    assert (record.token_usage, record.gen_throughput) == (0.0625, 410.5)
    assert record.max_running_requests == 256
    assert record.waiting_uncached_tokens == 1_500
    assert (record.cache_hit_rate, record.num_used_tokens, record.max_total_num_tokens) == (
        0.3,
        4_096,
        65_536,
    )
    assert not record.HasField("active_token_usage")
    for section in ("memory", "queues", "speculative", "lora", "disaggregation"):
        assert not record.HasField(section)


def test_the_queued_token_work_is_absent_not_zero_when_the_servicer_cannot_tell():
    load = tokenspeed_scheduler_pb2.SchedulerLoad(num_running_reqs=1)
    record = load_record.engine_load_from(load, queued_token_work=False)
    assert not record.HasField("waiting_uncached_tokens")
    told = load_record.engine_load_from(load, queued_token_work=True)
    assert told.HasField("waiting_uncached_tokens") and told.waiting_uncached_tokens == 0


def test_the_sglang_report_carries_every_section_it_has():
    load = sglang_scheduler_pb2.SchedulerLoad(
        dp_rank=2,
        num_running_reqs=7,
        num_waiting_reqs=3,
        num_used_tokens=12_000,
        max_total_num_tokens=64_000,
        token_usage=0.1875,
        gen_throughput=1_500.5,
        cache_hit_rate=0.42,
        max_running_requests=128,
        num_waiting_uncached_tokens=900,
        memory=sglang_scheduler_pb2.MemoryMetrics(
            weight_gb=14.0, kv_cache_gb=20.5, graph_gb=1.5, token_capacity=64_000
        ),
        queues=sglang_scheduler_pb2.QueueMetrics(waiting=3, grammar=1, paused=0, retracted=2),
        speculative=sglang_scheduler_pb2.SpeculativeMetrics(accept_length=2.5, accept_rate=0.8),
        lora=sglang_scheduler_pb2.LoRAMetrics(slots_used=1, slots_total=4, utilization=0.25),
        disaggregation=sglang_scheduler_pb2.DisaggregationMetrics(
            mode="prefill",
            prefill_prealloc_queue_reqs=1,
            prefill_inflight_queue_reqs=2,
            decode_prealloc_queue_reqs=3,
            decode_transfer_queue_reqs=4,
            decode_retracted_queue_reqs=5,
            kv_transfer_speed_gb_s=6.5,
            kv_transfer_latency_ms=7.5,
        ),
    )
    record = load_record.engine_load_from(load, queued_token_work=True)
    assert record.waiting_uncached_tokens == 900
    assert record.memory == common_pb2.EngineMemory(
        weight_gb=14.0, kv_cache_gb=20.5, graph_gb=1.5, token_capacity=64_000
    )
    assert record.queues == common_pb2.EngineQueues(waiting=3, grammar=1, paused=0, retracted=2)
    assert record.speculative == common_pb2.EngineSpeculative(accept_length=2.5, accept_rate=0.8)
    assert record.lora == common_pb2.EngineLora(slots_used=1, slots_total=4, utilization=0.25)
    assert record.disaggregation == common_pb2.EngineDisaggregation(
        mode="prefill",
        prefill_prealloc_queue_reqs=1,
        prefill_inflight_queue_reqs=2,
        decode_prealloc_queue_reqs=3,
        decode_transfer_queue_reqs=4,
        decode_retracted_queue_reqs=5,
        kv_transfer_speed_gb_s=6.5,
        kv_transfer_latency_ms=7.5,
    )


def test_the_tokenspeed_report_keeps_the_active_usage_and_its_sections():
    load = tokenspeed_scheduler_pb2.SchedulerLoad(
        num_running_reqs=1,
        num_waiting_reqs=0,
        token_usage=0.5,
        active_token_usage=0.25,
        max_running_requests=16,
        memory=tokenspeed_scheduler_pb2.MemoryMetrics(kv_cache_gb=8.0),
        queues=tokenspeed_scheduler_pb2.QueueMetrics(waiting=0),
    )
    record = load_record.engine_load_from(load, queued_token_work=False)
    assert record.HasField("active_token_usage") and record.active_token_usage == 0.25
    assert record.memory.kv_cache_gb == 8.0 and record.HasField("queues")
    assert not record.HasField("speculative")


def test_a_negative_count_reads_as_zero():
    load = vllm_engine_pb2.SchedulerLoad(num_running_reqs=-1, max_running_requests=-5)
    record = load_record.engine_load_from(load, queued_token_work=True)
    assert (record.running_requests, record.max_running_requests) == (0, 0)


def test_tokenspeed_resident_tokens_omits_negative_and_preserves_zero():
    for raw in (-1, -(1 << 62)):
        load = tokenspeed_scheduler_pb2.SchedulerLoad(num_running_reqs=1, num_resident_tokens=raw)
        record = load_record.engine_load_from(load, queued_token_work=False)
        assert not record.HasField("num_resident_tokens")

    absent = tokenspeed_scheduler_pb2.SchedulerLoad(num_running_reqs=1)
    assert not load_record.engine_load_from(absent, queued_token_work=False).HasField(
        "num_resident_tokens"
    )

    for valid in (0, 12_345):
        load = tokenspeed_scheduler_pb2.SchedulerLoad(num_running_reqs=1, num_resident_tokens=valid)
        record = load_record.engine_load_from(load, queued_token_work=False)
        assert record.HasField("num_resident_tokens")
        assert record.num_resident_tokens == valid


def test_core_only_clears_the_telemetry_and_keeps_the_core():
    record = _record(
        running_requests=2,
        waiting_uncached_tokens=10,
        token_usage=0.5,
        active_token_usage=0.4,
        cache_hit_rate=0.9,
        num_used_tokens=5,
        max_total_num_tokens=10,
        memory=common_pb2.EngineMemory(kv_cache_gb=1.0),
        queues=common_pb2.EngineQueues(waiting=1),
    )
    load_record.core_only(record)
    assert record == _record(
        running_requests=2, waiting_uncached_tokens=10, token_usage=0.5, active_token_usage=0.4
    )


# ---------------------------------------------------------------------------
# load_changed: what is worth a load_only batch
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("last", "current", "changed"),
    [
        (_record(running_requests=1), _record(running_requests=2), True),
        (_record(waiting_requests=0), _record(waiting_requests=1), True),
        (_record(max_running_requests=8), _record(max_running_requests=9), True),
        (_record(), _record(waiting_uncached_tokens=0), True),
        (_record(), _record(num_resident_tokens=0), True),
        (_record(num_resident_tokens=0), _record(), True),
        (_record(num_resident_tokens=0), _record(num_resident_tokens=100), True),
        (_record(num_resident_tokens=100), _record(num_resident_tokens=100), False),
        (_record(token_usage=0.500), _record(token_usage=0.504), False),
        (_record(token_usage=0.500), _record(token_usage=0.506), True),
        (_record(token_usage=0.5), _record(token_usage=0.5, active_token_usage=0.497), False),
        (_record(token_usage=0.5), _record(token_usage=0.5, active_token_usage=0.45), True),
        (_record(gen_throughput=1000.0), _record(gen_throughput=1040.0), False),
        (_record(gen_throughput=1000.0), _record(gen_throughput=1060.0), True),
        (_record(gen_throughput=100.0), _record(gen_throughput=106.0), True),
        (_record(gen_throughput=100.0), _record(gen_throughput=104.0), False),
    ],
)
def test_load_changed_thresholds(last, current, changed):
    assert load_record.load_changed(last, current) is changed


# ---------------------------------------------------------------------------
# LoadRecorder: numbering, telemetry trimming and the heartbeat cadence
# ---------------------------------------------------------------------------


class Source:
    """A load source the tests move: the record for any rank, counted."""

    def __init__(self):
        self.record = _record(
            running_requests=1,
            token_usage=0.25,
            cache_hit_rate=0.5,
            num_used_tokens=100,
            max_total_num_tokens=400,
        )
        self.asked: list[int | None] = []

    def __call__(self, rank):
        self.asked.append(rank)
        if self.record is None:
            return None
        copy = common_pb2.EngineLoad()
        copy.CopyFrom(self.record)
        return copy


def _batch(seq: int, rank: int | None = None) -> common_pb2.KvEventBatch:
    batch = common_pb2.KvEventBatch(sequence_number=seq, timestamp=1.0)
    if rank is not None:
        batch.dp_rank = rank
    return batch


def _recorder(source, clock):
    return load_record.LoadRecorder(
        source, load_tick=0.1, heartbeat_interval=1.0, heartbeat_backoff=5.0, clock=clock
    )


def test_every_batch_carries_the_record_for_its_rank_numbered_in_order():
    source, clock = Source(), Clock()
    recorder = _recorder(source, clock)
    first = recorder.stamp(_batch(1, rank=1))
    second = recorder.stamp(_batch(2, rank=0))
    assert source.asked == [1, 0]
    assert (first.load.sample, second.load.sample) == (1, 2)
    assert not first.load.load_only and not second.load.load_only
    assert first.load.running_requests == 1 and second.load.running_requests == 1


def test_the_telemetry_rides_each_ranks_first_record_heartbeats_and_periodic_refreshes():
    source, clock = Source(), Clock()
    recorder = _recorder(source, clock)
    first = recorder.stamp(_batch(1, rank=0))
    assert first.load.cache_hit_rate == 0.5 and first.load.max_total_num_tokens == 400
    rank1_first = recorder.stamp(_batch(2, rank=1))
    assert rank1_first.load.cache_hit_rate == 0.5 and rank1_first.load.max_total_num_tokens == 400
    second = recorder.stamp(_batch(3, rank=0))
    assert not second.load.HasField("cache_hit_rate")
    assert not second.load.HasField("max_total_num_tokens")
    assert second.load.token_usage == 0.25  # the core stays
    clock.now += 1.0
    refreshed = recorder.stamp(_batch(4, rank=0))
    assert refreshed.load.cache_hit_rate == 0.5 and refreshed.load.max_total_num_tokens == 400
    clock.now += 1.0
    beat = recorder.heartbeat()
    assert beat is not None and beat.load.load_only
    assert beat.load.cache_hit_rate == 0.5 and beat.load.num_used_tokens == 100


def test_no_heartbeat_before_the_first_batch_went_out():
    source, clock = Source(), Clock()
    recorder = _recorder(source, clock)
    clock.now += 60.0
    assert recorder.heartbeat() is None
    assert source.asked == []


def test_a_heartbeat_repeats_the_last_sequence_and_rank_after_the_interval():
    source, clock = Source(), Clock()
    recorder = _recorder(source, clock)
    recorder.stamp(_batch(7, rank=3))
    clock.now += 0.9
    assert recorder.heartbeat() is None
    clock.now += 0.1
    beat = recorder.heartbeat()
    assert beat is not None
    assert (beat.sequence_number, beat.dp_rank, beat.events) == (7, 3, [])
    assert (beat.load.sample, beat.load.load_only) == (2, True)
    assert source.asked[-1] == 3


def test_the_heartbeat_backs_off_after_two_unchanged_records_and_returns_on_a_change():
    source, clock = Source(), Clock()
    recorder = _recorder(source, clock)
    recorder.stamp(_batch(1))
    beats = []
    for _ in range(12):
        clock.now += 1.0
        beat = recorder.heartbeat()
        if beat is not None:
            beats.append(clock.now)
    # Two heartbeats at the interval, then one at the backoff.
    assert beats == [101.0, 102.0, 107.0, 112.0]
    source.record.running_requests = 2
    clock.now += 0.1
    beat = recorder.heartbeat()
    assert beat is not None and beat.load.running_requests == 2
    clock.now += 1.0
    assert recorder.heartbeat() is not None  # the cadence is back at the interval


def test_a_changed_record_goes_out_at_once_as_a_load_only_batch():
    source, clock = Source(), Clock()
    recorder = _recorder(source, clock)
    recorder.stamp(_batch(1))
    clock.now += 0.1
    assert recorder.heartbeat() is None
    source.record.waiting_requests = 4
    clock.now += 0.1
    beat = recorder.heartbeat()
    assert beat is not None and beat.load.waiting_requests == 4 and beat.load.load_only
    assert beat.sequence_number == 1


def test_a_source_without_a_record_leaves_the_batch_bare_and_sends_no_heartbeat():
    source, clock = Source(), Clock()
    source.record = None
    recorder = _recorder(source, clock)
    batch = recorder.stamp(_batch(1))
    assert not batch.HasField("load")
    clock.now += 5.0
    assert recorder.heartbeat() is None


def test_the_poll_timeout_is_the_tick_or_the_shorter_receive_timeout():
    recorder = _recorder(Source(), Clock())
    assert recorder.poll_timeout(1.0) == pytest.approx(0.1)
    assert recorder.poll_timeout(0.05) == pytest.approx(0.05)


def _messages(caplog, level):
    return [record.getMessage() for record in caplog.records if record.levelno == level]


def test_a_source_that_cannot_be_read_leaves_the_batch_without_a_record(caplog):
    """An outage of the source: the batches go out without a record and no
    heartbeat is due, as before; the first failed read is a warning with the
    traceback, the repeats debug lines with their count, the read that ends
    the outage an info line with the count."""
    source, clock = Source(), Clock()
    failing = False

    def read(rank):
        if failing:
            raise RuntimeError("snapshot gone")
        return source(rank)

    recorder = _recorder(read, clock)
    with caplog.at_level(logging.DEBUG, logger=load_record.logger.name):
        assert recorder.stamp(_batch(1)).load.sample == 1
        failing = True
        assert not recorder.stamp(_batch(2)).HasField("load")
        clock.now += 10.0
        assert recorder.heartbeat() is None
        assert not recorder.stamp(_batch(3)).HasField("load")
        failing = False
        assert recorder.stamp(_batch(4)).load.sample == 2  # the numbering continues
    assert _messages(caplog, logging.WARNING) == [
        "load record unavailable for the stream (no rank); the KV-event stream carries cache "
        "events only until it can be read again"
    ]
    assert "RuntimeError: snapshot gone" in caplog.text
    assert _messages(caplog, logging.DEBUG) == [
        "load record unavailable for the stream (no rank) (2 in a row)",
        "load record unavailable for the stream (no rank) (3 in a row)",
    ]
    assert _messages(caplog, logging.INFO) == [
        "load record for the stream (no rank) available again after 3 failed read(s)"
    ]
    # A second outage is reported again.
    failing = True
    with caplog.at_level(logging.DEBUG, logger=load_record.logger.name):
        assert not recorder.stamp(_batch(5)).HasField("load")
    assert len(_messages(caplog, logging.WARNING)) == 2


def test_one_ranks_outage_is_reported_once_while_another_rank_reads_fine(caplog):
    """One recorder serves every rank of a relayed stream: a rank whose read
    keeps failing while another reads fine is one outage (one warning, one
    info line when it ends), not one per interleaved batch."""
    source, clock = Source(), Clock()
    broken = {0}

    def read(rank):
        if rank in broken:
            raise RuntimeError(f"rank {rank} snapshot gone")
        return source(rank)

    recorder = _recorder(read, clock)
    with caplog.at_level(logging.DEBUG, logger=load_record.logger.name):
        for seq in range(1, 7):  # ranks 1, 0, 1, 0, 1, 0
            assert recorder.stamp(_batch(seq, rank=seq % 2)).HasField("load") == (seq % 2 == 1)
        broken.clear()
        assert recorder.stamp(_batch(7, rank=0)).HasField("load")
    assert _messages(caplog, logging.WARNING) == [
        "load record unavailable for rank 0; the KV-event stream carries cache events only "
        "until it can be read again"
    ]
    assert _messages(caplog, logging.DEBUG) == [
        "load record unavailable for rank 0 (2 in a row)",
        "load record unavailable for rank 0 (3 in a row)",
    ]
    assert _messages(caplog, logging.INFO) == [
        "load record for rank 0 available again after 3 failed read(s)"
    ]


def test_a_source_with_nothing_to_report_yet_is_not_an_outage(caplog):
    """``None`` from the source (the engine is not up yet) is the known quiet
    case: no record, no heartbeat, nothing logged."""
    recorder = _recorder(lambda rank: None, Clock())
    with caplog.at_level(logging.DEBUG, logger=load_record.logger.name):
        assert not recorder.stamp(_batch(1)).HasField("load")
        assert recorder.heartbeat() is None
    assert caplog.records == []


def test_a_recorder_is_optional_on_its_source():
    assert load_record.LoadRecorder.optional(None) is None
    recorder = load_record.LoadRecorder.optional(
        lambda rank: None, load_tick=0.2, heartbeat_interval=3.0, heartbeat_backoff=9.0
    )
    assert isinstance(recorder, load_record.LoadRecorder)
    assert (recorder.load_tick, recorder.heartbeat_interval, recorder.heartbeat_backoff) == (
        0.2,
        3.0,
        9.0,
    )
    by_default = load_record.LoadRecorder.optional(lambda rank: None)
    assert (by_default.load_tick, by_default.heartbeat_interval, by_default.heartbeat_backoff) == (
        load_record.LOAD_TICK,
        load_record.HEARTBEAT_INTERVAL,
        load_record.HEARTBEAT_BACKOFF,
    )


def test_the_poll_timeout_without_a_recorder_is_the_receive_timeout():
    assert load_record.poll_timeout_for(None, 1.0) == 1.0
    recorder = load_record.LoadRecorder.optional(lambda rank: None, load_tick=0.1)
    assert load_record.poll_timeout_for(recorder, 1.0) == pytest.approx(0.1)
    assert load_record.poll_timeout_for(recorder, 0.05) == pytest.approx(0.05)


def test_records_before_first_batch_emits_sequence_zero_load_only_heartbeats():
    source, clock = Source(), Clock()
    recorder = load_record.LoadRecorder(
        source,
        load_tick=0.1,
        heartbeat_interval=1.0,
        heartbeat_backoff=5.0,
        records_before_first_batch=True,
        ranks=(0, 1),
        clock=clock,
    )
    first = recorder.heartbeats()
    assert [(b.dp_rank, b.sequence_number, b.events) for b in first] == [
        (0, 0, []),
        (1, 0, []),
    ]
    assert [b.load.sample for b in first] == [1, 2]
    assert all(b.load.load_only and b.load.cache_hit_rate == 0.5 for b in first)
    clock.now += 0.5
    assert recorder.heartbeats() == []
    clock.now += 0.5
    beats = recorder.heartbeats()
    assert [(b.dp_rank, b.sequence_number) for b in beats] == [(0, 0), (1, 0)]
    # Once rank 0 receives a real batch, rank 0 repeats that sequence while rank 1 stays at 0.
    recorder.stamp(_batch(5, rank=0))
    clock.now += 1.0
    after = recorder.heartbeats()
    assert [(b.dp_rank, b.sequence_number) for b in after] == [(0, 5), (1, 0)]


@pytest.mark.asyncio
async def test_stream_load_records_streams_load_only_batches_with_no_events():
    source = Source()
    metadata_sent = []
    delivered = 0

    class Context:
        def cancelled(self):
            return delivered >= 4

        async def send_initial_metadata(self, metadata):
            metadata_sent.append(metadata)

    batches = []
    async for batch in load_record.stream_load_records(
        source,
        Context(),
        ranks=(0, 1),
        load_tick=0.01,
        heartbeat_interval=0.05,
        heartbeat_backoff=0.2,
    ):
        delivered += 1
        batches.append(batch)
        if delivered == 2:
            source.record.running_requests = 4

    assert metadata_sent == [()]
    assert [(b.dp_rank, b.sequence_number, list(b.events)) for b in batches[:2]] == [
        (0, 0, []),
        (1, 0, []),
    ]
    assert all(b.load.load_only and b.load.cache_hit_rate == 0.5 for b in batches)
    assert [b.load.sample for b in batches] == [1, 2, 3, 4]
    assert [b.load.running_requests for b in batches[2:]] == [4, 4]


def test_resident_token_change_during_backoff_emits_immediately():
    source, clock = Source(), Clock()
    recorder = load_record.LoadRecorder(
        source,
        load_tick=0.1,
        heartbeat_interval=1.0,
        heartbeat_backoff=5.0,
        records_before_first_batch=True,
        ranks=(0,),
        clock=clock,
    )
    assert len(recorder.heartbeats()) == 1
    # Two unchanged heartbeats put the rank into 5 s backoff.
    clock.now += 1.0
    assert len(recorder.heartbeats()) == 1
    clock.now += 1.0
    assert len(recorder.heartbeats()) == 1
    clock.now += 1.0
    assert recorder.heartbeats() == []
    # Absent -> 0 and 0 -> 256 both emit within one tick during backoff.
    source.record.num_resident_tokens = 0
    clock.now += 0.1
    present = recorder.heartbeats()
    assert len(present) == 1
    assert present[0].load.HasField("num_resident_tokens")
    assert present[0].load.num_resident_tokens == 0
    source.record.num_resident_tokens = 256
    clock.now += 0.1
    grown = recorder.heartbeats()
    assert len(grown) == 1
    assert grown[0].load.num_resident_tokens == 256


def test_snapshot_load_source_reads_once_per_tick_and_per_rank_on_stamp():
    clock = Clock()
    single_reads: list[int | None] = []
    snapshot_reads = 0
    loads = {rank: _record(running_requests=rank + 1, token_usage=0.25) for rank in range(4)}

    def read_one(rank):
        single_reads.append(rank)
        return loads.get(rank)

    def read_snapshot():
        nonlocal snapshot_reads
        snapshot_reads += 1
        snap = dict(loads)
        return snap.get

    source = load_record.SnapshotLoadSource(read_one, read_snapshot)
    recorder = load_record.LoadRecorder(
        source,
        load_tick=0.1,
        heartbeat_interval=1.0,
        heartbeat_backoff=5.0,
        records_before_first_batch=False,
        ranks=(0, 1, 2, 3),
        clock=clock,
    )
    # No tracked rank is eligible before the first batch: snapshot() must not be called.
    assert recorder.heartbeats() == []
    assert snapshot_reads == 0

    # stamp() uses single-rank reads outside sweeps.
    for rank in range(4):
        stamped = recorder.stamp(_batch(10 + rank, rank=rank))
        assert stamped.load.running_requests == rank + 1
    assert single_reads == [0, 1, 2, 3]
    assert snapshot_reads == 0

    # Idle tick and due heartbeat tick each take exactly one snapshot across all 4 ranks.
    clock.now += 0.1
    assert recorder.heartbeats() == []
    assert snapshot_reads == 1
    clock.now += 0.9
    beats = recorder.heartbeats()
    assert [(b.dp_rank, b.load.running_requests) for b in beats] == [(0, 1), (1, 2), (2, 3), (3, 4)]
    assert snapshot_reads == 2
    assert single_reads == [0, 1, 2, 3]


def test_snapshot_load_source_outage_is_read_once_per_tick_and_recovers(caplog):
    clock = Clock()
    failing = True
    snapshot_calls = 0
    loads = {0: _record(running_requests=1), 1: _record(running_requests=2)}

    def read_snapshot():
        nonlocal snapshot_calls
        snapshot_calls += 1
        if failing:
            raise RuntimeError("snapshot broken")
        return loads.get

    source = load_record.SnapshotLoadSource(lambda rank: loads.get(rank), read_snapshot)
    recorder = load_record.LoadRecorder(
        source,
        load_tick=0.1,
        heartbeat_interval=1.0,
        heartbeat_backoff=5.0,
        records_before_first_batch=True,
        ranks=(0, 1),
        clock=clock,
    )
    with caplog.at_level(logging.DEBUG, logger=load_record.logger.name):
        assert recorder.heartbeats() == []
        clock.now += 0.1
        assert recorder.heartbeats() == []
        failing = False
        clock.now += 0.1
        recovered = recorder.heartbeats()

    assert snapshot_calls == 3
    assert [(b.dp_rank, b.load.running_requests) for b in recovered] == [(0, 1), (1, 2)]
    assert len(_messages(caplog, logging.WARNING)) == 2
    assert _messages(caplog, logging.DEBUG) == [
        "load record unavailable for rank 0 (2 in a row)",
        "load record unavailable for rank 1 (2 in a row)",
    ]
    assert _messages(caplog, logging.INFO) == [
        "load record for rank 0 available again after 2 failed read(s)",
        "load record for rank 1 available again after 2 failed read(s)",
    ]


def test_snapshot_lookup_failure_for_one_rank_does_not_drop_sibling_ranks(caplog):
    clock = Clock()

    def read_snapshot():
        def lookup(rank):
            if rank == 1:
                raise ValueError("corrupt rank 1")
            return _record(running_requests=rank + 1)

        return lookup

    source = load_record.SnapshotLoadSource(lambda rank: None, read_snapshot)
    recorder = load_record.LoadRecorder(
        source,
        load_tick=0.1,
        heartbeat_interval=1.0,
        heartbeat_backoff=5.0,
        records_before_first_batch=True,
        ranks=(0, 1, 2),
        clock=clock,
    )
    with caplog.at_level(logging.WARNING, logger=load_record.logger.name):
        beats = recorder.heartbeats()
    assert [(b.dp_rank, b.load.running_requests) for b in beats] == [(0, 1), (2, 3)]
    assert len(_messages(caplog, logging.WARNING)) == 1
    assert "rank 1" in _messages(caplog, logging.WARNING)[0]


def test_callable_load_source_with_unrelated_snapshot_method_is_not_treated_as_snapshot_source():
    clock = Clock()

    class PlainSourceWithSnapshotMethod:
        def snapshot(self):
            return {0: _record(running_requests=4), 1: _record(running_requests=7)}

        def __call__(self, rank):
            return self.snapshot().get(rank)

    recorder = load_record.LoadRecorder(
        PlainSourceWithSnapshotMethod(),
        load_tick=0.1,
        heartbeat_interval=1.0,
        heartbeat_backoff=5.0,
        records_before_first_batch=True,
        ranks=(0, 1),
        clock=clock,
    )
    beats = recorder.heartbeats()
    assert [(b.dp_rank, b.load.running_requests) for b in beats] == [(0, 4), (1, 7)]


def test_dp_rank_mask_bounds_and_load_changed():
    assert load_record.dp_rank_mask(()) is None
    assert load_record.dp_rank_mask((0, 1)) == 0b11
    assert load_record.dp_rank_mask((4, 5)) == (1 << 4) | (1 << 5)
    assert load_record.dp_rank_mask(range(64)) == (1 << 64) - 1
    assert load_record.dp_rank_mask(range(65)) is None
    assert load_record.dp_rank_mask((-1, 0)) is None

    if "dp_rank_mask" not in common_pb2.EngineLoad.DESCRIPTOR.fields_by_name:
        pytest.skip("smg_grpc_proto predates EngineLoad.dp_rank_mask")

    a = _record(dp_rank_count=2, dp_rank_mask=0b0011)
    b = _record(dp_rank_count=2, dp_rank_mask=0b1100)
    assert load_record.load_changed(a, b)
    assert not load_record.load_changed(a, _record(dp_rank_count=2, dp_rank_mask=0b0011))

    load_record.core_only(a)
    assert a.HasField("dp_rank_mask") and a.dp_rank_mask == 0b0011

    parsed = common_pb2.EngineLoad.FromString(b.SerializeToString())
    assert parsed.HasField("dp_rank_mask") and parsed.dp_rank_mask == 0b1100
    older = common_pb2.EngineLoad.FromString(b"")
    assert not older.HasField("dp_rank_mask")
    zero = common_pb2.EngineLoad.FromString(
        common_pb2.EngineLoad(dp_rank_mask=0).SerializeToString()
    )
    assert zero.HasField("dp_rank_mask") and zero.dp_rank_mask == 0

    load_record.stamp_dp_ranks(b, range(65), load_record.dp_rank_mask(range(65)))
    assert b.dp_rank_count == 65
    assert not b.HasField("dp_rank_mask")


def test_older_proto_without_dp_rank_mask_stamps_count_and_checks_load_changed():
    from google.protobuf import descriptor_pb2, descriptor_pool, message_factory

    if "dp_rank_mask" not in common_pb2.EngineLoad.DESCRIPTOR.fields_by_name:
        pytest.skip("smg_grpc_proto predates EngineLoad.dp_rank_mask")

    file = descriptor_pb2.FileDescriptorProto.FromString(common_pb2.DESCRIPTOR.serialized_pb)
    (engine_load,) = (m for m in file.message_type if m.name == "EngineLoad")
    (field,) = (f for f in engine_load.field if f.name == "dp_rank_mask")
    removed_oneof = field.oneof_index if field.HasField("oneof_index") else None
    engine_load.field.remove(field)
    if removed_oneof is not None:
        del engine_load.oneof_decl[removed_oneof]
        for other in engine_load.field:
            if other.HasField("oneof_index") and other.oneof_index > removed_oneof:
                other.oneof_index -= 1
    pool = descriptor_pool.DescriptorPool()
    for dep in common_pb2.DESCRIPTOR.dependencies:
        pool.AddSerializedFile(dep.serialized_pb)
    pool.AddSerializedFile(file.SerializeToString())
    older_cls = message_factory.GetMessageClass(
        pool.FindMessageTypeByName(common_pb2.EngineLoad.DESCRIPTOR.full_name)
    )

    first = older_cls()
    second = older_cls()
    assert "dp_rank_mask" not in first.DESCRIPTOR.fields_by_name
    load_record.stamp_dp_ranks(first, range(4), load_record.dp_rank_mask(range(4)))
    load_record.stamp_dp_ranks(second, range(4), load_record.dp_rank_mask(range(4)))
    assert first.dp_rank_count == 4
    assert not load_record.load_changed(first, second)
    load_record.stamp_dp_ranks(second, range(2), load_record.dp_rank_mask(range(2)))
    assert load_record.load_changed(first, second)
