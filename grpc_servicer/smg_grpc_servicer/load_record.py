"""The load record a servicer's KV-event stream carries, shared by every
engine bridge in this package.

A gateway that subscribes to ``SubscribeKvEvents`` reads an ``EngineLoad``
on every ``KvEventBatch`` (``common.proto``): the same figures ``GetLoads``
answers with, at every scheduler step instead of at its poll, and a
``load_only`` batch (no events, the last sequence repeated or 0 before the
first event) while the engine is idle. The gateway counts every record as
contact with the worker; a worker whose records stop is excluded from routing
after its staleness threshold, and its rules that read the record (the
engine-silence veto, the pending-prefill allowance) apply only to workers
that push one.

This module follows the Rust servicer's relay (``crates/engine_servicer``,
``kv_events.rs`` and ``load_stream.rs``) in the record, its per-rank pacing,
pre-first-batch heartbeats (``load_records_before_first_batch``) and
records-only subscriptions (``loads_only``). What is mirrored:

- :func:`engine_load_from` converts an engine's ``SchedulerLoad`` message
  (any of the three protos) to the record, as ``crates/grpc_client``'s
  ``engine_load.rs`` does;
- :class:`LoadRecorder` numbers and paces one stream's records per rank: the
  record on every batch, telemetry on each rank's first record and the
  heartbeats only, a ``load_only`` batch when a rank's record moved or after
  :data:`HEARTBEAT_INTERVAL` of silence (:data:`HEARTBEAT_BACKOFF` once that
  rank has been idle for two heartbeats), checked every :data:`LOAD_TICK`,
  and sequence-0 ``load_only`` batches before the first event when
  ``records_before_first_batch`` is set; a source it cannot read leaves the
  batch without a record, the outage logged once and its end once;
- :func:`stream_load_records` serves ``loads_only`` subscriptions directly
  from a :data:`LoadSource` without a KV-event publisher.

Imports only the stdlib and the generated proto, so it is unit-tested
without any engine installed.
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import AsyncIterator, Callable, Iterable, Iterator, Sequence
from typing import Any

from smg_grpc_proto.generated import common_pb2

logger = logging.getLogger(__name__)

__all__ = [
    "HEARTBEAT_BACKOFF",
    "HEARTBEAT_INTERVAL",
    "LOAD_TICK",
    "LoadRecorder",
    "LoadSource",
    "SnapshotLoadSource",
    "core_only",
    "dp_rank_mask",
    "engine_load_from",
    "load_changed",
    "poll_timeout_for",
    "stamp_dp_ranks",
    "stream_load_records",
]

#: How often an idle stream checks the record for a change (seconds).
LOAD_TICK = 0.1
#: Silence after which a ``load_only`` heartbeat goes out (seconds).
HEARTBEAT_INTERVAL = 1.0
#: The heartbeat interval once two heartbeats in a row carried an unchanged
#: record (seconds).
HEARTBEAT_BACKOFF = 5.0

#: The servicer's ``GetLoads`` figures for one rank (``None`` for a batch that
#: names none), as the record, or ``None`` while nothing is known (the engine
#: is not up yet). ``sample`` and ``load_only`` are the recorder's to set.
LoadSource = Callable[["int | None"], "common_pb2.EngineLoad | None"]


class SnapshotLoadSource:
    """A :data:`LoadSource` that also reads every rank once per tick.

    Calling the object reads one rank (for :meth:`LoadRecorder.stamp` and
    single-rank callers); calling :meth:`snapshot` reads all ranks once and
    returns an indexed lookup for one :meth:`LoadRecorder.heartbeats` tick.
    """

    __slots__ = ("_read_one", "_read_snapshot")

    def __init__(
        self,
        read_one: LoadSource,
        read_snapshot: Callable[[], LoadSource],
    ) -> None:
        self._read_one = read_one
        self._read_snapshot = read_snapshot

    def __call__(self, rank: int | None) -> common_pb2.EngineLoad | None:
        return self._read_one(rank)

    def snapshot(self) -> LoadSource:
        return self._read_snapshot()


#: The optional sections the SGLang and TokenSpeed reports carry, under the
#: same names as the record's.
_SECTIONS = ("memory", "queues", "speculative", "lora", "disaggregation")
#: The record's telemetry beyond the routing core: what rides the heartbeats
#: and the first record, not every event batch.
_TELEMETRY = ("cache_hit_rate", "num_used_tokens", "max_total_num_tokens", *_SECTIONS)


def _unsigned(value: object) -> int:
    """A count as the record's ``uint32`` takes it: a negative reads as 0."""
    return max(0, int(value or 0))


def _copy_section(source: object, target: object) -> None:
    for field in target.DESCRIPTOR.fields:
        if field.name in source.DESCRIPTOR.fields_by_name:
            setattr(target, field.name, getattr(source, field.name))


def engine_load_from(load: object, *, queued_token_work: bool) -> common_pb2.EngineLoad:
    """The record from an engine's ``SchedulerLoad`` message.

    The core (running, waiting, KV usage, generation rate, admission window),
    the cache hit rate and the token counts come from every engine's report;
    ``active_token_usage`` and the sections (memory, queues, speculative,
    LoRA, disaggregation) when the message carries them. The queued
    token-work (``waiting_uncached_tokens``) is set only when the servicer
    reports it on ``GetLoads`` (``queued_token_work``); absent is distinct
    from zero to the gateway.
    """
    record = common_pb2.EngineLoad(
        running_requests=_unsigned(load.num_running_reqs),
        waiting_requests=_unsigned(load.num_waiting_reqs),
        token_usage=float(load.token_usage),
        gen_throughput=float(load.gen_throughput),
        max_running_requests=_unsigned(load.max_running_requests),
        cache_hit_rate=float(load.cache_hit_rate),
        num_used_tokens=int(load.num_used_tokens),
        max_total_num_tokens=int(load.max_total_num_tokens),
    )
    if queued_token_work:
        record.waiting_uncached_tokens = _unsigned(load.num_waiting_uncached_tokens)
    fields = load.DESCRIPTOR.fields_by_name
    if "active_token_usage" in fields and load.HasField("active_token_usage"):
        record.active_token_usage = load.active_token_usage
    if "num_resident_tokens" in fields and load.HasField("num_resident_tokens"):
        record.num_resident_tokens = max(0, int(load.num_resident_tokens))
    for name in _SECTIONS:
        if name in fields and load.HasField(name):
            _copy_section(getattr(load, name), getattr(record, name))
    return record


def core_only(record: common_pb2.EngineLoad) -> None:
    """Clear the telemetry: what an event batch carries between heartbeats."""
    for name in _TELEMETRY:
        record.ClearField(name)


def _queued(record: common_pb2.EngineLoad) -> int | None:
    if record.HasField("waiting_uncached_tokens"):
        return record.waiting_uncached_tokens
    return None


def _resident(record: common_pb2.EngineLoad) -> int | None:
    if "num_resident_tokens" in record.DESCRIPTOR.fields_by_name and record.HasField(
        "num_resident_tokens"
    ):
        return record.num_resident_tokens
    return None


def _active(record: common_pb2.EngineLoad) -> float:
    if record.HasField("active_token_usage"):
        return record.active_token_usage
    return record.token_usage


_UNSET = object()


def dp_rank_mask(ranks: Iterable[int]) -> int | None:
    """Bitmask of managed global DP ranks (0 <= r < 64), or ``None`` if empty or past 63."""
    mask = 0
    for rank in ranks:
        if not 0 <= rank < 64:
            return None
        mask |= 1 << rank
    return mask or None


def stamp_dp_ranks(
    record: common_pb2.EngineLoad, ranks: Sequence[int], *, mask: int | None | object = _UNSET
) -> None:
    """Stamp ``dp_rank_count`` and ``dp_rank_mask`` when the proto carries them."""
    fields = record.DESCRIPTOR.fields_by_name
    if "dp_rank_count" in fields:
        record.dp_rank_count = len(ranks)
    if "dp_rank_mask" in fields:
        resolved = dp_rank_mask(ranks) if mask is _UNSET else mask
        if isinstance(resolved, int) and not isinstance(resolved, bool):
            record.dp_rank_mask = resolved
        elif record.HasField("dp_rank_mask"):
            record.ClearField("dp_rank_mask")


def _dp_rank_count(record: common_pb2.EngineLoad) -> int | None:
    if "dp_rank_count" in record.DESCRIPTOR.fields_by_name and record.HasField("dp_rank_count"):
        return record.dp_rank_count
    return None


def _dp_rank_mask(record: common_pb2.EngineLoad) -> int | None:
    if "dp_rank_mask" in record.DESCRIPTOR.fields_by_name and record.HasField("dp_rank_mask"):
        return record.dp_rank_mask
    return None


def load_changed(last: common_pb2.EngineLoad, current: common_pb2.EngineLoad) -> bool:
    """Whether the record moved enough from ``last`` to be worth a
    ``load_only`` batch: any queue, running, resident-token or window change,
    KV usage by half a percent, the rate by 5 % or 50 tokens per second."""
    if (
        last.running_requests != current.running_requests
        or last.waiting_requests != current.waiting_requests
        or _queued(last) != _queued(current)
        or _resident(last) != _resident(current)
        or last.max_running_requests != current.max_running_requests
        or _dp_rank_count(last) != _dp_rank_count(current)
        or _dp_rank_mask(last) != _dp_rank_mask(current)
        or abs(last.token_usage - current.token_usage) > 0.005
        or abs(_active(last) - _active(current)) > 0.005
    ):
        return True
    delta = abs(last.gen_throughput - current.gen_throughput)
    return delta > 50.0 or delta > 0.05 * max(last.gen_throughput, current.gen_throughput)


def _rank_name(rank: int | None) -> str:
    """How the log names a rank; a batch that names none is the stream's own."""
    return "the stream (no rank)" if rank is None else f"rank {rank}"


class _RankClock:
    """One rank's change and heartbeat state, matching Rust's ``RankClock``."""

    __slots__ = ("idle_heartbeats", "last_record", "last_sent_at")

    def __init__(self) -> None:
        self.last_record: common_pb2.EngineLoad | None = None
        self.last_sent_at: float | None = None
        self.idle_heartbeats: int = 0


class LoadRecorder:
    """One subscriber's load records: numbered, telemetry-trimmed and paced.

    :meth:`stamp` attaches the record to every batch the stream sends;
    :meth:`heartbeats` (and :meth:`heartbeat`) is asked between batches (every
    :attr:`load_tick`, see :meth:`poll_timeout`) and answers ``load_only``
    batches when due. ``source`` is the servicer's :data:`LoadSource`;
    ``clock`` is monotonic seconds (tests pass their own). A source that
    raises leaves the batch without a record and the heartbeat unsent (see
    :meth:`_read`).
    """

    def __init__(
        self,
        source: LoadSource,
        *,
        load_tick: float = LOAD_TICK,
        heartbeat_interval: float = HEARTBEAT_INTERVAL,
        heartbeat_backoff: float = HEARTBEAT_BACKOFF,
        records_before_first_batch: bool = False,
        ranks: Sequence[int] | Callable[[], Sequence[int]] = (),
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._source = source
        self.load_tick = load_tick
        self.heartbeat_interval = heartbeat_interval
        self.heartbeat_backoff = heartbeat_backoff
        self.records_before_first_batch = records_before_first_batch
        self._ranks: tuple[int, ...] | Callable[[], Sequence[int]] = (
            ranks if callable(ranks) else tuple(ranks)
        )
        self._clock = clock
        self._sample = 0
        self._clocks: dict[int | None, _RankClock] = {}
        self._last_sequence: dict[int | None, int] = {}
        # Last monotonic instant full telemetry went out per rank.
        self._last_telemetry_at: dict[int | None, float] = {}
        # Failed reads of the source in a row, per rank: the outages being reported.
        self._failed_reads: dict[int | None, int] = {}

    @classmethod
    def optional(
        cls,
        source: LoadSource | None,
        *,
        load_tick: float = LOAD_TICK,
        heartbeat_interval: float = HEARTBEAT_INTERVAL,
        heartbeat_backoff: float = HEARTBEAT_BACKOFF,
        records_before_first_batch: bool = False,
        ranks: Sequence[int] | Callable[[], Sequence[int]] = (),
    ) -> LoadRecorder | None:
        """A recorder over ``source`` at the given intervals, or ``None``
        without a source: the stream then carries cache events only."""
        if source is None:
            return None
        return cls(
            source,
            load_tick=load_tick,
            heartbeat_interval=heartbeat_interval,
            heartbeat_backoff=heartbeat_backoff,
            records_before_first_batch=records_before_first_batch,
            ranks=ranks,
        )

    def poll_timeout(self, recv_timeout: float) -> float:
        """How long the stream may wait for the next batch before the record
        is checked again."""
        return min(recv_timeout, self.load_tick)

    def _log_read_failure(self, rank: int | None) -> None:
        failed = self._failed_reads.get(rank, 0) + 1
        self._failed_reads[rank] = failed
        if failed == 1:
            logger.warning(
                "load record unavailable for %s; the KV-event stream carries cache events "
                "only until it can be read again",
                _rank_name(rank),
                exc_info=True,
            )
        else:
            logger.debug(
                "load record unavailable for %s (%d in a row)",
                _rank_name(rank),
                failed,
                exc_info=True,
            )

    def _read(
        self, rank: int | None, reader: LoadSource | None = None
    ) -> common_pb2.EngineLoad | None:
        """The source's record for ``rank``: ``None`` when it has none yet, and
        when it cannot be read, in which case the batch goes without a record.
        The first failed read of an outage is a warning with the traceback, the
        repeats debug lines, and the read that ends it an info line with their
        count: a read that keeps failing (a snapshot gone, a reader whose shape
        changed) is one loud line at the default level, not a flood and not
        silence. The count is kept per rank: one recorder serves every rank of
        a relayed stream, and a rank that fails while another reads fine is one
        outage, not one per interleaved batch."""
        source = self._source if reader is None else reader
        try:
            record = source(rank)
        except Exception:  # noqa: BLE001 - a record that cannot be read leaves the batch without one
            self._log_read_failure(rank)
            return None
        failed = self._failed_reads.pop(rank, 0)
        if failed:
            logger.info(
                "load record for %s available again after %d failed read(s)",
                _rank_name(rank),
                failed,
            )
        return record

    def _numbered(
        self,
        current: common_pb2.EngineLoad,
        *,
        load_only: bool,
        rank: int | None,
        now: float,
    ) -> common_pb2.EngineLoad:
        record = common_pb2.EngineLoad()
        record.CopyFrom(current)
        self._sample += 1
        record.sample = self._sample
        record.load_only = load_only
        # Full telemetry rides heartbeats, each rank's first record, and once
        # per heartbeat interval during continuous event streams.
        last_at = self._last_telemetry_at.get(rank)
        if load_only or last_at is None or now - last_at >= self.heartbeat_interval:
            self._last_telemetry_at[rank] = now
        else:
            core_only(record)
        return record

    def stamp(self, batch: common_pb2.KvEventBatch) -> common_pb2.KvEventBatch:
        """Attach the record for the batch's rank to a batch about to go out
        and note it went (the batch is returned for convenience)."""
        rank = batch.dp_rank if batch.HasField("dp_rank") else None
        now = self._clock()
        self._last_sequence[rank] = batch.sequence_number
        rank_clock = self._clocks.setdefault(rank, _RankClock())
        rank_clock.last_sent_at = now
        rank_clock.idle_heartbeats = 0
        current = self._read(rank)
        if current is not None:
            rank_clock.last_record = current
            batch.load.CopyFrom(self._numbered(current, load_only=False, rank=rank, now=now))
        return batch

    def _tracked_ranks(self) -> list[int | None]:
        configured: list[int | None] = (
            list(self._ranks()) if callable(self._ranks) else list(self._ranks)
        )
        if configured:
            seen = set(configured)
            configured.extend(rank for rank in self._last_sequence if rank not in seen)
            return configured
        if self._last_sequence or callable(self._ranks):
            return list(self._last_sequence)
        return [None] if self.records_before_first_batch else []

    def _heartbeat_for(
        self,
        rank: int | None,
        seq: int,
        now: float,
        *,
        reader: LoadSource | None = None,
    ) -> common_pb2.KvEventBatch | None:
        current = self._read(rank, reader)
        if current is None:
            return None
        rank_clock = self._clocks.setdefault(rank, _RankClock())
        changed = rank_clock.last_record is None or load_changed(rank_clock.last_record, current)
        due_after = (
            self.heartbeat_backoff if rank_clock.idle_heartbeats >= 2 else self.heartbeat_interval
        )
        if (
            not changed
            and rank_clock.last_sent_at is not None
            and now - rank_clock.last_sent_at < due_after
        ):
            return None
        record = self._numbered(current, load_only=True, rank=rank, now=now)
        rank_clock.last_record = current
        rank_clock.last_sent_at = now
        rank_clock.idle_heartbeats = 0 if changed else rank_clock.idle_heartbeats + 1
        batch = common_pb2.KvEventBatch(sequence_number=seq, timestamp=time.time())
        if rank is not None:
            batch.dp_rank = rank
        batch.load.CopyFrom(record)
        return batch

    def _due_batches(self) -> Iterator[common_pb2.KvEventBatch]:
        pending: list[tuple[int | None, int]] = []
        for rank in self._tracked_ranks():
            seq = self._last_sequence.get(rank)
            if seq is None:
                if not self.records_before_first_batch:
                    continue
                seq = 0
            pending.append((rank, seq))
        if not pending:
            return
        now = self._clock()
        reader: LoadSource = self._source
        if isinstance(self._source, SnapshotLoadSource):
            try:
                reader = self._source.snapshot()
            except Exception:  # noqa: BLE001 - a snapshot that cannot be read leaves the tick without records
                for rank, _ in pending:
                    self._log_read_failure(rank)
                return
        for rank, seq in pending:
            batch = self._heartbeat_for(rank, seq, now, reader=reader)
            if batch is not None:
                yield batch

    def heartbeats(self) -> list[common_pb2.KvEventBatch]:
        """Every rank's due ``load_only`` batch at the current instant: when a
        rank's record moved or its side of the stream has been silent for the
        heartbeat interval (the backoff interval after two unchanged
        heartbeats). Ranks without a prior event batch emit sequence 0 when
        ``records_before_first_batch`` is set and nothing otherwise."""
        return list(self._due_batches())

    def heartbeat(self) -> common_pb2.KvEventBatch | None:
        """The first due ``load_only`` batch, or ``None`` when none is due."""
        return next(self._due_batches(), None)


async def stream_load_records(
    load_source: LoadSource,
    context: Any,
    *,
    ranks: Sequence[int] | Callable[[], Sequence[int]] = (0,),
    load_tick: float = LOAD_TICK,
    heartbeat_interval: float = HEARTBEAT_INTERVAL,
    heartbeat_backoff: float = HEARTBEAT_BACKOFF,
    clock: Callable[[], float] = time.monotonic,
) -> AsyncIterator[common_pb2.KvEventBatch]:
    """Stream ``load_only`` batches (sequence 0, no KV events) for every rank,
    served from ``load_source`` without any KV-event publisher."""
    recorder = LoadRecorder(
        load_source,
        load_tick=load_tick,
        heartbeat_interval=heartbeat_interval,
        heartbeat_backoff=heartbeat_backoff,
        records_before_first_batch=True,
        ranks=ranks,
        clock=clock,
    )
    await context.send_initial_metadata(())
    try:
        while not context.cancelled():
            for batch in recorder.heartbeats():
                yield batch
                if context.cancelled():
                    return
            await asyncio.sleep(load_tick)
    except asyncio.CancelledError:
        pass


def poll_timeout_for(recorder: LoadRecorder | None, recv_timeout: float) -> float:
    """How long a stream with ``recorder`` (or none) may wait for the next
    batch: the recorder's :meth:`LoadRecorder.poll_timeout`, else
    ``recv_timeout`` as given."""
    return recorder.poll_timeout(recv_timeout) if recorder is not None else recv_timeout
