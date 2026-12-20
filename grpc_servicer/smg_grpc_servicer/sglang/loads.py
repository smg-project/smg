"""Conversion of SGLang load snapshots into the gateway's protobuf messages.

Kept free of engine imports so the field mapping can be unit-tested without
SGLang installed (see grpc_servicer/tests/test_sglang_get_loads.py).
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from typing import TYPE_CHECKING, Any

from smg_grpc_proto import sglang_scheduler_pb2
from smg_grpc_proto.generated import common_pb2

from smg_grpc_servicer.load_record import dp_rank_mask, engine_load_from, stamp_dp_ranks

if TYPE_CHECKING:
    from sglang.srt.managers.load_snapshot import LoadSnapshot

# SGLang renamed the prefill pre-allocation queue counter to the bootstrap
# queue while the gateway proto kept the original field name. Reading only the
# old attribute raised AttributeError on every GetLoads from a disaggregated
# worker, so the gateway never received load reports from PD SGLang workers.
_PREFILL_QUEUE_ATTRS = ("prefill_bootstrap_queue_reqs", "prefill_prealloc_queue_reqs")


def _first_attr(obj: Any, names: tuple[str, ...], default: Any = 0) -> Any:
    """Return the first attribute of ``obj`` present in ``names``."""
    for name in names:
        if hasattr(obj, name):
            return getattr(obj, name)
    return default


def effective_running_window(snapshots: Iterable[Any], attention_dp_size: int = 1) -> int:
    """The running window the schedulers enforce, in the units of the
    ``--max-running-requests`` flag, read off their published load snapshots;
    0 while no rank has published one.

    The server argument of the same name is ``None`` unless the operator set
    the flag; the scheduler then computes the bound itself (from its memory
    pool, capped by its state cache) and the gateway, which reads the window
    off the server arguments, saw none: its PD admission gate stayed off for
    the worker and its fleet capacity fell back to an estimate. The snapshot
    carries the computed figure, the one ``GetLoads`` already reports.

    Each snapshot's figure is one attention-DP worker's bound: the engine
    splits the flag across its attention-DP workers (``flag // attn_dp_size``)
    and each scheduler publishes its own share, so the flag's units are the
    smallest published share (one rank's bound is the bound a request meets)
    times ``attention_dp_size`` (1 without attention DP, where every scheduler
    runs the whole flag). Not clamped: the gateway saturates a figure wider
    than its count instead of reading it as no window, and under dp-aware
    routing divides an attention-DP engine's window per rank worker before it
    does, so a clamp here would hand a large engine's ranks less than they
    run.
    """
    windows = []
    for snapshot in snapshots:
        window = getattr(snapshot, "max_running_requests", 0)
        if isinstance(window, bool) or not isinstance(window, int) or window <= 0:
            continue
        windows.append(window)
    return min(windows, default=0) * max(1, int(attention_dp_size))


def ranks_with_a_window(snapshots: Iterable[Any]) -> int:
    """How many of the published snapshots carry a positive running window:
    the snapshot reader skips the slots of ranks that have not published yet,
    so a read with fewer than the engine's ranks is a partial one, whose
    smallest figure may still be corrected by a rank with a smaller bound.
    """
    count = 0
    for snapshot in snapshots:
        window = getattr(snapshot, "max_running_requests", 0)
        if isinstance(window, bool) or not isinstance(window, int) or window <= 0:
            continue
        count += 1
    return count


def convert_loads_to_protobuf(result: LoadSnapshot) -> sglang_scheduler_pb2.SchedulerLoad:
    """Convert a LoadSnapshot to a protobuf SchedulerLoad message."""
    scheduler_load = sglang_scheduler_pb2.SchedulerLoad(
        dp_rank=result.dp_rank,
        num_running_reqs=result.num_running_reqs,
        num_waiting_reqs=result.num_waiting_reqs,
        num_total_reqs=result.num_running_reqs + result.num_waiting_reqs,
        num_used_tokens=result.num_used_tokens,
        max_total_num_tokens=result.max_total_num_tokens,
        token_usage=result.token_usage,
        gen_throughput=result.gen_throughput,
        cache_hit_rate=result.cache_hit_rate,
        utilization=result.utilization,
        max_running_requests=result.max_running_requests,
        # Queued token-work: waiting-queue tokens not served from cache.
        num_waiting_uncached_tokens=result.num_waiting_uncached_tokens,
    )

    # Add optional sections using CopyFrom for proper protobuf assignment
    if result.memory:
        scheduler_load.memory.CopyFrom(
            sglang_scheduler_pb2.MemoryMetrics(
                weight_gb=result.memory.weight_gb,
                kv_cache_gb=result.memory.kv_cache_gb,
                graph_gb=result.memory.graph_gb,
                token_capacity=result.memory.token_capacity,
            )
        )

    if result.speculative:
        scheduler_load.speculative.CopyFrom(
            sglang_scheduler_pb2.SpeculativeMetrics(
                accept_length=result.speculative.accept_length,
                accept_rate=result.speculative.accept_rate,
            )
        )

    if result.lora:
        scheduler_load.lora.CopyFrom(
            sglang_scheduler_pb2.LoRAMetrics(
                slots_used=result.lora.slots_used,
                slots_total=result.lora.slots_total,
                utilization=result.lora.utilization,
            )
        )

    if result.disaggregation:
        disaggregation = result.disaggregation
        scheduler_load.disaggregation.CopyFrom(
            sglang_scheduler_pb2.DisaggregationMetrics(
                mode=disaggregation.mode,
                prefill_prealloc_queue_reqs=_first_attr(disaggregation, _PREFILL_QUEUE_ATTRS),
                prefill_inflight_queue_reqs=disaggregation.prefill_inflight_queue_reqs,
                decode_prealloc_queue_reqs=disaggregation.decode_prealloc_queue_reqs,
                decode_transfer_queue_reqs=disaggregation.decode_transfer_queue_reqs,
                decode_retracted_queue_reqs=disaggregation.decode_retracted_queue_reqs,
                kv_transfer_speed_gb_s=disaggregation.kv_transfer_speed_gb_s,
                kv_transfer_latency_ms=disaggregation.kv_transfer_latency_ms,
            )
        )

    if result.queues:
        scheduler_load.queues.CopyFrom(
            sglang_scheduler_pb2.QueueMetrics(
                waiting=result.queues.waiting,
                grammar=result.queues.grammar,
                paused=result.queues.paused,
                retracted=result.queues.retracted,
            )
        )

    return scheduler_load


def load_record(
    snapshots: Iterable[LoadSnapshot], dp_rank: int | None
) -> common_pb2.EngineLoad | None:
    """The load record the KV-event stream carries for ``dp_rank`` (the
    first published rank when the batch names none), from the schedulers'
    published snapshots as ``GetLoads`` reports them (every section, the
    scheduler's queued token-work); ``None`` while no snapshot is published,
    and for a named rank that has not published one: its batches go without
    a record rather than with another rank's figures.
    """
    snapshots = list(snapshots)
    if not snapshots:
        return None
    if dp_rank is None:
        chosen = min(snapshots, key=lambda s: s.dp_rank)
    else:
        chosen = next((s for s in snapshots if s.dp_rank == dp_rank), None)
        if chosen is None:
            return None
    return engine_load_from(convert_loads_to_protobuf(chosen), queued_token_work=True)


def load_record_lookup(
    snapshots: Iterable[LoadSnapshot],
    *,
    dp_rank_count: int | None = None,
) -> Callable[[int | None], common_pb2.EngineLoad | None]:
    """Index one snapshot read by ``dp_rank`` for O(1) per-rank lookup."""
    by_rank: dict[int, LoadSnapshot] = {}
    lowest_rank: int | None = None
    for snapshot in snapshots:
        rank = snapshot.dp_rank
        if rank not in by_rank:
            by_rank[rank] = snapshot
            if lowest_rank is None or rank < lowest_rank:
                lowest_rank = rank

    ranks = range(dp_rank_count) if dp_rank_count is not None else None
    rank_mask = dp_rank_mask(ranks) if ranks is not None else None

    def lookup(dp_rank: int | None) -> common_pb2.EngineLoad | None:
        key = lowest_rank if dp_rank is None else dp_rank
        chosen = by_rank.get(key) if key is not None else None
        if chosen is None:
            return None
        record = engine_load_from(convert_loads_to_protobuf(chosen), queued_token_work=True)
        if ranks is not None:
            stamp_dp_ranks(record, ranks, mask=rank_mask)
        return record

    return lookup
