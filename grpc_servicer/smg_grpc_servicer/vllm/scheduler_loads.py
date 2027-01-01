"""Read cached vLLM scheduler loads without dispatching engine work."""

import math
from collections.abc import Mapping
from datetime import datetime, timezone

from smg_grpc_proto import vllm_engine_pb2 as pb

from smg_grpc_servicer.load_record import dp_rank_mask, engine_load_from, stamp_dp_ranks
from smg_grpc_servicer.vllm.loads import MAX_INT32, scheduler_load_fields
from smg_grpc_servicer.vllm.ready_capacity import READY_CAPACITY_ATTR

_MISSING = object()


def managed_ranks(engine):
    """Return the global ranks managed by this vLLM frontend."""
    manager = getattr(engine, "logger_manager", None)
    ranks = getattr(manager, "engine_indexes", None)
    if ranks is None:
        engine_core = getattr(engine, "engine_core", None)
        ranks = getattr(engine_core, "engine_ranks_managed", None)
    if ranks is None:
        config = getattr(engine, "vllm_config", None)
        parallel = getattr(config, "parallel_config", None)
        size = getattr(parallel, "data_parallel_size", 1)
        # Without a frontend's managed-rank list, only DP=1 is unambiguous.
        ranks = (getattr(parallel, "data_parallel_rank", 0),) if size == 1 else ()
    return sorted(
        {
            rank
            for rank in ranks
            if isinstance(rank, int) and not isinstance(rank, bool) and 0 <= rank <= MAX_INT32
        }
    )


def _rank_candidates(logger, ranks):
    """Return a rank->stats mapping when ``logger`` exposes a rank-addressable
    scheduler stats shape for ``ranks``, or ``None`` when incompatible."""
    per_rank = getattr(logger, "last_scheduler_stats_dict", None)
    if isinstance(per_rank, Mapping):
        return per_rank
    per_engine = getattr(logger, "per_engine_stat_loggers", None)
    if isinstance(per_engine, Mapping) and any(
        rank in per_engine and hasattr(per_engine[rank], "last_scheduler_stats") for rank in ranks
    ):
        return {
            rank: getattr(nested, "last_scheduler_stats", None)
            for rank, nested in per_engine.items()
        }
    if (
        len(ranks) == 1
        and not getattr(logger, "aggregated", False)
        and getattr(logger, "engine_index", ranks[0]) == ranks[0]
        and hasattr(logger, "last_scheduler_stats")
    ):
        return {ranks[0]: getattr(logger, "last_scheduler_stats", None)}
    return None


def supports_load_records(engine) -> bool:
    """Whether ``engine`` exposes a rank-addressable scheduler stats logger."""
    ranks = managed_ranks(engine)
    if not ranks:
        return False
    manager = getattr(engine, "logger_manager", None)
    return any(
        _rank_candidates(logger, ranks) is not None
        for logger in getattr(manager, "stat_loggers", None) or []
    )


def _stats_for_rank(stat_loggers, ranks, rank):
    """Return the first rank-addressable stats snapshot for ``rank``, or ``None``."""
    for logger in stat_loggers:
        per_rank = getattr(logger, "last_scheduler_stats_dict", None)
        if isinstance(per_rank, Mapping):
            stats = per_rank.get(rank)
            if stats is not None:
                return stats
            continue
        per_engine = getattr(logger, "per_engine_stat_loggers", None)
        if isinstance(per_engine, Mapping):
            nested = per_engine.get(rank)
            if nested is not None:
                stats = getattr(nested, "last_scheduler_stats", _MISSING)
                if stats is not _MISSING:
                    if stats is not None:
                        return stats
                    continue
        if (
            len(ranks) == 1
            and not getattr(logger, "aggregated", False)
            and getattr(logger, "engine_index", ranks[0]) == ranks[0]
        ):
            stats = getattr(logger, "last_scheduler_stats", None)
            if stats is not None:
                return stats
    return None


def _scheduler_stats_for_rank(engine, ranks, rank):
    """Collect one managed rank's scheduler snapshot without scanning peers."""
    manager = getattr(engine, "logger_manager", None)
    stats = _stats_for_rank(getattr(manager, "stat_loggers", None) or (), ranks, rank)
    return {rank: stats} if stats is not None else {}


def _scheduler_stats_by_rank(engine, ranks):
    """Collect only rank-addressable snapshots from compatible logger shapes."""
    manager = getattr(engine, "logger_manager", None)
    stat_loggers = tuple(getattr(manager, "stat_loggers", None) or ())
    snapshots = {}
    for rank in ranks:
        stats = _stats_for_rank(stat_loggers, ranks, rank)
        if stats is not None:
            snapshots[rank] = stats
    return snapshots


def _is_nonnegative_int32(value):
    """Accept only counts representable by the protobuf int32 fields."""
    return isinstance(value, int) and not isinstance(value, bool) and 0 <= value <= MAX_INT32


def _normalize_capacity(value):
    """Return a positive protobuf-int32 KV token capacity, or 0 when unknown."""
    return value if _is_nonnegative_int32(value) and value > 0 else 0


def _per_rank_capacities(engine):
    """Return the per-rank KV capacity mapping captured at startup, if any."""
    for owner in (getattr(engine, "engine_core", None), engine):
        capacities = getattr(owner, READY_CAPACITY_ATTR, None)
        if isinstance(capacities, Mapping) and capacities:
            return capacities
    return None


def _capacity_for_rank(rank, capacities, fallback):
    """Resolve one rank's KV capacity without borrowing a peer rank's scalar."""
    if capacities is not None:
        return _normalize_capacity(capacities.get(rank))
    return fallback


def _engine_capacity(engine):
    config = getattr(engine, "vllm_config", None)
    cache = getattr(config, "cache_config", None)
    # This is profiled per DP engine and accounts for hybrid KV-cache groups.
    # num_gpu_blocks can be DP-summed and block multiplication is not group-aware.
    fallback_capacity = _normalize_capacity(getattr(cache, "kv_cache_size_tokens", None))
    capacities = _per_rank_capacities(engine)
    scheduler = getattr(config, "scheduler_config", None)
    max_running = getattr(scheduler, "max_num_seqs", 0)
    if not _is_nonnegative_int32(max_running):
        max_running = 0
    return capacities, fallback_capacity, max_running


def _scheduler_load_from_stats(rank, stats, *, capacity, max_running, trackers=None):
    running = getattr(stats, "num_running_reqs", None)
    waiting = getattr(stats, "num_waiting_reqs", None)
    skipped = getattr(stats, "num_skipped_waiting_reqs", 0)
    if skipped is None:
        skipped = 0
    raw_usage = getattr(stats, "kv_cache_usage", None)
    if isinstance(raw_usage, bool):
        return None
    try:
        usage = float(raw_usage)
    except (TypeError, ValueError, OverflowError):
        return None
    if (
        not all(_is_nonnegative_int32(value) for value in (running, waiting, skipped))
        or not math.isfinite(usage)
        or not 0.0 <= usage <= 1.0
    ):
        return None
    # vLLM V1 already excludes deferred requests (e.g. WAITING_FOR_REMOTE_KVS) from
    # num_waiting_reqs and counts them separately in num_skipped_waiting_reqs.
    total = running + waiting
    if total > MAX_INT32:
        return None

    estimate = trackers.estimate(waiting, rank=rank) if trackers is not None else None
    fields = scheduler_load_fields(
        running,
        waiting,
        usage,
        estimate,
        max_total_num_tokens=capacity,
        max_running_requests=max_running,
    )
    fields["dp_rank"] = rank
    return pb.SchedulerLoad(**fields)


def load_record_lookup(engine, *, trackers=None):
    """Index every managed rank's raw scheduler stats once and convert lazily per rank."""
    ranks = managed_ranks(engine)
    if not ranks:
        return lambda _dp_rank: None
    snapshots = _scheduler_stats_by_rank(engine, ranks)
    capacities, fallback_capacity, max_running = _engine_capacity(engine)
    queued_token_work = trackers is not None
    rank_mask = dp_rank_mask(ranks)
    only_rank = ranks[0] if len(ranks) == 1 else None

    def lookup(dp_rank):
        key = only_rank if dp_rank is None else dp_rank
        stats = snapshots.get(key) if key is not None else None
        if stats is None:
            return None
        load = _scheduler_load_from_stats(
            key,
            stats,
            capacity=_capacity_for_rank(key, capacities, fallback_capacity),
            max_running=max_running,
            trackers=trackers,
        )
        if load is None:
            return None
        record = engine_load_from(load, queued_token_work=queued_token_work)
        stamp_dp_ranks(record, ranks, rank_mask)
        return record

    return lookup


def build_loads_response(engine, request, version="", *, trackers=None):
    """Build cached per-rank loads; omit missing or invalid telemetry."""
    ranks = managed_ranks(engine)
    requested_rank = request.dp_rank if request.HasField("dp_rank") else None
    if requested_rank is not None and requested_rank not in ranks:
        raise ValueError(f"DP rank {requested_rank} is not managed by this engine: {ranks}")

    if requested_rank is not None:
        snapshots = _scheduler_stats_for_rank(engine, ranks, requested_rank)
    else:
        snapshots = _scheduler_stats_by_rank(engine, ranks)

    capacities, fallback_capacity, max_running = _engine_capacity(engine)

    loads = []
    for rank, stats in sorted(snapshots.items()):
        load = _scheduler_load_from_stats(
            rank,
            stats,
            capacity=_capacity_for_rank(rank, capacities, fallback_capacity),
            max_running=max_running,
            trackers=trackers,
        )
        if load is not None:
            loads.append(load)

    response_fields = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "version": version,
        "dp_rank_count": max(len(loads), len(ranks)) if requested_rank is None else len(loads),
        "loads": loads,
    }
    if "dp_rank_count_verified" in pb.GetLoadsResponse.DESCRIPTOR.fields_by_name:
        response_fields["dp_rank_count_verified"] = (
            bool(loads) if requested_rank is not None else bool(ranks)
        )
    return pb.GetLoadsResponse(**response_fields)
