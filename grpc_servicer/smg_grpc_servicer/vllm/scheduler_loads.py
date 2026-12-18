"""Read cached vLLM scheduler loads without dispatching engine work."""

import math
from collections.abc import Mapping
from datetime import datetime, timezone

from smg_grpc_proto import vllm_engine_pb2 as pb

from smg_grpc_servicer.vllm.loads import scheduler_load_fields

_MAX_INT32 = 2**31 - 1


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
            if isinstance(rank, int) and not isinstance(rank, bool) and 0 <= rank <= _MAX_INT32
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


def _scheduler_stats_for_rank(engine, ranks, rank):
    """Collect one managed rank's scheduler snapshot without scanning peers."""
    manager = getattr(engine, "logger_manager", None)
    for logger in getattr(manager, "stat_loggers", None) or []:
        per_rank = getattr(logger, "last_scheduler_stats_dict", None)
        if isinstance(per_rank, Mapping):
            stats = per_rank.get(rank)
            if stats is not None:
                return {rank: stats}
            continue
        per_engine = getattr(logger, "per_engine_stat_loggers", None)
        if isinstance(per_engine, Mapping):
            nested = per_engine.get(rank)
            if nested is not None and hasattr(nested, "last_scheduler_stats"):
                stats = getattr(nested, "last_scheduler_stats", None)
                if stats is not None:
                    return {rank: stats}
                continue
        if (
            len(ranks) == 1
            and not getattr(logger, "aggregated", False)
            and getattr(logger, "engine_index", ranks[0]) == ranks[0]
            and hasattr(logger, "last_scheduler_stats")
        ):
            stats = getattr(logger, "last_scheduler_stats", None)
            if stats is not None:
                return {rank: stats}
    return {}


def _scheduler_stats_by_rank(engine, ranks):
    """Collect only rank-addressable snapshots from compatible logger shapes."""
    manager = getattr(engine, "logger_manager", None)
    snapshots = {}
    for logger in getattr(manager, "stat_loggers", None) or []:
        candidates = _rank_candidates(logger, ranks)
        if candidates is None:
            continue

        for rank in ranks:
            stats = candidates.get(rank)
            if stats is not None:
                snapshots.setdefault(rank, stats)
    return snapshots


def _is_nonnegative_int32(value):
    """Accept only counts representable by the protobuf int32 fields."""
    return isinstance(value, int) and not isinstance(value, bool) and 0 <= value <= _MAX_INT32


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

    config = getattr(engine, "vllm_config", None)
    cache = getattr(config, "cache_config", None)
    # This is profiled per DP engine and accounts for hybrid KV-cache groups.
    # num_gpu_blocks can be DP-summed and block multiplication is not group-aware.
    capacity = getattr(cache, "kv_cache_size_tokens", None)
    if not _is_nonnegative_int32(capacity) or capacity == 0:
        capacity = 0
    scheduler = getattr(config, "scheduler_config", None)
    max_running = getattr(scheduler, "max_num_seqs", 0)
    if not _is_nonnegative_int32(max_running):
        max_running = 0

    loads = []
    for rank, stats in sorted(snapshots.items()):
        running = getattr(stats, "num_running_reqs", None)
        waiting = getattr(stats, "num_waiting_reqs", None)
        skipped = getattr(stats, "num_skipped_waiting_reqs", 0)
        try:
            usage = float(getattr(stats, "kv_cache_usage", None))
        except (TypeError, ValueError, OverflowError):
            continue
        if (
            not all(_is_nonnegative_int32(value) for value in (running, waiting, skipped))
            or not math.isfinite(usage)
            or not 0.0 <= usage <= 1.0
        ):
            continue
        waiting += skipped
        total = running + waiting
        if waiting > _MAX_INT32 or total > _MAX_INT32:
            continue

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
        loads.append(pb.SchedulerLoad(**fields))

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
