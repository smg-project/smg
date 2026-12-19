"""Conversion of TokenSpeed scheduler load replies into the gateway's protobuf.

Kept free of engine imports so the field mapping can be unit-tested without
TokenSpeed installed (see grpc_servicer/tests/test_tokenspeed_loads.py),
the same split the SGLang side uses.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from typing import Any

from smg_grpc_proto import tokenspeed_scheduler_pb2
from smg_grpc_proto.generated import common_pb2

from smg_grpc_servicer.load_record import dp_rank_mask, engine_load_from, stamp_dp_ranks
from smg_grpc_servicer.tokenspeed.config_view import EngineConfigView


def running_window(server_args: Any) -> int:
    """The per-rank scheduler admission window, or 0 when unknown.

    TokenSpeed splits the global ``max_num_seqs`` across attention-DP ranks,
    rounding down. Load records describe one rank, so their window must use
    the same units as their running and waiting request counts.
    """
    args = EngineConfigView(server_args).server_args
    return args.running_window // (args.attention_dp_size or 1)


def convert_load_to_protobuf(
    load_output: Any,
    *,
    page_size: int,
    max_total_num_tokens: int,
    max_running_requests: int,
) -> tokenspeed_scheduler_pb2.SchedulerLoad:
    """Convert one rank's ``GetLoadReqOutput`` to a protobuf ``SchedulerLoad``.

    The reply counts ``num_reqs`` as running + waiting and reports KV usage in
    pages, so running requests and used tokens are derived here.
    """
    num_waiting_reqs = int(load_output.num_waiting_reqs)
    num_total_reqs = int(load_output.num_reqs)
    num_used_tokens = int(load_output.num_pages) * page_size
    return tokenspeed_scheduler_pb2.SchedulerLoad(
        dp_rank=int(load_output.dp_rank),
        num_running_reqs=max(0, num_total_reqs - num_waiting_reqs),
        num_waiting_reqs=num_waiting_reqs,
        num_total_reqs=num_total_reqs,
        num_used_tokens=num_used_tokens,
        max_total_num_tokens=max_total_num_tokens,
        token_usage=(num_used_tokens / max_total_num_tokens if max_total_num_tokens > 0 else 0.0),
        max_running_requests=max_running_requests,
    )


def convert_snapshot_to_protobuf(
    snapshot: Any,
    *,
    max_total_num_tokens: int,
    max_running_requests: int,
) -> tokenspeed_scheduler_pb2.SchedulerLoad:
    """Keep allocator occupancy separate from the model's admission capacity.

    Native page counts are LCM allocator blocks, not prefix-sized token pages.
    Hybrid packing and state reservations prevent an exact token count from
    being derived from those blocks. Express used capacity as a token-budget
    equivalent instead; admission/finish traces report actual cached tokens.
    Cached blocks are resident but reclaimable; only active blocks exert pressure.
    Resident tokens come from engines whose snapshot counts them.
    """
    load = tokenspeed_scheduler_pb2.SchedulerLoad(
        dp_rank=int(snapshot.dp_rank),
        num_running_reqs=int(snapshot.num_running_reqs),
        num_waiting_reqs=int(snapshot.num_waiting_reqs),
        num_total_reqs=int(snapshot.num_running_reqs + snapshot.num_waiting_reqs),
        num_used_tokens=(
            int(snapshot.num_used_pages) * max_total_num_tokens // snapshot.max_total_pages
        ),
        max_total_num_tokens=max_total_num_tokens,
        token_usage=snapshot.num_used_pages / snapshot.max_total_pages,
        active_token_usage=snapshot.num_active_pages / snapshot.max_total_pages,
        max_running_requests=max_running_requests,
    )
    resident = getattr(snapshot, "num_resident_tokens", None)
    if resident is not None and "num_resident_tokens" in load.DESCRIPTOR.fields_by_name:
        load.num_resident_tokens = int(resident)
    return load


def load_record(
    snapshots: Iterable[Any],
    dp_rank: int | None,
    *,
    max_total_num_tokens: int,
    max_running_requests: int,
) -> common_pb2.EngineLoad | None:
    """The load record the KV-event stream carries for ``dp_rank`` (the
    lowest fresh rank when the batch names none), from the engine's native
    snapshot replica as ``GetLoads`` converts it (:func:`convert_snapshot_to_protobuf`);
    ``None`` while no fresh snapshot exists, and for a named rank whose
    snapshot has expired: its batches go without a record rather than with
    another rank's figures (the rule ``GetLoads`` applies to a partial
    replica). The scheduler reports no queued token-work on this wire, so
    the record leaves it unset, as the poll does.
    """
    snapshots = list(snapshots)
    if not snapshots:
        return None
    if dp_rank is None:
        chosen = min(snapshots, key=lambda s: int(s.dp_rank))
    else:
        chosen = next((s for s in snapshots if int(s.dp_rank) == dp_rank), None)
        if chosen is None:
            return None
    load = convert_snapshot_to_protobuf(
        chosen,
        max_total_num_tokens=max_total_num_tokens,
        max_running_requests=max_running_requests,
    )
    return engine_load_from(load, queued_token_work=False)


def load_record_lookup(
    snapshots: Iterable[Any],
    *,
    max_total_num_tokens: int,
    max_running_requests: int,
    dp_rank_count: int | None = None,
) -> Callable[[int | None], common_pb2.EngineLoad | None]:
    """Index one fresh-snapshot read by ``dp_rank`` for O(1) per-rank lookup."""
    by_rank: dict[int, Any] = {}
    lowest_rank: int | None = None
    for snapshot in snapshots:
        rank = int(snapshot.dp_rank)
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
        load = convert_snapshot_to_protobuf(
            chosen,
            max_total_num_tokens=max_total_num_tokens,
            max_running_requests=max_running_requests,
        )
        record = engine_load_from(load, queued_token_work=False)
        if ranks is not None:
            stamp_dp_ranks(record, ranks, mask=rank_mask)
        return record

    return lookup
