"""Engine-free regression coverage for vLLM per-DP GetLoads."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace as NS

import pytest
from smg_grpc_proto import vllm_engine_pb2 as pb

_PATH = Path(__file__).parents[1] / "smg_grpc_servicer" / "vllm" / "scheduler_loads.py"
_SPEC = importlib.util.spec_from_file_location("vllm_loads", _PATH)
loads = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(loads)


def stats(running=0, waiting=0, usage=0.0, skipped=0):
    """Build one scheduler snapshot including skipped waiting requests."""
    return NS(
        num_running_reqs=running,
        num_waiting_reqs=waiting,
        num_skipped_waiting_reqs=skipped,
        kv_cache_usage=usage,
    )


def engine(loggers, ranks=(0, 1, 2, 3), capacity=1000):
    """Build a frontend with global ranks and per-engine profiled capacity."""
    cache = NS(kv_cache_size_tokens=capacity, num_gpu_blocks=99999, block_size=128)
    return NS(
        logger_manager=NS(stat_loggers=loggers, engine_indexes=list(ranks)),
        vllm_config=NS(
            parallel_config=NS(data_parallel_size=4),
            cache_config=cache,
            scheduler_config=NS(max_num_seqs=256),
        ),
    )


@pytest.fixture
def dp4():
    """Expose four distinct ranks alongside a deliberately different aggregate."""
    per_rank = {rank: stats(rank + 1, rank, (rank + 1) / 8, skipped=rank) for rank in range(4)}
    aggregate = NS(
        last_scheduler_stats_dict=per_rank,
        last_scheduler_stats=stats(999, 999, 0.99),
        aggregated=True,
    )
    return engine([NS(), aggregate])


def test_distinct_dp4_loads_with_per_engine_capacity(dp4):
    """Use per-engine capacity and exclude skipped deferred requests from runnable waiting."""
    result = loads.build_loads_response(dp4, pb.GetLoadsRequest(), "test-version")
    assert result.version == "test-version"
    assert result.timestamp
    assert result.dp_rank_count == 4
    assert [item.dp_rank for item in result.loads] == [0, 1, 2, 3]
    assert [item.num_running_reqs for item in result.loads] == [1, 2, 3, 4]
    assert [item.num_waiting_reqs for item in result.loads] == [0, 1, 2, 3]
    assert [item.num_total_reqs for item in result.loads] == [1, 3, 5, 7]
    assert [item.num_used_tokens for item in result.loads] == [125, 250, 375, 500]
    assert all(item.max_total_num_tokens == 1000 for item in result.loads)
    assert all(item.max_running_requests == 256 for item in result.loads)


@pytest.mark.parametrize("rank", range(4))
def test_rank_filter_including_explicit_zero(dp4, rank):
    """An explicitly selected rank, including zero, is the only returned entry."""
    result = loads.build_loads_response(dp4, pb.GetLoadsRequest(dp_rank=rank))
    assert [(item.dp_rank, item.num_running_reqs) for item in result.loads] == [(rank, rank + 1)]


@pytest.mark.parametrize("rank", [-1, 4, 100])
def test_unmanaged_rank_is_rejected(dp4, rank):
    """Reject filters outside this frontend rather than returning another rank."""
    with pytest.raises(ValueError, match="not managed"):
        loads.build_loads_response(dp4, pb.GetLoadsRequest(dp_rank=rank))


def test_aggregate_disabled_loggers_preserve_nonzero_global_ranks():
    """Nested loggers retain global rank IDs and omit missing snapshots."""
    nested = NS(
        per_engine_stat_loggers={
            4: NS(last_scheduler_stats=stats(7, usage=0.25)),
            5: NS(last_scheduler_stats=None),
        }
    )
    e = engine([nested], (4, 5))
    del e.logger_manager.engine_indexes
    e.engine_core = NS(engine_ranks_managed=[4, 5])

    result = loads.build_loads_response(e, pb.GetLoadsRequest())
    assert result.dp_rank_count == 2
    assert getattr(result, "dp_rank_count_verified", True) is True
    assert [(item.dp_rank, item.num_running_reqs) for item in result.loads] == [(4, 7)]
    assert loads.build_loads_response(e, pb.GetLoadsRequest(dp_rank=4)).dp_rank_count == 1
    assert not loads.build_loads_response(e, pb.GetLoadsRequest(dp_rank=5)).loads


@pytest.mark.parametrize("ranks", [(0,), (0, 1, 2, 3)])
def test_rank_dictionary_never_falls_back_to_aggregate(ranks):
    """An empty per-rank dictionary does not authorize a scalar fallback."""
    aggregate = NS(
        last_scheduler_stats_dict={},
        last_scheduler_stats=stats(999, usage=0.99),
        aggregated=True,
    )
    assert not loads.build_loads_response(engine([aggregate], ranks), pb.GetLoadsRequest()).loads


def test_scalar_snapshot_only_for_single_nonaggregate_rank():
    """Scalar telemetry is usable only when its rank is unambiguous."""
    logger = NS(last_scheduler_stats=stats(7, usage=0.25), aggregated=False)
    assert not loads.build_loads_response(engine([logger]), pb.GetLoadsRequest()).loads
    result = loads.build_loads_response(engine([logger], (5,)), pb.GetLoadsRequest())
    assert [(item.dp_rank, item.num_running_reqs) for item in result.loads] == [(5, 7)]
    logger.aggregated = True
    assert not loads.build_loads_response(engine([logger], (5,)), pb.GetLoadsRequest()).loads


def test_missing_logger_is_not_reported_as_idle(dp4):
    """Disabled stats yield no idle rank, while known managed ranks keep their count."""
    dp4.logger_manager.stat_loggers = []
    whole = loads.build_loads_response(dp4, pb.GetLoadsRequest())
    assert not whole.loads
    assert whole.dp_rank_count == 4
    single = loads.build_loads_response(dp4, pb.GetLoadsRequest(dp_rank=0))
    assert not single.loads
    assert single.dp_rank_count == 0
    dp4.logger_manager = None
    assert not loads.build_loads_response(dp4, pb.GetLoadsRequest()).loads


def test_idle_snapshot_is_reported():
    """A valid zero snapshot remains distinguishable from absent stats."""
    logger = NS(last_scheduler_stats=stats(), aggregated=False)
    result = loads.build_loads_response(engine([logger], (0,)), pb.GetLoadsRequest())
    assert result.dp_rank_count == 1
    assert result.loads[0].num_used_tokens == 0


@pytest.mark.parametrize("capacity", [None, False, True, 0, -1, 2**31])
def test_unknown_capacity_never_uses_dp_summed_gpu_blocks(dp4, capacity):
    """Unknown capacity never falls back to a DP-summed block count."""
    dp4.vllm_config.cache_config.kv_cache_size_tokens = capacity
    result = loads.build_loads_response(dp4, pb.GetLoadsRequest())
    assert all(item.max_total_num_tokens == item.num_used_tokens == 0 for item in result.loads)
    assert result.loads[3].token_usage == 0.5


def test_capacity_int32_boundary_is_representable():
    """The largest valid capacity fits the protobuf without overflow."""
    logger = NS(last_scheduler_stats=stats(usage=1.0), aggregated=False)
    result = loads.build_loads_response(engine([logger], (0,), 2**31 - 1), pb.GetLoadsRequest())
    assert result.loads[0].max_total_num_tokens == 2**31 - 1
    assert result.loads[0].num_used_tokens == 2**31 - 1


@pytest.mark.parametrize("usage", [None, False, True, float("nan"), float("inf"), -0.1, 1.1])
def test_invalid_usage_is_omitted(usage):
    """Nonfinite, boolean, and out-of-range utilization omit the snapshot."""
    logger = NS(last_scheduler_stats=stats(running=1, usage=usage), aggregated=False)
    eng = engine([logger], (0,))
    assert not loads.build_loads_response(eng, pb.GetLoadsRequest()).loads
    assert loads.load_record_lookup(eng)(0) is None


@pytest.mark.parametrize(
    ("running", "waiting", "skipped"),
    [
        (-1, 0, 0),
        (0, -1, 0),
        (0, 0, -1),
        (True, 0, 0),
        (0, 0, True),
        (2**31, 0, 0),
        (0, 2**31, 0),
        (0, 0, 2**31),
        (2**31 - 1, 1, 0),
    ],
)
def test_invalid_or_overflowing_request_counts_are_omitted(running, waiting, skipped):
    """Invalid protobuf counts must omit a snapshot instead of raising."""
    logger = NS(
        last_scheduler_stats=stats(running, waiting, usage=0.25, skipped=skipped),
        aggregated=False,
    )
    assert not loads.build_loads_response(engine([logger], (0,)), pb.GetLoadsRequest()).loads


def test_optional_sections_do_not_hide_core_metrics(dp4):
    """Optional section names leave core load telemetry available."""
    request = pb.GetLoadsRequest(include=["core", "disagg", "queues", "memory"])
    assert loads.build_loads_response(dp4, request).dp_rank_count == 4


def test_rank_estimates_preserve_upstream_metrics_without_cross_rank_leakage(dp4):
    """Read the upstream tracker per rank without mixing request estimates."""
    from smg_grpc_servicer.vllm.loads import LoadTracker

    trackers = LoadTracker(clock=lambda: 1000.0)
    rank1 = trackers
    rank1.submitted("started", 100, rank=1)
    rank1.first_output("started", 100, 50, rank=1)
    rank1.submitted("waiting", 400, rank=1)
    rank1.generated(200, rank=1)
    result = loads.build_loads_response(dp4, pb.GetLoadsRequest(), trackers=trackers)
    assert result.loads[1].num_waiting_uncached_tokens == 200
    assert result.loads[1].gen_throughput == 100.0
    assert result.loads[1].cache_hit_rate == 0.5
    assert result.loads[1].utilization == result.loads[1].token_usage
    assert result.loads[0].gen_throughput == 0.0
    assert result.loads[2].num_waiting_uncached_tokens == 0
    rank1.finished("waiting")
    assert rank1.pending() == 0


def test_single_nonzero_rank_retains_unassigned_request_estimates():
    """Preserve the upstream resolver for an unpinned single-rank request."""
    from smg_grpc_servicer.vllm.loads import LoadTracker

    trackers = LoadTracker(clock=lambda: 1000.0, rank_of=lambda _: 5)
    trackers.submitted("waiting", 300, rank=None)
    e = engine([NS(last_scheduler_stats=stats(waiting=1))], (5,))
    result = loads.build_loads_response(e, pb.GetLoadsRequest(), trackers=trackers)
    assert result.loads[0].dp_rank == 5
    assert result.loads[0].num_waiting_uncached_tokens == 300


def test_cluster_size_does_not_invent_managed_global_ranks():
    """Cluster size alone does not identify a frontend managed-rank slice."""
    e = engine([NS(last_scheduler_stats_dict={0: stats()})])
    del e.logger_manager.engine_indexes
    assert loads.managed_ranks(e) == []
    assert not loads.build_loads_response(e, pb.GetLoadsRequest()).loads
    e.vllm_config.parallel_config.data_parallel_size = 1
    assert loads.managed_ranks(e) == [0]


def test_missing_tracker_omits_estimate_fields(dp4, monkeypatch):
    """Missing estimates stay absent before proto3 scalar defaults erase presence."""
    constructed_fields = []

    def scheduler_load(**fields):
        """Capture field presence at the protobuf construction boundary."""
        constructed_fields.append(fields)
        return pb.SchedulerLoad(**fields)

    monkeypatch.setattr(
        loads, "pb", NS(SchedulerLoad=scheduler_load, GetLoadsResponse=pb.GetLoadsResponse)
    )
    result = loads.build_loads_response(dp4, pb.GetLoadsRequest())

    assert result.dp_rank_count == len(constructed_fields) == 4
    for fields in constructed_fields:
        assert "num_waiting_uncached_tokens" not in fields
        assert "gen_throughput" not in fields
        assert "cache_hit_rate" not in fields


def test_unpinned_request_estimates_follow_upstream_routing(dp4):
    """The engine's eventual route decides which rank gets queued token work."""
    from smg_grpc_servicer.vllm.loads import LoadTracker

    routed = {}
    tracker = LoadTracker(rank_of=routed.get)
    tracker.submitted("pending", 300, rank=None)
    before = loads.build_loads_response(dp4, pb.GetLoadsRequest(), trackers=tracker)
    assert all(load.num_waiting_uncached_tokens == 0 for load in before.loads)
    routed["pending"] = 2
    after = loads.build_loads_response(dp4, pb.GetLoadsRequest(), trackers=tracker)
    assert [load.num_waiting_uncached_tokens for load in after.loads] == [0, 0, 300, 0]


@pytest.mark.parametrize("logger_rank", [-1, 0, 4])
def test_scalar_snapshot_cannot_override_its_explicit_rank(logger_rank):
    """A scalar with a different or aggregate engine index is not rank five."""
    logger = NS(engine_index=logger_rank, last_scheduler_stats=stats(7, usage=0.25))
    assert not loads.build_loads_response(engine([logger], (5,)), pb.GetLoadsRequest()).loads


def test_single_engine_fallback_preserves_configured_global_rank():
    """Without managed-rank lists, a single engine retains its configured rank."""
    e = engine([NS(last_scheduler_stats=stats(7))], (5,))
    del e.logger_manager.engine_indexes
    e.vllm_config.parallel_config = NS(data_parallel_size=1, data_parallel_rank=5)
    assert loads.managed_ranks(e) == [5]
    assert loads.build_loads_response(e, pb.GetLoadsRequest()).loads[0].dp_rank == 5


def _get_loads_rpc():
    """Compile the real GetLoads RPC from servicer.py without importing vLLM."""
    import ast

    import grpc

    source = _PATH.with_name("servicer.py")
    method = next(
        node
        for node in ast.walk(ast.parse(source.read_text()))
        if isinstance(node, ast.AsyncFunctionDef) and node.name == "GetLoads"
    )
    namespace = dict(
        vllm_engine_pb2=pb,
        grpc=grpc,
        VLLM_VERSION="test",
        build_loads_response=loads.build_loads_response,
    )
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(source), "exec"), namespace)
    return namespace["GetLoads"]


@pytest.mark.asyncio
async def test_get_loads_rejects_unmanaged_rank_with_invalid_argument(dp4):
    """The real RPC maps invalid rank filters to gRPC INVALID_ARGUMENT."""
    import grpc

    get_loads = _get_loads_rpc()

    async def abort(code, details):
        """Capture the status emitted by the RPC without starting a server."""
        assert code == grpc.StatusCode.INVALID_ARGUMENT
        assert "not managed" in details
        raise RuntimeError("aborted")

    with pytest.raises(RuntimeError, match="aborted"):
        await get_loads(NS(engine=dp4, _loads=None), pb.GetLoadsRequest(dp_rank=9), NS(abort=abort))


def test_supports_load_records_distinguishes_disabled_from_empty_snapshots(dp4):
    """Compatible loggers with empty snapshots stay supported; disabled ones do not."""
    assert loads.supports_load_records(dp4) is True
    # Temporarily empty per-rank dict and None scalar snapshot remain supported.
    assert loads.supports_load_records(engine([NS(last_scheduler_stats_dict={})], (0, 1))) is True
    assert (
        loads.supports_load_records(engine([NS(last_scheduler_stats=None, aggregated=False)], (0,)))
        is True
    )
    assert (
        loads.supports_load_records(
            engine([NS(per_engine_stat_loggers={4: NS(last_scheduler_stats=None)})], (4, 5))
        )
        is True
    )
    # Disabled stats, Prometheus-only loggers, wrong ranks and multi-rank scalars are unsupported.
    dp4.logger_manager.stat_loggers = []
    assert loads.supports_load_records(dp4) is False
    dp4.logger_manager = None
    assert loads.supports_load_records(dp4) is False
    assert loads.supports_load_records(engine([NS()], (0,))) is False
    assert loads.supports_load_records(engine([NS(last_scheduler_stats=stats())], (0, 1))) is False
    assert (
        loads.supports_load_records(
            engine([NS(last_scheduler_stats=stats(), aggregated=True)], (0,))
        )
        is False
    )
    assert (
        loads.supports_load_records(
            engine([NS(last_scheduler_stats=stats(), engine_index=0)], (5,))
        )
        is False
    )
    no_ranks = engine([NS(last_scheduler_stats_dict={0: stats()})])
    del no_ranks.logger_manager.engine_indexes
    assert loads.supports_load_records(no_ranks) is False


@pytest.mark.parametrize("shape", ["aggregated_logger", "per_engine_loggers"])
def test_single_rank_get_loads_reads_only_the_requested_rank(shape):
    """Filtering GetLoads to one dp_rank must do an O(1) lookup, not collect every rank."""
    from collections.abc import Mapping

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

    stats_reads = 0

    class CountingStatsLogger:
        def __init__(self, value):
            self._value = value

        @property
        def last_scheduler_stats(self):
            nonlocal stats_reads
            stats_reads += 1
            return self._value

    ranks = tuple(range(8))
    raw = {rank: stats(rank + 1, rank, (rank + 1) / 10.0) for rank in ranks}
    if shape == "aggregated_logger":
        counted = CountingMapping(raw)
        logger = NS(last_scheduler_stats_dict=counted)
    else:
        counted = CountingMapping({rank: CountingStatsLogger(value) for rank, value in raw.items()})
        logger = NS(per_engine_stat_loggers=counted)

    result = loads.build_loads_response(engine([logger], ranks), pb.GetLoadsRequest(dp_rank=3))
    assert [(item.dp_rank, item.num_running_reqs) for item in result.loads] == [(3, 4)]
    assert counted.lookups == 1
    if shape == "per_engine_loggers":
        assert stats_reads == 1


@pytest.mark.parametrize(
    "loggers,ranks,expected_by_rank",
    [
        pytest.param(
            [NS(last_scheduler_stats_dict={0: stats(1, 0, 0.1), 1: stats(2, 1, 0.2)})],
            (0, 1),
            {0: 1, 1: 2},
            id="dict",
        ),
        pytest.param(
            [
                NS(
                    per_engine_stat_loggers={
                        0: NS(last_scheduler_stats=stats(3, 0, 0.1)),
                        1: NS(last_scheduler_stats=None),
                    }
                )
            ],
            (0, 1),
            {0: 3},
            id="per_engine",
        ),
        pytest.param(
            [
                NS(last_scheduler_stats_dict={0: stats(4, 0, 0.1)}),
                NS(
                    per_engine_stat_loggers={
                        0: NS(last_scheduler_stats=stats(99, 0, 0.9)),
                        1: NS(last_scheduler_stats=stats(5, 0, 0.2)),
                    }
                ),
            ],
            (0, 1),
            {0: 4, 1: 5},
            id="two_loggers_fallback",
        ),
        pytest.param(
            [NS(last_scheduler_stats=stats(6, 0, 0.3), aggregated=False, engine_index=5)],
            (5,),
            {5: 6},
            id="scalar_single_rank",
        ),
        pytest.param(
            [NS(last_scheduler_stats=stats(7, 0, 0.3), aggregated=True, engine_index=5)],
            (5,),
            {},
            id="scalar_aggregated_rejected",
        ),
        pytest.param(
            [NS(last_scheduler_stats=stats(8, 0, 0.3), aggregated=False, engine_index=0)],
            (5,),
            {},
            id="scalar_mismatched_engine_index_rejected",
        ),
        pytest.param(
            [
                NS(
                    per_engine_stat_loggers={0: NS(last_scheduler_stats=None)},
                    last_scheduler_stats=stats(9, 0, 0.1),
                )
            ],
            (0,),
            {},
            id="per_engine_none_blocks_scalar_fallback",
        ),
        pytest.param(
            [
                NS(
                    per_engine_stat_loggers={0: NS()},
                    last_scheduler_stats=stats(9, 0, 0.1),
                )
            ],
            (0,),
            {0: 9},
            id="per_engine_missing_attr_falls_through_to_scalar",
        ),
    ],
)
def test_single_rank_and_all_rank_get_loads_agree_across_logger_shapes(
    loggers, ranks, expected_by_rank
):
    eng = engine(loggers, ranks)
    all_resp = loads.build_loads_response(eng, pb.GetLoadsRequest())
    assert {item.dp_rank: item.num_running_reqs for item in all_resp.loads} == expected_by_rank
    for rank in ranks:
        single_resp = loads.build_loads_response(eng, pb.GetLoadsRequest(dp_rank=rank))
        expected = [item for item in all_resp.loads if item.dp_rank == rank]
        assert list(single_resp.loads) == expected


def test_waiting_uncached_tokens_overflow_clamps_without_dropping_ranks(dp4):
    """Queued token estimates above int32 max clamp without dropping any rank."""
    from smg_grpc_servicer.vllm.loads import LoadTracker

    max_int32 = 2**31 - 1
    trackers = LoadTracker(clock=lambda: 1000.0)
    trackers.submitted("normal", 400, rank=1)
    trackers.submitted("big-a", 2**30, rank=2)
    trackers.submitted("big-b", 2**30, rank=2)

    result = loads.build_loads_response(dp4, pb.GetLoadsRequest(), trackers=trackers)
    assert [item.dp_rank for item in result.loads] == [0, 1, 2, 3]
    assert [item.num_waiting_uncached_tokens for item in result.loads] == [0, 400, max_int32, 0]

    lookup = loads.load_record_lookup(dp4, trackers=trackers)
    assert lookup(1).waiting_uncached_tokens == 400
    assert lookup(2).waiting_uncached_tokens == max_int32


@pytest.mark.asyncio
async def test_get_loads_clamps_overflowing_waiting_uncached_tokens_instead_of_aborting(dp4):
    """Unfiltered GetLoads clamps overflowing queued work rather than aborting."""
    from smg_grpc_servicer.vllm.loads import LoadTracker

    max_int32 = 2**31 - 1
    get_loads = _get_loads_rpc()

    async def abort(code, details):
        raise AssertionError(f"unexpected abort: {code}: {details}")

    trackers = LoadTracker(clock=lambda: 1000.0)
    trackers.submitted("normal", 400, rank=1)
    trackers.submitted("big-a", 2**30, rank=2)
    trackers.submitted("big-b", 2**30, rank=2)

    result = await get_loads(NS(engine=dp4, _loads=trackers), pb.GetLoadsRequest(), NS(abort=abort))
    assert [item.dp_rank for item in result.loads] == [0, 1, 2, 3]
    assert [item.num_waiting_uncached_tokens for item in result.loads] == [0, 400, max_int32, 0]


def test_negative_waiting_uncached_tokens_estimate_clamps_to_zero(dp4):
    """Negative queued token estimates clamp to zero for GetLoads and load records."""
    from smg_grpc_servicer.vllm.loads import LoadEstimate

    by_rank = {
        1: LoadEstimate(queued_token_work=-5),
        2: LoadEstimate(queued_token_work=-(2**31) - 1),
    }
    trackers = NS(estimate=lambda _waiting, *, rank: by_rank.get(rank, LoadEstimate()))

    result = loads.build_loads_response(dp4, pb.GetLoadsRequest(), trackers=trackers)
    assert [item.dp_rank for item in result.loads] == [0, 1, 2, 3]
    assert [item.num_waiting_uncached_tokens for item in result.loads] == [0, 0, 0, 0]

    lookup = loads.load_record_lookup(dp4, trackers=trackers)
    for rank in (1, 2):
        record = lookup(rank)
        assert record.HasField("waiting_uncached_tokens")
        assert record.waiting_uncached_tokens == 0


def test_unequal_per_rank_capacities_report_each_ranks_own_tokens_on_poll_and_push(dp4):
    """Per-rank capacities override the frontend scalar on both GetLoads and load records."""
    from smg_grpc_servicer.vllm.ready_capacity import READY_CAPACITY_ATTR

    dp4.vllm_config.cache_config.kv_cache_size_tokens = 1000
    dp4.engine_core = NS(**{READY_CAPACITY_ATTR: {0: 1000, 1: 2000, 2: 4000, 3: 8000}})

    # dp4 usages are 1/8, 2/8, 3/8, 4/8.
    expected_caps = [1000, 2000, 4000, 8000]
    expected_used = [125, 500, 1500, 4000]

    all_resp = loads.build_loads_response(dp4, pb.GetLoadsRequest())
    assert [item.max_total_num_tokens for item in all_resp.loads] == expected_caps
    assert [item.num_used_tokens for item in all_resp.loads] == expected_used

    lookup = loads.load_record_lookup(dp4)
    for rank, cap, used in zip(range(4), expected_caps, expected_used, strict=True):
        pinned = loads.build_loads_response(dp4, pb.GetLoadsRequest(dp_rank=rank))
        assert [(item.max_total_num_tokens, item.num_used_tokens) for item in pinned.loads] == [
            (cap, used)
        ]
        record = lookup(rank)
        assert (record.max_total_num_tokens, record.num_used_tokens) == (cap, used)


def test_rank_without_declared_capacity_reports_zero_and_never_borrows_peer_scalar(dp4):
    """A rank with None, zero or absent per-rank capacity reports 0 instead of a peer's scalar."""
    from smg_grpc_servicer.vllm.ready_capacity import READY_CAPACITY_ATTR

    dp4.vllm_config.cache_config.kv_cache_size_tokens = 1000
    dp4.engine_core = NS(**{READY_CAPACITY_ATTR: {0: 1000, 1: None, 2: 0}})

    all_resp = loads.build_loads_response(dp4, pb.GetLoadsRequest())
    assert [item.max_total_num_tokens for item in all_resp.loads] == [1000, 0, 0, 0]
    assert [item.num_used_tokens for item in all_resp.loads] == [125, 0, 0, 0]
    assert all_resp.loads[3].token_usage == 0.5

    lookup = loads.load_record_lookup(dp4)
    assert (lookup(0).max_total_num_tokens, lookup(0).num_used_tokens) == (1000, 125)
    for rank in (1, 2, 3):
        pinned = loads.build_loads_response(dp4, pb.GetLoadsRequest(dp_rank=rank))
        assert pinned.loads[0].max_total_num_tokens == 0
        assert pinned.loads[0].num_used_tokens == 0
        record = lookup(rank)
        assert (record.max_total_num_tokens, record.num_used_tokens) == (0, 0)


@pytest.mark.parametrize("bad_capacity", [None, False, True, 0, -1, 2**31, "1000"])
def test_invalid_per_rank_capacity_maps_to_zero_without_falling_back_to_scalar(dp4, bad_capacity):
    """Invalid per-rank values become 0 while valid peer capacities and int32 max survive."""
    from smg_grpc_servicer.vllm.ready_capacity import READY_CAPACITY_ATTR

    dp4.vllm_config.cache_config.kv_cache_size_tokens = 9999
    dp4.engine_core = NS(**{READY_CAPACITY_ATTR: {0: bad_capacity, 1: 2**31 - 1}})

    all_resp = loads.build_loads_response(dp4, pb.GetLoadsRequest())
    assert [item.max_total_num_tokens for item in all_resp.loads] == [0, 2**31 - 1, 0, 0]
    assert all_resp.loads[0].num_used_tokens == 0
    assert all_resp.loads[1].num_used_tokens == round(0.25 * (2**31 - 1))


def test_nonzero_global_ranks_resolve_per_rank_capacities_by_global_rank_id():
    """Secondary DP nodes look up capacities by global rank ID on both poll and push."""
    from smg_grpc_servicer.vllm.ready_capacity import READY_CAPACITY_ATTR

    nested = NS(
        per_engine_stat_loggers={
            4: NS(last_scheduler_stats=stats(1, usage=0.5)),
            5: NS(last_scheduler_stats=stats(2, usage=0.25)),
        }
    )
    eng = engine([nested], (4, 5), capacity=1000)
    eng.engine_core = NS(
        engine_ranks_managed=[4, 5],
        **{READY_CAPACITY_ATTR: {4: 1200, 5: 3600}},
    )

    resp = loads.build_loads_response(eng, pb.GetLoadsRequest())
    assert [
        (item.dp_rank, item.max_total_num_tokens, item.num_used_tokens) for item in resp.loads
    ] == [
        (4, 1200, 600),
        (5, 3600, 900),
    ]
    lookup = loads.load_record_lookup(eng)
    assert (lookup(4).max_total_num_tokens, lookup(4).num_used_tokens) == (1200, 600)
    assert (lookup(5).max_total_num_tokens, lookup(5).num_used_tokens) == (3600, 900)


def test_empty_per_rank_capacity_map_falls_back_to_frontend_cache_config(dp4):
    """An empty per-rank map keeps the frontend cache_config fallback for older engines."""
    from smg_grpc_servicer.vllm.ready_capacity import READY_CAPACITY_ATTR

    dp4.vllm_config.cache_config.kv_cache_size_tokens = 1000
    dp4.engine_core = NS(**{READY_CAPACITY_ATTR: {}})

    result = loads.build_loads_response(dp4, pb.GetLoadsRequest())
    assert [item.max_total_num_tokens for item in result.loads] == [1000, 1000, 1000, 1000]


def test_single_rank_get_loads_looks_up_only_the_requested_rank_capacity():
    """Pinned GetLoads performs an O(1) capacity lookup without iterating peer ranks."""
    from collections.abc import Mapping

    from smg_grpc_servicer.vllm.ready_capacity import READY_CAPACITY_ATTR

    class CountingMapping(Mapping):
        def __init__(self, data):
            self._data = dict(data)
            self.lookups = 0

        def __getitem__(self, key):
            self.lookups += 1
            return self._data[key]

        def __iter__(self):
            raise AssertionError("single-rank GetLoads must not iterate capacity map")

        def __len__(self):
            return len(self._data)

    ranks = (0, 1, 2, 3)
    raw_stats = {rank: stats(rank + 1, usage=0.5) for rank in ranks}
    cap_map = CountingMapping({rank: (rank + 1) * 1000 for rank in ranks})
    eng = engine([NS(last_scheduler_stats_dict=raw_stats)], ranks, capacity=1000)
    eng.engine_core = NS(**{READY_CAPACITY_ATTR: cap_map})

    result = loads.build_loads_response(eng, pb.GetLoadsRequest(dp_rank=2))
    assert [
        (item.dp_rank, item.max_total_num_tokens, item.num_used_tokens) for item in result.loads
    ] == [(2, 3000, 1500)]
    assert cap_map.lookups == 1


def test_scheduler_loads_and_push_records_populate_active_token_usage():
    """Valid vLLM V1 kv_cache_usage populates active_token_usage on GetLoads and pushed records."""
    has_active = "active_token_usage" in pb.SchedulerLoad.DESCRIPTOR.fields_by_name
    raw_stats = {
        0: stats(running=0, waiting=0, usage=0.0),
        1: stats(running=0, waiting=1, usage=0.25),
        2: stats(running=3, waiting=0, usage=0.5),
        3: stats(running=4, waiting=2, usage=1.0),
    }
    eng = engine([NS(last_scheduler_stats_dict=raw_stats)], (0, 1, 2, 3), capacity=4000)

    response = loads.build_loads_response(eng, pb.GetLoadsRequest())
    lookup = loads.load_record_lookup(eng)
    for rank, expected in ((0, 0.0), (1, 0.25), (2, 0.5), (3, 1.0)):
        item = response.loads[rank]
        record = lookup(rank)
        assert record is not None
        if has_active:
            assert item.HasField("active_token_usage")
            assert item.active_token_usage == expected
            assert record.HasField("active_token_usage")
            assert record.active_token_usage == expected
        elif "active_token_usage" in record.DESCRIPTOR.fields_by_name:
            assert not record.HasField("active_token_usage")


def test_deferred_skipped_waiting_excluded_from_runnable_waiting_and_token_estimates():
    """Deferred WAITING_FOR_REMOTE_KVS pulls do not inflate waiting_requests or queued tokens."""
    from smg_grpc_servicer.vllm.loads import LoadTracker

    max_int32 = 2**31 - 1
    per_rank = {
        # Deferred-only (e.g. NIXL pulls awaiting remote KV transfer)
        0: stats(running=4, waiting=0, usage=0.30, skipped=8),
        # Mixed runnable + deferred (1 runnable slot alongside 8 deferred)
        1: stats(running=2, waiting=1, usage=0.40, skipped=8),
        # Older vLLM without num_skipped_waiting_reqs attribute
        2: NS(num_running_reqs=1, num_waiting_reqs=2, kv_cache_usage=0.20),
        # Explicit None for num_skipped_waiting_reqs
        3: stats(running=1, waiting=2, usage=0.20, skipped=None),
    }
    eng = engine([NS(last_scheduler_stats_dict=per_rank)], (0, 1, 2, 3))
    trackers = LoadTracker(clock=lambda: 1000.0)
    trackers.submitted("rank0-unstarted", 4000, rank=0)
    trackers.submitted("older-unstarted", 4000, rank=1)
    trackers.submitted("newer-unstarted", 500, rank=1)

    result = loads.build_loads_response(eng, pb.GetLoadsRequest(), trackers=trackers)
    assert [(x.dp_rank, x.num_waiting_reqs, x.num_total_reqs) for x in result.loads] == [
        (0, 0, 4),
        (1, 1, 3),
        (2, 2, 3),
        (3, 2, 3),
    ]
    assert [x.num_waiting_uncached_tokens for x in result.loads] == [0, 500, 0, 0]

    lookup = loads.load_record_lookup(eng, trackers=trackers)
    assert (lookup(0).waiting_requests, lookup(0).waiting_uncached_tokens) == (0, 0)
    assert (lookup(1).waiting_requests, lookup(1).waiting_uncached_tokens) == (1, 500)
    assert lookup(2).waiting_requests == 2
    assert lookup(3).waiting_requests == 2

    # High skipped count alongside MAX_INT32 runnable waiting does not overflow waiting.
    boundary = engine(
        [NS(last_scheduler_stats=stats(running=0, waiting=max_int32, usage=0.5, skipped=1))],
        (0,),
    )
    boundary_resp = loads.build_loads_response(boundary, pb.GetLoadsRequest())
    assert boundary_resp.loads[0].num_waiting_reqs == max_int32
    assert boundary_resp.loads[0].num_total_reqs == max_int32
