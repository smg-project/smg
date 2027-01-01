"""GetLoads must report the scheduler's configured running window.

``GetLoadReqOutput`` carries no admission bound, so the servicer left
``max_running_requests`` at zero on every TokenSpeed load report. A frontend
could not tell how many requests the worker will run at once — and on a
disaggregated decode worker that window is exactly the bound its prefill
peer's bootstrap deadline is racing.

Run with: pytest grpc_servicer/tests/test_tokenspeed_loads.py
"""

import importlib.util
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("smg_grpc_proto")


@pytest.fixture(scope="module")
def loads_mod():
    """Load loads.py by path: the tokenspeed package __init__ imports the engine."""
    path = Path(__file__).resolve().parent.parent / "smg_grpc_servicer" / "tokenspeed" / "loads.py"
    spec = importlib.util.spec_from_file_location("tokenspeed_loads_under_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@dataclass
class AttentionMapping:
    dp_size: int


@dataclass
class Mapping:
    attn: AttentionMapping


@dataclass
class ServerArgs:
    max_num_seqs: int
    mapping: Mapping


class TestRunningWindow:
    @pytest.mark.parametrize(
        ("dp_size", "total", "expected"),
        [(1, 1024, 1024), (16, 1024, 64), (16, 1031, 64), (16, 0, 0)],
    )
    def test_window_is_the_local_scheduler_capacity(self, loads_mod, dp_size, total, expected):
        args = ServerArgs(max_num_seqs=total, mapping=Mapping(attn=AttentionMapping(dp_size)))
        assert loads_mod.running_window(args) == expected

    def test_max_num_seqs_is_the_window(self, loads_mod):
        assert loads_mod.running_window(SimpleNamespace(max_num_seqs=16)) == 16

    def test_max_running_requests_spelling_is_accepted(self, loads_mod):
        assert loads_mod.running_window(SimpleNamespace(max_running_requests=64)) == 64

    def test_absent_window_reports_zero_rather_than_guessing(self, loads_mod):
        assert loads_mod.running_window(SimpleNamespace()) == 0
        assert loads_mod.running_window(SimpleNamespace(max_num_seqs=None)) == 0

    @pytest.mark.parametrize(
        ("mode", "dp_size", "total", "extra_slots", "expected"),
        [
            ("decode", 1, 160, 160, 320),
            ("decode", 2, 160, 80, 160),
            ("decode", 4, 163, 40, 80),
            ("decode", 1, 160, 0, 160),
            ("decode", 1, 160, None, 160),
            ("decode", 2, 160, 0, 80),
            ("decode", 1, None, 160, 0),
            ("prefill", 1, 160, 160, 160),
            ("null", 1, 160, 160, 160),
            (None, 1, 160, 160, 160),
        ],
    )
    def test_decode_extra_slots_count_per_rank_for_decode_only(
        self, loads_mod, mode, dp_size, total, extra_slots, expected
    ):
        args = SimpleNamespace(
            disaggregation_mode=mode,
            max_num_seqs=total,
            disaggregation_decode_extra_slots=extra_slots,
            mapping=Mapping(attn=AttentionMapping(dp_size)),
        )
        assert loads_mod.running_window(args) == expected


class TestLoadConversion:
    def test_hybrid_page_capacity_and_active_usage_are_distinct(self, loads_mod):
        snapshot = SimpleNamespace(
            dp_rank=0,
            num_running_reqs=1,
            num_waiting_reqs=0,
            num_active_pages=4,
            num_used_pages=8,
            max_total_pages=16,
        )
        load = loads_mod.convert_snapshot_to_protobuf(
            snapshot,
            max_total_num_tokens=16384,
            max_running_requests=16,
        )
        # Used capacity is a token-budget equivalent, not grain * LCM blocks.
        assert load.num_used_tokens == 8192
        assert load.token_usage == 0.5
        assert load.HasField("active_token_usage")
        assert load.active_token_usage == 0.25

    def test_resident_tokens_reach_the_poll_and_the_pushed_record(self, loads_mod):
        def snapshot(**resident):
            return SimpleNamespace(
                dp_rank=0,
                num_running_reqs=3,
                num_waiting_reqs=0,
                num_active_pages=4,
                num_used_pages=8,
                max_total_pages=16,
                **resident,
            )

        counted = snapshot(num_resident_tokens=210_000)
        load = loads_mod.convert_snapshot_to_protobuf(
            counted, max_total_num_tokens=16384, max_running_requests=16
        )
        record = loads_mod.load_record(
            [counted], 0, max_total_num_tokens=16384, max_running_requests=16
        )
        assert load.num_resident_tokens == 210_000
        assert record.num_resident_tokens == 210_000
        # An engine that does not count them leaves them absent, not zero.
        record = loads_mod.load_record(
            [snapshot()], 0, max_total_num_tokens=16384, max_running_requests=16
        )
        assert not record.HasField("num_resident_tokens")
        # Negative resident counts stay absent on push while genuine zero stays present.
        neg = loads_mod.load_record(
            [snapshot(num_resident_tokens=-1)],
            0,
            max_total_num_tokens=16384,
            max_running_requests=16,
        )
        assert not neg.HasField("num_resident_tokens")
        zero = loads_mod.load_record(
            [snapshot(num_resident_tokens=0)],
            0,
            max_total_num_tokens=16384,
            max_running_requests=16,
        )
        assert zero.HasField("num_resident_tokens") and zero.num_resident_tokens == 0

    def test_window_and_derived_counters_reach_the_protobuf(self, loads_mod):
        load_output = SimpleNamespace(dp_rank=1, num_reqs=5, num_waiting_reqs=2, num_pages=8)

        load = loads_mod.convert_load_to_protobuf(
            load_output,
            page_size=16,
            max_total_num_tokens=1024,
            max_running_requests=16,
        )

        assert load.max_running_requests == 16
        assert load.dp_rank == 1
        # num_reqs counts running + waiting; used tokens come from pages.
        assert load.num_running_reqs == 3
        assert load.num_waiting_reqs == 2
        assert load.num_total_reqs == 5
        assert load.num_used_tokens == 128
        assert load.max_total_num_tokens == 1024
        assert load.token_usage == pytest.approx(0.125)
        assert not load.HasField("active_token_usage")

    def test_unknown_capacity_reports_zero_usage_instead_of_dividing(self, loads_mod):
        load_output = SimpleNamespace(dp_rank=0, num_reqs=1, num_waiting_reqs=0, num_pages=4)

        load = loads_mod.convert_load_to_protobuf(
            load_output,
            page_size=1,
            max_total_num_tokens=0,
            max_running_requests=0,
        )

        assert load.token_usage == 0.0
        assert load.max_running_requests == 0


class TestLoadRecord:
    """The record the KV-event stream carries: the fresh snapshot of the
    batch's rank from the engine's replica, converted as GetLoads converts it."""

    def _snapshots(self):
        return [
            SimpleNamespace(
                dp_rank=1,
                num_running_reqs=2,
                num_waiting_reqs=1,
                num_active_pages=2,
                num_used_pages=4,
                max_total_pages=16,
            ),
            SimpleNamespace(
                dp_rank=0,
                num_running_reqs=1,
                num_waiting_reqs=0,
                num_active_pages=4,
                num_used_pages=8,
                max_total_pages=16,
            ),
        ]

    def test_the_batch_rank_selects_its_snapshot_and_keeps_the_active_usage(self, loads_mod):
        record = loads_mod.load_record(
            self._snapshots(), 0, max_total_num_tokens=16384, max_running_requests=16
        )
        assert (record.running_requests, record.waiting_requests) == (1, 0)
        assert record.token_usage == 0.5 and record.active_token_usage == 0.25
        assert record.num_used_tokens == 8192 and record.max_running_requests == 16
        # The scheduler reports no queued token-work on this wire: absent, not 0.
        assert not record.HasField("waiting_uncached_tokens")

    def test_a_batch_without_a_rank_reads_the_lowest_fresh_rank(self, loads_mod):
        record = loads_mod.load_record(
            self._snapshots(), None, max_total_num_tokens=16384, max_running_requests=16
        )
        assert record.running_requests == 1

    def test_a_batch_naming_a_rank_without_a_fresh_snapshot_gets_no_record(self, loads_mod):
        # Rank 7's scheduler stopped publishing (or never did): no record, not rank 0's figures.
        record = loads_mod.load_record(
            self._snapshots(), 7, max_total_num_tokens=16384, max_running_requests=16
        )
        assert record is None

    def test_no_fresh_snapshot_means_no_record(self, loads_mod):
        assert loads_mod.load_record([], 0, max_total_num_tokens=1, max_running_requests=1) is None

    def test_lookup_matches_load_record_and_keeps_first_duplicate(self, loads_mod):
        snaps = self._snapshots()
        dup = SimpleNamespace(
            dp_rank=1,
            num_running_reqs=99,
            num_waiting_reqs=0,
            num_active_pages=1,
            num_used_pages=1,
            max_total_pages=16,
        )
        all_snaps = [*snaps, dup]
        lookup = loads_mod.load_record_lookup(
            all_snaps, max_total_num_tokens=16384, max_running_requests=16, dp_rank_count=4
        )
        for rank in (0, 1, 7, None):
            expected = loads_mod.load_record(
                all_snaps, rank, max_total_num_tokens=16384, max_running_requests=16
            )
            got = lookup(rank)
            if expected is None:
                assert got is None
            else:
                if "dp_rank_count" in expected.DESCRIPTOR.fields_by_name:
                    expected.dp_rank_count = 4
                if "dp_rank_mask" in expected.DESCRIPTOR.fields_by_name:
                    expected.dp_rank_mask = 0b1111
                assert got == expected
        wide = loads_mod.load_record_lookup(
            snaps, max_total_num_tokens=16384, max_running_requests=16, dp_rank_count=65
        )(0)
        assert wide is not None
        if "dp_rank_count" in wide.DESCRIPTOR.fields_by_name:
            assert wide.dp_rank_count == 65
        if "dp_rank_mask" in wide.DESCRIPTOR.fields_by_name:
            assert not wide.HasField("dp_rank_mask")
        empty = loads_mod.load_record_lookup([], max_total_num_tokens=1, max_running_requests=1)
        assert empty(0) is None and empty(None) is None
