"""The planned warm-up (``smg_grpc_servicer.warmup``): the knob, the plan's
shapes and bounds, the pass under its budget, the engines' wires against an
in-process stand-in for each engine's gRPC service, the lifecycle's hold on
readiness until the pass ran, and the Python servicer's health hold."""

from __future__ import annotations

import asyncio
import base64
import dataclasses
import importlib.util
import logging
import re
import sys
import threading
import time
import types
from concurrent import futures
from pathlib import Path
from types import SimpleNamespace

import grpc
import pytest
from smg_grpc_proto import sglang_scheduler_pb2 as sgl_pb
from smg_grpc_proto import sglang_scheduler_pb2_grpc as sgl_grpc
from smg_grpc_proto import tokenspeed_scheduler_pb2 as ts_pb
from smg_grpc_proto import tokenspeed_scheduler_pb2_grpc as ts_grpc
from smg_grpc_proto import vllm_engine_pb2 as vllm_pb
from smg_grpc_proto import vllm_engine_pb2_grpc as vllm_grpc
from smg_grpc_proto.generated import common_pb2
from smg_grpc_servicer import rust_lifecycle, warmup
from smg_grpc_servicer.sglang import warmup as sglang_warmup
from smg_grpc_servicer.tokenspeed import warmup as tokenspeed_warmup
from smg_grpc_servicer.vllm import warmup as vllm_warmup
from smg_grpc_servicer.warmup import (
    DEFAULT_BUDGET_SECS,
    WarmupInputs,
    draw_nonce,
    hybrid_buckets,
    odd_variants,
    parse_setting,
    plan_warmup,
    prefill_classes,
    run_warmup,
    token_ids,
)

# The issue's engine: a running window of 128, an admission step of 16,384
# tokens, a context of 128k, a 129k vocabulary, the derived capture list.
CAPTURE_SIZES = tuple([1, 2, 4] + list(range(8, 256, 8)) + list(range(256, 513, 16)))
ISSUE = WarmupInputs(
    max_num_seqs=128,
    max_num_batched_tokens=16384,
    max_model_len=131072,
    vocab_size=129280,
    capture_sizes=CAPTURE_SIZES,
)
SMALL = WarmupInputs(max_num_seqs=4, max_num_batched_tokens=64, max_model_len=256, vocab_size=32000)


# ---------------------------------------------------------------------------
# The knob
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "text, enabled, level, budget",
    [
        (None, True, "full", DEFAULT_BUDGET_SECS),
        ("", True, "full", DEFAULT_BUDGET_SECS),
        ("  FULL ", True, "full", DEFAULT_BUDGET_SECS),
        ("fast", True, "fast", DEFAULT_BUDGET_SECS),
        ("off", False, "full", DEFAULT_BUDGET_SECS),
        ("0", False, "full", DEFAULT_BUDGET_SECS),
        ("false", False, "full", DEFAULT_BUDGET_SECS),
        ("120", True, "full", 120.0),
        ("fast:30", True, "fast", 30.0),
        ("full:0.5", True, "full", 0.5),
    ],
)
def test_the_knob_reads_a_level_a_budget_or_both(text, enabled, level, budget):
    setting = parse_setting(text, name="SMG_X_SERVICER_WARMUP")
    assert (setting.enabled, setting.level, setting.budget_secs) == (enabled, level, budget)


@pytest.mark.parametrize(
    "text", ["warm", "fast:", "fast:abc", "full:-1", "medium:10", "inf", "nan"]
)
def test_a_value_the_knob_does_not_take_names_the_variable(text):
    with pytest.raises(ValueError) as caught:
        parse_setting(text, name="SMG_X_SERVICER_WARMUP")
    assert "SMG_X_SERVICER_WARMUP" in str(caught.value) and repr(text) in str(caught.value)


def test_an_engine_module_may_state_its_own_default_budget():
    knob = "SMG_X_SERVICER_WARMUP"
    assert parse_setting(None, name=knob, default_budget_secs=900.0).budget_secs == 900.0
    assert parse_setting("fast", name=knob, default_budget_secs=900.0).budget_secs == 900.0
    assert parse_setting("120", name=knob, default_budget_secs=900.0).budget_secs == 120.0
    assert parse_setting(None, name=knob).budget_secs == DEFAULT_BUDGET_SECS == 300.0
    with pytest.raises(ValueError) as caught:
        parse_setting("warm", name=knob, default_budget_secs=900.0)
    assert "full:900" in str(caught.value)
    read = rust_lifecycle.read_warmup_setting(knob, environ={}, default_budget_secs=900.0)
    assert read.budget_secs == 900.0
    # TokenSpeed's plan holds the chunk remainders: its module states 900 s;
    # the other engines keep the shared default.
    assert tokenspeed_warmup.DEFAULT_BUDGET_SECS == 900.0
    assert rust_lifecycle.RustLauncher.warmup_default_budget_secs == DEFAULT_BUDGET_SECS


def test_the_tokenspeed_launcher_states_its_own_default_budget():
    # The launcher module needs the engine extra's wire packages.
    tokenspeed_rust = pytest.importorskip("smg_grpc_servicer.tokenspeed.rust")
    assert tokenspeed_rust.TokenSpeedLauncher.warmup_default_budget_secs == 900.0


def test_read_warmup_setting_is_a_configuration_error_before_the_port():
    with pytest.raises(rust_lifecycle.ServicerConfigError) as caught:
        rust_lifecycle.read_warmup_setting(
            "SMG_X_SERVICER_WARMUP", environ={"SMG_X_SERVICER_WARMUP": "warm"}
        )
    assert "SMG_X_SERVICER_WARMUP" in str(caught.value)
    assert rust_lifecycle.read_warmup_setting("", environ={}).enabled is False
    assert rust_lifecycle.read_warmup_setting("SMG_X_SERVICER_WARMUP", environ={}).enabled is True


def test_the_servicers_own_listener_is_dialed_on_loopback():
    assert rust_lifecycle.servicer_loopback("[::]:50051") == "[::1]:50051"
    assert rust_lifecycle.servicer_loopback("0.0.0.0:50051") == "127.0.0.1:50051"
    assert rust_lifecycle.servicer_loopback("10.1.2.3:7") == "10.1.2.3:7"


# ---------------------------------------------------------------------------
# The plan
# ---------------------------------------------------------------------------


def test_the_bucket_grid_is_the_tuners_hybrid_grid_plus_the_limit():
    assert hybrid_buckets(16384) == [
        *[1, 2, 4, 8, 16, 32, 64, 128, 256],
        *[512, 768, 1024, 1280, 1536, 1792, 2048],
        *[2560, 3072, 3584, 4096],
        8192,
        16384,
    ]
    assert hybrid_buckets(3000) == [
        1,
        2,
        4,
        8,
        16,
        32,
        64,
        128,
        256,
        512,
        768,
        1024,
        1280,
        1536,
        1792,
        2048,
        2560,
        3000,
    ]
    assert hybrid_buckets(1) == [1]
    assert hybrid_buckets(0) == []


def test_the_prefill_classes_are_every_128_token_class_up_to_the_step():
    assert prefill_classes(16384) == list(range(128, 16385, 128))
    assert prefill_classes(300) == [128, 256, 300]
    assert prefill_classes(100) == [100]


def test_the_odd_variants_sit_one_above_the_aligned_buckets():
    assert odd_variants([1, 8, 16, 32, 256], 256) == [17, 33]
    assert odd_variants([16, 32], 257) == [17, 33]


def test_token_ids_are_unique_per_request_and_from_the_ordinary_region():
    first, second = token_ids(64, 0, 129280), token_ids(64, 1, 129280)
    assert first != second and first[:16] != second[:16]
    assert token_ids(64, 0, 129280) == first  # deterministic per ordinal
    assert all(1000 <= value < 31000 for value in first + second)
    # A small vocabulary draws from the whole of it.
    assert all(0 <= value < 64 for value in token_ids(32, 3, 64))


def test_the_full_plan_covers_the_staircase_every_class_the_capture_sizes_and_the_odd_variants():
    plan = plan_warmup(ISSUE, "full")
    names = [step.name for step in plan.steps]
    staircase = plan.steps[0]
    assert staircase.kind == "decode" and staircase.name.startswith("decode batch 128 down to 1")
    assert [request.max_tokens for request in staircase.requests] == list(range(2, 130))
    assert {len(request.token_ids) for request in staircase.requests} == {
        warmup.STAIRCASE_PROMPT_TOKENS
    }
    prefill = [step for step in plan.steps if step.kind == "prefill"]
    lengths = [len(step.requests[0].token_ids) for step in prefill]
    assert lengths == sorted(lengths)
    assert set(range(128, 16385, 128)) <= set(lengths)  # every class
    assert set(CAPTURE_SIZES) <= set(lengths)  # every capture size
    assert {17, 33, 65, 129, 257, 513, 8193} <= set(lengths)  # off the alignment
    assert all(step.requests[0].max_tokens == 1 for step in prefill)
    again = [step for step in plan.steps if step.kind == "again"]
    assert [len(step.requests[0].token_ids) for step in again] == hybrid_buckets(16384)
    assert names[-1] == "prefill 16384 tokens again"
    assert plan.steps.index(again[0]) > plan.steps.index(prefill[-1])
    assert 1_100_000 < plan.prompt_tokens < 1_200_000  # the ladder's cost, in tokens


def test_the_fast_plan_keeps_the_grid_and_drops_the_classes_between():
    fast, full = plan_warmup(ISSUE, "fast"), plan_warmup(ISSUE, "full")
    fast_lengths = {
        len(step.requests[0].token_ids) for step in fast.steps if step.kind == "prefill"
    }
    assert set(hybrid_buckets(16384)) <= fast_lengths
    full_lengths = {len(s.requests[0].token_ids) for s in full.steps if s.kind == "prefill"}
    assert (
        640 not in fast_lengths and 640 in full_lengths
    )  # a class off the grid and the capture list
    assert len(fast.steps) < len(full.steps) and fast.prompt_tokens < full.prompt_tokens / 5


def test_every_request_of_a_plan_has_its_own_tokens():
    plan = plan_warmup(ISSUE, "full")
    heads = [request.token_ids[:8] for step in plan.steps for request in step.requests]
    assert len(heads) == len(set(heads))
    ids = [request.request_id for step in plan.steps for request in step.requests]
    assert len(ids) == len(set(ids))


def test_every_request_id_has_the_form_the_servicer_admits_while_readiness_is_held():
    # The Rust servicers admit only `smg-warmup-<nonce>-<ordinal>` while
    # readiness is held for the warm-up, the nonce the server was constructed
    # with (WARMUP_REQUEST_ID_PREFIX / is_warmup_request_id in the engine
    # servicer crate's request registry), and the bare `smg-warmup-<ordinal>`
    # when it was constructed with none: a rename on either side would have
    # every warm-up request refused and the pass count only errors.
    plan = plan_warmup(ISSUE, "full", nonce="c0ffee42")
    ids = [request.request_id for step in plan.steps for request in step.requests]
    assert ids and all(
        re.fullmatch(r"smg-warmup-c0ffee42-[0-9]+", request_id) for request_id in ids
    )
    plan = plan_warmup(ISSUE, "full")
    ids = [request.request_id for step in plan.steps for request in step.requests]
    assert ids and all(re.fullmatch(r"smg-warmup-[0-9]+", request_id) for request_id in ids)


def test_a_drawn_nonce_is_letters_and_digits_and_differs_per_draw():
    # The form the servicer's configuration admits (ASCII letters and digits,
    # never a `-`, which separates it from the ordinal), fresh per process.
    nonces = {draw_nonce() for _ in range(8)}
    assert len(nonces) == 8
    assert all(re.fullmatch(r"[0-9a-z]+", nonce) for nonce in nonces)


def test_a_prompt_never_exceeds_the_step_nor_the_context_less_its_output():
    tight = WarmupInputs(
        max_num_seqs=8, max_num_batched_tokens=4096, max_model_len=1000, vocab_size=100
    )
    plan = plan_warmup(tight, "full")
    for step in plan.steps:
        for request in step.requests:
            assert len(request.token_ids) <= 4096
            assert len(request.token_ids) + request.max_tokens <= 1000
    lengths = [len(step.requests[0].token_ids) for step in plan.steps if step.kind == "prefill"]
    assert max(lengths) == 999  # the context's bound stands in for the step


# The window/step pairs the plans are built from on the test lanes and the
# fleet's recipes: an 8k context at the engine's default 8k step (the pair
# that reached the context's edge), a 16k context at a 16k step, a long
# context at a 16k step, a 4k chunk under a long context, a 1k chunk under an
# 8k context, and two tight ones.
WINDOW_STEP_PAIRS = [
    (8192, 8192),
    (16384, 16384),
    (196608, 16384),
    (1 << 20, 4096),
    (8192, 1024),
    (1000, 4096),
    (256, 64),
]


@pytest.mark.parametrize("context, step", WINDOW_STEP_PAIRS)
@pytest.mark.parametrize("reserve", [0, 2, 3, 6])
def test_the_longest_prompt_leaves_the_engine_the_positions_it_keeps_back(context, step, reserve):
    inputs = WarmupInputs(
        max_num_seqs=8,
        max_num_batched_tokens=step,
        max_model_len=context,
        vocab_size=100,
        context_reserve_tokens=reserve,
        every_prefill_length=True,
    )
    plan = plan_warmup(inputs, "full")
    assert plan.steps
    for s in plan.steps:
        for request in s.requests:
            assert request.prompt_tokens <= step
            # Prompt and output together leave the engine its positions.
            assert request.prompt_tokens + request.max_tokens <= context - reserve
    prefills = [s.requests[0].prompt_tokens for s in plan.steps if s.kind != "decode"]
    # The longest prompt is the step, or the context less the output token
    # and the reserve: one below the context is planned only where the
    # engine admits it (a reserve of zero).
    assert max(prefills) == min(step, context - 1 - reserve)
    if reserve:
        assert context - 1 not in prefills
    # Every count up to that bound is still visited once (the measured second
    # pass repeats the grid by design).
    visited = [
        s.requests[0].prompt_tokens for s in plan.steps if s.kind in ("prefill", "remainder")
    ]
    assert sorted(visited) == list(range(1, min(step, context - 1 - reserve) + 1))


def test_a_reserve_of_zero_keeps_the_tables_as_they_were():
    # The default reserve plans what the planner planned before it existed:
    # the same step names on the issue's engine, the small one and a tight one.
    for inputs in (ISSUE, SMALL, WarmupInputs(8, 4096, 1000, 100)):
        for level in ("fast", "full"):
            with_default = plan_warmup(inputs, level)
            explicit = plan_warmup(dataclasses.replace(inputs, context_reserve_tokens=0), level)
            assert [s.name for s in with_default.steps] == [s.name for s in explicit.steps]
    # A reserve on an unknown context changes nothing: the step is the bound.
    assert [
        s.name for s in plan_warmup(WarmupInputs(8, 64, 0, 100, context_reserve_tokens=6)).steps
    ] == [s.name for s in plan_warmup(WarmupInputs(8, 64, 0, 100)).steps]
    # A tight context: the staircase keeps inside the reserve too.
    tight = plan_warmup(WarmupInputs(8, 64, 20, 100, context_reserve_tokens=6))
    staircase = [s for s in tight.steps if s.kind == "decode"]
    assert staircase and all(
        warmup.STAIRCASE_PROMPT_TOKENS + r.max_tokens <= 20 - 6 for r in staircase[0].requests
    )


def test_a_small_engine_gets_a_small_plan_in_the_same_order():
    plan = plan_warmup(SMALL, "full")
    assert [step.name for step in plan.steps] == [
        "decode batch 4 down to 1 (4 requests)",
        "prefill 1 tokens",
        "prefill 2 tokens",
        "prefill 4 tokens",
        "prefill 8 tokens",
        "prefill 16 tokens",
        "prefill 17 tokens",
        "prefill 32 tokens",
        "prefill 33 tokens",
        "prefill 64 tokens",
        "prefill 1 tokens again",
        "prefill 2 tokens again",
        "prefill 4 tokens again",
        "prefill 8 tokens again",
        "prefill 16 tokens again",
        "prefill 32 tokens again",
        "prefill 64 tokens again",
    ]


def test_an_unknown_window_takes_the_default_and_an_unknown_step_plans_nothing():
    plan = plan_warmup(WarmupInputs(0, 2048, 4096, 32000), "fast")
    assert (
        plan.steps[0].name
        == f"decode batch {warmup.DEFAULT_WINDOW} down to 1 ({warmup.DEFAULT_WINDOW} requests)"
    )
    assert plan_warmup(WarmupInputs(8, 0, 4096, 32000)).steps == ()
    assert plan_warmup(WarmupInputs(8, 2048, 4096, 0)).steps == ()
    with pytest.raises(ValueError):
        plan_warmup(SMALL, "medium")


def test_under_data_parallelism_every_rank_gets_the_staircase_and_every_shape():
    one = plan_warmup(SMALL, "fast")
    two = plan_warmup(dataclasses.replace(SMALL, data_parallel_size=2), "fast")
    staircases = [step for step in two.steps if step.kind == "decode"]
    assert [step.name for step in staircases] == [
        "decode batch 4 down to 1 (4 requests on rank 0)",
        "decode batch 4 down to 1 (4 requests on rank 1)",
    ]
    for rank, step in enumerate(staircases):
        assert {request.data_parallel_rank for request in step.requests} == {rank}
        assert [request.max_tokens for request in step.requests] == [2, 3, 4, 5]
    shapes = [step for step in two.steps if step.kind != "decode"]
    assert [step.name for step in shapes] == [s.name for s in one.steps if s.kind != "decode"]
    for step in shapes:
        assert [request.data_parallel_rank for request in step.requests] == [0, 1]
        assert len({len(r.token_ids) for r in step.requests}) == 1  # the same shape on every rank
        assert len({r.token_ids for r in step.requests}) == 2  # its own tokens on each
    assert len(two.steps) == len(one.steps) + 1 and two.prompt_tokens == 2 * one.prompt_tokens
    assert two.describe().endswith("on each of 2 data-parallel ranks")
    assert "2 decode staircases" in two.describe()
    # One rank: nothing is pinned and the plan reads as before.
    assert all(r.data_parallel_rank is None for step in one.steps for r in step.requests)
    assert "rank" not in one.describe() and "1 decode staircase," in one.describe()


def test_plan_for_says_why_nothing_is_planned(caplog):
    caplog.set_level(logging.INFO, logger="smg_grpc_servicer.warmup")
    off = warmup.WarmupSetting(False)
    assert warmup.plan_for(off, SMALL, knob="K") is None
    assert warmup.plan_for(warmup.WarmupSetting(True), None, knob="K") is None
    assert warmup.plan_for(warmup.WarmupSetting(True), WarmupInputs(8, 0, 0, 0), knob="K") is None
    assert warmup.plan_for(warmup.WarmupSetting(True, "fast"), SMALL, knob="K").level == "fast"
    messages = [record.getMessage() for record in caplog.records]
    assert any("off (K=off)" in m for m in messages)
    assert any("none for this engine or model" in m for m in messages)
    assert any("nothing to plan" in m for m in messages)


def test_the_spread_order_visits_every_count_once_and_every_prefix_is_a_uniform_spread():
    order = warmup.spread_order(64)
    assert sorted(order) == list(range(1, 65))
    assert order[:4] == [64, 32, 16, 48]
    assert set(order[:8]) == set(range(8, 65, 8))
    assert set(order[:16]) == set(range(4, 65, 4))
    assert set(order[:32]) == set(range(2, 65, 2))
    # A count off a power of two: every count once, the top power of two first.
    assert sorted(warmup.spread_order(100)) == list(range(1, 101))
    assert warmup.spread_order(100)[:3] == [64, 32, 96]
    assert warmup.spread_order(1) == [1] and warmup.spread_order(0) == []


def test_an_engine_that_asks_for_every_prefill_length_gets_the_remainders_last_in_spread_order():
    plan = plan_warmup(dataclasses.replace(SMALL, every_prefill_length=True), "full")
    ladder = [s.requests[0].prompt_tokens for s in plan.steps if s.kind == "prefill"]
    remainders = [s for s in plan.steps if s.kind == "remainder"]
    lengths = [s.requests[0].prompt_tokens for s in remainders]
    # Every count up to the step is a prefill shape of the plan, exactly once ...
    assert sorted(ladder + lengths) == list(range(1, 65))
    # ... the remainders after the measured second pass, in the spread order ...
    last_again = max(i for i, s in enumerate(plan.steps) if s.kind == "again")
    assert plan.steps.index(remainders[0]) == last_again + 1
    assert lengths == [n for n in warmup.spread_order(64) if n not in ladder]
    assert lengths[:4] == [48, 40, 24, 56]
    # ... each a one-token request of exactly that length, named as such.
    assert all(s.requests[0].max_tokens == 1 for s in remainders)
    assert len(remainders[0].requests[0].token_ids) == 48  # the ids, drawn when read
    assert [s.name for s in remainders[:2]] == [
        "prefill 48 tokens (chunk remainder)",
        "prefill 40 tokens (chunk remainder)",
    ]
    assert "9 prefill shapes, 7 measured again, 55 chunk remainders)" in plan.describe()
    # The fast level leaves them: a test run or a quick start takes the merged
    # ladder alone, and the shipped default (full) carries the hazard's answer.
    fast = plan_warmup(dataclasses.replace(SMALL, every_prefill_length=True), "fast")
    assert not any(s.kind == "remainder" for s in fast.steps)
    assert "remainder" not in fast.describe()
    assert [s.kind for s in fast.steps] == [s.kind for s in plan_warmup(SMALL, "fast").steps]
    # Without the ask, the plan reads as before.
    before = plan_warmup(SMALL, "full")
    assert not any(s.kind == "remainder" for s in before.steps)
    assert "remainder" not in before.describe()


def test_a_fast_start_on_an_engine_that_asks_for_every_length_warns_that_the_hazard_stays(caplog):
    caplog.set_level(logging.WARNING, logger="smg_grpc_servicer.warmup")
    asks = dataclasses.replace(SMALL, every_prefill_length=True)
    plan = warmup.plan_for(warmup.WarmupSetting(True, "fast"), asks, knob="K")
    assert plan is not None and not any(s.kind == "remainder" for s in plan.steps)
    warned = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warned) == 1 and warned[0].startswith(
        "Planned warm-up at the fast level plans the length classes alone and leaves out the "
        "chunk remainders this engine asks for"
    )
    caplog.clear()
    # The full level runs them, and an engine that does not ask gets no warning at either level.
    assert warmup.plan_for(warmup.WarmupSetting(True, "full"), asks, knob="K") is not None
    assert warmup.plan_for(warmup.WarmupSetting(True, "fast"), SMALL, knob="K") is not None
    assert not [r for r in caplog.records if r.levelno == logging.WARNING]


def test_the_remainders_cover_the_counts_a_chunked_prefills_last_chunk_can_take():
    # A 4,096-token chunk under an 8-request window: the class ladder visits
    # 54 of the 4,096 counts a step can hold; the last chunk of a longer
    # prefill is any of the rest (two of them hung an engine at first use).
    chunk = WarmupInputs(
        max_num_seqs=8, max_num_batched_tokens=4096, max_model_len=1 << 20, vocab_size=129280
    )
    ladder = {s.requests[0].prompt_tokens for s in plan_warmup(chunk).steps if s.kind == "prefill"}
    assert len(ladder) == 54 and not {3024, 1853} & ladder
    full = plan_warmup(dataclasses.replace(chunk, every_prefill_length=True))
    covered = {
        s.requests[0].prompt_tokens for s in full.steps if s.kind in ("prefill", "remainder")
    }
    assert covered == set(range(1, 4097))
    remainders = [s.requests[0].prompt_tokens for s in full.steps if s.kind == "remainder"]
    assert len(remainders) == 4096 - 54
    # The run's every prefix is a spread: its first 94 counts sit on a 32-token
    # pace, the first 31 of them on a 64-token one.
    assert all(n % 64 == 0 for n in remainders[:31]) and all(n % 32 == 0 for n in remainders[:94])
    assert full.prompt_tokens - plan_warmup(chunk).prompt_tokens == sum(range(1, 4097)) - sum(
        ladder
    )


def test_under_data_parallelism_every_rank_gets_every_remainder():
    two = plan_warmup(dataclasses.replace(SMALL, every_prefill_length=True, data_parallel_size=2))
    remainders = [s for s in two.steps if s.kind == "remainder"]
    assert len(remainders) == 55
    for step in remainders:
        assert [r.data_parallel_rank for r in step.requests] == [0, 1]
        assert len({r.prompt_tokens for r in step.requests}) == 1  # the same count on every rank
        assert len({r.token_ids for r in step.requests}) == 2  # its own tokens on each


# ---------------------------------------------------------------------------
# The pass
# ---------------------------------------------------------------------------


class _Wire:
    """A wire that records what the pass sent, with a per-request delay and
    a failure rule."""

    def __init__(self, delay: float = 0.0, fail=lambda request: False):
        self.delay, self.fail = delay, fail
        self.requests: list = []
        self.timeouts: list[float] = []
        self.inflight = 0
        self.max_inflight = 0
        self.flushes = 0
        self.closed = False
        self._lock = threading.Lock()

    def generate(self, request, timeout):
        with self._lock:
            self.inflight += 1
            self.max_inflight = max(self.max_inflight, self.inflight)
            self.requests.append(request)
            self.timeouts.append(timeout)
        try:
            if self.delay:
                time.sleep(self.delay)
            if self.fail(request):
                raise RuntimeError(f"refused {request.request_id}")
        finally:
            with self._lock:
                self.inflight -= 1

    def flush_cache(self, timeout=None):
        self.flushes += 1
        return True

    def close(self):
        self.closed = True


def test_the_pass_runs_the_steps_in_order_with_a_steps_requests_together_and_one_line_each(caplog):
    caplog.set_level(logging.INFO, logger="smg_grpc_servicer.warmup")
    plan = plan_warmup(SMALL, "fast")
    wire = _Wire(delay=0.02)
    report = run_warmup(plan, wire, budget_secs=30)
    assert [r.request_id for r in wire.requests[:4]] == sorted(
        r.request_id for r in wire.requests[:4]
    )
    assert wire.max_inflight >= 2  # the staircase's requests went together, not one by one
    assert [r.request_id for r in wire.requests[4:]] == [
        step.requests[0].request_id for step in plan.steps[1:]
    ]
    assert report.covered == len(plan.steps) and report.errors == 0 and report.flushed is True
    assert not report.budget_hit and wire.flushes == 1
    lines = [r.getMessage() for r in caplog.records if r.getMessage().startswith("Warm-up step ")]
    assert len(lines) == len(plan.steps)
    assert lines[0].startswith(f"Warm-up step 1/{len(plan.steps)} decode batch 4 down to 1")
    assert any(
        m.startswith("Planned warm-up starts (level fast:")
        for m in (r.getMessage() for r in caplog.records)
    )
    assert any(
        m.startswith("Planned warm-up over: ") for m in (r.getMessage() for r in caplog.records)
    )


def test_the_chunk_remainders_log_at_debug_with_a_progress_line_every_so_many_and_at_their_end(
    caplog, monkeypatch
):
    caplog.set_level(logging.DEBUG, logger="smg_grpc_servicer.warmup")
    monkeypatch.setattr(warmup, "REMAINDER_PROGRESS_EVERY", 4)
    plan = plan_warmup(dataclasses.replace(SMALL, every_prefill_length=True), "full")
    remainders = [s for s in plan.steps if s.kind == "remainder"]
    assert len(remainders) > 8 and len(remainders) % 4
    report = run_warmup(plan, _Wire(), budget_secs=30)
    assert report.covered == len(plan.steps) and report.errors == 0
    steps = [r for r in caplog.records if r.getMessage().startswith("Warm-up step ")]
    assert len(steps) == len(plan.steps)
    assert [r.levelno for r in steps if "(chunk remainder)" in r.getMessage()] == [
        logging.DEBUG
    ] * len(remainders)
    assert all(
        r.levelno == logging.INFO for r in steps if "(chunk remainder)" not in r.getMessage()
    )
    progress = [
        r.getMessage()
        for r in caplog.records
        if r.getMessage().startswith("Warm-up chunk remainders: ")
    ]
    assert [int(m.split(" ")[3]) for m in progress] == [
        *range(4, len(remainders), 4),
        len(remainders),
    ]
    assert all(r.levelno == logging.INFO for r in caplog.records if r.getMessage() in progress)
    assert progress[-1].startswith(
        f"Warm-up chunk remainders: {len(remainders)} of {len(remainders)} done in "
    ) and progress[-1].endswith("0 failed) (every count up to the step used once)")

    # A pass that stops among the remainders (three failed steps in a row)
    # reports the ones it ran once more, failures counted, not as complete.
    caplog.clear()
    first = sum(len(s.requests) for s in plan.steps[: plan.steps.index(remainders[0])])
    seen: list = []
    wire = _Wire(fail=lambda request: seen.append(request) or len(seen) > first + 4)
    report = run_warmup(plan, wire, budget_secs=30)
    assert report.stopped and report.errors == 3
    progress = [
        r.getMessage()
        for r in caplog.records
        if r.getMessage().startswith("Warm-up chunk remainders: ")
    ]
    assert [int(m.split(" ")[3]) for m in progress] == [4, 7]
    assert progress[-1].endswith("3 failed)") and "used once" not in progress[-1]


def test_the_budget_ends_the_pass_between_steps_and_the_report_says_where():
    plan = plan_warmup(SMALL, "fast")
    wire = _Wire(delay=0.05)
    report = run_warmup(plan, wire, budget_secs=0.12)
    assert report.budget_hit and 0 < len(report.results) < len(plan.steps)
    assert "the budget ended the pass before prefill" in report.summary()
    assert wire.flushes == 1  # what ran is still flushed


def test_a_failed_request_is_counted_and_the_pass_goes_on(caplog):
    caplog.set_level(logging.INFO, logger="smg_grpc_servicer.warmup")
    plan = plan_warmup(SMALL, "fast")
    wire = _Wire(fail=lambda request: len(request.token_ids) == 8 and request.max_tokens == 1)
    report = run_warmup(plan, wire, budget_secs=30)
    assert report.errors == 2  # the 8-token shape, first pass and second
    assert report.covered == len(plan.steps) - 2
    assert any(
        r.levelno == logging.WARNING
        and "prefill 8 tokens: 1 of 1 requests failed" in r.getMessage()
        for r in caplog.records
    )


def test_three_failed_steps_in_a_row_stop_the_pass():
    plan = plan_warmup(SMALL, "fast")
    wire = _Wire(fail=lambda request: True)
    report = run_warmup(plan, wire, budget_secs=30)
    assert len(report.results) == warmup.CONSECUTIVE_FAILED_STEPS
    # The end line names the first of them: the shape the engine refused.
    assert report.stopped == (
        f"{warmup.CONSECUTIVE_FAILED_STEPS} steps failed in a row, from "
        "decode batch 4 down to 1 (4 requests)"
    )
    assert "from decode batch 4 down to 1 (4 requests)" in report.summary()


def test_the_end_line_names_the_step_that_opened_the_run_past_a_partly_failed_one():
    """A partly failed step neither extends nor ends a run of whole failures,
    so the run's length does not locate its first step: the four-request
    decode step, moved second, fails one request between whole failures of
    the steps around it, and the line names the first step, not the decode
    step the old arithmetic landed on."""
    small = plan_warmup(SMALL, "fast")
    decode, first, *rest = small.steps
    assert len(decode.requests) == 4 and len(first.requests) == 1
    plan = dataclasses.replace(small, steps=(first, decode, *rest))
    # The first step fails; of the decode step's four only the first (the
    # step's requests go out on four threads at once, so the spared ones are
    # named by id, not counted on arrival); then every request fails: two
    # more whole steps make three.
    spared = {request.request_id for request in decode.requests[1:]}
    assert len(spared) == 3, "the decode step's requests carry distinct ids"
    wire = _Wire(fail=lambda request: request.request_id not in spared)
    report = run_warmup(plan, wire, budget_secs=30)
    assert [r.errors for r in report.results] == [1, 1, 1, 1]
    assert report.stopped == (
        f"{warmup.CONSECUTIVE_FAILED_STEPS} steps failed in a row, from {first.name}"
    )


def test_a_flush_the_engine_refuses_is_a_line_not_a_failure(caplog):
    caplog.set_level(logging.INFO, logger="smg_grpc_servicer.warmup")
    wire = _Wire()
    wire.flush_cache = lambda timeout=None: (_ for _ in ()).throw(RuntimeError("UNIMPLEMENTED"))
    report = run_warmup(plan_warmup(SMALL, "fast"), wire, budget_secs=30)
    assert report.flushed is False and "was not flushed" in report.summary()
    # The end line says why, in the wire's words; so does the line at the refusal.
    assert report.flush_refusal == "UNIMPLEMENTED"
    assert report.summary().endswith("(the warm-up's blocks stay cached): UNIMPLEMENTED")
    assert "The warm-up's cache flush was not accepted: UNIMPLEMENTED" in caplog.text


@pytest.mark.parametrize("module", [vllm_warmup, sglang_warmup, tokenspeed_warmup])
def test_a_flush_the_servicer_answers_as_refused_raises_its_message(module, monkeypatch):
    """A refusal the servicer answers (success false, with its reason) reaches
    the warm-up's end line like a raised status: the wire raises the message.
    An answer with no words stays a plain False; success stays True."""
    monkeypatch.setattr(warmup, "FLUSH_WAIT_SECS", 0)
    wire = module.GrpcWire.__new__(module.GrpcWire)
    refused = common_pb2.FlushCacheResponse(
        success=False, message="KV prefix cache reset refused; requests may be in flight"
    )
    wire._stub = SimpleNamespace(FlushCache=lambda request, timeout=None: refused)
    with pytest.raises(warmup.FlushRefused, match="requests may be in flight"):
        wire.flush_cache(1)
    flushed, refusal = warmup._flush(wire, logging.getLogger("test"))
    assert (flushed, refusal) == (False, "KV prefix cache reset refused; requests may be in flight")
    wire._stub = SimpleNamespace(
        FlushCache=lambda request, timeout=None: common_pb2.FlushCacheResponse(success=False)
    )
    assert wire.flush_cache(1) is False
    wire._stub = SimpleNamespace(
        FlushCache=lambda request, timeout=None: common_pb2.FlushCacheResponse(success=True)
    )
    assert wire.flush_cache(1) is True


class _BusyEngine(sgl_grpc.SglangSchedulerServicer):
    """A stand-in that refuses its first ``refusals`` flushes in the words a
    busy SGLang's refusal reaches the wire; with a ``code`` every flush errors."""

    def __init__(self, refusals=0, code=None):
        self.refusals, self.code, self.asks = refusals, code, 0

    def Generate(self, request, context):
        yield sgl_pb.GenerateResponse(complete=sgl_pb.GenerateComplete())

    def FlushCache(self, request, context):
        self.asks += 1
        if self.code is not None:
            context.abort(self.code, "the scheduler is gone")
        if self.asks <= self.refusals:
            return common_pb2.FlushCacheResponse(success=False, message="failed")
        return common_pb2.FlushCacheResponse(success=True)


def _warm_up_busy(engine):
    server, target = _serve(sgl_grpc.add_SglangSchedulerServicer_to_server, engine)
    wire = sglang_warmup.warmup_wire(target)
    try:
        started = time.monotonic()
        report = run_warmup(plan_warmup(SMALL, "fast"), wire, budget_secs=30)
        return report, time.monotonic() - started
    finally:
        wire.close()
        server.stop(0)


def test_a_flush_a_busy_engine_refuses_is_asked_again_until_it_is_accepted(monkeypatch, caplog):
    """An engine with a host cache refuses a flush while the last blocks are
    still being copied out: a moment later it accepts the same call."""
    monkeypatch.setattr(warmup, "FLUSH_RETRY_SECS", 0.01)
    caplog.set_level(logging.INFO, logger="smg_grpc_servicer.warmup")
    engine = _BusyEngine(refusals=3)
    report, _ = _warm_up_busy(engine)
    assert (report.flushed, report.flush_refusal, engine.asks) == (True, None, 4)
    assert "not flushed" not in report.summary() and "not accepted" not in caplog.text


class _Clock:
    """The warm-up's clock under a test's hand: a sleep only moves it."""

    def __init__(self, monkeypatch):
        self.now = 0.0
        monkeypatch.setattr(warmup, "time", self)

    def monotonic(self):
        return self.now

    def sleep(self, secs):
        self.now += secs


def test_a_flush_refused_for_ever_ends_after_the_wait_with_one_line(monkeypatch, caplog):
    caplog.set_level(logging.INFO, logger="smg_grpc_servicer.warmup")
    clock, asks, wire = _Clock(monkeypatch), [], _Wire()

    def flush_cache(timeout=None):
        asks.append(clock.now)
        raise warmup.FlushRefused("failed")

    wire.flush_cache = flush_cache
    report = run_warmup(plan_warmup(SMALL, "fast"), wire, budget_secs=30)
    assert report.covered == len(report.plan.steps) and report.flushed is False
    assert len(asks) > 2 and asks[-1] < clock.now == warmup.FLUSH_WAIT_SECS
    assert report.summary().endswith("(the warm-up's blocks stay cached): failed")
    lines = [m for r in caplog.records if "not accepted" in (m := r.getMessage())]
    assert lines == ["The warm-up's cache flush was not accepted: failed"]


@pytest.mark.parametrize("refused_after, asks", [(0.1, 2), (4.9, 1)])
@pytest.mark.parametrize("module", [vllm_warmup, sglang_warmup, tokenspeed_warmup])
def test_an_ask_after_a_refusal_gets_only_what_is_left_of_the_wait(
    monkeypatch, module, refused_after, asks
):
    """The first ask is refused; every one after it runs into its timeout."""
    clock, timeouts = _Clock(monkeypatch), []

    def flush(request, timeout):
        timeouts.append(timeout)
        if len(timeouts) > 1:
            clock.now += timeout
            raise RuntimeError("Deadline Exceeded")
        clock.now += refused_after
        return common_pb2.FlushCacheResponse(success=False, message="failed")

    wire = module.GrpcWire.__new__(module.GrpcWire)
    wire._stub = SimpleNamespace(FlushCache=flush)
    flushed, refusal = warmup._flush(wire, logging.getLogger("test"))
    assert flushed is False and clock.now == pytest.approx(warmup.FLUSH_WAIT_SECS)
    assert len(timeouts) == asks and timeouts[0] == 60
    assert refusal == ("failed" if asks == 1 else "failed, then Deadline Exceeded")


def test_a_flush_that_errors_is_not_asked_again():
    engine = _BusyEngine(code=grpc.StatusCode.INTERNAL)
    report, _ = _warm_up_busy(engine)
    assert (report.flushed, report.flush_refusal) == (False, "the scheduler is gone")
    assert engine.asks == 1


@pytest.mark.parametrize(
    "answers, refusal",
    [
        ("later", None),
        ("never", "not flushed within 0.1 s"),
        ("silence", "not flushed within 0.1 s"),
        ("timeout", "rank 2 IPC timed out"),
    ],
)
def test_the_in_process_vllm_wire_asks_again_within_the_wait(monkeypatch, answers, refusal):
    """The engine accepts its third reset, refuses every one, answers none, or
    raises a timeout of its own, which keeps its words and is not asked again."""
    monkeypatch.setattr(warmup, "FLUSH_WAIT_SECS", 0.1)
    monkeypatch.setattr(warmup, "FLUSH_RETRY_SECS", 0.01)
    asks = []

    async def reset_prefix_cache(**kwargs):
        asks.append(kwargs)
        if answers == "silence":
            await asyncio.Event().wait()
        if answers == "timeout":
            raise TimeoutError("rank 2 IPC timed out")
        return answers == "later" and len(asks) == 3

    async def generate(request, timeout):
        return None

    wire = vllm_warmup.EngineWire(SimpleNamespace(reset_prefix_cache=reset_prefix_cache))
    monkeypatch.setattr(wire, "generate", generate)

    async def bounded():
        pass_ = warmup.run_warmup_async(plan_warmup(SMALL, "fast"), wire, budget_secs=30)
        return await asyncio.wait_for(pass_, 2)

    report = asyncio.run(bounded())
    assert report.covered == len(report.plan.steps)
    assert report.flushed is (refusal is None) and report.flush_refusal == refusal
    assert len(asks) == 1 if answers in ("silence", "timeout") else len(asks) > 2


def test_a_status_with_empty_details_is_worded_by_its_code():
    """A status whose details are empty would put its multi-line repr on the
    end line; its code's name is the one-line reason instead."""

    class _Status(Exception):
        def details(self):
            return ""

        def code(self):
            return SimpleNamespace(name="UNAVAILABLE")

        def __str__(self):
            return "<_InactiveRpcError of RPC that terminated with:\n\tstatus = UNAVAILABLE\n>"

    assert warmup._refusal(_Status()) == "UNAVAILABLE"
    wire = _Wire()
    wire.flush_cache = lambda timeout=None: (_ for _ in ()).throw(_Status())
    flushed, refusal = warmup._flush(wire, logging.getLogger("test"))
    assert (flushed, refusal) == (False, "UNAVAILABLE") and "\n" not in refusal


def test_a_multi_line_refusal_is_worded_on_one_line():
    """Details with newlines (an engine's multi-line message forwarded by the
    servicer), and an exception text with newlines, read as one line on the
    end line; whitespace-only details fall through to the code's name."""

    class _Status(Exception):
        def __init__(self, text):
            super().__init__(text)
            self._text = text

        def details(self):
            return self._text

        def code(self):
            return SimpleNamespace(name="FAILED_PRECONDITION")

        def __str__(self):
            return "<_InactiveRpcError of RPC that terminated with:\n\tstatus = ...\n>"

    assert (
        warmup._refusal(_Status("engine busy:\n\tflush refused while 3 requests run\n"))
        == "engine busy: flush refused while 3 requests run"
    )
    assert warmup._refusal(_Status(" \n\t ")) == "FAILED_PRECONDITION"
    assert warmup._refusal(RuntimeError("line one\nline two")) == "line one line two"
    wire = _Wire()
    wire.flush_cache = lambda timeout=None: (_ for _ in ()).throw(_Status("a\nb"))
    report = run_warmup(plan_warmup(SMALL, "fast"), wire, budget_secs=30)
    assert report.flush_refusal == "a b"
    assert "\n" not in report.summary() and report.summary().endswith(": a b")


def test_a_refused_flush_is_worded_by_the_status_details_not_its_repr():
    """A gRPC status' ``str`` runs over several lines (code, details, debug
    string); the end line carries its ``details()`` alone."""

    class _Status(RuntimeError):
        def __str__(self):
            return "<_InactiveRpcError of RPC that terminated with:\n\tstatus = UNIMPLEMENTED\n>"

        def details(self):
            return "FlushCache is not available through this servicer: the wire carries no flush"

    wire = _Wire()
    wire.flush_cache = lambda timeout=None: (_ for _ in ()).throw(_Status())
    report = run_warmup(plan_warmup(SMALL, "fast"), wire, budget_secs=30)
    assert report.flushed is False
    assert report.flush_refusal == (
        "FlushCache is not available through this servicer: the wire carries no flush"
    )
    assert "\n" not in report.summary()
    assert report.summary().endswith(": " + report.flush_refusal)


def test_the_async_pass_words_a_refused_flush_the_same_way():
    class _Refusing:
        async def generate(self, request, timeout):
            return None

        async def flush_cache(self, timeout=None):
            raise RuntimeError("UNIMPLEMENTED")

        async def close(self):
            return None

    report = asyncio.run(
        warmup.run_warmup_async(plan_warmup(SMALL, "fast"), _Refusing(), budget_secs=30)
    )
    assert report.flushed is False and report.flush_refusal == "UNIMPLEMENTED"
    assert report.summary().endswith("(the warm-up's blocks stay cached): UNIMPLEMENTED")


def test_the_async_pass_matches_the_blocking_one():
    class AsyncWire:
        def __init__(self):
            self.requests = []
            self.flushes = 0

        async def generate(self, request, timeout):
            self.requests.append(request)
            await asyncio.sleep(0)

        async def flush_cache(self, timeout=None):
            self.flushes += 1
            return True

        async def close(self):
            return None

    plan = plan_warmup(SMALL, "fast")
    wire = AsyncWire()
    report = asyncio.run(warmup.run_warmup_async(plan, wire, budget_secs=30))
    assert report.covered == len(plan.steps) and wire.flushes == 1
    assert len(wire.requests) == sum(len(step.requests) for step in plan.steps)


def test_a_requests_timeout_is_the_callers_clamped_to_what_is_left_of_the_budget():
    plan = plan_warmup(SMALL, "fast")
    wire = _Wire(delay=0.01)
    run_warmup(plan, wire, budget_secs=5.0, request_timeout_secs=600.0)
    assert len(wire.timeouts) == sum(len(step.requests) for step in plan.steps)
    assert max(wire.timeouts) <= 5.0 and min(wire.timeouts) >= warmup.REQUEST_TIMEOUT_FLOOR_SECS
    assert wire.timeouts[0] > wire.timeouts[-1]  # the remainder shrinks as the pass runs
    wire = _Wire()
    run_warmup(plan, wire, budget_secs=5.0, request_timeout_secs=0.5)
    assert set(wire.timeouts) == {0.5}  # a shorter timeout of the caller's stands

    class AsyncWire:
        def __init__(self):
            self.timeouts = []

        async def generate(self, request, timeout):
            self.timeouts.append(timeout)

        async def flush_cache(self, timeout=None):
            return True

        async def close(self):
            return None

    wire = AsyncWire()
    asyncio.run(warmup.run_warmup_async(plan, wire, budget_secs=5.0, request_timeout_secs=600.0))
    assert max(wire.timeouts) <= 5.0 and min(wire.timeouts) >= warmup.REQUEST_TIMEOUT_FLOOR_SECS


def test_a_hanging_request_cannot_hold_the_pass_past_the_budget(monkeypatch):
    monkeypatch.setattr(warmup, "REQUEST_TIMEOUT_FLOOR_SECS", 0.05)

    class Hanging(_Wire):
        def generate(self, request, timeout):
            super().generate(request, timeout)
            time.sleep(timeout)  # the engine never answers; the wire's deadline fires
            raise TimeoutError(f"deadline after {timeout:.2f} s")

    plan = plan_warmup(SMALL, "fast")
    started = time.monotonic()
    report = run_warmup(plan, Hanging(), budget_secs=0.3, request_timeout_secs=600.0)
    elapsed = time.monotonic() - started
    assert report.budget_hit and report.errors >= 1 and report.covered == 0
    assert elapsed < 1.0  # the budget, the floor and some slack; never the 600 s timeout
    assert "the budget ended the pass" in report.summary()


def test_a_thread_the_host_refuses_fails_that_request_and_the_pass_goes_on(monkeypatch, caplog):
    caplog.set_level(logging.INFO, logger="smg_grpc_servicer.warmup")
    real_submit = futures.ThreadPoolExecutor.submit
    granted = {"left": 2}

    def submit(self, fn, *args, **kwargs):
        if granted["left"] == 0:
            raise RuntimeError("can't start new thread")
        granted["left"] -= 1
        return real_submit(self, fn, *args, **kwargs)

    monkeypatch.setattr(futures.ThreadPoolExecutor, "submit", submit)
    plan = plan_warmup(SMALL, "fast")  # the staircase sends four requests together
    wire = _Wire()
    report = run_warmup(plan, wire, budget_secs=30)
    assert report.results[0].errors == 2 and report.covered == len(plan.steps) - 1
    assert len(wire.requests) == 2 + len(plan.steps) - 1
    assert any(
        "decode batch 4 down to 1 (4 requests): 2 of 4 requests failed" in r.getMessage()
        for r in caplog.records
    )


# ---------------------------------------------------------------------------
# The wires, against an in-process stand-in for each engine's service
# ---------------------------------------------------------------------------


class _Seen:
    """What a stand-in engine saw: (prompt length, max tokens) per request,
    the flushes, the largest number of requests in flight at once."""

    def __init__(self):
        self.requests: list[tuple[int, int]] = []
        self.ranks: list[int | None] = []
        self.bootstraps: list[tuple[str, int] | None] = []
        self.logprobs: list[tuple[bool, int]] = []
        self.repetition_penalties: list[float] = []
        self.flushes = 0
        self.inflight = 0
        self.max_inflight = 0
        self.lock = threading.Lock()

    def enter(
        self,
        prompt_len,
        max_tokens,
        rank=None,
        bootstrap=None,
        logprob=(False, 0),
        repetition_penalty=1.0,
    ):
        with self.lock:
            self.inflight += 1
            self.max_inflight = max(self.max_inflight, self.inflight)
            self.requests.append((prompt_len, max_tokens))
            self.ranks.append(rank)
            self.bootstraps.append(bootstrap)
            self.logprobs.append(logprob)
            self.repetition_penalties.append(repetition_penalty)

    def leave(self):
        with self.lock:
            self.inflight -= 1


def _never(prompt_len, max_tokens):
    return False


def _refuse(context, shape, refusal):
    """A stand-in's refusal in the status encoding (``refusal == "status"``,
    the Python TokenSpeed servicer's and the Rust SGLang servicer's answer):
    the call ends with INVALID_ARGUMENT and the engine's words, nothing is
    streamed (``context.abort`` raises). In the completion encoding the
    caller streams the abort finish itself."""
    if refusal == "status":
        context.abort(
            grpc.StatusCode.INVALID_ARGUMENT,
            f"Invalid request: the input ({shape[0]} tokens) exceeds the engine's maximum "
            f"input length ({shape[0] - 1} tokens)",
        )


class _VllmEngine(vllm_grpc.VllmEngineServicer):
    def __init__(self, seen, refuse=_never, refusal="complete"):
        self.seen = seen
        self.refuse = refuse
        self.refusal = refusal

    def Generate(self, request, context):
        assert request.HasField("tokenized") and request.sampling_params.ignore_eos
        assert request.sampling_params.temperature == 0.0
        rank = request.data_parallel_rank if request.HasField("data_parallel_rank") else None
        shape = (len(request.tokenized.input_ids), request.sampling_params.max_tokens)
        self.seen.enter(*shape, rank)
        time.sleep(0.01)
        self.seen.leave()
        if self.refuse(*shape):
            # An engine that ended the request at admission, in either
            # encoding a servicer answers it with: the status, or a
            # completion with the abort finish and no token.
            _refuse(context, shape, self.refusal)
            yield vllm_pb.GenerateResponse(complete=vllm_pb.GenerateComplete(finish_reason="abort"))
            return
        yield vllm_pb.GenerateResponse(complete=vllm_pb.GenerateComplete(finish_reason="length"))

    def FlushCache(self, request, context):
        self.seen.flushes += 1
        return common_pb2.FlushCacheResponse(success=True)


class _SglangEngine(sgl_grpc.SglangSchedulerServicer):
    def __init__(self, seen, refuse=_never, refusal="complete"):
        self.seen = seen
        self.refuse = refuse
        self.refusal = refusal

    def Generate(self, request, context):
        params = request.sampling_params
        assert params.ignore_eos and params.top_k == 1 and params.top_p == 1.0 and params.n == 1
        bootstrap = None
        if request.HasField("disaggregated_params"):
            disaggregated = request.disaggregated_params
            bootstrap = (disaggregated.bootstrap_host, disaggregated.bootstrap_room)
        shape = (len(request.tokenized.input_ids), params.max_new_tokens)
        rank = request.data_parallel_rank if request.HasField("data_parallel_rank") else None
        self.seen.enter(
            *shape,
            rank,
            bootstrap=bootstrap,
            logprob=(bool(request.return_logprob), int(request.logprob_start_len)),
            repetition_penalty=float(params.repetition_penalty),
        )
        time.sleep(0.01)
        self.seen.leave()
        if self.refuse(*shape):
            _refuse(context, shape, self.refusal)
            yield sgl_pb.GenerateResponse(complete=sgl_pb.GenerateComplete(finish_reason="abort"))
            return
        yield sgl_pb.GenerateResponse(complete=sgl_pb.GenerateComplete())

    def FlushCache(self, request, context):
        context.abort(grpc.StatusCode.UNIMPLEMENTED, "no cache flush on this wire")


class _TokenSpeedEngine(ts_grpc.TokenSpeedSchedulerServicer):
    def __init__(self, seen, refuse=_never, refusal="complete"):
        self.seen = seen
        self.refuse = refuse
        self.refusal = refusal

    def Generate(self, request, context):
        assert request.sampling_params.ignore_eos and request.sampling_params.temperature == 0.0
        shape = (len(request.tokenized.input_ids), request.sampling_params.max_new_tokens)
        self.seen.enter(*shape)
        time.sleep(0.01)
        self.seen.leave()
        if self.refuse(*shape):
            _refuse(context, shape, self.refusal)
            yield ts_pb.GenerateResponse(complete=ts_pb.GenerateComplete(finish_reason="abort"))
            return
        yield ts_pb.GenerateResponse(complete=ts_pb.GenerateComplete())

    def FlushCache(self, request, context):
        self.seen.flushes += 1
        return common_pb2.FlushCacheResponse(success=True)


def _serve(add, servicer):
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=16))
    add(servicer, server)
    port = server.add_insecure_port("127.0.0.1:0")
    server.start()
    return server, f"127.0.0.1:{port}"


@pytest.mark.parametrize(
    "add, engine, wire_of, flushable",
    [
        (vllm_grpc.add_VllmEngineServicer_to_server, _VllmEngine, vllm_warmup.warmup_wire, True),
        (
            sgl_grpc.add_SglangSchedulerServicer_to_server,
            _SglangEngine,
            sglang_warmup.warmup_wire,
            False,
        ),
        (
            ts_grpc.add_TokenSpeedSchedulerServicer_to_server,
            _TokenSpeedEngine,
            tokenspeed_warmup.warmup_wire,
            True,
        ),
    ],
    ids=["vllm", "sglang", "tokenspeed"],
)
def test_each_wire_drives_the_plan_through_the_engines_own_service(add, engine, wire_of, flushable):
    seen = _Seen()
    server, target = _serve(add, engine(seen))
    try:
        plan = plan_warmup(SMALL, "fast")
        wire = wire_of(target)
        try:
            report = run_warmup(plan, wire, budget_secs=30, request_timeout_secs=10)
        finally:
            wire.close()
    finally:
        server.stop(0)
    assert report.covered == len(plan.steps) and report.errors == 0
    expected = [(len(r.token_ids), r.max_tokens) for step in plan.steps for r in step.requests]
    assert sorted(seen.requests) == sorted(expected)
    assert seen.max_inflight >= 2  # the staircase reached the engine together, not one by one
    assert report.flushed is flushable and seen.flushes == (1 if flushable else 0)
    # A refusal over the wire reaches the end line as the status' details.
    assert report.flush_refusal == (None if flushable else "no cache flush on this wire")


def test_the_sglang_wire_carries_a_lone_legs_stand_in_bootstrap():
    """A prefill or decode side's plan runs without its peer: every request
    carries the engine's stand-in bootstrap (the host and room 0) the way the
    engine's own warm-up sends it; a single engine's requests carry none. Over
    two ranks each request is pinned to its rank and its stand-in room is that
    rank, so a prefill side, which places a disaggregated request by its room's
    residue, runs the request where the plan pinned it."""
    seen = _Seen()
    server, target = _serve(sgl_grpc.add_SglangSchedulerServicer_to_server, _SglangEngine(seen))
    try:
        wire = sglang_warmup.warmup_wire(target)
        try:
            lone = plan_warmup(dataclasses.replace(SMALL, lone_leg_bootstrap="2.2.2.2"), "fast")
            report = run_warmup(lone, wire, budget_secs=30, request_timeout_secs=10)
            carried = len(seen.requests)
            run_warmup(plan_warmup(SMALL, "fast"), wire, budget_secs=30, request_timeout_secs=10)
            plain = len(seen.requests)
            two = plan_warmup(
                dataclasses.replace(SMALL, lone_leg_bootstrap="2.2.2.2", data_parallel_size=2),
                "fast",
            )
            two_report = run_warmup(two, wire, budget_secs=30, request_timeout_secs=10)
        finally:
            wire.close()
    finally:
        server.stop(0)
    assert report.covered == len(lone.steps) and report.errors == 0
    assert carried >= 2 and set(seen.bootstraps[:carried]) == {("2.2.2.2", 0)}
    assert set(seen.ranks[:carried]) == {None}  # one rank: no pin
    assert set(seen.bootstraps[carried:plain]) == {None}
    assert two_report.covered == len(two.steps) and two_report.errors == 0
    assert set(zip(seen.ranks[plain:], seen.bootstraps[plain:])) == {
        (0, ("2.2.2.2", 0)),
        (1, ("2.2.2.2", 1)),
    }


def test_the_sglang_wire_forwards_return_logprob_with_start_len_zero():
    """A logprob warm-up request sets return_logprob=True and logprob_start_len=0
    on the SGLang proto wire while ordinary requests leave return_logprob off."""
    seen = _Seen()
    server, target = _serve(sgl_grpc.add_SglangSchedulerServicer_to_server, _SglangEngine(seen))
    try:
        wire = sglang_warmup.warmup_wire(target)
        try:
            plan = plan_warmup(
                dataclasses.replace(
                    SMALL,
                    lone_leg_bootstrap="2.2.2.2",
                    prefill_only=True,
                    prefill_only_step=True,
                    logprob_warmup=True,
                ),
                "fast",
            )
            report = run_warmup(plan, wire, budget_secs=30, request_timeout_secs=10)
        finally:
            wire.close()
    finally:
        server.stop(0)
    assert report.covered == len(plan.steps) and report.errors == 0
    assert seen.logprobs.count((True, 0)) == 1
    assert all(entry in ((False, 0), (True, 0)) for entry in seen.logprobs)


def test_the_sglang_wire_forwards_repetition_penalty():
    """Penalty warm-up requests carry the configured repetition_penalty on the
    SGLang proto wire while ordinary requests keep neutral 1.0."""
    seen = _Seen()
    server, target = _serve(sgl_grpc.add_SglangSchedulerServicer_to_server, _SglangEngine(seen))
    try:
        wire = sglang_warmup.warmup_wire(target)
        try:
            plan = plan_warmup(
                dataclasses.replace(
                    SMALL,
                    lone_leg_bootstrap="2.2.2.2",
                    prefill_only=False,
                    prefill_batch_warmup=True,
                    repetition_penalty=1.05,
                ),
                "fast",
            )
            report = run_warmup(plan, wire, budget_secs=30, request_timeout_secs=10)
        finally:
            wire.close()
    finally:
        server.stop(0)
    assert report.covered == len(plan.steps) and report.errors == 0
    penalized = [
        (shape, pen)
        for shape, pen in zip(seen.requests, seen.repetition_penalties)
        if pen != pytest.approx(1.0)
    ]
    assert len(penalized) == 3  # B=1 plus B=2 (2 concurrent requests)
    assert all(pen == pytest.approx(1.05, rel=1e-5) for _, pen in penalized)
    assert all(max_tok == 2 for (_, max_tok), _ in penalized)


@pytest.mark.parametrize(
    "finish, tokens, words",
    [
        ("length", 1, None),
        ("stop", 3, None),
        ("", 0, None),  # a stand-in's completion without a finish
        (None, 0, None),
        ("abort", 0, "the engine ended the request with finish_reason 'abort' before any token"),
        ("abort", 2, "the engine ended the request with finish_reason 'abort' after 2 tokens"),
        ("error", 1, "the engine ended the request with finish_reason 'error' after 1 token"),
    ],
)
def test_a_request_the_engine_did_not_serve_is_worded_by_its_finish_and_its_tokens(
    finish, tokens, words
):
    error = warmup.unserved(finish, tokens)
    assert (None if error is None else str(error)) == words
    assert error is None or isinstance(error, warmup.UnservedRequest)


def test_a_run_of_refused_shapes_does_not_stop_the_pass(caplog):
    """An engine whose input bound sits below the plan's longest prompts
    refuses those steps in a row (the prefill shapes run in ascending
    order). They are failed steps, not the stop meant for an engine that
    answers nothing: the steps after them (the re-measures, the chunk
    remainders) still run."""
    caplog.set_level(logging.INFO, logger="smg_grpc_servicer.warmup")
    plan = plan_warmup(SMALL, "fast")
    longest = sorted({len(r.token_ids) for s in plan.steps for r in s.requests})[-3:]
    assert len(longest) == 3

    class Refusing(_Wire):
        def generate(self, request, timeout):
            super().generate(request, timeout)
            if len(request.token_ids) in longest and request.max_tokens == 1:
                raise warmup.unserved("abort", 0)

    wire = Refusing()
    report = run_warmup(plan, wire, budget_secs=30)
    assert report.stopped is None and not report.budget_hit
    assert len(report.results) == len(plan.steps)  # every step ran
    refused = [r for r in report.results if r.errors]
    assert len(refused) >= 3 and all(r.errors == len(r.step.requests) for r in refused)
    assert report.covered == len(plan.steps) - len(refused)
    assert len(wire.requests) == sum(len(s.requests) for s in plan.steps)
    assert (
        "stopped" not in report.summary()
        and f"({len(refused)} failed requests)" in report.summary()
    )


def test_a_wire_refusing_from_the_first_request_on_still_stops_the_pass(caplog):
    """A refusal holds the streak only once some step was covered. A
    servicer that refuses every request from the first one on (a field the
    engine rejects on every call, a version skew) is not the engine the rule
    above was written for: the pass stops after three steps as it does for
    any failure, instead of warning once per step over the whole plan."""
    caplog.set_level(logging.INFO, logger="smg_grpc_servicer.warmup")
    plan = plan_warmup(SMALL, "fast")

    class RefusingAll(_Wire):
        def generate(self, request, timeout):
            super().generate(request, timeout)
            raise warmup.unserved("abort", 0)

    report = run_warmup(plan, RefusingAll(), budget_secs=30)
    stop = warmup.CONSECUTIVE_FAILED_STEPS
    assert len(report.results) == stop and report.covered == 0
    assert report.errors == sum(len(step.requests) for step in plan.steps[:stop])
    assert (
        report.stopped
        == f"{stop} steps failed in a row, from decode batch 4 down to 1 (4 requests)"
    )
    warnings = [
        r.getMessage()
        for r in caplog.records
        if r.levelno == logging.WARNING and r.getMessage().startswith("Warm-up step ")
    ]
    assert len(warnings) == stop and all("finish_reason 'abort'" in w for w in warnings)


@pytest.mark.parametrize(
    "add, engine, wire_of",
    [
        (vllm_grpc.add_VllmEngineServicer_to_server, _VllmEngine, vllm_warmup.warmup_wire),
        (sgl_grpc.add_SglangSchedulerServicer_to_server, _SglangEngine, sglang_warmup.warmup_wire),
        (
            ts_grpc.add_TokenSpeedSchedulerServicer_to_server,
            _TokenSpeedEngine,
            tokenspeed_warmup.warmup_wire,
        ),
    ],
    ids=["vllm", "sglang", "tokenspeed"],
)
@pytest.mark.parametrize(
    "refusal, worded",
    [
        ("complete", "finish_reason 'abort' before any token"),
        ("status", "INVALID_ARGUMENT: Invalid request: the input (8 tokens) exceeds"),
    ],
    ids=["as-a-completion", "as-a-status"],
)
def test_a_request_the_engine_ended_with_an_abort_is_a_failed_request_on_every_wire(
    add, engine, wire_of, refusal, worded, caplog
):
    """An engine that refuses a request at admission answers in one of two
    encodings: a completion with the abort finish and no token (the
    servicer's gRPC call succeeds), or the status its code means
    (INVALID_ARGUMENT with the engine's words). Either way the step is a
    failed one, named in the warning with the finish or the status, not a
    covered one; the pass goes on."""
    caplog.set_level(logging.INFO, logger="smg_grpc_servicer.warmup")
    seen = _Seen()
    refused = engine(
        seen,
        refuse=lambda prompt_len, max_tokens: prompt_len == 8 and max_tokens == 1,
        refusal=refusal,
    )
    server, target = _serve(add, refused)
    try:
        plan = plan_warmup(SMALL, "fast")
        wire = wire_of(target)
        try:
            report = run_warmup(plan, wire, budget_secs=30, request_timeout_secs=10)
        finally:
            wire.close()
    finally:
        server.stop(0)
    assert report.errors == 2  # the 8-token shape, first pass and measured again
    assert report.covered == len(plan.steps) - 2
    expected = [(len(r.token_ids), r.max_tokens) for step in plan.steps for r in step.requests]
    assert sorted(seen.requests) == sorted(expected)  # the pass went on past the refusals
    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert any(
        "prefill 8 tokens: 1 of 1 requests failed" in line and worded in line for line in warnings
    ), warnings
    assert "0 failed requests" not in report.summary() and "(2 failed requests)" in report.summary()


@pytest.mark.parametrize(
    "add, engine, wire_of",
    [
        (vllm_grpc.add_VllmEngineServicer_to_server, _VllmEngine, vllm_warmup.warmup_wire),
        (sgl_grpc.add_SglangSchedulerServicer_to_server, _SglangEngine, sglang_warmup.warmup_wire),
        (
            ts_grpc.add_TokenSpeedSchedulerServicer_to_server,
            _TokenSpeedEngine,
            tokenspeed_warmup.warmup_wire,
        ),
    ],
    ids=["vllm", "sglang", "tokenspeed"],
)
def test_a_run_of_refusals_answered_as_a_status_does_not_stop_the_pass_on_any_wire(
    add, engine, wire_of
):
    """The in-process rule above, over the wire in the status encoding: an
    engine whose input bound sits below the plan's three longest prompts
    answers each of those steps with INVALID_ARGUMENT, in a row; they are
    failed steps, and every step after them still runs."""
    plan = plan_warmup(SMALL, "fast")
    longest = sorted({len(r.token_ids) for s in plan.steps for r in s.requests})[-3:]
    seen = _Seen()
    refusing = engine(
        seen,
        refuse=lambda prompt_len, max_tokens: prompt_len in longest and max_tokens == 1,
        refusal="status",
    )
    server, target = _serve(add, refusing)
    try:
        wire = wire_of(target)
        try:
            report = run_warmup(plan, wire, budget_secs=30, request_timeout_secs=10)
        finally:
            wire.close()
    finally:
        server.stop(0)
    assert report.stopped is None and not report.budget_hit
    assert len(report.results) == len(plan.steps)  # every step ran
    refused = [r for r in report.results if r.errors]
    assert len(refused) >= 3 and all(r.errors == len(r.step.requests) for r in refused)
    assert report.covered == len(plan.steps) - len(refused)
    assert len(seen.requests) == sum(len(s.requests) for s in plan.steps)


class _RaisedStatus(grpc.RpcError):
    """A raised status as the stub raises it: ``code()`` and ``details()``."""

    def __init__(self, code, details=""):
        self._code, self._details = code, details

    def code(self):
        return self._code

    def details(self):
        return self._details


@pytest.mark.parametrize(
    "error, words",
    [
        (
            _RaisedStatus(grpc.StatusCode.INVALID_ARGUMENT, "the input exceeds the bound"),
            "the engine refused the request: INVALID_ARGUMENT: the input exceeds the bound",
        ),
        (
            _RaisedStatus(grpc.StatusCode.RESOURCE_EXHAUSTED),
            "the engine refused the request: RESOURCE_EXHAUSTED: no details",
        ),
        (_RaisedStatus(grpc.StatusCode.UNAVAILABLE, "connection refused"), None),
        (_RaisedStatus(grpc.StatusCode.DEADLINE_EXCEEDED), None),
        (_RaisedStatus(grpc.StatusCode.INTERNAL, "boom"), None),
        (RuntimeError("the request ended without a complete frame"), None),
    ],
    ids=["invalid-argument", "resource-exhausted", "unavailable", "deadline", "internal", "other"],
)
def test_a_raised_status_is_a_refusal_by_its_code_alone(error, words):
    refusal = warmup.refused(error)
    assert (None if refusal is None else str(refusal)) == words
    assert refusal is None or isinstance(refusal, warmup.UnservedRequest)


def test_the_in_process_wire_counts_a_request_the_engine_ended_with_an_abort_as_failed(monkeypatch):
    """The Python servicer's in-process wire reads the last output's finish
    the same way: an abort with no token raises, a served request returns."""
    stub = types.ModuleType("vllm")
    stub.SamplingParams = lambda **kwargs: kwargs
    stub.TokensPrompt = lambda **kwargs: kwargs
    monkeypatch.setitem(sys.modules, "vllm", stub)

    class AsyncLlm:
        def __init__(self, finish, token_ids):
            self.finish, self.token_ids = finish, token_ids

        async def generate(self, prompt, params, request_id, **pinned):
            yield SimpleNamespace(
                outputs=[SimpleNamespace(finish_reason=self.finish, token_ids=self.token_ids)]
            )

    request = warmup.WarmupRequest("r", 3, 2, seed=0, vocab_size=100)
    assert (
        asyncio.run(vllm_warmup.EngineWire(AsyncLlm("length", [1, 2])).generate(request, 5)) is None
    )
    with pytest.raises(RuntimeError, match="finish_reason 'abort' before any token"):
        asyncio.run(vllm_warmup.EngineWire(AsyncLlm("abort", [])).generate(request, 5))


def test_the_vllm_wire_pins_each_request_to_its_rank_over_the_servicers_port():
    seen = _Seen()
    server, target = _serve(vllm_grpc.add_VllmEngineServicer_to_server, _VllmEngine(seen))
    try:
        wire = vllm_warmup.warmup_wire(target)
        try:
            two = plan_warmup(dataclasses.replace(SMALL, data_parallel_size=2), "fast")
            report = run_warmup(two, wire, budget_secs=30, request_timeout_secs=10)
            pinned = len(seen.requests)
            run_warmup(plan_warmup(SMALL, "fast"), wire, budget_secs=30, request_timeout_secs=10)
        finally:
            wire.close()
    finally:
        server.stop(0)
    assert report.covered == len(two.steps) and report.errors == 0
    one_ranks_shapes = sorted(
        (len(r.token_ids), r.max_tokens)
        for s in plan_warmup(SMALL, "fast").steps
        for r in s.requests
    )
    for rank in (0, 1):  # every rank saw every shape
        seen_on_rank = [
            shape for shape, r in zip(seen.requests[:pinned], seen.ranks[:pinned]) if r == rank
        ]
        assert sorted(seen_on_rank) == one_ranks_shapes
    assert set(seen.ranks[pinned:]) == {None}  # one rank: the field stays unset


def test_a_media_leg_follows_the_second_pass_and_precedes_the_chunk_remainders():
    """An engine module that asks for the media request gets one step with one
    media request per rank, after the measured second pass and before the
    chunk remainders (a budget cut takes the remainders first); without the
    flag no request carries media, and the start line counts the item."""
    plain = plan_warmup(SMALL, "full")
    assert not any(s.kind == "media" or any(r.media for r in s.requests) for s in plain.steps)
    assert "media" not in plain.describe()
    with_media = plan_warmup(
        dataclasses.replace(SMALL, media_leg=True, every_prefill_length=True), "full"
    )
    kinds = [step.kind for step in with_media.steps]
    assert kinds.count("media") == 1
    media_at = kinds.index("media")
    assert (kinds[media_at - 1], kinds[media_at + 1]) == ("again", "remainder")
    step = with_media.steps[media_at]
    assert [(r.media, r.max_tokens) for r in step.requests] == [(True, 1)]
    assert "one media item" in with_media.describe()
    # The fast level has no remainders: the media request ends the plan, one per rank.
    two_ranks = plan_warmup(
        dataclasses.replace(SMALL, media_leg=True, data_parallel_size=2), "fast"
    )
    assert two_ranks.steps[-1].kind == "media"
    assert [r.data_parallel_rank for r in two_ranks.steps[-1].requests] == [0, 1]


def test_the_sglang_wire_sends_the_media_leg_as_a_client_names_an_image():
    """The media request carries the rendered prompt and its ids (not
    the plan's drawn ids) and the image as a reference on the multimodal
    slot; a plain request keeps the plan's ids and no media; a media request
    on a wire given no media is an error, never a text request."""
    seen = []

    class _Engine(sgl_grpc.SglangSchedulerServicer):
        def Generate(self, request, context):
            seen.append(
                (
                    list(request.tokenized.input_ids),
                    request.tokenized.original_text,
                    list(request.mm_inputs.image_urls),
                    list(request.mm_inputs.modalities),
                )
            )
            yield sgl_pb.GenerateResponse(complete=sgl_pb.GenerateComplete())

    server, target = _serve(sgl_grpc.add_SglangSchedulerServicer_to_server, _Engine())
    try:
        media = sglang_warmup.MediaWarmup(
            prompt="<image>describe", input_ids=(5, 6, 7), image_url="data:image/png;base64,AAAA"
        )
        wire = sglang_warmup.warmup_wire(target, media=media)
        try:
            wire.generate(
                warmup.WarmupRequest("smg-warmup-0", 3, 1, seed=0, vocab_size=100, media=True), 10
            )
            wire.generate(warmup.WarmupRequest("smg-warmup-1", 3, 1, seed=1, vocab_size=100), 10)
        finally:
            wire.close()
        bare = sglang_warmup.warmup_wire(target)
        try:
            with pytest.raises(RuntimeError, match="nothing to send"):
                bare.generate(
                    warmup.WarmupRequest("smg-warmup-2", 3, 1, seed=2, vocab_size=100, media=True),
                    10,
                )
        finally:
            bare.close()
    finally:
        server.stop(0)
    assert seen[0] == ([5, 6, 7], "<image>describe", ["data:image/png;base64,AAAA"], ["image"])
    ids, text, urls, modalities = seen[1]
    assert (len(ids), text, urls, modalities) == (3, "warm-up", [], [])
    assert len(seen) == 2


def test_the_media_leg_material_comes_from_the_models_own_template(caplog):
    """The prompt is what the model's chat template renders around one image
    item and the question, its ids are that prompt's tokens, the image is the
    engine's own minimal PNG as a data URL; no tokenizer directory, a
    tokenizer that does not load, or a template that renders no image
    placeholder leaves the media request out, with the reason in the log."""

    class _Tokenizer:
        def __init__(self, placeholder):
            self.placeholder = placeholder

        def apply_chat_template(self, messages, tokenize, add_generation_prompt):
            assert tokenize is False and add_generation_prompt is True
            content = messages[0]["content"]
            images = sum(1 for part in content if part["type"] == "image")
            text = "".join(part["text"] for part in content if part["type"] == "text")
            return f"<user>{self.placeholder * images}{text}<assistant>"

        def __call__(self, text, add_special_tokens):
            assert add_special_tokens is False
            return {"input_ids": [len(text), 7]}

    loaded = []

    def load(directory):
        loaded.append(directory)
        return _Tokenizer("<image>")

    media = sglang_warmup.media_warmup("/tok", load_tokenizer=load)
    assert loaded == ["/tok"]
    assert media.prompt == "<user><image>Describe the image.<assistant>"
    assert media.input_ids == (len(media.prompt), 7)
    assert media.image_url == f"data:image/png;base64,{sglang_warmup.WARMUP_IMAGE_PNG_BASE64}"
    png = base64.b64decode(sglang_warmup.WARMUP_IMAGE_PNG_BASE64)
    assert png[:8] == b"\x89PNG\r\n\x1a\n" and png[16:24] == (32).to_bytes(4, "big") * 2

    def broken(directory):
        raise OSError("no tokenizer.json")

    with caplog.at_level("INFO"):
        assert sglang_warmup.media_warmup("/tok", load_tokenizer=lambda d: _Tokenizer("")) is None
        assert sglang_warmup.media_warmup(None, load_tokenizer=load) is None
        assert sglang_warmup.media_warmup("/tok", load_tokenizer=broken) is None
    assert "renders no image placeholder" in caplog.text
    assert "no tokenizer directory" in caplog.text
    assert "could not be rendered: no tokenizer.json" in caplog.text


def test_a_render_that_raises_is_a_warning_with_its_traceback(caplog):
    """The two expected omissions (no tokenizer directory, a chat template
    that renders no image placeholder) are INFO lines. A render that raises
    (a tokenizer that does not load, a template that fails, a tokenization
    error) is a fault worth a look: its line is a WARNING and carries the
    traceback; the media request is still left out and the servicer starts."""

    class _Tokenizer:
        def apply_chat_template(self, messages, tokenize, add_generation_prompt):
            raise ValueError("the template failed to render")

    def broken(directory):
        raise OSError("no tokenizer.json")

    with caplog.at_level(logging.INFO):
        assert sglang_warmup.media_warmup("/tok", load_tokenizer=broken) is None
        assert sglang_warmup.media_warmup("/tok", load_tokenizer=lambda d: _Tokenizer()) is None
        assert sglang_warmup.media_warmup(None, load_tokenizer=broken) is None
    omitted = [
        r for r in caplog.records if r.getMessage().startswith("Planned warm-up: no image request")
    ]
    assert [r.levelno for r in omitted] == [logging.WARNING, logging.WARNING, logging.INFO]
    assert [type(r.exc_info[1]) for r in omitted[:2]] == [OSError, ValueError]
    assert omitted[2].exc_info is None
    assert "Traceback (most recent call last)" in caplog.text
    assert "OSError: no tokenizer.json" in caplog.text
    assert "ValueError: the template failed to render" in caplog.text


def test_a_wire_over_a_borrowed_channel_leaves_it_open():
    seen = _Seen()
    server, target = _serve(sgl_grpc.add_SglangSchedulerServicer_to_server, _SglangEngine(seen))
    try:
        channel = grpc.insecure_channel(target)
        wire = sglang_warmup.warmup_wire("", channel=channel)
        wire.generate(warmup.WarmupRequest("r", 3, 2, seed=0, vocab_size=100), 10)
        wire.close()
        wire.generate(warmup.WarmupRequest("r2", 4, 1, seed=1, vocab_size=100), 10)  # still open
        channel.close()
    finally:
        server.stop(0)
    assert seen.requests == [(3, 2), (4, 1)]


# ---------------------------------------------------------------------------
# The engines' inputs
# ---------------------------------------------------------------------------


def test_the_vllm_inputs_come_from_the_resolved_configuration():
    config = SimpleNamespace(
        model_config=SimpleNamespace(
            model="m", max_model_len=4096, get_vocab_size=lambda: 32000, runner_type="generate"
        ),
        scheduler_config=SimpleNamespace(max_num_seqs=16, max_num_batched_tokens=2048),
        compilation_config=SimpleNamespace(cudagraph_capture_sizes=[8, 1, 4, 2, 16]),
    )
    inputs = vllm_warmup.warmup_inputs_from_config(config)
    assert (
        inputs.max_num_seqs,
        inputs.max_num_batched_tokens,
        inputs.max_model_len,
        inputs.vocab_size,
    ) == (16, 2048, 4096, 32000)
    assert inputs.capture_sizes == (1, 2, 4, 8, 16)
    assert inputs.data_parallel_size == 1  # no parallel config: one rank
    config.parallel_config = SimpleNamespace(data_parallel_size=4)
    assert vllm_warmup.warmup_inputs_from_config(config).data_parallel_size == 4
    config.model_config.runner_type = "pooling"
    assert vllm_warmup.warmup_inputs_from_config(config) is None


def test_a_lone_legs_plan_marks_every_request_and_says_so():
    lone = plan_warmup(dataclasses.replace(SMALL, lone_leg_bootstrap="2.2.2.2"), "fast")
    assert {r.lone_leg_bootstrap for s in lone.steps for r in s.requests} == {"2.2.2.2"}
    assert "the requests carrying the lone side's stand-in bootstrap" in lone.describe()
    plain = plan_warmup(SMALL, "fast")
    assert {r.lone_leg_bootstrap for s in plain.steps for r in s.requests} == {None}
    assert "stand-in bootstrap" not in plain.describe()


@pytest.mark.parametrize("level", ["fast", "full"])
@pytest.mark.parametrize("ranks", [1, 2])
def test_an_engine_that_runs_prefill_alone_plans_one_small_request_by_default(level, ranks):
    # The prefill side of a disaggregated pair never decodes, and an engine
    # release that keeps every stand-in transfer's KV ran a side's pool dry
    # under a ladder of them: by default its plan is one request of the
    # smallest shape per rank, so at most one small stand-in transfer per rank
    # is held.
    lone = dataclasses.replace(SMALL, lone_leg_bootstrap="2.2.2.2", data_parallel_size=ranks)
    prefill_only = plan_warmup(dataclasses.replace(lone, prefill_only=True), level)
    both = plan_warmup(lone, level)
    assert [s.kind for s in both.steps][:ranks] == ["decode"] * ranks and len(
        both.steps
    ) > ranks + 1
    assert [s.kind for s in prefill_only.steps] == ["prefill"]
    assert [s.name for s in prefill_only.steps] == ["prefill 8 tokens"]
    assert len(prefill_only.steps[0].requests) == ranks
    assert {r.prompt_tokens for r in prefill_only.steps[0].requests} == {
        warmup.STAIRCASE_PROMPT_TOKENS
    }
    assert {r.max_tokens for r in prefill_only.steps[0].requests} == {1}
    assert {r.lone_leg_bootstrap for r in prefill_only.steps[0].requests} == {"2.2.2.2"}
    assert [r.data_parallel_rank for r in prefill_only.steps[0].requests] == (
        list(range(ranks)) if ranks > 1 else [None]
    )
    assert "0 decode staircases, 1 prefill shapes" in prefill_only.describe()
    assert "this engine runs prefill alone" in prefill_only.describe()
    assert "runs prefill alone" not in both.describe()
    # A single engine and the decode side keep the whole plan: the flag alone
    # shrinks it, never the stand-in bootstrap.
    assert len(plan_warmup(dataclasses.replace(SMALL, prefill_only=True), level).steps) == 1
    assert plan_warmup(SMALL, level).steps[0].kind == "decode"


@pytest.mark.parametrize("level", ["fast", "full"])
@pytest.mark.parametrize("ranks", [1, 2])
def test_an_engine_that_runs_prefill_alone_runs_the_prefill_ladder_when_enabled(level, ranks):
    # Enabling ``prefill_only_step`` runs the full prefill ladder, multi-sequence
    # prefill batch(es), optional logprob step, and second pass on every rank
    # while still skipping the decode staircase.
    lone = dataclasses.replace(
        SMALL,
        max_num_seqs=16,
        max_num_batched_tokens=512,
        max_model_len=1024,
        lone_leg_bootstrap="2.2.2.2",
        data_parallel_size=ranks,
    )
    opted_in = plan_warmup(
        dataclasses.replace(
            lone,
            prefill_only=True,
            prefill_only_step=True,
            prefill_batch_warmup=True,
            logprob_warmup=True,
        ),
        level,
    )
    assert not any(s.kind == "decode" for s in opted_in.steps)
    prefill_steps = [s for s in opted_in.steps if s.kind == "prefill"]
    again_steps = [s for s in opted_in.steps if s.kind == "again"]
    assert again_steps and [s.requests[0].prompt_tokens for s in again_steps] == hybrid_buckets(512)
    single_lengths = [
        s.requests[0].prompt_tokens
        for s in prefill_steps
        if len(s.requests) == ranks and not s.requests[0].return_logprob
    ]
    assert 65 in single_lengths and 512 in single_lengths
    if level == "full":
        assert 384 in single_lengths  # 128-token class between 256 and 512
    else:
        assert 384 not in single_lengths
    batch_steps = [s for s in prefill_steps if len(s.requests) > ranks]
    assert [s.name for s in batch_steps] == [
        "prefill batch 4x64 tokens",
        "prefill batch 4x65 tokens",
    ]
    for step in batch_steps:
        assert len(step.requests) == 4 * ranks
        expected_ranks = [r for r in range(ranks) for _ in range(4)] if ranks > 1 else [None] * 4
        assert [r.data_parallel_rank for r in step.requests] == expected_ranks
    logprob_steps = [s for s in prefill_steps if any(r.return_logprob for r in s.requests)]
    assert [s.name for s in logprob_steps] == ["prefill 8 tokens (logprob)"]
    assert len(logprob_steps[0].requests) == ranks
    assert all(r.return_logprob for r in logprob_steps[0].requests)
    for step in opted_in.steps:
        assert {r.max_tokens for r in step.requests} == {1}
        assert {r.lone_leg_bootstrap for r in step.requests} == {"2.2.2.2"}
    assert "0 decode staircases," in opted_in.describe()
    assert "this engine runs prefill alone" in opted_in.describe()


@pytest.mark.parametrize("level", ["fast", "full"])
@pytest.mark.parametrize("ranks", [1, 2])
def test_an_engine_that_runs_prefill_alone_keeps_the_media_step(level, ranks):
    # A prefill side whose engine module asks for the media step (a language
    # side whose frontend dispatches to the encoders) keeps it: the media
    # path's first use is its own, no text request reaches it, and the step
    # is one more request per rank, nothing like the ladder.
    lone = dataclasses.replace(
        SMALL, lone_leg_bootstrap="2.2.2.2", data_parallel_size=ranks, prefill_only=True
    )
    plan = plan_warmup(dataclasses.replace(lone, media_leg=True), level)
    assert [s.kind for s in plan.steps] == ["prefill", "media"]
    assert [s.name for s in plan.steps] == [
        "prefill 8 tokens",
        "one media item through the engine's media path",
    ]
    text, media = plan.steps
    assert [len(text.requests), len(media.requests)] == [ranks, ranks]
    assert not any(r.media for r in text.requests) and all(r.media for r in media.requests)
    assert {r.prompt_tokens for r in text.requests} == {warmup.STAIRCASE_PROMPT_TOKENS}
    assert {r.prompt_tokens for r in media.requests} == {warmup.STAIRCASE_PROMPT_TOKENS}
    assert {r.max_tokens for r in media.requests} == {1}
    assert {r.lone_leg_bootstrap for r in media.requests} == {"2.2.2.2"}
    assert [r.data_parallel_rank for r in media.requests] == (
        list(range(ranks)) if ranks > 1 else [None]
    )
    assert "one media item" in plan.describe()
    assert "this engine runs prefill alone" in plan.describe()
    # Enabling the prefill ladder places the ladder and second pass before the media step.
    with_step = plan_warmup(
        dataclasses.replace(lone, prefill_only_step=True, media_leg=True), level
    )
    assert not any(s.kind == "decode" for s in with_step.steps)
    assert all(len(step.requests) == ranks for step in with_step.steps)
    assert with_step.steps[-1].kind == "media" and with_step.steps[-1].name == media.name
    assert any(s.name == "prefill 64 tokens" for s in with_step.steps)
    assert any(s.kind == "again" for s in with_step.steps)
    # The media step is the same step a whole plan ends its shapes with.
    whole = plan_warmup(dataclasses.replace(SMALL, media_leg=True), level)
    assert [s.name for s in whole.steps if s.kind == "media"] == [media.name]
    assert not any(s.kind == "media" for s in plan_warmup(lone, level).steps)


@pytest.mark.parametrize(
    "step,context,reserve,limit",
    [
        (4096, 4096, 6, 4089),
        (16384, 8192, 6, 8185),
        (8, 256, 0, 8),
        (4, 256, 0, 4),
        (64, 12, 6, 5),
        (1, 256, 0, 1),
    ],
)
def test_prefill_shapes_fit_the_step_and_context_reserve(step, context, reserve, limit):
    """Even a short batch must fit the remaining token budget."""
    inputs = dataclasses.replace(
        SMALL,
        max_num_seqs=4,
        max_num_batched_tokens=step,
        max_model_len=context,
        context_reserve_tokens=reserve,
        prefill_only=True,
    )
    minimal = plan_warmup(inputs)
    assert [s.prompt_tokens for s in minimal.steps] == [min(8, limit)]
    ladder = plan_warmup(
        dataclasses.replace(
            inputs, prefill_only_step=True, prefill_batch_warmup=True, logprob_warmup=True
        )
    )
    assert max(r.prompt_tokens for s in ladder.steps for r in s.requests) == limit
    assert all(s.prompt_tokens <= limit for s in ladder.steps)


def test_prefill_batch_shapes_cover_aligned_unaligned_and_clamp_to_window_and_limit():
    """Multi-sequence prefill batches target 4x64 and 4x65 and clamp cleanly."""
    # prefill_only_step alone must not add multi-sequence batches on non-prefill_only plans.
    non_prefill = plan_warmup(dataclasses.replace(SMALL, prefill_only_step=True), "fast")
    assert not any(s.name.startswith("prefill batch ") for s in non_prefill.steps)
    assert warmup._prefill_batch_shapes(window=128, limit=8192) == ((4, 64), (4, 65))
    assert warmup._prefill_batch_shapes(window=2, limit=8192) == ((2, 64), (2, 65))
    assert warmup._prefill_batch_shapes(window=128, limit=160) == ((2, 64), (2, 65))
    assert warmup._prefill_batch_shapes(window=128, limit=129) == ((2, 64),)
    assert warmup._prefill_batch_shapes(window=4, limit=64) == ((4, 8),)
    assert warmup._prefill_batch_shapes(window=4, limit=5) == ((2, 2),)
    assert warmup._prefill_batch_shapes(window=4, limit=2) == ((2, 1),)
    assert warmup._prefill_batch_shapes(window=1, limit=8192) == ()
    assert warmup._prefill_batch_shapes(window=4, limit=1) == ()


def test_prefill_step_accepts_auto_and_boolean_aliases():
    for auto_text in (None, "", "auto", "  AUTO "):
        assert sglang_warmup.parse_prefill_step(auto_text) == "auto"
    for off_text in ("off", "0", "false", "no", "none", "  OFF "):
        assert sglang_warmup.parse_prefill_step(off_text) == "off"
    for on_text in ("on", "1", "true", "yes", "  ON "):
        assert sglang_warmup.parse_prefill_step(on_text) == "on"
    for bad_text in ("4096", "step", "maybe"):
        with pytest.raises(ValueError) as caught:
            sglang_warmup.parse_prefill_step(bad_text)
        assert sglang_warmup.PREFILL_STEP_ENV in str(caught.value) and repr(bad_text) in str(
            caught.value
        )


def test_standin_probe_requires_a_confirmed_empty_final_chunk(monkeypatch):
    from smg_grpc_servicer.sglang import compat

    module = "sglang.srt.disaggregation.fake.conn"
    monkeypatch.setitem(sys.modules, module, None)
    assert not compat.standin_kv_freed()

    class CustomSender:
        def __new__(cls, required_arg):
            return super().__new__(cls)

        def should_send_kv_chunk(self, num_pages, last_chunk):
            return True

    class OlderSender:
        def should_send_kv_chunk(self, num_pages):
            return num_pages > 0

    class BaseSender:
        def should_send_kv_chunk(self, num_pages, last_chunk):
            return num_pages > 0

    class EmptyFinalChunkSender:
        def should_send_kv_chunk(self, num_pages, last_chunk):
            return num_pages > 0 or last_chunk

    for sender in (object, CustomSender, OlderSender, BaseSender, EmptyFinalChunkSender):
        monkeypatch.setitem(sys.modules, module, SimpleNamespace(FakeKVSender=sender))
        assert compat.standin_kv_freed() is (sender is EmptyFinalChunkSender), sender


def test_unexpected_standin_probe_failure_logs_the_cause_and_keeps_the_small_plan(
    monkeypatch, caplog
):
    """An installed sender can fail even when the method signature matches."""
    from smg_grpc_servicer.sglang import compat

    class BrokenSender:
        def should_send_kv_chunk(self, num_pages, last_chunk):
            raise RuntimeError("sender unavailable")

    monkeypatch.setitem(
        sys.modules,
        "sglang.srt.disaggregation.fake.conn",
        SimpleNamespace(FakeKVSender=BrokenSender),
    )
    assert not compat.standin_kv_freed()
    assert "RuntimeError: sender unavailable" in caplog.text


def test_standin_probe_detects_unconditional_send_kv_without_predicate(monkeypatch, caplog):
    """Without should_send_kv_chunk, standin_kv_freed falls back to the send_kv mixin check."""
    import importlib

    from smg_grpc_servicer.sglang import compat

    fake_mod = "sglang.srt.disaggregation.fake.conn"
    prefill_mod = "sglang.srt.disaggregation.prefill"

    class UnconditionalFakeSender:
        def send(self, kv_indices, state_indices=None, num_kv_tokens=None):
            return None

        def poll(self):
            return None

    class SendOnlySender:
        def send(self, kv_indices, state_indices=None, num_kv_tokens=None):
            return None

    class PollOnlySender:
        def poll(self):
            return None

    class RejectingPredicateSender(UnconditionalFakeSender):
        def should_send_kv_chunk(self, num_pages, last_chunk):
            return num_pages > 0

    class LegacyMixin:
        def send_kv_chunk(self, req, last_chunk=False, end_idx=None):
            return None

    class AmbiguousMixin(LegacyMixin):
        def send_kv(self, req, end_idx=None):
            return None

    class NonCallableMixin:
        send_kv = True

    class ModernMixin:
        def send_kv(self, req, end_idx=None):
            return None

    caplog.set_level(logging.DEBUG, logger="smg_grpc_servicer.sglang.compat")
    monkeypatch.setitem(
        sys.modules, fake_mod, SimpleNamespace(FakeKVSender=UnconditionalFakeSender)
    )
    monkeypatch.setitem(sys.modules, prefill_mod, None)
    caplog.clear()
    assert not compat.standin_kv_freed()
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]

    for mixin in (LegacyMixin, AmbiguousMixin, NonCallableMixin, ModernMixin):
        monkeypatch.setitem(
            sys.modules, prefill_mod, SimpleNamespace(SchedulerDisaggregationPrefillMixin=mixin)
        )
        assert compat.standin_kv_freed() is (mixin is ModernMixin), mixin

    monkeypatch.setitem(
        sys.modules, prefill_mod, SimpleNamespace(SchedulerDisaggregationPrefillMixin=ModernMixin)
    )
    for sender in (object, SendOnlySender, PollOnlySender, RejectingPredicateSender):
        monkeypatch.setitem(sys.modules, fake_mod, SimpleNamespace(FakeKVSender=sender))
        assert not compat.standin_kv_freed(), sender

    # Transitive missing deps and import-time TypeError warn with traceback instead of DEBUG.
    monkeypatch.setitem(
        sys.modules, fake_mod, SimpleNamespace(FakeKVSender=UnconditionalFakeSender)
    )
    real_import = importlib.import_module
    for exc in (
        ModuleNotFoundError("No module named 'broken_dep'", name="broken_dep"),
        TypeError("prefill init type error"),
    ):

        def _failing_import(name, package=None, *, _exc=exc):
            if name == prefill_mod:
                raise _exc
            return real_import(name, package)

        monkeypatch.setattr(importlib, "import_module", _failing_import)
        caplog.clear()
        assert not compat.standin_kv_freed()
        warnings = [r for r in caplog.records if r.levelno >= logging.WARNING]
        assert len(warnings) == 1 and warnings[0].exc_info is not None
        assert str(exc) in caplog.text


def test_standin_probe_matches_installed_sglang_release():
    """Verify standin_kv_freed against a real installed SGLang release."""
    pytest.importorskip("sglang")
    from importlib.metadata import version

    from packaging.version import Version
    from smg_grpc_servicer.sglang import compat

    release = Version(version("sglang")).release
    assert compat.standin_kv_freed() is (release >= (0, 5, 21))


def test_sglang_101_scheduler_send_kv_passes_empty_final_chunk_to_fake_sender():
    """Verify SGLang >= 1.0.1 scheduler send_kv sends an empty final chunk accepted by FakeKVSender."""
    pytest.importorskip("sglang")
    from importlib.metadata import version

    from packaging.version import Version

    installed = version("sglang")
    if Version(installed).release < (1, 0, 1):
        pytest.skip(f"requires sglang >= 1.0.1 (installed: {installed})")

    import torch
    from sglang.srt.disaggregation.base.conn import KVPoll
    from sglang.srt.disaggregation.fake.conn import FakeKVSender
    from sglang.srt.disaggregation.prefill import SchedulerDisaggregationPrefillMixin
    from sglang.srt.disaggregation.utils import DisaggregationMode, TransferBackend

    class RecordingFakeSender(FakeKVSender):
        def __init__(self):
            super().__init__(mgr=None, bootstrap_addr="2.2.2.2:0", bootstrap_room=0)
            self.init(0, 0)
            self.sent_lengths: list[int] = []

        def send(self, kv_indices, *args, **kwargs):
            self.sent_lengths.append(len(kv_indices))
            return super().send(kv_indices, *args, **kwargs)

    sender = RecordingFakeSender()
    req = SimpleNamespace(
        rid="warmup-0",
        bootstrap_host="2.2.2.2",
        origin_input_ids=[1, 2, 3, 4],
        extend_end=4,
        start_send_idx=4,
        disagg_decode_prefix_len=4,
        disagg_kv_sender=sender,
        kv=SimpleNamespace(req_pool_idx=0),
        kv_state_pool_idx=None,
        is_retracted=False,
        grammar=None,
        output_ids=[],
        sampling_params=SimpleNamespace(max_new_tokens=1),
    )
    scheduler = SimpleNamespace(
        token_to_kv_pool_allocator=SimpleNamespace(
            page_size=1,
            translate_kv_indices_for_transfer=lambda indices: indices,
            storage=None,
        ),
        req_to_token_pool=SimpleNamespace(req_to_token=torch.zeros((1, 8), dtype=torch.int32)),
        enable_staging=False,
        disaggregation_mode=DisaggregationMode.PREFILL,
        transfer_backend=TransferBackend.FAKE,
        disagg_metadata_buffers=SimpleNamespace(
            set_buf=lambda *a, **kw: None,
            set_kv_checksum=lambda *a, **kw: None,
        ),
        disagg_prefill_bootstrap_queue=SimpleNamespace(
            kv_manager=SimpleNamespace(kv_args=SimpleNamespace(state_types=(), state_sub_pools=())),
            kv_checksum_signature=0,
        ),
        kv_checksum_computer=None,
        tree_cache=None,
        _forget_early_sent_last_chunk=lambda r: False,
    )
    scheduler._send_kv = SchedulerDisaggregationPrefillMixin._send_kv.__get__(scheduler)
    SchedulerDisaggregationPrefillMixin.send_kv(scheduler, req)
    assert sender.sent_lengths == [0]
    assert sender.poll() == KVPoll.Success


def test_auto_checks_empty_final_chunk_support(monkeypatch, caplog):
    from smg_grpc_servicer.sglang import compat

    monkeypatch.setattr(sglang_warmup, "standin_kv_freed", lambda: True)
    monkeypatch.setattr(compat, "get_disaggregation_types", lambda: (object, "2.2.2.2"))
    args = SimpleNamespace(
        disaggregation_mode="prefill",
        chunked_prefill_size=4096,
        context_length=32768,
        dp_size=2,
    )
    facts = {"is_generation": True, "max_context_length": 32768, "vocab_size": 151936}

    caplog.set_level(logging.INFO, logger="smg_grpc_servicer.sglang.warmup")
    caplog.clear()
    auto_on_inputs = sglang_warmup.warmup_inputs(args, facts)
    assert auto_on_inputs.prefill_only is True and auto_on_inputs.prefill_only_step is True
    assert (
        "full prefill ladder enabled" in caplog.text
        and "accepts an empty final KV chunk" in caplog.text
    )
    auto_plan = plan_warmup(auto_on_inputs, "fast")
    assert not any(s.kind == "decode" for s in auto_plan.steps)
    assert any(s.name == "prefill 65 tokens" for s in auto_plan.steps)
    assert any(s.name == "prefill 4096 tokens" for s in auto_plan.steps)
    assert any(s.name == "prefill batch 4x64 tokens" for s in auto_plan.steps)
    assert any(s.name == "prefill batch 4x65 tokens" for s in auto_plan.steps)
    assert any(s.name == "prefill 8 tokens (logprob)" for s in auto_plan.steps)
    for step in auto_plan.steps:
        assert {r.lone_leg_bootstrap for r in step.requests} == {"2.2.2.2"}
        assert set(r.data_parallel_rank for r in step.requests) == {0, 1}

    caplog.clear()
    forced_off = plan_warmup(sglang_warmup.warmup_inputs(args, facts, prefill_step="off"), "fast")
    assert [s.name for s in forced_off.steps] == ["prefill 8 tokens"]
    assert "minimal single-request stand-in" in caplog.text and "=off" in caplog.text

    # On older/absent SGLang, ``auto`` stays minimal while explicit ``on`` forces the ladder.
    monkeypatch.setattr(sglang_warmup, "standin_kv_freed", lambda: False)
    caplog.clear()
    auto_off = plan_warmup(sglang_warmup.warmup_inputs(args, facts), "fast")
    assert [s.name for s in auto_off.steps] == ["prefill 8 tokens"]
    assert "empty final KV chunk support unconfirmed" in caplog.text
    forced_on = plan_warmup(sglang_warmup.warmup_inputs(args, facts, prefill_step="on"), "fast")
    assert any(s.name == "prefill 4096 tokens" for s in forced_on.steps)
    assert any(s.name == "prefill batch 4x65 tokens" for s in forced_on.steps)

    # Boolean compatibility (prefill_step=True / False) still works for direct callers.
    assert sglang_warmup.warmup_inputs(args, facts, prefill_step=True).prefill_only_step is True
    assert sglang_warmup.warmup_inputs(args, facts, prefill_step=False).prefill_only_step is False

    # On decode or single roles, prefill_step leaves prefill_only_step False.
    for role in ("decode", "null"):
        other = sglang_warmup.warmup_inputs(
            SimpleNamespace(disaggregation_mode=role, chunked_prefill_size=4096),
            facts,
            prefill_step="on",
        )
        assert other.prefill_only is False and other.prefill_only_step is False


def test_repetition_penalty_warmup_parses_defaults_and_plans_steps(monkeypatch):
    """Non-neutral default repetition_penalty adds B=1 and B=2 penalty warmup steps."""
    from smg_grpc_servicer.sglang import compat

    monkeypatch.setattr(sglang_warmup, "standin_kv_freed", lambda: True)
    monkeypatch.setattr(compat, "get_disaggregation_types", lambda: (object, "2.2.2.2"))
    base_facts = {"is_generation": True, "max_context_length": 8192, "vocab_size": 151936}
    plain_args = SimpleNamespace(
        max_running_requests=64, chunked_prefill_size=8192, context_length=8192
    )

    for raw in (
        None,
        "",
        "   ",
        "not-json",
        "[1.05]",
        "{}",
        '{"repetition_penalty": null}',
        '{"repetition_penalty": true}',
        '{"repetition_penalty": false}',
        '{"repetition_penalty": "1.05"}',
        '{"repetition_penalty": 1.0}',
        '{"repetition_penalty": 0.0}',
        '{"repetition_penalty": -1.0}',
        '{"repetition_penalty": 2.5}',
        f'{{"repetition_penalty": {10**400}}}',
    ):
        facts = {**base_facts, "default_sampling_params_json": raw}
        inputs = sglang_warmup.warmup_inputs(plain_args, facts)
        assert inputs.repetition_penalty is None, raw
        assert len(plan_warmup(inputs).steps) == 112

    for bad in (True, False, float("nan"), float("inf"), 0.0, -0.5, 1.0, 2.01, 10**400, "1.05"):
        assert warmup.normalize_repetition_penalty(bad) is None, bad
    assert warmup.normalize_repetition_penalty(0.95) == 0.95
    assert warmup.normalize_repetition_penalty(2) == 2.0

    # Regular/decode engine: adds B=1 and B=2 steps right after the decode staircase.
    penalized_facts = {
        **base_facts,
        "default_sampling_params_json": '{"repetition_penalty":1.05,"temperature":1e-6}',
    }
    regular_inputs = sglang_warmup.warmup_inputs(plain_args, penalized_facts)
    assert regular_inputs.repetition_penalty == 1.05
    regular_plan = plan_warmup(regular_inputs)
    assert len(regular_plan.steps) == 114
    assert [s.name for s in regular_plan.steps[1:3]] == [
        "prefill 8 tokens (repetition penalty)",
        "prefill batch 2x8 tokens (repetition penalty)",
    ]
    pen_steps = [
        s for s in regular_plan.steps if any(r.repetition_penalty != 1.0 for r in s.requests)
    ]
    assert [s.name for s in pen_steps] == [
        "prefill 8 tokens (repetition penalty)",
        "prefill batch 2x8 tokens (repetition penalty)",
    ]
    assert [len(s.requests) for s in pen_steps] == [1, 2]
    assert all(
        r.max_tokens == 2 and r.repetition_penalty == 1.05 for s in pen_steps for r in s.requests
    )

    # Tight context (context - reserve < small + 2) clamps max_tokens back to 1.
    tight = plan_warmup(
        dataclasses.replace(
            SMALL,
            max_num_seqs=4,
            max_num_batched_tokens=16,
            max_model_len=15,
            context_reserve_tokens=6,
            prefill_batch_warmup=True,
            repetition_penalty=1.05,
        ),
        "fast",
    )
    tight_pen = [s for s in tight.steps if any(r.repetition_penalty != 1.0 for r in s.requests)]
    assert [s.name for s in tight_pen] == [
        "prefill 8 tokens (repetition penalty)",
        "prefill batch 2x4 tokens (repetition penalty)",
    ]
    assert [r.max_tokens for r in tight_pen[0].requests] == [1]
    assert [r.max_tokens for r in tight_pen[1].requests] == [2, 2]

    # Narrow window=1 skips the B=2 step cleanly.
    narrow_win = plan_warmup(
        dataclasses.replace(
            SMALL, max_num_seqs=1, prefill_batch_warmup=True, repetition_penalty=1.05
        ),
        "fast",
    )
    assert [
        s.name for s in narrow_win.steps if any(r.repetition_penalty != 1.0 for r in s.requests)
    ] == ["prefill 8 tokens (repetition penalty)"]

    # Prefill-only full ladder: B=1 and B=2 steps use max_tokens=1 on every rank.
    prefill_args = SimpleNamespace(
        disaggregation_mode="prefill",
        max_running_requests=64,
        chunked_prefill_size=4096,
        context_length=8192,
        dp_size=2,
    )
    prefill_full = plan_warmup(sglang_warmup.warmup_inputs(prefill_args, penalized_facts), "fast")
    prefill_pen = [
        s for s in prefill_full.steps if any(r.repetition_penalty != 1.0 for r in s.requests)
    ]
    assert [s.name for s in prefill_pen] == [
        "prefill 8 tokens (repetition penalty)",
        "prefill batch 2x8 tokens (repetition penalty)",
    ]
    assert [len(s.requests) for s in prefill_pen] == [2, 4]
    assert all(
        r.max_tokens == 1 and r.repetition_penalty == 1.05 for s in prefill_pen for r in s.requests
    )

    # Minimal prefill-only stand-in reuses the single request per rank (0 extra stand-in KV).
    prefill_min = plan_warmup(
        sglang_warmup.warmup_inputs(prefill_args, penalized_facts, prefill_step="off"),
        "fast",
    )
    assert [s.name for s in prefill_min.steps] == ["prefill 8 tokens (repetition penalty)"]
    assert len(prefill_min.steps[0].requests) == 2
    assert all(
        r.max_tokens == 1 and r.repetition_penalty == 1.05 for r in prefill_min.steps[0].requests
    )


def test_repetition_penalty_wire_roundtrip_preserves_non_neutral_float32_boundaries():
    """Verify extreme non-neutral penalties remain non-neutral after float32 protobuf round-trip."""
    from smg_grpc_proto import sglang_scheduler_pb2

    wire = sglang_warmup.GrpcWire.__new__(sglang_warmup.GrpcWire)
    wire._media = None
    sent_payloads: list[bytes] = []

    def _capture_generate(message, timeout=None):
        sent_payloads.append(message.SerializeToString())
        return iter(
            [
                sglang_scheduler_pb2.GenerateResponse(
                    complete=sglang_scheduler_pb2.GenerateComplete()
                )
            ]
        )

    wire._stub = SimpleNamespace(Generate=_capture_generate)

    for raw, expect_non_neutral in (
        (1.0, False),
        (1.05, True),
        (1.00000001, True),
        (0.99999999, True),
        (1e-300, True),
    ):
        sent_payloads.clear()
        req = warmup.WarmupRequest(
            request_id=f"pen-{raw}",
            prompt_tokens=4,
            max_tokens=1,
            seed=0,
            vocab_size=32000,
            repetition_penalty=raw,
        )
        wire.generate(req, timeout=5.0)
        decoded = sglang_scheduler_pb2.GenerateRequest()
        decoded.ParseFromString(sent_payloads[0])
        pen = decoded.sampling_params.repetition_penalty
        if expect_non_neutral:
            assert 0.0 < pen <= 2.0 and pen != 1.0, (raw, pen)
        else:
            assert pen == 1.0, (raw, pen)


def test_repetition_penalty_warmup_triggers_installed_sglang_penalty_path():
    """Verify the warmed repetition_penalty activates SGLang's scaling-penalty path."""
    pytest.importorskip("sglang")
    from sglang.srt.sampling.sampling_params import SamplingParams as SGLSamplingParams

    penalized = SGLSamplingParams(
        temperature=0.0, top_p=1.0, top_k=1, repetition_penalty=1.05, max_new_tokens=1
    )
    neutral = SGLSamplingParams(
        temperature=0.0, top_p=1.0, top_k=1, repetition_penalty=1.0, max_new_tokens=1
    )
    try:
        from sglang.srt.sampling.penalties import uses_penalty
    except ImportError:
        from sglang.srt.sampling.penaltylib.repetition_penalty import BatchedRepetitionPenalizer

        def _is_active(params) -> bool:
            fake = SimpleNamespace(
                orchestrator=SimpleNamespace(reqs=lambda: [SimpleNamespace(sampling_params=params)])
            )
            return bool(BatchedRepetitionPenalizer._is_required(fake))

        assert _is_active(penalized) is True
        assert _is_active(neutral) is False
    else:
        assert uses_penalty(penalized) is True
        assert uses_penalty(neutral) is False


@pytest.mark.parametrize(
    "chunk, width, expected", [(8192, 1, 8192), (4096, 2, 4096), (-1, 1, 16384)]
)
def test_sglang_uses_resolved_chunk_and_context_but_splits_the_raw_window(
    monkeypatch, chunk, width, expected
):
    """The engine has already divided the chunk size by the attention DP width."""
    resolved = SimpleNamespace(
        chunked_prefill_size=chunk,
        attn_dp_size=width,
        max_prefill_tokens=16384,
        context_length=16384,
        max_running_requests=256,
    )
    monkeypatch.setattr(sglang_warmup, "resolved_server_args", lambda _: resolved)
    args = SimpleNamespace(max_running_requests=128, chunked_prefill_size=None)
    inputs = sglang_warmup.warmup_inputs(args, {"max_context_length": 32768})
    assert inputs.max_num_batched_tokens == expected
    assert inputs.max_model_len == 16384
    assert inputs.max_num_seqs == 128 // width
    assert inputs.data_parallel_size == width


def test_the_sglang_inputs_come_from_the_server_arguments_and_the_facts(monkeypatch, caplog):
    """Warmup preserves resolved server limits and the engine bootstrap sentinel."""
    args = SimpleNamespace(max_running_requests=64, chunked_prefill_size=8192, context_length=None)
    facts = {"is_generation": True, "max_context_length": 32768, "vocab_size": 151936}
    inputs = sglang_warmup.warmup_inputs(args, facts)
    assert (
        inputs.max_num_seqs,
        inputs.max_num_batched_tokens,
        inputs.max_model_len,
        inputs.vocab_size,
    ) == (64, 8192, 32768, 151936)
    # Chunking off: the prefill budget is the step; none: the engine's default.
    assert (
        sglang_warmup.warmup_inputs(
            SimpleNamespace(chunked_prefill_size=-1, max_prefill_tokens=4096), facts
        ).max_num_batched_tokens
        == 4096
    )
    assert (
        sglang_warmup.warmup_inputs(SimpleNamespace(), facts).max_num_batched_tokens
        == sglang_warmup.DEFAULT_STEP_TOKENS
    )
    assert sglang_warmup.warmup_inputs(SimpleNamespace(), facts).max_num_seqs == 0
    assert sglang_warmup.warmup_inputs(args, {**facts, "is_generation": False}) is None
    # A prefill or decode side plans as a single engine does, its requests
    # bound for nobody: the engine's own stand-in bootstrap host rides along.
    from smg_grpc_servicer.sglang import compat

    monkeypatch.setattr(compat, "get_disaggregation_types", lambda: (object, "2.2.2.2"))
    for role in ("prefill", "decode"):
        side = sglang_warmup.warmup_inputs(SimpleNamespace(disaggregation_mode=role), facts)
        assert side.lone_leg_bootstrap == "2.2.2.2"
        assert side.max_num_batched_tokens == sglang_warmup.DEFAULT_STEP_TOKENS
        # The prefill side runs prefill alone (its decode steps are its
        # peer's): no decode staircase there; the decode side keeps it.
        assert side.prefill_only is (role == "prefill")
        # A side of two ranks plans both, each request pinned to its rank.
        two = sglang_warmup.warmup_inputs(
            SimpleNamespace(disaggregation_mode=role, dp_size=2), facts
        )
        assert (two.data_parallel_size, two.lone_leg_bootstrap) == (2, "2.2.2.2")
        assert two.prefill_only is (role == "prefill")
    single = sglang_warmup.warmup_inputs(SimpleNamespace(), facts)
    assert single.lone_leg_bootstrap is None and single.prefill_only is False
    # An aggregated engine of two ranks plans both on the wire that pins; on
    # the Python servicer's wire, which forwards no pin, the plan is one
    # rank's and a WARNING says the other rank pays the first-time cost.
    caplog.clear()
    caplog.set_level(logging.WARNING, logger="smg_grpc_servicer.sglang.warmup")
    assert sglang_warmup.warmup_inputs(SimpleNamespace(dp_size=2), facts).data_parallel_size == 2
    assert not caplog.records
    one = sglang_warmup.warmup_inputs(SimpleNamespace(dp_size=2), facts, pins_ranks=False)
    assert one.data_parallel_size == 1
    assert [r.levelno for r in caplog.records] == [logging.WARNING]
    assert "2 scheduler ranks and this servicer's warm-up requests carry no" in caplog.text
    # The language side of an encode-disaggregated deployment plans as a
    # plain worker (its warm-up requests carry no media, so the encoders see
    # nothing of them); the encoder-only role is the engine's own server.
    assert sglang_warmup.warmup_inputs(
        SimpleNamespace(language_only=True, max_running_requests=64, chunked_prefill_size=8192),
        facts,
    ) == sglang_warmup.warmup_inputs(args, facts)
    assert sglang_warmup.warmup_inputs(SimpleNamespace(encoder_only=True), facts) is None


def test_the_tokenspeed_inputs_come_from_the_server_arguments_and_the_facts():
    args = SimpleNamespace(
        max_num_seqs=32, chunked_prefill_size=None, max_prefill_tokens=8192, max_model_len=16384
    )
    facts = {"max_context_length": 32768, "vocab_size": 128256}
    inputs = tokenspeed_warmup.warmup_inputs(args, facts)
    assert (
        inputs.max_num_seqs,
        inputs.max_num_batched_tokens,
        inputs.max_model_len,
        inputs.vocab_size,
    ) == (32, 8192, 16384, 128256)
    assert tokenspeed_warmup.warmup_inputs(SimpleNamespace(), facts).max_model_len == 32768
    assert (
        tokenspeed_warmup.warmup_inputs(SimpleNamespace(), facts).max_num_batched_tokens
        == tokenspeed_warmup.DEFAULT_STEP_TOKENS
    )
    assert (
        tokenspeed_warmup.warmup_inputs(SimpleNamespace(disaggregation_mode="decode"), facts)
        is None
    )


def test_the_sglang_inputs_cover_every_rank_and_the_tokenspeed_ones_say_when_they_do_not(
    caplog,
):
    caplog.set_level(logging.WARNING, logger="smg_grpc_servicer")
    facts = {"is_generation": True, "max_context_length": 32768, "vocab_size": 151936}
    sglang = sglang_warmup.warmup_inputs(SimpleNamespace(dp_size=4, max_running_requests=64), facts)
    tokenspeed = tokenspeed_warmup.warmup_inputs(
        SimpleNamespace(mapping=SimpleNamespace(attn=SimpleNamespace(dp_size=2))), facts
    )
    # SGLang's wire pins a rank: every rank's plan, nothing to warn about.
    # The newer releases' attention-DP width counts too (dp_size=1 beside it).
    assert sglang.data_parallel_size == 4
    assert (
        sglang_warmup.warmup_inputs(
            SimpleNamespace(dp_size=1, attn_dp_size=2), facts
        ).data_parallel_size
        == 2
    )
    # One rank's plan on TokenSpeed: the servicer routes its requests by load.
    assert tokenspeed.data_parallel_size == 1
    spread = [r.getMessage() for r in caplog.records if "reaches one rank" in r.getMessage()]
    assert [line.split(" scheduler ranks")[0] for line in spread] == ["The engine runs 2"]
    # TokenSpeed's remainders answer a hazard, and reach one rank each too.
    assert "chunk remainders, when the plan runs them (the full level), reach one rank" in spread[0]
    caplog.clear()
    sglang_warmup.warmup_inputs(SimpleNamespace(max_running_requests=64), facts)
    tokenspeed_warmup.warmup_inputs(SimpleNamespace(), facts)
    assert not caplog.records


def test_sglang_warmup_inputs_divides_running_window_by_attention_dp_width():
    """Attention DP splits --max-running-requests across ranks; plain DP keeps the full window."""
    facts = {"is_generation": True, "max_context_length": 32768, "vocab_size": 151936}

    # Pinned-release attention DP: dp_size=8 with enable_dp_attention=True.
    pinned = sglang_warmup.warmup_inputs(
        SimpleNamespace(dp_size=8, enable_dp_attention=True, max_running_requests=128), facts
    )
    assert (pinned.max_num_seqs, pinned.data_parallel_size) == (16, 8)

    # Newer-release rewritten attention DP: attn_dp_size=8 with dp_size=1.
    rewritten = sglang_warmup.warmup_inputs(
        SimpleNamespace(dp_size=1, attn_dp_size=8, max_running_requests=128), facts
    )
    assert (rewritten.max_num_seqs, rewritten.data_parallel_size) == (16, 8)

    # Mixed plain DP + attention DP: window divides by attention_dp_width only.
    mixed = sglang_warmup.warmup_inputs(
        SimpleNamespace(dp_size=2, attn_dp_size=4, max_running_requests=128), facts
    )
    assert (mixed.max_num_seqs, mixed.data_parallel_size) == (32, 8)

    # Plain DP keeps the full configured window on every rank.
    plain_dp = sglang_warmup.warmup_inputs(
        SimpleNamespace(dp_size=4, enable_dp_attention=False, max_running_requests=64), facts
    )
    assert (plain_dp.max_num_seqs, plain_dp.data_parallel_size) == (64, 4)

    # A configured window smaller than attention_dp_width clamps to 1 rather than 0 (DEFAULT_WINDOW).
    tiny = sglang_warmup.warmup_inputs(
        SimpleNamespace(dp_size=1, attn_dp_size=8, max_running_requests=4), facts
    )
    assert tiny.max_num_seqs == 1

    # Unset window remains 0 so the planner falls back to DEFAULT_WINDOW.
    unset = sglang_warmup.warmup_inputs(
        SimpleNamespace(dp_size=1, attn_dp_size=8, max_running_requests=None), facts
    )
    assert unset.max_num_seqs == 0

    # Unpinned plans (pins_ranks=False, Python servicer) collapse to one batch
    # that the engine's DP load balancer spreads across all ranks, so they keep
    # the full configured window instead of dividing it twice.
    unpinned_pinned_args = sglang_warmup.warmup_inputs(
        SimpleNamespace(dp_size=8, enable_dp_attention=True, max_running_requests=128),
        facts,
        pins_ranks=False,
    )
    assert (unpinned_pinned_args.max_num_seqs, unpinned_pinned_args.data_parallel_size) == (128, 1)

    unpinned_rewritten_args = sglang_warmup.warmup_inputs(
        SimpleNamespace(dp_size=1, attn_dp_size=8, max_running_requests=128),
        facts,
        pins_ranks=False,
    )
    assert (unpinned_rewritten_args.max_num_seqs, unpinned_rewritten_args.data_parallel_size) == (
        128,
        1,
    )


def test_the_tokenspeed_inputs_leave_the_engine_its_two_positions_or_its_draft_window():
    facts = {"max_context_length": 8192, "vocab_size": 248320}
    # The engine's scheduler keeps two positions beyond prompt and output
    # (its request length is the context less one, its output clamp one less
    # again); a prompt one below the context, with one output token, is a
    # request it refuses, and the plan no longer ends on it.
    one = tokenspeed_warmup.warmup_inputs(
        SimpleNamespace(max_num_seqs=64, max_model_len=8192), facts
    )
    assert one.context_reserve_tokens == tokenspeed_warmup.SCHEDULER_RESERVE_TOKENS == 2
    prefills = [s.requests[0].prompt_tokens for s in plan_warmup(one).steps if s.kind != "decode"]
    assert max(prefills) == 8189 and 8191 not in prefills and 8190 not in prefills
    # Under speculative decoding the engine keeps its draft window behind the
    # prompt: the wider of the two bounds holds.
    spec = tokenspeed_warmup.warmup_inputs(
        SimpleNamespace(
            max_num_seqs=64,
            max_model_len=8192,
            speculative_algorithm="EAGLE",
            speculative_num_draft_tokens=4,
        ),
        facts,
    )
    assert spec.context_reserve_tokens == 3
    assert max(s.requests[0].prompt_tokens for s in plan_warmup(spec).steps) == 8188
    # A draft window of two or less, or no algorithm, is inside the scheduler's two.
    narrow = SimpleNamespace(speculative_algorithm="EAGLE", speculative_num_draft_tokens=2)
    assert tokenspeed_warmup.warmup_inputs(narrow, facts).context_reserve_tokens == 2
    unset = SimpleNamespace(speculative_algorithm=None, speculative_num_draft_tokens=8)
    assert tokenspeed_warmup.warmup_inputs(unset, facts).context_reserve_tokens == 2


def test_a_one_process_engine_plans_the_ladder_and_a_wider_layout_the_remainders():
    facts = {"is_generation": True, "max_context_length": 8192, "vocab_size": 248320}

    def tokenspeed(world_size):
        mapping = SimpleNamespace(world_size=world_size, attn=SimpleNamespace(dp_size=1))
        return tokenspeed_warmup.warmup_inputs(
            SimpleNamespace(max_num_seqs=64, max_model_len=8192, mapping=mapping), facts
        )

    # One process: no collective to deadlock against, so the length classes
    # alone (109 steps); SGLang adds its two multi-sequence prefill batches
    # (4x64, 4x65) and one logprob prefill step (112 steps).
    one = tokenspeed(1)
    assert one.every_prefill_length is False
    plan = plan_warmup(one)
    assert not any(s.kind == "remainder" for s in plan.steps)
    sglang = plan_warmup(
        sglang_warmup.warmup_inputs(
            SimpleNamespace(
                max_running_requests=64, chunked_prefill_size=8192, context_length=8192
            ),
            facts,
        )
    )
    assert len(plan.steps) == 109 and len(sglang.steps) == 112
    assert plan.prompt_tokens < 400_000  # not the 33 million of every count
    # More than one process, or a layout the arguments do not state: every
    # count up to the step, as before, with the edge bounded.
    for inputs in (tokenspeed(2), tokenspeed(8)):
        assert inputs.every_prefill_length is True
    unknown = tokenspeed_warmup.warmup_inputs(
        SimpleNamespace(max_num_seqs=64, max_model_len=8192), facts
    )
    assert unknown.every_prefill_length is True
    wide = plan_warmup(tokenspeed(2))
    assert len(wide.steps) == 8211
    assert {s.requests[0].prompt_tokens for s in wide.steps if s.kind != "decode"} == set(
        range(1, 8190)
    )
    # The four-process 4,096-token chunk under a long context plans as before.
    chunk = tokenspeed_warmup.warmup_inputs(
        SimpleNamespace(
            max_num_seqs=8,
            chunked_prefill_size=4096,
            max_model_len=1 << 20,
            mapping=SimpleNamespace(world_size=4, attn=SimpleNamespace(dp_size=1)),
        ),
        facts,
    )
    assert len(plan_warmup(chunk).steps) == 4117


def test_the_remainders_knob_reads_auto_on_or_off_and_names_itself_on_anything_else():
    parse = tokenspeed_warmup.parse_remainders
    for text in (None, "", "  ", "auto", "AUTO"):
        assert parse(text) == "auto"
    for text in ("on", "ON", "1", "true", "yes"):
        assert parse(text) == "on"
    for text in ("off", "Off", "0", "false", "no", "none"):
        assert parse(text) == "off"
    with pytest.raises(
        ValueError,
        match=re.escape(
            "SMG_TOKENSPEED_SERVICER_WARMUP_REMAINDERS='sometimes': expected auto, on or off "
            "(the default is auto)"
        ),
    ):
        parse("sometimes")
    # The setting the parser hands back is the planner's whole vocabulary: a
    # value that skipped the parser is refused, not read as off.
    with pytest.raises(ValueError, match="SMG_TOKENSPEED_SERVICER_WARMUP_REMAINDERS"):
        tokenspeed_warmup.chunk_remainders(4, "On")


def test_the_remainders_setting_overrides_the_layout_rule_and_warns_when_it_opens_the_hazard(
    caplog,
):
    facts = {"is_generation": True, "max_context_length": 1 << 20, "vocab_size": 129280}

    def tokenspeed(world_size, remainders):
        mapping = SimpleNamespace(world_size=world_size, attn=SimpleNamespace(dp_size=1))
        return tokenspeed_warmup.warmup_inputs(
            SimpleNamespace(
                max_num_seqs=8, chunked_prefill_size=4096, max_model_len=1 << 20, mapping=mapping
            ),
            facts,
            remainders=remainders,
        )

    def remainders(inputs):
        return sum(1 for s in plan_warmup(inputs).steps if s.kind == "remainder")

    # auto, the default, keeps the layout rule.
    assert remainders(tokenspeed(4, "auto")) == 4042 and remainders(tokenspeed(1, "auto")) == 0
    # on: every count, on one process as on four.
    assert remainders(tokenspeed(1, "on")) == 4042 and remainders(tokenspeed(4, "on")) == 4042
    # off: the rest of the full plan unchanged, step for step, and a WARNING
    # on an engine of more than one process (none on one process).
    caplog.set_level(logging.WARNING, logger="smg_grpc_servicer")
    auto = plan_warmup(tokenspeed(4, "auto"))
    caplog.clear()
    off = plan_warmup(tokenspeed(4, "off"))
    assert [s.name for s in off.steps] == [s.name for s in auto.steps if s.kind != "remainder"]
    assert len(off.steps) == 4117 - 4042
    assert [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING] == [
        "Planned warm-up plans no chunk remainders "
        "(SMG_TOKENSPEED_SERVICER_WARMUP_REMAINDERS=off) on an engine of 4 processes: a prompt "
        "length's first use during serving stays a hazard unless the engine loads those kernels "
        "itself before it reports ready"
    ]
    caplog.clear()
    tokenspeed(1, "off")
    assert not caplog.records
    # An unknown layout keeps the remainders under auto, so off warns there too.
    unknown = SimpleNamespace(max_num_seqs=8, chunked_prefill_size=4096, max_model_len=1 << 20)
    assert tokenspeed_warmup.warmup_inputs(unknown, facts).every_prefill_length is True
    assert (
        tokenspeed_warmup.warmup_inputs(unknown, facts, remainders="on").every_prefill_length
        is True
    )
    caplog.clear()
    assert (
        tokenspeed_warmup.warmup_inputs(unknown, facts, remainders="off").every_prefill_length
        is False
    )
    assert any(
        "on an engine of an unknown number of processes" in r.getMessage() for r in caplog.records
    )


def test_the_sglang_inputs_leave_the_engine_its_six_positions():
    facts = {"is_generation": True, "max_context_length": 8192, "vocab_size": 151936}
    inputs = sglang_warmup.warmup_inputs(
        SimpleNamespace(max_running_requests=64, chunked_prefill_size=8192, context_length=8192),
        facts,
    )
    assert inputs.context_reserve_tokens == sglang_warmup.CONTEXT_RESERVE_TOKENS == 6
    prefills = [
        s.requests[0].prompt_tokens for s in plan_warmup(inputs).steps if s.kind != "decode"
    ]
    # Below the engine's admitted request length (the context less one, less
    # five more), never at or above it.
    assert max(prefills) == 8185 and not {8186, 8191} & set(prefills)


def test_only_the_tokenspeed_inputs_ask_for_every_prefill_length():
    facts = {"is_generation": True, "max_context_length": 32768, "vocab_size": 151936}
    args = SimpleNamespace(max_num_seqs=8, chunked_prefill_size=4096)
    assert tokenspeed_warmup.warmup_inputs(args, facts).every_prefill_length is True
    assert sglang_warmup.warmup_inputs(args, facts).every_prefill_length is False
    config = SimpleNamespace(
        model_config=SimpleNamespace(
            model="m", max_model_len=4096, get_vocab_size=lambda: 32000, runner_type="generate"
        ),
        scheduler_config=SimpleNamespace(max_num_seqs=16, max_num_batched_tokens=2048),
        compilation_config=SimpleNamespace(cudagraph_capture_sizes=[8]),
    )
    assert vllm_warmup.warmup_inputs_from_config(config).every_prefill_length is False
    # The plan the launcher runs for this engine covers every count of its chunk.
    plan = plan_warmup(tokenspeed_warmup.warmup_inputs(args, facts))
    assert {
        s.requests[0].prompt_tokens for s in plan.steps if s.kind in ("prefill", "remainder")
    } == set(range(1, 4097))


# ---------------------------------------------------------------------------
# The lifecycle: readiness held until the pass ran
# ---------------------------------------------------------------------------


class _ServerOf:
    def __init__(self):
        self.engine_ready = False
        self.kv_relay_subscribed = True
        self.last_error = None
        self.running = True
        self.address = "0.0.0.0:50051"
        self.events: list[str] = []

    def set_serving(self, serving: bool) -> None:
        self.events.append(f"serving:{serving}")

    def set_ready(self, ready: bool) -> None:
        self.events.append(f"ready:{ready}")

    def stop(self, timeout: float) -> None:
        self.events.append("stop")


class _EngineOf:
    def __init__(self):
        self.code = None
        self.events: list[str] = []

    def poll(self):
        return self.code

    def terminate(self):
        self.events.append("terminate")
        self.code = 0

    def kill(self):
        self.events.append("kill")
        self.code = -9

    def wait(self, timeout=None):
        return self.code

    def kill_descendants(self):
        return 0


def _supervised(
    warmup_fn,
    *,
    ready_after: float = 0.03,
    stop_after: float = 0.25,
    relay_joins_after: float | None = None,
    server: _ServerOf | None = None,
):
    """``supervise`` over a fake server and engine: the engine connects
    ``ready_after`` seconds in; with ``relay_joins_after`` the server's
    KV-event relay reports its subscription only that long after the
    connect (``None``: it is subscribed from the start, or the server says
    nothing about it)."""
    server, engine = server or _ServerOf(), _EngineOf()
    stop_event_holder = {}

    async def run():
        stop_event = asyncio.Event()
        stop_event_holder["event"] = stop_event
        task = asyncio.create_task(
            rust_lifecycle.supervise(
                server,
                engine,
                drain_secs=0.0,
                stop_timeout=0.1,
                stop_event=stop_event,
                poll_secs=0.005,
                warmup=warmup_fn,
            )
        )
        await asyncio.sleep(ready_after)
        server.engine_ready = True
        if relay_joins_after is not None:
            await asyncio.sleep(relay_joins_after)
            server.kv_relay_subscribed = True
        await asyncio.sleep(stop_after)
        stop_event.set()
        return await task

    code = asyncio.run(run())
    return code, server, engine


def test_the_servicer_serves_only_after_the_planned_warm_up_ran(caplog):
    caplog.set_level(logging.INFO, logger="smg_grpc_servicer.rust_lifecycle")
    ran = threading.Event()

    def warm():
        time.sleep(0.05)
        ran.set()
        return warmup.WarmupReport(plan_warmup(SMALL, "fast"), secs=0.05)

    code, server, engine = _supervised(warm)
    assert code == 0 and ran.is_set()
    # The release is the health-only setter: admission was never closed.
    assert server.events == ["ready:True", "serving:False", "stop"]
    assert engine.events == ["terminate"]
    messages = [r.getMessage() for r in caplog.records]
    assert any("the planned warm-up runs before the servicer is SERVING" in m for m in messages)
    assert any(
        m.startswith("Warm-up over (0 of 17 steps covered")
        and m.endswith("the servicer is SERVING")
        for m in messages
    )


def test_a_warm_up_that_fails_still_lets_the_servicer_serve(caplog):
    caplog.set_level(logging.INFO, logger="smg_grpc_servicer.rust_lifecycle")

    def warm():
        raise RuntimeError("the wire refused")

    code, server, _ = _supervised(warm)
    assert code == 0
    assert server.events == ["ready:True", "serving:False", "stop"]
    assert any(
        r.levelno == logging.ERROR
        and "The planned warm-up failed; the servicer is SERVING without it" in r.getMessage()
        for r in caplog.records
    )


def test_without_a_warm_up_the_servicer_serves_at_the_handshake(caplog):
    caplog.set_level(logging.INFO, logger="smg_grpc_servicer.rust_lifecycle")
    code, server, _ = _supervised(None, stop_after=0.05)
    assert code == 0 and server.events == ["serving:False", "stop"]
    assert any(
        r.getMessage() == "Engine connected; the servicer is SERVING" for r in caplog.records
    )


def _warm_up_noting(server_holder: dict, seen: list):
    """A warm-up that records whether the relay was subscribed when it ran."""

    def warm():
        seen.append(server_holder["server"].kv_relay_subscribed)
        return warmup.WarmupReport(plan_warmup(SMALL, "fast"), secs=0.0)

    return warm


def test_the_planned_warm_up_waits_for_the_relay_to_join_the_publisher(caplog):
    """The engine connects before the KV-event relay's subscription reached
    its publisher: the warm-up (whose batches are the engine's first) starts
    only once the server reports the subscription, so the relay's history
    begins with them; readiness stays held meanwhile and flips after the
    pass as before."""
    caplog.set_level(logging.INFO, logger="smg_grpc_servicer.rust_lifecycle")
    server = _ServerOf()
    server.kv_relay_subscribed = False
    holder, seen = {"server": server}, []
    code, server, _ = _supervised(
        _warm_up_noting(holder, seen), relay_joins_after=0.1, server=server
    )
    assert code == 0
    assert seen == [True], "the warm-up ran before the relay joined"
    assert server.events == ["ready:True", "serving:False", "stop"]
    messages = [r.getMessage() for r in caplog.records]
    assert any(m.startswith("KV event relay has not joined") and "waits" in m for m in messages)
    assert any(
        m.startswith("KV event relay joined the engine's publisher")
        and m.endswith("the planned warm-up starts")
        for m in messages
    )


def test_the_planned_warm_up_starts_without_the_relay_after_the_grace(monkeypatch, caplog):
    """A relay that never joins (its publisher never comes up) holds the
    warm-up for the grace and no longer: the pass runs, the servicer serves,
    one warning says what the relay will miss."""
    caplog.set_level(logging.INFO, logger="smg_grpc_servicer.rust_lifecycle")
    monkeypatch.setattr(rust_lifecycle, "RELAY_JOIN_GRACE_SECS", 0.05)
    server = _ServerOf()
    server.kv_relay_subscribed = False
    holder, seen = {"server": server}, []
    code, server, _ = _supervised(_warm_up_noting(holder, seen), server=server)
    assert code == 0
    assert seen == [False]
    assert server.events == ["ready:True", "serving:False", "stop"]
    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 1 and warnings[0].startswith("KV event relay has not joined")
    assert "the planned warm-up starts without it" in warnings[0]


def test_a_server_that_says_nothing_about_its_relay_warms_up_at_the_handshake(caplog):
    """An older binding without ``kv_relay_subscribed`` is not held."""
    caplog.set_level(logging.INFO, logger="smg_grpc_servicer.rust_lifecycle")
    server = _ServerOf()
    del server.kv_relay_subscribed
    ran = threading.Event()

    def warm():
        ran.set()
        return warmup.WarmupReport(plan_warmup(SMALL, "fast"), secs=0.0)

    code, server, _ = _supervised(warm, server=server)
    assert code == 0 and ran.is_set()
    assert server.events == ["ready:True", "serving:False", "stop"]
    assert not any("KV event relay" in r.getMessage() for r in caplog.records)


def test_the_hold_flips_health_alone_and_falls_back_on_an_older_binding():
    """``set_serving(False)`` is the drain switch and closes admission, which
    would refuse the warm-up's own requests: the hold uses ``set_ready`` where
    the server has it; an older binding without one gets ``set_serving``."""
    server = _ServerOf()
    rust_lifecycle.hold_readiness(server, False)
    rust_lifecycle.hold_readiness(server, True)
    assert server.events == ["ready:False", "ready:True"]

    class Older:
        def __init__(self):
            self.events = []

        def set_serving(self, serving):
            self.events.append(f"serving:{serving}")

    older = Older()
    rust_lifecycle.hold_readiness(older, False)
    assert older.events == ["serving:False"]


def test_the_real_server_classes_carry_the_health_only_setter():
    """The Rust servers of every engine expose ``set_ready`` beside
    ``set_serving`` (the semantics are pinned by the servers' own tests: held
    = NOT_SERVING, admitting the warm-up's own requests only; drained =
    admission closed)."""
    servicer = pytest.importorskip("smg.servicer")
    for name in ("VllmGrpcServer", "SglangGrpcServer", "TokenSpeedGrpcServer"):
        cls = getattr(servicer, name)
        assert callable(getattr(cls, "set_ready")) and callable(getattr(cls, "set_serving"))


def test_the_launchers_run_warmup_dials_the_servers_own_listener(monkeypatch):
    class Launcher(rust_lifecycle.RustLauncher):
        warmup_env = "SMG_X_SERVICER_WARMUP"

        def __init__(self):
            self.targets = []

        def warmup_wire(self, target):
            self.targets.append(target)
            return _Wire()

    launcher = Launcher()
    report = launcher.run_warmup(
        plan_warmup(SMALL, "fast"), warmup.WarmupSetting(True, "fast", 5.0), _ServerOf()
    )
    assert launcher.targets == ["127.0.0.1:50051"]
    assert report.covered == 17
    assert rust_lifecycle.RustLauncher().warmup_inputs(None, {}) is None


# ---------------------------------------------------------------------------
# The Python servicer: the health service holds while the pass runs
# ---------------------------------------------------------------------------


class _AsyncLlm:
    def __init__(self):
        self.vllm_config = SimpleNamespace(
            model_config=SimpleNamespace(
                model="m", max_model_len=256, get_vocab_size=lambda: 32000, runner_type="generate"
            ),
            scheduler_config=SimpleNamespace(max_num_seqs=4, max_num_batched_tokens=64),
            compilation_config=SimpleNamespace(cudagraph_capture_sizes=[1, 2, 4]),
        )
        self.requests: list[tuple[int, int]] = []
        self.pins: list[dict] = []
        self.resets = 0

    async def generate(self, prompt, params, request_id, **kwargs):
        self.requests.append((len(prompt.prompt_token_ids), params.max_tokens))
        self.pins.append(kwargs)
        await asyncio.sleep(0.002)
        # The engine's request output: one completion, served to its length.
        yield SimpleNamespace(
            request_id=request_id,
            outputs=[SimpleNamespace(finish_reason="length", token_ids=[1] * params.max_tokens)],
        )

    async def reset_prefix_cache(self, reset_running_requests=False, reset_connector=False):
        self.resets += 1
        return True


@pytest.fixture
def fake_vllm(monkeypatch):
    """A ``vllm`` whose sampling classes record their arguments: the
    in-process wire imports nothing else of it."""
    module = types.ModuleType("vllm")
    module.SamplingParams = lambda **kw: SimpleNamespace(**kw)
    module.TokensPrompt = lambda prompt_token_ids: SimpleNamespace(
        prompt_token_ids=prompt_token_ids
    )
    monkeypatch.setitem(sys.modules, "vllm", module)
    monkeypatch.setitem(vllm_warmup._running, "task", None)
    return module


def test_the_python_servicers_pass_holds_the_health_until_it_is_over(fake_vllm, caplog):
    caplog.set_level(logging.INFO, logger="smg_grpc_servicer")
    engine = _AsyncLlm()
    seen = {}

    async def run():
        task = vllm_warmup.start_engine_warmup(engine, setting_text="fast:10")
        assert task is not None
        seen["during"] = vllm_warmup.warmup_in_progress()
        report = await task
        seen["after"] = vllm_warmup.warmup_in_progress()
        return report

    report = asyncio.run(run())
    assert seen == {"during": True, "after": False}
    plan = plan_warmup(vllm_warmup.warmup_inputs_from_config(engine.vllm_config), "fast")
    assert report.covered == len(plan.steps) and engine.resets == 1
    assert sorted(engine.requests) == sorted(
        (len(r.token_ids), r.max_tokens) for s in plan.steps for r in s.requests
    )
    assert all(pin == {} for pin in engine.pins)  # one rank: the client's routing is left alone


def test_the_python_servicers_pass_pins_each_request_to_its_rank(fake_vllm):
    engine = _AsyncLlm()
    engine.vllm_config.parallel_config = SimpleNamespace(data_parallel_size=2)

    async def run():
        return await vllm_warmup.start_engine_warmup(engine, setting_text="fast:10")

    report = asyncio.run(run())
    inputs = vllm_warmup.warmup_inputs_from_config(engine.vllm_config)
    assert inputs.data_parallel_size == 2
    assert report.covered == len(plan_warmup(inputs, "fast").steps) and report.errors == 0
    one_ranks_shapes = sorted(
        (len(r.token_ids), r.max_tokens)
        for s in plan_warmup(dataclasses.replace(inputs, data_parallel_size=1), "fast").steps
        for r in s.requests
    )
    for rank in (0, 1):  # every rank saw every shape, by the engine client's own argument
        seen_on_rank = [
            shape
            for shape, pin in zip(engine.requests, engine.pins)
            if pin.get("data_parallel_rank") == rank
        ]
        assert sorted(seen_on_rank) == one_ranks_shapes


def test_the_python_servicer_skips_the_pass_when_the_knob_is_off_or_bad(fake_vllm, caplog):
    caplog.set_level(logging.INFO, logger="smg_grpc_servicer")
    engine = _AsyncLlm()

    async def run():
        assert vllm_warmup.start_engine_warmup(engine, setting_text="off") is None
        assert vllm_warmup.start_engine_warmup(engine, setting_text="warm") is None
        assert vllm_warmup.start_engine_warmup(SimpleNamespace(), setting_text=None) is None

    asyncio.run(run())
    assert vllm_warmup.start_engine_warmup(engine, setting_text=None) is None  # no loop runs here
    messages = [r.getMessage() for r in caplog.records]
    assert any("off (SMG_VLLM_SERVICER_WARMUP=off)" in m for m in messages)
    assert any("SMG_VLLM_SERVICER_WARMUP='warm'" in m for m in messages)
    assert any("could not be read" in m for m in messages)
    assert any("No event loop runs here" in m for m in messages)


def _health_servicer_module(monkeypatch):
    """The vLLM health servicer, loaded with a stand-in for vLLM's logger.

    The stand-in lives for the test alone: a bare ``vllm`` left in
    ``sys.modules`` satisfies another file's ``importorskip("vllm")`` in the
    same process, and that file's real imports then fail under it.
    """
    if "vllm.logger" not in sys.modules:
        vllm = types.ModuleType("vllm")
        vllm_logger = types.ModuleType("vllm.logger")
        vllm_logger.init_logger = logging.getLogger
        vllm.logger = vllm_logger
        if "vllm" not in sys.modules:
            monkeypatch.setitem(sys.modules, "vllm", vllm)
        monkeypatch.setitem(sys.modules, "vllm.logger", vllm_logger)
    path = Path(__file__).parents[1] / "smg_grpc_servicer" / "vllm" / "health_servicer.py"
    spec = importlib.util.spec_from_file_location("warmup_health_servicer", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_health_service_answers_not_serving_while_the_pass_runs(monkeypatch):
    module = _health_servicer_module(monkeypatch)

    class Engine:
        async def check_health(self):
            return None

    servicer = module.VllmHealthServicer(Engine())

    async def run():
        gate = asyncio.Event()

        async def pass_():
            await gate.wait()

        task = asyncio.create_task(pass_())
        monkeypatch.setitem(vllm_warmup._running, "task", task)
        during = await servicer.engine_status(servicer.VLLM_SERVICE)
        gate.set()
        await task
        after = await servicer.engine_status(servicer.VLLM_SERVICE)
        return during, after

    assert asyncio.run(run()) == (module.NOT_SERVING, module.SERVING)
