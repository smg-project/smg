"""The TokenSpeed Python servicer's ``GetServerInfo`` carries the engine's
reasoning parser and where it starts a request's grammar on a thinking prompt
as ``server_args`` keys, the Router's label source for this engine."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

pytest.importorskip("msgspec")
pytest.importorskip("zmq")
pytest.importorskip("numpy")
pytest.importorskip("smg_grpc_proto")
from smg_grpc_proto.generated import tokenspeed_scheduler_pb2  # noqa: E402


def _server_info(tokenspeed_servicer_mod, monkeypatch, **server_args):
    monkeypatch.setattr(tokenspeed_servicer_mod, "_engine_supports_dp_rank_pin", lambda: False)
    monkeypatch.delenv("SMG_PAIRING_PROTOCOL", raising=False)
    cls = tokenspeed_servicer_mod.TokenSpeedSchedulerServicer
    servicer = cls.__new__(cls)
    servicer.server_args = SimpleNamespace(
        model="m", mapping=SimpleNamespace(attn=SimpleNamespace(dp_size=1)), **server_args
    )
    servicer.scheduler_info = {}
    servicer.start_time = 0.0
    servicer.async_llm = SimpleNamespace(rid_to_state={})
    return asyncio.run(
        servicer.GetServerInfo(tokenspeed_scheduler_pb2.GetServerInfoRequest(), None)
    )


def test_server_info_carries_where_the_engine_starts_a_grammar(
    tokenspeed_servicer_mod, monkeypatch
):
    # This engine applies a grammar from the first generated token, with or
    # without a reasoning parser, so the Router sends the thought and then the
    # calls; the parser rides along under its own name.
    gated = _server_info(
        tokenspeed_servicer_mod, monkeypatch, reasoning_parser="kimi_k25"
    ).server_args
    assert gated["constrained_decoding_start"] == "first_token"
    assert gated["engine_reasoning_parser"] == "kimi_k25"
    # The engine's own argument keeps its name; it is not the Router's parser
    # override, which the Router reads under `reasoning_parser` from labels.
    assert gated["reasoning_parser"] == "kimi_k25"

    plain = _server_info(tokenspeed_servicer_mod, monkeypatch, reasoning_parser=None).server_args
    assert plain["constrained_decoding_start"] == "first_token"
    assert "engine_reasoning_parser" not in plain
    assert plain["model"] == "m", "the other server args are reported as before"


def test_server_info_carries_the_structural_tag_vocabulary(tokenspeed_servicer_mod, monkeypatch):
    labels = tokenspeed_servicer_mod.grammar_backend_entry.__globals__
    # An xgrammar before 0.1.34 takes the older structural-tag spelling, so
    # the Router spells this worker's tags in the older vocabulary.
    monkeypatch.setitem(labels, "installed_xgrammar_version", lambda: "0.1.32")
    older = _server_info(
        tokenspeed_servicer_mod, monkeypatch, grammar_backend="xgrammar"
    ).server_args
    assert older["structural_tag_vocabulary"] == "older"
    # The label follows the backend the scheduler runs: a worker that runs
    # none reports nothing.
    other = _server_info(tokenspeed_servicer_mod, monkeypatch, grammar_backend="none").server_args
    assert "structural_tag_vocabulary" not in other

    monkeypatch.setitem(labels, "installed_xgrammar_version", lambda: "0.2.7")
    current = _server_info(
        tokenspeed_servicer_mod, monkeypatch, grammar_backend="xgrammar"
    ).server_args
    assert current["structural_tag_vocabulary"] == "xgrammar-0.2.7"


def test_server_info_reports_the_engines_constrained_decoding_policy(
    tokenspeed_servicer_mod, monkeypatch
):
    """The engine's declared policy (a grammar on every turn) reaches the
    gateway as a field of its own, spelled as the `constrained_decoding` label
    reads it; an engine that declares none leaves the field at its default."""
    always = _server_info(tokenspeed_servicer_mod, monkeypatch, constrained_decoding="ALWAYS")
    assert always.constrained_decoding == "always"
    requested = _server_info(tokenspeed_servicer_mod, monkeypatch, constrained_decoding="requested")
    assert requested.constrained_decoding == "requested"
    silent = _server_info(tokenspeed_servicer_mod, monkeypatch)
    assert silent.constrained_decoding == ""
    unknown = _server_info(tokenspeed_servicer_mod, monkeypatch, constrained_decoding="sometimes")
    assert unknown.constrained_decoding == ""


@pytest.mark.parametrize(
    ("mode", "max_num_seqs", "extra_slots", "dp_size", "expected"),
    [
        ("decode", 160, 160, 1, 320),
        ("decode", 160, 80, 2, 320),
        ("decode", 160, 16, 2, 192),
        ("decode", 163, 40, 4, 320),
        ("decode", 160, 0, 1, 160),
        ("decode", 160, None, 1, 160),
        ("prefill", 160, 160, 1, 160),
        ("null", 160, 160, 1, 160),
        (None, 160, 160, 1, 160),
    ],
)
def test_server_info_advertises_decode_extra_slots_in_running_window(
    tokenspeed_servicer_mod, monkeypatch, mode, max_num_seqs, extra_slots, dp_size, expected
):
    monkeypatch.setattr(tokenspeed_servicer_mod, "_engine_supports_dp_rank_pin", lambda: False)
    monkeypatch.delenv("SMG_PAIRING_PROTOCOL", raising=False)
    cls = tokenspeed_servicer_mod.TokenSpeedSchedulerServicer
    servicer = cls.__new__(cls)
    servicer.server_args = SimpleNamespace(
        model="m",
        mapping=SimpleNamespace(attn=SimpleNamespace(dp_size=dp_size)),
        disaggregation_mode=mode,
        max_num_seqs=max_num_seqs,
        disaggregation_decode_extra_slots=extra_slots,
    )
    servicer.scheduler_info = {}
    servicer.start_time = 0.0
    servicer.async_llm = SimpleNamespace(rid_to_state={})
    info = asyncio.run(
        servicer.GetServerInfo(tokenspeed_scheduler_pb2.GetServerInfoRequest(), None)
    )
    assert info.server_args["max_num_seqs"] == expected
    assert servicer.server_args.max_num_seqs == max_num_seqs


def test_server_info_decode_extra_slots_update_max_running_requests_spelling(
    tokenspeed_servicer_mod, monkeypatch
):
    args = _server_info(
        tokenspeed_servicer_mod,
        monkeypatch,
        disaggregation_mode="decode",
        max_running_requests=160,
        disaggregation_decode_extra_slots=160,
    ).server_args
    assert args["max_running_requests"] == 320
    assert "max_num_seqs" not in args
