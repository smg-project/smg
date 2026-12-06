"""Tests for ``--kv-events-external-tier`` and ``--kv-index-external-max-blocks``."""

from __future__ import annotations

import argparse
from unittest.mock import patch

import pytest
from smg.launch_router import parse_router_args
from smg.router import Router
from smg.router_args import RouterArgs
from smg.smg_rs import Router as _Router


def test_kv_events_external_tier_defaults():
    args = parse_router_args([])
    assert args.kv_events_external_tier is False
    assert args.kv_index_external_max_blocks == 262_144


def test_kv_events_external_tier_flags_parse():
    args = parse_router_args(
        [
            "--kv-events-external-tier",
            "--kv-index-external-max-blocks",
            "4096",
        ]
    )
    assert args.kv_events_external_tier is True
    assert args.kv_index_external_max_blocks == 4096


def test_kv_events_external_tier_router_prefixed_flags_parse():
    parser = argparse.ArgumentParser()
    RouterArgs.add_cli_args(parser, use_router_prefix=True)
    parsed = parser.parse_args(
        [
            "--router-kv-events-external-tier",
            "--router-kv-index-external-max-blocks",
            "8192",
        ]
    )
    args = RouterArgs.from_cli_args(parsed, use_router_prefix=True)
    assert args.kv_events_external_tier is True
    assert args.kv_index_external_max_blocks == 8192


@pytest.mark.parametrize("bad_value", ["0", "-1"])
def test_kv_index_external_max_blocks_rejects_non_positive(bad_value: str):
    with pytest.raises(SystemExit):
        parse_router_args(["--kv-index-external-max-blocks", bad_value])


def test_kv_events_external_tier_listed_under_worker_configuration():
    parser = argparse.ArgumentParser()
    RouterArgs.add_cli_args(parser)
    worker_group = next(g for g in parser._action_groups if g.title == "Worker Configuration")
    options = {opt for action in worker_group._group_actions for opt in action.option_strings}
    assert "--kv-events-external-tier" in options
    assert "--kv-index-external-max-blocks" in options


def test_kv_events_external_tier_forwarded_and_built():
    args = RouterArgs(
        worker_urls=["http://worker:8000"],
        kv_events_external_tier=True,
        kv_index_external_max_blocks=4096,
    )
    with patch("smg.router._Router") as spy:
        Router.from_args(args)
    assert spy.call_args.kwargs["kv_events_external_tier"] is True
    assert spy.call_args.kwargs["kv_index_external_max_blocks"] == 4096

    router = _Router(
        ["http://worker:8000"],
        kv_events_external_tier=True,
        kv_index_external_max_blocks=4096,
    )
    assert router is not None
