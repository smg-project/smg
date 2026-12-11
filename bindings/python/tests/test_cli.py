"""Unit tests for the smg CLI parser."""

import sys
import types
from unittest.mock import MagicMock, patch

import pytest
from smg.launch_router import launch_router, parse_router_args


@pytest.fixture
def cli_module(monkeypatch):
    stub = types.ModuleType("smg.smg_rs")
    stub.get_version_string = lambda: "smg test"
    stub.get_verbose_version_string = lambda: "smg test"
    monkeypatch.setitem(sys.modules, "smg.smg_rs", stub)
    sys.modules.pop("smg.cli", None)

    import smg.cli as cli

    return cli


def test_cli_parser_exposes_launch_and_serve(cli_module):
    parser = cli_module.create_parser()
    help_text = parser.format_help()

    assert "launch" in help_text
    assert "serve" in help_text
    assert "server" not in help_text


def test_cli_rejects_removed_server_subcommand(cli_module, capsys):
    with pytest.raises(SystemExit) as exc_info:
        cli_module.main(["server", "--help"])

    assert exc_info.value.code == 1
    assert "server" not in capsys.readouterr().out


UNDER_A_CONTROLLER = ["--grand-central", "on", "--grand-central-address", "127.0.0.1:30100"]


@pytest.mark.parametrize(
    "extra_args,igw_expected",
    [
        ([], True),
        (["--enable-igw"], True),
        (["--epd-disaggregation", "--backend", "sglang"], False),
    ],
)
def test_launch_under_a_controller_mounts_every_router_family(extra_args, igw_expected):
    """Under a controller IGW turns on, except for the native SGLang EPD pipeline."""
    router_args = parse_router_args(UNDER_A_CONTROLLER + extra_args)
    with patch("smg.launch_router.Router") as router:
        router.from_args = MagicMock()
        launch_router(router_args)

    (launched,) = router.from_args.call_args.args
    assert launched.enable_igw is igw_expected
