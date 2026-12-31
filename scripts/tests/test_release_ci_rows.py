"""Tests for `ci_rows` workflow-run filtering in `scripts/release/release.sh`."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest
from test_release_tools import Sandbox


def test_ci_rows_ignores_pull_request_runs_on_the_head(tmp_path: Path) -> None:
    if shutil.which("jq") is None:
        pytest.skip("the stub evaluates --jq expressions with jq")

    repo = Sandbox(tmp_path)
    repo.cut()
    head = repo.git("rev-parse", "origin/release/1.14")
    assert head
    parent = repo.git("rev-parse", f"{head}^")

    # A head covered only by a path-filtered pull_request run has no qualifying matrix run.
    pr_only = repo.tool(
        "check",
        "1.14.0-rc.1",
        check=False,
        GH_STUB_CHECKS="success build",
        GH_STUB_RUNS="success https://example.invalid/runs/9 pull_request",
        **{f"GH_STUB_RUNS_{parent}": "none"},
    )
    assert pr_only.returncode == 1
    assert "[FAIL] PR Test (SMG): no run on" in pr_only.stdout
    assert "pull-request runs and main pushes are excluded" in pr_only.stdout
    assert "https://example.invalid/runs/9" not in pr_only.stdout

    # Neither a pull_request run nor a CPU-only push run on main qualifies.
    pr_and_main = repo.tool(
        "check",
        "1.14.0-rc.1",
        check=False,
        GH_STUB_CHECKS="success build",
        GH_STUB_RUNS=(
            "success https://example.invalid/runs/9 pull_request\n"
            "success https://example.invalid/runs/8 push main"
        ),
        **{f"GH_STUB_RUNS_{parent}": "none"},
    )
    assert pr_and_main.returncode == 1
    assert "[FAIL] PR Test (SMG): no run on" in pr_and_main.stdout

    # A passed pull_request run must not mask a failed qualifying run on the release branch.
    pr_masks_red = repo.tool(
        "check",
        "1.14.0-rc.1",
        check=False,
        GH_STUB_CHECKS="success build",
        GH_STUB_RUNS=(
            "success https://example.invalid/runs/9 pull_request\n"
            "failure https://example.invalid/runs/24 push release/1.14"
        ),
        **{f"GH_STUB_RUNS_{parent}": "none"},
    )
    assert pr_masks_red.returncode == 1
    assert "[FAIL] PR Test (SMG): no successful run on" in pr_masks_red.stdout
    assert "https://example.invalid/runs/24" in pr_masks_red.stdout
    assert "https://example.invalid/runs/9" not in pr_masks_red.stdout

    # A failed pull_request run on a version-only bump does not block inheriting the parent's run.
    pr_red_inherits = repo.tool(
        "check",
        "1.14.0-rc.1",
        GH_STUB_CHECKS="success build",
        GH_STUB_RUNS="failure https://example.invalid/runs/10 pull_request",
        **{
            f"GH_STUB_CHECKS_{parent}": "success build",
            f"GH_STUB_RUNS_{parent}": "success https://example.invalid/runs/12 push release/1.14",
        },
    ).stdout
    assert "[ok]   PR Test (SMG): the card tier of" in pr_red_inherits
    assert "https://example.invalid/runs/12" in pr_red_inherits
    assert "https://example.invalid/runs/10" not in pr_red_inherits

    # Qualifying events pass and are cited instead of a pull_request run on the same SHA.
    for event, branch, run_id in (
        ("push", "release/1.14", 21),
        ("workflow_dispatch", "release/1.14", 22),
        ("schedule", "main", 23),
    ):
        qualifying = repo.tool(
            "check",
            "1.14.0-rc.1",
            GH_STUB_CHECKS="success build",
            GH_STUB_RUNS=(
                "success https://example.invalid/runs/9 pull_request\n"
                f"success https://example.invalid/runs/{run_id} {event} {branch}"
            ),
        ).stdout
        assert "[ok]   PR Test (SMG): a successful run on" in qualifying, (event, branch)
        assert f"https://example.invalid/runs/{run_id}" in qualifying, (event, branch)
        assert "https://example.invalid/runs/9" not in qualifying, (event, branch)
