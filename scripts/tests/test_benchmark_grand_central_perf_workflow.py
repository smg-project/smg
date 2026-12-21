"""Contracts for the layout-check step in `.github/workflows/benchmark-grand-central-perf.yml`."""

from __future__ import annotations

import importlib.util
import re
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
WORKFLOW = ROOT / ".github" / "workflows" / "benchmark-grand-central-perf.yml"
LAYOUT_TEST = "crates/grand_central_perf/tests/test_layout.py"
STEP_NAME = "Check that planted strings move no count"


def glob_matches(path: str, pattern: str) -> bool:
    regex = "^"
    i = 0
    while i < len(pattern):
        if pattern[i : i + 3] == "**/":
            regex += "(?:.*/)?"
            i += 3
        elif pattern[i : i + 2] == "**":
            regex += ".*"
            i += 2
        elif pattern[i] == "*":
            regex += "[^/]*"
            i += 1
        elif pattern[i] == "?":
            regex += "[^/]"
            i += 1
        else:
            regex += re.escape(pattern[i])
            i += 1
    return re.match(regex + "$", path) is not None


def load_workflow() -> dict:
    return yaml.safe_load(WORKFLOW.read_text())


def layout_step(workflow: dict) -> tuple[list[dict], int, dict]:
    steps = workflow["jobs"]["measure"]["steps"]
    matches = [(i, step) for i, step in enumerate(steps) if step.get("name") == STEP_NAME]
    assert len(matches) == 1, f"expected one {STEP_NAME!r} step in measure, found {len(matches)}"
    index, step = matches[0]
    return steps, index, step


def load_layout_module():
    spec = importlib.util.spec_from_file_location(
        "grand_central_perf_test_layout", ROOT / LAYOUT_TEST
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_measure_job_runs_layout_check_before_measuring_base_against_head() -> None:
    workflow = load_workflow()
    measure = workflow["jobs"]["measure"]
    steps, layout_idx, step = layout_step(workflow)

    names = {s.get("name"): i for i, s in enumerate(steps) if s.get("name")}
    assert names["Install valgrind"] < layout_idx
    assert names["Unpack both sides"] < layout_idx
    assert layout_idx < names["Measure base against head"]

    step_timeouts = sum(s.get("timeout-minutes", 0) for s in steps)
    assert step.get("timeout-minutes", 0) > 0
    assert measure["timeout-minutes"] > step_timeouts

    assert (ROOT / LAYOUT_TEST).is_file()
    run = step["run"]
    assert "$RUNNER_TEMP/sides/head" in run
    assert "current.build" in run
    assert "IN_PROCESS=" in run
    assert re.search(r"\bJOBS=[1-9]\d*\b", run)
    assert f"python3 {LAYOUT_TEST}" in run


def test_layout_check_cells_are_gated_in_process_pull_request_cells(monkeypatch) -> None:
    workflow = load_workflow()
    _, _, step = layout_step(workflow)
    raw = step.get("env", {}).get("CELLS", "")
    named = raw.split(",")
    assert raw and all(named), f"CELLS must be a non-empty comma list, got {raw!r}"
    assert len(named) == len(set(named)), f"duplicate entries in CELLS: {named}"

    layout = load_layout_module()
    monkeypatch.delenv("CELLS", raising=False)
    gated = {cell["name"] for cell, _, _ in layout.gated_cells()}

    monkeypatch.setenv("CELLS", raw)
    selected = {cell["name"] for cell, _, _ in layout.gated_cells()}
    assert selected == set(named)
    assert selected <= gated, f"unsteady or ungated cells in CELLS: {sorted(selected - gated)}"


def test_workflow_triggers_on_changes_to_layout_check() -> None:
    workflow = load_workflow()
    triggers = workflow.get("on", workflow.get(True))
    assert isinstance(triggers, dict)
    paths = triggers["pull_request"]["paths"]

    matched = False
    for entry in paths:
        negated = entry.startswith("!")
        pattern = entry[1:] if negated else entry
        if glob_matches(LAYOUT_TEST, pattern):
            matched = not negated
    assert matched, f"{LAYOUT_TEST} is excluded by on.pull_request.paths"
    assert (ROOT / LAYOUT_TEST).is_file()
