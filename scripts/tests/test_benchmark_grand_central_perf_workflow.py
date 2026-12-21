"""Contracts for the layout-check step in `.github/workflows/benchmark-grand-central-perf.yml`."""

from __future__ import annotations

import importlib.util
import json
import os
import re
import subprocess
import sys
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


def test_layout_step_passes_head_executable_and_propagates_failure(tmp_path: Path) -> None:
    workflow = load_workflow()
    _, _, step = layout_step(workflow)

    runner_temp = tmp_path / "runner-temp"
    head = runner_temp / "sides" / "head"
    build_dir = head / ".builds" / "1"
    build_dir.mkdir(parents=True)
    in_process = build_dir / "in_process"
    in_process.write_text("#!/bin/sh\n")
    (head / "current.build").write_text(".builds/1\n")

    record = tmp_path / "invocation.json"
    stub_bin = tmp_path / "bin"
    stub_bin.mkdir()
    stub_python = stub_bin / "python3"
    stub_python.write_text(
        f"#!{sys.executable}\n"
        "import json, os, sys\n"
        "from pathlib import Path\n"
        "Path(os.environ['RECORD_FILE']).write_text(json.dumps({\n"
        "    'argv': sys.argv[1:],\n"
        "    'IN_PROCESS': os.environ.get('IN_PROCESS'),\n"
        "    'JOBS': os.environ.get('JOBS'),\n"
        "    'CELLS': os.environ.get('CELLS'),\n"
        "}))\n"
        "sys.exit(int(os.environ['STUB_EXIT']))\n"
    )
    stub_python.chmod(0o755)

    base_env = {
        **os.environ,
        **{k: str(v) for k, v in step.get("env", {}).items()},
        "PATH": f"{stub_bin}:{os.environ['PATH']}",
        "RUNNER_TEMP": str(runner_temp),
        "RECORD_FILE": str(record),
    }

    ok = subprocess.run(
        ["bash", "--noprofile", "--norc", "-eo", "pipefail", "-c", step["run"]],
        cwd=ROOT,
        env={**base_env, "STUB_EXIT": "0"},
        capture_output=True,
        text=True,
    )
    assert ok.returncode == 0, ok.stderr
    recorded = json.loads(record.read_text())
    assert recorded["argv"] == [LAYOUT_TEST]
    assert recorded["IN_PROCESS"] == str(in_process)
    assert recorded["JOBS"] is not None and re.fullmatch(r"[1-9]\d*", recorded["JOBS"])
    assert recorded["CELLS"] == step["env"]["CELLS"]

    record.unlink()
    failed = subprocess.run(
        ["bash", "--noprofile", "--norc", "-eo", "pipefail", "-c", step["run"]],
        cwd=ROOT,
        env={**base_env, "STUB_EXIT": "1"},
        capture_output=True,
        text=True,
    )
    assert failed.returncode == 1
    assert json.loads(record.read_text())["IN_PROCESS"] == str(in_process)


def test_layout_failure_is_reported_as_a_verdict_not_no_verdict(tmp_path: Path) -> None:
    workflow = load_workflow()
    steps, _, step = layout_step(workflow)
    assert step.get("id") == "layout"

    by_name = {s.get("name"): s for s in steps if s.get("name")}
    judge_run = by_name["Judge the head"]["run"]

    def run_judge(
        layout_outcome: str, measure_outcome: str, gate_rc: str = ""
    ) -> subprocess.CompletedProcess:
        rendered = (
            judge_run.replace("${{ steps.layout.outcome }}", layout_outcome)
            .replace("${{ steps.measure.outcome }}", measure_outcome)
            .replace("${{ steps.measure.outputs.gate_rc }}", gate_rc)
        )
        return subprocess.run(
            ["bash", "--noprofile", "--norc", "-eo", "pipefail", "-c", rendered],
            cwd=ROOT,
            env={**os.environ, "OUT": str(tmp_path)},
            capture_output=True,
            text=True,
        )

    layout_failed = run_judge("failure", "skipped")
    assert layout_failed.returncode == 1, layout_failed.stdout + layout_failed.stderr
    assert "::error::" in layout_failed.stdout
    assert "layout check failed" in layout_failed.stdout
    assert "no verdict" not in layout_failed.stdout.lower()

    earlier_failed = run_judge("skipped", "skipped")
    assert earlier_failed.returncode == 2
    assert "no verdict" in earlier_failed.stdout.lower()

    comment_script = by_name["Comment the summary on the pull request"]["with"]["script"]
    match = re.search(
        r"if\s*\(\s*'\$\{\{\s*steps\.layout\.outcome\s*\}\}'\s*===\s*'failure'\s*\)\s*\{(.*?)\n\s*\}\s*else\s+if\s*\(\s*'\$\{\{\s*steps\.measure\.outcome\s*\}\}'\s*!==\s*'success'",
        comment_script,
        re.DOTALL,
    )
    assert match is not None, (
        "comment script must check steps.layout.outcome === 'failure' before the no-verdict branch"
    )
    layout_body = match.group(1)
    assert "layout" in layout_body.lower()
    assert "no verdict" not in layout_body.lower()
