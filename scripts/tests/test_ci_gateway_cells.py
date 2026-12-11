"""The gateway-cells job of pr-test-rust.yml against every event and outcome:
the job's conclusion, the summary, the warning and the run folder's upload."""

from __future__ import annotations

import os
import stat
import subprocess
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[2]
WORKFLOW = REPO / ".github" / "workflows" / "pr-test-rust.yml"

JOB_IF = (
    "always() && !cancelled() && needs.detect-changes.result == 'success' && ("
    " github.event_name != 'pull_request'"
    " || needs.detect-changes.outputs.gateway-cells == 'true'"
    " || contains(github.event.pull_request.labels.*.name, 'ci:full') )"
)
RUN = (
    "bash scripts/ci_gateway_cells.sh run ./target/debug/gateway-e2e \\\n"
    '  "${RUNNER_TEMP}/gateway-e2e-run" "$CELL_FAILURE_IS_ADVISORY"\n'
)
ADVISORY = "${{ github.event_name != 'pull_request' }}"
SUMMARY = (
    'bash scripts/ci_gateway_cells.sh summary "$CELLS_OUTCOME" "${RUNNER_TEMP}/gateway-e2e-run"'
)
SUMMARY_IF = "failure() || steps.cells.outputs.harness == '1'"
OUTCOME = "${{ steps.cells.outcome }}"
UPLOAD_IF = "failure() || cancelled() || steps.cells.outputs.harness == '1'"
UPLOAD_PATH = (
    "${{ runner.temp }}/gateway-e2e-run/\n"
    "${{ runner.temp }}/gateway-e2e-run.txt\n"
    "${{ runner.temp }}/gateway-e2e-run.status\n"
)

EVENTS = {
    "pull request, matching paths": ("pull_request", True, False),
    "pull request, ci:full": ("pull_request", False, True),
    "schedule": ("schedule", False, False),
    "release push": ("push", False, False),
    "manual run": ("workflow_dispatch", False, False),
}

CELL_LOG = (
    "FAIL plans/a (1.0 s)\n"
    "     - `burst`: a read that did not hold\n"
    "1 cell: 0 passed, 1 failed\n"
)

BEFORE = "a step before the cells failed"
CELLS = "FAIL plans/a"
NO_LOG = "log could not be written"
NO_STATUS = "before it wrote its statuses"
NO_OUTPUT = "could not write its output"
TAIL = "1 cell: 0 passed, 1 failed"
EXPECTED = {
    "setup fails": ("failure", "failure", (BEFORE,), False, True),
    "build fails": ("failure", "failure", (BEFORE,), False, True),
    "build times out": ("failure", "failure", (BEFORE,), False, True),
    "harness exit 0": ("success", "success", (), False, False),
    "harness exit 1": ("failure", "success", (CELLS,), True, True),
    "harness exit 2": ("failure", "failure", ("the harness exited 2", TAIL), False, True),
    "harness exit 101": ("failure", "failure", ("the harness exited 101", TAIL), False, True),
    "log write fails, harness 0": ("failure", "failure", (NO_LOG,), False, True),
    "log write fails, harness 1": ("failure", "failure", (NO_LOG,), False, True),
    "status write fails": ("failure", "failure", (NO_STATUS,), False, True),
    "output write fails": ("failure", "failure", (NO_OUTPUT, CELLS), False, True),
    "step times out": ("failure", "failure", (NO_STATUS, "8 at once"), False, True),
    "job cancelled": ("cancelled", "cancelled", (), False, True),
}
CODES = {
    "harness exit 0": 0,
    "harness exit 2": 2,
    "harness exit 101": 101,
    "log write fails, harness 0": 0,
}


def job():
    return yaml.safe_load(WORKFLOW.read_text())["jobs"]["gateway-cells"]


def step(name):
    return next(s for s in job()["steps"] if s.get("name") == name)


def job_runs(event, matched, labelled, detect_changes="success"):
    return detect_changes == "success" and (event != "pull_request" or matched or labelled)


def workspace(tmp_path, code):
    (tmp_path / "scripts").symlink_to(REPO / "scripts")
    harness = tmp_path / "target" / "debug" / "gateway-e2e"
    harness.parent.mkdir(parents=True)
    harness.write_text(f"#!/bin/sh\nprintf '%s' '{CELL_LOG}'\nexit {code}\n")
    harness.chmod(harness.stat().st_mode | stat.S_IEXEC)


def step_run(tmp_path, script, env, output):
    full = dict(os.environ, RUNNER_TEMP=str(tmp_path), **env)
    full["GITHUB_OUTPUT"] = str(output)
    full["GITHUB_STEP_SUMMARY"] = str(tmp_path / "summary")
    return subprocess.run(
        ["bash", "-e", "-c", script], env=full, capture_output=True, text=True, cwd=tmp_path
    )


def play(tmp_path, event, outcome):
    advisory = "true" if event != "pull_request" else "false"
    cancelled = outcome == "job cancelled"
    output = tmp_path / "output"
    workspace(tmp_path, CODES.get(outcome, 1))
    if outcome in ("setup fails", "build fails", "build times out"):
        cells_outcome = "skipped"
    elif outcome in ("step times out", "job cancelled"):
        (tmp_path / "gateway-e2e-run.txt").write_text("1 cell, 8 at once\n")
        cells_outcome = "failure"
    else:
        if outcome.startswith("log write fails"):
            (tmp_path / "gateway-e2e-run.txt").mkdir()
        if outcome == "status write fails":
            (tmp_path / "gateway-e2e-run.status").mkdir()
        if outcome == "output write fails":
            output = tmp_path / "unwritable"
            output.mkdir()
        result = step_run(tmp_path, RUN, {"CELL_FAILURE_IS_ADVISORY": advisory}, output)
        cells_outcome = "success" if result.returncode == 0 else "failure"
    written = output.read_text().splitlines() if output.is_file() else []
    harness_output = dict(line.split("=", 1) for line in written).get("harness", "")
    failed = cells_outcome != "success"
    summary_runs = not cancelled and (failed or harness_output == "1")
    upload_runs = failed or cancelled or harness_output == "1"
    warned = False
    if summary_runs:
        result = step_run(tmp_path, SUMMARY, {"CELLS_OUTCOME": cells_outcome}, output)
        assert result.returncode == 0, result.stderr
        warned = "::warning::" in result.stdout
    conclusion = "cancelled" if cancelled else ("failure" if failed else "success")
    summary = (tmp_path / "summary").read_text() if summary_runs else ""
    return conclusion, summary, warned, upload_runs


def test_the_workflow_states_the_steps_the_table_plays():
    assert " ".join(job()["if"].split()) == JOB_IF
    cells = step("Run the cells")
    assert cells["run"] == RUN
    assert cells["env"] == {"CELL_FAILURE_IS_ADVISORY": ADVISORY}
    assert "continue-on-error" not in cells
    summary = step("Summarize the failed cells")
    assert summary["run"] == SUMMARY
    assert summary["if"] == SUMMARY_IF
    assert summary["env"] == {"CELLS_OUTCOME": OUTCOME}
    upload = step("Upload the run folder")
    assert upload["if"] == UPLOAD_IF
    assert upload["with"]["path"] == UPLOAD_PATH


def test_the_job_runs_on_every_event_but_an_unmatched_unlabelled_pull_request():
    for event, matched, labelled in EVENTS.values():
        assert job_runs(event, matched, labelled)
    assert not job_runs("pull_request", False, False)
    assert not job_runs("schedule", False, False, detect_changes="failure")


def test_every_event_and_outcome(tmp_path):
    for name, (event, _, _) in EVENTS.items():
        for outcome, (on_pr, off_pr, texts, warns, uploads) in EXPECTED.items():
            case = tmp_path / f"{name}-{outcome}".replace(" ", "-").replace(",", "")
            case.mkdir()
            conclusion, summary, warned, uploaded = play(case, event, outcome)
            label = f"{name} / {outcome}"
            assert conclusion == (on_pr if event == "pull_request" else off_pr), label
            for text in texts:
                assert text in summary, (label, summary)
            if not texts:
                assert summary == "", (label, summary)
            assert warned == warns, label
            assert uploaded == uploads, label
