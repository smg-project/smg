"""The gateway-cells job of pr-test-rust.yml against every event and outcome:
the job's conclusion, the summary, the warning and the run folder's upload."""

from __future__ import annotations

import importlib.util
import os
import stat
import subprocess
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[2]
WORKFLOW = REPO / ".github" / "workflows" / "pr-test-rust.yml"

JOB_IF = (
    "always() && !cancelled()"
    " && (github.event_name != 'push' || github.ref_name != 'main')"
    " && needs.detect-changes.result == 'success' && ("
    " github.event_name != 'pull_request'"
    " || needs.detect-changes.outputs.gateway-cells == 'true'"
    " || contains(github.event.pull_request.labels.*.name, 'ci:full') )"
)
FILTER_OUTPUT = "${{ steps.filter.outputs.gateway-cells }}"
RUN = (
    "bash scripts/ci_gateway_cells.sh run ./target/debug/gateway-e2e \\\n"
    '  "${RUNNER_TEMP}/gateway-e2e-run" "$CELL_FAILURE_IS_ADVISORY"\n'
)
ADVISORY = "${{ github.event_name != 'pull_request' }}"
SUMMARY = (
    'if [ "$CELLS_OUTCOME" = skipped ]; then\n'
    "  printf '%s\\n' '### Behaviour cells' \\\n"
    "    'No cell ran: a step before the cells failed or ran out of time.' \\\n"
    '    >> "$GITHUB_STEP_SUMMARY"\n'
    "else\n"
    '  bash scripts/ci_gateway_cells.sh summary "${RUNNER_TEMP}/gateway-e2e-run"\n'
    "fi\n"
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
    "FAIL plans/a (1.0 s)\n     - `burst`: a read that did not hold\n1 cell: 0 passed, 1 failed\n"
)

BEFORE = "a step before the cells failed"
CELLS = "FAIL plans/a"
NO_LOG = "could not be written in full"
NO_STATUS = "before it wrote its statuses"
NO_OUTPUT = "could not write its output"
TAIL = "1 cell: 0 passed, 1 failed"
EXPECTED = {
    "setup fails": ("failure", "failure", (BEFORE,), False, True, True),
    "build fails": ("failure", "failure", (BEFORE,), False, True, True),
    "build times out": ("failure", "failure", (BEFORE,), False, True, True),
    "harness exit 0": ("success", "success", (), False, False, True),
    "harness exit 1": ("failure", "success", (CELLS,), True, True, True),
    "harness exit 2": ("failure", "failure", ("the harness exited 2", TAIL), False, True, True),
    "harness exit 3": (
        "failure",
        "failure",
        ("Bed cleanup failed after the run: the harness exited 3", TAIL),
        False,
        True,
        True,
    ),
    "harness exit 101": ("failure", "failure", ("the harness exited 101", TAIL), False, True, True),
    "log file unwritable, harness 0": ("failure", "failure", (NO_LOG,), False, True, True),
    "log file unwritable, harness 1": ("failure", "failure", (NO_LOG,), False, True, True),
    "job log unwritable": ("failure", "failure", (NO_LOG,), False, True, True),
    "status file unwritable": ("failure", "failure", (NO_STATUS,), False, True, True),
    "output unwritable": ("failure", "failure", (NO_OUTPUT, CELLS), False, True, True),
    "summary unwritable": ("failure", "failure", (), False, True, False),
    "summary unwritable, no cell ran": ("failure", "failure", (), False, True, False),
    "warning unwritable": ("failure", "failure", (CELLS,), False, True, False),
    "step times out": ("failure", "failure", (NO_STATUS, "8 at once"), False, True, True),
    "job cancelled": ("cancelled", "cancelled", (), False, True, True),
}
CODES = {
    "harness exit 0": 0,
    "harness exit 2": 2,
    "harness exit 3": 3,
    "harness exit 101": 101,
    "log file unwritable, harness 0": 0,
}
NO_CELL_RAN = ("setup fails", "build fails", "build times out", "summary unwritable, no cell ran")


def rust_tests_module():
    spec = importlib.util.spec_from_file_location(
        "ci_rust_tests_filters", Path(__file__).with_name("test_ci_rust_tests.py")
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def workflow():
    return yaml.safe_load(WORKFLOW.read_text())


def job():
    return workflow()["jobs"]["gateway-cells"]


def step(name):
    return next(s for s in job()["steps"] if s.get("name") == name)


def job_runs(event, matched, labelled, detect_changes="success", ref_name="release/1.2"):
    expr = " ".join(job()["if"].split())
    py = (
        expr.replace("always()", "True")
        .replace("!cancelled()", "True")
        .replace("&&", " and ")
        .replace("||", " or ")
        .replace("needs.detect-changes.result", repr(detect_changes))
        .replace("needs.detect-changes.outputs.gateway-cells", repr("true" if matched else "false"))
        .replace(
            "github.event.pull_request.labels.*.name",
            repr(["ci:full"] if labelled else []),
        )
        .replace("github.event_name", repr(event))
        .replace("github.ref_name", repr(ref_name))
    )
    return bool(eval(py, {"__builtins__": {}}, {"contains": lambda h, n: n in h}))


def workspace(tmp_path, code, with_scripts=True):
    if with_scripts:
        (tmp_path / "scripts").symlink_to(REPO / "scripts")
    harness = tmp_path / "target" / "debug" / "gateway-e2e"
    harness.parent.mkdir(parents=True)
    harness.write_text(f"#!/bin/sh\nprintf '%s' '{CELL_LOG}'\nexit {code}\n")
    harness.chmod(harness.stat().st_mode | stat.S_IEXEC)


def step_run(tmp_path, script, env, output, summary, closed_stdout=False):
    step_file = tmp_path / "step.sh"
    step_file.write_text(script)
    full = dict(os.environ, RUNNER_TEMP=str(tmp_path), **env)
    full["GITHUB_OUTPUT"] = str(output)
    full["GITHUB_STEP_SUMMARY"] = str(summary)
    readonly = tmp_path / "readonly"
    readonly.touch()
    with open(readonly) as unwritable:
        stdout = unwritable if closed_stdout else subprocess.PIPE
        return subprocess.run(
            ["bash", "--noprofile", "--norc", "-eo", "pipefail", str(step_file)],
            env=full,
            stdout=stdout,
            stderr=subprocess.PIPE,
            text=True,
            cwd=tmp_path,
        )


def play(tmp_path, event, outcome):
    advisory = "true" if event != "pull_request" else "false"
    cancelled = outcome == "job cancelled"
    output = tmp_path / "output"
    summary = tmp_path / "summary"
    workspace(tmp_path, CODES.get(outcome, 1), with_scripts=outcome not in NO_CELL_RAN)
    if outcome.startswith("summary unwritable"):
        summary.mkdir()
    if outcome in NO_CELL_RAN:
        cells_outcome = "skipped"
    elif outcome in ("step times out", "job cancelled"):
        (tmp_path / "gateway-e2e-run.txt").write_text("1 cell, 8 at once\n")
        cells_outcome = "failure"
    else:
        if outcome.startswith("log file unwritable"):
            (tmp_path / "gateway-e2e-run.txt").mkdir()
        if outcome == "status file unwritable":
            (tmp_path / "gateway-e2e-run.status").mkdir()
        if outcome == "output unwritable":
            output = tmp_path / "unwritable"
            output.mkdir()
        env = {"CELL_FAILURE_IS_ADVISORY": advisory}
        closed = outcome == "job log unwritable"
        result = step_run(tmp_path, RUN, env, output, summary, closed_stdout=closed)
        cells_outcome = "success" if result.returncode == 0 else "failure"
    written = output.read_text().splitlines() if output.is_file() else []
    harness_output = dict(line.split("=", 1) for line in written).get("harness", "")
    failed = cells_outcome != "success"
    summary_runs = not cancelled and (failed or harness_output == "1")
    upload_runs = failed or cancelled or harness_output == "1"
    warned, reported = False, True
    if summary_runs:
        closed = outcome == "warning unwritable"
        env = {"CELLS_OUTCOME": cells_outcome}
        result = step_run(tmp_path, SUMMARY, env, output, summary, closed_stdout=closed)
        reported = result.returncode == 0
        warned = "::warning::" in (result.stdout or "")
        failed = failed or not reported
    conclusion = "cancelled" if cancelled else ("failure" if failed else "success")
    text = summary.read_text() if summary_runs and summary.is_file() else ""
    return conclusion, text, warned, upload_runs, reported


def test_the_workflow_states_the_steps_the_table_plays():
    assert " ".join(job()["if"].split()) == JOB_IF
    assert workflow()["jobs"]["detect-changes"]["outputs"]["gateway-cells"] == FILTER_OUTPUT
    cells = step("Run the cells")
    assert cells["run"] == RUN
    assert cells["env"] == {"CELL_FAILURE_IS_ADVISORY": ADVISORY}
    assert cells["shell"] == "bash"
    assert "continue-on-error" not in cells
    summary = step("Summarize the failed cells")
    assert summary["run"] == SUMMARY
    assert summary["if"] == SUMMARY_IF
    assert summary["env"] == {"CELLS_OUTCOME": OUTCOME}
    assert summary["shell"] == "bash"
    upload = step("Upload the run folder")
    assert upload["if"] == UPLOAD_IF
    assert upload["with"]["path"] == UPLOAD_PATH


def test_the_filter_starts_the_job_on_the_crates_and_the_script_alone():
    filters = rust_tests_module()
    patterns = filters.path_filters()["gateway-cells"]
    for path in (
        "crates/worker/src/health/overload.rs",
        "crates/grand_central/src/lib.rs",
        "model_gateway/src/main.rs",
        "crates/mock_worker/src/lib.rs",
        "crates/gateway_e2e/cells/plans/round-robin/cell.yaml",
        "scripts/ci_gateway_cells.sh",
    ):
        assert filters.filter_matches(patterns, path), path
    for path in ("docs/index.md", "e2e_test/router/test_x.py", "scripts/ci_dump_worker_logs.sh"):
        assert not filters.filter_matches(patterns, path), path


def test_the_job_runs_on_every_event_but_an_unmatched_unlabelled_pull_request():
    for event, matched, labelled in EVENTS.values():
        assert job_runs(event, matched, labelled)
    assert not job_runs("pull_request", False, False)
    assert not job_runs("push", False, False, ref_name="main")
    assert not job_runs("schedule", False, False, detect_changes="failure")


def test_every_event_and_outcome(tmp_path):
    for name, (event, _, _) in EVENTS.items():
        for outcome, (on_pr, off_pr, texts, warns, uploads, reports) in EXPECTED.items():
            case = tmp_path / f"{name}-{outcome}".replace(" ", "-").replace(",", "")
            case.mkdir()
            conclusion, summary, warned, uploaded, reported = play(case, event, outcome)
            label = f"{name} / {outcome}"
            assert conclusion == (on_pr if event == "pull_request" else off_pr), label
            for text in texts:
                assert text in summary, (label, summary)
            if not texts:
                assert summary == "", (label, summary)
            assert warned == warns, label
            assert uploaded == uploads, label
            assert reported == reports, label


# The statuses of the two harness commands, the one the run step reports, and whether the cells
# ran: a documents run that could not be made ends the step with its error last in the log.
BOTH = {
    (0, 0): (0, True),
    (1, 0): (1, True),
    (0, 1): (1, True),
    (2, 0): (2, False),
    (101, 0): (101, False),
    (1, 2): (2, True),
    (0, 3): (3, True),
    (1, 3): (3, True),
    (0, 101): (101, True),
}


def test_the_run_step_runs_the_documents_and_the_cells_and_reports_the_worse(tmp_path):
    for (documents, cells), (status, cells_ran) in BOTH.items():
        case = tmp_path / f"documents-{documents}-cells-{cells}"
        case.mkdir()
        (case / "scripts").symlink_to(REPO / "scripts")
        harness = case / "target" / "debug" / "gateway-e2e"
        harness.parent.mkdir(parents=True)
        harness.write_text(
            "#!/bin/sh\n"
            'echo "$@" >> "$0.calls"\n'
            f'case "$1" in documents) exit {documents} ;; run) exit {cells} ;; esac\n'
            "exit 64\n"
        )
        harness.chmod(harness.stat().st_mode | stat.S_IEXEC)
        output = case / "output"
        step_run(case, RUN, {"CELL_FAILURE_IS_ADVISORY": "false"}, output, case / "summary")
        label = (documents, cells)
        assert output.read_text() == f"harness={status}\n", label
        out = case / "gateway-e2e-run"
        calls = harness.with_name("gateway-e2e.calls").read_text()
        ran = f"documents --out {out}/documents\n" + (f"run --out {out}\n" if cells_ran else "")
        assert calls == ran, label


def test_exit_3_summary_keeps_earlier_cell_failures_past_the_tail(tmp_path):
    (tmp_path / "scripts").symlink_to(REPO / "scripts")
    out = tmp_path / "gateway-e2e-run"
    passing = "".join(f"ok   plans/p{i:02d} (0.1 s)\n" for i in range(25))
    cleanup = (
        "26 cells: 25 passed, 1 failed\n"
        "gateway-e2e: failed to clean up every bed program:\n"
        "gateway (pid 123): timed out waiting for child to exit\n"
        f"the run folder is kept: {out}\n"
    )
    (tmp_path / "gateway-e2e-run.txt").write_text(
        "FAIL plans/a (1.0 s)\n     - `burst`: a read that did not hold\n" + passing + cleanup
    )
    (tmp_path / "gateway-e2e-run.status").write_text("harness=3\nlog=0\noutput=written\n")
    summary = tmp_path / "summary"
    result = step_run(tmp_path, SUMMARY, {"CELLS_OUTCOME": "failure"}, tmp_path / "output", summary)
    assert result.returncode == 0, result.stderr
    text = summary.read_text()
    assert "Bed cleanup failed after the run: the harness exited 3." in text
    assert "FAIL plans/a (1.0 s)" in text
    assert "     - `burst`: a read that did not hold" in text
    assert "26 cells: 25 passed, 1 failed" in text
    assert "gateway (pid 123): timed out waiting for child to exit" in text
    assert f"the run folder is kept: {out}" in text
