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
    "always() && !cancelled() && needs.detect-changes.result == 'success' && ("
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
    "harness exit 2": ("failure", "failure", ("status 2", TAIL), False, True, True),
    "harness exit 101": ("failure", "failure", ("status 101", TAIL), False, True, True),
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


def job_runs(event, matched, labelled, detect_changes="success"):
    return detect_changes == "success" and (event != "pull_request" or matched or labelled)


def workspace(tmp_path, code, with_scripts=True):
    if with_scripts:
        (tmp_path / "scripts").symlink_to(REPO / "scripts")
    harness = tmp_path / "target" / "debug" / "gateway-e2e"
    harness.parent.mkdir(parents=True)
    harness.write_text(f"#!/bin/sh\nprintf '%s' '{CELL_LOG}'\nexit {code}\n")
    harness.chmod(harness.stat().st_mode | stat.S_IEXEC)
    stub_cargo(tmp_path, 0)


def stub_cargo(tmp_path, code):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    cargo = bin_dir / "cargo"
    cargo.write_text(f'#!/bin/sh\necho "$*" >> "$0.calls"\nexit {code}\n')
    cargo.chmod(cargo.stat().st_mode | stat.S_IEXEC)
    calls = cargo.with_suffix(".calls")
    calls.touch()
    return calls


def step_run(tmp_path, script, env, output, summary, closed_stdout=False):
    step_file = tmp_path / "step.sh"
    step_file.write_text(script)
    full = dict(os.environ, RUNNER_TEMP=str(tmp_path), **env)
    full["PATH"] = str(tmp_path / "bin") + os.pathsep + os.environ["PATH"]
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
    assert not job_runs("schedule", False, False, detect_changes="failure")


def test_every_event_and_outcome(tmp_path):
    for name, (event, _, _) in EVENTS.items():
        for outcome, (on_pr, off_pr, texts, warns, uploads, reports) in EXPECTED.items():
            case_name = f"{name}-{outcome}".replace(",", "").replace(":", "-")
            case = tmp_path / case_name.replace(" ", "-")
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


# Document, verification and cell statuses, with the reported status and whether cells ran.
RUN_OUTCOMES = {
    (0, 0, 0): (0, True),
    (0, 101, 0): (2, False),
    (1, 101, 0): (1, True),
    (0, 0, 1): (1, True),
    (1, 0, 1): (1, True),
    (2, 0, 0): (2, False),
    (101, 0, 0): (101, False),
    (1, 0, 2): (2, True),
    (0, 0, 101): (101, True),
}


def test_both_runs_keep_their_own_results_and_report_the_worse_status(tmp_path):
    for (documents, verification, cells), (status, cells_ran) in RUN_OUTCOMES.items():
        case = tmp_path / f"documents-{documents}-verification-{verification}-cells-{cells}"
        case.mkdir()
        (case / "scripts").symlink_to(REPO / "scripts")
        cargo_calls = stub_cargo(case, verification)
        harness = case / "target" / "debug" / "gateway-e2e"
        harness.parent.mkdir(parents=True)
        harness.write_text(
            "#!/bin/sh\n"
            'echo "$@" >> "$0.calls"\n'
            f'case "$1" in documents) name=syntax/a; status={documents} ;;\n'
            f"              run) name=plans/a; status={cells} ;;\n"
            "              *) exit 64 ;; esac\n"
            'case "$status" in\n'
            "    0) echo '1 cell: 1 passed, 0 failed' ;;\n"
            '    1) echo "FAIL $name"; echo "     - a finding"; '
            "echo '1 cell: 0 passed, 1 failed' ;;\n"
            '    *) echo "could not run $name" ;;\n'
            "esac\n"
            'exit "$status"\n'
        )
        harness.chmod(harness.stat().st_mode | stat.S_IEXEC)
        out = case / "gateway-e2e-run"
        ran = f"documents --out {out}/documents\n" + (f"run --out {out}\n" if cells_ran else "")
        calls = harness.with_name("gateway-e2e.calls")
        for advisory in (False, True):
            label = (documents, verification, cells, advisory)
            calls.write_text("")
            cargo_calls.write_text("")
            output = case / f"output-{advisory}"
            summary = case / f"summary-{advisory}"
            env = {"CELL_FAILURE_IS_ADVISORY": str(advisory).lower()}
            result = step_run(case, RUN, env, output, summary)
            expected_cargo = (
                "test --locked --profile dev -p gateway-e2e --lib documents::tests -- --ignored\n"
                if documents == 0
                else ""
            )
            assert cargo_calls.read_text() == expected_cargo, label
            assert result.returncode == (0 if advisory and status == 1 else status), label
            assert output.read_text() == f"harness={status}\n", label
            assert calls.read_text() == ran, label
            if status == 0:
                continue
            outcome = "success" if result.returncode == 0 else "failure"
            result = step_run(case, SUMMARY, {"CELLS_OUTCOME": outcome}, output, summary)
            assert result.returncode == 0, label
            lines = summary.read_text().splitlines()
            if status == 1:
                expected = ["### Gateway end-to-end checks", "```text"]
                for title, name, code in (
                    ("Policy documents:", "syntax/a", documents),
                    ("Behaviour cells:", "plans/a", cells),
                ):
                    expected.append(title)
                    if code == 1:
                        expected.extend((f"FAIL {name}", "     - a finding"))
                    expected.append(f"1 cell: {1 - code} passed, {code} failed")
                assert lines == [*expected, "```"], label
                assert "::warning::A gateway end-to-end check failed." in result.stdout, label
            else:
                if documents == 0 and verification != 0:
                    assert lines[-2] == "The real-gateway document tests failed.", label
                else:
                    assert lines[-2] == f"could not run {'plans/a' if cells_ran else 'syntax/a'}", label
                assert result.stdout == "", label
