"""Scheduling contracts for `.github/workflows/pr-test-rust.yml` and the model benchmarks.

The model benchmarks (the advisory `benchmarks` and `benchmarks-amd` jobs of
`PR Test (SMG)`, and `nightly-benchmark-amd.yml`) never start by themselves: no
push, pull request, label or schedule runs them, only a manual run that asks for
them. A newer push cancels the superseded run of its pull request or of its
branch, so a branch run that waits for a runner cannot hold the branch's slot
while later pushes are dropped untested; a manual run has a group of its own.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
WORKFLOW = ROOT / ".github" / "workflows" / "pr-test-rust.yml"
CANCEL_WORKFLOW = ROOT / ".github" / "workflows" / "cancel-pr-workflows.yml"
NIGHTLY_BENCHMARK = ROOT / ".github" / "workflows" / "nightly-benchmark-amd.yml"
TOOLING_WORKFLOW = ROOT / ".github" / "workflows" / "ci-tooling-tests.yml"


@pytest.fixture(scope="module")
def workflow() -> dict:
    """Load the parsed `pr-test-rust.yml` workflow document once per module."""
    return yaml.safe_load(WORKFLOW.read_text())


def _triggers(document: dict) -> dict:
    """Return a workflow's `on:` mapping (YAML 1.1 reads the bare key as `True`)."""
    triggers = document.get("on", document.get(True))
    assert isinstance(triggers, dict)
    return triggers


def _eval_gha_bool(
    expr: str,
    *,
    event_name: str,
    benchmarks_input: bool = False,
    cancelled: bool = False,
    needs_results: dict[str, str] | None = None,
    vars_map: dict[str, str] | None = None,
) -> bool:
    """Evaluate a restricted GitHub Actions boolean `if:` expression for unit tests.

    Supports the exact operators and context references used by `benchmarks`,
    `benchmarks-amd` and `summarize-benchmarks`. An expression that names another
    context (a label, a path filter, an output of `detect-changes`) does not
    evaluate: a new way to start the benchmarks has to be added here on purpose.
    """
    needs_results = needs_results or {}
    vars_map = vars_map or {}

    stripped = expr.strip()
    if stripped.startswith("${{") and stripped.endswith("}}"):
        stripped = stripped[3:-2].strip()

    def _contains(haystack: object, needle: object) -> bool:
        return needle in haystack  # type: ignore[operator]

    def _from_json(raw: str) -> object:
        return json.loads(raw)

    # Translate GitHub Actions operators and context paths into a small Python expression.
    py = stripped
    py = py.replace("always()", "True")
    py = py.replace("!cancelled()", str(not cancelled))
    py = py.replace("cancelled()", str(cancelled))
    py = py.replace("&&", " and ")
    py = py.replace("||", " or ")
    py = re.sub(
        r"needs\.([a-z0-9_-]+)\.result",
        lambda m: repr(needs_results.get(m.group(1), "success")),
        py,
    )
    py = re.sub(
        r"vars\.([A-Z0-9_]+)",
        lambda m: repr(vars_map.get(m.group(1), "")),
        py,
    )
    py = py.replace("github.event_name", repr(event_name))
    py = py.replace("inputs.benchmarks", repr(benchmarks_input))

    result = eval(py, {"__builtins__": {}}, {"contains": _contains, "fromJSON": _from_json})
    return bool(result)


def _eval_group(
    expr: str,
    *,
    event_name: str,
    pr_number: int = 0,
    run_id: int = 0,
    ref_name: str = "main",
) -> str:
    """Evaluate the `concurrency.group` template for one event."""
    prefix, opened, rest = expr.partition("${{")
    assert opened and rest.rstrip().endswith("}}"), expr
    py = rest.rstrip()[:-2]
    py = py.replace("&&", " and ").replace("||", " or ")
    py = py.replace("github.event.pull_request.number", repr(pr_number))
    py = py.replace("github.event_name", repr(event_name))
    py = py.replace("github.run_id", repr(run_id))
    py = py.replace("github.ref_name", repr(ref_name))

    def _format(template: str, value: object) -> str:
        return template.replace("{0}", str(value))

    return prefix + str(eval(py, {"__builtins__": {}}, {"format": _format}))


def _assert_only_a_manual_run_can_start(expr: str) -> None:
    """The condition names the manual event and its input, and no label or path filter."""
    assert "github.event_name == 'workflow_dispatch'" in expr, expr
    assert "inputs.benchmarks" in expr, expr
    assert "labels" not in expr, expr
    assert "bench-harness" not in expr, expr


@pytest.mark.parametrize(
    ("event_name", "benchmarks_input", "expected"),
    [
        ("push", False, False),
        ("push", True, False),
        ("pull_request", False, False),
        ("pull_request", True, False),
        ("schedule", True, False),
        ("workflow_dispatch", False, False),
        ("workflow_dispatch", True, True),
    ],
)
def test_benchmarks_job_runs_only_in_a_manual_run_that_asks_for_it(
    workflow: dict,
    event_name: str,
    benchmarks_input: bool,
    expected: bool,
) -> None:
    """`benchmarks` skips every push and pull request, and a manual run that does not ask.

    A manual run takes neither the docs-only nor the version-only shortcut of
    `detect-changes`, so the condition reads neither: whoever asks gets the numbers.
    """
    job = workflow["jobs"]["benchmarks"]
    assert job["continue-on-error"] is True
    expr = job["if"]
    # Without always(), GitHub Actions implicitly requires needs.* to succeed.
    assert "always()" not in expr
    _assert_only_a_manual_run_can_start(expr)
    assert (
        _eval_gha_bool(expr, event_name=event_name, benchmarks_input=benchmarks_input) is expected
    )


@pytest.mark.parametrize(
    ("event_name", "benchmarks_input", "amd_enabled", "expected"),
    [
        ("workflow_dispatch", True, True, True),
        ("workflow_dispatch", False, True, False),
        ("workflow_dispatch", True, False, False),
        ("pull_request", True, True, False),
        ("push", True, True, False),
        ("schedule", True, True, False),
    ],
)
def test_benchmarks_amd_job_runs_only_in_a_manual_run_with_the_amd_vars(
    workflow: dict,
    event_name: str,
    benchmarks_input: bool,
    amd_enabled: bool,
    expected: bool,
) -> None:
    """`benchmarks-amd` requires the AMD repo vars and a manual run that asks for it."""
    job = workflow["jobs"]["benchmarks-amd"]
    assert job["continue-on-error"] is True
    _assert_only_a_manual_run_can_start(job["if"])
    flag = "true" if amd_enabled else "false"
    vars_map = {
        "SMG_RUN_AMD_LEGS": flag,
        "SMG_RUN_AMD_PR_BENCHMARK": flag,
    }
    assert (
        _eval_gha_bool(
            job["if"],
            event_name=event_name,
            benchmarks_input=benchmarks_input,
            needs_results={"build-wheel": "success", "detect-changes": "success"},
            vars_map=vars_map,
        )
        is expected
    )


def test_the_benchmarks_input_is_off_unless_a_manual_run_sets_it(workflow: dict) -> None:
    """The input of a manual run that starts the model benchmarks defaults to off."""
    spec = _triggers(workflow)["workflow_dispatch"]["inputs"]["benchmarks"]
    assert spec["type"] == "boolean"
    assert spec["default"] is False


def test_the_nightly_model_benchmark_starts_by_hand_alone() -> None:
    """`nightly-benchmark-amd.yml` has no trigger but a manual run: no schedule."""
    triggers = _triggers(yaml.safe_load(NIGHTLY_BENCHMARK.read_text()))
    assert set(triggers) == {"workflow_dispatch"}


def test_a_change_of_either_benchmark_workflow_runs_this_suite() -> None:
    """The CPU tooling workflow, which runs this suite, starts on a change of both files."""
    paths = _triggers(yaml.safe_load(TOOLING_WORKFLOW.read_text()))["pull_request"]["paths"]
    for guarded in (WORKFLOW, NIGHTLY_BENCHMARK):
        assert guarded.relative_to(ROOT).as_posix() in paths, guarded.name


def test_pull_request_trigger_omits_labeled_to_avoid_cancellation_storms(workflow: dict) -> None:
    """Omitting `labeled` keeps labeler.yml and manual labels from cancelling active PR runs."""
    pr_types = _triggers(workflow)["pull_request"]["types"]
    assert "labeled" not in pr_types
    assert set(pr_types) == {"opened", "synchronize", "reopened"}


def test_summarize_benchmarks_and_finish_handle_skipped_benchmarks(workflow: dict) -> None:
    """Skipping `benchmarks` cleanly skips `summarize-benchmarks` and never blocks `finish`."""
    summarize = workflow["jobs"]["summarize-benchmarks"]
    assert summarize["needs"] == ["benchmarks"]
    assert (
        _eval_gha_bool(
            summarize["if"], event_name="pull_request", needs_results={"benchmarks": "skipped"}
        )
        is False
    )
    assert (
        _eval_gha_bool(
            summarize["if"], event_name="pull_request", needs_results={"benchmarks": "cancelled"}
        )
        is False
    )
    assert (
        _eval_gha_bool(
            summarize["if"], event_name="pull_request", needs_results={"benchmarks": "success"}
        )
        is True
    )
    assert (
        _eval_gha_bool(
            summarize["if"], event_name="pull_request", needs_results={"benchmarks": "failure"}
        )
        is True
    )

    finish_needs = set(workflow["jobs"]["finish"]["needs"])
    assert "benchmarks" not in finish_needs
    assert "benchmarks-amd" not in finish_needs


def test_a_newer_push_cancels_the_superseded_run_and_a_manual_run_stands_alone(
    workflow: dict,
) -> None:
    """One group per pull request, per branch and per manual run; the newest run of a group wins."""
    concurrency = workflow["concurrency"]
    # A literal `true`: a branch run is cancelled by the next push like a pull request's.
    assert concurrency["cancel-in-progress"] is True

    group = concurrency["group"]
    assert _eval_group(group, event_name="pull_request", pr_number=7) == "gateway-tests-pr-7"
    assert _eval_group(group, event_name="push", ref_name="main") == "gateway-tests-main"
    assert (
        _eval_group(group, event_name="push", ref_name="release/1.2") == "gateway-tests-release/1.2"
    )
    # A manual run shares no group with its branch: a push neither cancels it nor is cancelled by it.
    manual = _eval_group(group, event_name="workflow_dispatch", run_id=11, ref_name="main")
    assert manual == "gateway-tests-manual-11"
    other = _eval_group(group, event_name="workflow_dispatch", run_id=12, ref_name="main")
    assert other != manual

    cancel_doc = yaml.safe_load(CANCEL_WORKFLOW.read_text())
    entries = cancel_doc["jobs"]["cancel"]["strategy"]["matrix"]["include"]
    pr_test_entry = next(e for e in entries if e["workflow"] == workflow["name"])
    assert pr_test_entry["group"] == "gateway-tests-pr-{0}"
    assert "format('pr-{0}', github.event.pull_request.number)" in group
