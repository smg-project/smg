"""Scheduling contracts for `.github/workflows/pr-test-rust.yml` and the model benchmarks.

The model benchmarks (the advisory `benchmarks` and `benchmarks-amd` jobs of
`PR Test (SMG)`, and `nightly-benchmark-amd.yml`) never start by themselves: no
push, pull request, label or schedule runs them, only a manual run that asks for
them. `PR Test (SMG)` triggers on `pull_request` (`main`, `release/**`), `push`
(`main`, `release/**`), `schedule` (every 6h on `main`), and `workflow_dispatch`.
Pull requests and `release/**` pushes cancel superseded runs in their group.
Pushes to `main` run CPU checks only (every Rust shard, no GPU or E2E lane) in
their own group (`gateway-tests-main`) with `cancel-in-progress: false`, while
scheduled `main` runs keep `gateway-tests-schedule-main` with
`cancel-in-progress: false` for the 6-hour full sweep, and a manual run has a
group of its own.
"""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
WORKFLOW = ROOT / ".github" / "workflows" / "pr-test-rust.yml"
CANCEL_WORKFLOW = ROOT / ".github" / "workflows" / "cancel-pr-workflows.yml"
NIGHTLY_BENCHMARK = ROOT / ".github" / "workflows" / "nightly-benchmark-amd.yml"
NIGHTLY_PD = ROOT / ".github" / "workflows" / "nightly-pd.yml"
SETUP_RUST_ACTION = ROOT / ".github" / "actions" / "setup-rust" / "action.yml"
TOOLING_WORKFLOW = ROOT / ".github" / "workflows" / "ci-tooling-tests.yml"
# The jobs that take seconds and that a pull request waits for, by workflow.
SHORT_CHECKS = {
    "api-review-approval.yml": ("resolve", "review"),
    "api-review-events.yml": ("event",),
    "fork-pr-policy.yml": ("enforce", "refresh-api-review"),
    "labeler.yml": ("labeler",),
    "pr-naming-check.yml": ("branch-naming", "pr-validation"),
    "pr-test-rust.yml": ("detect-changes", "finish", "summarize-benchmarks"),
    "shared-amd-scheduling-check.yml": ("effective-configuration",),
}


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
    ref_name: str = "main",
    benchmarks_input: bool = False,
    cancelled: bool = False,
    needs_results: dict[str, str] | None = None,
    needs_outputs: dict[str, dict[str, str]] | None = None,
    pr_labels: list[str] | None = None,
    vars_map: dict[str, str] | None = None,
) -> bool:
    """Evaluate a restricted GitHub Actions boolean `if:` expression for unit tests.

    Supports the exact operators and context references used by `benchmarks`,
    `benchmarks-amd`, `summarize-benchmarks`, `concurrency.cancel-in-progress`,
    and the non-PR test/lint/audit job guards. An expression that names another
    context (a label, a path filter, an output of `detect-changes`) does not
    evaluate: a new way to start the benchmarks has to be added here on purpose.
    """
    needs_results = needs_results or {}
    needs_outputs = needs_outputs or {}
    pr_labels = pr_labels or []
    vars_map = vars_map or {}

    stripped = expr.strip()
    if stripped.startswith("${{") and stripped.endswith("}}"):
        stripped = stripped[3:-2].strip()

    def _contains(haystack: object, needle: object) -> bool:
        return needle in haystack  # type: ignore[operator]

    def _from_json(raw: str) -> object:
        return json.loads(raw)

    # Translate GitHub Actions operators and context paths into a small Python expression.
    py = " ".join(stripped.split())
    py = py.replace("always()", "True")
    py = py.replace("!cancelled()", str(not cancelled))
    py = py.replace("cancelled()", str(cancelled))
    py = py.replace("&&", " and ")
    py = py.replace("||", " or ")
    py = re.sub(
        r"needs\.([a-z0-9_-]+)\.outputs\.([a-z0-9_-]+)",
        lambda m: repr(needs_outputs.get(m.group(1), {}).get(m.group(2), "")),
        py,
    )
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
    py = py.replace("github.event.pull_request.labels.*.name", repr(pr_labels))
    py = py.replace("github.event_name", repr(event_name))
    py = py.replace("github.ref_name", repr(ref_name))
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


def test_a_change_of_any_guarded_workflow_or_action_runs_this_suite() -> None:
    """The CPU tooling workflow runs this suite whenever any file it inspects changes."""
    paths = _triggers(yaml.safe_load(TOOLING_WORKFLOW.read_text()))["pull_request"]["paths"]
    for guarded in (
        WORKFLOW,
        NIGHTLY_BENCHMARK,
        NIGHTLY_PD,
        SETUP_RUST_ACTION,
        *(WORKFLOW.parent / name for name in SHORT_CHECKS),
    ):
        assert guarded.relative_to(ROOT).as_posix() in paths, guarded.name


@pytest.mark.parametrize("name", SHORT_CHECKS)
def test_no_short_check_queues_behind_a_benchmark_workflow(name: str) -> None:
    """Jobs queue per label, and the `benchmark-*` workflows hold theirs for up to two hours."""
    jobs = yaml.safe_load((WORKFLOW.parent / name).read_text())["jobs"]
    for job_name in SHORT_CHECKS[name]:
        assert jobs[job_name]["runs-on"] == "ubuntu-24.04", job_name
    for job_name, job in jobs.items():
        assert "ubuntu-latest" not in str(job.get("runs-on")), job_name


def test_the_rust_lint_and_test_jobs_build_without_the_rust_cache(workflow: dict) -> None:
    """`rust-lint` and `rust-tests` leave the Rust cache step out, and nothing warms an entry.

    Their shared entry took each job longer to restore than it saved in compile
    time, and on main the first shard to finish saved a fragment under the exact
    key that no later job replaced.
    """
    for job_name in ("rust-lint", "rust-tests"):
        setup_rust = next(
            step for step in workflow["jobs"][job_name]["steps"] if step.get("name") == "Setup Rust"
        )
        assert setup_rust["with"] == {"cache": "false"}, job_name
    assert not (ROOT / ".github" / "workflows" / "rust-cache-warmer.yml").exists()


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


def _cron_field_values(expr: str, *, limit: int) -> list[int]:
    """Expand a simple numeric cron field (`N`, `a,b`, `*/step`) into sorted ints."""
    if expr.startswith("*/"):
        step = int(expr[2:])
        return list(range(0, limit, step))
    return sorted(int(part) for part in expr.split(","))


def _cron_fire_minutes(cron: str) -> list[int]:
    """Return minute-of-day offsets (0..1439) for a daily `M H * * *` schedule."""
    minute_expr, hour_expr, dom, month, dow = cron.split()
    assert (dom, month, dow) == ("*", "*", "*"), cron
    minutes = _cron_field_values(minute_expr, limit=60)
    hours = _cron_field_values(hour_expr, limit=24)
    return [hour * 60 + minute for hour in hours for minute in minutes]


def test_main_and_release_branches_trigger_on_push_with_schedule_kept(
    workflow: dict,
) -> None:
    """`push` covers `main` and `release/**`; `main` also keeps its staggered 6h schedule."""
    triggers = _triggers(workflow)
    assert triggers["push"]["branches"] == ["main", "release/**"]
    assert triggers["push"]["paths-ignore"] == ["*.md"]
    assert triggers["pull_request"]["branches"] == ["main", "release/**"]

    schedules = triggers["schedule"]
    assert len(schedules) == 1
    cron = schedules[0]["cron"]
    minute, hour, dom, month, dow = cron.split()
    assert (dom, month, dow) == ("*", "*", "*")
    assert minute not in {"0", "30"}
    assert hour == "5,11,17,23"

    # Staggered at least 15 minutes from every nightly-pd fire time.
    main_slots = _cron_fire_minutes(cron)
    nightly_pd_crons = [
        entry["cron"] for entry in _triggers(yaml.safe_load(NIGHTLY_PD.read_text()))["schedule"]
    ]
    other_slots = [slot for other in nightly_pd_crons for slot in _cron_fire_minutes(other)]
    for main_slot in main_slots:
        for other_slot in other_slots:
            gap = abs(main_slot - other_slot)
            wrap_gap = min(gap, 1440 - gap)
            assert wrap_gap >= 15, (
                f"scheduled slot {main_slot // 60:02d}:{main_slot % 60:02d} collides with "
                f"{other_slot // 60:02d}:{other_slot % 60:02d}"
            )


def test_concurrency_groups_isolate_main_pushes_schedule_prs_releases_and_manuals(
    workflow: dict,
) -> None:
    """`main` pushes and schedules each have a non-cancelling group; PRs, releases, and manuals stay unchanged."""
    concurrency = workflow["concurrency"]
    cancel_expr = concurrency["cancel-in-progress"]
    assert _eval_gha_bool(cancel_expr, event_name="pull_request", ref_name="7/merge") is True
    for rel_branch in ("release/1.2", "release/1.18", "release/2.0"):
        assert _eval_gha_bool(cancel_expr, event_name="push", ref_name=rel_branch) is True
    assert _eval_gha_bool(cancel_expr, event_name="push", ref_name="main") is False
    assert _eval_gha_bool(cancel_expr, event_name="schedule", ref_name="main") is False
    assert _eval_gha_bool(cancel_expr, event_name="workflow_dispatch", ref_name="main") is True
    assert (
        _eval_gha_bool(cancel_expr, event_name="workflow_dispatch", ref_name="release/1.2") is True
    )

    group = concurrency["group"]
    assert _eval_group(group, event_name="pull_request", pr_number=7) == "gateway-tests-pr-7"
    assert (
        _eval_group(group, event_name="push", ref_name="release/1.2") == "gateway-tests-release/1.2"
    )
    main_push = _eval_group(group, event_name="push", ref_name="main")
    sched = _eval_group(group, event_name="schedule", ref_name="main")
    assert main_push == "gateway-tests-main"
    assert sched == "gateway-tests-schedule-main"
    assert main_push != sched
    # A manual run shares no group with its branch or the scheduled sweep.
    manual = _eval_group(group, event_name="workflow_dispatch", run_id=11, ref_name="main")
    assert manual == "gateway-tests-manual-11"
    other = _eval_group(group, event_name="workflow_dispatch", run_id=12, ref_name="main")
    assert other != manual
    assert manual != sched
    assert manual != main_push

    cancel_doc = yaml.safe_load(CANCEL_WORKFLOW.read_text())
    entries = cancel_doc["jobs"]["cancel"]["strategy"]["matrix"]["include"]
    pr_test_entry = next(e for e in entries if e["workflow"] == workflow["name"])
    assert pr_test_entry["group"] == "gateway-tests-pr-{0}"
    assert "format('pr-{0}', github.event.pull_request.number)" in group


def test_scheduled_main_runs_keep_full_coverage_and_cache_saving(
    workflow: dict, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`schedule` skips the PR path filter, selects every shard and E2E lane, and saves `main` caches."""
    jobs = workflow["jobs"]
    detect = jobs["detect-changes"]
    filter_step = next(
        s for s in detect["steps"] if str(s.get("uses", "")).startswith("dorny/paths-filter")
    )
    assert filter_step["if"] == "github.event_name == 'pull_request'"

    lanes_step = next(s for s in detect["steps"] if s.get("id") == "lanes")
    outputs_file = tmp_path / "lanes-outputs"
    for key, value in {
        "PULL_REQUEST": "false",
        "FORCE_FULL": "false",
        "CHANGED_FILES": "",
        "DOCS": "",
        "NON_DOCS": "",
        "TESTS": "",
        "CARD_TIER_FROM": "",
        "GITHUB_OUTPUT": str(outputs_file),
    }.items():
        monkeypatch.setenv(key, value)
    lanes_script = lanes_step["run"].split("python3 - <<'EOF'\n", 1)[1].rsplit("\nEOF", 1)[0]
    exec(compile(lanes_script, str(WORKFLOW), "exec"), {})
    decisions = dict(line.split("=", 1) for line in outputs_file.read_text().splitlines())
    assert decisions["docs-only"] == "false"
    assert all(value == "false" for key, value in decisions.items() if key.startswith("skip-")), (
        decisions
    )

    rust_shards_step = next(s for s in detect["steps"] if s.get("id") == "rust-shards")
    assert _eval_gha_bool(rust_shards_step["env"]["EVERY_SHARD"], event_name="push") is True
    assert _eval_gha_bool(rust_shards_step["env"]["EVERY_SHARD"], event_name="schedule") is True
    assert (
        _eval_gha_bool(rust_shards_step["env"]["EVERY_SHARD"], event_name="pull_request") is False
    )

    # Non-PR CPU jobs still gate on `github.event_name != 'pull_request'` when filter is skipped.
    for job_name in ("rust-lint", "rust-aarch64", "cargo-audit"):
        assert "github.event_name != 'pull_request'" in jobs[job_name]["if"], job_name

    # Scheduled runs on `main` keep `github.ref == 'refs/heads/main'` for cache saving.
    setup_rust = yaml.safe_load(SETUP_RUST_ACTION.read_text())
    rust_cache_step = next(
        s
        for s in setup_rust["runs"]["steps"]
        if str(s.get("uses", "")).startswith("Swatinem/rust-cache")
    )
    assert rust_cache_step["with"]["save-if"] == "${{ github.ref == 'refs/heads/main' }}"
    save_tokenizers = next(
        s for s in jobs["e2e-cpu-mock"]["steps"] if s.get("name") == "Save the tokenizer files"
    )
    assert "github.ref == 'refs/heads/main'" in save_tokenizers["if"]


def test_push_to_main_runs_all_cpu_jobs_and_skips_every_gpu_and_e2e_lane(
    workflow: dict, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A `push` to `main` runs CPU checks and Rust shards, skips all GPU/E2E lanes, and keeps other events as before."""
    jobs = workflow["jobs"]
    detect_steps = {s.get("id") or s.get("name"): s for s in jobs["detect-changes"]["steps"]}

    # `lanes` outputs skip-<area>=true for every area on push to main, and false on other non-PR runs.
    lanes_script = (
        detect_steps["lanes"]["run"].split("python3 - <<'EOF'\n", 1)[1].rsplit("\nEOF", 1)[0]
    )
    assert (
        detect_steps["lanes"]["env"]["MAIN_PUSH"]
        == "${{ github.event_name == 'push' && github.ref_name == 'main' }}"
    )
    for main_push_flag, expected_skip in (("true", "true"), ("false", "false")):
        outputs_file = tmp_path / f"lanes-{main_push_flag}"
        for key, value in {
            "PULL_REQUEST": "false",
            "MAIN_PUSH": main_push_flag,
            "FORCE_FULL": "false",
            "CHANGED_FILES": "",
            "DOCS": "",
            "NON_DOCS": "",
            "TESTS": "",
            "CARD_TIER_FROM": "",
            "COMMENT_ONLY": "false",
            "GITHUB_OUTPUT": str(outputs_file),
        }.items():
            monkeypatch.setenv(key, value)
        exec(compile(lanes_script, str(WORKFLOW), "exec"), {})
        decisions = dict(line.split("=", 1) for line in outputs_file.read_text().splitlines())
        assert decisions["docs-only"] == "false"
        assert all(
            value == expected_skip for key, value in decisions.items() if key.startswith("skip-")
        ), (main_push_flag, decisions)

    # Non-E2E steps skipped on push to main still run on schedule, release push, PR, and dispatch.
    for step_id in ("tokenspeed-image", "version-only"):
        step_if = detect_steps[step_id]["if"]
        assert _eval_gha_bool(step_if, event_name="push", ref_name="main") is False, step_id
        for event, ref in (
            ("pull_request", "7/merge"),
            ("push", "release/1.2"),
            ("push", "release/2.0"),
            ("schedule", "main"),
            ("workflow_dispatch", "main"),
        ):
            assert _eval_gha_bool(step_if, event_name=event, ref_name=ref) is True, (
                step_id,
                event,
                ref,
            )

    # Job-level gating across all 34 jobs.
    e2e_jobs = {name for name in jobs if name.startswith("e2e-") or name == "gateway-cells"}
    bench_jobs = {"benchmarks", "benchmarks-amd", "summarize-benchmarks"}
    cpu_jobs = set(jobs) - e2e_jobs - bench_jobs
    assert len(e2e_jobs) == 20 and len(cpu_jobs) == 11

    # Real shard matrix emitted for a non-PR run (all 13 shards).
    shards_raw = subprocess.run(
        ["bash", str(ROOT / "scripts" / "ci_rust_tests.sh"), "matrix", "", "true"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    assert len(json.loads(shards_raw)) == 13
    # dorny/paths-filter is skipped on non-PR runs, so its outputs are empty strings there.
    non_pr_skip_outputs = {
        "detect-changes": {
            "docs-only": "false",
            "rust-ci": "",
            "rust-shards": shards_raw,
            "dependencies": "",
            "gateway-cells": "",
            "skip-chat-one-engine": "true",
            "skip-chat-completions": "true",
            "skip-completions": "true",
            "skip-embeddings": "true",
            "skip-realtime": "true",
            "skip-agentic": "true",
            "skip-vendor": "true",
        }
    }
    non_pr_full_outputs = {
        "detect-changes": {
            **non_pr_skip_outputs["detect-changes"],
            **{k: "false" for k in non_pr_skip_outputs["detect-changes"] if k.startswith("skip-")},
        }
    }
    pr_matching_outputs = {
        "detect-changes": {
            **non_pr_full_outputs["detect-changes"],
            "rust-ci": "true",
            "dependencies": "true",
            "gateway-cells": "true",
        }
    }
    amd_vars = {"SMG_RUN_AMD_LEGS": "true", "SMG_RUN_AMD_ON_PRS": "true"}

    # Push to main: every CPU job runs, every E2E/GPU job skips (even if detect-changes failed).
    for name in cpu_jobs:
        job_if = jobs[name].get("if")
        if job_if:
            assert (
                _eval_gha_bool(
                    job_if,
                    event_name="push",
                    ref_name="main",
                    needs_outputs=non_pr_skip_outputs,
                    vars_map=amd_vars,
                )
                is True
            ), name
    for name in e2e_jobs:
        job_if = jobs[name]["if"]
        assert (
            _eval_gha_bool(
                job_if,
                event_name="push",
                ref_name="main",
                needs_outputs=non_pr_skip_outputs,
                vars_map=amd_vars,
            )
            is False
        ), name
        # Fail-closed: even with empty outputs (detect-changes crashed), no E2E/GPU lane starts.
        assert (
            _eval_gha_bool(
                job_if,
                event_name="push",
                ref_name="main",
                needs_results={"detect-changes": "failure"},
                needs_outputs={},
                vars_map=amd_vars,
            )
            is False
        ), name

    # When detect-changes fails, gated Rust CPU jobs skip on push to main (and finish catches it).
    for name in ("rust-lint", "rust-tests", "cargo-audit", "rust-aarch64"):
        assert (
            _eval_gha_bool(
                jobs[name]["if"],
                event_name="push",
                ref_name="main",
                needs_results={"detect-changes": "failure"},
                needs_outputs={},
                vars_map=amd_vars,
            )
            is False
        ), name

    # Schedule, release push, dispatch, and matching PR: every CPU and E2E/GPU job still runs
    # when its prerequisites succeed, and second-stage GPU jobs skip when their 1-GPU prerequisite fails.
    for event, ref, outputs in (
        ("schedule", "main", non_pr_full_outputs),
        ("push", "release/1.2", non_pr_full_outputs),
        ("push", "release/2.0", non_pr_full_outputs),
        ("workflow_dispatch", "main", non_pr_full_outputs),
        ("pull_request", "7/merge", pr_matching_outputs),
    ):
        for name in cpu_jobs | e2e_jobs:
            job_if = jobs[name].get("if")
            if not job_if:
                continue
            raw_needs = jobs[name].get("needs", [])
            dep_list = [raw_needs] if isinstance(raw_needs, str) else list(raw_needs)
            all_ok = dict.fromkeys(dep_list, "success")
            assert (
                _eval_gha_bool(
                    job_if,
                    event_name=event,
                    ref_name=ref,
                    needs_results=all_ok,
                    needs_outputs=outputs,
                    vars_map=amd_vars,
                )
                is True
            ), (event, ref, name)
            for dep in dep_list:
                if dep != "detect-changes" and name != "finish":
                    failed_dep = {**all_ok, dep: "failure"}
                    assert (
                        _eval_gha_bool(
                            job_if,
                            event_name=event,
                            ref_name=ref,
                            needs_results=failed_dep,
                            needs_outputs=outputs,
                            vars_map=amd_vars,
                        )
                        is False
                    ), (event, ref, name, dep)


def test_every_pull_request_event_reference_is_guarded_for_push_runs(workflow: dict) -> None:
    """No `github.event.pull_request` expression can fail or post on a `push` run."""
    non_comment = [
        (lineno, line.strip())
        for lineno, line in enumerate(WORKFLOW.read_text().splitlines(), 1)
        if not line.lstrip().startswith("#")
    ]
    raw_lines = [(ln, text) for ln, text in non_comment if "github.event.pull_request" in text]
    assert len(raw_lines) == 8, raw_lines
    ref_lines = [
        (ln, text)
        for ln, text in non_comment
        if "github.head_ref" in text or "github.base_ref" in text
    ]
    assert ref_lines == [], ref_lines

    assert workflow["concurrency"]["group"].startswith(
        "gateway-tests-${{ github.event_name == 'pull_request' && "
    )

    comment_step = next(
        s
        for s in workflow["jobs"]["pre-commit"]["steps"]
        if s.get("name") == "Check the amount of Rust comments"
    )
    assert comment_step["if"] == "github.event_name == 'pull_request'"

    detect_steps = {
        s.get("id") or s.get("name"): s for s in workflow["jobs"]["detect-changes"]["steps"]
    }
    assert "scripts/ci_change_base.sh" in detect_steps["change-base"]["run"]
    for step_id in ("comment-only", "version-only", "lanes"):
        expr = detect_steps[step_id]["env"]["FORCE_FULL"]
        for event, ref in (
            ("push", "main"),
            ("push", "release/1.2"),
            ("push", "release/2.0"),
            ("schedule", "main"),
            ("workflow_dispatch", "main"),
        ):
            assert (
                _eval_gha_bool(expr, event_name=event, ref_name=ref, pr_labels=["ci:full"]) is False
            ), (step_id, event, ref)
        assert (
            _eval_gha_bool(expr, event_name="pull_request", ref_name="7/merge", pr_labels=[])
            is False
        ), step_id
        assert (
            _eval_gha_bool(
                expr, event_name="pull_request", ref_name="7/merge", pr_labels=["ci:full"]
            )
            is True
        ), step_id

    cells_if = workflow["jobs"]["gateway-cells"]["if"]
    assert (
        _eval_gha_bool(
            cells_if,
            event_name="push",
            ref_name="main",
            needs_results={"detect-changes": "success"},
            pr_labels=["ci:full"],
        )
        is False
    )
    for rel_branch in ("release/1.2", "release/2.0"):
        assert (
            _eval_gha_bool(
                cells_if,
                event_name="push",
                ref_name=rel_branch,
                needs_results={"detect-changes": "success"},
                pr_labels=[],
            )
            is True
        ), rel_branch
    assert (
        _eval_gha_bool(
            cells_if,
            event_name="pull_request",
            ref_name="7/merge",
            needs_results={"detect-changes": "success"},
            needs_outputs={"detect-changes": {"gateway-cells": "false"}},
            pr_labels=[],
        )
        is False
    )
    assert (
        _eval_gha_bool(
            cells_if,
            event_name="pull_request",
            ref_name="7/merge",
            needs_results={"detect-changes": "success"},
            needs_outputs={"detect-changes": {"gateway-cells": "false"}},
            pr_labels=["ci:full"],
        )
        is True
    )
