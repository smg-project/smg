"""Every PR benchmark workflow skips a pull request that edits nothing but comments.

`.github/workflows/_comment-only.yml` gives the verdict, with PR Test's two steps, and each
`benchmark-*.yml` with a pull request trigger reads it. Only the verdict `true` skips. A missing
verdict still runs the benchmarks.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

WORKFLOWS = Path(__file__).resolve().parents[2] / ".github" / "workflows"
BENCHMARKS = sorted(WORKFLOWS.glob("benchmark-*.yml"))
VERDICT = "./.github/workflows/_comment-only.yml"
DEFAULT_RUNNER = "ubuntu-24.04-arm"
HOSTED_X86_RUNNERS = {"ubuntu-latest", "ubuntu-24.04", "ubuntu-26.04"}


def jobs_of(workflow: Path) -> dict[str, dict]:
    return yaml.safe_load(workflow.read_text())["jobs"]


def starts(condition: str, *, verdict: str, cancelled: bool = False, fork: bool = False) -> bool:
    """A job's `if`, read for one run. An unknown name or operator fails the test."""
    python = " ".join(condition.split())
    for name, value in (
        ("!cancelled()", str(not cancelled)),
        ("needs.comment-only.outputs.comment-only", repr(verdict)),
        ("needs.comment-only.outputs.plan", repr("")),
        ("github.repository", repr("someone/smg" if fork else "smg-project/smg")),
        ("vars.SMG_RUN_BENCHMARKS", repr("")),
        ("&&", "and"),
        ("||", "or"),
    ):
        python = python.replace(name, value)
    return eval(python, {"__builtins__": {}})


def test_there_are_benchmark_workflows_to_hold() -> None:
    assert len(BENCHMARKS) >= 12


@pytest.mark.parametrize("workflow", BENCHMARKS, ids=lambda path: path.name)
def test_every_job_of_a_benchmark_waits_for_the_verdict(workflow: Path) -> None:
    if "pull_request" not in yaml.safe_load(workflow.read_text())[True]:
        assert workflow.stem in {
            "benchmark-manual-policy",
            "benchmark-request-processing",
            "benchmark-policy-selection",
            "benchmark-stream-state-machines",
            "benchmark-grand-central-engine",
            "benchmark-policy-store",
            "benchmark-policy-store-journal",
        }
        return
    jobs = jobs_of(workflow)
    verdict = jobs.pop("comment-only")
    assert verdict["uses"] == VERDICT
    gated = {name for name, job in jobs.items() if job.get("needs") == "comment-only"}
    assert gated
    for name in gated:
        # Hosted x86_64 benchmarks take the hosted ARM pool; a benchmark on its own pool
        # passes that pool's label, never queueing on a pool the benchmark does not use.
        job = jobs[name]
        if job.get("uses") == "./.github/workflows/_gateway-benches.yml":
            runners = {
                row["runs-on"] for row in jobs_of(WORKFLOWS / "_gateway-benches.yml").values()
            }
            assert runners and runners <= HOSTED_X86_RUNNERS
            assert verdict.get("with", {}).get("runs-on", DEFAULT_RUNNER) == DEFAULT_RUNNER
        elif job["runs-on"] in HOSTED_X86_RUNNERS:
            assert verdict.get("with", {}).get("runs-on", DEFAULT_RUNNER) == DEFAULT_RUNNER
        else:
            assert verdict.get("with", {}).get("runs-on") == job["runs-on"]
        condition = jobs[name]["if"]
        assert not starts(condition, verdict="true")
        assert starts(condition, verdict="false")
        assert starts(condition, verdict=""), "no verdict (it failed or did not run) measures"
        assert not starts(condition, verdict="false", cancelled=True)
        assert not starts(condition, verdict="false", fork=True)
    # A job behind a gated one reads that job's result. The default, success(), reads every job
    # above it, so a verdict that failed or did not run would skip it after its builds ran.
    for name in jobs.keys() - gated:
        before = jobs[name]["needs"]
        assert before in gated, name
        assert jobs[name]["if"] == f"${{{{ !cancelled() && needs.{before}.result == 'success' }}}}"


def test_the_verdict_is_given_on_pull_requests_alone() -> None:
    """A push to main cancels the run of the push before it, so it measures that one's code."""
    document = yaml.safe_load((WORKFLOWS / "_comment-only.yml").read_text())
    # PyYAML reads the bare key `on` as the boolean true.
    call = document[True]["workflow_call"]
    assert call["outputs"]["comment-only"]["value"] == "${{ jobs.classify.outputs.comment-only }}"
    assert call["inputs"]["runs-on"]["default"] == DEFAULT_RUNNER
    classify = document["jobs"]["classify"]
    assert classify["runs-on"] == "${{ inputs.runs-on }}"
    assert classify["if"].startswith("github.event_name == 'pull_request' && (")
    assert classify["outputs"] == {
        "comment-only": "${{ steps.comment-only.outputs.comment-only }}",
        "plan": "${{ steps.benches.outputs.plan }}",
    }


def test_the_verdicts_steps_are_the_ones_pr_test_runs() -> None:
    shared = ("change-base", "comment-only")
    steps = jobs_of(WORKFLOWS / "_comment-only.yml")["classify"]["steps"][1:3]
    pr_test = jobs_of(WORKFLOWS / "pr-test-rust.yml")["detect-changes"]["steps"]
    assert steps == [step for step in pr_test if step.get("id") in shared]
    assert [step["id"] for step in steps] == list(shared)


def test_the_verdicts_fetch_carries_the_jobs_token() -> None:
    """An anonymous fetch is refused on the cluster pool, and then a benchmark runs."""
    checkout = jobs_of(WORKFLOWS / "_comment-only.yml")["classify"]["steps"][0]
    assert checkout["uses"].startswith("actions/checkout@")
    # Actions reads the input as text, so `false`, `'false'` and `"False"` all switch it off.
    persisted = checkout.get("with", {}).get("persist-credentials", True)
    assert str(persisted).strip().lower() == "true"
