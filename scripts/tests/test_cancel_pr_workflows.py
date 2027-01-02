"""cancel-pr-workflows.yml cancels a closed pull request's active workflow runs.

Internal pull requests cancel head-branch runs via the Actions API and review
groups on ARM64; fork pull requests enter each workflow's concurrency group on
ARM64, and every matrix row is checked against the workflow it names.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
WORKFLOW_DIR = ROOT / ".github" / "workflows"
CANCELLER = WORKFLOW_DIR / "cancel-pr-workflows.yml"
NUMBER = "4242"


def load(path: Path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def triggers(doc: dict) -> dict:
    # PyYAML reads the key `on` as the boolean True
    on = doc.get(True, doc.get("on"))
    if isinstance(on, str):
        return {on: None}
    if isinstance(on, list):
        return dict.fromkeys(on)
    return on or {}


def review_rows() -> list[dict]:
    return load(CANCELLER)["jobs"]["cancel-reviews"]["strategy"]["matrix"]["include"]


def fork_rows() -> list[dict]:
    return load(CANCELLER)["jobs"]["cancel"]["strategy"]["matrix"]["include"]


def rows() -> list[dict]:
    return [*review_rows(), *fork_rows()]


def by_name() -> dict[str, dict]:
    return {
        doc["name"]: doc
        for doc in (load(path) for path in sorted(WORKFLOW_DIR.glob("*.yml")))
        if "name" in doc
    }


def groups(doc: dict) -> list[str]:
    """The concurrency group expressions of a workflow: its own and its jobs'."""
    found = []
    for holder in [doc, *(doc.get("jobs") or {}).values()]:
        concurrency = holder.get("concurrency") if isinstance(holder, dict) else None
        if isinstance(concurrency, dict):
            found.append(str(concurrency["group"]))
        elif concurrency:
            found.append(str(concurrency))
    return found


def as_pull_request(expression: str) -> set[str]:
    """Every group name the expression can give a pull request numbered NUMBER.

    The expressions here are literal text around `${{ ... }}` parts. A part is
    the number itself, the merge ref, or a chain of `&&`/`||` whose branches end
    in a `format('<text>-{0}', <number>)`; each of those is a candidate, since
    which branch wins depends on the event.
    """
    parts = re.split(r"(\$\{\{.*?\}\})", " ".join(expression.split()), flags=re.S)
    results = {""}
    for part in parts:
        if not part.startswith("${{"):
            results = {prefix + part for prefix in results}
            continue
        choices = {f.replace("{0}", NUMBER) for f in re.findall(r"format\('([^']*)'", part)}
        if "pull_request.number" in part or "issue.number" in part:
            choices.add(NUMBER)
        if "github.ref" in part and "ref_name" not in part:
            choices.add(f"refs/pull/{NUMBER}/merge")
        results = {prefix + choice for prefix in results for choice in choices}
    return results


@pytest.mark.parametrize("row", rows(), ids=lambda row: row["workflow"])
def test_a_row_names_a_pull_request_workflow_and_a_group_it_holds(row):
    workflows = by_name()
    assert row["workflow"] in workflows, "no workflow has this name"
    doc = workflows[row["workflow"]]
    assert "pull_request" in triggers(doc)
    wanted = row["group"].replace("{0}", NUMBER)
    held = set().union(*(as_pull_request(group) for group in groups(doc)))
    assert wanted in held, f"{row['workflow']} holds {sorted(held)}"


def test_the_workflows_seen_running_past_a_merge_are_cancelled():
    fork_listed = {row["workflow"]: row["group"] for row in fork_rows()}
    review_listed = {row["workflow"]: row["group"] for row in review_rows()}
    assert fork_listed["PR Grand Central Image"] == "pr-grand-central-image-{0}"
    assert fork_listed["E2E Discovery"] == "e2e-discovery-pr-{0}"
    assert review_listed == {
        "Claude Code Review": "claude-review-{0}",
        "Codex Code Review": "codex-review-{0}",
    }
    assert not (set(fork_listed) & set(review_listed))


def test_e2e_discovery_cancels_only_a_pull_request_run():
    concurrency = load(WORKFLOW_DIR / "e2e-discovery.yml")["concurrency"]
    # the weekly and the manual run each have a group of their own
    assert "format('run-{0}', github.run_id)" in concurrency["group"]
    assert concurrency["cancel-in-progress"] == "${{ github.event_name == 'pull_request' }}"


def test_internal_pull_requests_cancel_runs_in_one_arm64_job():
    doc = load(CANCELLER)
    assert doc["permissions"] == {}
    job = doc["jobs"]["cancel-runs"]
    assert job["if"] == "github.event.pull_request.head.repo.full_name == github.repository"
    assert job["runs-on"] == "ubuntu-24.04-arm"
    assert job["outputs"] == {"closed": "${{ steps.cancel.outputs.closed }}"}
    assert job["permissions"] == {"actions": "write", "contents": "read", "pull-requests": "read"}
    checkout, script = job["steps"]
    assert checkout["with"] == {
        "sparse-checkout": "scripts/cancel_pr_workflows.cjs",
        "sparse-checkout-cone-mode": False,
        "persist-credentials": False,
    }
    assert script["id"] == "cancel" and script["with"]["retries"] == 3
    assert "409" in str(script["with"]["retry-exempt-status-codes"])
    assert "require('./scripts/cancel_pr_workflows.cjs')" in script["with"]["script"]
    group_concurrency = {
        "group": "${{ format(matrix.group, github.event.pull_request.number) }}",
        "cancel-in-progress": True,
    }
    reviews = doc["jobs"]["cancel-reviews"]
    assert reviews["needs"] == "cancel-runs"
    assert (
        reviews["if"]
        == "${{ always() && !cancelled() && needs.cancel-runs.outputs.closed == 'true' }}"
    )
    assert "permissions" not in reviews and reviews["concurrency"] == group_concurrency
    jobs = doc["jobs"]
    assert set(jobs) == {"cancel-runs", "cancel-reviews", "cancel"}
    fallback = jobs["cancel"]
    assert fallback["if"] == "github.event.pull_request.head.repo.full_name != github.repository"
    assert "permissions" not in fallback and fallback["concurrency"] == group_concurrency
    assert all(j["runs-on"] == "ubuntu-24.04-arm" for j in jobs.values())


def test_the_canceller_and_its_workflows_start_the_tooling_tests():
    paths = triggers(load(WORKFLOW_DIR / "ci-tooling-tests.yml"))["pull_request"]["paths"]
    for name in ("cancel-pr-workflows.yml", "e2e-discovery.yml", "pr-grand-central-image.yml"):
        assert f".github/workflows/{name}" in paths
