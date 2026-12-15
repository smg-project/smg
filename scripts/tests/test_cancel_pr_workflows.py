"""cancel-pr-workflows.yml cancels a closed pull request's runs by their groups.

Each row of its matrix names a workflow and the concurrency group that
workflow's run of a pull request holds; a job of the canceller enters the group
and so cancels the run. A row whose name or group no workflow has cancels
nothing and reads as coverage, so every row is checked against the workflow it
names: the name exists, the workflow runs on pull requests, and a group of it
(the workflow's own or a job's) takes the row's form for a pull request.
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


def rows() -> list[dict]:
    return load(CANCELLER)["jobs"]["cancel"]["strategy"]["matrix"]["include"]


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
    listed = {row["workflow"]: row["group"] for row in rows()}
    assert listed["PR Grand Central Image"] == "pr-grand-central-image-{0}"
    assert listed["E2E Discovery"] == "e2e-discovery-pr-{0}"
    assert listed["Codex Code Review"] == "codex-review-{0}"


def test_e2e_discovery_cancels_only_a_pull_request_run():
    concurrency = load(WORKFLOW_DIR / "e2e-discovery.yml")["concurrency"]
    # the weekly and the manual run each have a group of their own
    assert "format('run-{0}', github.run_id)" in concurrency["group"]
    assert concurrency["cancel-in-progress"] == "${{ github.event_name == 'pull_request' }}"


def test_the_canceller_and_its_workflows_start_the_tooling_tests():
    paths = triggers(load(WORKFLOW_DIR / "ci-tooling-tests.yml"))["pull_request"]["paths"]
    for name in ("cancel-pr-workflows.yml", "e2e-discovery.yml", "pr-grand-central-image.yml"):
        assert f".github/workflows/{name}" in paths
