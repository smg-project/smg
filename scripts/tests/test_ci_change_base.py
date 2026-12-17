"""Tests for scripts/ci_change_base.sh and the detect-changes steps that read it.

A pull request's checkout is built here as the runner has it: a clone of depth 1 at a merge commit,
made after another change landed on the base branch. Nothing here touches the real repository.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = ("ci_change_base.sh", "ci_comments_only.py")
WORKFLOW = ROOT / ".github" / "workflows" / "pr-test-rust.yml"
ENV = {
    **os.environ,
    "GIT_AUTHOR_NAME": "t",
    "GIT_AUTHOR_EMAIL": "t@example.invalid",
    "GIT_COMMITTER_NAME": "t",
    "GIT_COMMITTER_EMAIL": "t@example.invalid",
    "GIT_CONFIG_GLOBAL": os.devnull,
    "GIT_CONFIG_NOSYSTEM": "1",
}


def git(root: Path, *args: str) -> str:
    done = subprocess.run(
        ["git", *args], cwd=root, env=ENV, check=True, capture_output=True, text=True
    )
    return done.stdout.strip()


def commit(root: Path, path: str, text: str) -> str:
    (root / path).write_text(text)
    git(root, "add", "-A")
    git(root, "commit", "--quiet", "-m", f"edit {path}")
    return git(root, "rev-parse", "HEAD")


@dataclass
class PullRequest:
    checkout: Path  # the runner's clone, at the merge commit
    event_base: str  # the event's pull_request.base.sha
    merged_base: str  # the tip GitHub merged the pull request into
    head: str


@pytest.fixture
def pull_request(tmp_path: Path) -> PullRequest:
    """A comment-only pull request merged into a base branch one commit past the event's."""
    origin = tmp_path / "origin"
    (origin / "scripts").mkdir(parents=True)
    for name in SCRIPTS:
        shutil.copy(ROOT / "scripts" / name, origin / "scripts" / name)
    git(origin, "init", "--quiet", "-b", "main")
    event_base = commit(origin, "lib.rs", "// says hello\npub fn hello() {}\n")
    git(origin, "switch", "--quiet", "-c", "pr")
    head = commit(origin, "lib.rs", "// hello\npub fn hello() {}\n")
    git(origin, "switch", "--quiet", "main")
    merged_base = commit(origin, "README.md", "# Another pull request's change\n")
    git(origin, "switch", "--quiet", "--detach")
    git(origin, "merge", "--quiet", "--no-ff", "-m", f"Merge {head} into {merged_base}", "pr")
    git(origin, "update-ref", "refs/pull/1/merge", "HEAD")
    checkout = tmp_path / "checkout"
    checkout.mkdir()
    git(checkout, "init", "--quiet")
    git(checkout, "remote", "add", "origin", origin.as_uri())
    git(checkout, "fetch", "--quiet", "--depth=1", "origin", "refs/pull/1/merge")
    git(checkout, "checkout", "--quiet", "FETCH_HEAD")
    return PullRequest(checkout, event_base, merged_base, head)


def change_base(
    root: Path, event: str, before: str = "", head: str = ""
) -> subprocess.CompletedProcess[str]:
    script = ROOT / "scripts" / "ci_change_base.sh"
    return subprocess.run(
        [str(script), event, before, head], cwd=root, env=ENV, capture_output=True, text=True
    )


def check_out_branch(pull_request: PullRequest) -> str:
    """The runner's clone moved to the pull request's own head."""
    git(pull_request.checkout, "fetch", "--quiet", "--depth=1", "origin", "pr")
    git(pull_request.checkout, "checkout", "--quiet", "FETCH_HEAD")
    return git(pull_request.checkout, "rev-parse", "HEAD")


def test_a_pull_request_is_compared_with_the_base_it_was_merged_into(
    pull_request: PullRequest,
) -> None:
    """The runner's clone holds neither parent, and a synchronize event carries a `before` of its
    own, the branch's last head, which is no base."""
    assert git(pull_request.checkout, "rev-list", "--count", "HEAD") == "1"
    done = change_base(
        pull_request.checkout, "pull_request", before=pull_request.head, head=pull_request.head
    )
    assert done.returncode == 0, done.stderr
    assert done.stdout == f"{pull_request.merged_base}\n"


def test_a_pull_request_checkout_that_is_no_merge_commit_has_no_base(
    pull_request: PullRequest,
) -> None:
    """The first parent of a branch's own commit would hide the commits before it."""
    head = check_out_branch(pull_request)
    done = change_base(pull_request.checkout, "pull_request", pull_request.event_base, head)
    assert (done.returncode, done.stdout) == (0, "")
    assert "not a merge commit" in done.stderr


def test_a_branchs_own_merge_of_the_base_branch_has_no_base(pull_request: PullRequest) -> None:
    """It has two parents as GitHub's merge commit has, but the first is the branch's last commit:
    the diff from it holds what the base branch brought in, not the pull request's change."""
    origin = pull_request.checkout.parent / "origin"
    git(origin, "switch", "--quiet", "pr")
    git(origin, "merge", "--quiet", "-m", "merge the base branch into the branch", "main")
    head = check_out_branch(pull_request)
    done = change_base(pull_request.checkout, "pull_request", pull_request.head, head)
    assert (done.returncode, done.stdout) == (0, "")
    assert f"merges {pull_request.merged_base}, not the pull request's head {head}" in done.stderr


def test_another_event_is_compared_with_the_tip_it_replaced(pull_request: PullRequest) -> None:
    for event, before in (("push", pull_request.event_base), ("schedule", "")):
        done = change_base(pull_request.checkout, event, before=before)
        assert (done.returncode, done.stdout) == (0, f"{before}\n"), event


# --- the workflow: the steps of detect-changes ----------------------------------------------


@pytest.fixture(scope="module")
def steps() -> dict[str, dict]:
    jobs = yaml.safe_load(WORKFLOW.read_text())["jobs"]
    return {step.get("id") or step.get("name"): step for step in jobs["detect-changes"]["steps"]}


def run_step(step: dict, cwd: Path, **env: str) -> tuple[str, str]:
    """The step's shell as Actions runs it: its log and the text of its output file."""
    output = cwd.parent / "output"
    output.write_text("")
    done = subprocess.run(
        ["bash", "--noprofile", "--norc", "-eo", "pipefail", "-c", step["run"]],
        cwd=cwd,
        env={
            **ENV,
            "GITHUB_OUTPUT": str(output),
            "GITHUB_STEP_SUMMARY": os.devnull,
            "GITHUB_EVENT_NAME": "pull_request",
            **env,
        },
        capture_output=True,
        text=True,
    )
    assert done.returncode == 0, done.stderr
    return done.stdout, output.read_text()


def test_a_comment_only_pull_request_stays_one_when_the_base_branch_moves(
    steps: dict[str, dict], pull_request: PullRequest
) -> None:
    _, found = run_step(
        steps["change-base"], pull_request.checkout, BEFORE="", HEAD_SHA=pull_request.head
    )
    assert found == f"base={pull_request.merged_base}\n"
    verdicts = {}
    for base in (pull_request.event_base, pull_request.merged_base):
        log, verdicts[base] = run_step(
            steps["comment-only"], pull_request.checkout, FORCE_FULL="false", BASE=base
        )
        assert "every lane" not in log, log
    assert verdicts == {
        pull_request.event_base: "comment-only=false\n",
        pull_request.merged_base: "comment-only=true\n",
    }


def test_a_checkout_that_cannot_be_read_gives_an_empty_base(
    steps: dict[str, dict], tmp_path: Path
) -> None:
    """The step passes, and both classify steps keep every lane without a base."""
    bare = tmp_path / "no-repository"
    (bare / "scripts").mkdir(parents=True)
    shutil.copy(ROOT / "scripts" / "ci_change_base.sh", bare / "scripts")
    _, found = run_step(
        steps["change-base"],
        bare,
        BEFORE="",
        HEAD_SHA="a" * 40,
        GIT_CEILING_DIRECTORIES=str(tmp_path),
    )
    assert found == "base=\n"


def test_both_classify_steps_read_the_base_found_once(steps: dict[str, dict]) -> None:
    order = list(steps)
    assert order.index("change-base") < order.index("comment-only")
    assert steps["change-base"]["env"] == {
        "BEFORE": "${{ github.event.before }}",
        "HEAD_SHA": "${{ github.event.pull_request.head.sha }}",
    }
    for step in ("comment-only", "version-only"):
        assert steps[step]["env"]["BASE"] == "${{ steps.change-base.outputs.base }}", step
