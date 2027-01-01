"""The Claude review workflow admits writers only, never holds the key, and fails loudly."""

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
WORKFLOW = ROOT / ".github/workflows/claude-code-review.yml"
JOBS = ("review", "respond")
SIDECAR = "http://127.0.0.1:8787"


@pytest.fixture(scope="module")
def workflow():
    return yaml.safe_load(WORKFLOW.read_text())


def test_the_triggers_are_the_pull_request_event_and_the_comment_events(workflow):
    triggers = workflow[True]
    assert set(triggers) == {"pull_request", "issue_comment", "pull_request_review_comment"}
    # pull_request, not pull_request_target: the action's App-token exchange rejects the latter's OIDC token
    assert "pull_request_target" not in triggers


def test_a_failing_claude_action_fails_the_job(workflow):
    review = workflow["jobs"]["review"]
    claude = next(s for s in review["steps"] if str(s.get("uses", "")).startswith("anthropics/"))
    assert "continue-on-error" not in claude


def test_forks_and_bot_comments_are_refused_before_any_job_starts(workflow):
    review = workflow["jobs"]["review"]["if"]
    assert "github.event.pull_request.head.repo.full_name == github.repository" in review
    assert "github.event.comment.user.type != 'Bot'" in review
    assert "github.event.comment.user.type != 'Bot'" in workflow["jobs"]["respond"]["if"]


@pytest.mark.parametrize("job_name", JOBS)
def test_the_gate_runs_first_and_everything_after_it_is_conditional(workflow, job_name):
    job = workflow["jobs"][job_name]
    names = [s.get("name") or s.get("uses") for s in job["steps"]]
    gate = names.index("Gate the run")
    for index in range(gate + 1, len(job["steps"])):
        assert "steps.gate.outputs.allowed == 'true'" in str(job["steps"][index].get("if", "")), (
            names[index]
        )


@pytest.mark.parametrize("job_name", JOBS)
def test_claude_talks_to_the_sidecar_with_a_placeholder_key(workflow, job_name):
    job = workflow["jobs"][job_name]
    claude = next(s for s in job["steps"] if str(s.get("uses", "")).startswith("anthropics/"))
    assert claude["env"]["ANTHROPIC_BASE_URL"] == "${{ env.AI_KEY_PROXY }}/anthropic"
    assert claude["with"]["anthropic_api_key"] == "${{ env.PROXY_PLACEHOLDER_KEY }}"
    assert "environment" not in job
    assert "k8s-runner-cpu" in job["runs-on"]


def test_no_secret_and_no_pod_key_anywhere():
    text = WORKFLOW.read_text()
    assert "secrets." not in text
    assert "export-pod-api-key" not in text
    assert "env.ANTHROPIC_API_KEY" not in text
    assert "sudo" not in text
    workflow = yaml.safe_load(text)
    assert workflow["env"]["AI_KEY_PROXY"] == SIDECAR


def test_claude_tracks_progress_in_a_comment_and_requests_changes_on_important_findings(workflow):
    review = workflow["jobs"]["review"]
    action = next(
        s
        for s in review["steps"]
        if str(s.get("uses", "")).startswith("anthropics/claude-code-action@")
    )
    assert action["with"]["track_progress"] is True
    prompt = action["with"]["prompt"]
    assert "event=REQUEST_CHANGES" in prompt and "event=APPROVE" in prompt
    assert "dismissals" in prompt  # a later push that settles the findings lifts the request


def test_only_a_review_trigger_shares_the_cancelling_group(workflow):
    # The action's tracking comment and the other bots' notes are issue_comment events on the
    # same pull request. A run they start must never claim the review's concurrency group, or
    # it cancels the review in progress (seen on #5564, 2026-11-09).
    group = workflow["jobs"]["review"]["concurrency"]["group"]
    assert workflow["jobs"]["review"]["concurrency"]["cancel-in-progress"] is True
    assert "github.event_name == 'pull_request'" in group
    assert "github.event.comment.user.type != 'Bot'" in group
    assert "contains(github.event.comment.body, '@claude review')" in group
    assert "format('noop-{0}', github.run_id)" in group


RUN_LINK = "[View job](https://github.com/smg-project/smg/actions/runs/7)"


def verdict_given(workflow, body):
    """Run the verdict step's own jq filter on one tracking comment of run 7."""
    steps = workflow["jobs"]["review"]["steps"]
    step = next(s for s in steps if s.get("name") == "Check the review gave its verdict")
    comment = {"user": {"login": "claude[bot]"}, "created_at": "2026-12-11T10:00:00Z"}
    comment["body"] = body
    args = ["--arg", "run", "/actions/runs/7)", "--arg", "start", "2026-12-11T09:59:00Z"]
    args += ["--arg", "line", workflow["env"]["VERDICT_LINE"], step["env"]["VERDICT_GIVEN"]]
    result = subprocess.run(
        ["jq", "-s", *args], input=json.dumps(comment), capture_output=True, text=True, check=True
    )
    return json.loads(result.stdout)


@pytest.mark.skipif(shutil.which("jq") is None, reason="jq is not installed")
@pytest.mark.parametrize(
    ("ending", "given"),
    [
        ("{line}", True),
        ("{line}\r\n\n  \n", True),
        ("{line}\n- [ ] Submit the verdict", False),
        ("```\n{line}\n```\n- [ ] Submit the verdict", False),
        ("> {line}", False),
        ("{line}\n- [x] Verdict\n{line}", True),
        ("- [ ] Submit the verdict", False),
    ],
)
def test_the_verdict_line_counts_only_as_the_comments_last_line(workflow, ending, given):
    body = f"**Claude finished** {RUN_LINK}\n\n- [x] Review\n" + ending.format(
        line=workflow["env"]["VERDICT_LINE"]
    )
    assert verdict_given(workflow, body) is given


def test_the_verdict_line_is_plain_text(workflow):
    # The action's comment tool strips HTML comments from the body Claude writes.
    assert "<!--" not in workflow["env"]["VERDICT_LINE"]


@pytest.mark.parametrize("job_name", JOBS)
def test_the_job_runs_the_runner_images_python3_and_downloads_none(workflow, job_name):
    # setup-python downloads its archive on every job here, and GitHub answers 429 under load.
    for s in workflow["jobs"][job_name]["steps"]:
        assert not str(s.get("uses", "")).startswith("actions/setup-python@")
        assert not re.search(r"(^|\s)python\s", str(s.get("run", ""))), s.get("name")


def test_the_diffs_leave_out_the_text_of_deleted_files(workflow):
    diffs = [line for line in WORKFLOW.read_text().splitlines() if "`git diff " in line]
    assert len(diffs) == 3
    assert all("`git diff --irreversible-delete " in line for line in diffs)
    review = workflow["jobs"]["review"]
    action = next(
        s
        for s in review["steps"]
        if str(s.get("uses", "")).startswith("anthropics/claude-code-action@")
    )
    prompt = action["with"]["prompt"]
    note = prompt.split("The flag names a deleted file", 1)[1].split(
        "IMPORTANT — Output early:", 1
    )[0]
    assert (
        "skill" in note
        and "agent" in note
        and "`gh pr diff`" in note
        and "--irreversible-delete" in note
    )
