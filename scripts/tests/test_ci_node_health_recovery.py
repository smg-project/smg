"""Reconcile old alerts against interrupted telemetry and concurrent issue closures."""

import json
from datetime import UTC, datetime, timedelta

import pytest

from scripts import ci_node_health as health

NOW = datetime(2026, 9, 20, 6, 17, tzinfo=UTC)
CHECKS = {pc.check.key: pc for pc in health.PROM_CHECKS}
CAPACITY = 'max by (node) (kube_node_status_capacity{resource="nvidia_com_gpu"})'


def sample(value, **labels):
    return {"metric": labels, "value": [NOW.timestamp(), str(value)]}


class GitHub:
    def __init__(self):
        self.issues = {}
        self.close_on_update = False
        self.comments = []
        self.rejected = set()
        self.writes = []

    def open(self, key, age, nodes, pools=health.RUNNER_POOLS):
        """A runner issue records its snapshot time for ``pools``."""
        number = 7 + len(self.issues)
        when = NOW - timedelta(minutes=age)
        check = health.CHECKS[key]
        findings = [health.Finding(check, node, "old finding") for node in nodes]
        first = NOW - timedelta(days=2)
        state = health.IssueState(
            number, key, first, when, first, dict.fromkeys(nodes, when), nodes
        )
        if key == "runner_failed":
            state.snapshot_times = dict.fromkeys(pools, when)
        self.issues[number] = {
            "number": number,
            "state": "open",
            "title": health.render_title(check, findings),
            "body": health.render_body(check, findings, state, when, "original")
            + "\nOperator notes",
        }
        return self.issues[number].copy()

    def request(self, method, path, params, body):
        if path == "actions/runs":
            return {"workflow_runs": []}
        if path == "labels":
            return {}
        if method == "GET" and path == "issues":
            return [i.copy() for i in self.issues.values() if i["state"] == params["state"]]
        if path in self.rejected:
            raise health.GitHubError(f"{method} {path} -> 422")
        self.writes.append((method, path))
        if method == "POST" and path == "issues":
            assert body["labels"] == [health.ISSUE_LABEL]
            number = max(self.issues, default=6) + 1
            self.issues[number] = dict(body, state="open", number=number)
            return self.issues[number].copy()
        if method == "POST" and path.endswith("/comments"):
            self.comments.append(path)
            return {}
        assert method == "PATCH" and path.startswith("issues/")
        issue = self.issues[int(path.removeprefix("issues/"))]
        if self.close_on_update:
            issue.update(state="closed", closed_at=(NOW + timedelta(seconds=2)).isoformat())
            self.close_on_update = False
        if body.get("state") == "closed":
            issue["closed_at"] = NOW.isoformat()
        issue.update(body)
        return issue.copy()


@pytest.fixture
def monitor(monkeypatch):
    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return NOW

    github = GitHub()
    queries = {health.H100_NODES_QUERY: [sample(8, node=n) for n in ("A", "B")]}
    monkeypatch.setattr(health, "datetime", Clock)
    monkeypatch.setattr(health.Prom, "query", lambda self, q: queries.get(q, []))
    monkeypatch.setattr(health.GitHub, "_request", github.request)
    monkeypatch.delenv("GITHUB_STEP_SUMMARY", raising=False)
    monkeypatch.delenv("RUNNER_FAILURES_JSON", raising=False)
    return github, queries


@pytest.mark.parametrize("valid_node", [False, True])
@pytest.mark.parametrize(
    "capacity", [{"metric": {"node": "B"}}, sample("NaN", node="B"), sample(7, node="B")]
)
def test_malformed_capacity_cannot_clear_an_alert(monitor, capsys, capacity, valid_node):
    github, queries = monitor
    original = github.open("disk_full", 240, ["B"])
    github.open("monitor_blind", 240, ["prometheus"])
    discovered = [sample(8, node="A")] if valid_node else []
    queries[f"{CAPACITY} == 8"] = discovered
    queries[CAPACITY] = [*discovered, capacity]
    queries["max by (node) (kube_node_info)"] = [sample(1, node="A")]
    queries[CHECKS["node_not_ready"].promql] = [sample(0, node="A")]
    if not valid_node:
        queries[CHECKS["disk_full"].promql] = [
            sample(0.5, instance="B:9100", mountpoint=m) for m in ("/", "/raid")
        ]
    code = health.main(["--repo", "x/y"])
    assert github.issues[7] == original
    assert github.issues[8]["state"] == "open"
    assert code == 1
    summary = capsys.readouterr().out
    if valid_node:
        assert "Cannot confirm departures for B." in summary
        assert "`monitor_blind` prometheus: invalid GPU capacity for B" in summary
        assert "`node_not_ready` A: Ready is not True" in summary
    else:
        assert "`monitor_blind` prometheus: no H100 nodes found" in summary


@pytest.mark.parametrize("capacity", [0, 1, 4, 7])
def test_discovery_ignores_other_hardware_without_a_prior_alert(monitor, capsys, capacity):
    github, queries = monitor
    assert health.H100_NODES_QUERY == CAPACITY
    queries[CAPACITY] = [sample(8, node="A"), sample(capacity, node="other")]
    queries[CHECKS["node_not_ready"].promql] = [sample(0, node="other")]
    assert health.main(["--repo", "x/y"]) == 0
    assert not github.issues and "other" not in capsys.readouterr().out


@pytest.mark.parametrize("gap", ["current", "one minute", "none"])
@pytest.mark.parametrize(
    "key,metric,minutes,healthy",
    [
        ("gpu_mem_leak", "DCGM_FI_DEV_FB_USED", 30, 0),
        ("gpu_hot", "DCGM_FI_DEV_GPU_TEMP", 15, 70),
        ("gpu_xid", "DCGM_FI_DEV_XID_ERRORS", 60, 0),
        ("node_cordoned", "kube_node_spec_unschedulable", 120, 0),
    ],
)
def test_window_recovery_needs_every_minute_and_a_current_reading(
    monitor, key, metric, minutes, healthy, gap
):
    github, queries = monitor
    original = github.open(key, 10 if key == "gpu_xid" else 240, ["A"])
    query = CHECKS[key].promql
    series = (
        [{"node": "A"}]
        if key == "node_cordoned"
        else [{"Hostname": "A", "gpu": str(i)} for i in range(8)]
    )
    readings = [sample(healthy, **labels) for labels in series]
    for labels in series:
        if labels == series[-1] and gap == "current":
            continue
        count = minutes - 1 if labels == series[-1] and gap == "one minute" else minutes
        readings.append(sample(count, sample="coverage", **labels))
    queries[query] = readings
    assert health.main(["--repo", "x/y"]) == 0
    if key == "gpu_xid":
        state = health.parse_issue(github.issues[7])
        assert state.unchecked_firing == (
            {} if gap == "none" else {"A": NOW - timedelta(minutes=10)}
        )
        assert not state.firing
    elif gap == "none":
        assert github.issues[7]["state"] == "closed"
    else:
        assert github.issues == {7: original}
    labels = "node" if key == "node_cordoned" else "Hostname, gpu"
    readable = f"group by ({labels}) (abs({metric}) < +Inf and timestamp({metric}) > time() - 60)"
    assert f"count_over_time(({readable})[{minutes}m:1m]) and {readable}" in query
    assert '"sample", "coverage"' in query


@pytest.mark.parametrize(
    "true_value,false_value,action",
    [
        (0, 1, "close"),
        (0, 0, "keep"),
        (0, None, "keep"),
        (None, 1, "keep"),
        (1, 0, "update"),
        (1, None, "update"),
        (1, 1, "update"),
    ],
)
def test_npd_needs_explicit_false_for_every_condition(
    monitor, capsys, true_value, false_value, action
):
    github, queries = monitor
    original = github.open("npd_condition", 240, ["A"])
    query = CHECKS["npd_condition"].promql
    readings = []
    for condition in health.NPD_CONDITIONS.split("|"):
        true, false = (true_value, false_value) if condition == "GpuEcc" else (0, 1)
        if true is not None:
            readings.append(sample(true, node="A", condition=condition))
        if false is not None and 'status="false"' in query:
            readings.append(sample(false, node="A", condition=condition, sample="coverage"))
    queries[query] = readings
    queries[health.FLEET_QUERIES["npd_unknown"]] = [
        sample(int(true_value == false_value == 0), node="A")
    ]
    assert health.main(["--repo", "x/y"]) == 0
    assert list(github.issues) == [7]
    issue = github.issues[7]
    assert (issue == original) == (action == "keep")
    assert (issue["state"] == "closed") == (action == "close")
    assert ("| A | GpuEcc |" in issue["body"]) == (action == "update")
    assert ("Missing measurements for `npd_condition` on A." in capsys.readouterr().out) == (
        action == "keep"
    )
    assert 'status="true"' in query and 'status="false"' in query


def test_npd_unknown_alone_is_quiet(monitor):
    github, queries = monitor
    queries[CHECKS["npd_condition"].promql] = [
        sample(0, node="A", condition="GpuEcc"),
        sample(0, node="A", condition="GpuEcc", sample="coverage"),
    ]
    assert health.main(["--repo", "x/y"]) == 0
    assert not github.issues


def runner_snapshot(pools, age, failed=()):
    examples = [{"name": "runner", "reason": "error", "message": ""}]
    return json.dumps(
        {
            "checked_at": (NOW - timedelta(minutes=age)).isoformat(),
            "pools": [
                {
                    "name": pool,
                    "failed": int(pool in failed),
                    "examples": examples if pool in failed and pool not in health.ORG_POOLS else [],
                }
                for pool in sorted(pools)
            ],
        }
    )


LEGACY, FULL = health.LEGACY_POOLS, health.RUNNER_POOLS
OLD = frozenset()  # a marker written before the monitor recorded a time per pool
CPU, REVIEW, GPU1, GPU2 = "k8s-runner-cpu", "smg-org-review", "1-gpu-h100", "2-gpu-h100"


@pytest.mark.parametrize(
    "reports,snapshots,expected",
    [
        ([], [(60, LEGACY, [CPU]), (110, FULL, [CPU, REVIEW])], {7: {CPU: 60, REVIEW: 110}}),
        ([], [(110, FULL, [GPU1]), (50, FULL, [GPU2]), (110, FULL, [GPU1])], {7: {GPU2: 50}}),
        ([], [(100, FULL, [GPU1]), (110, FULL, [GPU2])], {7: {GPU1: 100}}),
        ([], [(100, FULL, [GPU1]), (110, FULL, [])], {7: {GPU1: 100}}),
        ([], [(100, FULL, [GPU1]), (40, FULL, []), (70, FULL, [GPU1])], {7: None}),
        ([], [(110, FULL, [REVIEW]), (60, LEGACY, [])], {7: {REVIEW: 110}}),
        (
            [],
            [(100, LEGACY, [CPU]), (115, FULL, [REVIEW]), (110, LEGACY, [])],
            {7: {CPU: 100, REVIEW: 115}},
        ),
        ([], [(100, FULL, [GPU1]), (40, LEGACY, [GPU2]), (70, LEGACY, [GPU1])], {7: {GPU2: 40}}),
        ([], [(60, LEGACY, [CPU]), (50, FULL, []), (110, FULL, [REVIEW])], {7: {CPU: 60}}),
        ([(100, OLD, [CPU])], [(110, LEGACY, [])], {7: {CPU: 100}}),
        ([(100, OLD, [CPU])], [(5, LEGACY, [])], {7: None}),
        ([(100, OLD, [CPU])], [(110, FULL, [REVIEW])], {7: {CPU: 100, REVIEW: 110}}),
        (
            [(100, FULL, [CPU]), (160, FULL, [CPU])],
            [(110, FULL, [])],
            {7: {CPU: 100}, 8: {CPU: 160}},
        ),
        (
            [(160, FULL, [CPU]), (100, FULL, [CPU])],
            [(110, FULL, [])],
            {7: {CPU: 160}, 8: {CPU: 100}},
        ),
    ],
    ids=[
        "legacy-then-full",
        "replay-after-clear",
        "older-other-pool",
        "older-clean",
        "after-close",
        "uncovered-pool",
        "stale-pools-keep-their-time",
        "newer-time-wins",
        "clean-while-closing",
        "old-marker",
        "old-marker-newer-clean",
        "old-marker-new-pool",
        "newest-report-listed-first",
        "newest-report-listed-last",
    ],
)
def test_a_snapshot_changes_only_pools_it_saw_after_their_newest_recorded_snapshot(
    monitor, monkeypatch, reports, snapshots, expected
):
    github, _ = monitor
    for age, pools, failed in reports:
        github.open("runner_failed", age, failed, pools)
    for age, pools, failed in snapshots:
        monkeypatch.setenv("RUNNER_FAILURES_JSON", runner_snapshot(pools, age, failed))
        assert health.main(["--repo", "x/y"]) == 0
    states = {number: health.parse_issue(issue) for number, issue in github.issues.items()}
    reported = {
        number: state.nodes if github.issues[number]["state"] == "open" else None
        for number, state in states.items()
    }
    assert reported == {
        number: ages and {pool: NOW - timedelta(minutes=age) for pool, age in ages.items()}
        for number, ages in expected.items()
    }
    for number, nodes in reported.items():
        assert nodes is None or states[number].last_seen == max(nodes.values())


def test_a_replan_after_a_close_during_update_records_the_snapshot(monitor, monkeypatch):
    github, _ = monitor
    github.open("runner_failed", 100, [GPU1])
    github.close_on_update = True
    for age, failed in [(50, [GPU1]), (80, [REVIEW])]:
        monkeypatch.setenv("RUNNER_FAILURES_JSON", runner_snapshot(FULL, age, failed))
        assert health.main(["--repo", "x/y"]) == 0
    assert list(github.issues) == [7, 8]
    assert health.parse_issue(github.issues[8]).nodes == {GPU1: NOW - timedelta(minutes=50)}


def test_a_close_during_a_snapshot_time_update_keeps_the_newer_times(monitor, monkeypatch):
    github, _ = monitor
    github.open("runner_failed", 120, [REVIEW])
    github.close_on_update = True
    for age, failed in [(0, []), (60, [CPU])]:
        monkeypatch.setenv("RUNNER_FAILURES_JSON", runner_snapshot(LEGACY, age, failed))
        assert health.main(["--repo", "x/y"]) == 0
    assert list(github.issues) == [7] and github.issues[7]["state"] == "closed"
    assert health.parse_issue(github.issues[7]).snapshot_times[CPU] == NOW


@pytest.mark.parametrize(
    "pools", [health.LEGACY_POOLS, health.RUNNER_POOLS], ids=["legacy", "full"]
)
@pytest.mark.parametrize(
    "snapshot_age,failure_age,blind_age,resolved",
    [
        (110, 100, 95, []),
        (110, 100, 115, [8]),
        (110, 115, 100, [7]),
        (100, 100, 100, []),
        (5, 100, 100, [7, 8]),
        (5, 89, 89, []),
    ],
)
def test_runner_recovery_requires_a_later_snapshot(
    monitor, monkeypatch, pools, snapshot_age, failure_age, blind_age, resolved
):
    github, _ = monitor
    github.open("runner_failed", failure_age, ["1-gpu-h100"])
    github.open("runner_monitor_blind", blind_age, ["runner-status"])
    monkeypatch.setenv("RUNNER_FAILURES_JSON", runner_snapshot(pools, snapshot_age))
    assert health.main(["--repo", "x/y"]) == 0
    assert [n for n, issue in github.issues.items() if issue["state"] == "closed"] == resolved


@pytest.mark.parametrize(
    "pools", [health.LEGACY_POOLS, health.RUNNER_POOLS], ids=["legacy", "full"]
)
@pytest.mark.parametrize("failed", ["1-gpu-h100", "2-gpu-h100"])
def test_replayed_runner_failure_cannot_replace_a_newer_report(
    monitor, monkeypatch, capsys, pools, failed
):
    github, _ = monitor
    original = github.open("runner_failed", 100, ["1-gpu-h100"])
    monkeypatch.setenv("RUNNER_FAILURES_JSON", runner_snapshot(pools, 110, [failed]))
    assert health.main(["--repo", "x/y"]) == 0
    assert github.issues[7] == original
    summary = capsys.readouterr().out
    assert "Runner failure checks skipped for 1-gpu-h100" in summary
    assert "Failed runner(s)" not in summary


@pytest.mark.parametrize("later_age,expected", [(110, "1-gpu-h100"), (40, "2-gpu-h100")])
def test_delayed_dispatches_compare_collection_times(monitor, monkeypatch, later_age, expected):
    github, _ = monitor
    for age, pool in [(95, "1-gpu-h100"), (later_age, "2-gpu-h100")]:
        snapshot = runner_snapshot(health.RUNNER_POOLS, age, [pool])
        monkeypatch.setenv("RUNNER_FAILURES_JSON", snapshot)
        assert health.main(["--repo", "x/y"]) == 0
    assert list(github.issues) == [7]
    issue = health.parse_issue(github.issues[7])
    assert list(issue.nodes) == [expected]
    assert issue.first_seen == NOW - timedelta(minutes=95)
    assert issue.last_seen == issue.nodes[expected] == NOW - timedelta(minutes=min(95, later_age))


@pytest.mark.parametrize(
    "high_minutes,observed_minutes,action",
    [
        (20, None, "keep"),
        (20, 0, "keep"),
        (20, 20, "keep"),
        (27, 29, "keep"),
        (27, 30, "close"),
        (0, 30, "close"),
        (28, None, "update"),
        (28, 28, "update"),
    ],
)
def test_memory_recovery_needs_current_observations_for_every_gpu(
    monitor, capsys, high_minutes, observed_minutes, action
):
    github, queries = monitor
    original = github.open("gpu_mem_leak", 240, ["A"])
    samples = [sample(0, Hostname="A", gpu=str(i)) for i in range(7)]
    samples.append(sample(high_minutes, Hostname="A", gpu="7"))
    if observed_minutes is not None:
        for i, count in enumerate([30] * 7 + [observed_minutes]):
            if count:
                samples.append(sample(count, Hostname="A", gpu=str(i), sample="coverage"))
    queries[CHECKS["gpu_mem_leak"].promql] = samples
    assert health.main(["--repo", "x/y"]) == 0
    assert list(github.issues) == [7]
    issue = github.issues[7]
    assert (issue["state"] == "closed") == (action == "close")
    assert (issue == original) == (action == "keep")
    summary = capsys.readouterr().out
    assert ("Missing measurements for `gpu_mem_leak` on A." in summary) == (action == "keep")
    if action == "update":
        assert "at least 28 of the last 30" in issue["body"]
        assert "| A | gpu7: over 2 GiB used with no pod at 28" in issue["body"]
        assert issue["body"].count("| A |") == 1


@pytest.mark.parametrize(
    "age,reported,expected",
    [(15, ["A", "B"], ["B"]), (15, ["A"], []), (15, [], []), (61, ["A", "B"], ["A", "B"])],
)
def test_manual_close_during_update_acknowledges_only_the_previous_report(
    monitor, age, reported, expected
):
    github, queries = monitor
    original = github.open("gpu_xid", age, ["A"])
    github.close_on_update = True
    queries[CHECKS["gpu_xid"].promql] = [
        sample(value, Hostname=node, gpu=str(i), **labels)
        for node in ("A", "B")
        for i in range(8)
        for value, labels in [(int(node in reported and i == 7), {}), (60, {"sample": "coverage"})]
    ]
    assert health.main(["--repo", "x/y"]) == 0
    assert not github.close_on_update
    assert list(github.issues) == ([7, 8] if expected else [7])
    if expected:
        fresh = health.parse_issue(github.issues[8])
        assert fresh.firing == expected and fresh.nodes == dict.fromkeys(expected, NOW)
        assert "| B | gpu7: 1 XID change" in github.issues[8]["body"]
    closed_at = (NOW + timedelta(seconds=2)).isoformat()
    assert github.issues[7] == dict(original, state="closed", closed_at=closed_at)
    assert not github.comments
    _, closed = health.issue_states(health.GitHub("x/y", None))
    assert set(closed["gpu_xid"]) == ({"A"} if age < 60 else set())


@pytest.mark.parametrize("reported", [["A"], ["B"], ["A", "B"]])
def test_manual_close_during_update_gives_no_grace_to_state_findings(monitor, reported):
    github, queries = monitor
    original = github.open("node_not_ready", 15, ["A"])
    github.close_on_update = True
    queries[CHECKS["node_not_ready"].promql] = [sample(0, node=n) for n in reported]
    assert health.main(["--repo", "x/y"]) == 0
    assert list(github.issues) == [7, 8]
    assert github.issues[7]["body"] == original["body"]
    assert health.parse_issue(github.issues[8]).nodes == dict.fromkeys(reported, NOW)


@pytest.mark.parametrize("reported,expected", [(["A"], ["A"]), (["B"], []), (["A", "B"], ["A"])])
def test_a_failure_outside_the_inventory_never_opens_an_issue(monitor, reported, expected):
    github, queries = monitor
    queries[CAPACITY] = [sample(8, node="A")]
    original = github.open("disk_full", 15, ["B"])
    github.close_on_update = True
    queries[CHECKS["disk_full"].promql] = [
        sample(0.94 if node in reported else 0.5, instance=f"{node}:9100", mountpoint=mount)
        for node in ("A", "B")
        for mount in ("/", "/raid")
    ]
    assert health.main(["--repo", "x/y"]) == 0
    assert github.issues[7]["body"] == original["body"]
    assert list(github.issues) == ([7, 8] if expected else [7])
    if expected:
        assert list(health.parse_issue(github.issues[8]).nodes) == expected


@pytest.mark.parametrize(
    "rejected,written",
    [
        ("issues", [("PATCH", "issues/7"), ("POST", "issues/7/comments"), ("PATCH", "issues/8")]),
        ("issues/7", [("POST", "issues"), ("PATCH", "issues/8")]),
        ("issues/8", [("POST", "issues"), ("PATCH", "issues/7"), ("POST", "issues/7/comments")]),
    ],
)
def test_a_rejected_issue_write_skips_only_that_check(monitor, rejected, written):
    github, _ = monitor
    github.open("gpu_xid", 15, ["A"])
    github.open("disk_full", 240, ["A"])
    github.rejected.add(rejected)
    ops = [
        health.Op("create", None, "runner_starved", "starved", "body"),
        health.Op("update", 7, "gpu_xid", "xid", "body"),
        health.Op("comment", 7, "gpu_xid", "", "still firing"),
        health.Op("close", 8, "disk_full", "", "resolved"),
    ]
    with pytest.raises(health.GitHubError, match=rejected):
        health.apply_ops(health.GitHub("x/y", None), ops, dry_run=False)
    assert github.writes == written
