"""Tests for scripts/ci_node_health.py.

Everything here runs without network: Prometheus and GitHub are replaced by
fakes that return canned API payloads.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "ci_node_health.py"


def _load():
    spec = importlib.util.spec_from_file_location("ci_node_health", SCRIPT)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules["ci_node_health"] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def mod():
    return _load()


NOW = datetime(2026, 9, 20, 6, 17, tzinfo=UTC)
H100 = {"10.0.121.183", "10.0.98.28"}
NODE_INFO_QUERY = "max by (node) (kube_node_info)"


def _sample(metric: dict, value: float) -> dict:
    return {"metric": metric, "value": [NOW.timestamp(), str(value)]}


def _discovered(nodes) -> list[dict]:
    return [_sample({"node": node}, 8) for node in nodes]


class FakeProm:
    def __init__(self, table: dict[str, list[dict] | Exception]):
        self.table = table
        self.queries: list[str] = []

    def query(self, promql: str) -> list[dict]:
        self.queries.append(promql)
        result = self.table.get(promql, [])
        if isinstance(result, Exception):
            raise result
        return result


def _healthy_prom(mod) -> FakeProm:
    return FakeProm({mod.H100_NODES_QUERY: _discovered(sorted(H100))})


def _promql(mod, key: str) -> str:
    return next(pc.promql for pc in mod.PROM_CHECKS if pc.check.key == key)


# --- node_of ---------------------------------------------------------------


def test_node_of_prefers_node_then_hostname_then_instance(mod):
    assert mod.node_of({"node": "10.0.1.1", "Hostname": "x"}) == "10.0.1.1"
    assert mod.node_of({"Hostname": "10.0.1.2"}) == "10.0.1.2"
    assert mod.node_of({"kubernetes_node": "10.0.1.4"}) == "10.0.1.4"
    assert mod.node_of({"instance": "10.0.1.3:9100"}) == "10.0.1.3"
    assert mod.node_of({}) == ""


# --- Prometheus evaluators ---------------------------------------------------


def test_h100_nodes_uses_gpu_capacity(mod):
    prom = FakeProm(
        {
            mod.H100_NODES_QUERY: [
                _sample({"node": "10.0.121.183"}, 8),
                _sample({"node": "10.0.98.28"}, 8),
            ]
        }
    )
    assert mod.h100_nodes(prom) == H100


def test_h100_nodes_raises_when_none_report_eight_gpus(mod):
    with pytest.raises(mod.PromError, match="no H100 nodes"):
        mod.h100_nodes(FakeProm({}))


def test_h100_nodes_ignores_a_sample_that_names_no_node(mod):
    unlabeled = _sample({}, 8)
    prom = FakeProm({mod.H100_NODES_QUERY: [unlabeled, *_discovered(sorted(H100))]})
    assert mod.h100_nodes(prom) == H100
    with pytest.raises(mod.PromError, match="no H100 nodes"):
        mod.h100_nodes(FakeProm({mod.H100_NODES_QUERY: [unlabeled]}))


def test_blind_first_action_covers_an_answered_but_empty_discovery(mod):
    """Prometheus answered, so the first action neither blames it nor promises a recovery."""
    with pytest.raises(mod.PromError) as empty:
        mod.h100_nodes(FakeProm({}))
    action = mod.CHECKS["monitor_blind"].first_action
    assert f"`{empty.value}`" in action
    assert "kube-state-metrics" in action and "nvidia.com/gpu" in action
    assert "recovers on its own" not in action


def test_prom_findings_filters_to_h100_nodes(mod):
    q = _promql(mod, "node_cordoned")
    prom = FakeProm(
        {
            q: [
                _sample({"node": "10.0.98.28"}, 1),
                _sample({"node": "10.0.108.220"}, 1),  # an A10 node: ignored
            ]
        }
    )
    findings, _ = mod.prom_findings(prom, H100)
    assert [(f.check.key, f.scope) for f in findings] == [("node_cordoned", "10.0.98.28")]


def test_prom_findings_detail_uses_metric_labels(mod):
    prom = FakeProm(
        {
            _promql(mod, "npd_condition"): [
                _sample({"node": "10.0.121.183", "condition": "GpuEcc"}, 1)
            ],
            _promql(mod, "gpu_xid"): [_sample({"Hostname": "10.0.121.183", "gpu": "3"}, 2)],
            _promql(mod, "disk_full"): [
                _sample({"instance": "10.0.121.183:9100", "mountpoint": "/"}, 0.91)
            ],
        }
    )
    findings, _ = mod.prom_findings(prom, H100)
    details = {f.check.key: f.detail for f in findings}
    assert details["npd_condition"] == "GpuEcc"
    assert details["gpu_xid"] == "gpu3: 2 XID change(s) in the last hour"
    assert details["disk_full"] == "/ 91% used"


def test_prom_findings_empty_when_healthy(mod):
    findings, completed = mod.prom_findings(FakeProm({}), H100)
    assert findings == []
    assert completed == {pc.check.key for pc in mod.PROM_CHECKS}


def test_every_prom_check_has_a_registered_check(mod):
    for pc in mod.PROM_CHECKS:
        assert mod.CHECKS[pc.check.key] is pc.check
        assert pc.check.severity in {"CRIT", "WARN"}


def test_prom_query_raises_prom_error_on_failure(mod, monkeypatch):
    def boom(*args, **kwargs):
        raise OSError("connection refused")

    monkeypatch.setattr(mod.urllib.request, "urlopen", boom)
    with pytest.raises(mod.PromError):
        mod.Prom("http://127.0.0.1:1").query("up")


# --- GitHub evaluators -------------------------------------------------------


class FakeGitHub:
    """Serves canned GET payloads keyed by path; records writes."""

    def __init__(self, table: dict[str, object]):
        self.table = table
        self.writes: list[tuple[str, str, dict]] = []

    @staticmethod
    def key(path: str, params: dict | None) -> str:
        params = params or {}
        for name in ("status", "state"):
            if name in params:
                return f"{path}?{name}={params[name]}"
        return path

    def get(self, path: str, params: dict | None = None):
        page = int((params or {}).get("page", 1))
        payload = self.table.get(self.key(path, params), [])
        if isinstance(payload, dict):
            key = next(k for k in ("workflow_runs", "jobs", "runners") if k in payload)
            items = payload[key] if page == 1 else []
            return {key: items}
        return payload if page == 1 else []

    def paginate(self, path, key, params=None, max_pages=3):
        payload = self.get(path, dict(params or {}, page=1))
        return payload[key] if key else payload

    def post(self, path, body):
        self.writes.append(("POST", path, body))
        return {"number": 999, "html_url": "https://github.com/x/y/issues/999"}

    def patch(self, path, body):
        self.writes.append(("PATCH", path, body))
        return {}


def _ts(dt: datetime) -> str:
    return dt.strftime("%Y-%m-%dT%H:%M:%SZ")


def _job(name, label, created, started=None, status="completed", url="https://j"):
    return {
        "name": name,
        "labels": [label],
        "created_at": _ts(created),
        "started_at": _ts(started) if started else None,
        "status": status,
        "html_url": url,
    }


def _run(run_id, created, name="PR Test"):
    return {
        "id": run_id,
        "name": name,
        "created_at": _ts(created),
        "html_url": f"https://r/{run_id}",
    }


NO_ACTIVE_RUNS = {
    "actions/runs?status=queued": {"workflow_runs": []},
    "actions/runs?status=in_progress": {"workflow_runs": []},
}
NO_ISSUES = {"issues?state=open": [], "issues?state=closed": []}


def test_parse_ts_reads_github_timestamps(mod):
    assert mod.parse_ts("2026-09-20T05:22:31Z") == datetime(2026, 9, 20, 5, 22, 31, tzinfo=UTC)


@pytest.mark.parametrize("prefix", ["", "smg-org-"])
def test_queue_wait_uses_job_created_to_started(mod, prefix):
    gh = FakeGitHub(
        {
            "actions/runs": {"workflow_runs": [_run(1, NOW)]},
            "actions/runs/1/jobs": {
                "jobs": [
                    _job(
                        "e2e-4gpu / run",
                        f"{prefix}4-gpu-h100",
                        NOW - timedelta(minutes=90),
                        NOW - timedelta(minutes=20),
                    ),
                    _job(
                        "e2e-1gpu / run",
                        f"{prefix}1-gpu-h100",
                        NOW - timedelta(minutes=60),
                        NOW - timedelta(minutes=10),
                    ),
                    _job(
                        "pre-commit",
                        "k8s-runner-cpu",
                        NOW - timedelta(minutes=60),
                        NOW - timedelta(minutes=59),
                    ),
                ]
            },
            **NO_ACTIVE_RUNS,
        }
    )
    findings, stats = mod.github_findings(gh, NOW)
    assert sorted(stats.waits_min) == [50.0, 70.0]  # the CPU job is not counted
    assert stats.sampled_runs == 1
    assert [f.check.key for f in findings] == ["queue_wait"]
    assert findings[0].detail.startswith("p50 60 min")


def test_skipped_jobs_do_not_dilute_queue_wait(mod):
    skipped = _job("e2e-4gpu / run", "4-gpu-h100", NOW, NOW)
    skipped["conclusion"] = "skipped"
    gh = FakeGitHub(
        {
            "actions/runs": {"workflow_runs": [_run(1, NOW)]},
            "actions/runs/1/jobs": {
                "jobs": [
                    skipped,
                    _job("e2e-1gpu / run", "1-gpu-h100", NOW - timedelta(minutes=60), NOW),
                ]
            },
            **NO_ACTIVE_RUNS,
        }
    )
    _, stats = mod.github_findings(gh, NOW)
    assert stats.waits_min == [60.0]


@pytest.mark.parametrize("label", ["4-gpu-h100", "smg-org-2-gpu-h100"])
def test_queued_h100_job_in_old_in_progress_run_is_starved(mod, label):
    # The run started 5h ago (outside the 2h wait-statistics window) and one
    # H100 job has been queued for 3h: the starvation check must still see it.
    old = NOW - timedelta(hours=5)
    gh = FakeGitHub(
        {
            "actions/runs": {"workflow_runs": []},
            "actions/runs?status=queued": {"workflow_runs": []},
            "actions/runs?status=in_progress": {"workflow_runs": [_run(1, old)]},
            "actions/runs/1/jobs": {
                "jobs": [
                    _job("build", "k8s-runner-cpu", old, old, status="completed"),
                    _job("e2e / run", label, NOW - timedelta(hours=3), status="queued"),
                    _job(
                        "e2e-1gpu / run", "1-gpu-h100", NOW - timedelta(minutes=5), status="queued"
                    ),
                ]
            },
        }
    )
    findings, stats = mod.github_findings(gh, NOW)
    assert stats.queued_h100 == 2  # both queued H100 jobs are counted
    assert stats.active_runs == 1
    assert [(f.check.key, f.scope) for f in findings] == [("runner_starved", label)]
    assert "queued 180 min" in findings[0].detail


def test_run_in_both_snapshots_is_scanned_once_as_in_progress(mod):
    # A run that moves from queued to in_progress between the two listings
    # shows up in both. It must be scanned once, and its age must not make it
    # a stale queued run.
    old = NOW - timedelta(days=2)
    both = _run(7, old)
    gh = FakeGitHub(
        {
            "actions/runs": {"workflow_runs": []},
            "actions/runs?status=queued": {"workflow_runs": [both]},
            "actions/runs?status=in_progress": {"workflow_runs": [both]},
            "actions/runs/7/jobs": {
                "jobs": [_job("e2e / run", "4-gpu-h100", NOW - timedelta(hours=2), status="queued")]
            },
        }
    )
    findings, stats = mod.github_findings(gh, NOW)
    assert stats.active_runs == 1 and stats.queued_h100 == 1
    assert [f.check.key for f in findings] == ["runner_starved"]


def test_github_findings_never_calls_the_runners_endpoint(mod):
    # GET actions/runners needs repository Administration permission, which the
    # workflow GITHUB_TOKEN cannot be granted.
    calls: list[str] = []
    gh = FakeGitHub({"actions/runs": {"workflow_runs": []}, **NO_ACTIVE_RUNS})
    original = gh.get

    def spy(path, params=None):
        calls.append(path)
        return original(path, params)

    gh.get = spy
    mod.github_findings(gh, NOW)
    assert calls and all(not c.startswith("actions/runners") for c in calls)


def test_stale_queued_runs_older_than_a_day(mod):
    old = NOW - timedelta(days=3)
    fresh = NOW - timedelta(hours=2)
    gh = FakeGitHub(
        {
            "actions/runs": {"workflow_runs": []},
            "actions/runs?status=queued": {
                "workflow_runs": [_run(5, old, "Nightly tau2"), _run(6, fresh)]
            },
            "actions/runs?status=in_progress": {"workflow_runs": []},
            # the zombie run's job would count as starved; stale wins instead
            "actions/runs/5/jobs": {"jobs": [_job("bench", "4-gpu-h100", old, status="queued")]},
            "actions/runs/6/jobs": {"jobs": []},
        }
    )
    findings, stats = mod.github_findings(gh, NOW)
    assert [(f.check.key, f.scope) for f in findings] == [("stale_queued_runs", "github")]
    assert "Nightly tau2 run 5 queued 3d" in findings[0].detail
    assert stats.active_runs == 1  # only the fresh queued run was scanned


# --- issue reconciliation ----------------------------------------------------


def _finding(mod, key, scope, detail="d"):
    return mod.Finding(mod.CHECKS[key], scope, detail)


def _issue(mod, number, key, first_seen, last_seen, last_comment=None, nodes=None):
    marker = {
        "key": key,
        "first_seen": first_seen.isoformat(),
        "last_seen": last_seen.isoformat(),
        "last_comment": last_comment.isoformat() if last_comment else None,
        "nodes": {n: first_seen.isoformat() for n in (nodes or [])},
    }
    return {
        "number": number,
        "body": f"old body\n\n{mod.MARKER_PREFIX}{json.dumps(marker)}{mod.MARKER_SUFFIX}",
        "title": "old title",
    }


def test_parse_issue_reads_marker_and_ignores_foreign_issues(mod):
    issue = _issue(
        mod,
        7,
        "node_cordoned",
        NOW - timedelta(hours=3),
        NOW - timedelta(hours=1),
        nodes=["10.0.98.28"],
    )
    state = mod.parse_issue(issue)
    assert state and state.number == 7 and state.key == "node_cordoned"
    assert state.nodes == {"10.0.98.28": NOW - timedelta(hours=3)}
    assert mod.parse_issue({"number": 8, "body": "a human wrote this", "title": "x"}) is None


def test_body_round_trips_through_marker(mod):
    check = mod.CHECKS["node_cordoned"]
    findings = [_finding(mod, "node_cordoned", "10.0.98.28", "unschedulable for over 2h")]
    state = mod.IssueState(0, "node_cordoned", NOW, NOW, None, {"10.0.98.28": NOW})
    body = mod.render_body(check, findings, state, NOW, "https://run/1")
    assert check.meaning in body and check.first_action in body
    assert "| 10.0.98.28 | unschedulable for over 2h |" in body
    assert "https://run/1" in body
    parsed = mod.parse_issue({"number": 1, "body": body, "title": ""})
    assert parsed and parsed.nodes == {"10.0.98.28": NOW}


def test_render_title_lists_scopes(mod):
    check = mod.CHECKS["gpu_xid"]
    fs = [
        _finding(mod, "gpu_xid", "10.0.1.2"),
        _finding(mod, "gpu_xid", "10.0.1.1"),
        _finding(mod, "gpu_xid", "10.0.1.2"),
    ]
    assert mod.render_title(check, fs) == "[node-health][CRIT] GPU XID error: 10.0.1.1, 10.0.1.2"


def test_plan_ops_creates_issue_for_new_finding(mod):
    active = mod.group_by_check([_finding(mod, "node_cordoned", "10.0.98.28")])
    ops = mod.plan_ops([], active, NOW, "https://run/1")
    assert [(o.kind, o.key) for o in ops] == [("create", "node_cordoned")]
    assert ops[0].title.startswith("[node-health][WARN] H100 node cordoned: 10.0.98.28")
    assert mod.MARKER_PREFIX in ops[0].body


def test_plan_ops_updates_open_issue_without_comment(mod):
    first = NOW - timedelta(hours=5)
    state = mod.parse_issue(
        _issue(mod, 7, "node_cordoned", first, NOW - timedelta(hours=1), nodes=["10.0.98.28"])
    )
    active = mod.group_by_check(
        [
            _finding(mod, "node_cordoned", "10.0.98.28"),
            _finding(mod, "node_cordoned", "10.0.69.208"),
        ]
    )
    ops = mod.plan_ops([state], active, NOW, "https://run/2")
    assert [(o.kind, o.number) for o in ops] == [("update", 7)]
    parsed = mod.parse_issue({"number": 7, "body": ops[0].body, "title": ""})
    assert parsed.first_seen == first  # first_seen survives updates
    assert parsed.last_seen == NOW
    assert parsed.nodes["10.0.98.28"] == first  # existing node keeps its first-seen
    assert parsed.nodes["10.0.69.208"] == NOW  # new node gets now


def test_plan_ops_closes_state_finding_only_after_two_missed_runs(mod):
    recent = mod.parse_issue(
        _issue(mod, 1, "node_cordoned", NOW - timedelta(hours=4), NOW - timedelta(minutes=60))
    )
    old = mod.parse_issue(
        _issue(mod, 2, "disk_full", NOW - timedelta(hours=4), NOW - timedelta(minutes=95))
    )
    ops = mod.plan_ops([recent, old], {}, NOW, "https://run/3")
    assert [(o.kind, o.number) for o in ops] == [("close", 2)]


def test_plan_ops_never_closes_event_findings(mod):
    xid = mod.parse_issue(
        _issue(mod, 3, "gpu_xid", NOW - timedelta(days=2), NOW - timedelta(days=2))
    )
    assert mod.plan_ops([xid], {}, NOW, "https://run/4") == []


def test_plan_ops_comments_on_event_at_most_daily(mod):
    fresh = mod.parse_issue(
        _issue(
            mod,
            3,
            "gpu_xid",
            NOW - timedelta(hours=2),
            NOW - timedelta(hours=1),
            last_comment=NOW - timedelta(hours=2),
        )
    )
    stale = mod.parse_issue(
        _issue(
            mod,
            4,
            "gpu_xid",
            NOW - timedelta(days=2),
            NOW - timedelta(days=1),
            last_comment=NOW - timedelta(days=2),
        )
    )
    active = mod.group_by_check(
        [_finding(mod, "gpu_xid", "10.0.1.1", "gpu0: 1 XID change(s) in the last hour")]
    )
    ops_fresh = mod.plan_ops([fresh], active, NOW, "https://run/5")
    assert [o.kind for o in ops_fresh] == ["update"]
    ops_stale = mod.plan_ops([stale], active, NOW, "https://run/5")
    assert [o.kind for o in ops_stale] == ["update", "comment"]
    assert "gpu0: 1 XID change(s)" in ops_stale[1].body
    parsed = mod.parse_issue({"number": 4, "body": ops_stale[0].body, "title": ""})
    assert parsed.last_comment == NOW


def test_plan_ops_ignores_issues_with_unknown_keys(mod):
    weird = mod.parse_issue(
        _issue(mod, 9, "retired_check", NOW - timedelta(days=9), NOW - timedelta(days=9))
    )
    assert mod.plan_ops([weird], {}, NOW, "https://run/6") == []


def test_plan_ops_leaves_unevaluated_checks_open(mod):
    # Prometheus was down: no Prometheus check was evaluated, so none of their
    # issues may be closed as "resolved" even though each has been absent for two runs.
    first, last = NOW - timedelta(hours=4), NOW - timedelta(minutes=95)
    prom_issues = [
        mod.parse_issue(_issue(mod, number, pc.check.key, first, last, nodes=["10.0.98.28"]))
        for number, pc in enumerate(mod.PROM_CHECKS, start=10)
    ]
    stale = mod.parse_issue(_issue(mod, 3, "stale_queued_runs", first, last))
    evaluated = set(mod.CHECKS) - {pc.check.key for pc in mod.PROM_CHECKS}
    ops = mod.plan_ops([*prom_issues, stale], {}, NOW, "https://run/7", evaluated=evaluated)
    assert [(o.kind, o.number) for o in ops] == [("close", 3)]


@pytest.mark.parametrize(
    "key,operations,listed",
    [
        ("runner_failed", ["update"], ["active", "unchecked"]),
        ("node_cordoned", ["update"], ["active", "unchecked"]),
        # A human closes an event issue, so no run clears a scope from it.
        ("gpu_xid", ["update", "comment"], ["active", "recovered", "unchecked"]),
    ],
)
def test_plan_ops_reconciles_current_findings_with_partial_coverage(mod, key, operations, listed):
    first = NOW - timedelta(days=2)
    nodes = dict.fromkeys(["active", "recovered", "unchecked"], first)
    state = mod.IssueState(7, key, first, first, first, nodes)
    active = {key: [_finding(mod, key, "active", "current finding")]}
    ops = mod.plan_ops([state], active, NOW, "run", evaluated={(key, "recovered")})

    assert [op.kind for op in ops] == operations
    updated = mod.parse_issue({"number": 7, "body": ops[0].body})
    assert updated.nodes == {scope: first for scope in listed}
    assert ops[0].title.partition(": ")[2] == ", ".join(listed)
    assert ops[0].body.count("| active |") == 1
    assert "| active | current finding" in ops[0].body
    assert "| unchecked | Previously failed." in ops[0].body
    if "recovered" in listed:
        assert "| recovered | Previously failed. Review before closing." in ops[0].body
        assert updated.firing == ["active"]
    else:
        assert "| recovered |" not in ops[0].body
    for op in ops[1:]:
        assert op.body.splitlines()[1:] == ["- active: current finding"]


def test_plan_ops_does_not_recreate_event_issue_closed_within_grace(mod):
    active = mod.group_by_check([_finding(mod, "gpu_xid", "10.0.1.1")])
    just_closed = {"gpu_xid": {"10.0.1.1": NOW - timedelta(minutes=20)}}
    assert mod.plan_ops([], active, NOW, "https://run/8", recently_closed=just_closed) == []
    long_ago = {"gpu_xid": {"10.0.1.1": NOW - timedelta(hours=2)}}
    ops = mod.plan_ops([], active, NOW, "https://run/8", recently_closed=long_ago)
    assert [o.kind for o in ops] == ["create"]
    # state checks are never suppressed by a recent close
    cordon = mod.group_by_check([_finding(mod, "node_cordoned", "10.0.1.1")])
    closed = {"node_cordoned": {"10.0.1.1": NOW - timedelta(minutes=20)}}
    ops = mod.plan_ops([], cordon, NOW, "https://run/8", recently_closed=closed)
    assert [o.kind for o in ops] == ["create"]


def test_plan_ops_recreates_event_issue_for_a_new_scope_during_grace(mod):
    # 10.0.1.1's XID issue was closed 20 minutes ago; a fresh XID on 10.0.1.2
    # must still open an issue, listing only the new node.
    active = mod.group_by_check(
        [_finding(mod, "gpu_xid", "10.0.1.1"), _finding(mod, "gpu_xid", "10.0.1.2")]
    )
    closed = {"gpu_xid": {"10.0.1.1": NOW - timedelta(minutes=20)}}
    ops = mod.plan_ops([], active, NOW, "https://run/9", recently_closed=closed)
    assert [(o.kind, o.title) for o in ops] == [
        ("create", "[node-health][CRIT] GPU XID error: 10.0.1.2")
    ]


@pytest.mark.parametrize(
    "firing,reported,expected",
    [
        (["B"], ["A"], ["A"]),
        (["B"], ["B"], []),
        (["B"], ["A", "B", "C"], ["A", "C"]),
        (["A", "B"], ["A", "B"], []),
        ([], ["A"], ["A"]),
    ],
)
def test_manual_close_suppresses_only_the_last_firing_xid_nodes(mod, firing, reported, expected):
    def events(nodes):
        return mod.group_by_check([_finding(mod, "gpu_xid", node) for node in nodes])

    first = NOW - timedelta(hours=2)
    last = NOW - timedelta(hours=1)
    (created,) = mod.plan_ops([], events(["A"]), first, "run")
    state = mod.parse_issue({"number": 7, "body": created.body})
    (update,) = mod.plan_ops([state], events(firing), last, "run")
    issue = {"number": 7, "body": update.body, "closed_at": _ts(last + timedelta(minutes=8))}
    assert mod.parse_issue(issue).nodes["A"] == first
    gh = FakeGitHub({"issues?state=closed": [issue]})
    opened, closed = mod.issue_states(gh)
    ops = mod.plan_ops(opened, events(reported), NOW, "run", recently_closed=closed)
    assert [op.kind for op in ops] == (["create"] if expected else [])
    if expected:
        assert ops[0].title.partition(": ")[2] == ", ".join(expected)


@pytest.mark.parametrize("reported", [[], ["A"]], ids=["quiet", "acknowledged-only"])
def test_a_quiet_xid_check_clears_grace_once_and_keeps_the_last_report(mod, reported):
    first = NOW - timedelta(days=2)
    active = {"gpu_xid": [_finding(mod, "gpu_xid", "B", "gpu3: 1 XID change(s) in the last hour")]}
    (created,) = mod.plan_ops([], active, first, "first-run")
    state = mod.parse_issue({"number": 7, "body": created.body})
    findings = mod.group_by_check([_finding(mod, "gpu_xid", node) for node in reported])
    closed = {"gpu_xid": {"A": NOW - timedelta(minutes=20)}}
    checked = {("gpu_xid", "A")}
    assert (
        mod.plan_ops([state], findings, NOW, "run", evaluated=checked, recently_closed=closed) == []
    )
    checked.add(("gpu_xid", "B"))
    ops = mod.plan_ops([state], findings, NOW, "run", evaluated=checked, recently_closed=closed)
    assert [op.kind for op in ops] == ["update"]
    assert ops[0].title == created.title
    assert (
        ops[0].body.partition(mod.MARKER_PREFIX)[0] == created.body.partition(mod.MARKER_PREFIX)[0]
    )
    issue = {"number": 7, "body": ops[0].body, "closed_at": _ts(NOW + timedelta(minutes=8))}
    updated = mod.parse_issue(issue)
    assert updated.last_seen == updated.last_comment == first
    assert updated.nodes == {"B": first}
    assert updated.firing == []
    later = NOW + timedelta(hours=1)
    assert mod.plan_ops([updated], {}, later, "run") == []
    opened, closed = mod.issue_states(FakeGitHub({"issues?state=closed": [issue]}))
    fresh = mod.plan_ops(opened, active, later, "run", recently_closed=closed)
    assert [op.kind for op in fresh] == ["create"]


def test_render_body_links_docs_when_given(mod):
    check = mod.CHECKS["node_cordoned"]
    state = mod.IssueState(0, "node_cordoned", NOW, NOW, None, {})
    body = mod.render_body(check, [], state, NOW, "https://run/1", "https://docs/readme#x")
    assert "[how this monitor works](https://docs/readme#x)" in body
    assert "docs/superpowers" not in body


@pytest.mark.parametrize("closed_minutes", [20, 60])
def test_plan_ops_preserves_event_acknowledgement_on_update(mod, closed_minutes):
    """An open issue must respect the same per-node grace window as creation."""
    first = NOW - timedelta(days=2)
    state = mod.parse_issue(
        _issue(mod, 7, "gpu_xid", first, first, last_comment=first, nodes=["10.0.1.2"])
    )
    active = mod.group_by_check(
        [_finding(mod, "gpu_xid", "10.0.1.1"), _finding(mod, "gpu_xid", "10.0.1.2")]
    )
    closed = {"gpu_xid": {"10.0.1.1": NOW - timedelta(minutes=closed_minutes)}}
    ops = mod.plan_ops([state], active, NOW, "https://run/10", recently_closed=closed)
    assert [o.kind for o in ops] == ["update", "comment"]
    parsed = mod.parse_issue({"number": 7, "body": ops[0].body})
    assert parsed.nodes["10.0.1.2"] == first
    for text in (ops[0].title, ops[0].body, ops[1].body):
        assert ("10.0.1.1" in text) == (closed_minutes == 60)
    assert ("10.0.1.1" in parsed.nodes) == (closed_minutes == 60)


@pytest.mark.parametrize("nodes", [None, 42, "10.0.1.1", ["10.0.1.1"]])
def test_issue_states_ignores_closed_markers_with_invalid_nodes(mod, nodes):
    """Malformed closed markers must not crash or contribute suppression scopes."""
    marker = json.dumps({"key": "gpu_xid", "nodes": nodes})
    malformed = {
        "number": 2,
        "closed_at": _ts(NOW),
        "body": f"{mod.MARKER_PREFIX}{marker}{mod.MARKER_SUFFIX}",
    }
    valid = _issue(mod, 3, "gpu_xid", NOW, NOW, nodes=["10.0.1.2"])
    valid["closed_at"] = _ts(NOW - timedelta(minutes=30))
    gh = FakeGitHub({"issues?state=open": [], "issues?state=closed": [malformed, valid]})
    states, recently_closed = mod.issue_states(gh)
    assert states == []
    assert recently_closed == {"gpu_xid": {"10.0.1.2": NOW - timedelta(minutes=30)}}


@pytest.mark.parametrize("firing", [None, "A", ["B"], [{}]])
def test_invalid_firing_scopes_cannot_suppress_xids(mod, firing):
    marker = json.dumps({"key": "gpu_xid", "nodes": {"A": NOW.isoformat()}, "firing": firing})
    closed = {"closed_at": _ts(NOW), "body": f"{mod.MARKER_PREFIX}{marker}{mod.MARKER_SUFFIX}"}
    _, recent = mod.issue_states(FakeGitHub({"issues?state=closed": [closed]}))
    assert not recent.get("gpu_xid")


def test_issue_states_reads_open_state_and_latest_close_per_key(mod):
    open_issue = _issue(mod, 1, "node_cordoned", NOW - timedelta(hours=3), NOW - timedelta(hours=1))
    closed_new = dict(
        _issue(
            mod,
            2,
            "gpu_xid",
            NOW - timedelta(days=1),
            NOW - timedelta(days=1),
            nodes=["10.0.1.1", "10.0.1.2"],
        )
    )
    closed_new["closed_at"] = _ts(NOW - timedelta(minutes=30))
    auto_closed_marker = json.dumps({"key": "gpu_xid", "closed": "x"})
    closed_old = {
        "number": 3,
        "closed_at": _ts(NOW - timedelta(days=2)),
        "body": f"Resolved.\n\n{mod.MARKER_PREFIX}{auto_closed_marker}{mod.MARKER_SUFFIX}",
    }
    human = {"number": 4, "closed_at": _ts(NOW), "body": "not ours"}
    gh = FakeGitHub(
        {"issues?state=open": [open_issue], "issues?state=closed": [closed_old, closed_new, human]}
    )
    states, recently_closed = mod.issue_states(gh)
    assert [s.number for s in states] == [1]
    closed_at = NOW - timedelta(minutes=30)
    assert recently_closed == {"gpu_xid": {"10.0.1.1": closed_at, "10.0.1.2": closed_at}}


def test_apply_ops_dry_run_writes_nothing(mod, capsys):
    gh = FakeGitHub({})
    ops = [
        mod.Op("create", None, "node_cordoned", "t", "b"),
        mod.Op("close", 5, "disk_full", "", "b"),
    ]
    mod.apply_ops(gh, ops, dry_run=True)
    assert gh.writes == []
    out = capsys.readouterr().out
    assert "create" in out and "close #5" in out


def test_apply_ops_performs_writes(mod):
    gh = FakeGitHub({})
    ops = [
        mod.Op("create", None, "node_cordoned", "t", "b"),
        mod.Op("update", 7, "node_cordoned", "t2", "b2"),
        mod.Op("comment", 7, "gpu_xid", "", "c"),
        mod.Op("close", 5, "disk_full", "", "b5"),
    ]
    mod.apply_ops(gh, ops, dry_run=False)
    assert gh.writes == [
        ("POST", "issues", {"title": "t", "body": "b", "labels": [mod.ISSUE_LABEL]}),
        ("PATCH", "issues/7", {"title": "t2", "body": "b2"}),
        ("POST", "issues/7/comments", {"body": "c"}),
        ("PATCH", "issues/5", {"body": "b5", "state": "closed", "state_reason": "completed"}),
    ]


# --- summary and main --------------------------------------------------------


def test_fleet_rows_one_per_h100_node_with_defaults(mod):
    prom = FakeProm(
        {
            mod.FLEET_QUERIES["ready"]: [_sample({"node": "10.0.121.183"}, 1)],
            mod.FLEET_QUERIES["cordoned"]: [_sample({"node": "10.0.98.28"}, 1)],
            mod.FLEET_QUERIES["root_pct"]: [_sample({"instance": "10.0.121.183:9100"}, 0.53)],
            mod.FLEET_QUERIES["runner_pods"]: [_sample({"node": "10.0.121.183"}, 4)],
        }
    )
    rows = mod.fleet_rows(prom, H100)
    assert [r["node"] for r in rows] == ["10.0.121.183", "10.0.98.28"]
    a, b = rows
    assert a["ready"] == 1.0 and a["cordoned"] is None
    assert a["root_pct"] == 0.53 and a["runner_pods"] == 4.0
    assert b["ready"] is None and b["cordoned"] == 1.0


def test_render_summary_mentions_findings_and_queue(mod):
    rows = [
        {
            "node": "10.0.98.28",
            "ready": None,
            "cordoned": 1.0,
            "gpus": 8.0,
            "npd_true": None,
            "npd_unknown": None,
            "root_pct": 0.1,
            "raid_pct": 0.0,
            "runner_pods": None,
            "xid_24h": 0.0,
            "oom_24h": None,
        }
    ]
    stats = mod.QueueStats(waits_min=[5.0, 70.0], queued_h100=1, sampled_runs=3, active_runs=2)
    findings = [_finding(mod, "node_cordoned", "10.0.98.28", "unschedulable for over 2h")]
    text = mod.render_summary(rows, stats, findings, NOW, mod.RUNNER_FAILURE_CHECKS)
    assert "| 10.0.98.28 |" in text
    assert "p50 38 min" in text and "p95 " in text
    assert "3 recent runs" in text and "2 queued or in-progress runs" in text
    assert "node_cordoned" in text and "10.0.98.28" in text


def _run_main(mod, monkeypatch, prom, issues):
    """Run main() against fakes; return its exit code, issue operations and job summary."""

    class FixedDatetime(datetime):
        @classmethod
        def now(cls, tz=None):
            return NOW

    gh = FakeGitHub(
        {
            "actions/runs": {"workflow_runs": []},
            **NO_ACTIVE_RUNS,
            **NO_ISSUES,
            "issues?state=open": issues,
        }
    )
    ops, summary = [], []
    monkeypatch.delenv("RUNNER_FAILURES_JSON", raising=False)
    monkeypatch.setattr(mod, "datetime", FixedDatetime)
    monkeypatch.setattr(mod, "Prom", lambda *a, **k: prom)
    monkeypatch.setattr(mod, "GitHub", lambda *a, **k: gh)
    monkeypatch.setattr(mod, "apply_ops", lambda gh, planned, dry_run: ops.extend(planned))
    monkeypatch.setattr(mod, "_write_summary", summary.append)
    code = mod.main(["--dry-run", "--repo", "x/y"])
    return code, ops, "".join(summary)


@pytest.mark.parametrize(
    "failed_query,blind_detail,expected",
    [
        ("discovery", "down", []),
        ("empty discovery", "no H100 nodes", []),
        ("unlabeled discovery", "no H100 nodes", []),
        (
            "summary",
            None,
            [("update", "node_cordoned"), ("close", "disk_full"), ("close", "node_not_ready")],
        ),
        ("node list", None, [("update", "node_cordoned"), ("close", "disk_full")]),
    ],
)
def test_main_keeps_completed_prometheus_coverage(
    mod, monkeypatch, capsys, failed_query, blind_detail, expected
):
    failing, recovered = sorted(H100)
    queries = {
        "discovery": mod.H100_NODES_QUERY,
        "summary": mod.FLEET_QUERIES["ready"],
        "node list": NODE_INFO_QUERY,
    }
    discovered = {"empty discovery": [], "unlabeled discovery": [_sample({}, 8)]}.get(
        failed_query, _discovered(sorted(H100))
    )
    prom = FakeProm(
        {
            mod.H100_NODES_QUERY: discovered,
            NODE_INFO_QUERY: [_sample({"node": node}, 1) for node in H100],
            _promql(mod, "node_cordoned"): [_sample({"node": failing}, 1)],
        }
    )
    if failed_query in queries:
        prom.table[queries[failed_query]] = mod.PromError("down")
    first = NOW - timedelta(hours=4)
    issues = [
        _issue(mod, 7, "node_cordoned", first, first, nodes=[failing, recovered]),
        _issue(mod, 8, "disk_full", first, first, nodes=[recovered]),
        _issue(mod, 9, "node_not_ready", first, first, nodes=["10.0.77.7"]),
    ]
    code, ops, summary = _run_main(mod, monkeypatch, prom, issues)

    assert code == 1
    blind = [op for op in ops if op.key == "monitor_blind"]
    if failed_query == "node list":
        assert blind == []
        assert "::error::cannot confirm node departures: down" in capsys.readouterr().out
        assert "Cannot confirm departures for 10.0.77.7." in summary
        assert "Fleet table unavailable" not in summary
    elif failed_query == "summary":
        assert blind == []
        assert "::error::fleet table skipped, node checks ran: down" in capsys.readouterr().out
        assert "Fleet table unavailable, node checks ran: down" in summary
    else:
        assert NODE_INFO_QUERY not in prom.queries
        assert [op.kind for op in blind] == ["create"]
        assert f"| prometheus | {blind_detail}" in blind[0].body
        assert "Fleet table unavailable" not in summary
    node_ops = [op for op in ops if op.key != "monitor_blind"]
    assert [(op.kind, op.key) for op in node_ops] == expected
    if node_ops:
        issue = node_ops[0]
        assert issue.title.partition(": ")[2] == failing
        assert issue.body.count(f"| {failing} |") == 1
        assert f"| {failing} | unschedulable for over 2h" in issue.body
        assert f"| {recovered} |" not in issue.body


@pytest.mark.parametrize(
    "failed,created,closed",
    [
        (["gpu_hot"], ["gpu_xid"], ["disk_full", "node_not_ready"]),
        (["node_not_ready"], ["gpu_xid"], ["disk_full", "gpu_hot"]),
        (["gpu_xid"], [], ["disk_full", "gpu_hot", "node_not_ready"]),
        (["disk_full", "gpu_hot"], ["gpu_xid"], ["node_not_ready"]),
    ],
)
def test_main_keeps_findings_and_coverage_from_each_successful_query(
    mod, monkeypatch, failed, created, closed
):
    node = "10.0.121.183"
    prom = _healthy_prom(mod)
    prom.table[NODE_INFO_QUERY] = [_sample({"node": n}, 1) for n in H100]
    prom.table[_promql(mod, "gpu_xid")] = [_sample({"Hostname": node, "gpu": "3"}, 1)]
    for key in failed:
        prom.table[_promql(mod, key)] = mod.PromError("down")
    first = NOW - timedelta(hours=4)
    issues = [
        _issue(mod, 7, "disk_full", first, first, nodes=[node]),
        _issue(mod, 8, "gpu_hot", first, first, nodes=[node]),
        _issue(mod, 9, "node_not_ready", first, first, nodes=["10.0.77.7"]),
    ]
    code, ops, summary = _run_main(mod, monkeypatch, prom, issues)

    assert code == 1
    assert [op.key for op in ops if op.key != "monitor_blind" and op.kind != "close"] == created
    assert [op.key for op in ops if op.kind == "close"] == closed
    (blind,) = [op for op in ops if op.key == "monitor_blind"]
    assert blind.kind == "create"
    assert "every node check was skipped" not in blind.body
    for key in failed:
        assert f"{key}: down" in blind.body and f"{key}: down" in summary
    if created:
        (event,) = [op for op in ops if op.key == "gpu_xid"]
        assert event.kind == "create"
        assert f"| {node} | gpu3: 1 XID change" in event.body
        assert f"`gpu_xid` {node}: gpu3: 1 XID change" in summary


@pytest.mark.parametrize(
    "discovered,listed,operations,unverified",
    [
        (sorted(H100), [], [("close", 7)], False),
        (["10.0.121.183"], ["10.0.121.183"], [("close", 7)], False),
        (["10.0.121.183"], sorted(H100), [], False),
        (["10.0.121.183"], [], [], True),
        (["10.0.121.183"], ["10.0.77.7"], [], True),
        (["10.0.121.183"], ["10.0.121.183", ""], [], True),
    ],
)
def test_main_resolves_an_alert_only_for_a_checked_or_departed_node(
    mod, monkeypatch, discovered, listed, operations, unverified
):
    first = NOW - timedelta(hours=4)
    issues = [
        _issue(mod, 7, "npd_condition", first, first, nodes=["10.0.98.28"]),
        _issue(mod, 8, "gpu_xid", first, first, nodes=["10.0.77.7"]),
        _issue(mod, 9, "runner_failed", first, first, nodes=["smg-org-review"]),
    ]
    prom = FakeProm(
        {
            mod.H100_NODES_QUERY: _discovered(discovered),
            NODE_INFO_QUERY: [_sample({"node": node}, 1) for node in listed],
        }
    )
    code, ops, summary = _run_main(mod, monkeypatch, prom, issues)
    assert code == 0
    assert [(op.kind, op.number) for op in ops] == operations
    assert prom.queries.count(NODE_INFO_QUERY) == int("10.0.98.28" not in discovered)
    if unverified:
        assert "Incomplete kube_node_info. Cannot confirm departures for 10.0.98.28." in summary
        assert "No active findings." not in summary
    else:
        assert "Cannot confirm departures" not in summary
    for op in ops:
        assert "Last detected 2026-09-20 02:17 UTC. Resolved 2026-09-20 06:17 UTC" in op.body


def test_npd_unknown_does_not_open_issues(mod):
    assert "npd_unknown" not in mod.CHECKS
    assert all('status="unknown"' not in pc.promql for pc in mod.PROM_CHECKS)


# --- failed runner snapshots -------------------------------------------------


def _runner_snapshot(pools=None, checked_at=None):
    return json.dumps(
        {
            "checked_at": (checked_at or NOW).isoformat(),
            "pools": pools
            if pools is not None
            else [
                {"name": name, "failed": 0, "examples": []}
                for name in ("1-gpu-h100", "2-gpu-h100", "4-gpu-h100", "k8s-runner-cpu")
            ],
        }
    )


def test_legacy_snapshot_reports_failures_and_only_covers_its_four_pools(mod):
    pools = json.loads(_runner_snapshot())["pools"]
    pools[0] = {
        "name": "1-gpu-h100",
        "failed": 3,
        "examples": [
            {"name": "runner-old", "reason": "InvalidPod", "message": "webhook connection refused"}
        ],
    }
    findings, evaluated = mod.runner_failure_findings(_runner_snapshot(pools), NOW)
    assert [(f.check.key, f.scope) for f in findings] == [("runner_failed", "1-gpu-h100")]
    assert "3 Failed runner(s)" in findings[0].detail
    assert "runner-old" in findings[0].detail and "connection refused" in findings[0].detail
    assert "runner_monitor_blind" in evaluated
    assert "runner_failed" not in evaluated


def test_clean_runner_snapshot_evaluates_both_checks_without_alerting(mod):
    pools = [{"name": name, "failed": 0, "examples": []} for name in mod.RUNNER_POOLS]
    findings, evaluated = mod.runner_failure_findings(_runner_snapshot(pools), NOW)
    assert findings == []
    assert evaluated == {"runner_failed", "runner_monitor_blind"}


REPO_CPU = "k8s-runner-cpu"
ORG_REVIEW = "smg-org-review"


@pytest.mark.parametrize(
    "coverage,previous,failing,minutes,operation,remaining",
    [
        ("legacy", [REPO_CPU], [], 90, ["close"], []),
        ("legacy", [ORG_REVIEW], [], 90, [], []),
        ("legacy", [REPO_CPU, ORG_REVIEW], [], 89, [], []),
        ("legacy", [REPO_CPU, ORG_REVIEW], [], 90, ["update"], [ORG_REVIEW]),
        ("legacy", [ORG_REVIEW], [REPO_CPU], 30, ["update"], [REPO_CPU, ORG_REVIEW]),
        (
            "legacy",
            [REPO_CPU, ORG_REVIEW],
            ["1-gpu-h100"],
            30,
            ["update"],
            ["1-gpu-h100", ORG_REVIEW],
        ),
        ("full", [REPO_CPU, ORG_REVIEW], [REPO_CPU], 30, ["update"], [REPO_CPU]),
        ("full", [REPO_CPU, ORG_REVIEW], [], 90, ["close"], []),
        ("missing", [REPO_CPU, ORG_REVIEW], [], 90, [], []),
    ],
)
def test_runner_issue_reconciles_checked_pools_and_preserves_unchecked_pools(
    mod, coverage, previous, failing, minutes, operation, remaining
):
    last_seen = NOW - timedelta(minutes=minutes)
    first_seen = last_seen - timedelta(hours=1)
    issue = mod.IssueState(
        7, "runner_failed", first_seen, last_seen, None, dict.fromkeys(previous, first_seen)
    )
    names = mod.RUNNER_POOLS if coverage == "full" else mod.LEGACY_POOLS
    pools = [
        {
            "name": name,
            "failed": int(name in failing),
            "examples": [{"name": "runner", "reason": "InvalidPod", "message": ""}]
            if name in failing
            else [],
        }
        for name in sorted(names)
    ]
    snapshot = "" if coverage == "missing" else _runner_snapshot(pools)
    findings, evaluated = mod.runner_failure_findings(snapshot, NOW)
    ops = mod.plan_ops([issue], mod.group_by_check(findings), NOW, "run", evaluated=evaluated)
    assert [op.kind for op in ops] == operation
    if remaining:
        updated = mod.parse_issue({"number": 7, "body": ops[0].body})
        assert updated.first_seen == first_seen
        assert updated.last_seen == (NOW if failing else last_seen)
        assert updated.nodes == {
            pool: first_seen if pool in previous else NOW for pool in remaining
        }
        assert ops[0].title.partition(": ")[2] == ", ".join(sorted(remaining))
        for pool in remaining:
            detail = "1 Failed runner" if pool in failing else "Previously failed."
            assert f"| {pool} | {detail}" in ops[0].body
        for pool in set(previous) - set(remaining):
            assert f"| {pool} |" not in ops[0].body


@pytest.mark.parametrize("coverage", ["full", "legacy", "missing", "invalid"])
def test_job_summary_identifies_pools_without_a_failure_check(mod, monkeypatch, tmp_path, coverage):
    full = [{"name": name, "failed": 0, "examples": []} for name in sorted(mod.RUNNER_POOLS)]
    snapshots = {
        "full": (_runner_snapshot(full), set()),
        "legacy": (_runner_snapshot(), mod.RUNNER_POOLS - mod.LEGACY_POOLS),
        "missing": ("", mod.RUNNER_POOLS),
        "invalid": ("{}", mod.RUNNER_POOLS),
    }
    snapshot, unchecked = snapshots[coverage]
    runner_failure_findings = mod.runner_failure_findings
    monkeypatch.setattr(
        mod, "runner_failure_findings", lambda snapshot, _: runner_failure_findings(snapshot, NOW)
    )
    monkeypatch.setattr(mod, "Prom", lambda *a, **k: _healthy_prom(mod))
    monkeypatch.setattr(
        mod,
        "GitHub",
        lambda *a, **k: FakeGitHub(
            {"actions/runs": {"workflow_runs": []}, **NO_ACTIVE_RUNS, **NO_ISSUES}
        ),
    )
    summary = tmp_path / "summary.md"
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary))
    monkeypatch.setenv("RUNNER_FAILURES_JSON", snapshot)
    assert mod.main(["--dry-run", "--repo", "x/y"]) == int(coverage == "invalid")
    coverage_lines = [
        line
        for line in summary.read_text().splitlines()
        if line.startswith("Runner failure checks skipped for")
    ]
    expected = (
        [f"Runner failure checks skipped for {', '.join(sorted(unchecked))}."] if unchecked else []
    )
    assert coverage_lines == expected


def test_incomplete_shared_snapshot_or_private_error_text_cannot_clear_alerts(mod):
    pools = [
        {"name": name, "failed": 0, "examples": []}
        for name in mod.RUNNER_POOLS
        if name != "smg-org-review"
    ]
    _, evaluated = mod.runner_failure_findings(_runner_snapshot(pools), NOW)
    assert evaluated == {"runner_monitor_blind"}

    example = {"name": "shared", "reason": "InvalidPod", "message": "private error"}
    pools.append({"name": "smg-org-review", "failed": 1, "examples": [example]})
    findings, evaluated = mod.runner_failure_findings(_runner_snapshot(pools), NOW)
    assert evaluated == {"runner_monitor_blind"}
    assert "private error" not in findings[0].detail


def test_missing_snapshot_does_not_treat_unchecked_pools_as_healthy(mod):
    findings, evaluated = mod.runner_failure_findings("", NOW)
    assert findings == [] and evaluated == set()


@pytest.mark.parametrize(
    "snapshot",
    [
        "not-json",
        "null",
        "[]",
        "{}",
        _runner_snapshot(checked_at=NOW - timedelta(hours=3)),
        _runner_snapshot(checked_at=NOW + timedelta(minutes=10)),
        _runner_snapshot(pools=[{"name": "1-gpu-h100", "failed": 0, "examples": []}]),
        _runner_snapshot(
            pools=[
                {"name": name, "failed": True, "examples": []}
                for name in ("1-gpu-h100", "2-gpu-h100", "4-gpu-h100", "k8s-runner-cpu")
            ]
        ),
    ],
)
def test_invalid_snapshot_alerts_and_cannot_close_failed_runner_issue(mod, snapshot):
    findings, evaluated = mod.runner_failure_findings(snapshot, NOW)
    assert [f.check.key for f in findings] == ["runner_monitor_blind"]
    assert evaluated == {"runner_monitor_blind"}
    old = mod.IssueState(
        99,
        "runner_failed",
        NOW - timedelta(hours=5),
        NOW - timedelta(hours=5),
        None,
        {"1-gpu-h100": NOW - timedelta(hours=5)},
    )
    ops = mod.plan_ops([old], mod.group_by_check(findings), NOW, "run", evaluated=evaluated)
    assert not any(op.kind == "close" and op.number == 99 for op in ops)


@pytest.mark.parametrize("github_summary", [False, True])
def test_main_includes_failed_runner_snapshot_in_issue_operations(
    mod, monkeypatch, capsys, tmp_path, github_summary
):
    if github_summary:
        monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(tmp_path / "summary.md"))
    else:
        monkeypatch.delenv("GITHUB_STEP_SUMMARY", raising=False)
    ops = []
    apply_ops = mod.apply_ops

    def capture_ops(gh, planned, dry_run):
        ops.extend(planned)
        apply_ops(gh, planned, dry_run)

    monkeypatch.setattr(mod, "apply_ops", capture_ops)
    pools = json.loads(_runner_snapshot())["pools"]
    pools[3] = {
        "name": "k8s-runner-cpu",
        "failed": 1,
        "examples": [
            {"name": "cpu-runner-old", "reason": "InvalidPod", "message": "connection refused"}
        ],
    }
    monkeypatch.setenv("RUNNER_FAILURES_JSON", _runner_snapshot(pools, datetime.now(UTC)))
    monkeypatch.setattr(mod, "Prom", lambda *a, **k: _healthy_prom(mod))
    monkeypatch.setattr(
        mod,
        "GitHub",
        lambda *a, **k: FakeGitHub(
            {"actions/runs": {"workflow_runs": []}, **NO_ACTIVE_RUNS, **NO_ISSUES}
        ),
    )
    assert mod.main(["--dry-run", "--repo", "x/y"]) == 0
    text = capsys.readouterr().out
    assert "runner_failed" in text
    assert [(op.kind, op.key) for op in ops] == [("create", "runner_failed")]
    assert "k8s-runner-cpu" in ops[0].title
    assert "cpu-runner-old" in ops[0].body
    assert "InvalidPod" in ops[0].body and "connection refused" in ops[0].body
