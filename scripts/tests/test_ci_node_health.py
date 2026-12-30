"""Tests for scripts/ci_node_health.py.

Everything here runs without network: Prometheus and GitHub are replaced by
fakes that return canned API payloads.
"""

from __future__ import annotations

import email.message
import http.client
import importlib.util
import io
import json
import sys
import urllib.error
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


def _sample(metric: dict, value: float) -> dict:
    return {"metric": metric, "value": [NOW.timestamp(), str(value)]}


class FakeProm:
    def __init__(self, table: dict[str, list[dict]]):
        self.table = table
        self.queries: list[str] = []

    def query(self, promql: str) -> list[dict]:
        self.queries.append(promql)
        return self.table.get(promql, [])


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
    findings = mod.prom_findings(prom, H100)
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
    details = {f.check.key: f.detail for f in mod.prom_findings(prom, H100)}
    assert details["npd_condition"] == "GpuEcc"
    assert details["gpu_xid"] == "gpu3: 2 XID change(s) in the last hour"
    assert details["disk_full"] == "/ 91% used"


def test_prom_findings_empty_when_healthy(mod):
    assert mod.prom_findings(FakeProm({}), H100) == []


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


def test_queue_wait_uses_job_created_to_started(mod):
    gh = FakeGitHub(
        {
            "actions/runs": {"workflow_runs": [_run(1, NOW)]},
            "actions/runs/1/jobs": {
                "jobs": [
                    _job(
                        "e2e-4gpu / run",
                        "4-gpu-h100",
                        NOW - timedelta(minutes=90),
                        NOW - timedelta(minutes=20),
                    ),
                    _job(
                        "e2e-1gpu / run",
                        "smg-org-1-gpu-h100",
                        NOW - timedelta(minutes=60),
                        NOW - timedelta(minutes=10),
                    ),
                    _job(
                        "pre-commit",
                        "k8s-runner-cpu",
                        NOW - timedelta(minutes=60),
                        NOW - timedelta(minutes=59),
                    ),
                    _job(
                        "unit-tests",
                        "smg-org-ci-cpu",
                        NOW - timedelta(minutes=60),
                        NOW - timedelta(minutes=58),
                    ),
                ]
            },
            **NO_ACTIVE_RUNS,
        }
    )
    findings, stats = mod.github_findings(gh, NOW)
    assert sorted(stats.waits_min) == [50.0, 70.0]  # the CPU jobs are not counted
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


def test_queued_h100_job_in_old_in_progress_run_is_starved(mod):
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
                    _job("e2e-4gpu / run", "4-gpu-h100", NOW - timedelta(hours=3), status="queued"),
                    _job(
                        "e2e-1gpu / run", "1-gpu-h100", NOW - timedelta(minutes=5), status="queued"
                    ),
                    _job(
                        "e2e-2gpu / run",
                        "smg-org-2-gpu-h100",
                        NOW - timedelta(hours=2),
                        status="queued",
                    ),
                ]
            },
        }
    )
    findings, stats = mod.github_findings(gh, NOW)
    assert stats.queued_h100 == 3  # queued H100 jobs of both runner families are counted
    assert stats.active_runs == 1
    assert [(f.check.key, f.scope) for f in findings] == [
        ("runner_starved", "4-gpu-h100"),
        ("runner_starved", "smg-org-2-gpu-h100"),
    ]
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
    # Prometheus was down: disk_full was not evaluated, so its issue must not
    # be closed as "resolved" even though it has been absent for two runs.
    disk = mod.parse_issue(
        _issue(mod, 2, "disk_full", NOW - timedelta(hours=4), NOW - timedelta(minutes=95))
    )
    stale = mod.parse_issue(
        _issue(mod, 3, "stale_queued_runs", NOW - timedelta(hours=4), NOW - timedelta(minutes=95))
    )
    evaluated = set(mod.CHECKS) - {pc.check.key for pc in mod.PROM_CHECKS}
    ops = mod.plan_ops([disk, stale], {}, NOW, "https://run/7", evaluated=evaluated)
    assert [(o.kind, o.number) for o in ops] == [("close", 3)]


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


def test_plan_ops_skips_update_when_all_event_scopes_are_suppressed(mod):
    """Acknowledged findings must not refresh or comment on an open event issue."""
    first = NOW - timedelta(days=2)
    state = mod.parse_issue(
        _issue(mod, 7, "gpu_xid", first, first, last_comment=first, nodes=["10.0.1.2"])
    )
    active = mod.group_by_check([_finding(mod, "gpu_xid", "10.0.1.1")])
    closed = {"gpu_xid": {"10.0.1.1": NOW - timedelta(minutes=20)}}
    assert mod.plan_ops([state], active, NOW, "https://run/11", recently_closed=closed) == []
    assert state.last_seen == first
    assert state.last_comment == first
    assert state.nodes == {"10.0.1.2": first}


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
    text = mod.render_summary(rows, stats, findings, NOW)
    assert "| 10.0.98.28 |" in text
    assert "p50 38 min" in text and "p95 " in text
    assert "3 recent runs" in text and "2 queued or in-progress runs" in text
    assert "node_cordoned" in text and "10.0.98.28" in text


def test_main_dry_run_reports_monitor_blind_when_prometheus_is_down(mod, monkeypatch, capsys):
    class DeadProm:
        def __init__(self, *a, **k):
            pass

        def query(self, promql):
            raise mod.PromError("down")

    old = datetime.now(UTC) - timedelta(hours=5)
    disk = _issue(mod, 2, "disk_full", old, old, nodes=["10.0.98.28"])
    monkeypatch.setattr(mod, "Prom", DeadProm)
    monkeypatch.setattr(
        mod,
        "GitHub",
        lambda *a, **k: FakeGitHub(
            {
                "actions/runs": {"workflow_runs": []},
                **NO_ACTIVE_RUNS,
                **NO_ISSUES,
                "issues?state=open": [disk],
            }
        ),
    )
    monkeypatch.delenv("GITHUB_STEP_SUMMARY", raising=False)
    monkeypatch.delenv("RUNNER_FAILURES_JSON", raising=False)
    rc = mod.main(["--dry-run", "--repo", "x/y"])
    out = capsys.readouterr().out
    assert rc == 1
    assert "[dry-run] create monitor_blind:" in out
    assert "[dry-run] close" not in out


def test_npd_unknown_does_not_open_issues(mod):
    assert "npd_unknown" not in mod.CHECKS
    assert all('status="unknown"' not in pc.promql for pc in mod.PROM_CHECKS)


# --- failed runner snapshots -------------------------------------------------


LEGACY_POOLS = ("1-gpu-h100", "2-gpu-h100", "4-gpu-h100", "k8s-runner-cpu")
ORGANIZATION_POOLS = (
    "smg-org-1-gpu-h100",
    "smg-org-2-gpu-h100",
    "smg-org-4-gpu-h100",
    "smg-org-ci-cpu",
    "smg-org-review",
)
ALL_POOLS = (*LEGACY_POOLS, "k8s-runner-review", *ORGANIZATION_POOLS)


def _clean_pools(names=ALL_POOLS):
    return [{"name": name, "failed": 0, "examples": []} for name in names]


def _runner_snapshot(pools=None, checked_at=None):
    return json.dumps(
        {
            "checked_at": (checked_at or NOW).isoformat(),
            "pools": pools if pools is not None else _clean_pools(),
        }
    )


def test_snapshot_pools_match_the_trigger_contract(mod):
    assert mod.RUNNER_POOLS == ALL_POOLS
    assert mod.ORGANIZATION_RUNNER_POOLS == ORGANIZATION_POOLS


def test_snapshot_reports_the_failures_of_its_pools(mod):
    pools = _clean_pools()
    pools[1] = {
        "name": "2-gpu-h100",
        "failed": 1,
        "examples": [{"name": "runner-a", "reason": "InvalidPod", "message": "refused"}],
    }
    findings, evaluated = mod.runner_failure_findings(_runner_snapshot(pools), NOW)
    assert [(f.check.key, f.scope) for f in findings] == [("runner_failed", "2-gpu-h100")]
    assert evaluated == {"runner_failed", "runner_monitor_blind"}


def test_organization_pool_failure_is_reported_without_examples(mod):
    pools = _clean_pools()
    pools[-1] = {"name": "smg-org-review", "failed": 2, "examples": []}
    findings, _ = mod.runner_failure_findings(_runner_snapshot(pools), NOW)
    assert [(f.scope, f.detail) for f in findings] == [
        ("smg-org-review", "2 Failed runner(s) occupy pool slots")
    ]


def test_failed_runner_snapshot_reports_pool_count_and_error(mod):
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
    assert evaluated == {"runner_failed", "runner_monitor_blind"}


def test_clean_runner_snapshot_evaluates_both_checks_without_alerting(mod):
    findings, evaluated = mod.runner_failure_findings(_runner_snapshot(), NOW)
    assert findings == []
    assert evaluated == {"runner_failed", "runner_monitor_blind"}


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
            pools=[{"name": name, "failed": True, "examples": []} for name in ALL_POOLS]
        ),
        _runner_snapshot(pools=_clean_pools(ALL_POOLS[:-1])),
        _runner_snapshot(pools=_clean_pools((*ALL_POOLS[:-1], ALL_POOLS[0]))),
        _runner_snapshot(pools=_clean_pools(LEGACY_POOLS)),
        _runner_snapshot(
            pools=[
                *_clean_pools(LEGACY_POOLS[:-1]),
                {
                    "name": "k8s-runner-cpu",
                    "failed": 1,
                    "examples": [{"name": "r", "reason": "Failed", "message": "evicted"}],
                },
            ]
        ),
        _runner_snapshot(pools=_clean_pools((*LEGACY_POOLS, "smg-org-review"))),
        _runner_snapshot(pools=_clean_pools((*ALL_POOLS, "smg-org-runner-cpu"))),
        _runner_snapshot(
            pools=[
                *_clean_pools(ALL_POOLS[:-1]),
                {
                    "name": "smg-org-review",
                    "failed": 1,
                    "examples": [{"name": "r", "reason": "Failed", "message": "private"}],
                },
            ]
        ),
        _runner_snapshot(
            pools=[
                *_clean_pools(ALL_POOLS[1:]),
                {"name": "1-gpu-h100", "failed": 1, "examples": []},
            ]
        ),
    ],
)
def test_refused_snapshot_alerts_and_leaves_the_failed_runner_issue_alone(mod, snapshot):
    findings, evaluated = mod.runner_failure_findings(snapshot, NOW)
    assert [f.check.key for f in findings] == ["runner_monitor_blind"]
    assert evaluated == {"runner_monitor_blind"}
    old = mod.IssueState(
        99,
        "runner_failed",
        NOW - timedelta(hours=5),
        NOW - timedelta(hours=5),
        None,
        {"k8s-runner-cpu": NOW - timedelta(hours=5), "smg-org-review": NOW - timedelta(hours=5)},
    )
    ops = mod.plan_ops([old], mod.group_by_check(findings), NOW, "run", evaluated=evaluated)
    assert not any(op.number == 99 for op in ops)


@pytest.mark.parametrize(
    ("pools", "code", "expected"),
    [
        (LEGACY_POOLS, 1, [("update", 98, "runner_monitor_blind")]),
        (None, 0, []),
        (
            ALL_POOLS,
            0,
            [("close", 99, "runner_failed"), ("close", 98, "runner_monitor_blind")],
        ),
    ],
    ids=["old trigger", "no snapshot", "ten-pool trigger"],
)
def test_main_closes_runner_issues_only_on_a_ten_pool_snapshot(
    mod, monkeypatch, pools, code, expected
):
    ops = []
    monkeypatch.setattr(mod, "apply_ops", lambda gh, planned, dry_run: ops.extend(planned))
    monkeypatch.delenv("GITHUB_STEP_SUMMARY", raising=False)
    if pools:
        snapshot = _runner_snapshot(_clean_pools(pools), datetime.now(UTC))
        monkeypatch.setenv("RUNNER_FAILURES_JSON", snapshot)
    else:
        monkeypatch.delenv("RUNNER_FAILURES_JSON", raising=False)
    first = datetime.now(UTC) - timedelta(hours=5)
    issue = _issue(mod, 99, "runner_failed", first, first, nodes=["smg-org-review"])
    blind = _issue(mod, 98, "runner_monitor_blind", first, first, nodes=["runner-status"])
    disk = _issue(mod, 97, "disk_full", first, first, nodes=["10.0.98.28"])
    stale = _issue(mod, 96, "stale_queued_runs", first, first)
    cordon = _issue(mod, 95, "node_cordoned", first, first, nodes=["10.0.98.28"])
    outage = _issue(mod, 94, "monitor_blind", first, first, nodes=["prometheus"])
    prom = FakeProm(
        {
            mod.H100_NODES_QUERY: [_sample({"node": "10.0.98.28"}, 8)],
            _promql(mod, "node_cordoned"): [_sample({"node": "10.0.98.28"}, 1)],
        }
    )
    monkeypatch.setattr(mod, "Prom", lambda *a, **k: prom)
    starved = _job("e2e", "smg-org-4-gpu-h100", first, status="queued")
    gh = FakeGitHub(
        {
            "actions/runs": {"workflow_runs": []},
            **NO_ACTIVE_RUNS,
            "actions/runs?status=in_progress": {"workflow_runs": [_run(5, first)]},
            "actions/runs/5/jobs": {"jobs": [starved]},
            **NO_ISSUES,
            "issues?state=open": [issue, blind, disk, stale, cordon, outage],
        }
    )
    monkeypatch.setattr(mod, "GitHub", lambda *a, **k: gh)
    assert mod.main(["--dry-run", "--repo", "x/y"]) == code
    assert gh.writes == []
    planned = [(op.kind, op.number, op.key) for op in ops]
    # A refused snapshot updates the open blind issue, a missing one touches neither issue,
    # and only a ten-pool snapshot closes them. The other checks run and keep their coverage
    # in every case: the cordon updates, the starved job opens one, and clear issues close.
    assert sorted(planned, key=lambda item: (item[0], item[1] or 0, item[2])) == sorted(
        [
            *expected,
            ("update", 95, "node_cordoned"),
            ("create", None, "runner_starved"),
            ("close", 97, "disk_full"),
            ("close", 96, "stale_queued_runs"),
            ("close", 94, "monitor_blind"),
        ],
        key=lambda item: (item[0], item[1] or 0, item[2]),
    )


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
    monkeypatch.setattr(
        mod,
        "Prom",
        lambda *a, **k: FakeProm({mod.H100_NODES_QUERY: [_sample({"node": "10.0.98.28"}, 8)]}),
    )
    gh = FakeGitHub({"actions/runs": {"workflow_runs": []}, **NO_ACTIVE_RUNS, **NO_ISSUES})
    monkeypatch.setattr(mod, "GitHub", lambda *a, **k: gh)
    assert mod.main(["--dry-run", "--repo", "x/y"]) == 0
    assert gh.writes == []
    text = capsys.readouterr().out
    assert "runner_failed" in text
    assert [(op.kind, op.key) for op in ops] == [("create", "runner_failed")]
    assert "k8s-runner-cpu" in ops[0].title
    assert "cpu-runner-old" in ops[0].body
    assert "InvalidPod" in ops[0].body and "connection refused" in ops[0].body


# --- #12895: preserve active alerts and survive transport/write faults -------


@pytest.mark.parametrize(
    "make_table",
    [
        lambda mod: {},
        lambda mod: {mod.H100_NODES_QUERY: [_sample({}, 8)]},
    ],
    ids=["no samples", "blank node label"],
)
def test_h100_nodes_raises_prom_error_when_discovery_is_empty(mod, make_table):
    with pytest.raises(mod.PromError):
        mod.h100_nodes(FakeProm(make_table(mod)))


def test_main_empty_node_discovery_reports_blind_and_keeps_open_prom_issues(mod, monkeypatch):
    ops = []
    monkeypatch.setattr(mod, "apply_ops", lambda gh, planned, dry_run: ops.extend(planned))
    monkeypatch.delenv("GITHUB_STEP_SUMMARY", raising=False)
    monkeypatch.delenv("RUNNER_FAILURES_JSON", raising=False)
    first = datetime.now(UTC) - timedelta(hours=5)
    disk = _issue(mod, 97, "disk_full", first, first, nodes=["10.0.98.28"])
    hot = _issue(mod, 96, "gpu_hot", first, first, nodes=["10.0.121.183"])
    not_ready = _issue(mod, 95, "node_not_ready", first, first, nodes=["10.0.98.28"])
    stale = _issue(mod, 94, "stale_queued_runs", first, first)
    monkeypatch.setattr(mod, "Prom", lambda *a, **k: FakeProm({}))
    monkeypatch.setattr(
        mod,
        "GitHub",
        lambda *a, **k: FakeGitHub(
            {
                "actions/runs": {"workflow_runs": []},
                **NO_ACTIVE_RUNS,
                **NO_ISSUES,
                "issues?state=open": [disk, hot, not_ready, stale],
            }
        ),
    )
    rc = mod.main(["--dry-run", "--repo", "x/y"])
    assert [(op.kind, op.number, op.key) for op in ops] == [
        ("create", None, "monitor_blind"),
        ("close", 94, "stale_queued_runs"),
    ]
    assert rc == 1


def test_main_partial_node_discovery_preserves_dropped_node_alerts_and_reports_gap(
    mod, monkeypatch, capsys
):
    ops = []
    monkeypatch.setattr(mod, "apply_ops", lambda gh, planned, dry_run: ops.extend(planned))
    monkeypatch.delenv("GITHUB_STEP_SUMMARY", raising=False)
    monkeypatch.delenv("RUNNER_FAILURES_JSON", raising=False)
    first = datetime.now(UTC) - timedelta(hours=5)
    # 10.0.98.28 dropped out of 8-GPU discovery (e.g. shows 7 GPUs); 10.0.121.183 is still listed.
    disk = _issue(mod, 10, "disk_full", first, first, nodes=["10.0.98.28"])
    hot = _issue(mod, 11, "gpu_hot", first, first, nodes=["10.0.98.28"])
    not_ready = _issue(mod, 12, "node_not_ready", first, first, nodes=["10.0.121.183"])
    cordon = _issue(mod, 13, "node_cordoned", first, first, nodes=["10.0.98.28", "10.0.121.183"])
    prom = FakeProm(
        {
            mod.H100_NODES_QUERY: [_sample({"node": "10.0.121.183"}, 8)],
            _promql(mod, "disk_full"): [
                _sample({"instance": "10.0.98.28:9100", "mountpoint": "/raid"}, 0.92)
            ],
            _promql(mod, "node_cordoned"): [_sample({"node": "10.0.121.183"}, 1)],
        }
    )
    monkeypatch.setattr(mod, "Prom", lambda *a, **k: prom)
    monkeypatch.setattr(
        mod,
        "GitHub",
        lambda *a, **k: FakeGitHub(
            {
                "actions/runs": {"workflow_runs": []},
                **NO_ACTIVE_RUNS,
                **NO_ISSUES,
                "issues?state=open": [disk, hot, not_ready, cordon],
            }
        ),
    )
    rc = mod.main(["--dry-run", "--repo", "x/y"])
    by_key = {(op.kind, op.number, op.key): op for op in ops}
    assert set(by_key) == {
        ("update", 10, "disk_full"),
        ("update", 13, "node_cordoned"),
        ("create", None, "node_discovery_gap"),
        ("close", 12, "node_not_ready"),
    }
    assert rc == 1
    assert "/raid 92% used" in by_key[("update", 10, "disk_full")].body
    gap_op = by_key[("create", None, "node_discovery_gap")]
    assert gap_op.title == "[node-health][WARN] H100 node left 8-GPU discovery: 10.0.98.28"
    assert "#11 gpu_hot, #13 node_cordoned" in gap_op.body
    assert "#10" not in gap_op.body and "disk_full" not in gap_op.body
    assert "held issues named in the Detail column" in gap_op.body
    assert "only once every node listed" in gap_op.body
    assert "closes on its own" in gap_op.body
    assert "| 10.0.98.28 |" in capsys.readouterr().out
    cordon_op = by_key[("update", 13, "node_cordoned")]
    assert cordon_op.title == "[node-health][WARN] H100 node cordoned: 10.0.121.183, 10.0.98.28"
    assert cordon_op.body.count("| 10.0.121.183 |") == 1
    assert "| 10.0.98.28 |" in cordon_op.body
    parsed_cordon = mod.parse_issue({"number": 13, "body": cordon_op.body})
    assert parsed_cordon and parsed_cordon.nodes == {"10.0.98.28": first, "10.0.121.183": first}


def test_plan_ops_does_not_close_or_drop_unevaluated_prom_nodes(mod):
    first = NOW - timedelta(hours=5)
    disk = mod.parse_issue(_issue(mod, 10, "disk_full", first, first, nodes=["10.0.98.28"]))
    hot = mod.parse_issue(_issue(mod, 11, "gpu_hot", first, first, nodes=["10.0.121.183"]))
    empty_nodes = mod.parse_issue(_issue(mod, 12, "node_not_ready", first, first))
    cordon = mod.parse_issue(
        _issue(mod, 13, "node_cordoned", first, first, nodes=["10.0.98.28", "10.0.121.183"])
    )
    active = mod.group_by_check([_finding(mod, "node_cordoned", "10.0.98.28", "unschedulable")])
    ops = mod.plan_ops(
        [disk, hot, cordon],
        active,
        NOW,
        "https://run/1",
        evaluated=set(mod.CHECKS),
        evaluated_nodes={"10.0.121.183"},
    )
    assert [(op.kind, op.number, op.key) for op in ops] == [
        ("update", 13, "node_cordoned"),
        ("close", 11, "gpu_hot"),
    ]
    # 10.0.121.183 was evaluated and cleared; 10.0.98.28 has a live finding (no duplicate row).
    assert ops[0].title == "[node-health][WARN] H100 node cordoned: 10.0.98.28"
    assert ops[0].body.count("| 10.0.98.28 |") == 1
    assert "10.0.121.183" not in ops[0].body
    # Empty evaluated_nodes must never close even a legacy issue with no recorded nodes.
    assert (
        mod.plan_ops(
            [empty_nodes],
            {},
            NOW,
            "https://run/2",
            evaluated=set(mod.CHECKS),
            evaluated_nodes=set(),
        )
        == []
    )


def test_main_fleet_rows_error_keeps_prom_findings_and_coverage(mod, monkeypatch, capsys):
    ops = []
    monkeypatch.setattr(mod, "apply_ops", lambda gh, planned, dry_run: ops.extend(planned))
    monkeypatch.delenv("GITHUB_STEP_SUMMARY", raising=False)
    monkeypatch.delenv("RUNNER_FAILURES_JSON", raising=False)
    first = datetime.now(UTC) - timedelta(hours=5)
    cordon = _issue(mod, 13, "node_cordoned", first, first, nodes=["10.0.98.28", "10.0.121.183"])
    disk = _issue(mod, 14, "disk_full", first, first, nodes=["10.0.121.183"])

    class FleetFailProm(FakeProm):
        def query(self, promql: str) -> list[dict]:
            if promql in mod.FLEET_QUERIES.values():
                raise mod.PromError("fleet timeout")
            return super().query(promql)

    prom = FleetFailProm(
        {
            mod.H100_NODES_QUERY: [
                _sample({"node": "10.0.98.28"}, 8),
                _sample({"node": "10.0.121.183"}, 8),
            ],
            _promql(mod, "node_cordoned"): [_sample({"node": "10.0.98.28"}, 1)],
        }
    )
    monkeypatch.setattr(mod, "Prom", lambda *a, **k: prom)
    monkeypatch.setattr(
        mod,
        "GitHub",
        lambda *a, **k: FakeGitHub(
            {
                "actions/runs": {"workflow_runs": []},
                **NO_ACTIVE_RUNS,
                **NO_ISSUES,
                "issues?state=open": [cordon, disk],
            }
        ),
    )
    assert mod.main(["--dry-run", "--repo", "x/y"]) == 1
    by_key = {(op.kind, op.number, op.key): op for op in ops}
    assert set(by_key) == {("update", 13, "node_cordoned"), ("close", 14, "disk_full")}
    cordon_op = by_key[("update", 13, "node_cordoned")]
    assert cordon_op.title == "[node-health][WARN] H100 node cordoned: 10.0.98.28"
    assert cordon_op.body.count("| 10.0.98.28 |") == 1
    assert "10.0.121.183" not in cordon_op.body
    assert "::error::fleet summary failed:" in capsys.readouterr().out


def test_plan_ops_event_update_preserves_earlier_unacknowledged_nodes(mod):
    first = NOW - timedelta(hours=5)
    discovered = {"10.0.1.1", "10.0.1.2"}
    state = mod.parse_issue(
        _issue(mod, 3, "gpu_xid", first, first, last_comment=first, nodes=["10.0.1.1"])
    )
    active = mod.group_by_check(
        [_finding(mod, "gpu_xid", "10.0.1.2", "gpu3: 2 XID change(s) in the last hour")]
    )
    ops = mod.plan_ops([state], active, NOW, "https://run/20", evaluated_nodes=discovered)
    assert [(o.kind, o.number) for o in ops] == [("update", 3)]
    assert ops[0].title == "[node-health][CRIT] GPU XID error: 10.0.1.1, 10.0.1.2"
    assert f"| 10.0.1.1 | earlier event (unacknowledged) | {mod._fmt(first)} |" in ops[0].body
    assert f"| 10.0.1.2 | gpu3: 2 XID change(s) in the last hour | {mod._fmt(NOW)} |" in ops[0].body
    parsed = mod.parse_issue({"number": 3, "body": ops[0].body})
    assert parsed and parsed.nodes == {"10.0.1.1": first, "10.0.1.2": NOW}

    # A later run past COMMENT_EVERY comments only on the currently firing node,
    # while keeping both nodes in the title, table and marker without duplicate rows.
    later = NOW + timedelta(days=2)
    again = mod.group_by_check(
        [_finding(mod, "gpu_xid", "10.0.1.1", "gpu0: 1 XID change(s) in the last hour")]
    )
    ops2 = mod.plan_ops([parsed], again, later, "https://run/21", evaluated_nodes=discovered)
    assert [(o.kind, o.number) for o in ops2] == [("update", 3), ("comment", 3)]
    assert ops2[0].title == "[node-health][CRIT] GPU XID error: 10.0.1.1, 10.0.1.2"
    assert ops2[0].body.count("| 10.0.1.1 |") == 1
    assert ops2[0].body.count("| 10.0.1.2 |") == 1
    assert "10.0.1.1" in ops2[1].body and "10.0.1.2" not in ops2[1].body
    parsed2 = mod.parse_issue({"number": 3, "body": ops2[0].body})
    assert parsed2 and parsed2.nodes == {"10.0.1.1": first, "10.0.1.2": NOW}


class _TruncatedResponse(io.BytesIO):
    def __init__(self, exc: Exception):
        super().__init__()
        self._exc = exc

    def read(self, size: int | None = -1):
        raise self._exc


def test_prom_query_wraps_incomplete_read_as_prom_error(mod, monkeypatch):
    monkeypatch.setattr(
        mod.urllib.request,
        "urlopen",
        lambda *a, **k: _TruncatedResponse(http.client.IncompleteRead(b'{"status":', 20)),
    )
    with pytest.raises(mod.PromError):
        mod.Prom("http://127.0.0.1:1").query("up")


def test_main_handles_truncated_prometheus_response_without_traceback(mod, monkeypatch, tmp_path):
    ops = []
    summary_path = tmp_path / "summary.md"
    monkeypatch.setattr(mod, "apply_ops", lambda gh, planned, dry_run: ops.extend(planned))
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary_path))
    monkeypatch.delenv("RUNNER_FAILURES_JSON", raising=False)
    monkeypatch.setattr(
        mod.urllib.request,
        "urlopen",
        lambda *a, **k: _TruncatedResponse(http.client.IncompleteRead(b'{"status":', 20)),
    )
    first = datetime.now(UTC) - timedelta(hours=5)
    disk = _issue(mod, 97, "disk_full", first, first, nodes=["10.0.98.28"])
    monkeypatch.setattr(
        mod,
        "GitHub",
        lambda *a, **k: FakeGitHub(
            {
                "actions/runs": {"workflow_runs": []},
                **NO_ACTIVE_RUNS,
                **NO_ISSUES,
                "issues?state=open": [disk],
            }
        ),
    )
    assert mod.main(["--dry-run", "--repo", "x/y"]) == 1
    assert [(op.kind, op.number, op.key) for op in ops] == [("create", None, "monitor_blind")]
    assert "monitor_blind" in summary_path.read_text(encoding="utf-8")


def test_github_request_wraps_incomplete_read_as_github_error(mod, monkeypatch):
    monkeypatch.setattr(
        mod.urllib.request,
        "urlopen",
        lambda *a, **k: _TruncatedResponse(http.client.IncompleteRead(b'{"workflow', 50)),
    )
    with pytest.raises(mod.GitHubError) as exc_info:
        mod.GitHub("x/y", "tok").get("actions/runs")
    assert getattr(exc_info.value, "status", None) is None


def test_main_handles_truncated_github_response_without_traceback(mod, monkeypatch, capsys):
    monkeypatch.delenv("GITHUB_STEP_SUMMARY", raising=False)
    monkeypatch.delenv("RUNNER_FAILURES_JSON", raising=False)
    monkeypatch.setattr(
        mod.urllib.request,
        "urlopen",
        lambda *a, **k: _TruncatedResponse(http.client.IncompleteRead(b'[{"number":', 50)),
    )
    assert mod.main(["--dry-run", "--repo", "x/y"]) == 2
    assert "::error::GET " in capsys.readouterr().out


def test_github_request_bounds_error_body_read(mod, monkeypatch):
    read_sizes: list[int | None] = []

    class BoundedBody(io.BytesIO):
        def __init__(self):
            super().__init__(b"x" * 10000)
            self.was_closed = False

        def read(self, size=None):
            read_sizes.append(size)
            return super().read(-1 if size is None else size)

        def close(self):
            self.was_closed = True
            super().close()

    body = BoundedBody()

    def raise_huge_error(*args, **kwargs):
        raise urllib.error.HTTPError(
            "https://api.github.com/x", 500, "err", email.message.Message(), body
        )

    monkeypatch.setattr(mod.urllib.request, "urlopen", raise_huge_error)
    with pytest.raises(mod.GitHubError) as exc_info:
        mod.GitHub("x/y", "tok").get("issues")
    assert read_sizes == [200]
    assert body.was_closed
    assert getattr(exc_info.value, "status", None) == 500


@pytest.mark.parametrize(
    "read_err",
    [http.client.IncompleteRead(b"part", 100), OSError("connection reset")],
    ids=["incomplete read", "os error"],
)
def test_github_request_guards_unreadable_error_body(mod, monkeypatch, read_err):
    def raise_broken_error(*args, **kwargs):
        raise urllib.error.HTTPError(
            "https://api.github.com/x",
            502,
            "bad gateway",
            email.message.Message(),
            _TruncatedResponse(read_err),
        )

    monkeypatch.setattr(mod.urllib.request, "urlopen", raise_broken_error)
    with pytest.raises(mod.GitHubError) as exc_info:
        mod.GitHub("x/y", "tok").get("issues")
    assert getattr(exc_info.value, "status", None) == 502


def test_apply_ops_continues_after_github_error_and_raises_summary(mod, capsys):
    class FlakyGitHub(FakeGitHub):
        def post(self, path, body):
            if path == "issues" and "disk_full" in body["title"]:
                raise mod.GitHubError("POST issues -> 422: validation failed")
            return super().post(path, body)

    gh = FlakyGitHub({})
    ops = [
        mod.Op("create", None, "disk_full", "disk_full title", "b1"),
        mod.Op("create", None, "node_not_ready", "not_ready title", "b2"),
        mod.Op("update", 7, "node_cordoned", "t2", "b3"),
        mod.Op("close", 5, "gpu_hot", "", "b4"),
    ]
    with pytest.raises(mod.GitHubError) as exc_info:
        mod.apply_ops(gh, ops, dry_run=False)
    assert gh.writes == [
        (
            "POST",
            "issues",
            {"title": "not_ready title", "body": "b2", "labels": [mod.ISSUE_LABEL]},
        ),
        ("PATCH", "issues/7", {"title": "t2", "body": "b3"}),
        ("PATCH", "issues/5", {"body": "b4", "state": "closed", "state_reason": "completed"}),
    ]
    assert "1 of 4" in str(exc_info.value)
    assert "::error::create disk_full:" in capsys.readouterr().out


def test_main_continues_remaining_writes_writes_summary_and_exits_2_on_partial_write_failure(
    mod, monkeypatch, tmp_path
):
    summary_path = tmp_path / "summary.md"
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary_path))
    monkeypatch.delenv("RUNNER_FAILURES_JSON", raising=False)

    class PartialWriteGitHub(FakeGitHub):
        def post(self, path, body):
            # node_not_ready is evaluated before disk_full in PROM_CHECKS, so failing
            # it first verifies that later issue writes still run.
            if path == "issues" and "H100 node not Ready" in body["title"]:
                raise mod.GitHubError("POST issues -> 422: refused")
            return super().post(path, body)

    gh = PartialWriteGitHub({"actions/runs": {"workflow_runs": []}, **NO_ACTIVE_RUNS, **NO_ISSUES})
    prom = FakeProm(
        {
            mod.H100_NODES_QUERY: [_sample({"node": "10.0.98.28"}, 8)],
            _promql(mod, "node_not_ready"): [_sample({"node": "10.0.98.28"}, 0)],
            _promql(mod, "disk_full"): [
                _sample({"instance": "10.0.98.28:9100", "mountpoint": "/"}, 0.91)
            ],
        }
    )
    monkeypatch.setattr(mod, "Prom", lambda *a, **k: prom)
    monkeypatch.setattr(mod, "GitHub", lambda *a, **k: gh)
    assert mod.main(["--repo", "x/y"]) == 2
    created_titles = [body["title"] for method, path, body in gh.writes if path == "issues"]
    assert created_titles == ["[node-health][CRIT] Node disk over 85%: 10.0.98.28"]
    summary = summary_path.read_text(encoding="utf-8")
    assert "disk_full" in summary and "node_not_ready" in summary


def test_ensure_label_ignores_only_http_422_status(mod, monkeypatch):
    def raise_500_with_422_in_body(*args, **kwargs):
        raise urllib.error.HTTPError(
            "https://api.github.com/repos/x/y/labels",
            500,
            "Internal Server Error",
            email.message.Message(),
            io.BytesIO(b'{"message":"upstream failed with trace 42201"}'),
        )

    monkeypatch.setattr(mod.urllib.request, "urlopen", raise_500_with_422_in_body)
    with pytest.raises(mod.GitHubError) as exc_info:
        mod.ensure_label(mod.GitHub("x/y", "tok"), dry_run=False)
    assert getattr(exc_info.value, "status", None) == 500

    def raise_os_error_with_422(*args, **kwargs):
        raise OSError("network error 422")

    monkeypatch.setattr(mod.urllib.request, "urlopen", raise_os_error_with_422)
    with pytest.raises(mod.GitHubError) as exc_info:
        mod.ensure_label(mod.GitHub("x/y", "tok"), dry_run=False)
    assert getattr(exc_info.value, "status", None) is None

    def raise_real_422(*args, **kwargs):
        raise urllib.error.HTTPError(
            "https://api.github.com/repos/x/y/labels",
            422,
            "Unprocessable Entity",
            email.message.Message(),
            io.BytesIO(b'{"message":"Validation Failed"}'),
        )

    monkeypatch.setattr(mod.urllib.request, "urlopen", raise_real_422)
    mod.ensure_label(mod.GitHub("x/y", "tok"), dry_run=False)


def test_main_real_outage_opens_monitor_blind_while_discovery_gap_is_open(mod, monkeypatch):
    monkeypatch.delenv("GITHUB_STEP_SUMMARY", raising=False)
    monkeypatch.delenv("RUNNER_FAILURES_JSON", raising=False)
    first = datetime.now(UTC) - timedelta(hours=5)
    hot = _issue(mod, 11, "gpu_hot", first, first, nodes=["10.0.98.28"])

    # Step 1: 10.0.98.28 leaves 8-GPU discovery while #11 stays open -> opens gap alert #50.
    ops1 = []
    monkeypatch.setattr(mod, "apply_ops", lambda gh, planned, dry_run: ops1.extend(planned))
    monkeypatch.setattr(
        mod,
        "Prom",
        lambda *a, **k: FakeProm({mod.H100_NODES_QUERY: [_sample({"node": "10.0.121.183"}, 8)]}),
    )
    monkeypatch.setattr(
        mod,
        "GitHub",
        lambda *a, **k: FakeGitHub(
            {
                "actions/runs": {"workflow_runs": []},
                **NO_ACTIVE_RUNS,
                **NO_ISSUES,
                "issues?state=open": [hot],
            }
        ),
    )
    assert mod.main(["--dry-run", "--repo", "x/y"]) == 1
    assert len(ops1) == 1 and ops1[0].kind == "create"
    # Backdate the opened gap issue past CLOSE_AFTER so a Prometheus outage would close it if
    # node_discovery_gap remained evaluated.
    gap_state = mod.parse_issue({"number": 50, "body": ops1[0].body})
    assert gap_state is not None
    gap_issue = _issue(mod, 50, gap_state.key, first, first, nodes=list(gap_state.nodes))

    # Step 2: Prometheus actually goes down while #50 is open -> must create a NEW monitor_blind
    # issue instead of editing #50, and must not close #50 or #11.
    class DeadProm:
        def __init__(self, *a, **k):
            pass

        def query(self, promql):
            raise mod.PromError("connection refused")

    ops2 = []
    monkeypatch.setattr(mod, "apply_ops", lambda gh, planned, dry_run: ops2.extend(planned))
    monkeypatch.setattr(mod, "Prom", DeadProm)
    monkeypatch.setattr(
        mod,
        "GitHub",
        lambda *a, **k: FakeGitHub(
            {
                "actions/runs": {"workflow_runs": []},
                **NO_ACTIVE_RUNS,
                **NO_ISSUES,
                "issues?state=open": [gap_issue, hot],
            }
        ),
    )
    assert mod.main(["--dry-run", "--repo", "x/y"]) == 1
    assert [(op.kind, op.number, op.key) for op in ops2] == [("create", None, "monitor_blind")]

    # Step 3: 10.0.98.28 returns to discovery (or #11 is closed) -> gap issue #50 closes.
    ops3 = []
    monkeypatch.setattr(mod, "apply_ops", lambda gh, planned, dry_run: ops3.extend(planned))
    monkeypatch.setattr(
        mod,
        "Prom",
        lambda *a, **k: FakeProm(
            {
                mod.H100_NODES_QUERY: [
                    _sample({"node": "10.0.121.183"}, 8),
                    _sample({"node": "10.0.98.28"}, 8),
                ]
            }
        ),
    )
    monkeypatch.setattr(
        mod,
        "GitHub",
        lambda *a, **k: FakeGitHub(
            {
                "actions/runs": {"workflow_runs": []},
                **NO_ACTIVE_RUNS,
                **NO_ISSUES,
                "issues?state=open": [gap_issue, hot],
            }
        ),
    )
    assert mod.main(["--dry-run", "--repo", "x/y"]) == 0
    assert [(op.kind, op.number, op.key) for op in ops3] == [
        ("close", 50, "node_discovery_gap"),
        ("close", 11, "gpu_hot"),
    ]


def test_main_omitted_node_with_only_live_alerts_does_not_open_discovery_gap(mod, monkeypatch):
    ops = []
    monkeypatch.setattr(mod, "apply_ops", lambda gh, planned, dry_run: ops.extend(planned))
    monkeypatch.delenv("GITHUB_STEP_SUMMARY", raising=False)
    monkeypatch.delenv("RUNNER_FAILURES_JSON", raising=False)
    first = datetime.now(UTC) - timedelta(hours=5)
    npd = _issue(mod, 20, "npd_condition", first, first, nodes=["10.0.98.28"])
    prom = FakeProm(
        {
            mod.H100_NODES_QUERY: [_sample({"node": "10.0.121.183"}, 8)],
            _promql(mod, "npd_condition"): [
                _sample({"node": "10.0.98.28", "condition": "GpuCount"}, 1)
            ],
        }
    )
    monkeypatch.setattr(mod, "Prom", lambda *a, **k: prom)
    monkeypatch.setattr(
        mod,
        "GitHub",
        lambda *a, **k: FakeGitHub(
            {
                "actions/runs": {"workflow_runs": []},
                **NO_ACTIVE_RUNS,
                **NO_ISSUES,
                "issues?state=open": [npd],
            }
        ),
    )
    rc = mod.main(["--dry-run", "--repo", "x/y"])
    assert [(op.kind, op.number, op.key) for op in ops] == [("update", 20, "npd_condition")]
    assert rc == 0


@pytest.mark.parametrize("xid_firing", [False, True], ids=["quiet", "new xid"])
def test_main_omitted_event_node_does_not_raise_discovery_gap_but_still_tracks_new_xid(
    mod, monkeypatch, xid_firing
):
    ops = []
    monkeypatch.setattr(mod, "apply_ops", lambda gh, planned, dry_run: ops.extend(planned))
    monkeypatch.delenv("GITHUB_STEP_SUMMARY", raising=False)
    monkeypatch.delenv("RUNNER_FAILURES_JSON", raising=False)
    first = datetime.now(UTC) - timedelta(hours=5)
    xid = _issue(mod, 3, "gpu_xid", first, first, last_comment=first, nodes=["10.0.98.28"])
    table = {mod.H100_NODES_QUERY: [_sample({"node": "10.0.121.183"}, 8)]}
    if xid_firing:
        table[_promql(mod, "gpu_xid")] = [_sample({"Hostname": "10.0.98.28", "gpu": "1"}, 1)]
    monkeypatch.setattr(mod, "Prom", lambda *a, **k: FakeProm(table))
    monkeypatch.setattr(
        mod,
        "GitHub",
        lambda *a, **k: FakeGitHub(
            {
                "actions/runs": {"workflow_runs": []},
                **NO_ACTIVE_RUNS,
                **NO_ISSUES,
                "issues?state=open": [xid],
            }
        ),
    )
    rc = mod.main(["--dry-run", "--repo", "x/y"])
    expected = [("update", 3, "gpu_xid")] if xid_firing else []
    assert [(op.kind, op.number, op.key) for op in ops] == expected
    assert rc == 0


@pytest.mark.parametrize(
    "close_query",
    [lambda mod: mod.H100_NODES_QUERY, lambda mod: mod.FLEET_QUERIES["ready"]],
    ids=["during discovery", "during fleet query"],
)
def test_main_refreshes_issue_states_before_reconciliation_after_mid_run_close(
    mod, monkeypatch, close_query
):
    ops = []
    monkeypatch.setattr(mod, "apply_ops", lambda gh, planned, dry_run: ops.extend(planned))
    monkeypatch.delenv("GITHUB_STEP_SUMMARY", raising=False)
    monkeypatch.delenv("RUNNER_FAILURES_JSON", raising=False)
    now = datetime.now(UTC)
    first = now - timedelta(hours=5)
    xid_a = _issue(mod, 7, "gpu_xid", first, first, last_comment=first, nodes=["10.0.1.1"])
    closed_a = {**xid_a, "closed_at": _ts(now)}

    gh = FakeGitHub(
        {
            "actions/runs": {"workflow_runs": []},
            **NO_ACTIVE_RUNS,
            **NO_ISSUES,
            "issues?state=open": [xid_a],
        }
    )
    trigger_query = close_query(mod)

    class CloseDuringPollingProm(FakeProm):
        def query(self, promql: str) -> list[dict]:
            if promql == trigger_query:
                gh.table["issues?state=open"] = []
                gh.table["issues?state=closed"] = [closed_a]
            return super().query(promql)

    prom = CloseDuringPollingProm(
        {
            mod.H100_NODES_QUERY: [
                _sample({"node": "10.0.1.1"}, 8),
                _sample({"node": "10.0.1.2"}, 8),
            ],
            _promql(mod, "gpu_xid"): [
                _sample({"Hostname": "10.0.1.1", "gpu": "0"}, 1),
                _sample({"Hostname": "10.0.1.2", "gpu": "3"}, 1),
            ],
        }
    )
    monkeypatch.setattr(mod, "Prom", lambda *a, **k: prom)
    monkeypatch.setattr(mod, "GitHub", lambda *a, **k: gh)
    assert mod.main(["--dry-run", "--repo", "x/y"]) == 0
    assert [(op.kind, op.number, op.key) for op in ops] == [("create", None, "gpu_xid")]
    assert ops[0].title == "[node-health][CRIT] GPU XID error: 10.0.1.2"


def test_main_mid_run_reopened_omitted_node_issue_keeps_live_sample(mod, monkeypatch):
    ops = []
    monkeypatch.setattr(mod, "apply_ops", lambda gh, planned, dry_run: ops.extend(planned))
    monkeypatch.delenv("GITHUB_STEP_SUMMARY", raising=False)
    monkeypatch.delenv("RUNNER_FAILURES_JSON", raising=False)
    first = datetime.now(UTC) - timedelta(hours=5)
    npd = _issue(mod, 5, "npd_condition", first, first, nodes=["10.0.1.9"])
    gh = FakeGitHub({"actions/runs": {"workflow_runs": []}, **NO_ACTIVE_RUNS, **NO_ISSUES})

    class ReopenDuringDiscoveryProm(FakeProm):
        def query(self, promql: str) -> list[dict]:
            if promql == mod.H100_NODES_QUERY:
                gh.table["issues?state=open"] = [npd]
            return super().query(promql)

    prom = ReopenDuringDiscoveryProm(
        {
            mod.H100_NODES_QUERY: [_sample({"node": "10.0.1.1"}, 8)],
            _promql(mod, "npd_condition"): [
                _sample({"node": "10.0.1.9", "condition": "GpuCount"}, 1)
            ],
        }
    )
    monkeypatch.setattr(mod, "Prom", lambda *a, **k: prom)
    monkeypatch.setattr(mod, "GitHub", lambda *a, **k: gh)
    rc = mod.main(["--dry-run", "--repo", "x/y"])
    assert [(op.kind, op.number, op.key) for op in ops] == [("update", 5, "npd_condition")]
    assert rc == 0


def test_apply_ops_posts_comment_after_truncated_200_patch_response(mod, monkeypatch):
    seen: list[tuple[str, str]] = []

    def fake_urlopen(req, timeout=30.0):
        seen.append((req.get_method(), req.full_url))
        return _TruncatedResponse(http.client.IncompleteRead(b'{"number":', 50))

    monkeypatch.setattr(mod.urllib.request, "urlopen", fake_urlopen)
    ops = [
        mod.Op("update", 7, "gpu_xid", "t7", "b7"),
        mod.Op("comment", 7, "gpu_xid", "", "still firing 7"),
    ]
    mod.apply_ops(mod.GitHub("x/y", "tok"), ops, dry_run=False)
    assert seen == [
        ("PATCH", "https://api.github.com/repos/x/y/issues/7"),
        ("POST", "https://api.github.com/repos/x/y/issues/7/comments"),
    ]

    # A rejected HTTP 502 PATCH still fails and skips the dependent comment.
    seen.clear()

    def reject_patch(req, timeout=30.0):
        seen.append((req.get_method(), req.full_url))
        if req.get_method() == "PATCH":
            raise urllib.error.HTTPError(
                req.full_url, 502, "bad gateway", email.message.Message(), io.BytesIO(b"upstream")
            )
        return io.BytesIO(b"{}")

    monkeypatch.setattr(mod.urllib.request, "urlopen", reject_patch)
    with pytest.raises(mod.GitHubError, match="1 of 2"):
        mod.apply_ops(mod.GitHub("x/y", "tok"), ops, dry_run=False)
    assert seen == [("PATCH", "https://api.github.com/repos/x/y/issues/7")]


def test_apply_ops_skips_comment_when_its_update_failed_and_continues_other_ops(mod, capsys):
    class FailingUpdateGitHub(FakeGitHub):
        def patch(self, path, body):
            if path == "issues/7":
                raise mod.GitHubError("PATCH issues/7 -> 502: bad gateway", status=502)
            return super().patch(path, body)

    gh = FailingUpdateGitHub({})
    ops = [
        mod.Op("update", 7, "gpu_xid", "t7", "b7"),
        mod.Op("comment", 7, "gpu_xid", "", "still firing 7"),
        mod.Op("create", None, "disk_full", "disk title", "b1"),
        mod.Op("update", 8, "gpu_xid", "t8", "b8"),
        mod.Op("comment", 8, "gpu_xid", "", "still firing 8"),
    ]
    with pytest.raises(mod.GitHubError) as exc_info:
        mod.apply_ops(gh, ops, dry_run=False)
    assert gh.writes == [
        ("POST", "issues", {"title": "disk title", "body": "b1", "labels": [mod.ISSUE_LABEL]}),
        ("PATCH", "issues/8", {"title": "t8", "body": "b8"}),
        ("POST", "issues/8/comments", {"body": "still firing 8"}),
    ]
    assert "1 of 5" in str(exc_info.value)
    out = capsys.readouterr().out
    assert "::warning::comment #7 gpu_xid:" in out


def test_prom_query_parses_success_and_rejects_malformed_payloads(mod, monkeypatch):
    expected = [{"metric": {"node": "10.0.98.28"}, "value": [1, "8"]}]
    ok_payload = json.dumps({"status": "success", "data": {"result": expected}}).encode()
    monkeypatch.setattr(mod.urllib.request, "urlopen", lambda *a, **k: io.BytesIO(ok_payload))
    assert mod.Prom("http://127.0.0.1:1").query("up") == expected

    bad_payloads = [
        None,
        [],
        {"status": "error", "error": "bad query"},
        {"status": "success", "data": {}},
        {"status": "success", "data": None},
        {"status": "success", "data": {"result": {}}},
    ]
    for bad in bad_payloads:
        raw = json.dumps(bad).encode()
        monkeypatch.setattr(mod.urllib.request, "urlopen", lambda *a, raw=raw, **k: io.BytesIO(raw))
        with pytest.raises(mod.PromError):
            mod.Prom("http://127.0.0.1:1").query("up")


def test_main_node_discovery_gap_preserves_full_held_issue_refs_over_200_chars(mod, monkeypatch):
    ops = []
    monkeypatch.setattr(mod, "apply_ops", lambda gh, planned, dry_run: ops.extend(planned))
    monkeypatch.delenv("GITHUB_STEP_SUMMARY", raising=False)
    monkeypatch.delenv("RUNNER_FAILURES_JSON", raising=False)
    first = datetime.now(UTC) - timedelta(hours=5)
    held_pairs = [
        (13001, "node_not_ready"),
        (13002, "npd_condition"),
        (13003, "disk_full"),
        (13004, "node_cordoned"),
        (13005, "gpu_mem_leak"),
        (13006, "gpu_hot"),
        (13007, "node_not_ready"),
        (13008, "gpu_row_remap_failure"),
    ]
    open_issues = [
        _issue(mod, number, key, first, first, nodes=["10.0.98.28"]) for number, key in held_pairs
    ]
    monkeypatch.setattr(
        mod,
        "Prom",
        lambda *a, **k: FakeProm({mod.H100_NODES_QUERY: [_sample({"node": "10.0.121.183"}, 8)]}),
    )
    monkeypatch.setattr(
        mod,
        "GitHub",
        lambda *a, **k: FakeGitHub(
            {
                "actions/runs": {"workflow_runs": []},
                **NO_ACTIVE_RUNS,
                **NO_ISSUES,
                "issues?state=open": open_issues,
            }
        ),
    )
    assert mod.main(["--dry-run", "--repo", "x/y"]) == 1
    assert [(op.kind, op.number, op.key) for op in ops] == [("create", None, "node_discovery_gap")]
    expected_refs = ", ".join(f"#{number} {key}" for number, key in held_pairs)
    expected_detail = f"omitted from 8-GPU discovery; open alert(s) held: {expected_refs}"
    assert len(expected_detail) > 200
    assert f"| 10.0.98.28 | {expected_detail} |" in ops[0].body


# --- scoped runs -------------------------------------------------------------


def test_scope_check_sets_partition_all_checks(mod):
    groups = (mod.PROM_SCOPE_CHECK_KEYS, mod.GITHUB_CHECK_KEYS, mod.RUNNER_FAILURE_CHECKS)
    assert set().union(*groups) == set(mod.CHECKS)
    assert sum(len(group) for group in groups) == len(mod.CHECKS)


def test_main_github_and_runners_scope_skips_prometheus_and_preserves_prom_issues(
    mod, monkeypatch, tmp_path
):
    summary_path = tmp_path / "summary.md"
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary_path))
    monkeypatch.setattr(
        mod,
        "Prom",
        lambda *a, **k: pytest.fail("Prometheus must not be queried in github-and-runners scope"),
    )
    first = datetime.now(UTC) - timedelta(hours=5)
    open_issues = [
        _issue(mod, 10, "disk_full", first, first, nodes=["10.0.98.28"]),
        _issue(mod, 11, "node_cordoned", first, first, nodes=["10.0.98.28"]),
        _issue(mod, 12, "monitor_blind", first, first, nodes=["prometheus"]),
        _issue(mod, 13, "node_discovery_gap", first, first, nodes=["10.0.98.28"]),
        _issue(mod, 20, "stale_queued_runs", first, first),
        _issue(mod, 21, "runner_failed", first, first, nodes=["smg-org-ci-cpu"]),
        _issue(mod, 22, "runner_monitor_blind", first, first, nodes=["runner-status"]),
    ]
    starved = _job("e2e", "smg-org-4-gpu-h100", first, status="queued")
    gh_table = {
        "actions/runs": {"workflow_runs": []},
        **NO_ACTIVE_RUNS,
        "actions/runs?status=in_progress": {"workflow_runs": [_run(5, first)]},
        "actions/runs/5/jobs": {"jobs": [starved]},
        **NO_ISSUES,
        "issues?state=open": open_issues,
    }
    monkeypatch.setattr(mod, "GitHub", lambda *a, **k: FakeGitHub(gh_table))

    # Clean snapshot: creates runner_starved, closes cleared GitHub/runner issues, keeps Prom issues.
    ops = []
    monkeypatch.setattr(mod, "apply_ops", lambda gh, planned, dry_run: ops.extend(planned))
    monkeypatch.setenv("RUNNER_FAILURES_JSON", _runner_snapshot(checked_at=datetime.now(UTC)))
    assert mod.main(["--dry-run", "--scope", "github-and-runners", "--repo", "x/y"]) == 0
    assert sorted((op.kind, op.number or 0, op.key) for op in ops) == sorted(
        [
            ("create", 0, "runner_starved"),
            ("close", 20, "stale_queued_runs"),
            ("close", 21, "runner_failed"),
            ("close", 22, "runner_monitor_blind"),
        ]
    )
    summary = summary_path.read_text(encoding="utf-8")
    assert "## H100 CI node health (github-and-runners)" in summary
    assert "| Node | Ready |" not in summary
    assert "Queued now: 1." in summary

    # Failing pool updates runner_failed; malformed snapshot alerts blind without closing runner_failed.
    gh_table["actions/runs?status=in_progress"] = {"workflow_runs": []}
    gh_table["issues?state=open"] = [open_issues[0], open_issues[5]]
    pools = _clean_pools()
    pools[-2] = {"name": "smg-org-ci-cpu", "failed": 4, "examples": []}
    monkeypatch.setenv("RUNNER_FAILURES_JSON", _runner_snapshot(pools, datetime.now(UTC)))
    ops.clear()
    assert mod.main(["--dry-run", "--scope", "github-and-runners", "--repo", "x/y"]) == 0
    assert [(op.kind, op.number, op.key) for op in ops] == [("update", 21, "runner_failed")]

    monkeypatch.setenv("RUNNER_FAILURES_JSON", "not-json")
    ops.clear()
    assert mod.main(["--dry-run", "--scope", "github-and-runners", "--repo", "x/y"]) == 1
    assert [(op.kind, op.number, op.key) for op in ops] == [
        ("create", None, "runner_monitor_blind")
    ]


def test_main_prometheus_scope_skips_github_and_runners_and_preserves_their_issues(
    mod, monkeypatch, tmp_path
):
    ops = []
    summary_path = tmp_path / "summary.md"
    monkeypatch.setattr(mod, "apply_ops", lambda gh, planned, dry_run: ops.extend(planned))
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary_path))
    monkeypatch.setenv("RUNNER_FAILURES_JSON", "not-json")  # must be ignored by prometheus scope
    first = datetime.now(UTC) - timedelta(hours=5)
    open_issues = [
        _issue(mod, 10, "disk_full", first, first, nodes=["10.0.98.28"]),
        _issue(mod, 11, "node_cordoned", first, first, nodes=["10.0.98.28"]),
        _issue(mod, 12, "monitor_blind", first, first, nodes=["prometheus"]),
        _issue(mod, 13, "node_discovery_gap", first, first, nodes=["10.0.98.28"]),
        _issue(mod, 20, "runner_starved", first, first, nodes=["smg-org-4-gpu-h100"]),
        _issue(mod, 21, "queue_wait", first, first, nodes=["github"]),
        _issue(mod, 22, "stale_queued_runs", first, first, nodes=["github"]),
        _issue(mod, 23, "runner_failed", first, first, nodes=["smg-org-ci-cpu"]),
        _issue(mod, 24, "runner_monitor_blind", first, first, nodes=["runner-status"]),
    ]
    prom = FakeProm(
        {
            mod.H100_NODES_QUERY: [_sample({"node": "10.0.98.28"}, 8)],
            _promql(mod, "node_cordoned"): [_sample({"node": "10.0.98.28"}, 1)],
        }
    )
    monkeypatch.setattr(mod, "Prom", lambda *a, **k: prom)
    gh = FakeGitHub({**NO_ISSUES, "issues?state=open": open_issues})
    requested_paths: list[str] = []
    orig_get = gh.get
    gh.get = lambda path, params=None: (requested_paths.append(path), orig_get(path, params))[1]
    monkeypatch.setattr(mod, "GitHub", lambda *a, **k: gh)
    assert mod.main(["--dry-run", "--scope", "prometheus", "--repo", "x/y"]) == 0
    assert all(not path.startswith("actions/") for path in requested_paths)
    assert sorted((op.kind, op.number or 0, op.key) for op in ops) == sorted(
        [
            ("update", 11, "node_cordoned"),
            ("close", 10, "disk_full"),
            ("close", 12, "monitor_blind"),
            ("close", 13, "node_discovery_gap"),
        ]
    )
    summary = summary_path.read_text(encoding="utf-8")
    assert "## H100 CI node health (prometheus)" in summary
    assert "| 10.0.98.28 |" in summary
    assert "Runner queue wait" not in summary and "No H100 jobs started" not in summary

    # Prometheus outage opens monitor_blind without closing Prom, gap, GitHub, or runner issues.
    class DeadProm:
        def __init__(self, *a, **k):
            pass

        def query(self, promql):
            raise mod.PromError("connection refused")

    monkeypatch.setattr(mod, "Prom", DeadProm)
    gh.table["issues?state=open"] = [
        open_issues[0],
        open_issues[3],
        open_issues[4],
        open_issues[7],
    ]
    ops.clear()
    assert mod.main(["--dry-run", "--scope", "prometheus", "--repo", "x/y"]) == 1
    assert [(op.kind, op.number, op.key) for op in ops] == [("create", None, "monitor_blind")]
