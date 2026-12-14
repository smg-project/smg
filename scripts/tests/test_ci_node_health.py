"""Tests for scripts/ci_node_health.py.

Everything here runs without network: Prometheus and GitHub are replaced by
fakes that return canned API payloads.
"""

from __future__ import annotations

import http.client
import importlib.util
import json
import re
import signal
import sys
import time
import urllib.error
from datetime import UTC, datetime, timedelta
from io import BytesIO
from pathlib import Path
from unittest.mock import Mock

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
NO_TIMEZONE = NOW.replace(tzinfo=None).isoformat()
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


def _promql(mod, key: str) -> str:
    if key in mod.FLEET_QUERIES:
        return mod.FLEET_QUERIES[key]
    return next(pc.promql for pc in mod.PROM_CHECKS if pc.check.key == key)


def _readings(mod, key, node, value):
    if key == "disk_full":
        return [
            _sample({"instance": f"{node}:9100", "mountpoint": m}, value) for m in ("/", "/raid")
        ]
    metrics = [{"node": node}]
    if key == "npd_condition":
        metrics = [{"node": node, "condition": c} for c in mod.NPD_CONDITIONS.split("|")]
    elif key.startswith("gpu_"):
        metrics = [{"Hostname": node, "gpu": str(i)} for i in range(8)]
    counts_by_key = {"gpu_xid": 60, "gpu_hot": 15, "gpu_mem_leak": 30, "node_cordoned": 120}
    count = 1 - value if key == "npd_condition" else counts_by_key.get(key)
    counts = [_sample(dict(m, sample="coverage"), count) for m in metrics if count is not None]
    return counts + [_sample(m, value) for m in metrics]


def _healthy_prom(mod) -> FakeProm:
    prom = FakeProm({mod.H100_NODES_QUERY: _discovered(sorted(H100))})
    for key, value in (("gpu_xid", 0), ("gpu_hot", 70), ("disk_full", 0.5)):
        prom.table[_promql(mod, key)] = [
            s for node in H100 for s in _readings(mod, key, node, value)
        ]
    return prom


# --- node_of ---------------------------------------------------------------


def test_node_of_prefers_node_then_hostname_then_instance(mod):
    assert mod.node_of({"node": "10.0.1.1", "Hostname": "x"}) == "10.0.1.1"
    assert mod.node_of({"Hostname": "10.0.1.2"}) == "10.0.1.2"
    assert mod.node_of({"kubernetes_node": "10.0.1.4"}) == "10.0.1.4"
    assert mod.node_of({"instance": "10.0.1.3:9100"}) == "10.0.1.3"
    assert mod.node_of({}) == ""


# --- Prometheus evaluators ---------------------------------------------------


def test_h100_nodes_uses_gpu_capacity(mod):
    assert mod.h100_nodes(FakeProm({mod.H100_NODES_QUERY: _discovered(H100)})) == (H100, set())


def test_h100_nodes_raises_when_none_report_eight_gpus(mod):
    with pytest.raises(mod.PromError, match="no H100 nodes"):
        mod.h100_nodes(FakeProm({}))


@pytest.mark.parametrize(
    "invalid,named",
    [
        (None, set()),
        (_sample({}, 8), set()),
        ({"metric": {"node": "B"}}, {"B"}),
        (_sample({"node": "B"}, 7), {"B"}),
        (_sample({"node": "B"}, "NaN"), {"B"}),
    ],
)
def test_discovery_requires_a_named_eight_gpu_reading(mod, invalid, named):
    prom = FakeProm({mod.H100_NODES_QUERY: [invalid, *_discovered(sorted(H100))]})
    assert mod.h100_nodes(prom) == (H100, named)
    with pytest.raises(mod.PromError, match="no H100 nodes"):
        mod.h100_nodes(FakeProm({mod.H100_NODES_QUERY: [invalid]}))


def test_blind_first_action_covers_an_answered_but_empty_discovery(mod):
    """Prometheus answered, so the first action neither blames it nor promises a recovery."""
    with pytest.raises(mod.PromError) as empty:
        mod.h100_nodes(FakeProm({}))
    action = mod.CHECKS["monitor_blind"].first_action
    assert f"`{empty.value}`" in action
    assert "kube-state-metrics" in action and "nvidia.com/gpu" in action
    assert "recovers on its own" not in action


def test_prom_findings_filters_to_h100_nodes(mod):
    samples = _readings(mod, "node_cordoned", "10.0.98.28", 1)
    samples.extend(_readings(mod, "node_cordoned", "10.0.108.220", 1))  # an A10 node: ignored
    prom = FakeProm({_promql(mod, "node_cordoned"): samples})
    results = mod.query_node_checks(prom)
    coverage = mod.node_coverage(H100, results, set(), listed=set(), fleet_nodes=set())
    assert coverage.checked == {("node_cordoned", "10.0.98.28")}
    assert [(f.check.key, f.scope) for f in coverage.findings] == [("node_cordoned", "10.0.98.28")]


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
    results = mod.query_node_checks(prom)
    coverage = mod.node_coverage(H100, results, set(), listed=set(), fleet_nodes=set())
    details = {f.check.key: f.detail for f in coverage.findings}
    assert details["npd_condition"] == "GpuEcc"
    assert details["gpu_xid"] == "gpu3: 2 XID change(s) in the last hour"
    assert details["disk_full"] == "/ 91% used"


def test_empty_vectors_do_not_cover_discovered_nodes(mod):
    results = mod.query_node_checks(FakeProm({}))
    coverage = mod.node_coverage(H100, results, set(), listed=set(), fleet_nodes=set())
    assert coverage.findings == []
    assert not coverage.checked


def test_registered_prom_checks_keep_healthy_series(mod):
    for pc in mod.PROM_CHECKS:
        assert mod.CHECKS[pc.check.key] is pc.check
        assert pc.check.severity in {"CRIT", "WARN"}
        assert not re.search(r"(?:[<>]=?|==|!=)\s*[\d.]+$", pc.signal)
    assert "or 0 * max by (Hostname, gpu) (DCGM_FI_DEV_FB_USED)" in _promql(mod, "gpu_mem_leak")


def _http_response(status: int, body: bytes, length: int | None = None):
    length = len(body) if length is None else length
    head = f"HTTP/1.1 {status} {http.client.responses[status]}\r\nContent-Length: {length}\r\n\r\n"
    socket = Mock()
    socket.makefile.return_value = BytesIO(head.encode() + body)
    response = http.client.HTTPResponse(socket)
    response.begin()
    return response


VALIDATION_FAILED = b'{"message": "Validation Failed"}'


def _rejected(body=None):
    body = body or _http_response(422, VALIDATION_FAILED)
    return urllib.error.HTTPError("https://api", 422, "Unprocessable Entity", {}, body)


class FailingBody(BytesIO):
    """An error reply whose read times out or is cut short, or whose close fails."""

    def __init__(self, fails: str) -> None:
        super().__init__(VALIDATION_FAILED)
        self.fails = fails

    def read(self, size: int | None = -1) -> bytes:
        if self.fails == "read":
            raise TimeoutError("timed out")
        if self.fails == "cut short":
            raise http.client.IncompleteRead(b"")
        return super().read(size)

    def close(self) -> None:
        super().close()
        if self.fails == "close":
            raise OSError("connection reset")


class StalledBody(BytesIO):
    """The server sent 240 bytes of the body and stalled."""

    def __init__(self) -> None:
        super().__init__(b"x" * 240)

    def read(self, size: int | None = -1) -> bytes:
        if size is None or size < 0 or size > len(self.getvalue()) - self.tell():
            raise AssertionError("waited for bytes the server never sent")
        return super().read(size)


# Each failure, the HTTP status of its error reply and what GitHub quotes of that reply.
TRANSPORT_FAILURES = {
    "refused": (lambda: ConnectionRefusedError("connection refused"), None, None),
    "timeout": (lambda: TimeoutError("timed out"), None, None),
    "bad status line": (lambda: http.client.BadStatusLine("bad"), None, None),
    "disconnected": (lambda: http.client.RemoteDisconnected("closed"), None, None),
    "truncated body": (lambda: _http_response(200, b'{"items": []}', length=50), None, None),
    "truncated by 422 bytes": (lambda: _http_response(201, b"{}", length=424), None, None),
    "invalid JSON": (lambda: _http_response(200, b"<html>"), None, None),
    "rejected": (_rejected, 422, VALIDATION_FAILED),
    "rejected, reply read times out": (
        lambda: _rejected(FailingBody("read")),
        422,
        "Unprocessable Entity",
    ),
    "rejected, reply cut short": (
        lambda: _rejected(FailingBody("cut short")),
        422,
        "Unprocessable Entity",
    ),
    "rejected, reply close fails": (
        lambda: _rejected(FailingBody("close")),
        422,
        VALIDATION_FAILED,
    ),
    "forbidden": (
        lambda: urllib.error.HTTPError("https://api", 403, "Forbidden", {}, BytesIO(b"{}")),
        403,
        b"{}",
    ),
    "unavailable, body stalls": (
        lambda: urllib.error.HTTPError("https://api", 503, "Unavailable", {}, StalledBody()),
        503,
        b"x" * 200,
    ),
}


def _serve(
    mod, monkeypatch, failure: str, client: str = "github"
) -> tuple[int | None, bytes | str | None]:
    make, status, quoted = TRANSPORT_FAILURES[failure]
    outcome = make()
    if client == "prometheus" and isinstance(outcome, urllib.error.HTTPError):
        outcome.fp.read = Mock()

    def urlopen(request, timeout):
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    monkeypatch.setattr(mod.urllib.request, "urlopen", urlopen)
    return status, quoted


@pytest.mark.parametrize("failure", TRANSPORT_FAILURES)
@pytest.mark.parametrize("client", ["prometheus", "github"])
def test_every_transport_failure_raises_the_client_error(mod, monkeypatch, client, failure):
    status, quoted = _serve(mod, monkeypatch, failure, client)
    error, request = {
        "prometheus": (mod.PromError, lambda: mod.Prom("http://prometheus").query("up")),
        "github": (mod.GitHubError, lambda: mod.GitHub("x/y", None).get("issues")),
    }[client]
    with pytest.raises(error) as raised:
        request()
    reply = raised.value.__cause__
    assert reply is not None
    assert (reply.code if isinstance(reply, urllib.error.HTTPError) else None) == status
    if status:
        # Prometheus shares a budget, so it quotes the reason phrase without reading the body.
        expected = quoted if client == "github" else reply.reason
        assert str(raised.value).endswith(f"-> {status}: {expected!r}")
        if client == "prometheus":
            reply.fp.read.assert_not_called()


@pytest.mark.parametrize("failure", TRANSPORT_FAILURES)
def test_only_a_422_reply_means_the_label_exists(mod, monkeypatch, failure):
    status, _ = _serve(mod, monkeypatch, failure)
    gh = mod.GitHub("x/y", "token")
    if status == 422:
        mod.ensure_label(gh, dry_run=False)
    else:
        with pytest.raises(mod.GitHubError):
            mod.ensure_label(gh, dry_run=False)


def test_prom_query_can_interrupt_a_body_that_keeps_the_socket_alive(mod, monkeypatch):
    previous = signal.getsignal(signal.SIGALRM)
    timers = []

    class SlowResponse(BytesIO):
        def read(self):
            handler = signal.getsignal(signal.SIGALRM)
            assert callable(handler) and handler is not previous
            handler(signal.SIGALRM, None)

    monkeypatch.setattr(signal, "setitimer", lambda timer, seconds: timers.append((timer, seconds)))
    monkeypatch.setattr(mod.urllib.request, "urlopen", lambda *a, **k: SlowResponse())
    with pytest.raises(mod.PromError, match="timed out"):
        mod.Prom("http://prometheus", timeout=7).query("up")
    assert timers == [(signal.ITIMER_REAL, 7), (signal.ITIMER_REAL, 0)]
    assert signal.getsignal(signal.SIGALRM) is previous


@pytest.mark.parametrize("data", [None, {}, {"result": None}, {"result": {}}])
def test_missing_result_vector_is_a_query_failure(mod, monkeypatch, data):
    response = BytesIO(json.dumps({"status": "success", "data": data}).encode())
    monkeypatch.setattr(mod.urllib.request, "urlopen", lambda *args, **kwargs: response)
    with pytest.raises(mod.PromError):
        mod.Prom("http://prometheus").query("up")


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


NO_ACTIVE_RUNS: dict[str, dict[str, list]] = {
    "actions/runs?status=queued": {"workflow_runs": []},
    "actions/runs?status=in_progress": {"workflow_runs": []},
}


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


def _xids(mod, nodes):
    return mod.group_by_check([_finding(mod, "gpu_xid", node) for node in nodes])


def _issue(mod, number, key, first_seen, last_seen, last_comment=None, nodes=None, fields=None):
    marker = {
        "key": key,
        "first_seen": first_seen.isoformat(),
        "last_seen": last_seen.isoformat(),
        "last_comment": last_comment.isoformat() if last_comment else None,
        "nodes": {n: first_seen.isoformat() for n in (nodes or [])},
        **(fields or {}),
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
    assert not state.firing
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
    assert "| 10.0.1.1 | gpu0: 1 XID change(s) in the last hour |" in ops_stale[0].body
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
    first = NOW - timedelta(hours=2)
    last = NOW - timedelta(hours=1)
    (created,) = mod.plan_ops([], _xids(mod, ["A"]), first, "run")
    state = mod.parse_issue({"number": 7, "body": created.body})
    (update,) = mod.plan_ops([state], _xids(mod, firing), last, "run")
    issue = {"number": 7, "body": update.body, "closed_at": _ts(last + timedelta(minutes=8))}
    assert mod.parse_issue(issue).nodes["A"] == first
    gh = FakeGitHub({"issues?state=closed": [issue]})
    opened, closed = mod.issue_states(gh)
    ops = mod.plan_ops(opened, _xids(mod, reported), NOW, "run", recently_closed=closed)
    assert [op.kind for op in ops] == (["create"] if expected else [])
    if expected:
        assert ops[0].title.partition(": ")[2] == ", ".join(expected)


@pytest.mark.parametrize(
    "checks,replay_minute,expected",
    [
        ([(20, ["A"], [])], 32, ["A"]),
        ([(20, ["A"], ["A"])], 32, []),
        ([(20, ["A", "C"], ["C"])], 32, ["A"]),
        ([(20, ["A", "B"], [])], 32, ["A", "B"]),
        ([(20, ["C"], [])], 59, []),
        ([(20, ["C"], [])], 60, ["A", "B"]),
        ([(20, ["A"], [])], 60, ["A", "B"]),
        ([(20, ["A"], ["A"])], 60, ["B"]),
        ([(20, ["A"], ["A"]), (40, ["A"], [])], 59, ["A"]),
        ([(20, ["A"], ["A"]), (40, ["B"], [])], 59, ["B"]),
        ([(20, ["A"], ["A"]), (40, ["A"], [])], 60, ["A", "B"]),
        ([(60, ["C"], [])], 72, ["A", "B"]),
        ([(120, ["C"], [])], 132, ["A", "B"]),
    ],
)
def test_partial_xid_check_preserves_each_unchecked_lookback(mod, checks, replay_minute, expected):
    original = _xids(mod, ["A", "B"])
    (report,) = mod.plan_ops([], original, NOW, "first")
    last_seen = NOW
    for minute, checked, firing in checks:
        when = NOW + timedelta(minutes=minute)
        state = mod.parse_issue({"number": 7, "body": report.body})
        coverage = {("gpu_xid", node) for node in checked}
        ops = mod.plan_ops([state], _xids(mod, firing), when, "partial", evaluated=coverage)
        if not ops:
            assert not firing
            continue
        (update,) = ops
        assert update.kind == "update"
        if firing:
            last_seen = when
        else:
            assert (
                update.body.partition(mod.MARKER_PREFIX)[0]
                == report.body.partition(mod.MARKER_PREFIX)[0]
            )
        report = update

    issue = {"number": 7, "body": report.body, "closed_at": _ts(when + timedelta(minutes=5))}
    updated = mod.parse_issue(issue)
    assert updated.nodes["A"] == updated.nodes["B"] == NOW
    assert updated.last_seen == last_seen and updated.last_comment == NOW
    opened, closed = mod.issue_states(FakeGitHub({"issues?state=closed": [issue]}))
    replay = NOW + timedelta(minutes=replay_minute)
    fresh = mod.plan_ops(opened, original, replay, "next", recently_closed=closed)
    assert [op.kind for op in fresh] == (["create"] if expected else [])
    if expected:
        assert fresh[0].title.partition(": ")[2] == ", ".join(expected)


@pytest.mark.parametrize("reported", [[], ["A"]], ids=["quiet", "acknowledged-only"])
def test_a_quiet_xid_check_clears_grace_once_and_keeps_the_last_report(mod, reported):
    first = NOW - timedelta(days=2)
    active = {"gpu_xid": [_finding(mod, "gpu_xid", "B", "gpu3: 1 XID change(s) in the last hour")]}
    (created,) = mod.plan_ops([], active, first, "first-run")
    state = mod.parse_issue({"number": 7, "body": created.body})
    findings = _xids(mod, reported)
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


@pytest.mark.parametrize(
    "key,reported,kind",
    [
        ("gpu_xid", [], "update"),
        ("gpu_xid", ["B"], "update"),
        ("disk_full", ["B"], "update"),
        ("disk_full", [], "close"),
    ],
)
def test_issue_writes_preserve_notes_after_the_marker(mod, key, reported, kind):
    first = NOW - timedelta(hours=4)
    issue = _issue(mod, 7, key, first, first, last_comment=first, nodes=["A"])
    notes = "\r\n\r\nOperator notes\n\n- Ticket 42\n<!-- keep this too -->"
    issue["body"] += notes
    state = mod.parse_issue(issue)
    active = mod.group_by_check([_finding(mod, key, node) for node in reported])
    (op,) = mod.plan_ops([state], active, NOW, "run")
    assert op.kind == kind
    before, marker, tail = op.body.rpartition(mod.MARKER_PREFIX)
    assert marker and tail.partition(mod.MARKER_SUFFIX)[2] == notes
    if key == "gpu_xid" and not reported:
        assert before == issue["body"].rpartition(mod.MARKER_PREFIX)[0]
        assert mod.parse_issue({"number": 7, "body": op.body}).firing == []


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


@pytest.mark.parametrize(
    "invalid",
    [
        {"first_seen": NO_TIMEZONE},
        {"last_seen": NO_TIMEZONE},
        {"last_comment": NO_TIMEZONE},
        {"last_comment": ""},
        {"nodes": {"A": NO_TIMEZONE}},
        {"nodes": None},
        {"nodes": 42},
        {"nodes": "A"},
        {"nodes": ["A"]},
        {"firing": None},
        {"firing": "A"},
        {"firing": ["B"]},
        {"firing": [{}]},
        {"unchecked_firing": ["A"]},
        {"unchecked_firing": {"B": _ts(NOW)}},
        {"firing": ["A"], "unchecked_firing": {"A": _ts(NOW)}},
        {"unchecked_firing": {"A": "invalid"}},
        {"unchecked_firing": {"A": NO_TIMEZONE}},
        {"unchecked_firing": {"A": _ts(NOW + timedelta(days=1))}},
    ],
)
def test_invalid_marker_cannot_suppress_xids_or_hide_a_valid_close(mod, invalid):
    malformed = _issue(mod, 2, "gpu_xid", NOW, NOW, nodes=["A"], fields={"firing": [], **invalid})
    malformed["closed_at"] = _ts(NOW)
    assert mod.parse_issue(malformed) is None
    valid = _issue(mod, 3, "gpu_xid", NOW, NOW, nodes=["C"])
    valid["closed_at"] = _ts(NOW)
    _, recent = mod.issue_states(FakeGitHub({"issues?state=closed": [malformed, valid]}))
    assert recent == {"gpu_xid": {"C": NOW}}


def test_issue_states_reads_open_state_and_latest_close_per_key(mod):
    open_issue = _issue(mod, 1, "node_cordoned", NOW - timedelta(hours=3), NOW - timedelta(hours=1))
    first = NOW - timedelta(days=1)
    closed_new = _issue(
        mod, 2, "gpu_xid", first, NOW - timedelta(minutes=40), nodes=["10.0.1.1", "10.0.1.2"]
    )
    closed_new["closed_at"] = _ts(NOW - timedelta(minutes=30))
    earlier = _issue(mod, 5, "gpu_xid", first, NOW - timedelta(minutes=55), nodes=["10.0.1.1"])
    earlier["closed_at"] = _ts(NOW - timedelta(minutes=50))
    expired = _issue(mod, 6, "gpu_xid", first, first, nodes=["10.0.1.2", "10.0.1.3"])
    expired["closed_at"] = _ts(NOW)
    auto_closed_marker = json.dumps({"key": "gpu_xid", "closed": "x"})
    closed_old = {
        "number": 3,
        "closed_at": _ts(NOW - timedelta(days=2)),
        "body": f"Resolved.\n\n{mod.MARKER_PREFIX}{auto_closed_marker}{mod.MARKER_SUFFIX}",
    }
    human = {"number": 4, "closed_at": _ts(NOW), "body": "not ours"}
    closed = [closed_old, closed_new, human, earlier, expired]
    gh = FakeGitHub({"issues?state=open": [open_issue], "issues?state=closed": closed})
    states, recently_closed = mod.issue_states(gh)
    assert [s.number for s in states] == [1]
    closed_at = NOW - timedelta(minutes=30)
    assert recently_closed == {"gpu_xid": {"10.0.1.1": closed_at, "10.0.1.2": closed_at}}


@pytest.mark.parametrize(
    "unchecked_age,close_age,expected",
    [
        (30, 20, []),
        (60, 20, ["unchecked"]),
        (1, 60, ["firing", "unchecked"]),
        (1, 120, ["firing", "unchecked"]),
    ],
)
def test_xid_grace_cannot_start_after_github_closed_the_issue(
    mod, unchecked_age, close_age, expected
):
    issue = _issue(
        mod,
        7,
        "gpu_xid",
        NOW - timedelta(hours=3),
        NOW,
        nodes=["firing", "unchecked"],
        fields={
            "firing": ["firing"],
            "unchecked_firing": {"unchecked": _ts(NOW - timedelta(minutes=unchecked_age))},
        },
    )
    issue["closed_at"] = _ts(NOW - timedelta(minutes=close_age))
    opened, recent = mod.issue_states(FakeGitHub({"issues?state=closed": [issue]}))
    ops = mod.plan_ops(
        opened, _xids(mod, ["firing", "unchecked"]), NOW, "run", recently_closed=recent
    )
    assert [op.title.partition(": ")[2] for op in ops] == (
        [", ".join(expected)] if expected else []
    )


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
            _promql(mod, "node_not_ready"): [_sample({"node": "10.0.121.183"}, 1)],
            mod.FLEET_QUERIES["cordoned"]: [_sample({"node": "10.0.98.28"}, 1)],
            _promql(mod, "disk_full"): [
                _sample({"instance": "10.0.121.183:9100", "mountpoint": "/"}, 0.53),
                _sample({"instance": "10.0.121.183:9100", "mountpoint": "/raid"}, 0.75),
            ],
            mod.FLEET_QUERIES["runner_pods"]: [_sample({"node": "10.0.121.183"}, 4)],
        }
    )
    fleet = mod.fleet_rows(prom, H100, mod.query_node_checks(prom))
    assert len(prom.queries) == len(set(prom.queries))
    assert fleet.current_nodes == H100 and not fleet.errors
    rows = fleet.rows
    assert [r["node"] for r in rows] == ["10.0.121.183", "10.0.98.28"]
    a, b = rows
    assert a["ready"] == 1.0 and a["cordoned"] is None
    assert a["root_pct"] == 0.53 and a["raid_pct"] == 0.75 and a["runner_pods"] == 4.0
    assert b["ready"] is None and b["cordoned"] == 1.0


def test_runner_pod_count_excludes_pods_without_a_node_assignment(mod):
    assert 'node!=""' in mod.FLEET_QUERIES["runner_pods"]


@pytest.mark.parametrize("ready,display", [(None, "-"), (0.0, "NO"), (1.0, "yes")])
def test_render_summary_distinguishes_missing_readiness_from_not_ready(mod, ready, display):
    node = "10.0.98.28"
    prom = FakeProm({mod.FLEET_QUERIES["cordoned"]: [_sample({"node": node}, 1)]})
    if ready is not None:
        prom.table[_promql(mod, "node_not_ready")] = [_sample({"node": node}, ready)]
    fleet = mod.fleet_rows(prom, {node}, mod.query_node_checks(prom))
    stats = mod.QueueStats(waits_min=[5.0, 70.0], queued_h100=1, sampled_runs=3, active_runs=2)
    findings = [_finding(mod, "node_cordoned", "10.0.98.28", "unschedulable for over 2h")]
    text = mod.render_summary(fleet, stats, findings, NOW, mod.RUNNER_FAILURE_CHECKS)
    assert f"| 10.0.98.28 | {display} | yes |" in text
    assert "p50 38 min" in text and "p95 " in text
    assert "3 recent runs" in text and "2 queued or in-progress runs" in text
    assert "node_cordoned" in text and "10.0.98.28" in text


def _fake_services(mod, monkeypatch, prom, issues=(), closed=()):
    class FixedDatetime(datetime):
        @classmethod
        def now(cls, tz=None):
            return NOW

    gh = FakeGitHub(
        {
            "actions/runs": {"workflow_runs": []},
            **NO_ACTIVE_RUNS,
            "issues?state=open": issues,
            "issues?state=closed": closed,
        }
    )
    monkeypatch.setattr(mod, "datetime", FixedDatetime)
    monkeypatch.setattr(mod, "Prom", lambda *a, **k: prom)
    monkeypatch.setattr(mod, "GitHub", lambda *a, **k: gh)


def _run_main(mod, monkeypatch, prom, issues, closed=()):
    _fake_services(mod, monkeypatch, prom, issues, closed)
    ops, summary = [], []
    monkeypatch.delenv("RUNNER_FAILURES_JSON", raising=False)
    monkeypatch.setattr(mod, "apply_ops", lambda gh, planned, dry_run: ops.extend(planned))
    monkeypatch.setattr(mod, "_write_summary", summary.append)
    code = mod.main(["--dry-run", "--repo", "x/y"])
    return code, ops, "".join(summary)


def test_main_clears_xid_grace_after_a_quiet_xid_query(mod, monkeypatch):
    first = NOW - timedelta(days=2)
    issues = [
        _issue(mod, 8, "gpu_xid", first, first, nodes=["10.0.121.183"]),
        _issue(mod, 9, "monitor_blind", first, first, nodes=["prometheus"]),
    ]
    code, ops, _ = _run_main(mod, monkeypatch, _healthy_prom(mod), issues)
    assert code == 0
    assert [(op.kind, op.number) for op in ops] == [("update", 8), ("close", 9)]
    assert mod.parse_issue({"number": 8, "body": ops[0].body}).firing == []


@pytest.mark.parametrize("failed", [False, True])
def test_empty_queries_never_resolve_alerts_on_discovered_nodes(mod, monkeypatch, failed):
    first = NOW - timedelta(hours=2)
    issues = [
        _issue(mod, 7, "node_not_ready", first, first, nodes=["A"]),
        _issue(mod, 8, "disk_full", first, first, nodes=["A"]),
    ]
    prom = FakeProm({mod.H100_NODES_QUERY: _discovered(["A"])})
    if failed:
        prom.table[_promql(mod, "gpu_hot")] = mod.PromError("down")
    code, ops, summary = _run_main(mod, monkeypatch, prom, issues)
    assert [(op.kind, op.key) for op in ops] == ([("create", "monitor_blind")] if failed else [])
    assert code == int(failed) and "| A | - |" in summary
    for key in ("node_not_ready", "disk_full"):
        assert f"Missing measurements for `{key}` on A." in summary


@pytest.mark.parametrize(
    "value", [None, [True, "1"], [float("nan"), "1"], [NOW.timestamp(), "NaN"]]
)
def test_malformed_samples_prove_neither_recovery_nor_departure(mod, monkeypatch, value):
    first = NOW - timedelta(hours=4)
    issues = [
        _issue(mod, 7, "node_not_ready", first, first, nodes=["A"]),
        _issue(mod, 8, "disk_full", first, first, nodes=["B"]),
    ]
    malformed = [{"metric": {"node": "A"}, "value": value}]
    prom = FakeProm({mod.H100_NODES_QUERY: _discovered(["A"]), NODE_INFO_QUERY: malformed})
    prom.table[_promql(mod, "node_not_ready")] = malformed
    code, ops, summary = _run_main(mod, monkeypatch, prom, issues)
    assert [(op.kind, op.key) for op in ops] == [("create", "monitor_blind")]
    assert code == 1 and "kube_node_info result is incomplete" in summary


@pytest.mark.parametrize(
    "key,healthy,firing",
    [
        ("node_not_ready", 1, 0),
        ("npd_condition", 0, 1),
        ("gpu_xid", 0, 1),
        ("gpu_row_remap_failure", 0, 1),
        ("disk_full", 0.85, 0.86),
        ("node_cordoned", 0, 1),
        ("gpu_mem_leak", 27, 28),
        ("gpu_hot", 85, 86),
    ],
)
def test_only_a_fully_measured_node_can_recover(mod, monkeypatch, key, healthy, firing):
    first = NOW - timedelta(hours=2)
    last = NOW - timedelta(minutes=10) if key == "gpu_xid" else first
    issue = _issue(mod, 7, key, first, last, last_comment=last, nodes=["A", "B"])
    partial = _readings(mod, key, "A", healthy)[:-1]
    complete = _readings(mod, key, "B", healthy)
    hit = _readings(mod, key, "C", firing)[-1]
    prom = FakeProm(
        {
            mod.H100_NODES_QUERY: _discovered(["A", "B", "C"]),
            _promql(mod, key): partial + complete + [hit],
        }
    )
    code, ops, summary = _run_main(mod, monkeypatch, prom, [issue])
    assert code == 0 and [(op.kind, op.number) for op in ops] == [("update", 7)]
    assert f"`{key}` C:" in summary and f"`{key}` B:" not in summary
    updated = mod.parse_issue({"number": 7, "body": ops[0].body})
    if key == "gpu_xid":
        assert updated.firing == ["C"] and updated.unchecked_firing == {"A": last}
    else:
        assert updated.nodes == {"A": first, "C": NOW}
        assert f"Missing measurements for `{key}` on A." in summary
        assert "| A | Previously failed." in ops[0].body and "| B |" not in ops[0].body


def test_malformed_xid_comment_time_cannot_abort_other_issue_operations(mod, monkeypatch):
    first = NOW - timedelta(days=2)
    issue = _issue(mod, 7, "gpu_xid", first, first, first.replace(tzinfo=None), nodes=["A"])
    prom = FakeProm(
        {
            mod.H100_NODES_QUERY: _discovered(["A"]),
            _promql(mod, "gpu_xid"): [_sample({"Hostname": "A", "gpu": "0"}, 1)],
            _promql(mod, "node_not_ready"): [_sample({"node": "A"}, 0)],
        }
    )
    code, ops, summary = _run_main(mod, monkeypatch, prom, [issue])
    assert code == 0
    assert [(op.kind, op.key) for op in ops] == [
        ("create", "node_not_ready"),
        ("create", "gpu_xid"),
    ]
    assert "`node_not_ready` A" in summary and "`gpu_xid` A" in summary


@pytest.mark.parametrize("stage", ["discovery", "xid", "fleet", "departures", "issue listings"])
def test_manual_close_during_collection_acknowledges_only_the_previous_report(
    mod, monkeypatch, stage
):
    first = NOW - timedelta(minutes=15)
    issue = _issue(mod, 7, "gpu_xid", first, first, last_comment=first, nodes=["A"])
    opened = [issue]
    closed = []
    xid = _promql(mod, "gpu_xid")
    prom = FakeProm(
        {
            mod.H100_NODES_QUERY: _discovered(["A", "B"]),
            xid: [_sample({"Hostname": node, "gpu": "0"}, 1) for node in ("A", "B")],
            NODE_INFO_QUERY: _discovered(["A", "B", "C"]),
        }
    )
    if stage == "departures":
        opened.append(_issue(mod, 8, "disk_full", first, first, nodes=["C"]))
    if stage == "issue listings":
        closed.append(dict(issue, closed_at=_ts(NOW)))
    else:
        closing_query = {
            "discovery": mod.H100_NODES_QUERY,
            "xid": xid,
            "fleet": mod.FLEET_QUERIES["cordoned"],
            "departures": NODE_INFO_QUERY,
        }[stage]
        query = prom.query

        def close_during_query(promql):
            if promql == closing_query:
                closed.append(dict(opened.pop(0), closed_at=_ts(NOW)))
            return query(promql)

        prom.query = close_during_query

    code, ops, summary = _run_main(mod, monkeypatch, prom, opened, closed)
    assert code == 0 and closed
    assert [(op.kind, op.number) for op in ops] == [("create", None)]
    assert mod.parse_issue({"number": 9, "body": ops[0].body}).nodes == {"B": NOW}
    assert "`gpu_xid` A" in summary and "`gpu_xid` B" in summary


def test_failed_departure_lookup_stays_visible_if_the_issue_closes(mod, monkeypatch):
    first = NOW - timedelta(hours=4)
    issues = [_issue(mod, 7, "disk_full", first, first, nodes=["B"])]
    prom = _healthy_prom(mod)
    query = prom.query

    def close_during_lookup(promql):
        if promql == NODE_INFO_QUERY:
            issues.clear()
            raise mod.PromError("timed out")
        return query(promql)

    prom.query = close_during_lookup
    code, ops, summary = _run_main(mod, monkeypatch, prom, issues)
    assert code == 1 and not ops
    assert "kube_node_info query failed (timed out)" in summary
    assert "Cannot confirm departures" not in summary


@pytest.mark.parametrize("stage", ["check", "fleet", "departures"])
def test_truncated_prometheus_response_keeps_completed_checks(mod, monkeypatch, stage):
    present, missing = sorted(H100)
    results = {
        mod.H100_NODES_QUERY: _discovered([present]),
        _promql(mod, "node_not_ready"): [_sample({"node": present}, 0)],
        NODE_INFO_QUERY: [_sample({"node": present}, 1)],
    }
    truncated = {
        "check": _promql(mod, "disk_full"),
        "fleet": mod.FLEET_QUERIES["cordoned"],
        "departures": NODE_INFO_QUERY,
    }[stage]

    def urlopen(request, timeout):
        query = mod.urllib.parse.parse_qs(request.data.decode())["query"][0]
        payload = {"status": "success", "data": {"result": results.get(query, [])}}
        body = json.dumps(payload).encode()
        headers = f"HTTP/1.1 200 OK\r\nContent-Length: {len(body)}\r\n\r\n".encode()
        socket = Mock()
        socket.makefile.return_value = BytesIO(
            headers + (body[:-1] if query == truncated else body)
        )
        response = http.client.HTTPResponse(socket)
        response.begin()
        return response

    monkeypatch.setattr(mod.urllib.request, "urlopen", urlopen)
    first = NOW - timedelta(hours=4)
    issues = [_issue(mod, 7, "disk_full", first, first, nodes=[missing])]
    code, ops, summary = _run_main(mod, monkeypatch, mod.Prom("http://prometheus"), issues)
    assert code == 1
    assert ("create", "node_not_ready") in [(op.kind, op.key) for op in ops]
    assert f"`node_not_ready` {present}: Ready is not True" in summary
    assert [op.key for op in ops if op.kind == "close"] == (
        ["disk_full"] if stage == "fleet" else []
    )
    assert ("Cannot confirm departures" in summary) == (stage == "departures")


@pytest.mark.parametrize(
    "outage,expected",
    [
        ("node_not_ready", [("create", "monitor_blind")]),
        ("npd_condition", [("create", "node_not_ready"), ("create", "monitor_blind")]),
        ("fleet", [("create", "node_not_ready"), ("update", "disk_full")]),
    ],
)
def test_prometheus_stall_leaves_time_to_publish_completed_checks(
    mod, monkeypatch, capsys, outage, expected
):
    ready = _promql(mod, "node_not_ready")
    stall = _promql(mod, "cordoned" if outage == "fleet" else outage)
    elapsed = 0.0
    requests = []

    def urlopen(request, timeout):
        nonlocal elapsed
        query = mod.urllib.parse.parse_qs(request.data.decode())["query"][0]
        requests.append(query)
        if stall in requests:
            elapsed += timeout
            raise TimeoutError("timed out")
        if query == mod.H100_NODES_QUERY:
            elapsed += 5
            samples = _discovered(["A"])
        elif query == _promql(mod, "disk_full"):
            samples = _readings(mod, "disk_full", "A", 0.5)
        else:
            samples = [_sample({"node": "A"}, 0)] if query == ready else []
        return BytesIO(json.dumps({"status": "success", "data": {"result": samples}}).encode())

    monkeypatch.setattr(time, "monotonic", lambda: elapsed)
    monkeypatch.setattr(mod.urllib.request, "urlopen", urlopen)
    first = NOW - timedelta(hours=4)
    issues = [_issue(mod, 7, "disk_full", first, first, nodes=["A", "B"])]
    code, ops, summary = _run_main(mod, monkeypatch, mod.Prom("http://prometheus"), issues)

    assert elapsed == 120
    assert NODE_INFO_QUERY not in requests
    assert code == 1 and [(op.kind, op.key) for op in ops] == expected
    assert "node checks ran" not in summary + capsys.readouterr().out
    assert "Fleet table unavailable" in summary
    if outage == "fleet":
        assert "| B | Previously failed." in ops[1].body and "| A |" not in ops[1].body
        assert "Cannot confirm departures for B." in summary
        assert "kube_node_info query failed" in summary
    else:
        assert "gpu_hot: Prometheus query budget exhausted" in ops[-1].body
        assert "gpu_hot: Prometheus query budget exhausted" in summary


@pytest.mark.parametrize(
    "queue_seconds,issue_seconds,query_seconds,departure_timeout",
    [(121.5, 0, 0, 30), (0, 15, 6, 24)],
)
def test_github_reads_do_not_spend_the_prometheus_budget(
    mod, monkeypatch, queue_seconds, issue_seconds, query_seconds, departure_timeout
):
    elapsed = 0.0
    timeouts = []
    get = FakeGitHub.get

    def timed_get(self, path, params=None):
        nonlocal elapsed
        if path == "issues":
            elapsed += issue_seconds
        elif self.key(path, params) == "actions/runs":
            elapsed += queue_seconds
        return get(self, path, params)

    def urlopen(request, timeout):
        nonlocal elapsed
        query = mod.urllib.parse.parse_qs(request.data.decode())["query"][0]
        if query == NODE_INFO_QUERY:
            timeouts.append(timeout)
        elapsed += query_seconds
        samples = _discovered(["A"]) if query in (mod.H100_NODES_QUERY, NODE_INFO_QUERY) else []
        return BytesIO(json.dumps({"status": "success", "data": {"result": samples}}).encode())

    monkeypatch.setattr(time, "monotonic", lambda: elapsed)
    monkeypatch.setattr(FakeGitHub, "get", timed_get)
    monkeypatch.setattr(mod.urllib.request, "urlopen", urlopen)
    first = NOW - timedelta(hours=4)
    issues = [_issue(mod, 7, "disk_full", first, first, nodes=["B"])]
    code, ops, summary = _run_main(mod, monkeypatch, mod.Prom("http://prometheus"), issues)
    assert timeouts == [departure_timeout]
    assert code == 0 and [(op.kind, op.number) for op in ops] == [("close", 7)]
    assert "Cannot confirm departures" not in summary


@pytest.mark.parametrize(
    "failed_query,blind_detail,expected",
    [
        ("discovery", "down", []),
        ("empty discovery", "no H100 nodes", []),
        ("unlabeled discovery", "no H100 nodes", []),
        ("invalid capacity", "no H100 nodes", []),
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
        "summary": mod.FLEET_QUERIES["cordoned"],
        "node list": NODE_INFO_QUERY,
    }
    discovered = {
        "empty discovery": [],
        "unlabeled discovery": [_sample({}, 8)],
        "invalid capacity": [{"metric": {"node": recovered}}],
    }.get(failed_query, _discovered(sorted(H100)))
    prom = FakeProm(
        {
            mod.H100_NODES_QUERY: discovered,
            NODE_INFO_QUERY: [_sample({"node": node}, 1) for node in H100],
            _promql(mod, "node_cordoned"): [
                _sample({"node": failing}, 1),
                *_readings(mod, "node_cordoned", recovered, 0),
            ],
            _promql(mod, "disk_full"): _readings(mod, "disk_full", recovered, 0.5),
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
        assert "kube_node_info query failed (down)" in summary
        assert "incomplete" not in summary.lower()
        assert "Fleet table unavailable" not in summary
    elif failed_query == "summary":
        assert blind == []
        assert "::error::fleet table skipped: cordoned: down" in capsys.readouterr().out
        assert "Fleet table unavailable" in summary and "cordoned: down" in summary
        assert "node checks ran" not in summary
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
        (["10.0.121.183", "10.0.69.208"], ["10.0.121.183"], [], True),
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
        _issue(mod, 10, "retired_check", first, first, nodes=["10.0.98.28"]),
    ]
    prom = FakeProm(
        {
            mod.H100_NODES_QUERY: _discovered(discovered),
            NODE_INFO_QUERY: [_sample({"node": node}, 1) for node in listed],
            _promql(mod, "npd_condition"): [
                s for node in discovered for s in _readings(mod, "npd_condition", node, 0)
            ],
        }
    )
    code, ops, summary = _run_main(mod, monkeypatch, prom, issues)
    assert code == 0
    assert [(op.kind, op.number) for op in ops] == operations
    assert prom.queries.count(NODE_INFO_QUERY) == int("10.0.98.28" not in discovered)
    if unverified:
        assert "Cannot confirm departures for 10.0.98.28." in summary
        assert "kube_node_info result is incomplete" in summary
        assert "No active findings." not in summary
    else:
        assert "Cannot confirm departures" not in summary
    for op in ops:
        assert "Last detected 2026-09-20 02:17 UTC. Resolved 2026-09-20 06:17 UTC" in op.body


@pytest.mark.parametrize(
    "listed,closed,unverified",
    [
        (["A"], [9], ["B"]),
        (["A", "B"], [9], []),
        (["A", "C"], [], ["B"]),
        ([], [], ["B", "C"]),
    ],
)
def test_positive_sample_on_a_missing_node_blocks_departure_for_all_its_alerts(
    mod, monkeypatch, listed, closed, unverified
):
    first = NOW - timedelta(hours=4)
    issues = [
        _issue(mod, 7, "disk_full", first, first, nodes=["B"]),
        _issue(mod, 8, "gpu_hot", first, first, nodes=["B"]),
        _issue(mod, 9, "node_cordoned", first, first, nodes=["C"]),
    ]
    prom = FakeProm(
        {
            mod.H100_NODES_QUERY: _discovered(["A"]),
            NODE_INFO_QUERY: [_sample({"node": node}, 1) for node in listed],
            _promql(mod, "node_not_ready"): [_sample({"node": "B"}, 0)],
            _promql(mod, "disk_full"): [
                _sample({"instance": f"{node}:9100", "mountpoint": "/raid"}, 0.95)
                for node in ("B", "unrelated")
            ],
        }
    )
    code, ops, summary = _run_main(mod, monkeypatch, prom, issues)
    assert code == 0
    assert [(op.kind, op.number) for op in ops] == [("update", 7)] + [("close", n) for n in closed]
    assert "| B | /raid 95% used |" in ops[0].body
    updated = mod.parse_issue({"number": 7, "body": ops[0].body})
    assert updated.nodes == {"B": first} and updated.last_seen == NOW
    assert "`disk_full` B: /raid 95% used" in summary
    assert "unrelated" not in summary and "`node_not_ready` B" not in summary
    if unverified:
        assert f"Cannot confirm departures for {', '.join(unverified)}." in summary
        if listed:
            assert "Current metrics still report" in summary
        else:
            assert "kube_node_info result is incomplete" in summary
    else:
        assert "Cannot confirm departures" not in summary


@pytest.mark.parametrize(
    "instance,identified",
    [(" :9100", False), ("\t:9100", False), (":9100", False), (" A :9100", True), (" A ", True)],
)
def test_disk_hit_requires_a_hostname_after_removing_the_port(
    mod, monkeypatch, instance, identified
):
    first = NOW - timedelta(hours=4)
    issues = [_issue(mod, 7, "disk_full", first, first, nodes=["A"])]
    prom = FakeProm(
        {
            mod.H100_NODES_QUERY: _discovered(["A"]),
            _promql(mod, "disk_full"): [_sample({"instance": instance, "mountpoint": "/"}, 0.95)],
        }
    )
    code, ops, summary = _run_main(mod, monkeypatch, prom, issues)
    if identified:
        assert code == 0 and [(op.kind, op.number) for op in ops] == [("update", 7)]
        assert "`disk_full` A: / 95% used" in summary
    else:
        assert [(op.kind, op.key) for op in ops] == [("create", "monitor_blind")]
        assert code == 1 and "disk_full: missing node identity" in summary


@pytest.mark.parametrize(
    "unidentified,identified",
    [
        (_sample({"gpu": "3"}, 96), []),
        (_sample({"Hostname": "", "gpu": "3"}, 96), ["B"]),
        (_sample({"Hostname": "  ", "gpu": "3"}, 96), []),
        ({"value": [NOW.timestamp(), "96"]}, ["C"]),
        (_sample({"Hostname": None, "gpu": "3"}, 96), ["B", "C"]),
        ({"metric": None}, ["B"]),
        (_sample({"Hostname": ["A"]}, 96), []),
    ],
)
def test_unidentified_hit_keeps_all_alerts_for_its_check(
    mod, monkeypatch, unidentified, identified
):
    first = NOW - timedelta(hours=4)
    issues = [
        _issue(mod, 7, "gpu_hot", first, first, nodes=["A", "C"]),
        _issue(mod, 8, "disk_full", first, first, nodes=["A"]),
    ]
    named = [_sample({"Hostname": node, "gpu": "0"}, 93) for node in identified]
    prom = FakeProm(
        {
            mod.H100_NODES_QUERY: _discovered(["A", "B"]),
            NODE_INFO_QUERY: _discovered(["A", "B"]),
            _promql(mod, "gpu_hot"): [unidentified, *named, *_readings(mod, "gpu_hot", "A", 71)],
            _promql(mod, "disk_full"): _readings(mod, "disk_full", "A", 0.5),
            _promql(mod, "node_not_ready"): [_sample({"node": "A"}, 0)],
        }
    )
    if not identified:
        prom.table[_promql(mod, "npd_condition")] = mod.PromError("down")
    code, ops, summary = _run_main(mod, monkeypatch, prom, issues)
    assert [op.number for op in ops if op.kind == "close"] == [8]
    assert code == 1
    assert "`monitor_blind` prometheus: gpu_hot: missing node" in summary
    assert "`node_not_ready` A" in summary
    updates = [op for op in ops if op.number == 7]
    assert [op.kind for op in updates] == (["update"] if identified else [])
    if identified:
        state = mod.parse_issue({"number": 7, "body": updates[0].body})
        assert set(state.nodes) == {"A", "C", *identified}
        for node in identified:
            assert f"`gpu_hot` {node}: gpu0: 93C" in summary


@pytest.mark.parametrize(
    "column,metric,value,failed,live",
    [
        ("node_not_ready", {"node": "B"}, 1, "npd_true", True),
        ("node_not_ready", {"node": "B"}, 0, None, True),
        ("gpus", {"node": "B"}, 7, "cordoned", True),
        ("cordoned", {"node": "B"}, 0, None, True),
        ("npd_true", {"node": "B"}, 0, None, True),
        ("npd_unknown", {"node": "B"}, 0, None, True),
        ("disk_full", {"instance": "B:9100", "mountpoint": "/"}, 0.4, None, True),
        ("disk_full", {"instance": "B:9100", "mountpoint": "/raid"}, 0.5, "npd_true", True),
        ("runner_pods", {"node": "B"}, 1, None, True),
        ("xid_24h", {"Hostname": "B"}, 1, None, False),
        ("oom_24h", {"kubernetes_node": "B"}, 1, None, False),
    ],
)
def test_only_current_fleet_samples_contradict_departure(
    mod, monkeypatch, column, metric, value, failed, live
):
    first = NOW - timedelta(hours=4)
    issues = [
        _issue(mod, 7, "disk_full", first, first, nodes=["B"]),
        _issue(mod, 8, "node_cordoned", first, first, nodes=["C"]),
    ]
    prom = FakeProm(
        {
            mod.H100_NODES_QUERY: _discovered(["A"]),
            NODE_INFO_QUERY: _discovered(["A"]),
            _promql(mod, column): [_sample(metric, value)],
        }
    )
    if failed:
        prom.table[mod.FLEET_QUERIES[failed]] = mod.PromError("down")
    code, ops, summary = _run_main(mod, monkeypatch, prom, issues)
    assert [(op.kind, op.number) for op in ops] == (
        [("close", 8)] if live else [("close", 7), ("close", 8)]
    )
    assert ("Cannot confirm departures for B." in summary) == live
    assert "| B |" not in summary
    assert code == int(bool(failed))
    assert ("Fleet table unavailable" in summary) == bool(failed)


def test_fleet_keeps_all_errors_node_identities_and_completed_checks(mod, monkeypatch, capsys):
    first = NOW - timedelta(hours=4)
    issues = [_issue(mod, 7, "disk_full", first, first, nodes=["B"])]
    prom = FakeProm(
        {
            mod.H100_NODES_QUERY: _discovered(["A"]),
            NODE_INFO_QUERY: _discovered(["A"]),
            _promql(mod, "node_not_ready"): [_sample({"node": "A"}, 0)],
            mod.FLEET_QUERIES["cordoned"]: mod.PromError("timed out"),
            mod.FLEET_QUERIES["gpus"]: [{"metric": {"node": "A"}}, _sample({"node": "B"}, 7)],
            mod.FLEET_QUERIES["oom_24h"]: mod.PromError("connection refused"),
        }
    )
    code, ops, summary = _run_main(mod, monkeypatch, prom, issues)
    assert code == 1
    assert [(op.kind, op.key) for op in ops] == [("create", "node_not_ready")]
    assert "Cannot confirm departures for B." in summary and "Fleet table unavailable" in summary
    output = capsys.readouterr().out
    for error in (
        "cordoned: timed out",
        "gpus on A: invalid sample",
        "oom_24h: connection refused",
    ):
        assert error in summary and error in output


@pytest.mark.parametrize(
    "column,sample,error,closed",
    [
        ("node_not_ready", {"value": [NOW.timestamp(), "1"]}, "ready: missing node identity", [7]),
        ("node_not_ready", None, "ready: missing node identity", [7]),
        ("gpus", {"metric": []}, "gpus: missing node identity", [7]),
        ("node_not_ready", _sample({"node": " "}, 1), "ready: missing node identity", [7]),
        ("disk_full", _sample({"instance": " :9100"}, 0.3), "disk: missing node identity", []),
        ("xid_24h", _sample({}, 0), "xid_24h: missing node identity", [7]),
        (
            "node_not_ready",
            {"metric": {"node": "A"}, "value": "10"},
            "ready on A: invalid sample",
            [7],
        ),
        (
            "node_not_ready",
            {"metric": {"node": "A"}, "value": [None, "1"]},
            "ready on A: invalid sample",
            [7],
        ),
        ("node_not_ready", _sample({"node": "A"}, float("nan")), "ready on A: invalid sample", [7]),
        ("gpus", {"metric": {"node": "B"}}, "gpus on B: invalid sample", []),
        ("gpus", _sample({"node": "B"}, float("inf")), "gpus on B: invalid sample", []),
    ],
)
def test_fleet_validates_samples_before_filtering_to_h100_nodes(
    mod, monkeypatch, capsys, column, sample, error, closed
):
    first = NOW - timedelta(hours=4)
    issues = [_issue(mod, 7, "disk_full", first, first, nodes=["B"])]
    prom = FakeProm(
        {
            mod.H100_NODES_QUERY: _discovered(["A"]),
            NODE_INFO_QUERY: _discovered(["A"]),
            _promql(mod, column): [sample],
            _promql(mod, "node_cordoned"): [_sample({"node": "A"}, 1)],
        }
    )
    code, ops, summary = _run_main(mod, monkeypatch, prom, issues)
    assert code == 1
    assert "Fleet table unavailable" in summary and "| A | NO |" not in summary
    assert error in summary and f"::error::fleet table skipped: {error}" in capsys.readouterr().out
    created = {op.key for op in ops if op.kind == "create"}
    assert created == (
        {"node_cordoned", "monitor_blind"} if column in mod.PROM_CHECK_KEYS else {"node_cordoned"}
    )
    assert [op.number for op in ops if op.kind == "close"] == closed


@pytest.mark.parametrize("matching_alert", [False, True], ids=["unrelated", "matching"])
@pytest.mark.parametrize(
    "key,samples,firing",
    [
        ("gpu_xid", [_sample({"Hostname": "B"}, 1)], True),
        ("gpu_xid", [_sample({"Hostname": "B", "gpu": ""}, 1)], True),
        ("npd_condition", [_sample({"node": "B"}, 1)], True),
        (
            "npd_condition",
            [_sample({"node": "B", "condition": name}, 1) for name in (None, "GpuEcc")],
            True,
        ),
        ("gpu_hot", [{"metric": {"Hostname": "B", "gpu": "1"}}], False),
        ("gpu_hot", [{"metric": {"Hostname": "B", "gpu": "1"}, "value": "96"}], False),
    ],
)
def test_missing_node_samples_prove_presence_but_only_matching_alerts_need_details(
    mod, monkeypatch, key, samples, firing, matching_alert
):
    first = NOW - timedelta(hours=4)
    issues = [_issue(mod, 7, "disk_full", first, first, nodes=["B"])]
    if matching_alert:
        issues.append(_issue(mod, 8, key, first, first, last_comment=first, nodes=["B"]))
    prom = FakeProm(
        {
            mod.H100_NODES_QUERY: _discovered(["A"]),
            NODE_INFO_QUERY: [_sample({"node": "A"}, 1)],
            _promql(mod, "node_not_ready"): [_sample({"node": "A"}, 0)],
            _promql(mod, key): samples,
        }
    )
    code, ops, summary = _run_main(mod, monkeypatch, prom, issues)
    assert "Cannot confirm departures for B." in summary
    assert "`node_not_ready` A" in summary
    expected = {("create", "node_not_ready")}
    if matching_alert:
        expected.add(("create", "monitor_blind"))
        if firing:
            expected.add(("update", key))
        assert (f"`{key}` B: Incomplete sample" in summary) == firing
        assert f"`monitor_blind` prometheus: {key} on B" in summary
        if len(samples) > 1:
            assert "`npd_condition` B: GpuEcc" in summary
    else:
        assert f"`{key}` B" not in summary
    assert code == int(matching_alert)
    assert {(op.kind, op.key) for op in ops} == expected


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
    findings, evaluated, _ = mod.runner_failure_findings(_runner_snapshot(pools), NOW, [], {})
    assert [(f.check.key, f.scope) for f in findings] == [("runner_failed", "1-gpu-h100")]
    assert "3 Failed runner(s)" in findings[0].detail
    assert "runner-old" in findings[0].detail and "connection refused" in findings[0].detail
    assert "runner_monitor_blind" in evaluated
    assert "runner_failed" not in evaluated


def test_clean_runner_snapshot_evaluates_both_checks_without_alerting(mod):
    pools = [{"name": name, "failed": 0, "examples": []} for name in mod.RUNNER_POOLS]
    findings, evaluated, _ = mod.runner_failure_findings(_runner_snapshot(pools), NOW, [], {})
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
    issue = mod.parse_issue(_issue(mod, 7, "runner_failed", first_seen, last_seen, nodes=previous))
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
    findings, evaluated, _ = mod.runner_failure_findings(snapshot, NOW, [issue], {})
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
    _fake_services(mod, monkeypatch, _healthy_prom(mod))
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
    _, evaluated, _ = mod.runner_failure_findings(_runner_snapshot(pools), NOW, [], {})
    assert evaluated == {"runner_monitor_blind"}

    example = {"name": "shared", "reason": "InvalidPod", "message": "private error"}
    pools.append({"name": "smg-org-review", "failed": 1, "examples": [example]})
    findings, evaluated, _ = mod.runner_failure_findings(_runner_snapshot(pools), NOW, [], {})
    assert evaluated == {"runner_monitor_blind"}
    assert "private error" not in findings[0].detail


def test_missing_snapshot_does_not_treat_unchecked_pools_as_healthy(mod):
    findings, evaluated, _ = mod.runner_failure_findings("", NOW, [], {})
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
    old = mod.IssueState(
        99,
        "runner_failed",
        NOW - timedelta(hours=5),
        NOW - timedelta(hours=5),
        None,
        {"1-gpu-h100": NOW - timedelta(hours=5)},
    )
    findings, evaluated, _ = mod.runner_failure_findings(snapshot, NOW, [old], {})
    assert [f.check.key for f in findings] == ["runner_monitor_blind"]
    assert evaluated == {"runner_monitor_blind"}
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
    monkeypatch.setenv("RUNNER_FAILURES_JSON", _runner_snapshot(pools))
    _fake_services(mod, monkeypatch, _healthy_prom(mod))
    assert mod.main(["--dry-run", "--repo", "x/y"]) == 0
    text = capsys.readouterr().out
    assert "runner_failed" in text
    assert [(op.kind, op.key) for op in ops] == [("create", "runner_failed")]
    assert "k8s-runner-cpu" in ops[0].title
    assert "cpu-runner-old" in ops[0].body
    assert "InvalidPod" in ops[0].body and "connection refused" in ops[0].body
