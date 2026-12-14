#!/usr/bin/env python3
"""Hourly health monitor for the H100 CI nodes.

Reads Prometheus (node-problem-detector, DCGM, node-exporter, kube-state-metrics)
and the GitHub Actions API, evaluates the checks documented in
scripts/k8s-runner-resources/README.md (section "CI node health monitor"), and
keeps one GitHub issue per active check under the ``ci-node-health`` label. Slack is fed by
the GitHub Slack app subscribed to that label, so the only notifications are
"issue opened" and "issue closed".

The in-cluster CPU runner selected by ``SMG_RUNNER_CPU`` reaches Prometheus over
its ClusterIP without auth. Needs no kubeconfig and no secret beyond GITHUB_TOKEN.

Usage:
    ci_node_health.py [--dry-run] [--prom-url URL] [--repo OWNER/NAME]

Environment:
    GITHUB_TOKEN         required to write issues (reads work without it)
    GITHUB_REPOSITORY    default for --repo
    PROM_URL             default for --prom-url
    RUNNER_FAILURES_JSON  bounded status snapshot collected by the cluster trigger
    GITHUB_STEP_SUMMARY  when set, the fleet summary is appended there
    GITHUB_SERVER_URL, GITHUB_REPOSITORY, GITHUB_RUN_ID  build the run link
"""

from __future__ import annotations

import argparse
import contextlib
import http.client
import json
import math
import os
import signal
import statistics
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import deque
from collections.abc import Callable, Iterable, Set
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime, timedelta

ISSUE_LABEL = "ci-node-health"
REPO_H100_LABELS = {"1-gpu-h100", "2-gpu-h100", "4-gpu-h100"}
ORG_H100_LABELS = {f"smg-org-{label}" for label in REPO_H100_LABELS}
H100_LABELS = REPO_H100_LABELS | ORG_H100_LABELS
LEGACY_POOLS = REPO_H100_LABELS | {"k8s-runner-cpu"}
ORG_POOLS = ORG_H100_LABELS | {"smg-org-ci-cpu", "smg-org-review"}
RUNNER_POOLS = LEGACY_POOLS | {"k8s-runner-review"} | ORG_POOLS
RUNNER_FAILURE_CHECKS = {"runner_failed", "runner_monitor_blind"}
CLOSE_AFTER = timedelta(minutes=90)
COMMENT_EVERY = timedelta(hours=24)
EVENT_REOPEN_GRACE = timedelta(hours=1)  # the gpu_xid lookback window
MEMORY_WINDOW_MINUTES = 30
MEMORY_LEAK_MINUTES = 28
QUEUE_WINDOW = timedelta(hours=2)
MAX_RECENT_RUNS = 40  # one jobs request per run: bounds the API fan-out
STARVED_AFTER = timedelta(minutes=60)
STALE_RUN_AFTER = timedelta(hours=24)
QUEUE_WAIT_P50_MIN = 30.0
MARKER_PREFIX = "<!-- ci-node-health "
MARKER_SUFFIX = " -->"
DOCS_PATH = "scripts/k8s-runner-resources/README.md#ci-node-health-monitor"
DEFAULT_PROM_URL = "http://prometheus-kube-prometheus-prometheus.monitoring.svc:9090"
PROM_BUDGET_SECONDS = 120.0  # Leave most of the ten-minute job for GitHub reads and issue writes.


# --- check registry ----------------------------------------------------------


@dataclass(frozen=True)
class Check:
    """One monitored condition: what it means and what to do first."""

    key: str
    severity: str  # "CRIT" or "WARN"
    title: str
    meaning: str
    first_action: str
    event: bool = False  # event findings never auto-close


@dataclass(frozen=True)
class Finding:
    """A check that fired for one scope (node, runner label, or \"github\")."""

    check: Check
    scope: str  # node name, runner label, or "github"
    detail: str
    checked_at: datetime | None = None
    opens_issue: bool = True  # False when only an open alert admits the scope


CHECKS: dict[str, Check] = {
    c.key: c
    for c in (
        Check(
            "node_not_ready",
            "CRIT",
            "H100 node not Ready",
            "The kubelet stopped reporting. Every runner pod on the node is dead and its "
            "jobs will time out.",
            "`kubectl describe node <node>`. If it does not recover in 15 minutes, cordon it "
            "and open an OCI ticket with the serial from the "
            "`oci.oraclecloud.com/host.serial_number` label.",
        ),
        Check(
            "npd_condition",
            "CRIT",
            "NPD hardware condition",
            "node-problem-detector's OKE GPU/RDMA plugin flagged the node. NPD only sets the "
            "condition; nothing cordons the node on its own.",
            "`kubectl cordon <node>`, read the condition message in `kubectl describe node`, "
            "and open an OCI hardware ticket.",
        ),
        Check(
            "gpu_xid",
            "CRIT",
            "GPU XID error",
            "The NVIDIA driver logged an XID on this GPU in the last hour. Lanes on it may "
            "fail or hang. This issue is closed by a human, not by the monitor.",
            "`dmesg | grep -i xid` on the node. XID 79, 48, 95 mean reset or RMA: cordon "
            "first. Close this issue after the GPU is reset or the XID is confirmed benign.",
            event=True,
        ),
        Check(
            "gpu_row_remap_failure",
            "CRIT",
            "GPU row-remap failure",
            "DCGM reports a failed HBM row remap. The GPU needs a reset or an RMA.",
            "Cordon the node and open an OCI hardware ticket.",
        ),
        Check(
            "disk_full",
            "CRIT",
            "Node disk over 85%",
            "Root (runner emptyDirs and dind storage) or /raid (model cache) is nearly full. "
            "The kubelet starts evicting pods at 85 to 90%.",
            "Root: delete finished runner pods and run `crictl rmi --prune` on the node. "
            "/raid: prune `hub/` snapshots that are not in `e2e_test/infra/model_specs.py`.",
        ),
        Check(
            "runner_starved",
            "CRIT",
            "GPU runner label starved",
            "A job has waited over an hour for a *-h100 runner, or no runner for that label "
            "is registered online. PR #2283 is what this looks like when nobody notices.",
            "`kubectl get autoscalingrunnersets -n actions-runner-system`, then the listener "
            "pod logs and `kubectl get events -n actions-runner-system | grep FailedScheduling`.",
        ),
        Check(
            "runner_failed",
            "CRIT",
            "Failed runners occupy pool capacity",
            "Failed EphemeralRunner records count toward the runner pool size in ARC 0.14.2 "
            "and can prevent replacement runners from starting even when GPUs are free.",
            "`kubectl get ephemeralrunners -n actions-runner-system`. Inspect the reported "
            "reason and runner-controller logs; fix the underlying fault before manually "
            "deleting only the confirmed Failed records. This monitor never deletes runners.",
        ),
        Check(
            "runner_monitor_blind",
            "CRIT",
            "Monitor cannot read runner status",
            "The cluster trigger could not supply a fresh, complete runner failure snapshot. "
            "Existing Failed-runner alerts remain open until a successful check.",
            "Check `ci-node-health-trigger` job logs and its service account's permission to "
            "list EphemeralRunners in actions-runner-system.",
        ),
        Check(
            "monitor_blind",
            "CRIT",
            "Monitor cannot reach Prometheus",
            "Prometheus listed no H100 nodes, a query failed, or a sample was incomplete. "
            "Completed checks still count. Alerts for skipped checks stay open.",
            "`kubectl -n monitoring get pods | grep prometheus`. If the detail says "
            "`no H100 nodes found`, Prometheus answered: check kube-state-metrics, then the "
            "`nvidia.com/gpu` capacity in `kubectl describe node`.",
        ),
        Check(
            "node_cordoned",
            "WARN",
            "H100 node cordoned",
            "The node has been unschedulable for over two hours. Its 8 GPUs are out of the CI "
            "pool while 4-GPU lanes queue.",
            "If intentional, assign this issue to yourself and leave it open. Otherwise "
            "`kubectl uncordon <node>`.",
        ),
        Check(
            "queue_wait",
            "WARN",
            "GPU jobs waiting for runners",
            "The median wait for a *-h100 runner exceeded 30 minutes over the last two hours.",
            "Check scale-set occupancy in the run summary. Free GPUs (cordoned nodes, stuck "
            "runner pods) or raise `maxRunners` in `scripts/k8s-runner-resources/`.",
        ),
        Check(
            "gpu_mem_leak",
            "WARN",
            "GPU memory held by no pod",
            "A GPU held over 2 GiB with no pod attached during at least "
            f"{MEMORY_LEAK_MINUTES} of the last {MEMORY_WINDOW_MINUTES} one-minute checks. "
            "A killed runner may have left an orphan process.",
            "`nvidia-smi --query-compute-apps=pid,used_memory --format=csv` on the node and "
            "kill the orphan.",
        ),
        Check(
            "gpu_hot",
            "WARN",
            "GPU over 85C",
            "Sustained temperature near the H100 throttle point.",
            "Check clocks and power with DCGM on the node. Open an OCI ticket if it persists "
            "while idle.",
        ),
        Check(
            "stale_queued_runs",
            "WARN",
            "Workflow runs queued over 24h",
            "Runs that will never be picked up (dead runner label, offline runner) sit as "
            "queued and later report `cancelled`, which hides the real cause.",
            "`gh run cancel <id>`; fix the `runs-on` label if the runner no longer exists.",
        ),
    )
}


# --- HTTP --------------------------------------------------------------------


def _read_json(
    request: urllib.request.Request,
    timeout: float,
    error: type[RuntimeError],
    what: str,
    *,
    quote_error_body: bool,
) -> object:
    """Raise only ``error``, chained to its cause, for every transport failure: a truncated body,
    or an error reply even when reading or closing it fails. An error reply is quoted by at most
    200 bytes of its body when asked and readable, otherwise by its reason phrase.
    """
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.load(response)
    except urllib.error.HTTPError as exc:
        reason = exc.reason
        with contextlib.suppress(OSError, http.client.HTTPException), contextlib.closing(exc):
            if quote_error_body:
                reason = exc.read(200)
        raise error(f"{what} -> {exc.code}: {reason!r}") from exc
    except (OSError, ValueError, http.client.HTTPException) as exc:
        raise error(f"{what} failed: {exc}") from exc


# --- Prometheus --------------------------------------------------------------


class PromError(RuntimeError):
    """The query did not yield a usable result vector."""


def _prom_timeout(_signum, _frame):
    raise PromError("prometheus query timed out")


class Prom:
    """Minimal Prometheus HTTP API v1 client (instant queries only)."""

    def __init__(self, url: str, timeout: float = 30.0) -> None:
        self.url = url.rstrip("/")
        self.timeout = timeout
        self.remaining = PROM_BUDGET_SECONDS

    def query(self, promql: str) -> list[dict]:
        """Only time spent querying Prometheus counts, including failed requests."""
        timeout = min(self.timeout, self.remaining)
        if timeout <= 0:
            raise PromError("Prometheus query budget exhausted")
        data = urllib.parse.urlencode({"query": promql}).encode()
        req = urllib.request.Request(f"{self.url}/api/v1/query", data=data)
        # A socket timeout alone restarts on every read of a slow response.
        started = time.monotonic()
        previous = signal.signal(signal.SIGALRM, _prom_timeout)
        try:
            signal.setitimer(signal.ITIMER_REAL, timeout)
            # Every check shares the budget, so an error body is not waited for.
            payload = _read_json(
                req, timeout, PromError, "prometheus query", quote_error_body=False
            )
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
            signal.signal(signal.SIGALRM, previous)
            self.remaining -= time.monotonic() - started
        match payload:
            case {"status": "success", "data": {"result": list() as samples}}:
                return samples
            case {"error": error}:
                raise PromError(f"prometheus error: {error}")
            case _:
                raise PromError("prometheus returned no result vector")


def _label(value: object) -> str:
    return value.strip() if isinstance(value, str) else ""


def node_of(metric: dict) -> str:
    """Node name from whichever label the exporter used."""
    for key in ("node", "Hostname", "kubernetes_node"):
        if name := _label(metric.get(key)):
            return name
    return _label(metric.get("instance")).rsplit(":", 1)[0].strip()


def _sample_node(sample: dict) -> str:
    metric = sample.get("metric") if isinstance(sample, dict) else None
    return node_of(metric) if isinstance(metric, dict) else ""


def _sample_value(sample: dict) -> float | None:
    match sample.get("value"):
        case [timestamp, str() as raw] if type(timestamp) is int or (
            isinstance(timestamp, float) and math.isfinite(timestamp)
        ):
            try:
                value = float(raw)
            except ValueError:
                return None
            if math.isfinite(value):
                return value
    return None


@dataclass(frozen=True)
class PromCheck:
    """Keep quiet readings to prove coverage and report failures even when coverage is partial.
    A range can outlive its source, so recovery also needs a current reading.
    """

    check: Check
    signal: str
    fires: Callable[[float], bool]
    detail: Callable[[str, float], str]
    series_label: str = "node"
    required_series: frozenset[str] = frozenset()
    coverage: str = ""
    window_minutes: int = 0

    @property
    def promql(self) -> str:
        if not self.coverage:
            return self.signal
        evidence = self.coverage
        if self.window_minutes:
            minutes = f"count_over_time(({evidence})[{self.window_minutes}m:1m])"
            evidence = f"{minutes} and {evidence}"
        return f'({self.signal}) or label_replace({evidence}, "sample", "coverage", "", "")'


def _fresh_readings(metric: str, labels: str = "Hostname, gpu") -> str:
    """Filter raw scrapes before grouping. Prometheus can reuse old samples and count NaNs."""
    return f"group by ({labels}) (abs({metric}) < +Inf and timestamp({metric}) > time() - 60)"


GPU_IDS = frozenset(str(i) for i in range(8))
H100_NODES_QUERY = 'max by (node) (kube_node_status_capacity{resource="nvidia_com_gpu"})'
DISK_COLUMNS = {"/": "root_pct", "/raid": "raid_pct"}

NPD_CONDITIONS = (
    "GpuEcc|GpuRowRemap|GpuBus|GpuCount|RdmaLink|RdmaLinkFlapping|RdmaWpaAuth|RdmaRttcc|"
    "KernelDeadlock|ReadonlyFilesystem"
)

PROM_CHECKS: tuple[PromCheck, ...] = (
    PromCheck(
        CHECKS["node_not_ready"],
        'max by (node) (kube_node_status_condition{condition="Ready",status="true"})',
        lambda v: v == 0,
        lambda node, v: "Ready is not True",
    ),
    PromCheck(
        CHECKS["npd_condition"],
        "max by (node, condition) (kube_node_status_condition"
        f'{{condition=~"{NPD_CONDITIONS}",status="true"}})',
        lambda v: v == 1,
        lambda condition, v: condition,
        "condition",
        frozenset(NPD_CONDITIONS.split("|")),
        coverage=(
            "min by (node, condition) (kube_node_status_condition"
            f'{{condition=~"{NPD_CONDITIONS}",status="false"}})'
        ),
    ),
    PromCheck(
        CHECKS["gpu_xid"],
        "max by (Hostname, gpu) (changes(DCGM_FI_DEV_XID_ERRORS[1h]))",
        lambda v: v > 0,
        lambda gpu, v: f"gpu{gpu}: {int(v)} XID change(s) in the last hour",
        "gpu",
        GPU_IDS,
        coverage=_fresh_readings("DCGM_FI_DEV_XID_ERRORS"),
        window_minutes=60,
    ),
    PromCheck(
        CHECKS["gpu_row_remap_failure"],
        "max by (Hostname, gpu) (DCGM_FI_DEV_ROW_REMAP_FAILURE)",
        lambda v: v > 0,
        lambda gpu, v: f"gpu{gpu}: row-remap failure",
        "gpu",
        GPU_IDS,
    ),
    PromCheck(
        CHECKS["disk_full"],
        "max by (instance, mountpoint) (1 - "
        'node_filesystem_avail_bytes{mountpoint=~"/|/raid"} / '
        'node_filesystem_size_bytes{mountpoint=~"/|/raid"})',
        lambda v: v > 0.85,
        lambda mount, v: f"{mount} {v * 100:.0f}% used",
        "mountpoint",
        frozenset(DISK_COLUMNS),
    ),
    PromCheck(
        CHECKS["node_cordoned"],
        "max by (node) (min_over_time(kube_node_spec_unschedulable[2h]))",
        lambda v: v == 1,
        lambda node, v: "unschedulable for over 2h",
        coverage=_fresh_readings("kube_node_spec_unschedulable", "node"),
        window_minutes=120,
    ),
    # A pod assignment makes the unattributed series stale. Count only unattributed
    # steps and supply zero for a reporting GPU with no such steps.
    PromCheck(
        CHECKS["gpu_mem_leak"],
        'count_over_time((max by (Hostname, gpu) (DCGM_FI_DEV_FB_USED{pod=""}) > 2048)'
        f"[{MEMORY_WINDOW_MINUTES}m:1m]) or 0 * max by (Hostname, gpu) (DCGM_FI_DEV_FB_USED)",
        lambda v: v >= MEMORY_LEAK_MINUTES,
        lambda gpu, v: (
            f"gpu{gpu}: over 2 GiB used with no pod at {int(v)} of the last "
            f"{MEMORY_WINDOW_MINUTES} one-minute checks"
        ),
        "gpu",
        GPU_IDS,
        coverage=_fresh_readings("DCGM_FI_DEV_FB_USED"),
        window_minutes=MEMORY_WINDOW_MINUTES,
    ),
    PromCheck(
        CHECKS["gpu_hot"],
        "max by (Hostname, gpu) (min_over_time(DCGM_FI_DEV_GPU_TEMP[15m]))",
        lambda v: v > 85,
        lambda gpu, v: f"gpu{gpu}: {v:.0f}C for 15m",
        "gpu",
        GPU_IDS,
        coverage=_fresh_readings("DCGM_FI_DEV_GPU_TEMP"),
        window_minutes=15,
    ),
)
PROM_CHECK_KEYS = {pc.check.key for pc in PROM_CHECKS}


def h100_nodes(prom: Prom) -> tuple[set[str], set[str]]:
    """Eight GPUs identify this cluster's H100s. With none, every check would look clear.
    Other named capacity readings still rule out departure.
    """
    nodes, other = set(), set()
    for sample in prom.query(H100_NODES_QUERY):
        node = _sample_node(sample)
        if not node:
            continue
        if _sample_value(sample) == len(GPU_IDS):
            nodes.add(node)
        else:
            other.add(node)
    if not nodes:
        raise PromError("no H100 nodes found")
    return nodes, other


def _listed_nodes(prom: Prom) -> set[str]:
    """A malformed inventory cannot establish any node's absence."""
    listed = set()
    for sample in prom.query("max by (node) (kube_node_info)"):
        node = _sample_node(sample)
        if not node or _sample_value(sample) is None:
            return set()
        listed.add(node)
    return listed


def _prom_failure(detail: str) -> Finding:
    print(f"::error::{detail}")
    return Finding(CHECKS["monitor_blind"], "prometheus", detail[:200])


NodeScopes = set[tuple[str, str]]


@dataclass
class QueryResult:
    """An unidentified sample prevents clearance but does not erase other readings."""

    readings: list[tuple[str, dict, float | None]]
    error: str = ""

    @classmethod
    def fetch(cls, prom: Prom, promql: str) -> QueryResult:
        try:
            samples = prom.query(promql)
        except PromError as exc:
            return cls([], str(exc)[:200])
        named = [
            (node, sample["metric"], _sample_value(sample))
            for sample in samples
            if (node := _sample_node(sample))
        ]
        return cls(named, "missing node identity" if len(named) != len(samples) else "")


NodeSamples = dict[str, QueryResult]


def query_node_checks(prom: Prom) -> NodeSamples:
    return {pc.check.key: QueryResult.fetch(prom, pc.promql) for pc in PROM_CHECKS}


def _departure_candidates(nodes: set[str], results: NodeSamples, alerts: NodeScopes) -> NodeScopes:
    return {
        (key, node)
        for key, node in alerts
        if node not in nodes and key in results and not results[key].error and not CHECKS[key].event
    }


def _node_alerts(open_states: list[IssueState]) -> NodeScopes:
    return {
        (state.key, node)
        for state in open_states
        if state.key in PROM_CHECK_KEYS
        for node in state.nodes
    }


@dataclass
class NodeCoverage:
    findings: list[Finding] = field(default_factory=list)
    checked: NodeScopes = field(default_factory=set)
    notes: list[str] = field(default_factory=list)

    def evaluate(
        self, pc: PromCheck, result: QueryResult, nodes: set[str], alerts: NodeScopes
    ) -> None:
        key = pc.check.key
        if result.error:
            self.findings.append(_prom_failure(f"{key}: {result.error}"))
        observed = set()
        confirmed = set()
        invalid = set()
        for node, metric, value in result.readings:
            if node not in nodes and (key, node) not in alerts:
                continue
            series = _label(metric.get(pc.series_label))
            if value is None or not series:
                invalid.add(node)
                self.findings.append(_prom_failure(f"{key} on {node}: invalid sample"))
            if metric.get("sample") == "coverage":
                if value == (pc.window_minutes or 1):
                    confirmed.add((node, series))
                continue
            observed.add((node, series))
            if value is not None and pc.fires(value):
                detail = (
                    pc.detail(series, value)
                    if series
                    else "Incomplete sample. Check the metric labels."
                )
                self.findings.append(Finding(pc.check, node, detail, opens_issue=node in nodes))
        if not result.error:
            if pc.coverage:
                observed &= confirmed
            self.checked.update(
                (key, node)
                for node in nodes - invalid
                if all((node, series) in observed for series in pc.required_series or (node,))
            )


def node_coverage(
    nodes: set[str],
    results: NodeSamples,
    alerts: NodeScopes,
    *,
    listed: set[str],
    fleet_nodes: set[str],
    other_capacity_nodes: Set[str] = frozenset(),
    departure_error: PromError | None = None,
) -> NodeCoverage:
    """Only a measurement for this check and node or a confirmed departure can clear it.
    A reading from any check contradicts departure, even outside the H100 inventory.
    """
    coverage = NodeCoverage()
    invalid_capacity = {node for _, node in alerts if node in other_capacity_nodes}
    if invalid_capacity:
        names = ", ".join(sorted(invalid_capacity))
        coverage.findings.append(_prom_failure(f"invalid GPU capacity for {names}"))
    for pc in PROM_CHECKS:
        if pc.check.key in results:
            coverage.evaluate(pc, results[pc.check.key], nodes, alerts)
    active = {(f.check.key, f.scope) for f in coverage.findings}
    for key, node in sorted(alerts - coverage.checked - active):
        if node in nodes and not CHECKS[key].event and not results[key].error:
            coverage.notes.append(
                f"Missing measurements for `{key}` on {node}. The alert stays open."
            )
    reported = (
        fleet_nodes
        | other_capacity_nodes
        | {node for result in results.values() for node, _, _ in result.readings}
    )
    candidates = _departure_candidates(nodes, results, alerts)
    unverified = {node for _, node in candidates}
    if departure_error:
        reason = f"The kube_node_info query failed ({departure_error})."
    elif not nodes <= listed:
        reason = "The kube_node_info result is incomplete."
    else:
        absent = unverified - listed
        unverified = absent & reported
        departed = absent - reported
        coverage.checked.update((key, node) for key, node in candidates if node in departed)
        reason = "Current metrics still report these nodes."
    if unverified:
        names = ", ".join(sorted(unverified))
        coverage.notes.append(f"Cannot confirm departures for {names}. {reason}")
    elif departure_error:
        coverage.notes.append(reason)
    return coverage


# --- runner status supplied by the read-only cluster trigger -----------------


CheckCoverage = Set[str | tuple[str, str]]


def _was_checked(coverage: CheckCoverage | None, key: str, scope: str | None = None) -> bool:
    return coverage is None or key in coverage or (scope is not None and (key, scope) in coverage)


def _newest(*mappings: dict[str, datetime]) -> dict[str, datetime]:
    """The newest time of each scope, whatever order the mappings come in."""
    newest: dict[str, datetime] = {}
    for mapping in mappings:
        for scope, when in mapping.items():
            if scope not in newest or when > newest[scope]:
                newest[scope] = when
    return newest


def runner_failure_findings(
    snapshot: str,
    now: datetime,
    open_states: list[IssueState],
    recently_closed: dict[str, dict[str, datetime]],
) -> tuple[list[Finding], CheckCoverage, dict[str, datetime]]:
    """Missing/error/stale data cannot clear a previously reported runner failure.
    Also returns the collection time of each pool the snapshot may change.
    """
    if not snapshot:
        return [], set(), {}  # manual runs without a snapshot skip this check
    try:
        data = json.loads(snapshot)
        if not isinstance(data, dict):
            raise ValueError("snapshot must be an object")
        if data.get("error"):
            raise ValueError(str(data["error"])[:200])
        checked_at = datetime.fromisoformat(data["checked_at"])
        if checked_at.tzinfo is None or not -timedelta(minutes=5) <= now - checked_at <= timedelta(
            hours=2
        ):
            raise ValueError("runner snapshot is stale or has an invalid timestamp")
        pools = data["pools"]
        if not isinstance(pools, list):
            raise ValueError("runner snapshot must list the pools")
        names = {p["name"] for p in pools}
        # The hourly trigger sends the original four pools until it is redeployed.
        if len(names) != len(pools) or names not in (LEGACY_POOLS, RUNNER_POOLS):
            raise ValueError("runner snapshot contains missing, duplicate, or unknown pools")
        findings = []
        for pool in pools:
            count = pool["failed"]
            if type(count) is not int or count < 0:
                raise ValueError("failed runner count must be a nonnegative integer")
            examples = pool["examples"]
            if not isinstance(examples, list) or len(examples) > 3:
                raise ValueError("runner error examples are invalid")
            shared = pool["name"] in ORG_POOLS
            if shared and examples:
                raise ValueError("shared pools must report counts only")
            if not shared and count and not examples:
                raise ValueError("runner error examples are missing")
            details = []
            for example in examples:
                if not all(isinstance(example[k], str) for k in ("name", "reason", "message")):
                    raise ValueError("runner error example fields must be strings")
                details.append(
                    f"{example['name'][:100]}: {example['reason'][:100]} "
                    f"{' '.join(example['message'].split())[:500]}"
                )
            if count:
                detail = "; ".join([f"{count} Failed runner(s) occupy pool slots", *details])
                findings.append(Finding(CHECKS["runner_failed"], pool["name"], detail, checked_at))
        # A dispatch can be replayed within two hours. A pool changes only on a snapshot
        # collected after the newest one an open or recently closed issue recorded for it.
        recorded = _newest(
            recently_closed.get("runner_failed", {}),
            *(state.snapshot_times for state in open_states if state.key == "runner_failed"),
        )
        fresh = {name for name in names if name not in recorded or recorded[name] < checked_at}
        checked: set[str | tuple[str, str]] = {("runner_failed", name) for name in fresh}
        if fresh == RUNNER_POOLS:
            checked = {"runner_failed"}
        if all(s.last_seen < checked_at for s in open_states if s.key == "runner_monitor_blind"):
            checked.add("runner_monitor_blind")
        findings = [f for f in findings if f.scope in fresh]
        return findings, checked, dict.fromkeys(fresh, checked_at)
    except (ValueError, KeyError, TypeError) as exc:
        blind = Finding(CHECKS["runner_monitor_blind"], "runner-status", str(exc)[:200])
        return [blind], {"runner_monitor_blind"}, {}


# --- GitHub ------------------------------------------------------------------


class GitHubError(RuntimeError):
    """The GitHub API was unreachable or returned an error."""


class GitHub:
    """Minimal GitHub REST client scoped to one repository."""

    def __init__(self, repo: str, token: str | None, timeout: float = 30.0) -> None:
        self.base = f"https://api.github.com/repos/{repo}"
        self.token = token
        self.timeout = timeout

    def _request(self, method: str, path: str, params: dict | None, body: dict | None):
        url = f"{self.base}/{path}"
        if params:
            url += "?" + urllib.parse.urlencode(params)
        data = json.dumps(body).encode() if body is not None else None
        headers = {
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
        }
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        if data is not None:
            headers["Content-Type"] = "application/json"
        req = urllib.request.Request(url, data=data, headers=headers, method=method)
        return _read_json(req, self.timeout, GitHubError, f"{method} {path}", quote_error_body=True)

    def get(self, path: str, params: dict | None = None):
        """GET a repository-relative path."""
        return self._request("GET", path, params, None)

    def post(self, path: str, body: dict):
        """POST a JSON body to a repository-relative path."""
        return self._request("POST", path, None, body)

    def patch(self, path: str, body: dict):
        """PATCH a JSON body to a repository-relative path."""
        return self._request("PATCH", path, None, body)

    def paginate(
        self, path: str, key: str | None, params: dict | None = None, max_pages: int = 3
    ) -> list:
        """Collect up to max_pages pages of 100 items; key selects the array field."""
        items: list = []
        base = dict(params or {}, per_page=100)
        for page in range(1, max_pages + 1):
            payload = self.get(path, dict(base, page=page))
            batch = payload[key] if key else payload
            items.extend(batch)
            if len(batch) < 100:
                break
        return items


def parse_ts(value: str) -> datetime:
    """Parse a GitHub API timestamp (RFC 3339 with a trailing Z)."""
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


@dataclass
class QueueStats:
    """Runner-queue numbers shown in the job summary."""

    waits_min: list[float] = field(default_factory=list)
    queued_h100: int = 0
    sampled_runs: int = 0
    active_runs: int = 0


def _h100_labels(job: dict) -> list[str]:
    return [lab for lab in job.get("labels") or [] if lab in H100_LABELS]


def _jobs(gh: GitHub, run: dict) -> list:
    return gh.paginate(f"actions/runs/{run['id']}/jobs", "jobs", max_pages=1)


def github_findings(gh: GitHub, now: datetime) -> tuple[list[Finding], QueueStats]:
    """Evaluate the runner-queue checks from the GitHub Actions API.

    Request budget per run: one runs listing plus at most MAX_RECENT_RUNS jobs
    requests for the wait statistics, then two run listings (queued and
    in-progress) with one jobs request each for the starvation check. Every
    listing reads a single page of 100, so the strict worst case is about 245
    requests (1 + 40 + 2 + 200) and a normal hour costs well under 80, out of
    the 1,000 per hour GITHUB_TOKEN gets for the repository.
    """
    findings: list[Finding] = []
    stats = QueueStats()

    # Wait statistics: H100 jobs that started in recently created runs. A
    # job's created_at is set when it becomes eligible (after its needs), so
    # started_at - created_at is the time spent waiting for a runner.
    since = (now - QUEUE_WINDOW).strftime("%Y-%m-%dT%H:%M:%SZ")
    recent = gh.paginate("actions/runs", "workflow_runs", {"created": f">={since}"}, max_pages=1)[
        :MAX_RECENT_RUNS
    ]
    stats.sampled_runs = len(recent)
    for run in recent:
        for job in _jobs(gh, run):
            if job.get("conclusion") == "skipped":
                continue  # never waited for a runner; would dilute the median
            if _h100_labels(job) and job.get("started_at") and job.get("created_at"):
                wait = parse_ts(job["started_at"]) - parse_ts(job["created_at"])
                stats.waits_min.append(wait.total_seconds() / 60)

    # Starvation: H100 jobs still queued in any unfinished run, however old
    # the run is. Runs queued for over a day are reported as stale instead.
    # The two listings are sequential snapshots: a run that starts between
    # them appears in both, and the in-progress record wins.
    queued_runs = gh.paginate("actions/runs", "workflow_runs", {"status": "queued"}, max_pages=1)
    in_progress = gh.paginate(
        "actions/runs", "workflow_runs", {"status": "in_progress"}, max_pages=1
    )
    in_progress_ids = {r["id"] for r in in_progress}
    queued_only = [r for r in queued_runs if r["id"] not in in_progress_ids]
    stale = [r for r in queued_only if now - parse_ts(r["created_at"]) >= STALE_RUN_AFTER]
    stale_ids = {r["id"] for r in stale}
    active_runs = [r for r in queued_only if r["id"] not in stale_ids] + in_progress
    stats.active_runs = len(active_runs)
    for run in active_runs:
        for job in _jobs(gh, run):
            labels = _h100_labels(job)
            if not labels or job.get("status") != "queued":
                continue
            stats.queued_h100 += 1
            age = now - parse_ts(job["created_at"])
            if age >= STARVED_AFTER:
                minutes = age.total_seconds() / 60
                findings.append(
                    Finding(
                        CHECKS["runner_starved"],
                        labels[0],
                        f"{job['name']} queued {minutes:.0f} min ({job['html_url']})",
                    )
                )

    for run in stale:
        age = now - parse_ts(run["created_at"])
        findings.append(
            Finding(
                CHECKS["stale_queued_runs"],
                "github",
                f"{run['name']} run {run['id']} queued {age.days}d ({run['html_url']})",
            )
        )

    if stats.waits_min:
        p50 = statistics.median(stats.waits_min)
        if p50 > QUEUE_WAIT_P50_MIN:
            findings.append(
                Finding(
                    CHECKS["queue_wait"],
                    "github",
                    f"p50 {p50:.0f} min over {len(stats.waits_min)} jobs in the last 2h",
                )
            )
    return findings, stats


# --- issue reconciliation ----------------------------------------------------


@dataclass
class IssueState:
    """The last issue report and the state its marker carries between runs."""

    number: int
    key: str
    first_seen: datetime
    last_seen: datetime
    last_comment: datetime | None
    nodes: dict[str, datetime]
    firing: list[str] = field(default_factory=list)
    unchecked_firing: dict[str, datetime] = field(default_factory=dict)
    snapshot_times: dict[str, datetime] = field(default_factory=dict)  # newest per runner pool
    previous_report: str | None = None
    after_marker: str = "\n"
    original_text: dict[str, str] = field(default_factory=dict)

    def marker(self, check: Check) -> dict[str, object]:
        """The state a later run reads back, open or closed."""
        marker: dict[str, object] = {
            "key": check.key,
            "first_seen": self.first_seen.isoformat(),
            "last_seen": self.last_seen.isoformat(),
            "last_comment": self.last_comment.isoformat() if self.last_comment else None,
            "nodes": {n: t.isoformat() for n, t in self.nodes.items()},
        }
        if self.snapshot_times:
            marker["snapshot_times"] = {n: t.isoformat() for n, t in self.snapshot_times.items()}
        if check.event:
            marker["firing"] = self.firing
            if self.unchecked_firing:
                marker["unchecked_firing"] = {
                    n: t.isoformat() for n, t in self.unchecked_firing.items()
                }
        return marker

    def marked_body(self, report: str, marker: dict) -> str:
        """The monitor owns the report and marker. Operators can append notes after them."""
        data = json.dumps(marker, sort_keys=True)
        return f"{report}{MARKER_PREFIX}{data}{MARKER_SUFFIX}{self.after_marker}"

    def event_times(self, closed_at: datetime | None = None) -> dict[str, datetime]:
        """Grace cannot start after closure or restart an expired lookback."""
        if closed_at is not None and closed_at - self.last_seen >= EVENT_REOPEN_GRACE:
            return {}
        latest = closed_at or self.last_seen
        return dict.fromkeys(self.firing, latest) | {
            node: min(seen, latest) for node, seen in self.unchecked_firing.items()
        }

    def update_firing(
        self, current: list[str], evaluated: CheckCoverage | None, now: datetime
    ) -> bool:
        """A quiet check clears only its own nodes. Unchecked events keep their original lookback."""
        previous = self.event_times()
        checked = {node for node in previous if _was_checked(evaluated, self.key, node)}
        unchecked = {
            node: previous[node]
            for node in previous.keys() - checked - set(current)
            if now - previous[node] < EVENT_REOPEN_GRACE
        }
        if not current and not checked and unchecked == self.unchecked_firing:
            return False
        self.firing = current
        self.unchecked_firing = unchecked
        return True


@dataclass(frozen=True)
class IssueUpdate:
    """The report the operator saw and the findings that may still need an issue."""

    previous: IssueState
    findings: list[Finding]
    snapshot_times: dict[str, datetime]
    now: datetime
    run_url: str
    docs_url: str


@dataclass(frozen=True)
class Op:
    """One planned issue operation."""

    kind: str  # "create" | "update" | "comment" | "close"
    number: int | None
    key: str
    title: str
    body: str
    update: IssueUpdate | None = None


def _marker(body: str | None) -> tuple[str, dict, str] | None:
    """Split at the last monitor marker, preserving the text on both sides."""
    report, prefix, rest = (body or "").rpartition(MARKER_PREFIX)
    encoded, suffix, notes = rest.partition(MARKER_SUFFIX)
    if not prefix or not suffix:
        return None
    try:
        marker = json.loads(encoded)
    except ValueError:
        return None
    if not isinstance(marker, dict) or not isinstance(marker.get("key"), str):
        return None
    nodes = marker.get("nodes", {})
    if not isinstance(nodes, dict):
        return None
    # Older markers used the node list for reopen suppression.
    check = CHECKS.get(marker["key"])
    firing = marker.setdefault("firing", list(nodes) if check and check.event else [])
    if not isinstance(firing, list) or not all(isinstance(n, str) and n in nodes for n in firing):
        return None
    unchecked = marker.get("unchecked_firing", {})
    if not isinstance(unchecked, dict) or not unchecked.keys() <= nodes.keys() - firing:
        return None
    # Older runner markers record no time per pool. Their snapshots covered the original
    # pools and were collected by last_seen.
    if marker["key"] == "runner_failed":
        marker.setdefault("snapshot_times", dict.fromkeys(LEGACY_POOLS, marker.get("last_seen")))
    if not isinstance(marker.get("snapshot_times", {}), dict):
        return None
    return report, marker, notes


def _marker_time(value: str) -> datetime:
    parsed = datetime.fromisoformat(value)
    if parsed.tzinfo is None:
        raise ValueError("issue timestamp lacks a time zone")
    return parsed


def parse_issue(issue: dict) -> IssueState | None:
    """Rebuild the state of a monitor issue from its marker."""
    parts = _marker(issue.get("body"))
    if parts is None:
        return None
    report, marker, notes = parts
    try:
        last_seen = _marker_time(marker["last_seen"])
        last_comment = marker.get("last_comment")
        unchecked = {
            node: _marker_time(seen) for node, seen in marker.get("unchecked_firing", {}).items()
        }
        if any(seen > last_seen for seen in unchecked.values()):
            return None
        return IssueState(
            number=int(issue["number"]),
            key=marker["key"],
            first_seen=_marker_time(marker["first_seen"]),
            last_seen=last_seen,
            last_comment=_marker_time(last_comment) if last_comment is not None else None,
            nodes={n: _marker_time(t) for n, t in marker.get("nodes", {}).items()},
            firing=marker["firing"],
            unchecked_firing=unchecked,
            snapshot_times={
                n: _marker_time(t) for n, t in marker.get("snapshot_times", {}).items()
            },
            previous_report=report,
            after_marker=notes,
            original_text={k: issue[k] for k in ("title", "body") if k in issue},
        )
    except (KeyError, TypeError, ValueError):
        return None


def group_by_check(findings: list[Finding]) -> dict[str, list[Finding]]:
    """Findings keyed by check key: one issue per key."""
    grouped: dict[str, list[Finding]] = {}
    for f in findings:
        grouped.setdefault(f.check.key, []).append(f)
    return grouped


def _scopes(findings: list[Finding]) -> list[str]:
    """Sorted, de-duplicated scopes of a group of findings."""
    return sorted({f.scope for f in findings})


def render_title(check: Check, findings: list[Finding]) -> str:
    """Issue title: severity, check title, and the affected scopes."""
    return f"[node-health][{check.severity}] {check.title}: {', '.join(_scopes(findings))}"


def _fmt(dt: datetime) -> str:
    """Human timestamp for issue bodies and summaries."""
    return dt.astimezone(UTC).strftime("%Y-%m-%d %H:%M UTC")


def render_body(
    check: Check,
    findings: list[Finding],
    state: IssueState,
    now: datetime,
    run_url: str,
    docs_url: str = "",
) -> str:
    """Issue body: meaning, per-scope table, first action, links, and the marker."""
    marker = state.marker(check)
    if check.event and not state.firing and state.previous_report is not None:
        return state.marked_body(state.previous_report, marker)
    rows = "\n".join(
        f"| {f.scope} | {f.detail} | {_fmt(state.nodes.get(f.scope, now))} |"
        for f in sorted(findings, key=lambda f: (f.scope, f.detail))
    )
    lifecycle = (
        "Closed by a human once the GPU is reset or the XID is confirmed benign."
        if check.event
        else "Closes automatically when all affected scopes are clear at least "
        f"{CLOSE_AFTER // timedelta(minutes=1)} minutes after the last finding."
    )
    links = f"[monitor run]({run_url})"
    if docs_url:
        links += f" · [how this monitor works]({docs_url})"
    report = (
        f"**H100 CI node health** · {check.severity} · {check.title}\n\n"
        f"{check.meaning}\n\n"
        f"| Scope | Detail | First seen |\n|---|---|---|\n{rows}\n\n"
        f"**First action:** {check.first_action}\n\n"
        f"{lifecycle}\n\n"
        f"Last checked {_fmt(now)} · {links}\n\n"
    )
    return state.marked_body(report, marker)


def plan_ops(
    open_states: list[IssueState],
    active: dict[str, list[Finding]],
    now: datetime,
    run_url: str,
    docs_url: str = "",
    evaluated: CheckCoverage | None = None,
    recently_closed: dict[str, dict[str, datetime]] | None = None,
    snapshot_times: dict[str, dict[str, datetime]] | None = None,
) -> list[Op]:
    """Diff active findings against open issues and return the issue operations.

    ``evaluated`` contains check keys for full coverage or (key, scope) pairs.
    Current findings take precedence over coverage. State issues keep unchecked
    scopes and drop clear ones on a new finding or after CLOSE_AFTER.
    Event issues keep all scopes for human review. Only current, unacknowledged
    findings advance last_seen or enter comments. Newer ``snapshot_times`` of a
    check are written even when its report is unchanged.
    """
    ops: list[Op] = []
    by_key = {s.key: s for s in open_states}
    recently_closed = recently_closed or {}
    snapshot_times = snapshot_times or {}

    candidates = [(by_key.get(key), key, findings) for key, findings in active.items()]
    candidates.extend((state, state.key, []) for state in open_states if state.key not in active)
    for state, key, findings in candidates:
        check = CHECKS.get(key)
        if check is None:
            continue
        if state is None:
            findings = [f for f in findings if f.opens_issue]
        if check.event:
            closed = recently_closed.get(key, {})
            findings = [
                f
                for f in findings
                if f.scope not in closed or now - closed[f.scope] >= EVENT_REOPEN_GRACE
            ]
        seen = max((f.checked_at or now for f in findings), default=now)
        times = snapshot_times.get(key, {})
        number = state.number if state else None
        update = None
        if state is None:
            if not findings:
                continue
            state = IssueState(0, key, seen, seen, now if check.event else None, {})
        else:
            update = IssueUpdate(state, findings, times, now, run_url, docs_url)
            state = replace(state)
        recorded = state.snapshot_times
        state.snapshot_times = _newest(recorded, times)
        firing = _scopes(findings)
        carried = {
            scope
            for scope in state.nodes.keys() - firing
            if check.event or not _was_checked(evaluated, key, scope)
        }
        if check.event:
            if not state.update_firing(firing, evaluated, now):
                continue
        elif not findings:
            if now - state.last_seen < CLOSE_AFTER or (
                not _was_checked(evaluated, key) and carried == state.nodes.keys()
            ):
                if state.snapshot_times != recorded:
                    # The report stays, so an issue closed meanwhile keeps these times with no
                    # replan. Later snapshots compare against them.
                    body = state.marked_body(state.previous_report, state.marker(check))
                    title = state.original_text["title"]
                    ops.append(Op("update", number, key, title, body))
                continue
            if not carried:
                body = state.marked_body(
                    f"Last detected {_fmt(state.last_seen)}. Resolved {_fmt(now)} "
                    f"([run]({run_url})).\n\n",
                    state.marker(check) | {"closed": now.isoformat()},
                )
                ops.append(Op("close", state.number, key, "", body))
                continue
        if findings:
            state.last_seen = max(state.last_seen, seen)
        state.nodes = {scope: state.nodes.get(scope, seen) for scope in (*firing, *carried)}
        detail = (
            "Previously failed. Review before closing."
            if check.event
            else "Previously failed. Not confirmed clear in this run."
        )
        issue_findings = findings + [Finding(check, scope, detail) for scope in carried]
        comment = (
            check.event
            and bool(findings)
            and (state.last_comment is None or now - state.last_comment >= COMMENT_EVERY)
        )
        if comment:
            state.last_comment = now
        ops.append(
            Op(
                "create" if number is None else "update",
                number,
                key,
                render_title(check, issue_findings),
                render_body(check, issue_findings, state, now, run_url, docs_url),
                update,
            )
        )
        if comment:
            lines = "\n".join(f"- {f.scope}: {f.detail}" for f in findings)
            ops.append(
                Op(
                    "comment",
                    state.number,
                    key,
                    "",
                    f"Still firing at {_fmt(now)} ([run]({run_url})):\n{lines}",
                )
            )

    return ops


def _reconcile_closed_update(gh: GitHub, update: IssueUpdate, closed_at: datetime) -> list[Op]:
    """Restore the report that was closed, then apply the normal per-node grace rule."""
    previous = update.previous
    gh.patch(f"issues/{previous.number}", previous.original_text)
    return plan_ops(
        [],
        {previous.key: update.findings},
        update.now,
        update.run_url,
        update.docs_url,
        recently_closed={previous.key: previous.event_times(closed_at)},
        snapshot_times={previous.key: update.snapshot_times},
    )


def _apply(gh: GitHub, op: Op) -> list[Op] | None:
    """Write one operation. After a concurrent closure, return the operations replacing it."""
    if op.kind == "create":
        gh.post("issues", {"title": op.title, "body": op.body, "labels": [ISSUE_LABEL]})
    elif op.kind == "update":
        updated = gh.patch(f"issues/{op.number}", {"title": op.title, "body": op.body})
        if op.update and updated.get("state") == "closed":
            return _reconcile_closed_update(gh, op.update, parse_ts(updated["closed_at"]))
    elif op.kind == "comment":
        gh.post(f"issues/{op.number}/comments", {"body": op.body})
    elif op.kind == "close":
        gh.patch(
            f"issues/{op.number}",
            {"body": op.body, "state": "closed", "state_reason": "completed"},
        )
    return None


def apply_ops(gh: GitHub, ops: list[Op], dry_run: bool) -> None:
    """Perform (or, in dry-run mode, print) the planned issue operations.
    A failed write skips the rest of its check only. The failures are raised at the end.
    """
    closed = set()
    failed: dict[str, GitHubError] = {}
    pending = deque(ops)
    while pending:
        op = pending.popleft()
        if op.number in closed or op.key in failed:
            continue
        label = f"{op.kind} #{op.number}" if op.number else op.kind
        mode = "dry-run" if dry_run else "apply"
        print(f"[{mode}] {label} {op.key}: {op.title or op.body[:80]!r}")
        if dry_run:
            continue
        try:
            reconciled = _apply(gh, op)
        except GitHubError as exc:
            failed[op.key] = exc
            continue
        if reconciled is not None:
            closed.add(op.number)
            pending.extendleft(reconciled)
    if failed:
        raise GitHubError("; ".join(str(exc) for exc in failed.values()))


def ensure_label(gh: GitHub, dry_run: bool) -> None:
    """Create the issue label once; 422 means it already exists."""
    if dry_run:
        return
    try:
        gh.post(
            "labels",
            {
                "name": ISSUE_LABEL,
                "color": "d93f0b",
                "description": "Automated H100 CI node health findings",
            },
        )
    except GitHubError as exc:
        reply = exc.__cause__
        if not isinstance(reply, urllib.error.HTTPError) or reply.code != 422:
            raise


def issue_states(gh: GitHub) -> tuple[list[IssueState], dict[str, dict[str, datetime]]]:
    """Read open issues and, per closed check and scope, the XID grace start or the newest
    runner snapshot. A closure between listings wins.
    """
    open_by_number = {}
    for issue in gh.paginate("issues", None, {"labels": ISSUE_LABEL, "state": "open"}):
        if "pull_request" in issue:
            continue
        state = parse_issue(issue)
        if state is not None:
            open_by_number[state.number] = state
    recently_closed: dict[str, dict[str, datetime]] = {}
    closed = gh.paginate(
        "issues",
        None,
        {"labels": ISSUE_LABEL, "state": "closed", "sort": "updated", "direction": "desc"},
        max_pages=1,
    )
    for issue in closed:
        open_by_number.pop(issue.get("number"), None)
        state = parse_issue(issue)
        if state is None or not issue.get("closed_at"):
            continue
        closed_at = parse_ts(issue["closed_at"])
        recently_closed[state.key] = _newest(
            recently_closed.get(state.key, {}), state.event_times(closed_at), state.snapshot_times
        )
    return list(open_by_number.values()), recently_closed


# --- fleet summary -----------------------------------------------------------

CURRENT_FLEET_QUERIES = {
    "cordoned": "max by (node) (kube_node_spec_unschedulable)",
    "gpus": 'max by (node) (kube_node_status_allocatable{resource="nvidia_com_gpu"})',
    "npd_true": (
        "sum by (node) (max by (node, condition) "
        f'(kube_node_status_condition{{condition=~"{NPD_CONDITIONS}",status="true"}}))'
    ),
    "npd_unknown": (
        "sum by (node) (max by (node, condition) "
        f'(kube_node_status_condition{{condition=~"{NPD_CONDITIONS}",status="unknown"}}))'
    ),
    "runner_pods": (
        "count by (node) (max by (pod, node) "
        '(kube_pod_info{namespace="actions-runner-system", pod=~".*-runner-.*", node!=""}))'
    ),
}
FLEET_QUERIES = {
    **CURRENT_FLEET_QUERIES,
    "xid_24h": "sum by (Hostname) (max by (Hostname, gpu) (changes(DCGM_FI_DEV_XID_ERRORS[24h])))",
    "oom_24h": 'sum by (kubernetes_node) (increase(problem_counter{reason="OOMKilling"}[24h]))',
}


@dataclass
class Fleet:
    rows: list[dict] = field(default_factory=list)
    current_nodes: set[str] = field(default_factory=set)
    errors: list[str] = field(default_factory=list)


def fleet_rows(prom: Prom, nodes: set[str], results: NodeSamples) -> Fleet:
    """Keep current node identities even when the H100 table cannot be shown."""
    columns = ["ready", *DISK_COLUMNS.values(), *FLEET_QUERIES]
    rows: dict[str, dict[str, str | float | None]] = {
        node: {"node": node, **dict.fromkeys(columns)} for node in sorted(nodes)
    }
    fleet = Fleet()
    sources = {
        "ready": results["node_not_ready"],
        "disk": results["disk_full"],
        **{column: QueryResult.fetch(prom, query) for column, query in FLEET_QUERIES.items()},
    }
    for source, result in sources.items():
        if result.error:
            fleet.errors.append(f"{source}: {result.error}")
        for node, metric, value in result.readings:
            if source in CURRENT_FLEET_QUERIES:
                fleet.current_nodes.add(node)
            column = source
            if source == "disk":
                column = DISK_COLUMNS.get(_label(metric.get("mountpoint")), "")
            if not column or value is None:
                fleet.errors.append(f"{column or source} on {node}: invalid sample")
                continue
            if node in rows:
                rows[node][column] = value
    if not fleet.errors:
        fleet.rows = list(rows.values())
    return fleet


def _cell(value: float | None, fmt: str = "{:.0f}") -> str:
    """Table cell for an optional number."""
    return "-" if value is None else fmt.format(value)


def _pct(value: float | None) -> str:
    """Table cell for an optional ratio, as a percentage."""
    return "-" if value is None else f"{value * 100:.0f}%"


def _p95(values: list[float]) -> float:
    """Nearest-rank 95th percentile."""
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(round(0.95 * (len(ordered) - 1))))]


def render_summary(
    fleet: Fleet,
    stats: QueueStats,
    findings: list[Finding],
    now: datetime,
    runner_evaluated: CheckCoverage,
    coverage_notes: Iterable[str] = (),
) -> str:
    """Markdown for the job summary: fleet table, queue numbers, active findings."""
    lines = [
        f"## H100 CI node health · {_fmt(now)}",
        "",
        "| Node | Ready | Cordoned | GPUs | NPD true | NPD unknown | root | /raid | "
        "runner pods | XID 24h | OOM 24h |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in fleet.rows:
        ready = "-" if r["ready"] is None else ("yes" if r["ready"] else "NO")
        lines.append(
            f"| {r['node']} | {ready} | {'yes' if r['cordoned'] else '-'} | "
            f"{_cell(r['gpus'])} | {_cell(r['npd_true'])} | {_cell(r['npd_unknown'])} | "
            f"{_pct(r['root_pct'])} | {_pct(r['raid_pct'])} | {_cell(r['runner_pods'])} | "
            f"{_cell(r['xid_24h'])} | {_cell(r['oom_24h'])} |"
        )
    lines.append("")
    if stats.waits_min:
        lines.append(
            f"Runner queue wait, last 2h ({len(stats.waits_min)} H100 jobs): "
            f"p50 {statistics.median(stats.waits_min):.0f} min, "
            f"p95 {_p95(stats.waits_min):.0f} min. Queued now: {stats.queued_h100}."
        )
    else:
        lines.append(f"No H100 jobs started in the last 2h. Queued now: {stats.queued_h100}.")
    lines.append(
        f"Wait statistics from {stats.sampled_runs} recent runs (cap {MAX_RECENT_RUNS}); "
        f"{stats.active_runs} queued or in-progress runs scanned for starvation."
    )
    lines.append("")
    if fleet.errors:
        lines.extend(
            ["Fleet table unavailable.", "", *(f"- {error}" for error in fleet.errors), ""]
        )
    for note in coverage_notes:
        lines.extend([note, ""])
    unchecked = sorted(
        pool for pool in RUNNER_POOLS if not _was_checked(runner_evaluated, "runner_failed", pool)
    )
    if unchecked:
        lines.extend([f"Runner failure checks skipped for {', '.join(unchecked)}.", ""])
    if findings:
        lines.append("### Active findings")
        for f in sorted(findings, key=lambda f: (f.check.severity, f.check.key, f.scope)):
            lines.append(f"- **{f.check.severity}** `{f.check.key}` {f.scope}: {f.detail}")
    else:
        lines.append("No active findings in completed checks.")
    lines.append("")
    return "\n".join(lines)


# --- main --------------------------------------------------------------------


def _run_url() -> str:
    server = os.environ.get("GITHUB_SERVER_URL", "https://github.com")
    repo = os.environ.get("GITHUB_REPOSITORY", "")
    run_id = os.environ.get("GITHUB_RUN_ID", "")
    return f"{server}/{repo}/actions/runs/{run_id}" if repo and run_id else server


def _docs_url(repo: str) -> str:
    server = os.environ.get("GITHUB_SERVER_URL", "https://github.com")
    return f"{server}/{repo}/blob/main/{DOCS_PATH}"


def _write_summary(text: str) -> None:
    path = os.environ.get("GITHUB_STEP_SUMMARY")
    if path:
        with open(path, "a", encoding="utf-8") as fh:
            fh.write(text)
    else:
        print(text)


def main(argv: list[str] | None = None) -> int:
    """Reconcile the issues. Exit 1 on monitoring failures, 2 on GitHub errors."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--dry-run", action="store_true", help="print issue ops, write nothing")
    parser.add_argument("--prom-url", default=os.environ.get("PROM_URL", DEFAULT_PROM_URL))
    parser.add_argument("--repo", default=os.environ.get("GITHUB_REPOSITORY"))
    args = parser.parse_args(argv)
    if not args.repo:
        parser.error("--repo or GITHUB_REPOSITORY is required")

    now = datetime.now(UTC)
    run_url = _run_url()
    prom = Prom(args.prom_url)
    gh = GitHub(args.repo, os.environ.get("GITHUB_TOKEN"))

    findings: list[Finding] = []
    evaluated: CheckCoverage = set(CHECKS) - RUNNER_FAILURE_CHECKS - PROM_CHECK_KEYS
    try:
        nodes, other_capacity_nodes = h100_nodes(prom)
    except PromError as exc:
        nodes, other_capacity_nodes = set(), set()
        results: NodeSamples = {}
        fleet = Fleet()
        findings.append(_prom_failure(str(exc)))
    else:
        results = query_node_checks(prom)
        fleet = fleet_rows(prom, nodes, results)
        for error in fleet.errors:
            print(f"::error::fleet table skipped: {error}")

    departure_error = None
    try:
        gh_findings, stats = github_findings(gh, now)
        findings.extend(gh_findings)
        ensure_label(gh, args.dry_run)
        open_states, recently_closed = issue_states(gh)
        alerts = _node_alerts(open_states)
        listed = set()
        if _departure_candidates(nodes, results, alerts):
            try:
                listed = _listed_nodes(prom)
            except PromError as exc:
                departure_error = exc
                print(f"::error::cannot confirm node departures: {exc}")
            # A human may have closed an issue during the departure lookup.
            open_states, recently_closed = issue_states(gh)
            alerts = _node_alerts(open_states)

        runner_findings, runner_evaluated, snapshot_times = runner_failure_findings(
            os.environ.get("RUNNER_FAILURES_JSON", ""), now, open_states, recently_closed
        )
        findings.extend(runner_findings)
        evaluated |= runner_evaluated
        coverage = node_coverage(
            nodes,
            results,
            alerts,
            listed=listed,
            fleet_nodes=fleet.current_nodes,
            other_capacity_nodes=other_capacity_nodes,
            departure_error=departure_error,
        )
        findings.extend(coverage.findings)
        evaluated |= coverage.checked
        active = group_by_check(findings)
        ops = plan_ops(
            open_states,
            active,
            now,
            run_url,
            docs_url=_docs_url(args.repo),
            evaluated=evaluated,
            recently_closed=recently_closed,
            snapshot_times={"runner_failed": snapshot_times},
        )
        apply_ops(gh, ops, args.dry_run)
    except GitHubError as exc:
        print(f"::error::{exc}")
        return 2

    _write_summary(render_summary(fleet, stats, findings, now, runner_evaluated, coverage.notes))
    checks_ok = "monitor_blind" not in active and "runner_monitor_blind" not in active
    return 0 if checks_ok and not departure_error and not fleet.errors else 1


if __name__ == "__main__":
    sys.exit(main())
