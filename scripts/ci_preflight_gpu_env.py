#!/usr/bin/env python3
"""GPU and RDMA pre-flight diagnostics and fail-fast guard for E2E CI jobs.

Prints lightweight host, RLIMIT_MEMLOCK, InfiniBand/RoCE fabric NIC, and GPU P2P
diagnostics before launching E2E tests. Exits non-zero immediately only when the
job explicitly requires RDMA and either RLIMIT_MEMLOCK or the RDMA fabric is broken,
avoiding 34m+ worker startup hangs on misconfigured runners.
"""

from __future__ import annotations

import argparse
import os
import re
import resource
import shlex
import socket
import subprocess
import sys
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

MIN_RDMA_MEMLOCK_BYTES = 64 * 1024 * 1024
DEFAULT_INFINIBAND_ROOT = Path("/sys/class/infiniband")

_UCX_IB_VERBS = frozenset({"rc_verbs", "rc_mlx5", "ud_verbs", "ud_mlx5", "dc_mlx5"})
_UCX_IB_ALIASES: dict[str, frozenset[str]] = {
    "all": _UCX_IB_VERBS,
    "ib": _UCX_IB_VERBS,
    "rc": frozenset({"rc_verbs", "rc_mlx5"}),
    "rc_v": frozenset({"rc_verbs"}),
    "rc_x": frozenset({"rc_mlx5"}),
    "ud": frozenset({"ud_verbs", "ud_mlx5"}),
    "ud_v": frozenset({"ud_verbs"}),
    "ud_x": frozenset({"ud_mlx5"}),
    "dc": frozenset({"dc_mlx5"}),
    "dc_x": frozenset({"dc_mlx5"}),
}
# Matches the port number emitted by e2e_test/infra/process_utils.py:detect_rdma_fabric_devices()
# (``f"{name}:1"`` -> ``UCX_NET_DEVICES``).
WORKER_RDMA_PORT = "1"
_IBV_PORT_RE = re.compile(r"^port:\s*(\d+)\b")
_SYSFS_ACTIVE_RE = re.compile(r"\bACTIVE\b", re.IGNORECASE)
_PYTEST_K_TOKEN_RE = re.compile(r"\s*(\(|\)|[^\s()]+)")
# Exact pytest metadata (class, method, param id, keywords including markers) for
# @_NEEDS_BOTH_VLLM_TRANSPORTS tests in e2e_test/router/test_pd_topologies.py.
_MIXED_TRANSPORT_TOPOLOGY_CASES: tuple[tuple[str, str, str, tuple[str, ...]], ...] = (
    (
        "TestPDMixedTransport",
        "test_every_request_lands_on_a_matching_pair",
        "2p2d-mixed-kv",
        (
            "e2e_test",
            "router",
            "test_pd_topologies.py",
            "TestPDMixedTransport",
            "test_every_request_lands_on_a_matching_pair[2p2d-mixed-kv]",
            "engine",
            "gpu",
            "e2e",
            "model",
            "workers",
            "gateway",
            "parametrize",
            "skipif",
        ),
    ),
    (
        "TestPDMismatchedTransport",
        "test_request_is_refused_at_placement",
        "1p1d-kv-mismatch",
        (
            "e2e_test",
            "router",
            "test_pd_topologies.py",
            "TestPDMismatchedTransport",
            "test_request_is_refused_at_placement[1p1d-kv-mismatch]",
            "engine",
            "gpu",
            "e2e",
            "model",
            "workers",
            "gateway",
            "parametrize",
            "skipif",
        ),
    ),
)


def _natural_device_key(name: str) -> tuple[tuple[int, int | str], ...]:
    """Return a sort key ordering numeric suffixes numerically (mlx5_2 < mlx5_10)."""
    return tuple(
        (0, int(part)) if part.isdigit() else (1, part) for part in re.split(r"(\d+)", name) if part
    )


def format_memlock_limit(limit_bytes: int) -> str:
    """Format an RLIMIT_MEMLOCK value cleanly for CI logs."""
    if limit_bytes == resource.RLIM_INFINITY or limit_bytes < 0:
        return "unlimited"
    kib = limit_bytes / 1024
    if kib >= 1024:
        return f"{limit_bytes // (1024 * 1024)} MiB ({limit_bytes} bytes)"
    return f"{int(kib)} KiB ({limit_bytes} bytes)"


def _ucx_tls_allows_ib(tls: str | None) -> bool:
    """Return True unless ``UCX_TLS`` explicitly excludes InfiniBand/verbs."""
    if tls is None or not tls.strip():
        return True
    raw = tls.strip()
    if raw.startswith("^"):
        denied_tokens = {
            tok.strip().split(":", 1)[0].lower() for tok in raw[1:].split(",") if tok.strip()
        }
        expanded: set[str] = set()
        for tok in denied_tokens:
            expanded.update(_UCX_IB_ALIASES.get(tok, frozenset({tok})))
        return not _UCX_IB_VERBS.issubset(expanded)
    allowed = {tok.strip().split(":", 1)[0].lower() for tok in raw.split(",") if tok.strip()}
    if "all" in allowed or "ib" in allowed or "srd" in allowed or "efa" in allowed:
        return True
    return any(tok.startswith(("rc", "ud", "dc", "ib", "gga")) for tok in allowed)


def _parse_gpu_tier(env: Mapping[str, str]) -> int:
    """Parse ``E2E_GPU_TIER`` as a non-negative integer, returning 0 when unset/invalid."""
    raw = env.get("E2E_GPU_TIER", "").strip()
    try:
        return max(0, int(raw))
    except ValueError:
        return 0


def _split_shell_targets(raw: str) -> list[str]:
    """Split shell-formatted pytest target strings with ``shlex.split``."""
    try:
        return shlex.split(raw)
    except ValueError:
        return raw.split()


def _normalize_target_path(path_part: str) -> str:
    """Normalize a pytest target path (``./``, ``x/.``, ``x/./y`` -> canonical form)."""
    stripped = path_part.strip()
    return os.path.normpath(stripped) if stripped else stripped


def _is_pd_scope(env: Mapping[str, str]) -> bool:
    """Return True if test targets or env configuration indicate PD disaggregation."""
    explicit = env.get("E2E_PD_SCOPE", "").strip().lower()
    if explicit in ("1", "true", "yes", "on"):
        return True
    if explicit in ("0", "false", "no", "off"):
        return False
    test_targets = f"{env.get('E2E_TEST_DIRS', '')} {env.get('E2E_TEST_FILES', '')}".lower()
    if any(token in test_targets for token in ("test_pd_", "test_epd_", "disagg")):
        return True
    target_paths = {
        _normalize_target_path(tok.partition("::")[0]) for tok in _split_shell_targets(test_targets)
    }
    if target_paths & {"e2e_test/router", "e2e_test", "."} and _parse_gpu_tier(env) >= 2:
        # Conservative default: e2e_test/router (and parent directories that collect it)
        # at GPU tier >= 2 include PD tests (including generic -k filters such as
        # '-k streaming'); non-PD gateway lanes on tier >= 2 pass E2E_PD_SCOPE=false.
        return True
    return any(
        env.get(var, "").strip()
        for var in ("E2E_KV_BACKEND", "E2E_VLLM_EXTRA_KV_BACKENDS", "E2E_SGLANG_TRANSFER_BACKEND")
    )


def rdma_requirements(env: Mapping[str, str], gpu_vendor: str) -> tuple[bool, list[str]]:
    """Determine whether the job strictly requires functional RDMA and why."""
    reasons: list[str] = []
    is_pd = _is_pd_scope(env)

    if env.get("E2E_PD_REQUIRE_RDMA", "").strip().lower() in ("1", "true", "yes", "on"):
        reasons.append("E2E_PD_REQUIRE_RDMA is enabled")
    if env.get("MC_FORCE_HCA", "").strip():
        reasons.append("MC_FORCE_HCA is set")

    kv_backend = (
        env.get("E2E_KV_BACKEND", "").strip() or env.get("E2E_VLLM_KV_BACKEND", "").strip()
    ).lower()
    extra_kv = {
        tok.strip().lower()
        for tok in env.get("E2E_VLLM_EXTRA_KV_BACKENDS", "").split(",")
        if tok.strip()
    }
    moriio_backend = env.get("E2E_VLLM_MORIIO_BACKEND", "").strip().lower() or "rdma"
    if ("moriio" == kv_backend or "moriio" in extra_kv) and moriio_backend != "xgmi":
        reasons.append("MoRIIO PD lane is configured with backend=rdma")

    ucx_tls = env.get("UCX_TLS", "").strip()
    if (
        is_pd
        and gpu_vendor == "nvidia"
        and ucx_tls
        and _ucx_tls_allows_ib(ucx_tls)
        and "nixl" in _active_kv_backends(env, gpu_vendor)
    ):
        reasons.append(f"explicit UCX_TLS={ucx_tls!r} enables InfiniBand verbs")
    return bool(reasons), reasons


def _parse_ibv_port_states(stdout: str) -> dict[str, str]:
    """Map port number strings to their ``state:`` values from ``ibv_devinfo`` output."""
    port_states: dict[str, str] = {}
    current_port: str | None = None
    implicit_port = 0
    for raw_line in stdout.splitlines():
        line = raw_line.strip()
        port_match = _IBV_PORT_RE.match(line)
        if port_match:
            current_port = port_match.group(1)
            continue
        if line.startswith("state:"):
            if current_port is not None:
                port_key = current_port
            else:
                implicit_port += 1
                port_key = str(implicit_port)
            state_value = line.split(":", 1)[1].strip()
            port_states.setdefault(port_key, state_value)
    return port_states


def _read_sysfs_port_states(sysfs_root: Path, dev: str) -> dict[str, str]:
    """Read port state strings keyed by port number from ``<sysfs_root>/<dev>/ports/*/state``."""
    ports_dir = sysfs_root / dev / "ports"
    if not ports_dir.exists():
        return {}
    states: dict[str, str] = {}
    try:
        ports = sorted(ports_dir.iterdir(), key=lambda p: _natural_device_key(p.name))
    except OSError:
        return {}
    for port in ports:
        state_file = port / "state"
        try:
            state = state_file.read_text(encoding="utf-8", errors="replace").strip()
        except OSError:
            continue
        if state:
            states[port.name] = state
    return states


def inspect_infiniband_devices(
    sysfs_root: Path = DEFAULT_INFINIBAND_ROOT,
    run_cmd: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
    *,
    probe_ports: bool = True,
) -> dict[str, Any]:
    """Summarize InfiniBand/RoCE sysfs devices, fabric classification, and optional port states.

    When ``probe_ports`` is False, skips ``ibv_devinfo`` and sysfs ``ports/*/state``
    queries so non-RDMA lanes cannot block on driver ``query_port`` firmware commands
    on nodes with wedged HCAs. When ``probe_ports`` is True, records per-port active
    states for both ``ibv_devinfo`` and sysfs fallback paths so callers can validate
    either explicit ``UCX_NET_DEVICES`` / ``MC_FORCE_HCA`` selections or the default
    ``<HCA>:1`` worker pin.
    """
    devices: list[str] = []
    fabric: list[str] = []
    non_fabric: list[str] = []
    active_fabric: list[str] = []
    active_any: list[str] = []
    active_ports: dict[str, list[str]] = {}
    details: list[str] = []

    if sysfs_root.exists():
        try:
            devices = sorted(
                (entry.name for entry in sysfs_root.iterdir()),
                key=_natural_device_key,
            )
        except OSError:
            devices = []

    for dev in devices:
        net_dir = sysfs_root / dev / "device" / "net"
        try:
            netdevs = sorted(entry.name for entry in net_dir.iterdir())
        except OSError:
            netdevs = []
        is_fabric = any(netdev.startswith("rdma") for netdev in netdevs)
        (fabric if is_fabric else non_fabric).append(dev)
        details.append(
            f"{dev}: kind={'fabric' if is_fabric else 'non-fabric'} "
            f"netdevs={','.join(netdevs) or 'none'}"
        )

    if not probe_ports:
        return {
            "present": devices,
            "fabric": fabric,
            "non_fabric": non_fabric,
            "active_fabric": active_fabric,
            "active_any": active_any,
            "active_ports": active_ports,
            "ibv_available": None,
            "port_probe_skipped": True,
            "details": details,
        }

    ibv_available = False
    use_sysfs_fallback = False
    try:
        probe = run_cmd(
            ["ibv_devinfo", "-l"],
            capture_output=True,
            text=True,
            timeout=2,
        )
    except FileNotFoundError:
        use_sysfs_fallback = True
    except subprocess.TimeoutExpired:
        details.append("ibv_devinfo -l timed out; skipping sysfs port reads")
    except OSError as exc:
        details.append(f"ibv_devinfo -l failed ({exc}); skipping sysfs port reads")
    else:
        if probe.returncode == 0:
            ibv_available = True
        else:
            err_detail = (probe.stderr or probe.stdout or "").strip()
            suffix = f": {err_detail}" if err_detail else ""
            details.append(
                f"ibv_devinfo -l error (rc={probe.returncode}{suffix}); skipping sysfs port reads"
            )

    if ibv_available:
        for dev in devices:
            try:
                res = run_cmd(
                    ["ibv_devinfo", "-d", dev],
                    capture_output=True,
                    text=True,
                    timeout=2,
                )
            except subprocess.TimeoutExpired:
                active_ports[dev] = []
                details.append(f"{dev}: ibv_devinfo timed out")
                continue
            except (FileNotFoundError, OSError) as exc:
                active_ports[dev] = []
                details.append(f"{dev}: ibv_devinfo failed ({exc})")
                continue

            if res.returncode != 0:
                # Preserve verbs open/permission errors instead of falling back to sysfs:
                # sysfs link state does not prove libibverbs (UCX/Mooncake) can open the HCA.
                err_detail = (res.stderr or res.stdout or "").strip()
                suffix = f": {err_detail}" if err_detail else ""
                active_ports[dev] = []
                details.append(f"{dev}: ibv_devinfo error (rc={res.returncode}{suffix})")
                continue

            port_states = _parse_ibv_port_states(res.stdout)
            dev_active = [port for port, state in port_states.items() if "PORT_ACTIVE" in state]
            active_ports[dev] = dev_active
            if WORKER_RDMA_PORT in dev_active:
                active_any.append(dev)
                if dev in fabric:
                    active_fabric.append(dev)
            state_summary = (
                "; ".join(f"port {port}: {state}" for port, state in port_states.items())
                if port_states
                else "state: unknown"
            )
            details.append(f"{dev}: {state_summary}")
    elif use_sysfs_fallback:
        for dev in devices:
            port_states = _read_sysfs_port_states(sysfs_root, dev)
            dev_active = [
                port for port, state in port_states.items() if _SYSFS_ACTIVE_RE.search(state)
            ]
            active_ports[dev] = dev_active
            if WORKER_RDMA_PORT in dev_active:
                active_any.append(dev)
                if dev in fabric:
                    active_fabric.append(dev)
            if port_states:
                summary = "; ".join(f"port {port}: {state}" for port, state in port_states.items())
                details.append(f"{dev}: sysfs_state={summary}")

    return {
        "present": devices,
        "fabric": fabric,
        "non_fabric": non_fabric,
        "active_fabric": active_fabric,
        "active_any": active_any,
        "active_ports": active_ports,
        "ibv_available": ibv_available,
        "port_probe_skipped": False,
        "details": details,
    }


def _extract_pytest_k_expr(test_filter: str) -> str | None:
    """Extract the effective ``-k`` expression from a pytest CLI filter string."""
    if not test_filter.strip():
        return None
    try:
        argv = shlex.split(test_filter)
    except ValueError:
        return None
    expr: str | None = None
    idx = 0
    while idx < len(argv):
        arg = argv[idx]
        if arg == "--":
            break
        if arg in ("-k", "--keyword") and idx + 1 < len(argv):
            expr = argv[idx + 1]
            idx += 2
            continue
        if arg.startswith("-k="):
            expr = arg[3:]
        elif arg.startswith("-k") and len(arg) > 2:
            expr = arg[2:]
        elif arg.startswith("--keyword="):
            expr = arg.split("=", 1)[1]
        idx += 1
    return expr


def _eval_pytest_k_expr(expr: str, keywords: tuple[str, ...]) -> bool:
    """Evaluate a pytest ``-k`` boolean expression against an item's keyword names.

    Matches pytest's ``KeywordMatcher`` semantics (case-insensitive substring match
    against any item keyword, including path segments, class, method/param, and
    marker names). Returns True conservatively if the expression cannot be parsed.
    """
    tokens = _PYTEST_K_TOKEN_RE.findall(expr)
    if not tokens:
        return True
    lower_keywords = tuple(kw.lower() for kw in keywords)
    idx = 0

    def parse_or() -> bool:
        nonlocal idx
        val = parse_and()
        while idx < len(tokens) and tokens[idx] == "or":
            idx += 1
            right = parse_and()
            val = val or right
        return val

    def parse_and() -> bool:
        nonlocal idx
        val = parse_not()
        while idx < len(tokens) and tokens[idx] == "and":
            idx += 1
            right = parse_not()
            val = val and right
        return val

    def parse_not() -> bool:
        nonlocal idx
        if idx < len(tokens) and tokens[idx] == "not":
            idx += 1
            return not parse_not()
        return parse_primary()

    def parse_primary() -> bool:
        nonlocal idx
        if idx >= len(tokens):
            raise ValueError("unexpected end of -k expression")
        tok = tokens[idx]
        if tok == "(":
            idx += 1
            val = parse_or()
            if idx >= len(tokens) or tokens[idx] != ")":
                raise ValueError("unclosed '(' in -k expression")
            idx += 1
            return val
        if tok in (")", "and", "or"):
            raise ValueError(f"unexpected token {tok!r}")
        idx += 1
        needle = tok.lower()
        return any(needle in kw for kw in lower_keywords)

    try:
        result = parse_or()
        if idx != len(tokens):
            return True
        return result
    except ValueError:
        return True


def _topology_selects_mixed_transport(
    test_targets: str,
    test_filter: str,
    raw_gpu_tier: str,
) -> bool:
    """Return True if any selected target runs the mixed NIXL+Mooncake topology classes.

    Mirrors ``e2e_test/fixtures/hooks.py:_filter_env_items``: both mixed classes carry
    ``@pytest.mark.gpu(4)``, so an explicit ``E2E_GPU_TIER`` other than ``"4"`` deselects
    them regardless of whether the target is a file or directory.
    """
    tier = raw_gpu_tier.strip()
    if tier and tier != "4":
        return False
    k_expr = _extract_pytest_k_expr(test_filter)
    for raw_target in _split_shell_targets(test_targets):
        path_part, sep, node_part = raw_target.partition("::")
        normalized_path = _normalize_target_path(path_part)
        is_topology_file = normalized_path.endswith("test_pd_topologies.py")
        is_parent_dir = normalized_path in ("e2e_test/router", "e2e_test", ".") and not sep
        if not (is_topology_file or is_parent_dir):
            continue
        node_parts = [part for part in node_part.split("::") if part] if sep else []
        for cls_name, func_name, param_id, keywords in _MIXED_TRANSPORT_TOPOLOGY_CASES:
            if node_parts:
                if node_parts[0] != cls_name.lower():
                    continue
                if len(node_parts) >= 2 and node_parts[1] not in (
                    func_name.lower(),
                    f"{func_name}[{param_id}]".lower(),
                ):
                    continue
            if k_expr is None or _eval_pytest_k_expr(k_expr, keywords):
                return True
    return False


def _active_kv_backends(env: Mapping[str, str], gpu_vendor: str) -> set[str]:
    """Return the KV transfer backend names active for the current lane.

    Mirrors ``Worker.effective_kv_backend()`` in ``e2e_test/infra/worker.py``:
    SGLang defaults to ``mooncake`` (``sglang_transfer_backend()``), TokenSpeed and
    mock always use ``mooncake``, and vLLM defaults to ``nixl`` (``vllm_kv_backend()``)
    while also launching both ``nixl`` and ``mooncake`` when non-AMD
    ``test_pd_topologies.py`` runs select the mixed-transport test classes.
    """
    backends: set[str] = set()
    kv = env.get("E2E_KV_BACKEND", "").strip().lower()
    vllm_kv = env.get("E2E_VLLM_KV_BACKEND", "").strip().lower()
    sglang_kv = env.get("E2E_SGLANG_TRANSFER_BACKEND", "").strip().lower()
    engine = (env.get("E2E_ENGINE") or env.get("E2E_RUNTIME") or "").strip().lower()

    if engine in ("tokenspeed", "mock"):
        backends.add("mooncake")
    elif engine == "sglang":
        backends.add(kv or sglang_kv or "mooncake")
    elif engine == "vllm":
        backends.add(kv or vllm_kv or "nixl")
    elif kv:
        backends.add(kv)
    else:
        if vllm_kv:
            backends.add(vllm_kv)
        if sglang_kv:
            backends.add(sglang_kv)
        if not backends:
            backends.add("nixl")

    if engine in ("vllm", ""):
        for tok in env.get("E2E_VLLM_EXTRA_KV_BACKENDS", "").split(","):
            if tok.strip():
                backends.add(tok.strip().lower())

    test_targets = f"{env.get('E2E_TEST_DIRS', '')} {env.get('E2E_TEST_FILES', '')}".lower()
    if "test_pd_mooncake" in test_targets:
        backends.add("mooncake")
    if "test_pd_nixl" in test_targets:
        backends.add("nixl")
    if (
        engine in ("vllm", "")
        and gpu_vendor != "amd"
        and _topology_selects_mixed_transport(
            test_targets, env.get("E2E_TEST_FILTER", ""), env.get("E2E_GPU_TIER", "")
        )
    ):
        # test_pd_topologies.py (TestPDMixedTransport / TestPDMismatchedTransport)
        # explicitly launches both nixl and mooncake workers on non-AMD vLLM lanes.
        backends.update({"nixl", "mooncake"})
    return backends


def _match_device_specs(
    spec_str: str,
    active_ports: Mapping[str, list[str]],
    present: list[str],
    *,
    portless_matches_any: bool = True,
) -> list[str]:
    """Return active ``<dev>:<port>`` entries allowed by a comma-separated device spec.

    Supports ``all``, negation lists (``^mlx5_0:1,mlx5_1``), explicit ``<dev>:<port>``
    specs, and (when ``portless_matches_any`` is True) portless ``<dev>`` specs.
    UCX ``UCX_NET_DEVICES`` matches full ``<dev>:<port>`` names and must pass
    ``portless_matches_any=False``, whereas ``MC_FORCE_HCA`` accepts HCA names without
    a port suffix and passes ``portless_matches_any=True``.
    """
    raw = spec_str.strip()
    if not raw:
        return []
    if raw.lower() == "all":
        return [f"{dev}:{port}" for dev in present for port in active_ports.get(dev, [])]
    if raw.startswith("^"):
        denied_devs: set[str] = set()
        denied_pairs: set[tuple[str, str]] = set()
        for tok in raw[1:].split(","):
            entry = tok.strip()
            if not entry:
                continue
            if ":" in entry:
                dev, port = (part.strip() for part in entry.split(":", 1))
                denied_pairs.add((dev, port))
            elif portless_matches_any:
                denied_devs.add(entry)
        return [
            f"{dev}:{port}"
            for dev in present
            for port in active_ports.get(dev, [])
            if dev not in denied_devs and (dev, port) not in denied_pairs
        ]

    matched: list[str] = []
    seen: set[str] = set()
    for tok in raw.split(","):
        entry = tok.strip()
        if not entry:
            continue
        if ":" in entry:
            dev, port = (part.strip() for part in entry.split(":", 1))
            if port in active_ports.get(dev, []):
                spec = f"{dev}:{port}"
                if spec not in seen:
                    seen.add(spec)
                    matched.append(spec)
        elif portless_matches_any:
            for port in active_ports.get(entry, []):
                spec = f"{entry}:{port}"
                if spec not in seen:
                    seen.add(spec)
                    matched.append(spec)
    return matched


def _validate_active_rdma_devices(
    env: Mapping[str, str],
    gpu_vendor: str,
    ib_info: Mapping[str, Any],
) -> tuple[list[str], list[str]]:
    """Validate active RDMA links per KV backend so UCX settings cannot mask Mooncake/MoRIIO."""
    present: list[str] = ib_info["present"]
    fabric: list[str] = ib_info["fabric"]
    active_ports: Mapping[str, list[str]] = ib_info.get("active_ports", {})
    context = f"(present={present}, fabric={fabric}, ibv_devinfo={ib_info['ibv_available']})."

    pd_require_rdma = env.get("E2E_PD_REQUIRE_RDMA", "").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )
    ucx_tls = env.get("UCX_TLS", "").strip()
    ucx_net_devices = env.get("UCX_NET_DEVICES", "").strip()
    mc_force_hca = env.get("MC_FORCE_HCA", "").strip()
    moriio_backend = env.get("E2E_VLLM_MORIIO_BACKEND", "").strip().lower() or "rdma"
    backends = _active_kv_backends(env, gpu_vendor)

    # Effective UCX IB enablement matches e2e_test/infra/worker.py:1184-1197:
    # AMD enables UCX IB by default when UCX_TLS is unset; NVIDIA only when
    # E2E_PD_REQUIRE_RDMA is set or UCX_TLS explicitly permits IB.
    ucx_uses_ib = (
        _ucx_tls_allows_ib(ucx_tls) if ucx_tls else (gpu_vendor != "nvidia" or pd_require_rdma)
    )
    nixl_needs_rdma = "nixl" in backends and ucx_uses_ib
    mooncake_needs_rdma = bool(mc_force_hca) or ("mooncake" in backends and pd_require_rdma)
    moriio_needs_rdma = "moriio" in backends and moriio_backend != "xgmi"

    failures: list[str] = []
    verified: list[str] = []

    def _record(items: list[str]) -> None:
        for item in items:
            if item not in verified:
                verified.append(item)

    if nixl_needs_rdma:
        if ucx_net_devices:
            ucx_active = _match_device_specs(
                ucx_net_devices, active_ports, present, portless_matches_any=False
            )
            if ucx_active:
                _record(ucx_active)
            else:
                failures.append(
                    f"No ACTIVE RDMA HCA verified for UCX_NET_DEVICES={ucx_net_devices!r} {context}"
                )
        elif fabric:
            default_active = ib_info["active_fabric"]
            if default_active:
                _record(default_active)
            else:
                failures.append(f"No ACTIVE RDMA HCA verified on port {WORKER_RDMA_PORT} {context}")
        else:
            default_active = [dev for dev in present if active_ports.get(dev)]
            if default_active:
                _record(default_active)
            else:
                failures.append(f"No ACTIVE RDMA HCA verified {context}")

    if mooncake_needs_rdma:
        if mc_force_hca:
            mc_active = _match_device_specs(
                mc_force_hca, active_ports, present, portless_matches_any=True
            )
            if mc_active:
                _record(mc_active)
            else:
                failures.append(
                    f"No ACTIVE RDMA HCA verified for MC_FORCE_HCA={mc_force_hca!r} {context}"
                )
        else:
            candidates = fabric if fabric else present
            mc_fabric_active = [dev for dev in candidates if active_ports.get(dev)]
            if mc_fabric_active:
                _record(mc_fabric_active)
            else:
                failures.append(f"No ACTIVE RDMA HCA verified for Mooncake fabric {context}")

    if moriio_needs_rdma:
        candidates = fabric if fabric else present
        moriio_active = [dev for dev in candidates if active_ports.get(dev)]
        if moriio_active:
            _record(moriio_active)
        else:
            failures.append(f"No ACTIVE RDMA HCA verified for MoRIIO fabric {context}")

    if not (nixl_needs_rdma or mooncake_needs_rdma or moriio_needs_rdma):
        candidates = fabric if fabric else present
        fallback_active = [dev for dev in candidates if active_ports.get(dev)]
        if fallback_active:
            _record(fallback_active)
        else:
            failures.append(f"No ACTIVE RDMA HCA verified {context}")

    return verified, failures


def inspect_gpu_p2p(
    gpu_vendor: str,
    run_cmd: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
) -> str:
    """Capture a short best-effort GPU topology / device listing for logs."""
    cmd = ["amd-smi", "list"] if gpu_vendor == "amd" else ["nvidia-smi", "topo", "-p2p", "r"]
    try:
        res = run_cmd(cmd, capture_output=True, text=True, timeout=5)
        output = (res.stdout or res.stderr or "").strip()
        if res.returncode == 0 and output:
            return output
    except (FileNotFoundError, subprocess.TimeoutExpired, OSError):
        pass
    return "(unavailable)"


def run_preflight(
    env: Mapping[str, str],
    gpu_vendor: str,
    *,
    sysfs_root: Path = DEFAULT_INFINIBAND_ROOT,
    memlock_reader: Callable[[], tuple[int, int]] = lambda: resource.getrlimit(
        resource.RLIMIT_MEMLOCK
    ),
    run_cmd: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
    out: Any = None,
    err: Any = None,
) -> int:
    """Run diagnostics and fail fast when RDMA is required on an unhealthy host."""
    stream = sys.stdout if out is None else out
    err_stream = sys.stderr if err is None else err
    soft_memlock, hard_memlock = memlock_reader()
    requires_rdma, rdma_reasons = rdma_requirements(env, gpu_vendor)
    ib_info = inspect_infiniband_devices(
        sysfs_root=sysfs_root, run_cmd=run_cmd, probe_ports=requires_rdma
    )
    gpu_topo = inspect_gpu_p2p(gpu_vendor=gpu_vendor, run_cmd=run_cmd)

    print("=== GPU & RDMA Pre-Flight Diagnostics ===", file=stream)
    print(f"Host: {socket.gethostname()}", file=stream)
    if runner := env.get("RUNNER_NAME"):
        print(f"Runner: {runner}", file=stream)
    print(f"GPU vendor: {gpu_vendor}", file=stream)
    print(
        "RLIMIT_MEMLOCK: "
        f"soft={format_memlock_limit(soft_memlock)}, hard={format_memlock_limit(hard_memlock)}",
        file=stream,
    )
    if ib_info["port_probe_skipped"]:
        print(
            f"InfiniBand HCAs: present={ib_info['present']} fabric={ib_info['fabric']} "
            f"non_fabric={ib_info['non_fabric']} (port probe skipped; RDMA not required)",
            file=stream,
        )
    else:
        print(
            f"InfiniBand HCAs: present={ib_info['present']} fabric={ib_info['fabric']} "
            f"non_fabric={ib_info['non_fabric']} active_fabric={ib_info['active_fabric']} "
            f"ibv_devinfo={ib_info['ibv_available']}",
            file=stream,
        )
    for line in ib_info["details"]:
        print(f"  {line}", file=stream)
    print(f"GPU P2P/Topology:\n{gpu_topo}", file=stream)

    if not requires_rdma:
        if gpu_vendor == "nvidia" and _is_pd_scope(env):
            print(
                "PD transport mode: single-node intranode decoupled from RDMA "
                "(NIXL -> UCX CUDA IPC/shm/tcp; Mooncake -> MC_FORCE_TCP=1).",
                file=stream,
            )
        else:
            print("RDMA requirement: not required for this lane.", file=stream)
        return 0

    print(f"RDMA requirement: REQUIRED ({'; '.join(rdma_reasons)})", file=stream)
    failures: list[str] = []
    if soft_memlock != resource.RLIM_INFINITY and 0 <= soft_memlock < MIN_RDMA_MEMLOCK_BYTES:
        failures.append(
            f"RLIMIT_MEMLOCK soft limit is {format_memlock_limit(soft_memlock)} "
            f"(< {format_memlock_limit(MIN_RDMA_MEMLOCK_BYTES)}); RDMA CQ/MR allocation will fail "
            "(configure --ulimit memlock=-1:-1 or host containerd LimitMEMLOCK=infinity)."
        )

    active_rdma: list[str] = []
    if not ib_info["present"]:
        failures.append(f"No InfiniBand devices found under {sysfs_root}.")
    else:
        active_rdma, device_failures = _validate_active_rdma_devices(env, gpu_vendor, ib_info)
        failures.extend(device_failures)

    if failures:
        for failure in failures:
            print(f"ERROR: {failure}", file=err_stream)
        return 1

    print(f"Pre-flight check passed (active RDMA HCAs: {active_rdma}).", file=stream)
    return 0


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint invoked by CI workflows before starting E2E tests."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--gpu-vendor",
        default=os.environ.get("E2E_GPU_VENDOR", "nvidia"),
        help="Target GPU vendor (nvidia or amd)",
    )
    args = parser.parse_args(argv)
    gpu_vendor = args.gpu_vendor.strip().lower() or "nvidia"
    try:
        return run_preflight(os.environ, gpu_vendor)
    except Exception as exc:
        requires_rdma, _ = rdma_requirements(os.environ, gpu_vendor)
        print(f"WARNING: pre-flight check raised {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1 if requires_rdma else 0


if __name__ == "__main__":
    raise SystemExit(main())
