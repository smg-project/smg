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
import socket
import subprocess
import sys
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

MIN_RDMA_MEMLOCK_BYTES = 64 * 1024 * 1024
DEFAULT_INFINIBAND_ROOT = Path("/sys/class/infiniband")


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


def _ucx_tls_allows_ib(tls: str) -> bool:
    """Return True when an explicit UCX_TLS setting permits InfiniBand transports."""
    raw = tls.strip()
    if not raw:
        return True
    if raw.startswith("^"):
        denied = {tok.strip().split(":", 1)[0].lower() for tok in raw[1:].split(",") if tok.strip()}
        if "all" in denied or "ib" in denied:
            return False
        return not {"rc_verbs", "rc_mlx5", "ud_verbs", "ud_mlx5", "dc_mlx5"}.issubset(denied)
    allowed = {tok.strip().split(":", 1)[0].lower() for tok in raw.split(",") if tok.strip()}
    if "all" in allowed or "ib" in allowed or "srd" in allowed or "efa" in allowed:
        return True
    return any(tok.startswith(("rc", "ud", "dc", "ib", "gga")) for tok in allowed)


def _is_pd_scope(env: Mapping[str, str]) -> bool:
    """Return True if test targets or env configuration indicate PD disaggregation."""
    test_targets = f"{env.get('E2E_TEST_DIRS', '')} {env.get('E2E_TEST_FILES', '')}".lower()
    if any(token in test_targets for token in ("test_pd_", "test_epd_", "disagg")):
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
    if is_pd and gpu_vendor == "nvidia" and ucx_tls and _ucx_tls_allows_ib(ucx_tls):
        reasons.append(f"explicit UCX_TLS={ucx_tls!r} enables InfiniBand verbs")
    return bool(reasons), reasons


def inspect_infiniband_devices(
    sysfs_root: Path = DEFAULT_INFINIBAND_ROOT,
    run_cmd: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
) -> dict[str, Any]:
    """Summarize InfiniBand/RoCE sysfs devices, fabric classification, and link states."""
    devices: list[str] = []
    fabric: list[str] = []
    non_fabric: list[str] = []
    active_fabric: list[str] = []
    active_any: list[str] = []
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

    ibv_available = False
    try:
        probe = run_cmd(
            ["ibv_devinfo", "-l"],
            capture_output=True,
            text=True,
            timeout=2,
        )
        ibv_available = probe.returncode == 0
    except (FileNotFoundError, subprocess.TimeoutExpired, OSError):
        ibv_available = False

    if ibv_available:
        for dev in devices:
            try:
                res = run_cmd(
                    ["ibv_devinfo", dev],
                    capture_output=True,
                    text=True,
                    timeout=2,
                )
            except (FileNotFoundError, subprocess.TimeoutExpired, OSError):
                continue
            state_line = next(
                (line.strip() for line in res.stdout.splitlines() if "state:" in line),
                "state: unknown",
            )
            if res.returncode == 0 and "PORT_ACTIVE" in state_line:
                active_any.append(dev)
                if dev in fabric:
                    active_fabric.append(dev)
            details.append(f"{dev}: {state_line}")

    return {
        "present": devices,
        "fabric": fabric,
        "non_fabric": non_fabric,
        "active_fabric": active_fabric,
        "active_any": active_any,
        "ibv_available": ibv_available,
        "details": details,
    }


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
    ib_info = inspect_infiniband_devices(sysfs_root=sysfs_root, run_cmd=run_cmd)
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

    active_rdma = ib_info["active_fabric"] if ib_info["fabric"] else ib_info["active_any"]
    if not ib_info["present"]:
        failures.append(f"No InfiniBand devices found under {sysfs_root}.")
    elif ib_info["ibv_available"] and not active_rdma:
        failures.append(
            "No PORT_ACTIVE RDMA HCA found "
            f"(present={ib_info['present']}, fabric={ib_info['fabric']})."
        )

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
    return run_preflight(os.environ, args.gpu_vendor.strip().lower() or "nvidia")


if __name__ == "__main__":
    raise SystemExit(main())
