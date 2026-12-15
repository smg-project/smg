"""CPU-only unit tests for scripts/ci_preflight_gpu_env.py and container memlock config."""

from __future__ import annotations

import ast
import io
import json
import re
import resource
import subprocess
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import yaml

from scripts import ci_preflight_gpu_env as preflight

REPO_ROOT = Path(__file__).resolve().parents[2]


def _make_ib_sysfs(
    tmp_path: Path,
    mapping: dict[str, str | None],
    port_states: dict[str, str | dict[str, str]] | None = None,
) -> Path:
    root = tmp_path / "infiniband"
    root.mkdir(parents=True, exist_ok=True)
    for dev, netdev in mapping.items():
        dev_dir = root / dev / "device"
        if netdev is None:
            dev_dir.mkdir(parents=True)
        else:
            (dev_dir / "net" / netdev).mkdir(parents=True)
        if port_states and dev in port_states:
            dev_ports = port_states[dev]
            if isinstance(dev_ports, str):
                dev_ports = {"1": dev_ports}
            for port_num, state_text in dev_ports.items():
                port_dir = root / dev / "ports" / port_num
                port_dir.mkdir(parents=True)
                (port_dir / "state").write_text(state_text, encoding="utf-8")
    return root


def _ibv_runner(
    active: set[str],
    available: bool = True,
    per_device_ports: dict[str, dict[str, str]] | None = None,
):
    def fake_run(cmd, **_kwargs):
        if cmd[0] == "ibv_devinfo":
            if not available:
                raise FileNotFoundError("ibv_devinfo")
            if cmd == ["ibv_devinfo", "-l"]:
                return SimpleNamespace(returncode=0, stdout="1 HCA\n", stderr="")
            assert len(cmd) == 3 and cmd[:2] == ["ibv_devinfo", "-d"], f"unexpected cmd: {cmd!r}"
            dev = cmd[2]
            if per_device_ports and dev in per_device_ports:
                lines = [f"hca_id:\t{dev}"]
                for port_num, state in per_device_ports[dev].items():
                    lines.append(f"\t\tport:\t{port_num}")
                    lines.append(f"\t\t\tstate:\t\t{state}")
                return SimpleNamespace(returncode=0, stdout="\n".join(lines) + "\n", stderr="")
            state = "PORT_ACTIVE (4)" if dev in active else "PORT_DOWN (1)"
            return SimpleNamespace(
                returncode=0,
                stdout=f"hca_id:\t{dev}\n\t\tport:\t1\n\t\t\tstate:\t\t{state}\n",
                stderr="",
            )
        return SimpleNamespace(returncode=0, stdout="GPU0\tNV12\n", stderr="")

    return fake_run


_TOKEN_RE = re.compile(
    r"\s*(?:"
    r"('(?:[^']|'')*')"
    r"|(\|\||&&|!=|==|[!(),.])"
    r"|([A-Za-z_][A-Za-z0-9_.-]*)"
    r")"
)


def _eval_gha_expr(expr: str, ctx: dict[str, dict[str, Any]]) -> Any:
    """Evaluate a GitHub Actions ``${{ ... }}`` expression against ``ctx``."""
    stripped = expr.strip()
    assert stripped.startswith("${{") and stripped.endswith("}}"), stripped
    body = stripped[3:-2].strip()
    tokens: list[tuple[str, str]] = []
    pos = 0
    while pos < len(body):
        match = _TOKEN_RE.match(body, pos)
        assert match is not None, f"Unexpected token at {body[pos:]!r}"
        pos = match.end()
        if match.group(1) is not None:
            tokens.append(("STR", match.group(1)[1:-1].replace("''", "'")))
        elif match.group(2) is not None:
            tokens.append(("OP", match.group(2)))
        elif match.group(3) is not None:
            tokens.append(("IDENT", match.group(3)))
    idx = 0

    def peek() -> tuple[str, str] | None:
        return tokens[idx] if idx < len(tokens) else None

    def take(expected: str | None = None) -> tuple[str, str]:
        nonlocal idx
        tok = tokens[idx]
        if expected is not None:
            assert tok[1] == expected, f"Expected {expected!r}, got {tok!r}"
        idx += 1
        return tok

    def parse_or(active: bool = True) -> Any:
        left = parse_and(active)
        while (tok := peek()) is not None and tok == ("OP", "||"):
            take("||")
            right = parse_and(active and not bool(left))
            if active:
                left = left if left else right
        return left

    def parse_and(active: bool = True) -> Any:
        left = parse_eq(active)
        while (tok := peek()) is not None and tok == ("OP", "&&"):
            take("&&")
            right = parse_eq(active and bool(left))
            if active:
                left = right if left else left
        return left

    def parse_eq(active: bool = True) -> Any:
        left = parse_unary(active)
        while (tok := peek()) is not None and tok[0] == "OP" and tok[1] in ("==", "!="):
            op = take()[1]
            right = parse_unary(active)
            if active:
                left = (left == right) if op == "==" else (left != right)
        return left

    def parse_unary(active: bool = True) -> Any:
        if peek() == ("OP", "!"):
            take("!")
            val = parse_unary(active)
            return (not val) if active else None
        value = parse_primary(active)
        while peek() == ("OP", "."):
            take(".")
            key = take()[1]
            if active:
                value = value.get(key, "")
        return value

    def parse_primary(active: bool = True) -> Any:
        tok = peek()
        assert tok is not None
        if tok == ("OP", "("):
            take("(")
            val = parse_or(active)
            take(")")
            return val
        if tok[0] == "STR":
            val = take()[1]
            return val if active else None
        ident = take()[1]
        if peek() == ("OP", "("):
            take("(")
            args: list[Any] = []
            if peek() != ("OP", ")"):
                args.append(parse_or(active))
                while peek() == ("OP", ","):
                    take(",")
                    args.append(parse_or(active))
            take(")")
            if not active:
                return None
            if ident == "contains":
                return str(args[1]).lower() in str(args[0]).lower()
            if ident == "toJSON":
                return json.dumps(args[0])
            if ident == "fromJSON":
                return json.loads(args[0])
            if ident == "format":
                return args[0].format(*args[1:])
            raise AssertionError(f"Unsupported GHA function: {ident}")
        if not active:
            return None
        root, _, key = ident.partition(".")
        return ctx[root].get(key, "")

    result = parse_or()
    assert idx == len(tokens), f"Trailing tokens: {tokens[idx:]!r}"
    return result


def test_preflight_decoupled_nvidia_pd_passes_with_64kib_memlock_and_bad_nic(tmp_path, monkeypatch):
    sysfs = _make_ib_sysfs(
        tmp_path,
        {"mlx5_0": "rdma0", "mlx5_2": "eth0"},
        port_states={"mlx5_0": "1: DOWN\n"},
    )
    out, err = io.StringIO(), io.StringIO()

    def forbid_sysfs_port_read(*_args, **_kwargs):
        raise AssertionError("non-RDMA preflight must not read sysfs ports/*/state")

    def forbid_ibv_run(cmd, **_kwargs):
        assert cmd[0] != "ibv_devinfo", f"non-RDMA preflight must not run ibv_devinfo: {cmd!r}"
        return SimpleNamespace(returncode=0, stdout="GPU0\tNV12\n", stderr="")

    monkeypatch.setattr(preflight, "_read_sysfs_port_states", forbid_sysfs_port_read)
    rc = preflight.run_preflight(
        {
            "RUNNER_NAME": "4-gpu-h100-runner",
            "E2E_ENGINE": "sglang",
            "E2E_TEST_DIRS": "e2e_test/router/test_pd_topologies.py",
        },
        "nvidia",
        sysfs_root=sysfs,
        memlock_reader=lambda: (65536, 65536),
        run_cmd=forbid_ibv_run,
        out=out,
        err=err,
    )

    assert rc == 0
    assert "64 KiB (65536 bytes)" in out.getvalue()
    assert "port probe skipped; RDMA not required" in out.getvalue()
    assert "decoupled from RDMA" in out.getvalue()
    assert err.getvalue() == ""


@pytest.mark.parametrize(
    "extra_env",
    [
        {"E2E_PD_REQUIRE_RDMA": "1"},
        {"MC_FORCE_HCA": "mlx5_0"},
        {"E2E_VLLM_KV_BACKEND": "moriio", "E2E_VLLM_MORIIO_BACKEND": "rdma"},
        {"UCX_TLS": "all"},
    ],
)
def test_preflight_rdma_required_fails_fast_on_low_memlock(tmp_path, extra_env):
    sysfs = _make_ib_sysfs(tmp_path, {"mlx5_0": "rdma0"})
    out, err = io.StringIO(), io.StringIO()
    rc = preflight.run_preflight(
        {"E2E_TEST_DIRS": "e2e_test/router/test_pd_topologies.py", **extra_env},
        "nvidia",
        sysfs_root=sysfs,
        memlock_reader=lambda: (65536, 65536),
        run_cmd=_ibv_runner(active={"mlx5_0"}),
        out=out,
        err=err,
    )

    assert rc == 1
    assert "RLIMIT_MEMLOCK soft limit is 64 KiB" in err.getvalue()


def test_preflight_recognizes_2gpu_pd_router_lane_and_excludes_1gpu_gateway(tmp_path):
    sysfs = _make_ib_sysfs(tmp_path, {"mlx5_0": "rdma0"})
    # Exact e2e-2gpu-pd workflow env: test_dirs=e2e_test/router, gpu_tier=2, vllm_kv_backend=nixl.
    out, err = io.StringIO(), io.StringIO()
    rc_2gpu = preflight.run_preflight(
        {
            "E2E_TEST_DIRS": "e2e_test/router",
            "E2E_GPU_TIER": "2",
            "E2E_VLLM_KV_BACKEND": "nixl",
            "E2E_KV_BACKEND": "",
            "UCX_TLS": "all",
        },
        "nvidia",
        sysfs_root=sysfs,
        memlock_reader=lambda: (65536, 65536),
        run_cmd=_ibv_runner(active={"mlx5_0"}),
        out=out,
        err=err,
    )
    assert rc_2gpu == 1
    assert "explicit UCX_TLS='all'" in out.getvalue()

    # 1-GPU gateway lane also points at e2e_test/router but cannot run PD.
    out_1gpu, err_1gpu = io.StringIO(), io.StringIO()
    rc_1gpu = preflight.run_preflight(
        {
            "E2E_TEST_DIRS": "e2e_test/router",
            "E2E_GPU_TIER": "1",
            "E2E_VLLM_KV_BACKEND": "nixl",
            "E2E_KV_BACKEND": "",
            "UCX_TLS": "all",
        },
        "nvidia",
        sysfs_root=sysfs,
        memlock_reader=lambda: (65536, 65536),
        run_cmd=_ibv_runner(active={"mlx5_0"}),
        out=out_1gpu,
        err=err_1gpu,
    )
    assert rc_1gpu == 0
    assert err_1gpu.getvalue() == ""

    # Generic pytest filter (e.g. '-k streaming', which matches test_pd_responses.py)
    # on e2e_test/router at tier 2 must still be treated as PD scope.
    out_filter, err_filter = io.StringIO(), io.StringIO()
    rc_filter = preflight.run_preflight(
        {
            "E2E_TEST_DIRS": "e2e_test/router",
            "E2E_GPU_TIER": "2",
            "E2E_TEST_FILTER": "-k streaming",
            "E2E_VLLM_KV_BACKEND": "nixl",
            "E2E_KV_BACKEND": "",
            "UCX_TLS": "all",
        },
        "nvidia",
        sysfs_root=sysfs,
        memlock_reader=lambda: (65536, 65536),
        run_cmd=_ibv_runner(active={"mlx5_0"}),
        out=out_filter,
        err=err_filter,
    )
    assert rc_filter == 1
    assert "explicit UCX_TLS='all'" in out_filter.getvalue()

    # 4-GPU gateway lane explicitly declares E2E_PD_SCOPE=false (via workflow pd_scope: "false").
    out_4gpu_gw, err_4gpu_gw = io.StringIO(), io.StringIO()
    rc_4gpu_gw = preflight.run_preflight(
        {
            "E2E_TEST_DIRS": "e2e_test/router",
            "E2E_GPU_TIER": "4",
            "E2E_TEST_FILTER": "-k TestIGWMixedWorkerClassification",
            "E2E_PD_SCOPE": "false",
            "E2E_VLLM_KV_BACKEND": "nixl",
            "E2E_KV_BACKEND": "",
            "UCX_TLS": "all",
        },
        "nvidia",
        sysfs_root=sysfs,
        memlock_reader=lambda: (65536, 65536),
        run_cmd=_ibv_runner(active={"mlx5_0"}),
        out=out_4gpu_gw,
        err=err_4gpu_gw,
    )
    assert rc_4gpu_gw == 0
    assert "RDMA requirement: not required for this lane." in out_4gpu_gw.getvalue()
    assert "PD transport mode:" not in out_4gpu_gw.getvalue()
    assert err_4gpu_gw.getvalue() == ""


def test_preflight_explicit_ucx_net_devices_and_mc_force_hca_port_selection(tmp_path):
    # Port 1 DOWN + Port 2 ACTIVE: explicit UCX_NET_DEVICES=mlx5_0:2 must PASS in both
    # ibv_devinfo and sysfs fallback paths (workers preserve UCX_NET_DEVICES via setdefault).
    sysfs_p2_up = _make_ib_sysfs(
        tmp_path / "p2_up",
        {"mlx5_0": "rdma0"},
        port_states={"mlx5_0": {"1": "1: DOWN\n", "2": "4: ACTIVE\n"}},
    )
    for available in (True, False):
        out_ok, err_ok = io.StringIO(), io.StringIO()
        rc_ok = preflight.run_preflight(
            {
                "E2E_TEST_DIRS": "e2e_test/router/test_pd_topologies.py",
                "UCX_TLS": "all",
                "UCX_NET_DEVICES": "mlx5_0:2",
            },
            "nvidia",
            sysfs_root=sysfs_p2_up,
            memlock_reader=lambda: (resource.RLIM_INFINITY, resource.RLIM_INFINITY),
            run_cmd=_ibv_runner(
                active=set(),
                available=available,
                per_device_ports={"mlx5_0": {"1": "PORT_DOWN (1)", "2": "PORT_ACTIVE (4)"}},
            ),
            out=out_ok,
            err=err_ok,
        )
        assert rc_ok == 0
        assert "Pre-flight check passed (active RDMA HCAs: ['mlx5_0:2'])" in out_ok.getvalue()
        assert err_ok.getvalue() == ""

        # Negation list excluding port 1 leaves active port 2 permitted.
        out_neg, err_neg = io.StringIO(), io.StringIO()
        rc_neg = preflight.run_preflight(
            {
                "E2E_TEST_DIRS": "e2e_test/router/test_pd_topologies.py",
                "UCX_TLS": "all",
                "UCX_NET_DEVICES": "^mlx5_0:1",
            },
            "nvidia",
            sysfs_root=sysfs_p2_up,
            memlock_reader=lambda: (resource.RLIM_INFINITY, resource.RLIM_INFINITY),
            run_cmd=_ibv_runner(
                active=set(),
                available=available,
                per_device_ports={"mlx5_0": {"1": "PORT_DOWN (1)", "2": "PORT_ACTIVE (4)"}},
            ),
            out=out_neg,
            err=err_neg,
        )
        assert rc_neg == 0
        assert err_neg.getvalue() == ""

    # Port 1 ACTIVE + Port 2 DOWN: explicit UCX_NET_DEVICES=mlx5_0:2 must FAIL in both paths.
    sysfs_p1_up = _make_ib_sysfs(
        tmp_path / "p1_up",
        {"mlx5_0": "rdma0"},
        port_states={"mlx5_0": {"1": "4: ACTIVE\n", "2": "1: DOWN\n"}},
    )
    for available in (True, False):
        out_bad, err_bad = io.StringIO(), io.StringIO()
        rc_bad = preflight.run_preflight(
            {
                "E2E_TEST_DIRS": "e2e_test/router/test_pd_topologies.py",
                "UCX_TLS": "all",
                "UCX_NET_DEVICES": "mlx5_0:2",
            },
            "nvidia",
            sysfs_root=sysfs_p1_up,
            memlock_reader=lambda: (resource.RLIM_INFINITY, resource.RLIM_INFINITY),
            run_cmd=_ibv_runner(
                active=set(),
                available=available,
                per_device_ports={"mlx5_0": {"1": "PORT_ACTIVE (4)", "2": "PORT_DOWN (1)"}},
            ),
            out=out_bad,
            err=err_bad,
        )
        assert rc_bad == 1
        assert "No ACTIVE RDMA HCA verified for UCX_NET_DEVICES='mlx5_0:2'" in err_bad.getvalue()

    # MC_FORCE_HCA validates the forced HCA specifically.
    sysfs_two = _make_ib_sysfs(
        tmp_path / "two",
        {"mlx5_0": "rdma0", "mlx5_1": "rdma1"},
        port_states={
            "mlx5_0": {"1": "1: DOWN\n", "2": "4: ACTIVE\n"},
            "mlx5_1": {"1": "1: DOWN\n"},
        },
    )
    out_mc_ok, err_mc_ok = io.StringIO(), io.StringIO()
    assert (
        preflight.run_preflight(
            {
                "E2E_TEST_DIRS": "e2e_test/router/test_pd_topologies.py",
                "MC_FORCE_HCA": "mlx5_0",
            },
            "nvidia",
            sysfs_root=sysfs_two,
            memlock_reader=lambda: (resource.RLIM_INFINITY, resource.RLIM_INFINITY),
            run_cmd=_ibv_runner(active=set(), available=False),
            out=out_mc_ok,
            err=err_mc_ok,
        )
        == 0
    )
    out_mc_bad, err_mc_bad = io.StringIO(), io.StringIO()
    assert (
        preflight.run_preflight(
            {
                "E2E_TEST_DIRS": "e2e_test/router/test_pd_topologies.py",
                "MC_FORCE_HCA": "mlx5_1",
            },
            "nvidia",
            sysfs_root=sysfs_two,
            memlock_reader=lambda: (resource.RLIM_INFINITY, resource.RLIM_INFINITY),
            run_cmd=_ibv_runner(active=set(), available=False),
            out=out_mc_bad,
            err=err_mc_bad,
        )
        == 1
    )
    assert "No ACTIVE RDMA HCA verified for MC_FORCE_HCA='mlx5_1'" in err_mc_bad.getvalue()

    # Portless UCX_NET_DEVICES (e.g. 'mlx5_0' without ':port') is rejected because UCX
    # matches full '<dev>:<port>' resource names.
    out_portless, err_portless = io.StringIO(), io.StringIO()
    assert (
        preflight.run_preflight(
            {
                "E2E_TEST_DIRS": "e2e_test/router/test_pd_topologies.py",
                "UCX_TLS": "all",
                "UCX_NET_DEVICES": "mlx5_0",
            },
            "nvidia",
            sysfs_root=sysfs_p1_up,
            memlock_reader=lambda: (resource.RLIM_INFINITY, resource.RLIM_INFINITY),
            run_cmd=_ibv_runner(active={"mlx5_0"}),
            out=out_portless,
            err=err_portless,
        )
        == 1
    )
    assert "No ACTIVE RDMA HCA verified for UCX_NET_DEVICES='mlx5_0'" in err_portless.getvalue()

    # On NVIDIA with MC_FORCE_HCA set and UCX_TLS unset (so workers install non-IB
    # DEFAULT_NVIDIA_UCX_TLS), a TCP UCX_NET_DEVICES='eth0' must not fail preflight.
    out_mc_tcp_ucx, err_mc_tcp_ucx = io.StringIO(), io.StringIO()
    assert (
        preflight.run_preflight(
            {
                "E2E_TEST_DIRS": "e2e_test/router/test_pd_topologies.py",
                "MC_FORCE_HCA": "mlx5_0",
                "UCX_NET_DEVICES": "eth0",
            },
            "nvidia",
            sysfs_root=sysfs_p1_up,
            memlock_reader=lambda: (resource.RLIM_INFINITY, resource.RLIM_INFINITY),
            run_cmd=_ibv_runner(active={"mlx5_0"}),
            out=out_mc_tcp_ucx,
            err=err_mc_tcp_ucx,
        )
        == 0
    )
    assert err_mc_tcp_ucx.getvalue() == ""

    # Mooncake RDMA cannot be bypassed by UCX_NET_DEVICES pointing at an active management NIC
    # when the RDMA fabric HCA is down (worker.py still configures Mooncake to use fabric HCAs).
    sysfs_mc_fabric_down = _make_ib_sysfs(
        tmp_path / "mc_fabric_down",
        {"mlx5_0": "eth0", "mlx5_1": "rdma0"},
        port_states={"mlx5_0": {"1": "4: ACTIVE\n"}, "mlx5_1": {"1": "1: DOWN\n"}},
    )
    for engine_env in (
        {"E2E_ENGINE": "vllm", "E2E_VLLM_KV_BACKEND": "mooncake"},
        {"E2E_ENGINE": "sglang", "E2E_VLLM_KV_BACKEND": "nixl"},
        {"E2E_ENGINE": "tokenspeed", "E2E_VLLM_KV_BACKEND": "nixl"},
    ):
        for available in (True, False):
            out_mc_bypass, err_mc_bypass = io.StringIO(), io.StringIO()
            rc_mc_bypass = preflight.run_preflight(
                {
                    "E2E_TEST_DIRS": "e2e_test/router/test_pd_topologies.py",
                    "E2E_PD_REQUIRE_RDMA": "1",
                    "UCX_NET_DEVICES": "mlx5_0:1",
                    **engine_env,
                },
                "nvidia",
                sysfs_root=sysfs_mc_fabric_down,
                memlock_reader=lambda: (resource.RLIM_INFINITY, resource.RLIM_INFINITY),
                run_cmd=_ibv_runner(active={"mlx5_0"}, available=available),
                out=out_mc_bypass,
                err=err_mc_bypass,
            )
            assert rc_mc_bypass == 1
            assert "No ACTIVE RDMA HCA verified for Mooncake fabric" in err_mc_bypass.getvalue()

    # SGLang defaults to Mooncake, so an unrelated TCP UCX_NET_DEVICES='eth0' must not
    # reject a healthy fabric HCA when E2E_PD_REQUIRE_RDMA=1.
    out_sglang_ok, err_sglang_ok = io.StringIO(), io.StringIO()
    assert (
        preflight.run_preflight(
            {
                "E2E_ENGINE": "sglang",
                "E2E_VLLM_KV_BACKEND": "nixl",
                "E2E_TEST_DIRS": "e2e_test/router/test_pd_topologies.py",
                "E2E_PD_REQUIRE_RDMA": "1",
                "UCX_NET_DEVICES": "eth0",
            },
            "nvidia",
            sysfs_root=sysfs_p1_up,
            memlock_reader=lambda: (resource.RLIM_INFINITY, resource.RLIM_INFINITY),
            run_cmd=_ibv_runner(active={"mlx5_0"}),
            out=out_sglang_ok,
            err=err_sglang_ok,
        )
        == 0
    )
    assert err_sglang_ok.getvalue() == ""

    # nightly-pd.yml vLLM mooncake topology lane still runs TestPDMixedTransport (which
    # launches NIXL workers pinning port 1), so port 1 DOWN + port 2 ACTIVE must fail.
    for available in (True, False):
        out_nightly_mc, err_nightly_mc = io.StringIO(), io.StringIO()
        rc_nightly_mc = preflight.run_preflight(
            {
                "E2E_ENGINE": "vllm",
                "E2E_TEST_DIRS": "e2e_test/router/test_pd_topologies.py",
                "E2E_KV_BACKEND": "mooncake",
                "E2E_VLLM_KV_BACKEND": "mooncake",
                "E2E_VLLM_EXTRA_KV_BACKENDS": "mooncake",
                "E2E_PD_REQUIRE_RDMA": "1",
            },
            "nvidia",
            sysfs_root=sysfs_p2_up,
            memlock_reader=lambda: (resource.RLIM_INFINITY, resource.RLIM_INFINITY),
            run_cmd=_ibv_runner(
                active=set(),
                available=available,
                per_device_ports={"mlx5_0": {"1": "PORT_DOWN (1)", "2": "PORT_ACTIVE (4)"}},
            ),
            out=out_nightly_mc,
            err=err_nightly_mc,
        )
        assert rc_nightly_mc == 1
        assert "No ACTIVE RDMA HCA verified on port 1" in err_nightly_mc.getvalue()

        # Filtered nightly Mooncake run ('-k 1p3d') excludes both mixed-backend classes,
        # so it must validate Mooncake only and pass when port 2 is active.
        out_nightly_1p3d, err_nightly_1p3d = io.StringIO(), io.StringIO()
        rc_nightly_1p3d = preflight.run_preflight(
            {
                "E2E_ENGINE": "vllm",
                "E2E_TEST_DIRS": "e2e_test/router/test_pd_topologies.py",
                "E2E_TEST_FILTER": "-k 1p3d",
                "E2E_KV_BACKEND": "mooncake",
                "E2E_VLLM_KV_BACKEND": "mooncake",
                "E2E_VLLM_EXTRA_KV_BACKENDS": "mooncake",
                "E2E_PD_REQUIRE_RDMA": "1",
            },
            "nvidia",
            sysfs_root=sysfs_p2_up,
            memlock_reader=lambda: (resource.RLIM_INFINITY, resource.RLIM_INFINITY),
            run_cmd=_ibv_runner(
                active=set(),
                available=available,
                per_device_ports={"mlx5_0": {"1": "PORT_DOWN (1)", "2": "PORT_ACTIVE (4)"}},
            ),
            out=out_nightly_1p3d,
            err=err_nightly_1p3d,
        )
        assert rc_nightly_1p3d == 0
        assert err_nightly_1p3d.getvalue() == ""

        # Marker keyword '-k gpu', '-k=TestPDMixedTransport', and multi-target runs where
        # one target is whole-file test_pd_topologies.py and another is node-qualified
        # must all retain the mixed-transport NIXL port-1 check.
        for extra_case in (
            {"E2E_TEST_FILTER": "-k gpu"},
            {"E2E_TEST_FILTER": '-k "gpu and 2p2d"'},
            {"E2E_TEST_FILTER": "-k=TestPDMixedTransport"},
            {"E2E_TEST_FILTER": "-k TestPDMixedTransport"},
            {
                "E2E_TEST_DIRS": (
                    "e2e_test/router/test_pd_topologies.py "
                    "e2e_test/router/test_pd_responses.py::TestPDResponsesGrpc"
                )
            },
            {"E2E_TEST_DIRS": "'e2e_test/router/test_pd_topologies.py::TestPDMixedTransport'"},
            {"E2E_TEST_DIRS": '"./e2e_test/router/test_pd_topologies.py"'},
            {
                "E2E_TEST_DIRS": "e2e_test/",
                "E2E_GPU_TIER": "4",
                "E2E_TEST_FILTER": "-k TestPDMixedTransport",
            },
            {
                "E2E_TEST_DIRS": "e2e_test/router/.",
                "E2E_GPU_TIER": "4",
                "UCX_TLS": "all",
            },
            {
                "E2E_TEST_DIRS": "e2e_test/./router",
                "E2E_GPU_TIER": "4",
                "UCX_TLS": "all",
            },
            {
                "E2E_TEST_DIRS": "./",
                "E2E_GPU_TIER": "4",
                "E2E_TEST_FILTER": "-k TestPDMixedTransport",
            },
        ):
            out_case, err_case = io.StringIO(), io.StringIO()
            rc_case = preflight.run_preflight(
                {
                    "E2E_ENGINE": "vllm",
                    "E2E_TEST_DIRS": "e2e_test/router/test_pd_topologies.py",
                    "E2E_KV_BACKEND": "mooncake",
                    "E2E_VLLM_KV_BACKEND": "mooncake",
                    "E2E_VLLM_EXTRA_KV_BACKENDS": "mooncake",
                    "E2E_PD_REQUIRE_RDMA": "1",
                    **extra_case,
                },
                "nvidia",
                sysfs_root=sysfs_p2_up,
                memlock_reader=lambda: (resource.RLIM_INFINITY, resource.RLIM_INFINITY),
                run_cmd=_ibv_runner(
                    active=set(),
                    available=available,
                    per_device_ports={"mlx5_0": {"1": "PORT_DOWN (1)", "2": "PORT_ACTIVE (4)"}},
                ),
                out=out_case,
                err=err_case,
            )
            assert rc_case == 1, extra_case
            assert "No ACTIVE RDMA HCA verified on port 1" in err_case.getvalue()

        # '-k "not gpu"', tier-2 explicit topology file (hooks.py deselects gpu(4)),
        # and filtered Mooncake '-k 1p3d' with runner-level UCX_TLS=all all exclude
        # the mixed NIXL classes, so Mooncake passes when port 2 is active.
        for excluded_case in (
            {"E2E_TEST_FILTER": '-k "not gpu"'},
            {"E2E_GPU_TIER": "2"},
            {"E2E_TEST_FILTER": "-k 1p3d", "UCX_TLS": "all"},
        ):
            out_excl, err_excl = io.StringIO(), io.StringIO()
            rc_excl = preflight.run_preflight(
                {
                    "E2E_ENGINE": "vllm",
                    "E2E_TEST_DIRS": "e2e_test/router/test_pd_topologies.py",
                    "E2E_KV_BACKEND": "mooncake",
                    "E2E_VLLM_KV_BACKEND": "mooncake",
                    "E2E_VLLM_EXTRA_KV_BACKENDS": "mooncake",
                    "E2E_PD_REQUIRE_RDMA": "1",
                    **excluded_case,
                },
                "nvidia",
                sysfs_root=sysfs_p2_up,
                memlock_reader=lambda: (resource.RLIM_INFINITY, resource.RLIM_INFINITY),
                run_cmd=_ibv_runner(
                    active=set(),
                    available=available,
                    per_device_ports={"mlx5_0": {"1": "PORT_DOWN (1)", "2": "PORT_ACTIVE (4)"}},
                ),
                out=out_excl,
                err=err_excl,
            )
            assert rc_excl == 0, excluded_case
            assert err_excl.getvalue() == ""

    # AMD NIXL enables UCX IB by default even without E2E_PD_REQUIRE_RDMA, so in a mixed
    # lane with active MC_FORCE_HCA=mlx5_0 and down UCX_NET_DEVICES=mlx5_1:1, preflight
    # must fail in both ibv_devinfo and sysfs fallback paths.
    sysfs_amd_mixed = _make_ib_sysfs(
        tmp_path / "amd_mixed",
        {"mlx5_0": "rdma0", "mlx5_1": "rdma1"},
        port_states={"mlx5_0": {"1": "4: ACTIVE\n"}, "mlx5_1": {"1": "1: DOWN\n"}},
    )
    for available in (True, False):
        out_amd, err_amd = io.StringIO(), io.StringIO()
        rc_amd = preflight.run_preflight(
            {
                "E2E_ENGINE": "vllm",
                "E2E_TEST_DIRS": "e2e_test/router/test_pd_topologies.py",
                "E2E_VLLM_KV_BACKEND": "nixl",
                "E2E_VLLM_EXTRA_KV_BACKENDS": "mooncake",
                "MC_FORCE_HCA": "mlx5_0",
                "UCX_NET_DEVICES": "mlx5_1:1",
            },
            "amd",
            sysfs_root=sysfs_amd_mixed,
            memlock_reader=lambda: (resource.RLIM_INFINITY, resource.RLIM_INFINITY),
            run_cmd=_ibv_runner(active={"mlx5_0"}, available=available),
            out=out_amd,
            err=err_amd,
        )
        assert rc_amd == 1
        assert "No ACTIVE RDMA HCA verified for UCX_NET_DEVICES='mlx5_1:1'" in err_amd.getvalue()


def test_mixed_transport_topology_cases_match_test_pd_topologies_ast():
    tree = ast.parse((REPO_ROOT / "e2e_test/router/test_pd_topologies.py").read_text())
    discovered: list[tuple[str, str, str, set[str]]] = []
    for node in tree.body:
        if not isinstance(node, ast.ClassDef):
            continue
        has_both = any(
            isinstance(dec, ast.Name) and dec.id == "_NEEDS_BOTH_VLLM_TRANSPORTS"
            for dec in node.decorator_list
        )
        if not has_both:
            continue
        markers: set[str] = {"skipif"}
        param_id: str | None = None
        for dec in node.decorator_list:
            target = dec.func if isinstance(dec, ast.Call) else dec
            if (
                isinstance(target, ast.Attribute)
                and isinstance(target.value, ast.Attribute)
                and target.value.attr == "mark"
            ):
                markers.add(target.attr)
                if target.attr == "parametrize" and isinstance(dec, ast.Call):
                    for sub in ast.walk(dec):
                        if isinstance(sub, ast.keyword) and sub.arg == "id":
                            assert isinstance(sub.value, ast.Constant)
                            param_id = str(sub.value.value)
        methods = [
            item.name
            for item in node.body
            if isinstance(item, ast.FunctionDef) and item.name.startswith("test_")
        ]
        assert len(methods) == 1 and param_id is not None
        discovered.append((node.name, methods[0], param_id, markers))

    recorded = [
        (cls_name, func_name, param_id, set(keywords))
        for cls_name, func_name, param_id, keywords in preflight._MIXED_TRANSPORT_TOPOLOGY_CASES
    ]
    assert len(recorded) == len(discovered)
    for (cls_r, fn_r, pid_r, kw_r), (cls_d, fn_d, pid_d, markers_d) in zip(
        recorded, discovered, strict=True
    ):
        assert (cls_r, fn_r, pid_r) == (cls_d, fn_d, pid_d)
        assert markers_d <= kw_r


def test_preflight_dual_port_validates_worker_port_1_in_ibv_and_sysfs(tmp_path):
    # Port 1 DOWN + Port 2 ACTIVE must fail because workers pin UCX_NET_DEVICES to <HCA>:1.
    sysfs_p1_down = _make_ib_sysfs(
        tmp_path / "p1_down",
        {"mlx5_0": "rdma0"},
        port_states={"mlx5_0": {"1": "1: DOWN\n", "2": "4: ACTIVE\n"}},
    )
    out_ibv, err_ibv = io.StringIO(), io.StringIO()
    rc_ibv = preflight.run_preflight(
        {
            "E2E_TEST_DIRS": "e2e_test/router/test_pd_topologies.py",
            "E2E_PD_REQUIRE_RDMA": "1",
        },
        "nvidia",
        sysfs_root=sysfs_p1_down,
        memlock_reader=lambda: (resource.RLIM_INFINITY, resource.RLIM_INFINITY),
        run_cmd=_ibv_runner(
            active=set(),
            per_device_ports={"mlx5_0": {"1": "PORT_DOWN (1)", "2": "PORT_ACTIVE (4)"}},
        ),
        out=out_ibv,
        err=err_ibv,
    )
    assert rc_ibv == 1
    assert "No ACTIVE RDMA HCA verified on port 1" in err_ibv.getvalue()
    assert "port 1: PORT_DOWN (1); port 2: PORT_ACTIVE (4)" in out_ibv.getvalue()

    out_sysfs, err_sysfs = io.StringIO(), io.StringIO()
    rc_sysfs = preflight.run_preflight(
        {
            "E2E_TEST_DIRS": "e2e_test/router/test_pd_topologies.py",
            "E2E_PD_REQUIRE_RDMA": "1",
        },
        "nvidia",
        sysfs_root=sysfs_p1_down,
        memlock_reader=lambda: (resource.RLIM_INFINITY, resource.RLIM_INFINITY),
        run_cmd=_ibv_runner(active=set(), available=False),
        out=out_sysfs,
        err=err_sysfs,
    )
    assert rc_sysfs == 1
    assert "No ACTIVE RDMA HCA verified on port 1" in err_sysfs.getvalue()

    # Missing port 1 with only port 2 ACTIVE must also fail in sysfs fallback.
    sysfs_only_p2 = _make_ib_sysfs(
        tmp_path / "only_p2",
        {"mlx5_0": "rdma0"},
        port_states={"mlx5_0": {"2": "4: ACTIVE\n"}},
    )
    out_p2, err_p2 = io.StringIO(), io.StringIO()
    rc_p2 = preflight.run_preflight(
        {
            "E2E_TEST_DIRS": "e2e_test/router/test_pd_topologies.py",
            "E2E_PD_REQUIRE_RDMA": "1",
        },
        "nvidia",
        sysfs_root=sysfs_only_p2,
        memlock_reader=lambda: (resource.RLIM_INFINITY, resource.RLIM_INFINITY),
        run_cmd=_ibv_runner(active=set(), available=False),
        out=out_p2,
        err=err_p2,
    )
    assert rc_p2 == 1
    assert "No ACTIVE RDMA HCA verified on port 1" in err_p2.getvalue()

    # Port 1 ACTIVE + Port 2 DOWN must pass in both ibv and sysfs paths.
    sysfs_p1_up = _make_ib_sysfs(
        tmp_path / "p1_up",
        {"mlx5_0": "rdma0"},
        port_states={"mlx5_0": {"1": "4: ACTIVE\n", "2": "1: DOWN\n"}},
    )
    for available in (True, False):
        out_ok, err_ok = io.StringIO(), io.StringIO()
        rc_ok = preflight.run_preflight(
            {
                "E2E_TEST_DIRS": "e2e_test/router/test_pd_topologies.py",
                "E2E_PD_REQUIRE_RDMA": "1",
            },
            "nvidia",
            sysfs_root=sysfs_p1_up,
            memlock_reader=lambda: (resource.RLIM_INFINITY, resource.RLIM_INFINITY),
            run_cmd=_ibv_runner(
                active=set(),
                available=available,
                per_device_ports={"mlx5_0": {"1": "PORT_ACTIVE (4)", "2": "PORT_DOWN (1)"}},
            ),
            out=out_ok,
            err=err_ok,
        )
        assert rc_ok == 0
        assert "Pre-flight check passed (active RDMA HCAs: ['mlx5_0'])" in out_ok.getvalue()
        assert err_ok.getvalue() == ""


def test_preflight_rdma_required_fails_fast_when_only_vm_nic_is_active(tmp_path):
    sysfs = _make_ib_sysfs(tmp_path, {"mlx5_0": "rdma0", "mlx5_2": "eth0"})
    out, err = io.StringIO(), io.StringIO()
    rc = preflight.run_preflight(
        {
            "E2E_TEST_DIRS": "e2e_test/router/test_pd_topologies.py",
            "E2E_PD_REQUIRE_RDMA": "1",
        },
        "nvidia",
        sysfs_root=sysfs,
        memlock_reader=lambda: (resource.RLIM_INFINITY, resource.RLIM_INFINITY),
        run_cmd=_ibv_runner(active={"mlx5_2"}),
        out=out,
        err=err,
    )

    assert rc == 1
    assert "No ACTIVE RDMA HCA verified" in err.getvalue()


def test_preflight_rdma_required_fails_when_ibv_unavailable_and_no_sysfs_active(tmp_path):
    sysfs = _make_ib_sysfs(tmp_path, {"mlx5_0": "rdma0"})
    out, err = io.StringIO(), io.StringIO()
    rc = preflight.run_preflight(
        {
            "E2E_TEST_DIRS": "e2e_test/router/test_pd_topologies.py",
            "E2E_PD_REQUIRE_RDMA": "1",
        },
        "nvidia",
        sysfs_root=sysfs,
        memlock_reader=lambda: (resource.RLIM_INFINITY, resource.RLIM_INFINITY),
        run_cmd=_ibv_runner(active=set(), available=False),
        out=out,
        err=err,
    )

    assert rc == 1
    assert "No ACTIVE RDMA HCA verified" in err.getvalue()


def test_preflight_rdma_required_uses_sysfs_port_state_fallback(tmp_path):
    sysfs = _make_ib_sysfs(
        tmp_path,
        {"mlx5_0": "rdma0", "mlx5_2": "eth0"},
        port_states={"mlx5_0": "4: ACTIVE\n", "mlx5_2": "1: DOWN\n"},
    )
    out, err = io.StringIO(), io.StringIO()
    rc = preflight.run_preflight(
        {
            "E2E_TEST_DIRS": "e2e_test/router/test_pd_topologies.py",
            "E2E_PD_REQUIRE_RDMA": "1",
        },
        "nvidia",
        sysfs_root=sysfs,
        memlock_reader=lambda: (resource.RLIM_INFINITY, resource.RLIM_INFINITY),
        run_cmd=_ibv_runner(active=set(), available=False),
        out=out,
        err=err,
    )

    assert rc == 0
    assert "Pre-flight check passed (active RDMA HCAs: ['mlx5_0'])" in out.getvalue()
    assert err.getvalue() == ""


def test_preflight_rdma_required_passes_when_memlock_unlimited_and_fabric_active(tmp_path):
    sysfs = _make_ib_sysfs(tmp_path, {"mlx5_0": "rdma0", "mlx5_2": "eth0"})
    out, err = io.StringIO(), io.StringIO()
    rc = preflight.run_preflight(
        {
            "E2E_TEST_DIRS": "e2e_test/router/test_pd_topologies.py",
            "E2E_PD_REQUIRE_RDMA": "1",
        },
        "nvidia",
        sysfs_root=sysfs,
        memlock_reader=lambda: (resource.RLIM_INFINITY, resource.RLIM_INFINITY),
        run_cmd=_ibv_runner(active={"mlx5_0"}),
        out=out,
        err=err,
    )

    assert rc == 0
    assert "Pre-flight check passed (active RDMA HCAs: ['mlx5_0'])" in out.getvalue()
    assert err.getvalue() == ""


def test_preflight_moriio_xgmi_does_not_require_rdma(tmp_path):
    sysfs = _make_ib_sysfs(tmp_path, {})
    out, err = io.StringIO(), io.StringIO()
    rc = preflight.run_preflight(
        {
            "E2E_TEST_DIRS": "e2e_test/router/test_pd_topologies.py",
            "E2E_VLLM_KV_BACKEND": "moriio",
            "E2E_VLLM_MORIIO_BACKEND": "xgmi",
        },
        "amd",
        sysfs_root=sysfs,
        memlock_reader=lambda: (65536, 65536),
        run_cmd=_ibv_runner(active=set(), available=False),
        out=out,
        err=err,
    )

    assert rc == 0
    assert err.getvalue() == ""


def test_preflight_ibv_device_errors_and_timeouts_do_not_fall_back_to_sysfs(tmp_path, monkeypatch):
    sysfs = _make_ib_sysfs(
        tmp_path,
        {"mlx5_0": "rdma0"},
        port_states={"mlx5_0": {"1": "4: ACTIVE\n"}},
    )

    def forbid_sysfs(*_args, **_kwargs):
        raise AssertionError("ibv_devinfo -d error/timeout must not fall back to sysfs read")

    monkeypatch.setattr(preflight, "_read_sysfs_port_states", forbid_sysfs)

    # Nonzero exit (e.g. missing /dev/infiniband/uverbs* permission in a non-privileged pod)
    # must fail preflight and surface stderr rather than falsely passing via sysfs.
    def permission_error_on_dev(cmd, **_kwargs):
        if cmd == ["ibv_devinfo", "-l"]:
            return SimpleNamespace(returncode=0, stdout="0 HCAs found\n", stderr="")
        if cmd == ["ibv_devinfo", "-d", "mlx5_0"]:
            return SimpleNamespace(returncode=1, stdout="", stderr="Failed to open device")
        return SimpleNamespace(returncode=0, stdout="GPU0\tNV12\n", stderr="")

    out_err, err_err = io.StringIO(), io.StringIO()
    rc_err = preflight.run_preflight(
        {
            "E2E_TEST_DIRS": "e2e_test/router/test_pd_topologies.py",
            "E2E_PD_REQUIRE_RDMA": "1",
        },
        "nvidia",
        sysfs_root=sysfs,
        memlock_reader=lambda: (resource.RLIM_INFINITY, resource.RLIM_INFINITY),
        run_cmd=permission_error_on_dev,
        out=out_err,
        err=err_err,
    )
    assert rc_err == 1
    assert "mlx5_0: ibv_devinfo error (rc=1: Failed to open device)" in out_err.getvalue()
    assert "No ACTIVE RDMA HCA verified on port 1" in err_err.getvalue()

    # A timed-out ibv_devinfo -d call must NOT fall back to unbounded sysfs read_text().
    def timeout_on_dev(cmd, **_kwargs):
        if cmd == ["ibv_devinfo", "-l"]:
            return SimpleNamespace(returncode=0, stdout="1 HCA\n", stderr="")
        if cmd == ["ibv_devinfo", "-d", "mlx5_0"]:
            raise subprocess.TimeoutExpired(cmd, timeout=2)
        return SimpleNamespace(returncode=0, stdout="GPU0\tNV12\n", stderr="")

    out_to, err_to = io.StringIO(), io.StringIO()
    rc_to = preflight.run_preflight(
        {
            "E2E_TEST_DIRS": "e2e_test/router/test_pd_topologies.py",
            "E2E_PD_REQUIRE_RDMA": "1",
        },
        "nvidia",
        sysfs_root=sysfs,
        memlock_reader=lambda: (resource.RLIM_INFINITY, resource.RLIM_INFINITY),
        run_cmd=timeout_on_dev,
        out=out_to,
        err=err_to,
    )
    assert rc_to == 1
    assert "mlx5_0: ibv_devinfo timed out" in out_to.getvalue()

    # Verified PORT_DOWN from ibv_devinfo must NOT fall back to sysfs ACTIVE.
    out_down, err_down = io.StringIO(), io.StringIO()
    rc_down = preflight.run_preflight(
        {
            "E2E_TEST_DIRS": "e2e_test/router/test_pd_topologies.py",
            "E2E_PD_REQUIRE_RDMA": "1",
        },
        "nvidia",
        sysfs_root=sysfs,
        memlock_reader=lambda: (resource.RLIM_INFINITY, resource.RLIM_INFINITY),
        run_cmd=_ibv_runner(active=set()),
        out=out_down,
        err=err_down,
    )
    assert rc_down == 1
    assert "No ACTIVE RDMA HCA verified on port 1" in err_down.getvalue()

    # Initial `ibv_devinfo -l` timeout or nonzero exit (e.g. ENOSYS when ib_uverbs is
    # unavailable) must also fail without falling back to unbounded sysfs reads.
    def timeout_on_list(cmd, **_kwargs):
        if cmd == ["ibv_devinfo", "-l"]:
            raise subprocess.TimeoutExpired(cmd, timeout=2)
        return SimpleNamespace(returncode=0, stdout="GPU0\tNV12\n", stderr="")

    out_list_to, err_list_to = io.StringIO(), io.StringIO()
    rc_list_to = preflight.run_preflight(
        {
            "E2E_TEST_DIRS": "e2e_test/router/test_pd_topologies.py",
            "E2E_PD_REQUIRE_RDMA": "1",
        },
        "nvidia",
        sysfs_root=sysfs,
        memlock_reader=lambda: (resource.RLIM_INFINITY, resource.RLIM_INFINITY),
        run_cmd=timeout_on_list,
        out=out_list_to,
        err=err_list_to,
    )
    assert rc_list_to == 1
    assert "ibv_devinfo -l timed out" in out_list_to.getvalue()

    def error_on_list(cmd, **_kwargs):
        if cmd == ["ibv_devinfo", "-l"]:
            return SimpleNamespace(
                returncode=255,
                stdout="",
                stderr="Failed to get IB devices list: Function not implemented",
            )
        return SimpleNamespace(returncode=0, stdout="GPU0\tNV12\n", stderr="")

    out_list_err, err_list_err = io.StringIO(), io.StringIO()
    rc_list_err = preflight.run_preflight(
        {
            "E2E_TEST_DIRS": "e2e_test/router/test_pd_topologies.py",
            "E2E_PD_REQUIRE_RDMA": "1",
        },
        "nvidia",
        sysfs_root=sysfs,
        memlock_reader=lambda: (resource.RLIM_INFINITY, resource.RLIM_INFINITY),
        run_cmd=error_on_list,
        out=out_list_err,
        err=err_list_err,
    )
    assert rc_list_err == 1
    assert "ibv_devinfo -l error (rc=255: Failed to get IB devices list" in out_list_err.getvalue()


def test_preflight_ucx_tls_ignored_on_mooncake_tcp_and_enforced_on_default_e2e_dir(tmp_path):
    empty_sysfs = _make_ib_sysfs(tmp_path / "empty", {})

    # Pure Mooncake TCP lanes ignore inherited UCX_TLS=all (workers use MC_FORCE_TCP=1).
    for mooncake_env in (
        {
            "E2E_ENGINE": "sglang",
            "E2E_TEST_DIRS": "e2e_test/router/test_pd_topologies.py",
            "E2E_PD_SCOPE": "true",
            "UCX_TLS": "all",
        },
        {
            "E2E_ENGINE": "vllm",
            "E2E_TEST_DIRS": "e2e_test/router/test_pd_topologies.py",
            "E2E_TEST_FILTER": "-k 1p3d",
            "E2E_KV_BACKEND": "mooncake",
            "UCX_TLS": "all",
        },
    ):
        out_mc, err_mc = io.StringIO(), io.StringIO()
        rc_mc = preflight.run_preflight(
            mooncake_env,
            "nvidia",
            sysfs_root=empty_sysfs,
            memlock_reader=lambda: (65536, 65536),
            run_cmd=_ibv_runner(active=set(), available=False),
            out=out_mc,
            err=err_mc,
        )
        assert rc_mc == 0, mooncake_env
        assert err_mc.getvalue() == ""

    # Default parent directory 'e2e_test/' at tier 4 with vLLM + UCX_TLS=all is PD scope
    # and must fail fast when no InfiniBand devices exist.
    out_dir, err_dir = io.StringIO(), io.StringIO()
    rc_dir = preflight.run_preflight(
        {
            "E2E_TEST_DIRS": "e2e_test/",
            "E2E_GPU_TIER": "4",
            "E2E_ENGINE": "vllm",
            "UCX_TLS": "all",
        },
        "nvidia",
        sysfs_root=empty_sysfs,
        memlock_reader=lambda: (resource.RLIM_INFINITY, resource.RLIM_INFINITY),
        run_cmd=_ibv_runner(active=set(), available=False),
        out=out_dir,
        err=err_dir,
    )
    assert rc_dir == 1
    assert "No InfiniBand devices found" in err_dir.getvalue()


def test_main_swallows_unexpected_errors_only_on_non_rdma_lanes(monkeypatch):
    def boom(*_args, **_kwargs):
        raise RuntimeError("transient probe failure")

    monkeypatch.setattr(preflight, "run_preflight", boom)
    for var in (
        "E2E_PD_REQUIRE_RDMA",
        "MC_FORCE_HCA",
        "UCX_TLS",
        "E2E_KV_BACKEND",
        "E2E_VLLM_KV_BACKEND",
        "E2E_VLLM_EXTRA_KV_BACKENDS",
        "E2E_VLLM_MORIIO_BACKEND",
    ):
        monkeypatch.delenv(var, raising=False)
    assert preflight.main(["--gpu-vendor", "nvidia"]) == 0

    monkeypatch.setenv("E2E_PD_REQUIRE_RDMA", "1")
    assert preflight.main(["--gpu-vendor", "nvidia"]) == 1


def test_amd_runner_pool_and_legacy_overrides():
    def jobs(workflow):
        path = REPO_ROOT / ".github/workflows" / f"{workflow}.yml"
        return yaml.safe_load(path.read_text())["jobs"]

    def check(expr, tier):
        legacy = {f"SMG_RUNNER_AMD_GPU_{tier}": "previous"}
        ctx = {"matrix": {"vendor": "amd"}, "vars": {}}
        assert _eval_gha_expr(expr, ctx) == "mi300x"
        ctx["vars"].update(legacy)
        assert _eval_gha_expr(expr, ctx) == "previous"
        ctx["vars"]["SMG_RUNNER_AMD_GPU"] = "pool"
        assert _eval_gha_expr(expr, ctx) == "pool"

    pr = jobs("pr-test-rust")
    check(pr["e2e-1gpu-chat-amd"]["with"]["runner"], 1)
    check(pr["benchmarks-amd"]["runs-on"], 4)
    benchmarks = jobs("nightly-benchmark-amd")
    for job in ("single-vllm", "single-sglang", "multi-vllm", "multi-sglang"):
        check(benchmarks[job]["runs-on"], 4)
    steps = jobs("nightly-bfcl")["setup"]["steps"]
    check(next(s["env"]["AMD_RUNNER"] for s in steps if "AMD_RUNNER" in s.get("env", {})), 8)
    pd = jobs("nightly-pd")["pd-topologies"]["with"]["runner"]
    check(pd, 8)
    ctx = {"matrix": {"vendor": "nvidia"}, "vars": {"SMG_RUNNER_AMD_GPU": "pool"}}
    assert _eval_gha_expr(pd, ctx) == "4-gpu-h100"


@pytest.mark.parametrize("count,exclusive", [(1, False), (2, False), (1, True)])
def test_resource_container_options_remain_owned_by_the_executor(count, exclusive):
    workflow = yaml.safe_load((REPO_ROOT / ".github/workflows/e2e-gpu-job.yml").read_text())
    result = _eval_gha_expr(
        workflow["jobs"]["run"]["container"],
        {
            "inputs": {
                "resources": json.dumps({"gpus_per_node": count, "exclusive": exclusive}),
                "container_image": "",
                "container_options": "--ipc=host",
            },
            "vars": {"SMG_CI_GPU_CONTAINER_IMAGE": "rocm:1"},
        },
    )
    expected = {"image": "rocm:1"}
    if exclusive:
        expected["options"] = "--ipc=host --ulimit memlock=-1:-1"
    else:
        expected["env"] = {"AMD_CI_NODES": "1", "AMD_CI_GPU_COUNT": str(count)}
    assert result == expected


def test_workflows_configure_unlimited_memlock_and_preflight():
    e2e_gpu = yaml.safe_load((REPO_ROOT / ".github/workflows/e2e-gpu-job.yml").read_text())
    job = e2e_gpu["jobs"]["run"]
    container_expr = job["container"]

    steps_by_name = {step.get("name"): step for step in job["steps"]}
    step_names = [step.get("name") for step in job["steps"]]
    assert "GPU & RDMA pre-flight diagnostics" in steps_by_name
    preflight_step = steps_by_name["GPU & RDMA pre-flight diagnostics"]
    assert preflight_step["timeout-minutes"] == 2
    assert preflight_step["env"]["E2E_TEST_FILTER"] == "${{ inputs.test_filter }}"
    assert preflight_step["env"]["E2E_PD_SCOPE"] == "${{ inputs.pd_scope }}"
    assert step_names.index("GPU & RDMA pre-flight diagnostics") < step_names.index("Run E2E tests")
    assert step_names.index("Validate Mooncake PD startup contract") < step_names.index(
        "GPU & RDMA pre-flight diagnostics"
    )

    # Evaluate the literal GitHub Actions expression from e2e-gpu-job.yml.
    assert (
        _eval_gha_expr(
            container_expr,
            {
                "inputs": {"container_image": "", "container_options": ""},
                "vars": {"SMG_CI_GPU_CONTAINER_IMAGE": ""},
            },
        )
        == ""
    )
    assert _eval_gha_expr(
        container_expr,
        {
            "inputs": {"container_image": "", "container_options": ""},
            "vars": {"SMG_CI_GPU_CONTAINER_IMAGE": "ghcr.io/smg/gpu:1"},
        },
    ) == {
        "image": "ghcr.io/smg/gpu:1",
        "options": "--ulimit memlock=-1:-1",
    }
    assert _eval_gha_expr(
        container_expr,
        {
            "inputs": {"container_image": "rocm:1", "container_options": "--ipc=host"},
            "vars": {"SMG_CI_GPU_CONTAINER_IMAGE": ""},
        },
    ) == {
        "image": "rocm:1",
        "options": "--ipc=host --ulimit memlock=-1:-1",
    }
    assert _eval_gha_expr(
        container_expr,
        {
            "inputs": {
                "container_image": "rocm:1",
                "container_options": "--ulimit memlock=-1:-1 --ipc=host",
            },
            "vars": {"SMG_CI_GPU_CONTAINER_IMAGE": ""},
        },
    ) == {
        "image": "rocm:1",
        "options": "--ulimit memlock=-1:-1 --ipc=host",
    }
    assert _eval_gha_expr(
        container_expr,
        {
            "inputs": {
                "container_image": "rocm:1",
                "container_options": "--env CACHE_DIR=/cache/memlock",
            },
            "vars": {"SMG_CI_GPU_CONTAINER_IMAGE": ""},
        },
    ) == {
        "image": "rocm:1",
        "options": "--env CACHE_DIR=/cache/memlock --ulimit memlock=-1:-1",
    }

    pr_test = yaml.safe_load((REPO_ROOT / ".github/workflows/pr-test-rust.yml").read_text())
    for job_name in ("benchmarks", "go-bindings-e2e", "go-bindings-benchmark"):
        pr_expr = pr_test["jobs"][job_name]["container"]
        assert _eval_gha_expr(pr_expr, {"vars": {"SMG_CI_GPU_CONTAINER_IMAGE": ""}}) == ""
        assert _eval_gha_expr(
            pr_expr, {"vars": {"SMG_CI_GPU_CONTAINER_IMAGE": "ghcr.io/smg/gpu:1"}}
        ) == {
            "image": "ghcr.io/smg/gpu:1",
            "options": "--ulimit memlock=-1:-1",
        }
    assert (
        "--ulimit memlock=-1:-1"
        in pr_test["jobs"]["e2e-1gpu-chat-amd"]["with"]["container_options"]
    )
    assert pr_test["jobs"]["e2e-2gpu-pd"]["with"]["pd_scope"] == "true"
    assert pr_test["jobs"]["e2e-4gpu-gateway"]["with"]["pd_scope"] == "false"

    nightly_pd = yaml.safe_load((REPO_ROOT / ".github/workflows/nightly-pd.yml").read_text())
    assert (
        "--ulimit memlock=-1:-1" in nightly_pd["jobs"]["pd-topologies"]["with"]["container_options"]
    )
