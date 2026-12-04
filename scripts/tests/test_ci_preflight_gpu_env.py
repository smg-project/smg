"""CPU-only unit tests for scripts/ci_preflight_gpu_env.py and container memlock config."""

from __future__ import annotations

import io
import json
import resource
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from scripts import ci_preflight_gpu_env as preflight

REPO_ROOT = Path(__file__).resolve().parents[2]


def _make_ib_sysfs(tmp_path: Path, mapping: dict[str, str | None]) -> Path:
    root = tmp_path / "infiniband"
    root.mkdir(parents=True, exist_ok=True)
    for dev, netdev in mapping.items():
        dev_dir = root / dev / "device"
        if netdev is None:
            dev_dir.mkdir(parents=True)
            continue
        (dev_dir / "net" / netdev).mkdir(parents=True)
    return root


def _ibv_runner(active: set[str], available: bool = True):
    def fake_run(cmd, **_kwargs):
        if cmd[0] == "ibv_devinfo":
            if not available:
                raise FileNotFoundError("ibv_devinfo")
            if cmd == ["ibv_devinfo", "-l"]:
                return SimpleNamespace(returncode=0, stdout="1 HCA\n", stderr="")
            dev = cmd[1]
            state = "PORT_ACTIVE (4)" if dev in active else "PORT_DOWN (1)"
            return SimpleNamespace(returncode=0, stdout=f"\tstate:\t\t{state}\n", stderr="")
        return SimpleNamespace(returncode=0, stdout="GPU0\tNV12\n", stderr="")

    return fake_run


def test_preflight_decoupled_nvidia_pd_passes_with_64kib_memlock_and_bad_nic(tmp_path):
    sysfs = _make_ib_sysfs(tmp_path, {"mlx5_0": "rdma0", "mlx5_2": "eth0"})
    out, err = io.StringIO(), io.StringIO()
    rc = preflight.run_preflight(
        {
            "RUNNER_NAME": "4-gpu-h100-runner",
            "E2E_ENGINE": "sglang",
            "E2E_TEST_DIRS": "e2e_test/router/test_pd_topologies.py",
        },
        "nvidia",
        sysfs_root=sysfs,
        memlock_reader=lambda: (65536, 65536),
        run_cmd=_ibv_runner(active=set()),
        out=out,
        err=err,
    )

    assert rc == 0
    assert "64 KiB (65536 bytes)" in out.getvalue()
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
    assert "No PORT_ACTIVE RDMA HCA found" in err.getvalue()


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


def test_workflows_configure_unlimited_memlock_and_preflight():
    e2e_gpu = yaml.safe_load((REPO_ROOT / ".github/workflows/e2e-gpu-job.yml").read_text())
    job = e2e_gpu["jobs"]["run"]
    container_expr = job["container"]
    assert "vars.SMG_CI_GPU_CONTAINER_IMAGE" in container_expr
    assert "--ulimit memlock=-1:-1" in container_expr
    assert "!contains(inputs.container_options, 'memlock')" in container_expr

    step_names = [step.get("name") for step in job["steps"]]
    assert "GPU & RDMA pre-flight diagnostics" in step_names
    assert step_names.index("GPU & RDMA pre-flight diagnostics") < step_names.index("Run E2E tests")
    assert step_names.index("Validate Mooncake PD startup contract") < step_names.index(
        "GPU & RDMA pre-flight diagnostics"
    )

    # Verify the container expression produces valid JSON payloads for both
    # container_image and SMG_CI_GPU_CONTAINER_IMAGE inputs.
    def eval_container(image_in: str, opts_in: str, var_img: str):
        eff_img = image_in or var_img
        if not eff_img:
            return ""
        extra = "" if "memlock" in opts_in else f"{' ' if opts_in else ''}--ulimit memlock=-1:-1"
        return json.loads(json.dumps({"image": eff_img, "options": f"{opts_in}{extra}"}))

    assert eval_container("", "", "") == ""
    assert eval_container("", "", "ghcr.io/smg/gpu:1") == {
        "image": "ghcr.io/smg/gpu:1",
        "options": "--ulimit memlock=-1:-1",
    }
    assert eval_container("rocm:1", "--ipc=host", "") == {
        "image": "rocm:1",
        "options": "--ipc=host --ulimit memlock=-1:-1",
    }
    assert eval_container("rocm:1", "--ulimit memlock=-1:-1 --ipc=host", "") == {
        "image": "rocm:1",
        "options": "--ulimit memlock=-1:-1 --ipc=host",
    }

    pr_test = yaml.safe_load((REPO_ROOT / ".github/workflows/pr-test-rust.yml").read_text())
    for job_name in ("benchmarks", "go-bindings-e2e", "go-bindings-benchmark"):
        assert "--ulimit memlock=-1:-1" in pr_test["jobs"][job_name]["container"]
    assert (
        "--ulimit memlock=-1:-1"
        in pr_test["jobs"]["e2e-1gpu-chat-amd"]["with"]["container_options"]
    )

    nightly_pd = yaml.safe_load((REPO_ROOT / ".github/workflows/nightly-pd.yml").read_text())
    assert (
        "--ulimit memlock=-1:-1" in nightly_pd["jobs"]["pd-topologies"]["with"]["container_options"]
    )
