"""CPU-only unit tests for single-node PD transport and RDMA decoupling."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest
from infra import worker as worker_module
from infra.constants import ENV_GPU_VENDOR, ENV_PD_REQUIRE_RDMA, ConnectionMode, WorkerType
from infra.no_startup_profile import no_startup_profile  # noqa: F401
from infra.worker import DEFAULT_NVIDIA_UCX_TLS, Worker, _ucx_tls_allows_ib

REPO_ROOT = Path(__file__).resolve().parents[2]
_PREFLIGHT_SPEC = importlib.util.spec_from_file_location(
    "ci_preflight_gpu_env", REPO_ROOT / "scripts/ci_preflight_gpu_env.py"
)
assert _PREFLIGHT_SPEC and _PREFLIGHT_SPEC.loader
_PREFLIGHT_MOD = importlib.util.module_from_spec(_PREFLIGHT_SPEC)
_PREFLIGHT_SPEC.loader.exec_module(_PREFLIGHT_MOD)


@pytest.fixture
def clean_transport_env(monkeypatch):
    """Clear transport and RDMA overrides before each test case."""
    for var in (
        ENV_GPU_VENDOR,
        ENV_PD_REQUIRE_RDMA,
        "UCX_TLS",
        "UCX_NET_DEVICES",
        "UCX_CUDA_IPC_CACHE",
        "MC_FORCE_TCP",
        "MC_FORCE_HCA",
        "MC_INTRANODE_NVLINK",
    ):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr(worker_module, "get_gpu_vendor", lambda: "nvidia")
    monkeypatch.setattr(worker_module, "_require_rust_servicer_hook", lambda: None)
    monkeypatch.setattr(
        worker_module, "detect_rdma_fabric_devices", lambda: ["mlx5_0:1", "mlx5_1:1"]
    )
    monkeypatch.setattr(
        worker_module, "detect_rdma_fabric_device_names", lambda: ["mlx5_0", "mlx5_1"]
    )


def _pd_worker(
    engine: str,
    role: WorkerType = WorkerType.PREFILL,
    kv_backend: str = "nixl",
    extra_env: dict[str, str] | None = None,
) -> Worker:
    return Worker(
        model_id="meta-llama/Llama-3.1-8B-Instruct",
        engine=engine,
        port=30001,
        gpu_ids=[0],
        mode=ConnectionMode.GRPC,
        worker_type=role,
        bootstrap_port=30002 if role == WorkerType.PREFILL else None,
        kv_backend=kv_backend,
        extra_env=extra_env,
    )


@pytest.mark.parametrize(
    ("tls", "expected"),
    [
        (None, True),
        ("", True),
        ("all", True),
        ("rc,cuda_ipc,cuda_copy,sm,self", True),
        ("rc_verbs,ud_verbs,sm,self", True),
        (DEFAULT_NVIDIA_UCX_TLS, False),
        ("^ib", False),
        ("^all", False),
        ("^rc,ud,dc", False),
        ("^rc_v,rc_x,ud_v,ud_x,dc_x", False),
        ("^rc_x,ud_x,dc_x", True),
        ("^rc_verbs", True),
    ],
)
def test_ucx_tls_allows_ib(tls, expected):
    assert _ucx_tls_allows_ib(tls) is expected
    assert _PREFLIGHT_MOD._ucx_tls_allows_ib(tls) is expected


@pytest.mark.parametrize("engine", ["sglang", "vllm"])
@pytest.mark.parametrize("role", [WorkerType.PREFILL, WorkerType.DECODE])
def test_nvidia_nixl_pd_uses_intranode_ucx_without_ib_devices(clean_transport_env, engine, role):
    env = _pd_worker(engine, role, kv_backend="nixl")._build_env()

    assert env["UCX_TLS"] == DEFAULT_NVIDIA_UCX_TLS
    assert env["UCX_CUDA_IPC_CACHE"] == "n"
    assert "UCX_NET_DEVICES" not in env


@pytest.mark.parametrize("override", [{"UCX_TLS": "all"}, {ENV_PD_REQUIRE_RDMA: "1"}])
def test_nvidia_nixl_pd_respects_explicit_rdma_opt_in(clean_transport_env, monkeypatch, override):
    for key, val in override.items():
        monkeypatch.setenv(key, val)

    env = _pd_worker("sglang", WorkerType.PREFILL, kv_backend="nixl")._build_env()

    assert "UCX_TLS" not in env or env["UCX_TLS"] == "all"
    assert env["UCX_NET_DEVICES"] == "mlx5_0:1,mlx5_1:1"


def test_nvidia_nixl_pd_respects_extra_env_rdma_override(clean_transport_env):
    env = _pd_worker(
        "vllm",
        WorkerType.DECODE,
        kv_backend="nixl",
        extra_env={"UCX_TLS": "rc,cuda_ipc,cuda_copy,sm,self"},
    )._build_env()

    assert env["UCX_TLS"] == "rc,cuda_ipc,cuda_copy,sm,self"
    assert env["UCX_NET_DEVICES"] == "mlx5_0:1,mlx5_1:1"


def test_amd_nixl_pd_keeps_rocm_ucx_behavior(clean_transport_env, monkeypatch):
    monkeypatch.setattr(worker_module, "get_gpu_vendor", lambda: "amd")

    env = _pd_worker("vllm", WorkerType.PREFILL, kv_backend="nixl")._build_env()

    assert "UCX_TLS" not in env
    assert env["UCX_NET_DEVICES"] == "mlx5_0:1,mlx5_1:1"


@pytest.mark.parametrize("engine", ["sglang", "vllm"])
@pytest.mark.parametrize("role", [WorkerType.PREFILL, WorkerType.DECODE])
def test_nvidia_mooncake_pd_forces_tcp(clean_transport_env, engine, role):
    env = _pd_worker(engine, role, kv_backend="mooncake")._build_env()

    assert env["MC_FORCE_TCP"] == "1"


@pytest.mark.parametrize(
    "override",
    [{ENV_PD_REQUIRE_RDMA: "1"}, {"MC_FORCE_HCA": "mlx5_0"}],
)
def test_nvidia_mooncake_pd_skips_tcp_when_rdma_requested(
    clean_transport_env, monkeypatch, override
):
    for key, val in override.items():
        monkeypatch.setenv(key, val)

    env = _pd_worker("sglang", WorkerType.PREFILL, kv_backend="mooncake")._build_env()

    assert "MC_FORCE_TCP" not in env


def test_amd_mooncake_pd_does_not_force_tcp(clean_transport_env, monkeypatch):
    monkeypatch.setattr(worker_module, "get_gpu_vendor", lambda: "amd")

    env = _pd_worker("vllm", WorkerType.PREFILL, kv_backend="mooncake")._build_env()

    assert "MC_FORCE_TCP" not in env


def test_tokenspeed_keeps_intranode_nvlink_and_no_force_tcp(clean_transport_env):
    env = _pd_worker("tokenspeed", WorkerType.PREFILL, kv_backend="mooncake")._build_env()

    assert env["MC_INTRANODE_NVLINK"] == "1"
    assert "MC_FORCE_TCP" not in env


def test_vllm_mooncake_rdma_filters_device_name_to_fabric_hcas(clean_transport_env, monkeypatch):
    default_cmd = _pd_worker("vllm", WorkerType.PREFILL, kv_backend="mooncake")._build_cmd()
    default_idx = default_cmd.index("--kv-transfer-config")
    assert json.loads(default_cmd[default_idx + 1]) == {
        "kv_connector": "MooncakeConnector",
        "kv_role": "kv_producer",
    }

    monkeypatch.setenv(ENV_PD_REQUIRE_RDMA, "1")
    cmd = _pd_worker("vllm", WorkerType.PREFILL, kv_backend="mooncake")._build_cmd()
    idx = cmd.index("--kv-transfer-config")
    config = json.loads(cmd[idx + 1])

    assert config == {
        "kv_connector": "MooncakeConnector",
        "kv_role": "kv_producer",
        "kv_connector_extra_config": {"device_name": "mlx5_0,mlx5_1"},
    }


def test_start_workers_skips_ib_device_probe_for_mooncake_tcp(clean_transport_env, monkeypatch):
    probed: list[bool] = []
    monkeypatch.setattr(worker_module, "get_gpu_offset", lambda: 0)
    monkeypatch.setattr(worker_module, "get_model_spec", lambda _: {"tp": 1})
    monkeypatch.setattr(worker_module, "get_engine_port", lambda: 25000)
    monkeypatch.setattr(worker_module, "detect_ib_device", lambda: probed.append(True) or "mlx5_0")
    monkeypatch.setattr(worker_module.Worker, "start", lambda *args, **kwargs: None)
    monkeypatch.setattr(worker_module.Worker, "wait_ready", lambda *args, **kwargs: None)

    workers = worker_module.start_workers(
        "m", engine="sglang", worker_type=WorkerType.PREFILL, kv_backend="mooncake"
    )
    assert probed == []
    assert workers[0].ib_device is None

    monkeypatch.setenv(ENV_PD_REQUIRE_RDMA, "1")
    workers = worker_module.start_workers(
        "m", engine="sglang", worker_type=WorkerType.PREFILL, kv_backend="mooncake"
    )
    assert probed == [True]
    assert workers[0].ib_device == "mlx5_0"
