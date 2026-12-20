"""Unit tests for GPU-architecture gating of SGLang attention backend args."""

from __future__ import annotations

import subprocess

import pytest
from infra import process_utils
from infra.constants import ENV_GPU_VENDOR, ConnectionMode
from infra.model_specs import MODEL_SPECS, get_model_spec
from infra.no_startup_profile import no_startup_profile  # noqa: F401
from infra.worker import Worker

_SCOUT = "meta-llama/Llama-4-Scout-17B-16E-Instruct"
_SCOUT_BASE_SGLANG_ARGS = [
    "--context-length=196608",
    "--cuda-graph-max-bs-decode=256",
    "--max-running-requests=300",
    "--mem-fraction-static=0.85",
    "--enable-multimodal",
]


def _has_fa3(args: list[str]) -> bool:
    if "--attention-backend=fa3" in args:
        return True
    return any(
        args[i] == "--attention-backend" and i + 1 < len(args) and args[i + 1] == "fa3"
        for i in range(len(args))
    )


def _has_attention_backend(args: list[str]) -> bool:
    return any(
        arg == "--attention-backend" or arg.startswith("--attention-backend=") for arg in args
    )


def _mock_nvidia_smi(monkeypatch, stdout: str | Exception) -> list[list[str]]:
    calls: list[list[str]] = []

    def fake_run(cmd, **kwargs):
        calls.append(list(cmd))
        if isinstance(stdout, Exception):
            raise stdout
        return subprocess.CompletedProcess(cmd, 0, stdout=stdout, stderr="")

    monkeypatch.setattr(process_utils.subprocess, "run", fake_run)
    return calls


@pytest.fixture(autouse=True)
def _clean_gpu_vendor_env(monkeypatch):
    monkeypatch.setenv(ENV_GPU_VENDOR, "nvidia")


def test_llama4_scout_static_spec_does_not_hardcode_fa3():
    assert not _has_fa3(MODEL_SPECS[_SCOUT].get("sglang_args", []))


@pytest.mark.parametrize(
    "smi_output",
    [
        pytest.param("10.0\n10.0\n10.0\n10.0\n", id="sm100-b200"),
        pytest.param("10.3\n10.3\n10.3\n10.3\n", id="sm103-gb300"),
        pytest.param("12.0\n", id="sm120-blackwell"),
    ],
)
def test_llama4_scout_omits_fa3_on_sm100_plus(monkeypatch, smi_output):
    _mock_nvidia_smi(monkeypatch, smi_output)

    spec = get_model_spec(_SCOUT)
    sglang_args = spec["sglang_args"]

    assert not _has_attention_backend(sglang_args)
    assert sglang_args == _SCOUT_BASE_SGLANG_ARGS
    assert "sglang_sm80_sm90_args" not in spec


@pytest.mark.parametrize(
    "smi_output",
    [
        pytest.param("8.0\n8.0\n8.0\n8.0\n", id="sm80-a100"),
        pytest.param("8.6\n", id="sm86-a10"),
        pytest.param("8.9\n", id="sm89-l40s"),
        pytest.param("9.0\n9.0\n9.0\n9.0\n", id="sm90-h100"),
    ],
)
def test_llama4_scout_keeps_fa3_on_sm80_to_sm90(monkeypatch, smi_output):
    _mock_nvidia_smi(monkeypatch, smi_output)

    spec = get_model_spec(_SCOUT)
    sglang_args = spec["sglang_args"]

    assert "--attention-backend=fa3" in sglang_args
    for arg in _SCOUT_BASE_SGLANG_ARGS:
        assert arg in sglang_args
    assert "sglang_sm80_sm90_args" not in spec


@pytest.mark.parametrize(
    "smi_result",
    [
        pytest.param("7.0\n", id="sm70-volta"),
        pytest.param("7.5\n", id="sm75-turing"),
        pytest.param("9.0\n10.3\n", id="mixed-sm90-sm103"),
        pytest.param("9.0\n[N/A]\n", id="partial-unreadable"),
        pytest.param("", id="empty-output"),
        pytest.param(FileNotFoundError("nvidia-smi"), id="no-nvidia-smi"),
        pytest.param(subprocess.CalledProcessError(1, ["nvidia-smi"]), id="smi-error"),
        pytest.param(subprocess.TimeoutExpired(["nvidia-smi"], 15), id="smi-timeout"),
    ],
)
def test_llama4_scout_omits_fa3_when_gpu_unsupported_or_unreadable(monkeypatch, smi_result):
    _mock_nvidia_smi(monkeypatch, smi_result)

    sglang_args = get_model_spec(_SCOUT)["sglang_args"]

    assert not _has_attention_backend(sglang_args)
    assert sglang_args == _SCOUT_BASE_SGLANG_ARGS


def test_llama4_scout_omits_fa3_on_amd_without_calling_nvidia_smi(monkeypatch):
    monkeypatch.setenv(ENV_GPU_VENDOR, "amd")
    calls = _mock_nvidia_smi(monkeypatch, "9.0\n")

    sglang_args = get_model_spec(_SCOUT)["sglang_args"]

    assert not _has_attention_backend(sglang_args)
    assert calls == []


def test_get_model_spec_does_not_mutate_model_specs_across_calls(monkeypatch):
    _mock_nvidia_smi(monkeypatch, "9.0\n9.0\n9.0\n9.0\n")
    sm90_args = get_model_spec(_SCOUT)["sglang_args"]
    assert "--attention-backend=fa3" in sm90_args

    _mock_nvidia_smi(monkeypatch, "10.3\n10.3\n10.3\n10.3\n")
    sm103_args = get_model_spec(_SCOUT)["sglang_args"]
    assert not _has_attention_backend(sm103_args)
    assert not _has_fa3(MODEL_SPECS[_SCOUT]["sglang_args"])


@pytest.mark.parametrize("mode", [ConnectionMode.GRPC, ConnectionMode.HTTP])
def test_llama4_scout_sglang_worker_cmd_gates_fa3_by_compute_capability(monkeypatch, mode):
    worker = Worker(
        model_id=_SCOUT,
        engine="sglang",
        port=50111,
        gpu_ids=[0, 1, 2, 3],
        mode=mode,
    )

    _mock_nvidia_smi(monkeypatch, "10.3\n10.3\n10.3\n10.3\n")
    sm103_cmd = worker._build_cmd()
    assert not _has_attention_backend(sm103_cmd)
    for arg in _SCOUT_BASE_SGLANG_ARGS:
        assert arg in sm103_cmd

    _mock_nvidia_smi(monkeypatch, "9.0\n9.0\n9.0\n9.0\n")
    sm90_cmd = worker._build_cmd()
    assert "--attention-backend=fa3" in sm90_cmd
    for arg in _SCOUT_BASE_SGLANG_ARGS:
        assert arg in sm90_cmd


def test_no_model_spec_forces_fa3_in_sglang_args_on_sm100_plus(monkeypatch):
    _mock_nvidia_smi(monkeypatch, "10.3\n10.3\n10.3\n10.3\n")

    for model_id in MODEL_SPECS:
        assert not _has_fa3(MODEL_SPECS[model_id].get("sglang_args", [])), model_id
        assert not _has_fa3(get_model_spec(model_id).get("sglang_args", [])), model_id


def test_models_without_sm_gated_args_do_not_invoke_nvidia_smi(monkeypatch):
    calls = _mock_nvidia_smi(monkeypatch, "10.3\n")

    get_model_spec("meta-llama/Llama-3.1-8B-Instruct")
    get_model_spec("Qwen/Qwen3.5-9B")

    assert calls == []


def test_nvidia_gpu_compute_capabilities_parses_and_rejects_malformed(monkeypatch):
    calls = _mock_nvidia_smi(monkeypatch, "10.3\n10.3\n")
    assert process_utils.nvidia_gpu_compute_capabilities() == [(10, 3), (10, 3)]
    assert calls == [["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"]]

    for bad in ("", "[N/A]\n", "9.0\n[N/A]\n", "-1.0\n", "9.0.1\n"):
        _mock_nvidia_smi(monkeypatch, bad)
        assert process_utils.nvidia_gpu_compute_capabilities() is None
