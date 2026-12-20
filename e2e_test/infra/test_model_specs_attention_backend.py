"""Unit tests verifying SGLang model specs do not hardcode FA3 attention."""

from __future__ import annotations

import subprocess

import pytest
from infra.constants import ENV_GPU_VENDOR, ConnectionMode
from infra.model_specs import MODEL_SPECS, get_model_spec
from infra.no_startup_profile import no_startup_profile  # noqa: F401
from infra.worker import Worker

_SCOUT = "meta-llama/Llama-4-Scout-17B-16E-Instruct"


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


def _forbid_subprocess(monkeypatch) -> None:
    monkeypatch.setenv(ENV_GPU_VENDOR, "nvidia")

    def fake_run(cmd, **kwargs):
        raise AssertionError(f"unexpected subprocess call: {cmd}")

    monkeypatch.setattr(subprocess, "run", fake_run)


def test_llama4_scout_spec_omits_attention_backend_without_probing_gpus(monkeypatch):
    _forbid_subprocess(monkeypatch)

    static_args = list(MODEL_SPECS[_SCOUT]["sglang_args"])
    resolved_spec = get_model_spec(_SCOUT)
    resolved_args = resolved_spec["sglang_args"]

    assert not _has_attention_backend(static_args)
    assert resolved_args == static_args
    assert "sglang_sm80_sm90_args" not in resolved_spec


@pytest.mark.parametrize("mode", [ConnectionMode.GRPC, ConnectionMode.HTTP])
def test_llama4_scout_sglang_worker_cmd_omits_attention_backend(monkeypatch, mode):
    _forbid_subprocess(monkeypatch)
    expected_args = list(MODEL_SPECS[_SCOUT]["sglang_args"])

    cmd = Worker(
        model_id=_SCOUT,
        engine="sglang",
        port=50111,
        gpu_ids=[0, 1, 2, 3],
        mode=mode,
    )._build_cmd()

    assert not _has_attention_backend(cmd)
    for arg in expected_args:
        assert arg in cmd


def test_llama4_scout_sglang_worker_still_forwards_explicit_attention_override(monkeypatch):
    _forbid_subprocess(monkeypatch)

    cmd = Worker(
        model_id=_SCOUT,
        engine="sglang",
        port=50111,
        gpu_ids=[0, 1, 2, 3],
        mode=ConnectionMode.GRPC,
        extra_engine_args=["--attention-backend=flashinfer"],
    )._build_cmd()

    assert "--attention-backend=flashinfer" in cmd
    assert not _has_fa3(cmd)


def test_no_model_spec_forces_fa3_in_sglang_args(monkeypatch):
    _forbid_subprocess(monkeypatch)

    for model_id in MODEL_SPECS:
        assert not _has_fa3(MODEL_SPECS[model_id].get("sglang_args", [])), model_id
        assert not _has_fa3(get_model_spec(model_id).get("sglang_args", [])), model_id
