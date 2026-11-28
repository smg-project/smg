"""Input/import controls only; these tests do not qualify HIP or native ABI."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
STOCK_DIGEST = "749f6f3f944f12af49966ac523c1f8573e4b229594b541954bd5f879b4496b1f"


def test_stock_digest_tracks_all_four_amd_stock_callers():
    workflow = yaml.safe_load((ROOT / ".github/workflows/pr-test-rust.yml").read_text())
    for job in (
        "e2e-1gpu-chat-amd",
        "e2e-1gpu-completions-vllm-amd",
        "e2e-1gpu-embeddings-vllm-amd",
        "e2e-1gpu-gateway-vllm-amd",
    ):
        image = workflow["jobs"][job]["with"]["container_image"]
        _, separator, digest = image.rpartition("@sha256:")
        assert separator and digest == STOCK_DIGEST, job


def guard_code():
    workflow = yaml.safe_load((ROOT / ".github/workflows/e2e-gpu-job.yml").read_text())
    step = next(
        item
        for item in workflow["jobs"]["run"]["steps"]
        if item["name"] == "Validate AMD Mooncake image input"
    )
    assert step["if"] == "inputs.gpu_vendor == 'amd' && inputs.engine == 'vllm'"
    return step["run"].split("python3 - <<'PY'\n", 1)[1].rsplit("\nPY", 1)[0]


def run_guard(inputs):
    return subprocess.run(
        [sys.executable, "-c", guard_code()],
        env={**os.environ, "PROFILE_INPUTS": json.dumps(inputs)},
        capture_output=True,
        text=True,
        timeout=10,
    )


@pytest.mark.parametrize("image", ["", "registry/image:tag", "registry/image@sha256:bad"])
def test_mooncake_rejects_unpinned_carriers(image):
    result = run_guard({"vllm_kv_backend": "mooncake", "container_image": image})
    assert result.returncode != 0
    assert "pinned by sha256" in result.stderr


def test_stock_digest_remains_denied_without_claiming_the_package_is_absent():
    result = run_guard(
        {"vllm_kv_backend": "mooncake", "container_image": "registry/image@sha256:" + STOCK_DIGEST}
    )
    assert result.returncode != 0
    assert "not qualified for Mooncake" in result.stderr
    assert "has no Mooncake" not in result.stderr


def test_digest_syntax_is_only_an_input_check():
    result = run_guard(
        {"vllm_kv_backend": "mooncake", "container_image": "registry/image@sha256:" + "a" * 64}
    )
    assert result.returncode == 0, result.stderr


def test_existing_nixl_subset_does_not_require_a_mooncake_carrier():
    result = run_guard({"vllm_kv_backend": "nixl", "container_image": ""})
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize(
    "selection", [{"kv_backend": "mooncake"}, {"vllm_extra_kv_backends": "nixl, Mooncake "}]
)
def test_every_explicit_mooncake_selection_requires_the_image_guard(selection):
    result = run_guard(selection)
    assert result.returncode != 0
    assert "pinned by sha256" in result.stderr


@pytest.mark.parametrize(
    "selection",
    [
        {"E2E_VLLM_KV_BACKEND": "mooncake"},
        {"E2E_KV_BACKEND": "mooncake"},
        {"E2E_VLLM_EXTRA_KV_BACKENDS": "nixl, Mooncake "},
    ],
)
@pytest.mark.parametrize("provider_available", [False, True])
def test_requested_transport_import_is_enforced(tmp_path, selection, provider_available):
    # Deliberately tiny providers prove the import boundary only. No engine,
    # driver or HIP method executes, and no binary/provider qualification follows.
    (tmp_path / "torch.py").write_text("")
    provider = tmp_path / "mooncake"
    provider.mkdir()
    (provider / "__init__.py").write_text("")
    (provider / "engine.py").write_text(
        "TransferEngine = object\n"
        if provider_available
        else "raise ImportError('deliberate missing transport provider')\n"
    )
    setup = (ROOT / "scripts/ci_setup_vllm_rocm_image.sh").read_text()
    code = setup.split("python3 - <<'PY_CANARY'\n", 1)[1].split("\nPY_CANARY", 1)[0]
    env = {k: v for k, v in os.environ.items() if not k.startswith("E2E_")}
    env.update(selection)
    env["PYTHONPATH"] = str(tmp_path)
    result = subprocess.run(
        [sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=10
    )
    if provider_available:
        assert result.returncode == 0, result.stderr
        assert "mooncake import canary OK" in result.stdout
    else:
        assert result.returncode != 0
        assert "deliberate missing transport provider" in result.stderr
