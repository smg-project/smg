"""The shared-runner device guard must survive Python optimization."""

import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

import pytest
import yaml


def test_shared_admission_remains_opt_in_on_a_separate_runner():
    root = Path(__file__).resolve().parents[2]
    reusable = yaml.safe_load((root / ".github/workflows/e2e-gpu-job.yml").read_text())
    # PyYAML's YAML 1.1 loader represents the unquoted workflow `on` key as True.
    trigger = reusable.get("on", reusable.get(True))
    assert trigger["workflow_call"]["inputs"]["gpu_lease"]["default"] is False
    workflow = yaml.safe_load((root / ".github/workflows/pr-test-rust.yml").read_text())
    callers = [
        job["with"] for job in workflow["jobs"].values() if "gpu_lease" in job.get("with", {})
    ]
    assert callers
    env = reusable["jobs"]["run"]["env"]
    for variable, field in [("AMD_CI_NODES", "nodes"), ("AMD_CI_GPU_COUNT", "gpus_per_node")]:
        assert (
            env[variable]
            == "${{ inputs.gpu_lease && fromJSON(inputs.resources)." + field + " || '' }}"
        )
    for inputs in callers:
        tier = inputs["gpu_tier"]
        assert json.loads(inputs["resources"]) == {"nodes": 1, "gpus_per_node": int(tier)}
        assert inputs["gpu_lease"] == "${{ vars.SMG_AMD_SHARED_GPUS == 'true' }}"
        assert inputs["runner"] == (
            "${{ vars.SMG_AMD_SHARED_GPUS == 'true' && "
            f"(vars.SMG_RUNNER_AMD_SHARED_GPU_{tier} || '{tier}-gpu-mi300x-shared') || "
            f"vars.SMG_RUNNER_AMD_GPU_{tier} || '{tier}-gpu-mi300x' " + "}}"
        )


@pytest.mark.parametrize("optimized", [False, True])
@pytest.mark.parametrize("actual", [0, 1, 2])
def test_shared_device_count_guard(optimized, actual):
    workflow = Path(__file__).resolve().parents[2] / ".github/workflows/e2e-gpu-job.yml"
    steps = yaml.safe_load(workflow.read_text(encoding="utf-8"))["jobs"]["run"]["steps"]
    guard = next(s for s in steps if s.get("name") == "Verify shared GPU admission")
    assert guard["if"] == "inputs.gpu_lease"
    command = next(line for line in guard["run"].splitlines() if line.startswith("python3 -c "))
    code = shlex.split(command)[2]
    # Run the actual workflow snippet, substituting only device enumeration.
    wrapped = (
        "from unittest.mock import patch\n"
        f"with patch('pathlib.Path.glob', return_value={['device'] * actual!r}):\n"
        f"    exec({code!r})\n"
    )
    result = subprocess.run(
        [sys.executable, *(["-O"] if optimized else []), "-c", wrapped],
        env={**os.environ, "AMD_CI_GPU_COUNT": "1"},
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert result.returncode == (0 if actual == 1 else 1), result.stderr
    if actual != 1:
        assert "shared GPU device count mismatch" in result.stderr
