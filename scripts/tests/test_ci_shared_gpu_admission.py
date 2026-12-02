"""The shared-runner device guard must survive Python optimization."""

import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

import pytest
import yaml


def test_resources_select_shared_runner_without_a_second_switch():
    root = Path(__file__).resolve().parents[2]
    reusable = yaml.safe_load((root / ".github/workflows/e2e-gpu-job.yml").read_text())
    trigger = reusable.get("on", reusable.get(True))
    inputs = trigger["workflow_call"]["inputs"]
    assert "gpu_lease" not in inputs
    assert inputs["resources"]["default"] == ""
    job = reusable["jobs"]["run"]
    predicate = "inputs.resources != '' && !fromJSON(inputs.resources).exclusive"
    assert predicate in job["runs-on"] and predicate in job["container"]
    assert "|| inputs.runner" in job["runs-on"]
    workflow = yaml.safe_load((root / ".github/workflows/pr-test-rust.yml").read_text())
    callers = [j["with"] for j in workflow["jobs"].values() if "resources" in j.get("with", {})]
    assert callers
    for caller in callers:
        assert json.loads(caller["resources"]) == {
            "nodes": 1,
            "gpus_per_node": int(caller["gpu_tier"]),
        }
        assert "gpu_lease" not in caller


@pytest.mark.parametrize(
    "resource_spec,ok",
    [
        ({"gpus_per_node": 1}, True),
        ({"nodes": 1, "gpus_per_node": 2, "exclusive": True}, True),
        ({"gpus_per_node": 1, "exclusive": False}, True),
        ({"gpus_per_node": 1, "exclusive": "false"}, False),
        ({"gpus_per_node": True}, False),
        ({"nodes": 2, "gpus_per_node": 1}, False),
        ({"gpus_per_node": 1, "extra": 1}, False),
    ],
)
def test_resource_validation(resource_spec, ok):
    root = Path(__file__).resolve().parents[2]
    job = yaml.safe_load((root / ".github/workflows/e2e-gpu-job.yml").read_text())["jobs"]["run"]
    guard = next(s for s in job["steps"] if s.get("name") == "Validate AMD resources")
    code = guard["run"].split("\n", 1)[1].rsplit("PY", 1)[0]
    result = subprocess.run(
        [sys.executable, "-O", "-c", code],
        env={**os.environ, "RESOURCE_SPEC": json.dumps(resource_spec), "RESOURCE_VENDOR": "amd"},
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert (result.returncode == 0) == ok, result.stderr


@pytest.mark.parametrize("optimized", [False, True])
@pytest.mark.parametrize("actual", [0, 1, 2])
def test_shared_device_count_guard(optimized, actual):
    workflow = Path(__file__).resolve().parents[2] / ".github/workflows/e2e-gpu-job.yml"
    steps = yaml.safe_load(workflow.read_text(encoding="utf-8"))["jobs"]["run"]["steps"]
    guard = next(s for s in steps if s.get("name") == "Verify shared GPU admission")
    assert guard["if"] == "(inputs.resources != '' && !fromJSON(inputs.resources).exclusive)"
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
