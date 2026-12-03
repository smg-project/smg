"""AMD resource admission, scheduling, and container contracts."""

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
        ({"gpus_per_node": 0}, False),
        ({"gpus_per_node": 65}, False),
        ({"gpus_per_node": "1"}, False),
        ({}, False),
        ([], False),
        ({"nodes": 2, "gpus_per_node": 1}, False),
        ({"gpus_per_node": 1, "extra": 1}, False),
    ],
)
def test_resource_validation(resource_spec, ok, tmp_path):
    root = Path(__file__).resolve().parents[2]
    job = yaml.safe_load((root / ".github/workflows/e2e-gpu-job.yml").read_text())["jobs"][
        "validate-resources"
    ]
    guard = next(s for s in job["steps"] if s.get("name") == "Validate AMD resources")
    code = guard["run"].split("\n", 1)[1].rsplit("PY", 1)[0]
    result = subprocess.run(
        [sys.executable, "-O", "-c", code],
        env={
            **os.environ,
            "RESOURCE_SPEC": json.dumps(resource_spec),
            "RESOURCE_VENDOR": "amd",
            "EXECUTION_TIMEOUT": "60",
            "GITHUB_OUTPUT": str(tmp_path / "outputs"),
        },
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert (result.returncode == 0) == ok, result.stderr
    if ok and not resource_spec.get("exclusive", False):
        assert (tmp_path / "outputs").read_text() == "job-timeout=420\n"
    else:
        assert not (tmp_path / "outputs").exists()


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


@pytest.mark.parametrize(
    "enabled,resources,result,cancelled,expected",
    [
        (True, "", "skipped", False, True),
        (True, '{"gpus_per_node":1}', "success", False, True),
        (True, '{"gpus_per_node":0}', "failure", False, False),
        (True, '{"gpus_per_node":1}', "skipped", False, False),
        (True, "", "failure", False, False),
        (True, "", "skipped", True, False),
        (False, "", "skipped", False, False),
    ],
)
def test_gpu_job_waits_for_resource_validation(enabled, resources, result, cancelled, expected):
    root = Path(__file__).resolve().parents[2]
    jobs = yaml.safe_load((root / ".github/workflows/e2e-gpu-job.yml").read_text())["jobs"]
    validation = jobs["validate-resources"]
    assert validation["runs-on"] == "ubuntu-latest"
    assert validation["if"] == "${{ inputs.enabled && inputs.resources != '' }}"
    assert jobs["run"]["needs"] == "validate-resources"
    # Exercise the workflow condition, including a skipped optional prerequisite.
    expression = jobs["run"]["if"][3:-2]
    for name, value in {
        "!cancelled()": not cancelled,
        "inputs.enabled": enabled,
        "inputs.resources": resources,
        "needs.validate-resources.result": result,
    }.items():
        expression = expression.replace(name, repr(value))
    expression = expression.replace("&&", " and ").replace("||", " or ")
    assert eval(expression, {"__builtins__": {}}) is expected


def test_shared_container_preserves_image_fallback_without_legacy_options():
    root = Path(__file__).resolve().parents[2]
    job = yaml.safe_load((root / ".github/workflows/e2e-gpu-job.yml").read_text())["jobs"]["run"]
    shared, legacy = job["container"].split(" || (inputs.container_image != ''", 1)
    assert "toJSON(inputs.container_image || vars.SMG_CI_GPU_CONTAINER_IMAGE)" in shared
    assert '"options"' not in shared
    assert "toJSON(inputs.container_options)" in legacy
    assert "|| vars.SMG_CI_GPU_CONTAINER_IMAGE" in legacy


@pytest.mark.parametrize(
    "resources,expected",
    [("", 60), ('{"gpus_per_node":1}', 420), ('{"gpus_per_node":1,"exclusive":true}', 60)],
)
def test_only_shared_jobs_add_admission_time(resources, expected):
    root = Path(__file__).resolve().parents[2]
    jobs = yaml.safe_load((root / ".github/workflows/e2e-gpu-job.yml").read_text())["jobs"]
    expression = jobs["run"]["timeout-minutes"][3:-2]
    replacements = {
        "!fromJSON(inputs.resources).exclusive": not json.loads(resources or "{}").get(
            "exclusive", False
        ),
        "fromJSON(needs.validate-resources.outputs.job-timeout)": 420
        if resources and expected == 420
        else None,
        "inputs.resources": resources,
        "inputs.timeout": 60,
    }
    for key, value in replacements.items():
        expression = expression.replace(key, repr(value))
    assert (
        eval(expression.replace("&&", " and ").replace("||", " or "), {"__builtins__": {}})
        == expected
    )
    assert (
        jobs["validate-resources"]["outputs"]["job-timeout"]
        == "${{ steps.resources.outputs.job-timeout }}"
    )
    assert jobs["validate-resources"]["steps"][0]["id"] == "resources"
    step = next(s for s in jobs["run"]["steps"] if s.get("name") == "Run E2E tests")
    assert step["timeout-minutes"] == "${{ inputs.test_timeout }}"
