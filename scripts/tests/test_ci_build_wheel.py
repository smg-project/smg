"""Contract tests for the `build-wheel` job in CI.

- `scripts/ci_build_wheel.sh` builds the Python wheel with the `ci` profile.
- `pr-test-rust.yml` starts `build-wheel` without waiting on another job and
  uploads the wheel as the `smg-wheel` artifact.
"""

from __future__ import annotations

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
WORKFLOW = ROOT / ".github" / "workflows" / "pr-test-rust.yml"
BUILD_WHEEL_SCRIPT = ROOT / "scripts" / "ci_build_wheel.sh"


def _as_list(needs: str | list[str] | None) -> list[str]:
    """Normalize a GitHub Actions `needs` field into a list of job names."""
    if needs is None:
        return []
    return [needs] if isinstance(needs, str) else list(needs)


def test_ci_build_wheel_script_builds_the_python_wheel_with_the_ci_profile() -> None:
    """`scripts/ci_build_wheel.sh` builds the Python wheel with the `ci` profile."""
    script = BUILD_WHEEL_SCRIPT.read_text()
    assert "maturin build --profile ci" in script


def test_build_wheel_needs_no_job_and_uploads_the_wheel() -> None:
    """`build-wheel` waits on no job and uploads the wheel as `smg-wheel`."""
    build_wheel = yaml.safe_load(WORKFLOW.read_text())["jobs"]["build-wheel"]

    assert _as_list(build_wheel.get("needs")) == []

    wheel_uploads = [
        step.get("with", {}).get("name")
        for step in build_wheel["steps"]
        if str(step.get("uses", "")).startswith("actions/upload-artifact")
    ]
    assert "smg-wheel" in wheel_uploads


def test_build_wheel_runs_openapi_gen_with_the_ci_profile() -> None:
    """`build-wheel` runs `openapi-gen` with `--profile ci` to keep rust-cache single-profile."""
    build_wheel = yaml.safe_load(WORKFLOW.read_text())["jobs"]["build-wheel"]
    step = next(s for s in build_wheel["steps"] if s.get("name") == "Generate Python client types")
    assert "cargo run --profile ci -p openapi-gen" in step["run"]
