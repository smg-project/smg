"""Contracts for `.github/workflows/benchmark-gateway-perf.yml`."""

from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path

import yaml

WORKFLOW = Path(__file__).resolve().parents[2] / ".github/workflows/benchmark-gateway-perf.yml"
SIDES = ("base", "pr")


def test_driver_gets_fresh_copies_of_both_gateways(tmp_path: Path) -> None:
    steps = yaml.safe_load(WORKFLOW.read_text())["jobs"]["gateway-perf"]["steps"]
    measure = next(step["run"] for step in steps if step.get("id") == "measure")
    bed = tmp_path / "gateway-perf"
    built = {}
    for side in SIDES:
        gateway = bed / side / "smg"
        gateway.parent.mkdir(parents=True)
        gateway.write_text(side)
        gateway.chmod(0o755)
        built[side] = gateway.open()  # Held open, so that no copy can get its inode number.
    driver = bed / "gateway-perf"
    driver.write_text('#!/bin/sh\nls -i "$RUNNER_TEMP"/gateway-perf/*/smg > seen\n')
    driver.chmod(0o755)

    subprocess.run(
        ["bash", "-e", "-c", re.sub(r"\$\{\{.*?\}\}", "", measure)],
        cwd=tmp_path,
        env={
            "PATH": os.defpath,
            "RUNNER_TEMP": str(tmp_path),
            "GITHUB_OUTPUT": str(tmp_path / "output"),
            "GITHUB_STEP_SUMMARY": str(tmp_path / "summary"),
        },
        check=True,
    )

    seen = dict(reversed(line.split()) for line in (tmp_path / "seen").read_text().splitlines())
    for side in SIDES:
        gateway = bed / side / "smg"
        assert int(seen[str(gateway)]) != os.fstat(built[side].fileno()).st_ino
        assert gateway.read_text() == side
        assert os.access(gateway, os.X_OK)
        built[side].close()
