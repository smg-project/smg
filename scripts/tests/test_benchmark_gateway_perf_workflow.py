"""Contracts for `.github/workflows/benchmark-gateway-perf.yml`."""

from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path

import yaml

WORKFLOW = Path(__file__).resolve().parents[2] / ".github/workflows/benchmark-gateway-perf.yml"


def test_driver_gets_fresh_copies_of_both_gateways(tmp_path: Path) -> None:
    steps = yaml.safe_load(WORKFLOW.read_text())["jobs"]["gateway-perf"]["steps"]
    measure = next(step["run"] for step in steps if step.get("id") == "measure")
    bed = tmp_path / "gateway-perf"
    for side in ("base", "pr"):
        built = tmp_path / side
        built.write_text(side)
        built.chmod(0o755)
        (bed / side).mkdir(parents=True)
        (bed / side / "smg").hardlink_to(built)  # One file until the step copies it.
    driver = bed / "gateway-perf"
    driver.write_text(
        "#!/bin/sh\n"
        "while [ $# -gt 0 ]; do\n"
        '  case $1 in --base | --head) [ -x "$2" ] && ! [ "$2" -ef "$(cat "$2")" ] && echo "$1 $(cat "$2")" ;; esac\n'
        "  shift\n"
        "done > copies\n"
    )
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

    assert (tmp_path / "copies").read_text() == "--base base\n--head pr\n"
