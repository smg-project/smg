"""Pick gateway PR benchmarks using the path filters of their main-branch runs."""

import json
import subprocess
import sys
from pathlib import Path

import yaml

GROUPS = {
    "default": ["manual-policy", "request-processing"],
    "test-util": ["policy-selection", "stream-state-machines"],
}
SHARED = [
    ".github/workflows/benchmark-gateway-pr.yml",
    ".github/workflows/_gateway-benches.yml",
    ".github/actions/build-gateway-benches/action.yml",
    "scripts/ci_gateway_benches.py",
]


def paths(gate):
    """These filters list includes first and exclusions last, like git's glob pathspecs."""
    workflow = Path(f".github/workflows/benchmark-{gate}.yml")
    return yaml.safe_load(workflow.read_text())[True]["push"]["paths"]


def changed(base, patterns):
    """Consider both names of a rename. An unavailable base selects every gate."""
    if not base:
        return True
    specs = [":(glob,exclude)" + p[1:] if p.startswith("!") else ":(glob)" + p for p in patterns]
    diff = ["git", "diff", "--quiet", "--no-renames", base, "HEAD", "--", *specs]
    return subprocess.run(diff).returncode != 0


def plan(base):
    """Build once per feature set and measure each pair of binaries on its own runner."""
    groups = []
    for features, gates in GROUPS.items():
        selected = [gate for gate in gates if changed(base, SHARED + paths(gate))]
        if selected:
            groups.append({"features": features, "gates": selected})
    return groups


if __name__ == "__main__":
    print("plan=" + json.dumps(plan(sys.argv[1])))
