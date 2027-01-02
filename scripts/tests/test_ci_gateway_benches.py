"""The PR workflow shares a build only when two selected gates use the same features."""

import json
import re
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
WORKFLOWS = ROOT / ".github/workflows"
WORKFLOW = yaml.safe_load((WORKFLOWS / "benchmark-gateway-pr.yml").read_text())
SELECT = ROOT / "scripts/ci_gateway_benches.py"


def select(repo, base):
    result = subprocess.check_output([sys.executable, SELECT, base], cwd=repo, text=True)
    return json.loads(result.removeprefix("plan="))


def test_pr_trigger_covers_every_gate_and_missing_verdict_builds_all():
    groups = select(ROOT, "")
    include = WORKFLOW["jobs"]["benchmarks"]["strategy"]["matrix"]["include"]
    assert json.loads(re.search(r"'(\[.*\])'", include).group(1)) == groups
    trigger = WORKFLOW[True]["pull_request"]["paths"]
    for group in groups:
        for gate in group["gates"]:
            workflow = yaml.safe_load((WORKFLOWS / f"benchmark-{gate}.yml").read_text())
            assert "pull_request" not in workflow[True]
            patterns = workflow[True]["push"]["paths"]
            # Git pathspec exclusions apply last, so an include after one would differ.
            assert patterns == sorted(patterns, key=lambda p: p.startswith("!"))
            assert all(p in trigger for p in patterns if not p.startswith("!"))


@pytest.mark.parametrize(
    "path,default,test_util",
    [
        ("crates/worker/src/identity/key.rs", ["manual-policy", "request-processing"], []),
        ("crates/worker_core/src/worker.rs", ["manual-policy", "request-processing"], []),
        ("crates/worker_core/src/tests/load.rs", [], []),
        ("crates/protocols/src/lib.rs", ["request-processing"], ["stream-state-machines"]),
        (
            "model_gateway/src/routers/grpc/mod.rs",
            [],
            ["policy-selection", "stream-state-machines"],
        ),
        ("crates/protocols/src/tests/request.rs", [], []),
        ("crates/worker/src/identity/basic_test.rs", [], []),
        ("model_gateway/src/routers/grpc/tokenizer_cache/mod.rs", [], []),
    ],
)
def test_selected_gates(tmp_path, path, default, test_util):
    def git(*args):
        subprocess.run(["git", *args], cwd=tmp_path, check=True)

    git("init", "-q")
    (tmp_path / ".github").symlink_to(ROOT / ".github")
    git("config", "user.name", "test")
    git("config", "user.email", "test@example.org")
    git("commit", "--allow-empty", "-qm", "base")
    file = tmp_path / path
    file.parent.mkdir(parents=True)
    file.touch()
    git("add", path)
    git("commit", "-qm", "head")
    selected = {row["features"]: row["gates"] for row in select(tmp_path, "HEAD^")}
    assert selected.get("default", []) == default
    assert selected.get("test-util", []) == test_util
