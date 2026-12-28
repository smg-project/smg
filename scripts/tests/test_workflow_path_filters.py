"""Every entry of a workflow's path filter names a path on the tree.

A `paths` or `paths-ignore` entry that names a moved file or directory matches
nothing: the workflow it starts (a benchmark gate, a fixture job) stops running
on the changes it was written for, and the entry reads as coverage. The root of
an entry is its leading path components up to the first glob component; a root
that does not exist on the tree is a stale entry.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
WORKFLOWS = sorted(
    path
    for suffix in ("yml", "yaml")
    for path in (ROOT / ".github" / "workflows").glob(f"*.{suffix}")
)
GLOB = re.compile(r"[*?\[]")


def filter_root(entry: str) -> str:
    """The leading path components of a filter entry with no glob in them;
    the whole entry when it holds none. A negation (`!`) is an entry too. An
    entry whose first component is a glob (`**/*.md`) has an empty root and
    the tree check skips it."""
    components = []
    for component in entry.lstrip("!").split("/"):
        if GLOB.search(component):
            break
        components.append(component)
    return "/".join(components)


def filter_entries(workflow: Path):
    """Every `(event, key, entry)` of the workflow's `paths` and `paths-ignore`."""
    document = yaml.safe_load(workflow.read_text())
    # PyYAML reads the bare key `on` as the boolean true.
    triggers = document.get("on", document.get(True)) or {}
    if not isinstance(triggers, dict):
        return
    for event, spec in triggers.items():
        if not isinstance(spec, dict):
            continue
        for key in ("paths", "paths-ignore"):
            for entry in spec.get(key) or []:
                yield event, key, entry


@pytest.mark.parametrize(
    "entry,root",
    [
        ("Cargo.toml", "Cargo.toml"),
        ("model_gateway/src/**", "model_gateway/src"),
        ("!crates/**/tests/**", "crates"),
        ("model_gateway/tests/bellwether_*.rs", "model_gateway/tests"),
        ("**/*.md", ""),
    ],
)
def test_the_root_of_an_entry_is_its_glob_free_prefix(entry, root):
    assert filter_root(entry) == root


@pytest.mark.parametrize("workflow", WORKFLOWS, ids=lambda path: path.name)
def test_every_path_filter_entry_has_a_root_on_the_tree(workflow):
    stale = [
        f"{event}.{key}: {entry}"
        for event, key, entry in filter_entries(workflow)
        if filter_root(entry) and not (ROOT / filter_root(entry)).exists()
    ]
    assert not stale, f"{workflow.name} starts on paths that do not exist: {stale}"


def test_discovery_runs_when_the_command_line_changes():
    workflow = ROOT / ".github" / "workflows" / "e2e-discovery.yml"
    assert ("pull_request", "paths", "model_gateway/src/cli/mod.rs") in filter_entries(workflow)


def test_discovery_runs_when_the_workflow_crate_changes():
    workflow = ROOT / ".github" / "workflows" / "e2e-discovery.yml"
    assert ("pull_request", "paths", "crates/workflow/**") in filter_entries(workflow)


def test_discovery_runs_when_the_worker_workflow_steps_change():
    workflow = ROOT / ".github" / "workflows" / "e2e-discovery.yml"
    assert ("pull_request", "paths", "crates/worker/src/workflow/**") in filter_entries(workflow)


def test_discovery_runs_when_the_worker_workflow_root_changes():
    workflow = ROOT / ".github" / "workflows" / "e2e-discovery.yml"
    assert ("pull_request", "paths", "crates/worker/src/workflow.rs") in filter_entries(workflow)


@pytest.mark.parametrize(
    "changed_path",
    [
        "e2e_test/discovery/file/test_file_discovery.py",
        "e2e_test/discovery/kind/test_k8s_discovery.py",
    ],
)
def test_discovery_e2e_tests_skip_pr_test_gpu_lanes(tmp_path, monkeypatch, changed_path):
    """Changes under e2e_test/discovery/** are covered by e2e-discovery.yml and must not
    fall through to the catch-all e2e_test/** FULL tier in pr-test-rust.yml."""
    workflow = ROOT / ".github" / "workflows" / "pr-test-rust.yml"
    doc = yaml.safe_load(workflow.read_text())
    lanes_step = next(s for s in doc["jobs"]["detect-changes"]["steps"] if s.get("id") == "lanes")
    outputs_file = tmp_path / "lanes-outputs"
    for key, value in {
        "PULL_REQUEST": "true",
        "FORCE_FULL": "false",
        "CHANGED_FILES": json.dumps([changed_path]),
        "DOCS": "false",
        "NON_DOCS": "true",
        "TESTS": "true",
        "CARD_TIER_FROM": "",
        "COMMENT_ONLY": "false",
        "GITHUB_OUTPUT": str(outputs_file),
    }.items():
        monkeypatch.setenv(key, value)
    lanes_script = lanes_step["run"].split("python3 - <<'EOF'\n", 1)[1].rsplit("\nEOF", 1)[0]
    exec(compile(lanes_script, str(workflow), "exec"), {})
    decisions = dict(line.split("=", 1) for line in outputs_file.read_text().splitlines())
    skip_keys = {k: v for k, v in decisions.items() if k.startswith("skip-")}
    assert skip_keys and all(v == "true" for v in skip_keys.values()), skip_keys


def test_e2e_discovery_does_not_share_build_wheel_rust_cache():
    """e2e-discovery.yml builds the dev profile without vendored OpenSSL and must not
    share setup-rust's default rust-cache key with build-wheel's ci-profile build."""
    workflow = ROOT / ".github" / "workflows" / "e2e-discovery.yml"
    doc = yaml.safe_load(workflow.read_text())
    setup_rust = next(
        step for step in doc["jobs"]["build"]["steps"] if step.get("name") == "Setup Rust"
    )
    assert setup_rust.get("with", {}).get("cache") == "false"


def test_setup_qemu_action_disables_binfmt_image_cache():
    """Every workflow using docker/setup-qemu-action must set cache-image: false so
    per-PR refs do not accumulate duplicate ~31 MB tonistiigi/binfmt entries in the
    10 GB repo Actions cache."""
    workflows_dir = ROOT / ".github" / "workflows"
    found = 0
    for path in sorted(workflows_dir.glob("*.yml")):
        doc = yaml.safe_load(path.read_text())
        for job_name, job in (doc.get("jobs") or {}).items():
            for step in job.get("steps") or []:
                uses = str(step.get("uses", ""))
                if uses.startswith("docker/setup-qemu-action@"):
                    found += 1
                    cache_image = (step.get("with") or {}).get("cache-image")
                    assert cache_image is False or str(cache_image).lower() == "false", (
                        f"{path.name} job {job_name!r} uses {uses} without cache-image: false"
                    )
    assert found >= 4, f"expected at least 4 setup-qemu-action usages, found {found}"
