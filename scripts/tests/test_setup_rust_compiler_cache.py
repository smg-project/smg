"""`setup-rust` puts kache in front of rustc on a runner that mounts the shared CI cache.

The Rust cache restores the dependency units and leaves the workspace's own crates out, so every
job compiles those again. On `k8s-runner-cpu` the directory `/mnt/ci-cache` outlives the pod (see
scripts/k8s-runner-resources/README.md, "Shared CI cache on the CPU set"); there kache keeps what
those crates compiled to, and a later job with the same sources takes it from the directory.
"""

import os
import re
import subprocess
import tomllib
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
ACTION = ROOT / ".github" / "actions" / "setup-rust" / "action.yml"


def steps():
    return yaml.safe_load(ACTION.read_text())["runs"]["steps"]


def config_step():
    return next(step for step in steps() if step.get("id") == "compiler-cache")


def kache_step():
    return next(
        step
        for step in steps()
        if str(step.get("uses", "")).startswith("kunobi-ninja/kache-action")
    )


def run_config_step(tmp_path, ci_cache):
    """Run the config step as the runner would, with `ci_cache` standing in for /mnt/ci-cache."""
    runner_temp = tmp_path / "runner-temp"
    runner_temp.mkdir()
    github_env = tmp_path / "github_env"
    github_output = tmp_path / "github_output"
    github_env.write_text("")
    github_output.write_text("")
    done = subprocess.run(
        ["bash", "-euo", "pipefail", "-c", config_step()["run"]],
        env={
            "PATH": os.environ["PATH"],
            "RUNNER_TEMP": str(runner_temp),
            "GITHUB_ENV": str(github_env),
            "GITHUB_OUTPUT": str(github_output),
            "SMG_CI_CACHE_DIR": str(ci_cache),
        },
        capture_output=True,
        text=True,
    )
    assert done.returncode == 0, done.stderr
    return (
        dict(line.split("=", 1) for line in github_env.read_text().splitlines()),
        dict(line.split("=", 1) for line in github_output.read_text().splitlines()),
        done.stdout,
    )


def test_a_runner_with_the_shared_ci_cache_gets_a_kache_config_for_it(tmp_path):
    ci_cache = tmp_path / "ci-cache"
    ci_cache.mkdir()

    env, outputs, _ = run_config_step(tmp_path, ci_cache)

    assert outputs == {"enabled": "true"}
    config_path = Path(env["KACHE_CONFIG"])
    # Outside the checkout: a pull request cannot bring its own copy of this file.
    assert config_path.parent == tmp_path / "runner-temp"
    config = tomllib.loads(config_path.read_text())
    assert config["cache"]["remote"] == {
        "type": "filesystem",
        "path": str(ci_cache / "kache"),
        # A push to main writes here, and every job reads it.
        "prefix": "main",
        # A pull request's job writes only here, and reads it after `main`.
        "pull_request_prefix": "pull-requests",
    }
    # The Rust Cache Warmer builds every shard on a schedule, from main: it may write `main` too.
    assert config["cache"]["github_writes"] == ["schedule"]
    assert (ci_cache / "kache").is_dir()


def test_a_runner_without_the_shared_ci_cache_is_left_as_it_was(tmp_path):
    # A GitHub-hosted runner, a GPU set, a macOS runner: no directory, so no kache.
    env, outputs, stdout = run_config_step(tmp_path, tmp_path / "not-mounted")

    assert env == {}
    assert outputs == {}
    assert "builds without kache" in stdout
    assert not (tmp_path / "not-mounted").exists()


def test_a_shared_ci_cache_the_runner_cannot_write_is_left_alone(tmp_path):
    # What a pod gets when the `ci-cache` directory was never created on the file storage: the
    # kubelet makes it, owned by root, and the runner user is refused every write.
    ci_cache = tmp_path / "ci-cache"
    ci_cache.mkdir()
    ci_cache.chmod(0o555)
    try:
        env, outputs, _ = run_config_step(tmp_path, ci_cache)
    finally:
        ci_cache.chmod(0o755)

    assert env == {}
    assert outputs == {}
    assert not (ci_cache / "kache").exists()


def test_kache_is_installed_only_where_the_config_step_found_the_directory():
    step = kache_step()

    assert step["if"] == "${{ steps.compiler-cache.outputs.enabled == 'true' }}"
    # A release of the Action by commit, and a release of kache by version: neither moves under
    # a job without a change to this file.
    assert re.fullmatch(r"kunobi-ninja/kache-action@[0-9a-f]{40}", step["uses"]), step["uses"]
    assert re.fullmatch(r"v\d+\.\d+\.\d+", step["with"]["version"]), step["with"]
    # The store that outlives the job is the shared directory, not an Actions cache entry, and
    # twenty jobs of one run do not each write a comment on the pull request.
    assert step["with"]["github-cache"] is False
    assert step["with"]["pr-comment"] is False


def test_kache_comes_after_the_rust_cache_step():
    # The Rust cache hashes every RUST*/CARGO* variable of its step into its key. kache sets
    # RUSTC_WRAPPER to a path under the runner's tool directory, so set up first it would give
    # the mounted runners a key of their own. Post steps also run in reverse: kache hands in its
    # last writes before the Rust cache saves.
    names = [str(step.get("uses", step.get("id", step.get("name")))) for step in steps()]
    rust_cache = next(i for i, name in enumerate(names) if name.startswith("Swatinem/rust-cache"))
    config = names.index("compiler-cache")
    kache = next(i for i, name in enumerate(names) if name.startswith("kunobi-ninja/kache-action"))

    assert rust_cache < config < kache
