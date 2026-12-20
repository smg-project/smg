"""Exercise OL9 publication tags, release gates, mirrors, and operator summaries."""

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
DIGEST = "sha256:" + "f" * 64
# The interpreter's own library path, for the docker stand-in below: this interpreter runs
# it inside a step whose environment is built from scratch. A shared-libpython build finds
# libpython through the loader variable its setup exported, and without it the stand-in
# exits 127 ("error while loading shared libraries") before its first line of Python.
INTERPRETER_ENV = {
    name: os.environ[name]
    for name in ("LD_LIBRARY_PATH", "DYLD_LIBRARY_PATH")
    if name in os.environ
}


def workflow(name):
    return yaml.safe_load((ROOT / ".github" / "workflows" / name).read_text())


def steps(name):
    return workflow(name)["jobs"]["build-and-push"]["steps"]


def outputs(path):
    found = {}
    lines = path.read_text().splitlines() if path.exists() else []
    while lines:
        line = lines.pop(0)
        if "<<" in line:
            name, marker = line.split("<<")
            end = lines.index(marker)
            found[name], lines = lines[:end], lines[end + 1 :]
        else:
            name, _, value = line.partition("=")
            found[name] = value
    return found


def run_step(step, tmp_path, **environment):
    return subprocess.run(
        ["bash", "-e", "-c", step["run"]],
        cwd=tmp_path,
        env={
            **INTERPRETER_ENV,
            "PATH": os.environ["PATH"],
            "GITHUB_OUTPUT": str(tmp_path / "output"),
            "GITHUB_STEP_SUMMARY": str(tmp_path / "summary"),
            "GITHUB_REPOSITORY_OWNER": "example",
            **environment,
        },
        capture_output=True,
        text=True,
    )


@pytest.mark.parametrize(
    "name", ["release-docker.yml", "nightly-docker.yml", "_build-engine-image.yml"]
)
def test_product_images_build_on_github_hosted_runners(name):
    runner = workflow(name)["jobs"]["build-and-push"]["runs-on"]
    if name == "_build-engine-image.yml":
        assert runner == "${{ vars.SMG_RUNNER_DOCKER_ENGINE || 'ubuntu-latest' }}"
        cleanup = next(
            step for step in steps(name) if step.get("name") == "Free disk space for Docker layers"
        )
        assert cleanup["if"] == "runner.environment == 'github-hosted'"
    else:
        assert runner == "ubuntu-latest"


@pytest.mark.parametrize(
    "name,skip_mode",
    [("release-docker.yml", "inputs.mirror_existing"), ("nightly-docker.yml", "inputs.express")],
)
def test_full_gateway_build_imports_the_native_arm64_result(name, skip_mode):
    jobs = workflow(name)["jobs"]
    native = jobs["gateway-arm64"]
    publish = jobs["build-and-push"]
    assert native["uses"] == "./.github/workflows/_build-gateway-arm64.yml"
    assert native["if"] == f"github.repository == 'smg-project/smg' && !{skip_mode}"
    ref = next(s for s in publish["steps"] if s.get("uses", "").startswith("actions/checkout@"))
    assert native["with"]["source-ref"] == ref.get("with", {}).get("ref", "${{ github.sha }}")
    assert publish["needs"] == "gateway-arm64"
    assert "needs.gateway-arm64.result == 'success'" in publish["if"] and skip_mode in publish["if"]
    prepare = workflow("_build-gateway-arm64.yml")["jobs"]["build"]
    assert prepare["runs-on"] == "ubuntu-26.04-arm"
    assert prepare["permissions"] == {"contents": "read"}
    export = next(s for s in prepare["steps"] if s.get("uses", "").startswith("docker/build-push"))
    assert export["with"]["platforms"] == "linux/arm64"
    assert export["with"]["target"] == "router-image" and export["with"]["push"] is False
    assert (
        export["with"]["cache-to"]
        == "type=local,dest=${{ runner.temp }}/gateway-arm64-cache,mode=min"
    )
    upload = next(
        s for s in prepare["steps"] if s.get("uses", "").startswith("actions/upload-artifact")
    )
    download = next(
        s for s in publish["steps"] if s.get("uses", "").startswith("actions/download-artifact")
    )
    assert upload["with"]["name"] == download["with"]["name"] == "gateway-arm64-cache"
    assert (
        upload["with"]["path"]
        == download["with"]["path"]
        == "${{ runner.temp }}/gateway-arm64-cache"
    )
    assert download["if"] == "needs.gateway-arm64.result == 'success'"
    for target in ("router-image", "router-slurm-image"):
        build = next(s for s in publish["steps"] if s.get("with", {}).get("target") == target)
        assert "type=local,src=" in build["with"]["cache-from"]
        assert "/gateway-arm64-cache" in build["with"]["cache-from"]
        if name == "nightly-docker.yml":
            assert "env.EXPRESS != 'true'" in build["with"]["cache-from"]


def test_native_gateway_checks_the_release_version_before_building(tmp_path):
    native = workflow("_build-gateway-arm64.yml")["jobs"]["build"]["steps"]
    checkout, version = native[:2]
    assert checkout["with"]["ref"] == "${{ inputs.source-ref }}"
    assert checkout["with"]["persist-credentials"] is False
    assert version["if"] == "inputs.release-tag"
    source = tmp_path / "bindings/python/pyproject.toml"
    source.parent.mkdir(parents=True)
    source.write_text('[project]\nversion = "1.15.0"\n')
    assert run_step(version, tmp_path, GATEWAY_RELEASE_TAG="v1.15.0").returncode == 0
    for requested in ["v1.15.1", "main", "v1.15.0-rc.1"]:
        assert run_step(version, tmp_path, GATEWAY_RELEASE_TAG=requested).returncode != 0


def test_gateway_backfill_builds_the_tagged_source_and_publishes_only_its_version(tmp_path):
    release = steps("release-docker.yml")
    checkout = next(s for s in release if s.get("uses", "").startswith("actions/checkout@"))
    assert "format('refs/tags/{0}', inputs.gateway_release_tag)" in checkout["with"]["ref"]
    package = tmp_path / "bindings/python/pyproject.toml"
    package.parent.mkdir(parents=True)
    package.write_text('[project]\nversion = "1.15.0"\n')
    by_id = {s["id"]: s for s in release if "id" in s}
    env = {"GATEWAY_RELEASE_TAG": "v1.15.0", "INPUT_TAG": "", "MIRROR_EXISTING": "false"}
    result = run_step(by_id["version"], tmp_path, **env)
    assert result.returncode == 0, result.stderr
    version = outputs(tmp_path / "output")["version"]
    assert version == "1.15.0"
    assert (
        run_step(by_id["tags"], tmp_path, **env, OWNER="smg-project", VERSION=version).returncode
        == 0
    )
    tags = outputs(tmp_path / "output")
    assert tags["tags"] == ["lightseekorg/smg:1.15.0", "ghcr.io/smg-project/smg:1.15.0"]
    assert tags["latest"] == "false"
    assert by_id["build"]["with"]["platforms"] == "linux/amd64,linux/arm64"
    for name in ("build-slurm", "build-controller", "build-ol9"):
        assert "!inputs.gateway_release_tag" in by_id[name]["if"]
    summary = next(s for s in release if s.get("name") == "Summary")
    report = run_step(
        summary,
        tmp_path,
        **env,
        PUSH="true",
        PUBLISH_OUTCOME="success",
        GATEWAY_VERIFICATION="success",
        VERSION=version,
        DIGEST=DIGEST,
    )
    assert report.returncode == 0, report.stderr
    assert "::warning::" not in report.stdout
    text = (tmp_path / "summary").read_text()
    assert DIGEST in text
    assert "**not** published" not in text
    for incompatible in [
        {"GATEWAY_RELEASE_TAG": "v1.16.0"},
        {"GATEWAY_RELEASE_TAG": "main"},
        {"INPUT_TAG": "1.16.0"},
        {"MIRROR_EXISTING": "true"},
    ]:
        result = run_step(by_id["version"], tmp_path, **(env | incompatible))
        assert result.returncode != 0

    # Mirror writes tags independently of buildx. Reject a dry-run mirror even without a backfill.
    mirror = dict(env, GATEWAY_RELEASE_TAG="", DRY_RUN="true", MIRROR_EXISTING="true")
    result = run_step(by_id["version"], tmp_path, **mirror)
    assert result.returncode != 0
    assert "cannot mirror" in result.stdout


@pytest.mark.parametrize("fault", [None, "wrong-digest", "missing-arm64", "missing-tag"])
def test_backfill_reads_both_published_gateway_tags(tmp_path, fault):
    release = steps("release-docker.yml")
    step = next(s for s in release if s.get("id") == "verify-gateway")
    assert step["if"] == "inputs.gateway_release_tag && steps.should-push.outputs.push == 'true'"
    assert step["env"]["DIGEST"] == "${{ steps.build.outputs.digest }}"
    architectures = ["amd64"] if fault == "missing-arm64" else ["amd64", "arm64"]
    index = {
        "manifests": [{"platform": {"os": "linux", "architecture": arch}} for arch in architectures]
        + [{"platform": {"os": "unknown", "architecture": "unknown"}}],
    }
    raw = json.dumps(index).encode()
    (tmp_path / "hub.json").write_bytes(raw)
    if fault != "missing-tag":
        (tmp_path / "ghcr.json").write_bytes(raw + (b" " if fault == "wrong-digest" else b""))
    docker = tmp_path / "docker"
    docker.write_text(
        "#!/bin/sh\n"
        '[ "$#" = 5 ] && [ "$1 $2 $3 $4" = "buildx imagetools inspect --raw" ] || exit 1\n'
        'echo "$5" >> checked\n'
        'case "$5" in\n'
        "  lightseekorg/smg:1.15.0) cat hub.json ;;\n"
        "  ghcr.io/smg-project/smg:1.15.0) cat ghcr.json ;;\n"
        "  *) exit 1 ;;\nesac\n"
    )
    docker.chmod(0o755)
    digest = "sha256:" + hashlib.sha256(raw).hexdigest()
    actual = run_step(
        step,
        tmp_path,
        PATH=str(tmp_path) + os.pathsep + os.environ["PATH"],
        VERSION="1.15.0",
        GITHUB_REPOSITORY_OWNER="smg-project",
        DIGEST=digest,
    )
    assert (actual.returncode == 0) == (fault is None), actual.stderr
    if fault is None:
        refs = (tmp_path / "checked").read_text().splitlines()
        assert refs == ["lightseekorg/smg:1.15.0", "ghcr.io/smg-project/smg:1.15.0"]
        assert all(ref in actual.stdout for ref in refs) and digest in actual.stdout
    else:
        report = next(s for s in release if s.get("name") == "Summary")
        assert report["env"]["GATEWAY_VERIFICATION"] == "${{ steps.verify-gateway.outcome }}"
        for outcome in ("failure", "cancelled", "skipped"):
            result = run_step(
                report,
                tmp_path,
                GATEWAY_RELEASE_TAG="v1.15.0",
                PUSH="true",
                PUBLISH_OUTCOME="success",
                GATEWAY_VERIFICATION=outcome,
            )
            assert result.returncode != 0
        summary = (tmp_path / "summary").read_text().lower()
        assert "verification incomplete" in summary and "images available" not in summary


@pytest.fixture
def run_backfill(tmp_path):
    name = "backfill-gateway-v1.15.0.yml"
    document = workflow(name)
    events = document.get("on", document.get(True))
    assert events == {"push": {"branches": ["main"], "paths": [f".github/workflows/{name}"]}}
    job = document["jobs"]["dispatch"]
    gh = tmp_path / "gh"
    gh.write_text(
        "#!/bin/sh\n"
        'case "$1 $2" in\n'
        '  "api repos/smg-project/smg/pulls/10746")\n'
        '    if [ -s "$FIRST_READ" ]; then cat "$FIRST_READ"; rm "$FIRST_READ";\n'
        '    else echo "$PR_JSON"; fi ;;\n'
        '  "api repos/smg-project/smg/actions/runs/42/attempts/"*/jobs)\n'
        "    attempt=${2%/jobs}; attempt=${attempt##*/}\n"
        '    jq -r "$4" "$HISTORY/$attempt.json" ;;\n'
        '  "workflow run") printf "%s\\n" "$@" > "$DISPATCH_LOG" ;;\n'
        "  *) exit 1 ;;\n"
        "esac\n"
    )
    gh.chmod(0o755)
    sleep = tmp_path / "sleep"
    sleep.write_text("#!/bin/sh\nexit 0\n")
    sleep.chmod(0o755)
    log = tmp_path / "dispatch"

    def invoke(*, tip="merge", commits=(), first=None, history=(), **pr):
        event = tmp_path / "event.json"
        event.write_text(json.dumps({"after": tip, "commits": [{"id": sha} for sha in commits]}))
        first_read = tmp_path / "first-read"
        if first is not None:
            first_read.write_text(json.dumps(first))
        for attempt, earlier in enumerate(history, start=1):
            if isinstance(earlier, dict):
                job_record = earlier
            else:
                step = {"name": "Start the v1.15.0 gateway release", "conclusion": earlier}
                job_record = {"steps": [step]}
            (tmp_path / f"{attempt}.json").write_text(json.dumps({"jobs": [job_record]}))
        metadata = {
            "state": "closed",
            "merged": True,
            "merged_by": {"login": "slin1237"},
            "base": {"ref": "main"},
            "merge_commit_sha": "merge",
            **pr,
        }
        env = {
            "PATH": str(tmp_path) + os.pathsep + os.environ["PATH"],
            "GITHUB_REPOSITORY": "smg-project/smg",
            "GITHUB_EVENT_PATH": str(event),
            "GITHUB_RUN_ID": "42",
            "GITHUB_RUN_ATTEMPT": str(len(history) + 1),
            "FIRST_READ": str(first_read),
            "HISTORY": str(tmp_path),
            "PR_JSON": json.dumps(metadata),
            "DISPATCH_LOG": str(log),
        }
        result = run_step(job["steps"][0], tmp_path, **env)
        if result.returncode == 0 and outputs(tmp_path / "output").get("dispatch") == "true":
            assert job["if"] == "github.repository == 'smg-project/smg'"
            publish = job["steps"][1]
            assert publish["name"] == "Start the v1.15.0 gateway release"
            assert publish["if"] == "steps.verify.outputs.dispatch == 'true'"
            result = run_step(publish, tmp_path, **env)
        return result, log.read_text().splitlines() if log.exists() else []

    return invoke


@pytest.mark.parametrize(
    "case,dispatch",
    [
        ({}, True),
        ({"tip": "later", "commits": ["merge", "later"], "first": {"state": "open"}}, True),
        ({"merged_by": {"login": "smg-project-bot"}}, False),
        ({"merged": False, "merged_by": None}, False),
        ({"base": {"ref": "release"}}, False),
        ({"tip": "later", "commits": ["other"]}, False),
        ({"history": ["skipped"]}, True),
        ({"history": [{"conclusion": "cancelled", "steps": []}]}, True),
        ({"history": ["success", "skipped"]}, False),
    ],
)
def test_versioned_backfill_requires_the_maintainers_merge(run_backfill, case, dispatch):
    result, arguments = run_backfill(**case)
    assert result.returncode == 0, result.stderr
    expected = [
        "workflow",
        "run",
        "release-docker.yml",
        "--repo",
        "smg-project/smg",
        "--ref",
        "main",
        "-f",
        "gateway_release_tag=v1.15.0",
    ]
    assert arguments == (expected if dispatch else [])


@pytest.mark.parametrize(
    "case",
    [
        {"state": "open", "merged": False},
        {"merged_by": None},
        {"merge_commit_sha": None},
        {"history": ["failure"]},
        {"history": [{"conclusion": "success", "steps": []}]},
        {"history": ["cancelled", "skipped"]},
    ],
)
def test_versioned_backfill_reports_uncertain_merge_or_dispatch(run_backfill, case):
    result, arguments = run_backfill(**case)
    assert result.returncode != 0
    assert "::error::" in result.stdout
    assert arguments == []


@pytest.mark.parametrize("version", ["1.16.0", "1.16.0-rc.1", "1.17.0-dev"])
def test_release_tags_pair_with_the_router_and_candidates_keep_latest(tmp_path, version):
    step = next(s for s in steps("release-docker.yml") if s.get("id") == "tags")
    result = run_step(step, tmp_path, VERSION=version, OWNER="example")
    assert result.returncode == 0, result.stderr
    found = outputs(tmp_path / "output")
    assert found["ol9_tags"] == [tag + "-ol9" for tag in found["tags"]]
    assert f"lightseekorg/smg:{version}-ol9" in found["ol9_tags"]
    assert ("lightseekorg/smg:latest-ol9" in found["ol9_tags"]) == ("-" not in version)


@pytest.mark.parametrize("express", ["true", "false"])
def test_nightly_pairs_ol9_tags_and_express_does_not_move_the_floating_tag(tmp_path, express):
    step = next(s for s in steps("nightly-docker.yml") if s.get("id") == "tags")
    result = run_step(
        step, tmp_path, OWNER="example", EXPRESS=express, GITHUB_SHA="0123456789abcdef"
    )
    assert result.returncode == 0, result.stderr
    found = outputs(tmp_path / "output")
    assert found["ol9_list"] == [tag + "-ol9" for tag in found["list"]]
    assert ("ghcr.io/example/smg:nightly-ol9" in found["ol9_list"]) == (express == "false")


@pytest.mark.parametrize(
    "event,dry_run,expected",
    [
        ("push", "", "false"),
        ("workflow_dispatch", "false", "true"),
        ("workflow_dispatch", "true", "false"),
    ],
)
def test_only_a_manual_release_dispatch_can_push(tmp_path, event, dry_run, expected):
    release = steps("release-docker.yml")
    gate = next(s for s in release if s.get("id") == "should-push")
    assert run_step(gate, tmp_path, EVENT_NAME=event, DRY_RUN=dry_run).returncode == 0
    assert outputs(tmp_path / "output")["push"] == expected
    ol9 = next(s for s in release if s.get("id") == "build-ol9")
    assert ol9["with"]["push"] == "${{ steps.should-push.outputs.push }}"


@pytest.mark.parametrize(
    "name,tag_output", [("release-docker.yml", "ol9_tags"), ("nightly-docker.yml", "ol9_list")]
)
def test_ol9_build_uses_its_dockerfile_platform_tags_and_separate_cache(name, tag_output):
    job = workflow(name)["jobs"]["build-and-push"]
    assert "github.repository == 'smg-project/smg'" in job["if"]
    ol9 = next(s for s in job["steps"] if s.get("with", {}).get("file") == "docker/ol9.Dockerfile")
    backfill = " && !inputs.gateway_release_tag" if name == "release-docker.yml" else ""
    assert ol9["if"] == "${{ !cancelled() && steps.build.outcome == 'success'" + backfill + " }}"
    config = ol9["with"]
    assert config["context"] == "." and config["target"] == "router-image"
    assert config["tags"] == "${{ steps.tags.outputs." + tag_output + " }}"
    assert config["platforms"] == "linux/amd64"
    assert config["cache-from"] == "type=gha,scope=smg-ol9-amd64"
    assert config["cache-to"] == "type=gha,scope=smg-ol9-amd64,mode=max"


def test_recipe_and_workflow_changes_trigger_release_build_validation():
    document = workflow("release-docker.yml")
    events = document.get("on", document.get(True))
    paths = events["push"]["paths"]
    assert "docker/ol9.Dockerfile" in paths
    assert ".github/workflows/release-docker.yml" in paths


@pytest.mark.parametrize("version,latest", [("1.16.0", "true"), ("1.16.0-rc.1", "false")])
@pytest.mark.parametrize("missing,fail_copy", [(False, False), (True, False), (False, True)])
def test_mirror_copies_ol9_reports_missing_images_and_propagates_copy_failures(
    tmp_path, version, latest, missing, fail_copy
):
    package = tmp_path / "bindings" / "python"
    package.mkdir(parents=True)
    (package / "pyproject.toml").write_text(f'version = "{version}"\n')
    binary = tmp_path / "docker"
    binary.write_text(
        f"#!{sys.executable}\n"
        "import json, os, sys\n"
        "args = sys.argv[1:]\n"
        "with open(os.environ['DOCKER_LOG'], 'a') as log: log.write(json.dumps(args) + '\\n')\n"
        "if (args[2] == 'inspect' and args[3].startswith('lightseekorg/')\n"
        "    and args[3].endswith('-ol9') and os.environ['MISSING_OL9'] == 'true'): sys.exit(1)\n"
        "if args[2] == 'create' and args[-1].endswith('-ol9') and os.environ['FAIL_OL9_COPY'] == 'true': sys.exit(7)\n"
        f"if args[2] == 'inspect': print({DIGEST!r})\n"
    )
    binary.chmod(0o755)
    step = next(s for s in steps("release-docker.yml") if s.get("id") == "mirror")
    result = run_step(
        step,
        tmp_path,
        VERSION=version,
        LATEST=latest,
        PATH=str(tmp_path) + os.pathsep + os.environ["PATH"],
        DOCKER_LOG=str(tmp_path / "calls"),
        MISSING_OL9=str(missing).lower(),
        FAIL_OL9_COPY=str(fail_copy).lower(),
    )
    assert result.returncode == (7 if fail_copy else 0), result.stderr
    calls = [json.loads(line) for line in (tmp_path / "calls").read_text().splitlines()]
    creates = [call for call in calls if call[2] == "create" and call[-1].endswith("-ol9")]
    found = outputs(tmp_path / "output")
    assert found["digest"] == DIGEST
    if fail_copy:
        assert len(creates) == 1 and "digest_ol9" not in found
    elif missing:
        assert not creates and "digest_ol9" not in found
        assert "-ol9 variant was not mirrored" in result.stdout
    else:
        assert found["digest_ol9"] == DIGEST
        assert len(creates) == 1
        assert creates[0][-1] == f"lightseekorg/smg:{version}-ol9"
        assert f"ghcr.io/example/smg:{version}-ol9" in creates[0]
        assert ("ghcr.io/example/smg:latest-ol9" in creates[0]) == (latest == "true")


@pytest.mark.parametrize(
    "push,outcome,digest",
    [
        ("true", "success", DIGEST),
        ("true", "success", ""),
        ("true", "failure", ""),
        ("true", "skipped", ""),
        ("false", "success", ""),
    ],
)
@pytest.mark.parametrize("latest", ["true", "false"])
def test_summary_claims_publication_only_after_a_push_with_a_digest(
    tmp_path, push, outcome, digest, latest
):
    step = next(s for s in steps("release-docker.yml") if s.get("name") == "Oracle Linux 9 summary")
    result = run_step(
        step,
        tmp_path,
        PUSH=push,
        OL9_OUTCOME=outcome,
        OL9_DIGEST=digest,
        VERSION="1.16.0",
        LATEST=latest,
    )
    assert result.returncode == 0, result.stderr
    text = (tmp_path / "summary").read_text()
    published = push == "true" and outcome == "success" and bool(digest)
    assert ("| Docker Hub |" in text) == published
    assert ("| GHCR |" in text) == published
    assert ("latest-ol9" in text) == (published and latest == "true")
    if push == "false" and outcome == "success":
        assert "built and validated" in text
    elif not published:
        assert "**not** published" in text
