"""The committed runner values keep API keys in the key-proxy sidecar only, and privilege in dind only."""

import sys
from pathlib import Path

import pytest
import yaml

RESOURCES = Path(__file__).resolve().parents[2] / "scripts/k8s-runner-resources"
VALUES = sorted(RESOURCES.glob("runner-values-*.yaml"))
CPU = RESOURCES / "runner-values-cpu.yaml"


def containers(values):
    spec = values.get("template", {}).get("spec", {})
    return spec.get("containers", []) + spec.get("initContainers", [])


# The containers that may hold a credential: the key-proxy sidecar holds provider API keys and
# nothing else may; the GPU lanes' runner keeps the read-only Hugging Face token it downloads the
# gated Llama checkpoint with. See README "No API keys in the runner container".
KEY_HOLDER = "ai-key-proxy"
ALLOWED_RUNNER_CREDENTIALS = {"HF_TOKEN"}


@pytest.mark.parametrize("path", VALUES, ids=lambda p: p.name)
def test_api_keys_live_in_the_key_proxy_sidecar_only(path):
    for container in containers(yaml.safe_load(path.read_text())):
        for env in container.get("env") or []:
            name = env["name"]
            if container["name"] == KEY_HOLDER:
                continue
            if name in ALLOWED_RUNNER_CREDENTIALS and path != CPU:
                continue
            assert not any(word in name for word in ("KEY", "TOKEN", "SECRET", "PASSWORD")), (
                f"{path.name}: {container['name']} carries {name}"
            )


@pytest.mark.parametrize("path", VALUES, ids=lambda p: p.name)
def test_only_a_dind_sidecar_may_be_privileged(path):
    for container in containers(yaml.safe_load(path.read_text())):
        privileged = (container.get("securityContext") or {}).get("privileged", False)
        assert not privileged or container["name"] == "dind", f"{path.name}: {container['name']}"


def test_the_cpu_fallback_for_reviews_has_a_docker_runner_and_a_localhost_key_proxy():
    values = yaml.safe_load(CPU.read_text())
    assert values["runnerScaleSetName"] == "k8s-runner-cpu"
    spec = values["template"]["spec"]
    runner = next(c for c in spec["containers"] if c["name"] == "runner")
    assert [e["name"] for e in runner["env"]] == [
        "DOCKER_HOST",
        "RUNNER_WAIT_FOR_DOCKER_IN_SECONDS",
    ]
    assert not (runner.get("securityContext") or {}).get("privileged")
    assert values["maxRunners"] == 80
    # setup-rust bounds Cargo to 4 jobs from the 8-CPU limit and 16 GiB; the request is those 4
    assert runner["resources"]["requests"] == {"cpu": "4", "memory": "16Gi"}
    assert runner["resources"]["limits"] == {"cpu": "8", "memory": "16Gi"}
    proxy = next(c for c in spec["initContainers"] if c["name"] == KEY_HOLDER)
    assert proxy["restartPolicy"] == "Always"
    assert "@sha256:" in proxy["image"]
    env = {e["name"]: e for e in proxy["env"]}
    assert env["ANTHROPIC_API_KEY"]["valueFrom"]["secretKeyRef"]["name"] == "anthropic-api-key"
    assert env["OPENAI_API_KEY"]["valueFrom"]["secretKeyRef"]["name"] == "openai-api-key"
    template = env["NGINX_TEMPLATE"]["value"]
    assert "listen 127.0.0.1:8787;" in template
    assert "proxy_ssl_verify on;" in template
    assert 'proxy_set_header Authorization "";' in template
    assert (
        "unset ANTHROPIC_API_KEY OPENAI_API_KEY XAI_API_KEY NGINX_TEMPLATE" in proxy["command"][2]
    )
    command = proxy["command"][2]
    assert "sed -i 's/^worker_processes .*/worker_processes 1;/' /etc/nginx/nginx.conf" in command
    # a -g worker_processes duplicates the directive in nginx.conf and nginx refuses to start
    assert (
        "-g 'daemon off;'" in command
        and "worker_processes 1;'" not in command.split("exec nginx")[1]
    )


def test_the_codex_app_key_lives_in_the_key_proxy_and_is_only_exchanged_for_an_hour_token():
    values = yaml.safe_load(CPU.read_text())
    spec = values["template"]["spec"]
    volume = next(v for v in spec["volumes"] if v["name"] == "codex-github-app")
    assert volume["secret"]["secretName"] == "codex-github-app"
    assert volume["secret"]["defaultMode"] == 0o444  # the nginx workers run as nginx, not root
    mounts = {
        c["name"]: [m for m in c.get("volumeMounts", []) if m["name"] == "codex-github-app"]
        for c in containers(values)
    }
    assert mounts.pop(KEY_HOLDER) == [
        {"name": "codex-github-app", "mountPath": "/run/secrets/codex-github-app", "readOnly": True}
    ]
    assert all(not m for m in mounts.values()), "only the key proxy may see the App key"
    proxy = next(c for c in spec["initContainers"] if c["name"] == KEY_HOLDER)
    assert "load_module modules/ngx_http_js_module.so;" in proxy["command"][2]
    env = {e["name"]: e for e in proxy["env"]}
    template = env["NGINX_TEMPLATE"]["value"]
    assert "location = /github/app-token" in template and "js_content" in template
    assert "js_fetch_trusted_certificate /etc/ssl/certs/ca-certificates.crt;" in template
    script = env["NGINX_JS"]["value"]
    assert "/run/secrets/codex-github-app/" in script
    assert "RSASSA-PKCS1-v1_5" in script and "/access_tokens" in script
    assert "exp: now + 540" in script  # a JWT good for nine minutes buys a token good for an hour


def test_the_token_endpoint_admits_only_a_job_that_presents_a_github_oidc_token():
    values = yaml.safe_load(CPU.read_text())
    proxy = next(c for c in values["template"]["spec"]["initContainers"] if c["name"] == KEY_HOLDER)
    script = next(e for e in proxy["env"] if e["name"] == "NGINX_JS")["value"]
    # the caller's GitHub Actions OIDC token, checked against GitHub's signing keys and pinned to
    # this repository, this workflow file and the audience the post job asks for
    assert "https://token.actions.githubusercontent.com/.well-known/jwks" in script
    assert "'https://token.actions.githubusercontent.com'" in script
    assert "'ai-key-proxy'" in script
    assert "'smg-project/smg'" in script
    assert "'.github/workflows/codex-code-review.yml@'" in script
    assert "crypto.subtle.verify" in script
    assert "r.headersIn.Authorization" in script
    assert "r.return(401" in script


def test_optional_xai_key_is_sidecar_only_and_missing_key_fails_closed():
    proxy = next(c for c in containers(yaml.safe_load(CPU.read_text())) if c["name"] == KEY_HOLDER)
    env = {e["name"]: e for e in proxy["env"]}
    assert env["XAI_API_KEY"]["valueFrom"]["secretKeyRef"] == {
        "key": "XAI_API_KEY",
        "name": "xai-api-key",
        "optional": True,
    }
    template = env["NGINX_TEMPLATE"]["value"]
    xai = template.split("location /xai/ {", 1)[1]
    assert 'if ($xai_key = "") { return 503' in xai
    assert "proxy_pass https://api.x.ai/;" in xai
    assert 'proxy_set_header Authorization "Bearer $xai_key";' in xai


def test_template_substitution_keeps_nginx_websocket_variables(monkeypatch):
    import os
    import shutil
    import subprocess

    if shutil.which("envsubst") is None:
        pytest.skip(
            "real envsubst is installed in the proxy image; unavailable in this CPU environment"
        )
    proxy = next(c for c in containers(yaml.safe_load(CPU.read_text())) if c["name"] == KEY_HOLDER)
    template = next(e["value"] for e in proxy["env"] if e["name"] == "NGINX_TEMPLATE")
    # Exercise the actual restricted envsubst allowlist. An unrestricted expansion would erase
    # runtime Nginx variables and break Upgrade, Connection and optional-key routing.
    command = proxy["command"][2]
    allowlist = command.split("envsubst '", 1)[1].split("'", 1)[0]
    for name in ("ANTHROPIC_API_KEY", "OPENAI_API_KEY", "RESOLVER"):
        monkeypatch.setenv(name, "test-" + name)
    monkeypatch.delenv("XAI_API_KEY", raising=False)
    rendered = subprocess.run(
        ["envsubst", allowlist],
        input=template,
        text=True,
        env=os.environ.copy(),
        capture_output=True,
        check=True,
    ).stdout
    assert "${" not in rendered
    assert 'set $xai_key "";' in rendered
    assert "map $http_upgrade $smg_connection_upgrade" in rendered
    assert "proxy_set_header Upgrade $http_upgrade;" in rendered
    assert "proxy_set_header Connection $smg_connection_upgrade;" in rendered
    assert 'proxy_set_header Authorization "Bearer test-OPENAI_API_KEY";' in rendered
    assert 'proxy_set_header Authorization "Bearer $xai_key";' in rendered


def test_vendor_job_cannot_restore_real_keys_into_the_runner_environment():
    workflow = RESOURCES.parents[1] / ".github/workflows/pr-test-rust.yml"
    job = yaml.safe_load(workflow.read_text())["jobs"]["e2e-vendor"]
    for env in [job.get("env", {})] + [step.get("env", {}) for step in job["steps"]]:
        for name, value in env.items():
            assert "secrets." not in str(value), f"vendor job exports a real credential: {name}"


@pytest.mark.parametrize("scope", ["job", "step"])
def test_vendor_secret_alias_is_rejected(tmp_path, monkeypatch, scope):
    workflow = RESOURCES.parents[1] / ".github/workflows/pr-test-rust.yml"
    document = yaml.safe_load(workflow.read_text())
    job = document["jobs"]["e2e-vendor"]
    target = job if scope == "job" else job["steps"][0]
    target.setdefault("env", {})["OPENAI_TOKEN"] = "${{ secrets.OPENAI_API_KEY }}"
    fixture = tmp_path / ".github/workflows/pr-test-rust.yml"
    fixture.parent.mkdir(parents=True)
    fixture.write_text(yaml.safe_dump(document))
    monkeypatch.setattr(
        sys.modules[__name__],
        "RESOURCES",
        tmp_path / "scripts/k8s-runner-resources",
    )
    with pytest.raises(AssertionError, match="vendor job exports a real credential: OPENAI_TOKEN"):
        test_vendor_job_cannot_restore_real_keys_into_the_runner_environment()


REVIEW = RESOURCES / "runner-values-review.yaml"


def test_the_review_set_is_a_small_docker_free_pod_of_its_own():
    # A set of its own, so a review never waits behind the test jobs that fill k8s-runner-cpu
    # (2026-11-12: review jobs waited 52 minutes for a runner and worked for three).
    values = yaml.safe_load(REVIEW.read_text())
    cpu = yaml.safe_load(CPU.read_text())
    assert values["runnerScaleSetName"] == "k8s-runner-review"
    for key in ("githubConfigUrl", "githubConfigSecret", "controllerServiceAccount"):
        assert values[key] == cpu[key]
    assert (values["minRunners"], values["maxRunners"]) == (4, 32)
    spec = values["template"]["spec"]
    assert [c["name"] for c in spec["containers"]] == ["runner"]
    runner = spec["containers"][0]
    assert runner["image"] == cpu["template"]["spec"]["containers"][0]["image"]
    assert not runner.get("env")  # no credential, and no docker socket to wait for
    assert not (runner.get("securityContext") or {}).get("privileged")
    # a review mostly waits on the model: a quarter of a test runner's request
    assert runner["resources"]["requests"] == {"cpu": "2", "memory": "4Gi"}
    assert runner["resources"]["limits"] == {"cpu": "4", "memory": "8Gi"}
    # no docker: the reviews use none, so nothing in the pod is privileged
    assert [c["name"] for c in spec["initContainers"]] == [KEY_HOLDER]
    assert not any((c.get("securityContext") or {}).get("privileged") for c in containers(values))
    assert sorted(v["name"] for v in spec["volumes"]) == ["codex-github-app", "work"]
    assert spec["tolerations"] == cpu["template"]["spec"]["tolerations"]


def test_the_review_set_runs_the_cpu_sets_key_proxy_without_the_xai_key():
    # One proxy, two sets: a change to the sidecar that reaches only one file would leave the
    # reviews or the vendor lanes on an old proxy, so the two copies are held equal here. The
    # review pods hold only the keys the reviewers use.
    review = yaml.safe_load(REVIEW.read_text())["template"]["spec"]
    cpu = yaml.safe_load(CPU.read_text())["template"]["spec"]
    review_proxy = next(c for c in review["initContainers"] if c["name"] == KEY_HOLDER)
    cpu_proxy = next(c for c in cpu["initContainers"] if c["name"] == KEY_HOLDER)
    expected = {
        **cpu_proxy,
        "env": [e for e in cpu_proxy["env"] if e["name"] != "XAI_API_KEY"],
    }
    assert review_proxy == expected, "copy the ai-key-proxy container from runner-values-cpu.yaml"
    assert [e["name"] for e in review_proxy["env"]] == [
        "ANTHROPIC_API_KEY",
        "OPENAI_API_KEY",
        "NGINX_TEMPLATE",
        "NGINX_JS",
    ]
    volume = next(v for v in review["volumes"] if v["name"] == "codex-github-app")
    assert volume == next(v for v in cpu["volumes"] if v["name"] == "codex-github-app")


ORGANIZATION_SETS = {
    "smg-org-1-gpu-h100": ("1-gpu-h100", {"minRunners": 0}),
    "smg-org-2-gpu-h100": ("2-gpu-h100", {"minRunners": 0}),
    "smg-org-4-gpu-h100": ("4-gpu-h100", {"minRunners": 0, "maxRunners": 5}),
    "smg-org-ci-cpu": ("k8s-runner-cpu", {"minRunners": 0}),
    "smg-org-review": ("k8s-runner-review", {"minRunners": 4}),
    "smg-org-runner-cpu": (None, {"minRunners": 2, "maxRunners": 10}),
}


@pytest.mark.parametrize("name", ORGANIZATION_SETS)
def test_organization_overlays_only_change_registration_and_scaling(name):
    _, bounds = ORGANIZATION_SETS[name]
    overlay = RESOURCES / f"runner-values-{name}.yaml"
    assert yaml.safe_load(overlay.read_text()) == {
        "githubConfigUrl": "https://github.com/smg-project",
        "runnerGroup": "smg-cpu",
        "runnerScaleSetName": name,
        **bounds,
    }


def test_renders_known_pod_templates_against_an_empty_tree(tmp_path, monkeypatch):
    import os
    import subprocess

    helm = tmp_path / "helm"
    helm.write_text('#!/bin/sh\nprintf "%s\\n" "$@" > "$0.$2"\n')
    helm.chmod(0o755)
    monkeypatch.setenv("PATH", str(tmp_path), prepend=os.pathsep)
    monkeypatch.setenv("CHART", str(tmp_path))
    empty = subprocess.check_output(
        ["git", "hash-object", "-t", "tree", "--stdin"], input="", text=True
    ).strip()
    output = subprocess.check_output(
        [RESOURCES / "check-runner-values.sh", "--against", empty], text=True
    )

    layers = {
        "k8s-runner-cpu": ["cpu"],
        "k8s-runner-review": ["review"],
    }
    for size in (1, 2, 4):
        name = f"{size}-gpu-h100"
        layers[name] = ["gpu-base", name]
    unverified = "smg-org-runner-cpu"
    for name, (repository_set, _) in ORGANIZATION_SETS.items():
        if repository_set is not None:
            layers[name] = [*layers[repository_set], name]
    assert set(output.splitlines()) == {
        *(f"{name}: rendered (new since {empty})" for name in layers),
        f"{unverified}: skipped (live pod template is unverified)",
    }
    assert not (tmp_path / f"helm.{unverified}").exists()
    for name, files in layers.items():
        args = (tmp_path / f"helm.{name}").read_text().splitlines()
        assert not any(arg.startswith("--set") for arg in args)
        paths = [Path(args[i + 1]) for i, arg in enumerate(args) if arg == "-f"]
        assert paths == [RESOURCES / f"runner-values-{file}.yaml" for file in files]
        values = yaml.safe_load(paths[-1].read_text())
        assert values["runnerScaleSetName"] == name

    explicit = subprocess.run(
        [RESOURCES / "check-runner-values.sh", unverified], capture_output=True, text=True
    )
    assert explicit.returncode == 1
    assert explicit.stdout.strip() == f"{unverified}: skipped (live pod template is unverified)"
    assert not (tmp_path / f"helm.{unverified}").exists()


@pytest.mark.parametrize(
    "requirement",
    [
        "A group serving the public `smg` repository must allow public repositories.",
        "Repository access covers every set in the group.",
        "Use separate groups when repositories should reach different sets.",
    ],
)
def test_runner_group_access_requirements_are_in_the_migration_guide(requirement):
    readme = (RESOURCES / "README.md").read_text()
    access = readme.split("### Check runner group access\n", 1)[1].split("\n### ", 1)[0]
    assert requirement in " ".join(access.split())
