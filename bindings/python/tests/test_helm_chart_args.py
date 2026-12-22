"""The Helm chart's router arguments must be options the launcher accepts,
and no secret may travel in them.

The gateway image's entrypoint is ``python3 -m smg.launch_router``, so every
``--flag`` the chart's ``smg.routerArgs`` template emits has to be an exact
option of the ``RouterArgs`` parser. argparse accepts unambiguous
abbreviations by default, which let a few chart flags through by accident;
this check uses exact names.

The chart hands the gateway its secrets (the shared API key, the history
store's connection URL, the Oracle credentials) through Secrets the launcher
reads as a mounted file or an environment variable, never as an argument:
arguments sit in the Deployment object, the process listing and ``/proc``.

The worker discovery provider (``router.discovery``) renders the launcher's
discovery flags, which it parses back into the provider it was given; the
Role and RoleBinding exist only for what reads pods through the Kubernetes
API, and the combinations the gateway cannot run fail the render.
The render checks need the ``helm`` binary and are skipped without it.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
import yaml
from smg import router_args
from smg.router_args import RouterArgs

REPO = Path(__file__).resolve().parents[3]
CHART = REPO / "deploy" / "helm" / "smg"
HELPERS = CHART / "templates" / "_helpers.tpl"
SCHEMA = CHART / "values.schema.json"
ROUTER_TEMPLATE = CHART / "templates" / "deployment-router.yaml"
# The discovery crate's Consul provider, which reads Consul's own variables.
CONSUL_PROVIDER = REPO / "crates" / "service_discovery" / "src" / "consul.rs"
# The opt-in Rust-only Gateway API CLI arguments.
GATEWAY_API_CONFIG = REPO / "model_gateway" / "src" / "gateway_api" / "config.rs"
# Chart examples that target the Rust binary entrypoint directly with opt-in
# `--features gateway-api` flags not exposed by the Python launcher.
RUST_GATEWAY_API_EXAMPLES = {"with-gateway-api.yaml"}
# The chart needs Kubernetes >= 1.26 and `helm template` checks it against
# its default version, which older helm releases put below that.
KUBE_VERSION = "1.30.0"

# The launcher's secrets: the flag that takes the value itself, and the
# environment variables that carry it or name a file holding it.
SECRET_SOURCES = (
    router_args._API_KEY_SOURCES,
    router_args._TENANT_API_KEYS_SOURCES,
    router_args._POSTGRES_DB_URL_SOURCES,
    router_args._REDIS_URL_SOURCES,
)
SECRET_FLAGS = {sources.flag for sources in SECRET_SOURCES}
SECRET_VARIABLES = {name for sources in SECRET_SOURCES for name in (sources.env, sources.file_env)}

# Per history store: the flag that used to carry the URL, the variable the
# gateway reads it from, the chart's default Secret key, and a URL to render.
STORES = {
    "postgres": (
        "--postgres-db-url",
        "SMG_POSTGRES_DB_URL",
        "postgres-url",
        "postgresql://smg:hunter2@db.example:5432/smg",
    ),
    "redis": ("--redis-url", "SMG_REDIS_URL", "redis-url", "redis://:hunter2@cache.example:6379/0"),
}

# Per Oracle credential (a value of history.oracle): the flag that used to
# carry it, the variable the launcher reads it from, the chart's default
# Secret key, and a value to render.
ORACLE_CREDENTIALS = {
    "dsn": ("--oracle-connect-descriptor", "ATP_DSN", "oracle-dsn", "tcps://db.example:1522/svc"),
    "user": ("--oracle-username", "ATP_USER", "oracle-user", "dbadmin42"),
    "password": ("--oracle-password", "ATP_PASSWORD", "oracle-password", "hunter2"),
}
ORACLE_FLAGS = {flag for flag, _, _, _ in ORACLE_CREDENTIALS.values()}
ORACLE_VARIABLES = {variable for _, variable, _, _ in ORACLE_CREDENTIALS.values()}
ORACLE_SETTINGS = [
    f"history.oracle.{name}={value}" for name, (_, _, _, value) in ORACLE_CREDENTIALS.items()
]

needs_chart = pytest.mark.skipif(not HELPERS.exists(), reason="chart not present in this checkout")
needs_helm = pytest.mark.skipif(
    shutil.which("helm") is None or not HELPERS.exists(), reason="helm or the chart not present"
)
# A checkout with no Rust sources has no workspace manifest, and the test that
# reads them stands down. With the sources there, a provider file that moved
# fails that test: a skip would hide the move.
needs_rust_sources = pytest.mark.skipif(
    not (REPO / "Cargo.toml").exists(), reason="the Rust sources are not in this checkout"
)


def router_args_flags() -> set[str]:
    text = HELPERS.read_text()
    start = text.index('{{- define "smg.routerArgs" -}}')
    end = text.index("{{- define", start + 1)
    return set(re.findall(r'"(--[a-z0-9-]+)"', text[start:end]))


@needs_chart
def test_chart_router_flags_are_launcher_options():
    parser = argparse.ArgumentParser(allow_abbrev=False)
    RouterArgs.add_cli_args(parser)
    known = set(parser._option_string_actions)
    flags = router_args_flags()
    assert flags, "no flags found in smg.routerArgs"
    unknown = sorted(flags - known)
    assert not unknown, f"the chart passes flags the launcher does not accept: {unknown}"


@needs_chart
def test_chart_router_args_carry_no_secret():
    """A secret's value flag never appears in the args: the chart passes a
    file (``--api-key-file``) or sets the variable from a Secret instead."""
    leaked = sorted(router_args_flags() & (SECRET_FLAGS | ORACLE_FLAGS))
    assert not leaked, f"the chart passes a secret in the pod arguments: {leaked}"


@needs_chart
def test_chart_secret_variables_are_launcher_names():
    """Every ``SMG_*`` or ``ATP_*`` variable the chart's templates name is one
    the launcher reads."""
    text = HELPERS.read_text() + ROUTER_TEMPLATE.read_text()
    names = set(re.findall(r"\b(?:SMG|ATP)_[A-Z0-9_]+\b", text))
    assert names >= ORACLE_VARIABLES, "the chart does not set every Oracle variable"
    unknown = sorted(names - SECRET_VARIABLES - ORACLE_VARIABLES)
    assert not unknown, f"the chart sets variables the launcher does not read: {unknown}"


def test_oracle_variables_are_read_by_the_launcher(monkeypatch):
    """The three variables the chart wires for Oracle reach the launcher's
    Oracle settings when the flags are absent."""
    for _, variable, _, value in ORACLE_CREDENTIALS.values():
        monkeypatch.setenv(variable, value)
    parser = argparse.ArgumentParser()
    RouterArgs.add_cli_args(parser)
    args = RouterArgs.from_cli_args(parser.parse_args(["--history-backend", "oracle"]))
    assert (args.oracle_connect_descriptor, args.oracle_username, args.oracle_password) == tuple(
        value for _, _, _, value in ORACLE_CREDENTIALS.values()
    )


def helm_template(
    settings: tuple[str, ...],
    files: tuple[Path, ...] = (),
    chart: Path = CHART,
    release: str = "smg",
    skip_schema: bool = False,
):
    command = ["helm", "template", release, str(chart), "--kube-version", KUBE_VERSION]
    # Pinned so the render never follows the kube context (in a cluster, the pod's own namespace).
    command += ["--namespace", "default"]
    if skip_schema:
        command.append("--skip-schema-validation")
    for file in files:
        command += ["-f", str(file)]
    for setting in settings:
        command += ["--set", setting]
    return subprocess.run(command, capture_output=True, text=True)


def render(*settings: str, files: tuple[Path, ...] = ()) -> tuple[str, list[dict]]:
    """Renders the chart with ``--set`` pairs: the text and its documents."""
    completed = helm_template(settings, files)
    assert completed.returncode == 0, completed.stderr
    documents = [document for document in yaml.safe_load_all(completed.stdout) if document]
    return completed.stdout, documents


def render_error(*settings: str, files: tuple[Path, ...] = (), skip_schema: bool = False) -> str:
    """Renders the chart with ``--set`` pairs that must fail: helm's error."""
    completed = helm_template(settings, files, skip_schema=skip_schema)
    assert completed.returncode != 0, "the chart rendered values it should refuse"
    return completed.stderr


def router_pod(documents: list[dict]) -> dict:
    """The router's pod template (of its Deployment, or StatefulSet in mesh mode)."""
    (router,) = [
        document
        for document in documents
        if document["kind"] in ("Deployment", "StatefulSet")
        and document["metadata"]["name"] == "smg-router"
    ]
    return router["spec"]["template"]


def router_env(pod: dict) -> dict[str, dict]:
    return {entry["name"]: entry for entry in pod["spec"]["containers"][0]["env"]}


def secret_names(documents: list[dict]) -> set[str]:
    return {document["metadata"]["name"] for document in documents if document["kind"] == "Secret"}


@needs_helm
@pytest.mark.parametrize("store", sorted(STORES))
def test_store_url_value_renders_into_a_chart_secret(store):
    flag, variable, key, url = STORES[store]
    rendered, documents = render(f"history.backend={store}", f"history.{store}.url={url}")
    pod = router_pod(documents)
    args = pod["spec"]["containers"][0]["args"]
    assert flag not in args
    assert url not in " ".join(args)
    assert router_env(pod)[variable]["valueFrom"]["secretKeyRef"] == {
        "name": "smg-history",
        "key": key,
    }
    (secret,) = [
        d for d in documents if d["kind"] == "Secret" and d["metadata"]["name"] == "smg-history"
    ]
    assert secret["stringData"] == {key: url}
    # The URL is in the Secret and nowhere else in the release.
    assert rendered.count(url) == 1
    # A changed URL rolls the pods: the pod template carries the Secret's checksum.
    checksum = pod["metadata"]["annotations"]["checksum/history-secret"]
    assert re.fullmatch(r"[0-9a-f]{64}", checksum)
    _, rotated = render(f"history.backend={store}", f"history.{store}.url={url}-rotated")
    assert router_pod(rotated)["metadata"]["annotations"]["checksum/history-secret"] != checksum


@needs_helm
@pytest.mark.parametrize("store", sorted(STORES))
def test_store_url_from_an_existing_secret(store):
    flag, variable, key, url = STORES[store]
    rendered, documents = render(
        f"history.backend={store}",
        f"history.{store}.existingSecret=db-creds",
        f"history.{store}.secretKey=dsn",
        # A url left in the values is written nowhere: the existing Secret wins.
        f"history.{store}.url={url}",
    )
    assert url not in rendered
    assert "smg-history" not in secret_names(documents)
    pod = router_pod(documents)
    assert flag not in pod["spec"]["containers"][0]["args"]
    assert router_env(pod)[variable]["valueFrom"]["secretKeyRef"] == {
        "name": "db-creds",
        "key": "dsn",
    }
    assert "checksum/history-secret" not in (pod["metadata"]["annotations"] or {})


@needs_helm
@pytest.mark.parametrize(
    "settings",
    [(), ("history.backend=postgres",), ("history.backend=redis",), ("history.backend=oracle",)],
)
def test_store_without_a_url_gets_no_variable(settings):
    _, documents = render(*settings)
    assert not secret_names(documents) & {"smg-history", "smg-secrets"}
    pod = router_pod(documents)
    assert not [name for name in router_env(pod) if name.startswith(("SMG_", "ATP_"))]
    annotations = pod["metadata"]["annotations"] or {}
    assert not [name for name in annotations if name.startswith("checksum/")]
    if settings:
        assert "--history-backend" in pod["spec"]["containers"][0]["args"]


@needs_helm
def test_store_url_variable_reaches_the_mesh_statefulset():
    _, documents = render(
        "router.mesh.enabled=true",
        "router.replicas=2",
        "history.backend=redis",
        "history.redis.existingSecret=cache-creds",
    )
    (router,) = [document for document in documents if document["kind"] == "StatefulSet"]
    env = router_env(router["spec"]["template"])
    assert env["SMG_REDIS_URL"]["valueFrom"]["secretKeyRef"] == {
        "name": "cache-creds",
        "key": "redis-url",
    }


def oracle_secret(documents: list[dict]) -> dict:
    (secret,) = [
        d for d in documents if d["kind"] == "Secret" and d["metadata"]["name"] == "smg-secrets"
    ]
    return secret


@needs_helm
def test_oracle_credentials_render_into_a_chart_secret():
    rendered, documents = render("history.backend=oracle", *ORACLE_SETTINGS)
    pod = router_pod(documents)
    args = pod["spec"]["containers"][0]["args"]
    env = router_env(pod)
    assert "--oracle-pool-max" in args
    for flag, variable, key, value in ORACLE_CREDENTIALS.values():
        assert flag not in args
        assert value not in " ".join(args)
        assert env[variable]["valueFrom"]["secretKeyRef"] == {"name": "smg-secrets", "key": key}
        # The credential is in the Secret and nowhere else in the release.
        assert rendered.count(value) == 1
    assert oracle_secret(documents)["stringData"] == {
        key: value for _, _, key, value in ORACLE_CREDENTIALS.values()
    }
    # A changed credential rolls the pods: the pod template carries the Secret's checksum.
    checksum = pod["metadata"]["annotations"]["checksum/oracle-secret"]
    assert re.fullmatch(r"[0-9a-f]{64}", checksum)
    _, rotated = render(
        "history.backend=oracle", *ORACLE_SETTINGS[:-1], "history.oracle.password=rotated"
    )
    assert router_pod(rotated)["metadata"]["annotations"]["checksum/oracle-secret"] != checksum


@needs_helm
def test_oracle_credentials_from_an_existing_secret():
    rendered, documents = render(
        "history.backend=oracle",
        "history.oracle.existingSecret=db-creds",
        "history.oracle.secretKeys.password=pw",
        # A password left in the values is written nowhere: the existing Secret wins.
        "history.oracle.password=hunter2",
    )
    assert "hunter2" not in rendered
    assert "smg-secrets" not in secret_names(documents)
    pod = router_pod(documents)
    assert not ORACLE_FLAGS & set(pod["spec"]["containers"][0]["args"])
    # All three variables are wired: the custom key for the password, the defaults for the rest.
    env = router_env(pod)
    assert env["ATP_DSN"]["valueFrom"]["secretKeyRef"] == {"name": "db-creds", "key": "oracle-dsn"}
    assert env["ATP_USER"]["valueFrom"]["secretKeyRef"] == {
        "name": "db-creds",
        "key": "oracle-user",
    }
    assert env["ATP_PASSWORD"]["valueFrom"]["secretKeyRef"] == {"name": "db-creds", "key": "pw"}
    assert "checksum/oracle-secret" not in (pod["metadata"]["annotations"] or {})


@needs_helm
def test_a_partial_oracle_configuration_wires_what_is_set():
    """The connect descriptor alone (external authentication, say): the
    Secret and the environment carry it and nothing for the user or password."""
    dsn = ORACLE_CREDENTIALS["dsn"][3]
    _, documents = render("history.backend=oracle", f"history.oracle.dsn={dsn}")
    assert oracle_secret(documents)["stringData"] == {"oracle-dsn": dsn}
    env = router_env(router_pod(documents))
    assert env["ATP_DSN"]["valueFrom"]["secretKeyRef"] == {
        "name": "smg-secrets",
        "key": "oracle-dsn",
    }
    assert not {"ATP_USER", "ATP_PASSWORD"} & set(env)


@needs_helm
def test_oracle_credentials_are_ignored_for_another_backend():
    rendered, documents = render("history.backend=postgres", *ORACLE_SETTINGS)
    assert "smg-secrets" not in secret_names(documents)
    assert not ORACLE_VARIABLES & set(router_env(router_pod(documents)))
    assert "hunter2" not in rendered


# Worker discovery (router.discovery).

# Each provider with the least it renders with.
PROVIDERS = {
    "kubernetes": ("router.discovery.provider=kubernetes",),
    "file": ("router.discovery.provider=file", "router.discovery.file.configMap.name=smg-workers"),
    "slurm": (
        "router.discovery.provider=slurm",
        "router.discovery.slurm.port=8000",
        "router.discovery.slurm.jobNames={serve}",
    ),
    "consul": ("router.discovery.provider=consul", "router.discovery.consul.service=llm"),
}
OTHER_PROVIDERS = sorted(set(PROVIDERS) - {"kubernetes"})
WORKER = (
    "workers[0].name=llama",
    "workers[0].engine=vllm",
    "workers[0].model=meta-llama/Llama-3.1-8B-Instruct",
    "workers[0].image.tag=1.13.0-vllm-v0.31.0",
)
MESH = ("router.mesh.enabled=true", "router.replicas=2")
MESH_PEERS = (*MESH, "router.mesh.peerUrls[0]=10.0.0.1:39527")
ROLE = {"Role", "RoleBinding"}
CLUSTER_ROLE = {"ClusterRole", "ClusterRoleBinding"}
CONSUL_VARIABLES = {"CONSUL_HTTP_TOKEN", "CONSUL_CACERT", "CONSUL_CLIENT_CERT", "CONSUL_CLIENT_KEY"}
EXAMPLES = sorted((CHART / "examples").glob("*.yaml"))
# The files the launcher reads while it parses (a Secret mounted into the pod
# in the cluster), each with a stand-in content of the shape it holds.
PARSE_TIME_FILES = {
    "--api-key-file": "example-key\n",
    "--tenant-api-keys-file": "acme:example-key\n",
    "--control-plane-api-keys-file": "ops:Operations:admin:example-key\n",
    "--postgres-db-url-file": "postgresql://smg:example@postgres:5432/smg\n",
    "--redis-url-file": "redis://redis:6379\n",
}


def router_container(documents: list[dict]) -> dict:
    return router_pod(documents)["spec"]["containers"][0]


def launcher_args(args: list[str]) -> RouterArgs:
    """The rendered arguments as the image's launcher parses them."""
    parser = argparse.ArgumentParser(allow_abbrev=False)
    RouterArgs.add_cli_args(parser)
    return RouterArgs.from_cli_args(parser.parse_args(args))


def with_readable_files(args: list[str], directory: Path) -> list[str]:
    """The rendered arguments with each file the launcher reads while it
    parses replaced by a readable stand-in under ``directory``."""
    args = list(args)
    for index, flag in enumerate(args[:-1]):
        if flag in PARSE_TIME_FILES:
            path = directory / flag.strip("-")
            path.write_text(PARSE_TIME_FILES[flag], encoding="utf-8")
            args[index + 1] = str(path)
    return args


def rbac_kinds(documents: list[dict]) -> set[str]:
    return {document["kind"] for document in documents} & (ROLE | CLUSTER_ROLE)


def rbac_namespaces(documents: list[dict]) -> set[str | None]:
    """The namespace each RBAC document names, None for the release's."""
    return {
        document["metadata"].get("namespace")
        for document in documents
        if document["kind"] in ROLE | CLUSTER_ROLE
    }


def named(entries: list[dict], name: str) -> dict:
    (entry,) = [entry for entry in entries if entry["name"] == name]
    return entry


def has_run(args: list[str], run: list[str]) -> bool:
    """Whether ``run`` appears in ``args`` as consecutive items."""
    return any(args[i : i + len(run)] == run for i in range(len(args) - len(run) + 1))


@needs_helm
@pytest.mark.parametrize("provider", sorted(PROVIDERS))
def test_each_provider_reaches_the_launcher_as_that_provider(provider):
    _, documents = render(*PROVIDERS[provider])
    args = router_container(documents)["args"]
    assert has_run(args, ["--discovery-provider", provider])
    # --service-discovery is the other spelling, which the launcher refuses beside it.
    assert "--service-discovery" not in args
    assert launcher_args(args).selected_discovery_provider() == provider


@needs_helm
def test_legacy_service_discovery_renders_the_arguments_it_always_has():
    _, documents = render(
        "router.serviceDiscovery.enabled=true",
        "router.serviceDiscovery.selector=app=sglang",
        "router.serviceDiscovery.port=8000",
        "router.serviceDiscovery.modelIdFrom=namespace",
    )
    args = router_container(documents)["args"]
    assert has_run(
        args,
        [
            "--service-discovery",
            "--selector",
            "app=sglang",
            "--service-discovery-port",
            "8000",
            "--service-discovery-namespace",
            "default",
            "--model-id-from",
            "namespace",
        ],
    )
    assert "--discovery-provider" not in args
    assert launcher_args(args).selected_discovery_provider() == "kubernetes"
    assert rbac_kinds(documents) == ROLE


@needs_helm
def test_kubernetes_provider_takes_the_service_discovery_settings():
    _, documents = render(
        *PROVIDERS["kubernetes"],
        "router.discovery.kubernetes.selector=app=sglang",
        "router.discovery.kubernetes.port=8000",
        "router.discovery.kubernetes.namespace=team-a",
        "router.discovery.kubernetes.modelIdFrom=label:model",
    )
    parsed = launcher_args(router_container(documents)["args"])
    assert parsed.selector == {"app": "sglang"}
    assert parsed.service_discovery_port == 8000
    assert parsed.service_discovery_namespace == "team-a"
    assert parsed.model_id_from == "label:model"
    assert rbac_kinds(documents) == ROLE
    assert rbac_namespaces(documents) == {"team-a"}


@needs_helm
@pytest.mark.parametrize(
    ("settings", "namespace"),
    [
        (("rbac.create=true",), None),
        (PROVIDERS["kubernetes"], None),
        ((*PROVIDERS["kubernetes"], "router.discovery.kubernetes.namespace=default"), None),
        ((*PROVIDERS["kubernetes"], "router.discovery.kubernetes.namespace=team-a"), "team-a"),
        (("router.serviceDiscovery.enabled=true",), None),
        (
            ("router.serviceDiscovery.enabled=true", "router.serviceDiscovery.namespace=team-a"),
            "team-a",
        ),
        (MESH, None),
    ],
    ids=[
        "rbac.create",
        "kubernetes",
        "kubernetes, release namespace",
        "kubernetes, team-a",
        "legacy",
        "legacy, team-a",
        "mesh",
    ],
)
def test_the_role_is_in_the_namespace_discovery_reads_pods_from(settings, namespace):
    """A Role grants nothing outside its own namespace, so it follows the
    namespace discovery watches; the binding's subject stays the release's
    service account."""
    _, documents = render(*settings)
    assert rbac_kinds(documents) == ROLE
    assert rbac_namespaces(documents) == {namespace}
    (binding,) = [d for d in documents if d["kind"] == "RoleBinding"]
    assert binding["subjects"][0]["namespace"] == "default"


@needs_helm
@pytest.mark.parametrize(
    "settings",
    [
        ("router.serviceDiscovery.enabled=true", "router.serviceDiscovery.clusterWide=true"),
        (*PROVIDERS["kubernetes"], "router.discovery.kubernetes.clusterWide=true"),
    ],
    ids=["legacy", "provider"],
)
def test_cluster_wide_kubernetes_discovery_watches_every_namespace_under_a_cluster_role(settings):
    _, documents = render(*settings)
    assert "--service-discovery-namespace" not in router_container(documents)["args"]
    assert rbac_kinds(documents) == CLUSTER_ROLE


@needs_helm
def test_file_provider_reads_its_manifest_from_the_mounted_config_map():
    _, documents = render(*PROVIDERS["file"], "router.discovery.file.configMap.key=fleet.json")
    pod = router_pod(documents)
    container = pod["spec"]["containers"][0]
    assert has_run(container["args"], ["--discovery-file", "/etc/smg/discovery/fleet.json"])
    # The whole ConfigMap, whose updates the kubelet projects (a subPath gets
    # none), and optional: the gateway waits for a manifest not there yet.
    assert named(pod["spec"]["volumes"], "discovery-manifest")["configMap"] == {
        "name": "smg-workers",
        "optional": True,
    }
    assert named(container["volumeMounts"], "discovery-manifest") == {
        "name": "discovery-manifest",
        "mountPath": "/etc/smg/discovery",
        "readOnly": True,
    }
    assert not rbac_kinds(documents)


@needs_helm
def test_file_provider_reads_a_manifest_path_without_a_config_map():
    _, documents = render(
        "router.discovery.provider=file", "router.discovery.file.path=/opt/smg/workers.json"
    )
    pod = router_pod(documents)
    assert has_run(
        pod["spec"]["containers"][0]["args"], ["--discovery-file", "/opt/smg/workers.json"]
    )
    assert "discovery-manifest" not in {volume["name"] for volume in pod["spec"]["volumes"]}


@needs_helm
def test_slurm_provider_passes_the_job_names_of_each_role_and_its_settings():
    _, documents = render(
        "router.disaggregation.mode=pd",
        "router.discovery.provider=slurm",
        "router.discovery.slurm.port=8000",
        "router.discovery.slurm.prefillJobNames={prefill-a,prefill-b}",
        "router.discovery.slurm.decodeJobNames={decode}",
        "router.discovery.slurm.bootstrapPort=8998",
        "router.discovery.slurm.user=svc-llm",
        "router.discovery.slurm.account=ml",
        "router.discovery.slurm.partition=gpu",
    )
    parsed = launcher_args(router_container(documents)["args"])
    assert parsed.slurm_prefill_job_name == ["prefill-a", "prefill-b"]
    assert parsed.slurm_decode_job_name == ["decode"]
    assert parsed.slurm_job_name == parsed.slurm_encode_job_name == []
    assert (parsed.slurm_port, parsed.slurm_bootstrap_port) == (8000, 8998)
    assert (parsed.slurm_user, parsed.slurm_account, parsed.slurm_partition) == (
        "svc-llm",
        "ml",
        "gpu",
    )
    assert not rbac_kinds(documents)


@needs_helm
def test_consul_provider_passes_its_settings_and_no_credential():
    _, documents = render(
        *PROVIDERS["consul"],
        "router.discovery.consul.address=https://consul.consul:8501",
        "router.discovery.consul.datacenter=dc1",
        "router.discovery.consul.token.existingSecret=consul-acl",
        "router.discovery.consul.tls.existingSecret=consul-tls",
    )
    args = router_container(documents)["args"]
    parsed = launcher_args(args)
    assert (parsed.consul_service, parsed.consul_address, parsed.consul_datacenter) == (
        "llm",
        "https://consul.consul:8501",
        "dc1",
    )
    assert not [arg for arg in args if "consul-acl" in arg or "consul-tls" in arg]
    assert not rbac_kinds(documents)


@needs_helm
def test_consul_token_and_tls_files_come_from_existing_secrets():
    _, documents = render(
        *PROVIDERS["consul"],
        "router.discovery.consul.token.existingSecret=consul-acl",
        "router.discovery.consul.token.secretKey=acl-token",
        "router.discovery.consul.tls.existingSecret=consul-tls",
        "router.discovery.consul.tls.secretKeys.clientCert=tls.crt",
        "router.discovery.consul.tls.secretKeys.clientKey=tls.key",
    )
    pod = router_pod(documents)
    container = pod["spec"]["containers"][0]
    env = router_env(pod)
    assert env["CONSUL_HTTP_TOKEN"]["valueFrom"]["secretKeyRef"] == {
        "name": "consul-acl",
        "key": "acl-token",
    }
    assert {name: env[name]["value"] for name in CONSUL_VARIABLES - {"CONSUL_HTTP_TOKEN"}} == {
        "CONSUL_CACERT": "/etc/smg/consul-tls/ca.crt",
        "CONSUL_CLIENT_CERT": "/etc/smg/consul-tls/client.crt",
        "CONSUL_CLIENT_KEY": "/etc/smg/consul-tls/client.key",
    }
    assert named(pod["spec"]["volumes"], "consul-tls")["secret"] == {
        "secretName": "consul-tls",
        "items": [
            {"key": "ca.crt", "path": "ca.crt"},
            {"key": "tls.crt", "path": "client.crt"},
            {"key": "tls.key", "path": "client.key"},
        ],
    }
    assert named(container["volumeMounts"], "consul-tls") == {
        "name": "consul-tls",
        "mountPath": "/etc/smg/consul-tls",
        "readOnly": True,
    }


@needs_helm
def test_consul_tls_with_a_ca_alone_names_no_client_certificate():
    _, documents = render(*PROVIDERS["consul"], "router.discovery.consul.tls.existingSecret=ca")
    env = router_env(router_pod(documents))
    assert env["CONSUL_CACERT"]["value"] == "/etc/smg/consul-tls/ca.crt"
    assert not {"CONSUL_CLIENT_CERT", "CONSUL_CLIENT_KEY", "CONSUL_HTTP_TOKEN"} & set(env)


@needs_helm
@pytest.mark.parametrize("provider", ["", "kubernetes", "file"])
def test_consul_secrets_are_wired_only_for_the_consul_provider(provider):
    settings = PROVIDERS.get(provider, ())
    _, documents = render(
        *settings,
        "router.discovery.consul.token.existingSecret=consul-acl",
        "router.discovery.consul.tls.existingSecret=consul-tls",
    )
    pod = router_pod(documents)
    assert not [name for name in router_env(pod) if name.startswith("CONSUL_")]
    assert "consul-tls" not in {volume["name"] for volume in pod["spec"]["volumes"]}


@needs_chart
@needs_rust_sources
def test_chart_consul_variables_are_the_ones_the_gateway_reads():
    text = HELPERS.read_text() + ROUTER_TEMPLATE.read_text()
    assert set(re.findall(r"\bCONSUL_[A-Z_]+\b", text)) == CONSUL_VARIABLES
    read = set(re.findall(r'\b(?:env|read)\("(CONSUL_[A-Z_]+)"\)', CONSUL_PROVIDER.read_text()))
    assert read >= CONSUL_VARIABLES, f"the gateway reads none of {sorted(CONSUL_VARIABLES - read)}"


@needs_helm
@pytest.mark.parametrize("provider", sorted(PROVIDERS))
def test_check_interval_reaches_the_selected_provider(provider):
    _, documents = render(*PROVIDERS[provider], "router.discovery.checkIntervalSecs=15")
    assert launcher_args(router_container(documents)["args"]).discovery_check_interval_secs == 15


@needs_helm
def test_check_interval_reaches_the_legacy_kubernetes_spelling():
    _, documents = render(
        "router.serviceDiscovery.enabled=true", "router.discovery.checkIntervalSecs=15"
    )
    parsed = launcher_args(router_container(documents)["args"])
    assert parsed.service_discovery
    assert parsed.discovery_check_interval_secs == 15


@needs_helm
def test_check_interval_without_a_provider_is_not_passed():
    """The gateway refuses the interval without a provider."""
    _, documents = render("router.discovery.checkIntervalSecs=15")
    assert "--discovery-check-interval-secs" not in router_container(documents)["args"]


RBAC_CASES = {
    "nothing": ((), set()),
    "rbac.create": (("rbac.create=true",), ROLE),
    "legacy kubernetes": (("router.serviceDiscovery.enabled=true",), ROLE),
    "kubernetes": (PROVIDERS["kubernetes"], ROLE),
    "file": (PROVIDERS["file"], set()),
    "slurm": (PROVIDERS["slurm"], set()),
    "consul": (PROVIDERS["consul"], set()),
    "mesh without peers": (MESH, ROLE),
    "mesh with peers": (MESH_PEERS, set()),
    "mesh with peers, consul": ((*MESH_PEERS, *PROVIDERS["consul"]), set()),
    "mesh with peers, file, rbac.create": (
        (*MESH_PEERS, *PROVIDERS["file"], "rbac.create=true"),
        ROLE,
    ),
}


@needs_helm
@pytest.mark.parametrize("case", list(RBAC_CASES))
def test_rbac_exists_for_what_reads_pods_through_the_kubernetes_api(case):
    settings, kinds = RBAC_CASES[case]
    _, documents = render(*settings)
    assert rbac_kinds(documents) == kinds


@needs_helm
def test_mesh_without_peer_urls_keeps_finding_its_peers_through_kubernetes():
    _, documents = render(*MESH)
    args = router_container(documents)["args"]
    assert has_run(
        args,
        [
            "--service-discovery",
            "--selector",
            "app.kubernetes.io/instance=smg",
            "app.kubernetes.io/component=worker",
            "--router-selector",
            "app.kubernetes.io/component=router",
            "app.kubernetes.io/instance=smg",
            "--service-discovery-namespace",
            "default",
        ],
    )
    assert "--discovery-provider" not in args


@needs_helm
def test_mesh_without_peer_urls_finds_the_routers_of_its_own_release():
    """The release is named apart from the chart, so the selector's
    instance is the release's name and not the chart's."""
    completed = helm_template(MESH, release="east")
    assert completed.returncode == 0, completed.stderr
    (router,) = [
        document
        for document in yaml.safe_load_all(completed.stdout)
        if document and document["kind"] == "StatefulSet"
    ]
    assert router["metadata"]["name"] == "east-smg-router"
    pod = router["spec"]["template"]
    # The release's own routers only, not another release's in the namespace.
    selector = launcher_args(pod["spec"]["containers"][0]["args"]).router_selector
    assert selector == {
        "app.kubernetes.io/component": "router",
        "app.kubernetes.io/instance": "east",
    }
    # Every router pod of the release carries what the selector names.
    assert selector.items() <= pod["metadata"]["labels"].items()


@needs_helm
def test_mesh_under_the_kubernetes_provider_adds_its_router_selector_to_it():
    _, documents = render(
        *MESH, *PROVIDERS["kubernetes"], "router.discovery.kubernetes.selector=app=sglang"
    )
    args = router_container(documents)["args"]
    assert "--service-discovery" not in args
    parsed = launcher_args(args)
    assert parsed.selected_discovery_provider() == "kubernetes"
    # The release's own routers only, not another release's in the namespace.
    assert parsed.router_selector == {
        "app.kubernetes.io/component": "router",
        "app.kubernetes.io/instance": "smg",
    }
    assert parsed.selector == {"app": "sglang"}
    assert parsed.service_discovery_namespace == "default"
    assert rbac_kinds(documents) == ROLE


@needs_helm
@pytest.mark.parametrize(
    "setting",
    [
        "router.discovery.kubernetes.clusterWide=true",
        "router.discovery.kubernetes.namespace=team-b",
    ],
)
def test_mesh_under_the_kubernetes_provider_must_watch_the_release_namespace(setting):
    error = render_error(*MESH, *PROVIDERS["kubernetes"], setting)
    assert "must watch the release namespace default" in error
    assert "set router.mesh.peerUrls" in error


@needs_helm
@pytest.mark.parametrize("provider", OTHER_PROVIDERS)
def test_mesh_without_peer_urls_under_another_provider_is_refused(provider):
    """The gateway finds mesh peers only inside Kubernetes worker discovery."""
    error = render_error(*MESH, *PROVIDERS[provider])
    assert f"with router.discovery.provider={provider}, set router.mesh.peerUrls" in error


@needs_helm
@pytest.mark.parametrize("provider", OTHER_PROVIDERS)
def test_mesh_with_peer_urls_runs_under_any_provider(provider):
    _, documents = render(*MESH_PEERS, *PROVIDERS[provider])
    args = router_container(documents)["args"]
    assert has_run(args, ["--mesh-peer-urls", "10.0.0.1:39527"])
    assert "--router-selector" not in args
    assert launcher_args(args).selected_discovery_provider() == provider


@needs_helm
@pytest.mark.parametrize("provider", sorted(PROVIDERS))
def test_legacy_service_discovery_beside_a_provider_is_refused(provider):
    error = render_error("router.serviceDiscovery.enabled=true", *PROVIDERS[provider])
    assert "router.serviceDiscovery.enabled is the legacy spelling" in error
    assert f"router.discovery.provider={provider}" in error


@needs_helm
@pytest.mark.parametrize(
    ("settings", "message"),
    [
        (("router.discovery.provider=file",), "router.discovery.file.configMap.name"),
        (
            ("router.discovery.provider=slurm", "router.discovery.slurm.jobNames={serve}"),
            "needs router.discovery.slurm.port",
        ),
        (
            ("router.discovery.provider=slurm", "router.discovery.slurm.port=8000"),
            "needs at least one job name",
        ),
        (("router.discovery.provider=consul",), "needs router.discovery.consul.service"),
        (
            (
                *PROVIDERS["consul"],
                "router.discovery.consul.tls.existingSecret=consul-tls",
                "router.discovery.consul.tls.secretKeys.clientCert=tls.crt",
            ),
            "set both or neither",
        ),
        (("router.discovery.provider=etcd",), "must be one of the following"),
    ],
    ids=["file", "slurm-port", "slurm-job", "consul-service", "consul-client-pair", "unknown"],
)
def test_a_provider_without_what_it_needs_is_refused(settings, message):
    assert message in render_error(*settings)


@needs_helm
@pytest.mark.parametrize("provider", sorted(PROVIDERS))
def test_a_provider_replaces_the_chart_workers_urls(provider):
    _, documents = render(*WORKER, *PROVIDERS[provider])
    assert "--worker-urls" not in router_container(documents)["args"]


@needs_helm
def test_chart_workers_without_discovery_are_passed_as_worker_urls():
    _, documents = render(*WORKER)
    assert has_run(
        router_container(documents)["args"], ["--worker-urls", "http://smg-worker-llama:8000"]
    )


def gateway_api_rust_flags() -> dict[str, bool]:
    """Map each ``--gateway-*`` flag in ``GatewayApiArgs`` to whether it takes a value."""
    text = GATEWAY_API_CONFIG.read_text()
    match = re.search(r"pub struct GatewayApiArgs \{(.*?)\n\}", text, re.DOTALL)
    assert match is not None, f"GatewayApiArgs struct not found in {GATEWAY_API_CONFIG}"
    flags: dict[str, bool] = {}
    pattern = re.compile(
        r'#\[arg\([^)]*long\s*=\s*"([^"]+)"[^)]*\)\]\s*pub\s+\w+\s*:\s*([^,\n]+)',
        re.DOTALL,
    )
    for flag_name, field_type in pattern.findall(match.group(1)):
        flags[f"--{flag_name}"] = field_type.strip() != "bool"
    assert flags, f"no #[arg(long = ...)] flags found in {GATEWAY_API_CONFIG}"
    return flags


def strip_rust_gateway_api_args(args: list[str]) -> tuple[list[str], list[str]]:
    """Strip and validate Rust-only ``--gateway-*`` flags against ``GatewayApiArgs``."""
    known = gateway_api_rust_flags()
    remaining: list[str] = []
    matched: list[str] = []
    idx = 0
    while idx < len(args):
        token = args[idx]
        flag, has_eq, value = token.partition("=")
        if flag.startswith("--gateway-"):
            assert flag in known, f"unknown Gateway API flag: {flag}"
            takes_value = known[flag]
            if takes_value:
                if has_eq:
                    assert value, f"{flag} requires a non-empty value"
                else:
                    has_next = idx + 1 < len(args) and not args[idx + 1].startswith("-")
                    assert has_next, f"{flag} requires a value"
                    idx += 1
            else:
                assert not has_eq, f"boolean flag {flag} does not accept '='"
            matched.append(flag)
        else:
            remaining.append(token)
        idx += 1
    return remaining, matched


@needs_helm
@pytest.mark.parametrize("example", EXAMPLES, ids=[example.name for example in EXAMPLES])
def test_every_example_renders_arguments_the_launcher_parses(example, tmp_path):
    _, documents = render(files=(example,))
    args = with_readable_files(router_container(documents)["args"], tmp_path)
    if example.name in RUST_GATEWAY_API_EXAMPLES:
        if not (REPO / "Cargo.toml").exists():
            pytest.skip("Rust sources are not in this checkout")
        args, gw_flags = strip_rust_gateway_api_args(args)
        assert "--gateway-api" in gw_flags
    launcher_args(args)


@needs_chart
@needs_rust_sources
def test_gateway_api_example_flags_match_rust_cli():
    """Gateway API example extraArgs match the Rust ``GatewayApiArgs`` CLI."""
    for name in sorted(RUST_GATEWAY_API_EXAMPLES):
        values = yaml.safe_load((CHART / "examples" / name).read_text())
        extra_args = values["router"]["extraArgs"]
        remaining, gw_flags = strip_rust_gateway_api_args(extra_args)
        assert not remaining, f"unexpected non-Gateway-API extraArgs in {name}: {remaining}"
        assert "--gateway-api" in gw_flags
        assert "--gateway-name" in gw_flags
        assert "--gateway-lease-name" in gw_flags


def launcher_policies() -> list[str]:
    """The launcher's ``--policy`` choices, read from its own parser."""
    parser = argparse.ArgumentParser(allow_abbrev=False)
    RouterArgs.add_cli_args(parser)
    choices = parser._option_string_actions["--policy"].choices
    assert choices is not None, "the launcher's --policy option holds no choices"
    return list(choices)


@needs_chart
def test_the_schema_admits_the_policies_the_launcher_takes():
    """``router.policy`` is rendered as the launcher's ``--policy``, so the
    schema's enum is that option's choices: no fewer (a policy the gateway
    runs could not be deployed through the value) and no more (helm would
    render a pod whose launcher exits at argparse)."""
    schema = json.loads(SCHEMA.read_text())
    policy = schema["properties"]["router"]["properties"]["policy"]
    assert policy["enum"] == launcher_policies(), (
        "values.schema.json's router.policy enum differs from the launcher's --policy choices"
    )


@needs_helm
@pytest.mark.parametrize("policy", launcher_policies())
def test_every_launcher_policy_renders_and_reaches_the_launcher(policy):
    _, documents = render(f"router.policy={policy}")
    args = router_container(documents)["args"]
    assert has_run(args, ["--policy", policy]), f"the chart did not pass --policy {policy}"
    assert launcher_args(args).policy == policy


@needs_helm
def test_a_policy_the_launcher_does_not_take_is_refused_by_the_schema():
    """The schema refuses a name at render time, where the launcher would."""
    assert "router.policy must be one of the following" in render_error("router.policy=fastest")


@needs_helm
def test_the_default_values_render_the_arguments_in_order():
    """Keep the default arguments in order so an upgrade does not roll the pods."""
    _, documents = render()
    expected = """
        --host 0.0.0.0
        --port 30000
        --policy cache_aware
        --cache-threshold 0.3
        --balance-abs-threshold 64
        --balance-rel-threshold 1.5
        --eviction-interval-secs 120
        --max-tree-size 67108864
        --block-size 16
        --max-payload-size 536870912
        --request-timeout-secs 1800
        --mm-turbojpeg require
        --shutdown-grace-period-secs 180
        --max-concurrent-requests -1
        --queue-size 100
        --queue-timeout-secs 60
        --retry-max-retries 5
        --retry-initial-backoff-ms 50
        --retry-max-backoff-ms 30000
        --retry-backoff-multiplier 1.5
        --retry-jitter-factor 0.2
        --cb-failure-threshold 10
        --cb-success-threshold 3
        --cb-timeout-duration-secs 60
        --cb-window-duration-secs 120
        --health-failure-threshold 3
        --health-success-threshold 2
        --health-check-timeout-secs 5
        --health-check-interval-secs 60
        --health-check-endpoint /health
        --prometheus-port 29000
        --log-level info
    """.split()
    assert router_container(documents)["args"] == expected


# Tags of digits alone, two workers whose tags are filled in as written, and
# Grand Central's switch with the spec document the chart refuses it
# without.
DIGIT_TAGS = ("1.16", "1.10", "20261115")
WORKERS = (
    "workers:\n"
    "  - name: one\n    engine: vllm\n    model: m\n    image:\n      tag: {}\n"
    "  - name: two\n    engine: vllm\n    model: m\n    image:\n      tag: {}\n"
)
CONTROLLER_ON = ("grandCentral.enabled=true", "grandCentral.spec.apiVersion=smg.policy/v1")


def images(documents: list[dict]) -> set[str]:
    """Every image the render's pod templates name."""
    return {
        container["image"]
        for document in documents
        if document["kind"] in ("Deployment", "StatefulSet")
        for container in document["spec"]["template"]["spec"]["containers"]
    }


@needs_helm
def test_an_image_tag_written_as_a_number_is_refused_under_its_name(tmp_path):
    """A tag is text. YAML reads an unquoted tag of digits as a number, and no
    template prints a number as written: 1.10 is read as 1.1. The image name
    was rendered with a formatting error in the tag's place, and helm exited
    0. The schema refuses such a tag under the value's name: the router's and
    a worker's, with Grand Central on or off, from a values file or
    from ``--set``."""
    values = tmp_path / "values.yaml"
    for written in DIGIT_TAGS:
        values.write_text(f"global:\n  image:\n    tag: {written}\n")
        for switch in ((), CONTROLLER_ON):
            assert "global.image.tag: Invalid type" in render_error(*switch, files=(values,))
        # Every worker's tag, not the first alone.
        for at, tags in enumerate(((written, '"0.31"'), ('"0.31"', written))):
            values.write_text(WORKERS.format(*tags))
            assert f"workers.{at}.image.tag: Invalid type" in render_error(files=(values,))
    assert "global.image.tag: Invalid type" in render_error("global.image.tag=20261115")


@needs_helm
def test_a_tag_of_digits_quoted_names_the_image(tmp_path):
    """Quoted, a tag of digits alone is the text written: the router's image
    and the version label carry it, a worker's image carries its own, and a
    worker that names none takes the router's. A ``null`` tag is the default:
    the chart's own version."""
    values = tmp_path / "values.yaml"
    workers = WORKERS.format('"0.31"', "null")
    for written in DIGIT_TAGS:
        values.write_text(f'global:\n  image:\n    tag: "{written}"\n{workers}')
        for switch in ((), CONTROLLER_ON):
            _, documents = render(*switch, files=(values,))
            assert router_container(documents)["image"] == f"docker.io/lightseekorg/smg:{written}"
            engines = {image for image in images(documents) if image.startswith("ghcr.io/")}
            assert engines == {"ghcr.io/smg-project/smg:0.31", f"ghcr.io/smg-project/smg:{written}"}
            labels = [document["metadata"].get("labels", {}) for document in documents]
            versions = {found.get("app.kubernetes.io/version") for found in labels}
            assert versions - {None} == {written}
    values.write_text(f"global:\n  image:\n    tag: null\n{WORKERS.format('null', 'null')}")
    _, documents = render(files=(values,))
    version = yaml.safe_load((CHART / "Chart.yaml").read_text())["appVersion"]
    assert images(documents) == {
        f"docker.io/lightseekorg/smg:{version}",
        f"ghcr.io/smg-project/smg:{version}",
    }


def worker_pods(documents: list[dict]) -> dict[str, dict]:
    """Every worker Deployment's pod spec, by worker name."""
    return {
        document["metadata"]["labels"]["smg.lightseek.org/worker"]: document["spec"]["template"][
            "spec"
        ]
        for document in documents
        if document["kind"] == "Deployment"
        and document["metadata"].get("labels", {}).get("app.kubernetes.io/component") == "worker"
    }


@needs_helm
def test_a_worker_pod_gets_a_termination_grace_that_covers_the_servicer_drain(tmp_path):
    """A worker's Rust servicer drains in-flight streams for up to 30 s on
    SIGTERM, then stops its server and terminates the engine: 70 s, past
    Kubernetes' default grace of 30 s. A worker pod gets 90 s unless the entry
    names its own, 0 included."""
    values = tmp_path / "values.yaml"
    values.write_text(
        WORKERS.format('"0.31"', '"0.31"')
        + "    terminationGracePeriodSeconds: 0\n"
        + "  - name: three\n    engine: sglang\n    model: m\n"
        + "    terminationGracePeriodSeconds: 300\n"
    )
    _, documents = render(files=(values,))
    graces = {
        name: pod.get("terminationGracePeriodSeconds")
        for name, pod in worker_pods(documents).items()
    }
    assert graces == {"one": 90, "two": 0, "three": 300}


@needs_helm
@pytest.mark.parametrize("written", ['"90s"', '"90"', "90.5", "-1"])
def test_a_termination_grace_that_is_not_whole_seconds_is_refused_by_the_schema(tmp_path, written):
    """The template reads the grace through ``int``, which turns ``"90s"`` into
    0: a pod with no grace at all, its streams cut on SIGTERM. The schema
    refuses a string, a fraction and a negative value under the entry's name
    (helm 3.18 moved to a JSON pointer for it); ``null`` is the default."""
    values = tmp_path / "values.yaml"
    values.write_text(
        WORKERS.format('"0.31"', '"0.31"') + f"    terminationGracePeriodSeconds: {written}\n"
    )
    error = render_error(files=(values,))
    assert any(
        name in error
        for name in (
            "workers.1.terminationGracePeriodSeconds",
            "/workers/1/terminationGracePeriodSeconds",
        )
    ), error
    values.write_text(
        WORKERS.format('"0.31"', '"0.31"') + "    terminationGracePeriodSeconds: null\n"
    )
    _, documents = render(files=(values,))
    assert worker_pods(documents)["two"]["terminationGracePeriodSeconds"] == 90


@needs_helm
@pytest.mark.parametrize("value", [-1, 0, 4096])
def test_the_concurrency_bound_value_reaches_the_launcher_as_given(value):
    """``router.maxConcurrentRequests`` is passed through as the launcher's
    ``--max-concurrent-requests``, sentinels included: the gateway reads -1 as
    the host-derived bound and 0 as no bound."""
    _, documents = render(f"router.maxConcurrentRequests={value}")
    assert launcher_args(router_container(documents)["args"]).max_concurrent_requests == value


@needs_chart
def test_the_schema_says_what_the_concurrency_sentinels_do():
    """The schema describes the key with the gateway's rule for -1 and 0,
    where the values comment used to say -1 meant unlimited."""
    schema = json.loads(SCHEMA.read_text())
    router = schema["properties"]["router"]["properties"]
    description = router["maxConcurrentRequests"]["description"]
    assert "-1 derives the bound from the host" in description, description
    assert "0 lifts the bound" in description, description


@needs_helm
def test_the_default_render_requires_the_native_jpeg_decoder():
    """The default deployment passes ``--mm-turbojpeg require``: a gateway whose
    image lacks libjpeg-turbo refuses to start, where the launcher's own default
    decodes JPEGs with the pure-Rust fallback and only says so in a log line."""
    _, documents = render()
    assert launcher_args(router_container(documents)["args"]).mm_turbojpeg == "require"


@needs_helm
def test_the_turbojpeg_policy_reaches_the_launcher_as_given():
    """``router.mmTurbojpeg: prefer`` is the fallback-tolerant setting a custom
    image without the library needs."""
    _, documents = render("router.mmTurbojpeg=prefer")
    assert launcher_args(router_container(documents)["args"]).mm_turbojpeg == "prefer"


@needs_helm
def test_a_turbojpeg_policy_outside_the_two_names_is_refused_by_the_schema():
    assert "router.mmTurbojpeg must be one of the following" in render_error(
        "router.mmTurbojpeg=never"
    )


# The address a router under this release's own controller is given: the
# controller's Service, on the port of its gateways' listener.
CONTROLLER_ADDRESS = "smg-grand-central:30100"


@needs_helm
def test_a_controllers_address_puts_the_router_under_it():
    """``router.grandCentralAddress`` is passed as the launcher's
    ``--grand-central-address``, with ``--grand-central on``: the gateway
    refuses the address without the switch, and the chart has no other value
    for it. The launcher reads both as given."""
    _, documents = render(f"router.grandCentralAddress={CONTROLLER_ADDRESS}")
    args = router_container(documents)["args"]
    at = args.index("--grand-central")
    assert args[at : at + 4] == [
        "--grand-central",
        "on",
        "--grand-central-address",
        CONTROLLER_ADDRESS,
    ]
    parsed = launcher_args(args)
    assert (parsed.grand_central, parsed.grand_central_address) == ("on", CONTROLLER_ADDRESS)


@needs_helm
@pytest.mark.parametrize(
    "settings", [(), ("router.grandCentralAddress=",), ("router.grandCentralAddress=null",)]
)
def test_without_a_controllers_address_the_router_is_passed_neither_flag(settings):
    """No address, an empty one and a null each leave the router on its own:
    neither flag is rendered, and the launcher keeps its own defaults."""
    _, documents = render(*settings)
    args = router_container(documents)["args"]
    assert not {"--grand-central", "--grand-central-address"} & set(args)
    parsed = launcher_args(args)
    assert (parsed.grand_central, parsed.grand_central_address) == ("off", None)


@needs_helm
@pytest.mark.parametrize("word", ["on", "off"])
def test_a_switch_in_the_extra_arguments_beats_the_charts_own(word):
    """``router.extraArgs`` stand behind the chart's own arguments, and the
    launcher takes a flag's last value: the switch passed there beside the
    address is rendered twice, and the launcher reads the extra one."""
    _, documents = render(
        f"router.grandCentralAddress={CONTROLLER_ADDRESS}",
        f"router.extraArgs={{--grand-central,{word}}}",
    )
    args = router_container(documents)["args"]
    assert args.count("--grand-central") == 2
    parsed = launcher_args(args)
    assert (parsed.grand_central, parsed.grand_central_address) == (word, CONTROLLER_ADDRESS)


@needs_helm
def test_the_address_names_the_service_the_chart_renders_for_the_controller():
    """The address the chart's pages give for the release's own controller is
    the controller's Service and the port of its gateways' listener."""
    _, documents = render(*CONTROLLER_ON)
    (service,) = [
        document
        for document in documents
        if document["kind"] == "Service" and document["metadata"]["name"] == "smg-grand-central"
    ]
    (port,) = [port["port"] for port in service["spec"]["ports"] if port["name"] == "grpc"]
    assert f"{service['metadata']['name']}:{port}" == CONTROLLER_ADDRESS


# The file the router pod mounts the root of its controller's certificate as.
CONTROLLER_ROOT = "/etc/smg/grand-central-ca/ca.crt"


@needs_helm
def test_a_secrets_key_is_mounted_as_the_root_of_the_controllers_certificate():
    """``router.grandCentralCaCert`` names an existing Secret and its key:
    the router pod mounts that one key read-only, under the file name the
    chart passes as ``--grand-central-ca-cert-path`` behind the address. The
    launcher reads the path as given."""
    _, documents = render(
        f"router.grandCentralAddress={CONTROLLER_ADDRESS}",
        "router.grandCentralCaCert.existingSecret=controller-ca",
        "router.grandCentralCaCert.secretKey=root.pem",
    )
    pod = router_pod(documents)
    container = pod["spec"]["containers"][0]
    args = container["args"]
    at = args.index("--grand-central-address")
    assert args[at : at + 4] == [
        "--grand-central-address",
        CONTROLLER_ADDRESS,
        "--grand-central-ca-cert-path",
        CONTROLLER_ROOT,
    ]
    assert launcher_args(args).grand_central_ca_cert_path == CONTROLLER_ROOT
    assert named(pod["spec"]["volumes"], "grand-central-ca")["secret"] == {
        "secretName": "controller-ca",
        "items": [{"key": "root.pem", "path": "ca.crt"}],
    }
    assert named(container["volumeMounts"], "grand-central-ca") == {
        "name": "grand-central-ca",
        "mountPath": "/etc/smg/grand-central-ca",
        "readOnly": True,
    }


@needs_helm
@pytest.mark.parametrize("key", [(), ("router.grandCentralCaCert.secretKey=null",)])
def test_the_roots_key_is_ca_crt_where_none_is_named(key):
    """The key is ``ca.crt`` where the values name none, and where the value
    is absent: an upgrade that reuses an older release's values and names
    the Secret alone leaves it so, as the null does here."""
    _, documents = render(
        f"router.grandCentralAddress={CONTROLLER_ADDRESS}",
        "router.grandCentralCaCert.existingSecret=controller-ca",
        *key,
    )
    volume = named(router_pod(documents)["spec"]["volumes"], "grand-central-ca")
    assert volume["secret"]["items"] == [{"key": "ca.crt", "path": "ca.crt"}]


@needs_helm
def test_a_secret_and_a_key_that_read_as_numbers_stay_strings(tmp_path):
    """The pod names the Secret and its key as strings, also where each
    reads as a number: the cluster refuses a number in either place."""
    values = tmp_path / "values.yaml"
    values.write_text(
        "router:\n"
        f'  grandCentralAddress: "{CONTROLLER_ADDRESS}"\n'
        "  grandCentralCaCert:\n"
        '    existingSecret: "123"\n'
        '    secretKey: "456"\n'
    )
    _, documents = render(files=(values,))
    volume = named(router_pod(documents)["spec"]["volumes"], "grand-central-ca")
    assert volume["secret"] == {
        "secretName": "123",
        "items": [{"key": "456", "path": "ca.crt"}],
    }


@needs_helm
def test_a_key_the_roots_block_does_not_know_is_refused_by_the_schema():
    """A misspelled key of the block would render no root and leave the dial
    in clear: the schema refuses it at render, by the key's name."""
    error = render_error(
        f"router.grandCentralAddress={CONTROLLER_ADDRESS}",
        "router.grandCentralCaCert.existingSecretName=controller-ca",
    )
    assert "existingSecretName" in error


@needs_helm
@pytest.mark.parametrize(
    "settings",
    [
        (),
        ("router.grandCentralCaCert.existingSecret=",),
        ("router.grandCentralCaCert=null",),
    ],
)
def test_without_a_root_the_router_dials_its_controller_as_before(settings):
    """No Secret, an empty name and a null value each leave the dial plain:
    under a controller's address the router is passed no root and mounts
    none, and the launcher keeps its own default."""
    _, documents = render(f"router.grandCentralAddress={CONTROLLER_ADDRESS}", *settings)
    pod = router_pod(documents)
    container = pod["spec"]["containers"][0]
    assert "--grand-central-ca-cert-path" not in container["args"]
    assert launcher_args(container["args"]).grand_central_ca_cert_path is None
    assert "grand-central-ca" not in {volume["name"] for volume in pod["spec"]["volumes"]}
    assert "grand-central-ca" not in {mount["name"] for mount in container["volumeMounts"]}


@needs_helm
@pytest.mark.parametrize(
    ("settings", "message"),
    [
        (
            ("router.grandCentralCaCert.existingSecret=controller-ca",),
            "needs router.grandCentralAddress",
        ),
        (
            (
                f"router.grandCentralAddress={CONTROLLER_ADDRESS}",
                "router.grandCentralCaCert.existingSecret=controller-ca",
                "router.grandCentralCaCert.secretKey=",
            ),
            "needs router.grandCentralCaCert.secretKey",
        ),
    ],
)
def test_a_root_the_gateway_would_refuse_is_refused_at_render(settings, message):
    """The gateway refuses a root with no controller's address at its start,
    and a Secret named with an empty key mounts no file: the chart refuses
    each at render, by the value's name."""
    assert message in render_error(*settings)


# A policy spec for the router's own engine, one profile that picks at
# random, as --set pairs; and the file the router is passed it as.
ROUTER_SPEC = {"apiVersion": "smg.policy/v1", "profiles": {"default": {"pick": "random"}}}
ROUTER_SPEC_ON = (
    "router.policySpec.apiVersion=smg.policy/v1",
    "router.policySpec.profiles.default.pick=random",
)
ROUTER_SPEC_FILE = "/etc/smg/policy-spec/spec.yaml"
# Each routing value a policy spec replaces, with settings that move it off
# the chart's default.
REPLACED_VALUES = {
    "router.policy": ("router.policy=round_robin",),
    "router.cacheThreshold": ("router.cacheThreshold=0.5",),
    "router.balanceAbsThreshold": ("router.balanceAbsThreshold=32",),
    "router.balanceRelThreshold": ("router.balanceRelThreshold=2",),
    "router.evictionIntervalSecs": ("router.evictionIntervalSecs=60",),
    "router.maxTreeSize": ("router.maxTreeSize=1024",),
    "router.blockSize": ("router.blockSize=32",),
    "router.disaggregation.prefillPolicy": (
        "router.disaggregation.mode=pd",
        "router.disaggregation.prefillPolicy=random",
    ),
    "router.disaggregation.decodePolicy": (
        "router.disaggregation.mode=pd",
        "router.disaggregation.decodePolicy=random",
    ),
    "router.disaggregation.encodePolicy": (
        "router.disaggregation.mode=epd",
        "router.disaggregation.encodePolicy=random",
    ),
}


@needs_helm
def test_a_policy_spec_is_mounted_and_passed_in_place_of_the_routing_flags():
    """``router.policySpec`` reaches the router as a mounted file, with Grand Central on."""
    _, documents = render(*ROUTER_SPEC_ON)
    (config_map,) = [
        document
        for document in documents
        if document["kind"] == "ConfigMap"
        and document["metadata"]["name"] == "smg-router-policy-spec"
    ]
    assert yaml.safe_load(config_map["data"]["spec.yaml"]) == ROUTER_SPEC
    pod = router_pod(documents)
    container = pod["spec"]["containers"][0]
    assert named(pod["spec"]["volumes"], "policy-spec")["configMap"] == {
        "name": "smg-router-policy-spec"
    }
    assert named(container["volumeMounts"], "policy-spec") == {
        "name": "policy-spec",
        "mountPath": "/etc/smg/policy-spec",
        "readOnly": True,
    }
    args = container["args"]
    assert has_run(args, ["--grand-central", "on"])
    assert has_run(args, ["--policy-spec", ROUTER_SPEC_FILE])
    replaced_flags = {"--" + name.replace("_", "-") for name in router_args.DOCUMENT_REPLACES}
    assert not replaced_flags & set(args)
    parsed = launcher_args(args)
    assert (parsed.grand_central, parsed.policy_spec) == ("on", ROUTER_SPEC_FILE)
    assert parsed.options_a_document_replaces() == []
    # The gateway alone watches the file, so an edit moves no pod.
    assert "checksum/policy-spec" not in (pod["metadata"]["annotations"] or {})


@needs_helm
def test_a_policy_spec_beside_a_controllers_address_turns_grand_central_on_once():
    """The address and the spec share one ``--grand-central on``."""
    _, documents = render(f"router.grandCentralAddress={CONTROLLER_ADDRESS}", *ROUTER_SPEC_ON)
    args = router_container(documents)["args"]
    assert args.count("--grand-central") == 1
    parsed = launcher_args(args)
    assert (parsed.grand_central, parsed.grand_central_address, parsed.policy_spec) == (
        "on",
        CONTROLLER_ADDRESS,
        ROUTER_SPEC_FILE,
    )


def shortest_cut(flag: str) -> str:
    """The shortest prefix of ``flag`` the image's launcher reads as that flag alone."""
    parser = argparse.ArgumentParser()
    RouterArgs.add_cli_args(parser)
    others = [name for name in parser._option_string_actions if name != flag]
    return next(
        flag[:length]
        for length in range(len("--") + 1, len(flag) + 1)
        if not any(other.startswith(flag[:length]) for other in others)
    )


ADDRESS_FLAG_CUT = shortest_cut("--grand-central-address")

# Each way of giving the router a controller's address, and whether the router
# then runs under a controller; None where the launcher refuses the arguments.
CONTROLLER_ADDRESS_GIVEN = {
    "no address": ((), False),
    "router.grandCentralAddress": ((f"router.grandCentralAddress={CONTROLLER_ADDRESS}",), True),
    "extraArgs, value next": (
        (f"router.extraArgs={{--grand-central-address,{CONTROLLER_ADDRESS}}}",),
        True,
    ),
    "extraArgs, value after =": (
        (f"router.extraArgs={{--grand-central-address={CONTROLLER_ADDRESS}}}",),
        True,
    ),
    "extraArgs, flag cut short": (
        (f"router.extraArgs={{{ADDRESS_FLAG_CUT}={CONTROLLER_ADDRESS}}}",),
        True,
    ),
    "extraArgs, flag cut shorter than the launcher takes": (
        (f"router.extraArgs={{{ADDRESS_FLAG_CUT[:-1]}={CONTROLLER_ADDRESS}}}",),
        None,
    ),
    "extraArgs, the switch alone": (("router.extraArgs={--grand-central,on}",), False),
}


@needs_helm
@pytest.mark.parametrize("given", sorted(CONTROLLER_ADDRESS_GIVEN))
def test_a_policy_spec_edit_rolls_the_pods_exactly_when_the_router_is_under_a_controller(given):
    """Under a controller the gateway watches no spec file, so the pod carries its checksum."""
    settings, under_a_controller = CONTROLLER_ADDRESS_GIVEN[given]
    _, documents = render(*settings, *ROUTER_SPEC_ON)
    pod = router_pod(documents)
    # The image's launcher takes a flag cut short, which launcher_args does not.
    parser = argparse.ArgumentParser()
    RouterArgs.add_cli_args(parser)
    args = pod["spec"]["containers"][0]["args"]
    if under_a_controller is None:
        with pytest.raises(SystemExit):
            parser.parse_args(args)
    else:
        parsed = parser.parse_args(args)
        assert (parsed.grand_central_address is not None) == under_a_controller
    annotations = pod["metadata"]["annotations"] or {}
    if not under_a_controller:
        assert "checksum/policy-spec" not in annotations
        return
    checksum = annotations["checksum/policy-spec"]
    assert re.fullmatch(r"[0-9a-f]{64}", checksum)
    _, edited = render(
        *settings, *ROUTER_SPEC_ON, "router.policySpec.profiles.default.pick=round-robin"
    )
    assert router_pod(edited)["metadata"]["annotations"]["checksum/policy-spec"] != checksum


@needs_helm
@pytest.mark.parametrize("value", sorted(REPLACED_VALUES))
def test_a_routing_value_a_policy_spec_replaces_is_refused_beside_it_by_name(value):
    """The gateway refuses each replaced flag beside a spec, so the chart refuses its value."""
    error = render_error(*ROUTER_SPEC_ON, *REPLACED_VALUES[value])
    assert f"{value} set beside router.policySpec" in error


@needs_helm
@pytest.mark.parametrize(
    "setting",
    ["router.policy=cache_aware", "router.cacheThreshold=0.3", "router.maxTreeSize=67108864"],
)
def test_a_routing_value_written_at_its_default_stands_beside_a_policy_spec(setting):
    """A value set to the chart's default is not refused, as text or as a number."""
    _, documents = render(*ROUTER_SPEC_ON, setting)
    assert has_run(router_container(documents)["args"], ["--policy-spec", ROUTER_SPEC_FILE])


@needs_helm
@pytest.mark.parametrize("settings", [(), ("router.policySpec=null",)])
def test_without_a_policy_spec_the_router_mounts_none_and_keeps_its_routing_flags(settings):
    """No spec and a null each render the routing flags and no ConfigMap, mount or switch."""
    _, documents = render(*settings)
    pod = router_pod(documents)
    args = pod["spec"]["containers"][0]["args"]
    assert has_run(args, ["--policy", "cache_aware"])
    assert not {"--grand-central", "--policy-spec"} & set(args)
    assert "policy-spec" not in {volume["name"] for volume in pod["spec"]["volumes"]}
    assert not [document for document in documents if document["kind"] == "ConfigMap"]


@needs_helm
def test_a_policy_spec_that_is_no_map_is_refused_by_the_schema():
    assert "router.policySpec: Invalid type" in render_error("router.policySpec=random")


@needs_helm
@pytest.mark.parametrize("value", ["queueTimeoutSecs", "port", "policy", "blockSize"])
def test_a_null_router_value_with_no_policy_spec_renders_as_it_did_before(value):
    """The router's arguments are read for a controller's address only beside a document."""
    _, documents = render(f"router.{value}=null")
    assert router_pod(documents)["spec"]["containers"][0]["args"]


@needs_helm
@pytest.mark.parametrize("written", ["false", "0", '""', "[]", '"apiVersion: smg.policy/v1"'])
def test_a_policy_spec_that_is_no_map_is_refused_as_written(written, tmp_path):
    """With the schema's check skipped, one that reads as empty is not taken for no document."""
    values = tmp_path / "values.yaml"
    values.write_text(f"router:\n  policySpec: {written}\n")
    refused = render_error(files=(values,), skip_schema=True)
    assert f"router.policySpec is {written}: the policy spec document as a map" in refused


@needs_helm
@pytest.mark.parametrize("settle", [None, 0, 5, 30])
def test_shutdown_settle_window(settle):
    """Omit the optional window by default and preserve explicit values, including zero."""
    settings = () if settle is None else (f"router.shutdownSettleSeconds={settle}",)
    _, documents = render(*settings)
    args = router_pod(documents)["spec"]["containers"][0]["args"]
    flag = "--shutdown-settle-secs"
    if settle is None:
        assert flag not in args
    else:
        assert args[args.index(flag) + 1] == str(settle)


def worker_container(documents: list[dict], name: str) -> dict:
    """The engine container of the chart worker ``name``."""
    (deployment,) = [
        document
        for document in documents
        if document["kind"] == "Deployment" and document["metadata"]["name"] == f"smg-worker-{name}"
    ]
    return deployment["spec"]["template"]["spec"]["containers"][0]


GRPC_WORKER_FORMS = {
    # (engine, the port value given, the serving port the probe must name)
    "vllm-default-port": ("vllm", None, 8000),
    "sglang-default-port": ("sglang", None, 30000),
    "vllm-explicit-port": ("vllm", 9100, 9100),
    "sglang-explicit-port": ("sglang", 9200, 9200),
}


@needs_helm
@pytest.mark.parametrize("form", sorted(GRPC_WORKER_FORMS))
def test_a_grpc_worker_startup_probe_names_its_serving_port_as_an_integer(form):
    """The gRPC probe takes a port number, never a name or a string: an edit that
    quotes it or names it passes ``helm lint`` and fails only on the cluster."""
    engine, port, serving = GRPC_WORKER_FORMS[form]
    settings = [
        "workers[0].name=engine",
        f"workers[0].engine={engine}",
        "workers[0].model=org/model",
        "workers[0].image.tag=tag",
        "workers[0].connectionMode=grpc",
    ]
    if port is not None:
        settings.append(f"workers[0].port={port}")
    container = worker_container(render(*settings)[1], "engine")
    probe = container["startupProbe"]
    assert "httpGet" not in probe
    assert type(probe["grpc"]["port"]) is int
    assert probe["grpc"]["port"] == serving
    assert named(container["ports"], "serve")["containerPort"] == serving


@needs_helm
def test_an_http_worker_renders_no_grpc_probe():
    container = worker_container(render(*WORKER)[1], "llama")
    probe = container["startupProbe"]
    assert "grpc" not in probe
    assert probe["httpGet"] == {"path": "/health", "port": "serve"}


ROLE_FLAGS = {
    "--pd-disaggregation",
    "--epd-disaggregation",
    "--prefill-policy",
    "--decode-policy",
    "--encode-policy",
    "--prefill",
    "--decode",
    "--encode",
    "--prefill-selector",
    "--decode-selector",
    "--encode-selector",
}


@needs_chart
def test_the_chart_renders_every_role_flag_the_launcher_takes():
    """The eleven role flags of disaggregated serving are typed values, not
    raw ``extraArgs`` strings."""
    assert ROLE_FLAGS <= router_args_flags()


@needs_helm
def test_a_regular_fleet_renders_no_role_flag():
    args = router_container(render()[1])["args"]
    assert not ROLE_FLAGS & set(args), sorted(ROLE_FLAGS & set(args))


@needs_helm
def test_the_prefill_role_renders_its_mode_policy_and_workers():
    _, documents = render(
        "router.disaggregation.mode=pd",
        "router.disaggregation.prefillPolicy=bucket",
        "router.disaggregation.prefill[0].url=http://prefill-0:8000",
        "router.disaggregation.prefill[0].bootstrapPort=8998",
        "router.disaggregation.prefill[1].url=http://prefill-1:8000",
    )
    parsed = launcher_args(router_container(documents)["args"])
    assert parsed.pd_disaggregation is True and parsed.epd_disaggregation is False
    assert parsed.prefill_policy == "bucket"
    assert parsed.prefill_urls == [("http://prefill-0:8000", 8998), ("http://prefill-1:8000", None)]


@needs_helm
def test_the_decode_role_renders_its_policy_and_workers():
    _, documents = render(
        "router.disaggregation.mode=pd",
        "router.disaggregation.decodePolicy=power_of_two",
        "router.disaggregation.decode[0].url=http://decode-0:8000",
        "router.disaggregation.decode[1].url=http://decode-1:8000",
    )
    parsed = launcher_args(router_container(documents)["args"])
    assert parsed.decode_policy == "power_of_two"
    assert parsed.decode_urls == ["http://decode-0:8000", "http://decode-1:8000"]


@needs_helm
def test_role_dp_awareness_preserves_an_explicit_false():
    _, documents = render(
        "router.disaggregation.mode=epd",
        "router.disaggregation.prefillDpAware=false",
        "router.disaggregation.decodeDpAware=true",
        "router.disaggregation.encodeDpAware=false",
    )
    parsed = launcher_args(router_container(documents)["args"])
    assert (parsed.prefill_dp_aware, parsed.decode_dp_aware, parsed.encode_dp_aware) == (
        False,
        True,
        False,
    )


@needs_helm
def test_the_encode_role_renders_under_epd():
    _, documents = render(
        "router.disaggregation.mode=epd",
        "router.disaggregation.encodePolicy=consistent_hashing",
        "router.disaggregation.encode[0].url=http://encode-0:8000",
        "router.disaggregation.encode[0].bootstrapPort=8998",
    )
    parsed = launcher_args(router_container(documents)["args"])
    assert parsed.epd_disaggregation is True and parsed.pd_disaggregation is False
    assert parsed.encode_policy == "consistent_hashing"
    assert parsed.encode_urls == [("http://encode-0:8000", 8998)]


@needs_helm
def test_engine_count_overrides_reach_the_launcher():
    _, documents = render(
        "router.disaggregation.mode=epd",
        "router.engineCount=2",
        "router.disaggregation.prefillEngineCount=4",
        "router.disaggregation.decodeEngineCount=16",
        "router.disaggregation.encodeEngineCount=1",
    )
    parsed = launcher_args(router_container(documents)["args"])
    assert parsed.engine_count == 2
    assert (
        parsed.prefill_engine_count,
        parsed.decode_engine_count,
        parsed.encode_engine_count,
    ) == (4, 16, 1)


@needs_helm
def test_the_role_selectors_reach_the_kubernetes_provider():
    """The README's prefill-decode fleet found by label, from the values alone."""
    _, documents = render(
        *PROVIDERS["kubernetes"],
        "router.disaggregation.mode=pd",
        "router.disaggregation.prefillPolicy=cache_aware",
        "router.disaggregation.decodePolicy=power_of_two",
        "router.discovery.kubernetes.prefillSelector=app=engine role=prefill",
        "router.discovery.kubernetes.decodeSelector=app=engine role=decode",
    )
    parsed = launcher_args(router_container(documents)["args"])
    assert parsed.pd_disaggregation is True
    assert parsed.prefill_policy == "cache_aware" and parsed.decode_policy == "power_of_two"
    assert parsed.prefill_selector == {"app": "engine", "role": "prefill"}
    assert parsed.decode_selector == {"app": "engine", "role": "decode"}
    assert parsed.selected_discovery_provider() == "kubernetes"


@needs_helm
def test_the_encode_selector_reaches_the_kubernetes_provider_under_epd():
    _, documents = render(
        *PROVIDERS["kubernetes"],
        "router.disaggregation.mode=epd",
        "router.discovery.kubernetes.encodeSelector=role=encode",
    )
    assert launcher_args(router_container(documents)["args"]).encode_selector == {"role": "encode"}


@needs_helm
@pytest.mark.parametrize(
    "setting",
    [
        "router.disaggregation.prefillPolicy=cache_aware",
        "router.disaggregation.decode[0].url=http://decode-0:8000",
        "router.discovery.provider=kubernetes,router.discovery.kubernetes.prefillSelector=role=prefill",
    ],
)
def test_a_role_without_its_mode_is_refused_at_render(setting):
    """The gateway would ignore the role with a warning at start-up; the chart
    refuses it where the values are written."""
    assert "router.disaggregation.mode" in render_error(*setting.split(",", 1))


@needs_helm
@pytest.mark.parametrize(
    "setting",
    [
        "router.disaggregation.encodePolicy=random",
        "router.disaggregation.encode[0].url=http://encode-0:8000",
        "router.discovery.provider=kubernetes,router.discovery.kubernetes.encodeSelector=role=encode",
    ],
)
def test_the_encode_role_outside_epd_is_refused_at_render(setting):
    error = render_error("router.disaggregation.mode=pd", *setting.split(",", 1))
    assert "router.disaggregation.mode=epd" in error


SLURM_ROLES = (
    "router.discovery.provider=slurm",
    "router.discovery.slurm.port=8000",
    "router.discovery.slurm.prefillJobNames={prefill}",
    "router.discovery.slurm.decodeJobNames={decode}",
)


@needs_helm
def test_the_slurm_role_job_names_follow_the_mode_rule():
    """The Slurm role job names are role values too: refused without the mode,
    the regular job names refused under it, the encode names refused outside
    epd, rendered under the mode."""
    assert "router.disaggregation.mode" in render_error(*SLURM_ROLES)
    error = render_error(
        "router.disaggregation.mode=pd", *SLURM_ROLES, "router.discovery.slurm.jobNames={regular}"
    )
    assert "router.discovery.slurm.jobNames" in error
    error = render_error(
        "router.disaggregation.mode=pd",
        *SLURM_ROLES,
        "router.discovery.slurm.encodeJobNames={encode}",
    )
    assert "router.disaggregation.mode=epd" in error
    _, documents = render("router.disaggregation.mode=pd", *SLURM_ROLES)
    parsed = launcher_args(router_container(documents)["args"])
    assert parsed.pd_disaggregation is True
    assert (parsed.slurm_prefill_job_name, parsed.slurm_decode_job_name) == (
        ["prefill"],
        ["decode"],
    )


PD_STATIC_ROLES = (
    "router.disaggregation.mode=pd",
    "router.disaggregation.prefill[0].url=http://prefill-0:8000",
    "router.disaggregation.decode[0].url=http://decode-0:8000",
)


@needs_helm
def test_regular_workers_under_a_role_mode_are_refused_or_left_out():
    """A disaggregated gateway reads only its role workers: explicit regular URLs
    under a mode are refused, the chart's own workers get no ``--worker-urls``
    when the roles address them, and chart workers given no role are refused."""
    assert "router.workerUrls" in render_error(
        *PD_STATIC_ROLES, "router.workerUrls={http://w:8000}"
    )
    _, documents = render(*WORKER, *PD_STATIC_ROLES)
    args = router_container(documents)["args"]
    assert "--worker-urls" not in args
    assert "--pd-disaggregation" in args
    assert "gives no role" in render_error(*WORKER, "router.disaggregation.mode=pd")


@needs_helm
@pytest.mark.parametrize(
    ("setting", "words"),
    [
        (
            "router.disaggregation.mode=xpd",
            "router.disaggregation.mode must be one of the following",
        ),
        (
            "router.disaggregation.prefillPolicy=fastest",
            "router.disaggregation.prefillPolicy must be one of the following",
        ),
        (
            "router.disaggregation.decodePolicy=bucket",
            "router.disaggregation.decodePolicy must be one of",
        ),
        (
            "router.disaggregation.encodePolicy=cache_aware",
            "router.disaggregation.encodePolicy must be one of",
        ),
        (
            "router.disaggregation.prefill[0].bootstrapport=8998",
            "Additional property bootstrapport",
        ),
    ],
)
def test_a_role_value_outside_the_launcher_choices_is_refused_by_the_schema(setting, words):
    """The schema carries the launcher's choices per role and the role keys, so
    a typo fails at render, where a raw extraArgs string failed at start-up."""
    assert words in render_error("router.disaggregation.mode=epd", setting)


ADMIN_EXAMPLE = CHART / "examples" / "with-admin-plane.yaml"
ADMISSION_EXAMPLE = CHART / "examples" / "with-admission-config.yaml"
INGRESS_EXAMPLE = CHART / "examples" / "with-ingress.yaml"
NO_KEY_WARNING = "WARNING: the chart sets no API key"
NO_SHARED_KEY_WARNING = "WARNING: the chart sets no shared API key"
CONTROL_PLANE_KEYS = "ops:Operations:admin:hunter2\nro:Read only:user:hunter3\n"


def services(documents: list[dict]) -> dict[str, dict]:
    return {d["metadata"]["name"]: d for d in documents if d["kind"] == "Service"}


@needs_helm
def test_an_admin_host_without_an_admin_port_renders_as_no_host():
    """A host without the port renders what no host renders: --admin-host goes
    out only with --admin-port, so the gateway never reads a host alone."""
    assert render("router.adminHost=0.0.0.0")[0] == render()[0]


LISTENER_PORT_KEYS = ("router.port", "router.metrics.port", "router.mesh.port")


@needs_helm
@pytest.mark.parametrize(
    "settings, key",
    [
        (("router.adminPort=30000",), "router.port"),
        (("router.adminPort=29000", "router.metrics.port=29000"), "router.metrics.port"),
        (("router.mesh.enabled=true", "router.adminPort=39527"), "router.mesh.port"),
    ],
)
def test_an_admin_port_another_listener_holds_is_refused_naming_that_listener(settings, key):
    """A port another listener holds fails at the gateway's start; the chart
    refuses it where the values are written and names the one key that
    matched, so the operator reads which listener to move and not a list."""
    error = render_error(*settings)
    port = next(s for s in settings if s.startswith("router.adminPort=")).split("=")[1]
    assert (
        f"router.adminPort {port} equals {key}: the gateway refuses two listeners on one port"
        in error
    ), error
    assert not any(other in error for other in LISTENER_PORT_KEYS if other != key), error


@needs_helm
def test_the_admin_listener_renders_its_port_and_service_only_when_set():
    """Without ``router.adminPort`` nothing names the admin listener; with it
    the pod passes the flags and carries the port, and a Service of its own
    exposes it on a port named ``admin`` while the ingress names the data
    Service alone."""
    _, documents = render()
    assert "smg-router-admin" not in services(documents)
    args = router_pod(documents)["spec"]["containers"][0]["args"]
    assert "--admin-port" not in args and "--admin-host" not in args

    _, documents = render(
        "router.adminPort=9001",
        "router.adminHost=0.0.0.0",
        "router.ingress.enabled=true",
        "router.ingress.hosts[0].host=smg.example.com",
        "router.ingress.hosts[0].paths[0].path=/",
        "router.ingress.hosts[0].paths[0].pathType=Prefix",
    )
    pod = router_pod(documents)
    args = pod["spec"]["containers"][0]["args"]
    assert args[args.index("--admin-port") + 1] == "9001"
    assert args[args.index("--admin-host") + 1] == "0.0.0.0"
    ports = {p["name"]: p["containerPort"] for p in pod["spec"]["containers"][0]["ports"]}
    assert ports["admin"] == 9001
    admin = services(documents)["smg-router-admin"]
    assert admin["spec"]["type"] == "ClusterIP"
    assert admin["spec"]["ports"] == [
        {"name": "admin", "port": 9001, "targetPort": "admin", "protocol": "TCP"}
    ]
    (ingress,) = [d for d in documents if d["kind"] == "Ingress"]
    backends = {
        path["backend"]["service"]["name"]
        for rule in ingress["spec"]["rules"]
        for path in rule["http"]["paths"]
    }
    assert backends == {"smg-router"}


@needs_helm
def test_control_plane_keys_render_into_a_chart_secret_read_as_a_file():
    """``auth.controlPlane.apiKeys`` is in a chart-managed Secret and nowhere
    else in the release; the pod reads it as a file and rolls on a change."""
    rendered, documents = render(f"auth.controlPlane.apiKeys={CONTROL_PLANE_KEYS}")
    pod = router_pod(documents)
    args = pod["spec"]["containers"][0]["args"]
    assert args[args.index("--control-plane-api-keys-file") + 1] == (
        "/etc/smg/control-plane/control-plane-api-keys"
    )
    assert "--control-plane-api-keys" not in args
    assert "hunter2" not in " ".join(args)
    (secret,) = [
        d
        for d in documents
        if d["kind"] == "Secret" and d["metadata"]["name"] == "smg-control-plane"
    ]
    assert secret["stringData"] == {"control-plane-api-keys": CONTROL_PLANE_KEYS}
    assert rendered.count("hunter2") == 1
    mounts = {m["name"]: m["mountPath"] for m in pod["spec"]["containers"][0]["volumeMounts"]}
    assert mounts["control-plane"] == "/etc/smg/control-plane"
    (volume,) = [v for v in pod["spec"]["volumes"] if v["name"] == "control-plane"]
    assert volume["secret"]["secretName"] == "smg-control-plane"
    checksum = pod["metadata"]["annotations"]["checksum/control-plane"]
    assert re.fullmatch(r"[0-9a-f]{64}", checksum)
    _, rotated = render(f"auth.controlPlane.apiKeys={CONTROL_PLANE_KEYS}rotated")
    assert router_pod(rotated)["metadata"]["annotations"]["checksum/control-plane"] != checksum


@needs_helm
def test_control_plane_keys_from_an_existing_secret():
    rendered, documents = render(
        "auth.controlPlane.existingSecret=cp-keys",
        "auth.controlPlane.secretKey=keys.txt",
        # Keys left in the values are written nowhere: the existing Secret wins.
        f"auth.controlPlane.apiKeys={CONTROL_PLANE_KEYS}",
    )
    assert "hunter2" not in rendered
    assert "smg-control-plane" not in secret_names(documents)
    pod = router_pod(documents)
    args = pod["spec"]["containers"][0]["args"]
    assert (
        args[args.index("--control-plane-api-keys-file") + 1] == "/etc/smg/control-plane/keys.txt"
    )
    (volume,) = [v for v in pod["spec"]["volumes"] if v["name"] == "control-plane"]
    assert volume["secret"] == {
        "secretName": "cp-keys",
        "items": [{"key": "keys.txt", "path": "keys.txt"}],
    }
    assert "checksum/control-plane" not in (pod["metadata"]["annotations"] or {})


@needs_helm
def test_a_custom_control_plane_secret_key_is_read_from_one_value():
    """``auth.controlPlane.secretKey`` on the chart-managed Secret names the
    Secret's data key, the mount's item and the file the flag reads: the three
    render from the one value."""
    _, documents = render(
        f"auth.controlPlane.apiKeys={CONTROL_PLANE_KEYS}",
        "auth.controlPlane.secretKey=keys.txt",
    )
    (secret,) = [
        d
        for d in documents
        if d["kind"] == "Secret" and d["metadata"]["name"] == "smg-control-plane"
    ]
    assert secret["stringData"] == {"keys.txt": CONTROL_PLANE_KEYS}
    pod = router_pod(documents)
    args = pod["spec"]["containers"][0]["args"]
    assert (
        args[args.index("--control-plane-api-keys-file") + 1] == "/etc/smg/control-plane/keys.txt"
    )
    (volume,) = [v for v in pod["spec"]["volumes"] if v["name"] == "control-plane"]
    assert volume["secret"] == {
        "secretName": "smg-control-plane",
        "items": [{"key": "keys.txt", "path": "keys.txt"}],
    }


@needs_helm
def test_an_unknown_control_plane_value_fails_the_render():
    """The schema closes ``auth.controlPlane``: a misspelt key is refused at
    render, where an open object would render no control-plane keys at all."""
    assert "existingsecret" in render_error("auth.controlPlane.existingsecret=cp-keys")


@needs_helm
def test_without_control_plane_keys_nothing_names_them():
    _, documents = render()
    pod = router_pod(documents)
    assert "--control-plane-api-keys-file" not in pod["spec"]["containers"][0]["args"]
    assert "control-plane" not in {v["name"] for v in pod["spec"]["volumes"]}
    assert "smg-control-plane" not in secret_names(documents)


@needs_helm
def test_the_admin_plane_example_renders_arguments_the_launcher_parses():
    """The example installs: its flags are launcher options and parse."""
    _, documents = render(files=(ADMIN_EXAMPLE,))
    pod = router_pod(documents)
    args = pod["spec"]["containers"][0]["args"]
    parser = argparse.ArgumentParser(allow_abbrev=False)
    RouterArgs.add_cli_args(parser)
    parsed = parser.parse_args(args)
    assert parsed.admin_port == 9001
    assert parsed.control_plane_api_keys_file == "/etc/smg/control-plane/control-plane-api-keys"
    assert "smg-router-admin" in services(documents)


@needs_helm
def test_the_admin_plane_example_takes_its_keys_from_an_existing_secret():
    """The example writes no control-plane key: the pod mounts a Secret the operator makes."""
    assert "apiKeys" not in yaml.safe_load(ADMIN_EXAMPLE.read_text())["auth"]["controlPlane"]
    _, documents = render(files=(ADMIN_EXAMPLE,))
    volumes = {v["name"]: v for v in router_pod(documents)["spec"]["volumes"]}
    assert volumes["control-plane"]["secret"]["secretName"] == "smg-control-plane-keys"
    assert "smg-control-plane" not in secret_names(documents)


@needs_helm
def test_the_ingress_example_keeps_the_control_plane_off_the_published_port():
    """The Ingress publishes the data port: the example serves the control
    plane on the admin port, which no Ingress names, and the serving routes
    under the shared key of an existing Secret."""
    _, documents = render(files=(INGRESS_EXAMPLE,))
    parser = argparse.ArgumentParser(allow_abbrev=False)
    RouterArgs.add_cli_args(parser)
    parsed = parser.parse_args(router_container(documents)["args"])
    assert parsed.admin_port == 9001
    assert parsed.api_key_file is not None
    (ingress,) = [d for d in documents if d["kind"] == "Ingress"]
    ports = {
        path["backend"]["service"]["port"]["name"]
        for rule in ingress["spec"]["rules"]
        for path in rule["http"]["paths"]
    }
    assert ports == {"http"}


def test_the_ingress_example_makes_the_secret_it_names_before_the_install():
    """The router pod waits for the Secret the example names: its usage lines
    make that Secret, under the key the chart reads, ahead of the install."""
    text = INGRESS_EXAMPLE.read_text()
    secret = yaml.safe_load(text)["auth"]["existingSecret"]
    key = yaml.safe_load((CHART / "values.yaml").read_text())["auth"]["apiKeySecretKey"]
    usage = [line for line in text.splitlines() if line.startswith("#")]
    create = f"kubectl create secret generic {secret} --from-literal={key}="
    (made,) = [at for at, line in enumerate(usage) if create in line]
    (installed,) = [at for at, line in enumerate(usage) if "helm install" in line]
    assert made < installed


@pytest.fixture
def notes(tmp_path):
    """The chart's notes as an install prints them, by ``--set`` pairs and
    files. ``helm template`` prints no notes and an install's dry run asks a
    cluster, so a copy of the chart renders their text into a ConfigMap, as
    test_helm_chart_grand_central.py does."""
    chart = tmp_path / "smg"
    shutil.copytree(CHART, chart)
    shutil.copy(chart / "templates" / "NOTES.txt", chart / "notes.txt")
    (chart / "templates" / "notes-rendered.yaml").write_text(
        "apiVersion: v1\nkind: ConfigMap\nmetadata:\n  name: notes\n"
        'data:\n  notes: {{ tpl (.Files.Get "notes.txt") . | toJson }}\n'
    )

    def printed(*settings: str, files: tuple[Path, ...] = ()) -> str:
        completed = helm_template(settings, files, chart=chart)
        assert completed.returncode == 0, completed.stderr
        documents = [d for d in yaml.safe_load_all(completed.stdout) if d]
        (rendered,) = [
            d for d in documents if d["kind"] == "ConfigMap" and d["metadata"]["name"] == "notes"
        ]
        return rendered["data"]["notes"]

    return printed


@needs_helm
def test_the_notes_warn_once_of_an_install_with_no_key(notes):
    printed = notes()
    assert printed.count(NO_KEY_WARNING) == 1
    assert NO_SHARED_KEY_WARNING not in printed


@needs_helm
@pytest.mark.parametrize(
    "settings",
    [
        ("auth.controlPlane.apiKeys=ops:Operations:admin:example-key",),
        ("auth.controlPlane.existingSecret=smg-control-plane",),
    ],
    ids=["control-plane keys", "their Secret"],
)
def test_the_notes_warn_of_the_serving_routes_where_only_control_plane_keys_are_set(
    notes, settings
):
    """Control-plane keys guard the control plane alone: with no shared key
    the serving routes take none, and the notes say so."""
    printed = notes(*settings)
    assert printed.count(NO_SHARED_KEY_WARNING) == 1
    assert NO_KEY_WARNING not in printed


@needs_helm
@pytest.mark.parametrize(
    ("settings", "files"),
    [
        (("auth.apiKey=example-key",), ()),
        (("auth.existingSecret=smg-auth",), ()),
        ((), (INGRESS_EXAMPLE,)),
    ],
    ids=["a shared key", "its Secret", "the Ingress example"],
)
def test_the_notes_carry_no_warning_where_the_chart_sets_a_shared_key(notes, settings, files):
    printed = notes(*settings, files=files)
    assert NO_KEY_WARNING not in printed
    assert NO_SHARED_KEY_WARNING not in printed


@needs_helm
@pytest.mark.parametrize(
    ("settings", "policy"),
    [
        ((), "cache_aware"),
        (("router.policy=round_robin",), "round_robin"),
        (ROUTER_SPEC_ON, "the policy spec in ConfigMap smg-router-policy-spec (router.policySpec)"),
    ],
    ids=["the default", "a routing policy", "a policy spec"],
)
def test_the_notes_name_the_policy_the_router_is_passed(notes, settings, policy):
    """Beside a policy spec the router is passed no ``--policy``, so the notes name the spec."""
    (line,) = [line for line in notes(*settings).splitlines() if line.startswith("  Policy:")]
    assert line == f"  Policy:   {policy}"


@needs_helm
def test_without_admission_config_nothing_names_it():
    """Neither block set: no flag, no mount, no volume."""
    _, documents = render()
    pod = router_pod(documents)
    container = pod["spec"]["containers"][0]
    flags = {
        "--tenant-rate-limit-enabled",
        "--tenant-rate-limit-config",
        "--priority-scheduler-enabled",
        "--priority-scheduler-config",
    }
    assert not flags & set(container["args"])
    assert not {"rate-limit", "scheduler"} & {m["name"] for m in container["volumeMounts"]}
    assert not {"rate-limit", "scheduler"} & {v["name"] for v in pod["spec"]["volumes"]}


@needs_helm
def test_admission_config_maps_mount_whole_and_render_their_flags():
    """Each ConfigMap is mounted whole at its directory and its file reaches
    the gateway through the config flag, beside the enable flag; the launcher
    parses the result."""
    _, documents = render(
        "router.tenantRateLimit.enabled=true",
        "router.tenantRateLimit.configMap.name=smg-rate-limit",
        "router.priorityScheduler.enabled=true",
        "router.priorityScheduler.configMap.name=smg-scheduler",
        "router.priorityScheduler.configMap.key=classes.yaml",
    )
    pod = router_pod(documents)
    container = pod["spec"]["containers"][0]
    args = container["args"]
    assert "--tenant-rate-limit-enabled" in args
    assert (
        args[args.index("--tenant-rate-limit-config") + 1] == "/etc/smg/rate-limit/rate-limit.yaml"
    )
    assert "--priority-scheduler-enabled" in args
    assert args[args.index("--priority-scheduler-config") + 1] == "/etc/smg/scheduler/classes.yaml"
    mounts = {m["name"]: m for m in container["volumeMounts"]}
    assert mounts["rate-limit"] == {
        "name": "rate-limit",
        "mountPath": "/etc/smg/rate-limit",
        "readOnly": True,
    }
    assert mounts["scheduler"] == {
        "name": "scheduler",
        "mountPath": "/etc/smg/scheduler",
        "readOnly": True,
    }
    volumes = {v["name"]: v for v in pod["spec"]["volumes"]}
    assert volumes["rate-limit"] == {"name": "rate-limit", "configMap": {"name": "smg-rate-limit"}}
    assert volumes["scheduler"] == {"name": "scheduler", "configMap": {"name": "smg-scheduler"}}
    parser = argparse.ArgumentParser(allow_abbrev=False)
    RouterArgs.add_cli_args(parser)
    parsed = parser.parse_args(args)
    assert parsed.tenant_rate_limit_enabled
    assert parsed.tenant_rate_limit_config == "/etc/smg/rate-limit/rate-limit.yaml"
    assert parsed.priority_scheduler_enabled
    assert parsed.priority_scheduler_config == "/etc/smg/scheduler/classes.yaml"


@needs_helm
@pytest.mark.parametrize(
    "setting, words",
    [
        ("router.tenantRateLimit.enabled=true", "router.tenantRateLimit.configMap.name"),
        (
            "router.priorityScheduler.configMap.name=smg-scheduler",
            "router.priorityScheduler.enabled",
        ),
    ],
)
def test_admission_config_the_gateway_would_refuse_or_ignore_is_refused_at_render(setting, words):
    """The rate limit enabled without its YAML fails at the gateway's start,
    and a scheduler table without the scheduler is ignored with a warning;
    the chart refuses both where the values are written."""
    assert words in render_error(setting)


@needs_helm
def test_a_rate_limit_config_map_without_the_flag_renders_its_file_alone():
    """Values may name the limits ConfigMap ahead of the flag: it is mounted
    and its file flag renders without --tenant-rate-limit-enabled, which the
    gateway reads as the limit off."""
    _, documents = render("router.tenantRateLimit.configMap.name=smg-rate-limit")
    pod = router_pod(documents)
    args = pod["spec"]["containers"][0]["args"]
    assert "--tenant-rate-limit-enabled" not in args
    assert (
        args[args.index("--tenant-rate-limit-config") + 1] == "/etc/smg/rate-limit/rate-limit.yaml"
    )
    mounts = {m["name"]: m for m in pod["spec"]["containers"][0]["volumeMounts"]}
    assert mounts["rate-limit"] == {
        "name": "rate-limit",
        "mountPath": "/etc/smg/rate-limit",
        "readOnly": True,
    }
    volumes = {v["name"]: v for v in pod["spec"]["volumes"]}
    assert volumes["rate-limit"] == {"name": "rate-limit", "configMap": {"name": "smg-rate-limit"}}


@needs_helm
def test_the_admission_config_example_renders_arguments_the_launcher_parses():
    """The example installs: its flags are launcher options and parse."""
    _, documents = render(files=(ADMISSION_EXAMPLE,))
    args = router_pod(documents)["spec"]["containers"][0]["args"]
    parser = argparse.ArgumentParser(allow_abbrev=False)
    RouterArgs.add_cli_args(parser)
    parsed = parser.parse_args(args)
    assert parsed.tenant_rate_limit_config == "/etc/smg/rate-limit/rate-limit.yaml"
    assert parsed.priority_scheduler_config == "/etc/smg/scheduler/scheduler.yaml"


# `helm upgrade --reuse-values` renders the new chart over the old release's
# values, in place of the chart's own: a value added since that release is
# absent. These are the values 1.14.0 already held and the chart cannot
# render its defaults without; a release that old or newer brings them along.
HELD_SINCE_1_14 = frozenset(
    """
    global global.image global.image.registry global.image.repository
    global.image.pullPolicy
    router router.replicas router.progressDeadlineSeconds router.policy router.mesh
    router.serviceDiscovery router.discovery router.cacheThreshold
    router.balanceAbsThreshold router.balanceRelThreshold router.evictionIntervalSecs
    router.maxTreeSize router.blockSize router.maxPayloadSize router.requestTimeoutSecs
    router.maxConcurrentRequests router.queueSize router.queueTimeoutSecs router.retry
    router.retry.enabled router.retry.maxRetries router.retry.initialBackoffMs
    router.retry.maxBackoffMs router.retry.backoffMultiplier router.retry.jitterFactor
    router.circuitBreaker router.circuitBreaker.enabled
    router.circuitBreaker.failureThreshold router.circuitBreaker.successThreshold
    router.circuitBreaker.timeoutDurationSecs router.circuitBreaker.windowDurationSecs
    router.healthCheck router.healthCheck.enabled router.healthCheck.failureThreshold
    router.healthCheck.successThreshold router.healthCheck.timeoutSecs
    router.healthCheck.intervalSecs router.healthCheck.endpoint router.port router.service
    router.service.type router.service.port router.ingress router.metrics
    router.metrics.port router.metrics.serviceMonitor router.tracing router.logging
    router.logging.level router.autoscaling router.podDisruptionBudget
    router.securityContext router.securityContext.readOnlyRootFilesystem
    router.securityContext.runAsNonRoot router.securityContext.runAsUser
    router.securityContext.allowPrivilegeEscalation router.securityContext.capabilities
    router.securityContext.capabilities.drop router.securityContext.seccompProfile
    router.securityContext.seccompProfile.type router.livenessProbe
    router.livenessProbe.path router.livenessProbe.initialDelaySeconds
    router.livenessProbe.periodSeconds router.readinessProbe router.readinessProbe.path
    router.readinessProbe.initialDelaySeconds router.readinessProbe.periodSeconds
    router.shutdownGracePeriodSeconds router.terminationGraceMarginSeconds router.wasm
    router.mcp
    huggingface
    auth auth.rateLimitTokensPerSecond
    history history.backend
    serviceAccount serviceAccount.create
    rbac
    grafana grafana.dashboard
    prometheusRule
    """.split()
)


def key_paths(values: dict, prefix: str = "") -> list[str]:
    """Every key path of a values tree, a mapping before its members."""
    paths = []
    for key, value in values.items():
        paths.append(f"{prefix}{key}")
        if isinstance(value, dict):
            paths += key_paths(value, f"{prefix}{key}.")
    return paths


def chart_copy(values: dict, directory: Path) -> Path:
    """A copy of the chart with ``values`` written as its values file."""
    chart = directory / "smg"
    shutil.copytree(CHART, chart)
    (chart / "values.yaml").write_text(yaml.safe_dump(values))
    return chart


def chart_without(path: str, directory: Path) -> Path:
    """A copy of the chart whose values file lacks one key path."""
    values = yaml.safe_load((CHART / "values.yaml").read_text())
    *parents, last = path.split(".")
    node = values
    for parent in parents:
        node = node[parent]
    del node[last]
    return chart_copy(values, directory / path)


@needs_helm
def test_a_value_added_since_1_14_may_be_absent(tmp_path):
    """Each key path of the values file is removed in turn, and the chart
    renders what its defaults render, byte for byte, unless 1.14.0 already
    held that path. A value added to the chart is not on that list: an
    upgrade with reused values must render the defaults without it."""
    default = helm_template(())
    assert default.returncode == 0, default.stderr
    values = yaml.safe_load((CHART / "values.yaml").read_text())
    # Each copy below holds a values file the YAML library wrote: one written
    # back whole must render the same, or every path would read as needed.
    written_back = helm_template((), chart=chart_copy(values, tmp_path / "whole"))
    assert written_back.stdout == default.stdout, written_back.stderr
    paths = key_paths(values)

    def needed(path: str) -> bool:
        rendered = helm_template((), chart=chart_without(path, tmp_path))
        return rendered.returncode != 0 or rendered.stdout != default.stdout

    with ThreadPoolExecutor(8) as pool:
        needs = {path for path, need in zip(paths, pool.map(needed, paths)) if need}
    added = sorted(needs - HELD_SINCE_1_14)
    assert not added, (
        f"an upgrade that reuses older values holds none of {added}: read each "
        "nil-safely in the templates, and render its default when it is absent"
    )
    stale = sorted(HELD_SINCE_1_14 - needs)
    assert not stale, f"listed as needed, yet the defaults render without {stale}"


@needs_helm
@pytest.mark.parametrize("provider", ["kubernetes", "slurm"])
def test_a_provider_renders_the_same_without_the_disaggregation_block(provider, tmp_path):
    """A 1.14.0 release that finds its workers through a provider holds no
    ``router.disaggregation``: over its reused values the provider's
    arguments render as they do over the whole values."""
    whole = helm_template(PROVIDERS[provider])
    assert whole.returncode == 0, whole.stderr
    chart = chart_without("router.disaggregation", tmp_path)
    without = helm_template(PROVIDERS[provider], chart=chart)
    assert without.returncode == 0, without.stderr
    assert without.stdout == whole.stdout


# A value added since 1.14.0 that holds a default, its block, and what an
# upgrade gives to turn the feature on: the switch alone, or the switch and
# one other member of the block. ``router.mmTurbojpeg`` is the sixth such
# value: it has no block and no switch, and the sweep above removes it.
ADMIN_PORT = "router.adminPort=9001"
RATE_LIMIT = ("router.tenantRateLimit.enabled=true", "router.tenantRateLimit.configMap.name=limits")
SCHEDULER = (
    "router.priorityScheduler.enabled=true",
    "router.priorityScheduler.configMap.name=classes",
)
TURNED_ON_OVER_REUSED_VALUES = [
    ("auth.controlPlane.secretKey", "auth.controlPlane", ("auth.controlPlane.apiKeys=k1",)),
    (
        "auth.controlPlane.secretKey",
        "auth.controlPlane",
        ("auth.controlPlane.existingSecret=keys",),
    ),
    ("router.adminService.port", "router.adminService", (ADMIN_PORT,)),
    (
        "router.adminService.port",
        "router.adminService",
        (ADMIN_PORT, "router.adminService.type=LoadBalancer"),
    ),
    (
        "router.adminService.port",
        "router.adminService",
        (ADMIN_PORT, "router.adminService.annotations.team=a"),
    ),
    ("router.adminService.type", "router.adminService", (ADMIN_PORT,)),
    (
        "router.adminService.type",
        "router.adminService",
        (ADMIN_PORT, "router.adminService.port=9100"),
    ),
    ("router.tenantRateLimit.configMap.key", "router.tenantRateLimit", RATE_LIMIT),
    ("router.priorityScheduler.configMap.key", "router.priorityScheduler", SCHEDULER),
]


@needs_helm
@pytest.mark.parametrize(("leaf", "block", "given"), TURNED_ON_OVER_REUSED_VALUES)
def test_a_feature_turned_on_over_reused_values_renders_as_a_fresh_install(
    leaf, block, given, tmp_path
):
    """An upgrade that reuses the values of a 1.14.0 release and turns a
    feature on holds what it gives and none of the block's defaults. Without
    the value, and without its whole block, the chart renders what it renders
    over its own values: the default, never an empty field or a printed nil."""
    whole = helm_template(given)
    assert whole.returncode == 0, whole.stderr
    for absent in (leaf, block):
        without = helm_template(given, chart=chart_without(absent, tmp_path))
        assert without.returncode == 0, f"without {absent}: {without.stderr}"
        assert without.stdout == whole.stdout, f"without {absent}"


@needs_helm
def test_the_admission_example_renders_the_same_over_reused_values(tmp_path):
    """The example names both ConfigMaps and neither key: given in an upgrade
    that reuses values from before the blocks, each flag names the chart's
    default file."""
    whole = helm_template((), files=(ADMISSION_EXAMPLE,))
    assert whole.returncode == 0, whole.stderr
    for block in ("router.tenantRateLimit", "router.priorityScheduler"):
        chart = chart_without(block, tmp_path)
        without = helm_template((), files=(ADMISSION_EXAMPLE,), chart=chart)
        assert without.returncode == 0, f"without {block}: {without.stderr}"
        assert without.stdout == whole.stdout, f"without {block}"


@needs_helm
def test_the_rate_limit_turned_on_alone_over_reused_values_is_refused_in_the_charts_words(
    tmp_path,
):
    """The switch with no ConfigMap is refused by the chart's own sentence
    over reused values too, not by a nil pointer."""
    chart = chart_without("router.tenantRateLimit", tmp_path)
    refused = helm_template(("router.tenantRateLimit.enabled=true",), chart=chart)
    assert refused.returncode != 0
    assert "router.tenantRateLimit.enabled needs router.tenantRateLimit.configMap.name" in (
        refused.stderr
    )


@needs_helm
@pytest.mark.parametrize(
    ("given", "directory"), [(RATE_LIMIT, "rate-limit"), (SCHEDULER, "scheduler")]
)
def test_an_admission_config_key_that_is_given_names_the_file(given, directory):
    feature = given[0].split(".")[1]
    _, documents = render(*given, f"router.{feature}.configMap.key=tables.yaml")
    assert f"/etc/smg/{directory}/tables.yaml" in router_container(documents)["args"]


@needs_helm
def test_the_admin_service_takes_the_type_port_and_annotations_it_is_given():
    _, documents = render(
        ADMIN_PORT,
        "router.adminService.type=LoadBalancer",
        "router.adminService.port=9100",
        "router.adminService.annotations.team=a",
    )
    admin = services(documents)["smg-router-admin"]
    assert admin["metadata"]["annotations"] == {"team": "a"}
    assert admin["spec"]["type"] == "LoadBalancer"
    assert admin["spec"]["ports"][0]["port"] == 9100


@needs_helm
@pytest.mark.parametrize(("mode", "role"), [("pd", "prefill"), ("pd", "decode"), ("epd", "encode")])
def test_one_role_list_alone_gives_the_charts_workers_a_role(mode, role):
    """Chart workers under a mode are refused when no role addresses them:
    each role's list alone does."""
    _, documents = render(
        *WORKER,
        f"router.disaggregation.mode={mode}",
        f"router.disaggregation.{role}[0].url=http://{role}-0:8000",
    )
    args = router_container(documents)["args"]
    assert "--worker-urls" not in args
    assert f"--{role}" in args
