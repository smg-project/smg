#!/usr/bin/env bash
# Render and schema tests for the opt-in router.gatewayApi Helm configuration.
#
# Needs `helm` and `python3` (with PyYAML) on PATH.
#
#   tests/gateway-api/run.sh            # this chart
#   tests/gateway-api/run.sh <chart>    # another checkout's chart against these tests
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
chart=${1:-$(cd "$here/../.." && pwd)}

helm lint "$chart" >/dev/null
helm lint "$chart" --set router.gatewayApi.enabled=true >/dev/null

python3 - "$chart" <<'PY'
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
import yaml

chart = sys.argv[1]


def render(*extra_args, namespace="smg", release="smg", expect_fail=False, chart_path=chart):
    cmd = ["helm", "template", release, chart_path, "--namespace", namespace, *extra_args]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if expect_fail:
        assert res.returncode != 0, f"expected failure for {cmd}, got exit 0"
        return res.stderr
    assert res.returncode == 0, f"helm template failed ({res.returncode}): {res.stderr}"
    return [doc for doc in yaml.safe_load_all(res.stdout) if doc]


def find(docs, kind, name=None):
    matches = [d for d in docs if d.get("kind") == kind]
    if name is not None:
        matches = [d for d in matches if d.get("metadata", {}).get("name") == name]
    return matches


def assert_schema_error(stderr, expected_field):
    assert "values don't meet the specifications of the schema(s)" in stderr, (
        f"expected Helm JSON schema validation error for {expected_field!r}, got: {stderr!r}"
    )
    assert expected_field in stderr, (
        f"expected schema error mentioning {expected_field!r}, got: {stderr!r}"
    )


# 1. Disabled by default: zero Gateway API resources rendered.
default_docs = render()
assert not find(default_docs, "GatewayClass"), "GatewayClass must not render when disabled"
for kind in ("ClusterRole", "ClusterRoleBinding", "Role", "RoleBinding"):
    gw_rbac = [d for d in find(default_docs, kind) if d["metadata"]["name"].endswith("-gateway-api")]
    assert not gw_rbac, f"{kind} {gw_rbac} must not render when disabled"

# Verify templates produce empty output when disabled (zero diff to existing manifests).
for tmpl in (
    "templates/gatewayclass.yaml",
    "templates/role-gateway-api.yaml",
    "templates/rolebinding-gateway-api.yaml",
):
    res = subprocess.run(
        ["helm", "template", "smg", chart, "--namespace", "smg", "--show-only", tmpl],
        capture_output=True,
        text=True,
    )
    is_empty = (
        (res.returncode != 0 and "could not find template" in res.stderr)
        or (res.returncode == 0 and not res.stdout.strip())
    )
    assert is_empty, (
        f"expected {tmpl} to render empty when disabled, got rc={res.returncode} "
        f"stdout={res.stdout!r} stderr={res.stderr!r}"
    )

# 2. Enabled with defaults: renders GatewayClass + namespace-qualified ClusterRole + single-namespace Role.
enabled_docs = render("--set", "router.gatewayApi.enabled=true")

gcs = find(enabled_docs, "GatewayClass", "smg")
assert len(gcs) == 1, f"expected 1 GatewayClass, got {len(gcs)}"
assert gcs[0]["apiVersion"] == "gateway.networking.k8s.io/v1"
assert gcs[0]["spec"]["controllerName"] == "smg.ai/gateway-controller"
assert "namespace" not in gcs[0]["metadata"]

crs = find(enabled_docs, "ClusterRole", "smg.smg-gateway-api")
assert len(crs) == 1, f"expected 1 ClusterRole, got {len(crs)}"
assert crs[0]["rules"] == [
    {
        "apiGroups": ["gateway.networking.k8s.io"],
        "resources": ["gatewayclasses"],
        "verbs": ["get", "list", "watch"],
    },
    {
        "apiGroups": ["gateway.networking.k8s.io"],
        "resources": ["gatewayclasses/status"],
        "resourceNames": ["smg"],
        "verbs": ["get", "patch", "update"],
    },
]

crbs = find(enabled_docs, "ClusterRoleBinding", "smg.smg-gateway-api")
assert len(crbs) == 1
assert crbs[0]["roleRef"] == {
    "apiGroup": "rbac.authorization.k8s.io",
    "kind": "ClusterRole",
    "name": "smg.smg-gateway-api",
}
assert crbs[0]["subjects"] == [
    {"kind": "ServiceAccount", "name": "smg", "namespace": "smg"}
]

roles = find(enabled_docs, "Role", "smg.smg-gateway-api")
assert len(roles) == 1
role = roles[0]
assert role["metadata"]["namespace"] == "smg"
rules = role["rules"]


def rule_for(api_group, resource):
    found = [
        r for r in rules
        if api_group in r["apiGroups"] and resource in r["resources"]
    ]
    assert len(found) == 1, f"expected 1 rule for ({api_group!r}, {resource!r}), got {found}"
    return found[0]


for res_name in ("gateways", "httproutes", "referencegrants", "backendtlspolicies"):
    assert rule_for("gateway.networking.k8s.io", res_name)["verbs"] == ["get", "list", "watch"]
for res_name in ("gateways/status", "httproutes/status", "backendtlspolicies/status"):
    assert rule_for("gateway.networking.k8s.io", res_name)["verbs"] == ["get", "patch", "update"]
assert rule_for("inference.networking.k8s.io", "inferencepools")["verbs"] == ["get", "list", "watch"]
assert rule_for("inference.networking.k8s.io", "inferencepools/status")["verbs"] == ["get", "patch", "update"]
assert rule_for("discovery.k8s.io", "endpointslices")["verbs"] == ["get", "list", "watch"]
for res_name in ("pods", "services", "configmaps"):
    assert rule_for("", res_name)["verbs"] == ["get", "list", "watch"]
secret_rules_default = [r for r in rules if "secrets" in r["resources"]]
assert not secret_rules_default, (
    f"default Gateway API Role must NOT grant Secret reads: {secret_rules_default}"
)

# Least-privilege Lease RBAC: split create (unrestricted) + named get/update/patch only;
# must NOT grant list/watch or allow touching Grand Central's Lease (smg-grand-central).
lease_rules = [
    r for r in rules
    if "coordination.k8s.io" in r["apiGroups"] and "leases" in r["resources"]
]
assert lease_rules == [
    {
        "apiGroups": ["coordination.k8s.io"],
        "resources": ["leases"],
        "verbs": ["create"],
    },
    {
        "apiGroups": ["coordination.k8s.io"],
        "resources": ["leases"],
        "resourceNames": ["smg.smg-gateway-api"],
        "verbs": ["get", "update", "patch"],
    },
], f"unexpected lease rules: {lease_rules}"
for lr in lease_rules:
    assert "list" not in lr["verbs"] and "watch" not in lr["verbs"]
    if any(v in lr["verbs"] for v in ("get", "update", "patch")):
        assert "smg-grand-central" not in lr.get("resourceNames", [])

rbs = find(enabled_docs, "RoleBinding", "smg.smg-gateway-api")
assert len(rbs) == 1
assert rbs[0]["metadata"]["namespace"] == "smg"
assert rbs[0]["roleRef"] == {
    "apiGroup": "rbac.authorization.k8s.io",
    "kind": "Role",
    "name": "smg.smg-gateway-api",
}
assert rbs[0]["subjects"] == [
    {"kind": "ServiceAccount", "name": "smg", "namespace": "smg"}
]

# 3. createGatewayClass=false omits GatewayClass while keeping RBAC.
no_gc_docs = render(
    "--set", "router.gatewayApi.enabled=true",
    "--set", "router.gatewayApi.createGatewayClass=false",
)
assert not find(no_gc_docs, "GatewayClass")
assert len(find(no_gc_docs, "ClusterRole", "smg.smg-gateway-api")) == 1
assert len(find(no_gc_docs, "Role", "smg.smg-gateway-api")) == 1

# 3b. Upgrade --reuse-values regression: missing/null keys under gatewayApi default cleanly
# (createGatewayClass defaults to true, gatewayClassName to "smg", leaseName to <release-namespace>.<fullname>-gateway-api).
reuse_null_docs = render(
    "--set", "router.gatewayApi.enabled=true",
    "--set", "router.gatewayApi.gatewayClassName=null",
    "--set", "router.gatewayApi.createGatewayClass=null",
    "--set", "router.gatewayApi.gatewayName=null",
    "--set", "router.gatewayApi.gatewayNamespace=null",
    "--set", "router.gatewayApi.leaseName=null",
    "--set", "router.gatewayApi.secretResourceNames=null",
)
assert len(find(reuse_null_docs, "GatewayClass", "smg")) == 1, (
    "GatewayClass must default to true when createGatewayClass is absent/null (upgrade --reuse-values)"
)
assert len(find(reuse_null_docs, "ClusterRole", "smg.smg-gateway-api")) == 1
assert len(find(reuse_null_docs, "Role", "smg.smg-gateway-api")) == 1
with tempfile.TemporaryDirectory() as tmp:
    # Simulate values file with createGatewayClass explicitly stripped via null, and another with false.
    reuse_vals = Path(tmp) / "reuse.yaml"
    reuse_vals.write_text("router:\n  gatewayApi:\n    enabled: true\n    createGatewayClass: null\n")
    reuse_file_docs = render("-f", str(reuse_vals))
    assert len(find(reuse_file_docs, "GatewayClass", "smg")) == 1

    false_vals = Path(tmp) / "false.yaml"
    false_vals.write_text("router:\n  gatewayApi:\n    enabled: true\n    createGatewayClass: false\n")
    false_file_docs = render("-f", str(false_vals))
    assert not find(false_file_docs, "GatewayClass")

    # 3c. Reproduce Helm --reuse-values from an older release whose values.yaml lacks
    # router.gatewayApi: explicit null values survive coalescing and must pass
    # values.schema.json so template fallbacks run (while explicit false still skips
    # GatewayClass and non-boolean/null values still fail schema validation).
    legacy_chart = Path(tmp) / "legacy-chart"
    shutil.copytree(chart, legacy_chart)
    legacy_values_path = legacy_chart / "values.yaml"
    legacy_values = yaml.safe_load(legacy_values_path.read_text())
    legacy_values["router"].pop("gatewayApi", None)
    legacy_values_path.write_text(yaml.safe_dump(legacy_values))

    legacy_null_vals = Path(tmp) / "legacy-null.yaml"
    legacy_null_vals.write_text(
        "router:\n"
        "  gatewayApi:\n"
        "    enabled: true\n"
        "    gatewayClassName: null\n"
        "    createGatewayClass: null\n"
        "    gatewayName: null\n"
        "    gatewayNamespace: null\n"
        "    leaseName: null\n"
        "    allowAllSecrets: null\n"
        "    secretResourceNames: null\n"
    )
    legacy_null_docs = render("-f", str(legacy_null_vals), chart_path=str(legacy_chart))
    assert len(find(legacy_null_docs, "GatewayClass", "smg")) == 1
    assert len(find(legacy_null_docs, "ClusterRole", "smg.smg-gateway-api")) == 1
    legacy_null_role = find(legacy_null_docs, "Role", "smg.smg-gateway-api")[0]
    assert not [r for r in legacy_null_role["rules"] if "secrets" in r["resources"]]

    legacy_false_docs = render(
        "--set", "router.gatewayApi.enabled=true",
        "--set", "router.gatewayApi.createGatewayClass=false",
        chart_path=str(legacy_chart),
    )
    assert not find(legacy_false_docs, "GatewayClass")

    err_invalid_create = render(
        "--set", "router.gatewayApi.enabled=true",
        "--set", "router.gatewayApi.createGatewayClass=invalid",
        chart_path=str(legacy_chart),
        expect_fail=True,
    )
    assert_schema_error(err_invalid_create, "createGatewayClass")

# 4. Custom gatewayClassName, gatewayName, gatewayNamespace, leaseName, and secretResourceNames.
scoped_docs = render(
    "--set", "router.gatewayApi.enabled=true",
    "--set", "router.gatewayApi.gatewayClassName=custom-smg",
    "--set", "router.gatewayApi.gatewayName=inference-gw",
    "--set", "router.gatewayApi.gatewayNamespace=gw-ns",
    "--set", "router.gatewayApi.leaseName=custom-gw-lease",
    "--set", "router.gatewayApi.secretResourceNames={tls-cert,mtls-client}",
)
assert len(find(scoped_docs, "GatewayClass", "custom-smg")) == 1
scoped_cr = find(scoped_docs, "ClusterRole", "smg.smg-gateway-api")[0]
assert scoped_cr["rules"][1]["resourceNames"] == ["custom-smg"]

scoped_role = find(scoped_docs, "Role", "smg.smg-gateway-api")[0]
assert scoped_role["metadata"]["namespace"] == "gw-ns"
gw_status_rules = [
    r for r in scoped_role["rules"]
    if "gateways/status" in r["resources"]
]
assert len(gw_status_rules) == 1
assert gw_status_rules[0]["resourceNames"] == ["inference-gw"]
scoped_secret_rules = [r for r in scoped_role["rules"] if "secrets" in r["resources"]]
assert len(scoped_secret_rules) == 1
assert scoped_secret_rules[0]["resourceNames"] == ["tls-cert", "mtls-client"]
scoped_lease_rules = [
    r for r in scoped_role["rules"]
    if "coordination.k8s.io" in r["apiGroups"] and "leases" in r["resources"]
]
assert scoped_lease_rules == [
    {
        "apiGroups": ["coordination.k8s.io"],
        "resources": ["leases"],
        "verbs": ["create"],
    },
    {
        "apiGroups": ["coordination.k8s.io"],
        "resources": ["leases"],
        "resourceNames": ["custom-gw-lease"],
        "verbs": ["get", "update", "patch"],
    },
]

scoped_rb = find(scoped_docs, "RoleBinding", "smg.smg-gateway-api")[0]
assert scoped_rb["metadata"]["namespace"] == "gw-ns"
assert scoped_rb["subjects"] == [
    {"kind": "ServiceAccount", "name": "smg", "namespace": "smg"}
]

# 5. Multi-namespace non-collision: same release name in two namespaces produces distinct ClusterRole/ClusterRoleBinding names.
team_a_docs = render(
    "--set", "router.gatewayApi.enabled=true",
    "--set", "router.gatewayApi.createGatewayClass=false",
    namespace="team-a",
)
team_b_docs = render(
    "--set", "router.gatewayApi.enabled=true",
    "--set", "router.gatewayApi.createGatewayClass=false",
    namespace="team-b",
)
cr_a = find(team_a_docs, "ClusterRole", "team-a.smg-gateway-api")
cr_b = find(team_b_docs, "ClusterRole", "team-b.smg-gateway-api")
crb_a = find(team_a_docs, "ClusterRoleBinding", "team-a.smg-gateway-api")
crb_b = find(team_b_docs, "ClusterRoleBinding", "team-b.smg-gateway-api")
assert len(cr_a) == 1 and len(cr_b) == 1
assert len(crb_a) == 1 and len(crb_b) == 1
assert cr_a[0]["metadata"]["name"] != cr_b[0]["metadata"]["name"]
assert crb_a[0]["roleRef"]["name"] == cr_a[0]["metadata"]["name"]
assert crb_b[0]["roleRef"]["name"] == cr_b[0]["metadata"]["name"]

# 5b. Same release name in two namespaces sharing one gatewayNamespace: the Role,
# RoleBinding and default Lease must not collide either.
shared_a = render(
    "--set", "router.gatewayApi.enabled=true",
    "--set", "router.gatewayApi.createGatewayClass=false",
    "--set", "router.gatewayApi.gatewayNamespace=gateway-system",
    namespace="team-a",
)
shared_b = render(
    "--set", "router.gatewayApi.enabled=true",
    "--set", "router.gatewayApi.createGatewayClass=false",
    "--set", "router.gatewayApi.gatewayNamespace=gateway-system",
    namespace="team-b",
)
for ns, docs in (("team-a", shared_a), ("team-b", shared_b)):
    name = f"{ns}.smg-gateway-api"
    role = find(docs, "Role", name)
    rb = find(docs, "RoleBinding", name)
    assert len(role) == 1 and len(rb) == 1, f"expected namespace-qualified Role/RoleBinding {name}"
    assert role[0]["metadata"]["namespace"] == "gateway-system"
    assert rb[0]["metadata"]["namespace"] == "gateway-system"
    assert rb[0]["roleRef"]["name"] == name
    named_lease = [
        r for r in role[0]["rules"]
        if "coordination.k8s.io" in r["apiGroups"] and r.get("resourceNames")
    ]
    assert [r["resourceNames"] for r in named_lease] == [[name]], named_lease

# 5c. Hyphen-boundary non-collision: release "smg-team" in namespace "a" and
# release "smg" in namespace "team-a" must render distinct RBAC and Lease names.
hyp_a = render(
    "--set", "router.gatewayApi.enabled=true",
    "--set", "router.gatewayApi.createGatewayClass=false",
    "--set", "router.gatewayApi.gatewayNamespace=gateway-system",
    release="smg-team",
    namespace="a",
)
hyp_b = render(
    "--set", "router.gatewayApi.enabled=true",
    "--set", "router.gatewayApi.createGatewayClass=false",
    "--set", "router.gatewayApi.gatewayNamespace=gateway-system",
    release="smg",
    namespace="team-a",
)
assert len(find(hyp_a, "ClusterRole", "a.smg-team-gateway-api")) == 1
assert len(find(hyp_b, "ClusterRole", "team-a.smg-gateway-api")) == 1
assert len(find(hyp_a, "ClusterRoleBinding", "a.smg-team-gateway-api")) == 1
assert len(find(hyp_b, "ClusterRoleBinding", "team-a.smg-gateway-api")) == 1
assert len(find(hyp_a, "Role", "a.smg-team-gateway-api")) == 1
assert len(find(hyp_b, "Role", "team-a.smg-gateway-api")) == 1
assert len(find(hyp_a, "RoleBinding", "a.smg-team-gateway-api")) == 1
assert len(find(hyp_b, "RoleBinding", "team-a.smg-gateway-api")) == 1
lease_hyp_a = [
    r["resourceNames"] for r in find(hyp_a, "Role", "a.smg-team-gateway-api")[0]["rules"]
    if "coordination.k8s.io" in r["apiGroups"] and r.get("resourceNames")
]
lease_hyp_b = [
    r["resourceNames"] for r in find(hyp_b, "Role", "team-a.smg-gateway-api")[0]["rules"]
    if "coordination.k8s.io" in r["apiGroups"] and r.get("resourceNames")
]
assert lease_hyp_a == [["a.smg-team-gateway-api"]]
assert lease_hyp_b == [["team-a.smg-gateway-api"]]

# 6. Refuse binding to the "default" ServiceAccount when gatewayApi is enabled.
err_empty_sa = render(
    "--set", "router.gatewayApi.enabled=true",
    "--set", "serviceAccount.create=false",
    "--set", "serviceAccount.name=",
    expect_fail=True,
)
assert "default" in err_empty_sa and "ServiceAccount" in err_empty_sa, (
    f"expected dedicated ServiceAccount error, got: {err_empty_sa!r}"
)
err_explicit_default = render(
    "--set", "router.gatewayApi.enabled=true",
    "--set", "serviceAccount.create=false",
    "--set", "serviceAccount.name=default",
    expect_fail=True,
)
assert "default" in err_explicit_default

custom_sa_docs = render(
    "--set", "router.gatewayApi.enabled=true",
    "--set", "serviceAccount.create=false",
    "--set", "serviceAccount.name=dedicated-gw-sa",
)
assert find(custom_sa_docs, "ClusterRoleBinding", "smg.smg-gateway-api")[0]["subjects"] == [
    {"kind": "ServiceAccount", "name": "dedicated-gw-sa", "namespace": "smg"}
]
assert find(custom_sa_docs, "RoleBinding", "smg.smg-gateway-api")[0]["subjects"] == [
    {"kind": "ServiceAccount", "name": "dedicated-gw-sa", "namespace": "smg"}
]

# 6b. ServiceAccount name that looks like a YAML boolean ("true") stays a YAML string in bindings.
bool_sa_docs = render(
    "--set", "router.gatewayApi.enabled=true",
    "--set", "serviceAccount.create=false",
    "--set-string", "serviceAccount.name=true",
)
for binding_kind in ("ClusterRoleBinding", "RoleBinding"):
    subj_name = find(bool_sa_docs, binding_kind, "smg.smg-gateway-api")[0]["subjects"][0]["name"]
    assert isinstance(subj_name, str) and subj_name == "true", (
        f"expected string 'true' for {binding_kind} subject name, got {subj_name!r} ({type(subj_name)})"
    )

# 6c. Explicit allowAllSecrets=true opt-in grants namespace-wide Secret reads (when secretResourceNames is empty).
all_secrets_docs = render(
    "--set", "router.gatewayApi.enabled=true",
    "--set", "router.gatewayApi.allowAllSecrets=true",
)
all_secret_rules = [
    r for r in find(all_secrets_docs, "Role", "smg.smg-gateway-api")[0]["rules"]
    if "secrets" in r["resources"]
]
assert all_secret_rules == [
    {"apiGroups": [""], "resources": ["secrets"], "verbs": ["get", "list", "watch"]}
], f"unexpected allowAllSecrets rules: {all_secret_rules}"

# 7. JSON schema validation rejects unknown fields, invalid gatewayClassName, dotted gatewayNamespace, and invalid leaseName.
assert_schema_error(
    render("--set", "router.gatewayApi.unknownField=true", expect_fail=True),
    "unknownField",
)
assert_schema_error(
    render("--set", "router.gatewayApi.gatewayClassName=", expect_fail=True),
    "gatewayClassName",
)
assert_schema_error(
    render("--set", "router.gatewayApi.gatewayClassName=SMG", expect_fail=True),
    "gatewayClassName",
)
assert_schema_error(
    render("--set", "router.gatewayApi.gatewayNamespace=gateway.system", expect_fail=True),
    "gatewayNamespace",
)
assert_schema_error(
    render("--set", "router.gatewayApi.leaseName=INVALID_LEASE", expect_fail=True),
    "leaseName",
)

print("All Gateway API Helm chart tests passed.")
PY
