#!/usr/bin/env bash
# Reproducible Kubernetes Gateway API conformance runner for SMG.
#
# Prerequisites on the branch under test:
#   Requires the `gateway-api` Cargo feature on `smg`, the Helm chart's
#   `router.gatewayApi` templates (#9955), and the Gateway API controller
#   runtime (#9978) to be present on the branch being tested.
#
# The runtime serves one Gateway per router (--gateway-name), and the suite's
# setup waits for every base Gateway in GATEWAY_NAMESPACE to be Accepted and
# Programmed. So the harness installs one Helm release per name in
# GATEWAY_NAMES (default: the four base Gateways of the v1.5.0 suite), each
# running in Gateway API mode (--gateway-api) with --admin-port, the Gateway's
# Secrets watched, and BackendTLSPolicy watched when SUPPORTED_FEATURES names
# it. Only the first release creates the GatewayClass. Each controller writes
# status for every Gateway of the class (only listener binding follows
# --gateway-name), so the chart's gatewayName scoping is left unset. Each
# runtime watches only its Gateway's namespace, so routes attached from other
# namespaces are not served.
#
# Known gap: the suite's traffic tests need each Gateway to publish a
# status.addresses entry the runner can reach. The runtime (#9978) does not
# publish one yet, and nothing here exposes the Gateway ports outside kind
# (that would take e.g. cloud-provider-kind and a LoadBalancer Service per
# Gateway). Until both land, each traffic test waits 180s for an address and
# CONFORMANCE_TIMEOUT can expire before the suite writes its report; setup and
# GatewayClass/Gateway status checks still run.
#
# Creates an ephemeral kind cluster (unless SKIP_CLUSTER_CREATE=1), installs
# pinned upstream Gateway API and Gateway API Inference Extension (GAIE)
# standard CRDs, builds/loads an SMG image compiled with `--features
# gateway-api` (unless SKIP_IMAGE_BUILD=1), deploys SMG via deploy/helm/smg
# (unless SKIP_DEPLOY=1), verifies GatewayClass acceptance, and runs the
# official Gateway API conformance suite.
#
# Usage:
#   bash scripts/gateway_api_conformance.sh
#   SKIP_CLUSTER_CREATE=1 SKIP_IMAGE_BUILD=1 bash scripts/gateway_api_conformance.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

CONFORMANCE_VERSION="${CONFORMANCE_VERSION:-v1.5.0}"
GAIE_VERSION="${GAIE_VERSION:-v1.5.0}"
GATEWAY_CLASS_NAME="${GATEWAY_CLASS_NAME:-smg}"
GATEWAY_NAMESPACE="${GATEWAY_NAMESPACE:-gateway-conformance-infra}"
GATEWAY_NAMES="${GATEWAY_NAMES:-same-namespace same-namespace-with-https-listener all-namespaces backend-namespaces}"
SMG_ADMIN_PORT="${SMG_ADMIN_PORT:-30001}"
CONFORMANCE_PROFILES="${CONFORMANCE_PROFILES:-GATEWAY-HTTP}"
# Use `-` (not `:-`) so callers can explicitly pass SUPPORTED_FEATURES="" for
# profile-core-only conformance runs (the suite is then given `Gateway`, since
# nothing writes the GatewayClass's status.supportedFeatures yet).
SUPPORTED_FEATURES="${SUPPORTED_FEATURES-BackendTLSPolicy}"
CONFORMANCE_TEST_REGEX="${CONFORMANCE_TEST_REGEX:-TestConformance}"
CONFORMANCE_TIMEOUT="${CONFORMANCE_TIMEOUT:-30m}"
REPORT_OUTPUT="${REPORT_OUTPUT:-}"

KIND_CLUSTER_NAME="${KIND_CLUSTER_NAME:-smg-gateway-api-conformance}"
SKIP_CLUSTER_CREATE="${SKIP_CLUSTER_CREATE:-0}"
KEEP_CLUSTER="${KEEP_CLUSTER:-0}"
SKIP_IMAGE_BUILD="${SKIP_IMAGE_BUILD:-0}"
SKIP_DEPLOY="${SKIP_DEPLOY:-0}"

SMG_NAMESPACE="${SMG_NAMESPACE:-smg-system}"
SMG_RELEASE_NAME="${SMG_RELEASE_NAME:-smg-gateway-api}"
# Track whether SMG_BINARY was explicitly provided so local runs always rebuild
# with `--features gateway-api` instead of reusing a stale binary built without it.
if [ -n "${SMG_BINARY:-}" ]; then
  SMG_BINARY_EXPLICIT=1
else
  SMG_BINARY_EXPLICIT=0
  SMG_BINARY="${REPO_ROOT}/target/debug/smg"
fi
SMG_IMAGE_REGISTRY="${SMG_IMAGE_REGISTRY:-docker.io}"
SMG_IMAGE_REPOSITORY="${SMG_IMAGE_REPOSITORY:-lightseekorg/smg}"
SMG_IMAGE_TAG="${SMG_IMAGE_TAG:-conformance}"
SMG_IMAGE="${SMG_IMAGE_REGISTRY}/${SMG_IMAGE_REPOSITORY}:${SMG_IMAGE_TAG}"

CREATED_CLUSTER=0
WORKDIR="$(mktemp -d)"

cleanup() {
  rm -rf "${WORKDIR}"
  if [ "${CREATED_CLUSTER}" = "1" ] && [ "${KEEP_CLUSTER}" != "1" ]; then
    kind delete cluster --name "${KIND_CLUSTER_NAME}" >/dev/null 2>&1 || true
  fi
}
trap cleanup EXIT

require_cmd() {
  if ! command -v "$1" >/dev/null 2>&1; then
    echo "error: required command not found in PATH: $1" >&2
    exit 1
  fi
}

require_cmd kubectl
require_cmd go
require_cmd git
if [ "${SKIP_CLUSTER_CREATE}" != "1" ]; then
  require_cmd kind
fi
if [ "${SKIP_IMAGE_BUILD}" != "1" ]; then
  require_cmd docker
fi
if [ "${SKIP_DEPLOY}" != "1" ]; then
  require_cmd helm
fi

if [ "${SKIP_CLUSTER_CREATE}" != "1" ]; then
  echo "==> Creating kind cluster '${KIND_CLUSTER_NAME}'"
  kind create cluster --name "${KIND_CLUSTER_NAME}" --wait 120s
  CREATED_CLUSTER=1
  kubectl config use-context "kind-${KIND_CLUSTER_NAME}" >/dev/null
fi

echo "==> Installing Gateway API (${CONFORMANCE_VERSION}) and GAIE (${GAIE_VERSION}) CRDs"
GATEWAY_API_CRDS="https://github.com/kubernetes-sigs/gateway-api/releases/download/${CONFORMANCE_VERSION}/standard-install.yaml"
GAIE_CRDS="https://github.com/kubernetes-sigs/gateway-api-inference-extension/releases/download/${GAIE_VERSION}/manifests.yaml"
bash "${REPO_ROOT}/scripts/ci_retry.sh" 3 10 kubectl apply --server-side -f "${GATEWAY_API_CRDS}"
bash "${REPO_ROOT}/scripts/ci_retry.sh" 3 10 kubectl apply --server-side -f "${GAIE_CRDS}"
kubectl wait --for=condition=Established --timeout=120s \
  crd/gatewayclasses.gateway.networking.k8s.io \
  crd/gateways.gateway.networking.k8s.io \
  crd/httproutes.gateway.networking.k8s.io \
  crd/referencegrants.gateway.networking.k8s.io \
  crd/backendtlspolicies.gateway.networking.k8s.io \
  crd/inferencepools.inference.networking.k8s.io

if [ "${SKIP_IMAGE_BUILD}" != "1" ]; then
  if [ "${SMG_BINARY_EXPLICIT}" != "1" ]; then
    require_cmd cargo
    echo "==> Building smg with --features gateway-api"
    cargo build --manifest-path "${REPO_ROOT}/Cargo.toml" -p smg --features gateway-api
  elif [ ! -x "${SMG_BINARY}" ]; then
    echo "error: explicit SMG_BINARY is not executable: ${SMG_BINARY}" >&2
    exit 1
  fi
  echo "==> Building SMG image ${SMG_IMAGE}"
  docker build -t "${SMG_IMAGE}" \
    -f "${REPO_ROOT}/e2e_test/discovery/kind/Dockerfile.smg" \
    "$(dirname "${SMG_BINARY}")"
  docker run --rm --entrypoint /usr/local/bin/smg "${SMG_IMAGE}" --help >/dev/null
  if [ "${SKIP_CLUSTER_CREATE}" != "1" ] \
    || { command -v kind >/dev/null 2>&1 && kind get clusters 2>/dev/null | grep -qx "${KIND_CLUSTER_NAME}"; }; then
    kind load docker-image "${SMG_IMAGE}" --name "${KIND_CLUSTER_NAME}"
  fi
fi

if [ "${SKIP_DEPLOY}" != "1" ]; then
  if [ -z "${SMG_IMAGE_PULL_POLICY:-}" ]; then
    if [ "${SKIP_CLUSTER_CREATE}" != "1" ]; then
      SMG_IMAGE_PULL_POLICY="Never"
    else
      SMG_IMAGE_PULL_POLICY="IfNotPresent"
    fi
  fi
  WATCH_ARGS=("--gateway-watch-secrets")
  case ",${SUPPORTED_FEATURES}," in
    *,BackendTLSPolicy,*) WATCH_ARGS+=("--gateway-watch-backend-tls") ;;
  esac
  # A rebuilt image keeps the same tag, so roll the pods on a new image ID;
  # otherwise `helm upgrade` renders an identical pod template and a re-run
  # tests the previous binary.
  IMAGE_ID_ARGS=()
  if [ "${SKIP_IMAGE_BUILD}" != "1" ]; then
    IMAGE_ID="$(docker image inspect -f '{{.Id}}' "${SMG_IMAGE}" | tr ':' '-')"
    IMAGE_ID_ARGS=(--set-string "router.podAnnotations.smg-conformance-image-id=${IMAGE_ID}")
  fi
  # The chart's Role and RoleBinding live in the Gateways' namespace, which the
  # suite would otherwise create only later.
  kubectl create namespace "${GATEWAY_NAMESPACE}" --dry-run=client -o yaml | kubectl apply -f -

  CREATE_GATEWAY_CLASS=true
  GATEWAY_INDEX=0
  for GATEWAY_NAME in ${GATEWAY_NAMES}; do
    RELEASE="${SMG_RELEASE_NAME}-gw${GATEWAY_INDEX}"
    GATEWAY_LEASE_NAME="${RELEASE}-lease"
    # The chart renders router.extraArgs verbatim after its own arguments.
    VALUES_FILE="${WORKDIR}/${RELEASE}-values.yaml"
    {
      echo "router:"
      echo "  extraArgs:"
      for arg in "--gateway-api" \
        "--gateway-name" "${GATEWAY_NAMESPACE}/${GATEWAY_NAME}" \
        "--gateway-class-name" "${GATEWAY_CLASS_NAME}" \
        "--gateway-lease-name" "${GATEWAY_LEASE_NAME}" \
        "${WATCH_ARGS[@]}"; do
        printf '    - "%s"\n' "${arg}"
      done
    } > "${VALUES_FILE}"

    echo "==> Deploying SMG for Gateway ${GATEWAY_NAMESPACE}/${GATEWAY_NAME} (${RELEASE} in ${SMG_NAMESPACE})"
    # Dockerfile.smg omits libturbojpeg, so set router.mmTurbojpeg=prefer.
    # Conformance runs deploy without LLM workers (backends are plain echo Services),
    # so point readiness at /liveness to avoid /readiness 503 deadlock during helm --wait.
    helm upgrade --install "${RELEASE}" "${REPO_ROOT}/deploy/helm/smg" \
      --namespace "${SMG_NAMESPACE}" \
      --create-namespace \
      --set "global.image.registry=${SMG_IMAGE_REGISTRY}" \
      --set "global.image.repository=${SMG_IMAGE_REPOSITORY}" \
      --set "global.image.tag=${SMG_IMAGE_TAG}" \
      --set "global.image.pullPolicy=${SMG_IMAGE_PULL_POLICY}" \
      --set "router.mmTurbojpeg=prefer" \
      --set "router.readinessProbe.path=/liveness" \
      --set "router.adminPort=${SMG_ADMIN_PORT}" \
      --set "router.gatewayApi.enabled=true" \
      --set "router.gatewayApi.gatewayClassName=${GATEWAY_CLASS_NAME}" \
      --set "router.gatewayApi.createGatewayClass=${CREATE_GATEWAY_CLASS}" \
      --set "router.gatewayApi.gatewayNamespace=${GATEWAY_NAMESPACE}" \
      --set "router.gatewayApi.leaseName=${GATEWAY_LEASE_NAME}" \
      --set "router.gatewayApi.allowAllSecrets=true" \
      -f "${VALUES_FILE}" \
      ${IMAGE_ID_ARGS[@]+"${IMAGE_ID_ARGS[@]}"} \
      --wait \
      --timeout 180s
    CREATE_GATEWAY_CLASS=false
    GATEWAY_INDEX=$((GATEWAY_INDEX + 1))
  done
  if [ "${GATEWAY_INDEX}" = "0" ]; then
    echo "error: GATEWAY_NAMES is empty" >&2
    exit 1
  fi

  echo "==> Waiting for GatewayClass '${GATEWAY_CLASS_NAME}' to be Accepted"
  if ! kubectl wait --for=condition=Accepted "gatewayclass/${GATEWAY_CLASS_NAME}" --timeout=60s; then
    echo "error: GatewayClass '${GATEWAY_CLASS_NAME}' was not Accepted within 60s (verify router.gatewayApi chart templates and Gateway API controller runtime are present)" >&2
    exit 1
  fi
fi

echo "==> Cloning gateway-api conformance suite (${CONFORMANCE_VERSION})"
SUITE_DIR="${WORKDIR}/gateway-api"
bash "${REPO_ROOT}/scripts/ci_retry.sh" 3 10 \
  git clone --depth 1 --branch "${CONFORMANCE_VERSION}" \
  https://github.com/kubernetes-sigs/gateway-api.git "${SUITE_DIR}"

CONFORMANCE_ARGS=(
  "--gateway-class=${GATEWAY_CLASS_NAME}"
  "--conformance-profiles=${CONFORMANCE_PROFILES}"
)
# An empty value would make the suite read the GatewayClass's
# status.supportedFeatures, which nothing writes yet; name the core feature.
CONFORMANCE_ARGS+=("--supported-features=${SUPPORTED_FEATURES:-Gateway}")
# The suite deletes its base namespaces at the end, and with them the chart's
# Role, RoleBinding and Lease in GATEWAY_NAMESPACE. Keep them when the cluster
# outlives this run, so a re-run with SKIP_DEPLOY=1 still has its RBAC.
if [ "${KEEP_CLUSTER}" = "1" ] || [ "${CREATED_CLUSTER}" != "1" ]; then
  CONFORMANCE_ARGS+=("--cleanup-base-resources=false")
fi
if [ -n "${REPORT_OUTPUT}" ]; then
  mkdir -p "$(dirname "${REPORT_OUTPUT}")"
  CONFORMANCE_ARGS+=(
    "--report-output=${REPORT_OUTPUT}"
    "--organization=smg-project"
    "--project=smg"
    "--url=https://github.com/smg-project/smg"
    "--version=${SMG_IMAGE_TAG}"
    "--contact=https://github.com/smg-project/smg/issues"
  )
fi

echo "==> Running Gateway API conformance suite (${CONFORMANCE_PROFILES}, features: ${SUPPORTED_FEATURES:-Gateway})"
(
  cd "${SUITE_DIR}"
  go test -v -timeout "${CONFORMANCE_TIMEOUT}" -run "${CONFORMANCE_TEST_REGEX}" \
    ./conformance \
    "${CONFORMANCE_ARGS[@]}"
)
