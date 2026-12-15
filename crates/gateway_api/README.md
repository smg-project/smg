# smg-gateway-api

Kubernetes [Gateway API](https://gateway-api.sigs.k8s.io/) (v1, release v1.5) and
[Gateway API Inference Extension](https://gateway-api-inference-extension.sigs.k8s.io/)
(v1, release v1.5; `endpointPickerRef` is required through GAIE v1.5 and optional
from GAIE v1.6.0 on, where the gateway picks natively when unset) support for SMG.

- `crds`: the `GatewayClass`, `Gateway`, `HTTPRoute`, `ReferenceGrant`,
  `BackendTLSPolicy`, and `InferencePool` resource types, as `kube` custom
  resources.
- `matcher`: compiled routing table, listener/hostname matching, Gateway API
  precedence, and deterministic weighted backend selection.
- `compiler`: pure fail-closed validation, route compilation, and status
  generation; anything the gateway cannot honor exactly is refused, never
  served best effort.
- `snapshot` / `status`: lock-free `ArcSwap` state handle, `Leadership`
  trait, and transition-time-preserving status merge.
- `controller` (`kubernetes` feature): `kube::runtime` reflector watches,
  debounced recompilation, and leader-gated status writer.
- `lease` (`kubernetes` feature): `coordination.k8s.io/v1` `Lease`-based leader
  election (`LeaseElector`, `LeaseElectorConfig`, `LeaseObserver`, and
  time-bounded `LeaseLeadership` implementing `Leadership`).

## Enabling in `smg`

Gateway API mode in `model_gateway` is opt-in at both compile time and runtime:

```bash
cargo build --release -p smg --bin smg --features gateway-api

./target/release/smg \
  --admin-port 30001 \
  --gateway-api \
  --gateway-name default/my-gateway \
  --gateway-class-name smg \
  --gateway-watch-secrets \
  --gateway-watch-backend-tls
```

- Both the Gateway API standard CRDs and the GAIE `InferencePool` CRD must be
  installed and Established on the cluster (the controller always watches
  `InferencePool` and publishes no state until every watch lists once).
- `--gateway-api`, `--gateway-name <namespace>/<name>`, and `--admin-port <port>`
  are required when enabling Gateway API mode (admin/control-plane routes and
  probes stay isolated from data listeners; `--health-check-port` is also
  supported).
- Optional flags: `--gateway-class-name` (default `smg`),
  `--gateway-controller-name` (default `smg.ai/gateway-controller`),
  `--gateway-lease-name`, `--gateway-address` (repeatable; publishes
  `Gateway.status.addresses`), `--gateway-endpoint-picker`
  (`[namespace/]service[:port]`; accepts `InferencePool.spec.endpointPickerRef`
  pointing at SMG's own Service for GAIE <=v1.5 pools, while GAIE >=v1.6 pools
  can omit `endpointPickerRef`), `--gateway-watch-secrets`, and
  `--gateway-watch-backend-tls` (also watches `ConfigMap` CA bundles for
  frontend mTLS `Gateway.spec.tls.frontend`).
- For Kubernetes deployment via Helm, see
  [`deploy/helm/smg/README.md`](../../deploy/helm/smg/README.md#gateway-api)
  and [`with-gateway-api.yaml`](../../deploy/helm/smg/examples/with-gateway-api.yaml).
- For running the upstream Gateway API conformance suite locally on `kind`, see
  [`scripts/gateway_api_conformance.sh`](../../scripts/gateway_api_conformance.sh)
  and [`.github/workflows/gateway-api-conformance.yml`](../../.github/workflows/gateway-api-conformance.yml).
