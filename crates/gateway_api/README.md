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
