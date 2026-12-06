# smg-gateway-api

Kubernetes [Gateway API](https://gateway-api.sigs.k8s.io/) (v1, release v1.5) and
[Gateway API Inference Extension](https://gateway-api-inference-extension.sigs.k8s.io/)
(v1, release v1.5; `endpointPickerRef` is required through GAIE v1.5 and optional
from GAIE v1.6.0 on, where the gateway picks natively when unset) support for SMG.

- `crds`: the `GatewayClass`, `Gateway`, `HTTPRoute` and `InferencePool`
  resource types, as `kube` custom resources.
- `matcher`: the compiled routing table a request is matched against, in
  Gateway API precedence order, with the weighted choice of a backend.
- `compiler::rule`: the translation of an `HTTPRoute` rule's matches,
  filters and timeouts into the routing table; anything the gateway cannot
  honor exactly is refused, never served best effort.
