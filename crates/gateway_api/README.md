# smg-gateway-api

Kubernetes [Gateway API](https://gateway-api.sigs.k8s.io/) (v1, release v1.5) and
[Gateway API Inference Extension](https://gateway-api-inference-extension.sigs.k8s.io/)
(v1, release v1.5; `endpointPickerRef` is required through GAIE v1.5 and optional
from GAIE v1.6.0 on, where the gateway picks natively when unset) CRD types for SMG.

- `crds`: the `GatewayClass`, `Gateway`, `HTTPRoute` and `InferencePool`
  resource types, as `kube` custom resources.
