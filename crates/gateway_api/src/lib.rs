//! Kubernetes Gateway API and Gateway API Inference Extension CRD types for SMG.
//!
//! [`crds`] holds the Kubernetes resource types the gateway reads: the
//! `GatewayClass`, `Gateway` and `HTTPRoute` of the Gateway API (v1, release v1.5)
//! and the `InferencePool` of the Inference Extension (v1, release v1.5, with
//! `endpointPickerRef` optional from GAIE v1.6.0 on where the gateway picks
//! natively when unset).

pub mod crds;
