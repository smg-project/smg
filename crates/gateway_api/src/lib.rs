//! Kubernetes Gateway API and Gateway API Inference Extension support for SMG.
//!
//! [`crds`] holds the Kubernetes resource types the gateway reads: the
//! `GatewayClass`, `Gateway` and `HTTPRoute` of the Gateway API (v1, release v1.5)
//! and the `InferencePool` of the Inference Extension (v1, release v1.5, with
//! `endpointPickerRef` optional from GAIE v1.6.0 on where the gateway picks
//! natively when unset).
//!
//! [`matcher`] is the compiled routing table a request is matched against,
//! with the weighted choice of a backend; [`compiler::rule`] translates the
//! matches, filters and timeouts of a route's rules into it.

pub mod compiler;
pub mod crds;
mod key;
pub mod matcher;

pub use key::ObjectKey;
