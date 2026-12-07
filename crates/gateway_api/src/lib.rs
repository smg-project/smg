//! Kubernetes Gateway API and Gateway API Inference Extension support for SMG.
//!
//! [`crds`] holds the Kubernetes resource types the gateway reads: the
//! `GatewayClass`, `Gateway` and `HTTPRoute` of the Gateway API (v1, release v1.5)
//! and the `InferencePool` of the Inference Extension (v1, release v1.5, with
//! `endpointPickerRef` optional from GAIE v1.6.0 on where the gateway picks
//! natively when unset).
//!
//! [`matcher`] is the compiled routing table a request is matched against,
//! with the weighted choice of a backend; [`compiler`] validates resources
//! and builds that state; [`snapshot`] swaps it lock-free and defines
//! [`Leadership`]; [`status`] merges conditions without dropping transition
//! times; and [`controller`] (behind the `kubernetes` feature) runs the
//! watches and leader-gated status writer.

pub mod compiler;
#[cfg(feature = "kubernetes")]
pub mod controller;
pub mod crds;
mod key;
pub mod matcher;
pub mod snapshot;
pub mod status;

#[cfg(feature = "kubernetes")]
pub use controller::{inputs_fingerprint, GatewayController, GatewayControllerConfig};
pub use key::ObjectKey;
pub use snapshot::{
    snapshot_channel, AlwaysLeader, GatewaySnapshotHandle, GatewaySnapshotPublisher, Leadership,
    LeadershipFn,
};
