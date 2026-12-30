//! Kubernetes Gateway API and Gateway API Inference Extension support for SMG.

pub mod compiler;
#[cfg(feature = "kubernetes")]
pub mod controller;
pub mod crds;
mod key;
#[cfg(feature = "kubernetes")]
pub mod lease;
pub mod matcher;
pub mod snapshot;
pub mod status;

#[cfg(feature = "kubernetes")]
pub use controller::{inputs_fingerprint, GatewayController, GatewayControllerConfig};
pub use key::ObjectKey;
#[cfg(feature = "kubernetes")]
pub use lease::{
    build_acquire_lease, build_release_lease, build_renew_lease, is_held_by, LeaseConfigError,
    LeaseElector, LeaseElectorConfig, LeaseLeadership, LeaseObserver, DEFAULT_LEASE_DURATION,
    DEFAULT_RENEW_INTERVAL, DEFAULT_RETRY_PERIOD,
};
pub use snapshot::{
    snapshot_channel, AlwaysLeader, GatewaySnapshotHandle, GatewaySnapshotPublisher, Leadership,
    LeadershipFn,
};
