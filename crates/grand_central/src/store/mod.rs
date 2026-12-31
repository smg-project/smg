//! [`MemoryStore`] holds membership, health and leases for the controller; writers publish a
//! [`StoreSnapshot`] by pointer swap.

pub(crate) mod applied;
pub(crate) mod encoding;
pub(crate) mod health;
pub(crate) mod journal;
pub(crate) mod leases;
pub mod membership;
pub(crate) mod memory;
pub mod pairing;
pub(crate) mod snapshot;
pub(crate) mod workers;

#[cfg(test)]
#[path = "../../tests/unit/store/tests/mod.rs"]
pub(crate) mod tests;

pub use applied::EngineFaults;
pub use encoding::{EncodeHandoff, EncodeOffer};
#[cfg(feature = "worker-host")]
pub(crate) use health::LeadWord;
pub use health::{HealthWrite, VetoWrite};
pub use journal::{Journal, Position};
pub use leases::{
    DecodeMark, DecodeSide, LeaseRecord, LeaseRefused, LeaseState, PickRecord, Sides,
};
#[cfg(any(all(test, feature = "worker-host"), feature = "controller"))]
pub(crate) use memory::RestoredSpec;
pub use memory::{AtWork, Hand, LookOutcome, MemoryStore, StoreCheckpoint, StoreStats};
#[cfg(feature = "controller")]
pub(crate) use memory::{DecodeIssue, Listed};
pub use snapshot::StoreSnapshot;
pub use workers::{
    identity, identity_of, token, HealthPolicy, HttpVersion, MembershipChange, Overload,
    ProviderKey, ProviderKeyError, Reachability, Registrant, Signals, WorkerFacts, WorkerPatch,
    WorkerRow, WorkerStatus,
};

/// Fingerprint of the authenticated session subject, never a message field.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[expect(clippy::exhaustive_structs, reason = "its one value is the record")]
pub struct GatewayId(pub u64);

impl GatewayId {
    /// The single principal for a gateway deciding in its own process.
    pub const LOCAL: Self = Self(0);
}

/// The refusal of a generation that is not above the store's standing generation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
#[error("generation {offered} is not above the standing generation {standing}")]
#[expect(clippy::exhaustive_structs, reason = "its two numbers are the record")]
pub struct StaleGeneration {
    pub standing: u64,
    pub offered: u64,
}
