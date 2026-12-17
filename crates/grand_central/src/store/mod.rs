//! [`MemoryStore`] holds membership, health and leases for the controller.
//! Writers publish a [`StoreSnapshot`] by pointer swap. Decisions read the world and
//! its engine in one load, without reading the tables. The snapshot holds gateway
//! vetoes and, in controller builds, member ids. Only applying a spec replaces the
//! generation ([`MemoryStore::apply`]).
//!
//! Hosts read and write rows through the worker object holder or apply a decided
//! change via [`MemoryStore::follow`]. The holder can read back the reported status
//! via `MemoryStore::told_status`. Worker facts and status stay out of the snapshot.
//! The worker host owns the KV event index, lanes and cursors.
//!
//! - Writes that may race replacement at the same key must name the revision read.
//!   Stale writes are refused, so status changes and probe completions cannot
//!   update a successor.
//! - Once per replica, hosts use [`MemoryStore::counted_by`] to supply the worker count
//!   reader used when a lease books a worker. Neither this call nor [`MemoryStore::epoch`]
//!   reads or writes rows. Decisions call neither.
//! - Lease release is idempotent. The store uses the host's `Instant`. For these instants,
//!   only durations cross the wire. The relay or session stream converts record ages
//!   and deadline offsets at the boundary.
//! - Leases carry the issuing leader's term. A term above the store's fails the term
//!   check (`FAILED_PRECONDITION`). Earlier terms pass, allowing recovery from
//!   gateway `Hello` pages after failover. Credits are rebuilt from `Hello`, never replicated.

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
/// Keys leases, vetoes and completed reports.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[expect(clippy::exhaustive_structs, reason = "its one value is the record")]
pub struct GatewayId(pub u64);

impl GatewayId {
    /// The single principal for a gateway deciding in its own process.
    pub const LOCAL: Self = Self(0);
}

/// The store accepts only generations above the standing one.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
#[error("generation {offered} is not above the standing generation {standing}")]
#[expect(clippy::exhaustive_structs, reason = "its two numbers are the record")]
pub struct StaleGeneration {
    pub standing: u64,
    pub offered: u64,
}
