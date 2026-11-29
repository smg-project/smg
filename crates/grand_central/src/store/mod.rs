//! The store ingress (design 3, 5.1 and appendix A): the contracts through
//! which the controller's store is fed, and through which a gateway in the
//! embedded mode feeds the same store from its own process.
//!
//! The store holds what a decision reads and nothing a request path writes:
//! membership, health and leases. Every path that writes it
//! today ends in one of these sinks, so the drivers that move into the
//! controller (discovery, the handshake, the prober) and the gateway's own
//! copies of them in the embedded mode speak one set of traits:
//!
//! | trait | who calls | how often |
//! |---|---|---|
//! | [`WorkersStore`] | a host for the epoch of the store's last write, and the holder of its worker objects for a row's count. The trait reads no row and holds no write: a host reads a row off that holder and writes one through it, or writes one as a decided change ([`MemoryStore::follow`]). A row's told status the holder reads off the crate's own store (`MemoryStore::told_status`) | in this repository: the count per object laid and per row that stands at a cut laid whole; the epoch per membership call, per veto frame at a gateway's ceiling and per turn of a controller to ready. No decision calls it |
//! | [`HealthSink`] | every gateway's vetoes. A worker's status is its worker object's word, told by the holder of the objects | per veto a gateway sets or lifts |
//! | [`LeasesStore`] | every decision, dispatch and completion report, the dispatch-deadline sweep, `Hello` pages | two to three frames per request |
//!
//! KV events are not among them: their index, its lanes and its cursors are
//! the worker host's, beside the worker objects whose rows they follow.
//!
//! Rules every implementation keeps:
//!
//! - **Revision guards.** A write that may race a replacement of the same
//!   registration key names the row revision it read; a stale one is refused
//!   (`None`), never applied to the successor. The registry's status
//!   transitions and probe completions work this way today.
//! - **Late and duplicate records.** A release of a lease is idempotent.
//! - **Instants.** The store is in-process; its instants are the host's
//!   `Instant`. The wire carries durations only (a record's age, a lease's
//!   deadline as an offset), converted at the edge by the relay or the
//!   session stream.
//! - **The fencing term.** A lease carries the term of the leader that issued
//!   it. A record whose term is above the store's own is refused (the wire's
//!   `FAILED_PRECONDITION`); one below it is kept, as a lease restored from a
//!   gateway's `Hello` pages after a failover is. Credits are rebuilt from
//!   `Hello`, never replicated.
//!
//! [`MemoryStore`] is the one-process store behind every trait: the
//! controller's own store once its drivers move in, and the double the
//! contract tests run over. A gateway in the embedded mode implements the
//! same traits over the structures it already holds.
//!
//! A decision reads none of the tables behind those traits. The store
//! derives a [`StoreSnapshot`] from them (each gateway's standing vetoes
//! and each member's slot, with no row of a worker's facts or status) and
//! publishes it by pointer swap: `snapshot` holds the read side. Every
//! world is published under the generation the store holds, which
//! [`MemoryStore::apply`] alone replaces: a decision reads the world and its
//! engine in one load.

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
mod tests;

pub use applied::EngineFaults;
pub use encoding::{EncodeHandoff, EncodeOffer};
#[cfg(feature = "worker-host")]
pub(crate) use health::LeadWord;
pub use health::{HealthSink, HealthWrite, VetoWrite};
pub use journal::{Journal, Position};
pub use leases::{
    DecodeMark, DecodeSide, LeaseRecord, LeaseRefused, LeaseState, LeasesStore, PickRecord, Sides,
};
#[cfg(feature = "controller")]
pub(crate) use memory::DecodeIssue;
pub use memory::{AtWork, Hand, LookOutcome, MemoryStore, StoreCheckpoint, StoreStats, Wake};
pub use snapshot::{OutsideLists, StoreSnapshot, PUBLISH_WINDOW};
pub use workers::{
    identity, identity_of, token, HealthPolicy, MembershipChange, Overload, ProviderKey,
    ProviderKeyError, Reachability, Registrant, Signals, WorkerFacts, WorkerPatch, WorkerRow,
    WorkerStatus, WorkersStore,
};

// What stands in this file itself: a record that several modules of the
// store and their callers name by the store's path, and that has no method
// of its own.

/// The verified identity of a gateway: the fingerprint of the subject its
/// session was authenticated as, never a message field. Leases, vetoes and
/// completed reports are keyed by it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[expect(clippy::exhaustive_structs, reason = "its one value is the record")]
pub struct GatewayId(pub u64);

impl GatewayId {
    /// The gateway deciding in its own process: the embedded mode's one
    /// principal.
    pub const LOCAL: Self = Self(0);
}

/// Why a generation was not applied: its number is not above the standing
/// one. The store's number only rises.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
#[error("generation {offered} is not above the standing generation {standing}")]
#[expect(clippy::exhaustive_structs, reason = "its two numbers are the record")]
pub struct StaleGeneration {
    /// The number of the generation the store holds.
    pub standing: u64,
    /// The number of the generation that was offered.
    pub offered: u64,
}
