//! Each controller replica mirrors standing membership rows, one worker object per row.
//! The host supplies the registry and engine. Row writers update the registry only via [`Objects`].
//! After `Objects::follow_as`, putting a row only another gateway can dial creates just an entry.
//!
//! - [`RowRevision`] and facts the object cannot represent stay beside it for `Objects::row_of`.
//!   An in-place replacement can inherit running state and status.
//! - [`object()`] builds from a row. [`facts()`] reads a worker over a standing row or defaults.
//!   Decisions read zone, priority, running limits and encode offers from rows. `Objects::lent`
//!   lends vision and demand facts with each list. Collectors use the row id for signals and reach.
//! - Connect, drain and [`HealthAdapter`] report the object's status to the store. Writing the
//!   store's status table alone does not move the object. Both registration paths preserve an
//!   omitted KV engine id within the same life if row bounds permit (`keep_engine_id`).
//! - The host can supply an engine connector and override the worker crate's breaker defaults.
//!   Only the controller's own discovery rows can take its worker key. See
//!   [`Objects::with_http_clients`] for certificate scope and [`Objects::with_overload_thresholds`]
//!   for threshold defaults. [`Objects::with_host_local_unchecked`] disables probes for rows
//!   reachable only by one gateway.
//! - The host drives [`KvFeed::run`] and starts [`load_monitor`] where decisions read its snapshot.
//!   [`Objects::with_kv_tables`] ties index lanes to row lifetimes. Each replica runs [`KvAdapter`]
//!   on its own streams, tracking cache groups as the gateway does. The controller lends the same
//!   indexes to its engine through `kv_read`. See [`SkipReason`] for event feed exclusions.
//!
//! The controller supplies a [`MembershipWriter`] for a replica that may lead. A store alone has
//! none. [`registration_into_store`] hands the writer each local worker with its row.
//! [`removal_from_store`] drains selected rows and waits for workers to settle before removal.

mod found;
mod health;
mod kv;
mod kv_cursor;
mod kv_feed;
#[cfg(feature = "controller")]
mod kv_read;
mod kv_tables;
mod lead;
mod loads;
mod members;
mod membership_writer;
mod object;
mod objects;
#[cfg(feature = "in-process")]
pub(crate) mod reach;
mod remainder;
#[cfg(feature = "controller")]
mod sent_trees;
pub(crate) mod steps;

pub use found::{facts, pairing_descriptor};
#[cfg(feature = "controller")]
pub(crate) use found::{stated, takes_images, unstated_end};
pub use health::HealthAdapter;
pub use kv::{KvAdapter, KvHost, SkipReason};
pub use kv_feed::KvFeed;
#[cfg(feature = "controller")]
pub(crate) use kv_read::EventIndexes;
pub use kv_tables::KvTables;
pub use lead::{Lead, SoleLead};
pub use loads::load_monitor;
#[cfg(feature = "controller")]
pub(crate) use loads::monitor_with_writer;
pub use members::Members;
#[cfg(feature = "in-process")]
pub use members::{EncodeColumns, OpenAdmission};
#[cfg(feature = "controller")]
pub(crate) use membership_writer::{
    asks_events_under, awaits_connect, drain, keep_engine_id, lay, lay_one, lay_ready, stating,
    take, Ready, Stated, Turn,
};
pub use membership_writer::{
    MembershipWriteOutcome, MembershipWriteRefused, MembershipWriter, Over, Precondition, Remover,
    RowRevision,
};
pub use object::object;
#[cfg(feature = "controller")]
pub(crate) use object::{dial_address, is_https_url, runtime, wire_number};
#[cfg(feature = "follower")]
pub(crate) use objects::HeldRows;
#[cfg(feature = "controller")]
pub(crate) use objects::LeavingRead;
pub use objects::Objects;
#[cfg(feature = "controller")]
pub(crate) use objects::RowLent;
#[cfg(all(test, feature = "follower"))]
pub(crate) use objects::OBJECT_LOOKUPS;
#[cfg(all(test, feature = "follower"))]
pub(crate) use objects::PEER_PROBES;
#[cfg(all(test, feature = "controller"))]
pub(crate) use objects::{take_remainders_calls, take_row_lent_reads};
#[cfg(feature = "controller")]
pub(crate) use sent_trees::SentTrees;
pub use steps::{
    registrant_of, registration_into_store, removal_from_store, remover_of, RegistrantError,
    DRAIN_WORKERS_IN_STORE_STEP, REMOVE_WORKERS_FROM_STORE_STEP, WRITE_WORKERS_TO_STORE_STEP,
};

/// The provider name used by the host's own discovery source.
pub const DISCOVERY: &str = "discovery";

#[cfg(all(test, feature = "controller"))]
#[path = "../tests/unit/worker_host/tests.rs"]
pub(crate) mod tests;
