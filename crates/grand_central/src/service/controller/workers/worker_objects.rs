//! The replica's worker objects under the controller: their holder over
//! the controller's store, the lead of a replica that elects, and the
//! health probes and the load monitor it runs while it leads.

mod holder;
mod lead;
mod load_monitor;
mod prober;

// The discovery's jobs build their clients under the replica's settings,
// which stand in one place.
#[cfg(feature = "discovery")]
pub(crate) use holder::{http_clients, REQUEST_TIMEOUT_SECS};
pub(crate) use holder::{FoundDial, WorkerObjects};
pub(crate) use lead::ElectedLead;
pub(crate) use load_monitor::LoadMonitor;
pub(crate) use prober::Prober;

#[cfg(all(test, feature = "discovery"))]
#[path = "../../../../tests/unit/service/controller/workers/worker_objects/tests.rs"]
pub(super) mod tests;
