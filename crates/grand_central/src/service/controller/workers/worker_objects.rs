mod holder;
mod lead;
mod load_monitor;
mod prober;

#[cfg(feature = "discovery")]
pub(crate) use holder::{http_clients, REQUEST_TIMEOUT_SECS};
pub(crate) use holder::{FoundDial, WorkerObjects};
pub(crate) use lead::ElectedLead;
pub(crate) use load_monitor::LoadMonitor;
pub(crate) use prober::Prober;

#[cfg(all(test, feature = "discovery"))]
#[path = "../../../../tests/unit/service/controller/workers/worker_objects/tests.rs"]
pub(super) mod tests;
