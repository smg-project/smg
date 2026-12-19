//! Events emitted by [`WorkerRegistry`](crate::registry::WorkerRegistry) on state mutations.

use std::sync::Arc;

use super::WorkerId;
use crate::{identity::basic::Worker, worker::WorkerStatus};

/// Events broadcast when worker state changes.
///
/// Each event carries the `Arc<dyn Worker>`, so subscribers need not re-query the registry.
/// For `Removed` the worker is already gone from the registry when the event fires.
#[derive(Debug, Clone)]
pub enum WorkerEvent {
    Registered {
        worker_id: WorkerId,
        worker: Arc<dyn Worker>,
    },

    /// The `Arc` is a pre-removal snapshot.
    Removed {
        worker_id: WorkerId,
        worker: Arc<dyn Worker>,
    },

    /// A worker was replaced (same URL, new worker object — e.g. property update).
    Replaced {
        worker_id: WorkerId,
        old: Arc<dyn Worker>,
        new: Arc<dyn Worker>,
    },

    /// A lifecycle status change (Pending→Ready, Ready→NotReady, etc.).
    StatusChanged {
        worker_id: WorkerId,
        worker: Arc<dyn Worker>,
        old_status: WorkerStatus,
        new_status: WorkerStatus,
    },
}

/// One-shot signal a worker fires when its backend connection completes, so the manager
/// can promote it to `Ready` without waiting for the next health poll.
///
/// Point-to-point, not a broadcast: the handshake task has no registry handle, so it
/// carries the worker's URL and the revision captured when the handshake began. The
/// manager promotes only if that revision still matches (a same-URL replacement that
/// raced ahead discards the signal).
#[derive(Debug, Clone)]
pub struct WorkerConnected {
    pub url: String,
    pub revision: u64,
}

/// What a worker tells the manager's loop from a place without a registry handle. Both
/// ride one unbounded channel, whose sender the registry hands each worker built for it
/// ([`WorkerRegistry::connect_signal_sender`][sender]).
///
/// [sender]: crate::registry::WorkerRegistry::connect_signal_sender
#[derive(Debug, Clone)]
pub enum WorkerSignal {
    /// The worker's backend connection completed, or a contact came from a
    /// worker demoted while its transport was gone.
    Connected(WorkerConnected),
    /// The liveness veto of the worker at `url` was set, changed its reason, or was
    /// cleared. It carries no reading and no revision: the loop resolves the URL to the
    /// worker now at it and tells its health sink, which reads the veto on the object
    /// ([`HealthSink::liveness_moved`][told]). At most one waits per worker, whoever reads
    /// the channel: the worker marks its state at the send and signals again only once the
    /// loop took the mark.
    ///
    /// [told]: crate::health::port::HealthSink::liveness_moved
    LivenessMoved { url: String },
}

impl From<WorkerConnected> for WorkerSignal {
    fn from(connected: WorkerConnected) -> Self {
        Self::Connected(connected)
    }
}
