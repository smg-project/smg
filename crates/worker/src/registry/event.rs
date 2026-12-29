use std::sync::Arc;

use super::WorkerId;
use crate::{identity::basic::Worker, worker::WorkerStatus};

/// Events broadcast when worker state changes.
#[derive(Debug, Clone)]
pub enum WorkerEvent {
    Registered {
        worker_id: WorkerId,
        worker: Arc<dyn Worker>,
    },

    /// The `Arc` is a pre-removal snapshot; the worker is already gone from the registry when this
    /// fires.
    Removed {
        worker_id: WorkerId,
        worker: Arc<dyn Worker>,
    },

    Replaced {
        worker_id: WorkerId,
        old: Arc<dyn Worker>,
        new: Arc<dyn Worker>,
        /// The ids of the models that `old` left and `new` entered at the replacement: one in both
        /// lists was kept. A later refresh of a worker's cards changes neither.
        old_models: Arc<[String]>,
        new_models: Arc<[String]>,
    },

    StatusChanged {
        worker_id: WorkerId,
        worker: Arc<dyn Worker>,
        old_status: WorkerStatus,
        new_status: WorkerStatus,
    },
}

/// What a worker sends when its backend connection completes or it makes contact again after a
/// demotion, so the manager can promote it.
#[derive(Debug, Clone)]
pub struct WorkerConnected {
    pub url: String,
    pub revision: u64,
}

/// What a worker tells the manager's loop from a place without a registry handle.
#[derive(Debug, Clone)]
pub enum WorkerSignal {
    /// The worker's backend connection completed, or a contact came from a
    /// worker demoted while its transport was gone.
    Connected(WorkerConnected),
    /// At most one waits per worker: the worker marks its state at the send and signals again only
    /// once the loop took the mark.
    LivenessMoved { url: String },
}

impl From<WorkerConnected> for WorkerSignal {
    fn from(connected: WorkerConnected) -> Self {
        Self::Connected(connected)
    }
}
