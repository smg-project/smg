use std::sync::Arc;

use super::WorkerId;
use crate::{identity::basic::Worker, worker::WorkerStatus};

/// The `Arc` is a pre-removal snapshot; the worker is already gone from the registry when the event
/// fires.
#[derive(Debug, Clone)]
pub enum WorkerEvent {
    Registered {
        worker_id: WorkerId,
        worker: Arc<dyn Worker>,
    },

    Removed {
        worker_id: WorkerId,
        worker: Arc<dyn Worker>,
    },

    Replaced {
        worker_id: WorkerId,
        old: Arc<dyn Worker>,
        new: Arc<dyn Worker>,
    },

    StatusChanged {
        worker_id: WorkerId,
        worker: Arc<dyn Worker>,
        old_status: WorkerStatus,
        new_status: WorkerStatus,
    },
}

#[derive(Debug, Clone)]
pub struct WorkerConnected {
    pub url: String,
    pub revision: u64,
}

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
