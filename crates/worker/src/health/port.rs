use crate::{registry::WorkerId, worker::WorkerStatus};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ProbeAnswer {
    Moved {
        old: WorkerStatus,
        new: WorkerStatus,
    },
    Stood(WorkerStatus),
    Stale,
}

/// The schedule reads the status on the worker object, so a sink keeping it elsewhere writes it
/// there first via the registry's guarded transition, never the worker's own setter.
pub trait HealthSink: Send + Sync {
    fn probe_outcome(
        &self,
        worker_id: &WorkerId,
        passed: bool,
        revision: u64,
        launched: WorkerStatus,
    ) -> ProbeAnswer;

    fn connected(
        &self,
        worker_id: &WorkerId,
        revision: u64,
    ) -> Option<(WorkerStatus, WorkerStatus)>;

    /// The call carries no reading: a sink that keeps the veto elsewhere reads it on the worker
    /// object at its own write, so of two calls the later read stands.
    fn liveness_moved(&self, _worker_id: &WorkerId, _revision: u64) {}
}
