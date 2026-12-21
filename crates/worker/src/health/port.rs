use crate::{registry::WorkerId, worker::WorkerStatus};

/// What a probe's outcome did to the worker's status.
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
    /// Apply one probe's pass or fail and say whether the status moved, stood, or the probe was for
    /// an old revision (`Stale`).
    fn probe_outcome(
        &self,
        worker_id: &WorkerId,
        passed: bool,
        revision: u64,
        launched: WorkerStatus,
    ) -> ProbeAnswer;

    /// Bring the worker at `revision` into service on its connect signal, giving the old and new
    /// status, or `None` when nothing moved; not called where a probe decides.
    fn connected(
        &self,
        worker_id: &WorkerId,
        revision: u64,
    ) -> Option<(WorkerStatus, WorkerStatus)>;

    /// The call carries no reading: a sink that keeps the veto elsewhere reads it on the worker
    /// object at its own write, so of two calls the later read stands.
    fn liveness_moved(&self, _worker_id: &WorkerId, _revision: u64) {}
}
