use std::sync::Arc;

use openai_protocol::worker::WorkerSpec;
use smg_worker::{
    identity::basic::Worker,
    jobs::WorkerJobs,
    registry::{WorkerId, WorkerOrigin},
};

pub trait DiscoveryHost: Send + Sync + 'static {
    /// The registered workers the host lists, with their ids. A host may leave out rows.
    fn workers(&self) -> Vec<(WorkerId, Arc<dyn Worker>)>;

    fn origin_of(&self, worker_id: &WorkerId) -> Option<WorkerOrigin>;

    fn stamp(&self, spec: &mut WorkerSpec);

    /// `None` until the job queue stands: a pass then defers what it found.
    fn jobs(&self) -> Option<Arc<dyn WorkerJobs>>;
}
