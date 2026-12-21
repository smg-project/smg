use std::{collections::HashSet, sync::Arc};

use openai_protocol::worker::WorkerSpec;
use smg_worker::{
    identity::{basic::Worker, endpoint::EndpointKey},
    jobs::WorkerJobs,
    registry::{WorkerId, WorkerOrigin},
};

/// The host of worker discovery: the process whose registry a provider's workers are reconciled
/// against, and whose job queue takes what a pass finds to register and to remove.
pub trait DiscoveryHost: Send + Sync + 'static {
    /// The registered workers the host lists, with their ids. A host may leave out rows.
    fn workers(&self) -> Vec<(WorkerId, Arc<dyn Worker>)>;

    /// Where the registration of `worker_id` came from.
    fn origin_of(&self, worker_id: &WorkerId) -> Option<WorkerOrigin>;

    /// Write onto `spec` what the host sets on every worker discovery registers: the credential its
    /// workers are called with, and the budget of connection attempts.
    fn stamp(&self, spec: &mut WorkerSpec);

    /// `None` until the job queue stands: a pass then defers what it found.
    fn jobs(&self) -> Option<Arc<dyn WorkerJobs>>;

    /// Endpoints the host asks this pass to re-register if still desired, while keeping their
    /// standing workers visible for removal if unpublished.
    fn refresh_owed(&self, _is_desired: &dyn Fn(&EndpointKey) -> bool) -> HashSet<EndpointKey> {
        HashSet::new()
    }
}
