//! The DP minimum-tokens policy: for an engine that takes an external DP
//! dispatch, the rank with the lowest token load. The pick adds the
//! request's estimated tokens to that rank's cached load, so the picks
//! before the next load report count what was already sent its way.

use std::sync::Arc;

use smg_worker::{
    identity::basic::{ConnectionMode, RuntimeType, Worker, WorkerType},
    load::monitor::WorkerLoadManager,
};

use super::DPRankLoadPolicy;

#[derive(Debug)]
pub struct MinimumTokensPolicy {
    worker_load_manager: Option<Arc<WorkerLoadManager>>,
}

impl MinimumTokensPolicy {
    pub fn new(worker_load_manager: Option<Arc<WorkerLoadManager>>) -> Self {
        Self {
            worker_load_manager,
        }
    }
}

impl DPRankLoadPolicy for MinimumTokensPolicy {
    fn select_dp_rank(&self, worker: &dyn Worker, estimated_cost: isize) -> Option<isize> {
        let loads = self.worker_load_manager.as_ref()?;
        // A grouped SGLang prefill follows bootstrap_room % dp_size. Only pick
        // a rank for which the HTTP router can mint a matching room.
        let width = if *worker.connection_mode() == ConnectionMode::Http
            && worker.metadata().spec.runtime_type == RuntimeType::Sglang
            && *worker.worker_type() == WorkerType::Prefill
            && worker.dp_rank().is_none()
        {
            Some(worker.dp_size().filter(|&size| {
                size > 0 && i64::try_from(size).is_ok_and(|size| size < i64::MAX)
            })?)
        } else {
            None
        };
        loads.select_and_increment_dp_load_within(worker, estimated_cost, width)
    }
}
