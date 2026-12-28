use std::sync::{
    atomic::{AtomicBool, Ordering},
    Arc,
};

use smg_worker::identity::basic::Worker;
use tracing::warn;

use super::{LoadBalancingPolicy, SelectWorkerInfo};

/// A policy for single-backend deployments that sends every request to the first worker it admits.
#[derive(Debug, Default)]
pub struct PassthroughPolicy {
    warned_multi_worker: AtomicBool,
}

impl PassthroughPolicy {
    pub fn new() -> Self {
        Self::default()
    }
}

impl LoadBalancingPolicy for PassthroughPolicy {
    fn select_worker(&self, workers: &[Arc<dyn Worker>], info: &SelectWorkerInfo) -> Option<usize> {
        if workers.len() > 1 && !self.warned_multi_worker.swap(true, Ordering::Relaxed) {
            warn!(
                worker_count = workers.len(),
                "passthrough policy is intended for single-backend serving but multiple workers \
                 are registered; only the first healthy worker will receive traffic"
            );
        }

        workers
            .iter()
            .position(|worker| super::is_pre_admitted() || info.admits(worker.routing_state()))
    }

    fn hears_request_complete(&self) -> bool {
        false
    }

    fn name(&self) -> &'static str {
        "passthrough"
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

#[cfg(test)]
#[path = "../../tests/unit/policies/passthrough/tests.rs"]
mod tests;
