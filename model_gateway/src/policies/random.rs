use std::sync::Arc;

use rand::RngExt;
use smg_worker::identity::basic::Worker;

use super::{draw_eligible, get_healthy_worker_indices, LoadBalancingPolicy, SelectWorkerInfo};

#[derive(Debug, Default)]
pub struct RandomPolicy;

impl RandomPolicy {
    pub fn new() -> Self {
        Self
    }
}

impl LoadBalancingPolicy for RandomPolicy {
    fn select_worker(&self, workers: &[Arc<dyn Worker>], info: &SelectWorkerInfo) -> Option<usize> {
        draw_eligible(workers, info, None).or_else(|| {
            let healthy_indices = get_healthy_worker_indices(workers, info);
            (!healthy_indices.is_empty())
                .then(|| healthy_indices[rand::rng().random_range(0..healthy_indices.len())])
        })
    }

    fn hears_request_complete(&self) -> bool {
        false
    }

    fn name(&self) -> &'static str {
        "random"
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

#[cfg(test)]
#[path = "../../tests/unit/policies/random/tests.rs"]
mod tests;
