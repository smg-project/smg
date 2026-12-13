//! Report requirements of a registration before its first request.

use std::sync::Arc;

use smg_worker::{
    identity::basic::{ConnectionMode, Worker, WorkerType},
    registry::worker_model_ids,
    UNKNOWN_MODEL_ID,
};

use super::{DecisionClock, Engine, LoadLimits, LoadSnapshot, Phase};
use crate::document::ViewLists;

fn pools(worker: &dyn Worker) -> &'static [(Phase, usize)] {
    match worker.worker_type() {
        WorkerType::Regular => &[(Phase::Single, 0)],
        // HTTP prefills also serve single-worker token counts.
        WorkerType::Prefill if *worker.connection_mode() == ConnectionMode::Http => {
            &[(Phase::Prefill, 0), (Phase::Single, 0)]
        }
        WorkerType::Prefill => &[(Phase::Prefill, 0)],
        WorkerType::Decode => &[(Phase::Prefill, 1)],
        WorkerType::Encode => &[(Phase::Prefill, LoadLimits::ENCODERS)],
    }
}

impl Engine {
    pub(crate) fn missing_load_reports<'w>(
        &self,
        lists: &ViewLists,
        loads: Option<&LoadSnapshot>,
        clock: &DecisionClock,
        now_micros: u64,
        healthy: impl IntoIterator<Item = (&'w Arc<dyn Worker>, Vec<String>)>,
        mut missing: impl FnMut(&dyn Worker, Vec<String>),
    ) {
        let Some(admitted) = self.admitted().filter(|on| on.has_load_limits()) else {
            return;
        };
        for (worker, mut models) in healthy {
            let pools = pools(worker.as_ref());
            let missing_report = admitted.missing_report(worker, loads, clock, now_micros);
            let waits = |model: &str| {
                pools.iter().any(|&(phase, pool)| {
                    let Some((index, _, mask)) = self.admission_for(model, phase) else {
                        return false;
                    };
                    self.plan_places(model, phase)
                        && (mask == 0 || lists.matches_labels(mask, &worker.metadata().spec.labels))
                        && missing_report(index, pool)
                })
            };
            // The fleet can include a worker before the model index does.
            models.extend(worker_model_ids(worker));
            models.sort_unstable();
            models.dedup();
            models.retain(|model| waits(model));
            if models.is_empty() {
                if !waits(UNKNOWN_MODEL_ID) {
                    continue;
                }
                models.push(UNKNOWN_MODEL_ID.to_owned());
            }
            missing(worker.as_ref(), models);
        }
    }
}
