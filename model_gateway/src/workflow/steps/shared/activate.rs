use std::sync::Arc;

use async_trait::async_trait;
use openai_protocol::worker::WorkerStatus;
use smg_worker::{
    identity::basic::{ConnectionMode, Worker},
    registry::WorkerId,
};
use tracing::{debug, info};
use wfaas::{
    StepExecutor, StepId, StepResult, WorkflowContext, WorkflowData, WorkflowError, WorkflowResult,
};

use crate::workflow::data::{require_app_context, WorkerRegistrationData, WorkerRegistrationMode};

/// Marks a registration's workers Ready, except a ZMQ worker, which stays Pending until its
/// backend handshake completes.
pub struct ActivateWorkersStep;

pub(crate) const ACTIVATE_WORKERS_STEP: &str = "activate_workers";

/// ZMQ workers stay Pending until their backend handshake completes: Ready now would route to a
/// socket the engine has not dialed.
fn activation_status(worker: &Arc<dyn Worker>) -> Option<WorkerStatus> {
    if *worker.connection_mode() == ConnectionMode::Zmq {
        return None;
    }
    (worker.status() != WorkerStatus::Ready).then_some(WorkerStatus::Ready)
}

/// A replacement adopts the replaced worker's runtime state, so the two share one; a worker
/// registered after a removal has its own.
fn registered_or_successor(held: &Arc<dyn Worker>, registered: &Arc<dyn Worker>) -> bool {
    Arc::ptr_eq(held, registered)
        || matches!(
            (held.runtime_state(), registered.runtime_state()),
            (Some(theirs), Some(ours)) if Arc::ptr_eq(&theirs, &ours)
        )
}

#[async_trait]
impl<D: WorkerRegistrationData + WorkflowData> StepExecutor<D> for ActivateWorkersStep {
    async fn execute(&self, context: &mut WorkflowContext<D>) -> WorkflowResult<StepResult> {
        let app_context = require_app_context(context.data.get_app_context())?.clone();

        let workers = context
            .data
            .get_actual_workers()
            .ok_or_else(|| WorkflowError::ContextValueNotFound("workers".to_string()))?;

        let registry = &app_context.worker_registry;
        let mut activated = 0;
        for worker in workers {
            // A PUT's replacement shares the replaced worker's status, so a removal's Draining
            // mark written behind the PUT stands and fails the step (decided under the lock).
            if let WorkerRegistrationMode::ReplaceById { worker_id, .. } =
                context.data.registration_mode()
            {
                let worker_id = WorkerId::from_string(worker_id);
                let status = activation_status(worker);
                let decide = |held: &Arc<dyn Worker>| {
                    let mine = Arc::ptr_eq(held, worker);
                    let leaving = mine && held.status() == WorkerStatus::Draining;
                    (leaving, status.filter(|_| mine && !leaving))
                };
                // The revision is only a precondition (`ptr_eq` is the identity test); a mesh
                // publication can raise it in place behind the read, so it is read once more.
                let activate = || {
                    let (held, revision) = registry.get_with_revision(&worker_id)?;
                    Arc::ptr_eq(&held, worker)
                        .then(|| registry.apply_if_revision(&worker_id, revision, decide))
                        .flatten()
                };
                let outcome = activate().or_else(activate);
                match outcome {
                    Some((true, _)) => {
                        return Err(WorkflowError::StepFailed {
                            step_id: StepId::new(ACTIVATE_WORKERS_STEP),
                            message: format!(
                                "Worker {} at {} is being removed, so its replacement was not \
                                 activated",
                                worker_id.as_str(),
                                worker.redacted_url()
                            ),
                        })
                    }
                    Some((false, Some(_))) => activated += 1,
                    Some((false, None)) => {}
                    None => debug!(
                        worker_id = %worker_id.as_str(),
                        worker_url = worker.redacted_url(),
                        "Replacement not activated: the worker is gone or its revision moved behind both reads"
                    ),
                }
                continue;
            }
            if let Some(status) = activation_status(worker) {
                let activate = || {
                    let id = registry.get_id_by_url(worker.url())?;
                    let (_held, revision) = registry.get_with_revision(&id)?;
                    registry.apply_if_revision(&id, revision, |held| {
                        let mine = registered_or_successor(held, worker);
                        let leaving = held.status() == WorkerStatus::Draining;
                        ((), (mine && !leaving).then_some(status))
                    })
                };
                if activate()
                    .or_else(activate)
                    .is_some_and(|((), moved)| moved.is_some())
                {
                    activated += 1;
                }
            }
        }

        if activated > 0 {
            if let Some(admission) = &app_context.prefill_admission {
                admission.notify_capacity_changed();
            }
        }

        info!(
            "Activated {activated} of {} worker(s) (others left as-is: already ready, awaiting connect signal, replaced or removed since, or being removed)",
            workers.len()
        );

        Ok(StepResult::Success)
    }

    fn is_retryable(&self, _error: &WorkflowError) -> bool {
        false
    }
}

#[cfg(test)]
#[path = "../../../../tests/unit/workflow/steps/shared/activate/tests.rs"]
mod tests;
