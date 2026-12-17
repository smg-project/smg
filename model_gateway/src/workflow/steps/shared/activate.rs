//! Unified worker activation step.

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

/// Final step in any worker registration workflow: flip Pending → Ready.
pub struct ActivateWorkersStep;

/// The step's id in the registration DAGs.
pub(crate) const ACTIVATE_WORKERS_STEP: &str = "activate_workers";

/// The activation transition for a worker, or `None` to leave it as-is.
///
/// ZMQ workers stay Pending until their backend handshake completes (event-driven, with
/// the health poll as fallback): Ready now would route to a socket the engine has not dialed.
/// Every other transport activates optimistically; the health loop reconciles.
fn activation_status(worker: &Arc<dyn Worker>) -> Option<WorkerStatus> {
    if *worker.connection_mode() == ConnectionMode::Zmq {
        return None;
    }
    (worker.status() != WorkerStatus::Ready).then_some(WorkerStatus::Ready)
}

/// Whether `held`, the worker under the URL, is `registered` or a successor of it.
/// A replacement adopts the replaced worker's runtime state, so the two share one; a worker
/// registered under the URL after a removal has a state of its own.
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

        // Goes through the registry so a `StatusChanged` event is published: the capacity
        // tracker recomputes backend capacity on it, as does every other subscriber.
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
                let outcome = registry
                    .apply_if_revision(&worker_id, worker.revision(), decide)
                    .or_else(|| registry.apply_if_revision(&worker_id, worker.revision(), decide));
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
                    // Nothing to write, or superseded since: the status is its successor's.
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
                // Activates the worker now under the URL only if it is this workflow's or a
                // successor sharing its runtime state, and is not Draining (a removal's mark
                // written behind this registration), both tested under the worker's lock.
                // Another registration's worker, or none (removed), is left as it is. The
                // revision is only a precondition and may be raised in place: read once more.
                let activate = || {
                    let id = registry.get_id_by_url(worker.url())?;
                    let held = registry.get(&id)?;
                    registry.apply_if_revision(&id, held.revision(), |held| {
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
