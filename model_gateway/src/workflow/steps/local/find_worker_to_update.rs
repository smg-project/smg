use std::sync::Arc;

use async_trait::async_trait;
use smg_worker::{
    identity::{
        basic::{BasicWorker, Worker},
        endpoint::Endpoint,
    },
    registry::WorkerId,
    workflow::find_workers_by_url,
};
use tracing::debug;
use wfaas::{StepExecutor, StepId, StepResult, WorkflowContext, WorkflowError, WorkflowResult};

use crate::{
    routers::{common::snapshot::WorkerRegistry, grpc::backend_client::BasicWorkerBuilder},
    workflow::data::{require_app_context, WorkerUpdateWorkflowData},
};

/// Finds the workers registered at the update's URL, rank workers included; fails when none is.
pub struct FindWorkerToUpdateStep;

#[async_trait]
impl StepExecutor<WorkerUpdateWorkflowData> for FindWorkerToUpdateStep {
    async fn execute(
        &self,
        context: &mut WorkflowContext<WorkerUpdateWorkflowData>,
    ) -> WorkflowResult<StepResult> {
        let worker_url = &context.data.worker_url;
        let app_context = require_app_context(context.data.app_context.as_ref())?;

        // Whether this address has expanded ranks is read from the registry, not guessed from the
        // URL, so an update selects the same group a removal would.
        let workers_to_update = find_workers_by_url(&app_context.worker_registry, worker_url);

        if workers_to_update.is_empty() {
            return Err(WorkflowError::StepFailed {
                step_id: StepId::new("find_worker_to_update"),
                message: format!("Worker {} not found", Endpoint::redacted_str(worker_url)),
            });
        }

        let guards = write_guards(
            &app_context.worker_registry,
            &workers_to_update,
            context.data.refresh_discovered_labels,
        )?;

        if let Some(target_id) = context.data.target_worker_id.as_deref() {
            let requested_id = WorkerId::from_string(target_id.to_owned());
            let group_reserved = app_context.worker_registry.get(&requested_id).is_none()
                && app_context
                    .worker_registry
                    .get_id_by_url_or_reservation(worker_url)
                    .as_ref()
                    == Some(&requested_id);
            let owned = workers_to_update
                .iter()
                .zip(&guards)
                .all(|(worker, (found_id, _))| {
                    *found_id == requested_id
                        || (group_reserved
                            && match worker
                                .as_any()
                                .downcast_ref::<BasicWorker>()
                                .and_then(BasicWorker::zmq_group_id)
                            {
                                Some(group_id) => *group_id == requested_id,
                                None => worker.dp_rank().is_some() && worker.url() != worker_url,
                            })
                });
            if !owned {
                return Err(WorkflowError::StepFailed {
                    step_id: StepId::new("find_worker_to_update"),
                    message: format!(
                        "worker {} was replaced or removed since this update was queued, so no \
                         worker was updated",
                        Endpoint::redacted_str(worker_url)
                    ),
                });
            }
        }

        // The admin check read the workers when the request arrived; one may
        // have changed transport since, so a key is checked again here.
        if let Some(key) = context.data.config.api_key.as_deref() {
            for worker in &workers_to_update {
                BasicWorkerBuilder::check_replacement_key(worker.as_ref(), key).map_err(|why| {
                    WorkflowError::StepFailed {
                        step_id: StepId::new("find_worker_to_update"),
                        message: format!("{}: {why}", worker.redacted_url()),
                    }
                })?;
            }
        }

        debug!(
            "Found {} worker(s) to update for {}",
            workers_to_update.len(),
            Endpoint::redacted_str(worker_url)
        );

        context.data.snapshot = Some(guards);

        context.data.workers_to_update = Some(workers_to_update);

        Ok(StepResult::Success)
    }

    fn is_retryable(&self, _error: &WorkflowError) -> bool {
        false
    }
}

/// A same-URL replacement carries on the revision of the handle it replaced, so the registry must
/// still hold the very handle found, at that revision, checked under the worker's lock.
pub(crate) fn write_guards(
    registry: &WorkerRegistry,
    workers: &[Arc<dyn Worker>],
    refresh: bool,
) -> WorkflowResult<Vec<(WorkerId, u64)>> {
    workers
        .iter()
        .map(|worker| {
            let revision = worker.revision();
            let id = registry.get_id_by_url(worker.url()).filter(|id| {
                registry
                    .apply_if_revision(id, revision, |held| {
                        (
                            std::ptr::addr_eq(Arc::as_ptr(held), Arc::as_ptr(worker)),
                            None,
                        )
                    })
                    .is_some_and(|(held_is_found, _)| held_is_found)
            });
            match id {
                Some(id) => Ok((id, revision)),
                None if refresh => Ok((WorkerId::from_string(String::new()), revision)),
                None => Err(WorkflowError::StepFailed {
                    step_id: StepId::new("find_worker_to_update"),
                    message: format!(
                        "worker {} was replaced or removed while this update found it, so no \
                         worker was updated",
                        worker.redacted_url()
                    ),
                }),
            }
        })
        .collect()
}

#[cfg(test)]
#[path = "../../../../tests/unit/workflow/steps/local/find_worker_to_update/tests.rs"]
mod tests;
