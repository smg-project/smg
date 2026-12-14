//! Step to find a worker to update based on URL.

use std::sync::Arc;

use async_trait::async_trait;
use smg_worker::{
    identity::{basic::Worker, endpoint::Endpoint, metadata::check_worker_key},
    registry::WorkerId,
    workflow::find_workers_by_url,
};
use tracing::debug;
use wfaas::{StepExecutor, StepId, StepResult, WorkflowContext, WorkflowError, WorkflowResult};

use crate::{
    routers::common::snapshot::WorkerRegistry,
    workflow::data::{require_app_context, WorkerUpdateWorkflowData},
};

/// Step to find workers to update based on URL.
///
/// A DP rank URL selects that rank. Other updates use an exact registered
/// URL lookup.
pub struct FindWorkerToUpdateStep;

#[async_trait]
impl StepExecutor<WorkerUpdateWorkflowData> for FindWorkerToUpdateStep {
    async fn execute(
        &self,
        context: &mut WorkflowContext<WorkerUpdateWorkflowData>,
    ) -> WorkflowResult<StepResult> {
        let worker_url = &context.data.worker_url;
        let app_context = require_app_context(context.data.app_context.as_ref())?;

        // Whether this address has expanded ranks is read from the registry,
        // not guessed from the URL, so an update selects the same group a
        // removal would.
        let workers_to_update = find_workers_by_url(&app_context.worker_registry, worker_url);

        if workers_to_update.is_empty() {
            return Err(WorkflowError::StepFailed {
                step_id: StepId::new("find_worker_to_update"),
                message: format!("Worker {} not found", Endpoint::redacted_str(worker_url)),
            });
        }

        // The admin check read the workers when the request arrived; one may
        // have changed transport since, so a key is checked again here.
        if context.data.config.api_key.is_some() {
            for worker in &workers_to_update {
                check_worker_key(worker.url(), Some(*worker.connection_mode()), true)
                    .and_then(|()| context.data.config.check_grpc_key(worker.url()))
                    .map_err(|why| WorkflowError::StepFailed {
                        step_id: StepId::new("find_worker_to_update"),
                        message: format!("{}: {why}", worker.redacted_url()),
                    })?;
            }
        }

        debug!(
            "Found {} worker(s) to update for {}",
            workers_to_update.len(),
            Endpoint::redacted_str(worker_url)
        );

        // The update writes back against the registration found here, by id
        // and revision captured once: a worker updated, replaced (a provider
        // registering its address included), or removed and registered again
        // at the same address in the meantime must not receive a rebuild of
        // what was found here. A refresh's engine read in between may be
        // retried, which widens the window.
        context.data.snapshot = Some(write_guards(
            &app_context.worker_registry,
            &workers_to_update,
            context.data.refresh_discovered_labels,
        )?);

        context.data.workers_to_update = Some(workers_to_update);

        Ok(StepResult::Success)
    }

    fn is_retryable(&self, _error: &WorkflowError) -> bool {
        false
    }
}

/// The id and revision each found worker's rebuild is written back against. A same-URL
/// replacement carries on the revision of the handle it replaced, so a revision read from a
/// handle already replaced matches its replacement: the registry must still hold the very
/// handle found, at that revision, checked under the worker's lock. A worker replaced or gone
/// before this check gets an id nothing matches, and its write is refused.
///
/// An update fails here when any found worker is already replaced or gone, before any is
/// rebuilt. That is all it promises: the ranks are written back one at a time later, so a rank
/// replaced after this check is refused on its own, after earlier ranks took the new key. A
/// refresh takes the empty id and skips that worker alone.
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
