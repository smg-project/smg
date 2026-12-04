//! Step to find workers to remove based on URL.

use std::collections::HashMap;

use async_trait::async_trait;
use tracing::debug;
use wfaas::{StepExecutor, StepId, StepResult, WorkflowContext, WorkflowError, WorkflowResult};

use super::{
    data::WorkerRemovalWorkflowData,
    host::{require_host, WorkflowHost},
    removal::FIND_WORKERS_TO_REMOVE_STEP,
    select::find_workers_by_url,
};
use crate::identity::{
    basic::{BasicWorker, ZmqRankDiscovery},
    endpoint::Endpoint,
};

/// Request structure for worker removal.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct WorkerRemovalRequest {
    pub url: String,
    /// Revision guards keyed by registry worker id, as observed when the
    /// removal was decided.
    ///
    /// A DP-aware URL expands into one worker per rank, each with its own
    /// independent revision, and `find_workers_by_url` returns the
    /// whole group for a base URL. A single revision therefore cannot guard
    /// the group: it would retain only the ranks that happen to share it and
    /// silently leave the rest registered against a Pod that is already gone.
    ///
    /// A worker missing from the map is a different incarnation than the one
    /// observed, so it is left alone. An id mapped to `None` is removed at
    /// whatever revision it holds: a `DELETE` names the id, and a worker
    /// rebuilt under it since (a `PATCH`, a `PUT`, a label refresh) is the
    /// one the `DELETE` named. `None` for the map removes every match
    /// unguarded.
    pub expected_revisions: Option<HashMap<String, Option<u64>>>,
}

/// Step to find workers to remove based on URL.
///
/// Uses registered URLs and DP base URLs, independent of the host's
/// current DP setting. Backends need not be reachable during removal.
pub struct FindWorkersToRemoveStep;

#[async_trait]
impl<H: WorkflowHost> StepExecutor<WorkerRemovalWorkflowData<H>> for FindWorkersToRemoveStep {
    async fn execute(
        &self,
        context: &mut WorkflowContext<WorkerRemovalWorkflowData<H>>,
    ) -> WorkflowResult<StepResult> {
        let request = &mut context.data.config;
        let registry = require_host(context.data.host.as_ref())?.worker_registry();

        let mut workers_to_remove = find_workers_by_url(registry, &request.url);

        if let Some(expected_revisions) = &mut request.expected_revisions {
            // The DELETE may have named a pending ZMQ registration whose
            // handshake exposed its ranks before this job ran. Translate
            // that pin to its children only, so drain and removal use their
            // ordinary per-rank guards.
            for worker in &workers_to_remove {
                let Some(basic) = worker.as_any().downcast_ref::<BasicWorker>() else {
                    continue;
                };
                let ZmqRankDiscovery::Expanded { id, revision } = &basic.zmq_rank_discovery else {
                    continue;
                };
                if let Some(pin) = expected_revisions.get(id.as_str()).copied() {
                    if pin.is_none_or(|expected| expected == *revision && worker.revision() == 0) {
                        if let Some(rank_id) = registry.get_id_by_url(worker.url()) {
                            expected_revisions
                                .entry(rank_id.as_str().to_owned())
                                .or_insert_with(|| pin.map(|_| worker.revision()));
                        }
                    }
                }
            }
            // Pin each worker to its own revision. An id absent from the map
            // was registered after the snapshot; a revision that moved was
            // replaced since. Either way that worker is skipped and the next
            // reconcile pass re-evaluates it, while its siblings still drain.
            // An id pinned at no revision is removed as it stands.
            workers_to_remove.retain(|worker| {
                registry
                    .get_id_by_url(worker.url())
                    .and_then(|id| expected_revisions.get(id.as_str()).copied())
                    .is_some_and(|expected| {
                        expected.is_none_or(|revision| revision == worker.revision())
                    })
            });
            if workers_to_remove.is_empty() {
                debug!(
                    worker_url = %Endpoint::redacted_str(&request.url),
                    ?expected_revisions,
                    "Skipping stale worker removal job after same-URL replacement"
                );
                context.data.keep_only(Vec::new());
                return Ok(StepResult::Success);
            }
        } else if workers_to_remove.is_empty() {
            return Err(WorkflowError::StepFailed {
                step_id: StepId::new(FIND_WORKERS_TO_REMOVE_STEP),
                message: format!("Worker {} not found", Endpoint::redacted_str(&request.url)),
            });
        }

        debug!(
            "Found {} worker(s) to remove for {}",
            workers_to_remove.len(),
            Endpoint::redacted_str(&request.url)
        );

        // The workers, their URLs and their models for the steps after this one.
        context.data.keep_only(workers_to_remove);

        Ok(StepResult::Success)
    }

    fn is_retryable(&self, _error: &WorkflowError) -> bool {
        false
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;
    use crate::{
        identity::basic::{ConnectionMode, Worker},
        test_support::{BasicWorkerBuilder, ScriptedAnswers, WorkerRegistry},
        workflow::host::testing::RegistryHost,
    };
    #[tokio::test]
    async fn a_delete_of_the_pending_registration_removes_the_ranks_its_handshake_found() {
        use wfaas::{StepExecutor, WorkflowContext, WorkflowInstanceId};

        use crate::{
            jobs::WorkerJobAsker,
            workflow::{
                FindWorkersToRemoveStep, RemoveFromWorkerRegistryStep, WorkerRemovalRequest,
                WorkerRemovalWorkflowData,
            },
        };

        let registry = WorkerRegistry::new();
        let source: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("ipc:///tmp/decodes@0")
                .connection_mode(ConnectionMode::Zmq)
                .engine_connection(ScriptedAnswers::reporting_zmq_ranks(2))
                .zmq_rank_discovery(ZmqRankDiscovery::AwaitingHandshake)
                .build(),
        );
        let id = registry.register(Arc::clone(&source)).unwrap();
        let pins = HashMap::from([(id.as_str().to_owned(), None)]);
        registry
            .expand_connected_zmq_ranks(&id, source.revision(), &source)
            .unwrap();
        let group_url = registry
            .get_url_by_id(&id)
            .expect("the original registration ID");
        let sibling = registry
            .register(Arc::new(
                BasicWorkerBuilder::new("ipc:///tmp/decodes@00").build(),
            ))
            .unwrap();
        let registry = Arc::new(registry);
        let data = WorkerRemovalWorkflowData {
            config: WorkerRemovalRequest {
                url: group_url,
                expected_revisions: Some(pins),
            },
            asker: WorkerJobAsker::Api,
            workers_to_remove: None,
            worker_urls: Vec::new(),
            affected_models: Default::default(),
            host: Some(Arc::new(RegistryHost {
                worker_registry: Arc::clone(&registry),
            })),
            actual_workers_to_remove: None,
            drained_workers: Vec::new(),
            removed_workers: Vec::new(),
        };
        let mut context = WorkflowContext::new(WorkflowInstanceId::new(), data);
        FindWorkersToRemoveStep.execute(&mut context).await.unwrap();
        assert_eq!(context.data.worker_urls.len(), 2);
        RemoveFromWorkerRegistryStep
            .execute(&mut context)
            .await
            .unwrap();
        assert_eq!(registry.len(), 1);
        assert!(registry.get(&sibling).is_some());
        assert!(registry.get_url_by_id(&id).is_none());
    }
}
