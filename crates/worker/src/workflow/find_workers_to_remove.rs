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

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct WorkerRemovalRequest {
    pub url: String,
    /// Revision guards by registry worker id; a worker missing from the map is left alone, an id
    /// mapped to `None` is removed at any revision, and a `None` map removes every match.
    pub expected_revisions: Option<HashMap<String, Option<u64>>>,
}

/// Selects the registered workers at the removal's URL or under it as their DP base URL, keeping
/// only those the revision pins allow.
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
            // A DELETE may name a pending ZMQ registration whose handshake already exposed its
            // ranks; translate that pin to its children only.
            for worker in &workers_to_remove {
                let Some(basic) = worker.as_any().downcast_ref::<BasicWorker>() else {
                    continue;
                };
                let ZmqRankDiscovery::Expanded { id, revision } = &basic.zmq_rank_discovery else {
                    continue;
                };
                if let Some(pin) = expected_revisions.get(id.as_str()).copied() {
                    if let Some(rank_id) = registry.get_id_by_url(worker.url()) {
                        if let Some((held, rank_revision)) = registry.get_with_revision(&rank_id) {
                            if std::sync::Arc::ptr_eq(&held, worker)
                                && pin.is_none_or(|expected| {
                                    expected == *revision && rank_revision == 0
                                })
                            {
                                expected_revisions
                                    .entry(rank_id.as_str().to_owned())
                                    .or_insert_with(|| pin.map(|_| rank_revision));
                            }
                        }
                    }
                }
            }
            // An id absent from the map or a moved revision means a different worker, skipped until
            // the next reconcile pass.
            workers_to_remove.retain(|worker| {
                registry
                    .get_id_by_url(worker.url())
                    .and_then(|id| {
                        let expected = expected_revisions.get(id.as_str()).copied()?;
                        let (_, current_revision) = registry.get_with_revision(&id)?;
                        Some(expected.is_none_or(|revision| revision == current_revision))
                    })
                    .unwrap_or(false)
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
