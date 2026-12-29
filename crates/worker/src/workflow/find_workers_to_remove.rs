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
use crate::{
    identity::{
        basic::{BasicWorker, ZmqRankDiscovery},
        endpoint::Endpoint,
    },
    registry::RegistrationTarget,
};

/// The URL always schedules the removal, but only a URL selection follows its current occupants.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
#[serde(from = "SavedRemovalRequest")]
pub struct WorkerRemovalRequest {
    pub url: String,
    #[serde(flatten)]
    pub selection: RemovalSelection,
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
pub enum RemovalSelection {
    /// No map selects every match. Otherwise only listed IDs qualify, at the given runtime
    /// revision or at any revision for a `None` pin.
    #[serde(rename = "expected_revisions")]
    ByUrl(Option<HashMap<String, Option<u64>>>),
    /// Only this registration, regardless of its runtime revision.
    #[serde(rename = "exact_http_registration")]
    Exact(RegistrationTarget),
}

// Old workflow states can contain both fields. An exact target always took precedence;
// a malformed one must never fall back to removing by URL.
#[derive(serde::Deserialize)]
struct SavedRemovalRequest {
    url: String,
    expected_revisions: Option<HashMap<String, Option<u64>>>,
    #[serde(default, deserialize_with = "present_target")]
    exact_http_registration: Option<RegistrationTarget>,
}

// Legacy URL jobs omit the field. A present null is not permission to delete by URL.
fn present_target<'de, D: serde::Deserializer<'de>>(
    deserializer: D,
) -> Result<Option<RegistrationTarget>, D::Error> {
    serde::Deserialize::deserialize(deserializer).map(Some)
}

impl From<SavedRemovalRequest> for WorkerRemovalRequest {
    fn from(saved: SavedRemovalRequest) -> Self {
        Self {
            url: saved.url,
            selection: match saved.exact_http_registration {
                Some(target) => RemovalSelection::Exact(target),
                None => RemovalSelection::ByUrl(saved.expected_revisions),
            },
        }
    }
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

        let revisions = match &mut request.selection {
            RemovalSelection::ByUrl(revisions) => revisions,
            RemovalSelection::Exact(target) => {
                let selected = registry.current_registration(target);
                context.data.keep_only(selected.into_iter().collect());
                return Ok(StepResult::Success);
            }
        };

        let mut workers_to_remove = find_workers_by_url(registry, &request.url);

        if let Some(expected_revisions) = revisions {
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
                    if pin.is_none_or(|expected| expected == *revision && worker.revision() == 0) {
                        if let Some(rank_id) = registry.get_id_by_url(worker.url()) {
                            expected_revisions
                                .entry(rank_id.as_str().to_owned())
                                .or_insert_with(|| pin.map(|_| worker.revision()));
                        }
                    }
                }
            }
            // An id absent from the map or a moved revision means a different worker, skipped until
            // the next reconcile pass.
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
                selection: RemovalSelection::ByUrl(Some(pins)),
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
