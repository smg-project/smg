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
        #[cfg(test)]
        tests::fire_after_find_hook();

        if let Some(expected_revisions) = &mut request.expected_revisions {
            // A DELETE may name a pending ZMQ registration whose handshake already exposed its
            // ranks; translate that pin to its children only.
            for worker in &mut workers_to_remove {
                let Some((parent_id, parent_revision)) = worker
                    .as_any()
                    .downcast_ref::<BasicWorker>()
                    .and_then(|basic| match &basic.zmq_rank_discovery {
                        ZmqRankDiscovery::Expanded { id, revision } => {
                            Some((id.clone(), *revision))
                        }
                        _ => None,
                    })
                else {
                    continue;
                };
                if let Some(pin) = expected_revisions.get(parent_id.as_str()).copied() {
                    if let Some(rank_id) = registry.get_id_by_url(worker.url()) {
                        if let Some((held, rank_revision)) = registry.get_with_revision(&rank_id) {
                            let matches_pin = match pin {
                                None => held
                                    .as_any()
                                    .downcast_ref::<BasicWorker>()
                                    .is_some_and(|live| {
                                        matches!(
                                            &live.zmq_rank_discovery,
                                            ZmqRankDiscovery::Expanded { id, .. } if *id == parent_id
                                        )
                                    }),
                                Some(expected) => {
                                    std::sync::Arc::ptr_eq(&held, worker)
                                        && expected == parent_revision
                                        && rank_revision == 0
                                }
                            };
                            if matches_pin {
                                expected_revisions
                                    .entry(rank_id.as_str().to_owned())
                                    .or_insert_with(|| pin.map(|_| rank_revision));
                                if pin.is_none() && !std::sync::Arc::ptr_eq(&held, worker) {
                                    *worker = held;
                                }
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
    use std::{cell::RefCell, sync::Arc};

    use super::*;
    use crate::{
        identity::basic::{ConnectionMode, Worker},
        test_support::{BasicWorkerBuilder, ScriptedAnswers, WorkerRegistry},
        workflow::host::testing::RegistryHost,
    };

    std::thread_local! {
        static AFTER_FIND_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = const { RefCell::new(None) };
    }

    pub(super) fn fire_after_find_hook() {
        if let Some(hook) = AFTER_FIND_HOOK.with(|slot| slot.borrow_mut().take()) {
            hook();
        }
    }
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

    #[tokio::test]
    async fn an_unversioned_parent_delete_still_removes_a_rank_rebuilt_after_selection() {
        use wfaas::{StepExecutor, WorkflowContext, WorkflowInstanceId};

        use crate::{
            jobs::WorkerJobAsker,
            workflow::{
                FindWorkersToRemoveStep, RemoveFromWorkerRegistryStep, WorkerRemovalRequest,
                WorkerRemovalWorkflowData,
            },
        };

        let make_removal_ctx =
            |registry: &Arc<WorkerRegistry>, url: String, pins: HashMap<String, Option<u64>>| {
                let data = WorkerRemovalWorkflowData {
                    config: WorkerRemovalRequest {
                        url,
                        expected_revisions: Some(pins),
                    },
                    asker: WorkerJobAsker::Api,
                    workers_to_remove: None,
                    worker_urls: Vec::new(),
                    affected_models: Default::default(),
                    host: Some(Arc::new(RegistryHost {
                        worker_registry: Arc::clone(registry),
                    })),
                    actual_workers_to_remove: None,
                    drained_workers: Vec::new(),
                    removed_workers: Vec::new(),
                };
                WorkflowContext::new(WorkflowInstanceId::new(), data)
            };

        // 1. Unversioned parent DELETE removes a rank rebuilt via PATCH between selection and pin translation.
        let registry = Arc::new(WorkerRegistry::new());
        let source: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("ipc:///tmp/decodes-rebuilt")
                .connection_mode(ConnectionMode::Zmq)
                .engine_connection(ScriptedAnswers::reporting_zmq_ranks(2))
                .zmq_rank_discovery(ZmqRankDiscovery::AwaitingHandshake)
                .build(),
        );
        let parent_id = registry.register(Arc::clone(&source)).expect("parent");
        let ranks = registry
            .expand_connected_zmq_ranks(&parent_id, source.revision(), &source)
            .expect("expanded");
        assert_eq!(ranks.len(), 2);
        let (rank0_id, rank0) = ranks[0].clone();
        let group_url = registry.get_url_by_id(&parent_id).expect("parent url");

        let reg_for_hook = Arc::clone(&registry);
        let rank0_id_hook = rank0_id.clone();
        let rank0_hook = Arc::clone(&rank0);
        AFTER_FIND_HOOK.with(|slot| {
            *slot.borrow_mut() = Some(Box::new(move || {
                let rebuilt: Arc<dyn Worker> = Arc::new(
                    BasicWorkerBuilder::carrying(&rank0_hook)
                        .priority(9)
                        .build(),
                );
                assert!(
                    reg_for_hook.replace_claiming_local(&rank0_id_hook, rebuilt, 0),
                    "rank PATCH rebuilds rank 0 under the same ID"
                );
            }));
        });

        let mut context = make_removal_ctx(
            &registry,
            group_url,
            HashMap::from([(parent_id.as_str().to_owned(), None)]),
        );
        FindWorkersToRemoveStep.execute(&mut context).await.unwrap();
        assert_eq!(
            context.data.worker_urls.len(),
            2,
            "unversioned parent DELETE must still include rebuilt rank 0"
        );
        RemoveFromWorkerRegistryStep
            .execute(&mut context)
            .await
            .unwrap();
        assert_eq!(
            registry.len(),
            0,
            "both ranks including the rebuilt rank must be removed"
        );
        assert!(registry.get_url_by_id(&parent_id).is_none());

        // 2. A versioned parent pin still skips a rebuilt rank, and an unversioned pin skips an unrelated worker at a departed rank URL.
        let registry2 = Arc::new(WorkerRegistry::new());
        let source2: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("ipc:///tmp/decodes-unrelated")
                .connection_mode(ConnectionMode::Zmq)
                .engine_connection(ScriptedAnswers::reporting_zmq_ranks(2))
                .zmq_rank_discovery(ZmqRankDiscovery::AwaitingHandshake)
                .build(),
        );
        let parent2 = registry2.register(Arc::clone(&source2)).expect("parent2");
        let ranks2 = registry2
            .expand_connected_zmq_ranks(&parent2, source2.revision(), &source2)
            .expect("expanded2");
        let (r2_0_id, r2_0) = ranks2[0].clone();
        let group_url2 = registry2.get_url_by_id(&parent2).expect("parent2 url");

        let reg2_hook = Arc::clone(&registry2);
        let r2_0_id_hook = r2_0_id.clone();
        let r2_0_url = r2_0.url().to_owned();
        AFTER_FIND_HOOK.with(|slot| {
            *slot.borrow_mut() = Some(Box::new(move || {
                assert!(reg2_hook.remove(&r2_0_id_hook).is_some());
                let unrelated: Arc<dyn Worker> = Arc::new(
                    BasicWorkerBuilder::new(r2_0_url)
                        .connection_mode(ConnectionMode::Zmq)
                        .build(),
                );
                assert!(reg2_hook.register(unrelated).is_some());
            }));
        });
        let mut ctx2 = make_removal_ctx(
            &registry2,
            group_url2,
            HashMap::from([(parent2.as_str().to_owned(), None)]),
        );
        FindWorkersToRemoveStep.execute(&mut ctx2).await.unwrap();
        assert_eq!(
            ctx2.data.worker_urls.len(),
            1,
            "unrelated replacement at departed rank URL must not be translated"
        );
        RemoveFromWorkerRegistryStep
            .execute(&mut ctx2)
            .await
            .unwrap();
        assert_eq!(registry2.len(), 1);
        assert!(registry2.get_by_url(r2_0.url()).is_some());

        // 3. Versioned pin Some(0) still skips a rank rebuilt to revision 1.
        let registry3 = Arc::new(WorkerRegistry::new());
        let source3: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("ipc:///tmp/decodes-versioned")
                .connection_mode(ConnectionMode::Zmq)
                .engine_connection(ScriptedAnswers::reporting_zmq_ranks(2))
                .zmq_rank_discovery(ZmqRankDiscovery::AwaitingHandshake)
                .build(),
        );
        let parent3 = registry3.register(Arc::clone(&source3)).expect("parent3");
        let ranks3 = registry3
            .expand_connected_zmq_ranks(&parent3, source3.revision(), &source3)
            .expect("expanded3");
        let (r3_0_id, r3_0) = ranks3[0].clone();
        let group_url3 = registry3.get_url_by_id(&parent3).expect("parent3 url");

        let reg3_hook = Arc::clone(&registry3);
        let r3_0_id_hook = r3_0_id.clone();
        let r3_0_hook = Arc::clone(&r3_0);
        AFTER_FIND_HOOK.with(|slot| {
            *slot.borrow_mut() = Some(Box::new(move || {
                let rebuilt: Arc<dyn Worker> =
                    Arc::new(BasicWorkerBuilder::carrying(&r3_0_hook).priority(5).build());
                assert!(reg3_hook.replace_claiming_local(&r3_0_id_hook, rebuilt, 0));
            }));
        });
        let mut ctx3 = make_removal_ctx(
            &registry3,
            group_url3,
            HashMap::from([(parent3.as_str().to_owned(), Some(0))]),
        );
        FindWorkersToRemoveStep.execute(&mut ctx3).await.unwrap();
        assert_eq!(
            ctx3.data.worker_urls.len(),
            1,
            "versioned parent pin must still skip a rank rebuilt to revision 1"
        );
    }
}
