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
        basic::{BasicWorker, Worker, ZmqRankDiscovery},
        endpoint::Endpoint,
    },
    registry::WorkerId,
};

const GROUP_PIN_PREFIX: &str = "group:";
const RESERVATION_PIN_PREFIX: &str = "reservation:";
const GENERATION_PIN_PREFIX: &str = "gen:";
pub(super) const DRAINED_GEN_PREFIX: &str = "drained:";

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct WorkerRemovalRequest {
    pub url: String,
    /// Revision guards by registry worker id; a worker missing from the map is left alone, an id
    /// mapped to `None` is removed at any revision, and a `None` map removes every match.
    /// [`Self::group_pin`] pins a whole group; [`Self::generation_pin`] pins registration
    /// generation; [`Self::reservation_pin`] marks an unused reservation for the host's removal
    /// job to release without matching any worker.
    pub expected_revisions: Option<HashMap<String, Option<u64>>>,
}

impl WorkerRemovalRequest {
    /// The pin that asks for a data-parallel group, whatever is pinned beside it: every worker at
    /// the URL goes if `id` names the URL when the removal runs and has no worker of its own.
    pub fn group_pin(id: &WorkerId) -> String {
        format!("{GROUP_PIN_PREFIX}{}", id.as_str())
    }

    /// The pin that matches no worker, so one registered under `id` stays; the host's removal job,
    /// not this crate, gives the unused reservation back once no worker stands at the URL.
    pub fn reservation_pin(id: &WorkerId) -> String {
        format!("{RESERVATION_PIN_PREFIX}{}", id.as_str())
    }

    /// Returns the worker id inside a [`Self::reservation_pin`] key, or `None` for any other pin.
    pub fn reservation_pin_id(pin: &str) -> Option<&str> {
        pin.strip_prefix(RESERVATION_PIN_PREFIX)
    }

    /// Guards a worker by registration generation (`PATCH`/refresh match; full upserts do not).
    pub fn generation_pin(id: &WorkerId) -> String {
        format!("{GENERATION_PIN_PREFIX}{}", id.as_str())
    }
}

pub(super) fn drained_gen_pin(id: &WorkerId) -> String {
    format!("{DRAINED_GEN_PREFIX}{}", id.as_str())
}

pub(super) fn revision_pin_matches(
    pins: &HashMap<String, Option<u64>>,
    id: &WorkerId,
    revision: u64,
) -> bool {
    pins.get(id.as_str())
        .is_some_and(|e| e.is_none_or(|r| r == revision))
}

pub(super) fn generation_pin_matches<G: crate::registry::Generation>(
    registry: &crate::registry::WorkerRegistry<G>,
    pins: &HashMap<String, Option<u64>>,
    id: &WorkerId,
) -> bool {
    pins.get(&WorkerRemovalRequest::generation_pin(id))
        .is_some_and(|e| e.is_none_or(|g| registry.registration_generation(id) == Some(g)))
}

pub(super) fn pin_matches<G: crate::registry::Generation>(
    registry: &crate::registry::WorkerRegistry<G>,
    pins: &HashMap<String, Option<u64>>,
    id: &WorkerId,
    worker: &dyn Worker,
) -> bool {
    revision_pin_matches(pins, id, worker.revision()) || generation_pin_matches(registry, pins, id)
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
                    if pin.is_none_or(|expected| expected == *revision && worker.revision() == 0) {
                        if let Some(rank_id) = registry.get_id_by_url(worker.url()) {
                            expected_revisions
                                .entry(rank_id.as_str().to_owned())
                                .or_insert_with(|| pin.map(|_| worker.revision()));
                        }
                    }
                }
            }
            // Read when the removal runs: a registration that failed has given its id back by then.
            let named = registry.get_id_by_url_or_reservation(&request.url);
            let group = named.filter(|id| registry.get(id).is_none());
            let pin = group.map(|id| WorkerRemovalRequest::group_pin(&id));
            if pin.is_some_and(|pin| expected_revisions.contains_key(&pin)) {
                let ranks = workers_to_remove.iter();
                let ids = ranks.filter_map(|rank| registry.get_id_by_url(rank.url()));
                expected_revisions.extend(ids.map(|id| (id.as_str().to_owned(), None)));
            }
            // An id absent from the map or a moved revision means a different worker, skipped until
            // the next reconcile pass.
            workers_to_remove.retain(|worker| {
                registry.get_id_by_url(worker.url()).is_some_and(|id| {
                    pin_matches(registry, expected_revisions, &id, worker.as_ref())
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
        identity::basic::ConnectionMode,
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

    /// Runs the removal's selection, `between`, and the registry step at `http://group:8000`.
    async fn remove_pinned(
        registry: &Arc<WorkerRegistry>,
        pins: HashMap<String, Option<u64>>,
        between: impl FnOnce(),
    ) {
        use wfaas::{StepExecutor, WorkflowContext, WorkflowInstanceId};

        use crate::{
            jobs::WorkerJobAsker,
            workflow::{DrainWorkersStep, RemoveFromWorkerRegistryStep},
        };

        let data = WorkerRemovalWorkflowData {
            config: WorkerRemovalRequest {
                url: "http://group:8000".to_owned(),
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
        let mut context = WorkflowContext::new(WorkflowInstanceId::new(), data);
        FindWorkersToRemoveStep.execute(&mut context).await.unwrap();
        between();
        DrainWorkersStep.execute(&mut context).await.unwrap();
        let removed = RemoveFromWorkerRegistryStep.execute(&mut context).await;
        removed.unwrap();
    }

    fn rank(rank: usize) -> Arc<dyn Worker> {
        let builder = BasicWorkerBuilder::new("http://group:8000");
        Arc::new(builder.dp_config(rank, 2).build())
    }

    #[tokio::test]
    async fn a_groups_pin_takes_its_ranks_as_they_stand_and_its_id_alone_takes_none() {
        let url = "http://group:8000";
        for (case, left) in [
            ("the group's pin", 0),
            ("the group's pin, a rank rebuilt since the selection", 0),
            ("the group's pin beside a rank's and another id's", 0),
            ("the id alone", 2),
            ("the id beside a rank's", 1),
            ("the group's pin of an id that was given back", 2),
        ] {
            let registry = Arc::new(WorkerRegistry::new());
            let id = registry.reserve_id_for_url(url);
            let ids: Vec<_> = (0..2)
                .map(|at| registry.register(rank(at)).unwrap())
                .collect();
            if case.ends_with("was given back") {
                registry.release_reservation_if_id(url, &id);
                registry.reserve_id_for_url(url);
            }
            let mut pins = HashMap::from([(id.as_str().to_owned(), None)]);
            if case.starts_with("the group's pin") {
                pins.insert(WorkerRemovalRequest::group_pin(&id), None);
            }
            if case.contains("beside a rank's") {
                pins.insert(ids[0].as_str().to_owned(), None);
                pins.insert("another id".to_owned(), None);
            }
            remove_pinned(&registry, pins, || {
                if case.ends_with("since the selection") {
                    assert!(registry.replace(&ids[0], rank(0)));
                }
            })
            .await;
            assert_eq!(registry.len(), left, "{case}");
        }
    }

    #[tokio::test]
    async fn an_id_with_a_worker_of_its_own_takes_that_worker_alone() {
        let registry = Arc::new(WorkerRegistry::new());
        let worker = BasicWorkerBuilder::new("http://group:8000").build();
        let id = registry.register(Arc::new(worker)).unwrap();
        registry.register(rank(0)).unwrap();
        let pins = [id.as_str().to_owned(), WorkerRemovalRequest::group_pin(&id)];
        let pins = pins.into_iter().map(|pin| (pin, None)).collect();
        remove_pinned(&registry, pins, || ()).await;
        assert_eq!(registry.len(), 1);
        assert!(registry.get(&id).is_none());
    }

    #[tokio::test]
    async fn a_generation_pin_removes_carry_rebuilds_and_keeps_re_registrations() {
        let registry = Arc::new(WorkerRegistry::new());
        let (r0, g0) = registry.register_with_generation(rank(0)).unwrap();
        let (r1, g1) = registry.register_with_generation(rank(1)).unwrap();
        assert_ne!(g0, g1);
        assert!(registry.replace_claiming_local(&r0, rank(0), 0));
        assert_eq!(registry.register_or_replace_clearing_drain(rank(1)), r1);

        let pins = HashMap::from([
            (WorkerRemovalRequest::generation_pin(&r0), Some(g0)),
            (WorkerRemovalRequest::generation_pin(&r1), Some(g1)),
        ]);
        remove_pinned(&registry, pins, || ()).await;

        assert!(registry.get(&r0).is_none(), "carry rebuild leaves");
        assert!(registry.get(&r1).is_some(), "re-registered rank stays");

        let merged = HashMap::from([
            (WorkerRemovalRequest::generation_pin(&r1), Some(g1)),
            (r1.as_str().to_owned(), Some(1)),
        ]);
        remove_pinned(&registry, merged, || ()).await;
        assert!(registry.get(&r1).is_none(), "merged revision pin matches");

        let orphan = rank(0);
        let absent_id = WorkerId::new();
        let guarded = HashMap::from([(WorkerRemovalRequest::generation_pin(&absent_id), Some(g0))]);
        assert!(
            !pin_matches(&registry, &guarded, &absent_id, orphan.as_ref()),
            "guarded generation pin rejects when generation is unavailable"
        );
    }

    #[tokio::test]
    async fn a_reservation_pin_leaves_a_worker_registered_under_its_id_standing() {
        let registry = Arc::new(WorkerRegistry::new());
        let worker = BasicWorkerBuilder::new("http://group:8000").build();
        let id = registry.register(Arc::new(worker)).unwrap();
        let pin = WorkerRemovalRequest::reservation_pin(&id);
        assert_eq!(
            WorkerRemovalRequest::reservation_pin_id(&pin),
            Some(id.as_str())
        );
        assert_eq!(WorkerRemovalRequest::reservation_pin_id(id.as_str()), None);
        assert_eq!(
            WorkerRemovalRequest::reservation_pin_id(&WorkerRemovalRequest::group_pin(&id)),
            None
        );

        let pins = HashMap::from([(pin, None)]);
        remove_pinned(&registry, pins, || ()).await;
        assert!(registry.get(&id).is_some());
        assert_eq!(registry.len(), 1);
    }
}
