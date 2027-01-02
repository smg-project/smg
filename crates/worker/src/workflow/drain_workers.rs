use std::{collections::HashMap, sync::Arc, time::Duration};

use async_trait::async_trait;
use tracing::{debug, info};
use wfaas::{StepExecutor, StepResult, WorkflowContext, WorkflowError, WorkflowResult};

use super::{
    data::WorkerRemovalWorkflowData,
    find_workers_to_remove::{self as remove_pins, WorkerRemovalRequest},
    host::{require_host, WorkflowHost},
};
use crate::{
    identity::{basic::Worker, endpoint::Endpoint},
    registry::{Generation, WorkerId, WorkerRegistry},
    worker::WorkerStatus,
};

/// What a removal's pins make of the worker at a URL in the live registry.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Pin {
    Absent,
    LeftAlone,
    Held { id: WorkerId, revision: u64 },
}

/// Read the removal's pin for a URL. A revision the request pinned still needs to be checked at
/// the drain, since the worker can move after the pin was read.
pub fn pin<G: Generation>(
    registry: &WorkerRegistry<G>,
    pins: Option<&HashMap<String, Option<u64>>>,
    url: &str,
) -> Pin {
    let Some(id) = registry.get_id_by_url(url) else {
        return Pin::Absent;
    };
    let Some(worker) = registry.get(&id) else {
        return Pin::Absent;
    };
    // Read revision before generation (paired with replace_as) so gen == g never sees a newer rev.
    let revision = worker.revision();
    if let Some(pins) = pins {
        if let Some(expected_gen) = pins.get(&WorkerRemovalRequest::generation_pin(&id)) {
            match (expected_gen, registry.registration_generation(&id)) {
                (None, _) => return Pin::Held { id, revision },
                (Some(g), Some(cur)) if cur == *g => return Pin::Held { id, revision },
                (Some(_), None) if registry.get(&id).is_none() => return Pin::Absent,
                _ => {}
            }
        }
        match pins.get(id.as_str()) {
            None => return Pin::LeftAlone,
            Some(Some(revision)) => {
                return Pin::Held {
                    id,
                    revision: *revision,
                }
            }
            Some(None) => {}
        }
    }
    Pin::Held { id, revision }
}

/// Moves the job's `Ready` workers to `Draining` and waits out their drain settle window before
/// later steps remove them. Generation-pinned `Pending`, `NotReady`, and `Failed` targets are also
/// marked `Draining` without waiting so they cannot be promoted to `Ready` before removal.
pub struct DrainWorkersStep;

/// Waits out the longest drain settle window among the workers the job marked drained.
pub struct SettleDrainedWorkersStep;

async fn settle_drained_workers(workers: &[Arc<dyn Worker>]) {
    let Some(seconds) = workers
        .iter()
        .map(|worker| worker.metadata().health_config.drain_settle_secs)
        .max()
    else {
        debug!("No drained workers, skipping settle");
        return;
    };

    info!(
        "Draining {} worker(s) for {}s before removal",
        workers.len(),
        seconds
    );
    tokio::time::sleep(Duration::from_secs(seconds)).await;
}

#[async_trait]
impl<H: WorkflowHost> StepExecutor<WorkerRemovalWorkflowData<H>> for SettleDrainedWorkersStep {
    async fn execute(
        &self,
        context: &mut WorkflowContext<WorkerRemovalWorkflowData<H>>,
    ) -> WorkflowResult<StepResult> {
        settle_drained_workers(&context.data.drained_workers).await;
        Ok(StepResult::Success)
    }
}

#[async_trait]
impl<H: WorkflowHost> StepExecutor<WorkerRemovalWorkflowData<H>> for DrainWorkersStep {
    async fn execute(
        &self,
        context: &mut WorkflowContext<WorkerRemovalWorkflowData<H>>,
    ) -> WorkflowResult<StepResult> {
        let host = require_host(context.data.host.as_ref())?;
        let workers_to_remove = context
            .data
            .actual_workers_to_remove
            .clone()
            .ok_or_else(|| WorkflowError::ContextValueNotFound("workers_to_remove".to_string()))?;

        context.data.drained_workers.clear();
        if let Some(pins) = context.data.config.expected_revisions.as_mut() {
            pins.retain(|k, _| !k.starts_with(remove_pins::DRAINED_GEN_PREFIX));
        }
        if workers_to_remove.is_empty() {
            return Ok(StepResult::Success);
        }

        let registry = host.worker_registry();
        let mut kept: Vec<Arc<dyn Worker>> = Vec::with_capacity(workers_to_remove.len());

        for snapshot in &workers_to_remove {
            // Resolve against the live registry: a worker that became `Ready` after
            // `find_workers_to_remove` ran would otherwise bypass the drain.
            let url = snapshot.url();
            let pins = context.data.config.expected_revisions.as_ref();
            let worker_id = match pin(registry, pins, url) {
                Pin::Absent => {
                    debug!(
                        "Worker {} not in registry, skipping drain transition",
                        Endpoint::redacted_str(url)
                    );
                    kept.push(Arc::clone(snapshot));
                    continue;
                }
                Pin::LeftAlone => {
                    debug!(
                        "Worker {} was registered under the URL after the removal's selection, left alone",
                        Endpoint::redacted_str(url)
                    );
                    continue;
                }
                Pin::Held { id, .. } => id,
            };
            // Check status and pins under the worker lock; mark generation-pinned non-Ready targets
            // Draining without sleeping so PATCH or probes cannot promote them before removal.
            let drained = registry.transition_under_lock(&worker_id, None, |worker| {
                let (status, rev) = (worker.status(), worker.revision());
                let gen_match = pins
                    .is_some_and(|p| remove_pins::generation_pin_matches(registry, p, &worker_id));
                let keep = gen_match
                    || pins.is_none_or(|p| remove_pins::revision_pin_matches(p, &worker_id, rev));
                let mark = keep
                    && (status == WorkerStatus::Ready
                        || (gen_match && status != WorkerStatus::Draining));
                let drained_gen = (keep && (mark || status == WorkerStatus::Draining))
                    .then(|| registry.set_drain_mark(&worker_id, Some(rev)))
                    .flatten();
                (
                    keep.then(|| (Arc::clone(worker), status, drained_gen)),
                    mark.then_some(WorkerStatus::Draining),
                )
            });
            match drained.and_then(|(hit, _)| hit) {
                Some((worker, status, drained_gen)) => {
                    // Another removal may already be settling this worker; waiting keeps this job
                    // from removing it inside that removal's drain window.
                    if matches!(status, WorkerStatus::Ready | WorkerStatus::Draining) {
                        context.data.drained_workers.push(worker);
                    }
                    if let (Some(g), Some(p)) =
                        (drained_gen, &mut context.data.config.expected_revisions)
                    {
                        p.insert(remove_pins::drained_gen_pin(&worker_id), Some(g));
                    }
                    kept.push(Arc::clone(snapshot));
                }
                // A revision the request pinned that no longer holds means a replacement, which the
                // job leaves alone; otherwise the worker stays the job's.
                None => match (pins, registry.get(&worker_id)) {
                    (Some(_), Some(current)) => debug!(
                        worker_url = %Endpoint::redacted_str(url),
                        current_revision = current.revision(),
                        "Worker was replaced after the removal's selection, left alone"
                    ),
                    _ => {
                        debug!(
                            "Worker {} disappeared from registry, skipping drain transition",
                            Endpoint::redacted_str(url)
                        );
                        kept.push(Arc::clone(snapshot));
                    }
                },
            }
        }

        if kept.len() != workers_to_remove.len() {
            context.data.keep_only(kept);
        }

        settle_drained_workers(&context.data.drained_workers).await;
        Ok(StepResult::Success)
    }

    fn is_retryable(&self, _error: &WorkflowError) -> bool {
        false
    }
}

#[cfg(test)]
mod tests {
    use std::{collections::HashMap, sync::Arc};

    use wfaas::WorkflowInstanceId;

    use super::*;
    use crate::{
        jobs::WorkerJobAsker,
        test_support::{BasicWorkerBuilder, WorkerRegistry},
        worker::{HealthCheckConfig, WorkerType},
        workflow::{data::WorkerList, host::testing::RegistryHost},
    };

    type WorkerRemovalWorkflowData = super::WorkerRemovalWorkflowData<RegistryHost>;

    #[test]
    fn a_removals_pins_are_read_in_one_place() {
        let url = "http://worker:8000";
        let worker = build_worker(url, 0, WorkerStatus::Ready);
        let host = make_host(&[Arc::clone(&worker)]);
        let registry = host.worker_registry();
        let id = registry.get_id_by_url(url).expect("the registered worker");
        let revision = worker.revision();
        let mut pins = HashMap::new();

        assert_eq!(pin(registry, Some(&pins), "http://absent"), Pin::Absent);
        assert_eq!(pin(registry, Some(&pins), url), Pin::LeftAlone);
        pins.insert(id.as_str().to_owned(), Some(revision + 1));
        assert_eq!(
            pin(registry, Some(&pins), url),
            Pin::Held {
                id: id.clone(),
                revision: revision + 1,
            }
        );
        pins.insert(id.as_str().to_owned(), None);
        for pins in [Some(&pins), None] {
            assert_eq!(
                pin(registry, pins, url),
                Pin::Held {
                    id: id.clone(),
                    revision,
                }
            );
        }
    }

    #[test]
    fn pin_honors_generation_pins_when_merged_with_revision_pins() {
        let url = "http://worker-merged:8000";
        let host = make_host(&[build_worker(url, 0, WorkerStatus::Ready)]);
        let registry = host.worker_registry();
        let id = registry.get_id_by_url(url).expect("registered");
        let g0 = registry.registration_generation(&id).expect("gen");
        let gen_key = WorkerRemovalRequest::generation_pin(&id);

        let merged = HashMap::from([
            (id.as_str().to_owned(), Some(0)),
            (gen_key.clone(), Some(g0)),
        ]);
        let merged_any_gen =
            HashMap::from([(id.as_str().to_owned(), Some(0)), (gen_key.clone(), None)]);
        let gen_only = HashMap::from([(gen_key.clone(), Some(g0))]);

        assert!(registry.replace_claiming_local(&id, build_worker(url, 0, WorkerStatus::Ready), 0));
        assert_eq!(
            pin(registry, Some(&merged), url),
            Pin::Held {
                id: id.clone(),
                revision: 1,
            },
            "merged exact-revision + generation pin follows carry PATCH revision"
        );
        assert_eq!(
            pin(registry, Some(&merged_any_gen), url),
            Pin::Held {
                id: id.clone(),
                revision: 1,
            },
            "merged exact-revision + unguarded generation pin follows live revision"
        );
        assert_eq!(
            pin(registry, Some(&gen_only), url),
            Pin::Held {
                id: id.clone(),
                revision: 1,
            }
        );

        assert_eq!(
            registry.register_or_replace_clearing_drain(build_worker(url, 0, WorkerStatus::Ready)),
            id
        );
        assert_eq!(
            pin(registry, Some(&merged), url),
            Pin::Held {
                id: id.clone(),
                revision: 0,
            },
            "mismatched generation pin falls back to exact revision pin"
        );
        let merged_current_rev = HashMap::from([
            (id.as_str().to_owned(), Some(2)),
            (gen_key.clone(), Some(g0)),
        ]);
        assert_eq!(
            pin(registry, Some(&merged_current_rev), url),
            Pin::Held {
                id: id.clone(),
                revision: 2,
            }
        );
        assert_eq!(
            pin(registry, Some(&merged_any_gen), url),
            Pin::Held {
                id: id.clone(),
                revision: 2,
            }
        );
        assert_eq!(pin(registry, Some(&gen_only), url), Pin::LeftAlone);
    }

    #[test]
    fn pin_does_not_leak_concurrent_upsert_revision_on_generation_pin() {
        use std::sync::Mutex;

        use crate::{
            connection::engine::EngineConnection,
            health::{circuit_breaker::CircuitState, resilience::ResolvedResilience},
            identity::{basic::ConnectionMode, error::WorkerResult, metadata::WorkerMetadata},
            runtime::WorkerRuntime,
        };

        struct ReplaceOnRevisionRead {
            inner: Arc<dyn Worker>,
            on_revision_read: Mutex<Option<Box<dyn FnOnce() + Send>>>,
        }

        impl std::fmt::Debug for ReplaceOnRevisionRead {
            fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                std::fmt::Debug::fmt(&self.inner, f)
            }
        }

        #[async_trait]
        impl Worker for ReplaceOnRevisionRead {
            fn as_any(&self) -> &dyn std::any::Any {
                self.inner.as_any()
            }
            fn url(&self) -> &str {
                self.inner.url()
            }
            fn api_key(&self) -> Option<&String> {
                self.inner.api_key()
            }
            fn worker_type(&self) -> &WorkerType {
                self.inner.worker_type()
            }
            fn connection_mode(&self) -> &ConnectionMode {
                self.inner.connection_mode()
            }
            fn status(&self) -> WorkerStatus {
                self.inner.status()
            }
            fn revision(&self) -> u64 {
                let hook = self.on_revision_read.lock().unwrap().take();
                if let Some(hook) = hook {
                    hook();
                }
                self.inner.revision()
            }
            fn set_status(&self, status: WorkerStatus) {
                self.inner.set_status(status);
            }
            fn runtime_state(&self) -> Option<Arc<WorkerRuntime>> {
                self.inner.runtime_state()
            }
            fn inherit_shared_state_from(&self, other: &dyn Worker) -> bool {
                self.inner.inherit_shared_state_from(other)
            }
            fn load(&self) -> usize {
                self.inner.load()
            }
            fn increment_load(&self) {
                self.inner.increment_load();
            }
            fn decrement_load(&self) {
                self.inner.decrement_load();
            }
            fn routing_key_load(&self) -> usize {
                self.inner.routing_key_load()
            }
            fn routing_key_inflight(&self, routing_key: &str) -> usize {
                self.inner.routing_key_inflight(routing_key)
            }
            fn increment_routing_key_load(&self, routing_key: &str) {
                self.inner.increment_routing_key_load(routing_key);
            }
            fn decrement_routing_key_load(&self, routing_key: &str) {
                self.inner.decrement_routing_key_load(routing_key);
            }
            fn processed_requests(&self) -> usize {
                self.inner.processed_requests()
            }
            fn increment_processed(&self) {
                self.inner.increment_processed();
            }
            fn metadata(&self) -> &WorkerMetadata {
                self.inner.metadata()
            }
            fn circuit_breaker_state(&self) -> CircuitState {
                self.inner.circuit_breaker_state()
            }
            fn circuit_breaker_can_execute(&self) -> bool {
                self.inner.circuit_breaker_can_execute()
            }
            fn record_circuit_breaker_outcome(&self, success: bool) {
                self.inner.record_circuit_breaker_outcome(success);
            }
            fn resilience(&self) -> &ResolvedResilience {
                self.inner.resilience()
            }
            fn http_client(&self) -> Arc<reqwest::Client> {
                self.inner.http_client()
            }
            fn http_client_handle_if_initialized(&self) -> Option<Arc<reqwest::Client>> {
                self.inner.http_client_handle_if_initialized()
            }
            async fn check_health_async(&self) -> WorkerResult<()> {
                self.inner.check_health_async().await
            }
            async fn engine_connection(&self) -> WorkerResult<Option<Arc<dyn EngineConnection>>> {
                self.inner.engine_connection().await
            }
        }

        let race_url = "http://worker-toctou:8000";
        let race_registry = Arc::new(WorkerRegistry::new());
        let reg_for_hook = Arc::clone(&race_registry);
        let wrapped: Arc<dyn Worker> = Arc::new(ReplaceOnRevisionRead {
            inner: build_worker(race_url, 0, WorkerStatus::Ready),
            on_revision_read: Mutex::new(Some(Box::new(move || {
                reg_for_hook.register_or_replace_clearing_drain(build_worker(
                    race_url,
                    0,
                    WorkerStatus::Ready,
                ));
            }))),
        });
        let (race_id, g0) = race_registry
            .register_with_generation(wrapped)
            .expect("registered");
        let race_pins = HashMap::from([(WorkerRemovalRequest::generation_pin(&race_id), Some(g0))]);
        assert_eq!(
            pin(&race_registry, Some(&race_pins), race_url),
            Pin::LeftAlone,
            "pin must reject a concurrent upsert whose revision became visible"
        );
        assert_eq!(race_registry.get(&race_id).unwrap().revision(), 1);
        assert!(race_registry.registration_generation(&race_id) > Some(g0));
    }

    fn build_worker(url: &str, drain_secs: u64, status: WorkerStatus) -> Arc<dyn Worker> {
        let worker: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new(url)
                .worker_type(WorkerType::Regular)
                .health_config(HealthCheckConfig {
                    disable_health_check: true,
                    drain_settle_secs: drain_secs,
                    ..Default::default()
                })
                .build(),
        );
        worker.set_status(status);
        worker
    }

    fn make_host(workers: &[Arc<dyn Worker>]) -> Arc<RegistryHost> {
        let registry = Arc::new(WorkerRegistry::new());
        for w in workers {
            registry.register(Arc::clone(w)).unwrap();
        }
        Arc::new(RegistryHost {
            worker_registry: registry,
        })
    }

    fn make_context(
        host: Arc<RegistryHost>,
        workers: Vec<Arc<dyn Worker>>,
    ) -> WorkflowContext<WorkerRemovalWorkflowData> {
        let worker_urls: Vec<String> = workers.iter().map(|w| w.url().to_string()).collect();
        let data = WorkerRemovalWorkflowData {
            asker: WorkerJobAsker::Api,
            config: WorkerRemovalRequest {
                url: worker_urls.first().cloned().unwrap_or_default(),
                expected_revisions: None,
            },
            workers_to_remove: Some(WorkerList::from_workers(&workers)),
            worker_urls,
            affected_models: std::collections::HashSet::new(),
            host: Some(host),
            actual_workers_to_remove: Some(workers),
            drained_workers: Vec::new(),
            removed_workers: Vec::new(),
        };
        WorkflowContext::new(WorkflowInstanceId::new(), data)
    }

    #[tokio::test(start_paused = true)]
    async fn test_drain_workers_step_skips_when_workers_list_empty() {
        let host = make_host(&[]);
        let mut ctx = make_context(host, vec![]);
        let result = DrainWorkersStep.execute(&mut ctx).await.unwrap();
        assert_eq!(result, StepResult::Success);
    }

    #[tokio::test(start_paused = true)]
    async fn test_drain_workers_step_skips_when_no_ready_workers() {
        let worker = build_worker("http://w1:8080", 30, WorkerStatus::Failed);
        let host = make_host(&[Arc::clone(&worker)]);
        let mut ctx = make_context(Arc::clone(&host), vec![Arc::clone(&worker)]);

        let start = tokio::time::Instant::now();
        let result = DrainWorkersStep.execute(&mut ctx).await.unwrap();
        let elapsed = start.elapsed();

        assert_eq!(result, StepResult::Success);
        assert!(
            elapsed < Duration::from_millis(1),
            "non-Ready workers should not trigger sleep, elapsed={elapsed:?}"
        );
        assert_eq!(worker.status(), WorkerStatus::Failed);
    }

    #[tokio::test(start_paused = true)]
    async fn test_drain_workers_step_transitions_ready_to_draining() {
        let worker = build_worker("http://w1:8080", 5, WorkerStatus::Ready);
        let host = make_host(&[Arc::clone(&worker)]);
        let mut ctx = make_context(Arc::clone(&host), vec![Arc::clone(&worker)]);

        #[expect(
            clippy::disallowed_methods,
            reason = "test-only spawn awaited via the JoinHandle below"
        )]
        let step_handle = tokio::spawn(async move { DrainWorkersStep.execute(&mut ctx).await });

        tokio::task::yield_now().await;
        assert_eq!(worker.status(), WorkerStatus::Draining);

        assert!(!step_handle.is_finished(), "step should still be in sleep");

        tokio::time::advance(Duration::from_secs(5)).await;
        let result = step_handle.await.unwrap().unwrap();
        assert_eq!(result, StepResult::Success);
    }

    #[tokio::test(start_paused = true)]
    async fn test_drain_workers_step_uses_max_drain_settle() {
        let w1 = build_worker("http://w1:8080", 3, WorkerStatus::Ready);
        let w2 = build_worker("http://w2:8080", 7, WorkerStatus::Ready);
        let host = make_host(&[Arc::clone(&w1), Arc::clone(&w2)]);
        let mut ctx = make_context(Arc::clone(&host), vec![Arc::clone(&w1), Arc::clone(&w2)]);

        #[expect(
            clippy::disallowed_methods,
            reason = "test-only spawn awaited via the JoinHandle below"
        )]
        let step_handle = tokio::spawn(async move { DrainWorkersStep.execute(&mut ctx).await });

        tokio::task::yield_now().await;
        assert_eq!(w1.status(), WorkerStatus::Draining);
        assert_eq!(w2.status(), WorkerStatus::Draining);

        tokio::time::advance(Duration::from_secs(3)).await;
        tokio::task::yield_now().await;
        assert!(!step_handle.is_finished(), "step should still be in sleep");

        tokio::time::advance(Duration::from_secs(4)).await;
        let result = step_handle.await.unwrap().unwrap();
        assert_eq!(result, StepResult::Success);
    }

    #[tokio::test(start_paused = true)]
    async fn the_drain_step_settles_by_the_same_function() {
        let first = build_worker("http://worker-a:8080", 2, WorkerStatus::Ready);
        let selected = build_worker("http://worker-b:8080", 3, WorkerStatus::Ready);
        let replacement = build_worker(selected.url(), 7, WorkerStatus::Ready);
        let host = make_host(&[Arc::clone(&first), Arc::clone(&selected)]);
        let id = host.worker_registry.get_id_by_url(selected.url()).unwrap();
        assert!(host.worker_registry.replace(&id, Arc::clone(&replacement)));
        let mut ctx = make_context(host, vec![Arc::clone(&first), Arc::clone(&selected)]);
        ctx.data.drained_workers.push(selected);

        let start = tokio::time::Instant::now();
        assert_eq!(
            DrainWorkersStep.execute(&mut ctx).await.unwrap(),
            StepResult::Success
        );
        assert_eq!(start.elapsed(), Duration::from_secs(7));
        let [first_drained, second_drained] = ctx.data.drained_workers.as_slice() else {
            panic!("two workers should have drained");
        };
        assert!(Arc::ptr_eq(first_drained, &first));
        assert!(Arc::ptr_eq(second_drained, &replacement));
        assert_eq!(first_drained.status(), WorkerStatus::Draining);
        assert_eq!(second_drained.status(), WorkerStatus::Draining);
    }

    #[test]
    fn drained_workers_stay_in_memory_when_the_selection_changes() {
        let url = "http://worker:8000";
        let drained = build_worker(url, 7, WorkerStatus::Draining);
        let mut data = make_context(make_host(&[]), vec![Arc::clone(&drained)]).data;
        data.drained_workers.push(Arc::clone(&drained));

        let saved = serde_json::json!({
            "config": {"url": url, "expected_revisions": null},
            "asker": "Api",
            "workers_to_remove": {"worker_urls": [url]},
            "worker_urls": [url],
            "affected_models": [],
        });
        assert_eq!(serde_json::to_value(&data).unwrap(), saved);
        let restored: WorkerRemovalWorkflowData = serde_json::from_value(saved).unwrap();
        assert!(restored.drained_workers.is_empty());

        let mut copy = data.clone();
        copy.keep_only(Vec::new());
        assert!(copy.worker_urls.is_empty());
        let [retained] = copy.drained_workers.as_slice() else {
            panic!("the drained worker should still be held");
        };
        assert!(Arc::ptr_eq(retained, &drained));
    }

    #[tokio::test(start_paused = true)]
    async fn test_drain_workers_step_uses_live_registry_status_not_snapshot() {
        let worker = build_worker("http://w-live:8080", 5, WorkerStatus::Pending);
        let host = make_host(&[Arc::clone(&worker)]);
        let snapshot = vec![Arc::clone(&worker)];
        worker.set_status(WorkerStatus::Ready);

        let mut ctx = make_context(Arc::clone(&host), snapshot);

        #[expect(
            clippy::disallowed_methods,
            reason = "test-only spawn awaited via the JoinHandle below"
        )]
        let step_handle = tokio::spawn(async move { DrainWorkersStep.execute(&mut ctx).await });

        tokio::task::yield_now().await;
        assert_eq!(worker.status(), WorkerStatus::Draining);

        tokio::time::advance(Duration::from_secs(5)).await;
        let result = step_handle.await.unwrap().unwrap();
        assert_eq!(result, StepResult::Success);
    }

    #[tokio::test(start_paused = true)]
    async fn test_drain_workers_step_drain_secs_zero_skips_sleep() {
        // drain_settle_secs == 0 means no drain window: Ready workers still become Draining, so
        // policies stop selecting them, but the step does not sleep.
        let worker = build_worker("http://w1:8080", 0, WorkerStatus::Ready);
        let host = make_host(&[Arc::clone(&worker)]);
        let mut ctx = make_context(Arc::clone(&host), vec![Arc::clone(&worker)]);

        let start = tokio::time::Instant::now();
        let result = DrainWorkersStep.execute(&mut ctx).await.unwrap();
        let elapsed = start.elapsed();

        assert_eq!(result, StepResult::Success);
        assert!(
            elapsed < Duration::from_millis(1),
            "drain_secs=0 should not sleep, elapsed={elapsed:?}"
        );
        assert_eq!(worker.status(), WorkerStatus::Draining);
    }

    #[tokio::test]
    async fn test_drain_workers_step_keeps_a_demotion_written_between_its_read_and_its_write() {
        use crate::registry::event::WorkerEvent;

        let worker = build_worker("http://w1:8080", 0, WorkerStatus::Ready);
        let host = make_host(&[Arc::clone(&worker)]);
        let registry = &host.worker_registry;
        let worker_id = registry
            .get_id_by_url("http://w1:8080")
            .expect("registered");
        let revision = worker.revision();
        let mut events = registry.subscribe_events();
        let mut ctx = make_context(Arc::clone(&host), vec![Arc::clone(&worker)]);

        // The step runs on its own thread and runtime so that, paused at the
        // seam, it blocks neither this test nor the write placed in between.
        let result = registry.with_another_write_before_the_lock(
            |_| {
                tokio::runtime::Builder::new_current_thread()
                    .enable_all()
                    .build()
                    .expect("a runtime for the step")
                    .block_on(DrainWorkersStep.execute(&mut ctx))
            },
            |registry| {
                let ((), transition) = registry
                    .apply_if_revision(&worker_id, revision, |_| ((), Some(WorkerStatus::NotReady)))
                    .expect("the worker is there and current");
                assert_eq!(
                    transition,
                    Some((WorkerStatus::Ready, WorkerStatus::NotReady))
                );
            },
        );

        assert_eq!(result.expect("the step succeeds"), StepResult::Success);
        assert_eq!(
            worker.status(),
            WorkerStatus::NotReady,
            "the demotion written in between stands"
        );
        match events.try_recv() {
            Ok(WorkerEvent::StatusChanged {
                old_status,
                new_status,
                ..
            }) => assert_eq!(
                (old_status, new_status),
                (WorkerStatus::Ready, WorkerStatus::NotReady),
                "the demotion's event"
            ),
            other => panic!("expected the demotion's StatusChanged, got {other:?}"),
        }
        assert!(
            events.try_recv().is_err(),
            "the step published nothing: no Draining"
        );
    }

    #[tokio::test]
    async fn an_unguarded_pin_drains_a_worker_rebuilt_before_the_lock() {
        for (label, pinned_revision) in [("unguarded", None), ("exact revision", Some(0))] {
            let url = "http://w1:8080";
            let worker = build_worker(url, 0, WorkerStatus::Ready);
            let host = make_host(&[Arc::clone(&worker)]);
            let registry = &host.worker_registry;
            let worker_id = registry.get_id_by_url(url).expect("registered");
            let mut ctx = make_context(Arc::clone(&host), vec![Arc::clone(&worker)]);
            ctx.data.config.expected_revisions = Some(HashMap::from([(
                worker_id.as_str().to_owned(),
                pinned_revision,
            )]));

            let result = registry.with_another_write_before_the_lock(
                |_| {
                    tokio::runtime::Builder::new_current_thread()
                        .enable_all()
                        .build()
                        .expect("a runtime for the step")
                        .block_on(DrainWorkersStep.execute(&mut ctx))
                },
                |registry| {
                    let rebuilt = build_worker(url, 0, WorkerStatus::Ready);
                    assert!(
                        registry.replace_claiming_local(&worker_id, rebuilt, 0),
                        "{label}: PATCH rebuilds the Ready worker before the lock"
                    );
                },
            );

            assert_eq!(result.expect("the step succeeds"), StepResult::Success);
            let current = registry.get(&worker_id).expect("rebuilt worker stands");
            assert_eq!(current.revision(), 1, "{label}");
            if pinned_revision.is_none() {
                assert_eq!(
                    current.status(),
                    WorkerStatus::Draining,
                    "{label}: rebuilt worker enters Draining"
                );
                assert_eq!(
                    ctx.data.drained_workers.len(),
                    1,
                    "{label}: rebuilt worker enters the settle list"
                );
                assert_eq!(
                    ctx.data.actual_workers_to_remove.as_ref().map(Vec::len),
                    Some(1),
                    "{label}: rebuilt worker stays queued for removal after settling"
                );
            } else {
                assert_eq!(
                    current.status(),
                    WorkerStatus::Ready,
                    "{label}: exact-revision pin leaves rebuilt worker Ready"
                );
                assert!(
                    ctx.data.drained_workers.is_empty(),
                    "{label}: exact-revision pin does not settle replacement"
                );
                assert!(
                    ctx.data
                        .actual_workers_to_remove
                        .as_ref()
                        .is_some_and(Vec::is_empty),
                    "{label}: exact-revision pin drops replacement from removal"
                );
            }
        }
    }

    #[tokio::test]
    async fn a_generation_pin_drains_a_carry_rebuild_and_skips_a_registration_before_the_lock() {
        for (label, is_registration) in [("carry PATCH rebuild", false), ("upsert reclaim", true)] {
            let url = "http://w-gen:8080";
            let worker = build_worker(url, 0, WorkerStatus::Ready);
            let host = make_host(&[Arc::clone(&worker)]);
            let registry = &host.worker_registry;
            let worker_id = registry.get_id_by_url(url).expect("registered");
            let g0 = registry.registration_generation(&worker_id).expect("gen");
            let mut ctx = make_context(Arc::clone(&host), vec![Arc::clone(&worker)]);
            ctx.data.config.expected_revisions = Some(HashMap::from([(
                WorkerRemovalRequest::generation_pin(&worker_id),
                Some(g0),
            )]));

            let result = registry.with_another_write_before_the_lock(
                |_| {
                    tokio::runtime::Builder::new_current_thread()
                        .enable_all()
                        .build()
                        .expect("a runtime for the step")
                        .block_on(DrainWorkersStep.execute(&mut ctx))
                },
                |registry| {
                    let rebuilt = build_worker(url, 0, WorkerStatus::Ready);
                    if is_registration {
                        assert_eq!(
                            registry.register_or_replace_clearing_drain(rebuilt),
                            worker_id
                        );
                    } else {
                        assert!(registry.replace_claiming_local(&worker_id, rebuilt, 0));
                    }
                },
            );

            assert_eq!(result.expect("the step succeeds"), StepResult::Success);
            let current = registry.get(&worker_id).expect("rebuilt worker stands");
            assert_eq!(current.revision(), 1, "{label}");
            if is_registration {
                assert!(
                    registry.registration_generation(&worker_id) > Some(g0),
                    "{label}"
                );
                assert_eq!(current.status(), WorkerStatus::Ready, "{label}");
                assert!(ctx.data.drained_workers.is_empty(), "{label}");
                assert!(
                    ctx.data
                        .actual_workers_to_remove
                        .as_ref()
                        .is_some_and(Vec::is_empty),
                    "{label}"
                );
            } else {
                assert_eq!(
                    registry.registration_generation(&worker_id),
                    Some(g0),
                    "{label}"
                );
                assert_eq!(current.status(), WorkerStatus::Draining, "{label}");
                assert_eq!(ctx.data.drained_workers.len(), 1, "{label}");
                assert_eq!(
                    ctx.data.actual_workers_to_remove.as_ref().map(Vec::len),
                    Some(1),
                    "{label}"
                );
            }
        }
    }

    fn make_pinned_context(
        host: Arc<RegistryHost>,
        workers: Vec<Arc<dyn Worker>>,
        expected_revisions: HashMap<String, Option<u64>>,
    ) -> WorkflowContext<WorkerRemovalWorkflowData> {
        let mut ctx = make_context(host, workers);
        ctx.data.config.expected_revisions = Some(expected_revisions);
        ctx
    }

    #[tokio::test(start_paused = true)]
    async fn a_worker_replaced_after_the_selection_is_left_out_of_a_pinned_removal() {
        let url = "http://w1:8080";
        let found = build_worker(url, 5, WorkerStatus::Ready);
        let host = make_host(&[Arc::clone(&found)]);
        let id = host.worker_registry.get_id_by_url(url).expect("registered");
        let pinned = found.revision();
        let mut ctx = make_pinned_context(
            Arc::clone(&host),
            vec![Arc::clone(&found)],
            HashMap::from([(id.as_str().to_string(), Some(pinned))]),
        );
        let replacement = build_worker(url, 5, WorkerStatus::Ready);
        assert!(
            host.worker_registry.replace(&id, Arc::clone(&replacement)),
            "the replacement lands"
        );
        assert_ne!(
            replacement.revision(),
            pinned,
            "the replacement moved the revision"
        );

        let start = tokio::time::Instant::now();
        let result = DrainWorkersStep.execute(&mut ctx).await.unwrap();

        assert_eq!(result, StepResult::Success);
        assert!(
            start.elapsed() < Duration::from_millis(1),
            "nothing of the job drains, so the step does not sleep"
        );
        assert_eq!(
            replacement.status(),
            WorkerStatus::Ready,
            "the replacement is not drained"
        );
        assert!(
            ctx.data.worker_urls.is_empty(),
            "the replacement is out of the job's URLs"
        );
        assert!(
            ctx.data
                .actual_workers_to_remove
                .as_ref()
                .is_some_and(Vec::is_empty),
            "the replacement is out of the job's workers"
        );
        assert!(
            ctx.data.affected_models.is_empty(),
            "the replacement's model is out of the job's models"
        );
    }

    #[tokio::test]
    async fn a_replacement_written_between_the_drains_read_and_its_write_is_left_out() {
        let url = "http://w1:8080";
        let found = build_worker(url, 0, WorkerStatus::Ready);
        let host = make_host(&[Arc::clone(&found)]);
        let registry = &host.worker_registry;
        let id = registry.get_id_by_url(url).expect("registered");
        let pinned = found.revision();
        let replacement = build_worker(url, 0, WorkerStatus::Ready);
        let mut ctx = make_pinned_context(
            Arc::clone(&host),
            vec![Arc::clone(&found)],
            HashMap::from([(id.as_str().to_string(), Some(pinned))]),
        );

        let result = registry.with_another_write_before_the_lock(
            |_| {
                tokio::runtime::Builder::new_current_thread()
                    .enable_all()
                    .build()
                    .expect("a runtime for the step")
                    .block_on(DrainWorkersStep.execute(&mut ctx))
            },
            |registry| {
                assert!(
                    registry.replace(&id, Arc::clone(&replacement)),
                    "the replacement lands between the read and the write"
                );
            },
        );

        assert_eq!(result.expect("the step succeeds"), StepResult::Success);
        assert_eq!(
            replacement.status(),
            WorkerStatus::Ready,
            "the replacement written in between is not drained"
        );
        assert!(
            ctx.data.worker_urls.is_empty(),
            "the replacement is out of the job"
        );
    }

    #[tokio::test(start_paused = true)]
    async fn a_registration_under_the_url_since_the_selection_is_left_out_of_a_pinned_removal() {
        let url = "http://w1:8080";
        let found = build_worker(url, 5, WorkerStatus::Ready);
        let host = make_host(&[Arc::clone(&found)]);
        let registry = &host.worker_registry;
        let id = registry.get_id_by_url(url).expect("registered");
        let mut ctx = make_pinned_context(
            Arc::clone(&host),
            vec![Arc::clone(&found)],
            HashMap::from([(id.as_str().to_string(), Some(found.revision()))]),
        );
        assert!(registry.remove(&id).is_some(), "the worker found leaves");
        let fresh = build_worker(url, 5, WorkerStatus::Ready);
        let fresh_id = registry
            .register(Arc::clone(&fresh))
            .expect("the fresh registration lands");
        assert_ne!(
            fresh_id.as_str(),
            id.as_str(),
            "the registration has a fresh id"
        );

        let result = DrainWorkersStep.execute(&mut ctx).await.unwrap();

        assert_eq!(result, StepResult::Success);
        assert_eq!(
            fresh.status(),
            WorkerStatus::Ready,
            "the fresh worker is not drained"
        );
        assert!(
            ctx.data.worker_urls.is_empty(),
            "the fresh worker is out of the job"
        );
    }

    #[tokio::test(start_paused = true)]
    async fn a_worker_pinned_at_no_revision_is_drained_as_it_stands() {
        let url = "http://w1:8080";
        let found = build_worker(url, 5, WorkerStatus::Ready);
        let host = make_host(&[Arc::clone(&found)]);
        let id = host.worker_registry.get_id_by_url(url).expect("registered");
        let mut ctx = make_pinned_context(
            Arc::clone(&host),
            vec![Arc::clone(&found)],
            HashMap::from([(id.as_str().to_string(), None)]),
        );
        let replacement = build_worker(url, 5, WorkerStatus::Ready);
        assert!(
            host.worker_registry.replace(&id, Arc::clone(&replacement)),
            "the replacement lands"
        );

        #[expect(
            clippy::disallowed_methods,
            reason = "test-only spawn awaited via the JoinHandle below"
        )]
        let step_handle = tokio::spawn(async move {
            let result = DrainWorkersStep.execute(&mut ctx).await;
            (result, ctx)
        });

        tokio::task::yield_now().await;
        assert_eq!(
            replacement.status(),
            WorkerStatus::Draining,
            "the rebuild under the pinned id drains"
        );
        assert!(!step_handle.is_finished(), "step should still be in sleep");

        tokio::time::advance(Duration::from_secs(5)).await;
        let (result, ctx) = step_handle.await.unwrap();
        assert_eq!(result.unwrap(), StepResult::Success);
        assert_eq!(
            ctx.data.worker_urls,
            vec![url.to_string()],
            "the worker stays in the job"
        );
    }

    #[tokio::test(start_paused = true)]
    async fn a_second_removal_waits_for_a_worker_the_first_is_draining() {
        for (first_pinned, second_pinned) in [(false, true), (true, false)] {
            let worker = build_worker("http://w1:8080", 20, WorkerStatus::Ready);
            let host = make_host(&[Arc::clone(&worker)]);
            let context = |pinned: bool| {
                let mut ctx = make_context(Arc::clone(&host), vec![Arc::clone(&worker)]);
                let id = host.worker_registry.get_id_by_url(worker.url()).unwrap();
                ctx.data.config.expected_revisions = Some(HashMap::from([(
                    id.as_str().to_string(),
                    pinned.then(|| worker.revision()),
                )]));
                ctx
            };
            let (mut first, mut second) = (context(first_pinned), context(second_pinned));

            #[expect(
                clippy::disallowed_methods,
                reason = "test-only spawn awaited via the JoinHandle below"
            )]
            let first_step =
                tokio::spawn(async move { DrainWorkersStep.execute(&mut first).await });
            tokio::task::yield_now().await;
            assert_eq!(worker.status(), WorkerStatus::Draining);

            tokio::time::advance(Duration::from_secs(3)).await;
            #[expect(
                clippy::disallowed_methods,
                reason = "test-only spawn awaited via the JoinHandle below"
            )]
            let second_step =
                tokio::spawn(async move { DrainWorkersStep.execute(&mut second).await });
            tokio::task::yield_now().await;
            assert!(
                !second_step.is_finished(),
                "the second removal went on at once (first pinned: {first_pinned})"
            );

            // One second before the first removal's window ends, both wait.
            tokio::time::advance(Duration::from_secs(16)).await;
            tokio::task::yield_now().await;
            assert!(
                !first_step.is_finished() && !second_step.is_finished(),
                "a removal went on inside the drain window (first pinned: {first_pinned})"
            );

            assert_eq!(first_step.await.unwrap().unwrap(), StepResult::Success);
            assert_eq!(second_step.await.unwrap().unwrap(), StepResult::Success);
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_pending_or_unready_target_cannot_bypass_drain_via_patch_during_sibling_settle() {
        use crate::workflow::RemoveFromWorkerRegistryStep;

        let patch_disable_health = |url: &str, drain_secs: u64| -> Arc<dyn Worker> {
            Arc::new(
                BasicWorkerBuilder::new(url)
                    .worker_type(WorkerType::Regular)
                    .status(WorkerStatus::Ready)
                    .health_config(HealthCheckConfig {
                        disable_health_check: true,
                        drain_settle_secs: drain_secs,
                        ..Default::default()
                    })
                    .build(),
            )
        };

        for (label, initial_status) in [
            ("pending", WorkerStatus::Pending),
            ("notready", WorkerStatus::NotReady),
            ("failed", WorkerStatus::Failed),
        ] {
            let r0_url = format!("http://dp-{label}:8000@0");
            let r1_url = format!("http://dp-{label}:8000@1");
            let r0 = build_worker(&r0_url, 5, WorkerStatus::Ready);
            let r1 = build_worker(&r1_url, 5, initial_status);
            let host = make_host(&[Arc::clone(&r0), Arc::clone(&r1)]);
            let registry = Arc::clone(&host.worker_registry);
            let r0_id = registry.get_id_by_url(&r0_url).expect("r0 registered");
            let r1_id = registry.get_id_by_url(&r1_url).expect("r1 registered");
            let r0_gen = registry.registration_generation(&r0_id).expect("r0 gen");
            let r1_gen = registry.registration_generation(&r1_id).expect("r1 gen");
            let mut ctx = make_pinned_context(
                Arc::clone(&host),
                vec![Arc::clone(&r0), Arc::clone(&r1)],
                HashMap::from([
                    (WorkerRemovalRequest::generation_pin(&r0_id), Some(r0_gen)),
                    (WorkerRemovalRequest::generation_pin(&r1_id), Some(r1_gen)),
                ]),
            );

            #[expect(
                clippy::disallowed_methods,
                reason = "test-only spawn awaited via the JoinHandle below"
            )]
            let step_handle = tokio::spawn(async move {
                let res = DrainWorkersStep.execute(&mut ctx).await;
                (res, ctx)
            });

            tokio::task::yield_now().await;
            assert_eq!(
                registry.get(&r0_id).unwrap().status(),
                WorkerStatus::Draining
            );
            assert!(
                !step_handle.is_finished(),
                "{label}: sibling settle window is running"
            );

            assert!(registry.replace_claiming_local(&r1_id, patch_disable_health(&r1_url, 5), 0));
            let patched_r1 = registry.get(&r1_id).expect("r1 stands");
            assert_eq!(patched_r1.revision(), 1, "{label}: PATCH landed");
            assert_eq!(
                patched_r1.status(),
                WorkerStatus::Draining,
                "{label}: PATCH(disable_health_check=true) must not promote a generation-pinned rollback target to Ready"
            );

            tokio::time::advance(Duration::from_secs(5)).await;
            let (res, mut ctx) = step_handle.await.unwrap();
            assert_eq!(res.unwrap(), StepResult::Success);
            assert_eq!(
                RemoveFromWorkerRegistryStep
                    .execute(&mut ctx)
                    .await
                    .unwrap(),
                StepResult::Success
            );
            assert!(registry.get(&r0_id).is_none());
            assert!(registry.get(&r1_id).is_none());
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_generation_pinned_unready_target_cannot_promote_between_drain_and_removal() {
        use crate::workflow::RemoveFromWorkerRegistryStep;

        let patch_disable_health = |url: &str, drain_secs: u64| -> Arc<dyn Worker> {
            Arc::new(
                BasicWorkerBuilder::new(url)
                    .worker_type(WorkerType::Regular)
                    .status(WorkerStatus::Ready)
                    .health_config(HealthCheckConfig {
                        disable_health_check: true,
                        drain_settle_secs: drain_secs,
                        ..Default::default()
                    })
                    .build(),
            )
        };

        for (label, initial_status) in [
            ("pending", WorkerStatus::Pending),
            ("notready", WorkerStatus::NotReady),
            ("failed", WorkerStatus::Failed),
        ] {
            // 1. Standalone generation-pinned target: no sleep, yet PATCH between drain and
            // removal cannot promote it to Ready.
            let solo_url = format!("http://dp-solo-{label}:8000@0");
            let w = build_worker(&solo_url, 5, initial_status);
            let host = make_host(&[Arc::clone(&w)]);
            let registry = Arc::clone(&host.worker_registry);
            let id = registry.get_id_by_url(&solo_url).expect("registered");
            let g0 = registry.registration_generation(&id).expect("gen");
            let mut ctx = make_pinned_context(
                Arc::clone(&host),
                vec![Arc::clone(&w)],
                HashMap::from([(WorkerRemovalRequest::generation_pin(&id), Some(g0))]),
            );
            let start = tokio::time::Instant::now();
            assert_eq!(
                DrainWorkersStep.execute(&mut ctx).await.unwrap(),
                StepResult::Success
            );
            assert!(
                start.elapsed() < Duration::from_millis(1),
                "{label}: non-Ready target adds no settle sleep"
            );
            assert!(registry.replace_claiming_local(&id, patch_disable_health(&solo_url, 5), 0));
            let patched = registry.get(&id).expect("target stands before removal");
            assert_eq!(patched.revision(), 1, "{label}: PATCH landed");
            assert_eq!(
                patched.status(),
                WorkerStatus::Draining,
                "{label}: PATCH(disable_health_check=true) between drain and removal must not promote to Ready"
            );
            assert_eq!(
                RemoveFromWorkerRegistryStep
                    .execute(&mut ctx)
                    .await
                    .unwrap(),
                StepResult::Success
            );
            assert!(registry.get(&id).is_none());

            // 2. After a Ready sibling finishes settling, PATCH between DrainWorkersStep and
            // RemoveFromWorkerRegistryStep still cannot promote the non-Ready sibling.
            let r0_url = format!("http://dp-after-{label}:8000@0");
            let r1_url = format!("http://dp-after-{label}:8000@1");
            let r0 = build_worker(&r0_url, 5, WorkerStatus::Ready);
            let r1 = build_worker(&r1_url, 5, initial_status);
            let host = make_host(&[Arc::clone(&r0), Arc::clone(&r1)]);
            let registry = Arc::clone(&host.worker_registry);
            let r0_id = registry.get_id_by_url(&r0_url).expect("r0 registered");
            let r1_id = registry.get_id_by_url(&r1_url).expect("r1 registered");
            let r0_gen = registry.registration_generation(&r0_id).expect("r0 gen");
            let r1_gen = registry.registration_generation(&r1_id).expect("r1 gen");
            let mut ctx = make_pinned_context(
                Arc::clone(&host),
                vec![Arc::clone(&r0), Arc::clone(&r1)],
                HashMap::from([
                    (WorkerRemovalRequest::generation_pin(&r0_id), Some(r0_gen)),
                    (WorkerRemovalRequest::generation_pin(&r1_id), Some(r1_gen)),
                ]),
            );
            let start = tokio::time::Instant::now();
            assert_eq!(
                DrainWorkersStep.execute(&mut ctx).await.unwrap(),
                StepResult::Success
            );
            assert_eq!(start.elapsed(), Duration::from_secs(5));
            assert!(registry.replace_claiming_local(&r1_id, patch_disable_health(&r1_url, 5), 0));
            let patched_r1 = registry.get(&r1_id).expect("r1 stands before removal");
            assert_eq!(
                patched_r1.revision(),
                1,
                "{label}: post-settle PATCH landed"
            );
            assert_eq!(
                patched_r1.status(),
                WorkerStatus::Draining,
                "{label}: post-settle PATCH before removal must not promote to Ready"
            );
            assert_eq!(
                RemoveFromWorkerRegistryStep
                    .execute(&mut ctx)
                    .await
                    .unwrap(),
                StepResult::Success
            );
            assert!(registry.get(&r0_id).is_none());
            assert!(registry.get(&r1_id).is_none());
        }

        // 3. Ordinary removals without a generation pin keep non-Ready workers untouched.
        for (label, initial_status) in [
            ("pending", WorkerStatus::Pending),
            ("notready", WorkerStatus::NotReady),
            ("failed", WorkerStatus::Failed),
        ] {
            for pinned in [false, true] {
                let ord_url = format!("http://ord-{label}-{pinned}:8000");
                let ord = build_worker(&ord_url, 5, initial_status);
                let host = make_host(&[Arc::clone(&ord)]);
                let registry = Arc::clone(&host.worker_registry);
                let ord_id = registry.get_id_by_url(&ord_url).expect("registered");
                let mut ctx = if pinned {
                    make_pinned_context(
                        Arc::clone(&host),
                        vec![Arc::clone(&ord)],
                        HashMap::from([(ord_id.as_str().to_owned(), Some(0))]),
                    )
                } else {
                    make_context(Arc::clone(&host), vec![Arc::clone(&ord)])
                };
                let start = tokio::time::Instant::now();
                assert_eq!(
                    DrainWorkersStep.execute(&mut ctx).await.unwrap(),
                    StepResult::Success
                );
                assert!(start.elapsed() < Duration::from_millis(1));
                assert_eq!(
                    registry.get(&ord_id).unwrap().status(),
                    initial_status,
                    "{label} (pinned={pinned}): non-generation-pinned removal leaves non-Ready status untouched"
                );
            }
        }
    }

    use std::sync::atomic::{AtomicU64, Ordering};

    use crate::{
        connection::engine::EngineConnection,
        health::{circuit_breaker::CircuitState, resilience::ResolvedResilience},
        identity::{basic::ConnectionMode, error::WorkerResult, metadata::WorkerMetadata},
        registry::RemoteWorkerState,
        runtime::WorkerRuntime,
        workflow::RemoveFromWorkerRegistryStep,
    };

    struct NonAdoptingWorker {
        inner: Arc<dyn Worker>,
        allow_status_write: bool,
        expose_runtime: bool,
        expose_basic: bool,
        fixed_zero_revision: bool,
        own_revision: Option<AtomicU64>,
    }

    impl std::fmt::Debug for NonAdoptingWorker {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            std::fmt::Debug::fmt(&self.inner, f)
        }
    }

    #[async_trait]
    impl Worker for NonAdoptingWorker {
        fn as_any(&self) -> &dyn std::any::Any {
            if self.expose_basic {
                self.inner.as_any()
            } else {
                self
            }
        }
        fn url(&self) -> &str {
            self.inner.url()
        }
        fn api_key(&self) -> Option<&String> {
            self.inner.api_key()
        }
        fn worker_type(&self) -> &WorkerType {
            self.inner.worker_type()
        }
        fn connection_mode(&self) -> &ConnectionMode {
            self.inner.connection_mode()
        }
        fn status(&self) -> WorkerStatus {
            self.inner.status()
        }
        fn revision(&self) -> u64 {
            if self.fixed_zero_revision {
                0
            } else if let Some(rev) = &self.own_revision {
                rev.load(Ordering::Acquire)
            } else {
                self.inner.revision()
            }
        }
        fn raise_revision_to(&self, floor: u64) {
            if let Some(rev) = &self.own_revision {
                rev.fetch_max(floor, Ordering::AcqRel);
            }
        }
        fn set_status(&self, status: WorkerStatus) {
            if self.allow_status_write {
                self.inner.set_status(status);
            }
        }
        fn runtime_state(&self) -> Option<Arc<WorkerRuntime>> {
            self.expose_runtime
                .then(|| self.inner.runtime_state())
                .flatten()
        }
        fn inherit_shared_state_from(&self, _other: &dyn Worker) -> bool {
            false
        }
        fn load(&self) -> usize {
            self.inner.load()
        }
        fn increment_load(&self) {
            self.inner.increment_load();
        }
        fn decrement_load(&self) {
            self.inner.decrement_load();
        }
        fn routing_key_load(&self) -> usize {
            self.inner.routing_key_load()
        }
        fn routing_key_inflight(&self, routing_key: &str) -> usize {
            self.inner.routing_key_inflight(routing_key)
        }
        fn increment_routing_key_load(&self, routing_key: &str) {
            self.inner.increment_routing_key_load(routing_key);
        }
        fn decrement_routing_key_load(&self, routing_key: &str) {
            self.inner.decrement_routing_key_load(routing_key);
        }
        fn processed_requests(&self) -> usize {
            self.inner.processed_requests()
        }
        fn increment_processed(&self) {
            self.inner.increment_processed();
        }
        fn metadata(&self) -> &WorkerMetadata {
            self.inner.metadata()
        }
        fn circuit_breaker_state(&self) -> CircuitState {
            self.inner.circuit_breaker_state()
        }
        fn circuit_breaker_can_execute(&self) -> bool {
            self.inner.circuit_breaker_can_execute()
        }
        fn record_circuit_breaker_outcome(&self, success: bool) {
            self.inner.record_circuit_breaker_outcome(success);
        }
        fn resilience(&self) -> &ResolvedResilience {
            self.inner.resilience()
        }
        fn http_client(&self) -> Arc<reqwest::Client> {
            self.inner.http_client()
        }
        fn http_client_handle_if_initialized(&self) -> Option<Arc<reqwest::Client>> {
            self.inner.http_client_handle_if_initialized()
        }
        async fn check_health_async(&self) -> WorkerResult<()> {
            self.inner.check_health_async().await
        }
        async fn engine_connection(&self) -> WorkerResult<Option<Arc<dyn EngineConnection>>> {
            self.inner.engine_connection().await
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_non_adopting_carry_during_sibling_settle_cannot_make_a_drained_rank_ready() {
        let make_non_adopting = |url: &str, disable_hc: bool, allow_status_write: bool| {
            let inner: Arc<dyn Worker> = Arc::new(
                BasicWorkerBuilder::new(url)
                    .worker_type(WorkerType::Regular)
                    .status(WorkerStatus::Ready)
                    .health_config(HealthCheckConfig {
                        disable_health_check: disable_hc,
                        drain_settle_secs: 5,
                        ..Default::default()
                    })
                    .build(),
            );
            Arc::new(NonAdoptingWorker {
                inner,
                allow_status_write,
                expose_runtime: true,
                expose_basic: true,
                fixed_zero_revision: false,
                own_revision: None,
            }) as Arc<dyn Worker>
        };

        for (label, initial_status) in [
            ("notready", WorkerStatus::NotReady),
            ("pending", WorkerStatus::Pending),
            ("failed", WorkerStatus::Failed),
        ] {
            for (case, use_claim_local, allow_status_write) in [
                ("replace-mutable", false, true),
                ("replace-undrainable", false, false),
                ("claim-local-mutable", true, true),
                ("claim-local-undrainable", true, false),
            ] {
                let r0_url = format!("http://dp-na-{label}-{case}:8000@0");
                let r1_url = format!("http://dp-na-{label}-{case}:8000@1");
                let r0 = build_worker(&r0_url, 5, WorkerStatus::Ready);
                let r1 = build_worker(&r1_url, 5, initial_status);
                let host = make_host(&[Arc::clone(&r0), Arc::clone(&r1)]);
                let registry = Arc::clone(&host.worker_registry);
                let r0_id = registry.get_id_by_url(&r0_url).expect("r0 registered");
                let r1_id = registry.get_id_by_url(&r1_url).expect("r1 registered");
                let r0_gen = registry.registration_generation(&r0_id).expect("r0 gen");
                let r1_gen = registry.registration_generation(&r1_id).expect("r1 gen");
                let mut ctx = make_pinned_context(
                    Arc::clone(&host),
                    vec![Arc::clone(&r0), Arc::clone(&r1)],
                    HashMap::from([
                        (WorkerRemovalRequest::generation_pin(&r0_id), Some(r0_gen)),
                        (WorkerRemovalRequest::generation_pin(&r1_id), Some(r1_gen)),
                    ]),
                );

                #[expect(
                    clippy::disallowed_methods,
                    reason = "test-only spawn awaited via the JoinHandle below"
                )]
                let step_handle = tokio::spawn(async move {
                    let res = DrainWorkersStep.execute(&mut ctx).await;
                    (res, ctx)
                });

                tokio::task::yield_now().await;
                assert_eq!(
                    registry.get(&r0_id).unwrap().status(),
                    WorkerStatus::Draining
                );
                assert_eq!(
                    registry.get(&r1_id).unwrap().status(),
                    WorkerStatus::Draining
                );
                assert!(!step_handle.is_finished(), "{label}/{case}: settle running");

                let replacement = make_non_adopting(&r1_url, use_claim_local, allow_status_write);
                let replaced = if use_claim_local {
                    registry.replace_claiming_local(&r1_id, replacement, 0)
                } else {
                    registry.replace(&r1_id, replacement)
                };
                assert_eq!(
                    replaced, allow_status_write,
                    "{label}/{case}: carry must succeed only when Draining is preserved"
                );
                assert_eq!(
                    registry.get(&r1_id).expect("r1 stands").status(),
                    WorkerStatus::Draining,
                    "{label}/{case}: non-adopting carry must not make a drained rank Ready"
                );
                assert_eq!(registry.registration_generation(&r1_id), Some(r1_gen));

                tokio::time::advance(Duration::from_secs(5)).await;
                let (res, mut ctx) = step_handle.await.unwrap();
                assert_eq!(res.unwrap(), StepResult::Success);
                assert_eq!(
                    RemoveFromWorkerRegistryStep
                        .execute(&mut ctx)
                        .await
                        .unwrap(),
                    StepResult::Success
                );
                assert!(registry.get(&r0_id).is_none());
                assert!(registry.get(&r1_id).is_none());
            }
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_non_adopting_carry_cannot_backdate_drain_mark_for_a_stale_nonzero_revision_pin() {
        let make_non_adopting = |url: &str,
                                 status: WorkerStatus,
                                 expose_basic: bool,
                                 expose_runtime: bool,
                                 fixed_zero_revision: bool,
                                 own_revision: bool| {
            let inner: Arc<dyn Worker> = Arc::new(
                BasicWorkerBuilder::new(url)
                    .worker_type(WorkerType::Regular)
                    .status(status)
                    .health_config(HealthCheckConfig {
                        disable_health_check: true,
                        drain_settle_secs: 10,
                        ..Default::default()
                    })
                    .build(),
            );
            Arc::new(NonAdoptingWorker {
                inner,
                allow_status_write: true,
                expose_runtime,
                expose_basic,
                fixed_zero_revision,
                own_revision: own_revision.then(|| AtomicU64::new(0)),
            }) as Arc<dyn Worker>
        };

        for (
            case,
            use_claim_local,
            initial_status,
            expose_basic,
            expose_runtime,
            fixed_zero_revision,
            own_revision,
            expect_accepted,
        ) in [
            (
                "replace-ready",
                false,
                WorkerStatus::Ready,
                true,
                true,
                false,
                false,
                true,
            ),
            (
                "claim-local-ready",
                true,
                WorkerStatus::Ready,
                true,
                true,
                false,
                false,
                true,
            ),
            (
                "replace-predraining",
                false,
                WorkerStatus::Draining,
                true,
                true,
                false,
                false,
                true,
            ),
            (
                "replace-runtime-only",
                false,
                WorkerStatus::Ready,
                false,
                true,
                false,
                false,
                true,
            ),
            (
                "replace-runtimeless",
                false,
                WorkerStatus::Ready,
                false,
                false,
                false,
                true,
                false,
            ),
            (
                "claim-local-runtimeless",
                true,
                WorkerStatus::Ready,
                false,
                false,
                false,
                true,
                false,
            ),
            (
                "replace-fixed-zero-rev",
                false,
                WorkerStatus::Ready,
                true,
                true,
                true,
                false,
                false,
            ),
            (
                "claim-local-fixed-zero-rev",
                true,
                WorkerStatus::Ready,
                true,
                true,
                true,
                false,
                false,
            ),
        ] {
            let url = format!("http://backdate-{case}:8000");
            let w0 = build_worker(&url, 10, WorkerStatus::Ready);
            let host = make_host(&[Arc::clone(&w0)]);
            let registry = Arc::clone(&host.worker_registry);
            let id = registry.get_id_by_url(&url).expect("w0 registered");

            let w1 = build_worker(&url, 10, WorkerStatus::Ready);
            assert!(registry.replace(&id, Arc::clone(&w1)));
            assert_eq!(w1.revision(), 1);

            let mut stale_ctx = make_pinned_context(
                Arc::clone(&host),
                vec![Arc::clone(&w1)],
                HashMap::from([(id.as_str().to_string(), Some(1))]),
            );
            assert_eq!(
                registry.transition_status_if_revision(&id, 1, WorkerStatus::Draining),
                Some((WorkerStatus::Ready, WorkerStatus::Draining))
            );

            let w2 = build_worker(&url, 10, WorkerStatus::Ready);
            assert_eq!(
                registry.register_or_replace_clearing_drain(Arc::clone(&w2)),
                id
            );
            assert_eq!(
                registry.transition_status(&id, WorkerStatus::Ready),
                Some((WorkerStatus::Pending, WorkerStatus::Ready))
            );
            assert_eq!(w2.revision(), 2);

            let mut newer_ctx = make_pinned_context(
                Arc::clone(&host),
                vec![Arc::clone(&w2)],
                HashMap::from([(id.as_str().to_string(), Some(2))]),
            );
            #[expect(
                clippy::disallowed_methods,
                reason = "test-only spawn awaited via the JoinHandle below"
            )]
            let newer_drain = tokio::spawn(async move {
                let res = DrainWorkersStep.execute(&mut newer_ctx).await;
                (res, newer_ctx)
            });

            tokio::task::yield_now().await;
            assert_eq!(registry.get(&id).unwrap().status(), WorkerStatus::Draining);
            assert!(!newer_drain.is_finished(), "{case}: rev-2 settle running");

            let replacement = make_non_adopting(
                &url,
                initial_status,
                expose_basic,
                expose_runtime,
                fixed_zero_revision,
                own_revision,
            );
            let replaced = if use_claim_local {
                registry.replace_claiming_local(&id, replacement, 2)
            } else {
                registry.replace(&id, replacement)
            };
            assert_eq!(
                replaced, expect_accepted,
                "{case}: carry acceptance must match drain-mark and revision preservation"
            );
            assert_eq!(
                registry.get(&id).expect("worker stands").status(),
                WorkerStatus::Draining
            );

            assert_eq!(
                RemoveFromWorkerRegistryStep
                    .execute(&mut stale_ctx)
                    .await
                    .unwrap(),
                StepResult::Success
            );
            assert!(
                registry.get(&id).is_some(),
                "{case}: stale rev-1 removal must not delete worker drained at rev 2 before rev-2 settle ends"
            );
            assert!(
                stale_ctx.data.removed_workers.is_empty(),
                "{case}: stale rev-1 removal must remove nothing"
            );
            assert_eq!(
                registry.get(&id).expect("worker stands").revision(),
                if expect_accepted { 3 } else { 2 },
                "{case}: revision must stay monotonic"
            );

            tokio::time::advance(Duration::from_secs(10)).await;
            let (res, mut newer_ctx) = newer_drain.await.unwrap();
            assert_eq!(res.unwrap(), StepResult::Success);
            assert_eq!(
                RemoveFromWorkerRegistryStep
                    .execute(&mut newer_ctx)
                    .await
                    .unwrap(),
                StepResult::Success
            );
            assert!(
                registry.get(&id).is_none(),
                "{case}: rev-2 removal must remove the worker once its settle ends"
            );
            assert_eq!(newer_ctx.data.removed_workers.len(), 1);
        }

        // Non-adopting carry over a Ready rev-2 worker must also keep revision monotonic so a
        // later drain cannot record drained_at = 0 and match a stale rev-1 removal.
        let url = "http://backdate-ready-before-drain:8000";
        let w0 = build_worker(url, 10, WorkerStatus::Ready);
        let host = make_host(&[Arc::clone(&w0)]);
        let registry = Arc::clone(&host.worker_registry);
        let id = registry.get_id_by_url(url).expect("w0 registered");

        let w1 = build_worker(url, 10, WorkerStatus::Ready);
        assert!(registry.replace(&id, Arc::clone(&w1)));
        assert_eq!(w1.revision(), 1);
        let mut stale_ctx = make_pinned_context(
            Arc::clone(&host),
            vec![Arc::clone(&w1)],
            HashMap::from([(id.as_str().to_string(), Some(1))]),
        );

        let w2 = build_worker(url, 10, WorkerStatus::Ready);
        assert!(registry.replace(&id, Arc::clone(&w2)));
        assert_eq!(w2.revision(), 2);

        let carry = make_non_adopting(url, WorkerStatus::Ready, true, true, false, false);
        assert!(registry.replace(&id, Arc::clone(&carry)));
        assert_eq!(registry.get(&id).unwrap().revision(), 3);

        let mut newer_ctx = make_pinned_context(
            Arc::clone(&host),
            vec![Arc::clone(&carry)],
            HashMap::from([(id.as_str().to_string(), Some(3))]),
        );
        #[expect(
            clippy::disallowed_methods,
            reason = "test-only spawn awaited via the JoinHandle below"
        )]
        let newer_drain = tokio::spawn(async move {
            let res = DrainWorkersStep.execute(&mut newer_ctx).await;
            (res, newer_ctx)
        });
        tokio::task::yield_now().await;
        assert_eq!(registry.get(&id).unwrap().status(), WorkerStatus::Draining);
        assert!(!newer_drain.is_finished());

        assert_eq!(
            RemoveFromWorkerRegistryStep
                .execute(&mut stale_ctx)
                .await
                .unwrap(),
            StepResult::Success
        );
        assert!(
            registry.get(&id).is_some(),
            "stale rev-1 removal must not delete non-adopting carry drained at rev 3"
        );
        assert!(stale_ctx.data.removed_workers.is_empty());

        tokio::time::advance(Duration::from_secs(10)).await;
        let (res, mut newer_ctx) = newer_drain.await.unwrap();
        assert_eq!(res.unwrap(), StepResult::Success);
        assert_eq!(
            RemoveFromWorkerRegistryStep
                .execute(&mut newer_ctx)
                .await
                .unwrap(),
            StepResult::Success
        );
        assert!(registry.get(&id).is_none());
    }

    #[tokio::test]
    async fn a_non_adopting_registration_after_mesh_claim_never_reuses_predecessor_public_revision()
    {
        let make_non_adopting =
            |url: &str, expose_basic: bool, own_rev: Option<u64>| -> Arc<dyn Worker> {
                Arc::new(NonAdoptingWorker {
                    inner: build_worker(url, 0, WorkerStatus::Ready),
                    allow_status_write: true,
                    expose_runtime: true,
                    expose_basic,
                    fixed_zero_revision: false,
                    own_revision: own_rev.map(AtomicU64::new),
                })
            };

        let url = "http://mesh-claim-floor:8000";
        let host = make_host(&[]);
        let registry = Arc::clone(&host.worker_registry);
        registry.on_remote_worker_state(&RemoteWorkerState {
            worker_id: "mesh-w1".to_string(),
            model_id: "llama".to_string(),
            url: url.to_string(),
            health: true,
            version: 1,
            spec: vec![],
        });
        let id = registry.get_id_by_url(url).expect("mesh worker imported");
        assert!(registry.replace_claiming_local(&id, make_non_adopting(url, false, Some(0)), 0));
        let claimed = registry.get(&id).expect("claimed worker stands");
        assert_eq!(claimed.revision(), 2);

        let mut stale_ctx = make_pinned_context(
            Arc::clone(&host),
            vec![Arc::clone(&claimed)],
            HashMap::from([(id.as_str().to_string(), Some(2))]),
        );
        assert_eq!(
            registry.register_or_replace_clearing_drain(make_non_adopting(url, false, None)),
            id
        );
        assert_eq!(
            registry.get(&id).expect("registration stands").revision(),
            3,
            "non-adopting registration must advance past predecessor public revision 2"
        );
        assert_eq!(
            RemoveFromWorkerRegistryStep
                .execute(&mut stale_ctx)
                .await
                .unwrap(),
            StepResult::Success
        );
        assert!(
            registry.get(&id).is_some(),
            "stale rev-2 removal must not delete newer non-adopting registration"
        );
        assert!(stale_ctx.data.removed_workers.is_empty());

        for (case, expose_basic, adopting_next) in [
            ("diverged-to-non-adopting", false, false),
            ("diverged-to-adopting-basic", true, true),
        ] {
            let div_url = format!("http://diverged-floor-{case}:8000");
            let pred = make_non_adopting(&div_url, expose_basic, Some(5));
            let div_host = make_host(&[Arc::clone(&pred)]);
            let div_reg = Arc::clone(&div_host.worker_registry);
            let div_id = div_reg.get_id_by_url(&div_url).expect("pred registered");
            assert_eq!(div_reg.get(&div_id).unwrap().revision(), 5);

            let mut div_stale = make_pinned_context(
                Arc::clone(&div_host),
                vec![Arc::clone(&pred)],
                HashMap::from([(div_id.as_str().to_string(), Some(5))]),
            );
            let replacement = if adopting_next {
                build_worker(&div_url, 0, WorkerStatus::Ready)
            } else {
                make_non_adopting(&div_url, false, None)
            };
            assert_eq!(
                div_reg.register_or_replace_clearing_drain(replacement),
                div_id
            );
            assert_eq!(
                div_reg.get(&div_id).expect("replacement stands").revision(),
                6,
                "{case}: registration must advance past predecessor public revision 5"
            );
            assert_eq!(
                RemoveFromWorkerRegistryStep
                    .execute(&mut div_stale)
                    .await
                    .unwrap(),
                StepResult::Success
            );
            assert!(
                div_reg.get(&div_id).is_some(),
                "{case}: stale rev-5 removal must not delete newer registration"
            );
        }
    }

    #[tokio::test(start_paused = true)]
    async fn draining_runtimeless_carries_cannot_lose_original_drain_mark_and_strand_worker() {
        let url = "http://runtimeless-drain-strand:8000";
        let make_runtimeless = || -> Arc<dyn Worker> {
            Arc::new(NonAdoptingWorker {
                inner: build_worker(url, 10, WorkerStatus::Ready),
                allow_status_write: true,
                expose_runtime: false,
                expose_basic: false,
                fixed_zero_revision: false,
                own_revision: Some(AtomicU64::new(0)),
            })
        };

        let w0 = make_runtimeless();
        let host = make_host(&[Arc::clone(&w0)]);
        let registry = Arc::clone(&host.worker_registry);
        let id = registry.get_id_by_url(url).expect("w0 registered");

        let mut pin0_ctx = make_pinned_context(
            Arc::clone(&host),
            vec![Arc::clone(&w0)],
            HashMap::from([(id.as_str().to_string(), Some(0))]),
        );
        #[expect(
            clippy::disallowed_methods,
            reason = "test-only spawn awaited via the JoinHandle below"
        )]
        let drain_handle = tokio::spawn(async move {
            let res = DrainWorkersStep.execute(&mut pin0_ctx).await;
            (res, pin0_ctx)
        });

        tokio::task::yield_now().await;
        assert_eq!(registry.get(&id).unwrap().status(), WorkerStatus::Draining);
        assert!(!drain_handle.is_finished());

        let first_carry = registry.replace(&id, make_runtimeless());
        let claim_carry = registry.replace_claiming_local(&id, make_runtimeless(), 0);
        let second_carry = registry.replace(&id, build_worker(url, 10, WorkerStatus::Ready));

        tokio::time::advance(Duration::from_secs(10)).await;
        let (res, mut pin0_ctx) = drain_handle.await.unwrap();
        assert_eq!(res.unwrap(), StepResult::Success);
        assert_eq!(
            RemoveFromWorkerRegistryStep
                .execute(&mut pin0_ctx)
                .await
                .unwrap(),
            StepResult::Success
        );
        assert!(
            registry.get(&id).is_none(),
            "pin-0 removal must not strand a draining runtimeless worker after carries"
        );
        assert_eq!(pin0_ctx.data.removed_workers.len(), 1);
        assert!(
            !first_carry,
            "draining runtimeless carry cannot retain original drain mark and must be rejected"
        );
        assert!(
            !claim_carry,
            "draining runtimeless replace_claiming_local must be rejected"
        );
        assert!(
            !second_carry,
            "runtimeless-to-runtime carry must be rejected without verifiable runtime parity"
        );
    }

    #[tokio::test]
    async fn a_rejected_carry_sharing_a_hidden_predecessor_runtime_cannot_mutate_live_revision() {
        let url = "http://hidden-rt-alias:8000";
        let shared = build_worker(url, 0, WorkerStatus::Ready);
        let old_worker: Arc<dyn Worker> = Arc::new(NonAdoptingWorker {
            inner: Arc::clone(&shared),
            allow_status_write: true,
            expose_runtime: false,
            expose_basic: false,
            fixed_zero_revision: false,
            own_revision: None,
        });
        let host = make_host(&[Arc::clone(&old_worker)]);
        let registry = Arc::clone(&host.worker_registry);
        let id = registry.get_id_by_url(url).expect("old registered");
        assert_eq!(registry.get(&id).unwrap().revision(), 0);

        let bad_candidate = || -> Arc<dyn Worker> {
            Arc::new(NonAdoptingWorker {
                inner: Arc::clone(&shared),
                allow_status_write: true,
                expose_runtime: true,
                expose_basic: false,
                fixed_zero_revision: true,
                own_revision: None,
            })
        };
        assert!(!registry.replace(&id, bad_candidate()));
        assert_eq!(
            registry.get(&id).unwrap().revision(),
            0,
            "rejected replace must not mutate live worker revision"
        );
        assert_eq!(
            shared.revision(),
            0,
            "rejected replace must not mutate shared inner runtime revision"
        );
        assert!(!registry.replace_claiming_local(&id, bad_candidate(), 0));
        assert_eq!(
            registry.get(&id).unwrap().revision(),
            0,
            "rejected replace_claiming_local must not mutate live worker revision"
        );

        let mut pin0_ctx = make_pinned_context(
            Arc::clone(&host),
            vec![Arc::clone(&old_worker)],
            HashMap::from([(id.as_str().to_string(), Some(0))]),
        );
        assert_eq!(
            RemoveFromWorkerRegistryStep
                .execute(&mut pin0_ctx)
                .await
                .unwrap(),
            StepResult::Success
        );
        assert!(
            registry.get(&id).is_none(),
            "rev-0 pin must still match and remove the unmutated live worker"
        );

        for expose_basic in [false, true] {
            let alias_url = format!("http://same-rt-alias-{expose_basic}:8000");
            let base = build_worker(&alias_url, 0, WorkerStatus::Ready);
            let alias_host = make_host(&[Arc::clone(&base)]);
            let alias_reg = Arc::clone(&alias_host.worker_registry);
            let alias_id = alias_reg
                .get_id_by_url(&alias_url)
                .expect("base registered");
            let fixed_zero_alias: Arc<dyn Worker> = Arc::new(NonAdoptingWorker {
                inner: Arc::clone(&base),
                allow_status_write: true,
                expose_runtime: true,
                expose_basic,
                fixed_zero_revision: true,
                own_revision: None,
            });
            assert!(
                !alias_reg.replace(&alias_id, fixed_zero_alias),
                "expose_basic={expose_basic}: fixed-zero wrapper sharing live runtime must be rejected"
            );
            assert_eq!(alias_reg.get(&alias_id).unwrap().revision(), 0);
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_stale_generation_pin_never_deletes_a_mesh_reimport_reusing_the_worker_id() {
        let r0_url = "http://mesh-reuse-gen:8000@0";
        let r1_url = "http://mesh-reuse-gen:8000@1";
        let r0 = build_worker(r0_url, 10, WorkerStatus::Ready);
        let r1 = build_worker(r1_url, 10, WorkerStatus::Pending);
        let host = make_host(&[Arc::clone(&r0), Arc::clone(&r1)]);
        let registry = Arc::clone(&host.worker_registry);
        let r0_id = registry.get_id_by_url(r0_url).expect("r0 registered");
        let r1_id = registry.get_id_by_url(r1_url).expect("r1 registered");
        let r0_gen = registry.registration_generation(&r0_id).expect("r0 gen");
        let r1_gen = registry.registration_generation(&r1_id).expect("r1 gen");

        let mut ctx = make_pinned_context(
            Arc::clone(&host),
            vec![Arc::clone(&r0), Arc::clone(&r1)],
            HashMap::from([
                (WorkerRemovalRequest::generation_pin(&r0_id), Some(r0_gen)),
                (WorkerRemovalRequest::generation_pin(&r1_id), Some(r1_gen)),
            ]),
        );

        #[expect(
            clippy::disallowed_methods,
            reason = "test-only spawn awaited via the JoinHandle below"
        )]
        let drain_handle = tokio::spawn(async move {
            let res = DrainWorkersStep.execute(&mut ctx).await;
            (res, ctx)
        });

        tokio::task::yield_now().await;
        assert_eq!(
            registry.get(&r0_id).unwrap().status(),
            WorkerStatus::Draining
        );
        assert_eq!(
            registry.get(&r1_id).unwrap().status(),
            WorkerStatus::Draining
        );
        assert!(!drain_handle.is_finished());

        assert!(registry.remove(&r1_id).is_some());
        registry.on_remote_worker_state(&RemoteWorkerState {
            worker_id: r1_id.as_str().to_string(),
            model_id: "llama".to_string(),
            url: r1_url.to_string(),
            health: true,
            version: 2,
            spec: vec![],
        });
        assert_eq!(registry.get_id_by_url(r1_url), Some(r1_id.clone()));
        assert_eq!(registry.get(&r1_id).unwrap().status(), WorkerStatus::Ready);

        tokio::time::advance(Duration::from_secs(10)).await;
        let (res, mut ctx) = drain_handle.await.unwrap();
        assert_eq!(res.unwrap(), StepResult::Success);
        assert_eq!(
            RemoveFromWorkerRegistryStep
                .execute(&mut ctx)
                .await
                .unwrap(),
            StepResult::Success
        );
        assert!(registry.get(&r0_id).is_none(), "r0 leaves");
        assert!(
            registry.get(&r1_id).is_some(),
            "stale generation pin must not delete a mesh reimport reusing the worker id"
        );
        assert_ne!(
            registry.registration_generation(&r1_id),
            Some(r1_gen),
            "reused worker id must receive a distinct registration generation"
        );
    }

    #[test]
    fn a_transparent_basic_worker_wrapper_sharing_runtime_is_rejected_on_carry() {
        use crate::identity::basic::BasicWorker;

        #[repr(transparent)]
        #[derive(Debug)]
        struct TransparentBasicWrapper(BasicWorker);

        #[async_trait]
        impl Worker for TransparentBasicWrapper {
            fn as_any(&self) -> &dyn std::any::Any {
                self.0.as_any()
            }
            fn url(&self) -> &str {
                self.0.url()
            }
            fn api_key(&self) -> Option<&String> {
                self.0.api_key()
            }
            fn worker_type(&self) -> &WorkerType {
                self.0.worker_type()
            }
            fn connection_mode(&self) -> &ConnectionMode {
                self.0.connection_mode()
            }
            fn status(&self) -> WorkerStatus {
                self.0.status()
            }
            fn set_status(&self, status: WorkerStatus) {
                self.0.set_status(status);
            }
            fn runtime_state(&self) -> Option<Arc<WorkerRuntime>> {
                self.0.runtime_state()
            }
            fn load(&self) -> usize {
                self.0.load()
            }
            fn increment_load(&self) {
                self.0.increment_load();
            }
            fn decrement_load(&self) {
                self.0.decrement_load();
            }
            fn routing_key_load(&self) -> usize {
                self.0.routing_key_load()
            }
            fn routing_key_inflight(&self, routing_key: &str) -> usize {
                self.0.routing_key_inflight(routing_key)
            }
            fn increment_routing_key_load(&self, routing_key: &str) {
                self.0.increment_routing_key_load(routing_key);
            }
            fn decrement_routing_key_load(&self, routing_key: &str) {
                self.0.decrement_routing_key_load(routing_key);
            }
            fn processed_requests(&self) -> usize {
                self.0.processed_requests()
            }
            fn increment_processed(&self) {
                self.0.increment_processed();
            }
            fn metadata(&self) -> &WorkerMetadata {
                self.0.metadata()
            }
            fn circuit_breaker_state(&self) -> CircuitState {
                self.0.circuit_breaker_state()
            }
            fn circuit_breaker_can_execute(&self) -> bool {
                self.0.circuit_breaker_can_execute()
            }
            fn record_circuit_breaker_outcome(&self, success: bool) {
                self.0.record_circuit_breaker_outcome(success);
            }
            fn resilience(&self) -> &ResolvedResilience {
                self.0.resilience()
            }
            fn http_client(&self) -> Arc<reqwest::Client> {
                self.0.http_client()
            }
            fn http_client_handle_if_initialized(&self) -> Option<Arc<reqwest::Client>> {
                self.0.http_client_handle_if_initialized()
            }
            async fn check_health_async(&self) -> WorkerResult<()> {
                self.0.check_health_async().await
            }
            async fn engine_connection(&self) -> WorkerResult<Option<Arc<dyn EngineConnection>>> {
                self.0.engine_connection().await
            }
        }

        let url = "http://transparent-wrapper-alias:8000";
        let base = BasicWorkerBuilder::new(url)
            .worker_type(WorkerType::Regular)
            .status(WorkerStatus::Ready)
            .build();
        let shared_wrapper: Arc<dyn Worker> = Arc::new(TransparentBasicWrapper(base.clone()));
        let registry = WorkerRegistry::new();
        let id = registry.register(Arc::new(base)).expect("registered");

        assert!(
            !registry.replace(&id, Arc::clone(&shared_wrapper)),
            "repr(transparent) wrapper forwarding as_any must be rejected on replace"
        );
        assert!(
            !registry.replace_claiming_local(&id, shared_wrapper, 0),
            "repr(transparent) wrapper forwarding as_any must be rejected on replace_claiming_local"
        );
        assert_eq!(registry.get(&id).unwrap().revision(), 0);
    }

    #[tokio::test(start_paused = true)]
    async fn a_draining_carry_with_drain_mark_above_public_revision_is_rejected_without_stranding()
    {
        let url = "http://diverged-drain-mark:8000";
        let w0 = build_worker(url, 10, WorkerStatus::Ready);
        let host = make_host(&[Arc::clone(&w0)]);
        let registry = Arc::clone(&host.worker_registry);
        let id = registry.get_id_by_url(url).expect("w0 registered");

        let fixed_zero: Arc<dyn Worker> = Arc::new(NonAdoptingWorker {
            inner: build_worker(url, 10, WorkerStatus::Ready),
            allow_status_write: true,
            expose_runtime: true,
            expose_basic: false,
            fixed_zero_revision: true,
            own_revision: None,
        });
        assert_eq!(
            registry.register_or_replace_clearing_drain(Arc::clone(&fixed_zero)),
            id
        );
        let current = registry.get(&id).expect("fixed-zero registered");
        assert_eq!(current.revision(), 0);
        assert_eq!(current.runtime_state().unwrap().revision(), 1);

        let mut pin0_ctx = make_pinned_context(
            Arc::clone(&host),
            vec![Arc::clone(&current)],
            HashMap::from([(id.as_str().to_string(), Some(0))]),
        );
        #[expect(
            clippy::disallowed_methods,
            reason = "test-only spawn awaited via the JoinHandle below"
        )]
        let drain_handle = tokio::spawn(async move {
            let res = DrainWorkersStep.execute(&mut pin0_ctx).await;
            (res, pin0_ctx)
        });

        tokio::task::yield_now().await;
        assert_eq!(registry.get(&id).unwrap().status(), WorkerStatus::Draining);
        assert_eq!(
            registry
                .get(&id)
                .unwrap()
                .runtime_state()
                .unwrap()
                .drained_at(),
            1
        );
        assert!(!drain_handle.is_finished());

        let carried = registry.replace(&id, build_worker(url, 10, WorkerStatus::Ready));
        let claimed =
            registry.replace_claiming_local(&id, build_worker(url, 10, WorkerStatus::Ready), 0);

        tokio::time::advance(Duration::from_secs(10)).await;
        let (res, mut pin0_ctx) = drain_handle.await.unwrap();
        assert_eq!(res.unwrap(), StepResult::Success);
        assert_eq!(
            RemoveFromWorkerRegistryStep
                .execute(&mut pin0_ctx)
                .await
                .unwrap(),
            StepResult::Success
        );
        assert!(
            registry.get(&id).is_none(),
            "pin-0 removal must not strand worker when runtime drain mark exceeded public revision"
        );
        assert!(
            !carried,
            "carry must reject draining predecessor whose drain mark exceeds public revision"
        );
        assert!(
            !claimed,
            "replace_claiming_local must reject draining predecessor whose drain mark exceeds public revision"
        );
    }

    #[tokio::test(start_paused = true)]
    async fn a_stale_revision_pin_cannot_remove_a_draining_runtimeless_worker_at_a_newer_revision()
    {
        use crate::identity::basic::worker_runtime;

        let url = "http://runtimeless-stale-pin:8000";
        let make_runtimeless = || -> Arc<dyn Worker> {
            Arc::new(NonAdoptingWorker {
                inner: build_worker(url, 10, WorkerStatus::Ready),
                allow_status_write: true,
                expose_runtime: false,
                expose_basic: false,
                fixed_zero_revision: false,
                own_revision: Some(AtomicU64::new(0)),
            })
        };

        let w0 = make_runtimeless();
        assert!(worker_runtime(w0.as_ref()).is_none());
        let host = make_host(&[Arc::clone(&w0)]);
        let registry = Arc::clone(&host.worker_registry);
        let id = registry.get_id_by_url(url).expect("w0 registered");

        let mut stale_ctx = make_pinned_context(
            Arc::clone(&host),
            vec![Arc::clone(&w0)],
            HashMap::from([(id.as_str().to_string(), Some(0))]),
        );

        let w1 = make_runtimeless();
        assert!(worker_runtime(w1.as_ref()).is_none());
        assert_eq!(
            registry.register_or_replace_clearing_drain(Arc::clone(&w1)),
            id
        );
        let live = registry.get(&id).expect("w1 stands");
        assert_eq!(live.revision(), 1);

        let mut newer_ctx = make_pinned_context(
            Arc::clone(&host),
            vec![Arc::clone(&live)],
            HashMap::from([(id.as_str().to_string(), Some(1))]),
        );
        #[expect(
            clippy::disallowed_methods,
            reason = "test-only spawn awaited via the JoinHandle below"
        )]
        let newer_drain = tokio::spawn(async move {
            let res = DrainWorkersStep.execute(&mut newer_ctx).await;
            (res, newer_ctx)
        });

        tokio::task::yield_now().await;
        assert_eq!(registry.get(&id).unwrap().status(), WorkerStatus::Draining);
        assert!(!newer_drain.is_finished());

        assert_eq!(
            RemoveFromWorkerRegistryStep
                .execute(&mut stale_ctx)
                .await
                .unwrap(),
            StepResult::Success
        );
        assert!(
            registry.get(&id).is_some(),
            "stale rev-0 pin must not remove a newer rev-1 runtimeless worker mid-settle"
        );
        assert!(stale_ctx.data.removed_workers.is_empty());

        tokio::time::advance(Duration::from_secs(10)).await;
        let (res, mut newer_ctx) = newer_drain.await.unwrap();
        assert_eq!(res.unwrap(), StepResult::Success);
        assert_eq!(
            RemoveFromWorkerRegistryStep
                .execute(&mut newer_ctx)
                .await
                .unwrap(),
            StepResult::Success
        );
        assert!(registry.get(&id).is_none());
        assert_eq!(newer_ctx.data.removed_workers.len(), 1);
    }

    #[tokio::test(start_paused = true)]
    async fn a_revision_pinned_drain_removes_a_runtimeless_worker_after_in_place_revision_bump() {
        use crate::identity::basic::worker_runtime;

        let make_runtimeless = |url: &str, settle_secs: u64, rev: u64| -> Arc<dyn Worker> {
            let worker: Arc<dyn Worker> = Arc::new(NonAdoptingWorker {
                inner: build_worker(url, settle_secs, WorkerStatus::Ready),
                allow_status_write: true,
                expose_runtime: false,
                expose_basic: false,
                fixed_zero_revision: false,
                own_revision: Some(AtomicU64::new(rev)),
            });
            assert!(worker_runtime(worker.as_ref()).is_none());
            worker
        };

        // 1. In-place mesh revision bump during settle removes under rev-1 pin, rejects stale rev-0.
        let url = "http://runtimeless-bump-settle:8000";
        let w0 = make_runtimeless(url, 10, 0);
        let host = make_host(&[Arc::clone(&w0)]);
        let registry = Arc::clone(&host.worker_registry);
        let id = registry.get_id_by_url(url).expect("w0 registered");
        let mut stale_ctx = make_pinned_context(
            Arc::clone(&host),
            vec![Arc::clone(&w0)],
            HashMap::from([(id.as_str().to_string(), Some(0))]),
        );

        let w1 = make_runtimeless(url, 10, 0);
        assert_eq!(
            registry.register_or_replace_clearing_drain(Arc::clone(&w1)),
            id
        );
        let live = registry.get(&id).expect("w1 stands");
        assert_eq!(live.revision(), 1);

        let mut newer_ctx = make_pinned_context(
            Arc::clone(&host),
            vec![Arc::clone(&live)],
            HashMap::from([(id.as_str().to_string(), Some(1))]),
        );
        #[expect(
            clippy::disallowed_methods,
            reason = "test-only spawn awaited via the JoinHandle below"
        )]
        let newer_drain = tokio::spawn(async move {
            let res = DrainWorkersStep.execute(&mut newer_ctx).await;
            (res, newer_ctx)
        });

        tokio::task::yield_now().await;
        assert_eq!(registry.get(&id).unwrap().status(), WorkerStatus::Draining);
        assert!(!newer_drain.is_finished());

        live.raise_revision_to(2);
        assert_eq!(live.revision(), 2);

        assert_eq!(
            RemoveFromWorkerRegistryStep
                .execute(&mut stale_ctx)
                .await
                .unwrap(),
            StepResult::Success
        );
        assert!(
            registry.get(&id).is_some(),
            "stale rev-0 pin must not remove rev-1 runtimeless worker after in-place bump"
        );
        assert!(stale_ctx.data.removed_workers.is_empty());

        tokio::time::advance(Duration::from_secs(10)).await;
        let (res, mut newer_ctx) = newer_drain.await.unwrap();
        assert_eq!(res.unwrap(), StepResult::Success);
        assert_eq!(
            RemoveFromWorkerRegistryStep
                .execute(&mut newer_ctx)
                .await
                .unwrap(),
            StepResult::Success
        );
        assert!(
            registry.get(&id).is_none(),
            "rev-1 removal must not strand runtimeless worker after in-place revision bump"
        );
        assert_eq!(newer_ctx.data.removed_workers.len(), 1);

        // 2. In-place bump between DrainWorkersStep and RemoveFromWorkerRegistryStep.
        let between_url = "http://runtimeless-bump-between:8000";
        let between_w = make_runtimeless(between_url, 0, 0);
        let between_host = make_host(&[Arc::clone(&between_w)]);
        let between_reg = Arc::clone(&between_host.worker_registry);
        let between_id = between_reg
            .get_id_by_url(between_url)
            .expect("between worker registered");
        let mut between_ctx = make_pinned_context(
            Arc::clone(&between_host),
            vec![Arc::clone(&between_w)],
            HashMap::from([(between_id.as_str().to_string(), Some(0))]),
        );
        assert_eq!(
            DrainWorkersStep.execute(&mut between_ctx).await.unwrap(),
            StepResult::Success
        );
        between_w.raise_revision_to(3);
        assert_eq!(
            RemoveFromWorkerRegistryStep
                .execute(&mut between_ctx)
                .await
                .unwrap(),
            StepResult::Success
        );
        assert!(
            between_reg.get(&between_id).is_none(),
            "in-place bump after drain must not strand runtimeless worker"
        );

        // 3. Same-generation recovery + carry + re-drain at rev 1 rejects stale rev-0 pin.
        let rec_url = "http://runtimeless-same-gen-redrain:8000";
        let rec_w0 = make_runtimeless(rec_url, 5, 0);
        let rec_host = make_host(&[Arc::clone(&rec_w0)]);
        let rec_reg = Arc::clone(&rec_host.worker_registry);
        let rec_id = rec_reg.get_id_by_url(rec_url).expect("rec_w0 registered");
        let rec_gen = rec_reg.registration_generation(&rec_id).expect("rec gen");

        let mut rec_stale = make_pinned_context(
            Arc::clone(&rec_host),
            vec![Arc::clone(&rec_w0)],
            HashMap::from([(rec_id.as_str().to_string(), Some(0))]),
        );
        #[expect(
            clippy::disallowed_methods,
            reason = "test-only spawn awaited via the JoinHandle below"
        )]
        let rec_stale_drain = tokio::spawn(async move {
            let res = DrainWorkersStep.execute(&mut rec_stale).await;
            (res, rec_stale)
        });
        tokio::task::yield_now().await;
        assert_eq!(
            rec_reg.get(&rec_id).unwrap().status(),
            WorkerStatus::Draining
        );

        assert_eq!(
            rec_reg.transition_status(&rec_id, WorkerStatus::Ready),
            Some((WorkerStatus::Draining, WorkerStatus::Ready))
        );
        let rec_w1 = make_runtimeless(rec_url, 15, 0);
        assert!(rec_reg.replace(&rec_id, Arc::clone(&rec_w1)));
        assert_eq!(rec_reg.registration_generation(&rec_id), Some(rec_gen));
        assert_eq!(rec_w1.revision(), 1);

        let mut rec_newer = make_pinned_context(
            Arc::clone(&rec_host),
            vec![Arc::clone(&rec_w1)],
            HashMap::from([(rec_id.as_str().to_string(), Some(1))]),
        );
        #[expect(
            clippy::disallowed_methods,
            reason = "test-only spawn awaited via the JoinHandle below"
        )]
        let rec_newer_drain = tokio::spawn(async move {
            let res = DrainWorkersStep.execute(&mut rec_newer).await;
            (res, rec_newer)
        });
        tokio::task::yield_now().await;
        assert_eq!(
            rec_reg.get(&rec_id).unwrap().status(),
            WorkerStatus::Draining
        );
        rec_w1.raise_revision_to(2);

        tokio::time::advance(Duration::from_secs(5)).await;
        let (res, mut rec_stale) = rec_stale_drain.await.unwrap();
        assert_eq!(res.unwrap(), StepResult::Success);
        assert!(!rec_newer_drain.is_finished());
        assert_eq!(
            RemoveFromWorkerRegistryStep
                .execute(&mut rec_stale)
                .await
                .unwrap(),
            StepResult::Success
        );
        assert!(
            rec_reg.get(&rec_id).is_some(),
            "stale rev-0 pin must not remove same-generation worker re-drained at rev 1"
        );
        assert!(rec_stale.data.removed_workers.is_empty());

        tokio::time::advance(Duration::from_secs(10)).await;
        let (res, mut rec_newer) = rec_newer_drain.await.unwrap();
        assert_eq!(res.unwrap(), StepResult::Success);
        assert_eq!(
            RemoveFromWorkerRegistryStep
                .execute(&mut rec_newer)
                .await
                .unwrap(),
            StepResult::Success
        );
        assert!(rec_reg.get(&rec_id).is_none());
        assert_eq!(rec_newer.data.removed_workers.len(), 1);

        // 4. Stale high-revision pin (rev 5) cannot remove reused worker ID drained at rev 1.
        let reuse_url = "http://runtimeless-id-reuse-low-rev:8000";
        let reuse_w0 = make_runtimeless(reuse_url, 5, 5);
        let reuse_host = make_host(&[Arc::clone(&reuse_w0)]);
        let reuse_reg = Arc::clone(&reuse_host.worker_registry);
        let reuse_id = reuse_reg
            .get_id_by_url(reuse_url)
            .expect("reuse_w0 registered");

        let mut reuse_stale = make_pinned_context(
            Arc::clone(&reuse_host),
            vec![Arc::clone(&reuse_w0)],
            HashMap::from([(reuse_id.as_str().to_string(), Some(5))]),
        );
        #[expect(
            clippy::disallowed_methods,
            reason = "test-only spawn awaited via the JoinHandle below"
        )]
        let reuse_stale_drain = tokio::spawn(async move {
            let res = DrainWorkersStep.execute(&mut reuse_stale).await;
            (res, reuse_stale)
        });
        tokio::task::yield_now().await;
        assert_eq!(
            reuse_reg.get(&reuse_id).unwrap().status(),
            WorkerStatus::Draining
        );

        assert!(reuse_reg.remove(&reuse_id).is_some());
        reuse_reg.on_remote_worker_state(&RemoteWorkerState {
            worker_id: reuse_id.as_str().to_string(),
            model_id: "llama".to_string(),
            url: reuse_url.to_string(),
            health: true,
            version: 0,
            spec: vec![],
        });
        let reuse_w1 = make_runtimeless(reuse_url, 15, 0);
        assert_eq!(
            reuse_reg.register_or_replace_clearing_drain(Arc::clone(&reuse_w1)),
            reuse_id
        );
        let reuse_live = reuse_reg.get(&reuse_id).expect("reuse_w1 stands");
        assert_eq!(reuse_live.status(), WorkerStatus::Ready);
        assert_eq!(reuse_live.revision(), 1);

        let mut reuse_newer = make_pinned_context(
            Arc::clone(&reuse_host),
            vec![Arc::clone(&reuse_live)],
            HashMap::from([(reuse_id.as_str().to_string(), Some(1))]),
        );
        #[expect(
            clippy::disallowed_methods,
            reason = "test-only spawn awaited via the JoinHandle below"
        )]
        let reuse_newer_drain = tokio::spawn(async move {
            let res = DrainWorkersStep.execute(&mut reuse_newer).await;
            (res, reuse_newer)
        });
        tokio::task::yield_now().await;
        assert_eq!(
            reuse_reg.get(&reuse_id).unwrap().status(),
            WorkerStatus::Draining
        );
        reuse_live.raise_revision_to(2);

        tokio::time::advance(Duration::from_secs(5)).await;
        let (res, mut reuse_stale) = reuse_stale_drain.await.unwrap();
        assert_eq!(res.unwrap(), StepResult::Success);
        assert!(!reuse_newer_drain.is_finished());
        assert_eq!(
            RemoveFromWorkerRegistryStep
                .execute(&mut reuse_stale)
                .await
                .unwrap(),
            StepResult::Success
        );
        assert!(
            reuse_reg.get(&reuse_id).is_some(),
            "stale rev-5 pin must not remove reused worker id drained at rev 1 under a new generation"
        );
        assert!(reuse_stale.data.removed_workers.is_empty());

        tokio::time::advance(Duration::from_secs(10)).await;
        let (res, mut reuse_newer) = reuse_newer_drain.await.unwrap();
        assert_eq!(res.unwrap(), StepResult::Success);
        assert_eq!(
            RemoveFromWorkerRegistryStep
                .execute(&mut reuse_newer)
                .await
                .unwrap(),
            StepResult::Success
        );
        assert!(reuse_reg.get(&reuse_id).is_none());
        assert_eq!(reuse_newer.data.removed_workers.len(), 1);
    }
}
