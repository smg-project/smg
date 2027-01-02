use std::collections::HashMap;

use metrics_exporter_prometheus::PrometheusBuilder;

use super::*;
// The cases run over the test support's registry: its generations keep their members alone.
use crate::test_support::WorkerRegistry;
use crate::{
    health::circuit_breaker::{CircuitBreakerConfig, CircuitState},
    identity::basic::{BasicWorker, WorkerLoadGuard},
    metrics::{series as worker_series, series::WorkerSeriesRecorder},
    model_card::ModelCard,
    registry::event::WorkerConnected,
    test_support::{no_health_check, worker_with_model_aliases, BasicWorkerBuilder},
};

fn worker_with_a_hair_trigger_breaker() -> Arc<dyn Worker> {
    Arc::new(
        BasicWorkerBuilder::new("http://worker:8080")
            .worker_type(WorkerType::Regular)
            .health_config(no_health_check())
            .circuit_breaker_config(CircuitBreakerConfig {
                failure_threshold: 1,
                success_threshold: 1,
                timeout_duration: std::time::Duration::from_secs(3600),
                window_duration: std::time::Duration::from_secs(3600),
            })
            .build(),
    )
}

#[test]
fn a_promotion_to_ready_forgets_the_failure_streak_of_a_closed_breaker() {
    for by_probe in [true, false] {
        let registry = WorkerRegistry::new();
        let worker: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("http://worker:8080")
                .worker_type(WorkerType::Regular)
                .health_config(no_health_check())
                .circuit_breaker_config(CircuitBreakerConfig {
                    failure_threshold: 5,
                    success_threshold: 1,
                    timeout_duration: std::time::Duration::from_secs(3600),
                    window_duration: std::time::Duration::from_secs(3600),
                })
                .build(),
        );
        let worker_id = registry.register(worker.clone()).unwrap();
        for _ in 0..4 {
            worker.record_outcome(503);
        }
        assert_eq!(worker.circuit_breaker_state(), CircuitState::Closed);
        registry.transition_status(&worker_id, WorkerStatus::NotReady);

        if by_probe {
            registry.apply_if_revision(&worker_id, worker.revision(), |_| {
                ((), Some(WorkerStatus::Ready))
            });
        } else {
            registry.transition_status(&worker_id, WorkerStatus::Ready);
        }
        worker.record_outcome(503);
        assert_eq!(
            worker.circuit_breaker_state(),
            CircuitState::Closed,
            "by_probe={by_probe}: the outage's four failures are forgotten"
        );
        assert!(worker.is_available(), "by_probe={by_probe}");
    }
}

#[test]
fn a_promotion_to_ready_puts_an_open_circuit_breaker_on_trial() {
    for by_probe in [true, false] {
        let registry = WorkerRegistry::new();
        let worker = worker_with_a_hair_trigger_breaker();
        let worker_id = registry.register(worker.clone()).unwrap();

        worker.record_outcome(503);
        assert_eq!(worker.circuit_breaker_state(), CircuitState::Open);
        assert_eq!(
            registry.transition_status(&worker_id, WorkerStatus::NotReady),
            Some((WorkerStatus::Ready, WorkerStatus::NotReady))
        );
        assert!(!worker.is_available());

        let transition = if by_probe {
            registry
                .apply_if_revision(&worker_id, worker.revision(), |_| {
                    ((), Some(WorkerStatus::Ready))
                })
                .and_then(|((), transition)| transition)
        } else {
            registry.transition_status(&worker_id, WorkerStatus::Ready)
        };
        assert_eq!(
            transition,
            Some((WorkerStatus::NotReady, WorkerStatus::Ready)),
            "by_probe={by_probe}"
        );
        assert!(
            worker.published_available(),
            "by_probe={by_probe}: readmitting the breaker republishes smg_worker_state"
        );
        assert_eq!(
            worker.circuit_breaker_state(),
            CircuitState::HalfOpen,
            "by_probe={by_probe}: the promotion puts the open breaker on trial"
        );
        assert!(
            worker.published_available(),
            "by_probe={by_probe}: readmission must republish worker state as available"
        );
        assert!(worker.is_available(), "by_probe={by_probe}");
    }
}

#[test]
fn a_replace_promotion_to_ready_puts_an_open_circuit_breaker_on_trial() {
    for (is_put, initial_demoted) in [
        (false, WorkerStatus::NotReady),
        (true, WorkerStatus::Failed),
    ] {
        let registry = WorkerRegistry::new();
        let worker = worker_with_a_hair_trigger_breaker();
        let worker_id = registry.register(worker.clone()).unwrap();

        worker.record_outcome(503);
        assert_eq!(worker.circuit_breaker_state(), CircuitState::Open);
        assert_eq!(
            registry.transition_status(&worker_id, initial_demoted),
            Some((WorkerStatus::Ready, initial_demoted))
        );
        assert!(!worker.is_available());

        let revision = worker.revision();
        let replacement: Arc<dyn Worker> = if is_put {
            worker_with_a_hair_trigger_breaker()
        } else {
            Arc::new(
                BasicWorkerBuilder::carrying(&worker)
                    .health_config(no_health_check())
                    .build(),
            )
        };
        let replaced = if is_put {
            registry.replace_claiming_local_unless_draining(
                &worker_id,
                replacement.clone(),
                revision,
            )
        } else {
            registry.replace_claiming_local(&worker_id, replacement.clone(), revision)
        };
        assert!(replaced, "is_put={is_put}");
        assert_eq!(replacement.status(), WorkerStatus::Ready, "is_put={is_put}");
        assert_eq!(
            replacement.circuit_breaker_state(),
            CircuitState::HalfOpen,
            "is_put={is_put}: replace promotion to Ready must put an open breaker on trial"
        );
        assert!(
            replacement.published_available(),
            "is_put={is_put}: readmitting an open breaker must republish worker state as available"
        );
        assert!(replacement.is_available(), "is_put={is_put}");
    }

    let registry = WorkerRegistry::new();
    let worker = worker_with_a_hair_trigger_breaker();
    let worker_id = registry.register(worker.clone()).unwrap();
    worker.record_outcome(503);
    assert_eq!(worker.circuit_breaker_state(), CircuitState::Open);
    let replacement: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::carrying(&worker)
            .health_config(no_health_check())
            .build(),
    );
    assert!(registry.replace_claiming_local(&worker_id, replacement.clone(), worker.revision()));
    assert_eq!(replacement.status(), WorkerStatus::Ready);
    assert_eq!(replacement.circuit_breaker_state(), CircuitState::Open);
    assert!(!replacement.published_available());
    assert!(!replacement.is_available());
}

#[test]
fn a_put_promoting_to_ready_keeps_the_failed_predecessor_unroutable_until_index_swap() {
    use std::sync::atomic::{AtomicBool, Ordering};

    use crate::{
        connection::engine::EngineConnection,
        health::resilience::ResolvedResilience,
        identity::{error::WorkerResult, metadata::WorkerMetadata},
        runtime::WorkerRuntime,
    };

    struct InspectOnReady {
        inner: Arc<dyn Worker>,
        registry: Arc<WorkerRegistry>,
        observed_ready: Arc<AtomicBool>,
        old_model_indexed_on_ready: Arc<AtomicBool>,
        new_model_indexed_on_ready: Arc<AtomicBool>,
    }

    impl std::fmt::Debug for InspectOnReady {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            std::fmt::Debug::fmt(&self.inner, f)
        }
    }

    #[async_trait::async_trait]
    impl Worker for InspectOnReady {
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
            self.inner.revision()
        }
        fn set_status(&self, status: WorkerStatus) {
            if status == WorkerStatus::Ready {
                self.observed_ready.store(true, Ordering::SeqCst);
                let old_indexed = !self.registry.get_by_model("old-model").is_empty();
                let new_indexed = self
                    .registry
                    .get_by_model("new-model")
                    .iter()
                    .any(|w| w.url() == self.url());
                self.old_model_indexed_on_ready
                    .store(old_indexed, Ordering::SeqCst);
                self.new_model_indexed_on_ready
                    .store(new_indexed, Ordering::SeqCst);
            }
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
        fn models(&self) -> Vec<ModelCard> {
            self.inner.models()
        }
        fn any_model(&self, pred: &mut dyn FnMut(&ModelCard) -> bool) -> bool {
            self.inner.any_model(pred)
        }
    }

    let registry = Arc::new(WorkerRegistry::new());
    let old: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("http://worker-swap:8080")
            .worker_type(WorkerType::Regular)
            .model(ModelCard::new("old-model"))
            .health_config(no_health_check())
            .build(),
    );
    let worker_id = registry.register(Arc::clone(&old)).unwrap();
    registry.transition_status(&worker_id, WorkerStatus::Failed);
    let revision = old.revision();

    let observed_ready = Arc::new(AtomicBool::new(false));
    let old_model_indexed_on_ready = Arc::new(AtomicBool::new(true));
    let new_model_indexed_on_ready = Arc::new(AtomicBool::new(false));
    let replacement_inner: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("http://worker-swap:8080")
            .worker_type(WorkerType::Regular)
            .model(ModelCard::new("new-model"))
            .health_config(no_health_check())
            .build(),
    );
    let replacement: Arc<dyn Worker> = Arc::new(InspectOnReady {
        inner: replacement_inner,
        registry: Arc::clone(&registry),
        observed_ready: Arc::clone(&observed_ready),
        old_model_indexed_on_ready: Arc::clone(&old_model_indexed_on_ready),
        new_model_indexed_on_ready: Arc::clone(&new_model_indexed_on_ready),
    });
    assert!(registry.replace_claiming_local_unless_draining(
        &worker_id,
        Arc::clone(&replacement),
        revision,
    ));
    assert!(
        observed_ready.load(Ordering::SeqCst),
        "replacement must have received set_status(Ready)"
    );
    assert!(
        !old_model_indexed_on_ready.load(Ordering::SeqCst),
        "old-model must be removed from the live index before Ready is written"
    );
    assert!(
        new_model_indexed_on_ready.load(Ordering::SeqCst),
        "new-model must be indexed before Ready is written"
    );
    assert!(registry.get_by_model("old-model").is_empty());
    assert_eq!(registry.get_by_model("new-model").len(), 1);
    assert_eq!(replacement.status(), WorkerStatus::Ready);

    // Repeat the same index-before-Ready ordering check inside `batch_membership_atomic`,
    // and confirm a replacement whose status moves (Draining) before flush is not promoted.
    let registry_atomic = Arc::new(WorkerRegistry::new());
    let old_a: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("http://worker-swap-atomic-a:8080")
            .worker_type(WorkerType::Regular)
            .model(ModelCard::new("old-model"))
            .health_config(no_health_check())
            .build(),
    );
    let old_b: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("http://worker-swap-atomic-b:8080")
            .worker_type(WorkerType::Regular)
            .model(ModelCard::new("old-model-b"))
            .health_config(no_health_check())
            .build(),
    );
    let id_a = registry_atomic.register(Arc::clone(&old_a)).unwrap();
    let id_b = registry_atomic.register(Arc::clone(&old_b)).unwrap();
    registry_atomic.transition_status(&id_a, WorkerStatus::Failed);
    registry_atomic.transition_status(&id_b, WorkerStatus::Failed);
    let rev_a = old_a.revision();
    let rev_b = old_b.revision();

    let observed_a = Arc::new(AtomicBool::new(false));
    let old_indexed_a = Arc::new(AtomicBool::new(true));
    let new_indexed_a = Arc::new(AtomicBool::new(false));
    let rep_a: Arc<dyn Worker> = Arc::new(InspectOnReady {
        inner: Arc::new(
            BasicWorkerBuilder::new("http://worker-swap-atomic-a:8080")
                .worker_type(WorkerType::Regular)
                .model(ModelCard::new("new-model"))
                .health_config(no_health_check())
                .build(),
        ),
        registry: Arc::clone(&registry_atomic),
        observed_ready: Arc::clone(&observed_a),
        old_model_indexed_on_ready: Arc::clone(&old_indexed_a),
        new_model_indexed_on_ready: Arc::clone(&new_indexed_a),
    });
    let rep_b: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("http://worker-swap-atomic-b:8080")
            .worker_type(WorkerType::Regular)
            .model(ModelCard::new("new-model-b"))
            .health_config(no_health_check())
            .build(),
    );
    registry_atomic.batch_membership_atomic(2, || {
        assert!(registry_atomic.replace_claiming_local_unless_draining(
            &id_a,
            Arc::clone(&rep_a),
            rev_a,
        ));
        assert!(
            !observed_a.load(Ordering::SeqCst),
            "Ready promotion must wait until atomic batch publication"
        );
        assert_eq!(
            old_a.status(),
            WorkerStatus::Failed,
            "failed predecessor must remain unroutable while old-model stays published"
        );
        assert!(registry_atomic.replace_claiming_local_unless_draining(
            &id_b,
            Arc::clone(&rep_b),
            rev_b,
        ));
        assert_eq!(
            registry_atomic.transition_status(&id_b, WorkerStatus::Draining),
            Some((WorkerStatus::Failed, WorkerStatus::Draining))
        );
    });
    assert!(
        observed_a.load(Ordering::SeqCst),
        "deferred promotion must run at atomic batch flush"
    );
    assert!(
        !old_indexed_a.load(Ordering::SeqCst),
        "old-model must be removed from the live index before Ready is written in atomic batch"
    );
    assert!(
        new_indexed_a.load(Ordering::SeqCst),
        "new-model must be indexed before Ready is written in atomic batch"
    );
    assert_eq!(rep_a.status(), WorkerStatus::Ready);
    assert_eq!(
        rep_b.status(),
        WorkerStatus::Draining,
        "deferred promotion must recheck status and not overwrite Draining"
    );
}

#[test]
fn a_breaker_reopened_during_the_trial_waits_for_the_next_promotion() {
    let registry = WorkerRegistry::new();
    let worker = worker_with_a_hair_trigger_breaker();
    let worker_id = registry.register(worker.clone()).unwrap();
    worker.record_outcome(503);
    registry.transition_status(&worker_id, WorkerStatus::NotReady);
    registry.transition_status(&worker_id, WorkerStatus::Ready);
    assert_eq!(worker.circuit_breaker_state(), CircuitState::HalfOpen);

    worker.record_outcome(503);
    assert_eq!(worker.circuit_breaker_state(), CircuitState::Open);
    assert!(!worker.is_available());

    assert_eq!(
        registry.apply_if_revision(&worker_id, worker.revision(), |_| {
            ((), Some(WorkerStatus::Ready))
        }),
        Some(((), None))
    );
    assert_eq!(worker.circuit_breaker_state(), CircuitState::Open);
    assert!(!worker.is_available());

    registry.transition_status(&worker_id, WorkerStatus::NotReady);
    registry.transition_status(&worker_id, WorkerStatus::Ready);
    assert_eq!(worker.circuit_breaker_state(), CircuitState::HalfOpen);
    assert!(worker.is_available());
}

fn worker_with_sampling_defaults(
    url: &str,
    model_id: &str,
    worker_type: WorkerType,
    connection_mode: ConnectionMode,
    defaults: Option<&str>,
) -> Arc<dyn Worker> {
    let mut builder = BasicWorkerBuilder::new(url)
        .model(ModelCard::new(model_id))
        .worker_type(worker_type)
        .connection_mode(connection_mode);

    if let Some(defaults) = defaults {
        let mut labels = HashMap::new();
        labels.insert(
            DEFAULT_SAMPLING_PARAMS_LABEL.to_string(),
            defaults.to_string(),
        );
        builder = builder.labels(labels);
    }

    Arc::new(builder.build())
}

fn assert_sampling_defaults_group_values(
    registry: &WorkerRegistry,
    model_id: &str,
    worker_type: WorkerType,
    expected: &[&str],
) {
    let expected: Vec<String> = expected.iter().map(|value| value.to_string()).collect();
    assert_eq!(
        registry.sampling_defaults_values_for_group(model_id, worker_type),
        expected
    );
}

#[test]
fn connect_signal_receiver_is_held_by_one_taker_at_a_time() {
    let registry = WorkerRegistry::new();
    assert!(
        registry.take_connect_signal_receiver().is_some(),
        "first take (the manager) must get the receiver"
    );
    assert!(
        registry.take_connect_signal_receiver().is_none(),
        "a second take must return None so a second manager runs poll-only"
    );
}

#[tokio::test]
async fn a_returned_connect_signal_receiver_is_taken_again_with_what_was_sent_meanwhile() {
    let registry = WorkerRegistry::new();
    let held = registry
        .take_connect_signal_receiver()
        .expect("the first take");
    registry
        .connect_signal_sender()
        .send(WorkerSignal::Connected(WorkerConnected {
            url: "ipc:///tmp/w.ipc".to_string(),
            revision: 3,
        }))
        .expect("send on a live channel");
    registry.return_connect_signal_receiver(held);
    tokio::time::timeout(
        std::time::Duration::from_secs(5),
        registry.connect_signal_receiver_returned(),
    )
    .await
    .expect("a hand-back nobody awaited is kept for the next await");

    let mut again = registry
        .take_connect_signal_receiver()
        .expect("the receiver is back");
    let got = again.recv().await.expect("the signal sent meanwhile");
    assert!(
        matches!(
            &got,
            WorkerSignal::Connected(WorkerConnected { revision: 3, .. })
        ),
        "{got:?}"
    );
}

#[tokio::test]
async fn connect_signal_sender_delivers_to_the_receiver() {
    let registry = WorkerRegistry::new();
    let tx = registry.connect_signal_sender();
    let mut rx = registry
        .take_connect_signal_receiver()
        .expect("receiver present");

    tx.send(WorkerSignal::Connected(WorkerConnected {
        url: "ipc:///tmp/w.ipc".to_string(),
        revision: 7,
    }))
    .expect("send on a live channel");

    let got = rx.recv().await.expect("a delivered signal");
    assert!(
        matches!(
            &got,
            WorkerSignal::Connected(WorkerConnected { url, revision: 7 }) if url == "ipc:///tmp/w.ipc"
        ),
        "{got:?}"
    );
}

#[test]
fn has_workers_awaiting_connect_signal_tracks_pending_zmq_workers() {
    let registry = WorkerRegistry::new();
    assert!(
        !registry.has_workers_awaiting_connect_signal(),
        "empty registry awaits nothing"
    );

    let http: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("http://w:1")
            .connection_mode(ConnectionMode::Http)
            .build(),
    );
    registry.register(http).unwrap();
    assert!(!registry.has_workers_awaiting_connect_signal());

    let zmq: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("ipc:///tmp/w.ipc")
            .connection_mode(ConnectionMode::Zmq)
            .build(),
    );
    assert_eq!(zmq.status(), WorkerStatus::Pending);
    let zmq_url = zmq.url().to_string();
    registry.register(zmq).unwrap();
    assert!(registry.has_workers_awaiting_connect_signal());

    registry
        .get_by_url(&zmq_url)
        .unwrap()
        .set_status(WorkerStatus::Ready);
    assert!(!registry.has_workers_awaiting_connect_signal());
}

#[test]
fn test_worker_registry() {
    let registry = WorkerRegistry::new();

    let mut labels = HashMap::new();
    labels.insert("model_id".to_string(), "llama-3-8b".to_string());
    labels.insert("priority".to_string(), "50".to_string());
    labels.insert("cost".to_string(), "0.8".to_string());

    let worker: Box<dyn Worker> = Box::new(
        BasicWorkerBuilder::new("http://worker1:8080")
            .worker_type(WorkerType::Regular)
            .labels(labels)
            .circuit_breaker_config(CircuitBreakerConfig::default())
            .api_key("test_api_key")
            .build(),
    );

    let worker_id = registry.register(Arc::from(worker)).unwrap();

    assert!(registry.get(&worker_id).is_some());
    assert!(registry.get_by_url("http://worker1:8080").is_some());
    assert_eq!(registry.get_by_model("llama-3-8b").len(), 1);
    assert_eq!(registry.get_by_type(WorkerType::Regular).len(), 1);
    assert_eq!(registry.get_by_connection(ConnectionMode::Http).len(), 1);

    let stats = registry.stats();
    assert_eq!(stats.total_workers, 1);
    assert_eq!(stats.total_models, 1);

    registry.remove(&worker_id);
    assert!(registry.get(&worker_id).is_none());
}

#[test]
fn test_stats_counts_encode_workers() {
    let registry = WorkerRegistry::new();

    let worker: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("http://encode-worker:8080")
            .worker_type(WorkerType::Encode)
            .connection_mode(ConnectionMode::Grpc)
            .circuit_breaker_config(CircuitBreakerConfig::default())
            .build(),
    );

    registry.register(worker).unwrap();

    let stats = registry.stats();
    assert_eq!(stats.total_workers, 1);
    assert_eq!(stats.encode_workers, 1);
    assert_eq!(stats.prefill_workers, 0);
    assert_eq!(stats.decode_workers, 0);
    assert_eq!(stats.regular_workers, 0);
    assert_eq!(stats.grpc_workers, 1);
    assert_eq!(stats.zmq_workers, 0);
}

#[test]
fn test_stats_counts_zmq_workers_separately_from_grpc() {
    let registry = WorkerRegistry::new();

    for (url, mode) in [
        ("grpc://worker:8080", ConnectionMode::Grpc),
        ("ipc:///tmp/smg-zmq/engine.ipc", ConnectionMode::Zmq),
        ("http://worker:8080", ConnectionMode::Http),
    ] {
        let worker: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new(url)
                .worker_type(WorkerType::Regular)
                .connection_mode(mode)
                .build(),
        );
        registry.register(worker).unwrap();
    }

    let stats = registry.stats();
    assert_eq!(stats.total_workers, 3);
    assert_eq!(stats.http_workers, 1);
    assert_eq!(stats.grpc_workers, 1);
    assert_eq!(stats.zmq_workers, 1);
}

#[test]
fn origin_tracks_local_and_mesh_registrations() {
    let registry = WorkerRegistry::new();

    let local: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("http://local:8080")
            .model(ModelCard::new("llama-3"))
            .build(),
    );
    let local_id = registry.register(local).unwrap();
    assert_eq!(registry.origin_of(&local_id), Some(WorkerOrigin::Local));

    registry.on_remote_worker_state(&RemoteWorkerState {
        worker_id: "peer-w1".to_string(),
        model_id: "llama-3".to_string(),
        url: "http://remote:8080".to_string(),
        health: true,
        version: 1,
        spec: vec![],
    });
    let mesh_id = registry.get_id_by_url("http://remote:8080").unwrap();
    assert_eq!(registry.origin_of(&mesh_id), Some(WorkerOrigin::Mesh));
}

#[test]
fn a_model_is_served_locally_only_by_a_worker_this_node_owns() {
    let registry = WorkerRegistry::new();
    assert!(!registry.serves_model_locally("llama-3"));

    registry.on_remote_worker_state(&remote_state("peer-w1", "http://remote:8080", true, vec![]));
    assert!(!registry.serves_model_locally("llama-3"));

    let local: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("http://local:8080")
            .model(ModelCard::new("llama-3"))
            .build(),
    );
    registry.register(local).unwrap();
    assert!(registry.serves_model_locally("llama-3"));
    registry.remove_by_url("http://local:8080");
    assert!(!registry.serves_model_locally("llama-3"));
}

#[test]
fn a_worker_serves_locally_the_models_it_lists_now() {
    let registry = WorkerRegistry::new();
    let endpoint: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("http://endpoint:8080")
            .models(vec![ModelCard::new("qwen"), ModelCard::new("llama")])
            .build(),
    );
    registry.register(Arc::clone(&endpoint)).unwrap();
    assert!(registry.serves_model_locally("qwen"));
    assert!(registry.serves_model_locally("llama"));

    endpoint.set_models(vec![ModelCard::new("llama")]);
    assert!(!registry.serves_model_locally("qwen"));
    assert!(registry.serves_model_locally("llama"));
}

#[test]
fn a_worker_registered_without_model_cards_serves_its_primary_model() {
    let registry = WorkerRegistry::new();
    let labelled: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("http://labelled:8080")
            .label("model_id", "llama")
            .build(),
    );
    let unlabelled: Arc<dyn Worker> =
        Arc::new(BasicWorkerBuilder::new("http://unlabelled:8080").build());
    registry.register(Arc::clone(&labelled)).unwrap();
    registry.register(Arc::clone(&unlabelled)).unwrap();
    assert!(registry.serves_model_locally("llama"));
    assert!(registry.serves_model_locally(unlabelled.model_id()));

    labelled.set_models(vec![ModelCard::new("qwen")]);
    unlabelled.set_models(vec![ModelCard::new("qwen")]);
    assert!(registry.serves_model_locally("llama"));
    assert!(registry.serves_model_locally(unlabelled.model_id()));
}

#[test]
fn an_alias_is_not_a_model_served_locally() {
    let registry = WorkerRegistry::new();
    registry
        .register(worker_with_model_aliases(
            "http://w1:8080",
            "llama",
            &["llama-latest"],
            WorkerType::Regular,
        ))
        .unwrap();
    assert!(registry.serves_model_locally("llama"));
    assert!(!registry.serves_model_locally("llama-latest"));
}

#[test]
fn a_worker_keeps_the_policy_of_every_model_it_serves_and_of_its_primary_model() {
    let endpoint: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("http://endpoint:8080")
            .models(vec![ModelCard::new("qwen"), ModelCard::new("llama")])
            .build(),
    );
    assert_eq!(
        WorkerRegistry::policy_model_ids(&endpoint),
        ["qwen", "llama"]
    );
    endpoint.set_models(vec![ModelCard::new("qwen"), ModelCard::new("mistral")]);
    assert_eq!(
        WorkerRegistry::policy_model_ids(&endpoint),
        ["qwen", "mistral", "llama"]
    );

    let lazy: Arc<dyn Worker> = Arc::new(BasicWorkerBuilder::new("http://lazy:8080").build());
    let primary = lazy.model_id().to_string();
    lazy.set_models(vec![ModelCard::new("qwen")]);
    assert_eq!(
        WorkerRegistry::policy_model_ids(&lazy),
        vec!["qwen".to_string(), primary]
    );
}

fn record(version: u64) -> ImportRecord {
    ImportRecord {
        version,
        from_spec: true,
    }
}

fn remote_state(worker_id: &str, url: &str, health: bool, spec: Vec<u8>) -> RemoteWorkerState {
    RemoteWorkerState {
        worker_id: worker_id.to_string(),
        model_id: "llama-3".to_string(),
        url: url.to_string(),
        health,
        version: 1,
        spec,
    }
}

const ADDRESS_WITH_A_PASSWORD: &str = "http://user:s3cret@remote:8080";

fn assert_the_lines_name_the_address_masked(
    lines: &[&str],
    messages: &[&str],
) -> Result<(), String> {
    if let Some(line) = lines.iter().find(|line| line.contains("s3cret")) {
        return Err(format!("a line carries the password: {line}"));
    }
    for message in messages {
        let mut said = lines
            .iter()
            .filter(|line| line.contains(message))
            .peekable();
        if said.peek().is_none() {
            return Err(format!("no line says: {message}"));
        }
        if let Some(line) = said.find(|line| !line.contains("://***@remote:8080")) {
            return Err(format!("a line does not name the address masked: {line}"));
        }
    }
    Ok(())
}

#[test]
#[tracing_test::traced_test]
fn a_mesh_imports_lines_name_the_address_masked() {
    let url = ADDRESS_WITH_A_PASSWORD;
    let spec = |model: &str| spec_bytes(url, model, WorkerType::Regular);
    let undecodable = || b"not a worker spec".to_vec();
    let state = |version: u64, health: bool, spec: Vec<u8>| RemoteWorkerState {
        version,
        ..remote_state("peer-w1", url, health, spec)
    };

    let registry = WorkerRegistry::new();
    registry.on_remote_worker_state(&state(1, false, spec("llama-3")));
    registry.on_remote_worker_state(&state(1, true, spec("llama-3")));
    registry.on_remote_worker_state(&state(2, true, spec("llama-4")));
    registry.on_remote_worker_state(&state(3, true, undecodable()));

    let registry = WorkerRegistry::new();
    registry.on_remote_worker_state(&state(1, true, undecodable()));
    registry.on_remote_worker_state(&state(2, true, Vec::new()));

    let registry = WorkerRegistry::new();
    let same_host = serde_json::json!({ "url": url, "connection_mode": "zmq" });
    registry.on_remote_worker_state(&state(1, true, serde_json::to_vec(&same_host).unwrap()));

    let registry = WorkerRegistry::new();
    let same_host_address = "tcp://user:s3cret@remote:8080";
    registry.on_remote_worker_state(&remote_state(
        "peer-w2",
        same_host_address,
        true,
        Vec::new(),
    ));

    let registry = WorkerRegistry::new();
    let local: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new(url)
            .model(ModelCard::new("m"))
            .build(),
    );
    registry.register(local).unwrap();
    registry.on_remote_worker_state(&state(1, false, Vec::new()));

    logs_assert(|lines: &[&str]| {
        assert_the_lines_name_the_address_masked(
            lines,
            &[
                "Registered mesh-synced worker into local registry",
                "Updated health for existing mesh-synced worker",
                "Rebuilt mesh-synced worker from its owner's replacement",
                "carries a spec this node cannot decode",
                "undecodable WorkerSpec in mesh state; importing minimal worker",
                "Rebuilt the minimal mesh-synced worker from its owner's replacement",
                "Ignoring mesh state for host-local ZMQ worker",
                "Ignoring mesh state for locally-owned worker",
            ],
        )?;
        if lines
            .iter()
            .any(|line| line.contains("url=tcp://***@remote:8080"))
        {
            Ok(())
        } else {
            Err("no line names the same-host address masked".to_string())
        }
    });
}

#[test]
#[tracing_test::traced_test]
fn a_replacements_lines_name_the_address_masked() {
    let url = ADDRESS_WITH_A_PASSWORD;
    let at = |url: &str| -> Arc<dyn Worker> {
        Arc::new(
            BasicWorkerBuilder::new(url)
                .model(ModelCard::new("m"))
                .build(),
        )
    };
    let registry = WorkerRegistry::new();
    let id = registry.register(at(url)).unwrap();
    let revision = registry.get(&id).unwrap().revision();
    assert!(
        !registry.replace_claiming_local(&id, at(url), revision + 1),
        "a replacement at a revision the worker is not at is refused"
    );
    assert!(
        !registry.replace(&id, at("http://user:s3cret@remote:8081")),
        "a replacement at another address is refused"
    );

    let registry = WorkerRegistry::new();
    for (url, defaults) in [
        (url, r#"{"temperature":0.1}"#),
        ("grpc://user:s3cret@remote:8081", r#"{"temperature":0.9}"#),
    ] {
        registry.register(worker_with_sampling_defaults(
            url,
            "m",
            WorkerType::Regular,
            ConnectionMode::Grpc,
            Some(defaults),
        ));
    }

    logs_assert(|lines: &[&str]| {
        if let Some(line) = lines.iter().find(|line| line.contains("s3cret")) {
            return Err(format!("a line carries the password: {line}"));
        }
        for message in [
            "Aborting replacement: worker was replaced before the lock was acquired",
            "replace() does not support URL changes",
            "Divergent default sampling params reported by workers in the same routing group",
        ] {
            let said = lines.iter().find(|line| line.contains(message));
            match said {
                None => return Err(format!("no line says: {message}")),
                Some(line) if !line.contains("://***@remote:808") => {
                    return Err(format!("a line does not name the address masked: {line}"));
                }
                Some(_) => {}
            }
        }
        Ok(())
    });
}

#[test]
fn mesh_import_adopts_publisher_worker_id() {
    let registry = WorkerRegistry::new();
    registry.on_remote_worker_state(&remote_state("peer-w1", "http://remote:8080", true, vec![]));
    assert_eq!(
        registry.get_id_by_url("http://remote:8080"),
        Some(WorkerId::from_string("peer-w1".to_string())),
        "import keys under the publisher's id so its tombstone resolves"
    );
}

#[test]
fn mesh_state_for_zmq_worker_is_never_imported() {
    // ZMQ is same-host: an `ipc://` endpoint published by a peer names a
    // socket path on that peer's machine, so importing it would advertise
    // an unroutable worker.
    let registry = WorkerRegistry::new();
    registry.on_remote_worker_state(&remote_state(
        "peer-w1",
        "ipc:///tmp/smg-peer.sock",
        true,
        vec![],
    ));
    assert!(
        registry.get_by_url("ipc:///tmp/smg-peer.sock").is_none(),
        "a host-local ZMQ worker must not be imported from the mesh"
    );

    let spec: crate::worker::WorkerSpec = serde_json::from_value(serde_json::json!({
        "url": "http://remote:8080",
        "connection_mode": "zmq"
    }))
    .unwrap();
    registry.on_remote_worker_state(&remote_state(
        "peer-w2",
        "http://remote:8080",
        true,
        serde_json::to_vec(&spec).unwrap(),
    ));
    assert!(
        registry.get_by_url("http://remote:8080").is_none(),
        "a spec-declared ZMQ worker must not be imported from the mesh"
    );
}

#[test]
fn rejected_zmq_state_leaves_no_url_to_id_residue() {
    // A leftover `url_to_id` entry is invisible to `get_id_by_url` but still wins the
    // `Entry::Occupied` arm in `register_inner`, handing the next worker at this URL the rejected
    // publisher's id.
    let registry = WorkerRegistry::new();

    registry.on_remote_worker_state(&remote_state(
        "peer-w1",
        "ipc:///tmp/smg-peer.sock",
        true,
        vec![],
    ));
    assert!(
        registry.url_to_id.get("ipc:///tmp/smg-peer.sock").is_none(),
        "a URL-scheme rejection must not reserve an id"
    );

    let spec: crate::worker::WorkerSpec = serde_json::from_value(serde_json::json!({
        "url": "http://remote:8080",
        "connection_mode": "zmq"
    }))
    .unwrap();
    registry.on_remote_worker_state(&remote_state(
        "peer-w2",
        "http://remote:8080",
        true,
        serde_json::to_vec(&spec).unwrap(),
    ));
    assert!(
        registry.url_to_id.get("http://remote:8080").is_none(),
        "a spec rejection must not reserve an id"
    );

    let local: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("http://remote:8080")
            .model(ModelCard::new("llama-3"))
            .build(),
    );
    let local_id = registry.register(local).expect("registers");
    assert_ne!(
        local_id,
        WorkerId::from_string("peer-w2".to_string()),
        "a later worker must not inherit the rejected publisher's id"
    );
    assert_eq!(registry.get_id_by_url("http://remote:8080"), Some(local_id));
}

#[test]
fn mesh_state_never_mutates_locally_owned_worker() {
    let registry = WorkerRegistry::new();
    let worker: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("http://local:8080")
            .model(ModelCard::new("m"))
            .build(),
    );
    let id = registry.register(worker.clone()).unwrap();
    worker.set_status(WorkerStatus::Ready);

    registry.on_remote_worker_state(&remote_state("peer-x", "http://local:8080", false, vec![]));
    assert_eq!(
        registry.get(&id).unwrap().status(),
        WorkerStatus::Ready,
        "a peer's echo must not demote a locally-owned worker"
    );
}

#[test]
fn unhealthy_import_with_disabled_health_check_is_not_ready() {
    let spec: crate::worker::WorkerSpec = serde_json::from_value(serde_json::json!({
        "url": "http://remote:8080",
        "health": { "disable_health_check": true }
    }))
    .unwrap();
    let registry = WorkerRegistry::new();
    registry.on_remote_worker_state(&remote_state(
        "peer-w1",
        "http://remote:8080",
        false,
        serde_json::to_vec(&spec).unwrap(),
    ));
    let worker = registry.get_by_url("http://remote:8080").expect("imported");
    assert_ne!(
        worker.status(),
        WorkerStatus::Ready,
        "an explicitly-unhealthy import must not be routable"
    );
}

#[test]
fn stale_healthy_state_never_resurrects_probe_failed_import() {
    // A dead owner's key keeps health=true forever and the periodic reconcile replays it; a
    // probe-failed import must stay failed.
    let registry = WorkerRegistry::new();
    let state = remote_state("peer-w1", "http://remote:8080", true, vec![]);
    registry.on_remote_worker_state(&state);
    let worker = registry.get_by_url("http://remote:8080").unwrap();
    assert_eq!(worker.status(), WorkerStatus::Ready);

    worker.set_status(WorkerStatus::Failed);
    registry.on_remote_worker_state(&state);
    assert_eq!(
        registry.get_by_url("http://remote:8080").unwrap().status(),
        WorkerStatus::Failed,
        "mesh hints must not resurrect probe-owned terminal states"
    );

    worker.set_status(WorkerStatus::NotReady);
    registry.on_remote_worker_state(&state);
    assert_eq!(
        registry.get_by_url("http://remote:8080").unwrap().status(),
        WorkerStatus::Ready
    );
}

fn mesh_hint_keeps_the_status_written_in_between(
    hint_health: bool,
    imported_healthy: bool,
    written_between: WorkerStatus,
) {
    let url = "http://remote:8080";
    let registry = WorkerRegistry::new();
    registry.on_remote_worker_state(&remote_state("peer-w1", url, imported_healthy, vec![]));
    let worker = registry.get_by_url(url).expect("imported");
    let worker_id = registry.get_id_by_url(url).expect("imported");
    let found = worker.status();
    assert_eq!(
        found,
        if imported_healthy {
            WorkerStatus::Ready
        } else {
            WorkerStatus::NotReady
        }
    );
    let revision = worker.revision();
    let mut rx = registry.subscribe_events();

    let hint = remote_state("peer-w1", url, hint_health, vec![]);
    registry.with_another_write_before_the_lock(
        |registry| registry.on_remote_worker_state(&hint),
        |registry| {
            let ((), transition) = registry
                .apply_if_revision(&worker_id, revision, |_| ((), Some(written_between)))
                .expect("the import is there and current");
            assert_eq!(transition, Some((found, written_between)));
        },
    );

    assert_eq!(
        worker.status(),
        written_between,
        "the status written in between stands"
    );
    match rx.try_recv() {
        Ok(WorkerEvent::StatusChanged {
            old_status,
            new_status,
            ..
        }) => assert_eq!(
            (old_status, new_status),
            (found, written_between),
            "the in-between write's event"
        ),
        other => panic!("expected the in-between write's StatusChanged, got {other:?}"),
    }
    assert!(rx.try_recv().is_err(), "the hint published nothing");
}

#[test]
fn mesh_hint_keeps_a_probe_failure_written_between_its_read_and_its_write() {
    mesh_hint_keeps_the_status_written_in_between(true, false, WorkerStatus::Failed);
}

#[test]
fn mesh_hint_keeps_a_drain_written_between_its_read_and_its_write() {
    mesh_hint_keeps_the_status_written_in_between(false, true, WorkerStatus::Draining);
}

#[test]
fn mesh_hint_stands_down_for_a_local_claim_landed_between_its_read_and_its_write() {
    let url = "http://remote:8080";
    let registry = WorkerRegistry::new();
    registry.on_remote_worker_state(&remote_state("peer-w1", url, false, vec![]));
    let worker_id = registry.get_id_by_url(url).expect("imported");
    assert_eq!(registry.origin_of(&worker_id), Some(WorkerOrigin::Mesh));
    let mut rx = registry.subscribe_events();

    let hint = remote_state("peer-w1", url, true, vec![]);
    let after_claim = std::cell::Cell::new(None);
    registry.with_another_write_before_the_lock(
        |registry| registry.on_remote_worker_state(&hint),
        |registry| {
            let local: Arc<dyn Worker> = Arc::new(
                BasicWorkerBuilder::new(url)
                    .worker_type(WorkerType::Regular)
                    .build(),
            );
            assert_eq!(
                registry.register_or_replace(local),
                worker_id,
                "the claim keeps the URL's id"
            );
            assert_eq!(registry.origin_of(&worker_id), Some(WorkerOrigin::Local));
            let status = registry.get_by_url(url).expect("the local worker").status();
            assert_ne!(status, WorkerStatus::Ready, "the local prober promotes it");
            after_claim.set(Some(status));
        },
    );

    assert_eq!(registry.origin_of(&worker_id), Some(WorkerOrigin::Local));
    assert_eq!(
        Some(registry.get_by_url(url).expect("the local worker").status()),
        after_claim.get(),
        "the hint did not promote the locally-owned worker"
    );
    while let Ok(event) = rx.try_recv() {
        assert!(
            !matches!(event, WorkerEvent::StatusChanged { .. }),
            "the hint published nothing; the events are the claim's own: {event:?}"
        );
    }
}

#[test]
fn remove_remote_only_removes_mesh_origin_workers() {
    let registry = WorkerRegistry::new();

    registry.on_remote_worker_state(&remote_state("peer-w1", "http://remote:8080", true, vec![]));
    let mesh_id = registry.get_id_by_url("http://remote:8080").unwrap();
    assert!(registry.remove_remote(&mesh_id).is_some());
    assert!(registry.get_by_url("http://remote:8080").is_none());

    let local: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("http://local:8080")
            .model(ModelCard::new("m"))
            .build(),
    );
    let local_id = registry.register(local).unwrap();
    assert!(registry.remove_remote(&local_id).is_none());
    assert!(
        registry.get(&local_id).is_some(),
        "a locally-owned worker survives a remote tombstone"
    );
}

#[test]
fn register_or_replace_promotes_mesh_origin_to_local() {
    // A mesh import can win the URL before the local workflow registers it; the local claim must
    // take ownership back or a peer tombstone could delete the worker.
    let registry = WorkerRegistry::new();
    registry.on_remote_worker_state(&remote_state("peer-w1", "http://w:8080", true, vec![]));
    let id = registry.get_id_by_url("http://w:8080").unwrap();
    assert_eq!(registry.origin_of(&id), Some(WorkerOrigin::Mesh));

    let local: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("http://w:8080")
            .model(ModelCard::new("llama-3"))
            .build(),
    );
    let claimed_id = registry.register_or_replace(local);
    assert_eq!(claimed_id, id, "claim reuses the adopted id");
    assert_eq!(
        registry.origin_of(&id),
        Some(WorkerOrigin::Local),
        "local registration over a mesh import takes ownership"
    );
    assert!(
        registry.remove_remote(&id).is_none(),
        "a peer tombstone can no longer delete the claimed worker"
    );
}

fn spec_bytes(url: &str, model: &str, worker_type: WorkerType) -> Vec<u8> {
    let worker = BasicWorkerBuilder::new(url)
        .model(ModelCard::new(model))
        .worker_type(worker_type)
        .build();
    serde_json::to_vec(&worker.metadata().spec).unwrap()
}

#[test]
fn a_newer_state_on_the_imports_own_key_rebuilds_the_import_from_its_spec() {
    let registry = WorkerRegistry::new();
    let url = "http://remote:8080";
    let mut state = remote_state(
        "peer-w1",
        url,
        true,
        spec_bytes(url, "m1", WorkerType::Regular),
    );
    state.version = 3;
    registry.on_remote_worker_state(&state);
    let id = registry.get_id_by_url(url).unwrap();
    let import = registry.get(&id).unwrap();
    assert_eq!(import.model_id(), "m1");
    let built = import.revision();

    let mut replaced = remote_state(
        "peer-w1",
        url,
        true,
        spec_bytes(url, "m2", WorkerType::Decode),
    );
    replaced.version = 4;
    registry.on_remote_worker_state(&replaced);
    let rebuilt = registry.get(&id).expect("the import keeps its id");
    assert_eq!(
        rebuilt.model_id(),
        "m2",
        "the import follows the owner's new model"
    );
    assert_eq!(
        *rebuilt.worker_type(),
        WorkerType::Decode,
        "and its new role"
    );
    assert_eq!(
        registry.origin_of(&id),
        Some(WorkerOrigin::Mesh),
        "a rebuilt import is still an import"
    );
    assert!(
        rebuilt.revision() > built,
        "the rebuild went through the replacement path"
    );
    assert_eq!(
        registry.get_id_by_url(url),
        Some(id.clone()),
        "under the same id, so the owner's tombstone still resolves"
    );

    let rebuilt_at = rebuilt.revision();
    registry.on_remote_worker_state(&replaced);
    assert_eq!(
        registry.get(&id).unwrap().revision(),
        rebuilt_at,
        "a replay of the version the import has rebuilds nothing"
    );

    replaced.health = false;
    registry.on_remote_worker_state(&replaced);
    assert_eq!(
        registry.get(&id).unwrap().status(),
        WorkerStatus::NotReady,
        "an unhealthy state demotes the rebuilt import"
    );
}

#[test]
fn a_rebuild_aborts_when_the_import_was_claimed_before_the_lock() {
    let registry = WorkerRegistry::new();
    let url = "http://w:8080";
    registry.on_remote_worker_state(&remote_state("peer-w1", url, true, vec![]));
    let id = registry.get_id_by_url(url).unwrap();
    let mine: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new(url)
            .model(ModelCard::new("mine"))
            .build(),
    );
    assert_eq!(registry.register_or_replace(mine), id);

    let late: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new(url)
            .model(ModelCard::new("theirs"))
            .build(),
    );
    assert!(
        !registry.replace_inner(&id, late, None, None, Some(record(2))),
        "the replacement must abort when the worker is no longer an import"
    );
    assert_eq!(
        registry.get(&id).unwrap().model_id(),
        "mine",
        "the claimed worker keeps the operator's specification"
    );
}

#[test]
fn a_rebuild_to_a_version_the_import_already_passed_aborts_under_the_lock() {
    let registry = WorkerRegistry::new();
    let url = "http://remote:8080";
    let mut state = remote_state(
        "peer-w1",
        url,
        true,
        spec_bytes(url, "m1", WorkerType::Regular),
    );
    state.version = 3;
    registry.on_remote_worker_state(&state);
    let id = registry.get_id_by_url(url).unwrap();
    let mut newest = remote_state(
        "peer-w1",
        url,
        true,
        spec_bytes(url, "m5", WorkerType::Regular),
    );
    newest.version = 5;
    registry.on_remote_worker_state(&newest);
    assert_eq!(registry.get(&id).unwrap().model_id(), "m5");

    let late: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new(url)
            .model(ModelCard::new("m4"))
            .build(),
    );
    assert!(
        !registry.replace_inner(&id, late, None, None, Some(record(4))),
        "a publication the record already passed rebuilds nothing"
    );
    assert_eq!(
        registry.get(&id).unwrap().model_id(),
        "m5",
        "the import keeps the newer specification"
    );
    assert_eq!(
        registry
            .import_records
            .get(&id)
            .map(|built_from| built_from.version),
        Some(5),
        "and its record"
    );
}

#[test]
fn a_rebuild_that_finds_no_record_under_the_lock_aborts() {
    let registry = WorkerRegistry::new();
    let url = "http://remote:8080";
    let mut fresh = remote_state(
        "peer-w1",
        url,
        true,
        spec_bytes(url, "m3", WorkerType::Regular),
    );
    fresh.version = 3;
    registry.on_remote_worker_state(&fresh);
    let id = registry.get_id_by_url(url).unwrap();
    registry.import_records.remove(&id);

    let late: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new(url)
            .model(ModelCard::new("m2"))
            .build(),
    );
    assert!(
        !registry.replace_inner(&id, late, None, None, Some(record(2))),
        "a rebuild that finds no record under the lock must abort"
    );
    assert_eq!(
        registry.get(&id).unwrap().model_id(),
        "m3",
        "the fresh import keeps its specification"
    );
    assert!(
        registry.import_records.get(&id).is_none(),
        "the aborted rebuild wrote a record of its own"
    );
}

#[test]
fn a_newer_state_whose_spec_does_not_decode_here_keeps_the_import_as_built() {
    let registry = WorkerRegistry::new();
    let url = "http://remote:8080";
    let mut state = remote_state(
        "peer-w1",
        url,
        true,
        spec_bytes(url, "m1", WorkerType::Decode),
    );
    state.version = 1;
    registry.on_remote_worker_state(&state);
    let id = registry.get_id_by_url(url).unwrap();
    let built = registry.get(&id).unwrap().revision();

    let mut undecodable = remote_state("peer-w1", url, false, b"{not a spec".to_vec());
    undecodable.version = 2;
    registry.on_remote_worker_state(&undecodable);
    let kept = registry.get(&id).unwrap();
    assert_eq!(kept.model_id(), "m1", "the import keeps its model");
    assert_eq!(*kept.worker_type(), WorkerType::Decode, "and its role");
    assert_eq!(kept.revision(), built, "nothing was rebuilt");
    assert_eq!(
        kept.status(),
        WorkerStatus::NotReady,
        "the health hint of the undecodable state still applied"
    );
    assert_eq!(
        registry
            .import_records
            .get(&id)
            .map(|built_from| built_from.version),
        Some(2),
        "the undecodable publication's version is recorded"
    );

    let mut decodable = remote_state(
        "peer-w1",
        url,
        true,
        spec_bytes(url, "m2", WorkerType::Decode),
    );
    decodable.version = 3;
    registry.on_remote_worker_state(&decodable);
    assert_eq!(
        registry.get(&id).unwrap().model_id(),
        "m2",
        "a later publication that decodes rebuilds the import"
    );
}

#[test]
fn a_newer_state_without_a_usable_spec_rebuilds_a_minimal_import() {
    // The import is the minimal worker already (the first state this node
    // saw carried no spec): a replacement without a usable spec rebuilds it
    // all the same, so it follows the owner's new model; a minimal-to-minimal
    // rebuild loses nothing. Only an import built from a spec keeps its
    // specification (the test above).
    let registry = WorkerRegistry::new();
    let url = "http://remote:8080";
    let mut state = remote_state("peer-w1", url, true, vec![]);
    state.model_id = "m1".to_string();
    state.version = 1;
    registry.on_remote_worker_state(&state);
    let id = registry.get_id_by_url(url).unwrap();
    let import = registry.get(&id).unwrap();
    assert_eq!(import.model_id(), "m1");
    let built = import.revision();

    let mut undecodable = remote_state("peer-w1", url, true, b"{not a spec".to_vec());
    undecodable.model_id = "m2".to_string();
    undecodable.version = 2;
    registry.on_remote_worker_state(&undecodable);
    let rebuilt = registry.get(&id).expect("the import keeps its id");
    assert_eq!(
        rebuilt.model_id(),
        "m2",
        "a minimal import follows the owner's new model past a spec it cannot decode"
    );
    assert!(
        rebuilt.revision() > built,
        "the rebuild went through the replacement path"
    );
    assert_eq!(
        registry.origin_of(&id),
        Some(WorkerOrigin::Mesh),
        "a rebuilt import is still an import"
    );
    assert!(
        registry.get_by_model("m1").is_empty(),
        "the old model no longer routes to it"
    );
    assert_eq!(registry.get_by_model("m2").len(), 1, "the new one does");
    assert_eq!(
        registry
            .import_records
            .get(&id)
            .map(|built_from| (built_from.version, built_from.from_spec)),
        Some((2, false)),
        "the record says minimal, at the new version"
    );

    let mut absent = remote_state("peer-w1", url, true, vec![]);
    absent.model_id = "m3".to_string();
    absent.version = 3;
    registry.on_remote_worker_state(&absent);
    assert_eq!(
        registry.get(&id).unwrap().model_id(),
        "m3",
        "and past a publication with no spec at all"
    );
}

#[test]
fn a_state_from_another_key_for_an_imports_address_stays_a_health_hint() {
    let registry = WorkerRegistry::new();
    let url = "http://remote:8080";
    let mut state = remote_state(
        "peer-w1",
        url,
        true,
        spec_bytes(url, "m1", WorkerType::Regular),
    );
    state.version = 1;
    registry.on_remote_worker_state(&state);
    let id = registry.get_id_by_url(url).unwrap();
    let built = registry.get(&id).unwrap().revision();

    let mut other = remote_state(
        "peer-w2",
        url,
        false,
        spec_bytes(url, "m2", WorkerType::Decode),
    );
    other.version = 9;
    registry.on_remote_worker_state(&other);
    let import = registry.get(&id).expect("the import stays");
    assert_eq!(import.model_id(), "m1", "another key's spec is not applied");
    assert_eq!(import.revision(), built, "and nothing was rebuilt");
    assert_eq!(
        import.status(),
        WorkerStatus::NotReady,
        "its health hint applied, as before"
    );
}

#[test]
fn remove_inner_aborts_when_origin_changed_before_lock() {
    let registry = WorkerRegistry::new();
    let local: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("http://w:8080")
            .model(ModelCard::new("m"))
            .build(),
    );
    let id = registry.register(local).unwrap();

    assert!(
        registry
            .remove_inner(&id, Some(WorkerOrigin::Mesh), None, false)
            .is_none(),
        "removal must abort when the origin no longer matches"
    );
    assert!(
        registry.get(&id).is_some(),
        "the claimed worker survives the racing tombstone"
    );
}

#[test]
fn origin_survives_replace_and_clears_on_remove() {
    let registry = WorkerRegistry::new();
    let worker: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("http://w:8080")
            .model(ModelCard::new("m"))
            .build(),
    );
    let id = registry.register(worker).unwrap();

    let replacement: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("http://w:8080")
            .model(ModelCard::new("m2"))
            .build(),
    );
    assert!(registry.replace(&id, replacement));
    assert_eq!(
        registry.origin_of(&id),
        Some(WorkerOrigin::Local),
        "replace keeps the same id, so origin is untouched"
    );

    registry.remove(&id);
    assert_eq!(registry.origin_of(&id), None, "remove clears the origin");
}

#[test]
fn test_model_index_fast_lookup() {
    let registry = WorkerRegistry::new();

    let mut labels1 = HashMap::new();
    labels1.insert("model_id".to_string(), "llama-3".to_string());
    let worker1: Box<dyn Worker> = Box::new(
        BasicWorkerBuilder::new("http://worker1:8080")
            .worker_type(WorkerType::Regular)
            .labels(labels1)
            .circuit_breaker_config(CircuitBreakerConfig::default())
            .api_key("test_api_key")
            .build(),
    );

    let mut labels2 = HashMap::new();
    labels2.insert("model_id".to_string(), "llama-3".to_string());
    let worker2: Box<dyn Worker> = Box::new(
        BasicWorkerBuilder::new("http://worker2:8080")
            .worker_type(WorkerType::Regular)
            .labels(labels2)
            .circuit_breaker_config(CircuitBreakerConfig::default())
            .api_key("test_api_key")
            .build(),
    );

    let mut labels3 = HashMap::new();
    labels3.insert("model_id".to_string(), "gpt-4".to_string());
    let worker3: Box<dyn Worker> = Box::new(
        BasicWorkerBuilder::new("http://worker3:8080")
            .worker_type(WorkerType::Regular)
            .labels(labels3)
            .circuit_breaker_config(CircuitBreakerConfig::default())
            .api_key("test_api_key")
            .build(),
    );

    registry.register(Arc::from(worker1)).unwrap();
    registry.register(Arc::from(worker2)).unwrap();
    registry.register(Arc::from(worker3)).unwrap();

    let llama_workers = registry.get_by_model("llama-3");
    assert_eq!(llama_workers.len(), 2);
    let urls: Vec<String> = llama_workers.iter().map(|w| w.url().to_string()).collect();
    assert!(urls.contains(&"http://worker1:8080".to_string()));
    assert!(urls.contains(&"http://worker2:8080".to_string()));

    let gpt_workers = registry.get_by_model("gpt-4");
    assert_eq!(gpt_workers.len(), 1);
    assert_eq!(gpt_workers[0].url(), "http://worker3:8080");

    let unknown_workers = registry.get_by_model("unknown-model");
    assert_eq!(unknown_workers.len(), 0);

    registry.remove_by_url("http://worker1:8080");
    let llama_workers_after = registry.get_by_model("llama-3");
    assert_eq!(llama_workers_after.len(), 1);
    assert_eq!(llama_workers_after[0].url(), "http://worker2:8080");
}

#[test]
fn the_model_index_keeps_a_fixed_shard_count() {
    use dashmap::Map as _;

    let registry = WorkerRegistry::new();
    assert_eq!(
        registry.model_index._shard_count(),
        16,
        "the model index's shard count follows the CPUs"
    );
}

#[test]
fn the_retry_override_map_keeps_a_fixed_shard_count() {
    use dashmap::Map as _;

    let registry = WorkerRegistry::new();
    assert_eq!(
        registry.model_retry_configs._shard_count(),
        16,
        "the retry override map's shard count follows the CPUs"
    );
}

#[test]
fn the_capped_shard_amount_follows_the_default_up_to_16() {
    for (cpus, shards) in [(1, 4), (2, 8), (3, 16), (4, 16), (64, 16)] {
        let parallelism = NonZeroUsize::new(cpus).unwrap();
        assert_eq!(capped_shard_amount(parallelism), shards, "{cpus} CPUs");
    }
}

#[test]
fn the_maps_no_request_reads_cap_the_default_shard_count() {
    use dashmap::Map as _;

    let capped = DashMap::<u8, u8>::new()._shard_count().min(16);
    let registry = WorkerRegistry::new();
    for (map, shards) in [
        ("model_overloaded", registry.model_overloaded._shard_count()),
        ("model_imports", registry.model_imports._shard_count()),
        (
            "connection_workers",
            registry.connection_workers._shard_count(),
        ),
        (
            "worker_mutation_locks",
            registry.worker_mutation_locks._shard_count(),
        ),
        ("worker_origins", registry.worker_origins._shard_count()),
        ("import_records", registry.import_records._shard_count()),
    ] {
        assert_eq!(shards, capped, "the shard count of {map}");
    }
}

#[test]
fn test_transition_status_emits_event_and_changes_status() {
    let registry = WorkerRegistry::new();
    let mut rx = registry.subscribe_events();

    let worker: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("http://w1:8080")
            .worker_type(WorkerType::Regular)
            .health_config(no_health_check())
            .build(),
    );
    let worker_id = registry.register(worker.clone()).unwrap();
    let _ = rx.try_recv().unwrap();

    let result = registry.transition_status(&worker_id, WorkerStatus::NotReady);
    assert_eq!(result, Some((WorkerStatus::Ready, WorkerStatus::NotReady)));
    assert_eq!(worker.status(), WorkerStatus::NotReady);

    let event = rx.try_recv().unwrap();
    match event {
        WorkerEvent::StatusChanged {
            old_status,
            new_status,
            ..
        } => {
            assert_eq!(old_status, WorkerStatus::Ready);
            assert_eq!(new_status, WorkerStatus::NotReady);
        }
        other => panic!("Expected StatusChanged, got {other:?}"),
    }
}

#[test]
fn test_transition_status_no_op_when_status_unchanged() {
    let registry = WorkerRegistry::new();
    let mut rx = registry.subscribe_events();

    let worker: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("http://w1:8080")
            .worker_type(WorkerType::Regular)
            .health_config(no_health_check())
            .build(),
    );
    let worker_id = registry.register(worker).unwrap();
    let _ = rx.try_recv().unwrap();

    assert_eq!(
        registry.transition_status(&worker_id, WorkerStatus::Ready),
        None
    );
    assert!(rx.try_recv().is_err(), "no event should be emitted");
}

#[test]
fn test_transition_status_returns_none_for_missing_worker() {
    let registry = WorkerRegistry::new();
    let missing = WorkerId::from_string("nonexistent".to_string());
    assert_eq!(
        registry.transition_status(&missing, WorkerStatus::Ready),
        None
    );
}

#[test]
fn test_get_id_by_url_returns_id_for_registered_worker() {
    let registry = WorkerRegistry::new();
    let worker: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("http://w-by-url:8080")
            .worker_type(WorkerType::Regular)
            .health_config(no_health_check())
            .build(),
    );
    let worker_id = registry.register(worker).unwrap();
    assert_eq!(
        registry.get_id_by_url("http://w-by-url:8080"),
        Some(worker_id)
    );
}

#[test]
fn test_get_id_by_url_returns_none_for_unknown_url() {
    let registry = WorkerRegistry::new();
    assert!(registry.get_id_by_url("http://missing:8080").is_none());
}

#[test]
fn test_url_lookup_canonicalizes_bare_host_port_to_http_form() {
    let registry = WorkerRegistry::new();
    let worker: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("http://canon:8080")
            .worker_type(WorkerType::Regular)
            .health_config(no_health_check())
            .build(),
    );
    let worker_id = registry.register(worker).unwrap();

    assert_eq!(registry.get_id_by_url("canon:8080"), Some(worker_id));
    assert!(registry.get_by_url("canon:8080").is_some());
}

#[test]
fn test_url_lookup_canonicalizes_bare_host_port_to_grpc_form() {
    let registry = WorkerRegistry::new();
    let worker: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("grpc://canon-grpc:8080")
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Grpc)
            .health_config(no_health_check())
            .build(),
    );
    let worker_id = registry.register(worker).unwrap();

    assert_eq!(registry.get_id_by_url("canon-grpc:8080"), Some(worker_id));
    assert!(registry.get_by_url("canon-grpc:8080").is_some());
}

#[test]
fn test_remove_by_url_canonicalizes_bare_host_port() {
    let registry = WorkerRegistry::new();
    let worker: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("http://to-remove:8080")
            .worker_type(WorkerType::Regular)
            .health_config(no_health_check())
            .build(),
    );
    let worker_id = registry.register(worker).unwrap();

    assert!(registry.remove_by_url("to-remove:8080").is_some());
    assert!(registry.get(&worker_id).is_none());
    assert!(registry.get_by_url("http://to-remove:8080").is_none());
}

#[test]
fn test_url_lookup_does_not_cross_match_explicit_schemes() {
    let registry = WorkerRegistry::new();
    let worker: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("http://strict:8080")
            .worker_type(WorkerType::Regular)
            .health_config(no_health_check())
            .build(),
    );
    registry.register(worker).unwrap();

    assert!(registry.get_by_url("grpc://strict:8080").is_none());
    assert!(registry.get_id_by_url("grpcs://strict:8080").is_none());
}

#[test]
fn test_url_lookup_returns_none_for_bare_host_port_with_no_match() {
    let registry = WorkerRegistry::new();
    assert!(registry.get_by_url("nothing:8080").is_none());
    assert!(registry.get_id_by_url("nothing:8080").is_none());
    assert!(registry.remove_by_url("nothing:8080").is_none());
}

/// `create_worker` reserves an id against the bare URL before `normalize_url` runs, so the registry
/// briefly holds a reservation with no live worker that lookups must skip.
#[test]
fn test_url_lookup_skips_orphan_reservation_for_bare_host_port() {
    let registry = WorkerRegistry::new();
    let _reserved = registry.reserve_id_for_url("orphan:8080");

    let worker: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("grpc://orphan:8080")
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Grpc)
            .health_config(no_health_check())
            .build(),
    );
    let live_id = registry.register(worker).unwrap();

    assert_eq!(registry.get_id_by_url("orphan:8080"), Some(live_id.clone()));
    assert!(registry
        .get_by_url("orphan:8080")
        .is_some_and(|w| w.url() == "grpc://orphan:8080"));
    assert!(registry.remove_by_url("orphan:8080").is_some());
    assert!(registry.get(&live_id).is_none());
}

#[test]
fn test_url_lookup_returns_none_when_only_reservation_exists() {
    let registry = WorkerRegistry::new();
    registry.reserve_id_for_url("pending:8080");
    assert!(registry.get_by_url("pending:8080").is_none());
    assert!(registry.get_id_by_url("pending:8080").is_none());
    assert!(registry.remove_by_url("pending:8080").is_none());
}

#[test]
fn test_transition_to_draining_emits_status_changed_event() {
    let registry = WorkerRegistry::new();
    let mut rx = registry.subscribe_events();

    let worker: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("http://w-drain:8080")
            .worker_type(WorkerType::Regular)
            .health_config(no_health_check())
            .build(),
    );
    let worker_id = registry.register(worker.clone()).unwrap();
    let _ = rx.try_recv().unwrap();

    let result = registry.transition_status(&worker_id, WorkerStatus::Draining);
    assert_eq!(result, Some((WorkerStatus::Ready, WorkerStatus::Draining)));
    assert_eq!(worker.status(), WorkerStatus::Draining);

    match rx.try_recv().unwrap() {
        WorkerEvent::StatusChanged {
            old_status,
            new_status,
            ..
        } => {
            assert_eq!(old_status, WorkerStatus::Ready);
            assert_eq!(new_status, WorkerStatus::Draining);
        }
        other => panic!("expected StatusChanged, got {other:?}"),
    }
}

#[test]
fn every_status_edge_lands_as_one_write_and_one_event_through_any_path() {
    use WorkerStatus::{Draining, Failed, NotReady, Pending, Ready};
    const STATUSES: [WorkerStatus; 5] = [Pending, Ready, NotReady, Failed, Draining];

    #[derive(Clone, Copy, Debug)]
    enum Path {
        Plain,
        IfRevision,
        Probe,
    }

    fn fresh() -> (
        WorkerRegistry,
        broadcast::Receiver<WorkerEvent>,
        Arc<dyn Worker>,
        WorkerId,
    ) {
        let registry = WorkerRegistry::new();
        let mut rx = registry.subscribe_events();
        let worker: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("http://w1:8080")
                .worker_type(WorkerType::Regular)
                .health_config(no_health_check())
                .build(),
        );
        let worker_id = registry.register(worker.clone()).unwrap();
        assert!(matches!(rx.try_recv(), Ok(WorkerEvent::Registered { .. })));
        (registry, rx, worker, worker_id)
    }

    fn write(
        registry: &WorkerRegistry,
        path: Path,
        worker_id: &WorkerId,
        revision: u64,
        to: WorkerStatus,
    ) -> Option<(WorkerStatus, WorkerStatus)> {
        match path {
            Path::Plain => registry.transition_status(worker_id, to),
            Path::IfRevision => registry.transition_status_if_revision(worker_id, revision, to),
            Path::Probe => {
                let (tag, transition) = registry
                    .apply_if_revision(worker_id, revision, |_| ("probe", Some(to)))
                    .expect("the worker is there and current");
                assert_eq!(tag, "probe", "the probe's own result comes back");
                transition
            }
        }
    }

    for path in [Path::Plain, Path::IfRevision, Path::Probe] {
        for from in STATUSES {
            for to in STATUSES {
                let (registry, mut rx, worker, worker_id) = fresh();
                worker.set_status(from);
                let case = format!("{path:?} {from:?} -> {to:?}");

                let transition = write(&registry, path, &worker_id, worker.revision(), to);

                assert_eq!(worker.status(), to, "{case}: the status is written");
                if from == to {
                    assert_eq!(transition, None, "{case}: the same status is no transition");
                    assert!(rx.try_recv().is_err(), "{case}: and no event");
                    continue;
                }
                assert_eq!(transition, Some((from, to)), "{case}");
                match rx.try_recv() {
                    Ok(WorkerEvent::StatusChanged {
                        worker_id: id,
                        old_status,
                        new_status,
                        ..
                    }) => {
                        assert_eq!(id, worker_id, "{case}");
                        assert_eq!(
                            (old_status, new_status),
                            (from, to),
                            "{case}: the event names the edge"
                        );
                    }
                    other => panic!("{case}: expected one StatusChanged, got {other:?}"),
                }
                assert!(rx.try_recv().is_err(), "{case}: exactly one event");
            }
        }
    }

    {
        let (registry, mut rx, worker, worker_id) = fresh();
        let before = worker.status();
        let outcome = registry.apply_if_revision(&worker_id, worker.revision(), |_| (7, None));
        assert_eq!(outcome, Some((7, None)));
        assert_eq!(worker.status(), before);
        assert!(rx.try_recv().is_err());
    }

    {
        let (registry, mut rx, worker, worker_id) = fresh();
        let before = worker.status();
        let stale = worker.revision().wrapping_add(1);
        assert_eq!(
            registry.transition_status_if_revision(&worker_id, stale, Failed),
            None
        );
        let ran = std::cell::Cell::new(false);
        let outcome = registry.apply_if_revision(&worker_id, stale, |_| {
            ran.set(true);
            ((), Some(Failed))
        });
        assert_eq!(outcome, None);
        assert!(!ran.get(), "a stale probe's closure does not run");
        assert_eq!(worker.status(), before, "no write");
        assert!(rx.try_recv().is_err(), "no event");
    }

    {
        let (registry, mut rx, worker, worker_id) = fresh();
        let revision = worker.revision();
        assert!(registry.remove(&worker_id).is_some());
        assert!(matches!(rx.try_recv(), Ok(WorkerEvent::Removed { .. })));
        assert_eq!(registry.transition_status(&worker_id, Failed), None);
        assert_eq!(
            registry.transition_status_if_revision(&worker_id, revision, Failed),
            None
        );
        assert_eq!(
            registry.apply_if_revision(&worker_id, revision, |_| ((), Some(Failed))),
            None
        );
        assert!(rx.try_recv().is_err(), "a worker that is gone: no event");
    }

    for from in STATUSES {
        let (registry, mut rx, worker, worker_id) = fresh();
        worker.set_status(from);
        let removed = registry.remove(&worker_id).expect("registered");
        assert!(Arc::ptr_eq(&removed, &worker));
        let after = if from == Ready { NotReady } else { from };
        assert_eq!(
            worker.status(),
            after,
            "removal from {from:?}: Ready alone is demoted"
        );
        match rx.try_recv() {
            Ok(WorkerEvent::Removed { worker_id: id, .. }) => assert_eq!(id, worker_id),
            other => panic!("removal from {from:?}: expected Removed alone, got {other:?}"),
        }
        assert!(
            rx.try_recv().is_err(),
            "removal from {from:?}: no StatusChanged beside Removed"
        );
    }
}

#[test]
fn test_transition_status_if_revision_rejects_stale_transition() {
    let registry = WorkerRegistry::new();

    let worker: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("http://w1:8080")
            .worker_type(WorkerType::Regular)
            .health_config(no_health_check())
            .build(),
    );
    let worker_id = registry.register(worker.clone()).unwrap();
    let stale_revision = worker.revision();

    let replacement: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("http://w1:8080")
            .worker_type(WorkerType::Regular)
            .health_config(no_health_check())
            .priority(99)
            .build(),
    );
    assert!(registry.replace(&worker_id, replacement));

    assert_eq!(
        registry.transition_status_if_revision(&worker_id, stale_revision, WorkerStatus::NotReady),
        None
    );

    let current = registry.get(&worker_id).unwrap();
    assert_eq!(current.status(), WorkerStatus::Ready);
    assert_eq!(current.priority(), 99);
    assert_eq!(current.revision(), stale_revision + 1);
}

#[test]
fn test_promotion_back_to_ready_closes_the_circuit_breaker() {
    let registry = WorkerRegistry::new();
    let worker: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("http://w1:8080")
            .worker_type(WorkerType::Regular)
            .health_config(no_health_check())
            .circuit_breaker_config(CircuitBreakerConfig::default())
            .build(),
    );
    let worker_id = registry.register(worker.clone()).unwrap();
    let revision = worker.revision();
    assert!(registry
        .transition_status_if_revision(&worker_id, revision, WorkerStatus::NotReady)
        .is_some());
    for _ in 0..CircuitBreakerConfig::DEFAULT.failure_threshold {
        worker.record_circuit_breaker_outcome(false);
    }
    assert!(!worker.circuit_breaker_can_execute());

    assert!(registry
        .transition_status_if_revision(&worker_id, revision, WorkerStatus::Ready)
        .is_some());
    assert!(
        worker.circuit_breaker_can_execute(),
        "a worker that returns starts with a closed breaker"
    );
}

#[test]
fn test_multi_model_worker_is_indexed_for_each_model() {
    let registry = WorkerRegistry::new();

    let worker: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("https://api.openai.com")
            .worker_type(WorkerType::Regular)
            .models(vec![
                ModelCard::new("gpt-4o"),
                ModelCard::new("text-embedding-3-large"),
            ])
            .circuit_breaker_config(CircuitBreakerConfig::default())
            .build(),
    );

    let worker_id = registry.register(worker).unwrap();

    assert!(registry.get(&worker_id).is_some());
    assert_eq!(registry.get_by_model("gpt-4o").len(), 1);
    assert_eq!(registry.get_by_model("text-embedding-3-large").len(), 1);
    assert_eq!(
        registry.get_by_model("gpt-4o")[0].url(),
        "https://api.openai.com"
    );
    assert_eq!(
        registry.get_by_model("text-embedding-3-large")[0].url(),
        "https://api.openai.com"
    );

    let mut models = registry.get_models();
    models.sort();
    assert_eq!(
        models,
        vec!["gpt-4o".to_string(), "text-embedding-3-large".to_string()]
    );

    let stats = registry.stats();
    assert_eq!(stats.total_workers, 1);
    assert_eq!(stats.total_models, 2);
}

#[test]
fn test_model_alias_resolves_to_canonical_model() {
    let registry = WorkerRegistry::new();
    let aliased = worker_with_model_aliases(
        "http://aliased:8080",
        "GLM-5.2",
        &["GLM-5.2-Coding"],
        WorkerType::Prefill,
    );
    let canonical_only =
        worker_with_model_aliases("http://canonical:8080", "GLM-5.2", &[], WorkerType::Decode);

    registry.register(aliased).unwrap();
    registry.register(canonical_only).unwrap();

    let canonical_workers = registry.get_by_model("GLM-5.2");
    assert_eq!(canonical_workers.len(), 2);
    let alias_workers = registry.get_by_model("GLM-5.2-Coding");
    assert_eq!(alias_workers.len(), 2);
    assert_eq!(
        registry
            .get_workers_filtered(
                Some("GLM-5.2-Coding"),
                Some(WorkerType::Prefill),
                None,
                None,
                false,
            )
            .len(),
        1
    );
    assert_eq!(
        registry
            .get_workers_filtered(
                Some("GLM-5.2-Coding"),
                Some(WorkerType::Decode),
                None,
                None,
                false,
            )
            .len(),
        1
    );

    assert_eq!(
        registry.resolve_model_alias("GLM-5.2-Coding").as_deref(),
        Some("GLM-5.2")
    );
    assert!(registry.resolve_model_alias("GLM-5.2").is_none());
    assert!(registry.get_by_model("glm-5.2-coding").is_empty());
    assert_eq!(registry.get_models(), vec!["GLM-5.2"]);
    assert_eq!(registry.stats().total_models, 1);
}

#[test]
fn the_model_count_is_kept_where_a_model_enters_and_leaves_the_index() {
    use std::sync::mpsc;

    let registry = WorkerRegistry::new();
    let regular =
        |url: &str, model: &str| worker_with_model_aliases(url, model, &[], WorkerType::Regular);
    let counts = || (registry.indexed_model_count(), registry.get_models().len());

    let first = registry
        .register(regular("http://llama-1:8080", "llama"))
        .unwrap();
    let second = registry
        .register(regular("http://llama-2:8080", "llama"))
        .unwrap();
    assert_eq!(counts(), (1, 1));
    let third = registry
        .register(regular("http://qwen:8080", "qwen"))
        .unwrap();
    assert_eq!(counts(), (2, 2));

    registry.remove(&first).unwrap();
    assert_eq!(counts(), (2, 2));
    registry.remove(&second).unwrap();
    assert_eq!(counts(), (1, 1));

    registry
        .model_index
        .insert("llama".to_string(), Arc::clone(&registry.empty_generation));
    assert_eq!(counts(), (1, 1));
    registry
        .register(regular("http://llama-3:8080", "llama"))
        .unwrap();
    assert_eq!(counts(), (2, 2));
    assert_eq!(registry.stats().total_models, 2);

    let writing = registry.model_index.get_mut("qwen").unwrap();
    let (said, heard) = mpsc::channel();
    std::thread::scope(|scope| {
        scope.spawn(|| said.send(registry.indexed_model_count()));
        let read = heard.recv_timeout(std::time::Duration::from_secs(5));
        drop(writing);
        assert_eq!(read, Ok(2), "the count waits for no writer of the index");
    });

    registry.remove(&third).unwrap();
    assert_eq!(counts(), (1, 1));
}

#[test]
fn test_model_alias_tracks_shared_workers_through_removal() {
    let registry = WorkerRegistry::new();
    let first = worker_with_model_aliases(
        "http://first:8080",
        "GLM-5.2",
        &["GLM-5.2-Coding"],
        WorkerType::Prefill,
    );
    let second = worker_with_model_aliases(
        "http://second:8080",
        "GLM-5.2",
        &["GLM-5.2-Coding"],
        WorkerType::Decode,
    );
    let first_id = registry.register(first).unwrap();
    let second_id = registry.register(second).unwrap();

    assert_eq!(registry.get_by_model("GLM-5.2-Coding").len(), 2);
    registry.remove(&first_id).unwrap();
    let remaining = registry.get_by_model("GLM-5.2-Coding");
    assert_eq!(remaining.len(), 1);
    assert_eq!(remaining[0].url(), "http://second:8080");

    registry.remove(&second_id).unwrap();
    assert!(registry.get_by_model("GLM-5.2-Coding").is_empty());
    assert!(registry.resolve_model_alias("GLM-5.2-Coding").is_none());
}

#[test]
fn test_model_alias_replace_refreshes_kept_and_changed_aliases() {
    let registry = WorkerRegistry::new();
    let original: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("http://worker:8080")
            .model(ModelCard::new("GLM-5.2").with_alias("old"))
            .build(),
    );
    let worker_id = registry.register(original).unwrap();
    let replacement: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("http://worker:8080")
            .model(ModelCard::new("GLM-5.2").with_alias("new"))
            .build(),
    );

    assert!(registry.replace(&worker_id, replacement));

    assert!(registry.get_by_model("old").is_empty());
    assert_eq!(registry.get_by_model("new").len(), 1);
}

#[test]
fn test_contains_model_accepts_canonical_id_and_alias() {
    let registry = WorkerRegistry::new();
    let worker = worker_with_model_aliases(
        "http://worker:8080",
        "GLM-5.2",
        &["GLM-5.2-Coding"],
        WorkerType::Regular,
    );
    let worker_id = registry.register(worker).unwrap();

    assert!(registry.contains_model("GLM-5.2"));
    assert!(registry.contains_model("GLM-5.2-Coding"));
    assert!(!registry.contains_model("GLM-5.2-Unknown"));
    assert!(!registry.contains_model(UNKNOWN_MODEL_ID));

    assert!(registry.remove(&worker_id).is_some());
    assert!(!registry.contains_model("GLM-5.2"));
    assert!(!registry.contains_model("GLM-5.2-Coding"));
}

#[test]
fn metric_model_label_is_the_served_id_or_other() {
    let registry = WorkerRegistry::new();
    assert_eq!(registry.metric_model_label("ghost-1"), "other");

    let worker = worker_with_model_aliases(
        "http://worker:8080",
        "GLM-5.2",
        &["GLM-5.2-Coding"],
        WorkerType::Regular,
    );
    let worker_id = registry.register(worker).unwrap();
    assert_eq!(registry.metric_model_label("GLM-5.2"), "GLM-5.2");
    assert_eq!(
        registry.metric_model_label("GLM-5.2-Coding"),
        "GLM-5.2-Coding"
    );
    assert_eq!(
        registry.metric_model_label("ghost-1"),
        metrics_labels::MODEL_OTHER
    );
    assert_eq!(
        registry.metric_model_label(UNKNOWN_MODEL_ID),
        UNKNOWN_MODEL_ID
    );

    assert!(registry.remove(&worker_id).is_some());
    assert_eq!(registry.metric_model_label("GLM-5.2"), "other");
}

#[test]
fn test_model_alias_is_handed_over_when_its_owner_leaves() {
    // `add_model_alias` keeps the first claimant, so removing it must hand the alias to the second
    // model that still advertises it.
    let registry = WorkerRegistry::new();
    let owner = worker_with_model_aliases(
        "http://owner:8080",
        "GLM-5.2",
        &["shared-alias"],
        WorkerType::Regular,
    );
    let loser = worker_with_model_aliases(
        "http://loser:8080",
        "Qwen3",
        &["shared-alias"],
        WorkerType::Regular,
    );
    let owner_id = registry.register(owner).unwrap();
    registry.register(loser).unwrap();

    assert_eq!(
        registry.resolve_model_alias("shared-alias").as_deref(),
        Some("GLM-5.2")
    );

    assert!(registry.remove(&owner_id).is_some());

    assert_eq!(
        registry.resolve_model_alias("shared-alias").as_deref(),
        Some("Qwen3"),
        "alias must move to the remaining model that declares it"
    );
    let workers = registry.get_by_model("shared-alias");
    assert_eq!(workers.len(), 1);
    assert_eq!(workers[0].url(), "http://loser:8080");
}

#[test]
fn test_model_alias_never_shadows_a_registered_model_id() {
    let registry = WorkerRegistry::new();
    let canonical =
        worker_with_model_aliases("http://canonical:8080", "GLM-5.2", &[], WorkerType::Regular);
    let colliding = worker_with_model_aliases(
        "http://colliding:8080",
        "Qwen3",
        &["GLM-5.2"],
        WorkerType::Regular,
    );
    let canonical_id = registry.register(canonical).unwrap();
    registry.register(colliding).unwrap();

    assert!(registry.resolve_model_alias("GLM-5.2").is_none());
    assert!(registry.remove(&canonical_id).is_some());
    assert!(registry.resolve_model_alias("GLM-5.2").is_none());
    assert!(registry.get_by_model("GLM-5.2").is_empty());
}

#[test]
fn test_registered_model_id_evicts_a_colliding_alias() {
    let registry = WorkerRegistry::new();
    let colliding = worker_with_model_aliases(
        "http://colliding:8080",
        "Qwen3",
        &["GLM-5.2"],
        WorkerType::Regular,
    );
    registry.register(colliding).unwrap();
    assert_eq!(
        registry.resolve_model_alias("GLM-5.2").as_deref(),
        Some("Qwen3")
    );

    let canonical =
        worker_with_model_aliases("http://canonical:8080", "GLM-5.2", &[], WorkerType::Regular);
    let canonical_id = registry.register(canonical).unwrap();

    assert!(registry.resolve_model_alias("GLM-5.2").is_none());
    assert_eq!(registry.get_by_model("GLM-5.2").len(), 1);
    assert_eq!(
        registry.get_by_model("GLM-5.2")[0].url(),
        "http://canonical:8080"
    );

    assert!(registry.remove(&canonical_id).is_some());
    assert!(registry.get_by_model("GLM-5.2").is_empty());
}

fn replacement_pair() -> (Arc<dyn Worker>, Arc<dyn Worker>) {
    let first: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("https://api.openai.com")
            .worker_type(WorkerType::Regular)
            .models(vec![ModelCard::new("gpt-4o")])
            .circuit_breaker_config(CircuitBreakerConfig::default())
            .build(),
    );
    let second: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("https://api.openai.com")
            .worker_type(WorkerType::Regular)
            .models(vec![ModelCard::new("o3"), ModelCard::new("o4-mini")])
            .circuit_breaker_config(CircuitBreakerConfig::default())
            .build(),
    );
    (first, second)
}

#[test]
fn test_replace_same_url_refreshes_all_model_indexes() {
    let registry = WorkerRegistry::new();

    let (first, second) = replacement_pair();

    let first_id = registry.register(first).unwrap();

    assert!(registry.register(second.clone()).is_none());

    assert!(registry.replace(&first_id, second));

    assert_eq!(registry.len(), 1);
    assert!(registry.get_by_model("gpt-4o").is_empty());
    assert_eq!(registry.get_by_model("o3").len(), 1);
    assert_eq!(registry.get_by_model("o4-mini").len(), 1);
    assert_eq!(registry.get_by_type(WorkerType::Regular).len(), 1);
    assert_eq!(registry.get_by_connection(ConnectionMode::Http).len(), 1);

    let mut models = registry.get_models();
    models.sort();
    assert_eq!(models, vec!["o3".to_string(), "o4-mini".to_string()]);
}

#[test]
fn test_register_or_replace_upsert() {
    let registry = WorkerRegistry::new();

    let (first, second) = replacement_pair();

    let first_id = registry.register_or_replace(first);
    let second_id = registry.register_or_replace(second);

    assert_eq!(first_id, second_id);
    assert_eq!(registry.len(), 1);
    assert!(registry.get_by_model("gpt-4o").is_empty());
    assert_eq!(registry.get_by_model("o3").len(), 1);
    assert_eq!(registry.get_by_model("o4-mini").len(), 1);
}

#[test]
fn test_builder_status_override_on_replace() {
    let registry = WorkerRegistry::new();

    let first: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("http://worker:8080")
            .worker_type(WorkerType::Regular)
            .model(ModelCard::new("llama-3"))
            .build(),
    );
    assert_eq!(first.status(), WorkerStatus::Pending);
    first.set_status(WorkerStatus::Ready);

    let first_id = registry.register(first.clone()).unwrap();
    assert_eq!(
        registry.get(&first_id).unwrap().status(),
        WorkerStatus::Ready
    );

    let preserved_status = first.status();
    let second: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("http://worker:8080")
            .worker_type(WorkerType::Regular)
            .model(ModelCard::new("llama-3"))
            .priority(99)
            .status(preserved_status)
            .build(),
    );
    assert_eq!(
        second.status(),
        WorkerStatus::Ready,
        "builder must honor explicit status override"
    );

    assert!(registry.replace(&first_id, second));

    let after = registry.get(&first_id).unwrap();
    assert_eq!(after.status(), WorkerStatus::Ready);
    assert_eq!(after.priority(), 99, "new priority should be applied");
}

#[test]
fn test_replace_preserves_runtime_state_and_circuit_breaker() {
    let registry = WorkerRegistry::new();

    let first: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("http://worker:8080")
            .worker_type(WorkerType::Regular)
            .health_config(no_health_check())
            .build(),
    );
    let first_id = registry.register(first.clone()).unwrap();
    let initial_revision = first.revision();

    first.set_status(WorkerStatus::NotReady);
    first.increment_processed();
    let load_guard = WorkerLoadGuard::with_key(first.clone(), Some("sticky-key"));

    for _ in 0..CircuitBreakerConfig::DEFAULT.failure_threshold {
        first.record_outcome(503);
    }
    assert_eq!(first.circuit_breaker_state(), CircuitState::Open);

    let replacement: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("http://worker:8080")
            .worker_type(WorkerType::Regular)
            .health_config(no_health_check())
            .priority(99)
            .build(),
    );
    assert!(registry.replace(&first_id, replacement));

    let current = registry.get(&first_id).unwrap();
    assert_eq!(current.priority(), 99);
    assert_eq!(current.status(), WorkerStatus::NotReady);
    assert_eq!(current.load(), 1);
    assert_eq!(current.routing_key_load(), 1);
    assert_eq!(current.processed_requests(), 1);
    assert_eq!(current.circuit_breaker_state(), CircuitState::Open);
    assert_eq!(current.revision(), initial_revision + 1);

    first.increment_processed();
    assert_eq!(current.processed_requests(), 2);

    drop(load_guard);
    assert_eq!(current.load(), 0);
    assert_eq!(current.routing_key_load(), 0);
}

fn probe_counts(worker: &Arc<dyn Worker>) -> (usize, usize, usize) {
    let state = worker.runtime_state().expect("a running state");
    let passes = state.consecutive_successes_increment() - 1;
    if passes == 0 {
        state.consecutive_successes_reset();
    }
    (
        state.consecutive_failures(),
        passes,
        state.total_pending_probes(),
    )
}

fn a_ready_worker_and_its_replacement(
    registry: &WorkerRegistry,
) -> (WorkerId, Arc<dyn Worker>, Arc<dyn Worker>) {
    let (first, second) = replacement_pair();
    let id = registry.register_or_replace(Arc::clone(&first));
    first.set_status(WorkerStatus::Ready);
    let state = first.runtime_state().expect("a running state");
    state.consecutive_failures_increment();
    state.consecutive_successes_increment();
    state.total_pending_probes_increment();
    (id, first, second)
}

#[test]
fn a_registration_starting_anew_reads_pending_with_its_probes_counted_anew() {
    let registry = WorkerRegistry::new();
    let (id, first, second) = a_ready_worker_and_its_replacement(&registry);
    let in_flight = WorkerLoadGuard::with_key(Arc::clone(&first), None);
    let mut events = registry.subscribe_events();

    let upserted = registry.register_or_replace_starting_anew(Arc::clone(&second), false);

    assert_eq!(upserted, id);
    let current = registry.get(&id).expect("the replacement stands");
    assert!(Arc::ptr_eq(&current, &second));
    assert_eq!(current.status(), WorkerStatus::Pending);
    assert_eq!(probe_counts(&current), (0, 0, 0));
    assert_eq!(current.load(), 1, "the request in flight");
    let mut told = Vec::new();
    while let Ok(event) = events.try_recv() {
        told.push(match event {
            WorkerEvent::Registered { .. } => "registered",
            WorkerEvent::Replaced { .. } => "replaced",
            WorkerEvent::Removed { .. } => "removed",
            WorkerEvent::StatusChanged { .. } => "status",
        });
    }
    assert_eq!(told, ["replaced"]);
    drop(in_flight);
}

#[test]
fn a_registration_starting_anew_keeps_a_drain_unless_it_is_asked_to_clear_it() {
    let asked = [
        (false, WorkerStatus::Draining),
        (true, WorkerStatus::Pending),
    ];
    for (clear_drain, reads) in asked {
        let registry = WorkerRegistry::new();
        let (id, _first, second) = a_ready_worker_and_its_replacement(&registry);
        registry
            .transition_status(&id, WorkerStatus::Draining)
            .expect("the mark is written");

        registry.register_or_replace_starting_anew(Arc::clone(&second), clear_drain);

        assert_eq!(second.status(), reads, "clear_drain {clear_drain}");
        assert_eq!(probe_counts(&second), (0, 0, 0));
    }
}

#[test]
fn the_other_registrations_hand_the_status_and_the_probe_counts_on() {
    for clearing_drain in [false, true] {
        let registry = WorkerRegistry::new();
        let (id, _first, second) = a_ready_worker_and_its_replacement(&registry);
        let created = registry.register(Arc::clone(&second));
        assert!(created.is_none(), "a create over a taken URL");

        let upserted = if clearing_drain {
            registry.register_or_replace_clearing_drain(Arc::clone(&second))
        } else {
            registry.register_or_replace(Arc::clone(&second))
        };

        assert_eq!(upserted, id);
        assert_eq!(second.status(), WorkerStatus::Ready, "{clearing_drain}");
        assert_eq!(probe_counts(&second), (1, 1, 1), "{clearing_drain}");
    }
}

#[test]
fn test_builder_default_status_is_pending() {
    let worker = BasicWorkerBuilder::new("http://worker:8080")
        .worker_type(WorkerType::Regular)
        .build();
    assert_eq!(worker.status(), WorkerStatus::Pending);
}

#[test]
fn test_register_rejects_duplicate_url() {
    let registry = WorkerRegistry::new();

    let first: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("http://worker1:8080")
            .worker_type(WorkerType::Regular)
            .build(),
    );
    let second: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("http://worker1:8080")
            .worker_type(WorkerType::Regular)
            .build(),
    );

    assert!(registry.register(first).is_some());
    assert!(registry.register(second).is_none());
    assert_eq!(registry.len(), 1);
}

#[test]
fn test_model_retry_config_last_write_wins() {
    let registry = WorkerRegistry::new();

    assert!(registry.get_retry_config("llama-3").is_none());

    let config1 = RetryConfig {
        max_retries: 3,
        ..RetryConfig::default()
    };
    registry.set_model_retry_config("llama-3", config1, true);

    let stored = registry.get_retry_config("llama-3").unwrap();
    assert_eq!(stored.max_retries, 3);

    let config2 = RetryConfig {
        max_retries: 10,
        initial_backoff_ms: 200,
        ..RetryConfig::default()
    };
    registry.set_model_retry_config("llama-3", config2, true);

    let stored = registry.get_retry_config("llama-3").unwrap();
    assert_eq!(stored.max_retries, 10);
    assert_eq!(stored.initial_backoff_ms, 200);

    let config3 = RetryConfig {
        max_retries: 10,
        ..RetryConfig::default()
    };
    registry.set_model_retry_config("llama-3", config3, false);

    let stored = registry.get_retry_config("llama-3").unwrap();
    assert_eq!(stored.max_retries, 1); // disabled → max_retries = 1
}

#[test]
fn test_model_retry_config_cleanup_on_last_worker_removal() {
    let registry = WorkerRegistry::new();

    let worker1 = Arc::new(
        BasicWorkerBuilder::new("http://worker1:8080")
            .model(ModelCard::new("llama-3"))
            .build(),
    ) as Arc<dyn Worker>;

    let worker2 = Arc::new(
        BasicWorkerBuilder::new("http://worker2:8080")
            .model(ModelCard::new("llama-3"))
            .build(),
    ) as Arc<dyn Worker>;

    let id1 = registry.register(worker1).unwrap();
    let id2 = registry.register(worker2).unwrap();

    registry.set_model_retry_config(
        "llama-3",
        RetryConfig {
            max_retries: 5,
            ..RetryConfig::default()
        },
        true,
    );
    assert!(registry.get_retry_config("llama-3").is_some());

    registry.remove(&id1);
    assert!(registry.get_retry_config("llama-3").is_some());

    registry.remove(&id2);
    assert!(registry.get_retry_config("llama-3").is_none());
}

#[test]
fn test_sampling_defaults_group_warning_scan_tracks_distinct_values() {
    let registry = WorkerRegistry::new();
    let defaults_a = r#"{"temperature":0.6}"#;
    let defaults_b = r#"{"temperature":0.7}"#;

    let id1 = registry
        .register(worker_with_sampling_defaults(
            "http://worker1:8080",
            "llama-3",
            WorkerType::Regular,
            ConnectionMode::Grpc,
            Some(defaults_a),
        ))
        .unwrap();
    let id2 = registry
        .register(worker_with_sampling_defaults(
            "http://worker2:8080",
            "llama-3",
            WorkerType::Regular,
            ConnectionMode::Grpc,
            Some(defaults_a),
        ))
        .unwrap();

    assert_sampling_defaults_group_values(&registry, "llama-3", WorkerType::Regular, &[defaults_a]);

    let id3 = registry
        .register(worker_with_sampling_defaults(
            "http://worker3:8080",
            "llama-3",
            WorkerType::Regular,
            ConnectionMode::Grpc,
            Some(defaults_b),
        ))
        .unwrap();

    assert_sampling_defaults_group_values(
        &registry,
        "llama-3",
        WorkerType::Regular,
        &[defaults_a, defaults_b],
    );

    registry.remove(&id3);
    assert_sampling_defaults_group_values(&registry, "llama-3", WorkerType::Regular, &[defaults_a]);

    registry.remove(&id1);
    registry.remove(&id2);
    assert_sampling_defaults_group_values(&registry, "llama-3", WorkerType::Regular, &[]);
}

#[test]
fn test_sampling_defaults_group_warning_scan_updates_on_replace() {
    let registry = WorkerRegistry::new();
    let defaults_a = r#"{"temperature":0.6}"#;
    let defaults_b = r#"{"temperature":0.7}"#;

    let id = registry
        .register(worker_with_sampling_defaults(
            "http://worker:8080",
            "llama-3",
            WorkerType::Decode,
            ConnectionMode::Grpc,
            Some(defaults_a),
        ))
        .unwrap();

    assert!(registry.replace(
        &id,
        worker_with_sampling_defaults(
            "http://worker:8080",
            "llama-3",
            WorkerType::Decode,
            ConnectionMode::Grpc,
            Some(defaults_b),
        ),
    ));

    assert_sampling_defaults_group_values(&registry, "llama-3", WorkerType::Decode, &[defaults_b]);
}

#[test]
fn test_sampling_defaults_group_warning_scan_ignores_non_applicable_workers() {
    let registry = WorkerRegistry::new();
    let defaults = r#"{"temperature":0.6}"#;

    registry.register(worker_with_sampling_defaults(
        "http://prefill:8080",
        "llama-3",
        WorkerType::Prefill,
        ConnectionMode::Grpc,
        Some(defaults),
    ));
    registry.register(worker_with_sampling_defaults(
        "http://http-worker:8080",
        "llama-3",
        WorkerType::Regular,
        ConnectionMode::Http,
        Some(defaults),
    ));
    registry.register(worker_with_sampling_defaults(
        "http://missing-label:8080",
        "llama-3",
        WorkerType::Regular,
        ConnectionMode::Grpc,
        None,
    ));

    assert_sampling_defaults_group_values(&registry, "llama-3", WorkerType::Regular, &[]);
}

#[test]
fn test_worker_event_broadcast() {
    let registry = WorkerRegistry::new();
    let mut rx = registry.subscribe_events();

    let mut labels = HashMap::new();
    labels.insert("model_id".to_string(), "test-model".to_string());

    let worker: Box<dyn Worker> = Box::new(
        BasicWorkerBuilder::new("http://event-worker:8080")
            .worker_type(WorkerType::Regular)
            .labels(labels)
            .circuit_breaker_config(CircuitBreakerConfig::default())
            .api_key("test_api_key")
            .build(),
    );

    let worker_id = registry.register(Arc::from(worker)).unwrap();

    let event = rx.try_recv().unwrap();
    match event {
        WorkerEvent::Registered { worker, .. } => {
            assert_eq!(worker.url(), "http://event-worker:8080");
        }
        other => panic!("Expected Registered event, got: {other:?}"),
    }

    registry.remove(&worker_id);

    let event = rx.try_recv().unwrap();
    match event {
        WorkerEvent::Removed { worker, .. } => {
            assert_eq!(worker.url(), "http://event-worker:8080");
        }
        other => panic!("Expected Removed event, got: {other:?}"),
    }
}

fn overload_worker(url: &str, model_id: &str) -> Arc<dyn Worker> {
    Arc::new(
        BasicWorkerBuilder::new(url)
            .model(ModelCard::new(model_id))
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Http)
            .health_config(no_health_check())
            .build(),
    )
}

#[test]
fn overload_counters_move_only_on_transitions() {
    let registry = WorkerRegistry::new();
    let a = overload_worker("http://127.0.0.1:9401", "m");
    let b = overload_worker("http://127.0.0.1:9402", "m");
    registry.register(Arc::clone(&a)).unwrap();
    registry.register(Arc::clone(&b)).unwrap();

    assert_eq!(registry.overloaded_worker_count("m"), 0);

    assert!(
        registry.set_worker_overloaded(&a, true),
        "first set is an edge"
    );
    assert!(
        !registry.set_worker_overloaded(&a, true),
        "re-asserting the same verdict is not an edge"
    );
    assert_eq!(registry.overloaded_worker_count("m"), 1);

    registry.set_worker_overloaded(&b, true);
    assert_eq!(registry.overloaded_worker_count("m"), 2);

    assert!(registry.set_worker_overloaded(&a, false));
    assert!(!registry.set_worker_overloaded(&a, false));
    assert_eq!(registry.overloaded_worker_count("m"), 1);
    assert!(a.is_available(), "a recovered worker is routable again");
}

#[test]
fn empty_model_has_no_overloaded_workers() {
    let registry = WorkerRegistry::new();
    assert_eq!(registry.overloaded_worker_count("nobody"), 0);
}

#[test]
fn removing_a_flagged_worker_releases_its_count() {
    let registry = WorkerRegistry::new();
    let a = overload_worker("http://127.0.0.1:9411", "m");
    let b = overload_worker("http://127.0.0.1:9412", "m");
    let a_id = registry.register(Arc::clone(&a)).unwrap();
    registry.register(Arc::clone(&b)).unwrap();
    registry.set_worker_overloaded(&a, true);
    registry.set_worker_overloaded(&b, true);
    assert_eq!(registry.overloaded_worker_count("m"), 2);

    registry.remove(&a_id);

    assert_eq!(registry.overloaded_worker_count("m"), 1);

    registry.set_worker_overloaded(&b, false);
    assert_eq!(registry.overloaded_worker_count("m"), 0);
}

#[test]
fn a_removed_worker_cannot_move_the_counter_through_a_stale_handle() {
    let registry = WorkerRegistry::new();
    let a = overload_worker("http://127.0.0.1:9421", "m");
    let b = overload_worker("http://127.0.0.1:9422", "m");
    let a_id = registry.register(Arc::clone(&a)).unwrap();
    registry.register(Arc::clone(&b)).unwrap();

    registry.remove(&a_id);
    assert!(
        !registry.set_worker_overloaded(&a, true),
        "a detached handle records no edge"
    );
    assert_eq!(registry.overloaded_worker_count("m"), 0);

    registry.set_worker_overloaded(&b, true);
    assert!(!registry.set_worker_overloaded(&a, false));
    assert_eq!(registry.overloaded_worker_count("m"), 1);
}

#[test]
fn overload_counter_is_consistent_under_concurrent_transitions() {
    let registry = Arc::new(WorkerRegistry::new());
    let workers: Vec<Arc<dyn Worker>> = (0..8)
        .map(|i| {
            let w = overload_worker(&format!("http://127.0.0.1:{}", 9500 + i), "m");
            registry.register(Arc::clone(&w)).unwrap();
            w
        })
        .collect();

    let mut handles = Vec::new();
    for worker in &workers {
        for _ in 0..4 {
            let registry = Arc::clone(&registry);
            let worker = Arc::clone(worker);
            handles.push(std::thread::spawn(move || {
                for i in 0..200 {
                    registry.set_worker_overloaded(&worker, i % 2 == 0);
                }
            }));
        }
    }
    for handle in handles {
        handle.join().expect("worker flip thread");
    }

    let flagged = workers.iter().filter(|w| w.is_overloaded()).count();
    assert_eq!(registry.overloaded_worker_count("m"), flagged);

    for worker in &workers {
        registry.set_worker_overloaded(worker, false);
    }
    assert_eq!(registry.overloaded_worker_count("m"), 0);
}

#[test]
fn replacement_releases_the_verdict_and_leaves_no_counter_behind() {
    let registry = WorkerRegistry::new();
    let original = overload_worker("http://127.0.0.1:9601", "old");
    let id = registry.register(Arc::clone(&original)).unwrap();
    registry.set_worker_overloaded(&original, true);
    assert_eq!(registry.overloaded_worker_count("old"), 1);

    let replacement = overload_worker("http://127.0.0.1:9601", "new");
    assert!(registry.replace(&id, Arc::clone(&replacement)));

    assert!(
        !replacement.is_overloaded(),
        "the replacement starts unvetoed and is routable until its next poll"
    );
    assert_eq!(registry.overloaded_worker_count("old"), 0);
    assert_eq!(registry.overloaded_worker_count("new"), 0);

    registry.set_worker_overloaded(&replacement, true);
    assert!(!registry.set_worker_overloaded(&original, false));
    assert_eq!(registry.overloaded_worker_count("new"), 1);
    assert_eq!(registry.overloaded_worker_count("old"), 0);
}

#[test]
fn clear_all_overload_flags_resets_every_model() {
    let registry = WorkerRegistry::new();
    let a = overload_worker("http://127.0.0.1:9701", "m1");
    let b = overload_worker("http://127.0.0.1:9702", "m2");
    registry.register(Arc::clone(&a)).unwrap();
    registry.register(Arc::clone(&b)).unwrap();
    registry.set_worker_overloaded(&a, true);
    registry.set_worker_overloaded(&b, true);

    assert_eq!(registry.clear_all_overload_flags(), 2);

    assert!(!a.is_overloaded());
    assert!(!b.is_overloaded());
    assert_eq!(registry.overloaded_worker_count("m1"), 0);
    assert_eq!(registry.overloaded_worker_count("m2"), 0);
}

#[test]
fn an_overload_edge_is_counted_once_and_a_verdict_said_again_is_not() {
    let registry = WorkerRegistry::new();
    let a = overload_worker("http://127.0.0.1:9711", "m");
    let b = overload_worker("http://127.0.0.1:9712", "m");
    let a_id = registry.register(Arc::clone(&a)).unwrap();
    let b_id = registry.register(Arc::clone(&b)).unwrap();
    assert_eq!(registry.overload_edges(), 0);

    assert!(registry.set_worker_overloaded(&a, true));
    assert!(!registry.set_worker_overloaded(&a, true));
    assert_eq!(registry.overload_edges(), 1, "said again: no edge");
    assert!(registry.set_worker_overloaded(&b, true));
    assert!(registry.set_worker_overloaded(&a, false));
    assert_eq!(registry.overload_edges(), 3, "either way is an edge");

    assert_eq!(registry.clear_all_overload_flags(), 1);
    assert_eq!(registry.overload_edges(), 4, "a clear is an edge a flag");

    let stranger = overload_worker("http://127.0.0.1:9713", "m");
    assert!(!registry.set_worker_overloaded(&stranger, true));
    assert_eq!(registry.overload_edges(), 4, "no worker of the registry's");

    assert!(registry.set_worker_overloaded(&a, true));
    assert!(registry.set_worker_overloaded(&b, true));
    let again = overload_worker("http://127.0.0.1:9711", "m");
    assert!(registry.replace(&a_id, again));
    assert_eq!(
        registry.overload_edges(),
        7,
        "a replacement lowers the flag"
    );
    assert!(registry.remove(&b_id).is_some());
    assert_eq!(registry.overload_edges(), 8, "a removal lowers the flag");
    assert!(registry.remove(&a_id).is_some());
    assert_eq!(registry.overload_edges(), 8, "no flag to lower: no edge");
}

#[test]
fn a_removed_workers_address_is_retired_until_its_last_handle_is_gone() {
    let series = worker_series::installed_or_default();
    let registry = WorkerRegistry::new();
    let url = "http://retired-seam:8080";
    let worker: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new(url)
            .model(ModelCard::new("m"))
            .health_config(no_health_check())
            .build(),
    );
    let held = Arc::clone(&worker);
    let id = registry.register(worker).unwrap();
    assert!(!series.is_retired(url), "a registered address is live");

    registry.remove(&id);
    assert!(series.is_retired(url), "the removal retires the address");
    series.run_upkeep();
    assert!(
        series.is_retired(url),
        "a held worker keeps its address retired through the upkeep"
    );

    drop(held);
    series.run_upkeep();
    assert!(
        !series.is_retired(url),
        "the upkeep forgets the address once the removed worker is gone"
    );
}

#[test]
fn replacing_a_decode_worker_with_a_non_decode_clears_pd_admission_window() {
    use crate::metrics::writers::PD_ADMISSION_WINDOW;

    let series = worker_series::installed_or_default();
    let recorder = WorkerSeriesRecorder::new(
        PrometheusBuilder::new().build_recorder(),
        Arc::clone(series),
    );
    let url = "grpc://role-flip-pd-window:9000";
    let decode: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new(url)
            .model(ModelCard::new("m"))
            .worker_type(WorkerType::Decode)
            .connection_mode(ConnectionMode::Grpc)
            .label("max_running_requests", "32")
            .health_config(no_health_check())
            .build(),
    );
    let prefill: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new(url)
            .model(ModelCard::new("m"))
            .worker_type(WorkerType::Prefill)
            .connection_mode(ConnectionMode::Grpc)
            .health_config(no_health_check())
            .build(),
    );
    metrics::with_local_recorder(&recorder, || {
        let registry = WorkerRegistry::new();
        let id = registry.register(decode).unwrap();
        metrics::gauge!(PD_ADMISSION_WINDOW, "worker" => url).set(32.0);
        let mut rendered = String::new();
        series.render_into(&mut rendered);
        assert!(
            rendered.contains(&format!("{PD_ADMISSION_WINDOW}{{worker=\"{url}\"}} 32")),
            "{rendered}"
        );

        assert!(registry.replace(&id, prefill));
        rendered.clear();
        series.render_into(&mut rendered);
        assert!(
            !rendered.contains(&format!("{PD_ADMISSION_WINDOW}{{worker=\"{url}\"}}")),
            "{rendered}"
        );
    });
}

#[test]
fn a_replaced_workers_guard_keeps_the_removed_address_retired_until_it_drops() {
    let series = worker_series::installed_or_default();
    let recorder = WorkerSeriesRecorder::new(
        PrometheusBuilder::new().build_recorder(),
        Arc::clone(series),
    );
    let url = "http://replaced-seam:8080";
    let worker = || -> Arc<dyn Worker> {
        Arc::new(
            BasicWorkerBuilder::new(url)
                .model(ModelCard::new("m"))
                .health_config(no_health_check())
                .build(),
        )
    };
    let listed = || {
        let mut rendered = String::new();
        series.render_into(&mut rendered);
        rendered.lines().any(|line| {
            line.starts_with("smg_worker_requests_active{")
                && line.contains("worker=\"http://replaced-seam:8080\"")
        })
    };
    metrics::with_local_recorder(&recorder, || {
        let registry = WorkerRegistry::new();
        let first = worker();
        let id = registry.register(Arc::clone(&first)).unwrap();
        let guard = WorkerLoadGuard::with_key(first, None);
        assert!(
            listed(),
            "the guard's load is a series of the registered address"
        );
        assert!(registry.replace(&id, worker()), "a same-URL replacement");

        registry.remove(&id);
        assert!(series.is_retired(url), "the removal retires the address");
        series.run_upkeep();
        assert!(
            series.is_retired(url),
            "the replaced instance in its guard keeps the address retired"
        );

        drop(guard);
        assert!(
            !listed(),
            "the guard's release after the removal lands nowhere"
        );
        series.run_upkeep();
        assert!(
            !series.is_retired(url),
            "the upkeep forgets the address once the replaced instance is gone"
        );
    });
}

#[test]
fn remove_if_removes_the_worker_only_while_its_condition_holds() {
    let registry = WorkerRegistry::new();
    let worker: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("http://w1:8080")
            .worker_type(WorkerType::Regular)
            .health_config(no_health_check())
            .build(),
    );
    let id = registry
        .register(Arc::clone(&worker))
        .expect("the worker registers");
    let revision = worker.revision();

    assert!(
        registry
            .remove_if(&id, |w| w.revision() == revision + 1)
            .is_none(),
        "a condition that reads false leaves the worker"
    );
    assert!(registry.get(&id).is_some(), "the worker stands");
    let removed = registry
        .remove_if(&id, |w| w.revision() == revision)
        .expect("a condition that reads true takes the worker");
    assert!(
        Arc::ptr_eq(&removed, &worker),
        "the worker removed is the one registered"
    );
    assert!(registry.get(&id).is_none(), "the worker is gone");
    assert!(
        registry.remove_if(&id, |_| true).is_none(),
        "a worker gone reads None"
    );
}

fn worker_at(url: &str) -> Arc<dyn Worker> {
    Arc::new(
        BasicWorkerBuilder::new(url)
            .worker_type(WorkerType::Regular)
            .health_config(no_health_check())
            .build(),
    )
}

/// Runs the calls while a removal holds the id's lock with its worker in place, then lets the
/// removal go on with `take` as its condition's answer.
fn calls_beside_a_removal<'a, T: Send + 'a>(
    registry: &'a WorkerRegistry,
    id: &WorkerId,
    take: bool,
    calls: Vec<Box<dyn FnOnce() -> T + Send + 'a>>,
) -> Vec<T> {
    use std::{
        sync::mpsc,
        time::{Duration, Instant},
    };

    let lock = Arc::clone(
        registry
            .worker_mutation_locks
            .get(id)
            .expect("a registered id holds its lock")
            .value(),
    );
    let (reached, parked) = mpsc::channel();
    let (resume, resumed) = mpsc::channel::<()>();
    std::thread::scope(|scope| {
        let removal = scope.spawn(move || {
            registry.remove_if(id, |_| {
                reached.send(()).expect("the case listens");
                resumed
                    .recv_timeout(Duration::from_secs(10))
                    .expect("the case lets the removal go on");
                take
            })
        });
        parked
            .recv_timeout(Duration::from_secs(10))
            .expect("the removal reads its condition");
        // A registration clones the lock behind its read of the id: one
        // more reference a call says those reads are done.
        let held = Arc::strong_count(&lock) + calls.len();
        let calls: Vec<_> = calls.into_iter().map(|call| scope.spawn(call)).collect();
        let deadline = Instant::now() + Duration::from_secs(10);
        while Arc::strong_count(&lock) < held {
            assert!(Instant::now() < deadline, "the calls reach the lock");
            std::thread::yield_now();
        }
        resume.send(()).expect("the removal waits");
        assert_eq!(
            removal.join().expect("the removal ends").is_some(),
            take,
            "the removal takes the worker where its condition holds"
        );
        calls
            .into_iter()
            .map(|call| call.join().expect("the call ends"))
            .collect()
    })
}

fn register_beside_a_removal(
    registry: &WorkerRegistry,
    id: &WorkerId,
    worker: Arc<dyn Worker>,
    take: bool,
) -> Option<WorkerId> {
    calls_beside_a_removal(
        registry,
        id,
        take,
        vec![Box::new(move || registry.register(worker))
            as Box<dyn FnOnce() -> Option<WorkerId> + Send + '_>],
    )
    .pop()
    .expect("one call returns one answer")
}

#[test]
fn a_registration_that_meets_a_removal_of_its_url_is_reached_by_that_url() {
    let url = "http://w1:8080";
    let registry = WorkerRegistry::new();
    let first = registry
        .register(worker_at(url))
        .expect("the first worker registers");
    let second = worker_at(url);

    let id = register_beside_a_removal(&registry, &first, Arc::clone(&second), true)
        .expect("the registration lays its worker");

    let reached = registry
        .get_by_url(url)
        .expect("the URL reaches the worker");
    assert!(
        Arc::ptr_eq(&reached, &second),
        "the worker the URL reaches is the one registered"
    );
    assert_ne!(id, first, "the removed id is not taken again");
    assert!(
        registry.register(worker_at(url)).is_none(),
        "the URL holds a worker: one more registration is refused"
    );
    let removed = registry
        .remove_by_url(url)
        .expect("a removal by the URL finds the worker");
    assert!(
        Arc::ptr_eq(&removed, &second),
        "the worker removed is the one registered"
    );
    assert!(registry.get_all().is_empty(), "no worker is left");
}

#[test]
fn a_registration_that_meets_a_removal_that_leaves_its_worker_is_refused() {
    let url = "http://w1:8080";
    let registry = WorkerRegistry::new();
    let standing = worker_at(url);
    let first = registry
        .register(Arc::clone(&standing))
        .expect("the first worker registers");

    assert!(
        register_beside_a_removal(&registry, &first, worker_at(url), false).is_none(),
        "the URL holds its worker: the registration is refused"
    );

    assert_eq!(
        registry.resolve_url_to_id(url),
        Some(first),
        "the URL keeps its id"
    );
    let reached = registry
        .get_by_url(url)
        .expect("the URL reaches the worker");
    assert!(
        Arc::ptr_eq(&reached, &standing),
        "the worker that stood is the one the URL reaches"
    );
    assert_eq!(registry.get_all().len(), 1, "one worker stands");
}

#[test]
fn an_upsert_that_meets_a_removal_of_its_url_is_reached_by_that_url() {
    let url = "http://w1:8080";
    let registry = WorkerRegistry::new();
    let first = registry
        .register(worker_at(url))
        .expect("the first worker registers");
    let second = worker_at(url);
    let handed = Arc::clone(&second);

    let ids = calls_beside_a_removal(
        &registry,
        &first,
        true,
        vec![
            Box::new(|| registry.register_or_replace_clearing_drain(handed))
                as Box<dyn FnOnce() -> WorkerId + Send + '_>,
        ],
    );

    let reached = registry
        .get_by_url(url)
        .expect("the URL reaches the worker");
    assert!(
        Arc::ptr_eq(&reached, &second),
        "the worker the URL reaches is the one handed"
    );
    assert_ne!(ids[0], first, "the removed id is not taken again");
    assert_eq!(registry.get_all().len(), 1, "one worker stands");
}

#[test]
fn of_two_registrations_that_meet_a_removal_of_their_url_one_is_accepted() {
    let url = "http://w1:8080";
    for round in 0..20 {
        let registry = WorkerRegistry::new();
        let first = registry
            .register(worker_at(url))
            .expect("the first worker registers");
        let (one, other) = (worker_at(url), worker_at(url));

        let ids = calls_beside_a_removal(
            &registry,
            &first,
            true,
            vec![
                Box::new(|| registry.register(one))
                    as Box<dyn FnOnce() -> Option<WorkerId> + Send + '_>,
                Box::new(|| registry.register(other)),
            ],
        );

        assert_eq!(
            ids.iter().flatten().count(),
            1,
            "round {round}: one registration is accepted"
        );
        let standing = registry.get_all();
        assert_eq!(standing.len(), 1, "round {round}: one worker stands");
        let reached = registry.get_by_url(url).expect("the URL reaches a worker");
        assert!(
            Arc::ptr_eq(&reached, &standing[0]),
            "round {round}: the worker that stands is the one the URL reaches"
        );
    }
}

#[test]
fn a_call_that_names_a_removed_worker_keeps_no_lock_for_it() {
    let registry = WorkerRegistry::new();
    let worker: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("http://w1:8080")
            .worker_type(WorkerType::Regular)
            .health_config(no_health_check())
            .build(),
    );
    let id = registry
        .register(Arc::clone(&worker))
        .expect("the worker registers");
    registry.remove(&id).expect("the worker is removed");
    assert!(registry.worker_mutation_locks.is_empty());

    assert_eq!(
        registry.transition_status_if_revision(&id, worker.revision(), WorkerStatus::NotReady),
        None
    );
    assert!(registry.worker_mutation_locks.is_empty(), "a transition");
    assert!(!registry.replace(&id, Arc::clone(&worker)));
    assert!(registry.worker_mutation_locks.is_empty(), "a replacement");
    assert!(registry.remove_if(&id, |_| true).is_none());
    assert!(
        registry.worker_mutation_locks.is_empty(),
        "a conditional removal"
    );
    assert!(registry.remove(&id).is_none());
    assert!(registry.worker_mutation_locks.is_empty(), "a removal");
}

fn series_of(rendered: &str, url: &str) -> Vec<String> {
    let label = format!("worker=\"{url}\"");
    let mut lines: Vec<String> = rendered
        .lines()
        .filter(|line| line.contains(&label))
        .map(str::to_owned)
        .collect();
    lines.sort_unstable();
    lines
}

fn worker_sample(rendered: &str, family: &str, url: &str) -> Option<f64> {
    let prefix = format!("{family}{{worker=\"{url}\"}} ");
    rendered
        .lines()
        .find_map(|line| line.strip_prefix(prefix.as_str()))
        .map(|value| value.parse().unwrap())
}

fn opens_on_one_failure() -> CircuitBreakerConfig {
    CircuitBreakerConfig {
        failure_threshold: 1,
        success_threshold: 1,
        timeout_duration: std::time::Duration::from_secs(3600),
        window_duration: std::time::Duration::from_secs(3600),
    }
}

#[test]
fn a_workers_series_start_at_its_registration_and_not_at_its_build() {
    let recorder = PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();
    let url = "http://series-start:8080";
    metrics::with_local_recorder(&recorder, || {
        let worker: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new(url)
                .worker_type(WorkerType::Regular)
                .health_config(no_health_check())
                .http2(true)
                .build(),
        );
        assert_eq!(
            series_of(&handle.render(), url),
            Vec::<String>::new(),
            "a build writes no series"
        );

        let registry = WorkerRegistry::new();
        registry.register(worker).expect("a fresh URL registers");
        let rendered = handle.render();
        assert_eq!(
            worker_sample(&rendered, "smg_worker_health", url),
            Some(1.0)
        );
        assert_eq!(worker_sample(&rendered, "smg_worker_http2", url), Some(1.0));
        assert_eq!(
            worker_sample(&rendered, "smg_worker_cb_state", url),
            Some(0.0)
        );
        for count in [
            "smg_worker_cb_consecutive_failures",
            "smg_worker_cb_consecutive_successes",
        ] {
            assert_eq!(worker_sample(&rendered, count, url), Some(0.0), "{count}");
        }
        let zero_counters: Vec<String> = series_of(&rendered, url)
            .into_iter()
            .filter(|line| {
                line.starts_with("smg_worker_cb_transitions_total{")
                    || line.starts_with("smg_worker_cb_health_readmissions_total{")
            })
            .collect();
        assert_eq!(zero_counters.len(), 6, "{rendered}");
        assert!(
            zero_counters.iter().all(|line| line.ends_with(" 0")),
            "{rendered}"
        );
    });
}

#[test]
fn a_replacement_that_never_enters_leaves_the_live_workers_series_as_they_stood() {
    let recorder = PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();
    let url = "http://refused-replacement:8080";
    metrics::with_local_recorder(&recorder, || {
        let registry = WorkerRegistry::new();
        let live: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new(url)
                .worker_type(WorkerType::Regular)
                .health_config(no_health_check())
                .http2(true)
                .circuit_breaker_config(opens_on_one_failure())
                .build(),
        );
        registry
            .register(Arc::clone(&live))
            .expect("a fresh URL registers");
        live.record_outcome(503);
        let rendered = handle.render();
        let stood = series_of(&rendered, url);
        assert_eq!(
            worker_sample(&rendered, "smg_worker_health", url),
            Some(1.0)
        );
        assert_eq!(worker_sample(&rendered, "smg_worker_http2", url), Some(1.0));
        assert_eq!(
            worker_sample(&rendered, "smg_worker_cb_state", url),
            Some(1.0)
        );

        let refused = BasicWorkerBuilder::new(url)
            .worker_type(WorkerType::Regular)
            .build();
        assert!(!refused.is_healthy());
        drop(refused);

        assert_eq!(series_of(&handle.render(), url), stood);
    });
}

#[test]
fn a_replacement_publishes_its_own_series_where_it_enters() {
    let recorder = PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();
    let url = "http://replacement-series:8080";
    let replacement = |http2: bool, breaker: CircuitBreakerConfig| -> Arc<dyn Worker> {
        Arc::new(
            BasicWorkerBuilder::new(url)
                .worker_type(WorkerType::Regular)
                .http2(http2)
                .circuit_breaker_config(breaker)
                .build(),
        )
    };
    metrics::with_local_recorder(&recorder, || {
        let read = |family: &str| worker_sample(&handle.render(), family, url);
        let registry = WorkerRegistry::new();
        let live: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new(url)
                .worker_type(WorkerType::Regular)
                .health_config(no_health_check())
                .circuit_breaker_config(opens_on_one_failure())
                .build(),
        );
        let id = registry
            .register(Arc::clone(&live))
            .expect("a fresh URL registers");
        live.record_outcome(503);
        assert_eq!(read("smg_worker_http2"), Some(0.0));
        assert_eq!(read("smg_worker_cb_state"), Some(1.0));
        assert_eq!(read("smg_worker_cb_consecutive_failures"), Some(1.0));

        assert!(registry.replace(&id, replacement(true, opens_on_one_failure())));
        assert_eq!(read("smg_worker_http2"), Some(1.0));
        assert_eq!(read("smg_worker_cb_state"), Some(1.0));
        assert_eq!(read("smg_worker_cb_consecutive_failures"), Some(1.0));
        assert_eq!(read("smg_worker_health"), Some(1.0));

        let other = CircuitBreakerConfig {
            failure_threshold: 2,
            ..opens_on_one_failure()
        };
        assert!(registry.replace(&id, replacement(false, other)));
        assert_eq!(read("smg_worker_http2"), Some(0.0));
        assert_eq!(read("smg_worker_cb_state"), Some(0.0));
        assert_eq!(read("smg_worker_cb_consecutive_failures"), Some(0.0));
        assert_eq!(read("smg_worker_health"), Some(1.0));

        let trips = series_of(&handle.render(), url)
            .into_iter()
            .find(|line| {
                line.starts_with("smg_worker_cb_transitions_total{")
                    && line.contains("from=\"closed\",to=\"open\"")
            })
            .expect("the trip's counter");
        assert!(trips.ends_with(" 1"), "{trips}");
    });
}

#[test]
fn a_removed_worker_leaves_every_model_the_index_holds_it_under() {
    let registry = WorkerRegistry::new();
    let endpoint: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("http://endpoint:8080")
            .models(vec![ModelCard::new("qwen"), ModelCard::new("llama")])
            .build(),
    );
    let id = registry.register(Arc::clone(&endpoint)).unwrap();
    assert!(registry.refresh_models(&endpoint, vec![ModelCard::new("llama")]));
    assert_eq!(registry.get_by_model("qwen").len(), 1);
    registry.set_model_retry_config("qwen", RetryConfig::default(), true);

    assert!(registry.remove(&id).is_some());
    assert!(registry.get_by_model("llama").is_empty());
    assert!(registry.get_by_model("qwen").is_empty());
    assert!(registry.get_models().is_empty());
    assert!(registry.get_retry_config("qwen").is_none());
}

#[test]
fn a_removed_worker_registered_without_cards_leaves_its_primary_model() {
    let registry = WorkerRegistry::new();
    let labelled: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("http://labelled:8080")
            .label("model_id", "llama")
            .build(),
    );
    let id = registry.register(Arc::clone(&labelled)).unwrap();
    assert!(registry.refresh_models(&labelled, vec![ModelCard::new("qwen")]));

    assert!(registry.remove(&id).is_some());
    assert!(registry.get_by_model("llama").is_empty());
}

#[test]
fn a_replaced_worker_leaves_every_model_the_index_holds_it_under() {
    let registry = WorkerRegistry::new();
    let endpoint: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("http://endpoint:8080")
            .models(vec![ModelCard::new("qwen"), ModelCard::new("llama")])
            .build(),
    );
    let id = registry.register(Arc::clone(&endpoint)).unwrap();
    assert!(registry.refresh_models(&endpoint, vec![ModelCard::new("llama")]));
    let next: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("http://endpoint:8080")
            .models(vec![ModelCard::new("llama")])
            .build(),
    );

    assert!(registry.replace(&id, Arc::clone(&next)));
    assert!(registry.get_by_model("qwen").is_empty());
    let llama = registry.get_by_model("llama");
    assert_eq!(llama.len(), 1);
    assert!(Arc::ptr_eq(&llama[0], &next));
}

#[test]
fn a_removed_workers_alias_goes_with_a_model_its_refresh_left_out() {
    let registry = WorkerRegistry::new();
    let endpoint: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("http://endpoint:8080")
            .models(vec![
                ModelCard::new("qwen").with_alias("qwen-latest"),
                ModelCard::new("llama"),
            ])
            .build(),
    );
    let id = registry.register(Arc::clone(&endpoint)).unwrap();
    assert!(registry.refresh_models(&endpoint, vec![ModelCard::new("llama")]));

    assert!(registry.remove(&id).is_some());
    assert!(registry.resolve_model_alias("qwen-latest").is_none());
    assert!(registry.get_by_model("qwen-latest").is_empty());
}

#[test]
fn a_replaced_workers_alias_goes_with_a_model_its_refresh_left_out() {
    let registry = WorkerRegistry::new();
    let endpoint: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("http://endpoint:8080")
            .models(vec![
                ModelCard::new("qwen").with_alias("qwen-latest"),
                ModelCard::new("llama"),
            ])
            .build(),
    );
    let id = registry.register(Arc::clone(&endpoint)).unwrap();
    assert!(registry.refresh_models(&endpoint, vec![ModelCard::new("llama")]));
    let next: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("http://endpoint:8080")
            .models(vec![ModelCard::new("llama")])
            .build(),
    );

    assert!(registry.replace(&id, next));
    assert!(registry.resolve_model_alias("qwen-latest").is_none());
    assert!(registry.get_by_model("qwen-latest").is_empty());
}

#[test]
fn an_alias_stays_while_a_refreshed_peer_still_serves_its_model() {
    let registry = WorkerRegistry::new();
    let (first, second) = two_refreshed_workers_of_an_aliased_model(&registry);

    assert!(registry.remove(&first).is_some());
    assert_eq!(
        registry.resolve_model_alias("qwen-latest").as_deref(),
        Some("qwen")
    );
    assert!(registry.remove(&second).is_some());
    assert!(registry.resolve_model_alias("qwen-latest").is_none());
}

#[test]
fn an_alias_stays_through_a_replacement_while_a_refreshed_peer_serves_its_model() {
    let registry = WorkerRegistry::new();
    let (first, _second) = two_refreshed_workers_of_an_aliased_model(&registry);
    let next: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("http://first:8080")
            .model(ModelCard::new("qwen"))
            .build(),
    );

    assert!(registry.replace(&first, next));
    assert_eq!(
        registry.resolve_model_alias("qwen-latest").as_deref(),
        Some("qwen")
    );
}

fn two_refreshed_workers_of_an_aliased_model(registry: &WorkerRegistry) -> (WorkerId, WorkerId) {
    let registered = |url: &str| {
        let worker: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new(url)
                .model(ModelCard::new("qwen").with_alias("qwen-latest"))
                .build(),
        );
        let id = registry.register(Arc::clone(&worker)).unwrap();
        assert!(registry.refresh_models(&worker, vec![ModelCard::new("qwen")]));
        id
    };
    (
        registered("http://first:8080"),
        registered("http://second:8080"),
    )
}

#[test]
fn removing_a_refreshed_aliased_worker_drops_its_alias_when_only_a_plain_peer_remains() {
    let registry = WorkerRegistry::new();
    let aliased: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("http://aliased:8080")
            .model(ModelCard::new("m").with_alias("x"))
            .build(),
    );
    let plain: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("http://plain:8080")
            .model(ModelCard::new("m"))
            .build(),
    );
    let aliased_id = registry.register(Arc::clone(&aliased)).unwrap();
    registry.register(plain).unwrap();
    assert!(registry.refresh_models(&aliased, vec![ModelCard::new("m")]));
    assert_eq!(registry.resolve_model_alias("x").as_deref(), Some("m"));

    assert!(registry.remove(&aliased_id).is_some());
    assert_eq!(registry.resolve_model_alias("x"), None);
    assert!(registry.get_by_model("x").is_empty());
    assert_eq!(registry.get_by_model("m").len(), 1);
}

#[test]
fn replacing_a_refreshed_aliased_worker_releases_its_claim_and_hands_off() {
    let registry = WorkerRegistry::new();
    let aliased: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("http://aliased:8080")
            .model(ModelCard::new("m").with_alias("x"))
            .build(),
    );
    let plain: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("http://plain:8080")
            .model(ModelCard::new("m"))
            .build(),
    );
    let aliased_id = registry.register(Arc::clone(&aliased)).unwrap();
    registry.register(plain).unwrap();
    assert!(registry.refresh_models(&aliased, vec![ModelCard::new("m")]));
    let replacement: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("http://aliased:8080")
            .model(ModelCard::new("m"))
            .build(),
    );
    assert!(registry.replace(&aliased_id, replacement));
    assert_eq!(registry.resolve_model_alias("x"), None);

    let owner: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("http://owner:8080")
            .model(ModelCard::new("m1").with_alias("shared"))
            .build(),
    );
    let contender: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("http://contender:8080")
            .model(ModelCard::new("m2").with_alias("shared"))
            .build(),
    );
    let owner_id = registry.register(Arc::clone(&owner)).unwrap();
    registry.register(Arc::clone(&contender)).unwrap();
    assert!(registry.refresh_models(&contender, vec![ModelCard::new("m2")]));
    let plain_owner: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("http://owner:8080")
            .model(ModelCard::new("m1"))
            .build(),
    );
    assert!(registry.replace(&owner_id, plain_owner));
    assert_eq!(
        registry.resolve_model_alias("shared").as_deref(),
        Some("m2")
    );

    let owner2: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("http://owner2:8080")
            .model(ModelCard::new("k1").with_alias("keep"))
            .build(),
    );
    let contender2: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("http://contender2:8080")
            .model(ModelCard::new("k2").with_alias("keep"))
            .build(),
    );
    let owner2_id = registry.register(owner2).unwrap();
    registry.register(contender2).unwrap();
    let owner2_next: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("http://owner2:8080")
            .model(ModelCard::new("k1").with_alias("keep"))
            .build(),
    );
    assert!(registry.replace(&owner2_id, owner2_next));
    assert_eq!(registry.resolve_model_alias("keep").as_deref(), Some("k1"));

    let local: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("http://local-evict:8080")
            .model(ModelCard::new("base").with_alias("evict"))
            .build(),
    );
    registry.register(local).unwrap();
    let ext: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("https://api.example.com")
            .runtime_type(RuntimeType::External)
            .build(),
    );
    let ext_id = registry.register(Arc::clone(&ext)).unwrap();
    assert!(registry.refresh_models(&ext, vec![ModelCard::new("evict")]));
    let ext_next: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("https://api.example.com")
            .runtime_type(RuntimeType::External)
            .model(ModelCard::new("evict"))
            .build(),
    );
    assert!(registry.replace(&ext_id, ext_next));
    assert_eq!(registry.resolve_model_alias("evict"), None);
    assert!(registry.remove(&ext_id).is_some());
    assert_eq!(registry.resolve_model_alias("evict"), None);
}

#[test]
fn set_models_before_register_tracks_and_releases_alias_claims() {
    let registry = WorkerRegistry::new();
    let plain: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("http://plain:8080")
            .model(ModelCard::new("m"))
            .build(),
    );
    registry.register(plain).unwrap();

    let worker: Arc<dyn Worker> = Arc::new(BasicWorkerBuilder::new("http://pre:8080").build());
    worker.set_models(vec![ModelCard::new("m").with_alias("pre-alias")]);
    let worker_id = registry.register(Arc::clone(&worker)).unwrap();
    assert_eq!(
        registry.resolve_model_alias("pre-alias").as_deref(),
        Some("m")
    );

    assert!(registry.refresh_models(&worker, vec![ModelCard::new("m")]));
    assert_eq!(
        registry.resolve_model_alias("pre-alias").as_deref(),
        Some("m")
    );
    assert_eq!(
        registry
            .resolve_self_hosted_model_alias("pre-alias")
            .as_deref(),
        Some("m")
    );

    assert!(registry.remove(&worker_id).is_some());
    assert_eq!(registry.resolve_model_alias("pre-alias"), None);
    assert_eq!(registry.resolve_self_hosted_model_alias("pre-alias"), None);
}

#[test]
fn external_and_self_hosted_alias_claims_track_ownership_and_handoff() {
    let registry = WorkerRegistry::new();
    let ext: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("https://ext-1.example.com")
            .runtime_type(RuntimeType::External)
            .model(ModelCard::new("m").with_alias("x"))
            .build(),
    );
    let ext_id = registry.register(ext).unwrap();
    assert_eq!(registry.resolve_model_alias("x").as_deref(), Some("m"));
    assert_eq!(registry.resolve_self_hosted_model_alias("x"), None);

    let local: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("http://local-1:8080")
            .model(ModelCard::new("m").with_alias("x"))
            .build(),
    );
    let local_id = registry.register(Arc::clone(&local)).unwrap();
    assert_eq!(
        registry.resolve_self_hosted_model_alias("x").as_deref(),
        Some("m")
    );

    assert!(registry.refresh_models(&local, vec![ModelCard::new("m").with_alias("refresh-only")],));
    assert_eq!(registry.resolve_model_alias("refresh-only"), None);
    assert_eq!(
        registry.resolve_self_hosted_model_alias("x").as_deref(),
        Some("m")
    );

    let local_as_ext: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("http://local-1:8080")
            .runtime_type(RuntimeType::External)
            .model(ModelCard::new("m").with_alias("x"))
            .build(),
    );
    assert!(registry.replace(&local_id, local_as_ext));
    assert_eq!(registry.resolve_model_alias("x").as_deref(), Some("m"));
    assert_eq!(registry.resolve_self_hosted_model_alias("x"), None);

    let local_again: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("http://local-1:8080")
            .model(ModelCard::new("m").with_alias("x"))
            .build(),
    );
    assert!(registry.replace(&local_id, local_again));
    assert_eq!(
        registry.resolve_self_hosted_model_alias("x").as_deref(),
        Some("m")
    );

    assert!(registry.remove(&local_id).is_some());
    assert_eq!(registry.resolve_model_alias("x").as_deref(), Some("m"));
    assert_eq!(registry.resolve_self_hosted_model_alias("x"), None);
    assert!(registry.remove(&ext_id).is_some());
    assert_eq!(registry.resolve_model_alias("x"), None);

    let ext_owner: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("https://ext-owner.example.com")
            .runtime_type(RuntimeType::External)
            .model(ModelCard::new("m1").with_alias("y"))
            .build(),
    );
    let local_contender: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("http://local-contender:8080")
            .model(ModelCard::new("m2").with_alias("y"))
            .build(),
    );
    let ext_owner_id = registry.register(ext_owner).unwrap();
    registry.register(local_contender).unwrap();
    assert_eq!(registry.resolve_model_alias("y").as_deref(), Some("m1"));
    assert_eq!(registry.resolve_self_hosted_model_alias("y"), None);

    assert!(registry.remove(&ext_owner_id).is_some());
    assert_eq!(registry.resolve_model_alias("y").as_deref(), Some("m2"));
    assert_eq!(
        registry.resolve_self_hosted_model_alias("y").as_deref(),
        Some("m2")
    );

    let first: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("http://first-z:8080")
            .model(ModelCard::new("m3").with_alias("z"))
            .build(),
    );
    let first_id = registry.register(first).unwrap();
    let canonical: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("http://canon-z:8080")
            .model(ModelCard::new("z"))
            .build(),
    );
    let canonical_id = registry.register(canonical).unwrap();
    assert_eq!(registry.resolve_model_alias("z"), None);
    assert!(registry.remove(&canonical_id).is_some());
    assert_eq!(registry.resolve_model_alias("z"), None);

    let second: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("http://second-z:8080")
            .model(ModelCard::new("m3").with_alias("z"))
            .build(),
    );
    registry.register(second).unwrap();
    assert_eq!(
        registry.resolve_self_hosted_model_alias("z").as_deref(),
        Some("m3")
    );
    assert!(registry.remove(&first_id).is_some());
    assert_eq!(
        registry.resolve_self_hosted_model_alias("z").as_deref(),
        Some("m3")
    );
}

#[test]
#[tracing_test::traced_test]
fn canonical_model_registered_later_in_batch_warns_when_evicting_pending_alias() {
    let registry = WorkerRegistry::new();
    registry.batch_membership(2, || {
        let aliased: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("http://aliased-batch:8080")
                .model(ModelCard::new("m").with_alias("x"))
                .build(),
        );
        let canonical: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("http://canonical-batch:8080")
                .model(ModelCard::new("x"))
                .build(),
        );
        registry.register(aliased).unwrap();
        registry.register(canonical).unwrap();
    });
    assert_eq!(registry.resolve_model_alias("x"), None);
    assert!(logs_contain(
        "Dropping model alias that collides with a registered model ID"
    ));
}

#[test]
#[tracing_test::traced_test]
fn conflicting_aliases_in_same_batch_warn_for_distinct_losing_targets() {
    let registry = WorkerRegistry::new();
    let a_id = registry.batch_membership(4, || {
        let a: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("http://batch-a:8080")
                .model(ModelCard::new("A").with_alias("x"))
                .build(),
        );
        let b1: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("http://batch-b1:8080")
                .model(ModelCard::new("B").with_alias("x"))
                .build(),
        );
        let b2: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("http://batch-b2:8080")
                .model(ModelCard::new("B").with_alias("x"))
                .build(),
        );
        let c: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("http://batch-c:8080")
                .model(ModelCard::new("C").with_alias("x"))
                .build(),
        );
        let a_id = registry.register(a).unwrap();
        registry.register(b1).unwrap();
        registry.register(b2).unwrap();
        registry.register(c).unwrap();
        a_id
    });

    assert_eq!(registry.resolve_model_alias("x").as_deref(), Some("A"));
    assert!(logs_contain(
        "Model alias already maps to a different canonical model"
    ));
    assert!(logs_contain("ignored_canonical_id=\"B\""));
    assert!(logs_contain("ignored_canonical_id=\"C\""));

    assert!(registry.remove(&a_id).is_some());
    assert_eq!(registry.resolve_model_alias("x").as_deref(), Some("B"));
}

#[test]
fn an_eviction_from_the_index_takes_the_handle_and_not_its_address() {
    let registry = WorkerRegistry::new();
    let built = || -> Arc<dyn Worker> {
        Arc::new(
            BasicWorkerBuilder::new("http://endpoint:8080")
                .model(ModelCard::new("llama"))
                .build(),
        )
    };
    let (leaving, newcomer) = (built(), built());
    registry.add_worker_to_model_index("llama", Arc::clone(&newcomer), WorkerOrigin::Local);

    registry.remove_worker_from_model_index("llama", &leaving);
    let llama = registry.get_by_model("llama");
    assert_eq!(llama.len(), 1);
    assert!(Arc::ptr_eq(&llama[0], &newcomer));

    registry.remove_worker_from_model_index("llama", &newcomer);
    assert!(registry.get_by_model("llama").is_empty());
}

#[test]
fn publishing_again_hands_every_model_a_new_value_over_its_list() {
    let registry = WorkerRegistry::new();
    for (url, model) in [
        ("http://a:8080", "llama"),
        ("http://b:8080", "llama"),
        ("http://c:8080", "qwen"),
    ] {
        let worker = BasicWorkerBuilder::new(url)
            .model(ModelCard::new(model))
            .build();
        registry.register(Arc::new(worker)).unwrap();
    }
    let models = ["llama", "qwen"];
    let before = models.map(|model| registry.generation(model));
    let global = registry.global_generation();
    let mut events = registry.subscribe_events();

    registry.publish_again();

    for (model, was) in models.into_iter().zip(&before) {
        let now = registry.generation(model);
        assert!(!Arc::ptr_eq(was, &now), "{model}: a new value");
        let same_list = Arc::ptr_eq(was.members(), now.members());
        assert!(same_list, "{model}: over the list it held");
    }
    let now = registry.global_generation();
    assert!(!Arc::ptr_eq(&global, &now), "the global value");
    assert_eq!(now.members().len(), 3);
    assert!(events.try_recv().is_err(), "no event");
    assert!(registry.model_generation("phi").is_none());
}

fn worker_overriding(
    url: &str,
    model_id: &str,
    overrides: crate::worker::ResilienceUpdate,
) -> Arc<dyn Worker> {
    use crate::{health::resilience::resolve_resilience, worker::WorkerSpec};

    let (resolved, _breaker) = resolve_resilience(
        &RetryConfig::default(),
        &CircuitBreakerConfig::default(),
        true,
        true,
        &overrides,
    );
    let mut spec = WorkerSpec::new(url);
    spec.resilience = overrides;
    Arc::new(
        BasicWorkerBuilder::from_spec(spec)
            .model(ModelCard::new(model_id))
            .resilience(resolved)
            .build(),
    )
}

fn worker_overriding_retries(url: &str, model_id: &str, max_retries: u32) -> Arc<dyn Worker> {
    worker_overriding(
        url,
        model_id,
        crate::worker::ResilienceUpdate {
            max_retries: Some(max_retries),
            ..Default::default()
        },
    )
}

fn worker_without_override(url: &str, model_id: &str) -> Arc<dyn Worker> {
    Arc::new(
        BasicWorkerBuilder::new(url)
            .model(ModelCard::new(model_id))
            .build(),
    )
}

fn retries_of(registry: &WorkerRegistry, model_id: &str) -> Option<u32> {
    registry
        .get_retry_config(model_id)
        .map(|retry| retry.max_retries)
}

#[test]
fn a_models_retries_follow_the_overrides_its_workers_carry() {
    let registry = WorkerRegistry::new();

    let first = registry
        .register(worker_overriding_retries("http://a:8080", "model", 2))
        .unwrap();
    assert_eq!(retries_of(&registry, "model"), Some(2), "one override");

    let second = registry
        .register(worker_overriding_retries("http://b:8080", "model", 8))
        .unwrap();
    assert_eq!(
        retries_of(&registry, "model"),
        Some(8),
        "the newest registration wins"
    );

    assert!(registry.replace(
        &first,
        worker_overriding_retries("http://a:8080", "model", 2)
    ));
    assert_eq!(
        retries_of(&registry, "model"),
        Some(2),
        "a replacement is the newest registration"
    );

    assert!(registry.remove(&first).is_some());
    assert_eq!(
        retries_of(&registry, "model"),
        Some(8),
        "the override of the worker that stands"
    );

    assert!(registry.replace(&second, worker_without_override("http://b:8080", "model")));
    assert_eq!(
        retries_of(&registry, "model"),
        None,
        "no worker of the model carries an override"
    );
}

#[test]
fn a_removed_workers_retry_override_leaves_with_it() {
    let registry = WorkerRegistry::new();
    let overriding = registry
        .register(worker_overriding_retries("http://a:8080", "model", 8))
        .unwrap();
    registry
        .register(worker_without_override("http://b:8080", "model"))
        .unwrap();
    assert_eq!(retries_of(&registry, "model"), Some(8));

    assert!(registry.remove(&overriding).is_some());

    assert_eq!(retries_of(&registry, "model"), None);
    assert_eq!(registry.get_by_model("model").len(), 1);
}

#[test]
fn a_retry_override_follows_its_worker_to_another_model() {
    let registry = WorkerRegistry::new();
    let mover = registry
        .register(worker_overriding_retries("http://a:8080", "left", 8))
        .unwrap();
    registry
        .register(worker_without_override("http://b:8080", "left"))
        .unwrap();

    assert!(registry.replace(
        &mover,
        worker_overriding_retries("http://a:8080", "joined", 8)
    ));

    assert_eq!(retries_of(&registry, "left"), None);
    assert_eq!(retries_of(&registry, "joined"), Some(8));
}

#[test]
fn a_retry_override_that_turns_retries_off_stays_in_force() {
    let registry = WorkerRegistry::new();
    registry
        .register(worker_overriding(
            "http://a:8080",
            "model",
            crate::worker::ResilienceUpdate {
                disable_retry: Some(true),
                ..Default::default()
            },
        ))
        .unwrap();
    assert_eq!(retries_of(&registry, "model"), Some(1));

    let later = registry
        .register(worker_without_override("http://b:8080", "model"))
        .unwrap();
    assert!(registry.remove(&later).is_some());

    assert_eq!(retries_of(&registry, "model"), Some(1));
}

#[test]
fn a_hosts_own_retry_config_stands_until_an_override_enters() {
    let registry = WorkerRegistry::new();
    let first = registry
        .register(worker_without_override("http://a:8080", "model"))
        .unwrap();
    registry.set_model_retry_config(
        "model",
        RetryConfig {
            max_retries: 5,
            ..RetryConfig::default()
        },
        true,
    );

    registry
        .register(worker_without_override("http://b:8080", "model"))
        .unwrap();
    assert_eq!(
        retries_of(&registry, "model"),
        Some(5),
        "a registration without an override"
    );
    assert!(registry.remove(&first).is_some());
    assert_eq!(
        retries_of(&registry, "model"),
        Some(5),
        "a removal while a worker stays"
    );

    let overriding = registry
        .register(worker_overriding_retries("http://c:8080", "model", 8))
        .unwrap();
    assert_eq!(
        retries_of(&registry, "model"),
        Some(8),
        "a worker with an override enters"
    );
    assert!(registry.remove(&overriding).is_some());
    assert_eq!(
        retries_of(&registry, "model"),
        None,
        "the override left with its worker"
    );
}

#[test]
fn the_retry_allowance_count_follows_every_write_of_the_overrides() {
    use std::sync::atomic::Ordering;

    let registry = WorkerRegistry::new();
    let answers = |step: &str, expected: bool| {
        let walked = registry
            .model_retry_configs
            .iter()
            .filter(|entry| entry.value().config.max_retries > 1)
            .count();
        assert_eq!(
            registry.retry_overrides_allowing.load(Ordering::Relaxed),
            walked,
            "the count against the walk, {step}"
        );
        assert_eq!(walked > 0, expected, "the walk of the map, {step}");
        assert_eq!(
            registry.retry_overrides_stored.load(Ordering::Relaxed),
            registry.model_retry_configs.len(),
            "the stored count against the map, {step}"
        );
        for model in ["held", "settled"] {
            assert_eq!(
                registry.get_retry_config(model),
                registry
                    .model_retry_configs
                    .get(model)
                    .map(|entry| entry.value().config.clone()),
                "the config of {model}, {step}"
            );
        }
        assert_eq!(
            registry.any_model_retry_override_enables_retries(),
            expected,
            "the answer, {step}"
        );
    };
    let host_write = |max_retries: u32, enabled: bool| {
        registry.set_model_retry_config(
            "held",
            RetryConfig {
                max_retries,
                ..RetryConfig::default()
            },
            enabled,
        );
    };
    answers("no override stored", false);

    host_write(3, true);
    answers("a host's write that allows retries", true);
    host_write(3, false);
    answers("a host's write that turns them off", false);
    host_write(4, true);
    answers("a host's write that allows them again", true);

    let last = registry
        .register(worker_without_override("http://a:8080", "held"))
        .unwrap();
    answers("a worker without an override under the host's write", true);
    assert!(registry.remove(&last).is_some());
    answers("the last worker of the model left", false);

    let overriding = registry
        .register(worker_overriding_retries("http://b:8080", "settled", 8))
        .unwrap();
    answers("a worker with an override enters", true);
    let newer = registry
        .register(worker_overriding(
            "http://c:8080",
            "settled",
            crate::worker::ResilienceUpdate {
                disable_retry: Some(true),
                ..Default::default()
            },
        ))
        .unwrap();
    answers("a newer override turns retries off", false);
    assert!(registry.remove(&newer).is_some());
    answers("the older override stands again", true);

    registry
        .register(worker_without_override("http://d:8080", "settled"))
        .unwrap();
    assert!(registry.remove(&overriding).is_some());
    answers("the override left, its model stays", false);

    host_write(3, true);
    let second = registry
        .register(worker_overriding_retries("http://e:8080", "settled", 8))
        .unwrap();
    answers("two models allow retries", true);
    assert!(registry.remove(&second).is_some());
    answers("one of two models still allows retries", true);
    host_write(3, false);
    answers("no model allows retries", false);
}

#[test]
fn side_by_side_changes_of_a_models_workers_end_on_the_newest_override() {
    use std::sync::atomic::{AtomicBool, Ordering};

    const ROUNDS: usize = 200;
    let registry = Arc::new(WorkerRegistry::new());
    let done = Arc::new(AtomicBool::new(false));

    let writers: Vec<_> = (0..3_u32)
        .map(|writer| {
            let registry = Arc::clone(&registry);
            std::thread::spawn(move || {
                let url = format!("http://writer-{writer}:8080");
                for round in 0..ROUNDS {
                    let id = registry
                        .register(worker_overriding_retries(&url, "model", 10 + writer))
                        .unwrap();
                    assert!(registry.replace(&id, worker_without_override(&url, "model")));
                    assert!(registry
                        .replace(&id, worker_overriding_retries(&url, "model", 20 + writer)));
                    if round + 1 < ROUNDS {
                        assert!(registry.remove(&id).is_some());
                    }
                }
            })
        })
        .collect();
    let unending = {
        let registry = Arc::clone(&registry);
        let done = Arc::clone(&done);
        std::thread::spawn(move || {
            while !done.load(Ordering::Relaxed) {
                let id = registry
                    .register(worker_without_override("http://unending:8080", "model"))
                    .unwrap();
                assert!(registry.remove(&id).is_some());
            }
        })
    };
    for writer in writers {
        writer.join().unwrap();
    }
    done.store(true, Ordering::Relaxed);
    unending.join().unwrap();

    let members = registry.get_by_model("model");
    assert_eq!(members.len(), 3);
    let newest = members
        .iter()
        .rev()
        .find_map(|member| member.metadata().spec.resilience.max_retries);
    assert!(newest.is_some());
    assert_eq!(retries_of(&registry, "model"), newest);

    assert_eq!(registry.retry_overrides_allowing.load(Ordering::Relaxed), 1);
    assert!(registry.any_model_retry_override_enables_retries());
    for (id, _) in registry.get_all_with_ids() {
        assert!(registry.remove(&id).is_some());
    }
    assert!(registry.model_retry_configs.is_empty());
    assert_eq!(registry.retry_overrides_allowing.load(Ordering::Relaxed), 0);
    assert!(!registry.any_model_retry_override_enables_retries());
}

fn published_overriding_retries(url: &str, version: u64, max_retries: u32) -> RemoteWorkerState {
    let owner = worker_overriding_retries(url, "model", max_retries);
    let mut state = remote_state(
        "peer-w1",
        url,
        true,
        serde_json::to_vec(&owner.metadata().spec).unwrap(),
    );
    state.version = version;
    state
}

/// A worker imported from a peer gives its model no retry settings, whatever
/// its published spec overrides: an import is built without resolved
/// settings, so the importing node keeps reading its own until a worker
/// registered on it carries an override.
#[test]
fn an_imported_workers_retry_override_gives_its_model_no_settings() {
    let registry = WorkerRegistry::new();
    let url = "http://remote:8080";
    registry.on_remote_worker_state(&published_overriding_retries(url, 1, 8));
    let import_id = registry.get_id_by_url(url).unwrap();
    assert_eq!(registry.origin_of(&import_id), Some(WorkerOrigin::Mesh));
    let import = registry.get(&import_id).unwrap();
    assert_eq!(
        import.metadata().spec.resilience.max_retries,
        Some(8),
        "the import carries the override its owner published"
    );
    assert_eq!(retries_of(&registry, "model"), None);

    let local_id = registry
        .register(worker_overriding_retries("http://local:8080", "model", 4))
        .unwrap();
    assert_eq!(retries_of(&registry, "model"), Some(4));
    registry.on_remote_worker_state(&published_overriding_retries(url, 2, 9));
    assert_eq!(retries_of(&registry, "model"), Some(4));

    assert!(registry.remove(&local_id).is_some());
    assert_eq!(retries_of(&registry, "model"), None);
}

#[test]
fn an_imported_worker_without_a_retry_override_gives_its_model_no_settings() {
    let registry = WorkerRegistry::new();
    let url = "http://remote:8080";
    registry.on_remote_worker_state(&remote_state(
        "peer-w1",
        url,
        true,
        spec_bytes(url, "model", WorkerType::Regular),
    ));
    assert!(registry.get_id_by_url(url).is_some());
    assert_eq!(retries_of(&registry, "model"), None);
}

#[test]
fn a_local_takeover_of_an_import_puts_its_retry_override_in_force() {
    let registry = WorkerRegistry::new();
    let url = "http://remote:8080";
    registry.on_remote_worker_state(&published_overriding_retries(url, 1, 8));
    assert_eq!(retries_of(&registry, "model"), None);

    let id = registry.register_or_replace(worker_overriding_retries(url, "model", 3));
    assert_eq!(registry.origin_of(&id), Some(WorkerOrigin::Local));
    assert_eq!(retries_of(&registry, "model"), Some(3));
}

#[test]
fn a_carried_rebuild_of_an_import_gives_its_model_no_settings() {
    let registry = WorkerRegistry::new();
    let url = "http://remote:8080";
    registry.on_remote_worker_state(&published_overriding_retries(url, 1, 8));
    let id = registry.get_id_by_url(url).unwrap();
    assert_eq!(retries_of(&registry, "model"), None);

    let import = registry.get(&id).unwrap();
    let carried: Arc<dyn Worker> = Arc::new(BasicWorkerBuilder::carrying(&import).build());
    assert!(registry.replace_claiming_local(&id, carried, import.revision()));
    assert_eq!(registry.origin_of(&id), Some(WorkerOrigin::Local));
    assert_eq!(retries_of(&registry, "model"), None);

    let claimed = registry.get(&id).unwrap();
    let carried_again: Arc<dyn Worker> = Arc::new(BasicWorkerBuilder::carrying(&claimed).build());
    assert!(registry.replace(&id, carried_again));
    assert_eq!(retries_of(&registry, "model"), None);

    let id = registry.register_or_replace(worker_overriding_retries(url, "model", 3));
    assert_eq!(registry.origin_of(&id), Some(WorkerOrigin::Local));
    assert_eq!(retries_of(&registry, "model"), Some(3));
}

fn plain_worker(url: &str) -> Arc<dyn Worker> {
    Arc::new(
        BasicWorkerBuilder::new(url)
            .worker_type(WorkerType::Regular)
            .health_config(no_health_check())
            .build(),
    )
}

fn upsert_over_a_removal(
    registry: &WorkerRegistry,
    first: &WorkerId,
    worker: Arc<dyn Worker>,
    meanwhile: impl FnOnce(),
) -> WorkerId {
    upsert_over_a_removal_by(
        registry,
        first,
        || registry.register_or_replace(worker),
        meanwhile,
    )
}

fn upsert_over_a_removal_by(
    registry: &WorkerRegistry,
    first: &WorkerId,
    upsert: impl FnOnce() -> WorkerId + Send,
    meanwhile: impl FnOnce(),
) -> WorkerId {
    use std::{sync::mpsc, time::Duration};

    let pause = || {
        let (reached, at_pause) = mpsc::channel();
        let (resume, resumed) = mpsc::channel();
        registry
            .transition_test_hooks
            .lock()
            .upsert_pauses
            .push_back((reached, resumed));
        (at_pause, resume)
    };
    let (refused, url_free) = (pause(), pause());
    std::thread::scope(|scope| {
        let upsert = scope.spawn(upsert);
        refused
            .0
            .recv_timeout(Duration::from_secs(10))
            .expect("the registration is refused");
        registry
            .remove(first)
            .expect("the removal takes the first worker");
        refused.1.send(()).expect("the upsert waits");
        url_free
            .0
            .recv_timeout(Duration::from_secs(10))
            .expect("the upsert reads its URL free");
        meanwhile();
        url_free.1.send(()).expect("the upsert waits");
        upsert.join().expect("the upsert ends")
    })
}

#[test]
fn an_upsert_whose_url_was_freed_keeps_a_registration_made_meanwhile() {
    let registry = WorkerRegistry::new();
    let url = "http://worker:8080";
    let first = registry
        .register(plain_worker(url))
        .expect("the first worker registers");
    let upserted = plain_worker(url);

    let id = upsert_over_a_removal(&registry, &first, Arc::clone(&upserted), || {
        registry
            .register(plain_worker(url))
            .expect("the URL is free for a registration");
    });

    assert_eq!(registry.len(), 1, "one worker stands at the URL");
    let reached = registry.get_by_url(url).expect("the URL reaches a worker");
    assert!(
        Arc::ptr_eq(&reached, &upserted),
        "the upsert replaced the worker registered meanwhile"
    );
    assert!(
        registry
            .get(&id)
            .is_some_and(|worker| Arc::ptr_eq(&worker, &upserted)),
        "the returned id names the upserted worker"
    );
    registry
        .remove_by_url(url)
        .expect("the URL leads to its worker");
    assert!(
        registry.is_empty(),
        "a removal of the URL leaves no worker behind"
    );
}

#[test]
fn an_upsert_whose_url_was_freed_keeps_a_reservation_made_meanwhile() {
    let registry = WorkerRegistry::new();
    let url = "http://worker:8080";
    let first = registry
        .register(plain_worker(url))
        .expect("the first worker registers");

    let mut reserved = None;
    let id = upsert_over_a_removal(&registry, &first, plain_worker(url), || {
        reserved = Some(registry.reserve_id_for_url(url));
    });

    assert_eq!(
        reserved.as_ref(),
        Some(&id),
        "the worker stands under the id reserved for its URL"
    );
    assert_eq!(registry.len(), 1, "one worker stands at the URL");
}

#[test]
fn an_upsert_whose_url_was_freed_registers_where_nothing_took_the_url_meanwhile() {
    let registry = WorkerRegistry::new();
    let url = "http://worker:8080";
    let first = registry
        .register(plain_worker(url))
        .expect("the first worker registers");
    let upserted = plain_worker(url);

    let id = upsert_over_a_removal(&registry, &first, Arc::clone(&upserted), || {});

    assert_ne!(id, first, "the removed id is not taken again");
    assert!(
        registry
            .get(&id)
            .is_some_and(|worker| Arc::ptr_eq(&worker, &upserted)),
        "the returned id names the upserted worker"
    );
    assert_eq!(registry.len(), 1, "one worker stands at the URL");
}

fn status_of_an_upsert_over_a_drain_marked_meanwhile(clearing_drain: bool) -> WorkerStatus {
    let registry = WorkerRegistry::new();
    let url = "http://worker:8080";
    let first = registry
        .register(plain_worker(url))
        .expect("the first worker registers");
    let upserted = plain_worker(url);
    let handed = Arc::clone(&upserted);

    upsert_over_a_removal_by(
        &registry,
        &first,
        || {
            if clearing_drain {
                registry.register_or_replace_clearing_drain(handed)
            } else {
                registry.register_or_replace(handed)
            }
        },
        || {
            let second = registry
                .register(plain_worker(url))
                .expect("the URL is free for a registration");
            registry
                .transition_status(&second, WorkerStatus::Draining)
                .expect("the worker registered meanwhile is marked");
        },
    );

    let reached = registry.get_by_url(url).expect("the URL reaches a worker");
    assert!(
        Arc::ptr_eq(&reached, &upserted),
        "the upsert replaced the worker registered meanwhile"
    );
    reached.status()
}

#[test]
fn a_clearing_upsert_whose_url_was_freed_clears_a_drain_marked_meanwhile() {
    assert_eq!(
        status_of_an_upsert_over_a_drain_marked_meanwhile(true),
        WorkerStatus::Pending
    );
}

#[test]
fn a_plain_upsert_whose_url_was_freed_keeps_a_drain_marked_meanwhile() {
    assert_eq!(
        status_of_an_upsert_over_a_drain_marked_meanwhile(false),
        WorkerStatus::Draining
    );
}

fn upsert_through_pauses<'a>(
    registry: &WorkerRegistry,
    upsert: impl FnOnce() -> WorkerId + Send,
    steps: Vec<Box<dyn FnOnce() + 'a>>,
) -> WorkerId {
    use std::{sync::mpsc, time::Duration};

    let pauses: Vec<_> = steps
        .iter()
        .map(|_| {
            let (reached, at_pause) = mpsc::channel();
            let (resume, resumed) = mpsc::channel();
            registry
                .transition_test_hooks
                .lock()
                .upsert_pauses
                .push_back((reached, resumed));
            (at_pause, resume)
        })
        .collect();
    std::thread::scope(|scope| {
        let upsert = scope.spawn(upsert);
        for ((at_pause, resume), step) in pauses.into_iter().zip(steps) {
            at_pause
                .recv_timeout(Duration::from_secs(10))
                .expect("the upsert reaches its pause");
            step();
            resume.send(()).expect("the upsert waits");
        }
        upsert.join().expect("the upsert ends")
    })
}

#[test]
fn an_upsert_behind_a_failed_replacement_registers_where_its_worker_was_removed() {
    let registry = WorkerRegistry::new();
    let url = "http://worker:8080";
    let first = registry
        .register(plain_worker(url))
        .expect("the first worker registers");
    let upserted = plain_worker(url);
    let handed = Arc::clone(&upserted);

    let id = upsert_through_pauses(
        &registry,
        || registry.register_or_replace(handed),
        vec![
            Box::new(|| {}) as Box<dyn FnOnce() + '_>,
            Box::new(|| {
                registry
                    .remove(&first)
                    .expect("the removal takes the first worker");
            }),
        ],
    );

    assert_ne!(id, first, "the removed id is not returned");
    assert!(
        registry
            .get(&id)
            .is_some_and(|worker| Arc::ptr_eq(&worker, &upserted)),
        "the returned id names the upserted worker"
    );
    assert_eq!(registry.len(), 1, "one worker stands at the URL");
}

#[test]
fn an_upsert_behind_a_failed_replacement_takes_a_reservation_made_meanwhile() {
    let registry = WorkerRegistry::new();
    let url = "http://worker:8080";
    let first = registry
        .register(plain_worker(url))
        .expect("the first worker registers");
    let upserted = plain_worker(url);
    let handed = Arc::clone(&upserted);

    let mut reserved = None;
    let id = upsert_through_pauses(
        &registry,
        || registry.register_or_replace(handed),
        vec![Box::new(|| {
            registry
                .remove(&first)
                .expect("the removal takes the first worker");
            reserved = Some(registry.reserve_id_for_url(url));
        }) as Box<dyn FnOnce() + '_>],
    );

    assert_eq!(reserved.as_ref(), Some(&id), "the reserved id is returned");
    assert!(
        registry
            .get(&id)
            .is_some_and(|worker| Arc::ptr_eq(&worker, &upserted)),
        "the returned id names the upserted worker"
    );
    assert_eq!(registry.len(), 1, "one worker stands at the URL");
}

#[test]
fn an_upsert_behind_a_failed_replacement_keeps_the_id_where_a_worker_stands() {
    let registry = WorkerRegistry::new();
    let standing = plain_worker("http://other:8080");
    let id = registry
        .register(Arc::clone(&standing))
        .expect("the standing worker registers");
    let url = "http://worker:8080";
    registry.url_to_id.insert(url.to_string(), id.clone());

    let returned = registry.register_or_replace(plain_worker(url));

    assert_eq!(returned, id, "the id the URL is bound to is returned");
    assert!(
        registry
            .get(&id)
            .is_some_and(|worker| Arc::ptr_eq(&worker, &standing)),
        "the standing worker is not replaced"
    );
    assert_eq!(registry.len(), 1, "no worker is added");
}

#[test]
fn an_upsert_behind_a_failed_replacement_replaces_a_worker_that_entered_meanwhile() {
    let registry = WorkerRegistry::new();
    let url = "http://worker:8080";
    let first = registry
        .register(plain_worker(url))
        .expect("the first worker registers");
    let upserted = plain_worker(url);
    let handed = Arc::clone(&upserted);

    let mut reserved = None;
    let id = upsert_through_pauses(
        &registry,
        || registry.register_or_replace(handed),
        vec![
            Box::new(|| {
                registry
                    .remove(&first)
                    .expect("the removal takes the first worker");
                reserved = Some(registry.reserve_id_for_url(url));
            }) as Box<dyn FnOnce() + '_>,
            Box::new(|| {}),
            Box::new(|| {
                registry
                    .register(plain_worker(url))
                    .expect("the owner of the reservation registers");
            }),
        ],
    );

    assert_eq!(reserved.as_ref(), Some(&id), "the reserved id is returned");
    assert!(
        registry
            .get(&id)
            .is_some_and(|worker| Arc::ptr_eq(&worker, &upserted)),
        "the returned id names the upserted worker"
    );
    assert_eq!(registry.len(), 1, "one worker stands at the URL");
}

#[test]
fn an_upsert_behind_a_failed_replacement_starts_over_once_for_each_removal() {
    let registry = WorkerRegistry::new();
    let url = "http://worker:8080";
    let first = registry
        .register(plain_worker(url))
        .expect("the first worker registers");
    let upserted = plain_worker(url);
    let handed = Arc::clone(&upserted);

    let second = std::cell::OnceCell::new();
    let id = upsert_through_pauses(
        &registry,
        || registry.register_or_replace(handed),
        vec![
            Box::new(|| {}) as Box<dyn FnOnce() + '_>,
            Box::new(|| {
                registry
                    .remove(&first)
                    .expect("the removal takes the first worker");
                let entered = registry
                    .register(plain_worker(url))
                    .expect("the second worker registers");
                assert!(second.set(entered).is_ok(), "the second worker enters once");
            }),
            Box::new(|| {}),
            Box::new(|| {}),
            Box::new(|| {
                let entered = second.get().expect("the second worker entered");
                registry
                    .remove(entered)
                    .expect("the removal takes the second worker");
            }),
        ],
    );

    let second = second.into_inner().expect("the second worker entered");
    assert_ne!(id, first, "the first removed id is not returned");
    assert_ne!(id, second, "the second removed id is not returned");
    assert!(
        registry
            .get(&id)
            .is_some_and(|worker| Arc::ptr_eq(&worker, &upserted)),
        "the returned id names the upserted worker"
    );
    assert_eq!(registry.len(), 1, "one worker stands at the URL");
}

#[test]
fn mesh_import_skips_https_inference_pool_workers_and_keeps_http_or_manual_https() {
    use crate::{
        inference_pool::{INFERENCE_POOL_DISCOVERY_PROVIDER, INFERENCE_POOL_LABEL},
        labels::DISCOVERY_PROVIDER_LABEL,
        worker::WorkerSpec,
    };

    let registry = WorkerRegistry::new();

    let mut https_pool = WorkerSpec::new("https://10.0.0.10:8443");
    https_pool.labels.insert(
        DISCOVERY_PROVIDER_LABEL.to_string(),
        INFERENCE_POOL_DISCOVERY_PROVIDER.to_string(),
    );
    https_pool
        .labels
        .insert(INFERENCE_POOL_LABEL.to_string(), "ml/llama".to_string());
    registry.on_remote_worker_state(&remote_state(
        "peer-https-pool",
        "https://10.0.0.10:8443",
        true,
        serde_json::to_vec(&https_pool).unwrap(),
    ));
    assert!(
        registry.get_by_url("https://10.0.0.10:8443").is_none(),
        "https InferencePool workers must not be imported via mesh without local policy"
    );

    let mut http_pool = WorkerSpec::new("http://10.0.0.11:8000");
    http_pool.labels.insert(
        DISCOVERY_PROVIDER_LABEL.to_string(),
        INFERENCE_POOL_DISCOVERY_PROVIDER.to_string(),
    );
    http_pool
        .labels
        .insert(INFERENCE_POOL_LABEL.to_string(), "ml/llama".to_string());
    registry.on_remote_worker_state(&remote_state(
        "peer-http-pool",
        "http://10.0.0.11:8000",
        true,
        serde_json::to_vec(&http_pool).unwrap(),
    ));
    assert!(
        registry.get_by_url("http://10.0.0.11:8000").is_none(),
        "plaintext InferencePool workers must stay host-local and be skipped on mesh import"
    );

    let manual_https = WorkerSpec::new("https://10.0.0.12:8443");
    registry.on_remote_worker_state(&remote_state(
        "peer-manual-https",
        "https://10.0.0.12:8443",
        true,
        serde_json::to_vec(&manual_https).unwrap(),
    ));
    assert!(registry.get_by_url("https://10.0.0.12:8443").is_some());
}

#[test]
fn mesh_imported_worker_uses_shared_default_circuit_breaker() {
    use crate::worker::WorkerSpec;

    let registry = WorkerRegistry::new();
    let expected = CircuitBreakerConfig {
        failure_threshold: 10,
        success_threshold: 3,
        timeout_duration: std::time::Duration::from_secs(60),
        window_duration: std::time::Duration::from_secs(120),
    };
    let spec = WorkerSpec::new("http://remote-spec:8080");
    let spec_bytes = serde_json::to_vec(&spec).expect("spec encodes");

    registry.on_remote_worker_state(&remote_state(
        "peer-bare",
        "http://remote-bare:8080",
        true,
        vec![],
    ));
    registry.on_remote_worker_state(&remote_state(
        "peer-spec",
        "http://remote-spec:8080",
        true,
        spec_bytes,
    ));

    let local = BasicWorkerBuilder::new("http://local:8080").build();
    assert_eq!(local.circuit_breaker_config(), expected);

    for url in ["http://remote-bare:8080", "http://remote-spec:8080"] {
        let imported = registry.get_by_url(url).expect("imported worker");
        let basic = imported
            .as_any()
            .downcast_ref::<BasicWorker>()
            .expect("BasicWorker");
        assert_eq!(
            basic.circuit_breaker_config(),
            local.circuit_breaker_config(),
            "{url}"
        );
        assert_eq!(basic.circuit_breaker_config(), expected, "{url}");
    }
}

#[test]
fn mesh_imported_worker_uses_shared_default_health_config() {
    use crate::worker::{HealthCheckConfig, WorkerSpec};

    let registry = WorkerRegistry::new();
    let expected = HealthCheckConfig {
        timeout_secs: 5,
        check_interval_secs: 60,
        success_threshold: 2,
        failure_threshold: 3,
        disable_health_check: false,
        drain_settle_secs: 5,
    };
    let spec = WorkerSpec::new("http://remote-spec:8080");
    let spec_bytes = serde_json::to_vec(&spec).expect("spec encodes");

    registry.on_remote_worker_state(&remote_state(
        "peer-bare",
        "http://remote-bare:8080",
        true,
        vec![],
    ));
    registry.on_remote_worker_state(&remote_state(
        "peer-spec",
        "http://remote-spec:8080",
        true,
        spec_bytes,
    ));

    let local = BasicWorkerBuilder::new("http://local:8080").build();
    assert_eq!(local.metadata().health_config, expected);

    for url in ["http://remote-bare:8080", "http://remote-spec:8080"] {
        let imported = registry.get_by_url(url).expect("imported worker");
        assert_eq!(
            imported.metadata().health_config,
            local.metadata().health_config,
            "{url}"
        );
        assert_eq!(imported.metadata().health_config, expected, "{url}");
    }
}

fn count_worker_id_eqs<T>(f: impl FnOnce() -> T) -> (T, usize) {
    let before = WORKER_ID_EQ_CALLS.with(std::cell::Cell::get);
    let out = f();
    let after = WORKER_ID_EQ_CALLS.with(std::cell::Cell::get);
    (out, after - before)
}

#[test]
fn worker_id_index_insert_and_remove_are_o1_with_fixed_ids() {
    for fleet_size in [8usize, 64, 512] {
        let mut index = WorkerIdIndex::default();
        let mut ids = Vec::with_capacity(fleet_size);
        for i in 0..fleet_size {
            let id = WorkerId::from_string(format!("worker-{i}"));
            index.insert(id.clone());
            ids.push(id);
        }

        let extra = WorkerId::from_string(format!("worker-extra-{fleet_size}"));
        let ((), insert_eqs) = count_worker_id_eqs(|| index.insert(extra.clone()));
        assert_eq!(index.len(), fleet_size + 1);

        let ((), dup_eqs) = count_worker_id_eqs(|| index.insert(extra.clone()));
        assert_eq!(index.len(), fleet_size + 1);
        assert!(
            dup_eqs > 0,
            "WorkerId::eq is not counting comparisons; bounds below would pass vacuously"
        );

        let mid_idx = fleet_size / 2;
        let back_idx = fleet_size * 3 / 4;
        let (removed_mid, remove_mid_eqs) = count_worker_id_eqs(|| index.remove(&ids[mid_idx]));
        assert!(removed_mid);
        let (removed_back, remove_back_eqs) = count_worker_id_eqs(|| index.remove(&ids[back_idx]));
        assert!(removed_back);
        assert!(index.remove(&extra));
        assert!(!index.remove(&extra));
        assert_eq!(index.len(), fleet_size - 2);

        assert!(
            insert_eqs <= 4 && dup_eqs <= 4,
            "inserting into a {fleet_size}-worker index compared {insert_eqs}/{dup_eqs} worker ids"
        );
        assert!(
            remove_mid_eqs > 0 && remove_back_eqs > 0,
            "WorkerId::eq is not counting comparisons; bounds below would pass vacuously"
        );
        assert!(
            remove_mid_eqs <= 8 && remove_back_eqs <= 8,
            "removing interior entries from a {fleet_size}-worker index compared {remove_mid_eqs}/{remove_back_eqs} worker ids"
        );
    }
}

#[test]
fn removing_or_retyping_a_worker_does_not_scan_type_or_connection_indexes() {
    let mut leave_512 = 0;
    let mut retype_512 = 0;

    for fleet_size in [8usize, 64, 512] {
        let registry = WorkerRegistry::new();
        let mut ids = Vec::with_capacity(fleet_size);
        for index in 0..fleet_size {
            let worker: Arc<dyn Worker> = Arc::new(
                BasicWorkerBuilder::new(format!("http://127.0.0.1:{}", 10_000 + index))
                    .worker_type(WorkerType::Regular)
                    .model(ModelCard::new(format!("model-{index}")))
                    .build(),
            );
            ids.push(registry.register(worker).expect("worker registers"));
        }

        let retype_idx = fleet_size / 2;
        let remove_idx = fleet_size * 3 / 4;

        let retyped: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new(format!("http://127.0.0.1:{}", 10_000 + retype_idx))
                .worker_type(WorkerType::Prefill)
                .connection_mode(ConnectionMode::Grpc)
                .model(ModelCard::new(format!("model-{retype_idx}")))
                .build(),
        );
        let (replaced, retype_eqs) = registry.batch_membership(2, || {
            count_worker_id_eqs(|| registry.replace(&ids[retype_idx], retyped))
        });
        assert!(replaced);

        let (removed, leave_eqs) = registry.batch_membership(2, || {
            count_worker_id_eqs(|| registry.remove(&ids[remove_idx]))
        });
        assert!(removed.is_some());

        if fleet_size == 512 {
            leave_512 = leave_eqs;
            retype_512 = retype_eqs;
        }
    }

    assert!(
        leave_512 > 0 && retype_512 > 0,
        "WorkerId::eq is not counting comparisons; the bounds below would pass vacuously"
    );
    assert!(
        leave_512 <= 64,
        "leaving a 512-worker fleet compared {leave_512} worker ids (linear scan)"
    );
    assert!(
        retype_512 <= 64,
        "retyping a worker in a 512-worker fleet compared {retype_512} worker ids (linear scan)"
    );
}

#[test]
fn worker_id_index_swap_remove_updates_moved_entry_and_handles_retype() {
    let registry = WorkerRegistry::new();
    let mut ids = Vec::new();
    for index in 0..3 {
        let worker: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new(format!("http://127.0.0.1:{}", 11_000 + index))
                .worker_type(WorkerType::Regular)
                .model(ModelCard::new("m"))
                .build(),
        );
        ids.push(registry.register(worker).expect("worker registers"));
    }

    assert!(registry.remove(&ids[0]).is_some());
    assert_eq!(registry.get_by_type(WorkerType::Regular).len(), 2);
    assert_eq!(registry.get_by_connection(ConnectionMode::Http).len(), 2);
    assert_eq!(
        registry
            .type_workers
            .get(&WorkerType::Regular)
            .expect("regular bucket")
            .ids,
        vec![ids[2].clone(), ids[1].clone()]
    );
    assert_eq!(
        registry
            .connection_workers
            .get(&ConnectionMode::Http)
            .expect("http bucket")
            .ids,
        vec![ids[2].clone(), ids[1].clone()]
    );

    assert!(registry.remove(&ids[2]).is_some());
    assert_eq!(registry.get_by_type(WorkerType::Regular).len(), 1);
    assert_eq!(registry.get_by_connection(ConnectionMode::Http).len(), 1);
    assert_eq!(
        registry
            .type_workers
            .get(&WorkerType::Regular)
            .expect("regular bucket")
            .ids,
        vec![ids[1].clone()]
    );
    assert_eq!(
        registry
            .connection_workers
            .get(&ConnectionMode::Http)
            .expect("http bucket")
            .ids,
        vec![ids[1].clone()]
    );
    assert_eq!(registry.get_worker_distribution(), (1, 0));

    let retyped: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("http://127.0.0.1:11001")
            .worker_type(WorkerType::Prefill)
            .connection_mode(ConnectionMode::Grpc)
            .model(ModelCard::new("m"))
            .build(),
    );
    assert!(registry.replace(&ids[1], retyped));
    assert_eq!(registry.get_by_type(WorkerType::Regular).len(), 0);
    assert_eq!(registry.get_by_type(WorkerType::Prefill).len(), 1);
    assert_eq!(registry.get_by_connection(ConnectionMode::Http).len(), 0);
    assert_eq!(registry.get_by_connection(ConnectionMode::Grpc).len(), 1);
    assert!(registry
        .type_workers
        .get(&WorkerType::Regular)
        .expect("regular bucket")
        .ids
        .is_empty());
    assert_eq!(
        registry
            .type_workers
            .get(&WorkerType::Prefill)
            .expect("prefill bucket")
            .ids,
        vec![ids[1].clone()]
    );
    assert!(registry
        .connection_workers
        .get(&ConnectionMode::Http)
        .expect("http bucket")
        .ids
        .is_empty());
    assert_eq!(
        registry
            .connection_workers
            .get(&ConnectionMode::Grpc)
            .expect("grpc bucket")
            .ids,
        vec![ids[1].clone()]
    );
    assert_eq!(registry.get_worker_distribution(), (0, 1));

    assert!(registry.remove(&ids[1]).is_some());
    assert_eq!(registry.get_by_type(WorkerType::Prefill).len(), 0);
    assert_eq!(registry.get_by_connection(ConnectionMode::Grpc).len(), 0);
    assert!(registry
        .type_workers
        .get(&WorkerType::Prefill)
        .expect("prefill bucket")
        .ids
        .is_empty());
    assert!(registry
        .connection_workers
        .get(&ConnectionMode::Grpc)
        .expect("grpc bucket")
        .ids
        .is_empty());
    assert_eq!(registry.get_worker_distribution(), (0, 0));
}

#[test]
fn load_group_summary_tracks_membership_overrides_replaces_and_refreshes() {
    let registry = WorkerRegistry::new();
    let key =
        |model: &str, worker_type: WorkerType, connection_mode: ConnectionMode| WorkerGroupKey {
            model_id: model.to_string(),
            worker_type,
            connection_mode,
        };
    let make = |url: &str,
                models: &[&str],
                worker_type: WorkerType,
                connection_mode: ConnectionMode,
                interval: Option<u64>|
     -> Arc<dyn Worker> {
        let mut spec = crate::worker::WorkerSpec::new(url);
        spec.load_monitor_interval_secs = interval;
        Arc::new(
            BasicWorkerBuilder::from_spec(spec)
                .worker_type(worker_type)
                .connection_mode(connection_mode)
                .models(
                    models
                        .iter()
                        .map(|m| ModelCard::new(*m))
                        .collect::<Vec<_>>(),
                )
                .build(),
        )
    };

    let m1_http = key("m1", WorkerType::Regular, ConnectionMode::Http);
    let m2_http = key("m2", WorkerType::Regular, ConnectionMode::Http);
    let m1_prefill_grpc = key("m1", WorkerType::Prefill, ConnectionMode::Grpc);
    assert_eq!(
        registry.load_group_summary(&m1_http),
        WorkerGroupSummary::default()
    );

    let w1 = make(
        "http://g1:8000",
        &["m1", "m2"],
        WorkerType::Regular,
        ConnectionMode::Http,
        Some(5),
    );
    let w2 = make(
        "http://g2:8000",
        &["m1"],
        WorkerType::Regular,
        ConnectionMode::Http,
        Some(2),
    );
    let w3 = make(
        "http://g3:8000",
        &["m1"],
        WorkerType::Regular,
        ConnectionMode::Http,
        Some(2),
    );
    let id1 = registry.register(Arc::clone(&w1)).unwrap();
    let id2 = registry.register(Arc::clone(&w2)).unwrap();
    let id3 = registry.register(Arc::clone(&w3)).unwrap();

    assert_eq!(
        registry.load_group_summary(&m1_http),
        WorkerGroupSummary {
            member_count: 3,
            min_load_monitor_interval_secs: Some(2),
        }
    );
    assert_eq!(
        registry.load_group_summary(&m2_http),
        WorkerGroupSummary {
            member_count: 1,
            min_load_monitor_interval_secs: Some(5),
        }
    );
    assert_eq!(registry.indexed_group_keys(&w1).len(), 2);

    registry.remove(&id2).unwrap();
    assert_eq!(
        registry.load_group_summary(&m1_http),
        WorkerGroupSummary {
            member_count: 2,
            min_load_monitor_interval_secs: Some(2),
        }
    );
    registry.remove(&id3).unwrap();
    assert_eq!(
        registry.load_group_summary(&m1_http),
        WorkerGroupSummary {
            member_count: 1,
            min_load_monitor_interval_secs: Some(5),
        }
    );

    assert!(registry.refresh_models(&w1, vec![ModelCard::new("m-refreshed")]));
    assert_eq!(registry.load_group_summary(&m1_http).member_count, 1);
    assert_eq!(
        registry
            .load_group_summary(&key(
                "m-refreshed",
                WorkerType::Regular,
                ConnectionMode::Http
            ))
            .member_count,
        0
    );
    let indexed = registry.indexed_group_keys(&w1);
    assert!(indexed.contains(&m1_http));
    assert!(indexed.contains(&m2_http));

    let w1_next = make(
        "http://g1:8000",
        &["m1"],
        WorkerType::Prefill,
        ConnectionMode::Grpc,
        None,
    );
    assert!(registry.replace(&id1, Arc::clone(&w1_next)));
    assert_eq!(
        registry.load_group_summary(&m1_http),
        WorkerGroupSummary::default()
    );
    assert_eq!(
        registry.load_group_summary(&m2_http),
        WorkerGroupSummary::default()
    );
    assert_eq!(
        registry.load_group_summary(&m1_prefill_grpc),
        WorkerGroupSummary {
            member_count: 1,
            min_load_monitor_interval_secs: None,
        }
    );
    assert!(registry.indexed_group_keys(&w1).is_empty());
    assert!(registry.registered_models(&w1).is_none());
    assert!(registry.registered_models(&w1_next).is_some());
    assert_eq!(
        registry.indexed_group_keys(&w1_next),
        vec![m1_prefill_grpc.clone()]
    );
    assert_eq!(registry.load_group_keys(), vec![m1_prefill_grpc.clone()]);

    registry.remove(&id1).unwrap();
    assert!(registry.load_group_keys().is_empty());
    assert!(registry.model_group_summaries.is_empty());
    assert!(registry.worker_indexed_models.is_empty());
    assert!(registry.worker_registered_models.is_empty());
}

#[test]
fn group_summary_stays_aligned_when_generation_build_panics() {
    use std::cell::Cell;

    thread_local! {
        static PANIC_AFTER: Cell<Option<usize>> = const { Cell::new(None) };
    }

    #[derive(Debug)]
    struct PanickingGen(Arc<[Arc<dyn Worker>]>);

    impl Generation for PanickingGen {
        fn of(members: Arc<[Arc<dyn Worker>]>) -> Self {
            if let Some(remaining) = PANIC_AFTER.get() {
                if remaining == 0 {
                    PANIC_AFTER.set(None);
                    panic!("injected generation build failure");
                }
                PANIC_AFTER.set(Some(remaining - 1));
            }
            Self(members)
        }

        fn members(&self) -> &Arc<[Arc<dyn Worker>]> {
            &self.0
        }
    }

    let make = |url: &str, model: &str, interval: Option<u64>| -> Arc<dyn Worker> {
        let mut spec = crate::worker::WorkerSpec::new(url);
        spec.load_monitor_interval_secs = interval;
        Arc::new(
            BasicWorkerBuilder::from_spec(spec)
                .worker_type(WorkerType::Regular)
                .connection_mode(ConnectionMode::Http)
                .model(ModelCard::new(model))
                .build(),
        )
    };
    let key = |model: &str| WorkerGroupKey {
        model_id: model.to_string(),
        worker_type: WorkerType::Regular,
        connection_mode: ConnectionMode::Http,
    };

    let registry = super::WorkerRegistry::<PanickingGen>::new();

    let w_vacant = make("http://panic-vacant:8000", "m-vacant", Some(2));
    PANIC_AFTER.set(Some(0));
    let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        registry.register(Arc::clone(&w_vacant))
    }));
    assert!(res.is_err(), "vacant generation build must unwind");
    assert!(registry.get_by_url("http://panic-vacant:8000").is_some());
    assert!(registry.get_by_model("m-vacant").is_empty());
    assert_eq!(
        registry.load_group_summary(&key("m-vacant")),
        WorkerGroupSummary::default(),
        "vacant add unwind must leave summary empty"
    );
    assert!(
        registry.indexed_group_keys(&w_vacant).is_empty(),
        "vacant add unwind must leave reverse index empty"
    );

    let w_ok = make("http://panic-ok:8000", "m-occ", Some(10));
    let id_ok = registry.register(Arc::clone(&w_ok)).unwrap();
    let w_fail = make("http://panic-fail:8000", "m-occ", Some(2));
    PANIC_AFTER.set(Some(0));
    let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        registry.register(Arc::clone(&w_fail))
    }));
    assert!(res.is_err(), "occupied generation build must unwind");
    assert_eq!(registry.get_by_model("m-occ").len(), 1);
    assert_eq!(
        registry.load_group_summary(&key("m-occ")),
        WorkerGroupSummary {
            member_count: 1,
            min_load_monitor_interval_secs: Some(10),
        },
        "occupied add unwind must keep summary aligned with model_index"
    );
    assert!(
        registry.indexed_group_keys(&w_fail).is_empty(),
        "occupied add unwind must not track failed worker"
    );

    PANIC_AFTER.set(Some(0));
    let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| registry.remove(&id_ok)));
    assert!(res.is_err(), "remove generation build must unwind");
    assert_eq!(registry.get_by_model("m-occ").len(), 1);
    assert_eq!(
        registry.load_group_summary(&key("m-occ")),
        WorkerGroupSummary {
            member_count: 1,
            min_load_monitor_interval_secs: Some(10),
        },
        "remove unwind must keep summary aligned with model_index"
    );
    assert_eq!(registry.indexed_group_keys(&w_ok), vec![key("m-occ")]);

    // Repeat the same panic-alignment invariants inside `batch_membership_atomic`.
    let atomic_reg = super::WorkerRegistry::<PanickingGen>::new();
    let w_av = make("http://panic-atomic-vacant:8000", "m-av", Some(2));
    let w_av2 = make("http://panic-atomic-vacant-2:8000", "m-av", Some(3));
    let mut av_id = None;
    let mut av2_id = None;
    let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        atomic_reg.batch_membership_atomic(2, || {
            av_id = atomic_reg.register(Arc::clone(&w_av));
            av2_id = atomic_reg.register(Arc::clone(&w_av2));
            PANIC_AFTER.set(Some(0));
        });
    }));
    assert!(res.is_err(), "atomic vacant build must unwind");
    assert!(atomic_reg.get_by_model("m-av").is_empty());
    assert_eq!(
        atomic_reg.load_group_summary(&key("m-av")),
        WorkerGroupSummary::default(),
        "atomic vacant add unwind must leave summary empty"
    );
    assert!(
        atomic_reg.indexed_group_keys(&w_av).is_empty(),
        "atomic vacant add unwind must leave reverse index empty"
    );
    if let Some(id) = av_id {
        assert!(atomic_reg.remove(&id).is_some());
    }
    assert_eq!(atomic_reg.get_by_model("m-av").len(), 1);
    assert_eq!(
        atomic_reg.load_group_summary(&key("m-av")),
        WorkerGroupSummary {
            member_count: 1,
            min_load_monitor_interval_secs: Some(3),
        },
        "subsequent write after atomic build panic recovers surviving staged member"
    );
    assert!(atomic_reg.indexed_group_keys(&w_av).is_empty());
    assert_eq!(atomic_reg.indexed_group_keys(&w_av2), vec![key("m-av")]);
    if let Some(id) = av2_id {
        assert!(atomic_reg.remove(&id).is_some());
    }
    assert!(atomic_reg.get_by_model("m-av").is_empty());
    assert_eq!(
        atomic_reg.load_group_summary(&key("m-av")),
        WorkerGroupSummary::default(),
        "removing surviving staged worker must leave no phantom summary"
    );

    let w_aok = make("http://panic-atomic-ok:8000", "m-aocc", Some(10));
    let id_aok = atomic_reg.register(Arc::clone(&w_aok)).unwrap();
    let w_afail = make("http://panic-atomic-fail:8000", "m-aocc", Some(2));
    let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        atomic_reg.batch_membership_atomic(2, || {
            atomic_reg.register(Arc::clone(&w_afail));
            atomic_reg.remove(&id_aok);
            PANIC_AFTER.set(Some(0));
        });
    }));
    assert!(res.is_err(), "atomic occupied build must unwind");
    assert_eq!(atomic_reg.get_by_model("m-aocc").len(), 1);
    assert_eq!(
        atomic_reg.load_group_summary(&key("m-aocc")),
        WorkerGroupSummary {
            member_count: 1,
            min_load_monitor_interval_secs: Some(10),
        },
        "atomic occupied unwind must keep summary aligned with model_index"
    );
    assert!(
        atomic_reg.indexed_group_keys(&w_afail).is_empty(),
        "atomic occupied unwind must not track failed worker"
    );
    assert_eq!(atomic_reg.indexed_group_keys(&w_aok), vec![key("m-aocc")]);
}

#[test]
fn remove_inner_after_worker_leave_keeps_successor_binding_and_metrics_across_release_reservation()
{
    use std::{
        sync::mpsc,
        time::{Duration, Instant},
    };

    let series = worker_series::installed_or_default();
    let recorder = WorkerSeriesRecorder::new(
        PrometheusBuilder::new().build_recorder(),
        Arc::clone(series),
    );
    let url = "http://remove-inner-successor-race:8080";
    let make_worker = || -> Arc<dyn Worker> {
        Arc::new(
            BasicWorkerBuilder::new(url)
                .model(ModelCard::new("m"))
                .health_config(no_health_check())
                .build(),
        )
    };
    let health_listed = || {
        let mut rendered = String::new();
        series.render_into(&mut rendered);
        rendered.lines().any(|line| {
            line.starts_with("smg_worker_health{") && line.contains(&format!("worker=\"{url}\""))
        })
    };

    let registry = WorkerRegistry::new();
    let first = make_worker();
    let old_id = metrics::with_local_recorder(&recorder, || {
        registry
            .register(Arc::clone(&first))
            .expect("first worker registers")
    });
    assert!(!series.is_retired(url));
    assert!(health_listed());

    let successor = make_worker();
    let old_lock = Arc::clone(
        registry
            .worker_mutation_locks
            .get(&old_id)
            .expect("old worker holds a mutation lock")
            .value(),
    );
    let (reached_rx, resume_tx) = registry.arm_after_worker_leave_pause();
    let (step_tx, step_rx) = mpsc::channel();
    registry.arm_reservation_lock_contended(step_tx.clone());

    let (contended, bound_during_pause, new_id) = std::thread::scope(|scope| {
        let remove_handle =
            scope.spawn(|| metrics::with_local_recorder(&recorder, || registry.remove(&old_id)));
        reached_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("remove_inner pauses right after leave_with_flag_lowered");

        let base_refs = Arc::strong_count(&old_lock);
        let release_handle = scope.spawn(|| {
            registry.release_reservation(url);
            let _ = step_tx.send(false);
        });
        let contended = step_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("release_reservation either contended on the lock or finished");
        let bound_during_pause = registry.get_id_by_url_or_reservation(url);

        let register_handle = scope.spawn(|| {
            metrics::with_local_recorder(&recorder, || registry.register(Arc::clone(&successor)))
        });

        let deadline = Instant::now() + Duration::from_secs(5);
        while Arc::strong_count(&old_lock) <= base_refs
            && registry
                .get_id_by_url_or_reservation(url)
                .is_none_or(|id| id == old_id)
        {
            assert!(
                Instant::now() < deadline,
                "concurrent registration did not reach the lock or claim the URL"
            );
            std::thread::yield_now();
        }

        resume_tx.send(()).expect("resume removal");
        assert!(remove_handle.join().expect("removal finishes").is_some());
        release_handle.join().expect("release_reservation finishes");
        let new_id = register_handle
            .join()
            .expect("successor registration finishes")
            .expect("successor registers");
        (contended, bound_during_pause, new_id)
    });

    assert!(
        contended,
        "release_reservation must contend on global_routing_update while remove_inner tears down"
    );
    assert_eq!(
        bound_during_pause,
        Some(old_id.clone()),
        "url_to_id must remain bound to the departing worker until remove_inner retires metrics"
    );
    assert_ne!(new_id, old_id);
    assert_eq!(registry.get_id_by_url(url), Some(new_id.clone()));
    assert!(registry
        .get_by_url(url)
        .is_some_and(|w| Arc::ptr_eq(&w, &successor)));
    assert!(registry.is_current_handle(&successor));
    assert!(
        !series.is_retired(url),
        "successor URL metrics must not be retired"
    );
    assert!(
        health_listed(),
        "successor URL health series must survive teardown"
    );

    metrics::with_local_recorder(&recorder, || {
        assert!(registry.remove(&new_id).is_some());
    });
}

#[test]
fn release_reservation_cannot_unbind_url_during_register_inner_before_workers_insert() {
    use std::{sync::mpsc, time::Duration};

    let series = worker_series::installed_or_default();
    let recorder = WorkerSeriesRecorder::new(
        PrometheusBuilder::new().build_recorder(),
        Arc::clone(series),
    );
    let url = "http://register-inner-release-race:8080";
    let make_worker = || -> Arc<dyn Worker> {
        Arc::new(
            BasicWorkerBuilder::new(url)
                .model(ModelCard::new("m"))
                .health_config(no_health_check())
                .build(),
        )
    };
    let health_listed = || {
        let mut rendered = String::new();
        series.render_into(&mut rendered);
        rendered.lines().any(|line| {
            line.starts_with("smg_worker_health{") && line.contains(&format!("worker=\"{url}\""))
        })
    };

    let registry = WorkerRegistry::new();
    let first = make_worker();
    let second = make_worker();
    let (reached_rx, resume_tx) = registry.arm_before_worker_insert_pause();
    let (step_tx, step_rx) = mpsc::channel();
    registry.arm_reservation_lock_contended(step_tx.clone());

    let (contended, first_id) = std::thread::scope(|scope| {
        let register_handle = scope.spawn(|| {
            metrics::with_local_recorder(&recorder, || registry.register(Arc::clone(&first)))
        });
        reached_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("register_inner pauses right before workers.insert");

        let release_handle = scope.spawn(|| {
            registry.release_reservation(url);
            let _ = step_tx.send(false);
        });
        let contended = step_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("release_reservation either contended on the lock or finished");

        resume_tx.send(()).expect("resume registration");
        let first_id = register_handle
            .join()
            .expect("registration finishes")
            .expect("first worker registers");
        release_handle.join().expect("release_reservation finishes");
        (contended, first_id)
    });

    assert_eq!(
        registry.get_id_by_url(url),
        Some(first_id.clone()),
        "release_reservation must not erase the binding of a worker entering workers"
    );
    assert!(registry
        .get_by_url(url)
        .is_some_and(|w| Arc::ptr_eq(&w, &first)));
    assert!(registry.is_current_handle(&first));
    assert!(
        contended,
        "release_reservation must contend on global_routing_update during register_inner"
    );
    assert!(
        metrics::with_local_recorder(&recorder, || registry.register(second)).is_none(),
        "a same-URL registration must not insert a duplicate worker"
    );
    assert_eq!(registry.len(), 1);
    assert!(!series.is_retired(url));
    assert!(health_listed());
    metrics::with_local_recorder(&recorder, || {
        assert!(registry.remove(&first_id).is_some());
    });
}

#[test]
fn reregistered_worker_visible_in_snapshot_already_has_active_metrics() {
    use std::time::Duration;

    let series = worker_series::installed_or_default();
    let recorder = WorkerSeriesRecorder::new(
        PrometheusBuilder::new().build_recorder(),
        Arc::clone(series),
    );
    let url = "http://reregister-active-metrics-race:8080";
    let make_worker = || -> Arc<dyn Worker> {
        Arc::new(
            BasicWorkerBuilder::new(url)
                .model(ModelCard::new("m"))
                .health_config(no_health_check())
                .build(),
        )
    };
    let unavail_value = || -> Option<f64> {
        let mut rendered = String::new();
        series.render_into(&mut rendered);
        let prefix = format!("smg_kv_events_unavailable{{worker=\"{url}\"}}");
        rendered
            .lines()
            .find(|line| line.starts_with(&prefix))
            .and_then(|line| line.rsplit(' ').next()?.parse().ok())
    };

    let registry = WorkerRegistry::new();
    let first = make_worker();
    let first_id = metrics::with_local_recorder(&recorder, || {
        let id = registry.register(Arc::clone(&first)).expect("first");
        assert!(registry.remove(&id).is_some());
        id
    });
    let _ = first_id;
    assert!(series.is_retired(url), "removed URL starts retired");

    let second = make_worker();
    let (reached_rx, resume_tx) = registry.arm_after_worker_insert_pause();
    let (seen_active, gauge_value, second_id) = std::thread::scope(|scope| {
        let register_handle = scope.spawn(|| {
            metrics::with_local_recorder(&recorder, || registry.register(Arc::clone(&second)))
        });
        reached_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("register_inner pauses right after workers.insert");

        let visible = registry
            .get_all_with_ids()
            .into_iter()
            .any(|(_, w)| Arc::ptr_eq(&w, &second));
        assert!(
            visible,
            "re-registered worker is already visible in snapshot"
        );
        let seen_active = !series.is_retired(url);
        let gauge =
            metrics::with_local_recorder(&recorder, || Metrics::kv_events_unavailable_gauge(url));
        gauge.set(1.0);
        let gauge_value = unavail_value();

        resume_tx.send(()).expect("resume registration");
        let second_id = register_handle
            .join()
            .expect("registration finishes")
            .expect("second worker registers");
        (seen_active, gauge_value, second_id)
    });

    metrics::with_local_recorder(&recorder, || {
        assert!(registry.remove(&second_id).is_some());
    });
    drop((first, second));
    series.run_upkeep();

    assert!(
        seen_active,
        "URL metrics must be active before worker is published in registry.workers"
    );
    assert_eq!(
        gauge_value,
        Some(1.0),
        "gauge captured from snapshot right after workers.insert must not be a no-op"
    );
}

#[test]
fn waiting_release_reservation_preserves_successor_reserved_at_before_model_deindex() {
    use std::{sync::mpsc, time::Duration};

    let registry = WorkerRegistry::new();
    let url = "http://before-deindex-reservation-race:8080";
    let make_worker = || -> Arc<dyn Worker> {
        Arc::new(
            BasicWorkerBuilder::new(url)
                .model(ModelCard::new("m"))
                .health_config(no_health_check())
                .build(),
        )
    };
    let old_id = registry
        .register(make_worker())
        .expect("first worker registers");

    let (leave_reached_rx, leave_resume_tx) = registry.arm_after_worker_leave_pause();
    let (deindex_reached_rx, deindex_resume_tx) = registry.arm_before_model_deindex_pause();
    let (step_tx, step_rx) = mpsc::channel();
    registry.arm_reservation_lock_contended(step_tx.clone());

    let fresh_id = WorkerId::new();
    let contended = std::thread::scope(|scope| {
        let remove_handle = scope.spawn(|| registry.remove(&old_id));
        leave_reached_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("remove_inner pauses right after leave_with_flag_lowered");

        let release_handle = scope.spawn(|| {
            registry.release_reservation(url);
            let _ = step_tx.send(false);
        });
        let contended = step_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("release_reservation contends on global_routing_update");

        leave_resume_tx
            .send(())
            .expect("resume removal to before_model_deindex");
        deindex_reached_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("remove_inner pauses at before_model_deindex after unbinding old_id");
        assert!(registry.get_id_by_url_or_reservation(url).is_none());

        registry.url_to_id.insert(url.to_string(), fresh_id.clone());

        deindex_resume_tx
            .send(())
            .expect("resume removal past before_model_deindex");
        assert!(remove_handle.join().expect("removal finishes").is_some());
        release_handle.join().expect("release_reservation finishes");
        contended
    });

    assert!(contended);
    assert_eq!(
        registry.get_id_by_url_or_reservation(url),
        Some(fresh_id.clone()),
        "a waiting release_reservation must not erase a successor's fresh reservation"
    );
    let successor = make_worker();
    let registered_id = registry
        .register(Arc::clone(&successor))
        .expect("successor registers under its reserved id");
    assert_eq!(registered_id, fresh_id);
    assert!(registry.is_current_handle(&successor));
}

#[test]
fn reserve_id_for_url_waits_for_remove_inner_and_never_returns_departing_id() {
    use std::{sync::mpsc, time::Duration};

    let registry = WorkerRegistry::new();
    let url = "http://reserve-during-removal:8080";
    let first: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new(url)
            .model(ModelCard::new("m"))
            .health_config(no_health_check())
            .build(),
    );
    let old_id = registry.register(first).expect("first worker registers");

    let (reached_rx, resume_tx) = registry.arm_after_worker_leave_pause();
    let (step_tx, step_rx) = mpsc::channel();
    registry.arm_reservation_lock_contended(step_tx.clone());

    let (contended, reserved_id) = std::thread::scope(|scope| {
        let remove_handle = scope.spawn(|| registry.remove(&old_id));
        reached_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("remove_inner pauses right after leave_with_flag_lowered");

        let reserve_handle = scope.spawn(|| {
            let id = registry.reserve_id_for_url(url);
            let _ = step_tx.send(false);
            id
        });
        let contended = step_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("reserve_id_for_url either contended on the lock or returned");

        resume_tx.send(()).expect("resume removal");
        assert!(remove_handle.join().expect("removal finishes").is_some());
        let reserved_id = reserve_handle.join().expect("reserve_id_for_url finishes");
        (contended, reserved_id)
    });

    assert!(
        contended,
        "reserve_id_for_url must wait on global_routing_update during remove_inner"
    );
    assert_ne!(
        reserved_id, old_id,
        "reserve_id_for_url must not return the departing worker's id"
    );
    assert_eq!(
        registry.get_id_by_url_or_reservation(url),
        Some(reserved_id)
    );
}

#[test]
fn release_reservation_drops_unused_reservation_and_keeps_live_worker() {
    let registry = WorkerRegistry::new();
    let url = "http://unused-reservation:8080";
    let _reserved = registry.reserve_id_for_url(url);
    assert!(registry.get_id_by_url_or_reservation(url).is_some());

    registry.release_reservation(url);
    assert!(registry.get_id_by_url_or_reservation(url).is_none());

    let worker: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new(url)
            .model(ModelCard::new("m"))
            .health_config(no_health_check())
            .build(),
    );
    let live_id = registry
        .register(Arc::clone(&worker))
        .expect("worker registers");
    registry.release_reservation(url);
    assert_eq!(registry.get_id_by_url(url), Some(live_id));
    assert!(registry.is_current_handle(&worker));
}

#[test]
fn release_reservation_if_id_drops_only_matching_unused_id() {
    let registry = WorkerRegistry::new();
    let url = "http://id-matched-release:8080";
    let first: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new(url)
            .model(ModelCard::new("m"))
            .health_config(no_health_check())
            .build(),
    );
    let old_id = registry.register(first).expect("first worker registers");
    assert!(registry.remove(&old_id).is_some());

    let retry_id = registry.reserve_id_for_url(url);
    assert_ne!(retry_id, old_id);

    registry.release_reservation_if_id(url, &old_id);
    assert_eq!(
        registry.get_id_by_url_or_reservation(url),
        Some(retry_id.clone()),
        "a stale id release after removal must keep the retry's fresh reservation"
    );

    registry.release_reservation_if_id(url, &retry_id);
    assert!(
        registry.get_id_by_url_or_reservation(url).is_none(),
        "a matching unused reservation is dropped"
    );

    let live: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new(url)
            .model(ModelCard::new("m"))
            .health_config(no_health_check())
            .build(),
    );
    let live_id = registry
        .register(Arc::clone(&live))
        .expect("live worker registers");
    registry.release_reservation_if_id(url, &live_id);
    assert_eq!(registry.get_id_by_url(url), Some(live_id));
    assert!(registry.is_current_handle(&live));
}

fn assert_reimport_survived_teardown(
    registry: &WorkerRegistry,
    id: &WorkerId,
    url: &str,
    events: &mut broadcast::Receiver<WorkerEvent>,
) {
    let current = registry
        .get(id)
        .expect("re-imported worker stays registered under the reused id");
    assert_eq!(registry.get_id_by_url(url), Some(id.clone()));
    assert_eq!(registry.origin_of(id), Some(WorkerOrigin::Mesh));
    assert!(
        registry
            .get_by_type(WorkerType::Regular)
            .iter()
            .any(|w| Arc::ptr_eq(w, &current)),
        "re-imported worker must remain in type_workers"
    );
    assert!(
        registry
            .get_by_connection(ConnectionMode::Http)
            .iter()
            .any(|w| Arc::ptr_eq(w, &current)),
        "re-imported worker must remain in connection_workers"
    );
    assert!(
        registry
            .get_by_model("llama-3")
            .iter()
            .any(|w| Arc::ptr_eq(w, &current)),
        "re-imported worker must remain in model_index"
    );
    assert!(
        registry
            .get_canonical_by_model("llama-3")
            .iter()
            .any(|w| Arc::ptr_eq(w, &current)),
        "re-imported worker must remain in canonical model_index"
    );

    match events.try_recv().expect("first event is Removed") {
        WorkerEvent::Removed { worker_id, .. } => assert_eq!(worker_id, *id),
        other => panic!("expected Removed before Registered, got {other:?}"),
    }
    match events.try_recv().expect("second event is Registered") {
        WorkerEvent::Registered { worker_id, worker } => {
            assert_eq!(worker_id, *id);
            assert!(Arc::ptr_eq(&worker, &current));
        }
        other => panic!("expected Registered after Removed, got {other:?}"),
    }

    assert!(registry.remove(id).is_some());
    assert!(
        registry.worker_mutation_locks.is_empty(),
        "removing the re-imported worker leaves no mutation lock residue"
    );
}

#[test]
fn mesh_reimport_during_removal_teardown_keeps_secondary_indexes_and_event_order() {
    use std::{
        sync::mpsc,
        time::{Duration, Instant},
    };

    let registry = WorkerRegistry::new();
    let url = "http://mesh-reimport-secondary:8080";
    let worker_id_str = "peer-reimport-secondary";
    let initial = remote_state(worker_id_str, url, true, vec![]);
    registry.on_remote_worker_state(&initial);
    let id = WorkerId::from_string(worker_id_str.to_string());
    assert_eq!(registry.get_id_by_url(url), Some(id.clone()));

    let mut events = registry.subscribe_events();
    let (reached_rx, resume_tx) = registry.arm_before_secondary_deindex_pause();
    let mut reimport = remote_state(worker_id_str, url, true, vec![]);
    reimport.version = 2;
    let (done_tx, done_rx) = mpsc::channel();

    std::thread::scope(|scope| {
        let remove_handle = scope.spawn(|| registry.remove_remote(&id));
        reached_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("remove_inner pauses before secondary index cleanup");

        let reimport_handle = scope.spawn(|| {
            registry.on_remote_worker_state(&reimport);
            let _ = done_tx.send(());
        });

        let deadline = Instant::now() + Duration::from_secs(5);
        while registry.mutation_lock_strong_count(&id) < 3 && done_rx.try_recv().is_err() {
            assert!(
                Instant::now() < deadline,
                "mesh re-import neither waited on the removal lock nor finished"
            );
            std::thread::yield_now();
        }

        resume_tx
            .send(())
            .expect("resume remove_inner through secondary index cleanup");
        assert!(remove_handle.join().expect("removal finishes").is_some());
        reimport_handle.join().expect("mesh re-import finishes");
    });

    assert_reimport_survived_teardown(&registry, &id, url, &mut events);
}

#[test]
fn mesh_reimport_at_before_model_deindex_waits_for_removal_lock_and_keeps_all_indexes() {
    use std::{
        sync::mpsc,
        time::{Duration, Instant},
    };

    let registry = WorkerRegistry::new();
    let url = "http://mesh-reimport-model-deindex:8080";
    let worker_id_str = "peer-reimport-model";
    let initial = remote_state(worker_id_str, url, true, vec![]);
    registry.on_remote_worker_state(&initial);
    let id = WorkerId::from_string(worker_id_str.to_string());
    assert_eq!(registry.get_id_by_url(url), Some(id.clone()));
    let original_lock_ptr = Arc::as_ptr(
        registry
            .worker_mutation_locks
            .get(&id)
            .expect("initial worker holds a mutation lock")
            .value(),
    ) as usize;
    let current_lock_ptr = || {
        registry
            .worker_mutation_locks
            .get(&id)
            .map(|entry| Arc::as_ptr(entry.value()) as usize)
    };

    let mut events = registry.subscribe_events();
    let (deindex_reached_rx, deindex_resume_tx) = registry.arm_before_model_deindex_pause();
    let (secondary_reached_rx, secondary_resume_tx) = registry.arm_before_secondary_deindex_pause();
    let mut reimport = remote_state(worker_id_str, url, true, vec![]);
    reimport.version = 2;
    let (done_tx, done_rx) = mpsc::channel();

    let serialized_at_deindex = std::thread::scope(|scope| {
        let remove_handle = scope.spawn(|| registry.remove_remote(&id));
        deindex_reached_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("remove_inner pauses before model deindex");

        let reimport_handle = scope.spawn(|| {
            registry.on_remote_worker_state(&reimport);
            let _ = done_tx.send(());
        });

        let deadline = Instant::now() + Duration::from_secs(5);
        while registry.mutation_lock_strong_count(&id) < 3
            && !(current_lock_ptr().is_some_and(|ptr| ptr != original_lock_ptr)
                && registry.mutation_lock_strong_count(&id) == 2)
        {
            assert!(
                Instant::now() < deadline,
                "mesh re-import did not reach the worker mutation lock"
            );
            std::thread::yield_now();
        }
        let serialized_at_deindex = registry.mutation_lock_strong_count(&id) >= 3;

        deindex_resume_tx
            .send(())
            .expect("resume remove_inner through model deindex");
        secondary_reached_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("remove_inner pauses before secondary index cleanup");

        let deadline = Instant::now() + Duration::from_secs(5);
        while registry.mutation_lock_strong_count(&id) < 3 && done_rx.try_recv().is_err() {
            assert!(
                Instant::now() < deadline,
                "mesh re-import neither stayed blocked on the removal lock nor finished"
            );
            std::thread::yield_now();
        }

        secondary_resume_tx
            .send(())
            .expect("resume remove_inner through secondary index cleanup");
        assert!(remove_handle.join().expect("removal finishes").is_some());
        reimport_handle.join().expect("mesh re-import finishes");
        serialized_at_deindex
    });

    assert!(
        serialized_at_deindex,
        "mesh re-import arriving before model deindex must wait on remove_inner's mutation lock"
    );
    assert_reimport_survived_teardown(&registry, &id, url, &mut events);
}

#[test]
fn remove_inner_reaps_mutation_lock_even_when_waiter_blocks_during_teardown() {
    use std::{
        sync::mpsc,
        time::{Duration, Instant},
    };

    let registry = WorkerRegistry::new();
    let worker: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("http://reap-lock-waiter:8080")
            .model(ModelCard::new("llama-3"))
            .health_config(no_health_check())
            .build(),
    );
    let id = registry.register(worker).expect("worker registers");

    let (reached_rx, resume_tx) = registry.arm_before_secondary_deindex_pause();
    let (done_tx, done_rx) = mpsc::channel();
    let (waited_on_lock, transition) = std::thread::scope(|scope| {
        let remove_handle = scope.spawn(|| registry.remove(&id));
        reached_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("remove_inner pauses before secondary index cleanup");

        let waiter_handle = scope.spawn(|| {
            let outcome = registry.transition_status(&id, WorkerStatus::NotReady);
            let _ = done_tx.send(());
            outcome
        });

        let deadline = Instant::now() + Duration::from_secs(5);
        while registry.mutation_lock_strong_count(&id) < 3 && done_rx.try_recv().is_err() {
            assert!(
                Instant::now() < deadline,
                "concurrent transition neither blocked on the removal lock nor finished"
            );
            std::thread::yield_now();
        }
        let waited_on_lock = registry.mutation_lock_strong_count(&id) >= 3;

        resume_tx.send(()).expect("resume remove_inner");
        assert!(remove_handle.join().expect("removal finishes").is_some());
        let transition = waiter_handle.join().expect("waiter finishes");
        (waited_on_lock, transition)
    });

    assert!(
        waited_on_lock,
        "concurrent transition must wait on remove_inner's mutation lock through teardown"
    );
    assert_eq!(transition, None);
    assert!(
        registry.worker_mutation_locks.is_empty(),
        "mutation lock must be reaped once removal and blocked callers finish"
    );
}

#[test]
fn readiness_observer_removing_worker_during_status_transition_reaps_mutation_lock() {
    use crate::runtime::WorkerReadinessObserver;

    #[derive(Debug)]
    struct RemovingObserver {
        registry: Arc<WorkerRegistry>,
        worker_id: WorkerId,
        removed: AtomicBool,
    }

    impl WorkerReadinessObserver for RemovingObserver {
        fn on_readiness_changed(&self) {
            if self.registry.remove(&self.worker_id).is_some() {
                self.removed.store(true, Ordering::SeqCst);
            }
        }
    }

    let registry = Arc::new(WorkerRegistry::new());
    let worker: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("http://observer-removes-on-transition:8080")
            .model(ModelCard::new("llama-3"))
            .health_config(no_health_check())
            .build(),
    );
    let id = registry
        .register(Arc::clone(&worker))
        .expect("worker registers");
    let observer = Arc::new(RemovingObserver {
        registry: Arc::clone(&registry),
        worker_id: id.clone(),
        removed: AtomicBool::new(false),
    });
    let runtime = worker.runtime_state().expect("basic worker runtime");
    let _obs_guard = runtime
        .register_readiness_observer(Arc::clone(&observer) as Arc<dyn WorkerReadinessObserver>);

    assert_eq!(
        registry.transition_status(&id, WorkerStatus::NotReady),
        Some((WorkerStatus::Ready, WorkerStatus::NotReady))
    );
    assert!(
        observer.removed.load(Ordering::SeqCst),
        "readiness observer must remove the worker during the status transition"
    );
    assert!(registry.get(&id).is_none());
    assert!(
        registry.worker_mutation_locks.is_empty(),
        "mutation lock must be reaped when a readiness observer removes its worker on transition"
    );
}

#[test]
fn release_reservation_removes_idle_mutation_lock_and_preserves_held_or_live_locks() {
    let registry = WorkerRegistry::new();

    let url_a = "http://seeded-release:8080";
    let id_a = registry.reserve_id_for_url(url_a);
    registry
        .worker_mutation_locks
        .insert(id_a.clone(), Arc::new(parking_lot::Mutex::new(())));
    registry.release_reservation(url_a);
    assert!(
        registry.get_id_by_url_or_reservation(url_a).is_none(),
        "release_reservation drops the unused reservation"
    );
    assert!(
        registry.worker_mutation_locks.get(&id_a).is_none(),
        "release_reservation removes the idle mutation lock entry"
    );

    let url_b = "http://seeded-release-if-id:8080";
    let id_b = registry.reserve_id_for_url(url_b);
    registry
        .worker_mutation_locks
        .insert(id_b.clone(), Arc::new(parking_lot::Mutex::new(())));
    let other_id = WorkerId::new();
    registry.release_reservation_if_id(url_b, &other_id);
    assert_eq!(
        registry.get_id_by_url_or_reservation(url_b),
        Some(id_b.clone()),
        "a mismatched id leaves the reservation untouched"
    );
    assert!(
        registry.worker_mutation_locks.get(&id_b).is_some(),
        "a mismatched id leaves the mutation lock untouched"
    );
    registry.release_reservation_if_id(url_b, &id_b);
    assert!(
        registry.get_id_by_url_or_reservation(url_b).is_none(),
        "a matching id drops the unused reservation"
    );
    assert!(
        registry.worker_mutation_locks.get(&id_b).is_none(),
        "a matching id removes the idle mutation lock entry"
    );

    let url_c = "http://held-lock-release:8080";
    let id_c = registry.reserve_id_for_url(url_c);
    let held_ptr = {
        let lock = Arc::new(parking_lot::Mutex::new(()));
        let ptr = Arc::as_ptr(&lock);
        registry.worker_mutation_locks.insert(id_c.clone(), lock);
        ptr
    };
    let transition = registry.with_another_write_before_the_lock(
        |reg| reg.transition_status_if_revision(&id_c, 0, WorkerStatus::NotReady),
        |reg| {
            assert_eq!(
                reg.mutation_lock_strong_count(&id_c),
                2,
                "the paused transition holds a second Arc reference to the lock"
            );
            reg.release_reservation(url_c);
            assert!(
                reg.get_id_by_url_or_reservation(url_c).is_none(),
                "release_reservation still drops the unused URL reservation"
            );
            let current = reg
                .worker_mutation_locks
                .get(&id_c)
                .expect("release_reservation keeps a mutation lock while another caller holds it");
            assert_eq!(
                Arc::as_ptr(current.value()),
                held_ptr,
                "the concurrent caller's lock instance stays in the map"
            );
        },
    );
    assert_eq!(transition, None);
    assert!(
        registry.worker_mutation_locks.get(&id_c).is_none(),
        "the departing caller reaps the mutation lock once it finishes"
    );

    let url_d = "http://live-worker-release:8080";
    let live: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new(url_d)
            .model(ModelCard::new("m"))
            .health_config(no_health_check())
            .build(),
    );
    let live_id = registry
        .register(Arc::clone(&live))
        .expect("live worker registers");
    let live_ptr = Arc::as_ptr(
        registry
            .worker_mutation_locks
            .get(&live_id)
            .expect("live worker holds a mutation lock")
            .value(),
    );
    registry.release_reservation(url_d);
    registry.release_reservation_if_id(url_d, &live_id);
    assert_eq!(registry.get_id_by_url(url_d), Some(live_id.clone()));
    let standing = registry
        .worker_mutation_locks
        .get(&live_id)
        .expect("live worker keeps its mutation lock across release_reservation");
    assert_eq!(Arc::as_ptr(standing.value()), live_ptr);
}

impl<G: Generation> super::WorkerRegistry<G> {
    pub(crate) fn arm_after_model_index_write_pause(
        &self,
    ) -> (test_mpsc::Receiver<()>, test_mpsc::Sender<()>) {
        let (reached_tx, reached_rx) = test_mpsc::channel();
        let (resume_tx, resume_rx) = test_mpsc::channel();
        self.transition_test_hooks.lock().after_model_index_write = Some((reached_tx, resume_rx));
        (reached_rx, resume_tx)
    }

    pub(crate) fn arm_before_model_deindex_pause(
        &self,
    ) -> (test_mpsc::Receiver<()>, test_mpsc::Sender<()>) {
        let (reached_tx, reached_rx) = test_mpsc::channel();
        let (resume_tx, resume_rx) = test_mpsc::channel();
        self.transition_test_hooks.lock().before_model_deindex = Some((reached_tx, resume_rx));
        (reached_rx, resume_tx)
    }

    pub(crate) fn arm_before_secondary_deindex_pause(
        &self,
    ) -> (test_mpsc::Receiver<()>, test_mpsc::Sender<()>) {
        let (reached_tx, reached_rx) = test_mpsc::channel();
        let (resume_tx, resume_rx) = test_mpsc::channel();
        self.transition_test_hooks.lock().before_secondary_deindex = Some((reached_tx, resume_rx));
        (reached_rx, resume_tx)
    }

    pub(crate) fn arm_after_worker_leave_pause(
        &self,
    ) -> (test_mpsc::Receiver<()>, test_mpsc::Sender<()>) {
        let (reached_tx, reached_rx) = test_mpsc::channel();
        let (resume_tx, resume_rx) = test_mpsc::channel();
        self.transition_test_hooks.lock().after_worker_leave = Some((reached_tx, resume_rx));
        (reached_rx, resume_tx)
    }

    pub(crate) fn arm_before_worker_insert_pause(
        &self,
    ) -> (test_mpsc::Receiver<()>, test_mpsc::Sender<()>) {
        let (reached_tx, reached_rx) = test_mpsc::channel();
        let (resume_tx, resume_rx) = test_mpsc::channel();
        self.transition_test_hooks.lock().before_worker_insert = Some((reached_tx, resume_rx));
        (reached_rx, resume_tx)
    }

    pub(crate) fn arm_after_worker_insert_pause(
        &self,
    ) -> (test_mpsc::Receiver<()>, test_mpsc::Sender<()>) {
        let (reached_tx, reached_rx) = test_mpsc::channel();
        let (resume_tx, resume_rx) = test_mpsc::channel();
        self.transition_test_hooks.lock().after_worker_insert = Some((reached_tx, resume_rx));
        (reached_rx, resume_tx)
    }

    pub(crate) fn arm_reservation_lock_contended(&self, tx: test_mpsc::Sender<bool>) {
        self.transition_test_hooks
            .lock()
            .on_reservation_lock_contended = Some(tx);
    }

    pub(super) fn lock_global_for_reservation(&self) -> MutexGuard<'_, FleetUpdate> {
        self.global_routing_update.try_lock().unwrap_or_else(|| {
            if let Some(tx) = self
                .transition_test_hooks
                .lock()
                .on_reservation_lock_contended
                .take()
            {
                let _ = tx.send(true);
            }
            self.global_routing_update.lock()
        })
    }

    pub(crate) fn mutation_lock_strong_count(&self, id: &WorkerId) -> usize {
        self.worker_mutation_locks
            .get(id)
            .map_or(0, |lock| Arc::strong_count(lock.value()))
    }
}

#[test]
fn ranked_dp_bases_track_register_replace_and_remove() {
    let registry = WorkerRegistry::new();
    let base = "http://dp-index:8000";
    assert!(!registry.has_ranked_dp_base(base));

    let plain_id = registry
        .register(Arc::new(
            BasicWorkerBuilder::new(base)
                .connection_mode(ConnectionMode::Http)
                .build(),
        ))
        .unwrap();
    assert!(!registry.has_ranked_dp_base(base));
    assert!(registry.ranked_dp_bases.is_empty());

    let rank0_id = registry
        .register(Arc::new(
            BasicWorkerBuilder::new(base)
                .connection_mode(ConnectionMode::Http)
                .dp_config(0, 2)
                .build(),
        ))
        .unwrap();
    let rank1_id = registry
        .register(Arc::new(
            BasicWorkerBuilder::new(base)
                .connection_mode(ConnectionMode::Http)
                .dp_config(1, 2)
                .build(),
        ))
        .unwrap();
    assert!(registry.has_ranked_dp_base(base));
    assert_eq!(registry.ranked_dp_bases.get(base).map(|c| *c), Some(2));

    assert!(registry.replace(
        &rank0_id,
        Arc::new(
            BasicWorkerBuilder::new(base)
                .connection_mode(ConnectionMode::Http)
                .dp_config(0, 2)
                .build(),
        ),
    ));
    assert_eq!(registry.ranked_dp_bases.get(base).map(|c| *c), Some(2));

    assert!(registry.remove(&rank0_id).is_some());
    assert!(registry.has_ranked_dp_base(base));
    assert_eq!(registry.ranked_dp_bases.get(base).map(|c| *c), Some(1));

    assert!(registry.replace(
        &rank1_id,
        Arc::new(
            BasicWorkerBuilder::new("http://dp-index:8000@1")
                .connection_mode(ConnectionMode::Http)
                .build(),
        ),
    ));
    assert!(!registry.has_ranked_dp_base(base));
    assert!(registry.ranked_dp_bases.is_empty());

    assert!(registry.replace(
        &rank1_id,
        Arc::new(
            BasicWorkerBuilder::new(base)
                .connection_mode(ConnectionMode::Http)
                .dp_config(1, 2)
                .build(),
        ),
    ));
    assert!(registry.has_ranked_dp_base(base));
    assert_eq!(registry.ranked_dp_bases.get(base).map(|c| *c), Some(1));

    assert!(registry.remove(&rank1_id).is_some());
    assert!(!registry.has_ranked_dp_base(base));
    assert!(registry.ranked_dp_bases.is_empty());
    assert!(registry.remove(&plain_id).is_some());
}

#[test]
fn readiness_observer_can_start_atomic_batch_outside_gate() {
    use std::{
        sync::{
            atomic::{AtomicUsize, Ordering},
            mpsc,
        },
        thread,
        time::Duration,
    };

    use crate::runtime::WorkerReadinessObserver;

    #[derive(Debug)]
    struct BatchingObserver {
        registry: Arc<WorkerRegistry>,
        calls: AtomicUsize,
    }

    impl WorkerReadinessObserver for BatchingObserver {
        fn on_readiness_changed(&self) {
            let n = self.calls.fetch_add(1, Ordering::SeqCst);
            if n < 4 {
                self.registry.batch_membership_atomic(2, || {
                    let u1 = format!("http://obs-batch-{n}-a:8080");
                    let u2 = format!("http://obs-batch-{n}-b:8080");
                    let _ = self.registry.register(Arc::new(
                        BasicWorkerBuilder::new(&u1)
                            .model(ModelCard::new("obs-m"))
                            .health_config(no_health_check())
                            .build(),
                    ));
                    let _ = self.registry.register(Arc::new(
                        BasicWorkerBuilder::new(&u2)
                            .model(ModelCard::new("obs-m"))
                            .health_config(no_health_check())
                            .build(),
                    ));
                });
            }
        }
    }

    let (done_tx, done_rx) = mpsc::channel();
    let handle = thread::spawn(move || {
        let registry = Arc::new(WorkerRegistry::new());
        let observer = Arc::new(BatchingObserver {
            registry: Arc::clone(&registry),
            calls: AtomicUsize::new(0),
        });

        let w_remove: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("http://obs-remove:8080")
                .model(ModelCard::new("m"))
                .health_config(no_health_check())
                .build(),
        );
        let id_remove = registry.register(Arc::clone(&w_remove)).expect("reg");
        let _g1 = w_remove
            .runtime_state()
            .expect("rt")
            .register_readiness_observer(Arc::clone(&observer) as Arc<dyn WorkerReadinessObserver>);
        assert!(registry.remove(&id_remove).is_some());

        let w_replace: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("http://obs-replace:8080")
                .model(ModelCard::new("m"))
                .health_config(no_health_check())
                .build(),
        );
        let id_replace = registry.register(Arc::clone(&w_replace)).expect("reg");
        let _g2 = w_replace
            .runtime_state()
            .expect("rt")
            .register_readiness_observer(Arc::clone(&observer) as Arc<dyn WorkerReadinessObserver>);
        let next: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("http://obs-replace:8080")
                .model(ModelCard::new("m"))
                .build(),
        );
        assert_eq!(
            registry.register_or_replace_starting_anew(next, false),
            id_replace
        );

        let w_reg: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("http://obs-register:8080")
                .model(ModelCard::new("m"))
                .health_config(no_health_check())
                .build(),
        );
        let reg_rt = w_reg.runtime_state().expect("rt");
        reg_rt.set_status(WorkerStatus::Failed);
        let _g_reg = reg_rt
            .register_readiness_observer(Arc::clone(&observer) as Arc<dyn WorkerReadinessObserver>);
        assert!(registry.register(Arc::clone(&w_reg)).is_some());

        let w_batch: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("http://obs-batch-remove:8080")
                .model(ModelCard::new("m"))
                .health_config(no_health_check())
                .build(),
        );
        let id_batch = registry.register(Arc::clone(&w_batch)).expect("reg");
        let _g3 = w_batch
            .runtime_state()
            .expect("rt")
            .register_readiness_observer(Arc::clone(&observer) as Arc<dyn WorkerReadinessObserver>);
        registry.batch_membership_atomic(2, || {
            assert!(registry.remove(&id_batch).is_some());
            assert!(registry
                .register(Arc::new(
                    BasicWorkerBuilder::new("http://obs-batch-peer:8080")
                        .model(ModelCard::new("m"))
                        .health_config(no_health_check())
                        .build(),
                ))
                .is_some());
        });

        assert_eq!(observer.calls.load(Ordering::SeqCst), 4);
        assert_eq!(registry.get_by_model("obs-m").len(), 8);
        let _ = done_tx.send(());
    });

    done_rx
        .recv_timeout(Duration::from_secs(3))
        .expect("reentrant readiness observer calling batch_membership_atomic must not deadlock");
    handle.join().expect("worker thread finished");
}

#[test]
fn remove_if_condition_can_register_while_atomic_batch_waits() {
    use std::{sync::mpsc, thread, time::Duration};

    let registry = Arc::new(WorkerRegistry::new());
    let w_a: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("http://reentrant-read-a:8080")
            .model(ModelCard::new("m"))
            .health_config(no_health_check())
            .build(),
    );
    let id_a = registry.register(w_a).expect("register a");

    let (cond_tx, cond_rx) = mpsc::channel();
    let (batch_go_tx, batch_go_rx) = mpsc::channel();
    let (done_tx, done_rx) = mpsc::channel();

    let reg1 = Arc::clone(&registry);
    let id_a_copy = id_a.clone();
    let t1 = thread::spawn(move || {
        let removed = reg1.remove_if(&id_a_copy, |_| {
            let _ = cond_tx.send(());
            let _ = batch_go_rx.recv_timeout(Duration::from_secs(2));
            thread::sleep(Duration::from_millis(50));
            let w_b: Arc<dyn Worker> = Arc::new(
                BasicWorkerBuilder::new("http://reentrant-read-b:8080")
                    .model(ModelCard::new("m"))
                    .health_config(no_health_check())
                    .build(),
            );
            assert!(reg1.register(w_b).is_some());
            true
        });
        assert!(removed.is_some());
        let _ = done_tx.send(());
    });

    cond_rx
        .recv_timeout(Duration::from_secs(3))
        .expect("remove_if condition entered");
    let reg2 = Arc::clone(&registry);
    let (t2_done_tx, t2_done_rx) = mpsc::channel();
    let t2 = thread::spawn(move || {
        let _ = batch_go_tx.send(());
        reg2.batch_membership_atomic(2, || {
            let w_c: Arc<dyn Worker> = Arc::new(
                BasicWorkerBuilder::new("http://reentrant-read-c:8080")
                    .model(ModelCard::new("m"))
                    .health_config(no_health_check())
                    .build(),
            );
            let w_d: Arc<dyn Worker> = Arc::new(
                BasicWorkerBuilder::new("http://reentrant-read-d:8080")
                    .model(ModelCard::new("m"))
                    .health_config(no_health_check())
                    .build(),
            );
            assert!(reg2.register(w_c).is_some());
            assert!(reg2.register(w_d).is_some());
        });
        let _ = t2_done_tx.send(());
    });

    done_rx
        .recv_timeout(Duration::from_secs(3))
        .expect("nested register inside remove_if must not deadlock behind waiting atomic batch");
    t2_done_rx
        .recv_timeout(Duration::from_secs(3))
        .expect("waiting atomic batch must finish once remove_if returns");
    t1.join().expect("t1 finished");
    t2.join().expect("t2 finished");
}

#[test]
#[tracing_test::traced_test]
fn atomic_batch_warns_on_divergent_sampling_defaults() {
    let registry = WorkerRegistry::new();
    registry.batch_membership_atomic(2, || {
        assert!(registry
            .register(worker_with_sampling_defaults(
                "grpc://atomic-samp-a:8080",
                "m-samp",
                WorkerType::Regular,
                ConnectionMode::Grpc,
                Some(r#"{"temperature":0.1}"#),
            ))
            .is_some());
        assert!(registry
            .register(worker_with_sampling_defaults(
                "grpc://atomic-samp-b:8080",
                "m-samp",
                WorkerType::Regular,
                ConnectionMode::Grpc,
                Some(r#"{"temperature":0.9}"#),
            ))
            .is_some());
    });

    logs_assert(|lines: &[&str]| {
        if lines.iter().any(|line| {
            line.contains(
                "Divergent default sampling params reported by workers in the same routing group",
            )
        }) {
            Ok(())
        } else {
            Err("missing divergent default sampling params warning for atomic batch".to_string())
        }
    });
}

#[test]
fn remove_if_condition_rejects_nested_batch_membership_atomic_without_partial_publish() {
    use std::{
        panic::{catch_unwind, AssertUnwindSafe},
        sync::{
            atomic::{AtomicBool, Ordering},
            mpsc,
        },
        thread,
        time::Duration,
    };

    let registry = Arc::new(WorkerRegistry::new());
    let w_a: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("http://nested-atomic-a:8080")
            .model(ModelCard::new("m"))
            .health_config(no_health_check())
            .build(),
    );
    let id_a = registry.register(w_a).expect("register a");

    let (done_tx, done_rx) = mpsc::channel();
    let saw_b_before_c = Arc::new(AtomicBool::new(false));
    let saw_flag = Arc::clone(&saw_b_before_c);
    let reg = Arc::clone(&registry);
    let id_a_copy = id_a.clone();
    let handle = thread::spawn(move || {
        let res = catch_unwind(AssertUnwindSafe(|| {
            reg.remove_if(&id_a_copy, |_| {
                reg.batch_membership_atomic(2, || {
                    let w_b: Arc<dyn Worker> = Arc::new(
                        BasicWorkerBuilder::new("http://nested-atomic-b:8080")
                            .model(ModelCard::new("m"))
                            .health_config(no_health_check())
                            .build(),
                    );
                    let w_c: Arc<dyn Worker> = Arc::new(
                        BasicWorkerBuilder::new("http://nested-atomic-c:8080")
                            .model(ModelCard::new("m"))
                            .health_config(no_health_check())
                            .build(),
                    );
                    assert!(reg.register(w_b).is_some());
                    if reg
                        .get_by_model("m")
                        .iter()
                        .any(|w| w.url() == "http://nested-atomic-b:8080")
                    {
                        saw_flag.store(true, Ordering::SeqCst);
                    }
                    assert!(reg.register(w_c).is_some());
                });
                true
            })
        }));
        let _ = done_tx.send(res.is_err());
    });

    let rejected = done_rx
        .recv_timeout(Duration::from_secs(2))
        .expect("remove_if predicate calling batch_membership_atomic must not deadlock");
    handle.join().expect("remove_if thread finished");
    assert!(
        !saw_b_before_c.load(Ordering::SeqCst),
        "B must never be published before C inside nested batch_membership_atomic"
    );
    assert!(
        rejected,
        "batch_membership_atomic inside remove_if must reject unsupported nesting before executing writes"
    );
    assert!(registry.get(&id_a).is_some(), "A remains registered");
    assert_eq!(registry.get_by_model("m").len(), 1);

    let saw_inner_b = AtomicBool::new(false);
    registry.batch_membership_atomic(3, || {
        let removed = registry.remove_if(&id_a, |_| {
            registry.batch_membership_atomic(2, || {
                let w_b: Arc<dyn Worker> = Arc::new(
                    BasicWorkerBuilder::new("http://nested-atomic-b:8080")
                        .model(ModelCard::new("m"))
                        .health_config(no_health_check())
                        .build(),
                );
                let w_c: Arc<dyn Worker> = Arc::new(
                    BasicWorkerBuilder::new("http://nested-atomic-c:8080")
                        .model(ModelCard::new("m"))
                        .health_config(no_health_check())
                        .build(),
                );
                assert!(registry.register(w_b).is_some());
                if registry
                    .get_by_model("m")
                    .iter()
                    .any(|w| w.url() == "http://nested-atomic-b:8080")
                {
                    saw_inner_b.store(true, Ordering::SeqCst);
                }
                assert!(registry.register(w_c).is_some());
            });
            true
        });
        assert!(removed.is_some());
    });
    assert!(
        !saw_inner_b.load(Ordering::SeqCst),
        "nested batch_membership_atomic inside an outer atomic batch must stay atomic"
    );
    assert!(registry.get(&id_a).is_none());
    assert_eq!(registry.get_by_model("m").len(), 2);
}

#[test]
fn deferred_ready_promotion_cancelled_by_intervening_failed_not_ready_failed_cycle() {
    let registry = WorkerRegistry::new();
    let old_a: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("http://promo-aba-a:8080")
            .worker_type(WorkerType::Regular)
            .model(ModelCard::new("old-a"))
            .health_config(no_health_check())
            .build(),
    );
    let old_c: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("http://promo-aba-c:8080")
            .worker_type(WorkerType::Regular)
            .model(ModelCard::new("old-c"))
            .health_config(no_health_check())
            .build(),
    );
    let id_a = registry.register(Arc::clone(&old_a)).expect("register a");
    let id_c = registry.register(Arc::clone(&old_c)).expect("register c");
    registry.transition_status(&id_a, WorkerStatus::Failed);
    registry.transition_status(&id_c, WorkerStatus::Failed);
    let rev_a = old_a.revision();
    let rev_c = old_c.revision();

    let rep_a: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("http://promo-aba-a:8080")
            .worker_type(WorkerType::Regular)
            .model(ModelCard::new("new-a"))
            .health_config(no_health_check())
            .build(),
    );
    let rep_c: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("http://promo-aba-c:8080")
            .worker_type(WorkerType::Regular)
            .model(ModelCard::new("new-c"))
            .health_config(no_health_check())
            .build(),
    );

    registry.batch_membership_atomic(2, || {
        assert!(registry.replace_claiming_local_unless_draining(&id_a, Arc::clone(&rep_a), rev_a,));
        assert_eq!(
            registry.transition_status(&id_a, WorkerStatus::NotReady),
            Some((WorkerStatus::Failed, WorkerStatus::NotReady))
        );
        assert_eq!(
            registry.transition_status(&id_a, WorkerStatus::Failed),
            Some((WorkerStatus::NotReady, WorkerStatus::Failed))
        );

        assert!(registry.replace_claiming_local_unless_draining(&id_c, Arc::clone(&rep_c), rev_c,));
        rep_c.set_status(WorkerStatus::NotReady);
        rep_c.set_status(WorkerStatus::Failed);
    });

    assert_eq!(
        rep_a.status(),
        WorkerStatus::Failed,
        "intervening Failed -> NotReady -> Failed via transition_status must cancel deferred Ready promotion"
    );
    assert_eq!(
        rep_c.status(),
        WorkerStatus::Failed,
        "intervening Failed -> NotReady -> Failed via direct set_status must cancel deferred Ready promotion"
    );
}

#[test]
fn concurrent_status_change_never_overtakes_atomic_batch_replaced_event() {
    use std::{sync::mpsc, thread, time::Duration};

    let registry = Arc::new(WorkerRegistry::new());
    let old_a: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("http://event-order-a:8080")
            .worker_type(WorkerType::Regular)
            .model(ModelCard::new("old-eo-a"))
            .health_config(no_health_check())
            .build(),
    );
    let old_b: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("http://event-order-b:8080")
            .worker_type(WorkerType::Regular)
            .model(ModelCard::new("old-eo-b"))
            .health_config(no_health_check())
            .build(),
    );
    let id_a = registry.register(Arc::clone(&old_a)).expect("register a");
    let id_b = registry.register(Arc::clone(&old_b)).expect("register b");
    registry.transition_status(&id_a, WorkerStatus::Failed);
    let rev_a = old_a.revision();

    let mut rx = registry.subscribe_events();

    let (reached_tx, reached_rx) = mpsc::channel();
    let (resume_tx, resume_rx) = mpsc::channel();
    registry
        .transition_test_hooks
        .lock()
        .before_atomic_event_flush = Some((reached_tx, resume_rx));

    let rep_a: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("http://event-order-a:8080")
            .worker_type(WorkerType::Regular)
            .model(ModelCard::new("new-eo-a"))
            .health_config(no_health_check())
            .build(),
    );
    let rep_b: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("http://event-order-b:8080")
            .worker_type(WorkerType::Regular)
            .model(ModelCard::new("new-eo-b"))
            .health_config(no_health_check())
            .build(),
    );

    let batch_reg = Arc::clone(&registry);
    let id_a_batch = id_a.clone();
    let id_b_batch = id_b.clone();
    thread::scope(|scope| {
        let writer = scope.spawn(move || {
            batch_reg.batch_membership_atomic(2, || {
                assert!(batch_reg.replace_claiming_local_unless_draining(
                    &id_a_batch,
                    rep_a,
                    rev_a,
                ));
                assert!(batch_reg.replace(&id_b_batch, rep_b));
            });
        });

        reached_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("paused before atomic event flush");

        assert_eq!(
            registry.transition_status(&id_a, WorkerStatus::NotReady),
            Some((WorkerStatus::Ready, WorkerStatus::NotReady))
        );

        resume_tx.send(()).expect("resume event flush");
        writer.join().expect("atomic batch finished");
    });

    let mut events = Vec::new();
    while let Ok(ev) = rx.try_recv() {
        events.push(ev);
    }
    let replaced_pos = events
        .iter()
        .position(|ev| matches!(ev, WorkerEvent::Replaced { worker_id, .. } if *worker_id == id_a))
        .expect("Replaced event for id_a must be delivered");
    let status_pos = events
        .iter()
        .position(|ev| {
            matches!(
                ev,
                WorkerEvent::StatusChanged {
                    worker_id,
                    old_status: WorkerStatus::Ready,
                    new_status: WorkerStatus::NotReady,
                    ..
                } if *worker_id == id_a
            )
        })
        .expect("StatusChanged event for id_a must be delivered");
    assert!(
        replaced_pos < status_pos,
        "StatusChanged must not overtake Replaced (replaced_pos={replaced_pos}, status_pos={status_pos})"
    );
}

#[test]
fn fleet_build_panic_preserves_pending_ready_promotions_and_worker_events() {
    use std::cell::Cell;

    thread_local! {
        static PANIC_AFTER: Cell<Option<usize>> = const { Cell::new(None) };
    }

    #[derive(Debug)]
    struct PanickingGen(Arc<[Arc<dyn Worker>]>);

    impl Generation for PanickingGen {
        fn of(members: Arc<[Arc<dyn Worker>]>) -> Self {
            if let Some(remaining) = PANIC_AFTER.get() {
                if remaining == 0 {
                    PANIC_AFTER.set(None);
                    panic!("injected fleet generation build failure");
                }
                PANIC_AFTER.set(Some(remaining - 1));
            }
            Self(members)
        }

        fn members(&self) -> &Arc<[Arc<dyn Worker>]> {
            &self.0
        }
    }

    let make = |url: &str, model: &str| -> Arc<dyn Worker> {
        Arc::new(
            BasicWorkerBuilder::new(url)
                .worker_type(WorkerType::Regular)
                .model(ModelCard::new(model))
                .health_config(no_health_check())
                .build(),
        )
    };

    let registry = super::WorkerRegistry::<PanickingGen>::new();
    let old_a = make("http://fleet-panic-a:8080", "m-old-a");
    let old_b = make("http://fleet-panic-b:8080", "m-old-b");
    let id_a = registry.register(Arc::clone(&old_a)).expect("register a");
    let id_b = registry.register(Arc::clone(&old_b)).expect("register b");
    registry.transition_status(&id_a, WorkerStatus::Failed);
    let rev_a = old_a.revision();

    let mut rx = registry.subscribe_events();

    let rep_a = make("http://fleet-panic-a:8080", "m-new-a");
    let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        registry.batch_membership_atomic(2, || {
            assert!(registry.replace_claiming_local_unless_draining(
                &id_a,
                Arc::clone(&rep_a),
                rev_a,
            ));
            assert!(registry.remove(&id_b).is_some());
            PANIC_AFTER.set(Some(1));
        });
    }));
    assert!(res.is_err(), "fleet generation build must unwind");
    assert_eq!(
        rep_a.status(),
        WorkerStatus::Failed,
        "promotion must not run while fleet publication failed"
    );
    assert!(
        rx.try_recv().is_err(),
        "events must not deliver before fleet publication succeeds"
    );

    let w_c = make("http://fleet-panic-c:8080", "m-c");
    let id_c = registry.register(w_c).expect("register c");

    assert_eq!(
        rep_a.status(),
        WorkerStatus::Ready,
        "deferred Ready promotion must survive a fleet-build panic and apply on subsequent publication"
    );
    let mut events = Vec::new();
    while let Ok(ev) = rx.try_recv() {
        events.push(ev);
    }
    assert!(
        events
            .iter()
            .any(|ev| matches!(ev, WorkerEvent::Replaced { worker_id, .. } if *worker_id == id_a)),
        "Replaced event for id_a must survive fleet-build panic"
    );
    assert!(
        events
            .iter()
            .any(|ev| matches!(ev, WorkerEvent::Removed { worker_id, .. } if *worker_id == id_b)),
        "Removed event for id_b must survive fleet-build panic"
    );
    assert!(
        events.iter().any(
            |ev| matches!(ev, WorkerEvent::Registered { worker_id, .. } if *worker_id == id_c)
        ),
        "Registered event for id_c must be delivered"
    );
}

#[test]
fn with_current_worker_on_stale_handle_does_not_deadlock_with_atomic_batch() {
    use std::{sync::mpsc, thread, time::Duration};

    let make = |url: &str, model: &str| -> Arc<dyn Worker> {
        Arc::new(
            BasicWorkerBuilder::new(url)
                .worker_type(WorkerType::Regular)
                .model(ModelCard::new(model))
                .health_config(no_health_check())
                .build(),
        )
    };

    let registry = Arc::new(WorkerRegistry::new());
    let old_a = make("http://stale-deadlock-a:8080", "m-old-a");
    let id_a = registry.register(Arc::clone(&old_a)).expect("register a");
    registry.transition_status(&id_a, WorkerStatus::Failed);
    let rev_a = old_a.revision();

    let (url_b, id_b) = (0usize..)
        .find_map(|i| {
            let url = format!("http://stale-deadlock-b-{i}:8080");
            let id = registry.reserve_id_for_url(&url);
            let same_shard = {
                let _pin = registry.workers.get(&id_a);
                registry.workers.try_entry(id.clone()).is_none()
            };
            if same_shard {
                Some((url, id))
            } else {
                registry.release_reservation(&url);
                None
            }
        })
        .expect("found a worker id on the same shard as id_a");

    let rep_a = make("http://stale-deadlock-a:8080", "m-new-a");
    let worker_b = make(&url_b, "m-b");
    let (reached_rx, resume_tx) = registry.arm_before_worker_insert_pause();

    let (batch_done_tx, batch_done_rx) = mpsc::channel();
    let reg_batch = Arc::clone(&registry);
    let id_a_batch = id_a.clone();
    let id_b_batch = id_b.clone();
    let rep_a_batch = Arc::clone(&rep_a);
    let batch_handle = thread::spawn(move || {
        reg_batch.batch_membership_atomic(2, || {
            assert!(reg_batch.replace_claiming_local_unless_draining(
                &id_a_batch,
                rep_a_batch,
                rev_a,
            ));
            assert_eq!(reg_batch.register(worker_b), Some(id_b_batch));
        });
        let _ = batch_done_tx.send(());
    });

    reached_rx
        .recv_timeout(Duration::from_secs(5))
        .expect("atomic batch pauses holding global_routing_update before same-shard insert");

    let (stale_done_tx, stale_done_rx) = mpsc::channel();
    let reg_stale = Arc::clone(&registry);
    let old_a_stale = Arc::clone(&old_a);
    let stale_handle = thread::spawn(move || {
        let res = reg_stale.with_current_worker(&old_a_stale, || ());
        let _ = stale_done_tx.send(res);
    });

    let stale_res = stale_done_rx
        .recv_timeout(Duration::from_secs(2))
        .expect("with_current_worker on stale handle must not block on global_routing_update or deadlock with atomic batch");
    assert_eq!(stale_res, None);

    resume_tx.send(()).expect("resume atomic batch");
    batch_done_rx
        .recv_timeout(Duration::from_secs(5))
        .expect("atomic batch finishes without deadlock");
    stale_handle.join().expect("stale reader thread finished");
    batch_handle.join().expect("atomic batch thread finished");

    assert_eq!(rep_a.status(), WorkerStatus::Ready);
    assert!(registry.get(&id_b).is_some());
}

#[test]
fn fleet_build_panic_drains_pending_ready_promotions_on_status_transition() {
    use std::cell::Cell;

    thread_local! {
        static PANIC_AFTER: Cell<Option<usize>> = const { Cell::new(None) };
    }

    #[derive(Debug)]
    struct PanickingGen(Arc<[Arc<dyn Worker>]>);

    impl Generation for PanickingGen {
        fn of(members: Arc<[Arc<dyn Worker>]>) -> Self {
            if let Some(remaining) = PANIC_AFTER.get() {
                if remaining == 0 {
                    PANIC_AFTER.set(None);
                    panic!("injected fleet generation build failure");
                }
                PANIC_AFTER.set(Some(remaining - 1));
            }
            Self(members)
        }

        fn members(&self) -> &Arc<[Arc<dyn Worker>]> {
            &self.0
        }
    }

    let make = |url: &str, model: &str| -> Arc<dyn Worker> {
        Arc::new(
            BasicWorkerBuilder::new(url)
                .worker_type(WorkerType::Regular)
                .model(ModelCard::new(model))
                .health_config(no_health_check())
                .build(),
        )
    };

    let registry = super::WorkerRegistry::<PanickingGen>::new();
    let old_a = make("http://fleet-panic-status-a:8080", "m-old-a");
    let old_b = make("http://fleet-panic-status-b:8080", "m-old-b");
    let id_a = registry.register(Arc::clone(&old_a)).expect("register a");
    let id_b = registry.register(Arc::clone(&old_b)).expect("register b");
    registry.transition_status(&id_a, WorkerStatus::Failed);
    let rev_a = old_a.revision();

    let mut rx = registry.subscribe_events();
    let rep_a = make("http://fleet-panic-status-a:8080", "m-new-a");
    let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        registry.batch_membership_atomic(2, || {
            assert!(registry.replace_claiming_local_unless_draining(
                &id_a,
                Arc::clone(&rep_a),
                rev_a,
            ));
            PANIC_AFTER.set(Some(1));
        });
    }));
    assert!(res.is_err(), "fleet generation build must unwind");
    assert_eq!(rep_a.status(), WorkerStatus::Failed);

    assert_eq!(
        registry.transition_status(&id_b, WorkerStatus::NotReady),
        Some((WorkerStatus::Ready, WorkerStatus::NotReady))
    );
    assert_eq!(
        rep_a.status(),
        WorkerStatus::Ready,
        "status transition exit must drain deferred Ready promotion after fleet publication"
    );

    let mut events = Vec::new();
    while let Ok(ev) = rx.try_recv() {
        events.push(ev);
    }
    let replaced_pos = events
        .iter()
        .position(|ev| matches!(ev, WorkerEvent::Replaced { worker_id, .. } if *worker_id == id_a))
        .expect("Replaced event for id_a must be delivered");
    let status_pos = events
        .iter()
        .position(|ev| {
            matches!(
                ev,
                WorkerEvent::StatusChanged {
                    worker_id,
                    old_status: WorkerStatus::Ready,
                    new_status: WorkerStatus::NotReady,
                    ..
                } if *worker_id == id_b
            )
        })
        .expect("StatusChanged event for id_b must be delivered");
    assert!(replaced_pos < status_pos);
}

#[test]
fn remove_missing_reserved_worker_in_atomic_batch_with_pending_promotion_does_not_deadlock() {
    use std::{sync::mpsc, thread, time::Duration};

    let make = |url: &str, model: &str| -> Arc<dyn Worker> {
        Arc::new(
            BasicWorkerBuilder::new(url)
                .worker_type(WorkerType::Regular)
                .model(ModelCard::new(model))
                .health_config(no_health_check())
                .build(),
        )
    };

    let registry = Arc::new(WorkerRegistry::new());
    let old_a = make("http://missing-rm-a:8080", "m-old-a");
    let id_a = registry.register(Arc::clone(&old_a)).expect("register a");
    registry.transition_status(&id_a, WorkerStatus::Failed);
    let rev_a = old_a.revision();

    let url_b = "http://missing-rm-b:8080";
    let id_b = registry.reserve_id_for_url(url_b);
    let rep_a = make("http://missing-rm-a:8080", "m-new-a");
    let worker_b = make(url_b, "m-b");

    let (done_tx, done_rx) = mpsc::channel();
    let reg = Arc::clone(&registry);
    let rep_a_batch = Arc::clone(&rep_a);
    let id_a_batch = id_a.clone();
    let id_b_batch = id_b.clone();
    let handle = thread::spawn(move || {
        reg.batch_membership_atomic(2, || {
            assert!(reg.replace_claiming_local_unless_draining(&id_a_batch, rep_a_batch, rev_a));
            assert!(reg.remove(&id_b_batch).is_none());
            assert_eq!(reg.register(worker_b), Some(id_b_batch));
        });
        let _ = done_tx.send(());
    });

    done_rx
        .recv_timeout(Duration::from_secs(2))
        .expect("removing missing reserved worker during atomic batch with pending promotion must not deadlock");
    handle.join().expect("batch thread finished");
    assert_eq!(rep_a.status(), WorkerStatus::Ready);
    assert!(registry.get(&id_b).is_some());
}

#[test]
fn nested_write_in_with_current_worker_drains_pending_promotion_and_events() {
    use std::cell::Cell;

    thread_local! {
        static PANIC_AFTER: Cell<Option<usize>> = const { Cell::new(None) };
    }

    #[derive(Debug)]
    struct PanickingGen(Arc<[Arc<dyn Worker>]>);

    impl Generation for PanickingGen {
        fn of(members: Arc<[Arc<dyn Worker>]>) -> Self {
            if let Some(remaining) = PANIC_AFTER.get() {
                if remaining == 0 {
                    PANIC_AFTER.set(None);
                    panic!("injected fleet generation build failure");
                }
                PANIC_AFTER.set(Some(remaining - 1));
            }
            Self(members)
        }

        fn members(&self) -> &Arc<[Arc<dyn Worker>]> {
            &self.0
        }
    }

    let make = |url: &str, model: &str| -> Arc<dyn Worker> {
        Arc::new(
            BasicWorkerBuilder::new(url)
                .worker_type(WorkerType::Regular)
                .model(ModelCard::new(model))
                .health_config(no_health_check())
                .build(),
        )
    };

    let registry = super::WorkerRegistry::<PanickingGen>::new();
    let old_a = make("http://wcw-drain-a:8080", "m-old-a");
    let old_b = make("http://wcw-drain-b:8080", "m-old-b");
    let id_a = registry.register(Arc::clone(&old_a)).expect("register a");
    let id_b = registry.register(Arc::clone(&old_b)).expect("register b");
    registry.transition_status(&id_a, WorkerStatus::Failed);
    let rev_a = old_a.revision();

    let mut rx = registry.subscribe_events();
    let rep_a = make("http://wcw-drain-a:8080", "m-new-a");
    let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        registry.batch_membership_atomic(2, || {
            assert!(registry.replace_claiming_local_unless_draining(
                &id_a,
                Arc::clone(&rep_a),
                rev_a,
            ));
            PANIC_AFTER.set(Some(1));
        });
    }));
    assert!(res.is_err(), "fleet generation build must unwind");
    assert_eq!(rep_a.status(), WorkerStatus::Failed);

    let inner = registry.with_current_worker(&rep_a, || {
        registry.transition_status(&id_b, WorkerStatus::NotReady)
    });
    assert_eq!(
        inner,
        Some(Some((WorkerStatus::Ready, WorkerStatus::NotReady)))
    );
    assert_eq!(
        rep_a.status(),
        WorkerStatus::Ready,
        "outermost live with_current_worker exit must drain deferred Ready promotion"
    );

    let mut events = Vec::new();
    while let Ok(ev) = rx.try_recv() {
        events.push(ev);
    }
    let replaced_pos = events
        .iter()
        .position(|ev| matches!(ev, WorkerEvent::Replaced { worker_id, .. } if *worker_id == id_a))
        .expect("Replaced event for id_a must be delivered");
    let status_pos = events
        .iter()
        .position(|ev| {
            matches!(
                ev,
                WorkerEvent::StatusChanged {
                    worker_id,
                    old_status: WorkerStatus::Ready,
                    new_status: WorkerStatus::NotReady,
                    ..
                } if *worker_id == id_b
            )
        })
        .expect("StatusChanged event for id_b must be delivered");
    assert!(replaced_pos < status_pos);
}

#[test]
fn panicking_readiness_observer_does_not_bypass_promotion_drain() {
    use std::{
        cell::Cell,
        panic::{catch_unwind, AssertUnwindSafe},
    };

    use crate::runtime::WorkerReadinessObserver;

    thread_local! {
        static PANIC_AFTER: Cell<Option<usize>> = const { Cell::new(None) };
    }

    #[derive(Debug)]
    struct PanickingGen(Arc<[Arc<dyn Worker>]>);

    impl Generation for PanickingGen {
        fn of(members: Arc<[Arc<dyn Worker>]>) -> Self {
            if let Some(remaining) = PANIC_AFTER.get() {
                if remaining == 0 {
                    PANIC_AFTER.set(None);
                    panic!("injected fleet generation build failure");
                }
                PANIC_AFTER.set(Some(remaining - 1));
            }
            Self(members)
        }

        fn members(&self) -> &Arc<[Arc<dyn Worker>]> {
            &self.0
        }
    }

    #[derive(Debug)]
    struct PanickingObserver;

    impl WorkerReadinessObserver for PanickingObserver {
        fn on_readiness_changed(&self) {
            panic!("observer panic on B");
        }
    }

    let make = |url: &str, model: &str| -> Arc<dyn Worker> {
        Arc::new(
            BasicWorkerBuilder::new(url)
                .worker_type(WorkerType::Regular)
                .model(ModelCard::new(model))
                .health_config(no_health_check())
                .build(),
        )
    };

    let registry = super::WorkerRegistry::<PanickingGen>::new();
    let old_a = make("http://obs-panic-a:8080", "m-old-a");
    let old_b = make("http://obs-panic-b:8080", "m-old-b");
    let id_a = registry.register(Arc::clone(&old_a)).expect("register a");
    let id_b = registry.register(Arc::clone(&old_b)).expect("register b");
    registry.transition_status(&id_a, WorkerStatus::Failed);
    let rev_a = old_a.revision();

    let mut rx = registry.subscribe_events();
    let rep_a = make("http://obs-panic-a:8080", "m-new-a");
    let res = catch_unwind(AssertUnwindSafe(|| {
        registry.batch_membership_atomic(2, || {
            assert!(registry.replace_claiming_local_unless_draining(
                &id_a,
                Arc::clone(&rep_a),
                rev_a,
            ));
            PANIC_AFTER.set(Some(1));
        });
    }));
    assert!(res.is_err(), "fleet generation build must unwind");
    assert_eq!(rep_a.status(), WorkerStatus::Failed);

    let _obs = old_b
        .runtime_state()
        .expect("runtime state")
        .register_readiness_observer(Arc::new(PanickingObserver));

    let obs_res = catch_unwind(AssertUnwindSafe(|| {
        registry.transition_status(&id_b, WorkerStatus::NotReady)
    }));
    assert!(obs_res.is_err(), "panicking readiness observer must unwind");
    assert_eq!(
        rep_a.status(),
        WorkerStatus::Ready,
        "deferred Ready promotion must drain before panicking readiness observer unwinds"
    );

    let mut events = Vec::new();
    while let Ok(ev) = rx.try_recv() {
        events.push(ev);
    }
    let replaced_pos = events
        .iter()
        .position(|ev| matches!(ev, WorkerEvent::Replaced { worker_id, .. } if *worker_id == id_a))
        .expect("Replaced event for id_a must be delivered before observer panic");
    let status_pos = events
        .iter()
        .position(|ev| {
            matches!(
                ev,
                WorkerEvent::StatusChanged {
                    worker_id,
                    old_status: WorkerStatus::Ready,
                    new_status: WorkerStatus::NotReady,
                    ..
                } if *worker_id == id_b
            )
        })
        .expect("StatusChanged event for id_b must be delivered before observer panic");
    assert!(replaced_pos < status_pos);
}

#[test]
fn nested_atomic_batch_inside_with_current_worker_after_fleet_panic_does_not_deadlock() {
    use std::{
        cell::Cell,
        panic::{catch_unwind, AssertUnwindSafe},
        sync::{
            atomic::{AtomicBool, Ordering},
            mpsc,
        },
        thread,
        time::Duration,
    };

    thread_local! {
        static PANIC_AFTER: Cell<Option<usize>> = const { Cell::new(None) };
    }

    #[derive(Debug)]
    struct PanickingGen(Arc<[Arc<dyn Worker>]>);

    impl Generation for PanickingGen {
        fn of(members: Arc<[Arc<dyn Worker>]>) -> Self {
            if let Some(remaining) = PANIC_AFTER.get() {
                if remaining == 0 {
                    PANIC_AFTER.set(None);
                    panic!("injected fleet generation build failure");
                }
                PANIC_AFTER.set(Some(remaining - 1));
            }
            Self(members)
        }

        fn members(&self) -> &Arc<[Arc<dyn Worker>]> {
            &self.0
        }
    }

    let make = |url: &str, model: &str| -> Arc<dyn Worker> {
        Arc::new(
            BasicWorkerBuilder::new(url)
                .worker_type(WorkerType::Regular)
                .model(ModelCard::new(model))
                .health_config(no_health_check())
                .build(),
        )
    };

    let registry = Arc::new(super::WorkerRegistry::<PanickingGen>::new());
    let old_a = make("http://wcw-batch-a:8080", "m-old-a");
    let old_b = make("http://wcw-batch-b:8080", "m-old-b");
    let id_a = registry.register(Arc::clone(&old_a)).expect("register a");
    let id_b = registry.register(Arc::clone(&old_b)).expect("register b");
    registry.transition_status(&id_a, WorkerStatus::Failed);
    let rev_a = old_a.revision();

    let mut rx = registry.subscribe_events();
    let rep_a = make("http://wcw-batch-a:8080", "m-new-a");
    let res = catch_unwind(AssertUnwindSafe(|| {
        registry.batch_membership_atomic(2, || {
            assert!(registry.replace_claiming_local_unless_draining(
                &id_a,
                Arc::clone(&rep_a),
                rev_a,
            ));
            assert!(registry.remove(&id_b).is_some());
            PANIC_AFTER.set(Some(1));
        });
    }));
    assert!(res.is_err(), "fleet generation build must unwind");
    assert_eq!(rep_a.status(), WorkerStatus::Failed);

    let (done_tx, done_rx) = mpsc::channel();
    let ran_inner = Arc::new(AtomicBool::new(false));
    let ran_inner_flag = Arc::clone(&ran_inner);
    let reg = Arc::clone(&registry);
    let rep_a_thread = Arc::clone(&rep_a);
    let handle = thread::spawn(move || {
        let res = catch_unwind(AssertUnwindSafe(|| {
            reg.with_current_worker(&rep_a_thread, || {
                reg.batch_membership_atomic(2, || {
                    ran_inner_flag.store(true, Ordering::SeqCst);
                });
            })
        }));
        let _ = done_tx.send(res.is_err());
    });

    let rejected = done_rx
        .recv_timeout(Duration::from_secs(2))
        .expect("nested batch_membership_atomic inside with_current_worker must not deadlock");
    handle.join().expect("nested batch thread finished");
    assert!(
        rejected,
        "same-registry batch_membership_atomic inside with_current_worker must panic before taking the gate"
    );
    assert!(
        !ran_inner.load(Ordering::SeqCst),
        "rejected nested atomic batch must not execute its closure"
    );

    let rev_apply = rep_a.revision();
    let apply_rejected = catch_unwind(AssertUnwindSafe(|| {
        registry.apply_if_revision(&id_a, rev_apply, |_| {
            registry.batch_membership_atomic(2, || {});
            ((), None)
        })
    }))
    .is_err();
    assert!(
        apply_rejected,
        "same-registry batch_membership_atomic inside apply_if_revision must panic"
    );

    let ids = registry.batch_membership_atomic(2, || {
        let w_c = make("http://wcw-batch-c:8080", "m-c");
        let w_d = make("http://wcw-batch-d:8080", "m-d");
        let id_c = registry.register(w_c).expect("register c");
        let id_d = registry.register(w_d).expect("register d");
        (id_c, id_d)
    });

    assert_eq!(
        rep_a.status(),
        WorkerStatus::Ready,
        "subsequent outside atomic batch must drain deferred Ready promotion"
    );

    let mut events = Vec::new();
    while let Ok(ev) = rx.try_recv() {
        events.push(ev);
    }
    let replaced_pos = events
        .iter()
        .position(|ev| matches!(ev, WorkerEvent::Replaced { worker_id, .. } if *worker_id == id_a))
        .expect("Replaced event for id_a must be delivered");
    let removed_pos = events
        .iter()
        .position(|ev| matches!(ev, WorkerEvent::Removed { worker_id, .. } if *worker_id == id_b))
        .expect("Removed event for id_b must be delivered");
    let reg_c_pos = events
        .iter()
        .position(
            |ev| matches!(ev, WorkerEvent::Registered { worker_id, .. } if *worker_id == ids.0),
        )
        .expect("Registered event for id_c must be delivered");
    let reg_d_pos = events
        .iter()
        .position(
            |ev| matches!(ev, WorkerEvent::Registered { worker_id, .. } if *worker_id == ids.1),
        )
        .expect("Registered event for id_d must be delivered");
    assert!(replaced_pos < removed_pos && removed_pos < reg_c_pos && reg_c_pos < reg_d_pos);
}

#[test]
fn model_generation_panic_preserves_pending_models_and_flushes_before_promotion() {
    use std::{
        cell::Cell,
        panic::{catch_unwind, AssertUnwindSafe},
    };

    thread_local! {
        static PANIC_AFTER: Cell<Option<usize>> = const { Cell::new(None) };
    }

    #[derive(Debug)]
    struct PanickingGen(Arc<[Arc<dyn Worker>]>);

    impl Generation for PanickingGen {
        fn of(members: Arc<[Arc<dyn Worker>]>) -> Self {
            if let Some(remaining) = PANIC_AFTER.get() {
                if remaining == 0 {
                    PANIC_AFTER.set(None);
                    panic!("injected model generation build failure");
                }
                PANIC_AFTER.set(Some(remaining - 1));
            }
            Self(members)
        }

        fn members(&self) -> &Arc<[Arc<dyn Worker>]> {
            &self.0
        }
    }

    let make = |url: &str, model: &str| -> Arc<dyn Worker> {
        Arc::new(
            BasicWorkerBuilder::new(url)
                .worker_type(WorkerType::Regular)
                .model(ModelCard::new(model))
                .health_config(no_health_check())
                .build(),
        )
    };

    let registry = super::WorkerRegistry::<PanickingGen>::new();
    let old_a = make("http://model-panic-a:8080", "m-old-a");
    let old_b = make("http://model-panic-b:8080", "m-old-b");
    let id_a = registry.register(Arc::clone(&old_a)).expect("register a");
    let id_b = registry.register(Arc::clone(&old_b)).expect("register b");
    registry.transition_status(&id_a, WorkerStatus::Failed);
    let rev_a = old_a.revision();

    let mut rx = registry.subscribe_events();
    let rep_a = make("http://model-panic-a:8080", "m-new-a");
    let res = catch_unwind(AssertUnwindSafe(|| {
        registry.batch_membership_atomic(2, || {
            assert!(registry.replace_claiming_local_unless_draining(
                &id_a,
                Arc::clone(&rep_a),
                rev_a,
            ));
            PANIC_AFTER.set(Some(0));
        });
    }));
    assert!(res.is_err(), "model generation build must unwind");
    assert_eq!(rep_a.status(), WorkerStatus::Failed);
    assert_eq!(old_a.status(), WorkerStatus::Failed);
    assert_eq!(registry.get_by_model("m-old-a").len(), 1);
    assert!(registry.get_by_model("m-new-a").is_empty());

    // A second model-generation failure must still keep rep_a Failed until indexes publish.
    PANIC_AFTER.set(Some(0));
    let res2 = catch_unwind(AssertUnwindSafe(|| {
        registry.transition_status(&id_b, WorkerStatus::NotReady)
    }));
    assert!(res2.is_err(), "retry model build failure must unwind");
    assert_eq!(
        rep_a.status(),
        WorkerStatus::Failed,
        "Ready promotion must not run while pending model indexes failed to build"
    );
    assert_eq!(registry.get_by_model("m-old-a").len(), 1);

    let inner = registry.with_current_worker(&rep_a, || {
        registry.transition_status(&id_b, WorkerStatus::Failed)
    });
    assert_eq!(
        inner,
        Some(Some((WorkerStatus::NotReady, WorkerStatus::Failed)))
    );
    assert!(
        registry.get_by_model("m-old-a").is_empty(),
        "m-old-a must be removed before promoting shared runtime to Ready"
    );
    let new_a_workers = registry.get_by_model("m-new-a");
    assert_eq!(new_a_workers.len(), 1);
    assert!(Arc::ptr_eq(&new_a_workers[0], &rep_a));
    assert_eq!(rep_a.status(), WorkerStatus::Ready);

    let mut events = Vec::new();
    while let Ok(ev) = rx.try_recv() {
        events.push(ev);
    }
    let replaced_pos = events
        .iter()
        .position(|ev| matches!(ev, WorkerEvent::Replaced { worker_id, .. } if *worker_id == id_a))
        .expect("Replaced event for id_a must be delivered");
    let status_pos = events
        .iter()
        .position(|ev| {
            matches!(
                ev,
                WorkerEvent::StatusChanged {
                    worker_id,
                    new_status: WorkerStatus::Failed,
                    ..
                } if *worker_id == id_b
            )
        })
        .expect("StatusChanged event for id_b must be delivered");
    assert!(replaced_pos < status_pos);
}

#[test]
fn explicit_same_status_failed_transition_cancels_deferred_ready_promotion() {
    use std::{
        cell::Cell,
        panic::{catch_unwind, AssertUnwindSafe},
    };

    thread_local! {
        static PANIC_AFTER: Cell<Option<usize>> = const { Cell::new(None) };
    }

    #[derive(Debug)]
    struct PanickingGen(Arc<[Arc<dyn Worker>]>);

    impl Generation for PanickingGen {
        fn of(members: Arc<[Arc<dyn Worker>]>) -> Self {
            if let Some(remaining) = PANIC_AFTER.get() {
                if remaining == 0 {
                    PANIC_AFTER.set(None);
                    panic!("injected fleet generation build failure");
                }
                PANIC_AFTER.set(Some(remaining - 1));
            }
            Self(members)
        }

        fn members(&self) -> &Arc<[Arc<dyn Worker>]> {
            &self.0
        }
    }

    let make = |url: &str, model: &str| -> Arc<dyn Worker> {
        Arc::new(
            BasicWorkerBuilder::new(url)
                .worker_type(WorkerType::Regular)
                .model(ModelCard::new(model))
                .health_config(no_health_check())
                .build(),
        )
    };

    // Case 1: explicit same-status Failed inside an open atomic batch cancels queued promotion.
    let reg = WorkerRegistry::new();
    let old_b = make("http://same-status-b:8080", "m-old-b");
    let id_b = reg.register(Arc::clone(&old_b)).expect("register b");
    reg.transition_status(&id_b, WorkerStatus::Failed);
    let rev_b = old_b.revision();

    let mut rx = reg.subscribe_events();
    let rep_b = make("http://same-status-b:8080", "m-new-b");
    let w_c = make("http://same-status-c:8080", "m-c");
    let id_c = reg.batch_membership_atomic(2, || {
        assert!(reg.replace_claiming_local_unless_draining(&id_b, Arc::clone(&rep_b), rev_b));
        let id_c = reg.register(w_c).expect("register c");
        assert_eq!(reg.transition_status(&id_b, WorkerStatus::Failed), None);
        id_c
    });
    assert_eq!(
        rep_b.status(),
        WorkerStatus::Failed,
        "explicit same-status Failed transition in batch must cancel pending Ready promotion"
    );
    let mut events = Vec::new();
    while let Ok(ev) = rx.try_recv() {
        events.push(ev);
    }
    assert!(events
        .iter()
        .any(|ev| matches!(ev, WorkerEvent::Replaced { worker_id, .. } if *worker_id == id_b)));
    assert!(events
        .iter()
        .any(|ev| matches!(ev, WorkerEvent::Registered { worker_id, .. } if *worker_id == id_c)));

    // Case 2: explicit same-status Failed while promotion is deferred under with_current_worker.
    let reg2 = super::WorkerRegistry::<PanickingGen>::new();
    let w_a = make("http://same-status2-a:8080", "m-a");
    let old_b2 = make("http://same-status2-b:8080", "m-old-b2");
    let w_c2 = make("http://same-status2-c:8080", "m-c2");
    let _id_a = reg2.register(Arc::clone(&w_a)).expect("register a");
    let id_b2 = reg2.register(Arc::clone(&old_b2)).expect("register b2");
    let id_c2 = reg2.register(Arc::clone(&w_c2)).expect("register c2");
    reg2.transition_status(&id_b2, WorkerStatus::Failed);
    let rev_b2 = old_b2.revision();

    let mut rx2 = reg2.subscribe_events();
    let rep_b2 = make("http://same-status2-b:8080", "m-new-b2");
    let res = catch_unwind(AssertUnwindSafe(|| {
        reg2.batch_membership_atomic(2, || {
            assert!(reg2.replace_claiming_local_unless_draining(
                &id_b2,
                Arc::clone(&rep_b2),
                rev_b2,
            ));
            PANIC_AFTER.set(Some(1));
        });
    }));
    assert!(res.is_err(), "fleet build must unwind");

    let ran = reg2.with_current_worker(&w_a, || {
        assert_eq!(
            reg2.transition_status(&id_c2, WorkerStatus::NotReady),
            Some((WorkerStatus::Ready, WorkerStatus::NotReady))
        );
        assert_eq!(reg2.transition_status(&id_b2, WorkerStatus::Failed), None);
    });
    assert_eq!(ran, Some(()));
    assert_eq!(
        rep_b2.status(),
        WorkerStatus::Failed,
        "explicit same-status Failed under outer lock must cancel deferred Ready promotion"
    );

    let mut events2 = Vec::new();
    while let Ok(ev) = rx2.try_recv() {
        events2.push(ev);
    }
    let rep_pos = events2
        .iter()
        .position(|ev| matches!(ev, WorkerEvent::Replaced { worker_id, .. } if *worker_id == id_b2))
        .expect("Replaced event for id_b2 must still drain after promotion cancellation");
    let status_pos = events2
        .iter()
        .position(
            |ev| matches!(ev, WorkerEvent::StatusChanged { worker_id, .. } if *worker_id == id_c2),
        )
        .expect("StatusChanged event for id_c2 must still drain");
    assert!(rep_pos < status_pos);
}

#[test]
fn different_registry_atomic_batch_inside_with_current_worker_flushes_immediately() {
    let make = |url: &str, model: &str| -> Arc<dyn Worker> {
        Arc::new(
            BasicWorkerBuilder::new(url)
                .worker_type(WorkerType::Regular)
                .model(ModelCard::new(model))
                .health_config(no_health_check())
                .build(),
        )
    };

    let reg_r = WorkerRegistry::new();
    let reg_s = WorkerRegistry::new();

    let w_a = make("http://cross-reg-a:8080", "m-a");
    let _id_a = reg_r.register(Arc::clone(&w_a)).expect("register a in R");

    let old_b = make("http://cross-reg-b:8080", "m-old-b");
    let id_b = reg_s.register(Arc::clone(&old_b)).expect("register b in S");
    reg_s.transition_status(&id_b, WorkerStatus::Failed);
    let rev_b = old_b.revision();

    let mut rx_s = reg_s.subscribe_events();
    let rep_b = make("http://cross-reg-b:8080", "m-new-b");
    let w_c = make("http://cross-reg-c:8080", "m-c");

    let id_c = reg_r
        .with_current_worker(&w_a, || {
            reg_s.batch_membership_atomic(2, || {
                assert!(reg_s.replace_claiming_local_unless_draining(
                    &id_b,
                    Arc::clone(&rep_b),
                    rev_b,
                ));
                reg_s.register(w_c).expect("register c in S")
            })
        })
        .expect("w_a is current in R");

    assert_eq!(
        rep_b.status(),
        WorkerStatus::Ready,
        "R's mutation lock must not suppress S's promotion flush"
    );

    let mut events = Vec::new();
    while let Ok(ev) = rx_s.try_recv() {
        events.push(ev);
    }
    let rep_pos = events
        .iter()
        .position(|ev| matches!(ev, WorkerEvent::Replaced { worker_id, .. } if *worker_id == id_b))
        .expect("Replaced event for S's id_b must be delivered");
    let reg_pos = events
        .iter()
        .position(
            |ev| matches!(ev, WorkerEvent::Registered { worker_id, .. } if *worker_id == id_c),
        )
        .expect("Registered event for S's id_c must be delivered");
    assert!(rep_pos < reg_pos);
}

#[test]
fn unwinding_with_current_worker_callback_drains_committed_promotions_and_events() {
    use std::{
        cell::Cell,
        panic::{catch_unwind, AssertUnwindSafe},
    };

    thread_local! {
        static PANIC_AFTER: Cell<Option<usize>> = const { Cell::new(None) };
    }

    #[derive(Debug)]
    struct PanickingGen(Arc<[Arc<dyn Worker>]>);

    impl Generation for PanickingGen {
        fn of(members: Arc<[Arc<dyn Worker>]>) -> Self {
            if let Some(remaining) = PANIC_AFTER.get() {
                if remaining == 0 {
                    PANIC_AFTER.set(None);
                    panic!("injected fleet generation build failure");
                }
                PANIC_AFTER.set(Some(remaining - 1));
            }
            Self(members)
        }

        fn members(&self) -> &Arc<[Arc<dyn Worker>]> {
            &self.0
        }
    }

    let make = |url: &str, model: &str| -> Arc<dyn Worker> {
        Arc::new(
            BasicWorkerBuilder::new(url)
                .worker_type(WorkerType::Regular)
                .model(ModelCard::new(model))
                .health_config(no_health_check())
                .build(),
        )
    };

    let registry = super::WorkerRegistry::<PanickingGen>::new();
    let w_a = make("http://unwind-drain-a:8080", "m-a");
    let old_b = make("http://unwind-drain-b:8080", "m-old-b");
    let w_c = make("http://unwind-drain-c:8080", "m-c");
    let _id_a = registry.register(Arc::clone(&w_a)).expect("register a");
    let id_b = registry.register(Arc::clone(&old_b)).expect("register b");
    let id_c = registry.register(Arc::clone(&w_c)).expect("register c");
    registry.transition_status(&id_b, WorkerStatus::Failed);
    let rev_b = old_b.revision();

    let mut rx = registry.subscribe_events();
    let rep_b = make("http://unwind-drain-b:8080", "m-new-b");
    let res = catch_unwind(AssertUnwindSafe(|| {
        registry.batch_membership_atomic(2, || {
            assert!(registry.replace_claiming_local_unless_draining(
                &id_b,
                Arc::clone(&rep_b),
                rev_b,
            ));
            PANIC_AFTER.set(Some(1));
        });
    }));
    assert!(res.is_err(), "fleet generation build must unwind");
    assert_eq!(rep_b.status(), WorkerStatus::Failed);

    let err = catch_unwind(AssertUnwindSafe(|| {
        registry.with_current_worker(&w_a, || {
            assert_eq!(
                registry.transition_status(&id_c, WorkerStatus::NotReady),
                Some((WorkerStatus::Ready, WorkerStatus::NotReady))
            );
            panic!("callback unwind after committed publish");
        });
    }))
    .expect_err("callback panic must propagate");
    assert_eq!(
        err.downcast_ref::<&str>(),
        Some(&"callback unwind after committed publish"),
        "original panic payload must propagate intact"
    );
    assert_eq!(
        rep_b.status(),
        WorkerStatus::Ready,
        "unwinding with_current_worker must still drain committed Ready promotion"
    );

    let mut events = Vec::new();
    while let Ok(ev) = rx.try_recv() {
        events.push(ev);
    }
    let rep_pos = events
        .iter()
        .position(|ev| matches!(ev, WorkerEvent::Replaced { worker_id, .. } if *worker_id == id_b))
        .expect("Replaced event for id_b must drain during unwind");
    let status_pos = events
        .iter()
        .position(
            |ev| matches!(ev, WorkerEvent::StatusChanged { worker_id, .. } if *worker_id == id_c),
        )
        .expect("StatusChanged event for id_c must drain during unwind");
    assert!(rep_pos < status_pos);
}

#[test]
fn stale_with_current_worker_drops_rejected_callback_after_unlocking() {
    use std::{
        sync::{
            atomic::{AtomicBool, Ordering},
            mpsc,
        },
        thread,
        time::Duration,
    };

    struct ReenteringDrop {
        registry: Arc<WorkerRegistry>,
        current: Arc<dyn Worker>,
        reentered: Arc<AtomicBool>,
    }

    impl Drop for ReenteringDrop {
        fn drop(&mut self) {
            let ran = self
                .registry
                .with_current_worker(&self.current, || true)
                .unwrap_or(false);
            self.reentered.store(ran, Ordering::SeqCst);
        }
    }

    let make = |url: &str| -> Arc<dyn Worker> {
        Arc::new(
            BasicWorkerBuilder::new(url)
                .worker_type(WorkerType::Regular)
                .model(ModelCard::new("m"))
                .health_config(no_health_check())
                .build(),
        )
    };

    let registry = Arc::new(WorkerRegistry::new());
    let old_a = make("http://stale-drop-a:8080");
    let new_a = make("http://stale-drop-a:8080");
    let id_a = registry.register(Arc::clone(&old_a)).expect("register a");
    assert!(registry.replace(&id_a, Arc::clone(&new_a)));

    let reentered = Arc::new(AtomicBool::new(false));
    let guard = ReenteringDrop {
        registry: Arc::clone(&registry),
        current: Arc::clone(&new_a),
        reentered: Arc::clone(&reentered),
    };
    let (done_tx, done_rx) = mpsc::channel();
    let reg = Arc::clone(&registry);
    let handle = thread::spawn(move || {
        let out = reg.with_current_worker(&old_a, move || {
            let _keep = guard;
        });
        let _ = done_tx.send(out);
    });

    let out = done_rx.recv_timeout(Duration::from_secs(2)).expect(
        "dropping rejected with_current_worker callback must not deadlock on mutation lock",
    );
    handle.join().expect("thread finished");
    assert_eq!(out, None);
    assert!(
        reentered.load(Ordering::SeqCst),
        "rejected callback capture must drop after releasing mutation lock"
    );
}

#[test]
fn apply_if_revision_none_preserves_and_same_status_cancels_deferred_ready_promotion() {
    let make = |url: &str, model: &str| -> Arc<dyn Worker> {
        Arc::new(
            BasicWorkerBuilder::new(url)
                .worker_type(WorkerType::Regular)
                .model(ModelCard::new(model))
                .health_config(no_health_check())
                .build(),
        )
    };

    let reg = WorkerRegistry::new();

    // Returning None from f leaves a deferred Ready promotion intact.
    let old_a = make("http://apply-contract-a:8080", "m-old-a");
    let id_a = reg.register(Arc::clone(&old_a)).expect("register a");
    reg.transition_status(&id_a, WorkerStatus::Failed);
    let rev_a = old_a.revision();
    let rep_a = make("http://apply-contract-a:8080", "m-new-a");
    let w_b = make("http://apply-contract-b:8080", "m-b");
    reg.batch_membership_atomic(2, || {
        assert!(reg.replace_claiming_local_unless_draining(&id_a, Arc::clone(&rep_a), rev_a));
        assert!(reg.register(w_b).is_some());
        let outcome = reg.apply_if_revision(&id_a, rep_a.revision(), |_| ("kept", None));
        assert_eq!(outcome, Some(("kept", None)));
    });
    assert_eq!(
        rep_a.status(),
        WorkerStatus::Ready,
        "returning None from apply_if_revision must preserve deferred Ready promotion"
    );

    // Returning Some of the current status cancels a deferred Ready promotion.
    let old_c = make("http://apply-contract-c:8080", "m-old-c");
    let id_c = reg.register(Arc::clone(&old_c)).expect("register c");
    reg.transition_status(&id_c, WorkerStatus::Failed);
    let rev_c = old_c.revision();
    let rep_c = make("http://apply-contract-c:8080", "m-new-c");
    let w_d = make("http://apply-contract-d:8080", "m-d");
    reg.batch_membership_atomic(2, || {
        assert!(reg.replace_claiming_local_unless_draining(&id_c, Arc::clone(&rep_c), rev_c));
        assert!(reg.register(w_d).is_some());
        let outcome = reg.apply_if_revision(&id_c, rep_c.revision(), |w| {
            ("reasserted", Some(w.status()))
        });
        assert_eq!(outcome, Some(("reasserted", None)));
    });
    assert_eq!(
        rep_c.status(),
        WorkerStatus::Failed,
        "returning Some of the current status from apply_if_revision must cancel deferred Ready promotion"
    );
}

#[test]
fn peer_snapshot_tracks_live_membership_only_after_registry_write() {
    let make = |url: &str, models: &[&str], shadow: bool| -> Arc<dyn Worker> {
        let mut b = BasicWorkerBuilder::new(url)
            .worker_type(WorkerType::Regular)
            .models(
                models
                    .iter()
                    .map(|m| ModelCard::new(*m))
                    .collect::<Vec<_>>(),
            )
            .health_config(no_health_check());
        if shadow {
            b = b.label(crate::labels::SHADOW_LABEL, "canary");
        }
        Arc::new(b.build())
    };
    let reg = WorkerRegistry::new();
    let w0 = make("http://peer-reg-0:8080", &["m-a", "m-b"], false);
    let id0 = reg.register(Arc::clone(&w0)).expect("register w0");
    let w1 = make("http://peer-reg-1:8080", &["m-a", "m-b"], false);
    let shadow = make("http://peer-reg-shadow:8080", &["m-b"], true);
    let id_s = reg.register(Arc::clone(&shadow)).expect("register shadow");
    assert_eq!(reg.registered_models(&shadow).as_deref(), Some(&[][..]));

    let (reached_rx, resume_tx) = reg.arm_before_worker_insert_pause();
    let cursors: ([AtomicUsize; 16], AtomicUsize) = Default::default();
    let list: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&w0), Arc::clone(&w1)]);
    let skip = [Arc::as_ptr(&w0).cast::<()>().addr()];
    let find = || {
        reg.standing_peers(
            (&w0, &list, "m-a", 0),
            (&skip, &cursors),
            |w, _| w.is_healthy(),
            |ws| {
                ws.iter()
                    .map(|w| Some(Arc::as_ptr(w).cast::<()>().addr()))
                    .collect()
            },
            |_| false,
        )
    };
    let id1 = std::thread::scope(|s| {
        let h = s.spawn(|| reg.register(Arc::clone(&w1)));
        reached_rx
            .recv_timeout(std::time::Duration::from_secs(5))
            .expect("pause before workers.insert");
        assert_eq!(
            find(),
            None,
            "worker must not appear in peer snapshot before workers.insert"
        );
        resume_tx.send(()).expect("resume");
        h.join().expect("join").expect("register w1")
    });
    let p1 = Arc::as_ptr(&w1).cast::<()>().addr();
    assert_eq!(find(), Some(vec![p1, p1, p1]));

    let g_before = reg.peers.read().0;
    assert!(reg.remove(&id1).is_some());
    assert!(reg.peers.read().0 > g_before);
    assert_eq!(find(), None);
    assert!(reg.remove(&id_s).is_some());
    assert!(reg.remove(&id0).is_some());
}

#[test]
fn standing_peers_declines_veto_when_refused_handle_is_unregistered() {
    let make = |url: &str, models: &[&str]| -> Arc<dyn Worker> {
        Arc::new(
            BasicWorkerBuilder::new(url)
                .worker_type(WorkerType::Regular)
                .models(
                    models
                        .iter()
                        .map(|m| ModelCard::new(*m))
                        .collect::<Vec<_>>(),
                )
                .health_config(no_health_check())
                .build(),
        )
    };
    let reg = WorkerRegistry::new();
    let w0 = make("http://peer-unreg-0:8080", &["m-a", "m-b"]);
    let p1 = make("http://peer-unreg-1:8080", &["m-a"]);
    let id0 = reg.register(Arc::clone(&w0)).expect("register w0");
    let id1 = reg.register(Arc::clone(&p1)).expect("register p1");
    let w0_unreg = make("http://peer-unreg-0:8080", &["m-a", "m-b"]);

    let cursors: ([AtomicUsize; 16], AtomicUsize) = Default::default();
    let list: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&w0), Arc::clone(&p1)]);
    let skip = [
        Arc::as_ptr(&w0).cast::<()>().addr(),
        Arc::as_ptr(&w0_unreg).cast::<()>().addr(),
    ];
    let beside = reg.standing_peers(
        (&w0_unreg, &list, "m-a", 0),
        (&skip, &cursors),
        |w, _| w.is_healthy(),
        |ws| {
            ws.iter()
                .map(|w| Some(Arc::as_ptr(w).cast::<()>().addr()))
                .collect()
        },
        |_| false,
    );
    assert_eq!(
        beside, None,
        "unregistered replacement handle must decline veto rather than skipping secondary models"
    );
    assert!(reg.remove(&id1).is_some());
    assert!(reg.remove(&id0).is_some());
}

#[test]
fn single_model_fallback_requires_live_peer_snapshot_membership() {
    let make = |url: &str| -> Arc<dyn Worker> {
        Arc::new(
            BasicWorkerBuilder::new(url)
                .worker_type(WorkerType::Regular)
                .models(vec![ModelCard::new("m-a")])
                .health_config(no_health_check())
                .build(),
        )
    };
    let reg = WorkerRegistry::new();
    let w0 = make("http://peer-single-0:8080");
    let id0 = reg.register(Arc::clone(&w0)).expect("register w0");
    let w1 = make("http://peer-single-1:8080");

    let (reached_rx, resume_tx) = reg.arm_before_worker_insert_pause();
    let cursors: ([AtomicUsize; 16], AtomicUsize) = Default::default();
    let list: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&w0), Arc::clone(&w1)]);
    let skip = [Arc::as_ptr(&w0).cast::<()>().addr()];
    let find = || {
        reg.standing_peers(
            (&w0, &list, "m-a", 0),
            (&skip, &cursors),
            |w, _| w.is_healthy(),
            |ws| {
                ws.iter()
                    .map(|w| Some(Arc::as_ptr(w).cast::<()>().addr()))
                    .collect()
            },
            |_| false,
        )
    };
    let id1 = std::thread::scope(|s| {
        let h = s.spawn(|| reg.register(Arc::clone(&w1)));
        reached_rx
            .recv_timeout(std::time::Duration::from_secs(5))
            .expect("pause before workers.insert");
        assert_eq!(
            find(),
            None,
            "single-model fallback must not return a worker before PeerSnapshot records it"
        );
        resume_tx.send(()).expect("resume");
        h.join().expect("join").expect("register w1")
    });
    let p1 = Arc::as_ptr(&w1).cast::<()>().addr();
    assert_eq!(find(), Some(vec![p1]));
    assert!(reg.remove(&id1).is_some());
    assert!(reg.remove(&id0).is_some());
}

#[test]
fn concurrent_repairs_never_skip_an_eligible_peer_across_the_window() {
    let make = |url: &str, models: &[&str], ready: bool| -> Arc<dyn Worker> {
        let w = Arc::new(
            BasicWorkerBuilder::new(url)
                .worker_type(WorkerType::Regular)
                .models(
                    models
                        .iter()
                        .map(|m| ModelCard::new(*m))
                        .collect::<Vec<_>>(),
                )
                .health_config(no_health_check())
                .build(),
        );
        if !ready {
            w.set_status(WorkerStatus::NotReady);
        }
        w
    };
    let reg = WorkerRegistry::new();
    let p_a = make("http://peer-conc-a:8080", &["m-a"], true);
    let _ = reg.register(Arc::clone(&p_a)).expect("register p_a");
    let w_b0 = make("http://peer-conc-b0:8080", &["m-b"], true);
    let _ = reg.register(Arc::clone(&w_b0)).expect("register w_b0");
    let w_ref = make("http://peer-conc-ref:8080", &["m-a", "m-b"], true);
    let _ = reg.register(Arc::clone(&w_ref)).expect("register w_ref");
    for i in 2..18 {
        let u = make(&format!("http://peer-conc-u{i}:8080"), &["m-b"], false);
        let _ = reg.register(u).expect("register u");
    }
    let w_e18 = make("http://peer-conc-e18:8080", &["m-b"], true);
    let _ = reg.register(Arc::clone(&w_e18)).expect("register e18");
    for i in 19..36 {
        let u = make(&format!("http://peer-conc-u{i}:8080"), &["m-b"], false);
        let _ = reg.register(u).expect("register u");
    }

    let p_b0 = Arc::as_ptr(&w_b0).cast::<()>().addr();
    let p_e18 = Arc::as_ptr(&w_e18).cast::<()>().addr();
    let skip = [Arc::as_ptr(&w_ref).cast::<()>().addr()];
    let list: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&w_ref), Arc::clone(&p_a)]);
    let cursors1: ([AtomicUsize; 16], AtomicUsize) = Default::default();
    let cursors2: ([AtomicUsize; 16], AtomicUsize) = Default::default();
    use std::sync::mpsc;
    let (p1_tx, p1_rx) = mpsc::channel();
    let (p2_tx, p2_rx) = mpsc::channel();

    std::thread::scope(|s| {
        let (reg_r, w_ref_r, list_r, skip_r, c1_r) = (&reg, &w_ref, &list, &skip, &cursors1);
        let h1 = s.spawn(move || {
            let paused = std::cell::Cell::new(false);
            reg_r.standing_peers(
                (w_ref_r, list_r, "m-a", 0),
                (skip_r, c1_r),
                |w, _| w.is_healthy(),
                |ws| {
                    ws.iter()
                        .map(|w| Some(Arc::as_ptr(w).cast::<()>().addr()))
                        .collect()
                },
                |id| {
                    if id == p_b0 {
                        if !paused.replace(true) {
                            p1_tx.send(()).expect("signal pass 1 done");
                            p2_rx
                                .recv_timeout(std::time::Duration::from_secs(5))
                                .expect("wait for thread 2 repair");
                        }
                        return true;
                    }
                    false
                },
            )
        });
        p1_rx
            .recv_timeout(std::time::Duration::from_secs(5))
            .expect("thread 1 reached vetoed");
        let r2 = reg.standing_peers(
            (&w_ref, &list, "m-a", 0),
            (&skip, &cursors2),
            |w, _| w.is_healthy(),
            |ws| {
                ws.iter()
                    .map(|w| Some(Arc::as_ptr(w).cast::<()>().addr()))
                    .collect()
            },
            |id| id == p_b0,
        );
        assert_eq!(r2, None);
        p2_tx.send(()).expect("resume thread 1");
        assert_eq!(h1.join().expect("join thread 1"), None);
    });

    let found = reg.standing_peers(
        (&w_ref, &list, "m-a", 0),
        (&skip, &cursors2),
        |w, _| w.is_healthy(),
        |ws| {
            ws.iter()
                .map(|w| Some(Arc::as_ptr(w).cast::<()>().addr()))
                .collect()
        },
        |id| id == p_b0,
    );
    assert!(
        found.as_ref().is_some_and(|ids| ids.contains(&p_e18)),
        "concurrent repairs must not skip eligible peer at index 18: {found:?}"
    );
}

#[test]
fn same_arc_replace_keeps_captured_models_in_peer_snapshot_across_card_mutation() {
    use crate::{
        connection::engine::EngineConnection,
        health::resilience::ResolvedResilience,
        identity::{error::WorkerResult, metadata::WorkerMetadata},
    };

    #[derive(Debug)]
    struct ShrinkCardsOnReplace {
        inner: Arc<dyn Worker>,
        armed: Arc<AtomicBool>,
    }

    #[async_trait::async_trait]
    impl Worker for ShrinkCardsOnReplace {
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
        fn peer_scope(&self) -> (Option<u64>, u8) {
            self.inner.peer_scope()
        }
        fn status(&self) -> WorkerStatus {
            self.inner.status()
        }
        fn revision(&self) -> u64 {
            self.inner.revision()
        }
        fn set_status(&self, status: WorkerStatus) {
            self.inner.set_status(status);
        }
        fn runtime_state(&self) -> Option<Arc<WorkerRuntime>> {
            self.inner.runtime_state()
        }
        fn inherit_shared_state_from(&self, other: &dyn Worker) -> bool {
            if self.armed.swap(false, Ordering::SeqCst) {
                self.inner.set_models(vec![ModelCard::new("m-a")]);
            }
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
        fn models(&self) -> Vec<ModelCard> {
            self.inner.models()
        }
        fn any_model(&self, pred: &mut dyn FnMut(&ModelCard) -> bool) -> bool {
            self.inner.any_model(pred)
        }
        fn set_models(&self, models: Vec<ModelCard>) {
            self.inner.set_models(models);
        }
    }

    let reg = WorkerRegistry::new();
    let armed = Arc::new(AtomicBool::new(false));
    let inner: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("http://peer-same-arc-0:8080")
            .worker_type(WorkerType::Regular)
            .models(vec![ModelCard::new("m-a"), ModelCard::new("m-b")])
            .health_config(no_health_check())
            .build(),
    );
    let w0: Arc<dyn Worker> = Arc::new(ShrinkCardsOnReplace {
        inner,
        armed: Arc::clone(&armed),
    });
    let p_a: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("http://peer-same-arc-1:8080")
            .worker_type(WorkerType::Regular)
            .models(vec![ModelCard::new("m-a")])
            .health_config(no_health_check())
            .build(),
    );
    let id0 = reg.register(Arc::clone(&w0)).expect("register w0");
    let _id1 = reg.register(Arc::clone(&p_a)).expect("register p_a");

    armed.store(true, Ordering::SeqCst);
    assert!(reg.replace(&id0, Arc::clone(&w0)));
    assert!(
        reg.get_by_model("m-b").iter().any(|w| Arc::ptr_eq(w, &w0)),
        "routing must still index m-b from captured registration models"
    );
    assert_eq!(
        w0.models().len(),
        1,
        "test setup must mutate cards between capture and PeerSnapshot::update"
    );

    let cursors: ([AtomicUsize; 16], AtomicUsize) = Default::default();
    let list: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&w0), Arc::clone(&p_a)]);
    let skip = [Arc::as_ptr(&w0).cast::<()>().addr()];
    let beside = reg.standing_peers(
        (&w0, &list, "m-a", 0),
        (&skip, &cursors),
        |w, _| w.is_healthy(),
        |ws| {
            ws.iter()
                .map(|w| Some(Arc::as_ptr(w).cast::<()>().addr()))
                .collect()
        },
        |_| false,
    );
    assert_eq!(
        beside, None,
        "same-Arc replace with concurrent card shrink must keep m-b in PeerSnapshot and decline veto"
    );
}

#[test]
fn cardless_empty_model_id_worker_remains_eligible_for_wildcard_peer_lookup() {
    let reg = WorkerRegistry::new();
    let w0: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("http://peer-empty-0:8080")
            .worker_type(WorkerType::Regular)
            .models(vec![ModelCard::new("m-a")])
            .health_config(no_health_check())
            .build(),
    );
    let w_empty: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("http://peer-empty-1:8080")
            .worker_type(WorkerType::Regular)
            .label("model_id", "")
            .health_config(no_health_check())
            .build(),
    );
    let w_empty_other_role: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("http://peer-empty-2:8080")
            .worker_type(WorkerType::Decode)
            .label("model_id", "")
            .health_config(no_health_check())
            .build(),
    );
    let w_shadow: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("http://peer-empty-shadow:8080")
            .worker_type(WorkerType::Regular)
            .label("model_id", "")
            .label(crate::labels::SHADOW_LABEL, "canary")
            .health_config(no_health_check())
            .build(),
    );
    let _id0 = reg.register(Arc::clone(&w0)).expect("register w0");
    let id1 = reg
        .register(Arc::clone(&w_empty))
        .expect("register w_empty");
    let _id_s = reg
        .register(Arc::clone(&w_shadow))
        .expect("register shadow");

    let skip = [Arc::as_ptr(&w0).cast::<()>().addr()];
    let p_empty = Arc::as_ptr(&w_empty).cast::<()>().addr();
    let cursors: ([AtomicUsize; 16], AtomicUsize) = Default::default();
    let list: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&w0), Arc::clone(&w_empty)]);
    let found = reg.standing_peers(
        (&w0, &list, UNKNOWN_MODEL_ID, 0),
        (&skip, &cursors),
        |w, _| w.is_healthy(),
        |ws| {
            ws.iter()
                .map(|w| Some(Arc::as_ptr(w).cast::<()>().addr()))
                .collect()
        },
        |_| false,
    );
    assert_eq!(
        found,
        Some(vec![p_empty]),
        "cardless worker with model_id=\"\" must stay eligible in wildcard fleet bucket"
    );

    assert!(reg.remove(&id1).is_some());
    let _id2 = reg
        .register(Arc::clone(&w_empty_other_role))
        .expect("register other role");
    let p_other = Arc::as_ptr(&w_empty_other_role).cast::<()>().addr();
    let cursors_fb: ([AtomicUsize; 16], AtomicUsize) = Default::default();
    let list_fb: Arc<[Arc<dyn Worker>]> =
        Arc::from([Arc::clone(&w0), Arc::clone(&w_empty_other_role)]);
    let found_fb = reg.standing_peers(
        (&w0, &list_fb, UNKNOWN_MODEL_ID, 0),
        (&skip, &cursors_fb),
        |w, _| w.is_healthy(),
        |ws| {
            ws.iter()
                .map(|w| Some(Arc::as_ptr(w).cast::<()>().addr()))
                .collect()
        },
        |_| false,
    );
    assert_eq!(
        found_fb,
        Some(vec![p_other]),
        "cardless worker with model_id=\"\" must stay eligible in list fallback"
    );

    let cursors_s: ([AtomicUsize; 16], AtomicUsize) = Default::default();
    let list_s: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&w0), Arc::clone(&w_shadow)]);
    let found_s = reg.standing_peers(
        (&w0, &list_s, UNKNOWN_MODEL_ID, 0),
        (&skip, &cursors_s),
        |w, _| w.is_healthy(),
        |ws| {
            ws.iter()
                .map(|w| Some(Arc::as_ptr(w).cast::<()>().addr()))
                .collect()
        },
        |_| false,
    );
    assert_eq!(
        found_s, None,
        "shadow worker with model_id=\"\" must remain excluded"
    );
}

#[test]
fn standing_peers_never_starves_later_model_slots_across_multiple_scope_wire_buckets() {
    let gw = 7u64;
    let make = |url: &str, models: &[String], scope: (Option<u64>, u8)| -> Arc<dyn Worker> {
        Arc::new(
            BasicWorkerBuilder::new(url)
                .worker_type(WorkerType::Regular)
                .models(
                    models
                        .iter()
                        .map(|m| ModelCard::new(m.as_str()))
                        .collect::<Vec<_>>(),
                )
                .peer_scope(scope)
                .health_config(no_health_check())
                .build(),
        )
    };

    let reg_a = WorkerRegistry::new();
    let models6: Vec<String> = (0..6).map(|i| format!("m{i}")).collect();
    let buckets4 = [(None, 1), (None, 3), (Some(gw), 1), (Some(gw), 3)];
    let mut list_a = Vec::new();
    for (bi, &sc) in buckets4.iter().enumerate() {
        for pi in 0..3 {
            let p = make(&format!("http://bud-a-{bi}-{pi}:8080"), &models6, sc);
            let _ = reg_a.register(Arc::clone(&p)).expect("register peer");
            list_a.push(p);
        }
    }
    let w_a = make("http://bud-a-ref:8080", &models6, (None, 1));
    let _ = reg_a.register(Arc::clone(&w_a)).expect("register refused");
    list_a.push(Arc::clone(&w_a));
    let cursors_a: ([AtomicUsize; 16], AtomicUsize) = Default::default();
    let skip_a = [Arc::as_ptr(&w_a).cast::<()>().addr()];
    let res_a = reg_a.standing_peers(
        (&w_a, &list_a, "m0", gw),
        (&skip_a, &cursors_a),
        |w, _| w.is_healthy(),
        |ws| {
            ws.iter()
                .map(|w| Some(Arc::as_ptr(w).cast::<()>().addr()))
                .collect()
        },
        |_| false,
    );
    assert_eq!(
        res_a.as_ref().map(Vec::len),
        Some(7),
        "6-model worker across 4 matching buckets must not starve slot 6: {res_a:?}"
    );

    let reg_b = WorkerRegistry::new();
    let models8: Vec<String> = (0..8).map(|i| format!("m{i}")).collect();
    let buckets3 = [(None, 3), (Some(gw), 1), (Some(gw), 3)];
    let w_b = make("http://bud-b-ref:8080", &models8, (None, 1));
    let _ = reg_b.register(Arc::clone(&w_b)).expect("register refused");
    let mut list_b = vec![Arc::clone(&w_b)];
    for (bi, &sc) in buckets3.iter().enumerate() {
        for pi in 0..2 {
            let p = make(&format!("http://bud-b-{bi}-{pi}:8080"), &models8, sc);
            let _ = reg_b.register(Arc::clone(&p)).expect("register twin");
            list_b.push(p);
        }
    }
    let cursors_b: ([AtomicUsize; 16], AtomicUsize) = Default::default();
    let skip_b = [Arc::as_ptr(&w_b).cast::<()>().addr()];
    let res_b = reg_b.standing_peers(
        (&w_b, &list_b, "m0", gw),
        (&skip_b, &cursors_b),
        |w, _| w.is_healthy(),
        |ws| {
            ws.iter()
                .map(|w| Some(Arc::as_ptr(w).cast::<()>().addr()))
                .collect()
        },
        |_| false,
    );
    assert_eq!(
        res_b.as_ref().map(Vec::len),
        Some(9),
        "8-model worker with 6 twins across 3 narrow buckets must not starve slot 8: {res_b:?}"
    );

    let reg_c = WorkerRegistry::new();
    let w_c = make("http://bud-c-ref:8080", &models8, (None, 1));
    let _ = reg_c.register(Arc::clone(&w_c)).expect("register refused");
    let mut list_c = vec![Arc::clone(&w_c)];
    let mut vetoed_ids = FxHashSet::default();
    for (bi, &sc) in buckets4.iter().enumerate() {
        for pi in 0..2 {
            let p = make(&format!("http://bud-c-{bi}-{pi}:8080"), &models8, sc);
            let _ = reg_c.register(Arc::clone(&p)).expect("register peer");
            if !(bi == 3 && pi == 1) {
                vetoed_ids.insert(Arc::as_ptr(&p).cast::<()>().addr());
            }
            list_c.push(p);
        }
    }
    let eligible = Arc::as_ptr(list_c.last().unwrap()).cast::<()>().addr();
    let cursors_c: ([AtomicUsize; 16], AtomicUsize) = Default::default();
    let skip_c = [Arc::as_ptr(&w_c).cast::<()>().addr()];
    let mut res_c = None;
    for _ in 0..3 {
        res_c = reg_c.standing_peers(
            (&w_c, &list_c, "m0", gw),
            (&skip_c, &cursors_c),
            |w, _| w.is_healthy(),
            |ws| {
                ws.iter()
                    .map(|w| Some(Arc::as_ptr(w).cast::<()>().addr()))
                    .collect()
            },
            |id| vetoed_ids.contains(&id),
        );
        if res_c.is_some() {
            break;
        }
    }
    assert_eq!(
        res_c,
        Some(vec![eligible; 9]),
        "sole eligible peer at index 1 of 4th narrow bucket must be found across repair"
    );
}
