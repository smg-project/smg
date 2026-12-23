mod engine_connection;
mod no_client;
mod published_routing;
mod readiness_observer;
mod running_window_label;

use std::{thread, time::Duration};

use metrics_exporter_prometheus::PrometheusBuilder;

use super::*;
use crate::{
    health::{
        circuit_breaker::{CircuitBreakerConfig, CircuitState},
        overload::OverloadThresholds,
    },
    identity::metadata::DecodingLabels,
    runtime::CIRCUIT_OPEN_CODE,
    test_support::{no_health_check, BasicWorkerBuilder, RefusedAddress},
    worker::{HealthCheckConfig, WorkerSpec},
};

std::thread_local! {
    pub(crate) static LIVENESS_GUARD_HOOK: std::cell::RefCell<Option<Box<dyn FnOnce()>>> =
        const { std::cell::RefCell::new(None) };
    pub(crate) static HANDOFF_BEFORE_PUBLISH_LOCK_HOOK: std::cell::RefCell<Option<Box<dyn FnOnce()>>> =
        const { std::cell::RefCell::new(None) };
    pub(crate) static CLONE_AFTER_BREAKER_HOOK: std::cell::RefCell<Option<Box<dyn FnOnce()>>> =
        const { std::cell::RefCell::new(None) };
}

pub(super) fn fire_liveness_guard_hook() {
    if let Some(hook) = LIVENESS_GUARD_HOOK.with(|slot| slot.borrow_mut().take()) {
        hook();
    }
}

pub(super) fn fire_handoff_before_publish_lock_hook() {
    if let Some(hook) = HANDOFF_BEFORE_PUBLISH_LOCK_HOOK.with(|slot| slot.borrow_mut().take()) {
        hook();
    }
}

pub(super) fn fire_clone_after_breaker_hook() {
    if let Some(hook) = CLONE_AFTER_BREAKER_HOOK.with(|slot| slot.borrow_mut().take()) {
        hook();
    }
}

fn cb_state_gauge(rendered: &str) -> Option<f64> {
    rendered
        .lines()
        .find_map(|line| line.strip_prefix("smg_worker_cb_state{worker=\"http://worker:8000\"} "))
        .map(|value| value.parse().unwrap())
}

#[test]
fn building_and_adopting_leave_a_live_breakers_state_gauge_as_it_stood() {
    let recorder = PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();
    metrics::with_local_recorder(&recorder, || {
        let config = CircuitBreakerConfig {
            failure_threshold: 1,
            ..CircuitBreakerConfig::default()
        };
        let old = BasicWorkerBuilder::new("http://worker:8000")
            .circuit_breaker_config(config.clone())
            .build();
        old.record_circuit_breaker_outcome(false);
        assert_eq!(old.circuit_breaker_state(), CircuitState::Open);
        assert_eq!(cb_state_gauge(&handle.render()), Some(1.0));

        let new = BasicWorkerBuilder::new("http://worker:8000")
            .circuit_breaker_config(config)
            .build();
        assert_eq!(cb_state_gauge(&handle.render()), Some(1.0));

        assert!(new.inherit_shared_state_from(&old));
        assert_eq!(new.circuit_breaker_state(), CircuitState::Open);
        assert_eq!(cb_state_gauge(&handle.render()), Some(1.0));
    });
}

#[test]
fn the_running_requests_gauge_reads_zero_after_requests_end_at_once() {
    const ENDING: usize = 16;
    const ROUNDS: usize = 1000;
    let recorder = PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();
    let worker = BasicWorkerBuilder::new("http://worker:8000")
        .health_config(no_health_check())
        .build();
    let turn = std::sync::Barrier::new(ENDING + 1);
    let mut stale_rounds = 0;
    thread::scope(|scope| {
        for _ in 0..ENDING {
            scope.spawn(|| {
                metrics::with_local_recorder(&recorder, || {
                    for _ in 0..ROUNDS {
                        turn.wait();
                        worker.decrement_load();
                        turn.wait();
                    }
                });
            });
        }
        metrics::with_local_recorder(&recorder, || {
            for _ in 0..ROUNDS {
                for _ in 0..ENDING {
                    worker.increment_load();
                }
                turn.wait();
                turn.wait();
                let reads_zero = handle
                    .render()
                    .contains("smg_worker_requests_active{worker=\"http://worker:8000\"} 0\n");
                stale_rounds += usize::from(!reads_zero);
            }
        });
    });
    assert_eq!(worker.load(), 0);
    assert_eq!(stale_rounds, 0, "rounds that ended with the gauge off");
}

#[test]
fn rediscovered_worker_keeps_its_own_kv_engine_state() {
    let old = BasicWorkerBuilder::new("grpc://worker:8080")
        .kv_engine_id("old-engine")
        .build();
    old.set_kv_engine_id_confirmed(false);
    let new = BasicWorkerBuilder::new("grpc://worker:8080")
        .kv_engine_id("new-engine")
        .build();

    assert!(new.inherit_shared_state_from(&old));
    assert_eq!(new.kv_engine_id().as_deref(), Some("new-engine"));
    assert!(new.kv_engine_id_confirmed());

    old.refresh_kv_engine_id(Some("late-engine".to_string()));
    old.set_kv_engine_id_confirmed(false);
    assert_eq!(new.kv_engine_id().as_deref(), Some("new-engine"));
    assert!(new.kv_engine_id_confirmed());
}

#[test]
fn test_worker_type_display() {
    assert_eq!(WorkerType::Regular.to_string(), "regular");
    assert_eq!(WorkerType::Prefill.to_string(), "prefill");
    assert_eq!(WorkerType::Decode.to_string(), "decode");
}

#[test]
fn test_worker_type_equality() {
    assert_eq!(WorkerType::Regular, WorkerType::Regular);
    assert_ne!(WorkerType::Regular, WorkerType::Decode);
    assert_eq!(WorkerType::Prefill, WorkerType::Prefill);
}

#[test]
fn test_worker_type_clone() {
    let original = WorkerType::Prefill;
    let cloned = original;
    assert_eq!(original, cloned);
}

#[test]
fn test_health_config_default() {
    use crate::worker::HealthCheckConfig;
    let config = HealthCheckConfig::default();
    assert_eq!(config.timeout_secs, 5);
    assert_eq!(config.check_interval_secs, 60);
    assert_eq!(config.failure_threshold, 3);
    assert_eq!(config.success_threshold, 2);
    assert!(!config.disable_health_check);
    assert_eq!(config.drain_settle_secs, 5);
}

#[test]
fn test_health_config_custom() {
    use crate::worker::HealthCheckConfig;
    let config = HealthCheckConfig {
        timeout_secs: 10,
        check_interval_secs: 60,
        failure_threshold: 5,
        success_threshold: 3,
        disable_health_check: true,
        drain_settle_secs: 5,
    };
    assert_eq!(config.timeout_secs, 10);
    assert_eq!(config.check_interval_secs, 60);
    assert_eq!(config.failure_threshold, 5);
    assert_eq!(config.success_threshold, 3);
    assert!(config.disable_health_check);
}

#[test]
fn test_basic_worker_creation() {
    let worker = BasicWorkerBuilder::new("http://test:8080")
        .worker_type(WorkerType::Regular)
        .health_config(no_health_check())
        .build();
    assert_eq!(worker.url(), "http://test:8080");
    assert_eq!(worker.worker_type(), &WorkerType::Regular);
    assert!(worker.is_healthy());
    assert_eq!(worker.load(), 0);
    assert_eq!(worker.processed_requests(), 0);
}

#[test]
fn test_worker_with_labels() {
    let mut labels = HashMap::new();
    labels.insert("env".to_string(), "prod".to_string());
    labels.insert("zone".to_string(), "us-west".to_string());

    use crate::test_support::BasicWorkerBuilder;
    let worker = BasicWorkerBuilder::new("http://test:8080")
        .worker_type(WorkerType::Regular)
        .labels(labels.clone())
        .build();

    assert_eq!(worker.metadata().spec.labels, labels);
}

#[test]
fn test_max_running_requests_parses_from_label() {
    use crate::test_support::BasicWorkerBuilder;
    let mut labels = HashMap::new();
    labels.insert("max_running_requests".to_string(), "256".to_string());
    let worker = BasicWorkerBuilder::new("http://w:9000")
        .labels(labels)
        .build();
    assert_eq!(worker.max_running_requests(), Some(256));
}

#[test]
fn test_max_running_requests_returns_none_when_label_missing() {
    use crate::test_support::BasicWorkerBuilder;
    let worker = BasicWorkerBuilder::new("http://w:9000").build();
    assert_eq!(worker.max_running_requests(), None);
}

#[test]
fn test_max_running_requests_returns_none_on_bad_value() {
    use crate::test_support::BasicWorkerBuilder;
    let mut labels = HashMap::new();
    labels.insert(
        "max_running_requests".to_string(),
        "not-a-number".to_string(),
    );
    let worker = BasicWorkerBuilder::new("http://w:9000")
        .labels(labels)
        .build();
    assert_eq!(worker.max_running_requests(), None);
}

#[test]
fn test_max_running_requests_zero_treated_as_none() {
    use crate::test_support::BasicWorkerBuilder;
    let mut labels = HashMap::new();
    labels.insert("max_running_requests".to_string(), "0".to_string());
    let worker = BasicWorkerBuilder::new("http://w:9000")
        .labels(labels)
        .build();
    assert_eq!(worker.max_running_requests(), None);
}

#[test]
fn test_max_running_requests_reads_the_max_num_seqs_spelling() {
    use crate::test_support::BasicWorkerBuilder;
    // Some engines advertise the same scheduler window as `max_num_seqs`; without this such a
    // worker looks like a non-reporter to both fleet capacity and PD admission.
    let mut labels = HashMap::new();
    labels.insert("max_num_seqs".to_string(), "16".to_string());
    let worker = BasicWorkerBuilder::new("grpc://w:30000")
        .labels(labels)
        .build();
    assert_eq!(worker.max_running_requests(), Some(16));
}

#[test]
fn test_max_running_requests_prefers_max_num_seqs_when_both_are_reported() {
    use crate::test_support::BasicWorkerBuilder;
    // The servicer's `running_window` resolves in the same order, so a worker reporting both
    // spellings cannot have its discovery label disagree with its GetLoads report.
    let mut labels = HashMap::new();
    labels.insert("max_running_requests".to_string(), "256".to_string());
    labels.insert("max_num_seqs".to_string(), "16".to_string());
    let worker = BasicWorkerBuilder::new("grpc://w:30000")
        .labels(labels)
        .build();
    assert_eq!(worker.max_running_requests(), Some(16));
}

#[test]
fn test_pd_admission_claims_are_atomic_and_bounded_by_the_window() {
    use crate::test_support::BasicWorkerBuilder;
    let worker = BasicWorkerBuilder::new("grpc://w:30000").build();

    assert!(worker.try_admit_pd(2, 3));
    assert_eq!(worker.pd_admitted(), 2);
    assert!(!worker.try_admit_pd(2, 3));
    assert_eq!(worker.pd_admitted(), 2);
    assert!(worker.try_admit_pd(1, 3));
    assert_eq!(worker.pd_admitted(), 3);

    worker.release_pd(3);
    assert_eq!(worker.pd_admitted(), 0);
    worker.release_pd(1);
    assert_eq!(worker.pd_admitted(), 0);
}

#[test]
fn test_pd_admission_never_overshoots_the_window_under_real_parallelism() {
    use std::{sync::Arc, thread};

    use crate::test_support::BasicWorkerBuilder;
    let worker: Arc<dyn Worker> = Arc::new(BasicWorkerBuilder::new("grpc://w:30000").build());
    let window = 8;
    let threads: Vec<_> = (0..32)
        .map(|_| {
            let worker = Arc::clone(&worker);
            thread::spawn(move || worker.try_admit_pd(1, window))
        })
        .collect();

    let admitted = threads
        .into_iter()
        .map(|handle| handle.join().expect("claim thread"))
        .filter(|claimed| *claimed)
        .count();

    assert_eq!(admitted, window, "exactly the window's worth may claim");
    assert_eq!(worker.pd_admitted(), window);
}

#[test]
fn test_pd_admission_queue_is_arrival_ordered_and_closes_over_departures() {
    use crate::test_support::BasicWorkerBuilder;
    let worker = BasicWorkerBuilder::new("grpc://w:30000").build();

    let (first, second, third) = (
        worker.pd_enqueue(1),
        worker.pd_enqueue(1),
        worker.pd_enqueue(1),
    );
    assert!(worker.pd_may_claim(first), "the oldest place is next");
    assert!(!worker.pd_may_claim(second));
    assert!(!worker.pd_may_claim(third));
    assert!(
        worker.pd_wake(second).is_some(),
        "a queued place has its notifier"
    );

    worker.pd_dequeue(second);
    assert!(worker.pd_may_claim(first));
    assert!(
        worker.pd_wake(second).is_none(),
        "a place given back has none"
    );
    worker.pd_dequeue(first);
    assert!(worker.pd_may_claim(third), "the places behind move up");
    assert!(
        !worker.pd_may_claim(second),
        "a place given back never comes back"
    );

    worker.pd_dequeue(second);
    worker.pd_dequeue(u64::MAX);
    assert!(worker.pd_may_claim(third));

    worker.pd_dequeue(third);
    assert!(
        worker.pd_may_claim(worker.pd_enqueue(1)),
        "with nobody waiting a newcomer is next at once"
    );
}

#[test]
fn test_pd_immediate_claim_skips_queue_and_respects_older_waiters() {
    use crate::test_support::BasicWorkerBuilder;
    let worker = BasicWorkerBuilder::new("grpc://w:30001").build();

    assert!(matches!(
        worker.pd_try_admit_or_enqueue(1, 2),
        PdTry::Claimed
    ));
    assert_eq!(worker.pd_admitted(), 1);
    assert_eq!(worker.pd_waiting_rooms(), 0);

    let wide = worker.pd_enqueue(2);
    assert!(worker.pd_try_claim_immediate(1, 2));
    assert_eq!(worker.pd_admitted(), 2);

    let PdTry::Queued {
        place: queued,
        wake,
    } = worker.pd_try_admit_or_enqueue(1, 2)
    else {
        panic!("full window enqueues");
    };
    assert!(wake.is_some());
    assert_eq!(worker.pd_waiting_rooms(), 3);

    worker.release_pd(1);
    assert!(!worker.pd_try_claim_immediate(1, 2));
    worker.pd_dequeue(queued);
    worker.pd_dequeue(wide);
    assert_eq!(worker.pd_waiting_rooms(), 0);
    assert!(worker.pd_try_claim_immediate(1, 2));
}

#[test]
fn test_pd_worker_defaults_preserve_queue_order_for_custom_implementors() {
    use crate::test_support::BasicWorkerBuilder;

    #[derive(Debug)]
    struct QueueHooksOnly(BasicWorker);

    #[async_trait]
    impl Worker for QueueHooksOnly {
        fn as_any(&self) -> &dyn Any {
            self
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
        fn load(&self) -> usize {
            self.0.load()
        }
        fn increment_load(&self) {
            self.0.increment_load();
        }
        fn decrement_load(&self) {
            self.0.decrement_load();
        }
        fn try_admit_pd(&self, count: usize, window: usize) -> bool {
            self.0.try_admit_pd(count, window)
        }
        fn release_pd(&self, count: usize) {
            self.0.release_pd(count);
        }
        fn pd_admitted(&self) -> usize {
            self.0.pd_admitted()
        }
        fn pd_waiting_rooms(&self) -> usize {
            self.0.pd_waiting_rooms()
        }
        fn pd_enqueue(&self, rooms: usize) -> u64 {
            self.0.pd_enqueue(rooms)
        }
        fn pd_may_claim(&self, place: u64) -> bool {
            self.0.pd_may_claim(place)
        }
        fn pd_dequeue(&self, place: u64) {
            self.0.pd_dequeue(place);
        }
        fn pd_wake(&self, place: u64) -> Option<Arc<Notify>> {
            self.0.pd_wake(place)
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

    let worker = QueueHooksOnly(BasicWorkerBuilder::new("grpc://w:30002").build());
    assert!(worker.try_admit_pd(1, 2));
    let older = worker.pd_enqueue(1);

    assert!(
        !worker.pd_try_claim_immediate(1, 2),
        "default pd_try_claim_immediate must not bypass an older waiter"
    );
    let PdTry::Queued { place: queued, .. } = worker.pd_try_admit_or_enqueue(1, 2) else {
        panic!("default pd_try_admit_or_enqueue must queue behind an older waiter");
    };
    assert_eq!(worker.pd_admitted(), 1);
    worker.pd_dequeue(queued);
    worker.pd_dequeue(older);

    assert!(matches!(
        worker.pd_try_admit_or_enqueue(1, 2),
        PdTry::Claimed
    ));
    assert_eq!(worker.pd_admitted(), 2);
}

#[test]
fn test_pd_admission_queue_lets_a_narrower_place_pass_a_wider_older_one() {
    use crate::test_support::BasicWorkerBuilder;
    let worker = BasicWorkerBuilder::new("grpc://w:30000").build();

    let wide = worker.pd_enqueue(4);
    let narrow = worker.pd_enqueue(1);
    let middle = worker.pd_enqueue(2);
    let narrow_too = worker.pd_enqueue(1);
    let wider = worker.pd_enqueue(3);
    assert!(worker.pd_may_claim(wide), "the front always may");
    assert!(
        worker.pd_may_claim(narrow),
        "it needs fewer rooms than everyone ahead of it"
    );
    assert!(
        !worker.pd_may_claim(middle),
        "the 1-room place ahead goes first"
    );
    assert!(
        !worker.pd_may_claim(narrow_too),
        "its equal ahead goes first"
    );
    assert!(!worker.pd_may_claim(wider));

    worker.pd_dequeue(narrow);
    assert!(worker.pd_may_claim(wide));
    assert!(worker.pd_may_claim(middle));
    assert!(worker.pd_may_claim(narrow_too));
    assert!(!worker.pd_may_claim(wider), "a 1-room place is still ahead");

    worker.pd_dequeue(wide);
    assert!(worker.pd_may_claim(middle));
    assert!(worker.pd_may_claim(narrow_too));
    assert!(!worker.pd_may_claim(wider));

    worker.pd_dequeue(middle);
    worker.pd_dequeue(narrow_too);
    assert!(worker.pd_may_claim(wider), "last in line, and alone");
}

#[test]
fn test_is_realtime_capable_true_from_label() {
    use crate::test_support::BasicWorkerBuilder;
    let mut labels = HashMap::new();
    labels.insert("realtime".to_string(), "true".to_string());
    let worker = BasicWorkerBuilder::new("http://w:9000")
        .labels(labels)
        .build();
    assert!(worker.is_realtime_capable());
}

#[test]
fn test_is_realtime_capable_false_when_label_missing() {
    use crate::test_support::BasicWorkerBuilder;
    let worker = BasicWorkerBuilder::new("http://w:9000").build();
    assert!(!worker.is_realtime_capable());
}

#[test]
fn test_is_realtime_capable_false_on_non_true_value() {
    use crate::test_support::BasicWorkerBuilder;
    let mut labels = HashMap::new();
    labels.insert("realtime".to_string(), "1".to_string());
    let worker = BasicWorkerBuilder::new("http://w:9000")
        .labels(labels)
        .build();
    assert!(!worker.is_realtime_capable());
}

#[test]
fn test_worker_with_health_config() {
    use crate::worker::HealthCheckConfig;
    let custom_config = HealthCheckConfig {
        timeout_secs: 15,
        check_interval_secs: 45,
        failure_threshold: 4,
        success_threshold: 2,
        disable_health_check: false,
        drain_settle_secs: 5,
    };

    use crate::test_support::BasicWorkerBuilder;
    let worker = BasicWorkerBuilder::new("http://test:8080")
        .worker_type(WorkerType::Regular)
        .health_config(custom_config.clone())
        .health_endpoint("/custom-health")
        .build();

    assert_eq!(worker.metadata().health_config.timeout_secs, 15);
    assert_eq!(worker.metadata().health_config.check_interval_secs, 45);
    assert_eq!(worker.metadata().health_endpoint, "/custom-health");
}

#[test]
fn test_worker_url() {
    use crate::test_support::BasicWorkerBuilder;
    let worker = BasicWorkerBuilder::new("http://worker1:8080")
        .worker_type(WorkerType::Regular)
        .build();
    assert_eq!(worker.url(), "http://worker1:8080");
}

#[test]
fn test_worker_type_getter() {
    use crate::test_support::BasicWorkerBuilder;
    let regular = BasicWorkerBuilder::new("http://test:8080")
        .worker_type(WorkerType::Regular)
        .build();
    assert_eq!(regular.worker_type(), &WorkerType::Regular);

    let prefill = BasicWorkerBuilder::new("http://test:8080")
        .worker_type(WorkerType::Prefill)
        .bootstrap_port(Some(9090))
        .build();
    assert_eq!(prefill.worker_type(), &WorkerType::Prefill);
    assert_eq!(prefill.bootstrap_port(), Some(9090));

    let decode = BasicWorkerBuilder::new("http://test:8080")
        .worker_type(WorkerType::Decode)
        .build();
    assert_eq!(decode.worker_type(), &WorkerType::Decode);
}

#[test]
fn test_health_status() {
    let worker = BasicWorkerBuilder::new("http://test:8080")
        .worker_type(WorkerType::Regular)
        .health_config(no_health_check())
        .build();

    assert!(worker.is_healthy());
    assert_eq!(worker.status(), WorkerStatus::Ready);

    worker.set_status(WorkerStatus::NotReady);
    assert!(!worker.is_healthy());
    assert_eq!(worker.status(), WorkerStatus::NotReady);

    worker.set_status(WorkerStatus::Ready);
    assert!(worker.is_healthy());
    assert_eq!(worker.status(), WorkerStatus::Ready);
}

#[test]
fn test_pending_worker_not_routable() {
    let worker = BasicWorkerBuilder::new("http://test:8080")
        .worker_type(WorkerType::Regular)
        .build();

    assert_eq!(worker.status(), WorkerStatus::Pending);
    assert!(!worker.is_healthy()); // Pending is not routable
    assert!(!worker.is_available()); // Pending is not available
}

#[test]
fn test_load_counter_operations() {
    use crate::test_support::BasicWorkerBuilder;
    let worker = BasicWorkerBuilder::new("http://test:8080")
        .worker_type(WorkerType::Regular)
        .build();

    assert_eq!(worker.load(), 0);

    worker.increment_load();
    assert_eq!(worker.load(), 1);

    worker.increment_load();
    worker.increment_load();
    assert_eq!(worker.load(), 3);

    worker.decrement_load();
    assert_eq!(worker.load(), 2);

    worker.decrement_load();
    worker.decrement_load();
    assert_eq!(worker.load(), 0);

    worker.decrement_load();
    assert_eq!(worker.load(), 0);
}

#[test]
fn test_processed_counter() {
    use crate::test_support::BasicWorkerBuilder;
    let worker = BasicWorkerBuilder::new("http://test:8080")
        .worker_type(WorkerType::Regular)
        .build();

    assert_eq!(worker.processed_requests(), 0);

    for i in 1..=100 {
        worker.increment_processed();
        assert_eq!(worker.processed_requests(), i);
    }
}

#[tokio::test]
async fn test_concurrent_load_increments() {
    use crate::test_support::BasicWorkerBuilder;
    let worker = Arc::new(
        BasicWorkerBuilder::new("http://test:8080")
            .worker_type(WorkerType::Regular)
            .build(),
    );

    let mut handles = vec![];

    for _ in 0..100 {
        let worker_clone = Arc::clone(&worker);
        #[expect(
            clippy::disallowed_methods,
            reason = "Test helper: short-lived tasks joined before test ends"
        )]
        let handle = tokio::spawn(async move {
            worker_clone.increment_load();
        });
        handles.push(handle);
    }

    for handle in handles {
        handle.await.unwrap();
    }

    assert_eq!(worker.load(), 100);
}

#[tokio::test]
async fn test_concurrent_load_decrements() {
    use crate::test_support::BasicWorkerBuilder;
    let worker = Arc::new(
        BasicWorkerBuilder::new("http://test:8080")
            .worker_type(WorkerType::Regular)
            .build(),
    );

    for _ in 0..100 {
        worker.increment_load();
    }
    assert_eq!(worker.load(), 100);

    let mut handles = vec![];

    for _ in 0..100 {
        let worker_clone = Arc::clone(&worker);
        #[expect(
            clippy::disallowed_methods,
            reason = "Test helper: short-lived tasks joined before test ends"
        )]
        let handle = tokio::spawn(async move {
            worker_clone.decrement_load();
        });
        handles.push(handle);
    }

    for handle in handles {
        handle.await.unwrap();
    }

    assert_eq!(worker.load(), 0);
}

#[tokio::test]
async fn test_concurrent_health_updates() {
    use crate::test_support::BasicWorkerBuilder;
    let worker = Arc::new(
        BasicWorkerBuilder::new("http://test:8080")
            .worker_type(WorkerType::Regular)
            .build(),
    );

    let mut handles = vec![];

    for i in 0..100 {
        let worker_clone = Arc::clone(&worker);
        #[expect(
            clippy::disallowed_methods,
            reason = "Test helper: short-lived tasks joined before test ends"
        )]
        let handle = tokio::spawn(async move {
            let status = if i % 2 == 0 {
                WorkerStatus::Ready
            } else {
                WorkerStatus::NotReady
            };
            worker_clone.set_status(status);
            time::sleep(Duration::from_micros(10)).await;
        });
        handles.push(handle);
    }

    for handle in handles {
        handle.await.unwrap();
    }
}

#[test]
fn test_create_regular_worker() {
    use crate::test_support::BasicWorkerBuilder;
    let worker: Box<dyn Worker> = Box::new(
        BasicWorkerBuilder::new("http://regular:8080")
            .worker_type(WorkerType::Regular)
            .build(),
    );
    assert_eq!(worker.url(), "http://regular:8080");
    assert_eq!(worker.worker_type(), &WorkerType::Regular);
}

#[test]
fn test_create_prefill_worker() {
    use crate::test_support::BasicWorkerBuilder;
    let worker1: Box<dyn Worker> = Box::new(
        BasicWorkerBuilder::new("http://prefill:8080")
            .worker_type(WorkerType::Prefill)
            .bootstrap_port(Some(9090))
            .build(),
    );
    assert_eq!(worker1.url(), "http://prefill:8080");
    assert_eq!(worker1.worker_type(), &WorkerType::Prefill);
    assert_eq!(worker1.bootstrap_port(), Some(9090));

    let worker2: Box<dyn Worker> = Box::new(
        BasicWorkerBuilder::new("http://prefill:8080")
            .worker_type(WorkerType::Prefill)
            .build(),
    );
    assert_eq!(worker2.worker_type(), &WorkerType::Prefill);
    assert_eq!(worker2.bootstrap_port(), None);
}

#[test]
fn test_create_decode_worker() {
    use crate::test_support::BasicWorkerBuilder;
    let worker: Box<dyn Worker> = Box::new(
        BasicWorkerBuilder::new("http://decode:8080")
            .worker_type(WorkerType::Decode)
            .build(),
    );
    assert_eq!(worker.url(), "http://decode:8080");
    assert_eq!(worker.worker_type(), &WorkerType::Decode);
}

#[tokio::test]
async fn test_check_health_async() {
    use crate::test_support::BasicWorkerBuilder;
    let worker = BasicWorkerBuilder::new("http://test:8080")
        .worker_type(WorkerType::Regular)
        .build();

    let result = worker.check_health_async().await;
    assert!(result.is_err());
}

/// The rate is machine-bound, so the unit suite asserts no absolute floor;
/// `SMG_TEST_LOAD_COUNTER_FLOOR=<ops/s>` turns the printed measurement into an assertion.
#[test]
#[expect(clippy::print_stderr)]
fn test_load_counter_performance() {
    use std::time::Instant;

    use crate::test_support::BasicWorkerBuilder;

    let worker = BasicWorkerBuilder::new("http://test:8080")
        .worker_type(WorkerType::Regular)
        .build();
    let iterations = 1_000_000;

    let start = Instant::now();
    for _ in 0..iterations {
        worker.increment_load();
    }
    let duration = start.elapsed();
    assert_eq!(worker.load(), iterations);

    let ops_per_sec = iterations as f64 / duration.as_secs_f64();
    eprintln!("Load counter operations per second: {ops_per_sec:.0}");

    match std::env::var("SMG_TEST_LOAD_COUNTER_FLOOR") {
        Err(std::env::VarError::NotPresent) => {}
        Err(error) => panic!("SMG_TEST_LOAD_COUNTER_FLOOR is unreadable: {error}"),
        Ok(floor) => {
            let floor: f64 = match floor.parse::<f64>() {
                Ok(floor) if floor.is_finite() => floor,
                _ => panic!("SMG_TEST_LOAD_COUNTER_FLOOR {floor:?} is not a finite number"),
            };
            assert!(
                ops_per_sec > floor,
                "load counter: {ops_per_sec:.0} ops/s, under the asked-for floor of {floor:.0}"
            );
        }
    }
}

#[test]
fn test_dp_aware_worker_creation() {
    let dp_worker = BasicWorkerBuilder::new("http://worker1:8080")
        .dp_config(2, 4)
        .worker_type(WorkerType::Regular)
        .build();

    assert_eq!(dp_worker.url(), "http://worker1:8080@2");
    assert_eq!(dp_worker.base_url(), "http://worker1:8080");
    assert!(dp_worker.is_dp_aware());
    assert_eq!(dp_worker.dp_rank(), Some(2));
    assert_eq!(dp_worker.dp_size(), Some(4));
    assert_eq!(dp_worker.worker_type(), &WorkerType::Regular);
}

#[test]
fn test_dp_aware_worker_creation_prefill() {
    let dp_worker = BasicWorkerBuilder::new("http://worker1:8080")
        .dp_config(1, 2)
        .worker_type(WorkerType::Prefill)
        .build();

    assert_eq!(dp_worker.url(), "http://worker1:8080@1");
    assert!(dp_worker.is_dp_aware());
    assert_eq!(dp_worker.worker_type(), &WorkerType::Prefill);
}

#[test]
fn test_dp_aware_worker_creation_decode() {
    let dp_worker = BasicWorkerBuilder::new("http://worker1:8080")
        .dp_config(0, 4)
        .worker_type(WorkerType::Decode)
        .build();

    assert_eq!(dp_worker.url(), "http://worker1:8080@0");
    assert!(dp_worker.is_dp_aware());
    assert_eq!(dp_worker.worker_type(), &WorkerType::Decode);
}

#[test]
fn test_dp_aware_prepare_request() {
    let dp_worker = BasicWorkerBuilder::new("http://worker1:8080")
        .dp_config(3, 8)
        .worker_type(WorkerType::Regular)
        .build();

    let original_req = serde_json::json!({
        "prompt": "Hello",
        "max_tokens": 100
    });

    let prepared_req = dp_worker.prepare_request(original_req).unwrap();

    assert_eq!(prepared_req["prompt"], "Hello");
    assert_eq!(prepared_req["max_tokens"], 100);
    assert_eq!(prepared_req["data_parallel_rank"], 3);
}

#[test]
fn test_dp_aware_prepare_request_invalid() {
    let dp_worker = BasicWorkerBuilder::new("http://worker1:8080")
        .dp_config(0, 4)
        .worker_type(WorkerType::Regular)
        .build();

    let invalid_req = serde_json::json!("not an object");
    let result = dp_worker.prepare_request(invalid_req);

    assert!(result.is_err());
    match result.unwrap_err() {
        WorkerError::InvalidConfiguration { message } => {
            assert!(message.contains("JSON object"));
        }
        _ => panic!("Expected InvalidConfiguration error"),
    }
}

#[test]
fn test_dp_aware_endpoint_url() {
    let dp_worker = BasicWorkerBuilder::new("http://worker1:8080")
        .dp_config(1, 4)
        .worker_type(WorkerType::Regular)
        .build();

    assert_eq!(
        dp_worker.endpoint_url("/generate"),
        "http://worker1:8080/generate"
    );
    assert_eq!(
        dp_worker.endpoint_url("/health"),
        "http://worker1:8080/health"
    );
}

#[test]
fn test_endpoint_url_uses_http_request_base_url_override() {
    let plain: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("https://10.0.0.5:8443")
            .worker_type(WorkerType::Regular)
            .build(),
    );
    assert_eq!(plain.base_url(), "https://10.0.0.5:8443");
    assert_eq!(plain.http_base_url(), "https://10.0.0.5:8443");
    assert_eq!(
        plain.endpoint_url("/v1/chat/completions"),
        "https://10.0.0.5:8443/v1/chat/completions"
    );

    let sni_pinned: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("https://10.0.0.5:8443")
            .http_request_base_url("https://vllm.ml.svc:8443")
            .worker_type(WorkerType::Regular)
            .build(),
    );
    assert_eq!(sni_pinned.base_url(), "https://10.0.0.5:8443");
    assert_eq!(sni_pinned.http_base_url(), "https://vllm.ml.svc:8443");
    assert_eq!(
        sni_pinned.endpoint_url("/v1/chat/completions"),
        "https://vllm.ml.svc:8443/v1/chat/completions"
    );

    let carried: Arc<dyn Worker> = Arc::new(BasicWorkerBuilder::carrying(&sni_pinned).build());
    assert_eq!(carried.base_url(), "https://10.0.0.5:8443");
    assert_eq!(
        carried.endpoint_url("/v1/chat/completions"),
        "https://vllm.ml.svc:8443/v1/chat/completions"
    );
}

#[test]
fn test_dp_aware_worker_delegated_methods() {
    let dp_worker = BasicWorkerBuilder::new("http://worker1:8080")
        .dp_config(0, 2)
        .worker_type(WorkerType::Regular)
        .health_config(no_health_check())
        .build();

    assert!(dp_worker.is_healthy());
    dp_worker.set_status(WorkerStatus::NotReady);
    assert!(!dp_worker.is_healthy());

    assert_eq!(dp_worker.load(), 0);
    dp_worker.increment_load();
    assert_eq!(dp_worker.load(), 1);
    dp_worker.decrement_load();
    assert_eq!(dp_worker.load(), 0);

    assert_eq!(dp_worker.processed_requests(), 0);
    dp_worker.increment_processed();
    assert_eq!(dp_worker.processed_requests(), 1);
}

#[test]
fn test_worker_circuit_breaker() {
    let worker = BasicWorkerBuilder::new("http://test:8080")
        .worker_type(WorkerType::Regular)
        .health_config(no_health_check())
        .build();

    assert!(worker.is_available());
    assert_eq!(worker.circuit_breaker_state(), CircuitState::Closed);

    let threshold = CircuitBreakerConfig::DEFAULT.failure_threshold;
    for _ in 1..threshold {
        worker.record_outcome(503);
    }

    assert!(worker.is_available());

    worker.record_outcome(503);

    assert!(!worker.is_available());
    assert!(worker.is_healthy());
    assert!(!worker.circuit_breaker_can_execute());
}

#[test]
fn test_capacity_pushback_never_trips_circuit_breaker() {
    let worker = BasicWorkerBuilder::new("http://test:8080")
        .worker_type(WorkerType::Regular)
        .health_config(no_health_check())
        .build();

    for _ in 0..20 {
        worker.record_outcome(429);
    }
    assert!(worker.is_available());
    assert_eq!(worker.circuit_breaker_state(), CircuitState::Closed);

    for _ in 0..CircuitBreakerConfig::DEFAULT.failure_threshold {
        worker.record_outcome(500);
    }
    assert!(!worker.is_available());
}

#[test]
fn status_tables_answer_as_the_sets() {
    let other = ResolvedResilience {
        retryable_status_codes: [0, 63, 64, 500, 1023, 1024, u16::MAX].into_iter().collect(),
        capacity_status_codes: [64, 429, 1023, 2000].into_iter().collect(),
        ..Default::default()
    };
    for resilience in [ResolvedResilience::default(), other] {
        let worker = BasicWorkerBuilder::new("http://test:8080")
            .worker_type(WorkerType::Regular)
            .health_config(no_health_check())
            .resilience(resilience.clone())
            .build();
        for status in 0..=u16::MAX {
            let capacity = resilience.capacity_status_codes.contains(&status);
            let retryable = resilience.retryable_status_codes.contains(&status);
            assert_eq!(worker.is_capacity_status(status), capacity, "{status}");
            assert_eq!(
                worker.is_breaker_failure(status),
                retryable && !capacity,
                "{status}"
            );
        }
    }
}

#[test]
fn test_capacity_pushback_does_not_close_half_open_breaker() {
    let config = CircuitBreakerConfig {
        failure_threshold: 2,
        success_threshold: 1,
        timeout_duration: Duration::from_millis(50),
        window_duration: Duration::from_secs(60),
    };
    let worker = BasicWorkerBuilder::new("http://test:8080")
        .worker_type(WorkerType::Regular)
        .circuit_breaker_config(config)
        .health_config(no_health_check())
        .build();

    worker.record_outcome(500);
    worker.record_outcome(500);
    // The trip as stored: on a loaded machine the 50 ms timeout can pass
    // before this line, and `is_available` would already start the trial.
    assert_eq!(
        worker.circuit_breaker.load().peek_state(),
        CircuitState::Open
    );
    thread::sleep(Duration::from_millis(80));
    assert!(worker.is_available());
    assert_eq!(worker.circuit_breaker_state(), CircuitState::HalfOpen);

    // 429 records no sample: the breaker must stay half-open, not close.
    worker.record_outcome(429);
    assert_eq!(worker.circuit_breaker_state(), CircuitState::HalfOpen);

    worker.record_outcome(200);
    assert_eq!(worker.circuit_breaker_state(), CircuitState::Closed);
}

#[test]
fn engine_rejections_do_not_open_the_circuit_breaker() {
    // The timeout is one the case cannot outlive, so a slow host still reads the open state.
    let config = CircuitBreakerConfig {
        failure_threshold: 2,
        success_threshold: 1,
        timeout_duration: Duration::from_secs(60),
        window_duration: Duration::from_secs(60),
    };
    let worker = BasicWorkerBuilder::new("http://test:8080")
        .worker_type(WorkerType::Regular)
        .circuit_breaker_config(config)
        .health_config(no_health_check())
        .build();

    for _ in 0..10 {
        worker.record_outcome(400);
    }
    assert_eq!(worker.circuit_breaker_state(), CircuitState::Closed);
    assert!(worker.is_available());

    worker.record_outcome(500);
    worker.record_outcome(500);
    assert_eq!(worker.circuit_breaker_state(), CircuitState::Open);
    assert!(!worker.is_available());
}

#[test]
fn test_worker_with_circuit_breaker_config() {
    let build = |timeout_duration| {
        BasicWorkerBuilder::new("http://test:8080")
            .worker_type(WorkerType::Regular)
            .circuit_breaker_config(CircuitBreakerConfig {
                failure_threshold: 2,
                success_threshold: 1,
                timeout_duration,
                window_duration: Duration::from_secs(60),
            })
            .health_config(no_health_check())
            .build()
    };

    let worker = build(Duration::from_secs(60));
    worker.record_outcome(503);
    assert!(worker.is_available());
    worker.record_outcome(503);
    assert!(!worker.is_available());

    let worker = build(Duration::from_millis(100));
    worker.record_outcome(503);
    worker.record_outcome(503);
    thread::sleep(Duration::from_millis(150));

    assert!(worker.is_available());
    assert_eq!(worker.circuit_breaker_state(), CircuitState::HalfOpen);

    worker.record_outcome(200);
    assert_eq!(worker.circuit_breaker_state(), CircuitState::Closed);
}

#[test]
fn test_dp_aware_worker_circuit_breaker() {
    let dp_worker = BasicWorkerBuilder::new("http://worker:8080")
        .dp_config(0, 2)
        .worker_type(WorkerType::Regular)
        .health_config(no_health_check())
        .build();

    assert!(dp_worker.is_available());

    for _ in 0..CircuitBreakerConfig::DEFAULT.failure_threshold {
        dp_worker.record_outcome(503);
    }

    assert!(!dp_worker.is_available());
    assert_eq!(dp_worker.circuit_breaker_state(), CircuitState::Open);
}

#[tokio::test]
async fn test_mixed_worker_types() {
    let hc = no_health_check();
    let regular: Box<dyn Worker> = Box::new(
        BasicWorkerBuilder::new("http://regular:8080")
            .worker_type(WorkerType::Regular)
            .health_config(hc.clone())
            .build(),
    );
    let prefill: Box<dyn Worker> = Box::new(
        BasicWorkerBuilder::new("http://prefill:8080")
            .worker_type(WorkerType::Prefill)
            .bootstrap_port(Some(9090))
            .health_config(hc.clone())
            .build(),
    );
    let decode: Box<dyn Worker> = Box::new(
        BasicWorkerBuilder::new("http://decode:8080")
            .worker_type(WorkerType::Decode)
            .health_config(hc.clone())
            .build(),
    );
    let dp_aware_regular: Box<dyn Worker> = Box::new(
        BasicWorkerBuilder::new("http://dp:8080")
            .dp_config(0, 2)
            .worker_type(WorkerType::Regular)
            .health_config(hc.clone())
            .api_key("test_api_key")
            .build(),
    );
    let dp_aware_prefill: Box<dyn Worker> = Box::new(
        BasicWorkerBuilder::new("http://dp-prefill:8080")
            .dp_config(1, 2)
            .worker_type(WorkerType::Prefill)
            .health_config(hc.clone())
            .api_key("test_api_key")
            .build(),
    );
    let dp_aware_decode: Box<dyn Worker> = Box::new(
        BasicWorkerBuilder::new("http://dp-decode:8080")
            .dp_config(0, 4)
            .worker_type(WorkerType::Decode)
            .health_config(hc.clone())
            .api_key("test_api_key")
            .build(),
    );

    let workers: Vec<Box<dyn Worker>> = vec![
        regular,
        prefill,
        decode,
        dp_aware_regular,
        dp_aware_prefill,
        dp_aware_decode,
    ];

    for worker in &workers {
        assert!(worker.is_healthy());
        assert_eq!(worker.load(), 0);
        assert_eq!(worker.processed_requests(), 0);
    }

    assert!(!workers[0].is_dp_aware());
    assert!(!workers[1].is_dp_aware());
    assert!(!workers[2].is_dp_aware());
    assert!(workers[3].is_dp_aware());
    assert!(workers[4].is_dp_aware());
    assert!(workers[5].is_dp_aware());

    assert_eq!(workers[0].worker_type(), &WorkerType::Regular);
    assert_eq!(workers[1].worker_type(), &WorkerType::Prefill);
    assert_eq!(workers[2].worker_type(), &WorkerType::Decode);
    assert_eq!(workers[3].worker_type(), &WorkerType::Regular);
    assert_eq!(workers[4].worker_type(), &WorkerType::Prefill);
    assert_eq!(workers[5].worker_type(), &WorkerType::Decode);
}

#[test]
fn test_worker_metadata_empty_models_accepts_all() {
    let metadata = WorkerMetadata {
        pd_pairing: PdPairing::derive(&WorkerSpec::new("http://test:8080")),
        spec: Arc::new(WorkerSpec::new("http://test:8080")),
        redacted_url: "http://test:8080".to_string(),
        decoding: DecodingLabels::default(),
        running_window: None,
        bootstrap_port: None,
        health_config: HealthCheckConfig::default(),
        health_endpoint: "/health".to_string(),
        zmq_startup_timeout: Duration::from_secs(600),
        zmq_request_timeout: None,
        overload: OverloadThresholds::default(),
        http2: false,
        discovered_labels: Arc::default(),
    };

    assert!(metadata.supports_model("any-model"));
    assert!(metadata.supports_model("gpt-4"));
    assert!(metadata.supports_model("llama-3.1"));
}

#[test]
fn test_worker_metadata_find_model() {
    use super::ModelCard;

    let model1 = ModelCard::new("meta-llama/Llama-3.1-8B")
        .with_alias("llama-3.1-8b")
        .with_alias("llama3.1");
    let model2 = ModelCard::new("gpt-4o");

    let mut spec = WorkerSpec::new("http://test:8080");
    spec.models = WorkerModels::from(vec![model1, model2]);
    let metadata = WorkerMetadata {
        pd_pairing: PdPairing::derive(&spec),
        spec: Arc::new(spec),
        redacted_url: "http://test:8080".to_string(),
        decoding: DecodingLabels::default(),
        running_window: None,
        bootstrap_port: None,
        health_config: HealthCheckConfig::default(),
        health_endpoint: "/health".to_string(),
        zmq_startup_timeout: Duration::from_secs(600),
        zmq_request_timeout: None,
        overload: OverloadThresholds::default(),
        http2: false,
        discovered_labels: Arc::default(),
    };

    assert!(metadata.find_model("meta-llama/Llama-3.1-8B").is_some());
    assert!(metadata.find_model("gpt-4o").is_some());

    assert!(metadata.find_model("llama-3.1-8b").is_some());
    assert!(metadata.find_model("llama3.1").is_some());

    assert!(metadata.find_model("unknown-model").is_none());
}

#[test]
fn test_lazy_discovered_models_override_wildcard() {
    let worker = BasicWorkerBuilder::new("http://test:8080").build();

    assert!(worker.models().is_empty());
    assert!(worker.supports_model("gpt-4o-mini")); // wildcard accepts anything

    let discovered = vec![
        ModelCard::new("gpt-4o-mini"),
        ModelCard::new("text-embedding-3-small"),
    ];
    worker.set_models(discovered);

    let ids: Vec<String> = worker.models().into_iter().map(|m| m.id).collect();
    assert_eq!(ids, vec!["gpt-4o-mini", "text-embedding-3-small"]);
    assert!(worker.supports_model("gpt-4o-mini"));
    assert!(worker.supports_model("text-embedding-3-small"));
    assert!(!worker.supports_model("non-existent-model"));
}

#[test]
fn replacement_adopts_the_backend_client_only_on_a_matching_transport() {
    let build = |mode: ConnectionMode| {
        BasicWorkerBuilder::new("ipc:///tmp/w.ipc")
            .connection_mode(mode)
            .health_config(no_health_check())
            .build()
    };

    let old = build(ConnectionMode::Zmq);
    let new = build(ConnectionMode::Zmq);
    assert!(new.inherit_shared_state_from(&old));
    assert!(Arc::ptr_eq(
        &new.engine_connection.load_full(),
        &old.engine_connection.load_full()
    ));

    let retyped = build(ConnectionMode::Http);
    assert!(retyped.inherit_shared_state_from(&old));
    assert!(!Arc::ptr_eq(
        &retyped.engine_connection.load_full(),
        &old.engine_connection.load_full()
    ));
}

#[test]
fn replacement_adopts_the_backend_client_only_at_the_same_base_address() {
    let build = |engine: &str| {
        let mut spec = WorkerSpec::new("grpc://worker:1");
        spec.connection_mode = ConnectionMode::Grpc;
        spec.dp_base_url = Some(engine.to_string());
        BasicWorkerBuilder::from_spec(spec)
            .health_config(no_health_check())
            .build()
    };

    let old = build("grpc://engine-a:30000");
    let same = build("grpc://engine-a:30000");
    assert!(same.inherit_shared_state_from(&old));
    assert!(Arc::ptr_eq(
        &same.engine_connection.load_full(),
        &old.engine_connection.load_full()
    ));

    let moved = build("grpc://engine-b:30000");
    assert!(moved.inherit_shared_state_from(&old));
    assert!(!Arc::ptr_eq(
        &moved.engine_connection.load_full(),
        &old.engine_connection.load_full()
    ));
}

#[test]
fn a_grpc_replacement_cannot_adopt_a_different_pools_channel() {
    use crate::{
        connection::backend_tls::{PoolBackendTlsRegistry, PoolTlsPolicyGuard},
        inference_pool::InferencePoolKey,
    };

    let build = |guarded| {
        let mut builder = BasicWorkerBuilder::new("grpc://engine:30000")
            .connection_mode(ConnectionMode::Grpc)
            .api_key("same-key");
        if guarded {
            let registry = Arc::new(PoolBackendTlsRegistry::new());
            let pool = InferencePoolKey::new("ml", "pool").expect("a pool");
            builder =
                builder.http_client_policy_guard(PoolTlsPolicyGuard::plaintext(registry, pool));
        }
        builder.build()
    };
    for (before, after) in [(false, true), (true, false), (true, true), (false, false)] {
        let (old, new) = (build(before), build(after));
        assert!(new.inherit_shared_state_from(&old));
        let adopted = Arc::ptr_eq(
            &old.engine_connection.load_full(),
            &new.engine_connection.load_full(),
        );
        assert_eq!(adopted, !before && !after, "{before} to {after}");
    }
}

#[test]
fn a_grpc_replacement_adopts_the_backend_client_only_under_the_same_api_key() {
    let build = |mode: ConnectionMode, key: Option<&str>| {
        let mut spec = WorkerSpec::new("grpc://engine:30000");
        spec.connection_mode = mode;
        spec.api_key = key.map(str::to_owned);
        BasicWorkerBuilder::from_spec(spec)
            .health_config(no_health_check())
            .build()
    };
    let adopted = |old: &BasicWorker, new: &BasicWorker| {
        assert!(new.inherit_shared_state_from(old));
        Arc::ptr_eq(
            &new.engine_connection.load_full(),
            &old.engine_connection.load_full(),
        )
    };

    let grpc = ConnectionMode::Grpc;
    let bare = build(grpc, None);
    assert!(adopted(&bare, &build(grpc, None)), "a worker with no key");
    let keyed = build(grpc, Some("made-up-key"));
    assert!(adopted(&keyed, &build(grpc, Some("made-up-key"))));
    assert!(!adopted(&keyed, &build(grpc, Some("another-key"))));
    assert!(!adopted(&keyed, &build(grpc, None)));
    assert!(!adopted(&bare, &build(grpc, Some("made-up-key"))));

    let zmq = ConnectionMode::Zmq;
    let linked = build(zmq, Some("made-up-key"));
    assert!(adopted(&linked, &build(zmq, Some("another-key"))));
}

#[test]
fn output_silence_is_read_only_while_a_stream_that_produced_output_is_open() {
    let worker: Arc<dyn Worker> = Arc::new(BasicWorkerBuilder::new("grpc://decode:30000").build());
    assert!(worker.output_silence().is_none());
    worker.runtime_state().unwrap().note_output_started();
    worker.runtime_state().unwrap().note_token_progress();
    thread::sleep(Duration::from_millis(20));
    let silence = worker.output_silence().expect("a producing stream is open");
    assert!(silence >= Duration::from_millis(20), "{silence:?}");
    worker.runtime_state().unwrap().note_token_progress();
    assert!(worker.output_silence().expect("still open") < silence);
    worker.runtime_state().unwrap().note_output_ended();
    assert!(worker.output_silence().is_none());
    worker.runtime_state().unwrap().note_output_ended();
    assert!(worker.output_silence().is_none());
}
fn state_series(rendered: &str) -> Vec<((String, String), f64)> {
    rendered
        .lines()
        .filter_map(|line| {
            let rest = line.strip_prefix("smg_worker_state{worker=\"http://worker:8000\",")?;
            let (labels, value) = rest.split_once("} ")?;
            let field = |name: &str| {
                let after = labels.split_once(&format!("{name}=\""))?.1;
                Some(after.split_once('"')?.0.to_owned())
            };
            Some(((field("state")?, field("reason")?), value.parse().ok()?))
        })
        .collect()
}

fn current_state(rendered: &str) -> String {
    let series = state_series(rendered);
    let mut on = series
        .iter()
        .filter(|(_, value)| *value == 1.0)
        .map(|((state, reason), _)| format!("{state}/{reason}"));
    let current = on.next().expect("one series at 1");
    assert_eq!(on.next(), None, "two series at 1: {series:?}");
    assert!(
        series
            .iter()
            .all(|(_, value)| *value == 0.0 || *value == 1.0),
        "{series:?}"
    );
    current
}

#[test]
fn a_workers_routing_state_is_one_series_with_the_reason_it_is_out_for() {
    let recorder = PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();
    metrics::with_local_recorder(&recorder, || {
        let worker = BasicWorkerBuilder::new("http://worker:8000")
            .health_config(no_health_check())
            .circuit_breaker_config(CircuitBreakerConfig {
                failure_threshold: 1,
                timeout_duration: Duration::from_millis(50),
                ..CircuitBreakerConfig::default()
            })
            .build();
        assert!(
            state_series(&handle.render()).is_empty(),
            "nothing before the first publish"
        );
        worker.republish_state();
        assert_eq!(current_state(&handle.render()), "available/none");

        worker.set_status(WorkerStatus::NotReady);
        assert_eq!(current_state(&handle.render()), "excluded/not_ready");
        worker.set_status(WorkerStatus::Draining);
        assert_eq!(current_state(&handle.render()), "excluded/draining");
        worker.set_status(WorkerStatus::Pending);
        assert_eq!(current_state(&handle.render()), "excluded/pending");
        worker.set_status(WorkerStatus::Failed);
        assert_eq!(current_state(&handle.render()), "excluded/failed");
        worker.set_status(WorkerStatus::Ready);
        assert_eq!(current_state(&handle.render()), "available/none");

        assert!(worker.set_overloaded(true));
        assert_eq!(current_state(&handle.render()), "excluded/overloaded");
        assert!(!worker.set_overloaded(true), "no edge, no publish");
        assert!(worker.set_overloaded(false));
        assert_eq!(current_state(&handle.render()), "available/none");

        assert!(worker.set_stall(Some(StallReason::Wedged)));
        assert_eq!(current_state(&handle.render()), "excluded/wedged");
        assert!(worker.set_stall(Some(StallReason::Unreachable)));
        assert_eq!(current_state(&handle.render()), "excluded/unreachable");
        assert!(worker.set_stall(None));
        assert_eq!(current_state(&handle.render()), "available/none");

        worker.record_circuit_breaker_outcome(false);
        // The state as stored, not the routing decision's read: on a loaded machine the 50 ms
        // timeout can pass before this line, and the decision's read would already be the move to
        // half-open.
        assert_eq!(
            worker.circuit_breaker.load().peek_state(),
            CircuitState::Open
        );
        assert_eq!(current_state(&handle.render()), "excluded/circuit_open");
        thread::sleep(Duration::from_millis(60));
        assert!(worker.circuit_breaker_can_execute());
        assert_eq!(worker.circuit_breaker_state(), CircuitState::HalfOpen);
        assert_eq!(current_state(&handle.render()), "available/none");
        worker.record_circuit_breaker_outcome(true);
        assert_eq!(current_state(&handle.render()), "available/none");

        worker.record_circuit_breaker_outcome(false);
        assert_eq!(current_state(&handle.render()), "excluded/circuit_open");
        worker.reset_circuit_breaker();
        assert_eq!(current_state(&handle.render()), "available/none");

        worker.record_circuit_breaker_outcome(false);
        assert_eq!(current_state(&handle.render()), "excluded/circuit_open");
        assert!(worker.readmit_circuit_breaker());
        assert_eq!(current_state(&handle.render()), "available/none");
        assert_eq!(
            state_series(&handle.render()).len(),
            ROUTING_STATE_SERIES.len()
        );
    });
}

#[test]
fn the_first_excluding_fact_names_the_state_and_a_registration_republishes_it() {
    let recorder = PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();
    metrics::with_local_recorder(&recorder, || {
        let worker = BasicWorkerBuilder::new("http://worker:8000")
            .health_config(no_health_check())
            .circuit_breaker_config(CircuitBreakerConfig {
                failure_threshold: 1,
                ..CircuitBreakerConfig::default()
            })
            .build();
        worker.set_status(WorkerStatus::NotReady);
        worker.record_circuit_breaker_outcome(false);
        assert_eq!(current_state(&handle.render()), "excluded/not_ready");
        worker.set_status(WorkerStatus::Ready);
        assert_eq!(current_state(&handle.render()), "excluded/circuit_open");

        let late = BasicWorkerBuilder::new("http://worker:8000")
            .health_config(no_health_check())
            .circuit_breaker_config(CircuitBreakerConfig {
                failure_threshold: 1,
                timeout_duration: Duration::from_millis(10),
                ..CircuitBreakerConfig::default()
            })
            .build();
        late.republish_state();
        late.record_circuit_breaker_outcome(false);
        thread::sleep(Duration::from_millis(20));
        late.record_circuit_breaker_outcome(false);
        let rendered = handle.render();
        assert_eq!(current_state(&rendered), "excluded/circuit_open");
        let counted = |from_to: &str| {
            rendered
                .lines()
                .find(|line| {
                    line.starts_with("smg_worker_cb_transitions_total{") && line.contains(from_to)
                })
                .and_then(|line| line.rsplit(' ').next())
        };
        assert_eq!(
            counted("from=\"closed\",to=\"open\""),
            Some("2"),
            "{rendered}"
        );
        assert_eq!(
            counted("from=\"open\",to=\"half_open\""),
            None,
            "{rendered}"
        );
        assert!(
            late.circuit_breaker_can_execute(),
            "the decision's read starts the trial"
        );
        assert_eq!(current_state(&handle.render()), "available/none");
        late.circuit_breaker.load().record_failure();
        assert_eq!(late.circuit_breaker.load().peek_state(), CircuitState::Open);
        assert_eq!(current_state(&handle.render()), "available/none");
        late.record_circuit_breaker_outcome(false);
        assert_eq!(late.circuit_breaker.load().peek_state(), CircuitState::Open);
        assert_eq!(current_state(&handle.render()), "excluded/circuit_open");

        let again = PrometheusBuilder::new().build_recorder();
        let again_handle = again.handle();
        metrics::with_local_recorder(&again, || {
            worker.publish_state();
            assert!(state_series(&again_handle.render()).is_empty());
            worker.republish_state();
            assert_eq!(
                current_state(&again_handle.render()),
                "excluded/circuit_open"
            );
        });
    });
}

#[test]
fn the_routing_reads_follow_every_veto_through_the_published_code() {
    let build = |timeout_duration| {
        BasicWorkerBuilder::new("http://worker:8000")
            .health_config(no_health_check())
            .circuit_breaker_config(CircuitBreakerConfig {
                failure_threshold: 1,
                timeout_duration,
                ..CircuitBreakerConfig::default()
            })
            .build()
    };
    let agree = |worker: &BasicWorker, eligible: bool| {
        let state = worker.routing_state();
        assert_eq!(state.healthy, worker.is_healthy());
        assert_eq!(state.can_execute, worker.circuit_breaker_can_execute());
        assert_eq!(state.load, worker.load());
        assert_eq!(state.processed, worker.processed_requests());
        assert_eq!(state.overloaded, worker.is_overloaded());
        assert_eq!(state.stalled, worker.stall_reason().is_some());
        assert_eq!(state.eligible(), eligible);
        assert_eq!(worker.is_available(), eligible);
    };
    let worker = build(Duration::from_secs(60));
    agree(&worker, true);
    worker.republish_state();
    worker.increment_load();
    worker.increment_processed();
    agree(&worker, true);
    assert_eq!(worker.routing_state().load, 1);
    assert_eq!(worker.routing_state().processed, 1);
    worker.set_status(WorkerStatus::NotReady);
    agree(&worker, false);
    worker.set_status(WorkerStatus::Ready);
    agree(&worker, true);
    assert!(worker.set_overloaded(true));
    agree(&worker, false);
    assert!(worker.set_overloaded(false));
    agree(&worker, true);
    assert!(worker.set_stall(Some(StallReason::Unreachable)));
    agree(&worker, false);
    assert!(worker.set_stall(None));
    agree(&worker, true);
    worker.record_circuit_breaker_outcome(false);
    agree(&worker, false);
    let worker = build(Duration::from_millis(50));
    worker.republish_state();
    worker.record_circuit_breaker_outcome(false);
    thread::sleep(Duration::from_millis(60));
    assert!(worker.routing_state().can_execute);
    assert_eq!(worker.circuit_breaker_state(), CircuitState::HalfOpen);
    agree(&worker, true);
}

#[test]
fn every_write_of_a_published_state_moves_the_process_word() {
    use crate::runtime::published_word;

    let worker = BasicWorkerBuilder::new("http://worker:8000")
        .health_config(no_health_check())
        .circuit_breaker_config(CircuitBreakerConfig {
            failure_threshold: 1,
            timeout_duration: Duration::from_millis(50),
            ..CircuitBreakerConfig::default()
        })
        .build();
    assert!(!worker.published_available());
    let moves = |write: &dyn Fn(), available: bool| {
        let before = published_word();
        write();
        assert!(published_word() > before, "the word moved");
        assert_eq!(worker.published_available(), available);
    };
    moves(&|| worker.set_status(WorkerStatus::Ready), true);
    moves(&|| worker.set_status(WorkerStatus::NotReady), false);
    moves(&|| worker.set_status(WorkerStatus::Ready), true);
    moves(&|| worker.set_status(WorkerStatus::Draining), false);
    moves(&|| worker.set_status(WorkerStatus::Ready), true);
    moves(&|| assert!(worker.set_overloaded(true)), false);
    moves(&|| assert!(worker.set_overloaded(false)), true);
    moves(
        &|| assert!(worker.set_stall(Some(StallReason::Unreachable))),
        false,
    );
    moves(&|| assert!(worker.set_stall(None)), true);
    moves(&|| worker.record_circuit_breaker_outcome(false), false);
    moves(&|| worker.reset_circuit_breaker(), true);
    moves(&|| worker.record_circuit_breaker_outcome(false), false);
    moves(&|| assert!(worker.readmit_circuit_breaker()), true);
    moves(&|| worker.record_circuit_breaker_outcome(false), false);
    thread::sleep(Duration::from_millis(60));
    moves(&|| assert!(worker.routing_state().can_execute), true);
    worker.abort_background_tasks();
    moves(&|| assert!(worker.set_overloaded(true)), false);
}

#[test]
fn a_veto_the_published_code_does_not_carry_is_still_read() {
    let worker = BasicWorkerBuilder::new("http://worker:8000")
        .health_config(no_health_check())
        .circuit_breaker_config(CircuitBreakerConfig {
            failure_threshold: 1,
            ..CircuitBreakerConfig::default()
        })
        .build();
    worker.runtime.load().set_status(WorkerStatus::NotReady);
    assert!(!worker.routing_state().healthy);
    assert!(!worker.is_available());
    worker.runtime.load().set_status(WorkerStatus::Ready);
    worker.republish_state();
    assert!(worker.routing_state().eligible());
    assert!(worker.is_available());
    assert!(worker.set_overloaded(true));
    worker.circuit_breaker.load().record_failure();
    let state = worker.routing_state();
    assert!(state.overloaded);
    assert!(!state.can_execute);
    assert!(!state.eligible_ignoring_overload());
    assert!(!worker.is_available());
}

#[test]
fn a_retired_worker_does_not_publish_over_its_replacement() {
    let retired = BasicWorkerBuilder::new("http://worker:8000")
        .health_config(no_health_check())
        .circuit_breaker_config(CircuitBreakerConfig {
            failure_threshold: 1,
            timeout_duration: Duration::from_millis(50),
            ..CircuitBreakerConfig::default()
        })
        .build();
    retired.set_status(WorkerStatus::Ready);
    let replacement = BasicWorkerBuilder::new("http://worker:8000")
        .health_config(no_health_check())
        .circuit_breaker_config(CircuitBreakerConfig {
            failure_threshold: 2,
            ..CircuitBreakerConfig::default()
        })
        .build();
    assert!(replacement.inherit_shared_state_from(&retired));
    retired.abort_background_tasks();

    retired.record_circuit_breaker_outcome(false);
    replacement.record_circuit_breaker_outcome(false);
    replacement.record_circuit_breaker_outcome(false);
    assert!(!replacement.circuit_breaker_can_execute());
    assert_eq!(
        replacement.runtime.load().published_state(),
        CIRCUIT_OPEN_CODE
    );

    thread::sleep(Duration::from_millis(60));
    assert!(retired.routing_state().can_execute);
    let published = replacement.runtime.load().published_state();
    assert_ne!(
        published, AVAILABLE_CODE,
        "a retired instance does not publish"
    );
    assert_eq!(
        published & !STALE_BIT,
        CIRCUIT_OPEN_CODE,
        "it marks the code stale"
    );
    assert!(!replacement.routing_state().can_execute);
    assert_eq!(
        replacement.runtime.load().published_state(),
        CIRCUIT_OPEN_CODE,
        "the replacement's read published its own facts"
    );
    assert!(!replacement.is_available());
}

#[test]
fn a_shared_breaker_tripped_through_a_retired_worker_is_read() {
    let config = || CircuitBreakerConfig {
        failure_threshold: 1,
        ..CircuitBreakerConfig::default()
    };
    let retired = BasicWorkerBuilder::new("http://worker:8000")
        .health_config(no_health_check())
        .circuit_breaker_config(config())
        .build();
    retired.set_status(WorkerStatus::Ready);
    let replacement = BasicWorkerBuilder::new("http://worker:8000")
        .health_config(no_health_check())
        .circuit_breaker_config(config())
        .build();
    assert!(replacement.inherit_shared_state_from(&retired));
    retired.abort_background_tasks();
    assert_eq!(replacement.runtime.load().published_state(), AVAILABLE_CODE);

    retired.record_circuit_breaker_outcome(false);
    assert!(
        !replacement.circuit_breaker_can_execute(),
        "the breaker is shared"
    );
    assert_ne!(
        replacement.runtime.load().published_state(),
        AVAILABLE_CODE,
        "a trip through the retired instance leaves no available code behind"
    );
    assert!(!replacement.routing_state().can_execute);
    assert_eq!(
        replacement.runtime.load().published_state(),
        CIRCUIT_OPEN_CODE,
        "the replacement's read published the facts"
    );
    assert!(!replacement.is_available());
}

#[test]
fn a_stall_written_through_a_retired_worker_is_read() {
    let retired = BasicWorkerBuilder::new("http://worker:8000")
        .health_config(no_health_check())
        .build();
    retired.set_status(WorkerStatus::Ready);
    let replacement = BasicWorkerBuilder::new("http://worker:8000")
        .health_config(no_health_check())
        .build();
    assert!(replacement.inherit_shared_state_from(&retired));
    retired.abort_background_tasks();
    assert_eq!(replacement.runtime.load().published_state(), AVAILABLE_CODE);

    assert!(retired.set_stall(Some(StallReason::Unreachable)));
    assert!(
        !replacement.set_stall(Some(StallReason::Unreachable)),
        "the shared fact is written already: no edge"
    );
    assert!(!replacement.is_available());
    let stalled = routing_state_series(
        WorkerStatus::Ready,
        false,
        Some(StallReason::Unreachable),
        false,
    ) as u8
        + 1;
    assert_eq!(
        replacement.runtime.load().published_state(),
        stalled,
        "the replacement's read published the stall"
    );
    assert!(replacement.routing_state().stalled);
}

fn assert_no_publish_on<T: Send + 'static>(
    worker: &Arc<BasicWorker>,
    call: impl FnOnce(Arc<BasicWorker>) -> T + Send + 'static,
) -> T {
    use std::sync::mpsc;

    let rt = worker.runtime.load_full();
    let publish = rt.publish_lock();
    let (tx, rx) = mpsc::channel();
    let w = Arc::clone(worker);
    let handle = thread::spawn(move || {
        let out = call(w);
        let _ = tx.send(out);
    });
    match rx.recv_timeout(Duration::from_secs(2)) {
        Ok(out) => {
            drop(publish);
            handle.join().expect("reader thread finished");
            out
        }
        Err(_) => {
            drop(publish);
            handle.join().expect("reader thread finished");
            panic!("call acquired publish_lock when state did not change");
        }
    }
}

#[test]
fn circuit_breaker_state_publishes_on_timeout_and_skips_unchanged_reads() {
    use crate::runtime::published_word;

    let unpublished_recorder = PrometheusBuilder::new().build_recorder();
    let unpublished_handle = unpublished_recorder.handle();
    metrics::with_local_recorder(&unpublished_recorder, || {
        let unpublished = Arc::new(
            BasicWorkerBuilder::new("http://worker:8000")
                .health_config(no_health_check())
                .build(),
        );
        assert_eq!(
            assert_no_publish_on(&unpublished, |w| w.circuit_breaker_state()),
            CircuitState::Closed
        );
        assert_eq!(unpublished.circuit_breaker_state(), CircuitState::Closed);
        assert_eq!(unpublished.runtime.load().published_state(), 0);
        assert!(state_series(&unpublished_handle.render()).is_empty());

        let unexpired = Arc::new(
            BasicWorkerBuilder::new("http://worker:8000")
                .health_config(no_health_check())
                .circuit_breaker_config(CircuitBreakerConfig {
                    failure_threshold: 1,
                    timeout_duration: Duration::from_secs(60),
                    ..CircuitBreakerConfig::default()
                })
                .build(),
        );
        unexpired.set_status(WorkerStatus::Ready);
        assert_eq!(
            assert_no_publish_on(&unexpired, |w| w.circuit_breaker_state()),
            CircuitState::Closed
        );
        unexpired.record_circuit_breaker_outcome(false);
        assert_eq!(
            unexpired.runtime.load().published_state(),
            CIRCUIT_OPEN_CODE
        );
        assert_eq!(
            current_state(&unpublished_handle.render()),
            "excluded/circuit_open"
        );
        assert!(!unexpired.published_available());
        assert_eq!(
            assert_no_publish_on(&unexpired, |w| w.circuit_breaker_state()),
            CircuitState::Open
        );
        let idle = PrometheusBuilder::new().build_recorder();
        let idle_handle = idle.handle();
        metrics::with_local_recorder(&idle, || {
            assert_eq!(unexpired.circuit_breaker_state(), CircuitState::Open);
            assert!(state_series(&idle_handle.render()).is_empty());
        });
        assert_eq!(
            unexpired.runtime.load().published_state(),
            CIRCUIT_OPEN_CODE
        );
    });

    let recorder = PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();
    metrics::with_local_recorder(&recorder, || {
        let worker = Arc::new(
            BasicWorkerBuilder::new("http://worker:8000")
                .health_config(no_health_check())
                .circuit_breaker_config(CircuitBreakerConfig {
                    failure_threshold: 1,
                    success_threshold: 1,
                    timeout_duration: Duration::ZERO,
                    ..CircuitBreakerConfig::default()
                })
                .build(),
        );
        worker.set_status(WorkerStatus::Ready);
        assert_eq!(current_state(&handle.render()), "available/none");
        assert!(worker.published_available());

        worker.record_circuit_breaker_outcome(false);
        assert_eq!(
            worker.circuit_breaker.load().peek_state(),
            CircuitState::Open
        );
        assert_eq!(worker.runtime.load().published_state(), CIRCUIT_OPEN_CODE);
        assert_eq!(current_state(&handle.render()), "excluded/circuit_open");
        assert!(!worker.published_available());

        let before = published_word();
        assert_eq!(worker.circuit_breaker_state(), CircuitState::HalfOpen);
        assert_eq!(current_state(&handle.render()), "available/none");
        assert!(worker.published_available());
        assert_eq!(worker.runtime.load().published_state(), AVAILABLE_CODE);
        assert!(published_word() > before);

        assert_eq!(
            assert_no_publish_on(&worker, |w| w.circuit_breaker_state()),
            CircuitState::HalfOpen
        );
        let again = PrometheusBuilder::new().build_recorder();
        let again_handle = again.handle();
        metrics::with_local_recorder(&again, || {
            assert_eq!(worker.circuit_breaker_state(), CircuitState::HalfOpen);
            assert!(state_series(&again_handle.render()).is_empty());
        });

        worker.record_circuit_breaker_outcome(true);
        assert_eq!(
            assert_no_publish_on(&worker, |w| w.circuit_breaker_state()),
            CircuitState::Closed
        );
    });
}

#[test]
fn registry_stats_publishes_worker_state_on_breaker_timeout() {
    let recorder = PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();
    metrics::with_local_recorder(&recorder, || {
        let registry = crate::test_support::WorkerRegistry::new();
        let worker: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("http://worker:8000")
                .health_config(no_health_check())
                .circuit_breaker_config(CircuitBreakerConfig {
                    failure_threshold: 1,
                    timeout_duration: Duration::ZERO,
                    ..CircuitBreakerConfig::default()
                })
                .build(),
        );
        registry
            .register(Arc::clone(&worker))
            .expect("register worker");

        worker.record_circuit_breaker_outcome(false);
        assert!(!worker.published_available());
        assert_eq!(current_state(&handle.render()), "excluded/circuit_open");

        let stats = registry.stats();
        assert_eq!(stats.circuit_breaker_open, 0);
        assert_eq!(stats.circuit_breaker_half_open, 1);
        assert!(worker.published_available());
        assert_eq!(current_state(&handle.render()), "available/none");

        worker.set_status(WorkerStatus::NotReady);
        worker.record_circuit_breaker_outcome(false);
        worker.set_status(WorkerStatus::Ready);
        assert!(!worker.published_available());
        assert_eq!(current_state(&handle.render()), "excluded/circuit_open");

        let stats = registry.stats();
        assert_eq!(stats.circuit_breaker_open, 0);
        assert_eq!(stats.circuit_breaker_half_open, 1);
        assert!(!worker.readmit_circuit_breaker());
        assert!(worker.published_available());
        assert_eq!(current_state(&handle.render()), "available/none");
    });
}

#[test]
fn circuit_breaker_state_repairs_state_after_concurrent_open_publish() {
    use std::sync::mpsc;

    use metrics::{
        Counter, Gauge, Histogram, Key, KeyName, Metadata, Recorder, SharedString, Unit,
    };

    struct SignalOnGauge<'a, R> {
        inner: &'a R,
        name: &'static str,
        tx: mpsc::SyncSender<()>,
    }

    impl<R: Recorder> Recorder for SignalOnGauge<'_, R> {
        fn describe_counter(&self, key: KeyName, unit: Option<Unit>, description: SharedString) {
            self.inner.describe_counter(key, unit, description);
        }

        fn describe_gauge(&self, key: KeyName, unit: Option<Unit>, description: SharedString) {
            self.inner.describe_gauge(key, unit, description);
        }

        fn describe_histogram(&self, key: KeyName, unit: Option<Unit>, description: SharedString) {
            self.inner.describe_histogram(key, unit, description);
        }

        fn register_counter(&self, key: &Key, metadata: &Metadata<'_>) -> Counter {
            self.inner.register_counter(key, metadata)
        }

        fn register_gauge(&self, key: &Key, metadata: &Metadata<'_>) -> Gauge {
            if key.name() == self.name {
                let _ = self.tx.try_send(());
            }
            self.inner.register_gauge(key, metadata)
        }

        fn register_histogram(&self, key: &Key, metadata: &Metadata<'_>) -> Histogram {
            self.inner.register_histogram(key, metadata)
        }
    }

    let recorder = PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();
    metrics::with_local_recorder(&recorder, || {
        let worker = BasicWorkerBuilder::new("http://worker:8000")
            .health_config(no_health_check())
            .circuit_breaker_config(CircuitBreakerConfig {
                failure_threshold: 1,
                timeout_duration: Duration::ZERO,
                ..CircuitBreakerConfig::default()
            })
            .build();
        worker.set_status(WorkerStatus::Ready);
        assert_eq!(current_state(&handle.render()), "available/none");

        worker.circuit_breaker.load().record_failure();
        assert_eq!(
            worker.circuit_breaker.load().peek_state(),
            CircuitState::Open
        );
        let rt = worker.runtime.load_full();
        let (entered_tx, entered_rx) = mpsc::sync_channel(1);
        let (done_tx, done_rx) = mpsc::sync_channel(1);
        let recorder_ref = &recorder;
        let worker_ref = &worker;
        let (early, returned) = thread::scope(|scope| {
            let guard = rt.publish_lock();
            let reader = scope.spawn(move || {
                let signaling = SignalOnGauge {
                    inner: recorder_ref,
                    name: "smg_worker_cb_state",
                    tx: entered_tx,
                };
                let out =
                    metrics::with_local_recorder(&signaling, || worker_ref.circuit_breaker_state());
                let _ = done_tx.send(out);
                out
            });
            let entered = entered_rx.recv_timeout(Duration::from_secs(2));
            if entered.is_err() {
                drop(guard);
                let _ = reader.join();
                panic!("reader exited or timed out before transitioning the breaker: {entered:?}");
            }
            let early = done_rx.recv_timeout(Duration::from_millis(50));
            rt.swap_published_state(CIRCUIT_OPEN_CODE);
            Metrics::set_worker_state(worker.url(), "excluded", "circuit_open", true);
            Metrics::set_worker_state(worker.url(), "available", "none", false);
            drop(guard);
            let returned = reader.join().expect("reader thread finished");
            (early, returned)
        });

        assert!(
            early.is_err(),
            "reader must wait on publish_lock before returning"
        );
        assert_eq!(returned, CircuitState::HalfOpen);
        assert!(worker.published_available());
        assert_eq!(rt.published_state(), AVAILABLE_CODE);
        assert_eq!(current_state(&handle.render()), "available/none");
    });
}

#[test]
fn readmit_circuit_breaker_clears_stale_open_bit_when_already_half_open() {
    let recorder = PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();
    metrics::with_local_recorder(&recorder, || {
        let worker = Arc::new(
            BasicWorkerBuilder::new("http://worker:8000")
                .health_config(no_health_check())
                .circuit_breaker_config(CircuitBreakerConfig {
                    failure_threshold: 1,
                    timeout_duration: Duration::ZERO,
                    ..CircuitBreakerConfig::default()
                })
                .build(),
        );
        worker.set_status(WorkerStatus::Ready);
        worker.record_circuit_breaker_outcome(false);
        assert_eq!(worker.runtime.load().published_state(), CIRCUIT_OPEN_CODE);
        assert_eq!(current_state(&handle.render()), "excluded/circuit_open");

        assert_eq!(
            worker.circuit_breaker.load().state(),
            CircuitState::HalfOpen
        );
        assert_eq!(worker.runtime.load().published_state(), CIRCUIT_OPEN_CODE);
        assert!(!worker.published_available());

        assert!(!worker.readmit_circuit_breaker());
        assert!(worker.published_available());
        assert_eq!(worker.runtime.load().published_state(), AVAILABLE_CODE);
        assert_eq!(current_state(&handle.render()), "available/none");
        assert!(!assert_no_publish_on(&worker, |w| {
            w.readmit_circuit_breaker()
        }));
    });
}

#[test]
fn circuit_breaker_state_clears_stale_open_bit_when_already_half_open() {
    let recorder = PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();
    metrics::with_local_recorder(&recorder, || {
        let worker = Arc::new(
            BasicWorkerBuilder::new("http://worker:8000")
                .health_config(no_health_check())
                .circuit_breaker_config(CircuitBreakerConfig {
                    failure_threshold: 1,
                    timeout_duration: Duration::ZERO,
                    ..CircuitBreakerConfig::default()
                })
                .build(),
        );
        worker.set_status(WorkerStatus::Ready);
        worker.record_circuit_breaker_outcome(false);
        assert_eq!(worker.runtime.load().published_state(), CIRCUIT_OPEN_CODE);
        assert_eq!(current_state(&handle.render()), "excluded/circuit_open");

        assert_eq!(
            worker.circuit_breaker.load().state(),
            CircuitState::HalfOpen
        );
        assert_eq!(worker.runtime.load().published_state(), CIRCUIT_OPEN_CODE);
        assert!(!worker.published_available());

        assert_eq!(worker.circuit_breaker_state(), CircuitState::HalfOpen);
        assert!(worker.published_available());
        assert_eq!(worker.runtime.load().published_state(), AVAILABLE_CODE);
        assert_eq!(current_state(&handle.render()), "available/none");
        assert_eq!(
            assert_no_publish_on(&worker, |w| w.circuit_breaker_state()),
            CircuitState::HalfOpen
        );
    });
}

#[test]
fn a_retired_worker_circuit_breaker_state_does_not_publish_over_its_replacement() {
    let retired = BasicWorkerBuilder::new("http://worker:8000")
        .health_config(no_health_check())
        .circuit_breaker_config(CircuitBreakerConfig {
            failure_threshold: 1,
            timeout_duration: Duration::ZERO,
            ..CircuitBreakerConfig::default()
        })
        .build();
    retired.set_status(WorkerStatus::Ready);
    let replacement = BasicWorkerBuilder::new("http://worker:8000")
        .health_config(no_health_check())
        .circuit_breaker_config(CircuitBreakerConfig {
            failure_threshold: 2,
            timeout_duration: Duration::from_secs(60),
            ..CircuitBreakerConfig::default()
        })
        .build();
    assert!(replacement.inherit_shared_state_from(&retired));
    retired.abort_background_tasks();

    retired.record_circuit_breaker_outcome(false);
    replacement.record_circuit_breaker_outcome(false);
    replacement.record_circuit_breaker_outcome(false);
    assert_eq!(
        replacement.runtime.load().published_state(),
        CIRCUIT_OPEN_CODE
    );

    assert_eq!(retired.circuit_breaker_state(), CircuitState::HalfOpen);
    let published = replacement.runtime.load().published_state();
    assert_ne!(
        published, AVAILABLE_CODE,
        "a retired instance does not publish"
    );
    assert_eq!(
        published,
        CIRCUIT_OPEN_CODE | STALE_BIT,
        "it marks the code stale"
    );
    assert!(!replacement.is_available());
    assert_eq!(
        replacement.runtime.load().published_state(),
        CIRCUIT_OPEN_CODE
    );
}

#[tokio::test]
async fn a_failed_http_admin_call_names_the_worker_once_without_the_clients_url() {
    let refused = RefusedAddress::reserve();
    let url = format!("{}/?token=s3cret", refused.http_url());
    let text = BasicWorkerBuilder::new(&url)
        .build()
        .flush_cache()
        .await
        .expect_err("nothing listens at the address")
        .to_string();
    assert!(!text.contains("s3cret"), "{text}");
    assert_eq!(
        text.matches(&refused.addr().to_string()).count(),
        1,
        "{text}"
    );
}

#[tracing_test::traced_test]
#[tokio::test]
async fn a_failed_http_health_check_is_logged_without_the_clients_url() {
    let refused = RefusedAddress::reserve();
    let url = format!("{}/?token=s3cret", refused.http_url());
    let worker = BasicWorkerBuilder::new(&url).build();

    worker
        .check_health_async()
        .await
        .expect_err("nothing listens at the address");

    assert!(!logs_contain("s3cret"));
    assert!(logs_contain(&format!(
        "HTTP health check failed for {}/health:",
        refused.http_url()
    )));
}

#[test]
fn a_worker_and_its_metadata_print_no_api_key() {
    let marker = "marble";
    let url = "http://worker:8000";
    let debug = |worker: &BasicWorker| {
        let metadata = worker.metadata();
        [
            format!("{metadata:?}"),
            format!("{metadata:#?}"),
            format!("{worker:?}"),
            format!("{worker:#?}"),
        ]
    };

    let worker = BasicWorkerBuilder::new(url).api_key(marker).build();
    for text in debug(&worker) {
        assert!(!text.contains(marker), "{text}");
        assert!(text.contains("api_key: Some("), "{text}");
        assert!(text.contains(r#""<redacted>""#), "{text}");
    }

    let worker = BasicWorkerBuilder::new(url).build();
    for text in debug(&worker) {
        assert!(text.contains("api_key: None"), "{text}");
    }
}

#[test]
fn basic_worker_card_provider_index_tracks_spec_and_overrides() {
    use crate::worker::ProviderType;

    let worker = BasicWorkerBuilder::new("http://proxy:8000")
        .models(vec![
            ModelCard::new("model-a")
                .with_alias("model-a-alias")
                .with_provider(ProviderType::OpenAI),
            ModelCard::new("explicit-none"),
        ])
        .build();
    let cloned = worker.clone();

    assert_eq!(worker.single_spec_provider(), None);
    assert_eq!(
        worker.known_card_provider("model-a"),
        Some(Some(ProviderType::OpenAI))
    );
    assert_eq!(
        worker.known_card_provider("model-a-alias"),
        Some(Some(ProviderType::OpenAI))
    );
    assert_eq!(worker.known_card_provider("explicit-none"), Some(None));
    assert_eq!(worker.known_card_provider("unseen"), None);

    worker.set_models(vec![
        ModelCard::new("model-a").with_provider(ProviderType::Anthropic),
        ModelCard::new("added").with_provider(ProviderType::Gemini),
        ModelCard::new("explicit-none"),
    ]);
    assert_eq!(
        cloned.known_card_provider("model-a"),
        Some(Some(ProviderType::Anthropic))
    );
    assert_eq!(
        cloned.known_card_provider("model-a-alias"),
        Some(Some(ProviderType::OpenAI))
    );
    assert_eq!(
        cloned.known_card_provider("added"),
        Some(Some(ProviderType::Gemini))
    );
    assert_eq!(cloned.known_card_provider("explicit-none"), Some(None));

    worker.set_models(vec![]);
    assert_eq!(
        cloned.known_card_provider("model-a"),
        Some(Some(ProviderType::OpenAI))
    );
    assert_eq!(cloned.known_card_provider("added"), None);

    worker.set_models(vec![ModelCard::new("model-a")]);
    assert_eq!(
        worker.known_card_provider("model-a"),
        Some(Some(ProviderType::OpenAI))
    );

    let uniform = BasicWorkerBuilder::new("http://proxy:8001")
        .models(vec![
            ModelCard::new("ant-1").with_provider(ProviderType::Anthropic),
            ModelCard::new("ant-2").with_provider(ProviderType::Anthropic),
        ])
        .build();
    assert_eq!(
        uniform.single_spec_provider(),
        Some(&ProviderType::Anthropic)
    );

    let mixed = BasicWorkerBuilder::new("http://proxy:8002")
        .models(vec![
            ModelCard::new("ant-1").with_provider(ProviderType::Anthropic),
            ModelCard::new("oai-1").with_provider(ProviderType::OpenAI),
        ])
        .build();
    assert_eq!(mixed.single_spec_provider(), None);

    let wildcard = BasicWorkerBuilder::new("http://proxy:8003").build();
    assert_eq!(wildcard.single_spec_provider(), None);
}

#[test]
fn test_worker_models_find_prefers_canonical_id_over_earlier_alias() {
    let models = WorkerModels::Multi(vec![
        ModelCard::new("a")
            .with_alias("b")
            .with_alias("shared")
            .with_context_length(1024),
        ModelCard::new("b")
            .with_alias("shared")
            .with_context_length(4096),
        ModelCard::new("a").with_context_length(9999),
    ]);

    let card_b = models.find("b").expect("canonical b must resolve");
    assert_eq!(card_b.id, "b");
    assert_eq!(card_b.context_length, Some(4096));

    let card_a = models.find("a").expect("first canonical a must win");
    assert_eq!(card_a.id, "a");
    assert_eq!(card_a.context_length, Some(1024));

    let shared = models
        .find("shared")
        .expect("first alias match must win when no canonical ID matches");
    assert_eq!(shared.id, "a");

    assert!(models.find("missing").is_none());
    assert!(WorkerModels::Wildcard.find("a").is_none());
    assert!(WorkerModels::Wildcard.supports("a"));
    assert!(!WorkerModels::Multi(vec![]).supports("a"));
}

#[test]
fn test_basic_worker_card_index_prefers_canonical_id_and_tracks_set_models() {
    use crate::worker::ProviderType;

    let native_b = BasicWorkerBuilder::new("http://proxy:8004")
        .models(vec![
            ModelCard::new("a")
                .with_alias("b")
                .with_provider(ProviderType::OpenAI)
                .with_context_length(1024),
            ModelCard::new("b").with_context_length(4096),
        ])
        .build();

    assert_eq!(native_b.known_card_provider("b"), Some(None));
    assert_eq!(native_b.provider_for_model("b"), None);
    assert_eq!(
        native_b.provider_for_model("a"),
        Some(&ProviderType::OpenAI)
    );
    assert_eq!(native_b.context_length("b"), Some(4096));
    assert!(native_b.supports_model("b"));
    assert!(!native_b.supports_model("missing"));

    let worker = BasicWorkerBuilder::new("http://proxy:8005")
        .models(vec![
            ModelCard::new("a")
                .with_alias("b")
                .with_alias("shared")
                .with_provider(ProviderType::OpenAI)
                .with_context_length(1024),
            ModelCard::new("b")
                .with_alias("shared")
                .with_provider(ProviderType::Anthropic)
                .with_context_length(4096),
        ])
        .build();
    let cloned = worker.clone();

    assert_eq!(
        worker.provider_for_model("b"),
        Some(&ProviderType::Anthropic)
    );
    assert_eq!(
        worker.provider_for_model("shared"),
        Some(&ProviderType::OpenAI)
    );
    assert_eq!(
        worker.known_card_provider("shared"),
        Some(Some(ProviderType::OpenAI))
    );
    assert_eq!(
        worker.known_card_provider("b"),
        Some(Some(ProviderType::Anthropic))
    );
    assert_eq!(worker.context_length("b"), Some(4096));
    assert_eq!(worker.context_length("missing"), Some(1024));
    assert!(worker.models_override().is_wildcard());

    worker.set_models(vec![
        ModelCard::new("a")
            .with_alias("b")
            .with_provider(ProviderType::OpenAI)
            .with_context_length(2048),
        ModelCard::new("b")
            .with_provider(ProviderType::Gemini)
            .with_context_length(8192),
    ]);
    assert_eq!(cloned.models_override().all().len(), 2);
    assert_eq!(
        cloned
            .models_override()
            .find("b")
            .and_then(|c| c.provider.as_ref()),
        Some(&ProviderType::Gemini)
    );
    assert_eq!(cloned.context_length("b"), Some(8192));
    assert_eq!(cloned.context_length("missing"), Some(2048));
    assert!(cloned.supports_model("b"));
    assert!(!cloned.supports_model("shared"));
    assert_eq!(
        cloned.known_card_provider("b"),
        Some(Some(ProviderType::Gemini))
    );

    worker.set_models(vec![]);
    assert!(cloned.models_override().is_wildcard());
    assert_eq!(cloned.context_length("b"), Some(4096));
    assert!(cloned.supports_model("shared"));
    assert_eq!(
        cloned.known_card_provider("b"),
        Some(Some(ProviderType::Anthropic))
    );
    assert_eq!(cloned.models().len(), 2);
}

#[test]
fn test_basic_worker_known_card_provider_follows_winning_card_on_shared_alias_and_duplicate_id() {
    use crate::worker::ProviderType;

    let shared_alias = BasicWorkerBuilder::new("http://proxy:8006")
        .models(vec![
            ModelCard::new("a")
                .with_alias("shared")
                .with_context_length(1024),
            ModelCard::new("b")
                .with_alias("shared")
                .with_provider(ProviderType::Anthropic)
                .with_context_length(4096),
        ])
        .build();

    assert_eq!(shared_alias.known_card_provider("shared"), Some(None));
    assert_eq!(shared_alias.provider_for_model("shared"), None);
    assert_eq!(shared_alias.context_length("shared"), Some(1024));

    let dup_canonical = BasicWorkerBuilder::new("http://proxy:8007")
        .models(vec![
            ModelCard::new("a").with_context_length(1024),
            ModelCard::new("a")
                .with_provider(ProviderType::Anthropic)
                .with_context_length(4096),
        ])
        .build();

    assert_eq!(dup_canonical.known_card_provider("a"), Some(None));
    assert_eq!(dup_canonical.provider_for_model("a"), None);
    assert_eq!(dup_canonical.context_length("a"), Some(1024));

    let wildcard = BasicWorkerBuilder::new("http://proxy:8008").build();
    wildcard.set_models(vec![
        ModelCard::new("a").with_alias("shared"),
        ModelCard::new("b")
            .with_alias("shared")
            .with_provider(ProviderType::Anthropic),
    ]);
    assert_eq!(wildcard.known_card_provider("shared"), Some(None));
}

#[test]
fn test_basic_worker_single_card_fast_path_with_and_without_aliases() {
    use crate::worker::ProviderType;

    let single = BasicWorkerBuilder::new("http://local:8009")
        .model(
            ModelCard::new("llama")
                .with_provider(ProviderType::OpenAI)
                .with_context_length(8192),
        )
        .build();

    assert!(single.supports_model("llama"));
    assert!(!single.supports_model("other"));
    assert_eq!(
        single.provider_for_model("llama"),
        Some(&ProviderType::OpenAI)
    );
    assert_eq!(single.provider_for_model("other"), None);
    assert_eq!(
        single.known_card_provider("llama"),
        Some(Some(ProviderType::OpenAI))
    );
    assert_eq!(single.known_card_provider("other"), None);
    assert_eq!(single.context_length("llama"), Some(8192));
    assert_eq!(single.context_length("other"), Some(8192));

    single.set_models(vec![ModelCard::new("qwen")
        .with_provider(ProviderType::Gemini)
        .with_context_length(4096)]);
    assert!(single.supports_model("qwen"));
    assert!(!single.supports_model("llama"));
    assert_eq!(
        single.known_card_provider("qwen"),
        Some(Some(ProviderType::Gemini))
    );
    assert_eq!(single.context_length("qwen"), Some(4096));

    single.set_models(vec![ModelCard::new("qwen")
        .with_alias("qwen-alias")
        .with_provider(ProviderType::Anthropic)
        .with_context_length(16384)]);
    assert!(single.supports_model("qwen"));
    assert!(single.supports_model("qwen-alias"));
    assert_eq!(
        single.known_card_provider("qwen-alias"),
        Some(Some(ProviderType::Anthropic))
    );
    assert_eq!(single.context_length("qwen-alias"), Some(16384));

    single.set_models(vec![]);
    assert!(single.supports_model("llama"));
    assert!(!single.supports_model("qwen-alias"));

    let single_in_multi = BasicWorkerBuilder::new("http://local:8010")
        .models(WorkerModels::Multi(vec![
            ModelCard::new("solo").with_context_length(2048)
        ]))
        .build();
    assert!(single_in_multi.supports_model("solo"));
    assert!(!single_in_multi.supports_model("other"));
    assert_eq!(single_in_multi.context_length("solo"), Some(2048));
}

#[test]
fn unrelated_worker_publish_does_not_retry_routing_state_slow() {
    let w = BasicWorkerBuilder::new("http://worker-a:8000")
        .health_config(no_health_check())
        .build();
    let other = BasicWorkerBuilder::new("http://worker-b:8000")
        .health_config(no_health_check())
        .build();
    w.set_status(WorkerStatus::Ready);
    other.set_status(WorkerStatus::Ready);
    let rt = w.runtime.load();
    rt.swap_published_state(2);

    let mut attempts = 0usize;
    let facts = w.routing_state_slow_with(&rt, || {
        attempts += 1;
        if attempts <= 3 {
            other.set_overloaded(!attempts.is_multiple_of(2));
        }
    });
    assert_eq!(
        attempts, 1,
        "unrelated worker publishes must not force routing_state_slow retries"
    );
    assert!(facts.eligible());
}

#[test]
fn routing_state_slow_bounds_retries_and_falls_back_conservatively_under_worker_churn() {
    let w = BasicWorkerBuilder::new("http://worker-churn:8000")
        .health_config(no_health_check())
        .build();
    w.set_status(WorkerStatus::Ready);
    let rt = w.runtime.load();
    rt.swap_published_state(2);

    let mut attempts = 0usize;
    let facts = w.routing_state_slow_with(&rt, || {
        attempts += 1;
        assert!(
            attempts <= 8,
            "routing_state_slow spun past O(1) retry bound under worker churn"
        );
        rt.swap_published_state(if attempts.is_multiple_of(2) { 2 } else { 3 });
    });
    assert_eq!(attempts, 4);
    assert!(!facts.eligible());
    assert!(!facts.eligible_ignoring_overload());
    assert!(!facts.can_execute);
}

#[test]
fn routing_state_slow_validates_stalled_snapshots_and_clears_can_execute_on_exhaustion() {
    use std::sync::{
        atomic::{AtomicBool, Ordering},
        Barrier,
    };

    let w = BasicWorkerBuilder::new("http://worker-stalled-recheck:8000")
        .health_config(no_health_check())
        .circuit_breaker_config(CircuitBreakerConfig {
            failure_threshold: 1,
            ..CircuitBreakerConfig::default()
        })
        .build();
    w.set_status(WorkerStatus::Ready);
    assert!(w.set_stall(Some(StallReason::Unreachable)));
    let rt = w.runtime.load();

    let mut attempts = 0usize;
    let facts = w.routing_state_slow_with(&rt, || {
        attempts += 1;
        if attempts == 1 {
            w.record_circuit_breaker_outcome(false);
        }
    });
    assert_eq!(
        attempts, 1,
        "stalled snapshots must still be revalidated when healthy && can_execute"
    );
    assert!(
        !facts.can_execute,
        "breaker opening during a stalled snapshot must clear can_execute: {facts:?}"
    );

    let race = Arc::new(
        BasicWorkerBuilder::new("http://worker-stalled-fallback-race:8000")
            .health_config(no_health_check())
            .circuit_breaker_config(CircuitBreakerConfig {
                failure_threshold: 1,
                ..CircuitBreakerConfig::default()
            })
            .build(),
    );
    race.set_status(WorkerStatus::Ready);
    assert!(race.set_overloaded(true));
    let done = Arc::new(AtomicBool::new(false));
    let start = Arc::new(Barrier::new(2));
    let (r_worker, r_done, r_start) = (Arc::clone(&race), Arc::clone(&done), Arc::clone(&start));
    let reader = thread::spawn(move || {
        r_start.wait();
        while !r_done.load(Ordering::Relaxed) {
            let s = r_worker.routing_state();
            assert!(
                !(s.can_execute && s.stalled),
                "stalled fallback must never see stale can_execute=true after breaker opens: {s:?}"
            );
        }
    });
    start.wait();
    for _ in 0..20_000 {
        race.record_circuit_breaker_outcome(false);
        let _ = race.set_stall(Some(StallReason::Unreachable));
        let _ = race.set_overloaded(false);
        let _ = race.set_overloaded(true);
        let _ = race.set_stall(None);
        race.reset_circuit_breaker();
    }
    done.store(true, Ordering::Relaxed);
    reader
        .join()
        .expect("reader never saw torn can_execute && stalled");
}

#[test]
fn routing_state_slow_rejects_mutations_paused_before_publish_lock() {
    let w = Arc::new(
        BasicWorkerBuilder::new("http://worker-paused-publish:8000")
            .health_config(no_health_check())
            .circuit_breaker_config(CircuitBreakerConfig {
                failure_threshold: 1,
                ..CircuitBreakerConfig::default()
            })
            .build(),
    );
    w.set_status(WorkerStatus::Ready);
    let rt = w.runtime.load_full();
    rt.swap_published_state(2);
    let cb = w.circuit_breaker.load_full();

    let hold = rt.publish_lock();
    let mut attempts = 0usize;
    let mut writers = Vec::new();
    let facts = w.routing_state_slow_with(&rt, || {
        attempts += 1;
        let w1 = Arc::clone(&w);
        writers.push(thread::spawn(move || {
            w1.record_circuit_breaker_outcome(false);
        }));
        while cb.peek_state() != CircuitState::Open {
            std::hint::spin_loop();
        }
        let w2 = Arc::clone(&w);
        writers.push(thread::spawn(move || {
            w2.reset_circuit_breaker();
        }));
        while cb.peek_state() != CircuitState::Closed {
            std::hint::spin_loop();
        }
    });
    drop(hold);
    for t in writers {
        t.join().expect("writer finished");
    }
    assert_eq!(
        attempts, 4,
        "routing mutations paused before publish_lock must force retries"
    );
    assert!(
        !facts.can_execute,
        "exhausting retries against mutations paused before publish_lock must clear can_execute: {facts:?}"
    );

    let g1 = rt.begin_routing_write();
    let g2 = rt.begin_routing_write();
    let mut active_attempts = 0usize;
    let active_facts = w.routing_state_slow_with(&rt, || {
        active_attempts += 1;
    });
    drop((g1, g2));
    assert_eq!(active_attempts, 4);
    assert!(
        !active_facts.can_execute,
        "concurrent in-flight routing writes must force conservative fallback: {active_facts:?}"
    );
}

#[test]
fn publish_state_locked_rejects_torn_available_snapshot() {
    let w = BasicWorkerBuilder::new("http://worker-torn-publish:8000")
        .health_config(no_health_check())
        .circuit_breaker_config(CircuitBreakerConfig {
            failure_threshold: 1,
            ..CircuitBreakerConfig::default()
        })
        .build();
    w.set_status(WorkerStatus::Ready);
    assert!(w.set_overloaded(true));
    assert!(w.set_stall(Some(StallReason::Wedged)));
    let rt = w.runtime.load_full();
    let cb = w.circuit_breaker.load_full();
    assert!(!w.published_available());

    assert!(rt.set_overloaded(false));
    let mut attempts = 0usize;
    {
        let _publish = rt.publish_lock();
        let _ = w.publish_state_locked_with(&rt, false, || {
            attempts += 1;
            if attempts == 1 {
                rt.set_status(WorkerStatus::Failed);
                w.write_breaker(true, || cb.record_outcome(false));
                assert_eq!(
                    rt.clear_stall_for_contact(false),
                    Some((StallReason::Wedged, false))
                );
            }
        });
    }
    assert_ne!(
        rt.published_state(),
        AVAILABLE_CODE,
        "torn snapshot across demotion, breaker trip, and Wedged clear must never publish AVAILABLE_CODE"
    );
    assert_eq!(attempts, 2);
    assert_ne!(rt.published_state() & BREAKER_OPEN_BIT, 0);
    assert!(!w.published_available());
    assert!(!w.is_available());
    assert!(!w.routing_state().eligible());

    w.set_status(WorkerStatus::Ready);
    w.reset_circuit_breaker();
    assert!(w.published_available());
    let active = rt.begin_routing_write();
    let mut stale_attempts = 0usize;
    {
        let _publish = rt.publish_lock();
        let _ = w.publish_state_locked_with(&rt, false, || {
            stale_attempts += 1;
        });
    }
    assert_eq!(stale_attempts, 4);
    assert_ne!(rt.published_state() & STALE_BIT, 0);
    assert!(!w.published_available());
    drop(active);
    assert!(w.routing_state().eligible());
    assert_eq!(rt.published_state(), AVAILABLE_CODE);
}

#[test]
fn contended_demotion_updates_worker_state_gauge_after_last_writer_exits() {
    let recorder = PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();
    metrics::with_local_recorder(&recorder, || {
        let worker = BasicWorkerBuilder::new("http://worker:8000")
            .health_config(no_health_check())
            .build();
        worker.set_status(WorkerStatus::Ready);
        let rt = worker.runtime.load_full();
        assert_eq!(rt.published_state(), AVAILABLE_CODE);
        assert_eq!(current_state(&handle.render()), "available/none");

        // Hold routing_seq across all four snapshot attempts with no readiness observers
        // registered, as when `set_status(NotReady)` overlaps `note_transport_failure`.
        let active = rt.begin_routing_write();
        worker.set_status(WorkerStatus::NotReady);
        assert_ne!(rt.published_state() & STALE_BIT, 0);
        assert_eq!(current_state(&handle.render()), "available/none");

        drop(active);
        assert_eq!(
            rt.published_state() & STALE_BIT,
            0,
            "last routing writer exit must clear STALE_BIT without a routing read"
        );
        assert_eq!(
            current_state(&handle.render()),
            "excluded/not_ready",
            "smg_worker_state must update after last routing writer exits without observers or routing reads"
        );
    });
}

#[test]
fn last_routing_writer_under_publish_lock_defers_pending_publish_until_unlock() {
    use std::sync::mpsc;

    let worker = BasicWorkerBuilder::new("http://worker-reentrant-publish:8000")
        .health_config(no_health_check())
        .build();
    worker.set_status(WorkerStatus::Ready);
    let rt = worker.runtime.load_full();
    assert_eq!(rt.published_state(), AVAILABLE_CODE);

    // Arm `PUBLISH_RETRY_BIT` + `PendingPublish` behind writer A.
    let writer_a = rt.begin_routing_write();
    worker.set_status(WorkerStatus::NotReady);
    assert_ne!(rt.published_state() & STALE_BIT, 0);

    let (entered_tx, entered_rx) = mpsc::channel();
    let (drop_a_tx, drop_a_rx) = mpsc::channel();
    let (done_tx, done_rx) = mpsc::channel();
    let rt_bg = Arc::clone(&rt);
    let handle = thread::spawn(move || {
        rt_bg.with_publish_lock(|| {
            let inner = rt_bg.begin_routing_write();
            entered_tx.send(()).unwrap();
            drop_a_rx.recv().unwrap();
            // Writer A exited; `inner` drops last while this thread still holds `publish_lock`.
            drop(inner);
            rt_bg.set_status(WorkerStatus::NotReady);
        });
        let _ = done_tx.send(());
    });

    entered_rx
        .recv_timeout(Duration::from_secs(2))
        .expect("worker thread entered with_publish_lock");
    drop(writer_a);
    drop_a_tx.send(()).unwrap();

    done_rx
        .recv_timeout(Duration::from_secs(2))
        .expect("last routing writer under publish_lock deadlocked reacquiring publish_lock");
    handle.join().expect("thread finished cleanly");
    assert_eq!(
        rt.published_state() & STALE_BIT,
        0,
        "deferred publish retry must flush once PublishGuard unlocks"
    );
    assert!(!worker.published_available());

    // Also verify `stall_gauge_lock` does not self-deadlock when the last routing writer drops.
    worker.set_status(WorkerStatus::Ready);
    assert!(worker.published_available());
    let writer_b = rt.begin_routing_write();
    worker.set_status(WorkerStatus::NotReady);
    assert_ne!(rt.published_state() & STALE_BIT, 0);

    let (entered_tx2, entered_rx2) = mpsc::channel();
    let (drop_b_tx, drop_b_rx) = mpsc::channel();
    let (done_tx2, done_rx2) = mpsc::channel();
    let rt_bg2 = Arc::clone(&rt);
    let handle2 = thread::spawn(move || {
        let _gauge_lock = rt_bg2.stall_gauge_lock();
        let inner = rt_bg2.begin_routing_write();
        entered_tx2.send(()).unwrap();
        drop_b_rx.recv().unwrap();
        drop(inner);
        drop(_gauge_lock);
        let _ = done_tx2.send(());
    });

    entered_rx2
        .recv_timeout(Duration::from_secs(2))
        .expect("worker thread entered stall_gauge_lock");
    drop(writer_b);
    drop_b_tx.send(()).unwrap();

    done_rx2
        .recv_timeout(Duration::from_secs(2))
        .expect("last routing writer under stall_gauge_lock deadlocked reacquiring publish_lock");
    handle2.join().expect("thread finished cleanly");
    assert_eq!(rt.published_state() & STALE_BIT, 0);
    assert!(!worker.published_available());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn stale_publish_retry_is_bounded_and_repairs_via_coalesced_deferred_task() {
    use std::sync::atomic::AtomicUsize;

    use crate::runtime::WorkerReadinessObserver;

    #[derive(Debug)]
    struct Spy {
        calls: AtomicUsize,
    }
    impl WorkerReadinessObserver for Spy {
        fn on_readiness_changed(&self) {
            self.calls.fetch_add(1, Ordering::SeqCst);
        }
    }

    let worker = BasicWorkerBuilder::new("http://worker-bounded-retry:8000")
        .health_config(no_health_check())
        .build();
    worker.set_status(WorkerStatus::Ready);
    let rt = worker.runtime.load_full();
    assert_eq!(rt.published_state(), AVAILABLE_CODE);

    let spy = Arc::new(Spy {
        calls: AtomicUsize::new(0),
    });
    let _obs = rt.register_readiness_observer(Arc::clone(&spy) as Arc<dyn WorkerReadinessObserver>);

    // Move status without publishing, then mark stale and arm a pending publish with no writer
    // held across `arm_publish_retry`.
    rt.set_status(WorkerStatus::NotReady);
    let mut snapshot_calls = 0usize;
    {
        let _publish = rt.publish_lock();
        rt.mark_published_stale();
        assert!(rt.arm_publish_retry(
            worker.url(),
            worker.circuit_breaker.load_full(),
            worker.breaker_id()
        ));
        let _ = rt.retry_pending_publish_locked_with(|| {
            snapshot_calls += 1;
            // Break every snapshot attempt with a brief writer that exits before `arm_retry_bits`,
            // capping churn at 32 so an unbounded retry loop fails instead of hanging forever.
            if snapshot_calls <= 32 {
                let _brief_writer = rt.begin_routing_write();
            }
        });
        assert!(
            snapshot_calls <= 12,
            "retry_pending_publish_locked must bound synchronous retries under publish_lock (got {snapshot_calls} snapshot attempts)"
        );
        assert_ne!(
            rt.published_state() & STALE_BIT,
            0,
            "published_state must stay conservatively stale while deferred repair is pending"
        );
        assert!(rt.deferred_publish_scheduled());
        assert!(!worker.published_available());

        // A second exhausted caller while the deferred repair is already pending must coalesce
        // and stay bounded as well.
        let mut second_calls = 0usize;
        let _ = rt.retry_pending_publish_locked_with(|| {
            second_calls += 1;
            if second_calls <= 32 {
                let _brief_writer = rt.begin_routing_write();
            }
        });
        assert!(
            second_calls <= 12,
            "repeated exhausted retries must stay bounded (got {second_calls})"
        );
        assert!(rt.deferred_publish_scheduled());
        assert_ne!(rt.published_state() & STALE_BIT, 0);
        assert_eq!(
            spy.calls.load(Ordering::SeqCst),
            0,
            "mark_published_stale callback stays deferred until publish_lock releases"
        );
    }

    // Once `publish_lock` releases and churn stops, `mark_published_stale()` fires callback #1
    // and the coalesced deferred repair clears `STALE_BIT`, publishes `NotReady`, and fires
    // callback #2 (waiting within the deadline since the scheduled flag clears before notify).
    let deadline = time::Instant::now() + Duration::from_secs(2);
    while rt.published_state() & STALE_BIT != 0
        || rt.deferred_publish_scheduled()
        || spy.calls.load(Ordering::SeqCst) < 2
    {
        assert!(
            time::Instant::now() < deadline,
            "coalesced deferred publish repair did not clear STALE_BIT and notify observer (calls={})",
            spy.calls.load(Ordering::SeqCst)
        );
        time::sleep(Duration::from_millis(5)).await;
    }
    assert_eq!(rt.published_state() & STALE_BIT, 0);
    assert!(!worker.published_available());
    assert!(!worker.routing_state().healthy);
    assert!(
        spy.calls.load(Ordering::SeqCst) >= 2,
        "deferred repair must fire a notification beyond mark_published_stale's initial callback"
    );

    // Also verify the non-Tokio fallback thread clears `STALE_BIT` outside any Tokio runtime.
    let sync_worker = BasicWorkerBuilder::new("http://worker-bounded-retry-sync:8000")
        .health_config(no_health_check())
        .build();
    sync_worker.set_status(WorkerStatus::Ready);
    let sync_rt = sync_worker.runtime.load_full();
    sync_rt.set_status(WorkerStatus::NotReady);
    let sync_rt_bg = Arc::clone(&sync_rt);
    let sync_url = sync_worker.url().to_string();
    let sync_cb = sync_worker.circuit_breaker.load_full();
    let sync_breaker_id = sync_worker.breaker_id();
    thread::spawn(move || {
        let mut calls = 0usize;
        {
            let _publish = sync_rt_bg.publish_lock();
            sync_rt_bg.mark_published_stale();
            assert!(sync_rt_bg.arm_publish_retry(&sync_url, sync_cb, sync_breaker_id));
            let _ = sync_rt_bg.retry_pending_publish_locked_with(|| {
                calls += 1;
                if calls <= 32 {
                    let _brief_writer = sync_rt_bg.begin_routing_write();
                }
            });
            assert!(calls <= 12);
            assert!(sync_rt_bg.deferred_publish_scheduled());
        }
        let deadline = Instant::now() + Duration::from_secs(2);
        while sync_rt_bg.published_state() & STALE_BIT != 0
            || sync_rt_bg.deferred_publish_scheduled()
        {
            assert!(
                Instant::now() < deadline,
                "non-Tokio deferred publish repair did not clear STALE_BIT"
            );
            thread::sleep(Duration::from_millis(5));
        }
    })
    .join()
    .expect("non-Tokio deferred publish repair thread succeeded");
    assert!(!sync_worker.published_available());
    assert!(!sync_worker.routing_state().healthy);
}

#[test]
fn direct_handoff_replacement_with_open_breaker_does_not_inherit_available_code() {
    use crate::runtime::PoolRoutingSummary;

    let retired = BasicWorkerBuilder::new("http://worker-direct-handoff:8000")
        .health_config(no_health_check())
        .circuit_breaker_config(CircuitBreakerConfig {
            failure_threshold: 1,
            ..CircuitBreakerConfig::default()
        })
        .build();
    retired.set_status(WorkerStatus::Ready);
    assert_eq!(retired.runtime.load().published_state(), AVAILABLE_CODE);

    let replacement: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("http://worker-direct-handoff:8000")
            .health_config(no_health_check())
            .circuit_breaker_config(CircuitBreakerConfig {
                failure_threshold: 2,
                ..CircuitBreakerConfig::default()
            })
            .build(),
    );
    replacement.record_circuit_breaker_outcome(false);
    replacement.record_circuit_breaker_outcome(false);
    assert_eq!(replacement.circuit_breaker_state(), CircuitState::Open);

    assert!(replacement.inherit_shared_state_from(&retired));
    retired.abort_background_tasks();

    assert!(
        !replacement.routing_state().can_execute,
        "replacement with an open breaker must not bypass its breaker through predecessor's AVAILABLE_CODE"
    );
    assert!(
        !replacement.is_available(),
        "replacement with an open breaker must not report available after direct handoff"
    );
    assert!(
        !replacement.published_available(),
        "replacement with an open breaker must not report published_available after direct handoff"
    );
    assert_eq!(
        replacement
            .runtime_state()
            .expect("replacement runtime")
            .published_state(),
        CIRCUIT_OPEN_CODE
    );
    let summary = PoolRoutingSummary::from_workers(&[Arc::clone(&replacement)]).expect("summary");
    assert!(!summary.all_available());
}

#[tokio::test(flavor = "current_thread")]
async fn readiness_observer_rereading_stale_routing_state_does_not_starve_deferred_repair_on_current_thread(
) {
    use std::{cell::Cell, sync::atomic::AtomicUsize};

    use crate::runtime::{WorkerReadinessObserver, PUBLISH_SNAPSHOT_HOOK};

    std::thread_local! {
        static CHURN_BUDGET: Cell<usize> = const { Cell::new(0) };
    }

    fn brief_writer_hook(rt: &WorkerRuntime) {
        let left = CHURN_BUDGET.with(|b| {
            let cur = b.get();
            if cur > 0 {
                b.set(cur - 1);
            }
            cur
        });
        if left > 0 {
            let _writer = rt.begin_routing_write();
        }
    }

    struct HookReset;
    impl Drop for HookReset {
        fn drop(&mut self) {
            PUBLISH_SNAPSHOT_HOOK.set(None);
            CHURN_BUDGET.with(|b| b.set(0));
        }
    }

    #[derive(Debug)]
    struct RereadObserver {
        worker: Arc<BasicWorker>,
        calls: AtomicUsize,
        last_healthy: AtomicBool,
    }
    impl WorkerReadinessObserver for RereadObserver {
        fn on_readiness_changed(&self) {
            self.calls.fetch_add(1, Ordering::SeqCst);
            let state = self.worker.routing_state();
            self.last_healthy.store(state.healthy, Ordering::SeqCst);
        }
    }

    let worker = Arc::new(
        BasicWorkerBuilder::new("http://worker-current-thread-observer:8000")
            .health_config(no_health_check())
            .build(),
    );
    worker.set_status(WorkerStatus::Ready);
    let rt = worker.runtime.load_full();
    assert_eq!(rt.published_state(), AVAILABLE_CODE);

    let spy = Arc::new(RereadObserver {
        worker: Arc::clone(&worker),
        calls: AtomicUsize::new(0),
        last_healthy: AtomicBool::new(true),
    });
    let _obs = rt.register_readiness_observer(Arc::clone(&spy) as Arc<dyn WorkerReadinessObserver>);

    let _reset = HookReset;
    // Enough brief writers to fail the initial publish, its bounded sync retries, and the
    // observer's re-read — plus headroom so an unbounded synchronous callback loop visibly
    // drains churn before `set_status` ever yields to the current-thread runtime.
    CHURN_BUDGET.with(|b| b.set(96));
    PUBLISH_SNAPSHOT_HOOK.set(Some(brief_writer_hook));

    worker.set_status(WorkerStatus::NotReady);

    let sync_calls = spy.calls.load(Ordering::SeqCst);
    assert_eq!(
        sync_calls, 1,
        "observer rereading stale routing_state must coalesce behind deferred repair instead of looping synchronously (got {sync_calls} synchronous callbacks)"
    );
    assert!(
        rt.deferred_publish_scheduled(),
        "deferred repair task must still be pending on the current-thread runtime"
    );
    assert_ne!(rt.published_state() & STALE_BIT, 0);

    // Stop brief-writer churn and yield to the current-thread runtime so the deferred task runs.
    CHURN_BUDGET.with(|b| b.set(0));
    PUBLISH_SNAPSHOT_HOOK.set(None);

    let deadline = time::Instant::now() + Duration::from_secs(2);
    while rt.published_state() & STALE_BIT != 0
        || rt.deferred_publish_scheduled()
        || spy.calls.load(Ordering::SeqCst) < 2
    {
        assert!(
            time::Instant::now() < deadline,
            "deferred repair did not run and notify observer on current-thread runtime (calls={})",
            spy.calls.load(Ordering::SeqCst)
        );
        time::sleep(Duration::from_millis(5)).await;
    }
    assert_eq!(rt.published_state() & STALE_BIT, 0);
    assert!(!worker.published_available());
    assert!(!spy.last_healthy.load(Ordering::SeqCst));
}

#[test]
fn unpolled_deferred_publish_task_drop_resets_flag_and_repairs_when_no_writer_remains() {
    use std::sync::atomic::AtomicUsize;

    use crate::runtime::WorkerReadinessObserver;

    #[derive(Debug)]
    struct Spy(AtomicUsize);
    impl WorkerReadinessObserver for Spy {
        fn on_readiness_changed(&self) {
            self.0.fetch_add(1, Ordering::SeqCst);
        }
    }

    let worker = BasicWorkerBuilder::new("http://worker-unpolled-drop:8000")
        .health_config(no_health_check())
        .build();
    worker.set_status(WorkerStatus::Ready);
    let rt = worker.runtime.load_full();
    let spy = Arc::new(Spy(AtomicUsize::new(0)));
    let _obs = rt.register_readiness_observer(Arc::clone(&spy) as Arc<dyn WorkerReadinessObserver>);

    let tokio_rt = tokio::runtime::Builder::new_current_thread()
        .enable_time()
        .build()
        .expect("current-thread runtime");

    rt.set_status(WorkerStatus::NotReady);
    {
        let _entered = tokio_rt.enter();
        let _publish = rt.publish_lock();
        rt.mark_published_stale();
        assert!(rt.arm_publish_retry(
            worker.url(),
            worker.circuit_breaker.load_full(),
            worker.breaker_id()
        ));
        let mut calls = 0usize;
        let _ = rt.retry_pending_publish_locked_with(|| {
            calls += 1;
            if calls <= 32 {
                let _brief_writer = rt.begin_routing_write();
            }
        });
        assert!(rt.deferred_publish_scheduled());
        assert_ne!(rt.published_state() & STALE_BIT, 0);
    }
    assert_eq!(spy.0.load(Ordering::SeqCst), 1);

    // Drop the runtime before the spawned repair task is ever polled, with no active writer.
    drop(tokio_rt);

    assert!(
        !rt.deferred_publish_scheduled(),
        "dropping an unpolled deferred repair task must clear deferred_publish_scheduled"
    );
    assert_eq!(
        rt.published_state() & STALE_BIT,
        0,
        "cancelling deferred repair with no active writer must repair the stranded publication"
    );
    assert!(!worker.published_available());
    assert!(!worker.routing_state().healthy);
    assert!(
        spy.0.load(Ordering::SeqCst) >= 2,
        "observer must be notified after post-cancellation repair"
    );
}

#[test]
fn failed_deferred_publish_thread_spawn_repairs_post_unlock_without_writer() {
    use std::sync::atomic::AtomicUsize;

    use crate::runtime::{WorkerReadinessObserver, FAIL_DEFERRED_PUBLISH_THREAD_SPAWN};

    #[derive(Debug)]
    struct Spy(AtomicUsize);
    impl WorkerReadinessObserver for Spy {
        fn on_readiness_changed(&self) {
            self.0.fetch_add(1, Ordering::SeqCst);
        }
    }

    struct FailSpawnReset;
    impl Drop for FailSpawnReset {
        fn drop(&mut self) {
            FAIL_DEFERRED_PUBLISH_THREAD_SPAWN.set(false);
        }
    }

    let worker = Arc::new(
        BasicWorkerBuilder::new("http://worker-spawn-fail:8000")
            .health_config(no_health_check())
            .build(),
    );
    worker.set_status(WorkerStatus::Ready);
    let rt = worker.runtime.load_full();
    let spy = Arc::new(Spy(AtomicUsize::new(0)));
    let _obs = rt.register_readiness_observer(Arc::clone(&spy) as Arc<dyn WorkerReadinessObserver>);

    let worker_bg = Arc::clone(&worker);
    let rt_bg = Arc::clone(&rt);
    let spy_bg = Arc::clone(&spy);
    thread::spawn(move || {
        let _reset = FailSpawnReset;
        FAIL_DEFERRED_PUBLISH_THREAD_SPAWN.set(true);
        rt_bg.set_status(WorkerStatus::NotReady);
        {
            let _publish = rt_bg.publish_lock();
            rt_bg.mark_published_stale();
            assert!(rt_bg.arm_publish_retry(
                worker_bg.url(),
                worker_bg.circuit_breaker.load_full(),
                worker_bg.breaker_id()
            ));
            let mut calls = 0usize;
            let _ = rt_bg.retry_pending_publish_locked_with(|| {
                calls += 1;
                if calls <= 32 {
                    let _brief_writer = rt_bg.begin_routing_write();
                }
            });
            assert!(
                !rt_bg.deferred_publish_scheduled(),
                "failed thread spawn must leave deferred_publish_scheduled false"
            );
            assert_ne!(
                rt_bg.published_state() & STALE_BIT,
                0,
                "state stays stale until publish_lock unlocks"
            );
        }
        assert_eq!(
            rt_bg.published_state() & STALE_BIT,
            0,
            "failed thread spawn with no active writer must repair post-unlock"
        );
        assert!(
            spy_bg.0.load(Ordering::SeqCst) >= 2,
            "post-unlock repair after spawn failure must notify readiness observers"
        );

        // Even when churn persists across unlock while spawn still fails, post-unlock repair
        // must stay bounded and return cleanly instead of recursing infinitely.
        use std::cell::Cell;

        use crate::runtime::PUBLISH_SNAPSHOT_HOOK;
        std::thread_local! {
            static POST_UNLOCK_CHURN: Cell<usize> = const { Cell::new(0) };
        }
        fn always_churn(rt: &WorkerRuntime) {
            let left = POST_UNLOCK_CHURN.with(|b| {
                let cur = b.get();
                if cur > 0 {
                    b.set(cur - 1);
                }
                cur
            });
            if left > 0 {
                let _g = rt.begin_routing_write();
            }
        }
        struct HookGuard;
        impl Drop for HookGuard {
            fn drop(&mut self) {
                PUBLISH_SNAPSHOT_HOOK.set(None);
                POST_UNLOCK_CHURN.with(|b| b.set(0));
            }
        }
        let _hook = HookGuard;
        POST_UNLOCK_CHURN.with(|b| b.set(64));
        PUBLISH_SNAPSHOT_HOOK.set(Some(always_churn));
        rt_bg.set_status(WorkerStatus::Ready);
        {
            let _publish = rt_bg.publish_lock();
            rt_bg.mark_published_stale();
            assert!(rt_bg.arm_publish_retry(
                worker_bg.url(),
                worker_bg.circuit_breaker.load_full(),
                worker_bg.breaker_id()
            ));
            let _ = rt_bg.retry_pending_publish_locked();
        }
        let remaining = POST_UNLOCK_CHURN.with(Cell::get);
        assert!(
            remaining > 0,
            "bounded post-unlock repair must not drain churn via unbounded recursion"
        );
        POST_UNLOCK_CHURN.with(|b| b.set(0));
        PUBLISH_SNAPSHOT_HOOK.set(None);
        // Next routing write's drop still flushes the armed retry bit cleanly.
        {
            let _writer = rt_bg.begin_routing_write();
        }
        assert_eq!(rt_bg.published_state() & STALE_BIT, 0);
        assert!(worker_bg.published_available());
    })
    .join()
    .expect("spawn-failure test thread succeeded");

    assert!(worker.published_available());
    assert!(worker.routing_state().healthy);
}

#[test]
fn retained_basic_worker_clone_cannot_reclaim_publish_ownership_after_different_breaker_swap() {
    use crate::{
        registry::{RoutingPool, RoutingSnapshot, WorkerRegistry},
        runtime::PoolRoutingSummary,
    };

    // Case 1: registry swap with different breaker configs while a BasicWorker clone is retained.
    let registry = WorkerRegistry::<RoutingSnapshot>::new();
    let old_bw = BasicWorkerBuilder::new("grpc://127.0.0.1:9759")
        .model(ModelCard::new("m"))
        .connection_mode(ConnectionMode::Grpc)
        .runtime_type(RuntimeType::Sglang)
        .health_config(no_health_check())
        .circuit_breaker_config(CircuitBreakerConfig {
            failure_threshold: 1,
            ..CircuitBreakerConfig::default()
        })
        .build();
    old_bw.set_status(WorkerStatus::Ready);
    let retained_clone = old_bw.clone();
    let old: Arc<dyn Worker> = Arc::new(old_bw);
    let id = registry.register(Arc::clone(&old)).expect("registers");

    let next: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("grpc://127.0.0.1:9759")
            .model(ModelCard::new("m"))
            .connection_mode(ConnectionMode::Grpc)
            .runtime_type(RuntimeType::Sglang)
            .health_config(no_health_check())
            .circuit_breaker_config(CircuitBreakerConfig {
                failure_threshold: 10,
                ..CircuitBreakerConfig::default()
            })
            .build(),
    );
    assert!(registry.replace(&id, Arc::clone(&next)));

    let rt = next.runtime_state().expect("shared runtime");
    let successor_owner = rt.published_breaker();
    assert_ne!(successor_owner, retained_clone.breaker_id());
    let gen_summary = registry
        .generation("m")
        .pool_summary(RoutingPool::GrpcPipelineRegular)
        .expect("successor generation summary")
        .clone();
    let direct_summary =
        PoolRoutingSummary::from_workers(&[Arc::clone(&next)]).expect("successor summary");
    assert!(gen_summary.all_available());
    assert!(direct_summary.all_available());

    assert!(retained_clone.routing_state().can_execute);
    assert!(retained_clone.is_available());
    assert!(!retained_clone.published_available());
    assert_eq!(
        rt.published_breaker(),
        successor_owner,
        "retained clone reading routing_state/is_available must not reclaim publication ownership"
    );
    assert!(
        gen_summary.try_snapshot().is_some() && gen_summary.all_available(),
        "retained clone reads must not invalidate successor's generation PoolRoutingSummary"
    );
    assert!(direct_summary.try_snapshot().is_some() && direct_summary.all_available());
    assert!(
        PoolRoutingSummary::from_workers(&[Arc::new(retained_clone.clone()) as Arc<dyn Worker>])
            .is_none(),
        "stale-generation retained clone must not attach a PoolRoutingSummary"
    );

    // Mutating the retained clone's old breaker or calling republish_state must not steal ownership.
    retained_clone.record_circuit_breaker_outcome(false);
    retained_clone.republish_state();
    assert!(!retained_clone.routing_state().can_execute);
    assert!(!retained_clone.is_available());
    assert_eq!(
        rt.published_breaker(),
        successor_owner,
        "retained clone writes must not overwrite successor's published breaker owner"
    );
    assert!(
        gen_summary.try_snapshot().is_some(),
        "retained clone writes must not permanently invalidate successor's PoolRoutingSummary"
    );
    assert!(next.routing_state().can_execute);
    assert_eq!(rt.published_state(), AVAILABLE_CODE);
    assert_eq!(rt.published_breaker(), successor_owner);
    assert!(gen_summary.all_available());
    assert!(direct_summary.all_available());

    // Case 2: direct inherit_shared_state_from with an open successor breaker and closed clone.
    let old2 = BasicWorkerBuilder::new("http://worker-retained-clone-direct:8000")
        .health_config(no_health_check())
        .circuit_breaker_config(CircuitBreakerConfig {
            failure_threshold: 1,
            ..CircuitBreakerConfig::default()
        })
        .build();
    old2.set_status(WorkerStatus::Ready);
    let clone2 = old2.clone();
    let next2: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("http://worker-retained-clone-direct:8000")
            .health_config(no_health_check())
            .circuit_breaker_config(CircuitBreakerConfig {
                failure_threshold: 2,
                ..CircuitBreakerConfig::default()
            })
            .build(),
    );
    next2.record_circuit_breaker_outcome(false);
    next2.record_circuit_breaker_outcome(false);
    assert!(next2.inherit_shared_state_from(&old2));
    old2.abort_background_tasks();

    let rt2 = next2.runtime_state().expect("rt2");
    let owner2 = rt2.published_breaker();
    assert_eq!(rt2.published_state(), CIRCUIT_OPEN_CODE);
    let summary2 =
        PoolRoutingSummary::from_workers(&[Arc::clone(&next2)]).expect("successor2 summary");
    assert!(summary2.try_snapshot().is_some() && !summary2.all_available());

    assert!(clone2.routing_state().can_execute);
    assert!(clone2.is_available());
    assert_eq!(rt2.published_state(), CIRCUIT_OPEN_CODE);
    assert_eq!(rt2.published_breaker(), owner2);
    assert!(summary2.try_snapshot().is_some() && !summary2.all_available());
}

#[test]
fn delayed_direct_handoff_cannot_revoke_registered_replacement_publish_ownership() {
    use std::sync::atomic::AtomicUsize;

    use crate::{
        registry::{RoutingPool, RoutingSnapshot, WorkerRegistry},
        runtime::{PoolRoutingSummary, WorkerReadinessObserver, STALE_BIT},
    };

    #[derive(Debug)]
    struct Spy(AtomicUsize);
    impl WorkerReadinessObserver for Spy {
        fn on_readiness_changed(&self) {
            self.0.fetch_add(1, Ordering::SeqCst);
        }
    }

    // Case 1: registry replaces A with B while a delayed C.inherit_shared_state_from(A) lands
    // afterward; dropping C must not revoke B's publication ownership or clear B's pending retry.
    let registry = WorkerRegistry::<RoutingSnapshot>::new();
    let old: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("grpc://127.0.0.1:9760")
            .model(ModelCard::new("m"))
            .connection_mode(ConnectionMode::Grpc)
            .runtime_type(RuntimeType::Sglang)
            .health_config(no_health_check())
            .circuit_breaker_config(CircuitBreakerConfig {
                failure_threshold: 1,
                ..CircuitBreakerConfig::default()
            })
            .build(),
    );
    old.set_status(WorkerStatus::Ready);
    let id = registry.register(Arc::clone(&old)).expect("registers");

    let replacement: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("grpc://127.0.0.1:9760")
            .model(ModelCard::new("m"))
            .connection_mode(ConnectionMode::Grpc)
            .runtime_type(RuntimeType::Sglang)
            .health_config(no_health_check())
            .circuit_breaker_config(CircuitBreakerConfig {
                failure_threshold: 10,
                ..CircuitBreakerConfig::default()
            })
            .build(),
    );
    assert!(registry.replace(&id, Arc::clone(&replacement)));

    let rt = replacement.runtime_state().expect("shared runtime");
    let spy = Arc::new(Spy(AtomicUsize::new(0)));
    let _obs = rt.register_readiness_observer(Arc::clone(&spy) as Arc<dyn WorkerReadinessObserver>);
    let b_owner = rt.published_breaker();
    let gen_summary = registry
        .generation("m")
        .pool_summary(RoutingPool::GrpcPipelineRegular)
        .expect("B generation summary")
        .clone();
    assert!(gen_summary.all_available());

    // Arm a pending publish retry for B behind an active routing writer, then run delayed C.
    let writer = rt.begin_routing_write();
    replacement.set_status(WorkerStatus::NotReady);
    assert_ne!(rt.published_state() & STALE_BIT, 0);

    let delayed_c = BasicWorkerBuilder::new("grpc://127.0.0.1:9760")
        .model(ModelCard::new("m"))
        .connection_mode(ConnectionMode::Grpc)
        .runtime_type(RuntimeType::Sglang)
        .health_config(no_health_check())
        .circuit_breaker_config(CircuitBreakerConfig {
            failure_threshold: 3,
            ..CircuitBreakerConfig::default()
        })
        .build();
    assert!(delayed_c.inherit_shared_state_from(old.as_ref()));
    drop(delayed_c);
    drop(writer);

    assert_eq!(
        rt.published_breaker(),
        b_owner,
        "delayed handoff from superseded A must not overwrite B's published breaker owner"
    );
    assert_eq!(
        rt.published_state() & STALE_BIT,
        0,
        "delayed handoff must not clear B's pending publish retry or revoke B's generation"
    );
    assert!(
        gen_summary.try_snapshot().is_some(),
        "delayed handoff must not invalidate B's generation PoolRoutingSummary"
    );

    let calls_before_recover = spy.0.load(Ordering::SeqCst);
    replacement.set_status(WorkerStatus::Ready);
    assert_eq!(
        rt.published_state(),
        AVAILABLE_CODE,
        "B must remain active publisher and publish AVAILABLE_CODE on recovery"
    );
    assert!(
        spy.0.load(Ordering::SeqCst) > calls_before_recover,
        "B recovery must still notify readiness observers"
    );
    assert!(
        PoolRoutingSummary::from_workers(&[Arc::clone(&replacement)]).is_some(),
        "B must still build a standing PoolRoutingSummary"
    );

    // Case 2: direct handoff B.inherit_shared_state_from(A) before A is superseded still revokes
    // A's generation, so a second delayed C.inherit_shared_state_from(A) must not steal from B.
    let direct_a = BasicWorkerBuilder::new("http://worker-delayed-direct:8000")
        .health_config(no_health_check())
        .build();
    direct_a.set_status(WorkerStatus::Ready);
    let direct_b: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("http://worker-delayed-direct:8000")
            .health_config(no_health_check())
            .circuit_breaker_config(CircuitBreakerConfig {
                failure_threshold: 7,
                ..CircuitBreakerConfig::default()
            })
            .build(),
    );
    assert!(direct_b.inherit_shared_state_from(&direct_a));
    let rt2 = direct_b.runtime_state().expect("rt2");
    let b2_owner = rt2.published_breaker();

    let direct_c = BasicWorkerBuilder::new("http://worker-delayed-direct:8000")
        .health_config(no_health_check())
        .circuit_breaker_config(CircuitBreakerConfig {
            failure_threshold: 9,
            ..CircuitBreakerConfig::default()
        })
        .build();
    assert!(direct_c.inherit_shared_state_from(&direct_a));
    drop(direct_c);

    assert_eq!(
        rt2.published_breaker(),
        b2_owner,
        "second direct handoff from stale-generation A must not steal ownership from B"
    );
    assert!(PoolRoutingSummary::from_workers(&[Arc::clone(&direct_b)]).is_some());
}

#[test]
fn concurrent_handoffs_cannot_publish_closed_breaker_under_open_breaker_id() {
    use std::{thread, time::Duration};

    use crate::{
        registry::{RoutingSnapshot, WorkerRegistry},
        runtime::CIRCUIT_OPEN_CODE,
    };

    let cfg_x = CircuitBreakerConfig {
        failure_threshold: 1,
        success_threshold: 1,
        timeout_duration: Duration::from_secs(3600),
        window_duration: Duration::from_secs(3600),
    };
    let cfg_y = CircuitBreakerConfig {
        failure_threshold: 5,
        ..cfg_x.clone()
    };

    let mut observed_r_then_d = false;
    for attempt in 0..32 {
        let url = format!("http://127.0.0.1:{}", 19800 + attempt);
        let registry = WorkerRegistry::<RoutingSnapshot>::new();
        let build = |cfg: &CircuitBreakerConfig| {
            Arc::new(
                BasicWorkerBuilder::new(&url)
                    .model(ModelCard::new("m"))
                    .health_config(no_health_check())
                    .circuit_breaker_config(cfg.clone())
                    .build(),
            )
        };

        let a = build(&cfg_x);
        a.set_status(WorkerStatus::Ready);
        let id = registry.register(a.clone() as Arc<dyn Worker>).expect("a");
        let r = Arc::new((*a).clone());

        let b = build(&cfg_y);
        assert!(registry.replace(&id, b as Arc<dyn Worker>));
        let c = build(&cfg_x);
        assert!(registry.replace(&id, c.clone() as Arc<dyn Worker>));

        c.record_circuit_breaker_outcome(false);
        let rt = c.runtime_state().expect("shared runtime");
        assert_eq!(rt.published_state(), CIRCUIT_OPEN_CODE);
        assert!(!c.is_available());

        let d = build(&cfg_x);
        let publish = rt.publish_lock();
        let rev0 = rt.revision();

        let r_for_t1 = Arc::clone(&r);
        let c_for_t1 = Arc::clone(&c);
        let r_for_t2 = Arc::clone(&r);
        let d_for_t2 = Arc::clone(&d);

        thread::scope(|scope| {
            let t1 = scope.spawn(move || {
                assert!(r_for_t1.inherit_shared_state_from(c_for_t1.as_ref()));
            });
            while rt.revision() < rev0 + 1 {
                thread::yield_now();
            }
            thread::sleep(Duration::from_millis(10));

            let t2 = scope.spawn(move || {
                assert!(d_for_t2.inherit_shared_state_from(r_for_t2.as_ref()));
            });
            while rt.revision() < rev0 + 2 {
                thread::yield_now();
            }
            thread::sleep(Duration::from_millis(10));

            drop(publish);
            t1.join().expect("R handoff");
            t2.join().expect("D handoff");
        });

        assert_eq!(
            rt.published_state(),
            CIRCUIT_OPEN_CODE,
            "concurrent handoffs must not publish AVAILABLE_CODE under C's open breaker ID"
        );
        assert!(
            !c.is_available(),
            "open-breaker worker C must not trust AVAILABLE_CODE after concurrent handoffs"
        );
        assert!(!c.routing_state().can_execute);

        if d.is_active_publisher(&rt) {
            observed_r_then_d = true;
            break;
        }
    }
    assert!(
        observed_r_then_d,
        "expected R-then-D publish_lock handoff ordering"
    );
}

#[test]
fn handoff_retries_when_source_switches_runtime_before_publish_lock() {
    use std::sync::mpsc;

    let cfg = CircuitBreakerConfig {
        failure_threshold: 1,
        ..CircuitBreakerConfig::default()
    };
    let build = |url: &str| {
        let w = Arc::new(
            BasicWorkerBuilder::new(url)
                .health_config(no_health_check())
                .circuit_breaker_config(cfg.clone())
                .build(),
        );
        w.set_status(WorkerStatus::Ready);
        w
    };

    let c = build("http://handoff-retry-c:8000");
    let r = build("http://handoff-retry-r:8000");
    let d = build("http://handoff-retry-d:8000");
    let rt_c = c.runtime_state().expect("C runtime");
    let rt_r_old = r.runtime_state().expect("R old runtime");

    let (reached_tx, reached_rx) = mpsc::channel();
    let (resume_tx, resume_rx) = mpsc::channel();

    thread::scope(|scope| {
        let d_ref = Arc::clone(&d);
        let r_ref = Arc::clone(&r);
        let handoff = scope.spawn(move || {
            HANDOFF_BEFORE_PUBLISH_LOCK_HOOK.with(|slot| {
                *slot.borrow_mut() = Some(Box::new(move || {
                    reached_tx.send(()).expect("notify reached");
                    resume_rx
                        .recv_timeout(Duration::from_secs(5))
                        .expect("resume handoff");
                }));
            });
            assert!(d_ref.inherit_shared_state_from(r_ref.as_ref()));
        });

        reached_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("D reaches R's old publish lock");

        assert!(r.inherit_shared_state_from(c.as_ref()));
        assert!(Arc::ptr_eq(&r.runtime.load(), &rt_c));
        assert!(r.published_available());

        resume_tx.send(()).expect("release D");
        handoff.join().expect("D handoff finished");
    });

    assert!(
        Arc::ptr_eq(&d.runtime.load(), &rt_c),
        "D must retry onto R's new runtime instead of pairing C's breaker with R's old runtime"
    );
    assert!(!Arc::ptr_eq(&d.runtime.load(), &rt_r_old));

    d.record_circuit_breaker_outcome(false);
    assert_eq!(r.circuit_breaker_state(), CircuitState::Open);
    assert!(
        !r.published_available(),
        "opening C's shared breaker via D must invalidate R's published fast path"
    );
    assert!(
        !r.routing_state().can_execute,
        "R must observe its shared breaker as open after D trips it"
    );
}

#[test]
fn retried_direct_handoff_from_superseded_source_does_not_overwrite_live_successor_liveness_guard()
{
    use std::sync::mpsc;

    use crate::{
        connection::engine::HealthAnswer,
        health::liveness,
        test_support::{ScriptedAnswers, WorkerRegistry},
    };

    let url = "grpc://handoff-liveness-guard:50051";
    let build = |key: &str| {
        let w = Arc::new(
            BasicWorkerBuilder::new(url)
                .connection_mode(ConnectionMode::Grpc)
                .health_config(no_health_check())
                .api_key(key)
                .engine_connection(ScriptedAnswers::answering_health(Ok(HealthAnswer {
                    healthy: true,
                    message: String::new(),
                })))
                .build(),
        );
        w.set_status(WorkerStatus::Ready);
        w
    };

    let registry = WorkerRegistry::new();
    let a = build("k1");
    let id = registry
        .register(Arc::clone(&a) as Arc<dyn Worker>)
        .expect("register A");
    let r = build("k1");
    let d = build("k1");
    let b = build("k2");

    let (reached_tx, reached_rx) = mpsc::channel();
    let (resume_tx, resume_rx) = mpsc::channel();

    thread::scope(|scope| {
        let d_ref = Arc::clone(&d);
        let r_ref = Arc::clone(&r);
        let handoff = scope.spawn(move || {
            HANDOFF_BEFORE_PUBLISH_LOCK_HOOK.with(|slot| {
                *slot.borrow_mut() = Some(Box::new(move || {
                    reached_tx.send(()).expect("notify reached");
                    resume_rx
                        .recv_timeout(Duration::from_secs(5))
                        .expect("resume handoff");
                }));
            });
            assert!(d_ref.inherit_shared_state_from(r_ref.as_ref()));
        });

        reached_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("D pauses on R's old runtime");

        assert!(registry.replace(&id, Arc::clone(&r) as Arc<dyn Worker>));
        assert!(registry.replace(&id, Arc::clone(&b) as Arc<dyn Worker>));

        resume_tx.send(()).expect("release D");
        handoff.join().expect("D handoff finished");
    });

    let b_dyn: Arc<dyn Worker> = Arc::clone(&b) as Arc<dyn Worker>;
    liveness::on_transport_failure(&b_dyn, "test");
    assert_eq!(b.stall_reason(), Some(StallReason::Unreachable));

    liveness::on_contact(&b_dyn);
    assert_eq!(
        b.stall_reason(),
        None,
        "retried direct handoff from superseded R must not overwrite live successor B's liveness guard"
    );
}
