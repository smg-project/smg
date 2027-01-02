mod engine_connection;
mod no_client;
mod one_moment;
mod published_routing;
mod readiness_observer;
mod running_window_label;
mod transport_cooldown;

use std::{thread, time::Duration};

use metrics_exporter_prometheus::PrometheusBuilder;

use super::*;
use crate::{
    health::{
        circuit_breaker::{CircuitBreakerConfig, CircuitState},
        overload::OverloadThresholds,
    },
    identity::metadata::DecodingLabels,
    labels::MediaRefSchemes,
    runtime::CIRCUIT_OPEN_CODE,
    test_support::{no_health_check, BasicWorkerBuilder, RefusedAddress},
    worker::{HealthCheckConfig, WorkerSpec},
};

std::thread_local! {
    pub(crate) static LIVENESS_GUARD_HOOK: std::cell::RefCell<Option<Box<dyn FnOnce()>>> =
        const { std::cell::RefCell::new(None) };
}

pub(super) fn fire_liveness_guard_hook() {
    if let Some(hook) = LIVENESS_GUARD_HOOK.with(|slot| slot.borrow_mut().take()) {
        hook();
    }
}

pub(crate) fn transport_hook_of(worker: &dyn Worker) -> TransportStateHook {
    let basic = worker.as_any().downcast_ref::<BasicWorker>();
    basic.expect("a basic worker").primary_transport_hook()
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
fn test_native_grpc_realtime_is_distinct_from_http_relay() {
    use crate::{
        realtime::{
            NativeRealtimeCapabilities, RealtimeAudioEncoding, RealtimeAudioFormat,
            RealtimeOperation, RealtimeSessionLimits, RealtimeTransportKind, RealtimeTurnDetection,
            REALTIME_NATIVE_CAPABILITIES_LABEL, REALTIME_PROTOCOL_VERSION,
        },
        test_support::BasicWorkerBuilder,
    };

    let pcm16k = RealtimeAudioFormat {
        encoding: RealtimeAudioEncoding::PcmS16le,
        sample_rate_hz: 16_000,
        channels: 1,
    };
    let caps = NativeRealtimeCapabilities {
        protocol_version: REALTIME_PROTOCOL_VERSION,
        min_protocol_version: 1,
        max_protocol_version: 1,
        engine: "vllm".to_string(),
        model_id: "Qwen/Qwen3-ASR-1.7B".to_string(),
        model_revision: String::new(),
        operations: vec![RealtimeOperation::Transcription],
        supported_input_formats: vec![pcm16k],
        native_input_format: pcm16k,
        supported_turn_detection: vec![RealtimeTurnDetection::Manual],
        max_sessions: 2,
        data_parallel_size: 1,
        available_dp_ranks: vec![0],
        limits: RealtimeSessionLimits::default(),
        emits_provisional_partials: false,
        supports_language_hint: false,
        supports_prompt_hint: false,
        emits_pre_commit_partials: true,
        segment_duration_ms: Some(5_000),
    };
    let encoded = caps.encode_label().unwrap();

    // HTTP worker with legacy `realtime=true` is a relay, never native gRPC.
    let http_relay = BasicWorkerBuilder::new("http://w:9000")
        .labels(HashMap::from([(
            "realtime".to_string(),
            "true".to_string(),
        )]))
        .build();
    assert!(http_relay.is_realtime_capable());
    assert!(!http_relay.is_native_realtime_capable());
    assert_eq!(
        http_relay.realtime_transport_kind(),
        Some(RealtimeTransportKind::HttpRelay)
    );

    // HTTP worker stamped with native label is still ignored for native gRPC.
    let http_spoof = BasicWorkerBuilder::new("http://w:9001")
        .labels(HashMap::from([(
            REALTIME_NATIVE_CAPABILITIES_LABEL.to_string(),
            encoded.clone(),
        )]))
        .build();
    assert!(!http_spoof.is_native_realtime_capable());
    assert_eq!(http_spoof.realtime_transport_kind(), None);

    // gRPC worker with legacy `realtime=true` alone is neither relay nor native.
    let grpc_legacy = BasicWorkerBuilder::new("grpc://w:50051")
        .connection_mode(ConnectionMode::Grpc)
        .labels(HashMap::from([(
            "realtime".to_string(),
            "true".to_string(),
        )]))
        .build();
    assert!(!grpc_legacy.is_native_realtime_capable());
    assert_eq!(grpc_legacy.realtime_transport_kind(), None);

    // gRPC worker with validated native capabilities is NativeGrpc.
    let grpc_native = BasicWorkerBuilder::new("grpc://w:50052")
        .connection_mode(ConnectionMode::Grpc)
        .labels(HashMap::from([(
            REALTIME_NATIVE_CAPABILITIES_LABEL.to_string(),
            encoded,
        )]))
        .build();
    assert!(grpc_native.is_native_realtime_capable());
    let first_ptr = grpc_native
        .native_realtime_capabilities()
        .expect("cached capabilities");
    let second_ptr = grpc_native
        .native_realtime_capabilities()
        .expect("cached capabilities");
    assert!(std::ptr::eq(first_ptr, second_ptr));
    assert_eq!(
        grpc_native.realtime_transport_kind(),
        Some(RealtimeTransportKind::NativeGrpc)
    );

    // Invalid label on gRPC worker yields None.
    let grpc_bad = BasicWorkerBuilder::new("grpc://w:50053")
        .connection_mode(ConnectionMode::Grpc)
        .labels(HashMap::from([(
            REALTIME_NATIVE_CAPABILITIES_LABEL.to_string(),
            "{not-json".to_string(),
        )]))
        .build();
    assert!(grpc_bad.native_realtime_capabilities().is_none());
    assert!(!grpc_bad.is_native_realtime_capable());

    // v2-only worker is not eligible for a v1 gateway.
    let mut v2 = caps.clone();
    v2.protocol_version = 2;
    v2.min_protocol_version = 2;
    v2.max_protocol_version = 2;
    let grpc_v2 = BasicWorkerBuilder::new("grpc://w:50054")
        .connection_mode(ConnectionMode::Grpc)
        .labels(HashMap::from([(
            REALTIME_NATIVE_CAPABILITIES_LABEL.to_string(),
            v2.encode_label().unwrap(),
        )]))
        .build();
    assert!(grpc_v2.native_realtime_capabilities().is_some());
    assert!(!grpc_v2.is_native_realtime_capable());

    // Pinned DP rank must appear in available_dp_ranks (empty implies [0]).
    let mut rank0_only = caps.clone();
    rank0_only.data_parallel_size = 2;
    rank0_only.available_dp_ranks = vec![0];
    let mut empty_ranks = caps;
    empty_ranks.data_parallel_size = 2;
    empty_ranks.available_dp_ranks.clear();
    let mut both_ranks = empty_ranks.clone();
    both_ranks.available_dp_ranks = vec![0, 1];

    let rank1_excluded = BasicWorkerBuilder::new("grpc://w:50055")
        .connection_mode(ConnectionMode::Grpc)
        .dp_config(1, 2)
        .labels(HashMap::from([(
            REALTIME_NATIVE_CAPABILITIES_LABEL.to_string(),
            rank0_only.encode_label().unwrap(),
        )]))
        .build();
    assert!(!rank1_excluded.is_native_realtime_capable());

    let rank1_empty = BasicWorkerBuilder::new("grpc://w:50056")
        .connection_mode(ConnectionMode::Grpc)
        .dp_config(1, 2)
        .labels(HashMap::from([(
            REALTIME_NATIVE_CAPABILITIES_LABEL.to_string(),
            empty_ranks.encode_label().unwrap(),
        )]))
        .build();
    assert!(!rank1_empty.is_native_realtime_capable());

    let rank0_empty = BasicWorkerBuilder::new("grpc://w:50057")
        .connection_mode(ConnectionMode::Grpc)
        .dp_config(0, 2)
        .labels(HashMap::from([(
            REALTIME_NATIVE_CAPABILITIES_LABEL.to_string(),
            empty_ranks.encode_label().unwrap(),
        )]))
        .build();
    assert!(rank0_empty.is_native_realtime_capable());

    let rank1_included = BasicWorkerBuilder::new("grpc://w:50058")
        .connection_mode(ConnectionMode::Grpc)
        .dp_config(1, 2)
        .labels(HashMap::from([(
            REALTIME_NATIVE_CAPABILITIES_LABEL.to_string(),
            both_ranks.encode_label().unwrap(),
        )]))
        .build();
    assert!(rank1_included.is_native_realtime_capable());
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
    use crate::identity::metadata::SpecCardIndex;

    let spec = Arc::new(WorkerSpec::new("http://test:8080"));
    let metadata = WorkerMetadata {
        pd_pairing: PdPairing::derive(&spec),
        spec_card_index: SpecCardIndex::for_spec(&spec),
        spec,
        redacted_url: "http://test:8080".to_string(),
        decoding: DecodingLabels::default(),
        running_window: None,
        peer_prefix: None,
        nixl_push: Ok(None),
        kv_report_error: None,
        provider_managed_kv: false,
        media_ref_schemes: MediaRefSchemes::default(),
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
    use crate::identity::metadata::SpecCardIndex;

    let model1 = ModelCard::new("meta-llama/Llama-3.1-8B")
        .with_alias("llama-3.1-8b")
        .with_alias("llama3.1");
    let model2 = ModelCard::new("gpt-4o");

    let mut spec = WorkerSpec::new("http://test:8080");
    spec.models = WorkerModels::from(vec![model1, model2]);
    let spec = Arc::new(spec);
    let metadata = WorkerMetadata {
        pd_pairing: PdPairing::derive(&spec),
        spec_card_index: SpecCardIndex::for_spec(&spec),
        spec,
        redacted_url: "http://test:8080".to_string(),
        decoding: DecodingLabels::default(),
        running_window: None,
        peer_prefix: None,
        nixl_push: Ok(None),
        kv_report_error: None,
        provider_managed_kv: false,
        media_ref_schemes: MediaRefSchemes::default(),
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
fn a_grpc_replacement_adopts_only_under_the_same_policy_guard() {
    use std::collections::{HashMap, HashSet};

    use crate::{
        connection::{
            backend_tls::{PoolBackendTlsRegistry, PoolTlsPolicyGuard},
            client_factory::http_client_builder,
            http_client::build_client,
        },
        inference_pool::InferencePoolKey,
    };

    let reg_a = Arc::new(PoolBackendTlsRegistry::new());
    let reg_b = Arc::new(PoolBackendTlsRegistry::new());
    let pool_a = InferencePoolKey::new("ml", "pool-a").expect("pool a");
    let pool_b = InferencePoolKey::new("ml", "pool-b").expect("pool b");
    reg_a.replace_snapshot(
        HashMap::new(),
        HashSet::from([pool_a.clone(), pool_b.clone()]),
    );
    let client = Arc::new(
        build_client(http_client_builder, false, "gRPC test client").expect("ready client"),
    );

    // Metadata-only PATCH via `carrying` on a plaintext InferencePool gRPC worker keeps both the
    // initialized client and the backend-client channel cell.
    let old_basic = BasicWorkerBuilder::new("grpc://engine:30000")
        .connection_mode(ConnectionMode::Grpc)
        .api_key("same-key")
        .http_client(Arc::clone(&client))
        .http_client_policy_guard(PoolTlsPolicyGuard::plaintext(
            Arc::clone(&reg_a),
            pool_a.clone(),
        ))
        .build();
    assert!(old_basic
        .http_client_policy_guard()
        .expect("guard")
        .is_current());
    let old: Arc<dyn Worker> = Arc::new(old_basic);
    let patched = BasicWorkerBuilder::carrying(&old)
        .label("refresh", "1")
        .build();
    assert!(patched
        .http_client_policy_guard()
        .expect("carried guard")
        .is_current());
    assert!(patched.inherit_shared_state_from(old.as_ref()));
    assert!(
        Arc::ptr_eq(&old.http_client(), &patched.http_client()),
        "carrying keeps the initialized client"
    );
    let old_basic = old.as_any().downcast_ref::<BasicWorker>().expect("basic");
    assert!(
        Arc::ptr_eq(
            &old_basic.engine_connection.load_full(),
            &patched.engine_connection.load_full()
        ),
        "carrying PATCH with matching plaintext guard adopts gRPC channel slot"
    );

    let with_guard = |guard: PoolTlsPolicyGuard| {
        BasicWorkerBuilder::new("grpc://engine:30000")
            .connection_mode(ConnectionMode::Grpc)
            .api_key("same-key")
            .http_client_policy_guard(guard)
            .build()
    };
    for (name, next, should_adopt) in [
        (
            "same registry and pool",
            with_guard(PoolTlsPolicyGuard::plaintext(
                Arc::clone(&reg_a),
                pool_a.clone(),
            )),
            true,
        ),
        (
            "different pool",
            with_guard(PoolTlsPolicyGuard::plaintext(
                Arc::clone(&reg_a),
                pool_b.clone(),
            )),
            false,
        ),
        (
            "different digest",
            with_guard(PoolTlsPolicyGuard::new(
                Arc::clone(&reg_a),
                pool_a.clone(),
                [9u8; 32],
            )),
            false,
        ),
        (
            "different registry",
            with_guard(PoolTlsPolicyGuard::plaintext(
                Arc::clone(&reg_b),
                pool_a.clone(),
            )),
            false,
        ),
    ] {
        let base = with_guard(PoolTlsPolicyGuard::plaintext(
            Arc::clone(&reg_a),
            pool_a.clone(),
        ));
        assert!(next.inherit_shared_state_from(&base), "{name}");
        assert_eq!(
            Arc::ptr_eq(
                &base.engine_connection.load_full(),
                &next.engine_connection.load_full()
            ),
            should_adopt,
            "{name}"
        );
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
fn state_series_for(rendered: &str, url: &str) -> Vec<((String, String), f64)> {
    let prefix = format!("smg_worker_state{{worker=\"{url}\",");
    rendered
        .lines()
        .filter_map(|line| {
            let rest = line.strip_prefix(&prefix)?;
            let (labels, value) = rest.split_once("} ")?;
            let field = |name: &str| {
                let after = labels.split_once(&format!("{name}=\""))?.1;
                Some(after.split_once('"')?.0.to_owned())
            };
            Some(((field("state")?, field("reason")?), value.parse().ok()?))
        })
        .collect()
}

fn state_series(rendered: &str) -> Vec<((String, String), f64)> {
    state_series_for(rendered, "http://worker:8000")
}

fn state_for(rendered: &str, url: &str) -> String {
    let series = state_series_for(rendered, url);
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

fn current_state(rendered: &str) -> String {
    state_for(rendered, "http://worker:8000")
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
    assert_eq!(worker.canonical_model_id("b").as_deref(), Some("b"));
    assert_eq!(worker.canonical_model_id("shared").as_deref(), Some("a"));
    assert_eq!(worker.canonical_model_id("missing"), None);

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
    assert_eq!(cloned.canonical_model_id("b").as_deref(), Some("b"));
    assert_eq!(cloned.canonical_model_id("shared"), None);
    assert_eq!(
        cloned.known_card_provider("b"),
        Some(Some(ProviderType::Gemini))
    );

    worker.set_models(vec![]);
    assert!(cloned.models_override().is_wildcard());
    assert_eq!(cloned.context_length("b"), Some(4096));
    assert!(cloned.supports_model("shared"));
    assert_eq!(cloned.canonical_model_id("shared").as_deref(), Some("a"));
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
fn effective_provider_for_model_reads_active_overrides_aliases_and_falls_back_to_spec() {
    use crate::worker::ProviderType;

    let assert_effective = |w: &BasicWorker, id: &str, expected: Option<ProviderType>| {
        let actual = w.effective_provider_for_model(id);
        assert_eq!(actual, expected, "effective provider mismatch for {id}");
        assert_eq!(
            actual,
            w.known_card_provider(id)
                .flatten()
                .or_else(|| w.default_provider().cloned()),
            "effective_provider_for_model diverged from known_card_provider for {id}"
        );
    };

    let mut spec = WorkerSpec::new("http://proxy:8011");
    spec.provider = Some(ProviderType::Gemini);
    spec.models = WorkerModels::from(vec![
        ModelCard::new("spec-none"),
        ModelCard::new("spec-oai")
            .with_alias("spec-oai-alias")
            .with_provider(ProviderType::OpenAI),
    ]);
    let worker = BasicWorkerBuilder::from_spec(spec).build();
    let cloned = worker.clone();

    assert_effective(&worker, "spec-oai", Some(ProviderType::OpenAI));
    assert_effective(&worker, "spec-oai-alias", Some(ProviderType::OpenAI));
    assert_effective(&worker, "spec-none", Some(ProviderType::Gemini));
    assert_effective(&worker, "unseen", Some(ProviderType::Gemini));

    worker.set_models(vec![
        ModelCard::new("spec-none")
            .with_alias("spec-none-alias")
            .with_provider(ProviderType::Anthropic),
        ModelCard::new("spec-oai").with_provider(ProviderType::XAI),
        ModelCard::new("added")
            .with_alias("added-alias")
            .with_provider(ProviderType::OpenAI),
    ]);

    assert_effective(&cloned, "spec-none", Some(ProviderType::Anthropic));
    assert_effective(&cloned, "spec-none-alias", Some(ProviderType::Anthropic));
    assert_effective(&cloned, "spec-oai", Some(ProviderType::XAI));
    assert_effective(&cloned, "spec-oai-alias", Some(ProviderType::OpenAI));
    assert_effective(&cloned, "added", Some(ProviderType::OpenAI));
    assert_effective(&cloned, "added-alias", Some(ProviderType::OpenAI));
    assert_effective(&cloned, "unseen", Some(ProviderType::Gemini));
    assert_eq!(
        cloned.provider_for_model("spec-none"),
        Some(&ProviderType::Gemini)
    );

    worker.set_models(vec![ModelCard::new("spec-oai")]);
    assert_effective(&cloned, "spec-oai", Some(ProviderType::OpenAI));

    worker.set_models(vec![
        ModelCard::new("solo").with_provider(ProviderType::Anthropic)
    ]);
    assert_effective(&cloned, "solo", Some(ProviderType::Anthropic));
    assert_effective(&cloned, "unseen", Some(ProviderType::Gemini));

    worker.set_models(vec![]);
    assert_effective(&cloned, "spec-none", Some(ProviderType::Gemini));
    assert_effective(&cloned, "spec-none-alias", Some(ProviderType::Gemini));
    assert_effective(&cloned, "spec-oai", Some(ProviderType::OpenAI));
    assert_effective(&cloned, "added", Some(ProviderType::Gemini));

    let wildcard = BasicWorkerBuilder::new("http://proxy:8012").build();
    assert_effective(&wildcard, "discovered", None);

    wildcard.set_models(vec![
        ModelCard::new("discovered").with_provider(ProviderType::Anthropic)
    ]);
    assert_effective(&wildcard, "discovered", Some(ProviderType::Anthropic));
    assert_effective(&wildcard, "other", None);

    wildcard.set_models(vec![
        ModelCard::new("a")
            .with_alias("b")
            .with_alias("shared")
            .with_provider(ProviderType::OpenAI),
        ModelCard::new("b").with_provider(ProviderType::Anthropic),
    ]);
    assert_effective(&wildcard, "b", Some(ProviderType::Anthropic));
    assert_effective(&wildcard, "shared", Some(ProviderType::OpenAI));

    wildcard.set_models(vec![
        ModelCard::new("a")
            .with_alias("b")
            .with_provider(ProviderType::OpenAI),
        ModelCard::new("b"),
    ]);
    assert_effective(&wildcard, "b", None);

    wildcard.set_models(vec![]);
    assert_effective(&wildcard, "discovered", None);
    assert_effective(&wildcard, "a", None);
}

#[test]
fn worker_trait_default_effective_provider_reads_known_card_then_default_in_one_lookup() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use crate::{test_support::without_runtime_state, worker::ProviderType};

    #[derive(Debug)]
    struct KnownCardWrapper {
        inner: BasicWorker,
        fallback_provider: Option<ProviderType>,
        known_card_calls: AtomicUsize,
        provider_for_model_calls: AtomicUsize,
    }

    #[async_trait]
    impl Worker for KnownCardWrapper {
        fn as_any(&self) -> &dyn Any {
            self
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
        fn set_status(&self, status: WorkerStatus) {
            self.inner.set_status(status);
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
        fn routing_key_inflight(&self, key: &str) -> usize {
            self.inner.routing_key_inflight(key)
        }
        fn increment_routing_key_load(&self, key: &str) {
            self.inner.increment_routing_key_load(key);
        }
        fn decrement_routing_key_load(&self, key: &str) {
            self.inner.decrement_routing_key_load(key);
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
        fn default_provider(&self) -> Option<&ProviderType> {
            self.inner
                .default_provider()
                .or(self.fallback_provider.as_ref())
        }
        fn known_card_provider(&self, model_id: &str) -> Option<Option<ProviderType>> {
            self.known_card_calls.fetch_add(1, Ordering::Relaxed);
            self.inner.known_card_provider(model_id)
        }
        fn provider_for_model(&self, model_id: &str) -> Option<&ProviderType> {
            self.provider_for_model_calls
                .fetch_add(1, Ordering::Relaxed);
            self.inner.provider_for_model(model_id)
        }
        async fn check_health_async(&self) -> WorkerResult<()> {
            self.inner.check_health_async().await
        }
        async fn engine_connection(&self) -> WorkerResult<Option<Arc<dyn EngineConnection>>> {
            self.inner.engine_connection().await
        }
    }

    let inner = BasicWorkerBuilder::new("http://proxy:8013")
        .models(WorkerModels::from(vec![
            ModelCard::new("spec-only"),
            ModelCard::new("providerless"),
        ]))
        .build();
    inner.set_models(vec![
        ModelCard::new("spec-only").with_provider(ProviderType::Anthropic),
        ModelCard::new("providerless"),
    ]);
    let wrapper = KnownCardWrapper {
        inner,
        fallback_provider: Some(ProviderType::XAI),
        known_card_calls: AtomicUsize::new(0),
        provider_for_model_calls: AtomicUsize::new(0),
    };

    assert_eq!(
        wrapper.effective_provider_for_model("spec-only"),
        Some(ProviderType::Anthropic)
    );
    assert_eq!(
        wrapper.effective_provider_for_model("providerless"),
        Some(ProviderType::XAI)
    );
    assert_eq!(
        wrapper.effective_provider_for_model("unlisted"),
        Some(ProviderType::XAI)
    );
    assert_eq!(wrapper.known_card_calls.load(Ordering::Relaxed), 3);
    assert_eq!(
        wrapper.provider_for_model_calls.load(Ordering::Relaxed),
        0,
        "default effective_provider_for_model must not re-scan via provider_for_model"
    );

    let mut plain_spec = WorkerSpec::new("http://proxy:8014");
    plain_spec.provider = Some(ProviderType::Gemini);
    plain_spec.models = WorkerModels::from(vec![
        ModelCard::new("tagged").with_provider(ProviderType::OpenAI),
        ModelCard::new("untagged"),
    ]);
    let plain_wrapper =
        without_runtime_state(Arc::new(BasicWorkerBuilder::from_spec(plain_spec).build()));
    assert_eq!(
        plain_wrapper.effective_provider_for_model("tagged"),
        Some(ProviderType::OpenAI)
    );
    assert_eq!(
        plain_wrapper.effective_provider_for_model("untagged"),
        Some(ProviderType::Gemini)
    );
    assert_eq!(
        plain_wrapper.effective_provider_for_model("unknown"),
        Some(ProviderType::Gemini)
    );
}

#[test]
fn worker_trait_default_effective_provider_is_o1_on_aliases_and_misses() {
    use std::cell::Cell;

    use crate::{
        test_support::without_runtime_state,
        worker::{ProviderType, WORKER_MODELS_FIND_SCANS},
    };

    fn count_scans<T>(f: impl FnOnce() -> T) -> (T, usize) {
        let before = WORKER_MODELS_FIND_SCANS.with(Cell::get);
        let out = f();
        let after = WORKER_MODELS_FIND_SCANS.with(Cell::get);
        (out, after - before)
    }

    let cards: Vec<ModelCard> = (0..64)
        .map(|i| match i {
            0 => ModelCard::new("model-0")
                .with_alias("model-1")
                .with_provider(ProviderType::OpenAI),
            1 => ModelCard::new("model-1").with_provider(ProviderType::XAI),
            63 => ModelCard::new("model-63")
                .with_alias("model-63-alias")
                .with_provider(ProviderType::Anthropic)
                .with_context_length(8192),
            _ => ModelCard::new(format!("model-{i}")).with_alias(format!("model-{i}-alias")),
        })
        .collect();

    let mut spec = WorkerSpec::new("http://proxy:8015");
    spec.provider = Some(ProviderType::Gemini);
    spec.models = WorkerModels::from(cards);
    let basic = BasicWorkerBuilder::from_spec(spec).build();

    // Confirm the counter observes a direct linear scan so zero-scan assertions cannot pass vacuously.
    let (direct, direct_scans) =
        count_scans(|| basic.metadata().spec.models.find("model-63-alias"));
    assert_eq!(direct.map(|c| c.id.as_str()), Some("model-63"));
    assert_eq!(direct_scans, 64);

    let wrapper = without_runtime_state(Arc::new(basic));

    let (alias_provider, alias_scans) =
        count_scans(|| wrapper.effective_provider_for_model("model-63-alias"));
    assert_eq!(alias_provider, Some(ProviderType::Anthropic));
    assert_eq!(
        alias_scans, 0,
        "default effective_provider_for_model must not linearly scan spec cards on alias"
    );

    let (miss_provider, miss_scans) =
        count_scans(|| wrapper.effective_provider_for_model("missing-model"));
    assert_eq!(miss_provider, Some(ProviderType::Gemini));
    assert_eq!(
        miss_scans, 0,
        "default effective_provider_for_model must not linearly scan spec cards on miss"
    );

    let (canonical_provider, canonical_scans) =
        count_scans(|| wrapper.effective_provider_for_model("model-1"));
    assert_eq!(canonical_provider, Some(ProviderType::XAI));
    assert_eq!(canonical_scans, 0);

    let (known_alias, known_alias_scans) =
        count_scans(|| wrapper.known_card_provider("model-63-alias"));
    assert_eq!(known_alias, Some(Some(ProviderType::Anthropic)));
    assert_eq!(known_alias_scans, 0);

    let (known_miss, known_miss_scans) =
        count_scans(|| wrapper.known_card_provider("missing-model"));
    assert_eq!(known_miss, None);
    assert_eq!(known_miss_scans, 0);

    let (spec_provider, spec_scans) = count_scans(|| wrapper.provider_for_model("model-63-alias"));
    assert_eq!(spec_provider, Some(&ProviderType::Anthropic));
    assert_eq!(spec_scans, 0);

    let (supported, support_scans) = count_scans(|| wrapper.supports_model("model-63-alias"));
    assert!(supported);
    assert_eq!(support_scans, 0);

    let (unsupported, unsupport_scans) = count_scans(|| wrapper.supports_model("missing-model"));
    assert!(!unsupported);
    assert_eq!(unsupport_scans, 0);

    let (ctx_len, ctx_scans) = count_scans(|| wrapper.context_length("model-63-alias"));
    assert_eq!(ctx_len, Some(8192));
    assert_eq!(ctx_scans, 0);

    let mut replaced = wrapper.metadata().clone();
    let mut replacement_spec = WorkerSpec::new("http://proxy:8015");
    replacement_spec.models = WorkerModels::from(vec![
        ModelCard::new("fresh-a").with_provider(ProviderType::XAI),
        ModelCard::new("fresh-b")
            .with_alias("fresh-b-alias")
            .with_provider(ProviderType::OpenAI),
    ]);
    replaced.spec = Arc::new(replacement_spec);
    assert_eq!(replaced.find_model("model-63-alias"), None);
    assert_eq!(
        replaced.provider_for_model("fresh-b-alias"),
        Some(&ProviderType::OpenAI)
    );
}
