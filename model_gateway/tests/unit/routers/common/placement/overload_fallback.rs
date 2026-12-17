use std::{any::Any, collections::VecDeque, sync::PoisonError};

use super::*;

#[test]
fn a_spec_counts_an_overload_fallback_once_at_selection() {
    for preset in ["round_robin", "power_of_two"] {
        let (registry, workers) = fleet(1);
        let worker = &workers[0];
        let document = PolicySpec::preset(preset).expect("a stock preset");
        let policies = supplied_with(&document, false);
        let spec = AppliedSpec::validate(&document).expect("a valid preset");
        engine_on(&policies, spec);
        let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
        let handle = recorder.handle();
        let select = || pick(&registry, &policies, PlacementInputs::default());
        let wedged = Some(StallReason::Wedged);
        for (overloaded, stall) in [(true, None), (true, wedged), (false, None)] {
            registry.set_worker_overloaded(worker, overloaded);
            worker.set_stall(stall);
            let selected = metrics::with_local_recorder(&recorder, select);
            assert_eq!(selected.url(), worker.url(), "{preset}");
            assert_eq!(overload_fallbacks(&handle.render()), 1, "{preset}");
        }
        assert_eq!(selections_by_policy(&handle.render()).get(preset), Some(&3));
    }
}

#[test]
fn a_decode_after_prefill_counts_only_the_first_accepted_overload_fallback() {
    for (initial, accept) in [(false, true), (true, true), (false, false)] {
        let registry = one_pair();
        let policies = PolicyRegistry::new(PolicyConfig::RoundRobin);
        let heard = hearing_pairs_on(&policies, true);
        let decode = registry.get_by_url("grpc://d:1").expect("registered");
        registry.set_worker_overloaded(&decode, initial);
        let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
        let _guard = metrics::set_default_local_recorder(&recorder);
        let count = || overload_fallbacks(&recorder.handle().render());
        let pair = pair_from(&registry, &policies).expect("the pair");
        assert!(pair.decode.owed_behind_prefill());
        assert_eq!(count(), u64::from(initial));
        drop(pair.prefill.guard(None));
        let ahead = pair.decode.ahead(None);
        registry.set_worker_overloaded(&decode, true);
        let rule = |_: &dyn Worker| accept;
        let (moved, guard) = asked_again(&registry, &policies, Some(&rule), &pair, ahead);
        assert!(moved.is_none());
        assert!(guard.counts(&decode));
        let words = heard.lock().expect("events").clone();
        let let_go = words.iter().any(|word| word.starts_with("released"));
        assert_eq!(let_go, !accept, "a declined decode is let go: {words:?}");
        assert_eq!(count(), u64::from(initial || accept));
    }
}

/// A realtime session's set-up writes no selection row, but its fallback to
/// an overloaded worker is counted, as classic counts it.
#[test]
fn a_realtime_set_up_counts_its_overload_fallback() {
    let (registry, workers) = fleet(1);
    registry.set_worker_overloaded(&workers[0], true);
    let document = PolicySpec::preset("round_robin").expect("a stock preset");
    let policies = supplied_with(&document, false);
    engine_on(&policies, AppliedSpec::validate(&document).expect("valid"));
    let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
    let _guard = metrics::set_default_local_recorder(&recorder);
    let own = OwnPlacer(policies.engine());
    let pool = RoutingPool::HttpRegular;
    let inputs = PlacementInputs::default();
    let setup = own.select_single_uncounted(
        &registry,
        &policies,
        MODEL,
        pool,
        inputs,
        Stated::nothing,
        None,
    );
    let setup = setup.expect("an engine").expect("a worker");
    assert_eq!(setup.url(), workers[0].url());
    let rendered = recorder.handle().render();
    assert_eq!(overload_fallbacks(&rendered), 1);
    assert_eq!(selections_by_policy(&rendered).get("round_robin"), None);
}

/// A pair the prefill admission refuses is picked again from the queue: the
/// fallback is counted once, when the admission takes the prefill.
#[test]
fn a_pair_the_prefill_admission_refuses_counts_no_overload_fallback() {
    let registry = pd_registry(&[
        ("grpc://p:1", WorkerType::Prefill, Some("NixlConnector")),
        ("grpc://d:1", WorkerType::Decode, Some("NixlConnector")),
    ]);
    let mut document = PolicySpec::pair_presets("round_robin", "round_robin").expect("presets");
    // A profile that does not filter by capacity picks the full prefill.
    let prefill = document
        .profiles
        .get_mut("prefill")
        .expect("the prefill profile");
    prefill
        .filter
        .retain(|stage| stage.name() != "has-capacity");
    let policies = PolicyRegistry::new(PolicyConfig::RoundRobin);
    engine_on(&policies, AppliedSpec::validate(&document).expect("valid"));
    let decode = registry.get_by_url("grpc://d:1").expect("registered");
    registry.set_worker_overloaded(&decode, true);
    let prefill = registry.get_by_url("grpc://p:1").expect("registered");
    prefill.increment_load();
    let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
    let _guard = metrics::set_default_local_recorder(&recorder);
    let admission = PrefillAdmission::new(1, 0, Duration::ZERO);
    let runtime = tokio::runtime::Builder::new_current_thread()
        .build()
        .expect("a runtime");
    let admit = || {
        let pairs = pairs_of(&registry, &policies);
        let asked = admission.admit(None, |limit: &PrefillSelectionContext<'_>| {
            let inputs = PlacementInputs::default();
            let picked = select_pair(
                &registry,
                &policies,
                MODEL,
                &pairs,
                None,
                Some(limit),
                inputs,
                Stated::nothing,
                None,
            );
            match picked {
                Ok(pair) => limit.select(Arc::clone(pair.prefill.worker()), ()),
                Err(_) => PrefillAdmissionAttempt::Unavailable,
            }
        });
        runtime.block_on(asked).is_ok()
    };
    assert!(!admit());
    assert_eq!(overload_fallbacks(&recorder.handle().render()), 0);
    prefill.decrement_load();
    assert!(admit());
    assert_eq!(overload_fallbacks(&recorder.handle().render()), 1);
}

/// A ready worker whose overload veto follows a scripted per-read sequence,
/// holding its last value once the sequence ends.
#[derive(Debug)]
struct ScriptedOverload {
    worker: BasicWorker,
    reads: Mutex<VecDeque<bool>>,
}

impl ScriptedOverload {
    fn with_sequence(url: &str, sequence: &[bool]) -> Arc<dyn Worker> {
        let worker = BasicWorkerBuilder::new(url)
            .model(ModelCard::new(MODEL))
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Grpc)
            .build();
        worker.set_status(WorkerStatus::Ready);
        let first = sequence.first().copied().unwrap_or(false);
        worker.set_overloaded(first);
        Arc::new(Self {
            worker,
            reads: Mutex::new(sequence.iter().copied().collect()),
        })
    }

    fn advance(&self) {
        let mut queue = self.reads.lock().unwrap_or_else(PoisonError::into_inner);
        if queue.len() > 1 {
            queue.pop_front();
        }
        if let Some(&next) = queue.front() {
            self.worker.set_overloaded(next);
        }
    }
}

#[async_trait::async_trait]
impl Worker for ScriptedOverload {
    fn as_any(&self) -> &dyn Any {
        self
    }
    fn url(&self) -> &str {
        self.worker.url()
    }
    fn api_key(&self) -> Option<&String> {
        self.worker.api_key()
    }
    fn worker_type(&self) -> &WorkerType {
        self.worker.worker_type()
    }
    fn connection_mode(&self) -> &ConnectionMode {
        self.worker.connection_mode()
    }
    fn status(&self) -> WorkerStatus {
        self.worker.status()
    }
    fn set_status(&self, status: WorkerStatus) {
        self.worker.set_status(status);
    }
    fn load(&self) -> usize {
        self.worker.load()
    }
    fn increment_load(&self) {
        self.worker.increment_load();
    }
    fn decrement_load(&self) {
        self.worker.decrement_load();
    }
    fn routing_key_load(&self) -> usize {
        self.worker.routing_key_load()
    }
    fn routing_key_inflight(&self, routing_key: &str) -> usize {
        self.worker.routing_key_inflight(routing_key)
    }
    fn increment_routing_key_load(&self, routing_key: &str) {
        self.worker.increment_routing_key_load(routing_key);
    }
    fn decrement_routing_key_load(&self, routing_key: &str) {
        self.worker.decrement_routing_key_load(routing_key);
    }
    fn processed_requests(&self) -> usize {
        self.worker.processed_requests()
    }
    fn increment_processed(&self) {
        self.worker.increment_processed();
    }
    fn metadata(&self) -> &WorkerMetadata {
        self.worker.metadata()
    }
    fn circuit_breaker_state(&self) -> CircuitState {
        self.worker.circuit_breaker_state()
    }
    fn circuit_breaker_can_execute(&self) -> bool {
        self.worker.circuit_breaker_can_execute()
    }
    fn record_circuit_breaker_outcome(&self, success: bool) {
        self.worker.record_circuit_breaker_outcome(success);
    }
    fn resilience(&self) -> &ResolvedResilience {
        self.worker.resilience()
    }
    fn http_client(&self) -> Arc<reqwest::Client> {
        self.worker.http_client()
    }
    fn http_client_handle_if_initialized(&self) -> Option<Arc<reqwest::Client>> {
        self.worker.http_client_handle_if_initialized()
    }
    async fn check_health_async(&self) -> WorkerResult<()> {
        self.worker.check_health_async().await
    }
    async fn engine_connection(&self) -> WorkerResult<Option<Arc<dyn EngineConnection>>> {
        self.worker.engine_connection().await
    }
    fn is_available(&self) -> bool {
        let seen = self.worker.is_available();
        self.advance();
        seen
    }
    fn routing_state(&self) -> RoutingState {
        let seen = self.worker.routing_state();
        self.advance();
        seen
    }
    fn is_overloaded(&self) -> bool {
        let seen = self.worker.is_overloaded();
        self.advance();
        seen
    }
    fn stall_reason(&self) -> Option<StallReason> {
        self.worker.stall_reason()
    }
}

/// Classic overload shedding must not leak `no_available_workers` when a worker's
/// overload latch clears between selection and failure classification.
#[test]
fn classic_overload_shed_keeps_shed_verdict_when_veto_clears_before_classification() {
    for config in [
        cache_aware_policy(),
        PolicyConfig::PowerOfTwo {
            load_metric: Default::default(),
        },
        PolicyConfig::RoundRobin,
        PolicyConfig::ConsistentHashing,
    ] {
        let registry = registry_with(&[
            ("grpc://g:1", ConnectionMode::Grpc, RuntimeType::Sglang),
            ("grpc://g:2", ConnectionMode::Grpc, RuntimeType::Sglang),
        ]);
        registry.set_overload_shed(true);
        let workers = registry.get_all();
        for worker in &workers {
            registry.set_worker_overloaded(worker, true);
        }
        let policies = PolicyRegistry::new(config);
        let policy_name = policies.get_policy_or_default(MODEL).name();
        let miss = select_single(
            &registry,
            &policies,
            MODEL,
            RoutingPool::GrpcPipelineRegular,
            None,
            PlacementInputs::default(),
            Stated::nothing,
        )
        .expect_err("all-overloaded pool must not select under shedding");
        // A load push clears one worker's overload latch before failure classification.
        registry.set_worker_overloaded(&workers[0], false);
        let failure = single_failure(
            &registry,
            MODEL,
            RoutingPool::GrpcPipelineRegular,
            None,
            miss,
        );
        match failure {
            PlacementFailure::AllOverloaded(response) => {
                assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE, "{policy_name}");
                assert_eq!(
                    error::extract_error_code_from_response(&response),
                    overload::WORKER_OVERLOAD_PROTECTION_SHED_ERROR_CODE,
                    "{policy_name}"
                );
                assert_eq!(
                    response.headers().get(RETRY_AFTER).and_then(|v| v.to_str().ok()),
                    Some("10"),
                    "{policy_name}"
                );
                assert!(!is_retryable_response(&response), "{policy_name}");
            }
            other => panic!(
                "{policy_name}: leaked {other:?} instead of AllOverloaded when veto cleared before classification"
            ),
        }
    }
}

/// Classic overload shedding must never leak `no_available_workers` even when a
/// worker's overload latch flips between selection and veto evaluation on both passes.
#[test]
fn classic_overload_shed_never_leaks_unavailable_when_veto_oscillates_mid_selection() {
    for config in [
        cache_aware_policy(),
        PolicyConfig::PowerOfTwo {
            load_metric: Default::default(),
        },
        PolicyConfig::RoundRobin,
        PolicyConfig::ConsistentHashing,
    ] {
        let registry = WorkerRegistry::new();
        registry.set_overload_shed(true);
        // Overloaded on reads 1 and 3 (pass 1 and pass 2 selection); clear on
        // read 2 (pass 1 retry check) and read 4+ (pass 2 miss and classification).
        let worker = ScriptedOverload::with_sequence("grpc://osc:1", &[true, false, true, false]);
        registry.register(worker);
        let policies = PolicyRegistry::new(config);
        let policy_name = policies.get_policy_or_default(MODEL).name();
        let outcome = select_single(
            &registry,
            &policies,
            MODEL,
            RoutingPool::GrpcPipelineRegular,
            None,
            PlacementInputs::default(),
            Stated::nothing,
        );
        if let Err(miss) = outcome {
            let failure = single_failure(
                &registry,
                MODEL,
                RoutingPool::GrpcPipelineRegular,
                None,
                miss,
            );
            match failure {
                PlacementFailure::AllOverloaded(response) => {
                    assert_eq!(
                        response.status(),
                        StatusCode::SERVICE_UNAVAILABLE,
                        "{policy_name}"
                    );
                    assert_eq!(
                        error::extract_error_code_from_response(&response),
                        overload::WORKER_OVERLOAD_PROTECTION_SHED_ERROR_CODE,
                        "{policy_name}"
                    );
                }
                other => panic!("{policy_name}: leaked {other:?} under oscillating overload veto"),
            }
        }
    }
}
