use std::{
    any::Any,
    collections::VecDeque,
    sync::{
        atomic::{AtomicUsize, Ordering},
        PoisonError,
    },
};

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
        for (overloaded, stall, want_liveness) in
            [(true, None, 0), (true, wedged, 1), (false, None, 1)]
        {
            registry.set_worker_overloaded(worker, overloaded);
            worker.set_stall(stall);
            let selected = metrics::with_local_recorder(&recorder, select);
            assert_eq!(selected.url(), worker.url(), "{preset}");
            let rendered = handle.render();
            assert_eq!(overload_fallbacks(&rendered), 1, "{preset}");
            assert_eq!(liveness_fallbacks(&rendered), want_liveness, "{preset}");
        }
        assert_eq!(selections_by_policy(&handle.render()).get(preset), Some(&3));
    }
}

#[test]
fn a_decode_after_prefill_counts_only_the_first_accepted_overload_fallback() {
    let wedged = Some(StallReason::Wedged);
    let cases = [
        (false, None, true, None, true, (0, 0), (1, 0)),
        (true, None, true, None, true, (1, 0), (1, 0)),
        (false, None, true, None, false, (0, 0), (0, 0)),
        (false, wedged, false, wedged, true, (0, 1), (0, 1)),
        (false, wedged, true, None, true, (0, 1), (1, 1)),
        (false, None, false, wedged, true, (0, 0), (0, 1)),
        (false, None, false, wedged, false, (0, 0), (0, 0)),
    ];
    for (first_over, first_stall, second_over, second_stall, accept, want_first, want_after) in
        cases
    {
        let registry = one_pair();
        let policies = engine_registry();
        let heard = hearing_pairs_on(&policies, true);
        let decode = registry.get_by_url("grpc://d:1").expect("registered");
        registry.set_worker_overloaded(&decode, first_over);
        decode.set_stall(first_stall);
        let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
        let _guard = metrics::set_default_local_recorder(&recorder);
        let counts = || {
            let rendered = recorder.handle().render();
            (overload_fallbacks(&rendered), liveness_fallbacks(&rendered))
        };
        let pair = pair_from(&registry, &policies).expect("the pair");
        assert!(pair.decode.owed_behind_prefill());
        assert_eq!(counts(), want_first);
        drop(pair.prefill.guard(None));
        let ahead = pair.decode.ahead(None);
        registry.set_worker_overloaded(&decode, second_over);
        decode.set_stall(second_stall);
        let rule = |_: &dyn Worker| accept;
        let (moved, guard) = asked_again(&registry, &policies, Some(&rule), &pair, ahead);
        assert!(moved.is_none());
        assert!(guard.counts(&decode));
        let words = heard.lock().expect("events").clone();
        let let_go = words.iter().any(|word| word.starts_with("released"));
        assert_eq!(let_go, !accept, "a declined decode is let go: {words:?}");
        assert_eq!(counts(), want_after);
    }
}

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

#[test]
fn a_pair_the_prefill_admission_refuses_counts_no_overload_fallback() {
    let registry = pd_registry(&[
        ("grpc://p:1", WorkerType::Prefill, Some("NixlConnector")),
        ("grpc://d:1", WorkerType::Decode, Some("NixlConnector")),
    ]);
    let mut document = PolicySpec::pair_presets("round_robin", "round_robin").expect("presets");
    let prefill = document
        .profiles
        .get_mut("prefill")
        .expect("the prefill profile");
    prefill
        .filter
        .retain(|stage| stage.name() != "has-capacity");
    let policies = engine_registry();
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

#[derive(Debug, Clone, Copy)]
struct DelayedLive {
    status: WorkerStatus,
    overloaded: bool,
    stall: Option<StallReason>,
}

#[derive(Debug)]
struct ScriptedOverload {
    worker: BasicWorker,
    reads: Mutex<VecDeque<bool>>,
    reads_taken: Arc<AtomicUsize>,
    stall_mode: bool,
    delayed: Option<DelayedLive>,
}

impl ScriptedOverload {
    fn with_sequence(url: &str, sequence: &[bool]) -> Arc<dyn Worker> {
        Self::with_counter(url, MODEL, sequence).0
    }

    fn with_counter(
        url: &str,
        model: &str,
        sequence: &[bool],
    ) -> (Arc<dyn Worker>, Arc<AtomicUsize>) {
        Self::build(url, model, sequence, false, false)
    }

    fn with_stall_counter(
        url: &str,
        sequence: &[bool],
        overloaded: bool,
    ) -> (Arc<dyn Worker>, Arc<AtomicUsize>) {
        Self::build(url, MODEL, sequence, true, overloaded)
    }

    fn delayed_publish(
        url: &str,
        status: WorkerStatus,
        overloaded: bool,
        stall: Option<StallReason>,
    ) -> Arc<dyn Worker> {
        let worker = BasicWorkerBuilder::new(url)
            .model(ModelCard::new(MODEL))
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Grpc)
            .build();
        worker.set_status(WorkerStatus::Ready);
        Arc::new(Self {
            worker,
            reads: Mutex::new(VecDeque::new()),
            reads_taken: Arc::new(AtomicUsize::new(0)),
            stall_mode: false,
            delayed: Some(DelayedLive {
                status,
                overloaded,
                stall,
            }),
        })
    }

    fn build(
        url: &str,
        model: &str,
        sequence: &[bool],
        stall_mode: bool,
        overloaded: bool,
    ) -> (Arc<dyn Worker>, Arc<AtomicUsize>) {
        let worker = BasicWorkerBuilder::new(url)
            .model(ModelCard::new(model))
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Grpc)
            .build();
        worker.set_status(WorkerStatus::Ready);
        let first = sequence.first().copied().unwrap_or(false);
        if stall_mode {
            worker.set_overloaded(overloaded);
            worker.set_stall(first.then_some(StallReason::Wedged));
        } else {
            worker.set_overloaded(first);
        }
        let reads_taken = Arc::new(AtomicUsize::new(0));
        (
            Arc::new(Self {
                worker,
                reads: Mutex::new(sequence.iter().copied().collect()),
                reads_taken: Arc::clone(&reads_taken),
                stall_mode,
                delayed: None,
            }),
            reads_taken,
        )
    }

    fn advance(&self) {
        self.reads_taken.fetch_add(1, Ordering::Relaxed);
        let mut queue = self.reads.lock().unwrap_or_else(PoisonError::into_inner);
        if queue.len() > 1 {
            queue.pop_front();
        }
        if let Some(&next) = queue.front() {
            if self.stall_mode {
                self.worker.set_stall(next.then_some(StallReason::Wedged));
            } else {
                self.worker.set_overloaded(next);
            }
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
        self.delayed
            .map_or_else(|| self.worker.status(), |live| live.status)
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
        let seen = self
            .delayed
            .map_or_else(|| self.worker.is_overloaded(), |live| live.overloaded);
        self.advance();
        seen
    }
    fn stall_reason(&self) -> Option<StallReason> {
        self.delayed
            .map_or_else(|| self.worker.stall_reason(), |live| live.stall)
    }
}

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
                let retry_after = response
                    .headers()
                    .get(RETRY_AFTER)
                    .and_then(|v| v.to_str().ok())
                    .expect("Retry-After present");
                assert!(
                    retry_after.parse::<u64>().is_ok_and(|secs| secs >= 1),
                    "{policy_name}: Retry-After must be whole seconds >= 1, got {retry_after}"
                );
                assert!(!is_retryable_response(&response), "{policy_name}");
            }
            other => panic!(
                "{policy_name}: leaked {other:?} instead of AllOverloaded when veto cleared before classification"
            ),
        }
    }
}

#[test]
fn classic_overload_shed_retries_on_pass_1_recovery_and_keeps_pass_2_shed() {
    for (config, overloaded_reads, healthy_reads) in [
        (cache_aware_policy(), 1usize, 1usize),
        (
            PolicyConfig::PowerOfTwo {
                load_metric: Default::default(),
            },
            17,
            2,
        ),
        (PolicyConfig::RoundRobin, 2, 1),
        (PolicyConfig::ConsistentHashing, 1, 3),
    ] {
        let mut recover_seq = Vec::with_capacity(overloaded_reads + 1);
        recover_seq.extend(std::iter::repeat_n(true, overloaded_reads));
        recover_seq.push(false);
        let registry = WorkerRegistry::new();
        registry.set_overload_shed(true);
        let (worker, reads) = ScriptedOverload::with_counter("grpc://osc:1", MODEL, &recover_seq);
        registry.register(worker).unwrap();
        let policies = PolicyRegistry::new(config.clone());
        let policy_name = policies.get_policy_or_default(MODEL).name();
        let placed = select_single(
            &registry,
            &policies,
            MODEL,
            RoutingPool::GrpcPipelineRegular,
            None,
            PlacementInputs::default(),
            Stated::nothing,
        )
        .unwrap_or_else(|miss| panic!("{policy_name}: expected pass-2 recovery, got {miss:?}"));
        assert_eq!(placed.url(), "grpc://osc:1", "{policy_name}");
        assert_eq!(
            reads.load(Ordering::Relaxed),
            overloaded_reads + 1 + healthy_reads,
            "{policy_name}: must retry directly on AvailableNow with no extra inter-pass scan"
        );

        let mut shed_seq = Vec::with_capacity(2 * overloaded_reads + 3);
        shed_seq.extend(std::iter::repeat_n(true, overloaded_reads));
        shed_seq.push(false);
        shed_seq.extend(std::iter::repeat_n(true, overloaded_reads));
        shed_seq.push(true);
        shed_seq.push(false);
        let registry = WorkerRegistry::new();
        registry.set_overload_shed(true);
        let (worker, reads) = ScriptedOverload::with_counter("grpc://osc:2", MODEL, &shed_seq);
        registry.register(worker).unwrap();
        let policies = PolicyRegistry::new(config);
        let miss = select_single(
            &registry,
            &policies,
            MODEL,
            RoutingPool::GrpcPipelineRegular,
            None,
            PlacementInputs::default(),
            Stated::nothing,
        )
        .expect_err("pass 2 all-overloaded must shed");
        assert_eq!(
            reads.load(Ordering::Relaxed),
            2 * overloaded_reads + 2,
            "{policy_name}: must traverse both passes with one veto read per pass"
        );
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
            other => panic!(
                "{policy_name}: leaked {other:?} when pass-2 shed cleared before classification"
            ),
        }
    }
}

#[test]
fn classic_overload_shed_retry_preserves_strict_target_worker() {
    let registry = WorkerRegistry::new();
    registry.set_overload_shed(true);
    let worker = ScriptedOverload::with_sequence("grpc://target:1", &[true, false, true, false]);
    registry.register(worker).unwrap();
    let policies = PolicyRegistry::new(PolicyConfig::ConsistentHashing);
    let mut headers = HeaderMap::new();
    headers.insert("x-smg-target-worker", "1".parse().unwrap());
    let inputs = PlacementInputs {
        headers: Some(&headers),
        ..Default::default()
    };
    let miss = select_single(
        &registry,
        &policies,
        MODEL,
        RoutingPool::GrpcPipelineRegular,
        None,
        inputs,
        Stated::nothing,
    )
    .expect_err("nonexistent strict target 1 must decline even when worker 0 oscillates");
    let failure = single_failure(
        &registry,
        MODEL,
        RoutingPool::GrpcPipelineRegular,
        None,
        miss,
    );
    assert!(
        matches!(failure, PlacementFailure::Unavailable),
        "strict target miss must classify as Unavailable, got {failure:?}"
    );

    let registry = WorkerRegistry::new();
    registry.set_overload_shed(true);
    let worker = ScriptedOverload::with_sequence("grpc://target:0", &[true, false, true, false]);
    registry.register(worker).unwrap();
    let mut headers0 = HeaderMap::new();
    headers0.insert("x-smg-target-worker", "0".parse().unwrap());
    let inputs0 = PlacementInputs {
        headers: Some(&headers0),
        ..Default::default()
    };
    let placed = select_single(
        &registry,
        &policies,
        MODEL,
        RoutingPool::GrpcPipelineRegular,
        None,
        inputs0,
        Stated::nothing,
    )
    .expect("strict target 0 must resolve on second recovery read");
    assert_eq!(placed.url(), "grpc://target:0");
}

#[test]
fn classic_overload_shed_takes_second_pass_recovery_on_alternating_veto() {
    for (config, overloaded_reads) in [
        (cache_aware_policy(), 1usize),
        (
            PolicyConfig::PowerOfTwo {
                load_metric: Default::default(),
            },
            17,
        ),
        (PolicyConfig::RoundRobin, 2),
        (PolicyConfig::ConsistentHashing, 1),
    ] {
        let mut seq = Vec::with_capacity(2 * (overloaded_reads + 1));
        seq.extend(std::iter::repeat_n(true, overloaded_reads));
        seq.push(false);
        seq.extend(std::iter::repeat_n(true, overloaded_reads));
        seq.push(false);
        let registry = WorkerRegistry::new();
        registry.set_overload_shed(true);
        let (worker, reads) = ScriptedOverload::with_counter("grpc://osc-rec:1", MODEL, &seq);
        registry.register(worker).unwrap();
        let policies = PolicyRegistry::new(config);
        let policy_name = policies.get_policy_or_default(MODEL).name();
        let placed = select_single(
            &registry,
            &policies,
            MODEL,
            RoutingPool::GrpcPipelineRegular,
            None,
            PlacementInputs::default(),
            Stated::nothing,
        )
        .unwrap_or_else(|miss| {
            panic!("{policy_name}: second recovery leaked miss {miss:?} instead of selecting")
        });
        assert_eq!(placed.url(), "grpc://osc-rec:1", "{policy_name}");
        assert_eq!(
            reads.load(Ordering::Relaxed),
            2 * (overloaded_reads + 1),
            "{policy_name}"
        );
    }
}

#[test]
fn classic_overload_shed_oscillation_prefers_untried_worker_on_retry() {
    let registry = WorkerRegistry::new();
    registry.set_overload_shed(true);
    let tried = ScriptedOverload::with_sequence("grpc://tried:1", &[false]);
    let untried =
        ScriptedOverload::with_sequence("grpc://untried:2", &[false, true, false, true, false]);
    registry.register(tried).unwrap();
    registry.register(untried).unwrap();
    let policies = PolicyRegistry::new(PolicyConfig::RoundRobin);
    let tried_urls = ["grpc://tried:1".to_string()];
    let inputs = PlacementInputs {
        tried: &tried_urls,
        ..Default::default()
    };
    let placed = select_single(
        &registry,
        &policies,
        MODEL,
        RoutingPool::GrpcPipelineRegular,
        None,
        inputs,
        Stated::nothing,
    )
    .expect("untried worker recovery on pass 2 must succeed");
    assert_eq!(
        placed.url(),
        "grpc://untried:2",
        "pass-2 recovery must prefer untried worker over tried worker"
    );
}

#[test]
fn classic_overload_shed_strict_target_miss_does_not_shed_when_worker_re_overloads() {
    let policies = PolicyRegistry::new(PolicyConfig::ConsistentHashing);
    let cases: &[(&str, &str, &[bool], usize)] = &[
        ("pass-1 out-of-range", "1", &[false, false, true], 1),
        (
            "pass-2 out-of-range after recovery",
            "1",
            &[true, false, false, false, true],
            3,
        ),
        (
            "pass-2 veto-read TargetMissed",
            "1",
            &[true, false, true, false, true],
            4,
        ),
        ("pass-1 unparsable", "invalid", &[false, false, true], 1),
        (
            "pass-2 veto-read unparsable",
            "invalid",
            &[true, false, true, false, true],
            4,
        ),
    ];
    for &(label, target, seq, expected_reads) in cases {
        let registry = WorkerRegistry::new();
        registry.set_overload_shed(true);
        let (worker, reads) = ScriptedOverload::with_counter("grpc://target-miss:1", MODEL, seq);
        registry.register(worker).unwrap();
        let mut headers = HeaderMap::new();
        headers.insert("x-smg-target-worker", target.parse().unwrap());
        let inputs = PlacementInputs {
            headers: Some(&headers),
            ..Default::default()
        };
        let miss = select_single(
            &registry,
            &policies,
            MODEL,
            RoutingPool::GrpcPipelineRegular,
            None,
            inputs,
            Stated::nothing,
        )
        .expect_err("nonexistent strict target must miss");
        let failure = single_failure(
            &registry,
            MODEL,
            RoutingPool::GrpcPipelineRegular,
            None,
            miss,
        );
        assert!(
            matches!(failure, PlacementFailure::Unavailable),
            "{label}: strict target miss must classify as Unavailable without resampling overload, got {failure:?}"
        );
        assert_eq!(
            reads.load(Ordering::Relaxed),
            expected_reads,
            "{label}: must not resample trailing overload flag"
        );
    }
}

#[test]
fn classic_overload_shed_in_range_strict_target_preserves_live_overload_shed() {
    let policies = PolicyRegistry::new(PolicyConfig::ConsistentHashing);
    let mut headers = HeaderMap::new();
    headers.insert("x-smg-target-worker", "0".parse().unwrap());
    let inputs = PlacementInputs {
        headers: Some(&headers),
        ..Default::default()
    };

    let registry = WorkerRegistry::new();
    registry.set_overload_shed(true);
    registry
        .register(ScriptedOverload::delayed_publish(
            "grpc://target-live:1",
            WorkerStatus::Ready,
            true,
            None,
        ))
        .unwrap();
    let miss = select_single(
        &registry,
        &policies,
        MODEL,
        RoutingPool::GrpcPipelineRegular,
        None,
        inputs,
        Stated::nothing,
    )
    .expect_err("delayed-publish live overload on target 0 must miss");
    let failure = single_failure(
        &registry,
        MODEL,
        RoutingPool::GrpcPipelineRegular,
        None,
        miss,
    );
    assert!(
        matches!(failure, PlacementFailure::AllOverloaded(_)),
        "delayed-publish target 0 overload must shed as AllOverloaded, got {failure:?}"
    );

    // Pre-filter false -> target_among true -> live veto true (trailing false unread).
    let registry = WorkerRegistry::new();
    registry.set_overload_shed(true);
    let (worker, reads) =
        ScriptedOverload::with_counter("grpc://target-live:2", MODEL, &[false, true, true, false]);
    registry.register(worker).unwrap();
    let miss = select_single(
        &registry,
        &policies,
        MODEL,
        RoutingPool::GrpcPipelineRegular,
        None,
        inputs,
        Stated::nothing,
    )
    .expect_err("in-range target rejected by sustained live overload must miss");
    let failure = single_failure(
        &registry,
        MODEL,
        RoutingPool::GrpcPipelineRegular,
        None,
        miss,
    );
    assert!(
        matches!(failure, PlacementFailure::AllOverloaded(_)),
        "sustained target 0 overload must preserve AllOverloaded without resampling, got {failure:?}"
    );
    assert_eq!(reads.load(Ordering::Relaxed), 3);
}

#[test]
fn classic_all_overloaded_miss_becomes_unavailable_without_grand_central_reason_when_pool_dies() {
    let registry = registry_with(&[("grpc://g:1", ConnectionMode::Grpc, RuntimeType::Sglang)]);
    registry.set_overload_shed(true);
    let workers = registry.get_all();
    registry.set_worker_overloaded(&workers[0], true);
    let policies = PolicyRegistry::new(PolicyConfig::RoundRobin);
    let miss = select_single(
        &registry,
        &policies,
        MODEL,
        RoutingPool::GrpcPipelineRegular,
        None,
        PlacementInputs::default(),
        Stated::nothing,
    )
    .expect_err("all-overloaded pool must miss under shedding");
    workers[0].set_status(WorkerStatus::NotReady);
    let failure = single_failure(
        &registry,
        MODEL,
        RoutingPool::GrpcPipelineRegular,
        None,
        miss,
    );
    assert!(
        matches!(failure, PlacementFailure::Unavailable),
        "classic overload miss with no ready worker must classify as Unavailable, got {failure:?}"
    );
}

#[test]
fn classic_prefix_hash_eligibility_miss_preserves_shed_verdict() {
    let registry = WorkerRegistry::new();
    registry.set_overload_shed(true);
    // Pass 1 misses in prefix_hash and retries on veto read 3; pass 2 sees overload on reads 4-5
    // and sheds via ClassicMiss::AllOverloaded.
    let (worker, reads) =
        ScriptedOverload::with_counter("grpc://ph:1", MODEL, &[false, true, false, true]);
    registry.register(worker).unwrap();
    let policies = PolicyRegistry::new(PolicyConfig::PrefixHash {
        prefix_token_count: 256,
        load_factor: 1.25,
        balance_abs_threshold: 10,
        cache_boundaries: Vec::new(),
    });
    let inputs = PlacementInputs {
        text: Some("hello"),
        ..Default::default()
    };
    let miss = select_single(
        &registry,
        &policies,
        MODEL,
        RoutingPool::GrpcPipelineRegular,
        None,
        inputs,
        Stated::nothing,
    )
    .expect_err("overloaded worker must miss prefix_hash selection");
    let failure = single_failure(
        &registry,
        MODEL,
        RoutingPool::GrpcPipelineRegular,
        None,
        miss,
    );
    match failure {
        PlacementFailure::AllOverloaded(response) => {
            assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
            assert_eq!(
                error::extract_error_code_from_response(&response),
                overload::WORKER_OVERLOAD_PROTECTION_SHED_ERROR_CODE
            );
        }
        other => {
            panic!("prefix_hash live overload miss must preserve AllOverloaded shed, got {other:?}")
        }
    }
    assert_eq!(reads.load(Ordering::Relaxed), 5);
}

#[test]
fn classic_overload_shed_cache_aware_recovery_records_dispatch_accounting() {
    use std::collections::HashMap;

    use openai_protocol::worker::{SchedulerLoadSnapshot, WorkerLoadResponse};
    use smg_worker::load::state::TestFeed;

    let registry = WorkerRegistry::new();
    registry.set_overload_shed(true);
    let (worker_a, reads) =
        ScriptedOverload::with_counter("grpc://ca-acct:1", MODEL, &[true, false, true, false]);
    registry.register(Arc::clone(&worker_a)).unwrap();
    let policies = PolicyRegistry::new(cache_aware_policy());
    let policy = policies.get_policy_or_default(MODEL);
    let feed = TestFeed::attached_to(|rx| policy.set_load_receiver(rx));

    let load_of = |queued: i32, waiting_reqs: i32| WorkerLoadResponse {
        loads: vec![SchedulerLoadSnapshot {
            num_running_reqs: 1,
            num_waiting_reqs: waiting_reqs,
            num_waiting_uncached_tokens: queued,
            token_usage: 0.1,
            gen_throughput: 100.0,
            ..Default::default()
        }],
        ..Default::default()
    };
    let mut initial = HashMap::new();
    initial.insert("grpc://ca-acct:1".to_string(), load_of(0, 0));
    initial.insert("grpc://ca-acct:2".to_string(), load_of(500, 1));
    feed.publish(&initial);

    let first = select_single(
        &registry,
        &policies,
        MODEL,
        RoutingPool::GrpcPipelineRegular,
        None,
        PlacementInputs {
            text: Some("alpha miss"),
            ..Default::default()
        },
        Stated::nothing,
    )
    .expect("pass-2 cache_aware recovery must select worker A");
    assert_eq!(first.url(), "grpc://ca-acct:1");
    assert_eq!(reads.load(Ordering::Relaxed), 4);
    assert_eq!(
        worker_a.processed_requests(),
        1,
        "pass-2 cache_aware recovery must increment processed_requests once"
    );

    let worker_b = ScriptedOverload::with_sequence("grpc://ca-acct:2", &[false]);
    worker_b.increment_load();
    registry.register(Arc::clone(&worker_b)).unwrap();
    let second = select_single(
        &registry,
        &policies,
        MODEL,
        RoutingPool::GrpcPipelineRegular,
        None,
        PlacementInputs {
            text: Some("zulu miss"),
            ..Default::default()
        },
        Stated::nothing,
    )
    .expect("second miss must select");
    assert_eq!(
        second.url(),
        "grpc://ca-acct:2",
        "turn-1 token credit on A must steer turn-2 miss to B"
    );
    assert_eq!(worker_a.processed_requests(), 1);
    assert_eq!(worker_b.processed_requests(), 1);
}

#[test]
fn classic_keyed_retry_prefers_untried_overloaded_worker_under_overload_lift() {
    let mut headers = HeaderMap::new();
    headers.insert("x-smg-routing-key", "sess-lift".parse().unwrap());
    let tried_urls = ["grpc://tried:1".to_string()];
    let inputs = PlacementInputs {
        headers: Some(&headers),
        tried: &tried_urls,
        ..Default::default()
    };

    let registry = WorkerRegistry::new();
    registry
        .register(ScriptedOverload::with_sequence(
            "grpc://tried:1",
            &[true, false, false, true, false, false],
        ))
        .unwrap();
    registry
        .register(ScriptedOverload::with_sequence(
            "grpc://untried:2",
            &[true, false, true, false, true],
        ))
        .unwrap();
    let policies = PolicyRegistry::new(PolicyConfig::ConsistentHashing);
    let placed = select_single(
        &registry,
        &policies,
        MODEL,
        RoutingPool::GrpcPipelineRegular,
        None,
        inputs,
        Stated::nothing,
    )
    .expect("keyed retry must select untried worker");
    assert_eq!(
        placed.url(),
        "grpc://untried:2",
        "overload-lifted keyed retry must not revisit tried A when untried B is only overloaded"
    );

    let registry = WorkerRegistry::new();
    let (worker_a, reads_a) =
        ScriptedOverload::with_stall_counter("grpc://tried:1", &[true, false, true, false], false);
    let (worker_b, reads_b) =
        ScriptedOverload::with_stall_counter("grpc://untried:2", &[true, true, false], true);
    registry.register(worker_a).unwrap();
    registry.register(worker_b).unwrap();
    let placed = select_single(
        &registry,
        &policies,
        MODEL,
        RoutingPool::GrpcPipelineRegular,
        None,
        inputs,
        Stated::nothing,
    )
    .expect("pass-2 stalled recovery under overload lift must select");
    assert_eq!(
        placed.url(),
        "grpc://untried:2",
        "pass-2 recovery under overload lift must prefer untried overloaded B over tried A"
    );
    assert_eq!(
        reads_a.load(Ordering::Relaxed),
        4,
        "A must be read in pass-1 prefilter, pass-1 fallback, pass-2 prefilter, and pass-2 Resolve"
    );
    assert_eq!(
        reads_b.load(Ordering::Relaxed),
        3,
        "B must miss both prefilters and recover on its 3rd read inside pass-2 Resolve"
    );
}

#[test]
fn classic_keyed_retry_recovers_overloaded_tried_worker_when_untried_stalls_in_policy() {
    let mut headers = HeaderMap::new();
    headers.insert("x-smg-routing-key", "sess-lift-miss".parse().unwrap());
    let tried_urls = ["grpc://tried:1".to_string()];
    let inputs = PlacementInputs {
        headers: Some(&headers),
        tried: &tried_urls,
        ..Default::default()
    };
    let policies = PolicyRegistry::new(PolicyConfig::ConsistentHashing);

    let cases: &[(&str, &[bool], &str, usize, u64)] = &[
        (
            "pass-2 policy retry",
            &[false, false, true],
            "grpc://tried:1",
            6,
            1,
        ),
        (
            "pass-2 Resolve selects tried A when B stays stalled",
            &[false, false, true, true, false, false, true],
            "grpc://tried:1",
            9,
            1,
        ),
        (
            "pass-2 Resolve selects untried B when B clears",
            &[false, false, true, true, false, false, true, true, false],
            "grpc://untried:2",
            9,
            0,
        ),
    ];
    for &(label, b_stalls, expected_url, expected_b_reads, expected_fallbacks) in cases {
        let registry = WorkerRegistry::new();
        let (worker_a, _) = ScriptedOverload::with_stall_counter("grpc://tried:1", &[false], true);
        let (worker_b, reads_b) =
            ScriptedOverload::with_stall_counter("grpc://untried:2", b_stalls, false);
        registry.register(worker_a).unwrap();
        registry.register(worker_b).unwrap();

        let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
        let handle = recorder.handle();
        let placed = metrics::with_local_recorder(&recorder, || {
            select_single(
                &registry,
                &policies,
                MODEL,
                RoutingPool::GrpcPipelineRegular,
                None,
                inputs,
                Stated::nothing,
            )
        })
        .unwrap_or_else(|miss| {
            panic!("{label}: overload-lifted hash eligibility miss leaked {miss:?} instead of selecting {expected_url}")
        });
        assert_eq!(placed.url(), expected_url, "{label}");
        assert_eq!(reads_b.load(Ordering::Relaxed), expected_b_reads, "{label}");
        assert_eq!(
            overload_fallbacks(&handle.render()),
            expected_fallbacks,
            "{label}"
        );
    }
}

#[test]
fn classic_overload_shed_manual_and_sticky_recovery_pin_session_for_next_turn() {
    let cases = [
        (
            "manual",
            PolicyRegistry::new(PolicyConfig::Manual {
                eviction_interval_secs: 0,
                max_idle_secs: 0,
                assignment_mode: ManualAssignmentMode::MinLoad,
            }),
        ),
        (
            "sticky_override",
            PolicyRegistry::with_override(
                PolicyConfig::RoundRobin,
                RoutingKeyOverrideConfig {
                    enabled: true,
                    assignment_mode: ManualAssignmentMode::MinLoad,
                    ..Default::default()
                },
            ),
        ),
    ];

    for (label, policies) in cases {
        let registry = WorkerRegistry::new();
        registry.set_overload_shed(true);
        let (worker_a, reads) =
            ScriptedOverload::with_counter("grpc://pin-a:1", MODEL, &[true, false, true, false]);
        registry.register(Arc::clone(&worker_a)).unwrap();
        let mut headers = HeaderMap::new();
        headers.insert("x-smg-routing-key", "sess-pin".parse().unwrap());
        let inputs = PlacementInputs {
            headers: Some(&headers),
            ..Default::default()
        };

        let first = select_single(
            &registry,
            &policies,
            MODEL,
            RoutingPool::GrpcPipelineRegular,
            None,
            inputs,
            Stated::nothing,
        )
        .unwrap_or_else(|miss| panic!("{label}: turn 1 pass-2 recovery missed: {miss:?}"));
        assert_eq!(first.url(), "grpc://pin-a:1", "{label}");
        assert_eq!(reads.load(Ordering::Relaxed), 4, "{label}");

        worker_a.increment_load();
        let worker_b = ScriptedOverload::with_sequence("grpc://pin-b:2", &[false]);
        registry.register(worker_b).unwrap();
        let second = select_single(
            &registry,
            &policies,
            MODEL,
            RoutingPool::GrpcPipelineRegular,
            None,
            inputs,
            Stated::nothing,
        )
        .unwrap_or_else(|miss| panic!("{label}: turn 2 missed: {miss:?}"));
        assert_eq!(
            second.url(),
            "grpc://pin-a:1",
            "{label}: pass-2 recovery must pin session to A so turn 2 does not move to idle B"
        );
    }
}

fn prefix_hash_config() -> PolicyConfig {
    PolicyConfig::PrefixHash {
        prefix_token_count: 256,
        load_factor: 1.25,
        balance_abs_threshold: 10,
        cache_boundaries: Vec::new(),
    }
}

fn bucket_config() -> PolicyConfig {
    PolicyConfig::Bucket {
        balance_abs_threshold: 32,
        balance_rel_threshold: 1.1,
        bucket_adjust_interval_secs: 5,
    }
}

#[test]
fn classic_prefiltered_hash_transient_overload_retries_instead_of_declining() {
    for (label, config, text) in [
        ("consistent_hashing", PolicyConfig::ConsistentHashing, None),
        ("prefix_hash", prefix_hash_config(), Some("hello")),
    ] {
        let registry = WorkerRegistry::new();
        let worker = ScriptedOverload::with_sequence("grpc://pass1:1", &[false, true, false]);
        registry.register(worker).unwrap();
        let policies = PolicyRegistry::new(config);
        let pool = candidates(&registry, MODEL, RoutingPool::GrpcPipelineRegular, None);
        let drawn = pool.as_slice();
        let whole = pool.shared().map(|list| NamedList {
            list,
            positions: None,
        });
        let inputs = PlacementInputs {
            text,
            ..Default::default()
        };
        assert_eq!(
            select_pass(&registry, &policies, MODEL, drawn, whole, inputs, false).err(),
            Some(Miss::AvailableNow),
            "{label}: pass 1 must report Miss::AvailableNow instead of Miss::Declined"
        );
    }

    let mut key_headers = HeaderMap::new();
    key_headers.insert("x-smg-routing-key", "sess-12971".parse().unwrap());
    let mut implicit_headers = HeaderMap::new();
    implicit_headers.insert("x-forwarded-for", "10.0.0.1".parse().unwrap());

    struct SingleCase<'a> {
        label: &'static str,
        config: PolicyConfig,
        shedding: bool,
        text: Option<&'static str>,
        headers: Option<&'a HeaderMap>,
        seq: &'static [bool],
        expected_reads: usize,
    }

    let single_cases = [
        SingleCase {
            label: "ch_no_key_shed_off",
            config: PolicyConfig::ConsistentHashing,
            shedding: false,
            text: None,
            headers: None,
            seq: &[false, true, false],
            expected_reads: 6,
        },
        SingleCase {
            label: "ch_no_key_shed_on",
            config: PolicyConfig::ConsistentHashing,
            shedding: true,
            text: None,
            headers: None,
            seq: &[false, true, false],
            expected_reads: 6,
        },
        SingleCase {
            label: "ch_no_key_mid_draw_flip",
            config: PolicyConfig::ConsistentHashing,
            shedding: true,
            text: None,
            headers: None,
            seq: &[false, false, true, false],
            expected_reads: 7,
        },
        SingleCase {
            label: "ch_no_key_pass2_oscillation",
            config: PolicyConfig::ConsistentHashing,
            shedding: true,
            text: None,
            headers: None,
            seq: &[false, true, false, false, true, false],
            expected_reads: 6,
        },
        SingleCase {
            label: "ch_routing_key_shed_on",
            config: PolicyConfig::ConsistentHashing,
            shedding: true,
            text: None,
            headers: Some(&key_headers),
            seq: &[false, true, true, false],
            expected_reads: 6,
        },
        SingleCase {
            label: "ch_implicit_key_shed_off",
            config: PolicyConfig::ConsistentHashing,
            shedding: false,
            text: None,
            headers: Some(&implicit_headers),
            seq: &[false, true, true, false],
            expected_reads: 6,
        },
        SingleCase {
            label: "prefix_hash_text",
            config: prefix_hash_config(),
            shedding: true,
            text: Some("hello"),
            headers: None,
            seq: &[false, true, false],
            expected_reads: 5,
        },
        SingleCase {
            label: "prefix_hash_no_key",
            config: prefix_hash_config(),
            shedding: true,
            text: None,
            headers: None,
            seq: &[false, true, false],
            expected_reads: 5,
        },
        SingleCase {
            label: "prefix_hash_pass2_oscillation",
            config: prefix_hash_config(),
            shedding: true,
            text: Some("hello"),
            headers: None,
            seq: &[false, true, false, false, true, false],
            expected_reads: 6,
        },
    ];

    for SingleCase {
        label,
        config,
        shedding,
        text,
        headers,
        seq,
        expected_reads,
    } in single_cases
    {
        let registry = WorkerRegistry::new();
        registry.set_overload_shed(shedding);
        let (worker, reads) = ScriptedOverload::with_counter("grpc://h:1", MODEL, seq);
        registry.register(worker).unwrap();
        let policies = PolicyRegistry::new(config);
        let inputs = PlacementInputs {
            text,
            headers,
            ..Default::default()
        };
        let placed = select_single(
            &registry,
            &policies,
            MODEL,
            RoutingPool::GrpcPipelineRegular,
            None,
            inputs,
            Stated::nothing,
        )
        .unwrap_or_else(|miss| panic!("{label}: transient flip must recover, got {miss:?}"));
        assert_eq!(placed.url(), "grpc://h:1", "{label}");
        assert_eq!(reads.load(Ordering::Relaxed), expected_reads, "{label}");
    }
}

#[test]
fn classic_bucket_self_filters_and_retries_transient_overload() {
    for (label, seq, expected_reads) in [
        (
            "bucket_no_prefilter_flip",
            &[false, true, false][..],
            1usize,
        ),
        ("bucket_pass1_recovery", &[true, false][..], 3usize),
    ] {
        let registry = WorkerRegistry::new();
        registry.set_overload_shed(true);
        let (worker, reads) = ScriptedOverload::with_counter("grpc://b:1", MODEL, seq);
        registry.register(worker).unwrap();
        let policies = PolicyRegistry::new(bucket_config());
        let placed = select_single(
            &registry,
            &policies,
            MODEL,
            RoutingPool::GrpcPipelineRegular,
            None,
            PlacementInputs {
                text: Some("hello"),
                ..Default::default()
            },
            Stated::nothing,
        )
        .unwrap_or_else(|miss| panic!("{label}: bucket must recover, got {miss:?}"));
        assert_eq!(placed.url(), "grpc://b:1", "{label}");
        assert_eq!(reads.load(Ordering::Relaxed), expected_reads, "{label}");
    }

    let registry = WorkerRegistry::new();
    registry.set_overload_shed(true);
    registry
        .register(ScriptedOverload::with_sequence("grpc://b:1", &[false]))
        .unwrap();
    registry
        .register(ScriptedOverload::with_sequence(
            "grpc://b:2",
            &[false, true, false],
        ))
        .unwrap();
    let policies = PolicyRegistry::new(bucket_config());
    let tried = ["grpc://b:1".to_string()];
    let placed = select_single(
        &registry,
        &policies,
        MODEL,
        RoutingPool::GrpcPipelineRegular,
        None,
        PlacementInputs {
            text: Some("hello"),
            tried: &tried,
            ..Default::default()
        },
        Stated::nothing,
    )
    .expect("bucket_untried_recovery: untried worker recovery must succeed");
    assert_eq!(placed.url(), "grpc://b:2", "bucket_untried_recovery");
}

#[test]
fn classic_sticky_override_over_hash_and_bucket_retries_transient_overload() {
    let mut headers = HeaderMap::new();
    headers.insert("x-smg-routing-key", "sess-sticky-12971".parse().unwrap());

    struct StickyCase {
        label: &'static str,
        config: PolicyConfig,
        mode: ManualAssignmentMode,
        seq: &'static [bool],
        expected_reads: usize,
    }

    let cases = [
        StickyCase {
            label: "prefix_hash_sticky_min_load",
            config: prefix_hash_config(),
            mode: ManualAssignmentMode::MinLoad,
            seq: &[false, true, false],
            expected_reads: 5,
        },
        StickyCase {
            label: "prefix_hash_sticky_delegate",
            config: prefix_hash_config(),
            mode: ManualAssignmentMode::Delegate,
            seq: &[false, false, true, false],
            expected_reads: 7,
        },
        StickyCase {
            label: "bucket_sticky_no_prefilter_flip",
            config: bucket_config(),
            mode: ManualAssignmentMode::MinLoad,
            seq: &[false, true, false],
            expected_reads: 1,
        },
        StickyCase {
            label: "bucket_sticky_pass1_recovery",
            config: bucket_config(),
            mode: ManualAssignmentMode::MinLoad,
            seq: &[true, false],
            expected_reads: 3,
        },
    ];

    for StickyCase {
        label,
        config,
        mode,
        seq,
        expected_reads,
    } in cases
    {
        let registry = WorkerRegistry::new();
        registry.set_overload_shed(true);
        let (worker_a, reads) = ScriptedOverload::with_counter("grpc://sa:1", MODEL, seq);
        registry.register(Arc::clone(&worker_a)).unwrap();
        let policies = PolicyRegistry::with_override(
            config,
            RoutingKeyOverrideConfig {
                enabled: true,
                assignment_mode: mode,
                ..Default::default()
            },
        );
        let inputs = PlacementInputs {
            text: Some("hello"),
            headers: Some(&headers),
            ..Default::default()
        };
        let first = select_single(
            &registry,
            &policies,
            MODEL,
            RoutingPool::GrpcPipelineRegular,
            None,
            inputs,
            Stated::nothing,
        )
        .unwrap_or_else(|miss| panic!("{label}: turn 1 must recover, got {miss:?}"));
        assert_eq!(first.url(), "grpc://sa:1", "{label}");
        assert_eq!(reads.load(Ordering::Relaxed), expected_reads, "{label}");

        worker_a.increment_load();
        registry
            .register(ScriptedOverload::with_sequence("grpc://sb:2", &[false]))
            .unwrap();
        let second = select_single(
            &registry,
            &policies,
            MODEL,
            RoutingPool::GrpcPipelineRegular,
            None,
            inputs,
            Stated::nothing,
        )
        .unwrap_or_else(|miss| panic!("{label}: turn 2 missed: {miss:?}"));
        assert_eq!(
            second.url(),
            "grpc://sa:1",
            "{label}: recovered turn 1 must pin the routing key to worker A"
        );
    }
}

#[test]
fn classic_in_range_strict_target_recovers_same_worker_and_never_shifts() {
    let ch = PolicyRegistry::new(PolicyConfig::ConsistentHashing);
    let mut target0 = HeaderMap::new();
    target0.insert("x-smg-target-worker", "0".parse().unwrap());
    let mut target1 = HeaderMap::new();
    target1.insert("x-smg-target-worker", "1".parse().unwrap());

    for (label, target, seq0, seq1) in [
        (
            "target0_stays_out_never_shifts_to_t1",
            &target0,
            &[false, true, true][..],
            &[false][..],
        ),
        (
            "target1_stays_out_declines_symmetrically",
            &target1,
            &[false][..],
            &[false, true, true][..],
        ),
    ] {
        let registry = WorkerRegistry::new();
        registry.set_overload_shed(true);
        registry
            .register(ScriptedOverload::with_sequence("grpc://t:0", seq0))
            .unwrap();
        registry
            .register(ScriptedOverload::with_sequence("grpc://t:1", seq1))
            .unwrap();
        let miss = match select_single(
            &registry,
            &ch,
            MODEL,
            RoutingPool::GrpcPipelineRegular,
            None,
            PlacementInputs {
                headers: Some(target),
                ..Default::default()
            },
            Stated::nothing,
        ) {
            Err(miss) => miss,
            Ok(placed) => panic!(
                "{label}: unavailable targeted worker must decline instead of shifting to {}",
                placed.url()
            ),
        };
        let failure = single_failure(
            &registry,
            MODEL,
            RoutingPool::GrpcPipelineRegular,
            None,
            miss,
        );
        assert!(
            matches!(failure, PlacementFailure::Unavailable),
            "{label}: expected Unavailable, got {failure:?}"
        );
    }

    let registry = WorkerRegistry::new();
    registry.set_overload_shed(true);
    let (worker, reads) =
        ScriptedOverload::with_counter("grpc://t:0", MODEL, &[false, true, false]);
    registry.register(worker).unwrap();
    let placed = select_single(
        &registry,
        &ch,
        MODEL,
        RoutingPool::GrpcPipelineRegular,
        None,
        PlacementInputs {
            headers: Some(&target0),
            ..Default::default()
        },
        Stated::nothing,
    )
    .expect("target0_single_recover: target 0 must recover on live re-check");
    assert_eq!(placed.url(), "grpc://t:0", "target0_single_recover");
    assert_eq!(reads.load(Ordering::Relaxed), 3, "target0_single_recover");

    let registry = WorkerRegistry::new();
    registry.set_overload_shed(true);
    registry
        .register(ScriptedOverload::with_sequence("grpc://t:0", &[false]))
        .unwrap();
    registry
        .register(ScriptedOverload::with_sequence(
            "grpc://t:1",
            &[false, true, false],
        ))
        .unwrap();
    let placed = select_single(
        &registry,
        &ch,
        MODEL,
        RoutingPool::GrpcPipelineRegular,
        None,
        PlacementInputs {
            headers: Some(&target1),
            ..Default::default()
        },
        Stated::nothing,
    )
    .expect("target1_transient_recover: target 1 must recover same worker");
    assert_eq!(placed.url(), "grpc://t:1", "target1_transient_recover");

    let registry = WorkerRegistry::new();
    registry.set_overload_shed(false);
    registry
        .register(ScriptedOverload::with_sequence(
            "grpc://t:0",
            &[false, true, true],
        ))
        .unwrap();
    let placed = select_single(
        &registry,
        &ch,
        MODEL,
        RoutingPool::GrpcPipelineRegular,
        None,
        PlacementInputs {
            headers: Some(&target0),
            ..Default::default()
        },
        Stated::nothing,
    )
    .expect("target0_all_vetoed_steer: all-vetoed pool with shedding off must steer");
    assert_eq!(placed.url(), "grpc://t:0", "target0_all_vetoed_steer");

    let registry = WorkerRegistry::new();
    registry.set_overload_shed(false);
    let (worker, reads) =
        ScriptedOverload::with_counter("grpc://t:0", MODEL, &[false, true, true, false]);
    registry.register(worker).unwrap();
    let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();
    let placed = metrics::with_local_recorder(&recorder, || {
        select_single(
            &registry,
            &ch,
            MODEL,
            RoutingPool::GrpcPipelineRegular,
            None,
            PlacementInputs {
                headers: Some(&target0),
                ..Default::default()
            },
            Stated::nothing,
        )
    })
    .expect("target0_shed_off_veto_read_steer: must steer on [false, true, true, false]");
    assert_eq!(
        placed.url(),
        "grpc://t:0",
        "target0_shed_off_veto_read_steer"
    );
    assert_eq!(
        reads.load(Ordering::Relaxed),
        3,
        "target0_shed_off_veto_read_steer"
    );
    assert_eq!(
        overload_fallbacks(&handle.render()),
        1,
        "target0_shed_off_veto_read_steer: sustained veto with shedding off must steer via overload fallback"
    );

    let registry = WorkerRegistry::new();
    registry.set_overload_shed(false);
    let (worker, reads) =
        ScriptedOverload::with_counter("grpc://t:0", MODEL, &[false, true, false]);
    registry.register(worker).unwrap();
    let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();
    let placed = metrics::with_local_recorder(&recorder, || {
        select_single(
            &registry,
            &ch,
            MODEL,
            RoutingPool::GrpcPipelineRegular,
            None,
            PlacementInputs {
                headers: Some(&target0),
                ..Default::default()
            },
            Stated::nothing,
        )
    })
    .expect("target0_shed_off_three_read_recovery: must recover target 0 directly");
    assert_eq!(
        placed.url(),
        "grpc://t:0",
        "target0_shed_off_three_read_recovery"
    );
    assert_eq!(
        reads.load(Ordering::Relaxed),
        3,
        "target0_shed_off_three_read_recovery"
    );
    assert_eq!(
        overload_fallbacks(&handle.render()),
        0,
        "target0_shed_off_three_read_recovery: recovered target must not count as overload fallback"
    );

    let registry = WorkerRegistry::new();
    registry.set_overload_shed(true);
    registry
        .register(ScriptedOverload::with_sequence(
            "grpc://t:0",
            &[false, true, true],
        ))
        .unwrap();
    registry
        .register(ScriptedOverload::with_sequence(
            "grpc://t:1",
            &[false, false, true],
        ))
        .unwrap();
    let miss = match select_single(
        &registry,
        &ch,
        MODEL,
        RoutingPool::GrpcPipelineRegular,
        None,
        PlacementInputs {
            headers: Some(&target0),
            ..Default::default()
        },
        Stated::nothing,
    ) {
        Err(miss) => miss,
        Ok(placed) => panic!(
            "target0_stays_out_no_trailing_shed: must decline instead of shifting to {}",
            placed.url()
        ),
    };
    let failure = single_failure(
        &registry,
        MODEL,
        RoutingPool::GrpcPipelineRegular,
        None,
        miss,
    );
    assert!(
        matches!(failure, PlacementFailure::Unavailable),
        "target0_stays_out_no_trailing_shed: expected Unavailable, got {failure:?}"
    );
}

#[test]
fn classic_prefiltered_hash_retry_falls_back_to_healthy_tried_worker() {
    let ch = PolicyRegistry::new(PolicyConfig::ConsistentHashing);
    let registry = WorkerRegistry::new();
    registry.set_overload_shed(true);
    registry
        .register(ScriptedOverload::with_sequence("grpc://tried:1", &[false]))
        .unwrap();
    registry
        .register(ScriptedOverload::with_sequence(
            "grpc://untried:2",
            &[false, false, true, true],
        ))
        .unwrap();
    let tried = ["grpc://tried:1".to_string()];
    let placed = select_single(
        &registry,
        &ch,
        MODEL,
        RoutingPool::GrpcPipelineRegular,
        None,
        PlacementInputs {
            tried: &tried,
            ..Default::default()
        },
        Stated::nothing,
    )
    .expect("retry_tried_fallback: must fall back to healthy tried worker");
    assert_eq!(placed.url(), "grpc://tried:1", "retry_tried_fallback");
}

#[test]
fn classic_hash_recovery_respects_live_status_under_delayed_publish() {
    let mut key_headers = HeaderMap::new();
    key_headers.insert("x-smg-routing-key", "sess-drain".parse().unwrap());
    let mut target0 = HeaderMap::new();
    target0.insert("x-smg-target-worker", "0".parse().unwrap());

    let draining_single_cases = [
        (
            "ch_no_key_draining",
            PolicyRegistry::new(PolicyConfig::ConsistentHashing),
            None,
            None,
        ),
        (
            "ch_routing_key_draining",
            PolicyRegistry::new(PolicyConfig::ConsistentHashing),
            None,
            Some(&key_headers),
        ),
        (
            "ch_target0_draining",
            PolicyRegistry::new(PolicyConfig::ConsistentHashing),
            None,
            Some(&target0),
        ),
        (
            "prefix_hash_text_draining",
            PolicyRegistry::new(prefix_hash_config()),
            Some("hello"),
            None,
        ),
        (
            "prefix_hash_no_key_draining",
            PolicyRegistry::new(prefix_hash_config()),
            None,
            None,
        ),
        (
            "prefix_hash_sticky_delegate_draining",
            PolicyRegistry::with_override(
                prefix_hash_config(),
                RoutingKeyOverrideConfig {
                    enabled: true,
                    assignment_mode: ManualAssignmentMode::Delegate,
                    ..Default::default()
                },
            ),
            Some("hello"),
            Some(&key_headers),
        ),
    ];

    for (label, policies, text, headers) in draining_single_cases {
        let registry = WorkerRegistry::new();
        registry.set_overload_shed(true);
        registry
            .register(ScriptedOverload::delayed_publish(
                "grpc://drain:1",
                WorkerStatus::Draining,
                false,
                None,
            ))
            .unwrap();
        let miss = match select_single(
            &registry,
            &policies,
            MODEL,
            RoutingPool::GrpcPipelineRegular,
            None,
            PlacementInputs {
                text,
                headers,
                ..Default::default()
            },
            Stated::nothing,
        ) {
            Err(miss) => miss,
            Ok(placed) => panic!(
                "{label}: must never select a live-draining worker, got {}",
                placed.url()
            ),
        };
        let failure = single_failure(
            &registry,
            MODEL,
            RoutingPool::GrpcPipelineRegular,
            None,
            miss,
        );
        assert!(
            matches!(failure, PlacementFailure::Unavailable),
            "{label}: expected Unavailable for draining worker, got {failure:?}"
        );
    }

    for (label, config, text) in [
        (
            "ch_tried_fallback_over_draining_untried",
            PolicyConfig::ConsistentHashing,
            None,
        ),
        (
            "prefix_hash_tried_fallback_over_draining_untried",
            prefix_hash_config(),
            Some("hello"),
        ),
    ] {
        let registry = WorkerRegistry::new();
        registry.set_overload_shed(true);
        registry
            .register(ScriptedOverload::with_sequence("grpc://tried:1", &[false]))
            .unwrap();
        registry
            .register(ScriptedOverload::delayed_publish(
                "grpc://drain:2",
                WorkerStatus::Draining,
                false,
                None,
            ))
            .unwrap();
        let policies = PolicyRegistry::new(config);
        let tried = ["grpc://tried:1".to_string()];
        let placed = select_single(
            &registry,
            &policies,
            MODEL,
            RoutingPool::GrpcPipelineRegular,
            None,
            PlacementInputs {
                text,
                tried: &tried,
                ..Default::default()
            },
            Stated::nothing,
        )
        .unwrap_or_else(|miss| panic!("{label}: must recover tried healthy worker, got {miss:?}"));
        assert_eq!(placed.url(), "grpc://tried:1", "{label}");
    }

    let registry = WorkerRegistry::new();
    registry.set_overload_shed(true);
    registry
        .register(ScriptedOverload::with_sequence("grpc://tried:1", &[false]))
        .unwrap();
    registry
        .register(ScriptedOverload::delayed_publish(
            "grpc://drain:2",
            WorkerStatus::Draining,
            false,
            None,
        ))
        .unwrap();
    registry
        .register(ScriptedOverload::with_sequence(
            "grpc://untried:3",
            &[true, true, false],
        ))
        .unwrap();
    let ch = PolicyRegistry::new(PolicyConfig::ConsistentHashing);
    let tried = ["grpc://tried:1".to_string()];
    let placed = select_single(
        &registry,
        &ch,
        MODEL,
        RoutingPool::GrpcPipelineRegular,
        None,
        PlacementInputs {
            tried: &tried,
            ..Default::default()
        },
        Stated::nothing,
    )
    .expect("live_pool_prefers_untried_over_tried_while_skipping_draining");
    assert_eq!(
        placed.url(),
        "grpc://untried:3",
        "live_pool_prefers_untried_over_tried_while_skipping_draining"
    );

    for (label, config, text, headers) in [
        (
            "ch_no_key_delayed_overload",
            PolicyConfig::ConsistentHashing,
            None,
            None,
        ),
        (
            "ch_target0_delayed_overload",
            PolicyConfig::ConsistentHashing,
            None,
            Some(&target0),
        ),
        (
            "prefix_hash_delayed_overload",
            prefix_hash_config(),
            Some("hello"),
            None,
        ),
    ] {
        let registry = WorkerRegistry::new();
        registry.set_overload_shed(true);
        registry
            .register(ScriptedOverload::delayed_publish(
                "grpc://over:1",
                WorkerStatus::Ready,
                true,
                None,
            ))
            .unwrap();
        let policies = PolicyRegistry::new(config);
        let miss = match select_single(
            &registry,
            &policies,
            MODEL,
            RoutingPool::GrpcPipelineRegular,
            None,
            PlacementInputs {
                text,
                headers,
                ..Default::default()
            },
            Stated::nothing,
        ) {
            Err(miss) => miss,
            Ok(placed) => panic!(
                "{label}: delayed-publish overload must shed, got {}",
                placed.url()
            ),
        };
        let failure = single_failure(
            &registry,
            MODEL,
            RoutingPool::GrpcPipelineRegular,
            None,
            miss,
        );
        assert!(
            matches!(failure, PlacementFailure::AllOverloaded(_)),
            "{label}: expected AllOverloaded, got {failure:?}"
        );
    }

    let registry = WorkerRegistry::new();
    registry.set_overload_shed(true);
    registry
        .register(ScriptedOverload::with_sequence("grpc://tried:1", &[false]))
        .unwrap();
    registry
        .register(ScriptedOverload::delayed_publish(
            "grpc://stall:2",
            WorkerStatus::Ready,
            false,
            Some(StallReason::Wedged),
        ))
        .unwrap();
    let placed = select_single(
        &registry,
        &ch,
        MODEL,
        RoutingPool::GrpcPipelineRegular,
        None,
        PlacementInputs {
            tried: &tried,
            ..Default::default()
        },
        Stated::nothing,
    )
    .expect("delayed_stall_falls_back_to_tried_healthy");
    assert_eq!(
        placed.url(),
        "grpc://tried:1",
        "delayed_stall_falls_back_to_tried_healthy"
    );
}

#[test]
fn classic_genuine_policy_declines_remain_declined_without_retry() {
    let ch = PolicyRegistry::new(PolicyConfig::ConsistentHashing);
    for target in ["1", "invalid"] {
        let registry = WorkerRegistry::new();
        registry.set_overload_shed(true);
        let (worker, reads) =
            ScriptedOverload::with_counter("grpc://decl:1", MODEL, &[false, true, false]);
        registry.register(worker).unwrap();
        let mut headers = HeaderMap::new();
        headers.insert("x-smg-target-worker", target.parse().unwrap());
        let inputs = PlacementInputs {
            headers: Some(&headers),
            ..Default::default()
        };
        let pool = candidates(&registry, MODEL, RoutingPool::GrpcPipelineRegular, None);
        let drawn = pool.as_slice();
        let whole = pool.shared().map(|list| NamedList {
            list,
            positions: None,
        });
        assert_eq!(
            select_pass(&registry, &ch, MODEL, drawn, whole, inputs, false).err(),
            Some(Miss::TargetDeclined),
            "target {target}: must remain Miss::TargetDeclined"
        );
        assert_eq!(reads.load(Ordering::Relaxed), 1, "target {target}");

        let registry = WorkerRegistry::new();
        registry.set_overload_shed(true);
        let (worker, reads) =
            ScriptedOverload::with_counter("grpc://decl:2", MODEL, &[false, true, false]);
        registry.register(worker).unwrap();
        let miss = select_single(
            &registry,
            &ch,
            MODEL,
            RoutingPool::GrpcPipelineRegular,
            None,
            inputs,
            Stated::nothing,
        )
        .expect_err("invalid or out-of-range target must decline");
        assert!(matches!(
            single_failure(
                &registry,
                MODEL,
                RoutingPool::GrpcPipelineRegular,
                None,
                miss
            ),
            PlacementFailure::Unavailable
        ));
        assert_eq!(reads.load(Ordering::Relaxed), 1, "target {target}");
    }

    let registry = WorkerRegistry::new();
    registry
        .register(ScriptedOverload::with_sequence("grpc://decl:3", &[false]))
        .unwrap();
    let declining = PolicyRegistry::for_engine(
        PolicyConfig::ConsistentHashing,
        RoutingKeyOverrideConfig::default(),
    );
    let pool = candidates(&registry, MODEL, RoutingPool::GrpcPipelineRegular, None);
    let drawn = pool.as_slice();
    let whole = pool.shared().map(|list| NamedList {
        list,
        positions: None,
    });
    assert_eq!(
        select_pass(
            &registry,
            &declining,
            MODEL,
            drawn,
            whole,
            PlacementInputs::default(),
            false,
        )
        .err(),
        Some(Miss::Declined)
    );
    assert_eq!(declining.classic_made_or_asked(), 1);

    let declining = PolicyRegistry::for_engine(
        PolicyConfig::ConsistentHashing,
        RoutingKeyOverrideConfig::default(),
    );
    let miss = select_single(
        &registry,
        &declining,
        MODEL,
        RoutingPool::GrpcPipelineRegular,
        None,
        PlacementInputs::default(),
        Stated::nothing,
    )
    .expect_err("a genuinely declining policy must not select");
    assert!(matches!(
        single_failure(
            &registry,
            MODEL,
            RoutingPool::GrpcPipelineRegular,
            None,
            miss
        ),
        PlacementFailure::Unavailable
    ));
    assert_eq!(
        declining.classic_made_or_asked(),
        1,
        "a genuine policy decline must not retry"
    );

    for (label, shedding, overloaded, stall) in [
        (
            "delayed_stalled_shed_off",
            false,
            false,
            Some(StallReason::Wedged),
        ),
        (
            "delayed_stalled_shed_on",
            true,
            false,
            Some(StallReason::Wedged),
        ),
        ("delayed_overloaded_shed_off", false, true, None),
    ] {
        let registry = WorkerRegistry::new();
        registry.set_overload_shed(shedding);
        registry
            .register(ScriptedOverload::delayed_publish(
                "grpc://decl-delayed:1",
                WorkerStatus::Ready,
                overloaded,
                stall,
            ))
            .unwrap();
        let declining = PolicyRegistry::for_engine(
            PolicyConfig::ConsistentHashing,
            RoutingKeyOverrideConfig::default(),
        );
        let pool = candidates(&registry, MODEL, RoutingPool::GrpcPipelineRegular, None);
        let drawn = pool.as_slice();
        let whole = pool.shared().map(|list| NamedList {
            list,
            positions: None,
        });
        assert_eq!(
            select_pass(
                &registry,
                &declining,
                MODEL,
                drawn,
                whole,
                PlacementInputs::default(),
                false,
            )
            .err(),
            Some(Miss::Declined),
            "{label}: genuine policy refusal must return Miss::Declined"
        );
        assert_eq!(declining.classic_made_or_asked(), 1, "{label}");

        let declining = PolicyRegistry::for_engine(
            PolicyConfig::ConsistentHashing,
            RoutingKeyOverrideConfig::default(),
        );
        let miss = match select_single(
            &registry,
            &declining,
            MODEL,
            RoutingPool::GrpcPipelineRegular,
            None,
            PlacementInputs::default(),
            Stated::nothing,
        ) {
            Err(miss) => miss,
            Ok(placed) => panic!(
                "{label}: genuine policy refusal must not dispatch {}",
                placed.url()
            ),
        };
        let failure = single_failure(
            &registry,
            MODEL,
            RoutingPool::GrpcPipelineRegular,
            None,
            miss,
        );
        assert!(
            matches!(failure, PlacementFailure::Unavailable),
            "{label}: expected Unavailable, got {failure:?}"
        );
        assert_eq!(declining.classic_made_or_asked(), 1, "{label}");
    }
}

#[test]
fn classic_pd_records_prefill_and_decode_selections_across_veto_fallbacks() {
    struct PairCase {
        label: &'static str,
        prefill: Arc<dyn LoadBalancingPolicy>,
        decode: Arc<dyn LoadBalancingPolicy>,
    }
    let cases = [
        PairCase {
            label: "cache_aware/least_load",
            prefill: Arc::new(CacheAwarePolicy::new()),
            decode: Arc::new(LeastLoadPolicy::new()),
        },
        PairCase {
            label: "round_robin/round_robin",
            prefill: Arc::new(RoundRobinPolicy::new()),
            decode: Arc::new(RoundRobinPolicy::new()),
        },
    ];
    let states = [
        ("healthy", &[][..], &[][..], 0_u64, 0_u64),
        (
            "decode_overloaded",
            &["grpc://d:1", "grpc://d:2"][..],
            &[][..],
            1,
            0,
        ),
        (
            "prefill_overloaded",
            &["grpc://p:1", "grpc://p:2"][..],
            &[][..],
            1,
            0,
        ),
        (
            "both_overloaded",
            &["grpc://p:1", "grpc://p:2", "grpc://d:1", "grpc://d:2"][..],
            &[][..],
            1,
            0,
        ),
        (
            "prefill_stalled",
            &[][..],
            &["grpc://p:1", "grpc://p:2"][..],
            0,
            1,
        ),
        (
            "decode_stalled",
            &[][..],
            &["grpc://d:1", "grpc://d:2"][..],
            0,
            1,
        ),
    ];

    for PairCase {
        label,
        prefill: prefill_policy,
        decode: decode_policy,
    } in &cases
    {
        let expected_pair = BTreeMap::from([
            (
                ("prefill".to_owned(), prefill_policy.name().to_owned()),
                1_u64,
            ),
            (
                ("decode".to_owned(), decode_policy.name().to_owned()),
                1_u64,
            ),
        ]);
        let expected_twice = BTreeMap::from([
            (
                ("prefill".to_owned(), prefill_policy.name().to_owned()),
                2_u64,
            ),
            (
                ("decode".to_owned(), decode_policy.name().to_owned()),
                2_u64,
            ),
        ]);

        for (state, overloaded, stalled, expected_over, expected_live) in states {
            let registry = pd_registry(&[
                ("grpc://p:1", WorkerType::Prefill, Some("NixlConnector")),
                ("grpc://p:2", WorkerType::Prefill, Some("NixlConnector")),
                ("grpc://d:1", WorkerType::Decode, Some("NixlConnector")),
                ("grpc://d:2", WorkerType::Decode, Some("NixlConnector")),
            ]);
            for url in overloaded {
                let worker = registry.get_by_url(url).expect("registered");
                registry.set_worker_overloaded(&worker, true);
            }
            for url in stalled {
                let worker = registry.get_by_url(url).expect("registered");
                worker.set_stall(Some(StallReason::Wedged));
            }
            let policies = PolicyRegistry::new(PolicyConfig::RoundRobin);
            policies.set_prefill_policy(Arc::clone(prefill_policy));
            policies.set_decode_policy(Arc::clone(decode_policy));
            assert!(policies.engine().is_none(), "classic PD mode");

            let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
            let handle = recorder.handle();
            metrics::with_local_recorder(&recorder, || {
                pair_from(&registry, &policies)
                    .unwrap_or_else(|err| panic!("{label}/{state}: {err:?}"));
            });
            let first = handle.render();
            assert_eq!(
                selections_by_side(&first),
                expected_pair,
                "{label}/{state}: first request must count prefill=1 and decode=1:\n{first}"
            );
            assert_eq!(
                overload_fallbacks(&first),
                expected_over,
                "{label}/{state}: overload fallback count"
            );
            assert_eq!(
                liveness_fallbacks(&first),
                expected_live,
                "{label}/{state}: liveness fallback count"
            );

            metrics::with_local_recorder(&recorder, || {
                pair_from(&registry, &policies)
                    .unwrap_or_else(|err| panic!("{label}/{state} second: {err:?}"));
            });
            let second = handle.render();
            assert_eq!(
                selections_by_side(&second),
                expected_twice,
                "{label}/{state}: two requests must count prefill=2 and decode=2:\n{second}"
            );
        }
    }
}

#[test]
fn classic_pd_records_no_selection_when_overload_shed_or_prefill_capacity_refuses() {
    let registry = pd_registry(&[
        ("grpc://p:1", WorkerType::Prefill, Some("NixlConnector")),
        ("grpc://d:1", WorkerType::Decode, Some("NixlConnector")),
    ]);
    let policies = PolicyRegistry::new(PolicyConfig::RoundRobin);
    let prefill = registry.get_by_url("grpc://p:1").expect("registered");
    let decode = registry.get_by_url("grpc://d:1").expect("registered");

    registry.set_overload_shed(true);
    registry.set_worker_overloaded(&decode, true);
    let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();
    let err = metrics::with_local_recorder(&recorder, || pair_from(&registry, &policies))
        .err()
        .expect("shedding refuses an all-overloaded decode pool");
    assert!(matches!(err.verdict, PlacementFailure::AllOverloaded(_)));
    assert_eq!(selections_by_side(&handle.render()), BTreeMap::new());

    registry.set_overload_shed(false);
    registry.set_worker_overloaded(&prefill, true);
    prefill.increment_load();
    let admission = PrefillAdmission::new(1, 0, Duration::ZERO);
    let runtime = tokio::runtime::Builder::new_current_thread()
        .build()
        .expect("a runtime");
    let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();
    let admit = || {
        let pairs = pairs_of(&registry, &policies);
        let asked = admission.admit(
            None,
            |limit: &PrefillSelectionContext<'_>| match select_pair(
                &registry,
                &policies,
                MODEL,
                &pairs,
                None,
                Some(limit),
                PlacementInputs::default(),
                Stated::nothing,
                None,
            ) {
                Ok(pair) => limit.select(Arc::clone(pair.prefill.worker()), ()),
                Err(failure) if matches!(failure.verdict, PlacementFailure::PrefillAtCapacity) => {
                    PrefillAdmissionAttempt::AtCapacity
                }
                Err(_) => PrefillAdmissionAttempt::Unavailable,
            },
        );
        runtime.block_on(asked)
    };
    assert_eq!(
        metrics::with_local_recorder(&recorder, admit).err(),
        Some(PrefillAdmissionRejection::QueueFull),
        "full prefill must be refused with QueueFull"
    );
    assert_eq!(selections_by_side(&handle.render()), BTreeMap::new());

    prefill.decrement_load();
    assert!(
        metrics::with_local_recorder(&recorder, admit).is_ok(),
        "freeing the prefill slot must admit the pair"
    );
    assert_eq!(
        selections_by_side(&handle.render()),
        BTreeMap::from([
            (("prefill".to_owned(), "round_robin".to_owned()), 1),
            (("decode".to_owned(), "round_robin".to_owned()), 1),
        ])
    );
}

#[test]
fn classic_pd_matches_grand_central_selection_counts_under_decode_and_prefill_overload() {
    for (state, overloaded) in [
        ("healthy", &[][..]),
        ("decode_overloaded", &["grpc://d:1", "grpc://d:2"][..]),
        ("prefill_overloaded", &["grpc://p:1", "grpc://p:2"][..]),
        (
            "both_overloaded",
            &["grpc://p:1", "grpc://p:2", "grpc://d:1", "grpc://d:2"][..],
        ),
    ] {
        let run = |grand_central: bool| {
            let registry = pd_registry(&[
                ("grpc://p:1", WorkerType::Prefill, Some("NixlConnector")),
                ("grpc://p:2", WorkerType::Prefill, Some("NixlConnector")),
                ("grpc://d:1", WorkerType::Decode, Some("NixlConnector")),
                ("grpc://d:2", WorkerType::Decode, Some("NixlConnector")),
            ]);
            for url in overloaded {
                let worker = registry.get_by_url(url).expect("registered");
                registry.set_worker_overloaded(&worker, true);
            }
            let policies = PolicyRegistry::new(PolicyConfig::RoundRobin);
            if grand_central {
                let document =
                    PolicySpec::pair_presets("round_robin", "round_robin").expect("presets");
                engine_on(&policies, AppliedSpec::validate(&document).expect("valid"));
            }
            let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
            let handle = recorder.handle();
            metrics::with_local_recorder(&recorder, || {
                pair_from(&registry, &policies).expect("pair placed");
            });
            selections_by_side(&handle.render())
        };
        let classic = run(false);
        let engine = run(true);
        assert_eq!(
            classic, engine,
            "{state}: classic and grand central must record identical selection counts"
        );
    }
}

#[tokio::test]
async fn a_sole_worker_in_a_transport_cooldown_still_takes_requests() {
    use smg_worker::health::liveness::on_request_transport_failure;

    let document = PolicySpec::preset("round_robin").expect("a stock preset");
    let engine = supplied_with(&document, false);
    engine_on(&engine, AppliedSpec::validate(&document).expect("valid"));
    // Consistent hashing misses on the live facts, round robin on the published state.
    for (name, policies) in [
        ("engine", engine),
        ("published", PolicyRegistry::new(PolicyConfig::RoundRobin)),
        ("live", PolicyRegistry::new(PolicyConfig::ConsistentHashing)),
    ] {
        let (registry, workers) = fleet(1);
        on_request_transport_failure(&workers[0], "connection lost");
        assert!(!workers[0].is_available());
        let placed = pick(&registry, &policies, PlacementInputs::default());
        assert_eq!(placed.url(), workers[0].url(), "{name}");
    }
}

#[tokio::test]
async fn a_pd_pool_in_transport_cooldown_still_forms_a_pair_and_prefers_overloaded_healthy() {
    use smg_worker::health::liveness::on_request_transport_failure;

    for grand_central in [false, true] {
        let policies = PolicyRegistry::new(PolicyConfig::RoundRobin);
        if grand_central {
            let document = PolicySpec::pair_presets("round_robin", "round_robin").expect("presets");
            engine_on(&policies, AppliedSpec::validate(&document).expect("valid"));
        }

        // All prefill workers in cooldown still form a pair.
        let registry = pd_registry(&[
            ("grpc://p:1", WorkerType::Prefill, Some("NixlConnector")),
            ("grpc://d:1", WorkerType::Decode, Some("NixlConnector")),
        ]);
        let prefill = registry.get_by_url("grpc://p:1").expect("prefill");
        on_request_transport_failure(&prefill, "connection lost");
        assert!(!prefill.is_available());
        let pair = pair_from(&registry, &policies).expect("pair placed when all prefills cool");
        assert_eq!(pair.prefill.worker().url(), "grpc://p:1");

        // An overloaded healthy prefill is preferred over one in transport cooldown.
        let registry = pd_registry(&[
            ("grpc://p:1", WorkerType::Prefill, Some("NixlConnector")),
            ("grpc://p:2", WorkerType::Prefill, Some("NixlConnector")),
            ("grpc://d:1", WorkerType::Decode, Some("NixlConnector")),
        ]);
        let cooling = registry.get_by_url("grpc://p:1").expect("cooling");
        let overloaded = registry.get_by_url("grpc://p:2").expect("overloaded");
        on_request_transport_failure(&cooling, "connection lost");
        registry.set_worker_overloaded(&cooling, true);
        registry.set_worker_overloaded(&overloaded, true);
        let pair = pair_from(&registry, &policies).expect("pair placed");
        assert_eq!(
            pair.prefill.worker().url(),
            "grpc://p:2",
            "grand_central={grand_central}: overloaded healthy beats cooling"
        );
    }
}

#[test]
fn load_limit_veto_lift_records_overload_fallback_metric_and_respects_shed() {
    use smg_grand_central::document::Admission;

    let make_doc = |shed: bool, limit: u64| {
        let mut document = PolicySpec::preset("round_robin").expect("preset");
        let admission: Admission = serde_json::from_value(serde_json::json!({
            "load_limits": { "single": [{ "limit": limit, "metrics": [{ "name": "sent.requests" }] }] }
        }))
        .expect("admission");
        document.admissions.insert("batch".to_owned(), admission);
        document.bindings[0].admission = Some("batch".to_owned());
        document.bindings[0]
            .overload
            .get_or_insert_default()
            .shed_when_all_vetoed = shed;
        document
    };

    let (registry, workers) = fleet(2);
    let doc = make_doc(false, 4);
    let policies = supplied_with(&doc, false);
    engine_on(&policies, AppliedSpec::validate(&doc).expect("valid"));
    let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();

    registry.set_worker_overloaded(&workers[0], true);
    let placed = metrics::with_local_recorder(&recorder, || {
        pick(&registry, &policies, PlacementInputs::default())
    });
    assert!(workers.iter().any(|w| w.url() == placed.url()));
    assert_eq!(
        overload_fallbacks(&handle.render()),
        0,
        "mixed pool with a non-overloaded ready worker must not count fallback"
    );

    registry.set_worker_overloaded(&workers[1], true);
    let placed = metrics::with_local_recorder(&recorder, || {
        pick(&registry, &policies, PlacementInputs::default())
    });
    assert!(workers.iter().any(|w| w.url() == placed.url()));
    assert_eq!(
        overload_fallbacks(&handle.render()),
        1,
        "all ready workers vetoed under load limits must increment overload fallback"
    );

    let (shed_reg, shed_workers) = fleet(1);
    let shed_doc = make_doc(true, 1);
    let shed_policies = supplied_with(&shed_doc, false);
    engine_on(
        &shed_policies,
        AppliedSpec::validate(&shed_doc).expect("valid"),
    );
    let shed_rec = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
    let shed_handle = shed_rec.handle();
    shed_reg.set_worker_overloaded(&shed_workers[0], true);
    let held = metrics::with_local_recorder(&shed_rec, || {
        select_single(
            &shed_reg,
            &shed_policies,
            MODEL,
            RoutingPool::HttpRegular,
            None,
            PlacementInputs::default(),
            Stated::nothing,
        )
    })
    .expect("load limit under ceiling admits without counting fallback");
    let guard = held.guard(None);
    assert_eq!(overload_fallbacks(&shed_handle.render()), 0);
    let full = metrics::with_local_recorder(&shed_rec, || {
        select_single(
            &shed_reg,
            &shed_policies,
            MODEL,
            RoutingPool::HttpRegular,
            None,
            PlacementInputs::default(),
            Stated::nothing,
        )
    });
    assert!(
        matches!(full, Err(SingleMiss::Unnamed(Some(ref r))) if matches!(**r, Unnamed::Overloaded(_))),
        "shed_when_all_vetoed must shed once load limits fill instead of falling back: {full:?}"
    );
    assert_eq!(overload_fallbacks(&shed_handle.render()), 0);
    drop(guard);
}
