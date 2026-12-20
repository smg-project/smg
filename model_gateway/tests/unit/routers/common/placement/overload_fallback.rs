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

#[derive(Debug)]
struct ScriptedOverload {
    worker: BasicWorker,
    reads: Mutex<VecDeque<bool>>,
    reads_taken: Arc<AtomicUsize>,
    stall_mode: bool,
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
    let registry = WorkerRegistry::new();
    registry.set_overload_shed(true);
    // Pass 1 misses in target_among and retries on veto read 3; pass 2 sees overload on reads 4-5
    // and sheds via ClassicMiss::AllOverloaded.
    let (worker, reads) =
        ScriptedOverload::with_counter("grpc://target-live:1", MODEL, &[false, true, false, true]);
    registry.register(worker).unwrap();
    let policies = PolicyRegistry::new(PolicyConfig::ConsistentHashing);
    let mut headers = HeaderMap::new();
    headers.insert("x-smg-target-worker", "0".parse().unwrap());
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
    .expect_err("in-range target rejected by live overload must miss");
    let failure = single_failure(
        &registry,
        MODEL,
        RoutingPool::GrpcPipelineRegular,
        None,
        miss,
    );
    assert!(
        matches!(failure, PlacementFailure::AllOverloaded(_)),
        "in-range strict target live overload miss must preserve AllOverloaded shed, got {failure:?}"
    );
    assert_eq!(reads.load(Ordering::Relaxed), 5);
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

#[test]
fn classic_prefiltered_hash_transient_overload_retries_instead_of_declining() {
    let prefix_hash = || PolicyConfig::PrefixHash {
        prefix_token_count: 256,
        load_factor: 1.25,
        balance_abs_threshold: 10,
        cache_boundaries: Vec::new(),
    };
    let bucket = || PolicyConfig::Bucket {
        balance_abs_threshold: 32,
        balance_rel_threshold: 1.1,
        bucket_adjust_interval_secs: 5,
    };

    for (label, config, text) in [
        ("consistent_hashing", PolicyConfig::ConsistentHashing, None),
        ("prefix_hash", prefix_hash(), Some("hello")),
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
    let mut target0_headers = HeaderMap::new();
    target0_headers.insert("x-smg-target-worker", "0".parse().unwrap());

    struct SingleCase<'a> {
        label: &'static str,
        config: PolicyConfig,
        shedding: bool,
        headers: Option<&'a HeaderMap>,
        text: Option<&'static str>,
        seq: &'static [bool],
        expected_reads: usize,
    }

    let single_cases = [
        SingleCase {
            label: "ch_no_key_shed_off",
            config: PolicyConfig::ConsistentHashing,
            shedding: false,
            headers: None,
            text: None,
            seq: &[false, true, false],
            expected_reads: 6,
        },
        SingleCase {
            label: "ch_no_key_shed_on",
            config: PolicyConfig::ConsistentHashing,
            shedding: true,
            headers: None,
            text: None,
            seq: &[false, true, false],
            expected_reads: 6,
        },
        SingleCase {
            label: "ch_no_key_mid_draw_flip",
            config: PolicyConfig::ConsistentHashing,
            shedding: true,
            headers: None,
            text: None,
            seq: &[false, false, true, false],
            expected_reads: 7,
        },
        SingleCase {
            label: "ch_no_key_pass2_oscillation",
            config: PolicyConfig::ConsistentHashing,
            shedding: true,
            headers: None,
            text: None,
            seq: &[false, true, false, false, true, false],
            expected_reads: 6,
        },
        SingleCase {
            label: "ch_routing_key_shed_on",
            config: PolicyConfig::ConsistentHashing,
            shedding: true,
            headers: Some(&key_headers),
            text: None,
            seq: &[false, true, true, false],
            expected_reads: 6,
        },
        SingleCase {
            label: "ch_implicit_key_shed_off",
            config: PolicyConfig::ConsistentHashing,
            shedding: false,
            headers: Some(&implicit_headers),
            text: None,
            seq: &[false, true, true, false],
            expected_reads: 6,
        },
        SingleCase {
            label: "ch_in_range_target0",
            config: PolicyConfig::ConsistentHashing,
            shedding: true,
            headers: Some(&target0_headers),
            text: None,
            seq: &[false, true, false],
            expected_reads: 5,
        },
        SingleCase {
            label: "prefix_hash_text",
            config: prefix_hash(),
            shedding: true,
            headers: None,
            text: Some("hello"),
            seq: &[false, true, false],
            expected_reads: 5,
        },
        SingleCase {
            label: "prefix_hash_no_key",
            config: prefix_hash(),
            shedding: true,
            headers: None,
            text: None,
            seq: &[false, true, false],
            expected_reads: 5,
        },
        SingleCase {
            label: "prefix_hash_pass2_oscillation",
            config: prefix_hash(),
            shedding: true,
            headers: None,
            text: Some("hello"),
            seq: &[false, true, false, false, true, false],
            expected_reads: 6,
        },
        SingleCase {
            label: "bucket_pass1_recovery",
            config: bucket(),
            shedding: true,
            headers: None,
            text: Some("hello"),
            seq: &[true, false],
            expected_reads: 3,
        },
    ];

    for SingleCase {
        label,
        config,
        shedding,
        headers,
        text,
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
    let policies = PolicyRegistry::new(bucket());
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
    .expect("bucket untried worker recovery must succeed");
    assert_eq!(placed.url(), "grpc://b:2");

    let registry = WorkerRegistry::new();
    registry.set_overload_shed(true);
    registry
        .register(ScriptedOverload::with_sequence(
            "grpc://t:0",
            &[false, true, true],
        ))
        .unwrap();
    registry
        .register(ScriptedOverload::with_sequence("grpc://t:1", &[false]))
        .unwrap();
    let ch = PolicyRegistry::new(PolicyConfig::ConsistentHashing);
    let placed = select_single(
        &registry,
        &ch,
        MODEL,
        RoutingPool::GrpcPipelineRegular,
        None,
        PlacementInputs {
            headers: Some(&target0_headers),
            ..Default::default()
        },
        Stated::nothing,
    )
    .expect("target 0 must shift to remaining available worker on pass 2");
    assert_eq!(placed.url(), "grpc://t:1");

    let mut target1_headers = HeaderMap::new();
    target1_headers.insert("x-smg-target-worker", "1".parse().unwrap());
    let registry = WorkerRegistry::new();
    registry.set_overload_shed(true);
    registry
        .register(ScriptedOverload::with_sequence("grpc://t:0", &[false]))
        .unwrap();
    registry
        .register(ScriptedOverload::with_sequence(
            "grpc://t:1",
            &[false, true, true],
        ))
        .unwrap();
    let miss = select_single(
        &registry,
        &ch,
        MODEL,
        RoutingPool::GrpcPipelineRegular,
        None,
        PlacementInputs {
            headers: Some(&target1_headers),
            ..Default::default()
        },
        Stated::nothing,
    )
    .expect_err("target 1 must decline once only worker 0 stays available");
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
            headers: Some(&target1_headers),
            ..Default::default()
        },
        Stated::nothing,
    )
    .expect("target 1 must recover when worker 1 clears on pass 2");
    assert_eq!(placed.url(), "grpc://t:1");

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
    .expect("retry must fall back to healthy tried worker when untried flips overloaded");
    assert_eq!(placed.url(), "grpc://tried:1");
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
}
