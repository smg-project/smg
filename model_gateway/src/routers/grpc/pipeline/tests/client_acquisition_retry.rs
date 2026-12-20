use std::collections::{HashMap, HashSet};

use smg_grand_central::{
    document::{AppliedSpec, DecodePick, PolicySpec},
    engine::{Candidate, RequestFacts, Scorer, TieBand},
    stages::{Lifecycle, StageRegistry},
    tracking::{EventSet, Lease, Outcome, ReleaseReason},
};
use smg_worker::{
    connection::backend_tls::{PoolBackendTlsRegistry, PoolTlsPolicyGuard},
    inference_pool::InferencePoolKey,
    test_support::RefusedAddress,
};
use vllm_proto::vllm_engine_server::VllmEngineServer;

use super::{outcome::complete, *};
use crate::{
    config::types::RouterConfig,
    rate_limit::RateLimitManager,
    routers::{
        common::{
            placement::tests::{engine_on, hearing_engine_on, Heard},
            retry::is_retryable_response,
        },
        grpc::backend_client::get_backend_client,
    },
};

#[derive(Debug)]
struct HearScorer(Heard);

impl Lifecycle for HearScorer {
    fn hears(&self) -> EventSet {
        EventSet::LEASE
    }

    fn on_completed(&self, lease: &Lease, outcome: &Outcome) {
        let status = match outcome.status {
            0 => String::new(),
            status => format!(" {status}"),
        };
        self.0.lock().expect("heard lock").push(format!(
            "completed {:?} {:?}{status}",
            lease.side, outcome.class
        ));
    }

    fn on_released(&self, lease: &Lease, reason: ReleaseReason) {
        self.0
            .lock()
            .expect("heard lock")
            .push(format!("released {:?} {reason:?}", lease.side));
    }
}

impl Scorer for HearScorer {
    fn name(&self) -> &'static str {
        "hear"
    }

    fn score(&self, _: &RequestFacts<'_>, _: &[Candidate], _: &[u32], out: &mut [f32]) -> TieBand {
        let denom = out.len().max(1) as f32;
        for (pos, slot) in out.iter_mut().enumerate() {
            *slot = (pos + 1) as f32 / denom;
        }
        TieBand::NORMALIZED
    }
}

fn hearing_deterministic_pairs_on(
    policies: &PolicyRegistry,
    profile_name: &str,
    after_prefill: bool,
) -> Heard {
    let heard = Heard::default();
    let kept = Arc::clone(&heard);
    let mut stages = StageRegistry::builtin();
    stages
        .scorer("hear", move || Box::new(HearScorer(Arc::clone(&kept))))
        .expect("register hear scorer");
    let mut doc = PolicySpec::pair_presets("round_robin", "round_robin").expect("pair presets");
    doc.generation = 1;
    if after_prefill {
        doc.plans.pd_pair.decode = DecodePick::AfterPrefill;
    }
    let profile = doc.profiles.get_mut(profile_name).expect("pair profile");
    profile.score = vec!["hear".into()];
    profile.pick = "best".into();
    let spec = AppliedSpec::validate_in(&doc, &stages, &[]).expect("valid pair spec");
    engine_on(policies, spec);
    heard
}

const NO_DEADLINE: Duration = Duration::from_secs(60);

fn register_worker_with_config(
    registry: &WorkerRegistry,
    url: String,
    worker_type: WorkerType,
    runtime: RuntimeType,
    dp_rank: Option<(usize, usize)>,
    failure_threshold: u32,
) -> Arc<dyn Worker> {
    let mut builder = BasicWorkerBuilder::new(url)
        .worker_type(worker_type)
        .connection_mode(ConnectionMode::Grpc)
        .runtime_type(runtime)
        .model(ModelCard::new(MODEL))
        .circuit_breaker_config(CircuitBreakerConfig {
            failure_threshold,
            success_threshold: 1,
            timeout_duration: Duration::from_secs(60),
            window_duration: Duration::from_secs(60),
        })
        .health_config(HealthCheckConfig {
            disable_health_check: true,
            ..Default::default()
        });
    if let Some((rank, size)) = dp_rank {
        builder = builder.dp_config(rank, size);
    }
    let worker: Arc<dyn Worker> = Arc::new(builder.build());
    registry
        .register(Arc::clone(&worker))
        .expect("register worker");
    worker
}

fn apply_yaml_spec(policies: &PolicyRegistry, yaml: &str) {
    let doc: PolicySpec = serde_yaml::from_str(yaml).expect("valid policy spec YAML");
    let applied = AppliedSpec::validate(&doc).expect("valid applied spec");
    engine_on(policies, applied);
}

fn rate_limit_manager_rpm(rpm: u32) -> Arc<RateLimitManager> {
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("rate_limit.yaml");
    std::fs::write(
        &path,
        format!("default_policy:\n  requests_per_minute: {rpm}\n  tokens_per_minute: 1000000\n"),
    )
    .expect("write rate limit yaml");
    let rc = RouterConfig::builder()
        .worker_startup_timeout_secs(1)
        .tenant_rate_limit_enabled(true)
        .tenant_rate_limit_config(Some(path.to_str().expect("utf8 path").to_string()))
        .build_unchecked();
    RateLimitManager::from_config(&rc)
        .expect("parse rate limit config")
        .expect("rate limit manager enabled")
}

fn heard_words(heard: &Heard) -> Vec<String> {
    heard.lock().expect("heard lock").clone()
}

fn ends_from(heard: &Heard) -> Vec<String> {
    heard
        .lock()
        .expect("heard lock")
        .iter()
        .filter(|w| w.starts_with("completed") || w.starts_with("released"))
        .cloned()
        .collect()
}

async fn spawn_vllm_stub(scheduler: GatedScheduler) -> u16 {
    let router = Server::builder().add_service(VllmEngineServer::new(scheduler));
    serve_on_loopback(router).await.0.port()
}

#[tokio::test]
async fn regular_dead_lazy_worker_returns_503_opens_breaker_and_reports_lease_end() {
    let dead = RefusedAddress::reserve();
    let registry = Arc::new(WorkerRegistry::new());
    let worker = register_worker_with_config(
        &registry,
        format!("grpc://{}", dead.addr()),
        WorkerType::Regular,
        RuntimeType::TokenSpeed,
        None,
        3,
    );
    let policies = Arc::new(PolicyRegistry::new(PolicyConfig::RoundRobin));
    let heard = hearing_engine_on(&policies);
    let deps = PipelineDeps::new(registry.clone(), policies, None, None, NO_DEADLINE);
    let pipeline =
        RequestPipeline::build(Endpoint::Completion, Mode::Regular, &deps).expect("pipeline");
    let comps = components(registry).await;

    for i in 1..=3 {
        let response = complete(&pipeline, &comps, completion_request(false), None).await;
        assert_eq!(
            response.status(),
            http::StatusCode::SERVICE_UNAVAILABLE,
            "request {i} must map lazy dial failure to 503"
        );
        assert!(
            is_retryable_response(&response),
            "request {i} dial failure must be retryable"
        );
        assert_eq!(worker.load(), 0, "request {i} leaked worker load");
    }

    assert_eq!(
        worker.circuit_breaker_state(),
        CircuitState::Open,
        "3 consecutive lazy dial failures must open the breaker"
    );
    assert_eq!(
        heard_words(&heard),
        vec![
            "issued",
            "dispatched Single",
            "completed ConnectFailed 503",
            "issued",
            "dispatched Single",
            "completed ConnectFailed 503",
            "issued",
            "dispatched Single",
            "completed ConnectFailed 503",
        ]
    );

    let fourth = complete(&pipeline, &comps, completion_request(false), None).await;
    assert_eq!(fourth.status(), http::StatusCode::SERVICE_UNAVAILABLE);
    assert!(!is_retryable_response(&fourth));
}

#[tokio::test]
async fn regular_dead_lazy_worker_retries_healthy_peer_opens_breaker_and_preserves_rate_limit() {
    let healthy1 = GatedScheduler::default();
    let healthy3 = GatedScheduler::default();
    let port1 = spawn_stub(healthy1.clone()).await;
    let dead2 = RefusedAddress::reserve();
    let port3 = spawn_stub(healthy3.clone()).await;

    let registry = Arc::new(WorkerRegistry::new());
    let w1 = register_worker_with_config(
        &registry,
        format!("grpc://127.0.0.1:{port1}"),
        WorkerType::Regular,
        RuntimeType::TokenSpeed,
        None,
        3,
    );
    let w2 = register_worker_with_config(
        &registry,
        format!("grpc://{}", dead2.addr()),
        WorkerType::Regular,
        RuntimeType::TokenSpeed,
        None,
        3,
    );
    let w3 = register_worker_with_config(
        &registry,
        format!("grpc://127.0.0.1:{port3}"),
        WorkerType::Regular,
        RuntimeType::TokenSpeed,
        None,
        3,
    );

    let policies = Arc::new(PolicyRegistry::new(PolicyConfig::RoundRobin));
    apply_yaml_spec(
        &policies,
        r#"
apiVersion: smg.policy/v1
profiles:
  rr:
    filter: [healthy, not-tried]
    pick: round-robin
admissions:
  rpm9:
    rate_limits:
      - requests_per_minute: 9
        shared: true
bindings:
  - match: { model: "*" }
    profile: rr
    admission: rpm9
"#,
    );
    let rl = rate_limit_manager_rpm(9);
    let deps = PipelineDeps::new(registry.clone(), policies, None, Some(rl), NO_DEADLINE);
    let pipeline =
        RequestPipeline::build(Endpoint::Completion, Mode::Regular, &deps).expect("pipeline");
    let comps = components(registry).await;
    let retry = fast_retry_config(3);

    for i in 1..=9 {
        let cell = Arc::new(RateLimitCell::new());
        let meta = TenantRequestMeta::new(TenantKey::new("tenant-a"));
        let response = tokio::time::timeout(
            CASE_CAP,
            pipeline.execute_completion(
                completion_request(false),
                None,
                MODEL.to_string(),
                Arc::clone(&comps),
                Some(meta),
                Some(cell),
                Some(&retry),
            ),
        )
        .await
        .expect("pipeline answered");
        assert_eq!(
            response.status(),
            http::StatusCode::OK,
            "request {i} must retry dead lazy worker and succeed without double-charging rate limits"
        );
    }

    assert_eq!(
        w2.circuit_breaker_state(),
        CircuitState::Open,
        "dead lazy worker breaker must open after 3 failures"
    );
    assert_eq!(w1.circuit_breaker_state(), CircuitState::Closed);
    assert_eq!(w3.circuit_breaker_state(), CircuitState::Closed);
    assert_eq!(
        healthy1.started.load(Ordering::SeqCst) + healthy3.started.load(Ordering::SeqCst),
        9
    );
    assert_eq!((w1.load(), w2.load(), w3.load()), (0, 0, 0));

    let cell = Arc::new(RateLimitCell::new());
    let meta = TenantRequestMeta::new(TenantKey::new("tenant-a"));
    let tenth = tokio::time::timeout(
        CASE_CAP,
        pipeline.execute_completion(
            completion_request(false),
            None,
            MODEL.to_string(),
            Arc::clone(&comps),
            Some(meta),
            Some(cell),
            Some(&retry),
        ),
    )
    .await
    .expect("10th request answered");
    assert_eq!(
        tenth.status(),
        http::StatusCode::TOO_MANY_REQUESTS,
        "10th request must trip the 9 RPM limit"
    );
}

#[tokio::test]
async fn regular_attempt_one_dead_lazy_worker_records_breaker_and_retries_to_third_peer() {
    let failing1 = GatedScheduler {
        fail_always: true,
        ..Default::default()
    };
    let healthy3 = GatedScheduler::default();
    let port1 = spawn_stub(failing1).await;
    let dead2 = RefusedAddress::reserve();
    let port3 = spawn_stub(healthy3.clone()).await;

    let registry = Arc::new(WorkerRegistry::new());
    let w1 = register_worker_with_config(
        &registry,
        format!("grpc://127.0.0.1:{port1}"),
        WorkerType::Regular,
        RuntimeType::TokenSpeed,
        None,
        5,
    );
    let w3 = register_worker_with_config(
        &registry,
        format!("grpc://127.0.0.1:{port3}"),
        WorkerType::Regular,
        RuntimeType::TokenSpeed,
        None,
        5,
    );
    let w2 = register_worker_with_config(
        &registry,
        format!("grpc://{}", dead2.addr()),
        WorkerType::Regular,
        RuntimeType::TokenSpeed,
        None,
        1,
    );
    // Pre-connect w1 so attempt 0 fails in RequestExecution and attempt 1 hits lazy w2.
    assert!(get_backend_client(w1.as_ref()).await.is_ok());

    let policies = Arc::new(PolicyRegistry::new(PolicyConfig::RoundRobin));
    apply_yaml_spec(
        &policies,
        r#"
apiVersion: smg.policy/v1
profiles:
  rr:
    filter: [healthy, not-tried]
    pick: round-robin
bindings:
  - match: { model: "*" }
    profile: rr
"#,
    );
    let deps = PipelineDeps::new(registry.clone(), policies, None, None, NO_DEADLINE);
    let pipeline =
        RequestPipeline::build(Endpoint::Completion, Mode::Regular, &deps).expect("pipeline");
    let comps = components(registry).await;
    let retry = fast_retry_config(3);

    let response = complete(&pipeline, &comps, completion_request(false), Some(&retry)).await;
    assert_eq!(response.status(), http::StatusCode::OK);
    assert_eq!(
        w2.circuit_breaker_state(),
        CircuitState::Open,
        "dead lazy worker hit on attempt 1 must record breaker failure"
    );
    assert_eq!(healthy3.started.load(Ordering::SeqCst), 1);
    assert_eq!((w1.load(), w2.load(), w3.load()), (0, 0, 0));
}

#[tokio::test]
async fn dp_rank_dead_lazy_engine_retries_healthy_engine_and_opens_breaker() {
    let healthy_dp = GatedScheduler::default();
    let healthy_port = spawn_stub(healthy_dp.clone()).await;
    let dead_dp = RefusedAddress::reserve();

    let registry = Arc::new(WorkerRegistry::new());
    let mut healthy_ranks = Vec::new();
    let mut dead_ranks = Vec::new();
    for rank in 0..4 {
        healthy_ranks.push(register_worker_with_config(
            &registry,
            format!("grpc://127.0.0.1:{healthy_port}"),
            WorkerType::Regular,
            RuntimeType::TokenSpeed,
            Some((rank, 4)),
            2,
        ));
        dead_ranks.push(register_worker_with_config(
            &registry,
            format!("grpc://{}", dead_dp.addr()),
            WorkerType::Regular,
            RuntimeType::TokenSpeed,
            Some((rank, 4)),
            2,
        ));
    }

    let policies = Arc::new(PolicyRegistry::new(PolicyConfig::RoundRobin));
    apply_yaml_spec(
        &policies,
        r#"
apiVersion: smg.policy/v1
profiles:
  rr:
    filter: [healthy, not-tried]
    pick: round-robin
bindings:
  - match: { model: "*" }
    profile: rr
"#,
    );
    let deps = PipelineDeps::new(registry.clone(), policies, None, None, NO_DEADLINE);
    let pipeline =
        RequestPipeline::build(Endpoint::Completion, Mode::Regular, &deps).expect("pipeline");
    let comps = components(registry).await;
    // max_retries=2 proves retry excludes all sibling ranks of the dead engine's base_url.
    let retry = fast_retry_config(2);

    for i in 1..=24 {
        let response = complete(&pipeline, &comps, completion_request(false), Some(&retry)).await;
        assert_eq!(
            response.status(),
            http::StatusCode::OK,
            "DP request {i} must retry off dead lazy engine onto healthy engine"
        );
    }

    assert_eq!(healthy_dp.started.load(Ordering::SeqCst), 24);
    assert!(
        dead_ranks
            .iter()
            .all(|rank| rank.circuit_breaker_state() == CircuitState::Open),
        "every rank of dead DP engine must open its circuit breaker after repeated dial failures"
    );
    assert!(healthy_ranks
        .iter()
        .chain(dead_ranks.iter())
        .all(|w| w.load() == 0));
}

#[tokio::test]
async fn pd_pair_dead_lazy_decode_retries_healthy_decode_and_charges_only_decode() {
    for (label, runtime, after_prefill) in [
        ("parallel_tokenspeed", RuntimeType::TokenSpeed, false),
        ("sequential_vllm_after_prefill", RuntimeType::Vllm, true),
    ] {
        let prefill_sched = GatedScheduler::default();
        let decode1_sched = GatedScheduler::default();
        let (prefill_port, decode1_port) = if runtime == RuntimeType::Vllm {
            (
                spawn_vllm_stub(prefill_sched.clone()).await,
                spawn_vllm_stub(decode1_sched.clone()).await,
            )
        } else {
            (
                spawn_stub(prefill_sched.clone()).await,
                spawn_stub(decode1_sched.clone()).await,
            )
        };
        let dead_decode = RefusedAddress::reserve();

        let registry = Arc::new(WorkerRegistry::new());
        let p1 = register_worker_with_config(
            &registry,
            format!("grpc://127.0.0.1:{prefill_port}"),
            WorkerType::Prefill,
            runtime,
            None,
            2,
        );
        let d1 = register_worker_with_config(
            &registry,
            format!("grpc://127.0.0.1:{decode1_port}"),
            WorkerType::Decode,
            runtime,
            None,
            2,
        );
        let d2 = register_worker_with_config(
            &registry,
            format!("grpc://{}", dead_decode.addr()),
            WorkerType::Decode,
            runtime,
            None,
            2,
        );

        let policies = Arc::new(PolicyRegistry::new(PolicyConfig::RoundRobin));
        let heard = hearing_deterministic_pairs_on(&policies, "decode", after_prefill);
        let deps = PipelineDeps::new(registry.clone(), policies, None, None, NO_DEADLINE);
        let pipeline = RequestPipeline::build(Endpoint::Completion, Mode::PrefillDecode, &deps)
            .expect("pd pipeline");
        let comps = components(registry).await;
        let retry = fast_retry_config(3);

        for i in 1..=6 {
            let response =
                complete(&pipeline, &comps, completion_request(false), Some(&retry)).await;
            assert_eq!(
                response.status(),
                http::StatusCode::OK,
                "{label} request {i} must retry dead lazy decode onto healthy decode"
            );
        }

        assert_eq!(
            d2.circuit_breaker_state(),
            CircuitState::Open,
            "{label}: dead lazy decode breaker must open"
        );
        assert_eq!(
            p1.circuit_breaker_state(),
            CircuitState::Closed,
            "{label}: healthy prefill must not be charged for decode dial failure"
        );
        assert_eq!(
            d1.circuit_breaker_state(),
            CircuitState::Closed,
            "{label}: healthy decode breaker must remain closed"
        );
        assert_eq!(decode1_sched.started.load(Ordering::SeqCst), 6, "{label}");
        assert_eq!((p1.load(), d1.load(), d2.load()), (0, 0, 0), "{label}");
        let ends = ends_from(&heard);
        assert!(
            ends.iter()
                .any(|w| w == "completed Decode ConnectFailed 503"),
            "{label}: expected Decode 503 end in {ends:?}"
        );
        assert!(
            ends.iter().any(|w| w == "released Prefill Abandoned"),
            "{label}: expected Prefill Abandoned release in {ends:?}"
        );
    }
}

#[tokio::test]
async fn pd_pair_dead_lazy_prefill_retries_healthy_prefill_and_charges_only_prefill() {
    for (label, runtime, after_prefill) in [
        ("parallel_tokenspeed", RuntimeType::TokenSpeed, false),
        ("sequential_vllm_after_prefill", RuntimeType::Vllm, true),
    ] {
        let prefill1_sched = GatedScheduler::default();
        let decode_sched = GatedScheduler::default();
        let (prefill1_port, decode_port) = if runtime == RuntimeType::Vllm {
            (
                spawn_vllm_stub(prefill1_sched.clone()).await,
                spawn_vllm_stub(decode_sched.clone()).await,
            )
        } else {
            (
                spawn_stub(prefill1_sched.clone()).await,
                spawn_stub(decode_sched.clone()).await,
            )
        };
        let dead_prefill = RefusedAddress::reserve();

        let registry = Arc::new(WorkerRegistry::new());
        let p1 = register_worker_with_config(
            &registry,
            format!("grpc://127.0.0.1:{prefill1_port}"),
            WorkerType::Prefill,
            runtime,
            None,
            2,
        );
        let p2 = register_worker_with_config(
            &registry,
            format!("grpc://{}", dead_prefill.addr()),
            WorkerType::Prefill,
            runtime,
            None,
            2,
        );
        let d1 = register_worker_with_config(
            &registry,
            format!("grpc://127.0.0.1:{decode_port}"),
            WorkerType::Decode,
            runtime,
            None,
            2,
        );

        let policies = Arc::new(PolicyRegistry::new(PolicyConfig::RoundRobin));
        let heard = hearing_deterministic_pairs_on(&policies, "prefill", after_prefill);
        let deps = PipelineDeps::new(registry.clone(), policies, None, None, NO_DEADLINE);
        let pipeline = RequestPipeline::build(Endpoint::Completion, Mode::PrefillDecode, &deps)
            .expect("pd pipeline");
        let comps = components(registry).await;
        let retry = fast_retry_config(3);

        for i in 1..=6 {
            let response =
                complete(&pipeline, &comps, completion_request(false), Some(&retry)).await;
            assert_eq!(
                response.status(),
                http::StatusCode::OK,
                "{label} request {i} must retry dead lazy prefill onto healthy prefill"
            );
        }

        assert_eq!(
            p2.circuit_breaker_state(),
            CircuitState::Open,
            "{label}: dead lazy prefill breaker must open"
        );
        assert_eq!(
            d1.circuit_breaker_state(),
            CircuitState::Closed,
            "{label}: healthy decode must not be charged for prefill dial failure"
        );
        assert_eq!(
            p1.circuit_breaker_state(),
            CircuitState::Closed,
            "{label}: healthy prefill breaker must remain closed"
        );
        assert_eq!(prefill1_sched.started.load(Ordering::SeqCst), 6, "{label}");
        assert_eq!((p1.load(), p2.load(), d1.load()), (0, 0, 0), "{label}");
        let ends = ends_from(&heard);
        assert!(
            ends.iter()
                .any(|w| w == "completed Prefill ConnectFailed 503"),
            "{label}: expected Prefill 503 end in {ends:?}"
        );
        if !after_prefill {
            assert!(
                ends.iter().any(|w| w == "released Decode Abandoned"),
                "{label}: expected Decode Abandoned release in {ends:?}"
            );
        }
    }
}

#[tokio::test]
async fn pd_pair_unretried_dead_lazy_decode_returns_503_without_leaking_bookings() {
    let prefill_port = spawn_stub(GatedScheduler::default()).await;
    let dead_decode = RefusedAddress::reserve();

    let registry = Arc::new(WorkerRegistry::new());
    let p1 = register_worker_with_config(
        &registry,
        format!("grpc://127.0.0.1:{prefill_port}"),
        WorkerType::Prefill,
        RuntimeType::TokenSpeed,
        None,
        2,
    );
    let d1 = register_worker_with_config(
        &registry,
        format!("grpc://{}", dead_decode.addr()),
        WorkerType::Decode,
        RuntimeType::TokenSpeed,
        None,
        2,
    );

    let policies = Arc::new(PolicyRegistry::new(PolicyConfig::RoundRobin));
    let deps = PipelineDeps::new(registry.clone(), policies, None, None, NO_DEADLINE);
    let pipeline = RequestPipeline::build(Endpoint::Completion, Mode::PrefillDecode, &deps)
        .expect("pd pipeline");
    let comps = components(registry).await;

    let response = complete(&pipeline, &comps, completion_request(false), None).await;
    assert_eq!(response.status(), http::StatusCode::SERVICE_UNAVAILABLE);
    assert!(is_retryable_response(&response));
    assert_eq!((p1.load(), d1.load()), (0, 0));
}

#[tokio::test]
async fn stale_tls_policy_and_overload_shed_do_not_charge_circuit_breaker() {
    let healthy_port = spawn_stub(GatedScheduler::default()).await;
    let tls_registry = Arc::new(PoolBackendTlsRegistry::new());
    let pool = InferencePoolKey::new("ml", "engines").expect("pool key");
    tls_registry.replace_snapshot(HashMap::new(), HashSet::from([pool.clone()]));
    let guard = PoolTlsPolicyGuard::plaintext(Arc::clone(&tls_registry), pool);

    let registry = Arc::new(WorkerRegistry::new());
    let worker: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new(format!("grpc://127.0.0.1:{healthy_port}"))
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Grpc)
            .runtime_type(RuntimeType::TokenSpeed)
            .model(ModelCard::new(MODEL))
            .http_client_policy_guard(guard)
            .circuit_breaker_config(CircuitBreakerConfig {
                failure_threshold: 1,
                success_threshold: 1,
                timeout_duration: Duration::from_secs(60),
                window_duration: Duration::from_secs(60),
            })
            .health_config(HealthCheckConfig {
                disable_health_check: true,
                ..Default::default()
            })
            .build(),
    );
    registry.register(Arc::clone(&worker)).expect("register");
    // Revoke plaintext policy before first dial so engine_connection returns STALE_POOL_TLS_POLICY.
    tls_registry.replace(HashMap::new());

    let policies = Arc::new(PolicyRegistry::new(PolicyConfig::RoundRobin));
    let deps = PipelineDeps::new(registry.clone(), policies, None, None, NO_DEADLINE);
    let pipeline =
        RequestPipeline::build(Endpoint::Completion, Mode::Regular, &deps).expect("pipeline");
    let comps = components(registry).await;

    let response = complete(&pipeline, &comps, completion_request(false), None).await;
    assert_eq!(response.status(), http::StatusCode::SERVICE_UNAVAILABLE);
    assert!(is_retryable_response(&response));
    assert_eq!(
        worker.circuit_breaker_state(),
        CircuitState::Closed,
        "stale local TLS policy refusal must not open the worker's circuit breaker"
    );
    assert_eq!(worker.load(), 0);

    let overloaded = register_worker_with_config(
        &WorkerRegistry::new(),
        format!("grpc://127.0.0.1:{healthy_port}"),
        WorkerType::Regular,
        RuntimeType::TokenSpeed,
        None,
        1,
    );
    overloaded.set_overloaded(true);
    let selection = WorkerSelection::Single {
        worker: Placed::by_engine(Arc::clone(&overloaded), None, None),
    };
    let ledger = AttemptLedger::default();
    let mut prefill_guard = None;
    let shed = acquire_clients(&selection, MODEL, true, &ledger, &mut prefill_guard)
        .await
        .err()
        .expect("overloaded worker must shed when shedding is enabled");
    assert_eq!(shed.0.status(), http::StatusCode::SERVICE_UNAVAILABLE);
    assert!(!is_retryable_response(&shed.0));
    assert!(shed.1.is_none());
    assert_eq!(overloaded.circuit_breaker_state(), CircuitState::Closed);
}

#[cfg(any(target_os = "linux", target_os = "macos"))]
#[tokio::test]
async fn remote_controller_dead_lazy_worker_retries_opens_breaker_and_triggers_gateway_veto() {
    use smg_grand_central::{
        engine::fingerprint,
        service::controller::{Controller, Scope, State},
        store::{GatewayId, Registrant},
        worker_host,
    };
    use tokio::sync::oneshot;

    use crate::{
        app_context::{
            worker_follower_tests::{controller_config, ANSWER_WAIT_MS},
            AppContext,
        },
        config::{types::CircuitBreakerConfig as GatewayCbConfig, RouterConfig, RoutingMode},
    };

    let healthy1 = GatedScheduler::default();
    let healthy3 = GatedScheduler::default();
    let port1 = spawn_stub(healthy1.clone()).await;
    let dead2 = RefusedAddress::reserve();
    let port3 = spawn_stub(healthy3.clone()).await;

    let yaml = r#"
apiVersion: smg.policy/v1
profiles:
  rr:
    filter: [healthy, not-tried]
    pick: round-robin
bindings:
  - match: { model: "*" }
    profile: rr
"#;
    let spec_file = tempfile::NamedTempFile::new().expect("spec file");
    std::fs::write(spec_file.path(), yaml).expect("write spec");
    let spec_path = spec_file.path().to_owned();

    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("controller runtime");
    let (bound_tx, bound_rx) = oneshot::channel();
    let (stop_tx, stop_rx) = oneshot::channel::<()>();
    let serving = std::thread::spawn(move || {
        runtime.block_on(async {
            let mut controller = Controller::bind(controller_config())
                .await
                .expect("bind controller");
            controller
                .identity_as_told("gateway")
                .expect("identity_as_told");
            controller.spec_file(spec_path).await.expect("spec_file");
            let address = controller
                .addresses()
                .of(Scope::Gateway)
                .expect("gateway scope");
            let _ = bound_tx.send((
                address,
                controller.readiness(),
                controller.store(),
                controller.workers(),
            ));
            controller
                .serve(async {
                    let _ = stop_rx.await;
                })
                .await
                .expect("controller serve");
        });
    });

    let (address, mut readiness, store, holder) = bound_rx.await.expect("controller bound");
    assert_eq!(readiness.wait_for(State::Leader).await, Some(State::Leader));

    let tell = |url: String| {
        let w = BasicWorkerBuilder::new(url)
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Grpc)
            .runtime_type(RuntimeType::TokenSpeed)
            .model(ModelCard::new(MODEL))
            .build();
        let mut stated = worker_host::facts(&w, None);
        stated.incarnation = 1;
        let id = holder
            .upsert(&store, stated, Registrant::Control)
            .expect("upsert worker")
            .id();
        let rev = holder.read_row(id).expect("row").revision;
        holder.connect_row(&store, id, rev);
        id
    };
    let _id1 = tell(format!("grpc://127.0.0.1:{port1}"));
    let dead_url = format!("grpc://{}", dead2.addr());
    let dead_id = tell(dead_url.clone());
    let _id3 = tell(format!("grpc://127.0.0.1:{port3}"));

    let config = RouterConfig {
        mode: RoutingMode::Regular {
            worker_urls: Vec::new(),
        },
        connection_mode: ConnectionMode::Grpc,
        grand_central: true,
        grand_central_address: Some(address.to_string()),
        grand_central_answer_wait_ms: ANSWER_WAIT_MS,
        circuit_breaker: GatewayCbConfig {
            failure_threshold: 2,
            success_threshold: 1,
            timeout_duration_secs: 60,
            window_duration_secs: 60,
        },
        ..RouterConfig::default()
    };
    let app = Arc::new(
        AppContext::from_config(config, 60, None, None)
            .await
            .expect("gateway starts"),
    );

    let deadline = Instant::now() + Duration::from_secs(15);
    loop {
        let held = app.worker_registry.get_all();
        let link_up = app
            .policy_registry
            .controller()
            .is_some_and(|c| c.link.stands());
        if held.len() == 3 && held.iter().all(|w| w.is_healthy()) && link_up {
            break;
        }
        assert!(Instant::now() < deadline, "gateway synced workers");
        tokio::time::sleep(Duration::from_millis(10)).await;
    }

    let deps = PipelineDeps::new(
        Arc::clone(&app.worker_registry),
        Arc::clone(&app.policy_registry),
        None,
        None,
        NO_DEADLINE,
    );
    let pipeline =
        RequestPipeline::build(Endpoint::Completion, Mode::Regular, &deps).expect("pipeline");
    let comps = components(Arc::clone(&app.worker_registry)).await;
    let retry = fast_retry_config(3);

    for i in 1..=12 {
        let response = complete(&pipeline, &comps, completion_request(false), Some(&retry)).await;
        assert_eq!(
            response.status(),
            http::StatusCode::OK,
            "controller-followed request {i} must succeed via retry"
        );
    }

    let dead_worker = app
        .worker_registry
        .get_all()
        .into_iter()
        .find(|w| w.url() == dead_url)
        .expect("followed dead worker");
    assert_eq!(
        dead_worker.circuit_breaker_state(),
        CircuitState::Open,
        "followed dead lazy worker breaker must open"
    );

    let name = app.stated_name.as_deref().expect("gateway stated name");
    let gateway_id = GatewayId(fingerprint(name.as_bytes()));
    let veto_deadline = Instant::now() + Duration::from_secs(5);
    while !store.vetoed(gateway_id, dead_id, Instant::now()) && Instant::now() < veto_deadline {
        let response = complete(&pipeline, &comps, completion_request(false), Some(&retry)).await;
        assert_eq!(response.status(), http::StatusCode::OK);
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    assert!(
        store.vetoed(gateway_id, dead_id, Instant::now()),
        "controller must hold a GatewayVeto for the dead lazy worker"
    );
    assert!(app.worker_registry.get_all().iter().all(|w| w.load() == 0));

    drop(comps);
    drop(pipeline);
    drop(app);
    let _ = stop_tx.send(());
    let _ = tokio::task::spawn_blocking(move || serving.join()).await;
}
