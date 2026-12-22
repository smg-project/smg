use std::{
    collections::{HashMap, HashSet},
    sync::atomic::AtomicUsize,
};

use async_trait::async_trait;
use smg_grand_central::{
    document::{AppliedSpec, DecodePick, PolicySpec},
    engine::{Candidate, RequestFacts, Scorer, TieBand},
    stages::{Lifecycle, StageRegistry},
    tracking::{EventSet, Lease, Outcome, ReleaseReason},
};
use smg_worker::{
    connection::{
        backend_tls::{PoolBackendTlsRegistry, PoolTlsPolicyGuard},
        engine::{EngineConnection, EngineConnector, ZmqLink},
        http_client::STALE_POOL_TLS_POLICY,
    },
    identity::basic::BasicWorker,
    inference_pool::InferencePoolKey,
    test_support::{NoEngine, RefusedAddress},
    worker::{EngineDial, GrpcSendPolicy},
};
use vllm_proto::vllm_engine_server::VllmEngineServer;

use super::{outcome::complete, *};
use crate::{
    config::types::RouterConfig,
    observability::metrics::metrics_labels,
    rate_limit::RateLimitManager,
    routers::{
        common::{
            placement::tests::{engine_on, hearing_engine_on, Heard},
            retry::is_retryable_response,
        },
        grpc::{
            backend_client::{get_backend_client, tests::without_connector, Fronted, Fronting},
            utils::error_reason_for_response,
        },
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
    hearing_deterministic_pairs_on_sides(policies, &[profile_name], after_prefill)
}

fn hearing_deterministic_pairs_on_sides(
    policies: &PolicyRegistry,
    profile_names: &[&str],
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
    for profile_name in profile_names {
        let profile = doc.profiles.get_mut(*profile_name).expect("pair profile");
        profile.score = vec!["hear".into()];
        profile.pick = "best".into();
    }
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

fn breaker_failures(worker: &Arc<dyn Worker>) -> u64 {
    worker
        .as_any()
        .downcast_ref::<BasicWorker>()
        .expect("basic worker")
        .circuit_breaker
        .load()
        .total_failures()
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
        if i == 1 {
            let body = axum::body::to_bytes(response.into_body(), usize::MAX)
                .await
                .expect("drain 503 body");
            let body = String::from_utf8_lossy(&body);
            assert!(
                !body.contains("127.0.0.1") && !body.contains(&dead.addr().port().to_string()),
                "503 body must not expose the worker's address: {body}"
            );
        }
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
            1,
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
            breaker_failures(&p1),
            0,
            "{label}: healthy prefill must record zero breaker failures"
        );
        assert_eq!(
            d1.circuit_breaker_state(),
            CircuitState::Closed,
            "{label}: healthy decode breaker must remain closed"
        );
        assert_eq!(
            breaker_failures(&d1),
            0,
            "{label}: healthy decode must record zero breaker failures"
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
            1,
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
            breaker_failures(&d1),
            0,
            "{label}: healthy decode must record zero breaker failures"
        );
        assert_eq!(
            p1.circuit_breaker_state(),
            CircuitState::Closed,
            "{label}: healthy prefill breaker must remain closed"
        );
        assert_eq!(
            breaker_failures(&p1),
            0,
            "{label}: healthy prefill must record zero breaker failures"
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
        error_reason_for_response(&response),
        metrics_labels::REASON_ENGINE_UNAVAILABLE,
        "stale local TLS policy refusal must not be tagged as transport_disconnect"
    );
    assert_eq!(
        worker.circuit_breaker_state(),
        CircuitState::Closed,
        "stale local TLS policy refusal must not open the worker's circuit breaker"
    );
    assert_eq!(breaker_failures(&worker), 0);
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
    assert_eq!(shed.status(), http::StatusCode::SERVICE_UNAVAILABLE);
    assert!(!is_retryable_response(&shed));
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

#[derive(Debug)]
struct StubHostConnector;

#[async_trait]
impl EngineConnector for StubHostConnector {
    async fn connect_grpc(
        &self,
        _: &str,
        _: RuntimeType,
    ) -> Result<Arc<dyn EngineConnection>, String> {
        Ok(Arc::new(NoEngine))
    }

    async fn connect_zmq(&self, _: ZmqLink) -> Result<Arc<dyn EngineConnection>, String> {
        std::future::pending().await
    }

    async fn dial_grpc(&self, _: &str, _: Duration) -> Result<(), String> {
        Ok(())
    }
}

#[derive(Debug)]
struct InvalidFrontedConnector;

#[async_trait]
impl EngineConnector for InvalidFrontedConnector {
    async fn connect_grpc(
        &self,
        _: &str,
        _: RuntimeType,
    ) -> Result<Arc<dyn EngineConnection>, String> {
        Fronted::over(Arc::new(NoEngine), Arc::new(NoEngine))
    }

    async fn connect_zmq(&self, _: ZmqLink) -> Result<Arc<dyn EngineConnection>, String> {
        std::future::pending().await
    }

    async fn dial_grpc(&self, _: &str, _: Duration) -> Result<(), String> {
        Ok(())
    }
}

#[derive(Debug)]
struct FrontedWithDial(EngineDial);

struct RevokeSecondCheckOnly(Arc<AtomicUsize>);

impl GrpcSendPolicy for RevokeSecondCheckOnly {
    fn check(&self) -> Result<(), &'static str> {
        if self.0.fetch_add(1, Ordering::SeqCst) == 1 {
            Err(STALE_POOL_TLS_POLICY)
        } else {
            Ok(())
        }
    }
}

#[async_trait]
impl EngineConnector for FrontedWithDial {
    async fn connect_grpc(
        &self,
        base_url: &str,
        runtime: RuntimeType,
    ) -> Result<Arc<dyn EngineConnection>, String> {
        Fronting::around(Arc::new(StubHostConnector))
            .connect_grpc_with(base_url, runtime, &self.0)
            .await
    }

    async fn connect_zmq(&self, link: ZmqLink) -> Result<Arc<dyn EngineConnection>, String> {
        StubHostConnector.connect_zmq(link).await
    }

    async fn dial_grpc(&self, base_url: &str, timeout: Duration) -> Result<(), String> {
        StubHostConnector.dial_grpc(base_url, timeout).await
    }
}

fn register_paired_worker(
    registry: &WorkerRegistry,
    url: String,
    worker_type: WorkerType,
    runtime: RuntimeType,
    pairing: &str,
    failure_threshold: u32,
) -> Arc<dyn Worker> {
    let worker: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new(url)
            .worker_type(worker_type)
            .connection_mode(ConnectionMode::Grpc)
            .runtime_type(runtime)
            .model(ModelCard::new(MODEL))
            .label("pairing_protocol", pairing)
            .circuit_breaker_config(CircuitBreakerConfig {
                failure_threshold,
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
    registry
        .register(Arc::clone(&worker))
        .expect("register paired worker");
    worker
}

#[tokio::test]
async fn pd_pair_disjoint_dead_lazy_decode_retries_healthy_pair_without_charging_prefill() {
    for (label, runtime, after_prefill) in [
        ("parallel_tokenspeed", RuntimeType::TokenSpeed, false),
        ("sequential_vllm_after_prefill", RuntimeType::Vllm, true),
    ] {
        let p1_sched = GatedScheduler::default();
        let p2_sched = GatedScheduler::default();
        let d2_sched = GatedScheduler::default();
        let (p1_port, p2_port, d2_port) = if runtime == RuntimeType::Vllm {
            (
                spawn_vllm_stub(p1_sched.clone()).await,
                spawn_vllm_stub(p2_sched.clone()).await,
                spawn_vllm_stub(d2_sched.clone()).await,
            )
        } else {
            (
                spawn_stub(p1_sched.clone()).await,
                spawn_stub(p2_sched.clone()).await,
                spawn_stub(d2_sched.clone()).await,
            )
        };
        let dead_d1 = RefusedAddress::reserve();

        let registry = Arc::new(WorkerRegistry::new());
        // Register pair-b before pair-a so HearScorer deterministically picks P1 first.
        let p2 = register_paired_worker(
            &registry,
            format!("grpc://127.0.0.1:{p2_port}"),
            WorkerType::Prefill,
            runtime,
            "pair-b",
            1,
        );
        let d2 = register_paired_worker(
            &registry,
            format!("grpc://127.0.0.1:{d2_port}"),
            WorkerType::Decode,
            runtime,
            "pair-b",
            1,
        );
        let p1 = register_paired_worker(
            &registry,
            format!("grpc://127.0.0.1:{p1_port}"),
            WorkerType::Prefill,
            runtime,
            "pair-a",
            1,
        );
        let d1 = register_paired_worker(
            &registry,
            format!("grpc://{}", dead_d1.addr()),
            WorkerType::Decode,
            runtime,
            "pair-a",
            3,
        );

        let policies = Arc::new(PolicyRegistry::new(PolicyConfig::RoundRobin));
        let heard = hearing_deterministic_pairs_on(&policies, "prefill", after_prefill);
        let deps = PipelineDeps::new(registry.clone(), policies, None, None, NO_DEADLINE);
        let pipeline = RequestPipeline::build(Endpoint::Completion, Mode::PrefillDecode, &deps)
            .expect("pd pipeline");
        let comps = components(registry).await;
        let retry = fast_retry_config(3);

        for i in 1..=3 {
            let response =
                complete(&pipeline, &comps, completion_request(false), Some(&retry)).await;
            assert_eq!(
                response.status(),
                http::StatusCode::OK,
                "{label} request {i} must fail over from disjoint P1/D1 to healthy P2/D2"
            );
        }

        assert_eq!(d1.circuit_breaker_state(), CircuitState::Open, "{label}");
        assert_eq!(p1.circuit_breaker_state(), CircuitState::Closed, "{label}");
        assert_eq!(breaker_failures(&p1), 0, "{label}");
        assert_eq!(breaker_failures(&p2), 0, "{label}");
        assert_eq!(breaker_failures(&d2), 0, "{label}");
        assert_eq!(p1_sched.started.load(Ordering::SeqCst), 0, "{label}");
        assert_eq!(p2_sched.started.load(Ordering::SeqCst), 3, "{label}");
        assert_eq!(d2_sched.started.load(Ordering::SeqCst), 3, "{label}");
        assert_eq!(
            (p1.load(), d1.load(), p2.load(), d2.load()),
            (0, 0, 0, 0),
            "{label}"
        );
        let ends = ends_from(&heard);
        assert!(
            ends.iter()
                .any(|w| w == "completed Decode ConnectFailed 503"),
            "{label}: expected Decode ConnectFailed 503 in {ends:?}"
        );
    }
}

#[tokio::test]
async fn fronted_stale_tls_policy_during_lazy_back_make_does_not_charge_breaker() {
    let healthy_port = spawn_stub(GatedScheduler::default()).await;
    let tls_registry = Arc::new(PoolBackendTlsRegistry::new());
    let pool = InferencePoolKey::new("ml", "fronted").expect("pool key");
    tls_registry.replace_snapshot(HashMap::new(), HashSet::from([pool.clone()]));
    let guard = PoolTlsPolicyGuard::plaintext(Arc::clone(&tls_registry), pool);
    let dial = EngineDial::default().with_policy_guard(Some(guard));

    let registry = Arc::new(WorkerRegistry::new());
    let worker: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new(format!("grpc://127.0.0.1:{healthy_port}"))
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Grpc)
            .runtime_type(RuntimeType::TokenSpeed)
            .model(ModelCard::new(MODEL))
            .engine_connector(Arc::new(FrontedWithDial(dial)))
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
    assert!(worker.engine_connection().await.is_ok());
    tls_registry.replace(HashMap::new());
    registry.register(Arc::clone(&worker)).expect("register");

    let policies = Arc::new(PolicyRegistry::new(PolicyConfig::RoundRobin));
    let heard = hearing_engine_on(&policies);
    let deps = PipelineDeps::new(registry.clone(), policies, None, None, NO_DEADLINE);
    let pipeline =
        RequestPipeline::build(Endpoint::Completion, Mode::Regular, &deps).expect("pipeline");
    let comps = components(registry).await;

    let response = complete(&pipeline, &comps, completion_request(false), None).await;
    assert_eq!(response.status(), http::StatusCode::SERVICE_UNAVAILABLE);
    assert!(is_retryable_response(&response));
    assert_eq!(
        error_reason_for_response(&response),
        metrics_labels::REASON_ENGINE_UNAVAILABLE
    );
    assert_eq!(
        worker.circuit_breaker_state(),
        CircuitState::Closed,
        "fronted stale TLS policy refusal must not open the circuit breaker"
    );
    assert_eq!(breaker_failures(&worker), 0);
    assert!(
        !ends_from(&heard)
            .iter()
            .any(|w| w.contains("ConnectFailed")),
        "fronted stale TLS policy refusal must not report ConnectFailed: {:?}",
        ends_from(&heard)
    );

    // Also prove a refusal raised inside Channel::call during asked(health_check) stays typed.
    let checks = Arc::new(AtomicUsize::new(0));
    let mid_dial =
        EngineDial::default().with_policy_guard(Some(RevokeSecondCheckOnly(Arc::clone(&checks))));
    let mid_registry = Arc::new(WorkerRegistry::new());
    let mid_worker: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new(format!("grpc://127.0.0.1:{healthy_port}"))
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Grpc)
            .runtime_type(RuntimeType::TokenSpeed)
            .model(ModelCard::new(MODEL))
            .engine_connector(Arc::new(FrontedWithDial(mid_dial)))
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
    assert!(mid_worker.engine_connection().await.is_ok());
    mid_registry
        .register(Arc::clone(&mid_worker))
        .expect("register");
    let mid_policies = Arc::new(PolicyRegistry::new(PolicyConfig::RoundRobin));
    let mid_heard = hearing_engine_on(&mid_policies);
    let mid_deps = PipelineDeps::new(mid_registry.clone(), mid_policies, None, None, NO_DEADLINE);
    let mid_pipeline =
        RequestPipeline::build(Endpoint::Completion, Mode::Regular, &mid_deps).expect("pipeline");
    let mid_comps = components(mid_registry).await;
    let mid_response = complete(&mid_pipeline, &mid_comps, completion_request(false), None).await;
    assert_eq!(mid_response.status(), http::StatusCode::SERVICE_UNAVAILABLE);
    assert!(is_retryable_response(&mid_response));
    assert_eq!(
        error_reason_for_response(&mid_response),
        metrics_labels::REASON_ENGINE_UNAVAILABLE
    );
    assert_eq!(checks.load(Ordering::SeqCst), 2);
    assert_eq!(mid_worker.circuit_breaker_state(), CircuitState::Closed);
    assert_eq!(breaker_failures(&mid_worker), 0);
    assert!(
        !ends_from(&mid_heard)
            .iter()
            .any(|w| w.contains("ConnectFailed")),
        "mid-make policy refusal must not report ConnectFailed: {:?}",
        ends_from(&mid_heard)
    );
}

#[tokio::test]
async fn local_config_refusals_return_terminal_500_without_breaker_charge() {
    let cb = CircuitBreakerConfig {
        failure_threshold: 1,
        success_threshold: 1,
        timeout_duration: Duration::from_secs(60),
        window_duration: Duration::from_secs(60),
    };
    let no_hc = HealthCheckConfig {
        disable_health_check: true,
        ..Default::default()
    };
    let keyed_non_grpc: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("http://127.0.0.1:9")
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Grpc)
            .runtime_type(RuntimeType::TokenSpeed)
            .model(ModelCard::new(MODEL))
            .api_key("test-key")
            .circuit_breaker_config(cb.clone())
            .health_config(no_hc.clone())
            .build(),
    );
    let no_connector: Arc<dyn Worker> = Arc::new(
        without_connector("grpc://127.0.0.1:9")
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Grpc)
            .runtime_type(RuntimeType::TokenSpeed)
            .model(ModelCard::new(MODEL))
            .circuit_breaker_config(cb.clone())
            .health_config(no_hc.clone())
            .build(),
    );
    let not_gateway_client: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("grpc://127.0.0.1:9")
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Grpc)
            .runtime_type(RuntimeType::TokenSpeed)
            .model(ModelCard::new(MODEL))
            .engine_connector(Arc::new(StubHostConnector))
            .circuit_breaker_config(cb.clone())
            .health_config(no_hc.clone())
            .build(),
    );
    let invalid_fronted_direct: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("grpc://127.0.0.1:9")
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Grpc)
            .runtime_type(RuntimeType::TokenSpeed)
            .model(ModelCard::new(MODEL))
            .engine_connector(Arc::new(InvalidFrontedConnector))
            .circuit_breaker_config(cb.clone())
            .health_config(no_hc.clone())
            .build(),
    );
    let invalid_fronted_wrapped: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("grpc://127.0.0.1:9")
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Grpc)
            .runtime_type(RuntimeType::TokenSpeed)
            .model(ModelCard::new(MODEL))
            .engine_connector(Fronting::around(Arc::new(InvalidFrontedConnector)))
            .circuit_breaker_config(cb.clone())
            .health_config(no_hc.clone())
            .build(),
    );
    let unsupported_runtime_generic: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("grpc://127.0.0.1:9")
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Grpc)
            .runtime_type(RuntimeType::Generic)
            .model(ModelCard::new(MODEL))
            .circuit_breaker_config(cb)
            .health_config(no_hc)
            .build(),
    );

    for (label, worker) in [
        ("key_check_refusal", keyed_non_grpc),
        ("no_engine_connector", no_connector),
        ("not_gateways_client", not_gateway_client),
        ("fronted_invalid_back_direct", invalid_fronted_direct),
        ("fronted_invalid_back_wrapped", invalid_fronted_wrapped),
        ("unsupported_runtime_generic", unsupported_runtime_generic),
    ] {
        let registry = Arc::new(WorkerRegistry::new());
        registry.register(Arc::clone(&worker)).expect("register");
        let policies = Arc::new(PolicyRegistry::new(PolicyConfig::RoundRobin));
        let heard = hearing_engine_on(&policies);
        let deps = PipelineDeps::new(registry.clone(), policies, None, None, NO_DEADLINE);
        let pipeline =
            RequestPipeline::build(Endpoint::Completion, Mode::Regular, &deps).expect("pipeline");
        let comps = components(registry).await;

        let response = complete(&pipeline, &comps, completion_request(false), None).await;
        assert_eq!(
            response.status(),
            http::StatusCode::INTERNAL_SERVER_ERROR,
            "{label}: local config error must return 500"
        );
        assert!(
            !is_retryable_response(&response),
            "{label}: local config error must be non-retryable"
        );
        assert_eq!(
            worker.circuit_breaker_state(),
            CircuitState::Closed,
            "{label}: local config error must not open breaker"
        );
        assert_eq!(breaker_failures(&worker), 0, "{label}");
        assert!(
            !ends_from(&heard)
                .iter()
                .any(|w| w.contains("ConnectFailed")),
            "{label}: local config error must not report ConnectFailed: {:?}",
            ends_from(&heard)
        );
    }
}

#[tokio::test]
async fn zmq_pending_handshake_returns_retryable_503_without_breaker_charge() {
    let registry = Arc::new(WorkerRegistry::new());
    let worker: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("zmq://127.0.0.1:29999")
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Zmq)
            .runtime_type(RuntimeType::TokenSpeed)
            .model(ModelCard::new(MODEL))
            .engine_connector(Arc::new(StubHostConnector))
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

    let policies = Arc::new(PolicyRegistry::new(PolicyConfig::RoundRobin));
    let heard = hearing_engine_on(&policies);
    let deps = PipelineDeps::new(registry.clone(), policies, None, None, NO_DEADLINE);
    let pipeline =
        RequestPipeline::build(Endpoint::Completion, Mode::Regular, &deps).expect("pipeline");
    let comps = components(registry).await;

    let response = complete(&pipeline, &comps, completion_request(false), None).await;
    assert_eq!(response.status(), http::StatusCode::SERVICE_UNAVAILABLE);
    assert!(is_retryable_response(&response));
    assert_eq!(
        error_reason_for_response(&response),
        metrics_labels::REASON_ENGINE_UNAVAILABLE
    );
    assert_eq!(
        worker.circuit_breaker_state(),
        CircuitState::Closed,
        "pending ZMQ handshake must not open the circuit breaker"
    );
    assert_eq!(breaker_failures(&worker), 0);
    assert!(
        !ends_from(&heard)
            .iter()
            .any(|w| w.contains("ConnectFailed")),
        "pending ZMQ handshake must not report ConnectFailed: {:?}",
        ends_from(&heard)
    );
    worker.abort_background_tasks();
}

#[tokio::test]
async fn pd_pair_lenient_dead_lazy_decode_retries_same_prefill_with_healthy_decode() {
    for (label, runtime, after_prefill, use_gc) in [
        (
            "gc_parallel_tokenspeed",
            RuntimeType::TokenSpeed,
            false,
            true,
        ),
        (
            "gc_sequential_vllm_after_prefill",
            RuntimeType::Vllm,
            true,
            true,
        ),
        (
            "classic_parallel_tokenspeed",
            RuntimeType::TokenSpeed,
            false,
            false,
        ),
    ] {
        let p1_sched = GatedScheduler::default();
        let p2_sched = GatedScheduler::default();
        let d2_sched = GatedScheduler::default();
        let (p1_port, p2_port, d2_port) = if runtime == RuntimeType::Vllm {
            (
                spawn_vllm_stub(p1_sched.clone()).await,
                spawn_vllm_stub(p2_sched.clone()).await,
                spawn_vllm_stub(d2_sched.clone()).await,
            )
        } else {
            (
                spawn_stub(p1_sched.clone()).await,
                spawn_stub(p2_sched.clone()).await,
                spawn_stub(d2_sched.clone()).await,
            )
        };
        let dead_d1 = RefusedAddress::reserve();

        let registry = Arc::new(WorkerRegistry::new());
        let (p1, p2, d1, d2) = if use_gc {
            // HearScorer picks the last row: register P2 before P1 and D2 before D1 so attempt 0 picks P1/D1.
            let p2 = register_paired_worker(
                &registry,
                format!("grpc://127.0.0.1:{p2_port}"),
                WorkerType::Prefill,
                runtime,
                "pair-a",
                1,
            );
            let p1 = register_worker_with_config(
                &registry,
                format!("grpc://127.0.0.1:{p1_port}"),
                WorkerType::Prefill,
                runtime,
                None,
                1,
            );
            let d2 = register_paired_worker(
                &registry,
                format!("grpc://127.0.0.1:{d2_port}"),
                WorkerType::Decode,
                runtime,
                "pair-b",
                1,
            );
            let d1 = register_paired_worker(
                &registry,
                format!("grpc://{}", dead_d1.addr()),
                WorkerType::Decode,
                runtime,
                "pair-a",
                3,
            );
            (p1, p2, d1, d2)
        } else {
            // Classic RoundRobin picks index 0 first: register P1 before P2 and D1 before D2.
            let p1 = register_worker_with_config(
                &registry,
                format!("grpc://127.0.0.1:{p1_port}"),
                WorkerType::Prefill,
                runtime,
                None,
                1,
            );
            let p2 = register_paired_worker(
                &registry,
                format!("grpc://127.0.0.1:{p2_port}"),
                WorkerType::Prefill,
                runtime,
                "pair-a",
                1,
            );
            let d1 = register_paired_worker(
                &registry,
                format!("grpc://{}", dead_d1.addr()),
                WorkerType::Decode,
                runtime,
                "pair-a",
                3,
            );
            let d2 = register_paired_worker(
                &registry,
                format!("grpc://127.0.0.1:{d2_port}"),
                WorkerType::Decode,
                runtime,
                "pair-b",
                1,
            );
            (p1, p2, d1, d2)
        };

        let policies = Arc::new(PolicyRegistry::new(PolicyConfig::RoundRobin));
        let heard = use_gc.then(|| {
            hearing_deterministic_pairs_on_sides(&policies, &["prefill", "decode"], after_prefill)
        });
        let deps = PipelineDeps::new(registry.clone(), policies, None, None, NO_DEADLINE);
        let pipeline = RequestPipeline::build(Endpoint::Completion, Mode::PrefillDecode, &deps)
            .expect("pd pipeline");
        let comps = components(registry).await;
        // Budget of 2 attempts: attempt 0 hits P1/D1 (or P2/D1 under RR), attempt 1 must pick P1/D2.
        let retry = fast_retry_config(2);
        let requests = if use_gc { 3 } else { 4 };

        for i in 1..=requests {
            let response =
                complete(&pipeline, &comps, completion_request(false), Some(&retry)).await;
            assert_eq!(
                response.status(),
                http::StatusCode::OK,
                "{label} request {i} must fail over from P1/D1 to healthy P1/D2 within 2 attempts"
            );
        }

        assert_eq!(d1.circuit_breaker_state(), CircuitState::Open, "{label}");
        assert_eq!(breaker_failures(&p1), 0, "{label}");
        assert_eq!(breaker_failures(&p2), 0, "{label}");
        assert_eq!(breaker_failures(&d2), 0, "{label}");
        assert_eq!(p1_sched.started.load(Ordering::SeqCst), requests, "{label}");
        assert_eq!(p2_sched.started.load(Ordering::SeqCst), 0, "{label}");
        assert_eq!(d2_sched.started.load(Ordering::SeqCst), requests, "{label}");
        assert_eq!(
            (p1.load(), d1.load(), p2.load(), d2.load()),
            (0, 0, 0, 0),
            "{label}"
        );
        if let Some(heard) = heard {
            let ends = ends_from(&heard);
            assert!(
                ends.iter()
                    .any(|w| w == "completed Decode ConnectFailed 503"),
                "{label}: expected Decode ConnectFailed 503 in {ends:?}"
            );
        }
    }
}

#[tokio::test]
async fn pd_pair_dead_lazy_prefill_leaves_untouched_decode_untried() {
    let p2_sched = GatedScheduler::default();
    let d1_sched = GatedScheduler::default();
    let d2_sched = GatedScheduler::default();
    let p2_port = spawn_stub(p2_sched.clone()).await;
    let d1_port = spawn_stub(d1_sched.clone()).await;
    let d2_port = spawn_stub(d2_sched.clone()).await;
    let dead_p1 = RefusedAddress::reserve();

    let registry = Arc::new(WorkerRegistry::new());
    // Register P2 before dead P1 and D2 before D1 so attempt 0 deterministically picks P1/D1.
    let p2 = register_worker_with_config(
        &registry,
        format!("grpc://127.0.0.1:{p2_port}"),
        WorkerType::Prefill,
        RuntimeType::TokenSpeed,
        None,
        1,
    );
    let p1 = register_worker_with_config(
        &registry,
        format!("grpc://{}", dead_p1.addr()),
        WorkerType::Prefill,
        RuntimeType::TokenSpeed,
        None,
        3,
    );
    let d2 = register_worker_with_config(
        &registry,
        format!("grpc://127.0.0.1:{d2_port}"),
        WorkerType::Decode,
        RuntimeType::TokenSpeed,
        None,
        1,
    );
    let d1 = register_worker_with_config(
        &registry,
        format!("grpc://127.0.0.1:{d1_port}"),
        WorkerType::Decode,
        RuntimeType::TokenSpeed,
        None,
        1,
    );

    let policies = Arc::new(PolicyRegistry::new(PolicyConfig::RoundRobin));
    let _heard = hearing_deterministic_pairs_on_sides(&policies, &["prefill", "decode"], false);
    let deps = PipelineDeps::new(registry.clone(), policies, None, None, NO_DEADLINE);
    let pipeline = RequestPipeline::build(Endpoint::Completion, Mode::PrefillDecode, &deps)
        .expect("pd pipeline");
    let comps = components(registry).await;
    let retry = fast_retry_config(2);

    let response = complete(&pipeline, &comps, completion_request(false), Some(&retry)).await;
    assert_eq!(response.status(), http::StatusCode::OK);
    assert_eq!(p2_sched.started.load(Ordering::SeqCst), 1);
    assert_eq!(
        d1_sched.started.load(Ordering::SeqCst),
        1,
        "untouched decode D1 must remain untried after P1 fails acquisition"
    );
    assert_eq!(d2_sched.started.load(Ordering::SeqCst), 0);
    assert_eq!(breaker_failures(&p1), 1);
    assert_eq!(breaker_failures(&p2), 0);
    assert_eq!(breaker_failures(&d1), 0);
    assert_eq!(breaker_failures(&d2), 0);
}

#[tokio::test]
async fn pd_pair_full_healthy_decode_retries_other_pair_with_free_decode() {
    use crate::routers::common::pd_admission::{self, Tried};

    let _pd_on = pd_admission::disable_for_thread(false);
    for (label, use_gc) in [("grand_central", true), ("classic", false)] {
        let p1_sched = GatedScheduler::default();
        let p2_sched = GatedScheduler::default();
        let d2_sched = GatedScheduler::default();
        let d3_sched = GatedScheduler::default();
        let p1_port = spawn_stub(p1_sched.clone()).await;
        let p2_port = spawn_stub(p2_sched.clone()).await;
        let d2_port = spawn_stub(d2_sched.clone()).await;
        let d3_port = spawn_stub(d3_sched.clone()).await;
        let dead_d1 = RefusedAddress::reserve();

        let registry = Arc::new(WorkerRegistry::new());
        let windowed = |url: String, pairing: &str, threshold: u32| -> Arc<dyn Worker> {
            let worker: Arc<dyn Worker> = Arc::new(
                BasicWorkerBuilder::new(url)
                    .worker_type(WorkerType::Decode)
                    .connection_mode(ConnectionMode::Grpc)
                    .runtime_type(RuntimeType::TokenSpeed)
                    .model(ModelCard::new(MODEL))
                    .label("pairing_protocol", pairing)
                    .label("max_running_requests", "1")
                    .circuit_breaker_config(CircuitBreakerConfig {
                        failure_threshold: threshold,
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
            worker
        };
        let (p1, p2, d1, d2, d3) = if use_gc {
            // HearScorer picks the last row: register P2 before P1 and D3/D2 before dead D1.
            let p2 = register_paired_worker(
                &registry,
                format!("grpc://127.0.0.1:{p2_port}"),
                WorkerType::Prefill,
                RuntimeType::TokenSpeed,
                "pair-b",
                1,
            );
            let p1 = register_paired_worker(
                &registry,
                format!("grpc://127.0.0.1:{p1_port}"),
                WorkerType::Prefill,
                RuntimeType::TokenSpeed,
                "pair-a",
                1,
            );
            let d3 = windowed(format!("grpc://127.0.0.1:{d3_port}"), "pair-b", 1);
            let d2 = windowed(format!("grpc://127.0.0.1:{d2_port}"), "pair-a", 1);
            let d1 = windowed(format!("grpc://{}", dead_d1.addr()), "pair-a", 3);
            (p1, p2, d1, d2, d3)
        } else {
            // Classic RoundRobin starts at index 0: register P1/D1 first so attempt 0 hits P1/D1.
            let p1 = register_paired_worker(
                &registry,
                format!("grpc://127.0.0.1:{p1_port}"),
                WorkerType::Prefill,
                RuntimeType::TokenSpeed,
                "pair-a",
                1,
            );
            let p2 = register_paired_worker(
                &registry,
                format!("grpc://127.0.0.1:{p2_port}"),
                WorkerType::Prefill,
                RuntimeType::TokenSpeed,
                "pair-b",
                1,
            );
            let d1 = windowed(format!("grpc://{}", dead_d1.addr()), "pair-a", 3);
            let d2 = windowed(format!("grpc://127.0.0.1:{d2_port}"), "pair-a", 1);
            let d3 = windowed(format!("grpc://127.0.0.1:{d3_port}"), "pair-b", 1);
            (p1, p2, d1, d2, d3)
        };
        let Tried::Claimed(_full_d2) = pd_admission::try_admit_decode(&d2, 1) else {
            panic!("{label}: expected to fill D2's sole decode room");
        };
        assert!(!pd_admission::has_free_room(d2.as_ref()), "{label}");
        assert!(pd_admission::has_free_room(d3.as_ref()), "{label}");

        let policies = Arc::new(PolicyRegistry::new(PolicyConfig::RoundRobin));
        if use_gc {
            let _heard =
                hearing_deterministic_pairs_on_sides(&policies, &["prefill", "decode"], false);
        }
        let deps = PipelineDeps::new(registry.clone(), policies, None, None, NO_DEADLINE);
        let pipeline = RequestPipeline::build(Endpoint::Completion, Mode::PrefillDecode, &deps)
            .expect("pd pipeline");
        let comps = components(registry).await;
        let retry = fast_retry_config(2);

        let response = complete(&pipeline, &comps, completion_request(false), Some(&retry)).await;
        assert_eq!(
            response.status(),
            http::StatusCode::OK,
            "{label}: full healthy D2 must not keep P1 and revisit dead D1 while P2/D3 is free"
        );
        assert_eq!(p1_sched.started.load(Ordering::SeqCst), 0, "{label}");
        assert_eq!(p2_sched.started.load(Ordering::SeqCst), 1, "{label}");
        assert_eq!(d2_sched.started.load(Ordering::SeqCst), 0, "{label}");
        assert_eq!(d3_sched.started.load(Ordering::SeqCst), 1, "{label}");
        assert_eq!(breaker_failures(&d1), 1, "{label}");
        assert_eq!(
            (
                breaker_failures(&p1),
                breaker_failures(&p2),
                breaker_failures(&d2),
                breaker_failures(&d3)
            ),
            (0, 0, 0, 0),
            "{label}"
        );
    }
}

#[tokio::test]
async fn pd_pair_parallel_dispatch_internal_failure_notes_both_engines_for_retry() {
    let p1_sched = GatedScheduler {
        fail_internal: true,
        ..Default::default()
    };
    let p2_sched = GatedScheduler::default();
    let d1_sched = GatedScheduler {
        fail_after: Some(Duration::from_millis(10)),
        ..Default::default()
    };
    let d2_sched = GatedScheduler::default();
    let p1_port = spawn_stub(p1_sched.clone()).await;
    let p2_port = spawn_stub(p2_sched.clone()).await;
    let d1_port = spawn_stub(d1_sched.clone()).await;
    let d2_port = spawn_stub(d2_sched.clone()).await;

    let registry = Arc::new(WorkerRegistry::new());
    // HearScorer picks the last row: register P2/D2 first so attempt 0 picks P1/D1.
    let p2 = register_worker_with_config(
        &registry,
        format!("grpc://127.0.0.1:{p2_port}"),
        WorkerType::Prefill,
        RuntimeType::TokenSpeed,
        None,
        1,
    );
    let p1 = register_worker_with_config(
        &registry,
        format!("grpc://127.0.0.1:{p1_port}"),
        WorkerType::Prefill,
        RuntimeType::TokenSpeed,
        None,
        3,
    );
    let d2 = register_worker_with_config(
        &registry,
        format!("grpc://127.0.0.1:{d2_port}"),
        WorkerType::Decode,
        RuntimeType::TokenSpeed,
        None,
        1,
    );
    let d1 = register_worker_with_config(
        &registry,
        format!("grpc://127.0.0.1:{d1_port}"),
        WorkerType::Decode,
        RuntimeType::TokenSpeed,
        None,
        3,
    );

    let policies = Arc::new(PolicyRegistry::new(PolicyConfig::RoundRobin));
    let _heard = hearing_deterministic_pairs_on_sides(&policies, &["prefill", "decode"], false);
    let deps = PipelineDeps::new(registry.clone(), policies, None, None, NO_DEADLINE);
    let pipeline = RequestPipeline::build(Endpoint::Completion, Mode::PrefillDecode, &deps)
        .expect("pd pipeline");
    let comps = components(registry).await;
    let retry = RetryConfig {
        max_retries: 2,
        initial_backoff_ms: 40,
        max_backoff_ms: 40,
        backoff_multiplier: 1.0,
        jitter_factor: 0.0,
    };

    let response = complete(&pipeline, &comps, completion_request(false), Some(&retry)).await;
    assert_eq!(
        response.status(),
        http::StatusCode::OK,
        "parallel dispatch retry must note both P1 and D1 so attempt 1 avoids late-failing D1"
    );
    assert_eq!(p1_sched.started.load(Ordering::SeqCst), 1);
    assert_eq!(p2_sched.started.load(Ordering::SeqCst), 1);
    assert_eq!(d1_sched.started.load(Ordering::SeqCst), 1);
    assert_eq!(d2_sched.started.load(Ordering::SeqCst), 1);
    assert_eq!(breaker_failures(&p2), 0);
    assert_eq!(breaker_failures(&d2), 0);
    assert_eq!(d1.circuit_breaker_state(), CircuitState::Closed);
    let _ = p1;
}

#[tokio::test]
async fn pd_pair_acquisition_retries_report_explicit_attempt_number_to_engine() {
    #[derive(Debug)]
    struct AttemptScorer(Arc<Mutex<Vec<u8>>>);
    impl Lifecycle for AttemptScorer {}
    impl Scorer for AttemptScorer {
        fn name(&self) -> &'static str {
            "attempt-hear"
        }
        fn score(
            &self,
            facts: &RequestFacts<'_>,
            _: &[Candidate],
            _: &[u32],
            out: &mut [f32],
        ) -> TieBand {
            self.0.lock().expect("attempts lock").push(facts.attempt);
            let denom = out.len().max(1) as f32;
            for (pos, slot) in out.iter_mut().enumerate() {
                *slot = (pos + 1) as f32 / denom;
            }
            TieBand::NORMALIZED
        }
    }

    let p1_sched = GatedScheduler::default();
    let d3_sched = GatedScheduler::default();
    let p1_port = spawn_stub(p1_sched.clone()).await;
    let d3_port = spawn_stub(d3_sched.clone()).await;
    let dead_d1 = RefusedAddress::reserve();
    let dead_d2 = RefusedAddress::reserve();

    let registry = Arc::new(WorkerRegistry::new());
    let _p1 = register_worker_with_config(
        &registry,
        format!("grpc://127.0.0.1:{p1_port}"),
        WorkerType::Prefill,
        RuntimeType::TokenSpeed,
        None,
        1,
    );
    // AttemptScorer picks last: D1 fails attempt 0, D2 fails attempt 1, D3 succeeds attempt 2.
    let _d3 = register_worker_with_config(
        &registry,
        format!("grpc://127.0.0.1:{d3_port}"),
        WorkerType::Decode,
        RuntimeType::TokenSpeed,
        None,
        1,
    );
    let _d2 = register_worker_with_config(
        &registry,
        format!("grpc://{}", dead_d2.addr()),
        WorkerType::Decode,
        RuntimeType::TokenSpeed,
        None,
        3,
    );
    let _d1 = register_worker_with_config(
        &registry,
        format!("grpc://{}", dead_d1.addr()),
        WorkerType::Decode,
        RuntimeType::TokenSpeed,
        None,
        3,
    );

    let attempts = Arc::new(Mutex::new(Vec::new()));
    let kept = Arc::clone(&attempts);
    let mut stages = StageRegistry::builtin();
    stages
        .scorer("attempt-hear", move || {
            Box::new(AttemptScorer(Arc::clone(&kept)))
        })
        .expect("register attempt scorer");
    let mut doc = PolicySpec::pair_presets("round_robin", "round_robin").expect("pair presets");
    doc.generation = 1;
    doc.profiles.get_mut("decode").unwrap().score = vec!["attempt-hear".into()];
    doc.profiles.get_mut("decode").unwrap().pick = "best".into();
    let spec = AppliedSpec::validate_in(&doc, &stages, &[]).expect("valid spec");

    let policies = Arc::new(PolicyRegistry::new(PolicyConfig::RoundRobin));
    engine_on(&policies, spec);
    let deps = PipelineDeps::new(registry.clone(), policies, None, None, NO_DEADLINE);
    let pipeline = RequestPipeline::build(Endpoint::Completion, Mode::PrefillDecode, &deps)
        .expect("pd pipeline");
    let comps = components(registry).await;
    let retry = fast_retry_config(3);

    let response = complete(&pipeline, &comps, completion_request(false), Some(&retry)).await;
    assert_eq!(response.status(), http::StatusCode::OK);
    assert_eq!(
        *attempts.lock().expect("attempts lock"),
        vec![0, 1, 2],
        "third PD selection after two single-engine acquisition failures must report attempt 2"
    );
}

#[tokio::test]
async fn pd_pair_prefill_acquisition_retry_releases_decode_booking_before_backoff() {
    use std::sync::atomic::AtomicBool;

    use smg_grand_central::tracking::Side;
    use tokio::sync::Notify;

    #[derive(Debug)]
    struct ReleaseWatcher {
        prefill_failed: Arc<(AtomicBool, Notify)>,
        decode_released: Arc<(AtomicBool, Notify)>,
    }
    impl Lifecycle for ReleaseWatcher {
        fn hears(&self) -> EventSet {
            EventSet::LEASE
        }
        fn on_completed(&self, lease: &Lease, outcome: &Outcome) {
            if lease.side == Side::Prefill && outcome.status == 503 {
                self.prefill_failed.0.store(true, Ordering::SeqCst);
                self.prefill_failed.1.notify_waiters();
            }
        }
        fn on_released(&self, lease: &Lease, _: ReleaseReason) {
            if lease.side == Side::Decode {
                self.decode_released.0.store(true, Ordering::SeqCst);
                self.decode_released.1.notify_waiters();
            }
        }
    }
    impl Scorer for ReleaseWatcher {
        fn name(&self) -> &'static str {
            "release-watcher"
        }
        fn score(
            &self,
            _: &RequestFacts<'_>,
            _: &[Candidate],
            _: &[u32],
            out: &mut [f32],
        ) -> TieBand {
            let denom = out.len().max(1) as f32;
            for (pos, slot) in out.iter_mut().enumerate() {
                *slot = (pos + 1) as f32 / denom;
            }
            TieBand::NORMALIZED
        }
    }

    let p2_sched = GatedScheduler::default();
    let d1_sched = GatedScheduler::default();
    let p2_port = spawn_stub(p2_sched.clone()).await;
    let d1_port = spawn_stub(d1_sched.clone()).await;
    let dead_p1 = RefusedAddress::reserve();

    let registry = Arc::new(WorkerRegistry::new());
    let _p2 = register_worker_with_config(
        &registry,
        format!("grpc://127.0.0.1:{p2_port}"),
        WorkerType::Prefill,
        RuntimeType::TokenSpeed,
        None,
        1,
    );
    let _p1 = register_worker_with_config(
        &registry,
        format!("grpc://{}", dead_p1.addr()),
        WorkerType::Prefill,
        RuntimeType::TokenSpeed,
        None,
        3,
    );
    let _d1 = register_worker_with_config(
        &registry,
        format!("grpc://127.0.0.1:{d1_port}"),
        WorkerType::Decode,
        RuntimeType::TokenSpeed,
        None,
        1,
    );

    let prefill_failed = Arc::new((AtomicBool::new(false), Notify::new()));
    let decode_released = Arc::new((AtomicBool::new(false), Notify::new()));
    let (pf, dr) = (Arc::clone(&prefill_failed), Arc::clone(&decode_released));
    let mut stages = StageRegistry::builtin();
    stages
        .scorer("release-watcher", move || {
            Box::new(ReleaseWatcher {
                prefill_failed: Arc::clone(&pf),
                decode_released: Arc::clone(&dr),
            })
        })
        .expect("register release-watcher");
    let mut doc = PolicySpec::pair_presets("round_robin", "round_robin").expect("pair presets");
    doc.generation = 1;
    for side in ["prefill", "decode"] {
        let profile = doc.profiles.get_mut(side).expect("side profile");
        profile.score = vec!["release-watcher".into()];
        profile.pick = "best".into();
    }
    let spec = AppliedSpec::validate_in(&doc, &stages, &[]).expect("valid spec");

    let policies = Arc::new(PolicyRegistry::new(PolicyConfig::RoundRobin));
    engine_on(&policies, spec);
    let deps = PipelineDeps::new(registry.clone(), policies, None, None, NO_DEADLINE);
    let pipeline = Arc::new(
        RequestPipeline::build(Endpoint::Completion, Mode::PrefillDecode, &deps)
            .expect("pd pipeline"),
    );
    let comps = Arc::new(components(registry).await);
    let retry = RetryConfig {
        max_retries: 2,
        initial_backoff_ms: 400,
        max_backoff_ms: 400,
        backoff_multiplier: 1.0,
        jitter_factor: 0.0,
    };

    let (pipe, comp) = (Arc::clone(&pipeline), Arc::clone(&comps));
    #[expect(clippy::disallowed_methods, reason = "test driver awaited before exit")]
    let task = tokio::spawn(async move {
        complete(&pipe, &comp, completion_request(false), Some(&retry)).await
    });

    async fn wait_flag(pair: &(AtomicBool, Notify), limit: Duration) -> bool {
        let notified = pair.1.notified();
        tokio::pin!(notified);
        if pair.0.load(Ordering::SeqCst) {
            return true;
        }
        tokio::time::timeout(limit, notified).await.is_ok()
    }
    assert!(
        wait_flag(&prefill_failed, Duration::from_secs(5)).await,
        "prefill acquisition failure must report 503"
    );
    let released_before_backoff = wait_flag(&decode_released, Duration::from_millis(150)).await;
    assert!(
        released_before_backoff,
        "unused decode booking must be released before retry backoff sleep completes"
    );
    assert!(
        !task.is_finished(),
        "decode booking must drop while retry backoff is still sleeping"
    );

    let response = task.await.expect("pipeline task");
    assert_eq!(response.status(), http::StatusCode::OK);
    assert_eq!(p2_sched.started.load(Ordering::SeqCst), 1);
    assert_eq!(d1_sched.started.load(Ordering::SeqCst), 1);
}

#[tokio::test]
async fn pd_pair_sequential_prefill_internal_failure_leaves_unsent_decode_untried() {
    use crate::routers::common::pd_admission::{self, Tried};

    let _pd_on = pd_admission::disable_for_thread(false);
    let p1_sched = GatedScheduler {
        fail_internal: true,
        ..Default::default()
    };
    let p2_sched = GatedScheduler::default();
    let p3_sched = GatedScheduler::default();
    let d1_sched = GatedScheduler::default();
    let d2_sched = GatedScheduler::default();
    let p1_port = spawn_vllm_stub(p1_sched.clone()).await;
    let p2_port = spawn_vllm_stub(p2_sched.clone()).await;
    let p3_port = spawn_vllm_stub(p3_sched.clone()).await;
    let d1_port = spawn_vllm_stub(d1_sched.clone()).await;
    let d2_port = spawn_vllm_stub(d2_sched.clone()).await;

    let registry = Arc::new(WorkerRegistry::new());
    let windowed_decode = |url: String, pairing: &str| -> Arc<dyn Worker> {
        let worker: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new(url)
                .worker_type(WorkerType::Decode)
                .connection_mode(ConnectionMode::Grpc)
                .runtime_type(RuntimeType::Vllm)
                .model(ModelCard::new(MODEL))
                .label("pairing_protocol", pairing)
                .label("max_running_requests", "1")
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
        worker
    };

    // HearScorer picks last: register P3 (pair-b), P2 (pair-a), P1 (pair-a) so attempt 0 picks
    // P1/D1 and attempt 1 picks P2/D1 when D1 stays untried instead of forcing P3/full D2.
    let _p3 = register_paired_worker(
        &registry,
        format!("grpc://127.0.0.1:{p3_port}"),
        WorkerType::Prefill,
        RuntimeType::Vllm,
        "pair-b",
        1,
    );
    let _p2 = register_paired_worker(
        &registry,
        format!("grpc://127.0.0.1:{p2_port}"),
        WorkerType::Prefill,
        RuntimeType::Vllm,
        "pair-a",
        1,
    );
    let _p1 = register_paired_worker(
        &registry,
        format!("grpc://127.0.0.1:{p1_port}"),
        WorkerType::Prefill,
        RuntimeType::Vllm,
        "pair-a",
        3,
    );
    let d2 = windowed_decode(format!("grpc://127.0.0.1:{d2_port}"), "pair-b");
    let d1 = windowed_decode(format!("grpc://127.0.0.1:{d1_port}"), "pair-a");
    let Tried::Claimed(_full_d2) = pd_admission::try_admit_decode(&d2, 1) else {
        panic!("expected to fill D2's sole decode room");
    };
    assert!(pd_admission::has_free_room(d1.as_ref()));
    assert!(!pd_admission::has_free_room(d2.as_ref()));

    let policies = Arc::new(PolicyRegistry::new(PolicyConfig::RoundRobin));
    let _heard = hearing_deterministic_pairs_on_sides(&policies, &["prefill", "decode"], false);
    let deps = PipelineDeps::new(registry.clone(), policies, None, None, NO_DEADLINE);
    let pipeline = RequestPipeline::build(Endpoint::Completion, Mode::PrefillDecode, &deps)
        .expect("pd pipeline");
    let comps = components(registry).await;
    let retry = fast_retry_config(2);

    let response = tokio::time::timeout(
        Duration::from_secs(2),
        complete(&pipeline, &comps, completion_request(false), Some(&retry)),
    )
    .await
    .expect("sequential prefill failure must retry P2/D1 instead of blocking on full P3/D2");
    assert_eq!(
        response.status(),
        http::StatusCode::OK,
        "sequential prefill INTERNAL must leave unsent D1 untried and retry on P2/D1"
    );
    assert_eq!(p1_sched.started.load(Ordering::SeqCst), 1);
    assert_eq!(p2_sched.started.load(Ordering::SeqCst), 1);
    assert_eq!(p3_sched.started.load(Ordering::SeqCst), 0);
    assert_eq!(d1_sched.started.load(Ordering::SeqCst), 1);
    assert_eq!(d2_sched.started.load(Ordering::SeqCst), 0);
}

#[tokio::test]
async fn regular_single_worker_retries_report_explicit_attempt_numbers() {
    #[derive(Debug)]
    struct AttemptScorer(Arc<Mutex<Vec<u8>>>);
    impl Lifecycle for AttemptScorer {}
    impl Scorer for AttemptScorer {
        fn name(&self) -> &'static str {
            "attempt-hear"
        }
        fn score(
            &self,
            facts: &RequestFacts<'_>,
            _: &[Candidate],
            _: &[u32],
            out: &mut [f32],
        ) -> TieBand {
            self.0.lock().expect("attempts lock").push(facts.attempt);
            out.fill(1.0);
            TieBand::NORMALIZED
        }
    }

    for (label, dispatch_failure) in [("ingress", false), ("dispatch", true)] {
        let registry = Arc::new(WorkerRegistry::new());
        let (url, dead) = if dispatch_failure {
            let sched = GatedScheduler {
                fail_always: true,
                ..Default::default()
            };
            (
                format!("grpc://127.0.0.1:{}", spawn_stub(sched).await),
                None,
            )
        } else {
            let dead = RefusedAddress::reserve();
            (format!("grpc://{}", dead.addr()), Some(dead))
        };
        let _worker = register_worker_with_config(
            &registry,
            url,
            WorkerType::Regular,
            RuntimeType::TokenSpeed,
            None,
            10,
        );

        let attempts = Arc::new(Mutex::new(Vec::new()));
        let kept = Arc::clone(&attempts);
        let mut stages = StageRegistry::builtin();
        stages
            .scorer("attempt-hear", move || {
                Box::new(AttemptScorer(Arc::clone(&kept)))
            })
            .expect("register attempt scorer");
        let doc: PolicySpec = serde_json::from_str(
            r#"{"apiVersion":"smg.policy/v1","generation":1,"profiles":{"p":{"score":["attempt-hear"],"pick":"best"}}}"#,
        )
        .expect("regular policy spec");
        let spec = AppliedSpec::validate_in(&doc, &stages, &[]).expect("valid spec");

        let policies = Arc::new(PolicyRegistry::new(PolicyConfig::RoundRobin));
        engine_on(&policies, spec);
        let deps = PipelineDeps::new(registry.clone(), policies, None, None, NO_DEADLINE);
        let pipeline = RequestPipeline::build(Endpoint::Completion, Mode::Regular, &deps)
            .expect("regular pipeline");
        let comps = components(registry).await;
        let retry = fast_retry_config(4);

        let response = complete(&pipeline, &comps, completion_request(false), Some(&retry)).await;
        drop(dead);
        assert_ne!(response.status(), http::StatusCode::OK, "{label}");
        assert_eq!(
            *attempts.lock().expect("attempts lock"),
            vec![0, 1, 2, 3],
            "{label}: single-worker regular retries must report attempts 1, 2, 3 instead of 1, 1, 1"
        );
    }
}

#[tokio::test]
async fn pd_pair_after_prefill_decode_repick_reports_explicit_attempt_number() {
    #[derive(Debug)]
    struct AttemptScorer(Arc<Mutex<Vec<u8>>>);
    impl Lifecycle for AttemptScorer {}
    impl Scorer for AttemptScorer {
        fn name(&self) -> &'static str {
            "attempt-hear"
        }
        fn score(
            &self,
            facts: &RequestFacts<'_>,
            _: &[Candidate],
            _: &[u32],
            out: &mut [f32],
        ) -> TieBand {
            self.0.lock().expect("attempts lock").push(facts.attempt);
            let denom = out.len().max(1) as f32;
            for (pos, slot) in out.iter_mut().enumerate() {
                *slot = (pos + 1) as f32 / denom;
            }
            TieBand::NORMALIZED
        }
    }

    let p1_sched = GatedScheduler::default();
    let d3_sched = GatedScheduler::default();
    let p1_port = spawn_vllm_stub(p1_sched.clone()).await;
    let d3_port = spawn_vllm_stub(d3_sched.clone()).await;
    let dead_d1 = RefusedAddress::reserve();
    let dead_d2 = RefusedAddress::reserve();

    let registry = Arc::new(WorkerRegistry::new());
    let _p1 = register_worker_with_config(
        &registry,
        format!("grpc://127.0.0.1:{p1_port}"),
        WorkerType::Prefill,
        RuntimeType::Vllm,
        None,
        1,
    );
    let _d3 = register_worker_with_config(
        &registry,
        format!("grpc://127.0.0.1:{d3_port}"),
        WorkerType::Decode,
        RuntimeType::Vllm,
        None,
        1,
    );
    let _d2 = register_worker_with_config(
        &registry,
        format!("grpc://{}", dead_d2.addr()),
        WorkerType::Decode,
        RuntimeType::Vllm,
        None,
        3,
    );
    let _d1 = register_worker_with_config(
        &registry,
        format!("grpc://{}", dead_d1.addr()),
        WorkerType::Decode,
        RuntimeType::Vllm,
        None,
        3,
    );

    let attempts = Arc::new(Mutex::new(Vec::new()));
    let kept = Arc::clone(&attempts);
    let mut stages = StageRegistry::builtin();
    stages
        .scorer("attempt-hear", move || {
            Box::new(AttemptScorer(Arc::clone(&kept)))
        })
        .expect("register attempt scorer");
    let mut doc = PolicySpec::pair_presets("round_robin", "round_robin").expect("pair presets");
    doc.generation = 1;
    doc.plans.pd_pair.decode = DecodePick::AfterPrefill;
    doc.profiles.get_mut("decode").unwrap().score = vec!["attempt-hear".into()];
    doc.profiles.get_mut("decode").unwrap().pick = "best".into();
    let spec = AppliedSpec::validate_in(&doc, &stages, &[]).expect("valid spec");

    let policies = Arc::new(PolicyRegistry::new(PolicyConfig::RoundRobin));
    engine_on(&policies, spec);
    let deps = PipelineDeps::new(registry.clone(), policies, None, None, NO_DEADLINE);
    let pipeline = RequestPipeline::build(Endpoint::Completion, Mode::PrefillDecode, &deps)
        .expect("pd pipeline");
    let comps = components(registry).await;
    let retry = fast_retry_config(3);

    let response = complete(&pipeline, &comps, completion_request(false), Some(&retry)).await;
    assert_eq!(response.status(), http::StatusCode::OK);
    assert_eq!(
        *attempts.lock().expect("attempts lock"),
        vec![0, 1, 2, 2],
        "AfterPrefill decode re-pick on attempt 2 must report attempt 2 instead of tried.len().div_ceil(2) == 1"
    );
}

#[tokio::test]
async fn pd_pair_open_breaker_on_dead_decode_still_steers_past_full_healthy_decode() {
    use crate::routers::common::pd_admission::{self, Tried};

    let _pd_on = pd_admission::disable_for_thread(false);
    let p1_sched = GatedScheduler::default();
    let p2_sched = GatedScheduler::default();
    let d2_sched = GatedScheduler::default();
    let d3_sched = GatedScheduler::default();
    let p1_port = spawn_stub(p1_sched.clone()).await;
    let p2_port = spawn_stub(p2_sched.clone()).await;
    let d2_port = spawn_stub(d2_sched.clone()).await;
    let d3_port = spawn_stub(d3_sched.clone()).await;
    let dead_d1 = RefusedAddress::reserve();

    let registry = Arc::new(WorkerRegistry::new());
    let windowed = |url: String, pairing: &str, threshold: u32| -> Arc<dyn Worker> {
        let worker: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new(url)
                .worker_type(WorkerType::Decode)
                .connection_mode(ConnectionMode::Grpc)
                .runtime_type(RuntimeType::TokenSpeed)
                .model(ModelCard::new(MODEL))
                .label("pairing_protocol", pairing)
                .label("max_running_requests", "1")
                .circuit_breaker_config(CircuitBreakerConfig {
                    failure_threshold: threshold,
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
        worker
    };

    // HearScorer picks the last row: register P2 before P1 and D3/D2 before dead D1.
    // D1 has failure_threshold=1 so its breaker opens after the first failed dial.
    let p2 = register_paired_worker(
        &registry,
        format!("grpc://127.0.0.1:{p2_port}"),
        WorkerType::Prefill,
        RuntimeType::TokenSpeed,
        "pair-b",
        1,
    );
    let p1 = register_paired_worker(
        &registry,
        format!("grpc://127.0.0.1:{p1_port}"),
        WorkerType::Prefill,
        RuntimeType::TokenSpeed,
        "pair-a",
        1,
    );
    let d3 = windowed(format!("grpc://127.0.0.1:{d3_port}"), "pair-b", 1);
    let d2 = windowed(format!("grpc://127.0.0.1:{d2_port}"), "pair-a", 1);
    let d1 = windowed(format!("grpc://{}", dead_d1.addr()), "pair-a", 1);
    let Tried::Claimed(_full_d2) = pd_admission::try_admit_decode(&d2, 1) else {
        panic!("expected to fill D2's sole decode room");
    };
    assert!(!pd_admission::has_free_room(d2.as_ref()));
    assert!(pd_admission::has_free_room(d3.as_ref()));

    let policies = Arc::new(PolicyRegistry::new(PolicyConfig::RoundRobin));
    let _heard = hearing_deterministic_pairs_on_sides(&policies, &["prefill", "decode"], false);
    let deps = PipelineDeps::new(registry.clone(), policies, None, None, NO_DEADLINE);
    let pipeline = RequestPipeline::build(Endpoint::Completion, Mode::PrefillDecode, &deps)
        .expect("pd pipeline");
    let comps = components(registry).await;
    let retry = fast_retry_config(2);

    let response = tokio::time::timeout(
        Duration::from_secs(2),
        complete(&pipeline, &comps, completion_request(false), Some(&retry)),
    )
    .await
    .expect("opening D1's breaker must not disable retry steering onto free P2/D3");
    assert_eq!(
        response.status(),
        http::StatusCode::OK,
        "retry must pick P2/D3 instead of shedding on P1/full-D2 after D1's breaker opens"
    );
    assert_eq!(
        d1.circuit_breaker_state(),
        CircuitState::Open,
        "D1 breaker must be open"
    );
    assert_eq!(breaker_failures(&d1), 1);
    assert_eq!(p1_sched.started.load(Ordering::SeqCst), 0);
    assert_eq!(p2_sched.started.load(Ordering::SeqCst), 1);
    assert_eq!(d2_sched.started.load(Ordering::SeqCst), 0);
    assert_eq!(d3_sched.started.load(Ordering::SeqCst), 1);
    assert_eq!(
        (
            breaker_failures(&p1),
            breaker_failures(&p2),
            breaker_failures(&d2),
            breaker_failures(&d3)
        ),
        (0, 0, 0, 0)
    );
}
