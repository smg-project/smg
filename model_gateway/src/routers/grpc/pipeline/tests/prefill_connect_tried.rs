use smg_grand_central::{
    document::{AppliedSpec, Pairing, PolicySpec},
    engine::{Candidate, RequestFacts, Scorer, TieBand},
    stages::{Lifecycle, StageRegistry},
};
use smg_worker::{
    connection::engine::{EngineConnectError, EngineConnection, EngineConnector, ZmqLink},
    test_support::RefusedAddress,
    worker::EngineDial,
};
use tokio::sync::Barrier;

use super::*;
use crate::{
    config::{PdPairingMode, PolicyConfig, PowerOfTwoLoadMetric},
    policies::PolicyRegistry,
    routers::{
        common::placement::tests::{engine_on, engine_registry, placing},
        grpc::backend_client::BackendConnector,
    },
};

#[derive(Debug)]
struct CountingConnector(Arc<AtomicUsize>);

#[async_trait::async_trait]
impl EngineConnector for CountingConnector {
    async fn connect_grpc(
        &self,
        url: &str,
        rt: RuntimeType,
    ) -> Result<Arc<dyn EngineConnection>, EngineConnectError> {
        BackendConnector::shared().connect_grpc(url, rt).await
    }

    async fn connect_grpc_with(
        &self,
        url: &str,
        rt: RuntimeType,
        dial: &EngineDial,
    ) -> Result<Arc<dyn EngineConnection>, EngineConnectError> {
        self.0.fetch_add(1, Ordering::SeqCst);
        BackendConnector::shared()
            .connect_grpc_with(url, rt, dial)
            .await
    }

    async fn connect_zmq(&self, link: ZmqLink) -> Result<Arc<dyn EngineConnection>, String> {
        BackendConnector::shared().connect_zmq(link).await
    }

    async fn dial_grpc(&self, url: &str, timeout: Duration) -> Result<(), String> {
        BackendConnector::shared().dial_grpc(url, timeout).await
    }
}

fn pd_worker(
    port: u16,
    worker_type: WorkerType,
    threshold: u32,
    pairing: Option<&str>,
) -> BasicWorkerBuilder {
    let mut builder = BasicWorkerBuilder::new(format!("grpc://127.0.0.1:{port}"))
        .worker_type(worker_type)
        .connection_mode(ConnectionMode::Grpc)
        .runtime_type(RuntimeType::TokenSpeed)
        .model(ModelCard::new(MODEL))
        .circuit_breaker_config(CircuitBreakerConfig {
            failure_threshold: threshold,
            success_threshold: 1,
            timeout_duration: Duration::from_secs(60),
            window_duration: Duration::from_secs(60),
        })
        .health_config(HealthCheckConfig {
            disable_health_check: true,
            ..Default::default()
        });
    if let Some(group) = pairing {
        builder = builder.label("pairing_protocol", group);
    }
    builder
}

fn bump_load(worker: &Arc<dyn Worker>, n: usize) {
    for _ in 0..n {
        worker.increment_load();
    }
}

fn pd_pipeline(registry: &Arc<WorkerRegistry>, policies: Arc<PolicyRegistry>) -> RequestPipeline {
    let deps = PipelineDeps::new(
        Arc::clone(registry),
        policies,
        None,
        None,
        Duration::from_secs(60),
    );
    RequestPipeline::build(Endpoint::Completion, Mode::PrefillDecode, &deps).expect("PD pipeline")
}

fn classic_least_load_policies(pairing: PdPairingMode) -> Arc<PolicyRegistry> {
    let policies = PolicyRegistry::new(PolicyConfig::PowerOfTwo {
        load_metric: PowerOfTwoLoadMetric::LeastRequests,
    })
    .with_pd_pairing_mode(pairing);
    Arc::new(policies)
}

fn engine_least_load_policies(pairing: PdPairingMode) -> Arc<PolicyRegistry> {
    let policies = engine_registry().with_pd_pairing_mode(pairing);
    let mut document =
        PolicySpec::pair_presets("power_of_two", "power_of_two").expect("pair presets");
    document.plans.pd_pair.pairing = match pairing {
        PdPairingMode::Off => Pairing::Off,
        PdPairingMode::Lenient => Pairing::Lenient,
        PdPairingMode::Strict => Pairing::Strict,
    };
    engine_on(
        &policies,
        AppliedSpec::validate(&document).expect("valid pair document"),
    );
    Arc::new(policies)
}

#[derive(Clone, Copy, Debug)]
enum PrefillFailure {
    DialRefused,
    PreDialRefusal,
}

async fn assert_uncontacted_decode_stays_untried(
    policies: Arc<PolicyRegistry>,
    failure_kind: PrefillFailure,
    label: &str,
) {
    let arrived = Arc::new(Barrier::new(2));
    let release = Arc::new(Barrier::new(2));
    let p0_port = spawn_stub(GatedScheduler {
        fail_always: true,
        call_barrier: Some((Arc::clone(&arrived), Arc::clone(&release))),
        ..Default::default()
    })
    .await;
    let d0_port = spawn_stub(GatedScheduler {
        fail_always: true,
        ..Default::default()
    })
    .await;
    let p2_seen = Arc::new(Mutex::new(Vec::new()));
    let p2_port = spawn_stub(GatedScheduler {
        seen_request_ids: Arc::clone(&p2_seen),
        ..Default::default()
    })
    .await;
    let d1_seen = Arc::new(Mutex::new(Vec::new()));
    let d1_port = spawn_stub(GatedScheduler {
        seen_request_ids: Arc::clone(&d1_seen),
        ..Default::default()
    })
    .await;
    let refused_port = match failure_kind {
        PrefillFailure::DialRefused => None,
        PrefillFailure::PreDialRefusal => Some(spawn_stub(GatedScheduler::default()).await),
    };
    let dead_p1_addr = RefusedAddress::reserve();
    let dead_d2_addr = RefusedAddress::reserve();
    let d2_dials = Arc::new(AtomicUsize::new(0));

    let registry = Arc::new(WorkerRegistry::new());
    register_side_with_breaker(&registry, p0_port, WorkerType::Prefill, 5);
    register_side_with_breaker(&registry, d0_port, WorkerType::Decode, 5);

    let pipeline = pd_pipeline(&registry, policies);
    let components = components(Arc::clone(&registry)).await;
    let retry = fast_retry_config(3);

    let (response, (p1_bad, d1_healthy)) =
        tokio::join!(run_completion(pipeline, components, &retry), async {
            tokio::time::timeout(CASE_CAP, arrived.wait())
                .await
                .expect("attempt 0 reaches P0");
            let p1_bad: Arc<dyn Worker> = match failure_kind {
                PrefillFailure::DialRefused => {
                    Arc::new(pd_worker(dead_p1_addr.port(), WorkerType::Prefill, 1, None).build())
                }
                PrefillFailure::PreDialRefusal => Arc::new(
                    pd_worker(refused_port.expect("port"), WorkerType::Prefill, 1, None)
                        .api_key("made-up\nkey")
                        .build(),
                ),
            };
            let p2_healthy: Arc<dyn Worker> =
                Arc::new(pd_worker(p2_port, WorkerType::Prefill, 5, None).build());
            bump_load(&p2_healthy, 3);
            let d1_healthy: Arc<dyn Worker> =
                Arc::new(pd_worker(d1_port, WorkerType::Decode, 5, None).build());
            let d2_dead: Arc<dyn Worker> = Arc::new(
                pd_worker(dead_d2_addr.port(), WorkerType::Decode, 5, None)
                    .engine_connector(Arc::new(CountingConnector(Arc::clone(&d2_dials))))
                    .build(),
            );
            bump_load(&d2_dead, 3);
            for worker in [&p1_bad, &p2_healthy, &d1_healthy, &d2_dead] {
                registry
                    .register(Arc::clone(worker))
                    .expect("register retry candidate");
            }
            tokio::time::timeout(CASE_CAP, release.wait())
                .await
                .expect("release P0");
            (p1_bad, d1_healthy)
        });

    assert_eq!(
        response.status(),
        http::StatusCode::OK,
        "{label}: uncontacted D1 must stay untried instead of steering onto dead D2"
    );
    assert_eq!(calls_seen(&p2_seen), 1, "{label}: P2 must serve attempt 2");
    assert_eq!(calls_seen(&d1_seen), 1, "{label}: D1 must serve attempt 2");
    assert_eq!(
        d2_dials.load(Ordering::SeqCst),
        0,
        "{label}: dead D2 must never be dialed"
    );
    assert_eq!(d1_healthy.circuit_breaker_state(), CircuitState::Closed);
    let expected_p1_state = match failure_kind {
        PrefillFailure::DialRefused => CircuitState::Open,
        PrefillFailure::PreDialRefusal => CircuitState::Closed,
    };
    assert_eq!(p1_bad.circuit_breaker_state(), expected_p1_state, "{label}");
}

#[tokio::test]
async fn failed_prefill_connect_keeps_uncontacted_decode_untried() {
    for (label, policies, failure_kind) in [
        (
            "grand-central dial failure",
            Arc::new(placing("power_of_two")),
            PrefillFailure::DialRefused,
        ),
        (
            "classic dial failure",
            classic_least_load_policies(PdPairingMode::Off),
            PrefillFailure::DialRefused,
        ),
        (
            "grand-central pre-dial refusal",
            Arc::new(placing("power_of_two")),
            PrefillFailure::PreDialRefusal,
        ),
        (
            "classic pre-dial refusal",
            classic_least_load_policies(PdPairingMode::Off),
            PrefillFailure::PreDialRefusal,
        ),
    ] {
        assert_uncontacted_decode_stays_untried(policies, failure_kind, label).await;
    }
}

#[tokio::test]
async fn failed_decode_connect_excludes_decode_and_switches_pairing_group() {
    for (label, policies, disjoint_groups) in [
        (
            "grand-central same group",
            engine_least_load_policies(PdPairingMode::Off),
            false,
        ),
        (
            "classic same group",
            classic_least_load_policies(PdPairingMode::Off),
            false,
        ),
        (
            "grand-central disjoint pairing groups",
            engine_least_load_policies(PdPairingMode::Strict),
            true,
        ),
        (
            "classic disjoint pairing groups",
            classic_least_load_policies(PdPairingMode::Strict),
            true,
        ),
    ] {
        let arrived = Arc::new(Barrier::new(2));
        let release = Arc::new(Barrier::new(2));
        let p0_port = spawn_stub(GatedScheduler {
            fail_always: true,
            call_barrier: Some((Arc::clone(&arrived), Arc::clone(&release))),
            ..Default::default()
        })
        .await;
        let d0_port = spawn_stub(GatedScheduler {
            fail_always: true,
            ..Default::default()
        })
        .await;
        let p1_port = spawn_stub(GatedScheduler::default()).await;
        let p2_port = spawn_stub(GatedScheduler::default()).await;
        let d2_seen = Arc::new(Mutex::new(Vec::new()));
        let d2_port = spawn_stub(GatedScheduler {
            seen_request_ids: Arc::clone(&d2_seen),
            ..Default::default()
        })
        .await;
        let dead_d1_addr = RefusedAddress::reserve();
        let d1_dials = Arc::new(AtomicUsize::new(0));

        let g0 = disjoint_groups.then_some("group-0");
        let ga = disjoint_groups.then_some("group-a");
        let gb = disjoint_groups.then_some("group-b");

        let registry = Arc::new(WorkerRegistry::new());
        for (port, role) in [
            (p0_port, WorkerType::Prefill),
            (d0_port, WorkerType::Decode),
        ] {
            registry
                .register(Arc::new(pd_worker(port, role, 1, g0).build()))
                .expect("register initial pair");
        }

        let pipeline = pd_pipeline(&registry, policies);
        let components = components(Arc::clone(&registry)).await;
        let retry = fast_retry_config(3);

        let response = tokio::join!(run_completion(pipeline, components, &retry), async {
            tokio::time::timeout(CASE_CAP, arrived.wait())
                .await
                .expect("attempt 0 reaches P0");
            let p1_healthy: Arc<dyn Worker> =
                Arc::new(pd_worker(p1_port, WorkerType::Prefill, 5, ga).build());
            let d1_dead: Arc<dyn Worker> = Arc::new(
                pd_worker(dead_d1_addr.port(), WorkerType::Decode, 5, ga)
                    .engine_connector(Arc::new(CountingConnector(Arc::clone(&d1_dials))))
                    .build(),
            );
            let d2_healthy: Arc<dyn Worker> =
                Arc::new(pd_worker(d2_port, WorkerType::Decode, 5, gb).build());
            bump_load(&d2_healthy, 3);
            registry.register(p1_healthy).expect("register P1");
            registry.register(d1_dead).expect("register dead D1");
            registry.register(d2_healthy).expect("register healthy D2");
            if disjoint_groups {
                let p2_healthy: Arc<dyn Worker> =
                    Arc::new(pd_worker(p2_port, WorkerType::Prefill, 5, gb).build());
                bump_load(&p2_healthy, 3);
                registry.register(p2_healthy).expect("register P2");
            }
            tokio::time::timeout(CASE_CAP, release.wait())
                .await
                .expect("release P0");
        })
        .0;

        assert_eq!(
            response.status(),
            http::StatusCode::OK,
            "{label}: failed decode connect must exclude D1 and move to healthy D2"
        );
        assert_eq!(
            d1_dials.load(Ordering::SeqCst),
            1,
            "{label}: dead D1 must be dialed once and then excluded"
        );
        assert_eq!(calls_seen(&d2_seen), 1, "{label}: D2 must serve attempt 2");
    }
}

#[tokio::test]
async fn dispatched_pair_stream_failure_excludes_both_sides() {
    let arrived = Arc::new(Barrier::new(2));
    let release = Arc::new(Barrier::new(2));
    let p0_seen = Arc::new(Mutex::new(Vec::new()));
    let p0_port = spawn_stub(GatedScheduler {
        seen_request_ids: Arc::clone(&p0_seen),
        ..Default::default()
    })
    .await;
    let d0_seen = Arc::new(Mutex::new(Vec::new()));
    let d0_port = spawn_stub(GatedScheduler {
        fail_mid_stream: true,
        call_barrier: Some((Arc::clone(&arrived), Arc::clone(&release))),
        seen_request_ids: Arc::clone(&d0_seen),
        ..Default::default()
    })
    .await;
    let p1_seen = Arc::new(Mutex::new(Vec::new()));
    let p1_port = spawn_stub(GatedScheduler {
        seen_request_ids: Arc::clone(&p1_seen),
        ..Default::default()
    })
    .await;
    let d1_seen = Arc::new(Mutex::new(Vec::new()));
    let d1_port = spawn_stub(GatedScheduler {
        seen_request_ids: Arc::clone(&d1_seen),
        ..Default::default()
    })
    .await;

    let registry = Arc::new(WorkerRegistry::new());
    register_side_with_breaker(&registry, p0_port, WorkerType::Prefill, 5);
    register_side_with_breaker(&registry, d0_port, WorkerType::Decode, 5);

    let pipeline = pd_pipeline(&registry, Arc::new(placing("power_of_two")));
    let components = components(Arc::clone(&registry)).await;
    let retry = fast_retry_config(2);

    let response = tokio::join!(run_completion(pipeline, components, &retry), async {
        tokio::time::timeout(CASE_CAP, arrived.wait())
            .await
            .expect("attempt 0 reaches D0");
        let p1_healthy: Arc<dyn Worker> =
            Arc::new(pd_worker(p1_port, WorkerType::Prefill, 5, None).build());
        let d1_healthy: Arc<dyn Worker> =
            Arc::new(pd_worker(d1_port, WorkerType::Decode, 5, None).build());
        bump_load(&p1_healthy, 3);
        bump_load(&d1_healthy, 3);
        registry.register(p1_healthy).expect("register P1");
        registry.register(d1_healthy).expect("register D1");
        tokio::time::timeout(CASE_CAP, release.wait())
            .await
            .expect("release D0");
    })
    .0;

    assert_eq!(response.status(), http::StatusCode::OK);
    assert_eq!(calls_seen(&p0_seen), 1, "P0 must be excluded on retry");
    assert_eq!(calls_seen(&d0_seen), 1, "D0 must be excluded on retry");
    assert_eq!(calls_seen(&p1_seen), 1, "P1 must serve retry");
    assert_eq!(calls_seen(&d1_seen), 1, "D1 must serve retry");
}

#[tokio::test]
async fn pd_retries_pass_monotonic_attempt_numbers_across_prefill_connect_failures() {
    #[derive(Debug)]
    struct RecordAttempts(Arc<Mutex<Vec<(u8, usize)>>>);

    impl Lifecycle for RecordAttempts {}

    impl Scorer for RecordAttempts {
        fn name(&self) -> &'static str {
            "record-attempts"
        }

        fn score(
            &self,
            facts: &RequestFacts<'_>,
            candidates: &[Candidate],
            kept: &[u32],
            out: &mut [f32],
        ) -> TieBand {
            self.0
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .push((facts.attempt, facts.tried.len()));
            for (slot, &row) in out.iter_mut().zip(kept) {
                let load = candidates[row as usize].in_flight as f32;
                *slot = 1.0 / (1.0 + load);
            }
            TieBand(0.0)
        }
    }

    let seen_attempts = Arc::new(Mutex::new(Vec::new()));
    let mut stages = StageRegistry::builtin();
    let recorded = Arc::clone(&seen_attempts);
    stages
        .scorer("record-attempts", move || {
            Box::new(RecordAttempts(Arc::clone(&recorded)))
        })
        .expect("register scorer");

    let mut document =
        PolicySpec::pair_presets("power_of_two", "power_of_two").expect("pair presets");
    let prefill = document
        .profiles
        .get_mut("prefill")
        .expect("prefill profile");
    prefill.score = vec!["record-attempts".into()];
    prefill.pick = "best".into();
    let policies = engine_registry();
    engine_on(
        &policies,
        AppliedSpec::validate_in(&document, &stages, &[]).expect("valid document"),
    );

    let arrived = Arc::new(Barrier::new(2));
    let release = Arc::new(Barrier::new(2));
    let p0_port = spawn_stub(GatedScheduler {
        fail_always: true,
        call_barrier: Some((Arc::clone(&arrived), Arc::clone(&release))),
        ..Default::default()
    })
    .await;
    let d0_port = spawn_stub(GatedScheduler {
        fail_always: true,
        ..Default::default()
    })
    .await;
    let p3_port = spawn_stub(GatedScheduler::default()).await;
    let d1_seen = Arc::new(Mutex::new(Vec::new()));
    let d1_port = spawn_stub(GatedScheduler {
        seen_request_ids: Arc::clone(&d1_seen),
        ..Default::default()
    })
    .await;
    let dead_p1 = RefusedAddress::reserve();
    let dead_p2 = RefusedAddress::reserve();
    let dead_d2 = RefusedAddress::reserve();

    let registry = Arc::new(WorkerRegistry::new());
    register_side_with_breaker(&registry, p0_port, WorkerType::Prefill, 5);
    register_side_with_breaker(&registry, d0_port, WorkerType::Decode, 5);

    let pipeline = pd_pipeline(&registry, Arc::new(policies));
    let components = components(Arc::clone(&registry)).await;
    let retry = fast_retry_config(4);

    let response = tokio::join!(run_completion(pipeline, components, &retry), async {
        tokio::time::timeout(CASE_CAP, arrived.wait())
            .await
            .expect("attempt 0 reaches P0");
        let p1_dead: Arc<dyn Worker> =
            Arc::new(pd_worker(dead_p1.port(), WorkerType::Prefill, 5, None).build());
        let p2_dead: Arc<dyn Worker> =
            Arc::new(pd_worker(dead_p2.port(), WorkerType::Prefill, 5, None).build());
        bump_load(&p2_dead, 1);
        let p3_healthy: Arc<dyn Worker> =
            Arc::new(pd_worker(p3_port, WorkerType::Prefill, 5, None).build());
        bump_load(&p3_healthy, 2);
        let d1_healthy: Arc<dyn Worker> =
            Arc::new(pd_worker(d1_port, WorkerType::Decode, 5, None).build());
        let d2_dead: Arc<dyn Worker> =
            Arc::new(pd_worker(dead_d2.port(), WorkerType::Decode, 5, None).build());
        bump_load(&d2_dead, 3);
        for worker in [&p1_dead, &p2_dead, &p3_healthy, &d1_healthy, &d2_dead] {
            registry
                .register(Arc::clone(worker))
                .expect("register candidate");
        }
        tokio::time::timeout(CASE_CAP, release.wait())
            .await
            .expect("release P0");
    })
    .0;

    assert_eq!(response.status(), http::StatusCode::OK);
    assert_eq!(calls_seen(&d1_seen), 1);
    let attempts = seen_attempts
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .clone();
    assert_eq!(
        attempts,
        vec![(0, 0), (1, 2), (2, 3), (3, 4)],
        "attempt must advance 0..=3 while tried omits uncontacted D1"
    );
}
