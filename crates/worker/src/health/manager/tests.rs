use std::{
    collections::HashMap,
    sync::{
        atomic::{AtomicBool, AtomicUsize, Ordering},
        Arc,
    },
};

use crate::{connection::engine::RankSet, worker::EngineConnectError};

#[test]
fn the_engine_id_is_re_read_after_a_failure_while_pending_without_one_or_until_confirmed() {
    let worker = |kv_engine_id: Option<&str>| -> Arc<dyn Worker> {
        let mut builder = BasicWorkerBuilder::new("grpc://p:1")
            .worker_type(WorkerType::Prefill)
            .connection_mode(ConnectionMode::Grpc)
            .runtime_type(RuntimeType::Vllm)
            .kv_connector("MooncakeConnector");
        if let Some(id) = kv_engine_id {
            builder = builder.kv_engine_id(id);
        }
        Arc::new(builder.build())
    };
    let with_id = worker(Some("eng"));
    let without_id = worker(None);
    let unconfirmed = worker(Some("eng"));
    unconfirmed.set_kv_engine_id_confirmed(false);
    let cases = [
        (WorkerStatus::Failed, &with_id, true),
        (WorkerStatus::NotReady, &with_id, true),
        (WorkerStatus::Pending, &with_id, false),
        (WorkerStatus::Pending, &without_id, true),
        (WorkerStatus::Ready, &with_id, false),
        (WorkerStatus::Ready, &without_id, false),
        (WorkerStatus::Ready, &unconfirmed, true),
        (WorkerStatus::Draining, &unconfirmed, false),
    ];
    for (status, worker, expected) in cases {
        assert_eq!(
            engine_id_may_be_stale(status, worker.as_ref()),
            expected,
            "{status:?} with id {:?}",
            worker.kv_engine_id()
        );
    }
}

#[tokio::test]
#[expect(
    clippy::disallowed_methods,
    reason = "the held connections live for the duration of the test"
)]
async fn a_hanging_engine_id_read_expires_and_keeps_the_previous_id() {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind a loopback listener");
    let port = listener.local_addr().expect("listener address").port();
    let hold = tokio::spawn(async move {
        let mut held = Vec::new();
        loop {
            if let Ok((socket, _)) = listener.accept().await {
                held.push(socket);
            }
        }
    });
    let worker: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new(format!("grpc://127.0.0.1:{port}"))
            .worker_type(WorkerType::Prefill)
            .connection_mode(ConnectionMode::Grpc)
            .runtime_type(RuntimeType::Vllm)
            .kv_connector("MooncakeConnector")
            .kv_engine_id("eng-old")
            .build(),
    );

    let started = std::time::Instant::now();
    refresh_kv_engine_id_after_recovery(&worker, Duration::from_millis(300)).await;

    assert!(
        started.elapsed() < Duration::from_secs(5),
        "the re-read must be bounded by the timeout"
    );
    assert_eq!(worker.kv_engine_id().as_deref(), Some("eng-old"));
    assert!(!worker.kv_engine_id_confirmed());
    assert!(engine_id_may_be_stale(WorkerStatus::Ready, worker.as_ref()));
    hold.abort();
}

#[test]
fn nixl_push_mesh_import_waits_for_the_owner_on_a_port_change() {
    use crate::test_support::labels_of;

    let url = "grpc://remote:1";
    let labels = labels_of(&[
        ("nixl_side_channel_host", "remote"),
        ("nixl_side_channel_port", "5600"),
        ("nixl_tp_size", "8"),
        ("nixl_pp_size", "1"),
    ]);
    let owner = BasicWorkerBuilder::new(url)
        .connection_mode(ConnectionMode::Grpc)
        .runtime_type(RuntimeType::Vllm)
        .worker_type(WorkerType::Prefill)
        .kv_connector("NixlPushConnector")
        .kv_engine_id("old")
        .kv_role("kv_producer")
        .labels(labels.clone())
        .build();
    let registry = WorkerRegistry::new();
    let mut publication = crate::registry::RemoteWorkerState {
        worker_id: "peer-p".into(),
        model_id: "m".into(),
        url: url.into(),
        health: false,
        version: 1,
        spec: serde_json::to_vec(&owner.metadata().spec).unwrap(),
    };
    let legacy = labels_of(&[
        ("data_parallel_size", "1"),
        ("kv_connector", "NixlPushConnector"),
        ("kv_role", "kv_producer"),
        ("kv_engine_id", "old"),
    ]);
    let pinned = WorkerRegistry::new();
    let mut explicit = publication.clone();
    explicit.spec = crate::registry::RemoteWorkerState::encode_spec(&owner).unwrap();
    let old_reader: WorkerSpec = serde_json::from_slice(&explicit.spec).unwrap();
    assert_eq!(old_reader.labels, labels);
    pinned.on_remote_worker_state(&explicit);
    let restored = pinned.get_by_url(url).unwrap();
    NixlPushEndpoint::check_recovery(restored.metadata(), &legacy).unwrap();

    registry.on_remote_worker_state(&publication);
    let id = registry.get_id_by_url(url).unwrap();
    let imported = registry.get(&id).unwrap();
    assert_eq!(imported.status(), WorkerStatus::NotReady);
    assert!(NixlPushEndpoint::check_recovery(imported.metadata(), &legacy).is_err());
    let mut report = labels;
    report.extend(labels_of(&[
        ("kv_connector", "NixlPushConnector"),
        ("kv_role", "kv_producer"),
        ("kv_engine_id", "new"),
    ]));
    NixlPushEndpoint::check_recovery(imported.metadata(), &report).unwrap();
    report.insert("nixl_side_channel_port".into(), "5601".into());
    assert_eq!(
        NixlPushEndpoint::check_recovery(imported.metadata(), &report),
        Err("nixl_side_channel_port")
    );
    imported.set_kv_engine_id_confirmed(false);
    registry
        .hold_for_kv_refresh(&id, imported.revision())
        .unwrap();
    publication.health = true;
    registry.on_remote_worker_state(&publication);
    assert_eq!(registry.get(&id).unwrap().status(), WorkerStatus::NotReady);

    let mut updated = (*owner.metadata().spec).clone();
    updated
        .labels
        .insert("nixl_side_channel_port".into(), "5601".into());
    updated.kv_engine_id = Some("new".into());
    publication.version += 1;
    publication.spec = serde_json::to_vec(&updated).unwrap();
    registry.on_remote_worker_state(&publication);
    let fresh = registry.get(&id).unwrap();
    NixlPushEndpoint::check_recovery(fresh.metadata(), &report).unwrap();
    for _ in 0..fresh.metadata().health_config.success_threshold {
        registry.probe_outcome(&id, true, fresh.revision(), fresh.status());
    }
    assert_eq!(fresh.status(), WorkerStatus::Ready);
    assert_eq!(fresh.kv_engine_id().as_deref(), Some("new"));

    registry.hold_for_kv_refresh(&id, fresh.revision()).unwrap();
    registry.on_remote_worker_state(&publication);
    assert_eq!(registry.get(&id).unwrap().status(), WorkerStatus::NotReady);
    updated.health.disable_health_check = Some(true);
    updated
        .labels
        .insert("nixl_side_channel_port".into(), "5602".into());
    publication.version += 1;
    publication.spec = serde_json::to_vec(&updated).unwrap();
    registry.on_remote_worker_state(&publication);
    let unprobed = registry.get(&id).unwrap();
    assert!(unprobed.metadata().health_config.disable_health_check);
    assert_eq!(
        unprobed.metadata().spec.labels["nixl_side_channel_port"],
        "5602"
    );
    assert_eq!(unprobed.status(), WorkerStatus::Ready);
}

#[test]
fn nixl_push_provider_accepts_a_compatible_role_on_recovery() {
    use crate::test_support::labels_of;

    for (kind, pinned, wrong) in [
        (WorkerType::Decode, "kv_consumer", "kv_producer"),
        (WorkerType::Prefill, "kv_producer", "kv_consumer"),
    ] {
        let worker = BasicWorkerBuilder::new("grpc://w:1")
            .connection_mode(ConnectionMode::Grpc)
            .runtime_type(RuntimeType::Vllm)
            .worker_type(kind)
            .kv_connector("NixlPushConnector")
            .kv_role(pinned)
            .provider_managed_kv(true)
            .build();
        let mut report = labels_of(&[
            ("kv_connector", "NixlPushConnector"),
            ("kv_role", "kv_both"),
            ("kv_engine_id", "live"),
        ]);
        NixlPushEndpoint::check_recovery(worker.metadata(), &report).unwrap();
        report.insert("kv_role".into(), wrong.into());
        assert!(NixlPushEndpoint::check_recovery(worker.metadata(), &report).is_err());
    }
}

#[test]
fn nixl_push_recovery_compares_the_normalized_dp_width() {
    use crate::test_support::labels_of;

    let labels = labels_of(&[("dp_size", "1")]);
    let worker = BasicWorkerBuilder::new("grpc://d:1")
        .connection_mode(ConnectionMode::Grpc)
        .runtime_type(RuntimeType::Vllm)
        .worker_type(WorkerType::Decode)
        .kv_connector("NixlPushConnector")
        .kv_role("kv_consumer")
        .labels(labels.clone())
        .discovered_labels(labels)
        .build();
    let mut report = labels_of(&[
        ("kv_connector", "NixlPushConnector"),
        ("kv_role", "kv_consumer"),
        ("kv_engine_id", "new"),
        ("data_parallel_size", "1"),
    ]);
    NixlPushEndpoint::check_recovery(worker.metadata(), &report).unwrap();
    report.insert("data_parallel_size".into(), "2".into());
    assert!(NixlPushEndpoint::check_recovery(worker.metadata(), &report).is_err());
    report.insert("dp_size".into(), "1".into());
    NixlPushEndpoint::check_recovery(worker.metadata(), &report).unwrap();
}

#[tokio::test]
async fn a_recovery_probe_holds_a_nixl_push_switch_for_the_full_report() {
    use crate::test_support::labels_of;

    for (field, change, pinned) in [
        ("kv_connector", Some("NixlPushConnector"), false),
        ("kv_role", Some("kv_both"), false),
        ("nixl_side_channel_host", Some("replacement"), false),
        ("nixl_side_channel_port", Some("5601"), false),
        ("nixl_tp_size", Some("8"), false),
        ("nixl_pp_size", Some("2"), false),
        ("dp_size", Some("2"), false),
        ("nixl_side_channel_port", None, false),
        ("nixl_side_channel_port", Some("5601"), true),
        ("nixl_tp_size", None, true),
    ] {
        let connector = if field == "kv_connector" {
            "NixlConnector"
        } else {
            "NixlPushConnector"
        };
        let labels = labels_of(&[
            ("nixl_side_channel_host", "d"),
            ("nixl_side_channel_port", "5600"),
            ("nixl_tp_size", "1"),
            ("nixl_pp_size", "1"),
        ]);
        let mut discovered = labels.clone();
        discovered.insert("kv_role".into(), "kv_consumer".into());
        let mut fresh = discovered.clone();
        if pinned {
            discovered.remove(field);
        }
        fresh.insert("kv_connector".into(), connector.into());
        let same_id = pinned && field == "nixl_tp_size";
        let engine_id = if same_id { "old" } else { "new" };
        fresh.insert("kv_engine_id".into(), engine_id.into());
        if let Some(value) = change {
            fresh.insert(field.into(), value.into());
        } else {
            fresh.remove(field);
        }
        let connection = GatedProbeConnection::new(true, None, None);
        let mut report = Some(fresh);
        let initial_status = match field {
            "kv_role" => WorkerStatus::Pending,
            "nixl_side_channel_host" => WorkerStatus::Ready,
            _ => WorkerStatus::NotReady,
        };
        let worker: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("grpc://d:1")
                .connection_mode(ConnectionMode::Grpc)
                .runtime_type(RuntimeType::Vllm)
                .worker_type(WorkerType::Decode)
                .kv_connector(connector)
                .kv_role("kv_consumer")
                .kv_engine_id("old")
                .labels(labels)
                .discovered_labels(discovered)
                .engine_connection(connection.clone())
                .engine_connector(Arc::new(GatedProbeConnector(connection.clone())))
                .health_config(HealthCheckConfig {
                    success_threshold: 1,
                    ..HealthCheckConfig::default()
                })
                .status(initial_status)
                .build(),
        );
        let registry = Arc::new(WorkerRegistry::new());
        let id = registry.register(Arc::clone(&worker)).unwrap();
        // A sink that only handles ordinary probes leaves the hold to the local registry.
        let legacy = RecordingSink::answering(ProbeAnswer::Stale);
        let sink: &dyn HealthSink = if pinned { registry.as_ref() } else { &legacy };
        // For explicit coordinates, fail the first read, then recover. For discovered
        // coordinates, fail the read after the change has already been detected.
        for attempt in 0..2 {
            if attempt == usize::from(pinned) {
                *connection.0.server_report.lock() = report.take();
            }
            let queue = RecordedQueue::default();
            let now = tokio::time::Instant::now();
            let mut probes = ProbeFutures::new();
            queue_due_probes(
                &registry,
                None,
                &test_config(),
                &mut DeadlineSchedule::from([(id.clone(), now)]),
                &mut HashSet::new(),
                &mut probes,
                now,
            );
            let completion = probes.next().await.expect("recovery probe");
            assert!(completion.probe_result.is_ok());
            let answer =
                apply_probe_completion(&registry, sink, completion, None, Some(&queue)).await;
            if same_id && attempt == 1 {
                assert!(worker.is_available(), "{field}");
                assert!(worker.kv_engine_id_confirmed());
                break;
            }
            if initial_status == WorkerStatus::Ready && attempt == 0 {
                assert_eq!(
                    answer,
                    ProbeAnswer::Moved {
                        old: WorkerStatus::Ready,
                        new: WorkerStatus::NotReady
                    }
                );
            } else {
                assert_eq!(answer, ProbeAnswer::Stood(worker.status()), "{field}");
            }
            assert!(queue.get_status(worker.url()).is_some(), "{field}");
            if pinned && attempt == 1 {
                assert_eq!(worker.kv_engine_id().as_deref(), Some("new"));
                assert_eq!(worker.metadata().spec.kv_engine_id.as_deref(), Some("old"));
            } else {
                assert_eq!(worker.kv_engine_id().as_deref(), Some("old"), "{field}");
                assert!(!worker.kv_engine_id_confirmed(), "{field}");
            }
            assert!(!worker.is_available(), "{field}");
        }
    }
}

#[tokio::test]
async fn the_engine_id_read_connects_through_the_workers_connector() {
    let connector = Arc::new(CountingConnector::default());
    let worker = BasicWorkerBuilder::new("grpc://p:1")
        .worker_type(WorkerType::Prefill)
        .connection_mode(ConnectionMode::Grpc)
        .engine_connector(Arc::clone(&connector) as Arc<dyn EngineConnector>)
        .build();

    let unanswered = read_kv_engine_id(&worker).await.unwrap_err();
    assert_eq!(connector.connects(), 1);
    assert!(
        unanswered.starts_with("Failed to fetch gRPC server info: "),
        "{unanswered}"
    );
    assert!(worker.engine_connection_if_initialized().is_none());

    let bare = <builder::BasicWorkerBuilder>::new("grpc://p:1")
        .worker_type(WorkerType::Prefill)
        .connection_mode(ConnectionMode::Grpc)
        .build();
    let refused = read_kv_engine_id(&bare).await.unwrap_err();
    assert_eq!(
        refused,
        format!("Failed to connect to gRPC: {NO_ENGINE_CONNECTOR}")
    );
}

#[derive(Debug)]
struct EchoingConnector;

#[async_trait]
impl EngineConnector for EchoingConnector {
    async fn connect_grpc(
        &self,
        base_url: &str,
        _runtime: RuntimeType,
    ) -> Result<Arc<dyn EngineConnection>, EngineConnectError> {
        Err(EngineConnectError::failed(base_url))
    }

    async fn connect_zmq(&self, link: ZmqLink) -> Result<Arc<dyn EngineConnection>, String> {
        Err(link.base_url)
    }

    async fn dial_grpc(&self, base_url: &str, _timeout: Duration) -> Result<(), String> {
        Err(base_url.to_string())
    }
}

#[tokio::test]
async fn the_engine_id_read_dials_the_base_address_of_a_rank_row() {
    let connector = || Arc::new(EchoingConnector) as Arc<dyn EngineConnector>;
    let rank_row = BasicWorkerBuilder::new("grpc://p:1")
        .worker_type(WorkerType::Prefill)
        .connection_mode(ConnectionMode::Grpc)
        .dp_config(1, 2)
        .engine_connector(connector())
        .build();
    assert_eq!(rank_row.url(), "grpc://p:1@1");
    assert_eq!(
        read_kv_engine_id(&rank_row).await.unwrap_err(),
        "Failed to connect to gRPC: grpc://p:1"
    );

    let http_named = BasicWorkerBuilder::new("http://p:1")
        .worker_type(WorkerType::Prefill)
        .connection_mode(ConnectionMode::Grpc)
        .engine_connector(connector())
        .build();
    assert_eq!(
        read_kv_engine_id(&http_named).await.unwrap_err(),
        "Failed to connect to gRPC: grpc://p:1"
    );
}

#[derive(Debug)]
struct RevokingConnector {
    registry: Arc<PoolBackendTlsRegistry>,
    connects: AtomicUsize,
}

#[async_trait]
impl EngineConnector for RevokingConnector {
    async fn connect_grpc(
        &self,
        _base_url: &str,
        _runtime: RuntimeType,
    ) -> Result<Arc<dyn EngineConnection>, EngineConnectError> {
        self.connects.fetch_add(1, Ordering::SeqCst);
        self.registry
            .replace_snapshot(HashMap::new(), HashSet::new());
        Ok(Arc::new(NoEngine))
    }

    async fn connect_zmq(&self, link: ZmqLink) -> Result<Arc<dyn EngineConnection>, String> {
        Err(link.base_url)
    }

    async fn dial_grpc(&self, _base_url: &str, _timeout: Duration) -> Result<(), String> {
        Ok(())
    }
}

#[tokio::test]
async fn the_engine_id_read_asks_nothing_once_the_pool_revokes_plaintext() {
    let registry = Arc::new(PoolBackendTlsRegistry::new());
    let pool = InferencePoolKey::new("ml", "grpc-pool").expect("a pool key");
    let plaintext = HashSet::from([pool.clone()]);
    registry.replace_snapshot(HashMap::new(), plaintext);
    let connector = Arc::new(RevokingConnector {
        registry: Arc::clone(&registry),
        connects: AtomicUsize::new(0),
    });
    let worker = BasicWorkerBuilder::new("grpc://p:1")
        .worker_type(WorkerType::Prefill)
        .connection_mode(ConnectionMode::Grpc)
        .api_key("made-up-key")
        .engine_connector(Arc::clone(&connector) as Arc<dyn EngineConnector>)
        .http_client_policy_guard(PoolTlsPolicyGuard::plaintext(registry, pool))
        .build();

    for connects in [1, 1] {
        let refused = read_kv_engine_id(&worker).await.unwrap_err();
        assert_eq!(refused, STALE_POOL_TLS_POLICY);
        assert_eq!(connector.connects.load(Ordering::SeqCst), connects);
    }
}

use async_trait::async_trait;
use base64::{engine::general_purpose::STANDARD as BASE64_STANDARD, Engine as _};
use http::{header::AUTHORIZATION, HeaderMap};
use tokio::sync::watch;

use super::*;
use crate::{
    connection::{
        backend_tls::{PoolBackendTlsRegistry, PoolTlsPolicyGuard},
        engine::{
            AdminAnswer, EngineConnection, EngineConnectionCache, EngineConnector, HealthAnswer,
            LoadRecordStream, ZmqLink,
        },
        http_client::LazyHttpClient,
    },
    health::{
        circuit_breaker::{CircuitBreakerConfig, CircuitState},
        resilience::ResolvedResilience,
    },
    identity::{
        basic::{BasicWorker, ConnectionMode, RuntimeType, Worker, WorkerMetadata, WorkerType},
        builder,
        error::WorkerError,
    },
    inference_pool::InferencePoolKey,
    jobs::WorkerRegistrationMode,
    model_card::ModelCard,
    test_support::{
        counting_url_and_metadata_reads, BasicWorkerBuilder, CountingConnector, NoEngine,
        RefusedAddress, ScriptedAnswers, WorkerRegistry,
    },
    worker::{HealthCheckConfig, WorkerSpec, WorkerStatus},
};

fn make_worker(url: &str, success_threshold: u32, failure_threshold: u32) -> Arc<dyn Worker> {
    Arc::new(
        BasicWorkerBuilder::new(url)
            .worker_type(WorkerType::Regular)
            .health_config(HealthCheckConfig {
                success_threshold,
                failure_threshold,
                timeout_secs: 1,
                check_interval_secs: 1,
                disable_health_check: false,
                drain_settle_secs: 0,
            })
            .build(),
    )
}

fn test_config() -> WorkerManagerConfig {
    WorkerManagerConfig {
        default_check_interval_secs: 5,
        remove_unhealthy: UnhealthyRemovalScope::Disabled,
    }
}

fn config_removing(scope: UnhealthyRemovalScope) -> WorkerManagerConfig {
    WorkerManagerConfig {
        remove_unhealthy: scope,
        ..test_config()
    }
}

fn registry_with_a_failed_worker() -> (Arc<WorkerRegistry>, WorkerId) {
    let registry = Arc::new(WorkerRegistry::new());
    let failed_worker = make_worker("http://failed:1", 2, 3);
    failed_worker.set_status(WorkerStatus::Failed);
    let failed_id = registry.register(failed_worker).unwrap();
    (registry, failed_id)
}

fn passing_probe(worker_id: WorkerId, worker: &Arc<dyn Worker>) -> ProbeCompletion {
    ProbeCompletion {
        worker_id,
        worker: Arc::clone(worker),
        expected_revision: worker.revision(),
        launched_status: WorkerStatus::NotReady,
        launched_at: tokio::time::Instant::now(),
        probe_result: Ok(()),
        probe_contact: liveness::contact_failure_seq(worker).map(|seq| (seq, liveness::now_ms())),
        http2_downgraded: false,
        needs_kv_refresh: false,
    }
}

/// The probes promote a demoted worker through `apply_probe_completion`, not `transition_status`,
/// so that path must put the open circuit breaker on trial too, or a restarted engine stays
/// unroutable until the breaker's timeout.
#[tokio::test]
#[tracing_test::traced_test]
async fn a_passing_probe_run_readmits_a_demoted_worker_with_its_breaker_on_trial() {
    let registry = Arc::new(WorkerRegistry::new());
    let worker = make_worker("http://w:1", 1, 1);
    let worker_id = registry.register(worker.clone()).unwrap();
    worker.set_status(WorkerStatus::Ready);

    for _ in 0..CircuitBreakerConfig::DEFAULT.failure_threshold {
        worker.record_circuit_breaker_outcome(false);
    }
    assert_eq!(worker.circuit_breaker_state(), CircuitState::Open);
    worker.set_status(WorkerStatus::NotReady);
    assert!(!worker.is_available());

    let completion = passing_probe(worker_id, &worker);
    let applied = apply_probe_completion(&registry, &*registry, completion, None, None).await;
    assert!(matches!(
        applied,
        ProbeAnswer::Moved {
            old: WorkerStatus::NotReady,
            new: WorkerStatus::Ready
        }
    ));
    assert!(logs_contain("Worker status transition"));
    assert!(logs_contain("new=Ready"));
    assert_eq!(worker.status(), WorkerStatus::Ready);
    assert_eq!(
        worker.circuit_breaker_state(),
        CircuitState::HalfOpen,
        "the promotion puts the open breaker on trial instead of leaving it to its timeout"
    );
    assert!(
        worker.is_available(),
        "a worker promoted by its probes is routable at once, its breaker on trial"
    );
}

fn discovered_worker(url: &str) -> Arc<dyn Worker> {
    discovered_worker_with(
        url,
        HealthCheckConfig {
            success_threshold: 1,
            failure_threshold: 1,
            timeout_secs: 1,
            check_interval_secs: 1,
            disable_health_check: false,
            drain_settle_secs: 0,
        },
    )
}

fn discovered_worker_with(url: &str, health: HealthCheckConfig) -> Arc<dyn Worker> {
    Arc::new(
        BasicWorkerBuilder::new(url)
            .worker_type(WorkerType::Regular)
            .health_config(health)
            .labels(HashMap::from([(
                "max_num_seqs".to_string(),
                "256".to_string(),
            )]))
            .discovered_labels(HashMap::from([(
                "max_num_seqs".to_string(),
                "256".to_string(),
            )]))
            .build(),
    )
}

#[test]
fn labels_follow_the_engine_for_local_self_hosted_workers_only() {
    let registry = Arc::new(WorkerRegistry::new());
    let local = discovered_worker("http://local:1");
    let local_id = registry.register(local.clone()).unwrap();
    assert!(labels_follow_the_engine(&registry, &local_id, &local));

    let undiscovered = make_worker("http://local:2", 1, 1);
    let undiscovered_id = registry.register(undiscovered.clone()).unwrap();
    assert!(labels_follow_the_engine(
        &registry,
        &undiscovered_id,
        &undiscovered
    ));

    let external: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("https://provider.example")
            .runtime_type(RuntimeType::External)
            .build(),
    );
    let external_id = registry.register(external.clone()).unwrap();
    assert!(!labels_follow_the_engine(
        &registry,
        &external_id,
        &external
    ));

    let zmq: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("ipc:///tmp/engine.sock")
            .connection_mode(ConnectionMode::Zmq)
            .build(),
    );
    let zmq_id = registry.register(zmq.clone()).unwrap();
    assert!(labels_follow_the_engine(&registry, &zmq_id, &zmq));

    registry.on_remote_worker_state(&crate::registry::RemoteWorkerState {
        worker_id: "peer-w1".to_string(),
        model_id: "m".to_string(),
        url: "http://remote:1".to_string(),
        health: true,
        version: 1,
        spec: vec![],
    });
    let mesh_id = registry.get_id_by_url("http://remote:1").unwrap();
    let mesh = registry.get(&mesh_id).unwrap();
    assert!(!labels_follow_the_engine(&registry, &mesh_id, &mesh));
}

#[tokio::test]
async fn a_transition_into_ready_submits_a_label_refresh() {
    let registry = Arc::new(WorkerRegistry::new());
    let job_queue = Arc::new(RecordedQueue::default());

    let worker = discovered_worker("http://local:7");
    worker.set_status(WorkerStatus::NotReady);
    let worker_id = registry.register(worker.clone()).unwrap();
    let completion = passing_probe(worker_id, &worker);
    let applied =
        apply_probe_completion(&registry, &*registry, completion, None, Some(&*job_queue)).await;
    assert!(matches!(
        applied,
        ProbeAnswer::Moved {
            old: WorkerStatus::NotReady,
            new: WorkerStatus::Ready
        }
    ));
    assert!(
        job_queue.get_status("http://local:7").is_some(),
        "a refresh job was submitted for the worker that came into service"
    );
    assert_eq!(worker.status(), WorkerStatus::Ready);
    assert!(
        worker.is_available(),
        "a worker promoted by its probes is routable at once"
    );
}

#[tokio::test]
async fn a_worker_registered_without_labels_is_refreshed_when_it_comes_into_service() {
    let registry = Arc::new(WorkerRegistry::new());
    let job_queue = Arc::new(RecordedQueue::default());

    let worker = make_worker("http://local:8", 1, 1);
    assert!(worker.metadata().discovered_labels.is_empty());
    worker.set_status(WorkerStatus::NotReady);
    let worker_id = registry.register(worker.clone()).unwrap();
    let completion = passing_probe(worker_id, &worker);
    let applied =
        apply_probe_completion(&registry, &*registry, completion, None, Some(&*job_queue)).await;
    assert!(matches!(
        applied,
        ProbeAnswer::Moved {
            old: WorkerStatus::NotReady,
            new: WorkerStatus::Ready
        }
    ));
    assert!(
        job_queue.get_status("http://local:8").is_some(),
        "a worker whose registration discovered nothing is refreshed all the same"
    );
}

#[tokio::test]
async fn the_health_manager_asks_as_health() {
    let registry = Arc::new(WorkerRegistry::new());
    let url = "http://worker:8000";
    let worker = make_worker(url, 1, 1);
    let id = registry.register(Arc::clone(&worker)).unwrap();
    let revision = worker.revision();
    let removals = RecordedJobs::default();
    let refreshes = RecordedQueue::default();

    submit_removal_job(
        &registry,
        &id,
        url,
        revision,
        &removals,
        UnhealthyRemovalScope::AllLocal,
    )
    .await;
    submit_label_refresh(&worker, &refreshes).await;

    assert_eq!(
        *removals.0.lock(),
        [(
            url.to_string(),
            id.as_str().to_string(),
            revision,
            WorkerJobAsker::Health
        )]
    );
    assert_eq!(
        refreshes.get_status(url).unwrap().asker,
        Some(WorkerJobAsker::Health)
    );
}

#[derive(Clone)]
struct HeldJob {
    job_type: &'static str,
    asker: Option<WorkerJobAsker>,
}

#[derive(Default)]
struct RecordedQueue {
    held: parking_lot::Mutex<HashMap<String, HeldJob>>,
    kept: parking_lot::Mutex<Vec<(String, WorkerJobAsker)>>,
}

impl RecordedQueue {
    fn hold_url_for_tests(&self, url: &str, job_type: &'static str) {
        self.held.lock().insert(
            url.to_string(),
            HeldJob {
                job_type,
                asker: None,
            },
        );
    }

    fn kept_for(&self, url: &str) -> bool {
        self.kept.lock().iter().any(|(kept, _)| kept == url)
    }

    fn get_status(&self, url: &str) -> Option<HeldJob> {
        self.held.lock().get(url).cloned()
    }
}

#[async_trait]
impl WorkerJobs for RecordedQueue {
    async fn refresh_worker_labels(
        &self,
        url: String,
        asker: WorkerJobAsker,
    ) -> Result<bool, String> {
        let mut held = self.held.lock();
        if held.contains_key(&url) {
            self.kept.lock().push((url, asker));
            return Ok(false);
        }
        held.insert(
            url,
            HeldJob {
                job_type: "RefreshWorkerLabels",
                asker: Some(asker),
            },
        );
        Ok(true)
    }

    async fn add_worker(
        &self,
        _spec: WorkerSpec,
        _mode: WorkerRegistrationMode,
        _asker: WorkerJobAsker,
    ) -> Result<bool, String> {
        Ok(true)
    }

    async fn remove_workers_at(
        &self,
        _url: String,
        _guards: Vec<(WorkerId, u64)>,
        _asker: WorkerJobAsker,
    ) -> Result<(), String> {
        Ok(())
    }

    fn job_in_flight(&self, url: &str) -> bool {
        self.held.lock().contains_key(url)
    }
}

type Removal = (String, String, u64, WorkerJobAsker);

#[derive(Default)]
struct RecordedJobs(parking_lot::Mutex<Vec<Removal>>);

#[async_trait]
impl WorkerJobs for RecordedJobs {
    async fn refresh_worker_labels(
        &self,
        _url: String,
        _asker: WorkerJobAsker,
    ) -> Result<bool, String> {
        Ok(true)
    }

    async fn add_worker(
        &self,
        _spec: WorkerSpec,
        _mode: WorkerRegistrationMode,
        _asker: WorkerJobAsker,
    ) -> Result<bool, String> {
        Ok(true)
    }

    async fn remove_workers_at(
        &self,
        url: String,
        guards: Vec<(WorkerId, u64)>,
        asker: WorkerJobAsker,
    ) -> Result<(), String> {
        let mut removals = self.0.lock();
        for (worker_id, revision) in guards {
            removals.push((
                url.clone(),
                worker_id.as_str().to_string(),
                revision,
                asker.clone(),
            ));
        }
        Ok(())
    }

    fn job_in_flight(&self, _url: &str) -> bool {
        false
    }
}

#[tokio::test]
async fn a_worker_that_fails_under_a_removal_scope_is_handed_over_by_id_and_revision() {
    let registry = Arc::new(WorkerRegistry::new());
    let worker = make_worker("http://w:1", 2, 1);
    let worker_id = registry.register(worker.clone()).unwrap();
    let revision = worker.revision();
    let recorded = RecordedJobs::default();
    let jobs: &dyn WorkerJobs = &recorded;
    let removal = Some((jobs, UnhealthyRemovalScope::AllLocal));
    let failed_probe = || ProbeCompletion {
        worker_id: worker_id.clone(),
        worker: worker.clone(),
        expected_revision: revision,
        launched_status: WorkerStatus::Pending,
        launched_at: tokio::time::Instant::now(),
        probe_result: Err(WorkerError::HealthCheckFailed {
            url: worker.url().to_string(),
            reason: "refused".to_string(),
        }),
        probe_contact: None,
        http2_downgraded: false,
        needs_kv_refresh: false,
    };

    for _ in 1..10 {
        let applied =
            apply_probe_completion(&registry, &*registry, failed_probe(), removal, None).await;
        assert!(matches!(applied, ProbeAnswer::Stood(_)));
    }
    assert!(
        recorded.0.lock().is_empty(),
        "a pending worker is not removed"
    );
    let applied =
        apply_probe_completion(&registry, &*registry, failed_probe(), removal, None).await;
    assert!(matches!(
        applied,
        ProbeAnswer::Moved {
            old: WorkerStatus::Pending,
            new: WorkerStatus::Failed
        }
    ));
    assert_eq!(
        *recorded.0.lock(),
        vec![(
            worker.base_url().to_string(),
            worker_id.as_str().to_string(),
            revision,
            WorkerJobAsker::Health,
        )]
    );
}

fn make_zmq_worker(url: &str) -> Arc<dyn Worker> {
    Arc::new(
        BasicWorkerBuilder::new(url)
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Zmq)
            .build(),
    )
}

fn probed_worker(url: &str, connection_mode: ConnectionMode) -> Arc<dyn Worker> {
    Arc::new(
        BasicWorkerBuilder::new(url)
            .worker_type(WorkerType::Regular)
            .connection_mode(connection_mode)
            .health_config(HealthCheckConfig {
                success_threshold: 1,
                failure_threshold: 1,
                timeout_secs: 1,
                check_interval_secs: 3600,
                disable_health_check: false,
                drain_settle_secs: 0,
            })
            .build(),
    )
}

fn probed_worker_with(
    url: &str,
    connection_mode: ConnectionMode,
    success_threshold: u32,
    check_interval_secs: u64,
) -> Arc<dyn Worker> {
    probed_worker_with_timeout(
        url,
        connection_mode,
        success_threshold,
        check_interval_secs,
        1,
    )
}

fn probed_worker_with_timeout(
    url: &str,
    connection_mode: ConnectionMode,
    success_threshold: u32,
    check_interval_secs: u64,
    timeout_secs: u64,
) -> Arc<dyn Worker> {
    Arc::new(
        BasicWorkerBuilder::new(url)
            .worker_type(WorkerType::Regular)
            .connection_mode(connection_mode)
            .health_config(HealthCheckConfig {
                success_threshold,
                failure_threshold: 1,
                timeout_secs,
                check_interval_secs,
                disable_health_check: false,
                drain_settle_secs: 0,
            })
            .build(),
    )
}

fn unprobed_worker(url: &str) -> Arc<dyn Worker> {
    Arc::new(
        BasicWorkerBuilder::new(url)
            .worker_type(WorkerType::Regular)
            .health_config(HealthCheckConfig {
                disable_health_check: true,
                ..HealthCheckConfig::default()
            })
            .build(),
    )
}

async fn start_health_stub(serving: Arc<AtomicBool>, hits: Arc<AtomicUsize>) -> String {
    let app = axum::Router::new().route(
        "/health",
        axum::routing::get(move || {
            let serving = serving.clone();
            let hits = hits.clone();
            async move {
                hits.fetch_add(1, Ordering::SeqCst);
                if serving.load(Ordering::SeqCst) {
                    StatusCode::OK
                } else {
                    StatusCode::SERVICE_UNAVAILABLE
                }
            }
        }),
    );
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind stub");
    let addr = listener.local_addr().expect("stub address");
    #[expect(
        clippy::disallowed_methods,
        reason = "test stub server lives for the duration of the test process"
    )]
    tokio::spawn(async move {
        axum::serve(listener, app).await.expect("stub serve");
    });
    format!("http://{addr}")
}

#[tokio::test]
async fn maybe_start_skips_when_health_disabled_and_no_pending_zmq() {
    let registry = Arc::new(WorkerRegistry::new());
    let worker = make_worker("http://w:1", 2, 3);
    worker.set_status(WorkerStatus::Ready);
    registry.register(worker).unwrap();

    let manager = WorkerManager::maybe_start(
        registry,
        WorkerManagerConfig {
            default_check_interval_secs: 3600,
            remove_unhealthy: UnhealthyRemovalScope::Disabled,
        },
        None,
        false,
        false,
    );
    assert!(
        manager.is_none(),
        "no health polling and no connect-signal consumers needed"
    );
}

#[tokio::test]
async fn maybe_start_runs_when_health_disabled_but_zmq_pending() {
    let registry = Arc::new(WorkerRegistry::new());
    let zmq = make_zmq_worker("ipc:///tmp/w.ipc");
    assert_eq!(zmq.status(), WorkerStatus::Pending);
    registry.register(zmq).unwrap();

    let mut manager = WorkerManager::maybe_start(
        registry,
        WorkerManagerConfig {
            default_check_interval_secs: 3600,
            remove_unhealthy: UnhealthyRemovalScope::Disabled,
        },
        None,
        false,
        false,
    )
    .expect("manager must run to consume the connect signal for the pending ZMQ worker");
    manager.shutdown().await;
}

#[tokio::test]
async fn maybe_start_runs_when_health_enabled() {
    let registry = Arc::new(WorkerRegistry::new());
    let worker = make_worker("http://w:1", 2, 3);
    worker.set_status(WorkerStatus::Ready);
    registry.register(worker).unwrap();

    let mut manager = WorkerManager::maybe_start(
        registry,
        WorkerManagerConfig {
            default_check_interval_secs: 3600,
            remove_unhealthy: UnhealthyRemovalScope::Disabled,
        },
        None,
        true,
        false,
    )
    .expect("manager must run when health checks are enabled");
    manager.shutdown().await;
}

#[tokio::test]
async fn maybe_start_runs_when_zmq_transport_enabled_even_with_empty_registry() {
    let registry = Arc::new(WorkerRegistry::new());
    let mut manager = WorkerManager::maybe_start(
        registry,
        WorkerManagerConfig {
            default_check_interval_secs: 3600,
            remove_unhealthy: UnhealthyRemovalScope::Disabled,
        },
        None,
        false,
        true,
    )
    .expect("manager must run when the ZMQ transport is configured");
    manager.shutdown().await;
}

#[tokio::test]
async fn manager_loop_promotes_zmq_worker_on_connect_signal() {
    let registry = Arc::new(WorkerRegistry::new());
    let zmq = make_zmq_worker("ipc:///tmp/connect.ipc");
    let revision = zmq.revision();
    registry.register(zmq.clone()).unwrap();
    assert_eq!(zmq.status(), WorkerStatus::Pending);

    let mut manager = WorkerManager::maybe_start(
        registry.clone(),
        WorkerManagerConfig {
            default_check_interval_secs: 3600,
            remove_unhealthy: UnhealthyRemovalScope::Disabled,
        },
        None,
        false,
        true,
    )
    .expect("manager must run to consume the connect signal");

    registry
        .connect_signal_sender()
        .send(WorkerSignal::Connected(WorkerConnected {
            url: "ipc:///tmp/connect.ipc".to_string(),
            revision,
        }))
        .expect("connect signal must reach the manager loop");

    let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
    while zmq.status() != WorkerStatus::Ready {
        assert!(
            tokio::time::Instant::now() < deadline,
            "manager loop did not promote the ZMQ worker in time"
        );
        tokio::time::sleep(Duration::from_millis(10)).await;
    }

    manager.shutdown().await;
}

fn make_dp_worker(base: &str, rank: usize, size: usize) -> Arc<dyn Worker> {
    let spec: WorkerSpec = serde_json::from_value(serde_json::json!({
        "url": format!("{base}@{rank}"),
        "dp_base_url": base,
        "dp_rank": rank,
        "dp_size": size,
    }))
    .expect("dp worker spec");
    Arc::new(BasicWorkerBuilder::from_spec(spec).build())
}

#[test]
fn the_probe_slot_follows_the_status_and_the_health_settings() {
    let config = config_removing(UnhealthyRemovalScope::AllLocal);
    let probe = |secs| ProbeSlot::Probe(Duration::from_secs(secs));
    let cases = [
        (WorkerStatus::Pending, false, 0, true, probe(5)),
        (WorkerStatus::Pending, false, 7, true, probe(7)),
        (WorkerStatus::Ready, false, 7, true, probe(7)),
        (WorkerStatus::NotReady, false, 7, true, probe(7)),
        (WorkerStatus::Failed, false, 7, true, ProbeSlot::Removal),
        (WorkerStatus::Failed, true, 7, true, ProbeSlot::Removal),
        (WorkerStatus::Failed, false, 7, false, probe(7)),
        (WorkerStatus::Ready, true, 7, true, ProbeSlot::Unprobed),
        (WorkerStatus::Draining, false, 7, true, ProbeSlot::Unprobed),
        (WorkerStatus::Draining, false, 7, false, ProbeSlot::Unprobed),
    ];
    for (status, disabled, interval, removable, expected) in cases {
        assert_eq!(
            ProbeSlot::of(status, disabled, interval, &config, removable),
            expected,
            "{status:?} disabled={disabled} interval={interval} removable={removable}"
        );
    }
}

/// A mesh import is owner-managed and never removed by `--remove-unhealthy-workers`, so a failed
/// one must keep its probe slot and probe on a connect signal.
#[tokio::test]
async fn a_failed_mesh_import_under_removal_keeps_its_probe_slot() {
    let registry = Arc::new(WorkerRegistry::new());
    registry.on_remote_worker_state(&crate::registry::RemoteWorkerState {
        worker_id: "peer-w1".to_string(),
        model_id: "m".to_string(),
        url: "http://remote:1".to_string(),
        health: true,
        version: 1,
        spec: vec![],
    });
    let worker_id = registry.get_id_by_url("http://remote:1").unwrap();
    let worker = registry.get(&worker_id).unwrap();
    worker.set_status(WorkerStatus::Failed);
    let config = config_removing(UnhealthyRemovalScope::AllLocal);

    let mut next_check = DeadlineSchedule::new();
    reconcile_from_registry(&registry, &mut next_check, &config);
    assert!(
        next_check.contains_key(&worker_id),
        "the reconcile keeps a Failed import on the schedule"
    );

    next_check.insert(worker_id.clone(), tokio::time::Instant::now());
    let mut in_flight = HashSet::new();
    let mut probes: ProbeFutures = FuturesUnordered::new();
    let removals = queue_due_probes(
        &registry,
        None,
        &config,
        &mut next_check,
        &mut in_flight,
        &mut probes,
        tokio::time::Instant::now(),
    );
    assert!(
        removals.is_empty(),
        "no removal: the import is owner-managed"
    );
    assert!(
        in_flight.contains(&worker_id) && next_check.contains_key(&worker_id),
        "the due pass probes the import and re-arms its slot"
    );

    let before = tokio::time::Instant::now();
    apply_connect_signal(
        &registry,
        &*registry,
        WorkerConnected {
            url: "http://remote:1".to_string(),
            revision: worker.revision(),
        },
        &mut next_check,
        &config,
    );
    assert_eq!(
        registry.get(&worker_id).unwrap().status(),
        WorkerStatus::Failed,
        "a contact is not a health read: the import stays Failed until its probe passes"
    );
    let due = next_check
        .get(&worker_id)
        .copied()
        .expect("the import keeps its slot");
    assert!(
        due >= before && due <= tokio::time::Instant::now(),
        "the contact is not a last poll: the import's probe runs now"
    );
}

#[test]
fn apply_connect_signal_promotes_pending_worker() {
    let registry = Arc::new(WorkerRegistry::new());
    let worker = make_zmq_worker("ipc:///tmp/w.ipc");
    assert_eq!(worker.status(), WorkerStatus::Pending);
    let revision = worker.revision();
    registry.register(worker.clone()).unwrap();

    let mut next_check = DeadlineSchedule::new();
    apply_connect_signal(
        &registry,
        &*registry,
        WorkerConnected {
            url: "ipc:///tmp/w.ipc".to_string(),
            revision,
        },
        &mut next_check,
        &test_config(),
    );

    assert_eq!(
        worker.status(),
        WorkerStatus::Ready,
        "a matching handshake must promote a Pending ZMQ worker immediately"
    );
}

/// A servicer answers load polls and relays KV events while its health is held at not-serving, so a
/// contact must not promote a probed worker; it only moves the probe to now.
#[test]
fn a_contact_from_a_demoted_probed_worker_moves_its_probe_to_now_and_promotes_nothing() {
    for (url, connection_mode, demoted) in [
        ("grpc://w:1", ConnectionMode::Grpc, WorkerStatus::Failed),
        ("grpc://w:1", ConnectionMode::Grpc, WorkerStatus::NotReady),
        ("http://w:1", ConnectionMode::Http, WorkerStatus::NotReady),
    ] {
        let registry = Arc::new(WorkerRegistry::new());
        let worker = probed_worker(url, connection_mode);
        worker.set_status(demoted);
        let revision = worker.revision();
        let worker_id = registry.register(worker.clone()).unwrap();

        let mut next_check = DeadlineSchedule::new();
        let before = tokio::time::Instant::now();
        let moved = apply_connect_signal(
            &registry,
            &*registry,
            WorkerConnected {
                url: url.to_string(),
                revision,
            },
            &mut next_check,
            &test_config(),
        );

        assert!(
            moved.is_none(),
            "{connection_mode:?}: nothing moves into service on a contact"
        );
        assert_eq!(
            worker.status(),
            demoted,
            "{connection_mode:?}: the status is the probe's to change"
        );
        let due = next_check
            .get(&worker_id)
            .copied()
            .expect("the probe is on the schedule");
        assert!(
            due >= before && due <= tokio::time::Instant::now(),
            "{connection_mode:?}: the probe is due now, not after its interval"
        );
    }
}

#[test]
fn a_stale_contact_moves_no_probe_of_the_replacement() {
    let registry = Arc::new(WorkerRegistry::new());
    let worker = probed_worker("http://w:1", ConnectionMode::Http);
    worker.set_status(WorkerStatus::NotReady);
    let stale_revision = worker.revision();
    let worker_id = registry.register(worker).unwrap();
    let replacement = probed_worker("http://w:1", ConnectionMode::Http);
    assert!(registry.replace(&worker_id, replacement));

    let mut next_check = DeadlineSchedule::new();
    apply_connect_signal(
        &registry,
        &*registry,
        WorkerConnected {
            url: "http://w:1".to_string(),
            revision: stale_revision,
        },
        &mut next_check,
        &test_config(),
    );

    assert!(
        next_check.is_empty(),
        "a stale signal schedules no probe of the replacement"
    );
    assert_eq!(
        registry.get(&worker_id).unwrap().status(),
        WorkerStatus::NotReady,
        "the replacement keeps the status it inherited: nothing promoted it"
    );
}

#[test]
fn a_contact_promotes_a_worker_without_health_checks_outright() {
    let registry = Arc::new(WorkerRegistry::new());
    let worker = unprobed_worker("http://u:1");
    worker.set_status(WorkerStatus::NotReady);
    let revision = worker.revision();
    let worker_id = registry.register(worker.clone()).unwrap();

    let mut next_check = DeadlineSchedule::new();
    let moved = apply_connect_signal(
        &registry,
        &*registry,
        WorkerConnected {
            url: "http://u:1".to_string(),
            revision,
        },
        &mut next_check,
        &test_config(),
    );

    assert!(moved.is_some_and(|(id, _)| id == worker_id));
    assert_eq!(worker.status(), WorkerStatus::Ready);
    assert!(
        next_check.is_empty(),
        "a worker without health checks holds no probe slot"
    );
}

fn manager_over(registry: &Arc<WorkerRegistry>) -> WorkerManager {
    WorkerManager::maybe_start(
        registry.clone(),
        WorkerManagerConfig {
            default_check_interval_secs: 3600,
            remove_unhealthy: UnhealthyRemovalScope::Disabled,
        },
        None,
        true,
        false,
    )
    .expect("health checks on: the manager runs")
}

async fn wait_until(deadline: tokio::time::Instant, what: &str, done: impl Fn() -> bool) {
    while !done() {
        assert!(tokio::time::Instant::now() < deadline, "{what}");
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
}

async fn registered_and_held(
    registry: &WorkerRegistry,
    worker: &Arc<dyn Worker>,
    hits: &AtomicUsize,
) -> tokio::time::Instant {
    worker.set_status(WorkerStatus::NotReady);
    let registered = tokio::time::Instant::now();
    registry.register(worker.clone()).unwrap();
    wait_until(
        registered + Duration::from_secs(5),
        "the registration's probe did not read the health in time",
        || hits.load(Ordering::SeqCst) > 0,
    )
    .await;
    assert_eq!(worker.status(), WorkerStatus::NotReady);
    registered
}

#[tokio::test]
async fn a_demoted_worker_stays_out_on_its_contacts_read_and_returns_on_the_scheduled_one() {
    let serving = Arc::new(AtomicBool::new(false));
    let hits = Arc::new(AtomicUsize::new(0));
    let url = start_health_stub(serving.clone(), hits.clone()).await;
    let registry = Arc::new(WorkerRegistry::new());
    let worker = probed_worker_with(&url, ConnectionMode::Http, 1, 2);
    worker.set_status(WorkerStatus::NotReady);
    let revision = worker.revision();
    registry.register(worker.clone()).unwrap();
    let mut manager = manager_over(&registry);

    let contact = tokio::time::Instant::now();
    registry
        .connect_signal_sender()
        .send(WorkerSignal::Connected(WorkerConnected {
            url: url.clone(),
            revision,
        }))
        .unwrap();
    wait_until(
        contact + Duration::from_secs(5),
        "the contact's probe did not read the health in time",
        || hits.load(Ordering::SeqCst) > 0,
    )
    .await;
    tokio::time::sleep(Duration::from_millis(300)).await;
    assert_eq!(
        worker.status(),
        WorkerStatus::NotReady,
        "a held health keeps the worker demoted whatever its transport says"
    );
    assert_eq!(
        hits.load(Ordering::SeqCst),
        1,
        "the contact's probe re-arms the deadline an interval out: no further probe without a signal"
    );

    serving.store(true, Ordering::SeqCst);
    wait_until(
        contact + Duration::from_secs(6),
        "the scheduled probe did not promote the worker in time",
        || worker.status() == WorkerStatus::Ready,
    )
    .await;
    assert_eq!(
        hits.load(Ordering::SeqCst),
        2,
        "the hold and the scheduled pass, with no second signal"
    );
    assert!(
        tokio::time::Instant::now() >= contact + Duration::from_secs(2),
        "the promoting probe was the scheduled one, an interval after the launch"
    );

    manager.shutdown().await;
}

#[tokio::test]
async fn a_demoted_worker_returns_on_consecutive_reads_not_consecutive_intervals() {
    let serving = Arc::new(AtomicBool::new(false));
    let hits = Arc::new(AtomicUsize::new(0));
    let url = start_health_stub(serving.clone(), hits.clone()).await;
    let registry = Arc::new(WorkerRegistry::new());
    let mut manager = manager_over(&registry);

    let worker = probed_worker_with(&url, ConnectionMode::Http, 2, 3);
    let registered = registered_and_held(&registry, &worker, &hits).await;

    serving.store(true, Ordering::SeqCst);
    wait_until(
        registered + Duration::from_millis(5500),
        "the worker did not return within one interval and a probe timeout",
        || worker.status() == WorkerStatus::Ready,
    )
    .await;
    let returned = tokio::time::Instant::now();
    assert!(
        returned >= registered + Duration::from_millis(3500),
        "the first passing read was the scheduled one, an interval after the launch, and the \
         promoting read a probe timeout after it"
    );
    assert_eq!(
        hits.load(Ordering::SeqCst),
        3,
        "the held read, the scheduled pass and the pass brought forward"
    );

    manager.shutdown().await;
}

#[tokio::test]
async fn a_brought_forward_read_never_lands_after_the_scheduled_one() {
    let serving = Arc::new(AtomicBool::new(false));
    let hits = Arc::new(AtomicUsize::new(0));
    let url = start_health_stub(serving.clone(), hits.clone()).await;
    let registry = Arc::new(WorkerRegistry::new());
    let mut manager = manager_over(&registry);

    let worker = probed_worker_with_timeout(&url, ConnectionMode::Http, 2, 2, 5);
    let registered = registered_and_held(&registry, &worker, &hits).await;

    serving.store(true, Ordering::SeqCst);
    wait_until(
        registered + Duration::from_millis(5500),
        "the worker did not return within two intervals: the brought-forward read landed \
         after the scheduled one",
        || worker.status() == WorkerStatus::Ready,
    )
    .await;
    assert!(
        tokio::time::Instant::now() >= registered + Duration::from_millis(3500),
        "the scheduled pass an interval after the launch, the promoting read an interval later"
    );
    assert_eq!(
        hits.load(Ordering::SeqCst),
        3,
        "the held read, the scheduled pass and the pass an interval later"
    );

    manager.shutdown().await;
}

#[tokio::test]
async fn an_interval_past_the_clock_leaves_the_other_workers_probed() {
    let serving = Arc::new(AtomicBool::new(true));
    let far_hits = Arc::new(AtomicUsize::new(0));
    let near_hits = Arc::new(AtomicUsize::new(0));
    let far_url = start_health_stub(serving.clone(), far_hits.clone()).await;
    let near_url = start_health_stub(serving.clone(), near_hits.clone()).await;
    let registry = Arc::new(WorkerRegistry::new());
    let mut manager = manager_over(&registry);
    let start = tokio::time::Instant::now();

    registry
        .register(probed_worker_with(
            &far_url,
            ConnectionMode::Http,
            1,
            u64::MAX,
        ))
        .unwrap();
    wait_until(
        start + Duration::from_secs(5),
        "the registration probe of the worker with the longest interval did not read",
        || far_hits.load(Ordering::SeqCst) > 0,
    )
    .await;
    registry
        .register(probed_worker_with(&near_url, ConnectionMode::Http, 1, 1))
        .unwrap();

    wait_until(
        start + Duration::from_secs(10),
        "the worker registered after it was not probed on its interval",
        || near_hits.load(Ordering::SeqCst) >= 2,
    )
    .await;

    manager.shutdown().await;
}

#[tokio::test]
async fn a_timeout_past_the_clock_leaves_the_other_workers_probed() {
    let serving = Arc::new(AtomicBool::new(true));
    let far_hits = Arc::new(AtomicUsize::new(0));
    let near_hits = Arc::new(AtomicUsize::new(0));
    let far_url = start_health_stub(serving.clone(), far_hits.clone()).await;
    let near_url = start_health_stub(serving.clone(), near_hits.clone()).await;
    let registry = Arc::new(WorkerRegistry::new());
    let mut manager = manager_over(&registry);
    let start = tokio::time::Instant::now();

    let far = probed_worker_with_timeout(&far_url, ConnectionMode::Http, 2, 1, u64::MAX);
    far.set_status(WorkerStatus::NotReady);
    registry.register(far).unwrap();
    wait_until(
        start + Duration::from_secs(5),
        "the first probe of the worker with the longest timeout did not read",
        || far_hits.load(Ordering::SeqCst) > 0,
    )
    .await;
    registry
        .register(probed_worker_with(&near_url, ConnectionMode::Http, 1, 1))
        .unwrap();

    wait_until(
        start + Duration::from_secs(10),
        "the worker registered after it was not probed on its interval",
        || near_hits.load(Ordering::SeqCst) >= 2,
    )
    .await;

    manager.shutdown().await;
}

#[tokio::test]
async fn a_worker_with_no_client_leaves_the_other_workers_probed() {
    let serving = Arc::new(AtomicBool::new(true));
    let near_hits = Arc::new(AtomicUsize::new(0));
    let near_url = start_health_stub(serving.clone(), near_hits.clone()).await;
    let registry = Arc::new(WorkerRegistry::new());
    let mut manager = manager_over(&registry);
    let start = tokio::time::Instant::now();

    let mut unasked = BasicWorkerBuilder::new("http://engine-a.invalid:8000")
        .worker_type(WorkerType::Regular)
        .health_config(HealthCheckConfig {
            success_threshold: 1,
            failure_threshold: 1,
            timeout_secs: 1,
            check_interval_secs: 1,
            disable_health_check: false,
            drain_settle_secs: 0,
        })
        .build();
    unasked.http_client = Arc::new(LazyHttpClient::unbuildable());
    let unasked: Arc<dyn Worker> = Arc::new(unasked);
    unasked.set_status(WorkerStatus::Ready);
    registry.register(unasked.clone()).unwrap();
    wait_until(
        start + Duration::from_secs(5),
        "the failed probe of the worker with no client did not demote it",
        || unasked.status() == WorkerStatus::NotReady,
    )
    .await;
    registry
        .register(probed_worker_with(&near_url, ConnectionMode::Http, 1, 1))
        .unwrap();

    wait_until(
        start + Duration::from_secs(10),
        "the worker registered after it was not probed on its interval",
        || near_hits.load(Ordering::SeqCst) >= 2,
    )
    .await;

    manager.shutdown().await;
}

#[test]
fn a_deadline_past_the_clock_is_put_at_the_schedules_bound() {
    let registry = WorkerRegistry::new();
    let worker_id = registry
        .register(probed_worker_with(
            "http://w:1",
            ConnectionMode::Http,
            1,
            u64::MAX,
        ))
        .unwrap();
    let now = tokio::time::Instant::now();
    let mut next_check = DeadlineSchedule::new();

    schedule_at(
        &mut next_check,
        worker_id.clone(),
        ProbeSlot::Probe(Duration::from_secs(u64::MAX)),
        now,
        false,
    );

    assert_eq!(
        next_check.get(&worker_id),
        Some(&(now + Duration::from_secs(946_080_000)))
    );
}

#[test]
fn apply_connect_signal_reschedules_a_promoted_worker() {
    let registry = Arc::new(WorkerRegistry::new());
    let worker = make_zmq_worker("ipc:///tmp/w.ipc");
    worker.set_status(WorkerStatus::Failed);
    let revision = worker.revision();
    let worker_id = registry.register(worker.clone()).unwrap();

    let mut next_check = DeadlineSchedule::new();
    apply_connect_signal(
        &registry,
        &*registry,
        WorkerConnected {
            url: "ipc:///tmp/w.ipc".to_string(),
            revision,
        },
        &mut next_check,
        &test_config(),
    );

    assert_eq!(worker.status(), WorkerStatus::Ready);
    assert!(
        next_check.contains_key(&worker_id),
        "a promoted worker must be probed again"
    );
}

#[test]
fn a_worker_activated_over_a_draining_registration_is_probed_at_once() {
    let registry = Arc::new(WorkerRegistry::new());
    let config = test_config();
    let mut events = registry.subscribe_events();
    let mut pending_removals = HashMap::new();
    let mut apply_events = |next_check: &mut DeadlineSchedule| {
        while let Ok(event) = events.try_recv() {
            assert!(apply_registry_event(
                Ok(event),
                &registry,
                next_check,
                &mut pending_removals,
                &mut LivenessProbeGates::default(),
                &config,
            )
            .is_continue());
        }
    };
    let mut next_check = DeadlineSchedule::new();
    let url = "http://relisted:8000";
    let worker_id = registry
        .register(probed_worker(url, ConnectionMode::Http))
        .unwrap();
    registry.transition_status(&worker_id, WorkerStatus::Draining);
    assert!(registry.replace(&worker_id, probed_worker(url, ConnectionMode::Http)));
    apply_events(&mut next_check);
    assert!(!next_check.contains_key(&worker_id));

    registry.transition_status(&worker_id, WorkerStatus::Ready);
    apply_events(&mut next_check);
    let due = next_check.get(&worker_id).copied();
    assert!(due.is_some_and(|due| due <= tokio::time::Instant::now()));
}

#[test]
fn apply_connect_signal_reports_the_promoted_worker() {
    let registry = Arc::new(WorkerRegistry::new());
    let worker = unprobed_worker("http://w:1");
    worker.set_status(WorkerStatus::NotReady);
    let revision = worker.revision();
    let worker_id = registry.register(worker.clone()).unwrap();
    let mut next_check = DeadlineSchedule::new();
    let signal = || WorkerConnected {
        url: "http://w:1".to_string(),
        revision,
    };

    let (promoted_id, promoted) = apply_connect_signal(
        &registry,
        &*registry,
        signal(),
        &mut next_check,
        &test_config(),
    )
    .expect("a NotReady worker without health checks answering a contact is promoted");
    assert!(promoted_id == worker_id);
    assert_eq!(promoted.url(), "http://w:1");
    assert!(
        apply_connect_signal(
            &registry,
            &*registry,
            signal(),
            &mut next_check,
            &test_config()
        )
        .is_none(),
        "a second signal moves nothing: the worker is Ready already"
    );
    assert!(
        apply_connect_signal(
            &registry,
            &*registry,
            WorkerConnected {
                url: "http://elsewhere:1".to_string(),
                revision,
            },
            &mut next_check,
            &test_config(),
        )
        .is_none(),
        "an unknown URL moves nothing"
    );
}

#[tokio::test]
async fn a_connect_signal_promotion_submits_a_label_refresh() {
    let registry = Arc::new(WorkerRegistry::new());
    let job_queue = Arc::new(RecordedQueue::default());

    let worker = discovered_worker_with(
        "http://local:11",
        HealthCheckConfig {
            disable_health_check: true,
            ..HealthCheckConfig::default()
        },
    );
    worker.set_status(WorkerStatus::NotReady);
    let revision = worker.revision();
    registry.register(worker.clone()).unwrap();
    let mut next_check = DeadlineSchedule::new();
    apply_connect_signal_and_refresh(
        &registry,
        &*registry,
        WorkerConnected {
            url: "http://local:11".to_string(),
            revision,
        },
        &mut next_check,
        &test_config(),
        Some(&*job_queue),
    )
    .await;

    assert_eq!(worker.status(), WorkerStatus::Ready);
    assert!(
        job_queue.get_status("http://local:11").is_some(),
        "a refresh job was submitted for the worker the contact promoted"
    );
}

/// A connect signal during the registration job keeps its label refresh behind that job and runs it
/// afterwards; on ZMQ it gives the worker its window and no later transition retries it.
#[tokio::test]
async fn a_connect_signal_during_the_registration_job_keeps_the_refresh() {
    let registry = Arc::new(WorkerRegistry::new());
    let job_queue = Arc::new(RecordedQueue::default());

    let worker = discovered_worker_with(
        "http://local:12",
        HealthCheckConfig {
            disable_health_check: true,
            ..HealthCheckConfig::default()
        },
    );
    worker.set_status(WorkerStatus::NotReady);
    let revision = worker.revision();
    registry.register(worker.clone()).unwrap();
    job_queue.hold_url_for_tests("http://local:12", "AddWorker");

    apply_connect_signal_and_refresh(
        &registry,
        &*registry,
        WorkerConnected {
            url: "http://local:12".to_string(),
            revision,
        },
        &mut DeadlineSchedule::new(),
        &test_config(),
        Some(&*job_queue),
    )
    .await;

    assert_eq!(worker.status(), WorkerStatus::Ready);
    assert!(
        job_queue.kept_for("http://local:12"),
        "the refresh is kept behind the registration job"
    );
    assert_eq!(
        job_queue
            .get_status("http://local:12")
            .expect("the registration's status")
            .job_type,
        "AddWorker",
        "the registration keeps its own status"
    );
}

#[test]
fn apply_connect_signal_ignores_stale_revision() {
    let registry = Arc::new(WorkerRegistry::new());
    let worker = make_zmq_worker("ipc:///tmp/w.ipc");
    let stale_revision = worker.revision();
    let worker_id = registry.register(worker).unwrap();

    let replacement = make_zmq_worker("ipc:///tmp/w.ipc");
    assert!(registry.replace(&worker_id, replacement));
    let current = registry.get(&worker_id).unwrap();
    assert_eq!(current.revision(), stale_revision + 1);
    assert_eq!(current.status(), WorkerStatus::Pending);

    apply_connect_signal(
        &registry,
        &*registry,
        WorkerConnected {
            url: "ipc:///tmp/w.ipc".to_string(),
            revision: stale_revision,
        },
        &mut DeadlineSchedule::new(),
        &test_config(),
    );

    assert_eq!(
        registry.get(&worker_id).unwrap().status(),
        WorkerStatus::Pending,
        "a stale connect signal must not promote a replaced worker"
    );
}

#[test]
fn apply_connect_signal_ignores_unknown_url() {
    let registry = Arc::new(WorkerRegistry::new());
    apply_connect_signal(
        &registry,
        &*registry,
        WorkerConnected {
            url: "http://ghost:1".to_string(),
            revision: 0,
        },
        &mut DeadlineSchedule::new(),
        &test_config(),
    );
}

const STUB_METRICS: &str = "# HELP test_metric stub\n# TYPE test_metric gauge\ntest_metric 1\n";

async fn start_metrics_stub(hits: Arc<AtomicUsize>) -> String {
    let app = axum::Router::new().route(
        "/metrics",
        axum::routing::get(move || {
            let hits = hits.clone();
            async move {
                hits.fetch_add(1, Ordering::SeqCst);
                STUB_METRICS
            }
        }),
    );
    serve_stub(app).await
}

async fn start_metrics_stub_with_basic_auth(
    hits: Arc<AtomicUsize>,
    user: &str,
    password: &str,
) -> String {
    let expected = format!(
        "Basic {}",
        BASE64_STANDARD.encode(format!("{user}:{password}"))
    );
    let app = axum::Router::new().route(
        "/metrics",
        axum::routing::get(move |headers: HeaderMap| {
            let hits = hits.clone();
            let expected = expected.clone();
            async move {
                hits.fetch_add(1, Ordering::SeqCst);
                let presented = headers
                    .get(AUTHORIZATION)
                    .and_then(|value| value.to_str().ok());
                if presented == Some(expected.as_str()) {
                    (StatusCode::OK, STUB_METRICS)
                } else {
                    (StatusCode::UNAUTHORIZED, "")
                }
            }
        }),
    );
    serve_stub(app).await
}

async fn start_failing_stub(hits: Arc<AtomicUsize>) -> String {
    let app = axum::Router::new().route(
        "/metrics",
        axum::routing::get(move || {
            let hits = hits.clone();
            async move {
                hits.fetch_add(1, Ordering::SeqCst);
                (StatusCode::INTERNAL_SERVER_ERROR, "")
            }
        }),
    );
    serve_stub(app).await
}

async fn serve_stub(app: axum::Router) -> String {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind stub");
    let addr = listener.local_addr().expect("stub address");
    #[expect(
        clippy::disallowed_methods,
        reason = "test stub server lives for the duration of the test process"
    )]
    tokio::spawn(async move {
        axum::serve(listener, app).await.expect("stub serve");
    });
    format!("http://{addr}")
}

#[tokio::test]
async fn engine_metrics_scrapes_dp_workers_via_base_url_once() {
    let (sent, mut requests) = mpsc::unbounded_channel();
    let metrics = move |uri: http::Uri| {
        let _ = sent.send(uri);
        async { STUB_METRICS }
    };
    let app = axum::Router::new().route("/prefix/metrics", axum::routing::get(metrics));
    let base = format!("{}/prefix?token=v", serve_stub(app).await);

    let registry = WorkerRegistry::new();
    registry.register(make_dp_worker(&base, 0, 2)).unwrap();
    registry.register(make_dp_worker(&base, 1, 2)).unwrap();

    let result = WorkerManager::get_engine_metrics(&registry).await;

    assert!(matches!(result, EngineMetricsResult::Ok(_)));
    assert_eq!(requests.len(), 1);
    let target = requests.try_recv().expect("one scrape");
    assert_eq!(target.query(), Some("token=v"));
}

#[tokio::test]
async fn engine_metrics_scrapes_each_distinct_base_worker() {
    let hits_a = Arc::new(AtomicUsize::new(0));
    let base_a = start_metrics_stub(hits_a.clone()).await;
    let hits_b = Arc::new(AtomicUsize::new(0));
    let base_b = start_metrics_stub(hits_b.clone()).await;

    let registry = WorkerRegistry::new();
    registry.register(make_dp_worker(&base_a, 0, 2)).unwrap();
    registry.register(make_dp_worker(&base_a, 1, 2)).unwrap();
    registry.register(make_dp_worker(&base_b, 0, 1)).unwrap();

    let result = WorkerManager::get_engine_metrics(&registry).await;

    assert!(matches!(result, EngineMetricsResult::Ok(_)));
    assert_eq!(hits_a.load(Ordering::SeqCst), 1);
    assert_eq!(hits_b.load(Ordering::SeqCst), 1);
}

fn grpc_worker(url: &str) -> Arc<dyn Worker> {
    Arc::new(
        BasicWorkerBuilder::new(url)
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Grpc)
            .build(),
    )
}

#[tokio::test]
async fn engine_metrics_scrapes_the_http_workers_and_names_the_others() {
    let hits = Arc::new(AtomicUsize::new(0));
    let base = start_metrics_stub(hits.clone()).await;
    let http_with_secret = base.replacen("http://", "http://user:secret@", 1);

    let registry = WorkerRegistry::new();
    registry
        .register(make_worker(&http_with_secret, 1, 1))
        .unwrap();
    registry
        .register(grpc_worker("grpc://user:secret@engine-a:50051"))
        .unwrap();

    let text = match WorkerManager::get_engine_metrics(&registry).await {
        EngineMetricsResult::Ok(text) => text,
        EngineMetricsResult::Err(err) => panic!("a mixed fleet is scraped: {err}"),
    };

    assert_eq!(hits.load(Ordering::SeqCst), 1, "the HTTP worker, once");
    assert!(text.contains("test_metric"), "{text}");
    let masked_http = base.replacen("http://", "http://***@", 1);
    assert!(
        text.contains(&format!("worker_addr=\"{masked_http}\"")),
        "the label carries the redacted address:\n{text}"
    );
    assert!(
        text.lines().any(|line| {
            line.starts_with("# not scraped: grpc://***@engine-a:50051 (grpc worker)")
        }),
        "{text}"
    );
    assert!(!text.contains("secret"), "{text}");
}

#[tokio::test]
async fn engine_metrics_scrapes_an_address_once_whatever_its_credentials() {
    let hits = Arc::new(AtomicUsize::new(0));
    let base = start_metrics_stub(hits.clone()).await;
    let first = base.replacen("http://", "http://user:secret@", 1);
    let second = base.replacen("http://", "http://other:hunter2@", 1);

    let registry = WorkerRegistry::new();
    registry.register(make_worker(&first, 1, 1)).unwrap();
    registry.register(make_worker(&second, 1, 1)).unwrap();

    let text = match WorkerManager::get_engine_metrics(&registry).await {
        EngineMetricsResult::Ok(text) => text,
        EngineMetricsResult::Err(err) => {
            panic!("one address under two credentials is scraped: {err}")
        }
    };

    assert_eq!(
        hits.load(Ordering::SeqCst),
        1,
        "one request for the address"
    );
    let masked = base.replacen("http://", "http://***@", 1);
    assert_eq!(
        text.matches(&format!("worker_addr=\"{masked}\"")).count(),
        1,
        "one series per address:\n{text}"
    );
    let named = format!(
        "# scraped once: {masked} (2 registrations under other credentials, tried in URL order): registration 1 answered"
    );
    assert!(text.lines().any(|line| line == named), "{text}");
    for secret in ["secret", "hunter2", "user:", "other:"] {
        assert!(
            !text.contains(secret),
            "{secret} reached the answer:\n{text}"
        );
    }
}

#[tokio::test]
#[tracing_test::traced_test]
async fn engine_metrics_tries_the_next_registration_when_stale_credentials_get_a_401() {
    let hits = Arc::new(AtomicUsize::new(0));
    let base = start_metrics_stub_with_basic_auth(hits.clone(), "valid", "p4ss-valid").await;
    let stale = base.replacen("http://", "http://stale:p4ss-stale@", 1);
    let valid = base.replacen("http://", "http://valid:p4ss-valid@", 1);

    let registry = WorkerRegistry::new();
    registry.register(make_worker(&valid, 1, 1)).unwrap();
    registry.register(make_worker(&stale, 1, 1)).unwrap();

    let text = match WorkerManager::get_engine_metrics(&registry).await {
        EngineMetricsResult::Ok(text) => text,
        EngineMetricsResult::Err(err) => {
            panic!("a registration with valid credentials is scraped: {err}")
        }
    };

    assert_eq!(
        hits.load(Ordering::SeqCst),
        2,
        "the stale registration first, then the valid one"
    );
    assert!(text.contains("test_metric"), "{text}");
    let masked = base.replacen("http://", "http://***@", 1);
    assert_eq!(
        text.matches(&format!("worker_addr=\"{masked}\"")).count(),
        1,
        "one series per address:\n{text}"
    );
    let named = format!(
        "# scraped once: {masked} (2 registrations under other credentials, tried in URL order): registration 2 answered"
    );
    assert!(text.lines().any(|line| line == named), "{text}");
    assert!(
        logs_contain("GET /metrics of an HTTP worker failed"),
        "the refused scrape leaves a warn line"
    );
    for secret in ["p4ss", "stale:", "valid:"] {
        assert!(
            !text.contains(secret),
            "{secret} reached the answer:\n{text}"
        );
    }
}

#[tokio::test]
#[tracing_test::traced_test]
async fn engine_metrics_logs_a_failed_scrape_without_its_credentials() {
    let down = RefusedAddress::reserve();
    let closed = down.port();
    let registry = WorkerRegistry::new();
    registry
        .register(make_worker(
            &format!("http://scraper:p4ss-secret@127.0.0.1:{closed}"),
            1,
            1,
        ))
        .unwrap();

    let answer = match WorkerManager::get_engine_metrics(&registry).await {
        EngineMetricsResult::Ok(text) => panic!("a down engine is a failed scrape: {text}"),
        EngineMetricsResult::Err(err) => err,
    };

    assert_eq!(answer, "All backend requests failed");
    assert!(logs_contain("GET /metrics of an HTTP worker failed"));
    assert!(logs_contain(&format!("http://***@127.0.0.1:{closed}")));
    logs_assert(|lines: &[&str]| {
        match lines
            .iter()
            .find(|line| line.contains("p4ss-secret") || line.contains("scraper:"))
        {
            Some(line) => Err(format!("a credential reached the log: {line}")),
            None => Ok(()),
        }
    });
}

#[tokio::test]
#[tracing_test::traced_test]
async fn engine_metrics_closes_an_address_on_a_transport_error() {
    let down = RefusedAddress::reserve();
    let closed = down.port();
    let healthy_hits = Arc::new(AtomicUsize::new(0));
    let healthy = start_metrics_stub(healthy_hits.clone()).await;

    let registry = WorkerRegistry::new();
    registry
        .register(make_worker(
            &format!("http://alpha:p4ss-alpha@127.0.0.1:{closed}"),
            1,
            1,
        ))
        .unwrap();
    registry
        .register(make_worker(
            &format!("http://beta:p4ss-beta@127.0.0.1:{closed}"),
            1,
            1,
        ))
        .unwrap();
    registry.register(make_worker(&healthy, 1, 1)).unwrap();

    let text = match WorkerManager::get_engine_metrics(&registry).await {
        EngineMetricsResult::Ok(text) => text,
        EngineMetricsResult::Err(err) => panic!("the healthy worker is scraped: {err}"),
    };

    assert_eq!(healthy_hits.load(Ordering::SeqCst), 1);
    let masked = format!("# not scraped: http://***@127.0.0.1:{closed}");
    let closed_line =
        "registration 1 failed and closed the address, only a 401 or 403 tries the next";
    assert!(
        text.lines()
            .any(|line| line.starts_with(&masked) && line.ends_with(closed_line)),
        "{text}"
    );
    logs_assert(|lines: &[&str]| {
        let failures = lines
            .iter()
            .filter(|line| line.contains("GET /metrics of an HTTP worker failed"))
            .count();
        if failures == 1 {
            Ok(())
        } else {
            Err(format!(
                "{failures} failed-scrape lines: a transport error closes the address after one request"
            ))
        }
    });
}

#[tokio::test]
#[tracing_test::traced_test]
async fn engine_metrics_closes_an_address_on_a_failure_other_than_a_credential_refusal() {
    let failing_hits = Arc::new(AtomicUsize::new(0));
    let failing = start_failing_stub(failing_hits.clone()).await;
    let healthy_hits = Arc::new(AtomicUsize::new(0));
    let healthy = start_metrics_stub(healthy_hits.clone()).await;
    let first = failing.replacen("http://", "http://alpha:p4ss-alpha@", 1);
    let second = failing.replacen("http://", "http://beta:p4ss-beta@", 1);

    let registry = WorkerRegistry::new();
    registry.register(make_worker(&first, 1, 1)).unwrap();
    registry.register(make_worker(&second, 1, 1)).unwrap();
    registry.register(make_worker(&healthy, 1, 1)).unwrap();

    let text = match WorkerManager::get_engine_metrics(&registry).await {
        EngineMetricsResult::Ok(text) => text,
        EngineMetricsResult::Err(err) => panic!("the healthy worker is scraped: {err}"),
    };

    assert_eq!(
        failing_hits.load(Ordering::SeqCst),
        1,
        "a 500 closes the address: the second registration is not tried"
    );
    assert_eq!(healthy_hits.load(Ordering::SeqCst), 1);
    let masked = failing.replacen("http://", "http://***@", 1);
    let named = format!(
        "# not scraped: {masked} (2 registrations under other credentials): registration 1 failed and closed the address, only a 401 or 403 tries the next"
    );
    assert!(text.lines().any(|line| line == named), "{text}");
    logs_assert(|lines: &[&str]| {
        let failures = lines
            .iter()
            .filter(|line| line.contains("GET /metrics of an HTTP worker failed"))
            .count();
        if failures == 1 {
            Ok(())
        } else {
            Err(format!("{failures} warn lines for one closed address"))
        }
    });
    for secret in ["p4ss", "alpha:", "beta:"] {
        assert!(
            !text.contains(secret),
            "{secret} reached the answer:\n{text}"
        );
    }
}

#[tokio::test]
async fn engine_metrics_answers_a_fleet_without_http_workers_as_an_empty_aggregate() {
    let registry = WorkerRegistry::new();
    registry
        .register(grpc_worker("grpc://engine-a:50051"))
        .unwrap();

    let text = match WorkerManager::get_engine_metrics(&registry).await {
        EngineMetricsResult::Ok(text) => text,
        EngineMetricsResult::Err(err) => panic!("no HTTP worker is not a server error: {err}"),
    };

    assert!(text.starts_with("# no HTTP worker registered"), "{text}");
    assert!(
        text.contains("# not scraped: grpc://engine-a:50051 (grpc worker)"),
        "{text}"
    );
    assert!(
        text.lines().all(|line| line.starts_with('#')),
        "no series in the aggregate of zero HTTP workers:\n{text}"
    );
}

fn cfg(success_threshold: u32, failure_threshold: u32) -> HealthCheckConfig {
    HealthCheckConfig {
        success_threshold,
        failure_threshold,
        timeout_secs: 1,
        check_interval_secs: 1,
        disable_health_check: false,
        drain_settle_secs: 0,
    }
}

#[test]
fn a_failed_workers_removal_follows_the_scope() {
    use UnhealthyRemovalScope::{AllLocal, Disabled, DiscoveryOwned};
    let registry = Arc::new(WorkerRegistry::new());

    let static_id = registry
        .register(make_worker("http://static:1", 1, 1))
        .unwrap();
    let discovered: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("http://discovered:1")
            .worker_type(WorkerType::Regular)
            .label(DISCOVERY_PROVIDER_LABEL, "consul")
            .build(),
    );
    let discovered_id = registry.register(discovered).unwrap();
    registry.on_remote_worker_state(&crate::registry::RemoteWorkerState {
        worker_id: "peer-w1".to_string(),
        model_id: "m".to_string(),
        url: "http://remote:1".to_string(),
        health: true,
        version: 1,
        spec: vec![],
    });
    let mesh_id = registry.get_id_by_url("http://remote:1").unwrap();

    for (scope, static_goes, discovered_goes) in [
        (Disabled, false, false),
        (DiscoveryOwned, false, true),
        (AllLocal, true, true),
    ] {
        assert_eq!(
            should_remove_failed(&registry, &static_id, scope),
            static_goes,
            "static worker under {scope:?}"
        );
        assert_eq!(
            should_remove_failed(&registry, &discovered_id, scope),
            discovered_goes,
            "discovered worker under {scope:?}"
        );
        assert!(
            !should_remove_failed(&registry, &mesh_id, scope),
            "mesh-imported worker under {scope:?}"
        );
    }
}

#[test]
fn test_state_machine_pending_to_ready_on_first_success() {
    let worker = make_worker("http://w:1", 2, 3);
    assert_eq!(worker.status(), WorkerStatus::Pending);

    let next = compute_next_status(&worker, worker.runtime_state().as_deref(), true, &cfg(2, 3));
    assert_eq!(next, Some(WorkerStatus::Ready));
}

#[test]
fn test_state_machine_ready_to_notready_after_failure_threshold() {
    let worker = make_worker("http://w:1", 2, 3);
    worker.set_status(WorkerStatus::Ready);

    assert_eq!(
        compute_next_status(
            &worker,
            worker.runtime_state().as_deref(),
            false,
            &cfg(2, 3)
        ),
        None
    );
    assert_eq!(
        compute_next_status(
            &worker,
            worker.runtime_state().as_deref(),
            false,
            &cfg(2, 3)
        ),
        None
    );
    assert_eq!(worker.status(), WorkerStatus::Ready);

    assert_eq!(
        compute_next_status(
            &worker,
            worker.runtime_state().as_deref(),
            false,
            &cfg(2, 3)
        ),
        Some(WorkerStatus::NotReady)
    );
}

#[test]
fn test_state_machine_notready_to_failed_after_liveness_threshold() {
    let worker = make_worker("http://w:1", 2, 3);
    worker.set_status(WorkerStatus::NotReady);

    for i in 1..9 {
        assert_eq!(
            compute_next_status(
                &worker,
                worker.runtime_state().as_deref(),
                false,
                &cfg(2, 3)
            ),
            None,
            "iteration {i}"
        );
    }

    assert_eq!(
        compute_next_status(
            &worker,
            worker.runtime_state().as_deref(),
            false,
            &cfg(2, 3)
        ),
        Some(WorkerStatus::Failed)
    );
}

#[test]
fn test_state_machine_pending_to_failed_after_max_pending_probes() {
    let worker = make_worker("http://w:1", 2, 3);

    for _ in 0..29 {
        worker
            .runtime_state()
            .unwrap()
            .total_pending_probes_increment();
        assert_eq!(
            compute_next_status(
                &worker,
                worker.runtime_state().as_deref(),
                false,
                &cfg(2, 3)
            ),
            None
        );
    }
    worker
        .runtime_state()
        .unwrap()
        .total_pending_probes_increment();
    assert_eq!(
        compute_next_status(
            &worker,
            worker.runtime_state().as_deref(),
            false,
            &cfg(2, 3)
        ),
        Some(WorkerStatus::Failed)
    );
}

#[test]
fn test_state_machine_pending_promotes_on_success_after_prior_failures() {
    let worker = make_worker("http://w:1", 2, 3);
    for _ in 0..30 {
        worker
            .runtime_state()
            .unwrap()
            .total_pending_probes_increment();
    }
    assert_eq!(
        compute_next_status(&worker, worker.runtime_state().as_deref(), true, &cfg(2, 3)),
        Some(WorkerStatus::Ready)
    );
    assert_eq!(worker.runtime_state().unwrap().total_pending_probes(), 0);
}

#[test]
fn the_pending_cap_reads_no_pending_probe_for_a_worker_with_no_state() {
    let worker = make_worker("http://w:1", 2, 3);
    assert_eq!(worker.status(), WorkerStatus::Pending);
    for _ in 0..30 {
        worker
            .runtime_state()
            .unwrap()
            .total_pending_probes_increment();
    }
    for probe_ok in [true, false] {
        assert_eq!(
            compute_next_status(&worker, None, probe_ok, &cfg(2, 3)),
            None,
            "probe_ok {probe_ok}"
        );
    }
    assert_eq!(worker.status(), WorkerStatus::Pending);
}

#[test]
fn test_state_machine_failed_recovers_after_success_threshold() {
    let worker = make_worker("http://w:1", 2, 3);
    worker.set_status(WorkerStatus::Failed);

    assert_eq!(
        compute_next_status(
            &worker,
            worker.runtime_state().as_deref(),
            false,
            &cfg(2, 3)
        ),
        None
    );
    assert_eq!(worker.status(), WorkerStatus::Failed);

    // Failed workers recover on success_threshold consecutive successes like NotReady, because a
    // static fleet has no other way to rejoin.
    assert_eq!(
        compute_next_status(&worker, worker.runtime_state().as_deref(), true, &cfg(2, 3)),
        None
    );
    assert_eq!(
        compute_next_status(&worker, worker.runtime_state().as_deref(), true, &cfg(2, 3)),
        Some(WorkerStatus::Ready)
    );
}

#[test]
fn test_state_machine_notready_to_ready_on_success_threshold() {
    let worker = make_worker("http://w:1", 2, 3);
    worker.set_status(WorkerStatus::NotReady);

    assert_eq!(
        compute_next_status(&worker, worker.runtime_state().as_deref(), true, &cfg(2, 3)),
        None
    );
    assert_eq!(
        compute_next_status(&worker, worker.runtime_state().as_deref(), true, &cfg(2, 3)),
        Some(WorkerStatus::Ready)
    );
}

#[test]
fn test_state_machine_success_resets_failure_counter() {
    let worker = make_worker("http://w:1", 2, 3);
    worker.set_status(WorkerStatus::Ready);

    assert_eq!(
        compute_next_status(
            &worker,
            worker.runtime_state().as_deref(),
            false,
            &cfg(2, 3)
        ),
        None
    );
    assert_eq!(
        compute_next_status(
            &worker,
            worker.runtime_state().as_deref(),
            false,
            &cfg(2, 3)
        ),
        None
    );

    assert_eq!(
        compute_next_status(&worker, worker.runtime_state().as_deref(), true, &cfg(2, 3)),
        None
    );

    assert_eq!(
        compute_next_status(
            &worker,
            worker.runtime_state().as_deref(),
            false,
            &cfg(2, 3)
        ),
        None
    );
    assert_eq!(
        compute_next_status(
            &worker,
            worker.runtime_state().as_deref(),
            false,
            &cfg(2, 3)
        ),
        None
    );
    assert_eq!(worker.status(), WorkerStatus::Ready);

    assert_eq!(
        compute_next_status(
            &worker,
            worker.runtime_state().as_deref(),
            false,
            &cfg(2, 3)
        ),
        Some(WorkerStatus::NotReady)
    );
}

#[tokio::test]
async fn test_removal_candidate_strips_dp_rank_suffix() {
    // A DP-aware worker is registered as "{base}@{rank}" but the removal workflow prefix-matches
    // "{url}@", so the removal candidate must be the base URL.
    let registry = Arc::new(WorkerRegistry::new());
    let worker: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("http://10.130.99.80:30000")
            .worker_type(WorkerType::Regular)
            .health_config(cfg(2, 3))
            .dp_config(1, 4)
            .build(),
    );
    assert_eq!(worker.url(), "http://10.130.99.80:30000@1");
    worker.set_status(WorkerStatus::Failed);
    let worker_id = registry.register(worker).unwrap();

    let mut next_check = DeadlineSchedule::new();
    next_check.insert(worker_id, tokio::time::Instant::now());
    let mut in_flight = HashSet::new();
    let mut probes: ProbeFutures = FuturesUnordered::new();

    let removals = queue_due_probes(
        &registry,
        None,
        &config_removing(UnhealthyRemovalScope::AllLocal),
        &mut next_check,
        &mut in_flight,
        &mut probes,
        tokio::time::Instant::now(),
    );

    assert_eq!(removals.len(), 1);
    assert_eq!(removals[0].url, "http://10.130.99.80:30000");
}

/// With more workers due than probe slots, slots go to the workers due longest; in map order the
/// same workers filled every round and the rest were never probed.
#[tokio::test]
async fn a_worker_left_out_of_a_full_probe_round_is_probed_in_the_next() {
    let registry = Arc::new(WorkerRegistry::new());
    let start = tokio::time::Instant::now();
    let left_out = 16;
    let mut next_check = DeadlineSchedule::new();
    for i in 0..MAX_CONCURRENT_HEALTH_PROBES + left_out {
        let worker_id = registry
            .register(make_worker(&format!("http://worker-{i}:1"), 2, 3))
            .unwrap();
        next_check.insert(worker_id, start);
    }
    let config = test_config();
    let mut in_flight = HashSet::new();
    let mut probes: ProbeFutures = FuturesUnordered::new();

    let first_round = start + Duration::from_secs(1);
    let removals = queue_due_probes(
        &registry,
        None,
        &config,
        &mut next_check,
        &mut in_flight,
        &mut probes,
        first_round,
    );
    assert!(removals.is_empty());
    assert_eq!(in_flight.len(), MAX_CONCURRENT_HEALTH_PROBES);

    let probed_first = std::mem::take(&mut in_flight);
    let second_round = first_round + Duration::from_secs(60);
    let removals = queue_due_probes(
        &registry,
        None,
        &config,
        &mut next_check,
        &mut in_flight,
        &mut probes,
        second_round,
    );
    assert!(removals.is_empty());
    assert_eq!(in_flight.len(), MAX_CONCURRENT_HEALTH_PROBES);

    let never_probed = next_check
        .keys()
        .filter(|worker_id| !probed_first.contains(*worker_id) && !in_flight.contains(*worker_id))
        .count();
    assert_eq!(never_probed, 0, "workers that no round has probed");
}

#[tokio::test]
async fn the_discovery_default_removes_only_the_discovered_failed_worker() {
    let registry = Arc::new(WorkerRegistry::new());
    let static_worker = make_worker("http://static:1", 2, 3);
    static_worker.set_status(WorkerStatus::Failed);
    let static_id = registry.register(static_worker).unwrap();
    let discovered: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("http://discovered:1")
            .worker_type(WorkerType::Regular)
            .health_config(cfg(2, 3))
            .label(DISCOVERY_PROVIDER_LABEL, "file")
            .build(),
    );
    discovered.set_status(WorkerStatus::Failed);
    let discovered_id = registry.register(discovered).unwrap();

    let now = tokio::time::Instant::now();
    let mut next_check = DeadlineSchedule::from([(static_id.clone(), now), (discovered_id, now)]);
    let mut in_flight = HashSet::new();
    let mut probes: ProbeFutures = FuturesUnordered::new();
    let removals = queue_due_probes(
        &registry,
        None,
        &config_removing(UnhealthyRemovalScope::DiscoveryOwned),
        &mut next_check,
        &mut in_flight,
        &mut probes,
        now,
    );

    let removed: Vec<&str> = removals
        .iter()
        .map(|removal| removal.url.as_str())
        .collect();
    assert_eq!(removed, ["http://discovered:1"]);
    assert!(
        next_check.contains_key(&static_id) && in_flight.contains(&static_id),
        "the static worker keeps being probed"
    );
}

#[test]
fn test_reconcile_from_registry_skips_failed_workers_on_bootstrap() {
    let (registry, failed_id) = registry_with_a_failed_worker();

    let mut next_check = DeadlineSchedule::new();
    reconcile_from_registry(
        &registry,
        &mut next_check,
        &config_removing(UnhealthyRemovalScope::AllLocal),
    );

    assert!(
        !next_check.contains_key(&failed_id),
        "bootstrap reconcile must not reschedule failed workers"
    );
}

#[test]
fn test_reconcile_from_registry_keeps_failed_workers_probed_without_removal() {
    let (registry, failed_id) = registry_with_a_failed_worker();
    let mut next_check = DeadlineSchedule::new();
    reconcile_from_registry(&registry, &mut next_check, &test_config());
    assert!(
        next_check.contains_key(&failed_id),
        "a failed worker that is not being removed must keep being probed"
    );
}

#[test]
fn test_reconcile_from_registry_captures_pending_and_ready_workers() {
    let registry = Arc::new(WorkerRegistry::new());

    let pending_worker = make_worker("http://pending:1", 2, 3);
    assert_eq!(pending_worker.status(), WorkerStatus::Pending);
    let pending_id = registry.register(pending_worker).unwrap();

    let ready_worker = make_worker("http://ready:1", 2, 3);
    ready_worker.set_status(WorkerStatus::Ready);
    let ready_id = registry.register(ready_worker).unwrap();

    let mut next_check = DeadlineSchedule::new();
    reconcile_from_registry(
        &registry,
        &mut next_check,
        &config_removing(UnhealthyRemovalScope::AllLocal),
    );

    assert!(
        next_check.contains_key(&pending_id),
        "pending worker must be in the bootstrap schedule"
    );
    assert!(
        next_check.contains_key(&ready_id),
        "ready worker must be in the bootstrap schedule"
    );
}

#[test]
fn the_bootstrap_schedules_a_pending_worker_now_and_a_ready_one_an_interval_out() {
    let registry = Arc::new(WorkerRegistry::new());
    let pending_worker = make_worker("http://pending:1", 2, 3);
    assert_eq!(pending_worker.status(), WorkerStatus::Pending);
    let pending_id = registry.register(pending_worker).unwrap();
    let ready_worker = make_worker("http://ready:1", 2, 3);
    ready_worker.set_status(WorkerStatus::Ready);
    let ready_id = registry.register(ready_worker).unwrap();

    let before = tokio::time::Instant::now();
    let mut next_check = DeadlineSchedule::new();
    reconcile_from_registry(&registry, &mut next_check, &test_config());
    let after = tokio::time::Instant::now();

    assert!(
        next_check[&pending_id] <= after,
        "a worker without a verdict is due the moment the loop starts, not an interval later"
    );
    assert!(
        next_check[&ready_id] >= before + Duration::from_secs(1),
        "a worker that carries a verdict keeps its interval"
    );
}

#[tokio::test]
async fn a_worker_registered_before_the_manager_starts_is_probed_at_once_not_an_interval_later() {
    let serving = Arc::new(AtomicBool::new(true));
    let hits = Arc::new(AtomicUsize::new(0));
    let url = start_health_stub(serving, hits.clone()).await;
    let registry = Arc::new(WorkerRegistry::new());
    let worker = probed_worker(&url, ConnectionMode::Http);
    assert_eq!(worker.status(), WorkerStatus::Pending);
    registry.register(worker.clone()).unwrap();

    let started = tokio::time::Instant::now();
    let mut manager = manager_over(&registry);
    wait_until(
        started + Duration::from_secs(5),
        "a worker already in the registry at the manager's start was not probed at once: its \
         first read waits a whole interval",
        || hits.load(Ordering::SeqCst) > 0,
    )
    .await;
    wait_until(
        started + Duration::from_secs(5),
        "the first read's pass did not promote the worker",
        || worker.status() == WorkerStatus::Ready,
    )
    .await;

    manager.shutdown().await;
}

#[tokio::test]
async fn a_ready_worker_registered_before_the_manager_starts_keeps_its_interval() {
    let serving = Arc::new(AtomicBool::new(true));
    let hits = Arc::new(AtomicUsize::new(0));
    let url = start_health_stub(serving, hits.clone()).await;
    let registry = Arc::new(WorkerRegistry::new());
    let worker = probed_worker(&url, ConnectionMode::Http);
    worker.set_status(WorkerStatus::Ready);
    registry.register(worker).unwrap();

    let mut manager = manager_over(&registry);
    tokio::time::sleep(Duration::from_millis(500)).await;
    assert_eq!(
        hits.load(Ordering::SeqCst),
        0,
        "a worker that carries a verdict is read an interval after the start, not at once"
    );

    manager.shutdown().await;
}

fn registered_at(
    registry: &WorkerRegistry,
    url: &str,
    status: WorkerStatus,
    check_interval_secs: u64,
) -> WorkerId {
    let worker: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new(url)
            .worker_type(WorkerType::Regular)
            .health_config(HealthCheckConfig {
                check_interval_secs,
                ..HealthCheckConfig::default()
            })
            .build(),
    );
    worker.set_status(status);
    registry.register(worker).unwrap()
}

fn ready_scripted_worker(url: &str, healthy: bool) -> Arc<dyn Worker> {
    let worker: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new(url)
            .connection_mode(ConnectionMode::Grpc)
            .engine_connection(ScriptedAnswers::answering_health(Ok(HealthAnswer {
                healthy,
                message: String::new(),
            })))
            .health_config(HealthCheckConfig {
                failure_threshold: 1,
                check_interval_secs: 60,
                ..HealthCheckConfig::default()
            })
            .build(),
    );
    worker.set_status(WorkerStatus::Ready);
    worker
}

#[tokio::test(start_paused = true)]
async fn the_standing_seed_arms_every_worker_at_the_instant_it_did() {
    let registry = Arc::new(WorkerRegistry::new());
    let pending = registered_at(&registry, "http://pending:1", WorkerStatus::Pending, 7);
    let ready = registered_at(&registry, "http://ready:1", WorkerStatus::Ready, 7);
    let demoted = registered_at(&registry, "http://demoted:1", WorkerStatus::NotReady, 0);
    let failed = registered_at(&registry, "http://failed:1", WorkerStatus::Failed, 9);
    let draining = registered_at(&registry, "http://draining:1", WorkerStatus::Ready, 7);
    registry.transition_status(&draining, WorkerStatus::Draining);
    registry
        .register(unprobed_worker("http://unprobed:1"))
        .unwrap();

    let now = tokio::time::Instant::now();
    let after = |secs| now + Duration::from_secs(secs);
    let mut standing = DeadlineSchedule::from([
        (pending, now),
        (ready, after(7)),
        (demoted, after(5)),
        (failed.clone(), after(9)),
    ]);

    let mut seeded = DeadlineSchedule::new();
    reconcile_from_registry(&registry, &mut seeded, &test_config());
    assert_eq!(seeded, standing, "the standing seed moved");
    let mut unstated = DeadlineSchedule::new();
    reconcile_with_first_due(&registry, &mut unstated, &test_config(), |_| None);
    assert_eq!(
        unstated, standing,
        "a host that states no time must seed as the standing starts do"
    );

    standing.remove(&failed);
    let mut removing = DeadlineSchedule::new();
    reconcile_from_registry(
        &registry,
        &mut removing,
        &config_removing(UnhealthyRemovalScope::AllLocal),
    );
    assert_eq!(removing, standing, "the standing seed under removal moved");
}

#[tokio::test(start_paused = true)]
async fn the_standing_starts_first_probe_a_worker_with_a_verdict_one_interval_out() {
    let judged = Arc::new(WorkerRegistry::new());
    let failing = ready_scripted_worker("grpc://failing:1", false);
    judged.register(failing.clone()).unwrap();
    let mut plain = WorkerManager::start(judged, test_config(), None);

    let told = Arc::new(WorkerRegistry::new());
    told.register(ready_scripted_worker("grpc://passing:1", true))
        .unwrap();
    let sink = Arc::new(RecordingSink::answering(ProbeAnswer::Stood(
        WorkerStatus::Ready,
    )));
    let mut over_a_sink = WorkerManager::start_with_sink(told, sink.clone(), test_config(), None);

    tokio::time::sleep(Duration::from_secs(59)).await;
    assert_eq!(
        failing.status(),
        WorkerStatus::Ready,
        "`start` probed a worker with a verdict ahead of its interval"
    );
    assert!(
        sink.probes.lock().is_empty(),
        "`start_with_sink` probed a worker with a verdict ahead of its interval"
    );

    tokio::time::sleep(Duration::from_secs(2)).await;
    assert_eq!(
        failing.status(),
        WorkerStatus::NotReady,
        "`start` did not probe the worker at its interval"
    );
    assert_eq!(
        sink.probes.lock().len(),
        1,
        "`start_with_sink` did not probe the worker at its interval"
    );

    plain.shutdown().await;
    over_a_sink.shutdown().await;
}

#[tokio::test(start_paused = true)]
async fn a_hosts_first_due_time_arms_a_worker_that_carries_a_verdict() {
    let registry = Arc::new(WorkerRegistry::new());
    let at = |url: &str, status| registered_at(&registry, url, status, 60);
    let waits = at("http://waits:1", WorkerStatus::Ready);
    let due = at("http://due:1", WorkerStatus::NotReady);
    let far = at("http://far:1", WorkerStatus::Ready);
    let unstated = at("http://unstated:1", WorkerStatus::Ready);
    let failed = at("http://failed:1", WorkerStatus::Failed);
    let pending = at("http://pending:1", WorkerStatus::Pending);
    let draining = at("http://draining:1", WorkerStatus::Ready);
    registry.transition_status(&draining, WorkerStatus::Draining);
    registry
        .register(unprobed_worker("http://unprobed:1"))
        .unwrap();

    let stated = HashMap::from([
        (waits.clone(), Duration::from_secs(20)),
        (due.clone(), Duration::ZERO),
        (far.clone(), Duration::from_secs(90)),
        (failed.clone(), Duration::from_secs(5)),
    ]);
    let asked = parking_lot::Mutex::new(HashSet::new());
    let now = tokio::time::Instant::now();
    let after = |secs| now + Duration::from_secs(secs);
    let mut seeded = DeadlineSchedule::new();
    reconcile_with_first_due(&registry, &mut seeded, &test_config(), |id| {
        asked.lock().insert(id.clone());
        stated.get(id).copied()
    });

    let armed = DeadlineSchedule::from([
        (waits.clone(), after(20)),
        (due.clone(), now),
        (far.clone(), after(60)),
        (unstated.clone(), after(60)),
        (failed.clone(), after(5)),
        (pending, now),
    ]);
    assert_eq!(seeded, armed);
    assert_eq!(
        asked.into_inner(),
        HashSet::from([waits, due, far, unstated, failed]),
        "the host is asked of each probed worker that carries a verdict, and of no other"
    );
}

#[tokio::test(start_paused = true)]
async fn the_loop_first_probes_each_worker_at_its_hosts_time_and_then_at_its_interval() {
    let registry = Arc::new(WorkerRegistry::new());
    let ready = |url: &str| registry.register(ready_scripted_worker(url, true)).unwrap();
    let due = ready("grpc://due:1");
    let waits = ready("grpc://waits:1");
    let unstated = ready("grpc://unstated:1");
    let stated = HashMap::from([
        (due.clone(), Duration::ZERO),
        (waits.clone(), Duration::from_secs(20)),
    ]);
    let sink = Arc::new(RecordingSink::answering(ProbeAnswer::Stood(
        WorkerStatus::Ready,
    )));
    let mut manager = WorkerManager::start_with_sink_due(
        registry.clone(),
        sink.clone(),
        test_config(),
        None,
        |id| stated.get(id).copied(),
    );
    let probes_of = |id: &WorkerId| {
        let seen = sink.probes.lock();
        seen.iter().filter(|(probed, ..)| probed == id).count()
    };
    let probes = || [probes_of(&due), probes_of(&waits), probes_of(&unstated)];
    let pass = |secs| tokio::time::sleep(Duration::from_secs(secs));

    pass(1).await;
    assert_eq!(probes(), [1, 0, 0], "1 s in: the due worker alone");
    pass(18).await;
    assert_eq!(probes(), [1, 0, 0], "19 s in: a wait of 20 s is not over");
    pass(2).await;
    assert_eq!(probes(), [1, 1, 0], "21 s in: the wait of 20 s is over");
    pass(38).await;
    assert_eq!(probes(), [1, 1, 0], "59 s in: no interval is over");
    pass(2).await;
    assert_eq!(
        probes(),
        [2, 1, 1],
        "61 s in: the due worker's second probe and the unstated worker's first"
    );
    pass(20).await;
    assert_eq!(
        probes(),
        [2, 2, 1],
        "81 s in: the second probe one interval behind the first launch"
    );

    manager.shutdown().await;
}

#[tokio::test]
async fn test_worker_manager_start_is_deterministic_with_preexisting_workers() {
    let registry = Arc::new(WorkerRegistry::new());
    let worker = make_worker("http://pre-existing:1", 2, 3);
    worker.set_status(WorkerStatus::Ready);
    registry.register(worker).unwrap();

    let mut manager = WorkerManager::start(
        registry,
        WorkerManagerConfig {
            default_check_interval_secs: 3600,
            remove_unhealthy: UnhealthyRemovalScope::Disabled,
        },
        None,
    );
    manager.shutdown().await;
}

#[tokio::test]
async fn a_pending_worker_that_never_passes_fails_at_the_cap_through_its_probes_own_count() {
    let registry = Arc::new(WorkerRegistry::new());
    let worker = make_worker("http://w:1", 2, 1);
    let worker_id = registry.register(worker.clone()).unwrap();
    assert_eq!(worker.status(), WorkerStatus::Pending);
    let failed_probe = || ProbeCompletion {
        worker_id: worker_id.clone(),
        worker: worker.clone(),
        expected_revision: worker.revision(),
        launched_status: WorkerStatus::Pending,
        launched_at: tokio::time::Instant::now(),
        probe_result: Err(WorkerError::HealthCheckFailed {
            url: worker.url().to_string(),
            reason: "refused".to_string(),
        }),
        probe_contact: None,
        http2_downgraded: false,
        needs_kv_refresh: false,
    };

    for probe in 1..10 {
        let applied =
            apply_probe_completion(&registry, &*registry, failed_probe(), None, None).await;
        assert!(
            matches!(applied, ProbeAnswer::Stood(_)),
            "probe {probe} of ten leaves it pending"
        );
        assert_eq!(worker.status(), WorkerStatus::Pending);
    }
    let applied = apply_probe_completion(&registry, &*registry, failed_probe(), None, None).await;
    assert!(matches!(
        applied,
        ProbeAnswer::Moved {
            old: WorkerStatus::Pending,
            new: WorkerStatus::Failed
        }
    ));
    assert_eq!(worker.status(), WorkerStatus::Failed);
}

#[tokio::test]
async fn test_apply_probe_completion_discards_stale_probe_after_replace() {
    let registry = Arc::new(WorkerRegistry::new());
    let worker = make_worker("http://w:1", 1, 1);
    worker.set_status(WorkerStatus::Ready);
    let worker_id = registry.register(worker.clone()).unwrap();
    let expected_revision = worker.revision();

    let completion = ProbeCompletion {
        worker_id: worker_id.clone(),
        worker: worker.clone(),
        expected_revision,
        launched_status: WorkerStatus::Ready,
        launched_at: tokio::time::Instant::now(),
        probe_result: Err(WorkerError::HealthCheckFailed {
            url: worker.url().to_string(),
            reason: "stale probe".to_string(),
        }),
        probe_contact: None,
        http2_downgraded: false,
        needs_kv_refresh: false,
    };

    let replacement = make_worker("http://w:1", 1, 1);
    assert!(registry.replace(&worker_id, replacement));

    let current = registry.get(&worker_id).unwrap();
    assert_eq!(current.status(), WorkerStatus::Ready);
    assert_eq!(current.revision(), expected_revision + 1);

    let result = apply_probe_completion(&registry, &*registry, completion, None, None).await;
    assert!(matches!(result, ProbeAnswer::Stale));
    assert_eq!(
        registry.get(&worker_id).unwrap().status(),
        WorkerStatus::Ready
    );
}

struct ReplacedDuringProbeQueue {
    inner: BasicWorker,
    on_metadata: parking_lot::Mutex<Option<Box<dyn FnOnce() + Send>>>,
}

impl std::fmt::Debug for ReplacedDuringProbeQueue {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        std::fmt::Debug::fmt(&self.inner, f)
    }
}

#[async_trait]
impl Worker for ReplacedDuringProbeQueue {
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
        let replace = self.on_metadata.lock().take();
        if let Some(replace) = replace {
            replace();
        }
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
        Ok(())
    }
    async fn engine_connection(&self) -> WorkerResult<Option<Arc<dyn EngineConnection>>> {
        self.inner.engine_connection().await
    }
}

#[tokio::test]
async fn a_replacement_during_probe_queue_is_not_admitted_by_the_replaced_workers_probe() {
    let registry = Arc::new(WorkerRegistry::new());
    let old = Arc::new(ReplacedDuringProbeQueue {
        inner: BasicWorkerBuilder::new("http://w:1")
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Http)
            .health_config(cfg(2, 3))
            .build(),
        on_metadata: parking_lot::Mutex::new(None),
    });
    old.set_status(WorkerStatus::Ready);
    let worker_id = registry.register(old.clone()).expect("register old worker");
    let old_revision = old.revision();

    let replacement: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("http://w:1")
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Grpc)
            .health_config(cfg(2, 3))
            .build(),
    );
    let replace_registry = Arc::clone(&registry);
    let replace_worker = Arc::clone(&replacement);
    *old.on_metadata.lock() = Some(Box::new(move || {
        replace_registry.register_or_replace_starting_anew(replace_worker, false);
    }));

    let now = tokio::time::Instant::now();
    let mut next_check = DeadlineSchedule::from([(worker_id.clone(), now)]);
    let mut in_flight = HashSet::new();
    let mut probes: ProbeFutures = FuturesUnordered::new();
    let removals = queue_due_probes(
        &registry,
        None,
        &test_config(),
        &mut next_check,
        &mut in_flight,
        &mut probes,
        now,
    );
    assert!(removals.is_empty());

    let completion = probes.next().await.expect("a queued probe");
    let expected_revision = completion.expected_revision;
    let answer = apply_probe_completion(&registry, &*registry, completion, None, None).await;
    assert_eq!(
        answer,
        ProbeAnswer::Stale,
        "a probe of the replaced worker must not apply to its replacement"
    );
    assert_eq!(expected_revision, old_revision);
    assert_eq!(
        replacement.status(),
        WorkerStatus::Pending,
        "a pending replacement must not become Ready on its predecessor's passing probe"
    );
}

#[tokio::test]
async fn a_failed_mesh_import_claimed_during_probe_queue_is_not_queued_for_stale_removal() {
    let registry = Arc::new(WorkerRegistry::new());
    let url = "http://remote:1";
    registry.on_remote_worker_state(&crate::registry::RemoteWorkerState {
        worker_id: "peer-w1".to_string(),
        model_id: "m".to_string(),
        url: url.to_string(),
        health: true,
        version: 1,
        spec: vec![],
    });
    let worker_id = registry.get_id_by_url(url).unwrap();

    let old = Arc::new(ReplacedDuringProbeQueue {
        inner: BasicWorkerBuilder::new(url)
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Http)
            .health_config(cfg(2, 3))
            .build(),
        on_metadata: parking_lot::Mutex::new(None),
    });
    assert!(
        registry.replace(&worker_id, old.clone()),
        "install test wrapper keeping Mesh origin"
    );
    assert_eq!(registry.origin_of(&worker_id), Some(WorkerOrigin::Mesh));
    old.set_status(WorkerStatus::Failed);
    let old_revision = old.revision();
    let mut events = registry.subscribe_events();

    let replacement: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new(url)
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Http)
            .health_config(cfg(2, 3))
            .build(),
    );
    let replace_registry = Arc::clone(&registry);
    let replace_id = worker_id.clone();
    let replace_worker = Arc::clone(&replacement);
    *old.on_metadata.lock() = Some(Box::new(move || {
        assert!(
            replace_registry.replace_claiming_local(&replace_id, replace_worker, old_revision),
            "claiming local ownership at old_revision succeeds"
        );
    }));

    let config = config_removing(UnhealthyRemovalScope::AllLocal);
    let now = tokio::time::Instant::now();
    let mut next_check = DeadlineSchedule::from([(worker_id.clone(), now)]);
    let mut in_flight = HashSet::new();
    let mut probes: ProbeFutures = FuturesUnordered::new();
    let removals = queue_due_probes(
        &registry,
        None,
        &config,
        &mut next_check,
        &mut in_flight,
        &mut probes,
        now,
    );

    assert!(
        removals.is_empty(),
        "a pre-claim Mesh snapshot must not queue a stale removal with revisions {:?}",
        removals
            .iter()
            .map(|r| r.expected_revision)
            .collect::<Vec<_>>()
    );
    assert!(
        next_check.contains_key(&worker_id),
        "a pre-claim Mesh snapshot must keep its schedule entry"
    );
    assert_eq!(replacement.status(), WorkerStatus::Failed);
    assert!(replacement.revision() > old_revision);

    let jobs = RecordedJobs::default();
    let mut pending_removals = HashMap::new();
    let event = events
        .try_recv()
        .expect("claiming local ownership emits a Replaced event");
    assert!(matches!(event, WorkerEvent::Replaced { .. }));
    match apply_registry_event(
        Ok(event),
        &registry,
        &mut next_check,
        &mut pending_removals,
        &mut LivenessProbeGates::default(),
        &config,
    ) {
        ControlFlow::Continue(Some(removal)) => {
            submit_removal_once(
                &registry,
                &removal,
                &jobs,
                config.remove_unhealthy,
                &mut pending_removals,
            )
            .await;
        }
        other => panic!("expected Replaced to schedule a removal, got {other:?}"),
    }
    assert!(
        events.try_recv().is_err(),
        "no further registry events were emitted"
    );
    assert!(!next_check.contains_key(&worker_id));

    let completion = probes.next().await.expect("the pre-claim probe completes");
    assert_eq!(completion.expected_revision, old_revision);
    in_flight.remove(&completion.worker_id);
    let answer = apply_probe_completion(
        &registry,
        &*registry,
        completion,
        Some((&jobs, config.remove_unhealthy)),
        None,
    )
    .await;
    assert_eq!(answer, ProbeAnswer::Stale);
    assert!(in_flight.is_empty());
    assert!(!next_check.contains_key(&worker_id));

    let expected = (
        url.to_owned(),
        worker_id.as_str().to_owned(),
        replacement.revision(),
        WorkerJobAsker::Health,
    );
    assert_eq!(*jobs.0.lock(), [expected]);
}

#[tokio::test]
async fn a_failed_mesh_import_claimed_as_local_is_removed_by_the_health_loop() {
    let registry = Arc::new(WorkerRegistry::new());
    let url = "http://remote:2";
    registry.on_remote_worker_state(&crate::registry::RemoteWorkerState {
        worker_id: "peer-w2".to_string(),
        model_id: "m".to_string(),
        url: url.to_string(),
        health: true,
        version: 1,
        spec: vec![],
    });
    let worker_id = registry.get_id_by_url(url).unwrap();
    let old = registry.get(&worker_id).unwrap();
    old.set_status(WorkerStatus::Failed);
    let old_revision = old.revision();

    let jobs = Arc::new(RecordedJobs::default());
    let mut manager = WorkerManager::maybe_start(
        Arc::clone(&registry),
        config_removing(UnhealthyRemovalScope::AllLocal),
        Some(jobs.clone()),
        true,
        false,
    )
    .expect("health checks are on");

    let replacement: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new(url)
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Http)
            .health_config(cfg(2, 3))
            .build(),
    );
    assert!(
        registry.replace_claiming_local(&worker_id, Arc::clone(&replacement), old_revision),
        "claiming local ownership at old_revision succeeds"
    );

    wait_until(
        tokio::time::Instant::now() + Duration::from_secs(2),
        "the health loop did not queue removal for a Failed mesh import claimed as local",
        || !jobs.0.lock().is_empty(),
    )
    .await;
    manager.shutdown().await;

    let expected = (
        url.to_owned(),
        worker_id.as_str().to_owned(),
        replacement.revision(),
        WorkerJobAsker::Health,
    );
    assert_eq!(*jobs.0.lock(), [expected]);
}

#[tokio::test]
async fn a_put_claiming_a_failed_mesh_import_is_not_removed_by_the_health_loop() {
    let registry = Arc::new(WorkerRegistry::new());
    let url = "http://remote:3";
    registry.on_remote_worker_state(&crate::registry::RemoteWorkerState {
        worker_id: "peer-w3".to_string(),
        model_id: "m".to_string(),
        url: url.to_string(),
        health: true,
        version: 1,
        spec: vec![],
    });
    let worker_id = registry.get_id_by_url(url).unwrap();
    let old = registry.get(&worker_id).unwrap();
    old.set_status(WorkerStatus::Failed);
    let old_revision = old.revision();

    let jobs = Arc::new(RecordedJobs::default());
    let mut manager = WorkerManager::maybe_start(
        Arc::clone(&registry),
        config_removing(UnhealthyRemovalScope::AllLocal),
        Some(jobs.clone()),
        true,
        false,
    )
    .expect("health checks are on");

    let replacement: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new(url)
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Http)
            .health_config(cfg(2, 3))
            .build(),
    );
    assert!(
        registry.replace_claiming_local_unless_draining(
            &worker_id,
            Arc::clone(&replacement),
            old_revision,
        ),
        "PUT claim at old_revision succeeds"
    );
    assert_eq!(
        replacement.status(),
        WorkerStatus::Pending,
        "PUT claim over Failed must publish Pending before activation"
    );
    assert!(
        registry
            .apply_if_revision(&worker_id, replacement.revision(), |_| {
                ((), Some(WorkerStatus::Ready))
            })
            .is_some(),
        "activation marks the replacement Ready"
    );

    // Register and claim a sentinel Failed import so FIFO delivery guarantees
    // the PUT's Replaced and StatusChanged events have already been processed.
    let sentinel_url = "http://remote:3-sentinel";
    registry.on_remote_worker_state(&crate::registry::RemoteWorkerState {
        worker_id: "peer-w3-sentinel".to_string(),
        model_id: "m".to_string(),
        url: sentinel_url.to_string(),
        health: true,
        version: 1,
        spec: vec![],
    });
    let sentinel_id = registry.get_id_by_url(sentinel_url).unwrap();
    let sentinel_old = registry.get(&sentinel_id).unwrap();
    sentinel_old.set_status(WorkerStatus::Failed);
    let sentinel_rev = sentinel_old.revision();
    let sentinel_new: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new(sentinel_url)
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Http)
            .health_config(cfg(2, 3))
            .build(),
    );
    assert!(registry.replace_claiming_local(&sentinel_id, sentinel_new, sentinel_rev));

    wait_until(
        tokio::time::Instant::now() + Duration::from_secs(2),
        "sentinel removal did not reach the job queue",
        || {
            jobs.0
                .lock()
                .iter()
                .any(|(recorded_url, ..)| recorded_url == sentinel_url)
        },
    )
    .await;
    manager.shutdown().await;

    assert!(
        !jobs
            .0
            .lock()
            .iter()
            .any(|(recorded_url, ..)| recorded_url == url),
        "PUT replacement must not be queued for health removal: {:?}",
        *jobs.0.lock()
    );
}

#[tokio::test]
async fn an_upsert_claiming_a_failed_mesh_import_is_not_removed_by_the_health_loop() {
    let registry = Arc::new(WorkerRegistry::new());
    let url = "http://remote:4";
    registry.on_remote_worker_state(&crate::registry::RemoteWorkerState {
        worker_id: "peer-w4".to_string(),
        model_id: "m".to_string(),
        url: url.to_string(),
        health: true,
        version: 1,
        spec: vec![],
    });
    let worker_id = registry.get_id_by_url(url).unwrap();
    registry
        .get(&worker_id)
        .unwrap()
        .set_status(WorkerStatus::Failed);

    let jobs = Arc::new(RecordedJobs::default());
    let mut manager = WorkerManager::maybe_start(
        Arc::clone(&registry),
        config_removing(UnhealthyRemovalScope::AllLocal),
        Some(jobs.clone()),
        true,
        false,
    )
    .expect("health checks are on");

    let replacement: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new(url)
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Http)
            .health_config(cfg(2, 3))
            .build(),
    );
    let upserted_id = registry.register_or_replace_clearing_drain(Arc::clone(&replacement));
    assert_eq!(upserted_id, worker_id);
    assert_eq!(
        replacement.status(),
        WorkerStatus::Pending,
        "Upsert over Failed must publish Pending before activation"
    );
    assert!(
        registry
            .transition_status(&worker_id, WorkerStatus::Ready)
            .is_some(),
        "activation marks the upserted replacement Ready"
    );

    let sentinel_url = "http://remote:4-sentinel";
    registry.on_remote_worker_state(&crate::registry::RemoteWorkerState {
        worker_id: "peer-w4-sentinel".to_string(),
        model_id: "m".to_string(),
        url: sentinel_url.to_string(),
        health: true,
        version: 1,
        spec: vec![],
    });
    let sentinel_id = registry.get_id_by_url(sentinel_url).unwrap();
    let sentinel_old = registry.get(&sentinel_id).unwrap();
    sentinel_old.set_status(WorkerStatus::Failed);
    let sentinel_rev = sentinel_old.revision();
    let sentinel_new: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new(sentinel_url)
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Http)
            .health_config(cfg(2, 3))
            .build(),
    );
    assert!(registry.replace_claiming_local(&sentinel_id, sentinel_new, sentinel_rev));

    wait_until(
        tokio::time::Instant::now() + Duration::from_secs(2),
        "sentinel removal did not reach the job queue",
        || {
            jobs.0
                .lock()
                .iter()
                .any(|(recorded_url, ..)| recorded_url == sentinel_url)
        },
    )
    .await;
    manager.shutdown().await;

    assert!(
        !jobs
            .0
            .lock()
            .iter()
            .any(|(recorded_url, ..)| recorded_url == url),
        "Upsert replacement must not be queued for health removal: {:?}",
        *jobs.0.lock()
    );
}

#[tokio::test]
async fn a_patch_disabling_health_checks_on_a_failed_mesh_import_is_not_removed() {
    let registry = Arc::new(WorkerRegistry::new());
    let url = "http://remote:5";
    registry.on_remote_worker_state(&crate::registry::RemoteWorkerState {
        worker_id: "peer-w5".to_string(),
        model_id: "m".to_string(),
        url: url.to_string(),
        health: true,
        version: 1,
        spec: vec![],
    });
    let worker_id = registry.get_id_by_url(url).unwrap();
    let old = registry.get(&worker_id).unwrap();
    old.set_status(WorkerStatus::Failed);
    let old_revision = old.revision();

    let jobs = Arc::new(RecordedJobs::default());
    let mut manager = WorkerManager::maybe_start(
        Arc::clone(&registry),
        config_removing(UnhealthyRemovalScope::AllLocal),
        Some(jobs.clone()),
        true,
        false,
    )
    .expect("health checks are on");

    let replacement: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new(url)
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Http)
            .health_config(HealthCheckConfig {
                disable_health_check: true,
                ..cfg(2, 3)
            })
            .build(),
    );
    assert!(registry.replace_claiming_local(&worker_id, Arc::clone(&replacement), old_revision));
    assert_eq!(
        replacement.status(),
        WorkerStatus::Ready,
        "PATCH disabling health checks must set Ready under the replacement lock"
    );

    let draining_url = "http://local:5-draining";
    let draining_old: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new(draining_url)
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Http)
            .health_config(cfg(2, 3))
            .build(),
    );
    let draining_id = registry.register(draining_old.clone()).unwrap();
    registry.transition_status(&draining_id, WorkerStatus::Draining);
    let draining_new: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new(draining_url)
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Http)
            .health_config(HealthCheckConfig {
                disable_health_check: true,
                ..cfg(2, 3)
            })
            .build(),
    );
    assert!(registry.replace_claiming_local(
        &draining_id,
        Arc::clone(&draining_new),
        draining_old.revision(),
    ));
    assert_eq!(
        draining_new.status(),
        WorkerStatus::Draining,
        "PATCH disabling health checks must not clear Draining"
    );

    let sentinel_url = "http://remote:5-sentinel";
    registry.on_remote_worker_state(&crate::registry::RemoteWorkerState {
        worker_id: "peer-w5-sentinel".to_string(),
        model_id: "m".to_string(),
        url: sentinel_url.to_string(),
        health: true,
        version: 1,
        spec: vec![],
    });
    let sentinel_id = registry.get_id_by_url(sentinel_url).unwrap();
    let sentinel_old = registry.get(&sentinel_id).unwrap();
    sentinel_old.set_status(WorkerStatus::Failed);
    let sentinel_rev = sentinel_old.revision();
    let sentinel_new: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new(sentinel_url)
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Http)
            .health_config(cfg(2, 3))
            .build(),
    );
    assert!(registry.replace_claiming_local(&sentinel_id, sentinel_new, sentinel_rev));

    wait_until(
        tokio::time::Instant::now() + Duration::from_secs(2),
        "sentinel removal did not reach the job queue",
        || {
            jobs.0
                .lock()
                .iter()
                .any(|(recorded_url, ..)| recorded_url == sentinel_url)
        },
    )
    .await;
    manager.shutdown().await;

    assert!(
        !jobs
            .0
            .lock()
            .iter()
            .any(|(recorded_url, ..)| recorded_url == url),
        "PATCH disabling health checks must not queue removal: {:?}",
        *jobs.0.lock()
    );
}

#[tokio::test]
async fn a_claim_before_due_snapshot_submits_only_one_removal() {
    let registry = Arc::new(WorkerRegistry::new());
    let url = "http://remote:6";
    registry.on_remote_worker_state(&crate::registry::RemoteWorkerState {
        worker_id: "peer-w6".to_string(),
        model_id: "m".to_string(),
        url: url.to_string(),
        health: true,
        version: 1,
        spec: vec![],
    });
    let worker_id = registry.get_id_by_url(url).unwrap();
    let old = registry.get(&worker_id).unwrap();
    old.set_status(WorkerStatus::Failed);
    let old_revision = old.revision();

    let jobs = Arc::new(RecordedJobs::default());
    let mut manager = WorkerManager::start_with_sink_due(
        Arc::clone(&registry),
        Arc::clone(&registry) as Arc<dyn HealthSink>,
        config_removing(UnhealthyRemovalScope::AllLocal),
        Some(jobs.clone()),
        |_| Some(Duration::ZERO),
    );

    let replacement: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new(url)
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Http)
            .health_config(cfg(2, 3))
            .build(),
    );
    assert!(registry.replace_claiming_local(&worker_id, Arc::clone(&replacement), old_revision));

    let sentinel_url = "http://remote:6-sentinel";
    registry.on_remote_worker_state(&crate::registry::RemoteWorkerState {
        worker_id: "peer-w6-sentinel".to_string(),
        model_id: "m".to_string(),
        url: sentinel_url.to_string(),
        health: true,
        version: 1,
        spec: vec![],
    });
    let sentinel_id = registry.get_id_by_url(sentinel_url).unwrap();
    let sentinel_old = registry.get(&sentinel_id).unwrap();
    sentinel_old.set_status(WorkerStatus::Failed);
    let sentinel_rev = sentinel_old.revision();
    let sentinel_new: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new(sentinel_url)
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Http)
            .health_config(cfg(2, 3))
            .build(),
    );
    assert!(registry.replace_claiming_local(&sentinel_id, sentinel_new, sentinel_rev));

    wait_until(
        tokio::time::Instant::now() + Duration::from_secs(2),
        "sentinel removal did not reach the job queue",
        || {
            jobs.0
                .lock()
                .iter()
                .any(|(recorded_url, ..)| recorded_url == sentinel_url)
        },
    )
    .await;
    manager.shutdown().await;

    let matching: Vec<_> = jobs
        .0
        .lock()
        .iter()
        .filter(|(recorded_url, ..)| recorded_url == url)
        .cloned()
        .collect();
    let expected = (
        url.to_owned(),
        worker_id.as_str().to_owned(),
        replacement.revision(),
        WorkerJobAsker::Health,
    );
    assert_eq!(
        matching,
        [expected],
        "expected exactly one removal for the claimed worker"
    );
}

#[test]
fn other_registry_events_do_not_queue_removal_or_schedule_removed_workers() {
    let registry = Arc::new(WorkerRegistry::new());
    let config = config_removing(UnhealthyRemovalScope::AllLocal);
    let mut events = registry.subscribe_events();
    let mut next_check = DeadlineSchedule::new();
    let mut pending_removals = HashMap::new();

    let url = "http://local:7";
    let worker_id = registry
        .register(probed_worker(url, ConnectionMode::Http))
        .unwrap();
    let registered_event = events.try_recv().expect("Registered event");
    assert!(matches!(registered_event, WorkerEvent::Registered { .. }));

    registry.remove(&worker_id);
    let removed_event = events.try_recv().expect("Removed event");
    assert!(matches!(removed_event, WorkerEvent::Removed { .. }));

    let outcome = apply_registry_event(
        Ok(registered_event),
        &registry,
        &mut next_check,
        &mut pending_removals,
        &mut LivenessProbeGates::default(),
        &config,
    );
    assert!(matches!(outcome, ControlFlow::Continue(None)));
    assert!(
        !next_check.contains_key(&worker_id),
        "Registered for an already-removed worker must not insert a deadline"
    );

    pending_removals.insert(worker_id.clone(), 1);
    let outcome = apply_registry_event(
        Ok(removed_event),
        &registry,
        &mut next_check,
        &mut pending_removals,
        &mut LivenessProbeGates::default(),
        &config,
    );
    assert!(matches!(outcome, ControlFlow::Continue(None)));
    assert!(!next_check.contains_key(&worker_id));
    assert!(!pending_removals.contains_key(&worker_id));

    let url2 = "http://local:8";
    let worker_id2 = registry
        .register(probed_worker(url2, ConnectionMode::Http))
        .unwrap();
    let _ = events.try_recv();
    registry.transition_status(&worker_id2, WorkerStatus::Failed);
    let _ = events.try_recv();
    pending_removals.insert(worker_id2.clone(), 0);
    registry.transition_status(&worker_id2, WorkerStatus::Ready);
    let status_event = events.try_recv().expect("StatusChanged event");
    assert!(matches!(status_event, WorkerEvent::StatusChanged { .. }));

    let outcome = apply_registry_event(
        Ok(status_event),
        &registry,
        &mut next_check,
        &mut pending_removals,
        &mut LivenessProbeGates::default(),
        &config,
    );
    assert!(matches!(outcome, ControlFlow::Continue(None)));
    assert!(
        next_check.contains_key(&worker_id2),
        "StatusChanged to Ready must re-arm the schedule"
    );
    assert!(!pending_removals.contains_key(&worker_id2));
}

#[tokio::test]
async fn lag_recovery_retains_pending_removal_for_still_failed_revision() {
    let registry = Arc::new(WorkerRegistry::new());
    let config = config_removing(UnhealthyRemovalScope::AllLocal);
    let mut events = registry.subscribe_events();
    let mut next_check = DeadlineSchedule::new();
    let mut pending_removals = HashMap::new();

    let url = "http://remote:9";
    registry.on_remote_worker_state(&crate::registry::RemoteWorkerState {
        worker_id: "peer-w9".to_string(),
        model_id: "m".to_string(),
        url: url.to_string(),
        health: true,
        version: 1,
        spec: vec![],
    });
    let worker_id = registry.get_id_by_url(url).unwrap();
    let old = registry.get(&worker_id).unwrap();
    old.set_status(WorkerStatus::Failed);
    let old_rev = old.revision();
    while events.try_recv().is_ok() {}

    let replacement: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new(url)
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Http)
            .health_config(cfg(2, 3))
            .build(),
    );
    assert!(registry.replace_claiming_local(&worker_id, Arc::clone(&replacement), old_rev));
    let replaced_event = events.try_recv().expect("Replaced event");
    assert!(matches!(replaced_event, WorkerEvent::Replaced { .. }));
    let claimed_rev = replacement.revision();

    let stale_id = registry
        .register(probed_worker("http://local:9-stale", ConnectionMode::Http))
        .unwrap();
    pending_removals.insert(worker_id.clone(), claimed_rev);
    pending_removals.insert(stale_id.clone(), 0);

    let outcome = apply_registry_event(
        Err(broadcast::error::RecvError::Lagged(1)),
        &registry,
        &mut next_check,
        &mut pending_removals,
        &mut LivenessProbeGates::default(),
        &config,
    );
    assert!(matches!(outcome, ControlFlow::Continue(None)));
    assert_eq!(
        pending_removals.get(&worker_id),
        Some(&claimed_rev),
        "still-failed worker in removal scope must remain in pending_removals after lag"
    );
    assert!(
        !pending_removals.contains_key(&stale_id),
        "worker no longer in removal scope must be pruned on lag"
    );

    let recorded = Arc::new(RecordedJobs::default());
    if let ControlFlow::Continue(Some(removal)) = apply_registry_event(
        Ok(replaced_event),
        &registry,
        &mut next_check,
        &mut pending_removals,
        &mut LivenessProbeGates::default(),
        &config,
    ) {
        submit_removal_once(
            &registry,
            &removal,
            recorded.as_ref(),
            config.remove_unhealthy,
            &mut pending_removals,
        )
        .await;
    }
    assert!(
        recorded.0.lock().is_empty(),
        "buffered Replaced after lag must not submit a duplicate removal"
    );
}

async fn spawn_admin_stub(status: StatusCode) -> String {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let app = axum::Router::new()
        .route(
            "/flush_cache",
            axum::routing::post(move || async move { status }),
        )
        .route(
            "/start_profile",
            axum::routing::post(move || async move { status }),
        )
        .route(
            "/stop_profile",
            axum::routing::post(move || async move { status }),
        );
    #[expect(
        clippy::disallowed_methods,
        reason = "test stub server lives for the duration of the test process"
    )]
    tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });
    format!("http://{addr}")
}

#[tokio::test]
async fn test_flush_cache_all_aggregates_mixed_results() {
    let ok_url = spawn_admin_stub(StatusCode::OK).await;
    let fail_url = spawn_admin_stub(StatusCode::INTERNAL_SERVER_ERROR).await;

    let registry = WorkerRegistry::new();
    registry.register(make_worker(&ok_url, 1, 1)).unwrap();
    registry.register(make_worker(&fail_url, 1, 1)).unwrap();

    let result = WorkerManager::flush_cache_all(&registry).await;

    assert_eq!(result.total_workers, 2);
    assert_eq!(result.http_workers, 2);
    assert_eq!(result.grpc_workers, 0);
    assert_eq!(result.successful, vec![ok_url]);
    assert_eq!(result.failed.len(), 1);
    assert_eq!(result.failed[0].0, fail_url);
    assert!(
        result.failed[0].1.contains("500"),
        "failure reason should carry the HTTP status: {}",
        result.failed[0].1
    );
}

#[tokio::test]
async fn test_flush_cache_all_no_workers() {
    let registry = WorkerRegistry::new();
    let result = WorkerManager::flush_cache_all(&registry).await;
    assert_eq!(result.total_workers, 0);
    assert!(result.successful.is_empty());
    assert!(result.failed.is_empty());
    assert_eq!(result.message, "No workers available for cache flush");
}

#[tokio::test]
async fn test_flush_cache_all_redacts_credentialed_urls() {
    let ok_base = spawn_admin_stub(StatusCode::OK).await;
    let fail_base = spawn_admin_stub(StatusCode::INTERNAL_SERVER_ERROR).await;
    let ok_addr = ok_base.strip_prefix("http://").unwrap();
    let fail_addr = fail_base.strip_prefix("http://").unwrap();
    let ok_url = format!("http://user:oksecret@{ok_addr}?token=qok");
    let fail_url = format!("http://admin:failsecret@{fail_addr}?token=qfail");

    let registry = WorkerRegistry::new();
    registry.register(make_worker(&ok_url, 1, 1)).unwrap();
    registry.register(make_worker(&fail_url, 1, 1)).unwrap();

    let result = WorkerManager::flush_cache_all(&registry).await;
    assert_eq!(result.successful, vec![format!("http://***@{ok_addr}")]);
    assert_eq!(result.failed.len(), 1);
    assert_eq!(result.failed[0].0, format!("http://***@{fail_addr}"));

    let (result, raw_keys) = WorkerManager::flush_cache_all_with_keys(&registry).await;
    assert_eq!(result.successful, vec![format!("http://***@{ok_addr}")]);
    assert_eq!(result.failed.len(), 1);
    assert_eq!(result.failed[0].0, format!("http://***@{fail_addr}"));
    assert_eq!(raw_keys, vec![ok_url]);
}

#[tokio::test]
async fn test_flush_cache_all_masks_unranked_digit_host_errors() {
    let registry = WorkerRegistry::new();

    registry
        .register(Arc::new(
            <builder::BasicWorkerBuilder>::new("grpc://user@2130706433")
                .connection_mode(ConnectionMode::Grpc)
                .build(),
        ))
        .unwrap();
    registry
        .register(Arc::new(
            BasicWorkerBuilder::new("grpc://rpcuser@2130706434")
                .connection_mode(ConnectionMode::Grpc)
                .engine_connection(FlushedEngine::failing(tonic::Status::unavailable(
                    "backend down",
                )))
                .build(),
        ))
        .unwrap();
    registry
        .register(Arc::new(
            BasicWorkerBuilder::new("grpc://authuser@2130706435")
                .connection_mode(ConnectionMode::Grpc)
                .engine_connection(FlushedEngine::failing(tonic::Status::unauthenticated(
                    "bad token",
                )))
                .build(),
        ))
        .unwrap();
    let mut policy_status = tonic::Status::unavailable(STALE_POOL_TLS_POLICY);
    policy_status.set_source(Arc::new(GrpcPolicyRefusal(STALE_POOL_TLS_POLICY)));
    registry
        .register(Arc::new(
            BasicWorkerBuilder::new("grpc://policyuser@2130706436")
                .connection_mode(ConnectionMode::Grpc)
                .engine_connection(FlushedEngine::failing(policy_status))
                .build(),
        ))
        .unwrap();

    let tls_pool_reg = Arc::new(PoolBackendTlsRegistry::new());
    let pool = InferencePoolKey::new("ml", "digit-http-pool").unwrap();
    let stale_guard = PoolTlsPolicyGuard::plaintext(Arc::clone(&tls_pool_reg), pool);
    tls_pool_reg.replace_snapshot(HashMap::new(), HashSet::new());
    registry
        .register(Arc::new(
            BasicWorkerBuilder::new("http://tlsuser@2130706437")
                .connection_mode(ConnectionMode::Http)
                .http_client_policy_guard(stale_guard)
                .build(),
        ))
        .unwrap();

    registry
        .register(Arc::new(
            <builder::BasicWorkerBuilder>::new("tcp://zmqconn@2130706438")
                .connection_mode(ConnectionMode::Zmq)
                .build(),
        ))
        .unwrap();
    let zmq_fail = FlushedEngine::failing(tonic::Status::unavailable("zmq down"));
    registry
        .register(Arc::new(
            BasicWorkerBuilder::new("tcp://zmqrpc@2130706439")
                .connection_mode(ConnectionMode::Zmq)
                .shared_engine_connection(shared_zmq_slot(&zmq_fail))
                .build(),
        ))
        .unwrap();

    registry
        .register(Arc::new(
            <builder::BasicWorkerBuilder>::new("grpc://dpuser:dpsecret@ranked-fail:8000")
                .connection_mode(ConnectionMode::Grpc)
                .dp_config(1, 2)
                .build(),
        ))
        .unwrap();

    let result = WorkerManager::flush_cache_all(&registry).await;
    assert_eq!(result.total_workers, 8);
    assert!(result.successful.is_empty());

    let mut expected_workers = vec![
        "grpc://***@2130706433".to_string(),
        "grpc://***@2130706434".to_string(),
        "grpc://***@2130706435".to_string(),
        "grpc://***@2130706436".to_string(),
        "http://***@2130706437".to_string(),
        "tcp://***@2130706438".to_string(),
        "tcp://***@2130706439".to_string(),
        "grpc://***@ranked-fail:8000@1".to_string(),
    ];
    expected_workers.sort();
    let mut failed_workers: Vec<String> = result.failed.iter().map(|(w, _)| w.clone()).collect();
    failed_workers.sort();
    assert_eq!(failed_workers, expected_workers);

    let secrets = [
        "user",
        "rpcuser",
        "authuser",
        "policyuser",
        "tlsuser",
        "zmqconn",
        "zmqrpc",
        "dpuser",
        "dpsecret",
    ];
    for (worker, err) in &result.failed {
        assert!(
            err.contains(worker.as_str()),
            "error for {worker} must include redacted worker URL: {err}"
        );
        for secret in secrets {
            assert!(
                !worker.contains(secret) && !err.contains(secret),
                "leaked `{secret}` in ({worker}, {err})"
            );
        }
    }

    #[cfg(feature = "axum")]
    {
        use axum::response::IntoResponse;

        let response = result.into_response();
        assert_eq!(response.status(), StatusCode::PARTIAL_CONTENT);
        let bytes = axum::body::to_bytes(response.into_body(), 1 << 20)
            .await
            .unwrap();
        let raw_text = String::from_utf8(bytes.to_vec()).unwrap();
        for secret in secrets {
            assert!(
                !raw_text.contains(secret),
                "206 body leaked `{secret}`: {raw_text}"
            );
        }
    }
}

#[tokio::test]
async fn test_flush_cache_all_strips_http_query_rank_suffix_from_errors() {
    let fail_base = spawn_admin_stub(StatusCode::INTERNAL_SERVER_ERROR).await;
    let unauth_base = spawn_admin_stub(StatusCode::UNAUTHORIZED).await;
    let fail_addr = fail_base.strip_prefix("http://").unwrap();
    let unauth_addr = unauth_base.strip_prefix("http://").unwrap();

    let single_500 = format!("http://{fail_addr}?token=@1234#local");
    let single_401 = format!("http://{unauth_addr}?token=@5678#local");
    let dp_500_base = format!("http://dpadmin:dpsecret@{fail_addr}?token=@2345#local");
    let dp_401_base = format!("http://dpauth:dpauthsecret@{unauth_addr}?token=@6789#local");

    let registry = WorkerRegistry::new();
    registry.register(make_worker(&single_500, 1, 1)).unwrap();
    registry.register(make_worker(&single_401, 1, 1)).unwrap();
    let shared_http = Arc::new(LazyHttpClient::deferred());
    for rank in 0..2 {
        registry
            .register(Arc::new(
                BasicWorkerBuilder::new(&dp_500_base)
                    .connection_mode(ConnectionMode::Http)
                    .dp_config(rank, 2)
                    .build(),
            ))
            .unwrap();
        registry
            .register(Arc::new(
                BasicWorkerBuilder::new(&dp_401_base)
                    .connection_mode(ConnectionMode::Http)
                    .dp_config(rank, 2)
                    .api_key("wrong")
                    .http_client_slot(Arc::clone(&shared_http))
                    .build(),
            ))
            .unwrap();
    }

    let result = WorkerManager::flush_cache_all(&registry).await;
    assert_eq!(result.total_workers, 6);
    assert!(result.successful.is_empty());

    let mut expected_workers = vec![
        format!("http://{fail_addr}"),
        format!("http://{unauth_addr}"),
        format!("http://***@{fail_addr}@0"),
        format!("http://***@{fail_addr}@1"),
        format!("http://***@{unauth_addr}@0"),
        format!("http://***@{unauth_addr}@1"),
    ];
    expected_workers.sort();
    let mut failed_workers: Vec<String> = result.failed.iter().map(|(w, _)| w.clone()).collect();
    failed_workers.sort();
    assert_eq!(failed_workers, expected_workers);

    let forbidden = [
        "@1234",
        "@5678",
        "@2345",
        "@6789",
        "token",
        "local",
        "dpadmin",
        "dpsecret",
        "dpauth",
        "dpauthsecret",
    ];
    for (worker, err) in &result.failed {
        let host = worker
            .strip_suffix("@0")
            .or_else(|| worker.strip_suffix("@1"))
            .unwrap_or(worker.as_str());
        assert!(
            err.contains(&format!("{host}/flush_cache: HTTP ")),
            "{worker}: {err}"
        );
        for bad in forbidden {
            assert!(
                !worker.contains(bad) && !err.contains(bad),
                "leaked `{bad}` in ({worker}, {err})"
            );
        }
    }

    #[cfg(feature = "axum")]
    {
        use axum::response::IntoResponse;

        let response = result.into_response();
        assert_eq!(response.status(), StatusCode::PARTIAL_CONTENT);
        let bytes = axum::body::to_bytes(response.into_body(), 1 << 20)
            .await
            .unwrap();
        let raw_text = String::from_utf8(bytes.to_vec()).unwrap();
        for bad in forbidden {
            assert!(
                !raw_text.contains(bad),
                "206 body leaked `{bad}`: {raw_text}"
            );
        }
    }
}

#[derive(Debug)]
struct FlushGate {
    in_flight: AtomicUsize,
    peak: AtomicUsize,
    entered: watch::Sender<usize>,
    release: watch::Receiver<bool>,
}

impl FlushGate {
    async fn pass(&self) {
        self.pass_counting(None).await;
    }

    async fn pass_counting(&self, transport_in_flight: Option<&AtomicUsize>) {
        if let Some(counter) = transport_in_flight {
            counter.fetch_add(1, Ordering::SeqCst);
        }
        let now = self.in_flight.fetch_add(1, Ordering::SeqCst) + 1;
        self.peak.fetch_max(now, Ordering::SeqCst);
        self.entered.send_modify(|n| *n += 1);
        let mut release = self.release.clone();
        let _ = release.wait_for(|&go| go).await;
        self.in_flight.fetch_sub(1, Ordering::SeqCst);
        if let Some(counter) = transport_in_flight {
            counter.fetch_sub(1, Ordering::SeqCst);
        }
    }
}

/// An engine connection that carries the admin calls and counts the cache flushes it is
/// asked for. Each flush fails with `status` when it is set; otherwise the first
/// `timed_out` of them time out, and each later one passes.
#[derive(Clone, Debug, Default)]
struct FlushedEngine {
    flushes: Arc<AtomicUsize>,
    timed_out: usize,
    status: Option<tonic::Status>,
    gate: Option<Arc<FlushGate>>,
}

impl FlushedEngine {
    fn failing(status: tonic::Status) -> Self {
        Self {
            status: Some(status),
            ..Default::default()
        }
    }

    fn flushes(&self) -> usize {
        self.flushes.load(Ordering::SeqCst)
    }
}

fn unasked<T>() -> Result<T, tonic::Status> {
    Err(tonic::Status::unimplemented("a flush asks no such call"))
}

#[async_trait]
impl EngineConnection for FlushedEngine {
    fn carries_admin_calls(&self) -> bool {
        true
    }

    fn is_alive(&self) -> bool {
        true
    }

    async fn health_answer(&self) -> Result<HealthAnswer, tonic::Status> {
        unasked()
    }

    async fn get_loads(&self) -> Result<WorkerLoadResponse, tonic::Status> {
        unasked()
    }

    async fn flush_cache(&self, _timeout_s: f32) -> Result<AdminAnswer, tonic::Status> {
        if let Some(gate) = &self.gate {
            gate.pass().await;
        }
        let n = self.flushes.fetch_add(1, Ordering::SeqCst);
        if let Some(status) = &self.status {
            return Err(status.clone());
        }
        if n < self.timed_out {
            return Err(tonic::Status::deadline_exceeded("the flush timed out"));
        }
        Ok(AdminAnswer {
            success: true,
            message: String::new(),
        })
    }

    async fn start_profile(&self, _options: &ProfileOptions) -> Result<AdminAnswer, tonic::Status> {
        unasked()
    }

    async fn stop_profile(&self) -> Result<AdminAnswer, tonic::Status> {
        unasked()
    }

    async fn model_labels(&self) -> Result<HashMap<String, String>, tonic::Status> {
        unasked()
    }

    async fn server_labels(&self) -> Result<HashMap<String, String>, tonic::Status> {
        unasked()
    }

    async fn subscribe_kv_events(
        &self,
        _start_seq: u64,
    ) -> Result<tonic::Streaming<crate::common_proto::KvEventBatch>, tonic::Status> {
        unasked()
    }

    async fn subscribe_load_records(&self) -> Result<LoadRecordStream, tonic::Status> {
        unasked()
    }
}

fn shared_zmq_slot<E: EngineConnection + Clone>(engine: &E) -> Arc<EngineConnectionCache> {
    let connection: Arc<dyn EngineConnection> = Arc::new(engine.clone());
    Arc::new(EngineConnectionCache::new(tokio::sync::OnceCell::from(
        connection,
    )))
}

fn zmq_rank_workers_on(base: &str, shared: &Arc<EngineConnectionCache>) -> [Arc<dyn Worker>; 2] {
    [0, 1].map(|rank| {
        Arc::new(
            BasicWorkerBuilder::new(base)
                .connection_mode(ConnectionMode::Zmq)
                .dp_config(rank, 2)
                .shared_engine_connection(Arc::clone(shared))
                .build(),
        ) as Arc<dyn Worker>
    })
}

/// The two rank workers of the ZMQ engine at `base`, with the one connection `engine`
/// between them, as a registration builds them.
fn zmq_rank_workers<E: EngineConnection + Clone>(base: &str, engine: &E) -> [Arc<dyn Worker>; 2] {
    zmq_rank_workers_on(base, &shared_zmq_slot(engine))
}

#[derive(Clone)]
struct PerRankFlushEngine {
    outcome: Result<AdminAnswer, tonic::Status>,
    ok_ranks: Option<Vec<Option<usize>>>,
}

#[async_trait]
impl EngineConnection for PerRankFlushEngine {
    fn carries_admin_calls(&self) -> bool {
        true
    }
    fn is_alive(&self) -> bool {
        true
    }
    async fn health_answer(&self) -> Result<HealthAnswer, tonic::Status> {
        unasked()
    }
    async fn get_loads(&self) -> Result<WorkerLoadResponse, tonic::Status> {
        unasked()
    }
    async fn flush_cache(&self, _timeout_s: f32) -> Result<AdminAnswer, tonic::Status> {
        self.outcome.clone()
    }
    async fn flush_cache_ranks(
        &self,
        _timeout_s: f32,
        ok: &mut RankSet,
    ) -> Result<AdminAnswer, tonic::Status> {
        *ok = self.ok_ranks.clone();
        self.outcome.clone()
    }
    async fn start_profile(&self, _: &ProfileOptions) -> Result<AdminAnswer, tonic::Status> {
        unasked()
    }
    async fn stop_profile(&self) -> Result<AdminAnswer, tonic::Status> {
        unasked()
    }
    async fn model_labels(&self) -> Result<HashMap<String, String>, tonic::Status> {
        unasked()
    }
    async fn server_labels(&self) -> Result<HashMap<String, String>, tonic::Status> {
        unasked()
    }
    async fn subscribe_kv_events(
        &self,
        _: u64,
    ) -> Result<tonic::Streaming<crate::common_proto::KvEventBatch>, tonic::Status> {
        unasked()
    }
    async fn subscribe_load_records(&self) -> Result<LoadRecordStream, tonic::Status> {
        unasked()
    }
}

#[tokio::test]
async fn flush_cache_all_with_keys_maps_per_rank_zmq_outcomes_independently() {
    let base = "tcp://user:secret@127.0.0.1:9100";
    let partial = PerRankFlushEngine {
        outcome: Ok(AdminAnswer {
            success: false,
            message: "rank 1 busy".into(),
        }),
        ok_ranks: Some(vec![Some(0)]),
    };
    let reg = WorkerRegistry::new();
    for w in zmq_rank_workers(base, &partial) {
        reg.register(w).unwrap();
    }
    let (res, keys) = WorkerManager::flush_cache_all_with_keys(&reg).await;
    assert_eq!(res.successful, vec!["tcp://***@127.0.0.1:9100@0"]);
    assert_eq!(keys, vec![format!("{base}@0")]);
    assert_eq!(res.failed.len(), 1);
    assert_eq!(res.failed[0].0, "tcp://***@127.0.0.1:9100@1");
    assert!(res.failed[0].1.contains("rank 1 busy") && !res.failed[0].1.contains("secret"));

    let timeout = PerRankFlushEngine {
        outcome: Err(tonic::Status::deadline_exceeded("rank 1 timed out")),
        ok_ranks: Some(vec![Some(0)]),
    };
    let reg_to = WorkerRegistry::new();
    for w in zmq_rank_workers("ipc:///tmp/to", &timeout) {
        reg_to.register(w).unwrap();
    }
    let (res, keys) = WorkerManager::flush_cache_all_with_keys(&reg_to).await;
    assert_eq!(res.successful, vec!["ipc:///tmp/to@0"]);
    assert_eq!(keys, vec!["ipc:///tmp/to@0"]);
    assert_eq!(res.failed.len(), 1);
    assert_eq!(res.failed[0].0, "ipc:///tmp/to@1");

    let all_fail = PerRankFlushEngine {
        outcome: Ok(AdminAnswer {
            success: false,
            message: "all busy".into(),
        }),
        ok_ranks: Some(vec![]),
    };
    let reg_fail = WorkerRegistry::new();
    for w in zmq_rank_workers("ipc:///tmp/af", &all_fail) {
        reg_fail.register(w).unwrap();
    }
    let (res, keys) = WorkerManager::flush_cache_all_with_keys(&reg_fail).await;
    assert!(res.successful.is_empty() && keys.is_empty());
    assert_eq!(res.failed.len(), 2);

    let missing_rank = PerRankFlushEngine {
        outcome: Ok(AdminAnswer {
            success: true,
            message: String::new(),
        }),
        ok_ranks: Some(vec![Some(0), Some(1)]),
    };
    let shared = shared_zmq_slot(&missing_rank);
    let reg_miss = WorkerRegistry::new();
    for w in zmq_rank_workers_on("ipc:///tmp/ms", &shared) {
        reg_miss.register(w).unwrap();
    }
    let w2 = BasicWorkerBuilder::new("ipc:///tmp/ms")
        .connection_mode(ConnectionMode::Zmq)
        .dp_config(2, 3)
        .shared_engine_connection(Arc::clone(&shared))
        .build();
    reg_miss.register(Arc::new(w2)).unwrap();
    let (res, mut keys) = WorkerManager::flush_cache_all_with_keys(&reg_miss).await;
    keys.sort();
    assert_eq!(keys, vec!["ipc:///tmp/ms@0", "ipc:///tmp/ms@1"]);
    assert_eq!(res.failed.len(), 1);
    assert_eq!(res.failed[0].0, "ipc:///tmp/ms@2");

    let reg_unranked = WorkerRegistry::new();
    let u = BasicWorkerBuilder::new("ipc:///tmp/ur")
        .connection_mode(ConnectionMode::Zmq)
        .zmq_engine_group(2)
        .shared_engine_connection(shared_zmq_slot(&partial))
        .build();
    reg_unranked.register(Arc::new(u)).unwrap();
    let (res, keys) = WorkerManager::flush_cache_all_with_keys(&reg_unranked).await;
    assert!(res.successful.is_empty() && res.failed.len() == 1);
    assert_eq!(keys, vec!["ipc:///tmp/ur"]);

    // One unattributed confirmation covers 1 unmatched rank on aggregate success, not 2.
    let one_unattributed_ok = PerRankFlushEngine {
        outcome: Ok(AdminAnswer {
            success: true,
            message: String::new(),
        }),
        ok_ranks: Some(vec![Some(0), None]),
    };
    let shared_2 = shared_zmq_slot(&one_unattributed_ok);
    let reg_2 = WorkerRegistry::new();
    for w in zmq_rank_workers_on("ipc:///tmp/ua2", &shared_2) {
        reg_2.register(w).unwrap();
    }
    let (res, mut keys) = WorkerManager::flush_cache_all_with_keys(&reg_2).await;
    keys.sort();
    assert_eq!(keys, vec!["ipc:///tmp/ua2@0", "ipc:///tmp/ua2@1"]);
    assert_eq!(res.successful.len(), 2);
    assert!(res.failed.is_empty());

    let shared_3 = shared_zmq_slot(&one_unattributed_ok);
    let reg_3 = WorkerRegistry::new();
    for w in zmq_rank_workers_on("ipc:///tmp/ua3", &shared_3) {
        reg_3.register(w).unwrap();
    }
    let w2 = BasicWorkerBuilder::new("ipc:///tmp/ua3")
        .connection_mode(ConnectionMode::Zmq)
        .dp_config(2, 3)
        .shared_engine_connection(Arc::clone(&shared_3))
        .build();
    reg_3.register(Arc::new(w2)).unwrap();
    let (res, mut keys) = WorkerManager::flush_cache_all_with_keys(&reg_3).await;
    keys.sort();
    assert_eq!(res.successful, vec!["ipc:///tmp/ua3@0"]);
    assert_eq!(
        res.failed.len(),
        2,
        "one unattributed confirmation must not credit two missing ranks as succeeded"
    );
    assert!(
        res.failed
            .iter()
            .all(|(_, msg)| msg.contains("none is attributed to this DP rank")),
        "unexpected error wording: {:?}",
        res.failed
    );
    assert_eq!(
        keys,
        vec!["ipc:///tmp/ua3@0", "ipc:///tmp/ua3@1", "ipc:///tmp/ua3@2"],
        "ambiguous ranks still conservatively clear their cache keys"
    );

    let one_unattributed_partial = PerRankFlushEngine {
        outcome: Ok(AdminAnswer {
            success: false,
            message: "rank 2 busy".into(),
        }),
        ok_ranks: Some(vec![Some(0), None]),
    };
    let reg_uap = WorkerRegistry::new();
    for w in zmq_rank_workers("ipc:///tmp/uap", &one_unattributed_partial) {
        reg_uap.register(w).unwrap();
    }
    let (res, mut keys) = WorkerManager::flush_cache_all_with_keys(&reg_uap).await;
    keys.sort();
    assert_eq!(res.successful, vec!["ipc:///tmp/uap@0"]);
    assert_eq!(res.failed.len(), 1);
    assert_eq!(res.failed[0].0, "ipc:///tmp/uap@1");
    assert_eq!(
        keys,
        vec!["ipc:///tmp/uap@0", "ipc:///tmp/uap@1"],
        "partial failure with unattributed confirmation conservatively clears unmatched rank"
    );
}

/// A flush on a DP engine reaches every rank: each ZMQ and gRPC DP engine is asked once,
/// and each rank worker is named as flushed.
#[tokio::test]
async fn a_fleet_flush_asks_a_shared_connection_once_and_names_each_rank_worker() {
    let shared = [FlushedEngine::default(), FlushedEngine::default()];
    let own = [FlushedEngine::default(), FlushedEngine::default()];
    let registry = WorkerRegistry::new();
    for (engine, base) in shared.iter().zip(["ipc:///tmp/a", "ipc:///tmp/b"]) {
        for worker in zmq_rank_workers(base, engine) {
            registry.register(worker).unwrap();
        }
    }
    for (rank, engine) in own.iter().enumerate() {
        let worker = BasicWorkerBuilder::new("grpc://engine:9000")
            .connection_mode(ConnectionMode::Grpc)
            .dp_config(rank, 2)
            .engine_connection(engine.clone())
            .build();
        registry.register(Arc::new(worker)).unwrap();
    }

    let (result, mut flushed) = WorkerManager::flush_cache_all_with_keys(&registry).await;

    let asked = |engines: &[FlushedEngine; 2]| [engines[0].flushes(), engines[1].flushes()];
    assert_eq!(
        (asked(&shared), asked(&own)),
        ([1, 1], [1, 0]),
        "one flush per ZMQ engine and one flush across the two gRPC ranks of one engine"
    );
    flushed.sort();
    let all = [
        "grpc://engine:9000@0",
        "grpc://engine:9000@1",
        "ipc:///tmp/a@0",
        "ipc:///tmp/a@1",
        "ipc:///tmp/b@0",
        "ipc:///tmp/b@1",
    ];
    assert_eq!(flushed, all);
    let mut named = result.successful;
    named.sort();
    assert_eq!(named, all);
    assert!(result.failed.is_empty(), "{:?}", result.failed);
}

/// The one flush of a shared connection times out: each rank worker is named as failed,
/// once, with that flush's error, and none as flushed, though a second flush would pass.
#[tokio::test]
async fn a_failed_flush_of_a_shared_connection_fails_each_rank_worker_once() {
    let shared = FlushedEngine {
        timed_out: 1,
        ..Default::default()
    };
    let registry = WorkerRegistry::new();
    for worker in zmq_rank_workers("ipc:///tmp/engine", &shared) {
        registry.register(worker).unwrap();
    }

    let (result, flushed) = WorkerManager::flush_cache_all_with_keys(&registry).await;

    assert_eq!(
        (result.successful.len(), result.failed.len(), flushed.len()),
        (0, 2, 0),
        "the rank workers named as flushed, those named as failed, and the flushed URLs"
    );
    let mut failed = result.failed;
    failed.sort();
    assert_eq!(failed[0].0, "ipc:///tmp/engine@0");
    assert_eq!(failed[1].0, "ipc:///tmp/engine@1");
    for (worker, err) in &failed {
        assert!(
            err.starts_with(&format!("flush_cache failed for worker {worker}: ")),
            "error for {worker} must name its own URL: {err}"
        );
        assert!(err.contains("the flush timed out"), "{err}");
    }
    assert_eq!(shared.flushes(), 1);
}

#[tokio::test]
async fn a_fleet_flush_during_zmq_rank_expansion_flushes_the_shared_connection_once() {
    let engine = FlushedEngine::default();
    let shared = shared_zmq_slot(&engine);
    let source = Arc::new(
        BasicWorkerBuilder::new("ipc:///tmp/engine")
            .connection_mode(ConnectionMode::Zmq)
            .shared_engine_connection(Arc::clone(&shared))
            .build(),
    );
    let registry = WorkerRegistry::new();
    registry.register(source).unwrap();
    for worker in zmq_rank_workers_on("ipc:///tmp/engine", &shared) {
        registry.register(worker).unwrap();
    }

    let (result, mut flushed) = WorkerManager::flush_cache_all_with_keys(&registry).await;

    assert_eq!(
        engine.flushes(),
        1,
        "source and expanded ranks share one connection"
    );
    assert_eq!(
        (
            result.total_workers,
            result.grpc_workers,
            result.zmq_workers
        ),
        (3, 3, 0)
    );
    let all = [
        "ipc:///tmp/engine",
        "ipc:///tmp/engine@0",
        "ipc:///tmp/engine@1",
    ];
    flushed.sort();
    assert_eq!(flushed, all);
    let mut named = result.successful;
    named.sort();
    assert_eq!(named, all);
    assert!(result.failed.is_empty(), "{:?}", result.failed);
}

#[tokio::test]
async fn a_mixed_fleet_flush_holds_one_concurrency_cap_across_grpc_and_zmq() {
    let (entered_tx, mut entered_rx) = watch::channel(0usize);
    let (release_tx, release_rx) = watch::channel(false);
    let gate = Arc::new(FlushGate {
        in_flight: AtomicUsize::new(0),
        peak: AtomicUsize::new(0),
        entered: entered_tx,
        release: release_rx,
    });
    let registry = WorkerRegistry::new();
    for i in 0..MAX_CONCURRENT {
        let engine = FlushedEngine {
            gate: Some(Arc::clone(&gate)),
            ..Default::default()
        };
        let grpc = BasicWorkerBuilder::new(format!("grpc://engine-{i}:9000"))
            .connection_mode(ConnectionMode::Grpc)
            .engine_connection(engine.clone())
            .build();
        registry.register(Arc::new(grpc)).unwrap();
        let zmq = BasicWorkerBuilder::new(format!("ipc:///tmp/engine-{i}"))
            .connection_mode(ConnectionMode::Zmq)
            .shared_engine_connection(shared_zmq_slot(&engine))
            .build();
        registry.register(Arc::new(zmq)).unwrap();
    }

    let flush = WorkerManager::flush_cache_all_with_keys(&registry);
    let driver = async {
        let reached = matches!(
            tokio::time::timeout(
                Duration::from_secs(2),
                entered_rx.wait_for(|&n| n >= MAX_CONCURRENT),
            )
            .await,
            Ok(Ok(_))
        );
        if reached {
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        let held = gate.in_flight.load(Ordering::SeqCst);
        let _ = release_tx.send(true);
        (reached, held)
    };
    let ((result, flushed), (reached, held)) = tokio::join!(flush, driver);

    assert!(
        reached,
        "timed out waiting for {MAX_CONCURRENT} concurrent flushes; observed peak {}",
        gate.peak.load(Ordering::SeqCst)
    );
    assert_eq!(
        held, MAX_CONCURRENT,
        "in-flight flushes while held across mixed gRPC and ZMQ fleet"
    );
    assert!(
        gate.peak.load(Ordering::SeqCst) <= MAX_CONCURRENT,
        "peak concurrent flushes {} exceeded MAX_CONCURRENT ({MAX_CONCURRENT})",
        gate.peak.load(Ordering::SeqCst)
    );
    assert_eq!(result.successful.len(), 2 * MAX_CONCURRENT);
    assert_eq!(flushed.len(), 2 * MAX_CONCURRENT);
    assert!(result.failed.is_empty(), "{:?}", result.failed);
}

#[tokio::test]
async fn a_zmq_connection_error_fails_flush_instead_of_being_skipped() {
    let unready = Arc::new(
        BasicWorkerBuilder::new("ipc:///tmp/unready")
            .connection_mode(ConnectionMode::Zmq)
            .engine_connector(Arc::new(EchoingConnector) as Arc<dyn EngineConnector>)
            .build(),
    );
    let no_connector = Arc::new(
        <builder::BasicWorkerBuilder>::new("ipc:///tmp/no-connector")
            .connection_mode(ConnectionMode::Zmq)
            .build(),
    );

    let only_failing = WorkerRegistry::new();
    only_failing
        .register(Arc::clone(&unready) as Arc<dyn Worker>)
        .unwrap();
    only_failing
        .register(Arc::clone(&no_connector) as Arc<dyn Worker>)
        .unwrap();

    let (result, flushed) = WorkerManager::flush_cache_all_with_keys(&only_failing).await;
    assert_eq!(
        (
            result.total_workers,
            result.http_workers,
            result.grpc_workers,
            result.zmq_workers,
        ),
        (2, 0, 2, 0),
        "ZMQ connection errors must not be counted as zmq_skipped"
    );
    assert!(result.successful.is_empty());
    assert!(flushed.is_empty());
    let mut failed = result.failed.clone();
    failed.sort();
    assert_eq!(failed.len(), 2);
    assert_eq!(failed[0].0, "ipc:///tmp/no-connector");
    assert!(failed[0].1.contains(NO_ENGINE_CONNECTOR), "{}", failed[0].1);
    assert_eq!(failed[1].0, "ipc:///tmp/unready");
    assert!(
        failed[1].1.contains("handshake has not completed"),
        "{}",
        failed[1].1
    );
    #[cfg(feature = "axum")]
    assert_eq!(result.into_response().status(), StatusCode::PARTIAL_CONTENT);

    let mixed = WorkerRegistry::new();
    mixed.register(unready as Arc<dyn Worker>).unwrap();
    mixed
        .register(Arc::new(
            BasicWorkerBuilder::new("ipc:///tmp/unsupported")
                .connection_mode(ConnectionMode::Zmq)
                .engine_connection(NoEngine)
                .build(),
        ))
        .unwrap();
    let ready_engine = FlushedEngine::default();
    mixed
        .register(Arc::new(
            BasicWorkerBuilder::new("ipc:///tmp/ready")
                .connection_mode(ConnectionMode::Zmq)
                .engine_connection(ready_engine.clone())
                .build(),
        ))
        .unwrap();

    let (result, flushed) = WorkerManager::flush_cache_all_with_keys(&mixed).await;
    assert_eq!(
        (
            result.total_workers,
            result.http_workers,
            result.grpc_workers,
            result.zmq_workers,
        ),
        (3, 0, 2, 1)
    );
    assert_eq!(ready_engine.flushes(), 1);
    assert_eq!(result.successful, vec!["ipc:///tmp/ready"]);
    assert_eq!(flushed, vec!["ipc:///tmp/ready"]);
    assert_eq!(result.failed.len(), 1);
    assert_eq!(result.failed[0].0, "ipc:///tmp/unready");
    assert!(
        result.message.contains("1 succeeded, 1 failed"),
        "{}",
        result.message
    );
    assert!(
        result
            .message
            .contains("1 ZMQ workers skipped: no cache-flush RPC"),
        "{}",
        result.message
    );
}

#[expect(
    clippy::disallowed_methods,
    reason = "test stub server lives for the duration of the test process"
)]
async fn spawn_counted_flush_stub(
    status: StatusCode,
    required_bearer: Option<&'static str>,
) -> (String, Arc<AtomicUsize>) {
    let hits = Arc::new(AtomicUsize::new(0));
    let hits_for_app = Arc::clone(&hits);
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let app = axum::Router::new().route(
        "/flush_cache",
        axum::routing::post(move |headers: HeaderMap| {
            let hits = Arc::clone(&hits_for_app);
            async move {
                hits.fetch_add(1, Ordering::SeqCst);
                if let Some(expected) = required_bearer {
                    let got = headers.get(AUTHORIZATION).and_then(|v| v.to_str().ok());
                    if got != Some(expected) {
                        return StatusCode::UNAUTHORIZED;
                    }
                }
                status
            }
        }),
    );
    tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });
    (format!("http://{addr}"), hits)
}

#[tokio::test]
async fn an_http_dp_engine_flushes_once_across_ranks_and_falls_back_on_client_or_auth_error() {
    let (ok_base, ok_hits) = spawn_counted_flush_stub(StatusCode::OK, None).await;
    let ok_reg = WorkerRegistry::new();
    for rank in 0..2 {
        let worker = BasicWorkerBuilder::new(&ok_base)
            .connection_mode(ConnectionMode::Http)
            .dp_config(rank, 2)
            .build();
        ok_reg.register(Arc::new(worker)).unwrap();
    }
    let (result, mut flushed) = WorkerManager::flush_cache_all_with_keys(&ok_reg).await;
    assert_eq!(
        ok_hits.load(Ordering::SeqCst),
        1,
        "HTTP DP engine must be flushed once"
    );
    assert_eq!(
        (
            result.total_workers,
            result.http_workers,
            result.grpc_workers,
            result.zmq_workers
        ),
        (2, 2, 0, 0)
    );
    let expected = [format!("{ok_base}@0"), format!("{ok_base}@1")];
    flushed.sort();
    assert_eq!(flushed, expected);
    let mut named = result.successful;
    named.sort();
    assert_eq!(named, expected);
    assert!(result.failed.is_empty(), "{:?}", result.failed);

    let (fail_base, fail_hits) =
        spawn_counted_flush_stub(StatusCode::INTERNAL_SERVER_ERROR, None).await;
    let fail_reg = WorkerRegistry::new();
    for rank in 0..2 {
        let worker = BasicWorkerBuilder::new(&fail_base)
            .connection_mode(ConnectionMode::Http)
            .dp_config(rank, 2)
            .build();
        fail_reg.register(Arc::new(worker)).unwrap();
    }
    let (result, flushed) = WorkerManager::flush_cache_all_with_keys(&fail_reg).await;
    assert_eq!(
        fail_hits.load(Ordering::SeqCst),
        1,
        "HTTP 500 must not retry every rank"
    );
    assert!(result.successful.is_empty() && flushed.is_empty());
    let mut failed = result.failed;
    failed.sort();
    assert_eq!(failed.len(), 2);
    assert_eq!(failed[0].0, format!("{fail_base}@0"));
    assert_eq!(failed[1].0, format!("{fail_base}@1"));
    for (_, err) in &failed {
        assert!(err.contains("500"), "{err}");
        assert!(!err.contains("@0") && !err.contains("@1"), "{err}");
    }

    let (tls_base, tls_hits) = spawn_counted_flush_stub(StatusCode::OK, None).await;
    let tls_pool_reg = Arc::new(PoolBackendTlsRegistry::new());
    let pool = InferencePoolKey::new("ml", "http-pool").unwrap();
    let stale_guard = PoolTlsPolicyGuard::plaintext(Arc::clone(&tls_pool_reg), pool);
    tls_pool_reg.replace_snapshot(HashMap::new(), HashSet::new());
    let tls_reg = WorkerRegistry::new();
    let rank0 = BasicWorkerBuilder::new(&tls_base)
        .connection_mode(ConnectionMode::Http)
        .dp_config(0, 2)
        .http_client_policy_guard(stale_guard)
        .build();
    let rank1 = BasicWorkerBuilder::new(&tls_base)
        .connection_mode(ConnectionMode::Http)
        .dp_config(1, 2)
        .build();
    tls_reg.register(Arc::new(rank0)).unwrap();
    tls_reg.register(Arc::new(rank1)).unwrap();
    let (result, mut flushed) = WorkerManager::flush_cache_all_with_keys(&tls_reg).await;
    assert_eq!(tls_hits.load(Ordering::SeqCst), 1);
    flushed.sort();
    assert_eq!(flushed, [format!("{tls_base}@0"), format!("{tls_base}@1")]);
    assert!(result.failed.is_empty(), "{:?}", result.failed);

    let (auth_base, auth_hits) =
        spawn_counted_flush_stub(StatusCode::OK, Some("Bearer new-key")).await;
    let auth_reg = WorkerRegistry::new();
    for (rank, key) in [(0, "old-key"), (1, "new-key")] {
        let worker = BasicWorkerBuilder::new(&auth_base)
            .connection_mode(ConnectionMode::Http)
            .dp_config(rank, 2)
            .api_key(key)
            .build();
        auth_reg.register(Arc::new(worker)).unwrap();
    }
    let (result, mut flushed) = WorkerManager::flush_cache_all_with_keys(&auth_reg).await;
    assert_eq!(auth_hits.load(Ordering::SeqCst), 2);
    flushed.sort();
    assert_eq!(
        flushed,
        [format!("{auth_base}@0"), format!("{auth_base}@1")]
    );
    assert!(result.failed.is_empty(), "{:?}", result.failed);

    let (bad_auth_base, bad_auth_hits) =
        spawn_counted_flush_stub(StatusCode::OK, Some("Bearer expected")).await;
    let shared_http = Arc::new(LazyHttpClient::deferred());
    let bad_auth_reg = WorkerRegistry::new();
    for rank in 0..2 {
        let worker = BasicWorkerBuilder::new(&bad_auth_base)
            .connection_mode(ConnectionMode::Http)
            .dp_config(rank, 2)
            .api_key("wrong")
            .http_client_slot(Arc::clone(&shared_http))
            .build();
        bad_auth_reg.register(Arc::new(worker)).unwrap();
    }
    let (result, flushed) = WorkerManager::flush_cache_all_with_keys(&bad_auth_reg).await;
    assert_eq!(
        bad_auth_hits.load(Ordering::SeqCst),
        1,
        "identical HTTP client and api_key must not resend 401 per rank"
    );
    assert!(result.successful.is_empty() && flushed.is_empty());
    assert_eq!(result.failed.len(), 2);
    for (_, err) in &result.failed {
        assert!(err.contains("401"), "{err}");
    }
}

#[tokio::test]
async fn a_grpc_dp_engine_deduplicates_timeouts_and_falls_back_past_a_broken_rank_channel() {
    let timed_out = FlushedEngine {
        timed_out: 1,
        ..Default::default()
    };
    let backup = FlushedEngine::default();
    let timeout_reg = WorkerRegistry::new();
    for (rank, engine) in [(0, &timed_out), (1, &backup)] {
        let worker = BasicWorkerBuilder::new("grpc://timeout:9000")
            .connection_mode(ConnectionMode::Grpc)
            .dp_config(rank, 2)
            .engine_connection(engine.clone())
            .build();
        timeout_reg.register(Arc::new(worker)).unwrap();
    }
    let (result, flushed) = WorkerManager::flush_cache_all_with_keys(&timeout_reg).await;
    assert_eq!(
        (timed_out.flushes(), backup.flushes()),
        (1, 0),
        "gRPC timeout must not retry remaining ranks"
    );
    assert!(result.successful.is_empty() && flushed.is_empty());
    let mut failed = result.failed;
    failed.sort();
    assert_eq!(failed.len(), 2);
    assert_eq!(failed[0].0, "grpc://timeout:9000@0");
    assert_eq!(failed[1].0, "grpc://timeout:9000@1");
    for (worker, err) in &failed {
        assert!(
            err.starts_with(&format!("flush_cache failed for worker {worker}: ")),
            "error for {worker} must name its own URL: {err}"
        );
        assert!(err.contains("the flush timed out"), "{err}");
    }

    let conn_ok = FlushedEngine::default();
    let conn_reg = WorkerRegistry::new();
    let broken_conn = <builder::BasicWorkerBuilder>::new("grpc://fallback-conn:9000")
        .connection_mode(ConnectionMode::Grpc)
        .dp_config(0, 2)
        .build();
    let good_conn = BasicWorkerBuilder::new("grpc://fallback-conn:9000")
        .connection_mode(ConnectionMode::Grpc)
        .dp_config(1, 2)
        .engine_connection(conn_ok.clone())
        .build();
    conn_reg.register(Arc::new(broken_conn)).unwrap();
    conn_reg.register(Arc::new(good_conn)).unwrap();
    let (result, mut flushed) = WorkerManager::flush_cache_all_with_keys(&conn_reg).await;
    assert_eq!(conn_ok.flushes(), 1);
    flushed.sort();
    assert_eq!(
        flushed,
        ["grpc://fallback-conn:9000@0", "grpc://fallback-conn:9000@1"]
    );
    assert!(result.failed.is_empty(), "{:?}", result.failed);

    let unavail = FlushedEngine::failing(tonic::Status::unavailable("keep-alive timed out"));
    let healthy = FlushedEngine::default();
    let unavail_reg = WorkerRegistry::new();
    for (rank, engine, key) in [(0, &unavail, "key-0"), (1, &healthy, "key-1")] {
        let worker = BasicWorkerBuilder::new("grpc://terminal-unavail:9000")
            .connection_mode(ConnectionMode::Grpc)
            .dp_config(rank, 2)
            .api_key(key)
            .engine_connection(engine.clone())
            .build();
        unavail_reg.register(Arc::new(worker)).unwrap();
    }
    let (result, flushed) = WorkerManager::flush_cache_all_with_keys(&unavail_reg).await;
    assert_eq!(
        (unavail.flushes(), healthy.flushes()),
        (1, 0),
        "Unavailable (dial or keep-alive timeout) must not walk remaining ranks"
    );
    assert!(result.successful.is_empty() && flushed.is_empty());
    let mut failed = result.failed;
    failed.sort();
    assert_eq!(failed.len(), 2);
    assert_eq!(failed[0].0, "grpc://terminal-unavail:9000@0");
    assert_eq!(failed[1].0, "grpc://terminal-unavail:9000@1");
    for (worker, err) in &failed {
        assert!(
            err.starts_with(&format!("flush_cache failed for worker {worker}: ")),
            "error for {worker} must name its own URL: {err}"
        );
    }

    let unauth = FlushedEngine::failing(tonic::Status::unauthenticated("stale key"));
    let auth_ok = FlushedEngine::default();
    let auth_reg = WorkerRegistry::new();
    for (rank, engine, key) in [(0, &unauth, "old-key"), (1, &auth_ok, "new-key")] {
        let worker = BasicWorkerBuilder::new("grpc://fallback-auth:9000")
            .connection_mode(ConnectionMode::Grpc)
            .dp_config(rank, 2)
            .api_key(key)
            .engine_connection(engine.clone())
            .build();
        auth_reg.register(Arc::new(worker)).unwrap();
    }
    let (result, mut flushed) = WorkerManager::flush_cache_all_with_keys(&auth_reg).await;
    assert_eq!((unauth.flushes(), auth_ok.flushes()), (1, 1));
    flushed.sort();
    assert_eq!(
        flushed,
        ["grpc://fallback-auth:9000@0", "grpc://fallback-auth:9000@1"]
    );
    assert!(result.failed.is_empty(), "{:?}", result.failed);

    #[derive(Debug, Default)]
    struct FailingDialConnector(AtomicUsize);
    #[async_trait]
    impl EngineConnector for FailingDialConnector {
        async fn connect_grpc(
            &self,
            _base_url: &str,
            _runtime: RuntimeType,
        ) -> Result<Arc<dyn EngineConnection>, EngineConnectError> {
            self.0.fetch_add(1, Ordering::SeqCst);
            Err(EngineConnectError::failed("connect timed out"))
        }
        async fn connect_zmq(&self, link: ZmqLink) -> Result<Arc<dyn EngineConnection>, String> {
            Err(link.base_url)
        }
        async fn dial_grpc(&self, _base_url: &str, _timeout: Duration) -> Result<(), String> {
            Err("connect timed out".to_string())
        }
    }
    let dialer = Arc::new(FailingDialConnector::default());
    let dial_reg = WorkerRegistry::new();
    for rank in 0..2 {
        let worker = BasicWorkerBuilder::new("grpc://dead-dial:9000")
            .connection_mode(ConnectionMode::Grpc)
            .dp_config(rank, 2)
            .engine_connector(Arc::clone(&dialer) as Arc<dyn EngineConnector>)
            .build();
        dial_reg.register(Arc::new(worker)).unwrap();
    }
    let (result, flushed) = WorkerManager::flush_cache_all_with_keys(&dial_reg).await;
    assert_eq!(
        dialer.0.load(Ordering::SeqCst),
        1,
        "dead gRPC engine dial failure must not walk every rank sequentially"
    );
    assert!(result.successful.is_empty() && flushed.is_empty());
    let mut failed = result.failed;
    failed.sort();
    assert_eq!(failed.len(), 2);
    assert_eq!(failed[0].0, "grpc://dead-dial:9000@0");
    assert_eq!(failed[1].0, "grpc://dead-dial:9000@1");
    for (worker, err) in &failed {
        assert!(
            err.starts_with(&format!("Network error for worker {worker}: ")),
            "error for {worker} must name its own URL: {err}"
        );
    }
}

#[tokio::test]
#[expect(
    clippy::disallowed_methods,
    reason = "test stub server lives for the duration of the test process"
)]
async fn two_http_dp_engines_sharing_an_sni_override_each_flush_once() {
    let pod_a_hits = Arc::new(AtomicUsize::new(0));
    let pod_b_hits = Arc::new(AtomicUsize::new(0));
    let (a, b) = (Arc::clone(&pod_a_hits), Arc::clone(&pod_b_hits));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let app = axum::Router::new().route(
        "/flush_cache",
        axum::routing::post(move |headers: HeaderMap| {
            let (a, b) = (Arc::clone(&a), Arc::clone(&b));
            async move {
                match headers.get(AUTHORIZATION).and_then(|v| v.to_str().ok()) {
                    Some("Bearer pod-a") => {
                        a.fetch_add(1, Ordering::SeqCst);
                    }
                    Some("Bearer pod-b") => {
                        b.fetch_add(1, Ordering::SeqCst);
                    }
                    _ => return StatusCode::BAD_REQUEST,
                }
                StatusCode::OK
            }
        }),
    );
    tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });
    let shared_sni_origin = format!("http://{addr}");

    let registry = WorkerRegistry::new();
    for (pod_base, key) in [
        ("http://10.0.0.1:8000", "pod-a"),
        ("http://10.0.0.2:8000", "pod-b"),
    ] {
        for rank in 0..2 {
            let worker = BasicWorkerBuilder::new(pod_base)
                .connection_mode(ConnectionMode::Http)
                .dp_config(rank, 2)
                .api_key(key)
                .http_request_base_url(&shared_sni_origin)
                .build();
            registry.register(Arc::new(worker)).unwrap();
        }
    }

    let (result, mut flushed) = WorkerManager::flush_cache_all_with_keys(&registry).await;
    assert_eq!(
        (
            pod_a_hits.load(Ordering::SeqCst),
            pod_b_hits.load(Ordering::SeqCst)
        ),
        (1, 1),
        "distinct pods sharing an SNI override must each flush once"
    );
    flushed.sort();
    assert_eq!(
        flushed,
        [
            "http://10.0.0.1:8000@0",
            "http://10.0.0.1:8000@1",
            "http://10.0.0.2:8000@0",
            "http://10.0.0.2:8000@1",
        ]
    );
    assert!(result.failed.is_empty(), "{:?}", result.failed);
}

#[tokio::test]
async fn an_http_dp_engine_falls_back_past_a_rank_builder_error() {
    let (base, hits) = spawn_counted_flush_stub(StatusCode::OK, Some("Bearer good-key")).await;
    let registry = WorkerRegistry::new();
    for (rank, key) in [(0, "bad\nkey"), (1, "good-key")] {
        let worker = BasicWorkerBuilder::new(&base)
            .connection_mode(ConnectionMode::Http)
            .dp_config(rank, 2)
            .api_key(key)
            .build();
        registry.register(Arc::new(worker)).unwrap();
    }

    let (result, mut flushed) = WorkerManager::flush_cache_all_with_keys(&registry).await;
    assert_eq!(
        hits.load(Ordering::SeqCst),
        1,
        "pre-send builder error on rank 0 must fall back to rank 1"
    );
    flushed.sort();
    assert_eq!(flushed, [format!("{base}@0"), format!("{base}@1")]);
    assert!(result.failed.is_empty(), "{:?}", result.failed);
}

#[tokio::test]
async fn a_grpc_dp_engine_falls_back_past_a_rank_with_unsupported_runtime() {
    #[derive(Debug)]
    struct RuntimeCheckingConnector {
        engine: FlushedEngine,
        unsupported_calls: AtomicUsize,
    }

    #[async_trait]
    impl EngineConnector for RuntimeCheckingConnector {
        async fn connect_grpc(
            &self,
            _base_url: &str,
            runtime: RuntimeType,
        ) -> Result<Arc<dyn EngineConnection>, EngineConnectError> {
            match runtime {
                RuntimeType::Sglang => Ok(Arc::new(self.engine.clone())),
                other => {
                    self.unsupported_calls.fetch_add(1, Ordering::SeqCst);
                    Err(EngineConnectError::not_dialed(format!(
                        "Unknown runtime type: {other}"
                    )))
                }
            }
        }
        async fn connect_zmq(&self, link: ZmqLink) -> Result<Arc<dyn EngineConnection>, String> {
            Err(link.base_url)
        }
        async fn dial_grpc(&self, _base_url: &str, _timeout: Duration) -> Result<(), String> {
            Ok(())
        }
    }

    let engine = FlushedEngine::default();
    let rt_connector = Arc::new(RuntimeCheckingConnector {
        engine: engine.clone(),
        unsupported_calls: AtomicUsize::new(0),
    });
    let connector = Arc::clone(&rt_connector) as Arc<dyn EngineConnector>;
    let registry = WorkerRegistry::new();
    for (rank, runtime) in [
        (0, RuntimeType::Unspecified),
        (1, RuntimeType::Unspecified),
        (2, RuntimeType::Sglang),
    ] {
        let worker = BasicWorkerBuilder::new("grpc://rt-mismatch:9000")
            .connection_mode(ConnectionMode::Grpc)
            .runtime_type(runtime)
            .dp_config(rank, 3)
            .engine_connector(Arc::clone(&connector))
            .build();
        registry.register(Arc::new(worker)).unwrap();
    }

    let (result, mut flushed) = WorkerManager::flush_cache_all_with_keys(&registry).await;
    assert_eq!(
        rt_connector.unsupported_calls.load(Ordering::SeqCst),
        1,
        "duplicate connector-originated NotDialed ranks must be deduplicated"
    );
    assert_eq!(
        engine.flushes(),
        1,
        "unsupported runtime on ranks 0 and 1 must fall back to rank 2"
    );
    flushed.sort();
    assert_eq!(
        flushed,
        [
            "grpc://rt-mismatch:9000@0",
            "grpc://rt-mismatch:9000@1",
            "grpc://rt-mismatch:9000@2"
        ]
    );
    assert!(result.failed.is_empty(), "{:?}", result.failed);
}

#[tokio::test]
async fn a_grpc_dp_engine_falls_back_past_a_local_policy_refusal() {
    let mut policy_status = tonic::Status::unavailable(STALE_POOL_TLS_POLICY);
    policy_status.set_source(Arc::new(GrpcPolicyRefusal(STALE_POOL_TLS_POLICY)));
    let refused = FlushedEngine::failing(policy_status);
    let permitted = FlushedEngine::default();
    let registry = WorkerRegistry::new();
    for (rank, engine, key) in [(0, &refused, "key-0"), (1, &permitted, "key-1")] {
        let worker = BasicWorkerBuilder::new("grpc://policy-refused:9000")
            .connection_mode(ConnectionMode::Grpc)
            .dp_config(rank, 2)
            .api_key(key)
            .engine_connection(engine.clone())
            .build();
        registry.register(Arc::new(worker)).unwrap();
    }

    let (result, mut flushed) = WorkerManager::flush_cache_all_with_keys(&registry).await;
    assert_eq!(
        (refused.flushes(), permitted.flushes()),
        (1, 1),
        "local GrpcPolicyRefusal on rank 0 must fall back to permitted rank 1"
    );
    flushed.sort();
    assert_eq!(
        flushed,
        [
            "grpc://policy-refused:9000@0",
            "grpc://policy-refused:9000@1"
        ]
    );
    assert!(result.failed.is_empty(), "{:?}", result.failed);

    let mut unrelated_source = tonic::Status::unavailable(STALE_POOL_TLS_POLICY);
    unrelated_source.set_source(Arc::new(std::io::Error::other("keep-alive timed out")));
    for (case, status) in [
        (
            "same text without marker",
            tonic::Status::unavailable(STALE_POOL_TLS_POLICY),
        ),
        ("same text with unrelated source", unrelated_source),
    ] {
        let rank0 = FlushedEngine {
            status: Some(status),
            ..Default::default()
        };
        let rank1 = FlushedEngine::default();
        let neg_reg = WorkerRegistry::new();
        for (rank, engine, key) in [(0, &rank0, "key-0"), (1, &rank1, "key-1")] {
            let worker = BasicWorkerBuilder::new("grpc://policy-spoof:9000")
                .connection_mode(ConnectionMode::Grpc)
                .dp_config(rank, 2)
                .api_key(key)
                .engine_connection(engine.clone())
                .build();
            neg_reg.register(Arc::new(worker)).unwrap();
        }
        let (result, flushed) = WorkerManager::flush_cache_all_with_keys(&neg_reg).await;
        assert_eq!(
            (rank0.flushes(), rank1.flushes()),
            (1, 0),
            "{case}: must stay terminal and never retry sibling"
        );
        assert!(result.successful.is_empty() && flushed.is_empty());
        assert_eq!(result.failed.len(), 2);
    }
}

#[tokio::test]
async fn an_uninitialized_grpc_dp_engine_deduplicates_auth_failures_by_connector_and_key() {
    #[derive(Debug)]
    struct KeyedAuthConnector {
        stale_connects: AtomicUsize,
        fresh_connects: AtomicUsize,
        stale_engine: FlushedEngine,
        fresh_engine: FlushedEngine,
    }

    #[async_trait]
    impl EngineConnector for KeyedAuthConnector {
        async fn connect_grpc(
            &self,
            _base_url: &str,
            _runtime: RuntimeType,
        ) -> Result<Arc<dyn EngineConnection>, EngineConnectError> {
            Err(EngineConnectError::not_dialed("connect_grpc_with expected"))
        }

        async fn connect_grpc_with(
            &self,
            _base_url: &str,
            _runtime: RuntimeType,
            dial: &EngineDial,
        ) -> Result<Arc<dyn EngineConnection>, EngineConnectError> {
            match dial.api_key() {
                Some("fresh-key") => {
                    self.fresh_connects.fetch_add(1, Ordering::SeqCst);
                    Ok(Arc::new(self.fresh_engine.clone()))
                }
                _ => {
                    self.stale_connects.fetch_add(1, Ordering::SeqCst);
                    Ok(Arc::new(self.stale_engine.clone()))
                }
            }
        }

        async fn connect_zmq(&self, link: ZmqLink) -> Result<Arc<dyn EngineConnection>, String> {
            Err(link.base_url)
        }

        async fn dial_grpc(&self, _base_url: &str, _timeout: Duration) -> Result<(), String> {
            Ok(())
        }
    }

    let stale_only = Arc::new(KeyedAuthConnector {
        stale_connects: AtomicUsize::new(0),
        fresh_connects: AtomicUsize::new(0),
        stale_engine: FlushedEngine::failing(tonic::Status::unauthenticated("stale key")),
        fresh_engine: FlushedEngine::default(),
    });
    let stale_reg = WorkerRegistry::new();
    for rank in 0..2 {
        let worker = BasicWorkerBuilder::new("grpc://stale-dial-auth:9000")
            .connection_mode(ConnectionMode::Grpc)
            .dp_config(rank, 2)
            .api_key("stale-key")
            .engine_connector(Arc::clone(&stale_only) as Arc<dyn EngineConnector>)
            .build();
        stale_reg.register(Arc::new(worker)).unwrap();
    }
    let (result, flushed) = WorkerManager::flush_cache_all_with_keys(&stale_reg).await;
    assert_eq!(
        (
            stale_only.stale_connects.load(Ordering::SeqCst),
            stale_only.stale_engine.flushes()
        ),
        (1, 1),
        "identical uninitialized connector and key must not dial or resend auth failure per rank"
    );
    assert!(result.successful.is_empty() && flushed.is_empty());
    let mut failed = result.failed;
    failed.sort();
    assert_eq!(failed.len(), 2);
    assert_eq!(failed[0].0, "grpc://stale-dial-auth:9000@0");
    assert_eq!(failed[1].0, "grpc://stale-dial-auth:9000@1");

    let mixed_keys = Arc::new(KeyedAuthConnector {
        stale_connects: AtomicUsize::new(0),
        fresh_connects: AtomicUsize::new(0),
        stale_engine: FlushedEngine::failing(tonic::Status::unauthenticated("stale key")),
        fresh_engine: FlushedEngine::default(),
    });
    let mixed_reg = WorkerRegistry::new();
    for (rank, key) in [(0, "stale-key"), (1, "stale-key"), (2, "fresh-key")] {
        let worker = BasicWorkerBuilder::new("grpc://mixed-dial-auth:9000")
            .connection_mode(ConnectionMode::Grpc)
            .dp_config(rank, 3)
            .api_key(key)
            .engine_connector(Arc::clone(&mixed_keys) as Arc<dyn EngineConnector>)
            .build();
        mixed_reg.register(Arc::new(worker)).unwrap();
    }
    let (result, mut flushed) = WorkerManager::flush_cache_all_with_keys(&mixed_reg).await;
    assert_eq!(
        (
            mixed_keys.stale_connects.load(Ordering::SeqCst),
            mixed_keys.stale_engine.flushes(),
            mixed_keys.fresh_connects.load(Ordering::SeqCst),
            mixed_keys.fresh_engine.flushes(),
        ),
        (1, 1, 1, 1),
        "rank 1 with same stale key skips dial while rank 2 with fresh key dials and succeeds"
    );
    flushed.sort();
    assert_eq!(
        flushed,
        [
            "grpc://mixed-dial-auth:9000@0",
            "grpc://mixed-dial-auth:9000@1",
            "grpc://mixed-dial-auth:9000@2",
        ]
    );
    assert!(result.failed.is_empty(), "{:?}", result.failed);

    let rejecting_connector = Arc::new(KeyedAuthConnector {
        stale_connects: AtomicUsize::new(0),
        fresh_connects: AtomicUsize::new(0),
        stale_engine: FlushedEngine::failing(tonic::Status::unauthenticated("stale key")),
        fresh_engine: FlushedEngine::default(),
    });
    let working_connector = Arc::new(KeyedAuthConnector {
        stale_connects: AtomicUsize::new(0),
        fresh_connects: AtomicUsize::new(0),
        stale_engine: FlushedEngine::default(),
        fresh_engine: FlushedEngine::default(),
    });
    let distinct_conn_reg = WorkerRegistry::new();
    for (rank, connector) in [
        (0, Arc::clone(&rejecting_connector)),
        (1, Arc::clone(&working_connector)),
    ] {
        let worker = BasicWorkerBuilder::new("grpc://distinct-conn-auth:9000")
            .connection_mode(ConnectionMode::Grpc)
            .dp_config(rank, 2)
            .api_key("same-key")
            .engine_connector(connector as Arc<dyn EngineConnector>)
            .build();
        distinct_conn_reg.register(Arc::new(worker)).unwrap();
    }
    let (result, mut flushed) = WorkerManager::flush_cache_all_with_keys(&distinct_conn_reg).await;
    assert_eq!(
        (
            rejecting_connector.stale_connects.load(Ordering::SeqCst),
            rejecting_connector.stale_engine.flushes(),
            working_connector.stale_connects.load(Ordering::SeqCst),
            working_connector.stale_engine.flushes(),
        ),
        (1, 1, 1, 1),
        "distinct connectors sharing the same key must both be tried"
    );
    flushed.sort();
    assert_eq!(
        flushed,
        [
            "grpc://distinct-conn-auth:9000@0",
            "grpc://distinct-conn-auth:9000@1",
        ]
    );
    assert!(result.failed.is_empty(), "{:?}", result.failed);
}

#[tokio::test]
async fn a_grpc_dp_engine_falls_back_across_independently_authenticated_prebuilt_channels() {
    let unauth = FlushedEngine::failing(tonic::Status::unauthenticated("stale key"));
    let valid = FlushedEngine::default();
    let registry = WorkerRegistry::new();
    for (rank, engine) in [(0, &unauth), (1, &valid)] {
        let worker = BasicWorkerBuilder::new("grpc://prebuilt-auth:9000")
            .connection_mode(ConnectionMode::Grpc)
            .dp_config(rank, 2)
            .engine_connection(engine.clone())
            .build();
        registry.register(Arc::new(worker)).unwrap();
    }

    let (result, mut flushed) = WorkerManager::flush_cache_all_with_keys(&registry).await;
    assert_eq!(
        (unauth.flushes(), valid.flushes()),
        (1, 1),
        "prebuilt channels with api_key == None must not suppress a valid sibling channel"
    );
    flushed.sort();
    assert_eq!(
        flushed,
        ["grpc://prebuilt-auth:9000@0", "grpc://prebuilt-auth:9000@1"]
    );
    assert!(result.failed.is_empty(), "{:?}", result.failed);
}

#[tokio::test]
#[expect(
    clippy::disallowed_methods,
    reason = "test stubs and concurrent flush task live for the duration of the test"
)]
async fn test_flush_cache_all_drops_completed_worker_before_slow_peer_finishes() {
    use tokio::sync::watch;

    let registry = Arc::new(WorkerRegistry::new());
    let (fast_done_tx, mut fast_done_rx) = watch::channel(false);
    let (slow_started_tx, mut slow_started_rx) = watch::channel(false);
    let (release_slow_tx, release_slow_rx) = watch::channel(false);

    let fast_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let fast_url = format!("http://{}", fast_listener.local_addr().unwrap());
    let fast_url_for_stub = fast_url.clone();
    let registry_for_stub = Arc::clone(&registry);
    let fast_app = axum::Router::new().route(
        "/flush_cache",
        axum::routing::post(move || {
            let registry = Arc::clone(&registry_for_stub);
            let url = fast_url_for_stub.clone();
            let done_tx = fast_done_tx.clone();
            async move {
                assert!(registry.remove_by_url(&url).is_some());
                let _ = done_tx.send(true);
                StatusCode::OK
            }
        }),
    );
    tokio::spawn(async move {
        axum::serve(fast_listener, fast_app).await.unwrap();
    });

    let slow_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let slow_url = format!("http://{}", slow_listener.local_addr().unwrap());
    let slow_app = axum::Router::new().route(
        "/flush_cache",
        axum::routing::post(move || {
            let started_tx = slow_started_tx.clone();
            let mut release_rx = release_slow_rx.clone();
            async move {
                let _ = started_tx.send(true);
                let _ = release_rx.wait_for(|&go| go).await;
                StatusCode::OK
            }
        }),
    );
    tokio::spawn(async move {
        axum::serve(slow_listener, slow_app).await.unwrap();
    });

    let fast_worker = make_worker(&fast_url, 1, 1);
    let fast_weak = Arc::downgrade(&fast_worker);
    registry.register(fast_worker).unwrap();
    registry.register(make_worker(&slow_url, 1, 1)).unwrap();

    let registry_for_flush = Arc::clone(&registry);
    let flush_task =
        tokio::spawn(
            async move { WorkerManager::flush_cache_all_with_keys(&registry_for_flush).await },
        );

    fast_done_rx.wait_for(|&done| done).await.unwrap();
    slow_started_rx.wait_for(|&started| started).await.unwrap();

    let _ = tokio::time::timeout(Duration::from_secs(2), async {
        while fast_weak.strong_count() > 0 {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    })
    .await;
    let strong_count_while_slow_in_flight = fast_weak.strong_count();

    let _ = release_slow_tx.send(true);
    let (result, mut raw_keys) = flush_task.await.unwrap();

    assert_eq!(
        strong_count_while_slow_in_flight, 0,
        "completed worker Arc must drop before slow peer finishes"
    );
    raw_keys.sort();
    let mut expected = vec![fast_url, slow_url];
    expected.sort();
    assert_eq!(raw_keys, expected);
    assert!(result.failed.is_empty());
}

#[tokio::test]
async fn test_profile_all_targets_single_worker_via_url_filter() {
    let url_a = spawn_admin_stub(StatusCode::OK).await;
    let url_b = spawn_admin_stub(StatusCode::OK).await;

    let registry = WorkerRegistry::new();
    registry.register(make_worker(&url_a, 1, 1)).unwrap();
    registry.register(make_worker(&url_b, 1, 1)).unwrap();

    let options = ProfileOptions::default();
    let result = WorkerManager::start_profile_all(&registry, &options, Some(url_a.as_str())).await;
    assert_eq!(result.total_workers, 1);
    assert_eq!(result.successful, vec![url_a.clone()]);
    assert!(result.failed.is_empty());
    assert_eq!(
        result.message,
        "Successfully started profiling on all 1 workers"
    );

    let result = WorkerManager::stop_profile_all(&registry, Some(url_a.as_str())).await;
    assert_eq!(result.total_workers, 1);
    assert_eq!(result.successful, vec![url_a]);
    assert_eq!(
        result.message,
        "Successfully stopped profiling on all 1 workers"
    );

    let none = WorkerManager::stop_profile_all(&registry, Some("http://nowhere:1")).await;
    assert_eq!(none.total_workers, 0);
    assert_eq!(none.message, "No worker matching url 'http://nowhere:1'");
    let empty = WorkerRegistry::new();
    let none = WorkerManager::start_profile_all(&empty, &options, None).await;
    assert_eq!(none.message, "No workers available for profiling");
}

fn load_report(ranks: &[(i32, i32, i32, f64)]) -> WorkerLoadResponse {
    let loads: Vec<SchedulerLoadSnapshot> = ranks
        .iter()
        .map(
            |&(dp_rank, num_running_reqs, num_waiting_reqs, token_usage)| SchedulerLoadSnapshot {
                dp_rank,
                num_running_reqs,
                num_waiting_reqs,
                token_usage,
                ..Default::default()
            },
        )
        .collect();
    WorkerLoadResponse {
        timestamp: "2026-09-03T00:00:00Z".to_string(),
        version: "engine-test".to_string(),
        dp_rank_count: loads.len() as i32,
        aggregate: None,
        loads,
        sampled_at: None,
        dp_rank_count_unverified: false,
        source: LoadReportSource::Poll,
    }
}

fn make_model_worker(url: &str, model: &str) -> Arc<dyn Worker> {
    Arc::new(
        BasicWorkerBuilder::new(url)
            .worker_type(WorkerType::Regular)
            .models(vec![ModelCard::new(model)])
            .build(),
    )
}

#[test]
fn fleet_loads_counts_each_report_at_its_stated_width() {
    let registry = WorkerRegistry::new();
    registry.register(make_worker("http://w:1", 1, 1)).unwrap();
    let mut carried = load_report(&[(0, 2, 0, 0.5), (1, 9, 8, 1.0)]);
    carried.loads[1].verdict_excluded = true;
    let mut uncarried = load_report(&[(0, 2, 0, 0.5)]);
    uncarried.dp_rank_count = 2;
    for (case, report) in [("carried", carried), ("uncarried", uncarried)] {
        let snapshot = LoadSnapshot::from_loads_for_test(vec![("http://w:1".to_string(), report)]);
        let body = WorkerManager::fleet_loads(&registry, &snapshot, None, "smg-1.2.3");
        assert_eq!((body.dp_rank_count, body.loads.len()), (2, 1), "{case}");
    }
}

#[test]
fn fleet_loads_saturates_the_total_width() {
    let registry = WorkerRegistry::new();
    let mut reports = Vec::new();
    for (url, width) in [("http://w:1", i32::MAX), ("http://w:2", 1)] {
        registry.register(make_worker(url, 1, 1)).unwrap();
        let mut report = load_report(&[(0, 2, 0, 0.5)]);
        report.dp_rank_count = width;
        reports.push((url.to_string(), report));
    }
    let snapshot = LoadSnapshot::from_loads_for_test(reports);
    let body = WorkerManager::fleet_loads(&registry, &snapshot, None, "smg-1.2.3");
    assert_eq!((body.dp_rank_count, body.loads.len()), (i32::MAX, 2));
}

#[test]
fn fleet_loads_tags_ranks_and_aggregates() {
    let registry = WorkerRegistry::new();
    registry.register(make_worker("http://w:2", 1, 1)).unwrap();
    registry.register(make_worker("http://w:1", 1, 1)).unwrap();

    let mut withdrawn = load_report(&[(0, 2, 0, 0.5), (1, 9, 8, 1.0)]);
    withdrawn.loads[1].verdict_excluded = true;
    let snapshot = LoadSnapshot::from_loads_for_test(vec![
        (
            "http://w:1".to_string(),
            load_report(&[(0, 4, 1, 0.25), (1, 6, 3, 0.75)]),
        ),
        ("http://w:2".to_string(), withdrawn),
    ]);

    let body = WorkerManager::fleet_loads(&registry, &snapshot, None, "smg-1.2.3");

    assert_eq!(body.dp_rank_count, 4);
    assert_eq!(body.loads.len(), 3);
    assert_eq!(body.version, "smg-1.2.3");
    assert!(!body.timestamp.is_empty());

    let tagged: Vec<(&str, &str, i32)> = body
        .loads
        .iter()
        .map(|rank| {
            (
                rank.worker.as_deref().expect("worker url"),
                rank.worker_type.as_deref().expect("worker type"),
                rank.dp_rank,
            )
        })
        .collect();
    assert_eq!(
        tagged,
        vec![
            ("http://w:1", "regular", 0),
            ("http://w:1", "regular", 1),
            ("http://w:2", "regular", 0),
        ]
    );

    let aggregate = body.aggregate.expect("aggregate");
    assert_eq!(aggregate.total_running_reqs, 12);
    assert_eq!(aggregate.total_waiting_reqs, 4);
    assert_eq!(aggregate.total_reqs, 16);
    assert_eq!(aggregate.avg_token_usage, 0.5);
}

#[test]
fn fleet_loads_filters_by_model() {
    let registry = WorkerRegistry::new();
    registry
        .register(make_model_worker("http://a:1", "gpt-4o"))
        .unwrap();
    registry
        .register(make_model_worker("http://b:1", "o3"))
        .unwrap();

    let snapshot = LoadSnapshot::from_loads_for_test(vec![
        ("http://a:1".to_string(), load_report(&[(0, 5, 0, 0.5)])),
        ("http://b:1".to_string(), load_report(&[(0, 9, 0, 0.9)])),
    ]);

    let body = WorkerManager::fleet_loads(&registry, &snapshot, Some("gpt-4o"), "smg-1.2.3");

    assert_eq!(body.dp_rank_count, 1);
    assert_eq!(body.loads[0].worker.as_deref(), Some("http://a:1"));
    assert_eq!(body.aggregate.expect("aggregate").total_running_reqs, 5);
}

#[test]
fn fleet_loads_omits_workers_without_a_report() {
    let registry = WorkerRegistry::new();
    registry.register(make_worker("http://w:1", 1, 1)).unwrap();
    registry.register(make_worker("http://w:2", 1, 1)).unwrap();

    let snapshot = LoadSnapshot::from_loads_for_test(vec![(
        "http://w:2".to_string(),
        load_report(&[(0, 7, 2, 0.4)]),
    )]);

    let body = WorkerManager::fleet_loads(&registry, &snapshot, None, "smg-1.2.3");

    assert_eq!(body.dp_rank_count, 1);
    assert_eq!(body.loads[0].worker.as_deref(), Some("http://w:2"));
}

#[test]
fn fleet_loads_with_no_polled_workers_has_no_aggregate() {
    let registry = WorkerRegistry::new();
    registry.register(make_worker("http://w:1", 1, 1)).unwrap();

    let body = WorkerManager::fleet_loads(&registry, &LoadSnapshot::default(), None, "smg-1.2.3");

    assert_eq!(body.dp_rank_count, 0);
    assert!(body.loads.is_empty());
    assert!(body.aggregate.is_none());
}

#[test]
fn fleet_loads_names_a_worker_by_its_masked_address() {
    let registry = WorkerRegistry::new();
    let with_secrets = "http://user:s3cret@w:1/?token=s3cret";
    let plain = "http://w:2/";
    registry.register(make_worker(with_secrets, 1, 1)).unwrap();
    registry.register(make_worker(plain, 1, 1)).unwrap();
    let snapshot = LoadSnapshot::from_loads_for_test(vec![
        (with_secrets.to_string(), load_report(&[(0, 4, 1, 0.25)])),
        (plain.to_string(), load_report(&[(0, 2, 0, 0.5)])),
    ]);

    let body = WorkerManager::fleet_loads(&registry, &snapshot, None, "smg-1.2.3");

    let answered = serde_json::to_string(&body).expect("the answer as JSON");
    assert!(
        !answered.contains("s3cret"),
        "the answer carries the secret: {answered}"
    );
    let named: Vec<_> = body
        .loads
        .iter()
        .filter_map(|rank| rank.worker.as_deref())
        .collect();
    assert_eq!(named.len(), 2, "{named:?}");
    assert!(named[0].starts_with("http://***@w:1"), "{named:?}");
    assert_eq!(named[1], plain);
}

#[test]
fn fleet_loads_omits_verdict_excluded_ranks_across_json_round_trip() {
    let registry = WorkerRegistry::new();
    registry
        .register(make_worker("http://w:1", 1, 1))
        .expect("registered");
    let mut report = load_report(&[(0, 1, 8, 0.9), (1, 0, 0, 0.1)]);
    report.loads[0].verdict_excluded = true;
    let snapshot = LoadSnapshot::from_loads_for_test(vec![("http://w:1".to_string(), report)]);

    let body = WorkerManager::fleet_loads(&registry, &snapshot, None, "smg-1.2.3");
    assert_eq!(body.dp_rank_count, 2);
    assert_eq!(body.loads.len(), 1);
    assert_eq!(body.loads[0].dp_rank, 1);
    let aggregate = body.aggregate.as_ref().expect("aggregate");
    assert_eq!(aggregate.total_waiting_reqs, 0);

    let json = serde_json::to_string(&body).expect("serialize");
    let decoded: WorkerLoadResponse = serde_json::from_str(&json).expect("deserialize");
    assert_eq!(decoded.dp_rank_count, 2);
    assert_eq!(decoded.loads.len(), 1);
    assert_eq!(decoded.loads[0].dp_rank, 1);
    assert_eq!(decoded.loads[0].num_waiting_reqs, 0);
}

#[test]
fn fleet_loads_rebases_prefill_work_to_now() {
    let registry = WorkerRegistry::new();
    registry.register(make_worker("http://w:1", 1, 1)).unwrap();

    let now = std::time::Instant::now();
    let report_sampled_at = now - Duration::from_secs(6);
    let row0_sampled_at = now - Duration::from_secs(1);
    let mut report = load_report(&[(0, 1, 0, 0.2), (1, 1, 0, 0.3)]);
    report.sampled_at = Some(report_sampled_at);
    report.loads[0].sampled_at = Some(row0_sampled_at);
    report.loads[0].estimated_running_prefill_tokens = Some(1_000.0);
    report.loads[0].estimated_prefill_token_rate = Some(200.0);
    report.loads[1].sampled_at = None;
    report.loads[1].estimated_running_prefill_tokens = Some(400.0);
    report.loads[1].estimated_prefill_token_rate = Some(200.0);

    let snapshot = LoadSnapshot::from_loads_for_test(vec![("http://w:1".to_string(), report)]);
    let body = WorkerManager::fleet_loads(&registry, &snapshot, None, "smg-1.2.3");

    let common_now = body
        .sampled_at
        .expect("fleet response stamped at rebase time");
    let json = serde_json::to_string(&body).expect("serialize");
    let decoded: WorkerLoadResponse = serde_json::from_str(&json).expect("deserialize");
    let rank0 = decoded.loads[0]
        .estimated_running_prefill_tokens
        .expect("rank 0 prefill work");
    let expected_rank0 =
        (1_000.0 - 200.0 * common_now.duration_since(row0_sampled_at).as_secs_f64()).max(0.0);
    assert!(
        rank0 > 0.0 && (rank0 - expected_rank0).abs() < 1e-6,
        "rank 0 prefill work must decay from row.sampled_at to now (got {rank0}, expected {expected_rank0})"
    );
    assert_eq!(
        decoded.loads[1].estimated_running_prefill_tokens,
        Some(0.0),
        "rank 1 prefill work must decay from report.sampled_at to 0"
    );

    assert_eq!(body.loads[0].sampled_at, Some(common_now));
    assert_eq!(body.loads[1].sampled_at, Some(common_now));
}

#[test]
fn fleet_loads_advances_kept_token_ages_when_restamping() {
    let registry = WorkerRegistry::new();
    registry.register(make_worker("http://w:1", 1, 1)).unwrap();

    let now = std::time::Instant::now();
    let report_sampled_at = now - Duration::from_millis(2_500);
    let row0_sampled_at = now - Duration::from_millis(1_250);
    let mut report = load_report(&[(0, 1, 0, 0.2), (1, 1, 0, 0.3)]);
    report.sampled_at = Some(report_sampled_at);
    report.loads[0].sampled_at = Some(row0_sampled_at);
    report.loads[0].kept_used_tokens_age_ms = Some(150);
    report.loads[0].kept_total_tokens_age_ms = Some(u32::MAX - 50);
    report.loads[0].values = vec![
        crate::worker::NamedValue {
            name: Arc::from("kv_hit_rate"),
            unit: Arc::from("ratio"),
            value: 0.75,
            age_ms: Some(30),
        },
        crate::worker::NamedValue {
            name: Arc::from("queue_depth"),
            unit: Arc::from("requests"),
            value: 2.0,
            age_ms: None,
        },
    ];
    report.loads[1].sampled_at = None;
    report.loads[1].kept_used_tokens_age_ms = None;
    report.loads[1].kept_total_tokens_age_ms = Some(25);

    let snapshot = LoadSnapshot::from_loads_for_test(vec![("http://w:1".to_string(), report)]);
    let body = WorkerManager::fleet_loads(&registry, &snapshot, None, "smg-1.2.3");

    let common_now = body
        .sampled_at
        .expect("fleet response stamped at rebase time");
    let ceil_ms = |from| {
        u32::try_from(
            common_now
                .saturating_duration_since(from)
                .as_nanos()
                .div_ceil(1_000_000),
        )
        .unwrap_or(u32::MAX)
    };
    let elapsed0 = ceil_ms(row0_sampled_at);
    let elapsed1 = ceil_ms(report_sampled_at);

    assert_eq!(
        body.loads[0].kept_used_tokens_age_ms,
        Some(150 + elapsed0),
        "rank 0 kept used age must advance from row.sampled_at"
    );
    assert_eq!(
        body.loads[0].kept_total_tokens_age_ms,
        Some(u32::MAX),
        "rank 0 kept total age must saturate at u32::MAX"
    );
    assert_eq!(
        body.loads[0].values[0].age_ms,
        Some(30 + elapsed0),
        "rank 0 named value age_ms must advance from row.sampled_at"
    );
    assert_eq!(
        body.loads[0].values[1].age_ms, None,
        "absent named value age_ms must stay None"
    );
    assert_eq!(
        body.loads[1].kept_used_tokens_age_ms, None,
        "absent kept age must stay None"
    );
    assert_eq!(
        body.loads[1].kept_total_tokens_age_ms,
        Some(25 + elapsed1),
        "rank 1 kept total age must advance from report.sampled_at"
    );
}

#[tokio::test]
async fn fleet_loads_uses_receipt_freshness_for_prefill_projection_and_exported_ages() {
    use crate::{
        common_proto::{EngineLoad, NamedValue as ProtoNamedValue},
        load::monitor::WorkerMonitor,
        test_support::LoadReaders,
    };

    let registry = Arc::new(WorkerRegistry::new());
    let worker: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("grpc://fleet-burst:9000")
            .connection_mode(ConnectionMode::Grpc)
            .build(),
    );
    worker.set_status(WorkerStatus::Ready);
    registry.register(Arc::clone(&worker)).unwrap();
    let monitor = Arc::new(WorkerMonitor::new(
        Arc::clone(&registry),
        Arc::new(LoadReaders::Aware),
        1,
        false,
        false,
    ));

    let now = std::time::Instant::now();
    let burst_start = now
        .checked_sub(Duration::from_secs(7))
        .expect("monotonic clock past 7s");
    let stated = EngineLoad {
        running_requests: 1,
        num_used_tokens: Some(400),
        max_total_num_tokens: Some(1_000),
        age_ms: 0,
        load_only: true,
        ..Default::default()
    };
    monitor.apply_pushed_load_sent_by(
        &worker,
        0,
        &stated,
        now - Duration::from_millis(150),
        burst_start,
    );
    let fresh_burst = EngineLoad {
        running_requests: 1,
        estimated_running_prefill_tokens: Some(1_000.0),
        estimated_prefill_token_rate: Some(200.0),
        age_ms: 0,
        load_only: true,
        values: vec![ProtoNamedValue {
            name: "kv_hit_rate".to_string(),
            unit: "ratio".to_string(),
            value: 0.8,
            age_ms: Some(30),
        }],
        ..Default::default()
    };
    monitor.apply_pushed_load_sent_by(&worker, 0, &fresh_burst, now, burst_start);
    monitor.flush_pushed_for_test();

    let body = WorkerManager::fleet_loads(&registry, &monitor.load_snapshot(), None, "smg-test");
    assert_eq!(body.loads.len(), 1);
    let projected = body.loads[0]
        .estimated_running_prefill_tokens
        .expect("prefill estimate present");
    assert!(
        projected > 800.0,
        "fresh prefill work 7s into a burst must not project to zero: got {projected}"
    );
    let exported_val_age = body.loads[0].values[0].age_ms.expect("value age");
    assert!(
        exported_val_age < 1_000,
        "exported named value age must track receipt freshness, not 7s burst anchor: {exported_val_age}"
    );
    let exported_kept_age = body.loads[0]
        .kept_used_tokens_age_ms
        .expect("kept token age");
    assert!(
        (150..1_000).contains(&exported_kept_age),
        "exported kept token age must reflect real elapsed time since stated: {exported_kept_age}"
    );

    let stale_engine = EngineLoad {
        running_requests: 1,
        estimated_running_prefill_tokens: Some(1_000.0),
        estimated_prefill_token_rate: Some(200.0),
        age_ms: 7_000,
        load_only: true,
        ..Default::default()
    };
    monitor.apply_pushed_load_sent_by(
        &worker,
        0,
        &stale_engine,
        std::time::Instant::now(),
        burst_start,
    );
    monitor.flush_pushed_for_test();
    let stale_body =
        WorkerManager::fleet_loads(&registry, &monitor.load_snapshot(), None, "smg-test");
    assert_eq!(
        stale_body.loads[0].estimated_running_prefill_tokens,
        Some(0.0),
        "genuinely 7s-stale engine report must still project to zero"
    );
}

#[tokio::test(start_paused = true)]
async fn fleet_loads_decays_pushed_prefill_work_under_paused_clock() {
    let registry = WorkerRegistry::new();
    registry.register(make_worker("http://w:1", 1, 1)).unwrap();

    tokio::time::advance(Duration::from_secs(10)).await;
    let pushed_at = tokio::time::Instant::now().into_std();
    let mut report = load_report(&[(0, 1, 0, 0.2)]);
    report.source = LoadReportSource::Events;
    report.sampled_at = Some(pushed_at);
    report.loads[0].sampled_at = Some(pushed_at);
    report.loads[0].estimated_running_prefill_tokens = Some(1_000.0);
    report.loads[0].estimated_prefill_token_rate = Some(200.0);
    report.loads[0].kept_used_tokens_age_ms = Some(150);

    let snapshot = LoadSnapshot::from_loads_for_test(vec![("http://w:1".to_string(), report)]);
    tokio::time::advance(Duration::from_secs(2)).await;
    let expected_now = tokio::time::Instant::now().into_std();
    let body = WorkerManager::fleet_loads(&registry, &snapshot, None, "smg-1.2.3");

    let work = body.loads[0]
        .estimated_running_prefill_tokens
        .expect("rank 0 prefill work");
    assert!(
        (work - 600.0).abs() < 1e-6,
        "pushed prefill work must decay over 2s paused advance (got {work})"
    );
    assert_eq!(body.sampled_at, Some(expected_now));
    assert_eq!(body.loads[0].sampled_at, Some(expected_now));
    assert_eq!(body.loads[0].kept_used_tokens_age_ms, Some(2_150));
}

#[tokio::test]
async fn test_profile_all_over_a_mixed_fleet_counts_the_failed() {
    let url_ok = spawn_admin_stub(StatusCode::OK).await;
    let url_failing = spawn_admin_stub(StatusCode::INTERNAL_SERVER_ERROR).await;

    let registry = WorkerRegistry::new();
    registry.register(make_worker(&url_ok, 1, 1)).unwrap();
    registry.register(make_worker(&url_failing, 1, 1)).unwrap();

    let options = ProfileOptions::default();
    let result = WorkerManager::start_profile_all(&registry, &options, None).await;
    assert_eq!(result.total_workers, 2);
    assert_eq!(result.successful, vec![url_ok.clone()]);
    assert_eq!(result.failed.len(), 1);
    assert_eq!(result.failed[0].0, url_failing);
    assert_eq!(result.message, "Profile start: 1 succeeded, 1 failed");

    let result = WorkerManager::stop_profile_all(&registry, None).await;
    assert_eq!(result.total_workers, 2);
    assert_eq!(result.successful, vec![url_ok]);
    assert_eq!(result.failed.len(), 1);
    assert_eq!(result.failed[0].0, url_failing);
    assert_eq!(result.message, "Profile stop: 1 succeeded, 1 failed");
}

#[tokio::test]
async fn test_profile_all_redacts_credentialed_urls() {
    let ok_base = spawn_admin_stub(StatusCode::OK).await;
    let fail_base = spawn_admin_stub(StatusCode::INTERNAL_SERVER_ERROR).await;
    let ok_addr = ok_base.strip_prefix("http://").unwrap();
    let fail_addr = fail_base.strip_prefix("http://").unwrap();
    let ok_url = format!("http://user:oksecret@{ok_addr}?token=qok");
    let fail_url = format!("http://admin:failsecret@{fail_addr}?token=qfail@1234#local");
    let dp_ok_base = format!("http://dpuser:dpsecret@{ok_addr}?token=qdp");
    let grpc_digit_url = "grpc://pebble@2130706433";
    let grpc_ranked_base = "grpc://dpfailuser:dpfailsecret@ranked-fail:8000";

    let registry = WorkerRegistry::new();
    registry.register(make_worker(&ok_url, 1, 1)).unwrap();
    registry.register(make_worker(&fail_url, 1, 1)).unwrap();
    registry
        .register(Arc::new(
            BasicWorkerBuilder::new(&dp_ok_base)
                .connection_mode(ConnectionMode::Http)
                .dp_config(0, 2)
                .build(),
        ))
        .unwrap();
    registry
        .register(Arc::new(
            <builder::BasicWorkerBuilder>::new(grpc_digit_url)
                .connection_mode(ConnectionMode::Grpc)
                .build(),
        ))
        .unwrap();
    registry
        .register(Arc::new(
            <builder::BasicWorkerBuilder>::new(grpc_ranked_base)
                .connection_mode(ConnectionMode::Grpc)
                .dp_config(1, 2)
                .build(),
        ))
        .unwrap();

    let options = ProfileOptions::default();
    let expected_ok = {
        let mut v = vec![
            format!("http://***@{ok_addr}"),
            format!("http://***@{ok_addr}@0"),
        ];
        v.sort();
        v
    };
    let expected_failed = {
        let mut v = vec![
            format!("http://***@{fail_addr}"),
            "grpc://***@2130706433".to_string(),
            "grpc://***@ranked-fail:8000@1".to_string(),
        ];
        v.sort();
        v
    };
    let secrets = [
        "oksecret",
        "qok",
        "failsecret",
        "qfail",
        "@1234",
        "local",
        "dpuser",
        "dpsecret",
        "qdp",
        "dpfailuser",
        "dpfailsecret",
        "pebble",
    ];

    for (label, result) in [
        (
            "start_profile",
            WorkerManager::start_profile_all(&registry, &options, None).await,
        ),
        (
            "stop_profile",
            WorkerManager::stop_profile_all(&registry, None).await,
        ),
    ] {
        assert_eq!(result.total_workers, 5, "{label}");
        let mut successful = result.successful.clone();
        successful.sort();
        assert_eq!(successful, expected_ok, "{label}");

        let mut failed_workers: Vec<String> =
            result.failed.iter().map(|(w, _)| w.clone()).collect();
        failed_workers.sort();
        assert_eq!(failed_workers, expected_failed, "{label}");
        let ranked_err = result
            .failed
            .iter()
            .find_map(|(w, e)| (w == "grpc://***@ranked-fail:8000@1").then_some(e.as_str()))
            .expect("ranked gRPC failure");
        assert!(
            ranked_err.contains("grpc://***@ranked-fail:8000@1"),
            "{label}: ranked failure must preserve host and rank: {ranked_err}"
        );
        for (worker, err) in &result.failed {
            for secret in secrets {
                assert!(
                    !worker.contains(secret) && !err.contains(secret),
                    "{label}: leaked `{secret}` in ({worker}, {err})"
                );
            }
        }

        #[cfg(feature = "axum")]
        {
            use axum::response::IntoResponse;

            let response = result.into_response();
            assert_eq!(response.status(), StatusCode::PARTIAL_CONTENT, "{label}");
            let bytes = axum::body::to_bytes(response.into_body(), 1 << 20)
                .await
                .unwrap();
            let raw_text = String::from_utf8(bytes.to_vec()).unwrap();
            for secret in secrets {
                assert!(
                    !raw_text.contains(secret),
                    "{label}: 206 body leaked `{secret}`: {raw_text}"
                );
            }
            let body: serde_json::Value = serde_json::from_str(&raw_text).unwrap();
            let mut body_ok: Vec<String> =
                serde_json::from_value(body["successful"].clone()).unwrap();
            body_ok.sort();
            assert_eq!(body_ok, expected_ok, "{label}");
            let mut body_failed: Vec<String> = body["failed"]
                .as_array()
                .unwrap()
                .iter()
                .map(|item| item["worker"].as_str().unwrap().to_string())
                .collect();
            body_failed.sort();
            assert_eq!(body_failed, expected_failed, "{label}");
        }
    }

    for (label, result) in [
        (
            "start_profile filtered",
            WorkerManager::start_profile_all(&registry, &options, Some(fail_url.as_str())).await,
        ),
        (
            "stop_profile filtered",
            WorkerManager::stop_profile_all(&registry, Some(fail_url.as_str())).await,
        ),
    ] {
        assert_eq!(result.total_workers, 1, "{label}");
        assert!(result.successful.is_empty(), "{label}");
        assert_eq!(result.failed.len(), 1, "{label}");
        assert_eq!(
            result.failed[0].0,
            format!("http://***@{fail_addr}"),
            "{label}"
        );
        for secret in ["failsecret", "qfail", "@1234", "local", "admin"] {
            assert!(
                !result.failed[0].0.contains(secret) && !result.failed[0].1.contains(secret),
                "{label}: leaked `{secret}` in {:?}",
                result.failed[0]
            );
        }
    }
}

#[tokio::test]
#[expect(
    clippy::disallowed_methods,
    reason = "test stub servers live for the duration of the test process"
)]
async fn test_profile_all_redacts_digit_host_worker_removed_during_fan_out() {
    let digit_host_url = "http://pebble@2130706433";
    let options = ProfileOptions::default();

    for is_start in [true, false] {
        let registry = Arc::new(WorkerRegistry::new());
        let (removed_tx, removed_rx) = watch::channel::<Option<bool>>(None);

        let digit_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let digit_addr = digit_listener.local_addr().unwrap();
        let rx_start = removed_rx.clone();
        let rx_stop = removed_rx.clone();
        let digit_app = axum::Router::new()
            .route(
                "/start_profile",
                axum::routing::post(move || {
                    let mut rx = rx_start.clone();
                    async move {
                        let _ = rx.wait_for(Option::is_some).await;
                        StatusCode::OK
                    }
                }),
            )
            .route(
                "/stop_profile",
                axum::routing::post(move || {
                    let mut rx = rx_stop.clone();
                    async move {
                        let _ = rx.wait_for(Option::is_some).await;
                        StatusCode::OK
                    }
                }),
            );
        tokio::spawn(async move {
            axum::serve(digit_listener, digit_app).await.unwrap();
        });
        let digit_stub = format!("http://{digit_addr}");
        registry
            .register(Arc::new(
                BasicWorkerBuilder::new(digit_host_url)
                    .connection_mode(ConnectionMode::Http)
                    .http_request_base_url(&digit_stub)
                    .build(),
            ))
            .unwrap();

        let hook_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let hook_addr = hook_listener.local_addr().unwrap();
        let reg_start = Arc::clone(&registry);
        let reg_stop = Arc::clone(&registry);
        let tx_start = removed_tx.clone();
        let tx_stop = removed_tx;
        let hook_app = axum::Router::new()
            .route(
                "/start_profile",
                axum::routing::post(move || {
                    let reg = Arc::clone(&reg_start);
                    let tx = tx_start.clone();
                    async move {
                        let _ = tx.send(Some(reg.remove_by_url(digit_host_url).is_some()));
                        StatusCode::INTERNAL_SERVER_ERROR
                    }
                }),
            )
            .route(
                "/stop_profile",
                axum::routing::post(move || {
                    let reg = Arc::clone(&reg_stop);
                    let tx = tx_stop.clone();
                    async move {
                        let _ = tx.send(Some(reg.remove_by_url(digit_host_url).is_some()));
                        StatusCode::INTERNAL_SERVER_ERROR
                    }
                }),
            );
        tokio::spawn(async move {
            axum::serve(hook_listener, hook_app).await.unwrap();
        });
        let hook_url = format!("http://{hook_addr}");
        registry.register(make_worker(&hook_url, 1, 1)).unwrap();

        let result = tokio::time::timeout(Duration::from_secs(10), async {
            if is_start {
                WorkerManager::start_profile_all(&registry, &options, None).await
            } else {
                WorkerManager::stop_profile_all(&registry, None).await
            }
        })
        .await
        .expect("profile fan-out must not stall");
        assert_eq!(
            *removed_rx.borrow(),
            Some(true),
            "hook must remove digit-host worker during fan-out"
        );
        assert!(registry.get_by_url(digit_host_url).is_none());
        assert_eq!(result.successful, vec!["http://***@2130706433"]);
        assert_eq!(result.failed.len(), 1);
        assert_eq!(result.failed[0].0, hook_url);
    }
}

#[tokio::test]
async fn test_profile_all_url_filter_without_match() {
    let registry = WorkerRegistry::new();
    registry.register(make_worker("http://w:1", 1, 1)).unwrap();

    let options = ProfileOptions::default();
    let result =
        WorkerManager::start_profile_all(&registry, &options, Some("http://absent:1")).await;
    assert_eq!(result.total_workers, 0);
    assert!(result.successful.is_empty());
    assert!(result.failed.is_empty());
    assert!(result.message.contains("No worker matching"));
}

#[tokio::test]
async fn unmatched_profile_urls_mask_userinfo_without_breaking_dp_ranks() {
    let registry = WorkerRegistry::new();
    registry.register(make_worker("http://w:1", 1, 1)).unwrap();
    registry
        .register(Arc::new(
            BasicWorkerBuilder::new("http://worker:8000")
                .connection_mode(ConnectionMode::Http)
                .dp_config(1, 2)
                .build(),
        ))
        .unwrap();
    registry
        .register(Arc::new(
            BasicWorkerBuilder::new("http://dpuser:dpsecret@cred-dp:8000")
                .connection_mode(ConnectionMode::Http)
                .dp_config(1, 2)
                .build(),
        ))
        .unwrap();
    registry
        .register(Arc::new(
            BasicWorkerBuilder::new("http://q-dp:8000?token=qdpsecret")
                .connection_mode(ConnectionMode::Http)
                .dp_config(1, 2)
                .build(),
        ))
        .unwrap();
    registry
        .register(Arc::new(
            <builder::BasicWorkerBuilder>::new("grpc://registeredtok@2130706433")
                .connection_mode(ConnectionMode::Grpc)
                .build(),
        ))
        .unwrap();

    let options = ProfileOptions::default();
    let cases: &[(&str, &str, &[&str])] = &[
        ("http://absent:1", "http://absent:1", &[]),
        (
            "http://secret:pass@host:8000",
            "http://***@host:8000",
            &["secret", "pass"],
        ),
        (
            "http://secret:pass@host:8000/v1?token=qtok#frag",
            "http://***@host:8000/v1",
            &["secret", "pass", "qtok", "frag"],
        ),
        ("http://secret@2130706433", "http://***", &["secret"]),
        ("grpc://user@2130706433", "grpc://***", &["user"]),
        (
            "http://secret:1234@2130706433",
            "http://***",
            &["secret", "1234"],
        ),
        ("http://secret:8000@0", "http://***", &["secret", "8000"]),
        (
            "http://user:p@ssword@2130706433",
            "http://***",
            &["user", "p@ssword", "ssword"],
        ),
        ("secret@2130706433", "***", &["secret"]),
        (
            "http://user:pass@2130706433",
            "http://***@2130706433",
            &["user", "pass"],
        ),
        (
            "http://worker:8000?token=qtok@1234",
            "http://worker:8000",
            &["qtok", "1234"],
        ),
        (
            "http://worker:8000#frag@5678",
            "http://worker:8000",
            &["frag", "5678"],
        ),
        ("http://worker:8000@0", "http://worker:8000@0", &[]),
        ("http://worker:8000@00", "http://worker:8000@00", &[]),
        ("http://other-dp:8000@0", "http://***", &["other-dp"]),
        (
            "http://dpuser:dpsecret@cred-dp:8000@0",
            "http://***",
            &["dpuser", "dpsecret", "cred-dp"],
        ),
        (
            "http://dpuser:wrong@cred-dp:8000@0",
            "http://***",
            &["dpuser", "wrong", "cred-dp"],
        ),
        (
            "http://q-dp:8000?token=qdpsecret@0",
            "http://q-dp:8000",
            &["qdpsecret", "@0"],
        ),
        (
            "http://q-dp:8000?token=wrong@0",
            "http://q-dp:8000",
            &["wrong", "@0"],
        ),
        ("ipc:///tmp/w.sock@0", "ipc:///tmp/w.sock@0", &[]),
        ("http://proxy:8000/v1@0", "http://proxy:8000/v1@0", &[]),
        (
            "http://secret:pass@proxy:8000/v1@0",
            "http://***@proxy:8000/v1@0",
            &["secret", "pass"],
        ),
        (
            "ws://secret:pass@host:8000",
            "<unparsable address>",
            &["secret", "pass"],
        ),
    ];

    for &(input, expected_shown, forbidden) in cases {
        let expected_message = format!("No worker matching url '{expected_shown}'");
        for (label, result) in [
            (
                "start_profile",
                WorkerManager::start_profile_all(&registry, &options, Some(input)).await,
            ),
            (
                "stop_profile",
                WorkerManager::stop_profile_all(&registry, Some(input)).await,
            ),
        ] {
            assert_eq!(result.total_workers, 0, "{label} for {input}");
            assert!(result.successful.is_empty(), "{label} for {input}");
            assert!(result.failed.is_empty(), "{label} for {input}");
            for &secret in forbidden {
                assert!(
                    !result.message.contains(secret),
                    "{label} for {input}: 404 message leaked `{secret}`: {}",
                    result.message
                );
            }
            assert_eq!(result.message, expected_message, "{label} for {input}");

            #[cfg(feature = "axum")]
            {
                use axum::response::IntoResponse;

                let response = result.into_response();
                assert_eq!(
                    response.status(),
                    StatusCode::NOT_FOUND,
                    "{label} for {input}"
                );
                let bytes = axum::body::to_bytes(response.into_body(), 1 << 20)
                    .await
                    .unwrap();
                let raw_text = String::from_utf8(bytes.to_vec()).unwrap();
                for &secret in forbidden {
                    assert!(
                        !raw_text.contains(secret),
                        "{label} for {input}: 404 body leaked `{secret}`: {raw_text}"
                    );
                }
                let body: serde_json::Value = serde_json::from_str(&raw_text).unwrap();
                assert_eq!(body["message"], expected_message, "{label} for {input}");
            }
        }
    }

    for (label, result) in [
        (
            "start_profile matched digit-host",
            WorkerManager::start_profile_all(
                &registry,
                &options,
                Some("grpc://registeredtok@2130706433"),
            )
            .await,
        ),
        (
            "stop_profile matched digit-host",
            WorkerManager::stop_profile_all(&registry, Some("grpc://registeredtok@2130706433"))
                .await,
        ),
    ] {
        assert_eq!(result.total_workers, 1, "{label}");
        assert!(result.successful.is_empty(), "{label}");
        assert_eq!(result.failed.len(), 1, "{label}");
        assert_eq!(result.failed[0].0, "grpc://***@2130706433", "{label}");
        assert!(!result.failed[0].1.contains("registeredtok"), "{label}");
    }
}

#[tokio::test]
async fn filtered_profile_does_not_scan_unrelated_workers() {
    let url_a = spawn_admin_stub(StatusCode::OK).await;
    let url_reads = Arc::new(AtomicUsize::new(0));
    let metadata_reads = Arc::new(AtomicUsize::new(0));
    let bystander = counting_url_and_metadata_reads(
        Arc::new(
            BasicWorkerBuilder::new("http://bystander:8000")
                .connection_mode(ConnectionMode::Http)
                .dp_config(1, 2)
                .build(),
        ),
        Arc::clone(&url_reads),
        Arc::clone(&metadata_reads),
    );

    let registry = WorkerRegistry::new();
    registry.register(make_worker(&url_a, 1, 1)).unwrap();
    let rank1_id = registry.register(bystander).unwrap();

    url_reads.store(0, Ordering::SeqCst);
    metadata_reads.store(0, Ordering::SeqCst);

    let options = ProfileOptions::default();
    let started = WorkerManager::start_profile_all(&registry, &options, Some(url_a.as_str())).await;
    assert_eq!(started.total_workers, 1);
    assert_eq!(started.successful, vec![url_a.clone()]);
    assert_eq!(
        (
            url_reads.load(Ordering::SeqCst),
            metadata_reads.load(Ordering::SeqCst),
        ),
        (0, 0),
        "filtered start_profile hit scanned an unrelated worker"
    );

    let stopped = WorkerManager::stop_profile_all(&registry, Some(url_a.as_str())).await;
    assert_eq!(stopped.total_workers, 1);
    assert_eq!(stopped.successful, vec![url_a]);
    assert_eq!(
        (
            url_reads.load(Ordering::SeqCst),
            metadata_reads.load(Ordering::SeqCst),
        ),
        (0, 0),
        "filtered stop_profile hit scanned an unrelated worker"
    );

    for (input, expected) in [
        (
            "http://bystander:8000@0",
            "No worker matching url 'http://bystander:8000@0'",
        ),
        ("http://other:8000@0", "No worker matching url 'http://***'"),
    ] {
        for (label, miss) in [
            (
                "start_profile",
                WorkerManager::start_profile_all(&registry, &options, Some(input)).await,
            ),
            (
                "stop_profile",
                WorkerManager::stop_profile_all(&registry, Some(input)).await,
            ),
        ] {
            assert_eq!(miss.total_workers, 0, "{label} for {input}");
            assert_eq!(miss.message, expected, "{label} for {input}");
            assert_eq!(
                (
                    url_reads.load(Ordering::SeqCst),
                    metadata_reads.load(Ordering::SeqCst),
                ),
                (0, 0),
                "filtered {label} miss for {input} scanned an unrelated worker"
            );
        }
    }

    let rank2_id = registry
        .register(Arc::new(
            BasicWorkerBuilder::new("http://bystander:8000")
                .connection_mode(ConnectionMode::Http)
                .dp_config(2, 3)
                .build(),
        ))
        .unwrap();
    assert!(registry.remove(&rank1_id).is_some());
    let still_ranked =
        WorkerManager::stop_profile_all(&registry, Some("http://bystander:8000@0")).await;
    assert_eq!(
        still_ranked.message,
        "No worker matching url 'http://bystander:8000@0'"
    );

    assert!(registry.replace(
        &rank2_id,
        Arc::new(
            BasicWorkerBuilder::new("http://bystander:8000@2")
                .connection_mode(ConnectionMode::Http)
                .build(),
        ),
    ));
    let unranked_after_replace =
        WorkerManager::stop_profile_all(&registry, Some("http://bystander:8000@0")).await;
    assert_eq!(
        unranked_after_replace.message,
        "No worker matching url 'http://***'"
    );

    assert!(registry.replace(
        &rank2_id,
        Arc::new(
            BasicWorkerBuilder::new("http://bystander:8000")
                .connection_mode(ConnectionMode::Http)
                .dp_config(2, 3)
                .build(),
        ),
    ));
    let ranked_again =
        WorkerManager::stop_profile_all(&registry, Some("http://bystander:8000@0")).await;
    assert_eq!(
        ranked_again.message,
        "No worker matching url 'http://bystander:8000@0'"
    );

    assert!(registry.remove(&rank2_id).is_some());
    let after_last_removed =
        WorkerManager::stop_profile_all(&registry, Some("http://bystander:8000@0")).await;
    assert_eq!(
        after_last_removed.message,
        "No worker matching url 'http://***'"
    );
}

#[tokio::test]
async fn profile_url_filter_trims_whitespace_and_keeps_exact_match() {
    let url_a = spawn_admin_stub(StatusCode::OK).await;
    let registry = WorkerRegistry::new();
    registry.register(make_worker(&url_a, 1, 1)).unwrap();
    registry
        .register(Arc::new(
            BasicWorkerBuilder::new("grpc://registeredtok@2130706433")
                .connection_mode(ConnectionMode::Grpc)
                .build(),
        ))
        .unwrap();

    let options = ProfileOptions::default();
    let padded = format!("  {url_a}\t ");
    for (label, result) in [
        (
            "start_profile trimmed",
            WorkerManager::start_profile_all(&registry, &options, Some(&padded)).await,
        ),
        (
            "stop_profile trimmed",
            WorkerManager::stop_profile_all(&registry, Some(&padded)).await,
        ),
    ] {
        assert_eq!(result.total_workers, 1, "{label}: {}", result.message);
        assert_eq!(result.successful, vec![url_a.clone()], "{label}");
        assert!(result.failed.is_empty(), "{label}");
    }

    let schemeless = url_a.strip_prefix("http://").unwrap();
    for (input, expected) in [
        (
            "  http://absent:1  ",
            "No worker matching url 'http://absent:1'",
        ),
        (
            "  http://secret@2130706433  ",
            "No worker matching url 'http://***'",
        ),
        ("   ", "No worker matching url '<unparsable address>'"),
        (
            schemeless,
            &format!("No worker matching url '{schemeless}'"),
        ),
        ("registeredtok@2130706433", "No worker matching url '***'"),
    ] {
        for (label, result) in [
            (
                "start_profile miss",
                WorkerManager::start_profile_all(&registry, &options, Some(input)).await,
            ),
            (
                "stop_profile miss",
                WorkerManager::stop_profile_all(&registry, Some(input)).await,
            ),
        ] {
            assert_eq!(result.total_workers, 0, "{label} for {input}");
            assert_eq!(result.message, expected, "{label} for {input}");
        }
    }
}

#[tokio::test]
async fn profile_url_filter_targets_trailing_whitespace_ipc_url() {
    let registry = WorkerRegistry::new();
    let engine_trailing = ProfiledEngine::default();
    let engine_plain = ProfiledEngine::default();
    let trailing_url = "ipc:///tmp/engine ";
    let plain_url = "ipc:///tmp/engine";

    let trailing_id = registry
        .register(Arc::new(
            BasicWorkerBuilder::new(trailing_url)
                .connection_mode(ConnectionMode::Zmq)
                .engine_connection(engine_trailing.clone())
                .build(),
        ))
        .unwrap();
    let plain_id = registry
        .register(Arc::new(
            BasicWorkerBuilder::new(plain_url)
                .connection_mode(ConnectionMode::Zmq)
                .engine_connection(engine_plain.clone())
                .build(),
        ))
        .unwrap();

    let options = ProfileOptions::default();
    for (label, result) in [
        (
            "start_profile exact trailing-whitespace ipc",
            WorkerManager::start_profile_all(&registry, &options, Some(trailing_url)).await,
        ),
        (
            "stop_profile exact trailing-whitespace ipc",
            WorkerManager::stop_profile_all(&registry, Some(trailing_url)).await,
        ),
    ] {
        assert_eq!(result.total_workers, 1, "{label}: {}", result.message);
        assert_eq!(result.successful, vec![trailing_url], "{label}");
        assert!(result.failed.is_empty(), "{label}");
    }
    assert_eq!((engine_trailing.starts(), engine_trailing.stops()), (1, 1));
    assert_eq!((engine_plain.starts(), engine_plain.stops()), (0, 0));

    assert!(registry.remove(&trailing_id).is_some());
    let fallback_start =
        WorkerManager::start_profile_all(&registry, &options, Some(trailing_url)).await;
    assert_eq!(fallback_start.total_workers, 1);
    assert_eq!(fallback_start.successful, vec![plain_url]);
    assert_eq!(engine_plain.starts(), 1);

    assert!(registry.remove(&plain_id).is_some());
    let miss = WorkerManager::stop_profile_all(&registry, Some(trailing_url)).await;
    assert_eq!(miss.total_workers, 0);
    assert_eq!(miss.message, "No worker matching url 'ipc:///tmp/engine'");
}

#[tokio::test]
async fn removing_last_dp_rank_retires_base_before_after_worker_leave() {
    let registry = Arc::new(WorkerRegistry::new());
    let base = "http://departing:8000";
    let rank0_id = registry
        .register(Arc::new(
            BasicWorkerBuilder::new(base)
                .connection_mode(ConnectionMode::Http)
                .dp_config(0, 2)
                .build(),
        ))
        .unwrap();

    let (reached_rx, resume_tx) = registry.arm_after_worker_leave_pause();
    let registry_for_remove = Arc::clone(&registry);
    let remove_task = tokio::task::spawn_blocking(move || registry_for_remove.remove(&rank0_id));

    tokio::task::spawn_blocking(move || {
        reached_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("remove_inner pauses at after_worker_leave");
    })
    .await
    .unwrap();

    let options = ProfileOptions::default();
    let has_base = registry.has_ranked_dp_base(base);
    let start_miss =
        WorkerManager::start_profile_all(&registry, &options, Some("http://departing:8000@0"))
            .await;
    let stop_miss =
        WorkerManager::stop_profile_all(&registry, Some("http://departing:8000@0")).await;

    resume_tx.send(()).expect("resume removal");
    assert!(remove_task.await.unwrap().is_some());

    assert!(
        !has_base,
        "last DP base stayed indexed at after_worker_leave"
    );
    assert_eq!(start_miss.total_workers, 0);
    assert_eq!(start_miss.message, "No worker matching url 'http://***'");
    assert_eq!(stop_miss.total_workers, 0);
    assert_eq!(stop_miss.message, "No worker matching url 'http://***'");
}

#[derive(Clone, Debug, Default)]
struct ProfiledEngine {
    starts: Arc<AtomicUsize>,
    stops: Arc<AtomicUsize>,
    last_options: Arc<parking_lot::Mutex<Option<ProfileOptions>>>,
    status: Option<tonic::Status>,
    fail_first_start: bool,
    fail_first_stop_answer: bool,
    reject_duplicate: bool,
    gate: Option<Arc<FlushGate>>,
    transport_in_flight: Option<Arc<AtomicUsize>>,
}

impl ProfiledEngine {
    fn failing(status: tonic::Status) -> Self {
        Self {
            status: Some(status),
            ..Default::default()
        }
    }

    fn starts(&self) -> usize {
        self.starts.load(Ordering::SeqCst)
    }

    fn stops(&self) -> usize {
        self.stops.load(Ordering::SeqCst)
    }

    async fn pass_gate(&self) {
        if let Some(gate) = &self.gate {
            gate.pass_counting(self.transport_in_flight.as_deref())
                .await;
        }
    }
}

#[async_trait]
impl EngineConnection for ProfiledEngine {
    fn carries_admin_calls(&self) -> bool {
        true
    }

    fn is_alive(&self) -> bool {
        true
    }

    async fn health_answer(&self) -> Result<HealthAnswer, tonic::Status> {
        unasked()
    }

    async fn get_loads(&self) -> Result<WorkerLoadResponse, tonic::Status> {
        unasked()
    }

    async fn flush_cache(&self, _timeout_s: f32) -> Result<AdminAnswer, tonic::Status> {
        unasked()
    }

    async fn start_profile(&self, options: &ProfileOptions) -> Result<AdminAnswer, tonic::Status> {
        self.pass_gate().await;
        *self.last_options.lock() = Some(options.clone());
        let n = self.starts.fetch_add(1, Ordering::SeqCst);
        if let Some(status) = &self.status {
            return Err(status.clone());
        }
        if self.fail_first_start && n == 0 {
            return Err(tonic::Status::deadline_exceeded("profile start timed out"));
        }
        if self.reject_duplicate && n > 0 {
            return Ok(AdminAnswer {
                success: false,
                message: "profiling already in progress".to_string(),
            });
        }
        Ok(AdminAnswer {
            success: true,
            message: String::new(),
        })
    }

    async fn stop_profile(&self) -> Result<AdminAnswer, tonic::Status> {
        self.pass_gate().await;
        let n = self.stops.fetch_add(1, Ordering::SeqCst);
        if let Some(status) = &self.status {
            return Err(status.clone());
        }
        if self.fail_first_stop_answer && n == 0 {
            return Ok(AdminAnswer {
                success: false,
                message: "profiler is not running".to_string(),
            });
        }
        if self.reject_duplicate && n > 0 {
            return Ok(AdminAnswer {
                success: false,
                message: "no profiling run in progress".to_string(),
            });
        }
        Ok(AdminAnswer {
            success: true,
            message: String::new(),
        })
    }

    async fn model_labels(&self) -> Result<HashMap<String, String>, tonic::Status> {
        unasked()
    }

    async fn server_labels(&self) -> Result<HashMap<String, String>, tonic::Status> {
        unasked()
    }

    async fn subscribe_kv_events(
        &self,
        _start_seq: u64,
    ) -> Result<tonic::Streaming<crate::common_proto::KvEventBatch>, tonic::Status> {
        unasked()
    }

    async fn subscribe_load_records(&self) -> Result<LoadRecordStream, tonic::Status> {
        unasked()
    }
}

#[tokio::test]
#[expect(
    clippy::disallowed_methods,
    reason = "test stub server lives for the duration of the test process"
)]
async fn a_fleet_profile_asks_a_shared_zmq_connection_once_and_names_each_rank_worker() {
    let http_starts = Arc::new(AtomicUsize::new(0));
    let http_stops = Arc::new(AtomicUsize::new(0));
    let (hs, ht) = (Arc::clone(&http_starts), Arc::clone(&http_stops));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let http_addr = listener.local_addr().unwrap();
    let app = axum::Router::new()
        .route(
            "/start_profile",
            axum::routing::post(move || {
                let c = Arc::clone(&hs);
                async move {
                    c.fetch_add(1, Ordering::SeqCst);
                    StatusCode::OK
                }
            }),
        )
        .route(
            "/stop_profile",
            axum::routing::post(move || {
                let c = Arc::clone(&ht);
                async move {
                    c.fetch_add(1, Ordering::SeqCst);
                    StatusCode::OK
                }
            }),
        );
    tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });
    let http_url = format!("http://{http_addr}");

    let shared = [ProfiledEngine::default(), ProfiledEngine::default()];
    let grpc_own = [ProfiledEngine::default(), ProfiledEngine::default()];
    let cred_base = "tcp://user:profsecret@10.0.0.1:5555?token=qprof";
    let registry = WorkerRegistry::new();
    for (engine, base) in shared.iter().zip(["ipc:///tmp/prof-a", cred_base]) {
        for worker in zmq_rank_workers(base, engine) {
            registry.register(worker).unwrap();
        }
    }
    for (idx, engine) in grpc_own.iter().enumerate() {
        let worker = BasicWorkerBuilder::new(format!("grpc://engine-{idx}:9000"))
            .connection_mode(ConnectionMode::Grpc)
            .engine_connection(engine.clone())
            .build();
        registry.register(Arc::new(worker)).unwrap();
    }
    registry.register(make_worker(&http_url, 1, 1)).unwrap();

    let options = ProfileOptions {
        output_dir: Some("/tmp/trace".to_string()),
        num_steps: Some(4),
        profile_by_stage: true,
        ..Default::default()
    };
    let mut expected = vec![
        "ipc:///tmp/prof-a@0".to_string(),
        "ipc:///tmp/prof-a@1".to_string(),
        "tcp://***@10.0.0.1:5555@0".to_string(),
        "tcp://***@10.0.0.1:5555@1".to_string(),
        "grpc://engine-0:9000".to_string(),
        "grpc://engine-1:9000".to_string(),
        http_url,
    ];
    expected.sort();

    let started = WorkerManager::start_profile_all(&registry, &options, None).await;
    assert_eq!(
        (
            [shared[0].starts(), shared[1].starts()],
            [grpc_own[0].starts(), grpc_own[1].starts()],
            http_starts.load(Ordering::SeqCst),
        ),
        ([1, 1], [1, 1], 1),
        "each shared ZMQ connection must receive one start_profile call"
    );
    for engine in &shared {
        let seen = engine
            .last_options
            .lock()
            .clone()
            .expect("options recorded");
        assert_eq!(seen.output_dir.as_deref(), Some("/tmp/trace"));
        assert_eq!(seen.num_steps, Some(4));
        assert!(seen.profile_by_stage);
    }
    let mut ok = started.successful;
    ok.sort();
    assert_eq!(ok, expected);
    assert!(started.failed.is_empty(), "{:?}", started.failed);
    assert_eq!(started.total_workers, 7);

    let stopped = WorkerManager::stop_profile_all(&registry, None).await;
    assert_eq!(
        (
            [shared[0].stops(), shared[1].stops()],
            [grpc_own[0].stops(), grpc_own[1].stops()],
            http_stops.load(Ordering::SeqCst),
        ),
        ([1, 1], [1, 1], 1),
        "each shared ZMQ connection must receive one stop_profile call"
    );
    let mut ok = stopped.successful;
    ok.sort();
    assert_eq!(ok, expected);
    assert!(stopped.failed.is_empty(), "{:?}", stopped.failed);
    assert_eq!(stopped.total_workers, 7);
}

#[tokio::test]
async fn a_failed_profile_of_a_shared_zmq_connection_fails_each_rank_worker_once_with_redacted_urls(
) {
    let shared_fail = ProfiledEngine {
        fail_first_start: true,
        fail_first_stop_answer: true,
        ..Default::default()
    };
    let shared_ok = ProfiledEngine::default();
    let digit_fail = ProfiledEngine {
        fail_first_start: true,
        fail_first_stop_answer: true,
        ..Default::default()
    };
    let registry = WorkerRegistry::new();
    for worker in zmq_rank_workers(
        "tcp://user:failsecret@10.0.0.2:5555?token=qfail",
        &shared_fail,
    ) {
        registry.register(worker).unwrap();
    }
    for worker in zmq_rank_workers("tcp://okuser:oksecret@10.0.0.6:5555?token=qok", &shared_ok) {
        registry.register(worker).unwrap();
    }
    registry
        .register(Arc::new(
            BasicWorkerBuilder::new("tcp://pebble@2130706433")
                .connection_mode(ConnectionMode::Zmq)
                .engine_connection(digit_fail.clone())
                .build(),
        ))
        .unwrap();
    registry
        .register(Arc::new(
            BasicWorkerBuilder::new("tcp://badpass@2130706432")
                .connection_mode(ConnectionMode::Zmq)
                .engine_connection(NoEngine)
                .build(),
        ))
        .unwrap();
    registry
        .register(Arc::new(
            <builder::BasicWorkerBuilder>::new("tcp://noconn:secret2@10.0.0.4:5555?k=v2")
                .connection_mode(ConnectionMode::Zmq)
                .build(),
        ))
        .unwrap();

    let secrets = [
        "failsecret",
        "qfail",
        "oksecret",
        "qok",
        "pebble",
        "badpass",
        "secret2",
        "v2",
    ];
    let expected_ok = ["tcp://***@10.0.0.6:5555@0", "tcp://***@10.0.0.6:5555@1"];

    let options = ProfileOptions::default();
    let started = WorkerManager::start_profile_all(&registry, &options, None).await;
    assert_eq!(
        (
            shared_fail.starts(),
            shared_ok.starts(),
            digit_fail.starts()
        ),
        (1, 1, 1),
        "each shared ZMQ connection must be called once"
    );
    assert_eq!(
        (
            started.total_workers,
            started.successful.len(),
            started.failed.len()
        ),
        (7, 2, 5)
    );
    assert_eq!(started.message, "Profile start: 2 succeeded, 5 failed");
    let mut ok = started.successful;
    ok.sort();
    assert_eq!(ok, expected_ok);
    let mut failed = started.failed;
    failed.sort();
    assert_eq!(failed[0].0, "tcp://***@10.0.0.2:5555@0");
    assert_eq!(failed[1].0, "tcp://***@10.0.0.2:5555@1");
    assert_eq!(failed[2].0, "tcp://***@10.0.0.4:5555");
    assert_eq!(failed[3].0, "tcp://***@2130706432");
    assert_eq!(failed[4].0, "tcp://***@2130706433");
    for (worker, err) in [&failed[0], &failed[1], &failed[4]] {
        assert!(
            err.starts_with(&format!("start_profile failed for worker {worker}: ")),
            "{err}"
        );
        assert!(err.contains("profile start timed out"), "{err}");
    }
    assert!(failed[2].1.contains(NO_ENGINE_CONNECTOR), "{}", failed[2].1);
    assert!(
        failed[3]
            .1
            .starts_with("start_profile failed for worker tcp://***@2130706432: ")
            && failed[3]
                .1
                .contains("start_profile is not supported over this engine's ZMQ wire"),
        "{}",
        failed[3].1
    );
    for (worker, err) in &failed {
        for secret in secrets {
            assert!(
                !worker.contains(secret) && !err.contains(secret),
                "leaked `{secret}` in ({worker}, {err})"
            );
        }
    }

    let stopped = WorkerManager::stop_profile_all(&registry, None).await;
    assert_eq!(
        (shared_fail.stops(), shared_ok.stops(), digit_fail.stops()),
        (1, 1, 1),
        "each shared ZMQ connection must be stopped once"
    );
    assert_eq!(
        (
            stopped.total_workers,
            stopped.successful.len(),
            stopped.failed.len()
        ),
        (7, 2, 5)
    );
    assert_eq!(stopped.message, "Profile stop: 2 succeeded, 5 failed");
    let mut ok = stopped.successful;
    ok.sort();
    assert_eq!(ok, expected_ok);
    let mut failed = stopped.failed;
    failed.sort();
    assert_eq!(failed[3].0, "tcp://***@2130706432");
    assert_eq!(failed[4].0, "tcp://***@2130706433");
    for (worker, err) in [&failed[0], &failed[1], &failed[4]] {
        assert!(
            err.starts_with(&format!("stop_profile failed for worker {worker}: ")),
            "{err}"
        );
        assert!(err.contains("profiler is not running"), "{err}");
    }
    assert!(
        failed[3]
            .1
            .starts_with("stop_profile failed for worker tcp://***@2130706432: ")
            && failed[3]
                .1
                .contains("stop_profile is not supported over this engine's ZMQ wire"),
        "{}",
        failed[3].1
    );
    for (worker, err) in &failed {
        for secret in secrets {
            assert!(
                !worker.contains(secret) && !err.contains(secret),
                "leaked `{secret}` in ({worker}, {err})"
            );
        }
    }
}

#[tokio::test]
async fn a_fleet_profile_during_zmq_rank_expansion_and_removal_calls_once_and_redacts() {
    let base = "tcp://expand:expsecret@10.0.0.3:5555?token=qexp";
    let expected = [
        "tcp://***@10.0.0.3:5555",
        "tcp://***@10.0.0.3:5555@0",
        "tcp://***@10.0.0.3:5555@1",
    ];
    let options = ProfileOptions::default();

    for is_start in [true, false] {
        let (entered_tx, mut entered_rx) = watch::channel(0usize);
        let (release_tx, release_rx) = watch::channel(false);
        let gate = Arc::new(FlushGate {
            in_flight: AtomicUsize::new(0),
            peak: AtomicUsize::new(0),
            entered: entered_tx,
            release: release_rx,
        });
        let engine = ProfiledEngine {
            gate: Some(gate),
            ..Default::default()
        };
        let shared = shared_zmq_slot(&engine);
        let registry = Arc::new(WorkerRegistry::new());
        let source = Arc::new(
            BasicWorkerBuilder::new(base)
                .connection_mode(ConnectionMode::Zmq)
                .shared_engine_connection(Arc::clone(&shared))
                .build(),
        );
        registry.register(source).unwrap();
        let rank_workers = zmq_rank_workers_on(base, &shared);
        let raw_urls: Vec<String> = std::iter::once(base.to_string())
            .chain(rank_workers.iter().map(|w| w.url().to_string()))
            .collect();
        for worker in rank_workers {
            registry.register(worker).unwrap();
        }

        let reg_for_call = Arc::clone(&registry);
        let call = async {
            if is_start {
                WorkerManager::start_profile_all(&reg_for_call, &options, None).await
            } else {
                WorkerManager::stop_profile_all(&reg_for_call, None).await
            }
        };
        let driver = async {
            let reached =
                tokio::time::timeout(Duration::from_secs(5), entered_rx.wait_for(|&n| n >= 1))
                    .await
                    .is_ok_and(|res| res.is_ok());
            let mut removed = 0usize;
            for url in &raw_urls {
                if registry.remove_by_url(url).is_some() {
                    removed += 1;
                }
            }
            let _ = release_tx.send(true);
            (reached, removed)
        };
        let (result, (reached, removed)) = tokio::time::timeout(Duration::from_secs(10), async {
            tokio::join!(call, driver)
        })
        .await
        .expect("profile fan-out must not stall");

        assert!(reached, "engine call must enter before release");
        assert_eq!(removed, 3, "all three workers removed during fan-out");
        assert_eq!(
            if is_start {
                engine.starts()
            } else {
                engine.stops()
            },
            1,
            "source and expanded ranks share one connection"
        );
        assert_eq!(result.total_workers, 3);
        let mut ok = result.successful;
        ok.sort();
        assert_eq!(ok, expected);
        assert!(result.failed.is_empty(), "{:?}", result.failed);
    }
}

#[tokio::test]
async fn a_mixed_fleet_profile_holds_one_concurrency_cap_across_grpc_and_zmq() {
    let options = ProfileOptions::default();
    let grpc_count = MAX_CONCURRENT / 2;
    let zmq_count = MAX_CONCURRENT + 2;
    for is_start in [true, false] {
        let (entered_tx, mut entered_rx) = watch::channel(0usize);
        let (release_tx, release_rx) = watch::channel(false);
        let gate = Arc::new(FlushGate {
            in_flight: AtomicUsize::new(0),
            peak: AtomicUsize::new(0),
            entered: entered_tx,
            release: release_rx,
        });
        let grpc_in_flight = Arc::new(AtomicUsize::new(0));
        let zmq_in_flight = Arc::new(AtomicUsize::new(0));
        let registry = WorkerRegistry::new();
        for i in 0..grpc_count {
            let grpc_engine = ProfiledEngine {
                gate: Some(Arc::clone(&gate)),
                transport_in_flight: Some(Arc::clone(&grpc_in_flight)),
                ..Default::default()
            };
            let grpc = BasicWorkerBuilder::new(format!("grpc://prof-{i}:9000"))
                .connection_mode(ConnectionMode::Grpc)
                .engine_connection(grpc_engine)
                .build();
            registry.register(Arc::new(grpc)).unwrap();
        }
        let mut zmq_engines = Vec::with_capacity(zmq_count);
        for i in 0..zmq_count {
            let zmq_engine = ProfiledEngine {
                gate: Some(Arc::clone(&gate)),
                transport_in_flight: Some(Arc::clone(&zmq_in_flight)),
                ..Default::default()
            };
            for worker in zmq_rank_workers(&format!("ipc:///tmp/prof-{i}"), &zmq_engine) {
                registry.register(worker).unwrap();
            }
            zmq_engines.push(zmq_engine);
        }

        let call = async {
            if is_start {
                WorkerManager::start_profile_all(&registry, &options, None).await
            } else {
                WorkerManager::stop_profile_all(&registry, None).await
            }
        };
        let driver = async {
            let reached = tokio::time::timeout(
                Duration::from_secs(2),
                entered_rx.wait_for(|&n| n >= MAX_CONCURRENT),
            )
            .await
            .is_ok_and(|res| res.is_ok());
            if reached {
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
            let held = gate.in_flight.load(Ordering::SeqCst);
            let grpc_held = grpc_in_flight.load(Ordering::SeqCst);
            let zmq_held = zmq_in_flight.load(Ordering::SeqCst);
            let _ = release_tx.send(true);
            (reached, held, grpc_held, zmq_held)
        };
        let (result, (reached, held, grpc_held, zmq_held)) =
            tokio::time::timeout(Duration::from_secs(10), async {
                tokio::join!(call, driver)
            })
            .await
            .expect("mixed profile fan-out must not stall");

        assert!(
            reached,
            "timed out waiting for {MAX_CONCURRENT} concurrent profile calls; peak {}",
            gate.peak.load(Ordering::SeqCst)
        );
        assert_eq!(held, MAX_CONCURRENT);
        assert_eq!(grpc_held, grpc_count, "gRPC calls held at gate");
        assert_eq!(
            zmq_held,
            MAX_CONCURRENT - grpc_count,
            "ZMQ calls held concurrently with gRPC at gate"
        );
        assert!(gate.peak.load(Ordering::SeqCst) <= MAX_CONCURRENT);
        assert_eq!(result.successful.len(), grpc_count + 2 * zmq_count);
        assert!(result.failed.is_empty(), "{:?}", result.failed);
        for engine in &zmq_engines {
            assert_eq!(
                if is_start {
                    engine.starts()
                } else {
                    engine.stops()
                },
                1
            );
        }
    }
}

struct ProfileStub {
    base: String,
    starts: Arc<AtomicUsize>,
    stops: Arc<AtomicUsize>,
    last_body: Arc<parking_lot::Mutex<Option<serde_json::Value>>>,
}

impl ProfileStub {
    fn starts(&self) -> usize {
        self.starts.load(Ordering::SeqCst)
    }

    fn stops(&self) -> usize {
        self.stops.load(Ordering::SeqCst)
    }
}

#[expect(
    clippy::disallowed_methods,
    reason = "test stub server lives for the duration of the test process"
)]
async fn spawn_profile_stub(
    auth: Option<(StatusCode, &'static str)>,
    conflict_on_duplicate: bool,
    status: StatusCode,
) -> ProfileStub {
    let starts = Arc::new(AtomicUsize::new(0));
    let stops = Arc::new(AtomicUsize::new(0));
    let running = Arc::new(AtomicBool::new(false));
    let last_body = Arc::new(parking_lot::Mutex::new(None));
    let (starts_s, stops_s) = (Arc::clone(&starts), Arc::clone(&stops));
    let (running_start, running_stop) = (Arc::clone(&running), Arc::clone(&running));
    let body_slot = Arc::clone(&last_body);
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let app = axum::Router::new()
        .route(
            "/start_profile",
            axum::routing::post(move |headers: HeaderMap, body: axum::body::Bytes| {
                let starts = Arc::clone(&starts_s);
                let running = Arc::clone(&running_start);
                let body_slot = Arc::clone(&body_slot);
                async move {
                    starts.fetch_add(1, Ordering::SeqCst);
                    if let Some((reject, expected)) = auth {
                        let got = headers.get(AUTHORIZATION).and_then(|v| v.to_str().ok());
                        if got != Some(expected) {
                            return reject;
                        }
                    }
                    *body_slot.lock() = serde_json::from_slice(&body).ok();
                    if conflict_on_duplicate && running.swap(true, Ordering::SeqCst) {
                        return StatusCode::CONFLICT;
                    }
                    status
                }
            }),
        )
        .route(
            "/stop_profile",
            axum::routing::post(move |headers: HeaderMap| {
                let stops = Arc::clone(&stops_s);
                let running = Arc::clone(&running_stop);
                async move {
                    stops.fetch_add(1, Ordering::SeqCst);
                    if let Some((reject, expected)) = auth {
                        let got = headers.get(AUTHORIZATION).and_then(|v| v.to_str().ok());
                        if got != Some(expected) {
                            return reject;
                        }
                    }
                    if conflict_on_duplicate && !running.swap(false, Ordering::SeqCst) {
                        return StatusCode::CONFLICT;
                    }
                    status
                }
            }),
        );
    tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });
    ProfileStub {
        base: format!("http://{addr}"),
        starts,
        stops,
        last_body,
    }
}

#[tokio::test]
#[expect(
    clippy::disallowed_methods,
    reason = "test stub server lives for the duration of the test process"
)]
async fn an_http_dp_engine_profiles_once_across_ranks_and_expands_outcomes_with_redaction() {
    let stub = spawn_profile_stub(None, true, StatusCode::OK).await;
    let addr = stub.base.strip_prefix("http://").unwrap();
    let cred_base = format!("http://dpuser:dpsecret@{addr}?token=qprof@1234#frag");
    let secrets = ["dpuser", "dpsecret", "qprof", "@1234", "frag"];
    let expected = [
        format!("http://***@{addr}@0"),
        format!("http://***@{addr}@1"),
        format!("http://***@{addr}@2"),
    ];
    let registry = WorkerRegistry::new();
    for rank in 0..3 {
        let worker = BasicWorkerBuilder::new(&cred_base)
            .connection_mode(ConnectionMode::Http)
            .dp_config(rank, 3)
            .build();
        registry.register(Arc::new(worker)).unwrap();
    }

    let options = ProfileOptions {
        output_dir: Some("/tmp/http-trace".to_string()),
        num_steps: Some(5),
        profile_by_stage: true,
        ..Default::default()
    };
    let started = WorkerManager::start_profile_all(&registry, &options, None).await;
    assert_eq!(
        stub.starts(),
        1,
        "HTTP DP engine must receive exactly one start_profile call across all ranks"
    );
    assert_eq!(started.total_workers, 3);
    let mut ok = started.successful;
    ok.sort();
    assert_eq!(ok, expected);
    assert!(started.failed.is_empty(), "{:?}", started.failed);
    let seen_body = stub
        .last_body
        .lock()
        .clone()
        .expect("start_profile JSON body recorded");
    assert_eq!(seen_body["output_dir"], "/tmp/http-trace");
    assert_eq!(seen_body["num_steps"], 5);
    assert_eq!(seen_body["profile_by_stage"], true);

    let stopped = WorkerManager::stop_profile_all(&registry, None).await;
    assert_eq!(
        stub.stops(),
        1,
        "HTTP DP engine must receive exactly one stop_profile call across all ranks"
    );
    assert_eq!(stopped.total_workers, 3);
    let mut ok = stopped.successful;
    ok.sort();
    assert_eq!(ok, expected);
    assert!(stopped.failed.is_empty(), "{:?}", stopped.failed);

    let conflict = WorkerManager::stop_profile_all(&registry, None).await;
    assert_eq!(
        stub.stops(),
        2,
        "terminal HTTP 409 stop_profile failure must not retry sibling ranks"
    );
    assert!(conflict.successful.is_empty());
    let mut failed = conflict.failed;
    failed.sort();
    assert_eq!(failed.len(), 3);
    let expected_conflict_err =
        format!("stop_profile failed for worker http://***@{addr}/stop_profile: HTTP 409 Conflict");
    for (idx, (worker, err)) in failed.iter().enumerate() {
        assert_eq!(worker, &expected[idx]);
        assert_eq!(err, &expected_conflict_err);
        for secret in secrets {
            assert!(
                !worker.contains(secret) && !err.contains(secret),
                "leaked `{secret}` in ({worker}, {err})"
            );
        }
    }

    let fail_stub = spawn_profile_stub(None, false, StatusCode::INTERNAL_SERVER_ERROR).await;
    let fail_addr = fail_stub.base.strip_prefix("http://").unwrap();
    let fail_base = format!("http://u:pw@{fail_addr}?token=q500@999#tail");
    let fail_reg = WorkerRegistry::new();
    for rank in 0..2 {
        let worker = BasicWorkerBuilder::new(&fail_base)
            .connection_mode(ConnectionMode::Http)
            .dp_config(rank, 2)
            .build();
        fail_reg.register(Arc::new(worker)).unwrap();
    }
    let failed_start = WorkerManager::start_profile_all(&fail_reg, &options, None).await;
    assert_eq!(
        fail_stub.starts(),
        1,
        "HTTP 500 start_profile must not retry sibling ranks"
    );
    assert!(failed_start.successful.is_empty());
    let mut failed = failed_start.failed;
    failed.sort();
    assert_eq!(failed.len(), 2);
    assert_eq!(failed[0].0, format!("http://***@{fail_addr}@0"));
    assert_eq!(failed[1].0, format!("http://***@{fail_addr}@1"));
    let expected_fail_err = format!(
        "start_profile failed for worker http://***@{fail_addr}/start_profile: HTTP 500 Internal Server Error"
    );
    for (worker, err) in &failed {
        assert_eq!(err, &expected_fail_err);
        for secret in ["pw", "q500", "@999", "tail"] {
            assert!(
                !worker.contains(secret) && !err.contains(secret),
                "leaked `{secret}` in ({worker}, {err})"
            );
        }
    }

    let pod_a = Arc::new((AtomicUsize::new(0), AtomicUsize::new(0)));
    let pod_b = Arc::new((AtomicUsize::new(0), AtomicUsize::new(0)));
    let (a_start, b_start) = (Arc::clone(&pod_a), Arc::clone(&pod_b));
    let (a_stop, b_stop) = (Arc::clone(&pod_a), Arc::clone(&pod_b));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let sni_addr = listener.local_addr().unwrap();
    let app = axum::Router::new()
        .route(
            "/start_profile",
            axum::routing::post(move |headers: HeaderMap| {
                let (a, b) = (Arc::clone(&a_start), Arc::clone(&b_start));
                async move {
                    match headers.get(AUTHORIZATION).and_then(|v| v.to_str().ok()) {
                        Some("Bearer pod-a") => {
                            a.0.fetch_add(1, Ordering::SeqCst);
                        }
                        Some("Bearer pod-b") => {
                            b.0.fetch_add(1, Ordering::SeqCst);
                        }
                        _ => return StatusCode::BAD_REQUEST,
                    }
                    StatusCode::OK
                }
            }),
        )
        .route(
            "/stop_profile",
            axum::routing::post(move |headers: HeaderMap| {
                let (a, b) = (Arc::clone(&a_stop), Arc::clone(&b_stop));
                async move {
                    match headers.get(AUTHORIZATION).and_then(|v| v.to_str().ok()) {
                        Some("Bearer pod-a") => {
                            a.1.fetch_add(1, Ordering::SeqCst);
                        }
                        Some("Bearer pod-b") => {
                            b.1.fetch_add(1, Ordering::SeqCst);
                        }
                        _ => return StatusCode::BAD_REQUEST,
                    }
                    StatusCode::OK
                }
            }),
        );
    tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });
    let shared_sni_origin = format!("http://{sni_addr}");
    let sni_reg = WorkerRegistry::new();
    for (pod_base, key) in [
        ("http://10.0.0.1:8000", "pod-a"),
        ("http://10.0.0.2:8000", "pod-b"),
    ] {
        for rank in 0..2 {
            let worker = BasicWorkerBuilder::new(pod_base)
                .connection_mode(ConnectionMode::Http)
                .dp_config(rank, 2)
                .api_key(key)
                .http_request_base_url(&shared_sni_origin)
                .build();
            sni_reg.register(Arc::new(worker)).unwrap();
        }
    }
    let expected_sni = [
        "http://10.0.0.1:8000@0",
        "http://10.0.0.1:8000@1",
        "http://10.0.0.2:8000@0",
        "http://10.0.0.2:8000@1",
    ];
    let sni_start = WorkerManager::start_profile_all(&sni_reg, &options, None).await;
    let sni_stop = WorkerManager::stop_profile_all(&sni_reg, None).await;
    assert_eq!(
        (
            pod_a.0.load(Ordering::SeqCst),
            pod_b.0.load(Ordering::SeqCst),
            pod_a.1.load(Ordering::SeqCst),
            pod_b.1.load(Ordering::SeqCst),
        ),
        (1, 1, 1, 1),
        "distinct HTTP DP pods sharing an SNI override must each profile once"
    );
    for res in [sni_start, sni_stop] {
        let mut ok = res.successful;
        ok.sort();
        assert_eq!(ok, expected_sni);
        assert!(res.failed.is_empty(), "{:?}", res.failed);
    }
}

#[tokio::test]
async fn an_http_dp_engine_profile_falls_back_on_rank_local_auth_and_client_errors() {
    let options = ProfileOptions::default();

    for (reject_status, bad_key, good_key, bearer) in [
        (
            StatusCode::UNAUTHORIZED,
            "old-key",
            "new-key",
            "Bearer new-key",
        ),
        (
            StatusCode::FORBIDDEN,
            "readonly-key",
            "admin-key",
            "Bearer admin-key",
        ),
    ] {
        let stub = spawn_profile_stub(Some((reject_status, bearer)), true, StatusCode::OK).await;
        let reg = WorkerRegistry::new();
        for (rank, key) in [(0, bad_key), (1, good_key)] {
            let worker = BasicWorkerBuilder::new(&stub.base)
                .connection_mode(ConnectionMode::Http)
                .dp_config(rank, 2)
                .api_key(key)
                .build();
            reg.register(Arc::new(worker)).unwrap();
        }
        let expected = [format!("{}@0", stub.base), format!("{}@1", stub.base)];
        let started = WorkerManager::start_profile_all(&reg, &options, None).await;
        assert_eq!(
            stub.starts(),
            2,
            "HTTP {reject_status} on rank 0 must fall back to rank 1 on start_profile"
        );
        let mut ok = started.successful;
        ok.sort();
        assert_eq!(ok, expected);
        assert!(started.failed.is_empty(), "{:?}", started.failed);

        let stopped = WorkerManager::stop_profile_all(&reg, None).await;
        assert_eq!(
            stub.stops(),
            2,
            "HTTP {reject_status} on rank 0 must fall back to rank 1 on stop_profile"
        );
        let mut ok = stopped.successful;
        ok.sort();
        assert_eq!(ok, expected);
        assert!(stopped.failed.is_empty(), "{:?}", stopped.failed);
    }

    let bad_auth = spawn_profile_stub(
        Some((StatusCode::UNAUTHORIZED, "Bearer expected")),
        false,
        StatusCode::OK,
    )
    .await;
    let bad_auth_addr = bad_auth.base.strip_prefix("http://").unwrap();
    let bad_auth_base = format!("http://u:pw@{bad_auth_addr}?token=q401@77#f");
    let shared_http = Arc::new(LazyHttpClient::deferred());
    let bad_auth_reg = WorkerRegistry::new();
    for rank in 0..3 {
        let worker = BasicWorkerBuilder::new(&bad_auth_base)
            .connection_mode(ConnectionMode::Http)
            .dp_config(rank, 3)
            .api_key("wrong")
            .http_client_slot(Arc::clone(&shared_http))
            .build();
        bad_auth_reg.register(Arc::new(worker)).unwrap();
    }
    let bad_start = WorkerManager::start_profile_all(&bad_auth_reg, &options, None).await;
    let bad_stop = WorkerManager::stop_profile_all(&bad_auth_reg, None).await;
    assert_eq!(
        (bad_auth.starts(), bad_auth.stops()),
        (1, 1),
        "identical HTTP client and api_key must not resend 401 per rank"
    );
    for (op, route, res) in [
        ("start_profile", "/start_profile", bad_start),
        ("stop_profile", "/stop_profile", bad_stop),
    ] {
        assert!(res.successful.is_empty());
        assert_eq!(res.failed.len(), 3);
        let expected_err = format!(
            "{op} failed for worker http://***@{bad_auth_addr}{route}: HTTP 401 Unauthorized"
        );
        for (worker, err) in &res.failed {
            assert_eq!(err, &expected_err);
            for secret in ["pw", "q401", "@77"] {
                assert!(
                    !worker.contains(secret) && !err.contains(secret),
                    "leaked `{secret}` in ({worker}, {err})"
                );
            }
        }
    }

    let tls_stub = spawn_profile_stub(
        Some((StatusCode::UNAUTHORIZED, "Bearer rank1-only")),
        true,
        StatusCode::OK,
    )
    .await;
    let tls_pool_reg = Arc::new(PoolBackendTlsRegistry::new());
    let pool = InferencePoolKey::new("ml", "profile-http-pool").unwrap();
    let stale_guard = PoolTlsPolicyGuard::plaintext(Arc::clone(&tls_pool_reg), pool);
    tls_pool_reg.replace_snapshot(HashMap::new(), HashSet::new());
    let tls_reg = WorkerRegistry::new();
    tls_reg
        .register(Arc::new(
            BasicWorkerBuilder::new(&tls_stub.base)
                .connection_mode(ConnectionMode::Http)
                .dp_config(0, 2)
                .http_client_policy_guard(stale_guard)
                .build(),
        ))
        .unwrap();
    tls_reg
        .register(Arc::new(
            BasicWorkerBuilder::new(&tls_stub.base)
                .connection_mode(ConnectionMode::Http)
                .dp_config(1, 2)
                .api_key("rank1-only")
                .build(),
        ))
        .unwrap();
    let expected_tls = [
        format!("{}@0", tls_stub.base),
        format!("{}@1", tls_stub.base),
    ];
    let tls_start = WorkerManager::start_profile_all(&tls_reg, &options, None).await;
    let tls_stop = WorkerManager::stop_profile_all(&tls_reg, None).await;
    assert_eq!(
        (tls_stub.starts(), tls_stub.stops()),
        (1, 1),
        "stale client policy on rank 0 must fall back to rank 1"
    );
    for res in [tls_start, tls_stop] {
        let mut ok = res.successful;
        ok.sort();
        assert_eq!(ok, expected_tls);
        assert!(res.failed.is_empty(), "{:?}", res.failed);
    }

    let builder_stub = spawn_profile_stub(
        Some((StatusCode::UNAUTHORIZED, "Bearer good-key")),
        true,
        StatusCode::OK,
    )
    .await;
    let builder_reg = WorkerRegistry::new();
    for (rank, key) in [(0, "bad\nkey"), (1, "good-key")] {
        let worker = BasicWorkerBuilder::new(&builder_stub.base)
            .connection_mode(ConnectionMode::Http)
            .dp_config(rank, 2)
            .api_key(key)
            .build();
        builder_reg.register(Arc::new(worker)).unwrap();
    }
    let expected_builder = [
        format!("{}@0", builder_stub.base),
        format!("{}@1", builder_stub.base),
    ];
    let builder_start = WorkerManager::start_profile_all(&builder_reg, &options, None).await;
    let builder_stop = WorkerManager::stop_profile_all(&builder_reg, None).await;
    assert_eq!(
        (builder_stub.starts(), builder_stub.stops()),
        (1, 1),
        "pre-send builder error on rank 0 must fall back to rank 1"
    );
    for res in [builder_start, builder_stop] {
        let mut ok = res.successful;
        ok.sort();
        assert_eq!(ok, expected_builder);
        assert!(res.failed.is_empty(), "{:?}", res.failed);
    }
}

#[tokio::test]
async fn a_grpc_dp_engine_profiles_once_across_ranks_and_falls_back_on_auth_or_policy_error() {
    let options = ProfileOptions {
        output_dir: Some("/tmp/grpc-trace".to_string()),
        num_steps: Some(3),
        profile_by_stage: true,
        ..Default::default()
    };

    let shared = ProfiledEngine {
        reject_duplicate: true,
        ..Default::default()
    };
    let cred_base = "grpc://dpuser:dpsecret@10.0.0.9:9000?token=qgrpc";
    let expected_cred = [
        "grpc://***@10.0.0.9:9000@0",
        "grpc://***@10.0.0.9:9000@1",
        "grpc://***@10.0.0.9:9000@2",
    ];
    let ok_reg = WorkerRegistry::new();
    for rank in 0..3 {
        let worker = BasicWorkerBuilder::new(cred_base)
            .connection_mode(ConnectionMode::Grpc)
            .dp_config(rank, 3)
            .engine_connection(shared.clone())
            .build();
        ok_reg.register(Arc::new(worker)).unwrap();
    }
    let started = WorkerManager::start_profile_all(&ok_reg, &options, None).await;
    let stopped = WorkerManager::stop_profile_all(&ok_reg, None).await;
    assert_eq!(
        (shared.starts(), shared.stops()),
        (1, 1),
        "gRPC DP engine must receive exactly one StartProfile and one StopProfile RPC"
    );
    let seen = shared
        .last_options
        .lock()
        .clone()
        .expect("gRPC profile options recorded");
    assert_eq!(seen.output_dir.as_deref(), Some("/tmp/grpc-trace"));
    assert_eq!(seen.num_steps, Some(3));
    assert!(seen.profile_by_stage);
    for res in [started, stopped] {
        assert_eq!(res.total_workers, 3);
        let mut ok = res.successful;
        ok.sort();
        assert_eq!(ok, expected_cred);
        assert!(res.failed.is_empty(), "{:?}", res.failed);
    }

    let term_fail = ProfiledEngine {
        fail_first_start: true,
        fail_first_stop_answer: true,
        ..Default::default()
    };
    let term_backup = ProfiledEngine::default();
    let term_reg = WorkerRegistry::new();
    let term_base = "grpc://termuser:termsecret@10.0.0.10:9000?token=qterm";
    for (rank, engine) in [(0, &term_fail), (1, &term_backup)] {
        let worker = BasicWorkerBuilder::new(term_base)
            .connection_mode(ConnectionMode::Grpc)
            .dp_config(rank, 2)
            .engine_connection(engine.clone())
            .build();
        term_reg.register(Arc::new(worker)).unwrap();
    }
    let term_start = WorkerManager::start_profile_all(&term_reg, &options, None).await;
    let term_stop = WorkerManager::stop_profile_all(&term_reg, None).await;
    assert_eq!(
        (
            term_fail.starts(),
            term_backup.starts(),
            term_fail.stops(),
            term_backup.stops()
        ),
        (1, 0, 1, 0),
        "terminal gRPC start/stop failures must not retry sibling ranks"
    );
    for (op, needle, res) in [
        ("start_profile", "profile start timed out", term_start),
        ("stop_profile", "profiler is not running", term_stop),
    ] {
        assert!(res.successful.is_empty());
        let mut failed = res.failed;
        failed.sort();
        assert_eq!(failed.len(), 2);
        assert_eq!(failed[0].0, "grpc://***@10.0.0.10:9000@0");
        assert_eq!(failed[1].0, "grpc://***@10.0.0.10:9000@1");
        for (worker, err) in &failed {
            assert!(
                err.starts_with(&format!("{op} failed for worker {worker}: ")),
                "{err}"
            );
            assert!(err.contains(needle), "{err}");
            for secret in ["termuser", "termsecret", "qterm"] {
                assert!(
                    !worker.contains(secret) && !err.contains(secret),
                    "leaked `{secret}` in ({worker}, {err})"
                );
            }
        }
    }

    for (label, status) in [
        (
            "Unauthenticated",
            tonic::Status::unauthenticated("stale key"),
        ),
        (
            "PermissionDenied",
            tonic::Status::permission_denied("insufficient scope"),
        ),
        ("GrpcPolicyRefusal", {
            let mut s = tonic::Status::unavailable(STALE_POOL_TLS_POLICY);
            s.set_source(Arc::new(GrpcPolicyRefusal(STALE_POOL_TLS_POLICY)));
            s
        }),
    ] {
        let rejected = ProfiledEngine::failing(status);
        let accepted = ProfiledEngine::default();
        let reg = WorkerRegistry::new();
        for (rank, engine, key) in [(0, &rejected, "old-key"), (1, &accepted, "new-key")] {
            let worker = BasicWorkerBuilder::new("grpc://profile-fallback:9000")
                .connection_mode(ConnectionMode::Grpc)
                .dp_config(rank, 2)
                .api_key(key)
                .engine_connection(engine.clone())
                .build();
            reg.register(Arc::new(worker)).unwrap();
        }
        let s = WorkerManager::start_profile_all(&reg, &options, None).await;
        let t = WorkerManager::stop_profile_all(&reg, None).await;
        assert_eq!(
            (
                rejected.starts(),
                accepted.starts(),
                rejected.stops(),
                accepted.stops()
            ),
            (1, 1, 1, 1),
            "{label} on rank 0 must fall back to rank 1 for start and stop"
        );
        for res in [s, t] {
            let mut ok = res.successful;
            ok.sort();
            assert_eq!(
                ok,
                [
                    "grpc://profile-fallback:9000@0",
                    "grpc://profile-fallback:9000@1",
                ]
            );
            assert!(res.failed.is_empty(), "{label}: {:?}", res.failed);
        }
    }

    let spoofed = ProfiledEngine::failing(tonic::Status::unavailable(STALE_POOL_TLS_POLICY));
    let healthy = ProfiledEngine::default();
    let spoof_reg = WorkerRegistry::new();
    for (rank, engine) in [(0, &spoofed), (1, &healthy)] {
        let worker = BasicWorkerBuilder::new("grpc://profile-spoof:9000")
            .connection_mode(ConnectionMode::Grpc)
            .dp_config(rank, 2)
            .engine_connection(engine.clone())
            .build();
        spoof_reg.register(Arc::new(worker)).unwrap();
    }
    let spoof_start = WorkerManager::start_profile_all(&spoof_reg, &options, None).await;
    assert_eq!(
        (spoofed.starts(), healthy.starts()),
        (1, 0),
        "Unavailable without GrpcPolicyRefusal source must stay terminal"
    );
    assert!(spoof_start.successful.is_empty());
    assert_eq!(spoof_start.failed.len(), 2);

    #[derive(Debug)]
    struct KeyedProfileConnector {
        stale_connects: AtomicUsize,
        fresh_connects: AtomicUsize,
        stale_engine: ProfiledEngine,
        fresh_engine: ProfiledEngine,
    }

    #[async_trait]
    impl EngineConnector for KeyedProfileConnector {
        async fn connect_grpc(
            &self,
            _base_url: &str,
            _runtime: RuntimeType,
        ) -> Result<Arc<dyn EngineConnection>, EngineConnectError> {
            Err(EngineConnectError::not_dialed("connect_grpc_with expected"))
        }

        async fn connect_grpc_with(
            &self,
            _base_url: &str,
            _runtime: RuntimeType,
            dial: &EngineDial,
        ) -> Result<Arc<dyn EngineConnection>, EngineConnectError> {
            match dial.api_key() {
                Some("fresh-key") => {
                    self.fresh_connects.fetch_add(1, Ordering::SeqCst);
                    Ok(Arc::new(self.fresh_engine.clone()))
                }
                _ => {
                    self.stale_connects.fetch_add(1, Ordering::SeqCst);
                    Ok(Arc::new(self.stale_engine.clone()))
                }
            }
        }

        async fn connect_zmq(&self, link: ZmqLink) -> Result<Arc<dyn EngineConnection>, String> {
            Err(link.base_url)
        }

        async fn dial_grpc(&self, _base_url: &str, _timeout: Duration) -> Result<(), String> {
            Ok(())
        }
    }

    let connector = Arc::new(KeyedProfileConnector {
        stale_connects: AtomicUsize::new(0),
        fresh_connects: AtomicUsize::new(0),
        stale_engine: ProfiledEngine::failing(tonic::Status::unauthenticated("stale key")),
        fresh_engine: ProfiledEngine::default(),
    });
    let dial_auth_reg = WorkerRegistry::new();
    for (rank, key) in [(0, "stale-key"), (1, "stale-key"), (2, "fresh-key")] {
        let worker = BasicWorkerBuilder::new("grpc://profile-dial-auth:9000")
            .connection_mode(ConnectionMode::Grpc)
            .dp_config(rank, 3)
            .api_key(key)
            .engine_connector(Arc::clone(&connector) as Arc<dyn EngineConnector>)
            .build();
        dial_auth_reg.register(Arc::new(worker)).unwrap();
    }
    let dial_start = WorkerManager::start_profile_all(&dial_auth_reg, &options, None).await;
    assert_eq!(
        (
            connector.stale_connects.load(Ordering::SeqCst),
            connector.stale_engine.starts(),
            connector.fresh_connects.load(Ordering::SeqCst),
            connector.fresh_engine.starts(),
        ),
        (1, 1, 1, 1),
        "same uninitialized connector and stale key must skip rank 1 and succeed on rank 2"
    );
    let mut ok = dial_start.successful;
    ok.sort();
    assert_eq!(
        ok,
        [
            "grpc://profile-dial-auth:9000@0",
            "grpc://profile-dial-auth:9000@1",
            "grpc://profile-dial-auth:9000@2",
        ]
    );
    assert!(dial_start.failed.is_empty(), "{:?}", dial_start.failed);

    #[derive(Debug, Default)]
    struct FailingProfileDialConnector(AtomicUsize);

    #[async_trait]
    impl EngineConnector for FailingProfileDialConnector {
        async fn connect_grpc(
            &self,
            _base_url: &str,
            _runtime: RuntimeType,
        ) -> Result<Arc<dyn EngineConnection>, EngineConnectError> {
            self.0.fetch_add(1, Ordering::SeqCst);
            Err(EngineConnectError::failed("connect timed out"))
        }

        async fn connect_zmq(&self, link: ZmqLink) -> Result<Arc<dyn EngineConnection>, String> {
            Err(link.base_url)
        }

        async fn dial_grpc(&self, _base_url: &str, _timeout: Duration) -> Result<(), String> {
            Err("connect timed out".to_string())
        }
    }

    let failing_dial = Arc::new(FailingProfileDialConnector::default());
    let dead_reg = WorkerRegistry::new();
    for rank in 0..2 {
        let worker = BasicWorkerBuilder::new("grpc://dialuser:dialsecret@dead-prof:9000")
            .connection_mode(ConnectionMode::Grpc)
            .dp_config(rank, 2)
            .engine_connector(Arc::clone(&failing_dial) as Arc<dyn EngineConnector>)
            .build();
        dead_reg.register(Arc::new(worker)).unwrap();
    }
    let dead_start = WorkerManager::start_profile_all(&dead_reg, &options, None).await;
    assert_eq!(
        failing_dial.0.load(Ordering::SeqCst),
        1,
        "dead gRPC engine dial failure must not retry sibling ranks"
    );
    assert!(dead_start.successful.is_empty());
    let mut failed = dead_start.failed;
    failed.sort();
    assert_eq!(failed.len(), 2);
    assert_eq!(failed[0].0, "grpc://***@dead-prof:9000@0");
    assert_eq!(failed[1].0, "grpc://***@dead-prof:9000@1");
    for (worker, err) in &failed {
        assert!(
            err.starts_with(&format!("Network error for worker {worker}: ")),
            "{err}"
        );
        assert!(
            !err.contains("dialuser") && !err.contains("dialsecret"),
            "{err}"
        );
    }
}

#[tokio::test]
async fn a_grpc_dp_engine_profile_falls_back_when_connector_rejects_stale_api_key_at_connect() {
    #[derive(Debug)]
    struct ConnectAuthProfileConnector {
        stale_connects: AtomicUsize,
        fresh_connects: AtomicUsize,
        fresh_engine: ProfiledEngine,
    }

    #[async_trait]
    impl EngineConnector for ConnectAuthProfileConnector {
        async fn connect_grpc(
            &self,
            _base_url: &str,
            _runtime: RuntimeType,
        ) -> Result<Arc<dyn EngineConnection>, EngineConnectError> {
            Err(EngineConnectError::not_dialed("connect_grpc_with expected"))
        }

        async fn connect_grpc_with(
            &self,
            _base_url: &str,
            _runtime: RuntimeType,
            dial: &EngineDial,
        ) -> Result<Arc<dyn EngineConnection>, EngineConnectError> {
            match dial.api_key() {
                Some("fresh-key") => {
                    self.fresh_connects.fetch_add(1, Ordering::SeqCst);
                    Ok(Arc::new(self.fresh_engine.clone()))
                }
                _ => {
                    self.stale_connects.fetch_add(1, Ordering::SeqCst);
                    Err(EngineConnectError::failed(
                        "stale api key rejected at connect",
                    ))
                }
            }
        }

        async fn connect_zmq(&self, link: ZmqLink) -> Result<Arc<dyn EngineConnection>, String> {
            Err(link.base_url)
        }

        async fn dial_grpc(&self, _base_url: &str, _timeout: Duration) -> Result<(), String> {
            Ok(())
        }
    }

    let options = ProfileOptions::default();
    let connector = Arc::new(ConnectAuthProfileConnector {
        stale_connects: AtomicUsize::new(0),
        fresh_connects: AtomicUsize::new(0),
        fresh_engine: ProfiledEngine::default(),
    });
    let reg = WorkerRegistry::new();
    for (rank, key) in [(0, "stale-key"), (1, "stale-key"), (2, "fresh-key")] {
        let worker = BasicWorkerBuilder::new("grpc://profile-connect-auth:9000")
            .connection_mode(ConnectionMode::Grpc)
            .dp_config(rank, 3)
            .api_key(key)
            .engine_connector(Arc::clone(&connector) as Arc<dyn EngineConnector>)
            .build();
        reg.register(Arc::new(worker)).unwrap();
    }

    let started = WorkerManager::start_profile_all(&reg, &options, None).await;
    assert_eq!(
        (
            connector.stale_connects.load(Ordering::SeqCst),
            connector.fresh_connects.load(Ordering::SeqCst),
            connector.fresh_engine.starts(),
        ),
        (1, 1, 1),
        "connect-time stale key rejection must skip duplicate stale rank and fall back to fresh rank"
    );
    let mut ok = started.successful;
    ok.sort();
    assert_eq!(
        ok,
        [
            "grpc://profile-connect-auth:9000@0",
            "grpc://profile-connect-auth:9000@1",
            "grpc://profile-connect-auth:9000@2",
        ]
    );
    assert!(started.failed.is_empty(), "{:?}", started.failed);

    let stopped = WorkerManager::stop_profile_all(&reg, None).await;
    assert_eq!(
        (
            connector.stale_connects.load(Ordering::SeqCst),
            connector.fresh_connects.load(Ordering::SeqCst),
            connector.fresh_engine.stops(),
        ),
        (1, 1, 1),
        "already-connected fresh rank must serve stop_profile without redialing stale ranks"
    );
    let mut ok = stopped.successful;
    ok.sort();
    assert_eq!(
        ok,
        [
            "grpc://profile-connect-auth:9000@0",
            "grpc://profile-connect-auth:9000@1",
            "grpc://profile-connect-auth:9000@2",
        ]
    );
    assert!(stopped.failed.is_empty(), "{:?}", stopped.failed);
}

#[tokio::test]
async fn a_grpc_dp_engine_reuses_transport_connect_failure_across_distinct_api_keys() {
    const TRANSPORT_ERR: &str = "no connection to dead-keyed-prof:9000 within 10s";

    #[derive(Debug)]
    struct ClassifiedConnectConnector {
        fail_transport: bool,
        connects: AtomicUsize,
        fresh_engine: ProfiledEngine,
    }

    #[async_trait]
    impl EngineConnector for ClassifiedConnectConnector {
        async fn connect_grpc(
            &self,
            _base_url: &str,
            _runtime: RuntimeType,
        ) -> Result<Arc<dyn EngineConnection>, EngineConnectError> {
            Err(EngineConnectError::not_dialed("connect_grpc_with expected"))
        }

        async fn connect_grpc_with(
            &self,
            _base_url: &str,
            _runtime: RuntimeType,
            dial: &EngineDial,
        ) -> Result<Arc<dyn EngineConnection>, EngineConnectError> {
            self.connects.fetch_add(1, Ordering::SeqCst);
            if self.fail_transport {
                return Err(EngineConnectError::failed(TRANSPORT_ERR));
            }
            match dial.api_key() {
                Some("fresh-key") => Ok(Arc::new(self.fresh_engine.clone())),
                _ => Err(EngineConnectError::failed(
                    "stale api key rejected at connect",
                )),
            }
        }

        async fn connect_zmq(&self, link: ZmqLink) -> Result<Arc<dyn EngineConnection>, String> {
            Err(link.base_url)
        }

        async fn dial_grpc(&self, _base_url: &str, _timeout: Duration) -> Result<(), String> {
            Err(TRANSPORT_ERR.to_string())
        }

        fn is_key_independent_connect_failure(&self, reason: &str) -> bool {
            reason == TRANSPORT_ERR
        }
    }

    let options = ProfileOptions::default();

    let unreachable = Arc::new(ClassifiedConnectConnector {
        fail_transport: true,
        connects: AtomicUsize::new(0),
        fresh_engine: ProfiledEngine::default(),
    });
    let dead_reg = WorkerRegistry::new();
    for (rank, key) in [(0, "key-a"), (1, "key-b"), (2, "key-c")] {
        let worker = BasicWorkerBuilder::new("grpc://dead-keyed-prof:9000")
            .connection_mode(ConnectionMode::Grpc)
            .dp_config(rank, 3)
            .api_key(key)
            .engine_connector(Arc::clone(&unreachable) as Arc<dyn EngineConnector>)
            .build();
        dead_reg.register(Arc::new(worker)).unwrap();
    }
    let dead = WorkerManager::start_profile_all(&dead_reg, &options, None).await;
    assert_eq!(
        unreachable.connects.load(Ordering::SeqCst),
        1,
        "confirmed transport failure must not redial sibling ranks with distinct API keys"
    );
    assert!(dead.successful.is_empty());
    let mut failed = dead.failed;
    failed.sort();
    assert_eq!(failed.len(), 3);
    for (rank, (worker, err)) in failed.iter().enumerate() {
        assert_eq!(worker, &format!("grpc://dead-keyed-prof:9000@{rank}"));
        assert!(err.contains(TRANSPORT_ERR), "{err}");
    }

    let auth_reject = Arc::new(ClassifiedConnectConnector {
        fail_transport: false,
        connects: AtomicUsize::new(0),
        fresh_engine: ProfiledEngine::default(),
    });
    let auth_reg = WorkerRegistry::new();
    for (rank, key) in [(0, "stale-key"), (1, "stale-key"), (2, "fresh-key")] {
        let worker = BasicWorkerBuilder::new("grpc://auth-keyed-prof:9000")
            .connection_mode(ConnectionMode::Grpc)
            .dp_config(rank, 3)
            .api_key(key)
            .engine_connector(Arc::clone(&auth_reject) as Arc<dyn EngineConnector>)
            .build();
        auth_reg.register(Arc::new(worker)).unwrap();
    }
    let started = WorkerManager::start_profile_all(&auth_reg, &options, None).await;
    assert_eq!(
        (
            auth_reject.connects.load(Ordering::SeqCst),
            auth_reject.fresh_engine.starts(),
        ),
        (2, 1),
        "connect-time auth rejection must skip duplicate stale rank and fall back to fresh key"
    );
    assert_eq!(started.successful.len(), 3);
    assert!(started.failed.is_empty(), "{:?}", started.failed);

    let anon_reject = Arc::new(ClassifiedConnectConnector {
        fail_transport: false,
        connects: AtomicUsize::new(0),
        fresh_engine: ProfiledEngine::default(),
    });
    let anon_reg = WorkerRegistry::new();
    for (rank, key) in [(0, None), (1, None), (2, Some("fresh-key"))] {
        let mut builder = BasicWorkerBuilder::new("grpc://anon-keyed-prof:9000")
            .connection_mode(ConnectionMode::Grpc)
            .dp_config(rank, 3)
            .engine_connector(Arc::clone(&anon_reject) as Arc<dyn EngineConnector>);
        if let Some(key) = key {
            builder = builder.api_key(key);
        }
        anon_reg.register(Arc::new(builder.build())).unwrap();
    }
    let anon_started = WorkerManager::start_profile_all(&anon_reg, &options, None).await;
    assert_eq!(
        (
            anon_reject.connects.load(Ordering::SeqCst),
            anon_reject.fresh_engine.starts(),
        ),
        (2, 1),
        "anonymous connect rejection must cache across anonymous ranks without blocking keyed rank"
    );
    assert_eq!(anon_started.successful.len(), 3);
    assert!(anon_started.failed.is_empty(), "{:?}", anon_started.failed);
}

#[tokio::test]
async fn unranked_http_and_grpc_profile_workers_stay_independent_of_peers_and_dp_groups() {
    let options = ProfileOptions::default();

    let http_peers = spawn_profile_stub(None, false, StatusCode::OK).await;
    let http_mixed = spawn_profile_stub(None, false, StatusCode::OK).await;
    let grpc_unranked_a = ProfiledEngine::default();
    let grpc_unranked_b = ProfiledEngine::default();
    let grpc_unranked_same_base = ProfiledEngine::default();
    let grpc_dp = ProfiledEngine {
        reject_duplicate: true,
        ..Default::default()
    };

    let registry = WorkerRegistry::new();
    registry
        .register(make_worker(
            &format!("{}?instance=a", http_peers.base),
            1,
            1,
        ))
        .unwrap();
    registry
        .register(make_worker(
            &format!("{}?instance=b", http_peers.base),
            1,
            1,
        ))
        .unwrap();
    registry
        .register(make_worker(&http_mixed.base, 1, 1))
        .unwrap();
    for rank in 0..2 {
        let worker = BasicWorkerBuilder::new(&http_mixed.base)
            .connection_mode(ConnectionMode::Http)
            .dp_config(rank, 2)
            .build();
        registry.register(Arc::new(worker)).unwrap();
    }
    for (url, engine) in [
        ("grpc://shared-host:9001?instance=a", &grpc_unranked_a),
        ("grpc://shared-host:9001?instance=b", &grpc_unranked_b),
        ("grpc://shared-host:9002", &grpc_unranked_same_base),
    ] {
        let worker = BasicWorkerBuilder::new(url)
            .connection_mode(ConnectionMode::Grpc)
            .engine_connection(engine.clone())
            .build();
        registry.register(Arc::new(worker)).unwrap();
    }
    for rank in 0..2 {
        let worker = BasicWorkerBuilder::new("grpc://shared-host:9002")
            .connection_mode(ConnectionMode::Grpc)
            .dp_config(rank, 2)
            .engine_connection(grpc_dp.clone())
            .build();
        registry.register(Arc::new(worker)).unwrap();
    }

    let started = WorkerManager::start_profile_all(&registry, &options, None).await;
    let stopped = WorkerManager::stop_profile_all(&registry, None).await;
    assert_eq!(
        (
            http_peers.starts(),
            http_peers.stops(),
            http_mixed.starts(),
            http_mixed.stops(),
        ),
        (2, 2, 2, 2),
        "unranked HTTP peers on distinct URLs and unranked+DP sharing base_url stay independent"
    );
    assert_eq!(
        (
            grpc_unranked_a.starts(),
            grpc_unranked_b.starts(),
            grpc_unranked_same_base.starts(),
            grpc_dp.starts(),
            grpc_unranked_a.stops(),
            grpc_unranked_b.stops(),
            grpc_unranked_same_base.stops(),
            grpc_dp.stops(),
        ),
        (1, 1, 1, 1, 1, 1, 1, 1),
        "unranked gRPC peers stay independent while the ranked DP group deduplicates to 1 RPC"
    );
    for res in [started, stopped] {
        assert_eq!(res.total_workers, 10);
        assert_eq!(res.successful.len(), 10);
        assert!(res.failed.is_empty(), "{:?}", res.failed);
    }
}

struct RecordingSink {
    answer: ProbeAnswer,
    probes: parking_lot::Mutex<Vec<(WorkerId, bool, u64, WorkerStatus)>>,
    connects: parking_lot::Mutex<Vec<(WorkerId, u64)>>,
    liveness: parking_lot::Mutex<Vec<(WorkerId, u64)>>,
}

impl RecordingSink {
    fn answering(answer: ProbeAnswer) -> Self {
        Self {
            answer,
            probes: parking_lot::Mutex::default(),
            connects: parking_lot::Mutex::default(),
            liveness: parking_lot::Mutex::default(),
        }
    }
}

impl HealthSink for RecordingSink {
    fn probe_outcome(
        &self,
        worker_id: &WorkerId,
        passed: bool,
        revision: u64,
        launched: WorkerStatus,
    ) -> ProbeAnswer {
        self.probes
            .lock()
            .push((worker_id.clone(), passed, revision, launched));
        self.answer
    }

    fn connected(
        &self,
        worker_id: &WorkerId,
        revision: u64,
    ) -> Option<(WorkerStatus, WorkerStatus)> {
        self.connects.lock().push((worker_id.clone(), revision));
        None
    }

    fn liveness_moved(&self, worker_id: &WorkerId, revision: u64) {
        self.liveness.lock().push((worker_id.clone(), revision));
    }
}

#[tokio::test(start_paused = true)]
async fn maybe_start_with_sink_hands_every_fact_to_the_sink_it_was_given() {
    let registry = Arc::new(WorkerRegistry::new());
    let probes = [("grpc://passing:1", true), ("grpc://failing:1", false)].map(|(url, passed)| {
        let worker: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new(url)
                .connection_mode(ConnectionMode::Grpc)
                .engine_connection(ScriptedAnswers::answering_health(Ok(HealthAnswer {
                    healthy: passed,
                    message: String::new(),
                })))
                .health_config(HealthCheckConfig {
                    success_threshold: 1,
                    check_interval_secs: 3600,
                    ..HealthCheckConfig::default()
                })
                .build(),
        );
        let id = registry.register(worker.clone()).expect("a probe worker");
        let fact = (id, passed, worker.revision(), WorkerStatus::Pending);
        (worker, fact)
    });
    let unprobed = unprobed_worker("http://unprobed:1");
    unprobed.set_status(WorkerStatus::Pending);
    let unprobed_id = registry
        .register(unprobed.clone())
        .expect("an unprobed worker");
    let sink = Arc::new(RecordingSink::answering(ProbeAnswer::Stood(
        WorkerStatus::Pending,
    )));
    let mut manager = WorkerManager::maybe_start_with_sink(
        registry.clone(),
        sink.clone(),
        test_config(),
        None,
        true,
        false,
    )
    .expect("health checks are on");
    registry
        .connect_signal_sender()
        .send(WorkerSignal::Connected(WorkerConnected {
            url: unprobed.url().to_string(),
            revision: unprobed.revision(),
        }))
        .expect("the manager takes the connect signal");

    wait_until(
        tokio::time::Instant::now() + Duration::from_secs(1),
        "the sink did not receive both probe outcomes and the connect signal",
        || sink.probes.lock().len() >= probes.len() && !sink.connects.lock().is_empty(),
    )
    .await;
    manager.shutdown().await;

    let seen = sink.probes.lock();
    assert_eq!(seen.len(), probes.len());
    for (worker, fact) in probes {
        assert!(seen.contains(&fact), "missing probe outcome {fact:?}");
        assert_eq!(worker.status(), WorkerStatus::Pending);
        assert_eq!(
            worker
                .runtime_state()
                .expect("the worker's state")
                .total_pending_probes(),
            0
        );
    }
    assert_eq!(*sink.connects.lock(), [(unprobed_id, unprobed.revision())]);
    assert_eq!(unprobed.status(), WorkerStatus::Pending);
}

#[tokio::test(start_paused = true)]
async fn maybe_start_hands_its_job_queue_and_its_removal_rule_to_the_loop() {
    let registry = Arc::new(WorkerRegistry::new());
    let url = "grpc://failing:1";
    let worker: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new(url)
            .connection_mode(ConnectionMode::Grpc)
            .engine_connection(ScriptedAnswers::answering_health(Ok(HealthAnswer {
                healthy: false,
                message: String::new(),
            })))
            .health_config(HealthCheckConfig {
                failure_threshold: 1,
                check_interval_secs: 1,
                ..HealthCheckConfig::default()
            })
            .build(),
    );
    let id = registry.register(worker.clone()).expect("a probe worker");
    let jobs = Arc::new(RecordedJobs::default());
    let mut manager = WorkerManager::maybe_start(
        registry,
        config_removing(UnhealthyRemovalScope::AllLocal),
        Some(jobs.clone()),
        true,
        false,
    )
    .expect("health checks are on");
    wait_until(
        tokio::time::Instant::now() + Duration::from_secs(20),
        "the loop did not ask its queue to remove the failed worker",
        || !jobs.0.lock().is_empty(),
    )
    .await;
    manager.shutdown().await;

    assert_eq!(worker.status(), WorkerStatus::Failed);
    let removal = (
        url.to_owned(),
        id.as_str().to_owned(),
        worker.revision(),
        WorkerJobAsker::Health,
    );
    assert_eq!(*jobs.0.lock(), [removal]);
}

#[tokio::test]
async fn the_collectors_facts_cross_the_port_and_it_writes_no_status_itself() {
    let registry = Arc::new(WorkerRegistry::new());
    let sink = RecordingSink::answering(ProbeAnswer::Stood(WorkerStatus::NotReady));

    let probed = make_worker("http://probed:1", 1, 1);
    let probed_id = registry.register(probed.clone()).unwrap();
    probed.set_status(WorkerStatus::Ready);
    let completion = ProbeCompletion {
        worker_id: probed_id.clone(),
        worker: Arc::clone(&probed),
        expected_revision: probed.revision(),
        launched_status: WorkerStatus::Pending,
        launched_at: tokio::time::Instant::now(),
        probe_result: Err(WorkerError::HealthCheckFailed {
            url: probed.url().to_string(),
            reason: "refused".to_string(),
        }),
        probe_contact: None,
        http2_downgraded: false,
        needs_kv_refresh: false,
    };
    let answer = apply_probe_completion(&registry, &sink, completion, None, None).await;
    assert_eq!(answer, ProbeAnswer::Stood(WorkerStatus::NotReady));
    assert_eq!(
        *sink.probes.lock(),
        vec![(probed_id, false, probed.revision(), WorkerStatus::Pending)]
    );
    assert_eq!(
        probed.status(),
        WorkerStatus::Ready,
        "the status is the sink's to write"
    );
    assert_eq!(
        probed.runtime_state().unwrap().total_pending_probes(),
        0,
        "the counts are the sink's to keep"
    );

    let unprobed = unprobed_worker("http://unprobed:1");
    let unprobed_id = registry.register(unprobed.clone()).unwrap();
    let status_before = unprobed.status();
    let moved = apply_connect_signal(
        &registry,
        &sink,
        WorkerConnected {
            url: "http://unprobed:1".to_string(),
            revision: unprobed.revision(),
        },
        &mut DeadlineSchedule::new(),
        &test_config(),
    );
    assert!(moved.is_none(), "the sink moved nothing");
    assert_eq!(
        *sink.connects.lock(),
        vec![(unprobed_id, unprobed.revision())]
    );
    assert_eq!(
        unprobed.status(),
        status_before,
        "the status is the sink's to write"
    );
}

#[tokio::test]
async fn the_loop_reads_a_stood_status_in_the_sinks_answer_not_on_the_worker_object() {
    let serving = Arc::new(AtomicBool::new(true));
    let hits = Arc::new(AtomicUsize::new(0));
    let url = start_health_stub(serving, hits).await;
    let registry = Arc::new(WorkerRegistry::new());
    let sink = Arc::new(RecordingSink::answering(ProbeAnswer::Stood(
        WorkerStatus::NotReady,
    )));
    let mut manager =
        WorkerManager::start_with_sink(registry.clone(), sink.clone(), test_config(), None);

    let worker = probed_worker_with_timeout(&url, ConnectionMode::Http, 2, 30, 1);
    let status_before = worker.status();
    registry.register(worker.clone()).unwrap();
    wait_until(
        tokio::time::Instant::now() + Duration::from_secs(10),
        "the next reads of a worker its sink holds not ready were not brought forward",
        || sink.probes.lock().len() >= 3,
    )
    .await;
    assert!(
        sink.probes.lock().iter().all(|(_, passed, _, _)| *passed),
        "every read passed"
    );
    assert_eq!(
        worker.status(),
        status_before,
        "the status is the sink's to write"
    );

    manager.shutdown().await;
}

#[test]
fn the_registry_answers_the_status_that_stands_not_the_one_at_the_launch() {
    let registry = Arc::new(WorkerRegistry::new());
    let worker = make_worker("http://w:1", 2, 3);
    let worker_id = registry.register(worker.clone()).unwrap();
    worker.set_status(WorkerStatus::Ready);
    let launched = worker.status();
    registry.transition_status(&worker_id, WorkerStatus::NotReady);

    let answer = registry.probe_outcome(&worker_id, true, worker.revision(), launched);

    assert_eq!(answer, ProbeAnswer::Stood(WorkerStatus::NotReady));
}

struct PromotingSink {
    old: WorkerStatus,
    new: WorkerStatus,
}

impl HealthSink for PromotingSink {
    fn probe_outcome(
        &self,
        _worker_id: &WorkerId,
        _passed: bool,
        _revision: u64,
        launched: WorkerStatus,
    ) -> ProbeAnswer {
        ProbeAnswer::Stood(launched)
    }

    fn connected(
        &self,
        _worker_id: &WorkerId,
        _revision: u64,
    ) -> Option<(WorkerStatus, WorkerStatus)> {
        Some((self.old, self.new))
    }
}

#[test]
fn a_promoted_workers_next_check_follows_the_status_it_took() {
    let registry = Arc::new(WorkerRegistry::new());
    let sink = PromotingSink {
        old: WorkerStatus::Draining,
        new: WorkerStatus::Ready,
    };
    let worker = probed_worker("ipc:///tmp/promoted.ipc", ConnectionMode::Zmq);
    let worker_id = registry.register(worker.clone()).unwrap();
    let mut next_check = DeadlineSchedule::new();
    let before = tokio::time::Instant::now();

    let (promoted_id, _) = apply_connect_signal(
        &registry,
        &sink,
        WorkerConnected {
            url: worker.url().to_string(),
            revision: worker.revision(),
        },
        &mut next_check,
        &test_config(),
    )
    .expect("the sink answered a promotion");

    assert!(promoted_id == worker_id);
    let due = next_check
        .get(&worker_id)
        .expect("a ready worker holds a deadline");
    assert!(
        *due >= before + Duration::from_secs(3600),
        "an interval out, not at once"
    );
}

#[tokio::test]
async fn a_loop_started_behind_another_is_signalled_once_the_first_ends() {
    let registry = Arc::new(WorkerRegistry::new());
    let worker = unprobed_worker("http://unprobed:1");
    let worker_id = registry.register(worker.clone()).unwrap();
    let signal = || {
        registry
            .connect_signal_sender()
            .send(WorkerSignal::Connected(WorkerConnected {
                url: worker.url().to_string(),
                revision: worker.revision(),
            }))
            .expect("the channel has its receiver");
    };
    let first_sink = Arc::new(RecordingSink::answering(ProbeAnswer::Stale));
    let second_sink = Arc::new(RecordingSink::answering(ProbeAnswer::Stale));
    let first =
        WorkerManager::start_with_sink(registry.clone(), first_sink.clone(), test_config(), None);
    let _second =
        WorkerManager::start_with_sink(registry.clone(), second_sink.clone(), test_config(), None);

    signal();
    let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
    wait_until(deadline, "the first loop reads the signal", || {
        first_sink.connects.lock().len() == 1
    })
    .await;
    assert!(second_sink.connects.lock().is_empty());

    drop(first);
    signal();
    let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
    wait_until(deadline, "the second loop reads the signal", || {
        second_sink.connects.lock().len() == 1
    })
    .await;
    assert_eq!(
        *second_sink.connects.lock(),
        vec![(worker_id, worker.revision())]
    );
    assert_eq!(
        first_sink.connects.lock().len(),
        1,
        "the first read no more"
    );
}

#[tokio::test]
async fn the_collector_tells_its_sink_each_move_of_a_workers_liveness() {
    use crate::runtime::StallReason;

    let registry = Arc::new(WorkerRegistry::new());
    let build = |url: &str| -> Arc<dyn Worker> {
        Arc::new(
            BasicWorkerBuilder::new(url)
                .worker_type(WorkerType::Regular)
                .health_config(HealthCheckConfig {
                    disable_health_check: true,
                    ..HealthCheckConfig::default()
                })
                .connect_signal_tx(registry.connect_signal_sender())
                .build(),
        )
    };
    let told = |sink: &RecordingSink, count: usize| sink.liveness.lock().len() == count;
    let deadline = || tokio::time::Instant::now() + Duration::from_secs(5);
    let moved = build("http://moved:1");
    let quiet = build("http://quiet:1");
    let moved_id = registry.register(moved.clone()).unwrap();
    let quiet_id = registry.register(quiet.clone()).unwrap();
    let sink = Arc::new(RecordingSink::answering(ProbeAnswer::Stale));
    let _manager =
        WorkerManager::start_with_sink(registry.clone(), sink.clone(), test_config(), None);

    wait_until(deadline(), "the start tells every worker", || {
        told(&sink, 2)
    })
    .await;
    let at_start = sink.liveness.lock().clone();
    assert!(at_start.contains(&(moved_id.clone(), moved.revision())));
    assert!(at_start.contains(&(quiet_id, quiet.revision())));

    assert!(moved.set_stall(Some(StallReason::Unreachable)));
    wait_until(deadline(), "the move is told", || told(&sink, 3)).await;
    assert_eq!(
        sink.liveness.lock()[2],
        (moved_id.clone(), moved.revision())
    );

    assert!(moved.set_stall(None));
    assert!(moved.set_stall(Some(StallReason::Wedged)));
    wait_until(deadline(), "the two moves are told", || told(&sink, 4)).await;
    tokio::time::sleep(Duration::from_millis(50)).await;
    assert!(told(&sink, 4), "one signal waited for the two moves");

    assert!(!moved.set_stall(Some(StallReason::Wedged)));
    tokio::time::sleep(Duration::from_millis(50)).await;
    assert!(told(&sink, 4));

    let replacement = build("http://moved:1");
    assert!(registry.replace(&moved_id, replacement.clone()));
    wait_until(deadline(), "the replacement is told", || told(&sink, 5)).await;
    assert_eq!(
        sink.liveness.lock()[4],
        (moved_id.clone(), replacement.revision())
    );
    assert_eq!(replacement.stall_reason(), Some(StallReason::Wedged));

    registry.register(build("http://new:1")).unwrap();
    registry
        .connect_signal_sender()
        .send(WorkerSignal::LivenessMoved {
            url: "http://gone:1".to_string(),
        })
        .expect("the channel has its receiver");
    tokio::time::sleep(Duration::from_millis(50)).await;
    assert!(told(&sink, 5));
}

#[derive(Default)]
struct WakeCount(AtomicUsize);

impl std::task::Wake for WakeCount {
    fn wake(self: Arc<Self>) {
        self.0.fetch_add(1, Ordering::Relaxed);
    }
}

async fn a_loop_with_held_probes(
    workers: usize,
    gone: usize,
    check_interval_secs: u64,
) -> (
    Pin<Box<impl Future<Output = ()>>>,
    Vec<tokio::net::TcpListener>,
) {
    let registry = Arc::new(WorkerRegistry::new());
    let mut next_check = DeadlineSchedule::new();
    let mut listeners = Vec::new();
    for index in 0..workers {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("a loopback listener");
        let url = format!("http://{}", listener.local_addr().expect("its address"));
        let worker: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new(url)
                .worker_type(WorkerType::Regular)
                .health_config(HealthCheckConfig {
                    timeout_secs: 60,
                    check_interval_secs,
                    ..HealthCheckConfig::default()
                })
                .build(),
        );
        let worker_id = registry.register(worker).expect("a worker");
        next_check.insert(worker_id.clone(), tokio::time::Instant::now());
        if index < gone {
            registry.remove(&worker_id);
        }
        listeners.push(listener);
    }
    let sink: Arc<dyn HealthSink> = Arc::new(RecordingSink::answering(ProbeAnswer::Stood(
        WorkerStatus::Pending,
    )));
    let health_loop = Box::pin(run_health_loop(
        registry.clone(),
        sink,
        registry.subscribe_events(),
        HeldSignals::take(&registry),
        next_check,
        test_config(),
        None,
        Arc::new(Notify::new()),
    ));
    (health_loop, listeners)
}

async fn a_loop_with_held_probes_rests(workers: usize, check_interval_secs: u64) -> bool {
    let (mut health_loop, _listeners) =
        a_loop_with_held_probes(workers, 0, check_interval_secs).await;
    tokio::select! {
        () = &mut health_loop => panic!("the loop ended"),
        () = tokio::time::sleep(Duration::from_millis(1100)) => {}
    }

    let wakes = Arc::new(WakeCount::default());
    let waker = std::task::Waker::from(Arc::clone(&wakes));
    let bound = tokio::time::Instant::now() + Duration::from_secs(10);
    while tokio::time::Instant::now() < bound {
        let before = wakes.0.load(Ordering::Relaxed);
        let polled = Future::poll(
            health_loop.as_mut(),
            &mut std::task::Context::from_waker(&waker),
        );
        assert!(polled.is_pending());
        tokio::task::yield_now().await;
        if wakes.0.load(Ordering::Relaxed) == before {
            return true;
        }
    }
    false
}

#[tokio::test]
async fn the_loop_waits_while_a_probe_outlasts_its_interval() {
    assert!(a_loop_with_held_probes_rests(1, 1).await);
}

#[tokio::test]
async fn the_loop_waits_while_every_probe_slot_is_taken() {
    let workers = MAX_CONCURRENT_HEALTH_PROBES + 1;
    assert!(a_loop_with_held_probes_rests(workers, 3600).await);
}

#[tokio::test]
async fn the_loop_turns_at_once_for_a_due_worker_beside_a_free_slot() {
    let workers = MAX_CONCURRENT_HEALTH_PROBES + 1;
    let (mut health_loop, listeners) = a_loop_with_held_probes(workers, 1, 3600).await;
    let left_out = listeners.last().expect("a listener");
    let probed = tokio::select! {
        () = &mut health_loop => panic!("the loop ended"),
        probed = tokio::time::timeout(Duration::from_secs(30), left_out.accept()) => probed,
    };
    assert!(probed.is_ok(), "the worker left out was not probed");
}

struct GatedJobs {
    slots: tokio::sync::Semaphore,
    refresh_waits: AtomicBool,
    asked: AtomicUsize,
    removed: parking_lot::Mutex<Vec<String>>,
    refreshed: parking_lot::Mutex<Vec<String>>,
}

impl Default for GatedJobs {
    fn default() -> Self {
        Self {
            slots: tokio::sync::Semaphore::new(0),
            refresh_waits: AtomicBool::new(false),
            asked: AtomicUsize::new(0),
            removed: parking_lot::Mutex::new(Vec::new()),
            refreshed: parking_lot::Mutex::new(Vec::new()),
        }
    }
}

impl GatedJobs {
    async fn slot(&self) {
        self.slots
            .acquire()
            .await
            .expect("the line is never closed")
            .forget();
    }

    fn open(&self) {
        self.slots.add_permits(1 << 16);
    }
}

#[async_trait]
impl WorkerJobs for GatedJobs {
    async fn refresh_worker_labels(
        &self,
        url: String,
        _asker: WorkerJobAsker,
    ) -> Result<bool, String> {
        if self.refresh_waits.load(Ordering::SeqCst) {
            self.slot().await;
        }
        self.refreshed.lock().push(url);
        Ok(true)
    }

    async fn add_worker(
        &self,
        _spec: WorkerSpec,
        _mode: WorkerRegistrationMode,
        _asker: WorkerJobAsker,
    ) -> Result<bool, String> {
        Ok(true)
    }

    async fn remove_workers_at(
        &self,
        url: String,
        _guards: Vec<(WorkerId, u64)>,
        _asker: WorkerJobAsker,
    ) -> Result<(), String> {
        self.asked.fetch_add(1, Ordering::SeqCst);
        self.slot().await;
        self.removed.lock().push(url);
        Ok(())
    }

    fn job_in_flight(&self, _url: &str) -> bool {
        false
    }
}

#[tokio::test]
async fn a_removal_the_queue_has_no_slot_for_waits_its_turn_and_holds_no_probe() {
    let failing = Arc::new(AtomicBool::new(false));
    let serving = Arc::new(AtomicBool::new(true));
    let failing_hits = Arc::new(AtomicUsize::new(0));
    let late_hits = Arc::new(AtomicUsize::new(0));
    let failing_url = start_health_stub(failing, failing_hits).await;
    let late_url = start_health_stub(serving, late_hits.clone()).await;
    let registry = Arc::new(WorkerRegistry::new());
    let jobs = Arc::new(GatedJobs::default());
    let mut manager = WorkerManager::maybe_start(
        registry.clone(),
        config_removing(UnhealthyRemovalScope::AllLocal),
        Some(jobs.clone() as Arc<dyn WorkerJobs>),
        true,
        false,
    )
    .expect("health checks on: the manager runs");

    let failed = probed_worker_with(&failing_url, ConnectionMode::Http, 1, 1);
    failed.set_status(WorkerStatus::Ready);
    registry.register(failed.clone()).unwrap();
    wait_until(
        tokio::time::Instant::now() + Duration::from_secs(15),
        "the failing worker's removal was not asked of the queue",
        || jobs.asked.load(Ordering::SeqCst) > 0,
    )
    .await;

    registry
        .register(probed_worker_with(&late_url, ConnectionMode::Http, 1, 1))
        .unwrap();
    wait_until(
        tokio::time::Instant::now() + Duration::from_secs(10),
        "a worker registered behind a removal without a slot was not probed",
        || late_hits.load(Ordering::SeqCst) > 0,
    )
    .await;
    assert!(
        jobs.removed.lock().is_empty(),
        "the queue took no removal yet"
    );

    jobs.open();
    wait_until(
        tokio::time::Instant::now() + Duration::from_secs(10),
        "the waiting removal was not handed over once the queue took it",
        || !jobs.removed.lock().is_empty(),
    )
    .await;
    assert!(
        jobs.removed
            .lock()
            .iter()
            .all(|url| url == failed.base_url()),
        "every removal names the failed worker's address"
    );

    tokio::time::timeout(Duration::from_secs(5), manager.shutdown())
        .await
        .expect("the shutdown ends while nothing waits");
}

#[tokio::test]
async fn the_shutdown_ends_while_the_queue_has_no_slot_for_a_removal() {
    let failing_url = start_health_stub(
        Arc::new(AtomicBool::new(false)),
        Arc::new(AtomicUsize::new(0)),
    )
    .await;
    let registry = Arc::new(WorkerRegistry::new());
    let jobs = Arc::new(GatedJobs::default());
    let mut manager = WorkerManager::maybe_start(
        registry.clone(),
        config_removing(UnhealthyRemovalScope::AllLocal),
        Some(jobs.clone() as Arc<dyn WorkerJobs>),
        true,
        false,
    )
    .expect("health checks on: the manager runs");

    let failed = probed_worker_with(&failing_url, ConnectionMode::Http, 1, 1);
    failed.set_status(WorkerStatus::Ready);
    let failed_url = failed.base_url().to_string();
    registry.register(failed).unwrap();
    wait_until(
        tokio::time::Instant::now() + Duration::from_secs(15),
        "the failing worker's removal was not asked of the queue",
        || jobs.asked.load(Ordering::SeqCst) > 0,
    )
    .await;

    tokio::time::timeout(Duration::from_secs(5), manager.shutdown())
        .await
        .expect("the shutdown ends while the queue has no slot");
    assert!(jobs.removed.lock().is_empty(), "the queue took no removal");

    jobs.open();
    wait_until(
        tokio::time::Instant::now() + Duration::from_secs(10),
        "the removal that waited at the end of the loop was not handed over",
        || !jobs.removed.lock().is_empty(),
    )
    .await;
    assert_eq!(
        *jobs.removed.lock(),
        [failed_url],
        "one removal, of the failed worker"
    );
}

#[tokio::test]
async fn a_hand_over_without_a_slot_keeps_its_place_in_the_line() {
    let jobs = Arc::new(GatedJobs::default());
    jobs.refresh_waits.store(true, Ordering::SeqCst);
    let wrapper = LoopJobs::new(jobs.clone() as Arc<dyn WorkerJobs>);

    wrapper
        .remove_workers_at(
            "http://first:8000".to_string(),
            Vec::new(),
            WorkerJobAsker::Health,
        )
        .await
        .expect("a removal that waits is no error");
    assert_eq!(
        wrapper
            .refresh_worker_labels("http://second:8000".to_string(), WorkerJobAsker::Health)
            .await,
        Ok(true)
    );
    wrapper
        .remove_workers_at(
            "http://third:8000".to_string(),
            Vec::new(),
            WorkerJobAsker::Health,
        )
        .await
        .expect("a removal that waits is no error");
    assert_eq!(jobs.asked.load(Ordering::SeqCst), 2);
    assert_eq!(
        wrapper.waiting.lock().len(),
        3,
        "all three wait in the line"
    );
    assert!(jobs.removed.lock().is_empty());
    assert!(jobs.refreshed.lock().is_empty());

    jobs.slots.add_permits(1);
    wrapper.next_handed().await;
    assert_eq!(*jobs.removed.lock(), ["http://first:8000"]);
    assert!(jobs.refreshed.lock().is_empty(), "the refresh came second");

    jobs.slots.add_permits(1);
    wrapper.next_handed().await;
    assert_eq!(*jobs.refreshed.lock(), ["http://second:8000"]);
    assert_eq!(jobs.removed.lock().len(), 1, "the third still waits");

    wrapper.wait_out();
    assert!(
        wrapper.waiting.lock().is_empty(),
        "the task took what waited"
    );
    jobs.slots.add_permits(1);
    for _ in 0..64 {
        if jobs.removed.lock().len() == 2 {
            break;
        }
        tokio::task::yield_now().await;
    }
    assert_eq!(
        *jobs.removed.lock(),
        ["http://first:8000", "http://third:8000"]
    );
    assert_eq!(
        jobs.asked.load(Ordering::SeqCst),
        2,
        "each removal was asked once"
    );
}

impl DeadlineSchedule {
    fn get(&self, worker_id: &WorkerId) -> Option<&tokio::time::Instant> {
        self.deadlines.get(worker_id)
    }

    fn is_empty(&self) -> bool {
        self.deadlines.is_empty()
    }

    fn keys(&self) -> impl Iterator<Item = &WorkerId> {
        self.deadlines.keys()
    }
}

impl<const N: usize> From<[(WorkerId, tokio::time::Instant); N]> for DeadlineSchedule {
    fn from(entries: [(WorkerId, tokio::time::Instant); N]) -> Self {
        let mut schedule = Self::new();
        for (worker_id, deadline) in entries {
            schedule.insert(worker_id, deadline);
        }
        schedule
    }
}

impl std::ops::Index<&WorkerId> for DeadlineSchedule {
    type Output = tokio::time::Instant;

    fn index(&self, worker_id: &WorkerId) -> &Self::Output {
        &self.deadlines[worker_id]
    }
}

fn count_schedule_visits<T>(f: impl FnOnce() -> T) -> (T, usize) {
    let before = SCHEDULE_VISITS.with(std::cell::Cell::get);
    let out = f();
    let after = SCHEDULE_VISITS.with(std::cell::Cell::get);
    (out, after - before)
}

#[tokio::test(start_paused = true)]
async fn health_schedule_due_and_sleep_do_not_scan_whole_fleet() {
    let config = test_config();
    let default_interval = Duration::from_secs(config.default_check_interval_secs);
    let mut counts = Vec::new();

    for fleet_size in [8usize, 64, 512] {
        let registry = Arc::new(WorkerRegistry::new());
        let mut next_check = DeadlineSchedule::new();
        let now = tokio::time::Instant::now();
        let mut ids = Vec::with_capacity(fleet_size);
        for index in 0..fleet_size {
            let worker: Arc<dyn Worker> = Arc::new(
                BasicWorkerBuilder::new(format!("http://127.0.0.1:{}", 30_000 + index))
                    .worker_type(WorkerType::Regular)
                    .build(),
            );
            worker.set_status(WorkerStatus::Ready);
            let id = registry.register(worker).expect("worker registers");
            next_check.insert(
                id.clone(),
                now + Duration::from_secs(30) + Duration::from_millis(index as u64),
            );
            ids.push(id);
        }

        let joining: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new(format!("http://127.0.0.1:{}", 40_000 + fleet_size))
                .worker_type(WorkerType::Regular)
                .build(),
        );
        let joining_id = registry.register(Arc::clone(&joining)).expect("join");
        assert!(apply_registry_event(
            Ok(WorkerEvent::Registered {
                worker_id: joining_id.clone(),
                worker: Arc::clone(&joining),
            }),
            &registry,
            &mut next_check,
            &mut HashMap::new(),
            &mut LivenessProbeGates::default(),
            &config,
        )
        .is_continue());

        let mut in_flight = HashSet::new();
        let mut probes = FuturesUnordered::new();
        let (_, join_due_visits) = count_schedule_visits(|| {
            queue_due_probes(
                &registry,
                None,
                &config,
                &mut next_check,
                &mut in_flight,
                &mut probes,
                now,
            )
        });
        assert_eq!(in_flight.len(), 1);
        let (_, join_sleep_free) = count_schedule_visits(|| {
            next_check.next_sleep_until(now, &in_flight, true, default_interval)
        });
        let (_, join_sleep_full) = count_schedule_visits(|| {
            next_check.next_sleep_until(now, &in_flight, false, default_interval)
        });

        in_flight.remove(&joining_id);
        drop(probes);
        let removed = registry.remove(&joining_id).expect("leave");
        assert!(apply_registry_event(
            Ok(WorkerEvent::Removed {
                worker_id: joining_id,
                worker: removed,
            }),
            &registry,
            &mut next_check,
            &mut HashMap::new(),
            &mut LivenessProbeGates::default(),
            &config,
        )
        .is_continue());

        let mut probes = FuturesUnordered::new();
        let (_, leave_due_visits) = count_schedule_visits(|| {
            queue_due_probes(
                &registry,
                None,
                &config,
                &mut next_check,
                &mut in_flight,
                &mut probes,
                now,
            )
        });
        let (_, leave_sleep_visits) = count_schedule_visits(|| {
            next_check.next_sleep_until(now, &in_flight, true, default_interval)
        });

        let future_deadline = now + Duration::from_secs(60);
        next_check.insert(ids[fleet_size - 1].clone(), future_deadline);
        let backlog_now = now + Duration::from_secs(31);
        let backlog_in_flight: HashSet<WorkerId> = ids[..3].iter().cloned().collect();
        let (backlog_due, backlog_due_visits) =
            count_schedule_visits(|| next_check.take_due(backlog_now, &backlog_in_flight, 4));
        assert_eq!(backlog_due, ids[3..7].to_vec());
        let (backlog_wake, backlog_sleep_full) = count_schedule_visits(|| {
            next_check.next_sleep_until(backlog_now, &backlog_in_flight, false, default_interval)
        });
        assert_eq!(backlog_wake, future_deadline);

        counts.push((
            join_due_visits,
            join_sleep_free,
            join_sleep_full,
            leave_due_visits,
            leave_sleep_visits,
            backlog_due_visits,
            backlog_sleep_full,
        ));
    }

    assert_eq!(
        counts[1], counts[0],
        "visit counts grew between 8 and 64 workers"
    );
    assert_eq!(
        counts[2], counts[0],
        "visit counts grew between 8 and 512 workers"
    );
    assert_eq!(counts[2], (1, 1, 1, 0, 1, 7, 1));
}

#[tokio::test(start_paused = true)]
async fn deadline_schedule_handles_ties_in_flight_full_slots_and_bring_forward() {
    let now = tokio::time::Instant::now();
    let default_interval = Duration::from_secs(60);
    let a = WorkerId::from_string("w-a".to_string());
    let b = WorkerId::from_string("w-b".to_string());
    let c = WorkerId::from_string("w-c".to_string());

    let mut schedule = DeadlineSchedule::new();
    schedule.insert(a.clone(), now);
    schedule.insert(b.clone(), now);
    schedule.insert(c.clone(), now + Duration::from_secs(15));

    let in_flight = HashSet::from([a.clone()]);
    assert_eq!(
        schedule.next_sleep_until(now, &in_flight, true, default_interval),
        now
    );
    assert!(schedule.take_due(now, &in_flight, 0).is_empty());
    assert_eq!(schedule.take_due(now, &in_flight, 1), vec![b.clone()]);
    assert_eq!(schedule.take_due(now, &in_flight, 4), vec![b.clone()]);

    assert_eq!(
        schedule.next_sleep_until(now, &in_flight, false, default_interval),
        now + Duration::from_secs(15)
    );

    schedule.remove(&b);
    assert_eq!(schedule.get(&a), Some(&now), "the other tied entry stays");
    assert_eq!(
        schedule.take_due(now, &HashSet::new(), 4),
        vec![a.clone()],
        "the other tied entry is still due"
    );
    assert_eq!(
        schedule.next_sleep_until(now, &in_flight, true, default_interval),
        now + Duration::from_secs(15)
    );

    schedule.bring_forward(c.clone(), now + Duration::from_secs(20));
    assert_eq!(schedule[&c], now + Duration::from_secs(15));
    schedule.bring_forward(c.clone(), now + Duration::from_secs(5));
    assert_eq!(schedule[&c], now + Duration::from_secs(5));

    schedule.remove(&c);
    assert_eq!(
        schedule.next_sleep_until(now, &in_flight, false, default_interval),
        now + default_interval
    );
}

#[tokio::test(start_paused = true)]
async fn lagged_registry_event_clears_stale_schedule_and_rebuilds() {
    let registry = Arc::new(WorkerRegistry::new());
    let pending = registered_at(&registry, "http://pending:1", WorkerStatus::Pending, 7);
    let ready = registered_at(&registry, "http://ready:1", WorkerStatus::Ready, 7);
    let stale = WorkerId::from_string("stale-worker".to_string());

    let now = tokio::time::Instant::now();
    let mut next_check = DeadlineSchedule::from([(stale.clone(), now), (ready.clone(), now)]);

    assert!(apply_registry_event(
        Err(broadcast::error::RecvError::Lagged(4)),
        &registry,
        &mut next_check,
        &mut HashMap::new(),
        &mut LivenessProbeGates::default(),
        &test_config(),
    )
    .is_continue());

    assert!(!next_check.contains_key(&stale));
    assert_eq!(
        next_check.take_due(now, &HashSet::new(), 4),
        vec![pending.clone()]
    );
    assert_eq!(
        next_check.next_sleep_until(
            now,
            &HashSet::from([pending.clone()]),
            true,
            Duration::from_secs(60)
        ),
        now + Duration::from_secs(7)
    );
    assert_eq!(
        next_check,
        DeadlineSchedule::from([(pending, now), (ready, now + Duration::from_secs(7))])
    );
}

#[tokio::test(start_paused = true)]
async fn a_default_health_config_not_ready_worker_recovers_after_five_seconds() {
    let registry = Arc::new(WorkerRegistry::new());
    let worker: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("grpc://recovering:1")
            .connection_mode(ConnectionMode::Grpc)
            .engine_connection(ScriptedAnswers::answering_health(Ok(HealthAnswer {
                healthy: true,
                message: String::new(),
            })))
            .health_config(HealthCheckConfig::default())
            .build(),
    );
    worker.set_status(WorkerStatus::NotReady);
    registry.register(worker.clone()).unwrap();
    let mut manager = WorkerManager::start(registry, test_config(), None);

    tokio::time::sleep(Duration::from_secs(61)).await;
    assert_eq!(
        worker.status(),
        WorkerStatus::NotReady,
        "first passing probe is short of success_threshold"
    );

    tokio::time::sleep(Duration::from_secs(3)).await;
    assert_eq!(
        worker.status(),
        WorkerStatus::NotReady,
        "second probe has not fired before the 5 s default timeout"
    );

    tokio::time::sleep(Duration::from_secs(2)).await;
    assert_eq!(
        worker.status(),
        WorkerStatus::Ready,
        "second recovery probe promotes the worker after the 5 s default timeout"
    );
    manager.shutdown().await;
}

#[tokio::test]
async fn ready_http_worker_http2_downgrade_without_not_ready_triggers_label_refresh() {
    use std::sync::atomic::{AtomicBool, Ordering};

    use axum::{
        extract::Request,
        http::{header::AUTHORIZATION, StatusCode, Version},
        response::IntoResponse,
        Router,
    };
    use tokio::{
        io::{AsyncReadExt as _, AsyncWriteExt as _},
        net::TcpListener,
        task::JoinSet,
    };

    use crate::{
        connection::http_client::{WorkerHttpClientCache, WorkerHttpClientSettings},
        worker::HttpPoolConfig,
    };

    struct Http2RevalidatingSink {
        registry: Arc<WorkerRegistry>,
        clients: Arc<WorkerHttpClientCache>,
    }

    impl HealthSink for Http2RevalidatingSink {
        fn probe_outcome(
            &self,
            worker_id: &WorkerId,
            passed: bool,
            revision: u64,
            launched: WorkerStatus,
        ) -> ProbeAnswer {
            self.registry
                .probe_outcome(worker_id, passed, revision, launched)
        }

        fn connected(
            &self,
            worker_id: &WorkerId,
            revision: u64,
        ) -> Option<(WorkerStatus, WorkerStatus)> {
            self.registry.connected(worker_id, revision)
        }

        fn http2_probe_client(&self, _worker_id: &WorkerId) -> Option<Arc<LazyHttpClient>> {
            self.clients
                .slot(&HttpPoolConfig::default(), true)
                .ok()
                .map(Arc::new)
        }
    }

    const KEY: &str = "probe-bearer-key";
    let accept_http2 = Arc::new(AtomicBool::new(true));
    let saw_h2_auth = Arc::new(AtomicBool::new(false));
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let url = format!("http://{}", listener.local_addr().expect("addr"));
    let mut servers = JoinSet::new();
    servers.spawn({
        let accept_http2 = Arc::clone(&accept_http2);
        let saw_h2_auth = Arc::clone(&saw_h2_auth);
        async move {
            let expected = format!("Bearer {KEY}");
            let routes = Router::new().fallback(move |request: Request| {
                let accept_http2 = Arc::clone(&accept_http2);
                let saw_h2_auth = Arc::clone(&saw_h2_auth);
                let expected = expected.clone();
                async move {
                    let authorized = request
                        .headers()
                        .get(AUTHORIZATION)
                        .and_then(|value| value.to_str().ok())
                        == Some(expected.as_str());
                    if !authorized {
                        return StatusCode::UNAUTHORIZED.into_response();
                    }
                    if request.version() == Version::HTTP_2 {
                        saw_h2_auth.store(true, Ordering::Release);
                        if !accept_http2.load(Ordering::Acquire) {
                            return StatusCode::HTTP_VERSION_NOT_SUPPORTED.into_response();
                        }
                    }
                    StatusCode::OK.into_response()
                }
            });
            let _ = axum::serve(listener, routes).await;
        }
    });

    let clients = Arc::new(WorkerHttpClientCache::new(WorkerHttpClientSettings {
        client_identity: None,
        ca_certificates: Vec::new(),
        upstream_http2: false,
        request_timeout_secs: 5,
        pool_idle_timeout_secs: 30,
    }));
    let h1_slot = Arc::new(clients.slot(&HttpPoolConfig::default(), false).expect("h1"));
    let registry = Arc::new(WorkerRegistry::new());
    let worker: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new(&url)
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Http)
            .api_key(KEY)
            .http_client_slot(h1_slot)
            .http2(false)
            .health_config(HealthCheckConfig {
                timeout_secs: 2,
                check_interval_secs: 1,
                success_threshold: 1,
                failure_threshold: 3,
                disable_health_check: false,
                ..HealthCheckConfig::default()
            })
            .build(),
    );
    worker.set_status(WorkerStatus::Ready);
    let worker_id = registry.register(Arc::clone(&worker)).expect("register");

    let sink: Arc<dyn HealthSink> = Arc::new(Http2RevalidatingSink {
        registry: Arc::clone(&registry),
        clients: Arc::clone(&clients),
    });
    let queue = RecordedQueue::default();
    let run_one_probe = |worker_id: &WorkerId| {
        let registry = Arc::clone(&registry);
        let sink = Arc::clone(&sink);
        let worker_id = worker_id.clone();
        async move {
            let now = tokio::time::Instant::now();
            let mut next_check = DeadlineSchedule::from([(worker_id, now)]);
            let mut in_flight = HashSet::new();
            let mut probes: ProbeFutures = FuturesUnordered::new();
            let removals = queue_due_probes(
                &registry,
                Some(&sink),
                &test_config(),
                &mut next_check,
                &mut in_flight,
                &mut probes,
                now,
            );
            assert!(removals.is_empty());
            probes.next().await.expect("probe completion")
        }
    };

    let completion = run_one_probe(&worker_id).await;
    assert!(completion.probe_result.is_ok());
    assert!(!completion.http2_downgraded);
    assert!(saw_h2_auth.load(Ordering::Acquire));
    let answer =
        apply_probe_completion(&registry, sink.as_ref(), completion, None, Some(&queue)).await;
    assert_eq!(answer, ProbeAnswer::Stood(WorkerStatus::Ready));
    assert!(queue.get_status(&url).is_none());

    accept_http2.store(false, Ordering::Release);
    let completion = run_one_probe(&worker_id).await;
    assert!(completion.probe_result.is_ok());
    assert!(completion.http2_downgraded);
    let answer =
        apply_probe_completion(&registry, sink.as_ref(), completion, None, Some(&queue)).await;
    assert_eq!(answer, ProbeAnswer::Stood(WorkerStatus::Ready));
    assert_eq!(worker.status(), WorkerStatus::Ready);
    assert!(matches!(
        queue.get_status(&url),
        Some(HeldJob {
            job_type: "RefreshWorkerLabels",
            asker: Some(WorkerJobAsker::Health),
        })
    ));

    let eof_listener = TcpListener::bind("127.0.0.1:0").await.expect("bind eof");
    let eof_url = format!("http://{}", eof_listener.local_addr().expect("eof addr"));
    servers.spawn(async move {
        let mut callers = JoinSet::new();
        while let Ok((mut stream, _)) = eof_listener.accept().await {
            callers.spawn(async move {
                let mut head = [0_u8; 256];
                let Ok(read) = stream.read(&mut head).await else {
                    return;
                };
                if read == 0 || head[..read].starts_with(b"PRI ") {
                    return;
                }
                let _ = stream
                    .write_all(b"HTTP/1.1 200 OK\r\ncontent-length: 0\r\nconnection: close\r\n\r\n")
                    .await;
            });
        }
    });
    let eof_slot = Arc::new(clients.slot(&HttpPoolConfig::default(), false).expect("h1"));
    let eof_worker: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new(&eof_url)
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Http)
            .http_client_slot(eof_slot)
            .http2(false)
            .health_config(HealthCheckConfig {
                timeout_secs: 2,
                check_interval_secs: 1,
                success_threshold: 1,
                failure_threshold: 3,
                disable_health_check: false,
                ..HealthCheckConfig::default()
            })
            .build(),
    );
    eof_worker.set_status(WorkerStatus::Ready);
    let eof_id = registry
        .register(Arc::clone(&eof_worker))
        .expect("register eof");

    let completion = run_one_probe(&eof_id).await;
    assert!(completion.probe_result.is_ok());
    assert!(completion.http2_downgraded);
    let answer =
        apply_probe_completion(&registry, sink.as_ref(), completion, None, Some(&queue)).await;
    assert_eq!(answer, ProbeAnswer::Stood(WorkerStatus::Ready));
    assert_eq!(eof_worker.status(), WorkerStatus::Ready);
    assert!(matches!(
        queue.get_status(&eof_url),
        Some(HeldJob {
            job_type: "RefreshWorkerLabels",
            asker: Some(WorkerJobAsker::Health),
        })
    ));

    servers.abort_all();
}

#[tokio::test]
async fn ready_http_worker_http2_grpc_refusal_triggers_label_refresh() {
    use std::sync::atomic::{AtomicU8, Ordering};

    use axum::{
        extract::Request,
        http::{header::CONTENT_TYPE, HeaderValue, StatusCode, Version},
        response::IntoResponse,
        Router,
    };
    use tokio::{net::TcpListener, sync::mpsc, task::JoinSet};

    use crate::{
        connection::http_client::{answers_grpc, WorkerHttpClientCache, WorkerHttpClientSettings},
        worker::HttpPoolConfig,
    };

    struct Http2ProbeSink {
        registry: Arc<WorkerRegistry>,
        clients: Arc<WorkerHttpClientCache>,
    }

    impl HealthSink for Http2ProbeSink {
        fn probe_outcome(
            &self,
            worker_id: &WorkerId,
            passed: bool,
            revision: u64,
            launched: WorkerStatus,
        ) -> ProbeAnswer {
            self.registry
                .probe_outcome(worker_id, passed, revision, launched)
        }

        fn connected(
            &self,
            worker_id: &WorkerId,
            revision: u64,
        ) -> Option<(WorkerStatus, WorkerStatus)> {
            self.registry.connected(worker_id, revision)
        }

        fn http2_probe_client(&self, _worker_id: &WorkerId) -> Option<Arc<LazyHttpClient>> {
            self.clients
                .slot(&HttpPoolConfig::default(), true)
                .ok()
                .map(Arc::new)
        }
    }

    let mode = Arc::new(AtomicU8::new(0));
    let (h2_resp_tx, mut h2_resp_rx) = mpsc::unbounded_channel();
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let url = format!("http://{}", listener.local_addr().expect("addr"));
    let mut servers = JoinSet::new();
    servers.spawn({
        let mode = Arc::clone(&mode);
        async move {
            let routes = Router::new().fallback(move |request: Request| {
                let mode = Arc::clone(&mode);
                let h2_resp_tx = h2_resp_tx.clone();
                async move {
                    let mut resp = StatusCode::OK.into_response();
                    if request.version() == Version::HTTP_2 {
                        match mode.load(Ordering::Acquire) {
                            0 => {
                                resp.headers_mut()
                                    .insert("grpc-status", HeaderValue::from_static("12"));
                            }
                            1 => {
                                resp.headers_mut().insert(
                                    CONTENT_TYPE,
                                    HeaderValue::from_static("application/grpc"),
                                );
                            }
                            _ => {
                                resp = StatusCode::UNSUPPORTED_MEDIA_TYPE.into_response();
                            }
                        }
                        let _ = h2_resp_tx.send((resp.status(), answers_grpc(resp.headers())));
                    }
                    resp
                }
            });
            let _ = axum::serve(listener, routes).await;
        }
    });

    let clients = Arc::new(WorkerHttpClientCache::new(WorkerHttpClientSettings {
        client_identity: None,
        ca_certificates: Vec::new(),
        upstream_http2: false,
        request_timeout_secs: 5,
        pool_idle_timeout_secs: 30,
    }));
    let h1_slot = Arc::new(clients.slot(&HttpPoolConfig::default(), false).expect("h1"));
    let registry = Arc::new(WorkerRegistry::new());
    let worker: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new(&url)
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Http)
            .http_client_slot(h1_slot)
            .http2(false)
            .health_config(HealthCheckConfig {
                timeout_secs: 2,
                check_interval_secs: 1,
                success_threshold: 1,
                failure_threshold: 3,
                disable_health_check: false,
                ..HealthCheckConfig::default()
            })
            .build(),
    );
    worker.set_status(WorkerStatus::Ready);
    let worker_id = registry.register(Arc::clone(&worker)).expect("register");
    let sink: Arc<dyn HealthSink> = Arc::new(Http2ProbeSink {
        registry: Arc::clone(&registry),
        clients: Arc::clone(&clients),
    });

    for (variant, label, expected_status, expected_grpc_headers) in [
        (0_u8, "200 with grpc-status: 12", StatusCode::OK, true),
        (1_u8, "200 with application/grpc", StatusCode::OK, true),
        (
            2_u8,
            "headerless 415",
            StatusCode::UNSUPPORTED_MEDIA_TYPE,
            false,
        ),
    ] {
        mode.store(variant, Ordering::Release);
        let queue = RecordedQueue::default();
        let now = tokio::time::Instant::now();
        let mut next_check = DeadlineSchedule::from([(worker_id.clone(), now)]);
        let mut in_flight = HashSet::new();
        let mut probes: ProbeFutures = FuturesUnordered::new();
        let removals = queue_due_probes(
            &registry,
            Some(&sink),
            &test_config(),
            &mut next_check,
            &mut in_flight,
            &mut probes,
            now,
        );
        assert!(removals.is_empty());
        let completion = probes.next().await.expect("probe completion");
        let (status, has_grpc_headers) = h2_resp_rx
            .try_recv()
            .unwrap_or_else(|err| panic!("{label} must hit the HTTP/2 handler: {err}"));
        assert_eq!(status, expected_status, "{label} HTTP/2 response status");
        assert_eq!(
            has_grpc_headers, expected_grpc_headers,
            "{label} HTTP/2 gRPC header classification"
        );
        assert!(
            h2_resp_rx.try_recv().is_err(),
            "{label} must issue exactly one HTTP/2 probe"
        );
        assert!(completion.probe_result.is_ok(), "{label}");
        assert!(
            completion.http2_downgraded,
            "HTTP/2 {label} must fail HTTP/2 revalidation"
        );
        let answer =
            apply_probe_completion(&registry, sink.as_ref(), completion, None, Some(&queue)).await;
        assert_eq!(answer, ProbeAnswer::Stood(WorkerStatus::Ready));
        assert_eq!(worker.status(), WorkerStatus::Ready);
        assert!(
            matches!(
                queue.get_status(&url),
                Some(HeldJob {
                    job_type: "RefreshWorkerLabels",
                    asker: Some(WorkerJobAsker::Health),
                })
            ),
            "{label} must queue RefreshWorkerLabels"
        );
    }

    servers.abort_all();
}

#[tokio::test]
async fn ready_http_worker_http2_503_and_timeout_do_not_trigger_label_refresh() {
    use std::sync::atomic::{AtomicU8, AtomicUsize, Ordering};

    use axum::{
        extract::Request,
        http::{StatusCode, Version},
        response::IntoResponse,
        Router,
    };
    use tokio::{net::TcpListener, task::JoinSet};

    use crate::{
        connection::http_client::{WorkerHttpClientCache, WorkerHttpClientSettings},
        worker::HttpPoolConfig,
    };

    struct Http2ProbeSink {
        registry: Arc<WorkerRegistry>,
        clients: Arc<WorkerHttpClientCache>,
    }

    impl HealthSink for Http2ProbeSink {
        fn probe_outcome(
            &self,
            worker_id: &WorkerId,
            passed: bool,
            revision: u64,
            launched: WorkerStatus,
        ) -> ProbeAnswer {
            self.registry
                .probe_outcome(worker_id, passed, revision, launched)
        }

        fn connected(
            &self,
            worker_id: &WorkerId,
            revision: u64,
        ) -> Option<(WorkerStatus, WorkerStatus)> {
            self.registry.connected(worker_id, revision)
        }

        fn http2_probe_client(&self, _worker_id: &WorkerId) -> Option<Arc<LazyHttpClient>> {
            self.clients
                .slot(&HttpPoolConfig::default(), true)
                .ok()
                .map(Arc::new)
        }
    }

    let mode = Arc::new(AtomicU8::new(0));
    let h2_hits = Arc::new(AtomicUsize::new(0));
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let url = format!("http://{}", listener.local_addr().expect("addr"));
    let mut servers = JoinSet::new();
    servers.spawn({
        let mode = Arc::clone(&mode);
        let h2_hits = Arc::clone(&h2_hits);
        async move {
            let routes = Router::new().fallback(move |request: Request| {
                let mode = Arc::clone(&mode);
                let h2_hits = Arc::clone(&h2_hits);
                async move {
                    if request.version() == Version::HTTP_2 {
                        h2_hits.fetch_add(1, Ordering::AcqRel);
                        match mode.load(Ordering::Acquire) {
                            0 => return StatusCode::SERVICE_UNAVAILABLE.into_response(),
                            _ => {
                                tokio::time::sleep(Duration::from_secs(2)).await;
                                return StatusCode::HTTP_VERSION_NOT_SUPPORTED.into_response();
                            }
                        }
                    }
                    StatusCode::OK.into_response()
                }
            });
            let _ = axum::serve(listener, routes).await;
        }
    });

    let clients = Arc::new(WorkerHttpClientCache::new(WorkerHttpClientSettings {
        client_identity: None,
        ca_certificates: Vec::new(),
        upstream_http2: false,
        request_timeout_secs: 5,
        pool_idle_timeout_secs: 30,
    }));
    let h1_slot = Arc::new(clients.slot(&HttpPoolConfig::default(), false).expect("h1"));
    let registry = Arc::new(WorkerRegistry::new());
    let worker: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new(&url)
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Http)
            .http_client_slot(h1_slot)
            .http2(false)
            .health_config(HealthCheckConfig {
                timeout_secs: 1,
                check_interval_secs: 1,
                success_threshold: 1,
                failure_threshold: 3,
                disable_health_check: false,
                ..HealthCheckConfig::default()
            })
            .build(),
    );
    worker.set_status(WorkerStatus::Ready);
    let worker_id = registry.register(Arc::clone(&worker)).expect("register");
    let sink: Arc<dyn HealthSink> = Arc::new(Http2ProbeSink {
        registry: Arc::clone(&registry),
        clients: Arc::clone(&clients),
    });

    for (idx, (variant, label)) in [(0_u8, "HTTP/2 503"), (1_u8, "HTTP/2 timeout")]
        .into_iter()
        .enumerate()
    {
        mode.store(variant, Ordering::Release);
        let queue = RecordedQueue::default();
        let now = tokio::time::Instant::now();
        let mut next_check = DeadlineSchedule::from([(worker_id.clone(), now)]);
        let mut in_flight = HashSet::new();
        let mut probes: ProbeFutures = FuturesUnordered::new();
        let removals = queue_due_probes(
            &registry,
            Some(&sink),
            &test_config(),
            &mut next_check,
            &mut in_flight,
            &mut probes,
            now,
        );
        assert!(removals.is_empty());
        let completion = probes.next().await.expect("probe completion");
        assert_eq!(
            h2_hits.load(Ordering::Acquire),
            idx + 1,
            "{label} must hit the HTTP/2 handler"
        );
        assert!(completion.probe_result.is_ok(), "{label}");
        assert!(
            !completion.http2_downgraded,
            "{label} must be inconclusive and not trigger a downgrade"
        );
        let answer =
            apply_probe_completion(&registry, sink.as_ref(), completion, None, Some(&queue)).await;
        assert_eq!(answer, ProbeAnswer::Stood(WorkerStatus::Ready));
        assert!(
            queue.get_status(&url).is_none(),
            "{label} must queue no label refresh"
        );
    }

    servers.abort_all();
}

#[tokio::test]
async fn stale_passing_probe_does_not_cancel_replacement_queued_transport_failure() {
    use std::{sync::mpsc, thread, time::Instant};

    use crate::runtime::StallReason;

    let stall = Duration::from_secs(1);
    let elapsed = Duration::from_millis(liveness::now_ms());
    thread::sleep((stall + Duration::from_millis(10)).saturating_sub(elapsed));

    let registry = Arc::new(WorkerRegistry::new());
    let old = make_worker("http://w-stale-probe-order:1", 1, 1);
    old.set_status(WorkerStatus::Ready);
    let worker_id = registry.register(old.clone()).unwrap();
    let old_rev = old.revision();
    let stale_probe = ProbeCompletion {
        worker_id: worker_id.clone(),
        worker: old.clone(),
        expected_revision: old_rev,
        launched_status: WorkerStatus::Ready,
        launched_at: tokio::time::Instant::now(),
        probe_result: Ok(()),
        probe_contact: liveness::contact_failure_seq(&old).map(|seq| (seq, liveness::now_ms())),
        http2_downgraded: false,
        needs_kv_refresh: false,
    };

    let replacement = make_worker("http://w-stale-probe-order:1", 1, 1);
    assert!(registry.replace(&worker_id, replacement.clone()));
    let rt = replacement.runtime_state().unwrap();

    let (locked_tx, locked_rx) = mpsc::channel();
    let (release_tx, release_rx) = mpsc::channel();
    let rt_hold = Arc::clone(&rt);
    let hold_thread = thread::spawn(move || {
        let _liveness = rt_hold.liveness_lock();
        locked_tx.send(()).unwrap();
        release_rx.recv().unwrap();
    });
    locked_rx.recv().unwrap();

    let repl_fail = Arc::clone(&replacement);
    let fail_thread = thread::spawn(move || {
        liveness::on_contact_failed(&repl_fail, "primary transport");
    });
    let deadline = Instant::now() + Duration::from_secs(2);
    while !rt.failure_queued_for_test() {
        assert!(
            Instant::now() < deadline,
            "timed out waiting for replacement transport failure to queue"
        );
        thread::yield_now();
    }

    let answer = apply_probe_completion(&registry, &*registry, stale_probe, None, None).await;
    assert_eq!(answer, ProbeAnswer::Stale);

    release_tx.send(()).unwrap();
    hold_thread.join().unwrap();
    fail_thread.join().unwrap();

    assert!(
        rt.transport_failure_pending(),
        "stale passing probe from retired worker must not advance epoch and cancel replacement's queued failure"
    );

    rt.set_last_contact_for_test(1);
    liveness::sweep_with(&replacement, stall, Duration::from_secs(3), Duration::ZERO);
    assert_eq!(
        replacement.stall_reason(),
        Some(StallReason::Unreachable),
        "idle sweep must still mark replacement Unreachable after its queued failure"
    );

    // A stale passing probe must also leave an active Unreachable veto intact.
    let stale_while_unreachable = ProbeCompletion {
        worker_id: worker_id.clone(),
        worker: old.clone(),
        expected_revision: old_rev,
        launched_status: WorkerStatus::Ready,
        launched_at: tokio::time::Instant::now(),
        probe_result: Ok(()),
        probe_contact: liveness::contact_failure_seq(&old).map(|seq| (seq, liveness::now_ms())),
        http2_downgraded: false,
        needs_kv_refresh: false,
    };
    assert_eq!(
        apply_probe_completion(&registry, &*registry, stale_while_unreachable, None, None).await,
        ProbeAnswer::Stale
    );
    assert_eq!(replacement.stall_reason(), Some(StallReason::Unreachable));
    assert!(rt.transport_failure_pending());

    // The replacement's own passing probe still clears Unreachable and pending failure.
    let live_probe = ProbeCompletion {
        worker_id: worker_id.clone(),
        worker: replacement.clone(),
        expected_revision: replacement.revision(),
        launched_status: WorkerStatus::Ready,
        launched_at: tokio::time::Instant::now(),
        probe_result: Ok(()),
        probe_contact: liveness::contact_failure_seq(&replacement)
            .map(|seq| (seq, liveness::now_ms())),
        http2_downgraded: false,
        needs_kv_refresh: false,
    };
    assert_ne!(
        apply_probe_completion(&registry, &*registry, live_probe, None, None).await,
        ProbeAnswer::Stale
    );
    assert_eq!(replacement.stall_reason(), None);
    assert!(!rt.transport_failure_pending());
}

#[tokio::test]
async fn passing_probe_does_not_erase_disconnect_queued_after_probe_succeeded() {
    use std::{sync::mpsc, thread, time::Instant};

    use crate::runtime::StallReason;

    let stall = liveness::budgets().stall;
    let elapsed = Duration::from_millis(liveness::now_ms());
    thread::sleep((stall + Duration::from_millis(10)).saturating_sub(elapsed));

    let registry = Arc::new(WorkerRegistry::new());
    let worker: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("grpc://w-probe-late-disconnect:1")
            .connection_mode(ConnectionMode::Grpc)
            .engine_connection(ScriptedAnswers::answering_health(Ok(HealthAnswer {
                healthy: true,
                message: String::new(),
            })))
            .health_config(cfg(1, 1))
            .build(),
    );
    worker.set_status(WorkerStatus::Ready);
    let worker_id = registry.register(worker.clone()).unwrap();
    let rt = worker.runtime_state().unwrap();
    let config = test_config();

    let run_one_probe = || {
        let mut next_check = DeadlineSchedule::new();
        let now = tokio::time::Instant::now();
        next_check.insert(worker_id.clone(), now);
        let mut in_flight = HashSet::new();
        let mut probes: ProbeFutures = FuturesUnordered::new();
        let removals = queue_due_probes(
            &registry,
            None,
            &config,
            &mut next_check,
            &mut in_flight,
            &mut probes,
            now,
        );
        assert!(removals.is_empty());
        probes
    };

    // Probe succeeds while worker is Ready, then waits on mutation lock behind a sweep while a disconnect queues.
    let mut probes = run_one_probe();
    let completion = probes.next().await.expect("probe completed");
    assert!(completion.probe_result.is_ok());

    let (held_tx, held_rx) = mpsc::channel();
    let (release_tx, release_rx) = mpsc::channel();
    let (reg_hold, w_hold, rt_hold) = (Arc::clone(&registry), Arc::clone(&worker), Arc::clone(&rt));
    let hold_thread = thread::spawn(move || {
        reg_hold.with_current_worker(&w_hold, || {
            let _liveness = rt_hold.liveness_lock();
            held_tx.send(()).unwrap();
            release_rx.recv().unwrap();
        });
    });
    held_rx.recv().unwrap();

    let base_refs = registry.mutation_lock_strong_count(&worker_id);
    let reg_apply = Arc::clone(&registry);
    let apply_handle = tokio::task::spawn_blocking(move || {
        tokio::runtime::Handle::current().block_on(apply_probe_completion(
            &reg_apply,
            &*reg_apply,
            completion,
            None,
            None,
        ))
    });
    let deadline = Instant::now() + Duration::from_secs(2);
    while registry.mutation_lock_strong_count(&worker_id) <= base_refs {
        assert!(
            Instant::now() < deadline,
            "timed out waiting for apply_probe_completion to block on mutation lock"
        );
        thread::yield_now();
    }

    let w_fail = Arc::clone(&worker);
    let fail_thread = thread::spawn(move || {
        liveness::on_contact_failed(&w_fail, "primary transport");
    });
    let deadline = Instant::now() + Duration::from_secs(2);
    while !rt.failure_queued_for_test() {
        assert!(
            Instant::now() < deadline,
            "timed out waiting for disconnect to queue behind sweep"
        );
        thread::yield_now();
    }

    release_tx.send(()).unwrap();
    hold_thread.join().unwrap();
    fail_thread.join().unwrap();
    let answer = apply_handle.await.unwrap();
    assert_ne!(answer, ProbeAnswer::Stale);

    assert!(
        rt.transport_failure_pending(),
        "passing probe captured before disconnect must not erase newer queued failure"
    );
    rt.set_last_contact_for_test(1);
    liveness::sweep_with(&worker, stall, Duration::from_secs(3), Duration::ZERO);
    assert_eq!(
        worker.stall_reason(),
        Some(StallReason::Unreachable),
        "idle sweep must still mark worker Unreachable after newer disconnect"
    );

    // A probe that succeeds AFTER the failure (with no newer disconnect) still recovers Unreachable.
    let mut probes2 = run_one_probe();
    let recovery = probes2.next().await.expect("recovery probe completed");
    assert!(recovery.probe_result.is_ok());
    let answer2 = apply_probe_completion(&registry, &*registry, recovery, None, None).await;
    assert_ne!(answer2, ProbeAnswer::Stale);
    assert_eq!(worker.stall_reason(), None);
    assert!(!rt.transport_failure_pending());

    // A probe that succeeded before a disconnect that already armed Unreachable must not lift it.
    let mut probes3 = run_one_probe();
    let before_outage = probes3.next().await.expect("pre-outage probe completed");
    assert!(before_outage.probe_result.is_ok());
    rt.set_last_contact_for_test(1);
    liveness::on_contact_failed(&worker, "primary transport");
    assert_eq!(worker.stall_reason(), Some(StallReason::Unreachable));
    assert!(rt.transport_failure_pending());

    let answer3 = apply_probe_completion(&registry, &*registry, before_outage, None, None).await;
    assert_ne!(answer3, ProbeAnswer::Stale);
    assert_eq!(
        worker.stall_reason(),
        Some(StallReason::Unreachable),
        "pre-disconnect passing probe must not lift Unreachable armed by a newer disconnect"
    );
    assert!(rt.transport_failure_pending());

    // A probe whose captured success timestamp is already older than stall publishes that stamp
    // monotonically rather than fabricating a fresh now_ms() at apply time.
    liveness::on_contact(&worker);
    assert_eq!(worker.stall_reason(), None);
    rt.set_last_contact_for_test(1);
    let delayed_probe = ProbeCompletion {
        worker_id: worker_id.clone(),
        worker: worker.clone(),
        expected_revision: worker.revision(),
        launched_status: WorkerStatus::Ready,
        launched_at: tokio::time::Instant::now(),
        probe_result: Ok(()),
        probe_contact: liveness::contact_failure_seq(&worker).map(|seq| (seq, 1)),
        http2_downgraded: false,
        needs_kv_refresh: false,
    };
    let answer4 = apply_probe_completion(&registry, &*registry, delayed_probe, None, None).await;
    assert_ne!(answer4, ProbeAnswer::Stale);
    assert!(
        rt.contact_age() >= stall,
        "delayed probe completion must publish captured contact_ms, not apply-time now_ms()"
    );
}

#[tokio::test]
async fn retired_unadopted_load_poll_failure_does_not_invalidate_replacement_probe() {
    use std::{slice, thread};

    use crate::{
        common_proto::KvEventBatch,
        load::monitor::WorkerMonitor,
        runtime::StallReason,
        test_support::Members,
        worker::{ProfileOptions, WorkerLoadResponse, WorkerSpec},
    };

    #[derive(Debug)]
    struct FailingLoadsConnection;

    #[async_trait::async_trait]
    impl EngineConnection for FailingLoadsConnection {
        #[cfg(feature = "workflow")]
        fn routable_zmq_ranks(&self) -> Option<usize> {
            None
        }

        fn carries_admin_calls(&self) -> bool {
            false
        }

        fn is_alive(&self) -> bool {
            true
        }

        async fn health_answer(&self) -> Result<HealthAnswer, tonic::Status> {
            Ok(HealthAnswer {
                healthy: true,
                message: String::new(),
            })
        }

        async fn get_loads(&self) -> Result<WorkerLoadResponse, tonic::Status> {
            Err(tonic::Status::unavailable("retired engine transport down"))
        }

        async fn flush_cache(&self, _timeout_s: f32) -> Result<AdminAnswer, tonic::Status> {
            Err(tonic::Status::unimplemented("unused"))
        }

        async fn start_profile(
            &self,
            _options: &ProfileOptions,
        ) -> Result<AdminAnswer, tonic::Status> {
            Err(tonic::Status::unimplemented("unused"))
        }

        async fn stop_profile(&self) -> Result<AdminAnswer, tonic::Status> {
            Err(tonic::Status::unimplemented("unused"))
        }

        async fn model_labels(&self) -> Result<HashMap<String, String>, tonic::Status> {
            Err(tonic::Status::unimplemented("unused"))
        }

        async fn server_labels(&self) -> Result<HashMap<String, String>, tonic::Status> {
            Err(tonic::Status::unimplemented("unused"))
        }

        async fn subscribe_kv_events(
            &self,
            _start_seq: u64,
        ) -> Result<tonic::Streaming<KvEventBatch>, tonic::Status> {
            Err(tonic::Status::unimplemented("unused"))
        }

        async fn subscribe_load_records(&self) -> Result<LoadRecordStream, tonic::Status> {
            Err(tonic::Status::unimplemented("unused"))
        }
    }

    let stall = liveness::budgets().stall;
    let elapsed = Duration::from_millis(liveness::now_ms());
    thread::sleep((stall + Duration::from_millis(10)).saturating_sub(elapsed));

    let registry = Arc::new(WorkerRegistry::new());
    let mut old_spec = WorkerSpec::new("grpc://w-retired-poll-probe:1");
    old_spec.connection_mode = ConnectionMode::Grpc;
    old_spec.runtime_type = RuntimeType::Sglang;
    old_spec.dp_base_url = Some("grpc://eng-a:1".to_string());
    let old: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::from_spec(old_spec)
            .engine_connection(FailingLoadsConnection)
            .health_config(cfg(1, 1))
            .build(),
    );
    old.set_status(WorkerStatus::Ready);
    let worker_id = registry.register(old.clone()).unwrap();

    let mut repl_spec = WorkerSpec::new("grpc://w-retired-poll-probe:1");
    repl_spec.connection_mode = ConnectionMode::Grpc;
    repl_spec.runtime_type = RuntimeType::Sglang;
    repl_spec.dp_base_url = Some("grpc://eng-b:1".to_string());
    let replacement: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::from_spec(repl_spec)
            .engine_connection(ScriptedAnswers::answering_health(Ok(HealthAnswer {
                healthy: true,
                message: String::new(),
            })))
            .health_config(cfg(1, 1))
            .build(),
    );
    assert!(registry.replace(&worker_id, replacement.clone()));
    let rt = replacement.runtime_state().unwrap();

    rt.set_last_contact_for_test(1);
    liveness::on_contact_failed(&replacement, "primary transport");
    assert_eq!(replacement.stall_reason(), Some(StallReason::Unreachable));
    assert!(rt.transport_failure_pending());

    let config = test_config();
    let mut next_check = DeadlineSchedule::new();
    let now = tokio::time::Instant::now();
    next_check.insert(worker_id.clone(), now);
    let mut in_flight = HashSet::new();
    let mut probes: ProbeFutures = FuturesUnordered::new();
    let removals = queue_due_probes(
        &registry,
        None,
        &config,
        &mut next_check,
        &mut in_flight,
        &mut probes,
        now,
    );
    assert!(removals.is_empty());
    let completion = probes.next().await.expect("replacement probe completed");
    assert!(completion.probe_result.is_ok());

    let seq_before = rt.contact_failure_seq();
    assert!(
        WorkerMonitor::<Members>::fetch_backend_load(slice::from_ref(&old))
            .await
            .is_err()
    );
    assert_eq!(
        rt.contact_failure_seq(),
        seq_before,
        "retired unadopted transport load-poll failure must not advance shared failure_seq"
    );

    let answer = apply_probe_completion(&registry, &*registry, completion, None, None).await;
    assert_ne!(answer, ProbeAnswer::Stale);
    assert_eq!(
        replacement.stall_reason(),
        None,
        "retired unadopted transport failure must not discard replacement's passing probe recovery"
    );
    assert!(!rt.transport_failure_pending());

    // Same-engine unadopted (API-key rotation): retired load poll must also not advance failure_seq.
    let mut key_old_spec = WorkerSpec::new("grpc://w-retired-key-poll:1");
    key_old_spec.connection_mode = ConnectionMode::Grpc;
    key_old_spec.runtime_type = RuntimeType::Sglang;
    key_old_spec.api_key = Some("k1".to_string());
    let key_old: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::from_spec(key_old_spec)
            .engine_connection(FailingLoadsConnection)
            .health_config(cfg(1, 1))
            .build(),
    );
    let key_id = registry.register(key_old.clone()).unwrap();
    let mut key_new_spec = WorkerSpec::new("grpc://w-retired-key-poll:1");
    key_new_spec.connection_mode = ConnectionMode::Grpc;
    key_new_spec.runtime_type = RuntimeType::Sglang;
    key_new_spec.api_key = Some("k2".to_string());
    let key_new: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::from_spec(key_new_spec)
            .engine_connection(ScriptedAnswers::answering_health(Ok(HealthAnswer {
                healthy: true,
                message: String::new(),
            })))
            .health_config(cfg(1, 1))
            .build(),
    );
    assert!(registry.replace(&key_id, key_new.clone()));
    let key_rt = key_new.runtime_state().unwrap();
    let key_seq = key_rt.contact_failure_seq();
    assert!(
        WorkerMonitor::<Members>::fetch_backend_load(slice::from_ref(&key_old))
            .await
            .is_err()
    );
    assert_eq!(
        key_rt.contact_failure_seq(),
        key_seq,
        "unadopted same-engine retired transport failure must not advance shared failure_seq"
    );

    // Adopted same-engine transport: failure on the shared live connection still advances failure_seq.
    let adopted_new: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("grpc://w-adopted-poll:1")
            .connection_mode(ConnectionMode::Grpc)
            .health_config(cfg(1, 1))
            .build(),
    );
    let adopted_old: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("grpc://w-adopted-poll:1")
            .connection_mode(ConnectionMode::Grpc)
            .engine_connection(FailingLoadsConnection)
            .health_config(cfg(1, 1))
            .build(),
    );
    let adopted_id = registry.register(adopted_old.clone()).unwrap();
    assert!(registry.replace(&adopted_id, adopted_new.clone()));
    let adopted_rt = adopted_new.runtime_state().unwrap();
    let adopted_seq = adopted_rt.contact_failure_seq();
    assert!(
        WorkerMonitor::<Members>::fetch_backend_load(slice::from_ref(&adopted_old))
            .await
            .is_err()
    );
    assert_ne!(
        adopted_rt.contact_failure_seq(),
        adopted_seq,
        "adopted live transport failure must still advance failure_seq"
    );
}

struct CountingRegistrySink {
    registry: Arc<WorkerRegistry>,
    probes: Arc<AtomicUsize>,
}

impl HealthSink for CountingRegistrySink {
    fn probe_outcome(
        &self,
        worker_id: &WorkerId,
        passed: bool,
        revision: u64,
        launched: WorkerStatus,
    ) -> ProbeAnswer {
        self.probes.fetch_add(1, Ordering::SeqCst);
        HealthSink::probe_outcome(
            self.registry.as_ref(),
            worker_id,
            passed,
            revision,
            launched,
        )
    }

    fn connected(
        &self,
        worker_id: &WorkerId,
        revision: u64,
    ) -> Option<(WorkerStatus, WorkerStatus)> {
        HealthSink::connected(self.registry.as_ref(), worker_id, revision)
    }
}

fn scripted_signalled_worker(
    registry: &Arc<WorkerRegistry>,
    url: &str,
    engine: Arc<ScriptedAnswers>,
    health: HealthCheckConfig,
) -> Arc<dyn Worker> {
    use crate::test_support::ScriptedConnector;

    let connector: Arc<dyn EngineConnector> =
        Arc::new(ScriptedConnector::default().with_engine(RuntimeType::default(), engine));
    Arc::new(
        BasicWorkerBuilder::new(url)
            .connection_mode(ConnectionMode::Grpc)
            .engine_connector(connector)
            .health_config(health)
            .connect_signal_tx(registry.connect_signal_sender())
            .build(),
    )
}

#[tokio::test(start_paused = true)]
async fn an_unreachable_veto_on_a_ready_worker_brings_forward_its_probes_to_demote_before_the_interval(
) {
    use crate::runtime::StallReason;

    let registry = Arc::new(WorkerRegistry::new());
    let engine = Arc::new(ScriptedAnswers::answering_health(Ok(HealthAnswer {
        healthy: true,
        message: String::new(),
    })));
    let worker = scripted_signalled_worker(
        &registry,
        "grpc://unreachable-demote:1",
        Arc::clone(&engine),
        HealthCheckConfig {
            check_interval_secs: 60,
            timeout_secs: 5,
            failure_threshold: 3,
            success_threshold: 2,
            ..HealthCheckConfig::default()
        },
    );
    registry.register(Arc::clone(&worker)).unwrap();
    let probes = Arc::new(AtomicUsize::new(0));
    let sink: Arc<dyn HealthSink> = Arc::new(CountingRegistrySink {
        registry: Arc::clone(&registry),
        probes: Arc::clone(&probes),
    });
    let mut manager = WorkerManager::start_with_sink(
        Arc::clone(&registry),
        sink,
        WorkerManagerConfig {
            default_check_interval_secs: 60,
            remove_unhealthy: UnhealthyRemovalScope::Disabled,
        },
        None,
    );

    wait_until(
        tokio::time::Instant::now() + Duration::from_secs(1),
        "registration probe did not ready the worker",
        || worker.status() == WorkerStatus::Ready,
    )
    .await;
    assert_eq!(probes.load(Ordering::SeqCst), 1);

    engine.set_health(Ok(HealthAnswer {
        healthy: false,
        message: String::new(),
    }));
    assert!(worker.set_stall(Some(StallReason::Unreachable)));

    // First failing probe runs at once without waiting 60 s.
    wait_until(
        tokio::time::Instant::now() + Duration::from_millis(100),
        "unreachable veto did not launch an immediate probe",
        || probes.load(Ordering::SeqCst) == 2,
    )
    .await;
    assert_eq!(
        worker.status(),
        WorkerStatus::Ready,
        "one failure is short of failure_threshold=3"
    );

    // Remaining two failures run one probe timeout (5 s) apart instead of 60 s intervals.
    tokio::time::sleep(Duration::from_secs(5)).await;
    assert_eq!(probes.load(Ordering::SeqCst), 3);
    assert_eq!(worker.status(), WorkerStatus::Ready);

    tokio::time::sleep(Duration::from_secs(5)).await;
    assert_eq!(probes.load(Ordering::SeqCst), 4);
    assert_eq!(
        worker.status(),
        WorkerStatus::NotReady,
        "third failure demotes Ready -> NotReady in two probe timeouts rather than three intervals"
    );

    // Once NotReady, failure probing reverts to the normal 60 s interval so NotReady -> Failed
    // keeps its full grace window, even when the veto moves again.
    assert!(worker.set_stall(None));
    tokio::task::yield_now().await;
    assert!(worker.set_stall(Some(StallReason::Unreachable)));
    tokio::time::sleep(Duration::from_secs(20)).await;
    assert_eq!(
        probes.load(Ordering::SeqCst),
        4,
        "NotReady worker must not accelerate failure probes toward Failed"
    );
    assert_eq!(worker.status(), WorkerStatus::NotReady);

    manager.shutdown().await;
}

#[tokio::test(start_paused = true)]
async fn a_failed_request_transport_brings_the_next_probe_forward() {
    for wedged in [false, true] {
        a_failed_request_transport_is_probed(wedged).await;
    }
}

async fn a_failed_request_transport_is_probed(wedged: bool) {
    let registry = Arc::new(WorkerRegistry::new());
    let healthy = Ok(HealthAnswer {
        healthy: true,
        message: String::new(),
    });
    let worker = scripted_signalled_worker(
        &registry,
        "grpc://transport-failed:1",
        Arc::new(ScriptedAnswers::answering_health(healthy)),
        HealthCheckConfig {
            check_interval_secs: 60,
            timeout_secs: 5,
            ..HealthCheckConfig::default()
        },
    );
    registry.register(Arc::clone(&worker)).unwrap();
    let probes = Arc::new(AtomicUsize::new(0));
    let sink: Arc<dyn HealthSink> = Arc::new(CountingRegistrySink {
        registry: Arc::clone(&registry),
        probes: Arc::clone(&probes),
    });
    let mut manager = WorkerManager::start_with_sink(
        Arc::clone(&registry),
        sink,
        WorkerManagerConfig {
            default_check_interval_secs: 60,
            remove_unhealthy: UnhealthyRemovalScope::Disabled,
        },
        None,
    );
    let soon = || tokio::time::Instant::now() + Duration::from_millis(100);
    wait_until(
        soon(),
        "the registration probe did not ready the worker",
        || worker.status() == WorkerStatus::Ready,
    )
    .await;
    if wedged {
        assert!(worker.set_stall(Some(StallReason::Wedged)));
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
    assert_eq!(probes.load(Ordering::SeqCst), 1, "a wedge alone waits");

    liveness::on_request_transport_failure(&worker, "connection lost");
    wait_until(soon(), "the failed transport launched no probe", || {
        probes.load(Ordering::SeqCst) == 2
    })
    .await;
    assert!(
        !worker.is_available(),
        "a passing probe does not end the cooldown"
    );
    tokio::time::sleep(Duration::from_millis(2_500)).await;
    assert_eq!(worker.is_available(), !wedged);

    manager.shutdown().await;
}

#[tokio::test(start_paused = true)]
async fn rapid_liveness_churn_bounds_unreachable_probes_to_one_per_timeout_and_clears_false_veto() {
    use crate::runtime::StallReason;

    let registry = Arc::new(WorkerRegistry::new());
    let engine = Arc::new(ScriptedAnswers::answering_health(Ok(HealthAnswer {
        healthy: true,
        message: String::new(),
    })));
    let worker = scripted_signalled_worker(
        &registry,
        "grpc://churn:1",
        Arc::clone(&engine),
        HealthCheckConfig {
            check_interval_secs: 60,
            timeout_secs: 5,
            failure_threshold: 3,
            success_threshold: 2,
            ..HealthCheckConfig::default()
        },
    );
    registry.register(Arc::clone(&worker)).unwrap();
    let probes = Arc::new(AtomicUsize::new(0));
    let sink: Arc<dyn HealthSink> = Arc::new(CountingRegistrySink {
        registry: Arc::clone(&registry),
        probes: Arc::clone(&probes),
    });
    let mut manager = WorkerManager::start_with_sink(
        Arc::clone(&registry),
        sink,
        WorkerManagerConfig {
            default_check_interval_secs: 60,
            remove_unhealthy: UnhealthyRemovalScope::Disabled,
        },
        None,
    );

    wait_until(
        tokio::time::Instant::now() + Duration::from_secs(1),
        "registration probe did not ready the worker",
        || worker.status() == WorkerStatus::Ready,
    )
    .await;
    assert_eq!(probes.load(Ordering::SeqCst), 1);

    // A passing immediate probe clears a false-positive Unreachable veto.
    assert!(worker.set_stall(Some(StallReason::Unreachable)));
    wait_until(
        tokio::time::Instant::now() + Duration::from_millis(100),
        "immediate probe did not run and clear false Unreachable veto",
        || probes.load(Ordering::SeqCst) == 2 && worker.stall_reason().is_none(),
    )
    .await;

    // Rapid liveness flapping inside the 5 s timeout window cannot flood probes.
    for _ in 0..20 {
        assert!(worker.set_stall(Some(StallReason::Unreachable)));
        tokio::task::yield_now().await;
        assert!(worker.set_stall(None));
        tokio::task::yield_now().await;
    }
    assert!(worker.set_stall(Some(StallReason::Unreachable)));
    tokio::time::sleep(Duration::from_secs(4)).await;
    assert_eq!(
        probes.load(Ordering::SeqCst),
        2,
        "rapid liveness churn inside one timeout window must launch no extra probe"
    );

    // Once the 5 s window elapses, one probe runs and clears the standing veto.
    tokio::time::sleep(Duration::from_secs(1) + Duration::from_millis(10)).await;
    assert_eq!(probes.load(Ordering::SeqCst), 3);
    assert_eq!(worker.stall_reason(), None);

    // Another immediate flap right after the 5 s probe is again held for one full timeout.
    assert!(worker.set_stall(Some(StallReason::Unreachable)));
    tokio::time::sleep(Duration::from_secs(4)).await;
    assert_eq!(
        probes.load(Ordering::SeqCst),
        3,
        "subsequent flap after cooldown expiry must still respect the one-per-timeout cap"
    );

    manager.shutdown().await;
}

#[tokio::test(start_paused = true)]
async fn wedged_and_unprobed_workers_do_not_accelerate_probes_on_liveness_move() {
    use crate::runtime::StallReason;

    let registry = Arc::new(WorkerRegistry::new());
    let engine = Arc::new(ScriptedAnswers::answering_health(Ok(HealthAnswer {
        healthy: true,
        message: String::new(),
    })));
    let wedged = scripted_signalled_worker(
        &registry,
        "grpc://wedged:1",
        Arc::clone(&engine),
        HealthCheckConfig {
            check_interval_secs: 60,
            timeout_secs: 5,
            failure_threshold: 1,
            success_threshold: 1,
            ..HealthCheckConfig::default()
        },
    );
    let unprobed = scripted_signalled_worker(
        &registry,
        "grpc://unprobed:1",
        Arc::clone(&engine),
        HealthCheckConfig {
            disable_health_check: true,
            ..HealthCheckConfig::default()
        },
    );
    unprobed.set_status(WorkerStatus::Ready);
    registry.register(Arc::clone(&wedged)).unwrap();
    registry.register(Arc::clone(&unprobed)).unwrap();
    let probes = Arc::new(AtomicUsize::new(0));
    let sink: Arc<dyn HealthSink> = Arc::new(CountingRegistrySink {
        registry: Arc::clone(&registry),
        probes: Arc::clone(&probes),
    });
    let mut manager = WorkerManager::start_with_sink(
        Arc::clone(&registry),
        sink,
        WorkerManagerConfig {
            default_check_interval_secs: 60,
            remove_unhealthy: UnhealthyRemovalScope::Disabled,
        },
        None,
    );

    wait_until(
        tokio::time::Instant::now() + Duration::from_secs(1),
        "registration probe did not ready the probed worker",
        || wedged.status() == WorkerStatus::Ready,
    )
    .await;
    assert_eq!(probes.load(Ordering::SeqCst), 1);

    assert!(wedged.set_stall(Some(StallReason::Wedged)));
    assert!(unprobed.set_stall(Some(StallReason::Unreachable)));
    tokio::time::sleep(Duration::from_secs(30)).await;
    assert_eq!(
        probes.load(Ordering::SeqCst),
        1,
        "neither a Wedged worker nor a disable_health_check worker may launch an accelerated probe"
    );

    manager.shutdown().await;
}

#[tokio::test(start_paused = true)]
async fn an_unreachable_workers_brought_forward_probe_never_lands_after_its_scheduled_interval() {
    use crate::runtime::StallReason;

    let registry = Arc::new(WorkerRegistry::new());
    let engine = Arc::new(ScriptedAnswers::answering_health(Ok(HealthAnswer {
        healthy: true,
        message: String::new(),
    })));
    let worker = scripted_signalled_worker(
        &registry,
        "grpc://short-interval:1",
        Arc::clone(&engine),
        HealthCheckConfig {
            check_interval_secs: 2,
            timeout_secs: 5,
            failure_threshold: 3,
            success_threshold: 1,
            ..HealthCheckConfig::default()
        },
    );
    registry.register(Arc::clone(&worker)).unwrap();
    let probes = Arc::new(AtomicUsize::new(0));
    let sink: Arc<dyn HealthSink> = Arc::new(CountingRegistrySink {
        registry: Arc::clone(&registry),
        probes: Arc::clone(&probes),
    });
    let mut manager = WorkerManager::start_with_sink(
        Arc::clone(&registry),
        sink,
        WorkerManagerConfig {
            default_check_interval_secs: 60,
            remove_unhealthy: UnhealthyRemovalScope::Disabled,
        },
        None,
    );

    wait_until(
        tokio::time::Instant::now() + Duration::from_secs(1),
        "registration probe did not ready the worker",
        || worker.status() == WorkerStatus::Ready,
    )
    .await;
    assert_eq!(probes.load(Ordering::SeqCst), 1);

    engine.set_health(Ok(HealthAnswer {
        healthy: false,
        message: String::new(),
    }));
    assert!(worker.set_stall(Some(StallReason::Unreachable)));
    wait_until(
        tokio::time::Instant::now() + Duration::from_millis(100),
        "unreachable veto did not launch an immediate probe",
        || probes.load(Ordering::SeqCst) == 2,
    )
    .await;

    // Interval is 2 s < timeout 5 s: the two remaining failures run at +2 s and +4 s, not +5 s.
    tokio::time::sleep(Duration::from_secs(4) + Duration::from_millis(10)).await;
    assert_eq!(probes.load(Ordering::SeqCst), 4);
    assert_eq!(
        worker.status(),
        WorkerStatus::NotReady,
        "brought-forward failure deadline must not delay past the shorter check_interval_secs"
    );

    manager.shutdown().await;
}

#[derive(Debug)]
struct ProbeBarrier {
    active: AtomicBool,
    entered: AtomicUsize,
    release: tokio::sync::Semaphore,
}

impl ProbeBarrier {
    fn armed() -> Self {
        Self {
            active: AtomicBool::new(true),
            entered: AtomicUsize::new(0),
            release: tokio::sync::Semaphore::new(0),
        }
    }

    fn open() -> Self {
        Self {
            active: AtomicBool::new(false),
            entered: AtomicUsize::new(0),
            release: tokio::sync::Semaphore::new(0),
        }
    }

    fn arm(&self) {
        self.active.store(true, Ordering::SeqCst);
    }

    fn disarm(&self) {
        self.active.store(false, Ordering::SeqCst);
    }

    fn entered(&self) -> usize {
        self.entered.load(Ordering::SeqCst)
    }

    fn release(&self, count: usize) {
        self.release.add_permits(count);
    }

    async fn wait(&self) {
        if self.active.load(Ordering::SeqCst) {
            self.entered.fetch_add(1, Ordering::SeqCst);
            let permit = self.release.acquire().await.expect("barrier stays open");
            permit.forget();
        }
    }
}

#[derive(Debug)]
struct GatedProbeState {
    healthy: AtomicBool,
    health_calls: AtomicUsize,
    health_gate: Option<Arc<ProbeBarrier>>,
    kv_id_gate: Option<Arc<ProbeBarrier>>,
    server_report: parking_lot::Mutex<Option<HashMap<String, String>>>,
}

#[derive(Clone, Debug)]
struct GatedProbeConnection(Arc<GatedProbeState>);

impl GatedProbeConnection {
    fn new(
        healthy: bool,
        health_gate: Option<Arc<ProbeBarrier>>,
        kv_id_gate: Option<Arc<ProbeBarrier>>,
    ) -> Self {
        Self(Arc::new(GatedProbeState {
            healthy: AtomicBool::new(healthy),
            health_calls: AtomicUsize::new(0),
            health_gate,
            kv_id_gate,
            server_report: parking_lot::Mutex::default(),
        }))
    }

    fn set_healthy(&self, healthy: bool) {
        self.0.healthy.store(healthy, Ordering::SeqCst);
    }

    fn health_calls(&self) -> usize {
        self.0.health_calls.load(Ordering::SeqCst)
    }
}

#[async_trait::async_trait]
impl EngineConnection for GatedProbeConnection {
    #[cfg(feature = "workflow")]
    fn routable_zmq_ranks(&self) -> Option<usize> {
        None
    }

    fn carries_admin_calls(&self) -> bool {
        false
    }

    fn is_alive(&self) -> bool {
        true
    }

    async fn health_answer(&self) -> Result<HealthAnswer, tonic::Status> {
        self.0.health_calls.fetch_add(1, Ordering::SeqCst);
        if let Some(gate) = &self.0.health_gate {
            gate.wait().await;
        }
        Ok(HealthAnswer {
            healthy: self.0.healthy.load(Ordering::SeqCst),
            message: String::new(),
        })
    }

    async fn get_loads(&self) -> Result<WorkerLoadResponse, tonic::Status> {
        Err(tonic::Status::unimplemented("unused"))
    }

    async fn flush_cache(&self, _timeout_s: f32) -> Result<AdminAnswer, tonic::Status> {
        Err(tonic::Status::unimplemented("unused"))
    }

    async fn start_profile(&self, _options: &ProfileOptions) -> Result<AdminAnswer, tonic::Status> {
        Err(tonic::Status::unimplemented("unused"))
    }

    async fn stop_profile(&self) -> Result<AdminAnswer, tonic::Status> {
        Err(tonic::Status::unimplemented("unused"))
    }

    async fn model_labels(&self) -> Result<HashMap<String, String>, tonic::Status> {
        Err(tonic::Status::unimplemented("unused"))
    }

    async fn server_labels(&self) -> Result<HashMap<String, String>, tonic::Status> {
        self.0
            .server_report
            .lock()
            .take()
            .ok_or_else(|| tonic::Status::unavailable("no report"))
    }

    async fn kv_engine_id(&self) -> Result<Option<String>, tonic::Status> {
        if let Some(gate) = &self.0.kv_id_gate {
            gate.wait().await;
        }
        Ok(Some("kv-engine-1".to_string()))
    }

    async fn subscribe_kv_events(
        &self,
        _start_seq: u64,
    ) -> Result<tonic::Streaming<crate::common_proto::KvEventBatch>, tonic::Status> {
        Err(tonic::Status::unimplemented("unused"))
    }

    async fn subscribe_load_records(&self) -> Result<LoadRecordStream, tonic::Status> {
        Err(tonic::Status::unimplemented("unused"))
    }
}

#[derive(Debug)]
struct GatedProbeConnector(GatedProbeConnection);

#[async_trait::async_trait]
impl EngineConnector for GatedProbeConnector {
    async fn connect_grpc(
        &self,
        _base_url: &str,
        _runtime: RuntimeType,
    ) -> Result<Arc<dyn EngineConnection>, EngineConnectError> {
        Ok(Arc::new(self.0.clone()))
    }

    async fn connect_zmq(&self, _link: ZmqLink) -> Result<Arc<dyn EngineConnection>, String> {
        Err("unused".to_string())
    }

    async fn dial_grpc(&self, _base_url: &str, _timeout: Duration) -> Result<(), String> {
        Ok(())
    }
}

fn overflow_event_channel(registry: &WorkerRegistry, noise_id: &WorkerId) {
    for i in 0..1100 {
        let next = if i % 2 == 0 {
            WorkerStatus::NotReady
        } else {
            WorkerStatus::Ready
        };
        registry.transition_status(noise_id, next);
    }
}

#[tokio::test(start_paused = true)]
async fn disconnect_during_recovery_probe_promotion_rechecks_unreachable_veto() {
    use crate::{runtime::StallReason, worker::WorkerSpec};

    let stall = liveness::budgets().stall;
    let elapsed = Duration::from_millis(liveness::now_ms());
    std::thread::sleep((stall + Duration::from_millis(10)).saturating_sub(elapsed));

    let registry = Arc::new(WorkerRegistry::new());
    let probes = Arc::new(AtomicUsize::new(0));
    let sink: Arc<dyn HealthSink> = Arc::new(CountingRegistrySink {
        registry: Arc::clone(&registry),
        probes: Arc::clone(&probes),
    });
    let mut manager = WorkerManager::start_with_sink(
        Arc::clone(&registry),
        sink,
        WorkerManagerConfig {
            default_check_interval_secs: 60,
            remove_unhealthy: UnhealthyRemovalScope::Disabled,
        },
        None,
    );

    let kv_gate = Arc::new(ProbeBarrier::armed());
    let conn = GatedProbeConnection::new(true, None, Some(Arc::clone(&kv_gate)));
    let mut spec = WorkerSpec::new("grpc://recovery-disconnect:1");
    spec.worker_type = WorkerType::Prefill;
    spec.connection_mode = ConnectionMode::Grpc;
    spec.kv_connector = Some("nixl".to_string());
    let worker: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::from_spec(spec)
            .engine_connection(conn.clone())
            .engine_connector(Arc::new(GatedProbeConnector(conn.clone())))
            .health_config(HealthCheckConfig {
                check_interval_secs: 60,
                timeout_secs: 5,
                failure_threshold: 1,
                success_threshold: 1,
                ..HealthCheckConfig::default()
            })
            .connect_signal_tx(registry.connect_signal_sender())
            .build(),
    );
    worker.set_status(WorkerStatus::NotReady);
    let launched_at = tokio::time::Instant::now();
    registry.register(Arc::clone(&worker)).unwrap();

    wait_until(
        tokio::time::Instant::now() + Duration::from_secs(1),
        "recovery probe did not enter KV-ID refresh",
        || kv_gate.entered() == 1,
    )
    .await;

    // Hold the KV-ID refresh for 2 virtual seconds so launch + 5 s differs from completion + 5 s.
    let rt = worker.runtime_state().expect("worker runtime");
    rt.set_last_contact_for_test(1);
    liveness::on_contact_failed(&worker, "primary transport");
    assert_eq!(worker.stall_reason(), Some(StallReason::Unreachable));
    tokio::time::sleep_until(launched_at + Duration::from_secs(2)).await;

    conn.set_healthy(false);
    kv_gate.disarm();
    kv_gate.release(1);

    wait_until(
        tokio::time::Instant::now() + Duration::from_secs(1),
        "recovery probe did not promote worker to Ready",
        || worker.status() == WorkerStatus::Ready && probes.load(Ordering::SeqCst) == 1,
    )
    .await;
    assert_eq!(
        worker.stall_reason(),
        Some(StallReason::Unreachable),
        "failure-sequence guard must preserve the newer disconnect veto across recovery promotion"
    );

    tokio::time::sleep_until(launched_at + Duration::from_secs(5) - Duration::from_millis(50))
        .await;
    assert_eq!(
        probes.load(Ordering::SeqCst),
        1,
        "next probe must not fire before one timeout (5 s) from launch"
    );
    tokio::time::sleep_until(launched_at + Duration::from_secs(5) + Duration::from_millis(50))
        .await;
    assert_eq!(
        probes.load(Ordering::SeqCst),
        2,
        "promotion to Ready while Unreachable must schedule the next probe at launch + 5 s, not completion + 5 s"
    );
    assert_eq!(
        worker.status(),
        WorkerStatus::NotReady,
        "accelerated failure probe after promotion must demote the dead worker before the interval"
    );

    manager.shutdown().await;
}

#[tokio::test(start_paused = true)]
async fn saturated_liveness_probe_starts_cooldown_at_actual_dispatch() {
    use crate::runtime::StallReason;

    let registry = Arc::new(WorkerRegistry::new());
    let target_conn = GatedProbeConnection::new(true, None, None);
    let target: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("grpc://saturated-target:1")
            .connection_mode(ConnectionMode::Grpc)
            .engine_connection(target_conn.clone())
            .health_config(HealthCheckConfig {
                check_interval_secs: 60,
                timeout_secs: 5,
                failure_threshold: 3,
                success_threshold: 1,
                ..HealthCheckConfig::default()
            })
            .connect_signal_tx(registry.connect_signal_sender())
            .build(),
    );
    registry.register(Arc::clone(&target)).unwrap();

    let mut manager = WorkerManager::start_with_sink(
        Arc::clone(&registry),
        Arc::clone(&registry) as Arc<dyn HealthSink>,
        WorkerManagerConfig {
            default_check_interval_secs: 60,
            remove_unhealthy: UnhealthyRemovalScope::Disabled,
        },
        None,
    );
    wait_until(
        tokio::time::Instant::now() + Duration::from_secs(1),
        "registration probe did not ready target",
        || target.status() == WorkerStatus::Ready && target_conn.health_calls() == 1,
    )
    .await;

    // Occupy all MAX_CONCURRENT_HEALTH_PROBES slots with held filler probes.
    let filler_gate = Arc::new(ProbeBarrier::armed());
    for idx in 0..MAX_CONCURRENT_HEALTH_PROBES {
        let filler_conn = GatedProbeConnection::new(true, Some(Arc::clone(&filler_gate)), None);
        let filler: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new(format!("grpc://saturated-filler-{idx}:1"))
                .connection_mode(ConnectionMode::Grpc)
                .engine_connection(filler_conn)
                .health_config(HealthCheckConfig {
                    check_interval_secs: 60,
                    timeout_secs: 60,
                    failure_threshold: 3,
                    success_threshold: 1,
                    ..HealthCheckConfig::default()
                })
                .build(),
        );
        registry.register(filler).unwrap();
    }
    wait_until(
        tokio::time::Instant::now() + Duration::from_secs(1),
        "filler probes did not saturate all concurrent health probe slots",
        || filler_gate.entered() == MAX_CONCURRENT_HEALTH_PROBES,
    )
    .await;

    // t=0: veto target while all 128 slots are occupied.
    assert!(target.set_stall(Some(StallReason::Unreachable)));
    tokio::time::sleep(Duration::from_secs(4)).await;
    assert_eq!(
        target_conn.health_calls(),
        1,
        "target probe cannot launch while all slots are occupied"
    );

    // t=4: free one slot so target's queued liveness probe actually dispatches at t=4.
    filler_gate.release(1);
    wait_until(
        tokio::time::Instant::now() + Duration::from_millis(100),
        "queued liveness probe did not dispatch once a slot opened",
        || target_conn.health_calls() == 2 && target.stall_reason().is_none(),
    )
    .await;

    // t=6: another veto arrives 2 s after dispatch (past t=0 + 5 s, before t=4 + 5 s).
    tokio::time::sleep(Duration::from_secs(2)).await;
    assert!(target.set_stall(Some(StallReason::Unreachable)));
    tokio::time::sleep(Duration::from_secs(2)).await;
    assert_eq!(
        target_conn.health_calls(),
        2,
        "cooldown must run one timeout from actual dispatch (t=4 s), not request time (t=0 s)"
    );

    // t=9+: once a full 5 s timeout has passed since dispatch at t=4, one probe runs.
    tokio::time::sleep(Duration::from_secs(1) + Duration::from_millis(100)).await;
    assert_eq!(target_conn.health_calls(), 3);
    assert_eq!(target.stall_reason(), None);

    filler_gate.disarm();
    filler_gate.release(MAX_CONCURRENT_HEALTH_PROBES);
    manager.shutdown().await;
}

#[tokio::test(start_paused = true)]
async fn lagged_replace_while_predecessor_probe_in_flight_rechecks_unreachable_replacement_on_stale(
) {
    use crate::runtime::StallReason;

    let registry = Arc::new(WorkerRegistry::new());
    let old_gate = Arc::new(ProbeBarrier::open());
    let old_conn = GatedProbeConnection::new(true, Some(Arc::clone(&old_gate)), None);
    let old_worker: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("grpc://lag-stale-replace:1")
            .connection_mode(ConnectionMode::Grpc)
            .engine_connection(old_conn.clone())
            .health_config(HealthCheckConfig {
                check_interval_secs: 60,
                timeout_secs: 5,
                failure_threshold: 1,
                success_threshold: 1,
                ..HealthCheckConfig::default()
            })
            .connect_signal_tx(registry.connect_signal_sender())
            .build(),
    );
    let worker_id = registry.register(Arc::clone(&old_worker)).unwrap();

    let noise: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("grpc://lag-stale-noise:1")
            .connection_mode(ConnectionMode::Grpc)
            .health_config(HealthCheckConfig {
                disable_health_check: true,
                ..HealthCheckConfig::default()
            })
            .build(),
    );
    noise.set_status(WorkerStatus::Ready);
    let noise_id = registry.register(noise).unwrap();

    let mut manager = WorkerManager::start_with_sink(
        Arc::clone(&registry),
        Arc::clone(&registry) as Arc<dyn HealthSink>,
        WorkerManagerConfig {
            default_check_interval_secs: 60,
            remove_unhealthy: UnhealthyRemovalScope::Disabled,
        },
        None,
    );
    wait_until(
        tokio::time::Instant::now() + Duration::from_secs(1),
        "registration probe did not ready predecessor",
        || old_worker.status() == WorkerStatus::Ready && old_conn.health_calls() == 1,
    )
    .await;

    // Hold predecessor's liveness-triggered probe in flight.
    old_conn.set_healthy(false);
    old_gate.arm();
    assert!(old_worker.set_stall(Some(StallReason::Unreachable)));
    wait_until(
        tokio::time::Instant::now() + Duration::from_millis(100),
        "predecessor liveness probe did not start",
        || old_gate.entered() == 1,
    )
    .await;

    tokio::time::sleep(Duration::from_secs(1)).await;

    // Replace while predecessor's probe is in flight and drop Replaced via event-channel lag.
    let new_conn = GatedProbeConnection::new(false, None, None);
    let new_worker: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("grpc://lag-stale-replace:1")
            .connection_mode(ConnectionMode::Grpc)
            .engine_connection(new_conn.clone())
            .health_config(HealthCheckConfig {
                check_interval_secs: 60,
                timeout_secs: 5,
                failure_threshold: 1,
                success_threshold: 1,
                ..HealthCheckConfig::default()
            })
            .connect_signal_tx(registry.connect_signal_sender())
            .build(),
    );
    assert!(registry.replace(&worker_id, Arc::clone(&new_worker)));
    assert_eq!(new_worker.status(), WorkerStatus::Ready);
    assert_eq!(new_worker.stall_reason(), Some(StallReason::Unreachable));
    overflow_event_channel(&registry, &noise_id);
    tokio::time::sleep(Duration::from_millis(200)).await;
    assert_eq!(new_conn.health_calls(), 0);

    // Releasing the stale predecessor probe must recheck and immediately probe the replacement.
    old_gate.disarm();
    old_gate.release(1);
    wait_until(
        tokio::time::Instant::now() + Duration::from_millis(200),
        "stale predecessor completion did not probe the unreachable replacement",
        || new_conn.health_calls() == 1 && new_worker.status() == WorkerStatus::NotReady,
    )
    .await;

    manager.shutdown().await;
}

#[tokio::test(start_paused = true)]
async fn lagged_replace_drops_predecessor_liveness_gate_cooldown() {
    use crate::runtime::StallReason;

    let registry = Arc::new(WorkerRegistry::new());
    let old_conn = GatedProbeConnection::new(true, None, None);
    let old_worker: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("grpc://lag-replace-gate:1")
            .connection_mode(ConnectionMode::Grpc)
            .engine_connection(old_conn.clone())
            .health_config(HealthCheckConfig {
                check_interval_secs: 60,
                timeout_secs: 5,
                failure_threshold: 3,
                success_threshold: 1,
                ..HealthCheckConfig::default()
            })
            .connect_signal_tx(registry.connect_signal_sender())
            .build(),
    );
    let worker_id = registry.register(Arc::clone(&old_worker)).unwrap();

    let noise: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("grpc://lag-replace-noise:1")
            .connection_mode(ConnectionMode::Grpc)
            .health_config(HealthCheckConfig {
                disable_health_check: true,
                ..HealthCheckConfig::default()
            })
            .build(),
    );
    noise.set_status(WorkerStatus::Ready);
    let noise_id = registry.register(noise).unwrap();

    let mut manager = WorkerManager::start_with_sink(
        Arc::clone(&registry),
        Arc::clone(&registry) as Arc<dyn HealthSink>,
        WorkerManagerConfig {
            default_check_interval_secs: 60,
            remove_unhealthy: UnhealthyRemovalScope::Disabled,
        },
        None,
    );
    wait_until(
        tokio::time::Instant::now() + Duration::from_secs(1),
        "registration probe did not ready predecessor",
        || old_worker.status() == WorkerStatus::Ready && old_conn.health_calls() == 1,
    )
    .await;

    // Predecessor runs one accelerated failing probe, arming its 5 s cooldown gate.
    old_conn.set_healthy(false);
    assert!(old_worker.set_stall(Some(StallReason::Unreachable)));
    wait_until(
        tokio::time::Instant::now() + Duration::from_millis(100),
        "predecessor liveness probe did not run",
        || old_conn.health_calls() == 2,
    )
    .await;

    tokio::time::sleep(Duration::from_secs(1)).await;

    // Replace while predecessor's 5 s cooldown is active and skip Replaced via event lag.
    let new_conn = GatedProbeConnection::new(false, None, None);
    let new_worker: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("grpc://lag-replace-gate:1")
            .connection_mode(ConnectionMode::Grpc)
            .engine_connection(new_conn.clone())
            .health_config(HealthCheckConfig {
                check_interval_secs: 60,
                timeout_secs: 5,
                failure_threshold: 1,
                success_threshold: 1,
                ..HealthCheckConfig::default()
            })
            .connect_signal_tx(registry.connect_signal_sender())
            .build(),
    );
    assert!(registry.replace(&worker_id, Arc::clone(&new_worker)));
    assert_eq!(new_worker.status(), WorkerStatus::Ready);
    assert_eq!(new_worker.stall_reason(), Some(StallReason::Unreachable));
    overflow_event_channel(&registry, &noise_id);

    // Lag recovery must drop the old revision's gate and probe the replacement immediately.
    wait_until(
        tokio::time::Instant::now() + Duration::from_millis(200),
        "lagged replacement inherited predecessor cooldown instead of probing immediately",
        || new_conn.health_calls() == 1 && new_worker.status() == WorkerStatus::NotReady,
    )
    .await;

    manager.shutdown().await;
}

#[tokio::test(start_paused = true)]
async fn event_channel_lag_rearms_unreachable_ready_worker_one_timeout_behind_last_launch() {
    use crate::runtime::StallReason;

    let registry = Arc::new(WorkerRegistry::new());
    let engine = Arc::new(ScriptedAnswers::answering_health(Ok(HealthAnswer {
        healthy: true,
        message: String::new(),
    })));
    let worker = scripted_signalled_worker(
        &registry,
        "grpc://lag-rearm:1",
        Arc::clone(&engine),
        HealthCheckConfig {
            check_interval_secs: 60,
            timeout_secs: 5,
            failure_threshold: 3,
            success_threshold: 2,
            ..HealthCheckConfig::default()
        },
    );
    registry.register(Arc::clone(&worker)).unwrap();

    let noise: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("grpc://lag-rearm-noise:1")
            .connection_mode(ConnectionMode::Grpc)
            .health_config(HealthCheckConfig {
                disable_health_check: true,
                ..HealthCheckConfig::default()
            })
            .build(),
    );
    noise.set_status(WorkerStatus::Ready);
    let noise_id = registry.register(noise).unwrap();

    let probes = Arc::new(AtomicUsize::new(0));
    let sink: Arc<dyn HealthSink> = Arc::new(CountingRegistrySink {
        registry: Arc::clone(&registry),
        probes: Arc::clone(&probes),
    });
    let mut manager = WorkerManager::start_with_sink(
        Arc::clone(&registry),
        sink,
        WorkerManagerConfig {
            default_check_interval_secs: 60,
            remove_unhealthy: UnhealthyRemovalScope::Disabled,
        },
        None,
    );
    wait_until(
        tokio::time::Instant::now() + Duration::from_secs(1),
        "registration probe did not ready worker",
        || worker.status() == WorkerStatus::Ready && probes.load(Ordering::SeqCst) == 1,
    )
    .await;

    engine.set_health(Ok(HealthAnswer {
        healthy: false,
        message: String::new(),
    }));
    assert!(worker.set_stall(Some(StallReason::Unreachable)));
    wait_until(
        tokio::time::Instant::now() + Duration::from_millis(100),
        "first accelerated failure probe did not run",
        || probes.load(Ordering::SeqCst) == 2,
    )
    .await;

    // Lag the event channel at t=2 s without yielding.
    tokio::time::sleep(Duration::from_secs(2)).await;
    overflow_event_channel(&registry, &noise_id);
    tokio::time::sleep(Duration::from_secs(2)).await;
    assert_eq!(
        probes.load(Ordering::SeqCst),
        2,
        "lag recovery must retain the same-revision cooldown until one timeout after launch"
    );

    // At t=5 s (one timeout behind the t=0 launch), the next failure probe still lands on time.
    tokio::time::sleep(Duration::from_secs(1) + Duration::from_millis(50)).await;
    assert_eq!(
        probes.load(Ordering::SeqCst),
        3,
        "lag recovery must re-arm the unreachable Ready worker one timeout behind last launch"
    );

    manager.shutdown().await;
}

#[tokio::test(start_paused = true)]
#[expect(
    clippy::disallowed_methods,
    reason = "test drives run_health_loop directly and awaits shutdown"
)]
async fn stale_before_replaced_preserves_replacement_probe_cooldown() {
    use crate::runtime::StallReason;

    let registry = Arc::new(WorkerRegistry::new());
    let mut reg_events = registry.subscribe_events();
    let (events_tx, events_rx) = broadcast::channel(16);

    let old_gate = Arc::new(ProbeBarrier::open());
    let old_conn = GatedProbeConnection::new(true, Some(Arc::clone(&old_gate)), None);
    let old_worker: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("grpc://stale-before-replaced:1")
            .connection_mode(ConnectionMode::Grpc)
            .engine_connection(old_conn.clone())
            .health_config(HealthCheckConfig {
                check_interval_secs: 60,
                timeout_secs: 5,
                failure_threshold: 2,
                success_threshold: 1,
                ..HealthCheckConfig::default()
            })
            .connect_signal_tx(registry.connect_signal_sender())
            .build(),
    );
    let worker_id = registry.register(Arc::clone(&old_worker)).unwrap();
    while reg_events.try_recv().is_ok() {}

    let config = WorkerManagerConfig {
        default_check_interval_secs: 60,
        remove_unhealthy: UnhealthyRemovalScope::Disabled,
    };
    let mut next_check = DeadlineSchedule::new();
    reconcile_from_registry(&registry, &mut next_check, &config);
    let shutdown = Arc::new(Notify::new());
    let loop_handle = tokio::spawn(run_health_loop(
        Arc::clone(&registry),
        Arc::clone(&registry) as Arc<dyn HealthSink>,
        events_rx,
        HeldSignals::take(&registry),
        next_check,
        config,
        None,
        Arc::clone(&shutdown),
    ));

    wait_until(
        tokio::time::Instant::now() + Duration::from_secs(1),
        "registration probe did not ready predecessor",
        || old_worker.status() == WorkerStatus::Ready && old_conn.health_calls() == 1,
    )
    .await;
    while reg_events.try_recv().is_ok() {}

    old_conn.set_healthy(false);
    old_gate.arm();
    assert!(old_worker.set_stall(Some(StallReason::Unreachable)));
    wait_until(
        tokio::time::Instant::now() + Duration::from_millis(100),
        "predecessor liveness probe did not start",
        || old_gate.entered() == 1,
    )
    .await;

    let new_gate = Arc::new(ProbeBarrier::armed());
    let new_conn = GatedProbeConnection::new(false, Some(Arc::clone(&new_gate)), None);
    let new_worker: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("grpc://stale-before-replaced:1")
            .connection_mode(ConnectionMode::Grpc)
            .engine_connection(new_conn.clone())
            .health_config(HealthCheckConfig {
                check_interval_secs: 60,
                timeout_secs: 5,
                failure_threshold: 2,
                success_threshold: 1,
                ..HealthCheckConfig::default()
            })
            .connect_signal_tx(registry.connect_signal_sender())
            .build(),
    );
    assert!(registry.replace(&worker_id, Arc::clone(&new_worker)));
    assert_eq!(new_worker.status(), WorkerStatus::Ready);
    assert_eq!(new_worker.stall_reason(), Some(StallReason::Unreachable));
    let replaced_event = reg_events.try_recv().expect("replace emits Replaced event");
    assert!(matches!(replaced_event, WorkerEvent::Replaced { .. }));

    // Deliver Stale before the pending Replaced event, then deliver Replaced without dropping it.
    let t0 = tokio::time::Instant::now();
    old_gate.disarm();
    old_gate.release(1);
    wait_until(
        t0 + Duration::from_millis(200),
        "stale completion did not dispatch replacement probe",
        || new_gate.entered() == 1,
    )
    .await;

    events_tx
        .send(replaced_event)
        .expect("health loop receives Replaced");
    tokio::time::sleep(Duration::from_millis(50)).await;

    new_gate.disarm();
    new_gate.release(1);
    tokio::time::sleep_until(t0 + Duration::from_secs(5) - Duration::from_millis(100)).await;
    assert_eq!(
        new_conn.health_calls(),
        1,
        "Replaced arriving after Stale dispatched that revision must preserve the 5 s cooldown"
    );
    assert_eq!(
        new_worker.status(),
        WorkerStatus::Ready,
        "threshold-2 replacement must stay Ready until one full timeout elapses"
    );

    tokio::time::sleep_until(t0 + Duration::from_secs(5) + Duration::from_millis(100)).await;
    assert_eq!(new_conn.health_calls(), 2);
    assert_eq!(new_worker.status(), WorkerStatus::NotReady);

    shutdown.notify_one();
    loop_handle.await.unwrap();
}

#[tokio::test(start_paused = true)]
async fn ordinary_probe_with_interval_shorter_than_timeout_does_not_renew_liveness_cooldown() {
    use crate::runtime::StallReason;

    let registry = Arc::new(WorkerRegistry::new());
    let conn = GatedProbeConnection::new(true, None, None);
    let worker: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("grpc://short-interval-cooldown:1")
            .connection_mode(ConnectionMode::Grpc)
            .engine_connection(conn.clone())
            .health_config(HealthCheckConfig {
                check_interval_secs: 4,
                timeout_secs: 5,
                failure_threshold: 3,
                success_threshold: 1,
                ..HealthCheckConfig::default()
            })
            .connect_signal_tx(registry.connect_signal_sender())
            .build(),
    );
    registry.register(Arc::clone(&worker)).unwrap();

    let mut manager = WorkerManager::start_with_sink(
        Arc::clone(&registry),
        Arc::clone(&registry) as Arc<dyn HealthSink>,
        WorkerManagerConfig {
            default_check_interval_secs: 4,
            remove_unhealthy: UnhealthyRemovalScope::Disabled,
        },
        None,
    );
    wait_until(
        tokio::time::Instant::now() + Duration::from_secs(1),
        "registration probe did not ready worker",
        || worker.status() == WorkerStatus::Ready && conn.health_calls() == 1,
    )
    .await;

    tokio::time::sleep(Duration::from_secs(1)).await;

    // t=0: accelerated failure probe with 4 s interval < 5 s timeout retains the ordinary t=4 slot.
    let t0 = tokio::time::Instant::now();
    conn.set_healthy(false);
    assert!(worker.set_stall(Some(StallReason::Unreachable)));
    wait_until(
        t0 + Duration::from_millis(100),
        "t=0 veto did not trigger immediate failure probe",
        || conn.health_calls() == 2,
    )
    .await;

    // t=2: contact clears the veto; t=4 routine probe must not renew the cooldown to t=9.
    tokio::time::sleep_until(t0 + Duration::from_secs(2)).await;
    conn.set_healthy(true);
    assert!(worker.set_stall(None));

    tokio::time::sleep_until(t0 + Duration::from_secs(4) + Duration::from_millis(100)).await;
    assert_eq!(conn.health_calls(), 3);
    assert_eq!(worker.status(), WorkerStatus::Ready);

    // t=6: past t=0 + 5 s cooldown, a fresh veto must probe immediately rather than wait until t=8.
    tokio::time::sleep_until(t0 + Duration::from_secs(6)).await;
    assert_eq!(conn.health_calls(), 3);
    conn.set_healthy(false);
    assert!(worker.set_stall(Some(StallReason::Unreachable)));
    wait_until(
        t0 + Duration::from_secs(6) + Duration::from_millis(100),
        "ordinary t=4 probe after veto cleared renewed cooldown and delayed fresh t=6 veto",
        || conn.health_calls() == 4,
    )
    .await;

    manager.shutdown().await;
}

#[tokio::test(start_paused = true)]
async fn lag_rebuild_without_standing_veto_clears_queued_liveness_acceleration() {
    use crate::runtime::StallReason;

    let registry = Arc::new(WorkerRegistry::new());
    let conn = GatedProbeConnection::new(true, None, None);
    let worker: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("grpc://lag-clears-queued:1")
            .connection_mode(ConnectionMode::Grpc)
            .engine_connection(conn.clone())
            .health_config(HealthCheckConfig {
                check_interval_secs: 10,
                timeout_secs: 5,
                failure_threshold: 3,
                success_threshold: 1,
                ..HealthCheckConfig::default()
            })
            .connect_signal_tx(registry.connect_signal_sender())
            .build(),
    );
    registry.register(Arc::clone(&worker)).unwrap();

    let noise: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("grpc://lag-clears-queued-noise:1")
            .connection_mode(ConnectionMode::Grpc)
            .health_config(HealthCheckConfig {
                disable_health_check: true,
                ..HealthCheckConfig::default()
            })
            .build(),
    );
    noise.set_status(WorkerStatus::Ready);
    let noise_id = registry.register(noise).unwrap();

    let mut manager = WorkerManager::start_with_sink(
        Arc::clone(&registry),
        Arc::clone(&registry) as Arc<dyn HealthSink>,
        WorkerManagerConfig {
            default_check_interval_secs: 10,
            remove_unhealthy: UnhealthyRemovalScope::Disabled,
        },
        None,
    );
    wait_until(
        tokio::time::Instant::now() + Duration::from_secs(1),
        "registration probe did not ready worker",
        || worker.status() == WorkerStatus::Ready && conn.health_calls() == 1,
    )
    .await;

    let t0 = tokio::time::Instant::now();
    conn.set_healthy(false);
    assert!(worker.set_stall(Some(StallReason::Unreachable)));
    wait_until(
        t0 + Duration::from_millis(100),
        "t=0 veto did not trigger immediate failure probe",
        || conn.health_calls() == 2,
    )
    .await;

    tokio::time::sleep_until(t0 + Duration::from_secs(2)).await;
    conn.set_healthy(true);
    assert!(worker.set_stall(None));

    tokio::time::sleep_until(t0 + Duration::from_secs(3)).await;
    overflow_event_channel(&registry, &noise_id);

    tokio::time::sleep_until(t0 + Duration::from_secs(12) + Duration::from_millis(900)).await;
    assert_eq!(
        conn.health_calls(),
        2,
        "lag rebuild must replace the queued t=5 accelerated probe with the rebuilt t=13 interval deadline"
    );

    tokio::time::sleep_until(t0 + Duration::from_secs(13) + Duration::from_millis(100)).await;
    assert_eq!(conn.health_calls(), 3);

    tokio::time::sleep_until(t0 + Duration::from_secs(14)).await;
    conn.set_healthy(false);
    assert!(worker.set_stall(Some(StallReason::Unreachable)));
    wait_until(
        t0 + Duration::from_secs(14) + Duration::from_millis(100),
        "lag rebuild without a standing veto left queued acceleration set on the ordinary t=13 probe",
        || conn.health_calls() == 4,
    )
    .await;

    manager.shutdown().await;
}

#[tokio::test(start_paused = true)]
async fn non_probe_status_changed_ready_promotion_rechecks_unreachable_veto() {
    use crate::runtime::StallReason;

    let registry = Arc::new(WorkerRegistry::new());
    let conn = GatedProbeConnection::new(true, None, None);
    let worker: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("grpc://non-probe-ready-promotion:1")
            .connection_mode(ConnectionMode::Grpc)
            .engine_connection(conn.clone())
            .health_config(HealthCheckConfig {
                check_interval_secs: 60,
                timeout_secs: 5,
                failure_threshold: 1,
                success_threshold: 1,
                ..HealthCheckConfig::default()
            })
            .build(),
    );
    let worker_id = registry.register(Arc::clone(&worker)).unwrap();

    let mut manager = WorkerManager::start_with_sink(
        Arc::clone(&registry),
        Arc::clone(&registry) as Arc<dyn HealthSink>,
        WorkerManagerConfig {
            default_check_interval_secs: 60,
            remove_unhealthy: UnhealthyRemovalScope::Disabled,
        },
        None,
    );
    wait_until(
        tokio::time::Instant::now() + Duration::from_secs(1),
        "registration probe did not ready worker",
        || worker.status() == WorkerStatus::Ready && conn.health_calls() == 1,
    )
    .await;

    assert_eq!(
        registry.transition_status(&worker_id, WorkerStatus::NotReady),
        Some((WorkerStatus::Ready, WorkerStatus::NotReady))
    );
    tokio::time::sleep(Duration::from_millis(10)).await;

    assert!(worker
        .runtime_state()
        .expect("worker runtime")
        .set_stall(Some(StallReason::Unreachable)));
    tokio::time::sleep(Duration::from_millis(50)).await;
    assert_eq!(conn.health_calls(), 1);

    conn.set_healthy(false);
    assert_eq!(
        registry.transition_status(&worker_id, WorkerStatus::Ready),
        Some((WorkerStatus::NotReady, WorkerStatus::Ready))
    );
    wait_until(
        tokio::time::Instant::now() + Duration::from_millis(100),
        "non-probe Ready promotion while Unreachable did not trigger an immediate probe",
        || conn.health_calls() == 2 && worker.status() == WorkerStatus::NotReady,
    )
    .await;

    manager.shutdown().await;
}

#[tokio::test(start_paused = true)]
async fn status_bounce_before_accelerated_probe_preserves_liveness_cooldown() {
    use crate::runtime::StallReason;

    let registry = Arc::new(WorkerRegistry::new());
    let conn = GatedProbeConnection::new(true, None, None);
    let worker: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("grpc://bounce-preserves-cooldown:1")
            .connection_mode(ConnectionMode::Grpc)
            .engine_connection(conn.clone())
            .health_config(HealthCheckConfig {
                check_interval_secs: 60,
                timeout_secs: 5,
                failure_threshold: 3,
                success_threshold: 1,
                ..HealthCheckConfig::default()
            })
            .connect_signal_tx(registry.connect_signal_sender())
            .build(),
    );
    let worker_id = registry.register(Arc::clone(&worker)).unwrap();

    let mut manager = WorkerManager::start_with_sink(
        Arc::clone(&registry),
        Arc::clone(&registry) as Arc<dyn HealthSink>,
        WorkerManagerConfig {
            default_check_interval_secs: 60,
            remove_unhealthy: UnhealthyRemovalScope::Disabled,
        },
        None,
    );
    wait_until(
        tokio::time::Instant::now() + Duration::from_secs(1),
        "registration probe did not ready worker",
        || worker.status() == WorkerStatus::Ready && conn.health_calls() == 1,
    )
    .await;

    // t=0: accelerated failure leaves worker Ready and queues the next probe at t=5.
    let t0 = tokio::time::Instant::now();
    conn.set_healthy(false);
    assert!(worker.set_stall(Some(StallReason::Unreachable)));
    wait_until(
        t0 + Duration::from_millis(100),
        "t=0 veto did not trigger immediate failure probe",
        || conn.health_calls() == 2,
    )
    .await;

    // Bounce Ready -> NotReady -> Ready before t=5 while the accelerated deadline stays scheduled.
    tokio::time::sleep_until(t0 + Duration::from_secs(1)).await;
    assert_eq!(
        registry.transition_status(&worker_id, WorkerStatus::NotReady),
        Some((WorkerStatus::Ready, WorkerStatus::NotReady))
    );

    tokio::time::sleep_until(t0 + Duration::from_secs(2)).await;
    conn.set_healthy(true);
    assert_eq!(
        registry.transition_status(&worker_id, WorkerStatus::Ready),
        Some((WorkerStatus::NotReady, WorkerStatus::Ready))
    );

    tokio::time::sleep_until(t0 + Duration::from_secs(4) + Duration::from_millis(900)).await;
    assert_eq!(conn.health_calls(), 2);

    wait_until(
        t0 + Duration::from_secs(5) + Duration::from_millis(100),
        "accelerated t=5 probe did not pass after Ready -> NotReady -> Ready bounce",
        || conn.health_calls() == 3 && worker.stall_reason().is_none(),
    )
    .await;

    // t=8: fresh veto must wait until t=10 (5 s after the accelerated t=5 launch).
    tokio::time::sleep_until(t0 + Duration::from_secs(8)).await;
    conn.set_healthy(false);
    assert!(worker.set_stall(Some(StallReason::Unreachable)));

    tokio::time::sleep_until(t0 + Duration::from_secs(9) + Duration::from_millis(900)).await;
    assert_eq!(
        conn.health_calls(),
        3,
        "t=8 veto must honor the 5 s cooldown from the accelerated t=5 probe until t=10"
    );

    wait_until(
        t0 + Duration::from_secs(10) + Duration::from_millis(100),
        "deferred t=8 veto did not probe at t=10",
        || conn.health_calls() == 4,
    )
    .await;

    manager.shutdown().await;
}

#[tokio::test(start_paused = true)]
async fn contact_probe_overwriting_queued_deadline_does_not_renew_liveness_cooldown() {
    use crate::runtime::StallReason;

    let registry = Arc::new(WorkerRegistry::new());
    let conn = GatedProbeConnection::new(true, None, None);
    let worker: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("grpc://contact-overwrites-queued:1")
            .connection_mode(ConnectionMode::Grpc)
            .engine_connection(conn.clone())
            .health_config(HealthCheckConfig {
                check_interval_secs: 60,
                timeout_secs: 5,
                failure_threshold: 3,
                success_threshold: 1,
                ..HealthCheckConfig::default()
            })
            .connect_signal_tx(registry.connect_signal_sender())
            .build(),
    );
    let worker_id = registry.register(Arc::clone(&worker)).unwrap();

    let mut manager = WorkerManager::start_with_sink(
        Arc::clone(&registry),
        Arc::clone(&registry) as Arc<dyn HealthSink>,
        WorkerManagerConfig {
            default_check_interval_secs: 60,
            remove_unhealthy: UnhealthyRemovalScope::Disabled,
        },
        None,
    );
    wait_until(
        tokio::time::Instant::now() + Duration::from_secs(1),
        "registration probe did not ready worker",
        || worker.status() == WorkerStatus::Ready && conn.health_calls() == 1,
    )
    .await;

    // t=0: accelerated failure leaves worker Ready and queues the next probe at t=5.
    let t0 = tokio::time::Instant::now();
    conn.set_healthy(false);
    assert!(worker.set_stall(Some(StallReason::Unreachable)));
    wait_until(
        t0 + Duration::from_millis(100),
        "t=0 veto did not trigger immediate failure probe",
        || conn.health_calls() == 2,
    )
    .await;

    // t=1: move to NotReady while the queued t=5 deadline stays scheduled.
    tokio::time::sleep_until(t0 + Duration::from_secs(1)).await;
    assert_eq!(
        registry.transition_status(&worker_id, WorkerStatus::NotReady),
        Some((WorkerStatus::Ready, WorkerStatus::NotReady))
    );

    // t=2: contact while NotReady queues a contact probe at t=2; promoting back to Ready before
    // yielding makes it launch as Ready with a non-matching scheduled_due, so it must not renew
    // not_before to t=7.
    tokio::time::sleep_until(t0 + Duration::from_secs(2)).await;
    assert_eq!(worker.stall_reason(), Some(StallReason::Unreachable));
    conn.set_healthy(true);
    liveness::on_contact(&worker);
    assert_eq!(worker.stall_reason(), None);
    assert_eq!(
        registry.transition_status(&worker_id, WorkerStatus::Ready),
        Some((WorkerStatus::NotReady, WorkerStatus::Ready))
    );

    wait_until(
        t0 + Duration::from_secs(2) + Duration::from_millis(100),
        "t=2 contact probe did not run immediately",
        || conn.health_calls() == 3 && worker.status() == WorkerStatus::Ready,
    )
    .await;

    // t=3: fresh veto must wait for the original t=0 cooldown until t=5, not t=7.
    tokio::time::sleep_until(t0 + Duration::from_secs(3)).await;
    conn.set_healthy(false);
    assert!(worker.set_stall(Some(StallReason::Unreachable)));

    tokio::time::sleep_until(t0 + Duration::from_secs(4) + Duration::from_millis(900)).await;
    assert_eq!(
        conn.health_calls(),
        3,
        "t=3 veto must wait for the original t=0 cooldown until t=5"
    );

    wait_until(
        t0 + Duration::from_secs(5) + Duration::from_millis(100),
        "t=3 veto did not probe at t=5 (contact probe must not renew cooldown to t=7)",
        || conn.health_calls() == 4,
    )
    .await;

    manager.shutdown().await;
}
