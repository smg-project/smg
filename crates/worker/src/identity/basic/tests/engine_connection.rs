//! The worker's engine connection: made once through the connector the worker was built with,
//! refused without one, kept by a rebuild.

use std::{
    any::Any,
    collections::{HashMap, VecDeque},
    future::pending,
    sync::{
        atomic::{AtomicUsize, Ordering},
        Arc, Mutex,
    },
    time::Duration,
};

use async_trait::async_trait;
use tokio::{
    sync::{Notify, OnceCell},
    time::Instant,
};

use crate::{
    common_proto::KvEventBatch,
    connection::engine::{
        AdminAnswer, ConnectorDefault, EngineConnectError, EngineConnection, EngineConnectionCache,
        EngineConnector, HealthAnswer, LoadRecordStream, ZmqLink, NO_ENGINE_CONNECTOR,
    },
    health::{
        circuit_breaker::CircuitState,
        manager::{read_kv_engine_id_for_test, WorkerManager, WorkerManagerConfig},
        resilience::ResolvedResilience,
    },
    identity::{
        basic::{BasicWorker, Worker, WorkerMetadata, GRPC_CONNECT_FAILED},
        builder::BasicWorkerBuilder,
        error::{WorkerError, WorkerResult},
        metadata::{
            KEYED_GRPC_NEEDS_EXPLICIT_TLS_URL, KEYED_GRPC_NEEDS_TLS, KEYED_GRPC_TLS_DOWNGRADE,
            UNSENT_KEY,
        },
    },
    settings::UnhealthyRemovalScope,
    test_support::{no_health_check, CountingConnector, NoEngine, WorkerRegistry},
    worker::{
        ConnectionMode, EngineDial, HealthCheckConfig, ProfileOptions, RuntimeType,
        WorkerLoadResponse, WorkerSpec, WorkerStatus, WorkerType,
    },
};

fn grpc_worker() -> BasicWorkerBuilder {
    BasicWorkerBuilder::new("grpc://engine:50051")
        .connection_mode(ConnectionMode::Grpc)
        .health_config(no_health_check())
}

#[test]
fn a_worker_prepares_its_grpc_key_once_per_registration() {
    let mut worker: Arc<dyn Worker> = Arc::new(grpc_worker().build());
    for (key, carried, unsent) in [
        ("first", Some("first"), false),
        ("replacement", Some("replacement"), false),
        ("", None, false),
        ("invalid ", None, true),
    ] {
        let builder: BasicWorkerBuilder = BasicWorkerBuilder::carrying(&worker);
        worker = Arc::new(builder.api_key(key).build());
        let prepare = || EngineDial::for_worker(worker.as_ref());
        if unsent {
            assert_eq!(prepare().expect_err("refused"), UNSENT_KEY);
            continue;
        }
        let first = prepare().expect("accepted");
        let second = prepare().expect("reused");
        assert_eq!(first.api_key(), carried);
        assert_eq!(
            first.api_key().map(str::as_ptr),
            second.api_key().map(str::as_ptr)
        );
    }
    let builder: BasicWorkerBuilder = BasicWorkerBuilder::new("http://engine:50051");
    let http = builder.api_key("local").build();
    assert!(EngineDial::for_worker(&http).is_err());
}

#[tokio::test]
async fn a_grpc_worker_connects_once_through_its_connector() {
    let connector = Arc::new(CountingConnector::default());
    let worker = grpc_worker()
        .engine_connector(Arc::clone(&connector) as Arc<dyn EngineConnector>)
        .build();
    assert!(worker.engine_connection_if_initialized().is_none());

    let first = worker.engine_connection().await.unwrap().unwrap();
    let second = worker.engine_connection().await.unwrap().unwrap();
    assert_eq!(connector.connects(), 1);
    assert!(Arc::ptr_eq(&first, &second));

    let typed = Arc::clone(&first)
        .downcast_arc::<NoEngine>()
        .expect("the connector's own type");
    assert!(std::ptr::addr_eq(Arc::as_ptr(&typed), Arc::as_ptr(&first)));
}

#[tokio::test]
async fn a_grpc_worker_connects_with_its_api_key() {
    for (key, expected) in [
        (Some("made-up-key"), Some("made-up-key")),
        (Some(""), None),
        (None, None),
    ] {
        let connector = Arc::new(CountingConnector::default());
        let mut builder =
            grpc_worker().engine_connector(Arc::clone(&connector) as Arc<dyn EngineConnector>);
        if let Some(key) = key {
            builder = builder.api_key(key);
        }
        let worker = builder.build();
        let connected = worker.engine_connection().await.expect("the connection");
        assert!(connected.is_some(), "a gRPC worker makes a connection");
        assert_eq!(connector.keys(), [expected.map(str::to_owned)]);
        assert_eq!(worker.api_key().map(String::as_str), expected);
        assert_eq!(worker.metadata().spec.api_key.as_deref(), expected);
    }
}

#[tracing_test::traced_test]
#[tokio::test]
async fn a_malformed_grpc_key_refuses_both_new_and_cached_connections() {
    for key in [
        "made-up-key ",
        "made-up-key\t",
        "made-up\nkey",
        "made-up\u{7f}",
    ] {
        let connector = Arc::new(CountingConnector::default());
        let builder = || {
            grpc_worker()
                .engine_connector(Arc::clone(&connector) as Arc<dyn EngineConnector>)
                .api_key(key)
        };
        for worker in [
            builder().build(),
            builder().engine_connection(NoEngine).build(),
        ] {
            assert!(worker.engine_connection_if_initialized().is_none());
            let error = worker.engine_connection().await.err().expect("refused");
            assert!(error.to_string().contains(UNSENT_KEY), "{error}");
            assert!(!error.to_string().contains("made-up"));
        }
        assert_eq!(connector.connects(), 0);
    }
    assert!(!logs_contain("made-up"));
}

#[tokio::test]
async fn a_grpc_worker_built_without_a_connector_refuses_its_connect() {
    let worker = grpc_worker().build();

    let refusal = worker
        .engine_connection()
        .await
        .err()
        .expect("no connector, no connect");
    assert!(
        matches!(
            &refusal,
            WorkerError::ConnectRefused { reason, .. } if reason.contains(NO_ENGINE_CONNECTOR)
        ),
        "{refusal}"
    );
    assert!(worker.engine_connection_if_initialized().is_none());
}

#[derive(Debug, Default)]
struct Unanswered {
    connects: AtomicUsize,
}

#[async_trait]
impl EngineConnector for Unanswered {
    async fn connect_grpc(
        &self,
        _: &str,
        _: RuntimeType,
    ) -> Result<Arc<dyn EngineConnection>, EngineConnectError> {
        self.connects.fetch_add(1, Ordering::SeqCst);
        tokio::time::sleep(Duration::from_millis(300)).await;
        Err(EngineConnectError::failed("no answer within the bound"))
    }

    async fn connect_zmq(&self, _: ZmqLink) -> Result<Arc<dyn EngineConnection>, String> {
        Err("a gRPC connector".to_string())
    }

    async fn dial_grpc(&self, _: &str, _: Duration) -> Result<(), String> {
        Ok(())
    }
}

#[tokio::test(start_paused = true)]
async fn the_acquisitions_queued_behind_a_failed_connect_take_its_failure() {
    let connector = Arc::new(Unanswered::default());
    let worker = grpc_worker()
        .engine_connector(Arc::clone(&connector) as Arc<dyn EngineConnector>)
        .build();
    let refused = |refusal: Option<WorkerError>| {
        let refusal = refusal.expect("no engine answers");
        assert!(
            matches!(
                &refusal,
                WorkerError::ConnectionFailed { reason, .. } if reason.contains("no answer within")
            ),
            "{refusal}"
        );
    };

    let (first, second, third) = tokio::join!(
        worker.engine_connection(),
        worker.engine_connection(),
        worker.engine_connection(),
    );
    for refusal in [first, second, third] {
        refused(refusal.err());
    }
    assert_eq!(connector.connects.load(Ordering::SeqCst), 1);

    refused(worker.engine_connection().await.err());
    assert_eq!(connector.connects.load(Ordering::SeqCst), 2);
    assert!(worker.engine_connection_if_initialized().is_none());
}

#[derive(Debug, Default)]
struct RefusesFirst(AtomicUsize);

#[async_trait]
impl EngineConnector for RefusesFirst {
    async fn connect_grpc(
        &self,
        _: &str,
        _: RuntimeType,
    ) -> Result<Arc<dyn EngineConnection>, EngineConnectError> {
        Err(EngineConnectError::not_dialed("the worker hands its dial"))
    }

    async fn connect_grpc_with(
        &self,
        _: &str,
        _: RuntimeType,
        _: &EngineDial,
    ) -> Result<Arc<dyn EngineConnection>, EngineConnectError> {
        if self.0.fetch_add(1, Ordering::SeqCst) == 0 {
            return Err(EngineConnectError::not_dialed("no TLS settings"));
        }
        Err(EngineConnectError::failed("connection refused"))
    }

    async fn connect_zmq(&self, _: ZmqLink) -> Result<Arc<dyn EngineConnection>, String> {
        Err("a gRPC connector".to_string())
    }

    async fn dial_grpc(&self, _: &str, _: Duration) -> Result<(), String> {
        Ok(())
    }
}

#[tokio::test]
async fn a_connect_refused_without_a_dial_is_told_from_one_that_failed() {
    let worker = grpc_worker()
        .engine_connector(Arc::new(RefusesFirst::default()) as Arc<dyn EngineConnector>)
        .build();

    let refused = worker.engine_connection().await.err().expect("no engine");
    assert!(
        matches!(
            &refused,
            WorkerError::ConnectRefused { reason, .. }
                if *reason == format!("{GRPC_CONNECT_FAILED}no TLS settings")
        ),
        "{refused:?}"
    );
    let failed = worker.engine_connection().await.err().expect("no engine");
    assert!(
        matches!(
            &failed,
            WorkerError::ConnectionFailed { reason, .. }
                if *reason == format!("{GRPC_CONNECT_FAILED}connection refused")
        ),
        "{failed:?}"
    );

    let probed = grpc_worker()
        .engine_connector(Arc::new(RefusesFirst::default()) as Arc<dyn EngineConnector>)
        .build();
    assert!(read_kv_engine_id_for_test(&probed).await.is_err());
    let after_probe = probed.engine_connection().await.err().expect("no engine");
    assert!(
        matches!(
            &after_probe,
            WorkerError::ConnectionFailed { reason, .. }
                if *reason == format!("{GRPC_CONNECT_FAILED}connection refused")
        ),
        "a refused probe must not mask a later dial failure: {after_probe:?}"
    );
}

#[tokio::test(start_paused = true)]
async fn concurrent_refused_connects_do_not_poison_queued_callers() {
    #[derive(Debug, Default)]
    struct SlowRefusal(AtomicUsize);

    #[async_trait]
    impl EngineConnector for SlowRefusal {
        async fn connect_grpc(
            &self,
            _: &str,
            _: RuntimeType,
        ) -> Result<Arc<dyn EngineConnection>, EngineConnectError> {
            self.0.fetch_add(1, Ordering::SeqCst);
            tokio::time::sleep(Duration::from_millis(300)).await;
            Err(EngineConnectError::not_dialed("no TLS settings"))
        }

        async fn connect_zmq(&self, _: ZmqLink) -> Result<Arc<dyn EngineConnection>, String> {
            Err("a gRPC connector".to_string())
        }

        async fn dial_grpc(&self, _: &str, _: Duration) -> Result<(), String> {
            Ok(())
        }
    }

    let connector = Arc::new(SlowRefusal::default());
    let worker = grpc_worker()
        .engine_connector(Arc::clone(&connector) as Arc<dyn EngineConnector>)
        .build();
    let (first, second, third) = tokio::join!(
        worker.engine_connection(),
        worker.engine_connection(),
        worker.engine_connection(),
    );
    for result in [first, second, third] {
        let err = result.err().expect("refused");
        assert!(
            matches!(
                &err,
                WorkerError::ConnectRefused { reason, .. } if reason.contains("no TLS settings")
            ),
            "queued callers behind a NotDialed error must stay ConnectRefused: {err:?}"
        );
    }
    assert_eq!(connector.0.load(Ordering::SeqCst), 3);
}

#[tokio::test]
async fn a_zmq_worker_built_without_a_connector_refuses_its_connect() {
    let worker = <BasicWorkerBuilder>::new("ipc://engine.ipc")
        .connection_mode(ConnectionMode::Zmq)
        .health_config(no_health_check())
        .build();

    let refusal = worker
        .engine_connection()
        .await
        .err()
        .expect("no connector, no connect");
    assert!(
        matches!(
            &refusal,
            WorkerError::ConnectionFailed { url, reason }
                if url == "ipc://engine.ipc" && reason == NO_ENGINE_CONNECTOR
        ),
        "{refusal}"
    );
    assert!(!worker.zmq_health_check(), "a probe reads not ready");
    assert!(
        worker.zmq_connect_abort.load_full().is_none(),
        "no driver starts without a connector"
    );
    assert!(worker.engine_connection_if_initialized().is_none());
}

#[tokio::test]
async fn a_zmq_worker_built_without_a_connector_names_it_at_its_health_check() {
    let worker = <BasicWorkerBuilder>::new("ipc://engine.ipc")
        .connection_mode(ConnectionMode::Zmq)
        .build();

    let refusal = worker
        .check_health_async()
        .await
        .expect_err("no connector, no health");
    assert!(
        matches!(
            &refusal,
            WorkerError::ConnectionFailed { url, reason }
                if url == "ipc://engine.ipc" && reason == NO_ENGINE_CONNECTOR
        ),
        "{refusal}"
    );
    assert!(
        worker.zmq_connect_abort.load_full().is_none(),
        "the check starts no driver either"
    );
}

#[tokio::test]
async fn a_zmq_worker_handed_its_connection_is_healthy_without_a_connector() {
    let worker = <BasicWorkerBuilder>::new("ipc://engine.ipc")
        .connection_mode(ConnectionMode::Zmq)
        .engine_connection(NoEngine)
        .build();

    worker
        .check_health_async()
        .await
        .expect("the handed connection is alive");
    assert!(worker.engine_connection().await.is_ok());
    assert!(
        worker.zmq_connect_abort.load_full().is_none(),
        "the check starts no driver"
    );
}

#[tokio::test]
async fn a_rebuild_keeps_the_engine_connector() {
    let connector = Arc::new(CountingConnector::default());
    let worker: Arc<dyn Worker> = Arc::new(
        grpc_worker()
            .engine_connector(Arc::clone(&connector) as Arc<dyn EngineConnector>)
            .build(),
    );

    let rebuilt = <BasicWorkerBuilder>::carrying(&worker).build();
    assert!(rebuilt.engine_connection().await.unwrap().is_some());
    assert_eq!(connector.connects(), 1);
}

#[tokio::test]
async fn the_rank_workers_of_a_zmq_group_connect_once_between_them() {
    let connector = Arc::new(CountingConnector::default());
    let slot = Arc::new(EngineConnectionCache::new(OnceCell::new()));
    let ranks: Vec<_> = (0..3)
        .map(|rank| {
            <BasicWorkerBuilder>::new("ipc:///tmp/smg-zmq/group.ipc")
                .connection_mode(ConnectionMode::Zmq)
                .dp_config(rank, 3)
                .engine_connector(Arc::clone(&connector) as Arc<dyn EngineConnector>)
                .shared_engine_connection(Arc::clone(&slot))
                .build()
        })
        .collect();

    for rank in &ranks {
        assert!(!rank.zmq_health_check(), "the handshake has not landed");
    }
    while ranks[0].engine_connection_if_initialized().is_none() {
        tokio::task::yield_now().await;
    }

    assert_eq!(connector.connects(), 1);
    let first = ranks[0].engine_connection_if_initialized().unwrap();
    for rank in &ranks {
        assert!(rank.zmq_health_check());
        let connection = rank.engine_connection_if_initialized().unwrap();
        assert!(Arc::ptr_eq(&connection, &first));
    }

    ranks[1].engine_connection.evict(&slot.load_full());
    for rank in &ranks {
        assert!(rank.engine_connection_if_initialized().is_none());
    }
}

#[tokio::test]
async fn grpc_engine_connection_fails_closed_when_pool_tls_guard_turns_stale_during_connect() {
    use std::collections::{HashMap, HashSet};

    use crate::{
        connection::{
            backend_tls::{PoolBackendTlsRegistry, PoolTlsPolicyGuard},
            http_client::STALE_POOL_TLS_POLICY,
        },
        inference_pool::InferencePoolKey,
    };

    #[derive(Debug)]
    struct RevokingConnector {
        registry: Arc<PoolBackendTlsRegistry>,
        connects: AtomicUsize,
    }

    #[async_trait]
    impl EngineConnector for RevokingConnector {
        async fn connect_grpc(
            &self,
            _: &str,
            _: RuntimeType,
        ) -> Result<Arc<dyn EngineConnection>, EngineConnectError> {
            self.connects.fetch_add(1, Ordering::SeqCst);
            // Simulate pool policy revoking plaintext mid-dial before connect returns Ok.
            self.registry
                .replace_snapshot(HashMap::new(), HashSet::new());
            Ok(Arc::new(NoEngine))
        }

        async fn connect_zmq(&self, _: ZmqLink) -> Result<Arc<dyn EngineConnection>, String> {
            Err("a gRPC connector".to_string())
        }

        async fn dial_grpc(&self, _: &str, _: Duration) -> Result<(), String> {
            Ok(())
        }
    }

    let registry = Arc::new(PoolBackendTlsRegistry::new());
    let pool_key = InferencePoolKey::new("ml", "grpc-pool").unwrap();
    registry.replace_snapshot(HashMap::new(), HashSet::from([pool_key.clone()]));

    let connector = Arc::new(RevokingConnector {
        registry: Arc::clone(&registry),
        connects: AtomicUsize::new(0),
    });
    let worker = grpc_worker()
        .engine_connector(Arc::clone(&connector) as Arc<dyn EngineConnector>)
        .http_client_policy_guard(PoolTlsPolicyGuard::plaintext(registry, pool_key))
        .build();

    let first_err = worker
        .engine_connection()
        .await
        .err()
        .expect("revoking plaintext during connect_grpc must fail closed");
    assert!(
        matches!(
            &first_err,
            WorkerError::ConnectRefused { reason, .. } if reason == STALE_POOL_TLS_POLICY
        ),
        "expected STALE_POOL_TLS_POLICY, got {first_err:?}"
    );
    assert!(
        worker.engine_connection.load_full().get().is_none(),
        "connection opened under superseded policy must not be cached in the cell"
    );
    assert_eq!(connector.connects.load(Ordering::SeqCst), 1);

    let second_err = worker
        .engine_connection()
        .await
        .err()
        .expect("stale worker must fail at entry check");
    assert!(
        matches!(
            &second_err,
            WorkerError::ConnectRefused { reason, .. } if reason == STALE_POOL_TLS_POLICY
        ),
        "expected STALE_POOL_TLS_POLICY, got {second_err:?}"
    );
    assert_eq!(connector.connects.load(Ordering::SeqCst), 1);

    // Restoring plaintext makes `engine_connection_if_initialized()` read the cell directly; an
    // empty result confirms the revoked connection was dropped, not hidden behind the stale guard.
    connector.registry.replace_snapshot(
        HashMap::new(),
        HashSet::from([InferencePoolKey::new("ml", "grpc-pool").unwrap()]),
    );
    assert!(
        worker.engine_connection_if_initialized().is_none(),
        "restoring plaintext must still see an empty connection cell"
    );
}

#[tokio::test]
async fn a_keyed_grpcs_worker_honors_a_tls_capable_connector() {
    let tls = Arc::new(CountingConnector::default().with_tls());
    let worker: Arc<dyn Worker> = Arc::new(
        <BasicWorkerBuilder>::new("grpcs://engine:50051")
            .connection_mode(ConnectionMode::Grpc)
            .health_config(no_health_check())
            .api_key("worker-key")
            .engine_connector(Arc::clone(&tls) as Arc<dyn EngineConnector>)
            .build(),
    );

    assert!(worker.engine_connector().is_some());
    assert_eq!(
        EngineDial::for_worker(worker.as_ref())
            .expect("TLS-capable connector accepts keyed grpcs://")
            .api_key(),
        Some("worker-key")
    );
    assert!(worker.engine_connection().await.unwrap().is_some());
    assert_eq!(tls.connects(), 1);
    assert_eq!(tls.keys(), [Some("worker-key".to_owned())]);

    assert_eq!(
        <BasicWorkerBuilder>::check_replacement_key(worker.as_ref(), "next-key"),
        Ok(())
    );
    assert_eq!(
        <BasicWorkerBuilder>::check_replacement_key(worker.as_ref(), "bad "),
        Err(UNSENT_KEY)
    );
    let rebuilt = <BasicWorkerBuilder>::carrying(&worker)
        .api_key("next-key")
        .build();
    assert!(rebuilt.engine_connector().is_some());
    assert_eq!(
        EngineDial::for_worker(&rebuilt)
            .expect("rebuilt worker keeps TLS connector")
            .api_key(),
        Some("next-key")
    );

    let dp_tls = Arc::new(CountingConnector::default().with_tls());
    let dp_worker = <BasicWorkerBuilder>::new("grpcs://engine:50051")
        .connection_mode(ConnectionMode::Grpc)
        .dp_config(0, 2)
        .api_key("dp-key")
        .engine_connector(Arc::clone(&dp_tls) as Arc<dyn EngineConnector>)
        .build();
    assert_eq!(
        EngineDial::for_worker(&dp_worker)
            .expect("DP-aware keyed grpcs:// passes")
            .api_key(),
        Some("dp-key")
    );
    assert!(dp_worker.engine_connection().await.unwrap().is_some());
    assert_eq!(dp_tls.keys(), [Some("dp-key".to_owned())]);

    let discovered = <BasicWorkerBuilder>::new("grpcs://engine:50051")
        .connection_mode(ConnectionMode::Grpc)
        .discovery_api_key("grpcs://engine:50051", "disc-key")
        .engine_connector(Arc::clone(&tls) as Arc<dyn EngineConnector>)
        .build();
    assert_eq!(
        EngineDial::for_worker(&discovered)
            .expect("discovered keyed grpcs:// passes with TLS connector")
            .api_key(),
        Some("disc-key")
    );

    struct TlsDefault;
    impl ConnectorDefault for TlsDefault {
        fn default_connector() -> Option<Arc<dyn EngineConnector>> {
            Some(Arc::new(CountingConnector::default().with_tls()))
        }
    }
    let defaulted: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::<TlsDefault>::new("grpcs://engine:50051")
            .connection_mode(ConnectionMode::Grpc)
            .api_key("default-key")
            .build(),
    );
    assert!(defaulted.engine_connector().is_some());
    assert_eq!(
        EngineDial::for_worker(defaulted.as_ref())
            .expect("default TLS connector accepts keyed grpcs://")
            .api_key(),
        Some("default-key")
    );
    assert_eq!(
        BasicWorkerBuilder::<TlsDefault>::check_replacement_key(defaulted.as_ref(), "rotated"),
        Ok(())
    );
}

#[tokio::test]
async fn a_keyed_grpcs_worker_refuses_plaintext_absent_or_mismatched_inputs() {
    let plain = Arc::new(CountingConnector::default());
    let tls = Arc::new(CountingConnector::default().with_tls());

    let plain_worker: Arc<dyn Worker> = Arc::new(
        <BasicWorkerBuilder>::new("grpcs://engine:50051")
            .connection_mode(ConnectionMode::Grpc)
            .api_key("worker-key")
            .engine_connection(NoEngine)
            .engine_connector(Arc::clone(&plain) as Arc<dyn EngineConnector>)
            .build(),
    );
    let absent_worker: Arc<dyn Worker> = Arc::new(
        <BasicWorkerBuilder>::new("grpcs://engine:50051")
            .connection_mode(ConnectionMode::Grpc)
            .api_key("worker-key")
            .engine_connection(NoEngine)
            .build(),
    );
    for refused in [&plain_worker, &absent_worker] {
        assert!(refused.engine_connector().is_none());
        assert!(refused.engine_connection_if_initialized().is_none());
        assert_eq!(
            EngineDial::for_worker(refused.as_ref()).expect_err("refused"),
            KEYED_GRPC_NEEDS_TLS
        );
        assert_eq!(
            <BasicWorkerBuilder>::check_replacement_key(refused.as_ref(), "next-key"),
            Err(KEYED_GRPC_NEEDS_TLS)
        );
        let err = refused.engine_connection().await.err().expect("refused");
        assert!(err.to_string().contains(KEYED_GRPC_NEEDS_TLS), "{err}");
    }
    assert_eq!(plain.connects(), 0);

    let keyless_plain: Arc<dyn Worker> = Arc::new(
        <BasicWorkerBuilder>::new("grpcs://engine:50051")
            .connection_mode(ConnectionMode::Grpc)
            .engine_connector(Arc::clone(&plain) as Arc<dyn EngineConnector>)
            .build(),
    );
    assert_eq!(
        <BasicWorkerBuilder>::check_replacement_key(keyless_plain.as_ref(), "next-key"),
        Err(KEYED_GRPC_NEEDS_TLS)
    );

    let tls_worker: Arc<dyn Worker> = Arc::new(
        <BasicWorkerBuilder>::new("grpcs://engine:50051")
            .connection_mode(ConnectionMode::Grpc)
            .api_key("worker-key")
            .engine_connector(Arc::clone(&tls) as Arc<dyn EngineConnector>)
            .build(),
    );
    let downgraded = <BasicWorkerBuilder>::carrying(&tls_worker)
        .engine_connector(Arc::clone(&plain) as Arc<dyn EngineConnector>)
        .build();
    assert!(downgraded.engine_connector().is_none());
    assert_eq!(
        EngineDial::for_worker(&downgraded).expect_err("downgrade refused"),
        KEYED_GRPC_NEEDS_TLS
    );

    for (url, mode) in [
        ("GRPCS://engine:50051", ConnectionMode::Grpc),
        ("Grpcs://engine:50051", ConnectionMode::Grpc),
        ("grpcs:engine:50051", ConnectionMode::Grpc),
        (" grpcs://engine:50051", ConnectionMode::Grpc),
        ("https://engine:50051", ConnectionMode::Grpc),
        ("grpcs://engine:50051", ConnectionMode::Http),
        ("grpcs://engine:50051", ConnectionMode::Zmq),
    ] {
        let worker: Arc<dyn Worker> = Arc::new(
            <BasicWorkerBuilder>::new(url)
                .connection_mode(mode)
                .api_key("worker-key")
                .engine_connection(NoEngine)
                .engine_connector(Arc::clone(&tls) as Arc<dyn EngineConnector>)
                .build(),
        );
        assert!(worker.engine_connector().is_none(), "{url} {mode}");
        assert!(
            worker.engine_connection_if_initialized().is_none(),
            "{url} {mode}"
        );
        assert!(
            EngineDial::for_worker(worker.as_ref()).is_err(),
            "{url} {mode}"
        );
        assert!(
            <BasicWorkerBuilder>::check_replacement_key(worker.as_ref(), "next-key").is_err(),
            "{url} {mode}"
        );
    }

    let keyless_http: Arc<dyn Worker> = Arc::new(
        <BasicWorkerBuilder>::new("grpcs://engine:50051")
            .connection_mode(ConnectionMode::Http)
            .engine_connector(Arc::clone(&tls) as Arc<dyn EngineConnector>)
            .build(),
    );
    assert!(
        <BasicWorkerBuilder>::check_replacement_key(keyless_http.as_ref(), "next-key").is_err()
    );

    for (original, connector) in [
        (
            "grpcs://engine:50051",
            Arc::clone(&plain) as Arc<dyn EngineConnector>,
        ),
        (
            "GRPCS://engine:50051",
            Arc::clone(&tls) as Arc<dyn EngineConnector>,
        ),
        ("engine:50051", Arc::clone(&tls) as Arc<dyn EngineConnector>),
    ] {
        let worker = <BasicWorkerBuilder>::new("grpcs://engine:50051")
            .connection_mode(ConnectionMode::Grpc)
            .discovery_api_key(original, "disc-key")
            .engine_connector(connector)
            .build();
        assert!(worker.api_key().is_none(), "{original}");
        assert!(worker.engine_connector().is_none(), "{original}");
        assert!(EngineDial::for_worker(&worker).is_err(), "{original}");
    }

    let bad_header = <BasicWorkerBuilder>::new("grpcs://engine:50051")
        .connection_mode(ConnectionMode::Grpc)
        .api_key("worker-key ")
        .engine_connector(Arc::clone(&tls) as Arc<dyn EngineConnector>)
        .build();
    assert!(bad_header.engine_connector().is_none());
    assert_eq!(
        EngineDial::for_worker(&bad_header).expect_err("malformed key refused"),
        UNSENT_KEY
    );

    let mut bad_base_spec = WorkerSpec::new("grpcs://engine:50051@0");
    bad_base_spec.connection_mode = ConnectionMode::Grpc;
    bad_base_spec.dp_base_url = Some("GRPCS://engine:50051".to_string());
    bad_base_spec.api_key = Some("worker-key".to_string());
    let bad_base = <BasicWorkerBuilder>::from_spec(bad_base_spec)
        .engine_connector(Arc::clone(&tls) as Arc<dyn EngineConnector>)
        .build();
    assert!(bad_base.engine_connector().is_none());
    assert_eq!(
        EngineDial::for_worker(&bad_base).expect_err("uppercase dp_base_url refused"),
        KEYED_GRPC_NEEDS_EXPLICIT_TLS_URL
    );

    assert_eq!(tls.connects(), 0);
}

#[derive(Debug)]
struct KeyedWorker {
    worker: BasicWorker,
    key: String,
}

#[async_trait]
impl Worker for KeyedWorker {
    fn as_any(&self) -> &dyn Any {
        self
    }
    fn url(&self) -> &str {
        self.worker.url()
    }
    fn api_key(&self) -> Option<&String> {
        Some(&self.key)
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
    fn engine_connector(&self) -> Option<Arc<dyn EngineConnector>> {
        self.worker.engine_connector()
    }
    async fn check_health_async(&self) -> WorkerResult<()> {
        self.worker.check_health_async().await
    }
    async fn engine_connection(&self) -> WorkerResult<Option<Arc<dyn EngineConnection>>> {
        self.worker.engine_connection().await
    }
}

#[tokio::test]
async fn a_keyed_grpcs_worker_rejects_plaintext_dial_target_downgrades() {
    struct TlsDefault;
    impl ConnectorDefault for TlsDefault {
        fn default_connector() -> Option<Arc<dyn EngineConnector>> {
            Some(Arc::new(CountingConnector::default().with_tls()))
        }
    }

    let tls = Arc::new(CountingConnector::default().with_tls());

    let original_downgrade: Arc<dyn Worker> = Arc::new(
        <BasicWorkerBuilder>::new("grpc://engine:50051")
            .connection_mode(ConnectionMode::Grpc)
            .discovery_api_key("grpcs://engine:50051", "disc-key")
            .engine_connection(NoEngine)
            .engine_connector(Arc::clone(&tls) as Arc<dyn EngineConnector>)
            .build(),
    );
    assert!(original_downgrade.api_key().is_none());

    let mut dp_downgrade_spec = WorkerSpec::new("grpcs://engine:50051@0");
    dp_downgrade_spec.connection_mode = ConnectionMode::Grpc;
    dp_downgrade_spec.dp_base_url = Some("grpc://engine:50051".to_string());
    dp_downgrade_spec.api_key = Some("worker-key".to_string());
    let dp_downgrade: Arc<dyn Worker> = Arc::new(
        <BasicWorkerBuilder>::from_spec(dp_downgrade_spec)
            .engine_connection(NoEngine)
            .engine_connector(Arc::clone(&tls) as Arc<dyn EngineConnector>)
            .build(),
    );

    let mut disc_dp_spec = WorkerSpec::new("grpcs://engine:50051@0");
    disc_dp_spec.connection_mode = ConnectionMode::Grpc;
    disc_dp_spec.dp_base_url = Some("grpc://engine:50051".to_string());
    let disc_dp_downgrade: Arc<dyn Worker> = Arc::new(
        <BasicWorkerBuilder>::from_spec(disc_dp_spec)
            .discovery_api_key("grpcs://engine:50051", "disc-key")
            .engine_connection(NoEngine)
            .engine_connector(Arc::clone(&tls) as Arc<dyn EngineConnector>)
            .build(),
    );
    assert!(disc_dp_downgrade.api_key().is_none());

    for refused in [&original_downgrade, &dp_downgrade, &disc_dp_downgrade] {
        assert!(refused.engine_connector().is_none());
        assert!(refused.engine_connection_if_initialized().is_none());
        assert_eq!(
            EngineDial::for_worker(refused.as_ref()).expect_err("downgrade refused"),
            KEYED_GRPC_TLS_DOWNGRADE
        );
        assert_eq!(
            BasicWorkerBuilder::<TlsDefault>::check_replacement_key(refused.as_ref(), "next-key"),
            Err(KEYED_GRPC_TLS_DOWNGRADE)
        );
        let err = refused.engine_connection().await.err().expect("refused");
        assert!(err.to_string().contains(KEYED_GRPC_TLS_DOWNGRADE), "{err}");
    }

    let mut keyless_spec = WorkerSpec::new("grpcs://engine:50051@0");
    keyless_spec.connection_mode = ConnectionMode::Grpc;
    keyless_spec.dp_base_url = Some("grpc://engine:50051".to_string());
    let keyless: Arc<dyn Worker> = Arc::new(
        <BasicWorkerBuilder>::from_spec(keyless_spec)
            .engine_connector(Arc::clone(&tls) as Arc<dyn EngineConnector>)
            .build(),
    );
    assert_eq!(keyless.url(), "grpcs://engine:50051@0");
    assert_eq!(keyless.base_url(), "grpc://engine:50051");
    assert_eq!(
        <BasicWorkerBuilder>::check_replacement_key(keyless.as_ref(), "next-key"),
        Err(KEYED_GRPC_TLS_DOWNGRADE)
    );
    assert_eq!(
        EngineDial::for_worker(keyless.as_ref())
            .expect("keyless grpcs:// worker with grpc:// base still dials")
            .api_key(),
        None
    );
    assert_eq!(tls.connects(), 0);
}

#[test]
fn engine_dial_for_worker_rejects_plaintext_base_url_for_keyed_grpcs() {
    let tls = Arc::new(CountingConnector::default().with_tls());
    let mut spec = WorkerSpec::new("grpcs://engine:50051@0");
    spec.connection_mode = ConnectionMode::Grpc;
    spec.dp_base_url = Some("grpc://engine:50051".to_string());
    let inner = <BasicWorkerBuilder>::from_spec(spec)
        .engine_connector(Arc::clone(&tls) as Arc<dyn EngineConnector>)
        .build();
    let wrapped = KeyedWorker {
        worker: inner,
        key: "worker-key".to_string(),
    };
    assert_eq!(wrapped.url(), "grpcs://engine:50051@0");
    assert_eq!(wrapped.base_url(), "grpc://engine:50051");
    assert_eq!(
        EngineDial::for_worker(&wrapped).expect_err("EngineDial rejects TLS-to-plaintext mismatch"),
        KEYED_GRPC_TLS_DOWNGRADE
    );
    assert_eq!(tls.connects(), 0);
}

enum DialStep {
    Hang,
    Delay {
        dial: Duration,
        rpc: Duration,
    },
    Fail {
        after: Duration,
        reason: &'static str,
    },
    RpcError {
        dial: Duration,
        rpc: Duration,
        status: tonic::Status,
    },
}

struct DelayedHealthEngine {
    rpc_delay: Duration,
    rpc_err: Option<tonic::Status>,
    health_calls: Arc<AtomicUsize>,
}

#[async_trait]
impl EngineConnection for DelayedHealthEngine {
    fn carries_admin_calls(&self) -> bool {
        false
    }

    fn is_alive(&self) -> bool {
        true
    }

    async fn health_answer(&self) -> Result<HealthAnswer, tonic::Status> {
        self.health_calls.fetch_add(1, Ordering::SeqCst);
        if !self.rpc_delay.is_zero() {
            tokio::time::sleep(self.rpc_delay).await;
        }
        if let Some(status) = &self.rpc_err {
            return Err(status.clone());
        }
        Ok(HealthAnswer {
            healthy: true,
            message: String::new(),
        })
    }

    async fn get_loads(&self) -> Result<WorkerLoadResponse, tonic::Status> {
        NoEngine.get_loads().await
    }

    async fn flush_cache(&self, timeout_s: f32) -> Result<AdminAnswer, tonic::Status> {
        NoEngine.flush_cache(timeout_s).await
    }

    async fn start_profile(&self, options: &ProfileOptions) -> Result<AdminAnswer, tonic::Status> {
        NoEngine.start_profile(options).await
    }

    async fn stop_profile(&self) -> Result<AdminAnswer, tonic::Status> {
        NoEngine.stop_profile().await
    }

    async fn model_labels(&self) -> Result<HashMap<String, String>, tonic::Status> {
        NoEngine.model_labels().await
    }

    async fn server_labels(&self) -> Result<HashMap<String, String>, tonic::Status> {
        NoEngine.server_labels().await
    }

    async fn subscribe_kv_events(
        &self,
        start_seq: u64,
    ) -> Result<tonic::Streaming<KvEventBatch>, tonic::Status> {
        NoEngine.subscribe_kv_events(start_seq).await
    }

    async fn subscribe_load_records(&self) -> Result<LoadRecordStream, tonic::Status> {
        NoEngine.subscribe_load_records().await
    }
}

struct InFlightGuard<'a>(&'a AtomicUsize);

impl Drop for InFlightGuard<'_> {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::SeqCst);
    }
}

struct TimedHealthConnector {
    steps: Mutex<VecDeque<DialStep>>,
    connects: AtomicUsize,
    in_flight: AtomicUsize,
    health_calls: Arc<AtomicUsize>,
    entered: Option<Arc<Notify>>,
}

impl std::fmt::Debug for TimedHealthConnector {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TimedHealthConnector").finish()
    }
}

impl TimedHealthConnector {
    fn new(steps: impl IntoIterator<Item = DialStep>) -> Arc<Self> {
        Arc::new(Self {
            steps: Mutex::new(steps.into_iter().collect()),
            connects: AtomicUsize::new(0),
            in_flight: AtomicUsize::new(0),
            health_calls: Arc::new(AtomicUsize::new(0)),
            entered: None,
        })
    }

    fn with_enter_notify(
        steps: impl IntoIterator<Item = DialStep>,
        entered: Arc<Notify>,
    ) -> Arc<Self> {
        Arc::new(Self {
            steps: Mutex::new(steps.into_iter().collect()),
            connects: AtomicUsize::new(0),
            in_flight: AtomicUsize::new(0),
            health_calls: Arc::new(AtomicUsize::new(0)),
            entered: Some(entered),
        })
    }

    fn connects(&self) -> usize {
        self.connects.load(Ordering::SeqCst)
    }

    fn in_flight(&self) -> usize {
        self.in_flight.load(Ordering::SeqCst)
    }

    fn health_calls(&self) -> usize {
        self.health_calls.load(Ordering::SeqCst)
    }
}

#[async_trait]
impl EngineConnector for TimedHealthConnector {
    async fn connect_grpc(
        &self,
        _: &str,
        _: RuntimeType,
    ) -> Result<Arc<dyn EngineConnection>, EngineConnectError> {
        self.connects.fetch_add(1, Ordering::SeqCst);
        self.in_flight.fetch_add(1, Ordering::SeqCst);
        let _guard = InFlightGuard(&self.in_flight);
        let step = self
            .steps
            .lock()
            .expect("step lock")
            .pop_front()
            .expect("scripted dial step");
        if let Some(notify) = &self.entered {
            notify.notify_one();
        }
        match step {
            DialStep::Hang => {
                pending::<Result<Arc<dyn EngineConnection>, EngineConnectError>>().await
            }
            DialStep::Delay { dial, rpc } => {
                if !dial.is_zero() {
                    tokio::time::sleep(dial).await;
                }
                Ok(Arc::new(DelayedHealthEngine {
                    rpc_delay: rpc,
                    rpc_err: None,
                    health_calls: Arc::clone(&self.health_calls),
                }))
            }
            DialStep::Fail { after, reason } => {
                if !after.is_zero() {
                    tokio::time::sleep(after).await;
                }
                Err(EngineConnectError::failed(reason))
            }
            DialStep::RpcError { dial, rpc, status } => {
                if !dial.is_zero() {
                    tokio::time::sleep(dial).await;
                }
                Ok(Arc::new(DelayedHealthEngine {
                    rpc_delay: rpc,
                    rpc_err: Some(status),
                    health_calls: Arc::clone(&self.health_calls),
                }))
            }
        }
    }

    async fn connect_zmq(&self, _: ZmqLink) -> Result<Arc<dyn EngineConnection>, String> {
        Err("a gRPC connector".to_string())
    }

    async fn dial_grpc(&self, _: &str, _: Duration) -> Result<(), String> {
        Ok(())
    }
}

fn probed_grpc_worker(
    connector: Arc<TimedHealthConnector>,
    timeout_secs: u64,
) -> BasicWorkerBuilder {
    BasicWorkerBuilder::new("grpc://engine:50051")
        .connection_mode(ConnectionMode::Grpc)
        .engine_connector(connector as Arc<dyn EngineConnector>)
        .health_config(HealthCheckConfig {
            timeout_secs,
            disable_health_check: false,
            ..Default::default()
        })
}

#[tokio::test(start_paused = true)]
async fn grpc_health_check_fails_within_timeout_when_engine_connection_exceeds_budget() {
    let slow = TimedHealthConnector::new([DialStep::Delay {
        dial: Duration::from_secs(6),
        rpc: Duration::ZERO,
    }]);
    let worker = probed_grpc_worker(Arc::clone(&slow), 5).build();
    let started = Instant::now();
    let err = worker
        .check_health_async()
        .await
        .expect_err("6 s dial must fail a 5 s health probe");
    assert_eq!(started.elapsed(), Duration::from_secs(5));
    assert!(
        matches!(err, WorkerError::HealthCheckFailed { .. }),
        "{err:?}"
    );
    assert_eq!(slow.connects(), 1);
    assert_eq!(slow.in_flight(), 0);
    assert_eq!(slow.health_calls(), 0);
    assert!(worker.engine_connection_if_initialized().is_none());

    let hanging = TimedHealthConnector::new([DialStep::Hang]);
    let worker = probed_grpc_worker(Arc::clone(&hanging), 5).build();
    let started = Instant::now();
    let outcome = tokio::time::timeout(Duration::from_secs(10), worker.check_health_async())
        .await
        .expect("hanging dial must fail at health timeout, not hang");
    let err = outcome.expect_err("hanging dial must count as a failed probe");
    assert_eq!(started.elapsed(), Duration::from_secs(5));
    assert!(
        matches!(err, WorkerError::HealthCheckFailed { .. }),
        "{err:?}"
    );
    assert_eq!(hanging.connects(), 1);
    assert_eq!(hanging.in_flight(), 0);
    assert!(worker.engine_connection_if_initialized().is_none());

    let zero_timeout = TimedHealthConnector::new([DialStep::Hang]);
    let worker = probed_grpc_worker(Arc::clone(&zero_timeout), 0).build();
    let started = Instant::now();
    let outcome = tokio::time::timeout(Duration::from_secs(2), worker.check_health_async())
        .await
        .expect("zero timeout must expire immediately");
    assert!(matches!(
        outcome.expect_err("zero timeout fails pending dial"),
        WorkerError::HealthCheckFailed { .. }
    ));
    assert_eq!(started.elapsed(), Duration::ZERO);
    assert_eq!(zero_timeout.in_flight(), 0);

    let max_timeout = TimedHealthConnector::new([DialStep::Delay {
        dial: Duration::ZERO,
        rpc: Duration::ZERO,
    }]);
    let worker = probed_grpc_worker(Arc::clone(&max_timeout), u64::MAX).build();
    worker
        .check_health_async()
        .await
        .expect("u64::MAX timeout must not overflow");
}

#[tokio::test(start_paused = true)]
async fn grpc_health_check_shares_one_timeout_across_dial_and_rpc() {
    let over = TimedHealthConnector::new([DialStep::Delay {
        dial: Duration::from_secs(3),
        rpc: Duration::from_secs(3),
    }]);
    let worker = probed_grpc_worker(Arc::clone(&over), 5).build();
    let started = Instant::now();
    let err = worker
        .check_health_async()
        .await
        .expect_err("3 s dial + 3 s RPC must exceed 5 s total deadline");
    assert_eq!(started.elapsed(), Duration::from_secs(5));
    assert!(
        matches!(err, WorkerError::HealthCheckFailed { .. }),
        "{err:?}"
    );
    assert_eq!(over.connects(), 1);
    assert_eq!(over.health_calls(), 1);
    assert!(worker.engine_connection_if_initialized().is_some());

    let within = TimedHealthConnector::new([DialStep::Delay {
        dial: Duration::from_secs(2),
        rpc: Duration::from_secs(2),
    }]);
    let worker = probed_grpc_worker(Arc::clone(&within), 5).build();
    let started = Instant::now();
    worker
        .check_health_async()
        .await
        .expect("2 s dial + 2 s RPC fits within 5 s deadline");
    assert_eq!(started.elapsed(), Duration::from_secs(4));
    assert_eq!(within.connects(), 1);
    assert_eq!(within.health_calls(), 1);
    assert!(worker.engine_connection_if_initialized().is_some());
}

#[tokio::test(start_paused = true)]
async fn grpc_health_check_recovers_after_dial_timeout_without_wedging_once_cell() {
    let connector = TimedHealthConnector::new([
        DialStep::Hang,
        DialStep::Delay {
            dial: Duration::from_secs(1),
            rpc: Duration::ZERO,
        },
    ]);
    let worker = probed_grpc_worker(Arc::clone(&connector), 5).build();

    let started = Instant::now();
    let first = tokio::time::timeout(Duration::from_secs(10), worker.check_health_async())
        .await
        .expect("first probe must time out at 5 s");
    assert!(matches!(
        first.expect_err("timed-out dial fails the probe"),
        WorkerError::HealthCheckFailed { .. }
    ));
    assert_eq!(started.elapsed(), Duration::from_secs(5));
    assert_eq!(connector.connects(), 1);
    assert_eq!(connector.in_flight(), 0);
    assert!(worker.engine_connection_if_initialized().is_none());

    let second_started = Instant::now();
    worker
        .check_health_async()
        .await
        .expect("later probe must connect and pass once reachable");
    assert_eq!(second_started.elapsed(), Duration::from_secs(1));
    assert_eq!(connector.connects(), 2);
    assert_eq!(connector.health_calls(), 1);
    assert!(worker.engine_connection_if_initialized().is_some());

    let third_started = Instant::now();
    worker
        .check_health_async()
        .await
        .expect("cached connection serves subsequent probes");
    assert_eq!(third_started.elapsed(), Duration::ZERO);
    assert_eq!(connector.connects(), 2);
    assert_eq!(connector.health_calls(), 2);
}

#[tokio::test(start_paused = true)]
async fn grpc_health_check_dial_timeout_unblocks_queued_engine_connection() {
    let entered = Arc::new(Notify::new());
    let connector = TimedHealthConnector::with_enter_notify(
        [
            DialStep::Hang,
            DialStep::Delay {
                dial: Duration::from_secs(1),
                rpc: Duration::ZERO,
            },
        ],
        Arc::clone(&entered),
    );
    let worker = probed_grpc_worker(Arc::clone(&connector), 5).build();

    let (probe, queued) = tokio::time::timeout(Duration::from_secs(10), async {
        tokio::join!(
            async {
                let started = Instant::now();
                let outcome = worker.check_health_async().await;
                (started.elapsed(), outcome)
            },
            async {
                entered.notified().await;
                let started = Instant::now();
                let conn = worker.engine_connection().await;
                (started.elapsed(), conn)
            }
        )
    })
    .await
    .expect("probe and queued caller must not hang");

    let (probe_elapsed, probe_outcome) = probe;
    assert_eq!(probe_elapsed, Duration::from_secs(5));
    assert!(matches!(
        probe_outcome.expect_err("timed-out dial fails the probe"),
        WorkerError::HealthCheckFailed { .. }
    ));

    let (queued_elapsed, queued_conn) = queued;
    assert_eq!(queued_elapsed, Duration::from_secs(6));
    assert!(queued_conn.expect("queued caller connects").is_some());
    assert_eq!(connector.connects(), 2);
    assert_eq!(connector.in_flight(), 0);

    worker
        .check_health_async()
        .await
        .expect("probe reuses connection opened by the queued caller");
    assert_eq!(connector.connects(), 2);
    assert_eq!(connector.health_calls(), 1);
}

#[tokio::test(start_paused = true)]
async fn grpc_health_check_dial_timeout_records_failed_probe_in_health_manager() {
    let connector = TimedHealthConnector::new([
        DialStep::Hang,
        DialStep::Delay {
            dial: Duration::from_secs(1),
            rpc: Duration::ZERO,
        },
    ]);
    let worker: Arc<dyn Worker> = Arc::new(
        <BasicWorkerBuilder>::new("grpc://engine:50051")
            .connection_mode(ConnectionMode::Grpc)
            .engine_connector(Arc::clone(&connector) as Arc<dyn EngineConnector>)
            .health_config(HealthCheckConfig {
                timeout_secs: 5,
                check_interval_secs: 10,
                failure_threshold: 1,
                success_threshold: 1,
                disable_health_check: false,
                ..Default::default()
            })
            .build(),
    );
    worker.set_status(WorkerStatus::Ready);

    let registry = Arc::new(WorkerRegistry::new());
    registry.register(Arc::clone(&worker)).unwrap();
    let mut manager = WorkerManager::start(
        registry,
        WorkerManagerConfig {
            default_check_interval_secs: 10,
            remove_unhealthy: UnhealthyRemovalScope::Disabled,
        },
        None,
    );

    tokio::time::sleep(Duration::from_secs(16)).await;
    assert_eq!(
        worker.status(),
        WorkerStatus::NotReady,
        "hanging dial must time out at 5 s and demote the worker"
    );
    assert_eq!(connector.connects(), 1);
    assert_eq!(connector.in_flight(), 0);
    assert!(worker.engine_connection_if_initialized().is_none());

    tokio::time::sleep(Duration::from_secs(6)).await;
    assert_eq!(
        worker.status(),
        WorkerStatus::Ready,
        "next probe must connect cleanly and promote the worker back to Ready"
    );
    assert_eq!(connector.connects(), 2);
    assert_eq!(connector.health_calls(), 1);
    assert!(worker.engine_connection_if_initialized().is_some());
    manager.shutdown().await;
}

#[tracing_test::traced_test]
#[tokio::test(start_paused = true)]
async fn grpc_health_check_timeout_warning_distinguishes_dial_and_rpc_phase() {
    let dial_timeout = TimedHealthConnector::new([DialStep::Delay {
        dial: Duration::from_secs(6),
        rpc: Duration::ZERO,
    }]);
    let worker = probed_grpc_worker(Arc::clone(&dial_timeout), 5).build();
    let err = worker
        .check_health_async()
        .await
        .expect_err("6 s dial must fail a 5 s health probe");
    assert!(
        matches!(err, WorkerError::HealthCheckFailed { .. }),
        "{err:?}"
    );
    assert!(logs_contain(
        "gRPC health timed out after 5s connecting for"
    ));
    assert!(!logs_contain("awaiting the health RPC"));

    let rpc_timeout = TimedHealthConnector::new([DialStep::Delay {
        dial: Duration::from_secs(3),
        rpc: Duration::from_secs(3),
    }]);
    let worker = probed_grpc_worker(Arc::clone(&rpc_timeout), 5).build();
    let err = worker
        .check_health_async()
        .await
        .expect_err("3 s dial + 3 s RPC must fail a 5 s health probe");
    assert!(
        matches!(err, WorkerError::HealthCheckFailed { .. }),
        "{err:?}"
    );
    assert!(logs_contain(
        "gRPC health timed out after 5s awaiting the health RPC for"
    ));
}

#[tokio::test(start_paused = true)]
async fn grpc_health_check_surfaces_dial_failure_and_rpc_status_within_budget() {
    let dial_fail = TimedHealthConnector::new([DialStep::Fail {
        after: Duration::from_secs(1),
        reason: "connection refused",
    }]);
    let worker = probed_grpc_worker(Arc::clone(&dial_fail), 5).build();
    let started = Instant::now();
    let err = worker
        .check_health_async()
        .await
        .expect_err("dial error within budget must surface");
    assert_eq!(started.elapsed(), Duration::from_secs(1));
    assert!(
        matches!(
            &err,
            WorkerError::ConnectionFailed { url, reason }
                if url == "grpc://engine:50051"
                    && *reason == format!("{GRPC_CONNECT_FAILED}connection refused")
        ),
        "{err:?}"
    );
    assert_eq!(dial_fail.connects(), 1);
    assert_eq!(dial_fail.in_flight(), 0);
    assert_eq!(dial_fail.health_calls(), 0);
    assert!(worker.engine_connection_if_initialized().is_none());

    let rpc_fail = TimedHealthConnector::new([DialStep::RpcError {
        dial: Duration::from_secs(1),
        rpc: Duration::from_secs(1),
        status: tonic::Status::unavailable("engine warming up"),
    }]);
    let worker = probed_grpc_worker(Arc::clone(&rpc_fail), 5).build();
    let started = Instant::now();
    let err = worker
        .check_health_async()
        .await
        .expect_err("health RPC status error must fail the probe");
    assert_eq!(started.elapsed(), Duration::from_secs(2));
    assert!(
        matches!(err, WorkerError::HealthCheckFailed { .. }),
        "{err:?}"
    );
    assert_eq!(rpc_fail.connects(), 1);
    assert_eq!(rpc_fail.health_calls(), 1);
    assert!(worker.engine_connection_if_initialized().is_some());
}
