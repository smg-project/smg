//! The worker's engine connection: made once through the connector the
//! worker was built with, refused without one, kept by a rebuild. The builder
//! named here is the one without a default connector.

use std::{
    sync::{
        atomic::{AtomicUsize, Ordering},
        Arc,
    },
    time::Duration,
};

use async_trait::async_trait;
use tokio::sync::OnceCell;

use crate::{
    connection::engine::{
        EngineConnection, EngineConnectionCache, EngineConnector, ZmqLink, NO_ENGINE_CONNECTOR,
    },
    identity::{
        basic::{Worker, UNSENT_KEY},
        builder::BasicWorkerBuilder,
        error::WorkerError,
    },
    test_support::{no_health_check, CountingConnector, NoEngine},
    worker::{ConnectionMode, EngineDial, RuntimeType},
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
        let first = EngineDial::for_worker(worker.as_ref());
        let second = EngineDial::for_worker(worker.as_ref());
        assert_eq!(first.api_key(), carried);
        assert_eq!(first.key_unsent(), unsent);
        assert_eq!(second.key_unsent(), unsent);
        assert_eq!(
            first.api_key().map(str::as_ptr),
            second.api_key().map(str::as_ptr)
        );
    }
    let builder: BasicWorkerBuilder = BasicWorkerBuilder::new("http://engine:50051");
    let http = builder.api_key("local").build();
    let dial = EngineDial::for_worker(&http);
    assert!(dial.check_grpc(http.url()).is_err());
}

/// A gRPC worker connects through the connector it was built with, once: a
/// second acquisition hands out the connection the first one made, and the
/// host reads its own type back as the same allocation.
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

/// A gRPC worker's connection is made with the worker's API key, which the
/// connection sends on every call; a worker with no key brings none.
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

/// A gRPC worker whose key a gRPC header cannot carry (a space or tab at its
/// end, a line break) is dialed with no key, as before keys were sent, and
/// says so once for the connection it makes, in words that name the worker
/// and no part of the key.
#[tracing_test::traced_test]
#[tokio::test]
async fn a_key_no_grpc_header_carries_is_not_sent_and_said_once() {
    let keys = ["made-up-key ", "made-up-key\t", "made-up\nkey"];
    for key in keys {
        let connector = Arc::new(CountingConnector::default());
        let worker = grpc_worker()
            .engine_connector(Arc::clone(&connector) as Arc<dyn EngineConnector>)
            .api_key(key)
            .build();
        for _ in 0..2 {
            let connected = worker.engine_connection().await.expect("the connection");
            assert!(connected.is_some(), "the worker is dialed");
        }
        assert_eq!(connector.keys(), [None], "no key goes out");
    }
    assert!(!logs_contain("made-up"));
    logs_assert(|lines: &[&str]| {
        let said = lines
            .iter()
            .filter(|line| line.contains(UNSENT_KEY))
            .count();
        match said {
            3 => Ok(()),
            said => Err(format!("{said} warnings for three workers")),
        }
    });
}

/// A connector whose first gRPC connect fails, as one to an engine still
/// starting does, and whose later connects succeed.
#[derive(Debug, Default)]
struct RefusesFirst {
    connects: AtomicUsize,
}

#[async_trait]
impl EngineConnector for RefusesFirst {
    async fn connect_grpc(
        &self,
        _: &str,
        _: RuntimeType,
    ) -> Result<Arc<dyn EngineConnection>, String> {
        match self.connects.fetch_add(1, Ordering::SeqCst) {
            0 => Err("the engine is starting".to_string()),
            _ => Ok(Arc::new(NoEngine)),
        }
    }

    async fn connect_zmq(&self, _: ZmqLink) -> Result<Arc<dyn EngineConnection>, String> {
        Err("a gRPC connector".to_string())
    }

    async fn dial_grpc(&self, _: &str, _: Duration) -> Result<(), String> {
        Ok(())
    }
}

/// A connect that fails says nothing of a key no gRPC header carries: the
/// one warning comes with the connection that is made.
#[tracing_test::traced_test]
#[tokio::test]
async fn a_failed_connect_says_nothing_of_an_unsent_key() {
    let connector = Arc::new(RefusesFirst::default());
    let worker = grpc_worker()
        .engine_connector(Arc::clone(&connector) as Arc<dyn EngineConnector>)
        .api_key("made-up-key ")
        .build();
    assert!(
        worker.engine_connection().await.is_err(),
        "the first connect"
    );
    assert!(
        !logs_contain(UNSENT_KEY),
        "said before a connection was made"
    );
    for _ in 0..2 {
        let connected = worker.engine_connection().await.expect("the connection");
        assert!(connected.is_some(), "the worker is dialed");
    }
    assert_eq!(connector.connects.load(Ordering::SeqCst), 2);
    logs_assert(|lines: &[&str]| {
        match lines
            .iter()
            .filter(|line| line.contains(UNSENT_KEY))
            .count()
        {
            1 => Ok(()),
            said => Err(format!("{said} warnings for one connection")),
        }
    });
}

/// A gRPC worker built without a connector refuses its connect and says so.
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
            WorkerError::ConnectionFailed { reason, .. } if reason.contains(NO_ENGINE_CONNECTOR)
        ),
        "{refusal}"
    );
    assert!(worker.engine_connection_if_initialized().is_none());
}

/// A connector whose gRPC connect is counted and fails at a bound, as a
/// connect to an engine that does not answer does.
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
    ) -> Result<Arc<dyn EngineConnection>, String> {
        self.connects.fetch_add(1, Ordering::SeqCst);
        tokio::time::sleep(Duration::from_millis(300)).await;
        Err("no answer within the bound".to_string())
    }

    async fn connect_zmq(&self, _: ZmqLink) -> Result<Arc<dyn EngineConnection>, String> {
        Err("a gRPC connector".to_string())
    }

    async fn dial_grpc(&self, _: &str, _: Duration) -> Result<(), String> {
        Ok(())
    }
}

/// The acquisitions that queue behind a connect that fails take its
/// failure: one connect between them, where each queued acquisition
/// connected again and waited out its own bound. The next one connects
/// anew.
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

/// A ZMQ worker built without a connector refuses its connect as well, at
/// once and in the same words. No handshake driver starts, for an
/// acquisition or for a probe, and the slot stays empty.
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

/// A ZMQ worker built without a connector answers its health check with the
/// acquisition's refusal: the health log names the cause, where a probe
/// that only read not ready named none.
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

/// A ZMQ worker the builder was handed a connection for needs no connector
/// at its health check: the check serves the connection in the slot, as the
/// acquisition does, and starts no driver.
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

/// A rebuild over a live worker keeps the connector the worker was built
/// with: the replacement connects the way the worker it replaces does.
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

/// The rank workers of one ZMQ engine group run one handshake between them:
/// each probe finds the connection the first one made, and a dead connection
/// one rank's probe retires is retired for every rank.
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

/// Revoking a gRPC `InferencePool` worker's plaintext policy while
/// `connect_grpc` is in flight must reject `engine_connection()`, drop the
/// opened connection instead of caching it, and fail subsequent calls at the
/// entry check without dialing again.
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
        ) -> Result<Arc<dyn EngineConnection>, String> {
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
            WorkerError::ConnectionFailed { reason, .. } if reason == STALE_POOL_TLS_POLICY
        ),
        "expected STALE_POOL_TLS_POLICY, got {first_err:?}"
    );
    assert!(
        worker.engine_connection.load_full().get().is_none(),
        "connection opened under superseded policy must not be cached in the cell"
    );
    assert_eq!(connector.connects.load(Ordering::SeqCst), 1);

    // Subsequent call must fail at the entry check without dialing again.
    let second_err = worker
        .engine_connection()
        .await
        .err()
        .expect("stale worker must fail at entry check");
    assert!(
        matches!(
            &second_err,
            WorkerError::ConnectionFailed { reason, .. } if reason == STALE_POOL_TLS_POLICY
        ),
        "expected STALE_POOL_TLS_POLICY, got {second_err:?}"
    );
    assert_eq!(connector.connects.load(Ordering::SeqCst), 1);

    // Restoring plaintext makes `engine_connection_if_initialized()` read the
    // cell directly; an empty result confirms the revoked connection was
    // dropped rather than merely hidden behind the stale guard.
    connector.registry.replace_snapshot(
        HashMap::new(),
        HashSet::from([InferencePoolKey::new("ml", "grpc-pool").unwrap()]),
    );
    assert!(
        worker.engine_connection_if_initialized().is_none(),
        "restoring plaintext must still see an empty connection cell"
    );
}
