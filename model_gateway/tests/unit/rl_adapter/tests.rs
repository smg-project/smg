use std::sync::Arc;

use openai_protocol::worker::ConnectionMode;

use super::*;
use crate::{
    config::RouterConfig, routers::grpc::backend_client::BasicWorkerBuilder, server::http_client,
};

fn view_with(config: &RouterConfig, workers: Vec<Arc<dyn Worker>>) -> RegistryRlView {
    let registry = Arc::new(WorkerRegistry::new());
    for w in workers {
        registry.register(w);
    }
    let cache = Arc::new(WorkerHttpClientCache::new(
        config.worker_http_client_settings(),
    ));
    RegistryRlView::new(registry, cache)
}

fn view_over(workers: Vec<Arc<dyn Worker>>) -> RegistryRlView {
    view_with(&RouterConfig::default(), workers)
}

/// A gRPC worker whose engine advertised a wildcard-bound control app.
fn grpc_worker(url: &str) -> Arc<dyn Worker> {
    Arc::new(
        BasicWorkerBuilder::new(url)
            .connection_mode(ConnectionMode::Grpc)
            .label("rl.control_url", "http://0.0.0.0:40100")
            .build(),
    )
}

/// Control calls to an HTTP worker use the client the gateway negotiated
/// for it (HTTP version, TLS identity, pool tuning), not a second one.
#[test]
fn http_worker_controls_itself_with_its_negotiated_client() {
    let client = Arc::new(http_client());
    let worker: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("http://engine:30000")
            .connection_mode(ConnectionMode::Http)
            .http_client(Arc::clone(&client))
            .build(),
    );
    let info = view_over(vec![worker]).list().pop().expect("one worker");
    assert_eq!(info.control_url.as_deref(), Some("http://engine:30000"));
    assert!(info.control_dial_url.is_none());
    assert!(Arc::ptr_eq(&info.control_client.expect("client"), &client));
}

#[test]
fn sni_pinned_http_worker_keeps_canonical_control_url_and_sets_dial_url() {
    let client = Arc::new(http_client());
    let worker: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("https://10.0.0.5:8443")
            .connection_mode(ConnectionMode::Http)
            .http_request_base_url("https://vllm.ml.svc:8443")
            .http_client(Arc::clone(&client))
            .build(),
    );
    let info = view_over(vec![worker]).list().pop().expect("one worker");
    assert_eq!(info.control_url.as_deref(), Some("https://10.0.0.5:8443"));
    assert_eq!(
        info.control_dial_url.as_deref(),
        Some("https://vllm.ml.svc:8443")
    );
    assert!(Arc::ptr_eq(&info.control_client.expect("client"), &client));
}

#[test]
fn grpc_worker_with_a_label_gets_a_control_endpoint_and_a_client() {
    let info = view_over(vec![grpc_worker("grpc://10.0.0.5:30000")])
        .list()
        .pop()
        .expect("one worker");
    assert_eq!(
        info.control_url.as_deref(),
        Some("http://10.0.0.5:40100"),
        "wildcard bind host resolves to the worker host"
    );
    assert!(info.control_client.is_ok());
}

#[test]
fn grpc_worker_without_a_label_has_no_control_endpoint() {
    let worker: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("grpc://engine:30000")
            .connection_mode(ConnectionMode::Grpc)
            .build(),
    );
    let info = view_over(vec![worker]).list().pop().expect("one worker");
    assert!(info.control_url.is_none());
}

#[test]
fn grpc_worker_with_a_blank_label_has_no_control_endpoint() {
    let worker: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("grpc://engine:30000")
            .connection_mode(ConnectionMode::Grpc)
            .label("rl.control_url", "  ")
            .build(),
    );
    let info = view_over(vec![worker]).list().pop().expect("one worker");
    assert!(info.control_url.is_none());
}

/// A TokenSpeed engine on the direct ZMQ lane is controlled over its own
/// connection (one still handshaking is taken at its word; a connected one
/// that declared no control reply is not, which needs a live handshake to
/// show: the adapter's own test covers that refusal); another runtime's
/// ZMQ worker and a gRPC worker are not.
#[test]
fn a_tokenspeed_zmq_worker_is_controlled_over_its_engine_connection() {
    let zmq = |url: &str, runtime: RuntimeType| -> Arc<dyn Worker> {
        Arc::new(
            BasicWorkerBuilder::new(url)
                .connection_mode(ConnectionMode::Zmq)
                .runtime_type(runtime)
                .build(),
        )
    };
    let infos = view_over(vec![
        zmq("ipc:///tmp/smg-zmq/ts", RuntimeType::TokenSpeed),
        zmq("ipc:///tmp/smg-zmq/vllm", RuntimeType::Vllm),
        grpc_worker("grpc://a:1"),
    ])
    .list();
    let calls = |url: &str| {
        infos
            .iter()
            .find(|info| info.url == url)
            .expect("registered")
            .control_calls
            .is_some()
    };
    assert!(calls("ipc:///tmp/smg-zmq/ts"));
    assert!(!calls("ipc:///tmp/smg-zmq/vllm"));
    assert!(!calls("grpc://a:1"));
}

#[test]
fn control_clients_are_shared_across_workers_with_the_same_pool_config() {
    let infos = view_over(vec![grpc_worker("grpc://a:1"), grpc_worker("grpc://b:1")]).list();
    let a = infos[0].control_client.as_ref().expect("a");
    let b = infos[1].control_client.as_ref().expect("b");
    assert!(Arc::ptr_eq(a, b));
}

/// The gateway cache holds only weak handles and a gRPC worker holds
/// none, so the view keeps the strong one: a client is built once, not
/// on every discovery or control call.
#[test]
fn the_view_holds_the_control_client_between_calls() {
    let view = view_over(vec![grpc_worker("grpc://a:1")]);
    let client = view
        .list()
        .pop()
        .expect("one worker")
        .control_client
        .expect("client");
    assert_eq!(
        Arc::strong_count(&client),
        2,
        "the view holds the other handle"
    );
    view.registry.remove_by_url("grpc://a:1");
    assert!(view.list().is_empty());
    assert_eq!(
        Arc::strong_count(&client),
        1,
        "no registered worker needs the handle anymore"
    );
}

/// A gateway whose TLS settings cannot produce a client is the worker's
/// problem to report, not a silent `None`: the error rides on the info
/// and ends up in the 422. (An unparsable client identity fails the
/// build eagerly; CA bundles are only read when a connection is made.)
#[test]
fn a_failed_client_build_is_reported_on_the_worker() {
    let config = RouterConfig {
        client_identity: Some(b"not a pem".to_vec()),
        ..RouterConfig::default()
    };
    let info = view_with(&config, vec![grpc_worker("grpc://a:1")])
        .list()
        .pop()
        .expect("one worker");
    assert_eq!(info.control_url.as_deref(), Some("http://a:40100"));
    let err = info.control_client.expect_err("no client");
    assert!(err.contains("client identity"), "{err}");
}

#[test]
fn stale_pool_tls_policy_invalidates_rl_control_client() {
    use smg_worker::{
        connection::{
            backend_tls::{BackendTlsPolicyConfig, PoolBackendTlsRegistry, PoolTlsPolicyGuard},
            http_client::STALE_POOL_TLS_POLICY,
        },
        inference_pool::InferencePoolKey,
    };

    use crate::server::http_client;

    let tls_registry = Arc::new(PoolBackendTlsRegistry::new());
    let pool = InferencePoolKey::new("ml", "llama").unwrap();
    let policy_v1 = Arc::new(BackendTlsPolicyConfig {
        ca_certificates: vec![b"ca-v1".to_vec()],
        sni_hostname: Some("llama.ml.svc".to_string()),
        ..BackendTlsPolicyConfig::default()
    });
    let policy_v2 = Arc::new(BackendTlsPolicyConfig {
        ca_certificates: vec![b"ca-v2".to_vec()],
        sni_hostname: Some("llama.ml.svc".to_string()),
        ..BackendTlsPolicyConfig::default()
    });
    tls_registry.replace(HashMap::from([(pool.clone(), Arc::clone(&policy_v1))]));
    let guard =
        PoolTlsPolicyGuard::new(Arc::clone(&tls_registry), pool.clone(), policy_v1.digest());

    let worker: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("https://10.0.0.1:8443")
            .http_client(Arc::new(http_client()))
            .http_client_policy_guard(guard)
            .build(),
    );
    let view = view_over(vec![worker]);

    // Current policy yields the worker's initialized HTTP client.
    let current = view.list().pop().expect("registered");
    assert!(current.control_client.is_ok());

    // Rotating or removing the policy immediately invalidates RL control calls.
    tls_registry.replace(HashMap::from([(pool, policy_v2)]));
    let rotated = view.list().pop().expect("registered");
    let err = rotated
        .control_client
        .expect_err("rotated pool TLS policy must invalidate RL control client");
    assert_eq!(err, STALE_POOL_TLS_POLICY);
}

#[tokio::test]
async fn queued_rl_fanout_rechecks_pool_tls_guard_at_concurrency_slot_admission() {
    use std::{
        collections::HashSet,
        sync::atomic::{AtomicUsize, Ordering},
    };

    use axum::{
        http::{HeaderValue, Method},
        routing::post,
        Router,
    };
    use bytes::Bytes;
    use smg_rl::{fanout::run_fanout, proxy::ProxyRequest, RlConfig, RlState};
    use smg_worker::{
        connection::{
            backend_tls::{BackendTlsPolicyConfig, PoolBackendTlsRegistry, PoolTlsPolicyGuard},
            http_client::STALE_POOL_TLS_POLICY,
        },
        inference_pool::InferencePoolKey,
    };
    use tokio::net::TcpListener;

    let tls_registry = Arc::new(PoolBackendTlsRegistry::new());
    let pool_a = InferencePoolKey::new("ml", "pool-a").unwrap();
    let pool_b = InferencePoolKey::new("ml", "pool-b").unwrap();
    tls_registry.replace_snapshot(
        HashMap::new(),
        HashSet::from([pool_a.clone(), pool_b.clone()]),
    );

    // Server A rotates pool_b to TLS while handling target 1's request.
    let reg_for_a = Arc::clone(&tls_registry);
    let pool_b_for_a = pool_b.clone();
    let pool_a_for_a = pool_a.clone();
    let listener_a = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr_a = listener_a.local_addr().unwrap();
    let app_a = Router::new().route(
        "/pause_generation",
        post(move || {
            let reg = Arc::clone(&reg_for_a);
            let pool_a = pool_a_for_a.clone();
            let pool_b = pool_b_for_a.clone();
            async move {
                // Switch pool_b to TLS while target 2 is waiting for the single
                // fanout concurrency slot.
                let tls_b = Arc::new(BackendTlsPolicyConfig {
                    ca_certificates: vec![b"ca-b".to_vec()],
                    sni_hostname: Some("pool-b.ml.svc".to_string()),
                    ..BackendTlsPolicyConfig::default()
                });
                reg.replace_snapshot(HashMap::from([(pool_b, tls_b)]), HashSet::from([pool_a]));
                "ok"
            }
        }),
    );
    #[expect(
        clippy::disallowed_methods,
        reason = "test server for RL fan-out admission guard check"
    )]
    let srv_a = tokio::spawn(async move {
        let _ = axum::serve(listener_a, app_a).await;
    });

    // Server B must receive ZERO requests once pool_b switches to TLS.
    let hits_b = Arc::new(AtomicUsize::new(0));
    let hits_b_srv = Arc::clone(&hits_b);
    let listener_b = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr_b = listener_b.local_addr().unwrap();
    let app_b = Router::new().route(
        "/pause_generation",
        post(move || {
            let counter = Arc::clone(&hits_b_srv);
            async move {
                counter.fetch_add(1, Ordering::SeqCst);
                "should-not-be-reached"
            }
        }),
    );
    #[expect(
        clippy::disallowed_methods,
        reason = "test server verifying zero requests reach stale RL fan-out target"
    )]
    let srv_b = tokio::spawn(async move {
        let _ = axum::serve(listener_b, app_b).await;
    });

    let worker_a: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new(format!("http://{addr_a}"))
            .api_key("secret-a")
            .http_client(Arc::new(http_client()))
            .http_client_policy_guard(PoolTlsPolicyGuard::plaintext(
                Arc::clone(&tls_registry),
                pool_a,
            ))
            .build(),
    );
    let worker_b: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new(format!("http://{addr_b}"))
            .api_key("secret-b")
            .http_client(Arc::new(http_client()))
            .http_client_policy_guard(PoolTlsPolicyGuard::plaintext(tls_registry, pool_b))
            .build(),
    );
    let view = Arc::new(view_over(vec![worker_a, worker_b]));
    // Capture both workers into the fan-out target list BEFORE either runs,
    // ensuring target A runs first under fanout_concurrency = 1.
    let mut targets = view.list();
    targets.sort_by_key(|w| w.url != format!("http://{addr_a}"));
    assert_eq!(targets.len(), 2);
    assert!(targets[0].control_client.is_ok());
    assert!(targets[1].control_client.is_ok());

    let state = RlState::new(
        view,
        RlConfig {
            enabled: true,
            fanout_concurrency: 1,
            control_timeout_secs: 5,
        },
    );
    let req = ProxyRequest {
        method: Method::POST,
        path: "pause_generation".to_string(),
        query: None,
        body: Bytes::from_static(b"{}"),
        content_type: Some(HeaderValue::from_static("application/json")),
        forward: vec![],
    };

    let report = run_fanout(&state, targets, &req).await;
    srv_a.abort();
    srv_b.abort();

    assert_eq!(report.succeeded, 1);
    assert_eq!(report.failed.len(), 1);
    assert!(
        report.failed[0].message.contains(STALE_POOL_TLS_POLICY),
        "queued target B must fail with STALE_POOL_TLS_POLICY, got {:?}",
        report.failed[0]
    );
    assert_eq!(
        hits_b.load(Ordering::SeqCst),
        0,
        "zero plaintext requests (or bearer keys) may reach target B after pool switches to TLS"
    );
}

#[test]
fn grpc_control_client_refreshes_on_tls_reload_and_drains_old_pool() {
    let certs1 = smg_test_harness::test_certs::TestCertificates::generate().expect("certs1");
    let certs2 = smg_test_harness::test_certs::TestCertificates::generate().expect("certs2");
    let ca1 = std::fs::read(&certs1.ca_cert_path).expect("ca1");
    let ca2 = std::fs::read(&certs2.ca_cert_path).expect("ca2");

    let registry = Arc::new(WorkerRegistry::new());
    registry.register(grpc_worker("grpc://10.0.0.5:30000"));
    let config = RouterConfig {
        ca_certificates: vec![ca1],
        ..RouterConfig::default()
    };
    let cache = Arc::new(WorkerHttpClientCache::new(
        config.worker_http_client_settings(),
    ));
    let view = RegistryRlView::new(registry, Arc::clone(&cache));

    let client1 = view
        .list()
        .pop()
        .expect("one worker")
        .control_client
        .expect("initial control client");
    let old_probe = Arc::downgrade(&client1);

    assert!(
        cache.reload_tls(None, vec![ca2]).expect("reload TLS"),
        "CA change advances TLS generation"
    );

    let client2 = view
        .list()
        .pop()
        .expect("one worker")
        .control_client
        .expect("refreshed control client");
    assert!(
        !Arc::ptr_eq(&client1, &client2),
        "gRPC control client must refresh after reload_tls"
    );
    drop(client1);
    assert!(
        old_probe.upgrade().is_none(),
        "control_clients map must not pin the pre-reload client pool"
    );
}

#[tokio::test]
async fn a_keyed_grpc_worker_sends_its_control_bearer_only_over_verified_https() {
    use std::{fs, net::SocketAddr};

    use axum::{
        body::Body,
        http::{HeaderMap, Request, StatusCode},
        routing::post,
        Router,
    };
    use axum_server::{bind_rustls, tls_rustls::RustlsConfig, Handle};
    use smg_rl::{router, RlConfig};
    use smg_test_harness::test_certs::TestCertificates;
    use tokio::task::JoinSet;
    use tower::ServiceExt;

    use crate::server::install_crypto_provider;

    install_crypto_provider();
    let certs = TestCertificates::generate().expect("certificates");
    let ca = fs::read(&certs.ca_cert_path).expect("CA");
    let tls = RustlsConfig::from_pem_file(&certs.server_cert_path, &certs.server_key_path)
        .await
        .expect("server identity");
    let control = Router::new().route(
        "/pause_generation",
        post(|headers: HeaderMap| async move {
            if headers
                .get("authorization")
                .is_some_and(|v| v == "Bearer ts-secret")
            {
                StatusCode::OK
            } else {
                StatusCode::UNAUTHORIZED
            }
        }),
    );
    let handle = Handle::new();
    let server = bind_rustls(SocketAddr::from(([127, 0, 0, 1], 0)), tls).handle(handle.clone());
    let mut tasks = JoinSet::new();
    tasks.spawn(server.serve(control.into_make_service()));
    let address = handle.listening().await.expect("control listener");

    for (scheme, ca_certificates, expected) in [
        ("http", vec![], StatusCode::UNPROCESSABLE_ENTITY),
        ("https", vec![], StatusCode::BAD_GATEWAY),
        ("https", vec![ca], StatusCode::OK),
    ] {
        let config = RouterConfig {
            ca_certificates,
            ..RouterConfig::default()
        };
        let worker = BasicWorkerBuilder::new("grpc://engine:50051")
            .connection_mode(ConnectionMode::Grpc)
            .api_key("ts-secret")
            .label(CONTROL_URL_LABEL, format!("{scheme}://{address}"))
            .build();
        let view = view_with(&config, vec![Arc::new(worker)]);
        let id = view.list().pop().expect("registered worker").id;
        let state = RlState::new(Arc::new(view), RlConfig::default());
        let request = Request::post(format!("/workers/{id}/engine/pause_generation"))
            .header("authorization", "Bearer caller-token")
            .body(Body::empty())
            .expect("pause request");
        let response = router::<()>(Arc::new(state))
            .oneshot(request)
            .await
            .expect("control response");
        assert_eq!(response.status(), expected, "{scheme}");
    }
}

#[test]
fn grpc_pool_worker_rl_control_client_fails_closed_when_pool_tls_guard_turns_stale() {
    use std::collections::HashSet;

    use smg_worker::{
        connection::{
            backend_tls::{BackendTlsPolicyConfig, PoolBackendTlsRegistry, PoolTlsPolicyGuard},
            http_client::STALE_POOL_TLS_POLICY,
        },
        inference_pool::InferencePoolKey,
    };

    let tls_registry = Arc::new(PoolBackendTlsRegistry::new());
    let pool = InferencePoolKey::new("ml", "grpc-pool").unwrap();
    tls_registry.replace_snapshot(HashMap::new(), HashSet::from([pool.clone()]));

    let worker: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("grpc://10.0.0.40:50051")
            .connection_mode(ConnectionMode::Grpc)
            .api_key("secret-grpc-key")
            .label("rl.control_url", "http://10.0.0.40:40100")
            .http_client_policy_guard(PoolTlsPolicyGuard::plaintext(
                Arc::clone(&tls_registry),
                pool.clone(),
            ))
            .build(),
    );
    let view = view_over(vec![worker]);
    assert!(view.list()[0].control_client.is_ok());

    // Once the pool switches to TLS (or leaves plaintext), the gRPC worker's
    // HTTP control client must fail closed instead of sending bearer keys over
    // plaintext HTTP.
    let tls_policy = Arc::new(BackendTlsPolicyConfig {
        ca_certificates: vec![b"ca-v1".to_vec()],
        sni_hostname: Some("grpc-pool.ml.svc".to_string()),
        ..BackendTlsPolicyConfig::default()
    });
    tls_registry.replace_snapshot(HashMap::from([(pool, tls_policy)]), HashSet::new());
    let stale = view.list().pop().expect("registered");
    assert_eq!(
        stale
            .control_client
            .expect_err("stale gRPC pool worker must not keep plaintext HTTP control client"),
        STALE_POOL_TLS_POLICY
    );
}

#[tokio::test]
async fn queued_rl_fanout_rejects_worker_whose_labels_or_control_url_changed() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use axum::{
        http::{HeaderValue, Method},
        routing::post,
        Router,
    };
    use bytes::Bytes;
    use smg_rl::{fanout::run_fanout, proxy::ProxyRequest, RlConfig, RlState};
    use tokio::net::TcpListener;

    let registry = Arc::new(WorkerRegistry::new());
    let cache = Arc::new(WorkerHttpClientCache::new(
        RouterConfig::default().worker_http_client_settings(),
    ));
    let view = Arc::new(RegistryRlView::new(Arc::clone(&registry), cache));

    // Redirect target that must NEVER receive a request when target B is mutated.
    let redirect_hits = Arc::new(AtomicUsize::new(0));
    let redirect_hits_srv = Arc::clone(&redirect_hits);
    let redirect_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let redirect_addr = redirect_listener.local_addr().unwrap();
    let redirect_app = Router::new().route(
        "/pause_generation",
        post(move || {
            let hits = Arc::clone(&redirect_hits_srv);
            async move {
                hits.fetch_add(1, Ordering::SeqCst);
                "should-not-be-reached"
            }
        }),
    );
    #[expect(
        clippy::disallowed_methods,
        reason = "test server verifying queued RL fan-out never redirects after label mutation"
    )]
    let srv_redirect = tokio::spawn(async move {
        let _ = axum::serve(redirect_listener, redirect_app).await;
    });

    let listener_b = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr_b = listener_b.local_addr().unwrap();
    drop(listener_b);

    let worker_b_url = format!("grpc://{addr_b}");
    let worker_b: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new(&worker_b_url)
            .connection_mode(ConnectionMode::Grpc)
            .label("role", "rollout")
            .label("rl.control_url", format!("http://{addr_b}"))
            .build(),
    );
    let b_id = registry.register(worker_b).unwrap();

    // Server A replaces worker B in-place with a different role and control_url
    // while target B waits for the single fan-out concurrency slot.
    let reg_for_a = Arc::clone(&registry);
    let b_id_for_a = b_id.clone();
    let b_url_for_a = worker_b_url.clone();
    let listener_a = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr_a = listener_a.local_addr().unwrap();
    let app_a = Router::new().route(
        "/pause_generation",
        post(move || {
            let reg = Arc::clone(&reg_for_a);
            let id = b_id_for_a.clone();
            let url = b_url_for_a.clone();
            async move {
                let replaced: Arc<dyn Worker> = Arc::new(
                    BasicWorkerBuilder::new(url)
                        .connection_mode(ConnectionMode::Grpc)
                        .label("role", "trainer")
                        .label("rl.control_url", format!("http://{redirect_addr}"))
                        .build(),
                );
                let _ = reg.replace(&id, replaced);
                "ok"
            }
        }),
    );
    #[expect(
        clippy::disallowed_methods,
        reason = "test server mutating queued target in-place during RL fan-out"
    )]
    let srv_a = tokio::spawn(async move {
        let _ = axum::serve(listener_a, app_a).await;
    });

    let worker_a: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new(format!("http://{addr_a}"))
            .http_client(Arc::new(http_client()))
            .label("role", "rollout")
            .build(),
    );
    registry.register(worker_a).unwrap();

    let mut targets = view.list();
    targets.sort_by_key(|w| w.url != format!("http://{addr_a}"));
    let state = RlState::new(
        view,
        RlConfig {
            enabled: true,
            fanout_concurrency: 1,
            control_timeout_secs: 5,
        },
    );
    let req = ProxyRequest {
        method: Method::POST,
        path: "pause_generation".to_string(),
        query: None,
        body: Bytes::from_static(b"{}"),
        content_type: Some(HeaderValue::from_static("application/json")),
        forward: vec![],
    };

    let report = run_fanout(&state, targets, &req).await;
    srv_a.abort();
    srv_redirect.abort();

    assert_eq!(report.succeeded, 1);
    assert_eq!(report.failed.len(), 1);
    assert!(
        report.failed[0]
            .message
            .contains("changed while the control call was queued"),
        "expected changed-target rejection, got {:?}",
        report.failed[0]
    );
    assert_eq!(
        redirect_hits.load(Ordering::SeqCst),
        0,
        "mutated rl.control_url must never receive queued fan-out request"
    );
}

#[tokio::test]
async fn queued_rl_fanout_rejects_worker_whose_health_status_changed_to_draining() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use axum::{
        http::{HeaderValue, Method},
        routing::post,
        Router,
    };
    use bytes::Bytes;
    use openai_protocol::worker::WorkerStatus;
    use smg_rl::{
        fanout::run_fanout_with_selector, proxy::ProxyRequest, selector::Selector, RlConfig,
        RlState,
    };
    use tokio::net::TcpListener;

    let registry = Arc::new(WorkerRegistry::new());
    let cache = Arc::new(WorkerHttpClientCache::new(
        RouterConfig::default().worker_http_client_settings(),
    ));
    let view = Arc::new(RegistryRlView::new(Arc::clone(&registry), cache));

    // Server B must receive ZERO requests once worker B transitions to Draining
    // under a `health=ready` selector.
    let hits_b = Arc::new(AtomicUsize::new(0));
    let hits_b_srv = Arc::clone(&hits_b);
    let listener_b = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr_b = listener_b.local_addr().unwrap();
    let app_b = Router::new().route(
        "/update_weights",
        post(move || {
            let hits = Arc::clone(&hits_b_srv);
            async move {
                hits.fetch_add(1, Ordering::SeqCst);
                "should-not-be-reached"
            }
        }),
    );
    #[expect(
        clippy::disallowed_methods,
        reason = "test server verifying draining worker does not receive queued RL weight update"
    )]
    let srv_b = tokio::spawn(async move {
        let _ = axum::serve(listener_b, app_b).await;
    });

    let worker_b: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new(format!("http://{addr_b}"))
            .http_client(Arc::new(http_client()))
            .build(),
    );
    worker_b.set_status(WorkerStatus::Ready);
    registry.register(Arc::clone(&worker_b)).unwrap();

    // Server A flips only worker B's health status from Ready -> Draining while
    // target B waits behind fanout_concurrency = 1.
    let worker_b_for_a = Arc::clone(&worker_b);
    let listener_a = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr_a = listener_a.local_addr().unwrap();
    let app_a = Router::new().route(
        "/update_weights",
        post(move || {
            let target = Arc::clone(&worker_b_for_a);
            async move {
                target.set_status(WorkerStatus::Draining);
                "ok"
            }
        }),
    );
    #[expect(
        clippy::disallowed_methods,
        reason = "test server flipping queued target status to Draining during RL fan-out"
    )]
    let srv_a = tokio::spawn(async move {
        let _ = axum::serve(listener_a, app_a).await;
    });

    let worker_a: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new(format!("http://{addr_a}"))
            .http_client(Arc::new(http_client()))
            .build(),
    );
    worker_a.set_status(WorkerStatus::Ready);
    registry.register(worker_a).unwrap();

    let selector = Selector::parse("health=ready").unwrap();
    let mut targets = view.list();
    targets.sort_by_key(|w| w.url != format!("http://{addr_a}"));
    let state = RlState::new(
        view,
        RlConfig {
            enabled: true,
            fanout_concurrency: 1,
            control_timeout_secs: 5,
        },
    );
    let req = ProxyRequest {
        method: Method::POST,
        path: "update_weights".to_string(),
        query: None,
        body: Bytes::from_static(b"{}"),
        content_type: Some(HeaderValue::from_static("application/json")),
        forward: vec![],
    };

    let report = run_fanout_with_selector(&state, targets, &req, Some(&selector)).await;
    srv_a.abort();
    srv_b.abort();

    assert_eq!(report.succeeded, 1);
    assert_eq!(report.failed.len(), 1);
    assert!(
        report.failed[0]
            .message
            .contains("no longer matches the fan-out selector"),
        "expected selector-mismatch rejection, got {:?}",
        report.failed[0]
    );
    assert_eq!(
        hits_b.load(Ordering::SeqCst),
        0,
        "draining worker must not receive queued RL weight update selected on health=ready"
    );
}

#[tokio::test]
async fn queued_rl_fanout_allows_health_transition_when_selector_still_matches() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use axum::{
        http::{HeaderValue, Method},
        routing::post,
        Router,
    };
    use bytes::Bytes;
    use openai_protocol::worker::{RuntimeType, WorkerStatus};
    use smg_rl::{
        fanout::run_fanout_with_selector, proxy::ProxyRequest, selector::Selector, RlConfig,
        RlState,
    };
    use tokio::net::TcpListener;

    let registry = Arc::new(WorkerRegistry::new());
    let cache = Arc::new(WorkerHttpClientCache::new(
        RouterConfig::default().worker_http_client_settings(),
    ));
    let view = Arc::new(RegistryRlView::new(Arc::clone(&registry), cache));

    let hits_b = Arc::new(AtomicUsize::new(0));
    let hits_b_srv = Arc::clone(&hits_b);
    let listener_b = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr_b = listener_b.local_addr().unwrap();
    let app_b = Router::new().route(
        "/continue_generation",
        post(move || {
            let hits = Arc::clone(&hits_b_srv);
            async move {
                hits.fetch_add(1, Ordering::SeqCst);
                "ok"
            }
        }),
    );
    #[expect(
        clippy::disallowed_methods,
        reason = "test server verifying non-health selector survives NotReady -> Ready transition"
    )]
    let srv_b = tokio::spawn(async move {
        let _ = axum::serve(listener_b, app_b).await;
    });

    let worker_b: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new(format!("http://{addr_b}"))
            .runtime_type(RuntimeType::Sglang)
            .http_client(Arc::new(http_client()))
            .build(),
    );
    worker_b.set_status(WorkerStatus::NotReady);
    registry.register(Arc::clone(&worker_b)).unwrap();

    // Server A moves worker B from NotReady -> Ready while queued behind
    // fanout_concurrency = 1; an `engine=sglang` selector still matches.
    let worker_b_for_a = Arc::clone(&worker_b);
    let listener_a = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr_a = listener_a.local_addr().unwrap();
    let app_a = Router::new().route(
        "/continue_generation",
        post(move || {
            let target = Arc::clone(&worker_b_for_a);
            async move {
                target.set_status(WorkerStatus::Ready);
                "ok"
            }
        }),
    );
    #[expect(
        clippy::disallowed_methods,
        reason = "test server transitioning queued worker NotReady -> Ready during RL fan-out"
    )]
    let srv_a = tokio::spawn(async move {
        let _ = axum::serve(listener_a, app_a).await;
    });

    let worker_a: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new(format!("http://{addr_a}"))
            .runtime_type(RuntimeType::Sglang)
            .http_client(Arc::new(http_client()))
            .build(),
    );
    worker_a.set_status(WorkerStatus::Ready);
    registry.register(worker_a).unwrap();

    let selector = Selector::parse("engine=sglang").unwrap();
    let mut targets = view.list();
    targets.sort_by_key(|w| w.url != format!("http://{addr_a}"));
    let state = RlState::new(
        view,
        RlConfig {
            enabled: true,
            fanout_concurrency: 1,
            control_timeout_secs: 5,
        },
    );
    let req = ProxyRequest {
        method: Method::POST,
        path: "continue_generation".to_string(),
        query: None,
        body: Bytes::from_static(b"{}"),
        content_type: Some(HeaderValue::from_static("application/json")),
        forward: vec![],
    };

    let report = run_fanout_with_selector(&state, targets, &req, Some(&selector)).await;
    srv_a.abort();
    srv_b.abort();

    assert_eq!(report.succeeded, 2);
    assert!(
        report.failed.is_empty(),
        "engine=sglang fan-out must not fail on NotReady -> Ready: {:?}",
        report.failed
    );
    assert_eq!(
        hits_b.load(Ordering::SeqCst),
        1,
        "continue_generation must reach matching worker B after NotReady -> Ready"
    );
}

#[test]
fn grpc_control_client_recovers_from_startup_error_after_tls_reload() {
    let registry = Arc::new(WorkerRegistry::new());
    registry.register(grpc_worker("grpc://10.0.0.5:30000"));
    let config = RouterConfig {
        client_identity: Some(b"not a pem".to_vec()),
        ..RouterConfig::default()
    };
    let cache = Arc::new(WorkerHttpClientCache::new(
        config.worker_http_client_settings(),
    ));
    let view = RegistryRlView::new(registry, Arc::clone(&cache));

    let err = view
        .list()
        .pop()
        .expect("one worker")
        .control_client
        .expect_err("invalid startup identity produces error");
    assert!(err.contains("client identity"), "{err}");

    // Once TLS reloads with valid material, the stored error is retried.
    assert!(
        cache.reload_tls(None, Vec::new()).expect("valid reload"),
        "reload clears broken client identity"
    );
    assert!(
        view.list()
            .pop()
            .expect("one worker")
            .control_client
            .is_ok(),
        "gRPC control client should recover after reload_tls"
    );
}
