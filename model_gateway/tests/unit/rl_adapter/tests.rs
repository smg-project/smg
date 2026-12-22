use std::sync::{
    atomic::{AtomicUsize, Ordering},
    Arc,
};

use futures::channel::oneshot;
use openai_protocol::worker::{ConnectionMode, WorkerStatus, WorkerType};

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

fn grpc_worker(url: &str) -> Arc<dyn Worker> {
    Arc::new(
        BasicWorkerBuilder::new(url)
            .connection_mode(ConnectionMode::Grpc)
            .label("rl.control_url", "http://0.0.0.0:40100")
            .build(),
    )
}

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

    let current = view.list().pop().expect("registered");
    assert!(current.control_client.is_ok());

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
    let certs1 = crate::test_certs::TestCertificates::generate().expect("certs1");
    let certs2 = crate::test_certs::TestCertificates::generate().expect("certs2");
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
    use tokio::task::JoinSet;
    use tower::ServiceExt;

    use crate::{server::install_crypto_provider, test_certs::TestCertificates};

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

async fn spawn_rl_control_stub(
    status: http::StatusCode,
    body: serde_json::Value,
) -> (String, tokio::task::JoinHandle<()>) {
    use axum::{routing::any, Json, Router};
    use tokio::net::TcpListener;

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let app = Router::new().route(
        "/{*path}",
        any(move || {
            let body = body.clone();
            async move { (status, Json(body)) }
        }),
    );
    #[expect(
        clippy::disallowed_methods,
        reason = "test stub server lives for the duration of the test"
    )]
    let handle = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });
    (format!("http://{addr}"), handle)
}

fn rl_cache_aware_policy_config() -> crate::config::PolicyConfig {
    use crate::config::{CacheIndexKind, PolicyConfig};

    PolicyConfig::CacheAware {
        cache_threshold: 0.3,
        balance_abs_threshold: 32,
        balance_rel_threshold: 1.1,
        eviction_interval_secs: 0,
        max_tree_size: 10_000,
        block_size: 16,
        balance_token_usage_threshold: 1.0,
        overload_token_usage_threshold: 1.0,
        overlap_decay: 0.0,
        selection_temperature: 0.0,
        cache_index: CacheIndexKind::Tree,
        cache_ttl_secs: 300,
        cache_boundaries: Vec::new(),
        selection_policy: None,
        selection_accounting_ttl_ms: 0,
        balance_prefix_margin_tokens: 0,
        balance_uncached_credit: false,
    }
}

fn rl_enabled_context(policy_registry: Arc<PolicyRegistry>) -> Arc<crate::app_context::AppContext> {
    use std::sync::OnceLock;

    use llm_tokenizer::registry::TokenizerRegistry;
    use smg_data_connector::{
        MemoryConversationItemStorage, MemoryConversationStorage, MemoryResponseStorage,
    };
    use smg_rl::RlConfig;

    let router_config = RouterConfig {
        rl: RlConfig {
            enabled: true,
            control_timeout_secs: 5,
            fanout_concurrency: 4,
        },
        ..RouterConfig::default()
    };
    Arc::new(
        crate::app_context::AppContext::builder()
            .client(http_client())
            .tokenizer_registry(Arc::new(TokenizerRegistry::new()))
            .worker_registry(Arc::new(WorkerRegistry::new()))
            .policy_registry(policy_registry)
            .router_config(router_config)
            .response_storage(Arc::new(MemoryResponseStorage::new()))
            .conversation_storage(Arc::new(MemoryConversationStorage::new()))
            .conversation_item_storage(Arc::new(MemoryConversationItemStorage::new()))
            .worker_monitor(None)
            .worker_job_queue(Arc::new(OnceLock::new()))
            .workflow_engines(Arc::default())
            .mcp_orchestrator(Arc::new(OnceLock::new()))
            .build()
            .expect("app context"),
    )
}

fn rl_sglang_worker(url: &str, dp: Option<(usize, usize)>) -> Arc<dyn Worker> {
    use openai_protocol::{
        model_card::ModelCard,
        worker::{HealthCheckConfig, WorkerType},
    };

    let mut builder = BasicWorkerBuilder::new(url)
        .model(ModelCard::new("llama"))
        .worker_type(WorkerType::Regular)
        .runtime_type(RuntimeType::Sglang)
        .connection_mode(ConnectionMode::Http)
        .http_client(Arc::new(http_client()))
        .health_config(HealthCheckConfig {
            disable_health_check: true,
            ..Default::default()
        });
    if let Some((rank, size)) = dp {
        builder = builder.dp_config(rank, size);
    }
    Arc::new(builder.build())
}

fn warm_worker_cache(
    policy: &Arc<dyn crate::policies::LoadBalancingPolicy>,
    worker: &Arc<dyn Worker>,
    tokens: &[u32],
    text: &str,
) {
    use crate::policies::SelectWorkerInfo;

    let only = [Arc::clone(worker)];
    policy.select_worker(
        &only,
        &SelectWorkerInfo {
            tokens: Some(tokens),
            ..Default::default()
        },
    );
    policy.select_worker(
        &only,
        &SelectWorkerInfo {
            request_text: Some(text),
            ..Default::default()
        },
    );
}

#[tokio::test]
async fn rl_fanout_flush_cache_clears_succeeded_workers_and_keeps_failed_workers() {
    use axum::{
        body::Body,
        http::{Request, StatusCode},
    };
    use serde_json::json;
    use smg_rl::router;
    use tower::ServiceExt;

    use crate::{
        config::CacheIndexKind,
        policies::{
            CacheAwareConfig, CacheAwarePolicy, LoadBalancingPolicy, PolicyRegistry,
            SelectWorkerInfo,
        },
    };

    let (ok_url, ok_srv) = spawn_rl_control_stub(StatusCode::OK, json!({"success": true})).await;
    let (fail_url, fail_srv) =
        spawn_rl_control_stub(StatusCode::INTERNAL_SERVER_ERROR, json!({"error": "boom"})).await;
    let (soft_fail_url, soft_fail_srv) = spawn_rl_control_stub(
        StatusCode::OK,
        json!({"success": false, "message": "running requests"}),
    )
    .await;

    let policy_registry = Arc::new(PolicyRegistry::new(rl_cache_aware_policy_config()));
    let decode_hash_policy: Arc<dyn LoadBalancingPolicy> =
        Arc::new(CacheAwarePolicy::with_config(CacheAwareConfig {
            eviction_interval_secs: 0,
            cache_index: CacheIndexKind::Hash,
            cache_boundaries: vec![16],
            balance_abs_threshold: 32,
            ..Default::default()
        }));
    policy_registry.set_decode_policy(Arc::clone(&decode_hash_policy));

    let context = rl_enabled_context(Arc::clone(&policy_registry));
    let ok_worker = rl_sglang_worker(&ok_url, None);
    let fail_worker = rl_sglang_worker(&fail_url, None);
    let soft_fail_worker = rl_sglang_worker(&soft_fail_url, None);
    let idle_peer = rl_sglang_worker("http://idle-peer.invalid:8000", None);
    for w in [&ok_worker, &fail_worker, &soft_fail_worker] {
        context.worker_registry.register(Arc::clone(w)).unwrap();
    }

    let tree_policy = policy_registry.get_default_policy();
    let tokens_ok: Vec<u32> = (0..32).collect();
    let tokens_fail: Vec<u32> = (1000..1032).collect();
    let tokens_soft: Vec<u32> = (2000..2032).collect();
    let text_ok = "alpha system prompt for flushed rl worker";
    let text_fail = "omega system prompt for failed rl worker";
    let text_soft = "sigma system prompt for soft-failed rl worker";

    for policy in [&tree_policy, &decode_hash_policy] {
        warm_worker_cache(policy, &ok_worker, &tokens_ok, text_ok);
        warm_worker_cache(policy, &fail_worker, &tokens_fail, text_fail);
        warm_worker_cache(policy, &soft_fail_worker, &tokens_soft, text_soft);
    }
    for w in [&ok_worker, &fail_worker, &soft_fail_worker] {
        w.increment_load();
        w.increment_load();
    }

    let ok_and_idle = [Arc::clone(&ok_worker), Arc::clone(&idle_peer)];
    let fail_and_idle = [Arc::clone(&fail_worker), Arc::clone(&idle_peer)];
    let soft_and_idle = [Arc::clone(&soft_fail_worker), Arc::clone(&idle_peer)];

    assert_eq!(
        tree_policy.select_worker(
            &ok_and_idle,
            &SelectWorkerInfo {
                tokens: Some(&tokens_ok),
                ..Default::default()
            },
        ),
        Some(0),
        "pre-flush tree affinity must pick loaded ok_worker"
    );
    assert_eq!(
        decode_hash_policy.select_worker(
            &ok_and_idle,
            &SelectWorkerInfo {
                tokens: Some(&tokens_ok),
                ..Default::default()
            },
        ),
        Some(0),
        "pre-flush hash placement must pick loaded ok_worker"
    );

    let rl_state = Arc::clone(context.rl.as_ref().expect("rl state"));
    let resp = router::<()>(rl_state)
        .oneshot(
            Request::post("/engine/flush_cache?selector=engine%3Dsglang")
                .header("content-type", "application/json")
                .body(Body::from("{}"))
                .unwrap(),
        )
        .await
        .unwrap();
    ok_srv.abort();
    fail_srv.abort();
    soft_fail_srv.abort();
    assert_eq!(resp.status(), StatusCode::MULTI_STATUS);

    assert_eq!(
        tree_policy.select_worker(
            &ok_and_idle,
            &SelectWorkerInfo {
                tokens: Some(&tokens_ok),
                ..Default::default()
            },
        ),
        Some(1),
        "flushed ok_worker must lose token tree affinity"
    );
    assert_eq!(
        tree_policy.select_worker(
            &ok_and_idle,
            &SelectWorkerInfo {
                request_text: Some(text_ok),
                ..Default::default()
            },
        ),
        Some(1),
        "flushed ok_worker must lose text tree affinity"
    );
    assert_eq!(
        decode_hash_policy.select_worker(
            &ok_and_idle,
            &SelectWorkerInfo {
                tokens: Some(&tokens_ok),
                ..Default::default()
            },
        ),
        Some(1),
        "flushed ok_worker must lose hash placement"
    );

    assert_eq!(
        tree_policy.select_worker(
            &fail_and_idle,
            &SelectWorkerInfo {
                tokens: Some(&tokens_fail),
                ..Default::default()
            },
        ),
        Some(0),
        "500 fail_worker must retain token tree affinity"
    );
    assert_eq!(
        decode_hash_policy.select_worker(
            &fail_and_idle,
            &SelectWorkerInfo {
                tokens: Some(&tokens_fail),
                ..Default::default()
            },
        ),
        Some(0),
        "500 fail_worker must retain hash placement"
    );
    assert_eq!(
        tree_policy.select_worker(
            &soft_and_idle,
            &SelectWorkerInfo {
                tokens: Some(&tokens_soft),
                ..Default::default()
            },
        ),
        Some(0),
        "200 success:false worker must retain token tree affinity"
    );
}

#[tokio::test]
async fn rl_single_worker_flush_cache_clears_only_target_worker() {
    use axum::{
        body::Body,
        http::{Request, StatusCode},
    };
    use serde_json::json;
    use smg_rl::router;
    use tower::ServiceExt;

    use crate::policies::{PolicyRegistry, SelectWorkerInfo};

    let (w1_url, w1_srv) = spawn_rl_control_stub(StatusCode::OK, json!({"success": true})).await;
    let (w2_url, w2_srv) = spawn_rl_control_stub(StatusCode::OK, json!({"success": true})).await;

    let policy_registry = Arc::new(PolicyRegistry::new(rl_cache_aware_policy_config()));
    let context = rl_enabled_context(Arc::clone(&policy_registry));
    let w1 = rl_sglang_worker(&w1_url, None);
    let w2 = rl_sglang_worker(&w2_url, None);
    let idle_peer = rl_sglang_worker("http://idle-peer.invalid:8000", None);
    let w1_id = context
        .worker_registry
        .register(Arc::clone(&w1))
        .unwrap()
        .as_str()
        .to_string();
    let w2_id = context
        .worker_registry
        .register(Arc::clone(&w2))
        .unwrap()
        .as_str()
        .to_string();

    let policy = policy_registry.get_default_policy();
    let tokens_1: Vec<u32> = (0..32).collect();
    let tokens_2: Vec<u32> = (1000..1032).collect();
    warm_worker_cache(&policy, &w1, &tokens_1, "prompt one");
    warm_worker_cache(&policy, &w2, &tokens_2, "prompt two");
    w1.increment_load();
    w1.increment_load();
    w2.increment_load();
    w2.increment_load();

    let app = router::<()>(Arc::clone(context.rl.as_ref().expect("rl state")));
    let resp = app
        .clone()
        .oneshot(
            Request::post(format!("/workers/{w1_id}/engine/flush_cache"))
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);

    let w1_and_idle = [Arc::clone(&w1), Arc::clone(&idle_peer)];
    let w2_and_idle = [Arc::clone(&w2), Arc::clone(&idle_peer)];
    assert_eq!(
        policy.select_worker(
            &w1_and_idle,
            &SelectWorkerInfo {
                tokens: Some(&tokens_1),
                ..Default::default()
            },
        ),
        Some(1),
        "single-worker POST flush_cache must clear w1"
    );
    assert_eq!(
        policy.select_worker(
            &w2_and_idle,
            &SelectWorkerInfo {
                tokens: Some(&tokens_2),
                ..Default::default()
            },
        ),
        Some(0),
        "unrelated worker w2 must retain cache after w1 flush"
    );

    let resp = app
        .oneshot(
            Request::get(format!("/workers/{w2_id}/engine/flush_cache"))
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    w1_srv.abort();
    w2_srv.abort();
    assert_eq!(resp.status(), StatusCode::OK);

    assert_eq!(
        policy.select_worker(
            &w2_and_idle,
            &SelectWorkerInfo {
                tokens: Some(&tokens_2),
                ..Default::default()
            },
        ),
        Some(1),
        "single-worker GET flush_cache must clear w2"
    );
}

#[tokio::test]
async fn rl_update_weights_clears_cache_only_when_flush_cache_is_enabled() {
    use axum::{
        body::Body,
        http::{Request, StatusCode},
    };
    use serde_json::json;
    use smg_rl::router;
    use tower::ServiceExt;

    use crate::policies::{PolicyRegistry, SelectWorkerInfo};

    let (url, srv) = spawn_rl_control_stub(StatusCode::OK, json!({"success": true})).await;
    let policy_registry = Arc::new(PolicyRegistry::new(rl_cache_aware_policy_config()));
    let context = rl_enabled_context(Arc::clone(&policy_registry));
    let worker = rl_sglang_worker(&url, None);
    let idle_peer = rl_sglang_worker("http://idle-peer.invalid:8000", None);
    let id = context
        .worker_registry
        .register(Arc::clone(&worker))
        .unwrap()
        .as_str()
        .to_string();

    let policy = policy_registry.get_default_policy();
    let tokens: Vec<u32> = (0..32).collect();
    warm_worker_cache(&policy, &worker, &tokens, "refit prompt");
    worker.increment_load();
    worker.increment_load();

    let app = router::<()>(Arc::clone(context.rl.as_ref().expect("rl state")));
    let pair = [Arc::clone(&worker), Arc::clone(&idle_peer)];

    for (uri, body, label) in [
        (
            "/engine/update_weights_from_disk?selector=engine%3Dsglang".to_string(),
            r#"{"model_path":"/ckpt","flush_cache":false}"#,
            "disk flush_cache=false",
        ),
        (
            "/engine/update_weights_from_distributed?selector=engine%3Dsglang".to_string(),
            r#"{"names":["w"],"flush_cache":false}"#,
            "distributed flush_cache=false",
        ),
        (
            "/engine/pause_generation?selector=engine%3Dsglang".to_string(),
            r#"{"flush_cache":true}"#,
            "unrelated route with flush_cache=true",
        ),
    ] {
        let resp = app
            .clone()
            .oneshot(
                Request::post(uri)
                    .header("content-type", "application/json")
                    .body(Body::from(body))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK, "{label}");
        assert_eq!(
            policy.select_worker(
                &pair,
                &SelectWorkerInfo {
                    tokens: Some(&tokens),
                    ..Default::default()
                },
            ),
            Some(0),
            "{label} must not clear cache"
        );
    }

    for (idx, (uri, body, label)) in [
        (
            "/engine/update_weights_from_disk?selector=engine%3Dsglang".to_string(),
            r#"{"model_path":"/ckpt","flush_cache":true}"#,
            "disk flush_cache=true",
        ),
        (
            "/engine/update_weights_from_distributed?selector=engine%3Dsglang".to_string(),
            r#"{"names":["w"],"flush_cache":true}"#,
            "distributed flush_cache=true",
        ),
        (
            format!("/workers/{id}/engine/update_weights_from_disk"),
            r#"{"model_path":"/ckpt","weight_version":"42"}"#,
            "disk default flush_cache omitted",
        ),
    ]
    .into_iter()
    .enumerate()
    {
        let start = 100 + (idx as u32) * 100;
        let fresh_tokens: Vec<u32> = (start..start + 32).collect();
        warm_worker_cache(&policy, &worker, &fresh_tokens, &format!("refit {idx}"));
        assert_eq!(
            policy.select_worker(
                &pair,
                &SelectWorkerInfo {
                    tokens: Some(&fresh_tokens),
                    ..Default::default()
                },
            ),
            Some(0),
            "{label} pre-flush must stick to loaded worker"
        );
        let resp = app
            .clone()
            .oneshot(
                Request::post(uri)
                    .header("content-type", "application/json")
                    .body(Body::from(body))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK, "{label}");
        assert_eq!(
            policy.select_worker(
                &pair,
                &SelectWorkerInfo {
                    tokens: Some(&fresh_tokens),
                    ..Default::default()
                },
            ),
            Some(1),
            "{label} must clear cache"
        );
    }
    srv.abort();
}

#[tokio::test]
async fn rl_flush_cache_clears_all_dp_ranks_sharing_base_url() {
    use axum::{
        body::Body,
        http::{Request, StatusCode},
    };
    use serde_json::json;
    use smg_rl::router;
    use tower::ServiceExt;

    use crate::policies::{PolicyRegistry, SelectWorkerInfo};

    let (dp_url, dp_srv) = spawn_rl_control_stub(StatusCode::OK, json!({"success": true})).await;
    let (other_url, other_srv) =
        spawn_rl_control_stub(StatusCode::OK, json!({"success": true})).await;

    let policy_registry = Arc::new(PolicyRegistry::new(rl_cache_aware_policy_config()));
    let context = rl_enabled_context(Arc::clone(&policy_registry));
    let rank0 = rl_sglang_worker(&dp_url, Some((0, 2)));
    let rank1 = rl_sglang_worker(&dp_url, Some((1, 2)));
    let other = rl_sglang_worker(&other_url, Some((0, 2)));
    let idle_peer = rl_sglang_worker("http://idle-peer.invalid:8000", None);
    let rank0_id = context
        .worker_registry
        .register(Arc::clone(&rank0))
        .unwrap()
        .as_str()
        .to_string();
    context
        .worker_registry
        .register(Arc::clone(&rank1))
        .unwrap();
    context
        .worker_registry
        .register(Arc::clone(&other))
        .unwrap();

    let policy = policy_registry.get_default_policy();
    let tokens_r0: Vec<u32> = (0..32).collect();
    let tokens_r1: Vec<u32> = (1000..1032).collect();
    let tokens_other: Vec<u32> = (2000..2032).collect();
    warm_worker_cache(&policy, &rank0, &tokens_r0, "dp rank 0 prompt");
    warm_worker_cache(&policy, &rank1, &tokens_r1, "dp rank 1 prompt");
    warm_worker_cache(&policy, &other, &tokens_other, "other dp engine prompt");
    for w in [&rank0, &rank1, &other] {
        w.increment_load();
        w.increment_load();
    }

    let app = router::<()>(Arc::clone(context.rl.as_ref().expect("rl state")));
    let resp = app
        .oneshot(
            Request::post(format!("/workers/{rank0_id}/engine/flush_cache"))
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    dp_srv.abort();
    other_srv.abort();
    assert_eq!(resp.status(), StatusCode::OK);

    for (label, target, tokens) in [("rank0", &rank0, &tokens_r0), ("rank1", &rank1, &tokens_r1)] {
        let pair = [Arc::clone(target), Arc::clone(&idle_peer)];
        assert_eq!(
            policy.select_worker(
                &pair,
                &SelectWorkerInfo {
                    tokens: Some(tokens),
                    ..Default::default()
                },
            ),
            Some(1),
            "{label} must be cleared when its DP engine flushes"
        );
    }
    let other_pair = [Arc::clone(&other), Arc::clone(&idle_peer)];
    assert_eq!(
        policy.select_worker(
            &other_pair,
            &SelectWorkerInfo {
                tokens: Some(&tokens_other),
                ..Default::default()
            },
        ),
        Some(0),
        "other DP engine must retain cache"
    );
}

#[tokio::test]
async fn rl_flush_cache_clears_http_encode_dp_ranks_without_touching_non_dp_same_url() {
    use axum::{
        body::Body,
        http::{Request, StatusCode},
    };
    use openai_protocol::{
        model_card::ModelCard,
        worker::{HealthCheckConfig, WorkerType},
    };
    use serde_json::json;
    use smg_rl::router;
    use tower::ServiceExt;

    use crate::policies::{PolicyRegistry, SelectWorkerInfo};

    let (dp_url, dp_srv) = spawn_rl_control_stub(StatusCode::OK, json!({"success": true})).await;
    let policy_registry = Arc::new(PolicyRegistry::new(rl_cache_aware_policy_config()));
    let context = rl_enabled_context(Arc::clone(&policy_registry));

    let encode_dp = |rank: usize| -> Arc<dyn Worker> {
        Arc::new(
            BasicWorkerBuilder::new(&dp_url)
                .model(ModelCard::new("llama"))
                .worker_type(WorkerType::Encode)
                .runtime_type(RuntimeType::Sglang)
                .connection_mode(ConnectionMode::Http)
                .http_client(Arc::new(http_client()))
                .health_config(HealthCheckConfig {
                    disable_health_check: true,
                    ..Default::default()
                })
                .dp_config(rank, 2)
                .build(),
        )
    };
    let rank0 = encode_dp(0);
    let rank1 = encode_dp(1);
    let non_dp = rl_sglang_worker(&dp_url, None);
    let idle_peer = rl_sglang_worker("http://idle-peer.invalid:8000", None);
    let rank0_id = context
        .worker_registry
        .register(Arc::clone(&rank0))
        .unwrap()
        .as_str()
        .to_string();
    context
        .worker_registry
        .register(Arc::clone(&rank1))
        .unwrap();
    context
        .worker_registry
        .register(Arc::clone(&non_dp))
        .unwrap();

    let policy = policy_registry.get_default_policy();
    let tokens_r0: Vec<u32> = (0..32).collect();
    let tokens_r1: Vec<u32> = (1000..1032).collect();
    let tokens_plain: Vec<u32> = (2000..2032).collect();
    warm_worker_cache(&policy, &rank0, &tokens_r0, "encode dp rank 0");
    warm_worker_cache(&policy, &rank1, &tokens_r1, "encode dp rank 1");
    warm_worker_cache(&policy, &non_dp, &tokens_plain, "non-dp same url");
    for w in [&rank0, &rank1, &non_dp] {
        w.increment_load();
        w.increment_load();
    }

    let app = router::<()>(Arc::clone(context.rl.as_ref().expect("rl state")));
    let resp = app
        .oneshot(
            Request::post(format!("/workers/{rank0_id}/engine/flush_cache"))
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    dp_srv.abort();
    assert_eq!(resp.status(), StatusCode::OK);

    for (label, target, tokens) in [("rank0", &rank0, &tokens_r0), ("rank1", &rank1, &tokens_r1)] {
        let pair = [Arc::clone(target), Arc::clone(&idle_peer)];
        assert_eq!(
            policy.select_worker(
                &pair,
                &SelectWorkerInfo {
                    tokens: Some(tokens),
                    ..Default::default()
                },
            ),
            Some(1),
            "{label} must be cleared even when RoutingPool::of returns None"
        );
    }
    let plain_pair = [Arc::clone(&non_dp), Arc::clone(&idle_peer)];
    assert_eq!(
        policy.select_worker(
            &plain_pair,
            &SelectWorkerInfo {
                tokens: Some(&tokens_plain),
                ..Default::default()
            },
        ),
        Some(0),
        "non-DP worker sharing base_url must retain cache"
    );
}

#[tokio::test]
async fn policy_cache_clear_reports_spawn_blocking_panic_as_error() {
    let panicked = tokio::task::spawn_blocking(|| panic!("simulated cleanup panic"));
    let err = finish_cache_clear(1, panicked)
        .await
        .expect_err("panicking cleanup must return Err");
    assert!(
        err.contains("simulated cleanup panic"),
        "expected panic detail in cleanup error, got {err}"
    );
}

#[tokio::test]
async fn rl_flush_cache_clears_trailing_slash_http_dp_siblings() {
    use axum::{
        body::Body,
        http::{Request, StatusCode},
    };
    use serde_json::json;
    use smg_rl::router;
    use tower::ServiceExt;

    use crate::policies::{PolicyRegistry, SelectWorkerInfo};

    let (dp_url, dp_srv) = spawn_rl_control_stub(StatusCode::OK, json!({"success": true})).await;
    let trailing_url = format!("{dp_url}/");
    let policy_registry = Arc::new(PolicyRegistry::new(rl_cache_aware_policy_config()));
    let context = rl_enabled_context(Arc::clone(&policy_registry));

    let rank0 = rl_sglang_worker(&trailing_url, Some((0, 2)));
    let rank1 = rl_sglang_worker(&trailing_url, Some((1, 2)));
    let idle_peer = rl_sglang_worker("http://idle-peer.invalid:8000", None);
    let rank0_id = context
        .worker_registry
        .register(Arc::clone(&rank0))
        .unwrap()
        .as_str()
        .to_string();
    context
        .worker_registry
        .register(Arc::clone(&rank1))
        .unwrap();

    let policy = policy_registry.get_default_policy();
    let tokens_r0: Vec<u32> = (0..32).collect();
    let tokens_r1: Vec<u32> = (1000..1032).collect();
    warm_worker_cache(&policy, &rank0, &tokens_r0, "trailing slash rank 0");
    warm_worker_cache(&policy, &rank1, &tokens_r1, "trailing slash rank 1");
    rank0.increment_load();
    rank0.increment_load();
    rank1.increment_load();
    rank1.increment_load();

    let app = router::<()>(Arc::clone(context.rl.as_ref().expect("rl state")));
    let resp = app
        .oneshot(
            Request::post(format!("/workers/{rank0_id}/engine/flush_cache"))
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    dp_srv.abort();
    assert_eq!(resp.status(), StatusCode::OK);

    for (label, target, tokens) in [("rank0", &rank0, &tokens_r0), ("rank1", &rank1, &tokens_r1)] {
        let pair = [Arc::clone(target), Arc::clone(&idle_peer)];
        assert_eq!(
            policy.select_worker(
                &pair,
                &SelectWorkerInfo {
                    tokens: Some(tokens),
                    ..Default::default()
                },
            ),
            Some(1),
            "{label} with trailing-slash URL must be cleared"
        );
    }
}

#[test]
fn registry_rl_view_dp_rank_urls_uses_snapshot_for_encoders_and_trailing_slashes() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use openai_protocol::{
        model_card::ModelCard,
        worker::{HealthCheckConfig, WorkerType},
    };
    use smg_worker::test_support::counting_identity_reads;

    let wrap = |inner: Arc<dyn Worker>| {
        let u = Arc::new(AtomicUsize::new(0));
        let m = Arc::new(AtomicUsize::new(0));
        let w = counting_identity_reads(inner, Arc::clone(&u), Arc::clone(&m));
        (w, u, m)
    };
    let encode_dp = |rank: usize| -> Arc<dyn Worker> {
        Arc::new(
            BasicWorkerBuilder::new("http://dp-enc:30000/")
                .model(ModelCard::new("llama"))
                .worker_type(WorkerType::Encode)
                .runtime_type(RuntimeType::Sglang)
                .connection_mode(ConnectionMode::Http)
                .http_client(Arc::new(http_client()))
                .health_config(HealthCheckConfig {
                    disable_health_check: true,
                    ..Default::default()
                })
                .dp_config(rank, 2)
                .build(),
        )
    };
    let (enc0, enc0_u, enc0_m) = wrap(encode_dp(0));
    let (enc1, enc1_u, enc1_m) = wrap(encode_dp(1));
    let (unrelated, unrel_u, unrel_m) =
        wrap(rl_sglang_worker("http://other-dp:30000", Some((0, 2))));
    let view = view_over(vec![
        enc0,
        enc1,
        rl_sglang_worker("http://dp-enc:30000/", None),
        unrelated,
        grpc_worker("grpc://unrelated:50051"),
    ]);
    for c in [&enc0_u, &enc0_m, &enc1_u, &enc1_m, &unrel_u, &unrel_m] {
        c.store(0, Ordering::SeqCst);
    }

    assert_eq!(
        view.dp_rank_url("http://dp-enc:30000", 0),
        Some("http://dp-enc:30000/@0".to_string())
    );
    let mut urls = view.dp_rank_urls("http://dp-enc:30000");
    urls.sort();
    assert_eq!(
        urls,
        vec![
            "http://dp-enc:30000/@0".to_string(),
            "http://dp-enc:30000/@1".to_string(),
        ]
    );
    for (name, c) in [
        ("enc0 url", &enc0_u),
        ("enc0 metadata", &enc0_m),
        ("enc1 url", &enc1_u),
        ("enc1 metadata", &enc1_m),
        ("unrelated url", &unrel_u),
        ("unrelated metadata", &unrel_m),
    ] {
        assert_eq!(
            c.load(Ordering::SeqCst),
            0,
            "cold dp_rank lookup must not read {name}"
        );
    }
    assert!(
        view.control_clients
            .lock()
            .expect("control_clients")
            .is_empty(),
        "dp_rank_urls must read RoutingSnapshot directly without building control clients"
    );
}

#[test]
fn policy_cache_clear_needs_clear_matches_live_cache_aware_policies() {
    use openai_protocol::UNKNOWN_MODEL_ID;

    use crate::{
        config::{PolicyConfig, RoutingKeyOverrideConfig},
        policies::Side,
    };

    let worker_of = |worker_type: WorkerType, model_id: &str| RlWorkerInfo {
        id: "w0".to_string(),
        url: "ipc:///tmp/smg-zmq/w@0".to_string(),
        base_url: "ipc:///tmp/smg-zmq/w".to_string(),
        api_key: None,
        model_id: model_id.to_string(),
        runtime: RuntimeType::TokenSpeed,
        worker_type,
        connection_mode: ConnectionMode::Zmq,
        status: WorkerStatus::Ready,
        is_dp_aware: true,
        dp_size: Some(2),
        labels: HashMap::new(),
        control_url: None,
        control_dial_url: None,
        control_client: Ok(Arc::new(http_client())),
        control_calls: None,
    };
    let regular_llama = worker_of(WorkerType::Regular, "llama");
    let regular_other = worker_of(WorkerType::Regular, "other");
    let regular_unknown = worker_of(WorkerType::Regular, UNKNOWN_MODEL_ID);
    let prefill_llama = worker_of(WorkerType::Prefill, "llama");
    let decode_llama = worker_of(WorkerType::Decode, "llama");
    let encode_llama = worker_of(WorkerType::Encode, "llama");

    let rr_registry = Arc::new(PolicyRegistry::new(PolicyConfig::RoundRobin));
    let rr = PolicyCacheClear(Arc::clone(&rr_registry));
    assert!(!rr.needs_clear());
    assert!(
        rr.may_activate_clear(&regular_llama),
        "pending worker-policy installation must keep ranked dispatch"
    );
    rr_registry.on_worker_added("llama", None);
    assert!(!rr.needs_clear());
    assert!(
        !rr.may_activate_clear(&regular_llama),
        "installed non-cache-aware model policy keeps fail-fast unranked dispatch"
    );
    assert!(rr.may_activate_clear(&regular_other));
    assert!(rr.may_activate_clear(&regular_unknown));
    assert!(rr.may_activate_clear(&prefill_llama));
    assert!(rr.may_activate_clear(&decode_llama));
    assert!(rr.may_activate_clear(&encode_llama));
    rr_registry.set_side_policy(Side::Prefill, &PolicyConfig::RoundRobin);
    rr_registry.set_side_policy(Side::Decode, &PolicyConfig::RoundRobin);
    rr_registry.set_side_policy(Side::Encode, &PolicyConfig::RoundRobin);
    assert!(!rr.may_activate_clear(&prefill_llama));
    assert!(!rr.may_activate_clear(&decode_llama));
    assert!(!rr.may_activate_clear(&encode_llama));

    let ca = PolicyCacheClear(Arc::new(
        PolicyRegistry::new(rl_cache_aware_policy_config()),
    ));
    assert!(ca.needs_clear());
    assert!(ca.may_activate_clear(&regular_llama));

    let gc_registry = Arc::new(PolicyRegistry::for_engine(
        PolicyConfig::RoundRobin,
        RoutingKeyOverrideConfig::default(),
    ));
    let gc = PolicyCacheClear(Arc::clone(&gc_registry));
    assert!(!gc.needs_clear());
    assert!(gc.may_activate_clear(&regular_llama));
    gc_registry.on_worker_added("llama", None);
    assert!(gc.may_activate_clear(&regular_llama));
}

struct StaticDpView(Vec<RlWorkerInfo>);

impl RlWorkerView for StaticDpView {
    fn list(&self) -> Vec<RlWorkerInfo> {
        self.0.clone()
    }
    fn get(&self, id: &str) -> Option<RlWorkerInfo> {
        self.0.iter().find(|w| w.id == id).cloned()
    }
    fn dp_rank_urls(&self, base_url: &str) -> Vec<String> {
        self.0
            .iter()
            .filter(|w| w.is_dp_aware && w.base_url == base_url)
            .map(|w| w.url.clone())
            .collect()
    }
    fn dp_rank_url(&self, base_url: &str, rank: usize) -> Option<String> {
        let expected = format!("{base_url}@{rank}");
        self.0
            .iter()
            .find(|w| w.is_dp_aware && w.url == expected)
            .map(|w| w.url.clone())
    }
}

type GatedReleaseRx = oneshot::Receiver<Vec<RankedOutcome>>;

struct GatedZmq {
    started: Mutex<Option<oneshot::Sender<()>>>,
    release: Mutex<Option<GatedReleaseRx>>,
    unranked: AtomicUsize,
    ranked: AtomicUsize,
}

impl GatedZmq {
    fn new(started: oneshot::Sender<()>, release: GatedReleaseRx) -> Arc<Self> {
        Arc::new(Self {
            started: Mutex::new(Some(started)),
            release: Mutex::new(Some(release)),
            unranked: AtomicUsize::new(0),
            ranked: AtomicUsize::new(0),
        })
    }
}

impl fmt::Debug for GatedZmq {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("GatedZmq")
    }
}

#[async_trait::async_trait]
impl RlControlCalls for GatedZmq {
    async fn call(
        &self,
        _method: &str,
        _body: Option<serde_json::Value>,
        _timeout: Duration,
    ) -> Result<Vec<RankReply>, CallFailure> {
        self.unranked.fetch_add(1, Ordering::SeqCst);
        if let Some(tx) = self.started.lock().unwrap().take() {
            let _ = tx.send(());
        }
        let rx = self.release.lock().unwrap().take().expect("release");
        rx.await
            .expect("outcomes")
            .into_iter()
            .map(|(_, res)| res)
            .collect()
    }

    async fn call_ranked(
        &self,
        _method: &str,
        _body: Option<serde_json::Value>,
        _timeout: Duration,
        on_rank_ok: &(dyn Fn(Option<usize>) + Send + Sync),
    ) -> Result<Vec<RankedOutcome>, CallFailure> {
        self.ranked.fetch_add(1, Ordering::SeqCst);
        if let Some(tx) = self.started.lock().unwrap().take() {
            let _ = tx.send(());
        }
        let rx = self.release.lock().unwrap().take().expect("release");
        let outcomes = rx.await.expect("outcomes");
        for (rank, res) in &outcomes {
            if matches!(res, Ok(reply) if reply.success) {
                on_rank_ok(*rank);
            }
        }
        Ok(outcomes)
    }
}

fn gated_dp_worker(
    id: &str,
    base_url: &str,
    rank: usize,
    worker_type: WorkerType,
    model_id: &str,
    calls: Arc<dyn RlControlCalls>,
) -> RlWorkerInfo {
    RlWorkerInfo {
        id: id.to_string(),
        url: format!("{base_url}@{rank}"),
        base_url: base_url.to_string(),
        api_key: None,
        model_id: model_id.to_string(),
        runtime: RuntimeType::TokenSpeed,
        worker_type,
        connection_mode: ConnectionMode::Zmq,
        status: WorkerStatus::Ready,
        is_dp_aware: true,
        dp_size: Some(2),
        labels: HashMap::new(),
        control_url: None,
        control_dial_url: None,
        control_client: Ok(Arc::new(http_client())),
        control_calls: Some(calls),
    }
}

#[tokio::test]
async fn policy_cache_clear_clears_grand_central_prefixes_after_mid_flight_reload() {
    use axum::{
        body::Body,
        http::{Request, StatusCode},
    };
    use smg_grand_central::{
        document::{AppliedSpec, PolicySpec},
        engine::InProcess,
    };
    use smg_rl::{router, RlConfig};
    use tower::ServiceExt;

    use crate::config::{PolicyConfig, RoutingKeyOverrideConfig};

    let base_url = "ipc:///tmp/smg-zmq/gc-dp";
    for (label, outcomes, expected_status, expected_remaining) in [
        (
            "full success",
            vec![
                (
                    Some(0),
                    Ok(RankReply {
                        success: true,
                        message: String::new(),
                    }),
                ),
                (
                    Some(1),
                    Ok(RankReply {
                        success: true,
                        message: String::new(),
                    }),
                ),
            ],
            StatusCode::OK,
            vec!["ipc:///tmp/smg-zmq/other@0".to_string()],
        ),
        (
            "partial ack",
            vec![
                (
                    Some(0),
                    Ok(RankReply {
                        success: true,
                        message: String::new(),
                    }),
                ),
                (Some(1), Err(CallFailure::Timeout)),
            ],
            StatusCode::GATEWAY_TIMEOUT,
            vec![
                "ipc:///tmp/smg-zmq/gc-dp@1".to_string(),
                "ipc:///tmp/smg-zmq/other@0".to_string(),
            ],
        ),
    ] {
        let policies = Arc::new(PolicyRegistry::for_engine(
            PolicyConfig::RoundRobin,
            RoutingKeyOverrideConfig::default(),
        ));
        let mut rr_doc = PolicySpec::preset("round_robin").expect("round_robin preset");
        rr_doc.generation = 1;
        let rr_spec = AppliedSpec::validate(&rr_doc).expect("valid round_robin spec");
        let engine: &'static InProcess = Box::leak(Box::new(InProcess::new(rr_spec)));
        policies.set_engine(engine);
        assert!(!policies.has_cache_aware_policy());

        let (started_tx, started_rx) = oneshot::channel();
        let (release_tx, release_rx) = oneshot::channel();
        let gated = GatedZmq::new(started_tx, release_rx);
        let calls: Arc<dyn RlControlCalls> = Arc::clone(&gated) as Arc<dyn RlControlCalls>;
        let workers_view = Arc::new(StaticDpView(vec![
            gated_dp_worker(
                "dp0",
                base_url,
                0,
                WorkerType::Regular,
                "llama",
                Arc::clone(&calls),
            ),
            gated_dp_worker("dp1", base_url, 1, WorkerType::Regular, "llama", calls),
        ]));
        let cfg = RlConfig {
            enabled: true,
            control_timeout_secs: 5,
            fanout_concurrency: 4,
        };
        let state = Arc::new(
            RlState::new(workers_view, cfg)
                .with_cache_clear(Arc::new(PolicyCacheClear(Arc::clone(&policies)))),
        );
        let app = router::<()>(state);
        let workers = WorkerRegistry::new();

        let (resp, trees) = tokio::join!(
            app.oneshot(
                Request::post("/workers/dp0/engine/update_weights_from_disk")
                    .header("content-type", "application/json")
                    .body(Body::from(r#"{"model_path":"/ckpt"}"#))
                    .unwrap(),
            ),
            async {
                started_rx.await.expect("zmq refit dispatched");
                let mut ca_doc = PolicySpec::preset("cache_aware").expect("cache_aware preset");
                ca_doc.generation = 2;
                let ca_spec = AppliedSpec::validate(&ca_doc).expect("valid cache_aware spec");
                policies
                    .put_pushed(engine, &workers, ca_doc, ca_spec)
                    .expect("reload to cache_aware");
                assert!(policies.has_cache_aware_policy());
                let trees = policies.lent_trees().expect("lent trees created on reload");
                let tree = trees.token_tree("llama");
                let tokens: Vec<u32> = (0..64).collect();
                tree.insert_tokens(&tokens, "ipc:///tmp/smg-zmq/gc-dp@0");
                tree.insert_tokens(&tokens, "ipc:///tmp/smg-zmq/gc-dp@1");
                tree.insert_tokens(&tokens, "ipc:///tmp/smg-zmq/other@0");
                release_tx.send(outcomes).unwrap();
                trees
            }
        );
        let resp = resp.unwrap();
        assert_eq!(resp.status(), expected_status, "{label}");
        let mut remaining: Vec<String> = trees
            .token_tree("llama")
            .get_tenant_token_counts()
            .into_keys()
            .collect();
        remaining.sort();
        assert_eq!(
            remaining, expected_remaining,
            "{label}: mid-flight Grand Central reload must clear acknowledged ranks"
        );
    }
}

#[tokio::test]
async fn policy_cache_clear_clears_classic_cache_aware_after_mid_flight_worker_policy_install() {
    use axum::{
        body::Body,
        http::{Request, StatusCode},
    };
    use openai_protocol::{model_card::ModelCard, worker::HealthCheckConfig};
    use smg_rl::{router, RlConfig};
    use tower::ServiceExt;

    use crate::{config::PolicyConfig, policies::as_cache_aware};

    let base_url = "ipc:///tmp/smg-zmq/classic-dp";
    for (label, outcomes, expected_status, expected_remaining) in [
        (
            "full success",
            vec![
                (
                    Some(0),
                    Ok(RankReply {
                        success: true,
                        message: String::new(),
                    }),
                ),
                (
                    Some(1),
                    Ok(RankReply {
                        success: true,
                        message: String::new(),
                    }),
                ),
            ],
            StatusCode::OK,
            vec!["ipc:///tmp/smg-zmq/other@0".to_string()],
        ),
        (
            "partial ack",
            vec![
                (
                    Some(0),
                    Ok(RankReply {
                        success: true,
                        message: String::new(),
                    }),
                ),
                (Some(1), Err(CallFailure::Timeout)),
            ],
            StatusCode::GATEWAY_TIMEOUT,
            vec![
                "ipc:///tmp/smg-zmq/classic-dp@1".to_string(),
                "ipc:///tmp/smg-zmq/other@0".to_string(),
            ],
        ),
    ] {
        let policies = Arc::new(PolicyRegistry::new(PolicyConfig::RoundRobin));
        assert!(!policies.has_cache_aware_policy());

        let (started_tx, started_rx) = oneshot::channel();
        let (release_tx, release_rx) = oneshot::channel();
        let gated = GatedZmq::new(started_tx, release_rx);
        let calls: Arc<dyn RlControlCalls> = Arc::clone(&gated) as Arc<dyn RlControlCalls>;
        let workers_view = Arc::new(StaticDpView(vec![
            gated_dp_worker(
                "dp0",
                base_url,
                0,
                WorkerType::Regular,
                "llama",
                Arc::clone(&calls),
            ),
            gated_dp_worker("dp1", base_url, 1, WorkerType::Regular, "llama", calls),
        ]));
        let cfg = RlConfig {
            enabled: true,
            control_timeout_secs: 5,
            fanout_concurrency: 4,
        };
        let state = Arc::new(
            RlState::new(workers_view, cfg)
                .with_cache_clear(Arc::new(PolicyCacheClear(Arc::clone(&policies)))),
        );
        let app = router::<()>(state);

        let make_worker = |url: &str, dp: Option<(usize, usize)>| -> Arc<dyn Worker> {
            let mut builder = BasicWorkerBuilder::new(url)
                .model(ModelCard::new("llama"))
                .connection_mode(ConnectionMode::Zmq)
                .health_config(HealthCheckConfig {
                    disable_health_check: true,
                    ..Default::default()
                });
            if let Some((rank, size)) = dp {
                builder = builder.dp_config(rank, size);
            }
            Arc::new(builder.build())
        };

        let (resp, policy) = tokio::join!(
            app.oneshot(
                Request::post("/workers/dp0/engine/update_weights_from_disk")
                    .header("content-type", "application/json")
                    .body(Body::from(r#"{"model_path":"/ckpt"}"#))
                    .unwrap(),
            ),
            async {
                started_rx.await.expect("zmq refit dispatched");
                let policy = policies.on_worker_added("llama", Some("cache_aware"));
                assert!(policies.has_cache_aware_policy());
                let workers = vec![
                    make_worker(base_url, Some((0, 2))),
                    make_worker(base_url, Some((1, 2))),
                    make_worker("ipc:///tmp/smg-zmq/other", Some((0, 1))),
                ];
                as_cache_aware(policy.as_ref())
                    .expect("cache_aware policy installed")
                    .init_workers(&workers);
                release_tx.send(outcomes).unwrap();
                policy
            }
        );
        let resp = resp.unwrap();
        assert_eq!(resp.status(), expected_status, "{label}");
        assert_eq!(gated.ranked.load(Ordering::SeqCst), 1);
        assert_eq!(gated.unranked.load(Ordering::SeqCst), 0);
        let remaining = as_cache_aware(policy.as_ref())
            .expect("cache_aware")
            .tree_tenants_for_test("llama");
        assert_eq!(
            remaining, expected_remaining,
            "{label}: mid-flight classic cache_aware hint install must clear acknowledged ranks"
        );
    }

    // Once the worker's non-cache-aware model policy is installed, flushing calls stay on the
    // fail-fast unranked path.
    let rr_policies = Arc::new(PolicyRegistry::new(PolicyConfig::RoundRobin));
    rr_policies.on_worker_added("llama", None);
    let (started_tx, started_rx) = oneshot::channel();
    let (release_tx, release_rx) = oneshot::channel();
    let gated = GatedZmq::new(started_tx, release_rx);
    let calls: Arc<dyn RlControlCalls> = Arc::clone(&gated) as Arc<dyn RlControlCalls>;
    let workers_view = Arc::new(StaticDpView(vec![
        gated_dp_worker(
            "dp0",
            base_url,
            0,
            WorkerType::Regular,
            "llama",
            Arc::clone(&calls),
        ),
        gated_dp_worker("dp1", base_url, 1, WorkerType::Regular, "llama", calls),
    ]));
    let app = router::<()>(Arc::new(
        RlState::new(
            workers_view,
            RlConfig {
                enabled: true,
                control_timeout_secs: 5,
                fanout_concurrency: 4,
            },
        )
        .with_cache_clear(Arc::new(PolicyCacheClear(rr_policies))),
    ));
    let (resp, ()) = tokio::join!(
        app.oneshot(
            Request::post("/workers/dp0/engine/flush_cache")
                .header("content-type", "application/json")
                .body(Body::from("{}"))
                .unwrap(),
        ),
        async {
            started_rx.await.expect("unranked flush dispatched");
            release_tx
                .send(vec![(
                    Some(0),
                    Ok(RankReply {
                        success: true,
                        message: String::new(),
                    }),
                )])
                .unwrap();
        }
    );
    assert_eq!(resp.unwrap().status(), StatusCode::OK);
    assert_eq!(gated.unranked.load(Ordering::SeqCst), 1);
    assert_eq!(gated.ranked.load(Ordering::SeqCst), 0);
}

#[tokio::test]
async fn policy_cache_clear_clears_grand_central_prefixes_in_put_pushed_pre_refresh_window() {
    use axum::{
        body::Body,
        http::{Request, StatusCode},
    };
    use smg_grand_central::{
        document::{AppliedSpec, PolicySpec},
        engine::InProcess,
    };
    use smg_rl::{router, RlConfig};
    use tower::ServiceExt;

    use crate::{
        config::{PolicyConfig, RoutingKeyOverrideConfig},
        policies::LentTrees,
    };

    let base_url = "ipc:///tmp/smg-zmq/gc-window-dp";
    for (label, outcomes, expected_status, expected_remaining) in [
        (
            "full success",
            vec![
                (
                    Some(0),
                    Ok(RankReply {
                        success: true,
                        message: String::new(),
                    }),
                ),
                (
                    Some(1),
                    Ok(RankReply {
                        success: true,
                        message: String::new(),
                    }),
                ),
            ],
            StatusCode::OK,
            vec!["ipc:///tmp/smg-zmq/other@0".to_string()],
        ),
        (
            "partial ack",
            vec![
                (
                    Some(0),
                    Ok(RankReply {
                        success: true,
                        message: String::new(),
                    }),
                ),
                (Some(1), Err(CallFailure::Timeout)),
            ],
            StatusCode::GATEWAY_TIMEOUT,
            vec![
                "ipc:///tmp/smg-zmq/gc-window-dp@1".to_string(),
                "ipc:///tmp/smg-zmq/other@0".to_string(),
            ],
        ),
    ] {
        let policies = Arc::new(PolicyRegistry::for_engine(
            PolicyConfig::RoundRobin,
            RoutingKeyOverrideConfig::default(),
        ));
        let mut rr_doc = PolicySpec::preset("round_robin").expect("round_robin preset");
        rr_doc.generation = 1;
        let rr_spec = AppliedSpec::validate(&rr_doc).expect("valid round_robin spec");
        let engine: &'static InProcess = Box::leak(Box::new(InProcess::new(rr_spec)));
        policies.set_engine(engine);
        assert!(!policies.has_cache_aware_policy());

        let (started_tx, started_rx) = oneshot::channel();
        let (release_tx, release_rx) = oneshot::channel();
        let gated = GatedZmq::new(started_tx, release_rx);
        let calls: Arc<dyn RlControlCalls> = Arc::clone(&gated) as Arc<dyn RlControlCalls>;
        let workers_view = Arc::new(StaticDpView(vec![
            gated_dp_worker(
                "dp0",
                base_url,
                0,
                WorkerType::Regular,
                "llama",
                Arc::clone(&calls),
            ),
            gated_dp_worker("dp1", base_url, 1, WorkerType::Regular, "llama", calls),
        ]));
        let cfg = RlConfig {
            enabled: true,
            control_timeout_secs: 5,
            fanout_concurrency: 4,
        };
        let state = Arc::new(
            RlState::new(workers_view, cfg)
                .with_cache_clear(Arc::new(PolicyCacheClear(Arc::clone(&policies)))),
        );
        let app = router::<()>(state);
        let workers = WorkerRegistry::new();

        let (resp, trees) = tokio::join!(
            app.oneshot(
                Request::post("/workers/dp0/engine/update_weights_from_disk")
                    .header("content-type", "application/json")
                    .body(Body::from(r#"{"model_path":"/ckpt"}"#))
                    .unwrap(),
            ),
            async {
                started_rx.await.expect("zmq refit dispatched");
                let mut ca_doc = PolicySpec::preset("cache_aware").expect("cache_aware preset");
                ca_doc.generation = 2;
                let ca_spec = AppliedSpec::validate(&ca_doc).expect("valid cache_aware spec");
                // Reproduce the put_pushed window after trees_under + engine.apply and before
                // read_spec_again refreshes the cached flag.
                let cell = policies.lent_cell();
                let _ = LentTrees::under(&cell, ca_doc, true, ca_spec.block_size(), &workers);
                engine.apply(ca_spec).expect("apply cache_aware spec");
                let trees = policies.lent_trees().expect("lent trees installed");
                let tree = trees.token_tree("llama");
                let tokens: Vec<u32> = (0..64).collect();
                tree.insert_tokens(&tokens, "ipc:///tmp/smg-zmq/gc-window-dp@0");
                tree.insert_tokens(&tokens, "ipc:///tmp/smg-zmq/gc-window-dp@1");
                tree.insert_tokens(&tokens, "ipc:///tmp/smg-zmq/other@0");
                release_tx.send(outcomes).unwrap();
                trees
            }
        );
        let resp = resp.unwrap();
        assert_eq!(resp.status(), expected_status, "{label}");
        let mut remaining: Vec<String> = trees
            .token_tree("llama")
            .get_tenant_token_counts()
            .into_keys()
            .collect();
        remaining.sort();
        assert_eq!(
            remaining, expected_remaining,
            "{label}: final ack before read_spec_again must still clear Grand Central trees"
        );
    }
}
