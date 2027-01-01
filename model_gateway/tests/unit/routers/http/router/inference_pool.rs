#![expect(
    clippy::unwrap_used,
    reason = "unit test helpers panic on setup failure"
)]

use std::{
    net::{SocketAddr, TcpListener as StdTcpListener},
    sync::{
        atomic::{AtomicUsize, Ordering},
        Arc,
    },
};

use axum::{
    body::Body,
    extract::Request,
    http::{
        header::{HeaderName, HeaderValue, CONTENT_TYPE, HOST},
        Method, StatusCode,
    },
    response::IntoResponse,
    routing::{get, post},
    Extension, Json, Router as AxumRouter,
};
use axum_server::tls_rustls::RustlsConfig;
use bytes::Bytes;
use openai_protocol::{
    chat::ChatCompletionRequest, model_card::ModelCard,
    realtime_session::RealtimeSessionCreateRequest, transcription::TranscriptionRequest,
};
use openssl::{
    asn1::Asn1Time,
    bn::BigNum,
    hash::MessageDigest,
    pkey::PKey,
    rsa::Rsa,
    x509::{extension::SubjectAlternativeName, X509NameBuilder, X509},
};
use parking_lot::Mutex;
use rustls::{
    crypto::ring,
    pki_types::{CertificateDer, PrivateKeyDer, PrivatePkcs8KeyDer},
    server::{ClientHello, ResolvesServerCert},
    sign::CertifiedKey,
    ServerConfig,
};
use serde_json::json;
use smg_gateway_api::{
    compiler::{BackendTlsTargetKey, CompiledBackendTls, CompiledGateway, CompiledGatewayState},
    matcher::{
        AppProtocol, BackendTarget, CompiledListener, CompiledRule, ListenerProtocol, PathMatcher,
        RequestMatcher, RouteEntry, RouteTable, RouteTimeouts, ValueMatcher, WeightedBackend,
        WeightedBackends,
    },
    snapshot_channel, ObjectKey,
};
use smg_service_discovery::EndpointSliceStore;
use smg_worker::{
    connection::backend_tls::BackendTlsPolicyConfig,
    inference_pool::{InferencePoolKey, INFERENCE_POOL_DISCOVERY_PROVIDER, INFERENCE_POOL_LABEL},
    labels::DISCOVERY_PROVIDER_LABEL,
    test_support::no_health_check,
};
use tokio::net::TcpListener;
use tower::ServiceExt;

use super::{
    tests::{
        fixed_status_upstream, streamed_request, streaming_router, streaming_router_placed_by,
        streaming_router_with_registry,
    },
    *,
};
use crate::{
    config::{types::PolicyConfig, RouterConfig},
    gateway_api::{
        dispatcher::{GatewayApiDispatcher, GatewayApiDispatcherConfig},
        runtime::inference_pool_router,
        service_proxy::{ServiceProxy, ServiceProxyConfig},
    },
    middleware::{tenant_resolution::TenantResolutionState, RouteRequestMeta, TenantKey},
    routers::{
        common::{placement::tests::engine_registry, test_support::fast_retry_config},
        error::extract_error_code_from_response,
        grpc::backend_client::BasicWorkerBuilder,
        inference_pool::{InferencePoolScope, PoolTlsContext},
    },
    server::install_crypto_provider,
};

const MODEL: &str = "llama-3";

fn pool_worker(url: &str, pool: Option<&str>) -> BasicWorker {
    typed_pool_worker(url, pool, WorkerType::Regular, ConnectionMode::Http)
}

fn typed_pool_worker(
    url: &str,
    pool: Option<&str>,
    worker_type: WorkerType,
    connection_mode: ConnectionMode,
) -> BasicWorker {
    let mut builder = BasicWorkerBuilder::new(url)
        .model(ModelCard::new(MODEL))
        .worker_type(worker_type)
        .connection_mode(connection_mode)
        .health_config(no_health_check());
    if let Some(pool) = pool {
        builder = builder
            .label(INFERENCE_POOL_LABEL, pool)
            .label(DISCOVERY_PROVIDER_LABEL, INFERENCE_POOL_DISCOVERY_PROVIDER);
    }
    builder.build()
}

fn meta_with_scope(scope: Arc<InferencePoolScope>) -> TenantRequestMeta {
    RouteRequestMeta::new(TenantKey::new("tenant-a")).with_extension(scope)
}

fn chat_request() -> Arc<ChatCompletionRequest> {
    Arc::new(
        serde_json::from_value(json!({
            "model": MODEL,
            "messages": [{"role": "user", "content": "hello"}]
        }))
        .unwrap(),
    )
}

#[expect(
    clippy::disallowed_methods,
    reason = "mock upstream server runs for the duration of the unit test"
)]
async fn tagged_upstream(tag: &'static str) -> (String, Arc<AtomicUsize>) {
    let hits = Arc::new(AtomicUsize::new(0));
    let seen = Arc::clone(&hits);
    let handler = move || {
        let seen = Arc::clone(&seen);
        async move {
            seen.fetch_add(1, Ordering::SeqCst);
            (
                StatusCode::OK,
                [(CONTENT_TYPE, "application/json")],
                format!(r#"{{"pool_worker":"{tag}"}}"#),
            )
        }
    };
    let post_handler = post(handler.clone());

    let app = AxumRouter::new()
        .route("/v1/chat/completions", post_handler.clone())
        .route("/generate", post_handler.clone())
        .route("/v1/audio/transcriptions", post_handler.clone())
        .route("/v1/responses/{id}/cancel", post_handler)
        .route("/get_server_info", get(handler));

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });
    (format!("http://{addr}"), hits)
}

async fn body_text(resp: Response) -> String {
    let bytes = to_bytes(resp.into_body(), usize::MAX).await.unwrap();
    String::from_utf8(bytes.to_vec()).unwrap()
}

#[test]
fn selection_scoped_get_and_cancel_use_the_original_fleet_position() {
    use smg_worker::{inference_pool::inference_pool_key_of, test_support::tracked_http_gate};

    let router = streaming_router(
        PolicyConfig::RoundRobin,
        1024,
        vec![
            pool_worker("http://a:8000", Some("ml/pool-a")),
            pool_worker("http://b:8000", Some("ml/pool-b")),
        ],
    );
    let fleet = router.worker_registry.global_generation();
    let regular = fleet.pool(RoutingPool::HttpRegular);
    let second = &regular[1];
    let scope = InferencePoolScope::new(inference_pool_key_of(second.as_ref()).unwrap(), None);
    let get = router.select_first_worker(Some(&scope)).unwrap();
    let targets = cancellation_targets(&fleet, Some(&scope)).unwrap();
    let [CancelTarget::Regular(cancel)] = targets.as_slice() else {
        panic!("only the scoped regular worker should receive cancellation");
    };
    for selected in [&get, cancel] {
        let gate = selection::gate(selected);
        assert!(Arc::ptr_eq(selected.target(), second));
        assert!(Arc::ptr_eq(
            gate,
            tracked_http_gate(fleet.routing(), second)
        ));
        assert!(!Arc::ptr_eq(
            gate,
            tracked_http_gate(fleet.routing(), &regular[0])
        ));
    }
}

#[tokio::test]
async fn two_pools_same_model_strict_isolation_across_typed_streamed_multipart_simple_and_get() {
    let (url_a, hits_a) = tagged_upstream("a").await;
    let (url_b, hits_b) = tagged_upstream("b").await;
    let (url_c, hits_c) = tagged_upstream("c").await;
    let (url_d, hits_d) = tagged_upstream("d").await;

    let mut router = streaming_router(
        PolicyConfig::RoundRobin,
        1024 * 1024,
        vec![
            pool_worker(&url_a, Some("ml/pool-p")),
            pool_worker(&url_b, Some("ml/pool-p")),
            pool_worker(&url_c, Some("ml/pool-q")),
            pool_worker(&url_d, None),
        ],
    );
    router.retry_config = fast_retry_config(2);

    let scope_p = Arc::new(InferencePoolScope::new(
        InferencePoolKey::new("ml", "pool-p").unwrap(),
        None,
    ));
    let scope_q = Arc::new(InferencePoolScope::new(
        InferencePoolKey::new("ml", "pool-q").unwrap(),
        None,
    ));
    let scope_empty = Arc::new(InferencePoolScope::new(
        InferencePoolKey::new("ml", "pool-empty").unwrap(),
        None,
    ));
    let meta_p = meta_with_scope(Arc::clone(&scope_p));
    let meta_q = meta_with_scope(Arc::clone(&scope_q));
    let meta_empty = meta_with_scope(Arc::clone(&scope_empty));

    for _ in 0..50 {
        let resp = router
            .route_chat(None, &meta_p, chat_request(), MODEL)
            .await;
        assert_eq!(resp.status(), StatusCode::OK);
    }
    assert_eq!(
        hits_a.load(Ordering::SeqCst) + hits_b.load(Ordering::SeqCst),
        50
    );
    assert!(hits_a.load(Ordering::SeqCst) > 0);
    assert!(hits_b.load(Ordering::SeqCst) > 0);
    assert_eq!(hits_c.load(Ordering::SeqCst), 0);
    assert_eq!(hits_d.load(Ordering::SeqCst), 0);

    for _ in 0..10 {
        let resp = router
            .route_chat(None, &meta_q, chat_request(), MODEL)
            .await;
        assert_eq!(resp.status(), StatusCode::OK);
    }
    assert_eq!(hits_c.load(Ordering::SeqCst), 10);
    assert_eq!(hits_d.load(Ordering::SeqCst), 0);

    // 3. Empty pool fails closed with 503 inference_pool_unavailable (never 404).
    let empty_resp = router
        .route_chat(None, &meta_empty, chat_request(), MODEL)
        .await;
    assert_eq!(empty_resp.status(), StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(
        extract_error_code_from_response(&empty_resp),
        "inference_pool_unavailable"
    );

    let before_p = hits_a.load(Ordering::SeqCst) + hits_b.load(Ordering::SeqCst);
    for _ in 0..6 {
        let mut req = streamed_request(&[br#"{"model":"llama-3","text":"hi"}"#]);
        req.extensions_mut().insert(Arc::clone(&scope_p));
        let resp = router
            .route_streaming_request(req, "/generate", false)
            .await
            .expect("streamed response");
        assert_eq!(resp.status(), StatusCode::OK);
    }
    assert_eq!(
        hits_a.load(Ordering::SeqCst) + hits_b.load(Ordering::SeqCst),
        before_p + 6
    );
    assert_eq!(hits_c.load(Ordering::SeqCst), 10);
    assert_eq!(hits_d.load(Ordering::SeqCst), 0);

    // Streamed empty pool -> returns Err(req) (hands back to buffered path without touching C/D)
    // while preserving the InferencePoolScope extension for buffered 503 refusal.
    let mut empty_stream = streamed_request(&[br#"{"model":"llama-3","text":"hi"}"#]);
    empty_stream
        .extensions_mut()
        .insert(Arc::clone(&scope_empty));
    let returned = router
        .route_streaming_request(empty_stream, "/generate", false)
        .await
        .expect_err("empty pool must not select out-of-pool worker on streaming path");
    assert!(returned
        .extensions()
        .get::<Arc<InferencePoolScope>>()
        .is_some());
    assert_eq!(hits_c.load(Ordering::SeqCst), 10);
    assert_eq!(hits_d.load(Ordering::SeqCst), 0);

    let before_p = hits_a.load(Ordering::SeqCst) + hits_b.load(Ordering::SeqCst);
    let tx_req = TranscriptionRequest {
        model: MODEL.to_owned(),
        ..Default::default()
    };
    for _ in 0..6 {
        let audio = AudioFile {
            bytes: Bytes::from_static(b"RIFF-clip"),
            file_name: "clip.wav".to_owned(),
            content_type: Some("audio/wav".to_owned()),
        };
        let resp = router
            .route_audio_transcriptions(None, &meta_p, &tx_req, audio, MODEL)
            .await;
        assert_eq!(resp.status(), StatusCode::OK);
    }
    assert_eq!(
        hits_a.load(Ordering::SeqCst) + hits_b.load(Ordering::SeqCst),
        before_p + 6
    );
    assert_eq!(hits_c.load(Ordering::SeqCst), 10);
    assert_eq!(hits_d.load(Ordering::SeqCst), 0);

    let audio = AudioFile {
        bytes: Bytes::from_static(b"RIFF-clip"),
        file_name: "clip.wav".to_owned(),
        content_type: Some("audio/wav".to_owned()),
    };
    let resp = router
        .route_audio_transcriptions(None, &meta_empty, &tx_req, audio, MODEL)
        .await;
    assert_eq!(resp.status(), StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(
        extract_error_code_from_response(&resp),
        "inference_pool_unavailable"
    );

    // Simple POST fans out to pool-p, returning on first 2xx so 1..=2 pool-p workers observe it;
    // GET hits one pool-p worker (+1).
    let before_p = hits_a.load(Ordering::SeqCst) + hits_b.load(Ordering::SeqCst);
    let resp = router.cancel_response(None, &meta_p, "resp-123").await;
    assert_eq!(resp.status(), StatusCode::OK);
    let mut info_req = Request::builder()
        .method(Method::GET)
        .uri("/get_server_info")
        .body(Body::empty())
        .unwrap();
    info_req.extensions_mut().insert(Arc::clone(&scope_p));
    let resp = router.get_server_info(info_req).await;
    assert_eq!(resp.status(), StatusCode::OK);
    let after_p = hits_a.load(Ordering::SeqCst) + hits_b.load(Ordering::SeqCst);
    assert!(
        (before_p + 2..=before_p + 3).contains(&after_p),
        "expected 2..=3 pool-p hits (1..=2 cancel + 1 get_server_info), got {}",
        after_p - before_p
    );
    assert_eq!(hits_c.load(Ordering::SeqCst), 10);
    assert_eq!(hits_d.load(Ordering::SeqCst), 0);

    let resp = router.cancel_response(None, &meta_empty, "resp-123").await;
    assert_eq!(resp.status(), StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(
        extract_error_code_from_response(&resp),
        "inference_pool_unavailable"
    );

    let rt_req: RealtimeSessionCreateRequest =
        serde_json::from_value(json!({ "type": "realtime", "model": MODEL })).unwrap();
    let resp = router
        .route_realtime_session(None, Some(&meta_p), &rt_req)
        .await;
    assert_eq!(resp.status(), StatusCode::NOT_IMPLEMENTED);
    assert_eq!(
        extract_error_code_from_response(&resp),
        "inference_pool_route_unsupported"
    );

    let mut ws_req = Request::builder()
        .method(Method::GET)
        .uri("/v1/realtime")
        .body(Body::empty())
        .unwrap();
    ws_req.extensions_mut().insert(Arc::clone(&scope_p));
    let resp = router.route_realtime_ws(ws_req, MODEL).await;
    assert_eq!(resp.status(), StatusCode::NOT_IMPLEMENTED);
    assert_eq!(
        extract_error_code_from_response(&resp),
        "inference_pool_route_unsupported"
    );

    let mut rtc_req = Request::builder()
        .method(Method::POST)
        .uri("/v1/realtime/calls")
        .body(Body::empty())
        .unwrap();
    rtc_req.extensions_mut().insert(Arc::clone(&scope_p));
    let resp = router.route_realtime_webrtc(rtc_req, MODEL).await;
    assert_eq!(resp.status(), StatusCode::NOT_IMPLEMENTED);
    assert_eq!(
        extract_error_code_from_response(&resp),
        "inference_pool_route_unsupported"
    );
}

#[tokio::test]
async fn a_cancel_asks_each_http_regular_and_decode_worker_and_no_other() {
    let cancel = ["/v1/responses/{id}/cancel"];
    let (url_a, hits_a) = fixed_status_upstream(&cancel, StatusCode::NOT_FOUND).await;
    let (url_b, hits_b) = fixed_status_upstream(&cancel, StatusCode::NOT_FOUND).await;
    let (url_prefill, hits_prefill) = fixed_status_upstream(&cancel, StatusCode::NOT_FOUND).await;
    let (url_decode, hits_decode) = fixed_status_upstream(&cancel, StatusCode::NOT_FOUND).await;
    let (url_grpc, hits_grpc) = fixed_status_upstream(&cancel, StatusCode::NOT_FOUND).await;
    let (url_zmq, hits_zmq) = fixed_status_upstream(&cancel, StatusCode::NOT_FOUND).await;
    let pool = Some("ml/pool-p");
    let (http, grpc, zmq) = (
        ConnectionMode::Http,
        ConnectionMode::Grpc,
        ConnectionMode::Zmq,
    );
    let router = streaming_router(
        PolicyConfig::RoundRobin,
        1024 * 1024,
        vec![
            pool_worker(&url_a, pool),
            pool_worker(&url_b, pool),
            typed_pool_worker(&url_prefill, pool, WorkerType::Prefill, http),
            typed_pool_worker(&url_decode, pool, WorkerType::Decode, http),
            typed_pool_worker(&url_grpc, pool, WorkerType::Regular, grpc),
            typed_pool_worker(&url_zmq, pool, WorkerType::Regular, zmq),
        ],
    );
    let scope = Arc::new(InferencePoolScope::new(
        InferencePoolKey::new("ml", "pool-p").unwrap(),
        None,
    ));
    let unscoped = TenantRequestMeta::new(TenantKey::new("tenant-a"));

    let scoped = meta_with_scope(scope);
    let hits = [
        &hits_a,
        &hits_b,
        &hits_prefill,
        &hits_decode,
        &hits_grpc,
        &hits_zmq,
    ];
    for (meta, pause_regulars, expected) in [
        (&unscoped, false, [1, 1, 0, 1, 0, 0]),
        (&scoped, false, [2, 2, 0, 2, 0, 0]),
        (&scoped, true, [2, 2, 0, 3, 0, 0]),
    ] {
        if pause_regulars {
            for url in [&url_a, &url_b] {
                let id = router.worker_registry.get_id_by_url(url).unwrap();
                router
                    .worker_registry
                    .transition_status(&id, smg_worker::worker::WorkerStatus::Draining)
                    .unwrap();
            }
        }
        let resp = router.cancel_response(None, meta, "resp-123").await;
        assert_eq!(resp.status(), StatusCode::NOT_FOUND);
        assert_eq!(
            hits.map(|h| h.load(Ordering::SeqCst)),
            expected,
            "regular a, regular b, prefill, decode, gRPC regular, ZMQ regular"
        );
    }
}

#[tokio::test]
async fn a_cancel_rechecks_pool_tls_policy_when_a_queued_target_starts() {
    use std::collections::HashSet;

    use smg_worker::connection::backend_tls::{PoolBackendTlsRegistry, PoolTlsPolicyGuard};

    let key = InferencePoolKey::new("ml", "pool-p").unwrap();
    let policies = Arc::new(PoolBackendTlsRegistry::new());
    let allow_plaintext =
        || policies.replace_snapshot(Default::default(), HashSet::from([key.clone()]));
    allow_plaintext();
    let (front, misses) =
        fixed_status_upstream(&["/{slot}/v1/responses/{id}/cancel"], StatusCode::NOT_FOUND).await;
    let (last, hits) = fixed_status_upstream(&["/v1/responses/{id}/cancel"], StatusCode::OK).await;
    let mut workers: Vec<_> = (0..32)
        .map(|slot| pool_worker(&format!("{front}/{slot}"), Some("ml/pool-p")))
        .collect();
    workers.push(
        BasicWorkerBuilder::new(last)
            .model(ModelCard::new(MODEL))
            .worker_type(WorkerType::Decode)
            .health_config(no_health_check())
            .label(INFERENCE_POOL_LABEL, "ml/pool-p")
            .label(DISCOVERY_PROVIDER_LABEL, INFERENCE_POOL_DISCOVERY_PROVIDER)
            .http_client_policy_guard(PoolTlsPolicyGuard::plaintext(
                Arc::clone(&policies),
                key.clone(),
            ))
            .build(),
    );
    let router = streaming_router(PolicyConfig::RoundRobin, 1024, workers);
    let caller = meta_with_scope(Arc::new(InferencePoolScope::new(key.clone(), None)));

    // The loopback servers cannot answer in this first poll on the current-thread runtime.
    // The decode worker is bound but still outside the 32 active branches.
    let mut cancel = std::pin::pin!(router.cancel_response(None, &caller, "one"));
    assert!(futures_util::poll!(&mut cancel).is_pending());
    policies.replace(Default::default());
    let response = cancel.await;
    assert_eq!(misses.load(Ordering::SeqCst), 32);
    assert!(!response.status().is_success());
    assert_eq!(
        hits.load(Ordering::SeqCst),
        0,
        "plaintext was revoked before refill"
    );

    allow_plaintext();
    let response = router.cancel_response(None, &caller, "two").await;
    assert_eq!(response.status(), StatusCode::OK);
    assert_eq!(hits.load(Ordering::SeqCst), 1);
}

#[tokio::test]
async fn retry_stays_inside_pool_and_ledger_does_not_retry_sole_pool_worker() {
    let paths = ["/v1/chat/completions"];
    let (url_a, hits_a) = fixed_status_upstream(&paths, StatusCode::INTERNAL_SERVER_ERROR).await;
    let (url_b, hits_b) = tagged_upstream("b").await;
    let (url_c, hits_c) = tagged_upstream("c").await;

    let mut router = streaming_router(
        PolicyConfig::RoundRobin,
        1024 * 1024,
        vec![
            pool_worker(&url_a, Some("ml/pool-p")),
            pool_worker(&url_b, Some("ml/pool-p")),
            pool_worker(&url_c, Some("ml/pool-q")),
        ],
    );
    router.retry_config = fast_retry_config(3);

    let scope_p = Arc::new(InferencePoolScope::new(
        InferencePoolKey::new("ml", "pool-p").unwrap(),
        None,
    ));
    let meta_p = meta_with_scope(scope_p);

    for _ in 0..4 {
        let resp = router
            .route_chat(None, &meta_p, chat_request(), MODEL)
            .await;
        assert_eq!(resp.status(), StatusCode::OK);
        assert!(body_text(resp).await.contains(r#""pool_worker":"b""#));
    }
    assert!(hits_a.load(Ordering::SeqCst) > 0);
    assert_eq!(hits_b.load(Ordering::SeqCst), 4);
    assert_eq!(hits_c.load(Ordering::SeqCst), 0);

    // AttemptLedger::settle must see no other worker in pool-sole and not retry its 500 worker.
    let (url_sole, hits_sole) =
        fixed_status_upstream(&paths, StatusCode::INTERNAL_SERVER_ERROR).await;
    let mut sole_router = streaming_router(
        PolicyConfig::RoundRobin,
        1024 * 1024,
        vec![
            pool_worker(&url_sole, Some("ml/pool-sole")),
            pool_worker(&url_c, Some("ml/pool-q")),
        ],
    );
    sole_router.retry_config = fast_retry_config(4);

    let scope_sole = Arc::new(InferencePoolScope::new(
        InferencePoolKey::new("ml", "pool-sole").unwrap(),
        None,
    ));
    let resp = sole_router
        .route_chat(None, &meta_with_scope(scope_sole), chat_request(), MODEL)
        .await;
    assert_eq!(resp.status(), StatusCode::INTERNAL_SERVER_ERROR);
    assert_eq!(
        hits_sole.load(Ordering::SeqCst),
        1,
        "sole pool worker must not be retried just because a worker exists in another pool"
    );
    assert_eq!(hits_c.load(Ordering::SeqCst), 0);
}

#[derive(Debug)]
struct RecordingResolver {
    key: Arc<CertifiedKey>,
    observed_sni: Arc<Mutex<Option<String>>>,
}

impl ResolvesServerCert for RecordingResolver {
    fn resolve(&self, client_hello: ClientHello<'_>) -> Option<Arc<CertifiedKey>> {
        *self.observed_sni.lock() = client_hello.server_name().map(str::to_owned);
        Some(Arc::clone(&self.key))
    }
}

fn generate_self_signed_backend_cert(
    dns_san: &str,
) -> (Vec<u8>, CertificateDer<'static>, PrivateKeyDer<'static>) {
    let rsa = Rsa::generate(2048).unwrap();
    let pkey = PKey::from_rsa(rsa).unwrap();

    let mut name_builder = X509NameBuilder::new().unwrap();
    name_builder.append_entry_by_text("CN", dns_san).unwrap();
    let name = name_builder.build();

    let mut cert_builder = X509::builder().unwrap();
    cert_builder.set_version(2).unwrap();
    let serial = BigNum::from_u32(1).unwrap().to_asn1_integer().unwrap();
    cert_builder.set_serial_number(&serial).unwrap();
    cert_builder.set_subject_name(&name).unwrap();
    cert_builder.set_issuer_name(&name).unwrap();
    cert_builder.set_pubkey(&pkey).unwrap();
    cert_builder
        .set_not_before(&Asn1Time::days_from_now(0).unwrap())
        .unwrap();
    cert_builder
        .set_not_after(&Asn1Time::days_from_now(7).unwrap())
        .unwrap();

    let san = SubjectAlternativeName::new()
        .dns(dns_san)
        .build(&cert_builder.x509v3_context(None, None))
        .unwrap();
    cert_builder.append_extension(san).unwrap();
    cert_builder.sign(&pkey, MessageDigest::sha256()).unwrap();

    let cert = cert_builder.build();
    let cert_pem = cert.to_pem().unwrap();
    let cert_der = CertificateDer::from(cert.to_der().unwrap());
    let key_der = PrivateKeyDer::Pkcs8(PrivatePkcs8KeyDer::from(
        pkey.private_key_to_pkcs8().unwrap(),
    ));
    (cert_pem, cert_der, key_der)
}

struct TlsUpstream {
    addr: SocketAddr,
    ca_pem: Vec<u8>,
    observed_sni: Arc<Mutex<Option<String>>>,
    hits: Arc<AtomicUsize>,
}

#[expect(
    clippy::disallowed_methods,
    reason = "mock HTTPS upstream runs for the duration of the unit test"
)]
fn spawn_tls_upstream(dns_san: &str, tag: &'static str) -> TlsUpstream {
    install_crypto_provider();
    let (ca_pem, cert_der, key_der) = generate_self_signed_backend_cert(dns_san);
    let signing_key = ring::sign::any_supported_type(&key_der).unwrap();
    let certified_key = Arc::new(CertifiedKey::new(vec![cert_der], signing_key));
    let observed_sni = Arc::new(Mutex::new(None));
    let hits = Arc::new(AtomicUsize::new(0));

    let mut server_tls = ServerConfig::builder()
        .with_no_client_auth()
        .with_cert_resolver(Arc::new(RecordingResolver {
            key: certified_key,
            observed_sni: Arc::clone(&observed_sni),
        }));
    server_tls.alpn_protocols = vec![b"h2".to_vec(), b"http/1.1".to_vec()];
    let rustls_config = RustlsConfig::from_config(Arc::new(server_tls));

    let seen = Arc::clone(&hits);
    let app = AxumRouter::new().route(
        "/v1/chat/completions",
        post(move || {
            let seen = Arc::clone(&seen);
            async move {
                seen.fetch_add(1, Ordering::SeqCst);
                (
                    StatusCode::OK,
                    [(CONTENT_TYPE, "application/json")],
                    format!(r#"{{"tls_backend":"{tag}"}}"#),
                )
            }
        }),
    );

    let std_listener = StdTcpListener::bind("127.0.0.1:0").unwrap();
    std_listener.set_nonblocking(true).unwrap();
    let addr = std_listener.local_addr().unwrap();
    tokio::spawn(async move {
        let _ = axum_server::from_tcp_rustls(std_listener, rustls_config)
            .unwrap()
            .serve(app.into_make_service())
            .await;
    });

    TlsUpstream {
        addr,
        ca_pem,
        observed_sni,
        hits,
    }
}

#[tokio::test]
async fn backend_tls_enforces_sni_and_ca_on_ip_worker_and_fails_closed_on_untrusted_cert() {
    let TlsUpstream {
        addr,
        ca_pem,
        observed_sni,
        hits,
    } = spawn_tls_upstream("backend.internal", "tls-worker");
    let worker_url = format!("http://{addr}");

    let mut router = streaming_router(
        PolicyConfig::RoundRobin,
        1024 * 1024,
        vec![pool_worker(&worker_url, Some("ml/tls-pool"))],
    );
    router.retry_config = fast_retry_config(1);

    let good_policy = BackendTlsPolicyConfig {
        ca_certificates: vec![ca_pem],
        use_well_known_roots: false,
        sni_hostname: Some("backend.internal".to_owned()),
        subject_alt_names: vec![],
        client_identity: None,
    };
    let good_scope = Arc::new(InferencePoolScope::new(
        InferencePoolKey::new("ml", "tls-pool").unwrap(),
        Some(Arc::new(PoolTlsContext::new(good_policy).unwrap())),
    ));
    let resp = router
        .route_chat(None, &meta_with_scope(good_scope), chat_request(), MODEL)
        .await;
    assert_eq!(resp.status(), StatusCode::OK);
    assert!(body_text(resp)
        .await
        .contains(r#""tls_backend":"tls-worker""#));
    assert_eq!(observed_sni.lock().as_deref(), Some("backend.internal"));
    assert_eq!(hits.load(Ordering::SeqCst), 1);

    let (other_ca_pem, _, _) = generate_self_signed_backend_cert("backend.internal");
    let bad_policy = BackendTlsPolicyConfig {
        ca_certificates: vec![other_ca_pem],
        use_well_known_roots: false,
        sni_hostname: Some("backend.internal".to_owned()),
        subject_alt_names: vec![],
        client_identity: None,
    };
    let bad_scope = Arc::new(InferencePoolScope::new(
        InferencePoolKey::new("ml", "tls-pool").unwrap(),
        Some(Arc::new(PoolTlsContext::new(bad_policy).unwrap())),
    ));
    let resp = router
        .route_chat(None, &meta_with_scope(bad_scope), chat_request(), MODEL)
        .await;
    assert_eq!(resp.status(), StatusCode::BAD_GATEWAY);
    assert_eq!(hits.load(Ordering::SeqCst), 1);
}

fn header_pool_entry(header_value: &str, pool_name: &str) -> RouteEntry {
    RouteEntry {
        rule: Arc::new(CompiledRule {
            route: ObjectKey::new("ml", format!("route-{pool_name}")),
            route_created: None,
            rule_index: 0,
            rule_name: None,
            filters: vec![],
            backends: WeightedBackends::new(vec![WeightedBackend {
                weight: 1,
                target: Some(BackendTarget::InferencePool {
                    namespace: "ml".to_owned(),
                    name: pool_name.to_owned(),
                    app_protocol: AppProtocol::Http,
                    filters: Arc::from([]),
                }),
            }]),
            timeouts: RouteTimeouts::default(),
            retry: None,
        }),
        match_index: 0,
        matcher: RequestMatcher {
            path: PathMatcher::Exact("/v1/chat/completions".to_owned()),
            headers: vec![(
                HeaderName::from_static("x-pool"),
                ValueMatcher::Exact(header_value.to_owned()),
            )],
            query_params: vec![],
            method: Some(Method::POST),
        },
        hostnames: vec!["api.example.com".to_owned()],
    }
}

#[tokio::test]
async fn end_to_end_dispatcher_to_http_router_isolates_two_pools_and_enforces_backend_tls() {
    let (url_alpha, hits_alpha) = tagged_upstream("alpha").await;
    let TlsUpstream {
        addr: tls_addr,
        ca_pem: tls_ca_pem,
        observed_sni,
        hits: hits_beta,
    } = spawn_tls_upstream("beta.internal", "beta-tls");
    let url_beta = format!("http://{tls_addr}");

    let mut http_router = streaming_router(
        PolicyConfig::RoundRobin,
        1024 * 1024,
        vec![
            pool_worker(&url_alpha, Some("ml/pool-alpha")),
            pool_worker(&url_beta, Some("ml/pool-beta")),
        ],
    );
    http_router.retry_config = fast_retry_config(1);
    let http_router = Arc::new(http_router);

    let tenant_state = TenantResolutionState::new(&RouterConfig::default()).unwrap();
    let router_for_handler = Arc::clone(&http_router);
    let raw_data = AxumRouter::new()
        .route(
            "/v1/chat/completions",
            post(
                move |Extension(meta): Extension<TenantRequestMeta>,
                      Json(body): Json<ChatCompletionRequest>| {
                    let r = Arc::clone(&router_for_handler);
                    async move {
                        let model = body.model.clone();
                        r.route_chat(None, &meta, Arc::new(body), &model).await
                    }
                },
            ),
        )
        .route(
            "/get_server_info",
            get(|| async { StatusCode::OK.into_response() }),
        )
        .layer(tenant_state.layer());
    let data_router = inference_pool_router(raw_data);

    let gw_key = ObjectKey::new("ml", "gw");
    let listener = CompiledListener::new(
        gw_key.clone(),
        "http".to_owned(),
        8080,
        ListenerProtocol::Http,
        None,
        None,
        vec![
            header_pool_entry("alpha", "pool-alpha"),
            header_pool_entry("beta", "pool-beta"),
            header_pool_entry("empty", "pool-empty"),
        ],
    );
    let mut state = CompiledGatewayState {
        routes: RouteTable::new(vec![listener]),
        gateways: vec![CompiledGateway {
            key: gw_key,
            backend_client_certificate: None,
            backend_client_certificate_error: None,
        }],
        ..Default::default()
    };
    state.backend_tls.insert(
        BackendTlsTargetKey::inference_pool("ml", "pool-beta", None),
        Ok(Arc::new(CompiledBackendTls::new(
            vec![tls_ca_pem],
            false,
            "beta.internal".to_owned(),
            vec![],
            None,
        ))),
    );

    let (tx, rx) = snapshot_channel();
    tx.publish(state);
    let proxy = ServiceProxy::new(ServiceProxyConfig::default()).unwrap();
    let dispatcher = Arc::new(GatewayApiDispatcher::new(
        rx,
        Arc::new(EndpointSliceStore::new()),
        proxy,
        Some(data_router),
        GatewayApiDispatcherConfig::default(),
    ));

    let send_chat = |pool_header: &str| {
        let dispatcher = Arc::clone(&dispatcher);
        let pool_header = pool_header.to_owned();
        async move {
            let body = serde_json::to_vec(&json!({
                "model": MODEL,
                "messages": [{"role": "user", "content": "hi"}]
            }))
            .unwrap();
            let req = Request::builder()
                .method(Method::POST)
                .uri("/v1/chat/completions")
                .header(HOST, HeaderValue::from_static("api.example.com"))
                .header(CONTENT_TYPE, HeaderValue::from_static("application/json"))
                .header("x-pool", pool_header)
                .body(Body::from(body))
                .unwrap();
            dispatcher.dispatch(8080, req).await
        }
    };

    let resp_alpha = send_chat("alpha").await;
    assert_eq!(resp_alpha.status(), StatusCode::OK);
    assert!(body_text(resp_alpha)
        .await
        .contains(r#""pool_worker":"alpha""#));
    assert_eq!(hits_alpha.load(Ordering::SeqCst), 1);
    assert_eq!(hits_beta.load(Ordering::SeqCst), 0);

    let resp_beta = send_chat("beta").await;
    assert_eq!(resp_beta.status(), StatusCode::OK);
    assert!(body_text(resp_beta)
        .await
        .contains(r#""tls_backend":"beta-tls""#));
    assert_eq!(observed_sni.lock().as_deref(), Some("beta.internal"));
    assert_eq!(hits_beta.load(Ordering::SeqCst), 1);
    assert_eq!(hits_alpha.load(Ordering::SeqCst), 1);

    let resp_empty = send_chat("empty").await;
    assert_eq!(resp_empty.status(), StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(
        extract_error_code_from_response(&resp_empty),
        "inference_pool_unavailable"
    );

    let probe = AxumRouter::new().route(
        "/get_server_info",
        get(|| async { StatusCode::OK.into_response() }),
    );
    let gated = inference_pool_router(probe);
    let resp_not_allowed = gated
        .oneshot(
            Request::builder()
                .method(Method::GET)
                .uri("/get_server_info")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp_not_allowed.status(), StatusCode::NOT_FOUND);
    assert_eq!(
        extract_error_code_from_response(&resp_not_allowed),
        "route_not_available_for_inference_pool"
    );
}

#[tokio::test]
async fn scoped_overload_shed_fires_for_typed_and_transcription_despite_free_worker_in_other_pool()
{
    use crate::routers::common::overload::WORKER_OVERLOAD_PROTECTION_SHED_ERROR_CODE;

    let (url_p, _hits_p) = tagged_upstream("p").await;
    let (url_q, _hits_q) = tagged_upstream("q").await;

    let shedding = RouterConfig {
        policy: PolicyConfig::RoundRobin,
        worker_overload_shed: true,
        ..RouterConfig::default()
    };
    let router = streaming_router_placed_by(
        &shedding,
        1024 * 1024,
        vec![
            pool_worker(&url_p, Some("ml/pool-p")),
            pool_worker(&url_q, Some("ml/pool-q")),
        ],
    );
    let mut marked = false;
    for worker in router.worker_registry.get_all() {
        if worker.url() == url_p {
            assert!(router.worker_registry.set_worker_overloaded(&worker, true));
            marked = true;
        }
    }
    assert!(marked, "expected pool-p worker in registry");
    router.worker_registry.set_overload_shed(true);

    let scope_p = Arc::new(InferencePoolScope::new(
        InferencePoolKey::new("ml", "pool-p").unwrap(),
        None,
    ));
    let meta_p = meta_with_scope(scope_p);
    let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
    let _metrics = metrics::set_default_local_recorder(&recorder);

    let chat_resp = router
        .route_chat(None, &meta_p, chat_request(), MODEL)
        .await;
    assert_eq!(chat_resp.status(), StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(
        extract_error_code_from_response(&chat_resp),
        WORKER_OVERLOAD_PROTECTION_SHED_ERROR_CODE
    );

    let tx_req = TranscriptionRequest {
        model: MODEL.to_owned(),
        ..Default::default()
    };
    let audio = AudioFile {
        bytes: Bytes::from_static(b"RIFF-clip"),
        file_name: "clip.wav".to_owned(),
        content_type: Some("audio/wav".to_owned()),
    };
    let tx_resp = router
        .route_audio_transcriptions(None, &meta_p, &tx_req, audio, MODEL)
        .await;
    assert_eq!(tx_resp.status(), StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(
        extract_error_code_from_response(&tx_resp),
        WORKER_OVERLOAD_PROTECTION_SHED_ERROR_CODE
    );
    let page = recorder.handle().render();
    let sheds = page
        .lines()
        .filter(|line| line.starts_with("smg_worker_overload_shed_total{"));
    assert_eq!(
        sheds.collect::<Vec<_>>(),
        [r#"smg_worker_overload_shed_total{stage="selection"} 2"#]
    );
}

#[tokio::test]
async fn a_scoped_handback_to_another_model_uses_indexed_pool_counts_without_scanning() {
    use smg_grand_central::document::PolicySpec;
    use smg_worker::{
        connection::engine::EngineConnection,
        health::{circuit_breaker::CircuitState, resilience::ResolvedResilience},
        identity::{basic::WorkerMetadata, error::WorkerResult},
    };

    use crate::{
        observability::cache_trace,
        routers::common::placement::hold::{engine_under, limited_spec},
    };

    #[derive(Debug)]
    struct CountingMetadataWorker {
        inner: BasicWorker,
        metadata_reads: Arc<AtomicUsize>,
    }

    #[async_trait]
    impl Worker for CountingMetadataWorker {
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
        fn status(&self) -> openai_protocol::worker::WorkerStatus {
            self.inner.status()
        }
        fn set_status(&self, status: openai_protocol::worker::WorkerStatus) {
            self.inner.set_status(status);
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
            self.metadata_reads.fetch_add(1, Ordering::SeqCst);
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
            self.inner.check_health_async().await
        }
        async fn engine_connection(&self) -> WorkerResult<Option<Arc<dyn EngineConnection>>> {
            self.inner.engine_connection().await
        }
    }

    let (url_a, hits_a) = tagged_upstream("a").await;
    let (url_b, hits_b) = tagged_upstream("b").await;
    let w_m = BasicWorkerBuilder::new(&url_a)
        .model(ModelCard::new("m"))
        .worker_type(WorkerType::Regular)
        .connection_mode(ConnectionMode::Http)
        .health_config(no_health_check())
        .label(INFERENCE_POOL_LABEL, "ml/pool-a")
        .label(DISCOVERY_PROVIDER_LABEL, INFERENCE_POOL_DISCOVERY_PROVIDER)
        .build();
    let reads_b = Arc::new(AtomicUsize::new(0));
    let w_other_b = Arc::new(CountingMetadataWorker {
        inner: BasicWorkerBuilder::new(&url_b)
            .model(ModelCard::new("other"))
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Http)
            .health_config(no_health_check())
            .label(INFERENCE_POOL_LABEL, "ml/pool-b")
            .label(DISCOVERY_PROVIDER_LABEL, INFERENCE_POOL_DISCOVERY_PROVIDER)
            .build(),
        metadata_reads: Arc::clone(&reads_b),
    });

    let mut router =
        streaming_router_with_registry(Arc::new(engine_registry()), 1024 * 1024, vec![w_m]);
    router.retry_config.max_retries = 1;
    router
        .worker_registry
        .register_or_replace(w_other_b as Arc<dyn Worker>);
    let document = PolicySpec::preset("round_robin").expect("preset");
    let limits = json!([{ "by": "admission", "requests_per_minute": 1, "mode": "enforce" }]);
    let document = limited_spec(document, limits);
    let engine = engine_under(&router.worker_registry, &document);
    router.policy_registry.set_engine(engine);
    tokio::task::yield_now().await;

    let scope_a = Arc::new(InferencePoolScope::new(
        InferencePoolKey::new("ml", "pool-a").unwrap(),
        None,
    ));
    let placed = router
        .select_worker_for_model(
            placement::OwnPlacer(router.policy_registry.engine()),
            None,
            "m",
            PlacementInputs::default(),
            None,
            placement::Stated::nothing,
        )
        .expect("placed on m");
    let mut req = streamed_request(&[b"{}"]);
    req.extensions_mut()
        .insert(meta_with_scope(Arc::clone(&scope_a)));
    HandedBack::carry_placed(&mut req, "m", placed);
    let caller = req
        .extensions()
        .get::<TenantRequestMeta>()
        .cloned()
        .expect("caller");

    reads_b.store(0, Ordering::SeqCst);
    let body: ChatCompletionRequest = serde_json::from_value(json!({
        "model": "other",
        "messages": [{"role": "user", "content": "hello"}]
    }))
    .unwrap();
    let (answer, decisions) = cache_trace::scope(true, async {
        let ans = router
            .route_chat(None, &caller, Arc::new(body), "other")
            .await;
        (ans, cache_trace::captured_selections())
    })
    .await;
    assert_eq!(answer.status(), StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(
        extract_error_code_from_response(&answer),
        "inference_pool_unavailable"
    );
    assert!(decisions.is_empty());
    assert_eq!(
        reads_b.load(Ordering::SeqCst),
        0,
        "scoped empty check must use indexed pool counts without scanning workers"
    );
    assert_eq!(hits_a.load(Ordering::SeqCst), 0);
    assert_eq!(hits_b.load(Ordering::SeqCst), 0);
}
