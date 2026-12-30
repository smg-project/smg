use std::{
    collections::BTreeMap,
    net::{SocketAddr, TcpListener as StdTcpListener},
    sync::{
        atomic::{AtomicUsize, Ordering},
        Arc,
    },
    time::Duration,
};

use axum::{
    body::Body,
    extract::Extension,
    http::{
        header::{HeaderName, HeaderValue, CONTENT_LENGTH, HOST, LOCATION},
        HeaderMap, Method, Request, Response, StatusCode, Uri,
    },
    routing::{any, get, post},
    Router,
};
use axum_server::tls_rustls::RustlsConfig;
use bytes::Bytes;
use http_body_util::BodyExt;
use k8s_openapi::{
    api::discovery::v1::{Endpoint, EndpointConditions, EndpointPort, EndpointSlice},
    apimachinery::pkg::apis::meta::v1::ObjectMeta,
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
use smg_gateway_api::{
    compiler::{BackendTlsTargetKey, CompiledBackendTls, CompiledGateway, CompiledGatewayState},
    matcher::{
        AppProtocol, BackendTarget, CompiledListener, CompiledRule, HeaderModifier,
        ListenerProtocol, MirrorFraction, PathMatcher, PathModifier, RequestMatcher, RequestMirror,
        RequestRedirect, RouteEntry, RouteFilter, RouteRetry, RouteTable, RouteTimeouts,
        UrlRewrite, WeightedBackend, WeightedBackends,
    },
    snapshot_channel, ObjectKey,
};
use smg_service_discovery::{EndpointSliceStore, SERVICE_NAME_LABEL};
use tokio::{net::TcpListener, sync::mpsc};
use tokio_stream::wrappers::ReceiverStream;

use super::*;
use crate::{gateway_api::service_proxy::ServiceProxyConfig, server::install_crypto_provider};

async fn spawn_mock_service(app: Router) -> SocketAddr {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    #[expect(
        clippy::disallowed_methods,
        reason = "mock upstream server runs for the duration of the unit test"
    )]
    tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });
    addr
}

fn make_endpoint_slice(namespace: &str, service: &str, addr: SocketAddr) -> EndpointSlice {
    make_named_endpoint_slice(namespace, service, &format!("{service}-slice"), addr, None)
}

fn make_named_endpoint_slice(
    namespace: &str,
    service: &str,
    slice_name: &str,
    addr: SocketAddr,
    port_name: Option<&str>,
) -> EndpointSlice {
    EndpointSlice {
        address_type: "IPv4".to_owned(),
        endpoints: vec![Endpoint {
            addresses: vec![addr.ip().to_string()],
            conditions: Some(EndpointConditions {
                ready: Some(true),
                serving: Some(true),
                terminating: Some(false),
            }),
            ..Default::default()
        }],
        ports: Some(vec![EndpointPort {
            name: port_name.map(str::to_owned),
            port: Some(i32::from(addr.port())),
            protocol: Some("TCP".to_owned()),
            ..Default::default()
        }]),
        metadata: ObjectMeta {
            namespace: Some(namespace.to_owned()),
            name: Some(slice_name.to_owned()),
            labels: Some(BTreeMap::from([(
                SERVICE_NAME_LABEL.to_owned(),
                service.to_owned(),
            )])),
            ..Default::default()
        },
    }
}

fn synced_store(slices: &[EndpointSlice]) -> Arc<EndpointSliceStore> {
    let store = Arc::new(EndpointSliceStore::new());
    store.replace_all(slices);
    store
}

fn build_dispatcher(
    state: CompiledGatewayState,
    slices: &[EndpointSlice],
    inference_router: Option<Router>,
) -> Arc<GatewayApiDispatcher> {
    Arc::new(build_dispatcher_with(
        state,
        synced_store(slices),
        inference_router,
        GatewayApiDispatcherConfig::default(),
    ))
}

fn build_dispatcher_with(
    state: CompiledGatewayState,
    store: Arc<EndpointSliceStore>,
    inference_router: Option<Router>,
    config: GatewayApiDispatcherConfig,
) -> GatewayApiDispatcher {
    let (publisher, snapshot) = snapshot_channel();
    publisher.publish(state);
    let proxy = ServiceProxy::new(ServiceProxyConfig::default()).unwrap();
    GatewayApiDispatcher::new(snapshot, store, proxy, inference_router, config)
}

fn service_backend(name: &str, port: u16) -> WeightedBackend {
    WeightedBackend {
        weight: 1,
        target: Some(BackendTarget::Service {
            namespace: "default".to_owned(),
            name: name.to_owned(),
            port,
            filters: Arc::from([]),
        }),
    }
}

async fn spawn_tagged_service(tag: &'static str) -> SocketAddr {
    spawn_mock_service(Router::new().fallback(any(move || async move { tag }))).await
}

async fn get_body(dispatcher: &Arc<GatewayApiDispatcher>, uri: &str) -> (StatusCode, Bytes) {
    let req = Request::builder()
        .uri(uri)
        .header(HOST, "api.example.com")
        .body(Body::empty())
        .unwrap();
    let resp = dispatcher.dispatch(8080, req).await;
    let status = resp.status();
    (status, resp.into_body().collect().await.unwrap().to_bytes())
}

fn make_rule(
    path_prefix: &str,
    filters: Vec<RouteFilter>,
    backends: Vec<WeightedBackend>,
    timeouts: RouteTimeouts,
    retry: Option<RouteRetry>,
) -> RouteEntry {
    RouteEntry {
        rule: Arc::new(CompiledRule {
            route: ObjectKey::new("default", "route"),
            route_created: None,
            rule_index: 0,
            rule_name: None,
            filters,
            backends: WeightedBackends::new(backends),
            timeouts,
            retry,
        }),
        match_index: 0,
        matcher: RequestMatcher {
            path: PathMatcher::Prefix(path_prefix.to_owned()),
            headers: Vec::new(),
            query_params: Vec::new(),
            method: None,
        },
        hostnames: Vec::new(),
    }
}

fn state_with_entries(entries: Vec<RouteEntry>) -> CompiledGatewayState {
    let gw = ObjectKey::new("default", "gw");
    let listener = CompiledListener::new(
        gw.clone(),
        "http".to_owned(),
        8080,
        ListenerProtocol::Http,
        None,
        None,
        entries,
    );
    CompiledGatewayState {
        routes: RouteTable::new(vec![listener]),
        gateways: vec![CompiledGateway {
            key: gw,
            backend_client_certificate: None,
            backend_client_certificate_error: None,
        }],
        ..Default::default()
    }
}

#[tokio::test]
async fn proxies_service_verbatim_and_returns_503_when_endpoints_empty() {
    let upstream = spawn_mock_service(Router::new().route(
        "/echo",
        post(|body: Bytes| async move { (StatusCode::CREATED, body) }),
    ))
    .await;

    let entry = make_rule(
        "/echo",
        vec![],
        vec![WeightedBackend {
            weight: 1,
            target: Some(BackendTarget::Service {
                namespace: "default".to_owned(),
                name: "backend-svc".to_owned(),
                port: upstream.port(),
                filters: Arc::from([]),
            }),
        }],
        RouteTimeouts::default(),
        None,
    );

    let slice = make_endpoint_slice("default", "backend-svc", upstream);
    let dispatcher = build_dispatcher(state_with_entries(vec![entry.clone()]), &[slice], None);
    let payload = Bytes::from_static(&[0x00, 0xFF, 0x13, 0x37]);
    let req = Request::builder()
        .method(Method::POST)
        .uri("/echo")
        .header(HOST, "api.example.com")
        .body(Body::from(payload.clone()))
        .unwrap();
    let resp = dispatcher.dispatch(8080, req).await;
    assert_eq!(resp.status(), StatusCode::CREATED);
    assert_eq!(
        resp.into_body().collect().await.unwrap().to_bytes(),
        payload
    );

    let empty_dispatcher = build_dispatcher(state_with_entries(vec![entry]), &[], None);
    let req = Request::builder()
        .method(Method::POST)
        .uri("/echo")
        .header(HOST, "api.example.com")
        .body(Body::empty())
        .unwrap();
    assert_eq!(
        empty_dispatcher.dispatch(8080, req).await.status(),
        StatusCode::SERVICE_UNAVAILABLE
    );
}

#[tokio::test]
async fn dispatches_inference_pool_with_pool_key_extension_and_response_filters() {
    let inference_router = Router::new().route(
        "/v1/chat/completions",
        post(
            |Extension(scope): Extension<Arc<InferencePoolScope>>, headers: HeaderMap| async move {
                let tag = headers
                    .get("x-backend-tag")
                    .and_then(|v| v.to_str().ok())
                    .unwrap_or("")
                    .to_owned();
                format!("{}|{tag}|tls={}", scope.key(), scope.tls().is_some())
            },
        ),
    );

    let entry = make_rule(
        "/v1/chat",
        vec![RouteFilter::ResponseHeaderModifier(HeaderModifier {
            set: vec![(
                HeaderName::from_static("x-gw-resp"),
                HeaderValue::from_static("applied"),
            )],
            add: vec![],
            remove: vec![],
        })],
        vec![WeightedBackend {
            weight: 1,
            target: Some(BackendTarget::InferencePool {
                namespace: "ml".to_owned(),
                name: "llama-pool".to_owned(),
                app_protocol: AppProtocol::Http,
                filters: Arc::from([RouteFilter::RequestHeaderModifier(HeaderModifier {
                    set: vec![(
                        HeaderName::from_static("x-backend-tag"),
                        HeaderValue::from_static("canary"),
                    )],
                    add: vec![],
                    remove: vec![],
                })]),
            }),
        }],
        RouteTimeouts::default(),
        None,
    );

    let dispatcher = build_dispatcher(state_with_entries(vec![entry]), &[], Some(inference_router));
    let req = Request::builder()
        .method(Method::POST)
        .uri("/v1/chat/completions")
        .header(HOST, "llm.example.com")
        .body(Body::empty())
        .unwrap();
    let resp = dispatcher.dispatch(8080, req).await;
    assert_eq!(resp.status(), StatusCode::OK);
    assert_eq!(resp.headers().get("x-gw-resp").unwrap(), "applied");
    let body = resp.into_body().collect().await.unwrap().to_bytes();
    assert_eq!(body.as_ref(), b"ml/llama-pool|canary|tls=false");
}

#[tokio::test]
async fn applies_redirect_url_rewrite_and_header_filters() {
    let upstream = spawn_mock_service(Router::new().route(
        "/v2/items",
        get(|headers: HeaderMap| async move {
            let host = headers
                .get(HOST)
                .and_then(|v| v.to_str().ok())
                .unwrap_or("")
                .to_owned();
            let added = headers
                .get("x-added")
                .and_then(|v| v.to_str().ok())
                .unwrap_or("")
                .to_owned();
            let removed_present = headers.contains_key("x-drop");
            format!("{host}|{added}|{removed_present}")
        }),
    ))
    .await;

    let redirect_entry = make_rule(
        "/old",
        vec![RouteFilter::RequestRedirect(RequestRedirect {
            scheme: Some("https".to_owned()),
            hostname: Some("new.example.com".to_owned()),
            path: Some(PathModifier::ReplaceFullPath("/landing".to_owned())),
            port: None,
            status_code: 301,
        })],
        vec![],
        RouteTimeouts::default(),
        None,
    );

    let rewrite_entry = make_rule(
        "/v1",
        vec![
            RouteFilter::UrlRewrite(UrlRewrite {
                hostname: Some("internal.svc".to_owned()),
                path: Some(PathModifier::ReplacePrefixMatch("/v2".to_owned())),
            }),
            RouteFilter::RequestHeaderModifier(HeaderModifier {
                set: vec![(
                    HeaderName::from_static("x-added"),
                    HeaderValue::from_static("yes"),
                )],
                add: vec![],
                remove: vec![HeaderName::from_static("x-drop")],
            }),
            RouteFilter::ResponseHeaderModifier(HeaderModifier {
                set: vec![(
                    HeaderName::from_static("x-proxy"),
                    HeaderValue::from_static("smg"),
                )],
                add: vec![],
                remove: vec![],
            }),
        ],
        vec![WeightedBackend {
            weight: 1,
            target: Some(BackendTarget::Service {
                namespace: "default".to_owned(),
                name: "rewrite-svc".to_owned(),
                port: upstream.port(),
                filters: Arc::from([]),
            }),
        }],
        RouteTimeouts::default(),
        None,
    );

    let slice = make_endpoint_slice("default", "rewrite-svc", upstream);
    let dispatcher = build_dispatcher(
        state_with_entries(vec![redirect_entry, rewrite_entry]),
        &[slice],
        None,
    );

    let req = Request::builder()
        .uri("/old/page?a=1")
        .header(HOST, "api.example.com:8080")
        .body(Body::empty())
        .unwrap();
    let resp = dispatcher.dispatch(8080, req).await;
    assert_eq!(resp.status(), StatusCode::MOVED_PERMANENTLY);
    assert_eq!(
        resp.headers().get(LOCATION).unwrap(),
        "https://new.example.com/landing?a=1"
    );

    let req = Request::builder()
        .uri("/v1/items")
        .header(HOST, "api.example.com")
        .header("x-drop", "secret")
        .body(Body::empty())
        .unwrap();
    let resp = dispatcher.dispatch(8080, req).await;
    assert_eq!(resp.status(), StatusCode::OK);
    assert_eq!(resp.headers().get("x-proxy").unwrap(), "smg");
    assert_eq!(
        resp.into_body()
            .collect()
            .await
            .unwrap()
            .to_bytes()
            .as_ref(),
        b"internal.svc|yes|false"
    );
}

#[tokio::test]
async fn fails_closed_on_invalid_backend_tls_unresolved_backend_and_unmatched_route() {
    let invalid_backend_entry = make_rule(
        "/broken",
        vec![],
        vec![WeightedBackend {
            weight: 1,
            target: None,
        }],
        RouteTimeouts::default(),
        None,
    );
    let tls_invalid_entry = make_rule(
        "/tls-invalid",
        vec![],
        vec![WeightedBackend {
            weight: 1,
            target: Some(BackendTarget::Service {
                namespace: "default".to_owned(),
                name: "tls-svc".to_owned(),
                port: 443,
                filters: Arc::from([]),
            }),
        }],
        RouteTimeouts::default(),
        None,
    );
    let tls_bad_ca_entry = make_rule(
        "/tls-bad-ca",
        vec![],
        vec![WeightedBackend {
            weight: 1,
            target: Some(BackendTarget::Service {
                namespace: "default".to_owned(),
                name: "bad-ca-svc".to_owned(),
                port: 8443,
                filters: Arc::from([]),
            }),
        }],
        RouteTimeouts::default(),
        None,
    );

    let pool_tls_invalid_entry = make_rule(
        "/pool-tls-invalid",
        vec![],
        vec![WeightedBackend {
            weight: 1,
            target: Some(BackendTarget::InferencePool {
                namespace: "ml".to_owned(),
                name: "broken-tls-pool".to_owned(),
                app_protocol: AppProtocol::Http,
                filters: Arc::from([]),
            }),
        }],
        RouteTimeouts::default(),
        None,
    );

    let dummy_addr: SocketAddr = "127.0.0.1:8443".parse().unwrap();
    let bad_ca_slice = make_endpoint_slice("default", "bad-ca-svc", dummy_addr);

    let mut state = state_with_entries(vec![
        invalid_backend_entry,
        tls_invalid_entry,
        tls_bad_ca_entry,
        pool_tls_invalid_entry,
    ]);
    state.backend_tls.insert(
        BackendTlsTargetKey::service("default", "tls-svc", None),
        Err("CA ConfigMap missing".to_owned()),
    );
    state.backend_tls.insert(
        BackendTlsTargetKey::inference_pool("ml", "broken-tls-pool", None),
        Err("Gateway clientCertificateRef invalid".to_owned()),
    );
    state.backend_tls.insert(
        BackendTlsTargetKey::service("default", "bad-ca-svc", None),
        Ok(Arc::new(CompiledBackendTls::new(
            vec![b"not valid pem".to_vec()],
            false,
            "backend.internal".to_owned(),
            vec![],
            None,
        ))),
    );

    let dispatcher = build_dispatcher(state, &[bad_ca_slice], Some(Router::new()));

    let req = Request::builder().uri("/nope").body(Body::empty()).unwrap();
    assert_eq!(
        dispatcher.dispatch(8080, req).await.status(),
        StatusCode::NOT_FOUND
    );

    let req = Request::builder()
        .uri("/broken")
        .body(Body::empty())
        .unwrap();
    assert_eq!(
        dispatcher.dispatch(8080, req).await.status(),
        StatusCode::INTERNAL_SERVER_ERROR
    );

    // BackendTlsResolution::Invalid -> 502 (never downgrades to plaintext).
    let req = Request::builder()
        .uri("/tls-invalid")
        .body(Body::empty())
        .unwrap();
    assert_eq!(
        dispatcher.dispatch(8080, req).await.status(),
        StatusCode::BAD_GATEWAY
    );

    let req = Request::builder()
        .uri("/pool-tls-invalid")
        .body(Body::empty())
        .unwrap();
    assert_eq!(
        dispatcher.dispatch(8080, req).await.status(),
        StatusCode::BAD_GATEWAY
    );

    let req = Request::builder()
        .uri("/tls-bad-ca")
        .body(Body::empty())
        .unwrap();
    assert_eq!(
        dispatcher.dispatch(8080, req).await.status(),
        StatusCode::BAD_GATEWAY
    );
}

#[tokio::test]
async fn retries_configured_status_codes_and_fires_async_request_mirror() {
    let calls = Arc::new(AtomicUsize::new(0));
    let calls_ref = Arc::clone(&calls);
    let (primary_hdr_tx, mut primary_hdr_rx) = mpsc::channel::<HeaderMap>(4);
    let primary_addr = spawn_mock_service(Router::new().route(
        "/work",
        post(move |headers: HeaderMap, body: Bytes| {
            let calls = Arc::clone(&calls_ref);
            let primary_hdr_tx = primary_hdr_tx.clone();
            async move {
                let _ = primary_hdr_tx.send(headers).await;
                let n = calls.fetch_add(1, Ordering::SeqCst);
                if n == 0 {
                    (StatusCode::SERVICE_UNAVAILABLE, Bytes::from_static(b"busy"))
                } else {
                    (StatusCode::OK, body)
                }
            }
        }),
    ))
    .await;

    let (mirror_tx, mut mirror_rx) = mpsc::channel::<(HeaderMap, Bytes)>(1);
    let mirror_addr = spawn_mock_service(Router::new().route(
        "/work",
        any(move |headers: HeaderMap, body: Bytes| {
            let mirror_tx = mirror_tx.clone();
            async move {
                let _ = mirror_tx.send((headers, body)).await;
                StatusCode::ACCEPTED
            }
        }),
    ))
    .await;

    let entry = make_rule(
        "/work",
        vec![
            RouteFilter::RequestHeaderModifier(HeaderModifier {
                set: vec![(
                    HeaderName::from_static("x-rule-shared"),
                    HeaderValue::from_static("yes"),
                )],
                add: vec![],
                remove: vec![],
            }),
            RouteFilter::RequestMirror(RequestMirror {
                target: BackendTarget::Service {
                    namespace: "default".to_owned(),
                    name: "mirror-svc".to_owned(),
                    port: mirror_addr.port(),
                    filters: Arc::from([]),
                },
                fraction: MirrorFraction::ALL,
            }),
        ],
        vec![WeightedBackend {
            weight: 1,
            target: Some(BackendTarget::Service {
                namespace: "default".to_owned(),
                name: "primary-svc".to_owned(),
                port: primary_addr.port(),
                filters: Arc::from([RouteFilter::RequestHeaderModifier(HeaderModifier {
                    set: vec![(
                        HeaderName::from_static("x-primary-only"),
                        HeaderValue::from_static("backend-secret"),
                    )],
                    add: vec![],
                    remove: vec![],
                })]),
            }),
        }],
        RouteTimeouts {
            request: Some(Duration::from_secs(5)),
            backend_request: Some(Duration::from_secs(2)),
        },
        Some(RouteRetry {
            codes: vec![503],
            backoff: Some(Duration::from_millis(5)),
            attempts: Some(2),
        }),
    );

    let primary_slice = make_endpoint_slice("default", "primary-svc", primary_addr);
    let mirror_slice = make_endpoint_slice("default", "mirror-svc", mirror_addr);
    let dispatcher = build_dispatcher(
        state_with_entries(vec![entry]),
        &[primary_slice, mirror_slice],
        None,
    );

    let payload = Bytes::from_static(b"hello-retry-mirror");
    let req = Request::builder()
        .method(Method::POST)
        .uri("/work")
        .body(Body::from(payload.clone()))
        .unwrap();
    let resp = dispatcher.dispatch(8080, req).await;
    assert_eq!(resp.status(), StatusCode::OK);
    assert_eq!(
        resp.into_body().collect().await.unwrap().to_bytes(),
        payload
    );
    assert_eq!(calls.load(Ordering::SeqCst), 2);

    let primary_headers = primary_hdr_rx.recv().await.unwrap();
    assert_eq!(primary_headers.get("x-rule-shared").unwrap(), "yes");
    assert_eq!(
        primary_headers.get("x-primary-only").unwrap(),
        "backend-secret"
    );

    // The async mirror must never receive the primary backendRef's scoped header.
    let (mirror_headers, mirrored) = timeout(Duration::from_secs(2), mirror_rx.recv())
        .await
        .expect("timed out waiting for async mirror")
        .unwrap();
    assert_eq!(mirrored, payload);
    assert_eq!(mirror_headers.get("x-rule-shared").unwrap(), "yes");
    assert!(
        !mirror_headers.contains_key("x-primary-only"),
        "primary backendRef RequestHeaderModifier must not leak to RequestMirror"
    );
}

#[tokio::test]
async fn resolves_multi_port_service_ports_through_service_spec_and_fails_closed_otherwise() {
    let http_addr = spawn_tagged_service("http").await;
    let metrics_addr = spawn_tagged_service("metrics").await;
    let slices = [
        make_named_endpoint_slice("default", "multi", "multi-http", http_addr, Some("http")),
        make_named_endpoint_slice(
            "default",
            "multi",
            "multi-metrics",
            metrics_addr,
            Some("metrics"),
        ),
    ];
    let state = || {
        state_with_entries(vec![
            make_rule(
                "/svc",
                vec![],
                vec![service_backend("multi", 80)],
                RouteTimeouts::default(),
                None,
            ),
            make_rule(
                "/undeclared",
                vec![],
                vec![service_backend("multi", 8000)],
                RouteTimeouts::default(),
                None,
            ),
        ])
    };

    // Without the Service spec the mapping is ambiguous: fail closed instead
    // of spraying requests across every Service port.
    let blind = build_dispatcher(state(), &slices, None);
    let (status, body) = get_body(&blind, "/svc").await;
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(
        body.as_ref(),
        EndpointUnavailable::AmbiguousPort.message().as_bytes()
    );

    let ports = Arc::new(ServicePortStore::new());
    ports.upsert(
        "default",
        "multi",
        vec![
            ServicePort {
                port: 80,
                name: Some("http".to_owned()),
            },
            ServicePort {
                port: 9090,
                name: Some("metrics".to_owned()),
            },
        ],
    );
    let resolved = Arc::new(
        build_dispatcher_with(
            state(),
            synced_store(&slices),
            None,
            GatewayApiDispatcherConfig::default(),
        )
        .with_service_ports(Arc::clone(&ports)),
    );
    for _ in 0..16 {
        let (status, body) = get_body(&resolved, "/svc").await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(body.as_ref(), b"http");
    }

    let (status, _) = get_body(&resolved, "/undeclared").await;
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);

    ports.remove("default", "multi");
    assert_eq!(
        ports.resolve("default", "multi", 80),
        ServicePortResolution::Unknown
    );
    let (status, body) = get_body(&resolved, "/svc").await;
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(
        body.as_ref(),
        EndpointUnavailable::UnknownService.message().as_bytes()
    );
}

#[tokio::test]
async fn unknown_service_with_port_store_fails_closed_even_for_single_named_port() {
    // When a ServicePortStore is configured and the Service has not synced yet, the dispatcher must
    // fail closed with 503 rather than infer that the sole EndpointSlice port matches the
    // backendRef port.
    let metrics_addr = spawn_tagged_service("metrics").await;
    let slices = vec![make_named_endpoint_slice(
        "default",
        "partial",
        "partial-metrics",
        metrics_addr,
        Some("metrics"),
    )];
    let state = state_with_entries(vec![make_rule(
        "/http",
        vec![],
        vec![service_backend("partial", 80)],
        RouteTimeouts::default(),
        None,
    )]);

    let ports = Arc::new(ServicePortStore::new());
    let dispatcher = Arc::new(
        build_dispatcher_with(
            state,
            synced_store(&slices),
            None,
            GatewayApiDispatcherConfig::default(),
        )
        .with_service_ports(ports),
    );
    let (status, body) = get_body(&dispatcher, "/http").await;
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(
        body.as_ref(),
        EndpointUnavailable::UnknownService.message().as_bytes()
    );
}

#[tokio::test]
async fn distributes_weighted_backends_and_endpoints_independently() {
    let a1 = spawn_tagged_service("a1").await;
    let a2 = spawn_tagged_service("a2").await;
    let b1 = spawn_tagged_service("b1").await;
    let slices = [
        make_named_endpoint_slice("default", "a", "a-1", a1, None),
        make_named_endpoint_slice("default", "a", "a-2", a2, None),
        make_named_endpoint_slice("default", "b", "b-1", b1, None),
    ];
    let entry = make_rule(
        "/split",
        vec![],
        vec![service_backend("a", 80), service_backend("b", 80)],
        RouteTimeouts::default(),
        None,
    );
    let dispatcher = build_dispatcher(state_with_entries(vec![entry]), &slices, None);

    let mut hits = HashMap::<Vec<u8>, usize>::new();
    for _ in 0..200 {
        let (status, body) = get_body(&dispatcher, "/split").await;
        assert_eq!(status, StatusCode::OK);
        *hits.entry(body.to_vec()).or_default() += 1;
    }
    for tag in [&b"a1"[..], b"a2", b"b1"] {
        assert!(
            hits.get(tag).copied().unwrap_or(0) > 10,
            "{} starved: {hits:?}",
            String::from_utf8_lossy(tag)
        );
    }
}

#[tokio::test]
async fn returns_503_until_endpoint_discovery_syncs() {
    let upstream = spawn_tagged_service("ok").await;
    let entry = make_rule(
        "/",
        vec![],
        vec![service_backend("svc", upstream.port())],
        RouteTimeouts::default(),
        None,
    );
    let store = Arc::new(EndpointSliceStore::new());
    store.apply(&make_endpoint_slice("default", "svc", upstream));
    let dispatcher = Arc::new(build_dispatcher_with(
        state_with_entries(vec![entry]),
        Arc::clone(&store),
        None,
        GatewayApiDispatcherConfig::default(),
    ));
    assert!(!dispatcher.is_ready());
    let (status, body) = get_body(&dispatcher, "/").await;
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(
        body.as_ref(),
        EndpointUnavailable::NotSynced.message().as_bytes()
    );

    store.replace_all(&[make_endpoint_slice("default", "svc", upstream)]);
    assert!(dispatcher.is_ready());
    let (status, body) = get_body(&dispatcher, "/").await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(body.as_ref(), b"ok");
}

#[tokio::test]
async fn inference_pool_fails_closed_without_router_and_honors_backend_request_timeout() {
    let pool_backend = || WeightedBackend {
        weight: 1,
        target: Some(BackendTarget::InferencePool {
            namespace: "ml".to_owned(),
            name: "pool".to_owned(),
            app_protocol: AppProtocol::Http,
            filters: Arc::from([]),
        }),
    };
    let entry = make_rule(
        "/",
        vec![],
        vec![pool_backend()],
        RouteTimeouts {
            request: None,
            backend_request: Some(Duration::from_millis(50)),
        },
        None,
    );

    let unrouted = build_dispatcher(state_with_entries(vec![entry.clone()]), &[], None);
    let (status, _) = get_body(&unrouted, "/").await;
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);

    let slow_router = Router::new().fallback(any(|| async {
        sleep(Duration::from_secs(5)).await;
        "late"
    }));
    let dispatcher = build_dispatcher(state_with_entries(vec![entry]), &[], Some(slow_router));
    let started = Instant::now();
    let (status, _) = get_body(&dispatcher, "/").await;
    assert_eq!(status, StatusCode::GATEWAY_TIMEOUT);
    assert!(started.elapsed() < Duration::from_secs(2));
}

#[tokio::test]
async fn bounds_mirrors_and_skips_them_for_oversized_bodies() {
    let primary = spawn_mock_service(
        Router::new().fallback(any(|body: Bytes| async move { format!("{}", body.len()) })),
    )
    .await;
    let mirror_calls = Arc::new(AtomicUsize::new(0));
    let mirror_calls_ref = Arc::clone(&mirror_calls);
    let mirror = spawn_mock_service(Router::new().fallback(any(move || {
        let calls = Arc::clone(&mirror_calls_ref);
        async move {
            calls.fetch_add(1, Ordering::SeqCst);
            StatusCode::ACCEPTED
        }
    })))
    .await;
    let entry = make_rule(
        "/",
        vec![RouteFilter::RequestMirror(RequestMirror {
            target: BackendTarget::Service {
                namespace: "default".to_owned(),
                name: "mirror".to_owned(),
                port: mirror.port(),
                filters: Arc::from([]),
            },
            fraction: MirrorFraction::ALL,
        })],
        vec![service_backend("primary", primary.port())],
        RouteTimeouts::default(),
        None,
    );
    let slices = [
        make_endpoint_slice("default", "primary", primary),
        make_endpoint_slice("default", "mirror", mirror),
    ];

    let small_buffer = Arc::new(build_dispatcher_with(
        state_with_entries(vec![entry.clone()]),
        synced_store(&slices),
        None,
        GatewayApiDispatcherConfig {
            max_buffered_body_bytes: 4,
            ..GatewayApiDispatcherConfig::default()
        },
    ));
    let req = Request::builder()
        .method(Method::POST)
        .uri("/")
        .header(CONTENT_LENGTH, "16")
        .body(Body::from(vec![b'x'; 16]))
        .unwrap();
    let resp = small_buffer.dispatch(8080, req).await;
    assert_eq!(resp.status(), StatusCode::OK);
    assert_eq!(
        resp.into_body()
            .collect()
            .await
            .unwrap()
            .to_bytes()
            .as_ref(),
        b"16"
    );

    let no_permits = Arc::new(build_dispatcher_with(
        state_with_entries(vec![entry]),
        synced_store(&slices),
        None,
        GatewayApiDispatcherConfig {
            max_inflight_mirrors: 0,
            ..GatewayApiDispatcherConfig::default()
        },
    ));
    let (status, _) = get_body(&no_permits, "/").await;
    assert_eq!(status, StatusCode::OK);

    sleep(Duration::from_millis(200)).await;
    assert_eq!(mirror_calls.load(Ordering::SeqCst), 0);
}

#[test]
fn attempt_budget_keeps_disabled_timeouts_distinct_from_unset() {
    let unset = RouteTimeouts::default();
    assert_eq!(
        attempt_budget(unset, request_deadline(unset)),
        AttemptBudget::Default
    );
    assert_eq!(AttemptBudget::Default.proxy_timeout(), None);

    let disabled = RouteTimeouts {
        request: Some(Duration::ZERO),
        backend_request: Some(Duration::ZERO),
    };
    assert_eq!(
        attempt_budget(disabled, request_deadline(disabled)),
        AttemptBudget::Unbounded
    );
    assert_eq!(
        AttemptBudget::Unbounded.proxy_timeout(),
        Some(Duration::ZERO)
    );

    let request_disabled = RouteTimeouts {
        request: Some(Duration::ZERO),
        backend_request: None,
    };
    assert_eq!(
        attempt_budget(request_disabled, request_deadline(request_disabled)),
        AttemptBudget::Unbounded
    );

    let backend_only = RouteTimeouts {
        request: None,
        backend_request: Some(Duration::from_secs(3)),
    };
    assert_eq!(
        attempt_budget(backend_only, request_deadline(backend_only)),
        AttemptBudget::Limit(Duration::from_secs(3))
    );

    let both = RouteTimeouts {
        request: Some(Duration::from_secs(1)),
        backend_request: Some(Duration::from_secs(10)),
    };
    match attempt_budget(both, request_deadline(both)) {
        AttemptBudget::Limit(limit) => assert!(limit <= Duration::from_secs(1)),
        other => panic!("expected a limit, got {other:?}"),
    }
}

#[test]
fn replace_uri_path_keeps_scheme_authority_and_query() {
    let absolute: Uri = "https://api.example.com:8443/v1/items?a=1".parse().unwrap();
    let rewritten = replace_uri_path(&absolute, "/v2/items").unwrap();
    assert_eq!(
        rewritten.to_string(),
        "https://api.example.com:8443/v2/items?a=1"
    );

    let origin: Uri = "/v1/items".parse().unwrap();
    assert_eq!(
        replace_uri_path(&origin, "/v2/items").unwrap().to_string(),
        "/v2/items"
    );
    assert!(replace_uri_path(&origin, "/bad path").is_err());
}

#[test]
fn redirect_fails_closed_on_invalid_status_or_location() {
    let redirect = |status_code, path: &str| RequestRedirect {
        scheme: None,
        hostname: Some("new.example.com".to_owned()),
        path: Some(PathModifier::ReplaceFullPath(path.to_owned())),
        port: None,
        status_code,
    };
    let build = |r: &RequestRedirect| {
        build_redirect_response(
            r,
            ListenerScheme::Http,
            "api.example.com",
            8080,
            "/old",
            None,
            None,
            &[],
        )
    };

    let ok = build(&redirect(302, "/new"));
    assert_eq!(ok.status(), StatusCode::FOUND);
    assert!(ok.headers().contains_key(LOCATION));

    assert_eq!(
        build(&redirect(200, "/new")).status(),
        StatusCode::INTERNAL_SERVER_ERROR
    );
    assert_eq!(
        build(&redirect(302, "/new\nline")).status(),
        StatusCode::INTERNAL_SERVER_ERROR
    );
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

#[tokio::test]
async fn tls_service_presents_wire_sni_for_ip_endpoint_and_never_follows_redirects() {
    install_crypto_provider();
    let (ca_pem, cert_der, key_der) = generate_self_signed_backend_cert("backend.internal");
    let signing_key = ring::sign::any_supported_type(&key_der).unwrap();
    let certified_key = Arc::new(CertifiedKey::new(vec![cert_der], signing_key));
    let observed_sni = Arc::new(Mutex::new(None));

    let mut server_tls = ServerConfig::builder()
        .with_no_client_auth()
        .with_cert_resolver(Arc::new(RecordingResolver {
            key: certified_key,
            observed_sni: Arc::clone(&observed_sni),
        }));
    server_tls.alpn_protocols = vec![b"h2".to_vec(), b"http/1.1".to_vec()];
    let rustls_config = RustlsConfig::from_config(Arc::new(server_tls));

    let app = Router::new()
        .route("/ok", get(|| async { "tls-ok" }))
        .route(
            "/redirect",
            get(|| async {
                let mut resp = Response::new(Body::empty());
                *resp.status_mut() = StatusCode::FOUND;
                resp.headers_mut().insert(
                    LOCATION,
                    HeaderValue::from_static("http://169.254.169.254/latest/meta-data/"),
                );
                resp
            }),
        );

    let std_listener = StdTcpListener::bind("127.0.0.1:0").unwrap();
    std_listener.set_nonblocking(true).unwrap();
    let addr = std_listener.local_addr().unwrap();
    #[expect(
        clippy::disallowed_methods,
        reason = "mock HTTPS upstream runs for the duration of the unit test"
    )]
    tokio::spawn(async move {
        let _ = axum_server::from_tcp_rustls(std_listener, rustls_config)
            .unwrap()
            .serve(app.into_make_service())
            .await;
    });

    let mut state = state_with_entries(vec![make_rule(
        "/",
        vec![],
        vec![service_backend("tls-svc", 443)],
        RouteTimeouts::default(),
        None,
    )]);
    state.backend_tls.insert(
        BackendTlsTargetKey::service("default", "tls-svc", None),
        Ok(Arc::new(CompiledBackendTls::new(
            vec![ca_pem],
            false,
            "backend.internal".to_owned(),
            vec![],
            None,
        ))),
    );

    let slice = make_endpoint_slice("default", "tls-svc", addr);
    let dispatcher = build_dispatcher(state, &[slice], None);

    let (status, body) = get_body(&dispatcher, "/ok").await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(body.as_ref(), b"tls-ok");
    assert_eq!(observed_sni.lock().as_deref(), Some("backend.internal"));

    // Upstream 302 with an http:// Location is returned verbatim, never followed.
    let req = Request::builder()
        .uri("/redirect")
        .header(HOST, "api.example.com")
        .body(Body::empty())
        .unwrap();
    let resp = dispatcher.dispatch(8080, req).await;
    assert_eq!(resp.status(), StatusCode::FOUND);
    assert_eq!(
        resp.headers().get(LOCATION).unwrap(),
        "http://169.254.169.254/latest/meta-data/"
    );
}

#[tokio::test]
async fn zero_route_timeout_disables_proxy_default_timeout() {
    let slow_upstream = spawn_mock_service(Router::new().fallback(any(|| async {
        sleep(Duration::from_millis(120)).await;
        "slow-ok"
    })))
    .await;

    let disabled_entry = make_rule(
        "/disabled",
        vec![],
        vec![service_backend("slow", slow_upstream.port())],
        RouteTimeouts {
            request: Some(Duration::ZERO),
            backend_request: Some(Duration::ZERO),
        },
        None,
    );
    let default_entry = make_rule(
        "/default",
        vec![],
        vec![service_backend("slow", slow_upstream.port())],
        RouteTimeouts::default(),
        None,
    );

    let (publisher, snapshot) = snapshot_channel();
    publisher.publish(state_with_entries(vec![disabled_entry, default_entry]));
    let store = synced_store(&[make_endpoint_slice("default", "slow", slow_upstream)]);
    let proxy = ServiceProxy::new(ServiceProxyConfig {
        default_timeout: Some(Duration::from_millis(40)),
        ..ServiceProxyConfig::default()
    })
    .unwrap();
    let dispatcher = Arc::new(GatewayApiDispatcher::new(
        snapshot,
        store,
        proxy,
        None,
        GatewayApiDispatcherConfig::default(),
    ));

    let (status, body) = get_body(&dispatcher, "/disabled").await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(body.as_ref(), b"slow-ok");

    let (status, _) = get_body(&dispatcher, "/default").await;
    assert_eq!(status, StatusCode::GATEWAY_TIMEOUT);
}

#[tokio::test]
async fn body_read_error_returns_400_and_chunked_overflow_returns_413() {
    let upstream = spawn_tagged_service("ok").await;
    let entry = make_rule(
        "/",
        vec![],
        vec![service_backend("svc", upstream.port())],
        RouteTimeouts::default(),
        Some(RouteRetry {
            codes: vec![503],
            backoff: None,
            attempts: Some(1),
        }),
    );
    let dispatcher = Arc::new(build_dispatcher_with(
        state_with_entries(vec![entry]),
        synced_store(&[make_endpoint_slice("default", "svc", upstream)]),
        None,
        GatewayApiDispatcherConfig {
            max_buffered_body_bytes: 4,
            ..GatewayApiDispatcherConfig::default()
        },
    ));

    let (tx, rx) = mpsc::channel::<Result<Bytes, io::Error>>(2);
    tx.send(Ok(Bytes::from_static(b"12345678"))).await.unwrap();
    drop(tx);
    let req = Request::builder()
        .method(Method::POST)
        .uri("/")
        .body(Body::from_stream(ReceiverStream::new(rx)))
        .unwrap();
    assert_eq!(
        dispatcher.dispatch(8080, req).await.status(),
        StatusCode::PAYLOAD_TOO_LARGE
    );

    let (tx, rx) = mpsc::channel::<Result<Bytes, io::Error>>(2);
    tx.send(Err(io::Error::new(
        io::ErrorKind::UnexpectedEof,
        "client reset",
    )))
    .await
    .unwrap();
    drop(tx);
    let req = Request::builder()
        .method(Method::POST)
        .uri("/")
        .body(Body::from_stream(ReceiverStream::new(rx)))
        .unwrap();
    assert_eq!(
        dispatcher.dispatch(8080, req).await.status(),
        StatusCode::BAD_REQUEST
    );
}

#[tokio::test]
async fn route_timeout_bounds_delayed_response_body_on_tls_and_plaintext() {
    install_crypto_provider();
    let (ca_pem, cert_der, key_der) = generate_self_signed_backend_cert("stream.internal");
    let signing_key = ring::sign::any_supported_type(&key_der).unwrap();
    let certified_key = Arc::new(CertifiedKey::new(vec![cert_der], signing_key));

    let make_streaming_app = || {
        Router::new().route(
            "/stream",
            get(|| async {
                let (tx, rx) = mpsc::channel::<Result<Bytes, io::Error>>(4);
                #[expect(
                    clippy::disallowed_methods,
                    reason = "test upstream streams a delayed chunk then stalls"
                )]
                tokio::spawn(async move {
                    let _ = tx.send(Ok(Bytes::from_static(b"head-"))).await;
                    sleep(Duration::from_secs(5)).await;
                    let _ = tx.send(Ok(Bytes::from_static(b"tail"))).await;
                });
                Response::new(Body::from_stream(ReceiverStream::new(rx)))
            }),
        )
    };

    let plain_addr = spawn_mock_service(make_streaming_app()).await;

    let mut server_tls = ServerConfig::builder()
        .with_no_client_auth()
        .with_cert_resolver(Arc::new(RecordingResolver {
            key: certified_key,
            observed_sni: Arc::new(Mutex::new(None)),
        }));
    server_tls.alpn_protocols = vec![b"h2".to_vec(), b"http/1.1".to_vec()];
    let rustls_config = RustlsConfig::from_config(Arc::new(server_tls));
    let std_listener = StdTcpListener::bind("127.0.0.1:0").unwrap();
    std_listener.set_nonblocking(true).unwrap();
    let tls_addr = std_listener.local_addr().unwrap();
    let tls_app = make_streaming_app();
    #[expect(
        clippy::disallowed_methods,
        reason = "mock HTTPS streaming upstream runs for the duration of the unit test"
    )]
    tokio::spawn(async move {
        let _ = axum_server::from_tcp_rustls(std_listener, rustls_config)
            .unwrap()
            .serve(tls_app.into_make_service())
            .await;
    });

    let mut state = state_with_entries(vec![
        make_rule(
            "/plain",
            vec![RouteFilter::UrlRewrite(UrlRewrite {
                hostname: None,
                path: Some(PathModifier::ReplaceFullPath("/stream".to_owned())),
            })],
            vec![service_backend("plain-stream", plain_addr.port())],
            RouteTimeouts {
                request: None,
                backend_request: Some(Duration::from_millis(80)),
            },
            None,
        ),
        make_rule(
            "/tls",
            vec![RouteFilter::UrlRewrite(UrlRewrite {
                hostname: None,
                path: Some(PathModifier::ReplaceFullPath("/stream".to_owned())),
            })],
            vec![service_backend("tls-stream", 443)],
            RouteTimeouts {
                request: Some(Duration::from_millis(80)),
                backend_request: None,
            },
            None,
        ),
    ]);
    state.backend_tls.insert(
        BackendTlsTargetKey::service("default", "tls-stream", None),
        Ok(Arc::new(CompiledBackendTls::new(
            vec![ca_pem],
            false,
            "stream.internal".to_owned(),
            vec![],
            None,
        ))),
    );

    let slices = [
        make_endpoint_slice("default", "plain-stream", plain_addr),
        make_endpoint_slice("default", "tls-stream", tls_addr),
    ];
    let dispatcher = build_dispatcher(state, &slices, None);

    for path in ["/plain", "/tls"] {
        let started = Instant::now();
        let req = Request::builder()
            .uri(path)
            .header(HOST, "api.example.com")
            .body(Body::empty())
            .unwrap();
        let resp = dispatcher.dispatch(8080, req).await;
        assert_eq!(resp.status(), StatusCode::OK, "headers arrive immediately");
        let collected = resp.into_body().collect().await;
        assert!(
            collected.is_err(),
            "delayed body on {path} must fail once route deadline expires"
        );
        assert!(
            started.elapsed() < Duration::from_secs(2),
            "delayed body on {path} stalled past route deadline"
        );
    }
}

#[test]
fn tls_client_cache_promotes_unchanged_policies_across_snapshot_bumps() {
    install_crypto_provider();
    let (ca_a, _, _) = generate_self_signed_backend_cert("a.internal");
    let (ca_b, _, _) = generate_self_signed_backend_cert("b.internal");

    let policy_a =
        CompiledBackendTls::new(vec![ca_a], false, "a.internal".to_owned(), vec![], None);
    let policy_b =
        CompiledBackendTls::new(vec![ca_b], false, "b.internal".to_owned(), vec![], None);

    let dispatcher = build_dispatcher(CompiledGatewayState::default(), &[], None);
    dispatcher.tls_client_for(1, &policy_a).unwrap();
    dispatcher.tls_client_for(1, &policy_b).unwrap();
    {
        let guard = dispatcher.tls_clients.read();
        assert_eq!(guard.version, 1);
        assert_eq!(guard.entries.len(), 2);
        assert!(guard.previous.is_empty());
    }

    dispatcher.tls_client_for(2, &policy_a).unwrap();
    {
        let guard = dispatcher.tls_clients.read();
        assert_eq!(guard.version, 2);
        assert!(guard.entries.contains_key(&policy_a.digest));
        assert!(!guard.previous.contains_key(&policy_a.digest));
        assert!(guard.previous.contains_key(&policy_b.digest));
    }

    dispatcher.tls_client_for(3, &policy_a).unwrap();
    {
        let guard = dispatcher.tls_clients.read();
        assert_eq!(guard.version, 3);
        assert!(guard.entries.contains_key(&policy_a.digest));
        assert!(guard.previous.is_empty());
    }
}

#[tokio::test]
async fn inference_pool_dispatcher_reuses_pool_tls_context_across_requests_and_snapshot_bumps() {
    install_crypto_provider();
    let (ca_pem, _, _) = generate_self_signed_backend_cert("pool.internal");

    let seen_ctx: Arc<Mutex<Vec<Arc<PoolTlsContext>>>> = Arc::new(Mutex::new(Vec::new()));
    let seen_ref = Arc::clone(&seen_ctx);
    let inference_router = Router::new().route(
        "/v1/chat/completions",
        post(
            move |Extension(scope): Extension<Arc<InferencePoolScope>>| {
                let seen = Arc::clone(&seen_ref);
                async move {
                    if let Some(tls) = scope.tls() {
                        seen.lock().push(Arc::clone(tls));
                    }
                    format!("{}", scope.key())
                }
            },
        ),
    );

    let entry = make_rule(
        "/v1/chat",
        vec![],
        vec![WeightedBackend {
            weight: 1,
            target: Some(BackendTarget::InferencePool {
                namespace: "ml".to_owned(),
                name: "tls-pool".to_owned(),
                app_protocol: AppProtocol::Http,
                filters: Arc::from([]),
            }),
        }],
        RouteTimeouts::default(),
        None,
    );
    let make_state = || {
        let mut state = state_with_entries(vec![entry.clone()]);
        state.backend_tls.insert(
            BackendTlsTargetKey::inference_pool("ml", "tls-pool", None),
            Ok(Arc::new(CompiledBackendTls::new(
                vec![ca_pem.clone()],
                false,
                "pool.internal".to_owned(),
                vec![],
                None,
            ))),
        );
        state
    };

    let (publisher, handle) = snapshot_channel();
    publisher.publish(make_state());
    let store = Arc::new(EndpointSliceStore::new());
    store.replace_all(&[]);
    let dispatcher = Arc::new(GatewayApiDispatcher::new(
        handle,
        store,
        ServiceProxy::new(ServiceProxyConfig::default()).unwrap(),
        Some(inference_router),
        GatewayApiDispatcherConfig::default(),
    ));

    for _ in 0..2 {
        let req = Request::builder()
            .method(Method::POST)
            .uri("/v1/chat/completions")
            .header(HOST, "llm.example.com")
            .body(Body::empty())
            .unwrap();
        assert_eq!(
            dispatcher.dispatch(8080, req).await.status(),
            StatusCode::OK
        );
    }

    publisher.publish(make_state());
    let req = Request::builder()
        .method(Method::POST)
        .uri("/v1/chat/completions")
        .header(HOST, "llm.example.com")
        .body(Body::empty())
        .unwrap();
    assert_eq!(
        dispatcher.dispatch(8080, req).await.status(),
        StatusCode::OK
    );

    let contexts = seen_ctx.lock();
    assert_eq!(contexts.len(), 3);
    assert!(Arc::ptr_eq(&contexts[0], &contexts[1]));
    assert!(Arc::ptr_eq(&contexts[1], &contexts[2]));
    assert_eq!(
        contexts[0].policy().sni_hostname.as_deref(),
        Some("pool.internal")
    );
}

#[tokio::test]
async fn mirror_byte_budget_drops_oversized_inflight_mirrors() {
    let primary = spawn_tagged_service("ok").await;
    let mirror_calls = Arc::new(AtomicUsize::new(0));
    let mirror_calls_ref = Arc::clone(&mirror_calls);
    let mirror = spawn_mock_service(Router::new().fallback(any(move || {
        let calls = Arc::clone(&mirror_calls_ref);
        async move {
            calls.fetch_add(1, Ordering::SeqCst);
            StatusCode::ACCEPTED
        }
    })))
    .await;

    let entry = make_rule(
        "/",
        vec![RouteFilter::RequestMirror(RequestMirror {
            target: BackendTarget::Service {
                namespace: "default".to_owned(),
                name: "mirror".to_owned(),
                port: mirror.port(),
                filters: Arc::from([]),
            },
            fraction: MirrorFraction::ALL,
        })],
        vec![service_backend("primary", primary.port())],
        RouteTimeouts::default(),
        None,
    );
    let slices = [
        make_endpoint_slice("default", "primary", primary),
        make_endpoint_slice("default", "mirror", mirror),
    ];

    let dispatcher = Arc::new(build_dispatcher_with(
        state_with_entries(vec![entry]),
        synced_store(&slices),
        None,
        GatewayApiDispatcherConfig {
            max_buffered_body_bytes: 64,
            max_inflight_mirrors: 16,
            max_inflight_mirror_bytes: 8,
            ..GatewayApiDispatcherConfig::default()
        },
    ));

    let req = Request::builder()
        .method(Method::POST)
        .uri("/")
        .body(Body::from(vec![b'b'; 16]))
        .unwrap();
    assert_eq!(
        dispatcher.dispatch(8080, req).await.status(),
        StatusCode::OK
    );
    sleep(Duration::from_millis(150)).await;
    assert_eq!(mirror_calls.load(Ordering::SeqCst), 0);

    let req = Request::builder()
        .method(Method::POST)
        .uri("/")
        .body(Body::from(vec![b'a'; 4]))
        .unwrap();
    assert_eq!(
        dispatcher.dispatch(8080, req).await.status(),
        StatusCode::OK
    );
    timeout(Duration::from_secs(2), async {
        while mirror_calls.load(Ordering::SeqCst) == 0 {
            sleep(Duration::from_millis(20)).await;
        }
    })
    .await
    .expect("small mirror within byte budget was not delivered");
}

/// A dispatcher whose one rule mirrors every request to a server that runs `mirror`.
async fn mirroring(
    mirror: Router,
    config: GatewayApiDispatcherConfig,
) -> Arc<GatewayApiDispatcher> {
    let primary = spawn_tagged_service("ok").await;
    let mirror = spawn_mock_service(mirror).await;
    let entry = make_rule(
        "/",
        vec![RouteFilter::RequestMirror(RequestMirror {
            target: BackendTarget::Service {
                namespace: "default".to_owned(),
                name: "mirror".to_owned(),
                port: mirror.port(),
                filters: Arc::from([]),
            },
            fraction: MirrorFraction::ALL,
        })],
        vec![service_backend("primary", primary.port())],
        RouteTimeouts::default(),
        None,
    );
    Arc::new(build_dispatcher_with(
        state_with_entries(vec![entry]),
        synced_store(&[
            make_endpoint_slice("default", "primary", primary),
            make_endpoint_slice("default", "mirror", mirror),
        ]),
        None,
        config,
    ))
}

/// Mirrors one request to a server that streams `CHUNKS` chunks and stops when its client leaves,
/// as a model server does. Returns how many it wrote.
async fn chunks_a_streaming_mirror_writes(config: GatewayApiDispatcherConfig) -> usize {
    let (written_tx, mut written_rx) = mpsc::channel::<usize>(1);
    let mirror = Router::new().fallback(any(move || {
        let written_tx = written_tx.clone();
        async move {
            let (chunk_tx, chunk_rx) = mpsc::channel::<Result<Bytes, io::Error>>(1);
            #[expect(
                clippy::disallowed_methods,
                reason = "the mock server writes its reply while the test waits for the count"
            )]
            tokio::spawn(async move {
                let mut written = 0;
                while written < CHUNKS && chunk_tx.send(Ok(Bytes::from("data"))).await.is_ok() {
                    written += 1;
                    sleep(Duration::from_millis(20)).await;
                }
                let _ = written_tx.send(written).await;
            });
            Body::from_stream(ReceiverStream::new(chunk_rx))
        }
    }));
    let dispatcher = mirroring(mirror, config).await;
    assert_eq!(get_body(&dispatcher, "/").await.0, StatusCode::OK);
    timeout(Duration::from_secs(5), written_rx.recv())
        .await
        .expect("the mirror never stopped writing")
        .unwrap()
}

const CHUNKS: usize = 25;

#[tokio::test]
async fn a_mirrored_reply_is_read_to_its_end_within_the_mirror_timeout() {
    let whole = chunks_a_streaming_mirror_writes(GatewayApiDispatcherConfig::default()).await;
    assert_eq!(whole, CHUNKS);

    let cut = chunks_a_streaming_mirror_writes(GatewayApiDispatcherConfig {
        mirror_timeout: Duration::from_millis(250),
        ..GatewayApiDispatcherConfig::default()
    })
    .await;
    assert!(cut < CHUNKS, "the timeout did not end the mirrored reply");
}

#[tokio::test]
async fn a_mirror_whose_reply_is_open_holds_none_of_the_byte_budget() {
    // A reply stays open for as long as the test holds its sender.
    let (open_tx, mut open_rx) = mpsc::unbounded_channel();
    let mirror = Router::new().fallback(any(move || {
        let (chunk_tx, chunk_rx) = mpsc::channel::<Result<Bytes, io::Error>>(1);
        let _ = open_tx.send(chunk_tx);
        async move { Body::from_stream(ReceiverStream::new(chunk_rx)) }
    }));
    let config = GatewayApiDispatcherConfig {
        max_inflight_mirror_bytes: 4,
        ..GatewayApiDispatcherConfig::default()
    };
    let dispatcher = mirroring(mirror, config).await;
    let mut open = Vec::new();
    // The budget holds one body, and a mirror that finds none is dropped: requests go on until
    // two mirrors have arrived.
    timeout(Duration::from_secs(5), async {
        while open.len() < 2 {
            let req = Request::builder()
                .method(Method::POST)
                .uri("/")
                .body(Body::from(vec![b'a'; 4]))
                .unwrap();
            assert_eq!(
                dispatcher.dispatch(8080, req).await.status(),
                StatusCode::OK
            );
            if let Ok(reply) = timeout(Duration::from_millis(50), open_rx.recv()).await {
                open.push(reply);
            }
        }
    })
    .await
    .expect("no second mirror while the first one's reply was open");
}

#[tokio::test]
async fn deadline_body_aborts_always_ready_streams_and_preserves_proxy_error_bodies() {
    let (tx, rx) = mpsc::channel::<Result<Bytes, io::Error>>(2);
    tx.send(Ok(Bytes::from_static(b"chunk-1"))).await.unwrap();
    let past = Instant::now();
    sleep(Duration::from_millis(5)).await;
    let wrapped = wrap_response_body_deadline(
        Response::new(Body::from_stream(ReceiverStream::new(rx))),
        past,
        "default",
        "always-ready",
    );
    let mut body = wrapped.into_body();
    assert!(
        body.frame().await.unwrap().is_err(),
        "always-ready stream must fail once deadline has passed"
    );
    assert!(
        tx.is_closed(),
        "inner stream must be dropped immediately upon timeout"
    );

    let slow_upstream = spawn_mock_service(Router::new().fallback(any(|| async {
        sleep(Duration::from_secs(5)).await;
        "never"
    })))
    .await;
    let entry = make_rule(
        "/timeout",
        vec![],
        vec![service_backend("slow", slow_upstream.port())],
        RouteTimeouts {
            request: None,
            backend_request: Some(Duration::from_millis(40)),
        },
        None,
    );
    let dispatcher = build_dispatcher(
        state_with_entries(vec![entry]),
        &[make_endpoint_slice("default", "slow", slow_upstream)],
        None,
    );
    let (status, body) = get_body(&dispatcher, "/timeout").await;
    assert_eq!(status, StatusCode::GATEWAY_TIMEOUT);
    assert!(!body.is_empty(), "504 error body must be delivered intact");
}

#[tokio::test]
async fn dispatch_with_scheme_rejects_transport_mismatch() {
    let upstream = spawn_tagged_service("ok").await;
    let gw = ObjectKey::new("default", "gw");
    let entry = make_rule(
        "/",
        vec![],
        vec![service_backend("svc", upstream.port())],
        RouteTimeouts::default(),
        None,
    );
    let state = CompiledGatewayState {
        routes: RouteTable::new(vec![
            CompiledListener::new(
                gw.clone(),
                "http".to_owned(),
                8080,
                ListenerProtocol::Http,
                None,
                None,
                vec![entry.clone()],
            ),
            CompiledListener::new(
                gw.clone(),
                "https".to_owned(),
                8443,
                ListenerProtocol::Https,
                None,
                None,
                vec![entry],
            ),
        ]),
        gateways: vec![CompiledGateway {
            key: gw,
            backend_client_certificate: None,
            backend_client_certificate_error: None,
        }],
        ..Default::default()
    };
    let dispatcher = build_dispatcher(
        state,
        &[make_endpoint_slice("default", "svc", upstream)],
        None,
    );

    let req = |uri: &str| {
        Request::builder()
            .uri(uri)
            .header(HOST, "api.example.com")
            .body(Body::empty())
            .unwrap()
    };

    assert_eq!(
        dispatcher
            .dispatch_with_scheme(8443, Some(ListenerScheme::Http), req("/"))
            .await
            .status(),
        StatusCode::MISDIRECTED_REQUEST
    );
    assert_eq!(
        dispatcher
            .dispatch_with_scheme(8080, Some(ListenerScheme::Https), req("/"))
            .await
            .status(),
        StatusCode::MISDIRECTED_REQUEST
    );
    assert_eq!(
        dispatcher
            .dispatch_with_scheme(8443, Some(ListenerScheme::Https), req("/"))
            .await
            .status(),
        StatusCode::OK
    );
    assert_eq!(
        dispatcher
            .dispatch_with_scheme(8080, Some(ListenerScheme::Http), req("/"))
            .await
            .status(),
        StatusCode::OK
    );
}

#[tokio::test]
async fn client_cert_identity_forwarded_to_inference_router_and_not_leaked_upstream() {
    let identity = ClientCertIdentity {
        subject: "CN=caller.example.com".to_owned(),
        uri_sans: vec!["spiffe://cluster.local/ns/ml/sa/caller".to_owned()],
        dns_sans: vec!["caller.example.com".to_owned()],
        sha256: [0xab; 32],
    };

    let (mirror_tx, mut mirror_rx) = mpsc::unbounded_channel::<Option<ClientCertIdentity>>();
    let inference_router = Router::new()
        .route(
            "/v1/chat",
            post(|id: Option<Extension<ClientCertIdentity>>| async move {
                match id {
                    Some(Extension(id)) => {
                        format!("{}|{}", id.subject, id.spiffe_uri().unwrap_or(""))
                    }
                    None => "missing".to_owned(),
                }
            }),
        )
        .route(
            "/v1/mirrored",
            post(move |id: Option<Extension<ClientCertIdentity>>| {
                let mirror_tx = mirror_tx.clone();
                async move {
                    let _ = mirror_tx.send(id.map(|Extension(id)| id));
                    "ok"
                }
            }),
        );

    let mirror_target = BackendTarget::InferencePool {
        namespace: "default".to_owned(),
        name: "shadow-pool".to_owned(),
        app_protocol: AppProtocol::Http,
        filters: Arc::from([]),
    };
    let streaming_entry = make_rule(
        "/v1/chat",
        vec![],
        vec![WeightedBackend {
            weight: 1,
            target: Some(BackendTarget::InferencePool {
                namespace: "default".to_owned(),
                name: "llama-pool".to_owned(),
                app_protocol: AppProtocol::Http,
                filters: Arc::from([]),
            }),
        }],
        RouteTimeouts::default(),
        None,
    );
    let mirrored_entry = make_rule(
        "/v1/mirrored",
        vec![RouteFilter::RequestMirror(RequestMirror {
            target: mirror_target,
            fraction: MirrorFraction {
                numerator: 1,
                denominator: 1,
            },
        })],
        vec![WeightedBackend {
            weight: 1,
            target: Some(BackendTarget::InferencePool {
                namespace: "default".to_owned(),
                name: "llama-pool".to_owned(),
                app_protocol: AppProtocol::Http,
                filters: Arc::from([]),
            }),
        }],
        RouteTimeouts::default(),
        None,
    );

    let captured_headers: Arc<Mutex<HeaderMap>> = Arc::new(Mutex::new(HeaderMap::new()));
    let svc_headers = Arc::clone(&captured_headers);
    let upstream = spawn_mock_service(Router::new().route(
        "/svc",
        get(move |headers: HeaderMap| {
            let svc_headers = Arc::clone(&svc_headers);
            async move {
                *svc_headers.lock() = headers;
                "svc-ok"
            }
        }),
    ))
    .await;
    let svc_entry = make_rule(
        "/svc",
        vec![],
        vec![service_backend("echo", upstream.port())],
        RouteTimeouts::default(),
        None,
    );

    let dispatcher = build_dispatcher(
        state_with_entries(vec![streaming_entry, mirrored_entry, svc_entry]),
        &[make_endpoint_slice("default", "echo", upstream)],
        Some(inference_router),
    );

    let mut req = Request::builder()
        .method(Method::POST)
        .uri("/v1/chat")
        .header(HOST, "api.example.com")
        .body(Body::from("hello"))
        .unwrap();
    req.extensions_mut().insert(identity.clone());
    let resp = dispatcher.dispatch(8080, req).await;
    assert_eq!(resp.status(), StatusCode::OK);
    let body = resp.into_body().collect().await.unwrap().to_bytes();
    assert_eq!(
        body.as_ref(),
        b"CN=caller.example.com|spiffe://cluster.local/ns/ml/sa/caller"
    );

    let mut mirrored_req = Request::builder()
        .method(Method::POST)
        .uri("/v1/mirrored")
        .header(HOST, "api.example.com")
        .body(Body::from("payload"))
        .unwrap();
    mirrored_req.extensions_mut().insert(identity.clone());
    let resp = dispatcher.dispatch(8080, mirrored_req).await;
    assert_eq!(resp.status(), StatusCode::OK);
    let first = timeout(Duration::from_secs(2), mirror_rx.recv())
        .await
        .unwrap()
        .unwrap();
    let second = timeout(Duration::from_secs(2), mirror_rx.recv())
        .await
        .unwrap()
        .unwrap();
    assert_eq!(first, Some(identity.clone()));
    assert_eq!(second, Some(identity.clone()));

    let mut svc_req = Request::builder()
        .method(Method::GET)
        .uri("/svc")
        .header(HOST, "api.example.com")
        .body(Body::empty())
        .unwrap();
    svc_req.extensions_mut().insert(identity);
    let resp = dispatcher.dispatch(8080, svc_req).await;
    assert_eq!(resp.status(), StatusCode::OK);
    let seen = captured_headers.lock().clone();
    for name in seen.keys() {
        let lower = name.as_str();
        assert!(
            !lower.contains("client-cert") && !lower.contains("xfcc"),
            "unexpected client-cert header forwarded upstream: {lower}"
        );
    }
}

#[tokio::test]
async fn inference_pool_section_scoped_backend_tls_fails_closed_even_with_registered_http_worker() {
    let hits = Arc::new(AtomicUsize::new(0));
    let counter = Arc::clone(&hits);
    let inference_router = Router::new().route(
        "/v1/completions",
        post(move || {
            let counter = Arc::clone(&counter);
            async move {
                counter.fetch_add(1, Ordering::SeqCst);
                (StatusCode::OK, "plaintext-worker-reached")
            }
        }),
    );

    let section_entry = make_rule(
        "/v1/completions",
        vec![],
        vec![WeightedBackend {
            weight: 1,
            target: Some(BackendTarget::InferencePool {
                namespace: "ml".to_owned(),
                name: "section-pool".to_owned(),
                app_protocol: AppProtocol::Http,
                filters: Arc::from([]),
            }),
        }],
        RouteTimeouts::default(),
        None,
    );
    let plain_entry = RouteEntry {
        rule: Arc::new(CompiledRule {
            route: ObjectKey::new("default", "plain-pool-route"),
            route_created: None,
            rule_index: 0,
            rule_name: None,
            filters: vec![],
            backends: WeightedBackends::new(vec![WeightedBackend {
                weight: 1,
                target: Some(BackendTarget::InferencePool {
                    namespace: "ml".to_owned(),
                    name: "plain-pool".to_owned(),
                    app_protocol: AppProtocol::Http,
                    filters: Arc::from([]),
                }),
            }]),
            timeouts: RouteTimeouts::default(),
            retry: None,
        }),
        match_index: 0,
        matcher: RequestMatcher {
            path: PathMatcher::Exact("/v1/completions".to_owned()),
            headers: vec![],
            query_params: vec![],
            method: None,
        },
        hostnames: vec!["plain.example.com".to_owned()],
    };

    let valid_tls = Arc::new(CompiledBackendTls::new(
        vec![b"ca-pem".to_vec()],
        false,
        "backend.ml.svc".to_owned(),
        vec![],
        None,
    ));
    let mut state = state_with_entries(vec![section_entry, plain_entry]);
    // Section-scoped policy only on `ml/section-pool`: dispatcher must fail closed (502)
    // instead of falling back to plaintext against an already-registered HTTP worker.
    state.backend_tls.insert(
        BackendTlsTargetKey::inference_pool("ml", "section-pool", Some("8000".to_owned())),
        Ok(Arc::clone(&valid_tls)),
    );
    // Section-scoped policy on a Service sharing the name `ml/plain-pool` must NOT
    // block the InferencePool `ml/plain-pool`.
    state.backend_tls.insert(
        BackendTlsTargetKey::service("ml", "plain-pool", Some("8000".to_owned())),
        Ok(valid_tls),
    );

    let dispatcher = build_dispatcher(state, &[], Some(inference_router));

    let blocked_req = Request::builder()
        .method(Method::POST)
        .uri("/v1/completions")
        .header(HOST, "api.example.com")
        .body(Body::from("{}"))
        .unwrap();
    let blocked_resp = dispatcher.dispatch(8080, blocked_req).await;
    assert_eq!(blocked_resp.status(), StatusCode::BAD_GATEWAY);
    assert_eq!(
        hits.load(Ordering::SeqCst),
        0,
        "sectionName BackendTLSPolicy on InferencePool must fail closed before forwarding"
    );

    let allowed_req = Request::builder()
        .method(Method::POST)
        .uri("/v1/completions")
        .header(HOST, "plain.example.com")
        .body(Body::from("{}"))
        .unwrap();
    let allowed_resp = dispatcher.dispatch(8080, allowed_req).await;
    assert_eq!(allowed_resp.status(), StatusCode::OK);
    assert_eq!(hits.load(Ordering::SeqCst), 1);
}
