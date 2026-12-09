use std::{
    collections::{BTreeMap, BTreeSet},
    net::{IpAddr, Ipv4Addr, SocketAddr, TcpListener as StdTcpListener},
    sync::Arc,
    time::Duration,
};

use axum::{
    extract::Extension,
    http::{header::HOST, HeaderMap, Method, StatusCode},
    routing::{get, post},
    Router,
};
use bytes::Bytes;
use k8s_openapi::{
    api::{
        core::v1::{ServicePort as K8sServicePort, ServiceSpec},
        discovery::v1::{Endpoint, EndpointConditions, EndpointPort, EndpointSlice},
    },
    apimachinery::pkg::apis::meta::v1::{LabelSelector, ObjectMeta},
};
use openai_protocol::worker::ConnectionMode;
use openssl::{
    asn1::Asn1Time,
    bn::BigNum,
    ec::{EcGroup, EcKey},
    hash::MessageDigest,
    nid::Nid,
    pkey::PKey,
    x509::{extension::SubjectAlternativeName, X509Builder, X509NameBuilder},
};
use smg_gateway_api::{
    compiler::{
        CompiledGateway, CompiledGatewayState, CompiledInferencePool, CompiledTlsCertificate,
    },
    matcher::{
        AppProtocol, BackendTarget, CompiledListener, CompiledRule,
        ListenerProtocol as RouteListenerProtocol, ListenerTls, PathMatcher, RequestMatcher,
        RouteEntry, RouteTable, RouteTimeouts, WeightedBackend, WeightedBackends,
    },
    snapshot_channel, ObjectKey,
};
use smg_service_discovery::{EndpointSliceStore, SERVICE_NAME_LABEL};
use tokio::{
    net::TcpListener,
    time::{sleep, timeout},
};
use tokio_util::sync::CancellationToken;
use tower::ServiceExt;

use super::*;
use crate::{
    config::RouterConfig, gateway_api::GatewayApiConfig,
    routers::inference_pool::InferencePoolScope, server::http_client_builder,
};

fn generate_cert(cn: &str, serial: u32) -> CompiledTlsCertificate {
    let group = EcGroup::from_curve_name(Nid::X9_62_PRIME256V1).unwrap();
    let ec_key = EcKey::generate(&group).unwrap();
    let pkey = PKey::from_ec_key(ec_key).unwrap();

    let mut name = X509NameBuilder::new().unwrap();
    name.append_entry_by_text("CN", cn).unwrap();
    let name = name.build();

    let mut builder = X509Builder::new().unwrap();
    builder.set_version(2).unwrap();
    let serial_bn = BigNum::from_u32(serial).unwrap().to_asn1_integer().unwrap();
    builder.set_serial_number(&serial_bn).unwrap();
    builder.set_subject_name(&name).unwrap();
    builder.set_issuer_name(&name).unwrap();
    builder.set_pubkey(&pkey).unwrap();
    let not_before = Asn1Time::days_from_now(0).unwrap();
    let not_after = Asn1Time::days_from_now(7).unwrap();
    builder.set_not_before(&not_before).unwrap();
    builder.set_not_after(&not_after).unwrap();

    let mut san = SubjectAlternativeName::new();
    san.dns(cn);
    let ext = san.build(&builder.x509v3_context(None, None)).unwrap();
    builder.append_extension(ext).unwrap();

    builder.sign(&pkey, MessageDigest::sha256()).unwrap();
    let cert = builder.build();

    CompiledTlsCertificate::new(
        cert.to_pem().unwrap(),
        pkey.private_key_to_pem_pkcs8().unwrap(),
    )
}

#[test]
fn snapshot_to_listener_set_maps_http_multi_sni_https_and_fails_closed() {
    let gw = ObjectKey::new("default", "gw");
    let cert_api = generate_cert("api.example.com", 1);
    let cert_wild = generate_cert("*.example.com", 2);
    let cert_default = generate_cert("default.example.com", 3);
    let cert_bad = CompiledTlsCertificate::new(b"not a pem".to_vec(), b"not a key".to_vec());

    let api_sec = ObjectKey::new("default", "api-cert");
    let wild_sec = ObjectKey::new("default", "wild-cert");
    let def_sec = ObjectKey::new("default", "def-cert");
    let bad_sec = ObjectKey::new("default", "bad-cert");
    let missing_sec = ObjectKey::new("default", "missing-cert");

    let state = CompiledGatewayState {
        routes: RouteTable::new(vec![
            // Port 80: plain HTTP.
            CompiledListener::new(
                gw.clone(),
                "http".to_owned(),
                80,
                RouteListenerProtocol::Http,
                None,
                None,
                vec![],
            ),
            // Port 443: multiple HTTPS hostnames + default sharing one port.
            CompiledListener::new(
                gw.clone(),
                "https-api".to_owned(),
                443,
                RouteListenerProtocol::Https,
                Some("api.example.com".to_owned()),
                Some(ListenerTls {
                    certificate_refs: vec![api_sec.clone()],
                    client_validation: None,
                }),
                vec![],
            ),
            CompiledListener::new(
                gw.clone(),
                "https-wild".to_owned(),
                443,
                RouteListenerProtocol::Https,
                Some("*.example.com".to_owned()),
                Some(ListenerTls {
                    certificate_refs: vec![wild_sec.clone()],
                    client_validation: None,
                }),
                vec![],
            ),
            CompiledListener::new(
                gw.clone(),
                "https-default".to_owned(),
                443,
                RouteListenerProtocol::Https,
                None,
                Some(ListenerTls {
                    certificate_refs: vec![def_sec.clone()],
                    client_validation: None,
                }),
                vec![],
            ),
            // Port 443: a listener whose certificate does not cover its
            // hostname is skipped on its own; the port's other listeners stay.
            CompiledListener::new(
                gw.clone(),
                "https-mismatch".to_owned(),
                443,
                RouteListenerProtocol::Https,
                Some("other.test".to_owned()),
                Some(ListenerTls {
                    certificate_refs: vec![api_sec.clone()],
                    client_validation: None,
                }),
                vec![],
            ),
            // Port 8443: HTTPS with corrupt PEM -> omitted fail-closed (never plaintext).
            CompiledListener::new(
                gw.clone(),
                "https-bad".to_owned(),
                8443,
                RouteListenerProtocol::Https,
                Some("bad.example.com".to_owned()),
                Some(ListenerTls {
                    certificate_refs: vec![bad_sec.clone()],
                    client_validation: None,
                }),
                vec![],
            ),
            // Port 8444: HTTPS with missing Secret -> omitted fail-closed.
            CompiledListener::new(
                gw.clone(),
                "https-missing".to_owned(),
                8444,
                RouteListenerProtocol::Https,
                Some("missing.example.com".to_owned()),
                Some(ListenerTls {
                    certificate_refs: vec![missing_sec],
                    client_validation: None,
                }),
                vec![],
            ),
            // Port 9000: conflicting HTTP + HTTPS on same port -> omitted fail-closed.
            CompiledListener::new(
                gw.clone(),
                "conflict-http".to_owned(),
                9000,
                RouteListenerProtocol::Http,
                None,
                None,
                vec![],
            ),
            CompiledListener::new(
                gw,
                "conflict-https".to_owned(),
                9000,
                RouteListenerProtocol::Https,
                Some("api.example.com".to_owned()),
                Some(ListenerTls {
                    certificate_refs: vec![api_sec.clone()],
                    client_validation: None,
                }),
                vec![],
            ),
        ]),
        tls_certificates: BTreeMap::from([
            (api_sec, cert_api.clone()),
            (wild_sec, cert_wild.clone()),
            (def_sec, cert_default.clone()),
            (bad_sec, cert_bad),
        ]),
        ..Default::default()
    };

    let (cfg, bindings) = snapshot_to_listener_set(&state, IpAddr::V4(Ipv4Addr::LOCALHOST));
    assert_eq!(cfg.bind_ip, IpAddr::V4(Ipv4Addr::LOCALHOST));
    assert_eq!(bindings.len(), 2);

    assert_eq!(bindings[0].port, 80);
    assert_eq!(bindings[0].protocol, ListenerProtocol::Http);

    assert_eq!(bindings[1].port, 443);
    match &bindings[1].protocol {
        ListenerProtocol::Https(sni) => {
            assert_eq!(sni.certificates.len(), 2);
            assert_eq!(
                sni.certificates["api.example.com"].cert_pem,
                cert_api.cert_pem
            );
            assert_eq!(
                sni.certificates["*.example.com"].cert_pem,
                cert_wild.cert_pem
            );
            assert_eq!(
                sni.default.as_ref().unwrap().cert_pem,
                cert_default.cert_pem
            );
        }
        ListenerProtocol::Http => panic!("port 443 must remain HTTPS"),
    }

    // Empty snapshot produces zero bindings (triggers port removal drain).
    assert!(snapshot_to_listener_bindings(&CompiledGatewayState::default()).is_empty());
}

#[test]
fn snapshot_to_inference_pool_targets_maps_valid_pools_and_skips_invalid() {
    let mut state = CompiledGatewayState::default();
    let http_key = ObjectKey::new("ml", "llama-http");
    let grpc_key = ObjectKey::new("ml", "qwen-grpc");
    let empty_sel_key = ObjectKey::new("ml", "invalid-empty");

    state.inference_pools.insert(
        http_key.clone(),
        CompiledInferencePool {
            key: http_key,
            selector: LabelSelector {
                match_labels: Some(BTreeMap::from([("app".to_owned(), "llama".to_owned())])),
                ..Default::default()
            },
            target_ports: vec![8000, 8000, 8001],
            app_protocol: AppProtocol::Http,
            referenced_by: BTreeSet::new(),
        },
    );
    state.inference_pools.insert(
        grpc_key.clone(),
        CompiledInferencePool {
            key: grpc_key,
            selector: LabelSelector {
                match_labels: Some(BTreeMap::from([("app".to_owned(), "qwen".to_owned())])),
                ..Default::default()
            },
            target_ports: vec![9000],
            app_protocol: AppProtocol::H2c,
            referenced_by: BTreeSet::new(),
        },
    );
    state.inference_pools.insert(
        empty_sel_key.clone(),
        CompiledInferencePool {
            key: empty_sel_key,
            selector: LabelSelector::default(),
            target_ports: vec![8000],
            app_protocol: AppProtocol::Http,
            referenced_by: BTreeSet::new(),
        },
    );

    let targets = snapshot_to_inference_pool_targets(&state);
    assert_eq!(targets.len(), 2);
    assert_eq!(targets[0].key().to_string(), "ml/llama-http");
    assert_eq!(targets[0].target_ports(), &[8000, 8001]);
    assert_eq!(targets[0].connection_mode(), ConnectionMode::Http);

    assert_eq!(targets[1].key().to_string(), "ml/qwen-grpc");
    assert_eq!(targets[1].target_ports(), &[9000]);
    assert_eq!(targets[1].connection_mode(), ConnectionMode::Grpc);
}

async fn spawn_mock_upstream(app: Router) -> SocketAddr {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    #[expect(
        clippy::disallowed_methods,
        reason = "mock upstream server lives for the duration of the unit test"
    )]
    tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });
    addr
}

#[tokio::test]
async fn in_process_runtime_binds_ephemeral_listener_serves_service_and_pool_and_shuts_down() {
    let upstream_addr = spawn_mock_upstream(Router::new().route(
        "/svc/echo",
        post(|body: Bytes| async move { (StatusCode::CREATED, body) }),
    ))
    .await;

    let inference_router = Router::new().route(
        "/v1/completions",
        get(
            |Extension(scope): Extension<Arc<InferencePoolScope>>| async move {
                format!("pool:{}", scope.key())
            },
        ),
    );

    let store = Arc::new(EndpointSliceStore::new());
    store.replace_all(&[EndpointSlice {
        address_type: "IPv4".to_owned(),
        endpoints: vec![Endpoint {
            addresses: vec![upstream_addr.ip().to_string()],
            conditions: Some(EndpointConditions {
                ready: Some(true),
                serving: Some(true),
                terminating: Some(false),
            }),
            ..Default::default()
        }],
        ports: Some(vec![EndpointPort {
            port: Some(i32::from(upstream_addr.port())),
            protocol: Some("TCP".to_owned()),
            ..Default::default()
        }]),
        metadata: ObjectMeta {
            namespace: Some("default".to_owned()),
            name: Some("echo-slice".to_owned()),
            labels: Some(BTreeMap::from([(
                SERVICE_NAME_LABEL.to_owned(),
                "echo-svc".to_owned(),
            )])),
            ..Default::default()
        },
    }]);

    let (publisher, snapshot) = snapshot_channel();
    let shutdown = CancellationToken::new();
    let options = GatewayApiRuntimeOptions {
        listener_config: ListenerSetConfig {
            bind_ip: IpAddr::V4(Ipv4Addr::LOCALHOST),
            graceful_shutdown_timeout: Duration::from_secs(2),
            ..ListenerSetConfig::default()
        },
        ..GatewayApiRuntimeOptions::default()
    };

    let service_ports = Arc::new(ServicePortStore::new());
    service_ports.upsert(
        "default",
        "echo-svc",
        vec![ServicePort {
            port: upstream_addr.port(),
            name: None,
        }],
    );

    let runtime = GatewayApiRuntime::start_with_snapshot(
        snapshot,
        store,
        service_ports,
        Some(inference_router),
        options,
        shutdown,
    )
    .unwrap();
    assert!(runtime.is_ready());
    let mut targets_rx = runtime.pool_targets();

    let gw = ObjectKey::new("default", "gw");
    let svc_entry = RouteEntry {
        rule: Arc::new(CompiledRule {
            route: ObjectKey::new("default", "svc-route"),
            route_created: None,
            rule_index: 0,
            rule_name: None,
            filters: vec![],
            backends: WeightedBackends::new(vec![WeightedBackend {
                weight: 1,
                target: Some(BackendTarget::Service {
                    namespace: "default".to_owned(),
                    name: "echo-svc".to_owned(),
                    port: upstream_addr.port(),
                    filters: Arc::from([]),
                }),
            }]),
            timeouts: RouteTimeouts::default(),
            retry: None,
        }),
        match_index: 0,
        matcher: RequestMatcher {
            path: PathMatcher::Prefix("/svc".to_owned()),
            headers: vec![],
            query_params: vec![],
            method: None,
        },
        hostnames: vec![],
    };
    let pool_entry = RouteEntry {
        rule: Arc::new(CompiledRule {
            route: ObjectKey::new("default", "pool-route"),
            route_created: None,
            rule_index: 0,
            rule_name: None,
            filters: vec![],
            backends: WeightedBackends::new(vec![WeightedBackend {
                weight: 1,
                target: Some(BackendTarget::InferencePool {
                    namespace: "ml".to_owned(),
                    name: "llama-pool".to_owned(),
                    app_protocol: AppProtocol::Http,
                    filters: Arc::from([]),
                }),
            }]),
            timeouts: RouteTimeouts::default(),
            retry: None,
        }),
        match_index: 0,
        matcher: RequestMatcher {
            path: PathMatcher::Prefix("/v1/completions".to_owned()),
            headers: vec![],
            query_params: vec![],
            method: None,
        },
        hostnames: vec![],
    };

    let pool_key = ObjectKey::new("ml", "llama-pool");
    let state = CompiledGatewayState {
        routes: RouteTable::new(vec![CompiledListener::new(
            gw.clone(),
            "http".to_owned(),
            0,
            RouteListenerProtocol::Http,
            None,
            None,
            vec![svc_entry, pool_entry],
        )]),
        gateways: vec![CompiledGateway {
            key: gw,
            backend_client_certificate: None,
            backend_client_certificate_error: None,
        }],
        inference_pools: BTreeMap::from([(
            pool_key.clone(),
            CompiledInferencePool {
                key: pool_key,
                selector: LabelSelector {
                    match_labels: Some(BTreeMap::from([("app".to_owned(), "llama".to_owned())])),
                    ..Default::default()
                },
                target_ports: vec![8000],
                app_protocol: AppProtocol::Http,
                referenced_by: BTreeSet::new(),
            },
        )]),
        ..Default::default()
    };

    publisher.publish(state);

    // Wait for reconciler to bind ephemeral port 0 and publish InferencePoolTarget.
    timeout(Duration::from_secs(3), targets_rx.changed())
        .await
        .expect("timed out waiting for pool targets update")
        .unwrap();
    assert_eq!(targets_rx.borrow().len(), 1);
    assert_eq!(targets_rx.borrow()[0].key().to_string(), "ml/llama-pool");

    let bound_addr = {
        let mut found = None;
        for _ in 0..50 {
            if let Some(addr) = runtime.active_addr(0).await {
                found = Some(addr);
                break;
            }
            sleep(Duration::from_millis(20)).await;
        }
        found.expect("ephemeral listener was not bound")
    };

    let client = http_client_builder()
        .timeout(Duration::from_secs(3))
        .build()
        .unwrap();

    // 1. Verbatim Service proxy route.
    let raw = Bytes::from_static(&[0xDE, 0xAD, 0xBE, 0xEF]);
    let svc_resp = client
        .post(format!("http://{bound_addr}/svc/echo"))
        .body(raw.clone())
        .send()
        .await
        .unwrap();
    assert_eq!(svc_resp.status(), StatusCode::CREATED);
    assert_eq!(svc_resp.bytes().await.unwrap(), raw);

    // 2. InferencePool route carrying Extension(InferencePoolKey).
    let pool_resp = client
        .get(format!("http://{bound_addr}/v1/completions"))
        .send()
        .await
        .unwrap();
    assert_eq!(pool_resp.status(), StatusCode::OK);
    assert_eq!(pool_resp.text().await.unwrap(), "pool:ml/llama-pool");

    // 3. Clean graceful shutdown closes the bound listener.
    runtime.shutdown().await;
    assert!(client
        .get(format!("http://{bound_addr}/v1/completions"))
        .send()
        .await
        .is_err());
}

#[test]
fn runtime_options_from_router_config_and_gateway_port_filtering() {
    let router_config = RouterConfig {
        port: 30000,
        admin_port: Some(30001),
        health_check_port: Some(30002),
        gateway_api: GatewayApiConfig {
            enabled: true,
            gateway_name: Some("prod/inference-gw".to_owned()),
            gateway_class_name: "smg-prod".to_owned(),
            controller_name: "smg.ai/gateway-controller".to_owned(),
            watch_secrets: true,
            watch_backend_tls: true,
            lease_name: None,
            gateway_addresses: vec!["10.20.30.40".to_owned(), "gw.example.com".to_owned()],
            endpoint_picker: Some("prod/smg-router:30000".to_owned()),
        },
        ..RouterConfig::default()
    };

    let options = GatewayApiRuntimeOptions::from_router_config(
        &router_config,
        IpAddr::V4(Ipv4Addr::LOCALHOST),
        Duration::from_secs(15),
        [29000, 39527],
    )
    .unwrap();
    assert_eq!(options.namespace.as_deref(), Some("prod"));
    assert_eq!(options.gateway_name.as_deref(), Some("inference-gw"));
    assert_eq!(
        options.target_gateway,
        Some(ObjectKey::new("prod", "inference-gw"))
    );
    assert_eq!(
        options.lease_name.as_deref(),
        Some("smg-gateway-prod.inference-gw")
    );
    assert_eq!(options.lease_namespace.as_deref(), Some("prod"));
    assert!(options.watch_secrets);
    assert!(options.watch_backend_tls);
    let expected_addresses = vec![
        GatewayStatusAddress {
            type_: Some("IPAddress".to_owned()),
            value: "10.20.30.40".to_owned(),
        },
        GatewayStatusAddress {
            type_: Some("Hostname".to_owned()),
            value: "gw.example.com".to_owned(),
        },
    ];
    assert_eq!(options.gateway_addresses, expected_addresses);
    let expected_picker = Some(SelfEndpointPicker {
        name: "smg-router".to_owned(),
        namespace: Some("prod".to_owned()),
        port: Some(30000),
    });
    assert_eq!(options.self_endpoint_picker, expected_picker);
    let controller_cfg = options.controller_config();
    assert_eq!(
        controller_cfg.compiler.gateway_addresses,
        expected_addresses
    );
    assert_eq!(
        controller_cfg.compiler.self_endpoint_picker,
        expected_picker
    );
    assert_eq!(
        controller_cfg.gateway,
        Some(ObjectKey::new("prod", "inference-gw"))
    );
    assert_eq!(
        options.reserved_ports,
        BTreeSet::from([29000, 30000, 30001, 30002, 39527])
    );

    // Filtering restricts bindings to target_gateway, excludes reserved static ports,
    // and deduplicates case/trailing-dot equivalent SNI hostnames without failing the port.
    let target_gw = ObjectKey::new("prod", "inference-gw");
    let other_gw = ObjectKey::new("prod", "other-gw");
    let cert = generate_cert("api.example.com", 42);
    let cert_key = ObjectKey::new("prod", "api-cert");
    let state = CompiledGatewayState {
        routes: RouteTable::new(vec![
            CompiledListener::new(
                target_gw.clone(),
                "reserved-admin".to_owned(),
                30001,
                RouteListenerProtocol::Http,
                None,
                None,
                vec![],
            ),
            CompiledListener::new(
                other_gw,
                "other-gw-http".to_owned(),
                8080,
                RouteListenerProtocol::Http,
                None,
                None,
                vec![],
            ),
            CompiledListener::new(
                target_gw.clone(),
                "https-upper".to_owned(),
                8443,
                RouteListenerProtocol::Https,
                Some("API.Example.COM.".to_owned()),
                Some(ListenerTls {
                    certificate_refs: vec![cert_key.clone()],
                    client_validation: None,
                }),
                vec![],
            ),
            CompiledListener::new(
                target_gw,
                "https-lower".to_owned(),
                8443,
                RouteListenerProtocol::Https,
                Some("api.example.com".to_owned()),
                Some(ListenerTls {
                    certificate_refs: vec![cert_key.clone()],
                    client_validation: None,
                }),
                vec![],
            ),
        ]),
        tls_certificates: BTreeMap::from([(cert_key, cert)]),
        ..Default::default()
    };

    let bindings = snapshot_to_listener_bindings_filtered(
        &state,
        options.target_gateway.as_ref(),
        &options.reserved_ports,
    );
    assert_eq!(bindings.len(), 1);
    assert_eq!(bindings[0].port, 8443);
    match &bindings[0].protocol {
        ListenerProtocol::Https(sni) => {
            assert_eq!(sni.certificates.len(), 1);
            assert!(sni.certificates.contains_key("api.example.com"));
        }
        ListenerProtocol::Http => panic!("expected HTTPS binding on 8443"),
    }
}

#[test]
fn scoped_snapshot_never_matches_another_gateways_listener_on_a_shared_port() {
    let target = ObjectKey::new("prod", "public");
    let other = ObjectKey::new("prod", "internal");
    let entry = |route: &str| RouteEntry {
        rule: Arc::new(CompiledRule {
            route: ObjectKey::new("prod", route),
            route_created: None,
            rule_index: 0,
            rule_name: None,
            filters: vec![],
            backends: WeightedBackends::new(vec![]),
            timeouts: RouteTimeouts::default(),
            retry: None,
        }),
        match_index: 0,
        matcher: RequestMatcher {
            path: PathMatcher::Prefix("/".to_owned()),
            headers: vec![],
            query_params: vec![],
            method: None,
        },
        hostnames: vec![],
    };
    let state = CompiledGatewayState {
        routes: RouteTable::new(vec![
            CompiledListener::new(
                target.clone(),
                "http".to_owned(),
                8080,
                RouteListenerProtocol::Http,
                None,
                None,
                vec![entry("public-route")],
            ),
            CompiledListener::new(
                other.clone(),
                "admin".to_owned(),
                8080,
                RouteListenerProtocol::Https,
                Some("admin.internal".to_owned()),
                None,
                vec![entry("internal-route")],
            ),
        ]),
        ..Default::default()
    };
    let headers = HeaderMap::new();
    let method = Method::GET;

    // Unscoped, the more specific listener of the other Gateway wins.
    let unscoped = state
        .match_request(8080, "admin.internal", &method, "/", None, &headers)
        .unwrap();
    assert_eq!(unscoped.listener.gateway, other);

    let scoped = scope_snapshot_to_gateway(&state, Some(&target));
    assert!(scoped
        .routes
        .listeners()
        .iter()
        .all(|l| l.gateway == target));
    let matched = scoped
        .match_request(8080, "admin.internal", &method, "/", None, &headers)
        .unwrap();
    assert_eq!(matched.listener.gateway, target);
    assert_eq!(
        matched.entry.rule.route,
        ObjectKey::new("prod", "public-route")
    );

    // Without a target Gateway, mixed HTTP + HTTPS on port 8080 fails closed.
    assert!(scope_snapshot_to_gateway(&state, None)
        .routes
        .listeners()
        .is_empty());
}

#[test]
fn failed_https_listener_is_excluded_from_dispatcher_route_table() {
    let gw = ObjectKey::new("prod", "gw");
    let wild_cert = generate_cert("*.example.com", 71);
    let wrong_cert = generate_cert("other.test", 72);
    let wild_sec = ObjectKey::new("prod", "wild-cert");
    let wrong_sec = ObjectKey::new("prod", "wrong-cert");
    let missing_sec = ObjectKey::new("prod", "missing-cert");

    let entry = |route: &str| RouteEntry {
        rule: Arc::new(CompiledRule {
            route: ObjectKey::new("prod", route),
            route_created: None,
            rule_index: 0,
            rule_name: None,
            filters: vec![],
            backends: WeightedBackends::new(vec![]),
            timeouts: RouteTimeouts::default(),
            retry: None,
        }),
        match_index: 0,
        matcher: RequestMatcher {
            path: PathMatcher::Prefix("/".to_owned()),
            headers: vec![],
            query_params: vec![],
            method: None,
        },
        hostnames: vec![],
    };

    let state = CompiledGatewayState {
        routes: RouteTable::new(vec![
            CompiledListener::new(
                gw.clone(),
                "https-wild".to_owned(),
                443,
                RouteListenerProtocol::Https,
                Some("*.example.com".to_owned()),
                Some(ListenerTls {
                    certificate_refs: vec![wild_sec.clone()],
                    client_validation: None,
                }),
                vec![entry("wildcard-route")],
            ),
            CompiledListener::new(
                gw.clone(),
                "https-admin-mismatched".to_owned(),
                443,
                RouteListenerProtocol::Https,
                Some("admin.example.com".to_owned()),
                Some(ListenerTls {
                    certificate_refs: vec![wrong_sec.clone()],
                    client_validation: None,
                }),
                vec![entry("admin-mismatched-route")],
            ),
            CompiledListener::new(
                gw.clone(),
                "https-secret-missing".to_owned(),
                443,
                RouteListenerProtocol::Https,
                Some("secret.example.com".to_owned()),
                Some(ListenerTls {
                    certificate_refs: vec![missing_sec],
                    client_validation: None,
                }),
                vec![entry("secret-missing-route")],
            ),
            CompiledListener::new(
                gw.clone(),
                "reserved-admin".to_owned(),
                30001,
                RouteListenerProtocol::Http,
                None,
                None,
                vec![entry("reserved-route")],
            ),
        ]),
        tls_certificates: BTreeMap::from([(wild_sec, wild_cert), (wrong_sec, wrong_cert)]),
        ..Default::default()
    };

    let reserved = BTreeSet::from([30001]);
    let (bindings, scoped) = plan_listeners(&state, Some(&gw), &reserved);
    assert_eq!(bindings.len(), 1);
    assert_eq!(bindings[0].port, 443);
    assert_eq!(scoped.routes.listeners().len(), 1);
    assert_eq!(scoped.routes.listeners()[0].name, "https-wild");

    let headers = HeaderMap::new();
    let method = Method::GET;
    // Requests to failed-cert hostnames fall back to the accepted wildcard
    // listener and never match the rejected listener's routes.
    for host in ["admin.example.com", "secret.example.com"] {
        let matched = scoped
            .match_request(443, host, &method, "/", None, &headers)
            .unwrap();
        assert_eq!(matched.listener.name, "https-wild");
        assert_eq!(
            matched.entry.rule.route,
            ObjectKey::new("prod", "wildcard-route")
        );
    }
    assert!(scoped
        .match_request(30001, "any.example.com", &method, "/", None, &headers)
        .is_none());
}

#[test]
fn service_ports_of_maps_named_and_unnamed_ports() {
    let service = Service {
        metadata: ObjectMeta {
            namespace: Some("default".to_owned()),
            name: Some("multi".to_owned()),
            ..Default::default()
        },
        spec: Some(ServiceSpec {
            ports: Some(vec![
                K8sServicePort {
                    name: Some("http".to_owned()),
                    port: 80,
                    ..Default::default()
                },
                K8sServicePort {
                    name: Some(String::new()),
                    port: 9090,
                    ..Default::default()
                },
                K8sServicePort {
                    port: 70000,
                    ..Default::default()
                },
            ]),
            ..Default::default()
        }),
        ..Default::default()
    };
    let (namespace, name, ports) = service_ports_of(&service).unwrap();
    assert_eq!((namespace.as_str(), name.as_str()), ("default", "multi"));
    assert_eq!(
        ports,
        vec![
            ServicePort {
                port: 80,
                name: Some("http".to_owned()),
            },
            ServicePort {
                port: 9090,
                name: None,
            },
        ]
    );
    assert!(service_ports_of(&Service::default()).is_none());
}

#[test]
fn bind_retry_backs_off_exponentially_and_only_for_bind_failures() {
    assert_eq!(next_bind_retry_delay(None), BIND_RETRY_MIN);
    assert_eq!(
        next_bind_retry_delay(Some(BIND_RETRY_MIN)),
        BIND_RETRY_MIN * 2
    );
    assert_eq!(next_bind_retry_delay(Some(BIND_RETRY_MAX)), BIND_RETRY_MAX);

    assert!(is_retryable_listener_error(&ListenerError::BindErrors(
        vec![]
    )));
    assert!(!is_retryable_listener_error(&ListenerError::DuplicatePort(
        80
    )));
}

#[tokio::test]
async fn reconciler_retries_a_port_that_failed_to_bind() {
    // Hold a port so the first bind fails, then release it.
    let blocker = StdTcpListener::bind("127.0.0.1:0").unwrap();
    let port = blocker.local_addr().unwrap().port();

    let (publisher, snapshot) = snapshot_channel();
    let gw = ObjectKey::new("default", "gw");
    publisher.publish(CompiledGatewayState {
        routes: RouteTable::new(vec![CompiledListener::new(
            gw,
            "http".to_owned(),
            port,
            RouteListenerProtocol::Http,
            None,
            None,
            vec![],
        )]),
        ..Default::default()
    });
    let store = Arc::new(EndpointSliceStore::new());
    store.replace_all(&[]);
    let runtime = GatewayApiRuntime::start_with_snapshot(
        snapshot,
        store,
        Arc::new(ServicePortStore::new()),
        None,
        GatewayApiRuntimeOptions {
            listener_config: ListenerSetConfig {
                bind_ip: IpAddr::V4(Ipv4Addr::LOCALHOST),
                graceful_shutdown_timeout: Duration::from_secs(1),
                ..ListenerSetConfig::default()
            },
            ..GatewayApiRuntimeOptions::default()
        },
        CancellationToken::new(),
    )
    .unwrap();

    let initial_scoped_version = runtime.scoped_snapshot_version();
    sleep(Duration::from_millis(200)).await;
    assert!(runtime.active_addr(port).await.is_none());
    drop(blocker);

    let bound = timeout(Duration::from_secs(5), async {
        loop {
            if let Some(addr) = runtime.active_addr(port).await {
                return addr;
            }
            sleep(Duration::from_millis(50)).await;
        }
    })
    .await
    .expect("listener was never rebound after the port was released");
    assert_eq!(bound.port(), port);
    assert_eq!(
        runtime.scoped_snapshot_version(),
        initial_scoped_version,
        "bind retries must not republish unchanged snapshots and churn TLS client pools"
    );
    runtime.shutdown().await;
}

#[tokio::test]
async fn runtime_dispatcher_isolates_target_gateway_and_fails_closed_on_inference_pool() {
    let public_upstream =
        spawn_mock_upstream(Router::new().route("/check", get(|| async { "public-svc" }))).await;
    let internal_upstream =
        spawn_mock_upstream(Router::new().route("/check", get(|| async { "internal-secret" })))
            .await;

    let store = Arc::new(EndpointSliceStore::new());
    let slice_for = |name: &str, addr: SocketAddr| EndpointSlice {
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
            port: Some(i32::from(addr.port())),
            protocol: Some("TCP".to_owned()),
            ..Default::default()
        }]),
        metadata: ObjectMeta {
            namespace: Some("prod".to_owned()),
            name: Some(format!("{name}-slice")),
            labels: Some(BTreeMap::from([(
                SERVICE_NAME_LABEL.to_owned(),
                name.to_owned(),
            )])),
            ..Default::default()
        },
    };
    store.replace_all(&[
        slice_for("public-svc", public_upstream),
        slice_for("internal-svc", internal_upstream),
    ]);

    let target_gw = ObjectKey::new("prod", "gw-public");
    let other_gw = ObjectKey::new("prod", "gw-internal");
    let svc_entry = |route: &str, path: &str, svc: &str, port: u16| RouteEntry {
        rule: Arc::new(CompiledRule {
            route: ObjectKey::new("prod", route),
            route_created: None,
            rule_index: 0,
            rule_name: None,
            filters: vec![],
            backends: WeightedBackends::new(vec![WeightedBackend {
                weight: 1,
                target: Some(BackendTarget::Service {
                    namespace: "prod".to_owned(),
                    name: svc.to_owned(),
                    port,
                    filters: Arc::from([]),
                }),
            }]),
            timeouts: RouteTimeouts::default(),
            retry: None,
        }),
        match_index: 0,
        matcher: RequestMatcher {
            path: PathMatcher::Prefix(path.to_owned()),
            headers: vec![],
            query_params: vec![],
            method: None,
        },
        hostnames: vec![],
    };
    let pool_entry = RouteEntry {
        rule: Arc::new(CompiledRule {
            route: ObjectKey::new("prod", "pool-route"),
            route_created: None,
            rule_index: 0,
            rule_name: None,
            filters: vec![],
            backends: WeightedBackends::new(vec![WeightedBackend {
                weight: 1,
                target: Some(BackendTarget::InferencePool {
                    namespace: "prod".to_owned(),
                    name: "llama-pool".to_owned(),
                    app_protocol: AppProtocol::Http,
                    filters: Arc::from([]),
                }),
            }]),
            timeouts: RouteTimeouts::default(),
            retry: None,
        }),
        match_index: 0,
        matcher: RequestMatcher {
            path: PathMatcher::Prefix("/pool".to_owned()),
            headers: vec![],
            query_params: vec![],
            method: None,
        },
        hostnames: vec![],
    };

    let (publisher, snapshot) = snapshot_channel();
    publisher.publish(CompiledGatewayState {
        routes: RouteTable::new(vec![
            CompiledListener::new(
                target_gw.clone(),
                "http".to_owned(),
                0,
                RouteListenerProtocol::Http,
                None,
                None,
                vec![
                    svc_entry("pub-route", "/check", "public-svc", public_upstream.port()),
                    pool_entry,
                ],
            ),
            CompiledListener::new(
                other_gw,
                "https-admin".to_owned(),
                0,
                RouteListenerProtocol::Https,
                Some("admin.internal".to_owned()),
                None,
                vec![svc_entry(
                    "int-route",
                    "/check",
                    "internal-svc",
                    internal_upstream.port(),
                )],
            ),
        ]),
        ..Default::default()
    });

    let service_ports = Arc::new(ServicePortStore::new());
    service_ports.upsert(
        "prod",
        "public-svc",
        vec![ServicePort {
            port: public_upstream.port(),
            name: None,
        }],
    );
    service_ports.upsert(
        "prod",
        "internal-svc",
        vec![ServicePort {
            port: internal_upstream.port(),
            name: None,
        }],
    );

    let runtime = GatewayApiRuntime::start_with_snapshot(
        snapshot,
        store,
        service_ports,
        None,
        GatewayApiRuntimeOptions {
            target_gateway: Some(target_gw),
            listener_config: ListenerSetConfig {
                bind_ip: IpAddr::V4(Ipv4Addr::LOCALHOST),
                graceful_shutdown_timeout: Duration::from_secs(1),
                ..ListenerSetConfig::default()
            },
            ..GatewayApiRuntimeOptions::default()
        },
        CancellationToken::new(),
    )
    .unwrap();

    let bound = timeout(Duration::from_secs(3), async {
        loop {
            if let Some(addr) = runtime.active_addr(0).await {
                return addr;
            }
            sleep(Duration::from_millis(20)).await;
        }
    })
    .await
    .expect("ephemeral listener did not bind");

    let client = http_client_builder()
        .timeout(Duration::from_secs(3))
        .build()
        .unwrap();

    // 1. Even with Host: admin.internal, the other Gateway's HTTPS listener on
    // the shared port is never matched over this Gateway's HTTP socket.
    let resp = client
        .get(format!("http://{bound}/check"))
        .header(HOST, "admin.internal")
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    assert_eq!(resp.text().await.unwrap(), "public-svc");

    // 2. Without a pool-scoped inference router, InferencePool fails closed (503).
    let pool_resp = client
        .get(format!("http://{bound}/pool"))
        .send()
        .await
        .unwrap();
    assert_eq!(pool_resp.status(), StatusCode::SERVICE_UNAVAILABLE);

    runtime.shutdown().await;
}

#[tokio::test]
async fn dynamic_dispatch_router_enforces_socket_tls_against_listener_protocol() {
    let upstream =
        spawn_mock_upstream(Router::new().route("/secret", get(|| async { "ok" }))).await;
    let store = Arc::new(EndpointSliceStore::new());
    store.replace_all(&[EndpointSlice {
        address_type: "IPv4".to_owned(),
        endpoints: vec![Endpoint {
            addresses: vec![upstream.ip().to_string()],
            conditions: Some(EndpointConditions {
                ready: Some(true),
                serving: Some(true),
                terminating: Some(false),
            }),
            ..Default::default()
        }],
        ports: Some(vec![EndpointPort {
            port: Some(i32::from(upstream.port())),
            protocol: Some("TCP".to_owned()),
            ..Default::default()
        }]),
        metadata: ObjectMeta {
            namespace: Some("prod".to_owned()),
            name: Some("svc-slice".to_owned()),
            labels: Some(BTreeMap::from([(
                SERVICE_NAME_LABEL.to_owned(),
                "svc".to_owned(),
            )])),
            ..Default::default()
        },
    }]);

    let gw = ObjectKey::new("prod", "gw");
    let entry = RouteEntry {
        rule: Arc::new(CompiledRule {
            route: ObjectKey::new("prod", "r"),
            route_created: None,
            rule_index: 0,
            rule_name: None,
            filters: vec![],
            backends: WeightedBackends::new(vec![WeightedBackend {
                weight: 1,
                target: Some(BackendTarget::Service {
                    namespace: "prod".to_owned(),
                    name: "svc".to_owned(),
                    port: upstream.port(),
                    filters: Arc::from([]),
                }),
            }]),
            timeouts: RouteTimeouts::default(),
            retry: None,
        }),
        match_index: 0,
        matcher: RequestMatcher {
            path: PathMatcher::Prefix("/secret".to_owned()),
            headers: vec![],
            query_params: vec![],
            method: None,
        },
        hostnames: vec![],
    };

    let (publisher, snapshot) = snapshot_channel();
    publisher.publish(CompiledGatewayState {
        routes: RouteTable::new(vec![
            CompiledListener::new(
                gw.clone(),
                "http".to_owned(),
                8080,
                RouteListenerProtocol::Http,
                None,
                None,
                vec![entry.clone()],
            ),
            CompiledListener::new(
                gw.clone(),
                "https".to_owned(),
                8443,
                RouteListenerProtocol::Https,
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
    });

    let proxy = ServiceProxy::new(ServiceProxyConfig::default()).unwrap();
    let dispatcher = Arc::new(GatewayApiDispatcher::new(
        snapshot,
        store,
        proxy,
        None,
        GatewayApiDispatcherConfig::default(),
    ));
    let router = build_dynamic_dispatch_router(dispatcher);

    let send = |port: u16, is_tls: bool| {
        let app = router.clone();
        async move {
            let mut req = Request::builder()
                .uri("/secret")
                .header(HOST, "api.example.com")
                .body(Body::empty())
                .unwrap();
            req.extensions_mut().insert(ListenerPort(port));
            req.extensions_mut().insert(ListenerSocketTls(is_tls));
            app.oneshot(req).await.unwrap().status()
        }
    };

    // Draining plaintext socket hitting a newly published HTTPS listener -> 421.
    assert_eq!(send(8443, false).await, StatusCode::MISDIRECTED_REQUEST);
    // Draining TLS socket hitting a newly published HTTP listener -> 421.
    assert_eq!(send(8080, true).await, StatusCode::MISDIRECTED_REQUEST);
    // Matching socket transports succeed.
    assert_eq!(send(8443, true).await, StatusCode::OK);
    assert_eq!(send(8080, false).await, StatusCode::OK);
}

#[tokio::test]
async fn inference_pool_router_enforces_post_only_exact_allow_list() {
    use axum::http::Method;

    use crate::routers::error::extract_error_code_from_response;

    let inner = Router::new()
        .route("/v1/chat/completions", post(|| async { StatusCode::OK }))
        .route("/v1/chat/completions", get(|| async { StatusCode::OK }))
        .route("/v1/models", get(|| async { StatusCode::OK }))
        .route("/v1/models", post(|| async { StatusCode::OK }))
        .route("/workers", post(|| async { StatusCode::OK }))
        .route("/generate", post(|| async { StatusCode::OK }));
    let guarded = inference_pool_router(inner);

    // Allowed POST exact paths reach inner router.
    for path in ["/v1/chat/completions", "/generate"] {
        let req = Request::builder()
            .method(Method::POST)
            .uri(path)
            .body(Body::empty())
            .unwrap();
        let resp = guarded.clone().oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK, "POST {path} should pass");
    }

    // Disallowed methods/paths fail closed with 404 route_not_available_for_inference_pool.
    for (method, path) in [
        (Method::GET, "/v1/chat/completions"),
        (Method::GET, "/v1/models"),
        (Method::POST, "/v1/models"),
        (Method::POST, "/workers"),
        (Method::GET, "/v1/responses/resp-1"),
        (Method::DELETE, "/v1/responses/resp-1"),
    ] {
        let req = Request::builder()
            .method(method.clone())
            .uri(path)
            .body(Body::empty())
            .unwrap();
        let resp = guarded.clone().oneshot(req).await.unwrap();
        assert_eq!(
            resp.status(),
            StatusCode::NOT_FOUND,
            "{method} {path} must fail closed"
        );
        assert_eq!(
            extract_error_code_from_response(&resp),
            "route_not_available_for_inference_pool"
        );
    }
}

#[tokio::test]
async fn inference_pool_integration_with_host_none_keeps_router_and_withholds_local_discovery() {
    let inner = Router::new().route("/v1/chat/completions", post(|| async { StatusCode::OK }));
    let (router, host) = unpack_inference_integration(Some(InferencePoolIntegration {
        data: inner,
        host: None,
    }));
    assert!(
        host.is_none(),
        "controller follower must withhold local InferencePool discovery host"
    );
    let router = router.expect("inference data-plane router stays wired when host is None");

    let allowed = Request::builder()
        .method(Method::POST)
        .uri("/v1/chat/completions")
        .body(Body::empty())
        .unwrap();
    assert_eq!(
        router.clone().oneshot(allowed).await.unwrap().status(),
        StatusCode::OK
    );

    let blocked = Request::builder()
        .method(Method::GET)
        .uri("/v1/models")
        .body(Body::empty())
        .unwrap();
    assert_eq!(
        router.oneshot(blocked).await.unwrap().status(),
        StatusCode::NOT_FOUND
    );
}

#[test]
fn plan_listeners_propagates_frontend_client_validation_and_fails_closed_on_conflict_or_bad_ca() {
    use smg_gateway_api::compiler::CompiledClientValidation;

    let gw = ObjectKey::new("default", "gw");
    let cert_a = generate_cert("a.example.com", 501);
    let cert_b = generate_cert("b.example.com", 502);
    let ca_cert = generate_cert("ca.example.com", 503);
    let ca_other = generate_cert("ca2.example.com", 504);

    let sec_a = ObjectKey::new("default", "sec-a");
    let sec_b = ObjectKey::new("default", "sec-b");
    let valid_ca = CompiledClientValidation::new(vec![ca_cert.cert_pem.clone()]);
    let other_ca = CompiledClientValidation::new(vec![ca_other.cert_pem.clone()]);
    let bad_ca = CompiledClientValidation::new(vec![b"not valid pem".to_vec()]);

    let state = CompiledGatewayState {
        routes: RouteTable::new(vec![
            // Port 443: two listeners sharing identical valid client_validation -> bound with it.
            CompiledListener::new(
                gw.clone(),
                "https-a".to_owned(),
                443,
                RouteListenerProtocol::Https,
                Some("a.example.com".to_owned()),
                Some(ListenerTls {
                    certificate_refs: vec![sec_a.clone()],
                    client_validation: Some(valid_ca.clone()),
                }),
                vec![],
            ),
            CompiledListener::new(
                gw.clone(),
                "https-b".to_owned(),
                443,
                RouteListenerProtocol::Https,
                Some("b.example.com".to_owned()),
                Some(ListenerTls {
                    certificate_refs: vec![sec_b.clone()],
                    client_validation: Some(valid_ca.clone()),
                }),
                vec![],
            ),
            // Port 8443: conflicting client_validation across listeners -> omitted fail-closed.
            CompiledListener::new(
                gw.clone(),
                "conflict-a".to_owned(),
                8443,
                RouteListenerProtocol::Https,
                Some("a.example.com".to_owned()),
                Some(ListenerTls {
                    certificate_refs: vec![sec_a.clone()],
                    client_validation: Some(valid_ca.clone()),
                }),
                vec![],
            ),
            CompiledListener::new(
                gw.clone(),
                "conflict-b".to_owned(),
                8443,
                RouteListenerProtocol::Https,
                Some("b.example.com".to_owned()),
                Some(ListenerTls {
                    certificate_refs: vec![sec_b.clone()],
                    client_validation: Some(other_ca),
                }),
                vec![],
            ),
            // Port 9443: invalid CA PEM -> omitted fail-closed.
            CompiledListener::new(
                gw.clone(),
                "bad-ca".to_owned(),
                9443,
                RouteListenerProtocol::Https,
                Some("a.example.com".to_owned()),
                Some(ListenerTls {
                    certificate_refs: vec![sec_a.clone()],
                    client_validation: Some(bad_ca),
                }),
                vec![],
            ),
            // Port 10443: duplicate hostname where first listener has None and
            // second asks for client_validation -> must fail closed (never
            // silently drop the stricter second listener via duplicate skip).
            CompiledListener::new(
                gw.clone(),
                "dup-open".to_owned(),
                10443,
                RouteListenerProtocol::Https,
                Some("a.example.com".to_owned()),
                Some(ListenerTls {
                    certificate_refs: vec![sec_a.clone()],
                    client_validation: None,
                }),
                vec![],
            ),
            CompiledListener::new(
                gw,
                "dup-mtls".to_owned(),
                10443,
                RouteListenerProtocol::Https,
                Some("a.example.com".to_owned()),
                Some(ListenerTls {
                    certificate_refs: vec![sec_a.clone()],
                    client_validation: Some(valid_ca.clone()),
                }),
                vec![],
            ),
        ]),
        tls_certificates: BTreeMap::from([(sec_a, cert_a), (sec_b, cert_b)]),
        ..Default::default()
    };

    let (bindings, scoped) = plan_listeners(&state, None, &BTreeSet::new());
    assert_eq!(bindings.len(), 1);
    assert_eq!(bindings[0].port, 443);
    match &bindings[0].protocol {
        ListenerProtocol::Https(sni) => {
            assert_eq!(sni.client_validation, Some(valid_ca));
            assert_eq!(sni.certificates.len(), 2);
        }
        ListenerProtocol::Http => panic!("expected HTTPS binding"),
    }
    assert_eq!(scoped.routes.listeners().len(), 2);
}
