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

    let targets = snapshot_to_inference_pool_targets(&state, None);
    assert_eq!(targets.len(), 2);
    assert_eq!(targets[0].key().to_string(), "ml/llama-http");
    assert_eq!(targets[0].target_ports(), &[8000, 8001]);
    assert_eq!(targets[0].connection_mode(), ConnectionMode::Http);
    assert_eq!(targets[0].transport(), &PoolTransport::Plaintext);

    assert_eq!(targets[1].key().to_string(), "ml/qwen-grpc");
    assert_eq!(targets[1].target_ports(), &[9000]);
    assert_eq!(targets[1].connection_mode(), ConnectionMode::Grpc);
    assert_eq!(targets[1].transport(), &PoolTransport::Plaintext);
}

#[test]
fn plan_inference_pools_resolves_tls_client_certs_invalid_and_section_scoped_fail_closed() {
    use smg_gateway_api::compiler::CompiledSubjectAltName;

    let gw_a = ObjectKey::new("ml", "gw-a");
    let gw_b = ObjectKey::new("ml", "gw-b");
    let gw_broken = ObjectKey::new("ml", "gw-broken");
    let cert_a_key = ObjectKey::new("ml", "client-a");
    let cert_b_key = ObjectKey::new("ml", "client-b");
    let cert_a = CompiledTlsCertificate::new(b"cert-a".to_vec(), b"key-a".to_vec());
    let cert_b = CompiledTlsCertificate::new(b"cert-b".to_vec(), b"key-b".to_vec());

    let make_pool = |name: &str, app_protocol: AppProtocol| CompiledInferencePool {
        key: ObjectKey::new("ml", name),
        selector: LabelSelector {
            match_labels: Some(BTreeMap::from([("app".to_owned(), name.to_owned())])),
            ..Default::default()
        },
        target_ports: vec![8000],
        app_protocol,
        referenced_by: BTreeSet::new(),
    };

    let base_tls = Arc::new(CompiledBackendTls::new(
        vec![b"ca-pem".to_vec()],
        false,
        "llama.ml.svc".to_owned(),
        vec![CompiledSubjectAltName::Uri(
            "spiffe://cluster.local/ns/ml/sa/llama".to_owned(),
        )],
        None,
    ));

    let mut state = CompiledGatewayState {
        gateways: vec![
            CompiledGateway {
                key: gw_a.clone(),
                backend_client_certificate: Some(cert_a_key.clone()),
                backend_client_certificate_error: None,
            },
            CompiledGateway {
                key: gw_b.clone(),
                backend_client_certificate: Some(cert_b_key.clone()),
                backend_client_certificate_error: None,
            },
            CompiledGateway {
                key: gw_broken.clone(),
                backend_client_certificate: None,
                backend_client_certificate_error: Some("missing client secret".to_owned()),
            },
        ],
        tls_certificates: BTreeMap::from([(cert_a_key, cert_a.clone()), (cert_b_key, cert_b)]),
        ..Default::default()
    };

    for (name, proto) in [
        ("plain", AppProtocol::Http),
        ("tls-ok", AppProtocol::Http),
        ("tls-err", AppProtocol::Http),
        ("tls-section-only", AppProtocol::Http),
        ("tls-section-and-whole", AppProtocol::Http),
        ("grpc-tls", AppProtocol::H2c),
    ] {
        state
            .inference_pools
            .insert(ObjectKey::new("ml", name), make_pool(name, proto));
    }

    // Valid pool-wide policy.
    state.backend_tls.insert(
        BackendTlsTargetKey::inference_pool("ml", "tls-ok", None),
        Ok(Arc::clone(&base_tls)),
    );
    // Invalid pool-wide policy.
    state.backend_tls.insert(
        BackendTlsTargetKey::inference_pool("ml", "tls-err", None),
        Err("unresolvable CA ConfigMap".to_owned()),
    );
    // Section-scoped policy only (must fail closed).
    state.backend_tls.insert(
        BackendTlsTargetKey::inference_pool("ml", "tls-section-only", Some("8000".to_owned())),
        Ok(Arc::clone(&base_tls)),
    );
    // Both whole-pool and section-scoped policy (must still fail closed).
    state.backend_tls.insert(
        BackendTlsTargetKey::inference_pool("ml", "tls-section-and-whole", None),
        Ok(Arc::clone(&base_tls)),
    );
    state.backend_tls.insert(
        BackendTlsTargetKey::inference_pool("ml", "tls-section-and-whole", Some("8000".to_owned())),
        Ok(Arc::clone(&base_tls)),
    );
    // Section-scoped policy targeting a Service with the same name as `plain`
    // must NOT affect the InferencePool.
    state.backend_tls.insert(
        BackendTlsTargetKey::service("ml", "plain", Some("8000".to_owned())),
        Ok(Arc::clone(&base_tls)),
    );
    // Valid policy on a gRPC pool.
    state.backend_tls.insert(
        BackendTlsTargetKey::inference_pool("ml", "grpc-tls", None),
        Ok(Arc::clone(&base_tls)),
    );

    let (targets, policies) = plan_inference_pools(&state, Some(&gw_a));
    let by_name: BTreeMap<String, &InferencePoolTarget> = targets
        .iter()
        .map(|t| (t.key().name().to_owned(), t))
        .collect();

    let expected_merged = base_tls.with_client_certificate(cert_a);
    let expected_worker_digest = to_worker_tls_policy(&expected_merged).digest();
    assert_eq!(by_name["plain"].transport(), &PoolTransport::Plaintext);
    assert_eq!(
        by_name["tls-ok"].transport(),
        &PoolTransport::Tls {
            digest: expected_worker_digest,
        }
    );
    assert_ne!(
        expected_worker_digest,
        to_worker_tls_policy(&base_tls).digest()
    );
    assert_eq!(by_name["tls-err"].transport(), &PoolTransport::Invalid);
    assert_eq!(
        by_name["tls-section-only"].transport(),
        &PoolTransport::Invalid
    );
    assert_eq!(
        by_name["tls-section-and-whole"].transport(),
        &PoolTransport::Invalid
    );
    assert_eq!(
        by_name["grpc-tls"].transport(),
        &PoolTransport::Tls {
            digest: expected_worker_digest,
        }
    );

    // Only the valid HTTP TLS pool appears in the process-local registry.
    assert_eq!(policies.len(), 1);
    let ok_policy = &policies[&InferencePoolKey::new("ml", "tls-ok").unwrap()];
    assert_eq!(ok_policy.ca_certificates, vec![b"ca-pem".to_vec()]);
    assert_eq!(ok_policy.sni_hostname.as_deref(), Some("llama.ml.svc"));
    assert_eq!(
        ok_policy.client_identity.as_deref(),
        Some(b"cert-a\nkey-a".as_slice())
    );

    // Gateway with broken clientCertificateRef fails closed on TLS pools while
    // leaving Plaintext pools unaffected.
    let (broken_targets, broken_policies) = plan_inference_pools(&state, Some(&gw_broken));
    let broken_by_name: BTreeMap<String, &InferencePoolTarget> = broken_targets
        .iter()
        .map(|t| (t.key().name().to_owned(), t))
        .collect();
    assert_eq!(
        broken_by_name["plain"].transport(),
        &PoolTransport::Plaintext
    );
    assert_eq!(
        broken_by_name["tls-ok"].transport(),
        &PoolTransport::Invalid
    );
    assert!(broken_policies.is_empty());

    // Without target_gateway, conflicting healthy Gateways (distinct client
    // certificates on gw_a vs gw_b, excluding gw_broken via referenced_by) must
    // fail closed on TLS pools.
    state
        .inference_pools
        .get_mut(&ObjectKey::new("ml", "tls-ok"))
        .unwrap()
        .referenced_by = BTreeSet::from([gw_a, gw_b]);
    let (ambiguous_targets, ambiguous_policies) = plan_inference_pools(&state, None);
    let ambiguous_by_name: BTreeMap<String, &InferencePoolTarget> = ambiguous_targets
        .iter()
        .map(|t| (t.key().name().to_owned(), t))
        .collect();
    assert_eq!(
        ambiguous_by_name["plain"].transport(),
        &PoolTransport::Plaintext
    );
    assert_eq!(
        ambiguous_by_name["tls-ok"].transport(),
        &PoolTransport::Invalid
    );
    assert!(ambiguous_policies.is_empty());
}

#[tokio::test]
async fn runtime_reconciler_populates_pool_backend_tls_before_pool_targets_and_rotates() {
    let gw = ObjectKey::new("ml", "gw");
    let pool_obj = ObjectKey::new("ml", "llama");
    let pool_key = InferencePoolKey::new("ml", "llama").unwrap();

    let state_with_ca = |ca: Option<&[u8]>, err: Option<&str>| {
        let mut state = CompiledGatewayState {
            gateways: vec![CompiledGateway {
                key: gw.clone(),
                backend_client_certificate: None,
                backend_client_certificate_error: None,
            }],
            inference_pools: BTreeMap::from([(
                pool_obj.clone(),
                CompiledInferencePool {
                    key: pool_obj.clone(),
                    selector: LabelSelector {
                        match_labels: Some(BTreeMap::from([(
                            "app".to_owned(),
                            "llama".to_owned(),
                        )])),
                        ..Default::default()
                    },
                    target_ports: vec![8000],
                    app_protocol: AppProtocol::Http,
                    referenced_by: BTreeSet::from([gw.clone()]),
                },
            )]),
            ..Default::default()
        };
        if let Some(reason) = err {
            state.backend_tls.insert(
                BackendTlsTargetKey::inference_pool("ml", "llama", None),
                Err(reason.to_owned()),
            );
        } else if let Some(ca_pem) = ca {
            state.backend_tls.insert(
                BackendTlsTargetKey::inference_pool("ml", "llama", None),
                Ok(Arc::new(CompiledBackendTls::new(
                    vec![ca_pem.to_vec()],
                    false,
                    "llama.ml.svc".to_owned(),
                    vec![],
                    None,
                ))),
            );
        }
        state
    };

    let (publisher, snapshot) = snapshot_channel();
    publisher.publish(state_with_ca(Some(b"ca-v1"), None));

    let registry = Arc::new(PoolBackendTlsRegistry::new());
    // Synchronously capture PoolBackendTlsRegistry at the exact moment
    // pool_targets is published (inside send_modify), so reversing
    // `pool_backend_tls.replace_snapshot` and `pool_targets_tx` fails
    // deterministically even on a single-threaded Tokio runtime.
    let observed = Arc::new(parking_lot::Mutex::new(Vec::<(
        PoolTransport,
        Option<Vec<Vec<u8>>>,
        bool,
    )>::new()));
    let observer = {
        let registry = Arc::clone(&registry);
        let pool_key = pool_key.clone();
        let observed = Arc::clone(&observed);
        Arc::new(move |targets: &[InferencePoolTarget]| {
            let transport = targets[0].transport().clone();
            let cas = registry.get(&pool_key).map(|p| p.ca_certificates.clone());
            let plaintext = registry.is_plaintext(&pool_key);
            observed.lock().push((transport, cas, plaintext));
        })
    };
    let runtime = GatewayApiRuntime::start_with_snapshot_observed(
        snapshot,
        Arc::new(EndpointSliceStore::new()),
        Arc::new(ServicePortStore::new()),
        None,
        GatewayApiRuntimeOptions {
            target_gateway: Some(gw.clone()),
            pool_backend_tls: Arc::clone(&registry),
            listener_config: ListenerSetConfig {
                bind_ip: IpAddr::V4(Ipv4Addr::LOCALHOST),
                graceful_shutdown_timeout: Duration::from_secs(1),
                ..ListenerSetConfig::default()
            },
            ..GatewayApiRuntimeOptions::default()
        },
        CancellationToken::new(),
        observer,
    )
    .unwrap();

    // 1. Initial policy is visible synchronously at initial target publication.
    let mut targets_rx = runtime.pool_targets();
    let v1_digest = match targets_rx.borrow()[0].transport() {
        PoolTransport::Tls { digest } => *digest,
        other => panic!("expected Tls transport, got {other:?}"),
    };
    {
        let log = observed.lock();
        assert_eq!(log.len(), 1);
        assert_eq!(log[0].0, PoolTransport::Tls { digest: v1_digest });
        assert_eq!(log[0].1, Some(vec![b"ca-v1".to_vec()]));
        assert!(!log[0].2);
    }

    // 2. CA rotation updates PoolBackendTlsRegistry BEFORE pool_targets fires.
    publisher.publish(state_with_ca(Some(b"ca-v2"), None));
    timeout(Duration::from_secs(3), targets_rx.changed())
        .await
        .expect("timed out waiting for rotated targets")
        .unwrap();
    let v2_digest = match targets_rx.borrow()[0].transport() {
        PoolTransport::Tls { digest } => *digest,
        other => panic!("expected rotated Tls transport, got {other:?}"),
    };
    assert_ne!(v1_digest, v2_digest);
    {
        let log = observed.lock();
        assert_eq!(log.len(), 2);
        assert_eq!(log[1].0, PoolTransport::Tls { digest: v2_digest });
        assert_eq!(
            log[1].1,
            Some(vec![b"ca-v2".to_vec()]),
            "registry must already hold ca-v2 at target publication boundary"
        );
        assert!(!log[1].2);
    }

    // 3. Invalid policy clears PoolBackendTlsRegistry and marks pool blocked
    //    BEFORE publishing Invalid targets.
    publisher.publish(state_with_ca(None, Some("broken CA")));
    timeout(Duration::from_secs(3), targets_rx.changed())
        .await
        .expect("timed out waiting for invalid targets")
        .unwrap();
    {
        let log = observed.lock();
        assert_eq!(log.len(), 3);
        assert_eq!(log[2].0, PoolTransport::Invalid);
        assert_eq!(
            log[2].1, None,
            "invalid policy must clear registry before publishing Invalid targets"
        );
        assert!(
            !log[2].2,
            "invalid policy must mark pool blocked (non-plaintext) before publishing targets"
        );
    }

    runtime.shutdown().await;
}

#[tokio::test]
async fn plaintext_inference_pool_worker_stops_probing_immediately_when_pool_switches_to_tls() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use axum::Json;
    use serde_json::json;
    use smg_worker::{
        connection::http_client::STALE_POOL_TLS_POLICY,
        inference_pool::{INFERENCE_POOL_DISCOVERY_PROVIDER, INFERENCE_POOL_LABEL},
        jobs::{WorkerJobAsker, WorkerRegistrationMode},
        labels::DISCOVERY_PROVIDER_LABEL,
        worker::WorkerSpec,
        workflow::WORKER_REGISTRATION_WORKFLOW,
    };
    use wfaas::{WorkflowEngine, WorkflowId, WorkflowStatus};

    use crate::{
        app_context::testing::app_context_for_tests,
        routers::common::snapshot::WorkerRegistry,
        workflow::{create_worker_registration_workflow, create_worker_workflow_data},
    };

    let hits = Arc::new(AtomicUsize::new(0));
    let hit_health = Arc::clone(&hits);
    let hit_server = Arc::clone(&hits);
    let hit_model = Arc::clone(&hits);
    let hit_models = Arc::clone(&hits);
    let plain_app = Router::new()
        .route(
            "/health",
            get(move || {
                hit_health.fetch_add(1, Ordering::SeqCst);
                async { "ok" }
            }),
        )
        .route(
            "/get_server_info",
            get(move || {
                hit_server.fetch_add(1, Ordering::SeqCst);
                async { Json(json!({ "model_path": "plain-pool-model", "version": "0.5" })) }
            }),
        )
        .route(
            "/get_model_info",
            get(move || {
                hit_model.fetch_add(1, Ordering::SeqCst);
                async { Json(json!({ "model_path": "plain-pool-model", "is_generation": true })) }
            }),
        )
        .route(
            "/v1/models",
            get(move || {
                hit_models.fetch_add(1, Ordering::SeqCst);
                async { Json(json!({ "data": [{ "id": "plain-pool-model" }] })) }
            }),
        );
    let addr = spawn_mock_upstream(plain_app).await;
    let http_url = format!("http://{addr}");

    let gw = ObjectKey::new("ml", "gw");
    let pool_obj = ObjectKey::new("ml", "plain-to-tls");
    let build_state = |tls_entry: Option<Result<Arc<CompiledBackendTls>, String>>| {
        let mut state = CompiledGatewayState {
            gateways: vec![CompiledGateway {
                key: gw.clone(),
                backend_client_certificate: None,
                backend_client_certificate_error: None,
            }],
            inference_pools: BTreeMap::from([(
                pool_obj.clone(),
                CompiledInferencePool {
                    key: pool_obj.clone(),
                    selector: LabelSelector {
                        match_labels: Some(BTreeMap::from([("app".to_owned(), "vllm".to_owned())])),
                        ..Default::default()
                    },
                    target_ports: vec![addr.port()],
                    app_protocol: AppProtocol::Http,
                    referenced_by: BTreeSet::from([gw.clone()]),
                },
            )]),
            ..Default::default()
        };
        if let Some(entry) = tls_entry {
            state.backend_tls.insert(
                BackendTlsTargetKey::inference_pool("ml", "plain-to-tls", None),
                entry,
            );
        }
        state
    };

    let mut router_cfg = RouterConfig {
        worker_startup_timeout_secs: 2,
        worker_startup_check_interval_secs: 1,
        ..RouterConfig::default()
    };
    router_cfg.health_check.timeout_secs = 2;
    let app_ctx = app_context_for_tests(router_cfg, Arc::new(WorkerRegistry::new()));

    let (publisher, snapshot) = snapshot_channel();
    publisher.publish(build_state(None));
    let runtime = GatewayApiRuntime::start_with_snapshot(
        snapshot,
        Arc::new(EndpointSliceStore::new()),
        Arc::new(ServicePortStore::new()),
        None,
        GatewayApiRuntimeOptions {
            target_gateway: Some(gw.clone()),
            pool_backend_tls: Arc::clone(&app_ctx.pool_backend_tls),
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
    let mut targets_rx = runtime.pool_targets();

    let register_plain = |ctx: Arc<crate::app_context::AppContext>, url: &str| {
        let url = url.to_owned();
        async move {
            let mut spec = WorkerSpec::new(&url);
            spec.api_key = Some("bearer-secret".to_owned());
            spec.max_connection_attempts = 1;
            spec.labels.insert(
                DISCOVERY_PROVIDER_LABEL.to_owned(),
                INFERENCE_POOL_DISCOVERY_PROVIDER.to_owned(),
            );
            spec.labels.insert(
                INFERENCE_POOL_LABEL.to_owned(),
                "ml/plain-to-tls".to_owned(),
            );
            let engine = WorkflowEngine::new();
            engine
                .register_workflow(create_worker_registration_workflow(&ctx.router_config))
                .unwrap();
            let data = create_worker_workflow_data(
                spec,
                WorkerRegistrationMode::Upsert,
                ctx,
                WorkerJobAsker::Discovery,
            );
            let id = engine
                .start_workflow(WorkflowId::new(WORKER_REGISTRATION_WORKFLOW), data)
                .await
                .unwrap();
            engine
                .wait_for_terminal_state(id, &url, Duration::from_secs(30))
                .await
                .unwrap()
                .status
        }
    };

    // 1. Plaintext pool registers and passes health check.
    assert_eq!(
        register_plain(Arc::clone(&app_ctx), &http_url).await,
        WorkflowStatus::Completed
    );
    let worker = app_ctx
        .worker_registry
        .get_by_url(&http_url)
        .expect("plaintext pool worker registered");
    worker
        .check_health_async()
        .await
        .expect("plaintext pool health check succeeds while pool is plaintext");
    let hits_before_tls = hits.load(Ordering::SeqCst);
    assert!(hits_before_tls > 0);

    // 2. Pool switches to TLS (backend still only speaks HTTP, so HTTPS
    //    registration would fail). The already-registered HTTP worker MUST stop
    //    probing immediately with 0 bearer-key hits, and queued plaintext
    //    registrations MUST fail closed with 0 hits.
    let ca_cert = generate_cert("vllm.ml.svc", 99);
    publisher.publish(build_state(Some(Ok(Arc::new(CompiledBackendTls::new(
        vec![ca_cert.cert_pem],
        false,
        "vllm.ml.svc".to_owned(),
        vec![],
        None,
    ))))));
    timeout(Duration::from_secs(3), targets_rx.changed())
        .await
        .expect("timed out waiting for TLS transition")
        .unwrap();

    let err = worker.check_health_async().await.expect_err(
        "existing plaintext worker must immediately fail closed when pool requires TLS",
    );
    assert!(
        err.to_string().contains(STALE_POOL_TLS_POLICY),
        "unexpected error: {err}"
    );
    assert_eq!(
        register_plain(Arc::clone(&app_ctx), &http_url).await,
        WorkflowStatus::Failed,
        "queued plaintext registration must fail closed once pool requires TLS"
    );
    assert_eq!(
        hits.load(Ordering::SeqCst),
        hits_before_tls,
        "zero plaintext probes may hit the backend after pool switches to TLS"
    );

    // 3. Invalid BackendTLSPolicy keeps the plaintext worker blocked with 0 hits.
    publisher.publish(build_state(Some(Err("broken CA".to_owned()))));
    timeout(Duration::from_secs(3), targets_rx.changed())
        .await
        .expect("timed out waiting for Invalid transition")
        .unwrap();
    let invalid_err = worker
        .check_health_async()
        .await
        .expect_err("invalid BackendTLSPolicy must keep plaintext worker blocked");
    assert!(
        invalid_err.to_string().contains(STALE_POOL_TLS_POLICY),
        "unexpected error: {invalid_err}"
    );
    assert_eq!(hits.load(Ordering::SeqCst), hits_before_tls);

    // 4. Removing the last HTTPRoute omits the pool from `inference_pools`
    //    while `backend_tls` still holds its policy. Plaintext must stay
    //    blocked fail-closed (never re-enabled by an absent registry entry).
    let mut unreferenced = CompiledGatewayState {
        gateways: vec![CompiledGateway {
            key: gw.clone(),
            backend_client_certificate: None,
            backend_client_certificate_error: None,
        }],
        ..Default::default()
    };
    let ca_cert_2 = generate_cert("vllm.ml.svc", 100);
    unreferenced.backend_tls.insert(
        BackendTlsTargetKey::inference_pool("ml", "plain-to-tls", None),
        Ok(Arc::new(CompiledBackendTls::new(
            vec![ca_cert_2.cert_pem],
            false,
            "vllm.ml.svc".to_owned(),
            vec![],
            None,
        ))),
    );
    publisher.publish(unreferenced);
    timeout(Duration::from_secs(3), targets_rx.changed())
        .await
        .expect("timed out waiting for unreferenced-pool transition")
        .unwrap();
    let unref_err = worker
        .check_health_async()
        .await
        .expect_err("removing last route must not re-enable plaintext probes");
    assert!(
        unref_err.to_string().contains(STALE_POOL_TLS_POLICY),
        "unexpected error: {unref_err}"
    );
    assert_eq!(hits.load(Ordering::SeqCst), hits_before_tls);

    runtime.shutdown().await;
}

#[tokio::test]
async fn e2e_runtime_snapshot_drives_mtls_inference_pool_projection_registration_and_rotation() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use axum::Json;
    use axum_server::tls_rustls::RustlsConfig;
    use k8s_openapi::api::core::v1::{Pod, PodCondition, PodStatus};
    use openssl::{
        pkey::Private,
        rsa::Rsa,
        x509::{
            extension::{BasicConstraints, ExtendedKeyUsage, KeyUsage},
            X509,
        },
    };
    use rustls::{
        crypto::ring,
        pki_types::{pem::PemObject, CertificateDer, PrivateKeyDer},
        server::{ClientHello, ResolvesServerCert, WebPkiClientVerifier},
        sign::CertifiedKey,
        RootCertStore, ServerConfig,
    };
    use serde_json::json;
    use smg_service_discovery::project_inference_pool_endpoints;
    use smg_worker::{
        connection::http_client::STALE_POOL_TLS_POLICY,
        inference_pool::{INFERENCE_POOL_DISCOVERY_PROVIDER, INFERENCE_POOL_LABEL},
        jobs::{WorkerJobAsker, WorkerRegistrationMode},
        labels::DISCOVERY_PROVIDER_LABEL,
        worker::{WorkerSpec, WorkerStatus},
        workflow::{WorkflowHost, WORKER_REGISTRATION_WORKFLOW},
    };
    use wfaas::{WorkflowEngine, WorkflowId, WorkflowStatus};

    use crate::{
        app_context::testing::app_context_for_tests,
        routers::common::snapshot::WorkerRegistry,
        workflow::{create_worker_registration_workflow, create_worker_workflow_data},
    };

    fn make_ca(cn: &str) -> (X509, PKey<Private>, Vec<u8>) {
        let key = PKey::from_rsa(Rsa::generate(2048).unwrap()).unwrap();
        let mut name = X509NameBuilder::new().unwrap();
        name.append_entry_by_text("CN", cn).unwrap();
        let name = name.build();
        let mut builder = X509Builder::new().unwrap();
        builder.set_version(2).unwrap();
        let serial = BigNum::from_u32(1).unwrap().to_asn1_integer().unwrap();
        builder.set_serial_number(&serial).unwrap();
        builder.set_subject_name(&name).unwrap();
        builder.set_issuer_name(&name).unwrap();
        builder.set_pubkey(&key).unwrap();
        builder
            .set_not_before(&Asn1Time::days_from_now(0).unwrap())
            .unwrap();
        builder
            .set_not_after(&Asn1Time::days_from_now(7).unwrap())
            .unwrap();
        builder
            .append_extension(BasicConstraints::new().critical().ca().build().unwrap())
            .unwrap();
        builder
            .append_extension(
                KeyUsage::new()
                    .critical()
                    .key_cert_sign()
                    .crl_sign()
                    .build()
                    .unwrap(),
            )
            .unwrap();
        builder.sign(&key, MessageDigest::sha256()).unwrap();
        let cert = builder.build();
        let pem = cert.to_pem().unwrap();
        (cert, key, pem)
    }

    fn issue_leaf(
        ca: &X509,
        ca_key: &PKey<Private>,
        cn: &str,
        server: bool,
        dns_san: Option<&str>,
    ) -> (X509, PKey<Private>) {
        let key = PKey::from_rsa(Rsa::generate(2048).unwrap()).unwrap();
        let mut name = X509NameBuilder::new().unwrap();
        name.append_entry_by_text("CN", cn).unwrap();
        let name = name.build();
        let mut builder = X509Builder::new().unwrap();
        builder.set_version(2).unwrap();
        let serial = BigNum::from_u32(2).unwrap().to_asn1_integer().unwrap();
        builder.set_serial_number(&serial).unwrap();
        builder.set_subject_name(&name).unwrap();
        builder.set_issuer_name(ca.subject_name()).unwrap();
        builder.set_pubkey(&key).unwrap();
        builder
            .set_not_before(&Asn1Time::days_from_now(0).unwrap())
            .unwrap();
        builder
            .set_not_after(&Asn1Time::days_from_now(7).unwrap())
            .unwrap();
        builder
            .append_extension(BasicConstraints::new().build().unwrap())
            .unwrap();
        builder
            .append_extension(
                KeyUsage::new()
                    .critical()
                    .digital_signature()
                    .key_encipherment()
                    .build()
                    .unwrap(),
            )
            .unwrap();
        let mut eku = ExtendedKeyUsage::new();
        if server {
            eku.server_auth();
        } else {
            eku.client_auth();
        }
        builder.append_extension(eku.build().unwrap()).unwrap();
        if let Some(dns) = dns_san {
            let mut san = SubjectAlternativeName::new();
            san.dns(dns);
            let ext = san.build(&builder.x509v3_context(Some(ca), None)).unwrap();
            builder.append_extension(ext).unwrap();
        }
        builder.sign(ca_key, MessageDigest::sha256()).unwrap();
        (builder.build(), key)
    }

    #[derive(Debug)]
    struct RequireSniResolver {
        expected_sni: String,
        key: Arc<CertifiedKey>,
    }

    impl ResolvesServerCert for RequireSniResolver {
        fn resolve(&self, client_hello: ClientHello<'_>) -> Option<Arc<CertifiedKey>> {
            (client_hello.server_name() == Some(self.expected_sni.as_str()))
                .then(|| Arc::clone(&self.key))
        }
    }

    install_crypto_provider();
    let (server_ca, server_ca_key, server_ca_pem) = make_ca("runtime-e2e-server-ca");
    let (client_ca, client_ca_key, client_ca_pem) = make_ca("runtime-e2e-client-ca");
    let (wrong_ca, wrong_ca_key, _) = make_ca("runtime-e2e-wrong-ca");

    let (server_cert, server_key) = issue_leaf(
        &server_ca,
        &server_ca_key,
        "vllm.ml.svc",
        true,
        Some("vllm.ml.svc"),
    );
    let cert_der = CertificateDer::from(server_cert.to_der().unwrap());
    let key_der =
        PrivateKeyDer::from_pem_slice(&server_key.private_key_to_pem_pkcs8().unwrap()).unwrap();
    let provider = Arc::new(ring::default_provider());
    let signing_key = provider.key_provider.load_private_key(key_der).unwrap();
    let certified = Arc::new(CertifiedKey::new(vec![cert_der], signing_key));
    let mut client_roots = RootCertStore::empty();
    for cert in CertificateDer::pem_slice_iter(&client_ca_pem) {
        client_roots.add(cert.unwrap()).unwrap();
    }
    let verifier =
        WebPkiClientVerifier::builder_with_provider(Arc::new(client_roots), Arc::clone(&provider))
            .build()
            .unwrap();
    let server_tls = ServerConfig::builder_with_provider(provider)
        .with_safe_default_protocol_versions()
        .unwrap()
        .with_client_cert_verifier(verifier)
        .with_cert_resolver(Arc::new(RequireSniResolver {
            expected_sni: "vllm.ml.svc".to_owned(),
            key: certified,
        }));
    let rustls_config = RustlsConfig::from_config(Arc::new(server_tls));

    let server_hits = Arc::new(AtomicUsize::new(0));
    let count_hit = {
        let server_hits = Arc::clone(&server_hits);
        move || {
            server_hits.fetch_add(1, Ordering::SeqCst);
        }
    };
    let mock_worker = {
        let hit_health = count_hit.clone();
        let hit_server = count_hit.clone();
        let hit_model = count_hit.clone();
        let hit_models = count_hit;
        Router::new()
            .route(
                "/health",
                get(move || {
                    hit_health();
                    async { "ok" }
                }),
            )
            .route(
                "/get_server_info",
                get(move || {
                    hit_server();
                    async { Json(json!({ "model_path": "mtls-pool-model", "version": "0.5" })) }
                }),
            )
            .route(
                "/get_model_info",
                get(move || {
                    hit_model();
                    async {
                        Json(json!({ "model_path": "mtls-pool-model", "is_generation": true }))
                    }
                }),
            )
            .route(
                "/v1/models",
                get(move || {
                    hit_models();
                    async { Json(json!({ "data": [{ "id": "mtls-pool-model" }] })) }
                }),
            )
    };
    let std_listener = StdTcpListener::bind("127.0.0.1:0").unwrap();
    std_listener.set_nonblocking(true).unwrap();
    let port = std_listener.local_addr().unwrap().port();
    #[expect(
        clippy::disallowed_methods,
        reason = "mock mTLS inference server runs for the duration of the E2E unit test"
    )]
    tokio::spawn(async move {
        let _ = axum_server::from_tcp_rustls(std_listener, rustls_config)
            .unwrap()
            .serve(mock_worker.into_make_service())
            .await;
    });

    let (good_client_cert, good_client_key) =
        issue_leaf(&client_ca, &client_ca_key, "gw-client", false, None);
    let good_client_compiled = CompiledTlsCertificate::new(
        good_client_cert.to_pem().unwrap(),
        good_client_key.private_key_to_pem_pkcs8().unwrap(),
    );
    let (good_client_v2_cert, good_client_v2_key) =
        issue_leaf(&client_ca, &client_ca_key, "gw-client-v2", false, None);
    let good_client_v2_compiled = CompiledTlsCertificate::new(
        good_client_v2_cert.to_pem().unwrap(),
        good_client_v2_key.private_key_to_pem_pkcs8().unwrap(),
    );
    let (bad_client_cert, bad_client_key) =
        issue_leaf(&wrong_ca, &wrong_ca_key, "wrong-client", false, None);
    let bad_client_compiled = CompiledTlsCertificate::new(
        bad_client_cert.to_pem().unwrap(),
        bad_client_key.private_key_to_pem_pkcs8().unwrap(),
    );

    let gw = ObjectKey::new("ml", "gw");
    let pool_obj = ObjectKey::new("ml", "vllm-mtls");
    let pool_key = InferencePoolKey::new("ml", "vllm-mtls").unwrap();
    let client_secret_key = ObjectKey::new("ml", "gw-client-cert");

    let build_state = |client_cert: Option<CompiledTlsCertificate>, policy_err: Option<&str>| {
        let mut state = CompiledGatewayState {
            gateways: vec![CompiledGateway {
                key: gw.clone(),
                backend_client_certificate: client_cert.as_ref().map(|_| client_secret_key.clone()),
                backend_client_certificate_error: None,
            }],
            inference_pools: BTreeMap::from([(
                pool_obj.clone(),
                CompiledInferencePool {
                    key: pool_obj.clone(),
                    selector: LabelSelector {
                        match_labels: Some(BTreeMap::from([("app".to_owned(), "vllm".to_owned())])),
                        ..Default::default()
                    },
                    target_ports: vec![port],
                    app_protocol: AppProtocol::Http,
                    referenced_by: BTreeSet::from([gw.clone()]),
                },
            )]),
            ..Default::default()
        };
        if let Some(cert) = client_cert {
            state
                .tls_certificates
                .insert(client_secret_key.clone(), cert);
        }
        if let Some(err) = policy_err {
            state.backend_tls.insert(
                BackendTlsTargetKey::inference_pool("ml", "vllm-mtls", None),
                Err(err.to_owned()),
            );
        } else {
            state.backend_tls.insert(
                BackendTlsTargetKey::inference_pool("ml", "vllm-mtls", None),
                Ok(Arc::new(CompiledBackendTls::new(
                    vec![server_ca_pem.clone()],
                    false,
                    "vllm.ml.svc".to_owned(),
                    vec![],
                    None,
                ))),
            );
        }
        state
    };

    let ready_pod = Arc::new(Pod {
        metadata: ObjectMeta {
            name: Some("vllm-0".to_owned()),
            namespace: Some("ml".to_owned()),
            uid: Some("uid-vllm-0".to_owned()),
            labels: Some(BTreeMap::from([("app".to_owned(), "vllm".to_owned())])),
            ..Default::default()
        },
        status: Some(PodStatus {
            phase: Some("Running".to_owned()),
            pod_ip: Some("127.0.0.1".to_owned()),
            conditions: Some(vec![PodCondition {
                type_: "Ready".to_owned(),
                status: "True".to_owned(),
                ..Default::default()
            }]),
            ..Default::default()
        }),
        ..Default::default()
    });

    let mut router_cfg = RouterConfig {
        worker_startup_timeout_secs: 2,
        worker_startup_check_interval_secs: 1,
        ..RouterConfig::default()
    };
    router_cfg.health_check.timeout_secs = 2;
    let app_ctx = app_context_for_tests(router_cfg, Arc::new(WorkerRegistry::new()));

    let (publisher, snapshot) = snapshot_channel();
    publisher.publish(build_state(Some(good_client_compiled), None));

    let runtime = GatewayApiRuntime::start_with_snapshot(
        snapshot,
        Arc::new(EndpointSliceStore::new()),
        Arc::new(ServicePortStore::new()),
        None,
        GatewayApiRuntimeOptions {
            target_gateway: Some(gw.clone()),
            pool_backend_tls: Arc::clone(&app_ctx.pool_backend_tls),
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

    // 1. Snapshot produces PoolTransport::Tls -> https://127.0.0.1:<port> endpoint
    //    and AppContext.pool_backend_tls is populated -> worker registers & passes health check.
    let mut targets_rx = runtime.pool_targets();
    let targets_v1 = targets_rx.borrow().clone();
    let endpoints_v1 =
        project_inference_pool_endpoints(&targets_v1, std::slice::from_ref(&ready_pod));
    assert_eq!(endpoints_v1.len(), 1);
    let projected_url = endpoints_v1[0].url();
    assert_eq!(projected_url, format!("https://127.0.0.1:{port}"));

    let register_projected =
        |ctx: Arc<crate::app_context::AppContext>,
         url: &str,
         expected_pool_tls_digest: Option<[u8; 32]>| {
            let url = url.to_owned();
            async move {
                let mut spec = WorkerSpec::new(&url);
                spec.max_connection_attempts = 1;
                spec.labels.insert(
                    DISCOVERY_PROVIDER_LABEL.to_owned(),
                    INFERENCE_POOL_DISCOVERY_PROVIDER.to_owned(),
                );
                spec.labels
                    .insert(INFERENCE_POOL_LABEL.to_owned(), "ml/vllm-mtls".to_owned());
                let engine = WorkflowEngine::new();
                engine
                    .register_workflow(create_worker_registration_workflow(&ctx.router_config))
                    .unwrap();
                let mut data = create_worker_workflow_data(
                    spec,
                    WorkerRegistrationMode::Upsert,
                    ctx,
                    WorkerJobAsker::Discovery,
                );
                data.expected_pool_tls_digest = expected_pool_tls_digest;
                let id = engine
                    .start_workflow(WorkflowId::new(WORKER_REGISTRATION_WORKFLOW), data)
                    .await
                    .unwrap();
                let state = engine
                    .wait_for_terminal_state(id, &url, Duration::from_secs(30))
                    .await
                    .unwrap();
                state.status
            }
        };

    let digest_v1 = match targets_v1[0].transport() {
        PoolTransport::Tls { digest } => *digest,
        other => panic!("expected Tls transport, got {other:?}"),
    };
    assert_eq!(
        register_projected(Arc::clone(&app_ctx), &projected_url, Some(digest_v1)).await,
        WorkflowStatus::Completed
    );
    let worker_v1 = app_ctx
        .worker_registry
        .get_by_url(&projected_url)
        .expect("mTLS InferencePool worker registered");
    assert_eq!(worker_v1.status(), WorkerStatus::Ready);
    worker_v1
        .check_health_async()
        .await
        .expect("mTLS health check over projected https:// worker must succeed");

    // 2. Rotate client cert to untrusted CA against the SAME populated AppContext:
    //    - Digest changes and PoolBackendTlsRegistry updates atomically.
    //    - Existing registered v1 worker is IMMEDIATELY invalidated (0 probes hit
    //      the mock server with superseded v1 credentials).
    //    - Upsert with the new untrusted cert fails closed.
    //    - A queued stale-digest registration (ABA race) fails before probing.
    publisher.publish(build_state(Some(bad_client_compiled), None));
    timeout(Duration::from_secs(3), targets_rx.changed())
        .await
        .expect("timed out waiting for rotated mTLS target")
        .unwrap();
    let targets_v2 = targets_rx.borrow().clone();
    let digest_v2 = match targets_v2[0].transport() {
        PoolTransport::Tls { digest } => *digest,
        other => panic!("expected Tls transport after rotation, got {other:?}"),
    };
    assert_ne!(digest_v1, digest_v2);

    let hits_after_v1 = server_hits.load(Ordering::SeqCst);
    assert!(hits_after_v1 > 0);
    let stale_err = worker_v1
        .check_health_async()
        .await
        .expect_err("rotated policy must immediately invalidate existing worker TLS client");
    assert!(
        stale_err.to_string().contains(STALE_POOL_TLS_POLICY),
        "unexpected stale health error: {stale_err}"
    );
    assert_eq!(
        server_hits.load(Ordering::SeqCst),
        hits_after_v1,
        "invalidated v1 worker must not send any health probe with superseded credentials"
    );

    assert_eq!(
        register_projected(Arc::clone(&app_ctx), &projected_url, Some(digest_v2)).await,
        WorkflowStatus::Failed,
        "rotated untrusted client certificate must fail mTLS Upsert against populated registry"
    );
    assert_eq!(
        register_projected(Arc::clone(&app_ctx), &projected_url, Some(digest_v1)).await,
        WorkflowStatus::Failed,
        "stale expected_pool_tls_digest must be rejected before probing"
    );
    assert_eq!(
        server_hits.load(Ordering::SeqCst),
        hits_after_v1,
        "neither untrusted cert nor stale-digest registration may complete an HTTP probe"
    );

    // 3. Rotate to a second valid client certificate on the SAME AppContext ->
    //    Upsert replaces the invalidated worker and health checks resume.
    publisher.publish(build_state(Some(good_client_v2_compiled), None));
    timeout(Duration::from_secs(3), targets_rx.changed())
        .await
        .expect("timed out waiting for valid rotated mTLS target")
        .unwrap();
    let targets_v3 = targets_rx.borrow().clone();
    let digest_v3 = match targets_v3[0].transport() {
        PoolTransport::Tls { digest } => *digest,
        other => panic!("expected Tls transport after valid rotation, got {other:?}"),
    };
    assert_ne!(digest_v1, digest_v3);
    assert_ne!(digest_v2, digest_v3);
    assert_eq!(
        register_projected(Arc::clone(&app_ctx), &projected_url, Some(digest_v3)).await,
        WorkflowStatus::Completed,
        "valid rotated client certificate must replace invalidated worker via Upsert"
    );
    let worker_v3 = app_ctx
        .worker_registry
        .get_by_url(&projected_url)
        .expect("rotated valid mTLS worker registered");
    worker_v3
        .check_health_async()
        .await
        .expect("health check must succeed with newly rotated client certificate");
    assert!(
        server_hits.load(Ordering::SeqCst) > hits_after_v1,
        "valid rotated worker must reach mTLS server"
    );

    // 4. Broken BackendTLSPolicy clears pool_backend_tls, invalidates worker_v3,
    //    and projects 0 endpoints.
    let hits_before_invalid = server_hits.load(Ordering::SeqCst);
    publisher.publish(build_state(None, Some("broken CA")));
    timeout(Duration::from_secs(3), targets_rx.changed())
        .await
        .expect("timed out waiting for invalidated target")
        .unwrap();
    assert!(app_ctx.pool_backend_tls(&pool_key).is_none());
    let removed_err = worker_v3
        .check_health_async()
        .await
        .expect_err("broken policy must immediately invalidate registered worker client");
    assert!(
        removed_err.to_string().contains(STALE_POOL_TLS_POLICY),
        "unexpected error after policy removal: {removed_err}"
    );
    assert_eq!(
        server_hits.load(Ordering::SeqCst),
        hits_before_invalid,
        "invalidated v3 worker must not probe after policy removal"
    );
    assert!(project_inference_pool_endpoints(
        &targets_rx.borrow(),
        std::slice::from_ref(&ready_pod),
    )
    .is_empty());

    runtime.shutdown().await;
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
    let tls_registry = Arc::new(PoolBackendTlsRegistry::new());
    let UnpackedInferenceIntegration {
        router,
        host,
        pool_backend_tls: unpacked_tls,
    } = unpack_inference_integration(Some(InferencePoolIntegration {
        data: inner,
        host: None,
        pool_backend_tls: Arc::clone(&tls_registry),
    }));
    assert!(
        host.is_none(),
        "controller follower must withhold local InferencePool discovery host"
    );
    assert!(
        Arc::ptr_eq(
            &unpacked_tls.expect("pool_backend_tls registry stays wired on follower"),
            &tls_registry
        ),
        "controller follower must keep process-local pool_backend_tls registry wired"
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
