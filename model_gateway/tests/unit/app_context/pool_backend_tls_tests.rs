//! Unit and end-to-end registration tests for `AppContext::pool_backend_tls`
//! and `WorkflowHost::backend_tls_for`.

use std::{collections::HashMap, net::TcpListener as StdTcpListener, sync::Arc, time::Duration};

use axum::{routing::get, Json, Router};
use axum_server::tls_rustls::RustlsConfig;
use openssl::{
    asn1::Asn1Time,
    bn::BigNum,
    hash::MessageDigest,
    pkey::{PKey, Private},
    rsa::Rsa,
    x509::{
        extension::{BasicConstraints, ExtendedKeyUsage, KeyUsage, SubjectAlternativeName},
        X509Builder, X509NameBuilder, X509,
    },
};
use rustls::{
    crypto::ring,
    pki_types::{pem::PemObject, CertificateDer, PrivateKeyDer},
    server::WebPkiClientVerifier,
    RootCertStore, ServerConfig,
};
use serde_json::json;
use smg_worker::{
    connection::{backend_tls::BackendTlsPolicyConfig, client_factory::install_crypto_provider},
    inference_pool::{InferencePoolKey, INFERENCE_POOL_DISCOVERY_PROVIDER, INFERENCE_POOL_LABEL},
    jobs::{WorkerJobAsker, WorkerRegistrationMode},
    labels::DISCOVERY_PROVIDER_LABEL,
    worker::WorkerSpec,
    workflow::{WorkflowHost, DETECT_CONNECTION_MODE_STEP, WORKER_REGISTRATION_WORKFLOW},
};
use wfaas::{StepId, WorkflowEngine, WorkflowId, WorkflowStatus};

use crate::{
    app_context::testing::app_context_for_tests,
    config::RouterConfig,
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

fn client_identity_pem(ca: &X509, ca_key: &PKey<Private>, cn: &str) -> Vec<u8> {
    let (cert, key) = issue_leaf(ca, ca_key, cn, false, None);
    let mut pem = cert.to_pem().unwrap();
    pem.extend(key.private_key_to_pem_pkcs8().unwrap());
    pem
}

fn spawn_mtls_worker_server(
    server_cert: &X509,
    server_key: &PKey<Private>,
    client_ca_pem: &[u8],
) -> String {
    install_crypto_provider();
    let cert_der = CertificateDer::from(server_cert.to_der().unwrap());
    let key_der =
        PrivateKeyDer::from_pem_slice(&server_key.private_key_to_pem_pkcs8().unwrap()).unwrap();

    let mut client_roots = RootCertStore::empty();
    for cert in CertificateDer::pem_slice_iter(client_ca_pem) {
        client_roots.add(cert.unwrap()).unwrap();
    }
    let verifier = WebPkiClientVerifier::builder_with_provider(
        Arc::new(client_roots),
        Arc::new(ring::default_provider()),
    )
    .build()
    .unwrap();
    let server_tls = ServerConfig::builder_with_provider(Arc::new(ring::default_provider()))
        .with_safe_default_protocol_versions()
        .unwrap()
        .with_client_cert_verifier(verifier)
        .with_single_cert(vec![cert_der], key_der)
        .unwrap();
    let rustls_config = RustlsConfig::from_config(Arc::new(server_tls));

    let app = Router::new()
        .route("/health", get(|| async { "ok" }))
        .route(
            "/get_server_info",
            get(|| async { Json(json!({ "model_path": "mtls-test-model", "version": "0.5" })) }),
        )
        .route(
            "/get_model_info",
            get(|| async {
                Json(json!({ "model_path": "mtls-test-model", "is_generation": true }))
            }),
        )
        .route(
            "/v1/models",
            get(|| async { Json(json!({ "data": [{ "id": "mtls-test-model" }] })) }),
        );

    let std_listener = StdTcpListener::bind("127.0.0.1:0").unwrap();
    std_listener.set_nonblocking(true).unwrap();
    let addr = std_listener.local_addr().unwrap();
    #[expect(
        clippy::disallowed_methods,
        reason = "mock mTLS worker server runs for the duration of the unit test"
    )]
    tokio::spawn(async move {
        let _ = axum_server::from_tcp_rustls(std_listener, rustls_config)
            .unwrap()
            .serve(app.into_make_service())
            .await;
    });
    format!("https://{addr}")
}

#[test]
fn backend_tls_for_gates_on_https_scheme_discovery_provider_and_pool_key() {
    let ctx = app_context_for_tests(RouterConfig::default(), Arc::new(WorkerRegistry::new()));
    let pool_key = InferencePoolKey::new("ml", "llama-mtls").unwrap();
    let policy = Arc::new(BackendTlsPolicyConfig {
        ca_certificates: vec![b"ca-v1".to_vec()],
        sni_hostname: Some("llama.ml.svc".to_string()),
        ..BackendTlsPolicyConfig::default()
    });
    ctx.pool_backend_tls
        .replace(HashMap::from([(pool_key.clone(), Arc::clone(&policy))]));

    // Matching https:// and uppercase HTTPS:// inference-pool specs return the policy.
    for url in ["https://10.0.0.1:8443", "HTTPS://10.0.0.1:8443"] {
        let mut spec = WorkerSpec::new(url);
        spec.labels.insert(
            DISCOVERY_PROVIDER_LABEL.to_string(),
            INFERENCE_POOL_DISCOVERY_PROVIDER.to_string(),
        );
        spec.labels
            .insert(INFERENCE_POOL_LABEL.to_string(), pool_key.to_string());
        assert!(Arc::ptr_eq(&ctx.backend_tls_for(&spec).unwrap(), &policy));
    }

    // Plaintext http:// returns None even with matching labels.
    let mut plaintext = WorkerSpec::new("http://10.0.0.1:8000");
    plaintext.labels.insert(
        DISCOVERY_PROVIDER_LABEL.to_string(),
        INFERENCE_POOL_DISCOVERY_PROVIDER.to_string(),
    );
    plaintext
        .labels
        .insert(INFERENCE_POOL_LABEL.to_string(), pool_key.to_string());
    assert!(ctx.backend_tls_for(&plaintext).is_none());

    // Missing or non-inference-pool discovery provider returns None.
    let mut no_provider = WorkerSpec::new("https://10.0.0.1:8443");
    no_provider
        .labels
        .insert(INFERENCE_POOL_LABEL.to_string(), pool_key.to_string());
    assert!(ctx.backend_tls_for(&no_provider).is_none());

    let mut k8s_provider = no_provider.clone();
    k8s_provider
        .labels
        .insert(DISCOVERY_PROVIDER_LABEL.to_string(), "kubernetes".into());
    assert!(ctx.backend_tls_for(&k8s_provider).is_none());

    // Missing, malformed, or absent pool key returns None.
    let mut no_pool = WorkerSpec::new("https://10.0.0.1:8443");
    no_pool.labels.insert(
        DISCOVERY_PROVIDER_LABEL.to_string(),
        INFERENCE_POOL_DISCOVERY_PROVIDER.to_string(),
    );
    assert!(ctx.backend_tls_for(&no_pool).is_none());

    let mut bad_pool = no_pool.clone();
    bad_pool
        .labels
        .insert(INFERENCE_POOL_LABEL.to_string(), "bad-key".into());
    assert!(ctx.backend_tls_for(&bad_pool).is_none());

    let mut other_pool = no_pool;
    other_pool
        .labels
        .insert(INFERENCE_POOL_LABEL.to_string(), "ml/other".into());
    assert!(ctx.backend_tls_for(&other_pool).is_none());
}

#[tokio::test]
async fn e2e_app_context_registers_mtls_inference_pool_worker_and_rejects_untrusted_or_unpolicied()
{
    let (server_ca, server_ca_key, server_ca_pem) = make_ca("e2e-server-ca");
    let (client_ca, client_ca_key, client_ca_pem) = make_ca("e2e-client-ca");
    let (wrong_ca, wrong_ca_key, _) = make_ca("e2e-wrong-client-ca");

    // Server cert has ONLY DNS SAN `vllm.ml.svc` (no IP SAN); BackendServerCertVerifier
    // verifies it against `policy.sni_hostname` even when probing `https://127.0.0.1:<port>`.
    let (server_cert, server_key) = issue_leaf(
        &server_ca,
        &server_ca_key,
        "vllm.ml.svc",
        true,
        Some("vllm.ml.svc"),
    );
    let url = spawn_mtls_worker_server(&server_cert, &server_key, &client_ca_pem);
    let pool_key = InferencePoolKey::new("ml", "vllm-mtls").unwrap();

    let fast_config = || {
        let mut cfg = RouterConfig {
            worker_startup_timeout_secs: 2,
            worker_startup_check_interval_secs: 1,
            ..RouterConfig::default()
        };
        cfg.health_check.timeout_secs = 2;
        cfg
    };
    let make_spec = || {
        let mut spec = WorkerSpec::new(&url);
        spec.max_connection_attempts = 1;
        spec.labels.insert(
            DISCOVERY_PROVIDER_LABEL.to_string(),
            INFERENCE_POOL_DISCOVERY_PROVIDER.to_string(),
        );
        spec.labels
            .insert(INFERENCE_POOL_LABEL.to_string(), pool_key.to_string());
        spec
    };

    // 1. Missing policy fails closed during DetectConnectionModeStep; worker is never registered.
    {
        let cfg = fast_config();
        let registry = Arc::new(WorkerRegistry::new());
        let host = app_context_for_tests(cfg.clone(), Arc::clone(&registry));
        let engine = WorkflowEngine::new();
        engine
            .register_workflow(create_worker_registration_workflow(&cfg))
            .unwrap();
        let id = engine
            .start_workflow(
                WorkflowId::new(WORKER_REGISTRATION_WORKFLOW),
                create_worker_workflow_data(
                    make_spec(),
                    WorkerRegistrationMode::Upsert,
                    host,
                    WorkerJobAsker::Api,
                ),
            )
            .await
            .unwrap();
        let state = engine
            .wait_for_terminal_state(id, &url, Duration::from_secs(30))
            .await
            .unwrap();
        assert_eq!(state.status, WorkflowStatus::Failed);
        assert!(registry.is_empty());
        let detect = &state.step_states[&StepId::new(DETECT_CONNECTION_MODE_STEP)];
        assert!(
            detect
                .last_error
                .as_deref()
                .is_some_and(|e| e.contains("no BackendTLSPolicy for InferencePool ml/vllm-mtls")),
            "{:?}",
            detect.last_error
        );
    }

    // 2. Untrusted client certificate fails mTLS handshake; worker stays unregistered.
    {
        let cfg = fast_config();
        let registry = Arc::new(WorkerRegistry::new());
        let host = app_context_for_tests(cfg.clone(), Arc::clone(&registry));
        host.pool_backend_tls.replace(HashMap::from([(
            pool_key.clone(),
            Arc::new(BackendTlsPolicyConfig {
                ca_certificates: vec![server_ca_pem.clone()],
                sni_hostname: Some("vllm.ml.svc".to_string()),
                client_identity: Some(client_identity_pem(&wrong_ca, &wrong_ca_key, "wrong-gw")),
                ..BackendTlsPolicyConfig::default()
            }),
        )]));
        let engine = WorkflowEngine::new();
        engine
            .register_workflow(create_worker_registration_workflow(&cfg))
            .unwrap();
        let id = engine
            .start_workflow(
                WorkflowId::new(WORKER_REGISTRATION_WORKFLOW),
                create_worker_workflow_data(
                    make_spec(),
                    WorkerRegistrationMode::Upsert,
                    host,
                    WorkerJobAsker::Api,
                ),
            )
            .await
            .unwrap();
        let state = engine
            .wait_for_terminal_state(id, &url, Duration::from_secs(30))
            .await
            .unwrap();
        assert_eq!(state.status, WorkflowStatus::Failed);
        assert!(registry.is_empty());
    }

    // 3. Valid CA + sni_hostname + trusted client cert registers the worker AND passes health check.
    {
        let cfg = fast_config();
        let registry = Arc::new(WorkerRegistry::new());
        let host = app_context_for_tests(cfg.clone(), Arc::clone(&registry));
        host.pool_backend_tls.replace(HashMap::from([(
            pool_key.clone(),
            Arc::new(BackendTlsPolicyConfig {
                ca_certificates: vec![server_ca_pem],
                sni_hostname: Some("vllm.ml.svc".to_string()),
                client_identity: Some(client_identity_pem(&client_ca, &client_ca_key, "smg-gw")),
                ..BackendTlsPolicyConfig::default()
            }),
        )]));
        let engine = WorkflowEngine::new();
        engine
            .register_workflow(create_worker_registration_workflow(&cfg))
            .unwrap();
        let id = engine
            .start_workflow(
                WorkflowId::new(WORKER_REGISTRATION_WORKFLOW),
                create_worker_workflow_data(
                    make_spec(),
                    WorkerRegistrationMode::Upsert,
                    host,
                    WorkerJobAsker::Api,
                ),
            )
            .await
            .unwrap();
        let state = engine
            .wait_for_terminal_state(id, &url, Duration::from_secs(30))
            .await
            .unwrap();
        assert_eq!(
            state.status,
            WorkflowStatus::Completed,
            "steps: {:?}",
            state.step_states
        );
        let worker = registry
            .get_by_url(&url)
            .expect("mTLS InferencePool worker should be registered");
        assert_eq!(worker.model_id(), "mtls-test-model");
        worker
            .check_health_async()
            .await
            .expect("registered worker health check must reuse mTLS client");
    }
}
