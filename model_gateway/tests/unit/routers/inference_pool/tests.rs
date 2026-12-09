#![expect(
    clippy::unwrap_used,
    reason = "unit test helpers panic on setup failure"
)]

use std::{collections::HashMap, ptr, sync::Arc};

use axum::http::{Extensions, StatusCode};
use openssl::{
    asn1::Asn1Time,
    bn::BigNum,
    hash::MessageDigest,
    pkey::PKey,
    rsa::Rsa,
    x509::{extension::SubjectAlternativeName, X509NameBuilder, X509},
};
use smg_worker::{
    connection::{
        backend_tls::BackendTlsPolicyConfig,
        http_client::{WorkerHttpClientCache, WorkerHttpClientSettings},
    },
    identity::basic::{ConnectionMode, Worker, WorkerType},
    inference_pool::{InferencePoolKey, INFERENCE_POOL_DISCOVERY_PROVIDER, INFERENCE_POOL_LABEL},
    labels::DISCOVERY_PROVIDER_LABEL,
};

use super::*;
use crate::{
    routers::{
        common::placement::{CandidateFilter, PlacementInputs},
        error::extract_error_code_from_response,
        grpc::backend_client::BasicWorkerBuilder,
    },
    server::http_client,
    tenant::{RouteRequestMeta, TenantKey},
};

fn test_ca_pem(dns_san: &str) -> Vec<u8> {
    let rsa = Rsa::generate(2048).unwrap();
    let pkey = PKey::from_rsa(rsa).unwrap();
    let mut name = X509NameBuilder::new().unwrap();
    name.append_entry_by_text("CN", dns_san).unwrap();
    let name = name.build();
    let mut builder = X509::builder().unwrap();
    builder.set_version(2).unwrap();
    let serial = BigNum::from_u32(1).unwrap().to_asn1_integer().unwrap();
    builder.set_serial_number(&serial).unwrap();
    builder.set_subject_name(&name).unwrap();
    builder.set_issuer_name(&name).unwrap();
    builder.set_pubkey(&pkey).unwrap();
    builder
        .set_not_before(&Asn1Time::days_from_now(0).unwrap())
        .unwrap();
    builder
        .set_not_after(&Asn1Time::days_from_now(7).unwrap())
        .unwrap();
    let san = SubjectAlternativeName::new()
        .dns(dns_san)
        .build(&builder.x509v3_context(None, None))
        .unwrap();
    builder.append_extension(san).unwrap();
    builder.sign(&pkey, MessageDigest::sha256()).unwrap();
    builder.build().to_pem().unwrap()
}

fn test_cache() -> WorkerHttpClientCache {
    WorkerHttpClientCache::new(WorkerHttpClientSettings {
        client_identity: None,
        ca_certificates: Vec::new(),
        upstream_http2: false,
        request_timeout_secs: 60,
        pool_idle_timeout_secs: 3,
    })
}

fn worker_with(
    url: &str,
    pool_label: Option<&str>,
    provider_label: Option<&str>,
) -> Arc<dyn Worker> {
    let mut labels = HashMap::new();
    if let Some(pool) = pool_label {
        labels.insert(INFERENCE_POOL_LABEL.to_string(), pool.to_string());
    }
    if let Some(provider) = provider_label {
        labels.insert(DISCOVERY_PROVIDER_LABEL.to_string(), provider.to_string());
    }
    let mode = if url.starts_with("grpc://") {
        ConnectionMode::Grpc
    } else {
        ConnectionMode::Http
    };
    Arc::new(
        BasicWorkerBuilder::new(url)
            .worker_type(WorkerType::Regular)
            .connection_mode(mode)
            .labels(labels)
            .build(),
    )
}

#[test]
fn accepts_requires_both_matching_pool_label_and_inference_pool_provider() {
    let key = InferencePoolKey::new("ml", "llama-a").unwrap();
    let scope = InferencePoolScope::new(key, None);

    let ok = worker_with(
        "http://10.0.0.1:8000",
        Some("ml/llama-a"),
        Some(INFERENCE_POOL_DISCOVERY_PROVIDER),
    );
    let wrong_provider = worker_with(
        "http://10.0.0.2:8000",
        Some("ml/llama-a"),
        Some("kubernetes"),
    );
    let hand_labelled = worker_with("http://10.0.0.3:8000", Some("ml/llama-a"), None);
    let wrong_pool = worker_with(
        "http://10.0.0.4:8000",
        Some("ml/llama-b"),
        Some(INFERENCE_POOL_DISCOVERY_PROVIDER),
    );
    let malformed = worker_with(
        "http://10.0.0.5:8000",
        Some("not-a-valid-key"),
        Some(INFERENCE_POOL_DISCOVERY_PROVIDER),
    );

    assert!(scope.accepts(ok.as_ref()));
    assert!(!scope.accepts(wrong_provider.as_ref()));
    assert!(!scope.accepts(hand_labelled.as_ref()));
    assert!(!scope.accepts(wrong_pool.as_ref()));
    assert!(!scope.accepts(malformed.as_ref()));
}

#[test]
fn scope_lookup_reads_raw_extensions_and_route_meta() {
    let scope = Arc::new(InferencePoolScope::new(
        InferencePoolKey::new("ml", "pool-a").unwrap(),
        None,
    ));

    let mut raw_ext = Extensions::new();
    assert!(scope_of_extensions(&raw_ext).is_none());
    raw_ext.insert(Arc::clone(&scope));
    assert!(ptr::eq(
        scope_of_extensions(&raw_ext).unwrap(),
        scope.as_ref()
    ));

    let meta = RouteRequestMeta::new(TenantKey::from("t")).with_extension(Arc::clone(&scope));
    assert!(ptr::eq(scope_of_meta(Some(&meta)).unwrap(), scope.as_ref()));
    let mut meta_ext = Extensions::new();
    meta_ext.insert(meta);
    assert!(ptr::eq(
        scope_of_extensions(&meta_ext).unwrap(),
        scope.as_ref()
    ));
}

#[test]
fn with_pool_filter_preserves_pointer_when_unscoped_and_ands_when_scoped() {
    let inner_pred = |w: &dyn Worker| w.url().ends_with(":8000");
    let inner_ref: CandidateFilter<'_> = &inner_pred;
    let inputs = PlacementInputs {
        candidate_filter: Some(inner_ref),
        ..PlacementInputs::default()
    };

    // Unscoped: exact same filter pointer.
    with_pool_filter(inputs, None, |passed| {
        let passed_ptr = passed.candidate_filter.map(ptr::from_ref);
        assert_eq!(passed_ptr, Some(ptr::from_ref(inner_ref)));
    });

    // Scoped: ANDs pool membership with inner predicate.
    let scope = InferencePoolScope::new(InferencePoolKey::new("ml", "pool-a").unwrap(), None);
    let in_pool_8000 = worker_with(
        "http://10.0.0.1:8000",
        Some("ml/pool-a"),
        Some(INFERENCE_POOL_DISCOVERY_PROVIDER),
    );
    let in_pool_9000 = worker_with(
        "http://10.0.0.2:9000",
        Some("ml/pool-a"),
        Some(INFERENCE_POOL_DISCOVERY_PROVIDER),
    );
    let other_pool_8000 = worker_with(
        "http://10.0.0.3:8000",
        Some("ml/pool-b"),
        Some(INFERENCE_POOL_DISCOVERY_PROVIDER),
    );

    with_pool_filter(inputs, Some(&scope), |passed| {
        let filter = passed.candidate_filter.expect("composed filter");
        assert!(filter(in_pool_8000.as_ref()));
        assert!(!filter(in_pool_9000.as_ref()));
        assert!(!filter(other_pool_8000.as_ref()));
    });
}

#[test]
fn outbound_handles_unscoped_out_of_pool_ip_tls_dns_mismatch_grpc_missing_sni_and_cap() {
    let cache = test_cache();
    let ca_pem = test_ca_pem("backend.internal");
    let pool_key = InferencePoolKey::new("ml", "llama-a").unwrap();

    let ip_worker = worker_with(
        "http://127.0.0.1:8443",
        Some("ml/llama-a"),
        Some(INFERENCE_POOL_DISCOVERY_PROVIDER),
    );
    let foreign_worker = worker_with(
        "http://127.0.0.1:8444",
        Some("ml/other"),
        Some(INFERENCE_POOL_DISCOVERY_PROVIDER),
    );

    // 1. Unscoped -> direct worker client & URL.
    let direct = outbound(ip_worker.as_ref(), "/v1/chat/completions", None, &cache).unwrap();
    assert_eq!(direct.url(), "http://127.0.0.1:8443/v1/chat/completions");
    assert!(ptr::eq(direct.client(), ip_worker.http_client().as_ref()));

    // 2. Out-of-pool backstop -> 503 inference_pool_unavailable.
    let plain_scope = InferencePoolScope::new(pool_key.clone(), None);
    let err = match outbound(
        foreign_worker.as_ref(),
        "/v1/chat/completions",
        Some(&plain_scope),
        &cache,
    ) {
        Ok(_) => panic!("expected out-of-pool worker to fail closed"),
        Err(resp) => resp,
    };
    assert_eq!(err.status(), StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(
        extract_error_code_from_response(&err),
        "inference_pool_unavailable"
    );

    // 3. IP + TLS with sni_hostname -> https://sni:port/route?query & second call Arc::ptr_eq.
    let tls_ctx = Arc::new(
        PoolTlsContext::new(BackendTlsPolicyConfig {
            ca_certificates: vec![ca_pem.clone()],
            use_well_known_roots: false,
            sni_hostname: Some("backend.internal".to_string()),
            subject_alt_names: vec![],
            client_identity: None,
        })
        .unwrap(),
    );
    let tls_scope = InferencePoolScope::new(pool_key.clone(), Some(Arc::clone(&tls_ctx)));
    let first = outbound(
        ip_worker.as_ref(),
        "/v1/chat/completions?foo=bar",
        Some(&tls_scope),
        &cache,
    )
    .unwrap();
    assert_eq!(
        first.url(),
        "https://backend.internal:8443/v1/chat/completions?foo=bar"
    );
    let second = outbound(
        ip_worker.as_ref(),
        "/v1/chat/completions",
        Some(&tls_scope),
        &cache,
    )
    .unwrap();
    match (&first, &second) {
        (Outbound::Tls { client: c1, .. }, Outbound::Tls { client: c2, .. }) => {
            assert!(Arc::ptr_eq(c1, c2), "TLS client should be memoized per Pod");
        }
        _ => panic!("expected Outbound::Tls"),
    }

    // 4. DNS host != sni_hostname -> 502 backend_tls_host_mismatch.
    let dns_mismatch_worker = worker_with(
        "http://other.internal:8443",
        Some("ml/llama-a"),
        Some(INFERENCE_POOL_DISCOVERY_PROVIDER),
    );
    let err = match outbound(
        dns_mismatch_worker.as_ref(),
        "/v1/chat/completions",
        Some(&tls_scope),
        &cache,
    ) {
        Ok(_) => panic!("expected DNS mismatch to fail closed"),
        Err(resp) => resp,
    };
    assert_eq!(err.status(), StatusCode::BAD_GATEWAY);
    assert_eq!(
        extract_error_code_from_response(&err),
        "backend_tls_host_mismatch"
    );

    // 5. grpc:// worker under TLS -> 502 backend_tls_unsupported.
    let grpc_worker = worker_with(
        "grpc://127.0.0.1:9000",
        Some("ml/llama-a"),
        Some(INFERENCE_POOL_DISCOVERY_PROVIDER),
    );
    let err = match outbound(
        grpc_worker.as_ref(),
        "/v1/chat/completions",
        Some(&tls_scope),
        &cache,
    ) {
        Ok(_) => panic!("expected gRPC under TLS to fail closed"),
        Err(resp) => resp,
    };
    assert_eq!(err.status(), StatusCode::BAD_GATEWAY);
    assert_eq!(
        extract_error_code_from_response(&err),
        "backend_tls_unsupported"
    );

    // 6. IP worker with TLS policy missing sni_hostname -> 502 backend_tls_failed.
    let no_sni_ctx = Arc::new(
        PoolTlsContext::new(BackendTlsPolicyConfig {
            ca_certificates: vec![ca_pem],
            use_well_known_roots: false,
            sni_hostname: None,
            subject_alt_names: vec![],
            client_identity: None,
        })
        .unwrap(),
    );
    let no_sni_scope = InferencePoolScope::new(pool_key, Some(no_sni_ctx));
    let err = match outbound(
        ip_worker.as_ref(),
        "/v1/chat/completions",
        Some(&no_sni_scope),
        &cache,
    ) {
        Ok(_) => panic!("expected missing SNI on IP worker to fail closed"),
        Err(resp) => resp,
    };
    assert_eq!(err.status(), StatusCode::BAD_GATEWAY);
    assert_eq!(extract_error_code_from_response(&err), "backend_tls_failed");

    // 7. Strong client cache cap clears at MAX_POOL_TLS_CLIENTS.
    let dummy_client = Arc::new(http_client());
    {
        let mut map = tls_ctx.clients.lock();
        map.clear();
        for idx in 0..MAX_POOL_TLS_CLIENTS {
            let port = u16::try_from(10000 + idx).unwrap();
            map.insert(
                PoolTlsTarget::Pinned(SocketAddr::from(([127, 0, 0, 1], port))),
                Arc::clone(&dummy_client),
            );
        }
    }
    assert_eq!(tls_ctx.cached_client_count(), MAX_POOL_TLS_CLIENTS);
    let _ = outbound(
        ip_worker.as_ref(),
        "/v1/chat/completions",
        Some(&tls_scope),
        &cache,
    )
    .unwrap();
    assert_eq!(tls_ctx.cached_client_count(), 1);
}
