use std::sync::Arc;

use axum::http::StatusCode;
use openai_protocol::model_card::ModelCard;
use smg_worker::{
    connection::backend_tls::BackendTlsPolicyConfig,
    identity::basic::{ConnectionMode, RuntimeType, WorkerType},
    inference_pool::{InferencePoolKey, INFERENCE_POOL_DISCOVERY_PROVIDER, INFERENCE_POOL_LABEL},
    labels::DISCOVERY_PROVIDER_LABEL,
    test_support::no_health_check,
};

use super::{
    tests::{prepared_ctx, regular_stage},
    *,
};
use crate::{
    config::types::PolicyConfig,
    middleware::TenantRequestMeta,
    routers::{
        error::extract_error_code_from_response,
        grpc::backend_client::BasicWorkerBuilder,
        inference_pool::{InferencePoolScope, PoolTlsContext},
    },
    tenant::TenantKey,
};

const MODEL: &str = "test-model";

fn grpc_worker(url: &str, pool: Option<&str>) -> Arc<dyn Worker> {
    let mut b = BasicWorkerBuilder::new(url)
        .model(ModelCard::new(MODEL))
        .worker_type(WorkerType::Regular)
        .connection_mode(ConnectionMode::Grpc)
        .runtime_type(RuntimeType::Vllm)
        .health_config(no_health_check());
    if let Some(pool) = pool {
        b = b
            .label(INFERENCE_POOL_LABEL, pool)
            .label(DISCOVERY_PROVIDER_LABEL, INFERENCE_POOL_DISCOVERY_PROVIDER);
    }
    Arc::new(b.build())
}

fn scoped_meta(scope: Arc<InferencePoolScope>) -> TenantRequestMeta {
    TenantRequestMeta::new(TenantKey::new("tenant-a")).with_extension(scope)
}

#[tokio::test]
async fn regular_grpc_selection_restricts_to_scoped_inference_pool_and_fails_closed_when_empty() {
    let registry = Arc::new(WorkerRegistry::new());
    registry
        .register(grpc_worker("grpc://127.0.0.1:9101", Some("ml/pool-a")))
        .unwrap();
    registry
        .register(grpc_worker("grpc://127.0.0.1:9102", Some("ml/pool-b")))
        .unwrap();
    registry
        .register(grpc_worker("grpc://127.0.0.1:9103", None))
        .unwrap();

    let stage = regular_stage(Arc::clone(&registry));
    let scope_a = Arc::new(InferencePoolScope::new(
        InferencePoolKey::new("ml", "pool-a").unwrap(),
        None,
    ));

    for _ in 0..10 {
        let mut ctx = prepared_ctx(Arc::clone(&registry), None);
        ctx.input.tenant_request_meta = Some(scoped_meta(Arc::clone(&scope_a)));
        stage
            .execute(&mut ctx)
            .await
            .expect("pool-a worker selected");
        match ctx.state.workers.as_ref().expect("selection stored") {
            WorkerSelection::Single { worker } => {
                assert_eq!(worker.url(), "grpc://127.0.0.1:9101");
            }
            WorkerSelection::Disaggregated { .. } => panic!("expected regular single selection"),
        }
    }

    // Empty pool -> 503 inference_pool_unavailable.
    let scope_empty = Arc::new(InferencePoolScope::new(
        InferencePoolKey::new("ml", "pool-empty").unwrap(),
        None,
    ));
    let mut ctx = prepared_ctx(Arc::clone(&registry), None);
    ctx.input.tenant_request_meta = Some(scoped_meta(scope_empty));
    let err = stage.execute(&mut ctx).await.unwrap_err();
    assert_eq!(err.status(), StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(
        extract_error_code_from_response(&err),
        "inference_pool_unavailable"
    );
}

#[tokio::test]
async fn grpc_pd_and_epd_modes_reject_inference_pool_scope_with_503() {
    let registry = Arc::new(WorkerRegistry::new());
    let policies = Arc::new(PolicyRegistry::new(PolicyConfig::RoundRobin));
    let scope = Arc::new(InferencePoolScope::new(
        InferencePoolKey::new("ml", "pool-a").unwrap(),
        None,
    ));

    for mode in [
        WorkerSelectionMode::PrefillDecode,
        WorkerSelectionMode::EncodePrefillDecode,
    ] {
        let stage =
            WorkerSelectionStage::new(Arc::clone(&registry), Arc::clone(&policies), mode, None);
        let mut ctx = prepared_ctx(Arc::clone(&registry), None);
        ctx.input.tenant_request_meta = Some(scoped_meta(Arc::clone(&scope)));
        let err = stage.execute(&mut ctx).await.unwrap_err();
        assert_eq!(err.status(), StatusCode::SERVICE_UNAVAILABLE, "{mode:?}");
        assert_eq!(
            extract_error_code_from_response(&err),
            "inference_pool_unsupported_mode",
            "{mode:?}"
        );
    }
}

#[tokio::test]
async fn grpc_regular_selection_rejects_backend_tls_scope_with_502() {
    let registry = Arc::new(WorkerRegistry::new());
    registry
        .register(grpc_worker("grpc://127.0.0.1:9101", Some("ml/pool-a")))
        .unwrap();

    let stage = regular_stage(Arc::clone(&registry));
    let tls = Arc::new(
        PoolTlsContext::new(BackendTlsPolicyConfig {
            ca_certificates: vec![],
            use_well_known_roots: true,
            sni_hostname: Some("backend.internal".to_string()),
            subject_alt_names: vec![],
            client_identity: None,
        })
        .unwrap(),
    );
    let scope = Arc::new(InferencePoolScope::new(
        InferencePoolKey::new("ml", "pool-a").unwrap(),
        Some(tls),
    ));

    let mut ctx = prepared_ctx(Arc::clone(&registry), None);
    ctx.input.tenant_request_meta = Some(scoped_meta(scope));
    let err = stage.execute(&mut ctx).await.unwrap_err();
    assert_eq!(err.status(), StatusCode::BAD_GATEWAY);
    assert_eq!(
        extract_error_code_from_response(&err),
        "backend_tls_unsupported"
    );
}

#[tokio::test]
async fn grpc_scoped_context_length_exceeded_returns_400_despite_larger_worker_in_other_pool() {
    let registry = Arc::new(WorkerRegistry::new());
    let small_a = BasicWorkerBuilder::new("grpc://127.0.0.1:9201")
        .model(ModelCard::new(MODEL).with_context_length(16))
        .worker_type(WorkerType::Regular)
        .connection_mode(ConnectionMode::Grpc)
        .runtime_type(RuntimeType::Vllm)
        .health_config(no_health_check())
        .label(INFERENCE_POOL_LABEL, "ml/pool-a")
        .label(DISCOVERY_PROVIDER_LABEL, INFERENCE_POOL_DISCOVERY_PROVIDER)
        .build();
    let large_b = BasicWorkerBuilder::new("grpc://127.0.0.1:9202")
        .model(ModelCard::new(MODEL).with_context_length(64))
        .worker_type(WorkerType::Regular)
        .connection_mode(ConnectionMode::Grpc)
        .runtime_type(RuntimeType::Vllm)
        .health_config(no_health_check())
        .label(INFERENCE_POOL_LABEL, "ml/pool-b")
        .label(DISCOVERY_PROVIDER_LABEL, INFERENCE_POOL_DISCOVERY_PROVIDER)
        .build();
    registry.register(Arc::new(small_a)).unwrap();
    registry.register(Arc::new(large_b)).unwrap();

    let stage = regular_stage(Arc::clone(&registry));
    let scope_a = Arc::new(InferencePoolScope::new(
        InferencePoolKey::new("ml", "pool-a").unwrap(),
        None,
    ));

    let mut ctx = prepared_ctx(Arc::clone(&registry), None);
    ctx.state.preparation = Some(PreparationOutput::Generate {
        original_text: None,
        token_ids: vec![1; 24],
    });
    ctx.input.tenant_request_meta = Some(scoped_meta(scope_a));

    let err = stage.execute(&mut ctx).await.unwrap_err();
    assert_eq!(err.status(), StatusCode::BAD_REQUEST);
    assert_eq!(
        extract_error_code_from_response(&err),
        "context_length_exceeded"
    );
}
