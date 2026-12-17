use std::sync::Arc;

use axum::http::StatusCode;
use openai_protocol::model_card::ModelCard;
use serde_json::json;
use smg_worker::{
    identity::basic::{BasicWorker, ConnectionMode, RuntimeType, WorkerType},
    inference_pool::{INFERENCE_POOL_DISCOVERY_PROVIDER, INFERENCE_POOL_LABEL},
    labels::DISCOVERY_PROVIDER_LABEL,
    test_support::no_health_check,
};

use super::*;
use crate::{
    config::test_support::regular_routing_mode,
    routers::grpc::{backend_client::BasicWorkerBuilder, testing::grpc_ctx},
    tenant::TenantKey,
};

fn grpc_worker(port: usize, card: ModelCard, pool: Option<&str>) -> BasicWorker {
    let mut builder = BasicWorkerBuilder::new(format!("grpc://127.0.0.1:{port}"))
        .model(card)
        .worker_type(WorkerType::Regular)
        .connection_mode(ConnectionMode::Grpc)
        .runtime_type(RuntimeType::Vllm)
        .health_config(no_health_check());
    if let Some(pool) = pool {
        builder = builder
            .label(INFERENCE_POOL_LABEL, pool)
            .label(DISCOVERY_PROVIDER_LABEL, INFERENCE_POOL_DISCOVERY_PROVIDER);
    }
    builder.build()
}

/// The scoped worker stands last, behind the model's unscoped ones.
#[cfg(feature = "gateway-api")]
#[tokio::test]
async fn an_inference_pool_check_reads_no_worker_at_any_fleet_size() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use smg_worker::inference_pool::InferencePoolKey;

    use crate::routers::{
        common::snapshot::test_support::counted, inference_pool::InferencePoolScope,
    };

    let scoped = |pool: &str| {
        let key = InferencePoolKey::new("ml", pool).expect("pool key");
        TenantRequestMeta::new(TenantKey::new("tenant-a"))
            .with_extension(Arc::new(InferencePoolScope::new(key, None)))
    };
    for unscoped in [8, 512] {
        let ctx = grpc_ctx(regular_routing_mode()).await;
        let reads = Arc::new(AtomicUsize::new(0));
        for port in 0..=unscoped {
            let pool = (port == unscoped).then_some("ml/pool-a");
            let worker = grpc_worker(9000 + port, ModelCard::new("m"), pool);
            ctx.worker_registry
                .register(counted(worker, Arc::clone(&reads)))
                .expect("register");
        }
        let router = GrpcRouter::new(&ctx, Mode::Regular).expect("regular router");
        reads.store(0, Ordering::Relaxed);
        assert!(router
            .check_inference_pool_scope(&scoped("pool-a"), "m")
            .is_ok());
        assert!(router
            .check_inference_pool_scope(&scoped("pool-empty"), "m")
            .is_err());
        assert_eq!(reads.load(Ordering::Relaxed), 0, "{unscoped} unscoped");
    }
}

#[tokio::test]
async fn a_count_by_an_alias_keeps_the_models_labels_under_its_canonical_id() {
    let ctx = grpc_ctx(regular_routing_mode()).await;
    let tokenizer: Arc<dyn llm_tokenizer::traits::Tokenizer> = Arc::new(
        llm_tokenizer::mock::MockTokenizer::new().with_deferred_chat_ids(vec![11, 12, 13]),
    );
    ctx.tokenizer_registry
        .load("m", "m", "mock", || async move { Ok(tokenizer) })
        .await
        .expect("register tokenizer");
    let card = ModelCard::new("m").with_alias("m-alias");
    ctx.worker_registry
        .register(Arc::new(grpc_worker(9000, card, None)))
        .expect("register");
    let router = GrpcRouter::new(&ctx, Mode::Regular).expect("regular router");

    // A tool with no description asks the model's labels.
    let body = serde_json::from_value(json!({
        "model": "m-alias",
        "messages": [{"role": "user", "content": "hi"}],
        "tools": [{"name": "lookup", "input_schema": {"type": "object"}}]
    }))
    .expect("count request");
    let meta = TenantRequestMeta::new(TenantKey::new("tenant-a"));
    let response = router
        .route_messages_count_tokens(None, &meta, body, "m-alias")
        .await;
    assert_eq!(response.status(), StatusCode::OK);

    let snapshot = ctx
        .worker_registry
        .model_routing_snapshot("m")
        .expect("model snapshot");
    assert!(snapshot
        .labels("m", |_| panic!("the count kept no labels"))
        .is_some());
}
