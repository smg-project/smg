use std::sync::Arc;

use axum::http::StatusCode;
use openai_protocol::model_card::ModelCard;
use serde_json::json;
use smg_worker::{
    identity::basic::{BasicWorker, ConnectionMode, RuntimeType, Worker as _, WorkerType},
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
            .pipeline
            .check_inference_pool_scope(Some(&scoped("pool-a")), "m")
            .is_ok());
        assert!(router
            .pipeline
            .check_inference_pool_scope(Some(&scoped("pool-empty")), "m")
            .is_err());
        assert_eq!(reads.load(Ordering::Relaxed), 0, "{unscoped} unscoped");
    }
}

fn generate_body() -> GenerateRequest {
    serde_json::from_value(json!({"input_ids": [1, 2, 3]})).expect("generate request")
}

#[cfg(all(
    feature = "jemalloc-stats",
    not(target_env = "msvc"),
    not(target_env = "musl")
))]
#[tokio::test]
async fn a_model_less_generate_copies_no_more_names_at_512_models_than_at_8() {
    use futures::FutureExt;

    use crate::routers::grpc::testing::bytes_allocated_during;

    let mut allocated = Vec::new();
    for models in [8, 512] {
        let ctx = grpc_ctx(regular_routing_mode()).await;
        for at in 0..models {
            let card = ModelCard::new(format!("model-{at:04}"));
            ctx.worker_registry
                .register(Arc::new(grpc_worker(9000 + at, card, None)))
                .expect("register");
        }
        let router = GrpcRouter::new(&ctx, Mode::Regular).expect("regular router");
        let meta = TenantRequestMeta::new(TenantKey::new("tenant-a"));
        let refused = || {
            let answer = router.route_generate(None, &meta, generate_body(), UNKNOWN_MODEL_ID);
            let answer = answer.now_or_never().expect("a refusal waits for nothing");
            assert_eq!(answer.status(), StatusCode::NOT_FOUND);
        };
        // The first refusals fill what the process keeps.
        refused();
        refused();
        allocated.push(bytes_allocated_during(refused));
    }
    // A name takes 10 bytes and its `String` 24, so 504 more of them take over 17,000.
    assert!(
        allocated[1] < allocated[0] + 1_000,
        "{allocated:?} bytes at 8 and at 512 models"
    );
}

#[tokio::test]
async fn a_model_less_generate_goes_to_the_one_model_served() {
    let (model, other, untagged) = ("model-a", "model-b", UNKNOWN_MODEL_ID);
    // A model that is served answers for its tokenizer, which no case loads.
    let (served_model, unserved) = ("tokenizer_not_ready", "model_not_found");
    for (served, named, code) in [
        (vec![model], model, served_model),
        (vec![model, untagged], model, served_model),
        (vec![untagged], untagged, served_model),
        (vec![model, other], untagged, unserved),
        (vec![model, other, untagged], untagged, served_model),
    ] {
        let ctx = grpc_ctx(regular_routing_mode()).await;
        for (at, id) in served.iter().enumerate() {
            let worker = grpc_worker(9000 + at, ModelCard::new(*id), None);
            worker.set_status(openai_protocol::worker::WorkerStatus::NotReady);
            ctx.worker_registry
                .register(Arc::new(worker))
                .expect("register");
        }
        let router = GrpcRouter::new(&ctx, Mode::Regular).expect("regular router");
        let meta = TenantRequestMeta::new(TenantKey::new("tenant-a"));
        let answer = router
            .route_generate(None, &meta, generate_body(), UNKNOWN_MODEL_ID)
            .await;
        let answered = error::extract_error_code_from_response(&answer).to_owned();
        assert_eq!(answered, code, "{served:?}");
        let body = axum::body::to_bytes(answer.into_body(), usize::MAX).await;
        let body = String::from_utf8(body.expect("a body").to_vec()).expect("text");
        assert!(
            body.contains(&format!("'{named}'")),
            "{served:?} answers for '{named}': {body}"
        );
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
