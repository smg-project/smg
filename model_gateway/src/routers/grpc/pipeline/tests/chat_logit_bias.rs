use super::*;
use crate::routers::grpc::mode::Mode;

async fn pipeline_over(
    tokenizer_registry: Arc<TokenizerRegistry>,
) -> (RequestPipeline, Arc<SharedComponents>, GatedScheduler) {
    let scheduler = GatedScheduler::default();
    let port = spawn_stub(scheduler.clone()).await;
    let worker_registry = Arc::new(WorkerRegistry::new());
    register_worker(&worker_registry, port, WorkerType::Regular);
    let deps = PipelineDeps::new(
        worker_registry.clone(),
        Arc::new(PolicyRegistry::new(PolicyConfig::Random)),
        None,
        None,
        Duration::from_secs(60),
    );
    let pipeline =
        RequestPipeline::build(Endpoint::Chat, Mode::Regular, &deps).expect("a chat pipeline");
    let components = shared_components(tokenizer_registry, worker_registry, false);
    (pipeline, components, scheduler)
}

async fn mock_tokenizer_registry() -> Arc<TokenizerRegistry> {
    let registry = Arc::new(TokenizerRegistry::new());
    let tokenizer = Arc::new(MockTokenizer::new()) as Arc<dyn Tokenizer>;
    registry
        .load(
            "tokenizer-id",
            MODEL,
            "test",
            || async move { Ok(tokenizer) },
        )
        .await
        .expect("load mock tokenizer");
    registry
}

fn chat_with_bias(bias: serde_json::Value) -> serde_json::Value {
    serde_json::json!({
        "model": MODEL,
        "messages": [{"role": "user", "content": "hi"}],
        "max_tokens": 8,
        "logit_bias": bias,
    })
}

fn bias_seen(scheduler: &GatedScheduler) -> Vec<ReceivedBias> {
    scheduler
        .seen_logit_bias
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .clone()
}

#[tokio::test]
async fn a_chat_request_s_logit_bias_reaches_the_engine() {
    let (pipeline, components, scheduler) = pipeline_over(mock_tokenizer_registry().await).await;
    let (status, body) = chat_error_body(
        &pipeline,
        components,
        chat_with_bias(serde_json::json!({"1": -100})),
    )
    .await;
    assert_eq!(status, http::StatusCode::OK, "{body}");
    assert_eq!(bias_seen(&scheduler), vec![vec![("1".to_string(), -100.0)]]);
}

#[tokio::test]
async fn a_chat_request_s_logit_bias_waits_for_the_model_s_tokenizer() {
    let (pipeline, components, scheduler) = pipeline_over(Arc::new(TokenizerRegistry::new())).await;
    let (status, body) = chat_error_body(
        &pipeline,
        components,
        chat_with_bias(serde_json::json!({"1": -100})),
    )
    .await;
    assert_eq!(status, http::StatusCode::SERVICE_UNAVAILABLE, "{body}");
    assert_eq!(body["error"]["code"], "tokenizer_not_ready", "{body}");
    let message = body["error"]["message"].as_str().expect("message");
    assert!(message.contains("is not registered yet"), "{message}");
    assert!(
        bias_seen(&scheduler).is_empty(),
        "the engine saw no request"
    );
}

#[tokio::test]
async fn a_chat_request_s_logit_bias_key_past_the_model_is_refused_before_the_engine() {
    let unknown = MockTokenizer::new().vocab_size() as u32 + 7;
    let (pipeline, components, scheduler) = pipeline_over(mock_tokenizer_registry().await).await;
    let (status, body) = chat_error_body(
        &pipeline,
        components,
        chat_with_bias(serde_json::json!({unknown.to_string(): -100})),
    )
    .await;
    assert_eq!(status, http::StatusCode::BAD_REQUEST, "{body}");
    assert_eq!(body["error"]["code"], "logit_bias_invalid_key", "{body}");
    let message = body["error"]["message"].as_str().expect("message");
    assert!(
        message.contains(&format!("'{unknown}' is not a token of this model")),
        "{message}"
    );
    assert!(
        bias_seen(&scheduler).is_empty(),
        "the engine saw no request"
    );
}

#[tokio::test]
async fn a_chat_request_s_stop_token_id_past_the_model_is_refused_before_the_engine() {
    let unknown = MockTokenizer::new().vocab_size() as u32 + 7;
    let (pipeline, components, scheduler) = pipeline_over(mock_tokenizer_registry().await).await;
    let (status, body) = chat_error_body(
        &pipeline,
        components,
        serde_json::json!({
            "model": MODEL,
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 8,
            "stop_token_ids": [unknown],
        }),
    )
    .await;
    assert_eq!(status, http::StatusCode::BAD_REQUEST, "{body}");
    assert_eq!(body["error"]["code"], "stop_token_ids_invalid_id", "{body}");
    let message = body["error"]["message"].as_str().expect("message");
    assert!(
        message.contains(&format!("'{unknown}' is not a token of this model")),
        "{message}"
    );
    assert!(
        bias_seen(&scheduler).is_empty(),
        "the engine saw no request"
    );
}
