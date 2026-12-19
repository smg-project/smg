//! The provider profile of a Chat or Responses request follows the model the request resolves to.

use openai_protocol::profile::ProviderProfile;

use super::*;

const EFFORT_ID: u32 = 200;
const MINIMAL_ID: u32 = 201;
const LOW_ID: u32 = 202;

type Seen = Arc<std::sync::Mutex<Option<ts::GenerateRequest>>>;

/// A worker of `card`'s model whose engine records its request in `seen`, and the model's
/// tokenizer: a prompt is `effort` and the effort the template was handed, one id a word.
async fn serve(ctx: &AppContext, seen: &Seen, card: ModelCard) {
    let tokenizer: Arc<dyn llm_tokenizer::traits::Tokenizer> = Arc::new(
        llm_tokenizer::mock::MockTokenizer::new()
            .with_chat_template("effort {{ reasoning_effort }}")
            .expect("chat template")
            .with_tokens(&[
                ("effort", EFFORT_ID),
                ("minimal", MINIMAL_ID),
                ("low", LOW_ID),
                ("ok", 11),
            ]),
    );
    ctx.tokenizer_registry
        .load(&card.id, &card.id, "mock", || async move { Ok(tokenizer) })
        .await
        .expect("register the tokenizer");
    let port = spawn_recording_engine(Arc::clone(seen), None).await;
    let url = format!("grpc://127.0.0.1:{port}");
    register_worker(ctx, &url, WorkerType::Regular, card);
}

/// The prompt the engine was sent last, if it was asked since the last read.
fn prompt_sent(seen: &Seen) -> Option<Vec<u32>> {
    let request = seen.lock().expect("the recorded request").take()?;
    Some(request.tokenized.expect("a tokenized prompt").input_ids)
}

/// The prompts the engine is sent for a `minimal` effort of `model`: on the chat route, then on
/// the Responses route, plain and streamed.
async fn minimal_effort_prompts(router: &GrpcRouter, seen: &Seen, model: &str) -> [Vec<u32>; 3] {
    let tenant = TenantRequestMeta::new(TenantKey::new("test-tenant"));
    let chat: ChatCompletionRequest = serde_json::from_value(json!({
        "model": model,
        "messages": [{"role": "user", "content": "hi"}],
        "reasoning_effort": "minimal",
    }))
    .expect("chat request");
    let response = router
        .route_chat(None, &tenant, Arc::new(chat), model)
        .await;
    assert_eq!(response.status(), StatusCode::OK, "{model}: chat");
    let chat_prompt = prompt_sent(seen).expect("the chat reached the engine");

    let mut responses_prompts = [false, true].map(|_| Vec::new());
    for (prompt, stream) in responses_prompts.iter_mut().zip([false, true]) {
        let body: ResponsesRequest = serde_json::from_value(json!({
            "model": model, "input": "hi", "stream": stream, "reasoning": {"effort": "minimal"},
        }))
        .expect("responses request");
        let response = router.route_responses(None, &tenant, body, model).await;
        assert_eq!(
            response.status(),
            StatusCode::OK,
            "{model}: stream={stream}"
        );
        // A stream is read to its end before the engine's record is.
        axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .expect("body");
        *prompt = prompt_sent(seen).expect("the response reached the engine");
    }
    let [plain, streamed] = responses_prompts;
    [chat_prompt, plain, streamed]
}

/// The status of a Responses request for `model` whose input holds a tool result no call issued,
/// and whether it reached the engine.
async fn orphan_tool_result(router: &GrpcRouter, seen: &Seen, model: &str) -> (StatusCode, bool) {
    let tenant = TenantRequestMeta::new(TenantKey::new("test-tenant"));
    let body: ResponsesRequest = serde_json::from_value(json!({
        "model": model,
        "input": [
            {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "hi"}]},
            {"type": "function_call_output", "call_id": "call_orphan", "output": "ok"}
        ]
    }))
    .expect("responses request");
    let status = router
        .route_responses(None, &tenant, body, model)
        .await
        .status();
    (status, prompt_sent(seen).is_some())
}

/// A name only a worker's card declares is read as a configured alias of the same names is: one
/// named for a vendor gives its served model that vendor's profile (MiniMax hands its template
/// `low` for `minimal`; DeepSeek refuses a tool result no call issued), and one named for an
/// OpenAI model binds nothing.
#[tokio::test]
async fn a_card_alias_named_for_a_vendor_gives_its_model_that_vendors_profile() {
    const MINIMAX_NAME: &str = "card-alias/MiniMax-M3";
    const DEEPSEEK_NAME: &str = "card-alias/deepseek-v4-pro";
    const OPENAI_NAME: &str = "gpt-4o-card-alias";

    let ctx = grpc_ctx(regular_routing_mode()).await;
    let seen = Seen::default();
    for (served, alias) in [
        ("card-alias/served-one", MINIMAX_NAME),
        ("card-alias/served-two", DEEPSEEK_NAME),
        ("card-alias/served-three", OPENAI_NAME),
    ] {
        serve(&ctx, &seen, ModelCard::new(served).with_alias(alias)).await;
    }
    let router = GrpcRouter::new(&ctx, Mode::Regular).expect("regular router");

    let observed = (
        minimal_effort_prompts(&router, &seen, MINIMAX_NAME).await,
        orphan_tool_result(&router, &seen, DEEPSEEK_NAME).await,
        orphan_tool_result(&router, &seen, OPENAI_NAME).await,
    );
    assert_eq!(
        observed,
        (
            [[EFFORT_ID, LOW_ID]; 3].map(Vec::from),
            (StatusCode::BAD_REQUEST, false),
            (StatusCode::OK, true),
        )
    );
}

/// A model a worker serves under its own name keeps that name's profile beside a configured
/// alias of the same name for another vendor's model, which the worker registry never follows.
#[tokio::test]
async fn a_served_model_keeps_its_own_profile_beside_a_configured_alias_of_its_name() {
    // Names unique to this test: the alias table is process-wide.
    const BESIDE_MINIMAX: &str = "served-beside-an-alias-of-minimax";
    const BESIDE_DEEPSEEK: &str = "served-beside-an-alias-of-deepseek";
    ProviderProfile::register_model_aliases([
        (BESIDE_MINIMAX, "MiniMax-M3"),
        (BESIDE_DEEPSEEK, "deepseek-v4-pro"),
    ]);

    let ctx = grpc_ctx(regular_routing_mode()).await;
    let seen = Seen::default();
    for served in [BESIDE_MINIMAX, BESIDE_DEEPSEEK] {
        serve(&ctx, &seen, ModelCard::new(served)).await;
    }
    let router = GrpcRouter::new(&ctx, Mode::Regular).expect("regular router");

    let observed = (
        minimal_effort_prompts(&router, &seen, BESIDE_MINIMAX).await,
        orphan_tool_result(&router, &seen, BESIDE_DEEPSEEK).await,
    );
    assert_eq!(
        observed,
        (
            [[EFFORT_ID, MINIMAL_ID]; 3].map(Vec::from),
            (StatusCode::OK, true)
        )
    );
}
