//! The provider profile a Chat or Responses request is dispatched under, beside the one request
//! validation read: every body here enters through the validated ingress, as a handler's does.

use axum::extract::FromRequest;
use openai_protocol::{profile::ProviderProfile, validated::ValidatedJson};

use super::*;
use crate::routers::grpc::testing::tool;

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

/// `body` as its handler takes it.
async fn validated<T>(body: serde_json::Value) -> T
where
    ValidatedJson<T>: FromRequest<(), Rejection = Response>,
{
    let request = http::Request::builder()
        .header("content-type", "application/json")
        .body(axum::body::Body::from(body.to_string()))
        .expect("an http request");
    match ValidatedJson::<T>::from_request(request, &()).await {
        Ok(ValidatedJson(body)) => body,
        Err(refused) => panic!("validation refused {body}: {}", refused.status()),
    }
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
    let chat: ChatCompletionRequest = validated(json!({
        "model": model,
        "messages": [{"role": "user", "content": "hi"}],
        "reasoning_effort": "minimal",
    }))
    .await;
    let response = router
        .route_chat(None, &tenant, Arc::new(chat), model)
        .await;
    assert_eq!(response.status(), StatusCode::OK, "{model}: chat");
    let chat_prompt = prompt_sent(seen).expect("the chat reached the engine");

    let mut responses_prompts = [false, true].map(|_| Vec::new());
    for (prompt, stream) in responses_prompts.iter_mut().zip([false, true]) {
        let body: ResponsesRequest = validated(json!({
            "model": model, "input": "hi", "stream": stream, "reasoning": {"effort": "minimal"},
        }))
        .await;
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
    let body: ResponsesRequest = validated(json!({
        "model": model,
        "input": [
            {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "hi"}]},
            {"type": "function_call_output", "call_id": "call_orphan", "output": "ok"}
        ]
    }))
    .await;
    let status = router
        .route_responses(None, &tenant, body, model)
        .await
        .status();
    (status, prompt_sent(seen).is_some())
}

/// Whether the engine was sent a constraint for a chat of `model` that requires a call of the one
/// tool its system message declares, a request validation takes under the Kimi profile alone;
/// `None` where the chat did not reach the engine.
async fn required_call_constraint(router: &GrpcRouter, seen: &Seen, model: &str) -> Option<bool> {
    let tenant = TenantRequestMeta::new(TenantKey::new("test-tenant"));
    let chat: ChatCompletionRequest = validated(json!({
        "model": model,
        "messages": [
            {"role": "system", "content": "", "tools": [tool("get_weather")]},
            {"role": "user", "content": "weather?"}
        ],
        "tool_choice": "required",
    }))
    .await;
    let response = router
        .route_chat(None, &tenant, Arc::new(chat), model)
        .await;
    axum::body::to_bytes(response.into_body(), usize::MAX)
        .await
        .expect("body");
    let request = seen.lock().expect("the recorded request").take()?;
    Some(request.sampling_params?.constraint.is_some())
}

/// A name only a worker's card declares, of a served name the configuration does not know, is
/// read as a configured alias of the same names is: one named for a vendor gives its served
/// model that vendor's profile (MiniMax hands its template `low` for `minimal`; DeepSeek refuses
/// a tool result no call issued), and one named for an OpenAI model binds nothing.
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

/// An alias of a name that is a configured alias itself is dispatched as that name alone reads
/// as a served model, which is how request validation reads it: the default profile hands the
/// template `minimal`.
#[tokio::test]
async fn an_alias_of_an_alias_is_dispatched_as_its_served_name_alone_reads() {
    // Names unique to this test: the alias table is process-wide.
    const FAST: &str = "alias-chain/fast";
    const PROD: &str = "alias-chain/prod";
    ProviderProfile::register_model_aliases([(PROD, "alias-chain/MiniMax-M3"), (FAST, PROD)]);

    let ctx = grpc_ctx(regular_routing_mode()).await;
    let seen = Seen::default();
    serve(&ctx, &seen, ModelCard::new(PROD).with_alias(FAST)).await;
    let router = GrpcRouter::new(&ctx, Mode::Regular).expect("regular router");

    assert_eq!(
        minimal_effort_prompts(&router, &seen, FAST).await,
        [[EFFORT_ID, MINIMAL_ID]; 3].map(Vec::from)
    );
}

/// A name a worker serves beside a configured alias of it is dispatched under the profile request
/// validation read for it, the alias's: MiniMax hands its template `low`, DeepSeek refuses the
/// tool result, and the call Kimi's validation let a system message's tool require is constrained.
#[tokio::test]
async fn a_name_served_beside_a_configured_alias_of_it_is_dispatched_as_it_was_validated() {
    // Names unique to this test: the alias table is process-wide.
    const BESIDE_MINIMAX: &str = "served-beside-an-alias-of-minimax";
    const BESIDE_DEEPSEEK: &str = "served-beside-an-alias-of-deepseek";
    const BESIDE_KIMI: &str = "served-beside-an-alias-of-kimi";
    ProviderProfile::register_model_aliases([
        (BESIDE_MINIMAX, "MiniMax-M3"),
        (BESIDE_DEEPSEEK, "deepseek-v4-pro"),
        (BESIDE_KIMI, "kimi-k3"),
    ]);

    let ctx = grpc_ctx(regular_routing_mode()).await;
    let seen = Seen::default();
    for served in [BESIDE_MINIMAX, BESIDE_DEEPSEEK, BESIDE_KIMI] {
        serve(&ctx, &seen, ModelCard::new(served)).await;
    }
    let router = GrpcRouter::new(&ctx, Mode::Regular).expect("regular router");

    let observed = (
        minimal_effort_prompts(&router, &seen, BESIDE_MINIMAX).await,
        orphan_tool_result(&router, &seen, BESIDE_DEEPSEEK).await,
        required_call_constraint(&router, &seen, BESIDE_KIMI).await,
    );
    assert_eq!(
        observed,
        (
            [[EFFORT_ID, LOW_ID]; 3].map(Vec::from),
            (StatusCode::BAD_REQUEST, false),
            Some(true),
        )
    );
}
