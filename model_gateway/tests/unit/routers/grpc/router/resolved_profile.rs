//! gRPC Chat and Responses profile routing through `ValidatedJson`.

use axum::extract::FromRequest;
use llm_tokenizer::encoders::kimi_k3_xtml;
use openai_protocol::{profile::ProviderProfile, validated::ValidatedJson};

use super::*;
use crate::routers::{common::lora, grpc::testing::tool};

const EFFORT_ID: u32 = 200;
const MINIMAL_ID: u32 = 201;
const LOW_ID: u32 = 202;
const HIGH_ID: u32 = 203;
const MAX_ID: u32 = 204;

type Seen = Arc<std::sync::Mutex<Option<ts::GenerateRequest>>>;

async fn serve(ctx: &AppContext, seen: &Seen, card: ModelCard) {
    serve_role(ctx, seen, card, WorkerType::Regular).await;
}

async fn serve_role(ctx: &AppContext, seen: &Seen, card: ModelCard, role: WorkerType) {
    let tokenizer: Arc<dyn llm_tokenizer::traits::Tokenizer> = Arc::new(
        llm_tokenizer::mock::MockTokenizer::new()
            .with_chat_template("effort {{ reasoning_effort }}")
            .expect("chat template")
            .with_tokens(&[
                ("effort", EFFORT_ID),
                ("minimal", MINIMAL_ID),
                ("low", LOW_ID),
                ("medium", 205),
                ("high", HIGH_ID),
                ("xhigh", 206),
                ("max", MAX_ID),
                ("ok", 11),
            ]),
    );
    ctx.tokenizer_registry
        .load(&card.id, &card.id, "mock", || async move { Ok(tokenizer) })
        .await
        .expect("register the tokenizer");
    let port = spawn_recording_engine(Arc::clone(seen), None).await;
    let url = format!("grpc://127.0.0.1:{port}");
    register_worker(ctx, &url, role, card);
}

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

fn prompt_sent(seen: &Seen) -> Option<Vec<u32>> {
    let request = seen.lock().expect("the recorded request").take()?;
    Some(request.tokenized.expect("a tokenized prompt").input_ids)
}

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
        axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .expect("body");
        *prompt = prompt_sent(seen).expect("the response reached the engine");
    }
    let [plain, streamed] = responses_prompts;
    [chat_prompt, plain, streamed]
}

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

#[tokio::test]
async fn an_alias_of_an_alias_is_dispatched_as_its_served_name_alone_reads() {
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

#[tokio::test]
async fn a_name_served_beside_a_configured_alias_of_it_is_dispatched_as_it_was_validated() {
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

#[tokio::test]
async fn an_inactive_configured_alias_does_not_disable_responses_tool_history_validation() {
    const FAST: &str = "inactive-cfg/fast";
    const KIMI_TO_MINIMAX: &str = "inactive-cfg/kimi-k3";
    const SERVED: &str = "inactive-cfg/gpt-4o";
    ProviderProfile::register_model_aliases([
        (FAST, "inactive-cfg/MiniMax-M3"),
        (KIMI_TO_MINIMAX, "inactive-cfg/MiniMax-M3"),
    ]);

    let ctx = grpc_ctx(regular_routing_mode()).await;
    let seen = Seen::default();
    serve(
        &ctx,
        &seen,
        ModelCard::new(SERVED)
            .with_alias(FAST)
            .with_alias(KIMI_TO_MINIMAX),
    )
    .await;
    let router = GrpcRouter::new(&ctx, Mode::Regular).expect("regular router");

    assert_eq!(
        (
            orphan_tool_result(&router, &seen, FAST).await,
            orphan_tool_result(&router, &seen, KIMI_TO_MINIMAX).await,
        ),
        (
            (StatusCode::BAD_REQUEST, false),
            (StatusCode::BAD_REQUEST, false),
        )
    );
}

#[tokio::test]
async fn a_card_only_vendor_alias_keeps_its_required_tool_constraint_over_a_shadowed_alias() {
    const PROD: &str = "shadowed-card/prod";
    const CARD_KIMI: &str = "shadowed-card/kimi-k3";
    ProviderProfile::register_model_aliases([(PROD, "shadowed-card/MiniMax-M3")]);

    let ctx = grpc_ctx(regular_routing_mode()).await;
    let seen = Seen::default();
    serve(&ctx, &seen, ModelCard::new(PROD).with_alias(CARD_KIMI)).await;
    let router = GrpcRouter::new(&ctx, Mode::Regular).expect("regular router");

    assert_eq!(
        required_call_constraint(&router, &seen, CARD_KIMI).await,
        Some(true)
    );
}

#[tokio::test]
async fn an_inactive_kimi_mapping_rejects_unconstrainable_required_tool_choice() {
    const FAST: &str = "inactive-kimi/fast";
    const PROD: &str = "inactive-kimi/prod";
    ProviderProfile::register_model_aliases([(FAST, "inactive-kimi/kimi-k3"), (PROD, FAST)]);

    let ctx = grpc_ctx(regular_routing_mode()).await;
    let seen = Seen::default();
    serve(&ctx, &seen, ModelCard::new(PROD).with_alias(FAST)).await;
    let router = GrpcRouter::new(&ctx, Mode::Regular).expect("regular router");

    let tenant = TenantRequestMeta::new(TenantKey::new("test-tenant"));
    let chat: ChatCompletionRequest = validated(json!({
        "model": FAST,
        "messages": [
            {"role": "system", "content": "", "tools": [tool("get_weather")]},
            {"role": "user", "content": "weather?"}
        ],
        "tool_choice": "required",
    }))
    .await;
    let response = router.route_chat(None, &tenant, Arc::new(chat), FAST).await;
    let status = response.status();
    let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
        .await
        .expect("body");
    let payload: serde_json::Value = serde_json::from_slice(&bytes).expect("json body");
    assert_eq!(
        (
            status,
            payload["error"]["code"].as_str(),
            payload["error"]["param"].as_str(),
            prompt_sent(&seen).is_some(),
        ),
        (
            StatusCode::BAD_REQUEST,
            Some("tool_choice_requires_tools"),
            Some("tool_choice"),
            false,
        )
    );
}

#[tokio::test]
async fn a_lora_normalized_kimi_alias_rejects_unconstrainable_required_tool_choice() {
    const FAST_ADAPTER: &str = "lora-kimi/fast:adapter";
    const FAST: &str = "lora-kimi/fast";
    const PROD: &str = "lora-kimi/prod";
    ProviderProfile::register_model_aliases([
        (FAST_ADAPTER, "lora-kimi/kimi-k3"),
        (PROD, "lora-kimi/kimi-k3"),
    ]);

    let ctx = grpc_ctx(regular_routing_mode()).await;
    let worker = BasicWorkerBuilder::new("grpc://127.0.0.1:1")
        .worker_type(WorkerType::Regular)
        .connection_mode(ConnectionMode::Grpc)
        .runtime_type(RuntimeType::Sglang)
        .model(ModelCard::new(PROD).with_alias(FAST))
        .health_config(HealthCheckConfig {
            disable_health_check: true,
            ..Default::default()
        })
        .build();
    ctx.worker_registry
        .register(Arc::new(worker))
        .expect("register sglang worker");
    let router = GrpcRouter::new(&ctx, Mode::Regular).expect("regular router");

    let mut chat: ChatCompletionRequest = validated(json!({
        "model": FAST_ADAPTER,
        "messages": [
            {"role": "system", "content": "", "tools": [tool("get_weather")]},
            {"role": "user", "content": "weather?"}
        ],
        "tool_choice": "required",
    }))
    .await;
    let normalized = lora::normalize_model(
        &ctx.worker_registry,
        false,
        None,
        &mut chat.model,
        &mut chat.lora_path,
    )
    .expect("lora normalization")
    .expect("normalized base model");
    assert_eq!(normalized, FAST);

    let response = router
        .chat_request_for_pipeline(
            &TenantRequestMeta::new(TenantKey::new("test-tenant")),
            Arc::new(chat),
            &normalized,
        )
        .expect_err("unconstrainable forced tool choice must be rejected");
    let status = response.status();
    let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
        .await
        .expect("body");
    let payload: serde_json::Value = serde_json::from_slice(&bytes).expect("json body");
    assert_eq!(
        (
            status,
            payload["error"]["code"].as_str(),
            payload["error"]["param"].as_str(),
        ),
        (
            StatusCode::BAD_REQUEST,
            Some("tool_choice_requires_tools"),
            Some("tool_choice"),
        )
    );
}

#[tokio::test]
async fn a_glm52_worker_behind_a_shadowed_glm53_alias_keeps_minimal_effort_on_responses() {
    const FAST: &str = "shadowed-glm52/fast";
    const PROD: &str = "shadowed-glm52/prod";
    ProviderProfile::register_model_aliases([
        (FAST, PROD),
        ("shadowed-glm52/glm-5.2", PROD),
        (PROD, "shadowed-glm52/glm-5.3"),
    ]);

    let ctx = grpc_ctx(regular_routing_mode()).await;
    let seen = Seen::default();
    serve(&ctx, &seen, ModelCard::new(PROD).with_alias(FAST)).await;
    let router = GrpcRouter::new(&ctx, Mode::Regular).expect("regular router");

    let tenant = TenantRequestMeta::new(TenantKey::new("test-tenant"));
    let body: ResponsesRequest = validated(json!({
        "model": FAST,
        "input": "hi",
        "reasoning": {"effort": "minimal"},
    }))
    .await;
    let response = router.route_responses(None, &tenant, body, FAST).await;
    assert_eq!(response.status(), StatusCode::OK);
    assert_eq!(
        prompt_sent(&seen).expect("the response reached the engine"),
        vec![EFFORT_ID, MINIMAL_ID]
    );
}

#[tokio::test]
async fn a_glm53_card_alias_over_a_shadowed_alias_maps_responses_minimal_effort_to_low() {
    const PROD: &str = "shadowed-glm53/prod";
    const CARD_GLM53: &str = "shadowed-glm53/glm-5.3";
    ProviderProfile::register_model_aliases([(PROD, "shadowed-glm53/MiniMax-M3")]);

    let ctx = grpc_ctx(regular_routing_mode()).await;
    let seen = Seen::default();
    serve(&ctx, &seen, ModelCard::new(PROD).with_alias(CARD_GLM53)).await;
    let router = GrpcRouter::new(&ctx, Mode::Regular).expect("regular router");

    let tenant = TenantRequestMeta::new(TenantKey::new("test-tenant"));
    let mut prompts = Vec::new();
    for (effort, stream) in [
        ("minimal", false),
        ("minimal", true),
        ("medium", false),
        ("xhigh", false),
    ] {
        let body: ResponsesRequest = validated(json!({
            "model": CARD_GLM53,
            "input": "hi",
            "stream": stream,
            "reasoning": {"effort": effort},
        }))
        .await;
        let response = router
            .route_responses(None, &tenant, body, CARD_GLM53)
            .await;
        assert_eq!(
            response.status(),
            StatusCode::OK,
            "{effort} stream={stream}"
        );
        let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .expect("body");
        if !stream {
            let payload: serde_json::Value = serde_json::from_slice(&bytes).expect("json body");
            assert_eq!(payload["reasoning"]["effort"], effort);
        }
        prompts.push(prompt_sent(&seen).expect("the response reached the engine"));
    }
    assert_eq!(
        prompts,
        [
            vec![EFFORT_ID, LOW_ID],
            vec![EFFORT_ID, LOW_ID],
            vec![EFFORT_ID, HIGH_ID],
            vec![EFFORT_ID, MAX_ID],
        ]
    );
}

#[tokio::test]
async fn an_inactive_glm53_alias_chain_does_not_reject_glm52_chat_with_thinking_disabled() {
    const FAST: &str = "inactive-glm52/fast";
    const PROD: &str = "inactive-glm52/prod";
    const SERVED: &str = "inactive-glm52/glm-5.2";
    ProviderProfile::register_model_aliases([
        (FAST, PROD),
        ("inactive-glm52/glm-5.3", PROD),
        (PROD, "inactive-glm52/backup"),
    ]);

    let ctx = grpc_ctx(regular_routing_mode()).await;
    let seen = Seen::default();
    serve(&ctx, &seen, ModelCard::new(SERVED).with_alias(FAST)).await;
    let router = GrpcRouter::new(&ctx, Mode::Regular).expect("regular router");

    let tenant = TenantRequestMeta::new(TenantKey::new("test-tenant"));
    let chat: ChatCompletionRequest = validated(json!({
        "model": FAST,
        "messages": [{"role": "user", "content": "hi"}],
        "thinking": {"type": "disabled"},
    }))
    .await;
    let response = router.route_chat(None, &tenant, Arc::new(chat), FAST).await;
    assert_eq!(
        (response.status(), prompt_sent(&seen).is_some()),
        (StatusCode::OK, true)
    );
}

async fn tool_reference_chat(model: &str) -> ChatCompletionRequest {
    validated(json!({
        "model": model,
        "messages": [
            {"role": "user", "content": "Find a weather tool"},
            {"role": "assistant", "tool_calls": [
                {"id": "call_search", "type": "function", "function": {"name": "search", "arguments": "{}"}}
            ]},
            {"role": "tool", "tool_call_id": "call_search", "content": [
                {"type": "tool_reference", "name": "weather"}
            ]}
        ],
        "tools": [
            {"type": "function", "function": {"name": "search", "parameters": {"type": "object"}}},
            {"type": "function", "function": {"name": "weather", "parameters": {"type": "object"}}}
        ]
    }))
    .await
}

#[tokio::test]
async fn a_shadowed_flash_alias_chain_does_not_allow_tool_reference_on_glm52() {
    const CARD_GLM52: &str = "shadowed-flash/glm-5.2";
    const PROD: &str = "shadowed-flash/prod";
    const BACKUP: &str = "shadowed-flash/backup";
    ProviderProfile::register_model_aliases([
        (PROD, BACKUP),
        ("shadowed-flash/glm-5.3-flash", BACKUP),
        (BACKUP, "shadowed-flash/spare"),
    ]);

    let ctx = grpc_ctx(regular_routing_mode()).await;
    let seen = Seen::default();
    serve(&ctx, &seen, ModelCard::new(PROD).with_alias(CARD_GLM52)).await;
    let router = GrpcRouter::new(&ctx, Mode::Regular).expect("regular router");

    let tenant = TenantRequestMeta::new(TenantKey::new("test-tenant"));
    let chat = tool_reference_chat(CARD_GLM52).await;
    let response = router
        .route_chat(None, &tenant, Arc::new(chat), CARD_GLM52)
        .await;
    let status = response.status();
    let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
        .await
        .expect("body");
    let payload: serde_json::Value = serde_json::from_slice(&bytes).expect("json body");
    assert_eq!(
        (
            status,
            payload["error"]["code"].as_str(),
            prompt_sent(&seen).is_some(),
        ),
        (
            StatusCode::BAD_REQUEST,
            Some("unsupported_content_part"),
            false,
        )
    );
}

#[tokio::test]
async fn a_glm54_card_alias_allows_tool_reference_after_model_rewrite() {
    const CARD_GLM54: &str = "card-glm54/glm-5.4";
    const PROD: &str = "card-glm54/prod";

    let ctx = grpc_ctx(regular_routing_mode()).await;
    let seen = Seen::default();
    serve(&ctx, &seen, ModelCard::new(PROD).with_alias(CARD_GLM54)).await;
    let router = GrpcRouter::new(&ctx, Mode::Regular).expect("regular router");

    let tenant = TenantRequestMeta::new(TenantKey::new("test-tenant"));
    let chat = tool_reference_chat(CARD_GLM54).await;
    let response = router
        .route_chat(None, &tenant, Arc::new(chat), CARD_GLM54)
        .await;
    assert_eq!(
        (response.status(), prompt_sent(&seen).is_some()),
        (StatusCode::OK, true)
    );
}

#[tokio::test]
async fn a_shadowed_glm54_static_alias_does_not_allow_tool_reference_on_glm52() {
    const CARD_GLM52: &str = "shadowed-glm54/glm-5.2";
    const PROD: &str = "shadowed-glm54/prod";
    ProviderProfile::register_model_aliases([(PROD, "shadowed-glm54/glm-5.4")]);

    let ctx = grpc_ctx(regular_routing_mode()).await;
    let seen = Seen::default();
    serve(&ctx, &seen, ModelCard::new(PROD).with_alias(CARD_GLM52)).await;
    let router = GrpcRouter::new(&ctx, Mode::Regular).expect("regular router");

    let tenant = TenantRequestMeta::new(TenantKey::new("test-tenant"));
    let chat = tool_reference_chat(CARD_GLM52).await;
    let response = router
        .route_chat(None, &tenant, Arc::new(chat), CARD_GLM52)
        .await;
    assert_refused_before_dispatch(response, &seen, "unsupported_content_part").await;
}

#[tokio::test]
async fn direct_and_aliased_glm54_responses_refuse_effort_none_and_map_tiers() {
    const DIRECT: &str = "responses-glm54/glm-5.4";
    const LOOP_MODEL: &str = "responses-glm54/glm_loop";
    const ALIAS: &str = "responses-glm54/fast";
    const CARD_GLM54: &str = "responses-glm54-card/glm-5.4";
    const CARD_PROD: &str = "responses-glm54-card/prod";
    const SHADOW_CARD: &str = "responses-glm54-shadow/glm-5.2";
    const SHADOW_PROD: &str = "responses-glm54-shadow/prod";
    ProviderProfile::register_model_aliases([
        (CARD_PROD, "responses-glm54-card/MiniMax-M3"),
        (SHADOW_PROD, "responses-glm54-shadow/glm-5.4"),
    ]);

    let ctx = grpc_ctx(regular_routing_mode()).await;
    let seen = Seen::default();
    serve(&ctx, &seen, ModelCard::new(DIRECT).with_alias(ALIAS)).await;
    serve(&ctx, &seen, ModelCard::new(LOOP_MODEL)).await;
    serve(
        &ctx,
        &seen,
        ModelCard::new(CARD_PROD).with_alias(CARD_GLM54),
    )
    .await;
    serve(
        &ctx,
        &seen,
        ModelCard::new(SHADOW_PROD).with_alias(SHADOW_CARD),
    )
    .await;
    let router = GrpcRouter::new(&ctx, Mode::Regular).expect("regular router");
    let tenant = TenantRequestMeta::new(TenantKey::new("test-tenant"));

    for model in [DIRECT, LOOP_MODEL, ALIAS, CARD_GLM54] {
        for stream in [false, true] {
            let body: ResponsesRequest = validated(json!({
                "model": model,
                "input": "hi",
                "stream": stream,
                "reasoning": {"effort": "none"},
            }))
            .await;
            let response = router.route_responses(None, &tenant, body, model).await;
            assert_refused_before_dispatch(response, &seen, "reasoning_effort_not_allowed").await;
        }

        let mut prompts = Vec::new();
        for (effort, expected_id) in [("minimal", LOW_ID), ("medium", HIGH_ID), ("xhigh", MAX_ID)] {
            let body: ResponsesRequest = validated(json!({
                "model": model,
                "input": "hi",
                "reasoning": {"effort": effort},
            }))
            .await;
            let response = router.route_responses(None, &tenant, body, model).await;
            assert_eq!(response.status(), StatusCode::OK, "{model} {effort}");
            let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
                .await
                .expect("body");
            let payload: serde_json::Value = serde_json::from_slice(&bytes).expect("json body");
            assert_eq!(payload["reasoning"]["effort"], effort, "{model} {effort}");
            prompts.push((
                prompt_sent(&seen).expect("the response reached the engine"),
                vec![EFFORT_ID, expected_id],
            ));
        }
        for (actual, expected) in prompts {
            assert_eq!(actual, expected, "{model}");
        }
    }

    let body: ResponsesRequest = validated(json!({
        "model": SHADOW_CARD,
        "input": "hi",
        "reasoning": {"effort": "none"},
    }))
    .await;
    let response = router
        .route_responses(None, &tenant, body, SHADOW_CARD)
        .await;
    assert_eq!(response.status(), StatusCode::OK);
    assert!(prompt_sent(&seen).is_some());
}

#[tokio::test]
async fn direct_and_aliased_glm53_responses_refuse_effort_none() {
    const DIRECT: &str = "responses-glm53/glm-5.3";
    const FLASH: &str = "responses-glm53/glm-5.3-flash";
    const ALIAS: &str = "responses-glm53/fast";
    const OLDER: &str = "responses-glm53/glm-5.2";

    let ctx = grpc_ctx(regular_routing_mode()).await;
    let seen = Seen::default();
    serve(&ctx, &seen, ModelCard::new(DIRECT).with_alias(ALIAS)).await;
    serve(&ctx, &seen, ModelCard::new(FLASH)).await;
    serve(&ctx, &seen, ModelCard::new(OLDER)).await;
    let router = GrpcRouter::new(&ctx, Mode::Regular).expect("regular router");
    let tenant = TenantRequestMeta::new(TenantKey::new("test-tenant"));

    for (model, stream) in [
        (DIRECT, false),
        (DIRECT, true),
        (FLASH, false),
        (ALIAS, false),
        (OLDER, false),
    ] {
        let body: ResponsesRequest = validated(json!({
            "model": model,
            "input": "hi",
            "stream": stream,
            "reasoning": {"effort": "none"},
        }))
        .await;
        let response = router.route_responses(None, &tenant, body, model).await;
        if model == OLDER {
            assert_eq!(response.status(), StatusCode::OK);
            assert!(prompt_sent(&seen).is_some());
        } else {
            assert_refused_before_dispatch(response, &seen, "reasoning_effort_not_allowed").await;
        }
    }
}

fn messages_body<T: serde::de::DeserializeOwned>(model: &str, effort: &str) -> T {
    serde_json::from_value(json!({
        "model": model,
        "max_tokens": 16,
        "messages": [{"role": "user", "content": "hi"}],
        "output_config": {"effort": effort},
    }))
    .expect("a Messages request")
}

#[tokio::test]
async fn glm53_messages_map_efforts_and_refuse_none_as_responses_do() {
    const DIRECT: &str = "messages-glm53/glm-5.3";
    const ALIAS: &str = "messages-glm53/fast";
    const CARD_GLM54: &str = "messages-glm53/glm-5.4";
    const PROD: &str = "messages-glm53/prod";
    const OLDER: &str = "messages-glm53/glm-5.2";

    let ctx = grpc_ctx(regular_routing_mode()).await;
    let seen = Seen::default();
    serve(&ctx, &seen, ModelCard::new(DIRECT).with_alias(ALIAS)).await;
    serve(&ctx, &seen, ModelCard::new(PROD).with_alias(CARD_GLM54)).await;
    serve(&ctx, &seen, ModelCard::new(OLDER)).await;
    let router = GrpcRouter::new(&ctx, Mode::Regular).expect("regular router");
    let tenant = TenantRequestMeta::new(TenantKey::new("test-tenant"));

    for model in [DIRECT, ALIAS, CARD_GLM54] {
        for (effort, level) in [("minimal", LOW_ID), ("medium", HIGH_ID), ("xhigh", MAX_ID)] {
            let body = Arc::new(messages_body(model, effort));
            let response = router.route_messages(None, &tenant, body, model).await;
            assert_eq!(response.status(), StatusCode::OK, "{model} {effort}");
            assert_eq!(
                prompt_sent(&seen).expect("the message reached the engine"),
                [EFFORT_ID, level],
                "{model} {effort}"
            );
        }
        let body = Arc::new(messages_body(model, "none"));
        let response = router.route_messages(None, &tenant, body, model).await;
        assert_refused_before_dispatch(response, &seen, "reasoning_effort_not_allowed").await;
        let response = router
            .route_messages_count_tokens(None, &tenant, messages_body(model, "none"), model)
            .await;
        assert_refused_before_dispatch(response, &seen, "reasoning_effort_not_allowed").await;
    }

    let body = Arc::new(messages_body(OLDER, "minimal"));
    let response = router.route_messages(None, &tenant, body, OLDER).await;
    assert_eq!(response.status(), StatusCode::OK);
    assert_eq!(prompt_sent(&seen), Some(vec![EFFORT_ID, MINIMAL_ID]));
}

#[tokio::test]
async fn a_refused_messages_effort_does_not_hide_a_missing_decode_worker() {
    const MODEL: &str = "messages-partial/glm-5.3";
    const UNSERVED: &str = "messages-unserved/glm-5.3";
    assert!(ProviderProfile::for_resolved_model(UNSERVED, None)
        .validate_messages_effort(UNSERVED, None, "none")
        .is_err());
    let ctx = grpc_ctx(pd_routing_mode()).await;
    let seen = Seen::default();
    serve_role(&ctx, &seen, ModelCard::new(MODEL), WorkerType::Prefill).await;
    let router = GrpcRouter::new(&ctx, Mode::PrefillDecode).expect("router");
    let tenant = TenantRequestMeta::new(TenantKey::new("test-tenant"));

    let response = router
        .route_messages(None, &tenant, Arc::new(messages_body(MODEL, "none")), MODEL)
        .await;
    assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
    assert!(response.headers().contains_key(RETRY_AFTER));

    let response = router
        .route_messages(
            None,
            &tenant,
            Arc::new(messages_body(UNSERVED, "none")),
            UNSERVED,
        )
        .await;
    assert_eq!(response.status(), StatusCode::NOT_FOUND);

    let mut zero_ok: CreateMessageRequest = messages_body(MODEL, "minimal");
    zero_ok.max_tokens = 0;
    assert_eq!(
        router
            .route_messages(None, &tenant, Arc::new(zero_ok), MODEL)
            .await
            .status(),
        StatusCode::OK
    );
    assert_eq!(
        router
            .route_messages_count_tokens(None, &tenant, messages_body(MODEL, "minimal"), MODEL)
            .await
            .status(),
        StatusCode::OK
    );

    let mut zero_bad: CreateMessageRequest = messages_body(MODEL, "none");
    zero_bad.max_tokens = 0;
    let response = router
        .route_messages(None, &tenant, Arc::new(zero_bad), MODEL)
        .await;
    assert_refused_before_dispatch(response, &seen, "reasoning_effort_not_allowed").await;

    let response = router
        .route_messages_count_tokens(None, &tenant, messages_body(MODEL, "none"), MODEL)
        .await;
    assert_refused_before_dispatch(response, &seen, "reasoning_effort_not_allowed").await;

    let mut zero_unserved: CreateMessageRequest = messages_body(UNSERVED, "none");
    zero_unserved.max_tokens = 0;
    assert_eq!(
        router
            .route_messages(None, &tenant, Arc::new(zero_unserved), UNSERVED)
            .await
            .status(),
        StatusCode::NOT_FOUND
    );
    assert_eq!(
        router
            .route_messages_count_tokens(None, &tenant, messages_body(UNSERVED, "none"), UNSERVED)
            .await
            .status(),
        StatusCode::NOT_FOUND
    );
}

#[tokio::test]
async fn epd_messages_effort_refusal_needs_an_encoder_only_when_media_is_encoded() {
    use llm_tokenizer::traits::{MediaHandling, RendererCapabilities, Tokenizer};
    const MODEL: &str = "messages-epd/glm-5.3";
    for (handling, prepared, encode) in [
        (MediaHandling::TemplateText, false, false),
        (MediaHandling::TextOnly, false, false),
        (MediaHandling::Preprocess, false, true),
        (MediaHandling::TemplateText, true, true),
    ] {
        let config = grpc_config(epd_routing_mode())
            .startup_worker_runtime_type(prepared.then_some(RuntimeType::Sglang))
            .build_unchecked();
        let ctx = grpc_ctx_from(&config, mcp_orchestrator().await);
        assert_eq!(ctx.router_config.is_sglang_epd(), prepared);
        let tokenizer: Arc<dyn Tokenizer> = Arc::new(
            llm_tokenizer::MockTokenizer::new().with_renderer_capabilities(RendererCapabilities {
                media_handling: handling,
                ..Default::default()
            }),
        );
        ctx.tokenizer_registry
            .load(MODEL, MODEL, "mock", || async move { Ok(tokenizer) })
            .await
            .expect("tokenizer");
        for (url, role) in [
            ("grpc://127.0.0.1:9311", WorkerType::Prefill),
            ("grpc://127.0.0.1:9312", WorkerType::Decode),
        ] {
            register_worker(&ctx, url, role, ModelCard::new(MODEL));
        }
        let router = GrpcRouter::new(&ctx, Mode::EncodePrefillDecode).expect("router");
        let tenant = TenantRequestMeta::new(TenantKey::new("test-tenant"));
        let image: CreateMessageRequest = serde_json::from_value(json!({
            "model": MODEL,
            "max_tokens": 16,
            "messages": [{"role": "user", "content": [{
                "type": "image",
                "source": {"type": "url", "url": "https://example.com/image.png"}
            }]}],
            "output_config": {"effort": "none"},
        }))
        .expect("image Messages request");
        let response = router
            .route_messages(None, &tenant, Arc::new(image), MODEL)
            .await;
        if encode {
            assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
            assert!(response.headers().contains_key(RETRY_AFTER));
            assert!(placement::refusal_reason(&response)
                .expect("missing role")
                .contains("encode"));
            let text = Arc::new(messages_body(MODEL, "none"));
            assert_chat_error(
                router.route_messages(None, &tenant, text, MODEL).await,
                "reasoning_effort_not_allowed",
            )
            .await;
        } else {
            assert_chat_error(response, "reasoning_effort_not_allowed").await;
        }
    }
}

#[tokio::test]
async fn an_active_glm53_alias_over_a_shadowed_minimax_alias_maps_minimal_effort_to_low() {
    const FAST: &str = "active-glm53-chain/fast";
    const PROD: &str = "active-glm53-chain/prod";
    ProviderProfile::register_model_aliases([
        (FAST, PROD),
        ("active-glm53-chain/glm-5.3", PROD),
        (PROD, "active-glm53-chain/MiniMax-M3"),
    ]);

    let ctx = grpc_ctx(regular_routing_mode()).await;
    let seen = Seen::default();
    serve(&ctx, &seen, ModelCard::new(PROD).with_alias(FAST)).await;
    let router = GrpcRouter::new(&ctx, Mode::Regular).expect("regular router");

    assert_eq!(
        minimal_effort_prompts(&router, &seen, FAST).await,
        [[EFFORT_ID, LOW_ID]; 3].map(Vec::from)
    );
}

#[tokio::test]
async fn an_active_kimi_k3_alias_chain_rejects_endless_strict_system_tool_before_dispatch() {
    const FAST: &str = "active-k3-chain/fast";
    const PROD: &str = "active-k3-chain/prod";
    ProviderProfile::register_model_aliases([
        (FAST, PROD),
        ("active-k3-chain/kimi-k3", PROD),
        (PROD, "active-k3-chain/backup"),
    ]);

    let ctx = grpc_ctx(regular_routing_mode()).await;
    let seen = Seen::default();
    serve(&ctx, &seen, ModelCard::new(PROD).with_alias(FAST)).await;
    let router = GrpcRouter::new(&ctx, Mode::Regular).expect("regular router");

    let tenant = TenantRequestMeta::new(TenantKey::new("test-tenant"));
    let endless_tool = json!({
        "type": "function",
        "function": {
            "name": "recurse",
            "strict": true,
            "parameters": {
                "type": "object",
                "properties": {"next": {"$ref": "#"}},
                "required": ["next"],
                "additionalProperties": false
            }
        }
    });
    let chat: ChatCompletionRequest = validated(json!({
        "model": FAST,
        "messages": [
            {"role": "system", "content": "", "tools": [endless_tool]},
            {"role": "user", "content": "recurse"}
        ],
        "tool_choice": "required",
    }))
    .await;
    let response = router.route_chat(None, &tenant, Arc::new(chat), FAST).await;
    let status = response.status();
    let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
        .await
        .expect("body");
    let payload: serde_json::Value = serde_json::from_slice(&bytes).expect("json body");
    assert_eq!(
        (
            status,
            payload["error"]["code"].as_str(),
            payload["error"]["param"].as_str(),
            prompt_sent(&seen).is_some(),
        ),
        (
            StatusCode::BAD_REQUEST,
            Some("invalid_function_parameters"),
            Some("messages[0].tools[0].function.parameters"),
            false,
        )
    );
}

#[tokio::test]
async fn a_card_only_flash_alias_with_do_sample_false_sends_greedy_sampling_to_engine() {
    const FAST: &str = "card-flash-greedy/fast";

    let ctx = grpc_ctx(regular_routing_mode()).await;
    let seen = Seen::default();
    serve(
        &ctx,
        &seen,
        ModelCard::new("card-flash-greedy/glm-5.3-flash").with_alias(FAST),
    )
    .await;
    let router = GrpcRouter::new(&ctx, Mode::Regular).expect("regular router");
    let tenant = TenantRequestMeta::new(TenantKey::new("test-tenant"));

    let chat: ChatCompletionRequest = validated(json!({
        "model": FAST,
        "messages": [{"role": "user", "content": "hi"}],
        "do_sample": false,
    }))
    .await;
    let response = router.route_chat(None, &tenant, Arc::new(chat), FAST).await;
    assert_eq!(response.status(), StatusCode::OK);
    let sp = seen
        .lock()
        .expect("recorded request")
        .take()
        .expect("reached engine")
        .sampling_params
        .expect("sampling params");
    assert_eq!(
        (sp.temperature, sp.top_p, sp.top_k),
        (Some(0.0), Some(1.0), Some(1))
    );
}

#[tokio::test]
async fn an_inactive_flash_alias_over_kimi_k3_does_not_reject_rewritten_top_p() {
    const FAST: &str = "inactive-flash-k3/fast";
    ProviderProfile::register_model_aliases([(FAST, "inactive-flash-k3/glm-5.3-flash")]);

    let ctx = grpc_ctx(regular_routing_mode()).await;
    let seen = Seen::default();
    serve(
        &ctx,
        &seen,
        ModelCard::new("inactive-flash-k3/kimi-k3").with_alias(FAST),
    )
    .await;
    let router = GrpcRouter::new(&ctx, Mode::Regular).expect("regular router");
    let tenant = TenantRequestMeta::new(TenantKey::new("test-tenant"));

    let chat: ChatCompletionRequest = validated(json!({
        "model": FAST,
        "messages": [{"role": "user", "content": "hi"}],
        "do_sample": false,
        "top_p": 0.95,
    }))
    .await;
    let response = router.route_chat(None, &tenant, Arc::new(chat), FAST).await;
    assert_eq!(
        (response.status(), prompt_sent(&seen).is_some()),
        (StatusCode::OK, true)
    );
}

#[tokio::test]
async fn a_card_only_alias_of_k3_or_glm53_applies_resolved_rules_without_configured_aliases() {
    const K3_ALIAS: &str = "card-only-series/fast-k3";
    const GLM53_ALIAS: &str = "card-only-series/fast-glm53";

    let ctx = grpc_ctx(regular_routing_mode()).await;
    let seen = Seen::default();
    serve(
        &ctx,
        &seen,
        ModelCard::new("card-only-series/moonshotai/Kimi-K3").with_alias(K3_ALIAS),
    )
    .await;
    serve(
        &ctx,
        &seen,
        ModelCard::new("card-only-series/zai-org/GLM-5.3").with_alias(GLM53_ALIAS),
    )
    .await;
    let router = GrpcRouter::new(&ctx, Mode::Regular).expect("regular router");
    let tenant = TenantRequestMeta::new(TenantKey::new("test-tenant"));

    let endless_tool = json!({
        "type": "function",
        "function": {
            "name": "recurse",
            "strict": true,
            "parameters": {
                "type": "object",
                "properties": {"next": {"$ref": "#"}},
                "required": ["next"],
                "additionalProperties": false
            }
        }
    });
    let bad_k3: ChatCompletionRequest = validated(json!({
        "model": K3_ALIAS,
        "messages": [{"role": "user", "content": "recurse"}],
        "tools": [endless_tool],
        "tool_choice": "required",
    }))
    .await;
    let resp = router
        .route_chat(None, &tenant, Arc::new(bad_k3), K3_ALIAS)
        .await;
    let k3_status = resp.status();
    let k3_body: serde_json::Value = serde_json::from_slice(
        &axum::body::to_bytes(resp.into_body(), usize::MAX)
            .await
            .expect("body"),
    )
    .expect("json");
    assert_eq!(
        (
            k3_status,
            k3_body["error"]["code"].as_str(),
            prompt_sent(&seen).is_some(),
        ),
        (
            StatusCode::BAD_REQUEST,
            Some("invalid_function_parameters"),
            false,
        )
    );

    assert_eq!(
        minimal_effort_prompts(&router, &seen, GLM53_ALIAS).await,
        [[EFFORT_ID, LOW_ID]; 3].map(Vec::from)
    );
}

async fn chat_under_alias(
    router: &GrpcRouter,
    alias: &str,
    mut fields: serde_json::Value,
) -> Response {
    fields["model"] = json!(alias);
    fields["messages"] = json!([{"role": "user", "content": "hi"}]);
    let chat: ChatCompletionRequest = validated(fields).await;
    let tenant = TenantRequestMeta::new(TenantKey::new("test-tenant"));
    router
        .route_chat(None, &tenant, Arc::new(chat), alias)
        .await
}

async fn assert_refused_before_dispatch(
    response: Response,
    seen: &Seen,
    code: &str,
) -> serde_json::Value {
    let payload = assert_chat_error(response, code).await;
    assert!(prompt_sent(seen).is_none(), "{code} must precede dispatch");
    payload
}

async fn assert_chat_error(response: Response, code: &str) -> serde_json::Value {
    let status = response.status();
    let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
        .await
        .expect("body");
    let payload: serde_json::Value = serde_json::from_slice(&bytes).expect("json");
    assert_eq!(
        (status, payload["error"]["code"].as_str()),
        (StatusCode::BAD_REQUEST, Some(code)),
        "{payload}"
    );
    payload
}

#[tokio::test]
async fn resolved_flash_applies_defaults_before_greedy_overrides() {
    const ALIAS: &str = "flash-defaults/glm-5.3-flash";
    const K2: &str = "flash-defaults/kimi-k2";
    const LIVE: &str = "flash-defaults/glm-5.3-flash-live";
    ProviderProfile::register_model_aliases([(K2, LIVE), (ALIAS, K2)]);
    assert_eq!(ProviderProfile::for_model(ALIAS), ProviderProfile::Kimi);
    let ctx = grpc_ctx(regular_routing_mode()).await;
    let seen = Seen::default();
    serve(&ctx, &seen, ModelCard::new(LIVE).with_alias(ALIAS)).await;
    let router = GrpcRouter::new(&ctx, Mode::Regular).expect("regular router");
    for (fields, temperature, top_p, top_k) in [
        (json!({"do_sample":true}), 1.0, 0.95, -1),
        (json!({"do_sample":false}), 0.0, 1.0, 1),
        (
            json!({"temperature":0.6, "top_p":0.7, "top_k":8}),
            0.6,
            0.7,
            8,
        ),
    ] {
        let response = chat_under_alias(&router, ALIAS, fields).await;
        assert_eq!(response.status(), StatusCode::OK);
        let sp = seen
            .lock()
            .expect("recorded request")
            .take()
            .expect("reached engine")
            .sampling_params
            .expect("sampling params");
        assert_eq!(
            (sp.temperature, sp.top_p, sp.top_k),
            (Some(temperature), Some(top_p), Some(top_k))
        );
    }
    for (fields, code) in [
        (json!({"temperature":1.5}), "temperature_out_of_range"),
        (json!({"do_sample":"true"}), "invalid_flash_boolean"),
    ] {
        assert_refused_before_dispatch(chat_under_alias(&router, ALIAS, fields).await, &seen, code)
            .await;
    }
}

#[tokio::test]
async fn resolved_glm53_rejects_disabled_thinking_and_none_efforts() {
    const ALIAS: &str = "alias-efforts-test/glm-5.3";
    const K2: &str = "alias-efforts-test/kimi-k2";
    const LIVE: &str = "alias-efforts-test/glm-5.3-live";
    ProviderProfile::register_model_aliases([(K2, LIVE), (ALIAS, K2)]);
    assert_eq!(ProviderProfile::for_model(ALIAS), ProviderProfile::Kimi);
    let ctx = grpc_ctx(regular_routing_mode()).await;
    let seen = Seen::default();
    serve(&ctx, &seen, ModelCard::new(LIVE).with_alias(ALIAS)).await;
    let router = GrpcRouter::new(&ctx, Mode::Regular).expect("regular router");
    for (fields, code) in [
        (
            json!({"reasoning_effort":"none"}),
            "reasoning_effort_not_allowed",
        ),
        (
            json!({"thinking":{"effort":"none"}}),
            "reasoning_effort_not_allowed",
        ),
        (
            json!({"thinking":{"type":"disabled"}}),
            "thinking_disabled_not_supported",
        ),
        (
            json!({"thinking":{"type":"adaptive"}}),
            "thinking_type_not_supported",
        ),
    ] {
        assert_refused_before_dispatch(chat_under_alias(&router, ALIAS, fields).await, &seen, code)
            .await;
    }
}

#[tokio::test]
async fn a_card_alias_checks_tool_history_and_content_under_the_live_vendor() {
    const FAST: &str = "vendor-tool-parity/fast";
    let orphan = json!({"messages":[{"role":"user", "content":"hi"},
        {"role":"tool","tool_call_id":"orphan","content":"ok"}]});
    let call =
        json!({"id":"call_one", "type":"function", "function":{"name":"search", "arguments":"{}"}});
    for (target, mut body, code) in [
        (
            "vendor-tool-parity/deepseek-v4-pro",
            orphan.clone(),
            "tool_message_without_tool_calls",
        ),
        (
            "vendor-tool-parity/MiniMax-M3",
            orphan,
            "tool_call_id_mismatch",
        ),
        (
            "vendor-tool-parity/MiniMax-M3",
            json!({"messages":[{"role":"user","content":"hi"},
            {"role":"assistant", "tool_calls":[call, call]}]}),
            "tool_call_id_duplicate",
        ),
        (
            "vendor-tool-parity/MiniMax-M3",
            json!({"messages":[{"role":"user","content":"hi"},
            {"role":"assistant", "tool_calls":[{"id":"call_one", "type":"function", "function":{"name":"search", "arguments":"not-json"}}]}]}),
            "tool_call_arguments_invalid_json",
        ),
        (
            "vendor-tool-parity/glm-5.3",
            json!({"messages":[{"role":"user", "content":"hi"}],
            "tools":[{"type":"other", "function":{"name":"search", "parameters":{"type":"object"}}}]}),
            "tool_type_not_supported",
        ),
        (
            "vendor-tool-parity/glm-5.3",
            json!({"messages":[{"role":"user", "content":[
            {"type":"file_url", "file_url":{"url":"https://example.com/file.txt"}}]}]}),
            "content_part_not_supported",
        ),
    ] {
        let ctx = grpc_ctx(regular_routing_mode()).await;
        let seen = Seen::default();
        serve(&ctx, &seen, ModelCard::new(target).with_alias(FAST)).await;
        let router = GrpcRouter::new(&ctx, Mode::Regular).expect("router");
        let tenant = TenantRequestMeta::new(TenantKey::new("test-tenant"));
        body["model"] = json!(FAST);
        let chat = validated::<ChatCompletionRequest>(body).await;
        let response = router.route_chat(None, &tenant, Arc::new(chat), FAST).await;
        assert_refused_before_dispatch(response, &seen, code).await;
    }
}

#[tokio::test]
async fn a_live_k2_does_not_inherit_a_k3_alias_after_deepseek_ingress() {
    const NAME: &str = "live-k2-override/kimi-k3";
    ProviderProfile::register_model_aliases([(NAME, "live-k2-override/deepseek-v4-pro")]);
    assert_eq!(ProviderProfile::for_model(NAME), ProviderProfile::DeepSeek);
    for target in [
        "live-k2-override/kimi-k2",
        "live-k2-override/Kimi_K2.6",
        "live-k2-override/kimi-k3.1",
    ] {
        let ctx = grpc_ctx(regular_routing_mode()).await;
        let seen = Seen::default();
        serve(&ctx, &seen, ModelCard::new(target).with_alias(NAME)).await;
        let router = GrpcRouter::new(&ctx, Mode::Regular).expect("router");
        let response =
            chat_under_alias(&router, NAME, json!({"thinking":{"type":"adaptive"}})).await;
        if target.ends_with("k3.1") {
            assert_refused_before_dispatch(response, &seen, "thinking_type_not_supported").await;
        } else {
            assert_eq!(response.status(), StatusCode::OK, "{target}");
            assert!(prompt_sent(&seen).is_some());
        }
    }
}

#[tokio::test]
async fn a_k31_card_keeps_medium_when_the_registered_k2_and_k3_names_disagree() {
    for (k2, k3, target, card, reversed) in [
        (
            "mixed-a/kimi-k2",
            "mixed-a/kimi-k3",
            "mixed-a/prod",
            "mixed-a/kimi-k3.1-pro",
            false,
        ),
        (
            "mixed-b/kimi-k2",
            "mixed-b/kimi-k3",
            "mixed-b/prod",
            "mixed-b/kimi-k3.1-pro",
            true,
        ),
    ] {
        let mut mappings = [(k2, target), (k3, target)];
        if reversed {
            mappings.reverse();
        }
        ProviderProfile::register_model_aliases(mappings);
        let ctx = grpc_ctx(regular_routing_mode()).await;
        let seen = Seen::default();
        for name in [k2, k3] {
            serve(&ctx, &seen, ModelCard::new(name)).await;
        }
        serve(&ctx, &seen, ModelCard::new(target).with_alias(card)).await;
        let router = GrpcRouter::new(&ctx, Mode::Regular).expect("router");
        let response =
            chat_under_alias(&router, card, json!({"thinking":{"effort":"medium"}})).await;
        assert_eq!(response.status(), StatusCode::OK, "{card}");
        assert!(prompt_sent(&seen).is_some());
    }
}

#[tokio::test]
async fn a_k2_directory_cannot_disable_a_k3_cards_sampling_checks() {
    const FAST: &str = "mixed-directory/fast";
    let ctx = grpc_ctx(regular_routing_mode()).await;
    let seen = Seen::default();
    serve(
        &ctx,
        &seen,
        ModelCard::new("kimi-k2-lab/Kimi-K3").with_alias(FAST),
    )
    .await;
    let router = GrpcRouter::new(&ctx, Mode::Regular).expect("router");
    let response = chat_under_alias(&router, FAST, json!({"top_p":0.8})).await;
    assert_refused_before_dispatch(response, &seen, "top_p_not_allowed").await;
}

#[tokio::test]
async fn direct_preparation_errors_precede_a_missing_decode_worker() {
    const MODEL: &str = "prepare-before-placement/direct";
    let ctx = grpc_ctx(pd_routing_mode()).await;
    let seen = Seen::default();
    serve_role(&ctx, &seen, ModelCard::new(MODEL), WorkerType::Prefill).await;
    let router = GrpcRouter::new(&ctx, Mode::PrefillDecode).expect("router");
    let response = chat_under_alias(&router, MODEL, json!({"stop_token_ids":[987654]})).await;
    assert_refused_before_dispatch(response, &seen, "stop_token_ids_invalid_id").await;
}

#[tokio::test]
async fn epd_needs_an_encoder_only_for_media_the_renderer_or_prepared_input_encodes() {
    use llm_tokenizer::traits::{MediaHandling, RendererCapabilities, Tokenizer};
    const MODEL: &str = "media-role/glm-5.3";
    const CARD: &str = "media-role/fast";
    for (handling, prepared, encode) in [
        (MediaHandling::TemplateText, false, false),
        (MediaHandling::TextOnly, false, false),
        (MediaHandling::Preprocess, false, true),
        (MediaHandling::TemplateText, true, true),
    ] {
        let config = grpc_config(epd_routing_mode())
            .startup_worker_runtime_type(prepared.then_some(RuntimeType::Sglang))
            .build_unchecked();
        let ctx = grpc_ctx_from(&config, mcp_orchestrator().await);
        assert_eq!(ctx.router_config.is_sglang_epd(), prepared);
        let tokenizer: Arc<dyn Tokenizer> = Arc::new(
            llm_tokenizer::MockTokenizer::new().with_renderer_capabilities(RendererCapabilities {
                media_handling: handling,
                ..Default::default()
            }),
        );
        ctx.tokenizer_registry
            .load(MODEL, MODEL, "mock", || async move { Ok(tokenizer) })
            .await
            .expect("tokenizer");
        for (url, role) in [
            ("grpc://127.0.0.1:9301", WorkerType::Prefill),
            ("grpc://127.0.0.1:9302", WorkerType::Decode),
        ] {
            register_worker(&ctx, url, role, ModelCard::new(MODEL).with_alias(CARD));
        }
        let router = GrpcRouter::new(&ctx, Mode::EncodePrefillDecode).expect("router");
        let chat = validated::<ChatCompletionRequest>(json!({"model":CARD,"thinking":{"type":"disabled"},
            "messages":[{"role":"user","content":[{"type":"image_url", "image_url":{"url":"https://example.com/image.png"}}]}]})).await;
        let tenant = TenantRequestMeta::new(TenantKey::new("test-tenant"));
        let response = router.route_chat(None, &tenant, Arc::new(chat), CARD).await;
        if encode {
            assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
            assert!(placement::refusal_reason(&response)
                .expect("missing role")
                .contains("encode"));
        } else {
            assert_chat_error(response, "thinking_disabled_not_supported").await;
        }
    }
}

#[tokio::test]
async fn a_chat_validation_error_cannot_hide_a_missing_grpc_role() {
    use crate::middleware::ReportedRefusal;

    const FAST: &str = "partial-grpc/fast";
    const LIVE: &str = "partial-grpc/deepseek-v4-pro";
    let tenant = TenantRequestMeta::new(TenantKey::new("test-tenant"));
    for (mode, role, missing) in [
        (Mode::Regular, WorkerType::Prefill, None),
        (Mode::PrefillDecode, WorkerType::Prefill, Some("decode")),
        (Mode::PrefillDecode, WorkerType::Decode, Some("prefill")),
        (
            Mode::EncodePrefillDecode,
            WorkerType::Prefill,
            Some("decode"),
        ),
        (
            Mode::EncodePrefillDecode,
            WorkerType::Decode,
            Some("prefill"),
        ),
    ] {
        let ctx = grpc_ctx(routing_mode(mode)).await;
        let seen = Seen::default();
        serve_role(&ctx, &seen, ModelCard::new(LIVE).with_alias(FAST), role).await;
        let router = GrpcRouter::new(&ctx, mode).expect("router");
        let orphan = || {
            validated::<ChatCompletionRequest>(json!({"model":FAST,"messages":[
                {"role":"user","content":"hi"},{"role":"tool","tool_call_id":"missing","content":"ok"}
            ]}))
        };
        let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
        let _guard = metrics::set_default_local_recorder(&recorder);
        let response = router
            .route_chat(None, &tenant, Arc::new(orphan().await), FAST)
            .await;
        assert_early_refusal(&recorder.handle().render(), LIVE, "chat");
        if let Some(missing) = missing {
            assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
            assert_eq!(
                error::extract_error_code_from_response(&response),
                "no_available_workers"
            );
            assert!(response.headers().contains_key(RETRY_AFTER));
            assert!(response.extensions().get::<ReportedRefusal>().is_some());
            assert!(placement::refusal_reason(&response)
                .expect("reason")
                .contains(missing));
            let partner = if role == WorkerType::Prefill {
                WorkerType::Decode
            } else {
                WorkerType::Prefill
            };
            register_worker(
                &ctx,
                "grpc://127.0.0.1:9177",
                partner,
                ModelCard::new(LIVE).with_alias(FAST),
            );
            let response = router
                .route_chat(None, &tenant, Arc::new(orphan().await), FAST)
                .await;
            assert_refused_before_dispatch(response, &seen, "tool_message_without_tool_calls")
                .await;
            if mode == Mode::EncodePrefillDecode {
                let image = validated::<ChatCompletionRequest>(json!({"model":FAST,"messages":[
                    {"role":"user","content":[{"type":"image_url", "image_url":{"url":"https://example.com/img.png"}}]},
                    {"role":"tool","tool_call_id":"missing","content":"ok"}
                ]})).await;
                let response = router
                    .route_chat(None, &tenant, Arc::new(image), FAST)
                    .await;
                assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
                assert!(placement::refusal_reason(&response)
                    .expect("reason")
                    .contains("encode"));
            }
        } else {
            assert_eq!(response.status(), StatusCode::NOT_FOUND);
            assert_eq!(
                error::extract_error_code_from_response(&response),
                "model_not_found"
            );
        }
        assert!(prompt_sent(&seen).is_none());
    }
}

#[tokio::test]
async fn resolved_k3_enforces_single_choice_sampling_and_thinking() {
    const ALIAS: &str = "k3-choice/kimi-k3";
    const GLM: &str = "k3-choice/glm-5.2";
    const LIVE: &str = "k3-choice/kimi-k3-live";
    ProviderProfile::register_model_aliases([(GLM, LIVE), (ALIAS, GLM)]);
    assert_eq!(ProviderProfile::for_model(ALIAS), ProviderProfile::Zai);
    let ctx = grpc_ctx(regular_routing_mode()).await;
    let seen = Seen::default();
    serve(&ctx, &seen, ModelCard::new(LIVE).with_alias(ALIAS)).await;
    let router = GrpcRouter::new(&ctx, Mode::Regular).expect("regular router");
    for (fields, code) in [
        (json!({"n":2}), "n_not_allowed"),
        (
            json!({"presence_penalty":0.1}),
            "presence_penalty_not_allowed",
        ),
        (
            json!({"frequency_penalty":0.1}),
            "frequency_penalty_not_allowed",
        ),
        (
            json!({"thinking":{"effort":"medium"}}),
            "thinking_effort_invalid",
        ),
    ] {
        let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
        let _guard = metrics::set_default_local_recorder(&recorder);
        assert_refused_before_dispatch(chat_under_alias(&router, ALIAS, fields).await, &seen, code)
            .await;
        assert_early_refusal(&recorder.handle().render(), LIVE, "chat");
    }
}

#[tokio::test]
async fn resolved_k3_checks_the_values_flash_replaced() {
    const ALIAS: &str = "k3-original/fast";
    ProviderProfile::register_model_aliases([(ALIAS, "k3-original/glm-5.3-flash")]);
    let ctx = grpc_ctx(regular_routing_mode()).await;
    let seen = Seen::default();
    serve(
        &ctx,
        &seen,
        ModelCard::new("k3-original/kimi-k3").with_alias(ALIAS),
    )
    .await;
    let router = GrpcRouter::new(&ctx, Mode::Regular).expect("regular router");
    for (fields, code) in [
        (json!({"do_sample":false,"top_p":0.7}), "top_p_not_allowed"),
        (
            json!({"do_sample":false,"temperature":0.3}),
            "temperature_not_allowed",
        ),
        (json!({"top_p":0.0}), "top_p_not_allowed"),
        (json!({"do_sample":false,"top_k":0}), "invalid_value"),
        (
            json!({"do_sample":false,"temperature":-5e-7}),
            "temperature_not_allowed",
        ),
        (
            json!({"thinking":{"effort":"medium"}}),
            "thinking_effort_invalid",
        ),
    ] {
        assert_refused_before_dispatch(chat_under_alias(&router, ALIAS, fields).await, &seen, code)
            .await;
    }
    let response = chat_under_alias(
        &router,
        ALIAS,
        json!({"do_sample":false,"temperature":0.6,"top_p":0.95,"top_k":8}),
    )
    .await;
    assert_eq!(response.status(), StatusCode::OK);
    let sp = seen
        .lock()
        .expect("recorded request")
        .take()
        .expect("reached engine")
        .sampling_params
        .expect("sampling params");
    assert_eq!(
        (sp.temperature, sp.top_p, sp.top_k),
        (Some(0.6), Some(0.95), Some(8))
    );
}

#[tokio::test]
async fn a_deepseek_alias_cannot_raise_the_k3_stop_limit() {
    let stops_sent = |seen: &Seen| {
        seen.lock()
            .expect("recorded request")
            .take()
            .expect("request reached engine")
            .sampling_params
            .expect("sampling params")
            .stop
    };
    let distinct = |n: usize| -> Vec<String> { (0..n).map(|i| format!("s{i}")).collect() };

    let ctx = grpc_ctx(regular_routing_mode()).await;
    let seen = Seen::default();
    serve(
        &ctx,
        &seen,
        ModelCard::new("projected-thinking/kimi-k3")
            .with_alias("projected-thinking/deepseek-v4-pro"),
    )
    .await;
    let router = GrpcRouter::new(&ctx, Mode::Regular).expect("regular router");
    for count in [5, 16] {
        let resp = chat_under_alias(
            &router,
            "projected-thinking/deepseek-v4-pro",
            json!({"stop": distinct(count)}),
        )
        .await;
        let body = assert_refused_before_dispatch(resp, &seen, "array_above_max_length").await;
        assert_eq!(body["error"]["param"], "stop");
    }
    let four = distinct(4);
    assert_eq!(
        chat_under_alias(
            &router,
            "projected-thinking/deepseek-v4-pro",
            json!({"stop": four})
        )
        .await
        .status(),
        StatusCode::OK
    );
    assert_eq!(stops_sent(&seen), four);

    let ds_ctx = grpc_ctx(regular_routing_mode()).await;
    let ds_seen = Seen::default();
    serve(
        &ds_ctx,
        &ds_seen,
        ModelCard::new("partial-grpc/deepseek-v4-pro").with_alias("http-pairing/deepseek-v4-pro"),
    )
    .await;
    let ds_router = GrpcRouter::new(&ds_ctx, Mode::Regular).expect("regular router");
    for count in [5, 16] {
        let expected = distinct(count);
        assert_eq!(
            chat_under_alias(
                &ds_router,
                "http-pairing/deepseek-v4-pro",
                json!({"stop": expected})
            )
            .await
            .status(),
            StatusCode::OK
        );
        assert_eq!(stops_sent(&ds_seen), expected);
    }

    const SHADOWED: &str = "live-k2-override/kimi-k3";
    const BESIDE_DEEPSEEK: &str = "served-beside-an-alias-of-deepseek";
    ProviderProfile::register_model_aliases([
        (SHADOWED, "live-k2-override/deepseek-v4-pro"),
        (BESIDE_DEEPSEEK, "deepseek-v4-pro"),
    ]);
    let shadow_ctx = grpc_ctx(regular_routing_mode()).await;
    let shadow_seen = Seen::default();
    serve(&shadow_ctx, &shadow_seen, ModelCard::new(SHADOWED)).await;
    let shadow_router = GrpcRouter::new(&shadow_ctx, Mode::Regular).expect("regular router");
    let resp = chat_under_alias(&shadow_router, SHADOWED, json!({"stop": distinct(5)})).await;
    let body = assert_refused_before_dispatch(resp, &shadow_seen, "array_above_max_length").await;
    assert_eq!(body["error"]["param"], "stop");
    assert_eq!(
        chat_under_alias(&shadow_router, SHADOWED, json!({"stop": four}))
            .await
            .status(),
        StatusCode::OK
    );
    assert_eq!(stops_sent(&shadow_seen), four);

    let direct_ctx = grpc_ctx(regular_routing_mode()).await;
    let direct_seen = Seen::default();
    serve(&direct_ctx, &direct_seen, ModelCard::new(BESIDE_DEEPSEEK)).await;
    let direct_router = GrpcRouter::new(&direct_ctx, Mode::Regular).expect("regular router");
    for count in [5, 16] {
        let expected = distinct(count);
        assert_eq!(
            chat_under_alias(&direct_router, BESIDE_DEEPSEEK, json!({"stop": expected}))
                .await
                .status(),
            StatusCode::OK,
            "{BESIDE_DEEPSEEK} ({count})"
        );
        assert_eq!(stops_sent(&direct_seen), expected);
    }

    // SGLang LoRA `base:adapter` passes ValidatedJson ingress for 16 stops, normalizes to the
    // DeepSeek base, and keeps all 16 stops in pipeline prep; unstripped `:adapter` enforces 4.
    let lora_ctx = grpc_ctx(regular_routing_mode()).await;
    let sglang_worker = BasicWorkerBuilder::new("grpc://127.0.0.1:1")
        .worker_type(WorkerType::Regular)
        .connection_mode(ConnectionMode::Grpc)
        .runtime_type(RuntimeType::Sglang)
        .models(vec![
            ModelCard::new("deepseek-v4-pro"),
            ModelCard::new(BESIDE_DEEPSEEK),
            ModelCard::new(SHADOWED),
        ])
        .health_config(HealthCheckConfig {
            disable_health_check: true,
            ..Default::default()
        })
        .build();
    lora_ctx
        .worker_registry
        .register(Arc::new(sglang_worker))
        .expect("register sglang");
    let lora_router = GrpcRouter::new(&lora_ctx, Mode::Regular).expect("lora router");
    let sixteen = distinct(16);
    for base in ["deepseek-v4-pro", BESIDE_DEEPSEEK] {
        let mut selector_chat: ChatCompletionRequest = validated(json!({
            "model": format!("{base}:adapter"),
            "messages": [{"role": "user", "content": "hi"}],
            "stop": sixteen,
        }))
        .await;
        let stripped = lora::normalize_model(
            &lora_ctx.worker_registry,
            false,
            None,
            &mut selector_chat.model,
            &mut selector_chat.lora_path,
        )
        .expect("normalize lora")
        .expect("adapter stripped");
        assert_eq!(stripped, base);
        assert_eq!(selector_chat.lora_path.as_deref(), Some("adapter"));
        let lora_tenant = TenantRequestMeta::new(TenantKey::new("test-tenant"))
            .with_extension(lora::NormalizedChatBase);
        let (prepared, target, _) = lora_router
            .chat_request_for_pipeline(&lora_tenant, Arc::new(selector_chat), &stripped)
            .expect("lora base keeps 16 stops");
        assert_eq!(target, base);
        assert_eq!(
            prepared.stop,
            Some(openai_protocol::common::StringOrArray::Array(
                sixteen.clone()
            ))
        );

        let explicit_chat: ChatCompletionRequest = validated(json!({
            "model": base,
            "lora_path": "adapter",
            "messages": [{"role": "user", "content": "hi"}],
            "stop": sixteen,
        }))
        .await;
        let plain_tenant = TenantRequestMeta::new(TenantKey::new("test-tenant"));
        let (prepared, target, _) = lora_router
            .chat_request_for_pipeline(&plain_tenant, Arc::new(explicit_chat), base)
            .expect("explicit lora_path keeps 16 stops");
        assert_eq!(target, base);
        assert_eq!(
            prepared.stop,
            Some(openai_protocol::common::StringOrArray::Array(
                sixteen.clone()
            ))
        );
    }

    let mut shadowed_selector: ChatCompletionRequest = validated(json!({
        "model": format!("{SHADOWED}:adapter"),
        "messages": [{"role": "user", "content": "hi"}],
        "stop": distinct(5),
    }))
    .await;
    let stripped_shadow = lora::normalize_model(
        &lora_ctx.worker_registry,
        false,
        None,
        &mut shadowed_selector.model,
        &mut shadowed_selector.lora_path,
    )
    .expect("normalize shadow")
    .expect("shadow stripped");
    assert_eq!(stripped_shadow, SHADOWED);
    let lora_tenant = TenantRequestMeta::new(TenantKey::new("test-tenant"))
        .with_extension(lora::NormalizedChatBase);
    let refusal = lora_router
        .chat_request_for_pipeline(&lora_tenant, Arc::new(shadowed_selector), &stripped_shadow)
        .expect_err("directly served vendor base enforces 4 stops");
    assert_chat_error(refusal, "array_above_max_length").await;

    let alias_lora_ctx = grpc_ctx(regular_routing_mode()).await;
    let alias_sglang_worker = BasicWorkerBuilder::new("grpc://127.0.0.1:3")
        .worker_type(WorkerType::Regular)
        .connection_mode(ConnectionMode::Grpc)
        .runtime_type(RuntimeType::Sglang)
        .model(ModelCard::new("partial-grpc/deepseek-v4-pro").with_alias(SHADOWED))
        .health_config(HealthCheckConfig {
            disable_health_check: true,
            ..Default::default()
        })
        .build();
    alias_lora_ctx
        .worker_registry
        .register(Arc::new(alias_sglang_worker))
        .expect("register aliased sglang");
    let alias_lora_router = GrpcRouter::new(&alias_lora_ctx, Mode::Regular).expect("alias router");
    let mut aliased_selector: ChatCompletionRequest = validated(json!({
        "model": format!("{SHADOWED}:adapter"),
        "messages": [{"role": "user", "content": "hi"}],
        "stop": sixteen,
    }))
    .await;
    let stripped_alias = lora::normalize_model(
        &alias_lora_ctx.worker_registry,
        false,
        None,
        &mut aliased_selector.model,
        &mut aliased_selector.lora_path,
    )
    .expect("normalize aliased vendor")
    .expect("aliased vendor stripped");
    assert_eq!(stripped_alias, SHADOWED);
    let (prepared, target, profile) = alias_lora_router
        .chat_request_for_pipeline(&lora_tenant, Arc::new(aliased_selector), &stripped_alias)
        .expect("aliased vendor selector keeps 16 stops");
    assert_eq!(
        (target.as_str(), profile),
        ("partial-grpc/deepseek-v4-pro", ProviderProfile::DeepSeek)
    );
    assert_eq!(
        prepared.stop,
        Some(openai_protocol::common::StringOrArray::Array(sixteen))
    );

    let unstripped_ctx = grpc_ctx(regular_routing_mode()).await;
    let exact_alias_worker = BasicWorkerBuilder::new("grpc://127.0.0.1:2")
        .worker_type(WorkerType::Regular)
        .connection_mode(ConnectionMode::Grpc)
        .runtime_type(RuntimeType::TokenSpeed)
        .model(ModelCard::new("older-glm/glm-5.2").with_alias("deepseek-v4-pro:adapter"))
        .health_config(HealthCheckConfig {
            disable_health_check: true,
            ..Default::default()
        })
        .build();
    unstripped_ctx
        .worker_registry
        .register(Arc::new(exact_alias_worker))
        .expect("register exact colon alias");
    let unstripped_router = GrpcRouter::new(&unstripped_ctx, Mode::Regular).expect("router");
    let mut unstripped_chat: ChatCompletionRequest = validated(json!({
        "model": "deepseek-v4-pro:adapter",
        "messages": [{"role": "user", "content": "hi"}],
        "stop": distinct(5),
    }))
    .await;
    assert_eq!(
        lora::normalize_model(
            &unstripped_ctx.worker_registry,
            false,
            None,
            &mut unstripped_chat.model,
            &mut unstripped_chat.lora_path,
        )
        .expect("normalize"),
        None
    );
    let tenant = TenantRequestMeta::new(TenantKey::new("test-tenant"));
    let refusal = unstripped_router
        .chat_request_for_pipeline(
            &tenant,
            Arc::new(unstripped_chat),
            "deepseek-v4-pro:adapter",
        )
        .expect_err("unstripped colon alias enforces 4-stop cap");
    assert_chat_error(refusal, "array_above_max_length").await;
}

#[tokio::test]
async fn a_k3_card_discards_only_the_thinking_switch_deepseek_supplied() {
    const ALIAS: &str = "projected-thinking/deepseek-v4-pro";
    let ctx = grpc_ctx(regular_routing_mode()).await;
    let seen = Seen::default();
    serve(
        &ctx,
        &seen,
        ModelCard::new("projected-thinking/kimi-k3").with_alias(ALIAS),
    )
    .await;
    let router = GrpcRouter::new(&ctx, Mode::Regular).expect("regular router");
    for (kwargs, enabled) in [
        (json!(null), false),
        (json!({"unrelated": 1}), false),
        (json!({"thinking": null}), false),
        (json!({"thinking": true}), true),
        (json!({"thinking": false}), false),
        (json!({"enable_thinking": true}), true),
        (json!({"enable_thinking": false}), false),
    ] {
        let req: ChatCompletionRequest = validated(json!({
            "model": ALIAS, "messages": [{"role": "user", "content": "hi"}],
            "reasoning_effort":"minimal", "chat_template_kwargs":kwargs,
        }))
        .await;
        assert_eq!(req.reasoning_effort.as_deref(), Some("low"));
        let (chat, _, provider) = router
            .chat_request_for_pipeline(
                &TenantRequestMeta::new(TenantKey::new("test-tenant")),
                Arc::new(req),
                ALIAS,
            )
            .expect("K3 chat");
        assert_eq!(provider, ProviderProfile::Kimi);
        assert_eq!(chat.reasoning_effort.as_deref(), Some("minimal"));
        assert_eq!(
            serde_json::to_value(&chat.chat_template_kwargs).expect("kwargs"),
            kwargs
        );
        assert_eq!(
            kimi_k3_xtml::resolve_thinking(
                chat.chat_template_kwargs.as_ref(),
                chat.template_thinking_for(provider)
            ),
            enabled
        );
    }
}

#[tokio::test]
async fn only_k31_accepts_medium_through_an_opaque_card_alias() {
    const K3: &str = "medium-level/plain";
    const K31: &str = "medium-level/pro";
    const K31_OVER_K3: &str = "medium-level/kimi-k3.1-pro";
    const K31_OVER_OPAQUE: &str = "medium-level/other/kimi-k3.1-pro";
    const LIVE: &str = "medium-level/moonshotai/Kimi-K3.1-Pro";
    const CONFIGURED: &str = "medium-level/configured";
    ProviderProfile::register_model_aliases([(CONFIGURED, LIVE)]);
    let ctx = grpc_ctx(regular_routing_mode()).await;
    let seen = Seen::default();
    serve(
        &ctx,
        &seen,
        ModelCard::new("medium-level/kimi-k3")
            .with_alias(K3)
            .with_alias(K31_OVER_K3),
    )
    .await;
    serve(
        &ctx,
        &seen,
        ModelCard::new("medium-level/opaque").with_alias(K31_OVER_OPAQUE),
    )
    .await;
    serve(
        &ctx,
        &seen,
        ModelCard::new(LIVE).with_alias(K31).with_alias(CONFIGURED),
    )
    .await;
    let router = GrpcRouter::new(&ctx, Mode::Regular).expect("regular router");
    let medium = json!({"thinking":{"effort":"medium"}});
    for model in [K3, K31_OVER_K3] {
        assert_refused_before_dispatch(
            chat_under_alias(&router, model, medium.clone()).await,
            &seen,
            "thinking_effort_invalid",
        )
        .await;
    }
    for model in [K31, LIVE, CONFIGURED, K31_OVER_OPAQUE] {
        let response = chat_under_alias(&router, model, medium.clone()).await;
        assert_eq!(response.status(), StatusCode::OK, "{model}");
        assert_eq!(prompt_sent(&seen), Some(vec![EFFORT_ID, 205]));
    }
    assert_refused_before_dispatch(
        chat_under_alias(&router, K31, json!({"thinking":{"effort":"bogus"}})).await,
        &seen,
        "thinking_effort_invalid",
    )
    .await;
}

#[tokio::test]
async fn a_k2_alias_applies_k3_rules_only_when_the_k3_worker_is_live() {
    const ALIAS: &str = "check-live-target/kimi-k2";
    const K3: &str = "check-live-target/kimi-k3";
    const K2: &str = "check-live-target/moonshotai/Kimi-K2.6";
    ProviderProfile::register_model_aliases([(ALIAS, K3)]);
    for live in [K2, K3] {
        let ctx = grpc_ctx(regular_routing_mode()).await;
        let seen = Seen::default();
        serve(&ctx, &seen, ModelCard::new(live).with_alias(ALIAS)).await;
        let router = GrpcRouter::new(&ctx, Mode::Regular).expect("regular router");
        let bare: ChatCompletionRequest = validated(json!({
            "model": ALIAS, "messages": [{"role": "user", "content": "hi"}],
        }))
        .await;
        assert_eq!((bare.temperature, bare.top_p, bare.n), (None, None, None));
        let (prepared, target, _) = router
            .chat_request_for_pipeline(
                &TenantRequestMeta::new(TenantKey::new("test-tenant")),
                Arc::new(bare),
                ALIAS,
            )
            .expect("valid chat");
        assert_eq!(target, live);
        let expected = if live == K3 {
            (Some(1.0), Some(0.95), Some(1))
        } else {
            (None, None, None)
        };
        assert_eq!((prepared.temperature, prepared.top_p, prepared.n), expected);
        let response = chat_under_alias(&router, ALIAS, json!({"top_p":0.8})).await;
        if live == K3 {
            assert_refused_before_dispatch(response, &seen, "top_p_not_allowed").await;
        } else {
            assert_eq!(response.status(), StatusCode::OK);
            let sp = seen
                .lock()
                .expect("recorded request")
                .take()
                .expect("K2 reached engine")
                .sampling_params
                .expect("sampling params");
            assert_eq!(sp.top_p, Some(0.8));
        }
    }
}

#[cfg(feature = "gateway-api")]
#[tokio::test]
async fn a_grpc_alias_outside_the_requested_pool_does_not_apply_k3_rules() {
    use smg_worker::inference_pool::InferencePoolKey;

    use crate::routers::inference_pool::InferencePoolScope;

    const ALIAS: &str = "scoped-grpc/fast";
    let ctx = grpc_ctx(regular_routing_mode()).await;
    let seen = Seen::default();
    serve(
        &ctx,
        &seen,
        ModelCard::new("scoped-grpc/kimi-k3").with_alias(ALIAS),
    )
    .await;
    let scope = InferencePoolScope::new(InferencePoolKey::new("ml", "empty").expect("pool"), None);
    let tenant =
        TenantRequestMeta::new(TenantKey::new("test-tenant")).with_extension(Arc::new(scope));
    for (mode, code) in [
        (Mode::Regular, "inference_pool_unavailable"),
        (Mode::PrefillDecode, "inference_pool_unsupported_mode"),
    ] {
        let router = GrpcRouter::new(&ctx, mode).expect("gRPC router");
        let chat: ChatCompletionRequest = validated(json!({
            "model":ALIAS,"messages":[{"role":"user","content":"hi"}],"top_p":0.8
        }))
        .await;
        let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
        let _guard = metrics::set_default_local_recorder(&recorder);
        let response = router
            .route_chat(None, &tenant, Arc::new(chat), ALIAS)
            .await;
        assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(error::extract_error_code_from_response(&response), code);
        assert!(prompt_sent(&seen).is_none());
        assert_early_refusal(&recorder.handle().render(), "scoped-grpc/kimi-k3", "chat");
    }
}

#[tokio::test]
async fn a_changed_profile_keeps_the_missing_decode_refusal_during_content_validation() {
    use crate::middleware::ReportedRefusal;

    const FAST: &str = "partial-tool/fast";
    const PROD: &str = "partial-tool/prod";
    const FLASH: &str = "partial-tool/glm-5.3-flash";
    ProviderProfile::register_model_aliases([(FAST, FLASH), (PROD, FLASH)]);
    let ctx = grpc_ctx(pd_routing_mode()).await;
    let seen = Seen::default();
    serve_role(
        &ctx,
        &seen,
        ModelCard::new(PROD).with_alias(FAST),
        WorkerType::Prefill,
    )
    .await;
    let router = GrpcRouter::new(&ctx, Mode::PrefillDecode).expect("router");
    let tenant = TenantRequestMeta::new(TenantKey::new("test-tenant"));
    let invalid = validated::<ChatCompletionRequest>(json!({
        "model": FAST,
        "messages": [{"role":"user", "content":[{"type":"refusal", "refusal":"x"}]}],
    }))
    .await;
    let mut undeclared = tool_reference_chat(FAST).await;
    undeclared.tools = None;
    for chat in [invalid, undeclared] {
        let response = router.route_chat(None, &tenant, Arc::new(chat), FAST).await;
        assert!(!response.headers().contains_key(RETRY_AFTER));
        assert_refused_before_dispatch(response, &seen, "unsupported_content_part").await;
    }

    let chat = tool_reference_chat(FAST).await;
    let response = router.route_chat(None, &tenant, Arc::new(chat), FAST).await;
    assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(
        error::extract_error_code_from_response(&response),
        "no_available_workers"
    );
    assert!(response.headers().contains_key(RETRY_AFTER));
    assert!(response.extensions().get::<ReportedRefusal>().is_some());
    assert!(prompt_sent(&seen).is_none());
    register_worker(
        &ctx,
        "grpc://127.0.0.1:9197",
        WorkerType::Decode,
        ModelCard::new(PROD).with_alias(FAST),
    );
    let chat = tool_reference_chat(FAST).await;
    let response = router.route_chat(None, &tenant, Arc::new(chat), FAST).await;
    assert_refused_before_dispatch(response, &seen, "unsupported_content_part").await;
}

#[tokio::test]
async fn a_shadowed_glm54_tool_reference_refusal_keeps_the_missing_decode_503() {
    use crate::middleware::ReportedRefusal;

    const CARD_GLM52: &str = "partial-shadow-glm54/glm-5.2";
    const PROD: &str = "partial-shadow-glm54/prod";
    ProviderProfile::register_model_aliases([(PROD, "partial-shadow-glm54/glm-5.4")]);
    assert_eq!(ProviderProfile::for_model(PROD), ProviderProfile::Zai);
    assert_eq!(
        ProviderProfile::for_resolved_model(CARD_GLM52, Some(PROD)),
        ProviderProfile::Zai
    );

    let ctx = grpc_ctx(pd_routing_mode()).await;
    let seen = Seen::default();
    serve_role(
        &ctx,
        &seen,
        ModelCard::new(PROD).with_alias(CARD_GLM52),
        WorkerType::Prefill,
    )
    .await;
    let router = GrpcRouter::new(&ctx, Mode::PrefillDecode).expect("router");
    let tenant = TenantRequestMeta::new(TenantKey::new("test-tenant"));

    let mut undeclared = tool_reference_chat(CARD_GLM52).await;
    undeclared.tools = None;
    let response = router
        .route_chat(None, &tenant, Arc::new(undeclared), CARD_GLM52)
        .await;
    assert!(!response.headers().contains_key(RETRY_AFTER));
    assert_refused_before_dispatch(response, &seen, "unsupported_content_part").await;

    let chat = tool_reference_chat(CARD_GLM52).await;
    let response = router
        .route_chat(None, &tenant, Arc::new(chat), CARD_GLM52)
        .await;
    assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(
        error::extract_error_code_from_response(&response),
        "no_available_workers"
    );
    assert!(response.headers().contains_key(RETRY_AFTER));
    assert!(response.extensions().get::<ReportedRefusal>().is_some());
    assert!(prompt_sent(&seen).is_none());

    register_worker(
        &ctx,
        "grpc://127.0.0.1:9196",
        WorkerType::Decode,
        ModelCard::new(PROD).with_alias(CARD_GLM52),
    );
    let chat = tool_reference_chat(CARD_GLM52).await;
    let response = router
        .route_chat(None, &tenant, Arc::new(chat), CARD_GLM52)
        .await;
    assert_refused_before_dispatch(response, &seen, "unsupported_content_part").await;
}

#[tokio::test]
async fn an_aliased_glm54_responses_effort_refusal_keeps_the_missing_decode_503() {
    use crate::middleware::ReportedRefusal;

    const FAST: &str = "partial-glm54-responses/fast";
    const LIVE: &str = "partial-glm54-responses/glm-5.4";

    let ctx = grpc_ctx(pd_routing_mode()).await;
    let seen = Seen::default();
    serve_role(
        &ctx,
        &seen,
        ModelCard::new(LIVE).with_alias(FAST),
        WorkerType::Prefill,
    )
    .await;
    let router = GrpcRouter::new(&ctx, Mode::PrefillDecode).expect("router");
    let tenant = TenantRequestMeta::new(TenantKey::new("test-tenant"));

    let body: ResponsesRequest = validated(json!({
        "model": FAST,
        "input": "hi",
        "reasoning": {"effort": "none"},
    }))
    .await;
    let response = router.route_responses(None, &tenant, body, FAST).await;
    assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(
        error::extract_error_code_from_response(&response),
        "no_available_workers"
    );
    assert!(response.headers().contains_key(RETRY_AFTER));
    assert!(response.extensions().get::<ReportedRefusal>().is_some());
    assert!(prompt_sent(&seen).is_none());

    register_worker(
        &ctx,
        "grpc://127.0.0.1:9195",
        WorkerType::Decode,
        ModelCard::new(LIVE).with_alias(FAST),
    );
    let body: ResponsesRequest = validated(json!({
        "model": FAST,
        "input": "hi",
        "reasoning": {"effort": "none"},
    }))
    .await;
    let response = router.route_responses(None, &tenant, body, FAST).await;
    assert_refused_before_dispatch(response, &seen, "reasoning_effort_not_allowed").await;
}

#[tokio::test]
async fn media_plan_refusals_check_whether_the_canonical_tools_would_have_worked() {
    use crate::routers::grpc::testing::tools_message_tokenizer;

    const FAST: &str = "image-tools/fast";
    const PROD: &str = "image-tools/prod";
    ProviderProfile::register_model_aliases([(PROD, "image-tools/deepseek-v4-pro")]);
    assert_eq!(ProviderProfile::for_model(PROD), ProviderProfile::DeepSeek);
    assert_eq!(
        ProviderProfile::for_resolved_model(FAST, Some(PROD)),
        ProviderProfile::Generic
    );
    let ctx = grpc_ctx(pd_routing_mode()).await;
    let tokenizer = tools_message_tokenizer();
    ctx.tokenizer_registry
        .load(PROD, PROD, "mock", || async move { Ok(tokenizer) })
        .await
        .expect("tokenizer");
    let seen = Seen::default();
    let register = |port, role| {
        register_worker(
            &ctx,
            &format!("grpc://127.0.0.1:{port}"),
            role,
            ModelCard::new(PROD).with_alias(FAST),
        );
    };
    register(
        spawn_recording_engine(Arc::clone(&seen), None).await,
        WorkerType::Prefill,
    );
    let router = GrpcRouter::new(&ctx, Mode::PrefillDecode).expect("router");
    let tenant = TenantRequestMeta::new(TenantKey::new("test-tenant"));
    for paired in [false, true] {
        if paired {
            register(
                spawn_recording_engine(Arc::clone(&seen), None).await,
                WorkerType::Decode,
            );
        }
        for choice in ["auto", "none"] {
            let chat = validated::<ChatCompletionRequest>(json!({
                "model":FAST, "tool_choice":choice, "tools":[tool("lookup")],
                "messages":[
                    {"role":"developer", "content":[{"type":"text","text":"Be brief."},
                        {"type":"image_url","image_url":{"url":"https://example.com/1.png"}}]},
                    {"role":"user", "content":[{"type":"image_url","image_url":{"url":"https://example.com/2.png"}},
                        {"type":"text","text":"Describe it."}]}
                ]
            })).await;
            let response = router.route_chat(None, &tenant, Arc::new(chat), FAST).await;
            if !paired && choice == "none" {
                assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
                assert_eq!(
                    error::extract_error_code_from_response(&response),
                    "no_available_workers"
                );
                assert!(response.headers().contains_key(RETRY_AFTER));
            } else {
                assert!(!response.headers().contains_key(RETRY_AFTER));
                assert_chat_error(response, "unsupported_content_part").await;
            }
            assert!(prompt_sent(&seen).is_none());
        }
    }
}

#[tokio::test]
async fn encoder_only_media_is_retryable_before_and_after_tokenizer_loading() {
    use llm_tokenizer::traits::Tokenizer;

    const LIVE: &str = "loading-epd/glm-5.3-flash";
    const FAST: &str = "loading-epd/fast";
    let ctx = grpc_ctx(epd_routing_mode()).await;
    assert!(!ctx.router_config.is_sglang_epd());
    register_worker(
        &ctx,
        "grpc://127.0.0.1:9198",
        WorkerType::Encode,
        ModelCard::new(LIVE).with_alias(FAST),
    );
    let router = GrpcRouter::new(&ctx, Mode::EncodePrefillDecode).expect("router");
    let tenant = TenantRequestMeta::new(TenantKey::new("test-tenant"));
    for loaded in [false, true] {
        if loaded {
            let tokenizer: Arc<dyn Tokenizer> = Arc::new(llm_tokenizer::MockTokenizer::new());
            ctx.tokenizer_registry
                .load(LIVE, LIVE, "mock", || async move { Ok(tokenizer) })
                .await
                .expect("tokenizer");
        }
        assert_eq!(ctx.tokenizer_registry.get(LIVE).is_some(), loaded);
        let chat = validated::<ChatCompletionRequest>(json!({
            "model":FAST, "thinking":{"type":"disabled"},
            "messages":[{"role":"user", "content":[{"type":"image_url", "image_url":{"url":"https://example.com/image.png"}}]}]
        })).await;
        let response = router.route_chat(None, &tenant, Arc::new(chat), FAST).await;
        assert_eq!(
            response.status(),
            StatusCode::SERVICE_UNAVAILABLE,
            "loaded={loaded}"
        );
        assert_eq!(
            error::extract_error_code_from_response(&response),
            "no_available_workers"
        );
        assert!(response.headers().contains_key(RETRY_AFTER));
        let reason = placement::refusal_reason(&response).expect("missing pair");
        assert!(
            reason.contains("prefill") && reason.contains("decode"),
            "{reason}"
        );
    }
}

#[cfg(feature = "gateway-api")]
#[tokio::test]
async fn an_out_of_pool_alias_cannot_reject_a_tool_reference_during_chat_preparation() {
    use smg_worker::inference_pool::InferencePoolKey;

    use crate::routers::inference_pool::InferencePoolScope;

    const FAST: &str = "scoped-tool/fast";
    const PROD: &str = "scoped-tool/prod";
    const FLASH: &str = "scoped-tool/glm-5.3-flash";
    ProviderProfile::register_model_aliases([(FAST, FLASH), (PROD, FLASH)]);
    let ctx = grpc_ctx(regular_routing_mode()).await;
    let seen = Seen::default();
    serve(&ctx, &seen, ModelCard::new(PROD).with_alias(FAST)).await;
    let router = GrpcRouter::new(&ctx, Mode::Regular).expect("regular router");
    let tenant = TenantRequestMeta::new(TenantKey::new("test-tenant"));
    let scope = InferencePoolScope::new(InferencePoolKey::new("ml", "empty").expect("pool"), None);
    let scoped = tenant.clone().with_extension(Arc::new(scope));

    let chat = tool_reference_chat(FAST).await;
    let response = router.route_chat(None, &tenant, Arc::new(chat), FAST).await;
    assert_refused_before_dispatch(response, &seen, "unsupported_content_part").await;

    let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
    let _guard = metrics::set_default_local_recorder(&recorder);
    let chat = tool_reference_chat(FAST).await;
    let response = router.route_chat(None, &scoped, Arc::new(chat), FAST).await;
    assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(
        error::extract_error_code_from_response(&response),
        "inference_pool_unavailable"
    );
    assert!(prompt_sent(&seen).is_none());
    assert_early_refusal(&recorder.handle().render(), PROD, "chat");
}

fn assert_early_refusal(rendered: &str, model: &str, endpoint: &str) {
    let labels = [
        format!("model=\"{model}\""),
        format!("endpoint=\"{endpoint}\""),
    ];
    for name in [
        "smg_router_requests_total",
        "smg_router_request_errors_total",
    ] {
        smg_worker::test_support::assert_metric(rendered, name, &[&labels[0], &labels[1]], "1");
    }
}

#[cfg(feature = "gateway-api")]
#[tokio::test]
async fn an_empty_pool_takes_precedence_over_an_orphan_tool_result() {
    use smg_worker::inference_pool::InferencePoolKey;

    use crate::routers::inference_pool::InferencePoolScope;
    const SERVED: &str = "gpt-4o-scoped-response";
    const FAST: &str = "scope-routing/fast";
    ProviderProfile::register_model_aliases([(SERVED, "scope-routing/backup")]);
    let ctx = grpc_ctx(regular_routing_mode()).await;
    let seen = Seen::default();
    serve(&ctx, &seen, ModelCard::new(SERVED).with_alias(FAST)).await;
    let router = GrpcRouter::new(&ctx, Mode::Regular).expect("regular router");
    let scope = InferencePoolScope::new(
        InferencePoolKey::new("ml", "empty").expect("pool key"),
        None,
    );
    let tenant =
        TenantRequestMeta::new(TenantKey::new("test-tenant")).with_extension(Arc::new(scope));
    for stream in [false, true] {
        let body: ResponsesRequest = validated(json!({
            "model": FAST, "stream": stream,
            "input": [
                {"type":"message", "role":"user", "content":[{"type":"input_text", "text":"hi"}]},
                {"type":"function_call_output", "call_id":"orphan", "output":"ok"}
            ]
        }))
        .await;
        let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
        let _guard = metrics::set_default_local_recorder(&recorder);
        let response = router.route_responses(None, &tenant, body, FAST).await;
        assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(
            error::extract_error_code_from_response(&response),
            "inference_pool_unavailable"
        );
        assert!(prompt_sent(&seen).is_none());
        assert_early_refusal(&recorder.handle().render(), SERVED, "responses");
    }
    assert_eq!(
        orphan_tool_result(&router, &seen, FAST).await,
        (StatusCode::BAD_REQUEST, false)
    );
}

#[tokio::test]
async fn a_live_deepseek_alias_projects_the_typed_toggle_below_explicit_overrides() {
    const LIVE: &str = "toggle-projection/deepseek-v4-pro";
    const FAST: &str = "toggle-projection/fast";
    ProviderProfile::register_model_aliases([(LIVE, "toggle-projection/MiniMax-M3")]);
    let ctx = grpc_ctx(regular_routing_mode()).await;
    let seen = Seen::default();
    serve(&ctx, &seen, ModelCard::new(LIVE).with_alias(FAST)).await;
    let router = GrpcRouter::new(&ctx, Mode::Regular).expect("regular router");
    let tenant = TenantRequestMeta::new(TenantKey::new("test-tenant"));
    for (kwargs, expected) in [
        (json!(null), false),
        (json!({"thinking":null}), false),
        (json!({"thinking":true}), true),
        (json!({"enable_thinking":true}), true),
        (json!({"thinking":false}), false),
    ] {
        let body: ChatCompletionRequest = validated(json!({
            "model": FAST, "messages":[{"role":"user","content":"hi"}],
            "thinking":{"type":"disabled"},"reasoning_effort":"high", "chat_template_kwargs":kwargs,
        }))
        .await;
        let (chat, _, profile) = router
            .chat_request_for_pipeline(&tenant, Arc::new(body), FAST)
            .expect("valid DeepSeek chat");
        assert_eq!(profile, ProviderProfile::DeepSeek);
        let args = chat
            .chat_template_kwargs
            .as_ref()
            .expect("projected thinking switch");
        assert_eq!(args["thinking"], expected);
    }
}

#[tokio::test]
async fn a_live_glm53_maps_chat_and_responses_under_unversioned_and_older_names() {
    const LIVE: &str = "effort-routing-vendor/glm-5.3";
    const ALIAS: &str = "effort-routing-vendor/glm-prod";
    const OLDER: &str = "effort-routing-vendor/glm-5.2";
    const BACKUP: &str = "effort-routing-vendor/MiniMax-M3";
    ProviderProfile::register_model_aliases([(ALIAS, BACKUP), (LIVE, BACKUP)]);
    let ctx = grpc_ctx(regular_routing_mode()).await;
    let seen = Seen::default();
    serve(
        &ctx,
        &seen,
        ModelCard::new(LIVE).with_alias(ALIAS).with_alias(OLDER),
    )
    .await;
    let router = GrpcRouter::new(&ctx, Mode::Regular).expect("regular router");
    for alias in [ALIAS, OLDER] {
        assert_eq!(
            minimal_effort_prompts(&router, &seen, alias).await,
            [[EFFORT_ID, LOW_ID]; 3].map(Vec::from)
        );
        for (fields, code) in [
            (
                json!({"thinking":{"type":"disabled"}}),
                "thinking_disabled_not_supported",
            ),
            (
                json!({"reasoning_effort":"none"}),
                "reasoning_effort_not_allowed",
            ),
        ] {
            assert_refused_before_dispatch(
                chat_under_alias(&router, alias, fields).await,
                &seen,
                code,
            )
            .await;
        }
    }
}

#[tokio::test]
async fn streamed_kimi_and_minimax_card_aliases_report_usage_unless_opted_out() {
    const K31: &str = "usage-alias/kimi-k3.1-pro";
    const MINI: &str = "usage-alias/MiniMax-M3";
    const BACKUP: &str = "usage-alias/deepseek-v4-pro";
    ProviderProfile::register_model_aliases([(K31, BACKUP), (MINI, BACKUP)]);
    for live in [K31, MINI] {
        let alias = "usage-alias/fast";
        let ctx = grpc_ctx(regular_routing_mode()).await;
        let seen = Seen::default();
        serve(&ctx, &seen, ModelCard::new(live).with_alias(alias)).await;
        let router = GrpcRouter::new(&ctx, Mode::Regular).expect("regular router");
        for (options, expected) in [
            (json!(null), true),
            (json!({}), true),
            (json!({"include_usage":false}), false),
            (json!({"include_usage":true}), true),
        ] {
            let response = chat_under_alias(
                &router,
                alias,
                json!({"stream":true,"stream_options":options}),
            )
            .await;
            assert_eq!(response.status(), StatusCode::OK);
            let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
                .await
                .expect("chat stream");
            let stream = std::str::from_utf8(&bytes).expect("UTF-8 event stream");
            let (mut finished, mut done, mut usage) = (false, false, false);
            for line in stream.lines() {
                assert_ne!(line.trim(), "event: error", "{stream}");
                let Some(data) = line.strip_prefix("data:").map(str::trim) else {
                    continue;
                };
                assert!(!done, "data after [DONE]: {stream}");
                if data == "[DONE]" {
                    done = true;
                    continue;
                }
                let chunk: serde_json::Value =
                    serde_json::from_str(data).expect("valid chat chunk");
                assert!(chunk.get("error").is_none(), "{stream}");
                if let Some(reason) = chunk["choices"][0]["finish_reason"].as_str() {
                    assert_eq!(reason, "stop", "{stream}");
                    finished = true;
                }
                usage |= chunk["usage"].is_object();
            }
            assert!(finished && done, "unfinished stream: {stream}");
            assert_eq!(usage, expected, "{live}: {stream}");
            assert!(prompt_sent(&seen).is_some());
        }
    }
}

#[tokio::test]
async fn an_opaque_target_uses_unanimous_k3_names_not_a_k2_card_alias() {
    const ALIAS: &str = "family-consensus/kimi-k2";
    const LIVE: &str = "family-consensus/prod";
    const MIXED: &str = "family-consensus/mixed";
    const MIXED_ALIAS: &str = "family-consensus/kimi-k2-other";
    ProviderProfile::register_model_aliases([
        ("family-consensus/kimi-k3", LIVE),
        ("family-consensus/kimi-k3.1", LIVE),
        ("family-consensus/kimi-k3-other", MIXED),
        ("family-consensus/kimi-k2-old", MIXED),
    ]);
    let ctx = grpc_ctx(regular_routing_mode()).await;
    let seen = Seen::default();
    serve(&ctx, &seen, ModelCard::new(LIVE).with_alias(ALIAS)).await;
    serve(&ctx, &seen, ModelCard::new(MIXED).with_alias(MIXED_ALIAS)).await;
    let router = GrpcRouter::new(&ctx, Mode::Regular).expect("regular router");
    for (fields, code) in [
        (json!({"n":2}), "n_not_allowed"),
        (json!({"top_p":0.8}), "top_p_not_allowed"),
        (
            json!({"thinking":{"effort":"medium"}}),
            "thinking_effort_invalid",
        ),
    ] {
        assert_refused_before_dispatch(chat_under_alias(&router, ALIAS, fields).await, &seen, code)
            .await;
    }
    assert_eq!(
        chat_under_alias(&router, MIXED_ALIAS, json!({"top_p":0.8}))
            .await
            .status(),
        StatusCode::OK
    );
    assert!(prompt_sent(&seen).is_some());
}

#[tokio::test]
async fn non_flash_glm_restores_sampling_and_rejects_flash_only_values() {
    const ALIAS: &str = "sampling-restore/glm-5.3-flash";
    let ctx = grpc_ctx(regular_routing_mode()).await;
    let seen = Seen::default();
    serve(
        &ctx,
        &seen,
        ModelCard::new("sampling-restore/glm-5.3").with_alias(ALIAS),
    )
    .await;
    let router = GrpcRouter::new(&ctx, Mode::Regular).expect("regular router");
    for (fields, code) in [
        (
            json!({"temperature":0.7, "top_p":0.0, "top_k":42}),
            "decimal_below_min_value",
        ),
        (
            json!({"do_sample":false, "temperature":-0.5}),
            "decimal_below_min_value",
        ),
    ] {
        assert_refused_before_dispatch(chat_under_alias(&router, ALIAS, fields).await, &seen, code)
            .await;
    }
    let payload = assert_refused_before_dispatch(
        chat_under_alias(&router, ALIAS, json!({"do_sample":false, "top_k":0})).await,
        &seen,
        "invalid_value",
    )
    .await;
    assert_eq!(
        (
            payload["error"]["param"].as_str(),
            payload["error"]["message"].as_str(),
        ),
        (
            Some("top_k"),
            Some("Invalid 'top_k': top_k must be -1 (disabled) or at least 1."),
        ),
        "{payload}"
    );
    let response = chat_under_alias(
        &router,
        ALIAS,
        json!({"do_sample":false, "temperature":0.7,"top_p":0.8,"top_k":42}),
    )
    .await;
    assert_eq!(response.status(), StatusCode::OK);
    let sp = seen
        .lock()
        .expect("request")
        .take()
        .expect("dispatch")
        .sampling_params
        .expect("sampling");
    assert_eq!(
        (sp.temperature, sp.top_p, sp.top_k),
        (Some(0.7), Some(0.8), Some(42))
    );
}

#[tokio::test]
async fn responses_counts_each_success_once_and_no_internal_chat_turns() {
    use smg_worker::test_support::assert_metric;
    const MODEL: &str = "logical-responses/served";
    const ALIAS: &str = "logical-responses/fast";
    let ctx = grpc_ctx(regular_routing_mode()).await;
    let seen = Seen::default();
    serve(&ctx, &seen, ModelCard::new(MODEL).with_alias(ALIAS)).await;
    let router = GrpcRouter::new(&ctx, Mode::Regular).expect("regular router");
    let tenant = TenantRequestMeta::new(TenantKey::new("test-tenant"));
    for stream in [false, true] {
        let body: ResponsesRequest =
            validated(json!({"model":ALIAS,"input":"hello","stream":stream})).await;
        let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
        let _guard = metrics::set_default_local_recorder(&recorder);
        let response = router.route_responses(None, &tenant, body, ALIAS).await;
        assert_eq!(response.status(), StatusCode::OK);
        axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .expect("full body");
        assert!(prompt_sent(&seen).is_some());
        let rendered = recorder.handle().render();
        assert_metric(
            &rendered,
            "smg_router_requests_total",
            &[
                r#"model="logical-responses/served""#,
                r#"endpoint="responses""#,
                &format!("streaming=\"{stream}\""),
            ],
            "1",
        );
        assert_eq!(
            rendered
                .lines()
                .filter(|line| line.starts_with("smg_router_requests_total{"))
                .count(),
            1,
            "{rendered}"
        );
        assert!(
            !rendered.contains("smg_router_request_errors_total{"),
            "{rendered}"
        );
    }
}

#[tokio::test]
async fn a_direct_lora_base_checks_the_original_thinking_type() {
    use openai_protocol::chat::ThinkingType;

    for (adapter, base) in [
        ("direct-base/kimi-k3:adapter", "direct-base/kimi-k3"),
        ("direct-base/glm-5.3:adapter", "direct-base/glm-5.3"),
    ] {
        ProviderProfile::register_model_aliases([(adapter, "direct-base/deepseek-v4-pro")]);
        let ctx = grpc_ctx(regular_routing_mode()).await;
        let worker = BasicWorkerBuilder::new("grpc://127.0.0.1:1")
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Grpc)
            .runtime_type(RuntimeType::Sglang)
            .model(ModelCard::new(base))
            .health_config(HealthCheckConfig {
                disable_health_check: true,
                ..Default::default()
            })
            .build();
        ctx.worker_registry
            .register(Arc::new(worker))
            .expect("register SGLang");
        let router = GrpcRouter::new(&ctx, Mode::Regular).expect("regular router");
        let mut chat: ChatCompletionRequest = validated(json!({
            "model":adapter, "messages":[{"role":"user","content":"hi"}], "thinking":{"type":"adaptive"}
        })).await;
        assert_eq!(
            chat.thinking.as_ref().and_then(|t| t.r#type),
            Some(ThinkingType::Enabled)
        );
        let normalized = lora::normalize_model(
            &ctx.worker_registry,
            false,
            None,
            &mut chat.model,
            &mut chat.lora_path,
        )
        .expect("normalize")
        .expect("adapter");
        assert_eq!(normalized, base);
        assert!(ctx.worker_registry.resolve_model_alias(base).is_none());
        let tenant = TenantRequestMeta::new(TenantKey::new("test-tenant"))
            .with_extension(lora::NormalizedChatBase);
        let refusal = router
            .chat_request_for_pipeline(&tenant, Arc::new(chat), base)
            .expect_err("adaptive is unsupported");
        assert_chat_error(refusal, "thinking_type_not_supported").await;
    }
}

#[tokio::test]
async fn older_glm_checks_effort_and_toggle_before_deepseek_rewrites() {
    const ALIAS: &str = "older-glm/deepseek-v4-pro";
    let ctx = grpc_ctx(regular_routing_mode()).await;
    let seen = Seen::default();
    serve(
        &ctx,
        &seen,
        ModelCard::new("older-glm/glm-5.2").with_alias(ALIAS),
    )
    .await;
    let router = GrpcRouter::new(&ctx, Mode::Regular).expect("regular router");
    for (fields, code) in [
        (
            json!({"thinking":{"type":"adaptive"}}),
            "thinking_type_not_supported",
        ),
        (
            json!({"thinking":{"effort":"ultra"}}),
            "reasoning_effort_not_allowed",
        ),
        (
            json!({"reasoning_effort":"ultra"}),
            "reasoning_effort_not_allowed",
        ),
    ] {
        assert_refused_before_dispatch(chat_under_alias(&router, ALIAS, fields).await, &seen, code)
            .await;
    }
    assert_eq!(
        chat_under_alias(&router, ALIAS, json!({"thinking":{"type":"disabled"}}))
            .await
            .status(),
        StatusCode::OK
    );
    assert!(prompt_sent(&seen).is_some());
}

#[tokio::test]
async fn direct_k3_shadows_a_configured_k31_target_for_medium_effort() {
    const BASE: &str = "priority-case/kimi-k3";
    ProviderProfile::register_model_aliases([(BASE, "priority-case/kimi-k3.1-pro")]);
    let ctx = grpc_ctx(regular_routing_mode()).await;
    let seen = Seen::default();
    serve(&ctx, &seen, ModelCard::new(BASE)).await;
    let router = GrpcRouter::new(&ctx, Mode::Regular).expect("regular router");
    let response = chat_under_alias(&router, BASE, json!({"thinking":{"effort":"medium"}})).await;
    assert_refused_before_dispatch(response, &seen, "thinking_effort_invalid").await;
}

#[tokio::test]
async fn a_shadowed_glm52_registration_does_not_remove_the_active_flash_contract() {
    const FLASH: &str = "mixed-glm/glm-5.3-flash";
    const OLDER: &str = "mixed-glm/glm-5.2";
    const PROD: &str = "mixed-glm/prod";
    ProviderProfile::register_model_aliases([(FLASH, PROD), (OLDER, PROD)]);
    let ctx = grpc_ctx(regular_routing_mode()).await;
    let seen = Seen::default();
    serve(&ctx, &seen, ModelCard::new(OLDER)).await;
    serve(
        &ctx,
        &seen,
        ModelCard::new(PROD).with_alias(FLASH).with_alias(OLDER),
    )
    .await;
    assert_eq!(
        ctx.worker_registry.resolve_model_alias(FLASH).as_deref(),
        Some(PROD)
    );
    assert!(ctx.worker_registry.resolve_model_alias(OLDER).is_none());
    let router = GrpcRouter::new(&ctx, Mode::Regular).expect("regular router");
    let response = chat_under_alias(
        &router,
        FLASH,
        json!({"temperature":0.7,"top_p":0,"top_k":42}),
    )
    .await;
    assert_eq!(response.status(), StatusCode::OK);
    let params = seen
        .lock()
        .expect("request")
        .take()
        .expect("dispatch")
        .sampling_params
        .expect("sampling");
    assert_eq!(
        (params.temperature, params.top_p, params.top_k),
        (Some(0.7), Some(1.0), Some(1))
    );
    assert_eq!(
        minimal_effort_prompts(&router, &seen, FLASH).await,
        [[EFFORT_ID, LOW_ID]; 3].map(Vec::from)
    );
}

#[tokio::test]
async fn generic_live_alias_recovers_the_original_effort_and_thinking_override() {
    const FAST: &str = "original-thinking/fast";
    const OTHER: &str = "original-thinking/other";
    ProviderProfile::register_model_aliases([
        (FAST, "original-thinking/glm-5.3"),
        (OTHER, "original-thinking/deepseek-v4-pro"),
    ]);
    let ctx = grpc_ctx(regular_routing_mode()).await;
    let seen = Seen::default();
    serve(
        &ctx,
        &seen,
        ModelCard::new("original-thinking/qwen3")
            .with_alias(FAST)
            .with_alias(OTHER),
    )
    .await;
    let router = GrpcRouter::new(&ctx, Mode::Regular).expect("regular router");
    for alias in [FAST, OTHER] {
        let chat: ChatCompletionRequest = validated(json!({"model":alias, "messages":[{"role":"user","content":"hi"}], "reasoning_effort":"minimal"})).await;
        assert_eq!(chat.reasoning_effort.as_deref(), Some("low"));
        let tenant = TenantRequestMeta::new(TenantKey::new("test-tenant"));
        let (prepared, _, profile) = router
            .chat_request_for_pipeline(&tenant, Arc::new(chat), alias)
            .expect("prepared");
        assert_eq!(profile, ProviderProfile::Generic);
        assert_eq!(prepared.reasoning_effort.as_deref(), Some("minimal"));
        assert!(prepared.chat_template_kwargs.is_none());
        assert_eq!(prepared.template_thinking_for(profile), Some(false));
    }
}

#[tokio::test]
async fn a_direct_k31_adapter_ignores_the_bases_inactive_deepseek_mapping() {
    const ADAPTER: &str = "direct-adapter/kimi-k3.1-pro:adapter";
    const BASE: &str = "direct-adapter/kimi-k3.1-pro";
    ProviderProfile::register_model_aliases([(BASE, "direct-adapter/deepseek-v4-pro")]);
    let ctx = grpc_ctx(regular_routing_mode()).await;
    let worker = BasicWorkerBuilder::new("grpc://127.0.0.1:1")
        .worker_type(WorkerType::Regular)
        .connection_mode(ConnectionMode::Grpc)
        .runtime_type(RuntimeType::Sglang)
        .model(ModelCard::new(BASE))
        .health_config(HealthCheckConfig {
            disable_health_check: true,
            ..Default::default()
        })
        .build();
    ctx.worker_registry
        .register(Arc::new(worker))
        .expect("register base");
    let router = GrpcRouter::new(&ctx, Mode::Regular).expect("regular router");
    let mut chat: ChatCompletionRequest = validated(json!({
        "model":ADAPTER, "messages":[{"role":"user","content":"hi"}],"thinking":{"effort":"medium"}
    }))
    .await;
    let base = lora::normalize_model(
        &ctx.worker_registry,
        false,
        None,
        &mut chat.model,
        &mut chat.lora_path,
    )
    .expect("normalize")
    .expect("adapter");
    assert_eq!(base, BASE);
    assert_eq!(ProviderProfile::for_model(BASE), ProviderProfile::DeepSeek);
    assert!(ctx.worker_registry.resolve_model_alias(BASE).is_none());
    let tenant = TenantRequestMeta::new(TenantKey::new("test-tenant"))
        .with_extension(lora::NormalizedChatBase);
    let (prepared, target, profile) = router
        .chat_request_for_pipeline(&tenant, Arc::new(chat), &base)
        .expect("live K3.1 base");
    assert_eq!(target, BASE);
    assert_eq!(profile, ProviderProfile::Kimi);
    assert_eq!(prepared.effective_reasoning_effort(), Some("medium"));
    assert!(prepared.chat_template_kwargs.is_none());
}

#[cfg(feature = "gateway-api")]
#[tokio::test]
async fn a_direct_k3_outside_the_grpc_pool_cannot_refuse_medium() {
    use smg_worker::inference_pool::InferencePoolKey;

    use crate::routers::inference_pool::InferencePoolScope;
    const BASE: &str = "scoped-direct/kimi-k3";
    ProviderProfile::register_model_aliases([(BASE, "scoped-direct/kimi-k3.1-pro")]);
    let ctx = grpc_ctx(regular_routing_mode()).await;
    let seen = Seen::default();
    serve(&ctx, &seen, ModelCard::new(BASE)).await;
    let router = GrpcRouter::new(&ctx, Mode::Regular).expect("regular router");
    let scope = InferencePoolScope::new(InferencePoolKey::new("ml", "empty").expect("pool"), None);
    let tenant =
        TenantRequestMeta::new(TenantKey::new("test-tenant")).with_extension(Arc::new(scope));
    let chat: ChatCompletionRequest = validated(json!({
        "model": BASE,"messages":[{"role":"user","content":"hi"}],"thinking":{"effort":"medium"}
    }))
    .await;
    let response = router.route_chat(None, &tenant, Arc::new(chat), BASE).await;
    assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(
        error::extract_error_code_from_response(&response),
        "inference_pool_unavailable"
    );
    assert!(prompt_sent(&seen).is_none());
}

#[tokio::test]
async fn explicit_lora_path_keeps_the_ingress_kimi_message_tools() {
    use crate::routers::grpc::spec::scans_for_tool_calls_for;

    const PROD: &str = "explicit-path/prod";
    ProviderProfile::register_model_aliases([(PROD, "explicit-path/kimi-k3")]);
    let ctx = grpc_ctx(regular_routing_mode()).await;
    let worker = BasicWorkerBuilder::new("grpc://127.0.0.1:1")
        .worker_type(WorkerType::Regular)
        .connection_mode(ConnectionMode::Grpc)
        .runtime_type(RuntimeType::Sglang)
        .model(ModelCard::new(PROD))
        .health_config(HealthCheckConfig {
            disable_health_check: true,
            ..Default::default()
        })
        .build();
    ctx.worker_registry
        .register(Arc::new(worker))
        .expect("register worker");
    let router = GrpcRouter::new(&ctx, Mode::Regular).expect("regular router");
    let tenant = TenantRequestMeta::new(TenantKey::new("test-tenant"));
    for choice in ["required", "auto"] {
        let mut chat: ChatCompletionRequest = validated(json!({
            "model":PROD, "lora_path":"adapter", "messages":[
                {"role":"system","content":"","tools":[tool("weather")]},
                {"role":"user","content":"hi"}
            ], "tool_choice":choice
        }))
        .await;
        assert_eq!(
            lora::normalize_model(
                &ctx.worker_registry,
                false,
                None,
                &mut chat.model,
                &mut chat.lora_path
            )
            .expect("selector"),
            None
        );
        let (prepared, target, profile) = router
            .chat_request_for_pipeline(&tenant, Arc::new(chat), PROD)
            .expect("valid Kimi tool choice");
        assert_eq!(target, PROD);
        assert_eq!(profile, ProviderProfile::Kimi);
        assert_eq!(
            prepared.callable_tools_for(profile)[0].function.name,
            "weather"
        );
        assert!(scans_for_tool_calls_for(&prepared, profile, false));
    }
}

#[cfg(feature = "gateway-api")]
#[tokio::test]
async fn valid_chat_and_responses_leave_the_empty_pool_decision_to_grand_central() {
    use smg_grand_central::document::PolicySpec;
    use smg_worker::inference_pool::InferencePoolKey;

    use crate::routers::{
        common::placement::{hold::engine_under, tests::engine_registry},
        inference_pool::InferencePoolScope,
    };

    const MODEL: &str = "scoped-decision/direct";
    const FAST: &str = "scoped-decision/fast";
    let config = grpc_config(regular_routing_mode()).build_unchecked();
    let ctx = grpc_ctx_placed_by(|_| engine_registry(), &config, mcp_orchestrator().await);
    let seen = Seen::default();
    serve(&ctx, &seen, ModelCard::new(MODEL).with_alias(FAST)).await;
    let policy = PolicySpec::preset("round_robin").expect("policy");
    let engine = engine_under(&ctx.worker_registry, &policy);
    ctx.policy_registry.set_engine(engine);
    tokio::task::yield_now().await;
    let router = GrpcRouter::new(&ctx, Mode::Regular).expect("router");
    let scope = InferencePoolScope::new(InferencePoolKey::new("ml", "empty").expect("pool"), None);
    let tenant =
        TenantRequestMeta::new(TenantKey::new("test-tenant")).with_extension(Arc::new(scope));
    let mut requests = 0;
    let mut assert_placed = |response: Response| {
        requests += 1;
        let expected = format!(" {requests}");
        assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(
            error::extract_error_code_from_response(&response),
            "inference_pool_unavailable"
        );
        assert!(prompt_sent(&seen).is_none());
        let mut page = String::new();
        engine.render_series(&mut page);
        assert!(
            page.lines()
                .any(|line| line.starts_with("smg_policy_sheds_total{")
                    && line.contains(r#"reason="no-endpoints""#)
                    && line.contains(r#"name="admits""#)
                    && line.ends_with(&expected)),
            "{page}"
        );
    };
    for model in [MODEL, FAST] {
        let chat: ChatCompletionRequest = validated(json!({
            "model":model, "messages":[{"role":"user","content":"hi"}]
        }))
        .await;
        assert_placed(
            router
                .route_chat(None, &tenant, Arc::new(chat), model)
                .await,
        );
        for stream in [false, true] {
            let body: ResponsesRequest = validated(json!({
                "model":model, "input":"hi", "stream":stream
            }))
            .await;
            assert_placed(router.route_responses(None, &tenant, body, model).await);
        }
    }
}

#[cfg(feature = "gateway-api")]
#[tokio::test]
async fn responses_refuses_an_empty_pool_before_queueing_or_connecting_to_mcp() {
    use smg_worker::inference_pool::InferencePoolKey;

    use crate::routers::inference_pool::InferencePoolScope;

    const MODEL: &str = "scoped-side-effects/direct";
    let ctx = grpc_ctx(regular_routing_mode()).await;
    let seen = Seen::default();
    serve(&ctx, &seen, ModelCard::new(MODEL)).await;
    let router = GrpcRouter::new(&ctx, Mode::Regular).expect("router");
    let scope = InferencePoolScope::new(InferencePoolKey::new("ml", "empty").expect("pool"), None);
    let tenant =
        TenantRequestMeta::new(TenantKey::new("test-tenant")).with_extension(Arc::new(scope));
    for request in [
        json!({"model":MODEL, "input":"hi", "background":true}),
        json!({"model":MODEL, "input":"hi", "tools":[{"type":"mcp", "server_label":"unconfigured"}]}),
    ] {
        let body: ResponsesRequest = validated(request).await;
        let response = router.route_responses(None, &tenant, body, MODEL).await;
        assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(
            error::extract_error_code_from_response(&response),
            "inference_pool_unavailable"
        );
        assert!(prompt_sent(&seen).is_none());
    }
}

#[cfg(feature = "gateway-api")]
#[tokio::test]
async fn a_scoped_response_checks_inline_and_replayed_tools_before_mcp_or_validation_errors() {
    use smg_data_connector::{ResponseId, StoredResponse};
    use smg_worker::inference_pool::InferencePoolKey;

    use crate::routers::inference_pool::InferencePoolScope;

    const MODEL: &str = "scoped-history/direct";
    const FAST: &str = "scoped-history/fast";
    let ctx = grpc_ctx(regular_routing_mode()).await;
    let seen = Seen::default();
    serve(&ctx, &seen, ModelCard::new(MODEL).with_alias(FAST)).await;
    let router = GrpcRouter::new(&ctx, Mode::Regular).expect("router");
    let scope = InferencePoolScope::new(InferencePoolKey::new("ml", "empty").expect("pool"), None);
    let tenant = TenantRequestMeta::new(TenantKey::new("test-tenant"));
    let scoped = tenant.clone().with_extension(Arc::new(scope));
    for (tool, status, code) in [
        (
            json!({"type":"mcp", "server_label":"unconfigured"}),
            StatusCode::FAILED_DEPENDENCY,
            "connect_mcp_server_failed",
        ),
        (
            json!({"type":"function", "name":"search", "parameters":{"type":"object"}, "allowed_callers":["programmatic"]}),
            StatusCode::BAD_REQUEST,
            "tool_not_supported",
        ),
    ] {
        let inline = json!({"type":"additional_tools", "role":"developer", "tools":[tool]});
        let message = json!({"role":"user", "content":"hi"});
        let id = format!("resp_{code}");
        let mut stored = StoredResponse::new(None);
        stored.id = ResponseId::from(id.as_str());
        stored.input = json!([inline, message]);
        stored.raw_response = json!({"id":id, "store":true, "status":"completed", "output":[]});
        ctx.response_storage
            .store_response(stored)
            .await
            .expect("store a turn");
        for mut request in [
            json!({"model":FAST, "input":"hi", "tools":[tool]}),
            json!({"model":FAST, "input":[inline, message]}),
            json!({"model":FAST, "input":[{"type":"tool_search_output", "tools":[tool]}, message]}),
            json!({"model":FAST, "input":"continue", "previous_response_id":id}),
        ] {
            for stream in [false, true] {
                request["stream"] = json!(stream);
                for (meta, expected_status, expected_code) in [
                    (&tenant, status, code),
                    (
                        &scoped,
                        StatusCode::SERVICE_UNAVAILABLE,
                        "inference_pool_unavailable",
                    ),
                ] {
                    let body: ResponsesRequest = validated(request.clone()).await;
                    let response = router.route_responses(None, meta, body, FAST).await;
                    assert_eq!(response.status(), expected_status, "{request}");
                    assert_eq!(
                        error::extract_error_code_from_response(&response),
                        expected_code,
                        "{request}"
                    );
                    assert!(prompt_sent(&seen).is_none());
                }
            }
        }
    }
}

#[cfg(feature = "gateway-api")]
#[tokio::test]
async fn unsupported_chat_and_responses_scopes_never_reserve_tenant_quota() {
    use smg_worker::{
        connection::backend_tls::BackendTlsPolicyConfig, inference_pool::InferencePoolKey,
    };

    use crate::{
        rate_limit::RateLimitManager,
        routers::inference_pool::{InferencePoolScope, PoolTlsContext},
    };

    #[derive(Default)]
    struct Exhausted(AtomicUsize);

    #[async_trait]
    impl RateLimitBackend for Exhausted {
        async fn reserve(&self, _request: ReserveRequest<'_>) -> ReserveOutcome {
            self.0.fetch_add(1, AtomicOrdering::SeqCst);
            ReserveOutcome::Denied {
                retry_after_secs: 1,
            }
        }
        async fn settle_success(&self, _id: Uuid, _usage: UsageSettlement) {}
        async fn close_reserved_only(&self, _id: Uuid) {}
        async fn abandon(&self, _id: Uuid) {}
    }

    const MODEL: &str = "scoped-quota/direct";
    let quota = Arc::new(Exhausted::default());
    let mut ctx = grpc_ctx(regular_routing_mode()).await;
    Arc::get_mut(&mut ctx)
        .expect("unique context")
        .rate_limit_manager = Some(Arc::new(RateLimitManager::new(quota.clone())));
    let seen = Seen::default();
    serve(&ctx, &seen, ModelCard::new(MODEL)).await;
    let tls = PoolTlsContext::new(BackendTlsPolicyConfig {
        ca_certificates: vec![],
        use_well_known_roots: true,
        sni_hostname: Some("backend.internal".to_owned()),
        subject_alt_names: vec![],
        client_identity: None,
    })
    .expect("tls context");
    for (mode, policy, status, code) in [
        (
            Mode::PrefillDecode,
            None,
            StatusCode::SERVICE_UNAVAILABLE,
            "inference_pool_unsupported_mode",
        ),
        (
            Mode::Regular,
            Some(Arc::new(tls)),
            StatusCode::BAD_GATEWAY,
            "backend_tls_unsupported",
        ),
    ] {
        let router = GrpcRouter::new(&ctx, mode).expect("router");
        let scope =
            InferencePoolScope::new(InferencePoolKey::new("ml", "empty").expect("pool"), policy);
        let tenant =
            TenantRequestMeta::new(TenantKey::new("test-tenant")).with_extension(Arc::new(scope));
        let chat: ChatCompletionRequest =
            validated(json!({"model":MODEL, "messages":[{"role":"user", "content":"hi"}]})).await;
        let response = router
            .route_chat(None, &tenant, Arc::new(chat), MODEL)
            .await;
        assert_eq!(response.status(), status);
        assert_eq!(error::extract_error_code_from_response(&response), code);
        for stream in [false, true] {
            let body: ResponsesRequest =
                validated(json!({"model":MODEL,"input":"hi","stream":stream})).await;
            let response = router.route_responses(None, &tenant, body, MODEL).await;
            assert_eq!(response.status(), status);
            assert_eq!(error::extract_error_code_from_response(&response), code);
        }
    }
    assert_eq!(quota.0.load(AtomicOrdering::SeqCst), 0);
    let router = GrpcRouter::new(&ctx, Mode::Regular).expect("router");
    let tenant = TenantRequestMeta::new(TenantKey::new("test-tenant"));
    let body: ResponsesRequest = validated(json!({"model":MODEL, "input":"hi"})).await;
    let response = router.route_responses(None, &tenant, body, MODEL).await;
    assert_eq!(response.status(), StatusCode::TOO_MANY_REQUESTS);
    assert_eq!(quota.0.load(AtomicOrdering::SeqCst), 1);
    assert!(prompt_sent(&seen).is_none());
}

#[tokio::test]
async fn deepseek_messages_controls_follow_resolved_profile() {
    const DS_STARTUP: &str = "served-beside-an-alias-of-deepseek";
    const DS_CARD: &str = "fast";
    const DS_LIVE: &str = "deepseek-v4-pro";
    const OPAQUE_ALIAS: &str = "deepseek-v4.1-flash";
    const OPAQUE_CKPT: &str = "card-alias/served-two";
    const GLM_SHADOW: &str = "card-alias/deepseek-v4-pro";
    const GLM_LIVE: &str = "glm-5.2";
    ProviderProfile::register_model_aliases([(DS_STARTUP, DS_LIVE)]);

    let msg_json = |model, mut extra: serde_json::Value| {
        extra["model"] = json!(model);
        extra["messages"] = json!([{"role": "user", "content": "hi"}]);
        if extra.get("max_tokens").is_none() {
            extra["max_tokens"] = json!(64);
        }
        extra
    };
    let cnt_json = |model, mut extra: serde_json::Value| {
        extra["model"] = json!(model);
        extra["messages"] = json!([{"role": "user", "content": "hi"}]);
        extra
    };

    let ctx = grpc_ctx(regular_routing_mode()).await;
    let seen = Seen::default();
    let ds_card = ModelCard::new(DS_LIVE)
        .with_alias(DS_STARTUP)
        .with_alias(DS_CARD);
    serve(&ctx, &seen, ds_card).await;
    serve(
        &ctx,
        &seen,
        ModelCard::new(OPAQUE_CKPT).with_alias(OPAQUE_ALIAS),
    )
    .await;
    serve(&ctx, &seen, ModelCard::new(GLM_LIVE).with_alias(GLM_SHADOW)).await;
    let router = GrpcRouter::new(&ctx, Mode::Regular).expect("regular router");
    let tenant = TenantRequestMeta::new(TenantKey::new("test-tenant"));

    for model in [DS_STARTUP, OPAQUE_ALIAS] {
        for (effort, expected) in [("minimal", LOW_ID), ("medium", HIGH_ID), ("ultra", MAX_ID)] {
            let body: CreateMessageRequest = validated(msg_json(
                model,
                json!({"thinking": {"type": "enabled", "budget_tokens": 0}, "top_k": 0, "output_config": {"effort": effort}}),
            )).await;
            let resp = router
                .route_messages(None, &tenant, Arc::new(body), model)
                .await;
            assert_eq!(resp.status(), StatusCode::OK, "{model} {effort}");
            let req = seen.lock().unwrap().take().expect("engine");
            assert_eq!(
                (
                    req.tokenized.unwrap().input_ids,
                    req.sampling_params.unwrap().top_k
                ),
                (vec![EFFORT_ID, expected], Some(-1))
            );
        }
        let bad: CreateMessageRequest = validated(msg_json(
            model,
            json!({"output_config": {"effort": "extreme"}}),
        ))
        .await;
        assert_refused_before_dispatch(
            router
                .route_messages(None, &tenant, Arc::new(bad), model)
                .await,
            &seen,
            "reasoning_effort_not_allowed",
        )
        .await;

        let cnt_ok: CountMessageTokensRequest = validated(cnt_json(
            model,
            json!({"thinking": {"type": "enabled"}, "output_config": {"effort": "ultra"}}),
        ))
        .await;
        assert_eq!(
            router
                .route_messages_count_tokens(None, &tenant, cnt_ok, model)
                .await
                .status(),
            StatusCode::OK
        );
        let cnt_bad: CountMessageTokensRequest = validated(cnt_json(
            model,
            json!({"output_config": {"effort": "extreme"}}),
        ))
        .await;
        assert_refused_before_dispatch(
            router
                .route_messages_count_tokens(None, &tenant, cnt_bad, model)
                .await,
            &seen,
            "reasoning_effort_not_allowed",
        )
        .await;
    }

    // Unregistered worker-card alias passes ingress-valid requests and clears top_k / maps effort.
    let card_ok: CreateMessageRequest = validated(msg_json(DS_CARD, json!({"max_tokens": 4096, "thinking": {"type": "enabled", "budget_tokens": 2048}, "top_k": 40, "output_config": {"effort": "ultra"}}))).await;
    assert_eq!(
        router
            .route_messages(None, &tenant, Arc::new(card_ok), DS_CARD)
            .await
            .status(),
        StatusCode::OK
    );
    let card_req = seen.lock().unwrap().take().expect("engine");
    assert_eq!(
        (
            card_req.tokenized.unwrap().input_ids,
            card_req.sampling_params.unwrap().top_k
        ),
        (vec![EFFORT_ID, MAX_ID], Some(-1))
    );
    let card_bad: CreateMessageRequest = validated(msg_json(
        DS_CARD,
        json!({"output_config": {"effort": "extreme"}}),
    ))
    .await;
    assert_refused_before_dispatch(
        router
            .route_messages(None, &tenant, Arc::new(card_bad), DS_CARD)
            .await,
        &seen,
        "reasoning_effort_not_allowed",
    )
    .await;

    // GLM shadowing enforces strict Anthropic budget/top_k and honors interleaved-thinking beta.
    let mut beta = HeaderMap::new();
    beta.insert(
        "anthropic-beta",
        "interleaved-thinking-2025-05-14".parse().unwrap(),
    );
    for (extra, code) in [
        (
            json!({"thinking": {"type": "enabled"}}),
            "missing_required_parameter",
        ),
        (json!({"top_k": 0}), "value_out_of_range"),
        (
            json!({"thinking": {"type": "enabled", "budget_tokens": 2048}}),
            "thinking_budget_exceeds_max_tokens",
        ),
    ] {
        let req: CreateMessageRequest = validated(msg_json(GLM_SHADOW, extra)).await;
        assert_refused_before_dispatch(
            router
                .route_messages(None, &tenant, Arc::new(req), GLM_SHADOW)
                .await,
            &seen,
            code,
        )
        .await;
    }
    let ok_glm: CreateMessageRequest = validated(msg_json(GLM_SHADOW, json!({"thinking": {"type": "enabled", "budget_tokens": 2048}, "top_k": 40, "output_config": {"effort": "minimal"}}))).await;
    assert_eq!(
        router
            .route_messages(Some(&beta), &tenant, Arc::new(ok_glm), GLM_SHADOW)
            .await
            .status(),
        StatusCode::OK
    );
    assert_eq!(
        seen.lock()
            .unwrap()
            .take()
            .unwrap()
            .sampling_params
            .unwrap()
            .top_k,
        Some(40)
    );

    // PD missing-decode 503 precedence over GLM-shadowed 400.
    let pd_ctx = grpc_ctx(pd_routing_mode()).await;
    serve_role(
        &pd_ctx,
        &Seen::default(),
        ModelCard::new(GLM_LIVE).with_alias(GLM_SHADOW),
        WorkerType::Prefill,
    )
    .await;
    let pd_router = GrpcRouter::new(&pd_ctx, Mode::PrefillDecode).expect("pd router");
    let bad_pd: CreateMessageRequest = validated(msg_json(GLM_SHADOW, json!({"top_k": 0}))).await;
    let resp = pd_router
        .route_messages(None, &tenant, Arc::new(bad_pd), GLM_SHADOW)
        .await;
    assert_eq!(resp.status(), StatusCode::SERVICE_UNAVAILABLE);
    assert!(resp.headers().contains_key(RETRY_AFTER));
}
