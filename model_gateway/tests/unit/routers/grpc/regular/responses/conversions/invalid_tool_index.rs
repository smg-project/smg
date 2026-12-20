use std::{sync::Arc, time::Duration};

use axum::http::StatusCode;
use llm_tokenizer::TokenizerRegistry;
use openai_protocol::{
    chat::ChatCompletionRequest, model_card::ModelCard, responses::ResponsesRequest,
    worker::HealthCheckConfig,
};
use serde_json::{json, Value};
use smg_data_connector::{
    MemoryConversationItemStorage, MemoryConversationStorage, MemoryResponseStorage,
};
use smg_mcp::{McpConfig, McpOrchestrator};
use smg_worker::identity::basic::{ConnectionMode, RuntimeType, Worker, WorkerType};

use crate::{
    config::types::PolicyConfig,
    middleware::TenantRequestMeta,
    policies::PolicyRegistry,
    routers::{
        common::{openai_bridge::FormatRegistry, snapshot::WorkerRegistry},
        grpc::{
            backend_client::BasicWorkerBuilder,
            common::responses::{BackgroundResponses, ResponsesContext},
            context::SharedComponents,
            mode::Mode,
            pipeline::{Endpoint, PipelineDeps, RequestPipeline},
            regular::{responses::route_responses, symphony::template::Templates},
            utils,
        },
    },
    tenant::TenantKey,
};

fn deepseek_v32_dir() -> tempfile::TempDir {
    let dir = tempfile::tempdir().expect("tempdir");
    std::fs::write(
        dir.path().join("tokenizer.json"),
        r#"{"version": "1.0", "truncation": null, "padding": null, "added_tokens": [],
            "normalizer": null, "pre_tokenizer": {"type": "Whitespace"},
            "post_processor": null, "decoder": null,
            "model": {"type": "BPE", "vocab": {"hello": 0}, "merges": []}}"#,
    )
    .expect("tokenizer.json");
    std::fs::write(
        dir.path().join("config.json"),
        r#"{"architectures": ["DeepseekV32ForCausalLM"]}"#,
    )
    .expect("config.json");
    dir
}

async fn deepseek_v32_responses_context(model: &str) -> (tempfile::TempDir, ResponsesContext) {
    let dir = deepseek_v32_dir();
    let tokenizer = llm_tokenizer::create_tokenizer(dir.path().to_str().expect("utf-8 path"))
        .expect("v32 tokenizer");
    let worker_registry = Arc::new(WorkerRegistry::new());
    let worker: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("grpc://127.0.0.1:1")
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Grpc)
            .runtime_type(RuntimeType::TokenSpeed)
            .model(ModelCard::new(model))
            .health_config(HealthCheckConfig {
                disable_health_check: true,
                ..Default::default()
            })
            .build(),
    );
    worker_registry
        .register(worker)
        .expect("register test worker");
    let tokenizer_registry = Arc::new(TokenizerRegistry::new());
    tokenizer_registry
        .load("tok-v32", model, "test", || async move { Ok(tokenizer) })
        .await
        .expect("load tokenizer");
    let components = Arc::new(SharedComponents {
        templates: Arc::new(Templates::new(Arc::clone(&tokenizer_registry))),
        tokenizer_registry,
        worker_registry: Arc::clone(&worker_registry),
        parser_resolver: utils::ParserResolver::disabled(),
        multimodal: None,
        tokenizer_autoload: false,
        tokenizer_load_failures: Arc::default(),
    });
    let deps = PipelineDeps::new(
        worker_registry,
        Arc::new(PolicyRegistry::new(PolicyConfig::Random)),
        None,
        None,
        Duration::from_secs(60),
    );
    let pipeline = RequestPipeline::build(Endpoint::Chat, Mode::Regular, &deps).expect("pipeline");
    let ctx = ResponsesContext::new(
        Arc::new(pipeline),
        components,
        Arc::new(MemoryResponseStorage::new()),
        Arc::new(MemoryConversationStorage::new()),
        Arc::new(MemoryConversationItemStorage::new()),
        Arc::new(
            McpOrchestrator::new(McpConfig::default())
                .await
                .expect("mcp orchestrator"),
        ),
        FormatRegistry::new(),
        None,
        Arc::new(BackgroundResponses::new(0)),
    );
    (dir, ctx)
}

async fn responses_error_message(ctx: &ResponsesContext, model: &str, body: Value) -> String {
    let request: Arc<ResponsesRequest> =
        Arc::new(serde_json::from_value(body).expect("responses request"));
    let response = route_responses(
        ctx,
        request,
        None,
        TenantRequestMeta::new(TenantKey::new("anonymous")),
        model.to_string(),
    )
    .await;
    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
        .await
        .expect("error body");
    let payload: Value = serde_json::from_slice(&bytes).expect("json error");
    payload["error"]["message"]
        .as_str()
        .expect("error message")
        .to_string()
}

fn fn_call(call_id: &str) -> Value {
    json!({
        "type": "function_call",
        "call_id": call_id,
        "name": "lookup",
        "arguments": "{}"
    })
}

fn fn_output(call_id: &str) -> Value {
    json!({
        "type": "function_call_output",
        "call_id": call_id,
        "output": "ok"
    })
}

fn lookup_tool() -> Value {
    json!({
        "type": "function",
        "name": "lookup",
        "parameters": {"type": "object", "properties": {}}
    })
}

#[tokio::test]
async fn responses_invalid_tool_message_reports_input_index_after_merged_assistant_turn() {
    let model = "deepseek-v3.2";
    let (_dir, ctx) = deepseek_v32_responses_context(model).await;
    let input = json!([
        {"type": "message", "role": "user", "content": "hi"},
        {"type": "reasoning", "id": "rs_1", "summary": [], "content": [
            {"type": "reasoning_text", "text": "thinking"}
        ]},
        {"type": "message", "role": "assistant", "content": [
            {"type": "output_text", "text": "calling tools"}
        ]},
        fn_call("call_a"),
        fn_call("call_b"),
        fn_output("call_b"),
    ]);

    let cases = [
        (
            "non-streaming without instructions",
            json!({"model": model, "input": input}),
        ),
        (
            "non-streaming with instructions",
            json!({"model": model, "instructions": "Be helpful", "input": input}),
        ),
        (
            "streaming without instructions",
            json!({"model": model, "stream": true, "input": input}),
        ),
        (
            "non-streaming with tools prepending system message",
            json!({"model": model, "tools": [lookup_tool()], "input": input}),
        ),
    ];

    for (label, body) in cases {
        let message = responses_error_message(&ctx, model, body).await;
        assert!(
            message.contains("Invalid messages at 5:"),
            "{label}: expected input index 5, got: {message}"
        );
    }
}

#[tokio::test]
async fn responses_orphan_tool_output_after_merged_calls_reports_input_index() {
    let model = "custom-v32";
    let (_dir, ctx) = deepseek_v32_responses_context(model).await;
    let input = json!([
        {"type": "message", "role": "user", "content": "hi"},
        fn_call("call_a"),
        fn_call("call_b"),
        fn_call("call_c"),
        {"type": "message", "role": "user", "content": "follow up"},
        fn_output("call_a"),
    ]);

    for (label, body) in [
        (
            "without instructions",
            json!({"model": model, "input": input}),
        ),
        (
            "with instructions",
            json!({"model": model, "instructions": "Be concise", "input": input}),
        ),
    ] {
        let message = responses_error_message(&ctx, model, body).await;
        assert!(
            message.contains("Invalid messages at 5:"),
            "{label}: expected input index 5, got: {message}"
        );
    }
}

#[tokio::test]
async fn responses_invalid_tool_message_without_merging_handles_instructions_offset() {
    let model = "custom-v32";
    let (_dir, ctx) = deepseek_v32_responses_context(model).await;
    let input = json!([
        {"type": "message", "role": "user", "content": "hi"},
        fn_call("call_a"),
        {"type": "message", "role": "user", "content": "interrupt"},
        fn_output("call_a"),
    ]);

    let without_instructions =
        responses_error_message(&ctx, model, json!({"model": model, "input": input})).await;
    assert!(
        without_instructions.contains("Invalid messages at 3:"),
        "without instructions: expected input index 3, got: {without_instructions}"
    );

    let with_instructions = responses_error_message(
        &ctx,
        model,
        json!({"model": model, "instructions": "Be concise", "input": input}),
    )
    .await;
    assert!(
        with_instructions.contains("Invalid messages at 3:"),
        "with instructions: expected input index 3, got: {with_instructions}"
    );
}

#[tokio::test]
async fn responses_invalid_tool_message_handles_developer_prepend_and_lowered_items() {
    let model = "deepseek-v3.2";
    let (_dir, ctx) = deepseek_v32_responses_context(model).await;

    let with_developer = responses_error_message(
        &ctx,
        model,
        json!({
            "model": model,
            "input": [
                {"type": "message", "role": "user", "content": "hi"},
                {"type": "message", "role": "developer", "content": "stay brief"},
                fn_call("call_a"),
                fn_call("call_b"),
                fn_output("call_b"),
            ]
        }),
    )
    .await;
    assert!(
        with_developer.contains("Invalid messages at 4:"),
        "developer prepend: expected input index 4, got: {with_developer}"
    );

    let with_additional_tools = responses_error_message(
        &ctx,
        model,
        json!({
            "model": model,
            "input": [
                {"type": "additional_tools", "tools": [lookup_tool()]},
                {"type": "message", "role": "user", "content": "hi"},
                fn_call("call_a"),
                fn_call("call_b"),
                fn_output("call_b"),
            ]
        }),
    )
    .await;
    assert!(
        with_additional_tools.contains("Invalid messages at 4:"),
        "lowered additional_tools: expected input index 4, got: {with_additional_tools}"
    );
}

#[tokio::test]
async fn responses_invalid_tool_message_offloaded_to_blocking_pool_reports_input_index() {
    let model = "deepseek-v3.2";
    let (_dir, ctx) = deepseek_v32_responses_context(model).await;
    let large_prompt = "a".repeat(16 * 1024 * 1024 + 64);
    let message = responses_error_message(
        &ctx,
        model,
        json!({
            "model": model,
            "input": [
                {"type": "message", "role": "user", "content": large_prompt},
                {"type": "reasoning", "id": "rs_1", "summary": [], "content": [
                    {"type": "reasoning_text", "text": "thinking"}
                ]},
                {"type": "message", "role": "assistant", "content": [
                    {"type": "output_text", "text": "calling tools"}
                ]},
                fn_call("call_a"),
                fn_call("call_b"),
                fn_output("call_b"),
            ]
        }),
    )
    .await;
    assert!(
        message.contains("Invalid messages at 5:"),
        "blocking pool offload: expected input index 5, got: {message}"
    );
}

#[tokio::test]
async fn chat_completions_invalid_tool_message_keeps_chat_index() {
    let model = "deepseek-v3.2";
    let (_dir, ctx) = deepseek_v32_responses_context(model).await;
    let request: Arc<ChatCompletionRequest> = Arc::new(
        serde_json::from_value(json!({
            "model": model,
            "messages": [
                {"role": "system", "content": "Be helpful"},
                {"role": "user", "content": "hi"},
                {
                    "role": "assistant",
                    "content": null,
                    "tool_calls": [
                        {"id": "call_a", "type": "function", "function": {"name": "lookup", "arguments": "{}"}},
                        {"id": "call_b", "type": "function", "function": {"name": "lookup", "arguments": "{}"}}
                    ]
                },
                {"role": "tool", "tool_call_id": "call_b", "content": "ok"}
            ]
        }))
        .expect("chat request"),
    );

    let response = ctx
        .pipeline
        .execute_chat(
            request,
            None,
            None,
            model.to_string(),
            Arc::clone(&ctx.components),
            None,
            None,
            None,
            None,
        )
        .await;
    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
        .await
        .expect("error body");
    let payload: Value = serde_json::from_slice(&bytes).expect("json error");
    let message = payload["error"]["message"].as_str().expect("error message");
    assert!(
        message.contains("Invalid messages at 3:"),
        "chat completions: expected chat index 3, got: {message}"
    );
}

#[test]
fn responses_to_chat_mapped_tracks_deferred_mcp_results_and_folded_turns() {
    use super::super::{
        responses_to_chat_in_tool_loop_mapped, responses_to_chat_mapped, FoldedInput,
    };

    let deferred: ResponsesRequest = serde_json::from_value(json!({
        "model": "custom-v32",
        "instructions": "sys",
        "input": [
            {"type": "message", "role": "user", "content": "hi"},
            fn_call("client_1"),
            {
                "type": "mcp_call",
                "id": "mcp_1",
                "server_label": "srv",
                "name": "search",
                "arguments": "{}",
                "output": "found"
            },
            fn_output("client_1"),
        ]
    }))
    .expect("deferred request");
    let (chat, indices) = responses_to_chat_mapped(&deferred, None).expect("converts");
    assert_eq!(chat.messages.len(), indices.len());
    assert_eq!(indices, vec![None, Some(0), Some(1), Some(2), Some(3)]);

    let turn_0: ResponsesRequest = serde_json::from_value(json!({
        "model": "custom-v32",
        "input": [
            {"type": "message", "role": "user", "content": "hi"},
            fn_call("a"),
            fn_call("b"),
            fn_output("a"),
            fn_output("b"),
        ]
    }))
    .expect("turn 0");
    let turn_1: ResponsesRequest = serde_json::from_value(json!({
        "model": "custom-v32",
        "input": [
            {"type": "message", "role": "user", "content": "hi"},
            fn_call("a"),
            fn_call("b"),
            fn_output("a"),
            fn_output("b"),
            {"type": "message", "role": "developer", "content": "rule"},
            fn_call("c"),
            fn_call("d"),
            fn_output("d"),
        ]
    }))
    .expect("turn 1");

    let mut folded = FoldedInput::default();
    let (req_0, idx_0) =
        responses_to_chat_in_tool_loop_mapped(&turn_0, &[], &mut folded, None).expect("turn 0");
    assert_eq!(idx_0, vec![Some(0), Some(1), Some(3), Some(4)]);
    folded.take_back(Arc::new(req_0), Arc::new(idx_0));

    let (req_1, idx_1) =
        responses_to_chat_in_tool_loop_mapped(&turn_1, &[], &mut folded, None).expect("turn 1");
    let (whole_1, whole_idx_1) = responses_to_chat_mapped(&turn_1, None).expect("whole turn 1");
    assert_eq!(req_1.messages.len(), whole_1.messages.len());
    assert_eq!(idx_1, whole_idx_1);
    assert_eq!(
        idx_1,
        vec![
            Some(5),
            Some(0),
            Some(1),
            Some(3),
            Some(4),
            Some(6),
            Some(8)
        ]
    );
}
