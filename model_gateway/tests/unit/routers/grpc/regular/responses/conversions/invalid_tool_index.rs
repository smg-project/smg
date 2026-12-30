use std::{sync::Arc, time::Duration};

use axum::http::StatusCode;
use llm_tokenizer::TokenizerRegistry;
use openai_protocol::{
    chat::ChatCompletionRequest, model_card::ModelCard, profile::ProviderProfile,
    responses::ResponsesRequest, worker::HealthCheckConfig,
};
use serde_json::{json, Value};
use smg_data_connector::{
    MemoryConversationItemStorage, MemoryConversationStorage, MemoryResponseStorage,
};
use smg_mcp::{McpConfig, McpOrchestrator};
use smg_worker::identity::basic::{ConnectionMode, RuntimeType, Worker, WorkerType};

use crate::{
    middleware::TenantRequestMeta,
    routers::{
        common::{
            openai_bridge::FormatRegistry, placement::tests::placing, snapshot::WorkerRegistry,
        },
        grpc::{
            backend_client::BasicWorkerBuilder,
            common::responses::{BackgroundResponses, ResponsesContext},
            context::SharedComponents,
            mode::Mode,
            pipeline::{Endpoint, PipelineDeps, RequestPipeline},
            regular::{
                responses::{route_responses, ResponsesProfile},
                symphony::template::Templates,
            },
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
    deepseek_v32_responses_context_with_parser(model, None).await
}

async fn deepseek_v32_responses_context_with_parser(
    model: &str,
    tool_parser: Option<&str>,
) -> (tempfile::TempDir, ResponsesContext) {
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
    let parser_resolver = match tool_parser {
        Some(tool) => {
            utils::ParserResolver::with_flags(Arc::clone(&worker_registry), Some(tool.into()), None)
        }
        None => utils::ParserResolver::disabled(),
    };
    let components = Arc::new(SharedComponents {
        templates: Arc::new(Templates::new(Arc::clone(&tokenizer_registry))),
        tokenizer_registry,
        worker_registry: Arc::clone(&worker_registry),
        parser_resolver,
        multimodal: None,
        tokenizer_autoload: false,
        tokenizer_load_failures: Arc::default(),
    });
    let deps = PipelineDeps::new(
        worker_registry,
        Arc::new(placing("random")),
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
        ResponsesProfile {
            provider: ProviderProfile::for_model(model),
            prompt_effort: None,
        },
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

#[test]
fn responses_invalid_tool_message_offloaded_to_blocking_pool_reports_input_index() {
    let _alone = utils::PERMIT_CASES.lock();
    tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("runtime")
        .block_on(async {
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
        });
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
            ProviderProfile::for_model(model),
            Arc::clone(&ctx.components),
            None,
            None,
            None,
        )
        .await;
    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    assert!(
        response
            .extensions()
            .get::<crate::middleware::ReportedRefusal>()
            .is_some(),
        "chat completions V3.2 InvalidToolMessages must be marked as a client refusal"
    );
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
    let def_items = [Some(0), Some(1), Some(2), Some(3)];
    let (chat, indices) =
        responses_to_chat_mapped(&deferred, &def_items, super::profile_of(&deferred))
            .expect("converts");
    assert_eq!(chat.messages.len(), indices.len());
    assert_eq!(indices, vec![None, Some(0), Some(1), Some(3), Some(2)]);

    let interleaved: ResponsesRequest = serde_json::from_value(json!({
        "model": "custom-v32",
        "input": [
            {"type": "message", "role": "user", "content": "hi"},
            fn_call("a"),
            {
                "type": "mcp_call",
                "id": "mcp_1",
                "server_label": "srv",
                "name": "search",
                "arguments": "{}",
                "output": "found"
            },
            fn_call("b"),
            fn_output("a"),
            fn_output("b"),
        ]
    }))
    .expect("interleaved request");
    let interleaved_items: Vec<_> = (0..6).map(Some).collect();
    let (chat_mid, idx_mid) = responses_to_chat_mapped(
        &interleaved,
        &interleaved_items,
        super::profile_of(&interleaved),
    )
    .expect("interleaved converts");
    assert_eq!(chat_mid.messages.len(), idx_mid.len());
    assert_eq!(idx_mid, vec![Some(0), Some(1), Some(2), Some(4), Some(5)]);

    let trailing_deferred: ResponsesRequest = serde_json::from_value(json!({
        "model": "custom-v32",
        "input": [
            {"type": "message", "role": "user", "content": "hi"},
            fn_call("client_1"),
            fn_call("client_2"),
            {
                "type": "mcp_call",
                "id": "mcp_1",
                "server_label": "s",
                "name": "t",
                "arguments": "{}",
                "output": "ok"
            },
        ]
    }))
    .expect("trailing deferred");
    let (chat_tail, idx_tail) = responses_to_chat_mapped(
        &trailing_deferred,
        &def_items,
        super::profile_of(&trailing_deferred),
    )
    .expect("converts");
    assert_eq!(chat_tail.messages.len(), idx_tail.len());
    assert_eq!(idx_tail, vec![Some(0), Some(1), Some(3)]);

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

    let t0_items: Vec<_> = (0..5).map(Some).collect();
    let t1_items: Vec<_> = (0..9).map(Some).collect();
    let mut folded = FoldedInput::default();
    let (req_0, idx_0) = responses_to_chat_in_tool_loop_mapped(
        &turn_0,
        &[],
        &mut folded,
        &t0_items,
        super::profile_of(&turn_0),
    )
    .expect("turn 0");
    assert_eq!(idx_0, vec![Some(0), Some(1), Some(3), Some(4)]);
    folded.take_back(Arc::new(req_0), Arc::new(idx_0));

    let (req_1, idx_1) = responses_to_chat_in_tool_loop_mapped(
        &turn_1,
        &[],
        &mut folded,
        &t1_items,
        super::profile_of(&turn_1),
    )
    .expect("turn 1");
    let (whole_1, whole_idx_1) =
        responses_to_chat_mapped(&turn_1, &t1_items, super::profile_of(&turn_1))
            .expect("whole turn 1");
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

    let mut bounded = FoldedInput::default();
    let (req_b, idx_b) = responses_to_chat_in_tool_loop_mapped(
        &turn_1,
        &[],
        &mut bounded,
        &t0_items,
        super::profile_of(&turn_1),
    )
    .expect("bounded past-the-end");
    assert_eq!(req_b.messages.len(), idx_b.len());
    assert_eq!(
        idx_b,
        vec![None, Some(0), Some(1), Some(3), Some(4), None, None]
    );
}

async fn store_turn(
    ctx: &ResponsesContext,
    response_id: &str,
    request: &ResponsesRequest,
    output: Value,
) {
    use crate::routers::common::persistence_utils::persist_conversation_items;

    let response = json!({
        "id": response_id,
        "object": "response",
        "model": request.model,
        "status": "completed",
        "output": output,
    });
    persist_conversation_items(
        Arc::clone(&ctx.conversation_storage),
        Arc::clone(&ctx.conversation_item_storage),
        Arc::clone(&ctx.response_storage),
        &response,
        request,
        None,
        None,
    )
    .await
    .expect("store turn");
}

async fn response_error_message(response: axum::response::Response) -> String {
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

#[tokio::test]
async fn responses_continuation_previous_response_id_and_conversation_report_caller_input_index() {
    use smg_data_connector::{ConversationId, NewConversation};

    let model = "deepseek-v3.2";
    let (_dir, ctx) = deepseek_v32_responses_context(model).await;
    let turn_1_output = json!([
        {"type": "function_call", "id": "fc_a", "call_id": "call_a", "name": "lookup", "arguments": "{}", "status": "completed"},
        {"type": "function_call", "id": "fc_b", "call_id": "call_b", "name": "lookup", "arguments": "{}", "status": "completed"},
    ]);

    let turn_1_prev: ResponsesRequest = serde_json::from_value(json!({
        "model": model,
        "input": [{"type": "message", "role": "user", "content": "hi"}],
    }))
    .expect("turn 1");
    store_turn(&ctx, "resp_turn_1", &turn_1_prev, turn_1_output.clone()).await;

    let msg_prev = responses_error_message(
        &ctx,
        model,
        json!({
            "model": model,
            "previous_response_id": "resp_turn_1",
            "input": [fn_output("call_b")],
        }),
    )
    .await;
    assert!(
        msg_prev.contains("Invalid messages at 0:"),
        "previous_response_id: expected input index 0, got: {msg_prev}"
    );

    let msg_prev_lowered = responses_error_message(
        &ctx,
        model,
        json!({
            "model": model,
            "previous_response_id": "resp_turn_1",
            "input": [
                {"type": "additional_tools", "tools": [lookup_tool()]},
                fn_output("call_b"),
            ],
        }),
    )
    .await;
    assert!(
        msg_prev_lowered.contains("Invalid messages at 1:"),
        "previous_response_id + additional_tools: expected input index 1, got: {msg_prev_lowered}"
    );

    ctx.conversation_storage
        .create_conversation(NewConversation {
            id: Some(ConversationId::from("conv_idx")),
            metadata: None,
            tenant: None,
        })
        .await
        .expect("create conversation");
    let turn_1_conv: ResponsesRequest = serde_json::from_value(json!({
        "model": model,
        "conversation": "conv_idx",
        "input": [{"type": "message", "role": "user", "content": "hi"}],
    }))
    .expect("turn 1 conv");
    store_turn(&ctx, "resp_conv_1", &turn_1_conv, turn_1_output).await;

    let msg_conv = responses_error_message(
        &ctx,
        model,
        json!({
            "model": model,
            "conversation": "conv_idx",
            "input": [fn_output("call_b")],
        }),
    )
    .await;
    assert!(
        msg_conv.contains("Invalid messages at 0:"),
        "conversation: expected input index 0, got: {msg_conv}"
    );

    let pruned_child: ResponsesRequest = serde_json::from_value(json!({
        "model": model,
        "previous_response_id": "resp_missing",
        "input": [fn_output("ghost")],
    }))
    .expect("pruned child");
    store_turn(&ctx, "resp_pruned_child", &pruned_child, json!([])).await;
    let msg_pruned = responses_error_message(
        &ctx,
        model,
        json!({
            "model": model,
            "previous_response_id": "resp_pruned_child",
            "input": [
                {"type": "message", "role": "user", "content": "hi"},
                fn_call("call_a"),
                fn_call("call_b"),
                fn_output("call_b"),
            ],
        }),
    )
    .await;
    assert!(
        msg_pruned.contains("Invalid messages at 3:"),
        "pruned chain continuation: expected input index 3, got: {msg_pruned}"
    );
}

#[tokio::test]
async fn responses_unmapped_history_and_mcp_generated_items_omit_bogus_index() {
    use openai_protocol::responses::ResponseOutputItem;

    use super::super::super::{
        common::{build_next_request, ResponsesCallContext, ToolLoopState},
        non_streaming::execute_tool_loop,
    };
    use crate::routers::grpc::common::responses::load_history_mapped;

    let model = "custom-v32";
    let (_dir, ctx) = deepseek_v32_responses_context(model).await;

    let bad_turn_1: ResponsesRequest = serde_json::from_value(json!({
        "model": model,
        "input": [
            {"type": "message", "role": "user", "content": "hi"},
            fn_call("call_a"),
            fn_call("call_b"),
            fn_output("call_b"),
        ],
    }))
    .expect("bad turn 1");
    store_turn(&ctx, "resp_bad_hist", &bad_turn_1, json!([])).await;

    let hist_err = responses_error_message(
        &ctx,
        model,
        json!({
            "model": model,
            "previous_response_id": "resp_bad_hist",
            "input": [{"type": "message", "role": "user", "content": "next"}],
        }),
    )
    .await;
    assert!(
        hist_err.contains("DeepSeek V3.2 encode failed: Invalid messages: ")
            && !hist_err.contains("Invalid messages at "),
        "stored history error must omit caller input index, got: {hist_err}"
    );

    let orig_req: ResponsesRequest = serde_json::from_value(json!({
        "model": model,
        "input": [
            {"type": "message", "role": "user", "content": "hi"},
            {"type": "reasoning", "id": "rs_1", "summary": [], "content": [
                {"type": "reasoning_text", "text": "thinking"}
            ]},
            fn_call("call_a"),
        ],
    }))
    .expect("mcp loop orig");
    let mut loaded = load_history_mapped(ctx.history_stores(), &orig_req, None)
        .await
        .expect("load");
    let mut state = ToolLoopState::default();
    state.record_call(
        loaded.request.tools.as_deref(),
        "call_b".to_string(),
        "lookup".to_string(),
        "{}".to_string(),
        "ok".to_string(),
        ResponseOutputItem::new_function_tool_call(
            "fc_b".to_string(),
            "call_b".to_string(),
            "lookup".to_string(),
            "{}".to_string(),
            None,
            "completed".to_string(),
        ),
    );
    loaded.request = build_next_request(&mut state, loaded.request);
    let params = ResponsesCallContext {
        headers: None,
        model_id: model.to_string(),
        profile: ResponsesProfile {
            provider: ProviderProfile::for_model(model),
            prompt_effort: None,
        },
        response_id: Some("resp_mcp_gen".to_string()),
        tenant_request_meta: TenantRequestMeta::new(TenantKey::new("anonymous")),
    };
    use tracing::Level;

    use crate::{
        middleware::ReportedRefusal,
        observability::logging::test_support::{test_subscriber, LinesAtWarnOrAbove},
    };

    let lines = LinesAtWarnOrAbove::default();
    let _subscriber = test_subscriber(lines.clone());
    let err_resp = execute_tool_loop(&ctx, loaded, &orig_req, &params, Vec::new())
        .await
        .err()
        .expect("must reject mcp-generated call_b out of order behind call_a");
    assert!(
        err_resp.extensions().get::<ReportedRefusal>().is_none(),
        "unmapped gateway-generated MCP error must stay unmarked Failed"
    );
    assert_eq!(
        lines.lines(),
        [(Level::ERROR, "Failed to process chat messages".to_string())]
    );
    let mcp_err = response_error_message(err_resp).await;
    assert!(
        mcp_err.contains("DeepSeek V3.2 encode failed: Invalid messages: ")
            && !mcp_err.contains("Invalid messages at "),
        "mcp-generated tool result must omit bogus input index, got: {mcp_err}"
    );
}

#[tokio::test]
async fn responses_duplicate_hosted_output_blames_the_clients_output_index() {
    let model = "deepseek-v3.2";
    let (_dir, ctx) = deepseek_v32_responses_context(model).await;
    let mcp = json!({
        "type": "mcp_call",
        "id": "mcp_m",
        "server_label": "srv",
        "name": "search",
        "arguments": "{}",
        "output": "found",
        "status": "completed"
    });

    // Direct request: duplicate output for completed MCP call blames caller input index 3.
    let direct_err = responses_error_message(
        &ctx,
        model,
        json!({
            "model": model,
            "input": [
                {"type": "message", "role": "user", "content": "hi"},
                fn_call("call_c"),
                mcp,
                fn_output("mcp_m"),
            ],
        }),
    )
    .await;
    assert!(
        direct_err.contains("Invalid messages at 3:"),
        "direct duplicate mcp output must blame input 3, got: {direct_err}"
    );

    // Stored history: MCP call from previous_response_id still blames incoming output index 0.
    let turn_1: ResponsesRequest = serde_json::from_value(json!({
        "model": model,
        "input": [{"type": "message", "role": "user", "content": "hi"}],
    }))
    .expect("turn 1");
    store_turn(
        &ctx,
        "resp_mcp_dup",
        &turn_1,
        json!([
            {"type": "function_call", "id": "fc_c", "call_id": "call_c", "name": "lookup",
             "arguments": "{}", "status": "completed"},
            mcp,
        ]),
    )
    .await;
    let stored_err = responses_error_message(
        &ctx,
        model,
        json!({
            "model": model,
            "previous_response_id": "resp_mcp_dup",
            "input": [fn_output("mcp_m")],
        }),
    )
    .await;
    assert!(
        stored_err.contains("Invalid messages at 0:"),
        "stored mcp_call duplicate must blame incoming index 0, got: {stored_err}"
    );

    // Duplicate hosted output arriving after a valid client output still blames input 5.
    let after_valid_err = responses_error_message(
        &ctx,
        model,
        json!({
            "model": model,
            "input": [
                {"type": "message", "role": "user", "content": "hi"},
                fn_call("call_a"),
                fn_call("call_b"),
                mcp,
                fn_output("call_a"),
                fn_output("mcp_m"),
            ],
        }),
    )
    .await;
    assert!(
        after_valid_err.contains("Invalid messages at 5:"),
        "duplicate mcp output after valid client output must blame input 5, got: {after_valid_err}"
    );

    // Duplicate client output ahead of deferred MCP result blames input 5.
    let dup_client_err = responses_error_message(
        &ctx,
        model,
        json!({
            "model": model,
            "input": [
                {"type": "message", "role": "user", "content": "hi"},
                fn_call("call_a"),
                fn_call("call_b"),
                mcp,
                fn_output("call_a"),
                fn_output("call_a"),
            ],
        }),
    )
    .await;
    assert!(
        dup_client_err.contains("Invalid messages at 5:"),
        "duplicate client output must blame input 5, got: {dup_client_err}"
    );

    // Stored partial continuation: duplicate client output ahead of an unrelated stored MCP call
    // blames the caller's duplicate at input 1 rather than the stored MCP call.
    store_turn(
        &ctx,
        "resp_mcp_partial_dup",
        &turn_1,
        json!([
            {"type": "function_call", "id": "fc_a", "call_id": "call_a", "name": "lookup",
             "arguments": "{}", "status": "completed"},
            {"type": "function_call", "id": "fc_b", "call_id": "call_b", "name": "lookup",
             "arguments": "{}", "status": "completed"},
            {"type": "function_call", "id": "fc_c", "call_id": "call_c", "name": "lookup",
             "arguments": "{}", "status": "completed"},
            mcp,
        ]),
    )
    .await;
    let partial_dup_err = responses_error_message(
        &ctx,
        model,
        json!({
            "model": model,
            "previous_response_id": "resp_mcp_partial_dup",
            "input": [fn_output("call_a"), fn_output("call_a")],
        }),
    )
    .await;
    assert!(
        partial_dup_err.contains("Invalid messages at 1:"),
        "stored partial duplicate must blame input 1, got: {partial_dup_err}"
    );
}

#[tokio::test]
async fn responses_invalid_tool_message_classified_as_refusal() {
    use tracing::Level;

    use crate::{
        middleware::ReportedRefusal,
        observability::logging::test_support::{test_subscriber, LinesAtWarnOrAbove},
        routers::error,
    };

    let model = "deepseek-v3.2";
    let (_dir, ctx) = deepseek_v32_responses_context(model).await;
    let request: Arc<ResponsesRequest> = Arc::new(
        serde_json::from_value(json!({
            "model": model,
            "input": [
                {"type": "message", "role": "user", "content": "hi"},
                fn_call("call_a"),
                fn_call("call_b"),
                fn_output("call_b"),
            ],
        }))
        .expect("request"),
    );
    let lines = LinesAtWarnOrAbove::default();
    let _subscriber = test_subscriber(lines.clone());
    let response = route_responses(
        &ctx,
        request,
        None,
        TenantRequestMeta::new(TenantKey::new("anonymous")),
        model.to_string(),
        ResponsesProfile {
            provider: ProviderProfile::for_model(model),
            prompt_effort: None,
        },
    )
    .await;
    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    assert_eq!(
        error::extract_error_code_from_response(&response),
        "process_messages_failed"
    );
    assert!(
        response.extensions().get::<ReportedRefusal>().is_some(),
        "V3.2 InvalidToolMessages must be marked as a client refusal"
    );
    assert_eq!(
        lines.lines(),
        [(Level::WARN, "Failed to process chat messages".to_string())]
    );
}

#[tokio::test]
async fn responses_invalid_tool_message_with_gpt_oss_parser_split_reports_input_index() {
    use crate::routers::grpc::regular::stages::reading;

    let model = "custom-v32";
    let (_dir, ctx) = deepseek_v32_responses_context_with_parser(model, Some("gpt_oss")).await;
    assert!(
        reading::call_turns(&ctx.components, model, model).one_call_a_message,
        "the gpt_oss parser must select a table that splits multi-call turns"
    );

    let expanded = responses_error_message(
        &ctx,
        model,
        json!({
            "model": model,
            "input": [
                {"type": "message", "role": "user", "content": "hi"},
                fn_call("call_a"),
                fn_call("call_b"),
                {"type": "message", "role": "user", "content": "interrupt"},
                fn_output("call_a"),
            ],
        }),
    )
    .await;
    assert!(
        expanded.contains("Invalid messages at 4:"),
        "gpt_oss split: expected input index 4, got: {expanded}"
    );

    let reordered = responses_error_message(
        &ctx,
        model,
        json!({
            "model": model,
            "input": [
                {"type": "message", "role": "user", "content": "hi"},
                fn_call("call_a"),
                fn_call("call_b"),
                fn_output("call_b"),
                fn_output("call_a"),
                {"type": "message", "role": "user", "content": "follow up"},
                fn_output("call_x"),
            ],
        }),
    )
    .await;
    assert!(
        reordered.contains("Invalid messages at 6:"),
        "gpt_oss split + reorder: expected input index 6, got: {reordered}"
    );

    let shifted = responses_error_message(
        &ctx,
        model,
        json!({
            "model": model,
            "instructions": "Be concise",
            "input": [
                {"type": "message", "role": "user", "content": "hi"},
                fn_call("call_a"),
                fn_call("call_b"),
                fn_output("call_b"),
                {"type": "message", "role": "user", "content": "follow up"},
                fn_output("call_x"),
            ],
        }),
    )
    .await;
    assert!(
        shifted.contains("Invalid messages at 5:"),
        "gpt_oss split + instructions: expected input index 5, got: {shifted}"
    );
}

#[tokio::test]
async fn responses_end_of_input_deferred_mcp_flush_and_mcp_loops_translate_indices() {
    use super::super::super::{
        common::ResponsesCallContext, non_streaming::execute_tool_loop,
        streaming::execute_tool_loop_streaming,
    };
    use crate::routers::grpc::common::responses::load_history_mapped;

    let model = "deepseek-v3.2";
    let (_dir, ctx) = deepseek_v32_responses_context(model).await;

    let trailing_deferred_err = responses_error_message(
        &ctx,
        model,
        json!({
            "model": model,
            "input": [
                {"type": "message", "role": "user", "content": "hi"},
                fn_call("client_1"),
                fn_call("client_2"),
                {
                    "type": "mcp_call",
                    "id": "mcp_1",
                    "server_label": "srv",
                    "name": "search",
                    "arguments": "{}",
                    "output": "found"
                },
            ],
        }),
    )
    .await;
    assert!(
        trailing_deferred_err.contains("Invalid messages at 3:"),
        "end-of-input deferred mcp flush: expected input index 3, got: {trailing_deferred_err}"
    );

    let lowered_req: ResponsesRequest = serde_json::from_value(json!({
        "model": model,
        "input": [
            {"type": "additional_tools", "tools": [lookup_tool()]},
            {"type": "message", "role": "user", "content": "hi"},
            fn_call("call_a"),
            fn_call("call_b"),
            fn_output("call_b"),
        ],
    }))
    .expect("lowered req");
    let loaded_sync = load_history_mapped(ctx.history_stores(), &lowered_req, None)
        .await
        .expect("load sync");
    let sync_params = ResponsesCallContext {
        headers: None,
        model_id: model.to_string(),
        profile: ResponsesProfile {
            provider: ProviderProfile::for_model(model),
            prompt_effort: None,
        },
        response_id: Some("resp_sync_loop".to_string()),
        tenant_request_meta: TenantRequestMeta::new(TenantKey::new("anonymous")),
    };
    let sync_resp = execute_tool_loop(&ctx, loaded_sync, &lowered_req, &sync_params, Vec::new())
        .await
        .err()
        .expect("sync tool loop must fail at render");
    let sync_msg = response_error_message(sync_resp).await;
    assert!(
        sync_msg.contains("Invalid messages at 4:"),
        "sync mcp loop: expected input index 4, got: {sync_msg}"
    );

    let loaded_stream = load_history_mapped(ctx.history_stores(), &lowered_req, None)
        .await
        .expect("load stream");
    let stream_params = ResponsesCallContext {
        headers: None,
        model_id: model.to_string(),
        profile: ResponsesProfile {
            provider: ProviderProfile::for_model(model),
            prompt_effort: None,
        },
        response_id: None,
        tenant_request_meta: TenantRequestMeta::new(TenantKey::new("anonymous")),
    };
    let stream_resp = execute_tool_loop_streaming(
        &ctx,
        loaded_stream,
        &Arc::new(lowered_req),
        stream_params,
        Vec::new(),
        None,
    )
    .await;
    let stream_msg = response_error_message(stream_resp).await;
    assert!(
        stream_msg.contains("Invalid messages at 4:"),
        "streaming mcp loop: expected input index 4, got: {stream_msg}"
    );
}
