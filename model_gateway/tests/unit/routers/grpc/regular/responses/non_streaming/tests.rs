use std::{
    collections::HashMap,
    sync::atomic::{AtomicUsize, Ordering},
    time::Duration,
};

use llm_tokenizer::{
    chat_template::ChatTemplateParams,
    traits::{Decoder, Encoder, Encoding, SpecialTokens, Tokenizer},
    MockTokenizer, TokenizerRegistry,
};
use openai_protocol::{
    chat::{AssistantReasoning, ChatMessage, MessageContent},
    model_card::ModelCard,
    responses::{
        IncludeField, ResponseInput, ResponseInputOutputItem, ResponseStatus, StringOrContentParts,
    },
    worker::HealthCheckConfig,
};
use serde_json::{json, Value};
use smg_data_connector::{
    MemoryConversationItemStorage, MemoryConversationStorage, MemoryResponseStorage, ResponseId,
};
use smg_mcp::{McpConfig, McpOrchestrator, McpServerConfig, McpTransport, Tool};
use smg_worker::identity::basic::{ConnectionMode, RuntimeType, WorkerType};

use super::*;
use crate::{
    config::PolicyConfig,
    middleware::TenantRequestMeta,
    policies::PolicyRegistry,
    routers::{
        common::{openai_bridge::FormatRegistry, snapshot::WorkerRegistry},
        grpc::{
            backend_client::BasicWorkerBuilder,
            common::responses::BackgroundResponses,
            context::SharedComponents,
            mode::Mode,
            pipeline::{Endpoint, PipelineDeps, RequestPipeline},
            regular::symphony::template::Templates,
            utils::ParserResolver,
        },
    },
    tenant::TenantKey,
};

struct ScriptedTurnsTokenizer {
    base: MockTokenizer,
    turns: Vec<String>,
    calls: AtomicUsize,
    active_turn: AtomicUsize,
}

impl ScriptedTurnsTokenizer {
    fn new(turns: Vec<String>) -> Self {
        Self {
            base: MockTokenizer::new(),
            turns,
            calls: AtomicUsize::new(0),
            active_turn: AtomicUsize::new(0),
        }
    }
}

impl Encoder for ScriptedTurnsTokenizer {
    fn encode(&self, text: &str, add_special: bool) -> anyhow::Result<Encoding> {
        self.base.encode(text, add_special)
    }

    fn encode_batch(&self, texts: &[&str], add_special: bool) -> anyhow::Result<Vec<Encoding>> {
        self.base.encode_batch(texts, add_special)
    }
}

impl Decoder for ScriptedTurnsTokenizer {
    fn decode(&self, ids: &[u32], _skip_special: bool) -> anyhow::Result<String> {
        if ids.is_empty() {
            return Ok(String::new());
        }
        let idx = self
            .active_turn
            .load(Ordering::SeqCst)
            .min(self.turns.len().saturating_sub(1));
        Ok(self.turns[idx].clone())
    }
}

impl Tokenizer for ScriptedTurnsTokenizer {
    fn vocab_size(&self) -> usize {
        self.base.vocab_size()
    }

    fn get_special_tokens(&self) -> &SpecialTokens {
        self.base.get_special_tokens()
    }

    fn token_to_id(&self, token: &str) -> Option<u32> {
        self.base.token_to_id(token)
    }

    fn id_to_token(&self, id: u32) -> Option<String> {
        self.base.id_to_token(id)
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    fn apply_chat_template(
        &self,
        messages: &[Value],
        params: ChatTemplateParams,
    ) -> anyhow::Result<String> {
        let turn = self.calls.fetch_add(1, Ordering::SeqCst);
        self.active_turn.store(turn, Ordering::SeqCst);
        self.base.apply_chat_template(messages, params)
    }
}

struct LoopHarness {
    ctx: ResponsesContext,
    bindings: Vec<McpServerBinding>,
    server: tokio::task::JoinHandle<()>,
}

impl Drop for LoopHarness {
    fn drop(&mut self) {
        self.server.abort();
    }
}

impl LoopHarness {
    async fn start(model: &str, turns: Vec<String>, include_internal_server: bool) -> Self {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind mock worker");
        let port = listener.local_addr().expect("mock worker addr").port();
        let mock_cfg = Arc::new(mock_worker::config::Config {
            grpc_base_port: port,
            grpc_count: 1,
            grpc_wire: mock_worker::config::SchedulerWire::TokenSpeed,
            model_id: model.to_string(),
            tokenizer_path: model.to_string(),
            gen_delay: Duration::ZERO,
            output_tokens: 1,
            realistic: false,
            ..mock_worker::config::Config::default()
        });
        mock_worker::overrides::fresh_for_port(port);
        #[expect(
            clippy::disallowed_methods,
            reason = "bounded test fixture; server task is aborted in Drop"
        )]
        let server = tokio::spawn(mock_worker::grpc::serve_with_listener(mock_cfg, listener));
        let url = format!("http://127.0.0.1:{port}");
        let worker_registry = Arc::new(WorkerRegistry::new());
        let worker = Arc::new(
            BasicWorkerBuilder::new(&url)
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
            .expect("register mock worker");

        let tokenizer_registry = Arc::new(TokenizerRegistry::new());
        let tokenizer: Arc<dyn Tokenizer> = Arc::new(ScriptedTurnsTokenizer::new(turns));
        tokenizer_registry
            .load("tok", model, "test", || async move { Ok(tokenizer) })
            .await
            .expect("load scripted tokenizer");

        let deps = PipelineDeps::new(
            Arc::clone(&worker_registry),
            Arc::new(PolicyRegistry::new(PolicyConfig::Random)),
            None,
            None,
            Duration::from_secs(60),
        );
        let pipeline = Arc::new(
            RequestPipeline::build(Endpoint::Chat, Mode::Regular, &deps).expect("chat pipeline"),
        );
        let components = Arc::new(SharedComponents {
            templates: Arc::new(Templates::new(Arc::clone(&tokenizer_registry))),
            tokenizer_registry,
            worker_registry: Arc::clone(&worker_registry),
            parser_resolver: ParserResolver::with_flags(
                worker_registry,
                Some("qwen3".to_string()),
                Some("qwen3".to_string()),
            ),
            multimodal: None,
            tokenizer_autoload: false,
            tokenizer_load_failures: Arc::default(),
        });

        let mut mcp_config = McpConfig::default();
        if include_internal_server {
            let dead = tokio::net::TcpListener::bind("127.0.0.1:0")
                .await
                .expect("reserve unused port");
            let dead_port = dead.local_addr().expect("unused addr").port();
            drop(dead);
            mcp_config.servers.push(McpServerConfig {
                name: "internal-mcp".to_string(),
                transport: McpTransport::Streamable {
                    url: format!("http://127.0.0.1:{dead_port}/mcp"),
                    token: None,
                    headers: HashMap::new(),
                },
                proxy: None,
                required: false,
                tools: None,
                builtin_type: None,
                builtin_tool_name: None,
                internal: true,
            });
        }
        let mcp_orchestrator = Arc::new(
            McpOrchestrator::new(mcp_config)
                .await
                .expect("mcp orchestrator"),
        );
        mcp_orchestrator.tool_inventory().insert_tool(
            "echo".to_string(),
            "test-mcp".to_string(),
            Tool::new(
                Cow::Borrowed("echo"),
                Cow::Borrowed("visible test tool"),
                Arc::new(serde_json::Map::new()),
            ),
        );
        let mut bindings = vec![McpServerBinding {
            label: "test".to_string(),
            server_key: "test-mcp".to_string(),
            allowed_tools: None,
            list_error: None,
            pool_key: None,
        }];
        if include_internal_server {
            mcp_orchestrator.tool_inventory().insert_tool(
                "secret".to_string(),
                "internal-mcp".to_string(),
                Tool::new(
                    Cow::Borrowed("secret"),
                    Cow::Borrowed("internal test tool"),
                    Arc::new(serde_json::Map::new()),
                ),
            );
            bindings.push(McpServerBinding {
                label: "internal".to_string(),
                server_key: "internal-mcp".to_string(),
                allowed_tools: None,
                list_error: None,
                pool_key: None,
            });
        }

        let ctx = ResponsesContext::new(
            pipeline,
            components,
            Arc::new(MemoryResponseStorage::new()),
            Arc::new(MemoryConversationStorage::new()),
            Arc::new(MemoryConversationItemStorage::new()),
            mcp_orchestrator,
            FormatRegistry::new(),
            None,
            Arc::new(BackgroundResponses::new(0)),
        );
        Self {
            ctx,
            bindings,
            server,
        }
    }

    async fn run_and_store(&self, request: ResponsesRequest) -> (ResponsesResponse, Value) {
        let tenant_meta = TenantRequestMeta::new(TenantKey::new("test-tenant"));
        let tenant = storage_tenant(&tenant_meta);
        let params = ResponsesCallContext {
            headers: None,
            model_id: request.model.clone(),
            response_id: Some(format!("resp_{}", uuid::Uuid::now_v7())),
            tenant_request_meta: tenant_meta,
        };
        let (response, _) = execute_tool_loop(
            &self.ctx,
            request.clone(),
            &request,
            &params,
            self.bindings.clone(),
        )
        .await
        .expect("non-streaming MCP tool loop succeeded");
        persist_response_if_needed(
            self.ctx.conversation_storage.clone(),
            self.ctx.conversation_item_storage.clone(),
            self.ctx.response_storage.clone(),
            Cow::Borrowed(&response),
            &request,
            tenant.as_deref(),
            self.ctx.request_context.clone(),
        )
        .await
        .expect("response persisted");
        let stored = self
            .ctx
            .response_storage
            .get_response(&ResponseId::from(response.id.as_str()))
            .await
            .expect("storage read")
            .expect("stored response exists");
        (response, stored.raw_response)
    }

    async fn replay_with_client_output(
        &self,
        model: &str,
        previous_response_id: &str,
        client_call_id: &str,
    ) -> openai_protocol::chat::ChatCompletionRequest {
        let tenant_meta = TenantRequestMeta::new(TenantKey::new("test-tenant"));
        let tenant = storage_tenant(&tenant_meta);
        let continuation = ResponsesRequest {
            model: model.to_string(),
            previous_response_id: Some(previous_response_id.to_string()),
            input: ResponseInput::Items(vec![ResponseInputOutputItem::FunctionCallOutput {
                id: None,
                call_id: Some(client_call_id.to_string()),
                caller: None,
                name: None,
                namespace: None,
                output: StringOrContentParts::String("sunny".to_string()),
                status: None,
            }]),
            ..Default::default()
        };
        let loaded = load_history(self.ctx.history_stores(), &continuation, tenant.as_deref())
            .await
            .expect("history loaded");
        conversions::responses_to_chat(&loaded).expect("replayed history converts")
    }
}

fn base_request(model: &str, with_user_tool: bool) -> ResponsesRequest {
    let tools = if with_user_tool {
        json!([{
            "type": "function",
            "name": "user_tool",
            "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}
        }])
    } else {
        json!([])
    };
    serde_json::from_value(json!({
        "model": model,
        "input": "Run tools.",
        "stream": false,
        "store": true,
        "max_output_tokens": 16,
        "tools": tools,
    }))
    .expect("responses request")
}

fn output_types(wire: &Value) -> Vec<&str> {
    wire["output"]
        .as_array()
        .expect("output array")
        .iter()
        .map(|item| item["type"].as_str().expect("item type"))
        .collect()
}

fn issued_call_names(chat: &openai_protocol::chat::ChatCompletionRequest, idx: usize) -> Vec<&str> {
    match &chat.messages[idx] {
        ChatMessage::Assistant {
            tool_calls: Some(calls),
            ..
        } => calls
            .iter()
            .map(|call| call.function.name.as_str())
            .collect(),
        other => panic!("expected assistant with tool calls at {idx}, got {other:?}"),
    }
}

fn issued_call_ids(chat: &openai_protocol::chat::ChatCompletionRequest, idx: usize) -> Vec<&str> {
    match &chat.messages[idx] {
        ChatMessage::Assistant {
            tool_calls: Some(calls),
            ..
        } => calls.iter().map(|call| call.id.as_str()).collect(),
        other => panic!("expected assistant with tool calls at {idx}, got {other:?}"),
    }
}

fn answered_call_id(chat: &openai_protocol::chat::ChatCompletionRequest, idx: usize) -> &str {
    match &chat.messages[idx] {
        ChatMessage::Tool { tool_call_id, .. } => tool_call_id.as_str(),
        other => panic!("expected tool message at {idx}, got {other:?}"),
    }
}

#[tokio::test]
async fn non_streaming_mixed_generation_places_client_call_before_mcp_calls_and_replays_as_one_turn(
) {
    let model = "deepseek-flash";
    let turn = concat!(
        "<think>plan mixed</think>Checking both.",
        "<tool_call>{\"name\":\"echo\",\"arguments\":{\"q\":\"a\"}}</tool_call>",
        "<tool_call>{\"name\":\"user_tool\",\"arguments\":{\"city\":\"Paris\"}}</tool_call>",
        "<tool_call>{\"name\":\"echo\",\"arguments\":{\"q\":\"b\"}}</tool_call>",
    );
    let harness = LoopHarness::start(model, vec![turn.to_string()], false).await;
    let (response, stored) = harness.run_and_store(base_request(model, true)).await;

    let response_wire = serde_json::to_value(&response).expect("serialize response");
    let expected = [
        "mcp_list_tools",
        "reasoning",
        "message",
        "function_call",
        "mcp_call",
        "mcp_call",
    ];
    assert_eq!(output_types(&response_wire), expected, "{response_wire}");
    assert_eq!(output_types(&stored), expected, "{stored}");
    assert_eq!(
        stored["output"][1]["content"][0]["text"],
        json!("plan mixed")
    );
    assert_eq!(
        stored["output"][2]["content"][0]["text"],
        json!("Checking both.")
    );
    assert_eq!(stored["output"][3]["name"], json!("user_tool"));
    assert_eq!(stored["output"][4]["arguments"], json!("{\"q\":\"a\"}"));
    assert_eq!(stored["output"][5]["arguments"], json!("{\"q\":\"b\"}"));

    let client_call_id = stored["output"][3]["call_id"]
        .as_str()
        .expect("client call_id");
    let mcp_a_id = stored["output"][4]["id"].as_str().expect("mcp_a id");
    let mcp_b_id = stored["output"][5]["id"].as_str().expect("mcp_b id");

    let replayed = harness
        .replay_with_client_output(model, &response.id, client_call_id)
        .await;
    assert_eq!(replayed.messages.len(), 5, "{:?}", replayed.messages);
    assert!(matches!(
        &replayed.messages[1],
        ChatMessage::Assistant {
            content: Some(MessageContent::Text(text)),
            reasoning: AssistantReasoning { text: Some(thought) },
            ..
        } if text == "Checking both." && thought == "plan mixed"
    ));
    assert_eq!(
        issued_call_ids(&replayed, 1),
        [client_call_id, mcp_a_id, mcp_b_id]
    );
    assert_eq!(answered_call_id(&replayed, 2), client_call_id);
    assert_eq!(answered_call_id(&replayed, 3), mcp_a_id);
    assert_eq!(answered_call_id(&replayed, 4), mcp_b_id);
}

#[tokio::test]
async fn non_streaming_two_iteration_handoff_differs_from_single_mixed_generation_and_preserves_turns(
) {
    let model = "deepseek-flash";
    let single_mixed = concat!(
        "<tool_call>{\"name\":\"echo\",\"arguments\":{\"q\":\"a\"}}</tool_call>",
        "<tool_call>{\"name\":\"user_tool\",\"arguments\":{}}</tool_call>",
    );
    let harness_mixed = LoopHarness::start(model, vec![single_mixed.to_string()], false).await;
    let (resp_mixed, stored_mixed) = harness_mixed.run_and_store(base_request(model, true)).await;

    let harness_iter = LoopHarness::start(
        model,
        vec![
            "<tool_call>{\"name\":\"echo\",\"arguments\":{\"q\":\"a\"}}</tool_call>".to_string(),
            "<tool_call>{\"name\":\"user_tool\",\"arguments\":{}}</tool_call>".to_string(),
        ],
        false,
    )
    .await;
    let (resp_iter, stored_iter) = harness_iter.run_and_store(base_request(model, true)).await;

    assert_eq!(
        output_types(&stored_mixed),
        ["mcp_list_tools", "function_call", "mcp_call"],
        "{stored_mixed}"
    );
    assert_eq!(
        output_types(&stored_iter),
        ["mcp_list_tools", "mcp_call", "function_call"],
        "{stored_iter}"
    );

    let mixed_client_id = stored_mixed["output"][1]["call_id"]
        .as_str()
        .expect("mixed client call_id");
    let replayed_mixed = harness_mixed
        .replay_with_client_output(model, &resp_mixed.id, mixed_client_id)
        .await;
    assert_eq!(
        replayed_mixed.messages.len(),
        4,
        "{:?}",
        replayed_mixed.messages
    );
    assert_eq!(issued_call_names(&replayed_mixed, 1), ["user_tool", "echo"]);

    let iter_client_id = stored_iter["output"][2]["call_id"]
        .as_str()
        .expect("iter client call_id");
    let replayed_iter = harness_iter
        .replay_with_client_output(model, &resp_iter.id, iter_client_id)
        .await;
    assert_eq!(
        replayed_iter.messages.len(),
        5,
        "{:?}",
        replayed_iter.messages
    );
    assert_eq!(issued_call_names(&replayed_iter, 1), ["echo"]);
    assert_eq!(issued_call_names(&replayed_iter, 3), ["user_tool"]);
}

#[tokio::test]
async fn non_streaming_multi_generation_mcp_loop_preserves_intermediate_reasoning_and_messages() {
    let model = "deepseek-flash";
    let turns = vec![
        concat!(
            "<think>round 1 thought</think>Step 1.",
            "<tool_call>{\"name\":\"echo\",\"arguments\":{\"q\":\"1\"}}</tool_call>",
        )
        .to_string(),
        concat!(
            "<think>round 2 thought</think>Step 2.",
            "<tool_call>{\"name\":\"echo\",\"arguments\":{\"q\":\"2\"}}</tool_call>",
        )
        .to_string(),
        "<think>final thought</think>Final answer.".to_string(),
    ];
    let harness = LoopHarness::start(model, turns, false).await;
    let mut request = base_request(model, false);
    request.include = Some(vec![IncludeField::ReasoningEncryptedContent]);
    let (response, stored) = harness.run_and_store(request).await;

    let expected = [
        "mcp_list_tools",
        "reasoning",
        "message",
        "mcp_call",
        "reasoning",
        "message",
        "mcp_call",
        "reasoning",
        "message",
    ];
    assert_eq!(output_types(&stored), expected, "{stored}");
    assert_eq!(
        stored["output"][1]["content"][0]["text"],
        json!("round 1 thought")
    );
    assert!(stored["output"][1]["encrypted_content"].is_string());
    assert_eq!(stored["output"][2]["content"][0]["text"], json!("Step 1."));
    assert_eq!(stored["output"][3]["arguments"], json!("{\"q\":\"1\"}"));
    assert_eq!(
        stored["output"][4]["content"][0]["text"],
        json!("round 2 thought")
    );
    assert!(stored["output"][4]["encrypted_content"].is_string());
    assert_eq!(stored["output"][5]["content"][0]["text"], json!("Step 2."));
    assert_eq!(stored["output"][6]["arguments"], json!("{\"q\":\"2\"}"));
    assert_eq!(
        stored["output"][7]["content"][0]["text"],
        json!("final thought")
    );
    assert!(stored["output"][7]["encrypted_content"].is_string());
    assert_eq!(
        stored["output"][8]["content"][0]["text"],
        json!("Final answer.")
    );

    let tenant_meta = TenantRequestMeta::new(TenantKey::new("test-tenant"));
    let tenant = storage_tenant(&tenant_meta);
    let follow_up = ResponsesRequest {
        model: model.to_string(),
        previous_response_id: Some(response.id.clone()),
        input: ResponseInput::Text("Thanks.".to_string()),
        ..Default::default()
    };
    let loaded = load_history(harness.ctx.history_stores(), &follow_up, tenant.as_deref())
        .await
        .expect("follow-up history loads");
    let chat = conversions::responses_to_chat(&loaded).expect("follow-up converts");
    assert_eq!(chat.messages.len(), 7, "{:?}", chat.messages);
    assert!(matches!(
        &chat.messages[1],
        ChatMessage::Assistant {
            content: Some(MessageContent::Text(text)),
            reasoning: AssistantReasoning { text: Some(thought) },
            tool_calls: Some(calls),
            ..
        } if text == "Step 1." && thought == "round 1 thought" && calls.len() == 1
    ));
    assert!(matches!(
        &chat.messages[3],
        ChatMessage::Assistant {
            content: Some(MessageContent::Text(text)),
            reasoning: AssistantReasoning { text: Some(thought) },
            tool_calls: Some(calls),
            ..
        } if text == "Step 2." && thought == "round 2 thought" && calls.len() == 1
    ));
    assert!(matches!(
        &chat.messages[5],
        ChatMessage::Assistant {
            content: Some(MessageContent::Text(text)),
            reasoning: AssistantReasoning { text: Some(thought) },
            tool_calls: None,
            ..
        } if text == "Final answer." && thought == "final thought"
    ));
}

#[tokio::test]
async fn non_streaming_two_iteration_mcp_then_mixed_preserves_generation_boundary() {
    let model = "deepseek-flash";
    let turns = vec![
        "<think>gen 1</think><tool_call>{\"name\":\"echo\",\"arguments\":{\"q\":\"1\"}}</tool_call>"
            .to_string(),
        concat!(
            "<think>gen 2</think>Calling both.",
            "<tool_call>{\"name\":\"echo\",\"arguments\":{\"q\":\"2\"}}</tool_call>",
            "<tool_call>{\"name\":\"user_tool\",\"arguments\":{\"city\":\"Rome\"}}</tool_call>",
        )
        .to_string(),
    ];
    let harness = LoopHarness::start(model, turns, false).await;
    let (response, stored) = harness.run_and_store(base_request(model, true)).await;

    assert_eq!(
        output_types(&stored),
        [
            "mcp_list_tools",
            "reasoning",
            "mcp_call",
            "reasoning",
            "message",
            "function_call",
            "mcp_call",
        ],
        "{stored}"
    );
    assert_eq!(stored["output"][1]["content"][0]["text"], json!("gen 1"));
    assert_eq!(stored["output"][2]["arguments"], json!("{\"q\":\"1\"}"));
    assert_eq!(stored["output"][3]["content"][0]["text"], json!("gen 2"));
    assert_eq!(
        stored["output"][4]["content"][0]["text"],
        json!("Calling both.")
    );
    assert_eq!(stored["output"][5]["name"], json!("user_tool"));
    assert_eq!(stored["output"][6]["arguments"], json!("{\"q\":\"2\"}"));

    let mcp_1_id = stored["output"][2]["id"].as_str().expect("mcp_1 id");
    let client_id = stored["output"][5]["call_id"]
        .as_str()
        .expect("client call_id");
    let mcp_2_id = stored["output"][6]["id"].as_str().expect("mcp_2 id");

    let replayed = harness
        .replay_with_client_output(model, &response.id, client_id)
        .await;
    assert_eq!(replayed.messages.len(), 6, "{:?}", replayed.messages);
    assert_eq!(issued_call_ids(&replayed, 1), [mcp_1_id]);
    assert_eq!(answered_call_id(&replayed, 2), mcp_1_id);
    assert_eq!(issued_call_ids(&replayed, 3), [client_id, mcp_2_id]);
    assert_eq!(answered_call_id(&replayed, 4), client_id);
    assert_eq!(answered_call_id(&replayed, 5), mcp_2_id);
}

#[tokio::test]
async fn non_streaming_max_tool_calls_final_turn_and_safety_limit_preserve_generation_order() {
    let model = "deepseek-flash";

    let user_cap_turns = vec![
        concat!(
            "<think>turn 1</think>",
            "<tool_call>{\"name\":\"echo\",\"arguments\":{\"q\":\"1\"}}</tool_call>",
            "<tool_call>{\"name\":\"echo\",\"arguments\":{\"q\":\"overflow\"}}</tool_call>",
        )
        .to_string(),
        "<think>turn 2</think>Done after cap.".to_string(),
    ];
    let cap_harness = LoopHarness::start(model, user_cap_turns, false).await;
    let mut cap_req = base_request(model, false);
    cap_req.max_tool_calls = Some(1);
    let (cap_resp, cap_stored) = cap_harness.run_and_store(cap_req).await;
    assert_eq!(cap_resp.status, ResponseStatus::Completed);
    assert_eq!(
        output_types(&cap_stored),
        [
            "mcp_list_tools",
            "reasoning",
            "mcp_call",
            "reasoning",
            "message",
        ],
        "{cap_stored}"
    );
    assert_eq!(
        cap_stored["output"][1]["content"][0]["text"],
        json!("turn 1")
    );
    assert_eq!(cap_stored["output"][2]["arguments"], json!("{\"q\":\"1\"}"));
    assert_eq!(
        cap_stored["output"][3]["content"][0]["text"],
        json!("turn 2")
    );
    assert_eq!(
        cap_stored["output"][4]["content"][0]["text"],
        json!("Done after cap.")
    );

    let nine_calls = (1..=9)
        .map(|i| {
            format!("<tool_call>{{\"name\":\"echo\",\"arguments\":{{\"q\":\"{i}\"}}}}</tool_call>")
        })
        .collect::<String>();
    let safety_turns = vec![
        format!("<think>gen 1</think>{nine_calls}"),
        concat!(
            "<think>gen 2</think>Safety text.",
            "<tool_call>{\"name\":\"echo\",\"arguments\":{\"q\":\"10\"}}</tool_call>",
            "<tool_call>{\"name\":\"echo\",\"arguments\":{\"q\":\"11\"}}</tool_call>",
        )
        .to_string(),
    ];
    let safety_harness = LoopHarness::start(model, safety_turns, false).await;
    let (safety_resp, safety_stored) = safety_harness
        .run_and_store(base_request(model, false))
        .await;
    assert_eq!(safety_resp.status, ResponseStatus::Failed);
    assert_eq!(
        safety_stored["error"]["code"],
        json!("max_tool_calls_exceeded")
    );
    let mut expected_safety = vec!["mcp_list_tools", "reasoning"];
    expected_safety.extend(std::iter::repeat_n("mcp_call", 9));
    expected_safety.extend(["reasoning", "message", "mcp_call"]);
    assert_eq!(
        output_types(&safety_stored),
        expected_safety,
        "{safety_stored}"
    );
    assert_eq!(
        safety_stored["output"][1]["content"][0]["text"],
        json!("gen 1")
    );
    assert_eq!(
        safety_stored["output"][11]["content"][0]["text"],
        json!("gen 2")
    );
    assert_eq!(
        safety_stored["output"][12]["content"][0]["text"],
        json!("Safety text.")
    );
    assert_eq!(
        safety_stored["output"][13]["arguments"],
        json!("{\"q\":\"10\"}")
    );
}

#[tokio::test]
async fn non_streaming_internal_mcp_calls_stay_hidden_across_generations_and_mixed_turns() {
    let model = "deepseek-flash";
    let turns = vec![
        concat!(
            "<think>gen 1</think>",
            "<tool_call>{\"name\":\"secret\",\"arguments\":{\"q\":\"hidden1\"}}</tool_call>",
            "<tool_call>{\"name\":\"echo\",\"arguments\":{\"q\":\"vis1\"}}</tool_call>",
        )
        .to_string(),
        concat!(
            "<think>gen 2</think>",
            "<tool_call>{\"name\":\"secret\",\"arguments\":{\"q\":\"hidden2\"}}</tool_call>",
            "<tool_call>{\"name\":\"user_tool\",\"arguments\":{\"city\":\"Lima\"}}</tool_call>",
            "<tool_call>{\"name\":\"echo\",\"arguments\":{\"q\":\"vis2\"}}</tool_call>",
        )
        .to_string(),
    ];
    let harness = LoopHarness::start(model, turns, true).await;
    let (_, stored) = harness.run_and_store(base_request(model, true)).await;

    assert_eq!(
        output_types(&stored),
        [
            "mcp_list_tools",
            "reasoning",
            "mcp_call",
            "reasoning",
            "function_call",
            "mcp_call",
        ],
        "{stored}"
    );
    assert_eq!(stored["output"][0]["server_label"], json!("test"));
    assert_eq!(stored["output"][1]["content"][0]["text"], json!("gen 1"));
    assert_eq!(stored["output"][2]["arguments"], json!("{\"q\":\"vis1\"}"));
    assert_eq!(stored["output"][3]["content"][0]["text"], json!("gen 2"));
    assert_eq!(stored["output"][4]["name"], json!("user_tool"));
    assert_eq!(stored["output"][5]["arguments"], json!("{\"q\":\"vis2\"}"));
}

#[tokio::test]
async fn non_streaming_mixed_generation_aligns_tool_results_for_positional_templates() {
    const MINIMAX_M3_TEMPLATE: &str = include_str!(
        "../../../../../../../../crates/tokenizer/tests/fixtures/minimax_m3/chat_template.jinja"
    );

    let model = "deepseek-flash";
    let turn = concat!(
        "<tool_call>{\"name\":\"echo\",\"arguments\":{\"q\":\"a\"}}</tool_call>",
        "<tool_call>{\"name\":\"user_tool\",\"arguments\":{\"city\":\"Paris\"}}</tool_call>",
        "<tool_call>{\"name\":\"lookup\",\"arguments\":{\"q\":\"b\"}}</tool_call>",
    );
    let mut harness = LoopHarness::start(model, vec![turn.to_string()], false).await;
    harness.ctx.mcp_orchestrator.tool_inventory().insert_tool(
        "lookup".to_string(),
        "test-mcp-b".to_string(),
        Tool::new(
            Cow::Borrowed("lookup"),
            Cow::Borrowed("second visible test tool"),
            Arc::new(serde_json::Map::new()),
        ),
    );
    harness.bindings.push(McpServerBinding {
        label: "test-b".to_string(),
        server_key: "test-mcp-b".to_string(),
        allowed_tools: None,
        list_error: None,
        pool_key: None,
    });
    let (response, stored) = harness.run_and_store(base_request(model, true)).await;

    let output = stored["output"].as_array().expect("output array");
    let client_call_id = output
        .iter()
        .find(|item| item["type"] == "function_call")
        .expect("client call")["call_id"]
        .as_str()
        .expect("client call_id");
    let mcp_calls: Vec<&Value> = output
        .iter()
        .filter(|item| item["type"] == "mcp_call")
        .collect();
    assert_eq!(mcp_calls.len(), 2);
    let mcp_a_id = mcp_calls[0]["id"].as_str().expect("mcp_a id");
    let mcp_b_id = mcp_calls[1]["id"].as_str().expect("mcp_b id");

    let tenant_meta = TenantRequestMeta::new(TenantKey::new("test-tenant"));
    let tenant = storage_tenant(&tenant_meta);
    let continuation = ResponsesRequest {
        model: model.to_string(),
        previous_response_id: Some(response.id.clone()),
        input: ResponseInput::Items(vec![ResponseInputOutputItem::FunctionCallOutput {
            id: None,
            call_id: Some(client_call_id.to_string()),
            caller: None,
            name: None,
            namespace: None,
            output: StringOrContentParts::String("client_payload_paris".to_string()),
            status: None,
        }]),
        ..Default::default()
    };
    let loaded = load_history(
        harness.ctx.history_stores(),
        &continuation,
        tenant.as_deref(),
    )
    .await
    .expect("history loaded");
    let replayed = conversions::responses_to_chat(&loaded).expect("replayed history converts");
    assert_eq!(
        issued_call_ids(&replayed, 1),
        [client_call_id, mcp_a_id, mcp_b_id]
    );
    assert_eq!(answered_call_id(&replayed, 2), client_call_id);
    assert_eq!(answered_call_id(&replayed, 3), mcp_a_id);
    assert_eq!(answered_call_id(&replayed, 4), mcp_b_id);

    let minimax = MockTokenizer::new()
        .with_chat_template(MINIMAX_M3_TEMPLATE)
        .expect("minimax template compiles");
    let raw_messages: Vec<Value> = replayed
        .messages
        .iter()
        .map(|msg| {
            let mut val = serde_json::to_value(msg).expect("serialize message");
            if let Some(calls) = val.get_mut("tool_calls").and_then(Value::as_array_mut) {
                for call in calls {
                    if let Some(args) = call
                        .pointer("/function/arguments")
                        .and_then(Value::as_str)
                        .and_then(|s| serde_json::from_str::<Value>(s).ok())
                    {
                        call["function"]["arguments"] = args;
                    }
                }
            }
            val
        })
        .collect();
    let rendered = minimax
        .apply_chat_template(&raw_messages, ChatTemplateParams::default())
        .expect("minimax template renders");
    let inv_client = rendered
        .find("<invoke name=\"user_tool\">")
        .expect("client invoke rendered");
    let inv_a = rendered
        .find("<invoke name=\"echo\">")
        .expect("first mcp invoke rendered");
    let inv_b = rendered
        .find("<invoke name=\"lookup\">")
        .expect("second mcp invoke rendered");
    assert!(
        inv_client < inv_a && inv_a < inv_b,
        "expected call order user_tool < echo < lookup:\n{rendered}"
    );
    let pos_client = rendered
        .find("<response>client_payload_paris</response>")
        .expect("client payload rendered");
    let pos_a = rendered
        .find("Server not found: test-mcp</response>")
        .expect("first mcp payload rendered");
    let pos_b = rendered
        .find("Server not found: test-mcp-b</response>")
        .expect("second mcp payload rendered");
    assert!(
        pos_client < pos_a && pos_a < pos_b,
        "expected client < test-mcp < test-mcp-b in rendered prompt:\n{rendered}"
    );
}

#[tokio::test]
async fn non_streaming_internal_only_intermediate_turn_does_not_leak_reasoning_into_later_turn() {
    let model = "deepseek-flash";
    let turns = vec![
        concat!(
            "<think>internal gen 1</think>Internal preamble.",
            "<tool_call>{\"name\":\"secret\",\"arguments\":{\"q\":\"hidden1\"}}</tool_call>",
        )
        .to_string(),
        concat!(
            "<think>visible gen 2</think>",
            "<tool_call>{\"name\":\"user_tool\",\"arguments\":{\"city\":\"Lima\"}}</tool_call>",
        )
        .to_string(),
    ];
    let harness = LoopHarness::start(model, turns, true).await;
    let (response, stored) = harness.run_and_store(base_request(model, true)).await;

    assert_eq!(
        output_types(&stored),
        ["mcp_list_tools", "reasoning", "function_call"],
        "{stored}"
    );
    assert_eq!(
        stored["output"][1]["content"][0]["text"],
        json!("visible gen 2")
    );
    assert_eq!(stored["output"][2]["name"], json!("user_tool"));

    let client_call_id = stored["output"][2]["call_id"]
        .as_str()
        .expect("client call_id");
    let replayed = harness
        .replay_with_client_output(model, &response.id, client_call_id)
        .await;
    assert_eq!(replayed.messages.len(), 3, "{:?}", replayed.messages);
    assert!(
        matches!(
            &replayed.messages[1],
            ChatMessage::Assistant {
                content: None,
                reasoning: AssistantReasoning { text: Some(thought) },
                tool_calls: Some(calls),
                ..
            } if thought == "visible gen 2" && calls.len() == 1 && calls[0].id == client_call_id
        ),
        "{:?}",
        replayed.messages[1]
    );
}

#[tokio::test]
async fn non_streaming_mixed_generation_survives_conversation_window_truncation() {
    use openai_protocol::common::ConversationRef;
    use smg_data_connector::{ConversationId, NewConversation};

    for model in ["deepseek-flash", "gpt-4o"] {
        let mut turn = String::new();
        for i in 0..98 {
            turn.push_str(&format!(
                "<tool_call>{{\"name\":\"user_tool\",\"arguments\":{{\"city\":\"c{i}\"}}}}</tool_call>"
            ));
        }
        turn.push_str("<tool_call>{\"name\":\"echo\",\"arguments\":{\"q\":\"srv\"}}</tool_call>");
        let harness = LoopHarness::start(model, vec![turn], false).await;

        let tenant_meta = TenantRequestMeta::new(TenantKey::new("test-tenant"));
        let tenant = storage_tenant(&tenant_meta);
        let conv_id = format!("conv_mixed_trunc_{model}");
        harness
            .ctx
            .conversation_storage
            .create_conversation(NewConversation {
                id: Some(ConversationId::from(conv_id.as_str())),
                metadata: None,
                tenant: tenant.clone(),
            })
            .await
            .expect("conversation created");

        let mut req = base_request(model, true);
        req.conversation = Some(ConversationRef::Id(conv_id.clone()));
        let (_, stored) = harness.run_and_store(req).await;

        let client_call_ids: Vec<String> = stored["output"]
            .as_array()
            .expect("output array")
            .iter()
            .filter(|item| item["type"] == "function_call")
            .map(|item| item["call_id"].as_str().expect("call_id").to_string())
            .collect();
        assert_eq!(client_call_ids.len(), 98);

        let outputs: Vec<ResponseInputOutputItem> = client_call_ids
            .iter()
            .enumerate()
            .map(|(i, call_id)| ResponseInputOutputItem::FunctionCallOutput {
                id: None,
                call_id: Some(call_id.clone()),
                caller: None,
                name: None,
                namespace: None,
                output: StringOrContentParts::String(format!("res_{i}")),
                status: None,
            })
            .collect();
        let continuation = ResponsesRequest {
            model: model.to_string(),
            conversation: Some(ConversationRef::Id(conv_id)),
            input: ResponseInput::Items(outputs),
            ..Default::default()
        };
        let loaded = load_history(
            harness.ctx.history_stores(),
            &continuation,
            tenant.as_deref(),
        )
        .await
        .expect("truncated conversation history loads");
        let replayed = conversions::responses_to_chat(&loaded)
            .expect("truncated mixed generation replays without dropping pending client calls");
        assert_eq!(replayed.messages.len(), 100, "{model}");
        assert_eq!(issued_call_ids(&replayed, 0).len(), 99, "{model}");
        assert_eq!(
            answered_call_id(&replayed, 1),
            client_call_ids[0],
            "{model}"
        );
        assert_eq!(
            answered_call_id(&replayed, 98),
            client_call_ids[97],
            "{model}"
        );
    }
}

#[tokio::test]
async fn non_streaming_mixed_generation_with_web_search_survives_conversation_truncation() {
    use openai_protocol::common::ConversationRef;
    use smg_data_connector::{ConversationId, NewConversation};
    use smg_mcp::BuiltinToolType;

    for model in ["deepseek-flash", "gpt-4o"] {
        let mut turn = String::new();
        for i in 0..97 {
            turn.push_str(&format!(
                "<tool_call>{{\"name\":\"user_tool\",\"arguments\":{{\"city\":\"c{i}\"}}}}</tool_call>"
            ));
        }
        turn.push_str(
            "<tool_call>{\"name\":\"web_search\",\"arguments\":{\"query\":\"rust\"}}</tool_call>",
        );
        turn.push_str("<tool_call>{\"name\":\"echo\",\"arguments\":{\"q\":\"srv\"}}</tool_call>");
        let harness = LoopHarness::start(model, vec![turn], false).await;
        harness.ctx.mcp_orchestrator.tool_inventory().insert_tool(
            "web_search".to_string(),
            "test-mcp".to_string(),
            Tool::new(
                Cow::Borrowed("web_search"),
                Cow::Borrowed("hosted web search"),
                Arc::new(serde_json::Map::new()),
            ),
        );
        harness
            .ctx
            .mcp_format_registry
            .populate_from_server_config(&McpServerConfig {
                name: "test-mcp".to_string(),
                transport: McpTransport::Streamable {
                    url: "http://127.0.0.1:1/mcp".to_string(),
                    token: None,
                    headers: HashMap::new(),
                },
                proxy: None,
                required: false,
                tools: None,
                builtin_type: Some(BuiltinToolType::WebSearchPreview),
                builtin_tool_name: Some("web_search".to_string()),
                internal: false,
            });

        let tenant_meta = TenantRequestMeta::new(TenantKey::new("test-tenant"));
        let tenant = storage_tenant(&tenant_meta);
        let conv_id = format!("conv_mixed_ws_trunc_{model}");
        harness
            .ctx
            .conversation_storage
            .create_conversation(NewConversation {
                id: Some(ConversationId::from(conv_id.as_str())),
                metadata: None,
                tenant: tenant.clone(),
            })
            .await
            .expect("conversation created");

        let mut req = base_request(model, true);
        req.conversation = Some(ConversationRef::Id(conv_id.clone()));
        let (_, stored) = harness.run_and_store(req).await;

        let output = stored["output"].as_array().expect("output array");
        assert_eq!(output.len(), 100, "{stored}");
        assert_eq!(output[98]["type"], json!("web_search_call"), "{stored}");
        assert_eq!(output[99]["type"], json!("mcp_call"), "{stored}");

        let client_call_ids: Vec<String> = output
            .iter()
            .filter(|item| item["type"] == "function_call")
            .map(|item| item["call_id"].as_str().expect("call_id").to_string())
            .collect();
        assert_eq!(client_call_ids.len(), 97);

        let outputs: Vec<ResponseInputOutputItem> = client_call_ids
            .iter()
            .enumerate()
            .map(|(i, call_id)| ResponseInputOutputItem::FunctionCallOutput {
                id: None,
                call_id: Some(call_id.clone()),
                caller: None,
                name: None,
                namespace: None,
                output: StringOrContentParts::String(format!("res_{i}")),
                status: None,
            })
            .collect();
        let continuation = ResponsesRequest {
            model: model.to_string(),
            conversation: Some(ConversationRef::Id(conv_id)),
            input: ResponseInput::Items(outputs),
            ..Default::default()
        };
        let loaded = load_history(
            harness.ctx.history_stores(),
            &continuation,
            tenant.as_deref(),
        )
        .await
        .expect("truncated conversation history with web_search loads");
        let replayed = conversions::responses_to_chat(&loaded)
            .expect("truncated mixed generation with web_search replays cleanly");
        assert_eq!(replayed.messages.len(), 99, "{model}");
        assert_eq!(issued_call_ids(&replayed, 0).len(), 98, "{model}");
        assert_eq!(
            answered_call_id(&replayed, 1),
            client_call_ids[0],
            "{model}"
        );
        assert_eq!(
            answered_call_id(&replayed, 97),
            client_call_ids[96],
            "{model}"
        );
    }
}

#[tokio::test]
async fn non_streaming_exhausted_max_tool_calls_turn_preserves_public_assistant_output() {
    let model = "deepseek-flash";
    let public_turns = vec![
        concat!(
            "<think>turn 1</think>",
            "<tool_call>{\"name\":\"echo\",\"arguments\":{\"q\":\"1\"}}</tool_call>",
        )
        .to_string(),
        concat!(
            "<think>turn 2</think>Need one more lookup.",
            "<tool_call>{\"name\":\"echo\",\"arguments\":{\"q\":\"skipped\"}}</tool_call>",
        )
        .to_string(),
        "<think>turn 3</think>Final answer.".to_string(),
    ];
    let harness = LoopHarness::start(model, public_turns, false).await;
    let mut req = base_request(model, false);
    req.max_tool_calls = Some(1);
    let (resp, stored) = harness.run_and_store(req).await;
    assert_eq!(resp.status, ResponseStatus::Completed);
    assert_eq!(
        output_types(&stored),
        [
            "mcp_list_tools",
            "reasoning",
            "mcp_call",
            "reasoning",
            "message",
            "reasoning",
            "message",
        ],
        "{stored}"
    );
    assert_eq!(stored["output"][1]["content"][0]["text"], json!("turn 1"));
    assert_eq!(stored["output"][2]["arguments"], json!("{\"q\":\"1\"}"));
    assert_eq!(stored["output"][3]["content"][0]["text"], json!("turn 2"));
    assert_eq!(
        stored["output"][4]["content"][0]["text"],
        json!("Need one more lookup.")
    );
    assert_eq!(stored["output"][5]["content"][0]["text"], json!("turn 3"));
    assert_eq!(
        stored["output"][6]["content"][0]["text"],
        json!("Final answer.")
    );

    let internal_skipped_turns = vec![
        concat!(
            "<think>turn 1</think>",
            "<tool_call>{\"name\":\"echo\",\"arguments\":{\"q\":\"1\"}}</tool_call>",
        )
        .to_string(),
        concat!(
            "<think>internal skipped</think>Hidden note.",
            "<tool_call>{\"name\":\"secret\",\"arguments\":{\"q\":\"hidden\"}}</tool_call>",
        )
        .to_string(),
        "<think>turn 3</think>Final answer.".to_string(),
    ];
    let hidden_harness = LoopHarness::start(model, internal_skipped_turns, true).await;
    let mut hidden_req = base_request(model, false);
    hidden_req.max_tool_calls = Some(1);
    let (_, hidden_stored) = hidden_harness.run_and_store(hidden_req).await;
    assert_eq!(
        output_types(&hidden_stored),
        [
            "mcp_list_tools",
            "reasoning",
            "mcp_call",
            "reasoning",
            "message",
        ],
        "{hidden_stored}"
    );
    assert_eq!(
        hidden_stored["output"][3]["content"][0]["text"],
        json!("turn 3")
    );
}
