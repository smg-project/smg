//! R1 wire-contract tests: the OpenAI-compat Responses router forwards
//! the caller's request body to the upstream provider by serialising the
//! `ResponsesRequest` value (see [`route_responses`] around the
//! `to_value(&request_body)` site). These tests lock the shape that the
//! post-P1 content-part variants produce, so any future change to the
//! serde layer surfaces here before it reaches an upstream.
use openai_protocol::{
    common::{to_value_exact, Detail},
    responses::{
        Annotation, FileDetail, ResponseContentPart, ResponseInput, ResponseInputOutputItem,
        ResponsesRequest,
    },
};
use serde_json::json;

fn build_request_with_mixed_content() -> ResponsesRequest {
    ResponsesRequest {
        model: "gpt-5.4".to_string(),
        input: ResponseInput::Items(vec![ResponseInputOutputItem::Message {
            id: "msg_r1".to_string(),
            role: "user".to_string(),
            content: vec![
                ResponseContentPart::InputText {
                    text: "what is in this image and this file?".to_string(),
                },
                ResponseContentPart::InputImage {
                    detail: Some(Detail::Auto),
                    file_id: Some("file-img".to_string()),
                    image_url: Some("https://example.com/dog.jpg".to_string()),
                },
                ResponseContentPart::InputFile {
                    detail: Some(FileDetail::High),
                    file_data: Some("JVBERi0xLjQK".to_string()),
                    file_id: Some("file-pdf".to_string()),
                    file_url: Some("https://example.com/report.pdf".to_string()),
                    filename: Some("report.pdf".to_string()),
                },
                ResponseContentPart::Refusal {
                    refusal: "I cannot process that request.".to_string(),
                },
            ],
            status: Some("completed".to_string()),
            phase: None,
        }]),
        ..Default::default()
    }
}

fn serialize_like_router(req: &ResponsesRequest) -> serde_json::Value {
    to_value_exact(req).expect("router serializes ResponsesRequest without error")
}

#[test]
fn router_serialization_keeps_f32_fields_as_the_client_wrote_them() {
    let req: ResponsesRequest = serde_json::from_value(json!({
        "model": "m",
        "input": "hi",
        "temperature": 0.7,
        "top_p": 0.95
    }))
    .expect("responses request");
    let payload = serialize_like_router(&req);
    assert_eq!(payload["top_p"], json!(0.95));
    assert_eq!(payload["temperature"], json!(0.7));
}

#[test]
fn router_serialization_preserves_input_image_fields() {
    let req = build_request_with_mixed_content();
    let payload = serialize_like_router(&req);
    let content = &payload["input"][0]["content"];

    assert_eq!(content[1]["type"], json!("input_image"));
    assert_eq!(content[1]["detail"], json!("auto"));
    assert_eq!(content[1]["file_id"], json!("file-img"));
    assert_eq!(
        content[1]["image_url"],
        json!("https://example.com/dog.jpg")
    );
}

#[test]
fn router_serialization_preserves_input_file_fields() {
    let req = build_request_with_mixed_content();
    let payload = serialize_like_router(&req);
    let content = &payload["input"][0]["content"];

    assert_eq!(content[2]["type"], json!("input_file"));
    assert_eq!(content[2]["detail"], json!("high"));
    assert_eq!(content[2]["file_data"], json!("JVBERi0xLjQK"));
    assert_eq!(content[2]["file_id"], json!("file-pdf"));
    assert_eq!(
        content[2]["file_url"],
        json!("https://example.com/report.pdf")
    );
    assert_eq!(content[2]["filename"], json!("report.pdf"));
}

#[test]
fn router_serialization_preserves_refusal() {
    let req = build_request_with_mixed_content();
    let payload = serialize_like_router(&req);
    let content = &payload["input"][0]["content"];

    assert_eq!(content[3]["type"], json!("refusal"));
    assert_eq!(
        content[3]["refusal"],
        json!("I cannot process that request.")
    );
}

#[test]
fn router_serialization_omits_empty_input_image_fields() {
    let req = ResponsesRequest {
        model: "gpt-5.4".to_string(),
        input: ResponseInput::Items(vec![ResponseInputOutputItem::Message {
            id: "msg_sparse".to_string(),
            role: "user".to_string(),
            content: vec![ResponseContentPart::InputImage {
                detail: None,
                file_id: Some("file-only".to_string()),
                image_url: None,
            }],
            status: None,
            phase: None,
        }]),
        ..Default::default()
    };
    let payload = serialize_like_router(&req);
    let image = &payload["input"][0]["content"][0];

    assert_eq!(image["type"], json!("input_image"));
    assert_eq!(image["file_id"], json!("file-only"));
    assert!(
        image.get("detail").is_none(),
        "detail should be omitted when None"
    );
    assert!(
        image.get("image_url").is_none(),
        "image_url should be omitted when None"
    );
}

#[test]
fn router_serialization_round_trips_typed_annotations_on_output_text() {
    let req = ResponsesRequest {
        model: "gpt-5.4".to_string(),
        input: ResponseInput::Items(vec![ResponseInputOutputItem::Message {
            id: "msg_prior".to_string(),
            role: "assistant".to_string(),
            content: vec![ResponseContentPart::OutputText {
                text: "Here are three citations.".to_string(),
                annotations: vec![
                    Annotation::FileCitation {
                        file_id: "file-1".to_string(),
                        filename: "spec.pdf".to_string(),
                        index: 0,
                    },
                    Annotation::UrlCitation {
                        url: "https://example.com".to_string(),
                        title: "Example".to_string(),
                        start_index: 10,
                        end_index: 24,
                    },
                    Annotation::FilePath {
                        file_id: "file-2".to_string(),
                        index: 2,
                    },
                ],
                logprobs: None,
            }],
            status: Some("completed".to_string()),
            phase: None,
        }]),
        ..Default::default()
    };

    let payload = serialize_like_router(&req);
    let annotations = &payload["input"][0]["content"][0]["annotations"];
    assert_eq!(annotations[0]["type"], json!("file_citation"));
    assert_eq!(annotations[0]["filename"], json!("spec.pdf"));
    assert_eq!(annotations[1]["type"], json!("url_citation"));
    assert_eq!(annotations[1]["url"], json!("https://example.com"));
    assert_eq!(annotations[1]["start_index"], json!(10));
    assert_eq!(annotations[2]["type"], json!("file_path"));
    assert_eq!(annotations[2]["index"], json!(2));
}

#[test]
fn router_serialization_preserves_empty_annotations_on_output_text() {
    let req = ResponsesRequest {
        model: "gpt-5.4".to_string(),
        input: ResponseInput::Items(vec![ResponseInputOutputItem::Message {
            id: "msg_prior".to_string(),
            role: "assistant".to_string(),
            content: vec![ResponseContentPart::OutputText {
                text: "Prior answer.".to_string(),
                annotations: vec![],
                logprobs: None,
            }],
            status: Some("completed".to_string()),
            phase: None,
        }]),
        ..Default::default()
    };

    let payload = serialize_like_router(&req);
    let output_text = &payload["input"][0]["content"][0];

    assert_eq!(output_text["type"], json!("output_text"));
    assert_eq!(output_text["annotations"], json!([]));
}

#[test]
fn router_serialization_preserves_codex_additional_tools_and_agent_message() {
    let input = json!([
        {
            "type": "additional_tools",
            "id": "at_1",
            "role": "developer",
            "tools": [{
                "type": "function",
                "name": "exec_command",
                "parameters": {"type": "object"}
            }]
        },
        {
            "type": "agent_message",
            "id": "am_1",
            "author": "/root",
            "recipient": "/root/sub",
            "content": [
                {"type": "input_text", "text": "Header"},
                {"type": "encrypted_content", "encrypted_content": "gAAAAB-opaque"}
            ]
        }
    ]);
    let req: ResponsesRequest = serde_json::from_value(json!({
        "model": "gpt-5.4",
        "input": input
    }))
    .expect("Codex request parses");

    let payload = serialize_like_router(&req);
    assert_eq!(payload["input"], input);
}

#[tokio::test]
async fn openai_external_responses_enforces_resolved_deepseek_profile() {
    use std::sync::{Arc, Mutex};

    use async_trait::async_trait;
    use axum::{
        http::{HeaderMap, StatusCode},
        response::IntoResponse,
        routing::{any, post},
        Json, Router,
    };
    use smg_data_connector::{
        MemoryConversationItemStorage, MemoryConversationStorage, MemoryResponseStorage,
    };
    use smg_mcp::{BuiltinToolType, McpConfig, McpOrchestrator, McpServerConfig, McpTransport};

    use super::*;
    use crate::{
        openai::context::ResponsesComponents,
        openai_bridge::FormatRegistry,
        tenant::{TenantKey, TenantRequestMeta},
        test_support::{text_of, StubWorker},
        worker::{ExternalWorker, LoadHold, SelectWorkerRequest, WorkerSource, WorkerStats},
        RetryConfig,
    };

    #[derive(Debug)]
    struct CanonicalWorker {
        inner: Arc<dyn ExternalWorker>,
        canonical: &'static str,
    }
    impl ExternalWorker for CanonicalWorker {
        fn url(&self) -> &str {
            self.inner.url()
        }
        fn redacted_url(&self) -> &str {
            self.inner.redacted_url()
        }
        fn api_key(&self) -> Option<&String> {
            self.inner.api_key()
        }
        fn model_id(&self) -> &str {
            self.inner.model_id()
        }
        fn canonical_model_id(&self, _model: &str) -> Option<String> {
            Some(self.canonical.to_string())
        }
        fn is_healthy(&self) -> bool {
            self.inner.is_healthy()
        }
        fn provider_for_model(
            &self,
            model_id: &str,
        ) -> Option<&openai_protocol::worker::ProviderType> {
            self.inner.provider_for_model(model_id)
        }
        fn record_outcome(&self, status_code: u16) {
            self.inner.record_outcome(status_code);
        }
        fn http_client(&self) -> Arc<reqwest::Client> {
            self.inner.http_client()
        }
        fn hold_load(&self, headers: Option<&HeaderMap>) -> LoadHold {
            self.inner.hold_load(headers)
        }
    }

    #[derive(Debug)]
    struct One(Arc<dyn ExternalWorker>);
    #[async_trait]
    impl WorkerSource for One {
        async fn select(
            &self,
            _req: &SelectWorkerRequest<'_>,
        ) -> Result<Arc<dyn ExternalWorker>, Response> {
            Ok(Arc::clone(&self.0))
        }
        fn retry_config(&self, _model_id: &str) -> Option<RetryConfig> {
            None
        }
        fn stats(&self) -> WorkerStats {
            WorkerStats::default()
        }
        fn external_workers(&self) -> Vec<Arc<dyn ExternalWorker>> {
            vec![Arc::clone(&self.0)]
        }
    }

    let components = |orch: McpOrchestrator| {
        Arc::new(ResponsesComponents {
            mcp_orchestrator: Arc::new(orch),
            mcp_format_registry: FormatRegistry::new(),
            response_storage: Arc::new(MemoryResponseStorage::new()),
            conversation_storage: Arc::new(MemoryConversationStorage::new()),
            conversation_item_storage: Arc::new(MemoryConversationItemStorage::new()),
        })
    };
    let responses_components = components(
        McpOrchestrator::new(McpConfig::default())
            .await
            .expect("mcp"),
    );
    let provider_registry = ProviderRegistry::new();
    let workers: Arc<dyn WorkerSource> = Arc::new(One(Arc::new(CanonicalWorker {
        inner: StubWorker::at("http://127.0.0.1:1"),
        canonical: "glm-5.2",
    })));
    let deps = ResponsesRouterContext {
        workers: &workers,
        provider_registry: &provider_registry,
        responses_components: &responses_components,
    };
    let tenant = TenantRequestMeta::new(TenantKey::new("t"));
    for (extra, code, param) in [
        (
            json!({"service_tier": "fast"}),
            "invalid_value",
            "service_tier",
        ),
        (
            json!({"max_tool_calls": 0}),
            "integer_below_min_value",
            "max_tool_calls",
        ),
        (
            json!({"reasoning": {"effort": "ultra"}}),
            "invalid_value",
            "reasoning.effort",
        ),
    ] {
        let mut payload = json!({"model": "relay/deepseek-v4-pro", "input": "hi"});
        payload
            .as_object_mut()
            .expect("obj")
            .extend(extra.as_object().expect("obj").clone());
        let body: ResponsesRequest = serde_json::from_value(payload).expect("request");
        let resp = route_responses(&deps, None, &tenant, &body, "relay/deepseek-v4-pro").await;
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
        let err: serde_json::Value = serde_json::from_str(&text_of(resp).await).expect("json");
        assert_eq!(
            (&err["error"]["code"], &err["error"]["param"]),
            (&json!(code), &json!(param))
        );
    }

    #[expect(
        clippy::disallowed_methods,
        reason = "test stub servers live only for the duration of this test"
    )]
    async fn serve(app: Router) -> (String, tokio::task::JoinHandle<()>) {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind");
        let url = format!("http://{}", listener.local_addr().expect("addr"));
        let handle = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });
        (url, handle)
    }

    // Streamable MCP server exposing `lookup` so the tool loop executes a real call on round 1.
    let mcp_app = Router::new().route(
        "/mcp",
        post(|Json(msg): Json<serde_json::Value>| async move {
            let result = match msg["method"].as_str() {
                Some("initialize") => json!({
                    "protocolVersion": msg["params"]["protocolVersion"],
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": "lookup-server", "version": "1"}
                }),
                Some("tools/list") => json!({"tools": [{
                    "name": "lookup", "description": "lookup tool",
                    "inputSchema": {"type": "object", "properties": {}}
                }]}),
                Some("prompts/list") => json!({"prompts": []}),
                Some("resources/list") => json!({"resources": []}),
                Some("tools/call") => json!({"content": [{"type": "text", "text": "lookup-ok"}]}),
                _ => return StatusCode::ACCEPTED.into_response(),
            };
            Json(json!({"jsonrpc": "2.0", "id": msg["id"], "result": result})).into_response()
        }),
    );
    let (mcp_base, mcp_handle) = serve(mcp_app).await;
    let mcp_with_builtin = McpOrchestrator::new(McpConfig {
        servers: vec![McpServerConfig {
            name: "lookup-server".to_string(),
            transport: McpTransport::Streamable {
                url: format!("{mcp_base}/mcp"),
                token: None,
                headers: Default::default(),
            },
            proxy: None,
            required: true,
            tools: None,
            builtin_type: Some(BuiltinToolType::WebSearchPreview),
            builtin_tool_name: Some("lookup".to_string()),
            internal: false,
        }],
        ..Default::default()
    })
    .await
    .expect("required streamable MCP server");
    let ds_components = components(mcp_with_builtin);

    let sse = |kind: &str, data: serde_json::Value| format!("event: {kind}\ndata: {data}\n\n");
    let turn1_call = json!({
        "type": "function_call", "id": "fc_1", "call_id": "call_1",
        "name": "lookup", "arguments": "{}", "status": "completed",
    });
    let turn2_msg = json!({
        "type": "message", "id": "msg_2", "role": "assistant", "status": "completed",
        "content": [{"type": "output_text", "text": "done", "annotations": []}],
    });
    for stream in [false, true] {
        let (t1, t2) = if stream {
            let mut opened = turn1_call.clone();
            opened["arguments"] = json!("");
            let r1 = |status: &str, out: serde_json::Value| json!({"id": "resp_1", "object": "response", "created_at": 1, "model": "deepseek-v4-pro", "status": status, "output": out});
            let r2 = |status: &str, out: serde_json::Value| json!({"id": "resp_2", "object": "response", "created_at": 2, "model": "deepseek-v4-pro", "status": status, "output": out});
            (
                [
                    sse("response.created", json!({"type": "response.created", "sequence_number": 0, "response": r1("in_progress", json!([]))})),
                    sse("response.output_item.added", json!({"type": "response.output_item.added", "sequence_number": 1, "output_index": 0, "item": opened})),
                    sse("response.function_call_arguments.done", json!({"type": "response.function_call_arguments.done", "sequence_number": 2, "output_index": 0, "item_id": "fc_1", "arguments": "{}"})),
                    sse("response.output_item.done", json!({"type": "response.output_item.done", "sequence_number": 3, "output_index": 0, "item": turn1_call})),
                    sse("response.completed", json!({"type": "response.completed", "sequence_number": 4, "response": r1("completed", json!([turn1_call]))})),
                ]
                .concat(),
                [
                    sse("response.created", json!({"type": "response.created", "sequence_number": 0, "response": r2("in_progress", json!([]))})),
                    sse("response.output_item.done", json!({"type": "response.output_item.done", "sequence_number": 1, "output_index": 0, "item": turn2_msg})),
                    sse("response.completed", json!({"type": "response.completed", "sequence_number": 2, "response": r2("completed", json!([turn2_msg]))})),
                ]
                .concat(),
            )
        } else {
            (
                json!({"id": "resp_1", "object": "response", "created_at": 1, "model": "deepseek-v4-pro", "status": "completed", "output": [turn1_call]}).to_string(),
                json!({"id": "resp_2", "object": "response", "created_at": 2, "model": "deepseek-v4-pro", "status": "completed", "output": [turn2_msg]}).to_string(),
            )
        };
        let recorded = Arc::new(Mutex::new(Vec::<serde_json::Value>::new()));
        let recorded_cb = Arc::clone(&recorded);
        let app = Router::new().fallback(any(move |Json(payload): Json<serde_json::Value>| {
            let recorded = Arc::clone(&recorded_cb);
            let (t1, t2) = (t1.clone(), t2.clone());
            async move {
                let round = {
                    let mut guard = recorded.lock().expect("recorded");
                    guard.push(payload);
                    guard.len()
                };
                (StatusCode::OK, if round == 1 { t1 } else { t2 }).into_response()
            }
        }));
        let (url, handle) = serve(app).await;
        let ds_workers: Arc<dyn WorkerSource> = Arc::new(One(Arc::new(CanonicalWorker {
            inner: StubWorker::at(&url),
            canonical: "deepseek-v4-pro",
        })));
        let ds_deps = ResponsesRouterContext {
            workers: &ds_workers,
            provider_registry: &provider_registry,
            responses_components: &ds_components,
        };
        let body: ResponsesRequest = serde_json::from_value(json!({
            "model": "relay/deepseek-v4-pro", "input": "hi", "stream": stream,
            "service_tier": "fast", "max_tool_calls": 0, "reasoning": {"effort": "ultra"},
            "tools": [{"type": "web_search_preview"}],
        }))
        .expect("deepseek request");
        let resp = route_responses(&ds_deps, None, &tenant, &body, "relay/deepseek-v4-pro").await;
        assert_eq!(resp.status(), StatusCode::OK, "stream={stream}");
        let text = text_of(resp).await;
        handle.abort();
        assert!(!text.contains("max_tool_calls"), "stream={stream}: {text}");
        let calls = recorded.lock().expect("recorded");
        assert_eq!(calls.len(), 2, "stream={stream} must reach round 2");
        assert!(calls[0].get("max_tool_calls").is_none() && calls[0].get("service_tier").is_none());
        assert_eq!(calls[0]["reasoning"]["effort"], "max");
        let round2 = calls[1].to_string();
        assert!(
            round2.contains("lookup-ok") && !round2.contains("TOOL_NOT_FOUND"),
            "stream={stream} round 2 must carry successful MCP tool output: {round2}"
        );
    }
    mcp_handle.abort();

    // Directly served startup alias keeps DeepSeek; directly served vendor model shadowing a
    // startup DeepSeek alias enforces its own vendor profile; opaque card alias stays Generic.
    const DIRECT_FAST: &str = "ext-resp-direct/fast";
    const SHADOW_GLM: &str = "ext-resp-shadow/glm-5.2";
    ProviderProfile::register_model_aliases([
        (DIRECT_FAST, "ext-resp-direct/deepseek-v4-pro"),
        (SHADOW_GLM, "ext-resp-shadow/deepseek-v4-pro"),
    ]);
    let seen_direct = Arc::new(Mutex::new(Vec::<serde_json::Value>::new()));
    let seen_cb = Arc::clone(&seen_direct);
    let ok_app = Router::new().fallback(any(move |Json(payload): Json<serde_json::Value>| {
        let seen = Arc::clone(&seen_cb);
        async move {
            seen.lock().expect("seen").push(payload);
            (
                StatusCode::OK,
                Json(json!({
                    "id": "resp_ok", "object": "response", "created_at": 1,
                    "model": DIRECT_FAST, "status": "completed", "output": [],
                })),
            )
        }
    }));
    let (ok_url, ok_handle) = serve(ok_app).await;
    for (req_model, served, expect_ok) in [
        (DIRECT_FAST, DIRECT_FAST, true),
        (SHADOW_GLM, SHADOW_GLM, false),
        (DIRECT_FAST, "opaque", false),
    ] {
        let w: Arc<dyn WorkerSource> = Arc::new(One(Arc::new(CanonicalWorker {
            inner: StubWorker::at(&ok_url),
            canonical: served,
        })));
        let d = ResponsesRouterContext {
            workers: &w,
            provider_registry: &provider_registry,
            responses_components: &responses_components,
        };
        let body: ResponsesRequest = serde_json::from_value(json!({
            "model": req_model, "input": "hi", "service_tier": "fast", "max_tool_calls": 0,
            "reasoning": {"effort": "ultra"}, "top_logprobs": 2,
        }))
        .expect("req");
        let resp = route_responses(&d, None, &tenant, &body, req_model).await;
        if expect_ok {
            assert_eq!(resp.status(), StatusCode::OK, "{req_model} -> {served}");
        } else {
            assert_eq!(
                resp.status(),
                StatusCode::BAD_REQUEST,
                "{req_model} -> {served}"
            );
        }
    }
    ok_handle.abort();
    let seen = seen_direct.lock().expect("seen");
    assert_eq!(seen.len(), 1);
    assert!(seen[0].get("service_tier").is_none() && seen[0].get("max_tool_calls").is_none());
    assert_eq!(seen[0]["reasoning"]["effort"], "max");
    assert_eq!(seen[0]["include"], json!(["message.output_text.logprobs"]));
}
