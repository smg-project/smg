//! Integration tests for Responses MCP tool-loop provider propagation and
//! post-start model binding swaps.

use std::{
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc,
    },
    time::Duration,
};

use axum::{
    body::{to_bytes, Body},
    http::{
        header::{CONTENT_LENGTH, HOST, TRANSFER_ENCODING},
        Request, StatusCode,
    },
    response::Response,
    routing::any,
    Router,
};
use llm_tokenizer::{traits::Tokenizer, TokenizerRegistry};
use openai_protocol::{
    model_card::ModelCard, profile::ProviderProfile, responses::ResponsesRequest,
    worker::HealthCheckConfig,
};
use serde_json::{json, Value};
use smg::{
    config::{RouterConfig, RoutingMode},
    middleware::TenantRequestMeta,
    routers::{grpc::backend_client::BasicWorkerBuilder, RouterFactory},
    tenant::TenantKey,
};
use smg_data_connector::ResponseId;
use smg_test_harness::{mock_mcp_server::MockMCPServer, scripted_tokenizer::ScriptedTokenizer};
use smg_worker::identity::basic::{ConnectionMode, RuntimeType, Worker, WorkerType};
use tokio::{net::TcpListener, task::AbortHandle, time::timeout};

use crate::{common, scripted_worker::ScriptedWorker};

const TOOL_CALL: &str = r#"<tool_call>{"name":"brave_web_search","arguments":{"query":"Rust release notes"}}</tool_call>"#;

struct GuardedTasks(Vec<AbortHandle>);
impl Drop for GuardedTasks {
    fn drop(&mut self) {
        for handle in &self.0 {
            handle.abort();
        }
    }
}

/// Forward MCP HTTP traffic to `upstream_url`, invoking `on_tool_call` right
/// after a `tools/call` succeeds and before returning the tool result to the
/// gateway so the registry swap is deterministic between turn 1 and turn 2.
#[expect(
    clippy::unwrap_used,
    clippy::disallowed_methods,
    reason = "test proxy: background task is aborted when the test drops GuardedTasks"
)]
async fn start_mcp_swap_proxy(
    upstream_url: String,
    on_tool_call: Arc<dyn Fn() + Send + Sync>,
) -> (String, AbortHandle) {
    let client = reqwest::Client::new();
    let swapped = Arc::new(AtomicBool::new(false));
    let app = Router::new().fallback(any(move |req: Request<Body>| {
        let client = client.clone();
        let upstream_url = upstream_url.clone();
        let on_tool_call = Arc::clone(&on_tool_call);
        let swapped = Arc::clone(&swapped);
        async move {
            let (parts, body) = req.into_parts();
            let body_bytes = to_bytes(body, 1 << 20).await.unwrap();
            let is_tool_call =
                std::str::from_utf8(&body_bytes).is_ok_and(|text| text.contains("\"tools/call\""));
            let mut outbound = client.request(parts.method, &upstream_url);
            for (name, value) in &parts.headers {
                if name != HOST && name != CONTENT_LENGTH {
                    outbound = outbound.header(name, value);
                }
            }
            let resp = outbound.body(body_bytes).send().await.unwrap();
            let status = resp.status();
            let resp_headers = resp.headers().clone();
            let resp_bytes = resp.bytes().await.unwrap();
            if is_tool_call && !swapped.swap(true, Ordering::SeqCst) {
                on_tool_call();
            }
            let mut builder = Response::builder().status(status);
            for (name, value) in &resp_headers {
                if name != TRANSFER_ENCODING && name != CONTENT_LENGTH {
                    builder = builder.header(name, value);
                }
            }
            builder.body(Body::from(resp_bytes)).unwrap()
        }
    }));
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}/mcp", listener.local_addr().unwrap());
    let handle = tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    })
    .abort_handle();
    (url, handle)
}

#[expect(
    clippy::disallowed_methods,
    reason = "integration test: spawned fixtures are aborted on drop"
)]
#[tokio::test]
async fn streamed_mcp_tool_loop_model_swap_emits_and_persists_failed_response_with_calls_and_usage()
{
    const SLOT: &str = "mcp-stream-swap-test/slot";
    const REPLACEMENT: &str = "mcp-stream-swap-test/deepseek-v4-pro";

    let mut tasks = GuardedTasks(Vec::new());
    let mcp_server = MockMCPServer::start().await.unwrap();

    // Worker A serves `SLOT` on turn 1 and emits a `brave_web_search` call.
    let worker_a_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let worker_a_port = worker_a_listener.local_addr().unwrap().port();
    let worker_a_server = ScriptedWorker {
        output_tokens: 2,
        finish_reasons: vec!["tool_calls"],
        generation: Default::default(),
        requests: Default::default(),
    };
    let worker_a_requests = worker_a_server.requests.clone();
    tasks
        .0
        .push(tokio::spawn(worker_a_server.serve(worker_a_listener)).abort_handle());

    // Worker B serves `REPLACEMENT` aliasing `SLOT`; turn 2 must refuse to
    // dispatch here once the binding swaps mid-loop.
    let worker_b_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let worker_b_port = worker_b_listener.local_addr().unwrap().port();
    let worker_b_server = ScriptedWorker {
        output_tokens: 2,
        finish_reasons: vec!["stop"],
        generation: Default::default(),
        requests: Default::default(),
    };
    let worker_b_requests = worker_b_server.requests.clone();
    tasks
        .0
        .push(tokio::spawn(worker_b_server.serve(worker_b_listener)).abort_handle());

    let mut config = RouterConfig::builder()
        .mode(RoutingMode::Regular {
            worker_urls: vec![],
        })
        .grpc_connection()
        .random_policy()
        .host("127.0.0.1")
        .port(0)
        .max_payload_size(1024 * 1024)
        .build_unchecked();
    config.health_check.disable_health_check = true;
    config.tool_call_parser = Some("qwen3".into());

    let tokenizers = Arc::new(TokenizerRegistry::new());
    let scripted = ScriptedTokenizer::from_chunks(vec![TOOL_CALL.to_string()])
        .with_final_answer(1, "Should not run on swapped model.");
    let tok_slot: Arc<dyn Tokenizer> = Arc::new(scripted);
    tokenizers
        .load("tok-slot", SLOT, "test", || async move { Ok(tok_slot) })
        .await
        .unwrap();
    let tok_replacement: Arc<dyn Tokenizer> = Arc::new(ScriptedTokenizer::new("unused"));
    tokenizers
        .load("tok-replacement", REPLACEMENT, "test", || async move {
            Ok(tok_replacement)
        })
        .await
        .unwrap();

    let context = common::create_test_context_with_tokenizer_registry(config, tokenizers).await;
    let worker_a_url = format!("grpc://127.0.0.1:{worker_a_port}");
    let worker_a: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new(worker_a_url.clone())
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Grpc)
            .runtime_type(RuntimeType::TokenSpeed)
            .model(ModelCard::new(SLOT))
            .health_config(HealthCheckConfig {
                disable_health_check: true,
                ..Default::default()
            })
            .build(),
    );
    let worker_b: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new(format!("grpc://127.0.0.1:{worker_b_port}"))
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Grpc)
            .runtime_type(RuntimeType::TokenSpeed)
            .model(ModelCard::new(REPLACEMENT).with_alias(SLOT))
            .health_config(HealthCheckConfig {
                disable_health_check: true,
                ..Default::default()
            })
            .build(),
    );
    context.worker_registry.register(worker_a).unwrap();

    // Swap `SLOT` -> `REPLACEMENT` right after turn 1's MCP tool executes.
    let swap_registry = context.worker_registry.clone();
    let swap_url = worker_a_url.clone();
    let (proxy_url, proxy_handle) = start_mcp_swap_proxy(
        mcp_server.url(),
        Arc::new(move || {
            let _ = swap_registry.remove_by_url(&swap_url);
            swap_registry
                .register(Arc::clone(&worker_b))
                .expect("register replacement worker");
        }),
    )
    .await;
    tasks.0.push(proxy_handle);

    let hosted: smg_mcp::McpServerConfig = serde_json::from_value(json!({
        "name": "brave",
        "protocol": "streamable",
        "url": proxy_url,
        "builtin_type": "web_search_preview",
        "builtin_tool_name": "brave_web_search"
    }))
    .unwrap();
    context
        .mcp_orchestrator
        .get()
        .unwrap()
        .connect_static_server(&hosted)
        .await
        .unwrap();
    context
        .mcp_format_registry
        .populate_from_server_config(&hosted);

    let router = RouterFactory::create_router(&context).await.unwrap();
    let tenant = TenantRequestMeta::new(TenantKey::new("test-tenant"));
    let request: ResponsesRequest = serde_json::from_value(json!({
        "model": SLOT,
        "stream": true,
        "store": true,
        "max_output_tokens": 16,
        "input": [
            {
                "type": "additional_tools",
                "role": "developer",
                "tools": [
                    { "type": "web_search_preview", "search_context_size": "low" }
                ]
            },
            {
                "type": "message",
                "role": "user",
                "content": [{ "type": "input_text", "text": "What is new in Rust?" }]
            }
        ]
    }))
    .unwrap();

    let (status, bytes) = timeout(Duration::from_secs(30), async {
        let response = router.route_responses(None, &tenant, request, SLOT).await;
        let status = response.status();
        (
            status,
            to_bytes(response.into_body(), 1024 * 1024).await.unwrap(),
        )
    })
    .await
    .expect("streamed tool loop finishes after turn-2 binding swap");

    assert_eq!(
        status,
        StatusCode::OK,
        "{}",
        String::from_utf8_lossy(&bytes)
    );
    assert_eq!(
        mcp_server.call_count(),
        1,
        "turn 1 must execute the MCP tool"
    );
    assert_eq!(
        worker_a_requests.lock().unwrap().len(),
        1,
        "worker A serves turn 1"
    );
    assert!(
        worker_b_requests.lock().unwrap().is_empty(),
        "turn 2 must never dispatch to the replacement worker after binding swap"
    );

    let sse_text = std::str::from_utf8(&bytes).unwrap();
    let events: Vec<Value> = sse_text
        .lines()
        .filter_map(|line| line.strip_prefix("data: "))
        .map(|data| serde_json::from_str(data).expect("valid SSE JSON"))
        .collect();
    let terminal = events.last().expect("terminal SSE event");
    assert_eq!(
        terminal["type"], "response.failed",
        "post-start binding swap must emit response.failed, got: {events:?}"
    );
    let failed = &terminal["response"];
    assert_eq!(failed["status"], "failed", "{failed}");
    assert_eq!(failed["error"]["code"], "model_binding_changed", "{failed}");
    let failed_output = failed["output"].as_array().expect("output array");
    assert!(
        failed_output
            .iter()
            .any(|item| item["type"] == "web_search_call" && item["status"] == "completed"),
        "terminal response.failed must retain completed turn-1 tool call: {failed}"
    );
    assert!(
        failed["usage"]["total_tokens"].as_u64().unwrap_or(0) > 0,
        "terminal response.failed must retain turn-1 usage: {failed}"
    );

    let response_id = failed["id"].as_str().expect("response id");
    let stored = context
        .response_storage
        .get_response(&ResponseId::from(response_id))
        .await
        .unwrap()
        .expect("failed response must be persisted")
        .raw_response;
    assert_eq!(stored["status"], "failed", "{stored}");
    assert_eq!(stored["error"]["code"], "model_binding_changed", "{stored}");
    let stored_output = stored["output"].as_array().expect("stored output array");
    assert!(
        stored_output
            .iter()
            .any(|item| item["type"] == "web_search_call" && item["status"] == "completed"),
        "stored failed response must retain completed turn-1 tool call: {stored}"
    );
    assert_eq!(
        stored["usage"]["total_tokens"], failed["usage"]["total_tokens"],
        "stored failed response must retain turn-1 usage: {stored}"
    );
}

#[expect(
    clippy::disallowed_methods,
    reason = "integration test: spawned fixtures are aborted on drop"
)]
#[tokio::test]
async fn non_streaming_mcp_tool_loop_model_swap_persists_failed_response_with_calls_and_usage() {
    const SLOT: &str = "mcp-nonstream-swap-test/slot";
    const REPLACEMENT: &str = "mcp-nonstream-swap-test/deepseek-v4-pro";

    let mut tasks = GuardedTasks(Vec::new());
    let mcp_server = MockMCPServer::start().await.unwrap();

    // Worker A serves `SLOT` on turn 1 and emits a `brave_web_search` call.
    let worker_a_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let worker_a_port = worker_a_listener.local_addr().unwrap().port();
    let worker_a_server = ScriptedWorker {
        output_tokens: 2,
        finish_reasons: vec!["tool_calls"],
        generation: Default::default(),
        requests: Default::default(),
    };
    let worker_a_requests = worker_a_server.requests.clone();
    tasks
        .0
        .push(tokio::spawn(worker_a_server.serve(worker_a_listener)).abort_handle());

    // Worker B serves `REPLACEMENT` aliasing `SLOT`; turn 2 must refuse to
    // dispatch here once the binding swaps mid-loop.
    let worker_b_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let worker_b_port = worker_b_listener.local_addr().unwrap().port();
    let worker_b_server = ScriptedWorker {
        output_tokens: 2,
        finish_reasons: vec!["stop"],
        generation: Default::default(),
        requests: Default::default(),
    };
    let worker_b_requests = worker_b_server.requests.clone();
    tasks
        .0
        .push(tokio::spawn(worker_b_server.serve(worker_b_listener)).abort_handle());

    let mut config = RouterConfig::builder()
        .mode(RoutingMode::Regular {
            worker_urls: vec![],
        })
        .grpc_connection()
        .random_policy()
        .host("127.0.0.1")
        .port(0)
        .max_payload_size(1024 * 1024)
        .build_unchecked();
    config.health_check.disable_health_check = true;
    config.tool_call_parser = Some("qwen3".into());

    let tokenizers = Arc::new(TokenizerRegistry::new());
    let scripted = ScriptedTokenizer::from_chunks(vec![TOOL_CALL.to_string()])
        .with_final_answer(1, "Should not run on swapped model.");
    let tok_slot: Arc<dyn Tokenizer> = Arc::new(scripted);
    tokenizers
        .load("tok-nonstream-slot", SLOT, "test", || async move {
            Ok(tok_slot)
        })
        .await
        .unwrap();
    let tok_replacement: Arc<dyn Tokenizer> = Arc::new(ScriptedTokenizer::new("unused"));
    tokenizers
        .load(
            "tok-nonstream-replacement",
            REPLACEMENT,
            "test",
            || async move { Ok(tok_replacement) },
        )
        .await
        .unwrap();

    let context = common::create_test_context_with_tokenizer_registry(config, tokenizers).await;
    let worker_a_url = format!("grpc://127.0.0.1:{worker_a_port}");
    let worker_a: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new(worker_a_url.clone())
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Grpc)
            .runtime_type(RuntimeType::TokenSpeed)
            .model(ModelCard::new(SLOT))
            .health_config(HealthCheckConfig {
                disable_health_check: true,
                ..Default::default()
            })
            .build(),
    );
    let worker_b: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new(format!("grpc://127.0.0.1:{worker_b_port}"))
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Grpc)
            .runtime_type(RuntimeType::TokenSpeed)
            .model(ModelCard::new(REPLACEMENT).with_alias(SLOT))
            .health_config(HealthCheckConfig {
                disable_health_check: true,
                ..Default::default()
            })
            .build(),
    );
    context.worker_registry.register(worker_a).unwrap();

    // Swap `SLOT` -> `REPLACEMENT` right after turn 1's MCP tool executes.
    let swap_registry = context.worker_registry.clone();
    let swap_url = worker_a_url.clone();
    let (proxy_url, proxy_handle) = start_mcp_swap_proxy(
        mcp_server.url(),
        Arc::new(move || {
            let _ = swap_registry.remove_by_url(&swap_url);
            swap_registry
                .register(Arc::clone(&worker_b))
                .expect("register replacement worker");
        }),
    )
    .await;
    tasks.0.push(proxy_handle);

    let hosted: smg_mcp::McpServerConfig = serde_json::from_value(json!({
        "name": "brave",
        "protocol": "streamable",
        "url": proxy_url,
        "builtin_type": "web_search_preview",
        "builtin_tool_name": "brave_web_search"
    }))
    .unwrap();
    context
        .mcp_orchestrator
        .get()
        .unwrap()
        .connect_static_server(&hosted)
        .await
        .unwrap();
    context
        .mcp_format_registry
        .populate_from_server_config(&hosted);

    let router = RouterFactory::create_router(&context).await.unwrap();
    let tenant = TenantRequestMeta::new(TenantKey::new("test-tenant"));
    let request: ResponsesRequest = serde_json::from_value(json!({
        "model": SLOT,
        "stream": false,
        "store": true,
        "max_output_tokens": 16,
        "input": [
            {
                "type": "additional_tools",
                "role": "developer",
                "tools": [
                    { "type": "web_search_preview", "search_context_size": "low" }
                ]
            },
            {
                "type": "message",
                "role": "user",
                "content": [{ "type": "input_text", "text": "What is new in Rust?" }]
            }
        ]
    }))
    .unwrap();

    let (status, bytes) = timeout(Duration::from_secs(30), async {
        let response = router.route_responses(None, &tenant, request, SLOT).await;
        let status = response.status();
        (
            status,
            to_bytes(response.into_body(), 1024 * 1024).await.unwrap(),
        )
    })
    .await
    .expect("non-streaming tool loop finishes after turn-2 binding swap");

    assert_eq!(
        status,
        StatusCode::OK,
        "{}",
        String::from_utf8_lossy(&bytes)
    );
    assert_eq!(mcp_server.call_count(), 1, "turn 1 must execute MCP tool");
    assert_eq!(worker_a_requests.lock().unwrap().len(), 1);
    assert!(
        worker_b_requests.lock().unwrap().is_empty(),
        "turn 2 must never dispatch to the replacement worker after binding swap"
    );

    let failed: Value = serde_json::from_slice(&bytes).expect("valid JSON response");
    assert_eq!(failed["status"], "failed", "{failed}");
    assert_eq!(failed["error"]["code"], "model_binding_changed", "{failed}");
    let failed_output = failed["output"].as_array().expect("output array");
    assert!(
        failed_output
            .iter()
            .any(|item| item["type"] == "web_search_call" && item["status"] == "completed"),
        "non-streaming failed response must retain completed turn-1 tool call: {failed}"
    );
    assert!(
        failed["usage"]["total_tokens"].as_u64().unwrap_or(0) > 0,
        "non-streaming failed response must retain turn-1 usage: {failed}"
    );

    let response_id = failed["id"].as_str().expect("response id");
    let stored = context
        .response_storage
        .get_response(&ResponseId::from(response_id))
        .await
        .unwrap()
        .expect("non-streaming failed response must be persisted")
        .raw_response;
    assert_eq!(stored["status"], "failed", "{stored}");
    assert_eq!(stored["error"]["code"], "model_binding_changed", "{stored}");
    let stored_output = stored["output"].as_array().expect("stored output array");
    assert!(
        stored_output
            .iter()
            .any(|item| item["type"] == "web_search_call" && item["status"] == "completed"),
        "stored non-streaming failed response must retain completed turn-1 tool call: {stored}"
    );
    assert_eq!(
        stored["usage"]["total_tokens"], failed["usage"]["total_tokens"],
        "stored non-streaming failed response must retain turn-1 usage: {stored}"
    );
}

#[expect(
    clippy::disallowed_methods,
    reason = "integration test: spawned fixtures are aborted on drop"
)]
#[tokio::test]
async fn mcp_tool_loop_uses_resolved_deepseek_profile_for_tool_history_validation() {
    const SLOT: &str = "mcp-ds-history-test/slot";
    // `for_model(SLOT)` reads SLOT's own alias (Z.ai, no pairing check);
    // `for_resolved_model(SLOT, SLOT)` reads the preserved DeepSeek contract
    // so dropping `ctx.resolved_provider` at either MCP conversion call site
    // lets the orphan `function_call_output` reach the worker and fails.
    ProviderProfile::register_model_aliases([
        ("mcp-ds-history-test/deepseek-v4-pro", SLOT),
        (SLOT, "mcp-ds-history-test/glm-5.3"),
    ]);
    assert_eq!(ProviderProfile::for_model(SLOT), ProviderProfile::Zai);
    assert_eq!(
        ProviderProfile::for_resolved_model(SLOT, SLOT),
        ProviderProfile::DeepSeek
    );

    let mut tasks = GuardedTasks(Vec::new());
    let mcp_server = MockMCPServer::start().await.unwrap();

    let worker_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let worker_port = worker_listener.local_addr().unwrap().port();
    let worker_server = ScriptedWorker {
        output_tokens: 2,
        finish_reasons: vec!["stop"],
        generation: Default::default(),
        requests: Default::default(),
    };
    let worker_requests = worker_server.requests.clone();
    tasks
        .0
        .push(tokio::spawn(worker_server.serve(worker_listener)).abort_handle());

    let mut config = RouterConfig::builder()
        .mode(RoutingMode::Regular {
            worker_urls: vec![],
        })
        .grpc_connection()
        .random_policy()
        .host("127.0.0.1")
        .port(0)
        .max_payload_size(1024 * 1024)
        .build_unchecked();
    config.health_check.disable_health_check = true;
    config.tool_call_parser = Some("qwen3".into());

    let tokenizers = Arc::new(TokenizerRegistry::new());
    let tok: Arc<dyn Tokenizer> = Arc::new(ScriptedTokenizer::new("unused"));
    tokenizers
        .load("tok-slot", SLOT, "test", || async move { Ok(tok) })
        .await
        .unwrap();
    let context = common::create_test_context_with_tokenizer_registry(config, tokenizers).await;
    context
        .worker_registry
        .register(Arc::new(
            BasicWorkerBuilder::new(format!("grpc://127.0.0.1:{worker_port}"))
                .worker_type(WorkerType::Regular)
                .connection_mode(ConnectionMode::Grpc)
                .runtime_type(RuntimeType::TokenSpeed)
                .model(ModelCard::new(SLOT))
                .health_config(HealthCheckConfig {
                    disable_health_check: true,
                    ..Default::default()
                })
                .build(),
        ))
        .unwrap();

    let hosted: smg_mcp::McpServerConfig = serde_json::from_value(json!({
        "name": "brave",
        "protocol": "streamable",
        "url": mcp_server.url(),
        "builtin_type": "web_search_preview",
        "builtin_tool_name": "brave_web_search"
    }))
    .unwrap();
    context
        .mcp_orchestrator
        .get()
        .unwrap()
        .connect_static_server(&hosted)
        .await
        .unwrap();
    context
        .mcp_format_registry
        .populate_from_server_config(&hosted);

    let router = RouterFactory::create_router(&context).await.unwrap();
    let tenant = TenantRequestMeta::new(TenantKey::new("test-tenant"));

    for stream in [false, true] {
        let request: ResponsesRequest = serde_json::from_value(json!({
            "model": SLOT,
            "stream": stream,
            "store": false,
            "input": [
                {
                    "type": "additional_tools",
                    "role": "developer",
                    "tools": [
                        { "type": "web_search_preview", "search_context_size": "low" }
                    ]
                },
                { "type": "message", "role": "user", "content": "hi" },
                { "type": "function_call_output", "call_id": "call_orphan_mcp", "output": "ok" }
            ]
        }))
        .unwrap();
        let response = router.route_responses(None, &tenant, request, SLOT).await;
        assert_eq!(
            response.status(),
            StatusCode::BAD_REQUEST,
            "stream={stream}: MCP tool loop must reject orphan function_call_output under resolved DeepSeek profile"
        );
        let bytes = to_bytes(response.into_body(), 1 << 20).await.unwrap();
        let err: Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(err["error"]["code"], "convert_request_failed", "{err}");
    }
    assert!(
        worker_requests.lock().unwrap().is_empty(),
        "rejected MCP requests must never dispatch to worker"
    );
}
