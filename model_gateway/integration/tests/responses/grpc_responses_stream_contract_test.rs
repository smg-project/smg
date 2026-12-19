//! Exercise both regular Responses streaming entry points through a real gRPC
//! worker connection. Responses streams end with a JSON terminal event, rather
//! than the Chat Completions `[DONE]` sentinel.

use std::{error::Error, sync::Arc, time::Duration};

use axum::{body::to_bytes, http::StatusCode};
use llm_tokenizer::{traits::Tokenizer, MockTokenizer, TokenizerRegistry};
use openai_protocol::{
    model_card::ModelCard, responses::ResponsesRequest, worker::HealthCheckConfig,
};
use serde_json::{json, Value};
use smg::{
    config::{RouterConfig, RoutingMode},
    middleware::TenantRequestMeta,
    routers::{grpc::backend_client::BasicWorkerBuilder, RouterFactory},
    tenant::{RouteRequestMeta, TenantKey},
};
use smg_test_harness::{
    mock_worker::{HealthStatus, MockWorker, MockWorkerConfig, WorkerType as MockWorkerType},
    scripted_tokenizer,
};
use smg_worker::identity::basic::{ConnectionMode, RuntimeType, WorkerType};
use tokio::{net::TcpListener, time::timeout};

use crate::{common, scripted_worker};

const MODEL: &str = "responses-stream-contract-model";

async fn responses_result_with_output(
    tools: Value,
    output: Option<&str>,
    max_tool_calls: Option<u32>,
    expected_status: &str,
    stream: bool,
) -> (Value, Vec<Value>) {
    responses_result_with_final_answer(tools, output, max_tool_calls, expected_status, stream, None)
        .await
}

async fn responses_result_with_final_answer(
    tools: Value,
    output: Option<&str>,
    max_tool_calls: Option<u32>,
    expected_status: &str,
    stream: bool,
    final_answer_after: Option<usize>,
) -> (Value, Vec<Value>) {
    responses_result_with_finishes(
        tools,
        output,
        max_tool_calls,
        expected_status,
        stream,
        final_answer_after.map(|limit| (limit, "Final answer after tools")),
        vec!["stop"],
    )
    .await
}

async fn responses_result_with_finishes(
    tools: Value,
    output: Option<&str>,
    max_tool_calls: Option<u32>,
    expected_status: &str,
    stream: bool,
    final_answer_after: Option<(usize, &str)>,
    finish_reasons: Vec<&'static str>,
) -> (Value, Vec<Value>) {
    responses_result_for_input(
        json!("Hello"),
        tools,
        output,
        max_tool_calls,
        expected_status,
        stream,
        final_answer_after,
        finish_reasons,
    )
    .await
}

/// The same case under an `input` of its own: a request may declare tools inside an input item.
#[expect(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::disallowed_methods,
    reason = "test helper: failures should panic; the in-process worker is aborted after the request"
)]
#[expect(
    clippy::too_many_arguments,
    reason = "one case: its script, its request and its reader"
)]
async fn responses_result_for_input(
    input: Value,
    tools: Value,
    output: Option<&str>,
    max_tool_calls: Option<u32>,
    expected_status: &str,
    stream: bool,
    final_answer_after: Option<(usize, &str)>,
    finish_reasons: Vec<&'static str>,
) -> (Value, Vec<Value>) {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    let output_chunks = output.map(|text| {
        text.split_inclusive("</tool_call>")
            .map(str::to_string)
            .collect::<Vec<_>>()
    });
    let output_tokens = output_chunks.as_ref().map_or(2, |chunks| {
        u32::try_from(chunks.len() + 1).expect("scripted output fits in the worker token count")
    });
    let server = tokio::spawn(
        scripted_worker::ScriptedWorker {
            output_tokens,
            finish_reasons,
            generation: Default::default(),
            requests: Default::default(),
        }
        .serve(listener),
    );
    let worker = Arc::new(
        BasicWorkerBuilder::new(format!("grpc://127.0.0.1:{port}"))
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Grpc)
            .runtime_type(RuntimeType::TokenSpeed)
            .model(ModelCard::new(MODEL))
            .health_config(HealthCheckConfig {
                disable_health_check: true,
                ..Default::default()
            })
            .build(),
    );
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
    let tokenizers = Arc::new(TokenizerRegistry::new());
    if output.is_some() {
        config.tool_call_parser = Some("qwen3".into());
    }
    let tokenizer: Arc<dyn Tokenizer> = match output_chunks {
        Some(chunks) => {
            let mut tokenizer = if chunks.len() == 1 {
                scripted_tokenizer::ScriptedTokenizer::new(&chunks.concat())
            } else {
                scripted_tokenizer::ScriptedTokenizer::from_chunks(chunks)
            };
            if let Some((limit, answer)) = final_answer_after {
                tokenizer = tokenizer.with_final_answer(limit, answer);
            }
            Arc::new(tokenizer)
        }
        None => Arc::new(MockTokenizer::new()),
    };
    tokenizers
        .load(
            "tokenizer-id",
            MODEL,
            "test",
            || async move { Ok(tokenizer) },
        )
        .await
        .unwrap();
    let context = common::create_test_context_with_tokenizer_registry(config, tokenizers).await;
    context.worker_registry.register(worker).unwrap();
    let router = RouterFactory::create_router(&context).await.unwrap();
    let tenant = TenantRequestMeta::new(TenantKey::new("test-tenant"));
    // Every path persists its final object, the regular MCP stream included
    // (its final object is read before the terminal event): exercise real
    // storage on all of them, so a stored status that disagrees with the wire
    // (a failed tool loop stored as completed) is caught here.
    let request = serde_json::from_value(json!({
        "model": MODEL, "input": input, "stream": stream, "store": true,
        "max_output_tokens": 16, "tools": tools, "max_tool_calls": max_tool_calls,
    }))
    .unwrap();
    let (status, content_type, bytes) = timeout(Duration::from_secs(30), async {
        let response = router.route_responses(None, &tenant, request, MODEL).await;
        let status = response.status();
        let content_type = response.headers().get("content-type").cloned();
        assert!(!response.headers().contains_key("x-smg-parser"));
        let bytes = to_bytes(response.into_body(), 1024 * 1024).await.unwrap();
        (status, content_type, bytes)
    })
    .await
    .expect("Responses stream should terminate");
    server.abort();
    if expected_status == "http_error" {
        assert_eq!(status, StatusCode::INTERNAL_SERVER_ERROR);
        let error: Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(error["error"]["code"], "worker_stream_failed");
        return (error, vec![]);
    }
    if expected_status == "failed_dependency" {
        assert_eq!(status, StatusCode::FAILED_DEPENDENCY);
        return (serde_json::from_slice(&bytes).unwrap(), vec![]);
    }
    assert_eq!(
        status,
        StatusCode::OK,
        "{}",
        String::from_utf8_lossy(&bytes)
    );
    if !stream {
        let response: Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(response["status"], expected_status, "{response}");
        let saved = context
            .response_storage
            .get_response(&smg_data_connector::ResponseId::from(
                response["id"].as_str().unwrap(),
            ))
            .await
            .unwrap()
            .expect("response must be persisted");
        assert_eq!(saved.raw_response["status"], response["status"]);
        assert_eq!(
            saved.raw_response["error"], response["error"],
            "persisted error must match the wire response"
        );
        return (response, vec![]);
    }
    assert_eq!(
        content_type
            .unwrap()
            .to_str()
            .unwrap()
            .split(';')
            .next()
            .unwrap(),
        "text/event-stream"
    );
    let body = std::str::from_utf8(&bytes).unwrap();
    let events: Vec<Value> = body
        .lines()
        .filter_map(|line| line.strip_prefix("data: "))
        .map(|data| serde_json::from_str(data).expect("every Responses SSE payload must be JSON"))
        .collect();
    assert_eq!(events.first().unwrap()["type"], "response.created");
    assert_eq!(
        events.last().unwrap()["type"],
        format!("response.{expected_status}")
    );
    assert_eq!(
        events.last().unwrap()["response"]["status"],
        expected_status
    );
    assert_eq!(
        events
            .iter()
            .filter(|e| matches!(
                e["type"].as_str(),
                Some("response.completed" | "response.incomplete" | "response.failed")
            ))
            .count(),
        1
    );
    assert!(events
        .windows(2)
        .all(|pair| pair[0]["sequence_number"].as_u64().unwrap()
            < pair[1]["sequence_number"].as_u64().unwrap()));
    let response = events.last().unwrap()["response"].clone();
    let saved = context
        .response_storage
        .get_response(&smg_data_connector::ResponseId::from(
            response["id"].as_str().unwrap(),
        ))
        .await
        .unwrap()
        .expect("response must be persisted");
    assert_eq!(saved.raw_response["status"], response["status"]);
    assert_eq!(
        saved.raw_response["error"], response["error"],
        "persisted error must match the wire response"
    );
    (response, events)
}

async fn responses_events_with_output(
    tools: Value,
    output: Option<&str>,
    max_tool_calls: Option<u32>,
    expected_status: &str,
) -> Vec<Value> {
    responses_result_with_output(tools, output, max_tool_calls, expected_status, true)
        .await
        .1
}

async fn responses_events(tools: Value) -> Vec<Value> {
    responses_events_with_output(tools, None, None, "completed").await
}

#[tokio::test]
async fn regular_responses_stream_ends_with_json_terminal_event() {
    responses_events(json!([])).await;
}

/// An `mcp` tool that binds no server is refused before the model is asked,
/// in both response modes, by the rule the HTTP router applies: here a label
/// without a `server_url` that names no configured server, the case the
/// sentence's last clause is for.
#[tokio::test]
async fn an_mcp_tool_that_binds_no_server_is_refused_in_the_shared_words() {
    for stream in [false, true] {
        let (error, _) = responses_result_with_output(
            json!([{"type": "mcp", "server_label": "typo"}]),
            None,
            None,
            "failed_dependency",
            stream,
        )
        .await;
        assert_eq!(error["error"]["code"], "connect_mcp_server_failed");
        assert_eq!(
            error["error"]["message"],
            "Failed to connect to MCP servers. Check server_url and authorization, or that a \
             server_label without server_url names a configured server."
        );
    }
}

#[tokio::test]
async fn mcp_responses_stream_ends_with_json_terminal_event() {
    let mut mcp = common::mock_mcp_server::MockMCPServer::start()
        .await
        .unwrap();
    let events = responses_events(json!([{
        "type": "mcp", "server_label": "test-tools", "server_url": mcp.url(),
        "require_approval": "never",
    }]))
    .await;
    assert!(events.iter().any(|e| e["item"]["type"] == "mcp_list_tools"));
    mcp.stop().await;
}

#[tokio::test]
async fn mcp_client_function_return_emits_one_terminal_response() {
    let mut mcp = common::mock_mcp_server::MockMCPServer::start()
        .await
        .unwrap();
    let events = responses_events_with_output(json!([
        {"type":"mcp","server_label":"test-tools","server_url":mcp.url(),"require_approval":"never"},
        {"type":"function","name":"user_tool","parameters":{"type":"object","properties":{}}}
    ]), Some("<tool_call>\n{\"name\":\"user_tool\",\"arguments\":{}}\n</tool_call>"), None, "completed").await;
    mcp.stop().await;
    let calls: Vec<_> = events.last().unwrap()["response"]["output"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|item| item["type"] == "function_call")
        .collect();
    assert_eq!(calls.len(), 1, "a client function is emitted once");
    assert_eq!(calls[0]["name"], "user_tool");
    assert_eq!(calls[0]["status"], "completed");
}

async fn mcp_repeated_tool_call_events(
    max_tool_calls: Option<u32>,
    expected_status: &str,
) -> Result<Vec<Value>, Box<dyn Error + Send + Sync>> {
    let mut mcp = common::mock_mcp_server::MockMCPServer::start().await?;
    let events = responses_events_with_output(json!([
        {"type":"mcp","server_label":"test-tools","server_url":mcp.url(),"require_approval":"never"}
    ]), Some("<tool_call>\n{\"name\":\"brave_web_search\",\"arguments\":{\"query\":\"test\"}}\n</tool_call>"), max_tool_calls, expected_status).await;
    mcp.stop().await;
    Ok(events)
}

#[tokio::test]
async fn mcp_user_tool_limit_emits_completed_terminal_response() {
    for limit in [0, 1] {
        let events = mcp_repeated_tool_call_events(Some(limit), "completed")
            .await
            .unwrap();
        let terminal = events.last().unwrap();
        assert!(terminal["response"]["error"].is_null());
        assert!(terminal["response"]["incomplete_details"].is_null());
        let executed_calls = events
            .iter()
            .filter(|event| {
                event["type"] == "response.output_item.done" && event["item"]["type"] == "mcp_call"
            })
            .count();
        assert_eq!(
            executed_calls, limit as usize,
            "ignore calls exceeding the user cap"
        );
    }
}

/// A server tool call that fails, streamed through the gateway's own tool
/// loop: the call closes under `response.mcp_call.failed` and then its
/// `response.output_item.done` with a `failed` item, and no
/// `response.mcp_call.completed` is sent. The HTTP router's loop closes a
/// failed call under the same event
/// (`a_streamed_mcp_call_that_failed_closes_under_the_failed_event` in the
/// API tests); the two tests hold the two loops to it.
#[tokio::test]
async fn a_failed_mcp_call_closes_under_the_failed_event() {
    let mut mcp = common::mock_mcp_server::MockFailingMCPServer::start("the tool is down")
        .await
        .unwrap();
    let events = responses_events_with_output(
        json!([{
            "type": "mcp", "server_label": "test-tools", "server_url": mcp.url(),
            "require_approval": "never",
        }]),
        Some("<tool_call>\n{\"name\":\"brave_web_search\",\"arguments\":{\"query\":\"test\"}}\n</tool_call>"),
        Some(1),
        "completed",
    )
    .await;
    mcp.stop().await;
    // The call's close: its sub-event, and the status of the item behind it.
    let closes: Vec<(&str, &str)> = events
        .windows(2)
        .filter(|pair| {
            pair[1]["type"] == "response.output_item.done" && pair[1]["item"]["type"] == "mcp_call"
        })
        .map(|pair| {
            (
                pair[0]["type"].as_str().unwrap_or_default(),
                pair[1]["item"]["status"].as_str().unwrap_or_default(),
            )
        })
        .collect();
    assert_eq!(
        closes,
        [("response.mcp_call.failed", "failed")],
        "{events:?}"
    );
    assert!(
        events
            .iter()
            .all(|event| event["type"] != "response.mcp_call.completed"),
        "{events:?}"
    );
}

/// The request's cap reached: the loop runs the permitted call, then gives the
/// model one final turn on its result with the server tools withheld, so the
/// response ends with the model's answer and `completed`, no error and no
/// incomplete reason (the public contract at `max_tool_calls`), in both forms.
#[tokio::test]
async fn mcp_user_cap_ends_with_the_models_final_turn_in_both_response_modes() {
    for stream in [false, true] {
        let mut mcp = common::mock_mcp_server::MockMCPServer::start()
            .await
            .unwrap();
        let (response, events) = responses_result_with_final_answer(
            json!([{"type":"mcp","server_label":"test-tools","server_url":mcp.url(),"require_approval":"never"}]),
            Some("<tool_call>\n{\"name\":\"brave_web_search\",\"arguments\":{\"query\":\"query-0\"}}\n</tool_call>"),
            Some(1),
            "completed",
            stream,
            Some(1),
        )
        .await;
        mcp.stop().await;
        assert!(response["error"].is_null(), "stream={stream}: {response}");
        assert!(
            response["incomplete_details"].is_null(),
            "stream={stream}: {response}"
        );
        assert_executed_mcp_queries(&response, &["query-0"]);
        let kinds: Vec<&str> = response["output"]
            .as_array()
            .unwrap()
            .iter()
            .map(|item| item["type"].as_str().unwrap_or(""))
            .collect();
        assert_eq!(
            kinds.first(),
            Some(&"mcp_list_tools"),
            "stream={stream}: {response}"
        );
        assert_eq!(
            kinds.last(),
            Some(&"message"),
            "the final turn's answer ends the response, stream={stream}: {response}"
        );
        let message = response["output"].as_array().unwrap().last().unwrap();
        assert_eq!(
            message["content"][0]["text"], "Final answer after tools",
            "stream={stream}: {response}"
        );
        assert!(
            !events
                .iter()
                .any(|event| event["item"]["type"] == "function_call"),
            "no server call reaches the client as a function: {events:?}"
        );
    }
}

#[tokio::test]
async fn mcp_call_safety_limit_emits_failed_terminal_response() {
    let events = mcp_repeated_tool_call_events(None, "failed").await.unwrap();
    let terminal = events.last().unwrap();
    assert_eq!(
        terminal["response"]["error"]["code"],
        "max_tool_calls_exceeded"
    );
    assert_eq!(
        terminal["response"]["output"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|item| item["type"] == "mcp_call")
            .count(),
        10
    );
}

/// Exercise the same generated MCP batch through both regular Responses paths.
async fn mcp_cap_response(
    stream: bool,
    cap: Option<u32>,
    batch_size: usize,
    expected_status: &str,
) -> Result<Value, Box<dyn Error + Send + Sync>> {
    let mut mcp = common::mock_mcp_server::MockMCPServer::start().await?;
    let output: String = (0..batch_size)
        .map(|index| {
            let call =
                json!({"name":"brave_web_search","arguments":{"query":format!("query-{index}")}});
            format!("<tool_call>\n{call}\n</tool_call>\n")
        })
        .collect();
    let (response, events) = responses_result_with_output(
        json!([{"type":"mcp","server_label":"test-tools","server_url":mcp.url(),"require_approval":"never"}]),
        Some(&output), cap, expected_status, stream,
    ).await;
    mcp.stop().await;
    assert!(
        !events.iter().any(|event| {
            event["item"]["type"] == "function_call"
                || event["type"]
                    .as_str()
                    .is_some_and(|kind| kind.starts_with("response.function_call_arguments."))
        }),
        "server-executed calls must not be streamed as client functions: {events:?}"
    );
    assert!(
        !response["output"]
            .as_array()
            .ok_or("Responses output must be an array")?
            .iter()
            .any(|item| item["type"] == "function_call"),
        "{response}"
    );
    Ok(response)
}

/// Check retained MCP results, including which calls from each batch ran.
fn assert_executed_mcp_queries(response: &Value, expected: &[&str]) {
    assert!(response["output"].is_array(), "{response}");
    let calls: Vec<_> = response["output"]
        .as_array()
        .into_iter()
        .flatten()
        .filter(|item| item["type"] == "mcp_call")
        .collect();
    assert_eq!(calls.len(), expected.len(), "{response}");
    for (call, expected_query) in calls.into_iter().zip(expected) {
        assert_eq!(call["name"], "brave_web_search");
        assert_eq!(call["status"], "completed");
        assert!(
            call["arguments"].as_str().is_some_and(|args| {
                serde_json::from_str::<Value>(args)
                    .is_ok_and(|args| args["query"] == *expected_query)
            }),
            "expected {expected_query}: {response}"
        );
        assert!(
            call["output"].as_str().is_some_and(
                |result| result.contains(&format!("Mock search results for: {expected_query}"))
            ),
            "expected {expected_query}: {response}"
        );
    }
}

#[tokio::test]
async fn mcp_cap_zero_completes_in_both_response_modes() {
    for stream in [false, true] {
        let response = mcp_cap_response(stream, Some(0), 1, "completed")
            .await
            .unwrap();
        assert!(response["error"].is_null());
        assert!(response["incomplete_details"].is_null());
        assert_executed_mcp_queries(&response, &[]);
    }
}

#[tokio::test]
async fn mcp_cap_preserves_previous_results_in_both_response_modes() {
    for stream in [false, true] {
        let response = mcp_cap_response(stream, Some(1), 1, "completed")
            .await
            .unwrap();
        assert!(response["error"].is_null());
        assert_executed_mcp_queries(&response, &["query-0"]);
    }
}

#[tokio::test]
async fn mcp_cap_executes_allowed_prefix_of_parallel_batch() {
    for stream in [true, false] {
        let response = mcp_cap_response(stream, Some(2), 3, "completed")
            .await
            .unwrap();
        assert!(response["error"].is_null());
        assert_executed_mcp_queries(&response, &["query-0", "query-1"]);
    }
}

/// The anchor events of the calls on a Responses stream, each with its
/// call's ordinal (0 for the first call the stream opens): the call's item
/// opened, its arguments complete, its result, its item closed.
fn call_anchor_events(events: &[Value]) -> Vec<(usize, &'static str)> {
    let mut opened: Vec<u64> = Vec::new();
    let mut anchors = Vec::new();
    for event in events {
        let is_call_item = event["item"]["type"] == "mcp_call";
        let anchor = match event["type"].as_str() {
            Some("response.output_item.added") if is_call_item => "opened",
            Some("response.mcp_call_arguments.done") => "arguments",
            Some("response.mcp_call.completed" | "response.mcp_call.failed") => "result",
            Some("response.output_item.done") if is_call_item => "closed",
            _ => continue,
        };
        let Some(index) = event["output_index"].as_u64() else {
            continue;
        };
        let seen = opened.iter().position(|open| *open == index);
        let ordinal = seen.unwrap_or_else(|| {
            opened.push(index);
            opened.len() - 1
        });
        anchors.push((ordinal, anchor));
    }
    anchors
}

/// The stream of the OpenAI-mode route for a turn in which the upstream asks
/// for two tools at once (the mock worker's two-call turn), over a mock MCP
/// server that runs both.
async fn openai_mode_two_call_events(
    max_tool_calls: Option<u32>,
) -> Result<Vec<Value>, Box<dyn Error + Send + Sync>> {
    openai_mode_tool_turn_events("ask for two tools in one turn", max_tool_calls).await
}

/// The stream of the OpenAI-mode route for a streamed tool turn of the mock
/// worker, over a mock MCP server that runs its calls. The `instructions`
/// choose the turn the mock worker streams.
async fn openai_mode_tool_turn_events(
    instructions: &str,
    max_tool_calls: Option<u32>,
) -> Result<Vec<Value>, Box<dyn Error + Send + Sync>> {
    openai_mode_turn_events(instructions, max_tool_calls, None).await
}

/// [`openai_mode_tool_turn_events`] for a request that may declare a
/// function of its own, `own_function`, beside its MCP tool.
async fn openai_mode_turn_events(
    instructions: &str,
    max_tool_calls: Option<u32>,
    own_function: Option<&str>,
) -> Result<Vec<Value>, Box<dyn Error + Send + Sync>> {
    let mut mcp = common::mock_mcp_server::MockMCPServer::start().await?;
    let dir = tempfile::tempdir()?;
    let mcp_config = dir.path().join("mcp.yaml");
    std::fs::write(
        &mcp_config,
        format!(
            "servers:\n  - name: mock\n    protocol: streamable\n    url: {}\n",
            mcp.url()
        ),
    )?;
    let mut worker = MockWorker::new(MockWorkerConfig {
        port: 0,
        worker_type: MockWorkerType::Regular,
        health_status: HealthStatus::Healthy,
        response_delay_ms: 0,
        fail_rate: 0.0,
    });
    let worker_url = worker.start().await.map_err(|e| e.to_string())?;
    let config = RouterConfig::builder()
        .openai_mode(vec![worker_url])
        .random_policy()
        .host("127.0.0.1")
        .port(0)
        .max_payload_size(8 * 1024 * 1024)
        .request_timeout_secs(60)
        .worker_startup_check_interval_secs(1)
        .worker_startup_timeout_secs(5)
        .max_concurrent_requests(32)
        .queue_timeout_secs(5)
        .build_unchecked();
    let mcp_config = mcp_config.to_str().ok_or("the config path is UTF-8")?;
    let context = common::create_test_context_with_mcp_config(config, mcp_config).await;
    let router = RouterFactory::create_router(&context).await?;
    let mut tools = vec![json!({
        "type": "mcp", "server_label": "mock", "server_url": mcp.url(),
        "require_approval": "never",
    })];
    if let Some(name) = own_function {
        tools.push(json!({
            "type": "function", "name": name,
            "parameters": {"type": "object", "properties": {}},
        }));
    }
    let request: ResponsesRequest = serde_json::from_value(json!({
        "model": "mock-model",
        "input": "search for two things",
        "instructions": instructions,
        "stream": true,
        "store": false,
        "max_tool_calls": max_tool_calls,
        "tools": tools,
    }))?;
    let meta = RouteRequestMeta::new(TenantKey::from("test-tenant"));
    let response = router
        .route_responses(None, &meta, request.clone(), request.model.as_str())
        .await;
    assert_eq!(response.status(), StatusCode::OK);
    let bytes = to_bytes(response.into_body(), usize::MAX).await?;
    let events = std::str::from_utf8(&bytes)?
        .lines()
        .filter_map(|line| line.strip_prefix("data: "))
        .filter_map(|data| serde_json::from_str(data).ok())
        .collect();
    worker.stop().await;
    mcp.stop().await;
    Ok(events)
}

/// The gateway's two streamed tool loops write a turn of two calls in one
/// order: each call whole (its item opened, its arguments, its result, its
/// item closed) before the next call opens. The gRPC route's loop and the
/// OpenAI-mode route's loop are read here side by side on such a turn, so
/// neither can move to another order alone. A loop that left the upstream's
/// turn at its first call would write one call here, not two.
#[tokio::test]
async fn both_streamed_tool_loops_write_a_turn_of_two_calls_call_by_call() {
    let mut mcp = common::mock_mcp_server::MockMCPServer::start()
        .await
        .unwrap();
    let output: String = ["query-0", "query-1"]
        .iter()
        .map(|query| {
            let call = json!({"name": "brave_web_search", "arguments": {"query": query}});
            format!("<tool_call>\n{call}\n</tool_call>\n")
        })
        .collect();
    let (_, grpc) = responses_result_with_final_answer(
        json!([{"type":"mcp","server_label":"test-tools","server_url":mcp.url(),"require_approval":"never"}]),
        Some(&output), None, "completed", true, Some(1),
    ).await;
    mcp.stop().await;
    let openai_mode = openai_mode_two_call_events(None).await.unwrap();

    let call_by_call = [
        (0, "opened"),
        (0, "arguments"),
        (0, "result"),
        (0, "closed"),
        (1, "opened"),
        (1, "arguments"),
        (1, "result"),
        (1, "closed"),
    ];
    assert_eq!(
        call_anchor_events(&grpc),
        call_by_call,
        "the gRPC route: {grpc:?}"
    );
    assert_eq!(
        call_anchor_events(&openai_mode),
        call_by_call,
        "the OpenAI-mode route: {openai_mode:?}"
    );
}

/// The same turn of two calls on the OpenAI-mode route against an allowance
/// of one call. The first call runs. The second, which the loop meets at its
/// second hand-over of the one upstream stream, is closed as not executed,
/// and the terminal says why.
#[tokio::test]
async fn the_openai_mode_loop_stops_a_turn_of_two_calls_at_an_allowance_of_one() {
    let events = openai_mode_two_call_events(Some(1)).await.unwrap();
    let types: Vec<&str> = events
        .iter()
        .filter_map(|event| event["type"].as_str())
        .collect();
    let count = |kind: &str| types.iter().filter(|name| **name == kind).count();
    assert_eq!(count("response.mcp_call.completed"), 1, "{types:?}");
    assert_eq!(count("response.mcp_call.failed"), 1, "{types:?}");
    let failed_at = types
        .iter()
        .position(|name| *name == "response.mcp_call.failed")
        .unwrap();
    assert_eq!(
        &types[failed_at..],
        [
            "response.mcp_call.failed",
            "response.output_item.done",
            "response.completed"
        ],
        "{types:?}"
    );
    let terminal = events.last().unwrap();
    assert_eq!(
        terminal["response"]["incomplete_details"]["reason"], "max_tool_calls",
        "{terminal}"
    );
}

/// An upstream may close a function call without streaming its arguments:
/// the closing item alone carries them. On the OpenAI-mode route the tool
/// then runs with those arguments, as it does when they are streamed, and
/// not with an empty object.
#[tokio::test]
async fn a_call_closed_with_no_argument_delta_runs_with_its_closing_items_arguments() {
    // No trigger text of the mock worker: its default turn, which streams the arguments.
    let streamed = openai_mode_tool_turn_events("stream the arguments of the call", None)
        .await
        .unwrap();
    let closed = openai_mode_tool_turn_events("close the call with no argument delta", None)
        .await
        .unwrap();
    let call = |events: &[Value]| {
        events
            .iter()
            .find(|event| {
                event["type"] == "response.output_item.done" && event["item"]["type"] == "mcp_call"
            })
            .map(|event| event["item"].clone())
            .expect("the stream closes an mcp_call item")
    };
    let (streamed, closed) = (call(&streamed), call(&closed));
    let arguments: Value = serde_json::from_str(streamed["arguments"].as_str().unwrap()).unwrap();
    let query = arguments["query"].as_str().unwrap();
    assert!(!query.is_empty(), "{streamed}");
    assert_eq!(closed["arguments"], streamed["arguments"], "{closed}");
    assert!(
        closed["output"]
            .as_str()
            .is_some_and(|answer| answer.contains(&format!("Mock search results for: {query}"))),
        "{closed}"
    );
}

/// The `mcp_call` items a stream closed, in the order it closed them: the
/// arguments of each, and whether its output is the mock search's answer to
/// the query those arguments name.
fn closed_calls(events: &[Value]) -> Vec<(&str, bool)> {
    events
        .iter()
        .filter(|event| {
            event["type"] == "response.output_item.done" && event["item"]["type"] == "mcp_call"
        })
        .map(|event| {
            let item = &event["item"];
            let arguments = item["arguments"].as_str().unwrap_or_default();
            let answered = serde_json::from_str::<Value>(arguments)
                .ok()
                .and_then(|arguments| {
                    let query = arguments["query"].as_str()?;
                    let answer = item["output"].as_str()?;
                    Some(answer.contains(&format!("Mock search results for: {query}")))
                })
                .unwrap_or(false);
            (arguments, answered)
        })
        .collect()
}

/// An upstream may interleave the events of two calls: the second call's
/// item opens and its arguments begin before the first call closes. On the
/// OpenAI-mode route each call then runs once, at its own closing event and
/// with its own whole arguments: the first call's closing event does not
/// run the second with the part of its arguments read so far.
#[tokio::test]
async fn two_interleaved_calls_each_run_with_their_own_whole_arguments() {
    let events = openai_mode_tool_turn_events("interleave two calls in one turn", None)
        .await
        .unwrap();
    assert_eq!(
        closed_calls(&events),
        [
            ("{\"query\":\"SGLang router MCP integration\"}", true),
            ("{\"query\":\"a second search\"}", true),
        ],
        "{events:?}"
    );
}

/// The `mcp_call` items a response lists, each as its status and its
/// arguments.
fn listed_calls(response: &Value) -> Vec<(&str, &str)> {
    response["output"]
        .as_array()
        .into_iter()
        .flatten()
        .filter(|item| item["type"] == "mcp_call")
        .map(|item| {
            (
                item["status"].as_str().unwrap_or_default(),
                item["arguments"].as_str().unwrap_or_default(),
            )
        })
        .collect()
}

/// A turn the upstream ends in order while its second call never read a
/// closing event. That call does not run: the first call's closing event
/// does not run it with the part of its arguments read so far. Behind the
/// call that ran it is closed as not executed, the way a cut turn closes
/// such a call: no item the stream announced stays open, and the final
/// response lists it so at its place.
#[tokio::test]
async fn a_call_the_upstream_never_closes_is_closed_as_not_executed() {
    // The call opens before the first call closes, or behind its hand-over.
    for turn in [
        "never close the second call",
        "open a second call late and leave it open",
    ] {
        let events = openai_mode_tool_turn_events(turn, None).await.unwrap();
        unclosed_call_is_closed_as_not_executed(&events);
    }
}

fn unclosed_call_is_closed_as_not_executed(events: &[Value]) {
    let closed: Vec<&Value> = events
        .iter()
        .filter(|event| {
            event["type"] == "response.output_item.done" && event["item"]["type"] == "mcp_call"
        })
        .map(|event| &event["item"])
        .collect();
    assert_eq!(closed.len(), 2, "both calls are closed: {events:?}");
    assert_eq!(closed[0]["status"], "completed", "{events:?}");
    assert_eq!(closed[1]["status"], "failed", "{events:?}");
    assert!(
        closed[1]
            .to_string()
            .contains("Not executed - the upstream stream ended before this call was complete"),
        "{}",
        closed[1]
    );
    assert_eq!(
        events
            .last()
            .map(|terminal| listed_calls(&terminal["response"])),
        Some(vec![
            ("completed", "{\"query\":\"SGLang router MCP integration\"}"),
            ("failed", "{\"query\":\"a s"),
        ]),
        "{events:?}"
    );
}

/// An upstream may close its calls in another order than it opened them.
/// Each runs at its own closing event, and the final response lists them
/// by the output index the stream gave each, not in the order they ran.
#[tokio::test]
async fn calls_closed_in_reverse_order_are_listed_by_their_output_index() {
    let events = openai_mode_tool_turn_events("close the second call first", None)
        .await
        .unwrap();
    let first = "{\"query\":\"SGLang router MCP integration\"}";
    let second = "{\"query\":\"a second search\"}";
    assert_eq!(
        closed_calls(&events),
        [(second, true), (first, true)],
        "the stream closes the second call first: {events:?}"
    );
    let terminal = events.last().unwrap();
    assert_eq!(
        listed_calls(&terminal["response"]),
        [("completed", first), ("completed", second)],
        "{terminal}"
    );
}

/// A streamed turn that calls a function the request declares itself, on a
/// request that also holds an MCP tool: the call is the client's to run. It
/// reaches the client as the upstream wrote it, a `function_call` item with
/// its argument deltas, no `mcp_call` item is written for it, and the one
/// terminal response lists the call once.
#[tokio::test]
async fn a_call_for_a_request_function_is_streamed_to_the_client_as_its_own() {
    let events = openai_mode_turn_events(
        "call the function the request declares",
        None,
        Some("lookup_order"),
    )
    .await
    .unwrap();
    let arguments = "{\"query\":\"SGLang router MCP integration\"}";
    let is_call = |item: &Value| {
        item["type"]
            .as_str()
            .is_some_and(|kind| kind.ends_with("_call"))
    };
    let opened: Vec<&str> = events
        .iter()
        .filter(|event| event["type"] == "response.output_item.added" && is_call(&event["item"]))
        .filter_map(|event| event["item"]["type"].as_str())
        .collect();
    assert_eq!(opened, ["function_call"], "{events:?}");
    let streamed: String = events
        .iter()
        .filter(|event| event["type"] == "response.function_call_arguments.delta")
        .filter_map(|event| event["delta"].as_str())
        .collect();
    assert_eq!(streamed, arguments, "{events:?}");
    let terminals: Vec<&Value> = events
        .iter()
        .filter(|event| event["type"] == "response.completed")
        .collect();
    assert_eq!(terminals.len(), 1, "{events:?}");
    let listed: Vec<&Value> = terminals[0]["response"]["output"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|item| is_call(item))
        .collect();
    assert_eq!(listed.len(), 1, "{}", terminals[0]);
    assert_eq!(listed[0]["type"], "function_call");
    assert_eq!(listed[0]["name"], "lookup_order");
    assert_eq!(listed[0]["arguments"], arguments);
}

#[tokio::test]
async fn mcp_cap_applies_remaining_budget_to_later_batches() {
    for stream in [false, true] {
        let response = mcp_cap_response(stream, Some(3), 2, "completed")
            .await
            .unwrap();
        assert!(response["error"].is_null());
        assert_executed_mcp_queries(&response, &["query-0", "query-1", "query-0"]);
    }
}

#[tokio::test]
async fn mcp_cap_at_internal_limit_still_completes_normally() {
    for stream in [true, false] {
        let response = mcp_cap_response(stream, Some(10), 1, "completed")
            .await
            .unwrap();
        assert!(response["error"].is_null());
        assert_executed_mcp_queries(&response, &["query-0"; 10]);
    }
}

#[tokio::test]
async fn mcp_cap_cannot_disable_internal_safety_limit() {
    for stream in [false, true] {
        for cap in [None, Some(20)] {
            for batch_size in [1, 12] {
                let response = mcp_cap_response(stream, cap, batch_size, "failed")
                    .await
                    .unwrap();
                assert_eq!(response["error"]["code"], "max_tool_calls_exceeded");
                let queries: Vec<_> = (0..10)
                    .map(|index| format!("query-{}", index % batch_size))
                    .collect();
                let expected: Vec<_> = queries.iter().map(String::as_str).collect();
                assert_executed_mcp_queries(&response, &expected);
            }
        }
    }
}

#[tokio::test]
async fn mcp_final_answer_survives_ten_executed_calls() {
    for stream in [false, true] {
        for cap in [None, Some(10), Some(20)] {
            for batch_size in [1, 2] {
                let mut mcp = common::mock_mcp_server::MockMCPServer::start()
                    .await
                    .unwrap();
                let output = (0..batch_size).map(|index| format!(
                    "<tool_call>\n{}\n</tool_call>\n",
                    json!({"name":"brave_web_search","arguments":{"query":format!("query-{index}")}})
                )).collect::<String>();
                let (response, _) = responses_result_with_final_answer(
                    json!([{"type":"mcp","server_label":"test-tools","server_url":mcp.url(),"require_approval":"never"}]),
                    Some(&output), cap, "completed", stream, Some(10),
                ).await;
                mcp.stop().await;
                assert!(
                    response["output"]
                        .as_array()
                        .unwrap()
                        .iter()
                        .any(|item| item["type"] == "message"
                            && item["content"][0]["text"] == "Final answer after tools"),
                    "stream={stream}, cap={cap:?}, batch={batch_size}: {response}"
                );
                let queries: Vec<_> = (0..10)
                    .map(|i| format!("query-{}", i % batch_size))
                    .collect();
                assert_executed_mcp_queries(
                    &response,
                    &queries.iter().map(String::as_str).collect::<Vec<_>>(),
                );
            }
        }
    }
}

#[tokio::test]
async fn mcp_usage_includes_every_model_call_in_both_modes() {
    for stream in [false, true] {
        let response = mcp_cap_response(stream, Some(1), 1, "completed")
            .await
            .unwrap();
        // Three model requests: one executed call, the call past the cap
        // (hidden), and the final turn made with the server tools withheld,
        // whose call is hidden too.
        assert_eq!(response["usage"]["input_tokens"], 3, "{response}");
        assert_eq!(response["usage"]["output_tokens"], 9, "{response}");
        assert_eq!(response["usage"]["total_tokens"], 12, "{response}");
    }
}

/// The final turn after the request's cap is scanned for calls as every turn
/// is, while no server tool is offered: a server call the model repeats on it
/// is parsed and hidden (not run, not handed to the client as a function),
/// never left in the message text as the raw call markup, in both forms.
#[tokio::test]
async fn mcp_final_turn_hides_a_repeated_server_call_instead_of_leaking_its_markup() {
    for stream in [false, true] {
        let response = mcp_cap_response(stream, Some(1), 1, "completed")
            .await
            .unwrap();
        assert!(response["error"].is_null(), "stream={stream}: {response}");
        assert_executed_mcp_queries(&response, &["query-0"]);
        assert!(
            !message_text_holds_call_markup(&response),
            "the final turn's repeated call is hidden, not text, stream={stream}: {response}"
        );
    }
}

fn message_text_holds_call_markup(response: &Value) -> bool {
    response["output"]
        .as_array()
        .into_iter()
        .flatten()
        .filter(|item| item["type"] == "message")
        .flat_map(|item| item["content"].as_array().into_iter().flatten())
        .any(|part| {
            part["text"]
                .as_str()
                .is_some_and(|text| text.contains("tool_call") || text.contains("brave_web_search"))
        })
}

#[tokio::test]
async fn mcp_unfinished_generation_never_dispatches_tools() {
    for finish in ["length", "failed"] {
        for stream in [false, true] {
            let mut mcp = common::mock_mcp_server::MockMCPServer::start()
                .await
                .unwrap();
            let (response, _) = responses_result_with_finishes(
                json!([{"type":"mcp","server_label":"test-tools","server_url":mcp.url(),"require_approval":"never"}]),
                Some("<tool_call>\n{\"name\":\"brave_web_search\",\"arguments\":{\"query\":\"test\"}}\n</tool_call>"),
                Some(1), if finish == "length" { "incomplete" } else { "failed" },
                stream, None, vec![finish],
            ).await;
            mcp.stop().await;
            assert_eq!(
                mcp.call_count(),
                0,
                "stream={stream}, finish={finish}: {response}"
            );
            assert_executed_mcp_queries(&response, &[]);
            assert!(
                !response["output"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .any(|i| i["type"] == "function_call"),
                "{response}"
            );
        }
    }
}

#[tokio::test]
async fn mcp_call_without_json_arguments_never_dispatches() {
    // The parser names the server call, but the output ends before the
    // call's arguments start.
    for stream in [false, true] {
        let mut mcp = common::mock_mcp_server::MockMCPServer::start()
            .await
            .unwrap();
        let (response, _) = responses_result_with_output(
            json!([{"type":"mcp","server_label":"test-tools","server_url":mcp.url(),"require_approval":"never"}]),
            Some("<tool_call>\n{\"name\":\"brave_web_search\""), None, "completed", stream,
        ).await;
        mcp.stop().await;
        assert_eq!(mcp.call_count(), 0, "stream={stream}: {response}");
        assert_executed_mcp_queries(&response, &[]);
        assert!(
            !response["output"]
                .as_array()
                .unwrap()
                .iter()
                .any(|i| i["type"] == "function_call"),
            "{response}"
        );
    }
}

#[tokio::test]
async fn mcp_call_without_arguments_runs_with_an_empty_object() {
    // A whole server call that takes no arguments.
    for stream in [false, true] {
        let mut mcp = common::mock_mcp_server::MockMCPServer::start()
            .await
            .unwrap();
        let (response, _) = responses_result_with_output(
            json!([{"type":"mcp","server_label":"test-tools","server_url":mcp.url(),"require_approval":"never"}]),
            Some("<tool_call>\n{\"name\":\"brave_web_search\"}\n</tool_call>\n"), Some(1), "completed", stream,
        ).await;
        mcp.stop().await;
        assert_eq!(mcp.call_count(), 1, "stream={stream}: {response}");
        let calls: Vec<_> = response["output"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|i| i["type"] == "mcp_call")
            .collect();
        assert_eq!(calls.len(), 1, "stream={stream}: {response}");
        assert_eq!(calls[0]["arguments"], "{}", "stream={stream}: {response}");
    }
}

#[tokio::test]
async fn mcp_mixed_batch_executes_server_prefix_and_returns_client_function() {
    for stream in [false, true] {
        for cap in [None, Some(0), Some(1)] {
            let mut mcp = common::mock_mcp_server::MockMCPServer::start()
                .await
                .unwrap();
            let output = [
                json!({"name":"brave_web_search","arguments":{"query":"first"}}),
                json!({"name":"user_tool","arguments":{"city":"Paris"}}),
                json!({"name":"brave_web_search","arguments":{"query":"second"}}),
            ]
            .iter()
            .map(|call| format!("<tool_call>\n{call}\n</tool_call>\n"))
            .collect::<String>();
            let (response, _) = responses_result_with_output(
                json!([
                    {"type":"mcp","server_label":"test-tools","server_url":mcp.url(),"require_approval":"never"},
                    {"type":"function","name":"user_tool","parameters":{"type":"object","properties":{"city":{"type":"string"}}}}
                ]), Some(&output), cap, "completed", stream,
            ).await;
            mcp.stop().await;
            let expected: &[&str] = match cap {
                Some(0) => &[],
                Some(1) => &["first"],
                _ => &["first", "second"],
            };
            assert_eq!(mcp.call_count(), expected.len(), "{response}");
            assert_executed_mcp_queries(&response, expected);
            let calls: Vec<_> = response["output"]
                .as_array()
                .unwrap()
                .iter()
                .filter(|i| i["type"] == "function_call")
                .collect();
            assert_eq!(calls.len(), 1, "{response}");
            assert_eq!(calls[0]["name"], "user_tool");
            assert_eq!(
                serde_json::from_str::<Value>(calls[0]["arguments"].as_str().unwrap()).unwrap(),
                json!({"city":"Paris"})
            );
        }
    }
}

#[tokio::test]
async fn bare_generation_failure_includes_error_details() {
    for stream in [false, true] {
        for with_mcp in [false, true] {
            let mut mcp = common::mock_mcp_server::MockMCPServer::start()
                .await
                .unwrap();
            let tools = if with_mcp {
                json!([{"type":"mcp","server_label":"test-tools","server_url":mcp.url(),"require_approval":"never"}])
            } else {
                json!([])
            };
            let (response, _) = responses_result_with_finishes(
                tools,
                Some("Partial answer"),
                None,
                "failed",
                stream,
                None,
                vec!["failed"],
            )
            .await;
            mcp.stop().await;
            assert_eq!(response["error"]["code"], "server_error", "{response}");
            assert!(
                response["error"]["message"]
                    .as_str()
                    .is_some_and(|s| !s.is_empty()),
                "{response}"
            );
        }
    }
}

#[tokio::test]
async fn mcp_unfinished_later_generation_preserves_executed_results() {
    for finish in ["length", "failed"] {
        for stream in [false, true] {
            let mut mcp = common::mock_mcp_server::MockMCPServer::start()
                .await
                .unwrap();
            let (response, _) = responses_result_with_finishes(
                json!([{"type":"mcp","server_label":"test-tools","server_url":mcp.url(),"require_approval":"never"}]),
                Some(r#"<tool_call>
{"name":"brave_web_search","arguments":{"query":"first"}}
</tool_call>"#),
                Some(2), if finish == "length" { "incomplete" } else { "failed" }, stream, None, vec!["stop", finish],
            ).await;
            mcp.stop().await;
            assert_eq!(mcp.call_count(), 1, "{response}");
            assert_executed_mcp_queries(&response, &["first"]);
        }
    }
}

#[tokio::test]
async fn mcp_client_handoff_preserves_previous_server_results() {
    for stream in [false, true] {
        let mut mcp = common::mock_mcp_server::MockMCPServer::start()
            .await
            .unwrap();
        let (response, _) = responses_result_with_finishes(
            json!([
                {"type":"mcp","server_label":"test-tools","server_url":mcp.url(),"require_approval":"never"},
                {"type":"function","name":"user_tool","parameters":{"type":"object","properties":{}}}
            ]),
            Some(r#"<tool_call>
{"name":"brave_web_search","arguments":{"query":"first"}}
</tool_call>"#),
            None, "completed", stream,
            Some((1, r#"<tool_call>
{"name":"user_tool","arguments":{}}
</tool_call>"#)), vec!["stop"],
        ).await;
        mcp.stop().await;
        assert_eq!(mcp.call_count(), 1);
        assert_executed_mcp_queries(&response, &["first"]);
        let calls: Vec<_> = response["output"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|i| i["type"] == "function_call")
            .collect();
        assert_eq!(calls.len(), 1, "{response}");
        assert_eq!(calls[0]["name"], "user_tool");
    }
}

#[tokio::test]
async fn mcp_filter_preserves_namespaced_client_function_with_same_member_name() {
    for finish in ["stop", "length"] {
        for stream in [false, true] {
            let mut mcp = common::mock_mcp_server::MockMCPServer::start()
                .await
                .unwrap();
            let (response, _) = responses_result_with_finishes(
                json!([
                    {"type":"mcp","server_label":"test-tools","server_url":mcp.url(),"require_approval":"never"},
                    {"type":"namespace","name":"client","description":"Client tools","tools":[
                        {"type":"function","name":"brave_web_search","parameters":{"type":"object","properties":{}}}
                    ]}
                ]),
                Some("<tool_call>\n{\"name\":\"brave_web_search\",\"arguments\":{\"query\":\"first\"}}\n</tool_call>\n<tool_call>\n{\"name\":\"client.brave_web_search\",\"arguments\":{}}\n</tool_call>"),
                None, if finish == "length" { "incomplete" } else { "completed" }, stream, None, vec![finish],
            ).await;
            mcp.stop().await;
            assert_executed_mcp_queries(
                &response,
                if finish == "length" { &[] } else { &["first"] },
            );
            let calls: Vec<_> = response["output"]
                .as_array()
                .unwrap()
                .iter()
                .filter(|i| i["type"] == "function_call")
                .collect();
            assert_eq!(calls.len(), 1, "{response}");
            assert_eq!(calls[0]["name"], "brave_web_search");
            assert_eq!(calls[0]["namespace"], "client");
        }
    }
}

#[tokio::test]
async fn engine_error_never_dispatches_mcp_calls() {
    for stream in [false, true] {
        let mut mcp = common::mock_mcp_server::MockMCPServer::start()
            .await
            .unwrap();
        responses_result_with_finishes(
            json!([{"type":"mcp","server_label":"test-tools","server_url":mcp.url(),"require_approval":"never"}]),
            Some("<tool_call>\n{\"name\":\"brave_web_search\",\"arguments\":{}}\n</tool_call>"),
            Some(1), if stream { "failed" } else { "http_error" }, stream, None, vec!["error"],
        ).await;
        mcp.stop().await;
        assert_eq!(mcp.call_count(), 0);
    }
}

/// A server call under `require_approval: always` is held, streamed or not: the tool does not
/// run and its call closes as failed with the approval error. The same holds where the request
/// declares the server inside an `additional_tools` input item and has no top-level `tools`.
#[tokio::test]
async fn a_call_that_waits_for_approval_does_not_run() {
    for (in_input, stream) in [(false, false), (false, true), (true, false), (true, true)] {
        let mut mcp = common::mock_mcp_server::MockMCPServer::start()
            .await
            .unwrap();
        let server = json!([{"type":"mcp","server_label":"test-tools","server_url":mcp.url(),"require_approval":"always"}]);
        let (input, tools) = if in_input {
            let declared = json!({"type":"additional_tools","role":"developer","tools":server});
            (
                json!([declared, {"role":"user","content":"Hello"}]),
                Value::Null,
            )
        } else {
            (json!("Hello"), server)
        };
        let (response, _) = responses_result_for_input(
            input,
            tools,
            Some("<tool_call>\n{\"name\":\"brave_web_search\"}\n</tool_call>\n"),
            None,
            "completed",
            stream,
            Some((1, "Final answer after tools")),
            vec!["stop"],
        )
        .await;
        mcp.stop().await;

        let pass = format!("in_input={in_input} stream={stream}: {response}");
        assert_eq!(mcp.call_count(), 0, "{pass}");
        let call = response["output"]
            .as_array()
            .into_iter()
            .flatten()
            .find(|item| item["type"] == "mcp_call")
            .unwrap_or(&Value::Null);
        assert_eq!(call["status"], "failed", "{pass}");
        assert!(
            call["error"].to_string().contains("requires approval"),
            "{pass}"
        );
    }
}

/// The object form of `require_approval` holds a call the same way, streamed or not: a tool
/// its `always` filter names does not run and its call closes as failed with the approval
/// error; a tool the filter does not name runs as it does with no approval asked.
#[tokio::test]
async fn a_call_an_always_filter_names_does_not_run() {
    for (named, stream) in [(true, false), (true, true), (false, false), (false, true)] {
        let mut mcp = common::mock_mcp_server::MockMCPServer::start()
            .await
            .unwrap();
        let name = if named {
            "brave_web_search"
        } else {
            "another_tool"
        };
        let (response, _) = responses_result_for_input(
            json!("Hello"),
            json!([{"type":"mcp","server_label":"test-tools","server_url":mcp.url(),"require_approval":{"always":{"tool_names":[name]}}}]),
            Some("<tool_call>\n{\"name\":\"brave_web_search\"}\n</tool_call>\n"),
            None,
            "completed",
            stream,
            Some((1, "Final answer after tools")),
            vec!["stop"],
        )
        .await;
        mcp.stop().await;

        let pass = format!("named={named} stream={stream}: {response}");
        let call = response["output"]
            .as_array()
            .into_iter()
            .flatten()
            .find(|item| item["type"] == "mcp_call")
            .unwrap_or(&Value::Null);
        if named {
            assert_eq!(mcp.call_count(), 0, "{pass}");
            assert_eq!(call["status"], "failed", "{pass}");
            assert!(
                call["error"].to_string().contains("requires approval"),
                "{pass}"
            );
        } else {
            assert_eq!(mcp.call_count(), 1, "{pass}");
            assert_eq!(call["status"], "completed", "{pass}");
        }
    }
}

/// Continuing a stored mixed client + MCP turn via `previous_response_id` must
/// succeed for DeepSeek and OpenAI models in both streaming and non-streaming
/// modes, rather than rejecting the client's `function_call_output` with 400.
#[tokio::test]
#[expect(
    clippy::disallowed_methods,
    reason = "test: in-process scripted worker is aborted after the request"
)]
async fn continuing_a_mixed_client_and_mcp_turn_succeeds_for_contract_models() {
    let output = [
        json!({"name":"brave_web_search","arguments":{"query":"first"}}),
        json!({"name":"user_tool","arguments":{"city":"Paris"}}),
        json!({"name":"brave_web_search","arguments":{"query":"second"}}),
    ]
    .iter()
    .map(|call| format!("<tool_call>\n{call}\n</tool_call>\n"))
    .collect::<String>();
    let output_chunks: Vec<String> = output
        .split_inclusive("</tool_call>")
        .map(str::to_string)
        .collect();
    let output_tokens = u32::try_from(output_chunks.len() + 1).unwrap();

    for model in ["deepseek-flash", "gpt-4o"] {
        for stream in [true, false] {
            let mut mcp = common::mock_mcp_server::MockMCPServer::start()
                .await
                .unwrap();
            let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
            let port = listener.local_addr().unwrap().port();
            let server = tokio::spawn(
                scripted_worker::ScriptedWorker {
                    output_tokens,
                    finish_reasons: vec!["stop"],
                    generation: Default::default(),
                    requests: Default::default(),
                }
                .serve(listener),
            );
            let worker = Arc::new(
                BasicWorkerBuilder::new(format!("grpc://127.0.0.1:{port}"))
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
            let tokenizer: Arc<dyn Tokenizer> = Arc::new(
                scripted_tokenizer::ScriptedTokenizer::from_chunks(output_chunks.clone())
                    .with_final_answer(3, "All done."),
            );
            tokenizers
                .load(
                    "tokenizer-id",
                    model,
                    "test",
                    || async move { Ok(tokenizer) },
                )
                .await
                .unwrap();
            let context =
                common::create_test_context_with_tokenizer_registry(config, tokenizers).await;
            context.worker_registry.register(worker).unwrap();
            let router = RouterFactory::create_router(&context).await.unwrap();
            let tenant = TenantRequestMeta::new(TenantKey::new("test-tenant"));
            let tools = json!([
                {"type":"mcp","server_label":"test-tools","server_url":mcp.url(),"require_approval":"never"},
                {"type":"function","name":"user_tool","parameters":{"type":"object","properties":{"city":{"type":"string"}}}}
            ]);

            let turn_1_req: ResponsesRequest = serde_json::from_value(json!({
                "model": model, "input": "Check weather and search.", "stream": stream,
                "store": true, "max_output_tokens": 16, "tools": tools,
            }))
            .unwrap();
            let turn_1_resp = router
                .route_responses(None, &tenant, turn_1_req, model)
                .await;
            assert_eq!(
                turn_1_resp.status(),
                StatusCode::OK,
                "{model} stream={stream}"
            );
            let turn_1_bytes = to_bytes(turn_1_resp.into_body(), 1024 * 1024)
                .await
                .unwrap();
            let turn_1: Value = if stream {
                std::str::from_utf8(&turn_1_bytes)
                    .unwrap()
                    .lines()
                    .filter_map(|line| line.strip_prefix("data: "))
                    .map(|data| serde_json::from_str::<Value>(data).unwrap())
                    .next_back()
                    .unwrap()["response"]
                    .clone()
            } else {
                serde_json::from_slice(&turn_1_bytes).unwrap()
            };
            let turn_1_id = turn_1["id"].as_str().unwrap().to_string();
            let client_call_id = turn_1["output"]
                .as_array()
                .unwrap()
                .iter()
                .find(|item| item["type"] == "function_call")
                .unwrap()["call_id"]
                .as_str()
                .unwrap()
                .to_string();

            let turn_2_req: ResponsesRequest = serde_json::from_value(json!({
                "model": model,
                "previous_response_id": turn_1_id,
                "input": [{"type": "function_call_output", "call_id": client_call_id, "output": "sunny"}],
                "stream": stream,
                "store": true,
                "max_output_tokens": 16,
                "tools": tools,
            }))
            .unwrap();
            let turn_2_resp = router
                .route_responses(None, &tenant, turn_2_req, model)
                .await;
            let turn_2_status = turn_2_resp.status();
            let turn_2_bytes = to_bytes(turn_2_resp.into_body(), 1024 * 1024)
                .await
                .unwrap();
            server.abort();
            mcp.stop().await;

            assert_eq!(
                turn_2_status,
                StatusCode::OK,
                "{model} stream={stream}: {}",
                String::from_utf8_lossy(&turn_2_bytes)
            );
            let turn_2_text = String::from_utf8_lossy(&turn_2_bytes);
            assert!(
                turn_2_text.contains("All done."),
                "{model} stream={stream}: {turn_2_text}"
            );
        }
    }
}

/// Continuing the two-iteration MCP-then-client handoff (without intervening
/// reasoning) via `previous_response_id` must replay the iteration-1 MCP call
/// and iteration-2 client call in separate assistant turns, so single-call chat
/// templates keep rendering and dependent calls are not merged.
#[tokio::test]
#[expect(
    clippy::disallowed_methods,
    reason = "test: in-process scripted worker is aborted after the request"
)]
async fn continuing_an_iterated_mcp_to_client_handoff_keeps_generations_separate() {
    const SINGLE_CALL_TEMPLATE: &str = "\
{%- for message in messages %}{{ '<' + message.role + '>' }}\
{%- if message.tool_calls %}\
{%- if message.tool_calls|length > 1 %}{{ raise_exception('single tool call only') }}{% endif %}\
{%- for call in message.tool_calls %}{{ '[call ' + call.function.name + ']' }}{% endfor %}\
{%- endif %}\
{{- '\\n' }}{% endfor %}";

    for model in ["deepseek-flash", "gpt-4o"] {
        for stream in [false, true] {
            let mut mcp = common::mock_mcp_server::MockMCPServer::start()
                .await
                .unwrap();
            let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
            let port = listener.local_addr().unwrap().port();
            let server = tokio::spawn(
                scripted_worker::ScriptedWorker {
                    output_tokens: 2,
                    finish_reasons: vec!["stop"],
                    generation: Default::default(),
                    requests: Default::default(),
                }
                .serve(listener),
            );
            let worker = Arc::new(
                BasicWorkerBuilder::new(format!("grpc://127.0.0.1:{port}"))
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
            let prompts = Arc::new(std::sync::Mutex::new(Vec::new()));
            let tokenizers = Arc::new(TokenizerRegistry::new());
            let tokenizer: Arc<dyn Tokenizer> = Arc::new(
                scripted_tokenizer::ScriptedTokenizer::new(
                    "<tool_call>\n{\"name\":\"brave_web_search\",\"arguments\":{\"query\":\"first\"}}\n</tool_call>",
                )
                .with_final_answer(
                    1,
                    "<tool_call>\n{\"name\":\"user_tool\",\"arguments\":{}}\n</tool_call>",
                )
                .recording_prompts(Arc::clone(&prompts))
                .with_chat_template(SINGLE_CALL_TEMPLATE)
                .unwrap(),
            );
            tokenizers
                .load(
                    "tokenizer-id",
                    model,
                    "test",
                    || async move { Ok(tokenizer) },
                )
                .await
                .unwrap();
            let context =
                common::create_test_context_with_tokenizer_registry(config, tokenizers).await;
            context.worker_registry.register(worker).unwrap();
            let router = RouterFactory::create_router(&context).await.unwrap();
            let tenant = TenantRequestMeta::new(TenantKey::new("test-tenant"));
            let tools = json!([
                {"type":"mcp","server_label":"test-tools","server_url":mcp.url(),"require_approval":"never"},
                {"type":"function","name":"user_tool","parameters":{"type":"object","properties":{}}}
            ]);

            let turn_1_req: ResponsesRequest = serde_json::from_value(json!({
                "model": model, "input": "Search first, then call user_tool.", "stream": stream,
                "store": true, "max_output_tokens": 16, "tools": tools,
            }))
            .unwrap();
            let turn_1_resp = router
                .route_responses(None, &tenant, turn_1_req, model)
                .await;
            assert_eq!(
                turn_1_resp.status(),
                StatusCode::OK,
                "{model} stream={stream}"
            );
            let turn_1_bytes = to_bytes(turn_1_resp.into_body(), 1024 * 1024)
                .await
                .unwrap();
            let turn_1: Value = if stream {
                std::str::from_utf8(&turn_1_bytes)
                    .unwrap()
                    .lines()
                    .filter_map(|line| line.strip_prefix("data: "))
                    .map(|data| serde_json::from_str::<Value>(data).unwrap())
                    .next_back()
                    .unwrap()["response"]
                    .clone()
            } else {
                serde_json::from_slice(&turn_1_bytes).unwrap()
            };
            let turn_1_id = turn_1["id"].as_str().unwrap().to_string();
            let client_call_id = turn_1["output"]
                .as_array()
                .unwrap()
                .iter()
                .find(|item| item["type"] == "function_call")
                .unwrap()["call_id"]
                .as_str()
                .unwrap()
                .to_string();

            let turn_2_req: ResponsesRequest = serde_json::from_value(json!({
                "model": model,
                "previous_response_id": turn_1_id,
                "input": [{"type": "function_call_output", "call_id": client_call_id, "output": "sunny"}],
                "stream": stream,
                "store": true,
                "max_output_tokens": 16,
                "tools": tools,
            }))
            .unwrap();
            let turn_2_resp = router
                .route_responses(None, &tenant, turn_2_req, model)
                .await;
            let turn_2_status = turn_2_resp.status();
            let turn_2_bytes = to_bytes(turn_2_resp.into_body(), 1024 * 1024)
                .await
                .unwrap();
            server.abort();
            mcp.stop().await;

            assert_eq!(
                turn_2_status,
                StatusCode::OK,
                "{model} stream={stream}: {}",
                String::from_utf8_lossy(&turn_2_bytes)
            );
            let turn_2_prompt = prompts.lock().unwrap().last().cloned().unwrap_or_default();
            assert_eq!(
                turn_2_prompt,
                "<user>\n<assistant>[call brave_web_search]\n<tool>\n<assistant>[call user_tool]\n<tool>\n",
                "{model} stream={stream}"
            );
        }
    }
}

/// When a Responses MCP tool loop resolves a model on turn 1 and that canonical
/// model is later removed and re-pointed as an alias of another model during
/// the tool call, turn 2 must fail explicitly instead of following the alias
/// index and sending turn 1's tokenizer IDs to the replacement model.
#[tokio::test]
async fn mcp_tool_loop_fails_explicitly_when_canonical_model_is_repointed() {
    use std::sync::{
        atomic::{AtomicBool, AtomicUsize, Ordering},
        Mutex,
    };

    use smg_grpc_client::tokenspeed_scheduler::tokenspeed_proto as ts;
    use smg_test_harness::{
        engine_answers::{TokenSpeedAnswers, TokenSpeedGenerateStream},
        grpc_harness::{
            grpc_router, grpc_router_config, grpc_test_context_with_tokenizer, grpc_worker,
        },
        mock_mcp_server::MockMCPServer,
        scripted_tokenizer::ScriptedTokenizer,
    };
    use smg_worker::identity::basic::Worker;
    use tonic::{transport::Server, Request, Response, Status};

    struct SwapOnFirstGenerate {
        inner: scripted_worker::ScriptedWorker,
        swapped: AtomicBool,
        swap: Mutex<Option<Box<dyn FnOnce() + Send>>>,
    }

    #[tonic::async_trait]
    impl TokenSpeedAnswers for SwapOnFirstGenerate {
        async fn generate(
            &self,
            request: Request<ts::GenerateRequest>,
        ) -> Result<Response<TokenSpeedGenerateStream>, Status> {
            if !self.swapped.swap(true, Ordering::SeqCst) {
                if let Some(swap) = self.swap.lock().unwrap().take() {
                    swap();
                }
            }
            self.inner.generate(request).await
        }
    }

    const PROD: &str = "mcp-repoint-prod";
    const BACKUP: &str = "mcp-repoint-backup";
    const TOOL_CALL: &str =
        r#"<tool_call>{"name":"brave_web_search","arguments":{"query":"rust"}}</tool_call>"#;

    for stream in [false, true] {
        let mut mcp = MockMCPServer::start().await.unwrap();
        let prod_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let prod_port = prod_listener.local_addr().unwrap().port();
        let backup_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let backup_port = backup_listener.local_addr().unwrap().port();

        let backup_requests = Arc::new(Mutex::new(Vec::new()));
        let backup_worker_srv = scripted_worker::ScriptedWorker {
            output_tokens: 2,
            finish_reasons: vec!["stop"],
            generation: AtomicUsize::new(0),
            requests: Arc::clone(&backup_requests),
        };
        #[expect(clippy::disallowed_methods, reason = "test server aborted on drop")]
        let backup_task = tokio::spawn(backup_worker_srv.serve(backup_listener)).abort_handle();

        let mut config = grpc_router_config()
            .regular_mode(vec![])
            .random_policy()
            .build_unchecked();
        config.tool_call_parser = Some("qwen3".into());
        let tokenizer = ScriptedTokenizer::from_chunks(vec![TOOL_CALL.to_string()])
            .with_final_answer(1, "Done.");
        let context = grpc_test_context_with_tokenizer(config, PROD, Arc::new(tokenizer)).await;
        let backup_tokenizer = ScriptedTokenizer::from_chunks(vec!["backup".to_string()]);
        context
            .tokenizer_registry
            .load(BACKUP, BACKUP, "mock", || async move {
                Ok(Arc::new(backup_tokenizer) as Arc<dyn Tokenizer>)
            })
            .await
            .unwrap();

        let prod_worker: Arc<dyn Worker> = Arc::new(
            grpc_worker(
                prod_port,
                WorkerType::Regular,
                RuntimeType::TokenSpeed,
                ModelCard::new(PROD),
            )
            .build(),
        );
        let backup_worker: Arc<dyn Worker> = Arc::new(
            grpc_worker(
                backup_port,
                WorkerType::Regular,
                RuntimeType::TokenSpeed,
                ModelCard::new(BACKUP).with_alias(PROD),
            )
            .build(),
        );
        let prod_url = prod_worker.url().to_string();
        let registry = Arc::clone(&context.worker_registry);
        let backup_for_swap = Arc::clone(&backup_worker);

        let prod_srv = SwapOnFirstGenerate {
            inner: scripted_worker::ScriptedWorker {
                output_tokens: 1,
                finish_reasons: vec!["stop"],
                generation: AtomicUsize::new(0),
                requests: Arc::new(Mutex::new(Vec::new())),
            },
            swapped: AtomicBool::new(false),
            swap: Mutex::new(Some(Box::new(move || {
                let _ = registry.remove_by_url(&prod_url);
                registry.register(backup_for_swap).unwrap();
            }))),
        };
        #[expect(clippy::disallowed_methods, reason = "test server aborted on drop")]
        let prod_task = tokio::spawn(async move {
            Server::builder()
                .add_service(prod_srv.into_server())
                .serve_with_incoming(tokio_stream::wrappers::TcpListenerStream::new(
                    prod_listener,
                ))
                .await
                .unwrap();
        })
        .abort_handle();

        let router = grpc_router(&context, vec![prod_worker]).await;
        let tenant = TenantRequestMeta::new(TenantKey::new("test-tenant"));
        let body: ResponsesRequest = serde_json::from_value(json!({
            "model": PROD,
            "input": "Hello",
            "stream": stream,
            "store": true,
            "tools": [{
                "type": "mcp",
                "server_label": "test-tools",
                "server_url": mcp.url(),
                "require_approval": "never"
            }]
        }))
        .unwrap();

        let response = router.route_responses(None, &tenant, body, PROD).await;
        let status = response.status();
        let bytes = to_bytes(response.into_body(), usize::MAX).await.unwrap();
        let text = String::from_utf8_lossy(&bytes);

        prod_task.abort();
        backup_task.abort();
        mcp.stop().await;

        assert_eq!(
            mcp.call_count(),
            1,
            "turn 1 must execute the MCP tool call before turn 2 sees the swap (stream={stream}, body={text})"
        );
        assert_eq!(
            backup_requests.lock().unwrap().len(),
            0,
            "backup worker must never receive prod's token IDs (stream={stream}, status={status}, body={text})"
        );
        if stream {
            assert!(
                !text.contains("tool_loop_error"),
                "stream must emit response.failed instead of a bare tool_loop_error: {text}"
            );
            let events: Vec<Value> = text
                .lines()
                .filter_map(|line| line.strip_prefix("data: "))
                .map(|data| {
                    serde_json::from_str(data).expect("every Responses SSE payload must be JSON")
                })
                .collect();
            let failed_events: Vec<&Value> = events
                .iter()
                .filter(|event| event["type"] == "response.failed")
                .collect();
            assert_eq!(
                failed_events.len(),
                1,
                "stream must emit exactly one response.failed terminal event: {text}"
            );
            assert_eq!(events.last().unwrap()["type"], "response.failed");
            let wire = &failed_events[0]["response"];
            assert_eq!(wire["status"], "failed", "{wire}");
            assert_eq!(wire["error"]["code"], "model_not_found", "{wire}");
            let stored = context
                .response_storage
                .get_response(&smg_data_connector::ResponseId::from(
                    wire["id"].as_str().unwrap(),
                ))
                .await
                .unwrap()
                .expect("failed streamed response must be persisted when store=true");
            assert_eq!(stored.raw_response["status"], "failed");
            assert_eq!(stored.raw_response["error"]["code"], "model_not_found");
        } else {
            assert_eq!(
                status,
                StatusCode::NOT_FOUND,
                "sync loop must fail with 404 when canonical model disappears: {text}"
            );
            let parsed: Value = serde_json::from_str(&text).expect("json error response");
            assert_eq!(parsed["error"]["code"], "model_not_found", "{parsed}");
        }
    }
}
