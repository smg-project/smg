//! Use the full app so the handler watches for preemption of non-streamed Responses loops.
//! Here the bulk loop may be preempted during its first model call. After its first tool runs,
//! the higher-priority request must wait if the loop still holds the only slot.

use std::{sync::Arc, time::Duration};

use axum::{
    body::{to_bytes, Body},
    http::{header::CONTENT_TYPE, Request, StatusCode},
    response::Response,
    Router,
};
use openai_protocol::model_card::ModelCard;
use serde_json::{json, Value};
use smg_grand_central::document::PolicySpec;
use smg_test_harness::{
    grpc_harness::{
        grpc_router, grpc_router_config, grpc_test_context_with_tokenizer, grpc_worker,
    },
    held_worker::HeldWorker,
    mock_mcp_server::MockMCPServer,
    scripted_tokenizer::ScriptedTokenizer,
    test_app::create_test_app_with_context,
    wait_until,
};
use smg_worker::identity::basic::{RuntimeType, Worker, WorkerType};
use tokio::{net::TcpListener, task::AbortHandle};
use tower::ServiceExt;

const MODEL: &str = "responses-tool-loop-put-out-model";

const TOOL_CALL: &str = r#"<tool_call>{"name":"brave_web_search","arguments":{"query":"Rust release notes"}}</tool_call>"#;

/// Holding the first token keeps each model call in flight.
const HELD: Duration = Duration::from_millis(700);

/// The longest a case waits for a state that another task reaches.
const BOUND: Duration = Duration::from_secs(20);

struct Gateway {
    app: Router,
    worker: Arc<dyn Worker>,
    tool: MockMCPServer,
    served: AbortHandle,
}

impl Drop for Gateway {
    fn drop(&mut self) {
        self.served.abort();
    }
}

/// With the sole `sent.requests` slot full, priorities 0 through 200 may preempt a lower queue's
/// preemptible request. The scripted model calls the hosted tool once before answering.
#[expect(
    clippy::unwrap_used,
    clippy::disallowed_methods,
    reason = "test helper: failures should panic; the in-process worker is aborted with the gateway"
)]
async fn gateway() -> Gateway {
    let tool = MockMCPServer::start().await.unwrap();
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    let held = HeldWorker {
        first_token_after: HELD,
        output_tokens: 2,
    };
    let served = tokio::spawn(held.serve(listener)).abort_handle();
    let spec: PolicySpec = serde_json::from_value(json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "profiles": { "p": { "filter": ["healthy"], "pick": "round-robin" } },
        "admissions": { "batch": {
            "load_limits": { "single": [{ "limit": 1, "metrics": [{ "name": "sent.requests" }] }] },
            "scheduler": {
                "mode": "enforce",
                "retry_after_s": { "min": 3, "max": 3 },
                "queues": [
                    { "priority": 200, "size": 2, "timeout_ms": 60_000,
                      "can_preempt": true },
                    { "priority": -1, "size": 2, "timeout_ms": 60_000,
                      "preemptible": "before_first_byte" },
                ],
            },
        } },
        "bindings": [{ "match": { "model": "*" }, "profile": "p", "admission": "batch" }],
    }))
    .unwrap();
    let mut config = grpc_router_config()
        .regular_mode(vec![])
        .random_policy()
        .grand_central(true)
        .build_unchecked();
    config.policy_spec = Some(spec);
    config.tool_call_parser = Some("qwen3".into());
    let tokenizer = ScriptedTokenizer::from_chunks(vec![TOOL_CALL.to_string()])
        .with_final_answer(1, "Search complete.");
    let context = grpc_test_context_with_tokenizer(config, MODEL, Arc::new(tokenizer)).await;
    let hosted: smg_mcp::McpServerConfig = serde_json::from_value(json!({
        "name": "brave", "protocol": "streamable", "url": tool.url(),
        "builtin_type": "web_search_preview", "builtin_tool_name": "brave_web_search"
    }))
    .unwrap();
    let orchestrator = context.mcp_orchestrator.get().unwrap();
    orchestrator.connect_static_server(&hosted).await.unwrap();
    context
        .mcp_format_registry
        .populate_from_server_config(&hosted);
    let card = ModelCard::new(MODEL);
    let worker = grpc_worker(port, WorkerType::Regular, RuntimeType::TokenSpeed, card).build();
    let worker: Arc<dyn Worker> = Arc::new(worker);
    let router = grpc_router(&context, vec![Arc::clone(&worker)]).await;
    Gateway {
        app: create_test_app_with_context(router.into(), context),
        worker,
        tool,
        served,
    }
}

/// `bulk` maps to priority -100. Omitting the header gives priority 0.
#[expect(clippy::unwrap_used, reason = "test helper: failures should panic")]
fn post(uri: &str, class: Option<&str>, body: &Value) -> Request<Body> {
    let request = Request::builder()
        .method("POST")
        .uri(uri)
        .header(CONTENT_TYPE, "application/json");
    let request = match class {
        Some(class) => request.header("x-smg-priority", class),
        None => request,
    };
    request.body(Body::from(body.to_string())).unwrap()
}

fn tool_loop(class: Option<&str>) -> Request<Body> {
    let body = json!({
        "model": MODEL, "stream": false, "store": false, "max_output_tokens": 16,
        "input": [
            {"type": "additional_tools", "role": "developer", "tools": [
                {"type": "web_search_preview", "search_context_size": "low"}
            ]},
            {"type": "message", "role": "user", "content": [
                {"type": "input_text", "text": "What is new in Rust?"}
            ]}
        ]
    });
    post("/v1/responses", class, &body)
}

/// A completion skips the chat template. Rendering a second loop's first prompt would clear the
/// scripted tokenizer's shared final-answer flag during the first loop's second model call.
fn completion() -> Request<Body> {
    let body = json!({ "model": MODEL, "prompt": "What is new in Rust?", "max_tokens": 16 });
    post("/v1/completions", None, &body)
}

#[expect(clippy::unwrap_used, reason = "test helper: failures should panic")]
async fn read(answer: Response) -> (StatusCode, Option<String>, Option<String>, Value) {
    let status = answer.status();
    let header = |name: &str| {
        let value = answer.headers().get(name)?;
        Some(value.to_str().unwrap().to_owned())
    };
    let (preempted, retry) = (header("x-smg-preempted"), header("retry-after"));
    let bytes = to_bytes(answer.into_body(), 1 << 20).await.unwrap();
    let body = serde_json::from_slice(&bytes).unwrap_or(Value::Null);
    (status, preempted, retry, body)
}

#[tokio::test]
#[expect(
    clippy::disallowed_methods,
    reason = "test: the two requests run beside each other"
)]
async fn a_tool_loop_put_out_ahead_of_its_first_tool_runs_no_tool() {
    let gateway = gateway().await;
    let victim = tokio::spawn(gateway.app.clone().oneshot(tool_loop(Some("bulk"))));
    let placed = || gateway.worker.load() == 1;
    wait_until("the loop's first model call is in flight", BOUND, placed).await;
    let arrival = tokio::spawn(gateway.app.clone().oneshot(tool_loop(None)));

    let (status, preempted, retry, body) = read(victim.await.unwrap().unwrap()).await;
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE, "{body}");
    assert_eq!(body["error"]["code"], "policy_preempted", "{body}");
    assert_eq!(preempted.as_deref(), Some("true"));
    assert_eq!(retry.as_deref(), Some("1"));

    let (status, _, _, body) = read(arrival.await.unwrap().unwrap()).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let calls = gateway.tool.call_count();
    assert_eq!(calls, 1, "the arrival's loop alone ran a tool");
}

#[tokio::test]
#[expect(
    clippy::disallowed_methods,
    reason = "test: the two requests run beside each other"
)]
async fn a_tool_loop_behind_its_first_tool_is_put_out_no_more() {
    let gateway = gateway().await;
    let victim = tokio::spawn(gateway.app.clone().oneshot(tool_loop(Some("bulk"))));
    let second = || gateway.tool.call_count() == 1 && gateway.worker.load() == 1;
    wait_until("the loop's second model call is in flight", BOUND, second).await;
    let arrival = tokio::spawn(gateway.app.clone().oneshot(completion()));

    let (status, preempted, _, body) = read(victim.await.unwrap().unwrap()).await;
    let waited = !arrival.is_finished();
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(preempted, None, "no arrival put the loop out");

    let (status, _, _, body) = read(arrival.await.unwrap().unwrap()).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert!(waited, "the arrival waited for the loop's end");
    assert_eq!(gateway.tool.call_count(), 1, "the loop ran its one tool");
}
