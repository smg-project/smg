//! A non-streamed Responses tool loop on a gateway whose policy spec lets a
//! queue put a placed request out, through the gateway's own app, so that
//! the handler's watch runs. A loop put out while its first model call runs
//! reads the 503 under `policy_preempted`, and no tool of it runs. A loop
//! whose first tool has run is put out no more: an arrival that finds no
//! room waits for the loop's end.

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

/// What the model says until the loop has answered its call.
const TOOL_CALL: &str = r#"<tool_call>{"name":"brave_web_search","arguments":{"query":"Rust release notes"}}</tool_call>"#;

/// How long the worker holds the first token of each generation: a model
/// call is in flight for that long.
const HELD: Duration = Duration::from_millis(700);

/// The longest a case waits for a state that another task reaches.
const BOUND: Duration = Duration::from_secs(20);

/// A gateway that runs Grand Central over one gRPC worker and a hosted tool.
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

/// The gateway of the cases. Its spec gives the worker one place: a load
/// limit of one sent request. A request of band 0 or above that finds no
/// room may put a placed request of a lower band out (`can_preempt`). The
/// model calls the hosted tool once and then answers.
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
            "load_limits": [{ "used": { "sent.requests": 1 }, "capacity_per_worker": 1 }],
            "scheduler": {
                "mode": "enforce",
                "retry_after_s": { "min": 3, "max": 3 },
                "queues": [
                    { "priority": { "min": 0, "max": 200 }, "size": 2, "timeout_ms": 60_000,
                      "can_preempt": true },
                    { "priority": { "max": -1 }, "size": 2, "timeout_ms": 60_000,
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

/// One `POST` of `body` to `uri`, of the priority class `class`: `bulk` is
/// band -100, and a request of no class band 0.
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

/// A non-streamed Responses request that offers the hosted tool: its
/// route runs a tool loop.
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

/// A completion of no class. It renders no chat template. The scripted
/// tokenizer keeps one word for all its requests, what the last rendered
/// prompt held of tool results: a second loop's first prompt would turn
/// that word under a model call of the first.
fn completion() -> Request<Body> {
    let body = json!({ "model": MODEL, "prompt": "What is new in Rust?", "max_tokens": 16 });
    post("/v1/completions", None, &body)
}

/// An answer's status, its `X-SMG-Preempted` and `Retry-After` headers, and
/// its body.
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

/// A loop of a low band is placed, and its first model call is in flight.
/// A request of a band that holds the right finds no room and puts it out:
/// the loop reads the 503 under `policy_preempted`, with its two headers.
/// The arrival takes its place and runs its own loop. So the one call the
/// tool server took by the end is the arrival's: the loop that was put out
/// ran no tool.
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

/// A loop of a low band has run its first tool, and its second model call
/// holds the worker's one place. A request of a band that holds the right
/// finds no room and nobody to put out: it waits for the loop's end. The
/// loop reads its own answer, and the arrival is answered behind it.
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
