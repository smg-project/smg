//! A non-streamed Responses tool loop on a gateway whose policy spec lets a
//! queue put a placed request out, through the gateway's own app, so that
//! the handler's watch runs. A loop put out while its first model call runs
//! is stopped at its worker and put back: its client hears nothing of it,
//! and its second run runs the loop's one tool once. A loop whose first
//! tool has run is put out no more: an arrival that finds no room waits for
//! the loop's end.

use std::{
    sync::{
        atomic::{AtomicUsize, Ordering},
        Arc,
    },
    time::Duration,
};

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
    held_worker::{HeldWorker, WatchedWorker},
    mock_mcp_server::MockMCPServer,
    scripted_tokenizer::ScriptedTokenizer,
    test_app::create_test_app_with_context,
    wait_until,
};
use smg_worker::identity::basic::{RuntimeType, Worker, WorkerType};
use tokio::{net::TcpListener, sync::Semaphore, task::AbortHandle};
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
    /// The worker's gate: one permit lets one generation speak.
    gate: Arc<Semaphore>,
    /// The generations the worker took.
    taken: Arc<AtomicUsize>,
    /// The aborts the worker heard.
    aborted: Arc<AtomicUsize>,
}

impl Drop for Gateway {
    fn drop(&mut self) {
        self.served.abort();
    }
}

/// The gateway of the cases. Its spec gives the worker one place: a load
/// limit of one sent request. A request of band 0 or above that finds no
/// room may put a placed request of a lower band out (`can_preempt`), while
/// that request's client has received nothing. The model calls the hosted
/// tool once and then answers. The worker's gate holds `permits` permits.
#[expect(
    clippy::unwrap_used,
    clippy::disallowed_methods,
    reason = "test helper: failures should panic; the in-process worker is aborted with the gateway"
)]
async fn gateway(permits: usize) -> Gateway {
    let tool = MockMCPServer::start().await.unwrap();
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    let held = HeldWorker {
        first_token_after: HELD,
        output_tokens: 2,
    };
    let watched = WatchedWorker::behind(held, permits);
    let gate = Arc::clone(&watched.gate);
    let (taken, aborted) = (Arc::clone(&watched.taken), Arc::clone(&watched.aborted));
    let served = tokio::spawn(watched.serve(listener)).abort_handle();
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
        gate,
        taken,
        aborted,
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

/// An answer's status, its `X-SMG-Preempted` header, and its body.
#[expect(clippy::unwrap_used, reason = "test helper: failures should panic")]
async fn read(answer: Response) -> (StatusCode, Option<String>, Value) {
    let status = answer.status();
    let preempted = answer.headers().get("x-smg-preempted");
    let preempted = preempted.map(|value| value.to_str().unwrap().to_owned());
    let bytes = to_bytes(answer.into_body(), 1 << 20).await.unwrap();
    let body = serde_json::from_slice(&bytes).unwrap_or(Value::Null);
    (status, preempted, body)
}

/// Whether a loop's answer holds a completed call of the hosted tool: the
/// loop that answered ran the tool itself.
fn searched(body: &Value) -> bool {
    let output = body["output"].as_array();
    output.is_some_and(|items| {
        items
            .iter()
            .any(|item| item["type"] == "web_search_call" && item["status"] == "completed")
    })
}

/// A loop of a low band is placed, and its first model call is in flight.
/// A request of a band that holds the right finds no room and puts it out.
/// The loop's model call is stopped at its worker, which hears one abort,
/// and the loop is put back: its client hears nothing of that. The arrival
/// takes its place and is answered, and the loop runs again at its turn.
/// It reads 200, and its own answer holds the completed call of the hosted
/// tool. The tool server took one call by the end: the run that was put
/// out ran no tool, and the loop's second run ran its one tool once.
#[tokio::test]
#[expect(
    clippy::disallowed_methods,
    reason = "test: the two requests run beside each other"
)]
async fn a_tool_loop_put_out_ahead_of_its_first_tool_is_put_back_and_runs_its_tool_once() {
    let gateway = gateway(Semaphore::MAX_PERMITS).await;
    let victim = tokio::spawn(gateway.app.clone().oneshot(tool_loop(Some("bulk"))));
    let placed = || gateway.worker.load() == 1;
    wait_until("the loop's first model call is in flight", BOUND, placed).await;
    let arrival = tokio::spawn(gateway.app.clone().oneshot(completion()));

    let (status, _, body) = read(arrival.await.unwrap().unwrap()).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let (status, preempted, body) = read(victim.await.unwrap().unwrap()).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(preempted, None, "the loop hears nothing of the put-out");
    assert!(
        searched(&body),
        "the loop's second run ran its tool: {body}"
    );
    let calls = gateway.tool.call_count();
    assert_eq!(calls, 1, "the loop ran its one tool once");
    let aborted = gateway.aborted.load(Ordering::Acquire);
    assert_eq!(aborted, 1, "the loop's first model call was stopped");
    let taken = gateway.taken.load(Ordering::Acquire);
    assert_eq!(
        taken, 4,
        "the call that was stopped, the arrival's, the loop's two"
    );
}

/// How long the second case watches the arrival before it says that the
/// arrival waits.
const WATCHED: Duration = Duration::from_millis(300);

/// A loop of a low band has run its first tool, and its second model call
/// holds the worker's one place: the worker's gate keeps that generation
/// silent. A request of a band that holds the right finds no room and
/// nobody to put out. It waits on a ticket: while the gate is closed the
/// worker takes no third generation, and neither request ends. The case
/// then opens the gate. The loop reads its own answer, the arrival is
/// answered behind it, and the worker heard no abort.
#[tokio::test]
#[expect(
    clippy::disallowed_methods,
    reason = "test: the two requests run beside each other"
)]
async fn a_tool_loop_behind_its_first_tool_is_put_out_no_more() {
    let gateway = gateway(1).await;
    let victim = tokio::spawn(gateway.app.clone().oneshot(tool_loop(Some("bulk"))));
    let taken = || gateway.taken.load(Ordering::Acquire);
    let second = || gateway.tool.call_count() == 1 && taken() == 2;
    wait_until("the loop's second model call is in flight", BOUND, second).await;
    let arrival = tokio::spawn(gateway.app.clone().oneshot(completion()));
    tokio::time::sleep(WATCHED).await;
    assert_eq!(taken(), 2, "the arrival waits on its ticket");
    assert!(
        !victim.is_finished(),
        "the gate holds the loop's second call"
    );
    assert!(
        !arrival.is_finished(),
        "the arrival waits for the loop's end"
    );
    gateway.gate.add_permits(2);

    let (status, preempted, body) = read(victim.await.unwrap().unwrap()).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(preempted, None, "no arrival put the loop out");
    let (status, _, body) = read(arrival.await.unwrap().unwrap()).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(gateway.tool.call_count(), 1, "the loop ran its one tool");
    let aborted = gateway.aborted.load(Ordering::Acquire);
    assert_eq!(aborted, 0, "nobody was stopped at the worker");
}
