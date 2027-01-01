use std::{sync::Arc, time::Duration};

use axum::{
    body::{to_bytes, Body},
    http::{header::CONTENT_TYPE, Request, StatusCode},
    response::Response,
    Router,
};
use openai_protocol::{model_card::ModelCard, worker::WorkerStatus};
use serde_json::{json, Value};
use serial_test::serial;
use smg_grand_central::document::PolicySpec;
use smg_test_harness::{
    grpc_harness::{
        grpc_router, grpc_router_config, grpc_test_context_with_tokenizer, grpc_worker,
    },
    held_worker::HeldWorker,
    metrics_capture::{render_after, sample},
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

const HELD: Duration = Duration::from_millis(700);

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

async fn gateway() -> Gateway {
    gateway_with_timeout(60_000).await
}

#[expect(
    clippy::unwrap_used,
    clippy::disallowed_methods,
    reason = "test helper: failures should panic; the in-process worker is aborted with the gateway"
)]
async fn gateway_with_timeout(timeout_ms: u64) -> Gateway {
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
                "retry_after_s": { "min": 3, "max": 3 },
                "queues": [
                    { "priority": 200, "size": 2, "timeout_ms": timeout_ms,
                      "can_preempt": true },
                    { "priority": -1, "size": 2, "timeout_ms": timeout_ms,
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

/// A completion skips the chat template. A second loop's first prompt would clear the scripted
/// tokenizer's shared final-answer flag during the first loop's model call.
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

#[test]
#[expect(
    clippy::disallowed_methods,
    reason = "test: the two requests run beside each other"
)]
fn a_tool_loop_put_out_ahead_of_its_first_tool_runs_no_tool() {
    let rendered = render_after(|| async {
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
    });

    let rows: Vec<&str> = rendered
        .lines()
        .filter(|line| line.starts_with("smg_router_request_errors_total{"))
        .collect();
    assert_eq!(rows.len(), 1, "{rows:?}\n{rendered}");
    let model_label = format!(r#"model="{MODEL}""#);
    for expected in [
        r#"router_type="grpc""#,
        r#"backend_type="regular""#,
        r#"connection_mode="grpc""#,
        model_label.as_str(),
        r#"endpoint="responses""#,
        r#"error_type="unavailable""#,
        r#"reason="overload_shed""#,
    ] {
        assert!(
            rows[0].contains(expected),
            "missing {expected} in {}",
            rows[0]
        );
    }
    assert!(rows[0].ends_with(" 1"), "{}", rows[0]);

    let requests: Vec<&str> = rendered
        .lines()
        .filter(|line| {
            line.starts_with("smg_router_requests_total{")
                && line.contains(r#"endpoint="responses""#)
        })
        .collect();
    assert_eq!(requests.len(), 1, "{requests:?}\n{rendered}");
    assert!(requests[0].ends_with(" 2"), "{}", requests[0]);

    assert_eq!(
        sample(
            &rendered,
            "smg_router_request_duration_seconds",
            "count",
            &[r#"endpoint="responses""#],
        ),
        Some(1.0),
        "{rendered}"
    );
}

#[test]
fn a_non_preemption_responses_error_records_router_error_and_no_duration() {
    let rendered = render_after(|| async {
        let gateway = gateway_with_timeout(5).await;
        gateway.worker.set_status(WorkerStatus::NotReady);
        let answer = gateway.app.clone().oneshot(tool_loop(None)).await.unwrap();
        let (status, preempted, _, body) = read(answer).await;
        assert_eq!(status, StatusCode::TOO_MANY_REQUESTS, "{body}");
        assert_eq!(body["error"]["code"], "policy_hold_timeout", "{body}");
        assert_eq!(preempted, None);
    });

    let rows: Vec<&str> = rendered
        .lines()
        .filter(|line| line.starts_with("smg_router_request_errors_total{"))
        .collect();
    assert_eq!(rows.len(), 1, "{rows:?}\n{rendered}");
    let model_label = format!(r#"model="{MODEL}""#);
    for expected in [
        r#"router_type="grpc""#,
        r#"backend_type="regular""#,
        r#"connection_mode="grpc""#,
        model_label.as_str(),
        r#"endpoint="responses""#,
        r#"error_type="rate_limit_error""#,
        r#"reason="overload_shed""#,
    ] {
        assert!(
            rows[0].contains(expected),
            "missing {expected} in {}",
            rows[0]
        );
    }
    assert!(rows[0].ends_with(" 1"), "{}", rows[0]);

    let requests: Vec<&str> = rendered
        .lines()
        .filter(|line| {
            line.starts_with("smg_router_requests_total{")
                && line.contains(r#"endpoint="responses""#)
        })
        .collect();
    assert_eq!(requests.len(), 1, "{requests:?}\n{rendered}");
    assert!(requests[0].ends_with(" 1"), "{}", requests[0]);

    assert_eq!(
        sample(
            &rendered,
            "smg_router_request_duration_seconds",
            "count",
            &[r#"endpoint="responses""#],
        ),
        None,
        "{rendered}"
    );
}

#[tokio::test]
#[serial(chat_response_row)]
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
