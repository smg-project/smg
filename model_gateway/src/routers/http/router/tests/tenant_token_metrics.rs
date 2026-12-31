use std::{
    future::Future,
    sync::{
        atomic::{AtomicUsize, Ordering as AtomicOrdering},
        Arc,
    },
    time::Duration,
};

use axum::{
    http::{
        header::{CONTENT_LENGTH, CONTENT_TYPE},
        Request, StatusCode,
    },
    response::IntoResponse,
};
use http_body_util::BodyExt;
use openai_protocol::{
    chat::ChatCompletionRequest, messages::CreateMessageRequest, model_card::ModelCard,
    responses::ResponsesRequest,
};
use serde_json::json;
use smg_worker::identity::basic::{BasicWorker, WorkerType};
use tokio::{
    io::{AsyncReadExt, AsyncWriteExt},
    net::TcpListener,
    sync::oneshot,
    task, time,
};

use super::*;
use crate::{
    config::{PolicyConfig, RetryConfig},
    middleware::{AuthenticatedTenantId, TenantRequestMeta},
    observability::metrics::test_support::render_with_recorder,
    routers::common::placement::tests::placing,
    tenant::TenantKey,
};

fn metrics_router(workers: Vec<BasicWorker>, enabled: bool, retry_config: RetryConfig) -> Router {
    let mut router = streaming_router(PolicyConfig::RoundRobin, 1024 * 1024, workers);
    router.tenant_token_metrics_enabled = enabled;
    router.retry_config = retry_config;
    router
}

/// A router that asks the least busy of `workers` first.
fn least_busy_router(workers: Vec<BasicWorker>, retry_config: RetryConfig) -> Router {
    Router {
        policy_registry: Arc::new(placing("power_of_two")),
        ..metrics_router(workers, true, retry_config)
    }
}

fn busy_worker(url: &str, model: &str) -> BasicWorker {
    let worker = worker_with_model(url, model);
    worker.increment_load();
    worker
}

fn worker_with_model(url: &str, model: &str) -> BasicWorker {
    BasicWorkerBuilder::new(url)
        .worker_type(WorkerType::Regular)
        .model(ModelCard::new(model))
        .health_config(no_health_check())
        .build()
}

fn named_tenant(tenant_id: &str) -> TenantRequestMeta {
    TenantRequestMeta::new(TenantKey::from(format!("auth:{tenant_id}")))
        .with_extension(AuthenticatedTenantId::new(Arc::from(tenant_id)))
}

async fn spawn_http_app(app: axum::Router) -> String {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    #[expect(
        clippy::disallowed_methods,
        reason = "test stub server lives for the duration of the test process"
    )]
    tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });
    format!("http://{addr}")
}

fn assert_has_line(rendered: &str, expected: &str) {
    assert!(
        rendered.lines().any(|line| line == expected),
        "missing `{expected}` in:\n{rendered}"
    );
}

fn run_metrics_test<F: Future<Output = ()>>(f: F) -> String {
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    render_with_recorder(|| {
        runtime.block_on(f);
    })
}

#[test]
fn disabled_by_default_emits_no_tenant_token_series() {
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    let rendered = render_with_recorder(|| {
        runtime.block_on(async {
            let app = axum::Router::new().route(
                "/v1/chat/completions",
                axum::routing::post(|| async {
                    (
                        [(CONTENT_TYPE, "application/json")],
                        r#"{"id":"c1","usage":{"prompt_tokens":10,"completion_tokens":5}}"#,
                    )
                        .into_response()
                }),
            );
            let url = spawn_http_app(app).await;
            let router = metrics_router(
                vec![worker_with_model(&url, "m1")],
                false,
                RetryConfig::default(),
            );
            let tenant = named_tenant("team-alpha");
            let req: ChatCompletionRequest = serde_json::from_value(json!({
                "model": "m1",
                "messages": [{"role": "user", "content": "hi"}],
            }))
            .unwrap();
            let resp = router
                .route_typed_request(None, Some(&tenant), req, "/v1/chat/completions", "m1")
                .await;
            assert_eq!(resp.status(), StatusCode::OK);
        });
    });
    assert!(!rendered.contains("smg_tenant_tokens_total"), "{rendered}");
    assert!(
        !rendered.contains("smg_tenant_token_usage_outcomes_total"),
        "{rendered}"
    );
}

#[test]
fn non_tenant_key_callers_emit_no_tenant_token_series() {
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    let rendered = render_with_recorder(|| {
        runtime.block_on(async {
            let app = axum::Router::new().route(
                "/v1/chat/completions",
                axum::routing::post(|| async {
                    (
                        [(CONTENT_TYPE, "application/json")],
                        r#"{"id":"c1","usage":{"prompt_tokens":10,"completion_tokens":5}}"#,
                    )
                        .into_response()
                }),
            );
            let url = spawn_http_app(app).await;
            let router = metrics_router(
                vec![worker_with_model(&url, "m1")],
                true,
                RetryConfig::default(),
            );
            let shared_key_tenant = TenantRequestMeta::new(TenantKey::from("auth:deadbeef"));
            let req: ChatCompletionRequest = serde_json::from_value(json!({
                "model": "m1",
                "messages": [{"role": "user", "content": "hi"}],
            }))
            .unwrap();
            let resp = router
                .route_typed_request(
                    None,
                    Some(&shared_key_tenant),
                    req,
                    "/v1/chat/completions",
                    "m1",
                )
                .await;
            assert_eq!(resp.status(), StatusCode::OK);
        });
    });
    assert!(!rendered.contains("smg_tenant_tokens_total"), "{rendered}");
    assert!(
        !rendered.contains("smg_tenant_token_usage_outcomes_total"),
        "{rendered}"
    );
}

#[test]
fn reports_json_and_sse_usage_across_chat_responses_and_messages() {
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    let rendered = render_with_recorder(|| {
        runtime.block_on(async {
            let app = axum::Router::new()
                .route(
                    "/v1/chat/completions",
                    axum::routing::post(|body: Json<Value>| async move {
                        if body.get("stream").and_then(|v| v.as_bool()) == Some(true) {
                            let sse = concat!(
                                "data: {\"choices\":[{\"delta\":{\"content\":\"hi\"}}]}\n\n",
                                "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":10,\"completion_tokens\":4,\"prompt_tokens_details\":{\"cached_tokens\":6}}}\n\n",
                                "data: [DONE]\n\n",
                            );
                            ([(CONTENT_TYPE, "text/event-stream")], sse).into_response()
                        } else {
                            (
                                [(CONTENT_TYPE, "application/json")],
                                r#"{"id":"c1","usage":{"prompt_tokens":20,"completion_tokens":5,"prompt_tokens_details":{"cached_tokens":10}}}"#,
                            )
                                .into_response()
                        }
                    }),
                )
                .route(
                    "/v1/responses",
                    axum::routing::post(|body: Json<Value>| async move {
                        if body.get("stream").and_then(|v| v.as_bool()) == Some(true) {
                            let sse = "event: response.completed\ndata: {\"type\":\"response.completed\",\"response\":{\"id\":\"r1\",\"usage\":{\"input_tokens\":30,\"output_tokens\":7,\"input_tokens_details\":{\"cached_tokens\":12}}}}\n\n";
                            ([(CONTENT_TYPE, "text/event-stream")], sse).into_response()
                        } else {
                            (
                                [(CONTENT_TYPE, "application/json")],
                                r#"{"id":"r1","usage":{"input_tokens":40,"output_tokens":8,"input_tokens_details":{"cached_tokens":20}}}"#,
                            )
                                .into_response()
                        }
                    }),
                )
                .route(
                    "/v1/messages",
                    axum::routing::post(|body: Json<Value>| async move {
                        if body.get("stream").and_then(|v| v.as_bool()) == Some(true) {
                            let sse = concat!(
                                "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"id\":\"m1\",\"usage\":{\"input_tokens\":5,\"cache_read_input_tokens\":50,\"cache_creation_input_tokens\":15,\"output_tokens\":1}}}\n\n",
                                "event: message_delta\ndata: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"},\"usage\":{\"output_tokens\":9}}\n\n",
                                "event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n",
                            );
                            ([(CONTENT_TYPE, "text/event-stream")], sse).into_response()
                        } else {
                            (
                                [(CONTENT_TYPE, "application/json")],
                                r#"{"id":"m1","usage":{"input_tokens":10,"cache_read_input_tokens":40,"cache_creation_input_tokens":5,"output_tokens":6}}"#,
                            )
                                .into_response()
                        }
                    }),
                );
            let url = spawn_http_app(app).await;
            let router = metrics_router(
                vec![worker_with_model(&url, "m1")],
                true,
                RetryConfig::default(),
            );
            let tenant = named_tenant("team-alpha");

            for stream_flag in [false, true] {
                let chat_req: ChatCompletionRequest = serde_json::from_value(json!({
                    "model": "m1",
                    "stream": stream_flag,
                    "messages": [{"role": "user", "content": "hi"}],
                }))
                .unwrap();
                let chat_resp = router
                    .route_typed_request(
                        None,
                        Some(&tenant),
                        chat_req,
                        "/v1/chat/completions",
                        "m1",
                    )
                    .await;
                assert_eq!(chat_resp.status(), StatusCode::OK);
                let _ = chat_resp.into_body().collect().await.unwrap();

                let resp_req: ResponsesRequest = serde_json::from_value(json!({
                    "model": "m1",
                    "stream": stream_flag,
                    "input": "hi",
                }))
                .unwrap();
                let resp_resp = router
                    .route_typed_request(None, Some(&tenant), resp_req, "/v1/responses", "m1")
                    .await;
                assert_eq!(resp_resp.status(), StatusCode::OK);
                let _ = resp_resp.into_body().collect().await.unwrap();

                let msg_req: CreateMessageRequest = serde_json::from_value(json!({
                    "model": "m1",
                    "max_tokens": 16,
                    "stream": stream_flag,
                    "messages": [{"role": "user", "content": "hi"}],
                }))
                .unwrap();
                let msg_resp = router
                    .route_typed_request(None, Some(&tenant), msg_req, "/v1/messages", "m1")
                    .await;
                assert_eq!(msg_resp.status(), StatusCode::OK);
                let _ = msg_resp.into_body().collect().await.unwrap();
            }
        });
    });

    for expected in [
        "smg_tenant_tokens_total{tenant=\"team-alpha\",model=\"m1\",endpoint=\"chat\",token_type=\"input\"} 30",
        "smg_tenant_tokens_total{tenant=\"team-alpha\",model=\"m1\",endpoint=\"chat\",token_type=\"cached\"} 16",
        "smg_tenant_tokens_total{tenant=\"team-alpha\",model=\"m1\",endpoint=\"chat\",token_type=\"output\"} 9",
        "smg_tenant_token_usage_outcomes_total{tenant=\"team-alpha\",model=\"m1\",endpoint=\"chat\",outcome=\"reported\"} 2",
        "smg_tenant_tokens_total{tenant=\"team-alpha\",model=\"m1\",endpoint=\"responses\",token_type=\"input\"} 70",
        "smg_tenant_tokens_total{tenant=\"team-alpha\",model=\"m1\",endpoint=\"responses\",token_type=\"cached\"} 32",
        "smg_tenant_tokens_total{tenant=\"team-alpha\",model=\"m1\",endpoint=\"responses\",token_type=\"output\"} 15",
        "smg_tenant_token_usage_outcomes_total{tenant=\"team-alpha\",model=\"m1\",endpoint=\"responses\",outcome=\"reported\"} 2",
        "smg_tenant_tokens_total{tenant=\"team-alpha\",model=\"m1\",endpoint=\"messages\",token_type=\"input\"} 125",
        "smg_tenant_tokens_total{tenant=\"team-alpha\",model=\"m1\",endpoint=\"messages\",token_type=\"cached\"} 90",
        "smg_tenant_tokens_total{tenant=\"team-alpha\",model=\"m1\",endpoint=\"messages\",token_type=\"cache_write\"} 20",
        "smg_tenant_tokens_total{tenant=\"team-alpha\",model=\"m1\",endpoint=\"messages\",token_type=\"output\"} 15",
        "smg_tenant_token_usage_outcomes_total{tenant=\"team-alpha\",model=\"m1\",endpoint=\"messages\",outcome=\"reported\"} 2",
    ] {
        assert_has_line(&rendered, expected);
    }
}

#[test]
fn distinguishes_unreported_stream_from_explicit_zero_and_interrupted_cut() {
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    let rendered = render_with_recorder(|| {
        runtime.block_on(async {
            let unreported_app = axum::Router::new().route(
                "/v1/chat/completions",
                axum::routing::post(|| async {
                    (
                        [(CONTENT_TYPE, "text/event-stream")],
                        "data: {\"choices\":[{\"delta\":{\"content\":\"hi\"}}]}\n\ndata: [DONE]\n\n",
                    )
                        .into_response()
                }),
            );
            let zero_app = axum::Router::new().route(
                "/v1/chat/completions",
                axum::routing::post(|| async {
                    (
                        [(CONTENT_TYPE, "text/event-stream")],
                        "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":0,\"completion_tokens\":0}}\n\ndata: [DONE]\n\n",
                    )
                        .into_response()
                }),
            );
            let unreported_url = spawn_http_app(unreported_app).await;
            let zero_url = spawn_http_app(zero_app).await;
            let cut_url = spawn_cut_stub(
                "/v1/chat/completions",
                "text/event-stream",
                &["data: {\"choices\":[{\"delta\":{\"content\":\"hi\"}}]}\n\n"],
                true,
            )
            .await;

            for (tenant_name, url) in [
                ("tenant-unreported", unreported_url),
                ("tenant-zero", zero_url),
                ("tenant-cut", cut_url),
            ] {
                let router = metrics_router(
                    vec![worker_with_model(&url, "m1")],
                    true,
                    RetryConfig::default(),
                );
                let tenant = named_tenant(tenant_name);
                let req: ChatCompletionRequest = serde_json::from_value(json!({
                    "model": "m1",
                    "stream": true,
                    "messages": [{"role": "user", "content": "hi"}],
                }))
                .unwrap();
                let resp = router
                    .route_typed_request(
                        None,
                        Some(&tenant),
                        req,
                        "/v1/chat/completions",
                        "m1",
                    )
                    .await;
                assert_eq!(resp.status(), StatusCode::OK);
                let _ = resp.into_body().collect().await.unwrap();
            }
        });
    });

    assert_has_line(
        &rendered,
        "smg_tenant_token_usage_outcomes_total{tenant=\"tenant-unreported\",model=\"m1\",endpoint=\"chat\",outcome=\"unreported\"} 1",
    );
    assert!(
        !rendered
            .contains("tenant=\"tenant-unreported\",model=\"m1\",endpoint=\"chat\",token_type="),
        "{rendered}"
    );
    assert_has_line(
        &rendered,
        "smg_tenant_token_usage_outcomes_total{tenant=\"tenant-zero\",model=\"m1\",endpoint=\"chat\",outcome=\"reported\"} 1",
    );
    assert_has_line(
        &rendered,
        "smg_tenant_tokens_total{tenant=\"tenant-zero\",model=\"m1\",endpoint=\"chat\",token_type=\"input\"} 0",
    );
    assert_has_line(
        &rendered,
        "smg_tenant_token_usage_outcomes_total{tenant=\"tenant-cut\",model=\"m1\",endpoint=\"chat\",outcome=\"interrupted\"} 1",
    );
    assert!(
        !rendered.contains("tenant=\"tenant-cut\",model=\"m1\",endpoint=\"chat\",token_type="),
        "{rendered}"
    );
}

#[test]
fn client_disconnect_mid_stream_records_interrupted() {
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    let rendered = render_with_recorder(|| {
        runtime.block_on(async {
            let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
            let addr = listener.local_addr().unwrap();
            let (closed_tx, closed_rx) = oneshot::channel::<()>();
            #[expect(
                clippy::disallowed_methods,
                reason = "test stub server ends once the client disconnects"
            )]
            tokio::spawn(async move {
                let (mut sock, _) = listener.accept().await.unwrap();
                let mut req_buf = [0u8; 4096];
                let _ = sock.read(&mut req_buf).await;
                let head = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\n\r\n";
                sock.write_all(head.as_bytes()).await.unwrap();
                let chunk = b"data: {\"choices\":[{\"delta\":{\"content\":\"hi\"}}]}\n\n";
                let framed = format!("{:x}\r\n", chunk.len());
                sock.write_all(framed.as_bytes()).await.unwrap();
                sock.write_all(chunk).await.unwrap();
                sock.write_all(b"\r\n").await.unwrap();
                sock.flush().await.unwrap();
                let mut buf = [0u8; 16];
                let _ = sock.read(&mut buf).await;
                let _ = closed_tx.send(());
            });

            let router = metrics_router(
                vec![worker_with_model(&format!("http://{addr}"), "m1")],
                true,
                RetryConfig::default(),
            );
            let tenant = named_tenant("team-disconnect");
            let req: ChatCompletionRequest = serde_json::from_value(json!({
                "model": "m1",
                "stream": true,
                "messages": [{"role": "user", "content": "hi"}],
            }))
            .unwrap();
            let resp = router
                .route_typed_request(None, Some(&tenant), req, "/v1/chat/completions", "m1")
                .await;
            assert_eq!(resp.status(), StatusCode::OK);
            let mut body = resp.into_body();
            let first = body.frame().await;
            assert!(first.is_some());
            drop(body);
            let _ = time::timeout(Duration::from_secs(2), closed_rx).await;
            task::yield_now().await;
        });
    });

    assert_has_line(
        &rendered,
        "smg_tenant_token_usage_outcomes_total{tenant=\"team-disconnect\",model=\"m1\",endpoint=\"chat\",outcome=\"interrupted\"} 1",
    );
    assert!(
        !rendered.contains("tenant=\"team-disconnect\",model=\"m1\",endpoint=\"chat\",token_type="),
        "{rendered}"
    );
}

#[test]
fn retry_after_503_counts_selected_response_once() {
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    let hits = Arc::new(AtomicUsize::new(0));
    let rendered = render_with_recorder(|| {
        runtime.block_on(async {
            let fail_hits = Arc::clone(&hits);
            let app1 = axum::Router::new().route(
                "/v1/chat/completions",
                axum::routing::post(move || {
                    let fail_hits = Arc::clone(&fail_hits);
                    async move {
                        fail_hits.fetch_add(1, AtomicOrdering::SeqCst);
                        (
                            StatusCode::SERVICE_UNAVAILABLE,
                            [(CONTENT_TYPE, "application/json")],
                            r#"{"error":"busy"}"#,
                        )
                            .into_response()
                    }
                }),
            );
            let ok_hits = Arc::clone(&hits);
            let app2 = axum::Router::new().route(
                "/v1/chat/completions",
                axum::routing::post(move || {
                    let ok_hits = Arc::clone(&ok_hits);
                    async move {
                        ok_hits.fetch_add(1, AtomicOrdering::SeqCst);
                        (
                            StatusCode::OK,
                            [(CONTENT_TYPE, "application/json")],
                            r#"{"id":"c1","usage":{"prompt_tokens":18,"completion_tokens":6}}"#,
                        )
                            .into_response()
                    }
                }),
            );
            let url1 = spawn_http_app(app1).await;
            let url2 = spawn_http_app(app2).await;
            let router = least_busy_router(
                vec![worker_with_model(&url1, "m1"), busy_worker(&url2, "m1")],
                fast_retry_config(2),
            );
            let tenant = named_tenant("team-retry");
            let req: ChatCompletionRequest = serde_json::from_value(json!({
                "model": "m1",
                "messages": [{"role": "user", "content": "hi"}],
            }))
            .unwrap();
            let resp = router
                .route_typed_request(None, Some(&tenant), req, "/v1/chat/completions", "m1")
                .await;
            assert_eq!(resp.status(), StatusCode::OK);
        });
    });

    assert_eq!(hits.load(AtomicOrdering::SeqCst), 2);
    assert_has_line(
        &rendered,
        "smg_tenant_tokens_total{tenant=\"team-retry\",model=\"m1\",endpoint=\"chat\",token_type=\"input\"} 18",
    );
    assert_has_line(
        &rendered,
        "smg_tenant_tokens_total{tenant=\"team-retry\",model=\"m1\",endpoint=\"chat\",token_type=\"output\"} 6",
    );
    assert_has_line(
        &rendered,
        "smg_tenant_token_usage_outcomes_total{tenant=\"team-retry\",model=\"m1\",endpoint=\"chat\",outcome=\"reported\"} 1",
    );
}

#[test]
fn streamed_passthrough_records_json_and_sse_usage_for_chat_and_messages() {
    let rendered = run_metrics_test(async {
        let app = axum::Router::new()
            .route(
                "/v1/chat/completions",
                axum::routing::post(|body: Json<Value>| async move {
                    if body.get("stream").and_then(|v| v.as_bool()) == Some(true) {
                        let sse = concat!(
                            "data: {\"choices\":[{\"delta\":{\"content\":\"hi\"}}]}\n\n",
                            "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":12,\"completion_tokens\":3,\"prompt_tokens_details\":{\"cached_tokens\":4}}}\n\n",
                            "data: [DONE]\n\n",
                        );
                        ([(CONTENT_TYPE, "text/event-stream")], sse).into_response()
                    } else {
                        (
                            [(CONTENT_TYPE, "application/json")],
                            r#"{"id":"c1","usage":{"prompt_tokens":18,"completion_tokens":7,"prompt_tokens_details":{"cached_tokens":8}}}"#,
                        )
                            .into_response()
                    }
                }),
            )
            .route(
                "/v1/messages",
                axum::routing::post(|body: Json<Value>| async move {
                    if body.get("stream").and_then(|v| v.as_bool()) == Some(true) {
                        let sse = concat!(
                            "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"id\":\"m1\",\"usage\":{\"input_tokens\":6,\"cache_read_input_tokens\":20,\"cache_creation_input_tokens\":4,\"output_tokens\":1}}}\n\n",
                            "event: message_delta\ndata: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"},\"usage\":{\"output_tokens\":8}}\n\n",
                            "event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n",
                        );
                        ([(CONTENT_TYPE, "text/event-stream")], sse).into_response()
                    } else {
                        (
                            [(CONTENT_TYPE, "application/json")],
                            r#"{"id":"m1","usage":{"input_tokens":10,"cache_read_input_tokens":30,"cache_creation_input_tokens":5,"output_tokens":6}}"#,
                        )
                            .into_response()
                    }
                }),
            );
        let url = spawn_http_app(app).await;
        let router = metrics_router(
            vec![worker_with_model(&url, "m1")],
            true,
            RetryConfig {
                max_retries: 1,
                ..RetryConfig::default()
            },
        );
        let tenant = named_tenant("team-stream-pass");

        for (route, payload) in [
            (
                "/v1/chat/completions",
                br#"{"model":"m1","stream":false,"messages":[{"role":"user","content":"hi"}]}"#
                    .as_slice(),
            ),
            (
                "/v1/chat/completions",
                br#"{"model":"m1","stream":true,"messages":[{"role":"user","content":"hi"}]}"#
                    .as_slice(),
            ),
            (
                "/v1/messages",
                br#"{"model":"m1","max_tokens":16,"stream":false,"messages":[{"role":"user","content":"hi"}]}"#
                    .as_slice(),
            ),
            (
                "/v1/messages",
                br#"{"model":"m1","max_tokens":16,"stream":true,"messages":[{"role":"user","content":"hi"}]}"#
                    .as_slice(),
            ),
        ] {
            let mut req = Request::builder()
                .method("POST")
                .uri(route)
                .header(CONTENT_TYPE, "application/json")
                .header(CONTENT_LENGTH, payload.len().to_string())
                .body(Body::from(payload))
                .unwrap();
            req.extensions_mut().insert(tenant.clone());
            let resp = router
                .route_streaming_request(req, route, false)
                .await
                .expect("single-model pure-forward request must take streamed pass-through");
            assert_eq!(resp.status(), StatusCode::OK);
            let _ = resp.into_body().collect().await.unwrap();
        }
    });

    for expected in [
        "smg_tenant_tokens_total{tenant=\"team-stream-pass\",model=\"m1\",endpoint=\"chat\",token_type=\"input\"} 30",
        "smg_tenant_tokens_total{tenant=\"team-stream-pass\",model=\"m1\",endpoint=\"chat\",token_type=\"cached\"} 12",
        "smg_tenant_tokens_total{tenant=\"team-stream-pass\",model=\"m1\",endpoint=\"chat\",token_type=\"output\"} 10",
        "smg_tenant_token_usage_outcomes_total{tenant=\"team-stream-pass\",model=\"m1\",endpoint=\"chat\",outcome=\"reported\"} 2",
        "smg_tenant_tokens_total{tenant=\"team-stream-pass\",model=\"m1\",endpoint=\"messages\",token_type=\"input\"} 75",
        "smg_tenant_tokens_total{tenant=\"team-stream-pass\",model=\"m1\",endpoint=\"messages\",token_type=\"cached\"} 50",
        "smg_tenant_tokens_total{tenant=\"team-stream-pass\",model=\"m1\",endpoint=\"messages\",token_type=\"cache_write\"} 9",
        "smg_tenant_tokens_total{tenant=\"team-stream-pass\",model=\"m1\",endpoint=\"messages\",token_type=\"output\"} 14",
        "smg_tenant_token_usage_outcomes_total{tenant=\"team-stream-pass\",model=\"m1\",endpoint=\"messages\",outcome=\"reported\"} 2",
    ] {
        assert_has_line(&rendered, expected);
    }
}

#[test]
fn non_sse_stream_response_distinguishes_clean_unreported_from_interrupted_cut() {
    let rendered = run_metrics_test(async {
        let clean_app = axum::Router::new().route(
            "/v1/chat/completions",
            axum::routing::post(|| async {
                (
                    [(CONTENT_TYPE, "application/json")],
                    r#"{"id":"c1","usage":{"prompt_tokens":10,"completion_tokens":5}}"#,
                )
                    .into_response()
            }),
        );
        let clean_url = spawn_http_app(clean_app).await;
        let cut_url = spawn_cut_stub(
            "/v1/chat/completions",
            "application/json",
            &[r#"{"id":"c1","usage":{"prompt_tokens":10,"#],
            true,
        )
        .await;

        for (tenant_name, url) in [
            ("tenant-json-clean", clean_url),
            ("tenant-json-cut", cut_url),
        ] {
            let router = metrics_router(
                vec![worker_with_model(&url, "m1")],
                true,
                RetryConfig::default(),
            );
            let tenant = named_tenant(tenant_name);
            let req: ChatCompletionRequest = serde_json::from_value(json!({
                "model": "m1",
                "stream": true,
                "messages": [{"role": "user", "content": "hi"}],
            }))
            .unwrap();
            let resp = router
                .route_typed_request(None, Some(&tenant), req, "/v1/chat/completions", "m1")
                .await;
            assert_eq!(resp.status(), StatusCode::OK);
            let _ = resp.into_body().collect().await;
        }
    });

    assert_has_line(
        &rendered,
        "smg_tenant_token_usage_outcomes_total{tenant=\"tenant-json-clean\",model=\"m1\",endpoint=\"chat\",outcome=\"unreported\"} 1",
    );
    assert_has_line(
        &rendered,
        "smg_tenant_token_usage_outcomes_total{tenant=\"tenant-json-cut\",model=\"m1\",endpoint=\"chat\",outcome=\"interrupted\"} 1",
    );
}

fn cut_json_app(hits: Arc<AtomicUsize>) -> axum::Router {
    axum::Router::new().route(
        "/v1/chat/completions",
        axum::routing::post(move || {
            let hits = Arc::clone(&hits);
            async move {
                hits.fetch_add(1, AtomicOrdering::SeqCst);
                let items: Vec<Result<Bytes, std::io::Error>> = vec![
                    Ok(Bytes::from_static(
                        br#"{"id":"c1","usage":{"prompt_tokens":10,"#,
                    )),
                    Err(std::io::Error::other("the engine went away")),
                ];
                let body = stream::iter(items).then(|item| async move {
                    // Flush the 200 head and first chunk before the cut so the
                    // failure lands in `read_worker_body_capped`, not pre-head.
                    time::sleep(Duration::from_millis(20)).await;
                    item
                });
                (
                    [(CONTENT_TYPE, "application/json")],
                    Body::from_stream(body),
                )
                    .into_response()
            }
        }),
    )
}

#[test]
fn buffered_body_cut_after_success_head_records_interrupted_only_when_it_stands() {
    let lone_hits = Arc::new(AtomicUsize::new(0));
    let retried_hits = Arc::new(AtomicUsize::new(0));
    let rendered = run_metrics_test({
        let lone_hits = Arc::clone(&lone_hits);
        let retried_hits = Arc::clone(&retried_hits);
        async move {
            let ok_app = axum::Router::new().route(
                "/v1/chat/completions",
                axum::routing::post(|| async {
                    (
                        [(CONTENT_TYPE, "application/json")],
                        r#"{"id":"c1","usage":{"prompt_tokens":18,"completion_tokens":6}}"#,
                    )
                        .into_response()
                }),
            );
            let lone_cut_url = spawn_http_app(cut_json_app(lone_hits)).await;
            let retried_cut_url = spawn_http_app(cut_json_app(retried_hits)).await;
            let ok_url = spawn_http_app(ok_app).await;

            let cases = [
                (
                    "tenant-cut-stands",
                    vec![worker_with_model(&lone_cut_url, "m1")],
                    fast_retry_config(1),
                    StatusCode::BAD_GATEWAY,
                ),
                (
                    "tenant-cut-retried",
                    vec![
                        worker_with_model(&retried_cut_url, "m1"),
                        busy_worker(&ok_url, "m1"),
                    ],
                    fast_retry_config(2),
                    StatusCode::OK,
                ),
            ];
            for (tenant_name, workers, retry_config, expected_status) in cases {
                let router = least_busy_router(workers, retry_config);
                let tenant = named_tenant(tenant_name);
                let req: ChatCompletionRequest = serde_json::from_value(json!({
                    "model": "m1",
                    "messages": [{"role": "user", "content": "hi"}],
                }))
                .unwrap();
                let resp = router
                    .route_typed_request(None, Some(&tenant), req, "/v1/chat/completions", "m1")
                    .await;
                assert_eq!(resp.status(), expected_status, "{tenant_name}");
            }
        }
    });

    assert_eq!(lone_hits.load(AtomicOrdering::SeqCst), 1, "lone cut worker");
    assert_eq!(
        retried_hits.load(AtomicOrdering::SeqCst),
        1,
        "retried cut worker"
    );
    assert_has_line(
        &rendered,
        "smg_tenant_token_usage_outcomes_total{tenant=\"tenant-cut-stands\",model=\"m1\",endpoint=\"chat\",outcome=\"interrupted\"} 1",
    );
    assert!(
        !rendered
            .contains("tenant=\"tenant-cut-stands\",model=\"m1\",endpoint=\"chat\",token_type="),
        "{rendered}"
    );
    assert_has_line(
        &rendered,
        "smg_tenant_token_usage_outcomes_total{tenant=\"tenant-cut-retried\",model=\"m1\",endpoint=\"chat\",outcome=\"reported\"} 1",
    );
    assert_has_line(
        &rendered,
        "smg_tenant_tokens_total{tenant=\"tenant-cut-retried\",model=\"m1\",endpoint=\"chat\",token_type=\"input\"} 18",
    );
    assert!(
        !rendered.contains(
            "tenant=\"tenant-cut-retried\",model=\"m1\",endpoint=\"chat\",outcome=\"interrupted\""
        ),
        "{rendered}"
    );
}
