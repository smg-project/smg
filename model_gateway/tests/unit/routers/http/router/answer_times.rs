use std::{convert::Infallible, future::Future, time::Duration};

use http_body_util::BodyExt;
use openai_protocol::model_card::ModelCard;
use serde_json::{json, Value};
use smg_worker::test_support::no_health_check;
use tokio::sync::mpsc;
use tokio_stream::wrappers::ReceiverStream;
use tracing_subscriber::filter::LevelFilter;

use super::{
    tests::{streamed_request, streaming_router},
    *,
};
use crate::{
    config::types::PolicyConfig,
    middleware::RequestId,
    observability::{
        logging::test_support::{generation_lines, test_subscriber},
        metrics::test_support::render_with_recorder,
    },
    routers::{
        common::place_request::callers::limiting_tokens_on,
        grpc::backend_client::BasicWorkerBuilder,
    },
    tenant::TenantKey,
};

const ROLE: &str =
    "data: {\"choices\":[{\"delta\":{\"role\":\"assistant\",\"content\":\"\"}}]}\n\n";
const TEXT: &str = "data: {\"choices\":[{\"delta\":{\"content\":\"a\"}}]}\n\n";
const USAGE: &str =
    "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":7,\"completion_tokens\":9}}\n\n";
const JSON: &str = "application/json";
const STREAM: &str = "text/event-stream";
const PAUSE: Duration = Duration::from_millis(30);

fn rendered_by<F: Future<Output = ()>>(run: F) -> String {
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("a runtime");
    render_with_recorder(|| runtime.block_on(run))
}

/// A router over one worker, and what that worker's one answer writes. Its head leaves one
/// pause behind the request.
#[expect(
    clippy::disallowed_methods,
    reason = "test stub server lives for the duration of the test process"
)]
async fn router_and_its_workers_answer(
    content_type: &'static str,
) -> (Router, mpsc::Sender<&'static str>) {
    let (say, said) = mpsc::channel::<&'static str>(8);
    let said = Arc::new(parking_lot::Mutex::new(Some(said)));
    let app = axum::Router::new().fallback(axum::routing::any(move |_: Bytes| {
        let mut said = said.lock().take().expect("one request");
        async move {
            tokio::time::sleep(PAUSE).await;
            let first = said.recv().await;
            let written = stream::iter(first).chain(ReceiverStream::new(said));
            let body = Body::from_stream(written.map(Ok::<_, Infallible>));
            ([(CONTENT_TYPE, content_type)], body)
        }
    }));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("a port");
    let url = format!("http://{}", listener.local_addr().expect("its address"));
    tokio::spawn(async move {
        axum::serve(listener, app).await.expect("the worker");
    });
    let worker = BasicWorkerBuilder::new(url)
        .worker_type(WorkerType::Regular)
        .model(ModelCard::new("m1"))
        .health_config(no_health_check())
        .build();
    let router = streaming_router(PolicyConfig::RoundRobin, 1024 * 1024, vec![worker]);
    (router, say)
}

async fn chat(router: &Router, more: Value) -> Response {
    let mut written = json!({
        "model": "m1",
        "messages": [{"role": "user", "content": "hello"}],
    });
    let members = written.as_object_mut().expect("an object");
    members.extend(more.as_object().expect("members").clone());
    let request: ChatCompletionRequest = serde_json::from_value(written).expect("a chat request");
    let tenant = TenantRequestMeta::new(TenantKey::new("test-tenant"))
        .with_extension(RequestId("request".to_owned()));
    let routed = router.route_chat(None, &tenant, Arc::new(request), "m1");
    let response = routed.await;
    assert_eq!(response.status(), StatusCode::OK);
    response
}

fn stated(rendered: &str, series: &str, what: &str) -> Option<f64> {
    let line = format!(
        "{series}_{what}{{router_type=\"http\",backend_type=\"regular\",model=\"m1\",\
         endpoint=\"chat\"}} "
    );
    let value = rendered.lines().find_map(|read| read.strip_prefix(&line))?;
    Some(value.parse().expect("a number"))
}

#[test]
fn a_streamed_answers_times_run_from_the_send_to_its_first_text_and_its_end() {
    let rendered = rendered_by(async {
        let (router, say) = router_and_its_workers_answer(STREAM).await;
        limiting_tokens_on(&router.policy_registry);
        say.send(ROLE).await.expect("the worker");
        let mut body = chat(&router, json!({"stream": true})).await.into_body();
        for (reaches_the_client, next) in [(ROLE, TEXT), (TEXT, USAGE)] {
            let frame = body.frame().await.expect("a frame").expect("an event");
            assert_eq!(frame.into_data().expect("data"), reaches_the_client);
            tokio::time::sleep(PAUSE).await;
            say.send(next).await.expect("the worker");
        }
        drop(say);
        while body.frame().await.is_some() {}
    });

    let sum = |series: &str| stated(&rendered, series, "sum").expect(series);
    let (first, whole) = (
        sum("smg_router_ttft_seconds"),
        sum("smg_router_generation_duration_seconds"),
    );
    let pause = PAUSE.as_secs_f64();
    assert!(
        first >= 2.0 * pause,
        "from the send, past the role event: {first}"
    );
    assert!(whole - first >= pause, "{first} of {whole}");
    assert_eq!(sum("smg_router_time_to_first_token_seconds"), first);
    for series in [
        "smg_router_tpot_seconds",
        "smg_router_request_time_per_output_token_seconds",
    ] {
        let per_token = (whole - first) / 8.0;
        assert!(
            (sum(series) - per_token).abs() < 1e-6,
            "{series} beside {per_token}"
        );
    }
}

/// The metrics behind one chat whose worker writes `says` and no more.
fn rendered_by_answer(content_type: &'static str, says: &'static str, asked: &Value) -> String {
    rendered_by(async {
        let (router, say) = router_and_its_workers_answer(content_type).await;
        say.send(says).await.expect("the worker");
        drop(say);
        let answer = chat(&router, asked.clone()).await;
        let body = answer.into_body().collect().await.expect("the body");
        assert_eq!(body.to_bytes(), says);
    })
}

#[test]
fn an_answer_that_may_hide_its_first_token_has_its_whole_time_alone() {
    const WHOLE: &str = r#"{"choices":[{"message":{"content":"a"}}]}"#;
    for (content_type, says, asked) in [
        (JSON, WHOLE, json!({})),
        (
            STREAM,
            TEXT,
            json!({"stream": true, "include_reasoning": false}),
        ),
        (
            STREAM,
            TEXT,
            json!({"stream": true, "stream_reasoning": false}),
        ),
    ] {
        let rendered = rendered_by_answer(content_type, says, &asked);
        let count = |series| stated(&rendered, series, "count");
        assert_eq!(
            count("smg_router_generation_duration_seconds"),
            Some(1.0),
            "{asked}"
        );
        assert_eq!(count("smg_router_ttft_seconds"), None, "{asked}");
        assert_eq!(count("smg_router_tpot_seconds"), None, "{asked}");
    }
}

#[test]
fn a_completion_that_asks_for_its_prompt_back_has_no_first_token() {
    for max_tokens in [0, 8] {
        let rendered = rendered_by(async {
            let (router, say) = router_and_its_workers_answer(STREAM).await;
            let prompt = "data: {\"choices\":[{\"text\":\"hello\"}]}\n\n";
            say.send(prompt).await.expect("the worker");
            drop(say);
            let request = serde_json::from_value(json!({
                "model": "m1", "prompt": "hello", "stream": true,
                "echo": true, "max_tokens": max_tokens,
            }));
            let tenant = TenantRequestMeta::new(TenantKey::new("test-tenant"));
            let request = request.expect("a completion request");
            let answer = router.route_completion(None, &tenant, request, "m1").await;
            answer.into_body().collect().await.expect("the body");
        });
        let whole = "smg_router_generation_duration_seconds_count{router_type=\"http\"";
        assert!(rendered.contains(whole), "{max_tokens}: {rendered}");
        assert!(
            !rendered.contains("smg_router_ttft_seconds"),
            "{max_tokens}: {rendered}"
        );
    }
}

#[test]
fn a_collected_answer_that_says_it_failed_goes_on_unchanged_and_has_no_times() {
    let whole = |says| {
        let rendered = rendered_by_answer(JSON, says, &json!({}));
        stated(&rendered, "smg_router_generation_duration_seconds", "count")
    };
    for failure in [
        r#"{"error":{"message":"out of memory"}}"#,
        r#"{"type":"error","message":"out of memory"}"#,
        r#"{"object": "error", "message": "out of memory"}"#,
        r#"{"choices":[{"text":"a","finish_reason":"stop"},{"finish_reason":"failed"}]}"#,
        r#"{"text":"boom","meta_info":{"finish_reason":"error"}}"#,
        r#"{"text":"cut","meta_info":{"finish_reason":{"type":"abort"}}}"#,
        r#"[{"meta_info":{"finish_reason":"length"}},{"meta_info":{"finish_reason":"abort"}}]"#,
        r#"{"object":"\u0065rror","message":"out of memory"}"#,
        r#"{"error":"#,
    ] {
        assert_eq!(whole(failure), None, "{failure}");
    }
    for good in [
        r#"{"error":null,"choices":[{"text":"failed","finish_reason":"stop"}]}"#,
        r#"{"choices":[{"text":"an \"error\"","finish_reason":"length"}]}"#,
        r#"{"choices":[{"logprobs":{"content":[{"token":"error"}]},"finish_reason":"stop"}]}"#,
    ] {
        assert_eq!(whole(good), Some(1.0), "{good}");
    }
}

#[test]
fn an_answer_to_a_stream_request_that_is_no_event_stream_has_no_times() {
    let says = r#"{"error":{"message":"out of memory"}}"#;
    let rendered = rendered_by_answer(JSON, says, &json!({"stream": true}));
    let whole = "smg_router_generation_duration_seconds";
    assert_eq!(stated(&rendered, whole, "count"), None, "{rendered}");
}

#[test]
fn a_body_passed_on_unread_has_no_times() {
    let rendered = rendered_by(async {
        let (router, say) = router_and_its_workers_answer(STREAM).await;
        say.send(TEXT).await.expect("the worker");
        drop(say);
        let request = streamed_request(&[b"{\"stream\":true}"]);
        let passed_on = router.route_streaming_request(request, "/v1/chat/completions", false);
        let answer = passed_on.await.expect("the body goes on unread");
        let body = answer.into_body().collect().await.expect("the body");
        assert_eq!(body.to_bytes(), TEXT);
    });
    let requests = "smg_router_requests_total{router_type=\"http\"";
    assert!(rendered.contains(requests), "{rendered}");
    assert!(
        !rendered.contains("smg_router_generation_duration_seconds"),
        "{rendered}"
    );
}

#[test]
fn a_streams_usage_is_not_read_for_a_log_that_is_off() {
    let _subscriber = test_subscriber(LevelFilter::INFO);
    let says = format!("{TEXT}{USAGE}").leak();
    let rendered = rendered_by_answer(STREAM, says, &json!({"stream": true}));
    let count = |series| stated(&rendered, series, "count");
    assert_eq!(count("smg_router_ttft_seconds"), Some(1.0), "{rendered}");
    assert_eq!(count("smg_router_tpot_seconds"), None, "{rendered}");
}

#[test]
fn each_whole_answer_writes_one_generation_line_with_the_usage_its_worker_stated() {
    const COLLECTED: &str = r#"{"choices":[{"message":{"content":"a"}}],"usage":{"prompt_tokens":7,
        "completion_tokens":9,"prompt_tokens_details":{"cached_tokens":4}}}"#;
    const GENERATED: &str = r#"{"text":"a","meta_info":{"finish_reason":{"type":"stop"},
        "prompt_tokens":7,"completion_tokens":9}}"#;
    const SAMPLE: &str = "data: {\"index\":0,\"text\":\"a\",\"meta_info\":{\"finish_reason\":\
        {\"type\":\"stop\"},\"prompt_tokens\":7,\"completion_tokens\":9}}\n\n";
    const MESSAGE: &str = "data: {\"type\":\"message_start\",\"message\":{\"usage\":\
        {\"input_tokens\":3,\"cache_read_input_tokens\":4,\"output_tokens\":0}}}\n\n\
        data: {\"type\":\"message_delta\",\"usage\":{\"output_tokens\":9}}\n\n";
    const NO_PROMPT: &str =
        "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":0,\"completion_tokens\":9}}\n\n";
    const FAILED: &str = "data: {\"error\":{\"message\":\"out of memory\"}}\n\n";
    let with_usage: &'static str = format!("{TEXT}{USAGE}").leak();
    let (counted, cached) = ([Some(7), None, Some(9)], [Some(7), Some(4), Some(9)]);
    let cases = [
        ("chat", STREAM, with_usage, Some((true, counted))),
        ("chat", STREAM, TEXT, Some((true, [None; 3]))),
        (
            "chat",
            STREAM,
            NO_PROMPT,
            Some((false, [Some(0), None, Some(9)])),
        ),
        ("chat", STREAM, FAILED, None),
        ("chat", JSON, COLLECTED, Some((false, cached))),
        (
            "chat",
            JSON,
            r#"{"error":{"message":"out of memory"}}"#,
            None,
        ),
        ("messages", STREAM, MESSAGE, Some((false, cached))),
        ("generate", JSON, GENERATED, Some((false, counted))),
        // One of several samples: its frames do not tell the prompts apart, so none is counted.
        (
            "generate",
            STREAM,
            SAMPLE,
            Some((true, [None, None, Some(9)])),
        ),
    ];

    let written = generation_lines();
    rendered_by(async {
        for (nth, (endpoint, content_type, says, _)) in cases.iter().enumerate() {
            let (router, say) = router_and_its_workers_answer(content_type).await;
            say.send(says).await.expect("the worker");
            drop(say);
            let caller = TenantRequestMeta::new(TenantKey::new("test-tenant"))
                .with_extension(RequestId(format!("request-{nth}")));
            let asked = json!({
                "model": "m1", "stream": *content_type == STREAM, "max_tokens": 9, "text": "hello",
                "messages": [{"role": "user", "content": "hello"}],
            });
            let answer = match *endpoint {
                "chat" => {
                    let request = serde_json::from_value(asked).expect("a chat request");
                    let request: Arc<ChatCompletionRequest> = Arc::new(request);
                    router.route_chat(None, &caller, request, "m1").await
                }
                "messages" => {
                    let request =
                        Arc::new(serde_json::from_value(asked).expect("a message request"));
                    router.route_messages(None, &caller, request, "m1").await
                }
                _ => {
                    let request = serde_json::from_value(asked).expect("a generate request");
                    router.route_generate(None, &caller, request, "m1").await
                }
            };
            let body = answer.into_body().collect().await.expect("the body");
            assert_eq!(
                body.to_bytes(),
                *says,
                "the client reads the worker's answer"
            );
        }
    });

    let mut lines = written.read().into_iter();
    for (nth, (endpoint, _, _, logged)) in cases.iter().enumerate() {
        let Some((timed, [input, cached, output])) = logged else {
            continue;
        };
        let line = lines.next().expect("a line for each whole answer");
        assert_eq!(line["message"], "generation finished");
        assert_eq!(line["request_id"], format!("request-{nth}"), "{line}");
        assert_eq!(
            (&line["model"], &line["endpoint"]),
            (&json!("m1"), &json!(endpoint))
        );
        assert_eq!(line["ttft_us"].is_u64(), *timed, "{line}");
        assert!(line["duration_us"].is_u64(), "{line}");
        for (field, count) in [
            ("input_tokens", input),
            ("cached_tokens", cached),
            ("output_tokens", output),
        ] {
            assert_eq!(line[field].as_u64(), *count, "{field} of {line}");
        }
    }
    assert_eq!(lines.next(), None, "a failed answer writes no line");
}
