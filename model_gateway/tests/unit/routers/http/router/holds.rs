//! The route drops the load guard after reading a whole reply. A stream keeps the guard until the
//! client drops the body. In the hold tests the router must report the first chat's end by the time
//! the client finishes reading its reply.

use std::{
    cell::Cell,
    sync::atomic::{AtomicUsize, Ordering},
};

use axum::http::header::{CONTENT_LENGTH, RETRY_AFTER};
use http_body_util::BodyExt;
use openai_protocol::model_card::ModelCard;
use serde_json::{json, Value};
use smg_grand_central::{
    document::PolicySpec,
    engine::{AdmissionResult, Refusal, TEXT_BYTES_PER_TOKEN},
};
use smg_worker::test_support::no_health_check;
use tokio::sync::Notify;

use super::{
    realtime_sessions::holding_on,
    tests::{plain_worker, streaming_router_with_registry, Wrapper},
    *,
};
use crate::{
    config::types::PolicyConfig,
    observability::cache_trace,
    routers::{
        common::placement::{
            hold::{engine_under, holding_spec, lending_engine_under, limited_spec, until},
            tests::engine_registry,
        },
        grpc::backend_client::BasicWorkerBuilder,
    },
    tenant::TenantKey,
};

const CHUNK: &str = "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"a\"}}]}\n\n";

const DONE: &str = "data: [DONE]\n\n";

/// The token tests rely on `notify_one` releasing the oldest waiting reply first.
#[expect(
    clippy::disallowed_methods,
    reason = "test stub server lives for the duration of the test process"
)]
pub(super) async fn holding_worker() -> (String, Arc<AtomicUsize>, Arc<Notify>) {
    let (taken, let_go) = (Arc::new(AtomicUsize::new(0)), Arc::new(Notify::new()));
    let (seen, gate) = (Arc::clone(&taken), Arc::clone(&let_go));
    let answer = move |body: Bytes| {
        let (seen, gate) = (Arc::clone(&seen), Arc::clone(&gate));
        async move {
            let asked: Value = serde_json::from_slice(&body).expect("a chat request");
            seen.fetch_add(1, Ordering::SeqCst);
            if asked["stream"] == json!(true) {
                let end = stream::once(async move {
                    gate.notified().await;
                    DONE
                });
                let frames = stream::iter([CHUNK]).chain(end).map(Ok::<_, Infallible>);
                let head = [(CONTENT_TYPE, "text/event-stream")];
                (head, Body::from_stream(frames)).into_response()
            } else {
                gate.notified().await;
                let head = [(CONTENT_TYPE, "application/json")];
                (head, r#"{"choices":[]}"#).into_response()
            }
        }
    };
    let answers = axum::Router::new().route("/v1/chat/completions", axum::routing::post(answer));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await;
    let listener = listener.expect("a loopback port");
    let address = listener.local_addr().expect("the port's address");
    tokio::spawn(async move {
        let served = axum::serve(listener, answers).await;
        served.expect("the stub serves");
    });
    (format!("http://{address}"), taken, let_go)
}

pub(super) fn asking(content: &str, streamed: bool) -> ChatCompletionRequest {
    let written = json!({
        "model": "m",
        "stream": streamed,
        "messages": [{"role": "user", "content": content}],
    });
    serde_json::from_value(written).expect("a chat request")
}

async fn sent(router: &Router, request: ChatCompletionRequest) -> Response {
    let tenant = TenantRequestMeta::new(TenantKey::new("test-tenant"));
    let answer = router.route_chat(None, &tenant, Arc::new(request), UNKNOWN_MODEL_ID);
    answer.await
}

pub(super) async fn chat(router: &Router, streamed: bool) -> Response {
    sent(router, asking("hello", streamed)).await
}

pub(super) fn line(router: &Router) -> Vec<(f64, f64)> {
    let engine = router.policy_registry.engine().expect("an engine");
    let mut lines = Vec::new();
    engine.admission_load_limits(|line| lines.push((line.used, line.ceiling)));
    lines
}

/// A chat that passes on its ticket counts once, as held.
fn counted(router: &Router) -> (u64, u64) {
    let engine = router.policy_registry.engine().expect("an engine");
    let (mut passed, mut held) = (0, 0);
    engine.admission_counts(|count| match count.result {
        AdmissionResult::Passed => passed += count.count,
        AdmissionResult::Held => held += count.count,
        _ => {}
    });
    (passed, held)
}

/// For streaming replies, wait for the head at the client before starting the second chat.
/// If the send counted until a worker report, the wait for that chat at the worker would time out.
async fn a_held_chat_passes_at_the_end_of_the_chat_ahead(streamed: bool) {
    let (url, taken, let_go) = holding_worker().await;
    let workers = vec![plain_worker(&url)];
    let router = streaming_router_with_registry(Arc::new(engine_registry()), 1024 * 1024, workers);
    holding_on(&router, 60_000).await;
    let at_worker = || taken.load(Ordering::SeqCst);
    let answered = Cell::new(false);
    let open = || at_worker() == 1 && (answered.get() || !streamed);

    let ahead = async {
        let answer = chat(&router, streamed).await;
        assert_eq!(answer.status(), StatusCode::OK);
        answered.set(true);
        let read = answer.into_body().collect().await;
        read.expect("the answer to its end");
        assert_eq!(
            at_worker(),
            1,
            "the held chat is at no worker ahead of this end"
        );
    };
    let behind = async {
        until("the first chat's open answer", open).await;
        let answer = chat(&router, streamed).await;
        assert_eq!(answer.status(), StatusCode::OK);
        let read = answer.into_body().collect().await;
        read.expect("the answer to its end");
    };
    let steps = async {
        until("the first chat's open answer", open).await;
        assert_eq!(
            line(&router),
            [(1.0, 1.0)],
            "the first chat's send fills the load limit"
        );
        until("the second chat's ticket", || counted(&router) == (1, 1)).await;
        assert_eq!(at_worker(), 1, "a held chat reaches no worker");
        assert_eq!(
            line(&router),
            [(1.0, 1.0)],
            "the load limit counts the first chat alone"
        );
        let_go.notify_one();
        until("the held chat at its worker", || at_worker() == 2).await;
        until("the first chat's send left the load limit", || {
            line(&router) == [(1.0, 1.0)]
        })
        .await;
        let_go.notify_one();
    };
    tokio::join!(ahead, behind, steps);
    let no_send = || line(&router) == [(0.0, 1.0)];
    until("a load limit that reads no send", no_send).await;
    assert_eq!(counted(&router), (1, 1), "a turn's pass counts no more");
}

#[tokio::test]
async fn a_held_chat_passes_where_the_whole_answer_ahead_of_it_ends() {
    a_held_chat_passes_at_the_end_of_the_chat_ahead(false).await;
}

#[tokio::test]
async fn a_held_chat_passes_where_the_stream_ahead_of_it_ends() {
    a_held_chat_passes_at_the_end_of_the_chat_ahead(true).await;
}

pub(super) fn streamed_chat() -> Request {
    streamed(&asking("hello", false))
}

pub(super) fn streamed(chat: &ChatCompletionRequest) -> Request {
    let body = serde_json::to_vec(chat).expect("a chat's bytes");
    let request = Request::builder()
        .method(Method::POST)
        .uri("/v1/chat/completions")
        .header(CONTENT_TYPE, "application/json")
        .header(CONTENT_LENGTH, body.len());
    request.body(Body::from(body)).expect("a request")
}

pub(super) fn engine_rows(router: &Router, row: &str) -> u64 {
    let engine = router.policy_registry.engine().expect("an engine");
    let mut page = String::new();
    engine.render_series(&mut page);
    let counts = page.lines().filter(|line| line.starts_with(row));
    let count = |line: &str| line.rsplit_once(' ').map(|(_, count)| count.parse::<u64>());
    counts
        .map(|line| count(line).expect("a row's count").expect("a count"))
        .sum()
}

fn refusals(router: &Router) -> (u64, u64) {
    let engine = router.policy_registry.engine().expect("an engine");
    let mut full = 0;
    engine.admission_counts(|count| {
        if count.result == AdmissionResult::Full {
            full += count.count;
        }
    });
    let shed = r#"smg_policy_sheds_total{reason="flow-limit",name="admission"} "#;
    (full, engine_rows(router, shed))
}

fn limited(router: &Router) -> (u64, u64) {
    let refused = concat!(
        r#"smg_policy_admission_rate_limit_requests_total"#,
        r#"{admission="batch",rate_limit="0",result="refused""#,
    );
    (
        engine_rows(router, refused),
        engine_rows(router, "smg_policy_sheds_total{"),
    )
}

pub(super) async fn with_rows<T>(series: &str, work: impl Future<Output = T>) -> (T, Vec<String>) {
    let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
    let mut work = std::pin::pin!(work);
    let polled = std::future::poll_fn(|context| {
        let poll = || Future::poll(work.as_mut(), context);
        ::metrics::with_local_recorder(&recorder, poll)
    });
    let output = polled.await;
    let page = recorder.handle().render();
    let rows = page.lines().filter(|line| line.starts_with(series));
    (output, rows.map(str::to_owned).collect())
}

async fn told(answer: Response) -> ((StatusCode, String, Bytes), u64) {
    let code = extract_error_code_from_response(&answer).to_owned();
    let retry_after = answer.headers().get(RETRY_AFTER).expect("a retry hint");
    let retry_after = retry_after.to_str().expect("a hint's text").parse();
    let status = answer.status();
    let body = answer.into_body().collect().await;
    let body = body.expect("the answer's body").to_bytes();
    (
        (status, code, body),
        retry_after.expect("a hint in seconds"),
    )
}

pub(super) fn rows_of(rows: &[String], family: &str) -> Vec<String> {
    let counted = rows.iter().filter(|row| row.starts_with(family));
    counted.cloned().collect()
}

/// The unread body leaves the model `unknown`. Only the model label may differ on the
/// request and error rows. The streamed refusal counts the body path but no upstream response.
pub(super) fn counted_alike(on_streamed: &[String], on_buffered: &[String], buffered_model: &str) {
    let (unread, named) = (r#"model="unknown""#, format!(r#"model="{buffered_model}""#));
    for family in [
        "smg_router_requests_total{",
        "smg_router_request_errors_total{",
    ] {
        let (streamed, buffered) = (rows_of(on_streamed, family), rows_of(on_buffered, family));
        assert!(
            streamed.len() == 1 && streamed[0].ends_with(" 1") && streamed[0].contains(unread),
            "{streamed:?}"
        );
        assert!(
            buffered.len() == 1 && buffered[0].contains(&named),
            "{buffered:?}"
        );
        assert_eq!(streamed[0].replace(unread, &named), buffered[0], "{family}");
    }
    let body_path =
        r#"smg_router_request_body_path_total{path="streamed",reason="pure_forward"} 1"#;
    assert_eq!(
        rows_of(on_streamed, "smg_router_request_body_path_total{"),
        [body_path]
    );
    let router_rows = rows_of(on_streamed, "smg_router_");
    assert_eq!(router_rows.len(), 3, "no other router row: {router_rows:?}");
}

async fn refused_alike_on_both_paths(
    router: &Router,
    decided: fn(&Router) -> (u64, u64),
    code: &str,
) -> Vec<String> {
    let before = decided(router);
    let streamed = async {
        let streamed =
            router.route_streaming_request(streamed_chat(), "/v1/chat/completions", false);
        match streamed.await {
            Ok(answer) => (answer, false),
            Err(_) => (chat(router, false).await, true),
        }
    };
    let ((streamed, handed_back), on_streamed) = with_rows("smg_router_", streamed).await;
    let once = (before.0 + 1, before.1 + 1);
    assert_eq!(decided(router), once, "one refused chat");
    assert!(!handed_back, "the engine is asked once");
    let (buffered, on_buffered) = with_rows("smg_router_", chat(router, false)).await;
    let twice = (before.0 + 2, before.1 + 2);
    assert_eq!(decided(router), twice, "a buffered chat is decided once");

    let (streamed, first_hint) = told(streamed).await;
    assert_eq!(
        (streamed.0, streamed.1.as_str()),
        (StatusCode::TOO_MANY_REQUESTS, code)
    );
    let (buffered, second_hint) = told(buffered).await;
    assert_eq!(streamed, buffered, "one refusal's answer on both paths");
    assert!(
        0 < second_hint && second_hint <= first_hint,
        "{first_hint}, {second_hint}"
    );
    counted_alike(&on_streamed, &on_buffered, UNKNOWN_MODEL_ID);
    on_streamed
}

#[tokio::test]
async fn a_streamed_chat_a_full_hold_refuses_is_decided_and_counted_once() {
    let (url, taken, let_go) = holding_worker().await;
    let workers = vec![plain_worker(&url)];
    let mut router =
        streaming_router_with_registry(Arc::new(engine_registry()), 1024 * 1024, workers);
    router.retry_config.max_retries = 1;
    holding_on(&router, 60_000).await;
    let at_worker = || taken.load(Ordering::SeqCst) == 1;
    let ahead = async {
        let answer = chat(&router, false).await;
        assert_eq!(answer.status(), StatusCode::OK);
    };
    let held = async {
        until("the first chat at its worker", at_worker).await;
        let answer = chat(&router, false).await;
        assert_eq!(answer.status(), StatusCode::OK);
    };
    let refused = async {
        until("the second chat's ticket", || counted(&router) == (1, 1)).await;
        refused_alike_on_both_paths(&router, refusals, placement::HOLD_FULL_CODE).await;
        let_go.notify_one();
        until("the held chat at its worker", || {
            taken.load(Ordering::SeqCst) == 2
        })
        .await;
        let_go.notify_one();
    };
    tokio::join!(ahead, held, refused);
}

#[tokio::test]
async fn a_streamed_chat_a_limit_refuses_is_decided_and_counted_once() {
    let (url, _taken, let_go) = holding_worker().await;
    let workers = vec![worker_of(&url, "m")];
    let mut router =
        streaming_router_with_registry(Arc::new(engine_registry()), 1024 * 1024, workers);
    router.retry_config.max_retries = 1;
    let document = PolicySpec::preset("round_robin").expect("a stock preset");
    let limits = json!([{ "by": "admission", "requests_per_minute": 1, "mode": "enforce" }]);
    let document = limited_spec(document, limits);
    let engine = engine_under(&router.worker_registry, &document);
    router.policy_registry.set_engine(engine);
    tokio::task::yield_now().await;
    let_go.notify_one();
    let served = router.route_streaming_request(streamed_chat(), "/v1/chat/completions", false);
    let (served, on_served) = with_rows("smg_router_", served).await;
    assert_eq!(served.expect("a streamed answer").status(), StatusCode::OK);
    let refused =
        refused_alike_on_both_paths(&router, limited, placement::POLICY_RATE_LIMIT_CODE).await;
    let requests = "smg_router_requests_total{";
    assert_eq!(rows_of(&refused, requests), rows_of(&on_served, requests));
}

const WAIT_MS: u32 = 2_000;

pub(super) fn place_ahead(router: &Router) -> placement::Placed {
    let (workers, policies) = (&router.worker_registry, &router.policy_registry);
    placement::OwnPlacer(policies.engine())
        .select_single(
            workers,
            policies,
            "m",
            RoutingPool::HttpRegular,
            None,
            PlacementInputs::default(),
            placement::Stated::nothing,
        )
        .expect("the load limit has room")
}

/// Pause time so `other` registers before the ticket expires, making the model ambiguous.
async fn handed_back_by_a_second_model(
    router: &Router,
    other_url: &str,
    model: &str,
) -> (TenantRequestMeta, ChatCompletionRequest, placement::Placed) {
    holding_on(router, WAIT_MS).await;
    let ahead = place_ahead(router);
    let mut chat = asking("hello", false);
    chat.model = model.to_owned();
    let mut chat = streamed(&chat);
    let caller = TenantRequestMeta::new(TenantKey::new("test-tenant"));
    chat.extensions_mut().insert(caller);
    let waiting = router.route_streaming_request(chat, "/v1/chat/completions", false);
    let registered = async {
        until("the streamed chat's ticket", || counted(router) == (1, 1)).await;
        let other = worker_of(other_url, "other");
        router.worker_registry.register_or_replace(Arc::new(other));
    };
    let ((handed_back, rows), ()) = tokio::join!(with_rows("smg_router_", waiting), registered);
    let handed_back = handed_back.expect_err("the chat goes back to be read");
    let body_path =
        r#"smg_router_request_body_path_total{path="buffered",reason="model_ambiguous"} 1"#;
    assert_eq!(rows, [body_path]);
    let caller = handed_back.extensions().get::<TenantRequestMeta>().cloned();
    let body = handed_back
        .into_body()
        .collect()
        .await
        .expect("the unread body");
    let chat = serde_json::from_slice(&body.to_bytes()).expect("the chat's whole body");
    (caller.expect("the chat's caller"), chat, ahead)
}

#[tokio::test(start_paused = true)]
async fn a_refusal_handed_back_is_answered_where_the_body_names_its_model() {
    let mut router =
        streaming_router_with_registry(Arc::new(engine_registry()), 1024 * 1024, vec![]);
    router.retry_config.max_retries = 1;
    let worker = worker_of("http://127.0.0.1:9", "m");
    router.worker_registry.register_or_replace(Arc::new(worker));
    let refused = handed_back_by_a_second_model(&router, "http://127.0.0.1:10", "m");
    let (caller, chat, _ahead) = refused.await;
    let started = tokio::time::Instant::now();
    let model = chat.model.clone();
    let typed = router.route_chat(None, &caller, Arc::new(chat), &model);
    let (answer, rows) = with_rows("smg_router_", typed).await;
    assert_eq!(counted(&router), (1, 1), "the chat takes one ticket");
    assert!(
        started.elapsed() < Duration::from_millis(WAIT_MS.into()),
        "one wait"
    );
    let ((status, code, _), retry_after) = told(answer).await;
    assert_eq!(
        (status, code.as_str()),
        (StatusCode::TOO_MANY_REQUESTS, placement::HOLD_TIMEOUT_CODE)
    );
    assert_eq!(retry_after, 3, "the admission's hint");
    for family in [
        "smg_router_requests_total{",
        "smg_router_request_errors_total{",
    ] {
        let counted: Vec<&String> = rows.iter().filter(|row| row.starts_with(family)).collect();
        assert!(
            counted.len() == 1 && counted[0].contains(r#"model="m""#),
            "{counted:?}"
        );
        assert!(counted[0].ends_with(" 1"), "{counted:?}");
    }
}

#[tokio::test(start_paused = true)]
async fn a_refusal_handed_back_is_dropped_where_the_body_names_another_model() {
    let (url, taken, let_go) = holding_worker().await;
    let mut router =
        streaming_router_with_registry(Arc::new(engine_registry()), 1024 * 1024, vec![]);
    router.retry_config.max_retries = 1;
    let worker = worker_of("http://127.0.0.1:9", "m");
    router.worker_registry.register_or_replace(Arc::new(worker));
    let (caller, chat, _ahead) = handed_back_by_a_second_model(&router, &url, "other").await;
    assert_eq!(chat.model, "other", "the body as it was sent");
    let_go.notify_one();
    let model = chat.model.clone();
    let answer = router
        .route_chat(None, &caller, Arc::new(chat), &model)
        .await;
    assert_eq!(answer.status(), StatusCode::OK);
    assert_eq!(
        taken.load(Ordering::SeqCst),
        1,
        "the chat reaches the other model's worker"
    );
}

#[tokio::test(start_paused = true)]
async fn a_handed_back_refusal_keeps_its_verdict_and_counts_its_shed_where_answered() {
    let (url, taken, let_go) = holding_worker().await;
    let mut router =
        streaming_router_with_registry(Arc::new(engine_registry()), 1024 * 1024, vec![]);
    router.retry_config.max_retries = 1;
    for (model, at) in [("m", "http://127.0.0.1:9"), ("other", url.as_str())] {
        let worker = worker_of(at, model);
        router.worker_registry.register_or_replace(Arc::new(worker));
    }
    let engine = engine_under(&router.worker_registry, &holding_spec(60_000, false));
    router.policy_registry.set_engine(engine);
    tokio::task::yield_now().await;
    let_go.notify_one();
    let limited = Refusal::Limit { retry_after: None };
    let saturated = placement::SingleMiss::Shed("not-overloaded");
    let typed =
        placement::SingleMiss::Unnamed(Some(Box::new(placement::Unnamed::Typed(limited, None))));
    for (miss, names, leaves, status, sheds) in [
        (saturated.clone(), "other", false, StatusCode::OK, 0),
        (saturated, "m", false, StatusCode::SERVICE_UNAVAILABLE, 1),
        (typed, "m", true, StatusCode::TOO_MANY_REQUESTS, 0),
    ] {
        let mut chat = asking("hello", false);
        chat.model = names.to_owned();
        let mut request = streamed(&chat);
        let caller = TenantRequestMeta::new(TenantKey::new("test-tenant"));
        request.extensions_mut().insert(caller);
        let answered = async {
            let refusal = router.selection_refusal("m", "m", None, miss);
            HandedBack::carry_refusal(&mut request, "m", refusal);
            if leaves {
                let left = router.worker_registry.remove_by_url("http://127.0.0.1:9");
                assert!(left.is_some(), "m's worker leaves");
            }
            let caller = request.extensions().get::<TenantRequestMeta>().cloned();
            let caller = caller.expect("the chat's caller");
            router
                .route_chat(None, &caller, Arc::new(chat), names)
                .await
        };
        let (answer, rows) = with_rows("smg_worker_overload_shed", answered).await;
        assert_eq!(answer.status(), status, "{names}");
        assert_eq!(rows.len(), sheds, "{names}: {rows:?}");
        assert!(rows.iter().all(|row| row.ends_with(" 1")), "{rows:?}");
    }
    assert_eq!(taken.load(Ordering::SeqCst), 1, "the other model's worker");
}

#[tokio::test(start_paused = true)]
async fn a_retryable_refusal_handed_back_is_answered_without_a_retry() {
    let mut router =
        streaming_router_with_registry(Arc::new(engine_registry()), 1024 * 1024, vec![]);
    router.retry_config.max_retries = 2;
    let (url, taken, let_go) = holding_worker().await;
    let_go.notify_one();
    let worker = worker_of(&url, "m");
    router.worker_registry.register_or_replace(Arc::new(worker));
    let engine = engine_under(&router.worker_registry, &holding_spec(60_000, false));
    router.policy_registry.set_engine(engine);
    tokio::task::yield_now().await;
    let mut request = streamed(&asking("hello", false));
    request
        .extensions_mut()
        .insert(TenantRequestMeta::new(TenantKey::new("test-tenant")));
    let refusal = SelectionRefusal::Ready(pool_unavailable("No eligible workers in InferencePool"));
    HandedBack::carry_refusal(&mut request, "m", refusal);
    let caller = request.extensions().get::<TenantRequestMeta>().cloned();
    let caller = caller.expect("the chat's caller");
    let mut chat = asking("hello", false);
    chat.model = "m".to_owned();
    let answer = router.route_chat(None, &caller, Arc::new(chat), "m").await;
    let code = extract_error_code_from_response(&answer).to_owned();
    let answered = (answer.status(), code.as_str());
    let carried = (
        StatusCode::SERVICE_UNAVAILABLE,
        "inference_pool_unavailable",
    );
    assert_eq!(answered, carried);
    assert_eq!(taken.load(Ordering::SeqCst), 0, "no second placement");
}

#[expect(
    clippy::disallowed_methods,
    reason = "test stub server lives for the duration of the test process"
)]
async fn capturing_worker(status: StatusCode) -> (String, Arc<parking_lot::Mutex<Vec<Value>>>) {
    let seen = Arc::new(parking_lot::Mutex::new(Vec::new()));
    let capture = Arc::clone(&seen);
    let answer = move |body: Bytes| {
        let capture = Arc::clone(&capture);
        async move {
            let parsed: Value = serde_json::from_slice(&body).expect("a JSON request body");
            capture.lock().push(parsed);
            (
                status,
                [(CONTENT_TYPE, "application/json")],
                r#"{"choices":[]}"#,
            )
                .into_response()
        }
    };
    let app = axum::Router::new()
        .route("/v1/chat/completions", axum::routing::post(answer.clone()))
        .route("/generate", axum::routing::post(answer));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("a loopback port");
    let address = listener.local_addr().expect("the port's address");
    tokio::spawn(async move {
        axum::serve(listener, app).await.expect("the stub serves");
    });
    (format!("http://{address}"), seen)
}

async fn holding_rpm_on(router: &Router, rpm: u32) {
    let spec: PolicySpec = serde_json::from_value(json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "tenants": { "*": { "max_priority": 100 } },
        "profiles": { "p": { "filter": ["healthy"], "pick": "round-robin" } },
        "admissions": {
            "batch": {
                "share": 1.0,
                "load_limits": { "single": [{ "limit": 1, "metrics": [{ "name": "sent.requests" }] }] },
                "rate_limits": [{ "by": "tenant", "requests_per_minute": rpm, "mode": "enforce" }],
                "scheduler": {
                    "retry_after_s": { "min": 3, "max": 3 },
                    "queues": [{ "priority": 0, "size": 1, "timeout_ms": 60_000 }],
                },
            }
        },
        "bindings": [{ "match": { "model": "*" }, "profile": "p", "admission": "batch" }],
    }))
    .expect("a holding rate-limit policy spec");
    let engine = engine_under(&router.worker_registry, &spec);
    router.policy_registry.set_engine(engine);
    tokio::task::yield_now().await;
}

fn place_ahead_for_model(router: &Router, model: &str, tenant: &str) -> placement::Placed {
    let (workers, policies) = (&router.worker_registry, &router.policy_registry);
    let caller = TenantRequestMeta::new(TenantKey::new(tenant));
    let stated = policies
        .callers()
        .states(placement::Stated::nothing(), Some(&caller));
    placement::OwnPlacer(policies.engine())
        .select_single(
            workers,
            policies,
            model,
            RoutingPool::HttpRegular,
            None,
            PlacementInputs::default(),
            || stated,
        )
        .expect("the load limit has room")
}

fn place_ahead_for(router: &Router, tenant: &str) -> placement::Placed {
    place_ahead_for_model(router, "m", tenant)
}

async fn wait_and_hand_back(
    router: &Router,
    mut request: Request,
    route: &'static str,
    tenant: &str,
    on_ticket: impl FnOnce() + Send,
) -> (TenantRequestMeta, Bytes, Vec<String>) {
    request
        .extensions_mut()
        .insert(TenantRequestMeta::new(TenantKey::new(tenant)));
    let ahead = place_ahead_for(router, "auth:ahead");
    let waiting = router.route_streaming_request(request, route, false);
    let mutate = async move {
        until("the streamed request's ticket", || {
            counted(router) == (1, 1)
        })
        .await;
        on_ticket();
        drop(ahead);
    };
    let ((handed_back, rows), ()) = tokio::join!(with_rows("smg_router_", waiting), mutate);
    let handed_back = handed_back.expect_err("the request goes back to be read");
    let caller = handed_back
        .extensions()
        .get::<TenantRequestMeta>()
        .cloned()
        .expect("the request's caller");
    let body = handed_back
        .into_body()
        .collect()
        .await
        .expect("the unread body")
        .to_bytes();
    (caller, body, rows)
}

#[tokio::test]
async fn a_placement_handed_back_by_a_second_model_is_reused_without_double_charging_rate_limit() {
    let (url_m, seen_m) = capturing_worker(StatusCode::OK).await;
    let (url_other, seen_other) = capturing_worker(StatusCode::OK).await;
    let mut router = streaming_router_with_registry(
        Arc::new(engine_registry()),
        1024 * 1024,
        vec![worker_of(&url_m, "m")],
    );
    router.retry_config.max_retries = 1;
    holding_rpm_on(&router, 1).await;

    let mut chat = asking("hello", false);
    chat.model = "m".to_owned();
    let (caller, body, rows) = wait_and_hand_back(
        &router,
        streamed(&chat),
        "/v1/chat/completions",
        "auth:caller",
        || {
            router
                .worker_registry
                .register_or_replace(Arc::new(worker_of(&url_other, "other")));
        },
    )
    .await;
    assert_eq!(
        rows,
        [r#"smg_router_request_body_path_total{path="buffered",reason="model_ambiguous"} 1"#]
    );
    let booking_held = line(&router);

    let chat: ChatCompletionRequest = serde_json::from_slice(&body).expect("the chat body");
    let (answer, decisions) = cache_trace::scope(true, async {
        let answer = router.route_chat(None, &caller, Arc::new(chat), "m").await;
        (answer, cache_trace::captured_selections())
    })
    .await;
    assert_eq!(answer.status(), StatusCode::OK);
    assert_eq!(
        booking_held,
        [(1.0, 1.0)],
        "the admitted booking stays held across handback"
    );
    assert!(decisions.is_empty(), "no second placement: {decisions:?}");
    let _ = answer.into_body().collect().await.expect("the answer body");
    assert_eq!(
        router
            .worker_registry
            .get_by_url(&url_m)
            .expect("m worker")
            .load(),
        0
    );
    until("a load limit that reads no send", || {
        line(&router) == [(0.0, 1.0)]
    })
    .await;
    assert_eq!(seen_m.lock().len(), 1);
    assert!(seen_other.lock().is_empty());

    let second_caller = TenantRequestMeta::new(TenantKey::new("auth:caller"));
    let second = router
        .route_chat(None, &second_caller, Arc::new(asking("second", false)), "m")
        .await;
    assert_eq!(second.status(), StatusCode::TOO_MANY_REQUESTS);
    assert_eq!(
        extract_error_code_from_response(&second),
        placement::POLICY_RATE_LIMIT_CODE
    );
}

#[tokio::test]
async fn selection_reregistration_on_a_pending_ticket_binds_the_resumed_turn() {
    use openai_protocol::worker::WorkerStatus;
    use smg_worker::test_support::tracked_http_gate;

    let url = "http://127.0.0.1:9";
    let router = streaming_router_with_registry(
        Arc::new(engine_registry()),
        1024 * 1024,
        vec![worker_of(url, "m")],
    );
    holding_rpm_on(&router, 1).await;
    let registry = &router.worker_registry;
    let before = registry.get_routing_snapshot("m");
    let worker = &before.pool(RoutingPool::HttpRegular)[0];
    let original = tracked_http_gate(before.routing(), worker);
    let (caller, _, _) = wait_and_hand_back(
        &router,
        streamed_chat(),
        "/v1/chat/completions",
        "auth:caller",
        || {
            registry
                .remove_by_url(url)
                .expect("the original registration");
            worker.set_status(WorkerStatus::Ready);
            registry
                .register(Arc::clone(worker))
                .expect("a fresh registration");
            registry.register_or_replace(Arc::new(worker_of("http://127.0.0.1:10", "other")));
        },
    )
    .await;

    let after = registry.get_routing_snapshot("m");
    let fresh = tracked_http_gate(after.routing(), worker);
    let carried = caller.extension::<HandedBack>().expect("a handback");
    let (Some(HandedBackOutcome::Placed(selected)), wait) = carried.take_outcome() else {
        panic!("the resumed turn should place before handing back");
    };
    assert!(Arc::ptr_eq(selected.target().worker(), worker));
    assert!(!Arc::ptr_eq(original, fresh));
    assert!(Arc::ptr_eq(selection::gate(&selected), fresh));
    assert!(Arc::clone(original).try_reserve().is_none());
    assert!(Arc::clone(fresh).try_reserve().is_some());
    assert_eq!(
        counted(&router),
        (1, 1),
        "the ticket paid for the resumed turn"
    );
    drop((selected, wait));
    until("the unsent booking is released", || {
        line(&router) == [(0.0, 1.0)]
    })
    .await;
}

#[tokio::test]
async fn typed_handback_cannot_send_to_a_new_registration_of_the_same_worker() {
    for rate_limited in [false, true] {
        stale_handback(rate_limited).await;
    }
}

async fn stale_handback(rate_limited: bool) {
    use smg_worker::test_support::tracked_http_gate;

    let (url, seen) = capturing_worker(StatusCode::OK).await;
    let mut router = streaming_router_with_registry(
        Arc::new(engine_registry()),
        1024 * 1024,
        vec![worker_of(&url, "m")],
    );
    router.retry_config.max_retries = 1;
    if rate_limited {
        holding_rpm_on(&router, 1).await;
    } else {
        holding_on(&router, WAIT_MS).await;
    }
    let registry = &router.worker_registry;
    let (caller, body, _) = wait_and_hand_back(
        &router,
        streamed_chat(),
        "/v1/chat/completions",
        "auth:stale",
        || {
            registry.register_or_replace(Arc::new(worker_of("http://127.0.0.1:10", "other")));
        },
    )
    .await;
    let worker = registry.get_by_url(&url).unwrap();
    let published = || {
        let model = registry.get_routing_snapshot("m");
        Arc::clone(tracked_http_gate(model.routing(), &worker))
    };
    let original = published();
    registry.remove_by_url(&url).unwrap();
    worker.set_status(smg_worker::worker::WorkerStatus::Ready);
    registry.register_or_replace(Arc::clone(&worker));
    let fresh = published();
    assert!(!Arc::ptr_eq(&original, &fresh));
    assert!(fresh.try_reserve().is_some());

    // Inspect but don't take the queued placement: route_chat must consume it.
    let carried = caller.extension::<HandedBack>().expect("a handback");
    {
        let state = carried.state.lock();
        let Some(HandedBackOutcome::Placed(selection)) = &state.outcome else {
            panic!("expected the original placement, rate_limited={rate_limited}");
        };
        assert!(Arc::ptr_eq(selection.target().worker(), &worker));
        assert!(Arc::ptr_eq(selection::gate(selection), &original));
        assert!(selection.reserve().is_err());
    }
    let chat: ChatCompletionRequest = serde_json::from_slice(&body).unwrap();
    let (response, rows) = with_rows(
        "smg_",
        router.route_chat(None, &caller, Arc::new(chat), "m"),
    )
    .await;
    let state = carried.state.lock();
    assert!(state.outcome.is_none() && state.paid_admission.is_none());
    drop(state);
    assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(
        extract_error_code_from_response(&response),
        "worker_draining"
    );
    assert!(!response
        .headers()
        .contains_key(&header_utils::HEADER_ROUTED_WORKER_ID));
    assert!(seen.lock().is_empty());
    for family in [
        "smg_router_upstream_",
        "smg_worker_cb_outcomes_total",
        "smg_worker_errors_total",
        "smg_worker_requests_total",
    ] {
        assert!(rows_of(&rows, family).is_empty(), "{rows:?}");
    }
    until("release the unsent handback", || {
        line(&router) == [(0.0, 1.0)]
    })
    .await;
    let fresh = TenantRequestMeta::new(TenantKey::new("auth:fresh"));
    let response = router
        .route_chat(None, &fresh, Arc::new(asking("next", false)), "m")
        .await;
    assert_eq!(response.status(), StatusCode::OK);
    assert_eq!(seen.lock().len(), 1);
}

#[tokio::test]
async fn a_chat_placed_as_an_alias_appears_is_read_and_sent_under_its_models_name() {
    let (url, seen) = capturing_worker(StatusCode::OK).await;
    let mut router = streaming_router_with_registry(
        Arc::new(engine_registry()),
        1024 * 1024,
        vec![worker_of(&url, "m")],
    );
    router.retry_config.max_retries = 1;
    holding_rpm_on(&router, 1).await;

    let mut chat = asking("hello", false);
    chat.model = "m-latest".to_owned();
    let (caller, body, rows) = wait_and_hand_back(
        &router,
        streamed(&chat),
        "/v1/chat/completions",
        "auth:caller",
        || {
            let aliased = BasicWorkerBuilder::new("grpc://127.0.0.1:9")
                .worker_type(WorkerType::Regular)
                .connection_mode(ConnectionMode::Grpc)
                .health_config(no_health_check())
                .model(ModelCard::new("m").with_alias("m-latest"))
                .build();
            router
                .worker_registry
                .register_or_replace(Arc::new(aliased));
        },
    )
    .await;
    assert_eq!(router.worker_registry.model_count(), 1);
    assert_eq!(
        rows,
        [r#"smg_router_request_body_path_total{path="buffered",reason="model_ambiguous"} 1"#]
    );

    let chat: ChatCompletionRequest = serde_json::from_slice(&body).expect("the chat body");
    let answer = router
        .route_chat(None, &caller, Arc::new(chat), "m-latest")
        .await;
    assert_eq!(answer.status(), StatusCode::OK);
    let sent: Vec<Value> = seen
        .lock()
        .iter()
        .map(|body| body["model"].clone())
        .collect();
    assert_eq!(sent, ["m"]);
}

/// The registration stands still where the alias resolves and the fleet does not show it yet.
#[tokio::test]
async fn a_chat_placed_between_an_alias_and_its_fleet_is_handed_back_unread() {
    use std::sync::mpsc;

    let mut router = streaming_router_with_registry(
        Arc::new(engine_registry()),
        1024 * 1024,
        vec![worker_of("http://127.0.0.1:9", "m")],
    );
    router.retry_config.max_retries = 1;
    holding_rpm_on(&router, 1).await;
    let (reached, at_pause) = mpsc::channel();
    let (resume, paused) = mpsc::channel();
    let aliased = BasicWorkerBuilder::new("grpc://127.0.0.1:9")
        .worker_type(WorkerType::Regular)
        .connection_mode(ConnectionMode::Grpc)
        .health_config(no_health_check())
        .model(ModelCard::new("m").with_alias("m-latest"))
        .build();
    // Its entry and its model's index read the models once each, then the publication does.
    let aliased = Arc::new(Wrapper::pausing(aliased, (2, reached, paused)));
    let mut chat = asking("hello", false);
    chat.model = "m-latest".to_owned();

    let registry = Arc::clone(&router.worker_registry);
    let mut registering = None;
    let started = &mut registering;
    let stand_still = {
        let registry = Arc::clone(&registry);
        move || {
            let entered = Arc::clone(&registry);
            *started = Some(std::thread::spawn(move || entered.register(aliased)));
            at_pause
                .recv_timeout(Duration::from_secs(10))
                .expect("the registration reaches its publication");
            let named = registry.resolve_model_alias("m-latest");
            assert_eq!(named.as_deref(), Some("m"), "the alias resolves");
            assert!(!registry.global_generation().aliased());
        }
    };
    let route = "/v1/chat/completions";
    let (_, body, rows) =
        wait_and_hand_back(&router, streamed(&chat), route, "auth:caller", stand_still).await;
    resume.send(()).expect("the registration waits");
    let registered = registering.expect("started").join().expect("it ends");
    assert!(registered.is_some());
    assert!(registry.global_generation().aliased());
    let sent = serde_json::to_vec(&chat).expect("a body");
    assert_eq!(body, sent, "the request comes back unread");
    assert_eq!(
        rows,
        [r#"smg_router_request_body_path_total{path="buffered",reason="model_ambiguous"} 1"#]
    );
}
#[tokio::test]
async fn a_placement_handed_back_by_a_mutating_worker_is_reused_and_mutates_the_body() {
    let (dp_url, seen_dp) = capturing_worker(StatusCode::OK).await;
    let plain_url = "http://127.0.0.1:9";
    let mut router = streaming_router_with_registry(
        Arc::new(engine_registry()),
        1024 * 1024,
        vec![worker_of(plain_url, "m")],
    );
    router.retry_config.max_retries = 1;
    holding_rpm_on(&router, 1).await;

    let dp_worker = BasicWorkerBuilder::new(&dp_url)
        .worker_type(WorkerType::Regular)
        .health_config(no_health_check())
        .dp_config(0, 2)
        .models(vec![ModelCard::new("m")])
        .build();
    let (caller, body, rows) = wait_and_hand_back(
        &router,
        streamed(&asking("hello", false)),
        "/v1/chat/completions",
        "auth:dp-chat",
        || {
            router
                .worker_registry
                .register_or_replace(Arc::new(dp_worker));
            assert!(router.worker_registry.remove_by_url(plain_url).is_some());
        },
    )
    .await;
    assert_eq!(
        rows,
        [r#"smg_router_request_body_path_total{path="buffered",reason="worker_mutates_body"} 1"#]
    );
    let booking_held = line(&router);

    let chat: ChatCompletionRequest = serde_json::from_slice(&body).expect("the chat body");
    let (answer, decisions) = cache_trace::scope(true, async {
        let answer = router.route_chat(None, &caller, Arc::new(chat), "m").await;
        (answer, cache_trace::captured_selections())
    })
    .await;
    assert_eq!(answer.status(), StatusCode::OK);
    assert_eq!(
        booking_held,
        [(1.0, 1.0)],
        "the admitted booking stays held across handback"
    );
    assert!(decisions.is_empty(), "no second placement: {decisions:?}");
    let _ = answer.into_body().collect().await.expect("the answer body");
    until("a load limit that reads no send", || {
        line(&router) == [(0.0, 1.0)]
    })
    .await;
    {
        let received = seen_dp.lock();
        assert_eq!(received.len(), 1);
        assert_eq!(received[0]["data_parallel_rank"], json!(0));
    }

    let second_caller = TenantRequestMeta::new(TenantKey::new("auth:dp-chat"));
    let second = router
        .route_chat(None, &second_caller, Arc::new(asking("second", false)), "m")
        .await;
    assert_eq!(second.status(), StatusCode::TOO_MANY_REQUESTS);
    assert_eq!(
        extract_error_code_from_response(&second),
        placement::POLICY_RATE_LIMIT_CODE
    );
}

#[tokio::test]
async fn a_model_less_generate_handed_back_by_a_mutating_worker_reuses_its_placement() {
    let (dp_url, seen_dp) = capturing_worker(StatusCode::OK).await;
    let plain_url = "http://127.0.0.1:9";
    let mut router = streaming_router_with_registry(
        Arc::new(engine_registry()),
        1024 * 1024,
        vec![worker_of(plain_url, "m")],
    );
    router.retry_config.max_retries = 1;
    holding_rpm_on(&router, 1).await;

    let raw = br#"{"text":"hello"}"#;
    let req = Request::builder()
        .method(Method::POST)
        .uri("/generate")
        .header(CONTENT_TYPE, "application/json")
        .header(CONTENT_LENGTH, raw.len())
        .body(Body::from(&raw[..]))
        .expect("a generate request");
    let dp_worker = BasicWorkerBuilder::new(&dp_url)
        .worker_type(WorkerType::Regular)
        .health_config(no_health_check())
        .dp_config(0, 2)
        .models(vec![ModelCard::new("m")])
        .build();
    let (caller, body, rows) = wait_and_hand_back(&router, req, "/generate", "auth:dp-gen", || {
        router
            .worker_registry
            .register_or_replace(Arc::new(dp_worker));
        assert!(router.worker_registry.remove_by_url(plain_url).is_some());
    })
    .await;
    assert_eq!(
        rows,
        [r#"smg_router_request_body_path_total{path="buffered",reason="worker_mutates_body"} 1"#]
    );

    let gen_req: GenerateRequest = serde_json::from_slice(&body).expect("the generate body");
    assert_eq!(gen_req.model, UNKNOWN_MODEL_ID);
    let (answer, decisions) = cache_trace::scope(true, async {
        let answer = router
            .route_generate(None, &caller, gen_req, UNKNOWN_MODEL_ID)
            .await;
        (answer, cache_trace::captured_selections())
    })
    .await;
    assert_eq!(answer.status(), StatusCode::OK);
    assert!(decisions.is_empty(), "no second placement: {decisions:?}");
    let _ = answer.into_body().collect().await.expect("the answer body");
    until("a load limit that reads no send", || {
        line(&router) == [(0.0, 1.0)]
    })
    .await;
    {
        let received = seen_dp.lock();
        assert_eq!(received.len(), 1);
        assert_eq!(received[0]["data_parallel_rank"], json!(0));
    }

    let second_caller = TenantRequestMeta::new(TenantKey::new("auth:dp-gen"));
    let second_body: GenerateRequest = serde_json::from_slice(raw).expect("the generate body");
    let second = router
        .route_generate(None, &second_caller, second_body, UNKNOWN_MODEL_ID)
        .await;
    assert_eq!(second.status(), StatusCode::TOO_MANY_REQUESTS);
    assert_eq!(
        extract_error_code_from_response(&second),
        placement::POLICY_RATE_LIMIT_CODE
    );
}

#[tokio::test]
async fn a_placement_handed_back_is_dropped_when_the_body_names_another_or_unserved_model() {
    let (url_m, seen_m) = capturing_worker(StatusCode::OK).await;
    let (url_other, seen_other) = capturing_worker(StatusCode::OK).await;

    let mut router = streaming_router_with_registry(
        Arc::new(engine_registry()),
        1024 * 1024,
        vec![worker_of(&url_m, "m")],
    );
    router.retry_config.max_retries = 1;
    holding_rpm_on(&router, 2).await;
    let mut chat_other = asking("hello", false);
    chat_other.model = "other".to_owned();
    let (caller, body, _) = wait_and_hand_back(
        &router,
        streamed(&chat_other),
        "/v1/chat/completions",
        "auth:other-body",
        || {
            router
                .worker_registry
                .register_or_replace(Arc::new(worker_of(&url_other, "other")));
        },
    )
    .await;
    let booking_held = line(&router);
    let chat_other: ChatCompletionRequest = serde_json::from_slice(&body).expect("the chat body");
    let (answer, decisions) = cache_trace::scope(true, async {
        let answer = router
            .route_chat(None, &caller, Arc::new(chat_other), "other")
            .await;
        (answer, cache_trace::captured_selections())
    })
    .await;
    assert_eq!(answer.status(), StatusCode::OK);
    assert_eq!(booking_held, [(1.0, 1.0)]);
    assert_eq!(decisions.len(), 1, "another served model places fresh");
    let _ = answer.into_body().collect().await.expect("the answer body");
    assert!(seen_m.lock().is_empty());
    assert_eq!(seen_other.lock().len(), 1);
    until("both rooms release", || {
        line(&router).iter().all(|&(used, _)| used == 0.0)
    })
    .await;

    let mut router = streaming_router_with_registry(
        Arc::new(engine_registry()),
        1024 * 1024,
        vec![worker_of(&url_m, "m")],
    );
    router.retry_config.max_retries = 1;
    holding_rpm_on(&router, 1).await;
    let mut chat_unserved = asking("hello", false);
    chat_unserved.model = "unserved".to_owned();
    let (caller, body, _) = wait_and_hand_back(
        &router,
        streamed(&chat_unserved),
        "/v1/chat/completions",
        "auth:unserved-body",
        || {
            router
                .worker_registry
                .register_or_replace(Arc::new(worker_of(&url_other, "other")));
        },
    )
    .await;
    let booking_held = line(&router);
    let chat_unserved: ChatCompletionRequest =
        serde_json::from_slice(&body).expect("the chat body");
    let (answer, decisions) = cache_trace::scope(true, async {
        let answer = router
            .route_chat(None, &caller, Arc::new(chat_unserved), "unserved")
            .await;
        (answer, cache_trace::captured_selections())
    })
    .await;
    assert_eq!(answer.status(), StatusCode::NOT_FOUND);
    assert_eq!(booking_held, [(1.0, 1.0)]);
    assert!(
        decisions.is_empty(),
        "unserved model is not placed again: {decisions:?}"
    );
    assert!(seen_m.lock().is_empty());
    assert_eq!(line(&router), [(0.0, 1.0)]);
}

#[tokio::test]
async fn cross_model_handback_preserves_paid_admission_and_enforces_target_load_limit() {
    let (url_m, seen_m) = capturing_worker(StatusCode::OK).await;
    let (url_other, seen_other) = capturing_worker(StatusCode::OK).await;

    let mut router = streaming_router_with_registry(
        Arc::new(engine_registry()),
        1024 * 1024,
        vec![worker_of(&url_m, "m")],
    );
    router.retry_config.max_retries = 1;
    holding_rpm_on(&router, 1).await;

    let mut chat_other = asking("hello", false);
    chat_other.model = "other".to_owned();
    let (caller, body, _) = wait_and_hand_back(
        &router,
        streamed(&chat_other),
        "/v1/chat/completions",
        "auth:cross-live",
        || {
            router
                .worker_registry
                .register_or_replace(Arc::new(worker_of(&url_other, "other")));
        },
    )
    .await;

    let ahead_other = place_ahead_for_model(&router, "other", "auth:ahead-other");
    let chat_other: ChatCompletionRequest = serde_json::from_slice(&body).expect("the chat body");
    let mut route_fut =
        std::pin::pin!(router.route_chat(None, &caller, Arc::new(chat_other), "other"));
    let answer = tokio::select! {
        biased;
        ans = &mut route_fut => ans,
        () = until("other model enforces its own scheduler hold", || {
            counted(&router).1 == 2
        }) => {
            drop(ahead_other);
            route_fut.await
        }
    };
    assert_eq!(answer.status(), StatusCode::OK);
    assert_eq!(
        counted(&router).1,
        2,
        "other model must enforce its own scheduler hold"
    );
    let _ = answer.into_body().collect().await.expect("the answer body");
    assert!(seen_m.lock().is_empty());
    assert_eq!(seen_other.lock().len(), 1);
    until("both rooms release", || {
        line(&router).iter().all(|&(used, _)| used == 0.0)
    })
    .await;

    let second_caller = TenantRequestMeta::new(TenantKey::new("auth:cross-live"));
    let mut second_chat = asking("second", false);
    second_chat.model = "other".to_owned();
    let second = router
        .route_chat(None, &second_caller, Arc::new(second_chat), "other")
        .await;
    assert_eq!(second.status(), StatusCode::TOO_MANY_REQUESTS);
    assert_eq!(
        extract_error_code_from_response(&second),
        placement::POLICY_RATE_LIMIT_CODE
    );
}

#[tokio::test]
async fn cross_model_handback_charges_different_admission_on_target_model() {
    let (url_m, seen_m) = capturing_worker(StatusCode::OK).await;
    let (url_other, seen_other) = capturing_worker(StatusCode::OK).await;

    let mut router = streaming_router_with_registry(
        Arc::new(engine_registry()),
        1024 * 1024,
        vec![worker_of(&url_m, "m")],
    );
    router.retry_config.max_retries = 1;
    let spec: PolicySpec = serde_json::from_value(json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "tenants": { "*": { "max_priority": 100 } },
        "profiles": { "p": { "filter": ["healthy"], "pick": "round-robin" } },
        "admissions": {
            "gate_a": {
                "share": 1.0,
                "load_limits": { "single": [{ "limit": 1, "metrics": [{ "name": "sent.requests" }] }] },
                "rate_limits": [{ "by": "tenant", "requests_per_minute": 1, "mode": "enforce" }],
                "scheduler": {
                    "retry_after_s": { "min": 3, "max": 3 },
                    "queues": [{ "priority": 0, "size": 1, "timeout_ms": 60_000 }],
                },
            },
            "gate_b": {
                "share": 1.0,
                "rate_limits": [{ "by": "tenant", "requests_per_minute": 1, "mode": "enforce" }],
            },
        },
        "bindings": [
            { "match": { "model": "m" }, "profile": "p", "admission": "gate_a" },
            { "match": { "model": "other" }, "profile": "p", "admission": "gate_b" },
        ],
    }))
    .expect("two-admission policy spec");
    let engine = engine_under(&router.worker_registry, &spec);
    router.policy_registry.set_engine(engine);
    tokio::task::yield_now().await;

    let mut chat_other = asking("hello", false);
    chat_other.model = "other".to_owned();
    let (caller, body, _) = wait_and_hand_back(
        &router,
        streamed(&chat_other),
        "/v1/chat/completions",
        "auth:diff-ok",
        || {
            router
                .worker_registry
                .register_or_replace(Arc::new(worker_of(&url_other, "other")));
        },
    )
    .await;
    let parsed: ChatCompletionRequest = serde_json::from_slice(&body).expect("chat body");
    let answer = router
        .route_chat(None, &caller, Arc::new(parsed), "other")
        .await;
    assert_eq!(answer.status(), StatusCode::OK);
    let _ = answer.into_body().collect().await.expect("answer body");
    assert!(seen_m.lock().is_empty());
    assert_eq!(seen_other.lock().len(), 1);

    let second_other = router
        .route_chat(
            None,
            &TenantRequestMeta::new(TenantKey::new("auth:diff-ok")),
            Arc::new(chat_other.clone()),
            "other",
        )
        .await;
    assert_eq!(second_other.status(), StatusCode::TOO_MANY_REQUESTS);
    assert_eq!(
        extract_error_code_from_response(&second_other),
        placement::POLICY_RATE_LIMIT_CODE
    );

    let second_m = router
        .route_chat(
            None,
            &TenantRequestMeta::new(TenantKey::new("auth:diff-ok")),
            Arc::new(asking("second-m", false)),
            "m",
        )
        .await;
    assert_eq!(second_m.status(), StatusCode::TOO_MANY_REQUESTS);

    let mut router_spent = streaming_router_with_registry(
        Arc::new(engine_registry()),
        1024 * 1024,
        vec![worker_of(&url_m, "m"), worker_of(&url_other, "other")],
    );
    router_spent.retry_config.max_retries = 1;
    let engine_spent = engine_under(&router_spent.worker_registry, &spec);
    router_spent.policy_registry.set_engine(engine_spent);
    tokio::task::yield_now().await;

    let spent_caller = TenantRequestMeta::new(TenantKey::new("auth:diff-spent"));
    let prime_b = router_spent
        .route_chat(None, &spent_caller, Arc::new(chat_other.clone()), "other")
        .await;
    assert_eq!(prime_b.status(), StatusCode::OK);
    let _ = prime_b.into_body().collect().await.expect("prime body");
    assert!(router_spent
        .worker_registry
        .remove_by_url(&url_other)
        .is_some());

    let (caller_spent, body_spent, _) = wait_and_hand_back(
        &router_spent,
        streamed(&chat_other),
        "/v1/chat/completions",
        "auth:diff-spent",
        || {
            router_spent
                .worker_registry
                .register_or_replace(Arc::new(worker_of(&url_other, "other")));
        },
    )
    .await;
    let parsed_spent: ChatCompletionRequest =
        serde_json::from_slice(&body_spent).expect("chat body");
    let refused_b = router_spent
        .route_chat(None, &caller_spent, Arc::new(parsed_spent), "other")
        .await;
    assert_eq!(refused_b.status(), StatusCode::TOO_MANY_REQUESTS);
    assert_eq!(
        extract_error_code_from_response(&refused_b),
        placement::POLICY_RATE_LIMIT_CODE
    );
}

#[tokio::test]
async fn cross_model_handback_preserves_paid_admission_after_buffering_preemption_and_keeps_target_preemptible(
) {
    use tokio_stream::wrappers::UnboundedReceiverStream;
    use tower::ServiceExt;

    use crate::middleware::HEADER_X_SMG_PREEMPTED;

    for preempt_target in [false, true] {
        let (url_m, taken_m, let_go_m) = holding_worker().await;
        let (url_other, taken_other, let_go_other) = holding_worker().await;
        let PreemptingIgwApp {
            app,
            ctx,
            engine,
            registry,
            entered_buffer,
            ..
        } = preempting_igw_app_with_rpm(&url_m, false, Some(1)).await;

        let ahead = placement::OwnPlacer(ctx.policy_registry.engine())
            .select_single(
                &ctx.worker_registry,
                &ctx.policy_registry,
                "m",
                RoutingPool::HttpRegular,
                None,
                PlacementInputs::default(),
                placement::Stated::nothing,
            )
            .expect("ahead slot");

        let tenant = if preempt_target {
            "auth:cross-preempt-target"
        } else {
            "auth:cross-preempt-ok"
        };
        let mut chat = asking("hello", false);
        chat.model = "other".to_owned();
        let full_body = serde_json::to_vec(&chat).expect("chat bytes");
        let split = full_body.len() / 2;
        let (tx, rx) = mpsc::unbounded_channel::<Result<Bytes, Infallible>>();
        tx.send(Ok(Bytes::copy_from_slice(&full_body[..split])))
            .expect("first chunk");
        let mut low_req = Request::builder()
            .method(Method::POST)
            .uri("/v1/chat/completions")
            .header(CONTENT_TYPE, "application/json")
            .header(CONTENT_LENGTH, full_body.len())
            .body(Body::from_stream(UnboundedReceiverStream::new(rx)))
            .expect("slow request");
        low_req
            .extensions_mut()
            .insert(TenantRequestMeta::new(TenantKey::new(tenant)));

        #[expect(
            clippy::disallowed_methods,
            reason = "concurrent request driven by this test"
        )]
        let low = tokio::spawn({
            let app = app.clone();
            async move { app.oneshot(low_req).await.expect("low response") }
        });

        let held_once = || {
            let mut held = 0;
            engine.admission_counts(|c| {
                if c.result == AdmissionResult::Held {
                    held += c.count;
                }
            });
            held == 1
        };
        until("low request held in queue", held_once).await;
        registry.register_or_replace(Arc::new(worker_of(&url_other, "other")));
        drop(ahead);

        tokio::time::timeout(Duration::from_secs(5), entered_buffer.notified())
            .await
            .expect("low request enters buffering");
        tokio::task::yield_now().await;

        let mut high_m_req = streamed_chat();
        high_m_req
            .headers_mut()
            .insert("x-smg-priority", HeaderValue::from_static("interactive"));
        high_m_req
            .extensions_mut()
            .insert(TenantRequestMeta::new(TenantKey::new("auth:high-m")));
        #[expect(
            clippy::disallowed_methods,
            reason = "concurrent request driven by this test"
        )]
        let high_m = tokio::spawn({
            let app = app.clone();
            async move { app.oneshot(high_m_req).await.expect("high-m response") }
        });

        until("high-m preempts m placement", || {
            taken_m.load(Ordering::SeqCst) == 1
        })
        .await;
        let_go_m.notify_waiters();
        let_go_m.notify_one();
        let high_m_ans = tokio::time::timeout(Duration::from_secs(5), high_m)
            .await
            .expect("high-m finishes")
            .expect("high-m task");
        assert_eq!(high_m_ans.status(), StatusCode::OK);

        tx.send(Ok(Bytes::copy_from_slice(&full_body[split..])))
            .expect("tail chunk");
        drop(tx);

        if preempt_target {
            until("low reaches other worker", || {
                taken_other.load(Ordering::SeqCst) == 1
            })
            .await;
            let mut high_other_req = streamed(&chat);
            high_other_req
                .headers_mut()
                .insert("x-smg-priority", HeaderValue::from_static("interactive"));
            high_other_req
                .extensions_mut()
                .insert(TenantRequestMeta::new(TenantKey::new("auth:high-other")));
            #[expect(
                clippy::disallowed_methods,
                reason = "concurrent request driven by this test"
            )]
            let high_other = tokio::spawn({
                let app = app.clone();
                async move {
                    app.oneshot(high_other_req)
                        .await
                        .expect("high-other response")
                }
            });

            let low_ans = tokio::time::timeout(Duration::from_secs(5), low)
                .await
                .expect("low preempted on other")
                .expect("low task");
            assert_eq!(low_ans.status(), StatusCode::SERVICE_UNAVAILABLE);
            assert_eq!(
                low_ans.headers().get(HEADER_X_SMG_PREEMPTED),
                Some(&HeaderValue::from_static("true"))
            );
            until("high-other reaches other worker", || {
                taken_other.load(Ordering::SeqCst) == 2
            })
            .await;
            let_go_other.notify_waiters();
            let_go_other.notify_one();
            let high_other_ans = tokio::time::timeout(Duration::from_secs(5), high_other)
                .await
                .expect("high-other finishes")
                .expect("high-other task");
            assert_eq!(high_other_ans.status(), StatusCode::OK);
        } else {
            let mut low = low;
            let low_ans = tokio::select! {
                biased;
                res = &mut low => res.expect("low task"),
                () = until("low reaches other worker", || {
                    taken_other.load(Ordering::SeqCst) == 1
                }) => {
                    let_go_other.notify_waiters();
                    let_go_other.notify_one();
                    tokio::time::timeout(Duration::from_secs(5), low)
                        .await
                        .expect("low completes on other")
                        .expect("low task")
                }
            };
            assert_eq!(low_ans.status(), StatusCode::OK);

            let mut second_req = streamed(&chat);
            second_req
                .extensions_mut()
                .insert(TenantRequestMeta::new(TenantKey::new(tenant)));
            let second_ans = app.clone().oneshot(second_req).await.expect("second");
            assert_eq!(second_ans.status(), StatusCode::TOO_MANY_REQUESTS);
            assert_eq!(
                extract_error_code_from_response(&second_ans),
                placement::POLICY_RATE_LIMIT_CODE
            );
        }
    }
}

#[tokio::test]
async fn an_external_worker_placement_in_igw_mode_is_not_carried_across_handback() {
    let (ext_url, seen_ext) = capturing_worker(StatusCode::OK).await;
    let (reg_url, seen_reg) = capturing_worker(StatusCode::OK).await;
    let plain_url = "http://127.0.0.1:9";

    for second_model in [false, true] {
        let mut router = streaming_router_with_registry(
            Arc::new(engine_registry()),
            1024 * 1024,
            vec![worker_of(plain_url, "m")],
        );
        router.retry_config.max_retries = 1;
        router.enable_igw = true;
        holding_rpm_on(&router, 1).await;

        let external = BasicWorkerBuilder::new(&ext_url)
            .worker_type(WorkerType::Regular)
            .runtime_type(RuntimeType::External)
            .health_config(no_health_check())
            .models(vec![ModelCard::new("m")])
            .build();
        let (caller, body, rows) = wait_and_hand_back(
            &router,
            streamed(&asking("hello", false)),
            "/v1/chat/completions",
            "auth:igw",
            || {
                router
                    .worker_registry
                    .register_or_replace(Arc::new(external));
                if second_model {
                    router
                        .worker_registry
                        .register_or_replace(Arc::new(worker_of("http://127.0.0.1:10", "other")));
                }
                assert!(router.worker_registry.remove_by_url(plain_url).is_some());
            },
        )
        .await;
        let expected_reason = if second_model {
            "model_ambiguous"
        } else {
            "model_selection"
        };
        assert_eq!(
            rows,
            [format!(
                r#"smg_router_request_body_path_total{{path="buffered",reason="{expected_reason}"}} 1"#
            )]
        );
        assert_eq!(
            line(&router),
            [(0.0, 1.0)],
            "external IGW placement drops immediately (second_model={second_model})"
        );

        assert!(router.worker_registry.remove_by_url(&ext_url).is_some());
        router
            .worker_registry
            .register_or_replace(Arc::new(worker_of(&reg_url, "m")));
        let chat: ChatCompletionRequest = serde_json::from_slice(&body).expect("the chat body");
        let answer = router.route_chat(None, &caller, Arc::new(chat), "m").await;
        assert_eq!(answer.status(), StatusCode::OK);
        let _ = answer.into_body().collect().await.expect("answer body");

        let second_caller = TenantRequestMeta::new(TenantKey::new("auth:igw"));
        let second = router
            .route_chat(None, &second_caller, Arc::new(asking("second", false)), "m")
            .await;
        assert_eq!(second.status(), StatusCode::TOO_MANY_REQUESTS);
        assert_eq!(
            extract_error_code_from_response(&second),
            placement::POLICY_RATE_LIMIT_CODE
        );
    }
    assert!(seen_ext.lock().is_empty());
    assert_eq!(seen_reg.lock().len(), 2);
}

#[tokio::test]
async fn carried_handback_preserves_paid_admission_after_outcome_taken() {
    let (worker_url, seen) = capturing_worker(StatusCode::OK).await;
    let mut router = streaming_router_with_registry(
        Arc::new(engine_registry()),
        1024 * 1024,
        vec![worker_of(&worker_url, "m")],
    );
    router.retry_config.max_retries = 1;
    holding_rpm_on(&router, 1).await;

    let (caller, body, _) = wait_and_hand_back(
        &router,
        streamed(&asking("hello", false)),
        "/v1/chat/completions",
        "auth:taken-outcome",
        || {
            router
                .worker_registry
                .register_or_replace(Arc::new(worker_of("http://127.0.0.1:10", "other")));
        },
    )
    .await;

    assert!(take_handback(
        &router.worker_registry,
        None,
        &caller,
        "m",
        "/v1/messages",
        false,
    )
    .is_none());

    let chat: ChatCompletionRequest = serde_json::from_slice(&body).expect("the chat body");
    let answer = router.route_chat(None, &caller, Arc::new(chat), "m").await;
    assert_eq!(answer.status(), StatusCode::OK);
    let _ = answer.into_body().collect().await.expect("answer body");
    assert_eq!(seen.lock().len(), 1);

    let second_caller = TenantRequestMeta::new(TenantKey::new("auth:taken-outcome"));
    let second = router
        .route_chat(None, &second_caller, Arc::new(asking("second", false)), "m")
        .await;
    assert_eq!(second.status(), StatusCode::TOO_MANY_REQUESTS);
    assert_eq!(
        extract_error_code_from_response(&second),
        placement::POLICY_RATE_LIMIT_CODE
    );
}

#[tokio::test]
async fn a_carried_placement_is_consumed_once_and_does_not_repeat_on_retry() {
    let (fail_url, seen_fail) = capturing_worker(StatusCode::BAD_GATEWAY).await;
    let (ok_url, seen_ok) = capturing_worker(StatusCode::OK).await;
    let mut router = streaming_router_with_registry(
        Arc::new(engine_registry()),
        1024 * 1024,
        vec![worker_of(&fail_url, "m")],
    );
    router.retry_config.max_retries = 1;
    router.retry_config.initial_backoff_ms = 1;
    router.retry_config.max_backoff_ms = 1;
    holding_rpm_on(&router, 2).await;

    let (caller, body, _) = wait_and_hand_back(
        &router,
        streamed(&asking("hello", false)),
        "/v1/chat/completions",
        "auth:retry",
        || {
            router
                .worker_registry
                .register_or_replace(Arc::new(worker_of("http://127.0.0.1:10", "other")));
        },
    )
    .await;
    assert_eq!(line(&router), [(1.0, 1.0)]);

    router.retry_config.max_retries = 2;
    router
        .worker_registry
        .register_or_replace(Arc::new(worker_of(&ok_url, "m")));
    let chat: ChatCompletionRequest = serde_json::from_slice(&body).expect("the chat body");
    let (answer, decisions) = cache_trace::scope(true, async {
        let answer = router.route_chat(None, &caller, Arc::new(chat), "m").await;
        (answer, cache_trace::captured_selections())
    })
    .await;
    assert_eq!(answer.status(), StatusCode::OK);
    assert_eq!(decisions.len(), 1, "only the retry places fresh");
    let _ = answer.into_body().collect().await.expect("the answer body");
    assert_eq!(seen_fail.lock().len(), 1);
    assert_eq!(seen_ok.lock().len(), 1);
    until("a load limit that reads no send", || {
        line(&router).iter().all(|&(used, _)| used == 0.0)
    })
    .await;
}

#[derive(Debug)]
struct CountingGrpcRouter {
    hits: Arc<AtomicUsize>,
    gate: Option<(Arc<Notify>, Arc<Notify>)>,
}

impl CountingGrpcRouter {
    fn new(hits: Arc<AtomicUsize>) -> Self {
        Self { hits, gate: None }
    }

    fn blocking(hits: Arc<AtomicUsize>, entered: Arc<Notify>, release: Arc<Notify>) -> Self {
        Self {
            hits,
            gate: Some((entered, release)),
        }
    }
}

#[async_trait]
impl RouterTrait for CountingGrpcRouter {
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    fn router_type(&self) -> &'static str {
        "counting_grpc_stub"
    }

    async fn route_chat(
        &self,
        _headers: Option<&HeaderMap>,
        _tenant_meta: &TenantRequestMeta,
        _body: Arc<ChatCompletionRequest>,
        _model_id: &str,
    ) -> Response {
        self.hits.fetch_add(1, Ordering::SeqCst);
        if let Some((entered, release)) = &self.gate {
            entered.notify_one();
            release.notified().await;
        }
        (
            StatusCode::OK,
            [(CONTENT_TYPE, "application/json")],
            r#"{"choices":[]}"#,
        )
            .into_response()
    }
}

struct PreemptingIgwApp {
    app: axum::Router,
    ctx: Arc<AppContext>,
    engine: &'static smg_grand_central::engine::InProcess,
    registry: Arc<WorkerRegistry>,
    gateway: Arc<Gateway>,
    entered_buffer: Arc<Notify>,
    grpc_hits: Arc<AtomicUsize>,
}

fn grpc_worker_of(url: &str, model: &str) -> BasicWorker {
    BasicWorkerBuilder::new(url)
        .worker_type(WorkerType::Regular)
        .connection_mode(ConnectionMode::Grpc)
        .health_config(no_health_check())
        .models(vec![ModelCard::new(model)])
        .build()
}

fn engine_lines(engine: &smg_grand_central::engine::InProcess) -> Vec<(f64, f64)> {
    let mut lines = Vec::new();
    engine.admission_load_limits(|line| lines.push((line.used, line.ceiling)));
    lines
}

async fn preempting_igw_app(http_url: &str, with_grpc_stub: bool) -> PreemptingIgwApp {
    preempting_igw_app_with_rpm(http_url, with_grpc_stub, None).await
}

async fn preempting_igw_app_with_rpm(
    http_url: &str,
    with_grpc_stub: bool,
    rpm: Option<u32>,
) -> PreemptingIgwApp {
    use axum::{extract::FromRequest, routing::post};
    use openai_protocol::validated::ValidatedJson;

    use crate::{
        app_context::testing::app_context_without_engine,
        config::{RetryConfig, RouterConfig, RoutingMode},
        routers::{factory::router_ids, gateway::Gateway},
        server::ServerConfig,
    };

    let mut router_config = RouterConfig::builder()
        .mode(RoutingMode::Regular {
            worker_urls: vec![],
        })
        .policy(PolicyConfig::RoundRobin)
        .igw(true)
        .worker_startup_timeout_secs(1)
        .build_unchecked();
    router_config.retry = RetryConfig {
        max_retries: 1,
        ..RetryConfig::default()
    };
    let registry = Arc::new(WorkerRegistry::new());
    registry
        .register(Arc::new(worker_of(http_url, "m")))
        .expect("register m worker");
    let ctx = app_context_without_engine(router_config.clone(), Arc::clone(&registry));
    let mut gate = json!({
        "load_limits": {
            "single": [{ "limit": 1, "metrics": [{ "name": "sent.requests" }] }]
        },
        "scheduler": {
            "retry_after_s": { "min": 1, "max": 1 },
            "queues": [
                { "priority": 0, "size": 4, "timeout_ms": 20_000, "preemptible": "before_first_byte" },
                { "size": 4, "timeout_ms": 20_000, "can_preempt": true }
            ]
        }
    });
    if let Some(rpm) = rpm {
        gate["rate_limits"] =
            json!([{ "by": "tenant", "requests_per_minute": rpm, "mode": "enforce" }]);
    }
    let document: PolicySpec = serde_json::from_value(json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "tenants": { "*": { "max_priority": 100 } },
        "profiles": { "p": { "filter": ["healthy"], "pick": "round-robin" } },
        "admissions": { "gate": gate },
        "bindings": [{ "match": { "model": "*" }, "profile": "p", "admission": "gate" }]
    }))
    .expect("preemption spec");
    let engine = engine_under(&registry, &document);
    ctx.policy_registry.set_engine(engine);
    tokio::task::yield_now().await;

    let grpc_hits = Arc::new(AtomicUsize::new(0));
    let gateway = Box::pin(Gateway::from_config(
        &ServerConfig::minimal(router_config),
        &ctx,
    ))
    .await
    .expect("igw gateway");
    if with_grpc_stub {
        gateway.register_router(
            router_ids::GRPC_REGULAR,
            Arc::new(CountingGrpcRouter::new(Arc::clone(&grpc_hits))),
        );
    }

    let entered_buffer = Arc::new(Notify::new());
    let fallback = Arc::clone(&gateway);
    let ctx_inner = Arc::clone(&ctx);
    let entered = Arc::clone(&entered_buffer);
    let app = axum::Router::new()
        .route(
            "/v1/chat/completions",
            post(move |req: Request| {
                let fallback = Arc::clone(&fallback);
                let ctx_inner = Arc::clone(&ctx_inner);
                let entered = Arc::clone(&entered);
                async move {
                    entered.notify_one();
                    let headers = req.headers().clone();
                    let caller = req
                        .extensions()
                        .get::<TenantRequestMeta>()
                        .cloned()
                        .expect("caller");
                    let ValidatedJson(body) =
                        ValidatedJson::<ChatCompletionRequest>::from_request(req, &())
                            .await
                            .expect("valid chat body");
                    let model = body.model.clone();
                    let route =
                        fallback.route_chat(Some(&headers), &caller, Arc::new(body), &model);
                    placement::watched(&ctx_inner.policy_registry, route).await
                }
            }),
        )
        .route_layer(
            StreamBodyState::new(
                Arc::clone(&gateway) as Arc<dyn RouterTrait>,
                Arc::clone(&ctx),
            )
            .layer(),
        );

    PreemptingIgwApp {
        app,
        ctx,
        engine,
        registry,
        gateway,
        entered_buffer,
        grpc_hits,
    }
}

#[tokio::test]
async fn a_carried_placement_stays_preemptible_across_buffering_and_typed_dispatch() {
    use tokio_stream::wrappers::UnboundedReceiverStream;
    use tower::ServiceExt;

    use crate::middleware::HEADER_X_SMG_PREEMPTED;

    #[derive(Clone, Copy, Debug)]
    enum Mode {
        BufferOtherModel,
        BufferSameModel,
        TypedDispatch,
    }

    for mode in [
        Mode::BufferOtherModel,
        Mode::BufferSameModel,
        Mode::TypedDispatch,
    ] {
        let (url, taken, let_go) = holding_worker().await;
        let (other_url, seen_other) = capturing_worker(StatusCode::OK).await;
        let PreemptingIgwApp {
            app,
            ctx,
            engine,
            registry,
            entered_buffer,
            ..
        } = preempting_igw_app(&url, false).await;

        let ahead = placement::OwnPlacer(ctx.policy_registry.engine())
            .select_single(
                &ctx.worker_registry,
                &ctx.policy_registry,
                "m",
                RoutingPool::HttpRegular,
                None,
                PlacementInputs::default(),
                placement::Stated::nothing,
            )
            .expect("ahead slot");

        let (slow_tail, low_req) = match mode {
            Mode::BufferOtherModel | Mode::BufferSameModel => {
                let mut chat = asking("hello", false);
                chat.model = if matches!(mode, Mode::BufferOtherModel) {
                    "other".to_owned()
                } else {
                    "m".to_owned()
                };
                let full_body = serde_json::to_vec(&chat).expect("chat bytes");
                let split = full_body.len() / 2;
                let (tx, rx) = mpsc::unbounded_channel::<Result<Bytes, Infallible>>();
                tx.send(Ok(Bytes::copy_from_slice(&full_body[..split])))
                    .expect("first body chunk");
                let mut req = Request::builder()
                    .method(Method::POST)
                    .uri("/v1/chat/completions")
                    .header(CONTENT_TYPE, "application/json")
                    .header(CONTENT_LENGTH, full_body.len())
                    .body(Body::from_stream(UnboundedReceiverStream::new(rx)))
                    .expect("slow request");
                req.extensions_mut()
                    .insert(TenantRequestMeta::new(TenantKey::new("auth:low")));
                (Some((tx, Bytes::copy_from_slice(&full_body[split..]))), req)
            }
            Mode::TypedDispatch => {
                let mut req = streamed_chat();
                req.extensions_mut()
                    .insert(TenantRequestMeta::new(TenantKey::new("auth:low")));
                (None, req)
            }
        };

        #[expect(
            clippy::disallowed_methods,
            reason = "concurrent request driven by this test"
        )]
        let low = tokio::spawn({
            let app = app.clone();
            async move { app.oneshot(low_req).await.expect("low response") }
        });

        let held_once = || {
            let mut held = 0;
            engine.admission_counts(|c| {
                if c.result == AdmissionResult::Held {
                    held += c.count;
                }
            });
            held == 1
        };
        until("low request held in queue", held_once).await;
        registry.register_or_replace(Arc::new(worker_of(&other_url, "other")));
        drop(ahead);

        if slow_tail.is_some() {
            tokio::time::timeout(Duration::from_secs(5), entered_buffer.notified())
                .await
                .expect("low request must enter buffering handler");
            tokio::task::yield_now().await;
        } else {
            until("low request reaches worker via typed path", || {
                taken.load(Ordering::SeqCst) == 1
            })
            .await;
        }

        let mut high_req = streamed_chat();
        high_req
            .headers_mut()
            .insert("x-smg-priority", HeaderValue::from_static("interactive"));
        high_req
            .extensions_mut()
            .insert(TenantRequestMeta::new(TenantKey::new("auth:high")));
        #[expect(
            clippy::disallowed_methods,
            reason = "concurrent request driven by this test"
        )]
        let high = tokio::spawn({
            let app = app.clone();
            async move { app.oneshot(high_req).await.expect("high response") }
        });

        if let Some((tx, tail)) = slow_tail {
            until(
                "high request takes freed slot while slow body uploads",
                || taken.load(Ordering::SeqCst) == 1,
            )
            .await;
            let_go.notify_waiters();
            let_go.notify_one();
            let high_answer = tokio::time::timeout(Duration::from_secs(5), high)
                .await
                .expect("high request completes")
                .expect("high task");
            assert_eq!(high_answer.status(), StatusCode::OK, "{mode:?}");

            tx.send(Ok(tail))
                .expect("low request must still be buffering");
            drop(tx);
            let low_answer = tokio::time::timeout(Duration::from_secs(5), low)
                .await
                .expect("low request completes after body finishes")
                .expect("low task");
            if matches!(mode, Mode::BufferOtherModel) {
                assert_eq!(low_answer.status(), StatusCode::OK, "{mode:?}");
                assert_eq!(seen_other.lock().len(), 1);
            } else {
                assert_eq!(
                    low_answer.status(),
                    StatusCode::SERVICE_UNAVAILABLE,
                    "{mode:?}"
                );
                assert_eq!(
                    low_answer.headers().get(HEADER_X_SMG_PREEMPTED),
                    Some(&HeaderValue::from_static("true"))
                );
            }
            assert_eq!(taken.load(Ordering::SeqCst), 1);
        } else {
            let low_answer = tokio::time::timeout(Duration::from_secs(3), low)
                .await
                .expect("low request must be preempted during typed dispatch")
                .expect("low task");
            assert_eq!(low_answer.status(), StatusCode::SERVICE_UNAVAILABLE);
            assert_eq!(
                low_answer.headers().get(HEADER_X_SMG_PREEMPTED),
                Some(&HeaderValue::from_static("true"))
            );

            until("high request reaches worker", || {
                taken.load(Ordering::SeqCst) == 2
            })
            .await;
            let_go.notify_waiters();
            let_go.notify_one();

            let high_answer = tokio::time::timeout(Duration::from_secs(5), high)
                .await
                .expect("high request completes")
                .expect("high task");
            assert_eq!(high_answer.status(), StatusCode::OK);
        }
    }
}

#[tokio::test]
async fn a_stale_or_unready_carried_worker_is_released_and_reselected_without_double_charging() {
    use openai_protocol::worker::WorkerStatus;

    let (url_1, seen_1) = capturing_worker(StatusCode::OK).await;
    let (url_2, seen_2) = capturing_worker(StatusCode::OK).await;

    for (case, mutate_while_buffered, expect_status, expect_second) in [
        ("removed", 0_u8, StatusCode::OK, true),
        ("replaced", 1, StatusCode::OK, true),
        ("unhealthy", 2, StatusCode::OK, true),
        ("removed_sole", 3, StatusCode::NOT_FOUND, false),
    ] {
        seen_1.lock().clear();
        seen_2.lock().clear();
        let mut router = streaming_router_with_registry(
            Arc::new(engine_registry()),
            1024 * 1024,
            vec![worker_of(&url_1, "m")],
        );
        router.retry_config.max_retries = 1;
        holding_rpm_on(&router, 1).await;

        let tenant = format!("auth:stale-{case}");
        let (caller, body, _) = wait_and_hand_back(
            &router,
            streamed(&asking("hello", false)),
            "/v1/chat/completions",
            &tenant,
            || {
                router
                    .worker_registry
                    .register_or_replace(Arc::new(worker_of("http://127.0.0.1:10", "other")));
            },
        )
        .await;

        match mutate_while_buffered {
            0 => {
                assert!(router.worker_registry.remove_by_url(&url_1).is_some());
                router
                    .worker_registry
                    .register_or_replace(Arc::new(worker_of(&url_2, "m")));
            }
            1 => {
                router
                    .worker_registry
                    .register_or_replace(Arc::new(worker_of(&url_1, "other")));
                router
                    .worker_registry
                    .register_or_replace(Arc::new(worker_of(&url_2, "m")));
            }
            2 => {
                router
                    .worker_registry
                    .get_by_url(&url_1)
                    .expect("w1")
                    .set_status(WorkerStatus::NotReady);
                router
                    .worker_registry
                    .register_or_replace(Arc::new(worker_of(&url_2, "m")));
            }
            _ => {
                assert!(router.worker_registry.remove_by_url(&url_1).is_some());
            }
        }

        let chat: ChatCompletionRequest = serde_json::from_slice(&body).expect("chat body");
        let answer = router.route_chat(None, &caller, Arc::new(chat), "m").await;
        assert_eq!(answer.status(), expect_status, "{case}");
        let _ = answer.into_body().collect().await.expect("answer body");
        assert!(seen_1.lock().is_empty(), "{case}: stale worker got traffic");
        assert_eq!(
            seen_2.lock().len(),
            usize::from(expect_second),
            "{case}: fresh worker traffic"
        );
        if expect_second {
            let second_caller = TenantRequestMeta::new(TenantKey::new(&tenant));
            let second = router
                .route_chat(None, &second_caller, Arc::new(asking("second", false)), "m")
                .await;
            assert_eq!(second.status(), StatusCode::TOO_MANY_REQUESTS, "{case}");
            assert_eq!(
                extract_error_code_from_response(&second),
                placement::POLICY_RATE_LIMIT_CODE,
                "{case}"
            );
        }
    }
}

#[tokio::test]
async fn igw_releases_http_handback_before_dispatching_to_another_router_family() {
    use axum::{extract::FromRequest, routing::post};
    use llm_tokenizer::registry::TokenizerRegistry;
    use openai_protocol::validated::ValidatedJson;
    use tower::ServiceExt;

    use crate::{
        app_context::testing::app_context_without_engine,
        config::{RetryConfig, RouterConfig, RoutingMode},
        routers::{
            factory::router_ids,
            gateway::Gateway,
            grpc::{
                common::stages::{WorkerSelectionMode, WorkerSelectionStage},
                context::{PreparationOutput, RequestContext, SharedComponents, WorkerSelection},
                regular::symphony::template::Templates,
                utils,
            },
            RouterTrait,
        },
        server::ServerConfig,
    };

    struct BlockingGrpcRouter {
        entered: Arc<Notify>,
        release: Arc<Notify>,
        registry: Arc<WorkerRegistry>,
        stage: WorkerSelectionStage,
    }

    impl std::fmt::Debug for BlockingGrpcRouter {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.debug_struct("BlockingGrpcRouter").finish_non_exhaustive()
        }
    }

    #[async_trait]
    impl RouterTrait for BlockingGrpcRouter {
        fn as_any(&self) -> &dyn std::any::Any {
            self
        }

        fn router_type(&self) -> &'static str {
            "blocking_grpc_stub"
        }

        async fn route_chat(
            &self,
            headers: Option<&HeaderMap>,
            tenant_meta: &TenantRequestMeta,
            body: Arc<ChatCompletionRequest>,
            model_id: &str,
        ) -> Response {
            self.entered.notify_one();
            self.release.notified().await;
            let components = Arc::new(SharedComponents {
                templates: Arc::new(Templates::new(Arc::new(TokenizerRegistry::new()))),
                tokenizer_registry: Arc::new(TokenizerRegistry::new()),
                worker_registry: Arc::clone(&self.registry),
                parser_resolver: utils::ParserResolver::disabled(),
                multimodal: None,
                tokenizer_autoload: true,
                tokenizer_load_failures: Arc::default(),
            });
            let mut req_ctx =
                RequestContext::for_chat(body, headers.cloned(), model_id.to_owned(), components);
            req_ctx.state.preparation = Some(PreparationOutput::Generate {
                original_text: None,
                token_ids: vec![1, 2, 3],
            });
            req_ctx.input.tenant_request_meta = Some(tenant_meta.clone());
            if let Err(refusal) = self.stage.execute(&mut req_ctx).await {
                return refusal;
            }
            match req_ctx.state.workers {
                Some(WorkerSelection::Single { ref worker }) => {
                    assert_eq!(worker.worker().url(), "grpc://127.0.0.1:50051");
                }
                _ => panic!("expected regular gRPC worker selection"),
            }
            (
                StatusCode::OK,
                [(CONTENT_TYPE, "application/json")],
                r#"{"choices":[]}"#,
            )
                .into_response()
        }
    }

    let mut router_config = RouterConfig::builder()
        .mode(RoutingMode::Regular {
            worker_urls: vec![],
        })
        .policy(PolicyConfig::RoundRobin)
        .igw(true)
        .worker_startup_timeout_secs(1)
        .build_unchecked();
    router_config.retry = RetryConfig {
        max_retries: 1,
        ..RetryConfig::default()
    };
    let registry = Arc::new(WorkerRegistry::new());
    registry
        .register(Arc::new(worker_of("http://127.0.0.1:9", "m")))
        .expect("register http worker");
    let ctx = app_context_without_engine(router_config.clone(), Arc::clone(&registry));
    let http_router = Arc::new(Router::new(&ctx).await.expect("http router"));
    holding_rpm_on(&http_router, 1).await;

    let entered_grpc = Arc::new(Notify::new());
    let release_grpc = Arc::new(Notify::new());
    let gateway = Gateway::from_config(&ServerConfig::minimal(router_config), &ctx)
        .await
        .expect("igw gateway");
    gateway.register_router(
        router_ids::HTTP_REGULAR,
        Arc::clone(&http_router) as Arc<dyn RouterTrait>,
    );
    gateway.register_router(
        router_ids::GRPC_REGULAR,
        Arc::new(BlockingGrpcRouter {
            entered: Arc::clone(&entered_grpc),
            release: Arc::clone(&release_grpc),
            registry: Arc::clone(&registry),
            stage: WorkerSelectionStage::new(
                Arc::clone(&registry),
                Arc::clone(&ctx.policy_registry),
                WorkerSelectionMode::Regular,
                None,
            ),
        }),
    );

    let fallback = Arc::clone(&gateway);
    let app = axum::Router::new()
        .route(
            "/v1/chat/completions",
            post(move |req: Request| {
                let fallback = Arc::clone(&fallback);
                async move {
                    let caller = req
                        .extensions()
                        .get::<TenantRequestMeta>()
                        .cloned()
                        .expect("caller");
                    let ValidatedJson(body) =
                        ValidatedJson::<ChatCompletionRequest>::from_request(req, &())
                            .await
                            .expect("valid chat body");
                    let model = body.model.clone();
                    fallback
                        .route_chat(None, &caller, Arc::new(body), &model)
                        .await
                }
            }),
        )
        .route_layer(
            StreamBodyState::new(
                Arc::clone(&gateway) as Arc<dyn RouterTrait>,
                Arc::clone(&ctx),
            )
            .layer(),
        );

    let ahead = place_ahead_for(&http_router, "auth:ahead");
    let mut chat = asking("hello", false);
    chat.model = "grpc-only".to_owned();
    let mut req = streamed(&chat);
    req.extensions_mut()
        .insert(TenantRequestMeta::new(TenantKey::new("auth:cross-family")));

    #[expect(
        clippy::disallowed_methods,
        reason = "concurrent request driven by this test"
    )]
    let inflight = tokio::spawn(async move { app.oneshot(req).await.expect("response") });

    until("streamed request held on http model m", || {
        counted(&http_router) == (1, 1)
    })
    .await;
    let grpc_worker = BasicWorkerBuilder::new("grpc://127.0.0.1:50051")
        .worker_type(WorkerType::Regular)
        .connection_mode(ConnectionMode::Grpc)
        .health_config(no_health_check())
        .models(vec![ModelCard::new("grpc-only")])
        .build();
    registry.register_or_replace(Arc::new(grpc_worker));
    drop(ahead);

    tokio::time::timeout(Duration::from_secs(5), entered_grpc.notified())
        .await
        .expect("request must enter gRPC stub router");
    assert_eq!(
        line(&http_router),
        [(0.0, 1.0)],
        "HTTP booking must be released before awaiting another router family"
    );
    release_grpc.notify_one();
    let answer = inflight.await.expect("task");
    assert_eq!(answer.status(), StatusCode::OK);

    let second_caller = TenantRequestMeta::new(TenantKey::new("auth:cross-family"));
    release_grpc.notify_one();
    let second = gateway
        .route_chat(None, &second_caller, Arc::new(chat), "grpc-only")
        .await;
    assert_eq!(second.status(), StatusCode::TOO_MANY_REQUESTS);
    assert_eq!(
        extract_error_code_from_response(&second),
        placement::POLICY_RATE_LIMIT_CODE
    );
}

#[tokio::test]
async fn igw_honors_deferred_preemption_when_model_switches_from_http_to_grpc_during_buffering() {
    use tokio_stream::wrappers::UnboundedReceiverStream;
    use tower::ServiceExt;

    use crate::middleware::HEADER_X_SMG_PREEMPTED;

    let (url, taken, let_go) = holding_worker().await;
    let PreemptingIgwApp {
        app,
        ctx,
        engine,
        registry,
        entered_buffer,
        grpc_hits,
        ..
    } = preempting_igw_app(&url, true).await;

    let ahead = placement::OwnPlacer(ctx.policy_registry.engine())
        .select_single(
            &ctx.worker_registry,
            &ctx.policy_registry,
            "m",
            RoutingPool::HttpRegular,
            None,
            PlacementInputs::default(),
            placement::Stated::nothing,
        )
        .expect("ahead slot");

    let full_body = serde_json::to_vec(&asking("hello", false)).expect("chat bytes");
    let split = full_body.len() / 2;
    let (tx, rx) = mpsc::unbounded_channel::<Result<Bytes, Infallible>>();
    tx.send(Ok(Bytes::copy_from_slice(&full_body[..split])))
        .expect("first body chunk");
    let mut low_req = Request::builder()
        .method(Method::POST)
        .uri("/v1/chat/completions")
        .header(CONTENT_TYPE, "application/json")
        .header(CONTENT_LENGTH, full_body.len())
        .body(Body::from_stream(UnboundedReceiverStream::new(rx)))
        .expect("slow request");
    low_req
        .extensions_mut()
        .insert(TenantRequestMeta::new(TenantKey::new("auth:low")));

    #[expect(
        clippy::disallowed_methods,
        reason = "concurrent request driven by this test"
    )]
    let low = tokio::spawn({
        let app = app.clone();
        async move { app.oneshot(low_req).await.expect("low response") }
    });

    until("low request held in queue", || {
        let mut held = 0;
        engine.admission_counts(|c| {
            if c.result == AdmissionResult::Held {
                held += c.count;
            }
        });
        held == 1
    })
    .await;
    registry.register_or_replace(Arc::new(worker_of("http://127.0.0.1:10", "other")));
    drop(ahead);

    tokio::time::timeout(Duration::from_secs(5), entered_buffer.notified())
        .await
        .expect("low request must enter buffering handler");
    tokio::task::yield_now().await;

    let mut high_req = streamed_chat();
    high_req
        .headers_mut()
        .insert("x-smg-priority", HeaderValue::from_static("interactive"));
    high_req
        .extensions_mut()
        .insert(TenantRequestMeta::new(TenantKey::new("auth:high")));
    #[expect(
        clippy::disallowed_methods,
        reason = "concurrent request driven by this test"
    )]
    let high = tokio::spawn({
        let app = app.clone();
        async move { app.oneshot(high_req).await.expect("high response") }
    });

    until(
        "high request takes freed slot while slow body uploads",
        || taken.load(Ordering::SeqCst) == 1,
    )
    .await;
    let_go.notify_waiters();
    let_go.notify_one();
    let high_answer = tokio::time::timeout(Duration::from_secs(5), high)
        .await
        .expect("high completes")
        .expect("high task");
    assert_eq!(high_answer.status(), StatusCode::OK);

    // Switch model `m` from HTTP to gRPC-only before the slow upload completes.
    assert!(registry.remove_by_url(&url).is_some());
    registry.register_or_replace(Arc::new(grpc_worker_of("grpc://127.0.0.1:50052", "m")));

    tx.send(Ok(Bytes::copy_from_slice(&full_body[split..])))
        .expect("low request must still be buffering after the router switch");
    drop(tx);
    let low_answer = tokio::time::timeout(Duration::from_secs(5), low)
        .await
        .expect("low completes")
        .expect("low task");
    assert_eq!(low_answer.status(), StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(
        low_answer.headers().get(HEADER_X_SMG_PREEMPTED),
        Some(&HeaderValue::from_static("true"))
    );
    assert_eq!(
        grpc_hits.load(Ordering::SeqCst),
        0,
        "gRPC handler must never run for an already-preempted request"
    );
}

#[tokio::test]
async fn igw_honors_same_poll_preemption_when_model_switches_to_grpc() {
    use tokio_stream::wrappers::UnboundedReceiverStream;
    use tower::ServiceExt;

    use crate::middleware::HEADER_X_SMG_PREEMPTED;

    let (url, _taken, let_go) = holding_worker().await;
    let PreemptingIgwApp {
        app,
        ctx,
        engine,
        registry,
        entered_buffer,
        grpc_hits,
        ..
    } = preempting_igw_app(&url, true).await;

    let ahead = placement::OwnPlacer(ctx.policy_registry.engine())
        .select_single(
            &ctx.worker_registry,
            &ctx.policy_registry,
            "m",
            RoutingPool::HttpRegular,
            None,
            PlacementInputs::default(),
            placement::Stated::nothing,
        )
        .expect("ahead slot");

    let full_body = serde_json::to_vec(&asking("hello", false)).expect("chat bytes");
    let split = full_body.len() / 2;
    let (tx, rx) = mpsc::unbounded_channel::<Result<Bytes, Infallible>>();
    tx.send(Ok(Bytes::copy_from_slice(&full_body[..split])))
        .expect("first body chunk");
    let mut low_req = Request::builder()
        .method(Method::POST)
        .uri("/v1/chat/completions")
        .header(CONTENT_TYPE, "application/json")
        .header(CONTENT_LENGTH, full_body.len())
        .body(Body::from_stream(UnboundedReceiverStream::new(rx)))
        .expect("slow request");
    low_req
        .extensions_mut()
        .insert(TenantRequestMeta::new(TenantKey::new("auth:low")));

    #[expect(
        clippy::disallowed_methods,
        reason = "concurrent setup driver for this test"
    )]
    let driver = tokio::spawn({
        let registry = Arc::clone(&registry);
        async move {
            until("low request held in queue", || {
                let mut held = 0;
                engine.admission_counts(|c| {
                    if c.result == AdmissionResult::Held {
                        held += c.count;
                    }
                });
                held == 1
            })
            .await;
            registry.register_or_replace(Arc::new(worker_of("http://127.0.0.1:10", "other")));
            drop(ahead);
        }
    });

    let mut low = Box::pin(app.clone().oneshot(low_req));
    tokio::time::timeout(Duration::from_secs(5), async {
        tokio::select! {
            biased;
            () = entered_buffer.notified() => {}
            res = &mut low => panic!("low ended before entering buffer: {res:?}"),
        }
    })
    .await
    .expect("low entered buffering");
    driver.await.expect("driver");

    let mut high_req = streamed_chat();
    high_req
        .headers_mut()
        .insert("x-smg-priority", HeaderValue::from_static("interactive"));
    high_req
        .extensions_mut()
        .insert(TenantRequestMeta::new(TenantKey::new("auth:high")));
    #[expect(
        clippy::disallowed_methods,
        reason = "concurrent request driven by this test"
    )]
    let high = tokio::spawn({
        let app = app.clone();
        async move { app.oneshot(high_req).await.expect("high response") }
    });

    until("eviction fires before low is polled again", || {
        let mut page = String::new();
        engine.render_series(&mut page);
        page.lines()
            .filter(|line| line.starts_with("smg_policy_admission_preempted_total{"))
            .filter_map(|line| line.rsplit_once(' ')?.1.parse::<u64>().ok())
            .sum::<u64>()
            >= 1
    })
    .await;

    assert!(registry.remove_by_url(&url).is_some());
    registry.register_or_replace(Arc::new(grpc_worker_of("grpc://127.0.0.1:50052", "m")));

    tx.send(Ok(Bytes::copy_from_slice(&full_body[split..])))
        .expect("low request must still be buffering");
    drop(tx);

    let low_answer = tokio::time::timeout(Duration::from_secs(5), low)
        .await
        .expect("low completes")
        .expect("low response");
    assert_eq!(low_answer.status(), StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(
        low_answer.headers().get(HEADER_X_SMG_PREEMPTED),
        Some(&HeaderValue::from_static("true"))
    );
    assert_eq!(
        grpc_hits.load(Ordering::SeqCst),
        0,
        "gRPC handler must never run when eviction won before the final body poll"
    );
    let_go.notify_waiters();
    high.abort();
}

#[tokio::test(start_paused = true)]
async fn igw_commits_live_wait_and_dispatches_to_grpc_without_preemption() {
    use tokio_stream::wrappers::UnboundedReceiverStream;
    use tower::ServiceExt;

    use crate::routers::factory::router_ids;

    let http_url = "http://127.0.0.1:9";
    let PreemptingIgwApp {
        app,
        ctx,
        engine,
        registry,
        gateway,
        entered_buffer,
        grpc_hits,
    } = preempting_igw_app(http_url, false).await;
    let entered_grpc = Arc::new(Notify::new());
    let release_grpc = Arc::new(Notify::new());
    gateway.register_router(
        router_ids::GRPC_REGULAR,
        Arc::new(CountingGrpcRouter::blocking(
            Arc::clone(&grpc_hits),
            Arc::clone(&entered_grpc),
            Arc::clone(&release_grpc),
        )),
    );

    let ahead = placement::OwnPlacer(ctx.policy_registry.engine())
        .select_single(
            &ctx.worker_registry,
            &ctx.policy_registry,
            "m",
            RoutingPool::HttpRegular,
            None,
            PlacementInputs::default(),
            placement::Stated::nothing,
        )
        .expect("ahead slot");

    let full_body = serde_json::to_vec(&asking("hello", false)).expect("chat bytes");
    let split = full_body.len() / 2;
    let (tx, rx) = mpsc::unbounded_channel::<Result<Bytes, Infallible>>();
    tx.send(Ok(Bytes::copy_from_slice(&full_body[..split])))
        .expect("first body chunk");
    let mut low_req = Request::builder()
        .method(Method::POST)
        .uri("/v1/chat/completions")
        .header(CONTENT_TYPE, "application/json")
        .header(CONTENT_LENGTH, full_body.len())
        .body(Body::from_stream(UnboundedReceiverStream::new(rx)))
        .expect("slow request");
    low_req
        .extensions_mut()
        .insert(TenantRequestMeta::new(TenantKey::new("auth:low")));

    #[expect(
        clippy::disallowed_methods,
        reason = "concurrent request driven by this test"
    )]
    let low = tokio::spawn({
        let app = app.clone();
        async move { app.oneshot(low_req).await.expect("low response") }
    });

    until("low request held in queue", || {
        let mut held = 0;
        engine.admission_counts(|c| {
            if c.result == AdmissionResult::Held {
                held += c.count;
            }
        });
        held == 1
    })
    .await;
    registry.register_or_replace(Arc::new(worker_of("http://127.0.0.1:10", "other")));
    drop(ahead);

    tokio::time::timeout(Duration::from_secs(5), entered_buffer.notified())
        .await
        .expect("low request must enter buffering handler");
    assert_eq!(engine_lines(engine), [(1.0, 1.0)]);

    assert!(registry.remove_by_url(http_url).is_some());
    registry.register_or_replace(Arc::new(grpc_worker_of("grpc://127.0.0.1:50054", "m")));

    tx.send(Ok(Bytes::copy_from_slice(&full_body[split..])))
        .expect("low request must still be buffering after the router switch");
    drop(tx);

    tokio::time::timeout(Duration::from_secs(5), entered_grpc.notified())
        .await
        .expect("low request must enter gRPC stub router");
    assert_eq!(
        engine_lines(engine),
        [(0.0, 1.0)],
        "HTTP booking must be released once wait.commit() succeeds before gRPC runs"
    );
    release_grpc.notify_one();

    let answer = tokio::time::timeout(Duration::from_secs(5), low)
        .await
        .expect("low completes")
        .expect("low task");
    assert_eq!(answer.status(), StatusCode::OK);
    assert_eq!(grpc_hits.load(Ordering::SeqCst), 1);
}

async fn igw_grpc_switch_setup(
    http_url: &str,
) -> (
    Arc<WorkerRegistry>,
    Arc<AppContext>,
    Arc<Router>,
    Arc<Gateway>,
    Arc<AtomicUsize>,
) {
    use crate::{
        app_context::testing::app_context_without_engine,
        config::{RetryConfig, RouterConfig, RoutingMode},
        routers::{factory::router_ids, gateway::Gateway},
        server::ServerConfig,
    };

    let mut router_config = RouterConfig::builder()
        .mode(RoutingMode::Regular {
            worker_urls: vec![],
        })
        .policy(PolicyConfig::RoundRobin)
        .igw(true)
        .worker_startup_timeout_secs(1)
        .build_unchecked();
    router_config.retry = RetryConfig {
        max_retries: 1,
        ..RetryConfig::default()
    };
    let registry = Arc::new(WorkerRegistry::new());
    registry
        .register(Arc::new(worker_of(http_url, "m")))
        .expect("register m http worker");
    let ctx = app_context_without_engine(router_config.clone(), Arc::clone(&registry));
    let http_router = Arc::new(Router::new(&ctx).await.expect("http router"));
    let grpc_hits = Arc::new(AtomicUsize::new(0));
    let gateway = Box::pin(Gateway::from_config(
        &ServerConfig::minimal(router_config),
        &ctx,
    ))
    .await
    .expect("igw gateway");
    gateway.register_router(
        router_ids::HTTP_REGULAR,
        Arc::clone(&http_router) as Arc<dyn RouterTrait>,
    );
    gateway.register_router(
        router_ids::GRPC_REGULAR,
        Arc::new(CountingGrpcRouter::new(Arc::clone(&grpc_hits))),
    );
    (registry, ctx, http_router, gateway, grpc_hits)
}

#[tokio::test(start_paused = true)]
async fn igw_discards_stale_http_hold_timeout_when_model_switches_to_grpc() {
    let http_url = "http://127.0.0.1:9";
    let (registry, _ctx, http_router, gateway, grpc_hits) = igw_grpc_switch_setup(http_url).await;
    holding_on(&http_router, WAIT_MS).await;

    let _ahead = place_ahead(&http_router);
    let mut req = streamed_chat();
    req.extensions_mut()
        .insert(TenantRequestMeta::new(TenantKey::new("auth:caller")));
    let waiting = http_router.route_streaming_request(req, "/v1/chat/completions", false);
    let mutate = async {
        until("streamed chat held", || counted(&http_router) == (1, 1)).await;
        registry.register_or_replace(Arc::new(worker_of("http://127.0.0.1:10", "other")));
    };
    let (handed_back, ()) = tokio::join!(waiting, mutate);
    let handed_back = handed_back.expect_err("handed back with hold timeout refusal");
    let caller = handed_back
        .extensions()
        .get::<TenantRequestMeta>()
        .cloned()
        .expect("caller");
    let body = handed_back
        .into_body()
        .collect()
        .await
        .expect("body")
        .to_bytes();
    let chat: ChatCompletionRequest = serde_json::from_slice(&body).expect("chat");

    assert!(registry.remove_by_url(http_url).is_some());
    registry.register_or_replace(Arc::new(grpc_worker_of("grpc://127.0.0.1:50053", "m")));

    let answer = gateway.route_chat(None, &caller, Arc::new(chat), "m").await;
    assert_eq!(answer.status(), StatusCode::OK);
    assert_eq!(grpc_hits.load(Ordering::SeqCst), 1);
}

#[tokio::test]
async fn igw_discards_stale_http_no_workers_refusal_when_model_switches_to_grpc() {
    let http_url = "http://127.0.0.1:9";
    let (registry, _ctx, http_router, gateway, grpc_hits) = igw_grpc_switch_setup(http_url).await;

    let refusal = http_router.selection_refusal("m", "m", None, placement::SingleMiss::UNSAID);
    assert!(
        matches!(
            &refusal,
            SelectionRefusal::Ready(resp)
                if resp.status() == StatusCode::SERVICE_UNAVAILABLE
                    && extract_error_code_from_response(resp) == placement::NO_AVAILABLE_WORKERS_CODE
        ),
        "expected Ready(503 no_available_workers)"
    );

    let mut req = streamed_chat();
    req.extensions_mut()
        .insert(TenantRequestMeta::new(TenantKey::new("auth:caller")));
    HandedBack::carry_refusal(&mut req, "m", refusal);
    let caller = req
        .extensions()
        .get::<TenantRequestMeta>()
        .cloned()
        .expect("caller");

    assert!(registry.remove_by_url(http_url).is_some());
    registry.register_or_replace(Arc::new(grpc_worker_of("grpc://127.0.0.1:50055", "m")));

    let answer = gateway
        .route_chat(None, &caller, Arc::new(asking("hello", false)), "m")
        .await;
    assert_eq!(answer.status(), StatusCode::OK);
    assert_eq!(grpc_hits.load(Ordering::SeqCst), 1);
}

#[tokio::test]
async fn igw_preserves_terminal_rate_limit_refusal_when_model_switches_to_grpc() {
    let http_url = "http://127.0.0.1:9";
    let (registry, _ctx, http_router, gateway, grpc_hits) = igw_grpc_switch_setup(http_url).await;
    holding_rpm_on(&http_router, 1).await;

    drop(place_ahead_for(&http_router, "auth:limited"));
    let limited_caller = TenantRequestMeta::new(TenantKey::new("auth:limited"));
    let stated = http_router
        .policy_registry
        .callers()
        .states(placement::Stated::nothing(), Some(&limited_caller));
    let miss = placement::OwnPlacer(http_router.policy_registry.engine())
        .select_single(
            &http_router.worker_registry,
            &http_router.policy_registry,
            "m",
            RoutingPool::HttpRegular,
            None,
            PlacementInputs::default(),
            || stated,
        )
        .expect_err("second ask hits tenant 1 RPM limit");
    let refusal = http_router.selection_refusal("m", "m", None, miss);
    assert!(
        matches!(
            &refusal,
            SelectionRefusal::Ready(resp)
                if resp.status() == StatusCode::TOO_MANY_REQUESTS
                    && extract_error_code_from_response(resp) == placement::POLICY_RATE_LIMIT_CODE
        ),
        "expected Ready(429 policy_rate_limit)"
    );

    assert!(registry.remove_by_url(http_url).is_some());
    registry.register_or_replace(Arc::new(grpc_worker_of("grpc://127.0.0.1:50056", "m")));
    registry.register_or_replace(Arc::new(grpc_worker_of("grpc://127.0.0.1:50057", "other")));

    let mut req_m = streamed_chat();
    req_m.extensions_mut().insert(limited_caller.clone());
    HandedBack::carry_refusal(&mut req_m, "m", refusal);
    let caller_m = req_m
        .extensions()
        .get::<TenantRequestMeta>()
        .cloned()
        .expect("caller");
    let (answer_m, rows) = with_rows(
        "smg_router_",
        gateway.route_chat(None, &caller_m, Arc::new(asking("hello", false)), "m"),
    )
    .await;
    assert_eq!(answer_m.status(), StatusCode::TOO_MANY_REQUESTS);
    assert_eq!(
        extract_error_code_from_response(&answer_m),
        placement::POLICY_RATE_LIMIT_CODE
    );
    assert!(!is_retryable_response(&answer_m));
    assert_eq!(grpc_hits.load(Ordering::SeqCst), 0);
    for (family, expected) in [
        (
            "smg_router_requests_total{",
            &[
                r#"router_type="http""#,
                r#"backend_type="regular""#,
                r#"connection_mode="http""#,
                r#"model="m""#,
                r#"endpoint="chat""#,
                r#"streaming="false""#,
            ][..],
        ),
        (
            "smg_router_request_errors_total{",
            &[
                r#"router_type="http""#,
                r#"backend_type="regular""#,
                r#"connection_mode="http""#,
                r#"model="m""#,
                r#"endpoint="chat""#,
                r#"error_type="rate_limit_error""#,
                r#"reason="overload_shed""#,
            ][..],
        ),
    ] {
        let counted: Vec<&String> = rows.iter().filter(|row| row.starts_with(family)).collect();
        assert!(
            counted.len() == 1
                && expected.iter().all(|label| counted[0].contains(label))
                && counted[0].ends_with(" 1"),
            "{counted:?}"
        );
    }

    let mut req_other = streamed_chat();
    req_other.extensions_mut().insert(limited_caller);
    HandedBack::carry_refusal(
        &mut req_other,
        "m",
        SelectionRefusal::Ready(placement::rate_limited(None, None)),
    );
    let caller_other = req_other
        .extensions()
        .get::<TenantRequestMeta>()
        .cloned()
        .expect("caller");
    let mut chat_other = asking("hello", false);
    chat_other.model = "other".to_owned();
    let answer_other = gateway
        .route_chat(None, &caller_other, Arc::new(chat_other), "other")
        .await;
    assert_eq!(answer_other.status(), StatusCode::OK);
    assert_eq!(grpc_hits.load(Ordering::SeqCst), 1);
}

#[tokio::test]
async fn a_handed_back_preemption_records_unavailable_overload_shed_on_http_and_igw() {
    use std::num::NonZeroU16;

    let http_url = "http://127.0.0.1:9";
    let (registry, _ctx, http_router, gateway, grpc_hits) = igw_grpc_switch_setup(http_url).await;
    holding_rpm_on(&http_router, 1).await;

    let mut req_http = streamed_chat();
    req_http
        .extensions_mut()
        .insert(TenantRequestMeta::new(TenantKey::new("auth:http-preempt")));
    HandedBack::carry(
        &mut req_http,
        "m",
        HandedBackOutcome::PutOut(placement::preempted(Some(NonZeroU16::MIN))),
        None,
    );
    let caller_http = req_http
        .extensions()
        .get::<TenantRequestMeta>()
        .cloned()
        .expect("caller");
    let (answer_http, rows_http) = with_rows(
        "smg_router_request_errors_total{",
        http_router.route_chat(None, &caller_http, Arc::new(asking("hello", false)), "m"),
    )
    .await;
    assert_eq!(answer_http.status(), StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(
        extract_error_code_from_response(&answer_http),
        placement::PREEMPTED_CODE
    );
    assert_eq!(rows_http.len(), 1, "{rows_http:?}");
    assert!(
        rows_http[0].contains(r#"error_type="unavailable""#)
            && rows_http[0].contains(r#"reason="overload_shed""#)
            && rows_http[0].ends_with(" 1"),
        "{rows_http:?}"
    );

    assert!(registry.remove_by_url(http_url).is_some());
    registry.register_or_replace(Arc::new(grpc_worker_of("grpc://127.0.0.1:50058", "m")));
    let mut req_igw = streamed_chat();
    req_igw
        .extensions_mut()
        .insert(TenantRequestMeta::new(TenantKey::new("auth:igw-preempt")));
    HandedBack::carry(
        &mut req_igw,
        "m",
        HandedBackOutcome::PutOut(placement::preempted(Some(NonZeroU16::MIN))),
        None,
    );
    let caller_igw = req_igw
        .extensions()
        .get::<TenantRequestMeta>()
        .cloned()
        .expect("caller");
    let (answer_igw, rows_igw) = with_rows(
        "smg_router_request_errors_total{",
        gateway.route_chat(None, &caller_igw, Arc::new(asking("hello", false)), "m"),
    )
    .await;
    assert_eq!(answer_igw.status(), StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(
        extract_error_code_from_response(&answer_igw),
        placement::PREEMPTED_CODE
    );
    assert_eq!(grpc_hits.load(Ordering::SeqCst), 0);
    assert_eq!(rows_igw.len(), 1, "{rows_igw:?}");
    assert!(
        rows_igw[0].contains(r#"error_type="unavailable""#)
            && rows_igw[0].contains(r#"reason="overload_shed""#)
            && rows_igw[0].ends_with(" 1"),
        "{rows_igw:?}"
    );
}

pub(super) fn worker_of(url: &str, model: &str) -> BasicWorker {
    let worker = BasicWorkerBuilder::new(url).worker_type(WorkerType::Regular);
    let worker = worker.health_config(no_health_check());
    worker.models(vec![ModelCard::new(model)]).build()
}

fn size(request: &ChatCompletionRequest) -> u32 {
    let stated = request.routing_text().len();
    u32::try_from(stated).expect("a short text") / TEXT_BYTES_PER_TOKEN
}

async fn sized_on(router: &Router, capacity: u32, holders: bool) {
    let (mut written, profile) = if holders {
        let preset = PolicySpec::preset("cache_aware").expect("a stock preset");
        let written = serde_json::to_value(preset).expect("the preset's text");
        (written, "cache_aware")
    } else {
        let written = json!({
            "apiVersion": "smg.policy/v1",
            "generation": 1,
            "profiles": { "p": { "filter": ["healthy"], "pick": "round-robin" } },
        });
        (written, "p")
    };
    written["admissions"] = json!({ "batch": {
        "load_limits": {
            "single": [{
                "limit": capacity,
                "metrics": [{ "name": "sent.uncached_tokens" }],
            }],
        },
        "scheduler": {
            "retry_after_s": { "min": 3, "max": 3 },
            "queues": [{ "priority": 0, "size": 1, "timeout_ms": 60_000 }],
        },
    } });
    let binding = json!({ "match": { "model": "*" }, "profile": profile, "admission": "batch" });
    written["bindings"] = json!([binding]);
    let document: PolicySpec = serde_json::from_value(written).expect("a policy spec");
    let (workers, policies) = (&router.worker_registry, &router.policy_registry);
    let engine = if holders {
        lending_engine_under(workers, &document, policies)
    } else {
        engine_under(workers, &document)
    };
    policies.set_engine(engine);
    // Yield so the engine reads the registry before dispatch; a worker's join clears sends
    // counted before it.
    tokio::task::yield_now().await;
}

async fn read_whole(router: &Router, request: ChatCompletionRequest) {
    let answer = sent(router, request).await;
    assert_eq!(answer.status(), StatusCode::OK);
    let read = answer.into_body().collect().await;
    read.expect("the answer to its end");
}

struct Chats {
    texts: [String; 3],
    whole: [u32; 3],
    counted: [u32; 3],
    capacity: u32,
    holders: bool,
}

impl Chats {
    fn unheld() -> Self {
        let texts = [("a", 8_000), ("b", 400), ("c", 8_000)];
        Self {
            texts: texts.map(|(letter, bytes)| letter.repeat(bytes)),
            whole: [2_000, 100, 2_000],
            counted: [2_000, 100, 2_000],
            capacity: 2_100,
            holders: false,
        }
    }

    fn held() -> Self {
        let head = "a".repeat(24_000);
        let ends = ["a".repeat(8_000), "b".repeat(8_000)];
        let [first, second] = ends.map(|end| format!("{head}{end}"));
        Self {
            texts: [first, second, "c".repeat(20_000)],
            whole: [8_000, 8_000, 5_000],
            counted: [8_000, 2_000, 5_000],
            capacity: 10_000,
            holders: true,
        }
    }
}

async fn a_line_of_the_tokens_left_holds_a_chat_until_they_fall(streamed: bool, chats: Chats) {
    let [first, second, third] = chats.counted;
    let (whole, capacity) = (chats.whole, chats.capacity);
    let [opening, passing, waiting] = chats.texts.map(|text| asking(&text, streamed));
    let sized = [size(&opening), size(&passing), size(&waiting)];
    assert_eq!(sized, whole, "four bytes a token");
    assert_eq!(first + second, capacity, "the two sends fill the limit");
    let counts_whole = whole[0] + whole[1] == capacity;
    assert_ne!(counts_whole, chats.holders, "a held part counts less");
    let (url, taken, let_go) = holding_worker().await;
    let workers = vec![plain_worker(&url)];
    let router = streaming_router_with_registry(Arc::new(engine_registry()), 1024 * 1024, workers);
    sized_on(&router, capacity, chats.holders).await;
    let at_worker = || taken.load(Ordering::SeqCst);
    let reads = |tokens: u32| [(f64::from(tokens), f64::from(capacity))];
    let stage = Cell::new(0);

    let ahead = read_whole(&router, opening);
    let beside = async {
        until("the first chat's readings", || stage.get() >= 1).await;
        read_whole(&router, passing).await;
    };
    let behind = async {
        until("the second chat's readings", || stage.get() == 2).await;
        read_whole(&router, waiting).await;
    };
    let steps = async {
        until("the first chat at its worker", || at_worker() == 1).await;
        assert_eq!(line(&router), reads(first), "the first chat's tokens");
        stage.set(1);
        until("the second chat at the worker", || at_worker() == 2).await;
        assert_eq!(line(&router), reads(first + second), "the two fill it");
        assert_eq!(counted(&router), (2, 0), "the second chat passes at once");
        stage.set(2);
        until("the third chat's ticket", || counted(&router) == (2, 1)).await;
        assert_eq!(at_worker(), 2, "a held chat reaches no worker");
        assert_eq!(line(&router), reads(first + second), "the two sends alone");
        let_go.notify_one();
        until("the held chat at its worker", || at_worker() == 3).await;
        let after = reads(second + third);
        until("the first chat's tokens fell", || line(&router) == after).await;
        let_go.notify_one();
        let_go.notify_one();
    };
    tokio::join!(ahead, beside, behind, steps);
    until("a load limit that reads no token", || {
        line(&router) == reads(0)
    })
    .await;
    assert_eq!(counted(&router), (2, 1), "a turn's pass counts no more");
}

#[tokio::test]
async fn a_line_of_the_tokens_left_holds_a_chat_until_a_whole_answer_ends() {
    a_line_of_the_tokens_left_holds_a_chat_until_they_fall(false, Chats::unheld()).await;
}

#[tokio::test]
async fn a_line_of_the_tokens_left_holds_a_chat_until_a_stream_ends() {
    a_line_of_the_tokens_left_holds_a_chat_until_they_fall(true, Chats::unheld()).await;
}

#[tokio::test]
async fn a_line_of_the_tokens_left_counts_a_chat_less_its_held_part() {
    a_line_of_the_tokens_left_holds_a_chat_until_they_fall(false, Chats::held()).await;
}

#[tokio::test]
async fn a_line_of_the_tokens_left_counts_a_streamed_chat_less_its_held_part() {
    a_line_of_the_tokens_left_holds_a_chat_until_they_fall(true, Chats::held()).await;
}

fn asking_for(model: &str, content: &str) -> ChatCompletionRequest {
    let written = json!({
        "model": model,
        "stream": false,
        "messages": [{"role": "user", "content": content}],
    });
    serde_json::from_value(written).expect("a chat request")
}

async fn read_whole_for(router: &Router, model: &str, content: &str) {
    let tenant = TenantRequestMeta::new(TenantKey::new("test-tenant"));
    let request = Arc::new(asking_for(model, content));
    let answer = router.route_chat(None, &tenant, request, model).await;
    assert_eq!(answer.status(), StatusCode::OK);
    let read = answer.into_body().collect().await;
    read.expect("the answer to its end");
}

fn ordered_holding_spec(order: &str) -> PolicySpec {
    let mut queue = json!({ "priority": 0, "size": 10, "timeout_ms": 60_000, "order": order });
    if order != "fifo" {
        queue["starvation_threshold_ms"] = json!(50_000);
    }
    let scheduler = json!({
        "retry_after_s": { "min": 1, "max": 2 },
        "queues": [queue]
    });
    let written = json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "tenants": { "*": { "max_priority": 100 } },
        "profiles": { "p": { "filter": ["healthy"], "pick": "round-robin" } },
        "admissions": {
            "batch": {
                "load_limits": {
                    "single": [{ "limit": 1, "metrics": [{ "name": "sent.requests" }] }]
                },
                "scheduler": scheduler
            }
        },
        "bindings": [{ "match": { "model": "*" }, "profile": "p", "admission": "batch" }]
    });
    serde_json::from_value(written).expect("a policy spec")
}

#[expect(
    clippy::disallowed_methods,
    reason = "test stub server lives for the duration of the test process"
)]
async fn recording_holding_worker() -> (String, Arc<parking_lot::Mutex<Vec<String>>>, Arc<Notify>) {
    let seen = Arc::new(parking_lot::Mutex::new(Vec::new()));
    let let_go = Arc::new(Notify::new());
    let (recorded, gate) = (Arc::clone(&seen), Arc::clone(&let_go));
    let answer = move |body: Bytes| {
        let (recorded, gate) = (Arc::clone(&recorded), Arc::clone(&gate));
        async move {
            let asked: Value = serde_json::from_slice(&body).expect("a chat request");
            let content = asked["messages"][0]["content"]
                .as_str()
                .expect("user message text")
                .to_owned();
            if content != "probe" {
                recorded.lock().push(content);
                gate.notified().await;
            }
            let head = [(CONTENT_TYPE, "application/json")];
            (head, r#"{"choices":[]}"#).into_response()
        }
    };
    let answers = axum::Router::new().route("/v1/chat/completions", axum::routing::post(answer));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("a loopback port");
    let address = listener.local_addr().expect("the port's address");
    tokio::spawn(async move {
        let served = axum::serve(listener, answers).await;
        served.expect("the stub serves");
    });
    (format!("http://{address}"), seen, let_go)
}

#[tokio::test]
async fn a_smallest_first_queue_buffers_plain_http_requests_while_unsized_orders_stream() {
    let (url, _seen, _let_go) = recording_holding_worker().await;
    for (order, buffers) in [
        ("smallest-first", true),
        ("fifo", false),
        ("tenant-fair", false),
        ("first-fit", false),
        ("best-fit", false),
    ] {
        let workers = vec![plain_worker(&url)];
        let mut router =
            streaming_router_with_registry(Arc::new(engine_registry()), 1024 * 1024, workers);
        router.retry_config.max_retries = 1;
        let engine = engine_under(&router.worker_registry, &ordered_holding_spec(order));
        router.policy_registry.set_engine(engine);
        tokio::task::yield_now().await;

        let probe = asking("probe", false);
        let (result, rows) = with_rows(
            "smg_router_request_body_path_total{",
            router.route_streaming_request(streamed(&probe), "/v1/chat/completions", false),
        )
        .await;
        assert_eq!(result.is_err(), buffers, "order={order}");
        let expected = if buffers {
            r#"smg_router_request_body_path_total{path="buffered",reason="policy_needs_text"} 1"#
        } else {
            r#"smg_router_request_body_path_total{path="streamed",reason="pure_forward"} 1"#
        };
        assert_eq!(rows, [expected], "order={order}");
    }
}

#[tokio::test]
async fn a_smallest_first_queue_dispatches_a_smaller_plain_http_chat_first() {
    let (url, seen, let_go) = recording_holding_worker().await;
    let workers = vec![plain_worker(&url)];
    let mut router =
        streaming_router_with_registry(Arc::new(engine_registry()), 1024 * 1024, workers);
    router.retry_config.max_retries = 1;
    let engine = engine_under(
        &router.worker_registry,
        &ordered_holding_spec("smallest-first"),
    );
    router.policy_registry.set_engine(engine);
    tokio::task::yield_now().await;

    let at_worker = || seen.lock().len();
    let large_prompt = "w".repeat(400);
    let stage = Cell::new(0_u8);
    let ahead = read_whole(&router, asking("ahead", false));
    let large = async {
        until("ahead at worker", || stage.get() >= 1).await;
        read_whole(&router, asking(&large_prompt, false)).await;
    };
    let small = async {
        until("large held", || stage.get() >= 2).await;
        read_whole(&router, asking("small", false)).await;
    };
    let steps = async {
        until("ahead at worker", || at_worker() == 1).await;
        stage.set(1);
        until("large held", || counted(&router) == (1, 1)).await;
        stage.set(2);
        until("small held", || counted(&router) == (1, 2)).await;
        let_go.notify_one();
        until("second chat at worker", || at_worker() == 2).await;
        let_go.notify_one();
        until("third chat at worker", || at_worker() == 3).await;
        let_go.notify_one();
    };
    tokio::join!(ahead, large, small, steps);
    until("all sends ended", || line(&router) == [(0.0, 1.0)]).await;
    assert_eq!(
        *seen.lock(),
        vec!["ahead".to_owned(), "small".to_owned(), large_prompt]
    );
}

#[cfg(any(target_os = "linux", target_os = "macos"))]
mod under_controller {
    use std::net::SocketAddr;

    use super::{
        super::{
            realtime_under_controller::{booked, gateway, tell, under_a_controller, Served},
            tests::fixed_status_upstream,
        },
        *,
    };
    use crate::{
        app_context::worker_follower_tests::{shadows_in, spec_applied, MODEL},
        routers::common::placement::hold::holding_spec,
        server::http_client_builder,
    };

    const WITHIN: Duration = Duration::from_secs(20);

    async fn chat_of_the_model(router: &Router, streamed: bool) -> Response {
        let written = json!({
            "model": MODEL,
            "stream": streamed,
            "messages": [{"role": "user", "content": "hello"}],
        });
        let request: ChatCompletionRequest =
            serde_json::from_value(written).expect("a chat request");
        let tenant = TenantRequestMeta::new(TenantKey::new("test-tenant"));
        let answer = router.route_chat(None, &tenant, Arc::new(request), MODEL);
        answer.await
    }

    struct Page {
        url: String,
        client: reqwest::Client,
    }

    impl Page {
        fn of(admin: SocketAddr) -> Self {
            let client = http_client_builder().no_proxy().build();
            Self {
                url: format!("http://{admin}/metrics"),
                client: client.expect("a client"),
            }
        }

        async fn read(&self) -> String {
            let page = self.client.get(&self.url).send().await;
            let page = page.expect("the admin listener answers").text().await;
            page.expect("the page's text")
        }

        async fn line_and_held(&self) -> (Vec<f64>, Vec<f64>) {
            let page = self.read().await;
            let rows = |family: &str| -> Vec<f64> {
                let named = format!("{family}{{admission=\"batch\"");
                let rows = page.lines().filter(|row| row.starts_with(&named));
                let value = |row: &str| row.rsplit(' ').next().and_then(|value| value.parse().ok());
                rows.map(|row| value(row).expect("a row ends in its value"))
                    .collect()
            };
            (
                rows("smg_policy_admission_load_limit_use_ratio"),
                rows("smg_policy_admission_held"),
            )
        }

        async fn until_reads(&self, what: &str, (line, held): (f64, f64)) {
            let wanted = (vec![line], vec![held]);
            let reads = async {
                while self.line_and_held().await != wanted {
                    tokio::time::sleep(Duration::from_millis(5)).await;
                }
            };
            if tokio::time::timeout(WITHIN, reads).await.is_err() {
                let last = self.line_and_held().await;
                panic!("timed out waiting for {what}: the page reads {last:?}");
            }
        }
    }

    async fn a_chat_its_controller_holds_passes_at_the_end_of_the_chat_ahead(streamed: bool) {
        let spec = holding_spec(60_000, false);
        let pushed = spec.digest().expect("the spec's digest");
        let spec = serde_json::to_string(&spec).expect("the spec's text");
        let case = |served: Served| async move {
            let (url, taken, let_go) = holding_worker().await;
            let row = tell(&served, &url, false);
            let (app, router) = gateway(served.address, 1).await;
            let engine = app.policy_registry.engine().expect("the engine runs");
            let in_force = || spec_applied(engine, |spec| spec.digest() == Some(pushed));
            until("the controller's spec in force", in_force).await;
            let (page, at_worker) = (Page::of(served.admin), || taken.load(Ordering::SeqCst));
            let (answered, filled) = (Cell::new(false), Cell::new(false));
            let open = || at_worker() == 1 && (answered.get() || !streamed);

            let ahead = async {
                let answer = chat_of_the_model(&router, streamed).await;
                assert_eq!(answer.status(), StatusCode::OK);
                answered.set(true);
                let read = answer.into_body().collect().await;
                read.expect("the answer to its end");
                assert_eq!(
                    at_worker(),
                    1,
                    "the held chat is at no worker ahead of this end"
                );
            };
            let behind = async {
                until("the first chat's send on the load limit", || filled.get()).await;
                let answer = chat_of_the_model(&router, streamed).await;
                assert_eq!(answer.status(), StatusCode::OK);
                let read = answer.into_body().collect().await;
                read.expect("the answer to its end");
            };
            let steps = async {
                until("the first chat's open answer", open).await;
                page.until_reads("the first chat's send on the load limit", (1.0, 0.0))
                    .await;
                filled.set(true);
                page.until_reads("the second chat's ticket", (1.0, 1.0))
                    .await;
                assert_eq!(at_worker(), 1, "a held chat reaches no worker");
                assert_eq!(booked(&served, row), 1, "a ticket books no worker");
                let_go.notify_one();
                until("the held chat at its worker", || at_worker() == 2).await;
                page.until_reads(
                    "the first chat's send left the load limit at its end",
                    (1.0, 0.0),
                )
                .await;
                let_go.notify_one();
            };
            tokio::join!(ahead, behind, steps);
            page.until_reads("a load limit that reads no send", (0.0, 0.0))
                .await;
            let left = || booked(&served, row) == 0;
            until("every lease to leave the controller's file", left).await;
        };
        under_a_controller(&spec, case).await;
    }

    #[tokio::test]
    async fn a_chat_its_controller_holds_passes_where_the_whole_answer_ahead_of_it_ends() {
        a_chat_its_controller_holds_passes_at_the_end_of_the_chat_ahead(false).await;
    }

    #[tokio::test]
    async fn a_chat_its_controller_holds_passes_where_the_stream_ahead_of_it_ends() {
        a_chat_its_controller_holds_passes_at_the_end_of_the_chat_ahead(true).await;
    }

    #[tokio::test]
    async fn a_smallest_first_queue_under_a_controller_buffers_and_dispatches_smaller_first() {
        let spec = ordered_holding_spec("smallest-first");
        let pushed = spec.digest().expect("the spec's digest");
        let text = serde_json::to_string(&spec).expect("the spec's text");
        let case = |served: Served| async move {
            let (url, seen, let_go) = recording_holding_worker().await;
            let row = tell(&served, &url, false);
            let (app, mut router) = gateway(served.address, 1).await;
            router.retry_config.max_retries = 1;
            let engine = app.policy_registry.engine().expect("the engine runs");
            let in_force = || {
                spec_applied(engine, |spec| spec.digest() == Some(pushed))
                    && app.policy_registry.any_policy_needs_request_body(None)
            };
            until("the controller's spec and body policy in force", in_force).await;

            let probe = asking_for(MODEL, "probe");
            let (streamed_out, rows) = with_rows(
                "smg_router_request_body_path_total{",
                router.route_streaming_request(streamed(&probe), "/v1/chat/completions", false),
            )
            .await;
            assert!(
                streamed_out.is_err(),
                "smallest-first must hand back plain HTTP bodies to the buffered path"
            );
            assert_eq!(
                rows,
                [
                    r#"smg_router_request_body_path_total{path="buffered",reason="policy_needs_text"} 1"#
                ]
            );

            let page = Page::of(served.admin);
            let at_worker = || seen.lock().len();
            let large_prompt = "w".repeat(400);
            let stage = Cell::new(0_u8);
            let ahead = async {
                read_whole_for(&router, MODEL, "ahead").await;
            };
            let large = async {
                until("ahead fills controller limit", || stage.get() >= 1).await;
                read_whole_for(&router, MODEL, &large_prompt).await;
            };
            let small = async {
                until("large waits in controller queue", || stage.get() >= 2).await;
                read_whole_for(&router, MODEL, "small").await;
            };
            let steps = async {
                until("ahead at worker", || at_worker() == 1).await;
                page.until_reads("ahead fills limit", (1.0, 0.0)).await;
                stage.set(1);
                page.until_reads("large held", (1.0, 1.0)).await;
                stage.set(2);
                page.until_reads("small held", (1.0, 2.0)).await;
                let_go.notify_one();
                until("second chat at worker", || at_worker() == 2).await;
                let_go.notify_one();
                until("third chat at worker", || at_worker() == 3).await;
                let_go.notify_one();
            };
            tokio::join!(ahead, large, small, steps);
            page.until_reads("all sends ended", (0.0, 0.0)).await;
            until("leases cleared", || booked(&served, row) == 0).await;
            assert_eq!(
                *seen.lock(),
                vec!["ahead".to_owned(), "small".to_owned(), large_prompt]
            );
        };
        under_a_controller(&text, case).await;
    }

    const CANARIED: &str = "auth:canaried";

    fn shadowed(canaried: bool) -> PolicySpec {
        let in_turn = || json!({ "filter": ["healthy"], "pick": "round-robin" });
        let mut tenants = json!({});
        let mut profiles = json!({ "live": in_turn(), "twin": in_turn() });
        let mut binding = json!({
            "match": { "model": "*" },
            "profile": "live",
            "compare": "twin",
        });
        if canaried {
            tenants[CANARIED] = json!({});
            profiles["next"] = in_turn();
            binding["canary"] = json!({ "profile": "next", "tenants": [CANARIED] });
        }
        let spec = json!({
            "apiVersion": "smg.policy/v1",
            "generation": 1,
            "tenants": tenants,
            "profiles": profiles,
            "bindings": [binding],
        });
        serde_json::from_value(spec).expect("a policy spec")
    }

    async fn chatting_under(served: &Served, spec: &PolicySpec) -> (Arc<AppContext>, Router) {
        let paths = ["/v1/chat/completions"];
        let (url, _hits) = fixed_status_upstream(&paths, StatusCode::OK).await;
        tell(served, &url, false);
        let (app, router) = gateway(served.address, 1).await;
        let pushed = spec.digest().expect("the spec's digest");
        let engine = app.policy_registry.engine().expect("the engine runs");
        let in_force = || spec_applied(engine, |spec| spec.digest() == Some(pushed));
        until("the controller's spec in force", in_force).await;
        (app, router)
    }

    fn stands(app: &AppContext) -> bool {
        let under = app.policy_registry.controller();
        under.expect("the registry's cell is set").link.stands()
    }

    async fn chat_by(router: &Router, tenant: &str) -> (StatusCode, bool) {
        let written = json!({
            "model": MODEL,
            "messages": [{"role": "user", "content": "hello"}],
        });
        let request: ChatCompletionRequest =
            serde_json::from_value(written).expect("a chat request");
        let tenant = TenantRequestMeta::new(TenantKey::new(tenant));
        let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
        let chat = async {
            let answer = router.route_chat(None, &tenant, Arc::new(request), MODEL);
            let answer = answer.await;
            let status = answer.status();
            let read = answer.into_body().collect().await;
            drop(read.expect("the answer to its end"));
            status
        };
        let mut chat = std::pin::pin!(chat);
        let polled = std::future::poll_fn(|context| {
            let poll = || Future::poll(chat.as_mut(), context);
            ::metrics::with_local_recorder(&recorder, poll)
        });
        let status = polled.await;
        let counted = recorder.handle().render();
        let mut selections = counted
            .lines()
            .filter(|line| line.starts_with("smg_worker_selection_total{"));
        let by_controller = selections.any(|line| line.contains("policy=\"controller\""));
        (status, by_controller)
    }

    async fn chat_once(router: &Router, tenant: &str, asked: &mut u64) -> bool {
        let (status, answered) = chat_by(router, tenant).await;
        *asked += 1;
        assert_eq!(status, StatusCode::OK, "chat {asked}");
        if !answered {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        answered
    }

    async fn chats_until_answered(
        router: &Router,
        wanted: u64,
        mut tenant: impl FnMut() -> &'static str,
    ) -> u64 {
        let (mut asked, mut answered) = (0_u64, 0_u64);
        let all = async {
            while answered < wanted {
                answered += u64::from(chat_once(router, tenant(), &mut asked).await);
            }
        };
        let all = tokio::time::timeout(WITHIN, all).await;
        assert!(
            all.is_ok(),
            "its controller answers {wanted} chats: {answered} of {asked} asked"
        );
        asked
    }

    #[tokio::test]
    async fn a_shadow_of_its_controllers_spec_is_decided_beside_each_http_chat() {
        const AGREED: u64 = 5;
        let spec = shadowed(false);
        let text = serde_json::to_string(&spec).expect("the spec's text");
        let case = |served: Served| async move {
            let (app, router) = chatting_under(&served, &spec).await;
            let page = Page::of(served.admin);
            let (mut asked, mut answered) = (0_u64, 0_u64);
            let mut read = page.read().await;
            let told = async {
                while shadows_in(&read, Some("agreed")) < AGREED {
                    if chat_once(&router, "auth:third", &mut asked).await {
                        answered += 1;
                        read = page.read().await;
                    }
                }
            };
            let told = tokio::time::timeout(WITHIN, told).await;
            let all = shadows_in(&read, None);
            assert!(
                told.is_ok(),
                "the page tells {AGREED} shadows that agreed: {all} of {answered} answered, {asked} asked"
            );
            assert!(
                (answered..=asked).contains(&all),
                "one shadow for each chat its controller decides: {all} of {asked} asked"
            );
            let apart =
                shadows_in(&read, Some("other-target")) + shadows_in(&read, Some("other-outcome"));
            assert_eq!(apart, 0, "the twin picks the live profile's worker");
            assert!(stands(&app), "the session stood throughout");
        };
        under_a_controller(&text, case).await;
    }

    #[tokio::test]
    async fn a_canary_by_tenants_of_its_controllers_spec_takes_its_tenants_http_chats() {
        const ANSWERED: u64 = 4;
        let spec = shadowed(true);
        let text = serde_json::to_string(&spec).expect("the spec's text");
        let case = |served: Served| async move {
            let (app, router) = chatting_under(&served, &spec).await;
            let page = Page::of(served.admin);

            chats_until_answered(&router, ANSWERED, || CANARIED).await;
            let beside = shadows_in(&page.read().await, None);
            assert_eq!(beside, 0, "no shadow beside the canary's own chats");

            let mut turns = 0_u32;
            let others = || {
                turns += 1;
                if turns % 2 == 1 {
                    "auth:third"
                } else {
                    "auth:other"
                }
            };
            let asked = chats_until_answered(&router, ANSWERED, others).await;
            let read = page.read().await;
            let all = shadows_in(&read, None);
            assert!(
                (ANSWERED..=asked).contains(&all),
                "one shadow for each other chat its controller decides: {all} of {asked} asked"
            );
            let apart =
                shadows_in(&read, Some("other-target")) + shadows_in(&read, Some("other-outcome"));
            assert_eq!(apart, 0, "the twin picks the live profile's worker");
            assert!(stands(&app), "the session stood throughout");
        };
        under_a_controller(&text, case).await;
    }

    fn one_request_per_tenant() -> PolicySpec {
        let mut spec = serde_json::to_value(holding_spec(60_000, false)).expect("spec json");
        spec["admissions"]["batch"]["share"] = json!(1.0);
        spec["admissions"]["batch"]["rate_limits"] =
            json!([{ "by": "tenant", "requests_per_minute": 1, "mode": "enforce" }]);
        serde_json::from_value(spec).expect("valid policy spec")
    }

    /// Hold preparation between logical dispatch and the first transport poll.
    struct HeldRender {
        chat: ChatCompletionRequest,
        rendering: mpsc::UnboundedSender<std::sync::mpsc::Sender<()>>,
    }

    impl GenerationRequest for HeldRender {
        fn is_stream(&self) -> bool {
            false
        }
        fn get_model(&self) -> Option<&str> {
            Some(MODEL)
        }
        fn extract_text_for_routing(&self) -> String {
            self.chat.extract_text_for_routing()
        }
    }

    impl TenantCharge for HeldRender {}

    impl serde::Serialize for HeldRender {
        fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
            let (release, wait) = std::sync::mpsc::channel();
            self.rendering.send(release).expect("render barrier");
            wait.recv_timeout(WITHIN)
                .expect("controller observed the rendering");
            self.chat.serialize(serializer)
        }
    }

    #[tokio::test]
    async fn fence_during_render_keeps_one_controller_dispatch_pending() {
        use smg_worker::{http_dispatch::HttpDrainState, test_support::tracked_http_gate};
        let spec = one_request_per_tenant();
        let pushed = spec.digest().unwrap();
        let spec_text = serde_json::to_string(&spec).unwrap();
        let case = |served: Served| async move {
            let (url, taken, let_go) = holding_worker().await;
            let row = tell(&served, &url, false);
            let (app, mut router) = gateway(served.address, 1).await;
            router.retry_config.max_retries = 1;
            let engine = app.policy_registry.engine().unwrap();
            until("controller spec in force", || {
                engine.spec().digest() == Some(pushed)
            })
            .await;
            let router = Arc::new(router);
            let sending = Arc::clone(&router);
            let (rendering, mut renders) = mpsc::unbounded_channel();
            let tenant = || TenantRequestMeta::new(TenantKey::new("auth:render-expiry"));
            let chat = || {
                let mut chat = asking("hello", false);
                chat.model = MODEL.to_owned();
                chat
            };
            let handle = tokio::runtime::Handle::current();
            let send = tokio::task::spawn_blocking(move || {
                let caller = tenant();
                let body = HeldRender {
                    chat: chat(),
                    rendering,
                };
                handle.block_on(placement::controller_answers_within(
                    WITHIN,
                    cache_trace::scope(true, async {
                        let response = sending
                            .route_typed_request(
                                None,
                                Some(&caller),
                                body,
                                "/v1/chat/completions",
                                MODEL,
                            )
                            .await;
                        (response, cache_trace::captured_selections())
                    }),
                ))
            });
            let release = tokio::time::timeout(WITHIN, renders.recv())
                .await
                .unwrap()
                .expect("rendering began");
            let registry = &router.worker_registry;
            let worker = registry.get_by_url(&url).unwrap();
            let snapshot = registry.get_routing_snapshot(MODEL);
            let gate = tracked_http_gate(snapshot.routing(), &worker);
            assert_eq!(worker.load(), 1, "logical dispatch precedes rendering");
            assert_eq!(booked(&served, row), 1);
            assert_eq!(taken.load(Ordering::SeqCst), 0);
            registry.remove_by_url(&url).unwrap();
            assert_eq!(gate.state(), HttpDrainState::Pending);
            release.send(()).unwrap();
            until("admitted request reaches the worker", || {
                taken.load(Ordering::SeqCst) == 1
            })
            .await;
            assert_eq!(gate.state(), HttpDrainState::Stopped);
            let_go.notify_one();
            let (response, decisions) = tokio::time::timeout(WITHIN, send).await.unwrap().unwrap();
            assert_eq!(decisions.len(), 1);
            assert_eq!(decisions[0]["policy"], "controller");
            assert_eq!(response.status(), StatusCode::OK);
            assert_eq!(gate.state(), HttpDrainState::Stopped);
            drop(response);
            assert_eq!(gate.state(), HttpDrainState::Drained);
            until("controller load cleared", || booked(&served, row) == 0).await;
        };
        placement::controller_answers_within(WITHIN, under_a_controller(&spec_text, case)).await;
    }

    #[tokio::test]
    async fn an_expired_controller_handback_reacquires_a_fresh_lease_without_double_charging() {
        let spec = one_request_per_tenant();
        let pushed = spec.digest().expect("spec digest");
        let spec_text = serde_json::to_string(&spec).expect("spec text");

        let case = |served: Served| async move {
            let (url, taken, let_go) = holding_worker().await;
            let row = tell(&served, &url, false);
            let (app, mut router) = gateway(served.address, 1).await;
            router.retry_config.max_retries = 1;
            let engine = app.policy_registry.engine().expect("engine runs");
            until("controller spec in force", || {
                spec_applied(engine, |spec| spec.digest() == Some(pushed))
            })
            .await;
            let page = Page::of(served.admin);

            let mut ahead_chat = asking("ahead", false);
            ahead_chat.model = MODEL.to_owned();
            let ahead_meta = TenantRequestMeta::new(TenantKey::new("auth:ahead-1"));
            let ahead_fut = router.route_chat(None, &ahead_meta, Arc::new(ahead_chat), MODEL);

            let mut chat = asking("hello", false);
            chat.model = MODEL.to_owned();
            let mut req = streamed(&chat);
            req.extensions_mut()
                .insert(TenantRequestMeta::new(TenantKey::new("auth:ctrl-expired")));
            let stream_fut = async {
                until("ahead reaches worker", || taken.load(Ordering::SeqCst) == 1).await;
                page.until_reads("ahead on load limit", (1.0, 0.0)).await;
                router
                    .route_streaming_request(req, "/v1/chat/completions", false)
                    .await
            };
            let release_fut = async {
                page.until_reads("streamed chat held", (1.0, 1.0)).await;
                router
                    .worker_registry
                    .register_or_replace(Arc::new(worker_of("http://127.0.0.1:10", "other")));
                let_go.notify_one();
            };
            let (ahead_ans, handed, ()) = tokio::join!(ahead_fut, stream_fut, release_fut);
            assert_eq!(ahead_ans.status(), StatusCode::OK);
            let _ = ahead_ans.into_body().collect().await.expect("ahead body");
            let handed = handed.expect_err("handed back by second model");
            let caller = handed
                .extensions()
                .get::<TenantRequestMeta>()
                .cloned()
                .expect("caller");
            let body = handed
                .into_body()
                .collect()
                .await
                .expect("unread body")
                .to_bytes();
            let chat: ChatCompletionRequest = serde_json::from_slice(&body).expect("chat body");
            assert_eq!(booked(&served, row), 1, "controller booked the lease");

            // Wait past the controller's 5s DISPATCH_TTL so the undispatched lease expires.
            tokio::time::sleep(Duration::from_millis(5_200)).await;
            until("controller expires undispatched lease", || {
                booked(&served, row) == 0
            })
            .await;

            let typed = cache_trace::scope(true, async {
                let ans = router
                    .route_chat(None, &caller, Arc::new(chat), MODEL)
                    .await;
                (ans, cache_trace::captured_selections())
            });
            let observe = async {
                until("reacquired request reaches worker", || {
                    taken.load(Ordering::SeqCst) == 2
                })
                .await;
                assert_eq!(
                    booked(&served, row),
                    1,
                    "reacquired placement must hold a live controller booking"
                );
                let_go.notify_one();
            };
            let ((answer, decisions), ()) = tokio::join!(typed, observe);
            assert_eq!(answer.status(), StatusCode::OK);
            assert_eq!(
                decisions.len(),
                1,
                "expired controller lease must be reacquired"
            );
            assert_eq!(
                decisions[0]["policy"], "controller",
                "reselection must come from the controller: {decisions:?}"
            );
            let _ = answer.into_body().collect().await.expect("body");
            page.until_reads("load limit clears", (0.0, 0.0)).await;

            let second_caller = TenantRequestMeta::new(TenantKey::new("auth:ctrl-expired"));
            let mut second_chat = asking("second", false);
            second_chat.model = MODEL.to_owned();
            let second = router
                .route_chat(None, &second_caller, Arc::new(second_chat), MODEL)
                .await;
            assert_eq!(second.status(), StatusCode::TOO_MANY_REQUESTS);
            assert_eq!(
                extract_error_code_from_response(&second),
                placement::POLICY_RATE_LIMIT_CODE
            );
            assert!(stands(&app));
        };
        Box::pin(placement::controller_answers_within(
            WITHIN,
            under_a_controller(&spec_text, case),
        ))
        .await;
    }
}

#[cfg(feature = "gateway-api")]
#[tokio::test(start_paused = true)]
async fn valid_kimi_thinking_keeps_a_carried_timeout_when_the_pool_empties() {
    use smg_worker::inference_pool::InferencePoolKey;
    const MODEL: &str = "carried-timeout/kimi-k3";
    let (url, taken, _go) = holding_worker().await;
    let worker = worker_of(&url, MODEL);
    let router =
        streaming_router_with_registry(Arc::new(engine_registry()), 1024 * 1024, vec![worker]);
    let engine = engine_under(&router.worker_registry, &holding_spec(WAIT_MS, false));
    router.policy_registry.set_engine(engine);
    tokio::task::yield_now().await;
    let scope = InferencePoolScope::new(InferencePoolKey::new("ml", "empty").expect("pool"), None);
    let caller =
        TenantRequestMeta::new(TenantKey::new("test-tenant")).with_extension(Arc::new(scope));
    let chat: ChatCompletionRequest = serde_json::from_value(json!({
        "model":MODEL,"messages":[{"role":"user","content":"hi"}],"thinking":{"effort":"high"}
    }))
    .expect("valid chat");
    let mut request = streamed(&chat);
    request.extensions_mut().insert(caller);
    let mut refusal = error::too_many_requests(placement::HOLD_TIMEOUT_CODE, "hold timeout");
    refusal
        .headers_mut()
        .insert(RETRY_AFTER, HeaderValue::from_static("3"));
    HandedBack::carry_refusal(&mut request, MODEL, SelectionRefusal::Ready(refusal));
    let caller = request
        .extensions()
        .get::<TenantRequestMeta>()
        .expect("caller");
    let answer = router.route_chat(None, caller, Arc::new(chat), MODEL).await;
    assert_eq!(answer.status(), StatusCode::TOO_MANY_REQUESTS);
    assert_eq!(
        extract_error_code_from_response(&answer),
        placement::HOLD_TIMEOUT_CODE
    );
    assert_eq!(answer.headers()[RETRY_AFTER], "3");
    assert_eq!(taken.load(Ordering::SeqCst), 0);
    assert_eq!(engine_rows(&router, "smg_policy_sheds_total{"), 0);
}

#[tokio::test(start_paused = true)]
async fn select_transcription_worker_arms_single_pool_hold_while_ticket_waits() {
    check_single_pool_hold(true);
}

#[tokio::test(start_paused = true)]
async fn select_worker_for_model_arms_single_pool_hold_while_ticket_waits() {
    check_single_pool_hold(false);
}

fn check_single_pool_hold(transcription: bool) {
    const MODEL: &str = "http-pool-hold";
    let worker = worker_of("http://127.0.0.1:9721", MODEL);
    let router =
        streaming_router_with_registry(Arc::new(engine_registry()), 1024 * 1024, vec![worker]);
    let engine = engine_under(&router.worker_registry, &holding_spec(WAIT_MS, false));
    router.policy_registry.set_engine(engine);
    router.policy_registry.single_pool_holds().set_enabled(true);
    let own = placement::OwnPlacer(Some(engine));

    let select = |hold: Option<&placement::RequestHold>| {
        let inputs = PlacementInputs {
            hold,
            ..Default::default()
        };
        if transcription {
            router
                .select_transcription_worker(own, None, MODEL, inputs, None)
                .ok()
        } else {
            router
                .select_worker_for_model(own, None, MODEL, inputs, None, placement::Stated::nothing)
                .ok()
        }
    };
    let full = select(None)
        .expect("first request fills pool")
        .target()
        .guard(None);
    assert_eq!(router.policy_registry.single_pool_holds().tracked(), (0, 0));

    let hold = placement::RequestHold::default();
    assert!(select(Some(&hold)).is_none());
    assert!(hold.waits());
    assert_eq!(
        router.policy_registry.single_pool_holds().tracked(),
        (1, 1),
        "the selection must arm SinglePoolHold while waiting"
    );
    assert!(router
        .policy_registry
        .single_pool_holds()
        .has_other(MODEL, RoutingPool::GrpcPipelineRegular));
    drop((hold, full));
    assert_eq!(router.policy_registry.single_pool_holds().tracked(), (0, 0));
}
