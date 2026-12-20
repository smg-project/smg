//! The route drops the load guard after reading a whole reply. A stream keeps the guard
//! until the client drops the body. In the hold tests the router must report the first
//! chat's end by the time the client finishes reading its reply.
//!
//! The local engine has no load channel. Only the router's end report frees the first
//! send under the one-send limit. The held chat gets its turn at the next upkeep.
//! The waits and the engine's one-second upkeep use the runtime clock.
//!
//! In the prefill tests a worker below its token ceiling takes the next chat regardless
//! of size. A limit on the request itself can hold a chat by its own token count.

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
    tests::{plain_worker, streaming_router},
    *,
};
use crate::{
    config::types::PolicyConfig,
    routers::{
        common::placement::hold::{
            engine_under, holding_spec, lending_engine_under, limited_spec, until,
        },
        grpc::backend_client::BasicWorkerBuilder,
    },
    tenant::TenantKey,
};

const CHUNK: &str = "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"a\"}}]}\n\n";

const DONE: &str = "data: [DONE]\n\n";

/// The worker holds whole replies. Streams send the head and first chunk at once, then wait.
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

/// Returns the response with its body unread.
pub(super) async fn chat(router: &Router, streamed: bool) -> Response {
    sent(router, asking("hello", streamed)).await
}

/// Usage and ceiling are in sends or tokens left to prefill, depending on the load limit.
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
    let router = streaming_router(PolicyConfig::RoundRobin, 1024 * 1024, workers);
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
        assert_eq!(
            line(&router),
            [(1.0, 1.0)],
            "the first chat's send left the load limit at its end"
        );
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

/// With retries disabled, `pure_forward` leaves the request body unread.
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

/// Keep the same local recorder across polls to capture the future's metrics.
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

/// An answer's status, code and body, and its `Retry-After` in seconds.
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

/// Each path counts one shed plus one `full` for a full queue or one `refused` for a rate limit.
async fn refused_alike_on_both_paths(
    router: &Router,
    decided: fn(&Router) -> (u64, u64),
    code: &str,
) -> Vec<String> {
    let before = decided(router);
    let streamed = async {
        let streamed =
            router.route_streaming_request(streamed_chat(), "/v1/chat/completions", false);
        // Follow the server's buffered fallback so a second decision would count.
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
    // A limit's hint shrinks as its budget refills between the two chats.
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
    let mut router = streaming_router(PolicyConfig::RoundRobin, 1024 * 1024, workers);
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
    let mut router = streaming_router(PolicyConfig::RoundRobin, 1024 * 1024, workers);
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
    // A served and a refused streamed chat count under one model label.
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

/// Start with only `m` registered. The unsent placement fills its send limit.
/// Pause time so `other` registers before the ticket expires, making the model ambiguous.
/// If the body names `m`, the typed route must return the timeout without a second ticket
/// or wait. If it names `other`, discard the refusal and place the chat there.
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
    let mut router = streaming_router(PolicyConfig::RoundRobin, 1024 * 1024, vec![]);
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
    let mut router = streaming_router(PolicyConfig::RoundRobin, 1024 * 1024, vec![]);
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

/// If the body names `m`, use its original verdict even if its worker left.
/// Count a carried overload shed only when answering that refusal for `m`.
#[tokio::test(start_paused = true)]
async fn a_handed_back_refusal_keeps_its_verdict_and_counts_its_shed_where_answered() {
    let (url, taken, let_go) = holding_worker().await;
    let mut router = streaming_router(PolicyConfig::RoundRobin, 1024 * 1024, vec![]);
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
            HandedBackRefusal::carry(&mut request, "m", refusal);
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
    let mut router = streaming_router(PolicyConfig::RoundRobin, 1024 * 1024, vec![]);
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
    HandedBackRefusal::carry(&mut request, "m", refusal);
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

pub(super) fn worker_of(url: &str, model: &str) -> BasicWorker {
    let worker = BasicWorkerBuilder::new(url).worker_type(WorkerType::Regular);
    let worker = worker.health_config(no_health_check());
    worker.models(vec![ModelCard::new(model)]).build()
}

/// Before any prefix credit, the engine estimates one token per four bytes of routing text.
fn size(request: &ChatCompletionRequest) -> u32 {
    let stated = request.routing_text().len();
    u32::try_from(stated).expect("a short text") / TEXT_BYTES_PER_TOKEN
}

/// As in `holding_on`, let the engine read the registry before the first send.
/// Without holders, size and send both count the whole prompt. With `cache_aware`,
/// the gateway's trees of sent prompts identify holders. Sizing discounts the longest
/// held prefix. The send discounts only the prefix held by the selected worker.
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
            "mode": "enforce",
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
    tokio::task::yield_now().await;
}

async fn read_whole(router: &Router, request: ChatCompletionRequest) {
    let answer = sent(router, request).await;
    assert_eq!(answer.status(), StatusCode::OK);
    let read = answer.into_body().collect().await;
    read.expect("the answer to its end");
}

/// Arrays follow send order. Prompt sizes and per-worker capacity are in tokens.
struct Chats {
    texts: [String; 3],
    whole: [u32; 3],
    /// Tokens charged per send under the prefix rules in `sized_on`.
    counted: [u32; 3],
    capacity: u32,
    /// Whether the case's profile names the holders of a prompt.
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

    /// Only the second prompt gets credit for a prefix held by the worker (three quarters).
    /// Its last quarter and the whole first prompt together fill the limit.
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
    let router = streaming_router(PolicyConfig::RoundRobin, 1024 * 1024, workers);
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
        assert_eq!(line(&router), after, "the first chat's tokens fell");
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

#[expect(
    clippy::disallowed_methods,
    reason = "bounded test server and proxy; ended when the test completes"
)]
async fn http_dead_worker_case(max_retries: u32) {
    use std::net::SocketAddr;

    use smg_worker::{
        health::circuit_breaker::CircuitState, runtime::StallReason, test_support::RefusedAddress,
    };
    use tokio::{net::TcpStream, sync::watch};

    use crate::routers::common::test_support::fast_retry_config;

    async fn park_http_worker(park_first: usize) -> (SocketAddr, Arc<AtomicUsize>, Arc<Notify>) {
        let taken = Arc::new(AtomicUsize::new(0));
        let let_go = Arc::new(Notify::new());
        let (seen, gate) = (Arc::clone(&taken), Arc::clone(&let_go));
        let answer = move || {
            let (seen, gate) = (Arc::clone(&seen), Arc::clone(&gate));
            async move {
                let seq = seen.fetch_add(1, Ordering::SeqCst);
                if seq < park_first {
                    gate.notified().await;
                }
                ([(CONTENT_TYPE, "application/json")], r#"{"choices":[]}"#).into_response()
            }
        };
        let app = axum::Router::new().route("/v1/chat/completions", axum::routing::post(answer));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("loopback listener");
        let addr = listener.local_addr().expect("listener addr");
        tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });
        (addr, taken, let_go)
    }

    let (backend_a, a_seen, _release_a) = park_http_worker(usize::MAX).await;
    let (backend_b, b_seen, release_b) = park_http_worker(2).await;

    let address = RefusedAddress::reserve_shared();
    let listener = address.listen_shared();
    let (kill_tx, mut kill_rx) = watch::channel(false);
    let active_conns = Arc::new(AtomicUsize::new(0));
    let active = Arc::clone(&active_conns);
    let accept_task = tokio::spawn(async move {
        loop {
            tokio::select! {
                _ = kill_rx.changed() => break,
                accepted = listener.accept() => {
                    let Ok((mut inbound, _)) = accepted else { break };
                    let mut rx = kill_rx.clone();
                    let active = Arc::clone(&active);
                    active.fetch_add(1, Ordering::SeqCst);
                    tokio::spawn(async move {
                        if let Ok(mut outbound) = TcpStream::connect(backend_a).await {
                            tokio::select! {
                                _ = rx.changed() => {}
                                _ = tokio::io::copy_bidirectional(&mut inbound, &mut outbound) => {}
                            }
                        }
                        drop(inbound);
                        active.fetch_sub(1, Ordering::SeqCst);
                    });
                }
            }
        }
        drop(listener);
    });

    let url_a = format!("http://127.0.0.1:{}", address.port());
    let url_b = format!("http://{backend_b}");
    let mut router = streaming_router(
        PolicyConfig::RoundRobin,
        1024 * 1024,
        vec![plain_worker(&url_a), plain_worker(&url_b)],
    );
    router.retry_config = fast_retry_config(max_retries);
    let spec: PolicySpec = serde_json::from_value(json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "profiles": {
            "default": {
                "filter": ["healthy"],
                "score": ["least-requests"],
                "pick": "best"
            }
        },
        "admissions": {
            "gate": {
                "load_limits": {
                    "single": [{
                        "limit": 2,
                        "metrics": [{"name": "sent.in_flight"}]
                    }]
                },
                "scheduler": {
                    "mode": "enforce",
                    "retry_after_s": {"min": 1, "max": 5},
                    "queues": [{"priority": -1, "size": 4, "timeout_ms": 60_000}]
                }
            }
        },
        "bindings": [{"match": {"model": "*"}, "profile": "default", "admission": "gate"}]
    }))
    .expect("valid policy spec");
    let engine = engine_under(&router.worker_registry, &spec);
    router.policy_registry.set_engine(engine);
    tokio::task::yield_now().await;

    let router = Arc::new(router);
    let worker_a = router.worker_registry.get_by_url(&url_a).expect("worker a");
    let worker_b = router.worker_registry.get_by_url(&url_b).expect("worker b");

    let mut standing = Vec::new();
    for expected in 1..=4usize {
        let r = Arc::clone(&router);
        standing.push(tokio::spawn(async move {
            sent(&r, asking("standing", false)).await
        }));
        until("standing http chat at worker", || {
            worker_a.load() + worker_b.load() == expected
                && a_seen.load(Ordering::SeqCst) + b_seen.load(Ordering::SeqCst) == expected
        })
        .await;
    }
    assert_eq!(worker_a.load(), 2);
    assert_eq!(worker_b.load(), 2);

    let waiting = {
        let r = Arc::clone(&router);
        tokio::spawn(async move {
            let mut headers = HeaderMap::new();
            headers.insert("x-smg-priority", HeaderValue::from_static("bulk"));
            let tenant = TenantRequestMeta::new(TenantKey::new("test-tenant"));
            r.route_chat(
                Some(&headers),
                &tenant,
                Arc::new(asking("waiting", false)),
                UNKNOWN_MODEL_ID,
            )
            .await
        })
    };
    until("waiting http chat held", || counted(&router).1 == 1).await;

    let _ = kill_tx.send(true);
    let _ = accept_task.await;
    until("http proxy connections closed", || {
        active_conns.load(Ordering::SeqCst) == 0
    })
    .await;
    while TcpStream::connect(address.addr()).await.is_ok() {
        tokio::task::yield_now().await;
    }

    let response = tokio::time::timeout(Duration::from_secs(10), waiting)
        .await
        .expect("waiting http chat finishes")
        .expect("waiting http task joined");
    assert_eq!(
        response.status(),
        StatusCode::OK,
        "held HTTP chat must succeed on survivor b (max_retries={max_retries})"
    );
    assert!(b_seen.load(Ordering::SeqCst) >= 3);
    assert_eq!(worker_a.stall_reason(), Some(StallReason::Unreachable));
    assert_eq!(worker_a.circuit_breaker_state(), CircuitState::Closed);

    release_b.notify_waiters();
    for handle in standing {
        let _ = tokio::time::timeout(Duration::from_secs(10), handle)
            .await
            .expect("standing http chat settles");
    }
    let expected_b = if max_retries > 1 { 5 } else { 3 };
    assert_eq!(b_seen.load(Ordering::SeqCst), expected_b);

    let basic_a = worker_a
        .as_any()
        .downcast_ref::<BasicWorker>()
        .expect("BasicWorker");
    assert_eq!(
        basic_a.circuit_breaker.load().total_failures(),
        2,
        "only worker a's two killed requests charged its breaker, never the released waiting request"
    );
    drop(address);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn held_http_chat_released_by_dead_worker_goes_to_survivor_without_retries() {
    http_dead_worker_case(1).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn held_http_chat_released_by_dead_worker_skips_dead_worker_on_first_attempt() {
    http_dead_worker_case(5).await;
}

#[tokio::test]
async fn http_application_500_does_not_veto_worker_and_200_clears_unreachable() {
    use smg_worker::{health::circuit_breaker::CircuitState, runtime::StallReason};

    let (url_500, _) =
        tests::fixed_status_upstream(&["/v1/chat/completions"], StatusCode::INTERNAL_SERVER_ERROR)
            .await;
    let router = streaming_router(
        PolicyConfig::RoundRobin,
        1024 * 1024,
        vec![plain_worker(&url_500)],
    );
    let worker_500 = router
        .worker_registry
        .get_by_url(&url_500)
        .expect("500 worker");
    let answer = sent(&router, asking("app-err", false)).await;
    assert_eq!(answer.status(), StatusCode::INTERNAL_SERVER_ERROR);
    assert_eq!(worker_500.stall_reason(), None);
    assert!(worker_500.is_available());
    assert_eq!(worker_500.circuit_breaker_state(), CircuitState::Closed);

    let (url_200, _) =
        tests::fixed_status_upstream(&["/v1/chat/completions"], StatusCode::OK).await;
    let router_200 = streaming_router(
        PolicyConfig::RoundRobin,
        1024 * 1024,
        vec![plain_worker(&url_200)],
    );
    let worker_200 = router_200
        .worker_registry
        .get_by_url(&url_200)
        .expect("200 worker");
    worker_200.set_stall(Some(StallReason::Unreachable));
    assert_eq!(worker_200.stall_reason(), Some(StallReason::Unreachable));
    let answer = sent(&router_200, asking("recover", false)).await;
    assert_eq!(answer.status(), StatusCode::OK);
    assert_eq!(
        worker_200.stall_reason(),
        None,
        "a valid HTTP answer clears an unreachable veto"
    );
}

/// These tests require a controller build.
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
        app_context::worker_follower_tests::{shadows_in, MODEL},
        routers::common::placement::hold::holding_spec,
        server::http_client_builder,
    };

    /// Allow time for another task to run on a busy machine.
    const WITHIN: Duration = Duration::from_secs(20);

    /// Use the model registered with the controller and leave the response body unread.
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

        /// Compare counts from the same read of the controller's metrics.
        async fn read(&self) -> String {
            let page = self.client.get(&self.url).send().await;
            let page = page.expect("the admin listener answers").text().await;
            page.expect("the page's text")
        }

        /// Usage is a fraction of the ceiling. The held count measures waiting tickets.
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

    /// With this pushed spec the controller decides both chats. A gateway ticket can
    /// keep the first ask pending past the initial wait. Each lease here ends only when
    /// the controller receives the gateway's end message. If the first send still
    /// counted, the wait for the second chat at the worker would time out.
    async fn a_chat_its_controller_holds_passes_at_the_end_of_the_chat_ahead(streamed: bool) {
        let spec = holding_spec(60_000, false);
        let pushed = spec.digest().expect("the spec's digest");
        let spec = serde_json::to_string(&spec).expect("the spec's text");
        let case = |served: Served| async move {
            let (url, taken, let_go) = holding_worker().await;
            let row = tell(&served, &url, false);
            let (app, router) = gateway(served.address, 1).await;
            let engine = app.policy_registry.engine().expect("the engine runs");
            let in_force = || engine.spec().digest() == Some(pushed);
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
                assert_eq!(
                    page.line_and_held().await,
                    (vec![1.0], vec![0.0]),
                    "the first chat's send left the load limit at its end"
                );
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

    const CANARIED: &str = "auth:canaried";

    /// The controller skips the shadow for canary chats. For other chats, late answers
    /// count too, so the shadow count ranges from controller placements to total requests
    /// in that group. With one worker the twin and live profiles must agree.
    fn shadowed(canaried: bool) -> PolicySpec {
        let in_turn = || json!({ "filter": ["healthy"], "pick": "round-robin" });
        let mut tenants = json!({});
        let mut profiles = json!({ "live": in_turn(), "twin": in_turn() });
        let mut binding = json!({
            "match": { "model": "*" },
            "profile": "live",
            "shadow": "twin",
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

    /// The gateway must be running the controller's pushed spec before the first chat.
    async fn chatting_under(served: &Served, spec: &PolicySpec) -> (Arc<AppContext>, Router) {
        let paths = ["/v1/chat/completions"];
        let (url, _hits) = fixed_status_upstream(&paths, StatusCode::OK).await;
        tell(served, &url, false);
        let (app, router) = gateway(served.address, 1).await;
        let pushed = spec.digest().expect("the spec's digest");
        let engine = app.policy_registry.engine().expect("the engine runs");
        let in_force = || engine.spec().digest() == Some(pushed);
        until("the controller's spec in force", in_force).await;
        (app, router)
    }

    fn stands(app: &AppContext) -> bool {
        let under = app.policy_registry.controller();
        under.expect("the registry's cell is set").link.stands()
    }

    /// The selection metric's `controller` policy identifies who placed the chat.
    /// Keep the recorder active across polls as in `with_rows`.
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

    /// Pause after local placement. The controller's answer may have come late or the
    /// link may have lacked credit for the ask.
    async fn chat_once(router: &Router, tenant: &str, asked: &mut u64) -> bool {
        let (status, answered) = chat_by(router, tenant).await;
        *asked += 1;
        assert_eq!(status, StatusCode::OK, "chat {asked}");
        if !answered {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        answered
    }

    /// For non-canary chats the returned count bounds shadow decisions (see `shadowed`).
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

    /// The shadow count checks whether the route sent the caller's tenant (see `shadowed`).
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
}
