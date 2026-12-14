//! The cases of a typed request that an admission of the spec holds on this
//! router, run to the end of the request ahead of it. The spec's load limit
//! takes one send a worker, and the engine is handed no load channel: no
//! worker's report comes. So room opens only where this router tells the
//! engine a request's end, and the held request's turn comes at the
//! engine's next upkeep behind that end. One case runs a whole answer, and
//! one an event stream.
//!
//! Two more cases stand a load limit that reads the tokens left to prefill, a
//! worker's ceiling in tokens. This router states each chat's text, and its
//! engine sizes a chat at that text's bytes, four a token: no worker holds
//! a prompt here, so a chat counts whole. A small chat passes beside a
//! large one, a second large chat is held while the worker's tokens stand
//! at the limit, and it passes where the first one ends.
//!
//! Two more run those steps under the stock `cache_aware` preset's
//! profile, which names the workers that hold a prompt by the trees of the
//! prompts this router sent. The second chat begins with three quarters of
//! the first one's text, which its worker holds. So its send counts a
//! quarter of its prompt, and the load limit reads as much.
//!
//! No load limit sizes a request in those four cases: a worker under its
//! limit takes the next chat whatever its size. A limit that names a
//! request's own measure holds a chat by the chat's own tokens.
//!
//! The cases' worker holds each answer until its case lets one go. Every
//! wait is for a step of another task ([`until`]), on the runtime's own
//! clock: the engine's upkeep comes once a second.
//!
//! The cases of the module `under_controller` run the first two cases'
//! steps on a gateway under a served controller. The controller's
//! admission holds the chat there, and its own file counts the load limit's one
//! send. Room opens only where this router's word of a request's end
//! reaches the lease on that file. Two more cases of that module chat beside
//! a shadow of the controller's spec, and under its canary by `tenants`.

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

/// The chunk a worker's event stream begins with.
const CHUNK: &str = "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"a\"}}]}\n\n";

/// What ends a worker's event stream.
const DONE: &str = "data: [DONE]\n\n";

/// A loopback worker that takes every chat and holds its answer until the
/// case lets one go ([`Notify::notify_one`]), with the count of the chats
/// that reached it. A chat that asks for a stream is answered its head and
/// its first chunk at once: the worker holds the stream's end. Of several
/// answers it holds, one release frees the answer held longest. The cases
/// of a load limit in tokens rely on that order: their first release ends their
/// first chat.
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

/// A chat of one user message, `content`, which asks for a stream where
/// `streamed` says so.
pub(super) fn asking(content: &str, streamed: bool) -> ChatCompletionRequest {
    let written = json!({
        "model": "m",
        "stream": streamed,
        "messages": [{"role": "user", "content": content}],
    });
    serde_json::from_value(written).expect("a chat request")
}

/// `request` through `router`: the route's answer, with its body unread.
async fn sent(router: &Router, request: ChatCompletionRequest) -> Response {
    let tenant = TenantRequestMeta::new(TenantKey::new("test-tenant"));
    let answer = router.route_chat(None, &tenant, Arc::new(request), UNKNOWN_MODEL_ID);
    answer.await
}

/// One chat through `router`, which asks for a stream where `streamed`
/// says so: the route's answer, with its body unread.
pub(super) async fn chat(router: &Router, streamed: bool) -> Response {
    sent(router, asking("hello", streamed)).await
}

/// What the spec's one load limit reads under `router`'s engine: what it
/// counts, and what it takes. A load limit of sends reads sends, and a load
/// limit of the tokens left to prefill reads tokens.
fn line(router: &Router) -> Vec<(f64, f64)> {
    let engine = router.policy_registry.engine().expect("an engine");
    let mut lines = Vec::new();
    engine.admission_load_limits(|line| lines.push((line.used, line.ceiling)));
    lines
}

/// How many requests the admission of `router`'s engine passed at once so
/// far, and how many took a ticket: a request that passes at its ticket's
/// turn is counted once, as held.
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

/// A chat that an admission holds passes where the chat ahead of it ends,
/// with no worker's report between. The first chat's send fills the
/// worker's load limit, and its worker holds its answer open: a stream's
/// head is back at its client by then. The second chat takes a ticket and
/// reaches no worker, and the load limit reads one send of one. The worker
/// then ends the first answer. This router has told the engine that
/// request's end by the time its client has read the answer to its end, and
/// the held chat is at no worker ahead of that. Its turn comes at the
/// engine's next upkeep behind the end, and it reaches the worker then: the
/// load limit reads one send of one again, the second chat's alone. With
/// both answers read to their ends the load limit reads no send.
///
/// The wait for the held chat at its worker is the case's proof. It runs
/// out under an engine whose load limit keeps a send until a worker's report.
async fn a_held_chat_passes_at_the_end_of_the_chat_ahead(streamed: bool) {
    let (url, taken, let_go) = holding_worker().await;
    let workers = vec![plain_worker(&url)];
    let router = streaming_router(PolicyConfig::RoundRobin, 1024 * 1024, workers);
    holding_on(&router, 60_000).await;
    let at_worker = || taken.load(Ordering::SeqCst);
    // The first chat's answer stands open at its worker, and a stream's
    // head is back at its client.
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

/// The chat ahead is answered whole: its worker holds the whole answer, and
/// the route's guard goes where the route has read it
/// ([`a_held_chat_passes_at_the_end_of_the_chat_ahead`]).
#[tokio::test]
async fn a_held_chat_passes_where_the_whole_answer_ahead_of_it_ends() {
    a_held_chat_passes_at_the_end_of_the_chat_ahead(false).await;
}

/// The chat ahead is answered a stream: its worker holds the stream's end
/// behind the head, and the guard rides the relayed body to the end the
/// client reads ([`a_held_chat_passes_at_the_end_of_the_chat_ahead`]).
#[tokio::test]
async fn a_held_chat_passes_where_the_stream_ahead_of_it_ends() {
    a_held_chat_passes_at_the_end_of_the_chat_ahead(true).await;
}

/// A chat whose body streams unread, as a router with no retries takes it.
pub(super) fn streamed_chat() -> Request {
    streamed(&asking("hello", false))
}

/// `chat` as a request whose body streams unread.
fn streamed(chat: &ChatCompletionRequest) -> Request {
    let body = serde_json::to_vec(chat).expect("a chat's bytes");
    let request = Request::builder()
        .method(Method::POST)
        .uri("/v1/chat/completions")
        .header(CONTENT_TYPE, "application/json")
        .header(CONTENT_LENGTH, body.len());
    request.body(Body::from(body)).expect("a request")
}

/// The sum of the rows of `router`'s engine page that begin with `row`.
fn engine_rows(router: &Router, row: &str) -> u64 {
    let engine = router.policy_registry.engine().expect("an engine");
    let mut page = String::new();
    engine.render_series(&mut page);
    let counts = page.lines().filter(|line| line.starts_with(row));
    let count = |line: &str| line.rsplit_once(' ').map(|(_, count)| count.parse::<u64>());
    counts
        .map(|line| count(line).expect("a row's count").expect("a count"))
        .sum()
}

/// What `router`'s engine counted of the admission's refusals at its cap,
/// and of its sheds under the admission's name.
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

/// What `router`'s engine counted of the requests its limit refused, and
/// of its sheds.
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

/// `work`, polled under a recorder of its own: its output, and the rows it
/// counted that begin with `series`.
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

/// The rows of `rows` that begin with `family`.
pub(super) fn rows_of(rows: &[String], family: &str) -> Vec<String> {
    let counted = rows.iter().filter(|row| row.starts_with(family));
    counted.cloned().collect()
}

/// Holds that a chat refused on the streamed path counted in the router's
/// series as the same chat refused on the buffered path, handed the model
/// `buffered_model`: one request and one error each, under the model each
/// path knows, and on the streamed path its body's path and no upstream
/// response.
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

/// One chat refused on the streamed path, then the same chat refused on
/// the buffered path. `decided` reads the engine's two counts of a
/// refusal, which each chat must add one to. Both are counted alike
/// ([`counted_alike`]) and answered alike. Returns the streamed refusal's
/// router rows.
async fn refused_alike_on_both_paths(
    router: &Router,
    decided: fn(&Router) -> (u64, u64),
    code: &str,
) -> Vec<String> {
    let before = decided(router);
    let streamed = async {
        let streamed =
            router.route_streaming_request(streamed_chat(), "/v1/chat/completions", false);
        // A request the streamed path hands back is read and asked again,
        // as the server does with it.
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

/// With retries off a chat streams unread. One that finds the admission's
/// one ticket taken is refused on that path: the engine decides it once,
/// and counts it once as `full` and once as a shed.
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

/// A streamed chat over its limit's budget is refused on that path: the
/// engine decides it once, and counts it once as refused and once as a shed.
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
    // The worker answers the one chat the budget takes at once.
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

/// How long a ticket waits at the longest in the cases of a second model.
const WAIT_MS: u32 = 2_000;

/// A streamed chat whose body names `model`, refused under the model `m` on
/// `router` where its ticket's wait runs out after a worker of the model
/// `other`, at `other_url`, has registered. `router` serves `m` alone, and
/// its admission holds one send of `m`'s worker, taken by a request that is
/// never sent. The clock is the case's paused one, so the registration comes
/// first. Returns the chat the streamed path hands back, read as its handler
/// reads it (its caller and its body), and the request ahead.
async fn handed_back_by_a_second_model(
    router: &Router,
    other_url: &str,
    model: &str,
) -> (TenantRequestMeta, ChatCompletionRequest, placement::Placed) {
    holding_on(router, WAIT_MS).await;
    let (workers, policies) = (&router.worker_registry, &router.policy_registry);
    let ahead = placement::OwnPlacer(policies.engine()).select_single(
        workers,
        policies,
        "m",
        RoutingPool::HttpRegular,
        None,
        PlacementInputs::default(),
        placement::Stated::nothing,
    );
    let ahead = ahead.expect("the load limit has room");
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

/// A chat refused on the streamed path once a second model registered goes
/// back to be read. Its body names the model it was refused under, so the
/// typed route answers that refusal: it takes no second ticket and waits no
/// second time.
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

/// A chat handed back as in
/// [`a_refusal_handed_back_is_answered_where_the_body_names_its_model`],
/// whose body names the model that registered: its refusal is dropped and
/// the chat is placed on that model's worker.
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

/// Rows: a miss decided under `m` and handed back, the model the chat names,
/// whether `m`'s worker leaves before the body is read, the answer and the
/// overload sheds counted. The answer is judged where the chat was decided;
/// an overload's shed counts where it is answered, and nowhere for another model.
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
    for (reason, names, leaves, status, sheds) in [
        (
            placement::Unnamed::Saturated,
            "other",
            false,
            StatusCode::OK,
            0,
        ),
        (
            placement::Unnamed::Saturated,
            "m",
            false,
            StatusCode::SERVICE_UNAVAILABLE,
            1,
        ),
        (
            placement::Unnamed::Typed(limited, None),
            "m",
            true,
            StatusCode::TOO_MANY_REQUESTS,
            0,
        ),
    ] {
        let mut chat = asking("hello", false);
        chat.model = names.to_owned();
        let mut request = streamed(&chat);
        let caller = TenantRequestMeta::new(TenantKey::new("test-tenant"));
        request.extensions_mut().insert(caller);
        let answered = async {
            let miss = placement::SingleMiss::Unnamed(Some(Box::new(reason)));
            let judged = router.judged_miss("m", "m", None, miss);
            HandedBackRefusal::carry(&mut request, "m", judged);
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

/// Rows: the fleet's models and the model the chat names. A retryable refusal
/// carried under `m` is the answer, once, where the chat names `m` or none.
#[tokio::test(start_paused = true)]
async fn a_retryable_refusal_handed_back_is_answered_without_a_retry() {
    for (fleet, names) in [(&["m"][..], "m"), (&["m", "other"][..], UNKNOWN_MODEL_ID)] {
        let mut router = streaming_router(PolicyConfig::RoundRobin, 1024 * 1024, vec![]);
        router.retry_config.max_retries = 2;
        let mut takers = Vec::new();
        for model in fleet {
            let (url, taken, let_go) = holding_worker().await;
            let_go.notify_one();
            takers.push(taken);
            let worker = worker_of(&url, model);
            router.worker_registry.register_or_replace(Arc::new(worker));
        }
        let engine = engine_under(&router.worker_registry, &holding_spec(60_000, false));
        router.policy_registry.set_engine(engine);
        tokio::task::yield_now().await;
        let mut request = streamed(&asking("hello", false));
        request
            .extensions_mut()
            .insert(TenantRequestMeta::new(TenantKey::new("test-tenant")));
        let judged = JudgedRefusal::Built(pool_unavailable("No eligible workers in InferencePool"));
        HandedBackRefusal::carry(&mut request, "m", judged);
        let caller = request.extensions().get::<TenantRequestMeta>().cloned();
        let caller = caller.expect("the chat's caller");
        let mut chat = asking("hello", false);
        chat.model = names.to_owned();
        let answer = router
            .route_chat(None, &caller, Arc::new(chat), names)
            .await;
        let code = extract_error_code_from_response(&answer).to_owned();
        let answered = (answer.status(), code.as_str());
        let carried = (
            StatusCode::SERVICE_UNAVAILABLE,
            "inference_pool_unavailable",
        );
        assert_eq!(answered, carried, "{names}");
        let taken: usize = takers
            .iter()
            .map(|taken| taken.load(Ordering::SeqCst))
            .sum();
        assert_eq!(taken, 0, "{names}: no second placement");
    }
}

/// A worker of `model` at `url`.
pub(super) fn worker_of(url: &str, model: &str) -> BasicWorker {
    let worker = BasicWorkerBuilder::new(url).worker_type(WorkerType::Regular);
    let worker = worker.health_config(no_health_check());
    worker.models(vec![ModelCard::new(model)]).build()
}

/// The tokens this router's engine sizes `request` at where no worker
/// holds its prompt: the bytes of the text its route states for it, at the
/// engine's bytes a token.
fn size(request: &ChatCompletionRequest) -> u32 {
    let stated = request.routing_text().len();
    u32::try_from(stated).expect("a short text") / TEXT_BYTES_PER_TOKEN
}

/// Hands `router` an engine whose admission holds a chat behind one load limit
/// of the tokens left to prefill, `capacity` a worker, started as
/// [`holding_on`] starts one behind a load limit of sends. Its profile names no
/// holder of a prompt, so a chat is sized at its whole prompt, and its
/// send counts as much.
///
/// Where `holders` says so the profile is the stock `cache_aware`
/// preset's, and the engine is lent the trees of the prompts this router
/// sent, as a gateway's start lends them. That profile names the workers
/// that hold a prompt by those trees. So a chat is sized less the part
/// its deepest holder holds, and its send counts less the part its worker
/// holds.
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

/// `request` through `router`, answered and read to its end.
async fn read_whole(router: &Router, request: ChatCompletionRequest) {
    let answer = sent(router, request).await;
    assert_eq!(answer.status(), StatusCode::OK);
    let read = answer.into_body().collect().await;
    read.expect("the answer to its end");
}

/// A token case's three chats, in the order the case sends them, and its
/// load limit's ceiling.
struct Chats {
    /// Each chat's text.
    texts: [String; 3],
    /// The tokens this router's engine sizes each chat at, whole.
    whole: [u32; 3],
    /// The tokens each chat's send counts on the load limit: its whole size, or
    /// that less the part its worker holds.
    counted: [u32; 3],
    /// The load limit's ceiling a worker, in tokens.
    capacity: u32,
    /// Whether the case's profile names the holders of a prompt.
    holders: bool,
}

impl Chats {
    /// Three chats nobody holds a part of: a large one, a small one and a
    /// second large one, under a limit that the first two fill.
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

    /// Three chats under a profile that names holders. The second begins
    /// with the first three quarters of the first one's text, which its
    /// worker holds by then: its send counts the quarter left. Nobody
    /// holds a part of the first or of the third. The first two sends
    /// fill the limit, which stands under the two chats' whole prompts.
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

/// Two sends fill the worker after crediting any prefix it holds.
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
    // The case's own word to its second chat, and then to its third.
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

/// The chats are answered whole: the worker holds each whole answer
/// ([`a_line_of_the_tokens_left_holds_a_chat_until_they_fall`]).
#[tokio::test]
async fn a_line_of_the_tokens_left_holds_a_chat_until_a_whole_answer_ends() {
    a_line_of_the_tokens_left_holds_a_chat_until_they_fall(false, Chats::unheld()).await;
}

/// The chats are answered streams: the worker holds each stream's end
/// behind its head ([`a_line_of_the_tokens_left_holds_a_chat_until_they_fall`]).
#[tokio::test]
async fn a_line_of_the_tokens_left_holds_a_chat_until_a_stream_ends() {
    a_line_of_the_tokens_left_holds_a_chat_until_they_fall(true, Chats::unheld()).await;
}

/// A chat whose worker holds a part of its prompt counts less that part
/// ([`Chats::held`]), with the chats answered whole.
#[tokio::test]
async fn a_line_of_the_tokens_left_counts_a_chat_less_its_held_part() {
    a_line_of_the_tokens_left_holds_a_chat_until_they_fall(false, Chats::held()).await;
}

/// [`a_line_of_the_tokens_left_counts_a_chat_less_its_held_part`], with
/// the chats answered streams.
#[tokio::test]
async fn a_line_of_the_tokens_left_counts_a_streamed_chat_less_its_held_part() {
    a_line_of_the_tokens_left_holds_a_chat_until_they_fall(true, Chats::held()).await;
}

/// The cases of a chat under a served controller: one that its admission
/// holds, one beside a shadow of its spec, and one under its canary by
/// `tenants`. They stand on the two targets that build a controller.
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

    /// How long a step of another task may take: far more than a busy
    /// machine needs.
    const WITHIN: Duration = Duration::from_secs(20);

    /// One chat of [`MODEL`] through `router`, which asks for a stream
    /// where `streamed` says so: the route's answer, with its body unread.
    /// The controller is told a worker of that model, and the gateway
    /// routes the chat among the model's workers.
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

    /// The admin page of a served controller, which tells the series its
    /// engine keeps, and the one client a case asks for it by.
    struct Page {
        url: String,
        client: reqwest::Client,
    }

    impl Page {
        /// The page of the controller whose admin listener is `admin`.
        fn of(admin: SocketAddr) -> Self {
            let client = http_client_builder().no_proxy().build();
            Self {
                url: format!("http://{admin}/metrics"),
                client: client.expect("a client"),
            }
        }

        /// One read of the page, as its text. A case that holds two counts
        /// against each other reads both off one read.
        async fn read(&self) -> String {
            let page = self.client.get(&self.url).send().await;
            let page = page.expect("the admin listener answers").text().await;
            page.expect("the page's text")
        }

        /// What the controller's engine reads of its admission `batch`: the
        /// use of the spec's one load limit over its ceiling, and the
        /// tickets that wait now.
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

        /// Waits until the page reads one load limit at `line` and `held`
        /// tickets ([`Self::line_and_held`]), or panics with `what` and the
        /// page's last read once [`WITHIN`] has passed.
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

    /// A chat that the admission of a served controller holds passes where
    /// the chat ahead of it ends. The gateway runs the controller's spec as
    /// pushed, so the controller decides both chats: an ask with no answer
    /// in time waits for that answer on a ticket of the gateway's own. The
    /// first chat's send fills the load limit on the controller's file, and
    /// its worker holds its answer open. The second chat is asked then: the
    /// controller answers it a ticket, and it reaches no worker. The worker
    /// then ends the first answer. This router says that request's end over
    /// the link, and the held chat is at no worker ahead of the end its
    /// client reads. The lease ends on the controller's file at that word,
    /// its send leaves the load limit, and the controller tells the
    /// ticket's turn. The held chat reaches the worker then, and the load
    /// limit reads its send alone. With both answers read to their ends the
    /// load limit reads no send, and no lease stands on the controller's
    /// file.
    ///
    /// The wait for the held chat at its worker is the case's proof. It
    /// runs out under a controller whose load limit keeps a send past the word
    /// of its end. Every lease here ends by its gateway's word: a lease
    /// that its controller ends by a word of its own is no part of the
    /// case.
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
            // The first chat's answer stands open at its worker, and its
            // send fills the controller's load limit.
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

    /// The chat ahead is answered whole
    /// ([`a_chat_its_controller_holds_passes_at_the_end_of_the_chat_ahead`]):
    /// this router says its end where the route has read the whole answer.
    #[tokio::test]
    async fn a_chat_its_controller_holds_passes_where_the_whole_answer_ahead_of_it_ends() {
        a_chat_its_controller_holds_passes_at_the_end_of_the_chat_ahead(false).await;
    }

    /// The chat ahead is answered a stream
    /// ([`a_chat_its_controller_holds_passes_at_the_end_of_the_chat_ahead`]):
    /// this router says its end at the end of the body its client reads.
    #[tokio::test]
    async fn a_chat_its_controller_holds_passes_where_the_stream_ahead_of_it_ends() {
        a_chat_its_controller_holds_passes_at_the_end_of_the_chat_ahead(true).await;
    }

    /// The tenant whose chats the canary of [`shadowed`] takes.
    const CANARIED: &str = "auth:canaried";

    /// A spec whose one `single` binding names a shadow: `twin`, a twin of
    /// its live profile `live`. Where `canaried`, the binding names a
    /// canary by `tenants` too: its profile `next` takes the chats of
    /// [`CANARIED`], and the shadow is asked beside every chat the canary
    /// does not decide. Each profile takes its workers in turn.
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

    /// A gateway under `served`, a controller that holds `spec`, started,
    /// with its regular HTTP router. The controller is told one worker, a
    /// stub that answers every chat, and the gateway runs the controller's
    /// spec as pushed.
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

    /// Whether a session stands on the gateway's one link to its
    /// controller.
    fn stands(app: &AppContext) -> bool {
        let under = app.policy_registry.controller();
        under.expect("the registry's cell is set").link.stands()
    }

    /// One chat of [`MODEL`] by the caller `tenant` through `router`, its
    /// answer read whole: its status, and whether the controller's own
    /// answer placed it. The selection series says who placed it: a
    /// controller's placement is counted there under the policy value
    /// `controller`. The chat runs under a recorder of its own, since a
    /// selection counts where its future is polled.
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

    /// One chat by the caller `tenant` ([`chat_by`]), counted in `asked`.
    /// The route must answer it 200, whoever places it. Says whether its
    /// controller's own answer placed it. A chat the gateway's own engine
    /// placed is followed by a short wait: its controller's answer came
    /// behind the route's wait, or the link held no credit for the ask.
    async fn chat_once(router: &Router, tenant: &str, asked: &mut u64) -> bool {
        let (status, answered) = chat_by(router, tenant).await;
        *asked += 1;
        assert_eq!(status, StatusCode::OK, "chat {asked}");
        if !answered {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        answered
    }

    /// Chats through `router`, one behind the other, until its controller's
    /// own answer has placed `wanted` of them ([`chat_once`]): the chats it
    /// asked. Each is by the caller `tenant` names for it. The controller
    /// counts a chat whose answer came late too, so a case holds a count
    /// between `wanted` and the chats asked.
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

    /// Under a controller whose spec names a shadow on its `single`
    /// binding, the shadow is decided beside each chat of this router. The
    /// gateway runs that spec as pushed and asks its controller for each
    /// chat's worker. The controller's admin page tells the shadow's
    /// decisions: the case chats until that page tells five under `agreed`,
    /// and the route answers every chat. That read holds the decisions
    /// between the chats its controller's own answer placed and the chats
    /// asked. The twin takes the one worker its live profile takes, so no
    /// decision picked another worker.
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

    /// Under a controller whose spec gives the chats of [`CANARIED`] to a
    /// canary by `tenants`, the canary takes that tenant's chats of this
    /// router, and no others. The route's ask states its caller's tenant.
    /// A chat the canary decides asks no shadow, so the shadow's count says
    /// who decided: the listed tenant's chats first, until the controller's
    /// own answer has placed four, and the page tells no shadow. Then chats
    /// of two other tenants, until it has placed four more: the shadow's
    /// decisions stand between four and the chats asked, and none picked
    /// another worker. The route answers every chat.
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
