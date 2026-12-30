//! A request over a binding with a `shadow`: its live answer, and what its copy does and touches.

use std::{
    collections::{HashMap, HashSet},
    sync::{
        atomic::{AtomicBool, AtomicUsize, Ordering},
        mpsc,
    },
};

use axum::http::header::CONTENT_LENGTH;
use http_body_util::BodyExt;
use openai_protocol::model_card::ModelCard;
use serde_json::{json, Value};
use smg_grand_central::{
    document::PolicySpec,
    engine::{InProcess, WorkerData},
};
use smg_worker::{
    connection::backend_tls::{PoolBackendTlsRegistry, PoolTlsPolicyGuard},
    health::{circuit_breaker::CircuitBreakerConfig, resilience::ResolvedResilience},
    identity::basic::RequestCompletionSink,
    inference_pool::InferencePoolKey,
    test_support::no_health_check,
};
use tokio::{
    io::{AsyncReadExt, AsyncWriteExt},
    sync::Notify,
};

use super::{tests::streaming_router, *};
use crate::{
    config::{types::PolicyConfig, RouterConfig},
    observability::metrics::test_support::render_with_recorder,
    routers::{
        common::{
            bench_support::thread_allocated_bytes,
            copies::tests::{free, hold},
        },
        grpc::backend_client::BasicWorkerBuilder,
    },
    server::{http_client_builder, ServerConfig},
    tenant::TenantKey,
};

const SESSION: &str = "x-session-id";
const PIECE: &str = "data: {\"choices\":[{\"delta\":{\"content\":\"a\"}}]}\n\n";
const PIECES: usize = 40;

#[derive(Clone, Copy, Debug, PartialEq)]
enum Does {
    Answers,
    Refuses,
    CutsItsAnswer,
    NeverAnswers,
    NeverEnds,
    /// Answers 500 once `Stub::gate` is notified.
    FailsLate,
    /// Streams a clean SSE answer once `Stub::gate` is notified.
    AnswersWhenReleased,
    /// Answers a non-streamed 200 JSON body.
    AnswersJson,
    /// Sends a 200 JSON head with one chunk and never finishes the body.
    StallsJsonBody,
}

/// A worker, what it was sent, and how its answers ended.
struct Stub {
    url: String,
    seen: Arc<parking_lot::Mutex<Vec<HeaderMap>>>,
    finished: Arc<AtomicUsize>,
    closed: Arc<AtomicUsize>,
    gate: Arc<Notify>,
}

impl Stub {
    fn seen(&self) -> usize {
        self.seen.lock().len()
    }
}

struct OnClose(Arc<AtomicUsize>);

impl Drop for OnClose {
    fn drop(&mut self) {
        self.0.fetch_add(1, Ordering::SeqCst);
    }
}

async fn stub(does: Does) -> Stub {
    let seen = Arc::new(parking_lot::Mutex::new(Vec::new()));
    let (finished, closed) = (Arc::<AtomicUsize>::default(), Arc::<AtomicUsize>::default());
    let gate = Arc::new(Notify::new());
    let (sent, ends, leaves, release) = (
        Arc::clone(&seen),
        Arc::clone(&finished),
        Arc::clone(&closed),
        Arc::clone(&gate),
    );
    let app =
        axum::Router::new().fallback(axum::routing::any(move |headers: HeaderMap, _: Bytes| {
            sent.lock().push(headers);
            let (ends, leaves, release) =
                (Arc::clone(&ends), Arc::clone(&leaves), Arc::clone(&release));
            async move {
                let gone = OnClose(leaves);
                let head = [(CONTENT_TYPE, "text/event-stream")];
                let pieces = |count: usize| {
                    stream::iter(0..count).then(|_| async {
                        tokio::time::sleep(Duration::from_millis(2)).await;
                        Ok::<_, std::io::Error>(Bytes::from_static(PIECE.as_bytes()))
                    })
                };
                let body = match does {
                    Does::Refuses => return StatusCode::SERVICE_UNAVAILABLE.into_response(),
                    Does::FailsLate => {
                        release.notified().await;
                        return StatusCode::INTERNAL_SERVER_ERROR.into_response();
                    }
                    Does::AnswersWhenReleased => {
                        release.notified().await;
                        let end = stream::once(async move {
                            ends.fetch_add(1, Ordering::SeqCst);
                            Ok(Bytes::from_static(b"data: [DONE]\n\n"))
                        });
                        Body::from_stream(pieces(2).chain(end))
                    }
                    Does::AnswersJson => {
                        return (
                            [(CONTENT_TYPE, "application/json")],
                            r#"{"choices":[{"message":{"content":"ok"}}]}"#,
                        )
                            .into_response();
                    }
                    Does::StallsJsonBody => {
                        let first = stream::once(async {
                            Ok::<_, std::io::Error>(Bytes::from_static(b"{\"choices\":"))
                        });
                        let stall = stream::once(async move {
                            let _gone = gone;
                            std::future::pending().await
                        });
                        return (
                            [(CONTENT_TYPE, "application/json")],
                            Body::from_stream(first.chain(stall)),
                        )
                            .into_response();
                    }
                    Does::NeverAnswers => {
                        let _gone = gone;
                        return std::future::pending().await;
                    }
                    Does::Answers => {
                        let end = stream::once(async move {
                            ends.fetch_add(1, Ordering::SeqCst);
                            Ok(Bytes::from_static(b"data: [DONE]\n\n"))
                        });
                        Body::from_stream(pieces(PIECES).chain(end))
                    }
                    Does::CutsItsAnswer => {
                        let cut = stream::once(async { Err(std::io::Error::other("cut")) });
                        Body::from_stream(pieces(1).chain(cut))
                    }
                    Does::NeverEnds => {
                        let never = stream::once(async move {
                            let _gone = gone;
                            std::future::pending().await
                        });
                        Body::from_stream(pieces(1).chain(never))
                    }
                };
                (head, body).into_response()
            }
        }));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await;
    let listener = listener.expect("a loopback port");
    let address = listener.local_addr().expect("the port's address");
    #[expect(
        clippy::disallowed_methods,
        reason = "a stub worker lives as long as its test's runtime"
    )]
    tokio::spawn(async move { axum::serve(listener, app).await });
    Stub {
        url: format!("http://{address}"),
        seen,
        finished,
        closed,
        gate,
    }
}

fn tenant() -> TenantRequestMeta {
    TenantRequestMeta::new(TenantKey::new("test-tenant"))
}

fn built(url: &str, lane: &str) -> BasicWorkerBuilder {
    BasicWorkerBuilder::new(url)
        .worker_type(WorkerType::Regular)
        .health_config(no_health_check())
        .models(vec![ModelCard::new("m")])
        .label("lane", lane)
        .api_key(format!("{lane}-key"))
}

fn worker(url: &str, lane: &str) -> BasicWorker {
    built(url, lane).build()
}

fn document() -> PolicySpec {
    let written = json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "view": {
            "labels": ["lane=live", "lane=trial"],
            "headers": [SESSION],
            "routing_key": { "sources": [{ "header": SESSION }] },
        },
        "profiles": {
            "current": {
                "filter": ["healthy", "not-tried"],
                "score": ["consistent-hash"],
                "pick": "best",
            },
        },
        "bindings": [{
            "labels": ["lane=live"],
            "profile": "current",
            "shadow": { "labels": ["lane=trial"] },
        }],
    });
    serde_json::from_value(written).expect("a policy document")
}

/// A router under `document`, with the engine of its copies as the start makes it.
fn router_under(document: &PolicySpec, workers: Vec<BasicWorker>) -> Router {
    let router = streaming_router(PolicyConfig::RoundRobin, 1024 * 1024, workers);
    let config = RouterConfig::default();
    let stages = config.stage_table(None);
    let spec_of = |document: &PolicySpec| {
        let spec = config.hosted_policy(document, &stages);
        spec.expect("the document validates")
    };
    let members = Arc::clone(&router.worker_registry);
    let data = WorkerData::of(members, None, None);
    let (engine, task) = InProcess::start(spec_of(document), data);
    #[expect(
        clippy::disallowed_methods,
        reason = "a case's engine: its task ends with the case's runtime"
    )]
    tokio::spawn(task);
    let policies = &router.policy_registry;
    policies.set_engine(engine);
    if let Some(copied) = document.for_copies() {
        let workers = Arc::clone(&router.worker_registry);
        let copies = Copies::start(&copied, spec_of(&copied), workers, None, None);
        policies.copies.get_or_init(|| Box::leak(Box::new(copies)));
    }
    router
}

fn two_sets(live: &Stub, trial: &str) -> Router {
    let workers = vec![worker(&live.url, "live"), worker(trial, "trial")];
    router_under(&document(), workers)
}

fn copies_of(router: &Router) -> &'static Copies {
    router
        .policy_registry
        .copies
        .get()
        .expect("the copies' engine")
}

/// A `/v1/messages` request with `more` in its body, and whether it was answered.
async fn messages(router: &Router, tenant: &TenantRequestMeta, more: Value) -> StatusCode {
    let mut written = json!({
        "model": "m",
        "max_tokens": 8,
        "messages": [{ "role": "user", "content": "\"mcp_servers\": [{ \"name\": \"mail\" }]" }],
    });
    let fields = written.as_object_mut().expect("an object");
    fields.extend(more.as_object().expect("an object").clone());
    let request = serde_json::from_value(written).expect("a messages request");
    let routed = router.route_messages(None, tenant, Arc::new(request), "m");
    routed.await.status()
}

async fn chat(router: &Router, headers: &HeaderMap) -> Response {
    chat_of(router, headers, &tenant()).await
}

async fn chat_of(router: &Router, headers: &HeaderMap, tenant: &TenantRequestMeta) -> Response {
    let written = json!({
        "model": "m",
        "stream": true,
        "messages": [{ "role": "user", "content": "hello" }],
    });
    let request: ChatCompletionRequest = serde_json::from_value(written).expect("a chat request");
    let routed = router.route_chat(Some(headers), tenant, Arc::new(request), "m");
    let limit = Duration::from_secs(10);
    let answer = tokio::time::timeout(limit, routed).await;
    answer.expect("the live answer waits for no copy")
}

/// The status and the text of a live answer.
async fn answered(router: &Router, headers: &HeaderMap) -> (StatusCode, String) {
    let answer = chat(router, headers).await;
    let status = answer.status();
    let body = tokio::time::timeout(Duration::from_secs(10), answer.into_body().collect()).await;
    let body = body.expect("the live answer ends").expect("the live body");
    let text = String::from_utf8(body.to_bytes().to_vec()).expect("text");
    (status, text)
}

async fn until(what: &str, holds: impl Fn() -> bool) {
    for _ in 0..2_000 {
        if holds() {
            return;
        }
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    panic!("it never came to hold: {what}");
}

fn whole() -> String {
    PIECE.repeat(PIECES) + "data: [DONE]\n\n"
}

/// The page of metrics of all that `run` starts, the copies' tasks too: one thread runs them.
fn page_of<F: Future<Output = ()>>(run: F) -> String {
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("a runtime");
    render_with_recorder(|| runtime.block_on(run))
}

fn dropped(page: &str) -> Vec<&str> {
    let rows = page.lines();
    rows.filter(|row| row.starts_with("smg_mirror_dropped_total{"))
        .collect()
}

fn dropped_as(reason: &str, count: u32) -> String {
    format!(r#"smg_mirror_dropped_total{{binding="0",reason="{reason}"}} {count}"#)
}

#[test]
fn a_live_answer_waits_for_no_copy_and_fails_by_none() {
    for does in [
        Some(Does::Answers),
        Some(Does::Refuses),
        Some(Does::CutsItsAnswer),
        Some(Does::NeverAnswers),
        Some(Does::NeverEnds),
        None,
    ] {
        let page = page_of(async {
            let live = stub(Does::Answers).await;
            let trial = match does {
                Some(does) => Some(stub(does).await),
                None => None,
            };
            let dead = "http://127.0.0.1:1".to_owned();
            let url = trial.as_ref().map_or(&dead, |trial| &trial.url);
            let router = two_sets(&live, url);
            for _ in 0..3 {
                let answer = answered(&router, &HeaderMap::new()).await;
                assert_eq!(answer, (StatusCode::OK, whole()), "{does:?}");
            }
            assert_eq!(live.seen(), 3, "{does:?}");
            let copies = copies_of(&router);
            match (does, trial) {
                (Some(Does::NeverAnswers | Does::NeverEnds), Some(trial)) => {
                    until("three copies fly", || trial.seen() == 3).await;
                    assert_eq!(free(copies).0, 1024 - 3, "{does:?}");
                }
                (_, trial) => {
                    until("every copy has ended", || free(copies) == (1024, 64 << 20)).await;
                    if let Some(trial) = trial {
                        assert_eq!(trial.seen(), 3, "{does:?}: one send for each request");
                    }
                }
            }
        });
        let expected = match does {
            None | Some(Does::CutsItsAnswer) => vec![dropped_as("send_failed", 3)],
            Some(_) => vec![],
        };
        assert_eq!(dropped(&page), expected, "{does:?}");
    }
}

#[test]
fn a_copy_past_a_bound_is_dropped_at_once_and_counted() {
    let page = page_of(async {
        let (live, trial) = (stub(Does::Answers).await, stub(Does::NeverEnds).await);
        let router = two_sets(&live, &trial.url);
        let copies = copies_of(&router);
        let ask = || async {
            let answer = answered(&router, &HeaderMap::new()).await;
            assert_eq!(answer, (StatusCode::OK, whole()));
        };
        assert_eq!(free(copies), (1024, 64 << 20));

        let full = hold(copies, 1024, 0);
        ask().await;
        drop(full);
        let full = hold(copies, 0, (64 << 20) - 20);
        ask().await;
        drop(full);
        assert_eq!(
            free(copies),
            (1024, 64 << 20),
            "a dropped copy holds nothing"
        );
        assert_eq!(trial.seen(), 0);

        ask().await;
        until("the copy's answer began", || {
            free(copies) == (1023, 64 << 20)
        })
        .await;
        assert_eq!(trial.seen(), 1, "its bytes are back, and its place is not");
    });
    let expected = [dropped_as("too_many", 1), dropped_as("too_many_bytes", 1)];
    let mut rows = dropped(&page);
    rows.sort_unstable();
    assert_eq!(rows, expected);
}

#[test]
fn a_request_past_a_bound_is_dropped_before_it_is_judged() {
    let server = json!({ "type": "url", "name": "mail", "url": "https://mcp.example/sse" });
    let page = page_of(async {
        let (live, trial) = (stub(Does::Answers).await, stub(Does::Answers).await);
        let router = two_sets(&live, &trial.url);
        let copies = copies_of(&router);
        for (places, bytes) in [(1024, 0), (0, 64 << 20)] {
            let full = hold(copies, places, bytes);
            let more = json!({ "mcp_servers": [server.clone()] });
            assert_eq!(messages(&router, &tenant(), more).await, StatusCode::OK);
            drop(full);
        }
        assert_eq!(free(copies), (1024, 64 << 20));
        assert_eq!(trial.seen(), 0);
    });
    let expected = [dropped_as("too_many", 1), dropped_as("too_many_bytes", 1)];
    let mut rows = dropped(&page);
    rows.sort_unstable();
    assert_eq!(rows, expected);
}

#[test]
fn a_copy_counts_its_headers_and_its_request_id_as_held() {
    let long = "a".repeat(64 << 10);
    let mut large = HeaderMap::new();
    large.insert("x-long", HeaderValue::from_str(&long).expect("a header"));
    // Each leaves room for the body and the prompt alone: the body holds the id once already.
    for (headers, rid, room) in [
        (large, Value::Null, 32 << 10),
        (HeaderMap::new(), json!(long), 96 << 10),
    ] {
        let page = page_of(async {
            let (live, trial) = (stub(Does::Answers).await, stub(Does::Answers).await);
            let router = two_sets(&live, &trial.url);
            let copies = copies_of(&router);
            let full = hold(copies, 0, (64 << 20) - room);
            let written = json!({ "model": "m", "stream": true, "rid": rid,
                "messages": [{ "role": "user", "content": "hello" }] });
            let request = Arc::new(serde_json::from_value(written).expect("a chat request"));
            let answer = router
                .route_chat(Some(&headers), &tenant(), request, "m")
                .await;
            assert_eq!(answer.status(), StatusCode::OK);
            until("no copy is in flight", || free(copies).0 == 1024).await;
            drop(full);
            assert_eq!(trial.seen(), 0);
        });
        assert_eq!(dropped(&page), [dropped_as("too_many_bytes", 1)]);
    }
}

fn mirror_rows(page: &str, family: &str) -> Vec<String> {
    let mut rows: Vec<String> = page
        .lines()
        .filter(|row| row.starts_with(family))
        .map(str::to_owned)
        .collect();
    rows.sort_unstable();
    rows
}

fn mirror_answer(side: &str, outcome: &str, count: u32) -> String {
    format!(
        r#"smg_mirror_answers_total{{model="m",binding="0",side="{side}",outcome="{outcome}"}} {count}"#
    )
}

fn mirror_count(family: &str, side: &str, count: u32) -> String {
    format!(r#"{family}_count{{model="m",binding="0",side="{side}"}} {count}"#)
}

#[test]
fn a_copy_is_cut_when_the_client_leaves() {
    let urls = parking_lot::Mutex::new(String::new());
    let page = page_of(async {
        let (live, trial) = (stub(Does::NeverEnds).await, stub(Does::NeverEnds).await);
        *urls.lock() = trial.url.clone();
        let router = two_sets(&live, &trial.url);
        let mut body = chat(&router, &HeaderMap::new()).await.into_body();
        body.frame()
            .await
            .expect("a frame")
            .expect("the first piece");
        until("the copy is sent", || trial.seen() == 1).await;
        drop(body);
        until("both workers are let go", || {
            live.closed.load(Ordering::SeqCst) == 1 && trial.closed.load(Ordering::SeqCst) == 1
        })
        .await;
        until("the copy holds nothing", || {
            free(copies_of(&router)) == (1024, 64 << 20)
        })
        .await;
    });
    let trial_url = urls.into_inner();
    assert!(dropped(&page).is_empty(), "{page}");
    assert_eq!(
        mirror_rows(&page, "smg_mirror_answers_total{"),
        [
            mirror_answer("live", "cut", 1),
            mirror_answer("shadow", "cut", 1)
        ]
    );
    assert!(mirror_rows(&page, "smg_mirror_first_token_seconds_count{").is_empty());
    assert!(mirror_rows(&page, "smg_mirror_duration_seconds_count{").is_empty());
    assert!(
        !page.contains(&format!(
            "smg_worker_cb_outcomes_total{{worker=\"{trial_url}\""
        )),
        "a client cut must not move the trial worker's breaker:\n{page}"
    );
}

#[test]
fn a_copy_is_cut_when_the_client_leaves_before_the_live_head() {
    for (stream, does) in [(true, Does::NeverAnswers), (false, Does::StallsJsonBody)] {
        let urls = parking_lot::Mutex::new((String::new(), String::new()));
        let page = page_of(async {
            let (live, trial) = (stub(does).await, stub(does).await);
            *urls.lock() = (live.url.clone(), trial.url.clone());
            let router = two_sets(&live, &trial.url);
            let req: ChatCompletionRequest = serde_json::from_value(json!({
                "model": "m",
                "stream": stream,
                "messages": [{ "role": "user", "content": "hello" }],
            }))
            .expect("a chat request");
            let t = tenant();
            {
                let live_req = router.route_chat(None, &t, Arc::new(req), "m");
                tokio::pin!(live_req);
                tokio::select! {
                    _ = &mut live_req => panic!("stalled worker must not finish"),
                    () = until("both requests reached workers", || live.seen() == 1 && trial.seen() == 1) => {}
                }
            }
            until("both workers are closed", || {
                live.closed.load(Ordering::SeqCst) == 1 && trial.closed.load(Ordering::SeqCst) == 1
            })
            .await;
            until("the copy holds nothing", || {
                free(copies_of(&router)) == (1024, 64 << 20)
            })
            .await;
        });
        let (live_url, trial_url) = urls.into_inner();
        assert!(dropped(&page).is_empty(), "{does:?}:\n{page}");
        assert_eq!(
            mirror_rows(&page, "smg_mirror_answers_total{"),
            [
                mirror_answer("live", "cut", 1),
                mirror_answer("shadow", "cut", 1),
            ],
            "{does:?}"
        );
        assert!(mirror_rows(&page, "smg_mirror_duration_seconds_count{").is_empty());
        for url in [&live_url, &trial_url] {
            assert!(
                !page.contains(&format!("smg_worker_cb_outcomes_total{{worker=\"{url}\"")),
                "{does:?}: a client cut must not move {url}'s breaker:\n{page}"
            );
        }
    }
}

#[test]
fn a_copy_finishes_after_the_live_answer_ends_normally() {
    let page = page_of(async {
        let (live, trial) = (
            stub(Does::Answers).await,
            stub(Does::AnswersWhenReleased).await,
        );
        let router = two_sets(&live, &trial.url);
        assert_eq!(
            answered(&router, &HeaderMap::new()).await,
            (StatusCode::OK, whole())
        );
        until("the copy is waiting on the trial worker", || {
            trial.seen() == 1
        })
        .await;
        assert_eq!(
            free(copies_of(&router)).0,
            1023,
            "normal live end must not cut the copy"
        );
        trial.gate.notify_one();
        until("the copy finished", || {
            trial.finished.load(Ordering::SeqCst) == 1
        })
        .await;
        until("the copy holds nothing", || {
            free(copies_of(&router)) == (1024, 64 << 20)
        })
        .await;
    });
    assert!(dropped(&page).is_empty(), "{page}");
    assert_eq!(
        mirror_rows(&page, "smg_mirror_answers_total{"),
        [
            mirror_answer("live", "ok", 1),
            mirror_answer("shadow", "ok", 1)
        ]
    );
    assert_eq!(
        mirror_rows(&page, "smg_mirror_first_token_seconds_count{"),
        [
            mirror_count("smg_mirror_first_token_seconds", "live", 1),
            mirror_count("smg_mirror_first_token_seconds", "shadow", 1),
        ]
    );
    assert_eq!(
        mirror_rows(&page, "smg_mirror_duration_seconds_count{"),
        [
            mirror_count("smg_mirror_duration_seconds", "live", 1),
            mirror_count("smg_mirror_duration_seconds", "shadow", 1),
        ]
    );
}

#[test]
fn both_sides_record_outcomes_and_times_for_sent_copies_only() {
    // Streamed ok vs trial 503 error.
    let page = page_of(async {
        let (live, trial) = (stub(Does::Answers).await, stub(Does::Refuses).await);
        let router = two_sets(&live, &trial.url);
        assert_eq!(answered(&router, &HeaderMap::new()).await.0, StatusCode::OK);
        until("copy ended", || free(copies_of(&router)).0 == 1024).await;
    });
    assert_eq!(
        mirror_rows(&page, "smg_mirror_answers_total{"),
        [
            mirror_answer("live", "ok", 1),
            mirror_answer("shadow", "error", 1)
        ]
    );
    assert_eq!(
        mirror_rows(&page, "smg_mirror_first_token_seconds_count{"),
        [mirror_count("smg_mirror_first_token_seconds", "live", 1)]
    );
    assert_eq!(
        mirror_rows(&page, "smg_mirror_duration_seconds_count{"),
        [mirror_count("smg_mirror_duration_seconds", "live", 1)]
    );

    // Empty trial set (`no_worker`): copy is never sent, so neither side records in mirror figures.
    let page = page_of(async {
        let live = stub(Does::Answers).await;
        let router = router_under(&document(), vec![worker(&live.url, "live")]);
        assert_eq!(answered(&router, &HeaderMap::new()).await.0, StatusCode::OK);
        until("copy dropped", || free(copies_of(&router)).0 == 1024).await;
    });
    assert_eq!(dropped(&page), [dropped_as("no_worker", 1)]);
    assert!(
        mirror_rows(&page, "smg_mirror_answers_total{").is_empty(),
        "{page}"
    );
    assert!(mirror_rows(&page, "smg_mirror_duration_seconds_count{").is_empty());

    // Live 503 error on first send while trial answers cleanly.
    let page = page_of(async {
        let (live, trial) = (stub(Does::Refuses).await, stub(Does::Answers).await);
        let mut router = two_sets(&live, &trial.url);
        router.retry_config.max_retries = 1;
        assert_eq!(
            chat(&router, &HeaderMap::new()).await.status(),
            StatusCode::SERVICE_UNAVAILABLE
        );
        until("copy ended", || trial.finished.load(Ordering::SeqCst) == 1).await;
        until("copy freed", || free(copies_of(&router)).0 == 1024).await;
    });
    assert_eq!(
        mirror_rows(&page, "smg_mirror_answers_total{"),
        [
            mirror_answer("live", "error", 1),
            mirror_answer("shadow", "ok", 1)
        ]
    );
    assert_eq!(
        mirror_rows(&page, "smg_mirror_duration_seconds_count{"),
        [mirror_count("smg_mirror_duration_seconds", "shadow", 1)]
    );
}

#[test]
fn a_fast_copy_still_counts_cut_when_the_live_client_leaves_later() {
    let page = page_of(async {
        let (live, trial) = (stub(Does::NeverEnds).await, stub(Does::Answers).await);
        let router = two_sets(&live, &trial.url);
        let mut body = chat(&router, &HeaderMap::new()).await.into_body();
        body.frame()
            .await
            .expect("a frame")
            .expect("the first piece");
        until("the fast copy finished and freed its slot", || {
            trial.finished.load(Ordering::SeqCst) == 1
                && free(copies_of(&router)) == (1024, 64 << 20)
        })
        .await;
        drop(body);
        until("live worker closed", || {
            live.closed.load(Ordering::SeqCst) == 1
        })
        .await;
    });
    assert!(dropped(&page).is_empty(), "{page}");
    assert_eq!(
        mirror_rows(&page, "smg_mirror_answers_total{"),
        [
            mirror_answer("live", "cut", 1),
            mirror_answer("shadow", "cut", 1)
        ]
    );
    assert!(mirror_rows(&page, "smg_mirror_first_token_seconds_count{").is_empty());
    assert!(mirror_rows(&page, "smg_mirror_duration_seconds_count{").is_empty());
}

async fn collected_chat(router: &Router) -> Response {
    let req: ChatCompletionRequest = serde_json::from_value(json!({
        "model": "m",
        "stream": false,
        "messages": [{ "role": "user", "content": "hello" }],
    }))
    .expect("a chat request");
    router.route_chat(None, &tenant(), Arc::new(req), "m").await
}

async fn json_stub(body: String) -> Stub {
    let seen = Arc::new(parking_lot::Mutex::new(Vec::new()));
    let finished = Arc::<AtomicUsize>::default();
    let closed = Arc::<AtomicUsize>::default();
    let gate = Arc::new(Notify::new());
    let (sent, ends) = (Arc::clone(&seen), Arc::clone(&finished));
    let body = Arc::new(body);
    let app =
        axum::Router::new().fallback(axum::routing::any(move |headers: HeaderMap, _: Bytes| {
            sent.lock().push(headers);
            let (ends, body) = (Arc::clone(&ends), Arc::clone(&body));
            async move {
                ends.fetch_add(1, Ordering::SeqCst);
                ([(CONTENT_TYPE, "application/json")], (*body).clone()).into_response()
            }
        }));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("a local port");
    let address = listener.local_addr().expect("its address");
    #[expect(clippy::disallowed_methods, reason = "test server")]
    tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });
    Stub {
        url: format!("http://{address}"),
        seen,
        finished,
        closed,
        gate,
    }
}

#[test]
fn collected_answers_are_compared_within_the_bound() {
    // Clean collected answers <= 64 KiB record ok + duration (and no first-token time).
    for ok_body in [
        r#"{"choices":[{"message":{"content":"ok"}}]}"#,
        r#"{"error":null,"choices":[{"message":{"content":"ok"}}]}"#,
        r#"{"error":"","choices":[{"message":{"content":"ok"}}]}"#,
        r#"{"error":[],"choices":[{"message":{"content":"ok"}}]}"#,
    ] {
        let page = page_of(async {
            let (live, trial) = (
                json_stub(ok_body.to_owned()).await,
                json_stub(ok_body.to_owned()).await,
            );
            let router = two_sets(&live, &trial.url);
            assert_eq!(collected_chat(&router).await.status(), StatusCode::OK);
            until("copy ended", || {
                free(copies_of(&router)) == (1024, 64 << 20)
            })
            .await;
            assert_eq!((live.seen(), trial.seen()), (1, 1));
        });
        assert!(dropped(&page).is_empty(), "{ok_body}:\n{page}");
        assert_eq!(
            mirror_rows(&page, "smg_mirror_answers_total{"),
            [
                mirror_answer("live", "ok", 1),
                mirror_answer("shadow", "ok", 1),
            ],
            "{ok_body}"
        );
        assert_eq!(
            mirror_rows(&page, "smg_mirror_duration_seconds_count{"),
            [
                mirror_count("smg_mirror_duration_seconds", "live", 1),
                mirror_count("smg_mirror_duration_seconds", "shadow", 1),
            ],
            "{ok_body}"
        );
        assert!(mirror_rows(&page, "smg_mirror_first_token_seconds_count{").is_empty());
    }

    // Every failure form `states_failure` knows gives identical `error` (no duration) on both sides.
    for fail_body in [
        r#"{"error":{"message":"boom"}}"#,
        r#"{"error":"boom"}"#,
        r#"{"error":[1]}"#,
        r#"{"object":"error","message":"boom"}"#,
        r#"{"type":"error","message":"boom"}"#,
        r#"{"finish_reason":"abort"}"#,
        r#"{"finish_reason":"error"}"#,
        r#"{"finish_reason":{"type":"failed"}}"#,
        r#"{"meta_info":{"finish_reason":{"type":"abort"}}}"#,
        r#"{"choices":[{"message":{"content":"x"},"finish_reason":"abort"}]}"#,
        r#"[{"text":"ok"},{"finish_reason":"abort"}]"#,
        r#"{"object":"\u0065rror"}"#,
        r#"{"choices":[{"finish_reason":"\u0061bor\u0074"}]}"#,
        r#"{"error":"#,
    ] {
        let page = page_of(async {
            let (live, trial) = (
                json_stub(fail_body.to_owned()).await,
                json_stub(fail_body.to_owned()).await,
            );
            let router = two_sets(&live, &trial.url);
            assert_eq!(collected_chat(&router).await.status(), StatusCode::OK);
            until("copy ended", || {
                free(copies_of(&router)) == (1024, 64 << 20)
            })
            .await;
            assert_eq!((live.seen(), trial.seen()), (1, 1));
        });
        assert!(dropped(&page).is_empty(), "{fail_body}:\n{page}");
        assert_eq!(
            mirror_rows(&page, "smg_mirror_answers_total{"),
            [
                mirror_answer("live", "error", 1),
                mirror_answer("shadow", "error", 1),
            ],
            "{fail_body}"
        );
        assert!(mirror_rows(&page, "smg_mirror_duration_seconds_count{").is_empty());
        assert!(mirror_rows(&page, "smg_mirror_first_token_seconds_count{").is_empty());
    }
}

#[test]
fn an_oversized_collected_answer_on_either_side_skips_comparison_and_counts_once() {
    let big = format!(
        r#"{{"choices":[{{"message":{{"content":"{}"}}}}]}}"#,
        "a".repeat(80 << 10)
    );
    let small = r#"{"choices":[{"message":{"content":"ok"}}]}"#.to_owned();
    for (label, live_body, trial_body) in [
        ("live_only", big.clone(), small.clone()),
        ("shadow_only", small, big.clone()),
        ("both", big.clone(), big),
    ] {
        let page = page_of(async {
            let (live, trial) = (json_stub(live_body).await, json_stub(trial_body).await);
            let router = two_sets(&live, &trial.url);
            assert_eq!(collected_chat(&router).await.status(), StatusCode::OK);
            until("copy ended", || {
                trial.finished.load(Ordering::SeqCst) == 1
                    && free(copies_of(&router)) == (1024, 64 << 20)
            })
            .await;
            assert_eq!((live.seen(), trial.seen()), (1, 1));
        });
        assert_eq!(
            dropped(&page),
            [dropped_as("answer_too_large", 1)],
            "{label}:\n{page}"
        );
        assert!(
            mirror_rows(&page, "smg_mirror_answers_total{").is_empty(),
            "{label}:\n{page}"
        );
        assert!(mirror_rows(&page, "smg_mirror_duration_seconds_count{").is_empty());
    }
}

#[test]
fn a_chunked_collected_answer_without_content_length_is_bounded_and_judged() {
    // Chunked (no Content-Length) fitting <= 64 KiB: ok and JSON abort are both judged symmetrically.
    for (body, expected_outcome, has_dur) in [
        (r#"{"choices":[{"message":{"content":"ok"}}]}"#, "ok", true),
        (
            r#"{"choices":[{"message":{"content":"x"},"finish_reason":"abort"}]}"#,
            "error",
            false,
        ),
    ] {
        let mut server = GatedCollectedServer::start_chunked(body.as_bytes().to_vec(), Vec::new());
        server.release();
        let page = page_of(async {
            let live = json_stub(body.to_owned()).await;
            let router = two_sets(&live, &server.url);
            assert_eq!(collected_chat(&router).await.status(), StatusCode::OK);
            until("copy freed", || {
                free(copies_of(&router)) == (1024, 64 << 20)
            })
            .await;
        });
        assert!(dropped(&page).is_empty(), "{body}:\n{page}");
        assert_eq!(
            mirror_rows(&page, "smg_mirror_answers_total{"),
            [
                mirror_answer("live", expected_outcome, 1),
                mirror_answer("shadow", expected_outcome, 1),
            ]
        );
        assert_eq!(
            mirror_rows(&page, "smg_mirror_duration_seconds_count{").len(),
            if has_dur { 2 } else { 0 }
        );
        drop(server);
    }

    // Chunked (no Content-Length) exceeding 64 KiB (8 MiB): drops buffer at 64 KiB, stays bounded,
    // drains to EOF, and counts answer_too_large once.
    let mut prefix = Vec::with_capacity(8 << 20);
    prefix.extend_from_slice(br#"{"choices":[{"message":{"content":""#);
    prefix.resize(8 << 20, b'a');
    let suffix = br#""},"finish_reason":"abort"}]}"#.to_vec();
    let mut server = GatedCollectedServer::start_chunked(prefix, suffix);
    let retained = parking_lot::Mutex::new(None);
    let page = page_of(async {
        let live = stub(Does::AnswersJson).await;
        let router = two_sets(&live, &server.url);
        let before = current_thread_retained();
        assert_eq!(collected_chat(&router).await.status(), StatusCode::OK);
        until("chunked server wrote 8 MiB prefix and paused", || {
            server.paused.load(Ordering::SeqCst)
        })
        .await;
        for _ in 0..8 {
            tokio::task::yield_now().await;
        }
        let during = current_thread_retained();
        *retained.lock() = before.zip(during).map(|(b, d)| d.saturating_sub(b));
        server.release();
        until("copy freed", || {
            free(copies_of(&router)) == (1024, 64 << 20)
        })
        .await;
    });
    if let Some(bytes) = retained.into_inner() {
        assert!(
            bytes < 2 << 20,
            "chunked 8 MiB collected answer must drop buffer past 64 KiB ({bytes} B live)"
        );
    }
    assert_eq!(dropped(&page), [dropped_as("answer_too_large", 1)]);
    assert!(mirror_rows(&page, "smg_mirror_answers_total{").is_empty());
    drop(server);
}

#[test]
fn a_fast_collected_copy_counts_cut_when_live_client_leaves() {
    let big = format!(
        r#"{{"choices":[{{"message":{{"content":"{}"}}}}]}}"#,
        "a".repeat(80 << 10)
    );
    let page = page_of(async {
        let (live, trial) = (stub(Does::StallsJsonBody).await, json_stub(big).await);
        let router = two_sets(&live, &trial.url);
        {
            let live_req = collected_chat(&router);
            tokio::pin!(live_req);
            tokio::select! {
                _ = &mut live_req => panic!("stalled live worker must not finish"),
                () = until("fast oversized copy finished", || {
                    trial.finished.load(Ordering::SeqCst) == 1
                        && free(copies_of(&router)) == (1024, 64 << 20)
                }) => {}
            }
        }
        until("live worker closed", || {
            live.closed.load(Ordering::SeqCst) == 1
        })
        .await;
    });
    assert!(dropped(&page).is_empty(), "{page}");
    assert_eq!(
        mirror_rows(&page, "smg_mirror_answers_total{"),
        [
            mirror_answer("live", "cut", 1),
            mirror_answer("shadow", "cut", 1),
        ]
    );
    assert!(mirror_rows(&page, "smg_mirror_duration_seconds_count{").is_empty());
}

#[test]
fn collected_timeout_and_error_status_record_as_error_and_free_permits() {
    // Shadow 503 error vs live 200 ok.
    let page = page_of(async {
        let (live, trial) = (stub(Does::AnswersJson).await, stub(Does::Refuses).await);
        let router = two_sets(&live, &trial.url);
        assert_eq!(collected_chat(&router).await.status(), StatusCode::OK);
        until("copy freed", || {
            free(copies_of(&router)) == (1024, 64 << 20)
        })
        .await;
    });
    assert!(dropped(&page).is_empty(), "{page}");
    assert_eq!(
        mirror_rows(&page, "smg_mirror_answers_total{"),
        [
            mirror_answer("live", "ok", 1),
            mirror_answer("shadow", "error", 1),
        ]
    );
    assert_eq!(
        mirror_rows(&page, "smg_mirror_duration_seconds_count{"),
        [mirror_count("smg_mirror_duration_seconds", "live", 1)]
    );

    // Live 503 error vs shadow 200 ok.
    let page = page_of(async {
        let (live, trial) = (stub(Does::Refuses).await, stub(Does::AnswersJson).await);
        let mut router = two_sets(&live, &trial.url);
        router.retry_config.max_retries = 1;
        assert_eq!(
            collected_chat(&router).await.status(),
            StatusCode::SERVICE_UNAVAILABLE
        );
        until("copy freed", || {
            trial.seen() == 1 && free(copies_of(&router)) == (1024, 64 << 20)
        })
        .await;
    });
    assert!(dropped(&page).is_empty(), "{page}");
    assert_eq!(
        mirror_rows(&page, "smg_mirror_answers_total{"),
        [
            mirror_answer("live", "error", 1),
            mirror_answer("shadow", "ok", 1),
        ]
    );
    assert_eq!(
        mirror_rows(&page, "smg_mirror_duration_seconds_count{"),
        [mirror_count("smg_mirror_duration_seconds", "shadow", 1)]
    );

    // Shadow timeout on collected request -> shadow error + send_failed + 504 on trial breaker.
    let page = page_of(async {
        let (live, trial) = (
            stub(Does::AnswersJson).await,
            stub(Does::NeverAnswers).await,
        );
        let resilience = ResolvedResilience {
            retryable_status_codes: HashSet::from([504]),
            ..ResolvedResilience::default()
        };
        let client = http_client_builder()
            .timeout(Duration::from_millis(200))
            .build()
            .expect("a client");
        let timed = built(&trial.url, "trial")
            .http_client(Arc::new(client))
            .resilience(resilience)
            .circuit_breaker_config(one_failure_opens())
            .build();
        let router = router_under(&document(), vec![worker(&live.url, "live"), timed]);
        assert_eq!(collected_chat(&router).await.status(), StatusCode::OK);
        until("copy freed", || {
            free(copies_of(&router)) == (1024, 64 << 20)
        })
        .await;
        let w = router
            .worker_registry
            .get_by_url(&trial.url)
            .expect("the trial worker");
        assert!(!w.is_available(), "504 must open trial breaker");
    });
    assert_eq!(dropped(&page), [dropped_as("send_failed", 1)]);
    assert_eq!(
        mirror_rows(&page, "smg_mirror_answers_total{"),
        [
            mirror_answer("live", "ok", 1),
            mirror_answer("shadow", "error", 1),
        ]
    );
    assert_eq!(
        mirror_rows(&page, "smg_mirror_duration_seconds_count{"),
        [mirror_count("smg_mirror_duration_seconds", "live", 1)]
    );
}

#[test]
fn many_collected_copies_stay_within_the_byte_bound() {
    // 256 KiB left in copies.bytes admits 3 collected copies (~64.1 KiB each) and drops the 4th
    // at admission before judging, returning every permit once the 3 finish.
    let page = page_of(async {
        let (live, trial) = (
            stub(Does::AnswersJson).await,
            stub(Does::AnswersWhenReleased).await,
        );
        let router = two_sets(&live, &trial.url);
        let copies = copies_of(&router);
        let held = hold(copies, 0, (64 << 20) - (256 << 10));
        for _ in 0..4 {
            assert_eq!(collected_chat(&router).await.status(), StatusCode::OK);
        }
        until("three copies reached trial", || trial.seen() == 3).await;
        assert_eq!(free(copies).0, 1024 - 3);
        until("all three copies freed", || {
            trial.gate.notify_waiters();
            free(copies).0 == 1024
        })
        .await;
        drop(held);
        assert_eq!(free(copies), (1024, 64 << 20));
    });
    assert_eq!(dropped(&page), [dropped_as("too_many_bytes", 1)]);
}

#[test]
fn collected_permits_return_on_every_exit_path() {
    // Empty trial set (`no_worker`): returns the upfront 64 KiB charge cleanly.
    let page = page_of(async {
        let live = stub(Does::AnswersJson).await;
        let router = router_under(&document(), vec![worker(&live.url, "live")]);
        assert_eq!(collected_chat(&router).await.status(), StatusCode::OK);
        until("copy dropped", || {
            free(copies_of(&router)) == (1024, 64 << 20)
        })
        .await;
    });
    assert_eq!(dropped(&page), [dropped_as("no_worker", 1)]);
    assert!(mirror_rows(&page, "smg_mirror_answers_total{").is_empty());

    // Pre-send cancel on a collected copy: returns the upfront 64 KiB charge with zero sends.
    let page = page_of(async {
        let (live, trial) = (stub(Does::AnswersJson).await, stub(Does::AnswersJson).await);
        let router = two_sets(&live, &trial.url);
        let (copies, policies) = (copies_of(&router), &router.policy_registry);
        let mut live_guard = None;
        copies.send(0, 2, false, policies, &mut live_guard, || {
            Some(RequestCopy {
                is_stream: false,
                ..copy_for("m")
            })
        });
        drop(live_guard);
        until("copy released", || free(copies) == (1024, 64 << 20)).await;
        assert_eq!(trial.seen(), 0);
    });
    assert!(dropped(&page).is_empty(), "{page}");
    assert!(mirror_rows(&page, "smg_mirror_answers_total{").is_empty());
}

fn current_thread_retained() -> Option<u64> {
    let allocated = thread_allocated_bytes()?;
    #[cfg(all(
        feature = "jemalloc-stats",
        not(target_env = "msvc"),
        not(target_env = "musl")
    ))]
    {
        use tikv_jemalloc_ctl::thread::deallocatedp;

        let freed = deallocatedp::read().ok()?.get();
        Some(allocated.saturating_sub(freed))
    }
    #[cfg(not(all(
        feature = "jemalloc-stats",
        not(target_env = "msvc"),
        not(target_env = "musl")
    )))]
    {
        let _ = allocated;
        None
    }
}

struct GatedCollectedServer {
    url: String,
    paused: Arc<AtomicBool>,
    release: Option<mpsc::Sender<()>>,
    stop: Arc<AtomicBool>,
    handle: Option<std::thread::JoinHandle<()>>,
}

impl GatedCollectedServer {
    /// Serves one collected 200 JSON body on its own OS thread, writing `prefix` first and pausing
    /// before `suffix` until `release()` is called. Accept and pause waits are bounded so a
    /// dropped copy never hangs the test.
    fn start(prefix: Vec<u8>, suffix: Vec<u8>) -> Self {
        Self::start_mode(prefix, suffix, false)
    }

    fn start_chunked(prefix: Vec<u8>, suffix: Vec<u8>) -> Self {
        Self::start_mode(prefix, suffix, true)
    }

    fn start_mode(prefix: Vec<u8>, suffix: Vec<u8>, chunked: bool) -> Self {
        use std::io::{ErrorKind, Read, Write};

        let write_piece = move |stream: &mut std::net::TcpStream, data: &[u8]| -> bool {
            if data.is_empty() {
                return true;
            }
            if !chunked {
                return stream.write_all(data).is_ok();
            }
            let head = format!("{:x}\r\n", data.len());
            stream.write_all(head.as_bytes()).is_ok()
                && stream.write_all(data).is_ok()
                && stream.write_all(b"\r\n").is_ok()
        };

        let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("a local port");
        listener.set_nonblocking(true).expect("nonblocking accept");
        let address = listener.local_addr().expect("its address");
        let (paused, stop) = (
            Arc::new(AtomicBool::new(false)),
            Arc::new(AtomicBool::new(false)),
        );
        let (release_tx, release_rx) = mpsc::channel();
        let (paused_c, stop_c) = (Arc::clone(&paused), Arc::clone(&stop));
        let handle = std::thread::spawn(move || {
            let deadline = Instant::now() + Duration::from_secs(5);
            let mut stream = loop {
                if stop_c.load(Ordering::SeqCst) || Instant::now() >= deadline {
                    return;
                }
                match listener.accept() {
                    Ok((stream, _)) => break stream,
                    Err(e) if e.kind() == ErrorKind::WouldBlock => {
                        std::thread::sleep(Duration::from_millis(1));
                    }
                    Err(_) => return,
                }
            };
            let _ = stream.set_nonblocking(false);
            let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
            let _ = stream.set_write_timeout(Some(Duration::from_secs(5)));
            let mut req_buf = [0u8; 4096];
            let _ = stream.read(&mut req_buf);
            let head = if chunked {
                "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ntransfer-encoding: chunked\r\nconnection: close\r\n\r\n".to_owned()
            } else {
                format!(
                    "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n",
                    prefix.len() + suffix.len()
                )
            };
            if stream.write_all(head.as_bytes()).is_err() {
                return;
            }
            for chunk in prefix.chunks(16 << 10) {
                if !write_piece(&mut stream, chunk) {
                    return;
                }
            }
            paused_c.store(true, Ordering::SeqCst);
            if release_rx.recv_timeout(Duration::from_secs(5)).is_ok() {
                let _ = write_piece(&mut stream, &suffix);
                if chunked {
                    let _ = stream.write_all(b"0\r\n\r\n");
                }
            }
        });
        Self {
            url: format!("http://{address}"),
            paused,
            release: Some(release_tx),
            stop,
            handle: Some(handle),
        }
    }

    fn release(&mut self) {
        if let Some(tx) = self.release.take() {
            let _ = tx.send(());
        }
    }
}

impl Drop for GatedCollectedServer {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::SeqCst);
        self.release.take();
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

#[test]
fn a_large_collected_answer_holds_no_whole_body_in_memory() {
    // An 8 MiB collected 200 JSON answer is drained chunk by chunk with bounded retained memory
    // while pending, and draws nothing from `copies.bytes`.
    let mut prefix = Vec::with_capacity(8 << 20);
    prefix.extend_from_slice(br#"{"choices":[{"message":{"content":""#);
    prefix.resize(8 << 20, b'a');
    let suffix = br#""},"finish_reason":"abort"}]}"#.to_vec();

    // Measure live retained bytes on the copy's thread while the final chunk is still gated.
    let mut server = GatedCollectedServer::start(prefix.clone(), suffix.clone());
    let retained = parking_lot::Mutex::new(None);
    let page = page_of(async {
        let live = stub(Does::AnswersJson).await;
        let router = two_sets(&live, &server.url);
        let req: ChatCompletionRequest = serde_json::from_value(json!({
            "model": "m",
            "stream": false,
            "messages": [{ "role": "user", "content": "hello" }],
        }))
        .expect("a chat request");
        let before = current_thread_retained();
        let answer = router.route_chat(None, &tenant(), Arc::new(req), "m").await;
        assert_eq!(answer.status(), StatusCode::OK);
        until("server wrote the 8 MiB prefix and paused", || {
            server.paused.load(Ordering::SeqCst)
        })
        .await;
        for _ in 0..8 {
            tokio::task::yield_now().await;
        }
        let during = current_thread_retained();
        *retained.lock() = before.zip(during).map(|(b, d)| d.saturating_sub(b));
        server.release();
        until("copy freed", || {
            free(copies_of(&router)) == (1024, 64 << 20)
        })
        .await;
    });
    if let Some(bytes) = retained.into_inner() {
        assert!(
            bytes < 2 << 20,
            "draining an 8 MiB collected shadow answer must not retain the body ({bytes} B live)"
        );
    }
    assert_eq!(dropped(&page), [dropped_as("answer_too_large", 1)]);
    assert!(mirror_rows(&page, "smg_mirror_answers_total{").is_empty());
    drop(server);

    // Tight budget (only 32 KiB free, below the 64 KiB upfront collected inspection charge):
    // dropped at admission as too_many_bytes before judging or connecting.
    let server = GatedCollectedServer::start(prefix, suffix);
    let page = page_of(async {
        let live = stub(Does::AnswersJson).await;
        let router = two_sets(&live, &server.url);
        let copies = copies_of(&router);
        let held = hold(copies, 0, (64 << 20) - (32 << 10));
        assert_eq!(collected_chat(&router).await.status(), StatusCode::OK);
        until("copy freed", || free(copies).0 == 1024).await;
        drop(held);
    });
    assert_eq!(dropped(&page), [dropped_as("too_many_bytes", 1)]);
    assert!(mirror_rows(&page, "smg_mirror_answers_total{").is_empty());
    drop(server);

    // Smaller marked JSON batch (1 MiB > 64 KiB cap): cumulative allocation through completion
    // stays bounded too because >64 KiB answers are drained unread without calling states_failure.
    let mut marked = String::with_capacity((1 << 20) + 64);
    marked.push_str(r#"[{"error":"x"}"#);
    for _ in 0..340_000 {
        marked.push_str(",{}");
    }
    marked.push(']');
    let mut server = GatedCollectedServer::start(marked.into_bytes(), Vec::new());
    server.release();
    let allocated = parking_lot::Mutex::new(None);
    let page = page_of(async {
        let live = stub(Does::AnswersJson).await;
        let router = two_sets(&live, &server.url);
        let before = thread_allocated_bytes();
        assert_eq!(collected_chat(&router).await.status(), StatusCode::OK);
        until("copy freed", || {
            free(copies_of(&router)) == (1024, 64 << 20)
        })
        .await;
        let after = thread_allocated_bytes();
        *allocated.lock() = before.zip(after).map(|(b, a)| a.saturating_sub(b));
    });
    if let Some(bytes) = allocated.into_inner() {
        assert!(
            bytes < 16 << 20,
            "draining a 1 MiB marked batch must not transiently parse it ({bytes} B allocated)"
        );
    }
    assert_eq!(dropped(&page), [dropped_as("answer_too_large", 1)]);
    assert!(mirror_rows(&page, "smg_mirror_answers_total{").is_empty());
    drop(server);
}

#[derive(Debug, Default)]
struct CompletionSpy(AtomicUsize);

impl RequestCompletionSink for CompletionSpy {
    fn request_completed(&self, _worker: &dyn Worker) {
        self.0.fetch_add(1, Ordering::SeqCst);
    }
}

#[test]
fn an_unsent_copy_cancelled_before_send_records_no_worker_request() {
    let trial_url = parking_lot::Mutex::new(String::new());
    let spy = Arc::new(CompletionSpy::default());
    let page = page_of(async {
        let (live, trial) = (stub(Does::Answers).await, stub(Does::Answers).await);
        *trial_url.lock() = trial.url.clone();
        let router = two_sets(&live, &trial.url);
        let trial_w = router
            .worker_registry
            .get_by_url(&trial.url)
            .expect("the trial worker");
        trial_w.set_completion_sink(Some(Arc::clone(&spy) as Arc<dyn RequestCompletionSink>));
        let (copies, policies) = (copies_of(&router), &router.policy_registry);
        let mut live_guard = None;
        copies.send(0, 2, true, policies, &mut live_guard, || {
            Some(copy_for("m"))
        });
        // Cancel before the spawned copy task polls `select!`.
        drop(live_guard);
        until("copy released", || free(copies) == (1024, 64 << 20)).await;
        assert_eq!(trial.seen(), 0);
    });
    let trial_url = trial_url.into_inner();
    assert_eq!(
        spy.0.load(Ordering::SeqCst),
        0,
        "an unsent copy must not acquire or release a worker load guard"
    );
    assert!(dropped(&page).is_empty(), "{page}");
    assert!(mirror_rows(&page, "smg_mirror_answers_total{").is_empty());
    assert!(
        page.contains(&format!(
            "smg_worker_requests_total{{worker=\"{trial_url}\",model=\"m\"}} 0"
        )),
        "an unsent copy must not increment smg_worker_requests_total:\n{page}"
    );
}

fn copy_for(model: &str) -> RequestCopy {
    RequestCopy {
        model: model.to_owned(),
        route: "/v1/chat/completions",
        headers: HeaderMap::new(),
        body: Bytes::from_static(b"{}"),
        routing: RoutingDerivatives::default(),
        rid: None,
        stated: placement::Stated::nothing(),
        is_stream: true,
        hides_first_token: false,
    }
}

#[test]
fn no_copy_goes_to_a_worker_that_has_moved_to_the_live_side() {
    let page = page_of(async {
        let (live, trial) = (stub(Does::Answers).await, stub(Does::NeverEnds).await);
        let router = two_sets(&live, &trial.url);
        let (copies, policies) = (copies_of(&router), &router.policy_registry);
        let workers = &router.worker_registry;

        // The copy's task has not run yet when its worker moves.
        let mut first = None;
        copies.send(0, 2, true, policies, &mut first, || Some(copy_for("m")));
        workers.register_or_replace(Arc::new(worker(&trial.url, "live")));
        until("the copy is dropped", || free(copies).0 == 1024).await;
        assert_eq!(trial.seen(), 0);
        drop(first);

        // It runs when its worker moves.
        workers.register_or_replace(Arc::new(worker(&trial.url, "trial")));
        let mut second = None;
        copies.send(0, 2, true, policies, &mut second, || Some(copy_for("m")));
        until("the copy is sent", || trial.seen() == 1).await;
        workers.register_or_replace(Arc::new(worker(&trial.url, "live")));
        until("its connection is closed", || {
            trial.closed.load(Ordering::SeqCst) == 1
        })
        .await;
        assert_eq!(free(copies), (1024, 64 << 20));
        drop(second);
    });
    let mut rows = dropped(&page);
    rows.sort_unstable();
    let expected = [dropped_as("no_worker", 1), dropped_as("worker_changed", 1)];
    assert_eq!(rows, expected);
}

#[test]
fn a_copy_carries_no_credential_and_no_trace() {
    drop(page_of(async {
        let (live, trial) = (stub(Does::Answers).await, stub(Does::Answers).await);
        let router = two_sets(&live, &trial.url);
        let mut headers = HeaderMap::new();
        for (name, value) in [
            ("authorization", "Bearer live-key"),
            (
                "traceparent",
                "00-0af7651916cd43dd8448eb211c80319c-b7ad6b7169203331-01",
            ),
            ("tracestate", "a=b"),
            ("idempotency-key", "once"),
            ("cookie", "session=1"),
            ("x-request-id", "request-1"),
            (SESSION, "talk-1"),
        ] {
            headers.insert(name, HeaderValue::from_static(value));
        }
        assert_eq!(answered(&router, &headers).await.0, StatusCode::OK);
        until("the copy is sent", || trial.seen() == 1).await;
        let sent = |stub: &Stub, name: &str| {
            let seen = stub.seen.lock();
            let value = seen[0].get(name)?;
            Some(value.to_str().expect("text").to_owned())
        };
        let own = |value: &str| Some(value.to_owned());
        assert_eq!(sent(&live, "authorization"), own("Bearer live-key"));
        assert!(sent(&live, "traceparent").is_some());
        assert_eq!(sent(&trial, "authorization"), own("Bearer trial-key"));
        for left_out in ["traceparent", "tracestate", "idempotency-key", "cookie"] {
            assert_eq!(sent(&trial, left_out), None, "{left_out}");
        }
        for stub in [&live, &trial] {
            assert_eq!(sent(stub, "x-request-id"), own("request-1"));
        }
    }));
}

#[test]
fn a_request_that_is_not_known_to_be_harmless_is_not_copied() {
    let server = json!({ "type": "url", "name": "mail", "url": "https://mcp.example/sse",
        "authorization_token": "the client's token" });
    let search = json!({ "type": "web_search_20250305", "name": "web_search" });
    let picture = json!([{ "role": "user", "content": [
        { "type": "image", "source": { "type": "base64", "media_type": "image/png", "data": "AA==" } }] }]);
    let own = json!({ "name": "Bash", "input_schema": { "type": "object" } });
    for (more, copied) in [
        (json!({ "mcp_servers": [server] }), false),
        (json!({ "tools": [own, search] }), false),
        (json!({ "messages": picture }), false),
        (json!({ "x_new": "y" }), false),
        (
            json!({ "tools": [own], "metadata": { "user_id": "u" } }),
            true,
        ),
        (json!({}), true),
    ] {
        let page = page_of(async {
            let (live, trial) = (stub(Does::Answers).await, stub(Does::Answers).await);
            let router = two_sets(&live, &trial.url);
            let status = messages(&router, &tenant(), more.clone()).await;
            assert_eq!((status, live.seen()), (StatusCode::OK, 1), "{more}");
            until("the copy has ended", || {
                free(copies_of(&router)) == (1024, 64 << 20)
            })
            .await;
            assert_eq!(trial.seen(), usize::from(copied), "{more}");
        });
        let expected = [dropped_as("unjudged", 1)];
        assert_eq!(dropped(&page), expected[usize::from(copied)..], "{more}");
    }
}

#[test]
fn a_request_that_names_no_model_gets_no_copy() {
    let mut written = serde_json::to_value(document()).expect("it writes");
    let (mut exact, mut any) = (
        written["bindings"][0].clone(),
        written["bindings"][0].clone(),
    );
    exact["match"] = json!({ "model": "m" });
    any["match"] = json!({ "model": "*" });
    written["bindings"] = json!([exact, any]);
    let document = serde_json::from_value(written).expect("a policy document");
    let page = page_of(async {
        let (live, trial) = (stub(Does::Answers).await, stub(Does::Answers).await);
        // With a second model served, the request is placed as `unknown`, by the second binding.
        let other = built("http://127.0.0.1:1", "trial").models(vec![ModelCard::new("n")]);
        let workers = vec![
            worker(&live.url, "live"),
            worker(&trial.url, "trial"),
            other.build(),
        ];
        let router = router_under(&document, workers);
        let request: GenerateRequest =
            serde_json::from_value(json!({ "text": "hello" })).expect("a generate request");
        let route = "/generate";
        let answer = router.route_typed_request(None, None, request, route, UNKNOWN_MODEL_ID);
        assert_eq!(answer.await.status(), StatusCode::OK);
        until("no copy is in flight", || {
            free(copies_of(&router)).0 == 1024
        })
        .await;
        assert_eq!((live.seen(), trial.seen()), (1, 0));
    });
    let unjudged = r#"smg_mirror_dropped_total{binding="1",reason="unjudged"} 1"#;
    assert_eq!(dropped(&page), [unjudged]);
}

#[test]
fn an_igw_request_that_names_no_model_gets_no_copy() {
    let page = page_of(async {
        let (live, trial) = (stub(Does::Answers).await, stub(Does::Answers).await);
        let config = RouterConfig {
            grand_central: true,
            enable_igw: true,
            policy_spec: Some(document()),
            ..RouterConfig::default()
        };
        let ctx = Arc::new(
            Box::pin(AppContext::from_config(config.clone(), 60, None, None))
                .await
                .expect("app context"),
        );
        ctx.worker_registry
            .register_or_replace(Arc::new(worker(&live.url, "live")));
        ctx.worker_registry
            .register_or_replace(Arc::new(worker(&trial.url, "trial")));
        let gateway = Box::pin(Gateway::from_config(&ServerConfig::minimal(config), &ctx))
            .await
            .expect("igw gateway");
        let request: GenerateRequest =
            serde_json::from_value(json!({ "text": "hello" })).expect("a generate request");
        let answer = gateway
            .route_generate(None, &tenant(), request, UNKNOWN_MODEL_ID)
            .await;
        assert_eq!(answer.status(), StatusCode::OK);
        let copies = ctx
            .policy_registry
            .copies
            .get()
            .expect("the copies' engine");
        until("no copy is in flight", || free(copies).0 == 1024).await;
        assert_eq!((live.seen(), trial.seen()), (1, 0));
    });
    assert_eq!(dropped(&page), [dropped_as("unjudged", 1)]);
}

#[test]
fn an_alias_that_resolves_to_unknown_gets_no_copy() {
    let page = page_of(async {
        let (live, trial) = (stub(Does::Answers).await, stub(Does::Answers).await);
        let live_w = built(&live.url, "live")
            .models(vec![ModelCard::new(UNKNOWN_MODEL_ID).with_alias("a")])
            .build();
        let trial_w = built(&trial.url, "trial")
            .models(vec![ModelCard::new("b")])
            .build();
        let router = router_under(&document(), vec![live_w, trial_w]);
        let request: GenerateRequest = serde_json::from_value(json!({
            "model": "a",
            "text": "hello"
        }))
        .expect("a generate request");
        let answer = router
            .route_typed_request(None, None, request, "/generate", "a")
            .await;
        assert_eq!(answer.status(), StatusCode::OK);
        until("no copy is in flight", || {
            free(copies_of(&router)).0 == 1024
        })
        .await;
        assert_eq!((live.seen(), trial.seen()), (1, 0));
    });
    assert_eq!(dropped(&page), [dropped_as("unjudged", 1)]);
}

/// One request over the live worker and the worker of the `shadow`, each as `made` builds it: it
/// is answered, its copy is not sent, and that is counted under `reason`.
fn assert_not_copied(
    reason: &str,
    document: &PolicySpec,
    headers: &HeaderMap,
    tenant: &TenantRequestMeta,
    made: impl Fn(BasicWorkerBuilder, &str) -> BasicWorker,
) {
    let page = page_of(async {
        let (live, trial) = (stub(Does::Answers).await, stub(Does::Answers).await);
        let of = |stub: &Stub, lane: &str| made(built(&stub.url, lane), lane);
        let router = router_under(document, vec![of(&live, "live"), of(&trial, "trial")]);
        let answer = chat_of(&router, headers, tenant).await;
        assert_eq!(answer.status(), StatusCode::OK, "{reason}");
        until("the copy has ended", || {
            free(copies_of(&router)) == (1024, 64 << 20)
        })
        .await;
        assert_eq!((live.seen(), trial.seen()), (1, 0), "{reason}");
    });
    assert_eq!(dropped(&page), [dropped_as(reason, 1)]);
}

#[test]
fn a_worker_whose_requests_are_edited_gets_no_copy_and_no_copy_of_its_own() {
    for ranked in ["live", "trial"] {
        let made = |worker: BasicWorkerBuilder, lane: &str| {
            let worker = if lane == ranked {
                worker.dp_config(0, 1)
            } else {
                worker
            };
            worker.build()
        };
        let none = HeaderMap::new();
        assert_not_copied("worker_edit", &document(), &none, &tenant(), made);
    }
}

#[test]
fn a_copy_that_a_header_holds_to_a_live_worker_is_refused() {
    let mut written = serde_json::to_value(document()).expect("it writes");
    written["view"]["headers"] = json!([SESSION, "x-worker"]);
    written["view"]["routing_key"]["sources"] =
        json!([{ "header": SESSION }, { "header": "x-worker", "target": true }]);
    let document = serde_json::from_value(written).expect("a policy document");
    let mut headers = HeaderMap::new();
    headers.insert("x-worker", HeaderValue::from_static("0"));
    assert_not_copied("refused", &document, &headers, &tenant(), |worker, _| {
        worker.build()
    });
}

/// `worker` under an `InferencePool`'s TLS policy that was rotated away.
fn under_an_old_tls_policy(worker: BasicWorkerBuilder) -> BasicWorker {
    let pool = InferencePoolKey::new("ml", "pool").expect("a pool");
    let policies = Arc::new(PoolBackendTlsRegistry::new());
    let guard = PoolTlsPolicyGuard::plaintext(Arc::clone(&policies), pool);
    policies.replace_snapshot(HashMap::new(), HashSet::new());
    worker.http_client_policy_guard(guard).build()
}

#[test]
fn a_worker_under_an_old_tls_policy_gets_no_copy() {
    assert_not_copied(
        "stale_tls",
        &document(),
        &HeaderMap::new(),
        &tenant(),
        |worker, lane| {
            if lane == "live" {
                return worker.build();
            }
            under_an_old_tls_policy(worker)
        },
    );
}

#[cfg(feature = "gateway-api")]
#[test]
fn a_live_request_that_its_transport_refuses_starts_no_copy() {
    let page = page_of(async {
        let (live, trial) = (stub(Does::Answers).await, stub(Does::Answers).await);
        let old = under_an_old_tls_policy(built(&live.url, "live"));
        let router = router_under(&document(), vec![old, worker(&trial.url, "trial")]);
        let answer = chat(&router, &HeaderMap::new()).await;
        assert_eq!(answer.status(), StatusCode::BAD_GATEWAY);
        until("no copy is in flight", || {
            free(copies_of(&router)).0 == 1024
        })
        .await;
        assert_eq!((live.seen(), trial.seen()), (0, 0));
    });
    assert!(dropped(&page).is_empty(), "{page}");
}

#[cfg(feature = "gateway-api")]
#[test]
fn a_request_of_an_inference_pool_gets_no_copy() {
    use smg_worker::{
        inference_pool::INFERENCE_POOL_DISCOVERY_PROVIDER,
        labels::{DISCOVERY_PROVIDER_LABEL, INFERENCE_POOL_LABEL},
    };

    let pool = InferencePoolKey::new("ml", "pool").expect("a pool");
    let scoped = tenant().with_extension(Arc::new(InferencePoolScope::new(pool, None)));
    let none = HeaderMap::new();
    assert_not_copied(
        "inference_pool",
        &document(),
        &none,
        &scoped,
        |worker, _| {
            let worker = worker.label(DISCOVERY_PROVIDER_LABEL, INFERENCE_POOL_DISCOVERY_PROVIDER);
            worker.label(INFERENCE_POOL_LABEL, "ml/pool").build()
        },
    );
}

/// Answers each request with a head at once, reads no body and never ends.
async fn head_first() -> String {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await;
    let listener = listener.expect("a loopback port");
    let url = format!(
        "http://{}",
        listener.local_addr().expect("the port's address")
    );
    #[expect(
        clippy::disallowed_methods,
        reason = "a stub worker lives as long as its test's runtime"
    )]
    tokio::spawn(async move {
        let mut open = Vec::new();
        while let Ok((mut io, _)) = listener.accept().await {
            let head = b"HTTP/1.1 200 OK\r\ntransfer-encoding: chunked\r\n\r\n2\r\nhi\r\n";
            let _ = io.read(&mut [0; 256]).await;
            let _ = io.write_all(head).await;
            open.push(io);
        }
    });
    url
}

/// Bytes that say how many of them are still held.
struct Counted(Vec<u8>, Arc<AtomicUsize>);

impl AsRef<[u8]> for Counted {
    fn as_ref(&self) -> &[u8] {
        &self.0
    }
}

impl Drop for Counted {
    fn drop(&mut self) {
        self.1.fetch_sub(self.0.len(), Ordering::SeqCst);
    }
}

#[test]
fn a_body_counts_as_held_until_its_connection_lets_go_of_it() {
    const EACH: usize = 24 << 20;
    let page = page_of(async {
        let live = stub(Does::Answers).await;
        let router = two_sets(&live, &head_first().await);
        let (copies, policies) = (copies_of(&router), &router.policy_registry);
        let held = Arc::<AtomicUsize>::default();
        let mut live_guards = Vec::new();
        for _ in 0..4 {
            let mut slot = None;
            copies.send(0, EACH, true, policies, &mut slot, || {
                held.fetch_add(EACH, Ordering::SeqCst);
                let body = Bytes::from_owner(Counted(vec![b'a'; EACH], Arc::clone(&held)));
                Some(RequestCopy {
                    body,
                    ..copy_for("m")
                })
            });
            live_guards.push(slot);
            tokio::time::sleep(Duration::from_millis(100)).await;
            let counted = (64 << 20) - free(copies).1;
            assert_eq!(
                counted,
                held.load(Ordering::SeqCst),
                "what is counted is what is held"
            );
        }
        assert_eq!(held.load(Ordering::SeqCst), 2 * EACH);
        drop(live_guards);
    });
    assert_eq!(dropped(&page), [dropped_as("too_many_bytes", 2)]);
}

#[test]
fn a_retry_sends_no_second_copy() {
    let page = page_of(async {
        let refuses = stub(Does::Refuses).await;
        let (live, trial) = (stub(Does::Answers).await, stub(Does::Answers).await);
        let workers = vec![
            worker(&refuses.url, "live"),
            worker(&live.url, "live"),
            worker(&trial.url, "trial"),
        ];
        let router = router_under(&document(), workers);
        for session in 0..12 {
            let mut headers = HeaderMap::new();
            let session = format!("talk-{session}");
            headers.insert(SESSION, HeaderValue::from_str(&session).expect("a header"));
            let answer = answered(&router, &headers).await;
            assert_eq!(answer, (StatusCode::OK, whole()), "{session}");
        }
        assert!(refuses.seen() > 0, "some request is sent twice");
        assert_eq!(live.seen(), 12);
        until("every copy has ended", || {
            trial.finished.load(Ordering::SeqCst) == 12
        })
        .await;
        assert_eq!(trial.seen(), 12);
    });
    assert!(dropped(&page).is_empty(), "{page}");
}

/// The rows that eight requests write, less those of the worker `trial` and the times.
fn rows_of_the_live_side(document: &PolicySpec) -> Vec<String> {
    let urls = parking_lot::Mutex::new([String::new(), String::new()]);
    let page = page_of(async {
        let (live, trial) = (stub(Does::Answers).await, stub(Does::Answers).await);
        let workers = vec![worker(&live.url, "live"), worker(&trial.url, "trial")];
        let router = router_under(document, workers);
        for session in 0..8 {
            let mut headers = HeaderMap::new();
            let session = format!("talk-{session}");
            headers.insert(SESSION, HeaderValue::from_str(&session).expect("a header"));
            assert_eq!(answered(&router, &headers).await.0, StatusCode::OK);
        }
        let copied = if document.for_copies().is_some() {
            8
        } else {
            0
        };
        until("every copy has ended", || {
            trial.finished.load(Ordering::SeqCst) == copied
        })
        .await;
        *urls.lock() = [live.url, trial.url];
    });
    let [live, trial] = urls.into_inner();
    let timed = |row: &str| row.contains("_sum") || row.contains("_bucket");
    let rows = page.lines().filter(|row| {
        !row.is_empty()
            && !row.starts_with('#')
            && !row.starts_with("smg_mirror_")
            && !row.contains(&trial)
            && !row.contains("quantile")
            && !timed(row)
    });
    let mut rows: Vec<_> = rows.map(|row| row.replace(&live, "LIVE")).collect();
    rows.sort_unstable();
    rows
}

#[test]
fn a_copy_writes_no_series_of_the_live_request() {
    let copied = document();
    let mut plain = copied.clone();
    plain.bindings[0].shadow = None;
    let rows = rows_of_the_live_side(&copied);
    for family in [
        "smg_router_requests_total{",
        "smg_worker_requests_total{",
        "smg_worker_selection_total{",
    ] {
        assert!(rows.iter().any(|row| row.starts_with(family)), "{rows:#?}");
    }
    assert_eq!(rows, rows_of_the_live_side(&plain));
}

#[test]
fn a_copy_counts_on_its_own_worker_and_moves_no_breaker_of_a_live_one() {
    drop(page_of(async {
        let (live, trial) = (stub(Does::Answers).await, stub(Does::NeverEnds).await);
        let router = two_sets(&live, &trial.url);
        answered(&router, &HeaderMap::new()).await;
        until("the copy is sent", || trial.seen() == 1).await;
        let load = |url: &str| {
            let worker = router.worker_registry.get_by_url(url);
            worker.expect("the worker").load()
        };
        assert_eq!((load(&live.url), load(&trial.url)), (0, 1));
    }));
    drop(page_of(async {
        let live = stub(Does::Answers).await;
        let dead = "http://127.0.0.1:1";
        let router = two_sets(&live, dead);
        for _ in 0..12 {
            assert_eq!(answered(&router, &HeaderMap::new()).await.0, StatusCode::OK);
        }
        until("the dead worker's breaker opens", || {
            let worker = router.worker_registry.get_by_url(dead);
            !worker.expect("the worker").is_available()
        })
        .await;
        let worker = router.worker_registry.get_by_url(&live.url);
        assert!(worker.expect("the worker").is_available());
        assert_eq!(answered(&router, &HeaderMap::new()).await.0, StatusCode::OK);
    }));
}

fn one_failure_opens() -> CircuitBreakerConfig {
    CircuitBreakerConfig {
        failure_threshold: 1,
        ..CircuitBreakerConfig::DEFAULT
    }
}

#[test]
fn an_answer_after_its_worker_turned_live_moves_no_breaker() {
    let page = page_of(async {
        let (live, trial) = (stub(Does::Answers).await, stub(Does::FailsLate).await);
        let made = |lane| built(&trial.url, lane).circuit_breaker_config(one_failure_opens());
        let workers = vec![worker(&live.url, "live"), made("trial").build()];
        let router = router_under(&document(), workers);
        let live_answer = chat(&router, &HeaderMap::new()).await;
        assert_eq!(live_answer.status(), StatusCode::OK);
        until("the copy is sent", || trial.seen() == 1).await;
        // Replace before releasing the trial's 500, ahead of the registry watch's next tick.
        let workers = &router.worker_registry;
        workers.register_or_replace(Arc::new(made("live").build()));
        trial.gate.notify_one();
        until("the copy has ended", || free(copies_of(&router)).0 == 1024).await;
        drop(live_answer);
        let now = workers.get_by_url(&trial.url).expect("the worker");
        assert!(now.is_available(), "the copy's failure is no live worker's");
    });
    assert_eq!(dropped(&page), [dropped_as("worker_changed", 1)]);
}

#[test]
fn a_copy_that_times_out_counts_on_its_worker_as_a_timeout() {
    let page = page_of(async {
        let (live, trial) = (stub(Does::Answers).await, stub(Does::NeverAnswers).await);
        let resilience = ResolvedResilience {
            retryable_status_codes: HashSet::from([504]),
            ..ResolvedResilience::default()
        };
        let client = http_client_builder()
            .timeout(Duration::from_millis(200))
            .build();
        let timed = built(&trial.url, "trial").http_client(Arc::new(client.expect("a client")));
        let timed = timed
            .resilience(resilience)
            .circuit_breaker_config(one_failure_opens());
        let router = router_under(&document(), vec![worker(&live.url, "live"), timed.build()]);
        assert_eq!(answered(&router, &HeaderMap::new()).await.0, StatusCode::OK);
        until("the copy has ended", || free(copies_of(&router)).0 == 1024).await;
        let worker = router.worker_registry.get_by_url(&trial.url);
        assert!(
            !worker.expect("the worker").is_available(),
            "504 is a failure here"
        );
    });
    assert_eq!(dropped(&page), [dropped_as("send_failed", 1)]);
}

#[test]
fn the_runtimes_end_waits_for_no_copy() {
    let runtime = tokio::runtime::Runtime::new().expect("a runtime");
    let (trial, _router) = runtime.block_on(async {
        let (live, trial) = (stub(Does::Answers).await, stub(Does::NeverAnswers).await);
        let router = two_sets(&live, &trial.url);
        answered(&router, &HeaderMap::new()).await;
        until("the copy is sent", || trial.seen() == 1).await;
        (trial, router)
    });
    let begun = Instant::now();
    drop(runtime);
    assert!(begun.elapsed() < Duration::from_secs(5));
    assert_eq!(trial.closed.load(Ordering::SeqCst), 1);
}

#[test]
fn a_route_that_no_copy_follows_is_counted() {
    let page = page_of(async {
        let (live, trial) = (stub(Does::Answers).await, stub(Does::Answers).await);
        let router = two_sets(&live, &trial.url);
        let written: Value = json!({ "model": "m", "input": "hello", "stream": true });
        let request = serde_json::from_value(written).expect("a responses request");
        let tenant = tenant();
        let answer = router.route_responses(None, &tenant, request, "m").await;
        assert_eq!(answer.status(), StatusCode::OK);
        assert_eq!((live.seen(), trial.seen()), (1, 0));
    });
    assert_eq!(dropped(&page), [dropped_as("unjudged", 1)]);
}

#[test]
fn a_gateway_that_sends_copies_reads_a_body_it_could_pass_on() {
    drop(page_of(async {
        let (live, trial) = (stub(Does::Answers).await, stub(Does::Answers).await);
        let mut plain = document();
        plain.bindings[0].shadow = None;
        let workers = || vec![worker(&live.url, "live"), worker(&trial.url, "trial")];
        let mut headers = HeaderMap::new();
        headers.insert(CONTENT_LENGTH, HeaderValue::from_static("64"));
        for (document, buffers) in [(document(), true), (plain, false)] {
            let mut router = router_under(&document, workers());
            router.retry_config.max_retries = 1;
            router.max_buffered_request_bytes = 64;
            let path = |headers| router.request_body_path(headers, false);
            assert_eq!(matches!(path(&headers), BodyPath::Buffer(_)), buffers);
            let mut large = headers.clone();
            large.insert(CONTENT_LENGTH, HeaderValue::from_static("65"));
            assert!(matches!(path(&large), BodyPath::Stream(_)));
        }
    }));
}
