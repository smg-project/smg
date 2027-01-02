//! A request over a binding with a `shadow`: its live answer, and what its copy does and touches.

use std::{
    collections::{HashMap, HashSet},
    sync::{
        atomic::{AtomicBool, AtomicUsize, Ordering},
        mpsc,
    },
};

use axum::http::{header::CONTENT_LENGTH, HeaderName};
use http_body_util::BodyExt;
use openai_protocol::model_card::ModelCard;
use serde_json::{json, Value};
use smg_grand_central::{
    document::{operator::SpecRejected, PolicySpec},
    engine::{Candidate, Constraints, Filter, InProcess, RequestFacts, WorkerData},
    stages::StageRegistry,
    store::StaleGeneration,
};
use smg_worker::{
    connection::backend_tls::{PoolBackendTlsRegistry, PoolTlsPolicyGuard},
    health::{circuit_breaker::CircuitBreakerConfig, resilience::ResolvedResilience},
    identity::basic::RequestCompletionSink,
    inference_pool::InferencePoolKey,
    labels::SHADOW_LABEL,
    test_support::no_health_check,
};
use tokio::{
    io::{AsyncReadExt, AsyncWriteExt},
    sync::Notify,
};

use super::{tests::streaming_router_with_registry, *};
use crate::{
    config::RouterConfig,
    middleware::{request_id::OWN_REQUEST_ID, RequestId},
    observability::{
        logging::test_support::generation_lines, metrics::test_support::render_with_recorder,
    },
    routers::{
        common::{
            bench_support::thread_allocated_bytes,
            copies::{
                tests::{
                    before_copy_attempt, copy_tree_chars, free, free_of, hold, hold_in,
                    is_oversized, live_guard_receiver_count, mirror_answer_in, mirror_count_in,
                    mirror_rows, pause_before_copy_attempt,
                },
                MAX_SETS,
            },
            placement::tests::engine_registry,
        },
        grpc::backend_client::BasicWorkerBuilder,
    },
    server::{http_client_builder, ServerConfig},
    tenant::TenantKey,
};

const SESSION: &str = "x-session-id";
const PIECE: &str = "data: {\"choices\":[{\"delta\":{\"content\":\"a\"}}]}\n\n";
const PIECES: usize = 40;
const USAGE: &str = "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":7,\"completion_tokens\":9,\
    \"prompt_tokens_details\":{\"cached_tokens\":4}}}\n\n";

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
    /// Sends one SSE chunk immediately, then holds the stream open until `Stub::gate` is notified.
    StreamsUntilReleased,
    /// Streams one piece, then its usage.
    StatesItsUsage,
    /// Streams an error under a 200.
    StatesAnError,
    /// Answers a non-streamed 200 JSON body.
    AnswersJson,
    /// Sends a 200 JSON head with one chunk and never finishes the body.
    StallsJsonBody,
}

/// A worker, what it was sent, and how its answers ended.
struct Stub {
    url: String,
    seen: Arc<parking_lot::Mutex<Vec<HeaderMap>>>,
    bodies: Arc<parking_lot::Mutex<Vec<Bytes>>>,
    finished: Arc<AtomicUsize>,
    closed: Arc<AtomicUsize>,
    gate: Arc<Notify>,
    arrived: Arc<Notify>,
    closed_notify: Arc<Notify>,
}

impl Stub {
    fn seen(&self) -> usize {
        self.seen.lock().len()
    }
}

struct OnClose(Arc<AtomicUsize>, Arc<Notify>);

impl Drop for OnClose {
    fn drop(&mut self) {
        self.0.fetch_add(1, Ordering::SeqCst);
        self.1.notify_waiters();
    }
}

async fn stub(does: Does) -> Stub {
    let seen = Arc::new(parking_lot::Mutex::new(Vec::new()));
    let bodies = Arc::new(parking_lot::Mutex::new(Vec::new()));
    let read = Arc::clone(&bodies);
    let (finished, closed) = (Arc::<AtomicUsize>::default(), Arc::<AtomicUsize>::default());
    let (gate, arrived, closed_notify) = (
        Arc::new(Notify::new()),
        Arc::new(Notify::new()),
        Arc::new(Notify::new()),
    );
    let (sent, ends, leaves, release, arrived_tx, closed_tx) = (
        Arc::clone(&seen),
        Arc::clone(&finished),
        Arc::clone(&closed),
        Arc::clone(&gate),
        Arc::clone(&arrived),
        Arc::clone(&closed_notify),
    );
    let app = axum::Router::new().fallback(axum::routing::any(
        move |headers: HeaderMap, body: Bytes| {
            read.lock().push(body);
            sent.lock().push(headers);
            arrived_tx.notify_waiters();
            let (ends, leaves, release, closed_tx) = (
                Arc::clone(&ends),
                Arc::clone(&leaves),
                Arc::clone(&release),
                Arc::clone(&closed_tx),
            );
            async move {
                let gone = OnClose(leaves, closed_tx);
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
                    Does::StreamsUntilReleased => {
                        let first = stream::once(async {
                            Ok::<_, std::io::Error>(Bytes::from_static(PIECE.as_bytes()))
                        });
                        let tail = stream::once(async move {
                            let _gone = gone;
                            release.notified().await;
                            ends.fetch_add(1, Ordering::SeqCst);
                            Ok::<_, std::io::Error>(Bytes::from_static(b"data: [DONE]\n\n"))
                        });
                        Body::from_stream(first.chain(tail))
                    }
                    Does::StatesItsUsage => {
                        let usage = stream::iter([Ok(Bytes::from_static(USAGE.as_bytes()))]);
                        Body::from_stream(pieces(1).chain(usage))
                    }
                    Does::StatesAnError => {
                        Body::from("data: {\"error\":{\"message\":\"boom\"}}\n\n")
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
        },
    ));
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
        bodies,
        finished,
        closed,
        gate,
        arrived,
        closed_notify,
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

/// `document()` split by model: `m` keeps the `shadow`, and `*` keeps it only where `any_shadowed`.
fn split_by_model(any_shadowed: bool) -> PolicySpec {
    let mut written = serde_json::to_value(document()).expect("it writes");
    let (mut exact, mut any) = (
        written["bindings"][0].clone(),
        written["bindings"][0].clone(),
    );
    exact["match"] = json!({ "model": "m" });
    any["match"] = json!({ "model": "*" });
    if !any_shadowed {
        any.as_object_mut().expect("object").remove("shadow");
    }
    written["bindings"] = json!([exact, any]);
    serde_json::from_value(written).expect("a policy document")
}

/// A router under `document`, with the engine of its copies as the start makes it.
fn router_under(document: &PolicySpec, workers: Vec<BasicWorker>) -> Router {
    router_under_with_stages(document, workers, |_, _| {})
}

fn router_under_with_stages(
    document: &PolicySpec,
    workers: Vec<BasicWorker>,
    add_stages: impl FnOnce(&mut StageRegistry, &mut StageRegistry),
) -> Router {
    let router = streaming_router_with_registry(Arc::new(engine_registry()), 1024 * 1024, workers);
    wired(router, document, add_stages)
}

/// `router` with its live engine under `document`, and the engine of its copies as the start makes it.
fn wired(
    router: Router,
    document: &PolicySpec,
    add_stages: impl FnOnce(&mut StageRegistry, &mut StageRegistry),
) -> Router {
    let config = RouterConfig::default();
    let mut live_stages = config.stage_table(None);
    let mut copy_stages = config.stage_table(None);
    add_stages(&mut live_stages, &mut copy_stages);
    let spec_of = move |document: &PolicySpec, stages: &StageRegistry| {
        let spec = config.hosted_policy(document, stages);
        spec.expect("the document validates")
    };
    let members = Arc::clone(&router.worker_registry);
    let data = WorkerData::of(members, None, None);
    let (engine, task) = InProcess::start(spec_of(document, &live_stages), data);
    #[expect(
        clippy::disallowed_methods,
        reason = "a case's engine: its task ends with the case's runtime"
    )]
    tokio::spawn(task);
    let policies = &router.policy_registry;
    policies.set_engine(engine);
    if let Some(copied) = document.for_copies() {
        let workers = Arc::clone(&router.worker_registry);
        let specs = Box::new(move |own: &PolicySpec| Ok(spec_of(own, &copy_stages)));
        let copies = Copies::of(copied, specs, workers, None, None);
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

/// The status and response headers of a live answer, after draining its streamed body cleanly.
async fn answered_headers(router: &Router, headers: &HeaderMap) -> (StatusCode, HeaderMap) {
    let answer = chat(router, headers).await;
    let status = answer.status();
    let response_headers = answer.headers().clone();
    let body = tokio::time::timeout(Duration::from_secs(10), answer.into_body().collect()).await;
    let _ = body.expect("the live answer ends").expect("the live body");
    (status, response_headers)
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

fn in_set(url: &str, name: &str) -> BasicWorker {
    built(url, "live").label(SHADOW_LABEL, name).build()
}

/// A router whose `shadow` names no workers, over one live worker and a worker in each set.
fn named_sets(live: &Stub, sets: &[(&str, &Stub)]) -> Router {
    sets_with_a_share(live, sets, 100)
}

fn sets_with_a_share(live: &Stub, sets: &[(&str, &Stub)], percent: u8) -> Router {
    let mut document = document();
    let shadow = document.bindings[0].shadow.as_mut().expect("a shadow");
    (shadow.labels, shadow.percent) = (Vec::new(), Some(percent));
    let sets = sets.iter().map(|(name, stub)| in_set(&stub.url, name));
    let live = std::iter::once(worker(&live.url, "live"));
    router_under(&document, live.chain(sets).collect())
}

#[test]
fn each_set_of_shadow_workers_gets_a_copy_and_none_serves_a_client() {
    let page = page_of(async {
        let [live, new, flags] = [(); 3].map(|()| stub(Does::Answers));
        let (live, new, flags) = (live.await, new.await, flags.await);
        let router = named_sets(&live, &[("new", &new)]);
        let done = |stub: &Stub| stub.finished.load(Ordering::SeqCst);
        let workers = &router.worker_registry;
        let ask = || async {
            let answer = answered(&router, &HeaderMap::new()).await;
            assert_eq!(answer, (StatusCode::OK, whole()));
        };
        ask().await;
        until("the set has its copy", || done(&new) == 1).await;
        workers.register(Arc::new(in_set(&flags.url, "flags")));
        ask().await;
        until("both have theirs", || done(&new) == 2 && done(&flags) == 1).await;
        let copies = copies_of(&router);
        until("they have ended", || free_of(copies, "new").0 == 1024).await;
        workers.remove_by_url(&new.url);
        ask().await;
        until("one is left", || done(&flags) == 2).await;
        assert_eq!((live.seen(), new.seen(), flags.seen()), (3, 2, 2));
        until("every copy has ended", || {
            ["new", "flags"]
                .iter()
                .all(|set| free_of(copies, set).0 == 1024)
        })
        .await;
    });
    assert!(dropped(&page).is_empty(), "{page}");
    for (set, side) in [
        ("new", "live"),
        ("new", "shadow"),
        ("flags", "live"),
        ("flags", "shadow"),
    ] {
        let row = mirror_answer_in(("m", set), side, "ok", 2);
        assert!(page.contains(&row), "{row}\n{page}");
    }
}

fn request_ids(stub: &Stub) -> HashSet<HeaderValue> {
    let seen = stub.seen.lock();
    let ids = seen.iter().map(|sent| sent["x-request-id"].clone());
    ids.collect()
}

/// Sends 60 requests at once, with ids of their own that start with `name`.
async fn ask_sixty(router: &Router, name: &str) {
    let asks = (0..60).map(|request| async move {
        let id = HeaderValue::from_str(&format!("{name}-{request}"));
        let headers = HeaderMap::from_iter([(
            HeaderName::from_static("x-request-id"),
            id.expect("a header value"),
        )]);
        let answer = answered(router, &headers).await;
        assert_eq!(answer, (StatusCode::OK, whole()));
    });
    futures::future::join_all(asks).await;
}

#[test]
fn one_draw_gives_every_set_the_same_requests() {
    let page = page_of(async {
        let [live, new, flags] = [(); 3].map(|()| stub(Does::Answers));
        let (live, new, flags) = (live.await, new.await, flags.await);
        let router = sets_with_a_share(&live, &[("new", &new), ("flags", &flags)], 50);
        ask_sixty(&router, "request").await;
        let copies = copies_of(&router);
        until("the copies have ended", || {
            let free = |set| free_of(copies, set).0 == 1024;
            free("new") && free("flags")
        })
        .await;
        assert_eq!(request_ids(&new), request_ids(&flags));
        assert!((1..60).contains(&new.seen()), "{} of 60", new.seen());
    });
    assert!(dropped(&page).is_empty(), "{page}");
}

#[test]
fn a_gateway_copies_to_so_many_sets_and_drops_the_copies_to_one_more() {
    let page = page_of(async {
        let [live, new, known] = [(); 3].map(|()| stub(Does::Answers));
        let (live, new, known) = (live.await, new.await, known.await);
        let router = named_sets(&live, &[("one-more", &new), ("set-0", &known)]);
        let copies = copies_of(&router);
        // The set that a `shadow` names by `labels` takes no name's place.
        assert_eq!(free(copies).0, 1024);
        for set in 0..MAX_SETS {
            assert_eq!(free_of(copies, &format!("set-{set}")).0, 1024);
        }
        let answer = answered(&router, &HeaderMap::new()).await;
        assert_eq!(answer, (StatusCode::OK, whole()));
        until("the copy to a known set", || known.seen() == 1).await;
        assert_eq!((live.seen(), new.seen()), (1, 0));
    });
    let row = r#"smg_mirror_dropped_total{binding="0",set="one-more",reason="too_many_sets"} 1"#;
    assert_eq!(dropped(&page), [row]);
}

#[test]
fn a_set_gets_every_request_of_as_many_live_workers_as_the_shadow_says() {
    for (count, followed) in [(1, 1), (2, 2), (9, 3)] {
        let page = page_of(async {
            let live = [(); 3].map(|()| stub(Does::Answers));
            let [one, two, three] = live;
            let live = [one.await, two.await, three.await];
            let trial = stub(Does::Answers).await;
            let mut document = document();
            let binding = &mut document.bindings[0];
            binding.labels.clear();
            let shadow = binding.shadow.as_mut().expect("a shadow");
            shadow.labels.clear();
            shadow.live_workers = Some(count);
            let workers = live.iter().map(|stub| worker(&stub.url, "live"));
            let workers = workers.chain([in_set(&trial.url, "new")]);
            let router = router_under(&document, workers.collect());
            let mut ranked: Vec<_> = live.iter().collect();
            ranked.sort_by_key(|stub| smg_worker::registry::url_fingerprint(&stub.url));

            ask_sixty(&router, "first").await;
            let copied = ranked.iter().take(followed);
            let mut copied: HashSet<_> = copied.flat_map(|stub| request_ids(stub)).collect();
            assert!(!copied.is_empty(), "the live workers share the requests");
            until("the set has its copies", || trial.seen() == copied.len()).await;
            assert_eq!(request_ids(&trial), copied, "{count} live workers");

            // Where a followed worker leaves, the next one takes its place.
            router.worker_registry.remove_by_url(&ranked[0].url);
            ask_sixty(&router, "then").await;
            let left = ranked.iter().skip(1).take(followed);
            let then = left.flat_map(|stub| request_ids(stub));
            copied.extend(then.filter(|id| id.as_bytes().starts_with(b"then")));
            until("the set has these too", || trial.seen() == copied.len()).await;
            assert_eq!(request_ids(&trial), copied, "{count} live workers");
        });
        assert!(dropped(&page).is_empty(), "{page}");
    }
}

#[test]
fn a_full_set_keeps_no_copy_from_another_and_a_leaving_client_cuts_all() {
    let page = page_of(async {
        let [live, full, free, last] = [
            Does::NeverEnds,
            Does::Answers,
            Does::NeverEnds,
            Does::NeverEnds,
        ]
        .map(stub);
        let (live, full, free, last) = (live.await, full.await, free.await, last.await);
        let router = named_sets(&live, &[("full", &full), ("free", &free), ("last", &last)]);
        let held = hold_in(copies_of(&router), "full", 1024, 0);
        let answer = chat(&router, &HeaderMap::new()).await;
        until("two copies fly", || free.seen() + last.seen() == 2).await;
        drop(answer);
        until("both are cut", || {
            [&free, &last]
                .iter()
                .all(|stub| stub.closed.load(Ordering::SeqCst) == 1)
        })
        .await;
        assert_eq!(full.seen(), 0);
        drop(held);
    });
    let row = r#"smg_mirror_dropped_total{binding="0",set="full",reason="too_many"} 1"#;
    assert_eq!(dropped(&page), [row]);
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

fn mirror_answer(side: &str, outcome: &str, count: u32) -> String {
    mirror_answer_in(("m", ""), side, outcome, count)
}

fn mirror_count(family: &str, side: &str, count: u32) -> String {
    mirror_count_in(("m", ""), family, side, count)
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
fn a_shadow_stream_ends_when_its_handle_rejoins_without_cutting_the_live_stream() {
    use smg_worker::{
        dispatch::DrainState::{Drained, Stopped},
        test_support::tracked_http_gate,
    };

    for named in [false, true] {
        page_of(async {
            let (live, trial) = (stub(Does::NeverEnds).await, stub(Does::NeverEnds).await);
            let router = if named {
                named_sets(&live, &[("trial", &trial)])
            } else {
                two_sets(&live, &trial.url)
            };
            let registry = &router.worker_registry;
            let trial_worker = registry.get_by_url(&trial.url).unwrap();
            let gate_of_trial = || {
                let snapshot = if named {
                    Arc::clone(&registry.shadow_sets("m").unwrap()["trial"])
                } else {
                    registry.get_routing_snapshot("m")
                };
                Arc::clone(tracked_http_gate(snapshot.routing(), &trial_worker))
            };
            let gate = gate_of_trial();
            let mut body = chat(&router, &HeaderMap::new()).await.into_body();
            body.frame().await.unwrap().unwrap();
            until("the shadow send reaches its worker", || trial.seen() == 1).await;

            worker_drain::rejoin(registry, &trial.url);
            let successor = gate_of_trial();
            assert_eq!(gate.state(), Stopped);
            assert!(successor.try_reserve().is_some());

            until("the old registration's shadow is cut", || {
                gate.state() == Drained && trial.closed.load(Ordering::SeqCst) == 1
            })
            .await;
            assert_eq!(live.closed.load(Ordering::SeqCst), 0);
            assert_eq!(trial.seen(), 1);
            drop(body);
        });
    }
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
        bodies: Arc::default(),
        finished,
        closed,
        gate,
        arrived: Arc::new(Notify::new()),
        closed_notify: Arc::new(Notify::new()),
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
fn a_copy_that_ends_writes_its_figures_under_the_live_requests_id() {
    let (unknown, stated) = ([None; 3], [Some(7), Some(4), Some(9)]);
    for (does, status, outcome, timed, tokens) in [
        (Some(Does::StatesItsUsage), 200, "ok", [true, true], stated),
        (Some(Does::Answers), 200, "ok", [true, true], unknown),
        (
            Some(Does::StatesAnError),
            200,
            "error",
            [false, false],
            unknown,
        ),
        (Some(Does::Refuses), 503, "error", [false, false], unknown),
        // A set by `labels` has no name, and here no worker either.
        (None, 502, "error", [false, false], unknown),
    ] {
        let written = generation_lines();
        page_of(async {
            let live = stub(Does::StatesItsUsage).await;
            let trial = stub(does.unwrap_or(Does::Answers)).await;
            let dead = "http://127.0.0.1:1";
            let (router, set, worker) = match does {
                Some(_) => (named_sets(&live, &[("new", &trial)]), "new", &*trial.url),
                None => (two_sets(&live, dead), "", dead),
            };
            let caller = tenant().with_extension(RequestId("request-1".to_owned()));
            let answer = chat_of(&router, &HeaderMap::new(), &caller).await;
            answer.into_body().collect().await.expect("the live body");
            let ended = || free_of(copies_of(&router), set).0 == 1024;
            until("the copy has ended", ended).await;

            let mut lines = written.read();
            lines.sort_by_key(|line| line["message"] != "generation finished");
            let [live, copy] = &lines[..] else {
                panic!("{does:?}: one line for each side: {lines:?}");
            };
            assert_eq!(live["request_id"], "request-1");
            assert_eq!(copy["message"], "copy finished");
            for (field, value) in [
                ("request_id", json!("request-1")),
                ("model", json!("m")),
                ("endpoint", json!("chat")),
                ("worker", json!(worker)),
                ("status", json!(status)),
                ("outcome", json!(outcome)),
                ("set", json!(Some(set).filter(|set| !set.is_empty()))),
            ] {
                assert_eq!(copy[field], value, "{does:?}: {field}");
            }
            let times = ["ttft_us", "duration_us"].map(|field| copy[field].is_u64());
            assert_eq!(times, timed, "{copy}");
            let counts = ["input_tokens", "cached_tokens", "output_tokens"];
            assert_eq!(counts.map(|field| copy[field].as_u64()), tokens, "{copy}");
        });
    }
}

#[test]
fn a_collected_copys_line_has_the_tokens_of_a_body_within_the_bound() {
    let usage = json!({
        "prompt_tokens": 7,
        "completion_tokens": 9,
        "prompt_tokens_details": { "cached_tokens": 4 },
    });
    let long = "a".repeat(80 << 10);
    let sample = |made: u32| json!({ "text": "a", "meta_info": { "prompt_tokens": 7, "completion_tokens": made } });
    for (endpoint, body, outcome, tokens) in [
        (
            "chat",
            json!({ "choices": [], "usage": usage }),
            "ok",
            [Some(7), Some(4), Some(9)],
        ),
        (
            "chat",
            json!({ "error": { "message": "boom" }, "usage": usage }),
            "error",
            [Some(7), Some(4), Some(9)],
        ),
        (
            "chat",
            json!({ "error": { "message": long }, "usage": usage }),
            "ok",
            [None; 3],
        ),
        (
            "generate",
            json!([sample(9), sample(2)]),
            "ok",
            [Some(7), None, Some(11)],
        ),
    ] {
        let written = generation_lines();
        page_of(async {
            let (live, trial) = (
                stub(Does::AnswersJson).await,
                json_stub(body.to_string()).await,
            );
            let router = two_sets(&live, &trial.url);
            let caller = tenant().with_extension(RequestId("request-1".to_owned()));
            let status = if endpoint == "chat" {
                let asked =
                    json!({ "model": "m", "messages": [{ "role": "user", "content": "a" }] });
                let asked = serde_json::from_value(asked).expect("a chat request");
                let answer = router.route_chat(None, &caller, Arc::new(asked), "m").await;
                answer.status()
            } else {
                let asked = json!({ "model": "m", "text": "a", "sampling_params": { "n": 2 } });
                let asked: GenerateRequest = serde_json::from_value(asked).expect("a request");
                let answer = router.route_generate(None, &caller, asked, "m").await;
                answer.status()
            };
            assert_eq!(status, StatusCode::OK);
            until("the copy has ended", || free(copies_of(&router)).0 == 1024).await;
        });
        let lines = written.read();
        let copy = lines.iter().find(|line| line["message"] == "copy finished");
        let copy = copy.expect("the copy's line");
        assert_eq!(copy["endpoint"], endpoint, "{copy}");
        assert_eq!(copy["outcome"], outcome, "{copy}");
        assert_eq!(copy["duration_us"].is_u64(), outcome == "ok", "{copy}");
        let counts = ["input_tokens", "cached_tokens", "output_tokens"];
        assert_eq!(counts.map(|field| copy[field].as_u64()), tokens, "{copy}");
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
    // 256 KiB left in the set's `bytes` admits 3 collected copies (~64.1 KiB each) and drops the
    // 4th at admission before judging, returning every permit once the 3 finish.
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
        copies.send(
            copies.sets((0, true), "m"),
            (0, 0),
            (2, Some(false)),
            policies,
            &mut live_guard,
            || {
                Some(RequestCopy {
                    is_stream: false,
                    ..copy_for("m")
                })
            },
        );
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
    timed_out: Arc<AtomicBool>,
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
        let (paused, timed_out, stop) = (
            Arc::new(AtomicBool::new(false)),
            Arc::new(AtomicBool::new(false)),
            Arc::new(AtomicBool::new(false)),
        );
        let (release_tx, release_rx) = mpsc::channel();
        let (paused_c, timed_out_c, stop_c) = (
            Arc::clone(&paused),
            Arc::clone(&timed_out),
            Arc::clone(&stop),
        );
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
            match release_rx.recv_timeout(Duration::from_secs(5)) {
                Ok(()) => {
                    let _ = write_piece(&mut stream, &suffix);
                    if chunked {
                        let _ = stream.write_all(b"0\r\n\r\n");
                    }
                }
                Err(mpsc::RecvTimeoutError::Timeout) => {
                    timed_out_c.store(true, Ordering::SeqCst);
                }
                Err(mpsc::RecvTimeoutError::Disconnected) => {}
            }
        });
        Self {
            url: format!("http://{address}"),
            paused,
            timed_out,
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
    // while pending, and holds only its 64 KiB inspection charge from the set's `bytes`.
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

fn sized_json(exact_len: usize) -> String {
    let base = r#"{"choices":[{"message":{"content":""}}]}"#;
    assert!(exact_len >= base.len());
    format!(
        r#"{{"choices":[{{"message":{{"content":"{}"}}}}]}}"#,
        "a".repeat(exact_len - base.len())
    )
}

#[test]
fn collected_inspect_bound_is_inclusive_and_symmetric_at_64_kib() {
    let bound = 64 << 10;
    let small = sized_json(64);
    let under = sized_json(bound - 1);
    let exact = sized_json(bound);
    let over = sized_json(bound + 1);

    // At bound - 1 and exact bound (fixed Content-Length and chunked without Content-Length): compared.
    for (label, live_body, shadow_body, chunked) in [
        ("under_fixed", under.clone(), under, false),
        ("exact_fixed", exact.clone(), exact.clone(), false),
        ("exact_chunked", exact.clone(), exact, true),
    ] {
        let mut chunked_srv = chunked
            .then(|| GatedCollectedServer::start_chunked(shadow_body.as_bytes().to_vec(), vec![]));
        if let Some(s) = chunked_srv.as_mut() {
            s.release();
        }
        let page = page_of(async {
            let live = json_stub(live_body).await;
            let fixed = (!chunked).then_some(shadow_body);
            let trial = match fixed {
                Some(b) => Some(json_stub(b).await),
                None => None,
            };
            let trial_url = trial.as_ref().map_or_else(
                || chunked_srv.as_ref().expect("srv").url.as_str(),
                |s| s.url.as_str(),
            );
            let router = two_sets(&live, trial_url);
            assert_eq!(collected_chat(&router).await.status(), StatusCode::OK);
            until("copy freed", || {
                free(copies_of(&router)) == (1024, 64 << 20)
            })
            .await;
        });
        assert!(dropped(&page).is_empty(), "{label}:\n{page}");
        assert_eq!(
            mirror_rows(&page, "smg_mirror_answers_total{"),
            [
                mirror_answer("live", "ok", 1),
                mirror_answer("shadow", "ok", 1),
            ],
            "{label}"
        );
        assert_eq!(
            mirror_rows(&page, "smg_mirror_duration_seconds_count{").len(),
            2,
            "{label}"
        );
        drop(chunked_srv);
    }

    // At bound + 1 on live alone, shadow alone (fixed and chunked), and both: skipped once.
    for (label, live_body, shadow_body, chunked) in [
        ("over_live_only", over.clone(), small.clone(), false),
        ("over_shadow_fixed", small.clone(), over.clone(), false),
        ("over_shadow_chunked", small, over.clone(), true),
        ("over_both", over.clone(), over, false),
    ] {
        let mut chunked_srv = chunked
            .then(|| GatedCollectedServer::start_chunked(shadow_body.as_bytes().to_vec(), vec![]));
        if let Some(s) = chunked_srv.as_mut() {
            s.release();
        }
        let page = page_of(async {
            let live = json_stub(live_body).await;
            let fixed = (!chunked).then_some(shadow_body);
            let trial = match fixed {
                Some(b) => Some(json_stub(b).await),
                None => None,
            };
            let trial_url = trial.as_ref().map_or_else(
                || chunked_srv.as_ref().expect("srv").url.as_str(),
                |s| s.url.as_str(),
            );
            let router = two_sets(&live, trial_url);
            assert_eq!(collected_chat(&router).await.status(), StatusCode::OK);
            until("copy freed", || {
                free(copies_of(&router)) == (1024, 64 << 20)
            })
            .await;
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
        drop(chunked_srv);
    }
}

#[test]
fn oversized_live_paired_with_shadow_drop_counts_only_one_drop_reason() {
    let big = sized_json((64 << 10) + 1);

    // Oversized live 200 paired with shadow timeout -> send_failed alone (not answer_too_large too).
    let page = page_of(async {
        let (live, trial) = (json_stub(big.clone()).await, stub(Does::NeverAnswers).await);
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
            .expect("trial");
        assert!(!w.is_available(), "504 must open trial breaker");
    });
    assert_eq!(dropped(&page), [dropped_as("send_failed", 1)]);
    assert!(mirror_rows(&page, "smg_mirror_answers_total{").is_empty());

    // Oversized live 200 paired with mid-flight shadow worker replacement -> worker_changed alone.
    let page = page_of(async {
        let (live, trial) = (json_stub(big).await, stub(Does::AnswersWhenReleased).await);
        let made = |lane: &str| built(&trial.url, lane).circuit_breaker_config(one_failure_opens());
        let router = router_under(
            &document(),
            vec![worker(&live.url, "live"), made("trial").build()],
        );
        assert_eq!(collected_chat(&router).await.status(), StatusCode::OK);
        until("copy sent to trial", || trial.seen() == 1).await;
        router
            .worker_registry
            .register_or_replace(Arc::new(made("live").build()));
        trial.gate.notify_one();
        until("copy freed", || {
            free(copies_of(&router)) == (1024, 64 << 20)
        })
        .await;
        let now = router
            .worker_registry
            .get_by_url(&trial.url)
            .expect("worker");
        assert!(now.is_available());
    });
    assert_eq!(dropped(&page), [dropped_as("worker_changed", 1)]);
    assert!(mirror_rows(&page, "smg_mirror_answers_total{").is_empty());
}

#[test]
fn oversized_collected_threshold_survives_live_too_large_and_shadow_reset() {
    let over = sized_json((64 << 10) + 1);

    // Live 200 hitting max_payload_size == 64 KiB still skips comparison as answer_too_large.
    let page = page_of(async {
        let (live, trial) = (json_stub(over).await, stub(Does::AnswersJson).await);
        let router = streaming_router_with_registry(
            Arc::new(engine_registry()),
            64 << 10,
            vec![worker(&live.url, "live"), worker(&trial.url, "trial")],
        );
        let router = wired(router, &document(), |_, _| {});

        assert_eq!(
            collected_chat(&router).await.status(),
            StatusCode::BAD_GATEWAY
        );
        until("copy freed", || {
            free(copies_of(&router)) == (1024, 64 << 20)
        })
        .await;
    });
    assert_eq!(dropped(&page), [dropped_as("answer_too_large", 1)]);
    assert!(mirror_rows(&page, "smg_mirror_answers_total{").is_empty());

    // Shadow 200 chunked >64 KiB then reset before EOF skips comparison and records send_failed.
    let page = page_of(async {
        let live = stub(Does::AnswersJson).await;
        let server = GatedCollectedServer::start_chunked(vec![b'a'; 70 << 10], b"tail".to_vec());
        let trial_url = server.url.clone();
        let trial_w = built(&trial_url, "trial")
            .circuit_breaker_config(one_failure_opens())
            .build();
        let router = router_under(&document(), vec![worker(&live.url, "live"), trial_w]);
        assert_eq!(collected_chat(&router).await.status(), StatusCode::OK);
        until("shadow server wrote >64 KiB and paused", || {
            server.paused.load(Ordering::SeqCst)
        })
        .await;
        drop(server);
        until("copy freed", || {
            free(copies_of(&router)) == (1024, 64 << 20)
        })
        .await;
        let w = router
            .worker_registry
            .get_by_url(&trial_url)
            .expect("trial");
        assert!(!w.is_available(), "mid-body reset must open trial breaker");
    });
    assert_eq!(dropped(&page), [dropped_as("send_failed", 1)]);
    assert!(mirror_rows(&page, "smg_mirror_answers_total{").is_empty());
}

#[test]
fn oversized_shadow_replaced_mid_flight_skips_comparison_and_counts_worker_changed() {
    // Small live 200 paired with a shadow stalled after the reader crosses 64 KiB, then replaced
    // mid-flight: replacement cancels the read before the gate expires, with no comparison.
    let page = page_of(async {
        let mut server =
            GatedCollectedServer::start_chunked(vec![b'a'; 70 << 10], b"tail".to_vec());
        let trial_url = server.url.clone();
        let router = router_under(&document(), vec![worker(&trial_url, "trial")]);
        let copies = copies_of(&router);
        let sets = copies.sets((0, true), "m");
        let body = Bytes::from_static(
            br#"{"model":"m","stream":false,"messages":[{"role":"user","content":"hello"}]}"#,
        );
        let mut slot = None;
        copies.send(
            sets,
            (0, 0),
            (body.len(), Some(false)),
            &router.policy_registry,
            &mut slot,
            || {
                Some(RequestCopy {
                    body: body.clone(),
                    is_stream: false,
                    ..copy_for("m")
                })
            },
        );
        let mirror = slot.expect("live mirror");
        until("shadow reader crossed 64 KiB", || is_oversized(&mirror)).await;
        mirror.finish(("ok", Some((None, Duration::from_millis(1)))));
        router
            .worker_registry
            .register_or_replace(Arc::new(built(&trial_url, "live").build()));
        until("copy freed after worker replacement", || {
            free(copies) == (1024, 64 << 20)
        })
        .await;
        assert!(
            !server.timed_out.load(Ordering::SeqCst),
            "worker replacement must cancel the stalled copy before the server gate expires"
        );
        server.release();
        drop(server);
    });
    assert_eq!(dropped(&page), [dropped_as("worker_changed", 1)]);
    assert!(mirror_rows(&page, "smg_mirror_answers_total{").is_empty());
}

#[test]
fn chunked_live_response_over_64_kib_skips_comparison_on_ok_and_too_large() {
    let over = sized_json((64 << 10) + 1);

    // Chunked live 200 (no Content-Length) of 65,537 B on the Ok path skips comparison.
    let mut live_ok = GatedCollectedServer::start_chunked(over.as_bytes().to_vec(), vec![]);
    live_ok.release();
    let page = page_of(async {
        let trial = stub(Does::AnswersJson).await;
        let router = router_under(
            &document(),
            vec![worker(&live_ok.url, "live"), worker(&trial.url, "trial")],
        );
        assert_eq!(collected_chat(&router).await.status(), StatusCode::OK);
        until("copy freed", || {
            free(copies_of(&router)) == (1024, 64 << 20)
        })
        .await;
    });
    drop(live_ok);
    assert_eq!(dropped(&page), [dropped_as("answer_too_large", 1)]);
    assert!(mirror_rows(&page, "smg_mirror_answers_total{").is_empty());

    // Chunked live 200 (no Content-Length) of 65,537 B with 64 KiB payload cap and retries off:
    // client still gets 502 and only `answer_too_large` is recorded.
    let mut live_cap = GatedCollectedServer::start_chunked(over.into_bytes(), vec![]);
    live_cap.release();
    let page = page_of(async {
        let trial = stub(Does::AnswersJson).await;
        let mut router = streaming_router_with_registry(
            Arc::new(engine_registry()),
            64 << 10,
            vec![worker(&live_cap.url, "live"), worker(&trial.url, "trial")],
        );
        router.retry_config.max_retries = 1;
        let router = wired(router, &document(), |_, _| {});

        assert_eq!(
            collected_chat(&router).await.status(),
            StatusCode::BAD_GATEWAY
        );
        until("copy freed", || {
            free(copies_of(&router)) == (1024, 64 << 20)
        })
        .await;
    });
    drop(live_cap);
    assert_eq!(dropped(&page), [dropped_as("answer_too_large", 1)]);
    assert!(mirror_rows(&page, "smg_mirror_answers_total{").is_empty());
}

#[test]
fn in_bound_marked_batch_shadow_answer_is_judged_with_bounded_allocation() {
    let mut marked = String::with_capacity(61_000);
    marked.push_str(r#"[{"error":"x"}"#);
    for _ in 0..20_000 {
        marked.push_str(",{}");
    }
    marked.push(']');
    assert!(marked.len() <= (64 << 10));

    let allocated = parking_lot::Mutex::new(None);
    let page = page_of(async {
        let (live, trial) = (stub(Does::AnswersJson).await, json_stub(marked).await);
        let router = two_sets(&live, &trial.url);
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
            bytes < 12 << 20,
            "60 KiB marked batch inspection must stay bounded ({bytes} B allocated)"
        );
    }
    assert!(dropped(&page).is_empty(), "{page}");
    assert_eq!(
        mirror_rows(&page, "smg_mirror_answers_total{"),
        [
            mirror_answer("live", "ok", 1),
            mirror_answer("shadow", "error", 1),
        ]
    );
}

#[test]
fn collected_comparison_is_independent_across_named_shadow_sets() {
    let small = sized_json(64);
    let over = sized_json((64 << 10) + 1);

    // Small live + one small set + one oversized set: small set compares cleanly while big set skips.
    let page = page_of(async {
        let (live, small_s, big_s) = (
            json_stub(small.clone()).await,
            json_stub(small.clone()).await,
            json_stub(over.clone()).await,
        );
        let router = named_sets(&live, &[("small", &small_s), ("big", &big_s)]);
        assert_eq!(collected_chat(&router).await.status(), StatusCode::OK);
        until("both sets freed", || {
            let c = copies_of(&router);
            free_of(c, "small") == (1024, 64 << 20) && free_of(c, "big") == (1024, 64 << 20)
        })
        .await;
        assert_eq!((live.seen(), small_s.seen(), big_s.seen()), (1, 1, 1));
    });
    assert_eq!(
        dropped(&page),
        [r#"smg_mirror_dropped_total{binding="0",set="big",reason="answer_too_large"} 1"#]
    );
    assert_eq!(
        mirror_rows(&page, "smg_mirror_answers_total{"),
        [
            mirror_answer_in(("m", "small"), "live", "ok", 1),
            mirror_answer_in(("m", "small"), "shadow", "ok", 1),
        ]
    );

    // Oversized live + two small sets: each set skips independently under its own set label.
    let page = page_of(async {
        let (live, a, b) = (
            json_stub(over).await,
            json_stub(small.clone()).await,
            json_stub(small).await,
        );
        let router = named_sets(&live, &[("a", &a), ("b", &b)]);
        assert_eq!(collected_chat(&router).await.status(), StatusCode::OK);
        until("both sets freed", || {
            let c = copies_of(&router);
            free_of(c, "a") == (1024, 64 << 20) && free_of(c, "b") == (1024, 64 << 20)
        })
        .await;
    });
    let mut got = dropped(&page);
    got.sort_unstable();
    assert_eq!(
        got,
        [
            r#"smg_mirror_dropped_total{binding="0",set="a",reason="answer_too_large"} 1"#,
            r#"smg_mirror_dropped_total{binding="0",set="b",reason="answer_too_large"} 1"#,
        ]
    );
    assert!(mirror_rows(&page, "smg_mirror_answers_total{").is_empty());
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
        copies.send(
            copies.sets((0, true), "m"),
            (0, 0),
            (2, Some(true)),
            policies,
            &mut live_guard,
            || Some(copy_for("m")),
        );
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
        edit: 0,
        route: "/v1/chat/completions",
        headers: HeaderMap::new(),
        body: Bytes::from_static(b"{}"),
        grpc: None,
        routing: Arc::default(),
        rid: None,
        stated: placement::Stated::nothing(),
        is_stream: true,
        hides_first_token: false,
        samples: 1,
        logged_id: None,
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
        copies.send(
            copies.sets((0, true), "m"),
            (0, 0),
            (2, Some(true)),
            policies,
            &mut first,
            || Some(copy_for("m")),
        );
        workers.register_or_replace(Arc::new(worker(&trial.url, "live")));
        until("the copy is dropped", || free(copies).0 == 1024).await;
        assert_eq!(trial.seen(), 0);
        drop(first);

        // It runs when its worker moves.
        workers.register_or_replace(Arc::new(worker(&trial.url, "trial")));
        let mut second = None;
        copies.send(
            copies.sets((0, true), "m"),
            (0, 0),
            (2, Some(true)),
            policies,
            &mut second,
            || Some(copy_for("m")),
        );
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
    let picture = |source: Value| json!({ "messages": [{ "role": "user", "content": [{ "type": "image", "source": source }] }] });
    let held = json!({ "type": "base64", "media_type": "image/png", "data": "AA==" });
    let remote = json!({ "type": "url", "url": "https://files.example/a?signature=s" });
    let own = json!({ "name": "Bash", "input_schema": { "type": "object" } });
    for (more, copied) in [
        (json!({ "mcp_servers": [server] }), false),
        (json!({ "tools": [own, search] }), false),
        (picture(remote), false),
        (json!({ "x_new": "y" }), false),
        (
            json!({ "tools": [own], "metadata": { "user_id": "u" } }),
            true,
        ),
        (picture(held), true),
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
    let document = split_by_model(true);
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
fn a_model_less_generate_is_copied_when_one_model_is_served() {
    let page = page_of(async {
        let (live, trial) = (stub(Does::Answers).await, stub(Does::Answers).await);
        let router = router_under(
            &split_by_model(false),
            vec![worker(&live.url, "live"), worker(&trial.url, "trial")],
        );
        let request: GenerateRequest = serde_json::from_value(json!({
            "text": "hello",
            "stream": true
        }))
        .expect("a generate request");
        let answer = router
            .route_typed_request(None, None, request, "/generate", UNKNOWN_MODEL_ID)
            .await;
        assert_eq!(answer.status(), StatusCode::OK);
        let _ = answer.into_body().collect().await.expect("live body");
        until("copy finished", || {
            trial.finished.load(Ordering::SeqCst) == 1
                && free(copies_of(&router)) == (1024, 64 << 20)
        })
        .await;
        assert_eq!((live.seen(), trial.seen()), (1, 1));
        let copied: Value = serde_json::from_slice(&trial.bodies.lock()[0]).expect("a JSON body");
        assert_eq!(copied["model"], "m", "a copy by `labels` names it too");
    });
    assert!(dropped(&page).is_empty(), "{page}");
    assert_eq!(
        mirror_rows(&page, "smg_mirror_answers_total{"),
        [
            mirror_answer("live", "ok", 1),
            mirror_answer("shadow", "ok", 1)
        ]
    );
}

#[test]
fn a_copy_to_a_set_by_name_names_the_model_that_its_request_leaves_out() {
    let page = page_of(async {
        let [live, new, wide] = [(); 3].map(|()| stub(Does::Answers));
        let (live, new, wide) = (live.await, new.await, wide.await);
        let router = named_sets(&live, &[("new", &new)]);
        let both = built(&wide.url, "live").models(vec![ModelCard::new("n"), ModelCard::new("m")]);
        let both = both.label(SHADOW_LABEL, "wide").build();
        router.worker_registry.register(Arc::new(both));
        let unnamed: GenerateRequest =
            serde_json::from_value(json!({ "text": "no model" })).expect("a generate request");
        let unknown: ChatCompletionRequest = serde_json::from_value(json!({
            "model": UNKNOWN_MODEL_ID,
            "messages": [{ "role": "user", "content": "hello" }],
        }))
        .expect("a chat request");
        let answers = [
            router
                .route_typed_request(None, None, unnamed, "/generate", UNKNOWN_MODEL_ID)
                .await,
            router
                .route_typed_request(
                    None,
                    None,
                    unknown,
                    "/v1/chat/completions",
                    UNKNOWN_MODEL_ID,
                )
                .await,
        ];
        for answer in answers {
            assert_eq!(answer.status(), StatusCode::OK);
            let _ = answer.into_body().collect().await.expect("live body");
        }
        until("each set has both copies", || {
            (new.seen(), wide.seen()) == (2, 2)
        })
        .await;
        let models = |stub: &Stub| {
            let bodies = stub.bodies.lock();
            let mut models: Vec<_> = bodies
                .iter()
                .map(|body| {
                    let text = std::str::from_utf8(body).expect("text");
                    let body: Value = serde_json::from_str(text).expect("a JSON body");
                    (text.matches("\"model\":").count(), body["model"].clone())
                })
                .collect();
            models.sort_by_key(|(named, _)| *named);
            models
        };
        assert_eq!(
            models(&live),
            [(0, Value::Null), (1, json!(UNKNOWN_MODEL_ID))]
        );
        for set in [&new, &wide] {
            assert_eq!(models(set), [(1, json!("m")), (1, json!("m"))]);
        }
    });
    assert!(dropped(&page).is_empty(), "{page}");
}

#[test]
fn a_copy_takes_the_room_to_add_a_model_at_once_and_then_gives_it_back() {
    let page = page_of(async {
        let (live, new) = (stub(Does::Answers).await, stub(Does::NeverAnswers).await);
        let router = named_sets(&live, &[("new", &new)]);
        let copies = copies_of(&router);
        let send = || async {
            let request = serde_json::from_value(json!({ "text": "hello" }));
            let request: GenerateRequest = request.expect("a generate request");
            let sent =
                router.route_typed_request(None, None, request, "/generate", UNKNOWN_MODEL_ID);
            let answer = sent.await;
            assert_eq!(answer.status(), StatusCode::OK);
            let _ = answer.into_body().collect().await.expect("live body");
        };
        let leave = |bytes: usize| {
            let others = u32::try_from(free_of(copies, "new").1 - bytes).expect("bytes");
            hold_in(copies, "new", 0, others)
        };
        send().await;
        until("the copy is sent", || new.seen() == 1).await;
        const INSPECT: usize = 64 << 10;
        let body = live.bodies.lock()[0].len();
        let named = new.bodies.lock()[0].len();
        assert_eq!(
            free_of(copies, "new").1,
            (64 << 20) - named - INSPECT,
            "a sent collected copy holds the body it sent plus its 64 KiB inspection reserve"
        );
        let others = leave(body + named + INSPECT);
        send().await;
        until("a copy with just enough room is sent", || new.seen() == 2).await;
        drop(others);
        let _others = leave(body + named + INSPECT - 1);
        let mut last = std::pin::pin!(send());
        assert!(futures::poll!(&mut last).is_pending());
        assert_eq!(
            free_of(copies, "new"),
            (1022, body + named + INSPECT - 1),
            "a copy with a byte too little is dropped before its task starts"
        );
        last.await;
        assert_eq!((live.seen(), new.seen()), (3, 2));
    });
    let row = r#"smg_mirror_dropped_total{binding="0",set="new",reason="too_many_bytes"} 1"#;
    assert_eq!(dropped(&page), [row], "{page}");
}

#[test]
fn a_model_less_generate_stays_unjudged_on_an_untagged_fleet() {
    let page = page_of(async {
        let (live, trial) = (stub(Does::Answers).await, stub(Does::Answers).await);
        let live_w = built(&live.url, "live")
            .models(vec![ModelCard::new(UNKNOWN_MODEL_ID)])
            .build();
        let trial_w = built(&trial.url, "trial")
            .models(vec![ModelCard::new(UNKNOWN_MODEL_ID)])
            .build();
        let router = router_under(&document(), vec![live_w, trial_w]);
        let request: GenerateRequest =
            serde_json::from_value(json!({ "text": "hello" })).expect("a generate request");
        let answer = router
            .route_typed_request(None, None, request, "/generate", UNKNOWN_MODEL_ID)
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

#[test]
fn an_igw_request_that_names_no_model_is_copied_when_one_model_is_served() {
    let page = page_of(async {
        let (live, trial) = (stub(Does::Answers).await, stub(Does::Answers).await);
        let config = RouterConfig {
            grand_central: true,
            enable_igw: true,
            policy_spec: Some(split_by_model(false)),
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
        let request: GenerateRequest = serde_json::from_value(json!({
            "text": "hello",
            "stream": true
        }))
        .expect("a generate request");
        let answer = gateway
            .route_generate(None, &tenant(), request, UNKNOWN_MODEL_ID)
            .await;
        assert_eq!(answer.status(), StatusCode::OK);
        let _ = answer.into_body().collect().await.expect("live body");
        let copies = ctx
            .policy_registry
            .copies
            .get()
            .expect("the copies' engine");
        until("copy finished", || {
            trial.finished.load(Ordering::SeqCst) == 1 && free(copies) == (1024, 64 << 20)
        })
        .await;
        assert_eq!((live.seen(), trial.seen()), (1, 1));
    });
    assert!(dropped(&page).is_empty(), "{page}");
    assert_eq!(
        mirror_rows(&page, "smg_mirror_answers_total{"),
        [
            mirror_answer("live", "ok", 1),
            mirror_answer("shadow", "ok", 1)
        ]
    );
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

#[test]
fn an_alias_to_unknown_gets_no_copy_when_its_worker_leaves_before_placement() {
    let page = page_of(async {
        let (live, trial) = (stub(Does::Answers).await, stub(Does::Answers).await);
        let aliased_url = "http://127.0.0.1:1";
        let aliased = built(aliased_url, "live")
            .models(vec![ModelCard::new(UNKNOWN_MODEL_ID).with_alias("a")])
            .build();
        let router = router_under(
            &split_by_model(false),
            vec![
                worker(&live.url, "live"),
                worker(&trial.url, "trial"),
                aliased,
            ],
        );
        let request: GenerateRequest = serde_json::from_value(json!({
            "model": "a",
            "text": "hello"
        }))
        .expect("a generate request");
        // Constructing the future resolves alias `a` to `unknown` before placement runs.
        let answer = router.route_typed_request(None, None, request, "/generate", "a");
        assert!(router.worker_registry.remove_by_url(aliased_url).is_some());
        assert_eq!(answer.await.status(), StatusCode::OK);
        until("no copy is in flight", || {
            free(copies_of(&router)) == (1024, 64 << 20)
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
    let mut document: PolicySpec = serde_json::from_value(written).expect("a policy document");
    let mut headers = HeaderMap::new();
    headers.insert("x-worker", HeaderValue::from_static("0"));
    assert_not_copied("refused", &document, &headers, &tenant(), |worker, _| {
        worker.build()
    });

    // A set's own list has a worker with that number too, and it is another one.
    let shadow = document.bindings[0].shadow.as_mut().expect("a shadow");
    (shadow.labels, shadow.percent) = (Vec::new(), Some(100));
    let page = page_of(async {
        let (live, new) = (stub(Does::Answers).await, stub(Does::Answers).await);
        let workers = vec![worker(&live.url, "live"), in_set(&new.url, "new")];
        let router = router_under(&document, workers);
        let answer = answered(&router, &headers).await;
        assert_eq!(answer, (StatusCode::OK, whole()));
        until("the copy has ended", || {
            free_of(copies_of(&router), "new").0 == 1024
        })
        .await;
        assert_eq!((live.seen(), new.seen()), (1, 0));
    });
    let row = r#"smg_mirror_dropped_total{binding="0",set="new",reason="refused"} 1"#;
    assert_eq!(dropped(&page), [row]);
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
            copies.send(
                copies.sets((0, true), "m"),
                (0, 0),
                (EACH, Some(true)),
                policies,
                &mut slot,
                || {
                    held.fetch_add(EACH, Ordering::SeqCst);
                    let body = Bytes::from_owner(Counted(vec![b'a'; EACH], Arc::clone(&held)));
                    Some(RequestCopy {
                        body,
                        ..copy_for("m")
                    })
                },
            );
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
fn a_fenced_live_send_starts_no_copy() {
    let page = page_of(async {
        let (live, trial) = (stub(Does::Answers).await, stub(Does::Answers).await);
        let router = two_sets(&live, &trial.url);
        let registry = Arc::clone(&router.worker_registry);
        let url = live.url.clone();
        let answer = binding::before_reserve(
            move || smg_worker::test_support::fence_http(&registry, &url),
            chat(&router, &HeaderMap::new()),
        )
        .await;
        assert_eq!(extract_error_code_from_response(&answer), "worker_draining");
        assert_eq!((live.seen(), trial.seen()), (0, 0));
        assert_eq!(free(copies_of(&router)).0, 1024);
    });
    assert!(dropped(&page).is_empty(), "{page}");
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
fn a_late_shadow_failure_does_not_charge_a_successor_registration() {
    for reuse_handle in [false, true] {
        let written = generation_lines();
        let page = page_of(async {
            let (live, trial) = (stub(Does::Answers).await, stub(Does::FailsLate).await);
            let made = |lane| built(&trial.url, lane).circuit_breaker_config(one_failure_opens());
            let workers = vec![worker(&live.url, "live"), made("trial").build()];
            let router = router_under(&document(), workers);
            let caller = tenant().with_extension(RequestId("request-1".to_owned()));
            let live_answer = chat_of(&router, &HeaderMap::new(), &caller).await;
            assert_eq!(live_answer.status(), StatusCode::OK);
            until("the copy is sent", || trial.seen() == 1).await;
            // Replace before releasing the trial's 500, ahead of the registry watch's next tick.
            let workers = &router.worker_registry;
            if reuse_handle {
                worker_drain::rejoin(workers, &trial.url);
            } else {
                workers.register_or_replace(Arc::new(made("live").build()));
            }
            trial.gate.notify_one();
            until("the copy has ended", || free(copies_of(&router)).0 == 1024).await;
            drop(live_answer);
            let now = workers.get_by_url(&trial.url).expect("the worker");
            assert!(now.is_available(), "the copy's failure is no live worker's");
        });
        assert_eq!(dropped(&page), [dropped_as("worker_changed", 1)]);
        let lines = written.read();
        let of_the_copy = |line: &Value| line["message"] == "copy finished";
        assert!(!lines.iter().any(of_the_copy), "{lines:?}");
    }
}

fn shadow_doc(
    generation: u64,
    live_lane: &str,
    trial_lane: Option<&str>,
    lanes: &[&str],
) -> PolicySpec {
    let view_labels: Vec<String> = lanes.iter().map(|l| format!("lane={l}")).collect();
    let mut binding = json!({
        "labels": [format!("lane={live_lane}")],
        "profile": "current",
    });
    if let Some(trial) = trial_lane {
        binding["shadow"] = json!({ "labels": [format!("lane={trial}")] });
    }
    let written = json!({
        "apiVersion": "smg.policy/v1",
        "generation": generation,
        "view": {
            "labels": view_labels,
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
        "bindings": [binding],
    });
    serde_json::from_value(written).expect("a policy document")
}

async fn wait_seen(stub: &Stub, target: usize) {
    tokio::time::timeout(Duration::from_secs(10), async {
        loop {
            let notified = stub.arrived.notified();
            tokio::pin!(notified);
            notified.as_mut().enable();
            if stub.seen() >= target {
                return;
            }
            notified.await;
        }
    })
    .await
    .expect("stub saw expected request count");
}

async fn wait_yield(what: &str, holds: impl Fn() -> bool) {
    tokio::time::timeout(Duration::from_secs(10), async {
        while !holds() {
            tokio::task::yield_now().await;
        }
    })
    .await
    .unwrap_or_else(|_| panic!("it never came to hold: {what}"));
}

async fn swap_spec(router: &Router, next: PolicySpec, before_live: impl FnOnce()) {
    let config = RouterConfig::default();
    let stages = config.stage_table(None);
    let applied = config
        .hosted_policy(&next, &stages)
        .expect("next live spec validates");
    let engine = router.policy_registry.engine().expect("live engine");
    let next_copies = next.for_copies();
    let copies = copies_of(router);
    copies
        .swap(next_copies, || {
            before_live();
            router
                .policy_registry
                .put_pushed(engine, &router.worker_registry, next, applied)
        })
        .await
        .expect("swap succeeds");
}

#[tokio::test]
async fn moment_1_request_picked_before_shadow_swap_never_copies_onto_its_live_worker() {
    let (a, b) = (stub(Does::Answers).await, stub(Does::Answers).await);
    let spec1 = shadow_doc(1, "live", Some("trial"), &["live", "trial"]);
    let spec2 = shadow_doc(2, "trial", Some("live"), &["live", "trial"]);
    let router = Arc::new(router_under(
        &spec1,
        vec![worker(&a.url, "live"), worker(&b.url, "trial")],
    ));

    let (arrived, release, _gate) = pause_before_copy_attempt(copies_of(&router));
    let r1 = {
        let router = Arc::clone(&router);
        #[expect(clippy::disallowed_methods, reason = "bounded test request task")]
        tokio::spawn(async move { answered(&router, &HeaderMap::new()).await })
    };
    tokio::time::timeout(Duration::from_secs(10), arrived.notified())
        .await
        .expect("r1 reached before_copy_attempt");

    tokio::time::timeout(Duration::from_secs(10), swap_spec(&router, spec2, || {}))
        .await
        .expect("swap finishes without stalling on r1");
    assert_eq!(
        router.policy_registry.engine().unwrap().spec().generation(),
        2
    );

    release.notify_one();
    let (status, _) = tokio::time::timeout(Duration::from_secs(10), r1)
        .await
        .expect("r1 finishes")
        .expect("r1 joins");
    assert_eq!(status, StatusCode::OK);
    wait_yield("copies resume after r1 ends", || {
        copies_of(&router).is_active()
    })
    .await;
    assert_eq!(free(copies_of(&router)).0, 1024);
    assert_eq!(
        (a.seen(), b.seen()),
        (1, 0),
        "r1 picked under old spec must never send a copy onto its own live worker A"
    );
}

#[test]
fn moment_2_shadow_swap_cancels_and_drains_running_copies_before_new_live_spec() {
    let page = page_of(async {
        let (a, b) = (stub(Does::Answers).await, stub(Does::NeverEnds).await);
        let b_worker = built(&b.url, "trial")
            .circuit_breaker_config(one_failure_opens())
            .build();
        let spec1 = shadow_doc(1, "live", Some("trial"), &["live", "trial"]);
        let spec2 = shadow_doc(2, "trial", Some("live"), &["live", "trial"]);
        let router = router_under(&spec1, vec![worker(&a.url, "live"), b_worker]);

        assert_eq!(answered(&router, &HeaderMap::new()).await.0, StatusCode::OK);
        wait_seen(&b, 1).await;
        let b_reg = router.worker_registry.get_by_url(&b.url).expect("b worker");
        assert_eq!((b_reg.load(), free(copies_of(&router)).0), (1, 1023));

        let checked = Arc::new(AtomicBool::new(false));
        let checked_in = Arc::clone(&checked);
        let b_check = Arc::clone(&b_reg);
        let copies = copies_of(&router);
        tokio::time::timeout(
            Duration::from_secs(10),
            swap_spec(&router, spec2, move || {
                assert_eq!(
                    b_check.load(),
                    0,
                    "running copy on B must end before new live spec is put in force"
                );
                assert_eq!(
                    free(copies).0,
                    1024,
                    "all copy places must be drained before new live spec is put in force"
                );
                checked_in.store(true, Ordering::SeqCst);
            }),
        )
        .await
        .expect("swap drains copy and finishes");

        assert!(checked.load(Ordering::SeqCst));
        assert!(
            b_reg.is_available(),
            "cancelled copy must not charge B's breaker"
        );
        assert!(
            copies.is_active(),
            "no old live streams remain so copies resume immediately"
        );
    });
    assert_eq!(dropped(&page), [dropped_as("worker_changed", 1)]);
}

#[tokio::test]
async fn moment_3_copies_stay_paused_while_old_live_stream_runs_without_stalling_reload() {
    let (a, b) = (
        stub(Does::StreamsUntilReleased).await,
        stub(Does::Answers).await,
    );
    let spec1 = shadow_doc(1, "live", Some("trial"), &["live", "trial"]);
    let spec2 = shadow_doc(2, "trial", Some("live"), &["live", "trial"]);
    let router = router_under(
        &spec1,
        vec![worker(&a.url, "live"), worker(&b.url, "trial")],
    );

    let r1 = chat(&router, &HeaderMap::new()).await;
    assert_eq!(r1.status(), StatusCode::OK);
    let mut r1_body = r1.into_body();
    let first = tokio::time::timeout(Duration::from_secs(10), r1_body.frame())
        .await
        .expect("first chunk arrives")
        .expect("stream has frame")
        .expect("frame ok");
    assert!(first.into_data().is_ok());
    wait_seen(&b, 1).await;

    tokio::time::timeout(Duration::from_secs(10), swap_spec(&router, spec2, || {}))
        .await
        .expect("swap completes while r1 is still streaming");
    assert_eq!(
        router.policy_registry.engine().unwrap().spec().generation(),
        2
    );
    assert!(
        !copies_of(&router).is_active(),
        "copies must stay paused while old live stream r1 runs on A"
    );

    assert_eq!(answered(&router, &HeaderMap::new()).await.0, StatusCode::OK);
    assert_eq!(b.seen(), 2, "r2 is served live by B under new spec");
    assert_eq!(
        a.seen(),
        1,
        "A must receive zero shadow copies while r1 still streams from A"
    );

    a.gate.notify_one();
    let rest = tokio::time::timeout(Duration::from_secs(10), r1_body.collect())
        .await
        .expect("r1 finishes after release")
        .expect("r1 body ok");
    assert!(!rest.to_bytes().is_empty());
    wait_yield("copies resume after r1 ends", || {
        copies_of(&router).is_active()
    })
    .await;

    assert_eq!(answered(&router, &HeaderMap::new()).await.0, StatusCode::OK);
    wait_seen(&a, 2).await;
    assert_eq!((b.seen(), a.seen()), (3, 2));
}

#[tokio::test]
async fn concurrent_second_reload_keeps_copies_paused_until_both_old_epochs_end() {
    let (a, b, c) = (
        stub(Does::StreamsUntilReleased).await,
        stub(Does::StreamsUntilReleased).await,
        stub(Does::Answers).await,
    );
    let lanes = &["a", "b", "c"];
    let spec1 = shadow_doc(1, "a", Some("b"), lanes);
    let spec2 = shadow_doc(2, "b", Some("a"), lanes);
    let spec3 = shadow_doc(3, "c", Some("b"), lanes);
    let router = router_under(
        &spec1,
        vec![
            worker(&a.url, "a"),
            worker(&b.url, "b"),
            worker(&c.url, "c"),
        ],
    );

    let l0 = chat(&router, &HeaderMap::new()).await;
    let mut l0_body = l0.into_body();
    let _ = tokio::time::timeout(Duration::from_secs(10), l0_body.frame())
        .await
        .expect("l0 first chunk");

    swap_spec(&router, spec2, || {}).await;
    assert!(!copies_of(&router).is_active());

    let l1 = chat(&router, &HeaderMap::new()).await;
    let mut l1_body = l1.into_body();
    let _ = tokio::time::timeout(Duration::from_secs(10), l1_body.frame())
        .await
        .expect("l1 first chunk");

    swap_spec(&router, spec3, || {}).await;
    assert!(!copies_of(&router).is_active());
    let b_before = b.seen();

    a.gate.notify_one();
    let _ = tokio::time::timeout(Duration::from_secs(10), l0_body.collect())
        .await
        .expect("l0 finishes");
    for _ in 0..8 {
        tokio::task::yield_now().await;
    }
    assert!(
        !copies_of(&router).is_active(),
        "ending epoch 0 alone must not unpause copies while epoch 1 live stream l1 runs on B"
    );
    assert_eq!(answered(&router, &HeaderMap::new()).await.0, StatusCode::OK);
    assert_eq!(b.seen(), b_before, "no copy may land on B while l1 runs");

    b.gate.notify_one();
    let _ = tokio::time::timeout(Duration::from_secs(10), l1_body.collect())
        .await
        .expect("l1 finishes");
    wait_yield("copies resume once both old epochs end", || {
        copies_of(&router).is_active()
    })
    .await;

    assert_eq!(answered(&router, &HeaderMap::new()).await.0, StatusCode::OK);
    wait_seen(&b, b_before + 1).await;
    assert_eq!(c.seen(), 2);
}

#[tokio::test]
async fn dropped_live_stream_resumes_paused_copies_and_shadow_removal_stops_copies() {
    let (a, b) = (stub(Does::NeverEnds).await, stub(Does::Answers).await);
    let spec1 = shadow_doc(1, "live", Some("trial"), &["live", "trial"]);
    let spec2 = shadow_doc(2, "trial", Some("live"), &["live", "trial"]);
    let spec3 = shadow_doc(3, "trial", None, &["live", "trial"]);
    let router = router_under(
        &spec1,
        vec![worker(&a.url, "live"), worker(&b.url, "trial")],
    );

    let r1 = chat(&router, &HeaderMap::new()).await;
    let mut r1_body = r1.into_body();
    let _ = tokio::time::timeout(Duration::from_secs(10), r1_body.frame())
        .await
        .expect("r1 first chunk");

    swap_spec(&router, spec2, || {}).await;
    assert!(!copies_of(&router).is_active());

    let closed = a.closed_notify.notified();
    tokio::pin!(closed);
    closed.as_mut().enable();
    drop(r1_body);
    tokio::time::timeout(Duration::from_secs(10), closed)
        .await
        .expect("upstream stream on A closed on client drop");
    wait_yield("copies resume after client disconnect", || {
        copies_of(&router).is_active()
    })
    .await;

    assert_eq!(answered(&router, &HeaderMap::new()).await.0, StatusCode::OK);
    wait_seen(&a, 2).await;

    swap_spec(&router, spec3, || {}).await;
    assert!(
        !copies_of(&router).is_active(),
        "removing shadow keeps copies inactive"
    );
    assert_eq!(answered(&router, &HeaderMap::new()).await.0, StatusCode::OK);
    assert_eq!(a.seen(), 2, "no copies sent after shadow removal");
}

#[tokio::test]
async fn copy_attempt_gate_is_scoped_per_copies_instance_and_unblocks_on_drop() {
    let (a, b) = (stub(Does::Answers).await, stub(Does::Answers).await);
    let spec = shadow_doc(1, "live", Some("trial"), &["live", "trial"]);
    let r1 = router_under(&spec, vec![worker(&a.url, "live"), worker(&b.url, "trial")]);
    let r2 = router_under(&spec, vec![worker(&a.url, "live"), worker(&b.url, "trial")]);
    let (c1, c2) = (copies_of(&r1), copies_of(&r2));

    let (arrived, _release, gate) = pause_before_copy_attempt(c1);
    tokio::time::timeout(Duration::from_secs(2), before_copy_attempt(c2))
        .await
        .expect("a second Copies instance must never steal or block on c1's gate");

    #[expect(clippy::disallowed_methods, reason = "bounded test task")]
    let blocked = tokio::spawn(async move {
        before_copy_attempt(c1).await;
    });
    tokio::time::timeout(Duration::from_secs(2), arrived.notified())
        .await
        .expect("c1's own hook still fires after c2 ran");

    drop(gate);
    tokio::time::timeout(Duration::from_secs(2), blocked)
        .await
        .expect("dropping CopyGateGuard must unblock an already-taken gate")
        .expect("task joined");
}

#[tokio::test]
async fn stale_swap_retains_prior_live_epoch_drain_for_subsequent_swap() {
    let (a, b) = (
        stub(Does::StreamsUntilReleased).await,
        stub(Does::Answers).await,
    );
    let spec1 = shadow_doc(1, "live", Some("trial"), &["live", "trial"]);
    let spec2 = shadow_doc(2, "trial", Some("live"), &["live", "trial"]);
    let router = router_under(
        &spec1,
        vec![worker(&a.url, "live"), worker(&b.url, "trial")],
    );

    let l0 = chat(&router, &HeaderMap::new()).await;
    let mut l0_body = l0.into_body();
    let _ = tokio::time::timeout(Duration::from_secs(10), l0_body.frame())
        .await
        .expect("l0 first chunk");
    wait_seen(&b, 1).await;

    let stale = copies_of(&router)
        .swap(spec2.for_copies(), || {
            Err(StaleGeneration {
                standing: 1,
                offered: 1,
            })
        })
        .await;
    assert!(stale.is_err(), "stale swap returns Err(StaleGeneration)");

    swap_spec(&router, spec2, || {}).await;
    assert!(
        !copies_of(&router).is_active(),
        "copies must stay paused while epoch-0 live stream l0 still runs on A after a prior stale swap"
    );

    assert_eq!(answered(&router, &HeaderMap::new()).await.0, StatusCode::OK);
    assert_eq!(a.seen(), 1, "no copy may land on A while l0 streams");

    a.gate.notify_one();
    let _ = tokio::time::timeout(Duration::from_secs(10), l0_body.collect())
        .await
        .expect("l0 finishes");
    wait_yield("copies resume once l0 ends", || {
        copies_of(&router).is_active()
    })
    .await;

    assert_eq!(answered(&router, &HeaderMap::new()).await.0, StatusCode::OK);
    wait_seen(&a, 2).await;
}

#[tokio::test]
async fn realtime_session_holds_live_guard_across_shadow_swap() {
    let (a, b) = (stub(Does::Answers).await, stub(Does::Answers).await);
    let rt = |url: &str, lane: &str| built(url, lane).label("realtime", "true").build();
    let spec1 = shadow_doc(1, "live", Some("trial"), &["live", "trial"]);
    let spec2 = shadow_doc(2, "trial", Some("live"), &["live", "trial"]);
    let router = router_under(&spec1, vec![rt(&a.url, "live"), rt(&b.url, "trial")]);

    let session = router
        .select_realtime_worker("m", None, || None)
        .await
        .expect("realtime worker selected");
    assert_eq!(session.url(), a.url);

    swap_spec(&router, spec2, || {}).await;
    assert!(
        !copies_of(&router).is_active(),
        "copies must stay paused while a live realtime session on A holds PlacedWorker"
    );

    drop(session);
    wait_yield("copies resume once realtime session drops", || {
        copies_of(&router).is_active()
    })
    .await;
}

#[test]
fn shadow_pause_and_resume_emit_info_logs() {
    use crate::observability::logging::test_support::every_line;

    let lines = every_line();
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .on_thread_start(lines.on_thread_start())
        .build()
        .expect("runtime");
    runtime.block_on(async {
        let (a, b, c) = (
            stub(Does::Answers).await,
            stub(Does::Answers).await,
            stub(Does::Answers).await,
        );
        let rt = |url: &str, lane: &str| built(url, lane).label("realtime", "true").build();
        let lanes = &["a", "b", "c"];
        let spec1 = shadow_doc(1, "a", Some("b"), lanes);
        let spec2 = shadow_doc(2, "b", Some("a"), lanes);
        let spec3 = shadow_doc(3, "c", Some("b"), lanes);
        let spec4 = shadow_doc(4, "c", None, lanes);
        let spec5 = shadow_doc(5, "c", Some("a"), lanes);
        let router = router_under(
            &spec1,
            vec![rt(&a.url, "a"), rt(&b.url, "b"), rt(&c.url, "c")],
        );

        let s0 = router
            .select_realtime_worker("m", None, || None)
            .await
            .expect("s0");
        swap_spec(&router, spec2, || {}).await;
        let s1 = router
            .select_realtime_worker("m", None, || None)
            .await
            .expect("s1");
        swap_spec(&router, spec3, || {}).await;

        drop(s0);
        for _ in 0..8 {
            tokio::task::yield_now().await;
        }
        assert!(
            !lines.contain("shadow copies resumed"),
            "superseded epoch-1 task must not log resumed"
        );

        drop(s1);
        wait_yield("copies resume and log after s1 drops", || {
            copies_of(&router).is_active() && lines.contain("shadow copies resumed")
        })
        .await;

        // Remove shadow while a session holds an old epoch, then re-add when idle:
        // synchronous resume must still log `shadow copies resumed`.
        let s2 = router
            .select_realtime_worker("m", None, || None)
            .await
            .expect("s2");
        swap_spec(&router, spec4, || {}).await;
        drop(s2);
        swap_spec(&router, spec5, || {}).await;
        assert!(copies_of(&router).is_active());
    });
    lines.assert(|all| {
        let paused: Vec<_> = all
            .iter()
            .filter(|l| l.contains("shadow copies paused"))
            .collect();
        let resumed: Vec<_> = all
            .iter()
            .filter(|l| l.contains("shadow copies resumed"))
            .collect();
        if paused
            .iter()
            .any(|l| l.contains("epoch=1") && l.contains("pending=1"))
            && paused
                .iter()
                .any(|l| l.contains("epoch=2") && l.contains("pending=2"))
            && resumed.len() == 2
            && resumed[0].contains("epoch=2")
            && resumed[1].contains("epoch=4")
        {
            Ok(())
        } else {
            Err(format!("paused={paused:?} resumed={resumed:?}"))
        }
    });
}

#[tokio::test]
async fn failed_copy_spec_validation_rejects_edit_without_committing_live_or_disabling_copies() {
    let [live, s1, s2] = [(); 3].map(|()| stub(Does::Answers));
    let (live, s1, s2) = (live.await, s1.await, s2.await);
    let mut spec1 = document();
    spec1.generation = 1;
    spec1.bindings[0].shadow =
        Some(serde_json::from_value(json!({ "percent": 100 })).expect("named shadow spec"));
    let mut spec2 = spec1.clone();
    spec2.generation = 2;
    spec2.profiles.get_mut("current").expect("profile").pick =
        serde_json::from_value(json!("round-robin")).expect("pick");

    let workers = vec![
        worker(&live.url, "live"),
        in_set(&s1.url, "s1"),
        in_set(&s2.url, "s2"),
    ];
    let router = streaming_router_with_registry(Arc::new(engine_registry()), 1024 * 1024, workers);
    let config = RouterConfig::default();
    let live_stages = config.stage_table(None);
    let copy_stages = config.stage_table(None);
    let members = Arc::clone(&router.worker_registry);
    let data = WorkerData::of(members, None, None);
    let (engine, task) = InProcess::start(
        config
            .hosted_policy(&spec1, &live_stages)
            .expect("spec1 validates"),
        data,
    );
    #[expect(clippy::disallowed_methods, reason = "test engine ends with runtime")]
    tokio::spawn(task);
    router.policy_registry.set_engine(engine);

    let gen2_calls = Arc::new(AtomicUsize::new(0));
    let gen2_calls_in = Arc::clone(&gen2_calls);
    let specs_cfg = RouterConfig::default();
    let specs = Box::new(move |doc: &PolicySpec| {
        if doc.generation == 2 && gen2_calls_in.fetch_add(1, Ordering::SeqCst) >= 1 {
            return Err("second set copy spec failed".to_owned());
        }
        specs_cfg
            .hosted_policy(doc, &copy_stages)
            .map_err(|e| e.to_string())
    });
    let copies = Copies::of(
        spec1.for_copies().expect("spec1 copies"),
        specs,
        Arc::clone(&router.worker_registry),
        None,
        None,
    );
    let copies = *router
        .policy_registry
        .copies
        .get_or_init(|| Box::leak(Box::new(copies)));

    assert_eq!(answered(&router, &HeaderMap::new()).await.0, StatusCode::OK);
    wait_seen(&s1, 1).await;
    wait_seen(&s2, 1).await;

    let applied2 = config
        .hosted_policy(&spec2, &live_stages)
        .expect("spec2 live validates");
    let live_called = AtomicBool::new(false);
    let res = copies
        .swap(spec2.for_copies(), || {
            live_called.store(true, Ordering::SeqCst);
            router
                .policy_registry
                .put_pushed(engine, &router.worker_registry, spec2, applied2)
        })
        .await;
    assert!(
        matches!(res, Err(SpecRejected::Refused(ref msg)) if msg.contains("second set copy spec failed")),
        "expected refused copy spec error, got {res:?}"
    );
    assert!(
        !live_called.load(Ordering::SeqCst),
        "live edit must not be committed when any required copy spec fails validation"
    );
    assert_eq!(engine.spec().generation(), 1);
    assert!(
        copies.is_active(),
        "standing shadow mirroring must remain active"
    );

    assert_eq!(answered(&router, &HeaderMap::new()).await.0, StatusCode::OK);
    wait_seen(&s1, 2).await;
    wait_seen(&s2, 2).await;
}

#[tokio::test]
async fn switching_to_label_shadow_after_max_named_sets_still_sends_copies() {
    let [live, trial, named, extra] = [(); 4].map(|()| stub(Does::Answers));
    let (live, trial, named, extra) = (live.await, trial.await, named.await, extra.await);
    let mut spec1 = shadow_doc(1, "live", None, &["live", "trial"]);
    spec1.bindings[0].shadow =
        Some(serde_json::from_value(json!({ "percent": 100 })).expect("named shadow spec"));
    let spec2 = shadow_doc(2, "live", Some("trial"), &["live", "trial"]);

    let router = router_under(
        &spec1,
        vec![
            worker(&live.url, "live"),
            worker(&trial.url, "trial"),
            in_set(&named.url, "set-0"),
        ],
    );
    let copies = copies_of(&router);
    for set in 0..MAX_SETS {
        assert_eq!(free_of(copies, &format!("set-{set}")).0, 1024);
    }

    swap_spec(&router, spec2, || {}).await;
    assert_eq!(
        copies.sets((0, true), "m").len(),
        1,
        "unnamed label-selected set must be exempt from the named-set cap"
    );

    assert_eq!(answered(&router, &HeaderMap::new()).await.0, StatusCode::OK);
    wait_seen(&trial, 1).await;
    assert_eq!((live.seen(), trial.seen()), (1, 1));

    router
        .worker_registry
        .register_or_replace(Arc::new(in_set(&extra.url, "one-more")));
    assert_eq!(
        copies.sets((0, false), "m").len(),
        1,
        "named-set cap must still reject a 65th named set after allocating the unnamed set"
    );
}

#[tokio::test]
async fn repeated_shadow_edits_cancel_superseded_resume_waiters() {
    let [a, b, c] = [(); 3].map(|()| stub(Does::Answers));
    let (a, b, c) = (a.await, b.await, c.await);
    let rt = |url: &str, lane: &str| built(url, lane).label("realtime", "true").build();
    let lanes = &["a", "b", "c"];
    let router = router_under(
        &shadow_doc(1, "a", Some("b"), lanes),
        vec![rt(&a.url, "a"), rt(&b.url, "b"), rt(&c.url, "c")],
    );
    let copies = copies_of(&router);

    let s0 = router
        .select_realtime_worker("m", None, || None)
        .await
        .expect("s0");
    let g0 = copies.enter_live();
    let mut guards = Vec::new();

    for gen in 2..=11u64 {
        let next = if gen % 2 == 0 {
            shadow_doc(gen, "b", Some("a"), lanes)
        } else {
            shadow_doc(gen, "c", Some("b"), lanes)
        };
        swap_spec(&router, next, || {}).await;
        guards.push(copies.enter_live());
    }

    wait_yield("only one latest waiter retains epoch receivers", || {
        live_guard_receiver_count(&g0) == 2
    })
    .await;
    for guard in &guards[..guards.len() - 1] {
        assert_eq!(
            live_guard_receiver_count(guard),
            2,
            "each prior epoch must keep only swap_lock's receiver plus the single active waiter's"
        );
    }

    swap_spec(&router, shadow_doc(12, "c", None, lanes), || {}).await;
    wait_yield("removing shadow aborts active waiter", || {
        live_guard_receiver_count(&g0) == 1
    })
    .await;

    swap_spec(&router, shadow_doc(13, "c", Some("a"), lanes), || {}).await;
    assert_eq!(live_guard_receiver_count(&g0), 2);
    assert!(!copies.is_active());

    drop((s0, g0, guards));
    wait_yield("copies resume once all retained guards drop", || {
        copies.is_active()
    })
    .await;
}

#[tokio::test]
async fn percent_only_edit_preserves_named_shadow_set_ring_and_fixed_facts() {
    let (live, new) = (stub(Does::Answers).await, stub(Does::Answers).await);
    let profile = json!({ "filter": ["healthy"], "score": ["consistent-hash"], "pick": "best" });
    let workers = vec![worker(&live.url, "live"), in_set(&new.url, "new")];
    let (context, router) = started_with(profile, json!({ "percent": 100 }), workers).await;
    let mut headers = HeaderMap::new();
    headers.insert(SESSION, HeaderValue::from_static("talk"));

    assert_eq!(answered(&router, &headers).await.0, StatusCode::OK);
    wait_seen(&new, 1).await;

    let s1 = Arc::clone(&context.worker_registry.shadow_sets("m").expect("sets")["new"]);
    let ring1 = Arc::clone(s1.hash_ring().expect("ring filled on first copy"));
    let lent1 = s1.lent(RoutingPool::HttpRegular);
    let facts1_ptr = lent1.facts.expect("fixed facts").as_ptr();
    let cell1_ptr = std::ptr::from_ref(lent1.cell);
    let cell1_dbg = format!("{:?}", lent1.cell);
    assert!(
        cell1_dbg.contains("values: 1"),
        "first copy populates the named shadow set's ListCell: {cell1_dbg}"
    );

    let spec2: PolicySpec = serde_json::from_value(json!({
        "apiVersion": "smg.policy/v1",
        "generation": 2,
        "view": {
            "labels": ["lane=live", "lane=trial"],
            "headers": [SESSION],
            "routing_key": { "sources": [{ "header": SESSION }] },
        },
        "profiles": {
            "p": { "filter": ["healthy"], "score": ["consistent-hash"], "pick": "best" }
        },
        "bindings": [{ "labels": ["lane=live"], "profile": "p", "shadow": { "percent": 50 } }],
    }))
    .expect("percent-only edit spec");
    swap_spec(&router, spec2, || {}).await;

    let s2 = Arc::clone(&context.worker_registry.shadow_sets("m").expect("sets")["new"]);
    assert!(
        Arc::ptr_eq(&s1, &s2),
        "percent-only edit must keep the unchanged named shadow set snapshot"
    );
    assert!(
        s2.hash_ring_is_filled(),
        "percent-only edit must not clear an unchanged named shadow set's hash ring"
    );
    assert!(
        Arc::ptr_eq(s2.hash_ring().expect("kept ring"), &ring1),
        "unchanged named shadow set keeps the exact same HashRing"
    );
    let lent2 = s2.lent(RoutingPool::HttpRegular);
    assert_eq!(
        lent2.facts.expect("kept fixed facts").as_ptr(),
        facts1_ptr,
        "unchanged named shadow set keeps the exact same FixedFacts"
    );
    assert_eq!(
        std::ptr::from_ref(lent2.cell),
        cell1_ptr,
        "percent-only edit must retain the populated ListCell"
    );
    assert_eq!(
        format!("{:?}", lent2.cell),
        cell1_dbg,
        "retained ListCell must keep its populated PoolRecords"
    );
    for i in 0..32u32 {
        let mut h = HeaderMap::new();
        h.insert(
            SESSION,
            HeaderValue::from_str(&format!("talk-{i}")).expect("header"),
        );
        assert_eq!(answered(&router, &h).await.0, StatusCode::OK);
        if new.seen() >= 2 {
            break;
        }
    }
    wait_seen(&new, 2).await;
    assert_eq!(
        format!("{:?}", lent2.cell),
        cell1_dbg,
        "next copy after percent-only edit reuses the populated ListCell without rebuilding"
    );

    let spec3: PolicySpec = serde_json::from_value(json!({
        "apiVersion": "smg.policy/v1",
        "generation": 3,
        "view": {
            "labels": ["lane=live", "lane=trial"],
            "headers": [SESSION],
            "routing_key": { "sources": [{ "header": SESSION }] },
        },
        "profiles": {
            "p": {
                "filter": ["healthy", "not-tried"],
                "score": ["consistent-hash"],
                "pick": "best",
            }
        },
        "bindings": [{ "labels": ["lane=live"], "profile": "p", "shadow": { "percent": 100 } }],
    }))
    .expect("copy-policy edit spec");
    swap_spec(&router, spec3, || {}).await;

    let s3 = Arc::clone(&context.worker_registry.shadow_sets("m").expect("sets")["new"]);
    assert!(
        !Arc::ptr_eq(&s2, &s3),
        "copy-policy edit must install a fresh named shadow set generation"
    );
    assert!(Arc::ptr_eq(s3.hash_ring().expect("kept ring"), &ring1));
    let lent3 = s3.lent(RoutingPool::HttpRegular);
    assert_eq!(lent3.facts.expect("kept fixed facts").as_ptr(), facts1_ptr);
    assert_ne!(
        std::ptr::from_ref(lent3.cell),
        cell1_ptr,
        "copy-policy edit refreshes the policy-bound ListCell"
    );
    assert!(
        format!("{:?}", lent3.cell).contains("values: 0"),
        "refreshed ListCell starts empty for the new copy policy"
    );

    let seen_before_spec3 = new.seen();
    assert_eq!(answered(&router, &headers).await.0, StatusCode::OK);
    wait_seen(&new, seen_before_spec3 + 1).await;
    let cell3_dbg = format!("{:?}", lent3.cell);
    assert!(
        cell3_dbg.contains("values: 1") && cell3_dbg != cell1_dbg,
        "copy under new policy populates the fresh ListCell once: {cell3_dbg}"
    );
}

#[tokio::test]
async fn preempted_provisional_handback_releases_live_guard_before_upload_ends() {
    let [a, b, c] = [(); 3].map(|()| stub(Does::Answers));
    let (a, b, c) = (a.await, b.await, c.await);
    let preempt_spec = |generation: u64, trial_lane: &str| -> PolicySpec {
        serde_json::from_value(json!({
            "apiVersion": "smg.policy/v1",
            "generation": generation,
            "tenants": { "*": { "max_priority": 100 } },
            "view": {
                "labels": ["lane=a", "lane=b", "lane=c"],
            },
            "admissions": {
                "a": {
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
                }
            },
            "profiles": {
                "p": { "filter": ["healthy"], "pick": "round-robin" }
            },
            "bindings": [{
                "labels": ["lane=a"],
                "profile": "p",
                "admission": "a",
                "shadow": { "labels": [format!("lane={trial_lane}")], "percent": 100 }
            }]
        }))
        .expect("preemption shadow spec")
    };
    let router = Arc::new(router_under(
        &preempt_spec(1, "b"),
        vec![
            worker(&a.url, "a"),
            worker(&b.url, "b"),
            worker(&c.url, "c"),
        ],
    ));
    let copies = copies_of(&router);
    let ready = Arc::new(Notify::new());
    let upload_done = Arc::new(Notify::new());

    let upload_task = {
        let router = Arc::clone(&router);
        let ready = Arc::clone(&ready);
        let upload_done = Arc::clone(&upload_done);
        #[expect(clippy::disallowed_methods, reason = "bounded test upload task")]
        tokio::spawn(async move {
            placement::watched(&router.policy_registry, async {
                let live_guard = copies.enter_live();
                let own = placement::OwnPlacer(router.policy_registry.engine());
                let placed = router
                    .select_worker_for_model(
                        own,
                        None,
                        "m",
                        PlacementInputs::default(),
                        None,
                        || placement::Stated::nothing().of_caller(0, 0),
                    )
                    .expect("low-priority provisional placement");
                let mut req = Request::new(Body::empty());
                req.extensions_mut().insert(tenant());
                HandedBack::carry(
                    &mut req,
                    "m",
                    HandedBackOutcome::Placed(placed, Some(live_guard)),
                    None,
                );
                let carried = HandedBack::state_of(&req);
                assert!(
                    carried
                        .as_ref()
                        .expect("carried state")
                        .lock()
                        .preemptible
                        .is_some(),
                    "provisional placement must carry its preemptible wait"
                );
                ready.notify_one();
                watch_handed_back(carried, async {
                    upload_done.notified().await;
                    Response::new(Body::empty())
                })
                .await
            })
            .await
        })
    };

    tokio::time::timeout(Duration::from_secs(10), ready.notified())
        .await
        .expect("provisional placement carried");

    let own = placement::OwnPlacer(router.policy_registry.engine());
    let hold = placement::RequestHold::default();
    let high = router.select_worker_for_model(
        own,
        None,
        "m",
        PlacementInputs {
            hold: Some(&hold),
            ..PlacementInputs::default()
        },
        None,
        || placement::Stated::nothing().of_caller(0, 100),
    );
    assert!(
        high.is_err(),
        "high-priority request waits for evicted slot"
    );
    let turn = placement::turn(hold, &router.policy_registry).expect("preemption turn");
    tokio::time::timeout(Duration::from_secs(10), turn)
        .await
        .expect("watch_handed_back drops preempted placement")
        .expect("high-priority turn granted");
    assert!(
        !upload_task.is_finished(),
        "upload future must still be pending after preemption"
    );

    swap_spec(&router, preempt_spec(2, "c"), || {}).await;
    assert!(
        copies.is_active(),
        "preempted provisional placement must release its live guard before the stalled upload ends"
    );
    assert!(
        !upload_task.is_finished(),
        "upload future must still be pending when copies resume"
    );

    upload_done.notify_one();
    let _ = tokio::time::timeout(Duration::from_secs(10), upload_task)
        .await
        .expect("upload task joins")
        .expect("upload task ok");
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

/// A router as the gateway's start makes it, under `profile` and a `shadow` for all requests.
async fn started_with(
    profile: Value,
    shadow: Value,
    workers: Vec<BasicWorker>,
) -> (Arc<AppContext>, Router) {
    let written = json!({
        "apiVersion": "smg.policy/v1",
        "view": {
            "labels": ["lane=live", "lane=trial"],
            "headers": [SESSION],
            "routing_key": { "sources": [{ "header": SESSION }] },
        },
        "profiles": { "p": profile },
        "bindings": [{ "labels": ["lane=live"], "profile": "p", "shadow": shadow }],
    });
    let config = RouterConfig {
        grand_central: true,
        policy_spec: Some(serde_json::from_value(written).expect("a policy document")),
        ..RouterConfig::default()
    };
    let context = Box::pin(AppContext::from_config(config, 60, None, None)).await;
    let context = Arc::new(context.expect("app context"));
    for worker in workers {
        context
            .worker_registry
            .register_or_replace(Arc::new(worker));
    }
    let router = Router::new(&context).await.expect("http router");
    (context, router)
}

#[test]
fn a_named_set_under_consistent_hash_is_picked_from_by_a_ring_of_its_own() {
    drop(page_of(async {
        let (live, new) = (stub(Does::Answers).await, stub(Does::Answers).await);
        let profile =
            json!({ "filter": ["healthy"], "score": ["consistent-hash"], "pick": "best" });
        let workers = vec![worker(&live.url, "live"), in_set(&new.url, "new")];
        let (context, router) = started_with(profile, json!({ "percent": 100 }), workers).await;
        let mut headers = HeaderMap::new();
        headers.insert(SESSION, HeaderValue::from_static("talk"));
        assert_eq!(answered(&router, &headers).await.0, StatusCode::OK);
        until("the copy", || new.seen() == 1).await;
        let sets = context.worker_registry.shadow_sets("m").expect("sets");
        assert!(sets["new"].hash_ring_is_filled());
    }));
}

#[test]
fn a_cache_flush_clears_the_copies_sent_prefixes() {
    flush_clears(&[""], json!({ "labels": ["lane=trial"], "percent": 100 }));
    flush_clears(&["new", "flags"], json!({ "percent": 100 }));
}

fn flush_clears(sets: &[&str], shadow: Value) {
    drop(page_of(async {
        let live = stub(Does::Answers).await;
        let (mut stubs, mut workers) = (Vec::new(), vec![worker(&live.url, "live")]);
        for set in sets {
            let copied = stub(Does::Answers).await;
            workers.push(match *set {
                "" => worker(&copied.url, "trial"),
                name => in_set(&copied.url, name),
            });
            stubs.push(copied);
        }
        let profile =
            json!({ "filter": ["healthy"], "score": ["prefix-affinity"], "pick": "best" });
        let (_context, router) = started_with(profile, shadow, workers).await;
        let copies = copies_of(&router);
        free_of(copies, "not started");
        assert_eq!(answered(&router, &HeaderMap::new()).await.0, StatusCode::OK);
        let kept = || -> Vec<bool> {
            let chars = sets.iter().map(|set| copy_tree_chars(copies, set, "m"));
            chars.map(|chars| chars > 0).collect()
        };
        until("each set keeps the prompt", || !kept().contains(&false)).await;
        for (flushed, copied) in stubs.iter().enumerate() {
            let flush = std::slice::from_ref(&copied.url);
            router.policy_registry.clear_cache_for_workers(flush);
            let left: Vec<bool> = (0..sets.len()).map(|at| at > flushed).collect();
            assert_eq!(kept(), left, "the flushed set alone loses its prompts");
        }
    }));
}

#[test]
fn rl_lifecycle_routes_clear_live_and_shadow_copy_prefix_trees() {
    use tower::ServiceExt;

    drop(page_of(async {
        let (live, new_copy, flags_copy) = (
            stub(Does::Answers).await,
            stub(Does::Answers).await,
            stub(Does::Answers).await,
        );
        let written = json!({
            "apiVersion": "smg.policy/v1",
            "view": {
                "labels": ["lane=live", "lane=trial"],
                "headers": [SESSION],
                "routing_key": { "sources": [{ "header": SESSION }] },
            },
            "profiles": {
                "p": { "filter": ["healthy"], "score": ["prefix-affinity"], "pick": "best" }
            },
            "bindings": [{
                "labels": ["lane=live"],
                "profile": "p",
                "shadow": { "percent": 100 }
            }],
        });
        let mut config = RouterConfig {
            grand_central: true,
            policy_spec: Some(serde_json::from_value(written).expect("policy spec")),
            ..RouterConfig::default()
        };
        config.rl.enabled = true;
        let context = Arc::new(
            Box::pin(AppContext::from_config(config, 60, None, None))
                .await
                .expect("app context"),
        );
        for w in [
            worker(&live.url, "live"),
            in_set(&new_copy.url, "new"),
            in_set(&flags_copy.url, "flags"),
        ] {
            context.worker_registry.register_or_replace(Arc::new(w));
        }
        let router = Router::new(&context).await.expect("http router");
        let copies = copies_of(&router);
        free_of(copies, "not started");
        assert_eq!(answered(&router, &HeaderMap::new()).await.0, StatusCode::OK);
        let live_has = || {
            context
                .policy_registry
                .lent_trees()
                .expect("lent trees")
                .string_tree("m")
                .get_tenant_char_count()
                .get(&live.url)
                .copied()
                .unwrap_or(0)
                > 0
        };
        let shadow_has = |set: &str| copy_tree_chars(copies, set, "m") > 0;
        until("live and shadow sets keep the prompt", || {
            live_has() && shadow_has("new") && shadow_has("flags")
        })
        .await;

        let rl_app = smg_rl::router::<()>(Arc::clone(context.rl.as_ref().expect("rl state")));
        let call_rl = |url: &str, route: &str, body: &'static str| {
            let id = context
                .worker_registry
                .get_id_by_url(url)
                .expect("worker id");
            let app = rl_app.clone();
            let uri = format!("/workers/{}/engine/{route}", id.as_str());
            async move {
                let req = http::Request::post(uri)
                    .header("content-type", "application/json")
                    .body(Body::from(body))
                    .expect("request");
                app.oneshot(req).await.expect("response").status()
            }
        };

        assert_eq!(
            call_rl(&live.url, "sleep?level=0", "").await,
            StatusCode::OK
        );
        assert!(live_has(), "sleep level=0 must keep live tree");
        assert!(shadow_has("new") && shadow_has("flags"));

        assert_eq!(
            call_rl(&live.url, "sleep?level=1", "").await,
            StatusCode::OK
        );
        assert!(!live_has(), "sleep level=1 must clear live tree");
        assert!(
            shadow_has("new") && shadow_has("flags"),
            "clearing live worker must keep shadow copy trees"
        );

        assert_eq!(
            call_rl(
                &new_copy.url,
                "release_memory_occupation",
                r#"{"tags":["weights"]}"#,
            )
            .await,
            StatusCode::OK
        );
        assert!(
            shadow_has("new") && shadow_has("flags"),
            "weights-only release must keep shadow copy trees"
        );

        assert_eq!(
            call_rl(
                &new_copy.url,
                "release_memory_occupation",
                r#"{"tags":["kv_cache"]}"#,
            )
            .await,
            StatusCode::OK
        );
        assert!(
            !shadow_has("new"),
            "kv_cache release must clear targeted shadow copy tree"
        );
        assert!(
            shadow_has("flags"),
            "unrelated shadow copy set must stay cached"
        );

        assert_eq!(
            call_rl(&flags_copy.url, "reset_prefix_cache", "").await,
            StatusCode::OK
        );
        assert!(
            !shadow_has("flags"),
            "reset_prefix_cache must clear targeted shadow copy tree"
        );
    }));
}

#[test]
fn a_gateway_issued_session_id_reaches_the_copy_and_keeps_the_session_pinned() {
    use smg_worker::identity::basic::WorkerLoadGuard;

    drop(page_of(async {
        let (live, trial_a, trial_b) = (
            stub(Does::Answers).await,
            stub(Does::Answers).await,
            stub(Does::Answers).await,
        );
        let written = json!({
            "apiVersion": "smg.policy/v1",
            "view": {
                "headers": [SESSION],
                "routing_key": { "sources": [{ "header": SESSION }] },
                "labels": ["lane=live", "lane=trial"]
            },
            "profiles": {
                "p": { "filter": ["healthy"], "score": ["least-requests"], "pick": "best" }
            },
            "sessions": { "sticky": { "issue_session_id": true } },
            "bindings": [{
                "labels": ["lane=live"],
                "profile": "p",
                "sessions": "sticky",
                "shadow": { "labels": ["lane=trial"], "percent": 100 }
            }]
        });
        let doc: PolicySpec = serde_json::from_value(written).expect("session spec");
        let router = router_under(
            &doc,
            vec![
                worker(&live.url, "live"),
                worker(&trial_a.url, "trial"),
                worker(&trial_b.url, "trial"),
            ],
        );
        let wa = router.worker_registry.get_by_url(&trial_a.url).expect("a");
        let wb = router.worker_registry.get_by_url(&trial_b.url).expect("b");

        // Hold load on trial_a so turn 1 picks trial_b and pins the issued session id there.
        let hold_a = WorkerLoadGuard::with_key(Arc::clone(&wa), None);
        let mut first_headers = HeaderMap::new();
        first_headers.insert(&OWN_REQUEST_ID, HeaderValue::from_static("talk-1"));
        let (status, first_resp_headers) = answered_headers(&router, &first_headers).await;
        assert_eq!(status, StatusCode::OK);
        let issued = first_resp_headers
            .get(SESSION)
            .expect("gateway issues session id")
            .clone();
        until("first copy pinned on trial_b", || {
            trial_b.seen() == 1 && free(copies_of(&router)).0 == 1024
        })
        .await;
        drop(hold_a);

        // Hold load on trial_b: without turn 1's pin, least-requests would pick trial_a.
        let hold_b = WorkerLoadGuard::with_key(Arc::clone(&wb), None);
        let mut follow = HeaderMap::new();
        follow.insert(SESSION, issued);
        assert_eq!(answered(&router, &follow).await.0, StatusCode::OK);
        until("follow-up copy finished", || {
            trial_a.seen() + trial_b.seen() == 2 && free(copies_of(&router)).0 == 1024
        })
        .await;
        drop(hold_b);
        assert_eq!((trial_a.seen(), trial_b.seen()), (0, 2));
    }));

    // Partial share (percent: 50): for every session, Turn 1 (keyless, issued id) and Turn 2
    // (returning with that issued id) are copied together or skipped together, and both included
    // and excluded sessions appear.
    drop(page_of(async {
        let (live, trial) = (stub(Does::Answers).await, stub(Does::Answers).await);
        let written = json!({
            "apiVersion": "smg.policy/v1",
            "view": {
                "headers": [SESSION],
                "routing_key": { "sources": [{ "header": SESSION }] },
                "labels": ["lane=live", "lane=trial"]
            },
            "profiles": { "p": { "filter": ["healthy"], "pick": "round-robin" } },
            "sessions": { "sticky": { "issue_session_id": true } },
            "bindings": [{
                "labels": ["lane=live"],
                "profile": "p",
                "sessions": "sticky",
                "shadow": { "labels": ["lane=trial"], "percent": 50 }
            }]
        });
        let doc: PolicySpec = serde_json::from_value(written).expect("half spec");
        let router = router_under(
            &doc,
            vec![worker(&live.url, "live"), worker(&trial.url, "trial")],
        );
        let (mut included, mut excluded) = (0_u32, 0_u32);
        for i in 0..24 {
            let before = trial.seen();
            let mut h1 = HeaderMap::new();
            h1.insert(
                &OWN_REQUEST_ID,
                HeaderValue::from_str(&format!("talk-{i}")).expect("id"),
            );
            let (status, first_resp_headers) = answered_headers(&router, &h1).await;
            assert_eq!(status, StatusCode::OK);
            let id = first_resp_headers.get(SESSION).expect("issued").clone();
            until("turn 1 settled", || free(copies_of(&router)).0 == 1024).await;
            let got1 = trial.seen() - before;

            let mut h2 = HeaderMap::new();
            h2.insert(SESSION, id);
            assert_eq!(answered(&router, &h2).await.0, StatusCode::OK);
            until("turn 2 settled", || free(copies_of(&router)).0 == 1024).await;
            let got2 = trial.seen() - before - got1;

            assert_eq!(
                got1, got2,
                "talk-{i}: first and returning turns must share copy decision"
            );
            if got1 == 1 {
                included += 1;
            } else {
                excluded += 1;
            }
        }
        assert!(
            included > 0 && excluded > 0,
            "need both included ({included}) and excluded ({excluded})"
        );
    }));
}

#[test]
fn issued_session_stays_in_placement_and_x_smg_request_id_stays_targetable() {
    use smg_worker::identity::basic::WorkerLoadGuard;

    // With tracestate as the session source (and tracing off), Turn 1 pins via
    // PlaceRequest.issued_session without exposing a synthetic header, Turn 2 keeps its real
    // tracestate through placement so it stays on trial_b, and neither turn forwards tracestate.
    drop(page_of(async {
        type SeenFacts = Arc<parking_lot::Mutex<Vec<(Option<String>, Option<String>)>>>;

        #[derive(Debug)]
        struct RecordFacts(Option<SeenFacts>);

        impl Filter for RecordFacts {
            fn name(&self) -> &'static str {
                "record-facts"
            }

            fn keep(&self, facts: &RequestFacts<'_>, _: &Candidate, _: &Constraints<'_>) -> bool {
                if let Some(seen) = &self.0 {
                    let tracestate = facts
                        .headers
                        .iter()
                        .find(|header| header.name == 0)
                        .map(|header| header.value.to_owned());
                    seen.lock()
                        .push((facts.session_key.plain.map(str::to_owned), tracestate));
                }
                true
            }
        }

        let (live, trial_a, trial_b) = (
            stub(Does::Answers).await,
            stub(Does::Answers).await,
            stub(Does::Answers).await,
        );
        let written = json!({
            "apiVersion": "smg.policy/v1",
            "view": {
                "headers": ["tracestate"],
                "routing_key": { "sources": [{ "header": "tracestate" }] },
                "labels": ["lane=live", "lane=trial"]
            },
            "profiles": {
                "p": {
                    "filter": ["healthy", "record-facts"],
                    "score": ["least-requests"],
                    "pick": "best"
                }
            },
            "sessions": { "sticky": { "issue_session_id": true } },
            "bindings": [{
                "labels": ["lane=live"],
                "profile": "p",
                "sessions": "sticky",
                "shadow": { "labels": ["lane=trial"], "percent": 100 }
            }]
        });
        let doc: PolicySpec = serde_json::from_value(written).expect("tracestate spec");
        let copy_facts: SeenFacts = Arc::new(parking_lot::Mutex::new(Vec::new()));
        let recorded = Arc::clone(&copy_facts);
        let router = router_under_with_stages(
            &doc,
            vec![
                worker(&live.url, "live"),
                worker(&trial_a.url, "trial"),
                worker(&trial_b.url, "trial"),
            ],
            move |live_stages, copy_stages| {
                live_stages
                    .filter("record-facts", || Box::new(RecordFacts(None)))
                    .expect("register live filter");
                copy_stages
                    .filter("record-facts", move || {
                        Box::new(RecordFacts(Some(Arc::clone(&recorded))))
                    })
                    .expect("register copy filter");
            },
        );
        let wa = router.worker_registry.get_by_url(&trial_a.url).expect("a");
        let wb = router.worker_registry.get_by_url(&trial_b.url).expect("b");
        let hold_a = WorkerLoadGuard::with_key(Arc::clone(&wa), None);
        let mut h1 = HeaderMap::new();
        h1.insert(&OWN_REQUEST_ID, HeaderValue::from_static("talk-trace"));
        let (status, first_resp_headers) = answered_headers(&router, &h1).await;
        assert_eq!(status, StatusCode::OK);
        let issued = first_resp_headers
            .get("tracestate")
            .expect("issued under tracestate")
            .clone();
        let issued_text = issued.to_str().expect("ascii issued id").to_owned();
        until("turn 1 pinned on trial_b", || {
            trial_b.seen() == 1 && free(copies_of(&router)).0 == 1024
        })
        .await;
        drop(hold_a);
        let turn1 = std::mem::take(&mut *copy_facts.lock());
        assert!(
            !turn1.is_empty(),
            "test filter must run during first copy placement"
        );
        for (session_key, tracestate) in turn1 {
            assert_eq!(
                session_key.as_deref(),
                Some(issued_text.as_str()),
                "first copy placement must carry the issued session key"
            );
            assert!(
                tracestate.is_none(),
                "first copy placement must not expose a synthetic tracestate header"
            );
        }

        // Returning turn carries tracestate: placement must read it (staying on trial_b even with
        // load on trial_b), and forwarding must still strip tracestate from outbound headers.
        let hold_b = WorkerLoadGuard::with_key(Arc::clone(&wb), None);
        let mut h2 = HeaderMap::new();
        h2.insert("tracestate", issued);
        assert_eq!(answered(&router, &h2).await.0, StatusCode::OK);
        until("turn 2 pinned on trial_b", || {
            trial_a.seen() + trial_b.seen() == 2 && free(copies_of(&router)).0 == 1024
        })
        .await;
        drop(hold_b);
        assert_eq!((trial_a.seen(), trial_b.seen()), (0, 2));

        // A fresh unpinned client tracestate header reaches RequestFacts.headers during copy
        // placement, proving the filter observes tracestate when present, and is still stripped.
        copy_facts.lock().clear();
        let mut h3 = HeaderMap::new();
        h3.insert("tracestate", HeaderValue::from_static("k=v"));
        assert_eq!(answered(&router, &h3).await.0, StatusCode::OK);
        until("turn 3 copied", || {
            trial_a.seen() + trial_b.seen() == 3 && free(copies_of(&router)).0 == 1024
        })
        .await;
        let turn3 = std::mem::take(&mut *copy_facts.lock());
        assert!(
            !turn3.is_empty(),
            "test filter must run during fresh client-tracestate copy placement"
        );
        for (session_key, tracestate) in turn3 {
            assert_eq!(session_key.as_deref(), Some("k=v"));
            assert_eq!(tracestate.as_deref(), Some("k=v"));
        }
        for sent in trial_a.seen.lock().iter().chain(trial_b.seen.lock().iter()) {
            assert!(
                sent.get("tracestate").is_none(),
                "tracestate must be stripped before forwarding to trial worker"
            );
        }
    }));

    // Issuing under a protocol header (anthropic-version) pins the copy without forwarding the
    // synthetic 32-hex value to the trial worker.
    drop(page_of(async {
        let (live, trial_a, trial_b) = (
            stub(Does::Answers).await,
            stub(Does::Answers).await,
            stub(Does::Answers).await,
        );
        let written = json!({
            "apiVersion": "smg.policy/v1",
            "view": {
                "headers": ["anthropic-version"],
                "routing_key": { "sources": [{ "header": "anthropic-version" }] },
                "labels": ["lane=live", "lane=trial"]
            },
            "profiles": {
                "p": { "filter": ["healthy"], "score": ["least-requests"], "pick": "best" }
            },
            "sessions": { "sticky": { "issue_session_id": true } },
            "bindings": [{
                "labels": ["lane=live"],
                "profile": "p",
                "sessions": "sticky",
                "shadow": { "labels": ["lane=trial"], "percent": 100 }
            }]
        });
        let doc: PolicySpec = serde_json::from_value(written).expect("proto hdr spec");
        let router = router_under(
            &doc,
            vec![
                worker(&live.url, "live"),
                worker(&trial_a.url, "trial"),
                worker(&trial_b.url, "trial"),
            ],
        );
        let wa = router.worker_registry.get_by_url(&trial_a.url).expect("a");
        let wb = router.worker_registry.get_by_url(&trial_b.url).expect("b");
        let hold_a = WorkerLoadGuard::with_key(Arc::clone(&wa), None);
        let mut first_headers = HeaderMap::new();
        first_headers.insert(&OWN_REQUEST_ID, HeaderValue::from_static("talk-proto"));
        let (status, first_resp_headers) = answered_headers(&router, &first_headers).await;
        assert_eq!(status, StatusCode::OK);
        let issued = first_resp_headers
            .get("anthropic-version")
            .expect("issued under anthropic-version")
            .clone();
        until("first copy on trial_b", || {
            trial_b.seen() == 1 && free(copies_of(&router)).0 == 1024
        })
        .await;
        drop(hold_a);
        assert!(
            trial_b.seen.lock()[0].get("anthropic-version").is_none(),
            "synthetic issued session id must not leak into outbound protocol headers"
        );
        let hold_b = WorkerLoadGuard::with_key(Arc::clone(&wb), None);
        let mut follow = HeaderMap::new();
        follow.insert("anthropic-version", issued);
        assert_eq!(answered(&router, &follow).await.0, StatusCode::OK);
        until("follow-up pinned on trial_b", || {
            trial_a.seen() + trial_b.seen() == 2 && free(copies_of(&router)).0 == 1024
        })
        .await;
        drop(hold_b);
        assert_eq!((trial_a.seen(), trial_b.seen()), (0, 2));
    }));

    // With neither explain.sample nor issue_session_id, x-smg-request-id is a normal client
    // header: using it as target: true keeps a targeted live worker out of copies (refused).
    let page = page_of(async {
        let (live, trial) = (stub(Does::Answers).await, stub(Does::Answers).await);
        let written = json!({
            "apiVersion": "smg.policy/v1",
            "view": {
                "headers": [OWN_REQUEST_ID.as_str(), SESSION],
                "routing_key": {
                    "sources": [
                        { "header": OWN_REQUEST_ID.as_str(), "target": true },
                        { "header": SESSION }
                    ]
                },
                "labels": ["lane=live", "lane=trial"]
            },
            "profiles": {
                "p": { "filter": ["healthy"], "score": ["consistent-hash"], "pick": "best" }
            },
            "bindings": [{
                "labels": ["lane=live"],
                "profile": "p",
                "shadow": { "labels": ["lane=trial"], "percent": 100 }
            }]
        });
        let doc: PolicySpec = serde_json::from_value(written).expect("target spec");
        let router = router_under(
            &doc,
            vec![worker(&live.url, "live"), worker(&trial.url, "trial")],
        );
        let mut hdr = HeaderMap::new();
        hdr.insert(&OWN_REQUEST_ID, HeaderValue::from_static("0"));
        assert_eq!(answered(&router, &hdr).await.0, StatusCode::OK);
        until("targeted copy settled", || {
            free(copies_of(&router)).0 == 1024
        })
        .await;
        assert_eq!((live.seen(), trial.seen()), (1, 0));
    });
    assert_eq!(dropped(&page), [dropped_as("refused", 1)]);
}
