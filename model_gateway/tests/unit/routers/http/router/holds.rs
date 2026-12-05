//! The cases of a typed request that an admission of the spec holds on this
//! router, run to the end of the request ahead of it. The spec's line takes
//! one send a worker, and the engine is handed no load channel: no worker's
//! report comes. So room opens only where this router tells the engine a
//! request's end, and the held request's turn comes at the engine's next
//! upkeep behind that end. One case runs a whole answer, and one an event
//! stream.
//!
//! The cases' worker holds each answer until its case lets one go. Every
//! wait is for a step of another task ([`until`]), on the runtime's own
//! clock: the engine's upkeep comes once a second.

use std::{
    cell::Cell,
    sync::atomic::{AtomicUsize, Ordering},
};

use http_body_util::BodyExt;
use serde_json::{json, Value};
use smg_grand_central::engine::AdmissionResult;
use tokio::sync::Notify;

use super::{
    realtime_sessions::holding_on,
    tests::{plain_worker, streaming_router},
    *,
};
use crate::{
    config::types::PolicyConfig, routers::common::placement::hold::until, tenant::TenantKey,
};

/// The chunk a worker's event stream begins with.
const CHUNK: &str = "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"a\"}}]}\n\n";

/// What ends a worker's event stream.
const DONE: &str = "data: [DONE]\n\n";

/// A loopback worker that takes every chat and holds its answer until the
/// case lets one go ([`Notify::notify_one`]), with the count of the chats
/// that reached it. A chat that asks for a stream is answered its head and
/// its first chunk at once: the worker holds the stream's end.
#[expect(
    clippy::disallowed_methods,
    reason = "test stub server lives for the duration of the test process"
)]
async fn holding_worker() -> (String, Arc<AtomicUsize>, Arc<Notify>) {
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

/// One chat through `router`, which asks for a stream where `streamed`
/// says so: the route's answer, with its body unread.
async fn chat(router: &Router, streamed: bool) -> Response {
    let written = json!({
        "model": "m",
        "stream": streamed,
        "messages": [{"role": "user", "content": "hello"}],
    });
    let request: ChatCompletionRequest = serde_json::from_value(written).expect("a chat request");
    let tenant = TenantRequestMeta::new(TenantKey::new("test-tenant"));
    let answer = router.route_chat(None, &tenant, Arc::new(request), UNKNOWN_MODEL_ID);
    answer.await
}

/// What the spec's one line reads under `router`'s engine: the sends it
/// counts, and the sends it takes.
fn line(router: &Router) -> Vec<(f64, f64)> {
    let engine = router.policy_registry.engine().expect("an engine");
    let mut lines = Vec::new();
    engine.admission_lines(|line| lines.push((line.used, line.limit)));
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
/// worker's line, and its worker holds its answer open: a stream's head is
/// back at its client by then. The second chat takes a ticket and reaches
/// no worker, and the line reads one send of one. The worker then ends the
/// first answer. This router has told the engine that request's end by
/// the time its client has read the answer to its end, and the held chat
/// is at no worker ahead of that. Its turn comes at the engine's next
/// upkeep behind the end, and it reaches the worker then: the line reads
/// one send of one again, the second chat's alone. With both answers read
/// to their ends the line reads no send.
///
/// The wait for the held chat at its worker is the case's proof. It runs
/// out under an engine whose line keeps a send until a worker's report.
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
            "the first chat's send fills the line"
        );
        until("the second chat's ticket", || counted(&router) == (1, 1)).await;
        assert_eq!(at_worker(), 1, "a held chat reaches no worker");
        assert_eq!(
            line(&router),
            [(1.0, 1.0)],
            "the line counts the first chat alone"
        );
        let_go.notify_one();
        until("the held chat at its worker", || at_worker() == 2).await;
        assert_eq!(
            line(&router),
            [(1.0, 1.0)],
            "the first chat's send left the line at its end"
        );
        let_go.notify_one();
    };
    tokio::join!(ahead, behind, steps);
    let no_send = || line(&router) == [(0.0, 1.0)];
    until("a line that reads no send", no_send).await;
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
