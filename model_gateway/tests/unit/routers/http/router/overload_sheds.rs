//! A chat whose every worker is overloaded, under a spec whose profile filters
//! by health alone: its engine places the chat on an overloaded worker, and the
//! route's check at dispatch, by the gateway's shed flag, decides the chat.

use std::sync::atomic::{AtomicUsize, Ordering};

use axum::http::header::{CONTENT_LENGTH, RETRY_AFTER};
use http_body_util::BodyExt;
use serde_json::json;
use smg_grand_central::document::PolicySpec;

use super::{
    holds::{chat, holding_worker, streamed_chat, with_rows, worker_of},
    tests::streaming_router,
    *,
};
use crate::{
    config::types::PolicyConfig,
    routers::common::{
        overload::WORKER_OVERLOAD_PROTECTION_SHED_ERROR_CODE, placement::hold::engine_under,
    },
};

/// A router that streams a chat's body unread, over two workers of `m` that
/// are both overloaded, which sheds where `shedding` says so. Returns the
/// router and the count of chats at each worker; each answers one at once.
async fn overloaded_fleet(shedding: bool) -> (Router, [Arc<AtomicUsize>; 2]) {
    let (first, first_taken, first_go) = holding_worker().await;
    let (second, second_taken, second_go) = holding_worker().await;
    first_go.notify_one();
    second_go.notify_one();
    let workers = vec![worker_of(&first, "m"), worker_of(&second, "m")];
    let mut router = streaming_router(PolicyConfig::RoundRobin, 1024 * 1024, workers);
    router.retry_config.max_retries = 1;
    for worker in router.worker_registry.get_all() {
        assert!(router.worker_registry.set_worker_overloaded(&worker, true));
    }
    router.worker_registry.set_overload_shed(shedding);
    let written = json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "profiles": {"p": {"filter": ["healthy"], "pick": "round-robin"}},
        "bindings": [{"match": {"model": "m"}, "profile": "p"}],
    });
    let document: PolicySpec = serde_json::from_value(written).expect("a policy document");
    let engine = engine_under(&router.worker_registry, &document);
    router.policy_registry.set_engine(engine);
    tokio::task::yield_now().await;
    (router, [first_taken, second_taken])
}

/// The chats that reached either worker.
fn at_workers(taken: &[Arc<AtomicUsize>; 2]) -> usize {
    taken.iter().map(|count| count.load(Ordering::SeqCst)).sum()
}

/// An answer's status, error code and `Retry-After`.
fn told(answer: &Response) -> (StatusCode, &str, Option<&HeaderValue>) {
    let code = extract_error_code_from_response(answer);
    (answer.status(), code, answer.headers().get(RETRY_AFTER))
}

/// The rows of `rows` that begin with `family`.
fn rows_of(rows: &[String], family: &str) -> Vec<String> {
    let counted = rows.iter().filter(|row| row.starts_with(family));
    counted.cloned().collect()
}

/// A streamed chat is shed as a buffered one, unsent and its body unread.
#[tokio::test]
async fn a_streamed_chat_is_shed_as_a_buffered_one_where_every_worker_is_overloaded() {
    let (router, taken) = overloaded_fleet(true).await;
    let route = "/v1/chat/completions";
    let streamed = router.route_streaming_request(streamed_chat(), route, false);
    let (streamed, on_streamed) = with_rows("smg_", streamed).await;
    let streamed = streamed.expect("answered on the streamed path");
    let shed = StatusCode::SERVICE_UNAVAILABLE;
    let code = WORKER_OVERLOAD_PROTECTION_SHED_ERROR_CODE;
    assert_eq!(told(&streamed).0, shed, "no worker answers");
    let (buffered, on_buffered) = with_rows("smg_", chat(&router, false)).await;
    assert_eq!(told(&streamed), told(&buffered), "one answer on both paths");
    assert_eq!(told(&streamed).1, code);
    assert!(told(&streamed).2.is_some(), "a retry hint");
    for family in [
        "smg_router_requests_total{",
        "smg_router_request_errors_total{",
        "smg_worker_overload_shed_total{",
    ] {
        let counted = rows_of(&on_streamed, family);
        assert_eq!(counted, rows_of(&on_buffered, family), "{family}");
        assert!(
            counted.len() == 1 && counted[0].ends_with(" 1"),
            "{counted:?}"
        );
    }
    assert_eq!(at_workers(&taken), 0, "a shed chat reaches no worker");

    // A body still open is not read: the refusal comes without its end, and
    // the body is let go with it.
    let (open, body) = mpsc::channel::<Result<Bytes, Infallible>>(1);
    let request = Request::builder()
        .method(Method::POST)
        .uri(route)
        .header(CONTENT_TYPE, "application/json")
        .header(CONTENT_LENGTH, 64);
    let request = request
        .body(Body::from_stream(ReceiverStream::new(body)))
        .expect("a request");
    let answer = router.route_streaming_request(request, route, false);
    let answer = tokio::time::timeout(Duration::from_secs(5), answer).await;
    let answer = answer.expect("a refusal that waits for no byte of the body");
    let answer = answer.expect("answered on the streamed path");
    assert_eq!(told(&answer).1, code);
    assert!(open.is_closed(), "the open body is let go");
    assert_eq!(at_workers(&taken), 0, "a shed chat reaches no worker");
}

/// With the gateway's shedding off, a streamed chat is sent on.
#[tokio::test]
async fn a_streamed_chat_is_sent_on_to_an_overloaded_worker_where_the_gateway_does_not_shed() {
    let (router, taken) = overloaded_fleet(false).await;
    let streamed = router.route_streaming_request(streamed_chat(), "/v1/chat/completions", false);
    let answer = streamed.await.expect("answered on the streamed path");
    assert_eq!(answer.status(), StatusCode::OK);
    let read = answer.into_body().collect().await;
    read.expect("the answer to its end");
    assert_eq!(at_workers(&taken), 1, "the chat reaches one worker");
}
