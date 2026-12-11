//! A chat whose every worker is overloaded, under a spec whose profile filters
//! by health alone: its engine places the chat on an overloaded worker, and the
//! route's check at dispatch, by the gateway's shed flag, decides the chat.

use std::sync::atomic::{AtomicUsize, Ordering};

use axum::http::header::{CONTENT_LENGTH, RETRY_AFTER};
use http_body_util::BodyExt;
use openai_protocol::model_card::ModelCard;
use serde_json::json;
use smg_grand_central::document::PolicySpec;
use smg_worker::test_support::no_health_check;

use super::{
    holds::{asking, counted_alike, holding_worker, rows_of, streamed_chat, with_rows, worker_of},
    tests::streaming_router,
    *,
};
use crate::{
    config::types::PolicyConfig,
    routers::{
        common::{
            overload::WORKER_OVERLOAD_PROTECTION_SHED_ERROR_CODE, placement::hold::engine_under,
        },
        grpc::backend_client::BasicWorkerBuilder,
    },
    tenant::TenantKey,
};

/// A router that streams a chat's body unread over `workers`, each of them
/// overloaded, under a spec whose profile filters by health alone, and that
/// sheds where `shedding` says so.
async fn overloaded(workers: Vec<BasicWorker>, shedding: bool) -> Router {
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
    router
}

/// [`overloaded`] over two workers of `m`. Returns the router and the count
/// of chats at each worker; each answers one at once.
async fn overloaded_fleet(shedding: bool) -> (Router, [Arc<AtomicUsize>; 2]) {
    let (first, first_taken, first_go) = holding_worker().await;
    let (second, second_taken, second_go) = holding_worker().await;
    first_go.notify_one();
    second_go.notify_one();
    let workers = vec![worker_of(&first, "m"), worker_of(&second, "m")];
    let router = overloaded(workers, shedding).await;
    (router, [first_taken, second_taken])
}

/// The chats that reached either worker.
fn at_workers(taken: &[Arc<AtomicUsize>; 2]) -> usize {
    taken.iter().map(|count| count.load(Ordering::SeqCst)).sum()
}

/// One chat on the buffered path, handed its body's model as the server
/// hands it.
async fn buffered_chat(router: &Router) -> Response {
    let tenant = TenantRequestMeta::new(TenantKey::new("test-tenant"));
    let chat = Arc::new(asking("hello", false));
    router.route_chat(None, &tenant, chat, "m").await
}

/// An answer's status and error code, after holding that it carries a
/// positive `Retry-After`.
fn told(answer: &Response) -> (StatusCode, &str) {
    let hint = answer.headers().get(RETRY_AFTER).expect("a retry hint");
    let seconds: u64 = hint
        .to_str()
        .expect("a hint's text")
        .parse()
        .expect("seconds");
    assert!(seconds > 0, "a positive retry hint");
    (answer.status(), extract_error_code_from_response(answer))
}

/// A streamed chat is shed as a buffered one, unsent and its body unread.
#[tokio::test]
async fn a_streamed_chat_is_shed_as_a_buffered_one_where_every_worker_is_overloaded() {
    let (router, taken) = overloaded_fleet(true).await;
    let route = "/v1/chat/completions";
    let streamed = router.route_streaming_request(streamed_chat(), route, false);
    let (streamed, on_streamed) = with_rows("smg_", streamed).await;
    let streamed = streamed.expect("answered on the streamed path");
    assert_eq!(
        streamed.status(),
        StatusCode::SERVICE_UNAVAILABLE,
        "no worker answers"
    );
    let (buffered, on_buffered) = with_rows("smg_", buffered_chat(&router)).await;
    let shed = (
        StatusCode::SERVICE_UNAVAILABLE,
        WORKER_OVERLOAD_PROTECTION_SHED_ERROR_CODE,
    );
    assert_eq!((told(&streamed), told(&buffered)), (shed, shed));
    counted_alike(&on_streamed, &on_buffered, "m");
    let family = "smg_worker_overload_shed_total{";
    let sheds = rows_of(&on_streamed, family);
    assert_eq!(sheds, rows_of(&on_buffered, family));
    assert!(sheds.len() == 1 && sheds[0].ends_with(" 1"), "{sheds:?}");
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
    assert_eq!(told(&answer), shed);
    assert!(open.is_closed(), "the open body is let go");
    assert_eq!(at_workers(&taken), 0, "a shed chat reaches no worker");
}

/// A streamed chat placed on an overloaded worker that edits the body goes
/// back to be read, unshed; the buffered path sheds it after the body's checks.
#[tokio::test]
async fn a_streamed_chat_whose_worker_edits_the_body_goes_back_unshed() {
    let edits = BasicWorkerBuilder::new("http://127.0.0.1:9")
        .worker_type(WorkerType::Regular)
        .health_config(no_health_check())
        .models(vec![ModelCard::new("m")])
        .dp_config(0, 2)
        .build();
    let router = overloaded(vec![edits], true).await;
    // The path was decided before the worker edited the body, as for a
    // worker that joined while the request was placed.
    let unedited = BodyFacts {
        aliased: false,
        mutates: false,
    };
    let generation = router.worker_registry.global_generation();
    assert_eq!(generation.body_facts(|_| Some(unedited)), Some(unedited));
    let route = "/v1/chat/completions";
    let streamed = router.route_streaming_request(streamed_chat(), route, false);
    let (streamed, rows) = with_rows("smg_", streamed).await;
    streamed.expect_err("handed back to be read");
    let path = concat!(
        r#"smg_router_request_body_path_total"#,
        r#"{path="buffered",reason="worker_mutates_body"} 1"#,
    );
    assert_eq!(
        rows_of(&rows, "smg_router_request_body_path_total{"),
        [path]
    );
    let sheds = rows_of(&rows, "smg_worker_overload_shed_total{");
    assert!(sheds.is_empty(), "no shed counted: {sheds:?}");
    let buffered = buffered_chat(&router).await;
    let shed = (
        StatusCode::SERVICE_UNAVAILABLE,
        WORKER_OVERLOAD_PROTECTION_SHED_ERROR_CODE,
    );
    assert_eq!(told(&buffered), shed);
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
