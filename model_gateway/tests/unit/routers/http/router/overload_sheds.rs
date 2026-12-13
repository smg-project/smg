//! A streamed chat can be shed at selection or at dispatch.

use std::sync::atomic::{AtomicUsize, Ordering};

use axum::{
    extract::FromRequest,
    http::header::{CONTENT_LENGTH, RETRY_AFTER},
    routing::post,
};
use http_body_util::BodyExt;
use openai_protocol::{model_card::ModelCard, validated::ValidatedJson};
use serde_json::json;
use smg_grand_central::document::PolicySpec;
use smg_worker::test_support::no_health_check;
use tokio::sync::oneshot::{self, error::TryRecvError};
use tower::ServiceExt;

use super::{
    holds::{
        asking, counted_alike, engine_rows, holding_worker, place_ahead, rows_of, streamed,
        streamed_chat, with_rows, worker_of,
    },
    tests::streaming_router,
    *,
};
use crate::{
    app_context::testing::create_test_app_context,
    config::{types::PolicyConfig, RouterConfig},
    observability::{
        cache_trace,
        logging::test_support::{test_subscriber, LinesAtWarnOrAbove},
    },
    routers::{
        common::{
            overload::WORKER_OVERLOAD_PROTECTION_SHED_ERROR_CODE,
            placement::{
                hold::{engine_under, holding_spec},
                NO_AVAILABLE_WORKERS_CODE,
            },
        },
        grpc::backend_client::BasicWorkerBuilder,
    },
    tenant::TenantKey,
};

async fn under_spec(workers: Vec<BasicWorker>, shedding: bool, document: &PolicySpec) -> Router {
    let mut router = streaming_router(PolicyConfig::RoundRobin, 1024 * 1024, workers);
    router.retry_config.max_retries = 1;
    router.worker_registry.set_overload_shed(shedding);
    let engine = engine_under(&router.worker_registry, document);
    router.policy_registry.set_engine(engine);
    tokio::task::yield_now().await;
    router
}

fn overload_all(router: &Router) {
    for worker in router.worker_registry.get_all() {
        assert!(router.worker_registry.set_worker_overloaded(&worker, true));
    }
}

fn health_only() -> PolicySpec {
    let written = json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "profiles": {"p": {"filter": ["healthy"], "pick": "round-robin"}},
        "bindings": [{"match": {"model": "m"}, "profile": "p"}],
    });
    serde_json::from_value(written).expect("a policy document")
}

/// Both workers serve `m` and count the chats they receive.
async fn overloaded_fleet(
    shedding: bool,
    document: &PolicySpec,
) -> (Router, [Arc<AtomicUsize>; 2]) {
    let (first, first_taken, first_go) = holding_worker().await;
    let (second, second_taken, second_go) = holding_worker().await;
    first_go.notify_one();
    second_go.notify_one();
    let workers = vec![worker_of(&first, "m"), worker_of(&second, "m")];
    let router = under_spec(workers, shedding, document).await;
    overload_all(&router);
    (router, [first_taken, second_taken])
}

/// The chats that reached either worker.
fn at_workers(taken: &[Arc<AtomicUsize>; 2]) -> usize {
    taken.iter().map(|count| count.load(Ordering::SeqCst)).sum()
}

async fn buffered_chat(router: &Router, mut request: Request) -> Response {
    let tenant = request
        .extensions_mut()
        .remove::<TenantRequestMeta>()
        .unwrap_or_else(|| TenantRequestMeta::new(TenantKey::new("test-tenant")));
    let ValidatedJson(chat) = ValidatedJson::<ChatCompletionRequest>::from_request(request, &())
        .await
        .expect("a valid chat");
    let model = chat.get_model().expect("a chat names its model").to_owned();
    router
        .route_chat(None, &tenant, Arc::new(chat), &model)
        .await
}

const SHED: (StatusCode, &str) = (
    StatusCode::SERVICE_UNAVAILABLE,
    WORKER_OVERLOAD_PROTECTION_SHED_ERROR_CODE,
);
const SELECTION_SHED: &str = r#"smg_worker_overload_shed_total{stage="selection"} 1"#;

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

/// A chat placed while a second model registers goes back unanswered, and the
/// buffered route decides it by the model its body names.
#[tokio::test(start_paused = true)]
async fn a_chat_placed_as_a_second_model_registers_is_decided_again_on_its_body() {
    let mut spec = json!(holding_spec(60_000, false));
    spec["profiles"]["p"]["filter"] = json!(["healthy", "not-overloaded"]);
    spec["bindings"][0]["overload"] = json!({"shed_when_all_vetoed": true});
    let document = serde_json::from_value(spec).expect("a queue with overload shedding");
    let family = "smg_worker_overload_shed_total{";
    for model in ["other", "m"] {
        let (url, taken, go) = holding_worker().await;
        go.notify_one();
        let first = worker_of("http://127.0.0.1:9", "m");
        let router = under_spec(vec![first], true, &document).await;
        let workers = &router.worker_registry;
        let first = workers.get_all().pop().expect("one worker");
        let ahead = place_ahead(&router);
        let mut chat = asking("hello", false);
        chat.model = model.to_owned();
        let mut request = streamed(&chat);
        let caller = TenantRequestMeta::new(TenantKey::new("test-tenant"));
        request.extensions_mut().insert(caller);
        let waiting = router.route_streaming_request(request, "/v1/chat/completions", false);
        let mut waiting = std::pin::pin!(with_rows("smg_", waiting));
        assert!(futures::poll!(&mut waiting).is_pending(), "the chat waits");
        workers.register_or_replace(Arc::new(worker_of(&url, "other")));
        assert!(workers.set_worker_overloaded(&first, true));
        drop(ahead);

        let (result, rows) = waiting.await;
        let request = result.expect_err("the second model makes the body necessary");
        // A load limit of the single role, not the worker's flag, says
        // whether the worker is overloaded: the engine placed the chat, and
        // nothing decided is carried to the buffered route.
        assert_eq!(engine_rows(&router, "smg_policy_sheds_total{"), 0);
        assert_eq!(
            rows_of(&rows, "smg_router_request_body_path_total{"),
            [r#"smg_router_request_body_path_total{path="buffered",reason="model_ambiguous"} 1"#]
        );
        assert!(rows_of(&rows, family).is_empty(), "no answer yet");
        assert!(workers.set_worker_overloaded(&first, false));
        let (answer, rows) = with_rows(family, buffered_chat(&router, request)).await;
        if model == "m" {
            assert_ne!(answer.status(), StatusCode::OK, "no worker of m answers");
            assert!(rows.is_empty(), "no overload shed is counted");
            assert_eq!(taken.load(Ordering::SeqCst), 0);
        } else {
            assert_eq!(answer.status(), StatusCode::OK);
            assert!(rows.is_empty(), "the other model served the chat");
            assert_eq!(taken.load(Ordering::SeqCst), 1);
        }
    }
}

/// A carried shed counts only for its model. Only a different model with workers is placed.
#[tokio::test]
async fn a_carried_overload_shed_answers_only_a_body_of_its_model() {
    let (first, first_taken, first_go) = holding_worker().await;
    let (second, second_taken, second_go) = holding_worker().await;
    let (other, other_taken, other_go) = holding_worker().await;
    first_go.notify_one();
    second_go.notify_one();
    other_go.notify_one();
    let workers = vec![
        worker_of(&first, "m"),
        worker_of(&second, "m"),
        worker_of(&other, "other"),
    ];
    // Every worker is free: only the carried shed refuses a chat of `m`.
    let spec = PolicySpec::preset("round_robin").expect("a stock preset");
    let router = under_spec(workers, true, &spec).await;
    let taken_by_m = [first_taken, second_taken];
    let family = "smg_worker_overload_shed_total{";
    for (model, status, placements, shed) in [
        ("m", SHED.0, 0, Some(SELECTION_SHED)),
        ("other", StatusCode::OK, 1, None),
        ("unserved", StatusCode::NOT_FOUND, 0, None),
    ] {
        let mut chat = asking("hello", false);
        chat.model = model.to_owned();
        let mut request = streamed(&chat);
        let caller = TenantRequestMeta::new(TenantKey::new("test-tenant"));
        request.extensions_mut().insert(caller);
        HandedBackRefusal::carry(&mut request, "m", StreamedRefusal::AllOverloaded);
        let send = cache_trace::scope(true, async {
            let answer = buffered_chat(&router, request).await;
            (answer, cache_trace::captured_selections())
        });
        let ((answer, decisions), rows) = with_rows(family, send).await;
        assert_eq!(answer.status(), status, "{model}");
        assert_eq!(decisions.len(), placements, "{model}");
        assert_eq!(other_taken.swap(0, Ordering::SeqCst), placements, "{model}");
        assert_eq!(rows, shed.as_slice(), "{model}");
        if shed.is_some() {
            assert_eq!(told(&answer), SHED);
        }
    }
    assert_eq!(at_workers(&taken_by_m), 0);
}

#[tokio::test]
async fn a_streamed_chat_shed_by_the_overload_filter_is_decided_once() {
    let document = RouterConfig::builder()
        .round_robin_policy()
        .worker_overload_shed(true)
        .build_unchecked()
        .policy_document()
        .expect("the round-robin spec with overload shedding");
    let shedding = document.shed_word().expect("one overload setting");
    let (router, taken) = overloaded_fleet(shedding, &document).await;
    let router = Arc::new(router);
    let app = layered(&router);

    let (read, mut polled) = oneshot::channel();
    let request = streamed_chat().map(|body| {
        Body::from_stream(stream::once(async move {
            read.send(()).expect("the test holds the receiver");
            to_bytes(body, 1024 * 1024).await
        }))
    });
    let send = cache_trace::scope(true, async {
        let answer = app.oneshot(request).await.expect("the chat route");
        (answer, cache_trace::captured_selections())
    });
    let ((answer, decisions), rows) = with_rows("smg_", send).await;
    let sheds = engine_rows(&router, "smg_policy_sheds_total{");
    assert_eq!(
        (decisions.len(), sheds),
        (1, 1),
        "one decision and one shed"
    );
    assert_eq!(decisions[0]["origin"], "engine");
    assert_eq!(
        polled.try_recv(),
        Err(TryRecvError::Closed),
        "body dropped unread"
    );
    assert_eq!(told(&answer), SHED);
    assert_eq!(
        rows_of(&rows, "smg_router_request_body_path_total{"),
        [r#"smg_router_request_body_path_total{path="streamed",reason="pure_forward"} 1"#]
    );
    assert_eq!(
        rows_of(&rows, "smg_worker_overload_shed_total{"),
        [SELECTION_SHED]
    );
    assert_eq!(at_workers(&taken), 0);
}

/// `router`'s chat route behind the layer that streams a body or hands it back.
fn layered(router: &Arc<Router>) -> axum::Router {
    let state = StreamBodyState::new(router.clone(), create_test_app_context());
    let buffered = Arc::clone(router);
    let chat = post(move |request| async move { buffered_chat(&buffered, request).await });
    axum::Router::new()
        .route("/v1/chat/completions", chat)
        .route_layer(state.layer())
}

/// The spec's shed with the gateway's own shed flag off goes back with the body
/// and is answered there, decided once, as the buffered chat is answered.
#[tokio::test]
async fn a_streamed_chat_the_spec_sheds_is_answered_without_a_second_decision() {
    let document = RouterConfig::builder()
        .round_robin_policy()
        .worker_overload_shed(true)
        .build_unchecked()
        .policy_document()
        .expect("the round-robin spec with overload shedding");
    let (router, taken) = overloaded_fleet(false, &document).await;
    let router = Arc::new(router);
    let mut request = streamed_chat();
    let caller = TenantRequestMeta::new(TenantKey::new("test-tenant"));
    request.extensions_mut().insert(caller);
    let send = cache_trace::scope(true, async {
        let answer = layered(&router)
            .oneshot(request)
            .await
            .expect("the chat route");
        (answer, cache_trace::captured_selections())
    });
    let ((answer, decisions), rows) = with_rows("smg_", send).await;
    let sheds = engine_rows(&router, "smg_policy_sheds_total{");
    assert_eq!(
        (decisions.len(), sheds),
        (1, 1),
        "one decision and one shed"
    );
    let unavailable = (StatusCode::SERVICE_UNAVAILABLE, NO_AVAILABLE_WORKERS_CODE);
    assert_eq!(told(&answer), unavailable);
    assert_eq!(answer.headers()[RETRY_AFTER], "1");
    assert_eq!(
        rows_of(&rows, "smg_router_request_body_path_total{"),
        [r#"smg_router_request_body_path_total{path="buffered",reason="no_available_worker"} 1"#]
    );
    assert!(rows_of(&rows, "smg_worker_overload_shed_total{").is_empty());
    assert_eq!(at_workers(&taken), 0);
    let buffered = buffered_chat(&router, streamed_chat()).await;
    assert_eq!(told(&buffered), unavailable);
}

/// A shed of `m`'s binding is not the answer to a chat that names a model
/// nobody serves: that chat is answered 404, as on the buffered route. The
/// streamed route placed it once already, so it is not placed again, and the
/// shed it carried is neither counted nor written.
#[tokio::test]
async fn a_streamed_chat_of_another_model_is_not_answered_by_the_shed_of_the_served_one() {
    let document = RouterConfig::builder()
        .round_robin_policy()
        .worker_overload_shed(true)
        .build_unchecked()
        .policy_document()
        .expect("the round-robin spec with overload shedding");
    let (router, taken) = overloaded_fleet(false, &document).await;
    let router = Arc::new(router);
    let lines = LinesAtWarnOrAbove::default();
    let _subscriber = test_subscriber(lines.clone());
    let mut chat = asking("hello", false);
    chat.model = "unserved".to_owned();
    let mut request = streamed(&chat);
    let caller = TenantRequestMeta::new(TenantKey::new("test-tenant"));
    request.extensions_mut().insert(caller);
    let send = cache_trace::scope(true, async {
        let answer = layered(&router)
            .oneshot(request)
            .await
            .expect("the chat route");
        (answer, cache_trace::captured_selections())
    });
    let ((answer, decisions), rows) = with_rows("smg_", send).await;
    assert_eq!(answer.status(), StatusCode::NOT_FOUND);
    assert_eq!(extract_error_code_from_response(&answer), "model_not_found");
    let sheds = engine_rows(&router, "smg_policy_sheds_total{");
    assert_eq!((decisions.len(), sheds), (1, 1), "placed once");
    // The 404's own line shares a process-wide allowance with every other
    // unknown name, so only the absence of the shed's line is pinned.
    let shed_lines = lines.lines().into_iter();
    let shed_lines: Vec<_> = shed_lines
        .filter(|(_, line)| line.contains("No available workers for model"))
        .collect();
    assert!(
        shed_lines.is_empty(),
        "the carried shed is not written: {shed_lines:?}"
    );
    assert_eq!(
        rows_of(&rows, "smg_router_request_body_path_total{"),
        [r#"smg_router_request_body_path_total{path="buffered",reason="no_available_worker"} 1"#]
    );
    assert_eq!(at_workers(&taken), 0);
}

/// A streamed chat is shed as a buffered one, unsent and its body unread.
#[tokio::test]
async fn a_streamed_chat_is_shed_as_a_buffered_one_where_every_worker_is_overloaded() {
    let (router, taken) = overloaded_fleet(true, &health_only()).await;
    let route = "/v1/chat/completions";
    let streamed = router.route_streaming_request(streamed_chat(), route, false);
    let (streamed, on_streamed) = with_rows("smg_", streamed).await;
    let streamed = streamed.expect("answered on the streamed path");
    assert_eq!(
        streamed.status(),
        StatusCode::SERVICE_UNAVAILABLE,
        "no worker answers"
    );
    let (buffered, on_buffered) = with_rows("smg_", buffered_chat(&router, streamed_chat())).await;
    assert_eq!((told(&streamed), told(&buffered)), (SHED, SHED));
    counted_alike(&on_streamed, &on_buffered, "m");
    let family = "smg_worker_overload_shed_total{";
    let sheds = rows_of(&on_streamed, family);
    assert_eq!(sheds, rows_of(&on_buffered, family));
    assert_eq!(
        sheds,
        [r#"smg_worker_overload_shed_total{stage="dispatch"} 1"#]
    );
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
    assert_eq!(told(&answer), SHED);
    assert!(open.is_closed(), "the open body is let go");
    assert_eq!(at_workers(&taken), 0, "a shed chat reaches no worker");
}

/// The buffered path checks the body before shedding the chat.
#[tokio::test]
async fn a_streamed_chat_whose_worker_edits_the_body_goes_back_unshed() {
    let edits = BasicWorkerBuilder::new("http://127.0.0.1:9")
        .worker_type(WorkerType::Regular)
        .health_config(no_health_check())
        .models(vec![ModelCard::new("m")])
        .dp_config(0, 2)
        .build();
    let router = under_spec(vec![edits], true, &health_only()).await;
    overload_all(&router);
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
    let buffered = buffered_chat(&router, streamed_chat()).await;
    assert_eq!(told(&buffered), SHED);
}

/// With the gateway's shedding off, a streamed chat is sent on.
#[tokio::test]
async fn a_streamed_chat_is_sent_on_to_an_overloaded_worker_where_the_gateway_does_not_shed() {
    let (router, taken) = overloaded_fleet(false, &health_only()).await;
    let streamed = router.route_streaming_request(streamed_chat(), "/v1/chat/completions", false);
    let answer = streamed.await.expect("answered on the streamed path");
    assert_eq!(answer.status(), StatusCode::OK);
    let read = answer.into_body().collect().await;
    read.expect("the answer to its end");
    assert_eq!(at_workers(&taken), 1, "the chat reaches one worker");
}
