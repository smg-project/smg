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
use smg_grand_central::{
    document::PolicySpec,
    engine::{InProcess, WorkerData},
};
use smg_worker::{
    labels::{DISCOVERY_PROVIDER_LABEL, INFERENCE_POOL_DISCOVERY_PROVIDER, INFERENCE_POOL_LABEL},
    load::state::{one_rank_load_reqs_only, LoadSnapshot},
    test_support::no_health_check,
};
use tokio::sync::{
    oneshot::{self, error::TryRecvError},
    watch,
};
use tower::ServiceExt;

use super::{
    holds::{
        asking, counted_alike, engine_rows, holding_worker, line as load_limit_usage, place_ahead,
        rows_of, streamed, streamed_chat, with_rows, worker_of,
    },
    tests::{
        router_holding_model_a_to_gold, streamed_request, streaming_router_with_registry,
        two_counting_workers,
    },
    *,
};
use crate::{
    app_context::testing::create_test_app_context,
    config::{types::PolicyConfig, RouterConfig},
    middleware::ReportedRefusal,
    observability::{
        cache_trace,
        logging::test_support::{test_subscriber, LinesAtWarnOrAbove},
    },
    routers::{
        common::{
            overload::WORKER_OVERLOAD_PROTECTION_SHED_ERROR_CODE,
            placement::{
                hold::{engine_under, holding_spec},
                tests::engine_registry,
                NO_AVAILABLE_WORKERS_CODE,
            },
        },
        grpc::backend_client::BasicWorkerBuilder,
    },
    tenant::TenantKey,
};

fn unplaced(workers: Vec<BasicWorker>, shedding: bool) -> Router {
    let mut router =
        streaming_router_with_registry(Arc::new(engine_registry()), 1024 * 1024, workers);
    router.retry_config.max_retries = 1;
    router.worker_registry.set_overload_shed(shedding);
    router
}

async fn under_spec(workers: Vec<BasicWorker>, shedding: bool, document: &PolicySpec) -> Router {
    let router = unplaced(workers, shedding);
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

async fn at_queue_limit(router: &Router, document: &PolicySpec) {
    assert!(
        router.policy_registry.engine().is_none(),
        "the registry takes one engine: a second is not placing"
    );
    let workers = router.worker_registry.get_all();
    let queued = workers
        .iter()
        .map(|worker| {
            (
                worker.url().to_owned(),
                one_rank_load_reqs_only(8, 0.0, 0.0),
            )
        })
        .collect();
    let (feed, loads) = watch::channel(LoadSnapshot::from_loads_for_test(queued));
    let config = RouterConfig::default();
    let spec = config.hosted_policy(document, &config.stage_table(None));
    let members = Arc::clone(&router.worker_registry);
    let data = WorkerData::of(members, Some(loads), None);
    let (engine, task) = InProcess::start(spec.expect("a valid policy"), data);
    let mut task = Box::pin(task);
    assert!(futures::poll!(&mut task).is_pending());
    router.policy_registry.set_engine(engine);
    #[expect(
        clippy::disallowed_methods,
        reason = "A case's engine: its task ends with the case's runtime"
    )]
    let _upkeep = tokio::spawn(async move {
        let _feed = feed;
        task.await;
    });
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

fn shedding_policy(policy: PolicyConfig) -> PolicySpec {
    RouterConfig::builder()
        .policy(policy)
        .worker_overload_shed(true)
        .build_unchecked()
        .policy_document()
        .expect("a policy with overload shedding")
}

fn gold_only() -> PolicySpec {
    let mut labelled = shedding_policy(PolicyConfig::RoundRobin);
    labelled.view.labels = vec!["tier=gold".to_owned()];
    labelled.bindings[0]
        .labels
        .clone_from(&labelled.view.labels);
    labelled
}

fn pool_member(url: &str, pool: &str) -> BasicWorkerBuilder {
    BasicWorkerBuilder::new(url)
        .worker_type(WorkerType::Regular)
        .health_config(no_health_check())
        .model(ModelCard::new("m"))
        .label(INFERENCE_POOL_LABEL, pool)
        .label(DISCOVERY_PROVIDER_LABEL, INFERENCE_POOL_DISCOVERY_PROVIDER)
}

async fn overloaded_fleet(
    shedding: bool,
    document: &PolicySpec,
) -> (Router, [Arc<AtomicUsize>; 2]) {
    let (first, first_taken, first_go) = holding_worker().await;
    let (second, second_taken, second_go) = holding_worker().await;
    first_go.notify_one();
    second_go.notify_one();
    let workers = vec![worker_of(&first, "m"), worker_of(&second, "m")];
    let router = unplaced(workers, shedding);
    overload_all(&router);
    at_queue_limit(&router, document).await;
    (router, [first_taken, second_taken])
}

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
        // The single role's load limit replaces the worker flag, so there is no shed to carry.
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
        HandedBack::carry_refusal(&mut request, "m", SelectionRefusal::AllOverloaded(None));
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
async fn a_request_of_no_model_is_shed_where_no_worker_carries_its_models_label() {
    let (workers, counts) = two_counting_workers(Some("model-a")).await;
    let router = router_holding_model_a_to_gold(workers);
    let unavailable = (StatusCode::SERVICE_UNAVAILABLE, NO_AVAILABLE_WORKERS_CODE);
    for model in ["model-a", UNKNOWN_MODEL_ID] {
        let body: GenerateRequest =
            serde_json::from_value(json!({"text": "hello"})).expect("a generate request");
        let answer = router
            .route_typed_request(None, None, body, "/generate", model)
            .await;
        assert_eq!(told(&answer), unavailable, "{model}");
    }
    let mut request = streamed_request(&[br#"{"text":"hello"}"#]);
    let caller = TenantRequestMeta::new(TenantKey::new("test-tenant"));
    request.extensions_mut().insert(caller);
    let (answer, decisions) = cache_trace::scope(true, async {
        let streamed = router
            .route_streaming_request(request, "/generate", false)
            .await;
        let mut request = streamed.expect_err("the shed goes back with the body");
        let caller = request.extensions_mut().remove::<TenantRequestMeta>();
        let caller = caller.expect("the caller stays on the body");
        let ValidatedJson(body) = ValidatedJson::<GenerateRequest>::from_request(request, &())
            .await
            .expect("a valid generate request");
        assert_eq!(body.model, UNKNOWN_MODEL_ID);
        let answer = router
            .route_typed_request(None, Some(&caller), body, "/generate", UNKNOWN_MODEL_ID)
            .await;
        (answer, cache_trace::captured_selections())
    })
    .await;
    assert_eq!(decisions.len(), 1, "the carried shed is not decided again");
    assert_eq!(told(&answer), unavailable);
    assert!(counts.iter().all(|count| count.load(Ordering::SeqCst) == 0));
}

#[tokio::test]
async fn a_streamed_chat_shed_by_the_overload_filter_is_decided_once() {
    let document = shedding_policy(PolicyConfig::RoundRobin);
    let shedding = document.shed_word().expect("one overload setting");
    let (router, taken) = overloaded_fleet(shedding, &document).await;
    assert_selection_shed(&Arc::new(router), SHED).await;
    assert_eq!(at_workers(&taken), 0);
}

#[tokio::test(start_paused = true)]
async fn saturation_is_judged_by_the_binding_even_when_the_pool_has_unflagged_workers() {
    use PolicyConfig::{Random, RoundRobin};

    for (policy, by_queue, by_label) in [
        (RoundRobin, true, false),
        (RoundRobin, false, true),
        (RoundRobin, true, true),
        (Random, true, false),
    ] {
        let (first, taken, go) = holding_worker().await;
        let (second, other_taken, other_go) = holding_worker().await;
        go.notify_one();
        other_go.notify_one();
        let gold = pool_member(&first, "ml/gold").label("tier", "gold").build();
        let silver = pool_member(&second, "ml/silver")
            .label("tier", "silver")
            .build();
        let mut router = streaming_router_with_registry(
            Arc::new(engine_registry()),
            1024 * 1024,
            vec![gold, silver],
        );
        router.retry_config.max_retries = 1;
        let router = Arc::new(router);
        let registry = &router.worker_registry;
        registry.set_overload_shed(true);
        let mut spec = json!(shedding_policy(policy));
        if by_label {
            spec["view"]["labels"] = json!(["tier=gold"]);
            spec["bindings"][0]["labels"] = json!(["tier=gold"]);
        }
        if by_queue {
            spec["admissions"] = json!({"batch": {"load_limits": {
                "single": [{"limit": 1, "metrics": [{"name": "load.queued"}]}]
            }}});
            spec["bindings"][0]["admission"] = json!("batch");
        } else {
            spec["admissions"] = json!({});
            spec["bindings"][0]["admission"] = json!(null);
            let gold = registry.get_by_url(&first).expect("gold worker");
            assert!(registry.set_worker_overloaded(&gold, true));
        }
        assert_eq!(
            registry.overloaded_worker_count("m"),
            usize::from(!by_queue)
        );
        let document = serde_json::from_value(spec).expect("a shedding policy");
        let config = RouterConfig::default();
        let spec = config.hosted_policy(&document, &config.stage_table(None));
        let queued = |count| one_rank_load_reqs_only(count, 0.0, 0.0);
        let loads = vec![(first, queued(1)), (second, queued(i32::from(!by_label)))];
        let (_feed, loads) = watch::channel(LoadSnapshot::from_loads_for_test(loads));
        let members = Arc::clone(registry);
        let data = WorkerData::of(members, Some(loads), None);
        let (engine, task) = InProcess::start(spec.expect("a valid policy"), data);
        let mut task = std::pin::pin!(task);
        assert!(futures::poll!(&mut task).is_pending());
        router.policy_registry.set_engine(engine);
        assert_selection_shed(&router, SHED).await;
        #[cfg(feature = "gateway-api")]
        {
            assert_pool_refusal(&router, "gold", SHED.1).await;
            if by_label {
                assert_pool_refusal(&router, "silver", NO_AVAILABLE_WORKERS_CODE).await;
            }
        }
        if by_queue {
            let full = if by_label { 1.0 } else { 2.0 };
            assert_eq!(load_limit_usage(&router), [(full, full)]);
        }
        assert_eq!(at_workers(&[taken, other_taken]), 0);
    }
}

fn chat_with_read_notice() -> (Request, oneshot::Receiver<()>) {
    let (read, polled) = oneshot::channel();
    let request = streamed_chat().map(|body| {
        Body::from_stream(stream::once(async move {
            read.send(()).expect("the test holds the receiver");
            to_bytes(body, 1024 * 1024).await
        }))
    });
    (request, polled)
}

async fn assert_selection_shed(router: &Arc<Router>, expected: (StatusCode, &str)) {
    let app = layered(router);
    let (mut request, mut polled) = chat_with_read_notice();
    let caller = TenantRequestMeta::new(TenantKey::new("test-tenant"));
    request.extensions_mut().insert(caller);
    let send = cache_trace::scope(true, async {
        let answer = app.oneshot(request).await.expect("the chat route");
        (answer, cache_trace::captured_selections())
    });
    let ((answer, decisions), rows) = with_rows("smg_", send).await;
    let sheds = engine_rows(router, "smg_policy_sheds_total{");
    assert_eq!(
        (decisions.len(), sheds),
        (1, 1),
        "one decision and one shed"
    );
    assert_eq!(decisions[0]["origin"], "engine");
    assert_eq!(told(&answer), expected);
    assert!(
        answer.extensions().get::<ReportedRefusal>().is_some(),
        "selection refusal is marked reported"
    );
    let worker_sheds = rows_of(&rows, "smg_worker_overload_shed_total{");
    let path = if expected == SHED {
        assert_eq!(
            polled.try_recv(),
            Err(TryRecvError::Closed),
            "body dropped unread"
        );
        assert_eq!(worker_sheds, [SELECTION_SHED]);
        r#"smg_router_request_body_path_total{path="streamed",reason="pure_forward"} 1"#
    } else {
        assert_eq!(polled.try_recv(), Ok(()), "body read for the model");
        assert_eq!(answer.headers()[RETRY_AFTER], "1");
        assert!(worker_sheds.is_empty());
        r#"smg_router_request_body_path_total{path="buffered",reason="no_available_worker"} 1"#
    };
    assert_eq!(
        rows_of(&rows, "smg_router_request_body_path_total{"),
        [path]
    );
    let buffered = buffered_chat(router, streamed_chat()).await;
    assert_eq!(told(&buffered), expected);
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

/// The spec's overload shed needs no shed flag of the gateway, and the flag makes no overload
/// shed of a label mismatch.
#[tokio::test]
async fn a_streamed_chat_the_spec_sheds_is_answered_without_a_second_decision() {
    let unavailable = (StatusCode::SERVICE_UNAVAILABLE, NO_AVAILABLE_WORKERS_CODE);
    let document = shedding_policy(PolicyConfig::RoundRobin);
    for (shedding, spec, expected) in [(false, document, SHED), (true, gold_only(), unavailable)] {
        let (router, taken) = overloaded_fleet(shedding, &spec).await;
        assert_selection_shed(&Arc::new(router), expected).await;
        assert_eq!(at_workers(&taken), 0);
    }
}

#[tokio::test]
async fn a_hidden_filter_keeps_its_shed_reason_and_a_named_refusal_keeps_its_answer() {
    use smg_grand_central::engine::{
        ShedReason::{NoEndpoints, PolicyDeclined, Saturated},
        Unplaced, ADMISSION_PREEMPTED, TARGET_WORKER,
    };

    let document = shedding_policy(PolicyConfig::RoundRobin);
    let unavailable = (StatusCode::SERVICE_UNAVAILABLE, NO_AVAILABLE_WORKERS_CODE);
    let preempted = (StatusCode::SERVICE_UNAVAILABLE, placement::PREEMPTED_CODE);
    for (reason, emptied_by, flagged, expected) in [
        (Saturated, "not-overloaded", false, SHED),
        (Saturated, "controller", false, SHED),
        (NoEndpoints, "healthy", true, unavailable),
        (NoEndpoints, "controller", true, unavailable),
        (PolicyDeclined, "controller", true, unavailable),
        (Saturated, ADMISSION_PREEMPTED, true, preempted),
        (Saturated, TARGET_WORKER, true, unavailable),
    ] {
        let worker = worker_of("http://127.0.0.1:9", "m");
        let router = under_spec(vec![worker], true, &document).await;
        if flagged {
            overload_all(&router);
        }
        let shed = Unplaced::Shed {
            reason,
            emptied_by,
            retry_after_secs: 1,
            side: None,
        };
        let miss = placement::SingleMiss::from_call(&shed, None);
        let family = "smg_worker_overload_shed_total{";
        let classify = async { router.selection_refusal("m", "m", None, miss.clone()) };
        let (refusal, rows) = with_rows(family, classify).await;
        assert!(rows.is_empty(), "the body may still name another model");
        let counted = (expected == SHED).then_some(SELECTION_SHED);
        assert_eq!(
            matches!(refusal, SelectionRefusal::AllOverloaded(_)),
            counted.is_some()
        );
        let send = async { router.selection_answer(STREAMED_SITE, "m", refusal) };
        let (answer, rows) = with_rows(family, send).await;
        assert_eq!(told(&answer), expected, "{reason:?} under {emptied_by}");
        assert_eq!(rows, counted.as_slice());
        let snapshot = router.worker_registry.get_routing_snapshot("m");
        let audio = async {
            router.transcription_refusal("m", &snapshot, RoutingPool::HttpRegular, None, miss)
        };
        let (answer, rows) = with_rows(family, audio).await;
        assert_eq!(
            told(&answer),
            expected,
            "audio {reason:?} under {emptied_by}"
        );
        assert_eq!(rows, counted.as_slice());
    }
}

const HEALTH_FIRST: [&str; 2] = ["healthy", "not-overloaded"];
const LOAD_FIRST: [&str; 2] = ["not-overloaded", "healthy"];

fn shedding_in_order(filters: [&str; 2], pick: &str, label: Option<&str>) -> PolicySpec {
    serde_json::from_value(json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "view": {"labels": label.as_slice()},
        "profiles": {"p": {"filter": filters, "pick": pick}},
        "bindings": [{"profile": "p", "labels": label.as_slice(),
                      "overload": {"shed_when_all_vetoed": true}}],
    }))
    .expect("a shedding policy")
}

#[tokio::test(start_paused = true)]
async fn an_overload_shed_requires_a_ready_worker_in_the_binding_in_either_filter_order() {
    use smg_worker::health::circuit_breaker::CircuitBreakerConfig;

    let unavailable = (StatusCode::SERVICE_UNAVAILABLE, NO_AVAILABLE_WORKERS_CODE);
    let unhealthy = r#"smg_policy_sheds_total{reason="no-endpoints",name="healthy"} "#;
    let saturated = r#"smg_policy_sheds_total{reason="saturated",name="not-overloaded"} "#;
    for filters in [LOAD_FIRST, HEALTH_FIRST] {
        for (second_tier, blocked_overloaded, expected, row) in [
            (Some("silver"), true, unavailable, unhealthy),
            (Some("gold"), true, SHED, saturated),
            (Some("gold"), false, SHED, saturated),
            (None, true, unavailable, unhealthy),
        ] {
            let label = second_tier.map(|_| "tier=gold");
            let document = shedding_in_order(filters, "round-robin", label);
            let url = "http://127.0.0.1:9";
            let worker = pool_member(url, "ml/gold")
                .label("tier", "gold")
                .circuit_breaker_config(CircuitBreakerConfig {
                    failure_threshold: 1,
                    timeout_duration: Duration::from_secs(3600),
                    ..Default::default()
                })
                .build();
            let second_url = "http://127.0.0.1:10";
            let mut workers = vec![worker];
            if let Some(tier) = second_tier {
                let second = pool_member(second_url, "ml/other").label("tier", tier);
                workers.push(second.build());
            }
            let router = Arc::new(under_spec(workers, true, &document).await);
            let registry = &router.worker_registry;
            let worker = registry.get_by_url(url).expect("the first gold worker");
            if blocked_overloaded {
                assert!(registry.set_worker_overloaded(&worker, true));
            }
            if second_tier == Some("gold") {
                let ready = registry
                    .get_by_url(second_url)
                    .expect("the ready gold worker");
                assert!(registry.set_worker_overloaded(&ready, true));
            }
            worker.record_circuit_breaker_outcome(false);
            assert_eq!(worker.is_overloaded(), blocked_overloaded);
            assert!(worker.is_healthy() && !worker.circuit_breaker_can_execute());
            assert_selection_shed(&router, expected).await;
            assert_eq!(
                engine_rows(&router, row),
                2,
                "{filters:?}, {second_tier:?}, {blocked_overloaded}"
            );
        }
    }
}

#[test]
fn a_hold_excludes_a_worker_from_saturation_even_when_liveness_can_be_lifted() {
    use smg_grand_central::engine::{
        Candidate, Constraints, Decision, PoolFacts, RequestFacts, Role, Scratch,
        ShedReason::{NoEndpoints, Saturated},
        WorkerId,
    };

    let mut rows =
        [0, 1, 2, 3].map(|i| Candidate::ready(i, WorkerId(u64::from(i) + 1), Role::Single));
    rows[3].health.overloaded = true;
    let mut facts = RequestFacts::default();
    facts.model = "m";
    let mut scratch = Scratch::new();
    let places = &[1, 3][..];
    let first = &places[..1];
    for filters in [LOAD_FIRST, HEALTH_FIRST] {
        let spec = shedding_in_order(filters, "random", None);
        let engine = spec.validate().expect("a valid policy");
        for (held, stalled, expected) in [
            (places, places, NoEndpoints),
            (first, first, Saturated),
            (first, places, Saturated),
        ] {
            let mut scope = Constraints::default();
            scope.places = Some(places);
            scope.held = held;
            scope.stalled = stalled;
            let result = engine.decide(&facts, &PoolFacts::default(), &rows, &scope, &mut scratch);
            let Decision::Shed(shed) = result else {
                panic!("expected a shed under {filters:?}, got {result:?}");
            };
            assert_eq!(shed.reason, expected, "{filters:?}, {held:?}, {stalled:?}");
        }
    }
}

#[cfg(feature = "gateway-api")]
const EMPTY_POOL: &str = "inference_pool_unavailable";

#[cfg(feature = "gateway-api")]
#[tokio::test(start_paused = true)]
async fn an_overload_shed_requires_a_routable_worker_in_the_requested_pool() {
    use openai_protocol::worker::WorkerStatus;

    let excluded = r#"smg_policy_sheds_total{reason="no-endpoints",name="admits"} "#;
    for policy in [PolicyConfig::Random, PolicyConfig::RoundRobin] {
        let document = shedding_policy(policy);
        let (busy, busy_taken, busy_go) = holding_worker().await;
        let (down, down_taken, down_go) = holding_worker().await;
        busy_go.notify_one();
        down_go.notify_one();
        let workers = vec![
            pool_member(&down, "ml/down")
                .status(WorkerStatus::NotReady)
                .build(),
            pool_member(&busy, "ml/busy").build(),
        ];
        let mut router = unplaced(workers, true);
        router.retry_config.max_retries = 2;
        let router = Arc::new(router);
        overload_all(&router);
        at_queue_limit(&router, &document).await;
        assert_pool_refusal(&router, "empty", EMPTY_POOL).await;
        assert_eq!(engine_rows(&router, excluded), 2, "one shed per request");
        for (pool, code) in [("down", NO_AVAILABLE_WORKERS_CODE), ("busy", SHED.1)] {
            assert_pool_refusal(&router, pool, code).await;
        }
        let worker = router
            .worker_registry
            .get_by_url(&busy)
            .expect("busy worker");
        worker.set_status(WorkerStatus::NotReady);
        assert_pool_refusal(&router, "empty", EMPTY_POOL).await;
        assert_eq!(at_workers(&[busy_taken, down_taken]), 0);
    }
}

#[cfg(feature = "gateway-api")]
#[tokio::test(start_paused = true)]
async fn an_overload_shed_requires_a_ready_worker_of_the_binding_in_the_requested_pool() {
    use smg_worker::health::circuit_breaker::CircuitBreakerConfig;

    let blocked_url = "http://127.0.0.1:9";
    let busy_url = "http://127.0.0.1:11";
    for filters in [LOAD_FIRST, HEALTH_FIRST] {
        let document = shedding_in_order(filters, "random", Some("tier=gold"));
        let blocked = pool_member(blocked_url, "ml/p")
            .label("tier", "gold")
            .circuit_breaker_config(CircuitBreakerConfig {
                failure_threshold: 1,
                timeout_duration: Duration::from_secs(3600),
                ..Default::default()
            });
        let idle = pool_member("http://127.0.0.1:10", "ml/p").label("tier", "silver");
        let busy = pool_member(busy_url, "ml/q").label("tier", "gold");
        let workers = vec![blocked.build(), idle.build(), busy.build()];
        let router = Arc::new(under_spec(workers, true, &document).await);
        let registry = &router.worker_registry;
        let busy = registry.get_by_url(busy_url).expect("the busy gold worker");
        assert!(registry.set_worker_overloaded(&busy, true));
        let blocked = registry
            .get_by_url(blocked_url)
            .expect("the blocked gold worker");
        blocked.record_circuit_breaker_outcome(false);
        assert!(!blocked.circuit_breaker_can_execute());
        assert_pool_refusal(&router, "p", NO_AVAILABLE_WORKERS_CODE).await;
        assert_pool_refusal(&router, "q", SHED.1).await;
    }
}

#[cfg(feature = "gateway-api")]
async fn assert_pool_refusal(router: &Arc<Router>, pool: &str, code: &str) {
    use smg_worker::inference_pool::InferencePoolKey;

    #[derive(Debug, PartialEq, Eq)]
    enum Entry {
        Streamed,
        Buffered,
        CarriedFromAnotherModel,
    }

    let key = InferencePoolKey::new("ml", pool).expect("a pool key");
    let scope = Arc::new(InferencePoolScope::new(key, None));
    let sheds = || engine_rows(router, "smg_policy_sheds_total{");
    let empty = code == EMPTY_POOL;
    for (entry, attempts) in [
        (Entry::Streamed, 1),
        (Entry::Buffered, 1),
        (Entry::CarriedFromAnotherModel, u32::from(!empty)),
    ] {
        let before = sheds();
        let (mut request, mut polled) = chat_with_read_notice();
        let caller = TenantRequestMeta::new(TenantKey::new("test-tenant"));
        request
            .extensions_mut()
            .insert(caller.with_extension(Arc::clone(&scope)));
        if entry == Entry::CarriedFromAnotherModel {
            HandedBack::carry_refusal(&mut request, "other", SelectionRefusal::AllOverloaded(None));
        }
        let send = cache_trace::scope(true, async {
            let answer = if entry == Entry::Streamed {
                layered(router)
                    .oneshot(request)
                    .await
                    .expect("the chat route")
            } else {
                buffered_chat(router, request).await
            };
            (answer, cache_trace::captured_selections())
        });
        let ((answer, decisions), rows) = with_rows("smg_worker_overload_shed_total{", send).await;
        assert_eq!(decisions.len(), attempts as usize, "{pool} via {entry:?}");
        assert_eq!(
            sheds() - before,
            u64::from(attempts),
            "{pool} via {entry:?}"
        );
        assert!(!is_retryable_response(&answer), "{pool} via {entry:?}");
        assert_eq!(answer.status(), StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(extract_error_code_from_response(&answer), code, "{pool}");
        match code {
            EMPTY_POOL => assert!(!answer.headers().contains_key(RETRY_AFTER)),
            NO_AVAILABLE_WORKERS_CODE => assert_eq!(answer.headers()[RETRY_AFTER], "1"),
            _ => assert_eq!(told(&answer), SHED),
        }
        if entry == Entry::Streamed {
            let read = if code == SHED.1 {
                Err(TryRecvError::Closed)
            } else {
                Ok(())
            };
            assert_eq!(polled.try_recv(), read, "{pool}");
        }
        let shed = (code == SHED.1).then_some(SELECTION_SHED);
        assert_eq!(rows, shed.as_slice(), "{pool}");
    }
}

/// An unserved model gets its 404 without another placement or a report for the carried shed.
#[tokio::test]
async fn a_streamed_chat_of_another_model_is_not_answered_by_the_shed_of_the_served_one() {
    let (router, taken) = overloaded_fleet(false, &gold_only()).await;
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
    assert!(
        streamed.extensions().get::<ReportedRefusal>().is_some(),
        "streamed dispatch shed is marked reported"
    );
    assert!(
        buffered.extensions().get::<ReportedRefusal>().is_some(),
        "buffered dispatch shed is marked reported"
    );
    counted_alike(&on_streamed, &on_buffered, "m");
    let family = "smg_worker_overload_shed_total{";
    let sheds = rows_of(&on_streamed, family);
    assert_eq!(sheds, rows_of(&on_buffered, family));
    assert_eq!(
        sheds,
        [r#"smg_worker_overload_shed_total{stage="dispatch"} 1"#]
    );
    assert_eq!(at_workers(&taken), 0, "a shed chat reaches no worker");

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
    let unedited = BodyFacts { mutates: false };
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

#[tokio::test]
async fn an_igw_gateway_over_regular_http_workers_refuses_an_overloaded_open_body_unread() {
    use crate::{
        app_context::testing::app_context_without_engine,
        config::{RetryConfig, RoutingMode},
        routers::gateway::Gateway,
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
    let worker = Arc::new(worker_of("http://127.0.0.1:9", "m"));
    registry.register(worker).expect("register http worker");
    let ctx = app_context_without_engine(router_config.clone(), Arc::clone(&registry));
    let document = shedding_policy(PolicyConfig::RoundRobin);
    let queued = vec![(
        "http://127.0.0.1:9".to_owned(),
        one_rank_load_reqs_only(8, 0.0, 0.0),
    )];
    let (_feed, loads) = watch::channel(LoadSnapshot::from_loads_for_test(queued));
    let spec = router_config
        .hosted_policy(&document, &router_config.stage_table(None))
        .expect("hosted policy");
    let members = Arc::clone(&registry);
    let (engine, task) = InProcess::start(spec, WorkerData::of(members, Some(loads), None));
    let mut task = std::pin::pin!(task);
    assert!(futures::poll!(&mut task).is_pending());
    ctx.policy_registry.set_engine(engine);
    for w in registry.get_all() {
        assert!(registry.set_worker_overloaded(&w, true));
    }

    let gateway = Gateway::from_config(&ServerConfig::minimal(router_config), &ctx)
        .await
        .expect("igw gateway");
    assert!(
        gateway.router_count() > 1,
        "IGW mounts multiple router families"
    );

    let route = "/v1/chat/completions";
    let app = axum::Router::new()
        .route(
            route,
            post(|req: Request| async move {
                let _ = to_bytes(req.into_body(), 1024 * 1024).await;
                StatusCode::IM_A_TEAPOT
            }),
        )
        .route_layer(StreamBodyState::new(gateway.clone(), Arc::clone(&ctx)).layer());

    let (open, body) = mpsc::channel::<Result<Bytes, Infallible>>(1);
    let mut request = Request::builder()
        .method(Method::POST)
        .uri(route)
        .header(CONTENT_TYPE, "application/json")
        .header(CONTENT_LENGTH, 64)
        .body(Body::from_stream(ReceiverStream::new(body)))
        .expect("open request");
    request
        .extensions_mut()
        .insert(TenantRequestMeta::new(TenantKey::new("test-tenant")));

    let send =
        async { tokio::time::timeout(Duration::from_secs(5), app.clone().oneshot(request)).await };
    let (answer, rows) = with_rows("smg_", send).await;
    let answer = answer
        .expect("must shed unread without waiting for body bytes")
        .expect("route response");
    assert_eq!(told(&answer), SHED);
    assert!(open.is_closed(), "open body dropped unread");
    assert_eq!(
        rows_of(&rows, "smg_router_request_body_path_total{"),
        [r#"smg_router_request_body_path_total{path="streamed",reason="pure_forward"} 1"#]
    );

    let grpc_worker = BasicWorkerBuilder::new("grpc://127.0.0.1:10")
        .worker_type(WorkerType::Regular)
        .connection_mode(ConnectionMode::Grpc)
        .health_config(no_health_check())
        .models(vec![ModelCard::new("m")])
        .build();
    registry
        .register(Arc::new(grpc_worker))
        .expect("register grpc worker");
    let (answer, rows) = with_rows("smg_", async {
        app.oneshot(streamed_chat()).await.expect("buffered route")
    })
    .await;
    assert_eq!(answer.status(), StatusCode::IM_A_TEAPOT);
    assert_eq!(
        rows_of(&rows, "smg_router_request_body_path_total{"),
        [r#"smg_router_request_body_path_total{path="buffered",reason="model_selection"} 1"#]
    );
}

#[tokio::test]
async fn an_igw_layer_on_an_untagged_fleet_buffers_generate_and_streams_chat() {
    use crate::{
        app_context::testing::app_context_for_tests,
        config::{RetryConfig, RoutingMode},
        routers::gateway::Gateway,
        server::ServerConfig,
    };

    let (url, taken, let_go) = holding_worker().await;
    let_go.notify_one();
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
    let untagged = BasicWorkerBuilder::new(&url)
        .worker_type(WorkerType::Regular)
        .connection_mode(ConnectionMode::Http)
        .health_config(no_health_check())
        .build();
    registry.register(Arc::new(untagged)).expect("register");
    let ctx = app_context_for_tests(router_config.clone(), Arc::clone(&registry));
    let gateway = Gateway::from_config(&ServerConfig::minimal(router_config), &ctx)
        .await
        .expect("igw gateway");

    let inner = |req: Request| async move {
        let _ = to_bytes(req.into_body(), 1024 * 1024).await;
        StatusCode::IM_A_TEAPOT
    };
    let app = axum::Router::new()
        .route("/generate", post(inner))
        .route("/v1/chat/completions", post(inner))
        .route_layer(StreamBodyState::new(gateway, Arc::clone(&ctx)).layer());

    let generate_body = br#"{"text":"hi"}"#;
    let generate = Request::builder()
        .method(Method::POST)
        .uri("/generate")
        .header(CONTENT_TYPE, "application/json")
        .header(CONTENT_LENGTH, generate_body.len())
        .body(Body::from(&generate_body[..]))
        .expect("generate request");
    let (answer, rows) = with_rows("smg_", async {
        app.clone()
            .oneshot(generate)
            .await
            .expect("buffered generate")
    })
    .await;
    assert_eq!(answer.status(), StatusCode::IM_A_TEAPOT);
    assert_eq!(
        rows_of(&rows, "smg_router_request_body_path_total{"),
        [r#"smg_router_request_body_path_total{path="buffered",reason="model_selection"} 1"#]
    );
    assert_eq!(taken.load(Ordering::SeqCst), 0);

    let (answer, rows) = with_rows("smg_", async {
        app.oneshot(streamed_chat()).await.expect("streamed chat")
    })
    .await;
    assert_eq!(answer.status(), StatusCode::OK);
    assert_eq!(taken.load(Ordering::SeqCst), 1);
    assert_eq!(
        rows_of(&rows, "smg_router_request_body_path_total{"),
        [r#"smg_router_request_body_path_total{path="streamed",reason="pure_forward"} 1"#]
    );
}

#[tokio::test]
async fn a_streamed_chat_whose_selected_worker_is_external_returns_to_typed_dispatch() {
    let (url, taken, let_go) = holding_worker().await;
    let_go.notify_one();
    let external = BasicWorkerBuilder::new(&url)
        .worker_type(WorkerType::Regular)
        .connection_mode(ConnectionMode::Http)
        .runtime_type(RuntimeType::External)
        .health_config(no_health_check())
        .models(vec![ModelCard::new("m")])
        .build();
    let mut router = under_spec(vec![external], false, &health_only()).await;
    router.enable_igw = true;

    let (streamed, rows) = with_rows(
        "smg_",
        router.route_streaming_request(streamed_chat(), "/v1/chat/completions", false),
    )
    .await;
    streamed.expect_err("external worker must return unconsumed request to typed dispatch");
    assert_eq!(
        rows_of(&rows, "smg_router_request_body_path_total{"),
        [r#"smg_router_request_body_path_total{path="buffered",reason="model_selection"} 1"#]
    );
    assert_eq!(
        taken.load(Ordering::SeqCst),
        0,
        "external worker must not receive a regular HTTP streamed send"
    );
}

#[tokio::test]
async fn a_streamed_igw_request_is_preempted_before_first_byte_for_a_higher_priority_arrival() {
    use crate::{
        app_context::testing::app_context_without_engine,
        config::{RetryConfig, RoutingMode},
        routers::{common::placement::hold::until, gateway::Gateway},
        server::ServerConfig,
    };

    let (url, taken, let_go) = holding_worker().await;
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
        .register(Arc::new(worker_of(&url, "m")))
        .expect("register http worker");
    let ctx = app_context_without_engine(router_config.clone(), Arc::clone(&registry));
    let document: PolicySpec = serde_json::from_value(json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "tenants": { "*": { "max_priority": 100 } },
        "profiles": { "p": { "filter": ["healthy"], "pick": "round-robin" } },
        "admissions": {
            "gate": {
                "load_limits": {
                    "single": [{ "limit": 1, "metrics": [{ "name": "sent.requests" }] }]
                },
                "scheduler": {
                    "retry_after_s": { "min": 1, "max": 1 },
                    "queues": [
                        { "priority": 0, "size": 4, "timeout_ms": 2000, "preemptible": "before_first_byte" },
                        { "size": 4, "timeout_ms": 2000, "can_preempt": true }
                    ]
                }
            }
        },
        "bindings": [{ "match": { "model": "*" }, "profile": "p", "admission": "gate" }]
    }))
    .expect("preemption spec");
    ctx.policy_registry
        .set_engine(engine_under(&registry, &document));

    let gateway = Gateway::from_config(&ServerConfig::minimal(router_config), &ctx)
        .await
        .expect("igw gateway");
    let app = axum::Router::new()
        .route(
            "/v1/chat/completions",
            post(|req: Request| async move {
                let _ = to_bytes(req.into_body(), 1024 * 1024).await;
                StatusCode::IM_A_TEAPOT
            }),
        )
        .route_layer(StreamBodyState::new(gateway, Arc::clone(&ctx)).layer());

    let mut low_req = streamed_chat();
    low_req
        .extensions_mut()
        .insert(TenantRequestMeta::new(TenantKey::new("test-tenant")));
    #[expect(
        clippy::disallowed_methods,
        reason = "concurrent request driven by this test"
    )]
    let low = tokio::spawn({
        let app = app.clone();
        async move { app.oneshot(low_req).await.expect("low response") }
    });

    until("low-priority streamed request reaches the worker", || {
        taken.load(Ordering::SeqCst) == 1
    })
    .await;

    let mut high_req = streamed_chat();
    high_req
        .headers_mut()
        .insert("x-smg-priority", HeaderValue::from_static("interactive"));
    high_req
        .extensions_mut()
        .insert(TenantRequestMeta::new(TenantKey::new("test-tenant")));
    #[expect(
        clippy::disallowed_methods,
        reason = "concurrent request driven by this test"
    )]
    let high = tokio::spawn({
        let app = app.clone();
        async move { app.oneshot(high_req).await.expect("high response") }
    });

    let low_answer = tokio::time::timeout(Duration::from_secs(5), low)
        .await
        .expect("low-priority streamed request must be preempted before first byte")
        .expect("low task");
    assert_eq!(low_answer.status(), StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(
        low_answer.headers().get("x-smg-preempted"),
        Some(&HeaderValue::from_static("true"))
    );

    until("high-priority request reaches the worker", || {
        taken.load(Ordering::SeqCst) == 2
    })
    .await;
    let_go.notify_waiters();
    let_go.notify_one();

    let high_answer = tokio::time::timeout(Duration::from_secs(5), high)
        .await
        .expect("high-priority request must complete after preempting the low one")
        .expect("high task");
    assert_eq!(high_answer.status(), StatusCode::OK);
}

#[tokio::test]
async fn a_non_igw_http_gateway_streams_to_an_external_worker_without_double_charging() {
    use crate::{
        app_context::testing::app_context_without_engine,
        config::{RetryConfig, RoutingMode},
        routers::gateway::Gateway,
        server::ServerConfig,
    };

    let (url, taken, let_go) = holding_worker().await;
    let_go.notify_one();
    let mut router_config = RouterConfig::builder()
        .mode(RoutingMode::Regular {
            worker_urls: vec![],
        })
        .policy(PolicyConfig::RoundRobin)
        .igw(false)
        .worker_startup_timeout_secs(1)
        .build_unchecked();
    router_config.retry = RetryConfig {
        max_retries: 1,
        ..RetryConfig::default()
    };
    let registry = Arc::new(WorkerRegistry::new());
    let external = BasicWorkerBuilder::new(&url)
        .worker_type(WorkerType::Regular)
        .connection_mode(ConnectionMode::Http)
        .runtime_type(RuntimeType::External)
        .health_config(no_health_check())
        .models(vec![ModelCard::new("m")])
        .build();
    registry.register(Arc::new(external)).expect("register");
    let ctx = app_context_without_engine(router_config.clone(), Arc::clone(&registry));
    let document: PolicySpec = serde_json::from_value(json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "profiles": { "p": { "filter": ["healthy"], "pick": "round-robin" } },
        "admissions": {
            "gate": {
                "share": 1.0,
                "rate_limits": [{ "by": "admission", "requests_per_minute": 1, "mode": "enforce" }]
            }
        },
        "bindings": [{ "match": { "model": "*" }, "profile": "p", "admission": "gate" }]
    }))
    .expect("rate-limit spec");
    ctx.policy_registry
        .set_engine(engine_under(&registry, &document));

    let gateway = Gateway::from_config(&ServerConfig::minimal(router_config), &ctx)
        .await
        .expect("single-router gateway");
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
                        .unwrap_or_else(|| TenantRequestMeta::new(TenantKey::new("test-tenant")));
                    let ValidatedJson(body) =
                        ValidatedJson::<ChatCompletionRequest>::from_request(req, &())
                            .await
                            .expect("valid chat body");
                    fallback
                        .route_chat(None, &caller, Arc::new(body), "m")
                        .await
                }
            }),
        )
        .route_layer(StreamBodyState::new(gateway, Arc::clone(&ctx)).layer());

    let mut req = streamed_chat();
    req.extensions_mut()
        .insert(TenantRequestMeta::new(TenantKey::new("test-tenant")));
    let (answer, rows) = with_rows("smg_", async {
        app.oneshot(req).await.expect("single-router response")
    })
    .await;
    assert_eq!(
        answer.status(),
        StatusCode::OK,
        "single-router gateway must stream without double-charging requests_per_minute"
    );
    assert_eq!(taken.load(Ordering::SeqCst), 1);
    assert_eq!(
        rows_of(&rows, "smg_router_request_body_path_total{"),
        [r#"smg_router_request_body_path_total{path="streamed",reason="pure_forward"} 1"#]
    );
}

#[tokio::test]
async fn an_sse_stream_preempted_after_upstream_200_head_and_before_first_byte_answers_503() {
    use axum::http::header::CONTENT_TYPE;
    use tokio::{net::TcpListener, sync::mpsc};
    use tokio_stream::wrappers::ReceiverStream;

    use crate::{
        app_context::testing::app_context_without_engine,
        config::{RetryConfig, RoutingMode},
        middleware::HttpMetricsLayer,
        observability::inflight_tracker::InFlightRequestTracker,
        routers::{common::placement::hold::until, gateway::Gateway},
        server::ServerConfig,
    };

    let taken = Arc::new(AtomicUsize::new(0));
    let (let_go_tx, let_go_rx) = watch::channel(false);
    let worker_taken = Arc::clone(&taken);
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let addr = listener.local_addr().expect("addr");
    let stub = axum::Router::new().route(
        "/v1/chat/completions",
        post(move || {
            let taken = Arc::clone(&worker_taken);
            let mut let_go = let_go_rx.clone();
            async move {
                taken.fetch_add(1, Ordering::SeqCst);
                let (tx, rx) = mpsc::channel::<Result<Bytes, std::io::Error>>(4);
                #[expect(
                    clippy::disallowed_methods,
                    reason = "test worker emits SSE chunks only after let_go"
                )]
                tokio::spawn(async move {
                    if let_go.wait_for(|&go| go).await.is_ok() {
                        let _ = tx.send(Ok(Bytes::from_static(b"data: 1\n\n"))).await;
                        let _ = tx.send(Ok(Bytes::from_static(b"data: [DONE]\n\n"))).await;
                    }
                });
                (
                    [(CONTENT_TYPE, "text/event-stream")],
                    Body::from_stream(ReceiverStream::new(rx)),
                )
            }
        }),
    );
    #[expect(
        clippy::disallowed_methods,
        reason = "test worker server task scoped to this unit test"
    )]
    let _server = tokio::spawn(async move {
        let _ = axum::serve(listener, stub).await;
    });
    let url = format!("http://{addr}");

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
        .register(Arc::new(worker_of(&url, "m")))
        .expect("register http worker");
    let ctx = app_context_without_engine(router_config.clone(), Arc::clone(&registry));
    let document: PolicySpec = serde_json::from_value(json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "tenants": { "*": { "max_priority": 100 } },
        "profiles": { "p": { "filter": ["healthy"], "pick": "round-robin" } },
        "admissions": {
            "gate": {
                "load_limits": {
                    "single": [{ "limit": 1, "metrics": [{ "name": "sent.requests" }] }]
                },
                "scheduler": {
                    "retry_after_s": { "min": 1, "max": 1 },
                    "queues": [
                        { "priority": 0, "size": 4, "timeout_ms": 2000, "preemptible": "before_first_byte" },
                        { "size": 4, "timeout_ms": 2000, "can_preempt": true }
                    ]
                }
            }
        },
        "bindings": [{ "match": { "model": "*" }, "profile": "p", "admission": "gate" }]
    }))
    .expect("preemption spec");
    ctx.policy_registry
        .set_engine(engine_under(&registry, &document));

    let gateway = Gateway::from_config(&ServerConfig::minimal(router_config), &ctx)
        .await
        .expect("igw gateway");
    let app = axum::Router::new()
        .route(
            "/v1/chat/completions",
            post(|req: Request| async move {
                let _ = to_bytes(req.into_body(), 1024 * 1024).await;
                StatusCode::IM_A_TEAPOT
            }),
        )
        .route_layer(StreamBodyState::new(gateway, Arc::clone(&ctx)).layer())
        .layer(HttpMetricsLayer::new(InFlightRequestTracker::new()));

    let sse_chat = || {
        let mut req = streamed(&asking("hello", true));
        req.extensions_mut()
            .insert(TenantRequestMeta::new(TenantKey::new("test-tenant")));
        req
    };

    let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();
    let low_req = sse_chat();
    #[expect(
        clippy::disallowed_methods,
        reason = "concurrent request driven by this test"
    )]
    let low = tokio::spawn({
        let app = app.clone();
        async move {
            let mut work = std::pin::pin!(app.oneshot(low_req));
            std::future::poll_fn(|cx| {
                ::metrics::with_local_recorder(&recorder, || work.as_mut().poll(cx))
            })
            .await
            .expect("low response")
        }
    });

    until(
        "gateway receives and records the upstream 200 head before first SSE byte",
        || {
            handle.render().lines().any(|line| {
                line.starts_with("smg_router_upstream_responses_total{")
                    && line.contains(r#"status_code="200""#)
                    && line.ends_with(" 1")
            })
        },
    )
    .await;
    assert!(
        !low.is_finished(),
        "gateway must hold the 200 head until the first SSE byte"
    );

    let mut high_req = sse_chat();
    high_req
        .headers_mut()
        .insert("x-smg-priority", HeaderValue::from_static("interactive"));
    #[expect(
        clippy::disallowed_methods,
        reason = "concurrent request driven by this test"
    )]
    let high = tokio::spawn({
        let app = app.clone();
        async move { app.oneshot(high_req).await.expect("high response") }
    });

    let low_answer = tokio::time::timeout(Duration::from_secs(5), low)
        .await
        .expect("low-priority SSE request must resolve on preemption")
        .expect("low task");
    assert_eq!(
        low_answer.status(),
        StatusCode::SERVICE_UNAVAILABLE,
        "preempted SSE stream must answer 503, not 200 with 0 bytes"
    );
    assert_eq!(
        low_answer.headers().get("x-smg-preempted"),
        Some(&HeaderValue::from_static("true"))
    );
    assert_eq!(
        low_answer.headers().get(RETRY_AFTER),
        Some(&HeaderValue::from_static("1"))
    );
    let low_body = low_answer
        .into_body()
        .collect()
        .await
        .expect("503 body")
        .to_bytes();
    let parsed: serde_json::Value = serde_json::from_slice(&low_body).expect("json error body");
    assert_eq!(parsed["error"]["code"], placement::PREEMPTED_CODE);

    until("high-priority SSE request reaches the worker", || {
        taken.load(Ordering::SeqCst) == 2
    })
    .await;
    let_go_tx.send_replace(true);

    let high_answer = tokio::time::timeout(Duration::from_secs(5), high)
        .await
        .expect("high-priority SSE request must complete")
        .expect("high task");
    assert_eq!(high_answer.status(), StatusCode::OK);
    let high_body = high_answer
        .into_body()
        .collect()
        .await
        .expect("200 SSE body")
        .to_bytes();
    assert_eq!(
        &high_body[..],
        b"data: 1\n\ndata: [DONE]\n\n",
        "high-priority SSE stream must complete cleanly"
    );

    // A non-preempted request on the preemptible queue streams first + remaining chunks intact.
    let ok_low = app
        .clone()
        .oneshot(sse_chat())
        .await
        .expect("non-preempted low SSE response");
    assert_eq!(ok_low.status(), StatusCode::OK);
    let ok_low_body = ok_low
        .into_body()
        .collect()
        .await
        .expect("non-preempted low SSE body")
        .to_bytes();
    assert_eq!(
        &ok_low_body[..],
        b"data: 1\n\ndata: [DONE]\n\n",
        "non-preempted preemptible SSE stream must deliver first and subsequent chunks intact"
    );
}

#[test]
fn a_preempted_transcription_stream_suppresses_relay_duration() {
    use std::{
        cell::RefCell,
        pin::{pin, Pin},
        rc::Rc,
        sync::atomic::AtomicBool,
        task::{Context, Poll, Wake},
    };

    use futures_util::Stream;
    use metrics_exporter_prometheus::PrometheusBuilder;
    use tokio::sync::mpsc;
    use tokio_stream::wrappers::ReceiverStream;

    use crate::routers::common::placement::{hold::until, PlacementInputs};

    #[derive(Default)]
    struct Flag(AtomicBool);
    impl Wake for Flag {
        fn wake(self: Arc<Self>) {
            self.0.store(true, Ordering::Release);
        }
    }

    struct RelayBody {
        inner: ReceiverStream<Result<Bytes, std::io::Error>>,
        done: Arc<AtomicBool>,
    }
    impl Stream for RelayBody {
        type Item = Result<Bytes, std::io::Error>;
        fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
            Pin::new(&mut self.inner).poll_next(cx)
        }
    }
    impl Drop for RelayBody {
        fn drop(&mut self) {
            self.done.store(true, Ordering::Release);
        }
    }

    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("current_thread runtime");

    let document: PolicySpec = serde_json::from_value(json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "tenants": { "*": { "max_priority": 100 } },
        "profiles": { "p": { "filter": ["healthy"], "pick": "round-robin" } },
        "admissions": {
            "gate": {
                "load_limits": {
                    "single": [{ "limit": 1, "metrics": [{ "name": "sent.requests" }] }]
                },
                "scheduler": {
                    "retry_after_s": { "min": 1, "max": 1 },
                    "queues": [
                        { "priority": 0, "size": 4, "timeout_ms": 2000, "preemptible": "before_first_byte" },
                        { "size": 4, "timeout_ms": 2000, "can_preempt": true }
                    ]
                }
            }
        },
        "bindings": [{ "match": { "model": "*" }, "profile": "p", "admission": "gate" }]
    }))
    .expect("preemption spec");

    type ChunkTx = mpsc::Sender<Result<Bytes, std::io::Error>>;
    let make_work = |registry: Arc<WorkerRegistry>,
                     policies: PolicyRegistry,
                     relay_worker: Arc<dyn Worker>,
                     upstream: Rc<RefCell<Option<ChunkTx>>>,
                     relay_done: Arc<AtomicBool>| async move {
        Metrics::record_router_request(
            metrics_labels::ROUTER_HTTP,
            metrics_labels::BACKEND_REGULAR,
            metrics_labels::CONNECTION_HTTP,
            "m",
            metrics_labels::ENDPOINT_AUDIO_TRANSCRIPTIONS,
            "true",
        );
        let hold = placement::RequestHold::default();
        let inputs = PlacementInputs {
            hold: Some(&hold),
            ..PlacementInputs::default()
        };
        let placed = placement::select_single(
            &registry,
            &policies,
            "m",
            RoutingPool::HttpRegular,
            None,
            inputs,
            || placement::Stated::nothing().of_caller(0, 0),
        )
        .expect("load limit has room");
        let guard = placed.guard_keeping_end(None);
        let end = placement::RequestEnd::of(&guard);
        let (tx, rx) = mpsc::channel::<Result<Bytes, std::io::Error>>(4);
        *upstream.borrow_mut() = Some(tx);
        let res = reqwest::Response::from(
            http::Response::builder()
                .status(StatusCode::OK)
                .body(reqwest::Body::wrap_stream(RelayBody {
                    inner: ReceiverStream::new(rx),
                    done: relay_done,
                }))
                .expect("response"),
        );
        let outcome = RouteOutcome {
            model_label: Cow::Borrowed("m"),
            endpoint: metrics_labels::ENDPOINT_AUDIO_TRANSCRIPTIONS,
        };
        relay_transcription_stream(
            res,
            StatusCode::OK,
            &relay_worker,
            end,
            (guard, None),
            outcome,
            Charges::default(),
            Instant::now(),
        )
    };

    let recorder = PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();
    ::metrics::with_local_recorder(&recorder, || {
        runtime.block_on(async {
            let registry = Arc::new(WorkerRegistry::new());
            let worker: Arc<dyn Worker> = Arc::new(worker_of("http://127.0.0.1:9", "m"));
            registry
                .register(Arc::clone(&worker))
                .expect("register worker");
            let relay_worker: Arc<dyn Worker> = Arc::new(worker_of("http://127.0.0.1:10", "m"));
            let policies = engine_registry();
            policies.set_engine(engine_under(&registry, &document));

            let upstream: Rc<RefCell<Option<ChunkTx>>> = Rc::new(RefCell::new(None));
            let relay_done = Arc::new(AtomicBool::new(false));
            let work = make_work(
                Arc::clone(&registry),
                policies.clone(),
                Arc::clone(&relay_worker),
                Rc::clone(&upstream),
                Arc::clone(&relay_done),
            );
            let mut victim = pin!(placement::watched(&policies, work));
            let flag = Arc::new(Flag::default());
            let waker = std::task::Waker::from(Arc::clone(&flag));
            let mut cx = Context::from_waker(&waker);
            assert!(victim.as_mut().poll(&mut cx).is_pending());
            assert_eq!(Arc::strong_count(&relay_worker), 2);

            // Preempt with a higher-priority placement while PendingFirstFrame waits.
            let high_hold = placement::RequestHold::default();
            let high_inputs = PlacementInputs {
                hold: Some(&high_hold),
                ..PlacementInputs::default()
            };
            let _ = placement::select_single(
                &registry,
                &policies,
                "m",
                RoutingPool::HttpRegular,
                None,
                high_inputs,
                || placement::Stated::nothing().of_caller(0, 100),
            );
            let _turning = placement::turn(high_hold, &policies).expect("queued high request");
            until("victim woken by preemption", || {
                flag.0.load(Ordering::Acquire)
            })
            .await;

            // Short transcription stream drains completely into the 32-slot channel before
            // PendingFirstFrame polls again.
            let tx = upstream.borrow_mut().take().expect("relay started");
            tx.send(Ok(Bytes::from_static(b"data: hi\n\n")))
                .await
                .expect("send short chunk");
            drop(tx);
            until("transcription relay finishes", || {
                relay_done.load(Ordering::Acquire)
            })
            .await;

            let Poll::Ready(refusal) = victim.as_mut().poll(&mut cx) else {
                panic!("preemption must resolve PendingFirstFrame");
            };
            assert_eq!(refusal.status(), StatusCode::SERVICE_UNAVAILABLE);
            assert_eq!(Arc::strong_count(&relay_worker), 1);
        });
    });
    let page = handle.render();
    let rows: Vec<&str> = page
        .lines()
        .filter(|line| line.starts_with("smg_router_request_errors_total{"))
        .collect();
    assert_eq!(rows.len(), 1, "{rows:?}\n{page}");
    assert!(rows[0].contains(r#"reason="overload_shed""#), "{rows:?}");
    assert!(
        !page.contains("smg_router_request_duration_seconds"),
        "preempted transcription stream must suppress deferred relay duration:\n{page}"
    );

    // Positive control: without preemption, the same transcription relay holds its duration
    // until the first frame commits and then records exactly one duration row.
    let committed_recorder = PrometheusBuilder::new().build_recorder();
    let committed_handle = committed_recorder.handle();
    ::metrics::with_local_recorder(&committed_recorder, || {
        runtime.block_on(async {
            let registry = Arc::new(WorkerRegistry::new());
            let worker: Arc<dyn Worker> = Arc::new(worker_of("http://127.0.0.1:9", "m"));
            registry
                .register(Arc::clone(&worker))
                .expect("register worker");
            let relay_worker: Arc<dyn Worker> = Arc::new(worker_of("http://127.0.0.1:10", "m"));
            let policies = engine_registry();
            policies.set_engine(engine_under(&registry, &document));

            let upstream: Rc<RefCell<Option<ChunkTx>>> = Rc::new(RefCell::new(None));
            let relay_done = Arc::new(AtomicBool::new(false));
            let work = make_work(
                Arc::clone(&registry),
                policies.clone(),
                Arc::clone(&relay_worker),
                Rc::clone(&upstream),
                Arc::clone(&relay_done),
            );
            let mut delivered = pin!(placement::watched(&policies, work));
            let flag = Arc::new(Flag::default());
            let waker = std::task::Waker::from(Arc::clone(&flag));
            let mut cx = Context::from_waker(&waker);
            assert!(delivered.as_mut().poll(&mut cx).is_pending());
            assert_eq!(Arc::strong_count(&relay_worker), 2);

            let tx = upstream.borrow_mut().take().expect("relay started");
            tx.send(Ok(Bytes::from_static(b"data: hi\n\n")))
                .await
                .expect("send short chunk");
            drop(tx);
            until("committed transcription relay finishes", || {
                relay_done.load(Ordering::Acquire)
            })
            .await;

            assert!(
                !committed_handle
                    .render()
                    .contains("smg_router_request_duration_seconds"),
                "relay duration must stay held until first frame commits"
            );

            let ok = delivered.await;
            assert_eq!(ok.status(), StatusCode::OK);
            assert_eq!(Arc::strong_count(&relay_worker), 1);
            let body = BodyExt::collect(ok.into_body())
                .await
                .expect("body")
                .to_bytes();
            assert_eq!(&body[..], b"data: hi\n\n");
        });
    });
    let committed_page = committed_handle.render();
    let durations: Vec<&str> = committed_page
        .lines()
        .filter(|line| line.starts_with("smg_router_request_duration_seconds_count{"))
        .collect();
    assert_eq!(durations.len(), 1, "{durations:?}\n{committed_page}");
    assert!(durations[0].ends_with(" 1"), "{durations:?}");
    assert!(
        !committed_page.contains("smg_router_request_errors_total"),
        "committed transcription stream must record no router error:\n{committed_page}"
    );
}
