//! The cases of a realtime session's set-up on the regular HTTP router: who
//! chooses its worker with no engine and under Grand Central, what a set-up
//! nobody can take is answered, and how long a session keeps its placement.

use std::sync::atomic::{AtomicUsize, Ordering};

use axum::http::header::RETRY_AFTER;
use openai_protocol::model_card::ModelCard;
use smg_grand_central::document::{AppliedSpec, OverloadSpec, PolicySpec};
use smg_worker::test_support::no_health_check;

use super::{tests::streaming_router, *};
use crate::{
    config::types::{PolicyConfig, RouterConfig},
    observability::metrics::test_support::render_with_recorder,
    routers::{
        common::placement::{
            hold::holding_engine,
            tests::{engine_on, hearing_engine_on, Refusing},
        },
        grpc::backend_client::BasicWorkerBuilder,
    },
};

/// The model the cases' workers serve.
const MODEL: &str = "m";

const A: &str = "http://a:8000";
const B: &str = "http://b:8000";
/// The worker that advertises no `realtime` label.
const PLAIN: &str = "http://plain:8000";

/// A regular HTTP worker of [`MODEL`] at `url`, which advertises the
/// `realtime` label where `realtime` says so.
fn worker(url: &str, realtime: bool) -> BasicWorker {
    let worker = BasicWorkerBuilder::new(url)
        .worker_type(WorkerType::Regular)
        .health_config(no_health_check())
        .model(ModelCard::new(MODEL));
    if realtime {
        worker.label("realtime", "true").build()
    } else {
        worker.build()
    }
}

/// A router over `workers`, with no engine.
fn router(workers: Vec<BasicWorker>) -> Router {
    streaming_router(PolicyConfig::RoundRobin, 1024 * 1024, workers)
}

/// Two workers that advertise the label and one that does not.
fn two_realtime_and_one_plain() -> Router {
    router(vec![worker(A, true), worker(B, true), worker(PLAIN, false)])
}

/// Hands `router` an engine over `document`.
fn spec_on(router: &Router, document: &PolicySpec) {
    let spec = AppliedSpec::validate(document).expect("a valid document");
    engine_on(&router.policy_registry, spec);
}

/// Hands `router` an engine over a stock preset.
fn preset_on(router: &Router, preset: &str) {
    spec_on(router, &PolicySpec::preset(preset).expect("a stock preset"));
}

/// Hands `router` an engine over a spec whose one binding names [`MODEL`].
/// A request stated under another name finds no plan there, where a stock
/// preset binds every model.
fn the_models_binding_on(router: &Router) {
    const BINDS_THE_MODEL: &str = r#"{"apiVersion":"smg.policy/v1","generation":1,
        "profiles":{"p":{"filter":["healthy"],"pick":"round-robin"}},
        "bindings":[{"match":{"model":"m"},"profile":"p"}]}"#;
    let document: PolicySpec = serde_json::from_str(BINDS_THE_MODEL).expect("a policy document");
    spec_on(router, &document);
}

/// The registered worker at `url`.
fn at(router: &Router, url: &str) -> Arc<dyn Worker> {
    let workers = router.worker_registry.get_all();
    let found = workers.into_iter().find(|worker| worker.url() == url);
    found.expect("a registered worker")
}

/// One request more counted on `worker`, until the guard is let go.
fn busy(worker: Arc<dyn Worker>) -> WorkerLoadGuard {
    WorkerLoadGuard::with_key(worker, None)
}

/// The URL of the worker a set-up of [`MODEL`] lands on. Its handle is let
/// go here: the session ends at once.
async fn set_up(router: &Router) -> String {
    let handle = router.select_realtime_worker(MODEL, None, || None).await;
    handle.expect("a realtime worker").url().to_owned()
}

/// The refusal a set-up of `model` is answered.
async fn refusal(router: &Router, model: &str) -> Response {
    let handle = router.select_realtime_worker(model, None, || None).await;
    handle.expect_err("a refusal")
}

/// With no engine a set-up runs the selection it ran before the engine: the
/// least loaded of the workers that advertise the `realtime` label. Its
/// handle counts nothing of its own on the worker: the hold a session asks
/// counts the session.
#[tokio::test]
async fn with_no_engine_a_set_up_takes_the_least_loaded_realtime_worker() {
    let router = two_realtime_and_one_plain();
    let _busy = busy(at(&router, A));
    for _ in 0..3 {
        assert_eq!(set_up(&router).await, B);
    }

    let b = at(&router, B);
    let handle = router.select_realtime_worker(MODEL, None, || None).await;
    let handle = handle.expect("a realtime worker");
    assert_eq!(b.load(), 0, "the handle alone counts nothing");
    let hold = handle.hold_load(None);
    assert_eq!(b.load(), 1);
    drop(hold);
    assert_eq!(b.load(), 0);
}

/// Under Grand Central a set-up is a single request of its model: the
/// model's single binding places it, among the workers that advertise the
/// `realtime` label alone. Round robin gives those workers turns, whatever
/// their load, and the idle worker with no label takes none.
#[tokio::test]
async fn the_engine_places_a_set_up_by_the_single_binding_among_realtime_workers() {
    let router = two_realtime_and_one_plain();
    preset_on(&router, "round_robin");
    let _busy = busy(at(&router, A));

    let mut turns = Vec::new();
    for _ in 0..6 {
        turns.push(set_up(&router).await);
    }
    let of = |url: &str| turns.iter().filter(|turn| *turn == url).count();
    assert_eq!((of(A), of(B)), (3, 3), "{turns:?}");
}

/// A first pick the route's rule refuses is decided again among the rule's
/// workers. Under least load the idle worker with no label is the first
/// pick, and the set-up lands on the less loaded of the two that advertise
/// the label.
#[tokio::test]
async fn a_first_pick_the_rule_refuses_is_decided_again_among_realtime_workers() {
    let router = two_realtime_and_one_plain();
    preset_on(&router, "least_load");
    let a = at(&router, A);
    let _busy = (busy(Arc::clone(&a)), busy(a), busy(at(&router, B)));

    for _ in 0..3 {
        assert_eq!(set_up(&router).await, B);
    }
}

/// A labelled binding holds a set-up as it holds any single request of its
/// model: to the workers that carry its label. The spec is taken over the
/// gateway's own table of stages, which says that the gateway holds labels.
///
/// Both decisions keep the label. Under least load the first pick is the
/// idle labelled worker, which advertises no `realtime` label. The route's
/// rule refuses it, and the decision made again among the realtime workers
/// lands on the labelled one, busy as it is: never on the idle realtime
/// worker with no such label.
///
/// Where no realtime worker carries the label the front sheds the set-up,
/// as it sheds any single request: it is not placed past its binding.
#[tokio::test]
async fn a_labelled_binding_holds_a_set_up_to_its_labelled_realtime_workers() {
    const GOLD: &str = "http://gold:8000";
    const GOLD_REALTIME: &str = "http://gold-realtime:8000";
    let gold = |url: &str, realtime: bool| {
        let worker = BasicWorkerBuilder::new(url)
            .worker_type(WorkerType::Regular)
            .health_config(no_health_check())
            .model(ModelCard::new(MODEL))
            .label("tier", "gold");
        if realtime {
            worker.label("realtime", "true").build()
        } else {
            worker.build()
        }
    };
    let held_to_gold = |router: &Router| {
        let mut document = PolicySpec::preset("least_load").expect("a stock preset");
        document.view.labels.push("tier=gold".to_owned());
        let binding = document.bindings.first_mut();
        let binding = binding.expect("the preset's binding");
        binding.labels.push("tier=gold".to_owned());
        let stages = RouterConfig::default().stage_table(None);
        let spec = AppliedSpec::validate_in(&document, &stages, &[]);
        engine_on(
            &router.policy_registry,
            spec.expect("the gateway's table holds labels"),
        );
    };

    let with_one = router(vec![
        worker(A, true),
        gold(GOLD, false),
        gold(GOLD_REALTIME, true),
    ]);
    held_to_gold(&with_one);
    let labelled = at(&with_one, GOLD_REALTIME);
    let _busy = (busy(Arc::clone(&labelled)), busy(labelled));
    for _ in 0..3 {
        assert_eq!(set_up(&with_one).await, GOLD_REALTIME);
    }

    let with_none = router(vec![worker(A, true), gold(GOLD, false)]);
    held_to_gold(&with_none);
    let shed = refusal(&with_none, MODEL).await;
    assert_eq!(shed.status(), StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(
        extract_error_code_from_response(&shed),
        placement::NO_AVAILABLE_WORKERS_CODE
    );
}

/// What a set-up nobody can take is answered. With no engine the
/// selection's own answer stands: a model whose workers advertise no label
/// reads as a model nobody serves. Under Grand Central the front answers,
/// as it answers any single request: that model's set-up is shed under the
/// rule's word and reads as a pool that is down, with its retry hint. A
/// model nobody serves keeps its 404. A model whose spec binds a pair alone
/// is the 501 of no plan bound, where with no engine it was placed.
#[tokio::test]
async fn a_set_up_nobody_can_take_is_answered_by_the_front_under_the_engine() {
    let plain = || router(vec![worker(PLAIN, false)]);
    let none = refusal(&plain(), MODEL).await;
    assert_eq!(none.status(), StatusCode::NOT_FOUND);

    let router = plain();
    preset_on(&router, "round_robin");
    let shed = refusal(&router, MODEL).await;
    assert_eq!(shed.status(), StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(
        extract_error_code_from_response(&shed),
        placement::NO_AVAILABLE_WORKERS_CODE
    );
    let hint = shed.headers().get(RETRY_AFTER);
    assert_eq!(hint.and_then(|hint| hint.to_str().ok()), Some("1"));
    let unserved = refusal(&router, "a-model-nobody-serves").await;
    assert_eq!(unserved.status(), StatusCode::NOT_FOUND);

    let router = two_realtime_and_one_plain();
    let placed = router.select_realtime_worker(MODEL, None, || None).await;
    assert!(placed.is_ok(), "with no engine no spec is read");
    Refusing::Unbound.single_on(&router.policy_registry);
    let unbound = refusal(&router, MODEL).await;
    assert_eq!(unbound.status(), StatusCode::NOT_IMPLEMENTED);
    assert_eq!(
        extract_error_code_from_response(&unbound),
        placement::NO_PLAN_BOUND_CODE
    );
}

/// A worker with no model cards takes a set-up of any model with no engine.
/// Under Grand Central it stands in the list of its own model alone, as it
/// does for any single request: a set-up of another model reads as a model
/// nobody serves.
#[tokio::test]
async fn a_worker_with_no_model_cards_takes_its_own_models_set_ups_under_the_engine() {
    let cardless = || {
        let worker = BasicWorkerBuilder::new(A)
            .worker_type(WorkerType::Regular)
            .health_config(no_health_check())
            .label("realtime", "true");
        router(vec![worker.build()])
    };
    assert_eq!(set_up(&cardless()).await, A);

    let router = cardless();
    preset_on(&router, "round_robin");
    let other = refusal(&router, MODEL).await;
    assert_eq!(other.status(), StatusCode::NOT_FOUND);
    let own = router
        .select_realtime_worker(UNKNOWN_MODEL_ID, None, || None)
        .await;
    assert_eq!(own.expect("a set-up of its own model").url(), A);
}

/// A set-up that names its model by an alias, as a WebSocket upgrade or a
/// WebRTC call may, lands on the model's worker with no engine and under
/// Grand Central: the engine places it over the list of the model's own
/// name, by the binding of that name. The spec here binds the model by its
/// own name alone: a set-up asked under the alias itself finds no plan.
#[tokio::test]
async fn a_set_up_that_names_an_alias_is_placed_over_its_models_list() {
    const ALIAS: &str = "m-latest";
    let aliased = || {
        let worker = BasicWorkerBuilder::new(A)
            .worker_type(WorkerType::Regular)
            .health_config(no_health_check())
            .model(ModelCard::new(MODEL).with_alias(ALIAS))
            .label("realtime", "true");
        router(vec![worker.build()])
    };
    let off = aliased();
    let handle = off.select_realtime_worker(ALIAS, None, || None).await;
    assert_eq!(handle.expect("a realtime worker").url(), A);

    let on = aliased();
    the_models_binding_on(&on);
    let handle = on.select_realtime_worker(ALIAS, None, || None).await;
    assert_eq!(handle.expect("a realtime worker").url(), A);
}

/// Where every worker of the model is over the overload thresholds and the
/// gateway sheds, a set-up is refused with the shed's own 503, with no
/// engine and under Grand Central. A gateway that sheds says so in its
/// document too, and its engine decides under that word.
#[tokio::test]
async fn a_set_up_of_an_overloaded_pool_is_shed_with_no_engine_and_under_the_engine() {
    let overloaded = || {
        let router = router(vec![worker(A, true), worker(B, true)]);
        for url in [A, B] {
            let worker = at(&router, url);
            assert!(router.worker_registry.set_worker_overloaded(&worker, true));
        }
        router.worker_registry.set_overload_shed(true);
        router
    };
    let on = overloaded();
    let mut sheds = PolicySpec::preset("round_robin").expect("a stock preset");
    let mut overload = OverloadSpec::default();
    overload.shed_when_all_vetoed = true;
    sheds.bindings[0].overload = Some(overload);
    spec_on(&on, &sheds);
    for router in [overloaded(), on] {
        let shed = refusal(&router, MODEL).await;
        assert_eq!(shed.status(), StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(
            extract_error_code_from_response(&shed),
            overload::WORKER_OVERLOAD_PROTECTION_SHED_ERROR_CODE
        );
    }
}

/// A decision the engine refuses is a set-up's 500 under the engine's own
/// code, as it is any single request's. With no engine there is none to
/// refuse, and the set-up is placed.
#[tokio::test]
async fn a_set_up_the_engine_refuses_to_decide_is_a_500_under_its_own_code() {
    let router = two_realtime_and_one_plain();
    let placed = router.select_realtime_worker(MODEL, None, || None).await;
    assert!(placed.is_ok(), "with no engine nothing refuses");
    Refusing::Faulted.single_on(&router.policy_registry);
    let faulted = refusal(&router, MODEL).await;
    assert_eq!(faulted.status(), StatusCode::INTERNAL_SERVER_ERROR);
    assert_eq!(
        extract_error_code_from_response(&faulted),
        placement::DECISION_FAILED_CODE
    );
}

/// A loopback stub that answers every request one model list, and the count
/// of the requests it saw.
#[expect(
    clippy::disallowed_methods,
    reason = "test stub server lives for the duration of the test process"
)]
async fn model_lists() -> (String, Arc<AtomicUsize>) {
    let asked = Arc::new(AtomicUsize::new(0));
    let seen = Arc::clone(&asked);
    let app = axum::Router::new().fallback(move || {
        let seen = Arc::clone(&seen);
        async move {
            seen.fetch_add(1, Ordering::SeqCst);
            (
                [(CONTENT_TYPE, "application/json")],
                r#"{"object":"list","data":[{"id":"another","object":"model"}]}"#,
            )
        }
    });
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });
    (format!("http://{addr}"), asked)
}

/// A set-up nobody can take is answered at once under Grand Central. With
/// no engine a miss asks each external worker its model list and looks
/// again. Under the engine nobody is asked.
#[tokio::test]
async fn a_set_up_that_misses_asks_no_model_list_under_the_engine() {
    let (external, asked) = model_lists().await;
    let missing = || {
        let external = BasicWorkerBuilder::new(external.as_str())
            .worker_type(WorkerType::Regular)
            .runtime_type(RuntimeType::External)
            .health_config(no_health_check())
            .model(ModelCard::new("another"));
        router(vec![worker(PLAIN, false), external.build()])
    };
    let asked = || asked.load(Ordering::SeqCst);

    let none = refusal(&missing(), MODEL).await;
    assert_eq!(none.status(), StatusCode::NOT_FOUND);
    assert_eq!(asked(), 1, "with no engine a miss asks the list once");

    let router = missing();
    preset_on(&router, "round_robin");
    let shed = refusal(&router, MODEL).await;
    assert_eq!(shed.status(), StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(asked(), 1, "under the engine nobody is asked");
}

/// A session keeps its placement to its end. Under Grand Central the
/// handle holds the session's load guard: the engine hears the dispatch at
/// the set-up, the hold a session asks of its worker counts nothing more,
/// and the handle's end is the session's. The engine hears that end as one
/// nobody reported: it states no status. A REST relay and a WebRTC bridge
/// ask the hold. A WebSocket session asks none and keeps the handle to its
/// proxy's end: its placement ends there too.
#[tokio::test]
async fn a_session_keeps_its_placement_to_its_handles_end() {
    let router = router(vec![worker(A, true)]);
    let heard = hearing_engine_on(&router.policy_registry);
    let heard = || heard.lock().expect("the stage heard").clone();
    let a = at(&router, A);

    // A session that asks its hold.
    let handle = router.select_realtime_worker(MODEL, None, || None).await;
    let handle = handle.expect("a realtime worker");
    assert_eq!(heard(), ["issued", "dispatched Single"]);
    assert_eq!(a.load(), 1, "the handle counts the session");
    let hold = handle.hold_load(None);
    assert_eq!(a.load(), 1, "and its hold counts nothing more");
    drop(hold);
    assert_eq!((a.load(), heard().len()), (1, 2), "the hold ends nothing");
    drop(handle);
    assert_eq!(a.load(), 0);
    let whole = ["issued", "dispatched Single", "completed Cancelled"];
    assert_eq!(heard(), whole, "an end nobody reported, and no release");

    // A session that asks none.
    let handle = router.select_realtime_worker(MODEL, None, || None).await;
    let handle = handle.expect("a realtime worker");
    assert_eq!((a.load(), heard().len()), (1, 5));
    drop(handle);
    assert_eq!((a.load(), heard().len()), (0, 6));
}

/// A set-up writes no row of the selection metric, with no engine and
/// under Grand Central. The one row here is the typed front's, for the
/// single request placed beside the two set-ups.
#[test]
fn a_set_up_writes_no_row_of_the_selection_metric() {
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("a runtime");
    let rendered = render_with_recorder(|| {
        runtime.block_on(async {
            assert_eq!(set_up(&router(vec![worker(A, true)])).await, A);

            let router = router(vec![worker(A, true)]);
            preset_on(&router, "round_robin");
            assert_eq!(set_up(&router).await, A);
            let (workers, policies) = (&router.worker_registry, &router.policy_registry);
            let placed = placement::OwnPlacer(policies.engine()).select_single(
                workers,
                policies,
                MODEL,
                RoutingPool::HttpRegular,
                None,
                PlacementInputs::default(),
                placement::Stated::nothing,
            );
            assert_eq!(placed.expect("a single request's worker").url(), A);
        });
    });
    let rows: Vec<&str> = rendered
        .lines()
        .filter(|line| line.starts_with("smg_worker_selection_total{"))
        .collect();
    assert_eq!(rows.len(), 1, "{rows:?}");
    assert!(rows[0].ends_with(" 1"), "{rows:?}");
}

#[test]
fn a_realtime_refusal_block_with_a_404_counts_as_a_limit_on_each_transport() {
    use placement::hold::{engine_under, limited_spec};

    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("a runtime");
    let rendered = render_with_recorder(|| {
        runtime.block_on(async {
            let router = router(vec![worker(A, true)]);
            let limits = serde_json::json!([{
                "shared": true, "requests_per_minute": 1, "mode": "enforce",
                "refusal": { "status": 404 }
            }]);
            let spec = limited_spec(PolicySpec::preset("round_robin").expect("a preset"), limits);
            router
                .policy_registry
                .set_engine(engine_under(&router.worker_registry, &spec));
            assert_eq!(set_up(&router).await, A);
            let session = serde_json::from_value(serde_json::json!({
                "type": "realtime", "model": MODEL
            }))
            .expect("a session");
            let rest = router.route_realtime_session(None, None, &session).await;
            let ws = router
                .route_realtime_ws(Request::new(Body::empty()), MODEL)
                .await;
            let offer = webrtc::WebRtcParsedRequest {
                model: MODEL.to_owned(),
                sdp: String::new(),
                session_config: None,
            };
            let rtc = handle_realtime_webrtc(
                RealtimeLabels::HTTP,
                HeaderMap::new(),
                offer,
                router.select_realtime_worker(MODEL, None, || None).await,
                None,
                "127.0.0.1".parse().expect("loopback"),
                None,
                Arc::clone(&router.realtime_registry),
            )
            .await;
            for reply in [rest, ws, rtc] {
                assert_eq!(reply.status(), StatusCode::NOT_FOUND);
                assert_eq!(
                    extract_error_code_from_response(&reply),
                    "policy_rate_limit_exceeded"
                );
            }
        });
    });
    for transport in ["http", "websocket", "webrtc"] {
        let mode = format!(r#"connection_mode="{transport}""#);
        let row = rendered
            .lines()
            .find(|line| {
                line.starts_with("smg_router_request_errors_total{") && line.contains(&mode)
            })
            .expect("one refusal on the transport");
        assert!(row.contains(r#"error_type="rate_limit_error""#), "{row}");
        assert!(row.contains(r#"reason="overload_shed""#), "{row}");
        assert!(row.ends_with(" 1"), "{row}");
    }
}

/// Hands `router` an engine whose admission holds a request behind one send
/// a worker, with the engine's task on the case's runtime
/// ([`holding_engine`]): a set-up in this file's cases, and a chat in the
/// route's hold cases. The task runs once here, so it has read the
/// registry ahead of the case's first request, as a gateway's start lets
/// it: a send told ahead of its worker's join leaves the count of sends at
/// that join. A ticket waits `wait_ms` at the longest.
pub(super) async fn holding_on(router: &Router, wait_ms: u32) {
    let engine = holding_engine(&router.worker_registry, wait_ms, false);
    router.policy_registry.set_engine(engine);
    tokio::task::yield_now().await;
}

/// A set-up that an admission of the spec holds waits in its route, ahead
/// of the upgrade's answer. A typed request of the model stands placed
/// ahead of it and is not sent: its part is booked on the worker's one
/// send, and the set-up waits for its turn meanwhile. Room opens where
/// that request is given up. The turn comes at the engine's upkeep, and
/// the set-up is placed then.
#[tokio::test(start_paused = true)]
async fn a_set_up_an_admission_holds_waits_for_its_turn_and_is_placed() {
    let router = router(vec![worker(A, true)]);
    holding_on(&router, 60_000).await;
    let (workers, policies) = (&router.worker_registry, &router.policy_registry);
    let ahead = placement::OwnPlacer(policies.engine()).select_single(
        workers,
        policies,
        MODEL,
        RoutingPool::HttpRegular,
        None,
        PlacementInputs::default(),
        placement::Stated::nothing,
    );
    let ahead = ahead.expect("the load limit has room");
    let waiting = router.select_realtime_worker(MODEL, None, || None);
    tokio::pin!(waiting);
    let waits = tokio::time::timeout(Duration::from_secs(5), &mut waiting).await;
    assert!(waits.is_err(), "the set-up waits for its turn");
    drop(ahead);
    let placed = waiting.await.expect("the set-up is placed at its turn");
    assert_eq!(placed.url(), A);
}

/// A set-up whose wait runs out is answered the hold's 429 under its own
/// code, with the admission's retry hint. The session ahead of it was
/// sent at its placement. Its send stands in the count of sends until a
/// load report, and none comes here: the load limit reads it behind three
/// upkeeps of the engine.
#[tokio::test(start_paused = true)]
async fn a_set_up_whose_wait_runs_out_is_answered_429() {
    let router = router(vec![worker(A, true)]);
    holding_on(&router, 50).await;
    let first = router.select_realtime_worker(MODEL, None, || None).await;
    let _first = first.expect("the load limit has room");
    let late = refusal(&router, MODEL).await;
    assert_eq!(late.status(), StatusCode::TOO_MANY_REQUESTS);
    let code = extract_error_code_from_response(&late);
    assert_eq!(code, placement::HOLD_TIMEOUT_CODE);
    let hint = late.headers().get(RETRY_AFTER);
    assert_eq!(hint.and_then(|sent| sent.to_str().ok()), Some("3"));
    tokio::time::sleep(Duration::from_secs(3)).await;
    let engine = router.policy_registry.engine().expect("an engine");
    let mut lines = Vec::new();
    engine.admission_load_limits(|line| lines.push((line.used, line.ceiling)));
    assert_eq!(lines, [(1.0, 1.0)], "the session's send stands");
}
