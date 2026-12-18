//! On the regular HTTP router, realtime setup requires a worker labelled `realtime=true`.
//! Grand Central uses the model's single binding and handles misses as for typed requests.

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

const MODEL: &str = "m";

const A: &str = "http://a:8000";
const B: &str = "http://b:8000";
/// The worker that advertises no `realtime` label.
const PLAIN: &str = "http://plain:8000";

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

fn two_realtime_and_one_plain() -> Router {
    router(vec![worker(A, true), worker(B, true), worker(PLAIN, false)])
}

fn spec_on(router: &Router, document: &PolicySpec) {
    let spec = AppliedSpec::validate(document).expect("a valid document");
    engine_on(&router.policy_registry, spec);
}

fn preset_on(router: &Router, preset: &str) {
    spec_on(router, &PolicySpec::preset(preset).expect("a stock preset"));
}

/// The presets used here bind every model. This spec binds only the canonical name.
fn the_models_binding_on(router: &Router) {
    const BINDS_THE_MODEL: &str = r#"{"apiVersion":"smg.policy/v1","generation":1,
        "profiles":{"p":{"filter":["healthy"],"pick":"round-robin"}},
        "bindings":[{"match":{"model":"m"},"profile":"p"}]}"#;
    let document: PolicySpec = serde_json::from_str(BINDS_THE_MODEL).expect("a policy document");
    spec_on(router, &document);
}

fn at(router: &Router, url: &str) -> Arc<dyn Worker> {
    let workers = router.worker_registry.get_all();
    let found = workers.into_iter().find(|worker| worker.url() == url);
    found.expect("a registered worker")
}

/// One request more counted on `worker`, until the guard is let go.
fn busy(worker: Arc<dyn Worker>) -> WorkerLoadGuard {
    WorkerLoadGuard::with_key(worker, None)
}

/// Dropping the handle here ends the session immediately.
async fn set_up(router: &Router) -> String {
    let handle = router.select_realtime_worker(MODEL, None, || None).await;
    handle.expect("a realtime worker").url().to_owned()
}

async fn refusal(router: &Router, model: &str) -> Response {
    let handle = router.select_realtime_worker(model, None, || None).await;
    handle.expect_err("a refusal")
}

/// Without an engine only the guard returned by `hold_load` counts the session.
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

/// Round robin gives both labelled workers turns regardless of load.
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

/// The idle worker wins on load alone but lacks the required label.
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

/// The gateway's stage table declares label support. Rejecting the idle gold worker
/// for lacking `realtime` must not relax `tier=gold`. Shed if no realtime worker matches.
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

/// A served model without realtime workers looks unserved with no engine and unavailable
/// under `round_robin`. A pair-only binding leaves setup without a plan.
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

/// A cardless realtime worker matches any model without an engine. The engine
/// lists it only under its own model, `UNKNOWN_MODEL_ID` here.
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

/// A WebSocket upgrade or WebRTC call may supply an alias. The binding uses the canonical name.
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

/// The spec must match the gateway's choice to shed when all workers for the model are overloaded.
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

/// Without an engine this miss asks healthy external workers for model lists and retries lookup.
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

/// With an engine, the handle's guard reports dispatch at setup and no status on drop.
/// REST and WebRTC holds add no load here. WebSocket keeps just the handle until the proxy ends.
#[tokio::test]
async fn a_session_keeps_its_placement_to_its_handles_end() {
    let router = router(vec![worker(A, true)]);
    let heard = hearing_engine_on(&router.policy_registry);
    let heard = || heard.lock().expect("the stage heard").clone();
    let a = at(&router, A);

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

    let handle = router.select_realtime_worker(MODEL, None, || None).await;
    let handle = handle.expect("a realtime worker");
    assert_eq!((a.load(), heard().len()), (1, 5));
    drop(handle);
    assert_eq!((a.load(), heard().len()), (0, 6));
}

/// The typed request accounts for the lone selection row alongside both setups.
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

/// Allow one send per worker and a ticket wait of at most `wait_ms` milliseconds.
/// As at gateway startup, yield so the engine can read the registry before dispatch.
/// A worker joining clears the count of sends recorded for it before the join.
pub(super) async fn holding_on(router: &Router, wait_ms: u32) {
    let engine = holding_engine(&router.worker_registry, wait_ms, false);
    router.policy_registry.set_engine(engine);
    tokio::task::yield_now().await;
}

/// Releasing the unsent reservation lets setup proceed at upkeep, before the upgrade reply.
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

/// The session counts as sent at placement. With no load report and the session still open,
/// that send counts through three upkeeps.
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

#[tokio::test]
async fn a_realtime_miss_does_not_forward_caller_credentials_to_external_workers() {
    use std::sync::Mutex;

    use axum::{
        http::{header::AUTHORIZATION, HeaderValue},
        routing::{get, post},
        Json,
    };
    use openai_protocol::worker::WorkerSpec;

    let credentials_of = |headers: &HeaderMap| -> Vec<String> {
        ["authorization", "x-api-key", "x-goog-api-key"]
            .into_iter()
            .filter_map(|name| {
                headers
                    .get(name)
                    .and_then(|value| value.to_str().ok())
                    .map(|value| format!("{name}={value}"))
            })
            .collect()
    };

    let local_seen = Arc::new(Mutex::new(Vec::<Vec<String>>::new()));
    let anthropic_seen = Arc::new(Mutex::new(Vec::<Vec<String>>::new()));
    let gemini_seen = Arc::new(Mutex::new(Vec::<Vec<String>>::new()));
    let app = axum::Router::new()
        .route(
            "/local/v1/realtime/sessions",
            post({
                let seen = Arc::clone(&local_seen);
                move |headers: HeaderMap| {
                    let seen = Arc::clone(&seen);
                    async move {
                        seen.lock()
                            .expect("local lock")
                            .push(credentials_of(&headers));
                        Json(serde_json::json!({"id": "sess_1"}))
                    }
                }
            }),
        )
        .route(
            "/anthropic/v1/models",
            get({
                let seen = Arc::clone(&anthropic_seen);
                move |headers: HeaderMap| {
                    let seen = Arc::clone(&seen);
                    async move {
                        seen.lock()
                            .expect("anthropic lock")
                            .push(credentials_of(&headers));
                        Json(serde_json::json!({"data": []}))
                    }
                }
            }),
        )
        .route(
            "/googleapis.com/v1/models",
            get({
                let seen = Arc::clone(&gemini_seen);
                move |headers: HeaderMap| {
                    let seen = Arc::clone(&seen);
                    async move {
                        seen.lock()
                            .expect("gemini lock")
                            .push(credentials_of(&headers));
                        Json(serde_json::json!({"data": []}))
                    }
                }
            }),
        );
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind loopback");
    let addr = listener.local_addr().expect("local addr");
    #[expect(
        clippy::disallowed_methods,
        reason = "owned loopback stub aborted at test end"
    )]
    let server = tokio::spawn(async move {
        axum::serve(listener, app).await.expect("serve");
    });

    let external = |url: String, provider: &str, model: &str, api_key: Option<&str>| {
        let spec: WorkerSpec = serde_json::from_value(serde_json::json!({
            "url": url,
            "runtime_type": "external",
            "provider": provider,
            "models": [{"id": model}],
            "api_key": api_key,
        }))
        .expect("external spec");
        BasicWorkerBuilder::from_spec(spec)
            .health_config(no_health_check())
            .build()
    };

    let router = router(vec![
        worker(&format!("http://{addr}/local"), true),
        external(
            format!("http://{addr}/anthropic"),
            "anthropic",
            "claude-x",
            Some("worker-ant-key"),
        ),
        external(
            format!("http://{addr}/googleapis.com"),
            "gemini",
            "gemini-x",
            None,
        ),
    ]);

    let mut caller_headers = HeaderMap::new();
    caller_headers.insert(
        AUTHORIZATION,
        HeaderValue::from_static("Bearer realtime-caller-secret"),
    );

    let miss = router
        .select_realtime_worker("missing-realtime-model", Some(&caller_headers), || None)
        .await
        .expect_err("unknown realtime model must miss");
    assert_eq!(miss.status(), StatusCode::NOT_FOUND);
    assert_eq!(
        *anthropic_seen.lock().expect("anthropic lock"),
        vec![vec!["x-api-key=worker-ant-key".to_owned()]]
    );
    assert_eq!(
        *gemini_seen.lock().expect("gemini lock"),
        vec![Vec::<String>::new()]
    );

    let session: RealtimeSessionCreateRequest =
        serde_json::from_value(serde_json::json!({"type": "realtime", "model": MODEL}))
            .expect("realtime session request");
    let hit = router
        .route_realtime_session(Some(&caller_headers), None, &session)
        .await;
    server.abort();

    assert_eq!(hit.status(), StatusCode::OK);
    assert_eq!(
        *local_seen.lock().expect("local lock"),
        vec![vec![
            "authorization=Bearer realtime-caller-secret".to_owned()
        ]]
    );
}
