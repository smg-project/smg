//! These tests require a controller build. The route asks for `realtime=true`. Under
//! `TURNS` a controller that honors the demand picks among matching workers. If it knows
//! workers for the model but none match, it sheds under `realtime`.
//! A timely shed ends setup without local placement.
//!
//! Even if the controller ignores the demand, the route checks the primary and alternates
//! in order. It takes the first eligible realtime worker or releases the lease if none
//! qualify. In the tests without holds, the gateway decides locally after such a release
//! or a late answer.
//!
//! With the holding spec in force here, the controller alone places setups in a held band.
//! The controller can queue a setup. If an answer is missing and a retry is possible,
//! the gateway can keep a controller ticket or issue its own for an unanswered first ask.
//! The route waits before answering the upgrade and asks again if the ticket gets a turn.
//! A local setup may finish without yielding. Retry loops yield so timeouts can run.
#![cfg(any(target_os = "linux", target_os = "macos"))]

use std::{
    net::SocketAddr,
    sync::atomic::{AtomicUsize, Ordering},
};

use axum::http::header::RETRY_AFTER;
use metrics_exporter_prometheus::{PrometheusBuilder, PrometheusRecorder};
use openai_protocol::{model_card::ModelCard, worker::WorkerStatus};
use smg_grand_central::{
    engine::{Role, WorkerId},
    service::controller::{Controller, Scope, State},
    store::{HealthPolicy, MemoryStore, Registrant, WorkerFacts},
    worker_host::{Members, Objects},
};
use smg_worker::test_support::no_health_check;
use tokio::sync::Notify;

use super::*;
use crate::{
    app_context::worker_follower_tests::{
        binding_the_tenant_alone, controller_config, gateway_no_controller_answers,
        kept_by_the_controller, link, proven_from_its_first_lead, until, until_one_waits, MODEL,
        PUSHED,
    },
    config::types::RouterConfig,
    middleware::request_id::OWN_REQUEST_ID,
    observability::cache_trace,
    routers::{
        common::placement::hold::{holding_spec, holding_spec_by},
        grpc::backend_client::BasicWorkerBuilder,
    },
    tenant::TenantKey,
};

/// Allow time for another task to run on a busy machine.
const WITHIN: Duration = Duration::from_secs(20);

const LABELLED: &str = "http://told-realtime:8000";
const LABELLED_TOO: &str = "http://told-realtime-too:8000";
const PLAIN: &str = "http://told-plain:8000";
/// Only the gateway knows this realtime worker.
const HERE: &str = "http://held-here:8000";

pub(super) struct Served {
    pub(super) address: SocketAddr,
    pub(super) admin: SocketAddr,
    store: Arc<MemoryStore>,
    holder: Arc<Objects<Members>>,
    stop: Arc<Notify>,
}

/// The controller's sole profile uses round robin.
const TURNS: &str = PUSHED[1];

/// With no `x-talk`, this rule can issue a pinning key. The gateway issues none on realtime setup.
const TURNS_ISSUING: &str = "apiVersion: smg.policy/v1\nview:\n  headers: [x-talk]\nprofiles:\n  default:\n    filter: [healthy]\n    pick: round-robin\nsessions:\n  sticky: {sticky_header: x-talk, issue_session_id: true}\nbindings:\n- match: {model: \"*\"}\n  profile: default\n  sessions: sticky\n";

/// Runs the cases under a leader that accepts the gateway's stated name.
pub(super) async fn under_a_controller<Cases: Future<Output = ()>>(
    spec: &str,
    cases: impl FnOnce(Served) -> Cases,
) {
    under_a_controller_behind(spec, |_| {}, cases).await;
}

/// Prove the list from the first lead so an unserved model gets a shed instead of `Busy`.
async fn under_a_proven_controller<Cases: Future<Output = ()>>(
    spec: &str,
    cases: impl FnOnce(Served) -> Cases,
) {
    under_a_controller_behind(spec, proven_from_its_first_lead, cases).await;
}

/// Run `ahead` after binding and before serving.
async fn under_a_controller_behind<Cases: Future<Output = ()>>(
    spec: &str,
    ahead: fn(&Controller),
    cases: impl FnOnce(Served) -> Cases,
) {
    let file = tempfile::NamedTempFile::new().expect("a spec file");
    std::fs::write(file.path(), spec).expect("the spec is written");
    let mut controller = Controller::bind(controller_config())
        .await
        .expect("the controller binds");
    ahead(&controller);
    controller
        .identity_as_told("gateway")
        .expect("a listener of the configuration");
    controller
        .spec_file(file.path())
        .await
        .expect("the controller takes the file's spec");
    let addresses = controller.addresses();
    let address = addresses
        .of(Scope::Gateway)
        .expect("the gateway scope is mounted");
    let mut readiness = controller.readiness();
    let (store, holder) = (controller.store(), controller.workers());
    let stop = Arc::new(Notify::new());
    let stopped = Arc::clone(&stop);
    let serving = controller.serve(async move {
        stopped.notified().await;
    });
    let run = async {
        assert_eq!(readiness.wait_for(State::Leader).await, Some(State::Leader));
        let served = Served {
            address,
            admin: addresses.admin,
            store,
            holder,
            stop: Arc::clone(&stop),
        };
        cases(served).await;
        // A second word, behind a case that stopped it, wakes nobody.
        stop.notify_one();
    };
    let (serving, ()) = tokio::join!(serving, run);
    serving.expect("the controller stops clean");
}

/// Make the worker ready as registration would and return its controller row ID.
pub(super) fn tell(served: &Served, url: &str, realtime: bool) -> WorkerId {
    let mut stated = WorkerFacts {
        key: url.to_owned(),
        engine: url.to_owned(),
        incarnation: 1,
        role: Role::Single,
        models: vec![MODEL.to_owned()],
        dp_size: 1,
        health: HealthPolicy {
            probes: false,
            ..HealthPolicy::default()
        },
        ..WorkerFacts::default()
    };
    if realtime {
        let label = ("realtime".to_owned(), "true".to_owned());
        stated.labels.extend([label]);
    }
    let (store, holder) = (&served.store, &served.holder);
    let told = holder.upsert(store, stated, Registrant::Control);
    let id = told.expect("the controller's store takes the row").id();
    let revision = holder.read_row(id).expect("the row stands").revision;
    holder.connect_row(store, id, revision);
    id
}

/// Wait for `told` healthy workers, then for a session with the controller.
pub(super) async fn gateway(address: SocketAddr, told: usize) -> (Arc<AppContext>, Router) {
    Box::pin(gateway_of(RouterConfig::default(), address, told)).await
}

/// The cases box this future because it holds the router configuration.
pub(super) async fn gateway_of(
    mut config: RouterConfig,
    address: SocketAddr,
    told: usize,
) -> (Arc<AppContext>, Router) {
    config.grand_central = true;
    config.grand_central_address = Some(address.to_string());
    let app = AppContext::from_config(config, 60, None, None).await;
    let app = Arc::new(app.expect("the gateway starts"));
    let followed = || {
        let workers = app.worker_registry.get_all();
        workers.len() == told && workers.iter().all(|worker| worker.is_healthy())
    };
    until("the workers the controller told", followed).await;
    until("the session with the controller", || link(&app).stands()).await;
    let router = Router::new(&app).await.expect("the HTTP router");
    (app, router)
}

fn hold_here(app: &AppContext) {
    let builder = BasicWorkerBuilder::new(HERE)
        .model(ModelCard::new(MODEL))
        .worker_type(WorkerType::Regular)
        .connection_mode(ConnectionMode::Http)
        .health_config(no_health_check())
        .label("realtime", "true");
    let worker: Arc<dyn Worker> = Arc::new(builder.build());
    worker.set_status(WorkerStatus::Ready);
    let held = app.worker_registry.register(worker);
    held.expect("the gateway's registry takes the worker");
}

type SetUp = Result<Arc<dyn ExternalWorker>, Response>;

/// Setup emits no selection metric. A placement trace names `controller` or the local profile.
async fn set_up(
    router: &Router,
    recorder: &PrometheusRecorder,
    caller: Option<&TenantRequestMeta>,
) -> (SetUp, bool) {
    let (answer, by_controller, _) = set_up_counted(router, recorder, None, caller).await;
    (answer, by_controller)
}

/// At each ask and again at placement after the wait, look up the caller once
/// if `Callers` indicates a tenant read or token limit. Otherwise skip the lookup.
async fn set_up_counted(
    router: &Router,
    recorder: &PrometheusRecorder,
    headers: Option<&HeaderMap>,
    caller: Option<&TenantRequestMeta>,
) -> (SetUp, bool, usize) {
    let lookups = AtomicUsize::new(0);
    let looked_up = || {
        lookups.fetch_add(1, Ordering::Relaxed);
        caller
    };
    let selection = router.select_realtime_worker(MODEL, headers, looked_up);
    let (answer, by_controller) = traced(recorder, selection).await;
    let lookups = lookups.load(Ordering::Relaxed);
    (answer, by_controller, lookups)
}

/// As in `holds::with_rows`, the recorder must cover every poll of the selection future.
async fn traced<T>(recorder: &PrometheusRecorder, selection: impl Future<Output = T>) -> (T, bool) {
    let traced = cache_trace::scope(true, async {
        let answer = selection.await;
        let rows = cache_trace::captured_selections();
        (answer, rows.iter().any(|row| row["policy"] == "controller"))
    });
    let mut traced = std::pin::pin!(traced);
    let polled = std::future::poll_fn(|context| {
        let poll = || Future::poll(traced.as_mut(), context);
        ::metrics::with_local_recorder(recorder, poll)
    });
    polled.await
}

/// Omitting the demand models a controller that ignores it. Placement still applies
/// the route's realtime filter. The session ends here.
async fn asked(router: &Router, demanding: bool) -> Result<String, placement::SingleMiss> {
    let (workers, policies) = (&router.worker_registry, &router.policy_registry);
    let own = placement::OwnPlacer(policies.engine());
    let placement::Decider::Controller(asking) = own.decider(policies) else {
        panic!("a gateway under a controller asks it");
    };
    let realtime = |worker: &dyn Worker| worker.is_realtime_capable();
    let inputs = PlacementInputs {
        candidate_filter: Some(&realtime),
        ..PlacementInputs::default()
    };
    let (pool, stated) = (RoutingPool::HttpRegular, placement::Stated::nothing);
    let ask = if demanding {
        asking.ask_realtime(workers, MODEL, pool, &inputs, stated())
    } else {
        asking.ask(workers, MODEL, pool, None, &inputs, stated())
    };
    let answer = Some(ask.await);
    let placed =
        own.select_single_uncounted(workers, policies, MODEL, pool, inputs, stated, answer);
    let placed = placed.expect("the gateway started its engine");
    placed.map(|placed| GatewayWorker::placed(&placed, None).url().to_owned())
}

fn selection_rows(recorder: &PrometheusRecorder) -> usize {
    let counted = recorder.handle().render();
    let rows = counted.lines();
    rows.filter(|line| line.starts_with("smg_worker_selection_total{"))
        .count()
}

/// Each issued or dispatched lease side books one until it ends or is released.
pub(super) fn booked(served: &Served, row: WorkerId) -> usize {
    let object = served.holder.object(row);
    let object = object.expect("the controller holds the row's object");
    let worker = served.holder.registry().get(&object);
    worker.expect("the object stands").load()
}

/// The sweep a minute ahead expires overdue single leases but may skip a busy file.
/// Dispatched leases have no deadline. Retry if the sweep expires a lease before dispatch arrives.
fn dispatched(served: &Served, row: WorkerId) -> usize {
    let later = Instant::now() + Duration::from_secs(60);
    drop(served.store.expire(later));
    booked(served, row)
}

/// The handle's guard reports dispatch and keeps the lease even if the load hold ends.
#[tokio::test]
async fn a_set_up_under_a_controller_is_placed_by_its_answer_and_leased_to_the_handles_end() {
    let case = |served: Served| async move {
        let told = tell(&served, LABELLED, true);
        let (_app, router) = gateway(served.address, 1).await;
        let recorder = PrometheusBuilder::new().build_recorder();

        let stands = async {
            loop {
                let (answer, by_controller) = set_up(&router, &recorder, None).await;
                let handle = answer.expect("a realtime worker");
                assert_eq!(handle.url(), LABELLED);
                tokio::time::sleep(Duration::from_millis(20)).await;
                if by_controller && dispatched(&served, told) == 1 {
                    break handle;
                }
                drop(handle);
                let left = || booked(&served, told) == 0;
                until("a set-up passed over to leave the controller's file", left).await;
            }
        };
        let handle = tokio::time::timeout(WITHIN, stands).await;
        let handle = handle.unwrap_or_else(|_| panic!("timed out waiting for the controller's"));

        let hold = handle.hold_load(None);
        assert_eq!(dispatched(&served, told), 1, "the hold says nothing more");
        drop(hold);
        assert_eq!(dispatched(&served, told), 1, "and its end ends nothing");
        drop(handle);
        let left = || booked(&served, told) == 0;
        until("the session's end to leave the controller's file", left).await;
        assert_eq!(selection_rows(&recorder), 0, "a set-up counts no selection");
    };
    under_a_controller(TURNS, case).await;
}

/// Without the demand, round robin alternates the primary and offers the other worker as backup.
#[tokio::test]
async fn a_model_with_a_worker_of_no_realtime_label_places_its_set_ups_on_the_one_with_it() {
    let case = |served: Served| async move {
        let rows = [tell(&served, PLAIN, false), tell(&served, LABELLED, true)];
        let (_app, router) = gateway(served.address, 2).await;
        let recorder = PrometheusBuilder::new().build_recorder();

        let demanded = async {
            let mut in_a_row = 0;
            while in_a_row < 4 {
                let (answer, by_controller) = set_up(&router, &recorder, None).await;
                let handle = answer.expect("a realtime worker");
                assert_eq!(handle.url(), LABELLED, "the worker with the label");
                in_a_row = if by_controller { in_a_row + 1 } else { 0 };
                tokio::task::yield_now().await;
            }
        };
        let demanded = tokio::time::timeout(WITHIN, demanded).await;
        demanded.unwrap_or_else(|_| panic!("timed out waiting for the controller's four in a row"));
        let unstated = async {
            let mut in_a_row = 0;
            while in_a_row < 4 {
                let (placed, by_controller) = traced(&recorder, asked(&router, false)).await;
                assert_eq!(placed.as_deref(), Ok(LABELLED), "the worker with the label");
                in_a_row = if by_controller { in_a_row + 1 } else { 0 };
                tokio::task::yield_now().await;
            }
        };
        let unstated = tokio::time::timeout(WITHIN, unstated).await;
        unstated.unwrap_or_else(|_| panic!("timed out waiting for four in a row of the older ask"));
        let left = || rows.iter().all(|row| booked(&served, *row) == 0);
        until("every lease to leave the controller's file", left).await;
        assert_eq!(selection_rows(&recorder), 0, "a set-up counts no selection");
    };
    under_a_controller(TURNS, case).await;
}

/// A shed under `realtime` issues no lease, so there is nothing to release.
#[tokio::test]
async fn a_model_with_no_realtime_worker_at_the_controller_is_shed_under_the_demand() {
    let case = |served: Served| async move {
        let plain = tell(&served, PLAIN, false);
        let (app, router) = gateway(served.address, 1).await;
        hold_here(&app);
        let recorder = PrometheusBuilder::new().build_recorder();

        for _ in 0..8 {
            let (placed, by_controller) = traced(&recorder, asked(&router, false)).await;
            assert_eq!(placed.as_deref(), Ok(HERE), "the worker with the label");
            assert!(!by_controller, "the gateway's own engine decides");
        }
        let left = || booked(&served, plain) == 0;
        until("the leases given up to leave the controller's file", left).await;

        let missed = async {
            loop {
                match asked(&router, true).await {
                    Err(miss) => break miss,
                    Ok(url) => assert_eq!(url, HERE, "decided here, behind the wait"),
                }
                tokio::task::yield_now().await;
            }
        };
        let missed = tokio::time::timeout(WITHIN, missed).await;
        let missed = missed.unwrap_or_else(|_| panic!("timed out waiting for the demand's shed"));
        assert_eq!(missed, placement::SingleMiss::Shed("realtime"));
        let refused = async {
            loop {
                match set_up(&router, &recorder, None).await {
                    (Err(refused), _) => break refused,
                    (Ok(handle), by_controller) => {
                        assert_eq!(handle.url(), HERE, "the gateway's own worker");
                        assert!(!by_controller, "the controller sheds the set-up");
                    }
                }
                tokio::task::yield_now().await;
            }
        };
        let refused = tokio::time::timeout(WITHIN, refused).await;
        let refused = refused.unwrap_or_else(|_| panic!("timed out waiting for the refusal"));
        assert_eq!(refused.status(), StatusCode::SERVICE_UNAVAILABLE);
        let code = extract_error_code_from_response(&refused);
        assert_eq!(code, placement::NO_AVAILABLE_WORKERS_CODE);
        let hint = refused.headers().get(RETRY_AFTER);
        assert_eq!(hint.and_then(|hint| hint.to_str().ok()), Some("1"));
        assert_eq!(booked(&served, plain), 0, "the shed issued no lease");
        assert_eq!(selection_rows(&recorder), 0, "a set-up counts no selection");
    };
    under_a_controller(TURNS, case).await;
}

#[tokio::test]
async fn a_controllers_shed_is_a_set_ups_answer() {
    let case = |served: Served| async move {
        let (app, router) = gateway(served.address, 0).await;
        hold_here(&app);
        let recorder = PrometheusBuilder::new().build_recorder();

        let shed = async {
            loop {
                match set_up(&router, &recorder, None).await {
                    (Err(shed), _) => break shed,
                    (Ok(handle), by_controller) => {
                        assert_eq!(handle.url(), HERE, "the gateway's own worker");
                        assert!(!by_controller, "the controller knows no worker");
                    }
                }
                tokio::task::yield_now().await;
            }
        };
        let shed = tokio::time::timeout(WITHIN, shed).await;
        let shed = shed.unwrap_or_else(|_| panic!("timed out waiting for the controller's shed"));
        assert_eq!(shed.status(), StatusCode::SERVICE_UNAVAILABLE);
        let code = extract_error_code_from_response(&shed);
        assert_eq!(code, placement::NO_AVAILABLE_WORKERS_CODE);
        let hint = shed.headers().get(RETRY_AFTER);
        assert_eq!(hint.and_then(|hint| hint.to_str().ok()), Some("1"));
    };
    under_a_proven_controller(TURNS, case).await;
}

/// The pushed spec binds only `auth:acme`, even when the gateway decides after disconnect.
#[tokio::test]
async fn an_asked_set_up_is_taken_by_the_binding_its_caller_names() {
    let case = |served: Served| async move {
        let told = tell(&served, LABELLED, true);
        let (app, router) = gateway(served.address, 1).await;
        let recorder = PrometheusBuilder::new().build_recorder();
        let acme = TenantRequestMeta::new(TenantKey::new("auth:acme"));
        let other = TenantRequestMeta::new(TenantKey::new("auth:other"));
        let binds = || {
            let callers = app.policy_registry.callers();
            let stated = callers.states(placement::Stated::nothing(), Some(&acme));
            stated.tenant != 0
        };
        until("the spec that binds the tenant", binds).await;
        let unbound = || async {
            for caller in [Some(&other), None] {
                let (answer, _) = set_up(&router, &recorder, caller).await;
                let refusal = answer.expect_err("a set-up no binding takes");
                assert_eq!(refusal.status(), StatusCode::NOT_IMPLEMENTED);
            }
        };

        let theirs = async {
            loop {
                let asked = set_up_counted(&router, &recorder, None, Some(&acme)).await;
                let (answer, by_controller, lookups) = asked;
                let handle = answer.expect("the tenant's set-up");
                assert_eq!(handle.url(), LABELLED);
                assert_eq!(lookups, 2, "stated at the ask, and again behind the wait");
                if by_controller {
                    break;
                }
                tokio::task::yield_now().await;
            }
        };
        let theirs = tokio::time::timeout(WITHIN, theirs).await;
        theirs.unwrap_or_else(|_| panic!("timed out waiting for the controller's answer"));
        unbound().await;
        let left = || booked(&served, told) == 0;
        until("the set-ups to leave the controller's file", left).await;

        served.stop.notify_one();
        until("the session's end", || !link(&app).stands()).await;
        let (answer, by_controller) = set_up(&router, &recorder, Some(&acme)).await;
        let handle = answer.expect("the tenant's set-up, decided here");
        assert_eq!(handle.url(), LABELLED);
        assert!(!by_controller, "the gateway's own engine decides");
        unbound().await;
    };
    under_a_controller(&binding_the_tenant_alone("auth:acme"), case).await;
}

/// Only the controller checks this limit on reported queue depth and the count of sends.
/// With nobody serving its address, the gateway ticket gets no turn.
#[tokio::test]
async fn a_set_up_no_controller_answers_waits_its_whole_wait() {
    let spec = holding_spec_by(true, 300, false);
    let app = gateway_no_controller_answers(RouterConfig::default(), spec).await;
    hold_here(&app);
    let router = Router::new(&app).await.expect("the HTTP router");
    let asked = Instant::now();
    let answer = router.select_realtime_worker(MODEL, None, || None).await;
    let waited = asked.elapsed();
    let late = answer.expect_err("a held set-up gets no turn");
    assert_eq!(late.status(), StatusCode::TOO_MANY_REQUESTS);
    let hint = late.headers().get(RETRY_AFTER);
    assert_eq!(hint.and_then(|sent| sent.to_str().ok()), Some("3"));
    assert!(waited >= Duration::from_millis(300), "{waited:?}");
}

/// Setup leaves `issued_session` unset at both ask and placement. Issuing a key for the
/// repeated request ID would pin all four controller placements to one worker.
#[tokio::test]
async fn a_set_up_asked_of_a_controller_is_issued_no_session_id() {
    let case = |served: Served| async move {
        let rows = [
            tell(&served, LABELLED, true),
            tell(&served, LABELLED_TOO, true),
        ];
        let (app, router) = gateway(served.address, 2).await;
        let engine = app.policy_registry.engine().expect("the engine runs");
        until("the pushed spec that issues ids", || {
            engine.issues_session_ids()
        })
        .await;
        let recorder = PrometheusBuilder::new().build_recorder();
        let mut headers = HeaderMap::new();
        headers.insert(&OWN_REQUEST_ID, "set-up-1".parse().expect("an id"));

        let asked = async {
            let mut in_a_row = Vec::new();
            while in_a_row.len() < 4 {
                let asked = set_up_counted(&router, &recorder, Some(&headers), None).await;
                let (answer, by_controller, _) = asked;
                let handle = answer.expect("a realtime worker");
                if by_controller {
                    in_a_row.push(handle.url().to_owned());
                } else {
                    in_a_row.clear();
                }
                tokio::task::yield_now().await;
            }
            in_a_row
        };
        let placed = tokio::time::timeout(WITHIN, asked).await;
        let placed = placed
            .unwrap_or_else(|_| panic!("timed out waiting for the controller's four in a row"));
        assert!(
            placed.iter().any(|url| *url != placed[0]),
            "{placed:?}: no pin holds the set-ups of one own id to one worker"
        );
        let left = || rows.iter().all(|row| booked(&served, *row) == 0);
        until("every lease to leave the controller's file", left).await;
    };
    under_a_controller(TURNS_ISSUING, case).await;
}

/// A `Hello` listing no leases under the same name within the grace period frees the old lease.
/// The other gateway's ticket must get a turn while the first session's handle is still live.
#[tokio::test]
async fn a_gateway_that_starts_again_gives_a_load_limit_back_the_session_it_left() {
    use crate::app_context::worker_follower_tests::{front_that_ends, keeper_under};

    let spec = holding_spec(60_000, false);
    let pushed = spec.digest().expect("the spec's digest");
    let spec = serde_json::to_string(&spec).expect("the spec's text");
    let case = |served: Served| async move {
        let told = tell(&served, LABELLED, true);
        let took = |app: &AppContext| {
            let engine = app.policy_registry.engine().expect("the engine runs");
            engine.spec().digest() == Some(pushed)
        };

        let (front, end) = front_that_ends(served.address).await;
        let (before, router) = gateway(front, 1).await;
        until("the spec at the first gateway", || took(&before)).await;
        let name = before.stated_name.clone().expect("the name it stated");
        let stands = async {
            loop {
                let answer = router.select_realtime_worker(MODEL, None, || None).await;
                let handle = answer.expect("a realtime worker");
                tokio::time::sleep(Duration::from_millis(20)).await;
                if dispatched(&served, told) == 1 {
                    break handle;
                }
                drop(handle);
                let left = || booked(&served, told) == 0;
                until("a set-up passed over to leave the controller's file", left).await;
            }
        };
        let handle = tokio::time::timeout(WITHIN, stands).await;
        let handle = handle.expect("the session's lease, dispatched");

        // Port zero gives the second gateway a distinct name.
        let settings = RouterConfig {
            port: 0,
            ..RouterConfig::default()
        };
        let (other, asked) = Box::pin(gateway_of(settings, served.address, 1)).await;
        until("the spec at the second gateway", || took(&other)).await;
        let set_up = || Box::pin(asked.select_realtime_worker(MODEL, None, || None));
        let (ahead, held) = until_one_waits(set_up).await;
        assert!(ahead.is_empty(), "the set-up waits behind the session");

        // Disconnect without reporting the session's end.
        end.send_replace(true);
        let again = keeper_under(served.address, name).await;

        let placed = tokio::time::timeout(WITHIN, held).await;
        let placed = placed.expect("the controller tells the turn");
        assert!(placed.is_ok(), "the set-up is placed at its turn");
        drop(handle);
        again.stop().await;
    };
    Box::pin(under_a_controller(&spec, case)).await;
}

/// Reserve the only send without dispatching it to isolate the ticket's turn from send
/// completion. A realtime setup would dispatch immediately.
#[tokio::test]
async fn a_set_up_its_controller_holds_waits_for_its_turn_and_is_placed() {
    let spec = holding_spec(60_000, false);
    let pushed = spec.digest().expect("the spec's digest");
    let spec = serde_json::to_string(&spec).expect("the spec's text");
    let case = |served: Served| async move {
        let _told = tell(&served, LABELLED, true);
        let (app, router) = gateway(served.address, 1).await;
        let engine = app.policy_registry.engine().expect("the engine runs");
        until("the controller's spec in force", || {
            engine.spec().digest() == Some(pushed)
        })
        .await;
        let ahead = kept_by_the_controller(&app).await;
        let set_up = || Box::pin(router.select_realtime_worker(MODEL, None, || None));
        let (placed_ahead, held) = until_one_waits(set_up).await;
        assert!(placed_ahead.is_empty(), "the first set-up waits");
        drop(ahead);
        let placed = tokio::time::timeout(WITHIN, held).await;
        let placed = placed.expect("the controller tells the turn");
        assert!(placed.is_ok(), "the set-up is placed at its turn");
    };
    under_a_controller(&spec, case).await;
}
