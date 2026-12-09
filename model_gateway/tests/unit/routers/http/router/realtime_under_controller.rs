//! A realtime session's set-up on the regular HTTP router of a gateway
//! under a controller. The controller is asked for the set-up's worker, as
//! it is for any single request of the model, and its answer places the
//! session: the controller's file holds the session's lease from the
//! set-up to the handle's end. The ask states the set-up's demand, a
//! worker that takes a realtime session: a controller that reads it picks
//! among the workers that advertise the `realtime` label, and sheds a
//! model that has none under `realtime`. A controller built before the
//! demand reads none of it, so the route's rule holds its answer too: the
//! first of the answer's targets that advertises the label is taken. An
//! answer with none is given up, and the gateway's own engine decides
//! among the workers that advertise it. A controller's shed is the
//! set-up's answer. No set-up writes a row of the selection metric,
//! whoever decides it. A set-up states its caller, at the ask and where
//! its answer is placed. It is issued no session id at either.
//! A set-up that an admission holds waits in its route under a
//! controller's address too, and one that its controller's admission
//! holds waits for the turn it tells.
//! A gateway that starts again under its name gives its controller's load
//! limit back the session that its process before left.
//!
//! The cases stand on the two targets that build a controller.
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

/// How long a step of another task may take: far more than a busy machine
/// needs.
const WITHIN: Duration = Duration::from_secs(20);

/// A worker the controller is told, which advertises the `realtime` label.
const LABELLED: &str = "http://told-realtime:8000";
/// A second worker the controller is told, which advertises the label too.
const LABELLED_TOO: &str = "http://told-realtime-too:8000";
/// A worker the controller is told, which advertises no such label.
const PLAIN: &str = "http://told-plain:8000";
/// A worker that advertises the label and stands in the gateway's registry
/// alone: its controller was never told it.
const HERE: &str = "http://held-here:8000";

/// What a case holds of a served controller: the address of its gateway
/// listener, the address of its admin listener, its store, the holder of
/// its worker objects, and the word that stops it ahead of the case's end.
pub(super) struct Served {
    pub(super) address: SocketAddr,
    pub(super) admin: SocketAddr,
    store: Arc<MemoryStore>,
    holder: Arc<Objects<Members>>,
    stop: Arc<Notify>,
}

/// The spec of a controller whose one profile takes turns over the workers
/// it is told.
const TURNS: &str = PUSHED[1];

/// [`TURNS`] under a sessions rule that issues ids: a request that brings
/// no key under `x-talk` is issued one, and pinned by it.
const TURNS_ISSUING: &str = "apiVersion: smg.policy/v1\nview:\n  headers: [x-talk]\nprofiles:\n  default:\n    filter: [healthy]\n    pick: round-robin\nsessions:\n  sticky: {sticky_header: x-talk, issue_session_id: true}\nbindings:\n- match: {model: \"*\"}\n  profile: default\n  sessions: sticky\n";

/// Serves a controller for the time of `cases`, leading, over the policy
/// spec `spec`. It takes a gateway's name as told.
pub(super) async fn under_a_controller<Cases: Future<Output = ()>>(
    spec: &str,
    cases: impl FnOnce(Served) -> Cases,
) {
    under_a_controller_behind(spec, |_| {}, cases).await;
}

/// [`under_a_controller`] for a controller whose list of workers is proven
/// from its first lead ([`proven_from_its_first_lead`]).
async fn under_a_proven_controller<Cases: Future<Output = ()>>(
    spec: &str,
    cases: impl FnOnce(Served) -> Cases,
) {
    under_a_controller_behind(spec, proven_from_its_first_lead, cases).await;
}

/// [`under_a_controller`] behind `ahead`, which is handed the controller
/// once it is bound, before it serves.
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

/// Tells the controller a regular worker of [`MODEL`] at `url`, made ready
/// there as a registration makes one, and answers the id of the row it
/// keeps of it. The worker advertises the `realtime` label where
/// `realtime` says so, as a registration's label states one.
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

/// A gateway under the controller at `address`, started, with its regular
/// HTTP router: it follows the `told` workers of its controller, each
/// ready, and its session stands.
pub(super) async fn gateway(address: SocketAddr, told: usize) -> (Arc<AppContext>, Router) {
    Box::pin(gateway_of(RouterConfig::default(), address, told)).await
}

/// [`gateway`] with the settings of `config` beside its controller's
/// address. Its future holds those settings: a case awaits it boxed.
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

/// Registers at the gateway alone a ready regular worker of [`MODEL`] at
/// [`HERE`], which advertises the `realtime` label: one its controller was
/// never told.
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

/// What a set-up is answered: the session's handle, or the refusal.
type SetUp = Result<Arc<dyn ExternalWorker>, Response>;

/// One set-up of [`MODEL`], counted under `recorder`, the case's own: its
/// answer, and whether the controller's answer placed it. `caller` is the
/// meta its request holds, or none. The set-up's decision record says who
/// placed it: its row names the policy `controller` for a controller's
/// placement, and a profile of the gateway's own spec for one its own
/// engine decided. The selection series cannot say it, since a set-up
/// writes no row there. A selection counts where its future is polled, so
/// every poll runs under the recorder.
async fn set_up(
    router: &Router,
    recorder: &PrometheusRecorder,
    caller: Option<&TenantRequestMeta>,
) -> (SetUp, bool) {
    let (answer, by_controller, _) = set_up_counted(router, recorder, None, caller).await;
    (answer, by_controller)
}

/// [`set_up`] under `headers`, and the times the route looked its caller's
/// record up. A statement of the caller looks it up once, under a spec that
/// reads a caller, and never under another.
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

/// One `selection` with its decision record kept, counted under `recorder`:
/// its answer, and whether the controller's answer placed it ([`set_up`]).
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

/// The two halves of an asked set-up of [`MODEL`], made here as the route
/// makes them: the worker placed, by its URL, or the miss. `demanding`
/// says whether the ask states the set-up's demand, as the route's does.
/// An ask that states none is what a controller built before the demand
/// reads of the route's frame. The placing is the route's own, by its
/// rule, and the session ends here.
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

/// The rows of the selection metric counted under `recorder`.
fn selection_rows(recorder: &PrometheusRecorder) -> usize {
    let counted = recorder.handle().render();
    let rows = counted.lines();
    rows.filter(|line| line.starts_with("smg_worker_selection_total{"))
        .count()
}

/// The controller's own count on its object of the worker `row`, which its
/// leases step: a side that is issued or dispatched books one there, and
/// its end or its release gives the count back.
pub(super) fn booked(served: &Served, row: WorkerId) -> usize {
    let object = served.holder.object(row);
    let object = object.expect("the controller holds the row's object");
    let worker = served.holder.registry().get(&object);
    worker.expect("the object stands").load()
}

/// [`booked`] behind the controller's own sweep of its leases, run here as
/// of a minute from now ([`MemoryStore::expire`]). The sweep ends every
/// lease whose dispatch nobody named in time, so what stays booked stands
/// dispatched: a dispatched lease has no time bound.
fn dispatched(served: &Served, row: WorkerId) -> usize {
    let later = Instant::now() + Duration::from_secs(60);
    drop(served.store.expire(later));
    booked(served, row)
}

/// A set-up under a controller is asked of it, and its answer places the
/// session. The controller is told one worker, which advertises the
/// `realtime` label: every worker it may pick takes the session, so it
/// decides the set-up wholly.
///
/// The set-up's decision record says who placed it ([`set_up`]). A set-up
/// whose answer came behind the wait is the gateway's own and is passed
/// over. So is one whose dispatch had not crossed the link when the case
/// ran the sweep. The case asks until a set-up stands, and needs no answer
/// inside the wait.
///
/// The session's lease stands dispatched on the controller's file from the
/// set-up on ([`dispatched`]): the handle's load guard said the dispatch.
/// The hold a session asks of its worker says nothing more, and its end
/// ends nothing. The handle's end is the session's: the controller hears
/// it, and the lease leaves its file. No set-up wrote a row of the
/// selection metric.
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
                // The dispatch crosses the link behind the set-up.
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

/// A model one of whose workers advertises no `realtime` label. The
/// route's ask states the set-up's demand, so the controller holds its
/// turns to the worker that advertises the label: every set-up lands
/// there, whoever decides it. The case asks until the controller's answers
/// placed four set-ups in a row.
///
/// A controller built before the demand reads none of it. Its turns pick
/// each of the two workers it is told, and each answer names the other as
/// its alternate. Where such an answer is placed the route's rule holds:
/// the first target that advertises the label is taken, the pick or its
/// alternate. The case makes that ask itself ([`asked`]), until the
/// controller's answers placed four in a row there too. The sessions
/// ended: the controller's file ends empty.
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
                // A set-up that asked nobody awaited nothing: the loop
                // yields, so the bound over it is read.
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
                // As above: a set-up that asked nobody awaited nothing.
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

/// A model none of whose workers the controller knows to take a realtime
/// session. The controller is told one worker, which advertises no label,
/// and the gateway holds a labelled worker its controller was never told.
///
/// A controller built before the demand reads none of it: the worker it is
/// told is every answer's one target. Such an answer is given up, and the
/// gateway's own engine decides. The case makes that ask itself
/// ([`asked`]). No set-up lands on the controller's worker and none is
/// refused: each lands on the gateway's own, by the gateway's own engine,
/// and the lease of the answer given up is released. A set-up placed past
/// the route's rule would land on the controller's worker.
///
/// The route's ask states the demand, and the controller sheds the set-up
/// under `realtime`: it issues no lease, and none is given up. Its shed is
/// the set-up's answer: the route refuses it as a pool that is down, with
/// its retry hint, and the gateway's own engine is not asked. A set-up
/// whose answer came behind the wait is decided here and lands on the
/// gateway's own worker, so the case asks until one is shed: the two
/// halves first, for the stage the miss names, and then the route.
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
                // As above: a set-up that asked nobody awaited nothing.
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

/// A controller's shed is a set-up's answer. The controller holds a spec
/// and no worker of the model, so it sheds every set-up. The gateway holds
/// a worker that advertises the `realtime` label, which its controller was
/// never told: the gateway's own engine places a set-up there, and placed
/// every set-up before one was asked of the controller. A set-up the
/// controller sheds inside the wait is refused as a pool that is down,
/// with its retry hint, and the gateway's own engine is not asked. One
/// whose answer came behind the wait is decided here and lands on that
/// worker, so the case asks until one is shed. The controller's list is
/// proven from its first lead ([`under_a_proven_controller`]): under an
/// unproven list it would answer `Busy`, and shed nothing for want of a
/// worker.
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
                // As above: a set-up that asked nobody awaited nothing.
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

/// A set-up asked of a controller states its caller, at the ask and where
/// its answer is placed: its route looks the caller's record up twice, the
/// second time behind the wait. The controller's spec binds the tenant
/// `auth:acme` alone, and the gateway runs it as pushed. A controller that
/// serves finds the binding by the tenant the ask's frame states: its own
/// answer places that tenant's set-up. It declines every other caller's,
/// and one that holds no meta: such a set-up reads the 501 of a model no
/// plan binds. A set-up whose answer came behind the wait is the gateway's
/// own, so the case asks until the controller's answer places the tenant's.
///
/// With the controller gone the ask finds no answer, and the gateway's own
/// engine decides the set-up as it is stated where an answer is placed.
/// The tenant's set-up is placed still, and no other caller's.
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
            let stated = callers.states(placement::Stated::nothing(), None, Some(&acme));
            stated.tenant != 0
        };
        until("the spec that binds the tenant", binds).await;
        // What any other caller's set-up reads, whoever decides it.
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
                // As above: a set-up that asked nobody awaited nothing.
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

/// A set-up that an admission holds waits in its route under a controller's
/// address too. Nobody serves the address here, so the ask finds no answer
/// and the gateway places no set-up of a held band by itself: only the
/// controller places one, and the gateway reads no load limit for it. This
/// spec's load limit reads a load report. The set-up takes a ticket
/// of the gateway's own, whose turn never comes, waits its whole wait and
/// is answered the hold's 503 with the admission's retry hint.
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
    assert_eq!(late.status(), StatusCode::SERVICE_UNAVAILABLE);
    let hint = late.headers().get(RETRY_AFTER);
    assert_eq!(hint.and_then(|sent| sent.to_str().ok()), Some("3"));
    assert!(waited >= Duration::from_millis(300), "{waited:?}");
}

/// A set-up is issued no session id where its controller is asked either:
/// its ask lends its request no value, so its frame states no issued id
/// and the controller pins none for it. Here the controller's spec issues
/// ids and takes turns over two workers that both advertise the label, and
/// every set-up bears one own id. A set-up that was issued an id would
/// state it as its key, and each one behind the first would follow that
/// id's pin to one worker. The case asks until the controller's answers
/// placed four set-ups in a row: its turns reach both workers.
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
                // As above: a set-up that asked nobody awaited nothing.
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

/// A gateway that starts again under its name gives its controller's load
/// limit back the session that the process before left. The controller's
/// spec holds a request behind one send on a worker ([`holding_spec`]). A
/// first gateway's set-up is placed, and its handle is kept: the session's
/// lease stands dispatched on the controller's file ([`dispatched`]), as
/// the first case of this file tells. A second gateway's set-up then waits
/// on the controller's ticket, behind that send.
///
/// The first gateway goes with no word: the address it dialed ends its
/// streams ([`front_that_ends`]), so the controller hears no end of its
/// session. Inside the grace period a link keeper says `Hello` under the
/// name the first gateway stated ([`keeper_under`]). It holds nothing, and
/// its `Hello` says so. The controller releases the lease that the process
/// before left, which ends its send: the set-up that waited is told its
/// turn and is placed, while the case still keeps the first handle.
///
/// Each gateway asks behind the controller's spec in force there, so the
/// controller alone places a set-up: one whose ask got no answer in time
/// waits on a ticket of the gateway's own and asks again.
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

        // The process before: its session's lease stands dispatched. A
        // set-up whose dispatch had not crossed the link at the sweep is
        // passed over, and the next one asked.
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

        // Another gateway's set-up waits behind that send. Under port 0
        // that gateway states a name of its own.
        let settings = RouterConfig {
            port: 0,
            ..RouterConfig::default()
        };
        let (other, asked) = Box::pin(gateway_of(settings, served.address, 1)).await;
        until("the spec at the second gateway", || took(&other)).await;
        let set_up = || Box::pin(asked.select_realtime_worker(MODEL, None, || None));
        let (ahead, held) = until_one_waits(set_up).await;
        assert!(ahead.is_empty(), "the set-up waits behind the session");

        // The first gateway goes with no word. Inside the grace period a
        // keeper says `Hello` under its name, and holds nothing.
        end.send_replace(true);
        let again = keeper_under(served.address, name).await;

        // The controller released the lease that the process before left:
        // the set-up that waited is told its turn, and is placed.
        let placed = tokio::time::timeout(WITHIN, held).await;
        let placed = placed.expect("the controller tells the turn");
        assert!(placed.is_ok(), "the set-up is placed at its turn");
        drop(handle);
        again.stop().await;
    };
    Box::pin(under_a_controller(&spec, case)).await;
}

/// A set-up its controller's admission holds waits in its route, ahead of
/// the upgrade's answer, and is asked of the controller again at the turn
/// the controller tells. The controller's catalog says that it holds
/// requests, and its spec holds a request behind one send on a worker
/// ([`holding_spec`]). A placement ahead keeps that send, unsent: its
/// lease books the load limit's one place. The first set-up is answered the
/// controller's ticket and waits on it. Once the placement ahead is let go
/// the controller tells the turn, and the set-up that waited is placed.
///
/// The placement ahead is no set-up, which is sent where it is placed: the
/// case holds the route's wait and its turn, and no rule of a send's end.
/// It asks behind the controller's spec in force at the gateway: a set-up
/// whose ask got no answer in time then waits on a ticket of the gateway's
/// own, where a spec that holds nothing would place it.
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
