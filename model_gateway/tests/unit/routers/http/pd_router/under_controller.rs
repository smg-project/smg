//! The pair route of a gateway under a controller. The controller is asked
//! for both workers of a pair ahead of the route's admission, and its
//! decision places the pair on the gateway's own objects of the two. Where
//! the controller is gone, the gateway's own engine decides the pair.
//!
//! The cases stand on the two targets that build the controller's client.
#![cfg(any(target_os = "linux", target_os = "macos"))]

use std::{
    net::SocketAddr,
    sync::atomic::{AtomicBool, Ordering},
    time::Duration,
};

use openai_protocol::{model_card::ModelCard, worker::WorkerStatus};
use serde_json::json;
use smg_grand_central::{
    document::{DecodePick, PolicySpec},
    engine::{fingerprint, Role},
    service::controller::{Controller, Scope, State},
    store::{GatewayId, HealthPolicy, MemoryStore, Registrant, WorkerFacts},
    worker_host::{Members, Objects},
};
use smg_worker::{identity::basic::ConnectionMode, test_support::no_health_check};
use tokio::sync::oneshot;

use super::{
    tests::{create_test_pd_router, spawn_recording_stub},
    *,
};
use crate::{
    app_context::worker_follower_tests::controller_config,
    config::{RouterConfig, RoutingMode},
    routers::grpc::backend_client::BasicWorkerBuilder,
    tenant::TenantKey,
};

const MODEL: &str = "sample-model";
/// How long a step of another task may take: far more than a busy machine
/// needs.
const WITHIN: Duration = Duration::from_secs(20);

/// Waits until `reached` holds, or panics with `what` once [`WITHIN`] has
/// passed: the gateway's follower and its link are tasks of their own.
async fn until(what: &str, mut reached: impl FnMut() -> bool) {
    let waited = tokio::time::timeout(WITHIN, async {
        while !reached() {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    });
    waited
        .await
        .unwrap_or_else(|_| panic!("timed out waiting for {what}"));
}

/// Tells the controller a worker of `role` at `url` that serves [`MODEL`],
/// made ready there as a registration makes one.
fn tell_worker(holder: &Objects<Members>, store: &Arc<MemoryStore>, url: &str, role: Role) {
    let stated = WorkerFacts {
        key: url.to_owned(),
        engine: url.to_owned(),
        incarnation: 1,
        role,
        models: vec![MODEL.to_owned()],
        dp_size: 1,
        health: HealthPolicy {
            probes: false,
            ..HealthPolicy::default()
        },
        ..WorkerFacts::default()
    };
    let id = holder
        .upsert(store, stated, Registrant::Control)
        .expect("the controller's store takes the row")
        .id();
    let revision = holder.read_row(id).expect("the row stands").revision;
    holder.connect_row(store, id, revision);
}

/// Registers at the gateway alone a ready worker of `role` at `url` that
/// serves [`MODEL`]: one its controller was never told.
fn hold_here(router: &PDRouter, url: &str, role: WorkerType) {
    let builder = BasicWorkerBuilder::new(url)
        .model(ModelCard::new(MODEL))
        .worker_type(role)
        .connection_mode(ConnectionMode::Http)
        .health_config(no_health_check());
    let worker: Arc<dyn Worker> = Arc::new(builder.build());
    worker.set_status(WorkerStatus::Ready);
    let held = router.worker_registry.register(worker);
    held.expect("the gateway's registry takes the worker");
}

/// A controller that holds `spec`, bound and not served yet, with the
/// addresses of its gateway scope and of its control scope, and the file
/// its spec stands in: a case keeps the file for the controller's time.
async fn controller_holding(
    spec: &PolicySpec,
) -> (Controller, [SocketAddr; 2], tempfile::NamedTempFile) {
    // The file's reader takes JSON as it takes YAML.
    let written = serde_json::to_vec(spec).expect("the spec's text");
    let file = tempfile::NamedTempFile::new().expect("a spec file");
    std::fs::write(file.path(), written).expect("the spec is written");
    let mut controller = Controller::bind(controller_config())
        .await
        .expect("the controller binds");
    for listener in ["gateway", "control"] {
        controller
            .identity_as_told(listener)
            .expect("a listener of the configuration");
    }
    controller
        .spec_file(file.path())
        .await
        .expect("the controller takes the file's spec");
    let addresses = controller.addresses();
    let of = |scope| addresses.of(scope).expect("the scope is mounted");
    (controller, [of(Scope::Gateway), of(Scope::Control)], file)
}

/// The name the controller's store files the leases of its one gateway
/// under: the fingerprint of the gateway's subject. The controller's spec
/// read call lists that subject on `control`, its control listener, with
/// the gateway's answer to the pushed spec: the call is asked until one
/// gateway has answered.
async fn gateway_at(control: SocketAddr) -> GatewayId {
    use smg_grand_central::service::proto::{
        grand_central_client::GrandCentralClient, GetPolicySpecRequest,
    };
    use tonic::{metadata::AsciiMetadataValue, Request};

    let mut client = GrandCentralClient::connect(format!("http://{control}"))
        .await
        .expect("the control listener accepts");
    let listed = async {
        loop {
            let mut read = Request::new(GetPolicySpecRequest::default());
            let operator = AsciiMetadataValue::from_static("operator");
            read.metadata_mut().insert("x-smg-principal", operator);
            let answer = client.get_policy_spec(read).await;
            let acks = answer.expect("the spec read call").into_inner().acks;
            match acks.as_slice() {
                [gateway] => break GatewayId(fingerprint(gateway.gateway_id.as_bytes())),
                _ => tokio::time::sleep(Duration::from_millis(20)).await,
            }
        }
    };
    tokio::time::timeout(WITHIN, listed)
        .await
        .unwrap_or_else(|_| panic!("timed out waiting for the gateway's answer to the pushed spec"))
}

/// A gateway of the pair mode that runs the engine, started, with its pair
/// router: under the controller at `address`, or under none.
async fn pair_gateway(address: Option<SocketAddr>) -> (Arc<AppContext>, PDRouter) {
    pair_gateway_of(pair_config(address)).await
}

/// The configuration of a gateway of the pair mode that runs the engine:
/// under the controller at `address`, or under none.
fn pair_config(address: Option<SocketAddr>) -> RouterConfig {
    RouterConfig {
        mode: RoutingMode::PrefillDecode {
            prefill_urls: Vec::new(),
            decode_urls: Vec::new(),
            prefill_policy: None,
            decode_policy: None,
        },
        grand_central: true,
        grand_central_address: address.map(|address| address.to_string()),
        ..RouterConfig::default()
    }
}

/// A gateway of `config`, started, with its pair router.
async fn pair_gateway_of(config: RouterConfig) -> (Arc<AppContext>, PDRouter) {
    let app = AppContext::from_config(config, 60, None, None)
        .await
        .expect("the gateway starts");
    let app = Arc::new(app);
    let router = PDRouter::new(&app).await.expect("the pair router");
    (app, router)
}

/// A gateway of the pair mode under the controller at `address`, started,
/// with its pair router: it follows the controller's two workers as a pair
/// its index can pair, and its session stands.
async fn gateway_following(address: SocketAddr) -> (Arc<AppContext>, PDRouter) {
    let (app, router) = pair_gateway(Some(address)).await;
    let pairs = || router.pd_pairs(MODEL).can_pair();
    until("the pair the controller told", pairs).await;
    until("the session with the controller", || stands(&app)).await;
    (app, router)
}

/// Whether a session stands on the gateway's one link to its controller.
fn stands(app: &AppContext) -> bool {
    let under = app.policy_registry.controller();
    under.expect("the registry's cell is set").link.stands()
}

/// Selects one pair of [`MODEL`] as the pair route selects it, and answers
/// its decode and the load it holds where the controller's answer placed
/// the pair. The selection series says who placed it: a controller's pair
/// is counted there under the policy value `controller` on both sides, and
/// one the gateway's own engine decides under the names of its own
/// policies. Whether a pair tells its end does not say it: one the
/// gateway's own engine decides behind an ask, under a session that stands,
/// tells the controller its end too. `None` for such a pair, and where no
/// pair was placed.
async fn controllers_pair(router: &PDRouter) -> Option<(Arc<dyn Worker>, PdLoadGuards)> {
    controllers_pair_of(router, PlacementInputs::default(), || None).await
}

/// [`controllers_pair`] of a pair whose attempt states `inputs`, and whose
/// body's own id `own_id` reads.
async fn controllers_pair_of(
    router: &PDRouter,
    inputs: PlacementInputs<'_>,
    own_id: impl FnOnce() -> Option<String> + Send,
) -> Option<(Arc<dyn Worker>, PdLoadGuards)> {
    let stated = placement::Stated::nothing;
    let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
    let selection = router.select_pd_pair_with_admission(MODEL, inputs, None, stated, own_id);
    let mut selection = std::pin::pin!(selection);
    // A selection counts where its future is polled: every poll runs under
    // the case's own recorder.
    let selected = std::future::poll_fn(|context| {
        let poll = || std::future::Future::poll(selection.as_mut(), context);
        ::metrics::with_local_recorder(&recorder, poll)
    });
    let ((_, decode), guards) = selected.await.ok()?;
    let counted = recorder.handle().render();
    let mut selections = counted
        .lines()
        .filter(|line| line.starts_with("smg_worker_selection_total{"));
    let by_controller = selections.any(|line| line.contains("policy=\"controller\""));
    by_controller.then_some((decode, guards))
}

/// The URL of the decode of one pair the controller placed
/// ([`controllers_pair`]). Each side's answer keeps its words for the
/// controller's lease: the prefill's send says its dispatch, and the
/// decode's answer tells its end. `booked` reads the leases the
/// controller's store holds for this gateway: the pair's stand there while
/// the gateway holds the pair.
async fn placed_by_the_controller(router: &PDRouter, booked: impl Fn() -> usize) -> Option<String> {
    let (decode, guards) = controllers_pair(router).await?;
    assert_ne!(booked(), 0, "the controller files the pair's leases");
    let mut said = false;
    let asked: Result<(), ()> = guards.prefill.ahead_of_its_send(|| {
        said = true;
        Ok(())
    });
    asked.expect("the case refuses no send");
    assert!(said, "the lease hears the prefill's dispatch");
    let told = guards.decode.answer.tells_end();
    assert!(told, "the lease hears the decode's end");
    Some(decode.url().to_owned())
}

/// The status of one chat request of [`MODEL`] through the pair route,
/// its answer read whole.
async fn one_chat(router: &PDRouter) -> StatusCode {
    let tenant = TenantRequestMeta::new(TenantKey::new("test-tenant"));
    let chat: ChatCompletionRequest = serde_json::from_value(json!({
        "model": MODEL,
        "max_tokens": 50,
        "messages": [{"role": "user", "content": "hi"}],
    }))
    .expect("a chat request");
    let response = router
        .route_chat(None, &tenant, Arc::new(chat), MODEL)
        .await;
    let status = response.status();
    let body = axum::body::to_bytes(response.into_body(), usize::MAX).await;
    drop(body.expect("the decode's answer"));
    status
}

/// A gateway under a controller asks it for a pair's two workers, ahead of
/// the pair route's admission. The controller's decision places the pair on
/// the gateway's own objects of the two, each side's answer keeps its words
/// for the controller's lease, and a request through the pair route is
/// answered by its workers. The controller's store holds the pair's leases
/// while the gateway holds the pair, and none of this gateway's once the
/// pair is let go, and once a request's two ends were told.
///
/// The gateway holds a second decode worker its controller was never told.
/// The gateway's own engine takes its turns over the two decodes. The
/// controller knows one, and every pair it places names that one. Once the
/// controller is gone the link is cut: nothing is asked, and the gateway's
/// own engine sends requests to both decodes.
#[tokio::test]
async fn a_gateway_under_a_controller_asks_it_for_a_pairs_workers() {
    let document = PolicySpec::pair_presets("round_robin", "round_robin");
    let document = document.expect("the pair presets");
    let (controller, [address, control], _file) = controller_holding(&document).await;
    let mut readiness = controller.readiness();
    let (store, holder) = (controller.store(), controller.workers());
    let (stop, stopped) = oneshot::channel::<()>();
    let served = controller.serve(async {
        let _ = stopped.await;
    });

    let gateway = async {
        assert_eq!(readiness.wait_for(State::Leader).await, Some(State::Leader));
        let (prefill, prefill_sent) = spawn_recording_stub("{}").await;
        let (decode, decode_sent) = spawn_recording_stub("{}").await;
        tell_worker(&holder, &store, &prefill, Role::Prefill);
        tell_worker(&holder, &store, &decode, Role::Decode);
        let (app, router) = gateway_following(address).await;
        // The controller's own count of this gateway's leases.
        let filed_under = gateway_at(control).await;
        let booked = || store.live(filed_under);
        let (alone, alone_sent) = spawn_recording_stub("{}").await;
        hold_here(&router, &alone, WorkerType::Decode);
        // A stub records every request it is sent: the chat requests alone
        // are counted.
        let count = |sent: &std::sync::Mutex<Vec<(String, Value)>>| {
            let sent = sent.lock().expect("the stub's record");
            let chat = |(path, _): &&(String, Value)| path == ChatCompletionRequest::ROUTE;
            sent.iter().filter(chat).count()
        };
        let sent = || {
            let decodes = (count(&decode_sent), count(&alone_sent));
            (count(&prefill_sent), decodes)
        };

        // The controller decides once its own lists hold the pair. Each of
        // four pairs it places names the decode it was told. A selection
        // whose answer came late is the gateway's own, and is passed over.
        let decided = tokio::time::timeout(WITHIN, async {
            let mut placed = 0;
            while placed < 4 {
                match placed_by_the_controller(&router, &booked).await {
                    Some(named) => {
                        assert_eq!(named, decode, "the decode the controller knows");
                        placed += 1;
                    }
                    None => tokio::time::sleep(Duration::from_millis(5)).await,
                }
            }
        });
        decided.await.expect("the controller places the pair");
        assert_eq!(sent(), (0, (0, 0)), "a selection alone sends nothing");
        // Each pair was let go unsent: the controller hears a release a
        // side, and its count of this gateway is back at none.
        until("the pairs let go to leave the controller's file", || {
            booked() == 0
        })
        .await;
        assert_eq!(one_chat(&router).await, StatusCode::OK);
        let (prefills, (told, held)) = sent();
        assert_eq!((prefills, told + held), (1, 1));
        // The request's two ends were told: none of its leases stays.
        until("the request's pair to leave the controller's file", || {
            booked() == 0
        })
        .await;

        // The controller stops: the session ends, and the gateway's own
        // engine takes its turns over both decodes.
        stop.send(()).expect("the controller still serves");
        until("the session's end", || !stands(&app)).await;
        assert_eq!(placed_by_the_controller(&router, &booked).await, None);
        for _ in 0..4 {
            assert_eq!(one_chat(&router).await, StatusCode::OK);
        }
        let (prefills, (told_after, held_after)) = sent();
        assert_eq!((prefills, told_after + held_after), (5, 5));
        assert!(
            told_after > told && held_after > held,
            "the gateway's own engine sends to both decodes: {told_after} and {held_after}"
        );
    };
    let (served, ()) = tokio::join!(served, gateway);
    served.expect("the controller stops clean");
}

/// One pair of [`MODEL`] by the gateway's own selection, through the
/// route's prefill admission: what the route's selection does where no
/// controller is asked. The pair's prefill holds its place in the
/// admission until the answer is dropped.
async fn own_pair(
    router: &PDRouter,
) -> Result<((Arc<dyn Worker>, Placed), PrefillAhead), PrefillAcquireError<Box<PairFailure>>> {
    let inputs = PlacementInputs::default();
    let stated = placement::Stated::nothing;
    acquire_prefill(
        router.prefill_admission.as_deref(),
        None,
        |(prefill, _): &(Placed, Placed)| prefill,
        |capacity| router.select_pd_pair(MODEL, inputs, capacity, stated, None),
        |(prefill, decode)| {
            let (prefill, unsent) = prefill.unsent();
            ((prefill, decode), unsent)
        },
    )
    .await
}

/// A pair its controller refused takes no place in the route's prefill
/// admission. The controller holds a pair's spec and no worker of the
/// model, so it sheds every pair. The gateway holds a prefill and a decode
/// its controller was never told, and its admission lets one request
/// through and queues one: the gateway's own selections take both places.
/// A pair the controller sheds is then answered by the controller's word
/// while the admission stands full: the admission asks the selection as a
/// pair arrives, ahead of its queue's bound, and the answer placed there is
/// the refusal. A pair whose answer came behind the wait is the gateway's
/// own selection and meets the admission's word, so the case asks until one
/// is shed, with a short wait between two asks. The queue's one place
/// stayed its waiter's: the waiter is admitted once the first pair lets go.
#[tokio::test]
async fn a_pair_its_controller_refused_takes_no_place_in_the_admission() {
    let document = PolicySpec::pair_presets("round_robin", "round_robin");
    let document = document.expect("the pair presets");
    let (controller, [address, _], _file) = controller_holding(&document).await;
    let mut readiness = controller.readiness();
    let (stop, stopped) = oneshot::channel::<()>();
    let served = controller.serve(async {
        let _ = stopped.await;
    });

    let gateway = async {
        assert_eq!(readiness.wait_for(State::Leader).await, Some(State::Leader));
        let config = RouterConfig {
            prefill_max_inflight_requests_per_worker: 1,
            prefill_queue_size: Some(1),
            prefill_queue_timeout_secs: Some(60),
            ..pair_config(Some(address))
        };
        let (app, router) = pair_gateway_of(config).await;
        assert!(router.prefill_admission.is_some(), "the admission is on");
        until("the session with the controller", || stands(&app)).await;
        hold_here(&router, "http://prefill.invalid:1", WorkerType::Prefill);
        hold_here(&router, "http://decode.invalid:1", WorkerType::Decode);
        assert!(router.pd_pairs(MODEL).can_pair(), "the gateway's own pair");

        // The gateway's own selections fill the admission: one pair holds
        // the prefill's one place, and one waits in the queue's one place.
        let first = own_pair(&router).await;
        let first = first.unwrap_or_else(|_| panic!("the gateway's own pair is placed"));
        let mut waiter = std::pin::pin!(own_pair(&router));
        let mut context = std::task::Context::from_waker(std::task::Waker::noop());
        let waits = std::future::Future::poll(waiter.as_mut(), &mut context).is_pending();
        assert!(waits, "the second pair waits in the queue");

        let shed = async {
            loop {
                let inputs = PlacementInputs::default();
                let stated = placement::Stated::nothing;
                let selected =
                    router.select_pd_pair_with_admission(MODEL, inputs, None, stated, || None);
                match selected.await.map(drop).map_err(|failure| *failure) {
                    // The answer came behind the wait: the gateway's own
                    // selection met the full queue. A selection that asks
                    // nobody never waits, so the case does between two.
                    Err(PdSelectionFailure::QueueFull) => {
                        tokio::time::sleep(Duration::from_millis(5)).await;
                    }
                    Err(PdSelectionFailure::QueueTimeout) => panic!("a refused pair waited"),
                    Err(refusal) => break refusal,
                    Ok(()) => panic!("no pair is placed while the admission is full"),
                }
            }
        };
        let refusal = tokio::time::timeout(WITHIN, shed)
            .await
            .unwrap_or_else(|_| panic!("timed out waiting for the controller's shed"));
        assert!(
            matches!(refusal, PdSelectionFailure::ShedUnder(..)),
            "the controller's shed: {refusal:?}"
        );

        // The queue's one place was the waiter's throughout.
        drop(first);
        let second = tokio::time::timeout(WITHIN, waiter).await;
        let second = second.unwrap_or_else(|_| panic!("timed out waiting for the queued pair"));
        assert!(second.is_ok(), "the queued pair is admitted");

        stop.send(()).expect("the controller still serves");
    };
    let (served, ()) = tokio::join!(served, gateway);
    served.expect("the controller stops clean");
}

/// A controller's pair under a spec that picks the decode after its
/// prefill. The pair states its later decode, so the controller's answer
/// comes under the prefill's lease alone and the pair's decode stands
/// chosen. The route asks the controller for no decode again: its ask behind
/// the prefill's answer is the gateway's own engine's call, which states the
/// request again and is refused a placement its controller made. So the
/// decode the controller named stands, though the gateway holds a second
/// decode its controller was never told, and a request through the pair
/// route is answered.
#[tokio::test]
async fn a_controllers_pair_keeps_its_decode_under_a_spec_that_picks_it_after_the_prefill() {
    let document = PolicySpec::pair_presets("round_robin", "round_robin");
    let mut document = document.expect("the pair presets");
    document.plans.pd_pair.decode = DecodePick::AfterPrefill;
    let (controller, [address, _], _file) = controller_holding(&document).await;
    let mut readiness = controller.readiness();
    let (store, holder) = (controller.store(), controller.workers());
    let (stop, stopped) = oneshot::channel::<()>();
    let served = controller.serve(async {
        let _ = stopped.await;
    });

    let gateway = async {
        assert_eq!(readiness.wait_for(State::Leader).await, Some(State::Leader));
        let (prefill, _) = spawn_recording_stub("{}").await;
        let (decode, _) = spawn_recording_stub("{}").await;
        tell_worker(&holder, &store, &prefill, Role::Prefill);
        tell_worker(&holder, &store, &decode, Role::Decode);
        let (app, router) = gateway_following(address).await;
        // A pair states its later decode under the spec in force on the
        // gateway's own engine: its controller's, once the push has come.
        let engine = app.policy_registry.engine().expect("the engine runs");
        let later = || engine.spec().decode_pick() == DecodePick::AfterPrefill;
        until("the controller's spec in force", later).await;
        let (alone, _) = spawn_recording_stub("{}").await;
        hold_here(&router, &alone, WorkerType::Decode);

        // Four pairs the controller places, each asked its decode again as
        // the route's dispatch asks it behind the prefill's answer. A
        // selection whose answer came late is the gateway's own, and is
        // passed over.
        let kept = tokio::time::timeout(WITHIN, async {
            let mut placed = 0;
            while placed < 4 {
                let Some((named, guards)) = controllers_pair(&router).await else {
                    tokio::time::sleep(Duration::from_millis(5)).await;
                    continue;
                };
                assert_eq!(named.url(), decode, "the decode the controller knows");
                // The route reads the pair index again where it states the
                // request again, which it does for a chosen decode alone.
                let stated_again = AtomicBool::new(false);
                let ask = |first: &Placed, ahead: WorkerLoadGuard| {
                    let pairs = || {
                        stated_again.store(true, Ordering::SeqCst);
                        router.pd_pairs(MODEL)
                    };
                    router.decode_again(MODEL, &pairs, PlacementInputs::default(), first, ahead)
                };
                let asked = guards.decode.again(&ask);
                assert!(
                    stated_again.load(Ordering::SeqCst),
                    "the decode stands chosen"
                );
                assert_eq!(asked.worker().url(), decode, "the first decode stands");
                placed += 1;
            }
        });
        kept.await.expect("the controller places the pair");
        assert_eq!(one_chat(&router).await, StatusCode::OK);

        stop.send(()).expect("the controller still serves");
    };
    let (served, ()) = tokio::join!(served, gateway);
    served.expect("the controller stops clean");
}

/// A pair gateway under no controller asks nothing. The route asks in one
/// arm alone, where a controller decides the pair, and the gateway itself
/// decides it where no engine runs, and where an engine runs with no
/// address stated: no line of the ask runs there, and the selection is the
/// one it was.
#[tokio::test]
async fn a_gateway_under_no_controller_asks_nothing_for_a_pair() {
    let asks = |router: &PDRouter| {
        let own = placement::OwnPlacer(router.policy_registry.engine());
        let decider = own.decider(&router.policy_registry);
        matches!(decider, placement::Decider::Controller(_))
    };
    let classic = create_test_pd_router();
    assert!(classic.policy_registry.engine().is_none());
    assert!(!asks(&classic), "a classic gateway");

    let (app, router) = pair_gateway(None).await;
    assert!(app.policy_registry.engine().is_some(), "the engine runs");
    assert!(app.policy_registry.controller().is_none());
    assert!(!asks(&router), "an engine under no address");
}

/// Two pairs of one session at once. Under the routing-key override the
/// route's attempt states for both the one key it derived of their ids, and
/// each is asked under its body's own id. The link takes one ask an id at a
/// time, so two asks under the shared key would meet there, and the second
/// pair would be the gateway's own. Both are the controller's.
#[tokio::test]
async fn two_pairs_of_one_session_at_once_are_each_asked_under_their_own_id() {
    let document = PolicySpec::pair_presets("round_robin", "round_robin");
    let document = document.expect("the pair presets");
    let (controller, [address, _], _file) = controller_holding(&document).await;
    let mut readiness = controller.readiness();
    let (store, holder) = (controller.store(), controller.workers());
    let (stop, stopped) = oneshot::channel::<()>();
    let served = controller.serve(async {
        let _ = stopped.await;
    });

    let gateway = async {
        assert_eq!(readiness.wait_for(State::Leader).await, Some(State::Leader));
        let (prefill, _) = spawn_recording_stub("{}").await;
        let (decode, _) = spawn_recording_stub("{}").await;
        tell_worker(&holder, &store, &prefill, Role::Prefill);
        tell_worker(&holder, &store, &decode, Role::Decode);
        let (_app, router) = gateway_following(address).await;
        // What the route's attempt states of both requests: the key it
        // derived of their ids, which end in a turn's suffix.
        let inputs = PlacementInputs {
            rid_key: Some("session-7"),
            rid: Some("session-7"),
            ..PlacementInputs::default()
        };
        // One join polls the second selection while the first waits for
        // its answer, so both asks are out before either answer is read. A
        // pair whose answer came late is the gateway's own: two more are
        // asked, under the next two turns, until both are the controller's.
        let both = tokio::time::timeout(WITHIN, async {
            let mut turn = 0;
            loop {
                let own = |turn: u32| move || Some(format!("session-7_t{turn}"));
                let first = controllers_pair_of(&router, inputs, own(turn + 1));
                let second = controllers_pair_of(&router, inputs, own(turn + 2));
                if let (Some(_), Some(_)) = tokio::join!(first, second) {
                    break;
                }
                turn += 2;
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        });
        both.await
            .expect("each pair of the session is asked under its own id");
        stop.send(()).expect("the controller still serves");
    };
    let (served, ()) = tokio::join!(served, gateway);
    served.expect("the controller stops clean");
}
