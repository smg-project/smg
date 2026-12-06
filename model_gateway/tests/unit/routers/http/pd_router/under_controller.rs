//! The pair route of a gateway under a controller. The controller is asked
//! for both workers of a pair ahead of the route's admission, and its
//! decision places the pair on the gateway's own objects of the two. Where
//! the controller is gone, the gateway's own engine decides the pair.
//! Under a spec whose bindings facts of the request tell apart, the
//! controller's answer places a pair by its request's own binding. Where
//! such bindings state a routing key each, it decodes a pair by the key of
//! the pair's own binding.
//! Each side's shadow of the controller's spec is decided beside each pair
//! the controller decides, and a canary by `tenants` takes its tenant's
//! pairs whole.
//! Under a spec that picks the decode after its prefill, the route asks its
//! controller for the pair's decode again behind the prefill's answer.
//! A pair that an admission holds waits in the route under a controller's
//! address too. Under a controller's spec that limits tokens, the decode of
//! a chat stream is asked for its usage frame.
//! A gateway that starts again under its name gives its controller's load
//! limit back the pair that its process before left.
//!
//! The cases stand on the two targets that build the controller's client.
#![cfg(any(target_os = "linux", target_os = "macos"))]

use std::{
    collections::BTreeSet,
    net::SocketAddr,
    time::{Duration, Instant},
};

use openai_protocol::{model_card::ModelCard, worker::WorkerStatus};
use serde_json::json;
use smg_grand_central::{
    document::{DecodePick, PolicySpec},
    engine::{fingerprint, Role, WorkerId},
    service::controller::{Controller, Scope, State},
    store::{GatewayId, HealthPolicy, MemoryStore, Registrant, WorkerFacts},
    worker_host::{Members, Objects},
};
use smg_worker::{identity::basic::ConnectionMode, test_support::no_health_check};
use tokio::sync::{oneshot, Notify};

use super::{
    own_binding::{keyed_by_binding, stating, KEYED_ROWS},
    tests::{create_test_pd_router, spawn_recording_stub, spawn_stub},
    *,
};
use crate::{
    app_context::worker_follower_tests::{
        controller_config, gateway_no_controller_answers, until_one_waits,
    },
    config::{RouterConfig, RoutingMode},
    middleware::request_id::OWN_REQUEST_ID,
    routers::{
        common::{
            place_request::callers::asking as under_class,
            placement::hold::{holding_spec, holding_spec_by},
        },
        grpc::backend_client::BasicWorkerBuilder,
    },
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

/// What the controller is told of a worker of `role` at `url` that serves
/// [`MODEL`].
fn facts(url: &str, role: Role) -> WorkerFacts {
    WorkerFacts {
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
    }
}

/// [`facts`] of a worker of the runtime whose prefill hands its cache to
/// its decode: the pair route sends such a pair's two sides one behind the
/// other. The prefill states its connector, as a registration's label
/// states one.
fn handoff_facts(url: &str, role: Role) -> WorkerFacts {
    let mut stated = facts(url, role);
    stated.engine_kind = "vllm".to_owned();
    if matches!(role, Role::Prefill) {
        let connector = ("kv_connector".to_owned(), "NixlConnector".to_owned());
        stated.labels.extend([connector]);
    }
    stated
}

/// Tells the controller the worker `stated`, made ready there as a
/// registration makes one, and answers the id of the row it keeps of it.
fn tell(holder: &Objects<Members>, store: &Arc<MemoryStore>, stated: WorkerFacts) -> WorkerId {
    let id = holder
        .upsert(store, stated, Registrant::Control)
        .expect("the controller's store takes the row")
        .id();
    let revision = holder.read_row(id).expect("the row stands").revision;
    holder.connect_row(store, id, revision);
    id
}

/// Tells the controller a worker of `role` at `url` that serves [`MODEL`],
/// made ready there as a registration makes one.
fn tell_worker(holder: &Objects<Members>, store: &Arc<MemoryStore>, url: &str, role: Role) {
    tell(holder, store, facts(url, role));
}

/// Registers at the gateway alone a ready worker of `role` at `url` that
/// serves [`MODEL`]: one its controller was never told.
fn hold_here(router: &PDRouter, url: &str, role: WorkerType) {
    hold_labelled(router, url, role, None);
}

/// [`hold_here`] for a worker that carries `label`, where it is given one.
fn hold_labelled(router: &PDRouter, url: &str, role: WorkerType, label: Option<(String, String)>) {
    let mut builder = BasicWorkerBuilder::new(url)
        .model(ModelCard::new(MODEL))
        .worker_type(role)
        .connection_mode(ConnectionMode::Http)
        .health_config(no_health_check());
    if let Some((name, value)) = label {
        builder = builder.label(name, value);
    }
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
/// under: the fingerprint of the gateway's subject, as its answer to the
/// pushed spec names it ([`answer_at`]).
async fn gateway_at(control: SocketAddr) -> GatewayId {
    let (subject, ..) = answer_at(control).await;
    GatewayId(fingerprint(subject.as_bytes()))
}

/// The answer of the controller's one gateway to the pushed spec: its
/// subject, whether it took the spec, and the words it refused it in. The
/// controller's spec read call lists the answer on `control`, its control
/// listener: the call is asked until one gateway has answered.
async fn answer_at(control: SocketAddr) -> (String, bool, String) {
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
                [said] => break (said.gateway_id.clone(), said.accepted, said.error.clone()),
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
    gateway_following_of(pair_config(Some(address))).await
}

/// [`gateway_following`] for a gateway of `config`, which names its
/// controller's address.
async fn gateway_following_of(config: RouterConfig) -> (Arc<AppContext>, PDRouter) {
    let (app, router) = pair_gateway_of(config).await;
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
    let ((_, decode), guards) = counted_under(&recorder, selection).await.ok()?;
    by_controller(&recorder).then_some((decode, guards))
}

/// `served`, with every poll of it run under `recorder`, the case's own: a
/// selection counts where its future is polled.
async fn counted_under<T>(
    recorder: &metrics_exporter_prometheus::PrometheusRecorder,
    served: impl std::future::Future<Output = T>,
) -> T {
    let mut served = std::pin::pin!(served);
    let polled = std::future::poll_fn(|context| {
        let poll = || std::future::Future::poll(served.as_mut(), context);
        ::metrics::with_local_recorder(recorder, poll)
    });
    polled.await
}

/// Whether a selection counted under `recorder` was the controller's: the
/// selection series counts it under the policy value `controller`.
fn by_controller(recorder: &metrics_exporter_prometheus::PrometheusRecorder) -> bool {
    let counted = recorder.handle().render();
    let mut selections = counted
        .lines()
        .filter(|line| line.starts_with("smg_worker_selection_total{"));
    selections.any(|line| line.contains("policy=\"controller\""))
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
    chat_under(router, None).await
}

/// [`one_chat`] under `headers`.
async fn chat_under(router: &PDRouter, headers: Option<&HeaderMap>) -> StatusCode {
    chat_by(router, "test-tenant", headers).await
}

/// [`chat_under`] by the caller `tenant`.
async fn chat_by(router: &PDRouter, tenant: &str, headers: Option<&HeaderMap>) -> StatusCode {
    let response = chat_through(router, tenant, headers, MODEL).await;
    let status = response.status();
    let body = axum::body::to_bytes(response.into_body(), usize::MAX).await;
    drop(body.expect("the decode's answer"));
    status
}

/// The pair route's answer to one chat request of `model` by the caller
/// `tenant` under `headers`, its body unread.
async fn chat_through(
    router: &PDRouter,
    tenant: &str,
    headers: Option<&HeaderMap>,
    model: &str,
) -> Response {
    chat_saying(router, tenant, headers, model, "hi").await
}

/// [`chat_through`] for a chat whose one message says `content`.
async fn chat_saying(
    router: &PDRouter,
    tenant: &str,
    headers: Option<&HeaderMap>,
    model: &str,
    content: &str,
) -> Response {
    let tenant = TenantRequestMeta::new(TenantKey::new(tenant));
    let chat: ChatCompletionRequest = serde_json::from_value(json!({
        "model": model,
        "max_tokens": 50,
        "messages": [{"role": "user", "content": content}],
    }))
    .expect("a chat request");
    router
        .route_chat(headers, &tenant, Arc::new(chat), model)
        .await
}

/// A pair's spec that picks the decode after its prefill: a pair under it
/// states its later decode.
fn later_decode() -> PolicySpec {
    let document = PolicySpec::pair_presets("round_robin", "round_robin");
    let mut document = document.expect("the pair presets");
    document.plans.pd_pair.decode = DecodePick::AfterPrefill;
    document
}

/// Waits until the gateway's own engine holds its controller's spec that
/// picks the decode after its prefill: the push has come.
async fn later_in_force(app: &AppContext) {
    let engine = app.policy_registry.engine().expect("the engine runs");
    let later = || engine.spec().decode_pick() == DecodePick::AfterPrefill;
    until("the controller's spec in force", later).await;
}

/// The gateway's side of its controller, as the pair route's attempt reads
/// it for a decode it asks again.
fn asking(router: &PDRouter) -> placement::Asking {
    let own = placement::OwnPlacer(router.policy_registry.engine());
    match own.decider(&router.policy_registry) {
        placement::Decider::Controller(asking) => asking,
        placement::Decider::Here(_) => panic!("the gateway is under a controller"),
    }
}

/// A reader of what the controller keeps of this gateway's pairs, by the
/// controller's public names alone: the leases its store holds on file for
/// the gateway, and its own count on each of its worker objects, which
/// those leases step. A side that is issued or dispatched books one on its
/// worker, a decode that stands chosen books none, and a side's end or its
/// release gives the count back.
///
/// What it does not see: a release by its name, the order of two words it
/// reads at one stop, and a side's dispatch on the worker the side was
/// issued on. No public name hands a case a lease's id. A dispatch that
/// names another target of the side's pick moves the count to that target,
/// and that it sees. The crate's own cases hold the rest at the link, in
/// `tests/unit/engine/in_process/place/tests/asked/decode_calls.rs` of the
/// crate:
///
/// - `a_pairs_decode_side_asks_its_decode_in_two_halves`: the prefill's
///   end waits across the halves and is said behind the decode the call
///   took, then the decode's send with its target, and the release of a
///   pick none of whose decodes holds, by its name.
/// - `the_sides_of_a_later_decode_hold_the_prefills_end_for_the_decodes_send`
///   and `a_side_its_call_gave_up_holds_its_prefills_end_to_its_send_alone`:
///   the order where the call took no decode.
struct ControllersRecord {
    store: Arc<MemoryStore>,
    holder: Arc<Objects<Members>>,
    gateway: GatewayId,
}

impl ControllersRecord {
    /// The reader of `gateway`'s pairs at the controller whose store and
    /// holder of worker objects these are.
    fn of(store: &Arc<MemoryStore>, holder: &Arc<Objects<Members>>, gateway: GatewayId) -> Self {
        Self {
            store: Arc::clone(store),
            holder: Arc::clone(holder),
            gateway,
        }
    }

    /// The gateway's leases that stand on the controller's file.
    fn on_file(&self) -> usize {
        self.store.live(self.gateway)
    }

    /// The controller's own count on its object of the worker `row`.
    fn counts(&self, row: WorkerId) -> usize {
        let object = self.holder.object(row);
        let object = object.expect("the controller holds the row's object");
        let worker = self.holder.registry().get(&object);
        worker.expect("the object stands").load()
    }
}

/// What a prefill of the handoff kind answers: the handoff its decode side
/// carries.
const HANDOFF: &str =
    r#"{"kv_transfer_params":{"remote_engine_id":"eng0","remote_block_ids":[1,2]}}"#;

/// What a decode answers.
const DECODED: &str = r#"{"choices":[]}"#;

/// The routing key a case's requests of one session state.
const SESSION: &str = "session-7";

/// A worker's server that holds each chat request until the case lets it
/// go, and answers every other request at once: a controller's load monitor
/// asks its workers too.
struct HeldChats {
    url: String,
    reached: Arc<Notify>,
    answers: Arc<Notify>,
}

/// A [`HeldChats`] that answers `reply` as JSON.
async fn held_chats(reply: &'static str) -> HeldChats {
    let reply: Value = serde_json::from_str(reply).expect("a JSON reply");
    let reached = Arc::new(Notify::new());
    let answers = Arc::new(Notify::new());
    let held = (Arc::clone(&reached), Arc::clone(&answers), reply);
    let chat = axum::routing::post(move || {
        let (reached, answers, reply) = held.clone();
        async move {
            reached.notify_one();
            answers.notified().await;
            axum::Json(reply)
        }
    });
    let other = axum::routing::any(|| async { axum::Json(json!({})) });
    let app = axum::Router::new()
        .route(ChatCompletionRequest::ROUTE, chat)
        .fallback(other);
    HeldChats {
        url: spawn_stub(app).await,
        reached,
        answers,
    }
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
        let sent = || {
            let decodes = (chats(&decode_sent), chats(&alone_sent));
            (chats(&prefill_sent), decodes)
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

/// The tenant whose pairs the spec of [`told_apart_by_the_request`] holds
/// to the workers of `tier=gold`.
const GOLD: &str = "auth:gold";

/// A spec of three `pd-pair` bindings that facts of the request tell
/// apart, each held to the workers of one label: the pairs of the tenant
/// [`GOLD`] to `tier=gold`, a pair under the header `x-tier: talk` to
/// `tier=talk`, and every other pair to `tier=rest`. Each side takes its
/// workers in turn.
fn told_apart_by_the_request() -> PolicySpec {
    let sides = r#""plan":"pd-pair","profiles":{"prefill":"turns","decode":"turns"}"#;
    let text = format!(
        r#"{{"apiVersion":"smg.policy/v1","generation":1,
            "view":{{"headers":["x-tier"],
                    "labels":["tier=gold","tier=talk","tier=rest"]}},
            "profiles":{{"turns":{{"pick":"round-robin"}}}},
            "bindings":[
                {{"match":{{"model":"*","tenant":"{GOLD}","labels":["tier=gold"]}},{sides}}},
                {{"match":{{"model":"*","header":{{"name":"x-tier","values":["talk"]}},
                           "labels":["tier=talk"]}},{sides}}},
                {{"match":{{"model":"*","labels":["tier=rest"]}},{sides}}}]}}"#
    );
    serde_json::from_str(&text).expect("a policy spec")
}

/// What a recording stub was sent: each request's path and body.
type Sent = Arc<std::sync::Mutex<Vec<(String, Value)>>>;

/// The chat requests the stub of `sent` was sent so far.
fn chats(sent: &Sent) -> usize {
    let sent = sent.lock().expect("the stub's record");
    let chat = |(path, _): &&(String, Value)| path == ChatCompletionRequest::ROUTE;
    sent.iter().filter(chat).count()
}

/// The status of one chat request by the caller `tenant` under `headers`,
/// and whether the controller's answer placed its pair
/// ([`chat_saying_of`] with the short message of [`chat_by`]).
async fn chat_of(
    router: &PDRouter,
    tenant: &str,
    headers: Option<&HeaderMap>,
) -> (StatusCode, bool) {
    chat_saying_of(router, tenant, headers, "hi").await
}

/// Under a controller whose spec tells its `pd-pair` bindings apart by
/// facts of the request, a pair of the HTTP pair route is placed by its
/// request's own binding. The route's ask states its caller's tenant and
/// the header the spec's view names, and the controller's answer names the
/// two workers that carry that binding's label. The controller holds one
/// prefill and one decode a label, so a pair that another binding decided
/// lands on other workers. A pair of the listed tenant goes to its tenant's
/// binding whatever header it carries: the first binding that matches
/// decides. Each counted request is placed by the controller's answer; one
/// whose answer came behind the wait is the gateway's own and is passed
/// over.
#[tokio::test]
async fn a_pair_beside_a_request_match_is_placed_by_its_requests_binding_under_a_controller() {
    let document = told_apart_by_the_request();
    let pushed = document.digest().expect("the spec's digest");
    let (controller, [address, control], _file) = controller_holding(&document).await;
    let mut readiness = controller.readiness();
    let (store, holder) = (controller.store(), controller.workers());
    let (stop, stopped) = oneshot::channel::<()>();
    let served = controller.serve(async {
        let _ = stopped.await;
    });

    let gateway = async {
        assert_eq!(readiness.wait_for(State::Leader).await, Some(State::Leader));
        let stubs = a_pair_a_label(&holder, &store, ["gold", "talk", "rest"]).await;
        let (app, router) = gateway_following(address).await;
        let follows = || {
            let held = app.worker_registry.get_all();
            held.len() == stubs.len() && held.iter().all(|worker| worker.is_healthy())
        };
        until("the six workers the controller told", follows).await;
        let (_, took, refused) = answer_at(control).await;
        assert!(took, "the gateway takes the pushed spec: {refused}");
        let engine = app.policy_registry.engine().expect("the engine runs");
        let held = || engine.spec().digest() == Some(pushed);
        until("the controller's spec in force", held).await;

        let mut talk = HeaderMap::new();
        talk.insert("x-tier", "talk".parse().expect("a header value"));
        // A caller, its header, and the label whose two workers take its
        // pair: the place of that label among the three.
        let rows = [
            (GOLD, None, 0),
            (GOLD, Some(&talk), 0),
            ("auth:other", Some(&talk), 1),
            ("auth:other", None, 2),
        ];
        for (tenant, headers, tier) in rows {
            let row = format!("{tenant}, the header: {}", headers.is_some());
            let chat = || chat_of(&router, tenant, headers);
            four_land_on_a_label(&stubs, tier, &row, chat).await;
        }
        assert!(stands(&app), "the session stood throughout");
        stop.send(()).expect("the controller still serves");
    };
    let (served, ()) = tokio::join!(served, gateway);
    served.expect("the controller stops clean");
}

/// One prefill and one decode a label of `tiers`, each a stub that records
/// the requests it is sent, told to the controller under the label `tier`:
/// a label's prefill stands ahead of its decode.
async fn a_pair_a_label(
    holder: &Objects<Members>,
    store: &Arc<MemoryStore>,
    tiers: [&str; 3],
) -> Vec<Sent> {
    let mut stubs = Vec::new();
    for tier in tiers {
        for role in [Role::Prefill, Role::Decode] {
            let (url, sent) = spawn_recording_stub("{}").await;
            let mut stated = facts(&url, role);
            stated.labels.extend([("tier".to_owned(), tier.to_owned())]);
            tell(holder, store, stated);
            stubs.push(sent);
        }
    }
    stubs
}

/// Asks `chat` until the controller's answer has placed four of its pairs,
/// [`WITHIN`] at most. A chat answers its status and whether the
/// controller's answer placed its pair: one whose answer came behind the
/// wait is the gateway's own and is passed over. Each counted chat lands
/// on the workers of the label at `tier` among `stubs`
/// ([`a_pair_a_label`]): that label's prefill and its decode took one chat
/// each, and no other worker took any. `row` names the chat in a fault.
async fn four_land_on_a_label<Chat>(stubs: &[Sent], tier: usize, row: &str, chat: impl Fn() -> Chat)
where
    Chat: std::future::Future<Output = (StatusCode, bool)>,
{
    let sent = || -> Vec<usize> { stubs.iter().map(chats).collect() };
    let placed = async {
        let mut placed = 0;
        while placed < 4 {
            let before = sent();
            let (status, controllers) = chat().await;
            if !controllers {
                tokio::time::sleep(Duration::from_millis(5)).await;
                continue;
            }
            assert_eq!(status, StatusCode::OK, "{row}");
            let lands = |place: usize| usize::from(place / 2 == tier);
            let counts = before.iter().enumerate();
            let after: Vec<usize> = counts.map(|(place, count)| count + lands(place)).collect();
            assert_eq!(sent(), after, "{row}");
            placed += 1;
        }
    };
    let placed = tokio::time::timeout(WITHIN, placed).await;
    placed.unwrap_or_else(|_| panic!("timed out waiting for the controller to place {row}"));
}

/// A spec of three `pd-pair` bindings that facts of the request tell
/// apart, each held to the workers of one label: a pair in a band over
/// `default` to `tier=high`, a pair whose prompt is 256 tokens or more to
/// `tier=long`, and every other pair to `tier=rest`. Each side takes its
/// workers in turn.
fn told_apart_by_band_and_size() -> PolicySpec {
    let sides = r#""plan":"pd-pair","profiles":{"prefill":"turns","decode":"turns"}"#;
    let text = format!(
        r#"{{"apiVersion":"smg.policy/v1","generation":1,
            "view":{{"labels":["tier=high","tier=long","tier=rest"]}},
            "profiles":{{"turns":{{"pick":"round-robin"}}}},
            "bindings":[
                {{"match":{{"model":"*","priority":{{"min":1}},"labels":["tier=high"]}},{sides}}},
                {{"match":{{"model":"*","prompt_tokens":{{"min":256}},
                           "labels":["tier=long"]}},{sides}}},
                {{"match":{{"model":"*","labels":["tier=rest"]}},{sides}}}]}}"#
    );
    serde_json::from_str(&text).expect("a policy spec")
}

/// The status of one chat request by the caller `tenant` under `headers`
/// whose one message says `content`, its answer read whole, and whether
/// the controller's answer placed its pair ([`by_controller`]).
async fn chat_saying_of(
    router: &PDRouter,
    tenant: &str,
    headers: Option<&HeaderMap>,
    content: &str,
) -> (StatusCode, bool) {
    let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
    let chat = chat_saying(router, tenant, headers, MODEL, content);
    let response = counted_under(&recorder, chat).await;
    let status = response.status();
    let body = axum::body::to_bytes(response.into_body(), usize::MAX).await;
    drop(body.expect("the decode's answer"));
    (status, by_controller(&recorder))
}

/// Under a controller whose spec tells its `pd-pair` bindings apart by a
/// priority band and by a prompt's size, a pair of the HTTP pair route is
/// placed by its request's own binding
/// ([`a_pair_beside_a_request_match_is_placed_by_its_requests_binding_under_a_controller`]
/// holds a tenant and a header). Every tenant's highest class is `system`
/// at this gateway, so a chat under the priority header `interactive` is in
/// a band over `default`. The route's ask states that band and the size of
/// the chat's text, at four bytes a token, and the controller's answer
/// names the two workers that carry that binding's label. A chat in such a
/// band goes to the band's binding whatever its size: the first binding
/// that matches decides. A long chat under no header or under `bulk` goes
/// to the size's binding, and a short one to the last binding. Each counted
/// request is placed by the controller's answer.
#[tokio::test]
async fn a_pair_is_placed_by_its_band_and_its_prompts_size_under_a_controller() {
    let document = told_apart_by_band_and_size();
    let pushed = document.digest().expect("the spec's digest");
    let (controller, [address, control], _file) = controller_holding(&document).await;
    let mut readiness = controller.readiness();
    let (store, holder) = (controller.store(), controller.workers());
    let (stop, stopped) = oneshot::channel::<()>();
    let served = controller.serve(async {
        let _ = stopped.await;
    });

    let gateway = async {
        assert_eq!(readiness.wait_for(State::Leader).await, Some(State::Leader));
        let stubs = a_pair_a_label(&holder, &store, ["high", "long", "rest"]).await;
        let config = RouterConfig {
            priority_scheduler_default_max_class: "system".to_owned(),
            ..pair_config(Some(address))
        };
        let (app, router) = gateway_following_of(config).await;
        let follows = || {
            let held = app.worker_registry.get_all();
            held.len() == stubs.len() && held.iter().all(|worker| worker.is_healthy())
        };
        until("the six workers the controller told", follows).await;
        let (_, took, refused) = answer_at(control).await;
        assert!(took, "the gateway takes the pushed spec: {refused}");
        let engine = app.policy_registry.engine().expect("the engine runs");
        let held = || engine.spec().digest() == Some(pushed);
        until("the controller's spec in force", held).await;

        // 2,000 bytes of text: 500 tokens at four bytes a token.
        let long = "word ".repeat(400);
        // The class a chat's priority header names, its message, and the
        // label whose two workers take its pair: the place of that label
        // among the three.
        let rows = [
            (Some("interactive"), "hi", 0),
            (Some("interactive"), &long[..], 0),
            (None, &long[..], 1),
            (Some("bulk"), &long[..], 1),
            (None, "hi", 2),
            (Some("bulk"), "hi", 2),
        ];
        for (class, content, tier) in rows {
            let headers = class.map(under_class);
            let row = format!("under {class:?}, {} bytes of text", content.len());
            let chat = || chat_saying_of(&router, "test-tenant", headers.as_ref(), content);
            four_land_on_a_label(&stubs, tier, &row, chat).await;
        }
        assert!(stands(&app), "the session stood throughout");
        stop.send(()).expect("the controller still serves");
    };
    let (served, ()) = tokio::join!(served, gateway);
    served.expect("the controller stops clean");
}

/// Under a controller whose spec states a routing key on each of two
/// `pd-pair` bindings, beside a match on a header of the request
/// ([`keyed_by_binding`]), the controller decodes a pair of the pair route
/// by the key of the pair's own binding. The route's ask states that key,
/// read under the binding's own header: the controller derives none. Every
/// pair carries a value under both key headers. Sixteen pairs of one key
/// keep one decode, whatever the other header says, and sixteen keys take
/// more than one. Each counted pair is placed by the controller's answer;
/// one whose answer came behind the wait is the gateway's own and is
/// passed over. A selection alone sends nothing, so each pair is let go.
#[tokio::test]
async fn a_controller_decodes_a_pair_of_the_pair_route_by_the_key_of_its_own_binding() {
    let document = keyed_by_binding();
    let pushed = document.digest().expect("the spec's digest");
    let (controller, [address, control], _file) = controller_holding(&document).await;
    let mut readiness = controller.readiness();
    let (store, holder) = (controller.store(), controller.workers());
    let (stop, stopped) = oneshot::channel::<()>();
    let served = controller.serve(async {
        let _ = stopped.await;
    });

    let gateway = async {
        assert_eq!(readiness.wait_for(State::Leader).await, Some(State::Leader));
        // One prefill and three decodes, each a stub that nothing is sent.
        for role in [Role::Prefill, Role::Decode, Role::Decode, Role::Decode] {
            let (url, _sent) = spawn_recording_stub("{}").await;
            tell_worker(&holder, &store, &url, role);
        }
        let (app, router) = gateway_following(address).await;
        let follows = || {
            let held = app.worker_registry.get_all();
            held.len() == 4 && held.iter().all(|worker| worker.is_healthy())
        };
        until("the four workers the controller told", follows).await;
        let (_, took, refused) = answer_at(control).await;
        assert!(took, "the gateway takes the pushed spec: {refused}");
        let engine = app.policy_registry.engine().expect("the engine runs");
        let held = || engine.spec().digest() == Some(pushed);
        until("the controller's spec in force", held).await;

        for (tier, own, other) in KEYED_ROWS {
            for (kept, varied) in [(own, other), (other, own)] {
                let mut decoded = BTreeSet::new();
                for n in 0..16 {
                    let stated = stating(tier, kept, varied, n);
                    let placed = async {
                        loop {
                            let inputs = PlacementInputs {
                                headers: Some(&stated),
                                ..PlacementInputs::default()
                            };
                            match controllers_pair_of(&router, inputs, || None).await {
                                Some((decode, _let_go)) => break decode.url().to_owned(),
                                None => tokio::time::sleep(Duration::from_millis(5)).await,
                            }
                        }
                    };
                    let placed = tokio::time::timeout(WITHIN, placed).await;
                    decoded.insert(placed.expect("the controller places the pair"));
                }
                let row = format!("x-tier: {tier:?}, one value of {kept}");
                assert_eq!(decoded.len() == 1, kept == own, "{row}: {decoded:?}");
            }
        }
        assert!(stands(&app), "the session stood throughout");
        stop.send(()).expect("the controller still serves");
    };
    let (served, ()) = tokio::join!(served, gateway);
    served.expect("the controller stops clean");
}

/// The tenant whose pairs the canary of [`shadowed_by_side`] takes.
const CANARIED: &str = "auth:canaried";

/// The two sides of a pair, as the controller's shadow series names them.
const SIDES: [&str; 2] = ["prefill", "decode"];

/// A spec whose one `pd-pair` binding names a shadow on each side: `twin`,
/// a twin of its live profile `live`. Where `canaried`, the binding names
/// a canary by `tenants` too: its profile `next` takes each side of the
/// pairs of [`CANARIED`], and each side's shadow is asked beside every
/// pair the canary does not decide. Each profile takes its workers in
/// turn.
fn shadowed_by_side(canaried: bool) -> PolicySpec {
    let in_turn = || json!({ "filter": ["healthy"], "pick": "round-robin" });
    let on_each_side = |profile: &str| json!({ "prefill": profile, "decode": profile });
    let mut profiles = json!({ "live": in_turn(), "twin": in_turn() });
    let mut binding = json!({
        "match": { "model": "*" },
        "plan": "pd-pair",
        "profiles": on_each_side("live"),
        "shadow": on_each_side("twin"),
    });
    if canaried {
        profiles["next"] = in_turn();
        binding["canary"] = json!({
            "profiles": on_each_side("next"),
            "tenants": [CANARIED],
        });
    }
    let spec = json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "profiles": profiles,
        "bindings": [binding],
    });
    serde_json::from_value(spec).expect("a policy spec")
}

/// A gateway of the pair mode under a controller that holds `document`,
/// started, with its pair router. The controller is told one prefill and
/// one decode, each a stub that answers every chat, and the gateway runs
/// the controller's spec as pushed. `listeners` are the controller's
/// gateway listener and its control listener.
async fn pair_under(
    document: &PolicySpec,
    (store, holder): (&Arc<MemoryStore>, &Objects<Members>),
    [address, control]: [SocketAddr; 2],
) -> (Arc<AppContext>, PDRouter) {
    for role in [Role::Prefill, Role::Decode] {
        let (url, _sent) = spawn_recording_stub("{}").await;
        tell_worker(holder, store, &url, role);
    }
    let (app, router) = gateway_following(address).await;
    let (_, took, refused) = answer_at(control).await;
    assert!(took, "the gateway takes the pushed spec: {refused}");
    let pushed = document.digest().expect("the spec's digest");
    let engine = app.policy_registry.engine().expect("the engine runs");
    let in_force = || engine.spec().digest() == Some(pushed);
    until("the controller's spec in force", in_force).await;
    (app, router)
}

/// One read of a controller's admin page, at its admin listener `admin`:
/// the series its engine keeps, as the page's text. A case that holds two
/// counts against each other reads both off one read.
async fn page_of(admin: SocketAddr) -> String {
    let client = crate::server::http_client_builder().no_proxy().build();
    let page = client
        .expect("a client")
        .get(format!("http://{admin}/metrics"));
    let page = page.send().await.expect("the admin listener answers");
    page.text().await.expect("the page's text")
}

/// The shadow decisions `page` tells of the side `side` of the spec's one
/// binding: under `kind` where one is named, and else under every kind.
fn side_shadows_in(page: &str, side: &str, kind: Option<&str>) -> u64 {
    let side = format!(r#"side="{side}""#);
    let kind = kind.map(|kind| format!(r#"kind="{kind}""#));
    let told = |row: &&str| {
        row.starts_with("smg_policy_shadow_decisions_total{")
            && row.contains(&side)
            && kind.as_ref().is_none_or(|kind| row.contains(kind))
    };
    let count = |row: &str| -> u64 {
        let count = row.rsplit(' ').next().and_then(|count| count.parse().ok());
        count.expect("a series row ends in its count")
    };
    page.lines().filter(told).map(count).sum()
}

/// One chat by the caller `tenant` through the pair route, counted in
/// `asked`. The route must answer it 200, whoever places its pair. Says
/// whether its controller's own answer placed the pair ([`chat_of`]). A
/// chat whose pair the gateway's own engine placed is followed by a short
/// wait: its controller's answer came behind the route's wait, or the link
/// held no credit for the ask.
async fn chat_once(router: &PDRouter, tenant: &str, asked: &mut u64) -> bool {
    let (status, answered) = chat_of(router, tenant, None).await;
    *asked += 1;
    assert_eq!(status, StatusCode::OK, "chat {asked}");
    if !answered {
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    answered
}

/// Chats through the pair route, one behind the other, until its
/// controller's own answer has placed the pairs of `wanted` of them
/// ([`chat_once`]): the chats it asked. Each is by the caller `tenant`
/// names for it. The controller counts a pair whose answer came late too,
/// so a case holds a count between `wanted` and the chats asked.
async fn chats_until_answered(
    router: &PDRouter,
    wanted: u64,
    mut tenant: impl FnMut() -> &'static str,
) -> u64 {
    let (mut asked, mut answered) = (0_u64, 0_u64);
    let all = async {
        while answered < wanted {
            answered += u64::from(chat_once(router, tenant(), &mut asked).await);
        }
    };
    let all = tokio::time::timeout(WITHIN, all).await;
    assert!(
        all.is_ok(),
        "its controller answers {wanted} chats: {answered} of {asked} asked"
    );
    asked
}

/// Holds what `page` tells of each side's shadow: one decision for each
/// pair the controller decided, `least` at the least and `asked` at the
/// most, and none that picked another worker or made another outcome.
fn each_side_is_shadowed(page: &str, least: u64, asked: u64) {
    for side in SIDES {
        let all = side_shadows_in(page, side, None);
        assert!(
            (least..=asked).contains(&all),
            "one {side} shadow for each pair its controller decides: {all} of {asked} asked"
        );
        let apart = side_shadows_in(page, side, Some("other-target"))
            + side_shadows_in(page, side, Some("other-outcome"));
        assert_eq!(apart, 0, "the {side} twin picks its live side's worker");
    }
}

/// Under a controller whose spec names a shadow on each side of its
/// `pd-pair` binding, each side's shadow is decided beside each pair of
/// the HTTP pair route. The gateway runs that spec as pushed and asks its
/// controller for each chat's pair. The controller's admin page tells each
/// side's shadow decisions: the case chats until that page tells five
/// under `agreed` on each side, and the route answers every chat. That
/// read holds each side's decisions between the chats its controller's own
/// answer placed and the chats asked. Each side's twin takes the one
/// worker its live profile takes, so no decision picked another worker.
#[tokio::test]
async fn each_sides_shadow_of_its_controllers_spec_is_decided_beside_each_http_pair() {
    const AGREED: u64 = 5;
    let document = shadowed_by_side(false);
    let (controller, listeners, _file) = controller_holding(&document).await;
    let admin = controller.addresses().admin;
    let mut readiness = controller.readiness();
    let (store, holder) = (controller.store(), controller.workers());
    let (stop, stopped) = oneshot::channel::<()>();
    let served = controller.serve(async {
        let _ = stopped.await;
    });

    let gateway = async {
        assert_eq!(readiness.wait_for(State::Leader).await, Some(State::Leader));
        let (app, router) = pair_under(&document, (&store, &holder), listeners).await;
        let agreed = |page: &str| SIDES.map(|side| side_shadows_in(page, side, Some("agreed")));
        let (mut asked, mut answered) = (0_u64, 0_u64);
        let mut page = page_of(admin).await;
        let told = async {
            while agreed(&page).iter().any(|count| *count < AGREED) {
                if chat_once(&router, "auth:third", &mut asked).await {
                    answered += 1;
                    page = page_of(admin).await;
                }
            }
        };
        let told = tokio::time::timeout(WITHIN, told).await;
        assert!(
            told.is_ok(),
            "the page tells {AGREED} shadows that agreed on each side: {:?} of {answered} answered, {asked} asked",
            agreed(&page)
        );
        each_side_is_shadowed(&page, answered, asked);
        assert!(stands(&app), "the session stood throughout");
        stop.send(()).expect("the controller still serves");
    };
    let (served, ()) = tokio::join!(served, gateway);
    served.expect("the controller stops clean");
}

/// Under a controller whose spec gives the pairs of [`CANARIED`] to a
/// canary by `tenants`, the canary takes that tenant's pairs of the HTTP
/// pair route whole, and no others. The route's ask states its caller's
/// tenant. A pair the canary decides asks no shadow, so the shadow's count
/// says who decided: the listed tenant's chats first, until the
/// controller's own answer has placed four pairs, and the page tells no
/// shadow of either side. Then chats of two other tenants, until it has
/// placed four more: each side's decisions stand between four and the
/// chats asked, and none picked another worker. The route answers every
/// chat.
#[tokio::test]
async fn a_canary_by_tenants_of_its_controllers_spec_takes_its_tenants_http_pairs() {
    const ANSWERED: u64 = 4;
    let document = shadowed_by_side(true);
    let (controller, listeners, _file) = controller_holding(&document).await;
    let admin = controller.addresses().admin;
    let mut readiness = controller.readiness();
    let (store, holder) = (controller.store(), controller.workers());
    let (stop, stopped) = oneshot::channel::<()>();
    let served = controller.serve(async {
        let _ = stopped.await;
    });

    let gateway = async {
        assert_eq!(readiness.wait_for(State::Leader).await, Some(State::Leader));
        let (app, router) = pair_under(&document, (&store, &holder), listeners).await;

        chats_until_answered(&router, ANSWERED, || CANARIED).await;
        let page = page_of(admin).await;
        let beside = SIDES.map(|side| side_shadows_in(&page, side, None));
        assert_eq!(beside, [0, 0], "no shadow beside the canary's own pairs");

        let mut turns = 0_u32;
        let others = || {
            turns += 1;
            if turns % 2 == 1 {
                "auth:third"
            } else {
                "auth:other"
            }
        };
        let asked = chats_until_answered(&router, ANSWERED, others).await;
        each_side_is_shadowed(&page_of(admin).await, ANSWERED, asked);
        assert!(stands(&app), "the session stood throughout");
        stop.send(()).expect("the controller still serves");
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

/// The label by which a worker states the prepared-input contract
/// `contract`.
fn contract_label(contract: &str) -> (String, String) {
    use smg_worker::pd::prepared_input::PAIRING_KEY_LABEL;

    (PAIRING_KEY_LABEL.to_owned(), contract.to_owned())
}

/// [`facts`] of a worker that serves `model` and states the prepared-input
/// contract `contract`, or none.
fn contract_facts(url: &str, role: Role, model: &str, contract: Option<&str>) -> WorkerFacts {
    let mut stated = facts(url, role);
    stated.models = vec![model.to_owned()];
    stated.labels.extend(contract.map(contract_label));
    stated
}

/// [`hold_here`] for a decode that states the prepared-input contract
/// `contract`.
fn hold_decode_stating(router: &PDRouter, url: &str, contract: &str) {
    let label = contract_label(contract);
    hold_labelled(router, url, WorkerType::Decode, Some(label));
}

/// What one chat through the pair route is answered: the status, the
/// error's code and message as the client reads them, and the reason the
/// gateway's own line names where it names another.
#[derive(Debug, PartialEq)]
struct Answered {
    status: StatusCode,
    code: String,
    message: String,
    reason: Option<String>,
}

/// One chat of `model` through the pair route, its answer read whole
/// ([`Answered`]).
async fn answered(router: &PDRouter, model: &str) -> Answered {
    let response = chat_through(router, "test-tenant", None, model).await;
    let status = response.status();
    let code = error::extract_error_code_from_response(&response).to_owned();
    let reason = placement::refusal_reason(&response).map(str::to_owned);
    let body = axum::body::to_bytes(response.into_body(), usize::MAX).await;
    let body = serde_json::from_slice(&body.expect("the answer's body"));
    let body: Value = body.unwrap_or_default();
    let message = body["error"]["message"].as_str().unwrap_or_default();
    Answered {
        status,
        code,
        message: message.to_owned(),
        reason,
    }
}

/// The model of the pin's pair whose two workers state two contracts.
const TWO_CONTRACTS: &str = "two-contracts";

/// The model of the pin's pair whose prefill alone states a contract.
const ONE_SIDE: &str = "one-side";

/// A pin, with no red form: under a controller, a pair whose two workers
/// state different prepared-input contracts never reaches the controller.
/// The gateway follows its controller's workers with their labels, so its
/// own pair index reads the contracts and refuses the pair first. The
/// route asks its controller nothing, and the client reads the index's own
/// 503, which names the component the two workers differ on. A pair whose
/// prefill alone states a contract is refused the same way. The gateway's
/// index held that rule ahead of its controller, so the pin stands under a
/// controller that compares no contract too.
///
/// One contract on both sides pairs as before: the controller places that
/// pair, and its chat is answered by its workers. The controller holds the
/// three pairs under three models, and the decodes of the two refused
/// pairs are sent nothing.
#[tokio::test]
async fn pinned_a_pair_of_two_contracts_is_refused_by_the_gateways_own_index_under_a_controller() {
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
        // A prefill that states the contract `a` under each model, and a
        // decode that states `a`, `b` or none.
        let pairs = [
            (MODEL, Some("a")),
            (TWO_CONTRACTS, Some("b")),
            (ONE_SIDE, None),
        ];
        let mut decodes = Vec::new();
        for (model, contract) in pairs {
            let (prefill, _) = spawn_recording_stub("{}").await;
            let (decode, sent) = spawn_recording_stub("{}").await;
            let prefill = contract_facts(&prefill, Role::Prefill, model, Some("a"));
            tell(&holder, &store, prefill);
            let stated = contract_facts(&decode, Role::Decode, model, contract);
            tell(&holder, &store, stated);
            decodes.push((decode, sent));
        }
        let (app, router) = gateway_following(address).await;
        let follows = || {
            let held = app.worker_registry.get_all();
            held.len() == 6 && held.iter().all(|worker| worker.is_healthy())
        };
        until("the six workers the controller told", follows).await;
        let filed_under = gateway_at(control).await;
        let booked = || store.live(filed_under);

        // One contract on both sides: the controller places the pair. A
        // selection whose answer came late is the gateway's own, and is
        // passed over.
        let placed = tokio::time::timeout(WITHIN, async {
            loop {
                match placed_by_the_controller(&router, &booked).await {
                    Some(named) => break named,
                    None => tokio::time::sleep(Duration::from_millis(5)).await,
                }
            }
        });
        let placed = placed.await.expect("the controller places the pair");
        assert_eq!(placed, decodes[0].0, "the decode of the prefill's contract");
        assert_eq!(answered(&router, MODEL).await.status, StatusCode::OK);

        let asking = asking(&router);
        for model in [TWO_CONTRACTS, ONE_SIDE] {
            let pairs = router.pd_pairs(model);
            assert!(!pairs.can_pair(), "{model}: the index pairs nobody");
            let (inputs, stated) = (PlacementInputs::default(), placement::Stated::nothing());
            let asked = router.ask_pd_pair(&asking, model, inputs, stated);
            assert!(asked.is_none(), "{model}: the controller is asked nothing");
            let read = answered(&router, model).await;
            let refused = (read.status, read.code.as_str());
            let incompatible = (StatusCode::SERVICE_UNAVAILABLE, "no_compatible_pd_pair");
            assert_eq!(refused, incompatible, "{model}");
            let names = read.message.contains("prepared_input");
            assert!(names, "{model}: {}", read.message);
        }
        let sent = (chats(&decodes[1].1), chats(&decodes[2].1));
        assert_eq!(sent, (0, 0), "a refused pair's decode is sent nothing");
        assert!(stands(&app), "the session stood throughout");
        stop.send(()).expect("the controller still serves");
    };
    let (served, ()) = tokio::join!(served, gateway);
    served.expect("the controller stops clean");
}

/// Where the gateway's own index pairs and its controller's lists do not,
/// the client reads the controller's refusal, and that answer names no
/// contract. The controller was told a prefill that states the contract `a`
/// and a decode that states `b`: it pairs the two no more, in any pairing
/// mode. The gateway holds one more decode, which states `a` and which its
/// controller was never told. So its own index pairs the prefill with that
/// decode, and the route asks its controller. The controller sheds the pair
/// for want of a partner, and its word is the request's answer: the client
/// reads the 503 of a decode side with no worker open, and the gateway's
/// line says that its controller shed the pair. Neither names a contract,
/// and neither names the stage that found no partner: a gateway reads that
/// stage of its controller's under the one name `controller`.
///
/// A gateway under a controller registers no worker of its own. So in a
/// fleet this state is a window: the controller's list lost the decode of
/// the prefill's contract, or a contract was written again there, and the
/// gateway has not followed the change yet. The case makes the window
/// stand by a decode registered at the gateway alone.
///
/// A controller that compares no contract answers the two workers it was
/// told as a pair. The gateway's own classes let no such pair through, its
/// own engine places the prefill with the decode it holds, and no chat is
/// refused: the wait for the refusal runs out there. A pair whose answer
/// came behind the route's wait is the gateway's own too, so the case asks
/// until one chat is refused. The decode of the other contract is sent
/// nothing throughout.
#[tokio::test]
async fn a_pair_its_controller_cannot_partner_is_refused_with_no_word_of_a_contract() {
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
        let (other, other_sent) = spawn_recording_stub("{}").await;
        let (alone, _) = spawn_recording_stub("{}").await;
        let prefill = contract_facts(&prefill, Role::Prefill, MODEL, Some("a"));
        tell(&holder, &store, prefill);
        let other = contract_facts(&other, Role::Decode, MODEL, Some("b"));
        tell(&holder, &store, other);
        let (app, router) = pair_gateway(Some(address)).await;
        let follows = || {
            let held = app.worker_registry.get_all();
            held.len() == 2 && held.iter().all(|worker| worker.is_healthy())
        };
        until("the two workers the controller told", follows).await;
        until("the session with the controller", || stands(&app)).await;
        let pairs = || router.pd_pairs(MODEL).can_pair();
        assert!(!pairs(), "the two contracts pair nowhere");
        hold_decode_stating(&router, &alone, "a");
        assert!(pairs(), "the gateway's own pair");

        let refused = tokio::time::timeout(WITHIN, async {
            loop {
                let read = answered(&router, MODEL).await;
                if read.status != StatusCode::OK {
                    break read;
                }
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        });
        let refused = refused
            .await
            .unwrap_or_else(|_| panic!("timed out waiting for the controller's refusal"));
        let words = Answered {
            status: StatusCode::SERVICE_UNAVAILABLE,
            code: placement::NO_AVAILABLE_WORKERS_CODE.to_owned(),
            message: "No available servers: No available decode workers (all circuits open or \
                      unhealthy)"
                .to_owned(),
            reason: Some(
                "Grand Central shed the pair under controller, answered for its decode side"
                    .to_owned(),
            ),
        };
        assert_eq!(refused, words, "the controller's word, with no contract");
        let sent = chats(&other_sent);
        assert_eq!(sent, 0, "the decode of the other contract is sent nothing");
        assert!(stands(&app), "the session stood throughout");
        stop.send(()).expect("the controller still serves");
    };
    let (served, ()) = tokio::join!(served, gateway);
    served.expect("the controller stops clean");
}

/// The controller hears the release of a decode call's answer that is not
/// placed. A controller's pair under a spec that picks the decode after its
/// prefill, its prefill's send said: the first half of the route's call is
/// awaited and its answer held. The controller issued the decode's side by
/// it, and counts the request on that decode. The second half then runs
/// under a rule of the route that takes no decode. None of the answer's
/// decodes holds, so the answer is given up: the controller's count on the
/// decode is back at none, while the pair's lease stands on its file with
/// its prefill booked. The first decision's decode stands at the gateway.
///
/// A call that reaches the controller ahead of its prefill's dispatch
/// report is refused, and one whose answer comes late is given up. Such a
/// call issued nothing: its pair is let go and the next one asked.
#[tokio::test]
async fn the_controller_hears_the_release_of_a_decode_calls_answer_that_is_not_placed() {
    let (controller, [address, control], _file) = controller_holding(&later_decode()).await;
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
        let prefill_row = tell(&holder, &store, facts(&prefill, Role::Prefill));
        let decode_row = tell(&holder, &store, facts(&decode, Role::Decode));
        let (app, router) = gateway_following(address).await;
        later_in_force(&app).await;
        let record = ControllersRecord::of(&store, &holder, gateway_at(control).await);
        // The leases on the controller's file, and its counts on the
        // prefill and on the decode.
        let read = || {
            let counted = (record.counts(prefill_row), record.counts(decode_row));
            (record.on_file(), counted)
        };
        let asking = asking(&router);
        let pairs = || router.pd_pairs(MODEL);
        let takes_none = |_: &dyn Worker| false;

        let released = tokio::time::timeout(WITHIN, async {
            loop {
                until("the controller's file to stand empty", || {
                    read() == (0, (0, 0))
                })
                .await;
                let Some((_, guards)) = controllers_pair(&router).await else {
                    tokio::time::sleep(Duration::from_millis(5)).await;
                    continue;
                };
                let _sent = guards.prefill.sent();
                let ask = |first: &Placed| {
                    let inputs = PlacementInputs::default();
                    PDRouter::ask_decode_again(
                        &asking,
                        router.decode_call(MODEL, &pairs, inputs),
                        None,
                        first,
                    )
                };
                let wait = guards.decode.asked(&ask);
                let answer = wait.expect("the decode stands chosen").await;
                if read() != (1, (1, 1)) {
                    continue;
                }
                let place = |first: &Placed, ahead: WorkerLoadGuard, answer| {
                    let inputs = PlacementInputs {
                        candidate_filter: Some(&takes_none),
                        ..PlacementInputs::default()
                    };
                    asking.decode_placed(
                        router.decode_call(MODEL, &pairs, inputs),
                        first,
                        ahead,
                        false,
                        answer,
                    )
                };
                let stands = guards.decode.placed(&place, answer);
                assert_eq!(stands.worker().url(), decode, "the first decode stands");
                until("the release of what the answer issued", || {
                    read() == (1, (1, 0))
                })
                .await;
                break;
            }
        });
        released
            .await
            .expect("the controller answers a decode call");
        until("the pair let go to leave the controller's file", || {
            read() == (0, (0, 0))
        })
        .await;
        stop.send(()).expect("the controller still serves");
    };
    let (served, ()) = tokio::join!(served, gateway);
    served.expect("the controller stops clean");
}

/// The controller hears the words of a pair whose decode moves behind its
/// prefill, through the pair route. Under a spec that picks the decode
/// after its prefill the route asks its controller for the decode again
/// behind the prefill's answer. A picker that takes turns is not asked a
/// second time for one request: the controller answers the decode it named
/// first, with the other decode behind it as its alternate. Here the
/// gateway's own object of that first decode stops being ready while the
/// prefill runs. So the second half takes the alternate, and the request
/// goes there. The servers hold their answers, and the controller's record
/// is read at two stops and at the end:
///
/// - At the prefill's stop the pair's lease stands on the controller's
///   file with the prefill booked and no decode: the decode stands chosen.
/// - At the decode's stop the controller counts the request on the decode
///   it went to, on the first decode not, and on the prefill no more. It
///   issued the decode's side by the call, which it takes under a
///   dispatched prefill alone: so it had heard the prefill's send. It
///   booked that side on the first decode, and the decode's send names the
///   alternate: the count stands there once the controller has heard that
///   send. It heard the prefill's end with the decode's side live: the
///   sides say that end behind the decode the call took. The gateway's own
///   guard counts the decode the request went to, under the routing key it
///   counted the first one under, and the first one no more.
/// - At the end nothing stands: the controller heard the decode's end.
///
/// The record tells no order between the prefill's end and the decode's
/// send: no stop stands between the two on the route
/// ([`ControllersRecord`] names the crate's case that holds it). A pair
/// the gateway's own engine placed behind a late answer, and one whose
/// call took no decode, are let through and the next request asked.
#[tokio::test]
async fn the_controller_hears_the_words_of_a_decode_that_moves_behind_its_prefill() {
    let (controller, [address, control], _file) = controller_holding(&later_decode()).await;
    let mut readiness = controller.readiness();
    let (store, holder) = (controller.store(), controller.workers());
    let (stop, stopped) = oneshot::channel::<()>();
    let served = controller.serve(async {
        let _ = stopped.await;
    });

    let gateway = async {
        assert_eq!(readiness.wait_for(State::Leader).await, Some(State::Leader));
        let prefill = held_chats(HANDOFF).await;
        let decodes = [held_chats(DECODED).await, held_chats(DECODED).await];
        let prefill_row = tell(&holder, &store, handoff_facts(&prefill.url, Role::Prefill));
        let rows = [&decodes[0], &decodes[1]]
            .map(|decode| tell(&holder, &store, handoff_facts(&decode.url, Role::Decode)));
        let (app, router) = gateway_following(address).await;
        later_in_force(&app).await;
        let record = ControllersRecord::of(&store, &holder, gateway_at(control).await);
        // The leases on the controller's file, and its counts on the
        // prefill and on each decode.
        let read = || {
            let counted = (
                record.counts(prefill_row),
                rows.map(|row| record.counts(row)),
            );
            (record.on_file(), counted)
        };
        // The gateway's own objects of the two decodes, which its guards
        // count.
        let own = [&decodes[0], &decodes[1]].map(|decode| {
            let own = router.worker_registry.get_by_url(&decode.url);
            own.expect("the gateway follows the decode")
        });
        let mut headers = HeaderMap::new();
        headers.insert("x-smg-routing-key", HeaderValue::from_static(SESSION));

        let moved = tokio::time::timeout(WITHIN, async {
            loop {
                until("the controller's file to stand empty", || {
                    read() == (0, (0, [0, 0]))
                })
                .await;
                let recorder =
                    metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
                let stops = async {
                    prefill.reached.notified().await;
                    let controllers = by_controller(&recorder);
                    let at_prefill = read();
                    // The decode the selection named is counted from then on.
                    let counted = [own[0].load(), own[1].load()];
                    assert!(
                        matches!(counted, [1, 0] | [0, 1]),
                        "one decode: {counted:?}"
                    );
                    let first = counted[1];
                    // That decode stops being ready at the gateway alone:
                    // its controller still names it first.
                    own[first].set_status(WorkerStatus::NotReady);
                    prefill.answers.notify_one();
                    let went = tokio::select! {
                        () = decodes[0].reached.notified() => 0,
                        () = decodes[1].reached.notified() => 1,
                    };
                    let moved = controllers && went != first;
                    if moved {
                        assert_eq!(at_prefill, (1, (1, [0, 0])), "at the prefill's stop");
                        let mut booked = [0, 0];
                        booked[went] = 1;
                        until("the decode's send and the prefill's end", || {
                            read() == (1, (0, booked))
                        })
                        .await;
                        let counted = [own[0].load(), own[1].load()];
                        assert_eq!(counted, booked, "the gateway counts the decode taken");
                        let keyed = [&own[0], &own[1]].map(|own| own.routing_key_inflight(SESSION));
                        assert_eq!(keyed, booked, "under the key of the first decode's count");
                    }
                    decodes[went].answers.notify_one();
                    own[first].set_status(WorkerStatus::Ready);
                    moved
                };
                let chat = counted_under(&recorder, chat_under(&router, Some(&headers)));
                tokio::pin!(chat, stops);
                let moved = tokio::select! {
                    biased;
                    moved = &mut stops => moved,
                    status = &mut chat => panic!("the chat ended ahead of its stops: {status}"),
                };
                assert_eq!(chat.await, StatusCode::OK);
                if moved {
                    break;
                }
            }
        });
        moved
            .await
            .expect("a decode moves to the alternate its controller named");
        until("the decode's end to leave the controller's file", || {
            read() == (0, (0, [0, 0]))
        })
        .await;
        stop.send(()).expect("the controller still serves");
    };
    let (served, ()) = tokio::join!(served, gateway);
    served.expect("the controller stops clean");
}

/// An answer the second half places keeps what it issued. A controller's
/// pair under a spec that picks the decode after its prefill states its
/// later decode, so the controller's answer comes under the prefill's
/// lease alone and the pair's decode stands chosen. Behind the prefill's
/// send the route's call goes to the controller in its two halves. The
/// controller knows one decode and names it again, so the first decode
/// stands, and the controller counts the request on it from the call on:
/// through the second half and the decode's send, to the pair's end. The
/// gateway holds a second decode its controller was never told, and no
/// call takes it.
#[tokio::test]
async fn a_controllers_pair_asks_its_controller_for_the_decode_again_behind_the_prefill() {
    let (controller, [address, control], _file) = controller_holding(&later_decode()).await;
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
        let decode_row = tell(&holder, &store, facts(&decode, Role::Decode));
        let (app, router) = gateway_following(address).await;
        later_in_force(&app).await;
        let record = ControllersRecord::of(&store, &holder, gateway_at(control).await);
        let read = || (record.on_file(), record.counts(decode_row));
        let (alone, _) = spawn_recording_stub("{}").await;
        hold_here(&router, &alone, WorkerType::Decode);
        let asking = asking(&router);
        let pairs = || router.pd_pairs(MODEL);
        let ask = |first: &Placed| {
            let inputs = PlacementInputs::default();
            PDRouter::ask_decode_again(
                &asking,
                router.decode_call(MODEL, &pairs, inputs),
                None,
                first,
            )
        };
        let place = |first: &Placed, ahead: WorkerLoadGuard, answer| {
            let inputs = PlacementInputs::default();
            asking.decode_placed(
                router.decode_call(MODEL, &pairs, inputs),
                first,
                ahead,
                false,
                answer,
            )
        };

        // Four pairs whose call the controller answered with a decode. A
        // selection whose answer came late is the gateway's own, and a call
        // that issued nothing leaves its decode as first decided: both are
        // passed over.
        let kept = tokio::time::timeout(WITHIN, async {
            let mut placed = 0;
            while placed < 4 {
                until("the controller's file to stand empty", || read() == (0, 0)).await;
                let Some((named, guards)) = controllers_pair(&router).await else {
                    tokio::time::sleep(Duration::from_millis(5)).await;
                    continue;
                };
                assert_eq!(named.url(), decode, "the decode the controller knows");
                let _sent = guards.prefill.sent();
                let wait = guards.decode.asked(&ask);
                let answer = wait.expect("the decode stands chosen").await;
                if read() != (1, 1) {
                    continue;
                }
                let again = guards.decode.placed(&place, answer);
                assert_eq!(again.worker().url(), decode, "the decode named again");
                assert_eq!(read(), (1, 1), "the answer placed keeps its issue");
                let (_, _guard) = again.sent();
                assert_eq!(read(), (1, 1), "the decode's send books nothing more");
                placed += 1;
            }
        });
        kept.await
            .expect("the controller names the pair's decode again");
        until("the pairs' ends to leave the controller's file", || {
            read() == (0, 0)
        })
        .await;
        assert_eq!(one_chat(&router).await, StatusCode::OK);

        stop.send(()).expect("the controller still serves");
    };
    let (served, ()) = tokio::join!(served, gateway);
    served.expect("the controller stops clean");
}

/// A pair the gateway's own engine placed under a controller goes the same
/// road: the call's first half asks nothing, and its second half is the
/// gateway's own engine's call. Here the controller is gone. The session
/// ended, so nothing is asked, and the gateway's own engine decides the
/// pair under the spec its controller pushed. The decode it named stops
/// being ready while the prefill runs, and the request goes to the other
/// decode behind the prefill's answer, which is counted for it.
#[tokio::test]
async fn a_pair_the_gateways_own_engine_placed_under_a_controller_is_asked_of_that_engine() {
    let (controller, [address, _], _file) = controller_holding(&later_decode()).await;
    let mut readiness = controller.readiness();
    let (store, holder) = (controller.store(), controller.workers());
    let (stop, stopped) = oneshot::channel::<()>();
    let served = controller.serve(async {
        let _ = stopped.await;
    });

    let gateway = async {
        assert_eq!(readiness.wait_for(State::Leader).await, Some(State::Leader));
        let prefill = held_chats(HANDOFF).await;
        let decodes = [held_chats(DECODED).await, held_chats(DECODED).await];
        tell(&holder, &store, handoff_facts(&prefill.url, Role::Prefill));
        for decode in &decodes {
            tell(&holder, &store, handoff_facts(&decode.url, Role::Decode));
        }
        let (app, router) = gateway_following(address).await;
        later_in_force(&app).await;
        let own = [&decodes[0], &decodes[1]].map(|decode| {
            let own = router.worker_registry.get_by_url(&decode.url);
            own.expect("the gateway follows the decode")
        });

        stop.send(()).expect("the controller still serves");
        until("the session's end", || !stands(&app)).await;
        let stops = async {
            prefill.reached.notified().await;
            // The decode the selection named is counted from then on.
            let first = usize::from(own[1].load() == 1);
            own[first].set_status(WorkerStatus::NotReady);
            prefill.answers.notify_one();
            let went = tokio::select! {
                () = decodes[0].reached.notified() => 0,
                () = decodes[1].reached.notified() => 1,
            };
            assert_ne!(
                went, first,
                "the gateway's own engine names the other decode"
            );
            let mut booked = [0, 0];
            booked[went] = 1;
            assert_eq!([own[0].load(), own[1].load()], booked);
            decodes[went].answers.notify_one();
        };
        let (status, ()) = tokio::join!(one_chat(&router), stops);
        assert_eq!(status, StatusCode::OK);
    };
    let (served, ()) = tokio::join!(served, gateway);
    served.expect("the controller stops clean");
}

/// Two pairs of one session ask their decodes again at once, each under its
/// body's own id. The route's attempt holds the one key it derived of the
/// two ids, and the link takes one ask an id at a time: under the shared
/// key the second call would not leave, and its decode would stand as
/// first decided. The route's call states the body's own id on its frame,
/// as the pair's ask does. Both calls leave, and the controller counts
/// both requests on the decode it names.
#[tokio::test]
async fn two_pairs_of_one_session_at_once_each_ask_their_decode_under_their_own_id() {
    let (controller, [address, control], _file) = controller_holding(&later_decode()).await;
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
        let decode_row = tell(&holder, &store, facts(&decode, Role::Decode));
        let (app, router) = gateway_following(address).await;
        later_in_force(&app).await;
        let record = ControllersRecord::of(&store, &holder, gateway_at(control).await);
        let read = || (record.on_file(), record.counts(decode_row));
        let asking = asking(&router);
        let pairs = || router.pd_pairs(MODEL);
        // What the route's attempt states of both requests: the key it
        // derived of their ids, which end in a turn's suffix.
        let inputs = PlacementInputs {
            rid_key: Some("session-7"),
            rid: Some("session-7"),
            ..PlacementInputs::default()
        };
        // One join polls the second call while the first waits for its
        // answer, so both frames are out before either answer is read. A
        // pair whose first answer came late is the gateway's own, and a
        // call that came ahead of its prefill's dispatch report is refused:
        // two more pairs are asked, under the next two turns.
        let both = tokio::time::timeout(WITHIN, async {
            let mut turn = 0;
            loop {
                until("the controller's file to stand empty", || read() == (0, 0)).await;
                let ids = [turn + 1, turn + 2].map(|turn| format!("session-7_t{turn}"));
                turn += 2;
                let own = |id: &String| {
                    let id = id.clone();
                    move || Some(id)
                };
                let first = controllers_pair_of(&router, inputs, own(&ids[0]));
                let second = controllers_pair_of(&router, inputs, own(&ids[1]));
                let (Some((_, first)), Some((_, second))) = tokio::join!(first, second) else {
                    tokio::time::sleep(Duration::from_millis(5)).await;
                    continue;
                };
                let _sent = (first.prefill.sent(), second.prefill.sent());
                let ask = |id: &str, decode: &Placed| {
                    PDRouter::ask_decode_again(
                        &asking,
                        router.decode_call(MODEL, &pairs, inputs),
                        Some(id),
                        decode,
                    )
                };
                let (ask_first, ask_second) = (
                    |decode: &Placed| ask(&ids[0], decode),
                    |decode: &Placed| ask(&ids[1], decode),
                );
                let waits = (
                    first.decode.asked(&ask_first),
                    second.decode.asked(&ask_second),
                );
                let (Some(first_wait), Some(second_wait)) = waits else {
                    panic!("each decode stands chosen");
                };
                let _answers = tokio::join!(first_wait, second_wait);
                if read() == (2, 2) {
                    break;
                }
            }
        });
        both.await
            .expect("each pair of the session asks its decode under its own id");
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

/// A pair that an admission holds waits in the pair route under a
/// controller's address too. Nobody serves the address here, so the ask
/// finds no answer and the gateway places no pair of a held band by
/// itself: only the controller places one, and the gateway reads no load
/// limit for it. This spec's load limit reads a load report of the prefill
/// pool. The pair takes a ticket of the gateway's own, whose turn never
/// comes, waits its whole wait and is answered the hold's 429. Neither
/// worker is sent a byte: no worker stands at either address.
#[tokio::test]
async fn a_pair_no_controller_answers_waits_its_whole_wait() {
    let spec = holding_spec_by(true, 300, true);
    let app = gateway_no_controller_answers(pair_config(None), spec).await;
    let router = PDRouter::new(&app).await.expect("the pair router");
    hold_here(&router, "http://prefill.invalid:1", WorkerType::Prefill);
    hold_here(&router, "http://decode.invalid:1", WorkerType::Decode);
    let asked = Instant::now();
    let answered = one_chat(&router).await;
    let waited = asked.elapsed();
    assert_eq!(answered, StatusCode::TOO_MANY_REQUESTS);
    assert!(waited >= Duration::from_millis(300), "{waited:?}");
}

/// A spec that issues session ids, held by a controller and pushed to its
/// gateway. A chat that brings no key is issued one id at both halves of
/// the placement its controller is asked for. The ask's frame states the id
/// as the request's key, so the controller pins it: each chat that brings
/// the id back is sent to the first one's decode, where the controller's
/// turns move a chat of another session to the other. The answer the
/// controller placed says the same id, and the route writes it on the
/// response. A chat that brings its id back is issued none.
#[tokio::test]
async fn a_chat_asked_of_a_controller_is_issued_one_session_id_at_both_halves() {
    let presets = PolicySpec::pair_presets("round_robin", "round_robin");
    let mut document = presets.expect("the pair presets");
    document.view.headers = vec!["x-talk".to_owned()];
    let rule = json!({"sticky_header": "x-talk", "issue_session_id": true});
    document.bindings[0].sessions = serde_json::from_value(rule).expect("a rule");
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
        tell_worker(&holder, &store, &prefill, Role::Prefill);
        let mut decodes = Vec::new();
        for _ in 0..2 {
            let (decode, sent) = spawn_recording_stub("{}").await;
            tell_worker(&holder, &store, &decode, Role::Decode);
            decodes.push(sent);
        }
        let (app, router) = gateway_following(address).await;
        let engine = app.policy_registry.engine().expect("the engine runs");
        until("the pushed spec that issues ids", || {
            engine.issues_session_ids()
        })
        .await;

        // The chats each decode was sent so far.
        let sent = || {
            let chats = |sent: &Arc<std::sync::Mutex<Vec<(String, Value)>>>| {
                let sent = sent.lock().expect("the stub's record");
                let chat = |(path, _): &&(String, Value)| path == ChatCompletionRequest::ROUTE;
                sent.iter().filter(chat).count()
            };
            [chats(&decodes[0]), chats(&decodes[1])]
        };
        // One chat under the gateway's own id `own`, with the session id
        // `talk` where it brings one: whether its controller placed it, the
        // decode it was sent to, and the id its response bears.
        let chat = |own: String, talk: Option<String>| {
            let (router, sent) = (&router, &sent);
            async move {
                let mut headers = HeaderMap::new();
                let own = own.parse().expect("an id");
                headers.insert(&OWN_REQUEST_ID, own);
                if let Some(talk) = talk {
                    headers.insert("x-talk", talk.parse().expect("an id"));
                }
                let tenant = TenantRequestMeta::new(TenantKey::new("test-tenant"));
                let asked: ChatCompletionRequest = serde_json::from_value(json!({
                    "model": MODEL,
                    "max_tokens": 50,
                    "messages": [{"role": "user", "content": "hi"}],
                }))
                .expect("a chat request");
                let before = sent();
                let recorder =
                    metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
                let routed = router.route_chat(Some(&headers), &tenant, Arc::new(asked), MODEL);
                let response = counted_under(&recorder, routed).await;
                assert_eq!(response.status(), StatusCode::OK);
                let issued = response.headers().get("x-talk");
                let issued = issued.map(|id| id.to_str().expect("an id's text").to_owned());
                let body = axum::body::to_bytes(response.into_body(), usize::MAX).await;
                drop(body.expect("the decode's answer"));
                let after = sent();
                let decode = (0..2).find(|&at| after[at] > before[at]);
                (by_controller(&recorder), decode.expect("a decode"), issued)
            }
        };

        // A chat whose answer came late is the gateway's own: the next is
        // asked under another id, until the controller places one.
        let session = tokio::time::timeout(WITHIN, async {
            let mut turn = 0;
            loop {
                turn += 1;
                let (controllers, decode, issued) = chat(format!("first-{turn}"), None).await;
                let id = issued.expect("a chat that brings no key is issued an id");
                assert_eq!(id.len(), 32, "{id}");
                if controllers {
                    break (id, decode);
                }
            }
        });
        let (id, pinned) = session.await.expect("the controller places a chat");

        // The id brought back: four chats the controller places follow its
        // pin, and none is issued an id.
        let followed = tokio::time::timeout(WITHIN, async {
            let (mut placed, mut turn) = (0, 0);
            while placed < 4 {
                turn += 1;
                let brought = Some(id.clone());
                let (controllers, decode, issued) = chat(format!("back-{turn}"), brought).await;
                assert_eq!(issued, None, "a chat that brings its id is issued none");
                if controllers {
                    assert_eq!(decode, pinned, "the session's decode");
                    placed += 1;
                }
            }
        });
        followed
            .await
            .expect("the controller places the session's chats");

        // A chat of another session takes the controller's turns: one of
        // them is sent to the other decode.
        let moved = tokio::time::timeout(WITHIN, async {
            let mut turn = 0;
            loop {
                turn += 1;
                let (controllers, decode, _) = chat(format!("other-{turn}"), None).await;
                if controllers && decode != pinned {
                    break;
                }
            }
        });
        moved
            .await
            .expect("the controller's turns reach the other decode");
        stop.send(()).expect("the controller still serves");
    };
    let (served, ()) = tokio::join!(served, gateway);
    served.expect("the controller stops clean");
}

/// A spec whose rule issues session ids under `x-request-id`, held by a
/// controller and pushed to its gateway. The gateway refuses the push at
/// the word's path, as its start refuses such a spec: its request-id layer
/// states its own id of the request under that header on every response,
/// over the issued one. The refusal is a thing this build does not do, the
/// kind a host that issues no id refuses the word by. The controller's
/// spec read call lists the gateway's answer in those words, and the
/// gateway's engine keeps the spec it started with, which issues no id.
#[tokio::test]
async fn a_pushed_rule_whose_issued_id_comes_back_under_x_request_id_is_refused() {
    let presets = PolicySpec::pair_presets("round_robin", "round_robin");
    let mut document = presets.expect("the pair presets");
    document.view.headers = vec!["x-request-id".to_owned()];
    let rule = json!({"sticky_header": "x-request-id", "issue_session_id": true});
    document.bindings[0].sessions = serde_json::from_value(rule).expect("a rule");
    let (controller, [address, control], _file) = controller_holding(&document).await;
    let mut readiness = controller.readiness();
    let (stop, stopped) = oneshot::channel::<()>();
    let served = controller.serve(async {
        let _ = stopped.await;
    });

    let gateway = async {
        assert_eq!(readiness.wait_for(State::Leader).await, Some(State::Leader));
        let (app, _router) = pair_gateway(Some(address)).await;
        until("the session with the controller", || stands(&app)).await;
        let (_, accepted, words) = answer_at(control).await;
        assert!(!accepted, "the gateway takes no such spec");
        let refusal = "bindings[0].sessions.issue_session_id: issuing a session id under `x-request-id` (this gateway states its own id of each request there, over the issued one: name another header ahead of it) is not in this build";
        assert_eq!(words, refusal);
        let engine = app.policy_registry.engine().expect("the engine runs");
        assert!(!engine.issues_session_ids(), "the spec it started with");
        stop.send(()).expect("the controller still serves");
    };
    let (served, ()) = tokio::join!(served, gateway);
    served.expect("the controller stops clean");
}

/// A pair its controller's admission holds waits in the pair route, and is
/// asked of the controller again at the turn the controller tells. The
/// controller's catalog says that it holds requests, and its spec holds a
/// pair behind one send on a prefill ([`holding_spec`]). The pairs placed
/// ahead keep that send. The next pair is answered the controller's ticket
/// and waits on it. Its route is dropped there, as a client that leaves
/// drops it: the hold gives the ticket up by name, so the controller's one
/// ticket is free for a later pair, which waits in its turn. Once the
/// pairs ahead are let go the controller tells that turn, and the pair
/// that waited is placed.
#[tokio::test]
async fn a_pair_its_controller_holds_waits_for_its_turn_and_is_placed() {
    let spec = holding_spec(60_000, true);
    let (controller, [address, _], _file) = controller_holding(&spec).await;
    let mut readiness = controller.readiness();
    let (store, holder) = (controller.store(), controller.workers());
    let (stop, stopped) = oneshot::channel::<()>();
    let served = controller.serve(async {
        let _ = stopped.await;
    });

    let gateway = async {
        assert_eq!(readiness.wait_for(State::Leader).await, Some(State::Leader));
        tell_worker(&holder, &store, "http://held-prefill:8000", Role::Prefill);
        tell_worker(&holder, &store, "http://held-decode:8000", Role::Decode);
        let (_app, router) = gateway_following(address).await;
        let select = || {
            let (inputs, stated) = (PlacementInputs::default(), placement::Stated::nothing);
            Box::pin(router.select_pd_pair_with_admission(MODEL, inputs, None, stated, || None))
        };
        let (ahead, left) = until_one_waits(select).await;
        drop(left);
        let (later, held) = until_one_waits(select).await;
        drop((ahead, later));
        let placed = tokio::time::timeout(WITHIN, held).await;
        let placed = placed.expect("the controller tells the turn");
        assert!(placed.is_ok(), "the pair is placed at its turn");
        stop.send(()).expect("the controller still serves");
    };
    let (served, ()) = tokio::join!(served, gateway);
    served.expect("the controller stops clean");
}

/// A gateway of the pair mode that starts again under its name gives its
/// controller's load limit back the pair that the process before left. The
/// controller's spec holds a pair behind one send on a prefill
/// ([`holding_spec`]). A first gateway's chat runs through the pair route:
/// its two workers hold their answers ([`held_chats`]), and the controller
/// holds the pair's lease with both sides dispatched. A second gateway's
/// chat then waits on the controller's ticket, behind that prefill's send.
///
/// The first gateway goes with no word: the address it dialed ends its
/// streams ([`front_that_ends`]), so the controller hears no end of its
/// pair. Inside the grace period a link keeper says `Hello` under the name
/// the first gateway stated ([`keeper_under`]). It holds nothing, and its
/// `Hello` says so. The controller releases both sides of the pair that the
/// process before left. The chat that waited is told its turn and reaches
/// both workers, and its pair stands alone on the controller's file: no
/// side of the first pair stays there.
///
/// The load limit reads the prefill's sends alone, so the turn shows the
/// prefill side's release. The controller's file shows the decode side's.
#[tokio::test]
async fn a_gateway_that_starts_again_gives_a_load_limit_back_the_pair_it_left() {
    use crate::app_context::worker_follower_tests::{
        dispatched_whole, front_that_ends, keeper_under, leases_the_controller_holds,
    };

    let spec = holding_spec(60_000, true);
    let pushed = spec.digest().expect("the spec's digest");
    let (controller, [address, control], _file) = controller_holding(&spec).await;
    let mut readiness = controller.readiness();
    let (store, holder) = (controller.store(), controller.workers());
    let (stop, stopped) = oneshot::channel::<()>();
    let served = controller.serve(async {
        let _ = stopped.await;
    });

    let gateways = async {
        assert_eq!(readiness.wait_for(State::Leader).await, Some(State::Leader));
        let (prefill, decode) = (held_chats("{}").await, held_chats(DECODED).await);
        tell_worker(&holder, &store, &prefill.url, Role::Prefill);
        tell_worker(&holder, &store, &decode.url, Role::Decode);
        let took = |app: &AppContext| {
            let engine = app.policy_registry.engine().expect("the engine runs");
            engine.spec().digest() == Some(pushed)
        };
        // One more chat at both of its workers: each worker's server says
        // each chat it takes once.
        let at_its_workers = || async {
            let both = async {
                prefill.reached.notified().await;
                decode.reached.notified().await;
            };
            let both = tokio::time::timeout(WITHIN, both).await;
            both.expect("a chat at both of its workers");
        };
        // The id of the one pair on the controller's file, once both of
        // its sides stand dispatched.
        let dispatched = dispatched_whole(2);

        // The process before: its chat runs on the two workers, and the
        // controller holds the pair's lease, both sides dispatched.
        let (front, end) = front_that_ends(address).await;
        let (before, router) = gateway_following(front).await;
        until("the spec at the first gateway", || took(&before)).await;
        let name = before.stated_name.clone().expect("the name it stated");
        let running = one_chat(&router);
        tokio::pin!(running);
        tokio::select! {
            biased;
            () = at_its_workers() => {}
            status = &mut running => panic!("the workers hold their answers: {status}"),
        }
        let left = leases_the_controller_holds(control, "the running pair", &dispatched).await;

        // Another gateway's chat waits behind that prefill's send. Under
        // port 0 that gateway states a name of its own.
        let settings = RouterConfig {
            port: 0,
            ..pair_config(Some(address))
        };
        let (other, asked) = pair_gateway_of(settings).await;
        let pairs = || asked.pd_pairs(MODEL).can_pair();
        until("the pair at the second gateway", pairs).await;
        until("the second gateway's session", || stands(&other)).await;
        until("the spec at the second gateway", || took(&other)).await;
        let through = || Box::pin(one_chat(&asked));
        let (ahead, mut held) = until_one_waits(through).await;
        assert!(ahead.is_empty(), "no pair passes the load limit: {ahead:?}");
        let sent_more = futures::FutureExt::now_or_never(prefill.reached.notified());
        assert!(sent_more.is_none(), "the prefill is sent nothing more");

        // The first gateway goes with no word. Inside the grace period a
        // keeper says `Hello` under its name, and holds nothing.
        end.send_replace(true);
        let again = keeper_under(address, name).await;

        // The controller released both sides of the pair that the process
        // before left. The chat that waited is told its turn and reaches
        // the workers, and its pair stands alone on the controller's file.
        // That chat asks again as its own future runs.
        tokio::select! {
            biased;
            () = at_its_workers() => {}
            status = &mut held => panic!("the workers hold these answers too: {status}"),
        }
        let later = leases_the_controller_holds(control, "the later pair", &dispatched).await;
        assert_ne!(later, left, "the pair of the process before is gone");

        // The workers answer both chats.
        for worker in [&prefill, &decode] {
            worker.answers.notify_one();
            worker.answers.notify_one();
        }
        let both = async { (running.await, held.await) };
        let answered = tokio::time::timeout(WITHIN, both).await;
        let answered = answered.expect("the workers' answers");
        assert_eq!(answered, (StatusCode::OK, StatusCode::OK));
        again.stop().await;
        stop.send(()).expect("the controller still serves");
    };
    let (served, ()) = tokio::join!(served, gateways);
    served.expect("the controller stops clean");
}

/// A pair is charged once in a limit its controller counts: at its first
/// ask. The controller's spec picks a pair's decode behind its prefill
/// ([`later_decode`]), under one limit of its admission's requests in
/// `enforce` with room for far more pairs than the case asks. The pair
/// route then asks its controller twice for one pair: for the pair, and for
/// its decode again behind the prefill's send. The controller's admin page
/// tells what the limit passed ([`limit_counted`]).
///
/// Each ask for a pair is counted there once, whether its answer comes in
/// time or late, so the count stands between the pairs the controller
/// placed and the pairs the case asked for. The decode's call, which the
/// controller answers with the decode it counts the request on, moves the
/// count nowhere. A whole chat through the route is one request more.
///
/// A selection whose answer came late is the gateway's own, and a call that
/// issued nothing leaves its decode as first decided: both are passed over,
/// and the next pair asked.
#[tokio::test]
async fn a_pair_is_charged_once_in_a_limit_its_controller_counts() {
    use crate::{
        app_context::worker_follower_tests::limit_counted,
        routers::common::placement::hold::limited_spec,
    };

    let limits = json!([{ "by": "admission", "requests_per_minute": 64, "mode": "enforce" }]);
    let document = limited_spec(later_decode(), limits);
    let (controller, [address, control], _file) = controller_holding(&document).await;
    let admin = controller.addresses().admin;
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
        let decode_row = tell(&holder, &store, facts(&decode, Role::Decode));
        let (app, router) = gateway_following(address).await;
        later_in_force(&app).await;
        let record = ControllersRecord::of(&store, &holder, gateway_at(control).await);
        let read = || (record.on_file(), record.counts(decode_row));
        let asking = asking(&router);
        let pairs = || router.pd_pairs(MODEL);
        let ask = |first: &Placed| {
            let inputs = PlacementInputs::default();
            PDRouter::ask_decode_again(
                &asking,
                router.decode_call(MODEL, &pairs, inputs),
                None,
                first,
            )
        };

        let start = limit_counted(admin, "passed").await;
        // The pairs the case asked for, and those the controller placed.
        let (mut asked, mut placed) = (0, 0);
        let charged = tokio::time::timeout(WITHIN, async {
            loop {
                until("the controller's file to stand empty", || read() == (0, 0)).await;
                asked += 1;
                let Some((_, guards)) = controllers_pair(&router).await else {
                    tokio::time::sleep(Duration::from_millis(5)).await;
                    continue;
                };
                placed += 1;
                let first = limit_counted(admin, "passed").await;
                assert!(
                    (start + placed..=start + asked).contains(&first),
                    "each pair is charged once: {first} of {placed} placed and {asked} asked"
                );
                let _sent = guards.prefill.sent();
                let wait = guards.decode.asked(&ask);
                let answer = wait.expect("the decode stands chosen").await;
                if read() != (1, 1) {
                    continue;
                }
                // The controller issued the decode by the call.
                let behind = limit_counted(admin, "passed").await;
                assert_eq!(behind, first, "the decode's call is charged nowhere");
                drop(answer);
                break behind;
            }
        });
        let behind = charged.await;
        let behind = behind.expect("the controller answers a pair's decode call");
        until("the pair's end to leave the controller's file", || {
            read() == (0, 0)
        })
        .await;

        // A whole chat asks for its pair and for its decode again: one
        // request more, whoever decided it.
        assert_eq!(one_chat(&router).await, StatusCode::OK);
        let counted = tokio::time::timeout(WITHIN, async {
            loop {
                let counted = limit_counted(admin, "passed").await;
                if counted > behind {
                    break counted;
                }
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        });
        let counted = counted.await.expect("the chat's pair is charged");
        assert_eq!(counted, behind + 1, "a chat is one request");
        assert!(stands(&app), "the session stood throughout");

        stop.send(()).expect("the controller still serves");
    };
    let (served, ()) = tokio::join!(served, gateway);
    served.expect("the controller stops clean");
}

/// Under a served controller whose spec limits tokens, the decode of a chat
/// stream is asked for its usage frame, as under a spec the gateway hosts.
/// The gateway puts the spec its controller pushes in force on its own
/// engine and reads it again ahead of its answer to the push. So the
/// callers' word says the limit of tokens once that answer stands, and the
/// route's ask reads that word alone, whoever places the pair. The prefill
/// side is asked nothing. The client asked for no frame, and reads the
/// stream with none.
#[tokio::test]
async fn a_chat_streams_decode_is_asked_for_the_usage_frame_under_a_controllers_token_limit() {
    use super::usage_frame::{chat_stream, prefill_options};
    use crate::routers::{
        common::placement::hold::limited_spec,
        http::router::usage_frame::{stream_of, streaming_worker, Writes},
    };

    let limits = json!([{ "by": "admission", "tokens_per_minute": 1_000_000, "mode": "enforce" }]);
    let document = PolicySpec::pair_presets("round_robin", "round_robin");
    let document = limited_spec(document.expect("the pair presets"), limits);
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
        let (decode, decode_sent) = streaming_worker(Writes::NoMember);
        let decode = spawn_stub(decode).await;
        tell_worker(&holder, &store, &prefill, Role::Prefill);
        tell_worker(&holder, &store, &decode, Role::Decode);
        let (_app, router) = gateway_following(address).await;
        // The gateway answers a push behind its read of the pushed spec.
        let (_, took, refused) = answer_at(control).await;
        assert!(took, "the gateway takes the pushed spec: {refused}");

        let read = chat_stream(&router, MODEL, None).await;
        assert_eq!(read, stream_of(Writes::NoMember, false));

        let decode_asked = {
            let sent = decode_sent.lock().expect("the sent bodies");
            let body = sent.last().expect("the chat reached the decode");
            body.get("stream_options").cloned()
        };
        assert_eq!(decode_asked, Some(json!({"include_usage": true})));
        let prefill_asked = prefill_options(&prefill_sent);
        assert_eq!(prefill_asked, None, "the prefill side is asked nothing");

        stop.send(()).expect("the controller still serves");
    };
    let (served, ()) = tokio::join!(served, gateway);
    served.expect("the controller stops clean");
}
