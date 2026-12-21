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
        controller_config, each_side_is_shadowed, gateway_no_controller_answers,
        placed_without_controller, proven_from_its_first_lead, send_with_controller, shadowed_pair,
        side_shadows_in, until_one_waits, ANSWER_WAIT_MS, SIDES,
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

mod asked_once;

const MODEL: &str = "sample-model";
const WITHIN: Duration = Duration::from_secs(20);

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

/// The prefill advertises its connector as a registration label.
fn handoff_facts(url: &str, role: Role) -> WorkerFacts {
    let mut stated = facts(url, role);
    stated.engine_kind = "vllm".to_owned();
    if matches!(role, Role::Prefill) {
        let connector = ("kv_connector".to_owned(), "NixlConnector".to_owned());
        stated.labels.extend([connector]);
    }
    stated
}

fn tell(holder: &Objects<Members>, store: &Arc<MemoryStore>, stated: WorkerFacts) -> WorkerId {
    let id = holder
        .upsert(store, stated, Registrant::Control)
        .expect("the controller's store takes the row")
        .id();
    let revision = holder.read_row(id).expect("the row stands").revision;
    holder.connect_row(store, id, revision);
    id
}

fn tell_worker(holder: &Objects<Members>, store: &Arc<MemoryStore>, url: &str, role: Role) {
    tell(holder, store, facts(url, role));
}

fn hold_here(router: &PDRouter, url: &str, role: WorkerType) {
    hold_labelled(router, url, role, None);
}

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

async fn controller_holding(
    spec: &PolicySpec,
) -> (Controller, [SocketAddr; 2], tempfile::NamedTempFile) {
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

/// The store keys gateway leases by the fingerprint of the subject in the spec acknowledgement.
async fn gateway_at(control: SocketAddr) -> GatewayId {
    let (subject, ..) = answer_at(control).await;
    GatewayId(fingerprint(subject.as_bytes()))
}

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

async fn pair_gateway(address: Option<SocketAddr>) -> (Arc<AppContext>, PDRouter) {
    pair_gateway_of(pair_config(address)).await
}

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
        grand_central_answer_wait_ms: ANSWER_WAIT_MS,
        ..RouterConfig::default()
    }
}

async fn pair_gateway_of(config: RouterConfig) -> (Arc<AppContext>, PDRouter) {
    let app = AppContext::from_config(config, 60, None, None)
        .await
        .expect("the gateway starts");
    let app = Arc::new(app);
    let router = PDRouter::new(&app).await.expect("the pair router");
    (app, router)
}

async fn gateway_following(address: SocketAddr) -> (Arc<AppContext>, PDRouter) {
    let (app, router) = pair_gateway(Some(address)).await;
    let pairs = || router.pd_pairs(MODEL).can_pair();
    until("the pair the controller told", pairs).await;
    until("the session with the controller", || stands(&app)).await;
    (app, router)
}

fn stands(app: &AppContext) -> bool {
    let under = app.policy_registry.controller();
    under.expect("the registry's cell is set").link.stands()
}

async fn controllers_pair(router: &PDRouter) -> Option<(Arc<dyn Worker>, PdLoadGuards)> {
    controllers_pair_of(router, PlacementInputs::default(), || None).await
}

/// The link allows one outstanding ask per ID, so concurrent turns sharing an override key use each
/// body's ID for both the pair and the later decode ask.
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

/// Selections count where the future is polled. Install the recorder on every poll.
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

/// An end report can also follow local placement after an ask on a live session. Check the
/// selection policy instead. Controller placements label both sides `controller`.
fn by_controller(recorder: &metrics_exporter_prometheus::PrometheusRecorder) -> bool {
    let counted = recorder.handle().render();
    let mut selections = counted
        .lines()
        .filter(|line| line.starts_with("smg_worker_selection_total{"));
    selections.any(|line| line.contains("policy=\"controller\""))
}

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

async fn one_chat(router: &PDRouter) -> StatusCode {
    chat_under(router, None).await
}

async fn chat_under(router: &PDRouter, headers: Option<&HeaderMap>) -> StatusCode {
    chat_by(router, "test-tenant", headers).await
}

async fn chat_by(router: &PDRouter, tenant: &str, headers: Option<&HeaderMap>) -> StatusCode {
    let response = chat_through(router, tenant, headers, MODEL).await;
    let status = response.status();
    let body = axum::body::to_bytes(response.into_body(), usize::MAX).await;
    drop(body.expect("the decode's answer"));
    status
}

async fn chat_through(
    router: &PDRouter,
    tenant: &str,
    headers: Option<&HeaderMap>,
    model: &str,
) -> Response {
    chat_saying(router, tenant, headers, model, "hi").await
}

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

fn later_decode() -> PolicySpec {
    let document = PolicySpec::pair_presets("round_robin", "round_robin");
    let mut document = document.expect("the pair presets");
    document.plans.pd_pair.decode = DecodePick::AfterPrefill;
    document
}

async fn later_in_force(app: &AppContext) {
    let engine = app.policy_registry.engine().expect("the engine runs");
    let later = || engine.spec().decode_pick() == DecodePick::AfterPrefill;
    until("the controller's spec in force", later).await;
}

fn asking(router: &PDRouter) -> placement::Asking {
    let own = placement::OwnPlacer(router.policy_registry.engine());
    match own.decider(&router.policy_registry) {
        placement::Decider::Controller(asking) => asking,
        placement::Decider::Here(_) => panic!("the gateway is under a controller"),
    }
}

struct ControllersRecord {
    store: Arc<MemoryStore>,
    holder: Arc<Objects<Members>>,
    gateway: GatewayId,
}

impl ControllersRecord {
    fn of(store: &Arc<MemoryStore>, holder: &Arc<Objects<Members>>, gateway: GatewayId) -> Self {
        Self {
            store: Arc::clone(store),
            holder: Arc::clone(holder),
            gateway,
        }
    }

    fn on_file(&self) -> usize {
        self.store.live(self.gateway)
    }

    fn counts(&self, row: WorkerId) -> usize {
        let object = self.holder.object(row);
        let object = object.expect("the controller holds the row's object");
        let worker = self.holder.registry().get(&object);
        worker.expect("the object stands").load()
    }
}

const HANDOFF: &str =
    r#"{"kv_transfer_params":{"remote_engine_id":"eng0","remote_block_ids":[1,2]}}"#;

const DECODED: &str = r#"{"choices":[]}"#;

const SESSION: &str = "session-7";

/// Hold only chats so the controller's load monitor can still poll the worker.
struct HeldChats {
    url: String,
    reached: Arc<Notify>,
    answers: Arc<Notify>,
}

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
        let filed_under = gateway_at(control).await;
        let booked = || store.live(filed_under);
        let (alone, alone_sent) = spawn_recording_stub("{}").await;
        hold_here(&router, &alone, WorkerType::Decode);
        let sent = || {
            let decodes = (chats(&decode_sent), chats(&alone_sent));
            (chats(&prefill_sent), decodes)
        };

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
        until("the pairs let go to leave the controller's file", || {
            booked() == 0
        })
        .await;
        let status = send_with_controller(&app, one_chat(&router)).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(sent(), (1, (1, 0)), "only the controller's pair was sent");
        until("the request's pair to leave the controller's file", || {
            booked() == 0
        })
        .await;

        stop.send(()).expect("the controller still serves");
        until("the session's end", || !stands(&app)).await;
        assert_eq!(placed_by_the_controller(&router, &booked).await, None);
        for _ in 0..4 {
            assert_eq!(one_chat(&router).await, StatusCode::OK);
        }
        assert_eq!(placed_without_controller(&app, &[]), 4);
        let (prefills, (told_after, held_after)) = sent();
        assert_eq!((prefills, told_after + held_after), (5, 5));
        assert!(
            told_after > 1 && held_after > 0,
            "the gateway's own engine sends to both decodes: {told_after} and {held_after}"
        );
    };
    let (served, ()) = tokio::join!(served, gateway);
    served.expect("the controller stops clean");
}

const GOLD: &str = "auth:gold";

fn told_apart_by_the_request() -> PolicySpec {
    let sides = r#""plan":"pd-pair","profile":{"prefill":"turns","decode":"turns"}"#;
    let text = format!(
        r#"{{"apiVersion":"smg.policy/v1","generation":1,
            "view":{{"headers":["x-tier"],
                    "labels":["tier=gold","tier=talk","tier=rest"]}},
            "tenants":{{"{GOLD}":{{}}}},
            "profiles":{{"turns":{{"pick":"round-robin"}}}},
            "bindings":[
                {{"match":{{"model":"*","tenant":"{GOLD}"}},"labels":["tier=gold"],{sides}}},
                {{"match":{{"model":"*","header":{{"name":"x-tier","values":["talk"]}}}},
                  "labels":["tier=talk"],{sides}}},
                {{"match":{{"model":"*"}},"labels":["tier=rest"],{sides}}}]}}"#
    );
    serde_json::from_str(&text).expect("a policy spec")
}

type Sent = Arc<std::sync::Mutex<Vec<(String, Value)>>>;

fn chats(sent: &Sent) -> usize {
    let sent = sent.lock().expect("the stub's record");
    let chat = |(path, _): &&(String, Value)| path == ChatCompletionRequest::ROUTE;
    sent.iter().filter(chat).count()
}

async fn chat_of(
    router: &PDRouter,
    tenant: &str,
    headers: Option<&HeaderMap>,
) -> (StatusCode, bool) {
    chat_saying_of(router, tenant, headers, "hi").await
}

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

fn told_apart_by_band_and_size() -> PolicySpec {
    let sides = r#""plan":"pd-pair","profile":{"prefill":"turns","decode":"turns"}"#;
    let text = format!(
        r#"{{"apiVersion":"smg.policy/v1","generation":1,
            "view":{{"labels":["tier=high","tier=long","tier=rest"]}},
            "tenants":{{"*":{{"max_priority":100}}}},
            "profiles":{{"turns":{{"pick":"round-robin"}}}},
            "bindings":[
                {{"match":{{"model":"*","priority":{{"min":1}}}},"labels":["tier=high"],{sides}}},
                {{"match":{{"model":"*","prompt_tokens":{{"min":256}}}},
                  "labels":["tier=long"],{sides}}},
                {{"match":{{"model":"*"}},"labels":["tier=rest"],{sides}}}]}}"#
    );
    serde_json::from_str(&text).expect("a policy spec")
}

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

        // 2,000 bytes of text: 500 tokens at four bytes a token.
        let long = "word ".repeat(400);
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

const CANARIED: &str = "auth:canaried";

fn shadowed_by_side(canaried: bool) -> PolicySpec {
    let canary = canaried.then(|| json!({ "tenants": [CANARIED] }));
    let mut spec = shadowed_pair(false, canary);
    if canaried {
        spec["tenants"][CANARIED] = json!({});
    }
    serde_json::from_value(spec).expect("a policy spec")
}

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

async fn page_of(admin: SocketAddr) -> String {
    let client = crate::server::http_client_builder().no_proxy().build();
    let page = client
        .expect("a client")
        .get(format!("http://{admin}/metrics"));
    let page = page.send().await.expect("the admin listener answers");
    page.text().await.expect("the page's text")
}

async fn chat_once(router: &PDRouter, tenant: &str, asked: &mut u64) -> bool {
    let (status, answered) = chat_of(router, tenant, None).await;
    *asked += 1;
    assert_eq!(status, StatusCode::OK, "chat {asked}");
    if !answered {
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    answered
}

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
            let (prefill, unsent, count) = prefill.unsent();
            ((prefill, decode), unsent, count)
        },
    )
    .await
}

/// Admission checks selection before queue capacity.
#[tokio::test]
async fn a_pair_its_controller_refused_takes_no_place_in_the_admission() {
    let document = PolicySpec::pair_presets("round_robin", "round_robin");
    let document = document.expect("the pair presets");
    let (controller, [address, _], _file) = controller_holding(&document).await;
    proven_from_its_first_lead(&controller);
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
                    Err(PdSelectionFailure::QueueFull) => {
                        // Decided here without an answer, it meets the full queue without awaiting.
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

        drop(first);
        let second = tokio::time::timeout(WITHIN, waiter).await;
        let second = second.unwrap_or_else(|_| panic!("timed out waiting for the queued pair"));
        assert!(second.is_ok(), "the queued pair is admitted");

        stop.send(()).expect("the controller still serves");
    };
    let (served, ()) = tokio::join!(served, gateway);
    served.expect("the controller stops clean");
}

fn contract_label(contract: &str) -> (String, String) {
    use smg_worker::pd::prepared_input::PAIRING_KEY_LABEL;

    (PAIRING_KEY_LABEL.to_owned(), contract.to_owned())
}

fn contract_facts(url: &str, role: Role, model: &str, contract: Option<&str>) -> WorkerFacts {
    let mut stated = facts(url, role);
    stated.models = vec![model.to_owned()];
    stated.labels.extend(contract.map(contract_label));
    stated
}

fn hold_decode_stating(router: &PDRouter, url: &str, contract: &str) {
    let label = contract_label(contract);
    hold_labelled(router, url, WorkerType::Decode, Some(label));
}

#[derive(Debug, PartialEq)]
struct Answered {
    status: StatusCode,
    code: String,
    message: String,
    reason: Option<String>,
}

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

const TWO_CONTRACTS: &str = "two-contracts";

const ONE_SIDE: &str = "one-side";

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
        let read = || {
            let counted = (
                record.counts(prefill_row),
                rows.map(|row| record.counts(row)),
            );
            (record.on_file(), counted)
        };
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
                    let counted = [own[0].load(), own[1].load()];
                    assert!(
                        matches!(counted, [1, 0] | [0, 1]),
                        "one decode: {counted:?}"
                    );
                    let first = counted[1];
                    // Only the gateway sees the veto. The controller still lists this decode
                    // first and the other as its alternate.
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
        let status = send_with_controller(&app, one_chat(&router)).await;
        assert_eq!(status, StatusCode::OK);

        stop.send(()).expect("the controller still serves");
    };
    let (served, ()) = tokio::join!(served, gateway);
    served.expect("the controller stops clean");
}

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
        let inputs = PlacementInputs {
            rid_key: Some("session-7"),
            rid: Some("session-7"),
            ..PlacementInputs::default()
        };
        // Join the waits so both frames can leave before either answer is read.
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
        let inputs = PlacementInputs {
            rid_key: Some("session-7"),
            rid: Some("session-7"),
            ..PlacementInputs::default()
        };
        // Join the selections so the second ask can leave while the first waits.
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

#[tokio::test]
async fn a_chat_asked_of_a_controller_is_issued_one_session_id_at_both_halves() {
    let presets = PolicySpec::pair_presets("round_robin", "round_robin");
    let mut document = presets.expect("the pair presets");
    document.view.headers = vec!["x-talk".to_owned()];
    let rule = json!({"sticky_header": "x-talk", "issue_session_id": true});
    let rule = serde_json::from_value(rule).expect("a rule");
    document.sessions.insert("sticky".to_owned(), rule);
    document.bindings[0].sessions = Some("sticky".to_owned());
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

        let sent = || {
            let chats = |sent: &Arc<std::sync::Mutex<Vec<(String, Value)>>>| {
                let sent = sent.lock().expect("the stub's record");
                let chat = |(path, _): &&(String, Value)| path == ChatCompletionRequest::ROUTE;
                sent.iter().filter(chat).count()
            };
            [chats(&decodes[0]), chats(&decodes[1])]
        };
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

/// Push validation must match startup. The request ID layer overwrites `x-request-id`
/// on every response, so session IDs need a different header.
#[tokio::test]
async fn a_pushed_rule_whose_issued_id_comes_back_under_x_request_id_is_refused() {
    let presets = PolicySpec::pair_presets("round_robin", "round_robin");
    let mut document = presets.expect("the pair presets");
    document.view.headers = vec!["x-request-id".to_owned()];
    let rule = json!({"sticky_header": "x-request-id", "issue_session_id": true});
    let rule = serde_json::from_value(rule).expect("a rule");
    document.sessions.insert("sticky".to_owned(), rule);
    document.bindings[0].sessions = Some("sticky".to_owned());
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
        let refusal = "sessions.sticky.issue_session_id: issuing a session id under `x-request-id` (this gateway states its own id of each request there, over the issued one: name another header ahead of it) is not in this build";
        assert_eq!(words, refusal);
        let engine = app.policy_registry.engine().expect("the engine runs");
        assert!(!engine.issues_session_ids(), "the spec it started with");
        stop.send(()).expect("the controller still serves");
    };
    let (served, ()) = tokio::join!(served, gateway);
    served.expect("the controller stops clean");
}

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

/// The limit counts only prefill sends, so the next turn proves only the prefill release.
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
        let at_its_workers = || async {
            let both = async {
                prefill.reached.notified().await;
                decode.reached.notified().await;
            };
            let both = tokio::time::timeout(WITHIN, both).await;
            both.expect("a chat at both of its workers");
        };
        let dispatched = dispatched_whole(2);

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

        // Port zero gives the second gateway a distinct name.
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

        // End the first gateway's streams without reporting completion. Within the grace
        // period the replacement sends `Hello` under the same name with no leases.
        end.send_replace(true);
        let again = keeper_under(address, name).await;

        tokio::select! {
            biased;
            () = at_its_workers() => {}
            status = &mut held => panic!("the workers hold these answers too: {status}"),
        }
        let later = leases_the_controller_holds(control, "the later pair", &dispatched).await;
        assert_ne!(later, left, "the pair of the process before is gone");

        for worker in [&prefill, &decode] {
            worker.answers.notify_one();
            worker.answers.notify_one();
        }
        let both = async { (running.await, held.await) };
        let answered = tokio::time::timeout(WITHIN, both).await;
        let answered = answered.expect("the workers' answers");
        assert_eq!(answered, (StatusCode::OK, StatusCode::OK));
        assert_eq!(placed_without_controller(&before, &[]), 0);
        assert_eq!(placed_without_controller(&other, &[]), 0);
        again.stop().await;
        stop.send(()).expect("the controller still serves");
    };
    let (served, ()) = tokio::join!(served, gateways);
    served.expect("the controller stops clean");
}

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
        let (app, router) = gateway_following(address).await;
        let (_, took, refused) = answer_at(control).await;
        assert!(took, "the gateway takes the pushed spec: {refused}");

        // A spec acknowledgement does not say when the controller can place the pair.
        tokio::time::timeout(WITHIN, async {
            while controllers_pair(&router).await.is_none() {
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("the controller can place the stream's pair");
        let read = send_with_controller(&app, chat_stream(&router, MODEL, None)).await;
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

async fn controller_held(admin: SocketAddr) -> u64 {
    let client = crate::server::http_client_builder()
        .no_proxy()
        .build()
        .expect("a client");
    let page = client
        .get(format!("http://{admin}/metrics"))
        .send()
        .await
        .expect("the admin listener answers")
        .text()
        .await
        .expect("the page's text");
    page.lines()
        .filter_map(|row| {
            let rest = row.strip_prefix("smg_policy_admission_held{")?;
            let (_, count) = rest.rsplit_once(' ')?;
            count.parse::<u64>().ok()
        })
        .sum()
}

async fn wait_controller_held(admin: SocketAddr, expected: u64) {
    let waited = tokio::time::timeout(WITHIN, async {
        while controller_held(admin).await < expected {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    })
    .await;
    assert!(
        waited.is_ok(),
        "timed out waiting for controller held >= {expected}; saw {}",
        controller_held(admin).await
    );
}

async fn controller_pair_ready(
    app: &AppContext,
    router: &PDRouter,
    control: SocketAddr,
    store: &Arc<MemoryStore>,
    pushed: smg_grand_central::document::Digest,
) {
    let (_, took, refused) = answer_at(control).await;
    assert!(took, "the gateway takes the pushed spec: {refused}");
    let engine = app.policy_registry.engine().expect("the engine runs");
    until("the pushed spec in force", || {
        engine.spec().digest() == Some(pushed)
    })
    .await;
    let gw = gateway_at(control).await;
    tokio::time::timeout(WITHIN, async {
        while controllers_pair(router).await.is_none() {
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("the controller can place the pair");
    until("probe lease released", || store.live(gw) == 0).await;
}

#[tokio::test]
async fn controller_http_pair_smallest_first_orders_plain_text_and_routing_tokens() {
    use super::holds::{smallest_first_pair_spec, tagged_prompt, GatedChats};

    let spec: PolicySpec = serde_json::from_str(smallest_first_pair_spec()).expect("a spec");
    let pushed = spec.digest().expect("the spec's digest");

    for (label, via_header) in [("plain-text", false), ("routing-tokens-header", true)] {
        let (controller, [address, control], _file) = controller_holding(&spec).await;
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
            let decode = GatedChats::start(DECODED).await;
            let (ahead_reached, ahead_release) = decode.hold("ahead");
            tell_worker(&holder, &store, &prefill, Role::Prefill);
            tell_worker(&holder, &store, &decode.url, Role::Decode);
            let (app, router) = gateway_following(address).await;
            controller_pair_ready(&app, &router, control, &store, pushed).await;

            let (p_ahead, h_ahead) = tagged_prompt("ahead", 4, via_header);
            let fut_ahead = chat_saying(&router, "test-tenant", h_ahead.as_ref(), MODEL, &p_ahead);
            tokio::pin!(fut_ahead);
            tokio::select! {
                biased;
                waited = tokio::time::timeout(WITHIN, ahead_reached.notified()) => {
                    waited.expect("ahead reached decode");
                }
                res = &mut fut_ahead => panic!("ahead finished early: {}", res.status()),
            }

            let (p_large, h_large) = tagged_prompt("large", 32, via_header);
            let fut_large = chat_saying(&router, "test-tenant", h_large.as_ref(), MODEL, &p_large);
            tokio::pin!(fut_large);
            tokio::select! {
                biased;
                () = wait_controller_held(admin, 1) => {}
                res = &mut fut_ahead => panic!("ahead finished early: {}", res.status()),
                res = &mut fut_large => panic!("large finished before release: {}", res.status()),
            }

            let (p_small, h_small) = tagged_prompt("small", 4, via_header);
            let fut_small = chat_saying(&router, "test-tenant", h_small.as_ref(), MODEL, &p_small);
            tokio::pin!(fut_small);
            tokio::select! {
                biased;
                () = wait_controller_held(admin, 2) => {}
                res = &mut fut_ahead => panic!("ahead finished early: {}", res.status()),
                res = &mut fut_large => panic!("large finished early: {}", res.status()),
                res = &mut fut_small => panic!("small finished early: {}", res.status()),
            }

            ahead_release.notify_one();
            let (r_ahead, r_large, r_small) = tokio::join!(fut_ahead, fut_large, fut_small);
            for res in [r_ahead, r_large, r_small] {
                assert_eq!(res.status(), StatusCode::OK, "{label}");
            }
            assert_eq!(placed_without_controller(&app, &[]), 0, "{label}");
            assert_eq!(
                decode.seen(),
                vec!["ahead", "small", "large"],
                "controller smallest-first must dispatch small before large ({label})"
            );
            stop.send(()).expect("the controller still serves");
        };
        let (served, ()) = tokio::join!(served, gateway);
        served.expect("the controller stops clean");
    }
}

#[tokio::test]
async fn controller_http_pair_first_fit_and_best_fit_order_plain_text_and_routing_tokens() {
    use super::holds::{fit_pair_spec, tagged_prompt, GatedChats};

    for (label, via_header) in [("plain-text", false), ("routing-tokens-header", true)] {
        let spec: PolicySpec = serde_json::from_str(&fit_pair_spec("first-fit")).expect("a spec");
        let pushed = spec.digest().expect("the spec's digest");
        let (controller, [address, control], _file) = controller_holding(&spec).await;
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
            let decode = GatedChats::start(DECODED).await;
            let (stays_reached, stays_release) = decode.hold("stays");
            let (leaves_reached, leaves_release) = decode.hold("leaves");
            tell_worker(&holder, &store, &prefill, Role::Prefill);
            tell_worker(&holder, &store, &decode.url, Role::Decode);
            let (app, router) = gateway_following(address).await;
            controller_pair_ready(&app, &router, control, &store, pushed).await;

            let (p_s, h_s) = tagged_prompt("stays", 5, via_header);
            let fut_stays = chat_saying(&router, "test-tenant", h_s.as_ref(), MODEL, &p_s);
            tokio::pin!(fut_stays);
            tokio::select! {
                biased;
                waited = tokio::time::timeout(WITHIN, stays_reached.notified()) => {
                    waited.expect("stays reached decode");
                }
                res = &mut fut_stays => panic!("stays finished early: {}", res.status()),
            }

            let (p_l, h_l) = tagged_prompt("leaves", 5, via_header);
            let fut_leaves = chat_saying(&router, "test-tenant", h_l.as_ref(), MODEL, &p_l);
            tokio::pin!(fut_leaves);
            tokio::select! {
                biased;
                waited = tokio::time::timeout(WITHIN, leaves_reached.notified()) => {
                    waited.expect("leaves reached decode");
                }
                res = &mut fut_stays => panic!("stays finished early: {}", res.status()),
                res = &mut fut_leaves => panic!("leaves finished early: {}", res.status()),
            }

            let (p_big, h_big) = tagged_prompt("too_big", 8, via_header);
            let fut_big = chat_saying(&router, "test-tenant", h_big.as_ref(), MODEL, &p_big);
            tokio::pin!(fut_big);
            tokio::select! {
                biased;
                () = wait_controller_held(admin, 1) => {}
                res = &mut fut_stays => panic!("stays finished early: {}", res.status()),
                res = &mut fut_leaves => panic!("leaves finished early: {}", res.status()),
                res = &mut fut_big => panic!("too_big finished early: {}", res.status()),
            }

            let (p_fits, h_fits) = tagged_prompt("fits", 4, via_header);
            let fut_fits = chat_saying(&router, "test-tenant", h_fits.as_ref(), MODEL, &p_fits);
            tokio::pin!(fut_fits);
            tokio::select! {
                biased;
                () = wait_controller_held(admin, 2) => {}
                res = &mut fut_stays => panic!("stays finished early: {}", res.status()),
                res = &mut fut_leaves => panic!("leaves finished early: {}", res.status()),
                res = &mut fut_big => panic!("too_big finished early: {}", res.status()),
                res = &mut fut_fits => panic!("fits finished early: {}", res.status()),
            }

            leaves_release.notify_one();
            let (mut r_leaves, mut r_fits, mut r_big) = (None, None, None);
            while r_leaves.is_none() || r_fits.is_none() {
                tokio::select! {
                    res = &mut fut_leaves, if r_leaves.is_none() => r_leaves = Some(res),
                    res = &mut fut_fits, if r_fits.is_none() => r_fits = Some(res),
                    res = &mut fut_big, if r_big.is_none() => r_big = Some(res),
                    res = &mut fut_stays => panic!("stays finished early: {}", res.status()),
                }
            }
            stays_release.notify_one();
            let r_stays = fut_stays.await;
            let r_big = match r_big {
                Some(res) => res,
                None => fut_big.await,
            };
            for res in [
                r_stays,
                r_leaves.expect("leaves"),
                r_fits.expect("fits"),
                r_big,
            ] {
                assert_eq!(res.status(), StatusCode::OK, "{label}");
            }
            assert_eq!(placed_without_controller(&app, &[]), 0, "{label}");
            assert_eq!(
                decode.seen(),
                vec!["stays", "leaves", "fits", "too_big"],
                "controller first-fit must admit fits before oversized too_big ({label})"
            );
            stop.send(()).expect("the controller still serves");
        };
        let (served, ()) = tokio::join!(served, gateway);
        served.expect("the controller stops clean");
    }

    for (label, via_header) in [("plain-text", false), ("routing-tokens-header", true)] {
        let spec: PolicySpec = serde_json::from_str(&fit_pair_spec("best-fit")).expect("a spec");
        let pushed = spec.digest().expect("the spec's digest");
        let (controller, [address, control], _file) = controller_holding(&spec).await;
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
            let decode = GatedChats::start(DECODED).await;
            let (stays_reached, stays_release) = decode.hold("stays");
            let (leaves_reached, leaves_release) = decode.hold("leaves");
            tell_worker(&holder, &store, &prefill, Role::Prefill);
            tell_worker(&holder, &store, &decode.url, Role::Decode);
            let (app, router) = gateway_following(address).await;
            controller_pair_ready(&app, &router, control, &store, pushed).await;

            let (p_s, h_s) = tagged_prompt("stays", 5, via_header);
            let fut_stays = chat_saying(&router, "test-tenant", h_s.as_ref(), MODEL, &p_s);
            tokio::pin!(fut_stays);
            tokio::select! {
                biased;
                waited = tokio::time::timeout(WITHIN, stays_reached.notified()) => {
                    waited.expect("stays reached decode");
                }
                res = &mut fut_stays => panic!("stays finished early: {}", res.status()),
            }

            let (p_l, h_l) = tagged_prompt("leaves", 5, via_header);
            let fut_leaves = chat_saying(&router, "test-tenant", h_l.as_ref(), MODEL, &p_l);
            tokio::pin!(fut_leaves);
            tokio::select! {
                biased;
                waited = tokio::time::timeout(WITHIN, leaves_reached.notified()) => {
                    waited.expect("leaves reached decode");
                }
                res = &mut fut_stays => panic!("stays finished early: {}", res.status()),
                res = &mut fut_leaves => panic!("leaves finished early: {}", res.status()),
            }

            let (p_small, h_small) = tagged_prompt("small", 2, via_header);
            let fut_small = chat_saying(&router, "test-tenant", h_small.as_ref(), MODEL, &p_small);
            tokio::pin!(fut_small);
            tokio::select! {
                biased;
                () = wait_controller_held(admin, 1) => {}
                res = &mut fut_stays => panic!("stays finished early: {}", res.status()),
                res = &mut fut_leaves => panic!("leaves finished early: {}", res.status()),
                res = &mut fut_small => panic!("small finished early: {}", res.status()),
            }

            let (p_snug, h_snug) = tagged_prompt("snug", 5, via_header);
            let fut_snug = chat_saying(&router, "test-tenant", h_snug.as_ref(), MODEL, &p_snug);
            tokio::pin!(fut_snug);
            tokio::select! {
                biased;
                () = wait_controller_held(admin, 2) => {}
                res = &mut fut_stays => panic!("stays finished early: {}", res.status()),
                res = &mut fut_leaves => panic!("leaves finished early: {}", res.status()),
                res = &mut fut_small => panic!("small finished early: {}", res.status()),
                res = &mut fut_snug => panic!("snug finished early: {}", res.status()),
            }

            leaves_release.notify_one();
            let (mut r_leaves, mut r_snug, mut r_small) = (None, None, None);
            while r_leaves.is_none() || r_snug.is_none() || r_small.is_none() {
                tokio::select! {
                    res = &mut fut_leaves, if r_leaves.is_none() => r_leaves = Some(res),
                    res = &mut fut_snug, if r_snug.is_none() => r_snug = Some(res),
                    res = &mut fut_small, if r_small.is_none() => r_small = Some(res),
                    res = &mut fut_stays => panic!("stays finished early: {}", res.status()),
                }
            }
            stays_release.notify_one();
            let r_stays = fut_stays.await;
            for res in [
                r_stays,
                r_leaves.expect("leaves"),
                r_snug.expect("snug"),
                r_small.expect("small"),
            ] {
                assert_eq!(res.status(), StatusCode::OK, "{label}");
            }
            assert_eq!(placed_without_controller(&app, &[]), 0, "{label}");
            assert_eq!(
                decode.seen(),
                vec!["stays", "leaves", "snug", "small"],
                "controller best-fit must admit snug before small ({label})"
            );
            stop.send(()).expect("the controller still serves");
        };
        let (served, ()) = tokio::join!(served, gateway);
        served.expect("the controller stops clean");
    }
}

#[tokio::test]
async fn controller_http_pair_sent_tokens_holds_on_prefill_and_decode() {
    use super::holds::{tagged_prompt, GatedChats};

    for role in ["prefill", "decode"] {
        let spec_json = format!(
            r#"{{"apiVersion":"smg.policy/v1","generation":1,
                "plans":{{"pd-pair":{{"pairing":"lenient","decode":"with-prefill"}}}},
                "profiles":{{"p":{{"filter":["healthy"],"pick":"round-robin","sent_report_delay_ms":600000}}}},
                "admissions":{{"gate":{{"load_limits":{{"{role}":[{{"limit":60,"metrics":[{{"name":"sent.tokens"}}]}}]}},
                    "scheduler":{{"mode":"enforce","retry_after_s":{{"min":1,"max":5}},
                        "queues":[{{"size":4,"timeout_ms":60000}}]}}}}}},
                "bindings":[{{"match":{{"model":"*"}},"plan":"pd-pair","profile":{{"prefill":"p","decode":"p"}},"admission":"gate"}}]}}"#
        );
        let spec: PolicySpec = serde_json::from_str(&spec_json).expect("spec");
        let pushed = spec.digest().expect("the spec's digest");
        let (controller, [address, control], _file) = controller_holding(&spec).await;
        let admin = controller.addresses().admin;
        let mut readiness = controller.readiness();
        let (store, holder) = (controller.store(), controller.workers());
        let (stop, stopped) = oneshot::channel::<()>();
        let served = controller.serve(async {
            let _ = stopped.await;
        });

        let gateway = async {
            assert_eq!(readiness.wait_for(State::Leader).await, Some(State::Leader));
            let prefill = GatedChats::start("{}").await;
            let decode = GatedChats::start(DECODED).await;
            let gated = if role == "prefill" { &prefill } else { &decode };
            let (first_reached, first_release) = gated.hold("first");
            tell_worker(&holder, &store, &prefill.url, Role::Prefill);
            tell_worker(&holder, &store, &decode.url, Role::Decode);
            let (app, router) = gateway_following(address).await;
            controller_pair_ready(&app, &router, control, &store, pushed).await;

            let (p1, _) = tagged_prompt("first", 65, false);
            let fut1 = chat_saying(&router, "test-tenant", None, MODEL, &p1);
            tokio::pin!(fut1);
            tokio::select! {
                biased;
                waited = tokio::time::timeout(WITHIN, first_reached.notified()) => {
                    waited.expect("first reached gated worker");
                }
                res = &mut fut1 => panic!("first finished early: {}", res.status()),
            }

            let (p2, _) = tagged_prompt("second", 65, false);
            let fut2 = chat_saying(&router, "test-tenant", None, MODEL, &p2);
            tokio::pin!(fut2);
            let held = tokio::select! {
                biased;
                () = tokio::time::sleep(Duration::from_millis(200)) => true,
                res = &mut fut1 => panic!("first finished early: {}", res.status()),
                res = &mut fut2 => panic!(
                    "second must be held under controller sent.tokens on {role}, got {}",
                    res.status()
                ),
            };
            assert!(held);
            assert_eq!(controller_held(admin).await, 1, "role={role}");
            assert_eq!(gated.seen(), vec!["first"], "role={role}");

            first_release.notify_one();
            let (r1, r2) = tokio::join!(fut1, fut2);
            assert_eq!(r1.status(), StatusCode::OK, "role={role}");
            assert_eq!(r2.status(), StatusCode::OK, "role={role}");
            assert_eq!(placed_without_controller(&app, &[]), 0, "role={role}");
            assert_eq!(gated.seen(), vec!["first", "second"], "role={role}");
            stop.send(()).expect("the controller still serves");
        };
        let (served, ()) = tokio::join!(served, gateway);
        served.expect("the controller stops clean");
    }
}

#[tokio::test]
async fn controller_http_pair_prefix_affinity_hash_index_honors_routing_tokens() {
    use super::holds::{hash_prefix_affinity_pair_spec, tagged_prompt};

    let spec: PolicySpec = serde_json::from_str(hash_prefix_affinity_pair_spec()).expect("spec");
    let pushed = spec.digest().expect("the spec's digest");
    let (controller, [address, control], _file) = controller_holding(&spec).await;
    let mut readiness = controller.readiness();
    let (store, holder) = (controller.store(), controller.workers());
    let (stop, stopped) = oneshot::channel::<()>();
    let served = controller.serve(async {
        let _ = stopped.await;
    });

    let gateway = async {
        assert_eq!(readiness.wait_for(State::Leader).await, Some(State::Leader));
        let (p1_url, p1_seen) = spawn_recording_stub("{}").await;
        let (p2_url, p2_seen) = spawn_recording_stub("{}").await;
        let (d1_url, _) = spawn_recording_stub(DECODED).await;
        let p1_id = tell(&holder, &store, facts(&p1_url, Role::Prefill));
        let p2_id = tell(&holder, &store, facts(&p2_url, Role::Prefill));
        tell_worker(&holder, &store, &d1_url, Role::Decode);
        let (app, router) = gateway_following(address).await;
        controller_pair_ready(&app, &router, control, &store, pushed).await;

        let p1_obj = holder.object(p1_id).expect("p1 object");
        let p2_obj = holder.object(p2_id).expect("p2 object");
        let p1 = holder.registry().get(&p1_obj).expect("p1 worker");
        let p2 = holder.registry().get(&p2_obj).expect("p2 worker");
        let seen = |stub: &std::sync::Mutex<Vec<(String, Value)>>| {
            stub.lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .iter()
                .filter(|(path, _)| path == ChatCompletionRequest::ROUTE)
                .count()
        };

        p2.increment_load();
        p2.increment_load();
        let (prompt, headers) = tagged_prompt("prefix", 16, true);
        let first = chat_saying(&router, "test-tenant", headers.as_ref(), MODEL, &prompt).await;
        assert_eq!(first.status(), StatusCode::OK);
        assert_eq!((seen(&p1_seen), seen(&p2_seen)), (1, 0));

        p2.decrement_load();
        p2.decrement_load();
        p1.increment_load();
        p1.increment_load();

        let mut other = HeaderMap::new();
        other.insert(
            "x-smg-routing-tokens",
            HeaderValue::from_static(
                "101,102,103,104,105,106,107,108,109,110,111,112,113,114,115,116",
            ),
        );
        let miss = chat_saying(&router, "test-tenant", Some(&other), MODEL, "other:hi").await;
        assert_eq!(miss.status(), StatusCode::OK);
        assert_eq!((seen(&p1_seen), seen(&p2_seen)), (1, 1));

        for _ in 0..4 {
            let repeat =
                chat_saying(&router, "test-tenant", headers.as_ref(), MODEL, &prompt).await;
            assert_eq!(repeat.status(), StatusCode::OK);
        }
        assert_eq!(placed_without_controller(&app, &[]), 0);
        assert_eq!(
            (seen(&p1_seen), seen(&p2_seen)),
            (5, 1),
            "controller hash-indexed prefix-affinity must route repeated x-smg-routing-tokens to p1"
        );
        stop.send(()).expect("the controller still serves");
    };
    let (served, ()) = tokio::join!(served, gateway);
    served.expect("the controller stops clean");
}
