#![cfg(any(target_os = "linux", target_os = "macos"))]

use std::{collections::BTreeSet, net::SocketAddr};

use axum::http::StatusCode;
use openai_protocol::{
    common::CachePartition,
    worker::{RuntimeType, WorkerStatus},
};
use smg_grand_central::{
    document::{DecodePick, Digest, PlanName, PolicySpec, ProfileNames},
    engine::{Role, WireModes, WorkerId},
    service::controller::{Controller, Scope, State},
    store::{MemoryStore, Registrant},
    worker_host::{self, Members, Objects},
};
use tokio::sync::oneshot;

use super::{
    tests::{
        dispatch_ctx, ec_registry, grpc_wire, image_intermediate, prepared_ctx_of, retained_plan,
        windowed_worker_on,
    },
    *,
};
use crate::{
    app_context::{
        worker_follower_tests::{
            after_answer_wait, controller_config, controller_shutdown, counted_in,
            each_side_is_shadowed, gateway_no_controller_answers, hold_controller,
            placed_without_controller, proven_from_its_first_lead, shadowed_pair, shadows_in,
            side_shadows_in, tell_over, until_one_waits, Refusal, ANSWER_WAIT_MS, SIDES,
        },
        AppContext,
    },
    config::{RouterConfig, RoutingMode},
    middleware::TenantRequestMeta,
    routers::{
        common::{
            place_request::{
                callers::{asking as headers_asking, OWN_TENANT},
                PROFILE_HEADER,
            },
            placement::{
                hold::{holding_spec, holding_spec_by},
                HOLD_TIMEOUT_CODE, NO_PLAN_BOUND_CODE,
            },
            prefill_load::PrefillLoadGuard,
            snapshot::test_support::grpc_worker,
        },
        grpc::{
            backend_client::{get_backend_client, BasicWorkerBuilder},
            common::stages::encode::test_capability,
            context::LoadGuards,
        },
    },
    server::http_client_builder,
    tenant::TenantKey,
};

mod canary_by_request;
mod count_only_by_tenant;
mod pair_decodes;
mod put_out;
mod route_rules;
mod tenant_band;
mod ticket_order;
mod unproven_list;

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

struct Served {
    address: SocketAddr,
    admin: SocketAddr,
    store: Arc<MemoryStore>,
    holder: Arc<Objects<Members>>,
    its_thread: tokio::runtime::Handle,
    stop: oneshot::Sender<()>,
    serving: std::thread::JoinHandle<()>,
    _spec: tempfile::NamedTempFile,
}

async fn served() -> Served {
    let document =
        PolicySpec::epd_presets("round_robin", "consistent_hashing", "consistent_hashing");
    served_under(document.expect("the encode presets")).await
}

async fn served_proven() -> Served {
    let document =
        PolicySpec::epd_presets("round_robin", "consistent_hashing", "consistent_hashing");
    let document = document.expect("the encode presets");
    served_behind(document, proven_from_its_first_lead).await
}

fn picking_the_decode_later() -> PolicySpec {
    let document = PolicySpec::epd_presets("round_robin", "round_robin", "round_robin");
    let mut document = document.expect("the encode presets");
    document.plans.pd_pair.decode = DecodePick::AfterPrefill;
    document
}

async fn served_under(document: PolicySpec) -> Served {
    served_behind(document, |_| {}).await
}

async fn served_behind(document: PolicySpec, ahead: fn(&Controller)) -> Served {
    // The file's reader takes JSON as it takes YAML.
    let written = serde_json::to_vec(&document).expect("the spec's text");
    let spec = tempfile::NamedTempFile::new().expect("a spec file");
    std::fs::write(spec.path(), written).expect("the spec is written");
    let path = spec.path().to_owned();
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("the controller's runtime");
    let its_thread = runtime.handle().clone();
    let (bound, told) = oneshot::channel();
    let (stop, stopped) = oneshot::channel::<()>();
    let serving = std::thread::spawn(move || {
        runtime.block_on(async {
            let mut controller = Controller::bind(controller_config())
                .await
                .expect("the controller binds");
            ahead(&controller);
            controller
                .identity_as_told("gateway")
                .expect("a listener of the configuration");
            controller
                .spec_file(path)
                .await
                .expect("the controller takes the file's spec");
            let addresses = controller.addresses();
            let address = addresses.of(Scope::Gateway);
            let address = address.expect("the gateway scope is mounted");
            let parts = (
                (address, addresses.admin),
                controller.readiness(),
                controller.store(),
                controller.workers(),
            );
            assert!(
                bound.send(parts).is_ok(),
                "the case waits for the controller"
            );
            let served = controller.serve(controller_shutdown(stopped));
            served.await.expect("the controller stops clean");
        });
    });
    let (listeners, mut readiness, store, holder) = told.await.expect("the controller is bound");
    let (address, admin) = listeners;
    assert_eq!(readiness.wait_for(State::Leader).await, Some(State::Leader));
    Served {
        address,
        admin,
        store,
        holder,
        its_thread,
        stop,
        serving,
        _spec: spec,
    }
}

impl Served {
    fn tell(&self, worker: &dyn Worker) -> WorkerId {
        self.tell_numbered(worker, 0)
    }

    fn tell_numbered(&self, worker: &dyn Worker, runtime: u32) -> WorkerId {
        let mut stated = worker_host::facts(worker, None);
        stated.demand_facts.runtime = runtime;
        stated.incarnation = 1;
        stated.encode = encode_offer(worker);
        let told = self.holder.upsert(&self.store, stated, Registrant::Control);
        let id = told.expect("the controller's store takes the row").id();
        let revision = self.holder.read_row(id).expect("the row stands").revision;
        self.holder.connect_row(&self.store, id, revision);
        id
    }

    fn counted_on(&self, row: WorkerId) -> usize {
        let object = self.holder.object(row);
        let object = object.expect("the controller holds the row's object");
        let worker = self.holder.registry().get(&object);
        worker.expect("the object stands").load()
    }

    async fn page(&self) -> String {
        let client = http_client_builder().no_proxy().build();
        let page = client
            .expect("a client")
            .get(format!("http://{}/metrics", self.admin));
        let page = page.send().await.expect("the admin listener answers");
        page.text().await.expect("the page's text")
    }

    async fn judged(&self) -> u64 {
        let family = "smg_policy_admission_requests_total{";
        counted_in(&self.page().await, family, &[])
    }

    async fn stopped(self) {
        let Self { stop, serving, .. } = self;
        stop.send(()).expect("the controller still serves");
        let joined = tokio::task::spawn_blocking(move || serving.join());
        let ended = joined.await.expect("the join is waited for");
        ended.expect("the controller's thread ends");
    }
}

#[test]
fn the_policy_crates_reading_states_the_end_this_stage_reads_of_a_worker() {
    use RuntimeType::{External, Generic, Mlx, Sglang, TokenSpeed, Trtllm, Unspecified, Vllm};
    let runtimes = [
        Vllm,
        Sglang,
        TokenSpeed,
        Trtllm,
        Mlx,
        Generic,
        External,
        Unspecified,
    ];
    let transfers = ("supports_ec_transfer", "true");
    for role in [WorkerType::Encode, WorkerType::Prefill] {
        let capability = serde_json::to_value(test_capability(role, 2));
        let capability = capability.expect("the capability as JSON").to_string();
        let prepared = ("sglang_prepared", capability.as_str());
        let labelled: [&[(&str, &str)]; 5] = [
            &[],
            &[transfers, ("ec_role", "ec_producer"), ("ec_connector", "c")],
            &[transfers, ("ec_role", "ec_both"), ("ec_connector", " c ")],
            &[("ec_role", "ec_consumer"), ("ec_connector", " ")],
            &[prepared, ("mm_processor", "smg")],
        ];
        for runtime in runtimes {
            for said in labelled {
                let built = BasicWorkerBuilder::new("grpc://127.0.0.1:9990")
                    .worker_type(role)
                    .runtime_type(runtime)
                    .connection_mode(ConnectionMode::Grpc);
                let labels = said.iter().copied();
                let built = labels.fold(built, |built, (name, value)| built.label(name, value));
                let worker = built.build();
                let found = worker_host::facts(&worker, None).encode;
                let read = encode_offer(&worker).normalized();
                assert_eq!(found, read, "{runtime:?} {role:?} under {said:?}");
            }
        }
    }
}

fn fit(port: u16, role: WorkerType) -> Arc<dyn Worker> {
    let built = ec_registry(MODEL, &[(port, role, "ECCPUConnector")]);
    built.get_all().pop().expect("the one worker")
}

fn fleet(port: u16) -> [Arc<dyn Worker>; 3] {
    [
        fit(port, WorkerType::Encode),
        fit(port + 1, WorkerType::Prefill),
        fit(port + 2, WorkerType::Decode),
    ]
}

fn encode_config(address: Option<SocketAddr>) -> RouterConfig {
    RouterConfig {
        mode: RoutingMode::EncodePrefillDecode {
            encode_urls: Vec::new(),
            prefill_urls: Vec::new(),
            decode_urls: Vec::new(),
            encode_policy: None,
            prefill_policy: None,
            decode_policy: None,
        },
        connection_mode: ConnectionMode::Grpc,
        grand_central: true,
        grand_central_address: address.map(|address| address.to_string()),
        grand_central_answer_wait_ms: ANSWER_WAIT_MS,
        ..RouterConfig::default()
    }
}

async fn encode_gateway(address: Option<SocketAddr>) -> (Arc<AppContext>, WorkerSelectionStage) {
    encode_gateway_of(encode_config(address)).await
}

async fn encode_gateway_of(config: RouterConfig) -> (Arc<AppContext>, WorkerSelectionStage) {
    let app = AppContext::from_config(config, 60, None, None)
        .await
        .expect("the gateway starts");
    let app = Arc::new(app);
    let stage = WorkerSelectionStage::new(
        Arc::clone(&app.worker_registry),
        Arc::clone(&app.policy_registry),
        WorkerSelectionMode::EncodePrefillDecode,
        app.prefill_admission.clone(),
    );
    (app, stage)
}

fn hold_here(app: &AppContext, worker: Arc<dyn Worker>) {
    let held = app.worker_registry.register(worker);
    held.expect("the gateway's registry takes the worker");
}

async fn following(app: &AppContext, workers: usize) {
    joined(app, workers).await;
    let engine = app.policy_registry.engine();
    let engine = engine.expect("the gateway's own engine");
    until("the controller's spec in force", || {
        engine.spec().names_target()
    })
    .await;
}

async fn following_later(app: &AppContext, workers: usize) {
    joined(app, workers).await;
    let engine = app.policy_registry.engine();
    let engine = engine.expect("the gateway's own engine");
    let later = || engine.spec().decode_pick() == DecodePick::AfterPrefill;
    until("the controller's spec in force", later).await;
}

async fn joined(app: &AppContext, workers: usize) {
    let held = || {
        let held = app.worker_registry.get_all();
        held.len() == workers && held.iter().all(|worker| worker.is_healthy())
    };
    until("the workers the gateway holds", held).await;
    until("the session with the controller", || stands(app)).await;
}

/// A request moves only to a decode whose client the gateway holds, and a client needs a peer that
/// takes its connection.
#[expect(
    clippy::disallowed_methods,
    reason = "test listener task; it ends with the test's runtime"
)]
async fn heard_decode() -> Arc<dyn Worker> {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await;
    let listener = listener.expect("a loopback listener");
    let port = listener
        .local_addr()
        .expect("the listener's address")
        .port();
    tokio::spawn(async move {
        let mut held = Vec::new();
        while let Ok((socket, _)) = listener.accept().await {
            held.push(socket);
        }
    });
    fit(port, WorkerType::Decode)
}

fn stands(app: &AppContext) -> bool {
    let under = app.policy_registry.controller();
    under.expect("the registry's cell is set").link.stands()
}

/// What a request of one image demands of its workers, pinned to `wire` or
/// to none.
fn one_image(wire: Option<WireConstraint>) -> EpdDemands {
    EpdDemands {
        wire,
        encode: MediaDemands {
            vision: true,
            ..MediaDemands::NONE
        },
        decode_vision: false,
        image_fanout: true,
        partition: CachePartitionDemand::default(),
        context: ContextRequirements::default(),
    }
}

fn no_item() -> EpdDemands {
    EpdDemands {
        encode: MediaDemands::NONE,
        image_fanout: false,
        ..one_image(None)
    }
}

struct Selected {
    placed: (u64, u64),
    encoder: String,
    pair: (String, String),
    tells_end: bool,
    polls: u32,
}

async fn select_one(
    stage: &WorkerSelectionStage,
    demand: EpdDemands,
    headers: Option<&HeaderMap>,
) -> Result<Selected, StatusCode> {
    select(stage, &[vec![7]], demand, headers).await
}

async fn select(
    stage: &WorkerSelectionStage,
    items: &[Vec<u8>],
    demand: EpdDemands,
    headers: Option<&HeaderMap>,
) -> Result<Selected, StatusCode> {
    let selected = select_held(stage, items, demand, headers).await;
    selected.map(|(selected, (_, mut ahead))| {
        ahead.take_count().count();
        selected
    })
}

type Held = (AdmittedEpdSelection, PrefillAhead);

async fn select_held(
    stage: &WorkerSelectionStage,
    items: &[Vec<u8>],
    demand: EpdDemands,
    headers: Option<&HeaderMap>,
) -> Result<(Selected, Held), StatusCode> {
    let inputs = PlacementInputs {
        headers,
        ..PlacementInputs::default()
    };
    select_held_of(stage, inputs, items, demand).await
}

async fn select_held_of(
    stage: &WorkerSelectionStage,
    inputs: PlacementInputs<'_>,
    items: &[Vec<u8>],
    demand: EpdDemands,
) -> Result<(Selected, Held), StatusCode> {
    let pictured = || {
        let mut stated = EncodeStated::default();
        if !items.is_empty() {
            stated.media.images = 1;
        }
        stated
    };
    let admitted =
        stage.admit_encode_prefill_decode_workers(MODEL, || inputs, None, items, demand, pictured);
    let mut admitted = std::pin::pin!(admitted);
    // The stage counts where it selects, behind its wait: each poll runs
    // under the case's own recorder.
    let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
    let mut polls = 0;
    let polled = std::future::poll_fn(|context| {
        polls += 1;
        metrics::with_local_recorder(&recorder, || admitted.as_mut().poll(context))
    });
    let held: Held = polled.await.map_err(|refusal| refusal.status())?;
    let ((encoders, prefill, decode, _), _) = &held;
    let counted = recorder.handle().render();
    let prefills = counted.lines().filter(|line| {
        line.starts_with("smg_worker_selection_total{") && line.contains("worker_type=\"prefill\"")
    });
    let mut placed = (0, 0);
    for line in prefills {
        let count = line.rsplit(' ').next().and_then(|count| count.parse().ok());
        let count: u64 = count.expect("a series line ends in its count");
        if line.contains("policy=\"controller\"") {
            placed.0 += count;
        } else {
            placed.1 += count;
        }
    }
    let encoder = encoders.first().map(|item| item.worker.url().to_owned());
    let selected = Selected {
        placed,
        encoder: encoder.unwrap_or_default(),
        pair: (prefill.url().to_owned(), decode.url().to_owned()),
        tells_end: decode.tells_end(),
        polls,
    };
    Ok((selected, held))
}

async fn the_controller_places(stage: &WorkerSelectionStage) -> Selected {
    the_controller_places_held(stage).await.0
}

async fn the_controller_places_held(stage: &WorkerSelectionStage) -> (Selected, Held) {
    the_controller_places_of(stage, &[vec![7]], one_image(None), None).await
}

async fn the_controller_places_of(
    stage: &WorkerSelectionStage,
    items: &[Vec<u8>],
    demand: EpdDemands,
    headers: Option<&HeaderMap>,
) -> (Selected, Held) {
    let inputs = PlacementInputs {
        headers,
        ..PlacementInputs::default()
    };
    the_controller_places_by(stage, inputs, items, demand).await
}

async fn the_controller_places_by(
    stage: &WorkerSelectionStage,
    inputs: PlacementInputs<'_>,
    items: &[Vec<u8>],
    demand: EpdDemands,
) -> (Selected, Held) {
    let asked = async {
        loop {
            match select_held_of(stage, inputs, items, demand).await {
                Ok((selected, held)) if selected.placed.0 > 0 => break (selected, held),
                _ => tokio::time::sleep(Duration::from_millis(5)).await,
            }
        }
    };
    tokio::time::timeout(WITHIN, asked)
        .await
        .unwrap_or_else(|_| panic!("timed out waiting for a placement of the controller's"))
}

#[tokio::test]
async fn a_gateway_under_a_controller_asks_it_for_an_encode_requests_workers() {
    let served = served().await;
    let told = fleet(8950);
    for worker in &told {
        served.tell(worker.as_ref());
    }
    let (app, stage) = encode_gateway(Some(served.address)).await;
    hold_here(&app, fit(8953, WorkerType::Encode));
    following(&app, 4).await;
    let [encoder, prefill, decode] = told.map(|worker| worker.url().to_owned());
    let pair = (prefill, decode);

    for _ in 0..4 {
        let (selected, (_workers, prefill)) = the_controller_places_held(&stage).await;
        assert_eq!(selected.placed, (1, 0), "one ask, the controller's");
        assert_eq!(
            selected.encoder, encoder,
            "the encoder the controller knows"
        );
        assert_eq!(selected.pair, pair);
        assert!(
            selected.tells_end,
            "the controller's lease hears the decode"
        );
        assert!(selected.polls > 1, "the stage waited for the answer");
        let (_load, count) = prefill.sent();
        count.count();
    }
    assert_eq!(placed_without_controller(&app, &[]), 0);

    let salted = EpdDemands {
        partition: CachePartitionDemand::of(&CachePartition {
            cache_salt: Some("salt"),
            ..CachePartition::default()
        }),
        ..one_image(None)
    };
    let expected = StatusCode::BAD_REQUEST;
    let ask = || select_one(&stage, salted, None);
    route_rules::refused_once(&served, &app, "cache-partition", &expected, ask).await;

    served.stopped().await;
    until("the session's end", || !stands(&app)).await;
    let mut encoders = BTreeSet::new();
    for _ in 0..4 {
        let selected = select_one(&stage, one_image(None), None).await;
        let selected = selected.expect("the gateway's own engine places the request");
        assert_eq!(selected.placed, (0, 1));
        encoders.insert(selected.encoder);
    }
    assert_eq!(
        encoders.len(),
        2,
        "the gateway's own engine takes its turns"
    );
}

fn fleet_wire() -> WireConstraint {
    WireConstraint {
        runtime: RuntimeType::Vllm,
        connection: ConnectionMode::Grpc,
        requires_media_refs: false,
        pipeline: PipelinePin::Any,
        hints: false,
        detail: false,
    }
}

#[tokio::test]
async fn a_request_the_stage_does_not_ask_waits_for_nobody() {
    let served = served().await;
    let [encoder, prefill, decode] = fleet(8985);
    served.tell(encoder.as_ref());
    served.tell_numbered(prefill.as_ref(), 7);
    served.tell(decode.as_ref());
    let (app, stage) = encode_gateway(Some(served.address)).await;
    following(&app, 3).await;
    let asked = the_controller_places(&stage).await;
    assert!(asked.polls > 1, "an ask waits for its answer");
    let pair = (prefill.url().to_owned(), decode.url().to_owned());

    let selected = select_one(&stage, one_image(Some(fleet_wire())), None).await;
    let selected = selected.map(|one| (one.placed, one.pair == pair, one.polls));
    assert_eq!(selected, Ok(((0, 1), true, 1)), "held under two numbers");
    assert!(stands(&app), "the session stood throughout");

    served.stopped().await;
}

#[tokio::test]
async fn a_gateway_under_a_controller_asks_it_for_a_named_encode_request() {
    let served = served().await;
    let told = [
        fit(8990, WorkerType::Encode),
        fit(8991, WorkerType::Encode),
        fit(8992, WorkerType::Prefill),
        fit(8993, WorkerType::Prefill),
        fit(8994, WorkerType::Decode),
        fit(8995, WorkerType::Decode),
    ];
    for worker in &told {
        served.tell(worker.as_ref());
    }
    let generation = served
        .holder
        .registry()
        .model_generation(MODEL)
        .expect("the controller holds the model's members");
    let order = |role: Role| -> Vec<String> {
        served
            .holder
            .lent(&generation, role)
            .workers
            .iter()
            .map(|worker| worker.url().to_owned())
            .collect()
    };
    let prefills = order(Role::Prefill);
    let decodes = order(Role::Decode);
    assert_eq!((prefills.len(), decodes.len()), (2, 2));

    let (app, stage) = encode_gateway(Some(served.address)).await;
    hold_here(&app, fit(8996, WorkerType::Prefill));
    hold_here(&app, fit(8997, WorkerType::Decode));
    following(&app, 8).await;
    let asked = the_controller_places(&stage).await;
    assert!(asked.polls > 1, "an ask waits for its answer");

    let image: &[Vec<u8>] = &[vec![7]];
    for (index, number) in [(0usize, "0"), (1usize, "1")] {
        let mut naming = HeaderMap::new();
        naming.insert("x-smg-target-worker", HeaderValue::from_static(number));
        let (selected, _let_go) =
            the_controller_places_of(&stage, image, one_image(None), Some(&naming)).await;
        assert_eq!(
            selected.placed,
            (1, 0),
            "number {number}: controller placed"
        );
        assert_eq!(
            selected.pair,
            (prefills[index].clone(), decodes[index].clone()),
            "number {number}: pair matches controller list order"
        );
        assert!(
            !selected.encoder.is_empty(),
            "number {number}: encoder named"
        );
        assert!(
            selected.tells_end,
            "number {number}: controller lease active"
        );
        assert!(selected.polls > 1, "number {number}: waited for controller");
    }

    let expected = StatusCode::SERVICE_UNAVAILABLE;
    for number in ["2", "one"] {
        let mut naming = HeaderMap::new();
        naming.insert("x-smg-target-worker", HeaderValue::from_static(number));
        let ask = || async {
            let answer = select_one(&stage, one_image(None), Some(&naming)).await;
            if let Err(status) = answer {
                assert_eq!(
                    status, expected,
                    "number {number}: a target that reaches no worker sheds"
                );
            }
            answer
        };
        route_rules::refused_once(&served, &app, "target-worker", &expected, ask).await;
    }

    let first_prefill = served
        .holder
        .registry()
        .get_by_url(&prefills[0])
        .expect("controller holds first prefill");
    first_prefill.set_overloaded(true);
    let mut target_zero = HeaderMap::new();
    target_zero.insert("x-smg-target-worker", HeaderValue::from_static("0"));
    let (selected, _let_go) =
        the_controller_places_of(&stage, image, one_image(None), Some(&target_zero)).await;
    assert_eq!(
        selected.placed,
        (1, 0),
        "overloaded prefill skipped by controller"
    );
    assert_eq!(selected.pair, (prefills[1].clone(), decodes[0].clone()));
    assert!(stands(&app), "the session stood throughout");

    served.stopped().await;
}

#[tokio::test]
async fn a_gateway_under_a_controller_asks_it_for_an_encode_request_pinned_to_a_wire() {
    let served = served().await;
    let told = fleet(9110);
    for worker in &told {
        served.tell(worker.as_ref());
    }
    let (app, stage) = encode_gateway(Some(served.address)).await;
    following(&app, 3).await;
    let [encoder, prefill, decode] = told.map(|worker| worker.url().to_owned());
    let pair = (prefill, decode);

    let image: &[Vec<u8>] = &[vec![7]];
    let pinned_with_no_item = EpdDemands {
        wire: Some(fleet_wire()),
        ..no_item()
    };
    let asked = [
        (image, one_image(Some(fleet_wire())), encoder.as_str()),
        (&[][..], pinned_with_no_item, ""),
    ];
    for (items, demand, encoder) in asked {
        for _ in 0..4 {
            let (selected, _let_go) = the_controller_places_of(&stage, items, demand, None).await;
            assert_eq!(selected.placed, (1, 0), "one ask, the controller's");
            assert_eq!(selected.encoder, encoder);
            assert_eq!(selected.pair, pair);
            assert!(
                selected.tells_end,
                "the controller's lease hears the decode"
            );
            assert!(selected.polls > 1, "the stage waited for the answer");
        }
    }
    assert!(stands(&app), "the session stood throughout");

    served.stopped().await;
}

#[tokio::test]
async fn a_gateway_under_a_controller_asks_it_for_the_pair_of_a_request_with_no_item() {
    let served = served().await;
    let told = fleet(9100);
    for worker in &told {
        served.tell(worker.as_ref());
    }
    let (app, stage) = encode_gateway(Some(served.address)).await;
    following(&app, 3).await;
    let [_, prefill, decode] = told.map(|worker| worker.url().to_owned());
    let pair = (prefill, decode);

    let mut naming = HeaderMap::new();
    naming.insert("x-smg-target-worker", HeaderValue::from_static("0"));
    for headers in [None, Some(&naming)] {
        for _ in 0..4 {
            let asked = the_controller_places_of(&stage, &[], no_item(), headers);
            let (selected, _let_go) = asked.await;
            assert_eq!(selected.placed, (1, 0), "one ask, the controller's");
            assert_eq!(selected.encoder, "", "no item takes no encoder");
            assert_eq!(selected.pair, pair);
            assert!(
                selected.tells_end,
                "the controller's lease hears the decode"
            );
            assert!(selected.polls > 1, "the stage waited for the answer");
        }
    }

    let salted = EpdDemands {
        partition: CachePartitionDemand::of(&CachePartition {
            cache_salt: Some("salt"),
            ..CachePartition::default()
        }),
        ..no_item()
    };
    let expected = StatusCode::BAD_REQUEST;
    let ask = || select(&stage, &[], salted, None);
    route_rules::refused_once(&served, &app, "cache-partition", &expected, ask).await;

    served.stopped().await;
    until("the session's end", || !stands(&app)).await;
    for _ in 0..4 {
        let selected = select(&stage, &[], no_item(), None).await;
        let selected = selected.expect("the gateway's own engine places the pair");
        assert_eq!(selected.placed, (0, 1));
        assert_eq!(selected.pair, pair);
    }
}

#[tokio::test]
async fn a_gateway_under_a_controller_sends_context_windows_for_encode_requests() {
    let spec = PolicySpec::epd_presets("round_robin", "round_robin", "round_robin")
        .expect("the encode presets");
    let pushed = spec.digest().expect("the spec's digest");
    let served = served_under(spec).await;
    let ec_p = &[
        ("supports_ec_transfer", "true"),
        ("ec_role", "ec_producer"),
        ("ec_connector", "ECCPUConnector"),
    ];
    let ec_c = &[
        ("supports_ec_transfer", "true"),
        ("ec_role", "ec_consumer"),
        ("ec_connector", "ECCPUConnector"),
    ];
    for worker in [
        windowed_worker_on(
            "grpc://127.0.0.1:9190",
            MODEL,
            WorkerType::Encode,
            ec_p,
            None,
            None,
        ),
        windowed_worker_on(
            "grpc://127.0.0.1:9191",
            MODEL,
            WorkerType::Prefill,
            ec_c,
            Some("NixlConnector"),
            Some(64),
        ),
        windowed_worker_on(
            "grpc://127.0.0.1:9192",
            MODEL,
            WorkerType::Decode,
            &[],
            Some("NixlConnector"),
            Some(16),
        ),
        windowed_worker_on(
            "grpc://127.0.0.1:9193",
            MODEL,
            WorkerType::Decode,
            &[],
            Some("NixlConnector"),
            Some(64),
        ),
    ] {
        served.tell(worker.as_ref());
    }
    let (app, stage) = encode_gateway(Some(served.address)).await;
    joined(&app, 4).await;
    let engine = app
        .policy_registry
        .engine()
        .expect("the gateway's own engine");
    until("the controller's spec in force", || {
        engine.spec().digest() == Some(pushed)
    })
    .await;
    let request = |tokens, budget: Option<u32>, pictured| {
        let body = match budget {
            Some(max) => {
                serde_json::json!({"model": MODEL, "text": "Hi", "sampling_params": {"max_new_tokens": max}})
            }
            None => serde_json::json!({"model": MODEL, "text": "Hi"}),
        };
        let mut ctx = prepared_ctx_of(Arc::clone(&app.worker_registry), None, body);
        MODEL.clone_into(&mut ctx.input.model_id);
        ctx.state.preparation = Some(PreparationOutput::Generate {
            original_text: None,
            token_ids: vec![1; tokens],
        });
        if pictured {
            ctx.state.multimodal_intermediate = Some(image_intermediate(None));
        }
        ctx
    };
    for (tokens, budget, pictured) in [
        (24, None, false),
        (24, None, true),
        (4, Some(24), false),
        (4, Some(24), true),
    ] {
        for _ in 0..4 {
            let mut ctx = request(tokens, budget, pictured);
            stage.execute(&mut ctx).await.expect("wide decode fits");
            let WorkerSelection::Disaggregated { decode, .. } =
                ctx.state.workers.as_ref().expect("selected")
            else {
                panic!("expected disaggregated selection");
            };
            assert_eq!(
                decode.url(),
                "grpc://127.0.0.1:9193",
                "tokens={tokens} budget={budget:?} pictured={pictured}"
            );
            assert!(decode.tells_end(), "controller placed the pair");
        }
    }
    for (tokens, budget, pictured) in [(128, None, false), (128, None, true), (4, Some(128), true)]
    {
        let mut ctx = request(tokens, budget, pictured);
        let refusal = stage
            .execute(&mut ctx)
            .await
            .expect_err("no decode holds 128");
        assert_eq!(
            refusal.status(),
            StatusCode::BAD_REQUEST,
            "tokens={tokens} budget={budget:?} pictured={pictured}"
        );
        assert_eq!(
            error::extract_error_code_from_response(&refusal),
            "context_length_exceeded"
        );
    }
    served.stopped().await;
}

fn naming_two_decode_profiles() -> PolicySpec {
    let text = r#"{"apiVersion":"smg.policy/v1","generation":1,
        "profiles":{
            "first":{"filter":["healthy"],"pick":"passthrough"},
            "turns":{"filter":["healthy"],"pick":"round-robin"}},
        "bindings":[
            {"match":{"model":"*","prompt_tokens":{"min":1024}},"plan":"epd",
             "profile":{"encode":"first","prefill":"turns","decode":"turns"},
             "override":"allowed"},
            {"match":{"model":"*"},"plan":"epd",
             "profile":{"encode":"first","prefill":"first","decode":"first"}}]}"#;
    serde_json::from_str(text).expect("a policy spec")
}

async fn the_controller_places_sized(
    stage: &WorkerSelectionStage,
    tokens: &[u32],
    headers: Option<&HeaderMap>,
) -> Selected {
    let inputs = PlacementInputs {
        tokens: Some(tokens),
        headers,
        ..PlacementInputs::default()
    };
    let placed = the_controller_places_by(stage, inputs, &[vec![7]], one_image(None)).await;
    placed.0
}

#[tokio::test]
async fn a_controller_decodes_an_encode_request_by_its_bindings_profile_or_the_one_it_names() {
    let document = naming_two_decode_profiles();
    let pushed = document.digest().expect("the spec's digest");
    let served = served_under(document).await;
    let encoder = fit(9140, WorkerType::Encode);
    let prefill = fit(9141, WorkerType::Prefill);
    let decodes = [9142, 9143, 9144].map(|port| fit(port, WorkerType::Decode));
    served.tell(encoder.as_ref());
    served.tell(prefill.as_ref());
    for decode in &decodes {
        served.tell(decode.as_ref());
    }
    let (app, stage) = encode_gateway(Some(served.address)).await;
    joined(&app, 5).await;
    let engine = app.policy_registry.engine();
    let engine = engine.expect("the gateway's own engine");
    let held = || engine.spec().digest() == Some(pushed);
    until("the controller's spec in force", held).await;

    let long = vec![7_u32; 1024];
    let short = [7_u32; 8];
    let mut naming = HeaderMap::new();
    naming.insert(PROFILE_HEADER.clone(), HeaderValue::from_static("first"));

    let mut in_turn = BTreeSet::new();
    let turns = async {
        while in_turn.len() < decodes.len() {
            let selected = the_controller_places_sized(&stage, &long, None).await;
            assert_eq!(selected.placed, (1, 0), "one ask, the controller's");
            in_turn.insert(selected.pair.1);
        }
    };
    let turns = tokio::time::timeout(WITHIN, turns).await;
    turns.unwrap_or_else(|_| panic!("timed out waiting for a long prompt's decodes in turn"));

    let kept = [(&long[..], Some(&naming)), (&short[..], None)];
    for (tokens, headers) in kept {
        let mut decoded = BTreeSet::new();
        for _ in 0..8 {
            let selected = the_controller_places_sized(&stage, tokens, headers).await;
            assert_eq!(selected.placed, (1, 0), "one ask, the controller's");
            decoded.insert(selected.pair.1);
        }
        let row = format!("{} token ids, a name: {}", tokens.len(), headers.is_some());
        assert_eq!(decoded.len(), 1, "{row}");
    }
    assert!(stands(&app), "the session stood throughout");

    served.stopped().await;
}

fn keyed_by_size(plan: &str) -> PolicySpec {
    let (sides_long, sides_short, pinned) = if plan == "single" {
        (
            r#""profile":"ring""#.to_owned(),
            r#""profile":"turns""#.to_owned(),
            "",
        )
    } else {
        let encode = if plan == "epd" {
            r#""encode":"turns","#
        } else {
            ""
        };
        let long =
            format!(r#""plan":"{plan}","profile":{{{encode}"prefill":"turns","decode":"ring"}}"#);
        let short =
            format!(r#""plan":"{plan}","profile":{{{encode}"prefill":"turns","decode":"turns"}}"#);
        (long, short, r#","sides":["decode"]"#)
    };
    let rule = format!(r#"{{"inflight_cap":65535{pinned}}}"#);
    let text = format!(
        r#"{{"apiVersion":"smg.policy/v1","generation":1,
            "view":{{"headers":["x-talk","x-chat"],"routing_key":{{"sources":[{{"header":"x-talk"}}]}}}},
            "profiles":{{
                "turns":{{"filter":["healthy"],"pick":"round-robin"}},
                "ring":{{"filter":["healthy"],"score":["consistent-hash"],"pick":"best"}}}},
            "sessions":{{"talk":{rule}}},
            "bindings":[
                {{"match":{{"model":"*","prompt_tokens":{{"min":1024}}}},{sides_long},"sessions":"talk"}},
                {{"match":{{"model":"*"}},{sides_short}}}]}}"#,
    );
    serde_json::from_str(&text).expect("a policy spec")
}

fn stating(kept: &'static str, varied: &'static str, n: usize) -> HeaderMap {
    let mut stated = HeaderMap::new();
    stated.insert(kept, HeaderValue::from_static("one"));
    let own = format!("{varied}-{n}");
    stated.insert(varied, own.parse().expect("a header value"));
    stated
}

#[tokio::test]
async fn a_controller_decodes_an_encode_request_by_the_key_of_its_own_binding() {
    let document = keyed_by_size("epd");
    let pushed = document.digest().expect("the spec's digest");
    let served = served_under(document).await;
    served.tell(fit(9220, WorkerType::Encode).as_ref());
    served.tell(fit(9221, WorkerType::Prefill).as_ref());
    for port in [9222, 9223, 9224] {
        served.tell(fit(port, WorkerType::Decode).as_ref());
    }
    let (app, stage) = encode_gateway(Some(served.address)).await;
    joined(&app, 5).await;
    let engine = app.policy_registry.engine();
    let engine = engine.expect("the gateway's own engine");
    let held = || engine.spec().digest() == Some(pushed);
    until("the controller's spec in force", held).await;

    let long = vec![7_u32; 1024];
    let short = [7_u32; 8];
    for (tokens, kept, varied, one) in [
        (&long[..], "x-talk", "x-chat", true),
        (&long[..], "x-chat", "x-talk", false),
        (&short[..], "x-talk", "x-chat", false),
    ] {
        let mut decodes = BTreeSet::new();
        for n in 0..16 {
            let stated = stating(kept, varied, n);
            let selected = the_controller_places_sized(&stage, tokens, Some(&stated)).await;
            assert_eq!(selected.placed, (1, 0), "one ask, the controller's");
            decodes.insert(selected.pair.1);
        }
        let row = format!("{} token ids, one value of {kept}", tokens.len());
        assert_eq!(decodes.len() == 1, one, "{row}: {decodes:?}");
    }
    assert!(stands(&app), "the session stood throughout");

    served.stopped().await;
}

async fn keyed_turn(
    stage: &WorkerSelectionStage,
    app: &AppContext,
    tokens: usize,
    stated: &HeaderMap,
) -> Result<(String, bool), StatusCode> {
    let mut ctx = accepted_now(app);
    ctx.state.preparation = Some(PreparationOutput::Generate {
        original_text: None,
        token_ids: vec![7; tokens],
    });
    ctx.input.headers = Some(stated.clone());
    let (executed, by_controller) = turn_counted(stage, &mut ctx).await;
    executed.map_err(|refusal| refusal.status())?;
    let keyed = match ctx.state.workers.as_ref().expect("a selection") {
        WorkerSelection::Single { worker } => worker,
        WorkerSelection::Disaggregated { decode, .. } => decode,
    };
    Ok((keyed.url().to_owned(), by_controller))
}

async fn the_controller_places_keyed(
    stage: &WorkerSelectionStage,
    app: &AppContext,
    tokens: usize,
    stated: &HeaderMap,
) -> String {
    let mut last = None;
    let asked = async {
        loop {
            match keyed_turn(stage, app, tokens, stated).await {
                Ok((keyed, true)) => break keyed,
                other => last = Some(other),
            }
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    };
    let placed = tokio::time::timeout(WITHIN, asked).await;
    placed.unwrap_or_else(|_| {
        panic!("timed out waiting for a placement of the controller's: last {last:?}")
    })
}

async fn a_request_is_placed_by_the_key_of_its_own_binding(mode: WorkerSelectionMode) {
    let pair = !matches!(mode, WorkerSelectionMode::Regular);
    let document = keyed_by_size(if pair { "pd-pair" } else { "single" });
    let pushed = document.digest().expect("the spec's digest");
    let served = served_under(document).await;
    let roles: &[Role] = if pair {
        &[Role::Prefill, Role::Decode, Role::Decode, Role::Decode]
    } else {
        &[Role::Single; 3]
    };
    let first: u16 = if pair { 9230 } else { 9240 };
    for (port, role) in (first..).zip(roles) {
        let url = format!("grpc://127.0.0.1:{port}");
        let (store, holder) = (&served.store, &served.holder);
        tell_over(store, holder, &url, *role, MODEL, WireModes::GRPC);
    }
    let config = RouterConfig {
        grand_central: true,
        grand_central_address: Some(served.address.to_string()),
        ..RouterConfig::default()
    };
    let app = AppContext::from_config(config, 60, None, None).await;
    let app = app.expect("the gateway starts");
    joined(&app, roles.len()).await;
    let engine = app.policy_registry.engine();
    let engine = engine.expect("the gateway's own engine");
    let held = || engine.spec().digest() == Some(pushed);
    until("the controller's spec in force", held).await;
    let (workers, policies) = (&app.worker_registry, &app.policy_registry);
    let stage = WorkerSelectionStage::new(Arc::clone(workers), Arc::clone(policies), mode, None);

    for (tokens, kept, varied, one) in [
        (1024, "x-talk", "x-chat", true),
        (1024, "x-chat", "x-talk", false),
        (8, "x-talk", "x-chat", false),
    ] {
        let mut keyed = BTreeSet::new();
        for n in 0..16 {
            let stated = stating(kept, varied, n);
            keyed.insert(the_controller_places_keyed(&stage, &app, tokens, &stated).await);
        }
        let row = format!("{tokens} token ids, one value of {kept}");
        assert_eq!(keyed.len() == 1, one, "{row}: {keyed:?}");
    }
    assert!(stands(&app), "the session stood throughout");

    served.stopped().await;
}

#[tokio::test]
async fn a_controller_decodes_a_pair_by_the_key_of_its_own_binding() {
    let mode = WorkerSelectionMode::PrefillDecode;
    Box::pin(a_request_is_placed_by_the_key_of_its_own_binding(mode)).await;
}

#[tokio::test]
async fn a_controller_places_a_single_request_by_the_key_of_its_own_binding() {
    let mode = WorkerSelectionMode::Regular;
    Box::pin(a_request_is_placed_by_the_key_of_its_own_binding(mode)).await;
}

#[tokio::test]
async fn a_retry_of_an_encode_request_is_asked_of_its_controller() {
    let served = served().await;
    let told = fleet(9000);
    for worker in &told {
        served.tell(worker.as_ref());
    }
    let (app, stage) = encode_gateway(Some(served.address)).await;
    following(&app, 3).await;
    let [_, _, decode] = told.map(|worker| worker.url().to_owned());

    let on_the_one_pair = |placed: &Placed| assert_eq!(placed.url(), decode);
    the_controller_places_a_retry(&stage, &[], on_the_one_pair).await;
    assert!(stands(&app), "the session stood throughout");

    served.stopped().await;
}

async fn the_controller_places_a_retry(
    stage: &WorkerSelectionStage,
    tried: &[String],
    lands: impl Fn(&Placed),
) -> WorkerSelection {
    let plan = retained_plan(&[1, 2, 3]);
    let asked = async {
        loop {
            let mut ctx = dispatch_ctx(MODEL, grpc_wire(RuntimeType::Vllm));
            ctx.tried = tried.to_vec();
            let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
            let mut polls = 0;
            {
                let mut retried = std::pin::pin!(stage.reselect(&mut ctx, &plan));
                let polled = std::future::poll_fn(|context| {
                    polls += 1;
                    metrics::with_local_recorder(&recorder, || retried.as_mut().poll(context))
                });
                polled.await.expect("a pair for the retry");
            }
            assert!(polls > 1, "the retry waited for its answer");
            let workers = ctx.workers.take().expect("the retry's pair");
            let placed = workers.decode().expect("the retry's decode");
            lands(placed);
            assert!(placed.tells_end(), "placed behind an ask");
            let counted = recorder.handle().render();
            let by_the_controller = counted.lines().any(|line| {
                line.starts_with("smg_worker_selection_total{")
                    && line.contains("policy=\"controller\"")
            });
            if by_the_controller {
                break workers;
            }
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    };
    tokio::time::timeout(WITHIN, asked)
        .await
        .unwrap_or_else(|_| panic!("timed out waiting for a placement of the controller's"))
}

fn judging_each_request() -> PolicySpec {
    let text = r#"{"apiVersion":"smg.policy/v1","generation":1,
        "profiles":{"p":{"filter":["healthy","not-tried"],"pick":"passthrough"}},
        "admissions":{"batch":{
            "load_limits":{
                "prefill":[{
                    "limit":64,
                    "metrics":[{"name":"sent.requests"}]
                }]
            },
            "scheduler":{"retry_after_s":{"min":3,"max":3},
                "queues":[{"priority":0,"size":8,"timeout_ms":60000}]}}},
        "bindings":[{"match":{"model":"*"},"plan":"epd",
            "profile":{"encode":"p","prefill":"p","decode":"p"},
            "admission":"batch"}]}"#;
    serde_json::from_str(text).expect("a policy spec")
}

#[tokio::test]
async fn a_retry_states_its_attempt_to_its_controller() {
    let document = judging_each_request();
    let pushed = document.digest().expect("the spec's digest");
    let served = served_under(document).await;
    let encoder = fit(9160, WorkerType::Encode);
    let prefills = [9161, 9162].map(|port| fit(port, WorkerType::Prefill));
    let decodes = [9163, 9164].map(|port| fit(port, WorkerType::Decode));
    served.tell(encoder.as_ref());
    for worker in prefills.iter().chain(&decodes) {
        served.tell(worker.as_ref());
    }
    let (app, stage) = encode_gateway(Some(served.address)).await;
    joined(&app, 5).await;
    let engine = app.policy_registry.engine();
    let engine = engine.expect("the gateway's own engine");
    let held = || engine.spec().digest() == Some(pushed);
    until("the controller's spec in force", held).await;

    let first = the_controller_places(&stage).await;
    let judged = served.judged().await;
    assert!(judged > 0, "the controller judged the first attempt");

    let engine_of = |url: &str| {
        let mut told = prefills.iter().chain(&decodes);
        let took = told.find(|worker| worker.url() == url);
        took.expect("a worker the case told").base_url().to_owned()
    };
    let tried = [engine_of(&first.pair.0), engine_of(&first.pair.1)];
    let untried = |placed: &Placed| {
        assert_ne!(
            placed.url(),
            first.pair.1,
            "the retry leaves the decode it tried"
        );
    };
    let retried = the_controller_places_a_retry(&stage, &tried, untried).await;
    let WorkerSelection::Disaggregated { prefill, .. } = &retried else {
        panic!("a retry's selection is a pair");
    };
    assert_ne!(
        prefill.url(),
        first.pair.0,
        "the retry leaves the prefill it tried"
    );
    assert_eq!(
        served.judged().await,
        judged,
        "a retry is judged no second time"
    );

    the_controller_places(&stage).await;
    assert!(served.judged().await > judged, "a first attempt is judged");
    assert!(stands(&app), "the session stood throughout");

    served.stopped().await;
}

#[tokio::test]
async fn a_controllers_shed_is_an_encode_requests_answer() {
    let served = served_proven().await;
    let (app, stage) = encode_gateway(Some(served.address)).await;
    for worker in fleet(8960) {
        hold_here(&app, worker);
    }
    following(&app, 3).await;

    let image = [vec![7]];
    let asked: [(&[Vec<u8>], EpdDemands); 2] = [(&image, one_image(None)), (&[], no_item())];
    for (items, demand) in asked {
        let shed = async {
            loop {
                match select(&stage, items, demand, None).await {
                    Err(status) => break status,
                    Ok(selected) => {
                        assert_eq!(selected.placed, (0, 1), "decided here behind the wait");
                        tokio::time::sleep(Duration::from_millis(5)).await;
                    }
                }
            }
        };
        let status = tokio::time::timeout(WITHIN, shed)
            .await
            .unwrap_or_else(|_| panic!("timed out waiting for the controller's shed"));
        assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
    }

    served.stopped().await;
}

#[tokio::test]
async fn an_encode_request_waits_the_wait_for_a_controller_that_hangs_and_is_decided_here() {
    Box::pin(check_late_encode_answer(1)).await;
}

#[tokio::test]
async fn an_encode_request_waits_for_the_configured_time_before_local_placement() {
    Box::pin(check_late_encode_answer(23)).await;
}

async fn check_late_encode_answer(wait_ms: u32) {
    let served = served().await;
    for worker in fleet(8970) {
        served.tell(worker.as_ref());
    }
    let mut config = encode_config(Some(served.address));
    config.grand_central_answer_wait_ms = wait_ms.into();
    let (app, stage) = encode_gateway_of(config).await;
    following(&app, 3).await;

    let let_go = hold_controller(&served.its_thread).await;
    assert!(stands(&app));
    let items = [vec![7]];
    let selection = select_held(&stage, &items, one_image(None), None);
    let decided = after_answer_wait(wait_ms.into(), selection).await;
    let (decided, (workers, mut prefill)) = decided.expect("the gateway places the request");
    assert_eq!(decided.placed, (0, 1));
    assert!(decided.tells_end);
    assert_eq!(placed_without_controller(&app, &[]), 0);
    let encode = prefill.share_count();
    encode.count();
    assert_eq!(placed_without_controller(&app, &["reason=\"late\""]), 1);
    let (load, count) = prefill.sent();
    count.count();
    assert_eq!(placed_without_controller(&app, &[]), 1);
    drop((load, workers));

    let_go.send(()).expect("the controller's thread waits");
    served.stopped().await;
}

#[tokio::test]
async fn a_controllers_answer_behind_a_full_prefill_is_given_up_and_the_queue_is_decided_here() {
    let served = served().await;
    for worker in fleet(9010) {
        served.tell(worker.as_ref());
    }
    let config = RouterConfig {
        prefill_max_inflight_requests_per_worker: 1,
        prefill_queue_size: Some(1),
        prefill_queue_timeout_secs: Some(60),
        ..encode_config(Some(served.address))
    };
    let (app, stage) = encode_gateway_of(config).await;
    let admission = app.prefill_admission.clone().expect("the admission is on");
    following(&app, 3).await;

    let image = [vec![7]];
    // A late answer is decided here and reads (0, 1) too, so four rounds make one in time likely.
    for _ in 0..4 {
        let (first, held) = the_controller_places_held(&stage).await;
        assert_eq!(first.placed, (1, 0), "the controller's, on the one prefill");

        let second = select_held(&stage, &image, one_image(None), None);
        let mut second = std::pin::pin!(second);
        // The case waits for the request to be queued, not for a clock: on a starved host an answer
        // behind the first request's end would place it.
        let queued = async {
            while admission.queued_requests() == 0 {
                let polled = tokio::time::timeout(Duration::from_millis(5), second.as_mut());
                assert!(
                    polled.await.is_err(),
                    "the next request waits for the prefill's place"
                );
            }
        };
        tokio::time::timeout(WITHIN, queued)
            .await
            .unwrap_or_else(|_| panic!("timed out waiting for the next request in the queue"));

        drop(held);
        let second = tokio::time::timeout(WITHIN, second).await;
        let second = second.unwrap_or_else(|_| panic!("timed out waiting for the queued request"));
        let (second, _let_go) = second.expect("the queued request is placed, not shed");
        assert_eq!(
            second.placed,
            (0, 1),
            "the selection at the queue's head is the gateway's own"
        );
    }
    assert!(stands(&app), "the session stood throughout");

    served.stopped().await;
}

#[tokio::test]
async fn a_gateway_under_no_controller_asks_nothing_for_an_encode_request() {
    let (app, stage) = encode_gateway(None).await;
    assert!(app.policy_registry.engine().is_some(), "the engine runs");
    assert!(app.policy_registry.controller().is_none());
    let own = placement::OwnPlacer(app.policy_registry.engine());
    let decider = own.decider(&app.policy_registry);
    assert!(matches!(decider, placement::Decider::Here(_)));

    for worker in fleet(8980) {
        hold_here(&app, worker);
    }
    let selected = select_one(&stage, one_image(None), None).await;
    let selected = selected.expect("the gateway's own engine places the request");
    assert_eq!(selected.placed, (0, 1));
    assert_eq!(selected.polls, 1, "the stage waited for nobody");
}

fn turn_of(held: Held) -> (WorkerSelection, PrefillAhead) {
    let ((encoders, prefill, decode, runtime_type), ahead) = held;
    let workers = WorkerSelection::Disaggregated {
        encode_assignments: Some(encoders),
        prefill,
        decode,
        runtime_type,
    };
    (workers, ahead)
}

fn chosen_decode(workers: &WorkerSelection) -> &Placed {
    let decode = workers.decode().expect("the request's decode");
    assert!(decode.owed_behind_prefill(), "the decode stands chosen");
    decode
}

fn wire_of(workers: &WorkerSelection) -> WireConstraint {
    let runtime = workers.disaggregated_runtime_type();
    grpc_wire(*runtime.expect("a pair's runtime"))
}

fn encoders_of(workers: &WorkerSelection) -> Vec<String> {
    let items = workers.encode_assignments().unwrap_or_default();
    let url = |item: &EncodeWorkerAssignment| item.worker.url().to_owned();
    items.iter().map(url).collect()
}

/// The routing snapshot the encode stage leaves a dispatch for a request
/// whose body states `rid`: the stage of a gateway that runs an engine
/// keeps that id for its decode's call.
fn routing_of(rid: &str) -> RoutingSnapshot {
    RoutingSnapshot {
        prefill_image_prefix: None,
        context_requirements: ContextRequirements::default(),
        routing_text: None,
        rid: Some(rid.to_owned()),
        cache_namespace: None,
        needs_vision: false,
        decode_needs_vision: false,
        language_model_reads_grids: true,
        cache_partition: CachePartitionDemand::default(),
        runtime_pin: None,
        compiled_reading: false,
    }
}

fn request_again<'a>(
    routing: &'a RoutingSnapshot,
    ledger: &'a AttemptLedger,
    wire: WireConstraint,
) -> RequestAgain<'a> {
    RequestAgain {
        model_id: MODEL,
        routing,
        headers: None,
        tokens: &[1, 2, 3],
        prefill_prompt_tokens: 0,
        wire,
        tried: &[],
        ledger,
        claimed: false,
    }
}

fn asking(stage: &WorkerSelectionStage) -> placement::Asking {
    match stage.decode_decider() {
        placement::Decider::Controller(asking) => asking,
        placement::Decider::Here(_) => panic!("the gateway is under a controller"),
    }
}

fn id_stated(call: placement::DecodeCall<'_>) -> (Option<String>, bool) {
    let inputs = call.inputs;
    (inputs.rid.map(str::to_owned), inputs.rid_key.is_some())
}

#[tokio::test]
async fn an_encode_requests_later_decode_is_asked_of_its_controller() {
    const OWN_ID: &str = "conversation-7_t2";
    let served = served_under(picking_the_decode_later()).await;
    let encoder = fit(9020, WorkerType::Encode);
    let prefill = fit(9021, WorkerType::Prefill);
    let decodes = [heard_decode().await, heard_decode().await];
    served.tell(encoder.as_ref());
    let rows = [&prefill, &decodes[0], &decodes[1]].map(|worker| served.tell(worker.as_ref()));
    let (app, stage) = encode_gateway(Some(served.address)).await;
    following_later(&app, 4).await;
    let own = [&decodes[0], &decodes[1]].map(|decode| {
        let own = app.worker_registry.get_by_url(decode.url());
        own.expect("the gateway follows the decode")
    });
    for decode in &own {
        let client = get_backend_client(decode.as_ref()).await;
        assert!(
            matches!(client, Ok(Some(_))),
            "the decode's client connects"
        );
    }
    let asking = asking(&stage);
    let routing = routing_of(OWN_ID);
    let ledger = AttemptLedger::default();
    let read = || rows.map(|row| served.counted_on(row));

    for moves in [false, true] {
        let round = async {
            loop {
                until("the controller's counts to stand at none", || {
                    read() == [0, 0, 0]
                })
                .await;
                let (_, held) = the_controller_places_held(&stage).await;
                let (workers, prefill) = turn_of(held);
                let first = chosen_decode(&workers);
                assert_eq!(read(), [1, 0, 0], "under the prefill's lease alone");
                let at = own.iter().position(|own| own.url() == first.url());
                let at = at.expect("a decode the gateway follows");
                let request = request_again(&routing, &ledger, wire_of(&workers));
                let (stated, _) = stage.decode_call(&request, first, id_stated);
                assert_eq!(stated, (Some(OWN_ID.to_owned()), false));
                if moves {
                    own[at].set_status(WorkerStatus::NotReady);
                }
                let _sent = prefill.sent();
                let mut guards = LoadGuards::behind_prefill(&workers, None, 1);
                let wait = stage.ask_decode(&asking, &request, first);
                let asked = wait.expect("a decode that stands chosen is owed a call");
                let asked = asked.await;
                let issued = read();
                let mut moved = None;
                guards.map_decode(|ahead| {
                    let (decode, guard) =
                        stage.decode_placed(&asking, &request, first, ahead, asked);
                    moved = decode;
                    guard
                });
                own[at].set_status(WorkerStatus::Ready);
                let moved = moved.map(|MovedDecode { decode, claim, .. }| {
                    guards.claim_moved(claim);
                    let now = workers.with_decode(decode);
                    now.expect("a pair's selection")
                });
                let now = moved.as_ref().unwrap_or(&workers);
                let goes = now.decode().expect("the request's decode");
                assert_eq!(encoders_of(now), [encoder.url()]);
                if moves {
                    if moved.is_none() {
                        continue;
                    }
                    let other = 1 - at;
                    assert_eq!(goes.url(), own[other].url(), "the other decode");
                    guards.map_decode(|ahead| goes.sent(ahead));
                    let mut booked = [1, 0, 0];
                    booked[1 + other] = 1;
                    until("the controller to hear the decode's send", || {
                        read() == booked
                    })
                    .await;
                } else {
                    let counted = issued[1..].iter().position(|&count| count == 1);
                    let Some(counted) = counted else {
                        continue;
                    };
                    assert_eq!(goes.url(), own[counted].url());
                    guards.map_decode(|ahead| goes.sent(ahead));
                    assert_eq!(read(), issued, "the decode's send books nothing more");
                }
                break;
            }
        };
        let round = tokio::time::timeout(WITHIN, round).await;
        round.unwrap_or_else(|_| panic!("timed out in the round that moves: {moves}"));
    }
    until(
        "the requests' ends to leave the controller's counts",
        || read() == [0, 0, 0],
    )
    .await;
    assert!(stands(&app), "the session stood throughout");

    served.stopped().await;
}

#[tokio::test]
async fn the_later_decode_of_a_request_with_no_item_is_asked_of_its_controller() {
    let served = served_under(picking_the_decode_later()).await;
    let encoder = fit(9050, WorkerType::Encode);
    let prefill = fit(9051, WorkerType::Prefill);
    let decodes = [heard_decode().await, heard_decode().await];
    served.tell(encoder.as_ref());
    let rows = [&prefill, &decodes[0], &decodes[1]].map(|worker| served.tell(worker.as_ref()));
    let (app, stage) = encode_gateway(Some(served.address)).await;
    following_later(&app, 4).await;
    let own = [&decodes[0], &decodes[1]].map(|decode| {
        let own = app.worker_registry.get_by_url(decode.url());
        own.expect("the gateway follows the decode")
    });
    for decode in &own {
        let client = get_backend_client(decode.as_ref()).await;
        assert!(
            matches!(client, Ok(Some(_))),
            "the decode's client connects"
        );
    }
    let asking = asking(&stage);
    let routing = routing_of("conversation-10_t1");
    let ledger = AttemptLedger::default();
    let read = || rows.map(|row| served.counted_on(row));

    let turn = async {
        loop {
            until("the controller's counts to stand at none", || {
                read() == [0, 0, 0]
            })
            .await;
            let asked = the_controller_places_of(&stage, &[], no_item(), None);
            let (selected, held) = asked.await;
            assert_eq!(selected.encoder, "", "no item takes no encoder");
            let (workers, prefill) = turn_of(held);
            let first = chosen_decode(&workers);
            assert_eq!(read(), [1, 0, 0], "under the prefill's lease alone");
            let request = request_again(&routing, &ledger, wire_of(&workers));
            let _sent = prefill.sent();
            let mut guards = LoadGuards::behind_prefill(&workers, None, 1);
            let wait = stage.ask_decode(&asking, &request, first);
            let asked = wait.expect("a decode that stands chosen is owed a call");
            let asked = asked.await;
            let issued = read();
            let mut moved = None;
            guards.map_decode(|ahead| {
                let (decode, guard) = stage.decode_placed(&asking, &request, first, ahead, asked);
                moved = decode;
                guard
            });
            let moved = moved.map(|MovedDecode { decode, claim, .. }| {
                guards.claim_moved(claim);
                let now = workers.with_decode(decode);
                now.expect("a pair's selection")
            });
            let now = moved.as_ref().unwrap_or(&workers);
            let goes = now.decode().expect("the request's decode");
            let counted = issued[1..].iter().position(|&count| count == 1);
            let Some(counted) = counted else {
                continue;
            };
            assert_eq!(goes.url(), own[counted].url());
            guards.map_decode(|ahead| goes.sent(ahead));
            assert_eq!(read(), issued, "the decode's send books nothing more");
            break;
        }
    };
    let turn = tokio::time::timeout(WITHIN, turn).await;
    turn.unwrap_or_else(|_| panic!("timed out waiting for a turn its controller decides"));
    until("the request's end to leave the controller's counts", || {
        read() == [0, 0, 0]
    })
    .await;
    assert!(stands(&app), "the session stood throughout");

    served.stopped().await;
}

#[tokio::test]
async fn a_later_decode_gets_the_full_answer_wait_then_keeps_the_first_pick() {
    let served = served_under(picking_the_decode_later()).await;
    for worker in fleet(9060) {
        served.tell(worker.as_ref());
    }
    let mut config = encode_config(Some(served.address));
    config.grand_central_answer_wait_ms = 29;
    let (app, stage) = encode_gateway_of(config).await;
    following_later(&app, 3).await;
    let (_, held) = the_controller_places_held(&stage).await;
    let (workers, prefill) = turn_of(held);
    let first = chosen_decode(&workers);
    let asking = asking(&stage);
    let routing = routing_of("conversation-13_t1");
    let ledger = AttemptLedger::default();
    let request = request_again(&routing, &ledger, wire_of(&workers));

    let (prefill, count) = prefill.sent();
    count.count();
    let ahead = first.ahead(None);
    let let_go = hold_controller(&served.its_thread).await;
    tokio::time::pause();
    tokio::time::advance(Duration::from_millis(30)).await;
    tokio::time::resume();
    let asked = after_answer_wait(29, async {
        let ask = stage.ask_decode(&asking, &request, first);
        ask.expect("a decode call").await
    })
    .await;
    let (moved, guard) = stage.decode_placed(&asking, &request, first, ahead, asked);
    assert!(moved.is_none(), "the first decode stands");
    assert!(stage.ask_decode(&asking, &request, first).is_none());
    let decode = first.sent(guard);
    assert_eq!(placed_without_controller(&app, &[]), 0);
    drop((decode, prefill));
    let_go.send(()).expect("the controller's thread waits");
    served.stopped().await;
}

#[tokio::test]
async fn a_decode_call_its_controller_refuses_sends_an_encode_requests_first_decode() {
    let served = served_under(picking_the_decode_later()).await;
    let told = fleet(9030);
    let [_, prefill, decode] = told.each_ref().map(|worker| served.tell(worker.as_ref()));
    let (app, stage) = encode_gateway(Some(served.address)).await;
    following_later(&app, 3).await;
    let asking = asking(&stage);
    let routing = routing_of("conversation-8_t1");
    let ledger = AttemptLedger::default();
    let read = || [prefill, decode].map(|row| served.counted_on(row));

    let (_, held) = the_controller_places_held(&stage).await;
    let (workers, ahead) = turn_of(held);
    let first = chosen_decode(&workers);
    assert_eq!(read(), [1, 0], "under the prefill's lease alone");
    let request = request_again(&routing, &ledger, wire_of(&workers));
    let mut guards = LoadGuards::behind_prefill(&workers, None, 1);
    let wait = stage.ask_decode(&asking, &request, first);
    let asked = wait.expect("a decode that stands chosen is owed a call");
    let asked = asked.await;
    assert_eq!(read(), [1, 0], "the controller issued nothing by the call");
    let _sent = ahead.sent();
    let mut moved = None;
    guards.map_decode(|ahead| {
        let (decode, guard) = stage.decode_placed(&asking, &request, first, ahead, asked);
        moved = decode;
        guard
    });
    assert!(moved.is_none(), "the first decode stands");
    guards.map_decode(|ahead| first.sent(ahead));
    until("the controller to book the decode at its send", || {
        read() == [1, 1]
    })
    .await;
    assert!(stands(&app), "the session stood throughout");

    served.stopped().await;
}

#[tokio::test]
async fn a_decode_the_gateways_own_engine_placed_asks_its_controller_nothing() {
    let served = served_under(picking_the_decode_later()).await;
    let [encoder, prefill, decode] = fleet(9040);
    served.tell(encoder.as_ref());
    let prefill = served.tell_numbered(prefill.as_ref(), 7);
    let decode = served.tell(decode.as_ref());
    let (app, stage) = encode_gateway(Some(served.address)).await;
    following_later(&app, 3).await;
    let placed = the_controller_places(&stage).await;
    assert!(placed.polls > 1, "an ask waits for its answer");
    let read = || [prefill, decode].map(|row| served.counted_on(row));
    until("the asked request's end", || read() == [0, 0]).await;

    let pinned = EpdDemands {
        wire: Some(grpc_wire(RuntimeType::Vllm)),
        ..no_item()
    };
    let selected = select_held(&stage, &[], pinned, None).await;
    let (selected, held) = selected.expect("the gateway's own engine places the request");
    assert_eq!((selected.placed, selected.polls), ((0, 1), 1));
    let (workers, ahead) = turn_of(held);
    let first = chosen_decode(&workers);
    let asking = asking(&stage);
    let routing = routing_of("conversation-9_t1");
    let ledger = AttemptLedger::default();
    let request = request_again(&routing, &ledger, wire_of(&workers));
    let _sent = ahead.sent();
    let mut guards = LoadGuards::behind_prefill(&workers, None, 1);
    let wait = stage.ask_decode(&asking, &request, first);
    let mut wait = wait.expect("the decode stands chosen");
    let mut context = std::task::Context::from_waker(std::task::Waker::noop());
    let asked = Future::poll(wait.as_mut(), &mut context);
    let std::task::Poll::Ready(asked) = asked else {
        panic!("the first half of the engine's own decode asks nothing");
    };
    let mut moved = None;
    guards.map_decode(|ahead| {
        let (decode, guard) = stage.decode_placed(&asking, &request, first, ahead, asked);
        moved = decode;
        guard
    });
    assert!(
        moved.is_none(),
        "the engine's own call keeps the one decode"
    );
    guards.map_decode(|ahead| first.sent(ahead));
    assert_eq!(read(), [0, 0], "the controller holds no lease of it");
    assert!(stands(&app), "the session stood throughout");

    served.stopped().await;
}

#[tokio::test]
async fn a_decode_the_gateways_own_engine_placed_moves_once_it_is_not_ready() {
    let served = served_under(picking_the_decode_later()).await;
    let encoder = fit(9060, WorkerType::Encode);
    let prefill = fit(9061, WorkerType::Prefill);
    let decodes = [heard_decode().await, heard_decode().await];
    served.tell(encoder.as_ref());
    let rows = [
        served.tell_numbered(prefill.as_ref(), 7),
        served.tell(decodes[0].as_ref()),
        served.tell(decodes[1].as_ref()),
    ];
    let (app, stage) = encode_gateway(Some(served.address)).await;
    following_later(&app, 4).await;
    let own = [&decodes[0], &decodes[1]].map(|decode| {
        let own = app.worker_registry.get_by_url(decode.url());
        own.expect("the gateway follows the decode")
    });
    for decode in &own {
        let client = get_backend_client(decode.as_ref()).await;
        assert!(
            matches!(client, Ok(Some(_))),
            "the decode's client connects"
        );
    }
    let asking = asking(&stage);
    let routing = routing_of("conversation-11_t1");
    let ledger = AttemptLedger::default();
    let read = || rows.map(|row| served.counted_on(row));

    for moves in [false, true] {
        let pinned = EpdDemands {
            wire: Some(grpc_wire(RuntimeType::Vllm)),
            ..no_item()
        };
        let selected = select_held(&stage, &[], pinned, None).await;
        let (selected, held) = selected.expect("the gateway's own engine places the request");
        assert_eq!((selected.placed, selected.polls), ((0, 1), 1));
        let (workers, ahead) = turn_of(held);
        let first = chosen_decode(&workers);
        let at = own.iter().position(|own| own.url() == first.url());
        let at = at.expect("a decode the gateway follows");
        let request = request_again(&routing, &ledger, wire_of(&workers));
        if moves {
            own[at].set_status(WorkerStatus::NotReady);
        }
        let _sent = ahead.sent();
        let mut guards = LoadGuards::behind_prefill(&workers, None, 1);
        let wait = stage.ask_decode(&asking, &request, first);
        let mut wait = wait.expect("the decode stands chosen");
        let mut context = std::task::Context::from_waker(std::task::Waker::noop());
        let asked = Future::poll(wait.as_mut(), &mut context);
        let std::task::Poll::Ready(asked) = asked else {
            panic!("the first half of the engine's own decode asks nothing");
        };
        let mut moved = None;
        guards.map_decode(|ahead| {
            let (decode, guard) = stage.decode_placed(&asking, &request, first, ahead, asked);
            moved = decode;
            guard
        });
        own[at].set_status(WorkerStatus::Ready);
        assert_eq!(moved.is_some(), moves, "a move: {moves}");
        let moved = moved.map(|MovedDecode { decode, claim, .. }| {
            guards.claim_moved(claim);
            let now = workers.with_decode(decode);
            now.expect("a pair's selection")
        });
        let now = moved.as_ref().unwrap_or(&workers);
        let goes = now.decode().expect("the request's decode");
        let stays = if moves { 1 - at } else { at };
        assert_eq!(goes.url(), own[stays].url(), "moves: {moves}");
        guards.map_decode(|ahead| goes.sent(ahead));
        assert_eq!(read(), [0, 0, 0], "the controller holds no lease of it");
    }
    assert!(stands(&app), "the session stood throughout");

    served.stopped().await;
}

async fn held_stage(
    mode: WorkerSelectionMode,
    spec: PolicySpec,
) -> (Arc<AppContext>, WorkerSelectionStage) {
    let app = gateway_no_controller_answers(RouterConfig::default(), spec).await;
    if matches!(mode, WorkerSelectionMode::Regular) {
        let single = grpc_worker("grpc://127.0.0.1:8431", MODEL, RuntimeType::Vllm, &[]);
        hold_here(&app, single);
    } else {
        hold_here(&app, fit(8431, WorkerType::Prefill));
        hold_here(&app, fit(8432, WorkerType::Decode));
    }
    let (workers, policies) = (&app.worker_registry, &app.policy_registry);
    let stage = WorkerSelectionStage::new(Arc::clone(workers), Arc::clone(policies), mode, None);
    (app, stage)
}

fn accepted_now(app: &AppContext) -> RequestContext {
    let body = serde_json::json!({"model": MODEL, "text": "Hello"});
    let registry = Arc::clone(&app.worker_registry);
    let mut ctx = prepared_ctx_of(registry, Some(AcceptedAt::clock_now()), body);
    ctx.input.model_id = MODEL.to_string();
    ctx
}

async fn waits_its_whole_wait_where_no_controller_answers(mode: WorkerSelectionMode) {
    let pair = !matches!(mode, WorkerSelectionMode::Regular);
    let (app, stage) = held_stage(mode, holding_spec_by(true, 300, pair)).await;
    let mut held = accepted_now(&app);
    let asked = Instant::now();
    let Err(late) = stage.execute(&mut held).await else {
        panic!("no turn came");
    };
    let waited = asked.elapsed();
    assert!(waited >= Duration::from_millis(300), "{waited:?}");
    assert_eq!(late.status(), StatusCode::TOO_MANY_REQUESTS);
    let code = error::extract_error_code_from_response(&late);
    assert_eq!(code, HOLD_TIMEOUT_CODE);
    let hint = late.headers().get(RETRY_AFTER);
    assert_eq!(hint.and_then(|sent| sent.to_str().ok()), Some("3"));
    assert!(held.state.workers.is_none());
}

#[tokio::test]
async fn a_single_request_no_controller_answers_waits_its_whole_wait() {
    let mode = WorkerSelectionMode::Regular;
    Box::pin(waits_its_whole_wait_where_no_controller_answers(mode)).await;
}

#[tokio::test]
async fn a_pair_no_controller_answers_waits_its_whole_wait() {
    let mode = WorkerSelectionMode::PrefillDecode;
    Box::pin(waits_its_whole_wait_where_no_controller_answers(mode)).await;
}

#[tokio::test]
async fn a_pair_of_the_encode_mode_no_controller_answers_waits_its_whole_wait() {
    let mode = WorkerSelectionMode::EncodePrefillDecode;
    Box::pin(waits_its_whole_wait_where_no_controller_answers(mode)).await;
}

#[tokio::test]
async fn a_single_request_no_controller_answers_waits_past_the_queue_bound() {
    let mode = WorkerSelectionMode::Regular;
    let (app, stage) = held_stage(mode, holding_spec(2_000, false)).await;
    let stage = stage.with_queue_timeout(Duration::from_secs(1));
    let mut held = accepted_now(&app);
    let asked = Instant::now();
    let Err(late) = stage.execute(&mut held).await else {
        panic!("no turn came");
    };
    let waited = asked.elapsed();
    assert!(waited >= Duration::from_secs(2), "{waited:?}");
    assert_eq!(late.status(), StatusCode::TOO_MANY_REQUESTS);
    let code = error::extract_error_code_from_response(&late);
    assert_eq!(code, HOLD_TIMEOUT_CODE);
    assert!(held.state.workers.is_none());
}

async fn one_turn(stage: &WorkerSelectionStage, app: &AppContext) -> (RequestContext, bool) {
    let mut ctx = accepted_now(app);
    let placed = stage.execute(&mut ctx).await.is_ok();
    (ctx, placed)
}

fn say_sent(ctx: &mut RequestContext) -> (Option<PrefillLoadGuard>, LoadGuards) {
    let ahead = ctx.state.pd_prefill_guard.take();
    let prefill = ahead.map(|ahead| ahead.sent().0);
    let workers = ctx.state.workers.as_ref().expect("the stage placed it");
    (prefill, LoadGuards::new(workers, None))
}

async fn a_request_its_controller_holds_waits_past_the_bound(mode: WorkerSelectionMode) {
    const FIRST: &str = "grpc://127.0.0.1:8431";
    const DECODE: &str = "grpc://127.0.0.1:8432";
    let pair = !matches!(mode, WorkerSelectionMode::Regular);
    let spec = holding_spec(60_000, pair);
    let pushed = spec.digest().expect("the spec's digest");
    let written = serde_json::to_vec(&spec).expect("the spec's text");
    let file = tempfile::NamedTempFile::new().expect("a spec file");
    std::fs::write(file.path(), written).expect("the spec is written");
    let mut controller = Controller::bind(controller_config())
        .await
        .expect("the controller binds");
    controller
        .identity_as_told("gateway")
        .expect("a listener of the configuration");
    controller
        .spec_file(file.path())
        .await
        .expect("the controller takes the file's spec");
    let address = controller
        .addresses()
        .of(Scope::Gateway)
        .expect("the gateway scope is mounted");
    let mut readiness = controller.readiness();
    let (store, holder) = (controller.store(), controller.workers());
    let (stop, stopped) = oneshot::channel::<()>();
    let served = controller.serve(controller_shutdown(stopped));

    let gateway = async {
        assert_eq!(readiness.wait_for(State::Leader).await, Some(State::Leader));
        let tell = |url, role| tell_over(&store, &holder, url, role, MODEL, WireModes::GRPC);
        if pair {
            tell(FIRST, Role::Prefill);
            tell(DECODE, Role::Decode);
        } else {
            tell(FIRST, Role::Single);
        }
        let told = if pair { 2 } else { 1 };
        let config = RouterConfig {
            grand_central: true,
            grand_central_address: Some(address.to_string()),
            ..RouterConfig::default()
        };
        let app = AppContext::from_config(config, 60, None, None).await;
        let app = app.expect("the gateway starts");
        let followed = || {
            let workers = app.worker_registry.get_all();
            workers.len() == told && workers.iter().all(|worker| worker.is_healthy())
        };
        until("the workers the controller told", followed).await;
        until("the session with the controller", || stands(&app)).await;
        let engine = app.policy_registry.engine().expect("the engine runs");
        let taken = || engine.spec().digest() == Some(pushed);
        until("the controller's spec in force", taken).await;
        let (workers, policies) = (&app.worker_registry, &app.policy_registry);
        let stage =
            WorkerSelectionStage::new(Arc::clone(workers), Arc::clone(policies), mode, None);
        let stage = stage.with_queue_timeout(Duration::from_secs(1));
        let turn = || Box::pin(one_turn(&stage, &app));
        let (ahead, held) = until_one_waits(turn).await;
        tokio::time::sleep(Duration::from_secs(2)).await;
        drop(ahead);
        let turned = tokio::time::timeout(WITHIN, held).await;
        let (ctx, placed) = turned.expect("the controller tells the turn");
        assert!(placed, "the request is placed at its turn");
        assert!(ctx.state.workers.is_some(), "the stage placed it");
        stop.send(()).expect("the controller still serves");
    };
    let (served, ()) = tokio::join!(served, gateway);
    served.expect("the controller stops clean");
}

#[tokio::test]
async fn a_single_request_its_controller_holds_waits_past_the_queue_bound() {
    let mode = WorkerSelectionMode::Regular;
    Box::pin(a_request_its_controller_holds_waits_past_the_bound(mode)).await;
}

#[tokio::test]
async fn a_pair_its_controller_holds_waits_past_the_queue_bound() {
    let mode = WorkerSelectionMode::PrefillDecode;
    Box::pin(a_request_its_controller_holds_waits_past_the_bound(mode)).await;
}

#[tokio::test]
async fn a_pair_of_the_encode_mode_its_controller_holds_waits_past_the_queue_bound() {
    let mode = WorkerSelectionMode::EncodePrefillDecode;
    Box::pin(a_request_its_controller_holds_waits_past_the_bound(mode)).await;
}

struct BoundOver {
    controller: Controller,
    address: SocketAddr,
    control: SocketAddr,
    /// The controller names the spec file's path, so a case holds this field to its end: a pattern
    /// that leaves it out (`..`) drops the file at its `let`.
    _spec: tempfile::NamedTempFile,
}

async fn bound_over(spec: &PolicySpec) -> BoundOver {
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
    let (address, control) = (of(Scope::Gateway), of(Scope::Control));
    BoundOver {
        controller,
        address,
        control,
        _spec: file,
    }
}

async fn a_gateway_that_starts_again_gives_back_the_request_it_left(mode: WorkerSelectionMode) {
    use crate::app_context::worker_follower_tests::{
        dispatched_whole, front_that_ends, keeper_under, leases_the_controller_holds,
    };
    const FIRST: &str = "grpc://127.0.0.1:8431";
    const DECODE: &str = "grpc://127.0.0.1:8432";

    let pair = !matches!(mode, WorkerSelectionMode::Regular);
    let spec = holding_spec(60_000, pair);
    let pushed = spec.digest().expect("the spec's digest");
    let BoundOver {
        controller,
        address,
        control,
        _spec,
    } = bound_over(&spec).await;
    let mut readiness = controller.readiness();
    let (store, holder) = (controller.store(), controller.workers());
    let (stop, stopped) = oneshot::channel::<()>();
    let served = controller.serve(controller_shutdown(stopped));

    let gateways = async {
        assert_eq!(readiness.wait_for(State::Leader).await, Some(State::Leader));
        let tell = |url, role| tell_over(&store, &holder, url, role, MODEL, WireModes::GRPC);
        if pair {
            tell(FIRST, Role::Prefill);
            tell(DECODE, Role::Decode);
        } else {
            tell(FIRST, Role::Single);
        }
        let sides = if pair { 2 } else { 1 };
        let dispatched = dispatched_whole(sides);

        let (front, end) = front_that_ends(address).await;
        let settings = RouterConfig::default();
        let (before, stage) = stage_at(front, settings, pushed, sides, mode).await;
        let name = before.stated_name.clone().expect("the name it stated");
        let (mut running, placed) = one_turn(&stage, &before).await;
        assert!(placed, "the first request is placed");
        let _its_sends = say_sent(&mut running);
        let left = leases_the_controller_holds(control, "the running lease", &dispatched).await;

        // Port 0 gives this gateway a stated name of its own.
        let settings = RouterConfig {
            port: 0,
            ..RouterConfig::default()
        };
        let (other, asked) = stage_at(address, settings, pushed, sides, mode).await;
        let turn = || Box::pin(one_turn(&asked, &other));
        let (ahead, held) = until_one_waits(turn).await;
        assert!(ahead.is_empty(), "no request passes the load limit");

        end.send_replace(true);
        let again = keeper_under(address, name).await;

        let turned = tokio::time::timeout(WITHIN, held).await;
        let (mut passed, placed) = turned.expect("the controller tells the turn");
        assert!(placed, "the request is placed at its turn");
        let _later_sends = say_sent(&mut passed);
        let later = leases_the_controller_holds(control, "the later lease", &dispatched).await;
        assert_ne!(later, left, "the lease of the process before is gone");
        again.stop().await;
        stop.send(()).expect("the controller still serves");
    };
    let (served, ()) = tokio::join!(served, gateways);
    served.expect("the controller stops clean");
}

#[tokio::test]
async fn a_gateway_that_starts_again_gives_a_load_limit_back_the_grpc_request_it_left() {
    let mode = WorkerSelectionMode::Regular;
    Box::pin(a_gateway_that_starts_again_gives_back_the_request_it_left(
        mode,
    ))
    .await;
}

#[tokio::test]
async fn a_gateway_that_starts_again_gives_a_load_limit_back_the_grpc_pair_it_left() {
    let mode = WorkerSelectionMode::PrefillDecode;
    Box::pin(a_gateway_that_starts_again_gives_back_the_request_it_left(
        mode,
    ))
    .await;
}

#[tokio::test]
async fn a_gateway_that_starts_again_gives_a_load_limit_back_the_encode_modes_pair_it_left() {
    let mode = WorkerSelectionMode::EncodePrefillDecode;
    Box::pin(a_gateway_that_starts_again_gives_back_the_request_it_left(
        mode,
    ))
    .await;
}

fn keeping_decode_spec(wait_ms: u32) -> PolicySpec {
    let text = format!(
        r#"{{"apiVersion":"smg.policy/v1","generation":1,
            "view":{{"headers":["{SESSION_HEADER}"],"routing_key":{{"sources":[{{"header":"{SESSION_HEADER}"}}]}}}},
            "profiles":{{"p":{{"filter":["healthy"],"pick":"round-robin"}}}},
            "sessions":{{"sticky":{{"inflight_cap":65535,
                                    "rule_placed":"untold","sides":["decode"]}}}},
            "admissions":{{"batch":{{
                "load_limits":{{
                    "decode":[{{
                        "limit":1,
                        "metrics":[{{"name":"sent.requests"}}]
                    }}]
                }},
                "scheduler":{{"retry_after_s":{{"min":3,"max":3}},
                    "queues":[{{"priority":0,"size":1,"timeout_ms":{wait_ms}}}]}}}}}},
            "bindings":[{{"match":{{"model":"*"}},"plan":"pd-pair",
                "profile":{{"prefill":"p","decode":"p"}},"admission":"batch",
                "sessions":"sticky"}}]}}"#
    );
    serde_json::from_str(&text).expect("a policy spec")
}

async fn a_gateway_that_starts_again_gives_back_the_decode_a_sessions_rule_kept(
    mode: WorkerSelectionMode,
) {
    use crate::app_context::worker_follower_tests::{
        dispatched_whole, front_that_ends, keeper_under, leases_the_controller_holds,
    };
    const PREFILL: &str = "grpc://127.0.0.1:8433";
    const DECODES: [&str; 2] = ["grpc://127.0.0.1:8434", "grpc://127.0.0.1:8435"];
    const TOLD: usize = 1 + DECODES.len();
    const KEY: &str = "talk-07";

    let spec = keeping_decode_spec(60_000);
    let pushed = spec.digest().expect("the spec's digest");
    let BoundOver {
        controller,
        address,
        control,
        _spec,
    } = bound_over(&spec).await;
    let mut readiness = controller.readiness();
    let (store, holder) = (controller.store(), controller.workers());
    let (stop, stopped) = oneshot::channel::<()>();
    let served = controller.serve(controller_shutdown(stopped));

    let gateways = async {
        assert_eq!(readiness.wait_for(State::Leader).await, Some(State::Leader));
        let tell = |url, role| tell_over(&store, &holder, url, role, MODEL, WireModes::GRPC);
        tell(PREFILL, Role::Prefill);
        for decode in DECODES {
            tell(decode, Role::Decode);
        }
        let dispatched = dispatched_whole(2);
        let decode_of = |ctx: &RequestContext| {
            let workers = ctx.state.workers.as_ref().expect("the stage placed it");
            let decode = workers.decode().expect("a pair's decode");
            decode.url().to_owned()
        };

        let (front, end) = front_that_ends(address).await;
        let settings = RouterConfig::default();
        let (before, stage) = stage_at(front, settings, pushed, TOLD, mode).await;
        let name = before.stated_name.clone().expect("the name it stated");
        let keyed_turn = || async {
            let mut ctx = accepted_now(&before);
            ctx.input.headers = Some(carrying(SESSION_HEADER, KEY));
            let placed = stage.execute(&mut ctx).await.is_ok();
            (ctx, placed)
        };

        let (mut first, placed) = keyed_turn().await;
        assert!(placed, "the session's first pair is placed");
        let pin = decode_of(&first);
        let first_sends = say_sent(&mut first);
        let pinned = leases_the_controller_holds(control, "the first lease", &dispatched).await;
        drop((first_sends, first));
        let ended = "the first pair's end";
        leases_the_controller_holds(control, ended, |rows| rows.is_empty().then_some(())).await;

        let (mut running, placed) = keyed_turn().await;
        assert!(placed, "the pin places the session's next pair");
        assert_eq!(decode_of(&running), pin, "the pin's decode, not the turn's");
        let _its_sends = say_sent(&mut running);
        let left = leases_the_controller_holds(control, "the kept pair's lease", &dispatched).await;
        assert_ne!(left, pinned, "a lease of its own");

        // Port 0 gives this gateway a stated name of its own.
        let settings = RouterConfig {
            port: 0,
            ..RouterConfig::default()
        };
        let (other, asked) = stage_at(address, settings, pushed, TOLD, mode).await;
        let (mut beside, placed) = one_turn(&asked, &other).await;
        assert!(placed, "the load limit has one place left");
        // Said sent and kept past the turn, so only the restart's release makes room.
        let beside_sends = say_sent(&mut beside);
        let turn = || Box::pin(one_turn(&asked, &other));
        let (ahead, held) = until_one_waits(turn).await;
        assert!(ahead.is_empty(), "no pair passes the decodes' load limit");

        end.send_replace(true);
        let again = keeper_under(address, name).await;

        let turned = tokio::time::timeout(WITHIN, held).await;
        let (mut passed, placed) = turned.expect("the controller tells the turn");
        assert!(placed, "the pair is placed at its turn");
        drop((beside_sends, beside));
        let _later_sends = say_sent(&mut passed);
        let later = leases_the_controller_holds(control, "the later lease", &dispatched).await;
        assert_ne!(later, left, "the lease of the process before is gone");
        again.stop().await;
        stop.send(()).expect("the controller still serves");
    };
    let (served, ()) = tokio::join!(served, gateways);
    served.expect("the controller stops clean");
}

#[tokio::test]
async fn a_gateway_that_starts_again_gives_a_load_limit_back_the_decode_a_sessions_rule_kept() {
    let mode = WorkerSelectionMode::PrefillDecode;
    Box::pin(a_gateway_that_starts_again_gives_back_the_decode_a_sessions_rule_kept(mode)).await;
}

fn holding_epd_spec(wait_ms: u32) -> PolicySpec {
    let mut spec = holding_spec(wait_ms, true);
    let binding = &mut spec.bindings[0];
    binding.plan = Some(PlanName::Epd);
    let Some(ProfileNames::Sides(sides)) = &mut binding.profile else {
        panic!("a pair binding names its profiles by side");
    };
    sides.insert("encode".to_owned(), "p".to_owned());
    spec
}

async fn select_at_its_turn(
    stage: &WorkerSelectionStage,
    policies: &Arc<PolicyRegistry>,
    items: &[Vec<u8>],
) -> Result<(Selected, Held), StatusCode> {
    let mut hold = placement::RequestHold::default();
    loop {
        let inputs = PlacementInputs {
            hold: Some(&hold),
            ..PlacementInputs::default()
        };
        let selected = select_held_of(stage, inputs, items, one_image(None)).await;
        let Some(turn) = placement::turn(hold, policies) else {
            break selected;
        };
        drop(selected);
        hold = turn.await.map_err(|refusal| refusal.status())?;
    }
}

#[tokio::test]
async fn an_encode_request_its_controller_holds_waits_for_its_turn() {
    let spec = holding_epd_spec(60_000);
    let pushed = spec.digest().expect("the spec's digest");
    let served = served_under(spec).await;
    let told = fleet(8970);
    for worker in &told {
        served.tell(worker.as_ref());
    }
    let (app, stage) = encode_gateway(Some(served.address)).await;
    joined(&app, 3).await;
    let engine = app.policy_registry.engine();
    let engine = engine.expect("the gateway's own engine");
    let taken = || engine.spec().digest() == Some(pushed);
    until("the controller's spec in force", taken).await;
    let [encoder, prefill, decode] = told.map(|worker| worker.url().to_owned());

    let items = [vec![7]];
    let policies = &app.policy_registry;
    let turn = || Box::pin(select_at_its_turn(&stage, policies, &items));
    let (ahead, held) = until_one_waits(turn).await;
    let mut kept = ahead.iter().flatten();
    let (first, _) = kept.next().expect("a request keeps the prefill's send");
    assert!(kept.next().is_none(), "one request keeps the one send");
    assert_eq!(first.placed, (1, 0), "the controller's answer placed it");
    assert_eq!(first.encoder, encoder, "and named its item's encoder");
    drop(ahead);
    let turned = tokio::time::timeout(WITHIN, held).await;
    let turned = turned.expect("the controller tells the turn");
    let (selected, _let_go) = turned.expect("the request is placed at its turn");
    assert_eq!(selected.placed, (1, 0), "the controller's answer places it");
    assert_eq!(selected.encoder, encoder, "its item's encoder");
    assert_eq!(selected.pair, (prefill, decode));
    served.stopped().await;
}

async fn single_under(served: &Served, url: &str) -> (Arc<AppContext>, WorkerSelectionStage) {
    use crate::app_context::worker_follower_tests::{counted_here, gateway_following};

    let (store, holder) = (&served.store, &served.holder);
    tell_over(store, holder, url, Role::Single, MODEL, WireModes::GRPC);
    let app = gateway_following(served.address, url).await;
    until("the controller's spec in force", || {
        counted_here(&app, "passed").is_some()
    })
    .await;
    let (workers, policies) = (&app.worker_registry, &app.policy_registry);
    let mode = WorkerSelectionMode::Regular;
    let stage = WorkerSelectionStage::new(Arc::clone(workers), Arc::clone(policies), mode, None);
    (app, stage)
}

async fn turn_counted(
    stage: &WorkerSelectionStage,
    ctx: &mut RequestContext,
) -> (Result<(), Response>, bool) {
    let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
    let executed = {
        let executed = stage.execute(ctx);
        let mut executed = std::pin::pin!(executed);
        let polled = std::future::poll_fn(|context| {
            metrics::with_local_recorder(&recorder, || executed.as_mut().poll(context))
        });
        polled.await
    };
    let counted = recorder.handle().render();
    let mut selections = counted
        .lines()
        .filter(|line| line.starts_with("smg_worker_selection_total{"));
    let by_controller = selections.any(|line| line.contains("policy=\"controller\""));
    (executed, by_controller)
}

#[tokio::test]
async fn a_controllers_cache_aware_pick_is_not_counted_on_the_gateways_page() {
    use metrics_exporter_prometheus::PrometheusBuilder;

    let spec = PolicySpec::preset("cache_aware").expect("cache_aware preset");
    let pushed = spec.digest().expect("the spec's digest");
    let served = served_under(spec).await;
    for url in ["grpc://127.0.0.1:8467", "grpc://127.0.0.1:8468"] {
        tell_over(
            &served.store,
            &served.holder,
            url,
            Role::Single,
            MODEL,
            WireModes::GRPC,
        );
    }
    let config = RouterConfig {
        grand_central: true,
        grand_central_address: Some(served.address.to_string()),
        grand_central_answer_wait_ms: ANSWER_WAIT_MS,
        ..RouterConfig::default()
    };
    let app = Arc::new(
        AppContext::from_config(config, 60, None, None)
            .await
            .expect("the gateway starts"),
    );
    joined(&app, 2).await;
    let engine = app
        .policy_registry
        .engine()
        .expect("the gateway's own engine");
    until("the controller's spec in force", || {
        engine.spec().digest() == Some(pushed)
    })
    .await;
    let stage = WorkerSelectionStage::new(
        Arc::clone(&app.worker_registry),
        Arc::clone(&app.policy_registry),
        WorkerSelectionMode::Regular,
        None,
    );
    let tokens: Vec<u32> = (0..256).collect();
    let recorder = PrometheusBuilder::new().build_recorder();
    placement::controller_answers_within(
        WITHIN,
        Box::pin(async {
            for _ in 0..2 {
                let mut ctx = accepted_now(&app);
                ctx.state.preparation = Some(PreparationOutput::Generate {
                    original_text: None,
                    token_ids: tokens.clone(),
                });
                let executed = {
                    let executed = stage.execute(&mut ctx);
                    let mut executed = std::pin::pin!(executed);
                    std::future::poll_fn(|context| {
                        metrics::with_local_recorder(&recorder, || executed.as_mut().poll(context))
                    })
                    .await
                };
                assert!(executed.is_ok(), "placement succeeded: {executed:?}");
                let Some(WorkerSelection::Single { worker }) = ctx.state.workers.take() else {
                    panic!("a single worker");
                };
                worker.take_count().count();
            }
        }),
    )
    .await;
    let rendered = recorder.handle().render();
    let controller_picks = rendered
        .lines()
        .find(|line| {
            line.starts_with("smg_worker_selection_total{")
                && line.contains("policy=\"controller\"")
        })
        .expect("controller picks recorded");
    assert!(
        controller_picks.ends_with(" 2"),
        "both turns answered by controller:\n{rendered}"
    );
    let gateway_selection: Vec<&str> = rendered
        .lines()
        .filter(|line| {
            line.starts_with("smg_cache_aware_policy_branch_total")
                || line.starts_with("smg_selection_decisions_total")
        })
        .collect();
    assert_eq!(
        gateway_selection,
        Vec::<&str>::new(),
        "gateway must not count controller's picks:\n{rendered}"
    );
    let controller_page = served.page().await;
    let mut controller_branches: Vec<&str> = controller_page
        .lines()
        .filter(|line| line.starts_with("smg_cache_aware_policy_branch_total"))
        .collect();
    controller_branches.sort_unstable();
    assert_eq!(
        controller_branches,
        [
            r#"smg_cache_aware_policy_branch_total{selection="engine",branch="expected_wait_fallback"} 1"#,
            r#"smg_cache_aware_policy_branch_total{selection="engine",branch="tree_match"} 1"#,
        ],
        "controller page:\n{controller_page}"
    );
    let mut controller_decisions: Vec<&str> = controller_page
        .lines()
        .filter(|line| line.starts_with("smg_selection_decisions_total"))
        .collect();
    controller_decisions.sort_unstable();
    assert_eq!(
        controller_decisions,
        [
            r#"smg_selection_decisions_total{selection="engine",outcome="deepest_holder"} 1"#,
            r#"smg_selection_decisions_total{selection="engine",outcome="miss"} 1"#,
        ],
        "controller page:\n{controller_page}"
    );
    assert!(stands(&app), "the session stood throughout");
    served.stopped().await;
}

async fn single_turn(
    stage: &WorkerSelectionStage,
    app: &AppContext,
    sized: bool,
) -> Result<bool, Refusal> {
    use crate::routers::common::rate_limit_cell::RateLimitCell;

    let mut ctx = accepted_now(app);
    if sized {
        ctx.input.rate_limit_cell = Some(Arc::new(RateLimitCell::new()));
    }
    let (executed, by_controller) = turn_counted(stage, &mut ctx).await;
    if let Err(refusal) = executed {
        assert!(ctx.state.workers.is_none(), "a refusal takes no worker");
        let code = error::extract_error_code_from_response(&refusal).to_owned();
        let hint = refusal.headers().get(RETRY_AFTER);
        let hint = hint.map(|sent| sent.to_str().expect("a number").to_owned());
        return Err((refusal.status(), code, hint));
    }
    let Some(WorkerSelection::Single { worker }) = ctx.state.workers.take() else {
        panic!("a single worker");
    };
    worker.take_count().count();
    Ok(by_controller)
}

async fn asked_until_refused(
    stage: &WorkerSelectionStage,
    app: &AppContext,
    sized: bool,
) -> (Refusal, u32, u32) {
    use crate::app_context::worker_follower_tests::counted_here;

    let (mut placed, mut by_controller, mut passed_over): (u32, u32, u32) = (0, 0, 0);
    let asked = async {
        loop {
            let refused_here = counted_here(app, "refused");
            match single_turn(stage, app, sized).await {
                Ok(controllers) => {
                    placed += 1;
                    by_controller += u32::from(controllers);
                }
                Err(_) if counted_here(app, "refused") != refused_here => {
                    passed_over += 1;
                    // A turn decided here may not yield; the sleep lets the link and timeout run.
                    tokio::time::sleep(Duration::from_millis(5)).await;
                }
                Err(refusal) => break refusal,
            }
        }
    };
    let refusal = tokio::time::timeout(WITHIN, asked).await;
    let refusal = refusal.unwrap_or_else(|_| {
        panic!(
            "timed out waiting for the limit's refusal: {placed} placed, \
             {by_controller} by the controller, {passed_over} refused here"
        )
    });
    (refusal, placed + passed_over, by_controller)
}

#[tokio::test]
async fn a_grpc_single_request_over_a_limit_its_controller_counts_is_answered_429() {
    use crate::app_context::worker_follower_tests::{limit_counted, limited_to, limits_refusal};

    const BUDGET: u32 = 3;
    let served = served_under(limited_to("requests_per_minute", BUDGET)).await;
    let (app, stage) = single_under(&served, "grpc://127.0.0.1:8441").await;

    let (refusal, asked, by_controller) = asked_until_refused(&stage, &app, false).await;
    limits_refusal(refusal);
    assert!(
        asked >= BUDGET,
        "the gateway asked the controller its budget at least: {asked} asked"
    );
    assert_eq!(
        limit_counted(served.admin, "passed").await,
        u64::from(BUDGET),
        "the controller passed its budget"
    );
    assert!(by_controller <= BUDGET, "and no ask more: {by_controller}");
    assert!(stands(&app), "the session stood throughout");

    served.stopped().await;
}

#[tokio::test]
async fn a_limit_of_tokens_its_controller_counts_charges_the_size_a_grpc_frame_states() {
    use crate::app_context::worker_follower_tests::{limit_counted, limited_to, limits_refusal};

    const SIZE: u32 = 3;
    const FIT: u32 = 2;
    const BUDGET: u32 = FIT * SIZE;
    let refill = Duration::from_secs(60) * ((FIT + 1) * SIZE - BUDGET) / BUDGET;
    assert!(refill > WITHIN, "a third grant takes only {refill:?}");
    let served = served_under(limited_to("tokens_per_minute", BUDGET)).await;
    let (app, stage) = single_under(&served, "grpc://127.0.0.1:8442").await;

    let (refusal, _, by_controller) = asked_until_refused(&stage, &app, true).await;
    limits_refusal(refusal);
    assert_eq!(limit_counted(served.admin, "passed").await, u64::from(FIT));
    assert!(by_controller <= FIT, "and no ask more: {by_controller}");
    assert!(stands(&app), "the session stood throughout");

    served.stopped().await;
}

#[tokio::test]
async fn a_regular_retry_states_its_bodys_tokens_to_its_controller() {
    use crate::{
        app_context::worker_follower_tests::{
            counted_here, limit_counted, limited_to, limits_refusal,
        },
        routers::common::rate_limit_cell::RateLimitCell,
    };

    const SIZE: u32 = 3;
    const BUDGET: u32 = 12;
    const REPORTED_IN: u32 = 15;
    const ROUNDS: u32 = 4;
    let excess = REPORTED_IN - SIZE;
    let needed = (SIZE + excess + SIZE).saturating_sub(BUDGET);
    let refill = Duration::from_secs(60) * needed / BUDGET;
    assert!(
        refill > WITHIN && refill <= Duration::from_secs(60),
        "excess prompt debt clears in {refill:?}"
    );

    let completed = placement::controller_answers_within(
        WITHIN,
        Box::pin(async {
            for _ in 0..ROUNDS {
                let served = served_under(limited_to("tokens_per_minute", BUDGET)).await;
                let first_url = "grpc://127.0.0.1:8445";
                let second_url = "grpc://127.0.0.1:8446";
                let (app, stage) = single_under(&served, first_url).await;
                tell_over(
                    &served.store,
                    &served.holder,
                    second_url,
                    Role::Single,
                    MODEL,
                    WireModes::GRPC,
                );
                joined(&app, 2).await;
                until("the controller's limit of tokens", || {
                    app.policy_registry.callers().limits_tokens()
                })
                .await;
                let idle = || {
                    served
                        .holder
                        .registry()
                        .get_all()
                        .iter()
                        .all(|w| w.load() == 0)
                };

                let mut first = accepted_now(&app);
                first.input.rate_limit_cell = Some(Arc::new(RateLimitCell::new()));
                let (executed, by_controller) = turn_counted(&stage, &mut first).await;
                executed.expect("first attempt placed");
                if !by_controller {
                    drop(first);
                    served.stopped().await;
                    continue;
                }
                assert_eq!(
                    limit_counted(served.admin, "passed").await,
                    1,
                    "first attempt spent one grant"
                );

                let mut retry = Box::new(first).into_dispatch().expect("the build");
                for engine in retry.workers.iter().flat_map(WorkerSelection::engines) {
                    placement::note_tried(&mut retry.tried, engine);
                }
                drop(retry.workers.take());
                until("the first attempt's lease to clear at the controller", idle).await;

                let plan = retained_plan(&[1, 2, 3]);
                let recorder =
                    metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
                {
                    let mut reselecting = std::pin::pin!(stage.reselect(&mut retry, &plan));
                    let polled = std::future::poll_fn(|context| {
                        metrics::with_local_recorder(&recorder, || {
                            reselecting.as_mut().poll(context)
                        })
                    });
                    polled.await.expect("retry placed without repeat charge");
                }
                let retried_workers = retry.workers.take().expect("the retry's worker");
                let counted = recorder.handle().render();
                let by_controller = counted.lines().any(|line| {
                    line.starts_with("smg_worker_selection_total{")
                        && line.contains("policy=\"controller\"")
                });
                if !by_controller {
                    drop(retried_workers);
                    served.stopped().await;
                    continue;
                }

                let guards = LoadGuards::new(&retried_workers, None);
                let end = retried_workers.end(Some(&guards));
                end.add_tokens(REPORTED_IN, 0);
                end.report(200, || true);
                drop((end, guards, retried_workers));
                until("the retry's lease to settle at the controller", idle).await;

                let refused_here = counted_here(&app, "refused");
                let refusal = match single_turn(&stage, &app, true).await {
                    Ok(true) => {
                        served.stopped().await;
                        panic!("controller passed fresh request after retry excess debit");
                    }
                    Ok(false) => {
                        served.stopped().await;
                        continue;
                    }
                    Err(_) if counted_here(&app, "refused") != refused_here => {
                        served.stopped().await;
                        continue;
                    }
                    Err(refusal) => refusal,
                };
                limits_refusal(refusal);
                assert_eq!(
                    limit_counted(served.admin, "passed").await,
                    1,
                    "retry was not charged again and its excess prompt debit exhausted the budget"
                );
                assert!(stands(&app), "the session stood throughout");
                served.stopped().await;
                return true;
            }
            false
        }),
    )
    .await;
    assert!(
        completed,
        "controller decided a full round within {ROUNDS} attempts"
    );
}

#[tokio::test]
async fn an_encode_request_is_charged_once_in_a_limit_its_controller_counts() {
    use crate::app_context::worker_follower_tests::limit_counted;

    let limits =
        serde_json::json!([{ "by": "admission", "requests_per_minute": 64, "mode": "enforce" }]);
    let document = placement::hold::limited_spec(picking_the_decode_later(), limits);
    let served = served_under(document).await;
    let encoder = fit(9190, WorkerType::Encode);
    let prefill = fit(9191, WorkerType::Prefill);
    let decodes = [heard_decode().await, heard_decode().await];
    served.tell(encoder.as_ref());
    let rows = [&prefill, &decodes[0], &decodes[1]].map(|worker| served.tell(worker.as_ref()));
    let (app, stage) = encode_gateway(Some(served.address)).await;
    following_later(&app, 4).await;
    let own = [&decodes[0], &decodes[1]].map(|decode| {
        let own = app.worker_registry.get_by_url(decode.url());
        own.expect("the gateway follows the decode")
    });
    for decode in &own {
        let client = get_backend_client(decode.as_ref()).await;
        assert!(
            matches!(client, Ok(Some(_))),
            "the decode's client connects"
        );
    }
    let asking = asking(&stage);
    let routing = routing_of("conversation-12_t1");
    let ledger = AttemptLedger::default();
    let read = || rows.map(|row| served.counted_on(row));

    let start = limit_counted(served.admin, "passed").await;
    let (mut asked, mut placed) = (0, 0);
    let turn = async {
        loop {
            until("the controller's counts to stand at none", || {
                read() == [0, 0, 0]
            })
            .await;
            asked += 1;
            let selected = select_held(&stage, &[vec![7]], one_image(None), None).await;
            let Ok((selected, held)) = selected else {
                tokio::time::sleep(Duration::from_millis(5)).await;
                continue;
            };
            if selected.placed.0 == 0 {
                tokio::time::sleep(Duration::from_millis(5)).await;
                continue;
            }
            placed += 1;
            let charged = limit_counted(served.admin, "passed").await;
            assert!(
                (start + placed..=start + asked).contains(&charged),
                "each request is charged once: {charged} of {placed} placed and {asked} asked"
            );
            let (workers, prefill) = turn_of(held);
            let first = chosen_decode(&workers);
            let request = request_again(&routing, &ledger, wire_of(&workers));
            let _sent = prefill.sent();
            let mut guards = LoadGuards::behind_prefill(&workers, None, 1);
            let wait = stage.ask_decode(&asking, &request, first);
            let answered = wait.expect("a decode that stands chosen is owed a call");
            let answered = answered.await;
            let issued = read();
            guards.map_decode(|ahead| {
                let (_, guard) = stage.decode_placed(&asking, &request, first, ahead, answered);
                guard
            });
            if !issued[1..].contains(&1) {
                continue;
            }
            let behind = limit_counted(served.admin, "passed").await;
            assert_eq!(behind, charged, "the decode's call is charged nowhere");
            break;
        }
    };
    let turn = tokio::time::timeout(WITHIN, turn).await;
    turn.unwrap_or_else(|_| panic!("timed out waiting for a turn its controller decides"));
    until("the request's end to leave the controller's counts", || {
        read() == [0, 0, 0]
    })
    .await;
    assert!(stands(&app), "the session stood throughout");

    served.stopped().await;
}

fn stage_under(
    served: &Served,
    settings: RouterConfig,
    pushed: Digest,
    told: usize,
    mode: WorkerSelectionMode,
) -> impl Future<Output = (AppContext, WorkerSelectionStage)> {
    stage_at(served.address, settings, pushed, told, mode)
}

async fn stage_at(
    address: SocketAddr,
    settings: RouterConfig,
    pushed: Digest,
    told: usize,
    mode: WorkerSelectionMode,
) -> (AppContext, WorkerSelectionStage) {
    let config = RouterConfig {
        grand_central: true,
        grand_central_address: Some(address.to_string()),
        ..settings
    };
    let app = AppContext::from_config(config, 60, None, None).await;
    let app = app.expect("the gateway starts");
    joined(&app, told).await;
    let engine = app.policy_registry.engine().expect("the engine runs");
    let taken = || engine.spec().digest() == Some(pushed);
    until("the controller's spec in force", taken).await;
    let (workers, policies) = (&app.worker_registry, &app.policy_registry);
    let stage = WorkerSelectionStage::new(Arc::clone(workers), Arc::clone(policies), mode, None);
    (app, stage)
}

fn binding_the_bands_over_default(pair: bool) -> PolicySpec {
    let plan = if pair {
        r#""plan":"pd-pair","profile":{"prefill":"p","decode":"p"}"#
    } else {
        r#""profile":"p""#
    };
    let text = format!(
        r#"{{"apiVersion":"smg.policy/v1","generation":1,
            "tenants":{{"*":{{"max_priority":200}}}},
            "profiles":{{"p":{{"filter":["healthy"],"pick":"round-robin"}}}},
            "bindings":[{{"match":{{"model":"*","priority":{{"min":1}}}},{plan}}}]}}"#
    );
    serde_json::from_str(&text).expect("a policy spec")
}

fn count_sent(workers: &WorkerSelection, ahead: Option<PrefillAhead>) {
    match ahead {
        Some(mut ahead) => ahead.take_count().count(),
        None => workers.take_count().count(),
    }
}

async fn turned(
    stage: &WorkerSelectionStage,
    mut ctx: RequestContext,
) -> Result<bool, (StatusCode, String)> {
    let (executed, by_controller) = turn_counted(stage, &mut ctx).await;
    match executed {
        Ok(()) => {
            let workers = ctx.state.workers.as_ref().expect("the stage placed it");
            count_sent(workers, ctx.state.pd_prefill_guard.take());
            Ok(by_controller)
        }
        Err(refusal) => {
            assert!(ctx.state.workers.is_none(), "a refusal takes no worker");
            let code = error::extract_error_code_from_response(&refusal).to_owned();
            Err((refusal.status(), code))
        }
    }
}

async fn turn_in_class(
    stage: &WorkerSelectionStage,
    app: &AppContext,
    caller: bool,
    class: Option<&'static str>,
) -> Result<bool, (StatusCode, String)> {
    let mut ctx = accepted_now(app);
    if !caller {
        ctx.input.tenant_request_meta = None;
    }
    ctx.input.headers = class.map(headers_asking);
    turned(stage, ctx).await
}

#[derive(Clone, Copy)]
enum Asker {
    Nobody,
    Tenant(&'static str),
    Carrying(&'static str),
    Keyed(&'static str),
}

const CANARY_HEADER: &str = "x-canary";

const SESSION_HEADER: &str = "x-session";

/// A share is drawn by the session's key alone, so under `percent: 50` this key is taken at every
/// run and at every controller replica, and those of [`LEFT`] are not.
const TAKEN: &str = "talk-01";

const LEFT: [&str; 2] = ["talk-00", "talk-03"];

fn carrying(name: &'static str, value: &'static str) -> HeaderMap {
    let mut carried = HeaderMap::new();
    carried.insert(name, HeaderValue::from_static(value));
    carried
}

async fn turn_as(
    stage: &WorkerSelectionStage,
    app: &AppContext,
    asker: Asker,
) -> Result<bool, (StatusCode, String)> {
    let (caller, headers) = match asker {
        Asker::Nobody => (None, None),
        Asker::Tenant(key) => (Some(TenantRequestMeta::new(TenantKey::new(key))), None),
        Asker::Carrying(value) => (None, Some(carrying(CANARY_HEADER, value))),
        Asker::Keyed(key) => (None, Some(carrying(SESSION_HEADER, key))),
    };
    let mut ctx = accepted_now(app);
    ctx.input.tenant_request_meta = caller;
    ctx.input.headers = headers;
    if stage.mode == WorkerSelectionMode::EncodePrefillDecode {
        ctx.state.multimodal_intermediate = Some(image_intermediate(None));
    }
    turned(stage, ctx).await
}

async fn a_request_is_taken_by_the_binding_its_band_names(mode: WorkerSelectionMode) {
    let pair = !matches!(mode, WorkerSelectionMode::Regular);
    let spec = binding_the_bands_over_default(pair);
    let pushed = spec.digest().expect("the spec's digest");
    let served = served_under(spec).await;
    let tell = |url, role| {
        let (store, holder) = (&served.store, &served.holder);
        tell_over(store, holder, url, role, MODEL, WireModes::GRPC);
    };
    if pair {
        tell("grpc://127.0.0.1:8482", Role::Prefill);
        tell("grpc://127.0.0.1:8483", Role::Decode);
    } else {
        tell("grpc://127.0.0.1:8481", Role::Single);
    }
    let told = if pair { 2 } else { 1 };
    let (app, stage) = stage_under(&served, RouterConfig::default(), pushed, told, mode).await;
    let turn = |caller, class| turn_in_class(&stage, &app, caller, class);

    let mut last = None;
    let theirs = async {
        loop {
            let placed = turn(true, Some("interactive")).await;
            if placed == Ok(true) {
                break;
            }
            last = Some(placed);
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    };
    let theirs = tokio::time::timeout(WITHIN, theirs).await;
    assert!(
        theirs.is_ok(),
        "its controller places the band: last {last:?}"
    );
    let unbound = Err((StatusCode::NOT_IMPLEMENTED, NO_PLAN_BOUND_CODE.to_owned()));
    for caller in [true, false] {
        for class in ["interactive", "system"] {
            let placed = turn(caller, Some(class)).await;
            assert!(
                placed.is_ok(),
                "a caller: {caller}, under {class}: {placed:?}"
            );
        }
        for class in [None, Some("bulk")] {
            let refused = turn(caller, class).await;
            assert_eq!(refused, unbound, "a caller: {caller}, under {class:?}");
        }
    }
    assert!(stands(&app), "the session stood throughout");

    served.stopped().await;
}

#[tokio::test]
async fn a_single_request_under_a_controller_is_taken_by_the_binding_its_band_names() {
    let mode = WorkerSelectionMode::Regular;
    Box::pin(a_request_is_taken_by_the_binding_its_band_names(mode)).await;
}

#[tokio::test]
async fn a_pair_under_a_controller_is_taken_by_the_binding_its_band_names() {
    let mode = WorkerSelectionMode::PrefillDecode;
    Box::pin(a_request_is_taken_by_the_binding_its_band_names(mode)).await;
}

fn counting_to(amount: u32) -> PolicySpec {
    let document = PolicySpec::preset("round_robin").expect("a stock preset");
    let limits = serde_json::json!([
        { "by": "admission", "requests_per_minute": amount, "mode": "count-only" }
    ]);
    placement::hold::limited_spec(document, limits)
}

async fn asked_once(
    stage: &WorkerSelectionStage,
    app: &AppContext,
    asker: Asker,
    asked: &mut u64,
) -> bool {
    let placed = turn_as(stage, app, asker).await;
    *asked += 1;
    assert!(placed.is_ok(), "ask {asked} is refused: {placed:?}");
    let answered = placed == Ok(true);
    if !answered {
        // A turn decided here may not yield; the sleep lets the link and timeout run.
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    answered
}

async fn asked_until_answered(
    stage: &WorkerSelectionStage,
    app: &AppContext,
    wanted: u64,
    mut asker: impl FnMut() -> Asker,
) -> u64 {
    let (mut asked, mut answered) = (0_u64, 0_u64);
    let all = async {
        while answered < wanted {
            let placed = asked_once(stage, app, asker(), &mut asked).await;
            answered += u64::from(placed);
        }
    };
    let all = tokio::time::timeout(WITHIN, all).await;
    assert!(
        all.is_ok(),
        "its controller answers {wanted} asks: {answered} of {asked} asked"
    );
    asked
}

#[tokio::test]
async fn a_limit_its_controller_counts_under_count_only_refuses_no_grpc_request() {
    use crate::app_context::worker_follower_tests::limit_counted;

    const BUDGET: u32 = 3;
    // Past the budget and the one refill (one in 20 s) that fits in `WITHIN`.
    const ANSWERED: u64 = 5;
    let served = served_under(counting_to(BUDGET)).await;
    let (app, stage) = single_under(&served, "grpc://127.0.0.1:8444").await;

    let asked = asked_until_answered(&stage, &app, ANSWERED, || Asker::Nobody).await;
    let passed = limit_counted(served.admin, "passed").await;
    let would = limit_counted(served.admin, "would-refuse").await;
    assert!(passed >= u64::from(BUDGET), "the budget's room: {passed}");
    assert!(
        would >= 1,
        "a request behind the budget is counted: {would}"
    );
    assert!(
        (ANSWERED..=asked).contains(&(passed + would)),
        "each request is counted once: {passed} and {would} of {asked} asked"
    );
    let refused = limit_counted(served.admin, "refused").await;
    assert_eq!(refused, 0, "none is refused");
    assert!(stands(&app), "the session stood throughout");

    served.stopped().await;
}

fn shadowed() -> PolicySpec {
    let text = r#"{"apiVersion":"smg.policy/v1","generation":1,
        "profiles":{"live":{"filter":["healthy"],"pick":"round-robin"},
                    "next":{"filter":["healthy"],"pick":"round-robin"}},
        "bindings":[{"match":{"model":"*"},"profile":"live","compare":"next"}]}"#;
    serde_json::from_str(text).expect("a policy spec")
}

#[tokio::test]
async fn a_shadow_of_its_controllers_spec_is_decided_beside_each_grpc_ask() {
    const AGREED: u64 = 5;
    let spec = shadowed();
    let pushed = spec.digest().expect("the spec's digest");
    let served = served_under(spec).await;
    let (store, holder) = (&served.store, &served.holder);
    let url = "grpc://127.0.0.1:8445";
    tell_over(store, holder, url, Role::Single, MODEL, WireModes::GRPC);
    let mode = WorkerSelectionMode::Regular;
    let (app, stage) = stage_under(&served, RouterConfig::default(), pushed, 1, mode).await;

    let (mut asked, mut answered) = (0_u64, 0_u64);
    let mut page = String::new();
    let agreed = async {
        while shadows_in(&page, Some("agreed")) < AGREED {
            if asked_once(&stage, &app, Asker::Nobody, &mut asked).await {
                answered += 1;
                page = served.page().await;
            }
        }
    };
    let agreed = tokio::time::timeout(WITHIN, agreed).await;
    let all = shadows_in(&page, None);
    assert!(
        agreed.is_ok(),
        "the page tells {AGREED} shadows that agreed: {all} of {answered} answered, {asked} asked"
    );
    assert!(
        (answered..=asked).contains(&all),
        "one shadow for each request its controller decides: {all} of {asked} asked"
    );
    let apart = shadows_in(&page, Some("other-target")) + shadows_in(&page, Some("other-outcome"));
    assert_eq!(apart, 0, "the twin picks the live profile's worker");
    assert!(stands(&app), "the session stood throughout");

    served.stopped().await;
}

#[derive(Clone, Copy)]
enum Draw {
    Tenants,
    Header,
    Share,
}

impl Draw {
    fn rule(self) -> serde_json::Value {
        match self {
            Self::Tenants => serde_json::json!({ "tenants": [OWN_TENANT] }),
            Self::Header => serde_json::json!({
                "header": { "name": CANARY_HEADER, "values": ["on"] },
            }),
            Self::Share => serde_json::json!({ "percent": 50 }),
        }
    }

    fn viewed_in(self, spec: &mut serde_json::Value) {
        let listed = |header: &str| serde_json::json!({ "headers": [header] });
        match self {
            Self::Tenants => spec["tenants"][OWN_TENANT] = serde_json::json!({}),
            Self::Header => spec["view"] = listed(CANARY_HEADER),
            Self::Share => {
                spec["view"] = listed(SESSION_HEADER);
                let keyed = serde_json::json!({ "sources": [{ "header": SESSION_HEADER }] });
                spec["view"]["routing_key"] = keyed;
            }
        }
    }

    fn own(self) -> Asker {
        match self {
            Self::Tenants => Asker::Tenant(OWN_TENANT),
            Self::Header => Asker::Carrying("on"),
            Self::Share => Asker::Keyed(TAKEN),
        }
    }

    fn other(self, turn: u32) -> Asker {
        match (self, turn % 2 == 1) {
            (Self::Share, odd) => Asker::Keyed(LEFT[usize::from(odd)]),
            (_, false) => Asker::Nobody,
            (Self::Tenants, true) => Asker::Tenant("auth:third"),
            (Self::Header, true) => Asker::Carrying("off"),
        }
    }
}

fn canaried(by: Draw) -> PolicySpec {
    let in_turn = || serde_json::json!({ "filter": ["healthy"], "pick": "round-robin" });
    let mut canary = by.rule();
    canary["profile"] = "next".into();
    let mut spec = serde_json::json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "profiles": { "live": in_turn(), "next": in_turn(), "twin": in_turn() },
        "bindings": [{
            "match": { "model": "*" },
            "profile": "live",
            "compare": "twin",
            "canary": canary,
        }],
    });
    by.viewed_in(&mut spec);
    serde_json::from_value(spec).expect("a policy spec")
}

async fn a_canary_takes_its_own_requests(by: Draw, port: u16) {
    const ANSWERED: u64 = 4;
    let spec = canaried(by);
    let pushed = spec.digest().expect("the spec's digest");
    let served = served_under(spec).await;
    let (store, holder) = (&served.store, &served.holder);
    let url = format!("grpc://127.0.0.1:{port}");
    tell_over(store, holder, &url, Role::Single, MODEL, WireModes::GRPC);
    let mode = WorkerSelectionMode::Regular;
    let (app, stage) = stage_under(&served, RouterConfig::default(), pushed, 1, mode).await;

    asked_until_answered(&stage, &app, ANSWERED, || by.own()).await;
    let beside = shadows_in(&served.page().await, None);
    assert_eq!(beside, 0, "no shadow beside the canary's own requests");

    let mut turns = 0_u32;
    let others = || {
        turns += 1;
        by.other(turns)
    };
    let asked = asked_until_answered(&stage, &app, ANSWERED, others).await;
    let page = served.page().await;
    let all = shadows_in(&page, None);
    assert!(
        (ANSWERED..=asked).contains(&all),
        "one shadow for each other request its controller decides: {all} of {asked} asked"
    );
    let apart = shadows_in(&page, Some("other-target")) + shadows_in(&page, Some("other-outcome"));
    assert_eq!(apart, 0, "the twin picks the live profile's worker");
    assert!(stands(&app), "the session stood throughout");

    served.stopped().await;
}

#[tokio::test]
async fn a_canary_by_tenants_of_its_controllers_spec_takes_its_tenants_grpc_requests() {
    Box::pin(a_canary_takes_its_own_requests(Draw::Tenants, 8446)).await;
}

#[tokio::test]
async fn a_canary_by_a_header_of_its_controllers_spec_takes_the_grpc_requests_that_carry_it() {
    Box::pin(a_canary_takes_its_own_requests(Draw::Header, 8457)).await;
}

fn pair_shadowed_by_side(epd: bool, canary: Option<Draw>) -> PolicySpec {
    let mut spec = shadowed_pair(epd, canary.map(Draw::rule));
    if let Some(by) = canary {
        by.viewed_in(&mut spec);
    }
    serde_json::from_value(spec).expect("a policy spec")
}

async fn pair_stage_under(
    mode: WorkerSelectionMode,
    canary: Option<Draw>,
    port: u16,
) -> (Served, AppContext, WorkerSelectionStage) {
    let epd = mode == WorkerSelectionMode::EncodePrefillDecode;
    let spec = pair_shadowed_by_side(epd, canary);
    let pushed = spec.digest().expect("the spec's digest");
    let served = served_under(spec).await;
    let (settings, told) = if epd {
        for worker in fleet(port) {
            served.tell(worker.as_ref());
        }
        (encode_config(None), 3)
    } else {
        let (store, holder) = (&served.store, &served.holder);
        for (port, role) in (port..).zip([Role::Prefill, Role::Decode]) {
            let url = format!("grpc://127.0.0.1:{port}");
            tell_over(store, holder, &url, role, MODEL, WireModes::GRPC);
        }
        (RouterConfig::default(), 2)
    };
    let (app, stage) = stage_under(&served, settings, pushed, told, mode).await;
    (served, app, stage)
}

async fn each_sides_shadow_is_decided_beside_each_pair(mode: WorkerSelectionMode, port: u16) {
    const AGREED: u64 = 5;
    let (served, app, stage) = Box::pin(pair_stage_under(mode, None, port)).await;

    let (mut asked, mut answered) = (0_u64, 0_u64);
    let mut page = String::new();
    let agreed = |page: &str| SIDES.map(|side| side_shadows_in(page, side, Some("agreed")));
    let each_agreed = async {
        while agreed(&page).into_iter().any(|told| told < AGREED) {
            if asked_once(&stage, &app, Asker::Nobody, &mut asked).await {
                answered += 1;
                page = served.page().await;
            }
        }
    };
    let each_agreed = tokio::time::timeout(WITHIN, each_agreed).await;
    assert!(
        each_agreed.is_ok(),
        "the page tells {AGREED} shadows that agreed on each side: {:?} of {answered} answered, {asked} asked",
        agreed(&page)
    );
    each_side_is_shadowed(&page, answered, asked);
    assert!(stands(&app), "the session stood throughout");

    served.stopped().await;
}

#[tokio::test]
async fn each_sides_shadow_of_its_controllers_spec_is_decided_beside_each_grpc_pair() {
    let mode = WorkerSelectionMode::PrefillDecode;
    Box::pin(each_sides_shadow_is_decided_beside_each_pair(mode, 8447)).await;
}

#[tokio::test]
async fn each_sides_shadow_of_its_controllers_spec_is_decided_beside_each_encode_request() {
    let mode = WorkerSelectionMode::EncodePrefillDecode;
    Box::pin(each_sides_shadow_is_decided_beside_each_pair(mode, 8451)).await;
}

async fn a_canary_takes_its_own_pairs_whole(mode: WorkerSelectionMode, by: Draw, port: u16) {
    const ANSWERED: u64 = 4;
    let (served, app, stage) = Box::pin(pair_stage_under(mode, Some(by), port)).await;

    asked_until_answered(&stage, &app, ANSWERED, || by.own()).await;
    let page = served.page().await;
    let beside = SIDES.map(|side| side_shadows_in(&page, side, None));
    assert_eq!(beside, [0, 0], "no shadow beside the canary's own pairs");

    let mut turns = 0_u32;
    let others = || {
        turns += 1;
        by.other(turns)
    };
    let asked = asked_until_answered(&stage, &app, ANSWERED, others).await;
    each_side_is_shadowed(&served.page().await, ANSWERED, asked);
    assert!(stands(&app), "the session stood throughout");

    served.stopped().await;
}

#[tokio::test]
async fn a_canary_by_tenants_of_its_controllers_spec_takes_its_tenants_grpc_pairs() {
    let (mode, by) = (WorkerSelectionMode::PrefillDecode, Draw::Tenants);
    Box::pin(a_canary_takes_its_own_pairs_whole(mode, by, 8449)).await;
}

#[tokio::test]
async fn a_canary_by_tenants_of_its_controllers_spec_takes_its_tenants_encode_requests() {
    let (mode, by) = (WorkerSelectionMode::EncodePrefillDecode, Draw::Tenants);
    Box::pin(a_canary_takes_its_own_pairs_whole(mode, by, 8454)).await;
}

#[tokio::test]
async fn a_canary_by_a_header_of_its_controllers_spec_takes_the_grpc_pairs_that_carry_it() {
    let (mode, by) = (WorkerSelectionMode::PrefillDecode, Draw::Header);
    Box::pin(a_canary_takes_its_own_pairs_whole(mode, by, 8458)).await;
}

#[tokio::test]
async fn a_canary_by_a_header_of_its_controllers_spec_takes_the_encode_requests_that_carry_it() {
    let (mode, by) = (WorkerSelectionMode::EncodePrefillDecode, Draw::Header);
    Box::pin(a_canary_takes_its_own_pairs_whole(mode, by, 8460)).await;
}

#[tokio::test]
async fn a_canary_by_percent_of_its_controllers_spec_takes_a_sessions_grpc_pairs_or_none() {
    let (mode, by) = (WorkerSelectionMode::PrefillDecode, Draw::Share);
    Box::pin(a_canary_takes_its_own_pairs_whole(mode, by, 8464)).await;
}

#[tokio::test]
async fn a_canary_by_percent_of_its_controllers_spec_takes_a_sessions_encode_requests_or_none() {
    let (mode, by) = (WorkerSelectionMode::EncodePrefillDecode, Draw::Share);
    Box::pin(a_canary_takes_its_own_pairs_whole(mode, by, 8466)).await;
}

#[tokio::test]
async fn a_controller_encode_decision_carries_encoder_overload_lift_beside_pair_liveness_lift() {
    use smg_worker::identity::basic::StallReason;

    use crate::routers::common::placement::tests::{liveness_fallbacks, overload_fallbacks};

    let document = PolicySpec::epd_presets("round_robin", "round_robin", "round_robin")
        .expect("the encode presets");
    let pushed = document.digest().expect("the spec's digest");
    let served = served_under(document).await;
    let [encoder_local, prefill_local, decode_local] = fleet(8470);
    let encoder_id = served.tell(encoder_local.as_ref());
    let _prefill_id = served.tell(prefill_local.as_ref());
    let decode_id = served.tell(decode_local.as_ref());
    let (app, stage) = encode_gateway(Some(served.address)).await;
    joined(&app, 3).await;
    let engine = app.policy_registry.engine().expect("the gateway's engine");
    until("the controller's spec in force", || {
        engine.spec().digest() == Some(pushed)
    })
    .await;

    let controller_worker = |id| {
        let object = served.holder.object(id).expect("controller holds row");
        served
            .holder
            .registry()
            .get(&object)
            .expect("controller worker stands")
    };
    let encoder = controller_worker(encoder_id);
    let decode = controller_worker(decode_id);

    let cases = [
        ("pair liveness + encoder overload", true, false, true, 1, 1),
        ("pair liveness only", true, false, false, 0, 1),
        ("encoder overload only", false, false, true, 1, 0),
        ("pair overload + encoder overload", false, true, true, 1, 0),
    ];
    for (label, decode_stalled, decode_over, encode_over, want_overload, want_liveness) in cases {
        decode
            .runtime_state()
            .expect("controller worker runtime")
            .note_engine_stall(decode_stalled);
        decode.set_stall(decode_stalled.then_some(StallReason::Wedged));
        served
            .holder
            .registry()
            .set_worker_overloaded(&decode, decode_over);
        served
            .holder
            .registry()
            .set_worker_overloaded(&encoder, encode_over);

        let items = [vec![7]];
        let demand = one_image(None);
        let inputs = PlacementInputs::default();
        let (placed, rendered) = tokio::time::timeout(WITHIN, async {
            loop {
                let recorder =
                    metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
                let pictured = || {
                    let mut stated = EncodeStated::default();
                    stated.media.images = 1;
                    stated
                };
                let admitted = stage.admit_encode_prefill_decode_workers(
                    MODEL,
                    || inputs,
                    None,
                    &items,
                    demand,
                    pictured,
                );
                let mut admitted = std::pin::pin!(admitted);
                let polled = std::future::poll_fn(|context| {
                    metrics::with_local_recorder(&recorder, || admitted.as_mut().poll(context))
                });
                if let Ok(_held) = polled.await {
                    let rendered = recorder.handle().render();
                    let controller_picks = rendered
                        .lines()
                        .filter(|line| {
                            line.starts_with("smg_worker_selection_total{")
                                && line.contains("worker_type=\"prefill\"")
                                && line.contains("policy=\"controller\"")
                        })
                        .filter_map(|line| line.rsplit(' ').next()?.parse::<u64>().ok())
                        .sum::<u64>();
                    if controller_picks > 0 {
                        break (controller_picks, rendered);
                    }
                }
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        })
        .await
        .unwrap_or_else(|_| panic!("{label}: timed out waiting for controller placement"));

        assert_eq!(placed, 1, "{label}: expected one controller placement");
        assert_eq!(
            overload_fallbacks(&rendered),
            want_overload,
            "{label}: overload fallback count"
        );
        assert_eq!(
            liveness_fallbacks(&rendered),
            want_liveness,
            "{label}: liveness fallback count"
        );
    }
    assert!(stands(&app), "the session stood throughout");
    served.stopped().await;
}

#[tokio::test]
async fn a_controller_after_prefill_epd_decode_does_not_double_count_encoder_overload() {
    use smg_worker::identity::basic::StallReason;

    use crate::routers::common::placement::tests::{liveness_fallbacks, overload_fallbacks};

    let served = served_under(picking_the_decode_later()).await;
    let [encoder_local, prefill_local, decode_local] = fleet(8474);
    let encoder_id = served.tell(encoder_local.as_ref());
    let prefill_id = served.tell(prefill_local.as_ref());
    let decode_id = served.tell(decode_local.as_ref());
    let (app, stage) = encode_gateway(Some(served.address)).await;
    following_later(&app, 3).await;

    let controller_worker = |id| {
        let object = served.holder.object(id).expect("controller holds row");
        served
            .holder
            .registry()
            .get(&object)
            .expect("controller worker stands")
    };
    let encoder = controller_worker(encoder_id);
    let decode = controller_worker(decode_id);
    let asking = asking(&stage);
    let routing = routing_of("epd-after-prefill-overload");
    let ledger = AttemptLedger::default();

    for encode_over in [false, true] {
        until("controller counts clear", || {
            served.counted_on(prefill_id) == 0 && served.counted_on(decode_id) == 0
        })
        .await;
        decode
            .runtime_state()
            .expect("controller worker runtime")
            .note_engine_stall(true);
        decode.set_stall(Some(StallReason::Wedged));
        served
            .holder
            .registry()
            .set_worker_overloaded(&decode, false);
        served
            .holder
            .registry()
            .set_worker_overloaded(&encoder, encode_over);

        let items = [vec![7]];
        let demand = one_image(None);
        let inputs = PlacementInputs::default();
        let (held, recorder) = tokio::time::timeout(WITHIN, async {
            loop {
                let recorder =
                    metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
                let pictured = || {
                    let mut stated = EncodeStated::default();
                    stated.media.images = 1;
                    stated
                };
                let admitted = stage.admit_encode_prefill_decode_workers(
                    MODEL,
                    || inputs,
                    None,
                    &items,
                    demand,
                    pictured,
                );
                let mut admitted = std::pin::pin!(admitted);
                let polled = std::future::poll_fn(|context| {
                    metrics::with_local_recorder(&recorder, || admitted.as_mut().poll(context))
                });
                if let Ok(held) = polled.await {
                    let rendered = recorder.handle().render();
                    let controller_picks = rendered
                        .lines()
                        .filter(|line| {
                            line.starts_with("smg_worker_selection_total{")
                                && line.contains("worker_type=\"prefill\"")
                                && line.contains("policy=\"controller\"")
                        })
                        .filter_map(|line| line.rsplit(' ').next()?.parse::<u64>().ok())
                        .sum::<u64>();
                    if controller_picks > 0 {
                        break (held, recorder);
                    }
                }
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        })
        .await
        .unwrap_or_else(|_| {
            panic!("encode_over={encode_over}: timed out waiting for controller placement")
        });

        let before = recorder.handle().render();
        assert_eq!(
            overload_fallbacks(&before),
            u64::from(encode_over),
            "encode_over={encode_over}: before decode_placed overload"
        );
        assert_eq!(
            liveness_fallbacks(&before),
            1,
            "encode_over={encode_over}: before decode_placed liveness"
        );

        let (workers, prefill) = turn_of(held);
        let first = chosen_decode(&workers);
        let request = request_again(&routing, &ledger, wire_of(&workers));

        decode
            .runtime_state()
            .expect("controller worker runtime")
            .note_engine_stall(false);
        decode.set_stall(None);
        served
            .holder
            .registry()
            .set_worker_overloaded(&decode, true);

        let sent = prefill.sent();
        let mut guards = LoadGuards::behind_prefill(&workers, None, 1);
        let not_held = |page: &str| {
            counted_in(
                page,
                "smg_grand_central_decide_busy_total{",
                &["reason=\"decode_prefill_not_held\""],
            )
        };
        let ask = placement::controller_answers_within(WITHIN, async {
            loop {
                let page_before = served.page().await;
                let wait = stage.ask_decode(&asking, &request, first);
                let asked = wait.expect("chosen decode is owed a call").await;
                let booked = served.counted_on(decode_id);
                guards.map_decode(|ahead| {
                    metrics::with_local_recorder(&recorder, || {
                        let (moved, guard) =
                            stage.decode_placed(&asking, &request, first, ahead, asked);
                        assert!(moved.is_none());
                        guard
                    })
                });
                if booked == 0 {
                    let page_after = served.page().await;
                    if not_held(&page_after) > not_held(&page_before) {
                        tokio::time::sleep(Duration::from_millis(5)).await;
                        continue;
                    }
                }
                assert_eq!(
                    booked, 1,
                    "encode_over={encode_over}: controller decided the decode"
                );
                break;
            }
        });
        tokio::time::timeout(WITHIN, ask).await.unwrap_or_else(|_| {
            panic!("encode_over={encode_over}: controller heard the prefill send and answered")
        });

        let after = recorder.handle().render();
        assert_eq!(
            overload_fallbacks(&after),
            1,
            "encode_over={encode_over}: after decode_placed overload"
        );
        assert_eq!(
            liveness_fallbacks(&after),
            1,
            "encode_over={encode_over}: after decode_placed liveness"
        );
        drop((guards, sent, workers));
    }
    assert!(stands(&app), "the session stood throughout");
    served.stopped().await;
}
