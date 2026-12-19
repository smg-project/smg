//! Before admission the gateway asks its controller for a pair and an encoder.
//! A timeout means a local pick at admission or keeping the original decode after prefill.
//!
//! Under a spec whose `epd` bindings name a decode profile each, the
//! controller decodes a request by its own binding's profile, or by the
//! profile the request names.
//!
//! Under a spec whose bindings name a sessions rule each, beside a match on
//! the request, the controller places a request by the key of its own
//! binding, which the gateway's ask states: the decode of an encode request
//! and of a pair of the pair mode, and a single request's worker.
//!
//! A request that an admission holds waits in the stage under a
//! controller's address too, in each of the stage's modes.
//! A gateway that starts again under its name gives its controller's load
//! limit back the request that its process before left, in each of them.
//! A pair's decode that a sessions rule kept from its profile goes back to
//! the decodes' load limit so.
//!
//! A retry states its attempt to the controller, off the engines it tried.
//! The controller steps it aside from the pair it names, and judges a
//! request for an admission at its first attempt alone.
//!
//! The engine reads the priority header of a single request or a pair and
//! states its band to the controller, which finds the binding by it.
//!
//! A limit of the controller's spec under `count-only` refuses no request:
//! the controller counts what the limit would refuse.
//!
//! A shadow of the controller's spec is decided beside each request the
//! controller decides: it counts each shadow decision.
//!
//! A canary by `tenants` of the controller's spec takes its tenant's
//! requests and no others: the binding's shadow counts the others alone.
//!
//! Each side of a pair is shadowed beside each pair the controller decides,
//! and a canary by `tenants` takes its tenant's pairs whole: a pair's own
//! request's, and an encode request's.
//!
//! A canary by a header takes the requests that carry it, as one by
//! `tenants` takes its tenant's. A canary by `percent` takes a session's
//! requests whole or not at all: its share is drawn by the session's key.
//!
//! The cases stand on the two targets that build a controller.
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
    },
    *,
};
use crate::{
    app_context::{
        worker_follower_tests::{
            after_answer_wait, controller_config, counted_in, each_side_is_shadowed,
            gateway_no_controller_answers, hold_controller, placed_without_controller,
            proven_from_its_first_lead, shadowed_pair, shadows_in, side_shadows_in, tell_over,
            until_one_waits, Refusal, ANSWER_WAIT_MS, SIDES,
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
            prefill_admission::PrefillLoadGuard,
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

/// A controller served on a thread of its own: a case tells it workers, and
/// holds its thread still to make it hang.
struct Served {
    address: SocketAddr,
    /// The admin listener, whose page tells the series the controller's
    /// engine keeps.
    admin: SocketAddr,
    store: Arc<MemoryStore>,
    holder: Arc<Objects<Members>>,
    its_thread: tokio::runtime::Handle,
    stop: oneshot::Sender<()>,
    serving: std::thread::JoinHandle<()>,
    /// The spec's file, kept while the controller serves.
    _spec: tempfile::NamedTempFile,
}

/// Serves a controller under a spec of three presets: an item's encoder by
/// turns, and each side of the pair by the hash ring. That ring's key
/// sources name the header a request names its worker under, so a gateway
/// that runs this spec has taken the controller's push.
async fn served() -> Served {
    let document =
        PolicySpec::epd_presets("round_robin", "consistent_hashing", "consistent_hashing");
    served_under(document.expect("the encode presets")).await
}

/// [`served`] for a controller whose list of workers is proven from its
/// first lead ([`proven_from_its_first_lead`]).
async fn served_proven() -> Served {
    let document =
        PolicySpec::epd_presets("round_robin", "consistent_hashing", "consistent_hashing");
    let document = document.expect("the encode presets");
    served_behind(document, proven_from_its_first_lead).await
}

/// The encode presets with every side by turns, and the pair's decode
/// picked behind its prefill. An encode request then states its later
/// decode: the controller's answer comes under the prefill's lease alone,
/// and the request's decode stands chosen.
fn picking_the_decode_later() -> PolicySpec {
    let document = PolicySpec::epd_presets("round_robin", "round_robin", "round_robin");
    let mut document = document.expect("the encode presets");
    document.plans.pd_pair.decode = DecodePick::AfterPrefill;
    document
}

/// Serves a controller under `document`.
async fn served_under(document: PolicySpec) -> Served {
    served_behind(document, |_| {}).await
}

/// [`served_under`] behind `ahead`, which is handed the controller once it
/// is bound, before it serves.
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
            let served = controller.serve(async {
                let _ = stopped.await;
            });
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
    /// Tells the controller `worker` as a host reads its facts, and makes
    /// its row ready there as a registration makes one. Nobody probes it.
    /// Answers the id of the row the controller keeps of it.
    fn tell(&self, worker: &dyn Worker) -> WorkerId {
        self.tell_numbered(worker, 0)
    }

    /// [`Self::tell`] for a worker whose registration states `runtime` as
    /// its runtime, a number of its registrant's own. The controller reads
    /// such a row by that number, and a row that states `0` by the number
    /// it tells of the row's runtime over its transport.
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

    /// The controller's own count on its object of the worker `row`. A side
    /// that is issued or dispatched books one there, a decode that stands
    /// chosen books none, and a side's end or its release gives the count
    /// back.
    fn counted_on(&self, row: WorkerId) -> usize {
        let object = self.holder.object(row);
        let object = object.expect("the controller holds the row's object");
        let worker = self.holder.registry().get(&object);
        worker.expect("the object stands").load()
    }

    /// One read of the controller's admin page: the series its engine
    /// keeps, as the page's text. A case that holds two counts against
    /// each other reads both off one read ([`counted_in`]).
    async fn page(&self) -> String {
        let client = http_client_builder().no_proxy().build();
        let page = client
            .expect("a client")
            .get(format!("http://{}/metrics", self.admin));
        let page = page.send().await.expect("the admin listener answers");
        page.text().await.expect("the page's text")
    }

    /// The requests the controller's admissions judged, as its admin page
    /// tells the series its engine keeps of them: the sum of that family's
    /// rows ([`counted_in`]). An admission judges a request once, at its
    /// first attempt.
    async fn judged(&self) -> u64 {
        let family = "smg_policy_admission_requests_total{";
        counted_in(&self.page().await, family, &[])
    }

    /// Stops the controller and waits for its thread's end. Joined off this
    /// thread: the gateway's side of the session's end runs here.
    async fn stopped(self) {
        let Self { stop, serving, .. } = self;
        stop.send(()).expect("the controller still serves");
        let joined = tokio::task::spawn_blocking(move || serving.join());
        let ended = joined.await.expect("the join is waited for");
        ended.expect("the controller's thread ends");
    }
}

/// The policy crate's reading of a worker object states an encoder's and a
/// prefill's end as this stage reads one ([`encode_offer`]), a connector
/// past the blanks around it as that crate's store holds one. Two bodies
/// read a worker so until this stage calls the worker crate's rule, and
/// this case holds them to one answer: over every runtime, each side, and
/// each way a worker's labels state a role, a connector and a
/// prepared-input capability.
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

/// A ready worker of `role` at `port` that serves [`MODEL`] and fits an
/// encode set of it, as the stage's own cases build one.
fn fit(port: u16, role: WorkerType) -> Arc<dyn Worker> {
    let built = ec_registry(MODEL, &[(port, role, "ECCPUConnector")]);
    built.get_all().pop().expect("the one worker")
}

/// An encoder, a prefill and a decode of [`MODEL`] at three ports from
/// `port` on.
fn fleet(port: u16) -> [Arc<dyn Worker>; 3] {
    [
        fit(port, WorkerType::Encode),
        fit(port + 1, WorkerType::Prefill),
        fit(port + 2, WorkerType::Decode),
    ]
}

/// The settings of a gateway of the encode mode that runs the engine, under
/// the controller at `address` or under none. Its prefill admission is off.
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

/// A gateway of the encode mode that runs the engine, started under the
/// controller at `address` or under none, with a selection stage over its
/// own registries and its admission.
async fn encode_gateway(address: Option<SocketAddr>) -> (Arc<AppContext>, WorkerSelectionStage) {
    encode_gateway_of(encode_config(address)).await
}

/// [`encode_gateway`] under `config`.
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

/// Registers `worker` at the gateway alone: one its controller is never
/// told.
fn hold_here(app: &AppContext, worker: Arc<dyn Worker>) {
    let held = app.worker_registry.register(worker);
    held.expect("the gateway's registry takes the worker");
}

/// Waits until the gateway holds `workers` ready workers, the ones its
/// controller told among them, its session stands, and its own engine runs
/// the spec the controller pushed.
async fn following(app: &AppContext, workers: usize) {
    joined(app, workers).await;
    let engine = app.policy_registry.engine();
    let engine = engine.expect("the gateway's own engine");
    until("the controller's spec in force", || {
        engine.spec().names_target()
    })
    .await;
}

/// [`following`] a controller whose spec picks the decode behind its
/// prefill ([`picking_the_decode_later`]): that word in force at the
/// gateway's own engine says the push has come.
async fn following_later(app: &AppContext, workers: usize) {
    joined(app, workers).await;
    let engine = app.policy_registry.engine();
    let engine = engine.expect("the gateway's own engine");
    let later = || engine.spec().decode_pick() == DecodePick::AfterPrefill;
    until("the controller's spec in force", later).await;
}

/// Waits until the gateway holds `workers` ready workers, the ones its
/// controller told among them, and its session stands.
async fn joined(app: &AppContext, workers: usize) {
    let held = || {
        let held = app.worker_registry.get_all();
        held.len() == workers && held.iter().all(|worker| worker.is_healthy())
    };
    until("the workers the gateway holds", held).await;
    until("the session with the controller", || stands(app)).await;
}

/// A decode of [`MODEL`] at a loopback address a listener answers: the
/// listener takes each connection and holds it. A request moves only to a
/// decode whose client the gateway holds, and a client needs a peer that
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

/// Whether a session stands on the gateway's one link to its controller.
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
    }
}

/// What a request with no item demands of its workers.
fn no_item() -> EpdDemands {
    EpdDemands {
        encode: MediaDemands::NONE,
        image_fanout: false,
        ..one_image(None)
    }
}

/// What one selection of an encode request says of itself ([`select`]).
struct Selected {
    /// The asks that placed the request's pair, as the selection series
    /// counts its prefill: a controller's answer under the policy value
    /// `controller`, and the gateway's own engine under the name of its own
    /// policy. The two counts in that order.
    placed: (u64, u64),
    /// The URL of the first item's encoder: empty for a request with no
    /// item.
    encoder: String,
    /// The URLs of the pair's prefill and of its decode.
    pair: (String, String),
    /// Whether the decode tells its end. A controller's placement does: its
    /// lease hears each side. So does one the gateway's own engine decides
    /// behind an ask over a session that stands.
    tells_end: bool,
    /// The polls the stage's admission took. One poll: the stage waited
    /// for nobody. An ask that goes out waits for its answer, a poll more
    /// at least.
    polls: u32,
}

/// Selects the workers of one request of [`MODEL`] that carries one image
/// ([`select`]).
async fn select_one(
    stage: &WorkerSelectionStage,
    demand: EpdDemands,
    headers: Option<&HeaderMap>,
) -> Result<Selected, StatusCode> {
    select(stage, &[vec![7]], demand, headers).await
}

/// Selects the workers of one request of [`MODEL`] that carries `items`,
/// each an image, as the stage's admission selects them, and says what the
/// selection says of itself. The refusal's status where the stage refuses
/// the request.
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

/// What a selection holds once it is admitted: the request's workers, and
/// its prefill's load ahead of its send. Under an admission the prefill
/// keeps its place until this is dropped.
type Held = (AdmittedEpdSelection, PrefillAhead);

/// [`select`], with what the selection holds ([`Held`]).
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

/// [`select_held`] of a request the stage reads `inputs` of: its headers,
/// and its prompt's token ids where a case states a size.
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

/// Retry sheds and late answers until the controller places a request or `WITHIN` expires.
async fn the_controller_places(stage: &WorkerSelectionStage) -> Selected {
    the_controller_places_held(stage).await.0
}

/// [`the_controller_places`], with what that selection holds ([`Held`]). A
/// selection that is asked again was let go first.
async fn the_controller_places_held(stage: &WorkerSelectionStage) -> (Selected, Held) {
    the_controller_places_of(stage, &[vec![7]], one_image(None), None).await
}

/// [`the_controller_places_held`] for a request that carries `items`, under
/// `demand` and `headers` ([`select_held`]).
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

/// [`the_controller_places_held`] for a request the stage reads `inputs` of
/// ([`select_held_of`]). The one loop of the cases that select until the
/// controller's answer places a request.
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

/// A gateway under a controller asks it for an encode request's pair and
/// its item's encoder, ahead of the stage's admission. The controller's
/// decision places the request on the gateway's own objects of the three,
/// and each side tells the controller its end. One ask places the request:
/// none goes out behind an answer that placed.
///
/// The gateway holds a second encoder its controller was never told. The
/// gateway's own engine takes its turns over the two encoders. The
/// controller knows one, and every request it places names that one.
///
/// The controller refuses a partition neither side can apply.
///
/// Once the controller is gone the link is cut: nothing is asked, and the
/// gateway's own engine sends items to both encoders.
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

/// The wire the fleet of these cases stands on ([`fleet`]): what a route
/// pins a request to, and what a retry's retained plan holds it to.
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

/// A request the stage asks no controller for, under a session that stands
/// beside a controller that places the next request it is asked. It
/// carries an item and names its worker: the crate asks no controller of
/// it, and the gateway's own engine holds its pair to that worker. It is
/// placed by the gateway's own engine, on the one pair there is, in one
/// poll of the admission: the stage waited for nobody.
#[tokio::test]
async fn a_request_the_stage_does_not_ask_waits_for_nobody() {
    let served = served().await;
    let told = fleet(8990);
    for worker in &told {
        served.tell(worker.as_ref());
    }
    let (app, stage) = encode_gateway(Some(served.address)).await;
    following(&app, 3).await;
    let asked = the_controller_places(&stage).await;
    assert!(asked.polls > 1, "an ask waits for its answer");
    let [_, prefill, decode] = told.map(|worker| worker.url().to_owned());
    let pair = (prefill, decode);

    let mut naming = HeaderMap::new();
    naming.insert("x-smg-target-worker", HeaderValue::from_static("0"));
    let selected = select_one(&stage, one_image(None), Some(&naming)).await;
    let selected = selected.map(|one| (one.placed, one.pair == pair, one.polls));
    assert_eq!(selected, Ok(((0, 1), true, 1)), "names its worker");
    assert!(stands(&app), "the session stood throughout");

    served.stopped().await;
}

/// A gateway under a controller asks it for an encode request its route
/// pins to a wire too, with an item or with none. The ask states the wire
/// as the request's hold: the one number the controller reads the pinned
/// workers by, in the pair's two lists and, for a request with an item, in
/// the encoders' list. The controller's decision places the request on the
/// gateway's own objects of its workers, the decode tells the controller
/// its end, and the stage waited for the answer. One ask places the
/// request.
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

/// A gateway under a controller asks it for an encode request that carries
/// no item, as it asks for a pair: such a request is its pair alone, and
/// its frame states nothing of an encode request. The controller runs a
/// spec of the `epd` plan and answers the pair. Its decision places the
/// pair on the gateway's own objects of the two, the request takes no
/// encoder, and the decode tells the controller its end. One ask places
/// the request. A request with no item that names its worker is asked the
/// same way: the crate asks for a pair that names one.
///
/// A pair with no encode item must still apply the cache partition.
///
/// Once the controller is gone the link is cut: nothing is asked, and the
/// gateway's own engine places the pair.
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

/// A spec whose two `epd` bindings name a decode profile each, told apart
/// by the prompt's size. A prompt of 1024 token ids or more is decoded by
/// `turns`, which takes the decodes in turn, and every other request by
/// `first`, which keeps the first decode that stands. The long prompts'
/// binding lets a request name its profile.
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

/// Asks until the controller's answer places a request of one image whose
/// prompt is `tokens` ([`the_controller_places_by`]), and answers that
/// selection. The stage states the prompt's size and `headers` in its ask.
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

/// Under a controller whose spec names a decode profile for each of two
/// `epd` bindings, the controller decodes an encode request by the profile
/// of the request's own binding. The gateway's ask states the prompt's
/// size, which tells the bindings apart: a long prompt's decodes come in
/// turn, and a short prompt keeps the first decode. A long prompt that
/// names the profile `first`, on the binding that allows a name, is
/// decided by that profile on both sides of its pair, and keeps the first
/// decode too. Each counted request is placed by the controller's answer.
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

    // A long prompt: the decodes in turn, each of the three.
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

    // A long prompt that names `first`, and a short prompt: one decode.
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

/// A spec whose two bindings of `plan` name a sessions rule each, told
/// apart by the prompt's size. A prompt of 1024 token ids or more is keyed
/// by the header `x-talk`, and every other request by `x-chat`. Each
/// binding places by `ring`, which reads the hash ring by the request's
/// key: a `single` binding its one worker, and a pair's binding its decode,
/// with its other workers in turn.
fn keyed_by_size(plan: &str) -> PolicySpec {
    let (sides, pinned) = if plan == "single" {
        (r#""profile":"ring""#.to_owned(), "")
    } else {
        let encode = if plan == "epd" {
            r#""encode":"turns","#
        } else {
            ""
        };
        let sides =
            format!(r#""plan":"{plan}","profile":{{{encode}"prefill":"turns","decode":"ring"}}"#);
        (sides, r#","sides":["decode"]"#)
    };
    let binding = |size: &str, rule: &str| {
        format!(r#"{{"match":{{"model":"*"{size}}},{sides},"sessions":"{rule}"}}"#)
    };
    let rule =
        |header: &str| format!(r#"{{"sticky_header":"{header}","inflight_cap":65535{pinned}}}"#);
    let text = format!(
        r#"{{"apiVersion":"smg.policy/v1","generation":1,
            "view":{{"headers":["x-talk","x-chat"]}},
            "profiles":{{
                "turns":{{"filter":["healthy"],"pick":"round-robin"}},
                "ring":{{"filter":["healthy"],"score":["consistent-hash"],"pick":"best"}}}},
            "sessions":{{"talk":{talk},"chat":{chat}}},
            "bindings":[{long},{short}]}}"#,
        talk = rule("x-talk"),
        chat = rule("x-chat"),
        long = binding(r#","prompt_tokens":{"min":1024}"#, "talk"),
        short = binding("", "chat"),
    );
    serde_json::from_str(&text).expect("a policy spec")
}

/// The headers of the request `n` of a row: one value under the header
/// `kept`, the same for the whole row, and a value of the request's own
/// under the header `varied`.
fn stating(kept: &'static str, varied: &'static str, n: usize) -> HeaderMap {
    let mut stated = HeaderMap::new();
    stated.insert(kept, HeaderValue::from_static("one"));
    let own = format!("{varied}-{n}");
    stated.insert(varied, own.parse().expect("a header value"));
    stated
}

/// Under a controller whose spec names a sessions rule on each of two `epd`
/// bindings, beside a match on the prompt's size, the controller decodes
/// an encode request by the key of the request's own binding. The
/// gateway's ask states that key, read under the binding's own header: the
/// controller derives none. A long prompt is keyed by `x-talk` and a short
/// one by `x-chat`, and every request carries both headers. Sixteen
/// requests of one key keep one decode, whatever the other header says,
/// and sixteen keys take more than one. Each counted request is placed by
/// the controller's answer.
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
    let rows = [
        (&long[..], "x-talk", "x-chat"),
        (&short[..], "x-chat", "x-talk"),
    ];
    for (tokens, own, other) in rows {
        for (kept, varied) in [(own, other), (other, own)] {
            let mut decodes = BTreeSet::new();
            for n in 0..16 {
                let stated = stating(kept, varied, n);
                let selected = the_controller_places_sized(&stage, tokens, Some(&stated)).await;
                assert_eq!(selected.placed, (1, 0), "one ask, the controller's");
                decodes.insert(selected.pair.1);
            }
            let row = format!("{} token ids, one value of {kept}", tokens.len());
            assert_eq!(decodes.len() == 1, kept == own, "{row}: {decodes:?}");
        }
    }
    assert!(stands(&app), "the session stood throughout");

    served.stopped().await;
}

/// One turn of `stage` for a generate request of [`MODEL`] whose prompt is
/// `tokens` token ids and which carries `stated` ([`accepted_now`]). For a
/// request the stage placed the answer is the worker its key places, a
/// pair's decode or a single request's worker, and whether its controller's
/// answer placed it ([`turn_counted`]). For one the stage refused it is the
/// refusal's status.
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

/// Asks turns of `stage` ([`keyed_turn`]) until the controller's answer
/// places a request, [`WITHIN`] at most, and answers the worker that
/// request's key places. An answer that comes behind the wait leaves its
/// request to the gateway's own engine, which is no fault: the case asks
/// again. A wait that runs out says the last turn's answer.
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

/// Under a controller whose spec names a sessions rule on each of two
/// bindings, beside a match on the prompt's size, the controller places a
/// request by the key of the request's own binding, in a stage of `mode`:
/// a pair's decode in the pair mode, and a single request's worker. The
/// gateway's ask states the key, read under the binding's own header: the
/// controller derives none. Sixteen requests of one key keep one worker,
/// whatever the other header says, and sixteen keys take more than one.
/// Each counted request is placed by the controller's answer.
async fn a_request_is_placed_by_the_key_of_its_own_binding(mode: WorkerSelectionMode) {
    let pair = !matches!(mode, WorkerSelectionMode::Regular);
    let document = keyed_by_size(if pair { "pd-pair" } else { "single" });
    let pushed = document.digest().expect("the spec's digest");
    let served = served_under(document).await;
    // The key is placed over three workers: a pair's decodes, or a single
    // request's workers.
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

    for (tokens, own, other) in [(1024, "x-talk", "x-chat"), (8, "x-chat", "x-talk")] {
        for (kept, varied) in [(own, other), (other, own)] {
            let mut keyed = BTreeSet::new();
            for n in 0..16 {
                let stated = stating(kept, varied, n);
                keyed.insert(the_controller_places_keyed(&stage, &app, tokens, &stated).await);
            }
            let row = format!("{tokens} token ids, one value of {kept}");
            assert_eq!(keyed.len() == 1, kept == own, "{row}: {keyed:?}");
        }
    }
    assert!(stands(&app), "the session stood throughout");

    served.stopped().await;
}

/// A controller decodes a pair of the pair mode by the key of the pair's
/// own binding ([`a_request_is_placed_by_the_key_of_its_own_binding`]), as
/// it decodes an encode request
/// ([`a_controller_decodes_an_encode_request_by_the_key_of_its_own_binding`]).
#[tokio::test]
async fn a_controller_decodes_a_pair_by_the_key_of_its_own_binding() {
    let mode = WorkerSelectionMode::PrefillDecode;
    Box::pin(a_request_is_placed_by_the_key_of_its_own_binding(mode)).await;
}

/// A controller places a single request by the key of the request's own
/// `single` binding ([`a_request_is_placed_by_the_key_of_its_own_binding`]).
#[tokio::test]
async fn a_controller_places_a_single_request_by_the_key_of_its_own_binding() {
    let mode = WorkerSelectionMode::Regular;
    Box::pin(a_request_is_placed_by_the_key_of_its_own_binding(mode)).await;
}

/// A retry of an encode request is asked of its controller, as a pair's
/// retry is. It is pinned to its retained plan's wire and selects its pair
/// alone, by the pair's own admission: the ask states the wire as the
/// pair's hold, and no line of the encode ask runs for it. Under a session
/// that stands, each retry waits for its answer and lands on the one pair
/// there is, and its decode tells the controller its end. The case retries
/// until the controller's answer places one, counted under the policy
/// value `controller`: an answer that comes behind the wait leaves its
/// retry to the gateway's own engine, which is no fault.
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

/// Retries a request of [`MODEL`] whose failed attempts went to the engines
/// `tried`, until the controller's answer places a retry, [`WITHIN`] at
/// most, and answers that retry's pair. A retry is pinned to its retained
/// plan's wire. Each one waits for its answer, its decode tells the
/// controller its end, and `lands` judges that decode. A retry is the
/// controller's where the selection series counts it under the policy value
/// `controller`. An answer that comes behind the wait leaves its retry to
/// the gateway's own engine, which is no fault: the case retries.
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
            // The stage counts where it selects, behind its wait: each
            // poll runs under the retry's own recorder.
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

/// One profile for an encode request's three sides, and an admission on the
/// `epd` binding. The profile keeps the first worker that stands among
/// those the request did not try. The admission writes no mode, so it is
/// under `count-only`: the engine holds no request, and counts each request
/// it judges. Its one load limit has room for far more sends on a prefill
/// than a case makes.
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

/// A retry states its attempt to its controller: the number of the
/// request's failed attempts, read off the engines it tried. The
/// controller's spec names an admission under `count-only`, which judges a
/// request at its first attempt alone, and the controller's admin page
/// counts each request it judged. A first attempt is counted there. Its
/// retry names the pair that attempt took. The spec's profile keeps the
/// first worker that stands, so a retry that named no engine would take
/// that pair again. The controller places every such retry on the pair it
/// did not try and judges none of them, however many the case asks until an
/// answer places one. A new request is judged again.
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

    // A first attempt: the controller judges it.
    let first = the_controller_places(&stage).await;
    let judged = served.judged().await;
    assert!(judged > 0, "the controller judged the first attempt");

    // Its retry names the engines of the pair that attempt took.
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

    // A new request is a first attempt again.
    the_controller_places(&stage).await;
    assert!(served.judged().await > judged, "a first attempt is judged");
    assert!(stands(&app), "the session stood throughout");

    served.stopped().await;
}

/// A controller's refusal is an encode request's answer, with an item or
/// with none. The controller holds a spec and no worker of the model, so it
/// sheds every request. The gateway holds an encoder, a prefill and a decode
/// its controller was never told: its own engine places every request it is
/// asked. A request the controller sheds inside the wait is answered 503.
/// No classic line names a gap behind the shed, and the gateway's own
/// engine is asked neither first nor once more. A request whose answer came
/// behind the wait is decided here and placed, so the case asks until one
/// is shed. The controller's list is proven from its first lead
/// ([`served_proven`]): under an unproven list it would answer `Busy`, and
/// shed nothing for want of a worker.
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

/// A controller's answer behind a full prefill. The gateway's admission
/// lets one request at a time onto a prefill, and the fleet holds one. A
/// first request is the controller's, and it keeps the prefill's place. The
/// next request is asked too, and its answer names the prefill that is
/// full: the pick is given up, and the request waits in the admission's
/// queue. It is not shed. Once the first request lets go, the selection made
/// again at the queue's head is the gateway's own engine's: a controller's
/// answer is placed once, as its request arrives.
///
/// An answer that comes behind the wait leaves its request to the gateway's
/// own engine from the start, and that request reads the same. So the case
/// takes four rounds: the round whose answer came in time is the one that
/// holds the answer to its one use.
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
    for _ in 0..4 {
        let (first, held) = the_controller_places_held(&stage).await;
        assert_eq!(first.placed, (1, 0), "the controller's, on the one prefill");

        let second = select_held(&stage, &image, one_image(None), None);
        let mut second = std::pin::pin!(second);
        // The request is past its ask once it stands in the admission's
        // queue. The case waits for that state and for no clock: on a
        // starved host a request stands ahead of its ask for longer than
        // any wait, and an answer that comes behind the first request's
        // end would place it.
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

/// An encode gateway under no controller asks nothing. The stage asks in
/// one arm alone, where a controller decides the request, and with no
/// address stated the gateway itself decides it: no line of the ask runs,
/// and the selection is the gateway's own engine's.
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

/// What the dispatch of one encode request holds behind the stage's turn,
/// of what its selection holds once it is admitted ([`Held`]): the
/// request's workers, and its prefill's load ahead of its send.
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

/// The decode a turn's dispatch holds ahead of its send. Under a spec that
/// picks the decode behind its prefill it stands chosen.
fn chosen_decode(workers: &WorkerSelection) -> &Placed {
    let decode = workers.decode().expect("the request's decode");
    assert!(decode.owed_behind_prefill(), "the decode stands chosen");
    decode
}

/// The wire the plan of `workers` was built for.
fn wire_of(workers: &WorkerSelection) -> WireConstraint {
    let runtime = workers.disaggregated_runtime_type();
    grpc_wire(*runtime.expect("a pair's runtime"))
}

/// The URLs of the encoders `workers` hands its items to.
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
    }
}

/// What an encode request's dispatch states of its request again for its
/// decode's call, over what a turn left it.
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

/// The gateway's side of its controller, as an encode request's dispatch
/// reads it for a decode it asks again.
fn asking(stage: &WorkerSelectionStage) -> placement::Asking {
    match stage.decode_decider() {
        placement::Decider::Controller(asking) => asking,
        placement::Decider::Here(_) => panic!("the gateway is under a controller"),
    }
}

/// The id a decode's call states, and whether a key derives from it.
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
    // The gateway's own objects of the two decodes, and a client for each.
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
    // The controller's counts on the prefill and on each decode.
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
                // As the dispatch takes a decode that moved: its claim, and
                // the selection with that decode in the first one's place.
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
                    // The decode the controller issued by the call, where
                    // it issued one.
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

/// The later decode of an encode request with no item is asked of the
/// gateway's controller too. Such a request is asked as its pair alone.
/// Under a spec that picks the decode behind its prefill the controller
/// answers the pair under the prefill's lease alone: the request names no
/// encoder, its decode stands chosen, and the controller counts nothing on
/// it. The prefill's send is said, the decode's call goes out behind it,
/// and the controller counts the request on the decode it issues by it.
/// The request goes to that decode, and its send books nothing more.
///
/// A selection whose answer came late is the gateway's own, and a call that
/// took no decode leaves the first one: both are passed over, and the next
/// request asked.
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
    // The gateway's own objects of the two decodes, and a client for each.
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
    // The controller's counts on the prefill and on each decode.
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
            // As the dispatch takes a decode that moved: its claim, and
            // the selection with that decode in the first one's place.
            let moved = moved.map(|MovedDecode { decode, claim, .. }| {
                guards.claim_moved(claim);
                let now = workers.with_decode(decode);
                now.expect("a pair's selection")
            });
            let now = moved.as_ref().unwrap_or(&workers);
            let goes = now.decode().expect("the request's decode");
            // The decode the controller issued by the call, where it issued
            // one.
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
    // The controller's counts on the prefill and on the decode.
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

/// A decode the gateway's own engine placed under a controller asks the
/// controller nothing. Under a session that stands, beside a controller
/// that places the request it is asked, a request pinned to a wire whose
/// pair the controller reads by two numbers is the gateway's own, placed
/// in one poll of the admission: the prefill's registration states a
/// number of its own, and the decode's none. Under a
/// spec that picks the decode behind its prefill that decode stands chosen
/// too, and its dispatch names the controller. The call's first half
/// states nothing: it is ready at its first poll, so no frame left. The
/// second half is the engine's own call, which keeps the one decode. The
/// controller holds no lease of the request, and counts nothing on its
/// workers throughout.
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
    // The controller's counts on the prefill and on the decode.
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

/// A decode the gateway's own engine placed under a controller is decided
/// again by that engine, among the decodes the gateway holds. The request
/// is the gateway's own as in the case above, with no item: it is pinned
/// to a wire whose pair the controller reads by two numbers. The gateway
/// holds two decodes, and a client for each. In the first round both are
/// ready: the decode profile takes turns, so the call keeps the decode
/// the pair's first decision named, and no request moves. In the second
/// the first decode stops being ready at the gateway, and the call moves
/// the request to the other. The controller holds no lease of either
/// request, and counts nothing on its workers throughout.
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
    // The gateway's own objects of the two decodes, and a client for each.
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
    // The controller's counts on the prefill and on each decode.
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
        // As the dispatch takes a decode that moved: its claim, and the
        // selection with that decode in the first one's place.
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

/// A gateway under a controller's address that nobody serves, under `spec`
/// ([`gateway_no_controller_answers`]), with a stage of `mode` over its own
/// registries. One regular worker of [`MODEL`] stands there in the single
/// mode, and a prefill and a decode in a pair's.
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

/// The context of a generate request of [`MODEL`] that carries no item,
/// accepted now, over the gateway's own registry.
fn accepted_now(app: &AppContext) -> RequestContext {
    let body = serde_json::json!({"model": MODEL, "text": "Hello"});
    let registry = Arc::clone(&app.worker_registry);
    let mut ctx = prepared_ctx_of(registry, Some(AcceptedAt::clock_now()), body);
    ctx.input.model_id = MODEL.to_string();
    ctx
}

/// A request that an admission holds waits in a stage of `mode` under a
/// controller's address too. Nobody serves the address here, so no ask
/// finds an answer, and the gateway places no request of a held band by
/// itself: only the controller places one, and the gateway reads no load limit
/// for it. The load limit of this spec reads a load report. The request takes
/// a ticket of the gateway's own, whose turn no controller tells, waits
/// its whole wait and is answered the hold's 429 under its own code, with
/// the admission's retry hint, and no worker.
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

/// A single request no controller answers waits past the stage's queue
/// bound, with room on its load limit. The spec holds behind one send on the
/// worker, a load limit of sends alone, and nothing is sent there: still the
/// gateway places no request of a held band by itself. The request takes
/// a ticket of the gateway's own and waits on it two seconds, past the
/// queue bound of one. The stage moves the request's acceptance on by the
/// wait, in the single mode too: a ticket's time is no part of the bound.
/// So the request is answered the hold's 429 under its own code at its
/// longest wait, and no worker.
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

/// One turn of `stage` for a generate request of [`MODEL`] that carries no
/// item, accepted now: its context behind the turn, and whether the stage
/// placed it. A context that is kept keeps its placement's send.
async fn one_turn(stage: &WorkerSelectionStage, app: &AppContext) -> (RequestContext, bool) {
    let mut ctx = accepted_now(app);
    let placed = stage.execute(&mut ctx).await.is_ok();
    (ctx, placed)
}

/// Holds the prefill and then the single worker's or decode's load as dispatch would.
fn say_sent(ctx: &mut RequestContext) -> (Option<PrefillLoadGuard>, LoadGuards) {
    let ahead = ctx.state.pd_prefill_guard.take();
    let prefill = ahead.map(|ahead| ahead.sent().0);
    let workers = ctx.state.workers.as_ref().expect("the stage placed it");
    (prefill, LoadGuards::new(workers, None))
}

/// A request its controller's admission holds waits in a stage of `mode`,
/// and is asked of the controller again at the turn the controller tells.
/// The controller's catalog says that it holds requests, and its spec
/// holds a request behind one send on a worker ([`holding_spec`]): a
/// single request's worker, or a pair's prefill. The requests placed ahead
/// keep that send. The next request is answered the controller's ticket
/// and waits on it two seconds, past the stage's queue bound of one. The
/// stage moves the request's acceptance on by the wait, so a ticket's time
/// is no part of the bound: in the single mode too, behind the answer of
/// the ask at its turn. Once the requests ahead are let go the controller
/// tells the turn, and the request that waited is placed.
async fn a_request_its_controller_holds_waits_past_the_bound(mode: WorkerSelectionMode) {
    const FIRST: &str = "grpc://127.0.0.1:8431";
    const DECODE: &str = "grpc://127.0.0.1:8432";
    let pair = !matches!(mode, WorkerSelectionMode::Regular);
    let spec = holding_spec(60_000, pair);
    let pushed = spec.digest().expect("the spec's digest");
    // The file's reader takes JSON as it takes YAML.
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
    let served = controller.serve(async {
        let _ = stopped.await;
    });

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

/// A controller bound under a spec that it read from a file, with its
/// gateway listener and its control listener under identities as told. It
/// is not served yet: a case serves it beside its own steps.
struct BoundOver {
    controller: Controller,
    /// The gateway scope's address, which a gateway dials.
    address: SocketAddr,
    /// The control scope's address, which tells the leases on file.
    control: SocketAddr,
    /// The spec's file. The controller names its path, so a case holds this
    /// field to its end: a pattern that leaves it out (`..`) drops the file
    /// at its `let`.
    _spec: tempfile::NamedTempFile,
}

/// Binds a controller under `spec`, which it reads from a file
/// ([`BoundOver`]).
async fn bound_over(spec: &PolicySpec) -> BoundOver {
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
    let (address, control) = (of(Scope::Gateway), of(Scope::Control));
    BoundOver {
        controller,
        address,
        control,
        _spec: file,
    }
}

/// A gateway that starts again under its name gives its controller's load
/// limit back the request that the process before left, in a stage of
/// `mode`. The controller's spec holds a request behind one send on a
/// worker ([`holding_spec`]): a single request's worker, or a pair's
/// prefill. A first gateway's stage places a request, and the case says
/// its sends as the dispatch behind the stage says them: a single
/// request's one, or a pair's two. The controller then holds the request's
/// lease with each side dispatched. A second gateway's request waits in
/// its stage on the controller's ticket, behind that send.
///
/// The first gateway goes with no word: the address it dialed ends its
/// streams ([`front_that_ends`]), so the controller hears no end of its
/// request. Inside the grace period a link keeper says `Hello` under the
/// name the first gateway stated ([`keeper_under`]). It holds nothing, and
/// its `Hello` says so. The controller releases each side that the process
/// before left. The request that waited is told its turn and is placed.
/// Once its own sends are said its lease stands alone on the controller's
/// file: no side of the first request stays there.
///
/// A pair's load limit reads its prefill's sends alone, so the turn shows
/// the prefill side's release. The controller's file shows the decode
/// side's.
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
    let served = controller.serve(async {
        let _ = stopped.await;
    });

    let gateways = async {
        assert_eq!(readiness.wait_for(State::Leader).await, Some(State::Leader));
        let tell = |url, role| tell_over(&store, &holder, url, role, MODEL, WireModes::GRPC);
        if pair {
            tell(FIRST, Role::Prefill);
            tell(DECODE, Role::Decode);
        } else {
            tell(FIRST, Role::Single);
        }
        // A pair's lease has two sides, each on a worker of its own.
        let sides = if pair { 2 } else { 1 };
        // The id of the one lease on the controller's file, once each of
        // its sides stands dispatched.
        let dispatched = dispatched_whole(sides);

        // The process before: its stage places a request, the case says
        // its sends, and the controller holds its lease, dispatched.
        let (front, end) = front_that_ends(address).await;
        let settings = RouterConfig::default();
        let (before, stage) = stage_at(front, settings, pushed, sides, mode).await;
        let name = before.stated_name.clone().expect("the name it stated");
        let (mut running, placed) = one_turn(&stage, &before).await;
        assert!(placed, "the first request is placed");
        let _its_sends = say_sent(&mut running);
        let left = leases_the_controller_holds(control, "the running lease", &dispatched).await;

        // Another gateway's request waits behind that send. Under port 0
        // that gateway states a name of its own.
        let settings = RouterConfig {
            port: 0,
            ..RouterConfig::default()
        };
        let (other, asked) = stage_at(address, settings, pushed, sides, mode).await;
        let turn = || Box::pin(one_turn(&asked, &other));
        let (ahead, held) = until_one_waits(turn).await;
        assert!(ahead.is_empty(), "no request passes the load limit");

        // The first gateway goes with no word. Inside the grace period a
        // keeper says `Hello` under its name, and holds nothing.
        end.send_replace(true);
        let again = keeper_under(address, name).await;

        // The controller released each side that the process before left.
        // The request that waited is told its turn and is placed, and once
        // its sends are said its lease stands alone on the controller's
        // file.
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

/// A spec that holds a pair behind one send on a decode, beside a sessions
/// rule that keeps a key's later decode from the profile. The admission is
/// [`holding_spec`]'s, with its one load limit over the decodes: one send
/// a worker. The rule covers the decode side alone and reads a key under
/// [`SESSION_HEADER`], with no cap. A new key's decode is its profile's
/// pick, which pins the key. The decode of the key's later pair follows
/// that pin, and the profile is told nothing of it (`rule_placed:
/// untold`).
fn keeping_decode_spec(wait_ms: u32) -> PolicySpec {
    let text = format!(
        r#"{{"apiVersion":"smg.policy/v1","generation":1,
            "view":{{"headers":["{SESSION_HEADER}"]}},
            "profiles":{{"p":{{"filter":["healthy"],"pick":"round-robin"}}}},
            "sessions":{{"sticky":{{"sticky_header":"{SESSION_HEADER}","inflight_cap":65535,
                                    "rule_placed":"untold","sides":["decode"]}}}},
            "admissions":{{"batch":{{
                "load_limits":{{
                    "decode":[{{
                        "limit":1,
                        "metrics":[{{"name":"sent.requests"}}]
                    }}]
                }},
                "scheduler":{{"mode":"enforce","retry_after_s":{{"min":3,"max":3}},
                    "queues":[{{"priority":0,"size":1,"timeout_ms":{wait_ms}}}]}}}}}},
            "bindings":[{{"match":{{"model":"*"}},"plan":"pd-pair",
                "profile":{{"prefill":"p","decode":"p"}},"admission":"batch",
                "sessions":"sticky"}}]}}"#
    );
    serde_json::from_str(&text).expect("a policy spec")
}

/// A gateway that starts again under its name gives the decodes' load
/// limit back a decode that a sessions rule kept from its profile, in a
/// stage of `mode`. The controller's spec holds a pair behind one send on
/// a decode ([`keeping_decode_spec`]). One prefill and two decodes stand,
/// so the load limit takes two sends.
///
/// A first gateway's stage places a session's first pair, and the case
/// says its sends: each side's profile placed it, and the key's pin stands
/// on its decode. That pair then ends, and its lease leaves the
/// controller's file. The stage places the session's next pair. Its decode
/// is the pin's, where its profile's turn would take the other decode, and
/// the case says its sends. No profile's count takes that decode's send:
/// the admissions' own count takes it at its dispatch.
///
/// A second gateway's pair that carries no key takes the place that is
/// left on the load limit, and the case says its sends too: a lease that
/// is not dispatched leaves the controller's file at its dispatch deadline,
/// and its place with it. That gateway's next pair waits in its stage on
/// the controller's ticket, behind the kept decode's send.
///
/// The first gateway goes with no word ([`front_that_ends`]), and inside
/// the grace period a link keeper says `Hello` under its name
/// ([`keeper_under`]). It holds nothing. The controller releases each side
/// that the process before left, and no completion follows such a release:
/// the admissions' own count is told the kept decode's end with it. The
/// pair that waited is told its turn and is placed: the kept decode's end
/// alone made its room. The pair with no key then ends, and once the later
/// pair's sends are said its lease stands alone on the controller's file.
///
/// The pairs are a pair's own requests in a stage of the pair mode, and
/// requests that carry no item in a stage of the encode mode.
async fn a_gateway_that_starts_again_gives_back_the_decode_a_sessions_rule_kept(
    mode: WorkerSelectionMode,
) {
    use crate::app_context::worker_follower_tests::{
        dispatched_whole, front_that_ends, keeper_under, leases_the_controller_holds,
    };
    const PREFILL: &str = "grpc://127.0.0.1:8433";
    /// The decodes. A key's first pair takes one at its profile's turn, and
    /// that profile's next turn would take the other.
    const DECODES: [&str; 2] = ["grpc://127.0.0.1:8434", "grpc://127.0.0.1:8435"];
    /// The workers that each gateway holds: the prefill and the decodes.
    const TOLD: usize = 1 + DECODES.len();
    /// The session whose pairs the first gateway places.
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
    let served = controller.serve(async {
        let _ = stopped.await;
    });

    let gateways = async {
        assert_eq!(readiness.wait_for(State::Leader).await, Some(State::Leader));
        let tell = |url, role| tell_over(&store, &holder, url, role, MODEL, WireModes::GRPC);
        tell(PREFILL, Role::Prefill);
        for decode in DECODES {
            tell(decode, Role::Decode);
        }
        // The id of the one lease on the controller's file, once both of
        // its sides stand dispatched.
        let dispatched = dispatched_whole(2);
        // The decode of the pair a stage placed in `ctx`.
        let decode_of = |ctx: &RequestContext| {
            let workers = ctx.state.workers.as_ref().expect("the stage placed it");
            let decode = workers.decode().expect("a pair's decode");
            decode.url().to_owned()
        };

        // The process before, and one turn of its stage for a pair of the
        // session: the request carries the session's key.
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

        // The session's first pair is its profiles' own, and pins the key
        // to its decode. It ends: its lease leaves the controller's file.
        let (mut first, placed) = keyed_turn().await;
        assert!(placed, "the session's first pair is placed");
        let pin = decode_of(&first);
        let first_sends = say_sent(&mut first);
        let pinned = leases_the_controller_holds(control, "the first lease", &dispatched).await;
        drop((first_sends, first));
        let ended = "the first pair's end";
        leases_the_controller_holds(control, ended, |rows| rows.is_empty().then_some(())).await;

        // The session's next pair: its decode follows the pin, where its
        // profile's turn would take the other decode, and no profile's
        // count takes that send.
        let (mut running, placed) = keyed_turn().await;
        assert!(placed, "the pin places the session's next pair");
        assert_eq!(decode_of(&running), pin, "the pin's decode, not the turn's");
        let _its_sends = say_sent(&mut running);
        let left = leases_the_controller_holds(control, "the kept pair's lease", &dispatched).await;
        assert_ne!(left, pinned, "a lease of its own");

        // Another gateway's pairs. One that carries no key takes the place
        // that is left on the decodes' load limit, and the case says its
        // sends: its dispatch deadline would give that place back. The next
        // pair waits behind the kept decode's send. Under port 0 that
        // gateway states a name of its own.
        let settings = RouterConfig {
            port: 0,
            ..RouterConfig::default()
        };
        let (other, asked) = stage_at(address, settings, pushed, TOLD, mode).await;
        let (mut beside, placed) = one_turn(&asked, &other).await;
        assert!(placed, "the load limit has one place left");
        let beside_sends = say_sent(&mut beside);
        let turn = || Box::pin(one_turn(&asked, &other));
        let (ahead, held) = until_one_waits(turn).await;
        assert!(ahead.is_empty(), "no pair passes the decodes' load limit");

        // The first gateway goes with no word. Inside the grace period a
        // keeper says `Hello` under its name, and holds nothing.
        end.send_replace(true);
        let again = keeper_under(address, name).await;

        // The controller released each side that the process before left,
        // the kept decode's among them. The pair with no key still stands,
        // so that release alone makes room: the pair that waited is told
        // its turn and is placed. The pair with no key then ends, and once
        // the later pair's sends are said its lease stands alone on the
        // controller's file.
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

/// A spec that holds under the plan `epd`: the pair's spec of
/// [`holding_spec`], with its binding under the plan `epd` and an encode
/// side by the pair's one profile. Its three sides take their workers in
/// turn, and its one load limit reads the prefills' sends, one a worker.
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

/// [`select_held`] as the stage asks a request that an admission may hold.
/// Each ask is lent the request's hold. A request that is answered a
/// ticket waits for its turn and is asked again with the ticket, as the
/// stage's own loop asks it. Each request carries one image.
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

/// An encode request its controller's admission holds waits in the stage,
/// and is asked of the controller again at the turn the controller tells.
/// The controller's spec holds a request of the plan `epd` behind one send
/// on its prefill ([`holding_epd_spec`]), and the gateway takes that spec.
/// Each request carries one image. The request placed ahead keeps the
/// prefill's one send, and the controller named its encoder. The next
/// request is answered the controller's ticket and waits on it: it holds
/// no worker ahead of its turn. Once the request ahead is let go the
/// controller tells the turn, and its answer places the request that
/// waited: the pair and the item's encoder.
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

/// A gateway under the controller `served`, which is told one regular gRPC
/// worker of [`MODEL`] at `url`: the gateway follows that worker, its
/// session stands, and its own engine runs the controller's spec, whose
/// limit that engine's page shows (`worker_follower_tests::counted_here`).
/// With it a stage of the single mode over the gateway's own registries.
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

/// One turn of `stage` for the request of `ctx`, under a recorder of its
/// own. The stage counts where it selects, behind its wait, so each poll
/// runs under that recorder. Answers the stage's own answer, and whether
/// the selection series counted a controller's placement.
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

/// One turn of the single stage for a generate request of [`MODEL`], a
/// tenant's request of three token ids ([`accepted_now`]). A request that
/// is `sized` carries the tenant limiter's cell, so its ask states its
/// body's size under a limit of tokens: the count of those ids. For a
/// request the stage placed the answer is whether its controller's answer
/// placed it, as the selection series counts it ([`turn_counted`]). For
/// one the stage refused it is the refusal, and the request holds no
/// worker.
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

/// Asks turns of the single stage ([`single_turn`]) until its controller
/// refuses one, [`WITHIN`] at most, each request `sized` or stating no
/// size. Answers that refusal, how many requests were asked ahead of it,
/// placed or refused here, and how many the controller's answer placed.
///
/// A request whose answer came behind the wait is decided by the gateway's
/// own engine, against that engine's own budget, which is no fault. Its
/// placement is counted with the others. Its refusal moves that engine's
/// own count (`worker_follower_tests::counted_here`), and is passed over:
/// the case waits a moment and asks on, since a turn that asks nobody never
/// waits. So the refusal this answers moved no count of the gateway's own
/// engine: it is the controller's. A wait that runs out says its counts.
///
/// The controller counts such a late ask too, and may have passed it while
/// this engine refused it. So the controller's budget is spent by the asks
/// ahead of its refusal, placed or passed over, and not by the placed ones
/// alone.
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
                // Decided here behind the wait, and refused by this
                // engine's own budget.
                Err(_) if counted_here(app, "refused") != refused_here => {
                    passed_over += 1;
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

/// A limit its controller counts refuses a gRPC single request. The
/// controller's spec takes three requests a minute by admission, in
/// `enforce`, and the controller charges every ask of the gateway. So its
/// answers place three requests at the most, and an ask behind its budget
/// is refused: the stage answers the limit's 429 under the limit's own
/// code, with the seconds until the limit has room as its `Retry-After`,
/// and the request takes no worker. That refusal moved no count of the
/// gateway's own engine ([`asked_until_refused`]): it is the controller's.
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

/// Without the tenant limiter's three-token charge, a frame would never exhaust the budget.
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

/// A regular retry states its retained plan's token count to its controller:
/// with `tried` populated (as the pipeline does), the controller skips a repeat
/// admission charge and settles prompt usage beyond the stated size at lease end.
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

                // Restart with a fresh budget if a local fallback answered the probe;
                // a controller pass means the retry did not debit excess prompt tokens.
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

/// An encode request is charged once in a limit its controller counts: at
/// its first ask. The controller's spec picks the pair's decode behind its
/// prefill ([`picking_the_decode_later`]), under one limit of its
/// admission's requests in `enforce` with room for far more requests than
/// the case asks. The request carries one image. The stage then asks its
/// controller twice for it: for its encoder and its pair, and for its
/// decode again behind the prefill's send. The controller's admin page
/// tells what the limit passed (`worker_follower_tests::limit_counted`).
///
/// Each ask for a request is counted there once, whether its answer comes
/// in time or late, so the count stands between the requests the controller
/// placed and the requests the case asked for. The decode's call, by which
/// the controller issues the decode it counts the request on, moves the
/// count nowhere.
///
/// A selection whose answer came late is the gateway's own, and a call that
/// took no decode leaves the first one: both are passed over, and the next
/// request asked.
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
    // The gateway's own objects of the two decodes, and a client for each.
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
    // The controller's counts on the prefill and on each decode.
    let read = || rows.map(|row| served.counted_on(row));

    let start = limit_counted(served.admin, "passed").await;
    // The requests the case asked for, and those the controller placed.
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
            // The decode the controller issued by the call, where it issued
            // one.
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

/// A gateway of `settings` under the controller `served`, with a stage of
/// `mode` over its own registries: [`stage_at`]'s own future, at that
/// controller's address.
fn stage_under(
    served: &Served,
    settings: RouterConfig,
    pushed: Digest,
    told: usize,
    mode: WorkerSelectionMode,
) -> impl Future<Output = (AppContext, WorkerSelectionStage)> {
    stage_at(served.address, settings, pushed, told, mode)
}

/// A gateway of `settings` that dials its controller at `address`, with a
/// stage of `mode` over its own registries. The gateway holds the `told`
/// workers its controller told, its session stands, and its own engine
/// runs the controller's spec, whose digest is `pushed`.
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

/// A spec whose one binding takes the requests of a band over `default`,
/// a pair's where `pair`: a request of any other band is bound to nothing.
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

/// Counts a placed request's send as its dispatch would (`CountAtSend`): a
/// pair's count rides its prefill's load, a single request's its worker.
/// [`route_rules::refused_once`] tells a late local placement apart by this count.
fn count_sent(workers: &WorkerSelection, ahead: Option<PrefillAhead>) {
    match ahead {
        Some(mut ahead) => ahead.take_count().count(),
        None => workers.take_count().count(),
    }
}

/// One turn of `stage` for the request `ctx` holds. For a request the stage
/// placed the answer is whether its controller's answer placed it
/// ([`turn_counted`]). For one the stage refused it is the refusal's status
/// and code, and the request holds no worker.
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

/// One turn of `stage` for a generate request of [`MODEL`] under the
/// priority header `class`: a tenant's where `caller`, as [`accepted_now`]
/// prepares one, and else a request that states no caller. Its answer is
/// [`turned`]'s.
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

/// Whose request a case asks its stage for.
#[derive(Clone, Copy)]
enum Asker {
    /// A request that states nothing of its caller.
    Nobody,
    /// A request of the tenant of this key.
    Tenant(&'static str),
    /// A request that carries [`CANARY_HEADER`] under this value, and
    /// states no caller.
    Carrying(&'static str),
    /// A request of the session of this key, carried under
    /// [`SESSION_HEADER`]: it states no caller.
    Keyed(&'static str),
}

/// The header a canary by a header reads in these cases.
const CANARY_HEADER: &str = "x-canary";

/// The header a spec of these cases reads a request's session key by.
const SESSION_HEADER: &str = "x-session";

/// A session that a share of 50 takes. A share is drawn by the session's
/// key alone, so the key falls on that side at every run, as it does at
/// every replica of a controller.
const TAKEN: &str = "talk-01";

/// Two sessions that a share of 50 leaves, by the same draw.
const LEFT: [&str; 2] = ["talk-00", "talk-03"];

/// The headers of a request that carries `name` under `value`, and no
/// other header.
fn carrying(name: &'static str, value: &'static str) -> HeaderMap {
    let mut carried = HeaderMap::new();
    carried.insert(name, HeaderValue::from_static(value));
    carried
}

/// One turn of `stage` for a generate request of [`MODEL`] of `asker`. Its
/// answer is [`turned`]'s. A stage of the encode mode is asked for an
/// encode request of that asker: the request carries one image, and the
/// stage's own call states its caller and reads its headers, as it does
/// for a route's request.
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

/// A request under a controller is taken by the binding its caller's band
/// names, in a stage of `mode`. The controller's spec binds the bands over
/// `default` alone ([`binding_the_bands_over_default`]), and the gateway
/// takes that spec. Its cap of 200 lets the engine ask for the band of
/// `interactive` or `system` from the priority header, with or without
/// tenant meta. The controller's own answer places such a request.
///
/// A request under no priority header or under `bulk` is bound to nothing.
/// The stage answers it the 501 of a model with no plan bound, and the
/// request takes no worker.
///
/// An answer that comes behind the stage's wait leaves its request to the
/// gateway's own engine, which runs the same spec. So the case asks until
/// the controller's own answer places a request, and a wait that runs out
/// says the last answer. What is bound holds whoever decides.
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

/// The stock single spec under one limit of its one admission
/// ([`placement::hold::limited_spec`]): `amount` requests a minute by
/// admission, under `count-only`.
fn counting_to(amount: u32) -> PolicySpec {
    let document = PolicySpec::preset("round_robin").expect("a stock preset");
    let limits = serde_json::json!([
        { "by": "admission", "requests_per_minute": amount, "mode": "count-only" }
    ]);
    placement::hold::limited_spec(document, limits)
}

/// One request of `stage`, of `asker` ([`turn_as`]), counted in `asked`.
/// The stage must place it, whoever decides it: a refusal fails the case
/// with the refusal's words. Says whether its controller's own answer
/// placed it.
///
/// A request the gateway's own engine placed may have waited for nothing:
/// the link refuses an ask it has no credit for before anything is sent,
/// and one of a session that does not stand. The link's own tasks run on
/// the case's thread. So this waits a short while behind such a request:
/// a case that asks again and again leaves those tasks their turns, and
/// its own wait its end.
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
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    answered
}

/// Asks requests of `stage`, single ones or pairs by its mode, until its
/// controller's own answer has placed `wanted` of them, and says how many
/// it asked. Each is a request of the asker `asker` names for it
/// ([`asked_once`]).
///
/// The stage waits a short while for its controller's answer, and that
/// wait is the ask's budget. A request whose answer comes later is placed
/// by the gateway's own engine, which runs the same spec. The controller
/// decides an ask that reaches it inside the budget, whatever becomes of
/// its answer. One that reaches it later is answered busy: nothing of it
/// is decided or counted. So a count the controller keeps of the requests
/// it decides stands between `wanted` and the requests asked. It holds the
/// `wanted` ones when this returns: each was decided, and counted, before
/// its answer left.
///
/// A wait that runs out says how many were asked and how many the
/// controller's answer placed.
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

/// A limit its controller counts under `count-only` refuses no gRPC
/// request. The controller's spec takes three requests a minute by
/// admission, under `count-only` ([`counting_to`]). The case asks until
/// the controller's own answer has placed two requests more than that
/// budget holds ([`asked_until_answered`]): the stage places every request
/// and refuses none.
///
/// The controller's admin page tells what its limit counted
/// (`worker_follower_tests::limit_counted`): each request the controller
/// decided once, under `passed` while the budget had room and under
/// `would-refuse` behind it, and none under `refused`. The budget refills
/// evenly, one request in twenty seconds, and the asks end inside twenty.
/// So one at least of the five requests the controller's answer placed
/// stands under `would-refuse`.
#[tokio::test]
async fn a_limit_its_controller_counts_under_count_only_refuses_no_grpc_request() {
    use crate::app_context::worker_follower_tests::limit_counted;

    const BUDGET: u32 = 3;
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

/// A spec whose one `single` binding names a shadow: `next`, a twin of its
/// live profile `live`. Each takes its workers in turn.
fn shadowed() -> PolicySpec {
    let text = r#"{"apiVersion":"smg.policy/v1","generation":1,
        "profiles":{"live":{"filter":["healthy"],"pick":"round-robin"},
                    "next":{"filter":["healthy"],"pick":"round-robin"}},
        "bindings":[{"match":{"model":"*"},"profile":"live","shadow":"next"}]}"#;
    serde_json::from_str(text).expect("a policy spec")
}

/// A shadow of its controller's spec is decided beside each gRPC request
/// the controller decides. The controller's spec binds every request to
/// the profile `live` and names that profile's twin as the binding's
/// shadow ([`shadowed`]). The gateway takes that spec and asks its
/// controller for each single request. The controller decides the shadow
/// behind its live decision and counts it: one shadow decision of the
/// binding's `single` side for each request it decides ([`asked_once`]).
///
/// One worker stands and the twin picks it too, so a shadow agrees. One
/// the controller leaves unasked for want of budget is counted as skipped.
/// So the case asks until the page tells five shadows that agreed, and
/// holds that none picked another worker or made another outcome. A wait
/// that runs out says the counts. The stage places each request, whoever
/// decides it: a shadow serves none.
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

/// How a case's canary names its requests: by `tenants`, by a header, or
/// by a share of the sessions.
#[derive(Clone, Copy)]
enum Draw {
    Tenants,
    Header,
    Share,
}

impl Draw {
    /// The canary's rule in a spec's words: the requests of [`OWN_TENANT`],
    /// the requests that carry [`CANARY_HEADER`] under `on`, or a share
    /// of 50.
    fn rule(self) -> serde_json::Value {
        match self {
            Self::Tenants => serde_json::json!({ "tenants": [OWN_TENANT] }),
            Self::Header => serde_json::json!({
                "header": { "name": CANARY_HEADER, "values": ["on"] },
            }),
            Self::Share => serde_json::json!({ "percent": 50 }),
        }
    }

    /// Lists what this rule reads in `spec`, including its tenant. A canary
    /// by a header reads one its spec's view lists. A share is drawn by a
    /// request's session key, which the view reads from a listed header.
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

    /// A request the canary takes.
    fn own(self) -> Asker {
        match self {
            Self::Tenants => Asker::Tenant(OWN_TENANT),
            Self::Header => Asker::Carrying("on"),
            Self::Share => Asker::Keyed(TAKEN),
        }
    }

    /// The `turn`-th request the canary leaves, from one on: another
    /// tenant's, or one that carries the header under another value, in
    /// turn with one that states nothing. A share leaves the requests of
    /// two sessions, in turn: a request of no session is drawn by itself.
    fn other(self, turn: u32) -> Asker {
        match (self, turn % 2 == 1) {
            (Self::Share, odd) => Asker::Keyed(LEFT[usize::from(odd)]),
            (_, false) => Asker::Nobody,
            (Self::Tenants, true) => Asker::Tenant("auth:third"),
            (Self::Header, true) => Asker::Carrying("off"),
        }
    }
}

/// A spec whose one `single` binding names a canary and a shadow. The
/// canary's profile `next` takes the requests `by` names, and the shadow
/// `twin` is asked beside every request the canary does not decide. Each
/// profile takes its workers in turn.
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
            "shadow": "twin",
            "canary": canary,
        }],
    });
    by.viewed_in(&mut spec);
    serde_json::from_value(spec).expect("a policy spec")
}

/// A canary by `tenants` of its controller's spec takes its tenant's gRPC
/// requests and no others. The controller's spec gives the requests of
/// [`OWN_TENANT`] to a canary and names a shadow on the same binding
/// ([`canaried`]). The gateway takes that spec and states each
/// request's tenant with its ask. A request the canary decides asks no
/// shadow, and the shadow is decided beside every other request the
/// controller decides. So the controller's count of shadow decisions says
/// who decided.
///
/// The tenant's requests come first, until the controller's own answer has
/// placed four ([`asked_until_answered`]): the page tells no shadow
/// decision beside them. Requests of another tenant and of no caller
/// follow, until the controller's own answer has placed four: the page
/// tells one shadow decision for each such request the controller decided,
/// and none that picked another worker or made another outcome. The stage
/// places each request, whoever decides it.
///
/// `by` says how the canary names its requests. Under a header the
/// requests that carry it under its value stand in the tenant's place,
/// and the others carry it under another value or state nothing
/// ([`Draw`]). The one worker stands at `port`.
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

/// The spec of [`shadowed_pair`] for a stage of the pair mode, or of the
/// encode mode where `epd`. Where `canary` names a draw, the binding's
/// canary takes the pairs that draw names. The spec lists the tenant or
/// header that the draw reads.
fn pair_shadowed_by_side(epd: bool, canary: Option<Draw>) -> PolicySpec {
    let mut spec = shadowed_pair(epd, canary.map(Draw::rule));
    if let Some(by) = canary {
        by.viewed_in(&mut spec);
    }
    serde_json::from_value(spec).expect("a policy spec")
}

/// A gateway's stage of `mode`, the pair mode or the encode mode, under a
/// controller that serves the spec of [`pair_shadowed_by_side`] for that
/// mode. The pair mode's stage stands over the one prefill and the one
/// decode its controller told, at `port` and the port behind it. The
/// encode mode's stands over an encoder, a prefill and a decode at the
/// three ports from `port` on ([`fleet`]).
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

/// Each side's shadow of its controller's spec is decided beside each gRPC
/// pair the controller decides. The controller's spec binds every pair to
/// the profile `live` on each side and names that profile's twin as each
/// side's shadow ([`pair_shadowed_by_side`]). The gateway takes that spec
/// and asks its controller for each pair. The controller decides each
/// side's shadow behind the pair's decision and counts it: one shadow
/// decision a side for each pair it decides ([`asked_once`]).
///
/// One prefill and one decode stand and the twin picks them too, so each
/// side's shadow agrees. One the controller leaves unasked for want of
/// budget is counted as skipped. So the case asks until the page tells
/// five shadows that agreed on each side, and holds that none picked
/// another worker or made another outcome ([`each_side_is_shadowed`]). A
/// wait that runs out says the counts. The stage places each pair, whoever
/// decides it: a shadow serves none.
///
/// The pairs are a pair's own requests in a stage of the pair mode, and
/// encode requests of one image each in a stage of the encode mode: `mode`
/// says which, and `port` the first port of the workers.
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

/// A canary by `tenants` of its controller's spec takes its tenant's gRPC
/// pairs whole and no others. The controller's spec gives each side of the
/// pairs of [`OWN_TENANT`] to a canary and names a shadow on each side of
/// the same binding ([`pair_shadowed_by_side`]). The gateway takes that
/// spec and states each pair's tenant with its ask. A pair the canary
/// decides asks no side's shadow, and each side's shadow is decided beside
/// every other pair the controller decides. So the controller's count of a
/// side's shadow decisions says who decided.
///
/// The tenant's pairs come first, until the controller's own answer has
/// placed four ([`asked_until_answered`]): the page tells no shadow
/// decision of either side beside them. Pairs of another tenant and of no
/// caller follow, until the controller's own answer has placed four: the
/// page tells one shadow decision a side for each such pair the controller
/// decided, and none that picked another worker or made another outcome
/// ([`each_side_is_shadowed`]). The stage places each pair, whoever
/// decides it.
///
/// The pairs are a pair's own requests in a stage of the pair mode, and
/// encode requests of one image each in a stage of the encode mode: `mode`
/// says which, and `port` the first port of the workers. `by` says how the
/// canary names its pairs: under a header the pairs that carry it under
/// its value stand in the tenant's place ([`Draw`]). Under a share the
/// pairs of one session that the share takes stand there, and the pairs
/// of two sessions that it leaves follow: no session's pairs are split.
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
