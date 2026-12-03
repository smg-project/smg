//! The encode stage of a gateway under a controller. The controller is
//! asked for an encode request's pair and its item's encoder ahead of the
//! stage's admission, and its decision places the request on the gateway's
//! own objects of them. Where the controller gives no answer, the gateway's
//! own engine decides the request.
//!
//! The cases stand on the two targets that build the controller's client.
#![cfg(any(target_os = "linux", target_os = "macos"))]

use std::{collections::BTreeSet, net::SocketAddr, sync::mpsc};

use axum::http::StatusCode;
use openai_protocol::common::CachePartition;
use smg_grand_central::{
    document::PolicySpec,
    service::controller::{Controller, Scope, State},
    store::{MemoryStore, Registrant},
    worker_host::{self, Members, Objects},
};
use tokio::sync::oneshot;

use super::{
    tests::{dispatch_ctx, ec_registry, grpc_wire, retained_plan},
    *,
};
use crate::{
    app_context::{worker_follower_tests::controller_config, AppContext},
    config::{RouterConfig, RoutingMode},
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

/// A controller served on a thread of its own: a case tells it workers, and
/// holds its thread still to make it hang.
struct Served {
    address: SocketAddr,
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
    let document = document.expect("the encode presets");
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
            controller
                .identity_as_told("gateway")
                .expect("a listener of the configuration");
            controller
                .spec_file(path)
                .await
                .expect("the controller takes the file's spec");
            let address = controller
                .addresses()
                .of(Scope::Gateway)
                .expect("the gateway scope is mounted");
            let parts = (
                address,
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
    let (address, mut readiness, store, holder) = told.await.expect("the controller is bound");
    assert_eq!(readiness.wait_for(State::Leader).await, Some(State::Leader));
    Served {
        address,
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
    fn tell(&self, worker: &dyn Worker) {
        let mut stated = worker_host::facts(worker, None);
        stated.incarnation = 1;
        // What a registration states beside the object: the worker's end of
        // the encode handoff, and that it takes images.
        stated.encode = encode_offer(worker);
        stated.vision = true;
        let told = self.holder.upsert(&self.store, stated, Registrant::Control);
        let id = told.expect("the controller's store takes the row").id();
        let revision = self.holder.read_row(id).expect("the row stands").revision;
        self.holder.connect_row(&self.store, id, revision);
    }

    /// Holds the controller's one thread still: its session stands, and it
    /// answers nothing until the case uses the sender this answers.
    async fn held(&self) -> mpsc::Sender<()> {
        let (held, holding) = oneshot::channel::<()>();
        let (let_go, gone) = mpsc::channel::<()>();
        drop(self.its_thread.spawn(async move {
            assert!(held.send(()).is_ok(), "the case waits for the hold");
            let _ = gone.recv();
        }));
        holding.await.expect("the controller's thread is held");
        let_go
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
    let held = || {
        let held = app.worker_registry.get_all();
        held.len() == workers && held.iter().all(|worker| worker.is_healthy())
    };
    until("the workers the gateway holds", held).await;
    until("the session with the controller", || stands(app)).await;
    let engine = app.policy_registry.engine();
    let engine = engine.expect("the gateway's own engine");
    until("the controller's spec in force", || {
        engine.spec().names_target()
    })
    .await;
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
    selected.map(|(selected, _let_go)| selected)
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
    let pictured = || {
        let mut stated = EncodeStated::default();
        if !items.is_empty() {
            stated.media.images = 1;
        }
        stated
    };
    let admitted =
        stage.admit_encode_prefill_decode_workers(MODEL, inputs, None, items, demand, pictured);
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

/// Asks until the controller's answer places a request ([`select_one`]),
/// [`WITHIN`] at most, and answers that selection. While the controller's
/// own lists hold no fleet it sheds, and its shed is the request's answer.
/// An answer that comes behind the wait leaves its request to the gateway's
/// own engine. Neither is a fault: the case asks again.
async fn the_controller_places(stage: &WorkerSelectionStage) -> Selected {
    the_controller_places_held(stage).await.0
}

/// [`the_controller_places`], with what that selection holds ([`Held`]). A
/// selection that is asked again was let go first.
async fn the_controller_places_held(stage: &WorkerSelectionStage) -> (Selected, Held) {
    let asked = async {
        loop {
            match select_held(stage, &[vec![7]], one_image(None), None).await {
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
/// A request whose pair the route's own rule refuses is asked, and its
/// answer's pair is passed over: the request carries a cache partition
/// field no worker gives its engine, so the gateway refuses it as it does
/// with no controller.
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
        let selected = the_controller_places(&stage).await;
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
    }

    let salted = EpdDemands {
        partition: CachePartitionDemand::of(&CachePartition {
            cache_salt: Some("salt"),
            ..CachePartition::default()
        }),
        ..one_image(None)
    };
    for _ in 0..4 {
        let refused = select_one(&stage, salted, None).await.err();
        assert_eq!(refused, Some(StatusCode::BAD_REQUEST));
    }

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

/// Three requests the stage asks no controller for, under a session that
/// stands beside a controller that places the next request it is asked.
/// One is pinned to a wire. One carries no item. One names its worker: the
/// crate asks no controller of it, and the gateway's own engine holds its
/// pair to that worker. Each is placed by the gateway's own engine, on the
/// one pair there is, in one poll of the admission: the stage waited for
/// nobody. Every row is read before any is judged, so a turned line of the
/// stage shows in its own row.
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

    let wire = WireConstraint {
        runtime: RuntimeType::Vllm,
        connection: ConnectionMode::Grpc,
        requires_media_refs: false,
        pipeline: PipelinePin::Any,
        hints: false,
        detail: false,
    };
    let mut naming = HeaderMap::new();
    naming.insert("x-smg-target-worker", HeaderValue::from_static("0"));
    let image: &[Vec<u8>] = &[vec![7]];
    let own = [
        ("is pinned to a wire", image, one_image(Some(wire)), None),
        ("carries no item", &[][..], no_item(), None),
        ("names its worker", image, one_image(None), Some(&naming)),
    ];
    let mut read = Vec::new();
    for (what, items, demand, headers) in own {
        let selected = select(&stage, items, demand, headers).await;
        let selected = selected.map(|one| (one.placed, one.pair == pair, one.polls));
        read.push((what, selected));
    }
    let own_in_one_poll: Result<_, StatusCode> = Ok(((0, 1), true, 1));
    assert_eq!(
        read,
        [
            ("is pinned to a wire", own_in_one_poll),
            ("carries no item", own_in_one_poll),
            ("names its worker", own_in_one_poll),
        ]
    );
    assert!(stands(&app), "the session stood throughout");

    served.stopped().await;
}

/// A retry of an encode request asks no controller. It is pinned to its
/// retained plan's wire and selects its pair alone, by the pair's own
/// admission: no line of the encode ask runs for it. Under a session that
/// stands, beside a controller that places the request it is asked, the
/// gateway's own engine places each retry in one poll, and its decode tells
/// the controller no end.
#[tokio::test]
async fn a_retry_of_an_encode_request_is_the_gateways_own_under_a_controller() {
    let served = served().await;
    let told = fleet(9000);
    for worker in &told {
        served.tell(worker.as_ref());
    }
    let (app, stage) = encode_gateway(Some(served.address)).await;
    following(&app, 3).await;
    let asked = the_controller_places(&stage).await;
    assert!(asked.polls > 1, "an ask waits for its answer");
    let [_, _, decode] = told.map(|worker| worker.url().to_owned());

    let plan = retained_plan(&[1, 2, 3]);
    for _ in 0..4 {
        let mut ctx = dispatch_ctx(MODEL, grpc_wire(RuntimeType::Vllm));
        let mut polls = 0;
        {
            let mut retried = std::pin::pin!(stage.reselect(&mut ctx, &plan));
            let polled = std::future::poll_fn(|context| {
                polls += 1;
                retried.as_mut().poll(context)
            });
            polled.await.expect("a pair for the retry");
        }
        assert_eq!(polls, 1, "the retry waited for nobody");
        let placed = ctx.workers.as_ref().and_then(WorkerSelection::decode);
        let placed = placed.expect("the retry's pair");
        assert_eq!(placed.url(), decode);
        assert!(!placed.tells_end(), "placed behind no ask");
    }
    assert!(stands(&app), "the session stood throughout");

    served.stopped().await;
}

/// A controller's refusal is an encode request's answer. The controller
/// holds a spec and no worker of the model, so it sheds every request. The
/// gateway holds an encoder, a prefill and a decode its controller was
/// never told: its own engine places every request it is asked. A request
/// the controller sheds inside the wait is answered 503. No classic line
/// names a gap behind the shed, and the gateway's own engine is asked
/// neither first nor once more. A request whose answer came behind the wait
/// is decided here and placed, so the case asks until one is shed.
#[tokio::test]
async fn a_controllers_shed_is_an_encode_requests_answer() {
    let served = served().await;
    let (app, stage) = encode_gateway(Some(served.address)).await;
    for worker in fleet(8960) {
        hold_here(&app, worker);
    }
    following(&app, 3).await;

    let shed = async {
        loop {
            match select_one(&stage, one_image(None), None).await {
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

    served.stopped().await;
}

/// A controller that hangs costs an encode request the wait and no more.
/// The ask goes out over a session that stands, no answer comes, and at the
/// wait's end the gateway's own engine decides the request. The case holds
/// the controller's one thread still while it asks.
#[tokio::test]
async fn an_encode_request_waits_the_wait_for_a_controller_that_hangs_and_is_decided_here() {
    let served = served().await;
    for worker in fleet(8970) {
        served.tell(worker.as_ref());
    }
    let (app, stage) = encode_gateway(Some(served.address)).await;
    following(&app, 3).await;
    let placed = the_controller_places(&stage).await;
    assert_eq!(placed.placed, (1, 0));

    let let_go = served.held().await;
    assert!(stands(&app));
    let began = Instant::now();
    let decided = select_one(&stage, one_image(None), None).await;
    let decided = decided.expect("the gateway's own engine places the request");
    assert_eq!(decided.placed, (0, 1));
    assert!(began.elapsed() >= placement::CONTROLLER_WAIT);
    // Decided here behind an ask over a session that stands: the request
    // tells the controller its end.
    assert!(decided.tells_end);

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
    assert!(app.prefill_admission.is_some(), "the admission is on");
    following(&app, 3).await;

    let image = [vec![7]];
    for _ in 0..4 {
        let (first, held) = the_controller_places_held(&stage).await;
        assert_eq!(first.placed, (1, 0), "the controller's, on the one prefill");

        let second = select_held(&stage, &image, one_image(None), None);
        let mut second = std::pin::pin!(second);
        // Ten times the wait for the controller's answer: the request is
        // past its ask, and it stands in the queue.
        let waits = tokio::time::timeout(10 * placement::CONTROLLER_WAIT, second.as_mut());
        assert!(
            waits.await.is_err(),
            "the next request waits for the prefill's place"
        );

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
