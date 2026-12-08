//! A controller served over a row's fleet: its configuration, the fleet's
//! fill with its bands, and the serving thread. A child of the bench's
//! root: it reads the root's private `Shape`, `Fleet`, `model` and the
//! common `filled`.

use std::{
    env,
    net::{Ipv4Addr, SocketAddr},
    panic::{self, AssertUnwindSafe},
    sync::{mpsc as std_mpsc, Arc},
    thread,
    time::Duration,
};

use smg_grand_central::{
    document::{AppliedSpec, PolicySpec, ShadowSpec},
    engine::Role,
    service::{
        controller::{Config, Controller, Listener, Scope, State, PRINCIPAL_ENTRY},
        proto::{grand_central_client::GrandCentralClient, RegimeRequest},
    },
    stages::StageRegistry,
    store::{
        EncodeHandoff, EncodeOffer, HealthPolicy, MemoryStore, Registrant, WorkerFacts, WorkerRow,
    },
    worker_host::{Members, Objects},
};
use smg_worker::metrics::handles;
use tokio::{runtime, sync::oneshot, task::JoinSet};
use tonic::{metadata::AsciiMetadataValue, Request};

use super::{filled, model, threads::RUNTIME, Fleet, Road, Shape};

const PRESET: &str = "least_load";
/// The document of a row of hashed prompts: the preset that reads sent
/// prefixes.
const HASHED_PRESET: &str = "cache_aware";
/// The budget of tokens a minute that a limited row's admission states: no
/// run spends it, so no request of the row is refused.
const BUDGET: u32 = u32::MAX;
/// The tokens a worker's sends may hold under a row's load limit: no run
/// reaches it, so no request of the row is held.
const ROOM: u32 = u32::MAX;

/// The pair plan of the pair count cell: the plan of the engine's own
/// pair cells (`pair_classes`), least load on each side.
const PAIR_PLAN: &str = r#"{
  "apiVersion": "smg.policy/v1",
  "profiles": {
    "side": { "filter": ["healthy", "not-overloaded", "not-tried"], "score": ["least-load"], "pick": "best" }
  },
  "bindings": [
    { "match": { "phase": ["prefill", "decode"] }, "plan": "pd-pair", "profiles": { "prefill": "side", "decode": "side" } }
  ]
}"#;

/// The requests every member reports beneath its band: more than a wire row
/// has decisions ([`wire`] checks each row's count), so no count of leases
/// on file reaches it and a lease on file moves no row's cost.
pub(super) const HELD: u32 = 1 << 21;
/// The requests between two bands of a row that tells its dispatches,
/// where a row that tells none has one: twice the floor beneath the bands,
/// so more than twice a wire row's decisions. A dispatch told is credited
/// to its member at one request's work (the load stage's mean prefill, a
/// request naming no size) until that member's next report, and every
/// dispatch of a row falls on its least member: the credits stay beneath
/// the next band, and a dispatch told moves no row's place.
const APART: u32 = 2 * HELD;

/// The seed of the order the members are dealt to their bands in.
const DEAL: u64 = 0x0B_A4D5;

/// A controller served on its own thread and runtime.
pub(super) struct Served {
    pub(super) addr: SocketAddr,
    pub(super) store: Arc<MemoryStore>,
    stop: oneshot::Sender<()>,
    thread: thread::JoinHandle<()>,
}

impl Served {
    pub(super) fn stop(self) {
        // The serve hears the stop unless it already ended, which its
        // thread's end tells.
        drop(self.stop);
        self.thread
            .join()
            .expect("the controller's thread ends cleanly");
    }
}

fn loopback() -> SocketAddr {
    SocketAddr::from((Ipv4Addr::LOCALHOST, 0))
}

fn listener(name: &str, scopes: &[Scope]) -> Listener {
    Listener::of(name.to_owned(), loopback(), scopes.to_vec(), None)
}

/// The binary's default shape on ephemeral loopback ports. A counted row
/// asks its members' loads once an hour: at the default interval a poll of
/// the whole fleet can fall inside a counted window, and its allocator
/// calls would be read as the decisions'.
///
/// Under the regime streams' knob ([`regimes`]) every row's monitor polls
/// each second, a counted row's too, so that its streams are told at
/// their shortest interval. Its count then holds the monitor's polls and
/// the streams' ticks beside the decisions: it is read with four streams
/// against none, over runs of one length.
fn config(shape: Shape) -> Config {
    let mut config = Config::of(
        "bench-controller".to_owned(),
        vec![
            listener("gateway", &[Scope::Gateway]),
            listener("control", &[Scope::Control]),
            listener("replication", &[Scope::Replication]),
        ],
        loopback(),
    );
    config.shutdown_settle = Duration::from_millis(10);
    config.shutdown_grace = Duration::from_secs(5);
    config.decide_shards = shape.deciders;
    if shape.counted {
        config.load_poll_interval = Duration::from_secs(3_600);
    }
    if regimes().is_some() {
        config.load_poll_interval = Duration::from_secs(1);
    }
    config
}

/// The regime streams a run holds open beside its rows, where
/// `DECIDE_STREAM_REGIMES` names a count: the load monitor then polls every
/// second, and each stream is told every model at that interval, the
/// shortest a stream is given. A count of 0 opens none under the same
/// monitor: the row a count of four is read beside.
fn regimes() -> Option<usize> {
    let count = env::var("DECIDE_STREAM_REGIMES").ok()?;
    Some(count.parse().expect("a count of regime streams"))
}

/// The band of each of `members` rows, a band a request above the one
/// before it. The rows are dealt in an order shuffled by a fixed seed to
/// bands of one row and of two by turns; over 512 members to bands of
/// eight and of sixteen, a sixty-fourth of the rows a unit.
fn bands(members: u32) -> Vec<u32> {
    let rows = usize::try_from(members).expect("a count that fits");
    let mut order: Vec<usize> = (0..rows).collect();
    let mut state = DEAL;
    for last in (1..rows).rev() {
        // One value of SplitMix64 a swap: the same order on every build.
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut drawn = state;
        drawn = (drawn ^ (drawn >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        drawn = (drawn ^ (drawn >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        drawn ^= drawn >> 31;
        let below = u64::try_from(last).expect("an index that fits") + 1;
        order.swap(last, usize::try_from(drawn % below).expect("an index"));
    }
    let unit = (rows / 64).max(1);
    let mut band_of = vec![0; rows];
    let (mut band, mut left) = (0, unit);
    for row in order {
        if left == 0 {
            band += 1;
            left = if band % 2 == 0 { unit } else { 2 * unit };
        }
        if let Some(its) = band_of.get_mut(row) {
            *its = band;
        }
        left -= 1;
    }
    band_of
}

/// The health policy of a member of the bench: its probes off. A member's
/// host resolves nowhere, so every probe of it fails, and a member that
/// fails the policy's count of probes in a row is taken for unhealthy. A
/// run longer than that patience found its fleet empty: the row's plan
/// keeps healthy members alone, and a decision that found none ended the
/// run. A member with its probes off is asked none and stays ready.
fn unprobed() -> HealthPolicy {
    HealthPolicy {
        probes: false,
        ..HealthPolicy::default()
    }
}

/// What a member of an encode plan's row says of an item's handoff: an
/// encoder pushes its output and a prefill takes it, over one connector. A
/// decode says nothing, and neither does a member of any other row.
fn offer(road: Road, role: Role) -> EncodeOffer {
    let mut said = EncodeOffer::default();
    if road.encodes() && matches!(role, Role::Encode | Role::Prefill) {
        said.handoff = EncodeHandoff::Push;
        said.producer = role == Role::Encode;
        said.consumer = role == Role::Prefill;
        said.connector = Some("bench".to_owned());
    }
    said
}

/// The shape's fleet: ready members under the row's preset as generation
/// 1, written through `objects`, the controller's holder of its worker
/// objects. No report is written for them ([`READS_LOADS`]):
/// the bands ([`bands`]) set each member's ceiling alone, at twice the
/// highest band's report, where a row that tells its dispatches stands its
/// bands apart ([`APART`]).
/// A shared fleet is one set of members that serve every model; fleets of
/// their own are the same count a model, over members that serve it
/// alone. A pair plan's row holds that many members a side, under the pair
/// cell's plan. An encode plan's row holds that many encoders too, under
/// the row's preset on each of its three sides: an encoder pushes an item's
/// output and a prefill takes it, over one connector ([`offer`]), and every
/// member of the row names one runtime.
///
/// The fill pays each member's HTTP client too. A worker object builds its
/// client at its first use. Left to the load monitor's first poll, on the
/// controller's runtime, the builds run beside a row's decisions and are
/// read as theirs, and a pair's two sides hold both runtime threads of a
/// count cell for as long as their builds take. A session that opens
/// meanwhile is read late, and a controller may end a session whose
/// `Hello` it reads later than its own bound on the wall clock: under an
/// instruction counter the builds outlast that bound many times over.
///
/// A worker's accessor panics where no client builds at all. The fill takes
/// the first such panic and asks no further member. The monitor's read of
/// such a worker brings no report, and the row runs on.
///
/// No member is probed ([`unprobed`]): each is ready by the connect signal
/// the fill gives it, for a run of any length.
///
/// `catalog` is the controller's own, which a row under a load limit is
/// validated over ([`sending`]).
fn fill(store: &MemoryStore, objects: &Objects<Members>, catalog: &StageRegistry, shape: Shape) {
    let models: Vec<String> = (0..shape.models).map(model).collect();
    let fleets: Vec<(String, Vec<String>)> = match shape.fleet {
        Fleet::Shared => vec![(String::new(), models)],
        Fleet::Own => models
            .into_iter()
            .enumerate()
            .map(|(fleet, model)| (format!("{fleet}-"), vec![model]))
            .collect(),
    };
    let sides: &[(Role, &str)] = if shape.road.encodes() {
        &[
            (Role::Prefill, "prefill"),
            (Role::Decode, "decode"),
            (Role::Encode, "encode"),
        ]
    } else if shape.road.pair() {
        &[(Role::Prefill, "prefill"), (Role::Decode, "decode")]
    } else {
        &[(Role::Single, "worker")]
    };
    let ceiling = if shape.frames {
        let highest = bands(shape.members).into_iter().max().unwrap_or(0);
        2 * (HELD + APART * highest)
    } else {
        2 * HELD
    };
    for (fleet, models) in &fleets {
        let rows = sides
            .iter()
            .flat_map(|&(role, name)| (0..shape.members).map(move |index| (role, name, index)));
        for (role, name, index) in rows {
            let key = format!("http://{name}-{fleet}{index}.fleet:8000");
            // An encoder hands an item to a prefill of its own runtime, so
            // an encode plan's row names one for every member. A member of
            // any other row names none, as it did.
            let engine_kind = if shape.road.encodes() {
                "bench".to_owned()
            } else {
                String::new()
            };
            let facts = WorkerFacts {
                key: key.clone(),
                engine: key,
                engine_kind,
                incarnation: 1,
                role,
                models: models.clone(),
                dp_size: 1,
                max_running: Some(ceiling),
                health: unprobed(),
                encode: offer(shape.road, role),
                ..WorkerFacts::default()
            };
            let written = objects.upsert(store, facts, Registrant::Control);
            let id = written.expect("the store takes the write").id();
            let revision = objects.read_row(id).expect("the row").revision;
            objects.connect_row(store, id, revision);
        }
    }
    let mut document = if shape.road.encodes() {
        PolicySpec::epd_presets(PRESET, PRESET, PRESET).expect("presets of this build")
    } else if shape.road.pair() {
        serde_json::from_str::<PolicySpec>(PAIR_PLAN).expect("a well-formed document")
    } else {
        let hashed = shape.road.hashed();
        let preset = if hashed { HASHED_PRESET } else { PRESET };
        PolicySpec::preset(preset).expect("a preset of this build")
    };
    document.generation = 1;
    if let Ok(sample) = env::var("DECIDE_STREAM_EXPLAIN_SAMPLE") {
        document.explain.sample = sample.parse().expect("an unsigned sampling rate");
    }
    let plain = shape.road == Road::Single;
    if let (true, Ok(shadow)) = (plain, env::var("DECIDE_STREAM_SHADOW")) {
        let twin = document.profiles[PRESET].clone();
        document.profiles.insert("twin".to_owned(), twin);
        let named = Some(ShadowSpec::Profile("twin".to_owned()));
        if shadow == "other" {
            let mut other = document.bindings[0].clone();
            "another-model".clone_into(&mut other.matcher.model);
            other.shadow = named;
            document.bindings.insert(0, other);
        } else {
            document.bindings[0].shadow = named;
        }
    }
    if shape.road.limited() {
        document = limited(&document);
    }
    // A row under a load limit is validated as the service validates a
    // document it is handed, over the controller's own catalog: an
    // admission under `enforce` asks a host that holds requests.
    let spec = match shape.road.sent() {
        Some(term) => AppliedSpec::validate_in(&sending(&document, term), catalog, &[]),
        None => AppliedSpec::validate(&document),
    };
    let spec = spec.expect("the document validates");
    store.apply(spec).expect("above the unbound start");
    // The first model's members of each side, read off the holder's cut.
    let (first, on_file) = (model(0), objects.checkpoint(store).rows);
    for &(role, _) in sides {
        let serves = |row: &&WorkerRow| row.facts.role == role && row.facts.models.contains(&first);
        let ids: Vec<_> = on_file.iter().filter(serves).map(|row| row.id).collect();
        assert_eq!(ids.len(), shape.members as usize, "the {role:?} members");
        filled::filled(&ids, &first);
    }
    // Asked for the build alone: the monitor's first poll finds the client.
    for member in objects.registry().get_all() {
        let built = panic::catch_unwind(AssertUnwindSafe(|| {
            member.http_client();
        }));
        if built.is_err() {
            break;
        }
    }
}

/// `document` under a limit of tokens: its first binding names an admission
/// that is on, with one limit of [`BUDGET`] tokens a minute for the
/// admission, in `enforce`. The admission states no load limit, so it holds no
/// request: every decision of the row is charged and placed.
fn limited(document: &PolicySpec) -> PolicySpec {
    let mut written = serde_json::to_value(document).expect("the document serializes");
    let limit = serde_json::json!({
        "by": "admission",
        "tokens_per_minute": BUDGET,
        "mode": "enforce",
    });
    written["admissions"] = serde_json::json!({ "batch": { "rate_limits": [limit] } });
    written["bindings"][0]["admission"] = "batch".into();
    serde_json::from_value(written).expect("a well-formed document")
}

/// `document` under a load limit: its first binding names an admission
/// that holds every band under zero in one queue, in `enforce`. Its one
/// load limit reads `term` on the `single` side against [`ROOM`] a worker,
/// which no run reaches: every request of the row is booked at its filing
/// and placed, and none takes a ticket.
fn sending(document: &PolicySpec, term: &str) -> PolicySpec {
    let mut written = serde_json::to_value(document).expect("the document serializes");
    let load_limit = serde_json::json!({ "used": { term: 1 }, "capacity_per_worker": ROOM });
    let scheduler = serde_json::json!({
        "mode": "enforce",
        "retry_after_s": { "min": 1, "max": 2 },
        "queues": [{ "priority": { "max": -1 }, "size": 8, "timeout_ms": 1000 }],
    });
    written["admissions"] =
        serde_json::json!({ "batch": { "load_limits": [load_limit], "scheduler": scheduler } });
    written["bindings"][0]["admission"] = "batch".into();
    serde_json::from_value(written).expect("a well-formed document")
}

/// Serves a controller over the shape's fleet; returns once it leads.
pub(super) fn serve(shape: Shape) -> Served {
    // The stock process's word at its start: it installs no recorder of the
    // process, and a worker object keeps the handle of its gauge. A row
    // counted without it builds a key at each lease, which that process
    // does not.
    handles::recorder_installed();
    let (ready, bound) = std_mpsc::channel();
    let thread = thread::Builder::new()
        .name("controller".to_owned())
        .spawn(move || {
            let runtime = runtime::Builder::new_multi_thread()
                .worker_threads(shape.threads)
                .thread_name(RUNTIME)
                .enable_all()
                .build()
                .expect("the controller's runtime");
            runtime.block_on(async move {
                let mut controller = Controller::bind(config(shape))
                    .await
                    .expect("the listeners bind");
                controller
                    .identity_as_told("gateway")
                    .expect("a listener of the configuration");
                if regimes().is_some() {
                    controller
                        .identity_as_told("control")
                        .expect("a listener of the configuration");
                }
                let store = controller.store();
                let catalog = controller.stage_registry();
                fill(&store, &controller.workers(), catalog, shape);
                let addresses = controller.addresses();
                let addr = addresses
                    .of(Scope::Gateway)
                    .expect("the gateway scope is mounted");
                let control = addresses
                    .of(Scope::Control)
                    .expect("the control scope is mounted");
                let mut readiness = controller.readiness();
                let (stop, stopped) = oneshot::channel::<()>();
                let serving = controller.serve(async {
                    // The bench's drop of its end is the stop.
                    let _ = stopped.await;
                });
                let told = async {
                    assert_eq!(readiness.wait_for(State::Leader).await, Some(State::Leader));
                    // The regime streams stand from here to the stop, read
                    // on this runtime: their reader's work counts too.
                    let mut watched = JoinSet::new();
                    for _ in 0..regimes().unwrap_or(0) {
                        let mut client = GrandCentralClient::connect(format!("http://{control}"))
                            .await
                            .expect("the control listener accepts");
                        let mut asked = Request::new(RegimeRequest::default());
                        asked.metadata_mut().insert(
                            PRINCIPAL_ENTRY,
                            AsciiMetadataValue::from_static("bench-autoscaler"),
                        );
                        let opened = client.watch_regime(asked).await;
                        let mut frames = opened.expect("a regime stream opens").into_inner();
                        watched.spawn(async move {
                            let mut told = 0_u64;
                            while let Ok(Some(_)) = frames.message().await {
                                told += 1;
                            }
                            assert!(told > 0, "a regime stream tells at its open");
                        });
                    }
                    ready
                        .send((addr, store, stop))
                        .expect("the bench waits for the address");
                    while let Some(read) = watched.join_next().await {
                        read.expect("a regime stream's reader ends cleanly");
                    }
                };
                let (served, ()) = tokio::join!(serving, told);
                served.expect("a clean stop");
            });
        })
        .expect("the controller's thread");
    let (addr, store, stop) = bound.recv().expect("the controller serves");
    Served {
        addr,
        store,
        stop,
        thread,
    }
}
