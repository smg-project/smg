//! Loopback controller and synthetic fleets. The bands in `fill` set only the gateway
//! rows' running ceiling (see `READS_LOADS`). The intended reports model ties from leases.
//!
//! For wire requests without a prompt size, leases book no token work. Dispatch credits
//! one request's work (mean prefill) until the member's next report. Gateway rows need
//! a single least-loaded member. From 128 members, the lowest band would tie and credits
//! would rotate the pick. Rows without session dispatches would space bands one request apart.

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
/// Use the controller's sent-prefix tree for hashed prompts.
const HASHED_PRESET: &str = "cache_aware";
/// Tokens per minute. No run exhausts this budget.
const BUDGET: u32 = u32::MAX;
/// Sent tokens per worker. No run reaches this limit.
const ROOM: u32 = u32::MAX;

/// Match the engine's `pair_classes` plan.
const PAIR_PLAN: &str = r#"{
  "apiVersion": "smg.policy/v1",
  "profiles": {
    "side": { "filter": ["healthy", "not-overloaded", "not-tried"], "score": ["least-load"], "pick": "best" }
  },
  "bindings": [
    { "plan": "pd-pair", "profile": { "prefill": "side", "decode": "side" } }
  ]
}"#;

/// Base requests per planned report. Even all the row's leases together must stay
/// below this so builds with and without leases would see the same costs.
pub(super) const HELD: u32 = 1 << 21;
/// Gateway band spacing in requests. Even crediting every dispatch to one member
/// must leave it below the next band.
const APART: u32 = 2 * HELD;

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
        // Joining also catches a serving thread that failed before the stop.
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

/// Count rows poll hourly to avoid charging a fleet poll's allocations to decisions.
/// An explicit regime count overrides this, even for zero streams (see [`regimes`]).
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

/// `DECIDE_STREAM_REGIMES` sets the number of `WatchRegime` streams. The monitor then polls
/// every second and each watch reports every model at that shortest interval.
/// Compare four streams against zero at equal run length. Counts include polls,
/// stream ticks and reader work.
fn regimes() -> Option<usize> {
    let count = env::var("DECIDE_STREAM_REGIMES").ok()?;
    Some(count.parse().expect("a count of regime streams"))
}

/// One SplitMix64 draw per swap fixes the shuffle across builds. At 8 and 64 members,
/// bands alternate between one and two rows. At 512, they alternate between eight and
/// sixteen so the first alone has more members than a pick has places.
fn bands(members: u32) -> Vec<u32> {
    let rows = usize::try_from(members).expect("a count that fits");
    let mut order: Vec<usize> = (0..rows).collect();
    let mut state = DEAL;
    for last in (1..rows).rev() {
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

/// Synthetic hostnames do not resolve. Repeated failed probes would eventually
/// leave no healthy picks. Keep members ready after connect for the whole run.
fn unprobed() -> HealthPolicy {
    HealthPolicy {
        probes: false,
        ..HealthPolicy::default()
    }
}

/// In encode rows, the encoder pushes to prefill over a shared connector.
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

/// Use the controller's stage registry for load limits. Enforced scheduling requires
/// a host that can hold requests. Try to build HTTP clients before the first poll.
/// Lazy builds can inflate decision costs and occupy both runtime threads of a pair
/// count cell. Under instruction counting the controller may close a session if
/// that delays reading Hello past its deadline.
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
            // Use the same runtime for encoder and prefill so they can hand off the item.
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
    let spec = match shape.road.sent() {
        Some(term) => AppliedSpec::validate_in(&sending(&document, term), catalog, &[]),
        None => AppliedSpec::validate(&document),
    };
    let spec = spec.expect("the document validates");
    store.apply(spec).expect("above the unbound start");
    let (first, on_file) = (model(0), objects.checkpoint(store).rows);
    for &(role, _) in sides {
        let serves = |row: &&WorkerRow| row.facts.role == role && row.facts.models.contains(&first);
        let ids: Vec<_> = on_file.iter().filter(serves).map(|row| row.id).collect();
        assert_eq!(ids.len(), shape.members as usize, "the {role:?} members");
        filled::filled(&ids, &first);
    }
    // The accessor can panic if no client builds. Stop trying on the first panic.
    // A poll of such a worker yields no report and the run continues.
    for member in objects.registry().get_all() {
        let built = panic::catch_unwind(AssertUnwindSafe(|| {
            member.http_client();
        }));
        if built.is_err() {
            break;
        }
    }
}

/// With [`BUDGET`] and no load limit, admission charges each request without holding it.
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

/// One enforced queue covers negative priorities. The limit reads `term` on the single
/// role. With [`ROOM`] per worker, requests are booked at filing and placed without tickets.
fn sending(document: &PolicySpec, term: &str) -> PolicySpec {
    let mut written = serde_json::to_value(document).expect("the document serializes");
    let load_limit = serde_json::json!({ "limit": ROOM, "metrics": [{ "name": term }] });
    let scheduler = serde_json::json!({
        "mode": "enforce",
        "retry_after_s": { "min": 1, "max": 2 },
        "queues": [{ "priority": -1, "size": 8, "timeout_ms": 1000 }],
    });
    written["admissions"] = serde_json::json!({ "batch": {
        "load_limits": { "single": [load_limit] },
        "scheduler": scheduler
    } });
    written["bindings"][0]["admission"] = "batch".into();
    serde_json::from_value(written).expect("a well-formed document")
}

/// Serves a controller over the shape's fleet; returns once it leads.
pub(super) fn serve(shape: Shape) -> Served {
    // Match the stock process, which installs no process recorder. Workers keep
    // gauge handles so the count excludes building a key per lease.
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
                    let _ = stopped.await;
                });
                let told = async {
                    assert_eq!(readiness.wait_for(State::Leader).await, Some(State::Leader));
                    // Keep the readers on the controller runtime until shutdown.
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
