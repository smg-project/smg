use std::collections::{BTreeSet, HashMap};

use openai_protocol::worker::WorkerStatus;
use smg_grand_central::document::{AppliedSpec, PolicySpec};
use smg_worker::{
    connection::engine::EngineConnection,
    health::{circuit_breaker::CircuitState, resilience::ResolvedResilience},
    identity::{
        basic::{BasicWorker, WorkerMetadata, MOONCAKE_CONNECTOR, NIXL_CONNECTOR},
        error::WorkerResult,
    },
    settings::PdPairingMode,
};

use super::*;
use crate::routers::common::{placement::tests::engine_on, snapshot::test_support::counted};

const MODEL: &str = "test-model-walks";
const SIDE: usize = 64;
/// How often one pick may ask a decode. A walk for each prefill asks it `SIDE` times.
const FEW: usize = SIDE / 4;

const NIXL: &str = NIXL_CONNECTOR;
const MOONCAKE: &str = MOONCAKE_CONNECTOR;

/// The versions and the connectors that a side's workers state in turn.
type Turns = [(&'static str, &'static str); 2];

fn worker(at: usize, role: WorkerType, (version, connector): (&str, &str)) -> Arc<dyn Worker> {
    let url = format!("grpc://{role}:{at}");
    let version = [("version", version)];
    windowed_worker_on(&url, MODEL, role, &version, Some(connector), None)
}

fn registered(workers: impl IntoIterator<Item = Arc<dyn Worker>>) -> Arc<WorkerRegistry> {
    let registry = Arc::new(WorkerRegistry::new());
    for worker in workers {
        registry.register(worker).expect("a new worker");
    }
    registry
}

fn stage_of(
    registry: &Arc<WorkerRegistry>,
    mode: PdPairingMode,
    engine: bool,
) -> WorkerSelectionStage {
    let policies = if engine {
        PolicyRegistry::for_engine(PolicyConfig::RoundRobin, Default::default())
    } else {
        PolicyRegistry::new(PolicyConfig::RoundRobin)
    };
    let policies = policies.with_pd_pairing_mode(mode);
    if engine {
        let document = PolicySpec::pair_presets("round_robin", "round_robin").expect("presets");
        engine_on(&policies, AppliedSpec::validate(&document).expect("valid"));
    } else {
        let turns = || PolicyFactory::create_from_config(&PolicyConfig::RoundRobin);
        policies.set_prefill_policy(turns());
        policies.set_decode_policy(turns());
    }
    let mode = WorkerSelectionMode::PrefillDecode;
    WorkerSelectionStage::new(Arc::clone(registry), Arc::new(policies), mode, None)
}

#[test]
fn a_pick_asks_no_decode_again_for_each_prefill() {
    let alike = [("1", NIXL); 2];
    let two_versions = [("1", NIXL), ("2", NIXL)];
    let two_connectors = [("1", NIXL), ("1", MOONCAKE)];
    let pools: [(&str, Turns, Turns, PdPairingMode); 4] = [
        ("one list", alike, alike, PdPairingMode::Lenient),
        // The decodes with the other connector pair with nobody, so no list is the whole pool.
        (
            "equal lists of two descriptors",
            two_versions,
            two_connectors,
            PdPairingMode::Lenient,
        ),
        (
            "one list of two descriptors, pairing off",
            two_connectors,
            alike,
            PdPairingMode::Off,
        ),
        (
            "a list that fits beside one that does not",
            two_connectors,
            two_connectors,
            PdPairingMode::Lenient,
        ),
    ];
    let mut walked = Vec::new();
    for (pool, prefills, decodes, mode) in pools {
        // The last decode that some prefill pairs with is the one that fits.
        let last = if prefills == two_versions {
            SIDE - 2
        } else {
            SIDE - 1
        };
        let fitting = format!("grpc://{}:{last}", WorkerType::Decode);
        let registry = registered((0..SIDE).flat_map(|at| {
            [
                worker(at, WorkerType::Prefill, prefills[at % 2]),
                worker(at, WorkerType::Decode, decodes[at % 2]),
            ]
        }));
        for engine in [false, true] {
            let stage = stage_of(&registry, mode, engine);
            for (fits, image) in [(true, false), (true, true), (false, false), (false, true)] {
                let case = format!("{pool}, engine {engine}, one fits {fits}, image {image}");
                let asked = Mutex::new(HashMap::new());
                let counting = |worker: &dyn Worker| {
                    if *worker.worker_type() == WorkerType::Prefill {
                        return true;
                    }
                    *asked.lock().entry(worker.url().to_owned()).or_insert(0) += 1;
                    fits && worker.url() == fitting
                };
                let demand = PairDemands::new(image, image);
                let (mut placed, mut most) = (BTreeSet::new(), 0);
                for _ in 0..4 {
                    asked.lock().clear();
                    let inputs = PlacementInputs {
                        candidate_filter: Some(&counting),
                        ..PlacementInputs::default()
                    };
                    let pair = stage.select_pd_pair(MODEL, inputs, None, None, demand);
                    if let Ok((prefill, decode, _)) = pair {
                        assert_eq!(decode.url(), fitting, "{case}");
                        placed.insert(prefill.url().to_owned());
                    }
                    most = most.max(asked.lock().values().copied().max().unwrap_or(0));
                }
                if !(1..=FEW).contains(&most) {
                    walked.push(format!("{case}: {most} asks"));
                }
                assert_eq!(placed.len(), if fits { 4 } else { 0 }, "{case}: {placed:?}");
            }
        }
    }
    assert!(walked.is_empty(), "{walked:#?}");
}

#[derive(Clone, Copy)]
struct Kind {
    runtime: RuntimeType,
    wire: ConnectionMode,
    connector: Option<&'static str>,
    window: Option<u32>,
}

const WIDE: Kind = Kind {
    runtime: RuntimeType::Vllm,
    wire: ConnectionMode::Grpc,
    connector: Some(NIXL),
    window: Some(4096),
};
const NARROW: Kind = Kind {
    window: Some(64),
    ..WIDE
};

const WHOLE: PrefillMedia = PrefillMedia {
    taken: true,
    returns_identity: true,
};

fn of_kind(at: usize, role: WorkerType, kind: Kind) -> Arc<dyn Worker> {
    let card = ModelCard::new(MODEL);
    let card = match kind.window {
        Some(window) => card.with_context_length(window),
        None => card,
    };
    let worker = BasicWorkerBuilder::new(format!("grpc://{role}:{at}"))
        .model(card)
        .worker_type(role)
        .connection_mode(kind.wire)
        .runtime_type(kind.runtime)
        .health_config(no_health_check());
    Arc::new(match kind.connector {
        Some(connector) => worker.kv_connector(connector).build(),
        None => worker.build(),
    })
}

fn pairs_of(prefills: &[Kind], decodes: &[Kind], mode: PdPairingMode) -> Arc<PdPairIndex> {
    let side = |role: WorkerType, kinds: &[Kind]| -> Vec<_> {
        let each = kinds.iter().enumerate();
        each.map(|(at, kind)| of_kind(at, role, *kind)).collect()
    };
    let prefills = side(WorkerType::Prefill, prefills);
    let decodes = side(WorkerType::Decode, decodes);
    let registry = registered(prefills.into_iter().chain(decodes));
    let snapshot = registry.get_routing_snapshot(MODEL);
    snapshot.pd_pairs(PdWire::Grpc, mode)
}

#[test]
fn a_prompt_that_no_pair_holds_is_refused_after_one_walk_for_each_kind_of_prefill() {
    let two = |kind: [Kind; 2]| -> Vec<Kind> { (0..SIDE).map(|at| kind[at % 2]).collect() };
    let then = |kind: Kind, last: Kind| -> Vec<Kind> {
        let mut kinds = vec![kind; SIDE];
        kinds[SIDE - 1] = last;
        kinds
    };
    for (prefills, decodes, budget, refused, wide) in [
        ([WIDE; 2], then(NARROW, NARROW), 10, true, 1),
        ([WIDE; 2], then(NARROW, WIDE), 10, false, 1),
        ([NARROW, WIDE], then(WIDE, WIDE), 10, false, 2),
        ([NARROW, WIDE], then(WIDE, WIDE), 5000, true, 2),
    ] {
        let pairs = pairs_of(&two(prefills), &decodes, PdPairingMode::Lenient);
        let (read, asked) = (std::cell::Cell::new(0), std::cell::Cell::new(0));
        let reads = |_: &dyn Worker| {
            read.set(read.get() + 1);
            WHOLE
        };
        let takes = |_: PrefillMedia, _: &dyn Worker| {
            asked.set(asked.get() + 1);
            true
        };
        let context = ContextRequirements::of_counts(1000, budget);
        let answer = pair_unheld_by(&pairs, None, context, MODEL, &reads, &takes);
        let case = format!("wide prefill at {}, budget {budget}", wide - 1);
        assert_eq!(answer.is_err(), refused, "{case}");
        assert!(asked.get() <= SIDE, "{case}: {} asks", asked.get());
        assert_eq!(read.get(), wide, "{case}: no prefill is read past it");
    }
}

/// The second prefill differs from the first in one thing, and it alone decides the answer.
#[test]
fn a_prefill_that_differs_in_one_thing_is_judged_for_itself() {
    let (off, lenient) = (PdPairingMode::Off, PdPairingMode::Lenient);
    let sent = |tokens| ContextRequirements::of_counts(tokens, 10);
    let unstated = Kind {
        runtime: RuntimeType::Unspecified,
        ..WIDE
    };
    let mooncake = |kind: Kind| Kind {
        connector: Some(MOONCAKE),
        ..kind
    };
    let speed = |wire| Kind {
        runtime: RuntimeType::TokenSpeed,
        wire,
        ..NARROW
    };
    let speed_decode = Kind {
        window: Some(4096),
        ..speed(ConnectionMode::Grpc)
    };
    let held = |pairs: &PdPairIndex, context, second_takes: Option<bool>| {
        let second = |w: &dyn Worker| w.url().ends_with(":1");
        let read = |p: &dyn Worker| PrefillMedia {
            taken: second_takes.is_none_or(|takes| second(p) == takes),
            ..WHOLE
        };
        assert_eq!(pairs.prefill.len(), 2, "both prefills pair");
        let takes = |prefill: PrefillMedia, _: &dyn Worker| prefill.taken;
        pair_unheld_by(pairs, None, context, MODEL, &read, &takes).is_ok()
    };
    let window = pairs_of(&[NARROW, WIDE], &[WIDE], lenient);
    assert!(held(&window, sent(1000), None), "its window");
    let decodes = [NARROW, mooncake(WIDE)];
    let list = pairs_of(&[WIDE, mooncake(WIDE)], &decodes, lenient);
    assert!(held(&list, sent(1000), None), "its list of decodes");
    let second_decode =
        |w: &dyn Worker| *w.worker_type() == WorkerType::Prefill || w.url().ends_with(":1");
    assert!(pair_admitted_by(&list, None, &second_decode));
    let runtime = pairs_of(&[unstated, WIDE], &[WIDE], off);
    assert!(!held(&runtime, sent(5000), None), "its runtime");
    let media = pairs_of(&[WIDE, NARROW], &[WIDE], lenient);
    assert!(
        !held(&media, sent(1000), Some(true)),
        "a wider prefill that takes no media does not stand for it"
    );
    for prefills in [[NARROW, WIDE], [WIDE, WIDE]] {
        let media = pairs_of(&prefills, &[WIDE], lenient);
        let taken = held(&media, sent(1000), Some(true));
        assert!(taken, "whether it takes the media");
    }
    // Only a gRPC worker is held to its window.
    let wires = [ConnectionMode::Grpc, ConnectionMode::Zmq].map(speed);
    let wire = pairs_of(&wires, &[speed_decode], lenient);
    assert!(held(&wire, sent(1000), None), "its wire");
}

#[test]
fn a_prefill_does_not_stand_for_one_that_differs_in_returning_the_identity() {
    // The second prefill returns it. A decode that sees asks for no identity.
    let held = |prefills: [Kind; 2], sees: bool| {
        let pairs = pairs_of(&prefills, &[WIDE], PdPairingMode::Lenient);
        let read = |p: &dyn Worker| PrefillMedia {
            returns_identity: p.url().ends_with(":1"),
            ..WHOLE
        };
        let takes = |prefill: PrefillMedia, _: &dyn Worker| sees || prefill.returns_identity;
        let context = ContextRequirements::of_counts(1000, 10);
        pair_unheld_by(&pairs, None, context, MODEL, &read, &takes).is_ok()
    };
    assert!(held([WIDE, WIDE], false));
    assert!(!held([WIDE, NARROW], false));
    assert!(held([WIDE, NARROW], true));
    assert!(held([NARROW, WIDE], true));
}

#[tokio::test]
async fn the_refusal_names_the_widest_window_that_a_pair_has() {
    let of = |window| Kind { window, ..WIDE };
    let (wider, unstated) = (of(Some(128)), of(None));
    for (prefills, decode) in [
        ([NARROW, wider], WIDE),
        ([wider, NARROW], WIDE),
        ([NARROW, unstated], wider),
    ] {
        let pairs = pairs_of(&prefills, &[decode], PdPairingMode::Lenient);
        let context = ContextRequirements::of_counts(1000, 10);
        let refused = pair_unheld_by(&pairs, None, context, MODEL, &|_| WHOLE, &|_, _| true);
        let body = refused.expect_err("no pair holds it").into_body();
        let body = axum::body::to_bytes(body, 1 << 16).await.expect("a body");
        let body = String::from_utf8_lossy(&body).into_owned();
        assert!(body.contains("128 tokens"), "{body}");
    }
}

#[test]
fn a_shared_list_is_asked_once_for_each_runtime() {
    let unstated = Kind {
        runtime: RuntimeType::Unspecified,
        ..WIDE
    };
    // A prefill that states no runtime pairs with every decode, so both prefills share the pool.
    for (prefills, decode) in [([unstated, WIDE], WIDE), ([WIDE, unstated], unstated)] {
        let pairs = pairs_of(&prefills, &[decode], PdPairingMode::Off);
        assert!(Arc::ptr_eq(&pairs.partners[0], &pairs.partners[1]));
        let runtime = decode.runtime;
        assert!(pair_admitted_by(&pairs, None, &|_| true), "{runtime:?}");

        let registry = registered([
            of_kind(0, WorkerType::Prefill, prefills[0]),
            of_kind(1, WorkerType::Prefill, prefills[1]),
            of_kind(0, WorkerType::Decode, decode),
        ]);
        let stage = stage_of(&registry, PdPairingMode::Off, false);
        let inputs = PlacementInputs::default();
        let pair = stage.select_pd_pair(MODEL, inputs, None, None, PairDemands::default());
        assert!(pair.is_ok(), "{runtime:?}");
    }
}

/// The engine id comes back with a read of it, as when recovery stores one meanwhile.
#[derive(Debug)]
struct RecoversAtRead {
    inner: BasicWorker,
    reads: Arc<AtomicUsize>,
    at: usize,
}

#[async_trait::async_trait]
impl Worker for RecoversAtRead {
    fn kv_engine_id(&self) -> Option<String> {
        if self.reads.fetch_add(1, Ordering::Relaxed) == self.at {
            self.inner
                .refresh_kv_engine_id(Some("recovered".to_owned()));
        }
        self.inner.kv_engine_id()
    }
    fn metadata(&self) -> &WorkerMetadata {
        self.inner.metadata()
    }
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
    fn url(&self) -> &str {
        self.inner.url()
    }
    fn api_key(&self) -> Option<&String> {
        self.inner.api_key()
    }
    fn worker_type(&self) -> &WorkerType {
        self.inner.worker_type()
    }
    fn connection_mode(&self) -> &ConnectionMode {
        self.inner.connection_mode()
    }
    fn status(&self) -> WorkerStatus {
        self.inner.status()
    }
    fn set_status(&self, status: WorkerStatus) {
        self.inner.set_status(status);
    }
    fn routing_state(&self) -> RoutingState {
        self.inner.routing_state()
    }
    fn load(&self) -> usize {
        self.inner.load()
    }
    fn increment_load(&self) {
        self.inner.increment_load();
    }
    fn decrement_load(&self) {
        self.inner.decrement_load();
    }
    fn routing_key_load(&self) -> usize {
        self.inner.routing_key_load()
    }
    fn routing_key_inflight(&self, key: &str) -> usize {
        self.inner.routing_key_inflight(key)
    }
    fn increment_routing_key_load(&self, key: &str) {
        self.inner.increment_routing_key_load(key);
    }
    fn decrement_routing_key_load(&self, key: &str) {
        self.inner.decrement_routing_key_load(key);
    }
    fn processed_requests(&self) -> usize {
        self.inner.processed_requests()
    }
    fn increment_processed(&self) {
        self.inner.increment_processed();
    }
    fn circuit_breaker_state(&self) -> CircuitState {
        self.inner.circuit_breaker_state()
    }
    fn circuit_breaker_can_execute(&self) -> bool {
        self.inner.circuit_breaker_can_execute()
    }
    fn record_circuit_breaker_outcome(&self, success: bool) {
        self.inner.record_circuit_breaker_outcome(success);
    }
    fn resilience(&self) -> &ResolvedResilience {
        self.inner.resilience()
    }
    fn http_client(&self) -> Arc<reqwest::Client> {
        self.inner.http_client()
    }
    fn http_client_handle_if_initialized(&self) -> Option<Arc<reqwest::Client>> {
        self.inner.http_client_handle_if_initialized()
    }
    async fn check_health_async(&self) -> WorkerResult<()> {
        self.inner.check_health_async().await
    }
    async fn engine_connection(&self) -> WorkerResult<Option<Arc<dyn EngineConnection>>> {
        self.inner.engine_connection().await
    }
}

fn mooncake(at: usize, role: WorkerType, sees: &str, window: u32) -> BasicWorkerBuilder {
    BasicWorkerBuilder::new(format!("grpc://{role}:{at}"))
        .model(ModelCard::new(MODEL).with_context_length(window))
        .worker_type(role)
        .connection_mode(ConnectionMode::Grpc)
        .runtime_type(RuntimeType::Vllm)
        .kv_connector(MOONCAKE)
        .label("supports_vision", sees)
        .health_config(no_health_check())
}

/// What the checks ahead of a placement say of the pairs, for a prompt of 1000 tokens.
fn checked(prefills: Vec<Arc<dyn Worker>>, decodes: Vec<Arc<dyn Worker>>, image: bool) -> bool {
    let (wire, mode) = (PdWire::Grpc, PdPairingMode::Lenient);
    let pairs = PdPairIndex::build(prefills.into(), decodes.into(), wire, mode);
    let demand = PairDemands::new(image, image)
        .with_refs_stripped_decode(image)
        .with_context(ContextRequirements::of_counts(1000, 10));
    let inputs = PlacementInputs::default();
    WorkerSelectionStage::with_pd_pair_inputs(MODEL, inputs, None, demand, &pairs, |_| Ok(()))
        .is_ok()
}

#[test]
fn an_engine_id_that_comes_back_during_the_walk_costs_no_pair() {
    let (prefill, decode) = (WorkerType::Prefill, WorkerType::Decode);
    let mut last = 0;
    for at in 0..64 {
        let reads = Arc::new(AtomicUsize::new(0));
        let recovering: Arc<dyn Worker> = Arc::new(RecoversAtRead {
            inner: mooncake(0, prefill, "true", 4096).build(),
            reads: Arc::clone(&reads),
            at,
        });
        let known = mooncake(1, prefill, "true", 4096).kv_engine_id("known");
        // The narrow decode sees; the wide one takes the media's identity in place of the media.
        let decodes: Vec<Arc<dyn Worker>> = vec![
            Arc::new(mooncake(0, decode, "true", 64).build()),
            Arc::new(mooncake(1, decode, "false", 4096).build()),
        ];
        let held = checked(vec![recovering, Arc::new(known.build())], decodes, true);
        assert!(
            held,
            "the other prefill's pair holds the prompt, id at read {at}"
        );
        last = reads.load(Ordering::Relaxed);
    }
    assert!(
        (1..64).contains(&last),
        "{last} reads: each of them was tried"
    );
}

#[test]
fn a_prefill_that_cannot_see_holds_no_prompt_with_an_image() {
    let prefill = |at, sees, connector, window| -> Arc<dyn Worker> {
        let prefill = mooncake(at, WorkerType::Prefill, sees, window);
        Arc::new(prefill.kv_connector(connector).build())
    };
    let decode = |at, connector| -> Arc<dyn Worker> {
        let decode = mooncake(at, WorkerType::Decode, "true", 4096);
        Arc::new(decode.kv_connector(connector).build())
    };
    for (window, held) in [(64, false), (4096, true)] {
        let prefills = vec![
            prefill(0, "false", NIXL, 4096),
            prefill(1, "true", MOONCAKE, window),
        ];
        let decodes = vec![decode(0, NIXL), decode(1, MOONCAKE)];
        let answer = checked(prefills, decodes, true);
        assert_eq!(answer, held, "the one that sees holds {window} tokens");
    }
}

#[test]
fn a_text_request_reads_no_engine_id() {
    let reads = Arc::new(AtomicUsize::new(0));
    let prefill: Arc<dyn Worker> = Arc::new(RecoversAtRead {
        inner: mooncake(0, WorkerType::Prefill, "true", 4096).build(),
        reads: Arc::clone(&reads),
        at: 0,
    });
    for (window, held) in [(64, false), (4096, true)] {
        let decode = mooncake(0, WorkerType::Decode, "true", window).build();
        let answer = checked(vec![Arc::clone(&prefill)], vec![Arc::new(decode)], false);
        assert_eq!(answer, held, "a decode of {window} tokens");
    }
    assert_eq!(reads.load(Ordering::Relaxed), 0);
}

#[test]
fn prefills_of_unlike_windows_do_not_each_walk_the_decodes() {
    let reads = Arc::new(AtomicUsize::new(0));
    let prefills = (0..SIDE).map(|at| -> Arc<dyn Worker> {
        let window = 64 + u32::try_from(at).expect("small");
        Arc::new(mooncake(at, WorkerType::Prefill, "true", window).build())
    });
    let decodes = (0..SIDE).map(|at| {
        let decode = mooncake(at, WorkerType::Decode, "true", 4096).build();
        counted(decode, Arc::clone(&reads))
    });
    let (prefills, decodes) = (prefills.collect(), decodes.collect());
    assert!(
        !checked(prefills, decodes, false),
        "no prefill holds the prompt"
    );
    let reads = reads.load(Ordering::Relaxed);
    assert!(reads <= 40 * SIDE, "{reads} reads of {SIDE} decodes");
}

#[test]
fn prefills_of_unlike_descriptors_share_one_walk_over_the_same_decodes() {
    let versioned = |at: usize, role: WorkerType, version: usize| {
        let version = version.to_string();
        worker(at, role, (&version, NIXL))
    };
    let registry = registered((0..SIDE).flat_map(|at| {
        [
            versioned(at, WorkerType::Prefill, at),
            versioned(at, WorkerType::Decode, 0),
        ]
    }));
    let fitting = format!("grpc://{}:{}", WorkerType::Decode, SIDE - 1);
    for engine in [false, true] {
        let stage = stage_of(&registry, PdPairingMode::Lenient, engine);
        let asked = AtomicUsize::new(0);
        let counting = |worker: &dyn Worker| {
            if *worker.worker_type() == WorkerType::Prefill {
                return true;
            }
            asked.fetch_add(1, Ordering::Relaxed);
            worker.url() == fitting
        };
        let inputs = PlacementInputs {
            candidate_filter: Some(&counting),
            ..PlacementInputs::default()
        };
        let pair = stage.select_pd_pair(MODEL, inputs, None, None, PairDemands::new(true, true));
        assert_eq!(
            pair.ok().map(|(_, decode, _)| decode.url().to_owned()),
            Some(fitting.clone())
        );
        let asked = asked.into_inner();
        assert!(
            asked <= FEW * SIDE,
            "engine {engine}: {asked} asks of {SIDE} decodes"
        );
    }
}
