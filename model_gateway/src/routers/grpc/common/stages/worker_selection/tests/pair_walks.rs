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

#[derive(Clone, Copy, Debug)]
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
        let read = |p: &dyn Worker| {
            let taken = second_takes.is_none_or(|takes| second(p) == takes);
            taken.then_some(true)
        };
        assert_eq!(pairs.prefill.len(), 2, "both prefills pair");
        pair_unheld_by(pairs, None, context, MODEL, &read, &|_| Some(false)).is_ok()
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
    // So the first of these decodes holds it, and the narrow one that is read last does not.
    let decodes = [ConnectionMode::Zmq, ConnectionMode::Grpc].map(speed);
    let prefills = [speed(ConnectionMode::Grpc), speed_decode];
    let kept = pairs_of(&prefills, &decodes, lenient);
    assert!(held(&kept, sent(1000), None), "its window, over kept reads");
}

#[test]
fn a_prefill_does_not_stand_for_one_that_differs_in_returning_the_identity() {
    // The second prefill returns it. A decode that sees asks for no identity.
    let held = |prefills: [Kind; 2], sees: bool| {
        let pairs = pairs_of(&prefills, &[WIDE], PdPairingMode::Lenient);
        let read = |p: &dyn Worker| Some(p.url().ends_with(":1"));
        let takes = |_: &dyn Worker| Some(!sees);
        let context = ContextRequirements::of_counts(1000, 10);
        pair_unheld_by(&pairs, None, context, MODEL, &read, &takes).is_ok()
    };
    assert!(held([WIDE, WIDE], false));
    assert!(!held([WIDE, NARROW], false));
    assert!(held([WIDE, NARROW], true));
    assert!(held([NARROW, WIDE], true));
}

#[test]
fn decodes_are_asked_once_for_prefills_that_return_the_identity_and_for_the_others() {
    // Every prefill holds the prompt, the last one alone returns the identity, and no decode sees.
    let pairs = pairs_of(&[WIDE; SIDE], &[WIDE; SIDE], PdPairingMode::Lenient);
    let last = format!(":{}", SIDE - 1);
    // Where no decode takes the media at all, the first prefill has asked for the others.
    for (taken, prefills) in [(Some(true), SIDE), (None, 1)] {
        let (read, asked) = (std::cell::Cell::new(0), std::cell::Cell::new(0));
        let reads = |prefill: &dyn Worker| {
            read.set(read.get() + 1);
            Some(prefill.url().ends_with(&last))
        };
        let takes = |_: &dyn Worker| {
            asked.set(asked.get() + 1);
            taken
        };
        let context = ContextRequirements::of_counts(1000, 10);
        assert!(pair_unheld_by(&pairs, None, context, MODEL, &reads, &takes).is_ok());
        assert_eq!((read.get(), asked.get()), (prefills, SIDE), "{taken:?}");
    }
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
        let refused = pair_unheld_by(&pairs, None, context, MODEL, &|_| Some(true), &|_| {
            Some(false)
        });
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
    checked_over(
        &PdPairIndex::build(prefills.into(), decodes.into(), wire, mode),
        image,
    )
}

fn checked_over(pairs: &PdPairIndex, image: bool) -> bool {
    let demand = PairDemands::new(image, image)
        .with_refs_stripped_decode(image)
        .with_context(ContextRequirements::of_counts(1000, 10));
    holds(pairs, demand)
}

#[test]
fn a_pair_near_the_front_is_found_before_the_rest_of_a_group_is_read() {
    // A narrow NIXL prefill, a wide Mooncake one, and only narrow NIXL ones behind them.
    let reads: Vec<_> = (0..SIDE).map(|_| Arc::new(AtomicUsize::new(0))).collect();
    let prefills = reads.iter().enumerate().map(|(at, reads)| {
        let window = if at == 1 { 4096 } else { 64 };
        let prefill = mooncake(at, WorkerType::Prefill, "true", window);
        let connector = if at == 1 { MOONCAKE } else { NIXL };
        counted(prefill.kv_connector(connector).build(), Arc::clone(reads))
    });
    let decodes = [NIXL, MOONCAKE]
        .into_iter()
        .enumerate()
        .map(|(at, connector)| {
            let decode = mooncake(at, WorkerType::Decode, "true", 4096);
            Arc::new(decode.kv_connector(connector).build()) as Arc<dyn Worker>
        });
    let (wire, mode) = (PdWire::Grpc, PdPairingMode::Lenient);
    let pairs = PdPairIndex::build(prefills.collect(), decodes.collect(), wire, mode);
    let read = || -> Vec<usize> {
        let each = reads.iter().enumerate();
        each.filter_map(|(at, reads)| (reads.swap(0, Ordering::Relaxed) > 0).then_some(at))
            .collect()
    };
    read();
    for image in [false, true] {
        assert!(
            checked_over(&pairs, image),
            "the second prefill holds the prompt"
        );
        assert_eq!(read(), [0, 1], "image {image}: the prefills read");
    }
    let wide = |worker: &dyn Worker| worker.context_length(MODEL) == Some(4096);
    assert!(pair_admitted_by(&pairs, None, &wide));
    assert_eq!(read(), [0, 1]);
}

#[test]
fn every_group_of_a_pool_with_many_is_asked() {
    let own = |at: usize, role: WorkerType| -> Arc<dyn Worker> {
        let made = mooncake(at, role, "true", if at == 128 { 4096 } else { 64 });
        Arc::new(made.label("pairing_protocol", at.to_string()).build())
    };
    let side =
        |role: WorkerType| -> Arc<[Arc<dyn Worker>]> { (0..130).map(|at| own(at, role)).collect() };
    let (prefills, decodes) = (side(WorkerType::Prefill), side(WorkerType::Decode));
    let pairs = PdPairIndex::build(prefills, decodes, PdWire::Grpc, PdPairingMode::Lenient);
    assert_eq!(pairs.group_of.last(), Some(&129));
    assert!(
        checked_over(&pairs, false),
        "the pair of group 128 holds the prompt"
    );
    for fits in [0, 127, 128, 129] {
        let fits = format!("grpc://{}:{fits}", WorkerType::Decode);
        let accepts = |w: &dyn Worker| *w.worker_type() == WorkerType::Prefill || w.url() == fits;
        assert!(pair_admitted_by(&pairs, None, &accepts), "{fits}");
    }
    let prefill_only = |w: &dyn Worker| *w.worker_type() == WorkerType::Prefill;
    assert!(!pair_admitted_by(&pairs, None, &prefill_only));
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
    let reads = Arc::new(Reads::default());
    let prefill = watched(mooncake(0, WorkerType::Prefill, "true", 4096), &reads, 0);
    for (window, held) in [(64, false), (4096, true)] {
        let decode = mooncake(0, WorkerType::Decode, "true", window).build();
        let answer = checked(vec![Arc::clone(&prefill)], vec![Arc::new(decode)], false);
        assert_eq!(answer, held, "a decode of {window} tokens");
    }
    assert_eq!(reads.ids.load(Ordering::Relaxed), 0);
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

type ReadsIdentity<'a> = &'a dyn Fn(&dyn Worker) -> Option<bool>;

/// `pair_unheld_by` with every decode asked for every prefill.
fn unheld_by_each_pair(
    pairs: &PdPairIndex,
    wire: Option<WireConstraint>,
    context: ContextRequirements,
    returns_identity: ReadsIdentity<'_>,
    takes_identity: ReadsIdentity<'_>,
) -> Result<(), Response> {
    let (mut largest, mut widest_decode) = (None, None);
    for (prefill, decodes) in pairs.prefill.iter().zip(&pairs.partners) {
        for decode in decodes.iter() {
            let (prefill, decode) = (prefill.as_ref(), decode.as_ref());
            let runtimes = [prefill, decode].map(|worker| worker.metadata().spec.runtime_type);
            let paired = runtimes[0] == runtimes[1]
                && [prefill, decode]
                    .iter()
                    .all(|w| WireConstraint::admits(wire, *w))
                && returns_identity(prefill).is_some_and(|identity| {
                    takes_identity(decode).is_some_and(|instead| identity || !instead)
                });
            if !paired {
                continue;
            }
            if context.admits(prefill, MODEL) && context.admits(decode, MODEL) {
                return Ok(());
            }
            let windows = [prefill, decode].map(|worker| worker.context_length(MODEL));
            let limit = windows.into_iter().flatten().min();
            largest = largest.max(limit);
            if limit.is_none_or(|limit| context.input_fits(limit)) {
                widest_decode = widest_decode.max(windows[1]);
            }
        }
    }
    context.enforce_for_pair(largest, widest_decode, MODEL)
}

#[tokio::test]
async fn random_pools_are_answered_as_by_asking_every_pair() {
    async fn said(answer: Result<(), Response>) -> String {
        let Err(refused) = answer else {
            return "held".to_owned();
        };
        let body = axum::body::to_bytes(refused.into_body(), 1 << 16).await;
        String::from_utf8_lossy(&body.expect("a body")).into_owned()
    }
    let mut state = 0x9e37_79b9_7f4a_7c15_u64;
    let mut roll = |sides: usize| {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        usize::try_from(state >> 33).expect("31 bits") % sides
    };
    let (mut held, mut refused) = (0, 0);
    for pool in 0..1000 {
        let mode = [PdPairingMode::Lenient, PdPairingMode::Off][roll(2)];
        let mut kinds = || -> Vec<Kind> {
            (0..=roll(5))
                .map(|_| {
                    let (runtime, wire) = [
                        (RuntimeType::Vllm, ConnectionMode::Grpc),
                        (RuntimeType::Vllm, ConnectionMode::Grpc),
                        (RuntimeType::Unspecified, ConnectionMode::Grpc),
                        (RuntimeType::TokenSpeed, ConnectionMode::Grpc),
                        (RuntimeType::TokenSpeed, ConnectionMode::Zmq),
                    ][roll(5)];
                    let connector = [Some(NIXL), Some(MOONCAKE), None][roll(3)];
                    let window = [None, Some(64), Some(128), Some(2048), Some(4096)][roll(5)];
                    Kind {
                        runtime,
                        wire,
                        connector,
                        window,
                    }
                })
                .collect()
        };
        let side = |role: WorkerType, kinds: Vec<Kind>| -> Arc<[Arc<dyn Worker>]> {
            let each = kinds.into_iter().enumerate();
            each.map(|(at, kind)| of_kind(at, role, kind)).collect()
        };
        let (prefills, decodes) = (kinds(), kinds());
        let shown = format!("pool {pool}: {prefills:?} to {decodes:?}, {mode:?}");
        let (prefills, decodes) = (
            side(WorkerType::Prefill, prefills),
            side(WorkerType::Decode, decodes),
        );
        let pairs = PdPairIndex::build(prefills, decodes, PdWire::Grpc, mode);
        for _ in 0..3 {
            let facts: Vec<usize> = (0..12).map(|_| roll(4)).collect();
            let fact = |worker: &dyn Worker| {
                let at = worker
                    .url()
                    .rsplit(':')
                    .next()
                    .and_then(|at| at.parse().ok());
                let decode = usize::from(*worker.worker_type() == WorkerType::Decode);
                facts[at.unwrap_or(0) + 6 * decode]
            };
            let identity = |p: &dyn Worker| [None, Some(false), Some(true), Some(true)][fact(p)];
            let takes = |d: &dyn Worker| [None, Some(true), Some(false), Some(false)][fact(d)];
            let wire = [None, None, Some(grpc_wire(RuntimeType::Vllm))][roll(3)];
            let input = [100, 1000, 3000, 9000][roll(4)];
            let context = ContextRequirements::of_counts(input, [10, 1500, 5000][roll(3)]);
            let answer = pair_unheld_by(&pairs, wire, context, MODEL, &identity, &takes);
            let expected = unheld_by_each_pair(&pairs, wire, context, &identity, &takes);
            let (answer, expected) = (said(answer).await, said(expected).await);
            assert_eq!(
                answer, expected,
                "{shown}, {facts:?}, {wire:?}, {context:?}"
            );
            *(if answer == "held" {
                &mut held
            } else {
                &mut refused
            }) += 1;

            let accepts = |worker: &dyn Worker| fact(worker) > 1;
            let any = pairs
                .prefill
                .iter()
                .zip(&pairs.partners)
                .any(|(p, decodes)| {
                    let admits = |w: &dyn Worker| WireConstraint::admits(wire, w) && accepts(w);
                    let runtime = p.metadata().spec.runtime_type;
                    let mut decodes = decodes.iter();
                    admits(p.as_ref())
                        && decodes.any(|d| {
                            admits(d.as_ref()) && d.metadata().spec.runtime_type == runtime
                        })
                });
            let answer = pair_admitted_by(&pairs, wire, &accepts);
            assert_eq!(answer, any, "{shown}, {facts:?}, {wire:?}");
        }
    }
    assert!(
        held > 500 && refused > 500,
        "{held} held, {refused} refused"
    );
}

/// How often the live facts of some workers were read.
#[derive(Debug, Default)]
struct Reads {
    ids: AtomicUsize,
    windows: AtomicUsize,
}

/// Its engine id comes with a read of it, as when recovery stores one meanwhile.
#[derive(Debug)]
struct Watched {
    inner: BasicWorker,
    reads: Arc<Reads>,
    id_comes_at: usize,
}

#[async_trait::async_trait]
impl Worker for Watched {
    fn kv_engine_id(&self) -> Option<String> {
        if self.reads.ids.fetch_add(1, Ordering::Relaxed) == self.id_comes_at {
            self.inner
                .refresh_kv_engine_id(Some("recovered".to_owned()));
        }
        self.inner.kv_engine_id()
    }
    fn context_length(&self, model_id: &str) -> Option<u32> {
        self.reads.windows.fetch_add(1, Ordering::Relaxed);
        self.inner.context_length(model_id)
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

fn watched(made: BasicWorkerBuilder, reads: &Arc<Reads>, id_comes_at: usize) -> Arc<dyn Worker> {
    Arc::new(Watched {
        inner: made.build(),
        reads: Arc::clone(reads),
        id_comes_at,
    })
}

/// What the checks ahead of a placement say of the pairs.
fn holds(pairs: &PdPairIndex, demand: PairDemands) -> bool {
    let inputs = PlacementInputs::default();
    WorkerSelectionStage::with_pd_pair_inputs(MODEL, inputs, None, demand, pairs, |_| Ok(()))
        .is_ok()
}

/// The answer is that of the moment before the id came, or of the one after: never that no worker
/// is there.
#[test]
fn an_engine_id_that_comes_during_a_placement_is_seen_by_all_of_it_or_by_none() {
    let (prefill, decode) = (WorkerType::Prefill, WorkerType::Decode);
    let sent = PairDemands::new(true, true)
        .with_refs_stripped_decode(true)
        .with_context(ContextRequirements::of_counts(1000, 10));
    for (engine, wide, id_comes_at) in [false, true].into_iter().flat_map(|engine| {
        let orders = (0..12).flat_map(|read| [(0, read), (1, read)]);
        orders.map(move |(wide, read)| (engine, wide, read))
    }) {
        // The wide prefill has no id yet. One decode sees and is narrow; the wide one takes the
        // identity of the media instead.
        let known = mooncake(1 - wide, prefill, "true", 64).kv_engine_id("known");
        let reads = Arc::new(Reads::default());
        let registry = registered([
            Arc::new(known.build()),
            watched(mooncake(wide, prefill, "true", 4096), &reads, id_comes_at),
            Arc::new(mooncake(0, decode, "true", 64).build()),
            Arc::new(mooncake(1, decode, "false", 4096).build()),
        ]);
        let stage = stage_of(&registry, PdPairingMode::Lenient, engine);
        let pair = stage.select_pd_pair(MODEL, PlacementInputs::default(), None, None, sent);
        let answer = pair
            .map(|(prefill, decode, _)| [prefill.url(), decode.url()].join(" to "))
            .unwrap_or_else(|failure| {
                let refusal = stage.pd_selection_failure(MODEL, failure, MediaDemands::NONE);
                error::extract_error_code_from_response(&refusal).to_owned()
            });
        let expected = if id_comes_at == 0 {
            format!("grpc://{prefill}:{wide} to grpc://{decode}:1")
        } else {
            "context_length_exceeded".to_owned()
        };
        assert_eq!(
            answer, expected,
            "engine {engine}, prefill {wide}, read {id_comes_at}"
        );
    }
}

#[test]
fn a_group_behind_many_others_has_its_decodes_asked_once() {
    let own = |at: usize| if at < 128 { at } else { 128 };
    let (sent, read) = (Arc::new(Reads::default()), Arc::new(Reads::default()));
    let side = |role: WorkerType, window: u32, reads: &Arc<Reads>| -> Arc<[Arc<dyn Worker>]> {
        let each = (0..128 + SIDE).map(|at| {
            let made = mooncake(at, role, "true", window);
            watched(
                made.label("pairing_protocol", own(at).to_string()),
                reads,
                usize::MAX,
            )
        });
        each.collect()
    };
    let prefills = side(WorkerType::Prefill, 4096, &sent);
    let decodes = side(WorkerType::Decode, 64, &read);
    let pairs = PdPairIndex::build(prefills, decodes, PdWire::Grpc, PdPairingMode::Lenient);
    let asked = std::cell::Cell::new(0);
    let no_decode = |worker: &dyn Worker| {
        let decode = *worker.worker_type() == WorkerType::Decode;
        asked.set(asked.get() + usize::from(decode));
        !decode
    };
    assert!(!pair_admitted_by(&pairs, None, &no_decode));
    assert_eq!(asked.get(), 128 + SIDE, "each decode");

    let text = PairDemands::default().with_context(ContextRequirements::of_counts(1000, 10));
    assert!(!holds(&pairs, text), "no decode holds the prompt");
    let read = read.windows.load(Ordering::Relaxed);
    assert_eq!(read, 128 + SIDE, "the window of each decode");
}

#[test]
fn a_prompt_check_reads_each_window_once_and_no_prefill_past_one_that_holds_the_prompt() {
    let of = |windows: [u32; 2]| -> Vec<u32> { (0..SIDE).map(|at| windows[at % 2]).collect() };
    let last = |window: u32| -> Vec<u32> {
        let mut windows = vec![64; SIDE];
        windows[SIDE - 1] = window;
        windows
    };
    let mut unlike = Vec::new();
    for (name, prefills, decodes, budget, held, sent) in [
        ("no decode holds it", of([4096; 2]), last(64), 10, false, 1),
        (
            "the last decode holds it",
            of([4096; 2]),
            last(4096),
            10,
            true,
            1,
        ),
        (
            "every other prefill holds it",
            of([64, 4096]),
            of([4096; 2]),
            10,
            true,
            2,
        ),
        (
            "no decode holds the budget",
            of([64, 4096]),
            of([4096; 2]),
            5000,
            false,
            2,
        ),
        (
            "no prefill holds it",
            of([64, 128]),
            of([4096; 2]),
            10,
            false,
            SIDE,
        ),
    ] {
        let reads = [WorkerType::Prefill, WorkerType::Decode].map(|_| Arc::new(Reads::default()));
        let side = |role: WorkerType, windows: Vec<u32>, reads: &Arc<Reads>| {
            let each = windows.into_iter().enumerate();
            let each = each
                .map(|(at, window)| watched(mooncake(at, role, "true", window), reads, usize::MAX));
            each.collect::<Arc<[_]>>()
        };
        let prefills = side(WorkerType::Prefill, prefills, &reads[0]);
        let decodes = side(WorkerType::Decode, decodes, &reads[1]);
        let pairs = PdPairIndex::build(prefills, decodes, PdWire::Grpc, PdPairingMode::Lenient);
        let context = ContextRequirements::of_counts(1000, budget);
        let answer = holds(&pairs, PairDemands::default().with_context(context));
        let read = reads.map(|reads| reads.windows.load(Ordering::Relaxed));
        if (answer, read) != (held, [sent, SIDE]) {
            unlike.push(format!("{name}: held {answer}, windows read {read:?}"));
        }
    }
    assert!(unlike.is_empty(), "{unlike:#?}");
}
