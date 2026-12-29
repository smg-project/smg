use std::collections::{BTreeSet, HashMap};

use smg_grand_central::document::{AppliedSpec, PolicySpec};
use smg_worker::{
    identity::basic::{MOONCAKE_CONNECTOR, NIXL_CONNECTOR},
    settings::PdPairingMode,
};

use super::*;
use crate::routers::common::placement::tests::engine_on;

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
    window: u32,
}

const WIDE: Kind = Kind {
    runtime: RuntimeType::Vllm,
    wire: ConnectionMode::Grpc,
    connector: Some(NIXL),
    window: 4096,
};
const NARROW: Kind = Kind { window: 64, ..WIDE };

fn of_kind(at: usize, role: WorkerType, kind: Kind) -> Arc<dyn Worker> {
    let worker = BasicWorkerBuilder::new(format!("grpc://{role}:{at}"))
        .model(ModelCard::new(MODEL).with_context_length(kind.window))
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
    for (prefills, decodes, budget, refused, walks) in [
        ([WIDE; 2], then(NARROW, NARROW), 10, true, 1),
        ([WIDE; 2], then(NARROW, WIDE), 10, false, 1),
        ([NARROW, WIDE], then(WIDE, WIDE), 10, false, 2),
        ([NARROW, WIDE], then(WIDE, WIDE), 5000, true, 2),
    ] {
        let pairs = pairs_of(&two(prefills), &decodes, PdPairingMode::Lenient);
        let asked = std::cell::Cell::new(0);
        let takes = |_: &dyn Worker, _: &dyn Worker| {
            asked.set(asked.get() + 1);
            true
        };
        let context = ContextRequirements::of_counts(1000, budget);
        let alike = |_: &dyn Worker| [true; 2];
        let answer = pair_unheld_by(&pairs, None, context, MODEL, &takes, &alike);
        let case = format!("{walks} walks, budget {budget}, refused {refused}");
        assert_eq!(answer.is_err(), refused, "{case}");
        assert!(asked.get() <= walks * SIDE, "{case}: {} asks", asked.get());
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
        window: 4096,
        ..speed(ConnectionMode::Grpc)
    };
    let held = |pairs: &PdPairIndex, context, second_takes: Option<bool>| {
        let second = |w: &dyn Worker| w.url().ends_with(":1");
        let takes = |p: &dyn Worker, _: &dyn Worker| second_takes.is_none_or(|t| second(p) == t);
        let media = |p: &dyn Worker| [second_takes.is_some() && second(p); 2];
        assert_eq!(pairs.prefill.len(), 2, "both prefills pair");
        pair_unheld_by(pairs, None, context, MODEL, &takes, &media).is_ok()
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
    let media = pairs_of(&[WIDE, WIDE], &[WIDE], lenient);
    assert!(
        !held(&media, sent(5000), Some(true)),
        "what it does with media"
    );
    // Only a gRPC worker is held to its window.
    let wires = [ConnectionMode::Grpc, ConnectionMode::Zmq].map(speed);
    let wire = pairs_of(&wires, &[speed_decode], lenient);
    assert!(held(&wire, sent(1000), None), "its wire");
}

#[tokio::test]
async fn the_refusal_names_the_widest_window_that_a_pair_has() {
    let wider = Kind {
        window: 128,
        ..WIDE
    };
    for prefills in [[NARROW, wider], [wider, NARROW]] {
        let pairs = pairs_of(&prefills, &[WIDE], PdPairingMode::Lenient);
        let context = ContextRequirements::of_counts(1000, 10);
        let refused = pair_unheld_by(&pairs, None, context, MODEL, &|_, _| true, &|_| [true; 2]);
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
