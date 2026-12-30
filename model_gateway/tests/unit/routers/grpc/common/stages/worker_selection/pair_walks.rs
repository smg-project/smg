use std::{
    collections::BTreeSet,
    sync::atomic::{AtomicUsize, Ordering},
};

use openai_protocol::model_card::ModelCard;
use smg_grand_central::document::{AppliedSpec, PolicySpec};
use smg_worker::{
    identity::basic::{BasicWorker, ConnectionMode, MOONCAKE_CONNECTOR, NIXL_CONNECTOR},
    pd::pairing::PdPairingMode,
    test_support::no_health_check,
};

use super::{tests::grpc_wire, *};
use crate::{
    config::types::PolicyConfig,
    policies::PolicyFactory,
    routers::{
        common::{placement::tests::engine_on, snapshot::test_support::counted},
        grpc::backend_client::BasicWorkerBuilder,
    },
};

const MODEL: &str = "test-model-walks";
const SIDE: usize = 64;
/// More reads of a worker than one walk makes, and far fewer than `SIDE` walks do.
const FEW: usize = SIDE / 4;

#[derive(Clone, Copy, Debug)]
struct Kind {
    runtime: RuntimeType,
    connection: ConnectionMode,
    connector: Option<&'static str>,
    /// Workers that state two protocols do not pair.
    protocol: Option<usize>,
    window: Option<u32>,
    sees: bool,
}

const WIDE: Kind = Kind {
    runtime: RuntimeType::Vllm,
    connection: ConnectionMode::Grpc,
    connector: Some(NIXL_CONNECTOR),
    protocol: None,
    window: Some(4096),
    sees: true,
};
const NARROW: Kind = Kind {
    window: Some(64),
    ..WIDE
};
const BLIND: Kind = Kind {
    sees: false,
    ..WIDE
};
const UNSTATED: Kind = Kind {
    runtime: RuntimeType::Unspecified,
    ..WIDE
};

fn of_kind(at: usize, role: WorkerType, kind: Kind) -> BasicWorkerBuilder {
    let card = ModelCard::new(MODEL);
    let card = match kind.window {
        Some(window) => card.with_context_length(window),
        None => card,
    };
    let mut worker = BasicWorkerBuilder::new(format!("grpc://{role}:{at}"))
        .model(card)
        .worker_type(role)
        .connection_mode(kind.connection)
        .runtime_type(kind.runtime)
        .label("supports_vision", kind.sees.to_string())
        .health_config(no_health_check());
    if let Some(connector) = kind.connector {
        worker = worker.kv_connector(connector);
    }
    if let Some(protocol) = kind.protocol {
        worker = worker.label("pairing_protocol", protocol.to_string());
    }
    worker
}

struct Fleet {
    registry: Arc<WorkerRegistry>,
    mode: PdPairingMode,
    pairs: Arc<PdPairIndex>,
    reads: Arc<AtomicUsize>,
}

impl Fleet {
    fn new(prefills: &[Kind], decodes: &[Kind], mode: PdPairingMode) -> Self {
        let each = prefills.iter().enumerate();
        let prefills = each.map(|(at, kind)| of_kind(at, WorkerType::Prefill, *kind).build());
        Self::of(prefills.collect(), decodes, mode)
    }

    fn of(prefills: Vec<BasicWorker>, decodes: &[Kind], mode: PdPairingMode) -> Self {
        let registry = Arc::new(WorkerRegistry::new());
        let reads = Arc::new(AtomicUsize::new(0));
        let each = decodes.iter().enumerate();
        let decodes = each.map(|(at, kind)| of_kind(at, WorkerType::Decode, *kind).build());
        for worker in prefills.into_iter().chain(decodes) {
            let worker = counted(worker, Arc::clone(&reads));
            registry.register(worker).expect("a new worker");
        }
        let pairs = registry
            .get_routing_snapshot(MODEL)
            .pd_pairs(PdWire::Grpc, mode);
        Self {
            registry,
            mode,
            pairs,
            reads,
        }
    }

    fn stage(&self, engine: bool) -> WorkerSelectionStage {
        let policies = if engine {
            PolicyRegistry::for_engine(PolicyConfig::RoundRobin, Default::default())
        } else {
            PolicyRegistry::new(PolicyConfig::RoundRobin)
        };
        let policies = policies.with_pd_pairing_mode(self.mode);
        if engine {
            let document = PolicySpec::pair_presets("round_robin", "round_robin").expect("presets");
            engine_on(&policies, AppliedSpec::validate(&document).expect("valid"));
        } else {
            let turns = || PolicyFactory::create_from_config(&PolicyConfig::RoundRobin);
            policies.set_prefill_policy(turns());
            policies.set_decode_policy(turns());
        }
        let mode = WorkerSelectionMode::PrefillDecode;
        WorkerSelectionStage::new(Arc::clone(&self.registry), Arc::new(policies), mode, None)
    }

    /// What the checks ahead of a placement answer, in the words of the refusal.
    async fn checked(&self, wire: Option<WireConstraint>, demand: PairDemands) -> String {
        let inputs = PlacementInputs::default();
        let answer = WorkerSelectionStage::with_pd_pair_inputs(
            MODEL,
            inputs,
            wire,
            demand,
            &self.pairs,
            |_| Ok(()),
        );
        match answer {
            Ok(()) => said(Ok(())).await,
            Err(PdSelectionFailure::Context(refusal)) => said(Err(*refusal)).await,
            Err(other) => format!("{other:?}"),
        }
    }

    fn reads(&self) -> usize {
        self.reads.swap(0, Ordering::Relaxed)
    }
}

async fn said(answer: Result<(), Response>) -> String {
    let Err(refusal) = answer else {
        return "held".to_owned();
    };
    let body = axum::body::to_bytes(refusal.into_body(), 1 << 16).await;
    String::from_utf8_lossy(&body.expect("a body")).into_owned()
}

fn text(input_tokens: usize) -> PairDemands {
    PairDemands::default().with_context(ContextRequirements::of_counts(input_tokens, 10))
}

#[test]
fn a_pick_asks_a_shared_list_of_decodes_once_and_not_once_a_prefill() {
    let last = |usual: Kind, last: Kind| {
        let mut decodes = [usual; SIDE];
        decodes[SIDE - 1] = last;
        decodes
    };
    let half = |at| if at < SIDE / 2 { WIDE } else { UNSTATED };
    let two_runtimes: [Kind; SIDE] = std::array::from_fn(half);
    let unlike_windows: [Kind; SIDE] = std::array::from_fn(|at| Kind {
        window: u32::try_from(4096 + at).ok(),
        ..WIDE
    });
    let (stated, unstated) = (WIDE.runtime, UNSTATED.runtime);
    let image = PairDemands::new(true, true);
    let mut walked = Vec::new();
    for (pool, prefills, runtime, mode, lists) in [
        (
            "one list",
            unlike_windows,
            stated,
            PdPairingMode::Lenient,
            1,
        ),
        (
            "one runtime apart",
            two_runtimes,
            stated,
            PdPairingMode::Off,
            2,
        ),
        // Each prefill asks for its own runtime first, and then for any.
        (
            "no decode states a runtime",
            unlike_windows,
            unstated,
            PdPairingMode::Lenient,
            2,
        ),
    ] {
        for (request, decodes, demand, placed) in [
            ("one holds", last(NARROW, WIDE), text(1000), true),
            ("none holds", [NARROW; SIDE], text(1000), false),
            ("one sees", last(BLIND, WIDE), image, true),
            ("none sees", [BLIND; SIDE], image, true),
        ] {
            let decodes = decodes.map(|kind| Kind { runtime, ..kind });
            let fleet = Fleet::new(&prefills, &decodes, mode);
            for engine in [false, true] {
                let case = format!("{pool}, {request}, engine {engine}");
                let stage = fleet.stage(engine);
                let mut most = 0;
                for turn in 0..3 {
                    fleet.reads();
                    let inputs = PlacementInputs::default();
                    let pair = stage.select_pd_pair(MODEL, inputs, None, None, demand);
                    assert_eq!(pair.is_ok(), placed, "{case}");
                    // The first pick may build what a generation publishes.
                    most = most.max(if turn == 0 { 0 } else { fleet.reads() });
                }
                if most > lists * FEW * 2 * SIDE {
                    walked.push(format!("{case}: {most} reads of {SIDE} workers a side"));
                }
            }
        }
    }
    assert!(walked.is_empty(), "{walked:#?}");
}

#[tokio::test]
async fn prefills_with_lists_of_their_own_cost_no_more_than_asking_pair_by_pair() {
    let own = |kind: Kind, protocol| Kind {
        protocol: Some(protocol),
        ..kind
    };
    let decodes = |kind: Kind| -> Vec<Kind> {
        let each = (0..SIDE).map(|at| own(kind, at));
        std::iter::repeat_n(kind, SIDE).chain(each).collect()
    };
    // The last prefill is of another kind than the ones ahead of it.
    let prefills = |ahead: Kind, last: Kind| -> Vec<Kind> {
        let ahead = (1..SIDE).map(|at| own(ahead, at));
        ahead.chain([own(last, SIDE)]).collect()
    };
    let context = ContextRequirements::of_counts(1000, 10);
    for (case, prefills, decodes, image, most) in [
        (
            "the last prefill holds it",
            prefills(NARROW, WIDE),
            decodes(WIDE),
            false,
            FEW * SIDE,
        ),
        (
            "no prefill holds it",
            prefills(NARROW, NARROW),
            decodes(WIDE),
            false,
            usize::MAX,
        ),
        (
            "no decode holds it",
            prefills(WIDE, WIDE),
            decodes(NARROW),
            false,
            usize::MAX,
        ),
        (
            "the last prefill alone sees, and no decode holds it",
            prefills(BLIND, WIDE),
            decodes(NARROW),
            true,
            usize::MAX,
        ),
    ] {
        let fleet = Fleet::new(&prefills, &decodes, PdPairingMode::Lenient);
        fleet.reads();
        let takes = |prefill: &dyn Worker, _: &dyn Worker| !image || vision_capable(prefill);
        let expected = pair_unheld_by(
            &fleet.pairs,
            None,
            context,
            MODEL,
            PairTakes::Paired(&takes),
        );
        let pair_by_pair = fleet.reads();
        let demand = PairDemands::new(image, image).with_context(context);
        let answer = fleet.checked(None, demand).await;
        let reads = fleet.reads();
        assert_eq!(answer, said(expected).await, "{case}");
        assert!(
            reads <= pair_by_pair.min(most),
            "{case}: {reads} reads, {pair_by_pair} pair by pair"
        );
    }
}

/// The identity of the media comes from the prefill, so one prefill does not answer for the next.
#[tokio::test]
async fn a_decode_that_takes_the_medias_identity_is_judged_with_each_prefill() {
    let prefill = |at, window, id: Option<&str>| {
        let kind = Kind {
            connector: Some(MOONCAKE_CONNECTOR),
            window: Some(window),
            ..WIDE
        };
        let prefill = of_kind(at, WorkerType::Prefill, kind);
        match id {
            Some(id) => prefill.kv_engine_id(id).build(),
            None => prefill.build(),
        }
    };
    let decode = Kind {
        connector: Some(MOONCAKE_CONNECTOR),
        ..BLIND
    };
    let demand = PairDemands::new(true, true)
        .with_refs_stripped_decode(true)
        .with_context(ContextRequirements::of_counts(1000, 10));
    for (windows, answer) in [([4096, 4096], "held"), ([4096, 64], "is 64 tokens")] {
        for known_first in [false, true] {
            let mut prefills = vec![
                prefill(0, windows[0], None),
                prefill(1, windows[1], Some("known")),
            ];
            if known_first {
                prefills.reverse();
            }
            let fleet = Fleet::of(prefills, &[decode], PdPairingMode::Lenient);
            let said = fleet.checked(None, demand).await;
            assert!(said.contains(answer), "{windows:?}, {known_first}: {said}");
        }
    }
}

#[tokio::test]
async fn random_pools_are_answered_as_by_asking_every_pair() {
    let mut state = 0x9e37_79b9_7f4a_7c15_u64;
    let mut roll = |sides: usize| {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        usize::try_from(state >> 33).expect("31 bits") % sides
    };
    let (mut held, mut refused, mut unseen) = (0, 0, 0);
    for pool in 0..700 {
        let mut kinds = || -> Vec<Kind> {
            let most = roll(5);
            let kind = |_| {
                let (runtime, connection) = [
                    (RuntimeType::Vllm, ConnectionMode::Grpc),
                    (RuntimeType::Vllm, ConnectionMode::Grpc),
                    (RuntimeType::Unspecified, ConnectionMode::Grpc),
                    (RuntimeType::TokenSpeed, ConnectionMode::Grpc),
                    (RuntimeType::TokenSpeed, ConnectionMode::Zmq),
                ][roll(5)];
                Kind {
                    runtime,
                    connection,
                    connector: [Some(NIXL_CONNECTOR), Some(MOONCAKE_CONNECTOR), None][roll(3)],
                    protocol: [None, None, Some(1), Some(2)][roll(4)],
                    window: [None, Some(64), Some(128), Some(2048), Some(4096)][roll(5)],
                    sees: roll(2) == 0,
                }
            };
            (0..=most).map(kind).collect()
        };
        let (prefills, decodes) = (kinds(), kinds());
        let mode = [PdPairingMode::Lenient, PdPairingMode::Off][roll(2)];
        let fleet = Fleet::new(&prefills, &decodes, mode);
        let pairs = &fleet.pairs;
        for _ in 0..4 {
            let image = roll(2) == 0;
            let wire = [None, None, Some(grpc_wire(RuntimeType::Vllm))][roll(3)];
            let input = [100, 1000, 3000, 9000][roll(4)];
            let context = ContextRequirements::of_counts(input, [10, 1500, 5000][roll(3)]);
            let case = format!(
                "pool {pool}: {prefills:?} to {decodes:?}, {mode:?}, image {image}, {wire:?}, {context:?}"
            );
            let runtime = |w: &dyn Worker| w.metadata().spec.runtime_type;
            let on_wire = |w: &dyn Worker| WireConstraint::admits(wire, w);
            let paired: Vec<_> = (pairs.prefill.iter().zip(&pairs.partners))
                .flat_map(|(p, list)| list.iter().map(move |d| (p.as_ref(), d.as_ref())))
                .filter(|(p, d)| on_wire(*p) && on_wire(*d))
                .collect();
            let alike = || paired.iter().filter(|(p, d)| runtime(*p) == runtime(*d));
            let seen = alike().any(|(p, d)| vision_capable(*p) && vision_capable(*d));
            let takes = |p: &dyn Worker, d: &dyn Worker| {
                !image || vision_capable(p) && (vision_capable(d) || !seen)
            };
            let blind = image && alike().count() > 0 && !alike().any(|(p, _)| vision_capable(*p));
            let expected = if blind {
                "NoVisionCapablePrefill".to_owned()
            } else {
                said(pair_unheld_by(
                    pairs,
                    wire,
                    context,
                    MODEL,
                    PairTakes::Paired(&takes),
                ))
                .await
            };
            let demand = PairDemands::new(image, image).with_context(context);
            let answer = fleet.checked(wire, demand).await;
            assert_eq!(answer, expected, "{case}");
            if expected != "held" {
                *(if blind { &mut unseen } else { &mut refused }) += 1;
                continue;
            }
            held += 1;

            let open = |own: bool| -> BTreeSet<&str> {
                let fits = |w| context.admits(w, MODEL);
                let own_runtime = |p, d| runtime(p).is_specified() && runtime(p) == runtime(d);
                paired
                    .iter()
                    .filter(|(p, d)| takes(*p, *d) && fits(*p) && fits(*d))
                    .filter(|(p, d)| !own || own_runtime(*p, *d))
                    .map(|(p, _)| p.url())
                    .collect()
            };
            let own = open(true);
            let expected = if own.is_empty() { open(false) } else { own };
            let stage = fleet.stage(false);
            let mut placed = BTreeSet::new();
            for _ in 0..pairs.prefill.len() {
                let inputs = PlacementInputs::default();
                match stage.select_pd_pair(MODEL, inputs, wire, None, demand) {
                    Ok((prefill, _, _)) => {
                        assert!(!expected.is_empty(), "{case}: placed {}", prefill.url());
                        placed.insert(prefill.url().to_owned());
                    }
                    Err(err) => assert!(expected.is_empty(), "{case}: {err:?}"),
                }
            }
            assert!(
                placed.iter().map(String::as_str).eq(expected),
                "{case}: {placed:?}"
            );
        }
    }
    let seen = [held, refused, unseen];
    assert!(seen.iter().all(|count| *count > 50), "{seen:?}");
}
