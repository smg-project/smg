//! The cases of a frame decided over workers a provider found. Such a
//! worker's row holds the facts the provider's reading states of its
//! worker object ([`worker_host::facts`]), its context window among them,
//! and is written through the holder as any row is.

use std::{sync::Arc, time::Instant};

use smg_worker::{
    identity::{basic::Worker, builder::BasicWorkerBuilder},
    model_card::ModelCard,
    worker::{ConnectionMode, HealthCheckConfig, WorkerType},
};

use super::{
    alone_at, demanding, frame_for, holder, preset, served, served_alone, shed_of, together,
    written_ready, Shed, GATEWAY, MODEL, PAIRED,
};
use crate::{
    engine::{
        decision::{Decision, ShedReason},
        view::WorkerId,
    },
    service::proto,
    store::MemoryStore,
    worker_host::{self, Members, Objects},
};

mod registered_again;

/// The shed of a frame no worker's window holds.
const WINDOW: Shed = Some((ShedReason::NoEndpoints, "context-window"));

/// A store under the `random` preset, and the holder of its objects.
fn bed() -> (Arc<MemoryStore>, Arc<Objects<Members>>) {
    bed_under("random")
}

/// A store under the preset `policy`, and the holder of its objects.
fn bed_under(policy: &str) -> (Arc<MemoryStore>, Arc<Objects<Members>>) {
    let store = Arc::new(MemoryStore::new());
    let objects = holder(&store);
    store
        .apply(preset(policy, 1))
        .expect("above the unbound start");
    (store, objects)
}

/// The address of the worker found at `name`.
fn address(name: &str) -> String {
    format!("grpc://{name}:9000")
}

/// A worker object of `kind` at `name`, dialed over gRPC with its checks
/// off, that serves `model` by a card of `window` tokens.
fn built((name, kind): (&str, WorkerType), model: &str, window: u32) -> Arc<dyn Worker> {
    let object = <BasicWorkerBuilder>::new(address(name))
        .worker_type(kind)
        .connection_mode(ConnectionMode::Grpc)
        .model(ModelCard::new(model).with_context_length(window))
        .health_config(HealthCheckConfig {
            disable_health_check: true,
            ..HealthCheckConfig::default()
        })
        .build();
    Arc::new(object)
}

/// The ready row of a worker a provider found, and the context window
/// its facts state: a worker object of `kind` at `name` ([`built`]) that
/// serves `model` by a card of `window` tokens. The row's facts are the
/// provider's reading of that object.
fn found(
    store: &MemoryStore,
    objects: &Objects<Members>,
    at: (&str, WorkerType),
    model: &str,
    window: u32,
) -> (WorkerId, u32) {
    let object = built(at, model, window);
    let mut facts = worker_host::facts(object.as_ref(), None);
    facts.incarnation = 1;
    let stated = facts.demand_facts.window;
    (written_ready(store, objects, facts), stated)
}

/// The workers each answer of a run named, the same in every answer, or
/// the one shed each of them was ([`together`]). Two answers that name
/// other workers fail the case, and so does one that names none beside
/// one that names a worker.
fn named(answers: impl Iterator<Item = Decision>) -> Result<Vec<WorkerId>, Shed> {
    let picks: Vec<Vec<WorkerId>> = together(answers.map(|answer| match answer.pick() {
        Some(pick) => Ok(pick.targets.iter().map(|target| target.id).collect()),
        None => Err(shed_of(&answer)),
    }))?;
    let first = picks.first().cloned().unwrap_or_default();
    assert!(picks.iter().all(|pick| *pick == first), "{picks:?}");
    Ok(first)
}

/// A worker a provider found on the gRPC wire is held to the window its
/// card states: 2,048 tokens here, which its row states. A frame that
/// states an input window of 2,048 tokens is answered the worker, and so
/// is one that states an output window of as many. A frame that states
/// an input window of 2,049 is shed with no endpoint, under
/// `context-window`, and so is one that states an output window of
/// 2,049. A frame that states no demand is answered the worker: one
/// with no block of demands, and one whose block states none.
#[test]
fn a_found_worker_is_held_to_the_window_of_its_card() {
    let (store, objects) = bed();
    let regular = ("f0", WorkerType::Regular);
    let (id, stated) = found(&store, &objects, regular, MODEL, 2_048);
    let now = Instant::now();
    let answered = |demands: Option<proto::Demands>| {
        named((1..=16_u8).map(|n| {
            let mut frame = frame_for(MODEL, n, u64::from(n));
            frame.demands = demands;
            served(&store, &objects, frame, GATEWAY, (now, now), None)
        }))
    };
    let none = proto::Demands::default();
    let input = |input_window| {
        Some(proto::Demands {
            input_window,
            ..none
        })
    };
    let output = |output_window| {
        Some(proto::Demands {
            output_window,
            ..none
        })
    };
    let worker = Ok(vec![id]);
    // No block of demands, and a block that states none.
    assert_eq!(answered(None), worker);
    assert_eq!(answered(Some(none)), worker);
    // What the row states, beside the answer to a frame one token past it.
    assert_eq!((stated, answered(input(2_049))), (2_048, Err(WINDOW)));
    assert_eq!(answered(output(2_049)), Err(WINDOW));
    assert_eq!(answered(input(2_048)), worker);
    assert_eq!(answered(output(2_048)), worker);
}

/// A found prefill worker is held to the input alone, and a found decode
/// worker to every part, by frames that stand alone at a side's phase.
/// Each serves the model by a card of 2,048 tokens.
///
/// A prefill frame that states an input window of 2,048 tokens is
/// answered the prefill worker, beside an output window of 8,192 too.
/// One that states an input window of 2,049 is shed with no endpoint,
/// under `context-window`. A decode frame is shed so where either window
/// it states is past the worker's, and is answered the decode worker
/// where both are 2,048.
#[test]
fn a_found_prefill_worker_is_held_to_the_input_alone() {
    let (store, objects) = bed();
    let side = |name, kind| found(&store, &objects, (name, kind), PAIRED, 2_048);
    let (prefill, ahead_states) = side("p0", WorkerType::Prefill);
    let (decode, behind_states) = side("d0", WorkerType::Decode);
    assert_eq!((ahead_states, behind_states), (2_048, 2_048));
    let now = Instant::now();
    let answered = |phase: proto::Phase, demands: proto::Demands| {
        named((1..=16_u8).map(|n| {
            let frame = demanding(alone_at(n, phase), demands);
            served_alone(&store, &objects, frame, (GATEWAY, now), None)
        }))
    };
    let (ahead, behind) = (proto::Phase::Prefill, proto::Phase::Decode);
    let none = proto::Demands::default();
    let wide = proto::Demands {
        input_window: 2_048,
        output_window: 8_192,
        ..none
    };
    let prefills = Ok(vec![prefill]);
    assert_eq!(answered(ahead, wide), prefills, "the input alone");
    assert_eq!(answered(behind, wide), Err(WINDOW), "every part");
    let past = proto::Demands {
        input_window: 2_049,
        ..none
    };
    assert_eq!(answered(ahead, past), Err(WINDOW));
    assert_eq!(answered(behind, past), Err(WINDOW));
    let whole = proto::Demands {
        input_window: 2_048,
        output_window: 2_048,
        ..none
    };
    assert_eq!(answered(ahead, whole), prefills);
    assert_eq!(answered(behind, whole), Ok(vec![decode]));
}
