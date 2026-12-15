//! The cases of a frame decided over workers a provider found. Such a
//! worker's row holds the facts the provider's reading states of its
//! worker object ([`worker_host::facts`]), its context window, whether it
//! takes images and how it processes media by reference among them, and
//! is written through the holder as any row is.

use std::{sync::Arc, time::Instant};

use smg_worker::{
    identity::{basic::Worker, builder::BasicWorkerBuilder},
    labels::{MM_PROCESSOR_LABEL, SUPPORTS_VISION_LABEL},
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
    store::{MembershipChange, MemoryStore, Registrant, WorkerFacts, WorkerPatch},
    worker_host::{
        self,
        tests::{processing, HolderDoor},
        Members, MembershipWriteOutcome, MembershipWriter as _, Objects, Over, Precondition,
    },
};

mod next_life;
mod registered_again;

/// The shed of a frame no worker's window holds.
const WINDOW: Shed = Some((ShedReason::NoEndpoints, "context-window"));

/// The shed of a frame that demands vision where no worker takes images.
const VISION: Shed = Some((ShedReason::NoEndpoints, "vision"));

/// The shed of a frame whose media by reference no worker processes.
const REFERENCES: Shed = Some((ShedReason::NoEndpoints, "references"));

/// The shed of a frame whose media by reference the workers process by
/// another pipeline than the one it demands.
const PIPELINE: Shed = Some((ShedReason::NoEndpoints, "pipeline"));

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

/// A regular worker at `name`, dialed over gRPC with its checks off, that
/// serves [`MODEL`] under the `supports_vision` label `says`, or under no
/// such label.
fn seeing(name: &str, says: Option<&str>) -> Arc<dyn Worker> {
    let object = <BasicWorkerBuilder>::new(address(name))
        .connection_mode(ConnectionMode::Grpc)
        .model(ModelCard::new(MODEL))
        .health_config(HealthCheckConfig {
            disable_health_check: true,
            ..HealthCheckConfig::default()
        });
    let object = match says {
        Some(says) => object.label(SUPPORTS_VISION_LABEL, says),
        None => object,
    };
    Arc::new(object.build())
}

/// The classic media rows' worker that runs its registering host's
/// pipeline ([`processing`]), found at `name`: of the runtime and on the
/// wire its row records, with its checks off. It serves [`MODEL`] under
/// its `mm_processor` label where `labelled`, else under no such label.
fn processing_at(name: &str, labelled: bool) -> Arc<dyn Worker> {
    let object = processing()
        .at(&address(name), labelled.then_some(MM_PROCESSOR_LABEL))
        .model(ModelCard::new(MODEL))
        .health_config(HealthCheckConfig {
            disable_health_check: true,
            ..HealthCheckConfig::default()
        });
    Arc::new(object.build())
}

/// The facts the provider's reading states of `object`, in the first life
/// of its URL.
fn read(object: &dyn Worker) -> WorkerFacts {
    let mut facts = worker_host::facts(object, None);
    facts.incarnation = 1;
    facts
}

/// The ready row of a regular worker a provider found ([`seeing`]), and
/// whether its facts state that it takes images.
fn labelled(
    store: &MemoryStore,
    objects: &Objects<Members>,
    name: &str,
    says: Option<&str>,
) -> (WorkerId, bool) {
    let facts = read(seeing(name, says).as_ref());
    let takes = facts.vision;
    (written_ready(store, objects, facts), takes)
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

/// A worker a provider found takes a frame that demands vision as a
/// gateway's own selection reads its `supports_vision` label. A worker
/// under no such label takes the frame, and so does one whose label says
/// `true`, or any value that is not `false` as written: `False` with a
/// capital is such a value. One whose label says `false` takes none: the
/// frame is shed with no endpoint, under `vision`. Each is answered a
/// frame that demands no vision. Beside a worker under no label, the one
/// whose label says `false` is left out, and the frame is answered the
/// other.
///
/// A worker written again where it stands, under a label that moves its
/// word, keeps its id, and the frames behind that write are answered by
/// the new word.
#[test]
fn a_found_worker_takes_images_unless_its_label_says_it_takes_none() {
    let now = Instant::now();
    let answered = |store: &MemoryStore, objects: &Objects<Members>, demands| {
        named((1..=16_u8).map(|n| {
            let frame = demanding(frame_for(MODEL, n, u64::from(n)), demands);
            served(store, objects, frame, GATEWAY, (now, now), None)
        }))
    };
    let none = proto::Demands::default();
    let vision = proto::Demands {
        vision: true,
        ..none
    };
    let words = [
        (None, true),
        (Some("true"), true),
        (Some("False"), true),
        (Some("auto"), true),
        (Some("false"), false),
    ];
    for (says, takes) in words {
        let (store, objects) = bed();
        let (id, stated) = labelled(&store, &objects, "f0", says);
        let asked = answered(&store, &objects, vision);
        let worker = Ok(vec![id]);
        // What the row states, beside the answer to the frame.
        let held = if takes { worker.clone() } else { Err(VISION) };
        assert_eq!((stated, asked), (takes, held), "under {says:?}");
        assert_eq!(answered(&store, &objects, none), worker, "{says:?}");
    }
    let (store, objects) = bed();
    let (bare, _) = labelled(&store, &objects, "f0", None);
    let (blind, _) = labelled(&store, &objects, "f1", Some("false"));
    assert_ne!(bare, blind);
    assert_eq!(answered(&store, &objects, vision), Ok(vec![bare]));

    let (store, objects) = bed();
    let (id, _) = labelled(&store, &objects, "f0", None);
    assert_eq!(answered(&store, &objects, vision), Ok(vec![id]));
    for (says, takes) in [(Some("false"), false), (None, true)] {
        let facts = read(seeing("f0", says).as_ref());
        assert_eq!(facts.vision, takes);
        let wrote = objects.upsert(&store, facts, Registrant::Control);
        assert_eq!(wrote, Some(MembershipChange::Relabelled { id }));
        let held = if takes { Ok(vec![id]) } else { Err(VISION) };
        assert_eq!(answered(&store, &objects, vision), held, "to {says:?}");
    }
}

/// A worker a provider found takes a frame whose media goes to a worker
/// by reference as a gateway's own selection reads the worker: by the
/// worker crate's rule over its runtime, its wire and its `mm_processor`
/// label. The classic media rows' worker that runs its registering
/// host's pipeline takes a frame that demands any worker for its
/// references, and one that demands that pipeline. A frame that demands
/// a pipeline of the worker's own is shed with no endpoint, under
/// `pipeline`. Under no such label the same worker takes none of the
/// three: each is shed with no endpoint, under `references`. Either is
/// answered a frame that demands none.
///
/// A worker written again where it stands, under a label that moves its
/// words, keeps its id, and the frames behind that write are answered by
/// the new words.
#[test]
fn a_found_worker_takes_media_by_reference_as_its_label_says() {
    use proto::demands::References::{Any, Caller, Worker as Own};
    let now = Instant::now();
    let answered = |store: &MemoryStore, objects: &Objects<Members>, demands| {
        named((1..=16_u8).map(|n| {
            let frame = demanding(frame_for(MODEL, n, u64::from(n)), demands);
            served(store, objects, frame, GATEWAY, (now, now), None)
        }))
    };
    let none = proto::Demands::default();
    // The worker of `id` is asked the three demands and none, and
    // answers as its label says.
    let holds = |store: &MemoryStore, objects: &Objects<Members>, id, labelled: bool| {
        let worker = Ok(vec![id]);
        let asked = [Any, Caller, Own].map(|references| {
            let demands = proto::Demands {
                references: references.into(),
                ..none
            };
            answered(store, objects, demands)
        });
        let held = if labelled {
            [worker.clone(), worker.clone(), Err(PIPELINE)]
        } else {
            [Err(REFERENCES), Err(REFERENCES), Err(REFERENCES)]
        };
        assert_eq!(asked, held, "labelled {labelled}");
        assert_eq!(answered(store, objects, none), worker, "{labelled}");
    };
    for labelled in [true, false] {
        let (store, objects) = bed();
        let facts = read(processing_at("f0", labelled).as_ref());
        let block = facts.demand_facts;
        let words = (block.references, block.host_pipeline);
        assert_eq!(words, (labelled, labelled));
        let id = written_ready(&store, &objects, facts);
        holds(&store, &objects, id, labelled);
    }

    let (store, objects) = bed();
    let bare = read(processing_at("f0", false).as_ref());
    let id = written_ready(&store, &objects, bare);
    holds(&store, &objects, id, false);
    for labelled in [true, false] {
        let facts = read(processing_at("f0", labelled).as_ref());
        let wrote = objects.upsert(&store, facts, Registrant::Control);
        assert_eq!(wrote, Some(MembershipChange::Relabelled { id }));
        holds(&store, &objects, id, labelled);
    }
}

/// A patch of labels behind a worker's registration moves no word of
/// whether the worker takes images: it writes the label and keeps the
/// row's word. So over a found worker under no label, a patch that brings
/// a label of `false` leaves a frame that demands vision answered that
/// worker, where a gateway's own selection refuses such a request. The
/// worker's next registration states the label's word in place, and the
/// frame is shed with no endpoint, under `vision`. An update in place
/// that brings the label states its word as well, with no patch between.
#[test]
fn a_patch_that_brings_a_label_leaves_the_rows_word_on_images() {
    let now = Instant::now();
    let vision = proto::Demands {
        vision: true,
        ..proto::Demands::default()
    };
    let answered = |store: &MemoryStore, objects: &Objects<Members>| {
        named((1..=16_u8).map(|n| {
            let frame = demanding(frame_for(MODEL, n, u64::from(n)), vision);
            served(store, objects, frame, GATEWAY, (now, now), None)
        }))
    };
    // The worker as it registered, and as a later write states it.
    let bare = seeing("f0", None);
    let blind = seeing("f0", Some("false"));
    // What the row states of images: its label, and its own word.
    let states = |objects: &Objects<Members>, id| {
        let row = objects.read_row(id).expect("the worker's row");
        let label = row.facts.labels.get(SUPPORTS_VISION_LABEL).cloned();
        (label, row.facts.vision)
    };
    let says_false = Some("false".to_owned());

    for patched in [true, false] {
        let (store, objects) = bed();
        let (id, _) = labelled(&store, &objects, "f0", None);
        let door = HolderDoor::new(Arc::clone(&store), Arc::clone(&objects));
        let row = objects.read_row(id).expect("the registered row");
        assert_eq!(states(&objects, id), (None, true));

        if patched {
            let mut labels = row.facts.labels.clone();
            labels.insert(SUPPORTS_VISION_LABEL.to_owned(), "false".to_owned());
            let patch = WorkerPatch {
                labels: Some(labels),
                ..WorkerPatch::default()
            };
            let wrote = objects.patch(&store, id, patch, row.revision);
            assert_eq!(wrote, Some(MembershipChange::Relabelled { id }));
            // The label landed, the row's word stands, and the frame is
            // answered the worker.
            assert_eq!(states(&objects, id), (says_false.clone(), true));
            assert_eq!(answered(&store, &objects), Ok(vec![id]));
        }

        // The worker's next registration states the label's word: an
        // upsert behind the patch, and an update in place with no patch.
        let verb = (!patched).then_some(Over::Updated(&bare));
        let again = door.found_built(&Registrant::Control, Precondition::Any, &blind, verb);
        assert_eq!(again, Ok(MembershipWriteOutcome::InPlace(id)));
        assert_eq!(states(&objects, id), (says_false.clone(), false));
        assert_eq!(answered(&store, &objects), Err(VISION), "{patched}");
    }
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
