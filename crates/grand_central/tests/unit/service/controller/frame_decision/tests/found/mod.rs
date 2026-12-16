//! `worker_host::facts` derives demand facts from discovered worker objects. In these tests,
//! registering the same worker in place refreshes vision and reference support from its labels.
//! In `next_life` and `registered_again`, the store must lead term 1 to match `file`.
//! Both replacements inherit the address's running request count and circuit breaker.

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

const WINDOW: Shed = Some((ShedReason::NoEndpoints, "context-window"));

const VISION: Shed = Some((ShedReason::NoEndpoints, "vision"));

const REFERENCES: Shed = Some((ShedReason::NoEndpoints, "references"));

/// The workers process references, but none uses the requested pipeline.
const PIPELINE: Shed = Some((ShedReason::NoEndpoints, "pipeline"));

fn bed() -> (Arc<MemoryStore>, Arc<Objects<Members>>) {
    bed_under("random")
}

fn bed_under(policy: &str) -> (Arc<MemoryStore>, Arc<Objects<Members>>) {
    let store = Arc::new(MemoryStore::new());
    let objects = holder(&store);
    store
        .apply(preset(policy, 1))
        .expect("above the unbound start");
    (store, objects)
}

fn address(name: &str) -> String {
    format!("grpc://{name}:9000")
}

/// `window` is the model card's context length in tokens.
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

/// For this runtime and wire, `mm_processor` enables references via the registering host's
/// pipeline. The worker crate applies the same rule for gateway selection.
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

fn read(object: &dyn Worker) -> WorkerFacts {
    let mut facts = worker_host::facts(object, None);
    facts.incarnation = 1;
    facts
}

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

/// All answers must name the same workers in order or agree on one shed.
fn named(answers: impl Iterator<Item = Decision>) -> Result<Vec<WorkerId>, Shed> {
    let picks: Vec<Vec<WorkerId>> = together(answers.map(|answer| match answer.pick() {
        Some(pick) => Ok(pick.targets.iter().map(|target| target.id).collect()),
        None => Err(shed_of(&answer)),
    }))?;
    let first = picks.first().cloned().unwrap_or_default();
    assert!(picks.iter().all(|pick| *pick == first), "{picks:?}");
    Ok(first)
}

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
    assert_eq!(answered(None), worker);
    assert_eq!(answered(Some(none)), worker);
    assert_eq!((stated, answered(input(2_049))), (2_048, Err(WINDOW)));
    assert_eq!(answered(output(2_049)), Err(WINDOW));
    assert_eq!(answered(input(2_048)), worker);
    assert_eq!(answered(output(2_048)), worker);
}

/// As at the gateway, only the exact value `false` for `supports_vision` disables vision here.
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

/// A label patch leaves the vision flag unchanged. Patching this worker's absent `supports_vision`
/// label to `false` excludes it from vision requests at the gateway but leaves it eligible here.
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
    let bare = seeing("f0", None);
    let blind = seeing("f0", Some("false"));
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
            assert_eq!(states(&objects, id), (says_false.clone(), true));
            assert_eq!(answered(&store, &objects), Ok(vec![id]));
        }

        // Both upsert after a patch and direct update refresh the vision flag in place.
        let verb = (!patched).then_some(Over::Updated(&bare));
        let again = door.found_built(&Registrant::Control, Precondition::Any, &blind, verb);
        assert_eq!(again, Ok(MembershipWriteOutcome::InPlace(id)));
        assert_eq!(states(&objects, id), (says_false.clone(), false));
        assert_eq!(answered(&store, &objects), Err(VISION), "{patched}");
    }
}

/// For standalone phases, prefill checks only the input window. Decode checks both windows.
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
