//! Rows retain the registered spelling. Pairing and engine family counts use the worker
//! crate's interpretation of the runtime name, just as object construction does.

use super::*;
use crate::worker_host::{Members, Objects};

/// No task follows the store here. Both writers share the door's turn and apply drains
/// to the object first, so decisions can use the holder's list as soon as the call returns.
#[tokio::test]
async fn a_decision_behind_an_acknowledged_call_reads_the_fleet_the_call_left() {
    use std::collections::BTreeSet;

    use crate::service::controller::decision_slots::tests::{frame, lent_pick, preset};

    let (store, log, _) = journaled_from(&LeasePlace::Process, 0);
    MemoryStore::set_term(store.as_ref(), TERM);
    let objects = holder(&store);
    let door = MembershipCalls::based(Arc::clone(&store), log, 0, Arc::clone(&objects));
    let door = Arc::new(door);
    store
        .apply(preset("round_robin", 1))
        .expect("above the unbound start");
    let named = || -> BTreeSet<WorkerId> {
        (1..=12)
            .filter_map(|seed| lent_pick(&store, &objects, frame(seed, u64::from(seed))))
            .collect()
    };
    let ids: Vec<WorkerId> = ["w0", "w1", "w2"]
        .iter()
        .map(|name| {
            let asked = ask(unchecked(&format!("grpc://{name}:8000")), Mode::Add);
            let told = door
                .register(&operator(), under(TERM), &asked)
                .expect("the door takes the worker");
            WorkerId(row_of(&told).id)
        })
        .collect();
    assert_eq!(named(), ids.iter().copied().collect());
    let leave = |id: WorkerId, drain: bool| {
        let row = door.objects.read_row(id).expect("the row stands");
        let request = proto::DeregisterWorkerRequest {
            worker_id: id.0,
            revision: row.revision,
            drain,
        };
        door.deregister(&operator(), under(TERM), &request)
            .expect("the door acknowledges");
    };
    leave(ids[0], false);
    assert_eq!(named(), BTreeSet::from([ids[1], ids[2]]));
    leave(ids[1], true);
    assert_eq!(named(), BTreeSet::from([ids[2]]));
    let hosted = ReplicaMembershipWriter::new(Arc::clone(&door), operator(), under(TERM));
    let last = door.objects.read_row(ids[2]).expect("the row stands");
    let by = Remover::Registrant(&last.maker);
    assert_eq!(
        hosted.drained(by, "grpc://w2:8000", standing(&last)),
        Ok(MembershipWriteOutcome::Draining(ids[2]))
    );
    assert_eq!(named(), BTreeSet::new());
}

/// The registry must match log order for each rank. Building the object after the signal
/// would make it ready at registration and hide the status change.
#[test]
fn a_call_builds_a_rows_object_at_its_write_and_its_status_follows() {
    use smg_worker::registry::event::WorkerEvent;

    use crate::store::HealthPolicy;

    let (store, log, _) = journaled_from(&LeasePlace::Process, 0);
    MemoryStore::set_term(store.as_ref(), TERM);
    let objects = holder(&store);
    let mut events = objects.registry().subscribe_events();
    let door = Arc::new(MembershipCalls::based(store, log, 0, objects));
    let mut told = move || -> Vec<&'static str> {
        let mut told = Vec::new();
        while let Ok(event) = events.try_recv() {
            told.push(match event {
                WorkerEvent::Registered { .. } => "registered",
                WorkerEvent::Replaced { .. } => "replaced",
                WorkerEvent::Removed { .. } => "removed",
                WorkerEvent::StatusChanged { .. } => "status",
            });
        }
        told
    };
    door.register(&operator(), under(TERM), &ask(unchecked(URL), Mode::Add))
        .expect("one row");
    assert_eq!(told(), ["registered", "status"]);
    let ranks = proto::WorkerSpec {
        dp_size: 2,
        ..unchecked("grpc://wide:8000")
    };
    door.register(&operator(), under(TERM), &ask(ranks, Mode::Add))
        .expect("two ranks");
    // Each rank's signal precedes the next rank's registration.
    assert_eq!(told(), ["registered", "status", "registered", "status"]);
    let hosted = ReplicaMembershipWriter::new(Arc::clone(&door), operator(), under(TERM));
    let own = "grpc://own:8000";
    let wrote = hosted.found_one(&found("pods/a"), own, &|_| WorkerFacts {
        key: own.to_owned(),
        engine: own.to_owned(),
        health: HealthPolicy {
            probes: false,
            ..HealthPolicy::default()
        },
        ..found_facts()
    });
    assert!(
        matches!(wrote, Ok(MembershipWriteOutcome::Registered(_))),
        "{wrote:?}"
    );
    assert_eq!(told(), ["registered", "status"]);
}

#[test]
fn two_registrations_that_spell_one_runtime_two_ways_pair() {
    use smg_worker::worker::RuntimeType;

    use crate::document::spec::Pairing;

    let name = RuntimeType::Generic.as_str();
    let (_, door) = door();
    let sides = [
        (
            "grpc://10.0.3.1:8000",
            proto::Role::Prefill,
            name.to_uppercase(),
        ),
        ("grpc://10.0.3.2:8000", proto::Role::Decode, name.to_owned()),
    ];
    for (url, role, runtime) in &sides {
        let stated = proto::WorkerSpec {
            role: *role as i32,
            runtime: runtime.clone(),
            ..unchecked(url)
        };
        door.register(&operator(), under(TERM), &ask(stated, Mode::Add))
            .expect("one row");
        let row = door
            .objects
            .read_row_under(url)
            .expect("the registered row");
        assert_eq!(&row.facts.engine_kind, runtime, "{url}");
    }
    let registry = door.objects.registry();
    let generation = registry
        .model_generation("model-a")
        .expect("the model's generation");
    for mode in [Pairing::Off, Pairing::Lenient] {
        let classes = door.objects.pair_classes(&generation, mode);
        assert_eq!(
            (classes.prefills(), classes.decodes()),
            (&[1][..], &[1][..]),
            "{mode:?}"
        );
    }
}

fn listing(number: u64, listed: &[&str]) -> crate::document::AppliedSpec {
    use crate::document::{AppliedSpec, PolicySpec};

    let mut document = PolicySpec::preset("round_robin").expect("a preset of this build");
    document.generation = number;
    document.view.engines = listed.iter().map(|&name| name.to_owned()).collect();
    AppliedSpec::validate(&document).expect("the document validates")
}

fn held_door() -> (Arc<MemoryStore>, MembershipCalls, Arc<Objects<Members>>) {
    let (store, log, _) = journaled_from(&LeasePlace::Process, 0);
    MemoryStore::set_term(store.as_ref(), TERM);
    let objects = holder(&store);
    let door = MembershipCalls::based(Arc::clone(&store), log, 0, Arc::clone(&objects));
    (store, door, objects)
}

/// Counts outside the current generation's lists, engine families first and zones second.
fn outside(store: &MemoryStore, objects: &Objects<Members>) -> [u32; 2] {
    store.deciding(|world| objects.outside(world.spec().lists()))
}

fn outside_engines(listed: &[&str], names: &[&str]) -> u32 {
    let (store, door, objects) = held_door();
    store
        .apply(listing(1, listed))
        .expect("above the unbound start");
    for (at, &name) in names.iter().enumerate() {
        let url = format!("grpc://10.0.4.{at}:8000");
        let stated = proto::WorkerSpec {
            runtime: name.to_owned(),
            ..unchecked(&url)
        };
        door.register(&operator(), under(TERM), &ask(stated, Mode::Add))
            .expect("one row");
        let row = door
            .objects
            .read_row_under(&url)
            .expect("the registered row");
        assert_eq!(row.facts.engine_kind, name, "{url}");
    }
    outside(&store, &objects)[0]
}

/// In release, subtract Callgrind totals varying only walks in `OUTSIDE_WALK=<rows>:<walks>`.
/// Use `OUTSIDE_HOLD` with the same format to isolate the part under the holder's read lock.
#[test]
#[ignore = "a measurement for the Numbers table, run by name"]
fn measure_a_scrapes_walk() {
    let named = |name: &str| std::env::var_os(name).map(|run| (run, name == "OUTSIDE_HOLD"));
    let Some((run, hold)) = named("OUTSIDE_WALK").or_else(|| named("OUTSIDE_HOLD")) else {
        return;
    };
    let run = run.to_string_lossy();
    let mut named = run
        .split(':')
        .map(|n| n.parse::<usize>().expect("a number"));
    let (rows, walks) = (named.next().expect("rows"), named.next().expect("walks"));
    let (store, door, objects) = held_door();
    store
        .apply(listing(1, &["listed"]))
        .expect("above the unbound start");
    for at in 0..rows {
        let url = format!(
            "grpc://10.{}.{}.{}:8000",
            at >> 16,
            (at >> 8) & 255,
            at & 255
        );
        let runtime = if at % 2 == 0 { "listed" } else { "another" };
        let stated = proto::WorkerSpec {
            runtime: runtime.to_owned(),
            ..unchecked(&url)
        };
        door.register(&operator(), under(TERM), &ask(stated, Mode::Add))
            .expect("one row");
    }
    let mut read = 0;
    for _ in 0..walks {
        read += if hold {
            std::hint::black_box(objects.every_remainder()).len() / 2
        } else {
            std::hint::black_box(outside(&store, &objects))[0] as usize
        };
    }
    assert_eq!(read, rows / 2 * walks);
}

#[test]
fn two_registrations_that_spell_a_listed_runtime_two_ways_stand_inside_its_list() {
    use smg_worker::worker::RuntimeType;

    let name = RuntimeType::Generic.as_str();
    let spelled = name.to_uppercase();
    let spelled = spelled.as_str();
    assert_eq!(outside_engines(&[name], &[spelled, name]), 0);
    assert_eq!(outside_engines(&["another"], &[spelled, name]), 2);
}

/// A nonempty family list must name known runtimes canonically. Unknown names match literally.
/// The worker crate's value for no runtime never counts as outside.
#[test]
fn the_count_outside_a_list_reads_every_other_name_as_the_holder_does() {
    use smg_worker::worker::RuntimeType;

    let name = RuntimeType::Generic.as_str();
    let spelled = name.to_uppercase();
    let spelled = spelled.as_str();
    assert_eq!(outside_engines(&[spelled], &[spelled, name]), 2);
    assert_eq!(outside_engines(&[spelled, name], &[spelled, name]), 0);
    let none = RuntimeType::default().as_str();
    let shouted = none.to_uppercase();
    assert_eq!(outside_engines(&[name], &[none, shouted.as_str()]), 0);
    assert_eq!(outside_engines(&["made-up"], &["made-up"]), 0);
    assert_eq!(outside_engines(&["made-up"], &["MADE-UP"]), 1);
}

/// Each scrape uses the current rows and lists, including in-place updates.
#[test]
fn a_later_list_and_a_row_written_again_are_counted_by_the_same_reading() {
    use smg_worker::worker::RuntimeType;

    let name = RuntimeType::Generic.as_str();
    let spelled = name.to_uppercase();
    let url = "grpc://10.0.5.1:8000";
    let (store, door, objects) = held_door();
    let register = |labels: &[(&str, &str)], mode: Mode| {
        let stated = proto::WorkerSpec {
            runtime: spelled.clone(),
            labels: labels
                .iter()
                .map(|&(key, value)| (key.to_owned(), value.to_owned()))
                .collect(),
            ..unchecked(url)
        };
        door.register(&operator(), under(TERM), &ask(stated, mode))
            .expect("the door takes the row");
        door.objects
            .read_row_under(url)
            .expect("the registered row")
    };
    store
        .apply(listing(1, &["another"]))
        .expect("above the unbound start");
    let first = register(&[], Mode::Add);
    assert_eq!(outside(&store, &objects)[0], 1);
    store
        .apply(listing(2, &[name]))
        .expect("the next generation");
    assert_eq!(outside(&store, &objects)[0], 0);
    let again = register(&[("tier", "a")], Mode::Upsert);
    assert_eq!(again.id, first.id);
    assert_eq!(again.facts.engine_kind, spelled);
    assert!(again.revision > first.revision);
    assert_eq!(outside(&store, &objects)[0], 0);
}

fn viewing(
    number: u64,
    engines: &[&str],
    zones: &[&str],
    labels: &[&str],
) -> crate::document::AppliedSpec {
    use crate::document::{AppliedSpec, PolicySpec};

    let owned =
        |names: &[&str]| -> Vec<String> { names.iter().map(|&name| name.to_owned()).collect() };
    let mut document = PolicySpec::preset("round_robin").expect("a preset of this build");
    document.generation = number;
    document.view.engines = owned(engines);
    document.view.zones = owned(zones);
    document.view.labels = owned(labels);
    AppliedSpec::validate(&document).expect("the document validates")
}

/// Label selectors alone leave no rows outside. Family and zone counts are independent.
#[test]
fn the_count_outside_the_lists_follows_each_write_and_each_generation() {
    let (store, _door, objects) = held_door();
    let apply = |number: u64, engines: &[&str], zones: &[&str], labels: &[&str]| {
        store
            .apply(viewing(number, engines, zones, labels))
            .expect("a generation above the standing one");
        outside(&store, &objects)
    };
    let write = |key: &str, family: &str, zone: &str| {
        let facts = WorkerFacts {
            key: key.to_owned(),
            engine: key.to_owned(),
            incarnation: 1,
            engine_kind: family.to_owned(),
            zone: Some(zone.to_owned()),
            models: vec!["m".to_owned()],
            dp_size: 1,
            ..WorkerFacts::default()
        };
        let written = objects.upsert(&store, facts, Registrant::Control);
        written.expect("the store takes the write");
        outside(&store, &objects)
    };
    assert_eq!(apply(1, &[], &[], &["tier"]), [0, 0]);
    assert_eq!(write("http://a:8000", "beta", "west"), [0, 0]);
    assert_eq!(write("http://b:8000", "beta", "west"), [0, 0]);
    assert_eq!(apply(2, &["alpha"], &[], &[]), [2, 0]);
    assert_eq!(write("http://c:8000", "beta", "west"), [3, 0]);
    assert_eq!(apply(3, &["alpha", "beta"], &[], &[]), [0, 0]);
    assert_eq!(apply(4, &["gamma"], &[], &[]), [3, 0]);
    assert_eq!(apply(5, &[], &[], &["tier"]), [0, 0]);
    assert_eq!(write("http://d:8000", "beta", "west"), [0, 0]);
    assert_eq!(apply(6, &[], &["east"], &[]), [0, 4]);
    assert_eq!(write("http://e:8000", "beta", "west"), [0, 5]);
    assert_eq!(apply(7, &["alpha"], &["east"], &[]), [5, 5]);
    assert_eq!(write("http://a:8000", "alpha", "east"), [4, 4]);
    assert_eq!(write("http://a:8000", "beta", "west"), [5, 5]);
    let left = objects.read_row_under("http://e:8000").expect("the row");
    let removed = objects.remove(&store, left.id, left.revision);
    assert!(removed.is_some(), "the row leaves");
    assert_eq!(outside(&store, &objects), [4, 4]);
}
