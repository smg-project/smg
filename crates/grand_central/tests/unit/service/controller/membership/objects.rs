//! The cases of the worker objects behind a call: a decision behind an
//! acknowledged call reads the fleet the call left, a call builds a row's
//! object at its write, its status behind it, and the holder pairs two
//! registered rows by the worker crate's reading of their runtime names.
//! The holder counts the rows outside a list of engine families by the
//! same reading.

use super::*;
use crate::worker_host::{Members, Objects};

/// The replica's worker objects hold a call's write when the call
/// answers. No task follows the store here, and a decision follows
/// nothing: each is the in-process front's over the list the holder
/// lends as the door's last call left it. A worker registered through
/// the door is named by a decision behind the call. One whose
/// deregistration was acknowledged is named by none behind it, and
/// neither is one whose drain was acknowledged: a drain is written on
/// the worker object first. The replica's own writer shares the door's
/// turn: a worker it drains is named by none behind its answer.
#[tokio::test]
async fn a_decision_behind_an_acknowledged_call_reads_the_fleet_the_call_left() {
    use std::collections::BTreeSet;

    use crate::service::controller::decision_slots::tests::{frame, lent_pick, preset};

    let (store, feed) = journaled_from(&LeasePlace::Process, 0);
    MemoryStore::set_term(store.as_ref(), TERM);
    let objects = holder(&store);
    let door = MembershipCalls::based(Arc::clone(&store), feed.log, 0, Arc::clone(&objects));
    let door = Arc::new(door);
    store
        .apply(preset("round_robin", 1))
        .expect("above the unbound start");
    // The workers twelve decisions name, with no follow of the case's.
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
    // An acknowledged deregistration: no decision behind it names the
    // worker.
    leave(ids[0], false);
    assert_eq!(named(), BTreeSet::from([ids[1], ids[2]]));
    // And an acknowledged drain.
    leave(ids[1], true);
    assert_eq!(named(), BTreeSet::from([ids[2]]));
    // The last worker is drained through the replica's own writer,
    // over the same door: no decision behind its answer names a worker.
    let hosted = ReplicaMembershipWriter::new(Arc::clone(&door), operator(), under(TERM));
    let last = door.objects.read_row(ids[2]).expect("the row stands");
    let by = Remover::Registrant(&last.maker);
    assert_eq!(
        hosted.drained(by, "grpc://w2:8000", standing(&last)),
        Ok(MembershipWriteOutcome::Draining(ids[2]))
    );
    assert_eq!(named(), BTreeSet::new());
}

/// A call's write of a row builds the row's worker object where it is
/// written, and what the table still leads reaches the object behind
/// the write: the registry tells a registration, then the status the
/// connect signal moved, as the log tells the two. So it is for a call
/// of one row, for each rank of a wide call, and for a row the
/// replica's own writer lays. A door that wrote the table alone would
/// build each object behind its connect signal, ready from the start,
/// and the registry would tell no status.
#[test]
fn a_call_builds_a_rows_object_at_its_write_and_its_status_follows() {
    use smg_worker::registry::event::WorkerEvent;

    use crate::store::HealthPolicy;

    let (store, feed) = journaled_from(&LeasePlace::Process, 0);
    MemoryStore::set_term(store.as_ref(), TERM);
    let objects = holder(&store);
    let mut events = objects.registry().subscribe_events();
    let door = Arc::new(MembershipCalls::based(store, feed.log, 0, objects));
    // What the registry told since the last read, in its order.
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
    // A rank's connect signal is written behind its own row: the first
    // rank's status reaches its object ahead of the second rank's write.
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

/// A registration states its runtime's name as its host writes it, and
/// the row keeps that spelling. The replica's holder hands the pair rule
/// the worker crate's reading of the name, so a prefill and a decode whose
/// registrations spell one runtime two ways pair.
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

/// The generation `number`, whose list of engine families holds `listed`.
fn listing(number: u64, listed: &[&str]) -> crate::document::AppliedSpec {
    use crate::document::{AppliedSpec, PolicySpec};

    let mut document = PolicySpec::preset("round_robin").expect("a preset of this build");
    document.generation = number;
    document.view.engines = listed.iter().map(|&name| name.to_owned()).collect();
    AppliedSpec::validate(&document).expect("the document validates")
}

/// The door of [`door`] with the holder it decides over: the rows a
/// scrape counts.
fn held_door() -> (Arc<MemoryStore>, MembershipCalls, Arc<Objects<Members>>) {
    let (store, feed) = journaled_from(&LeasePlace::Process, 0);
    MemoryStore::set_term(store.as_ref(), TERM);
    let objects = holder(&store);
    let door = MembershipCalls::based(Arc::clone(&store), feed.log, 0, Arc::clone(&objects));
    (store, door, objects)
}

/// What a scrape counts: the holder's rows outside the standing
/// generation's list of engine families, then outside its list of zones.
fn outside(store: &MemoryStore, objects: &Objects<Members>) -> [u32; 2] {
    store.deciding(|world| objects.outside(world.spec().lists()))
}

/// How many of the rows that register `names` as their runtimes stand
/// outside a generation's list of engine families that holds `listed`, as
/// the door's holder counts them. Each row keeps its name as written.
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

/// A measurement for the Numbers table, not a check: what a scrape's walk
/// of the holder's rows costs ([`outside`]), in release under Callgrind, by
/// the difference of two runs that differ in their walks alone. The run is
/// named in the environment, `OUTSIDE_WALK=<rows>:<walks>`, and with none
/// nothing is walked. `OUTSIDE_HOLD=<rows>:<walks>` runs the part of each
/// walk that the holder's read lock is held for, alone
/// ([`Objects::every_remainder`]). The rows stand under a list that names
/// one engine family, every second row outside it.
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

/// The holder counts the rows outside a list of engine families by the
/// worker crate's reading of a row's runtime name, the reading its
/// objects are built by. Two registrations that
/// spell a listed runtime two ways both stand inside the list.
#[test]
fn two_registrations_that_spell_a_listed_runtime_two_ways_stand_inside_its_list() {
    use smg_worker::worker::RuntimeType;

    let name = RuntimeType::Generic.as_str();
    let spelled = name.to_uppercase();
    let spelled = spelled.as_str();
    assert_eq!(outside_engines(&[name], &[spelled, name]), 0);
    // A runtime the list does not hold is outside it in either spelling.
    assert_eq!(outside_engines(&["another"], &[spelled, name]), 2);
}

/// What the same count reads of the other names. A list's entry in another
/// spelling than the worker crate's names no member. Where the list holds
/// no entry in that crate's own spelling, every row of the runtime is
/// outside it, the row that writes the entry to the letter too. A list
/// that holds both spellings holds the runtime, and neither row is
/// counted. The worker crate's word for no runtime states none, so a row
/// that writes it is outside no list. A name the worker crate does not
/// know is compared as written: inside where the list holds it to the
/// letter, and outside in another spelling.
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

/// The count is made where it is read, of the rows and the lists that
/// stand: the reading holds under the next generation's lists, and for a
/// row that a registration wrote again in place.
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
    // The next generation lists the runtime as the worker crate names it:
    // the standing row is inside its list.
    store
        .apply(listing(2, &[name]))
        .expect("the next generation");
    assert_eq!(outside(&store, &objects)[0], 0);
    // A registration that states a label more writes the row again in
    // place: the row's name reads as before.
    let again = register(&[("tier", "a")], Mode::Upsert);
    assert_eq!(again.id, first.id);
    assert_eq!(again.facts.engine_kind, spelled);
    assert!(again.revision > first.revision);
    assert_eq!(outside(&store, &objects)[0], 0);
}

/// The generation `number`, whose lists hold the engine families
/// `engines`, the zones `zones` and the label selectors `labels`.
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

/// The count a scrape renders reads as the store's own count did, over one
/// script of writes and applied generations. Lists of label selectors
/// alone leave no row outside them. A list of families counts the standing
/// rows at its apply and the row that joins behind it, and a list of zones
/// counts by zone. A row written again under a listed family and zone
/// stands inside both, and a row that left is counted no more.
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
    // The selectors alone: no row is outside them, at an apply or a join.
    assert_eq!(apply(1, &[], &[], &["tier"]), [0, 0]);
    assert_eq!(write("http://a:8000", "beta", "west"), [0, 0]);
    assert_eq!(write("http://b:8000", "beta", "west"), [0, 0]);
    // A list of families counts both rows at its apply, and the row that
    // joins behind it.
    assert_eq!(apply(2, &["alpha"], &[], &[]), [2, 0]);
    assert_eq!(write("http://c:8000", "beta", "west"), [3, 0]);
    // A list that takes the family in leaves none outside, and one that
    // names another leaves the three.
    assert_eq!(apply(3, &["alpha", "beta"], &[], &[]), [0, 0]);
    assert_eq!(apply(4, &["gamma"], &[], &[]), [3, 0]);
    // The selectors alone again.
    assert_eq!(apply(5, &[], &[], &["tier"]), [0, 0]);
    assert_eq!(write("http://d:8000", "beta", "west"), [0, 0]);
    // A list of zones counts the four at its apply and the fifth at its
    // join.
    assert_eq!(apply(6, &[], &["east"], &[]), [0, 4]);
    assert_eq!(write("http://e:8000", "beta", "west"), [0, 5]);
    // Under both lists a row written again under a listed family and zone
    // stands inside both, and outside both again under the names it had.
    assert_eq!(apply(7, &["alpha"], &["east"], &[]), [5, 5]);
    assert_eq!(write("http://a:8000", "alpha", "east"), [4, 4]);
    assert_eq!(write("http://a:8000", "beta", "west"), [5, 5]);
    // A row that left is counted no more.
    let left = objects.read_row_under("http://e:8000").expect("the row");
    let removed = objects.remove(&store, left.id, left.revision);
    assert!(removed.is_some(), "the row leaves");
    assert_eq!(outside(&store, &objects), [4, 4]);
}
