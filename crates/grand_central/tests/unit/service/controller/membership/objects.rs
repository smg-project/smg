//! The cases of the worker objects behind a call: a decision behind an
//! acknowledged call reads the fleet the call left, a call builds a row's
//! object at its write, its status behind it, and the holder pairs two
//! registered rows by the worker crate's reading of their runtime names.
//! The store counts the rows outside a list of engine families by the
//! same reading.

use super::*;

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
    store::LeasesStore::set_term(store.as_ref(), TERM);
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
        let row = store.get(id).expect("the row stands");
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
    let last = store.get(ids[2]).expect("the row stands");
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
    store::LeasesStore::set_term(store.as_ref(), TERM);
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
    let (store, door) = door();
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
        let row = store.by_key(url).expect("the registered row");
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

/// How many of the rows that register `names` as their runtimes stand
/// outside a generation's list of engine families that holds `listed`, in
/// the store a controller builds. Each row keeps its name as written.
fn outside_engines(listed: &[&str], names: &[&str]) -> u32 {
    let (store, door) = door();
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
        let row = store.by_key(&url).expect("the registered row");
        assert_eq!(row.facts.engine_kind, name, "{url}");
    }
    // The members are read under the lists at the build a join owes.
    store.publish_now();
    store.outside_lists().engines
}

/// The store a controller builds counts the members outside a list of
/// engine families by the worker crate's reading of a row's runtime name,
/// the reading the holder's objects are built by. Two registrations that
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

/// The reading holds wherever a member is read under the lists, past its
/// first read. An apply of other lists reads the standing rows again by
/// it. A build reads by it a row that a registration wrote again in
/// place.
#[test]
fn a_later_list_and_a_row_written_again_are_counted_by_the_same_reading() {
    use smg_worker::worker::RuntimeType;

    let name = RuntimeType::Generic.as_str();
    let spelled = name.to_uppercase();
    let url = "grpc://10.0.5.1:8000";
    let (store, door) = door();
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
        store.by_key(url).expect("the registered row")
    };
    store
        .apply(listing(1, &["another"]))
        .expect("above the unbound start");
    let first = register(&[], Mode::Add);
    store.publish_now();
    assert_eq!(store.outside_lists().engines, 1);
    // The next generation lists the runtime as the worker crate names it:
    // its apply reads the standing row again.
    store
        .apply(listing(2, &[name]))
        .expect("the next generation");
    assert_eq!(store.outside_lists().engines, 0);
    // A registration that states a label more writes the row again in
    // place: the next build reads the row's name again.
    let again = register(&[("tier", "a")], Mode::Upsert);
    assert_eq!(again.id, first.id);
    assert_eq!(again.facts.engine_kind, spelled);
    assert!(again.revision > first.revision);
    store.publish_now();
    assert_eq!(store.outside_lists().engines, 0);
}
