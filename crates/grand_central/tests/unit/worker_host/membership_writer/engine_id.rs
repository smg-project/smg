//! The engine's KV transfer id at the worker host's door, the road of a
//! found row's pass. A row holds the id its worker's engine reported last.
//! A registration that stays in the row's life and is silent of the id
//! keeps the row's, and equal facts then write nothing. A registration that
//! states the label writes it, an empty one too, and one that starts
//! another life takes its own labels whole.

use smg_worker::registry::WorkerRegistry;
use tokio::sync::broadcast::error::TryRecvError;

use super::*;
use crate::worker_host::SoleLead;

/// The label a row holds its worker's engine id under.
const LABEL: &str = "kv_engine_id";

/// A worker host's door over a store and the holder of its worker objects,
/// with the two it writes through.
fn held() -> (Arc<MemoryStore>, Arc<Objects<Members>>, HolderDoor) {
    let store = Arc::new(MemoryStore::default());
    let objects = Arc::new(Objects::new(Arc::new(WorkerRegistry::new())));
    let door = HolderDoor::new(Arc::clone(&store), Arc::clone(&objects));
    (store, objects, door)
}

/// The facts a registration states of the worker at [`URL`], under
/// `labels`.
fn labelled(labels: &[(&str, &str)]) -> WorkerFacts {
    let labels = labels
        .iter()
        .map(|&(name, value)| (name.to_owned(), value.to_owned()));
    WorkerFacts {
        models: vec!["m".to_owned()],
        labels: labels.collect(),
        ..stated()
    }
}

/// A registration of `facts` through the host's door, laid over whatever
/// stands.
fn registers(
    door: &HolderDoor,
    facts: &WorkerFacts,
) -> Result<MembershipWriteOutcome, MembershipWriteRefused> {
    let state = |_: Option<&WorkerFacts>| facts.clone();
    door.found(&Registrant::Control, Precondition::Any, URL, &state)
}

/// The object that stands for the row under [`URL`].
fn object(objects: &Objects<Members>) -> Arc<dyn Worker> {
    let registry = objects.registry();
    registry.get_by_url(URL).expect("the row's object")
}

/// The engine of the worker at [`URL`] reports `id`: a health loop's read
/// leaves it in force on the row's object, and the holder writes the row
/// again, as a controller's health adapter has it written behind a probe
/// that passes.
fn engine_reports(store: &MemoryStore, objects: &Objects<Members>, id: &str) {
    let worker = object(objects);
    let held = objects.registry().get_id_by_url(URL).expect("its id");
    assert!(worker.refresh_kv_engine_id(Some(id.to_owned())));
    let probed = worker.revision();
    let laid = objects.tell_engine_id(store, &held, probed, SoleLead::TERM);
    assert!(
        laid.is_some_and(|laid| laid != probed),
        "the row is written"
    );
}

/// The id the row under [`URL`] holds, and the one in force on its object.
fn ids(_store: &MemoryStore, objects: &Objects<Members>) -> (Option<String>, Option<String>) {
    let row = objects.read_row_under(URL).expect("the row");
    let on_the_row = row.facts.labels.get(LABEL).cloned();
    (on_the_row, object(objects).kv_engine_id())
}

/// What [`ids`] gives where the row and its object both hold `id`.
fn both(id: &str) -> (Option<String>, Option<String>) {
    (Some(id.to_owned()), Some(id.to_owned()))
}

/// The id of the row a registration made or wrote in place.
fn store_id(wrote: Result<MembershipWriteOutcome, MembershipWriteRefused>) -> WorkerId {
    match wrote.expect("the door takes the registration") {
        MembershipWriteOutcome::Registered(id) | MembershipWriteOutcome::InPlace(id) => id,
        other => panic!("a registration that wrote its row, not {other:?}"),
    }
}

/// A registration stated again through the host's door, equal but silent of
/// the engine's id, over a row that holds the id a probe's read gave: the
/// door keeps the row's id, so the facts are equal and nothing is written. The
/// row keeps its revision, the registry keeps its object and tells no
/// event, the store tells none, and the object keeps the id.
#[test]
fn a_registration_stated_again_silent_of_the_engine_id_writes_nothing() {
    let (store, objects, door) = held();
    let gold = labelled(&[("tier", "gold")]);
    let id = store_id(registers(&door, &gold));
    // Equal facts write nothing while the row holds no id.
    assert_eq!(
        registers(&door, &gold),
        Ok(MembershipWriteOutcome::Unmoved(id))
    );
    engine_reports(&store, &objects, "engine-1");
    assert_eq!(ids(&store, &objects), both("engine-1"));

    let row = objects.read_row_under(URL).expect("the row");
    let standing = object(&objects);
    let mut events = objects.registry().subscribe_events();
    let epoch = store.epoch();
    assert_eq!(
        registers(&door, &gold),
        Ok(MembershipWriteOutcome::Unmoved(id))
    );
    assert_eq!(
        objects.read_row_under(URL),
        Some(row),
        "the row keeps its revision"
    );
    assert_eq!(store.epoch(), epoch, "the store tells no event");
    assert!(
        Arc::ptr_eq(&object(&objects), &standing),
        "no object is laid"
    );
    assert!(matches!(events.try_recv(), Err(TryRecvError::Empty)));
    assert_eq!(standing.kv_engine_id().as_deref(), Some("engine-1"));
}

/// A registration that changes another label and is silent of the engine's
/// id writes the row in place, and the id stands on the row and on the
/// object laid of it. A registration that states as many labels as a row
/// holds is taken as it is: the door keeps no label that would take the
/// row past its bound, and refuses no registration for one.
#[test]
fn a_registration_in_place_silent_of_the_engine_id_keeps_the_rows() {
    let (store, objects, door) = held();
    let id = store_id(registers(&door, &labelled(&[("tier", "gold")])));
    engine_reports(&store, &objects, "engine-1");

    let silver = labelled(&[("tier", "silver")]);
    assert_eq!(
        registers(&door, &silver),
        Ok(MembershipWriteOutcome::InPlace(id))
    );
    let row = objects.read_row_under(URL).expect("the row");
    let tier = row.facts.labels.get("tier").map(String::as_str);
    assert_eq!(tier, Some("silver"));
    assert_eq!(ids(&store, &objects), both("engine-1"));
    let laid = object(&objects);
    let built_with = laid.metadata().spec.kv_engine_id.clone();
    assert_eq!(built_with.as_deref(), Some("engine-1"));

    // A registration at the bound of labels, silent of the id.
    let names: Vec<String> = (0..WorkerFacts::LABELS)
        .map(|at| format!("label-{at}"))
        .collect();
    let full: Vec<(&str, &str)> = names.iter().map(|name| (name.as_str(), "x")).collect();
    let full = labelled(&full);
    assert_eq!(
        registers(&door, &full),
        Ok(MembershipWriteOutcome::InPlace(id))
    );
    let row = objects.read_row_under(URL).expect("the row");
    assert_eq!(row.facts.labels, full.labels);
    assert_eq!(ids(&store, &objects), (None, None));
}

/// A registration in place that is silent of the engine's id leaves a row
/// that states the id in force. So the object laid of it shares the
/// standing object's state: a re-read still owed stays owed, and what a
/// probe of the standing object reads behind the lay reaches it.
#[test]
fn a_registration_in_place_silent_of_the_engine_id_shares_its_objects_state() {
    let (store, objects, door) = held();
    let id = store_id(registers(&door, &labelled(&[("tier", "gold")])));
    engine_reports(&store, &objects, "engine-1");
    let stood = object(&objects);
    stood.set_kv_engine_id_confirmed(false);

    let silver = labelled(&[("tier", "silver")]);
    assert_eq!(
        registers(&door, &silver),
        Ok(MembershipWriteOutcome::InPlace(id))
    );
    assert!(!object(&objects).kv_engine_id_confirmed(), "still owed");
    let read = Some("engine-2".to_owned());
    let epoch = store.epoch();
    assert!(stood.refresh_kv_engine_id(read), "where it stood");
    assert_eq!(store.epoch(), epoch, "a read writes no row");
    assert_eq!(
        ids(&store, &objects),
        both("engine-2"),
        "the row, the object"
    );
}

/// A registration that states the label is of record: another value is
/// written, and so is an empty one, which names no id. A registration
/// that is silent of the label then keeps the empty one: a registrant
/// clears the id by stating it empty, and silence does not bring it back.
#[test]
fn a_registration_that_states_the_engine_id_label_is_of_record() {
    let (store, objects, door) = held();
    let id = store_id(registers(&door, &labelled(&[("tier", "gold")])));
    engine_reports(&store, &objects, "engine-1");

    let another = labelled(&[("tier", "gold"), (LABEL, "engine-2")]);
    assert_eq!(
        registers(&door, &another),
        Ok(MembershipWriteOutcome::InPlace(id))
    );
    assert_eq!(ids(&store, &objects), both("engine-2"));

    let cleared = labelled(&[("tier", "gold"), (LABEL, "")]);
    assert_eq!(
        registers(&door, &cleared),
        Ok(MembershipWriteOutcome::InPlace(id))
    );
    assert_eq!(ids(&store, &objects), (Some(String::new()), None));

    let silent = labelled(&[("tier", "gold")]);
    assert_eq!(
        registers(&door, &silent),
        Ok(MembershipWriteOutcome::Unmoved(id))
    );
    assert_eq!(ids(&store, &objects), (Some(String::new()), None));
}

/// A found row's pass whose read of the engine gives no id keeps the id
/// the row holds: the pass states the worker it built, and that worker is
/// in force of none. The facts are equal then, and the pass writes nothing.
#[test]
fn a_found_rows_pass_whose_read_gives_no_engine_id_keeps_the_rows() {
    let (store, objects, door) = held();
    let maker = Registrant::provider("pool", "first").expect("a maker");
    let built = |id: Option<&str>| -> Arc<dyn Worker> {
        let worker = <BasicWorkerBuilder>::new(URL).model(ModelCard::new("m"));
        let worker = match id {
            Some(id) => worker.kv_engine_id(id),
            None => worker,
        };
        Arc::new(worker.build())
    };
    let pass = |id: Option<&str>| {
        let wrote = door.found_rows(&maker, Precondition::Any, &[built(id)], None);
        let wrote = wrote.expect("the door takes the pass");
        assert_eq!(wrote.len(), 1);
        wrote[0]
    };

    // The first pass reads the engine's id, and states it.
    let MembershipWriteOutcome::Registered(id) = pass(Some("engine-1")) else {
        panic!("the first pass registers the row");
    };
    assert_eq!(ids(&store, &objects), both("engine-1"));
    assert_eq!(pass(Some("engine-1")), MembershipWriteOutcome::Unmoved(id));

    // A pass whose read gives none.
    let row = objects.read_row_under(URL).expect("the row");
    assert_eq!(pass(None), MembershipWriteOutcome::Unmoved(id));
    assert_eq!(objects.read_row_under(URL), Some(row));
    assert_eq!(ids(&store, &objects), both("engine-1"));
}

/// A registration that starts another life takes its own labels whole: the
/// id the old life's row held does not cross. The new life's object is in
/// force of none, and a health loop reads its engine where it starts not
/// ready.
#[test]
fn a_registration_that_starts_another_life_takes_its_own_labels_whole() {
    let (store, objects, door) = held();
    let old = store_id(registers(&door, &labelled(&[("tier", "gold")])));
    engine_reports(&store, &objects, "engine-1");

    // The worker serves another model: another life.
    let next = WorkerFacts {
        models: vec!["m".to_owned(), "n".to_owned()],
        ..labelled(&[("tier", "gold")])
    };
    let wrote = registers(&door, &next).expect("the door takes the registration");
    let MembershipWriteOutcome::Another { old: left, new } = wrote else {
        panic!("another life, not {wrote:?}");
    };
    assert_eq!(left, old);
    let row = objects.read_row_under(URL).expect("the next life's row");
    assert_eq!(row.id, new);
    assert_eq!(row.facts.labels, next.labels);
    assert_eq!(ids(&store, &objects), (None, None));
}
