//! Within one worker life, omitting `kv_engine_id` keeps the row's label if it fits.
//! An explicit label wins. An empty value clears the live id. A new life inherits no engine id.

use smg_worker::registry::WorkerRegistry;
use tokio::sync::broadcast::error::TryRecvError;

use super::*;
use crate::worker_host::SoleLead;

const LABEL: &str = "kv_engine_id";

fn held() -> (Arc<MemoryStore>, Arc<Objects<Members>>, HolderDoor) {
    let store = Arc::new(MemoryStore::default());
    let objects = Arc::new(Objects::new(Arc::new(WorkerRegistry::new())));
    let door = HolderDoor::new(Arc::clone(&store), Arc::clone(&objects));
    (store, objects, door)
}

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

fn registers(
    door: &HolderDoor,
    facts: &WorkerFacts,
) -> Result<MembershipWriteOutcome, MembershipWriteRefused> {
    let state = |_: Option<&WorkerFacts>| facts.clone();
    door.found(&Registrant::Control, Precondition::Any, URL, &state)
}

fn object(objects: &Objects<Members>) -> Arc<dyn Worker> {
    let registry = objects.registry();
    registry.get_by_url(URL).expect("the row's object")
}

/// Model a successful controller probe. The health loop updates the live id before the adapter
/// asks the holder to write the row.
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

fn both(id: &str) -> (Option<String>, Option<String>) {
    (Some(id.to_owned()), Some(id.to_owned()))
}

fn store_id(wrote: Result<MembershipWriteOutcome, MembershipWriteRefused>) -> WorkerId {
    match wrote.expect("the door takes the registration") {
        MembershipWriteOutcome::Registered(id) | MembershipWriteOutcome::InPlace(id) => id,
        other => panic!("a registration that wrote its row, not {other:?}"),
    }
}

/// Preserving the probed id before comparing facts makes an otherwise equal retry a no-op.
#[test]
fn a_registration_stated_again_silent_of_the_engine_id_writes_nothing() {
    let (store, objects, door) = held();
    let gold = labelled(&[("tier", "gold")]);
    let id = store_id(registers(&door, &gold));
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

/// At the label limit, skip the inherited id so it cannot cause registration to fail.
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

/// If an in-place registration omits the id and inherits it, pending rereads carry over.
/// A later probe of the old object can still update the new object's id.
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

/// This discovery pass omits the label when the engine reports no id.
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

    let MembershipWriteOutcome::Registered(id) = pass(Some("engine-1")) else {
        panic!("the first pass registers the row");
    };
    assert_eq!(ids(&store, &objects), both("engine-1"));
    assert_eq!(pass(Some("engine-1")), MembershipWriteOutcome::Unmoved(id));

    let row = objects.read_row_under(URL).expect("the row");
    assert_eq!(pass(None), MembershipWriteOutcome::Unmoved(id));
    assert_eq!(objects.read_row_under(URL), Some(row));
    assert_eq!(ids(&store, &objects), both("engine-1"));
}

/// Adding a model starts a new life. If the new worker starts unready, the health loop reads
/// its own engine's id.
#[test]
fn a_registration_that_starts_another_life_takes_its_own_labels_whole() {
    let (store, objects, door) = held();
    let old = store_id(registers(&door, &labelled(&[("tier", "gold")])));
    engine_reports(&store, &objects, "engine-1");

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
