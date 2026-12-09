//! The engine's KV transfer id at a registration call. A row holds the id
//! its worker's engine reported last: here a probe's read wrote it, as the
//! controller's health adapter has it written. A `RegisterWorker` that stays
//! in the row's life and is silent of the id keeps the row's, by the worker
//! host's own function, so equal facts answer the row unmoved. A `REPLACE`
//! starts another life and takes its own labels whole.

use super::*;

/// The label a row holds its worker's engine id under.
const LABEL: &str = "kv_engine_id";

/// A registration of `spec` under one label, `tier`, and silent of the
/// engine's id.
fn tiered(spec: proto::WorkerSpec, tier: &str) -> proto::WorkerSpec {
    proto::WorkerSpec {
        labels: [("tier".to_owned(), tier.to_owned())].into(),
        ..spec
    }
}

/// The engine of the worker under `key` reports `id`: a health loop's read
/// leaves it in force on the row's object, and the holder writes the row
/// again under `term`, as the health adapter has it written behind a probe
/// that passes. Answers the row as that write left it.
fn engine_reports(
    store: &MemoryStore,
    door: &MembershipCalls,
    key: &str,
    id: &str,
    term: u64,
) -> WorkerRow {
    let row = door.objects.read_row_under(key).expect("the row");
    let held = door.objects.object(row.id).expect("the row's object");
    let worker = door.objects.registry().get(&held).expect("it stands");
    assert!(worker.refresh_kv_engine_id(Some(id.to_owned())));
    let probed = worker.revision();
    let laid = door.objects.tell_engine_id(store, &held, probed, term);
    assert!(
        laid.is_some_and(|laid| laid != probed),
        "the row is written"
    );
    let written = door.objects.told_row_under(store, key).expect("the row");
    assert_eq!(engine_id(&written), Some(id));
    written
}

/// The id `row` holds.
fn engine_id(row: &WorkerRow) -> Option<&str> {
    row.facts.labels.get(LABEL).map(String::as_str)
}

/// The id the object of the row under `key` was built with.
fn built_with(door: &MembershipCalls, row: &WorkerRow) -> Option<String> {
    let held = door.objects.object(row.id).expect("the row's object");
    let worker = door.objects.registry().get(&held).expect("it stands");
    worker.metadata().spec.kv_engine_id.clone()
}

/// A registration call stated again, equal but silent of the engine's id,
/// over a row whose id a probe wrote: the call keeps the row's id, so the
/// facts are equal. The answer is the row unmoved, with its id. The row
/// keeps its revision, the store tells no event, and the registry keeps its
/// object and tells none.
#[test]
fn a_registration_call_stated_again_silent_of_the_engine_id_answers_the_row_unmoved() {
    let (store, door) = door();
    let gold = || ask(tiered(spec(URL), "gold"), Mode::Upsert);
    door.register(&operator(), under(TERM), &gold())
        .expect("registered");
    let row = engine_reports(&store, &door, URL, "engine-1", TERM);

    let kept = object_kept(&door, row.id);
    let epoch = store.epoch();
    let again = door
        .register(&operator(), under(TERM), &gold())
        .expect("the same registration");
    let unmoved = Event::Relabelled(super::super::worker_wire::row(&row));
    assert_eq!(again.event, Some(unmoved));
    assert_eq!(
        row_of(&again).labels.get(LABEL),
        Some(&"engine-1".to_owned())
    );
    assert_eq!(store.epoch(), epoch, "the store tells no event");
    assert_eq!(
        door.objects.told_row_under(&store, URL),
        Some(row),
        "the row keeps its revision"
    );
    kept();
}

/// A registration call that changes another label and is silent of the
/// engine's id writes the row in place, and the id stands on the row and on
/// the object laid of it. A call that states the label is of record:
/// another value is written.
#[test]
fn a_registration_call_in_place_silent_of_the_engine_id_keeps_the_rows() {
    let (store, door) = door();
    let upsert = |spec| door.register(&operator(), under(TERM), &ask(spec, Mode::Upsert));
    upsert(tiered(spec(URL), "gold")).expect("registered");
    let row = engine_reports(&store, &door, URL, "engine-1", TERM);

    let told = upsert(tiered(spec(URL), "silver")).expect("in place");
    assert!(matches!(told.event, Some(Event::Relabelled(_))), "{told:?}");
    let silver = door.objects.read_row_under(URL).expect("the row");
    assert_eq!((silver.id, silver.revision), (row.id, row.revision + 1));
    let tier = silver.facts.labels.get("tier").map(String::as_str);
    assert_eq!(
        (tier, engine_id(&silver)),
        (Some("silver"), Some("engine-1"))
    );
    assert_eq!(built_with(&door, &silver).as_deref(), Some("engine-1"));

    let mut stated = tiered(spec(URL), "silver");
    stated
        .labels
        .insert(LABEL.to_owned(), "engine-2".to_owned());
    upsert(stated).expect("in place");
    let another = door.objects.read_row_under(URL).expect("the row");
    assert_eq!(engine_id(&another), Some("engine-2"));
    assert_eq!(built_with(&door, &another).as_deref(), Some("engine-2"));
}

/// A `REPLACE` starts the URL's next life whatever its facts, and that life
/// takes its registration's labels whole: the id the old life's row held
/// does not cross.
#[test]
fn a_replacing_call_silent_of_the_engine_id_takes_its_own_labels_whole() {
    let (store, door) = door();
    let gold = |mode| ask(tiered(spec(URL), "gold"), mode);
    door.register(&operator(), under(TERM), &gold(Mode::Upsert))
        .expect("registered");
    let row = engine_reports(&store, &door, URL, "engine-1", TERM);

    let told = door
        .register(&operator(), under(TERM), &gold(Mode::Replace))
        .expect("replaced");
    assert!(matches!(told.event, Some(Event::Replaced(_))), "{told:?}");
    let next = door
        .objects
        .read_row_under(URL)
        .expect("the next life's row");
    assert_ne!(next.id, row.id);
    assert_eq!(engine_id(&next), None);
    assert_eq!(built_with(&door, &next), None);
}

/// A registration call of several ranks, stated again and silent of the
/// engine's id, keeps each rank's own: every rank answers unmoved and no
/// row is written. One that changes another label writes each rank in
/// place, and each keeps the id its own probe wrote.
#[test]
fn a_registration_call_of_several_ranks_silent_of_the_engine_id_keeps_each_ranks() {
    use proto::rank_row::Made;
    let (store, door) = door();
    let upsert = |tier| {
        let ranks = tiered(wide(URL, 2), tier);
        door.register(&operator(), under(TERM), &ask(ranks, Mode::Upsert))
    };
    upsert("gold").expect("registered");
    let keys = [format!("{URL}@0"), format!("{URL}@1")];
    let ids = ["engine-a", "engine-b"];
    let rows: Vec<WorkerRow> = keys
        .iter()
        .zip(ids)
        .map(|(key, id)| engine_reports(&store, &door, key, id, TERM))
        .collect();

    let epoch = store.epoch();
    let again = upsert("gold").expect("the same registration");
    for (made, row) in made_of(&again).iter().zip(&rows) {
        let unmoved = Made::Relabelled(super::super::worker_wire::row(row));
        assert_eq!(*made, unmoved);
    }
    assert_eq!(store.epoch(), epoch, "the store tells no event");

    upsert("silver").expect("in place");
    for ((key, id), row) in keys.iter().zip(ids).zip(&rows) {
        let silver = door
            .objects
            .told_row_under(&store, key)
            .expect("the rank's row");
        assert_eq!((silver.id, silver.revision), (row.id, row.revision + 1));
        assert_eq!(engine_id(&silver), Some(id));
        assert_eq!(built_with(&door, &silver).as_deref(), Some(id));
    }
}

/// An add that lost its lead behind its first rank is the same add at the
/// next leader's door, where a probe wrote the engine's id onto the rank
/// that stood meanwhile: the add is silent of the id, the rank answers
/// unmoved with it, and the ranks the add left are registered.
#[test]
fn an_add_called_again_over_a_rank_a_probe_wrote_the_engine_id_onto_lays_the_rest() {
    use proto::rank_row::Made;
    let (store, door) = ranks::led_again_behind_a_lost_add();
    let first = engine_reports(&store, &door, &format!("{URL}@0"), "engine-a", TERM + 2);
    let epoch = store.epoch();

    let told = door
        .register(&operator(), under(TERM + 2), &ask(wide(URL, 3), Mode::Add))
        .expect("the same add");
    let made = made_of(&told);
    assert!(
        matches!(
            made.as_slice(),
            [Made::Relabelled(stood), Made::Registered(_), Made::Registered(_)]
                if stood.id == first.id.0
        ),
        "{made:?}"
    );
    assert_eq!(
        door.objects
            .told_row_under(&store, &format!("{URL}@0"))
            .as_ref(),
        Some(&first)
    );
    assert_eq!(
        (store.epoch(), door.objects.all_rows(&store).1.len()),
        (epoch + 2, 3)
    );
}
