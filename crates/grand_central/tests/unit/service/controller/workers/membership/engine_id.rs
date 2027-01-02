//! Within a row's life, an omitted KV transfer ID preserves that rank's last ID if it fits the
//! registration bounds, before facts are compared. An explicit label wins; `REPLACE` starts a new
//! life.

use super::*;

const LABEL: &str = "kv_engine_id";

fn tiered(spec: proto::WorkerSpec, tier: &str) -> proto::WorkerSpec {
    proto::WorkerSpec {
        labels: [("tier".to_owned(), tier.to_owned())].into(),
        ..spec
    }
}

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

fn engine_id(row: &WorkerRow) -> Option<&str> {
    row.facts.labels.get(LABEL).map(String::as_str)
}

fn built_with(door: &MembershipCalls, row: &WorkerRow) -> Option<String> {
    let held = door.objects.object(row.id).expect("the row's object");
    let worker = door.objects.registry().get(&held).expect("it stands");
    worker.metadata().spec.kv_engine_id.clone()
}

#[test]
fn nixl_push_upsert_rechecks_a_changed_grpc_transfer_width() {
    let (store, door) = door();
    let register = |tp: &str| {
        let mut spec = spec(URL);
        spec.role = proto::Role::Decode as i32;
        spec.runtime = "vllm".to_owned();
        for (key, value) in [
            ("kv_connector", "NixlPushConnector"),
            ("kv_role", "kv_consumer"),
            ("nixl_side_channel_host", "d"),
            ("nixl_side_channel_port", "5600"),
            ("nixl_tp_size", tp),
            ("nixl_pp_size", "1"),
        ] {
            spec.labels.insert(key.to_owned(), value.to_owned());
        }
        let event = door
            .register(&operator(), under(TERM), &ask(spec, Mode::Upsert))
            .expect("registered");
        row_of(&event)
    };
    register("8");
    let row = engine_reports(&store, &door, URL, "engine-1", TERM);
    let published = moved_alone(&door, row.id, ObjectStatus::Ready)(&store);
    assert_eq!(
        published.moved(),
        Some((WorkerStatus::Pending, WorkerStatus::Ready))
    );
    let same = register("8");
    assert_eq!(same.id, row.id.0);
    assert_eq!(same.labels[LABEL], "engine-1");
    assert_eq!(same.status, proto::WorkerStatus::Ready as i32);

    let changed = register("1");
    assert_ne!(changed.id, row.id.0);
    assert!(!changed.labels.contains_key(LABEL));
    assert_eq!(changed.status, proto::WorkerStatus::Pending as i32);
}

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

/// A probe can add the ID between attempts without conflicting with this retry that omits it.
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
