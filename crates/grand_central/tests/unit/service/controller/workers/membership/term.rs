//! For control and replica writes here, the store must still lead the term that admitted
//! the call. The holder's public connect and drain methods serve hosts without a term.

use super::*;

/// A lock wait can outlast the term. The drain must report lost leadership as distinct from
/// a revision conflict.
#[test]
fn a_drain_whose_call_lost_its_term_writes_nothing_and_is_refused_as_not_leading() {
    let (store, door) = door();
    let row = row_of(
        &door
            .register(&operator(), under(TERM), &ask(spec(URL), Mode::Add))
            .expect("registered"),
    );
    let id = WorkerId(row.id);
    let drain = proto::DeregisterWorkerRequest {
        worker_id: row.id,
        revision: row.revision,
        drain: true,
    };
    let lost = || {
        MemoryStore::set_term(store.as_ref(), TERM + 1);
        Ok(TERM)
    };
    let epoch = store.epoch();
    let refused = door
        .deregister(&operator(), lost, &drain)
        .expect_err("the term ended ahead of the write");
    assert_eq!(
        (refused.code(), refused.message()),
        (Code::Unavailable, super::super::LEADS_NO_TERM)
    );
    let status = |row: Option<WorkerRow>| row.map(|row| row.status);
    let pending = Some(WorkerStatus::Pending);
    assert_eq!(
        (
            status(door.objects.told_row(&store, id)),
            status(door.row(id))
        ),
        (pending, pending)
    );
    assert_eq!(store.epoch(), epoch);
    door.deregister(&operator(), under(TERM + 1), &drain)
        .expect("draining");
    assert_eq!(
        status(door.objects.told_row(&store, id)),
        Some(WorkerStatus::Draining)
    );
}

/// The term can end between registration and the connect signal, even for a waiting caller.
#[test]
fn a_connect_signal_whose_call_lost_its_term_leaves_the_row_pending() {
    let waits = proto::RegisterWorkerRequest {
        wait_ready: true,
        ..ask(unchecked(URL), Mode::Add)
    };
    let (store, door, told) = lost_its_lead_at(0, &waits);
    let row = row_of(&told.expect("registered"));
    assert_eq!(row.status, proto::WorkerStatus::Pending as i32);
    let id = WorkerId(row.id);
    let status = |row: Option<WorkerRow>| row.map(|row| row.status);
    let pending = Some(WorkerStatus::Pending);
    assert_eq!(
        (
            status(door.objects.told_row(&store, id)),
            status(door.row(id))
        ),
        (pending, pending)
    );
    assert_eq!(store.epoch(), 1, "the registration's write alone");
    // An equal retry can return the existing row even if its own term prevents the signal.
    MemoryStore::set_term(store.as_ref(), TERM + 2);
    let again = proto::RegisterWorkerRequest {
        wait_ready: true,
        ..ask(unchecked(URL), Mode::Upsert)
    };
    let ended = door
        .register(&operator(), under(TERM), &again)
        .expect("unmoved");
    assert_eq!(row_of(&ended), row);
    assert_eq!(
        (status(door.objects.told_row(&store, id)), store.epoch()),
        (pending, 1)
    );
    // Under the current term the retry can change status without rewriting the row.
    let told = door
        .register(&operator(), under(TERM + 2), &again)
        .expect("unmoved");
    assert!(matches!(told.event, Some(Event::Relabelled(_))), "{told:?}");
    let ready = row_of(&told);
    assert_eq!(
        (ready.id, ready.revision, ready.status),
        (row.id, row.revision, proto::WorkerStatus::Ready as i32)
    );
    let stored = door.objects.told_row(&store, id).expect("the row");
    assert_eq!(
        (stored.status, stored.revision),
        (WorkerStatus::Ready, row.revision)
    );
    assert_eq!(status(door.row(id)), Some(WorkerStatus::Ready));
    assert_eq!(
        (store.epoch(), door.objects.all_rows(&store).1.len()),
        (2, 1),
        "the status alone"
    );
    let once_more = door
        .register(&operator(), under(TERM + 2), &again)
        .expect("unmoved");
    assert_eq!((row_of(&once_more), store.epoch()), (ready, 2));
}

/// This single-row upsert relies on the term check at the in-place write, with no precheck.
#[test]
fn a_change_in_place_whose_call_lost_its_term_writes_nothing() {
    let (store, door, _) = lost_its_lead_at(0, &ask(unchecked(URL), Mode::Add));
    MemoryStore::set_term(store.as_ref(), TERM + 2);
    let stood = door.objects.read_row_under(URL).expect("the row");
    let relabelled = || {
        let labelled = proto::WorkerSpec {
            labels: [("tier".to_owned(), "gold".to_owned())].into(),
            ..unchecked(URL)
        };
        ask(labelled, Mode::Upsert)
    };
    let refused = door
        .register(&operator(), under(TERM), &relabelled())
        .expect_err("the term ended ahead of the write");
    assert_eq!(
        (refused.code(), refused.message()),
        (Code::Unavailable, super::super::LEADS_NO_TERM)
    );
    assert_eq!(door.objects.read_row(stood.id).as_ref(), Some(&stood));
    door.register(&operator(), under(TERM + 2), &relabelled())
        .expect("in place");
    let ready = door.objects.told_row(&store, stood.id).expect("the row");
    assert_eq!(
        (ready.status, ready.revision, ready.facts.labels.len()),
        (WorkerStatus::Ready, stood.revision + 1, 1)
    );
}

#[test]
fn a_replicas_own_drain_whose_term_ended_is_refused_as_not_leading() {
    let (store, door) = door();
    let door = Arc::new(door);
    let maker = found("pods/a");
    ReplicaMembershipWriter::new(Arc::clone(&door), operator(), under(TERM))
        .found_one(&maker, URL, &|_| found_facts())
        .expect("registered");
    let row = door
        .objects
        .read_row_under(URL)
        .expect("the registered row");
    let (seen, epoch) = (standing(&row), store.epoch());
    let taken = Arc::clone(&store);
    let hosted = ReplicaMembershipWriter::new(door, operator(), move || {
        MemoryStore::set_term(taken.as_ref(), TERM + 1);
        Ok(TERM)
    });
    assert_eq!(
        hosted.drained(Remover::Registrant(&maker), URL, seen),
        Err(MembershipWriteRefused::NotLeading(
            super::super::LEADS_NO_TERM.to_owned()
        ))
    );
    assert_eq!(
        (hosted.door.objects.read_row_under(URL), store.epoch()),
        (Some(row), epoch)
    );
}

#[test]
fn the_holders_public_connect_signal_and_drain_write_under_no_term() {
    let (store, door) = door();
    let row = row_of(
        &door
            .register(&operator(), under(TERM), &ask(spec(URL), Mode::Add))
            .expect("registered"),
    );
    let (id, revision) = (WorkerId(row.id), row.revision);
    MemoryStore::set_term(store.as_ref(), TERM + 1);
    let status = || door.objects.told_row(&store, id).map(|row| row.status);
    door.connect_row(id, revision, TERM);
    assert!(!door.drain_row(id, revision, TERM));
    assert_eq!(status(), Some(WorkerStatus::Pending));
    door.objects.connect_row(&store, id, revision);
    assert_eq!(status(), Some(WorkerStatus::Ready));
    assert!(door.objects.drain_row(&store, id, revision));
    assert_eq!(status(), Some(WorkerStatus::Draining));
}
