use std::{
    cell::Cell,
    rc::Rc,
    sync::{mpsc, Arc},
    thread,
    time::{Duration, Instant},
};

use smg_worker::{
    identity::{basic::Worker, builder::BasicWorkerBuilder},
    kv_events::port::BatchOutcome,
    load::inflight::WorkerLoadGuard,
    registry::{event::WorkerEvent, WorkerRegistry},
    worker::WorkerStatus as ObjectStatus,
};

use super::{
    super::{
        tests::stored_chain,
        write::tests::{a_removal_unwinds, facts, on_let_go, refresh, Replica, A, B},
    },
    *,
};
use crate::{
    engine::view::Role,
    store::{Signals, WorkerFacts, WorkerStatus},
    worker_host::{KvTables, Members},
};

/// One of the two entries that lay a cut whole.
type Lay = fn(&Objects<Members>, &MemoryStore, StoreCheckpoint) -> bool;

/// The two entries that lay a cut whole, each with its name.
const LAYS: [(&str, Lay); 2] = [
    ("a restore", |objects, store, cut| {
        objects.restore_from(store, cut)
    }),
    ("a watch's snapshot", |objects, store, cut| {
        objects.watch_from(store, cut)
    }),
];

/// The place of an event in a leader's log. The journal of these cases
/// keeps no place: the store's epoch alone says where an event fits.
fn at(seq: u64) -> Position {
    Position { seq, term: 1 }
}

/// The leader's last membership write as its stream tells it: the
/// change and the row it left. A status write is another word
/// ([`told_status`]).
fn told(leader: &Replica) -> (MembershipChange, Option<WorkerRow>) {
    let (change, row, _) = leader.last();
    (change, row)
}

/// The leader's last status write as its stream tells it: an event that
/// names the row and holds none.
fn told_status(leader: &Replica) -> MembershipChange {
    let told = leader.statuses();
    let &(id, from, to, _) = told.last().expect("a status write was told");
    MembershipChange::StatusChanged { id, from, to }
}

/// Hand `standby`'s holder one event, at the epoch `ahead` of the
/// standby's own: the next one is one ahead. The holder's answer.
fn hand(standby: &Replica, ahead: u64, change: MembershipChange, row: Option<WorkerRow>) -> bool {
    let epoch = standby.store.epoch() + ahead;
    let (store, objects) = (&standby.store, &standby.objects);
    objects.follow_at(store, at(epoch), epoch, change, row)
}

/// Hand `standby`'s holder the leader's last membership write as its
/// next event.
fn follow(standby: &Replica, leader: &Replica) {
    let (change, row) = told(leader);
    hand(standby, 1, change, row);
}

/// Each event a leader tells is laid as it comes: the object stands
/// when the event's write returns, and the standby's
/// journal, its table and the object state one row, the leader's. A row
/// changed in place keeps its object's id in the registry. So does a
/// key's next life, which is laid in its old life's place, and a removal
/// takes the object out.
#[test]
fn a_told_change_leaves_its_object_standing_and_one_row_in_three_places() {
    let (leader, standby) = (Replica::new(), Replica::new());
    // A new key.
    leader.upsert(facts(1, "gold"));
    follow(&standby, &leader);
    assert_eq!(standby.one_row(A), leader.one_row(A));
    let object = standby.object(A);
    // The row's own incarnation: in place, under the object's id.
    leader.upsert(facts(1, "iron"));
    follow(&standby, &leader);
    assert_eq!(standby.one_row(A), leader.one_row(A));
    assert_eq!(standby.object(A), object, "in place");
    // The key's next life: in its old life's place, under the object's id.
    leader.upsert(facts(2, "iron"));
    follow(&standby, &leader);
    assert_eq!(standby.one_row(A), leader.one_row(A));
    assert_eq!(standby.object(A), object, "a next life, in its place");
    assert_eq!(standby.objects.len(), 1);
    // A removal: the object leaves with its row.
    let row = leader.one_row(A);
    let removed = leader.objects.remove(&leader.store, row.id, row.revision);
    assert_eq!(removed, Some(MembershipChange::Removed { id: row.id }));
    follow(&standby, &leader);
    assert_eq!(standby.objects.read_row_under(A), None);
    assert_eq!(standby.object(A), None);
    assert!(standby.objects.is_empty());
}

/// A write call asks no term, so a host that does not lead must not
/// call one. Where it does, the write lands in its own store alone: its
/// leader's next event no longer fits that store and lays nothing, and
/// the leader's snapshot takes the write back.
#[test]
fn a_standbys_own_write_is_lost_at_its_leaders_next_snapshot() {
    let (leader, standby) = (Replica::new(), Replica::new());
    leader.upsert(facts(1, "gold"));
    follow(&standby, &leader);
    // The standby's own write, which no leader told.
    let own = WorkerFacts {
        key: B.to_owned(),
        engine: B.to_owned(),
        ..facts(1, "iron")
    };
    assert!(standby.upsert(own).is_some());
    assert!(standby.object(B).is_some());
    // The leader's next event comes at the leader's epoch.
    leader.upsert(facts(1, "iron"));
    let (change, row) = told(&leader);
    let epoch = leader.store.epoch();
    let (store, objects) = (&standby.store, &standby.objects);
    assert!(!objects.follow_at(store, at(epoch), epoch, change, row));
    let stale = objects.told_row_under(store, A).expect("the row stands");
    assert_eq!(stale.revision, 1, "nothing of the event is laid");
    // The applier starts again from the leader's snapshot.
    assert!(objects.restore_from(store, leader.objects.checkpoint(&leader.store)));
    assert_eq!(standby.object(B), None, "the standby's own write is gone");
    assert_eq!(objects.read_row_under(B), None);
    let object = standby.object(A).expect("the leader's row has its object");
    assert_eq!(
        objects.row_of(&object),
        leader.objects.told_row_under(&leader.store, A)
    );
    assert_eq!(objects.len(), 1);
}

/// The locks in their order. Behind the store's write of an event and
/// ahead of the put, the holder's turn is held, the store's membership
/// lock is free and its table holds the member, and the registry does not
/// list the row's object yet. Behind the event the turn is free. A
/// removal is told to the store first too: behind the store's write the
/// turn is held, the table holds the member no more, and the registry lists
/// the row's object still. The object leaves behind that write.
#[test]
fn the_holders_turn_is_held_over_the_stores_write_and_no_lock_of_the_store_over_the_put() {
    let (leader, standby) = (Replica::new(), Rc::new(Replica::new()));
    // What stands where the store's write of the next event lets its
    // locks go: the turn, the table's row and the row's object.
    let behind_the_write = || {
        let seen = Rc::new(Cell::new(None));
        let (within, read) = (Rc::clone(&standby), Rc::clone(&seen));
        on_let_go(move || {
            let turn = within.objects.turn.is_locked();
            let table = !within.store.members().is_empty();
            read.set(Some((turn, table, within.object(A).is_some())));
        });
        seen
    };
    leader.upsert(facts(1, "gold"));
    let seen = behind_the_write();
    follow(&standby, &leader);
    assert_eq!(seen.get(), Some((true, true, false)));
    assert!(standby.object(A).is_some(), "put behind the store's write");
    assert!(!standby.objects.turn.is_locked(), "the turn is let go");
    let row = leader.one_row(A);
    let removed = leader.objects.remove(&leader.store, row.id, row.revision);
    assert_eq!(removed, Some(MembershipChange::Removed { id: row.id }));
    let seen = behind_the_write();
    follow(&standby, &leader);
    assert_eq!(seen.get(), Some((true, false, true)));
    assert!(standby.object(A).is_none(), "out behind the store's write");
    assert!(!standby.objects.turn.is_locked(), "the turn is let go");
}

/// A holder that follows counts each write that takes a row out, from
/// ahead of the store's write to its object's end ([`Objects::leaving`]):
/// a told removal, a told next life, and a cut laid whole, by a restore
/// and by a watch's snapshot. A told registration and a row told in place
/// are not counted. Behind each the count is let go.
#[test]
fn a_followed_write_that_takes_a_row_out_is_counted_until_its_objects_end() {
    let (leader, standby) = (Replica::new(), Rc::new(Replica::new()));
    // Whether the standby's holder counts `write` where the store's
    // write of it has let its locks go.
    let counted = |write: &dyn Fn()| {
        let seen = Rc::new(Cell::new(None));
        let (within, read) = (Rc::clone(&standby), Rc::clone(&seen));
        on_let_go(move || read.set(Some(within.objects.leaving())));
        write();
        assert!(!standby.objects.leaving(), "let go behind the write");
        seen.get().expect("the store's write let its locks go")
    };
    let told = |incarnation, tier| {
        leader.upsert(facts(incarnation, tier));
        counted(&|| follow(&standby, &leader))
    };
    assert!(!told(1, "gold"), "a registration");
    assert!(!told(1, "iron"), "a row told in place");
    assert!(told(2, "iron"), "a key's next life");
    let row = leader.one_row(A);
    let removed = leader.objects.remove(&leader.store, row.id, row.revision);
    assert_eq!(removed, Some(MembershipChange::Removed { id: row.id }));
    assert!(counted(&|| follow(&standby, &leader)), "a removal");
    for (name, lay) in LAYS {
        let cut = leader.objects.checkpoint(&leader.store);
        let laid = || assert!(lay(&standby.objects, &standby.store, cut.clone()));
        assert!(counted(&laid), "{name}");
    }
}

/// A cut laid whole takes the holder's turn ahead of the store's write,
/// by a restore and by a watch's snapshot. While another holds the turn
/// the call waits there, and no object stands for its row. Behind the
/// turn the cut is laid, and its row has its object.
#[test]
fn a_cut_laid_whole_waits_for_the_holders_turn() {
    for (name, lay) in LAYS {
        let (leader, standby) = (Replica::new(), Replica::new());
        leader.upsert(facts(1, "gold"));
        let cut = leader.objects.checkpoint(&leader.store);
        let (store, objects) = (&standby.store, &standby.objects);
        let (laid, done) = mpsc::channel();
        let turn = objects.turn.lock();
        thread::scope(|scope| {
            let call = scope.spawn(move || {
                let took = lay(objects, store, cut);
                let _ = laid.send(());
                took
            });
            assert_eq!(
                done.recv_timeout(Duration::from_millis(200)),
                Err(mpsc::RecvTimeoutError::Timeout),
                "{name}"
            );
            assert!(standby.object(A).is_none(), "{name}: the cut waits");
            drop(turn);
            assert!(call.join().expect("the call ends"), "{name}");
        });
        assert!(standby.object(A).is_some(), "{name}: its row's object");
    }
}

/// A watch's snapshot tells a row's age too. A row whose object stands
/// keeps the instant it was admitted at, as it stood and with facts
/// changed under its id. The row read back from the object states the
/// first instant, by its entry and by a door's read. A restore keeps
/// none: its row takes the cut's.
#[test]
fn a_watch_snapshots_row_keeps_the_instant_its_object_holds() {
    let (told, watching) = (Replica::new(), Replica::new());
    told.upsert(facts(1, "gold"));
    let (store, objects) = (&watching.store, &watching.objects);
    assert!(objects.watch_from(store, told.objects.checkpoint(&told.store)));
    let admitted = objects.read_row_under(A).expect("the snapshot's row");
    let admitted = admitted.admitted_at;
    let later = || {
        let mut cut = told.objects.checkpoint(&told.store);
        cut.rows[0].admitted_at += Duration::from_secs(5);
        cut
    };
    let instants = || {
        let object = watching.object(A).expect("the row's object");
        let read = objects.row_of(&object).expect("its row");
        (
            read.admitted_at,
            objects.read_row_under(A).map(|row| row.admitted_at),
        )
    };
    // The row as it stood: its object stays, and its instant.
    assert!(objects.watch_from(store, later()));
    assert_eq!(instants(), (admitted, Some(admitted)));
    // Facts changed under the row's id: a new object in its place.
    told.upsert(facts(1, "iron"));
    assert!(objects.watch_from(store, later()));
    assert_eq!(instants(), (admitted, Some(admitted)));
    let cut = later();
    let stated = cut.rows[0].admitted_at;
    assert!(objects.restore_from(store, cut));
    assert_eq!(instants(), (stated, Some(stated)));
}

/// A watch's snapshot keeps the instant a row's object holds, and not
/// one the store kept. The store is handed a snapshot around the holder
/// that states a later instant: that door keeps the row it lays, so the
/// store's row and the object's entry differ. The holder's next
/// snapshot states the entry's instant on the row read back from the
/// object, and leaves the store no row.
#[test]
fn a_watch_snapshot_keeps_its_objects_instant_where_the_store_kept_another() {
    let (told, watching) = (Replica::new(), Replica::new());
    told.upsert(facts(1, "gold"));
    let (store, objects) = (&watching.store, &watching.objects);
    assert!(objects.watch_from(store, told.objects.checkpoint(&told.store)));
    let admitted = objects.read_row_under(A).expect("the snapshot's row");
    let admitted = admitted.admitted_at;
    let later = |by: u64| {
        let mut cut = told.objects.checkpoint(&told.store);
        cut.rows[0].admitted_at += Duration::from_secs(by);
        cut
    };
    // The store's own door, around the holder.
    assert!(store.watch_from(later(5)));
    let around = store.by_key(A).expect("the row stands").admitted_at;
    assert_ne!(around, admitted, "the store's row moved");
    assert!(objects.watch_from(store, later(9)));
    let object = watching.object(A).expect("the row's object");
    let read = objects.row_of(&object).expect("its row");
    assert_eq!(read.admitted_at, admitted);
    assert_eq!(store.by_key(A), None, "the holder's snapshot keeps no row");
}

/// A watch's snapshot reads the instant a row keeps inside the holder's
/// turn. While another holds the turn the call waits, and the turn's
/// holder states the row's entry at a later instant. Behind the turn
/// the snapshot's row keeps that instant: the one the entry held when
/// the call took the turn.
#[test]
fn a_watch_snapshot_reads_the_instant_it_keeps_inside_the_holders_turn() {
    let (told, watching) = (Replica::new(), Replica::new());
    told.upsert(facts(1, "gold"));
    let (store, objects) = (&watching.store, &watching.objects);
    assert!(objects.watch_from(store, told.objects.checkpoint(&told.store)));
    let mut stated = objects.read_row_under(A).expect("the snapshot's row");
    stated.admitted_at += Duration::from_secs(5);
    let mut cut = told.objects.checkpoint(&told.store);
    cut.rows[0].admitted_at += Duration::from_secs(9);
    let (laid, done) = mpsc::channel();
    let turn = objects.turn.lock();
    thread::scope(|scope| {
        let call = scope.spawn(move || {
            let took = objects.watch_from(store, cut);
            let _ = laid.send(());
            took
        });
        assert_eq!(
            done.recv_timeout(Duration::from_millis(200)),
            Err(mpsc::RecvTimeoutError::Timeout),
            "the call waits for the turn"
        );
        objects.restate(&stated);
        drop(turn);
        assert!(call.join().expect("the call ends"));
    });
    let object = watching.object(A).expect("the row's object");
    let read = objects.row_of(&object).expect("its row");
    assert_eq!(read.admitted_at, stated.admitted_at);
}

/// The wire tells a row's age, so each event's row comes with an
/// instant of its own. A row told in place keeps the instant it was
/// admitted at, by a relabel and by a resize: the table's row and the
/// row read back from the object state the first one.
#[test]
fn a_row_told_in_place_keeps_the_instant_it_was_admitted_at() {
    let (leader, standby) = (Replica::new(), Replica::new());
    leader.upsert(facts(1, "gold"));
    follow(&standby, &leader);
    let admitted = standby.one_row(A).admitted_at;
    let wider = WorkerFacts {
        dp_size: 2,
        ..facts(1, "iron")
    };
    for (revision, stated, resizes) in [(2, facts(1, "iron"), false), (3, wider, true)] {
        leader.upsert(stated);
        let (change, row) = told(&leader);
        let resized = matches!(change, MembershipChange::Resized { .. });
        assert_eq!(resized, resizes, "{change:?}");
        let mut row = row.expect("a row changed in place is told");
        row.admitted_at += Duration::from_secs(5);
        hand(&standby, 1, change, Some(row));
        let row = standby.one_row(A);
        assert_eq!((row.revision, row.admitted_at), (revision, admitted));
    }
}

/// A row told in place states what its leader wrote of a decision's
/// facts: whether the worker takes images, and its demand facts. The
/// standby's holder lays the row again under its object's id, and the
/// list it lends next states both as told.
#[cfg(feature = "in-process")]
#[test]
fn a_row_told_in_place_lends_the_decision_facts_its_leader_wrote() {
    use crate::engine::{DemandFacts, Role};

    let (leader, standby) = (Replica::new(), Replica::new());
    leader.upsert(facts(1, "gold"));
    follow(&standby, &leader);
    let object = standby.object(A);
    let id = standby.one_row(A).id;
    // What the standby's holder lends of the model's one worker: its id,
    // whether it takes images, and the window it states.
    let lends = || {
        let registry = standby.objects.registry();
        let generation = registry
            .model_generation("m")
            .expect("the model's generation");
        let lent = standby.objects.lent(&generation, Role::Single);
        let stated = lent.facts.expect("the holder lends facts");
        assert_eq!(stated.len(), 1);
        (stated[0].id, stated[0].vision, stated[0].demands.window)
    };
    assert_eq!(lends(), (Some(id), true, 0));

    leader.upsert(WorkerFacts {
        vision: false,
        demand_facts: DemandFacts {
            window: 4_096,
            ..DemandFacts::default()
        },
        ..facts(1, "gold")
    });
    follow(&standby, &leader);
    assert_eq!(standby.object(A), object, "in place");
    assert_eq!(lends(), (Some(id), false, 4_096));
}

/// An event the store does not take lays nothing: here one at an epoch
/// that is not the next. The object that stands stays in the registry,
/// and it states the row the table holds.
#[test]
fn an_event_the_store_does_not_take_lays_nothing() {
    let (leader, standby) = (Replica::new(), Replica::new());
    leader.upsert(facts(1, "gold"));
    follow(&standby, &leader);
    let stands = || {
        let id = standby.object(A).expect("the row's object");
        standby.objects.registry().get(&id).expect("it stands")
    };
    let stood = stands();
    leader.upsert(facts(1, "iron"));
    let (change, row) = told(&leader);
    hand(&standby, 2, change, row);
    assert_eq!(standby.store.epoch(), 1, "the store took nothing");
    assert!(Arc::ptr_eq(&stood, &stands()), "the object that stood");
    let object = standby.object(A).expect("the row's object");
    let table = standby
        .objects
        .told_row_under(&standby.store, A)
        .expect("the row stands");
    assert_eq!(table.facts, facts(1, "gold"));
    assert_eq!(standby.objects.row_of(&object), Some(table));
}

/// What a refused removal leaves as it stood, read now: the object of the
/// row under [`A`], the id it stands under in the registry, and each
/// event the registry tells from here on. The answer holds them to what
/// stands when it is called: the same object under the same id, and no
/// event told.
fn object_kept(replica: &Replica) -> impl FnOnce() + '_ {
    use tokio::sync::broadcast::error::TryRecvError;

    let registry = replica.objects.registry();
    let under = replica.object(A).expect("the row's object");
    let object = registry.get(&under).expect("it stands");
    let mut events = registry.subscribe_events();
    move || {
        assert_eq!(replica.object(A).as_ref(), Some(&under));
        let stands = registry.get(&under).expect("the object stands still");
        assert!(Arc::ptr_eq(&stands, &object), "the object that stood");
        let quiet = matches!(events.try_recv(), Err(TryRecvError::Empty));
        assert!(quiet, "the registry told an event");
    }
}

/// A removal the store does not take leaves its object as it stood: the
/// same object stands under the same id, the registry tells no event,
/// and the object states the row it stated.
#[test]
fn a_removal_the_store_does_not_take_leaves_its_object_as_it_stood() {
    let (leader, standby) = (Replica::new(), Replica::new());
    leader.upsert(facts(1, "gold"));
    follow(&standby, &leader);
    let row = standby.one_row(A);
    let kept = object_kept(&standby);
    let removal = MembershipChange::Removed { id: row.id };
    assert!(!hand(&standby, 2, removal, None), "out of place");
    kept();
    let object = standby
        .object(A)
        .expect("the row that stands has an object");
    assert_eq!(standby.objects.row_of(&object), Some(row));
}

/// A removal the store does not take reads no row of the store. The
/// standby's store is handed a patch of the row around the holder, by
/// the entry that takes the row before, so the member stands a revision
/// past its object. A removal out of place leaves the object as it
/// stood: it states the row it stated.
#[test]
fn a_removal_the_store_does_not_take_reads_no_row_of_the_store() {
    let (leader, standby) = (Replica::new(), Replica::new());
    leader.upsert(facts(1, "gold"));
    follow(&standby, &leader);
    let row = standby.one_row(A);
    let (mut around, mut before) = (row.clone(), row.clone());
    around.facts = facts(1, "iron");
    around.revision += 1;
    let epoch = standby.store.epoch() + 1;
    let patch = MembershipChange::Relabelled { id: row.id };
    let store = &standby.store;
    store.follow_handed(at(epoch), epoch, patch, Some(around), Some(&mut before));
    let moved = store.told_status(row.id, row.revision + 1);
    assert!(moved.is_some(), "the member moved a revision on");
    let kept = object_kept(&standby);
    let removal = MembershipChange::Removed { id: row.id };
    assert!(!hand(&standby, 2, removal, None), "out of place");
    kept();
    let object = standby
        .object(A)
        .expect("the row that stands has an object");
    assert_eq!(standby.objects.row_of(&object), Some(row));
}

/// A followed removal whose journal unwinds, behind the row's leave and
/// ahead of it: the second of two rows, whose object ends where the row
/// left, and stands where it did not ([`a_removal_unwinds`]).
#[test]
fn a_followed_removal_whose_journal_unwinds_ends_its_object_where_the_row_left() {
    for behind in [true, false] {
        let (leader, standby) = (Replica::new(), Replica::new());
        for key in [A, B] {
            leader.upsert(WorkerFacts {
                key: key.to_owned(),
                engine: key.to_owned(),
                ..facts(1, "gold")
            });
            follow(&standby, &leader);
        }
        a_removal_unwinds(&standby, B, behind, &|row| {
            let removal = MembershipChange::Removed { id: row.id };
            hand(&standby, 1, removal, None);
        });
    }
}

/// The holder answers whether the store took an event, by each kind: a
/// row, a status and a removal answer yes at the next epoch, and no at
/// the epoch the store holds already, where nothing fits. A status has
/// two tests of its own door: one past the next epoch answers no, and
/// so does one at the next epoch that names a status its row has left.
#[test]
fn a_told_change_answers_whether_the_store_took_it() {
    let (leader, standby) = (Replica::new(), Replica::new());
    leader.upsert(facts(1, "gold"));
    let (change, row) = told(&leader);
    assert!(hand(&standby, 1, change, row.clone()), "a row");
    assert!(!hand(&standby, 0, change, row), "a row told again");
    let id = standby
        .objects
        .read_row_under(A)
        .expect("the row stands")
        .id;
    let (from, to) = (WorkerStatus::Pending, WorkerStatus::Ready);
    let status = MembershipChange::StatusChanged { id, from, to };
    assert!(!hand(&standby, 2, status, None), "a status out of place");
    assert!(hand(&standby, 1, status, None), "a status");
    assert!(!hand(&standby, 1, status, None), "a status its row left");
    assert!(!hand(&standby, 0, status, None), "a status told again");
    let removal = MembershipChange::Removed { id };
    assert!(!hand(&standby, 0, removal, None), "a removal out of place");
    assert!(
        standby.object(A).is_some(),
        "the row stands, and its object"
    );
    assert!(hand(&standby, 1, removal, None), "a removal");
    assert!(standby.objects.is_empty());
}

/// A status the leader tells is laid on the object in the event's own
/// turn.
#[test]
fn a_told_status_is_on_the_object_when_the_event_returns() {
    let (leader, standby) = (Replica::new(), Replica::new());
    leader.upsert(facts(1, "gold"));
    follow(&standby, &leader);
    let id = standby.one_row(A).id;
    let (from, to) = (WorkerStatus::Pending, WorkerStatus::Ready);
    hand(
        &standby,
        1,
        MembershipChange::StatusChanged { id, from, to },
        None,
    );
    let table = standby
        .objects
        .told_row_under(&standby.store, A)
        .expect("the row stands");
    assert_eq!(table.status, WorkerStatus::Ready);
    let object = standby.object(A).expect("the row's object");
    assert_eq!(standby.objects.row_of(&object), Some(table));
}

/// A standby's own journal is told an applied status with the models its
/// row serves, and with no row. A row told again with other models tells
/// its next status with the new ones, and the status told before it
/// stands as it was told. The standby's journal names what its leader's
/// names. The object's models and the table's are equal here: the case
/// that stops a debug build holds which of the two is handed.
#[test]
fn a_told_status_is_journaled_with_the_models_its_object_serves() {
    let (leader, standby) = (Replica::new(), Replica::new());
    let id = leader.upsert(facts(1, "gold")).expect("registered").id();
    follow(&standby, &leader);
    // The leader's row connects, and its stream tells the status.
    leader.objects.connect_row(&leader.store, id, 1);
    assert!(hand(&standby, 1, told_status(&leader), None), "a status");
    let (pending, ready) = (WorkerStatus::Pending, WorkerStatus::Ready);
    let served: Arc<[String]> = facts(1, "gold").models.into();
    let first = (id, pending, ready, served);
    assert_eq!(standby.statuses(), std::slice::from_ref(&first));
    // The leader's row changes its models in place: the standby's object
    // serves the new ones.
    let narrower = WorkerFacts {
        models: vec!["m".to_owned()],
        ..facts(1, "gold")
    };
    leader.upsert(narrower);
    follow(&standby, &leader);
    assert!(leader.objects.drain_row(&leader.store, id, 2), "it drains");
    assert!(hand(&standby, 1, told_status(&leader), None), "the next");
    let second = (id, ready, WorkerStatus::Draining, ["m".to_owned()].into());
    assert_eq!(standby.statuses(), [first, second]);
    assert_eq!(standby.one_row(A).status, WorkerStatus::Draining);
    assert_eq!(standby.statuses(), leader.statuses(), "its leader's words");
}

/// The list a holder hands with a status the store follows is the very
/// list the journal is told: the entry shares it.
#[test]
fn a_followed_status_tells_the_journal_the_very_list_its_holder_handed() {
    let (leader, standby) = (Replica::new(), Replica::new());
    leader.upsert(facts(1, "gold"));
    follow(&standby, &leader);
    let id = standby.one_row(A).id;
    let handed: Arc<[String]> = facts(1, "gold").models.into();
    let (from, to) = (WorkerStatus::Pending, WorkerStatus::Ready);
    let epoch = standby.store.epoch() + 1;
    let list = Some(Arc::clone(&handed));
    let landed = standby
        .store
        .status_followed(at(epoch), epoch, id, from, to, list);
    assert!(landed, "the store took the status");
    let statuses = standby.statuses();
    let [(.., models)] = statuses.as_slice() else {
        panic!("one status was told: {statuses:?}");
    };
    assert!(Arc::ptr_eq(models, &handed), "the handed list itself");
}

/// A row with no object has the table's models told with its status: a
/// row the store took around the holder, with no object laid for it.
#[test]
fn a_told_status_of_a_row_with_no_object_names_the_tables_models() {
    let (leader, standby) = (Replica::new(), Replica::new());
    leader.upsert(facts(1, "gold"));
    let (change, row) = told(&leader);
    let epoch = standby.store.epoch() + 1;
    standby.store.follow(at(epoch), epoch, change, row);
    assert!(standby.object(A).is_none(), "no object stands");
    let id = standby.store.by_key(A).expect("the row stands").id;
    let (from, to) = (WorkerStatus::Pending, WorkerStatus::Ready);
    let status = MembershipChange::StatusChanged { id, from, to };
    assert!(hand(&standby, 1, status, None), "a status");
    let served: Arc<[String]> = facts(1, "gold").models.into();
    assert_eq!(standby.statuses(), [(id, from, to, served)]);
}

/// A status handed to the store's public door with a row fits no table:
/// the store writes nothing and tells its journal nothing, as before the
/// status had a door of its own.
#[test]
fn a_status_handed_with_a_row_fits_no_table() {
    let (leader, standby) = (Replica::new(), Replica::new());
    leader.upsert(facts(1, "gold"));
    follow(&standby, &leader);
    let row = standby
        .objects
        .told_row_under(&standby.store, A)
        .expect("the row stands");
    let (id, from, to) = (row.id, WorkerStatus::Pending, WorkerStatus::Ready);
    let status = MembershipChange::StatusChanged { id, from, to };
    let epoch = standby.store.epoch() + 1;
    standby.store.follow(at(epoch), epoch, status, Some(row));
    assert_eq!(standby.store.epoch() + 1, epoch, "no write landed");
    let table = standby
        .objects
        .told_row_under(&standby.store, A)
        .map(|row| row.status);
    assert_eq!(table, Some(from), "the status stands");
    assert!(standby.statuses().is_empty(), "no status is told");
}

/// A gateway's watcher's store tells no entry: it is handed no list with
/// a told status. A status told behind a refresh of the worker's models
/// is taken.
#[test]
fn a_host_that_tells_no_entry_takes_a_told_status_behind_a_refresh() {
    let (leader, watcher) = (Replica::new(), Replica::untold());
    leader.upsert(facts(1, "gold"));
    follow(&watcher, &leader);
    refresh(&watcher);
    let id = watcher
        .objects
        .read_row_under(A)
        .expect("the row stands")
        .id;
    let (from, to) = (WorkerStatus::Pending, WorkerStatus::Ready);
    let status = MembershipChange::StatusChanged { id, from, to };
    assert!(hand(&watcher, 1, status, None), "a status");
    let table = watcher.store.told().status(id);
    assert_eq!(table, Some(WorkerStatus::Ready));
}

/// A tell the store takes no word of leaves the object at the status
/// its row holds. A probe's move ahead of a tell whose term ended is
/// taken back to the row's status. Where the standby's applier laid a
/// status its new leader told since the move, the object keeps the
/// leader's word: the status the probe saw it leave is not put back.
#[test]
fn a_refused_tell_leaves_the_object_at_the_status_its_row_holds() {
    let replica = Replica::new();
    replica.upsert(facts(1, "gold"));
    let row = replica.one_row(A).id;
    let id = replica.object(A).expect("the row's object");
    let registry = replica.objects.registry();
    let revision = registry.get(&id).expect("it stands").revision();
    let statuses = || {
        let object = registry.get(&id).expect("it stands").status();
        let table = replica
            .objects
            .told_row_under(&replica.store, A)
            .expect("the row stands");
        (object, table.status)
    };
    // The registry's state machine moves the object ahead of a tell,
    // and the tell's term ended: the store takes no word.
    let moved = (ObjectStatus::Pending, ObjectStatus::Ready);
    let moves = || {
        let ready = |_: &Arc<dyn Worker>| ((), Some(moved.1));
        registry.apply_if_revision(&id, revision, ready);
    };
    let refused = || {
        let (store, objects) = (&replica.store, &replica.objects);
        objects
            .tell_status(store, &id, revision, moved, &|| false)
            .stands()
    };
    moves();
    assert_eq!(refused(), None);
    assert_eq!(statuses(), (ObjectStatus::Pending, WorkerStatus::Pending));
    // The same, with the new leader's word laid between the two.
    moves();
    let (from, to) = (WorkerStatus::Pending, WorkerStatus::Ready);
    let told = MembershipChange::StatusChanged { id: row, from, to };
    assert!(hand(&replica, 1, told, None));
    assert_eq!(refused(), None);
    assert_eq!(statuses(), (ObjectStatus::Ready, WorkerStatus::Ready));
}

/// A tell the store takes between the two holds of a told status. The
/// applier writes the table, and then lays the status on the object
/// under the object's lock. Where the store's lock went, the case writes
/// another status on the object and tells the store, which takes the
/// tell. The applier's lay reads the told status behind that tell, so the
/// later word stands: here the object and the table state the status the
/// case wrote. A status handed in place of the read lays the leader's
/// older word on the object.
#[test]
fn a_tell_between_an_appliers_two_holds_leaves_object_and_table_at_one_status() {
    let (leader, standby) = (Replica::new(), Rc::new(Replica::new()));
    leader.upsert(facts(1, "gold"));
    follow(&standby, &leader);
    let row = standby.one_row(A).id;
    let id = standby.object(A).expect("the row's object");
    // Where the told status's write lets the store's locks go: the case
    // moves the object and tells the store, and the store takes the tell.
    let (within, target) = (Rc::clone(&standby), id.clone());
    on_let_go(move || {
        let registry = within.objects.registry();
        let revision = registry.get(&target).expect("it stands").revision();
        let moved = (ObjectStatus::Pending, ObjectStatus::NotReady);
        let write = |_: &Arc<dyn Worker>| ((), Some(moved.1));
        registry.apply_if_revision(&target, revision, write);
        let (store, objects) = (&within.store, &within.objects);
        let told = objects.tell_status(store, &target, revision, moved, &|| true);
        assert!(told.stands().is_some(), "the store takes the tell");
    });
    let (from, to) = (WorkerStatus::Pending, WorkerStatus::Ready);
    let told = MembershipChange::StatusChanged { id: row, from, to };
    assert!(hand(&standby, 1, told, None), "the leader's status lands");
    let registry = standby.objects.registry();
    let object = registry.get(&id).expect("it stands").status();
    let table = standby
        .objects
        .told_row_under(&standby.store, A)
        .expect("the row stands")
        .status;
    assert_eq!(
        (object, table),
        (ObjectStatus::NotReady, WorkerStatus::NotReady),
        "the later word, on both"
    );
}

/// A status at the epoch the store holds already is out of place, though
/// it names the status its row holds: the door's test of the epoch
/// refuses it. The table, the object and the journal stand as they were.
#[test]
fn a_status_at_the_held_epoch_is_refused_though_it_names_the_status_its_row_holds() {
    let (leader, standby) = (Replica::new(), Replica::new());
    leader.upsert(facts(1, "gold"));
    follow(&standby, &leader);
    let id = standby.one_row(A).id;
    let (from, to) = (WorkerStatus::Pending, WorkerStatus::Ready);
    let status = MembershipChange::StatusChanged { id, from, to };
    assert!(!hand(&standby, 0, status, None), "at the held epoch");
    assert_eq!(standby.one_row(A).status, WorkerStatus::Pending);
    assert_eq!(standby.store.epoch(), 1, "the store took nothing");
    assert!(standby.statuses().is_empty(), "the journal was told none");
}

/// A told row lays its status too. Its object is laid in the standing
/// one's place and takes that one's status, which a probe of a term
/// that ended can have moved ahead of the row's event: the leader's
/// word stands on the object the event leaves.
#[test]
fn a_told_row_lays_the_status_its_leader_holds() {
    let (leader, standby) = (Replica::new(), Replica::new());
    leader.upsert(facts(1, "gold"));
    follow(&standby, &leader);
    let id = standby.object(A).expect("the row's object");
    let registry = standby.objects.registry();
    let revision = registry.get(&id).expect("it stands").revision();
    // The ended term's probe moves the object, and its tell has not run.
    let ready = |_: &Arc<dyn Worker>| ((), Some(ObjectStatus::Ready));
    registry.apply_if_revision(&id, revision, ready);
    // The leader's next word of the row, in place.
    leader.upsert(facts(1, "iron"));
    follow(&standby, &leader);
    let laid = standby.object(A).expect("the row's object");
    let object = registry.get(&laid).expect("it stands");
    assert_eq!(object.status(), ObjectStatus::Pending);
    assert_eq!(standby.one_row(A), leader.one_row(A));
}

/// A told change that takes a row out tells the standby's own log that
/// row in the status the standby's table holds, by a removal and by a
/// key's next life. A probe of a term that ended moved the object ahead
/// of the table: the row read back states the object's status, and the
/// log is told the table's.
#[test]
fn a_row_a_told_change_takes_out_is_told_in_the_status_the_table_holds() {
    for next_life in [false, true] {
        let (leader, standby) = (Replica::new(), Replica::new());
        leader.upsert(facts(1, "gold"));
        follow(&standby, &leader);
        let id = standby.object(A).expect("the row's object");
        let registry = standby.objects.registry();
        let revision = registry.get(&id).expect("it stands").revision();
        let ready = |_: &Arc<dyn Worker>| ((), Some(ObjectStatus::Ready));
        registry.apply_if_revision(&id, revision, ready);
        let stood = standby
            .objects
            .told_row_under(&standby.store, A)
            .expect("the row stands");
        assert_eq!(stood.status, WorkerStatus::Pending, "the table's word");
        let read = standby.objects.row_of(&id).expect("the object's row");
        assert_eq!(read.status, WorkerStatus::Ready, "the object's word");
        if next_life {
            leader.upsert(facts(2, "gold"));
        } else {
            let row = leader.one_row(A);
            leader.objects.remove(&leader.store, row.id, row.revision);
        }
        follow(&standby, &leader);
        let (_, _, left) = standby.last();
        assert_eq!(left, Some(stood), "a next life: {next_life}");
    }
}

/// The row a standby's holder hands before a told change states the
/// models its row stated, as on a leader. Here another writer of the
/// registry set the object's models behind its build: the told removal
/// and the told next life behind it hand the row as it was stated, and
/// the standby's own log is told that row.
#[test]
fn a_told_change_behind_a_refresh_hands_the_row_as_it_was_stated() {
    for next_life in [false, true] {
        let (leader, standby) = (Replica::new(), Replica::new());
        leader.upsert(facts(1, "gold"));
        follow(&standby, &leader);
        refresh(&standby);
        let id = standby.object(A).expect("the row's object");
        let read = standby.objects.row_of(&id).expect("the object's row");
        let stood = standby.objects.row_before(read.id).expect("the row before");
        assert_ne!(read.facts.models, stood.facts.models, "the cards moved");
        if next_life {
            leader.upsert(facts(2, "gold"));
        } else {
            let row = leader.one_row(A);
            leader.objects.remove(&leader.store, row.id, row.revision);
        }
        let (change, row) = told(&leader);
        assert!(hand(&standby, 1, change, row), "a next life: {next_life}");
        let (_, _, left) = standby.last();
        assert_eq!(left, Some(stood), "a next life: {next_life}");
    }
}

/// A gateway's watcher follows through the same entry, and its store
/// tells no entry. Its refresh of a worker's models sets a fact of the
/// object behind the build, and the row before states the models its row
/// stated: a told next life and a told removal are taken behind it.
#[test]
fn a_host_that_tells_no_entry_takes_a_told_change_behind_a_refresh() {
    let (leader, watcher) = (Replica::new(), Replica::untold());
    leader.upsert(facts(1, "gold"));
    follow(&watcher, &leader);
    refresh(&watcher);
    leader.upsert(facts(2, "gold"));
    let (change, row) = told(&leader);
    assert!(hand(&watcher, 1, change, row), "a next life");
    refresh(&watcher);
    let row = leader.one_row(A);
    leader.objects.remove(&leader.store, row.id, row.revision);
    let (change, row) = told(&leader);
    assert!(hand(&watcher, 1, change, row), "a removal");
    assert!(watcher.objects.is_empty());
}

/// A restore lays the cut's rows in its own turn: each has its object
/// when the restore returns, and a row the cut drops has none.
#[test]
fn a_restores_rows_have_their_objects_when_it_returns() {
    let (leader, standby) = (Replica::new(), Replica::new());
    standby.upsert(WorkerFacts {
        key: B.to_owned(),
        engine: B.to_owned(),
        ..facts(1, "gold")
    });
    assert!(standby.object(B).is_some());
    leader.upsert(facts(1, "gold"));
    leader.upsert(facts(1, "iron"));
    let cut = leader.objects.checkpoint(&leader.store);
    assert!(standby.objects.restore_from(&standby.store, cut));
    let object = standby.object(A).expect("the cut's row has its object");
    assert_eq!(
        standby.objects.row_of(&object),
        leader.objects.told_row_under(&leader.store, A)
    );
    assert_eq!(standby.object(B), None, "a row the cut drops");
    assert_eq!(standby.objects.len(), 1);
}

/// A cut laid whole tells no move its rows missed, by a restore and by a
/// watch's snapshot. So each row's status stands from the lay: one the
/// cut tells as its object stood in it is dated anew. A told row that
/// leaves the status as it stood keeps its time.
#[test]
fn a_cut_laid_whole_dates_each_rows_status_anew() {
    for (name, lay) in LAYS {
        let (leader, standby) = (Replica::new(), Replica::new());
        leader.upsert(facts(1, "gold"));
        follow(&standby, &leader);
        let row = standby.one_row(A).id;
        let since = || {
            let read = standby.objects.read_object(row, |_, dated| dated);
            let dated = read.flatten();
            dated.expect("the status the object stands in is dated").1
        };
        let followed = since();
        leader.upsert(facts(1, "iron"));
        follow(&standby, &leader);
        assert_eq!(since(), followed, "{name}: a row told in place");
        // A lay that kept the time would read an instant ahead of this wait.
        thread::sleep(Duration::from_millis(2));
        let lays = Instant::now();
        let cut = leader.objects.checkpoint(&leader.store);
        assert!(lay(&standby.objects, &standby.store, cut), "{name}");
        assert!(lays <= since(), "{name}: dated at the lay");
    }
}

/// A row holds one object. A cut that names a standing row's id under
/// another address ends the object at the first address, by a restore
/// and by a watch's snapshot. The row's object stands at the new
/// address, and the id's removal leaves the registry empty.
#[test]
fn a_cut_that_names_an_id_under_another_address_ends_its_first_object() {
    for (name, lay) in LAYS {
        let (leader, standby) = (Replica::new(), Replica::new());
        leader.upsert(facts(1, "gold"));
        let cut = leader.objects.checkpoint(&leader.store);
        assert!(lay(&standby.objects, &standby.store, cut), "{name}");
        let first = standby.object(A).expect("the first object");
        // The same id, under another address.
        let mut cut = leader.objects.checkpoint(&leader.store);
        let id = cut.rows[0].id;
        cut.rows[0].facts = WorkerFacts {
            key: B.to_owned(),
            engine: B.to_owned(),
            ..facts(1, "gold")
        };
        let moved = cut.rows[0].clone();
        assert!(lay(&standby.objects, &standby.store, cut), "{name}");
        let registry = standby.objects.registry();
        assert!(registry.get_by_url(A).is_none(), "{name}: the first one");
        let entry = standby.objects.standing(&first);
        assert_eq!(entry, None, "{name}: the first one's entry");
        let object = standby.object(B).expect("the row's object");
        assert_eq!(standby.objects.row_of(&object), Some(moved), "{name}");
        assert_eq!(registry.len(), 1, "{name}: one object an id");
        assert_eq!(standby.objects.object(id), Some(object), "{name}");
        let left = MembershipChange::Removed { id };
        assert!(hand(&standby, 1, left, None), "{name}: the removal");
        assert!(registry.is_empty(), "{name}: no object with no row");
    }
}

/// A cut that swaps the addresses of two standing rows leaves two
/// objects, by a restore and by a watch's snapshot. The first row's lay
/// ends the object the other row holds at its new address, and then its
/// own at the old one. The other row's lay finds its new address free.
/// Each row's object stands at its new address and states the cut's row.
#[test]
fn a_cut_that_swaps_two_rows_addresses_leaves_each_row_its_object() {
    for (name, lay) in LAYS {
        let (leader, standby) = (Replica::new(), Replica::new());
        leader.upsert(facts(1, "gold"));
        leader.upsert(WorkerFacts {
            key: B.to_owned(),
            engine: B.to_owned(),
            ..facts(1, "gold")
        });
        let cut = leader.objects.checkpoint(&leader.store);
        assert!(lay(&standby.objects, &standby.store, cut), "{name}");
        // Each id under the other's address.
        let mut cut = leader.objects.checkpoint(&leader.store);
        let (one, two) = (cut.rows[0].facts.clone(), cut.rows[1].facts.clone());
        (cut.rows[0].facts, cut.rows[1].facts) = (two, one);
        let swapped = cut.rows.clone();
        assert!(lay(&standby.objects, &standby.store, cut), "{name}");
        let registry = standby.objects.registry();
        assert_eq!(registry.len(), 2, "{name}: two objects");
        assert_eq!(standby.objects.len(), 2, "{name}: two rows");
        for row in swapped {
            let object = standby.object(&row.facts.key).expect("an object");
            assert_eq!(standby.objects.object(row.id).as_ref(), Some(&object));
            assert_eq!(standby.objects.row_of(&object), Some(row), "{name}");
        }
    }
}

/// A cut names an id once. One that names it again, under another
/// address, leaves one object, by a restore and by a watch's snapshot.
/// The store keeps the id's last row. The lay lays both in the cut's
/// order, and the second ends the first's object. No object stands at
/// the first address, and the id's removal leaves the registry empty.
#[test]
fn a_cut_that_names_an_id_twice_lays_its_last_row_alone() {
    for (name, lay) in LAYS {
        let (leader, standby) = (Replica::new(), Replica::new());
        leader.upsert(facts(1, "gold"));
        let mut cut = leader.objects.checkpoint(&leader.store);
        let first = cut.rows.first().expect("the leader's row").clone();
        let id = first.id;
        // The same id again, under another address.
        let again = WorkerRow {
            facts: WorkerFacts {
                key: B.to_owned(),
                engine: B.to_owned(),
                ..facts(1, "gold")
            },
            ..first
        };
        cut.rows.push(again.clone());
        assert!(lay(&standby.objects, &standby.store, cut), "{name}");
        let registry = standby.objects.registry();
        assert!(registry.get_by_url(A).is_none(), "{name}: the first row");
        let object = standby.object(B).expect("the last row's object");
        assert_eq!(standby.objects.row_of(&object), Some(again), "{name}");
        assert_eq!(registry.len(), 1, "{name}: one object an id");
        assert_eq!(standby.objects.object(id), Some(object), "{name}");
        let left = MembershipChange::Removed { id };
        assert!(hand(&standby, 1, left, None), "{name}: the removal");
        assert!(registry.is_empty(), "{name}: no object with no row");
    }
}

/// A cut laid whole lays its own rows and reads none back to lay an
/// object, by a restore and by a watch's snapshot. Where the store lets
/// the cut's locks go, ahead of the lay, the member is changed around
/// the holder, by the entry that is handed the cut's row. The object
/// states the cut's row.
#[test]
fn a_cut_laid_whole_lays_its_own_row_where_the_member_moved_behind_its_write() {
    for (name, lay) in LAYS {
        let (leader, standby) = (Replica::new(), Rc::new(Replica::new()));
        leader.upsert(facts(1, "gold"));
        let cut = leader.objects.checkpoint(&leader.store);
        let row = cut.rows.first().expect("the leader's row").clone();
        // A patch of the row, handed to the store itself with the cut's
        // row before it.
        let (within, mut moved) = (Rc::clone(&standby), row.clone());
        on_let_go(move || {
            let mut before = moved.clone();
            moved.facts = facts(1, "iron");
            moved.revision += 1;
            let epoch = within.store.epoch() + 1;
            let patch = MembershipChange::Relabelled { id: moved.id };
            let store = &within.store;
            store.follow_handed(at(epoch), epoch, patch, Some(moved), Some(&mut before));
        });
        assert!(lay(&standby.objects, &standby.store, cut), "{name}");
        let moved = standby.store.told_status(row.id, row.revision + 1);
        assert!(moved.is_some(), "{name}: the member moved a revision on");
        let object = standby.object(A).expect("the row's object");
        assert_eq!(standby.objects.row_of(&object), Some(row), "{name}");
    }
}

/// A cut's statuses are told ones. Each object states the status its
/// row holds in the cut when the cut is laid, by a restore and by a
/// watch's snapshot: here the object of a row that stood through it,
/// which no lay builds anew.
#[test]
fn a_cuts_statuses_are_on_the_objects_when_it_is_laid() {
    for (name, lay) in LAYS {
        let (leader, standby) = (Replica::new(), Replica::new());
        leader.upsert(facts(1, "gold"));
        follow(&standby, &leader);
        let stood = standby.object(A).expect("the row's object");
        // The leader readies the row, and the standby is not told.
        let id = leader.one_row(A).id;
        leader.objects.connect_row(&leader.store, id, 1);
        let cut = leader.objects.checkpoint(&leader.store);
        assert!(lay(&standby.objects, &standby.store, cut), "{name}");
        assert_eq!(standby.object(A).as_ref(), Some(&stood), "{name}");
        let row = standby.objects.row_of(&stood).expect("its row");
        assert_eq!(row.status, WorkerStatus::Ready, "{name}");
        assert_eq!(
            Some(row),
            leader.objects.told_row_under(&leader.store, A),
            "{name}"
        );
    }
}

/// A watch's snapshot is laid as a restore is, by the store's door for
/// a watch: its rows have their objects when it returns, and a row it
/// drops has none. A row that stands through a second snapshot keeps
/// the object it had.
#[test]
fn a_watch_snapshots_rows_have_their_objects_when_it_returns() {
    let (told, watching) = (Replica::new(), Replica::new());
    let other = || WorkerFacts {
        key: B.to_owned(),
        engine: B.to_owned(),
        ..facts(1, "gold")
    };
    watching.upsert(other());
    told.upsert(facts(1, "gold"));
    let (store, objects) = (&watching.store, &watching.objects);
    assert!(objects.watch_from(store, told.objects.checkpoint(&told.store)));
    let stands = || {
        let id = watching
            .object(A)
            .expect("the snapshot's row has its object");
        (
            objects.row_of(&id),
            objects.registry().get(&id).expect("it stands"),
        )
    };
    let (row, stood) = stands();
    assert_eq!(row, told.objects.told_row_under(&told.store, A));
    assert_eq!(watching.object(B), None, "a row the snapshot drops");
    assert_eq!(objects.len(), 1);
    // A second snapshot, with one row more.
    told.upsert(other());
    assert!(objects.watch_from(store, told.objects.checkpoint(&told.store)));
    assert!(Arc::ptr_eq(&stood, &stands().1), "the object that stood");
    assert!(watching.object(B).is_some(), "the row the snapshot brings");
    assert_eq!(objects.len(), 2);
}

/// A leader started anew numbers its workers anew, so its cut names each
/// standing address under another id. Between two writes of the registry
/// a model that keeps its two workers never stands with none. A restore
/// hands each address from the row that went to the row that takes it. A
/// watch's snapshot lays each row's object in the place of the one that
/// stands at its address: the registry replaces two objects and removes
/// none. A host that lets a model's tokenizer go with its last worker
/// keeps it through such a cut.
#[test]
fn a_cut_that_names_every_address_under_a_new_id_leaves_no_model_with_no_worker() {
    for (name, lay) in LAYS {
        let (told, watching) = (Replica::new(), Replica::new());
        told.upsert(facts(1, "gold"));
        told.upsert(WorkerFacts {
            key: B.to_owned(),
            engine: B.to_owned(),
            ..facts(1, "gold")
        });
        let (store, objects) = (&watching.store, &watching.objects);
        assert!(lay(objects, store, told.objects.checkpoint(&told.store)));
        let registry = objects.registry();
        assert_eq!(registry.len(), 2, "the model's two workers");
        let mut events = registry.subscribe_events();
        // The same two workers, as a leader that numbers them anew tells
        // them.
        let mut cut = told.objects.checkpoint(&told.store);
        for row in &mut cut.rows {
            row.id = WorkerId(row.id.0 ^ 0x5a5a_5a5a);
        }
        assert!(lay(objects, store, cut));
        assert_eq!(registry.len(), 2, "each address under its new id");
        // The registry's writes in their order: how many of the model's
        // workers stand behind each, and how many objects it replaced.
        let (mut order, mut standing, mut replaced) = (Vec::new(), 2_usize, 0);
        while let Ok(event) = events.try_recv() {
            match event {
                WorkerEvent::Registered { .. } => standing += 1,
                WorkerEvent::Removed { .. } => standing -= 1,
                WorkerEvent::Replaced { .. } => {
                    replaced += 1;
                    continue;
                }
                WorkerEvent::StatusChanged { .. } => continue,
            }
            order.push(standing);
        }
        assert!(
            order.iter().all(|&standing| standing >= 1),
            "the model stood with no worker between two writes of {name}"
        );
        // A restore: a removal and a registration for one address, then
        // for the other. A watch's snapshot: two replacements.
        let handed_on = name == "a watch's snapshot";
        let wanted = if handed_on {
            (Vec::new(), 2)
        } else {
            (vec![1, 2, 1, 2], 0)
        };
        assert_eq!((order, replaced), wanted, "{name}");
    }
}

/// A gateway counts a request on its worker's object, by a guard, from
/// the request's placing to its end. A leader started anew names the
/// worker's address under another id while the request runs. The object
/// that stands for the address behind the snapshot reads that request,
/// under the id the registry gave the address, and the guard's drop
/// frees it there.
#[test]
fn a_request_in_flight_reads_on_the_object_that_stands_behind_a_snapshot_of_new_ids() {
    let (told, watching) = (Replica::new(), Replica::new());
    told.upsert(facts(1, "gold"));
    let (store, objects) = (&watching.store, &watching.objects);
    assert!(objects.watch_from(store, told.objects.checkpoint(&told.store)));
    let registry = objects.registry();
    let before = registry.get_by_url(A).expect("an object");
    let named = registry.get_id_by_url_or_reservation(A);
    let in_flight = WorkerLoadGuard::with_key(Arc::clone(&before), None);
    assert_eq!(before.load(), 1, "the request the guard counts");
    // The same worker, as a leader that numbers it anew tells it.
    let mut cut = told.objects.checkpoint(&told.store);
    for row in &mut cut.rows {
        row.id = WorkerId(row.id.0 ^ 0x5a5a_5a5a);
    }
    assert!(objects.watch_from(store, cut));
    let after = registry.get_by_url(A).expect("an object");
    assert!(!Arc::ptr_eq(&before, &after), "another object");
    let renamed = registry.get_id_by_url_or_reservation(A);
    assert_eq!(renamed, named, "the registry's id of the address");
    assert_eq!(after.load(), 1, "the request in flight");
    drop(in_flight);
    assert_eq!((after.load(), before.load()), (0, 0), "its end");
}

/// A drain's mark that the snapshot does not tell does not pass to the row
/// that takes its address under another id. The snapshot's row is its
/// controller's word, laid as a registration of the address is: the
/// registry tells one replacement and no status that leaves a drain, and
/// the object stands in the status its row tells, as it did while the
/// standing object was ended first. The count is handed on all the same.
#[test]
fn a_snapshot_of_new_ids_over_a_draining_object_lays_the_status_its_row_tells() {
    let (told, watching) = (Replica::new(), Replica::new());
    told.upsert(facts(1, "gold"));
    let (store, objects) = (&watching.store, &watching.objects);
    assert!(objects.watch_from(store, told.objects.checkpoint(&told.store)));
    let registry = objects.registry();
    let before = registry.get_by_url(A).expect("an object");
    let stood = before.status();
    assert_ne!(stood, ObjectStatus::Draining, "the row's own status");
    let in_flight = WorkerLoadGuard::with_key(Arc::clone(&before), None);
    before.set_status(ObjectStatus::Draining);
    let mut events = registry.subscribe_events();
    let mut cut = told.objects.checkpoint(&told.store);
    for row in &mut cut.rows {
        row.id = WorkerId(row.id.0 ^ 0x5a5a_5a5a);
    }
    assert!(objects.watch_from(store, cut));
    let after = registry.get_by_url(A).expect("an object");
    assert!(!Arc::ptr_eq(&before, &after), "another object");
    assert_eq!((after.status(), after.load()), (stood, 1));
    let (mut replaced, mut left_a_drain) = (0, 0);
    while let Ok(event) = events.try_recv() {
        match event {
            WorkerEvent::Replaced { .. } => replaced += 1,
            WorkerEvent::StatusChanged { old_status, .. } => {
                left_a_drain += usize::from(old_status == ObjectStatus::Draining);
            }
            WorkerEvent::Registered { .. } | WorkerEvent::Removed { .. } => {}
        }
    }
    assert_eq!((replaced, left_a_drain), (1, 0), "a registration's write");
    drop(in_flight);
    assert_eq!(after.load(), 0, "its end");
}

/// The registry's events at a snapshot that names a standing address under
/// another id, in their order. The row's object takes the standing one's
/// running state at the registry's write, its status too, and the lay then
/// writes the status the snapshot tells through the registry. So a
/// subscriber is told one replacement, and one status behind it where the
/// snapshot tells another: from the status that stood to the told one. A
/// row the snapshot tells pending is no such row: it is admitted anew in
/// the replacement itself, as a told next life that starts pending is, so
/// its object reads pending there and no status follows. A drain the
/// snapshot tells too stands as it is. One it does not tell is cleared
/// with no event, so the status told behind it starts at `Pending`.
#[test]
fn a_snapshot_of_new_ids_tells_a_status_behind_the_replacement_where_it_tells_another() {
    use WorkerStatus::{Draining, Pending, Ready};
    type Told = (&'static str, Option<(ObjectStatus, ObjectStatus)>);
    let replaced: Told = ("replaced", None);
    let status = |from, to| -> Told { ("status", Some((from, to))) };
    let (pending, ready) = (ObjectStatus::Pending, ObjectStatus::Ready);
    // The status that stands, the one the snapshot tells with its
    // object's reading of it, and the events.
    let cases = [
        (Ready, (Pending, pending), vec![replaced]),
        (Ready, (Ready, ready), vec![replaced]),
        (Draining, (Draining, ObjectStatus::Draining), vec![replaced]),
        (
            Draining,
            (Ready, ready),
            vec![replaced, status(pending, ready)],
        ),
    ];
    for (stands, (tells, reads), wanted) in cases {
        let (told, watching) = (Replica::new(), Replica::new());
        told.upsert(facts(1, "gold"));
        let (store, objects) = (&watching.store, &watching.objects);
        let mut cut = told.objects.checkpoint(&told.store);
        for row in &mut cut.rows {
            row.status = stands;
        }
        assert!(objects.watch_from(store, cut));
        let registry = objects.registry();
        let mut events = registry.subscribe_events();
        // The same worker, as a leader that numbers it anew tells it.
        let mut cut = told.objects.checkpoint(&told.store);
        for row in &mut cut.rows {
            row.id = WorkerId(row.id.0 ^ 0x5a5a_5a5a);
            row.status = tells;
        }
        assert!(objects.watch_from(store, cut));
        let mut order = Vec::new();
        while let Ok(event) = events.try_recv() {
            order.push(match event {
                WorkerEvent::Registered { .. } => ("registered", None),
                WorkerEvent::Removed { .. } => ("removed", None),
                WorkerEvent::Replaced { .. } => replaced,
                WorkerEvent::StatusChanged {
                    old_status,
                    new_status,
                    ..
                } => status(old_status, new_status),
            });
        }
        assert_eq!(order, wanted, "{stands:?} stands, {tells:?} is told");
        let laid = registry.get_by_url(A).expect("an object");
        assert_eq!(laid.status(), reads, "the status told");
    }
}

/// A row that a watcher's snapshot lays and tells pending has its probes
/// counted anew, under another id and under its own. The lay hands the
/// standing object's running state on, with what its probes counted, and
/// the admission anew sets those counts to nothing in the same write. A
/// cut trusts no held id: a row under one, at another revision, may be
/// another life.
#[test]
fn a_snapshot_that_lays_a_row_pending_counts_its_probes_anew() {
    // Whether the snapshot tells the row under its own id, at a later
    // revision, or under another, as a leader that numbers it anew does.
    for own in [false, true] {
        let (told, watching) = (Replica::new(), Replica::new());
        told.upsert(facts(1, "gold"));
        let (store, objects) = (&watching.store, &watching.objects);
        let mut cut = told.objects.checkpoint(&told.store);
        for row in &mut cut.rows {
            row.status = WorkerStatus::Ready;
        }
        assert!(objects.watch_from(store, cut));
        let registry = objects.registry();
        // What the standing object's probes counted: a failure and a
        // pending probe.
        let standing = registry.get_by_url(A).expect("an object");
        let counted = standing.runtime_state().expect("its running state");
        counted.consecutive_failures_increment();
        counted.total_pending_probes_increment();
        let mut cut = told.objects.checkpoint(&told.store);
        for row in &mut cut.rows {
            if own {
                row.revision += 1;
            } else {
                row.id = WorkerId(row.id.0 ^ 0x5a5a_5a5a);
            }
            row.status = WorkerStatus::Pending;
        }
        assert!(objects.watch_from(store, cut));
        let laid = registry.get_by_url(A).expect("an object");
        assert_eq!(laid.status(), ObjectStatus::Pending, "the status told");
        let state = laid.runtime_state().expect("its running state");
        let counts = (state.consecutive_failures(), state.total_pending_probes());
        assert_eq!(counts, (0, 0), "counted anew, under its own id: {own}");
    }
}

/// A row that a watcher's snapshot lays again under its own id, at a later
/// revision, and tells pending leaves a drain's mark behind, as one laid
/// under another id does. The mark stood for the life before: its
/// controller told it, or a removal wrote it on the object. The admission
/// anew clears it in the replacement itself. So the registry tells that
/// one event, and no status behind it.
#[test]
fn a_snapshot_that_lays_its_own_row_pending_over_a_drain_tells_one_replacement() {
    // Whether the drain that stands is the status the row was told in, or
    // a mark a removal wrote on its object.
    for told_drain in [true, false] {
        let (told, watching) = (Replica::new(), Replica::new());
        told.upsert(facts(1, "gold"));
        let (store, objects) = (&watching.store, &watching.objects);
        let mut cut = told.objects.checkpoint(&told.store);
        for row in &mut cut.rows {
            row.status = if told_drain {
                WorkerStatus::Draining
            } else {
                WorkerStatus::Ready
            };
        }
        assert!(objects.watch_from(store, cut));
        let registry = objects.registry();
        let standing = registry.get_by_url(A).expect("an object");
        if !told_drain {
            standing.set_status(ObjectStatus::Draining);
        }
        assert_eq!(standing.status(), ObjectStatus::Draining, "a drain stands");
        let mut events = registry.subscribe_events();
        let mut cut = told.objects.checkpoint(&told.store);
        for row in &mut cut.rows {
            row.revision += 1;
            row.status = WorkerStatus::Pending;
        }
        assert!(objects.watch_from(store, cut));
        let mut order = Vec::new();
        while let Ok(event) = events.try_recv() {
            order.push(match event {
                WorkerEvent::Registered { .. } => "registered",
                WorkerEvent::Removed { .. } => "removed",
                WorkerEvent::Replaced { .. } => "replaced",
                WorkerEvent::StatusChanged { .. } => "status",
            });
        }
        assert_eq!(order, ["replaced"], "a told drain: {told_drain}");
        let laid = registry.get_by_url(A).expect("an object");
        assert!(!Arc::ptr_eq(&standing, &laid), "another object");
        assert_eq!(laid.status(), ObjectStatus::Pending, "the status told");
    }
}

/// Another writer of the registry laid an object of its own under the
/// row's id, over the one the holder laid, and a drain marks it. A
/// snapshot that lays the row again under its own id and tells it pending
/// admits it anew, and that mark stands through the write: the object
/// replaced is not the holder's. So the replacement reads draining, and
/// the status the snapshot tells follows it.
#[test]
fn a_snapshot_that_lays_its_own_row_pending_leaves_another_writers_drain_standing() {
    let (told, watching) = (Replica::new(), Replica::new());
    told.upsert(facts(1, "gold"));
    let (store, objects) = (&watching.store, &watching.objects);
    assert!(objects.watch_from(store, told.objects.checkpoint(&told.store)));
    let registry = objects.registry();
    let id = watching.object(A).expect("the object stands");
    let foreign: Arc<dyn Worker> = Arc::new(<BasicWorkerBuilder>::new(A).build());
    assert!(
        registry.replace(&id, Arc::clone(&foreign)),
        "another writer"
    );
    foreign.set_status(ObjectStatus::Draining);
    let mut events = registry.subscribe_events();
    let mut cut = told.objects.checkpoint(&told.store);
    for row in &mut cut.rows {
        row.revision += 1;
        row.status = WorkerStatus::Pending;
    }
    assert!(objects.watch_from(store, cut));
    let mut order = Vec::new();
    while let Ok(event) = events.try_recv() {
        order.push(match event {
            WorkerEvent::Registered { .. } => ("registered", None),
            WorkerEvent::Removed { .. } => ("removed", None),
            WorkerEvent::Replaced { .. } => ("replaced", None),
            WorkerEvent::StatusChanged {
                old_status,
                new_status,
                ..
            } => ("status", Some((old_status, new_status))),
        });
    }
    let left_the_drain = Some((ObjectStatus::Draining, ObjectStatus::Pending));
    assert_eq!(order, [("replaced", None), ("status", left_the_drain)]);
    let laid = registry.get_by_url(A).expect("an object");
    assert!(!Arc::ptr_eq(&foreign, &laid), "the row's object");
    assert_eq!(laid.status(), ObjectStatus::Pending, "the status told");
}

/// A told next life is laid as a snapshot of new ids lays its row: in the
/// place of the object that stands at its address. A gateway counts a
/// request on that object, by a guard, and its leader tells the worker's
/// next life while the request runs. The object that stands behind the
/// event reads the request, under the id the registry gave the address:
/// the registry replaced one object and removed none. The guard's drop
/// frees the request there.
#[test]
fn a_request_in_flight_reads_on_the_object_that_stands_behind_a_told_next_life() {
    let (leader, watching) = (Replica::new(), Replica::new());
    leader.upsert(facts(1, "gold"));
    follow(&watching, &leader);
    let registry = watching.objects.registry();
    let before = registry.get_by_url(A).expect("an object");
    let named = registry.get_id_by_url_or_reservation(A);
    let in_flight = WorkerLoadGuard::with_key(Arc::clone(&before), None);
    assert_eq!(before.load(), 1, "the request the guard counts");
    let mut events = registry.subscribe_events();
    // The worker's next life, as its leader tells it.
    leader.upsert(facts(2, "gold"));
    follow(&watching, &leader);
    assert_eq!(watching.one_row(A), leader.one_row(A));
    let after = registry.get_by_url(A).expect("an object");
    assert!(!Arc::ptr_eq(&before, &after), "another object");
    let renamed = registry.get_id_by_url_or_reservation(A);
    assert_eq!(renamed, named, "the registry's id of the address");
    assert_eq!(after.load(), 1, "the request in flight");
    let (mut replaced, mut others) = (0, 0);
    while let Ok(event) = events.try_recv() {
        match event {
            WorkerEvent::Replaced { .. } => replaced += 1,
            WorkerEvent::Registered { .. }
            | WorkerEvent::Removed { .. }
            | WorkerEvent::StatusChanged { .. } => others += 1,
        }
    }
    assert_eq!((replaced, others), (1, 0), "one replacement");
    drop(in_flight);
    assert_eq!((after.load(), before.load()), (0, 0), "its end");
}

/// A drain's mark that a told next life does not tell does not pass to
/// it. The mark is a removal's, pinned to the object that stood. The next
/// life's row is its leader's word, laid as a registration of the address
/// is: the registry tells one replacement and no status that leaves a
/// drain, and the object stands in the status its row tells. The count is
/// handed on all the same.
#[test]
fn a_told_next_life_over_a_draining_object_lays_the_status_its_row_tells() {
    let (leader, watching) = (Replica::new(), Replica::new());
    leader.upsert(facts(1, "gold"));
    follow(&watching, &leader);
    let registry = watching.objects.registry();
    let before = registry.get_by_url(A).expect("an object");
    let stood = before.status();
    assert_ne!(stood, ObjectStatus::Draining, "the row's own status");
    let in_flight = WorkerLoadGuard::with_key(Arc::clone(&before), None);
    before.set_status(ObjectStatus::Draining);
    let mut events = registry.subscribe_events();
    leader.upsert(facts(2, "gold"));
    follow(&watching, &leader);
    let after = registry.get_by_url(A).expect("an object");
    assert!(!Arc::ptr_eq(&before, &after), "another object");
    assert_eq!((after.status(), after.load()), (stood, 1));
    let (mut replaced, mut left_a_drain) = (0, 0);
    while let Ok(event) = events.try_recv() {
        match event {
            WorkerEvent::Replaced { .. } => replaced += 1,
            WorkerEvent::StatusChanged { old_status, .. } => {
                left_a_drain += usize::from(old_status == ObjectStatus::Draining);
            }
            WorkerEvent::Registered { .. } | WorkerEvent::Removed { .. } => {}
        }
    }
    assert_eq!((replaced, left_a_drain), (1, 0), "a registration's write");
    drop(in_flight);
    assert_eq!(after.load(), 0, "its end");
}

/// Another worker's next life, told a follower, reads pending at its
/// replacement. The follower's object stands ready, by its leader's
/// connect signal, with a request in flight. The leader tells the key's
/// next life as another worker, which starts pending. The registry tells
/// one replacement and no status, ahead of it or behind it: the object
/// the replacement tells reads pending. The request in flight counts on.
#[test]
fn a_told_next_life_of_another_worker_reads_pending_at_its_replacement() {
    type Told = (&'static str, Option<(ObjectStatus, ObjectStatus)>);
    let (leader, watching) = (Replica::new(), Replica::new());
    let id = leader.upsert(facts(1, "gold")).expect("registered").id();
    follow(&watching, &leader);
    leader.objects.connect_row(&leader.store, id, 1);
    assert!(hand(&watching, 1, told_status(&leader), None));
    let registry = watching.objects.registry();
    let before = registry.get_by_url(A).expect("an object");
    assert_eq!(before.status(), ObjectStatus::Ready, "as its leader told");
    let in_flight = WorkerLoadGuard::with_key(Arc::clone(&before), None);
    let mut events = registry.subscribe_events();
    // Another worker under the key: the role moved.
    leader.upsert(WorkerFacts {
        role: Role::Decode,
        ..facts(2, "gold")
    });
    follow(&watching, &leader);
    let after = registry.get_by_url(A).expect("an object");
    assert!(!Arc::ptr_eq(&before, &after), "another object");
    assert_eq!((after.status(), after.load()), (ObjectStatus::Pending, 1));
    let mut told: Vec<Told> = Vec::new();
    while let Ok(event) = events.try_recv() {
        told.push(match event {
            WorkerEvent::Registered { .. } => ("registered", None),
            WorkerEvent::Removed { .. } => ("removed", None),
            WorkerEvent::Replaced { .. } => ("replaced", None),
            WorkerEvent::StatusChanged {
                old_status,
                new_status,
                ..
            } => ("status", Some((old_status, new_status))),
        });
    }
    assert_eq!(told, [("replaced", None)]);
    drop(in_flight);
    assert_eq!(after.load(), 0, "its end");
}

/// A row the snapshot drops can hold an object the registry holds no
/// more: another writer took it out. The row that takes its address then
/// finds nothing to end at its put, and the dropped row's entry leaves
/// behind the lays all the same. No entry outlives the snapshot that
/// dropped its row.
#[test]
fn a_row_the_snapshot_drops_leaves_where_no_put_ended_its_object() {
    let (told, watching) = (Replica::new(), Replica::new());
    told.upsert(facts(1, "gold"));
    let (store, objects) = (&watching.store, &watching.objects);
    assert!(objects.watch_from(store, told.objects.checkpoint(&told.store)));
    let registry = objects.registry();
    let first = registry.get_id_by_url_or_reservation(A);
    let first = first.expect("the address holds an object");
    assert!(
        registry.remove(&first).is_some(),
        "another writer's removal"
    );
    let mut cut = told.objects.checkpoint(&told.store);
    for row in &mut cut.rows {
        row.id = WorkerId(row.id.0 ^ 0x5a5a_5a5a);
    }
    assert!(objects.watch_from(store, cut));
    assert_eq!(
        (objects.len(), registry.len()),
        (1, 1),
        "one entry, one object"
    );
    let laid = registry.get_id_by_url_or_reservation(A);
    assert_ne!(laid, Some(first), "the address takes a new id");
}

/// A leader, and a standby whose holder was handed the KV tables that
/// come back beside them.
fn tabled() -> (Replica, Replica, Arc<KvTables>) {
    let tables = Arc::new(KvTables::default());
    let mut standby = Replica::new();
    standby.objects =
        Objects::new(Arc::new(WorkerRegistry::new())).with_kv_tables(Arc::clone(&tables));
    (Replica::new(), standby, tables)
}

/// [`facts`] of the row at `key`, whose signals ask for cache events
/// where `events` says so.
fn asking(key: &str, events: bool) -> WorkerFacts {
    WorkerFacts {
        key: key.to_owned(),
        engine: key.to_owned(),
        signals: Signals {
            events,
            ..Signals::default()
        },
        ..facts(1, "gold")
    }
}

/// A standby's holder that was handed KV tables keeps a lane for each
/// row that asks for cache events, where its leader's event is told. A
/// row told quiet in place gives its lane up, one told asking again
/// takes one, and a row told gone holds none.
#[test]
fn a_standbys_holder_keeps_a_lane_for_each_told_row_that_asks_for_events() {
    let (leader, standby, tables) = tabled();
    let lane = |id| tables.holds_lane(id, 0);
    leader.upsert(asking(A, true));
    follow(&standby, &leader);
    let row = leader
        .objects
        .read_row_under(A)
        .expect("the leader's row")
        .id;
    assert!(lane(row), "a told row that asks");
    leader.upsert(asking(A, false));
    follow(&standby, &leader);
    assert!(!lane(row), "told quiet in place");
    leader.upsert(asking(A, true));
    follow(&standby, &leader);
    assert!(lane(row), "told asking again");
    let stands = leader.objects.read_row_under(A).expect("the leader's row");
    assert_eq!(stands.id, row, "in place");
    let removed = leader
        .objects
        .remove(&leader.store, stands.id, stands.revision);
    assert_eq!(removed, Some(MembershipChange::Removed { id: row }));
    follow(&standby, &leader);
    assert!(!lane(row), "told gone");
    assert_eq!(tables.lanes(), 0);
}

/// A removal the store does not take keeps the lane its row holds, with
/// the block heard for it, and the overload verdict of the object that
/// stands: a removal call over a member that moved around the holder,
/// and a followed removal out of place.
#[test]
fn a_removal_the_store_does_not_take_keeps_its_lane_and_its_verdict() {
    type Removal = fn(&Replica, &WorkerRow) -> bool;
    let removals: [(&str, Removal); 2] = [
        ("a removal call", |replica, row| {
            let (mut around, mut before) = (row.clone(), row.clone());
            around.facts.priority = 7;
            around.revision += 1;
            let epoch = replica.store.epoch() + 1;
            let patch = MembershipChange::Relabelled { id: row.id };
            let (store, objects) = (&replica.store, &replica.objects);
            store.follow_handed(at(epoch), epoch, patch, Some(around), Some(&mut before));
            objects.remove(store, row.id, row.revision).is_some()
        }),
        ("a followed removal", |replica, row| {
            hand(replica, 2, MembershipChange::Removed { id: row.id }, None)
        }),
    ];
    for (name, removal) in removals {
        let (_, replica, tables) = tabled();
        replica.upsert(asking(A, true)).expect("registered");
        let row = replica.one_row(A);
        let heard = stored_chain(&tables, row.id, 1, &[1]);
        assert_eq!(heard, BatchOutcome::Applied, "{name}");
        let registry = replica.objects.registry();
        let object = registry.get_by_url(A).expect("the row's object");
        assert!(registry.set_worker_overloaded(&object, true), "{name}");
        assert!(!removal(&replica, &row), "{name}: refused");
        assert_eq!(tables.indexed_blocks(row.id, 0), 1, "{name}: the block");
        let stands = registry.get_by_url(A).expect("the object stands");
        assert!(stands.is_overloaded(), "{name}: the verdict");
    }
}

/// A cut laid whole leaves a lane for each of its rows that asks for
/// cache events, by a restore and by a watch's snapshot, and a row the
/// cut drops holds none. A row that stays through the next cut keeps the
/// blocks this replica heard for it: they are the replica's own, in no
/// cut, so a lay that made its lane again would lose them.
#[test]
fn a_cut_laid_whole_leaves_a_lane_for_each_row_that_asks_for_events() {
    for (name, lay) in LAYS {
        let (leader, standby, tables) = tabled();
        let lane = |id| tables.holds_lane(id, 0);
        // A row of the standby's own, which the cut drops.
        standby.upsert(asking(B, true));
        let dropped = standby.objects.read_row_under(B).expect("its own row").id;
        assert!(lane(dropped), "{name}");
        leader.upsert(asking(A, true));
        leader.upsert(asking("http://c:8000", false));
        let cut = leader.objects.checkpoint(&leader.store);
        assert!(lay(&standby.objects, &standby.store, cut), "{name}");
        let asks = leader.objects.read_row_under(A).expect("the cut's row").id;
        assert!(lane(asks), "{name}: a row of the cut that asks");
        assert!(!lane(dropped), "{name}: a row the cut drops");
        assert_eq!(tables.lanes(), 1, "{name}: the quiet row holds none");
        // The replica hears one block of the row, and the leader's next
        // cut brings one row more: the row that stays keeps its block.
        let heard = stored_chain(&tables, asks, 1, &[1]);
        assert_eq!(heard, BatchOutcome::Applied, "{name}");
        assert_eq!(tables.indexed_blocks(asks, 0), 1, "{name}");
        leader.upsert(asking("http://d:8000", true));
        let next = leader.objects.checkpoint(&leader.store);
        assert!(lay(&standby.objects, &standby.store, next), "{name}");
        assert_eq!(tables.lanes(), 2, "{name}: the row the next cut brings");
        let kept = tables.indexed_blocks(asks, 0);
        assert_eq!(
            kept, 1,
            "{name}: the lane of a row that stays was made again"
        );
    }
}

/// A follower of a leader's log reads a worker that came back as ready
/// only behind the row that states its engine's new KV transfer id. The
/// worker's engine goes and comes back as another process. The leader's
/// health loop reads the new id behind the probe that passes, and the
/// leader's adapter tells the log the row with the id, then the status.
/// The follower is handed each event in the log's order: behind the row's
/// event its object is built with the new id and is not ready yet, and
/// behind the status's event it is ready.
#[test]
fn a_follower_of_a_recovery_reads_the_new_engine_id_ahead_of_the_ready_status() {
    use smg_worker::health::port::{HealthSink, ProbeAnswer};

    use crate::{
        store::{HealthPolicy, Registrant},
        worker_host::{HealthAdapter, SoleLead},
    };

    let standby = Replica::new();
    let (store, objects, heard) = Replica::new().shared();
    let stated = WorkerFacts {
        labels: [("kv_engine_id".to_owned(), "engine-1".to_owned())].into(),
        health: HealthPolicy {
            failure_threshold: 1,
            success_threshold: 1,
            ..HealthPolicy::default()
        },
        ..facts(1, "gold")
    };
    let registered = objects.upsert(&store, stated, Registrant::Control);
    let row = registered.expect("registered").id();
    let id = objects.object(row).expect("the row's object");
    let leader = || objects.registry().get(&id).expect("it stands");
    let (lead, term) = (Arc::new(SoleLead), SoleLead::TERM);
    let adapter = HealthAdapter::new(Arc::clone(&objects), Arc::clone(&store), lead, term);
    let probe = |passed: bool| {
        let probed = leader();
        adapter.probe_outcome(&id, passed, probed.revision(), probed.status())
    };
    let moved = |old, new| ProbeAnswer::Moved { old, new };

    // What the follower's object holds: its status and the id in force.
    let held = || {
        let object = standby.object(A).expect("the row's object");
        let registry = standby.objects.registry();
        let object = registry.get(&object).expect("it stands");
        (object.status(), object.kv_engine_id())
    };
    // The follower is handed each event its leader told since the last
    // hand, in the log's order: each event, and what it holds behind it.
    let handed = Cell::new(0);
    let follow_each = || {
        let mut behind = Vec::new();
        for (change, row) in heard().into_iter().skip(handed.get()) {
            assert!(hand(&standby, 1, change, row), "an event in its order");
            handed.set(handed.get() + 1);
            behind.push((change, held()));
        }
        behind
    };
    let (pending, not_ready, ready) = (
        ObjectStatus::Pending,
        ObjectStatus::NotReady,
        ObjectStatus::Ready,
    );
    let engine = |id: &str| Some(id.to_owned());

    // The worker registers and passes a probe: the follower's object is
    // ready with the id the registration read.
    assert_eq!(probe(true), moved(pending, ready));
    follow_each();
    assert_eq!(held(), (ready, engine("engine-1")));

    // Its engine goes: a probe fails, and the follower's object is not
    // ready.
    assert_eq!(probe(false), moved(ready, not_ready));
    follow_each();
    assert_eq!(held(), (not_ready, engine("engine-1")));

    // The engine comes back as another process. The health loop's read
    // behind the probe that passes leaves its id in force on the leader's
    // object, and the adapter is handed the probe.
    assert!(leader().refresh_kv_engine_id(engine("engine-2")));
    assert_eq!(probe(true), moved(not_ready, ready));

    // The log tells the row with the id, then the status. Behind neither
    // event is the follower's object ready with the id the engine left.
    let (from, to) = (WorkerStatus::NotReady, WorkerStatus::Ready);
    let relabelled = MembershipChange::Relabelled { id: row };
    let readied = MembershipChange::StatusChanged { id: row, from, to };
    let told = [
        (relabelled, (not_ready, engine("engine-2"))),
        (readied, (ready, engine("engine-2"))),
    ];
    assert_eq!(follow_each(), told);
}

/// A row the store took around the holder gets its object at the next
/// event that tells it. That object keeps the instant the store admitted
/// the row at, so a second change in place hands the store that instant
/// and the row keeps it. Each told row comes with an instant of its own,
/// as off the wire.
#[test]
fn a_row_written_around_the_holder_keeps_its_instant_through_two_changes_in_place() {
    let (leader, standby) = (Replica::new(), Replica::new());
    leader.upsert(facts(1, "gold"));
    let (change, row) = told(&leader);
    let epoch = standby.store.epoch() + 1;
    standby.store.follow(at(epoch), epoch, change, row);
    assert!(standby.object(A).is_none(), "no object stands");
    let admitted = standby.store.by_key(A).expect("the row stands").admitted_at;
    for (label, by) in [("iron", 5), ("tin", 9)] {
        leader.upsert(facts(1, label));
        let (change, row) = told(&leader);
        let row = row.map(|mut row| {
            row.admitted_at += Duration::from_secs(by);
            row
        });
        assert!(hand(&standby, 1, change, row), "{label}");
        let table = standby.objects.read_row_under(A).map(|row| row.admitted_at);
        assert_eq!(table, Some(admitted), "{label}");
    }
}

/// A store keeps no row of a member its holder wrote, behind each door
/// a holder writes through: a stock controller's write calls, a cut a
/// standby or a watcher lays whole, and an event either follows. The
/// member stands in the store, and its row is read off its object.
#[test]
fn a_holders_store_keeps_no_row_behind_a_build_a_cut_and_a_change() {
    let no_row = |what: &str, replica: &Replica| {
        let store = &replica.store;
        assert_eq!(store.members().len(), 1, "{what}: the member stands");
        assert!(store.all_rows().1.is_empty(), "{what}: no row is kept");
        let stated = replica.objects.all_rows(store).1.len();
        assert_eq!(stated, 1, "{what}: the holder states the row");
    };
    // A stock controller's holder: a build, then a change in place.
    let leader = Replica::new();
    leader.upsert(facts(1, "gold"));
    no_row("a build", &leader);
    leader.upsert(facts(1, "iron"));
    no_row("a change in place", &leader);
    // A cut laid whole, then an event told behind it.
    for (name, lay) in LAYS {
        let follower = Replica::new();
        let cut = leader.objects.checkpoint(&leader.store);
        assert!(lay(&follower.objects, &follower.store, cut), "{name}");
        no_row(name, &follower);
        leader.upsert(facts(1, name));
        follow(&follower, &leader);
        assert_eq!(follower.one_row(A).facts, facts(1, name), "{name}");
        no_row(name, &follower);
    }
}
