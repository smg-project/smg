use std::{
    cell::Cell,
    rc::Rc,
    sync::{mpsc, Arc},
    thread,
    time::{Duration, Instant},
};

use openai_protocol::model_card::ModelCard;
use smg_worker::{
    health::{
        circuit_breaker::{CircuitBreakerConfig, CircuitState},
        overload::OverloadThresholds,
    },
    identity::basic::Worker,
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
    store::{GatewayId, Reachability, Signals, WorkerFacts, WorkerStatus},
    worker_host::{kv_tables::INDEX_WORKERS, KvTables, Members},
};

type Lay = fn(&Objects<Members>, &MemoryStore, StoreCheckpoint) -> bool;

const LAYS: [(&str, Lay); 2] = [
    ("a restore", |objects, store, cut| {
        objects.restore_from(store, cut)
    }),
    ("a watch's snapshot", |objects, store, cut| {
        objects.watch_from(store, cut)
    }),
];

/// The test journal tracks no log position. The store checks event order by epoch.
fn at(seq: u64) -> Position {
    Position { seq, term: 1 }
}

fn told(leader: &Replica) -> (MembershipChange, Option<WorkerRow>) {
    let (change, row, _) = leader.last();
    (change, row)
}

fn status_change(id: WorkerId, from: WorkerStatus, to: WorkerStatus) -> MembershipChange {
    MembershipChange::StatusChanged {
        id,
        from,
        to,
        overloaded: false,
    }
}

fn told_status(leader: &Replica) -> MembershipChange {
    let told = leader.statuses();
    let &(id, from, to, _) = told.last().expect("a status write was told");
    status_change(id, from, to)
}

/// `ahead` is relative to the standby's epoch. The next event is one ahead.
fn hand(standby: &Replica, ahead: u64, change: MembershipChange, row: Option<WorkerRow>) -> bool {
    let epoch = standby.store.epoch() + ahead;
    let (store, objects) = (&standby.store, &standby.objects);
    objects.follow_at(store, at(epoch), epoch, change, row)
}

fn follow(standby: &Replica, leader: &Replica) {
    let (change, row) = told(leader);
    hand(standby, 1, change, row);
}

#[test]
fn a_told_change_leaves_its_object_standing_and_one_row_in_three_places() {
    let (leader, standby) = (Replica::new(), Replica::new());
    leader.upsert(facts(1, "gold"));
    follow(&standby, &leader);
    assert_eq!(standby.one_row(A), leader.one_row(A));
    let object = standby.object(A);
    leader.upsert(facts(1, "iron"));
    follow(&standby, &leader);
    assert_eq!(standby.one_row(A), leader.one_row(A));
    assert_eq!(standby.object(A), object, "in place");
    leader.upsert(facts(2, "iron"));
    follow(&standby, &leader);
    assert_eq!(standby.one_row(A), leader.one_row(A));
    assert_eq!(standby.object(A), object, "a next life, in its place");
    assert_eq!(standby.objects.len(), 1);
    let row = leader.one_row(A);
    let removed = leader.objects.remove(&leader.store, row.id, row.revision);
    assert_eq!(removed, Some(MembershipChange::Removed { id: row.id }));
    follow(&standby, &leader);
    assert_eq!(standby.objects.read_row_under(A), None);
    assert_eq!(standby.object(A), None);
    assert!(standby.objects.is_empty());
}

#[test]
fn a_standbys_own_write_is_lost_at_its_leaders_next_snapshot() {
    let (leader, standby) = (Replica::new(), Replica::new());
    leader.upsert(facts(1, "gold"));
    follow(&standby, &leader);
    let own = WorkerFacts {
        key: B.to_owned(),
        engine: B.to_owned(),
        ..facts(1, "iron")
    };
    assert!(standby.upsert(own).is_some());
    assert!(standby.object(B).is_some());
    leader.upsert(facts(1, "iron"));
    let (change, row) = told(&leader);
    let epoch = leader.store.epoch();
    let (store, objects) = (&standby.store, &standby.objects);
    assert!(!objects.follow_at(store, at(epoch), epoch, change, row));
    let stale = objects.told_row_under(store, A).expect("the row stands");
    assert_eq!(stale.revision, 1, "nothing of the event is laid");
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

#[test]
fn the_holders_turn_is_held_over_the_stores_write_and_no_lock_of_the_store_over_the_put() {
    let (leader, standby) = (Replica::new(), Rc::new(Replica::new()));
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

#[test]
fn a_followed_write_that_takes_a_row_out_is_counted_until_its_objects_end() {
    let (leader, standby) = (Replica::new(), Rc::new(Replica::new()));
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
    assert!(objects.watch_from(store, later()));
    assert_eq!(instants(), (admitted, Some(admitted)));
    told.upsert(facts(1, "iron"));
    assert!(objects.watch_from(store, later()));
    assert_eq!(instants(), (admitted, Some(admitted)));
    let cut = later();
    let stated = cut.rows[0].admitted_at;
    assert!(objects.restore_from(store, cut));
    assert_eq!(instants(), (stated, Some(stated)));
}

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
    assert!(store.watch_from(later(5)));
    let around = store.by_key(A).expect("the row stands").admitted_at;
    assert_ne!(around, admitted, "the store's row moved");
    assert!(objects.watch_from(store, later(9)));
    let object = watching.object(A).expect("the row's object");
    let read = objects.row_of(&object).expect("its row");
    assert_eq!(read.admitted_at, admitted);
    assert_eq!(store.by_key(A), None, "the holder's snapshot keeps no row");
}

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

#[cfg(feature = "in-process")]
#[test]
fn a_row_told_in_place_lends_the_decision_facts_its_leader_wrote() {
    use crate::engine::{DemandFacts, Role};

    let (leader, standby) = (Replica::new(), Replica::new());
    leader.upsert(facts(1, "gold"));
    follow(&standby, &leader);
    let object = standby.object(A);
    let id = standby.one_row(A).id;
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

/// Call the returned check after refusal to catch even a replacement under the same id or a
/// registry event without a lasting change.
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
    let status = status_change(id, from, to);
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

#[test]
fn a_told_status_is_on_the_object_when_the_event_returns() {
    let (leader, standby) = (Replica::new(), Replica::new());
    leader.upsert(facts(1, "gold"));
    follow(&standby, &leader);
    let id = standby.one_row(A).id;
    let (from, to) = (WorkerStatus::Pending, WorkerStatus::Ready);
    hand(&standby, 1, status_change(id, from, to), None);
    let table = standby
        .objects
        .told_row_under(&standby.store, A)
        .expect("the row stands");
    assert_eq!(table.status, WorkerStatus::Ready);
    let object = standby.object(A).expect("the row's object");
    assert_eq!(standby.objects.row_of(&object), Some(table));
}

#[test]
fn a_told_status_is_journaled_with_the_models_its_object_serves() {
    let (leader, standby) = (Replica::new(), Replica::new());
    let id = leader.upsert(facts(1, "gold")).expect("registered").id();
    follow(&standby, &leader);
    leader.objects.connect_row(&leader.store, id, 1);
    assert!(hand(&standby, 1, told_status(&leader), None), "a status");
    let (pending, ready) = (WorkerStatus::Pending, WorkerStatus::Ready);
    let served: Arc<[String]> = facts(1, "gold").models.into();
    let first = (id, pending, ready, served);
    assert_eq!(standby.statuses(), std::slice::from_ref(&first));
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
        .status_followed(at(epoch), epoch, id, from, (to, false), list);
    assert!(landed, "the store took the status");
    let statuses = standby.statuses();
    let [(.., models)] = statuses.as_slice() else {
        panic!("one status was told: {statuses:?}");
    };
    assert!(Arc::ptr_eq(models, &handed), "the handed list itself");
}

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
    let status = status_change(id, from, to);
    assert!(hand(&standby, 1, status, None), "a status");
    let served: Arc<[String]> = facts(1, "gold").models.into();
    assert_eq!(standby.statuses(), [(id, from, to, served)]);
}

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
    let status = status_change(id, from, to);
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
    let status = status_change(id, from, to);
    assert!(hand(&watcher, 1, status, None), "a status");
    let table = watcher.store.told().status(id);
    assert_eq!(table, Some(WorkerStatus::Ready));
}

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
    moves();
    let (from, to) = (WorkerStatus::Pending, WorkerStatus::Ready);
    let told = status_change(row, from, to);
    assert!(hand(&replica, 1, told, None));
    assert_eq!(refused(), None);
    assert_eq!(statuses(), (ObjectStatus::Ready, WorkerStatus::Ready));
}

#[test]
fn a_tell_between_an_appliers_two_holds_leaves_object_and_table_at_one_status() {
    let (leader, standby) = (Replica::new(), Rc::new(Replica::new()));
    leader.upsert(facts(1, "gold"));
    follow(&standby, &leader);
    let row = standby.one_row(A).id;
    let id = standby.object(A).expect("the row's object");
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
    let told = status_change(row, from, to);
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

#[test]
fn a_status_at_the_held_epoch_is_refused_though_it_names_the_status_its_row_holds() {
    let (leader, standby) = (Replica::new(), Replica::new());
    leader.upsert(facts(1, "gold"));
    follow(&standby, &leader);
    let id = standby.one_row(A).id;
    let (from, to) = (WorkerStatus::Pending, WorkerStatus::Ready);
    let status = status_change(id, from, to);
    assert!(!hand(&standby, 0, status, None), "at the held epoch");
    assert_eq!(standby.one_row(A).status, WorkerStatus::Pending);
    assert_eq!(standby.store.epoch(), 1, "the store took nothing");
    assert!(standby.statuses().is_empty(), "the journal was told none");
}

#[test]
fn a_told_row_lays_the_status_its_leader_holds() {
    let (leader, standby) = (Replica::new(), Replica::new());
    leader.upsert(facts(1, "gold"));
    follow(&standby, &leader);
    let id = standby.object(A).expect("the row's object");
    let registry = standby.objects.registry();
    let revision = registry.get(&id).expect("it stands").revision();
    let ready = |_: &Arc<dyn Worker>| ((), Some(ObjectStatus::Ready));
    registry.apply_if_revision(&id, revision, ready);
    leader.upsert(facts(1, "iron"));
    follow(&standby, &leader);
    let laid = standby.object(A).expect("the row's object");
    let object = registry.get(&laid).expect("it stands");
    assert_eq!(object.status(), ObjectStatus::Pending);
    assert_eq!(standby.one_row(A), leader.one_row(A));
}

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

#[test]
fn a_cut_that_names_an_id_under_another_address_ends_its_first_object() {
    for (name, lay) in LAYS {
        let (leader, standby) = (Replica::new(), Replica::new());
        leader.upsert(facts(1, "gold"));
        let cut = leader.objects.checkpoint(&leader.store);
        assert!(lay(&standby.objects, &standby.store, cut), "{name}");
        let first = standby.object(A).expect("the first object");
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

#[test]
fn a_cut_that_names_an_id_twice_lays_its_last_row_alone() {
    for (name, lay) in LAYS {
        let (leader, standby) = (Replica::new(), Replica::new());
        leader.upsert(facts(1, "gold"));
        let mut cut = leader.objects.checkpoint(&leader.store);
        let first = cut.rows.first().expect("the leader's row").clone();
        let id = first.id;
        let again = WorkerRow {
            facts: WorkerFacts {
                key: B.to_owned(),
                engine: B.to_owned(),
                ..facts(1, "gold")
            },
            ..first
        };
        cut.rows.push(again.clone());
        assert!(lay(&standby.objects, &standby.store, cut.clone()), "{name}");
        let registry = standby.objects.registry();
        assert!(registry.get_by_url(A).is_none(), "{name}: the first row");
        let object = standby.object(B).expect("the last row's object");
        assert_eq!(
            standby.objects.row_of(&object),
            Some(again.clone()),
            "{name}"
        );
        assert_eq!(registry.len(), 1, "{name}: one object an id");
        assert_eq!(standby.objects.object(id), Some(object), "{name}");

        let replay = StoreCheckpoint {
            at: Position {
                seq: cut.at.seq + 1,
                term: cut.at.term,
            },
            epoch: cut.epoch + 1,
            rows: cut.rows,
        };
        assert!(
            lay(&standby.objects, &standby.store, replay),
            "{name}: replay"
        );
        assert!(
            registry.get_by_url(A).is_none(),
            "{name}: replay keeps A absent"
        );
        let object = standby.object(B).expect("replay keeps B");
        assert_eq!(
            standby.objects.row_of(&object),
            Some(again),
            "{name}: replay"
        );
        assert_eq!(registry.len(), 1, "{name}: replay keeps one object");
        assert_eq!(standby.objects.object(id), Some(object), "{name}: replay");
        let left = MembershipChange::Removed { id };
        assert!(hand(&standby, 1, left, None), "{name}: the removal");
        assert!(registry.is_empty(), "{name}: no object with no row");
    }
}

#[test]
fn a_cut_laid_whole_lays_its_own_row_where_the_member_moved_behind_its_write() {
    for (name, lay) in LAYS {
        let (leader, standby) = (Replica::new(), Rc::new(Replica::new()));
        leader.upsert(facts(1, "gold"));
        let cut = leader.objects.checkpoint(&leader.store);
        let row = cut.rows.first().expect("the leader's row").clone();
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

#[test]
fn a_cuts_statuses_are_on_the_objects_when_it_is_laid() {
    for (name, lay) in LAYS {
        let (leader, standby) = (Replica::new(), Replica::new());
        leader.upsert(facts(1, "gold"));
        follow(&standby, &leader);
        let stood = standby.object(A).expect("the row's object");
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
    told.upsert(other());
    assert!(objects.watch_from(store, told.objects.checkpoint(&told.store)));
    assert!(Arc::ptr_eq(&stood, &stands().1), "the object that stood");
    assert!(watching.object(B).is_some(), "the row the snapshot brings");
    assert_eq!(objects.len(), 2);
}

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
        let mut cut = told.objects.checkpoint(&told.store);
        for row in &mut cut.rows {
            row.id = WorkerId(row.id.0 ^ 0x5a5a_5a5a);
        }
        assert!(lay(objects, store, cut));
        assert_eq!(registry.len(), 2, "each address under its new id");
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
        // Restore removes and registers per address. Watch replaces both in place.
        let handed_on = name == "a watch's snapshot";
        let wanted = if handed_on {
            (Vec::new(), 2)
        } else {
            (vec![1, 2, 1, 2], 0)
        };
        assert_eq!((order, replaced), wanted, "{name}");
    }
}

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

#[test]
fn a_snapshot_of_new_ids_tells_a_status_behind_the_replacement_where_it_tells_another() {
    use WorkerStatus::{Draining, Pending, Ready};
    type Told = (&'static str, Option<(ObjectStatus, ObjectStatus)>);
    let replaced: Told = ("replaced", None);
    let status = |from, to| -> Told { ("status", Some((from, to))) };
    let (pending, ready) = (ObjectStatus::Pending, ObjectStatus::Ready);
    let cases = [
        (Ready, (Pending, pending), vec![replaced]),
        (Ready, (Ready, ready), vec![replaced]),
        (Draining, (Draining, ObjectStatus::Draining), vec![replaced]),
        // Clearing an omitted drain is silent, so the status event starts at Pending.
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

#[test]
fn a_snapshot_that_lays_a_row_pending_counts_its_probes_anew() {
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

#[test]
fn a_snapshot_that_lays_its_own_row_pending_over_a_drain_tells_the_status_behind_it() {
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
        let counted = standing.runtime_state().expect("its running state");
        counted.consecutive_failures_increment();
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
        let wanted = [("replaced", None), ("status", left_the_drain)];
        assert_eq!(order, wanted, "a told drain: {told_drain}");
        let laid = registry.get_by_url(A).expect("an object");
        assert!(!Arc::ptr_eq(&standing, &laid), "another object");
        assert_eq!(laid.status(), ObjectStatus::Pending, "the status told");
        let state = laid.runtime_state().expect("its running state");
        assert_eq!(state.consecutive_failures(), 0, "counted anew");
    }
}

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

fn tabled() -> (Replica, Replica, Arc<KvTables>) {
    let tables = Arc::new(KvTables::default());
    let mut standby = Replica::new();
    standby.objects =
        Objects::new(Arc::new(WorkerRegistry::new())).with_kv_tables(Arc::clone(&tables));
    (Replica::new(), standby, tables)
}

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

#[test]
fn a_cut_laid_whole_leaves_a_lane_for_each_row_that_asks_for_events() {
    for (name, lay) in LAYS {
        let (leader, standby, tables) = tabled();
        let lane = |id| tables.holds_lane(id, 0);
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

/// Takes `count` lanes of the model of `like` for rows that no cut names.
fn fill(tables: &KvTables, like: &WorkerRow, count: usize) {
    for id in (0..=u64::MAX).rev().take(count) {
        let id = WorkerId(id);
        let row = WorkerRow { id, ..like.clone() };
        assert!(tables.member(&row).is_none(), "the index has room");
    }
}

#[test]
fn a_cut_frees_each_lane_that_it_ends_before_a_row_takes_one() {
    type Change = fn(&mut WorkerRow);
    let changes: [(&str, Change); 4] = [
        ("events turned off", |row| row.facts.signals.events = false),
        ("another model", |row| {
            row.facts.models = vec!["other".to_owned()];
        }),
        ("a row that another gateway dials", |row| {
            row.facts.reachable_from = Reachability::Gateway(GatewayId(7));
        }),
        ("a new id, and events turned off", |row| {
            row.id = WorkerId(row.id.0 ^ 0x5a5a_5a5a);
            row.facts.signals.events = false;
        }),
    ];
    for ((name, change), (way, lay)) in changes.into_iter().flat_map(|c| LAYS.map(|l| (c, l))) {
        let (leader, standby, tables) = tabled();
        standby.objects.follow_as(GatewayId(8));
        let first = ["http://a:8000", "http://b:8000"];
        for key in first {
            leader.upsert(asking(key, false));
        }
        leader.upsert(asking("http://z:8000", true));
        let mut cut = leader.objects.checkpoint(&leader.store);
        assert!(lay(&standby.objects, &standby.store, cut.clone()));
        fill(&tables, &cut.rows[2], INDEX_WORKERS - 2);
        assert_eq!(tables.lanes(), INDEX_WORKERS - 1, "{way}: {name}");

        for row in &mut cut.rows {
            row.revision += 1;
            if first.contains(&row.facts.key.as_str()) {
                row.facts.signals.events = true;
            } else {
                change(row);
            }
        }
        let asks = [cut.rows[0].id, cut.rows[1].id];
        assert!(lay(&standby.objects, &standby.store, cut));
        let lanes = asks.map(|id| tables.holds_lane(id, 0));
        assert_eq!(lanes, [true, true], "{way}: {name}");
        #[cfg(feature = "controller")]
        assert!(tables.refused_rows().is_empty(), "{way}: {name}");
    }
}

#[test]
fn a_cut_that_builds_a_row_again_keeps_its_lane_and_its_blocks() {
    for (way, lay) in LAYS {
        let (leader, standby, tables) = tabled();
        leader.upsert(asking(A, true));
        let mut cut = leader.objects.checkpoint(&leader.store);
        assert!(lay(&standby.objects, &standby.store, cut.clone()), "{way}");
        let id = cut.rows[0].id;
        let heard = stored_chain(&tables, id, 1, &[1]);
        assert_eq!(heard, BatchOutcome::Applied, "{way}");
        let stood = standby.objects.object_of(id).expect("the row's object");

        cut.rows[0].revision += 1;
        assert!(lay(&standby.objects, &standby.store, cut), "{way}");
        let built = standby.objects.object_of(id).expect("the row's object");
        assert!(!Arc::ptr_eq(&stood, &built), "{way}: built again");
        assert_eq!(tables.indexed_blocks(id, 0), 1, "{way}: the block");
    }
}

/// [`tabled`], with a standby that judges overload by thresholds of its own.
fn judging() -> (Replica, Replica, Arc<KvTables>) {
    let (leader, mut standby, tables) = tabled();
    let defaults = OverloadThresholds {
        waiting_requests: Some(8),
        token_usage: Some(0.8),
    };
    let objects = Objects::new(Arc::new(WorkerRegistry::new()));
    let objects = objects.with_kv_tables(Arc::clone(&tables));
    standby.objects = objects.with_overload_thresholds(defaults);
    (leader, standby, tables)
}

/// Has the row serve `model`, as a card refresh does; its record keeps the model it named.
fn serve(standby: &Replica, id: WorkerId, model: &str) {
    let object = standby.objects.object_of(id).expect("the row's object");
    let registry = standby.objects.registry();
    assert!(registry.refresh_models(&object, vec![ModelCard::new(model)]));
}

#[test]
fn a_cut_gives_a_row_that_it_does_not_build_again_the_lane_it_names() {
    for (way, lay) in LAYS {
        let (leader, standby, tables) = judging();
        leader.upsert(WorkerFacts {
            models: vec!["m".to_owned()],
            ..asking(A, true)
        });
        let cut = leader.objects.checkpoint(&leader.store);
        let (objects, store) = (&standby.objects, &standby.store);
        assert!(lay(objects, store, cut.clone()), "{way}");
        let id = cut.rows[0].id;
        serve(&standby, id, "late");
        assert_eq!(objects.state_overload_switch(store, false, &|| true), 1);
        serve(&standby, id, "m");
        let lane = |model| tables.holds_lane_of(id, Some(model), 0);
        assert_eq!(lane("late"), Some(true), "{way}: under the refreshed model");
        let stood = objects.object_of(id).expect("the row's object");

        assert!(lay(objects, store, cut), "{way}: the same cut");
        let stands = objects.object_of(id).expect("the row's object");
        assert!(Arc::ptr_eq(&stood, &stands), "{way}: not built again");
        assert_eq!(lane("m"), Some(true), "{way}: under the model it names");
        let heard = stored_chain(&tables, id, 1, &[1]);
        assert_eq!(heard, BatchOutcome::Applied, "{way}");
        assert_eq!(tables.indexed_blocks(id, 0), 1, "{way}: the block");
    }
}

/// A card refresh and then an overload switch leave a row's lane under a model that its record
/// does not name.
#[test]
fn a_cut_frees_a_lane_by_the_model_it_stands_under() {
    const Z: &str = "http://z:8000";
    let served = |key: &str, model: &str, events| WorkerFacts {
        models: vec![model.to_owned()],
        ..asking(key, events)
    };
    for (stated, kept) in [("late", true), ("m", false)] {
        for (way, lay) in LAYS {
            let (leader, standby, tables) = judging();
            leader.upsert(served(A, "late", false));
            leader.upsert(served(Z, "m", true));
            let mut cut = leader.objects.checkpoint(&leader.store);
            let (objects, store) = (&standby.objects, &standby.store);
            assert!(lay(objects, store, cut.clone()), "{way}: {stated}");
            let at = |key: &str| cut.rows.iter().position(|row| row.facts.key == key);
            let (first, moved) = (at(A).expect("a row"), at(Z).expect("a row"));
            let (first_id, id) = (cut.rows[first].id, cut.rows[moved].id);

            serve(&standby, id, "late");
            assert!(objects.state_overload_switch(store, false, &|| true) > 0);
            let heard = stored_chain(&tables, id, 1, &[1]);
            assert_eq!(heard, BatchOutcome::Applied, "{way}: {stated}");
            let mut late = cut.rows[moved].clone();
            late.facts.models = vec!["late".to_owned()];
            fill(&tables, &late, INDEX_WORKERS - 1);
            let recorded = objects.row_before(id).expect("the row").facts.models;
            assert_eq!(recorded, ["m"], "the record keeps the first model");

            cut.rows[moved].revision += 1;
            cut.rows[moved].facts.models = vec![stated.to_owned()];
            cut.rows[first].revision += 1;
            cut.rows[first].facts.signals.events = !kept;
            assert!(lay(objects, store, cut), "{way}: {stated}");
            let blocks = tables.indexed_blocks(id, 0);
            let lanes = [first_id, id].map(|id| tables.holds_lane(id, 0));
            let wanted = (usize::from(kept), [!kept, true]);
            assert_eq!((blocks, lanes), wanted, "{way}: {stated}");
        }
    }
}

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

    let held = || {
        let object = standby.object(A).expect("the row's object");
        let registry = standby.objects.registry();
        let object = registry.get(&object).expect("it stands");
        (object.status(), object.kv_engine_id())
    };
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

    assert_eq!(probe(true), moved(pending, ready));
    follow_each();
    assert_eq!(held(), (ready, engine("engine-1")));

    assert_eq!(probe(false), moved(ready, not_ready));
    follow_each();
    assert_eq!(held(), (not_ready, engine("engine-1")));

    // Model a successful id refresh before the adapter receives the passing probe result.
    assert!(leader().refresh_kv_engine_id(engine("engine-2")));
    assert_eq!(probe(true), moved(not_ready, ready));

    let (from, to) = (WorkerStatus::NotReady, WorkerStatus::Ready);
    let relabelled = MembershipChange::Relabelled { id: row };
    let readied = status_change(row, from, to);
    let told = [
        (relabelled, (not_ready, engine("engine-2"))),
        (readied, (ready, engine("engine-2"))),
    ];
    assert_eq!(follow_each(), told);
}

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

#[test]
fn a_holders_store_keeps_no_row_behind_a_build_a_cut_and_a_change() {
    let no_row = |what: &str, replica: &Replica| {
        let store = &replica.store;
        assert_eq!(store.members().len(), 1, "{what}: the member stands");
        assert!(store.all_rows().1.is_empty(), "{what}: no row is kept");
        let stated = replica.objects.all_rows(store).1.len();
        assert_eq!(stated, 1, "{what}: the holder states the row");
    };
    let leader = Replica::new();
    leader.upsert(facts(1, "gold"));
    no_row("a build", &leader);
    leader.upsert(facts(1, "iron"));
    no_row("a change in place", &leader);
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

#[test]
fn a_watch_propagates_published_overload_and_keeps_a_controller_standbys_objects_clear() {
    use smg_worker::health::overload::OverloadThresholds;

    use crate::store::Overload;

    let defaults = OverloadThresholds {
        waiting_requests: Some(8),
        token_usage: Some(0.8),
    };
    let own = Overload {
        waiting_requests: Some(4),
        kv_usage_permille: Some(800),
    };
    let leader = Replica::new();
    leader.upsert(facts(1, "gold"));
    leader.upsert(WorkerFacts {
        key: B.to_owned(),
        engine: B.to_owned(),
        overload: own,
        ..facts(1, "gold")
    });
    let mut cut = leader.objects.checkpoint(&leader.store);
    for row in &mut cut.rows {
        row.status = WorkerStatus::Ready;
        row.overloaded = true;
    }
    let a = cut
        .rows
        .iter()
        .find(|r| r.facts.key == A)
        .expect("row A")
        .id;
    let b = cut
        .rows
        .iter()
        .find(|r| r.facts.key == B)
        .expect("row B")
        .id;

    let standby_reg = Arc::new(WorkerRegistry::<Members>::new());
    let standby = Objects::new(Arc::clone(&standby_reg)).with_overload_thresholds(defaults);
    let standby_store = MemoryStore::new();
    assert!(standby.restore_from(&standby_store, cut.clone()));
    assert_eq!(
        standby_store.told().health(a),
        Some((WorkerStatus::Ready, true))
    );
    assert!(!standby.object_of(a).expect("standby A").is_overloaded());
    assert!(!standby.object_of(b).expect("standby B").is_overloaded());

    let watcher = Replica::new();
    let (store, objects) = (&watcher.store, &watcher.objects);
    assert!(objects.watch_from(store, cut));
    let obj_a = objects.object_of(a).expect("watched A");
    let obj_b = objects.object_of(b).expect("watched B");
    assert!(
        obj_a.is_overloaded(),
        "snapshot sets default-judged overload"
    );
    assert!(
        obj_b.is_overloaded(),
        "snapshot sets own-threshold overload"
    );
    assert_eq!(objects.registry().overloaded_worker_count("m"), 2);

    assert_eq!(objects.state_overload_switch(store, false, &|| false), 0);
    assert!(Arc::ptr_eq(&obj_a, &objects.object_of(a).expect("kept A")));
    assert!(
        !obj_a.is_overloaded(),
        "switch off clears default-judged row"
    );
    assert!(obj_b.is_overloaded(), "switch off keeps own-threshold row");
    assert_eq!(objects.registry().overloaded_worker_count("m"), 1);
    assert_eq!(store.told().health(a), Some((WorkerStatus::Ready, true)));

    let raise_a = MembershipChange::StatusChanged {
        id: a,
        from: WorkerStatus::Ready,
        to: WorkerStatus::Ready,
        overloaded: true,
    };
    assert!(hand(&watcher, 1, raise_a, None));
    assert!(!obj_a.is_overloaded(), "switch off suppresses default veto");

    assert_eq!(objects.state_overload_switch(store, true, &|| false), 0);
    assert!(obj_a.is_overloaded(), "switch on restores stored veto");
    assert_eq!(objects.registry().overloaded_worker_count("m"), 2);

    let clear_a = MembershipChange::StatusChanged {
        id: a,
        from: WorkerStatus::Ready,
        to: WorkerStatus::Ready,
        overloaded: false,
    };
    assert!(hand(&watcher, 1, clear_a, None));
    assert!(!obj_a.is_overloaded(), "clear status lowers watched veto");
    assert_eq!(objects.registry().overloaded_worker_count("m"), 1);

    let mut relabel_b = objects.told_row(store, b).expect("row B");
    relabel_b
        .facts
        .labels
        .insert("tier".to_owned(), "iron".to_owned());
    relabel_b.revision += 1;
    let relabel = MembershipChange::Relabelled { id: b };
    assert!(hand(&watcher, 1, relabel, Some(relabel_b)));
    let next_b = objects.object_of(b).expect("relabelled B");
    assert!(!Arc::ptr_eq(&obj_b, &next_b));
    assert!(next_b.is_overloaded(), "relabel carries published overload");
    assert_eq!(objects.registry().overloaded_worker_count("m"), 1);

    let replaced_b = WorkerRow {
        id: crate::store::identity(B, 2),
        facts: WorkerFacts {
            key: B.to_owned(),
            engine: B.to_owned(),
            overload: own,
            ..facts(2, "iron")
        },
        status: WorkerStatus::Ready,
        overloaded: false,
        revision: 1,
        admitted_at: Instant::now(),
        maker: crate::store::Registrant::Control,
    };
    let next_id = replaced_b.id;
    let replace = MembershipChange::Replaced {
        old: b,
        new: next_id,
    };
    assert!(hand(&watcher, 1, replace, Some(replaced_b)));
    assert!(!objects
        .object_of(next_id)
        .expect("replaced B")
        .is_overloaded());
    assert_eq!(objects.registry().overloaded_worker_count("m"), 0);
}

#[test]
fn a_resnapshot_installs_veto_on_a_newly_discovered_overloaded_worker_before_publication() {
    let leader = Replica::new();
    leader.upsert(facts(1, "gold"));
    let mut cut = leader.objects.checkpoint(&leader.store);
    cut.rows[0].status = WorkerStatus::Ready;
    cut.rows[0].overloaded = true;
    let id = cut.rows[0].id;

    let watcher = Replica::new();
    let (store, objects) = (&watcher.store, &watcher.objects);
    objects.follow_overload();
    assert!(store.watch_handed(cut.clone(), Vec::new()));
    objects.reconcile(&cut.rows, Vec::new(), OldLife::HandsOn);
    let mid = objects.object_of(id).expect("registered object");
    assert_eq!(mid.status(), ObjectStatus::Ready);
    assert!(mid.is_overloaded());
    assert!(
        !mid.is_available(),
        "new overloaded worker must be vetoed before copy_status_dated"
    );
    assert_eq!(objects.registry().overloaded_worker_count("m"), 1);

    objects.copy_status_dated(store, id, Since::anew);
    assert_eq!(mid.status(), ObjectStatus::Ready);
    assert!(mid.is_overloaded());
    assert_eq!(objects.registry().overloaded_worker_count("m"), 1);

    let mut replaced = cut;
    replaced.at.seq += 1;
    replaced.epoch += 1;
    replaced.rows[0].id = crate::store::identity(A, 2);
    replaced.rows[0].facts.incarnation = 2;
    let new_id = replaced.rows[0].id;
    assert!(objects.watch_from(store, replaced));
    let next = objects.object_of(new_id).expect("replaced object");
    assert_eq!(next.status(), ObjectStatus::Ready);
    assert!(next.is_overloaded());
    assert_eq!(objects.registry().overloaded_worker_count("m"), 1);
}

#[test]
fn pausing_followed_overload_clears_vetoes_and_a_resumed_event_restores_all_rows() {
    let leader = Replica::new();
    leader.upsert(facts(1, "gold"));
    leader.upsert(WorkerFacts {
        key: B.to_owned(),
        engine: B.to_owned(),
        ..facts(1, "gold")
    });
    let mut cut = leader.objects.checkpoint(&leader.store);
    for row in &mut cut.rows {
        row.status = WorkerStatus::Ready;
        row.overloaded = row.facts.key == A;
    }
    let a = cut.rows.iter().find(|r| r.facts.key == A).expect("A").id;
    let b = cut.rows.iter().find(|r| r.facts.key == B).expect("B").id;

    let watcher = Replica::new();
    let (store, objects) = (&watcher.store, &watcher.objects);
    assert!(objects.watch_from(store, cut));
    assert!(objects.object_of(a).expect("A").is_overloaded());
    assert!(!objects.object_of(b).expect("B").is_overloaded());
    assert_eq!(objects.registry().overloaded_worker_count("m"), 1);

    objects.pause_followed_overload();
    assert!(!objects.object_of(a).expect("A").is_overloaded());
    assert_eq!(objects.registry().overloaded_worker_count("m"), 0);

    assert_eq!(objects.state_overload_switch(store, false, &|| false), 0);
    assert_eq!(objects.state_overload_switch(store, true, &|| false), 0);
    assert!(
        !objects.object_of(a).expect("A").is_overloaded(),
        "switch toggles while paused must not restore stale vetoes"
    );

    let touch_b = MembershipChange::StatusChanged {
        id: b,
        from: WorkerStatus::Ready,
        to: WorkerStatus::Ready,
        overloaded: false,
    };
    assert!(hand(&watcher, 1, touch_b, None));
    assert!(
        objects.object_of(a).expect("A").is_overloaded(),
        "first resumed tail event restores stored overload on all rows"
    );
    assert!(!objects.object_of(b).expect("B").is_overloaded());
    assert_eq!(objects.registry().overloaded_worker_count("m"), 1);
}

#[test]
fn a_resnapshot_with_a_clear_same_url_predecessor_installs_veto_without_readmitting_open_breaker() {
    let leader = Replica::new();
    leader.upsert(facts(1, "gold"));
    let mut clear_cut = leader.objects.checkpoint(&leader.store);
    clear_cut.rows[0].status = WorkerStatus::Ready;
    clear_cut.rows[0].overloaded = false;
    let old_id = clear_cut.rows[0].id;

    let watcher = Replica::new();
    let (store, objects) = (&watcher.store, &watcher.objects);
    assert!(objects.watch_from(store, clear_cut.clone()));
    let before = objects.object_of(old_id).expect("initial clear worker");
    assert_eq!(before.status(), ObjectStatus::Ready);
    assert!(!before.is_overloaded());
    for _ in 0..CircuitBreakerConfig::default().failure_threshold {
        before.record_circuit_breaker_outcome(false);
    }
    assert_eq!(before.circuit_breaker_state(), CircuitState::Open);

    let mut replaced = clear_cut;
    replaced.at.seq += 1;
    replaced.epoch += 1;
    replaced.rows[0].id = crate::store::identity(A, 2);
    replaced.rows[0].facts.incarnation = 2;
    replaced.rows[0].status = WorkerStatus::Ready;
    replaced.rows[0].overloaded = true;
    let new_id = replaced.rows[0].id;

    let dropped = vec![objects.row_before(old_id).expect("old row")];
    assert!(store.watch_handed(replaced.clone(), dropped));
    objects.reconcile(&replaced.rows, vec![old_id], OldLife::HandsOn);
    let mid = objects.object_of(new_id).expect("replaced object");
    assert_eq!(mid.status(), ObjectStatus::Ready);
    assert!(mid.is_overloaded());
    assert!(!mid.is_available());
    assert_eq!(mid.circuit_breaker_state(), CircuitState::Open);
    assert_eq!(objects.registry().overloaded_worker_count("m"), 1);

    objects.copy_status_dated(store, new_id, Since::anew);
    assert_eq!(mid.status(), ObjectStatus::Ready);
    assert!(mid.is_overloaded());
    assert_eq!(mid.circuit_breaker_state(), CircuitState::Open);
    assert_eq!(objects.registry().overloaded_worker_count("m"), 1);
}

#[cfg(feature = "controller")]
#[test]
fn a_resumed_relabel_installs_veto_on_inherited_runtime_and_leaks_no_pending_state_metric() {
    let leader = Replica::new();
    leader.upsert(facts(1, "gold"));
    let mut cut = leader.objects.checkpoint(&leader.store);
    cut.rows[0].status = WorkerStatus::Ready;
    cut.rows[0].overloaded = true;
    let a = cut.rows[0].id;

    let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();
    metrics::with_local_recorder(&recorder, || {
        let watcher = Replica::new();
        let (store, objects) = (&watcher.store, &watcher.objects);
        assert!(objects.watch_from(store, cut));
        objects.pause_followed_overload();
        let before = objects.object_of(a).expect("A");
        assert_eq!(before.status(), ObjectStatus::Ready);
        assert!(!before.is_overloaded());
        for _ in 0..CircuitBreakerConfig::default().failure_threshold {
            before.record_circuit_breaker_outcome(false);
        }
        assert_eq!(before.circuit_breaker_state(), CircuitState::Open);

        let mut relabel_a = objects.told_row(store, a).expect("row A");
        relabel_a
            .facts
            .labels
            .insert("tier".to_owned(), "iron".to_owned());
        relabel_a.revision += 1;
        let mut before = objects.row_before(a);
        let next_epoch = store.epoch() + 1;
        assert!(store.follow_landed(
            at(1),
            next_epoch,
            MembershipChange::Relabelled { id: a },
            Some(relabel_a.clone()),
            before.as_mut(),
        ));
        assert!(objects.mark_followed_live());
        let built = objects.build(&relabel_a);
        objects.put(&relabel_a, built, OldLife::Ends);

        let mid = objects.object_of(a).expect("relabelled A");
        assert_eq!(mid.status(), ObjectStatus::Ready);
        assert!(mid.is_overloaded());
        assert!(!mid.is_available());
        assert_eq!(mid.circuit_breaker_state(), CircuitState::Open);
        assert_eq!(objects.registry().overloaded_worker_count("m"), 1);

        objects.reconcile_followed_overload(store, true);
        assert_eq!(mid.status(), ObjectStatus::Ready);
        assert!(mid.is_overloaded());
        assert_eq!(mid.circuit_breaker_state(), CircuitState::Open);
        assert_eq!(objects.registry().overloaded_worker_count("m"), 1);

        let rendered = handle.render();
        let state_of = |reason: &str| {
            rendered.lines().find(|line| {
                line.starts_with("smg_worker_state{")
                    && line.contains(A)
                    && line.contains(&format!("reason=\"{reason}\""))
            })
        };
        assert!(
            state_of("pending").is_none_or(|line| line.ends_with(" 0")),
            "pending state gauge must not stay at 1 after resumed relabel:\n{rendered}"
        );
        assert!(
            state_of("overloaded").is_some_and(|line| line.ends_with(" 1")),
            "overloaded state gauge must read 1:\n{rendered}"
        );
    });
}

#[test]
fn a_resumed_relabel_keeps_an_open_circuit_breaker_open_while_installing_veto() {
    let leader = Replica::new();
    leader.upsert(facts(1, "gold"));
    let mut cut = leader.objects.checkpoint(&leader.store);
    cut.rows[0].status = WorkerStatus::Ready;
    cut.rows[0].overloaded = true;
    let a = cut.rows[0].id;

    let watcher = Replica::new();
    let (store, objects) = (&watcher.store, &watcher.objects);
    assert!(objects.watch_from(store, cut));
    objects.pause_followed_overload();

    let before = objects.object_of(a).expect("A");
    assert_eq!(before.status(), ObjectStatus::Ready);
    assert!(!before.is_overloaded());
    for _ in 0..CircuitBreakerConfig::default().failure_threshold {
        before.record_circuit_breaker_outcome(false);
    }
    assert_eq!(before.circuit_breaker_state(), CircuitState::Open);

    let mut relabel_a = objects.told_row(store, a).expect("row A");
    relabel_a
        .facts
        .labels
        .insert("tier".to_owned(), "iron".to_owned());
    relabel_a.revision += 1;
    assert!(hand(
        &watcher,
        1,
        MembershipChange::Relabelled { id: a },
        Some(relabel_a)
    ));

    let after = objects.object_of(a).expect("relabelled A");
    assert_eq!(after.status(), ObjectStatus::Ready);
    assert!(after.is_overloaded());
    assert!(!after.is_available());
    assert_eq!(objects.registry().overloaded_worker_count("m"), 1);
    assert_eq!(
        after.circuit_breaker_state(),
        CircuitState::Open,
        "resumed relabel must not synthesize a Pending->Ready transition that readmits an open breaker"
    );
}

#[cfg(feature = "controller")]
#[test]
fn single_address_move_in_reconcile_publishes_atomically() {
    use std::sync::atomic::{AtomicBool, Ordering};

    for (name, lay) in LAYS {
        let leader = Replica::new();
        leader.upsert(facts(1, "gold"));
        leader.upsert(WorkerFacts {
            key: B.to_owned(),
            engine: B.to_owned(),
            ..facts(1, "gold")
        });
        let base_cut = leader.objects.checkpoint(&leader.store);

        let standby = Arc::new(Replica::new());
        assert!(
            lay(&standby.objects, &standby.store, base_cut.clone()),
            "{name}"
        );
        let moved_row = base_cut
            .rows
            .iter()
            .find(|r| r.facts.key == B)
            .expect("row B")
            .clone();
        let moved_id = moved_row.id;
        let old_b = standby.objects.object_of(moved_id).expect("old B");
        let keep_a = standby
            .objects
            .object_of(
                base_cut
                    .rows
                    .iter()
                    .find(|r| r.facts.key == A)
                    .expect("row A")
                    .id,
            )
            .expect("keep A");

        let moved_url = "http://moved-worker:8080";
        let mut next_rows = base_cut.rows.clone();
        for row in &mut next_rows {
            if row.id == moved_id {
                row.revision += 1;
                row.facts.key = moved_url.to_owned();
                row.facts.engine = moved_url.to_owned();
            }
        }
        let move_cut = StoreCheckpoint {
            at: Position {
                seq: base_cut.at.seq + 1,
                term: base_cut.at.term,
            },
            epoch: base_cut.epoch + 1,
            rows: next_rows,
        };

        let hook_ran = Arc::new(AtomicBool::new(false));
        let hook_ran_copy = Arc::clone(&hook_ran);
        let standby_in_hook = Arc::clone(&standby);
        let keep_a_copy = Arc::clone(&keep_a);
        let old_b_copy = Arc::clone(&old_b);
        let _hook = Objects::<Members>::on_after_end_for_test(move |ended_id| {
            if ended_id != moved_id {
                return;
            }
            hook_ran_copy.store(true, Ordering::SeqCst);
            let fleet = standby_in_hook.objects.registry().global_generation();
            assert_eq!(
                fleet.members().len(),
                2,
                "{name}: address move must not publish an intermediate fleet missing the moved worker"
            );
            assert!(fleet.members().iter().any(|w| Arc::ptr_eq(w, &keep_a_copy)));
            assert!(fleet.members().iter().any(|w| Arc::ptr_eq(w, &old_b_copy)));
        });

        assert!(lay(&standby.objects, &standby.store, move_cut), "{name}");
        assert!(hook_ran.load(Ordering::SeqCst), "{name}: end hook must run");
        let after = standby.objects.registry().global_generation();
        assert_eq!(after.members().len(), 2, "{name}: final fleet");
        assert!(after.members().iter().any(|w| w.url() == A));
        assert!(after.members().iter().any(|w| w.url() == moved_url));
    }
}
