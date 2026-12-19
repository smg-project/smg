use std::{
    cell::Cell,
    thread,
    time::{Duration, Instant},
};

use smg_worker::{
    health::port::{HealthSink, ProbeAnswer},
    identity::builder::BasicWorkerBuilder,
    registry::{event::WorkerEvent, WorkerRegistry},
};

use super::{
    super::{
        super::object::status,
        write::tests::{facts, A},
    },
    *,
};
use crate::{
    engine::view::Role,
    service::replication::{Event, Log},
    store::{
        identity, HealthPolicy, Journal, LeadWord, MembershipChange, Registrant, WorkerFacts,
        WorkerStatus,
    },
    worker_host::Members,
};

/// A leader's holder over a store: its objects lead their rows' status.
/// One row, registered through the holder.
struct Leader {
    store: MemoryStore,
    objects: Objects<Members>,
    row: WorkerId,
    id: ObjectId,
    revision: u64,
}

/// The registration of [`Leader`]'s row under `tier`, with both check thresholds.
fn stated(incarnation: u64, tier: &str, failure: u32, success: u32) -> WorkerFacts {
    WorkerFacts {
        health: HealthPolicy {
            failure_threshold: failure,
            success_threshold: success,
            ..HealthPolicy::default()
        },
        ..facts(incarnation, tier)
    }
}

impl Leader {
    /// A row each probe moves.
    fn new() -> Self {
        Self::with(1, 1)
    }

    fn with(failure: u32, success: u32) -> Self {
        Self::over(MemoryStore::default(), failure, success)
    }

    /// The same over `store`; a case that reads the store's journal hands a journaled one.
    fn over(store: MemoryStore, failure: u32, success: u32) -> Self {
        let objects: Objects<Members> = Objects::new(Arc::new(WorkerRegistry::new()));
        let facts = stated(1, "gold", failure, success);
        let change = objects.upsert(&store, facts, Registrant::Control);
        let row = change.expect("registered").id();
        let id = objects.object(row).expect("the object");
        let revision = objects.registry().get(&id).expect("it stands").revision();
        Self {
            store,
            objects,
            row,
            id,
            revision,
        }
    }

    /// One probe through the registry's state machine, as the health adapter hands it on.
    fn probe(&self, passed: bool) -> ProbeAnswer {
        let registry = self.objects.registry().as_ref();
        let launched = registry.get(&self.id).expect("it stands").status();
        HealthSink::probe_outcome(registry, &self.id, passed, self.revision, launched)
    }

    /// The tell behind a probe that moved the object; the table still holds the status it left.
    fn tell(&self, leads: bool) -> HealthWrite {
        let table = self
            .objects
            .told_row_under(&self.store, A)
            .expect("the row stands");
        let object = self.objects.registry().get(&self.id).expect("it stands");
        let moved = (status(table.status), object.status());
        self.objects
            .tell_status(&self.store, &self.id, self.revision, moved, &|| leads)
    }

    /// The status the table holds under the key, then its object's.
    fn statuses(&self) -> (Option<WorkerStatus>, Option<ObjectStatus>) {
        let table = self
            .objects
            .told_row_under(&self.store, A)
            .map(|row| row.status);
        let object = self.objects.registry().get_by_url(A);
        (table, object.map(|object| object.status()))
    }
}

/// Stand `row`'s worker object in `to` and tell `store`, as a probe's verdict leaves the two, for a
/// case that runs no probe.
pub(crate) fn stand<G: Generation>(
    objects: &Objects<G>,
    store: &MemoryStore,
    row: WorkerId,
    to: WorkerStatus,
) {
    let id = objects.object(row).expect("the row's object");
    let registry = objects.registry();
    let revision = registry.get(&id).expect("it stands").revision();
    let moved = registry.apply_if_revision(&id, revision, |_| ((), Some(status(to))));
    let moved = moved.and_then(|((), moved)| moved);
    let moved = moved.unwrap_or_else(|| (status(to), status(to)));
    let told = objects.tell_status(store, &id, revision, moved, &|| true);
    assert!(told.stands().is_some(), "the store took the status");
}

fn both(stands: WorkerStatus) -> (Option<WorkerStatus>, Option<ObjectStatus>) {
    (Some(stands), Some(status(stands)))
}

/// A tell under a word that says no writes nothing, and the object takes the table's status again.
/// One that finds the table at the object's status tells nothing.
#[test]
fn a_tell_writes_where_the_writer_leads_and_the_table_differs() {
    let leader = Leader::new();
    assert!(matches!(leader.probe(true), ProbeAnswer::Moved { .. }));
    let epoch = leader.store.epoch();
    assert_eq!(leader.tell(false), HealthWrite::Stale);
    let back = both(WorkerStatus::Pending);
    assert_eq!((leader.statuses(), leader.store.epoch()), (back, epoch));
    assert!(matches!(leader.probe(true), ProbeAnswer::Moved { .. }));
    assert!(leader.tell(true).moved().is_some());
    assert_eq!(leader.store.epoch(), epoch + 1);
    assert_eq!(leader.tell(true), HealthWrite::Stood(WorkerStatus::Ready));
    assert_eq!(leader.store.epoch(), epoch + 1, "a status that stands");
}

/// A connect signal and a drain write the object and tell the store in one turn of its lock: both
/// agree on return. A ready or draining object stands at a connect signal; a drain moves any other.
#[test]
fn a_doors_connect_signal_and_its_drain_write_the_object_and_tell_the_store() {
    let leader = Leader::new();
    let (store, objects, row) = (&leader.store, &leader.objects, leader.row);
    objects.connect_row(store, row, 1);
    assert_eq!(leader.statuses(), both(WorkerStatus::Ready));
    let epoch = store.epoch();
    objects.connect_row(store, row, 1);
    assert_eq!(store.epoch(), epoch, "a ready object stands");
    assert!(objects.drain_row(store, row, 1));
    assert_eq!(leader.statuses(), both(WorkerStatus::Draining));
    let epoch = store.epoch();
    objects.connect_row(store, row, 1);
    assert!(
        !objects.drain_row(store, row, 1),
        "a draining object stands"
    );
    assert_eq!(leader.statuses(), both(WorkerStatus::Draining));
    assert_eq!(store.epoch(), epoch);
}

/// A door's status write names the revision it read the row at. Where the row left it, or no object
/// stands for the row, nothing moves and the store is told nothing.
#[test]
fn a_status_write_at_a_revision_the_row_left_moves_nothing() {
    let leader = Leader::new();
    let (store, objects, row) = (&leader.store, &leader.objects, leader.row);
    let epoch = store.epoch();
    objects.connect_row(store, row, 2);
    assert!(!objects.drain_row(store, row, 2));
    let absent = identity(A, 9);
    objects.connect_row(store, absent, 1);
    assert!(!objects.drain_row(store, absent, 1));
    assert_eq!(leader.statuses(), both(WorkerStatus::Pending));
    assert_eq!(store.epoch(), epoch);
}

/// A writer's word of its lead that holds for `asks` asks, then says no.
fn holds_for(asks: usize) -> impl Fn() -> bool {
    let left = Cell::new(asks);
    move || left.replace(left.get().saturating_sub(1)) > 0
}

/// A word that says no under the object's lock (its first ask) or the store's lock (its second)
/// writes no status, moves no object and leaves the epoch; one that holds for both writes.
#[test]
fn a_connect_signal_and_a_drain_write_nothing_once_their_writers_word_turns() {
    let leader = Leader::new();
    let (store, objects, row) = (&leader.store, &leader.objects, leader.row);
    let epoch = store.epoch();
    for asks in [0, 1] {
        objects.connect_row_under(store, row, 1, LeadWord::of(&holds_for(asks)));
        let drained = objects.drain_row_under(store, row, 1, LeadWord::of(&holds_for(asks)));
        assert!(!drained, "a word that holds for {asks} asks");
        let stands = (leader.statuses(), store.epoch());
        assert_eq!(stands, (both(WorkerStatus::Pending), epoch), "{asks}");
    }
    objects.connect_row_under(store, row, 1, LeadWord::of(&holds_for(2)));
    assert_eq!(leader.statuses(), both(WorkerStatus::Ready));
    assert!(objects.drain_row_under(store, row, 1, LeadWord::of(&holds_for(2))));
    assert_eq!(leader.statuses(), both(WorkerStatus::Draining));
    assert_eq!(store.epoch(), epoch + 2);
}

/// A connect signal counts the object's probes anew as it readies it:
/// a failure counted before the signal is not counted behind it.
#[test]
fn a_connect_signal_counts_the_objects_probes_anew() {
    let leader = Leader::with(2, 2);
    let pending = ProbeAnswer::Stood(ObjectStatus::Pending);
    assert_eq!(leader.probe(false), pending);
    leader.objects.connect_row(&leader.store, leader.row, 1);
    let ready = ProbeAnswer::Stood(ObjectStatus::Ready);
    assert_eq!(leader.probe(false), ready, "one failure of two");
    assert!(matches!(leader.probe(false), ProbeAnswer::Moved { .. }));
}

/// A connect signal on an object that stands leaves its counters with
/// it: a failure counted before the signal still counts behind it.
#[test]
fn a_connect_signal_on_an_object_that_stands_keeps_its_count() {
    let leader = Leader::with(2, 2);
    let (store, objects, row) = (&leader.store, &leader.objects, leader.row);
    objects.connect_row(store, row, 1);
    let ready = ProbeAnswer::Stood(ObjectStatus::Ready);
    assert_eq!(leader.probe(false), ready, "one failure of two");
    objects.connect_row(store, row, 1);
    let second = leader.probe(false);
    assert!(matches!(second, ProbeAnswer::Moved { .. }), "{second:?}");
}

/// Where no row stands, a tell the store takes no word of takes its driver's move back only where
/// the object still stands in the moved status; here it moved again, so nothing is taken back.
#[test]
fn a_refused_tell_behind_a_second_move_takes_nothing_back() {
    let leader = Leader::new();
    assert!(matches!(leader.probe(true), ProbeAnswer::Moved { .. }));
    let first = (ObjectStatus::Pending, ObjectStatus::Ready);
    assert!(matches!(leader.probe(false), ProbeAnswer::Moved { .. }));
    // A removal around the holder: its object stands a while yet.
    let before = leader.objects.read_row(leader.row).expect("the row");
    leader.store.remove_handed(before).expect("removed");
    let (store, objects) = (&leader.store, &leader.objects);
    let told = objects.tell_status(store, &leader.id, leader.revision, first, &|| true);
    assert_eq!(told, HealthWrite::NoRow);
    let stands = objects
        .registry()
        .get(&leader.id)
        .map(|object| object.status());
    assert_eq!(stands, Some(ObjectStatus::NotReady), "the later move");
}

/// A row changed in place keeps its object's status: the registry lays the new object in the
/// standing one's place with its running state, and the holder tells the store that status.
#[test]
fn a_row_laid_in_place_tells_the_status_its_object_took() {
    let log = Arc::new(Log::new(16));
    let journal: Arc<dyn Journal> = Arc::<Log>::clone(&log);
    let leader = Leader::over(MemoryStore::journaled(journal), 1, 1);
    assert!(matches!(leader.probe(true), ProbeAnswer::Moved { .. }));
    let mark = log.head();
    let relabelled = stated(1, "iron", 1, 1);
    let change = leader
        .objects
        .upsert(&leader.store, relabelled, Registrant::Control);
    assert_eq!(
        change,
        Some(MembershipChange::Relabelled { id: leader.row })
    );
    assert_eq!(leader.statuses(), both(WorkerStatus::Ready));
    let mut tail = Vec::new();
    log.read(mark, Log::BATCH, &mut tail)
        .expect("the journal's log holds the mark");
    let told = MembershipChange::StatusChanged {
        id: leader.row,
        from: WorkerStatus::Pending,
        to: WorkerStatus::Ready,
        overloaded: false,
    };
    let tail: Vec<_> = tail
        .into_iter()
        .filter_map(|entry| match entry.event {
            Event::Member { change, .. } => Some(change),
            Event::Status {
                id,
                from,
                to,
                overloaded,
                ..
            } => Some(MembershipChange::StatusChanged {
                id,
                from,
                to,
                overloaded,
            }),
            Event::Term | Event::Generation { .. } | Event::RateLimits { .. } => None,
        })
        .collect();
    assert_eq!(
        tail,
        [MembershipChange::Relabelled { id: leader.row }, told]
    );
}

/// A key's next life starts in the status its worker object stood in,
/// by the rule every writer decides by, and the new object takes it:
/// here a move the table was not told.
#[test]
fn a_keys_next_life_starts_in_the_status_its_object_stood_in() {
    let leader = Leader::new();
    assert!(matches!(leader.probe(true), ProbeAnswer::Moved { .. }));
    let trails = (Some(WorkerStatus::Pending), Some(ObjectStatus::Ready));
    assert_eq!(leader.statuses(), trails);
    let next = stated(2, "gold", 1, 1);
    let change = leader
        .objects
        .upsert(&leader.store, next, Registrant::Control);
    let replaced = MembershipChange::Replaced {
        old: leader.row,
        new: identity(A, 2),
    };
    assert_eq!(change, Some(replaced));
    assert_eq!(leader.statuses(), both(WorkerStatus::Ready));
}

/// A next life of the same worker keeps its status with no step between: the new object takes the
/// standing one's place and running state, and the rule hands that status on; no status is told.
#[test]
fn a_next_life_of_the_same_worker_keeps_its_status_and_no_status_is_told() {
    let leader = Leader::new();
    assert!(matches!(leader.probe(true), ProbeAnswer::Moved { .. }));
    let mut events = leader.objects.registry().subscribe_events();
    let next = stated(2, "gold", 1, 1);
    let change = leader
        .objects
        .upsert(&leader.store, next, Registrant::Control);
    assert!(matches!(change, Some(MembershipChange::Replaced { .. })));
    assert_eq!(leader.statuses(), both(WorkerStatus::Ready));
    let mut told = Vec::new();
    while let Ok(event) = events.try_recv() {
        told.push(match event {
            WorkerEvent::Registered { .. } => "registered",
            WorkerEvent::Replaced { .. } => "replaced",
            WorkerEvent::Removed { .. } => "removed",
            WorkerEvent::StatusChanged { .. } => "status",
        });
    }
    assert_eq!(told, ["replaced"]);
}

/// [`Leader`]'s key registered again as another worker (the role moved): the store's rule starts it
/// pending.
fn another_worker(leader: &Leader, failure: u32, success: u32) {
    let another = WorkerFacts {
        role: Role::Decode,
        ..stated(2, "gold", failure, success)
    };
    let change = leader
        .objects
        .upsert(&leader.store, another, Registrant::Control);
    assert!(matches!(change, Some(MembershipChange::Replaced { .. })));
    assert_eq!(leader.statuses(), both(WorkerStatus::Pending));
}

/// One probe of the object now under [`Leader`]'s address, launched at its own revision and status.
fn probe_now(leader: &Leader, passed: bool) -> ProbeAnswer {
    let registry = leader.objects.registry().as_ref();
    let laid = registry.get(&leader.id).expect("the address's object");
    let (revision, launched) = (laid.revision(), laid.status());
    HealthSink::probe_outcome(registry, &leader.id, passed, revision, launched)
}

/// A key's next life as another worker starts pending with zero counts. A probe launched at the old
/// life is stale; the next life's first passing probe readies it.
#[test]
fn another_workers_next_life_counts_its_probes_anew() {
    let leader = Leader::with(3, 2);
    for _ in 0..4 {
        leader.probe(true);
    }
    assert_eq!(leader.statuses().1, Some(ObjectStatus::Ready));
    another_worker(&leader, 3, 2);
    assert_eq!(leader.probe(true), ProbeAnswer::Stale, "of the old life");
    assert_eq!(counts(&leader), (0, 0, 0), "counts reset for the next life");
    let pending = ObjectStatus::Pending;
    let readied = ProbeAnswer::Moved {
        old: pending,
        new: ObjectStatus::Ready,
    };
    assert_eq!(probe_now(&leader, true), readied);
}

/// A next life (another worker) starts the pending-probe budget anew: under a failure threshold of
/// one a pending worker fails at its tenth probe; the next life stays pending at its first.
#[test]
fn a_next_life_behind_a_spent_budget_of_pending_probes_starts_it_anew() {
    let leader = Leader::with(1, 2);
    for _ in 0..10 {
        leader.probe(false);
    }
    assert_eq!(leader.statuses().1, Some(ObjectStatus::Failed));
    another_worker(&leader, 1, 2);
    let stood = ProbeAnswer::Stood(ObjectStatus::Pending);
    assert_eq!(probe_now(&leader, false), stood);
}

/// Run `inside` between the two writes of [`Leader`]'s key laid as another worker
/// ([`another_worker`]): after the store writes the next life's row, before the registry replaces
/// the object. The put's first write of the holder's entries waits on a read of them, so the case
/// holds one and the lay stands there. `inside` runs once the store's epoch has moved; the lay has
/// ended when this returns.
fn inside_another_workers_lay<T>(
    leader: &Leader,
    (failure, success): (u32, u32),
    inside: impl FnOnce() -> T,
) -> T {
    let another = WorkerFacts {
        role: Role::Decode,
        ..stated(2, "gold", failure, success)
    };
    let written = leader.store.epoch();
    thread::scope(|scope| {
        let entries = leader.objects.held.read();
        let lay = scope.spawn(move || {
            leader
                .objects
                .upsert(&leader.store, another, Registrant::Control)
        });
        let deadline = Instant::now() + Duration::from_secs(30);
        while leader.store.epoch() == written {
            assert!(Instant::now() < deadline, "the store took no row");
            thread::yield_now();
        }
        let answer = inside();
        drop(entries);
        let change = lay.join().expect("the lay ended");
        assert!(matches!(change, Some(MembershipChange::Replaced { .. })));
        answer
    })
}

/// The probe counts of the object under [`Leader`]'s address: failures in a row, passes in a row,
/// pending probes. The running state gives its passes by a step alone: the case steps once, and
/// resets where that was the first.
fn counts(leader: &Leader) -> (usize, usize, usize) {
    let registry = leader.objects.registry();
    let laid = registry.get(&leader.id).expect("the address's object");
    let state = laid.runtime_state().expect("its running state");
    let passes = state.consecutive_successes_increment() - 1;
    if passes == 0 {
        state.consecutive_successes_reset();
    }
    let (failures, probes) = (state.consecutive_failures(), state.total_pending_probes());
    (failures, passes, probes)
}

/// A pass of the old life between a next life's two writes counts on the standing (ready) object,
/// not for the next life: the registry's write resets the counts and lays pending in one lock hold.
#[test]
fn a_pass_of_the_old_life_between_a_next_lifes_two_writes_is_not_counted_for_it() {
    let leader = Leader::with(3, 2);
    for _ in 0..4 {
        leader.probe(true);
    }
    let (pending, ready) = (ObjectStatus::Pending, ObjectStatus::Ready);
    let passed = inside_another_workers_lay(&leader, (3, 2), || leader.probe(true));
    assert_eq!(passed, ProbeAnswer::Stood(ready), "counted where it stood");
    assert_eq!(leader.statuses(), both(WorkerStatus::Pending));
    assert_eq!(counts(&leader), (0, 0, 0), "behind the replacement");
    let readied = ProbeAnswer::Moved {
        old: pending,
        new: ready,
    };
    assert_eq!(probe_now(&leader, true), readied);
}

/// A pass of the old life between the two writes (success threshold one) leaves the standing object
/// ready, yet the registry tells one replacement and no status: the next life reads pending.
#[test]
fn a_next_life_that_starts_pending_is_told_by_one_replacement_and_no_status() {
    let leader = Leader::new();
    assert!(matches!(leader.probe(true), ProbeAnswer::Moved { .. }));
    let mut events = leader.objects.registry().subscribe_events();
    let (pending, ready) = (ObjectStatus::Pending, ObjectStatus::Ready);
    let readied = ProbeAnswer::Moved {
        old: pending,
        new: ready,
    };
    let passed = inside_another_workers_lay(&leader, (1, 1), || leader.probe(true));
    assert_eq!(passed, ProbeAnswer::Stood(ready), "where it stood");
    assert_eq!(leader.statuses(), both(WorkerStatus::Pending));
    assert_eq!(counts(&leader), (0, 0, 0), "behind the replacement");
    let mut told = Vec::new();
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
    assert_eq!(probe_now(&leader, true), readied, "by a probe of its own");
}

/// Since when the status of [`Leader`]'s object has stood, as a controller's snapshot is handed it;
/// None where the object stands in another status than the one the holder dated last.
fn since(leader: &Leader) -> Option<Instant> {
    let read = leader.objects.read_object(leader.row, |_, dated| dated);
    read.expect("the row's object").map(|(_, since)| since)
}

/// The status [`Leader`]'s object stands in is dated no earlier than `from` and no later than this
/// read; returns that instant.
fn dated_from(leader: &Leader, from: Instant) -> Instant {
    let at = since(leader).expect("the status the object stands in is dated");
    assert!(from <= at && at <= Instant::now(), "{at:?} from {from:?}");
    at
}

#[test]
fn a_rows_first_lay_dates_the_status_its_object_was_built_in() {
    let before = Instant::now();
    let leader = Leader::new();
    assert_eq!(leader.statuses(), both(WorkerStatus::Pending));
    dated_from(&leader, before);
}

/// An object laid over one that another writer left under the URL takes its status at the
/// registry's write. No tell follows a new row's lay, so the lay itself dates that status.
#[test]
fn an_object_laid_over_another_writers_is_dated_behind_the_registrys_write() {
    let objects: Objects<Members> = Objects::new(Arc::new(WorkerRegistry::new()));
    let registry = objects.registry();
    let left: Arc<dyn Worker> = Arc::new(<BasicWorkerBuilder>::new(A).build());
    let id = registry.register(Arc::clone(&left)).expect("a free URL");
    let readied = |_: &Arc<dyn Worker>| ((), Some(ObjectStatus::Ready));
    let stood = registry.apply_if_revision(&id, left.revision(), readied);
    assert!(stood.is_some(), "the other writer's object stands");
    let lays = Instant::now();
    let store = MemoryStore::default();
    let change = objects.upsert(&store, stated(1, "gold", 1, 1), Registrant::Control);
    let row = change.expect("registered").id();
    let read = objects.read_object(row, |object, dated| (object.status(), dated));
    let (status, dated) = read.expect("the row's object");
    assert_eq!(status, ObjectStatus::Ready, "handed on by the registry");
    let (of, since) = dated.expect("the status the object stands in is dated");
    assert!(of == status && lays <= since, "{of:?} since {since:?}");
}

/// A probe's verdict moves the object in the registry's state machine and the tell behind it dates
/// the status; between the two a reader is told no time, never that of the status left.
#[test]
fn a_probes_verdict_is_dated_by_the_tell_behind_it() {
    let leader = Leader::new();
    let moves = Instant::now();
    assert!(matches!(leader.probe(true), ProbeAnswer::Moved { .. }));
    assert_eq!(since(&leader), None, "a move under way");
    assert!(leader.tell(true).moved().is_some());
    dated_from(&leader, moves);
}

/// A connect signal and a drain each date the status they move the object to, behind the move.
#[test]
fn a_connect_signal_and_a_drain_each_date_the_status_they_move_to() {
    let leader = Leader::new();
    let (store, objects, row) = (&leader.store, &leader.objects, leader.row);
    let connects = Instant::now();
    objects.connect_row(store, row, 1);
    let ready = dated_from(&leader, connects);
    let drains = Instant::now();
    assert!(objects.drain_row(store, row, 1));
    let draining = dated_from(&leader, drains);
    assert!(ready <= draining);
}

/// A told status laid on the object is dated at the lay: the path of a replica that follows its
/// leader's log.
#[test]
fn a_told_status_laid_on_the_object_is_dated_at_its_lay() {
    let leader = Leader::new();
    let (store, objects, row) = (&leader.store, &leader.objects, leader.row);
    // The leader's word, as the table holds it ahead of the copy.
    assert!(store.set_status(row, WorkerStatus::Ready, 1).is_some());
    let lays = Instant::now();
    objects.copy_status(store, row);
    assert_eq!(leader.statuses(), both(WorkerStatus::Ready));
    dated_from(&leader, lays);
}

/// A move that is taken back dates nothing: the store took no word of a verdict, the object goes
/// back to the status its row holds, and the time that status stood stands on.
#[test]
fn a_move_that_is_taken_back_leaves_the_time_that_stood() {
    let before = Instant::now();
    let leader = Leader::new();
    let laid = dated_from(&leader, before);
    assert!(matches!(leader.probe(true), ProbeAnswer::Moved { .. }));
    assert_eq!(since(&leader), None, "a move under way");
    assert_eq!(leader.tell(false), HealthWrite::Stale);
    assert_eq!(leader.statuses(), both(WorkerStatus::Pending));
    assert_eq!(since(&leader), Some(laid));
}

/// A status write that leaves the status as it stood moves no time: a connect signal on a ready
/// object, a tell of the standing status, a copy of the table's status, a probe that moves nothing.
#[test]
fn a_status_write_that_leaves_the_status_as_it_stood_moves_no_time() {
    let leader = Leader::with(2, 2);
    let (store, objects, row) = (&leader.store, &leader.objects, leader.row);
    objects.connect_row(store, row, 1);
    let ready = since(&leader).expect("dated at the connect signal");
    // A write that dated anew would read an instant behind this wait.
    thread::sleep(Duration::from_millis(2));
    objects.connect_row(store, row, 1);
    assert_eq!(leader.tell(true), HealthWrite::Stood(WorkerStatus::Ready));
    objects.copy_status(store, row);
    let stood = ProbeAnswer::Stood(ObjectStatus::Ready);
    assert_eq!(leader.probe(false), stood, "one failure of two");
    assert_eq!(since(&leader), Some(ready));
}
