use std::{
    cell::{Cell, RefCell},
    collections::BTreeMap,
    sync::Arc,
};

use parking_lot::Mutex;
use smg_worker::{
    identity::basic::Worker,
    registry::{WorkerId as ObjectId, WorkerRegistry},
};

use super::*;
use crate::{
    engine::view::Role,
    store::{
        identity,
        tests::pins::{pin_of, pinned},
        Journal, LeadWord, Position, WorkerStatus,
    },
    worker_host::{Members, SoleLead},
};

pub(crate) const A: &str = "http://a:8000";
pub(crate) const B: &str = "http://b:8000";

/// What a journal was told of each membership write: the change, the
/// row it left and the row it took out.
pub(crate) type Member = (MembershipChange, Option<WorkerRow>, Option<WorkerRow>);

/// What a journal was told of each status write: the row's id, the
/// status it left, the one it took and the models it serves.
pub(crate) type Status = (WorkerId, WorkerStatus, WorkerStatus, Arc<[String]>);

/// One event of a journal as a follower is handed it: the change, and
/// the row a membership write left.
pub(crate) type Heard = (MembershipChange, Option<WorkerRow>);

/// One word of a journal: a membership write or a status write.
#[derive(Clone)]
enum Word {
    Member(Box<Member>),
    Status(Status),
}

/// A journal that keeps what it was told of the membership, in the
/// order it was told, and where the row its last membership write took
/// out stood when it was told.
#[derive(Default)]
struct Told(Mutex<Vec<Word>>, Mutex<Option<usize>>);

impl Journal for Told {
    fn member(
        &self,
        _: Option<Position>,
        _: Option<u64>,
        _: u64,
        change: MembershipChange,
        row: Option<&WorkerRow>,
        left: Option<&WorkerRow>,
    ) -> bool {
        let hook = TELLING.with(|held| held.borrow_mut().take());
        if let Some(hook) = hook {
            hook();
        }
        let word = Word::Member(Box::new((change, row.cloned(), left.cloned())));
        self.0.lock().push(word);
        *self.1.lock() = left.map(|left| std::ptr::from_ref(left).addr());
        true
    }

    fn status(
        &self,
        _: Option<Position>,
        _: Option<u64>,
        _: u64,
        id: WorkerId,
        from: WorkerStatus,
        to: WorkerStatus,
        _: bool,
        models: Arc<[String]>,
    ) -> bool {
        self.0.lock().push(Word::Status((id, from, to, models)));
        true
    }

    fn generation(&self, _: Option<Position>, _: u64) {}

    fn term_rose(&self, _: u64) {}

    fn term_followed(&self, _: Position) {}

    fn head(&self) -> Position {
        Position::default()
    }

    fn followed(&self) -> Option<u64> {
        None
    }

    fn led(&self) -> Option<u64> {
        // It keeps no log, so it tracks no take.
        None
    }

    fn restart(&self, _: Position) -> bool {
        true
    }

    fn released(&self) {
        let hook = LET_GO.with(|held| held.borrow_mut().take());
        if let Some(hook) = hook {
            hook();
        }
    }
}

/// What [`on_let_go`] and [`on_telling`] keep for the journal to run.
type Hook = Box<dyn FnOnce()>;

thread_local! {
    static LET_GO: RefCell<Option<Hook>> = const { RefCell::new(None) };
    static TELLING: RefCell<Option<Hook>> = const { RefCell::new(None) };
}

/// `hook` runs once on this thread, where the next write of a
/// [`Replica`]'s store has let its locks go: behind a cut's write too,
/// ahead of the holder's lay. It is taken out first: a write the hook
/// itself makes meets none.
pub(crate) fn on_let_go(hook: impl FnOnce() + 'static) {
    LET_GO.with(|held| *held.borrow_mut() = Some(Box::new(hook)));
}

/// `hook` runs once on this thread, where the journal of a [`Replica`]'s
/// store is told its next membership write, ahead of the word it keeps.
/// It is taken out first, as [`on_let_go`]'s is.
pub(crate) fn on_telling(hook: impl FnOnce() + 'static) {
    TELLING.with(|held| *held.borrow_mut() = Some(Box::new(hook)));
}

/// A removal of the row under `url` whose journal unwinds, and what the
/// unwinding leaves. `removal` is handed the row. `behind` the row's
/// leave, the journal unwinds where the store's write has let its locks
/// go: the table holds the row no more, neither the registry nor the
/// holder holds an object for it, and the registry told that one leave.
/// Ahead of the leave, the journal unwinds at its telling: the table
/// holds the row, the same object stands under the same id, and the
/// registry told no event. Behind both, the fault that reaches the caller
/// is the journal's, the holder's turn is free, and each other row's
/// object stands as it stood: the store, the holder and the registry hold
/// those and no other.
pub(crate) fn a_removal_unwinds(
    replica: &Replica,
    url: &str,
    behind: bool,
    removal: &dyn Fn(&WorkerRow),
) {
    use std::panic::{catch_unwind, panic_any, AssertUnwindSafe};

    use smg_worker::registry::event::WorkerEvent;
    use tokio::sync::broadcast::error::TryRecvError;

    let (store, objects) = (&replica.store, &replica.objects);
    let registry = objects.registry();
    let row = replica.one_row(url);
    let under = replica.object(url).expect("the object stands");
    let object = registry.get(&under).expect("it stands");
    let stood = registry.get_all_with_ids();
    let mut events = registry.subscribe_events();
    // The journal's fault is a number: 1 behind the leave, 0 ahead of it.
    let fault = u8::from(behind);
    if behind {
        on_let_go(move || panic_any(fault));
    } else {
        on_telling(move || panic_any(fault));
    }
    let caught = catch_unwind(AssertUnwindSafe(|| removal(&row))).expect_err("it unwound");
    assert_eq!(caught.downcast_ref(), Some(&fault), "the journal's fault");
    assert!(!objects.turn.is_locked(), "the turn is let go");
    // The object's end returned, or the row stands: counted out.
    assert!(!objects.leaving(), "the removal is counted out");
    let told = events.try_recv();
    if behind {
        assert_eq!(
            objects.told_row(store, row.id),
            None,
            "the store took the row"
        );
        assert!(registry.get(&under).is_none(), "no object in the registry");
        assert_eq!(objects.object(row.id), None, "and none in the holder");
        let Ok(WorkerEvent::Removed {
            worker_id, worker, ..
        }) = told
        else {
            panic!("the registry told no leave");
        };
        assert_eq!(worker_id, under, "the leave of the row's object");
        assert!(Arc::ptr_eq(&worker, &object), "the object that left");
    } else {
        assert_eq!(
            objects.told_row(store, row.id).as_ref(),
            Some(&row),
            "the row stands"
        );
        assert_eq!(objects.object(row.id).as_ref(), Some(&under), "its entry");
        assert!(matches!(told, Err(TryRecvError::Empty)), "no event told");
    }
    assert!(matches!(events.try_recv(), Err(TryRecvError::Empty)));
    // Every object but the one of a row that left stands as it stood.
    let stand = stood.iter().filter(|(id, _)| !behind || *id != under);
    let count = stand.clone().count();
    for (id, stood) in stand {
        let now = registry.get(id);
        assert!(now.is_some_and(|now| Arc::ptr_eq(&now, stood)), "{url}");
    }
    assert_eq!(registry.len(), count, "the registry holds no other");
    assert_eq!(objects.len(), count, "an entry an object");
    assert_eq!(objects.all_rows(store).1.len(), count, "a row an object");
}

/// A replica as a controller keeps one: a journaled store, and a holder
/// whose objects lead their rows' status.
pub(crate) struct Replica {
    pub(crate) store: MemoryStore,
    pub(crate) objects: Objects<Members>,
    told: Arc<Told>,
}

impl Replica {
    pub(crate) fn new() -> Self {
        let told = Arc::new(Told::default());
        Self {
            store: MemoryStore::journaled(Arc::clone(&told) as _),
            objects: Objects::new(Arc::new(WorkerRegistry::new())),
            told,
        }
    }

    /// A host that tells no entry, as a gateway keeps one: the same
    /// holder over a store with no journal.
    pub(crate) fn untold() -> Self {
        Self {
            store: MemoryStore::default(),
            ..Self::new()
        }
    }

    pub(crate) fn upsert(&self, facts: WorkerFacts) -> Option<MembershipChange> {
        self.objects.upsert(&self.store, facts, Registrant::Control)
    }

    /// The replica's store and holder shared, as a health adapter holds
    /// them, and a reading of each event its journal was told: in the
    /// order it was told and as a follower is handed one, a membership
    /// write with the row it left and a status write with none.
    pub(crate) fn shared(
        self,
    ) -> (
        Arc<MemoryStore>,
        Arc<Objects<Members>>,
        impl Fn() -> Vec<Heard>,
    ) {
        let told = self.told;
        let heard = move || -> Vec<Heard> {
            let words = told.0.lock();
            let events = words.iter().map(|word| match word {
                Word::Member(member) => (member.0, member.1.clone()),
                Word::Status(status) => {
                    let &(id, from, to, _) = status;
                    (
                        MembershipChange::StatusChanged {
                            id,
                            from,
                            to,
                            overloaded: false,
                        },
                        None,
                    )
                }
            });
            events.collect()
        };
        (Arc::new(self.store), Arc::new(self.objects), heard)
    }

    /// The last membership write as the journal was told it: a status
    /// write is another word ([`Self::statuses`]).
    pub(crate) fn last(&self) -> Member {
        let told = self.told.0.lock();
        let last = told.iter().rev().find_map(|word| match word {
            Word::Member(member) => Some(Member::clone(member)),
            Word::Status(_) => None,
        });
        last.expect("a membership write was told")
    }

    /// Each status write as the journal was told it, in its order.
    pub(crate) fn statuses(&self) -> Vec<Status> {
        let told = self.told.0.lock();
        let statuses = told.iter().filter_map(|word| match word {
            Word::Status(status) => Some(status.clone()),
            Word::Member(_) => None,
        });
        statuses.collect()
    }

    /// The row the journal's words state last of the row `id`: the row
    /// the last membership write about it left, with each status told
    /// of it since laid over it. A write about another row says nothing
    /// of this one. A status write tells no row: it names the status
    /// the row left, which is the one the journal last told of it, and
    /// the models the row serves.
    fn stated(&self, id: WorkerId) -> Option<WorkerRow> {
        let mut stated: Option<WorkerRow> = None;
        for word in self.told.0.lock().iter() {
            match word {
                Word::Member(member) => match member.0 {
                    // The key's next life took this row out.
                    MembershipChange::Replaced { old, .. } if old == id => stated = None,
                    change if change.id() == id => stated.clone_from(&member.1),
                    _ => {}
                },
                Word::Status((told, from, to, models)) if *told == id => {
                    let Some(row) = stated.as_mut() else {
                        continue;
                    };
                    assert_eq!(row.status, *from, "the status the journal last told");
                    assert_eq!(
                        row.facts.models[..],
                        models[..],
                        "a status names its models"
                    );
                    row.status = *to;
                }
                Word::Status(_) => {}
            }
        }
        stated
    }

    /// Where the row the last membership write took out stood when the
    /// journal was told it.
    fn took_at(&self) -> Option<usize> {
        *self.told.1.lock()
    }

    pub(crate) fn object(&self, url: &str) -> Option<ObjectId> {
        self.objects.registry().get_id_by_url(url)
    }

    /// The row under `url` where the journal's last word of it, the object
    /// and the table agree on it, each fact and the status. The journal
    /// is told the row the write handed, which the object read back
    /// states, and the table takes it. A status told since is the
    /// journal's word of the row's status ([`Self::stated`]).
    pub(crate) fn one_row(&self, url: &str) -> WorkerRow {
        let table = self
            .objects
            .told_row_under(&self.store, url)
            .expect("the table holds the row");
        let told = self.stated(table.id);
        let object = self.object(url).expect("the object stands");
        let read = self.objects.row_of(&object).expect("the object's row");
        assert_eq!(told.as_ref(), Some(&read), "the journal against the object");
        assert_eq!(table, read, "the table against the object");
        table
    }
}

/// A registration that states what an object holds and what stands
/// beside it.
pub(crate) fn facts(incarnation: u64, tier: &str) -> WorkerFacts {
    WorkerFacts {
        key: A.to_owned(),
        engine: A.to_owned(),
        incarnation,
        models: vec!["m".to_owned(), "n".to_owned()],
        dp_size: 1,
        labels: BTreeMap::from([("tier".to_owned(), tier.to_owned())]),
        zone: Some("z".to_owned()),
        vision: true,
        max_running: Some(8),
        priority: -3,
        ..WorkerFacts::default()
    }
}

/// Have `objects` lay each row `store` kept that no object of its was
/// built from: a row written around the holder, by a door that keeps
/// what it lays. The holder's pass over a cut's rows runs over those
/// rows and, for a member the holder wrote itself, over the row the
/// holder states: the store keeps none of it. In the holder's turn.
pub(crate) fn lay_standing<G: Generation>(objects: &Objects<G>, store: &MemoryStore) {
    // The holder's own rows first: its cut takes the turn.
    let (_, stated) = objects.all_rows(store);
    let (_, mut rows) = store.all_rows();
    let kept: Vec<WorkerId> = rows.iter().map(|row| row.id).collect();
    let stated = stated.into_iter();
    rows.extend(stated.filter(|row| !kept.contains(&row.id)));
    let _turn = objects.turn.lock();
    let ends = OldLife::Ends;
    objects.reconcile(&rows, objects.dropped_by(&rows), ends);
}

/// Have `store` keep each row its holder wrote, as a store written with
/// no holder keeps its rows: the holder's own cut is laid whole by the
/// door that keeps what it lays, a watch's snapshot
/// ([`MemoryStore::watch_from`]). A case calls it ahead of its writes
/// around the holder where it reads those writes back off the store. The
/// cases' road decides a write over the row the store kept, and the
/// store keeps none of a member its holder wrote.
pub(crate) fn keep_rows<G: Generation>(objects: &Objects<G>, store: &MemoryStore) {
    let cut = objects.checkpoint(store);
    assert!(store.watch_from(cut), "the store takes its holder's cut");
}

/// The cases' road to a store's table writes what the holder's write
/// calls write. One registration, its refresh in place, a patch, a
/// connect signal, the key's next life and a removal go through a
/// holder. The same six go through the cases' road of a second store.
/// The holder states the rows the road's table holds, and the two
/// journals were told the same.
#[test]
fn the_cases_road_writes_a_table_as_the_holders_write_calls_do() {
    let replica = Replica::new();
    let (held, objects) = (&replica.store, &replica.objects);
    let told = Arc::new(Told::default());
    let alone = MemoryStore::journaled(Arc::clone(&told) as _);
    // A row but for the instant it was admitted at: each store reads
    // its own clock.
    let plain = |row: &WorkerRow| {
        let row = row.clone();
        (row.id, row.facts, row.status, row.revision, row.maker)
    };
    // A membership word by its change and its two rows, and a status
    // word as it was told: the holder hands its object's models, the
    // road hands none, and both journals are told one list.
    let words = |told: &Told| {
        let told = told.0.lock();
        let word = |word: &Word| match word {
            Word::Member(member) => {
                let (change, row, left) = &**member;
                let (row, left) = (row.as_ref().map(plain), left.as_ref().map(plain));
                (Some((*change, row, left)), None)
            }
            Word::Status(status) => (None, Some(status.clone())),
        };
        told.iter().map(word).collect::<Vec<_>>()
    };
    let same = || {
        let rows = |rows: Vec<WorkerRow>| rows.iter().map(plain).collect::<Vec<_>>();
        let (by_holder, by_road) = (objects.all_rows(held).1, alone.all_rows().1);
        assert_eq!(rows(by_holder), rows(by_road), "the holder's rows");
        assert_eq!(words(&replica.told), words(&told), "the two journals");
    };
    let maker = Registrant::Control;
    // A new key, then its refresh in place.
    for tier in ["gold", "iron"] {
        let by_holder = objects.upsert(held, facts(1, tier), maker.clone());
        let by_road = alone.upsert_by(facts(1, tier), maker.clone());
        assert_eq!(by_holder, Some(by_road));
        same();
    }
    // A patch at the row's revision.
    let id = identity(A, 1);
    let revision = objects.read_row(id).expect("the row").revision;
    let patch = WorkerPatch {
        priority: Some(7),
        ..WorkerPatch::default()
    };
    let by_holder = objects.patch(held, id, patch.clone(), revision);
    assert_eq!(by_holder, alone.patch(id, patch, revision));
    same();
    // A status: the holder's connect signal, and the road's ready.
    let revision = objects.read_row(id).expect("the row").revision;
    objects.connect_row(held, id, revision);
    let by_road = alone.set_status(id, WorkerStatus::Ready, revision);
    assert!(by_road.is_some(), "the status moved");
    same();
    // The key's next life, then its removal.
    let by_holder = objects.upsert(held, facts(2, "iron"), maker.clone());
    assert_eq!(by_holder, Some(alone.upsert_by(facts(2, "iron"), maker)));
    same();
    let next = identity(A, 2);
    let revision = objects
        .read_row(next)
        .expect("the next life's row")
        .revision;
    assert_eq!(
        objects.remove(held, next, revision),
        alone.remove(next, revision)
    );
    same();
    assert_eq!(told.0.lock().len(), 6, "each write was told once");
}

/// Each write of a row is decided over the objects: the object stands
/// when the write returns, and the journal, the table
/// and the object state one row. A row changed in place keeps its
/// object's id in the registry, a patch moves the facts it names alone,
/// a key's next life takes its row another id and keeps its object's
/// place in the registry, and a removal takes the object out.
#[test]
fn a_write_of_a_row_leaves_its_object_standing_and_one_row_in_three_places() {
    let replica = Replica::new();
    let (store, objects) = (&replica.store, &replica.objects);
    // A new key.
    let first = identity(A, 1);
    let change = replica.upsert(facts(1, "gold"));
    assert_eq!(change, Some(MembershipChange::Registered { id: first }));
    let row = replica.one_row(A);
    let registered = (first, 1, WorkerStatus::Pending, &facts(1, "gold"));
    assert_eq!((row.id, row.revision, row.status, &row.facts), registered);
    let object = replica.object(A);
    // The row's own incarnation: in place, under the object's id.
    let change = replica.upsert(facts(1, "iron"));
    assert_eq!(change, Some(MembershipChange::Relabelled { id: first }));
    let relabelled = replica.one_row(A);
    assert_eq!(
        (relabelled.revision, &relabelled.facts),
        (2, &facts(1, "iron"))
    );
    assert_eq!(replica.object(A), object, "the same place in the registry");
    // A patch: the fact it names, and no other.
    let patch = WorkerPatch {
        priority: Some(7),
        ..WorkerPatch::default()
    };
    let change = objects.patch(store, first, patch, 2);
    assert_eq!(change, Some(MembershipChange::Relabelled { id: first }));
    let patched = replica.one_row(A);
    let moved = WorkerFacts {
        priority: 7,
        ..facts(1, "iron")
    };
    assert_eq!((patched.revision, &patched.facts), (3, &moved));
    assert_eq!(patched.admitted_at, row.admitted_at, "the row's own life");
    // Another incarnation: the key's next life. Its row takes another id,
    // and its object the old life's place in the registry.
    let second = identity(A, 2);
    let change = replica.upsert(facts(2, "iron"));
    let replaced = MembershipChange::Replaced {
        old: first,
        new: second,
    };
    assert_eq!(change, Some(replaced));
    let next = replica.one_row(A);
    assert_eq!((next.id, next.revision), (second, 1));
    assert_eq!(
        replica.last().2,
        Some(patched),
        "the row the write took out"
    );
    assert_eq!(replica.object(A), object, "the old life's place");
    assert_eq!(objects.len(), 1, "the old life's entry left");
    // A removal: the object is out when the write returns.
    let change = objects.remove(store, second, 1);
    assert_eq!(change, Some(MembershipChange::Removed { id: second }));
    assert_eq!((replica.object(A), objects.read_row_under(A)), (None, None));
    let (told, left, took) = replica.last();
    assert_eq!(told, MembershipChange::Removed { id: second });
    assert_eq!((left, took), (None, Some(next)));
}

/// The status of a row a write leaves is its object's word. A key's
/// next life takes the status its ready worker stood in, a draining
/// worker's starts pending, and so does another worker's. The journal,
/// the table and the object say the same status.
#[test]
fn a_keys_next_life_is_handed_the_status_its_worker_stood_in() {
    type State = fn(&mut WorkerFacts);
    let lives: [(WorkerStatus, State, WorkerStatus); 3] = [
        (WorkerStatus::Ready, |_| {}, WorkerStatus::Ready),
        (WorkerStatus::Draining, |_| {}, WorkerStatus::Pending),
        (
            WorkerStatus::Ready,
            |facts| facts.role = Role::Decode,
            WorkerStatus::Pending,
        ),
    ];
    for (stood, state, handed) in lives {
        let replica = Replica::new();
        let (store, objects) = (&replica.store, &replica.objects);
        let id = replica.upsert(facts(1, "gold")).expect("registered").id();
        // The status moves by the holder's own entries: a connect
        // signal, a drain. The object leads, and the table is told.
        objects.connect_row(store, id, 1);
        if stood == WorkerStatus::Draining {
            assert!(objects.drain_row(store, id, 1), "the row drains");
        }
        let mut next = facts(2, "gold");
        state(&mut next);
        replica.upsert(next).expect("the next life");
        let row = replica.one_row(A);
        assert_eq!(row.status, handed, "behind a row that stood {stood:?}");
    }
}

/// A status moves by its own event alone: a row changed in place keeps
/// the status the table holds, whatever its decided row says. A key's
/// next life starts in the status its decided row states: the one the
/// holder's rule handed on from the object. The old life it takes out
/// is told in the status the table held, whatever the handed row says.
#[test]
fn a_row_in_place_keeps_the_tables_status_and_a_next_life_takes_its_rows() {
    let replica = Replica::new();
    let store = &replica.store;
    let id = replica.upsert(facts(1, "gold")).expect("registered").id();
    replica.objects.connect_row(store, id, 1);
    // In place, decided over a row that still reads pending.
    let stale = replica
        .objects
        .told_row_under(store, A)
        .map(|row| WorkerRow {
            status: WorkerStatus::Pending,
            revision: 2,
            ..row
        });
    // The same reading is the row before of the next life: the store
    // keeps no row of a member its holder wrote.
    let mut standing = stale.clone();
    let relabelled = MembershipChange::Relabelled { id };
    let mut before = replica.objects.read_row_under(A);
    assert!(store.follow_objects(relabelled, stale, Some(1), before.as_mut(), None));
    let status = |id: WorkerId| store.told().status(id);
    assert_eq!(status(id), Some(WorkerStatus::Ready));
    // The next life, decided over that same reading.
    let now = Instant::now();
    let (change, next) = WorkerRow::laid_over(
        facts(2, "gold"),
        standing.as_ref(),
        Registrant::Control,
        now,
    );
    assert_eq!(next.status, WorkerStatus::Pending, "as the holder read it");
    assert!(store.follow_objects(change, Some(next), Some(2), standing.as_mut(), None));
    assert_eq!(status(id), None, "the old life left");
    assert_eq!(status(change.id()), Some(WorkerStatus::Pending));
    let (_, laid, left) = replica.last();
    assert_eq!(laid.map(|row| row.status), Some(WorkerStatus::Pending));
    assert_eq!(left.map(|row| row.status), Some(WorkerStatus::Ready));
}

/// The row a holder's write takes out is told as the holder handed it:
/// the journal is told that very row, with the status the table held
/// laid over it. So a removal reads as draining only where the log
/// told a drain. Behind the journal's word the store takes the facts out
/// of the handed row, for the key it files as gone.
#[test]
fn a_row_a_write_takes_out_is_told_as_handed_in_the_status_the_table_holds() {
    let replica = Replica::new();
    let store = &replica.store;
    let id = replica.upsert(facts(1, "gold")).expect("registered").id();
    replica.objects.connect_row(store, id, 1);
    // The holder's read of a row whose object drains ahead of the log.
    let mut read = replica
        .objects
        .told_row_under(store, A)
        .map(|row| WorkerRow {
            status: WorkerStatus::Draining,
            ..row
        });
    let stood = replica.objects.told_row_under(store, A);
    let handed = read.as_ref().map(|row| std::ptr::from_ref(row).addr());
    let removed = MembershipChange::Removed { id };
    assert!(store.follow_objects(removed, None, Some(1), read.as_mut(), None));
    assert_eq!(replica.took_at(), handed, "the handed row itself");
    let (_, _, left) = replica.last();
    assert_eq!(left, stood, "the handed row, in the table's status");
    let told = left.map(|row| row.status);
    assert_eq!(told, Some(WorkerStatus::Ready), "the table's status");
    let kept = read.map(|row| row.facts);
    assert_eq!(kept, Some(WorkerFacts::default()), "its facts were taken");
}

/// Two readers of one row. Another writer of the registry sets the
/// object's models behind its build, as a gateway's refresh does. A
/// read of the row states the models the object serves now. The row
/// before a write states the models the row stated, and differs from
/// the read in nothing else. The removal and the key's next life behind
/// the refresh hand the store that row, and the journal is told it.
#[test]
fn a_write_behind_a_refresh_hands_the_row_as_it_was_stated() {
    for next_life in [false, true] {
        let replica = Replica::new();
        let (store, objects) = (&replica.store, &replica.objects);
        let id = replica.upsert(facts(1, "gold")).expect("registered").id();
        refresh(&replica);
        let read = objects.row(id).expect("the row");
        assert_eq!(read.facts.models, ["m", "late"], "as the object serves");
        let before = objects.row_before(id).expect("the row before");
        assert_eq!(before.facts, facts(1, "gold"), "as the row stated");
        let stated = WorkerFacts {
            models: before.facts.models.clone(),
            ..read.facts.clone()
        };
        let apart = WorkerRow {
            facts: stated,
            ..read
        };
        assert_eq!(apart, before, "the models alone tell the two apart");
        if next_life {
            replica.upsert(facts(2, "gold")).expect("the next life");
        } else {
            objects.remove(store, id, 1).expect("removed");
        }
        let (_, _, left) = replica.last();
        assert_eq!(left, Some(before), "the journal is told the row as stated");
    }
}

/// A gateway's refresh grows a worker's cards, and the worker's key then
/// registers again with the facts it first stated. The next life is the
/// worker it was, by the models its row stated: its session pins follow
/// to the new id.
#[test]
fn a_keys_next_life_behind_a_refresh_is_the_worker_it_was() {
    let replica = Replica::untold();
    let store = &replica.store;
    let first = replica.upsert(facts(1, "gold")).expect("registered").id();
    pinned(store, 11, first);
    refresh(&replica);
    replica.upsert(facts(2, "gold")).expect("the next life");
    assert_eq!(pin_of(store, 11), Some(identity(A, 2)), "the pin followed");
}

/// A worker with refreshed cards is removed and its key registers again
/// inside the absence. The key was filed as gone under the facts its row
/// stated, so the registration is the worker it was and takes its pins.
#[test]
fn a_key_that_left_behind_a_refresh_returns_as_the_worker_it_was() {
    let replica = Replica::untold();
    let (store, objects) = (&replica.store, &replica.objects);
    let first = replica.upsert(facts(1, "gold")).expect("registered").id();
    pinned(store, 11, first);
    refresh(&replica);
    objects.remove(store, first, 1).expect("removed");
    assert_eq!(pin_of(store, 11), Some(first), "the pin stands on file");
    replica.upsert(facts(2, "gold")).expect("registered again");
    assert_eq!(pin_of(store, 11), Some(identity(A, 2)), "and follows");
}

/// A watch's snapshot drops a worker with refreshed cards, and the key
/// registers again inside the absence. The holder handed the store the
/// dropped row with the models its row stated, so the key was filed as
/// gone under them: the registration is the worker it was and takes its
/// pins.
#[test]
fn a_key_a_cut_dropped_behind_a_refresh_returns_as_the_worker_it_was() {
    let replica = Replica::untold();
    let (store, objects) = (&replica.store, &replica.objects);
    let first = replica.upsert(facts(1, "gold")).expect("registered").id();
    pinned(store, 11, first);
    refresh(&replica);
    let mut cut = objects.checkpoint(store);
    cut.rows.clear();
    assert!(objects.watch_from(store, cut), "the cut is laid");
    assert_eq!(pin_of(store, 11), Some(first), "the pin stands on file");
    replica.upsert(facts(2, "gold")).expect("registered again");
    assert_eq!(pin_of(store, 11), Some(identity(A, 2)), "and follows");
}

/// A gateway's refresh takes a model off a worker's cards and writes no
/// row. The patch behind it writes the row that states the cards, and
/// the stages are told the model its worker left: the write reads the
/// models the row before stated.
#[test]
fn a_patch_behind_a_refresh_tells_the_stages_the_model_its_worker_left() {
    use crate::{
        document::{AppliedSpec, PolicySpec},
        engine::{
            view::{Candidate, RequestFacts},
            Scorer, TieBand,
        },
        stages::{Lifecycle, StageRegistry},
        tracking::lease::Membership,
    };

    #[derive(Debug)]
    struct Heard(Arc<Mutex<Vec<String>>>);

    impl Lifecycle for Heard {
        fn on_membership(&self, change: &Membership<'_>) {
            if let Membership::Left { models, .. } = change {
                self.0.lock().extend(models.iter().cloned());
            }
        }
    }

    impl Scorer for Heard {
        fn name(&self) -> &'static str {
            "heard"
        }

        fn score(
            &self,
            _: &RequestFacts<'_>,
            _: &[Candidate],
            _: &[u32],
            out: &mut [f32],
        ) -> TieBand {
            out.fill(0.0);
            TieBand::NORMALIZED
        }
    }

    let replica = Replica::untold();
    let (store, objects) = (&replica.store, &replica.objects);
    let left = Arc::new(Mutex::new(Vec::new()));
    let mut catalog = StageRegistry::builtin();
    let heard = Arc::clone(&left);
    catalog
        .scorer("heard", move || Box::new(Heard(Arc::clone(&heard))))
        .expect("a free name");
    let text = r#"{"apiVersion":"smg.policy/v1","generation":1,
        "profiles":{"p":{"score":["heard"],"pick":"best"}},
        "bindings":[{"match":{"model":"*"},"profile":"p"}]}"#;
    let document: PolicySpec = serde_json::from_str(text).expect("a policy document");
    let spec = AppliedSpec::validate_in(&document, &catalog, &[]).expect("a generation");
    store.apply(spec).expect("above the unbound start");
    let id = replica.upsert(facts(1, "gold")).expect("registered").id();
    refresh(&replica);
    let patch = WorkerPatch {
        priority: Some(7),
        ..WorkerPatch::default()
    };
    objects.patch(store, id, patch, 1).expect("patched");
    assert_eq!(*left.lock(), ["n"], "the model the refresh took off");
}

/// A host with no journal tells no entry. A gateway's refresh of a
/// worker's models sets a fact of its object behind the build, and the
/// row before states the models its row stated: the key's next life and
/// the removal behind a refresh are taken.
#[test]
fn a_host_that_tells_no_entry_takes_a_write_behind_a_refresh() {
    let replica = Replica::untold();
    let (store, objects) = (&replica.store, &replica.objects);
    let first = replica.upsert(facts(1, "gold")).expect("registered").id();
    refresh(&replica);
    let second = identity(A, 2);
    let replaced = MembershipChange::Replaced {
        old: first,
        new: second,
    };
    assert_eq!(replica.upsert(facts(2, "gold")), Some(replaced));
    refresh(&replica);
    let removed = MembershipChange::Removed { id: second };
    assert_eq!(objects.remove(store, second, 1), Some(removed));
    assert_eq!((replica.object(A), store.holds(second)), (None, false));
}

/// A status is told with the models its object serves and with no row:
/// the holder reads them off the object under the hold that reads the
/// status. A row whose models change in place tells its next status
/// with the new ones, and the status told before it stands as it was
/// told.
#[test]
fn a_status_is_told_with_the_models_its_object_serves_at_the_write() {
    let replica = Replica::new();
    let (store, objects) = (&replica.store, &replica.objects);
    let id = replica.upsert(facts(1, "gold")).expect("registered").id();
    objects.connect_row(store, id, 1);
    let (pending, ready) = (WorkerStatus::Pending, WorkerStatus::Ready);
    let served: Arc<[String]> = facts(1, "gold").models.into();
    let first = (id, pending, ready, served);
    assert_eq!(replica.statuses(), std::slice::from_ref(&first));
    // The row's models change in place: its object serves the new ones.
    let narrower = WorkerFacts {
        models: vec!["m".to_owned()],
        ..facts(1, "gold")
    };
    let change = replica.upsert(narrower);
    assert_eq!(change, Some(MembershipChange::Relabelled { id }));
    assert!(objects.drain_row(store, id, 2), "the row drains");
    let second = (id, ready, WorkerStatus::Draining, ["m".to_owned()].into());
    assert_eq!(replica.statuses(), [first, second]);
    assert_eq!(replica.one_row(A).status, WorkerStatus::Draining);
}

/// The list a holder hands with a status is the very list the journal
/// is told: where one is handed, the store copies no model under its
/// lock.
#[test]
fn a_status_tells_the_journal_the_very_list_its_holder_handed() {
    let replica = Replica::new();
    let id = replica.upsert(facts(1, "gold")).expect("registered").id();
    let handed: Arc<[String]> = facts(1, "gold").models.into();
    let (ready, word) = (WorkerStatus::Ready, LeadWord::FREE);
    let told = replica
        .store
        .status_told(id, ready, 1, word, Some(Arc::clone(&handed)));
    assert!(told.moved().is_some(), "the store took the status");
    let statuses = replica.statuses();
    let [(.., models)] = statuses.as_slice() else {
        panic!("one status was told: {statuses:?}");
    };
    assert!(Arc::ptr_eq(models, &handed), "the handed list itself");
}

/// A host with no journal tells no entry: its holder hands its store no
/// models with a status. A status behind a refresh of the worker's
/// models is taken.
#[test]
fn a_host_that_tells_no_entry_takes_a_status_behind_a_refresh() {
    let replica = Replica::untold();
    let (store, objects) = (&replica.store, &replica.objects);
    let id = replica.upsert(facts(1, "gold")).expect("registered").id();
    refresh(&replica);
    objects.connect_row(store, id, 1);
    let status = store.told().status(id);
    assert_eq!(status, Some(WorkerStatus::Ready));
}

/// A health loop reads a worker's KV engine id again and sets it on the
/// object ahead of the row's write. Inside that window the row a holder
/// reads back states the new id among its labels, which no write has
/// told. A removal, a key's next life and a cut that drops the row are
/// taken there: the store holds a handed row to its id, its key and its
/// revision alone.
#[test]
fn a_write_behind_a_moved_engine_id_is_taken() {
    for write in ["a removal", "a next life", "a cut"] {
        let replica = Replica::untold();
        let (store, objects) = (&replica.store, &replica.objects);
        let id = replica.upsert(facts(1, "gold")).expect("registered").id();
        let object = replica.object(A).expect("the object stands");
        let worker = objects.registry().get(&object).expect("the worker");
        assert!(worker.refresh_kv_engine_id(Some("engine-2".to_string())));
        let before = objects.row_before(id).expect("the row before");
        assert_ne!(before.facts.labels, facts(1, "gold").labels, "{write}");
        match write {
            "a removal" => assert!(objects.remove(store, id, 1).is_some(), "{write}"),
            "a next life" => assert!(replica.upsert(facts(2, "gold")).is_some(), "{write}"),
            _ => {
                let mut cut = objects.checkpoint(store);
                cut.rows.clear();
                assert!(objects.restore_from(store, cut), "{write}");
            }
        }
        assert!(!store.holds(id), "{write}: the row left");
    }
}

/// [`facts`] of the first life, whose row states `engine_id` as its
/// worker's KV transfer engine id where one is given.
fn engine_facts(engine_id: Option<&str>) -> WorkerFacts {
    let mut stated = facts(1, "gold");
    let label = engine_id.map(|id| ("kv_engine_id".to_owned(), id.to_owned()));
    stated.labels.extend(label);
    stated
}

/// The object that stands under `A` in `replica`'s registry.
fn standing(replica: &Replica) -> Arc<dyn Worker> {
    let object = replica.object(A).expect("the object stands");
    let registry = replica.objects.registry();
    registry.get(&object).expect("the worker")
}

/// One write over the row `id` of `replica` that changes the row in place
/// and states the id in force: a patch of one fact, which reads the row
/// back off the object, or a registration that states the row's own id.
fn written_in_place(replica: &Replica, id: WorkerId, write: &str) {
    let moved = WorkerPatch {
        priority: Some(7),
        ..WorkerPatch::default()
    };
    let written = match write {
        "a patch" => replica.objects.patch(&replica.store, id, moved, 1),
        _ => replica.upsert(WorkerFacts {
            priority: 7,
            ..engine_facts(Some("engine-1"))
        }),
    };
    assert!(written.is_some(), "{write}: the store takes it");
}

/// A health loop's re-read of a worker's KV transfer engine id did not
/// complete, so its object is marked: the next probe that passes reads
/// the id again. A write that changes the row in place lays another
/// object in the standing one's place, and that object keeps the mark, a
/// patch and a registration alike. A key's next life starts from its own
/// registration, with no re-read owed.
#[test]
fn a_write_in_a_rows_life_keeps_the_mark_of_a_re_read_still_owed() {
    for write in ["a patch", "a registration in place", "a next life"] {
        let replica = Replica::new();
        let registered = replica.upsert(engine_facts(Some("engine-1")));
        let id = registered.expect("registered").id();
        let stood = standing(&replica);
        stood.set_kv_engine_id_confirmed(false);
        if write == "a next life" {
            let next = WorkerFacts {
                incarnation: 2,
                ..engine_facts(Some("engine-1"))
            };
            assert!(replica.upsert(next).is_some(), "{write}");
        } else {
            written_in_place(&replica, id, write);
        }
        let laid = standing(&replica);
        assert!(!Arc::ptr_eq(&stood, &laid), "{write}: another object");
        let owed = !laid.kv_engine_id_confirmed();
        assert_eq!(owed, write != "a next life", "{write}");
    }
}

/// A probe launched on the standing object may read the id behind a
/// write's lay. Where the row the write leaves states the id in force,
/// the object laid shares the standing object's state. So what the probe
/// reads reaches it, a re-read that completes there is owed no more, and
/// the tell behind the next probe that passes writes the row with the id.
#[test]
fn an_engine_id_read_behind_a_writes_lay_reaches_the_object_laid() {
    for write in ["a patch", "a registration in place"] {
        let replica = Replica::new();
        let (store, objects) = (&replica.store, &replica.objects);
        let registered = replica.upsert(engine_facts(Some("engine-1")));
        let stood = standing(&replica);
        stood.set_kv_engine_id_confirmed(false);
        written_in_place(&replica, registered.expect("registered").id(), write);
        // The re-read completes behind the lay, on the object it holds.
        let read = Some("engine-2".to_owned());
        assert!(stood.refresh_kv_engine_id(read.clone()), "{write}");
        stood.set_kv_engine_id_confirmed(true);
        let laid = standing(&replica);
        assert_eq!(laid.kv_engine_id(), read, "{write}: on the object laid");
        assert!(laid.kv_engine_id_confirmed(), "{write}: owed no more");
        // The probe that passes next tells it.
        let (object, probed) = (replica.object(A).expect("its id"), laid.revision());
        let told = objects.tell_engine_id(store, &object, probed, SoleLead::TERM);
        assert!(told.is_some_and(|built| built != probed), "{write}: told");
        let row = replica.last().1.expect("the row the tell left");
        let stated = row.facts.labels.get("kv_engine_id");
        assert_eq!(stated, read.as_ref(), "{write}: as the engine reported");
    }
}

/// A write whose row states another id than the one in force, or none, is
/// its writer's word: the object laid holds the row's id in a state of
/// its own. It takes the mark as it stands at the lay, so its next probe
/// that passes reads the engine again. What a probe of the object that
/// stood reads or confirms behind the lay does not reach it.
#[test]
fn a_write_that_states_another_engine_id_stands_and_carries_the_mark() {
    for stated in [Some("engine-9"), None] {
        let replica = Replica::new();
        let registered = replica.upsert(engine_facts(Some("engine-1")));
        registered.expect("registered");
        let stood = standing(&replica);
        stood.set_kv_engine_id_confirmed(false);
        let written = replica.upsert(engine_facts(stated));
        assert!(written.is_some(), "{stated:?}: the store takes it");
        assert!(stood.refresh_kv_engine_id(Some("engine-2".to_owned())));
        stood.set_kv_engine_id_confirmed(true);
        let laid = standing(&replica);
        assert_eq!(laid.kv_engine_id().as_deref(), stated, "its writer's word");
        assert!(!laid.kv_engine_id_confirmed(), "{stated:?}: still owed");
    }
}

/// A health loop read a worker's engine id again, and no row states it
/// yet. A write whose row states the id the object was built with, as a
/// patch that read its row ahead of the loop's read does, or none, lays
/// an object with the row's id in a state of its own. The id the loop
/// read leaves with the object that stood, so the object laid is marked:
/// its next probe that passes reads the engine again.
#[test]
fn a_write_over_an_untold_engine_id_leaves_the_engines_read_owed() {
    for stated in [Some("engine-1"), None] {
        let replica = Replica::new();
        let registered = replica.upsert(engine_facts(Some("engine-1")));
        registered.expect("registered");
        let stood = standing(&replica);
        // The loop's re-read completed: its id is in force and confirmed.
        assert!(stood.refresh_kv_engine_id(Some("engine-2".to_owned())));
        stood.set_kv_engine_id_confirmed(true);
        let written = replica.upsert(WorkerFacts {
            priority: 7,
            ..engine_facts(stated)
        });
        assert!(written.is_some(), "{stated:?}: the store takes it");
        let laid = standing(&replica);
        assert!(!Arc::ptr_eq(&stood, &laid), "{stated:?}: another object");
        assert_eq!(laid.kv_engine_id().as_deref(), stated, "its writer's word");
        assert!(
            !laid.kv_engine_id_confirmed(),
            "{stated:?}: the read is owed"
        );
    }
}

/// Another writer of the registry sets the models of the object under
/// `A` behind its build.
pub(crate) fn refresh(replica: &Replica) {
    let registry = replica.objects.registry();
    let object = replica.object(A).expect("the object stands");
    let worker = registry.get(&object).expect("the worker");
    let card = openai_protocol::model_card::ModelCard::new;
    assert!(registry.refresh_models(&worker, vec![card("m"), card("late")]));
}

/// A patch and a removal are guarded by the revision the object was
/// built at: under another, and under an id no object stands for, they
/// write nothing and tell nothing.
#[test]
fn a_patch_or_a_removal_under_another_revision_writes_nothing() {
    let replica = Replica::new();
    let (store, objects) = (&replica.store, &replica.objects);
    let id = replica.upsert(facts(1, "gold")).expect("registered").id();
    let before = (
        store.epoch(),
        replica.told.0.lock().len(),
        objects.read_row_under(A),
    );
    let patch = || WorkerPatch {
        priority: Some(7),
        ..WorkerPatch::default()
    };
    for (id, revision) in [(id, 2), (id, 0), (identity(A, 9), 1)] {
        assert_eq!(objects.patch(store, id, patch(), revision), None);
        assert_eq!(objects.remove(store, id, revision), None);
    }
    let after = (
        store.epoch(),
        replica.told.0.lock().len(),
        objects.read_row_under(A),
    );
    assert_eq!(after, before);
    assert!(replica.object(A).is_some(), "the object stands");
}

/// A row written around the holder has no object: the store took its
/// registration through its own entry. A patch and a removal by the
/// row's id find no object to guard them. A registration under its key
/// is decided over no object, and the store refuses it each time it is
/// made. Each answers `None`, tells nothing and lays nothing. A cut laid
/// whole lays the row's object, and the same registration is decided
/// over it.
#[test]
fn a_row_written_around_the_holder_has_no_object_until_a_cut_is_laid_whole() {
    let replica = Replica::new();
    let (store, objects) = (&replica.store, &replica.objects);
    let now = Instant::now();
    let (change, row) = WorkerRow::laid_over(facts(1, "gold"), None, Registrant::Control, now);
    store.follow(Position::default(), 1, change, Some(row.clone()));
    assert_eq!(store.by_key(A).as_ref(), Some(&row), "the store took it");
    let id = change.id();
    let patch = WorkerPatch {
        priority: Some(7),
        ..WorkerPatch::default()
    };
    assert_eq!(objects.patch(store, id, patch, 1), None);
    assert_eq!(objects.remove(store, id, 1), None);
    let told = replica.told.0.lock().len();
    for _ in 0..2 {
        assert_eq!(replica.upsert(facts(1, "iron")), None, "refused");
        assert_eq!(replica.object(A), None, "nothing is laid");
    }
    assert_eq!(replica.told.0.lock().len(), told, "nothing told");
    assert_eq!(store.by_key(A).as_ref(), Some(&row), "the table stands");
    assert!(objects.restore_from(store, store.checkpoint()));
    let object = replica.object(A).expect("the cut laid it");
    assert_eq!(objects.row_of(&object), Some(row));
    let again = replica.upsert(facts(1, "iron"));
    assert_eq!(again, Some(MembershipChange::Relabelled { id }));
    assert_eq!(replica.one_row(A).facts, facts(1, "iron"));
}

/// A write decided over a row that was written around the holder since
/// is refused under the store's lock, by the revision the holder read: a
/// registration in place, a patch, a key's next life and a removal.
/// That writer moved the row in place, or left the key's next life.
///
/// Each answers `None`, which a door answers as a row that moved, and
/// tells the journal nothing. The table holds what that writer left,
/// and the registry holds the old row as it stood, under the id it
/// stood under: nothing is laid, and no object left.
#[test]
fn a_write_over_a_row_written_around_the_holder_is_refused_and_lays_nothing() {
    type Write = fn(&Replica, WorkerRow) -> Option<MembershipChange>;
    /// Another writer, outside the holder's turn: a write handed to
    /// the store with the row before, which takes no turn of the holder.
    type Other = fn(&MemoryStore, &WorkerRow);
    /// A registration of `next` decided over the row `read`.
    fn lay(replica: &Replica, next: WorkerFacts, read: &WorkerRow) -> Option<MembershipChange> {
        let now = Instant::now();
        let (change, row) = WorkerRow::laid_over(next, Some(read), Registrant::Control, now);
        let seen = Some((read.id, read.revision));
        replica.objects.lay_decided(
            &replica.store,
            change,
            row,
            seen,
            None,
            WindowSource::Registration,
        )
    }
    let writes: [(&str, Write); 4] = [
        ("a registration in place", |replica, read| {
            lay(replica, facts(1, "iron"), &read)
        }),
        ("a patch", |replica, mut read| {
            let seen = Some((read.id, read.revision));
            read.facts.priority = 7;
            read.revision += 1;
            let change = MembershipChange::Relabelled { id: read.id };
            replica.objects.lay_decided(
                &replica.store,
                change,
                read,
                seen,
                None,
                WindowSource::Patch,
            )
        }),
        ("a key's next life", |replica, read| {
            lay(replica, facts(2, "gold"), &read)
        }),
        ("a removal", |replica, mut read| {
            replica
                .objects
                .take_decided(&replica.store, &mut read, None)
        }),
    ];
    let others: [(&str, Other); 2] = [
        ("moved in place", |store, read| {
            let late = WorkerPatch {
                labels: Some(BTreeMap::from([("tier".to_owned(), "late".to_owned())])),
                ..WorkerPatch::default()
            };
            let moved = store.patch_handed(read.clone(), late);
            assert!(moved.is_some(), "the late write");
        }),
        ("the key's next life", |store, read| {
            let next = store.upsert_handed(facts(3, "late"), read.clone());
            assert!(matches!(next, Some(MembershipChange::Replaced { .. })));
        }),
    ];
    for (what, write) in writes {
        for (how, other) in others {
            let replica = Replica::new();
            let (store, objects) = (&replica.store, &replica.objects);
            replica.upsert(facts(1, "gold")).expect("registered");
            // The holder's read, in its turn: the row off the object.
            let turn = objects.turn.lock();
            let stood = replica.object(A);
            let read = stood.as_ref().and_then(|object| objects.row_of(object));
            let read = read.expect("the row read");
            other(store, &read);
            let told = replica.told.0.lock().len();
            // What that writer left: the store's epoch and its members.
            let left = (store.epoch(), store.members());
            let wrote = write(&replica, read.clone());
            drop(turn);
            let tells = replica.told.0.lock().len();
            let table = (store.epoch(), store.members());
            let object = replica.object(A);
            let laid = object.as_ref().and_then(|object| objects.row_of(object));
            assert_eq!(wrote, None, "{what}, {how}: refused");
            assert_eq!(tells, told, "{what}, {how}: nothing told");
            assert_eq!(table, left, "{what}, {how}: the table");
            // The old row stands as it stood, under the id it stood
            // under: a refused removal's too.
            assert_eq!(laid, Some(read), "{what}, {how}: the registry");
            assert_eq!(object, stood, "{what}, {how}: its object");
        }
    }
}

/// A host's removal call whose journal unwinds, behind the row's leave
/// and ahead of it, with a second row beside it: its object ends where
/// the row left, and stands where it did not ([`a_removal_unwinds`]).
#[test]
fn a_removal_call_whose_journal_unwinds_ends_its_object_where_the_row_left() {
    for behind in [true, false] {
        let replica = Replica::new();
        replica.upsert(facts(1, "gold")).expect("registered");
        let beside = WorkerFacts {
            key: B.to_owned(),
            engine: B.to_owned(),
            ..facts(1, "gold")
        };
        replica.upsert(beside).expect("a second row");
        a_removal_unwinds(&replica, A, behind, &|row| {
            let (store, objects) = (&replica.store, &replica.objects);
            objects.remove(store, row.id, row.revision);
        });
    }
}

thread_local! {
    /// Whether the next generation a registry publishes on this thread
    /// unwinds ([`Faulty`]).
    static PUBLISH_UNWINDS: Cell<bool> = const { Cell::new(false) };
    /// Whether the next drop of a publish's fault on this thread, outside
    /// an unwinding, unwinds in turn ([`PublishUnwound`]).
    static DROP_UNWINDS: Cell<bool> = const { Cell::new(false) };
    /// The drops of a publish's fault that unwound on this thread
    /// ([`Unwinding`]).
    static DROPS_UNWOUND: Cell<u32> = const { Cell::new(0) };
}

/// Counts the unwinding it is dropped in ([`DROPS_UNWOUND`]). A scope that
/// returns counts none.
struct Unwinding;

impl Drop for Unwinding {
    fn drop(&mut self) {
        if std::thread::panicking() {
            DROPS_UNWOUND.set(DROPS_UNWOUND.get() + 1);
        }
    }
}

/// The fault of a [`Faulty`] generation's publish. Where a case armed it,
/// its first drop outside an unwinding unwinds, with a number, and that
/// unwinding is counted.
struct PublishUnwound;

impl Drop for PublishUnwound {
    fn drop(&mut self) {
        // Not inside a failed case's own unwinding: a second one there
        // would end the test program.
        if !std::thread::panicking() && DROP_UNWINDS.replace(false) {
            let _counted = Unwinding;
            std::panic::panic_any(2_u8);
        }
    }
}

/// A generation whose publish unwinds once, where a case armed it.
#[derive(Debug)]
struct Faulty(Arc<[Arc<dyn Worker>]>);

impl Generation for Faulty {
    fn of(members: Arc<[Arc<dyn Worker>]>) -> Self {
        if PUBLISH_UNWINDS.replace(false) {
            std::panic::panic_any(PublishUnwound);
        }
        Self(members)
    }

    fn members(&self) -> &Arc<[Arc<dyn Worker>]> {
        &self.0
    }
}

/// A holder over a registry of [`Faulty`] generations. The rows under
/// [`A`] and [`B`] are written to `store` through it.
fn faulty(store: &MemoryStore) -> Objects<Faulty> {
    let registry = Arc::new(WorkerRegistry::<Faulty>::new());
    let objects = Objects::new(registry);
    for key in [A, B] {
        let facts = WorkerFacts {
            key: key.to_owned(),
            engine: key.to_owned(),
            ..facts(1, "gold")
        };
        let change = objects.upsert(store, facts, Registrant::Control);
        change.expect("registered");
    }
    objects
}

/// A host's removal call whose object's end unwinds, at the registry's
/// publish behind the store's yes: the store holds the row no more. On
/// the way out the holder's entry leaves. The second row keeps its
/// entry, and the fault that reaches the caller is the publish's. The
/// registry's own removal is not made whole: its map holds the worker no
/// more, its list of the model holds it still, and it told no leave.
#[test]
fn a_removal_call_whose_objects_end_unwinds_leaves_no_entry() {
    use std::panic::{catch_unwind, AssertUnwindSafe};

    use tokio::sync::broadcast::error::TryRecvError;

    let store = MemoryStore::new();
    let objects = faulty(&store);
    let registry = objects.registry();
    let a = objects.read_row_under(A).expect("a row");
    let under = objects.object(a.id).expect("its object");
    let left = registry.get(&under).expect("it stands");
    let mut events = registry.subscribe_events();
    PUBLISH_UNWINDS.set(true);
    let removal = || objects.remove(&store, a.id, a.revision);
    let fault = catch_unwind(AssertUnwindSafe(removal)).expect_err("it unwound");
    assert!(fault.is::<PublishUnwound>(), "the publish's own fault");
    assert!(!objects.turn.is_locked(), "the turn is let go");
    assert!(!objects.leaving(), "the second run returned: counted out");
    assert_eq!(objects.read_row(a.id), None, "the store took the row");
    assert_eq!(objects.object(a.id), None, "no entry of the holder");
    assert_eq!(objects.len(), 1, "the second row's entry stands");
    assert!(registry.get(&under).is_none(), "out of the registry's map");
    let listed = registry.get_by_model("m");
    let listed = listed.iter().any(|worker| Arc::ptr_eq(worker, &left));
    assert!(listed, "the registry's list of the model holds it still");
    let quiet = matches!(events.try_recv(), Err(TryRecvError::Empty));
    assert!(quiet, "and the registry told no leave");
}

/// Three faults in one removal call: the journal unwinds at its release,
/// behind the row's leave, the registry's publish unwinds inside the
/// second step's run on the way out, and that fault's payload unwinds at
/// its drop. The two on the way out stop there: the fault that reaches
/// the caller is the journal's. The store holds the row no more, and what
/// the run had not done stays undone: the holder's entry stands.
#[test]
fn a_fault_of_the_second_steps_run_stops_there_and_the_journals_goes_on() {
    use std::panic::{catch_unwind, panic_any, AssertUnwindSafe};

    let store = MemoryStore::journaled(Arc::new(Told::default()) as _);
    let objects = faulty(&store);
    let a = objects.told_row_under(&store, A).expect("a row");
    on_let_go(|| panic_any(1_u8));
    PUBLISH_UNWINDS.set(true);
    DROP_UNWINDS.set(true);
    let removal = || objects.remove(&store, a.id, a.revision);
    let fault = catch_unwind(AssertUnwindSafe(removal)).expect_err("it unwound");
    assert_eq!(fault.downcast_ref(), Some(&1_u8), "the journal's fault");
    assert!(!PUBLISH_UNWINDS.get(), "the publish unwound on the way out");
    assert_eq!(DROPS_UNWOUND.get(), 1, "and its payload's drop unwound");
    assert!(!objects.turn.is_locked(), "the turn is let go");
    assert_eq!(
        objects.told_row(&store, a.id),
        None,
        "the store took the row"
    );
    assert!(objects.object(a.id).is_some(), "the entry stands");
    // The object's end did not return: a decision goes on holding back
    // a worker that is no member.
    assert!(objects.leaving(), "the removal stays counted");
}

/// The holder counts a write that takes a row out, from ahead of the
/// store's write to its object's end ([`Objects::leaving`]): a removal and
/// a key's next life. A registration and a row changed in place are not
/// counted. Behind each write the count is let go.
#[test]
fn a_write_that_takes_a_row_out_is_counted_until_its_objects_end() {
    use std::rc::Rc;

    let replica = Rc::new(Replica::new());
    // Whether the holder counts `write` where the store's write of it
    // has let its locks go.
    let counted = |write: &dyn Fn()| {
        let seen = Rc::new(Cell::new(None));
        let (within, read) = (Rc::clone(&replica), Rc::clone(&seen));
        on_let_go(move || read.set(Some(within.objects.leaving())));
        write();
        assert!(!replica.objects.leaving(), "let go behind the write");
        seen.get().expect("the store's write let its locks go")
    };
    let upsert = |incarnation, tier| {
        counted(&|| {
            let written = replica.upsert(facts(incarnation, tier));
            written.expect("the store takes the write");
        })
    };
    assert!(!upsert(1, "gold"), "a registration");
    assert!(!upsert(1, "iron"), "a row changed in place");
    assert!(upsert(2, "iron"), "a key's next life");
    let row = replica.one_row(A);
    let removal = || {
        let removed = replica.objects.remove(&replica.store, row.id, row.revision);
        removed.expect("the store takes the removal");
    };
    assert!(counted(&removal), "a removal");
}

/// A bare address and the same address with its scheme are two keys, as
/// in the store's table: each registers its own row and its own object,
/// in either order. The registry also finds a bare address under the
/// form with its scheme, and a write does not read that object as the
/// row that stands.
#[test]
fn a_bare_address_and_its_scheme_form_are_two_rows_in_either_order() {
    const BARE: &str = "a:8000";
    let keyed = |key: &str| WorkerFacts {
        key: key.to_owned(),
        engine: key.to_owned(),
        ..facts(1, "gold")
    };
    for order in [[A, BARE], [BARE, A]] {
        let replica = Replica::new();
        let (store, objects) = (&replica.store, &replica.objects);
        for key in order {
            let id = identity(key, 1);
            let change = replica.upsert(keyed(key));
            let registered = MembershipChange::Registered { id };
            assert_eq!(change, Some(registered), "{order:?}");
        }
        for key in order {
            let row = objects
                .told_row_under(store, key)
                .expect("the key's own row");
            let object = objects.object(row.id).expect("the row's own object");
            assert_eq!(objects.row_of(&object), Some(row), "{order:?}");
        }
        assert_eq!(objects.len(), 2, "{order:?}");
    }
}
