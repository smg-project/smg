use std::{
    collections::BTreeMap,
    sync::{
        atomic::{AtomicU64, Ordering},
        Arc, OnceLock, Weak,
    },
    thread,
    time::{Duration, Instant},
};

use parking_lot::Mutex;

use super::{Entry, Event, Log, LogPositionLost};
use crate::{
    document::spec::{AppliedSpec, PolicySpec},
    engine::view::WorkerId,
    store::{
        identity, GatewayId, Journal, MembershipChange, MemoryStore, Position, StoreCheckpoint,
        WorkerFacts, WorkerPatch, WorkerRow, WorkerStatus,
    },
};

fn journaled(events: usize) -> (MemoryStore, Arc<Log>) {
    let log = Arc::new(Log::new(events));
    let journal: Arc<dyn Journal> = Arc::clone(&log) as _;
    (MemoryStore::journaled(journal), log)
}

fn facts(key: &str, incarnation: u64) -> WorkerFacts {
    WorkerFacts {
        key: key.to_owned(),
        engine: key.to_owned(),
        incarnation,
        models: vec!["m".to_owned()],
        dp_size: 1,
        ..WorkerFacts::default()
    }
}

pub(super) fn ascends(from: Position, batch: &[Entry]) {
    let mut last = from.seq;
    for entry in batch {
        assert!(
            entry.at.seq > last,
            "{:?} read after position {last}",
            entry.at
        );
        last = entry.at.seq;
    }
}

fn all(log: &Log) -> Vec<Entry> {
    let mut entries: Vec<Entry> = Vec::new();
    let mut out = Vec::new();
    loop {
        let after = entries
            .last()
            .map_or_else(Position::default, |entry| entry.at);
        log.read(after, 64, &mut out)
            .expect("the log retains the test's writes");
        if out.is_empty() {
            return entries;
        }
        ascends(after, &out);
        entries.append(&mut out);
    }
}

fn revision(store: &MemoryStore, id: WorkerId) -> u64 {
    store.row(id).expect("the row").revision
}

fn member(entry: &Entry) -> (MembershipChange, &WorkerRow, u64) {
    match &entry.event {
        Event::Member {
            epoch,
            change,
            row: Some(row),
            ..
        } => (*change, row.as_ref(), *epoch),
        other => panic!("a membership event with its row, not {other:?}"),
    }
}

fn status(entry: &Entry) -> (MembershipChange, &[String], u64) {
    match &entry.event {
        Event::Status {
            epoch,
            id,
            from,
            to,
            overloaded,
            models,
        } => {
            let (id, from, to) = (*id, *from, *to);
            let change = MembershipChange::StatusChanged {
                id,
                from,
                to,
                overloaded: *overloaded,
            };
            (change, models, *epoch)
        }
        other => panic!("a status event, not {other:?}"),
    }
}

fn left(entry: &Entry) -> Option<&WorkerRow> {
    match &entry.event {
        Event::Member { left, .. } => left.as_deref(),
        Event::Status { .. }
        | Event::Term
        | Event::Generation { .. }
        | Event::RateLimits { .. } => None,
    }
}

#[test]
fn every_journaled_entry_tells_one_event_in_the_stores_order() {
    const KEY: &str = "http://a:8000";
    let (store, log) = journaled(64);
    store.set_term(2);
    let a = store.upsert(facts(KEY, 1)).id();
    store.set_status(a, WorkerStatus::Ready, revision(&store, a));
    let patch = WorkerPatch {
        priority: Some(7),
        ..WorkerPatch::default()
    };
    store.patch(a, patch, revision(&store, a));
    store.upsert(WorkerFacts {
        dp_size: 2,
        ..facts(KEY, 1)
    });
    store.set_term(5);
    let replaced = store.row(a).expect("the row");
    let b = store.upsert(facts(KEY, 2)).id();
    for status in [
        WorkerStatus::Ready,
        WorkerStatus::NotReady,
        WorkerStatus::Ready,
    ] {
        store.set_status(b, status, revision(&store, b));
    }
    let found = store.row(b).expect("the row");
    store.remove(b, found.revision);

    let entries = all(&log);
    let places: Vec<Position> = entries.iter().map(|entry| entry.at).collect();
    let at = |seq, term| Position { seq, term };
    assert_eq!(
        places,
        [
            at(1, 2),
            at(2, 2),
            at(3, 2),
            at(4, 2),
            at(5, 2),
            at(6, 5),
            at(7, 5),
            at(8, 5),
            at(9, 5),
            at(10, 5)
        ]
    );
    assert_eq!(log.head(), at(10, 5));
    assert_eq!(entries[0].event, Event::Term);
    assert_eq!(entries[5].event, Event::Term);

    let (change, row, epoch) = member(&entries[1]);
    assert_eq!(change, MembershipChange::Registered { id: a });
    assert_eq!(
        (row.id, row.status, row.revision, epoch),
        (a, WorkerStatus::Pending, 1, 1)
    );

    let (change, models, epoch) = status(&entries[2]);
    assert_eq!(
        change,
        MembershipChange::StatusChanged {
            id: a,
            from: WorkerStatus::Pending,
            to: WorkerStatus::Ready,
            overloaded: false
        }
    );
    assert_eq!((models, epoch), (&["m".to_owned()][..], 2));

    let (change, row, epoch) = member(&entries[3]);
    assert_eq!(change, MembershipChange::Relabelled { id: a });
    assert_eq!((row.facts.priority, epoch), (7, 3));

    let (change, row, epoch) = member(&entries[4]);
    assert_eq!(change, MembershipChange::Resized { id: a });
    assert_eq!((row.facts.dp_size, epoch), (2, 4));

    let (change, row, epoch) = member(&entries[6]);
    assert_eq!(change, MembershipChange::Replaced { old: a, new: b });
    assert_eq!(
        (row.id, row.facts.incarnation, row.revision, epoch),
        (b, 2, 1, 5)
    );
    assert_eq!(
        left(&entries[6]),
        Some(&replaced),
        "a replacement tells the incarnation it took out"
    );
    assert!(
        entries[..6].iter().all(|entry| left(entry).is_none()),
        "no other write took a row out"
    );

    let (change, models, _) = status(&entries[7]);
    assert_eq!(
        change,
        MembershipChange::StatusChanged {
            id: b,
            from: WorkerStatus::Ready,
            to: WorkerStatus::NotReady,
            overloaded: false
        }
    );
    assert_eq!(models, ["m".to_owned()]);

    let (change, models, _) = status(&entries[8]);
    assert_eq!(
        change,
        MembershipChange::StatusChanged {
            id: b,
            from: WorkerStatus::NotReady,
            to: WorkerStatus::Ready,
            overloaded: false
        }
    );
    assert_eq!(models, ["m".to_owned()]);

    match &entries[9].event {
        Event::Member {
            epoch,
            change,
            row: None,
            left: Some(left),
        } => {
            assert_eq!(*change, MembershipChange::Removed { id: b });
            assert_eq!(left.as_ref(), &found, "a removal tells the row it took out");
            assert_eq!(*epoch, store.epoch());
        }
        other => panic!("a removal with the row it took out, not {other:?}"),
    }
}

#[test]
fn a_write_the_store_refused_and_an_entry_off_the_journal_tell_nothing() {
    let (store, log) = journaled(64);
    let a = store.upsert(facts("http://a:8000", 1)).id();
    let now = Instant::now();
    let stale = revision(&store, a) + 1;
    assert_eq!(store.set_status(a, WorkerStatus::Ready, stale), None);
    assert_eq!(store.remove(a, stale), None);
    assert_eq!(store.patch(a, WorkerPatch::default(), stale), None);
    assert_eq!(
        store.set_status(a, WorkerStatus::Pending, revision(&store, a)),
        None
    );
    store.gateway_veto(GatewayId(1), a, Some(now + Duration::from_secs(5)));
    assert_eq!(
        log.head(),
        Position { seq: 1, term: 0 },
        "the registration alone"
    );
}

/// The listener is told only after the store has released its locks, on every journaled write path.
#[test]
fn a_watched_write_is_told_once_the_store_let_its_locks_go() {
    const KEY: &str = "http://a:8000";
    let told = Arc::new(Mutex::new(Vec::new()));
    let written: Arc<OnceLock<Weak<MemoryStore>>> = Arc::default();
    let log = {
        let (told, written) = (Arc::clone(&told), Arc::clone(&written));
        Log::new(64).on_watched(move || {
            let store = written.get().and_then(Weak::upgrade);
            told.lock()
                .push(store.expect("the store that wrote").unlocked());
        })
    };
    let store = Arc::new(MemoryStore::journaled(Arc::new(log)));
    assert!(written.set(Arc::downgrade(&store)).is_ok());
    let (mut seen, mut held) = (0, Vec::new());
    let mut tells = |path: &'static str, want: usize| {
        let told = told.lock();
        assert_eq!(told.len() - seen, want, "{path}: its tellings");
        if !told[seen..].iter().all(|free| *free) {
            held.push(path);
        }
        seen = told.len();
    };
    store.set_term(1);
    tells("a term's start", 1);
    let a = store.upsert(facts(KEY, 1)).id();
    tells("a registration", 1);
    store.upsert(WorkerFacts {
        dp_size: 2,
        ..facts(KEY, 1)
    });
    tells("a registration told again", 1);
    let patch = WorkerPatch {
        priority: Some(7),
        ..WorkerPatch::default()
    };
    store.patch(a, patch, revision(&store, a));
    tells("a patch", 1);
    store.set_status(a, WorkerStatus::Ready, revision(&store, a));
    tells("a status", 1);
    let b = store.upsert(facts(KEY, 2)).id();
    tells("a replacement", 1);
    store.set_status(b, WorkerStatus::Ready, revision(&store, b));
    tells("a status that stands", 0);
    store.set_status(b, WorkerStatus::NotReady, revision(&store, b));
    tells("a status that moves", 1);
    let stale = revision(&store, b) + 1;
    assert_eq!(store.remove(b, stale), None);
    store.set_term(1);
    tells("a refused write, a term that did not rise", 0);
    store.remove(b, revision(&store, b));
    tells("a removal", 1);
    assert!(held.is_empty(), "told under a lock of the store: {held:?}");
}

#[test]
fn the_stores_term_reaches_its_journal_and_never_falls() {
    let (store, log) = journaled(8);
    store.set_term(3);
    store.set_term(2);
    assert_eq!((store.term(), log.term()), (3, 3));
    assert_eq!(
        log.head(),
        Position { seq: 1, term: 3 },
        "the take is the term's first position"
    );
    store.upsert(facts("http://a:8000", 1));
    assert_eq!(log.head(), Position { seq: 2, term: 3 });
}

#[derive(Default)]
struct Told {
    terms: Mutex<Vec<u64>>,
}

impl Journal for Told {
    fn member(
        &self,
        _: Option<Position>,
        _: Option<u64>,
        _: u64,
        _: MembershipChange,
        _: Option<&WorkerRow>,
        _: Option<&WorkerRow>,
    ) -> bool {
        true
    }

    fn status(
        &self,
        _: Option<Position>,
        _: Option<u64>,
        _: u64,
        _: WorkerId,
        _: WorkerStatus,
        _: WorkerStatus,
        _: bool,
        _: Arc<[String]>,
    ) -> bool {
        true
    }

    fn term_rose(&self, term: u64) {
        self.terms.lock().push(term);
    }

    fn generation(&self, _: Option<Position>, _: u64) {}

    fn term_followed(&self, _: Position) {}

    fn head(&self) -> Position {
        Position::default()
    }

    fn followed(&self) -> Option<u64> {
        None
    }

    fn led(&self) -> Option<u64> {
        None
    }

    fn restart(&self, _: Position) -> bool {
        true
    }
}

#[test]
fn the_store_tells_a_term_once_when_it_rises() {
    let told = Arc::new(Told::default());
    let store = MemoryStore::journaled(Arc::clone(&told) as _);
    for term in [2, 2, 1, 4, 4, 3] {
        store.set_term(term);
    }
    assert_eq!(store.term(), 4);
    assert_eq!(*told.terms.lock(), [2, 4]);
}

#[test]
fn a_store_with_no_journal_cuts_at_the_start_and_a_journaled_one_at_its_head() {
    let plain = MemoryStore::new();
    plain.upsert(facts("http://a:8000", 1));
    let cut = plain.checkpoint();
    assert_eq!((cut.at, cut.rows.len()), (Position::default(), 1));

    let (store, log) = journaled(8);
    store.set_term(4);
    store.upsert(facts("http://b:8000", 1));
    store.upsert(facts("http://a:8000", 1));
    let cut = store.checkpoint();
    assert_eq!(cut.at, log.head());
    assert_eq!(cut.at, Position { seq: 3, term: 4 });
    assert_eq!(cut.epoch, store.epoch());
    let keys: Vec<&str> = cut.rows.iter().map(|row| row.facts.key.as_str()).collect();
    assert_eq!(keys, ["http://a:8000", "http://b:8000"], "rows by key");
}

#[derive(Debug, PartialEq)]
struct Twin {
    rows: BTreeMap<WorkerId, WorkerRow>,
}

impl Twin {
    fn of(cut: &StoreCheckpoint) -> Self {
        Self {
            rows: cut.rows.iter().map(|row| (row.id, row.clone())).collect(),
        }
    }

    fn leave(&mut self, id: WorkerId) {
        self.rows.remove(&id);
    }

    fn apply(&mut self, event: &Event) {
        match event {
            Event::Member { change, row, .. } => match *change {
                MembershipChange::Removed { id } => self.leave(id),
                MembershipChange::Replaced { old, new } => {
                    self.leave(old);
                    let row = row.as_deref().expect("a replacement tells its new row");
                    self.rows.insert(new, row.clone());
                }
                other => {
                    let row = row.as_deref().expect("a membership write tells its row");
                    self.rows.insert(other.id(), row.clone());
                }
            },
            Event::Status {
                id,
                from,
                to,
                overloaded,
                models,
                ..
            } => {
                let row = self.rows.get_mut(id).expect("a status of a row it holds");
                assert_eq!(row.status, *from, "the status the row left");
                assert_eq!(row.facts.models[..], models[..], "the models it serves");
                row.status = *to;
                row.overloaded = *overloaded;
            }
            Event::Term | Event::Generation { .. } | Event::RateLimits { .. } => {}
        }
    }
}

struct Lcg(u64);

impl Lcg {
    fn next(&mut self, below: u64) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (self.0 >> 33) % below
    }
}

const KEYS: usize = 6;

fn key(index: usize) -> String {
    format!("http://w{index}:8000")
}

fn churn(store: &MemoryStore, lives: &[AtomicU64], rounds: u32) {
    let mut draw = Lcg(7);
    for _ in 0..rounds {
        let index = draw.next(KEYS as u64) as usize;
        let name = key(index);
        match (store.by_key(&name), draw.next(6)) {
            (None, _) => {
                let life = lives[index].fetch_add(1, Ordering::SeqCst) + 1;
                store.upsert(facts(&name, life));
            }
            (Some(row), 0) => {
                let life = lives[index].fetch_add(1, Ordering::SeqCst) + 1;
                assert_ne!(row.facts.incarnation, life);
                store.upsert(facts(&name, life));
            }
            (Some(row), 1) => {
                store.remove(row.id, row.revision);
            }
            (Some(row), 2) => {
                store.upsert(WorkerFacts {
                    priority: row.facts.priority + 1,
                    ..row.facts
                });
            }
            (Some(row), _) => {
                let status = if row.status == WorkerStatus::Ready {
                    WorkerStatus::NotReady
                } else {
                    WorkerStatus::Ready
                };
                store.set_status(row.id, status, row.revision);
            }
        }
    }
}

#[test]
fn a_cut_and_the_tail_after_it_are_the_next_cut_under_writers() {
    const LEGS: u32 = 4;
    const ROUNDS: u32 = 1_000;
    const CUTS: usize = 500;
    let (store, log) = journaled(1 << 17);
    let lives: Vec<AtomicU64> = (0..KEYS).map(|_| AtomicU64::new(0)).collect();
    let mut cuts = vec![store.checkpoint()];
    for _ in 0..LEGS {
        thread::scope(|scope| {
            let writer = scope.spawn(|| churn(&store, &lives, ROUNDS));
            let mut taken = 0;
            while taken < CUTS && !writer.is_finished() {
                if cuts.last().is_some_and(|cut| cut.at == log.head()) {
                    thread::yield_now();
                    continue;
                }
                cuts.push(store.checkpoint());
                taken += 1;
            }
        });
        cuts.push(store.checkpoint());
    }

    let entries = all(&log);
    let place = |cut: &StoreCheckpoint| usize::try_from(cut.at.seq).expect("a count of events");
    let mut out = Vec::new();
    let (mut members, mut moved) = (0u32, 0u32);
    for pair in cuts.windows(2) {
        let (from, to) = (&pair[0], &pair[1]);
        let mut twin = Twin::of(from);
        let after = &entries[place(from)..place(to)];
        for entry in after {
            let member = matches!(entry.event, Event::Member { .. } | Event::Status { .. });
            members += u32::from(member);
            twin.apply(&entry.event);
        }
        moved += u32::from(!after.is_empty());
        assert_eq!(
            twin,
            Twin::of(to),
            "the cut at {:?} and the {} events after it are not the cut at {:?}",
            from.at,
            after.len(),
            to.at
        );
        assert_eq!(log.read(to.at, 1, &mut out), Ok(()), "{:?}", to.at);
        assert_eq!(
            out.first().map(|entry| entry.at.seq),
            (to.at != log.head()).then_some(to.at.seq + 1)
        );
    }

    assert_eq!(u64::from(members), log.head().seq);
    assert!(members >= LEGS * ROUNDS / 2, "{members} membership events");
    assert!(moved >= LEGS, "{moved} cuts with a tail, of {}", cuts.len());
}

#[test]
fn a_reader_of_a_restarted_store_starts_at_its_cut_and_reads_on() {
    let (store, log) = journaled(64);
    let mut out = Vec::new();
    log.restart(Position { seq: 2, term: 2 })
        .expect("a place the log takes");
    store.upsert(facts("http://a:8000", 1));
    let first = store.checkpoint();
    assert_eq!(first.at, Position { seq: 3, term: 0 });
    assert_eq!(log.read(first.at, 64, &mut out), Ok(()));
    assert!(out.is_empty());
    store.upsert(facts("http://b:8000", 1));
    assert_eq!(log.read(first.at, 64, &mut out), Ok(()));
    let mut twin = Twin::of(&first);
    for entry in &out {
        twin.apply(&entry.event);
    }
    let next = store.checkpoint();
    assert_eq!(out.last().map(|entry| entry.at), Some(next.at));
    assert_eq!(twin, Twin::of(&next));
    log.restart(Position { seq: 2, term: 3 })
        .expect("a place the log takes");
    store.upsert(facts("http://c:8000", 1));
    assert_eq!(log.read(first.at, 64, &mut out), Err(LogPositionLost));
    let again = store.checkpoint();
    assert_eq!(again.at, Position { seq: 5, term: 0 });
    assert_eq!(log.read(again.at, 64, &mut out), Ok(()));
    assert!(out.is_empty());
}

fn follows(standby: &MemoryStore, log: &Log, entry: &Entry) {
    let adopting = log.adopt(entry.at).expect("the next position");
    applies(standby, entry);
    assert!(adopting.landed(), "{entry:?}");
}

fn applies(standby: &MemoryStore, entry: &Entry) {
    match &entry.event {
        Event::Member {
            epoch, change, row, ..
        } => {
            let (change, row) = told(*change, row.as_deref());
            standby.follow(entry.at, *epoch, change, row);
        }
        Event::Status {
            epoch,
            id,
            from,
            to,
            overloaded,
            ..
        } => {
            let (id, from, to) = (*id, *from, *to);
            let change = MembershipChange::StatusChanged {
                id,
                from,
                to,
                overloaded: *overloaded,
            };
            standby.follow(entry.at, *epoch, change, None);
        }
        Event::Term => standby.follow_term(entry.at),
        Event::Generation { generation } | Event::RateLimits { generation, .. } => {
            standby.follow_generation_place(entry.at, *generation);
        }
    }
}

/// A membership change as the replication stream tells it: no row for a
/// removal or a status change, and a resize told as a relabel.
fn told(
    change: MembershipChange,
    row: Option<&WorkerRow>,
) -> (MembershipChange, Option<WorkerRow>) {
    match change {
        MembershipChange::Removed { .. } | MembershipChange::StatusChanged { .. } => (change, None),
        MembershipChange::Resized { id } => (MembershipChange::Relabelled { id }, row.cloned()),
        _ => (change, row.cloned()),
    }
}

fn rounds(leader: &MemoryStore, lives: &[AtomicU64], count: u64) {
    for _ in 0..count {
        churn(leader, lives, 5);
    }
}

fn twins(standby: &MemoryStore, leader: &MemoryStore) {
    let (ours, theirs) = (standby.checkpoint(), leader.checkpoint());
    assert_eq!((ours.at, ours.epoch), (theirs.at, theirs.epoch));
    assert_eq!(ours.rows, theirs.rows);
    for row in &ours.rows {
        let found = standby.by_key(&row.facts.key).map(|found| found.id);
        assert_eq!(found, Some(row.id), "{}", row.facts.key);
    }
    assert_eq!(pool(standby), pool(leader));
}

/// A world lists its members only for a controller; in any other build these are the workers on
/// file.
fn pool(store: &MemoryStore) -> Vec<WorkerId> {
    let on_file = store.checkpoint().rows;
    let mut ids: Vec<WorkerId> = on_file.iter().map(|row| row.id).collect();
    ids.sort_unstable();
    #[cfg(feature = "controller")]
    ids.retain(|&id| store.lists(id));
    ids
}

#[test]
fn a_standby_that_follows_holds_the_leaders_tables_and_its_log() {
    let (leader, led) = journaled(4_096);
    let (standby, followed) = journaled(4_096);
    leader.set_term(3);
    let lives: Vec<AtomicU64> = (0..KEYS).map(|_| AtomicU64::new(0)).collect();
    let mut told = 0;
    let mut reads = |leader: &MemoryStore| {
        let entries = all(&led);
        for entry in entries.iter().skip(told) {
            follows(&standby, &followed, entry);
        }
        told = entries.len();
        twins(&standby, leader);
    };
    rounds(&leader, &lives, 40);
    reads(&leader);
    let wide = leader.upsert(facts("http://wide:8000", 1)).id();
    let revision = leader.row(wide).expect("the row").revision;
    leader.set_status(wide, WorkerStatus::Ready, revision);
    reads(&leader);
    let wider = WorkerFacts {
        dp_size: 2,
        ..facts("http://wide:8000", 1)
    };
    assert!(matches!(
        leader.upsert(wider),
        MembershipChange::Resized { .. }
    ));
    reads(&leader);
    let left = leader.by_key("http://wide:8000").expect("the row");
    assert!(leader.remove(left.id, left.revision).is_some());
    reads(&leader);
    assert!(standby.by_key("http://wide:8000").is_none());
    assert!(matches!(
        leader.upsert(facts("http://wide:8000", 1)),
        MembershipChange::Registered { .. }
    ));
    reads(&leader);
    let entries = all(&led);
    assert!(entries.len() > 200, "{} entries", entries.len());
    assert_eq!(all(&followed), entries);
    assert!(!pool(&standby).is_empty());
    assert_eq!(standby.term(), 3, "the leader's term, told under its guard");
    assert_eq!(followed.followed(), Some(3));
}

#[test]
fn a_restore_and_the_tail_after_it_are_the_leaders_tables() {
    let (leader, led) = journaled(4_096);
    leader.set_term(3);
    let lives: Vec<AtomicU64> = (0..KEYS).map(|_| AtomicU64::new(0)).collect();
    rounds(&leader, &lives, 20);
    let (standby, followed) = journaled(4_096);
    standby.upsert(facts("http://stale:8000", 1));
    let cut = leader.checkpoint();
    let at = cut.at;
    assert!(standby.restore_from(cut));
    assert_eq!(standby.term(), 3);
    assert_eq!(followed.head(), at);
    assert!(standby.by_key("http://stale:8000").is_none());
    twins(&standby, &leader);
    rounds(&leader, &lives, 20);
    for entry in all(&led).iter().filter(|entry| entry.at.seq > at.seq) {
        follows(&standby, &followed, entry);
    }
    twins(&standby, &leader);
}

#[test]
fn a_restore_and_a_followed_write_are_told_once_the_store_let_its_locks_go() {
    let (leader, led) = journaled(64);
    leader.set_term(3);
    leader.upsert(facts("http://a:8000", 1));
    let told = Arc::new(Mutex::new(Vec::new()));
    let written: Arc<OnceLock<Weak<MemoryStore>>> = Arc::default();
    let followed = {
        let (told, written) = (Arc::clone(&told), Arc::clone(&written));
        Arc::new(Log::new(64).on_watched(move || {
            let store = written.get().and_then(Weak::upgrade);
            told.lock()
                .push(store.expect("the store that wrote").unlocked());
        }))
    };
    let journal: Arc<dyn Journal> = Arc::<Log>::clone(&followed);
    let standby = Arc::new(MemoryStore::journaled(journal));
    assert!(written.set(Arc::downgrade(&standby)).is_ok());
    let cut = leader.checkpoint();
    let at = cut.at;
    assert!(standby.restore_from(cut));
    assert_eq!(*told.lock(), [true], "a restore");
    leader.upsert(facts("http://b:8000", 1));
    for entry in all(&led).iter().filter(|entry| entry.at.seq > at.seq) {
        follows(&standby, &followed, entry);
    }
    assert_eq!(*told.lock(), [true, true], "a followed registration");
}

#[test]
fn a_reader_of_a_restored_replica_recovers_at_a_cut_in_every_shape_it_serves_in() {
    for shape in [
        "before its first follow",
        "leading alone",
        "alone under no term",
    ] {
        let (leader, led) = journaled(64);
        leader.set_term(3);
        leader.upsert(facts("http://a:8000", 1));
        let (replica, log) = journaled(64);
        for key in ["http://x:8000", "http://y:8000", "http://z:8000"] {
            replica.upsert(facts(key, 1));
        }
        let stale = replica.checkpoint().at;
        assert_eq!(stale, Position { seq: 3, term: 0 }, "{shape}");
        assert!(replica.restore_from(leader.checkpoint()), "{shape}");
        match shape {
            "before its first follow" => {}
            "leading alone" => {
                replica.set_term(4);
            }
            _ => {
                replica.upsert(facts("http://late:8000", 1));
            }
        }
        let mut out = Vec::new();
        assert_eq!(
            log.read(stale, 64, &mut out),
            Err(LogPositionLost),
            "{shape}"
        );
        let cut = replica.checkpoint();
        assert_eq!(log.read(cut.at, 64, &mut out), Ok(()), "{shape}");
        assert!(out.is_empty(), "{shape}");
        if shape == "before its first follow" {
            leader.upsert(facts("http://b:8000", 1));
            let entries = all(&led);
            follows(&replica, &log, entries.last().expect("the leader's write"));
        } else {
            replica.upsert(facts("http://b:8000", 1));
        }
        assert_eq!(
            log.read(stale, 64, &mut out),
            Err(LogPositionLost),
            "{shape}"
        );
        assert_eq!(log.read(cut.at, 64, &mut out), Ok(()), "{shape}");
        assert_eq!(out.len(), 1, "{shape}");
        let mut twin = Twin::of(&cut);
        for entry in &out {
            twin.apply(&entry.event);
        }
        assert_eq!(twin, Twin::of(&replica.checkpoint()), "{shape}");
    }
}

#[test]
fn a_restore_the_journal_refuses_changes_nothing() {
    let (store, log) = journaled(64);
    store.set_term(3);
    store.upsert(facts("http://own:8000", 1));
    let held = |store: &MemoryStore| {
        let cut = store.checkpoint();
        (cut.at, cut.epoch, Twin::of(&cut), store.term())
    };
    let before = (held(&store), all(&log));
    // A cut under no term, under a term below its own and under the term
    // it leads: none is a history ahead of its own.
    for term in [0, 2, 3] {
        let (other, _) = journaled(64);
        other.set_term(term);
        other.upsert(facts("http://theirs:8000", 1));
        other.upsert(facts("http://more:8000", 1));
        assert!(!store.restore_from(other.checkpoint()), "term {term}");
        assert_eq!((held(&store), all(&log)), before, "term {term}");
    }
    let (fresh, fresh_log) = journaled(64);
    let (other, _) = journaled(64);
    other.upsert(facts("http://theirs:8000", 1));
    assert!(!fresh.restore_from(other.checkpoint()));
    assert!(fresh.by_key("http://theirs:8000").is_none());
    assert!(all(&fresh_log).is_empty());
    let (leader, _) = journaled(64);
    leader.set_term(4);
    leader.upsert(facts("http://theirs:8000", 1));
    assert!(store.restore_from(leader.checkpoint()));
    assert_eq!(store.term(), 4);
    assert_eq!(log.followed(), Some(4));
}

#[test]
fn a_restore_never_lowers_the_stores_term() {
    let store = MemoryStore::new();
    store.set_term(5);
    let (leader, _) = journaled(64);
    leader.set_term(3);
    leader.upsert(facts("http://theirs:8000", 1));
    assert!(store.restore_from(leader.checkpoint()));
    assert!(store.by_key("http://theirs:8000").is_some());
    assert_eq!(store.term(), 5);
}

#[test]
fn a_restore_leaves_nothing_of_the_tables_it_replaces() {
    const ASKER: GatewayId = GatewayId(1);
    let (leader, _led) = journaled(64);
    leader.set_term(1);
    let kept = leader.upsert(facts("http://kept:8000", 1)).id();
    let (store, _log) = journaled(64);
    let gone = store.upsert(facts("http://gone:8000", 1)).id();
    store.upsert(facts("http://kept:8000", 1));
    let now = Instant::now();
    store.gateway_veto(ASKER, kept, Some(now + Duration::from_secs(3_600)));
    let held = |store: &MemoryStore| {
        let world = store.snapshot();
        let listed = [(kept, 0)];
        let mut standing = world.gateway_vetoes(ASKER).standing_among(&listed, now);
        standing.any(|veto| veto.held)
    };
    assert!(held(&store));
    assert!(store.restore_from(leader.checkpoint()));
    assert!(store.row(gone).is_none());
    assert!(!store.vetoed(ASKER, kept, now), "the veto in the table");
    assert!(!held(&store), "the veto in the world");
    assert_eq!(
        store.upsert(facts("http://gone:8000", 1)),
        MembershipChange::Registered { id: gone }
    );
}

#[test]
fn a_cut_beside_restores_is_one_restore_whole() {
    const RESTORES: usize = 2_000;
    let (leader, _led) = journaled(4_096);
    leader.set_term(1);
    let lives: Vec<AtomicU64> = (0..KEYS).map(|_| AtomicU64::new(0)).collect();
    rounds(&leader, &lives, 10);
    let first = leader.checkpoint();
    rounds(&leader, &lives, 10);
    let second = leader.checkpoint();
    let whole = |cut: &StoreCheckpoint| (cut.at, cut.epoch, Twin::of(cut));
    let cuts = [whole(&first), whole(&second)];
    assert_ne!(cuts[0], cuts[1]);
    let (standby, _followed) = journaled(4_096);
    assert!(standby.restore_from(first.clone()));
    thread::scope(|scope| {
        let restorer = scope.spawn(|| {
            for turn in 0..RESTORES {
                let cut = if turn % 2 == 0 { &second } else { &first };
                assert!(standby.restore_from(cut.clone()));
            }
        });
        loop {
            let seen = whole(&standby.checkpoint());
            assert!(
                cuts.contains(&seen),
                "a cut between two restores, at {:?}",
                seen.0
            );
            if restorer.is_finished() {
                break;
            }
        }
    });
}

#[test]
fn a_change_that_does_not_fit_the_tables_is_not_applied_and_takes_no_place() {
    use MembershipChange::{Registered, Relabelled, Removed, Replaced, StatusChanged};
    let (leader, led) = journaled(64);
    leader.set_term(1);
    let a = leader.upsert(facts("http://a:8000", 1)).id();
    let c = leader.upsert(facts("http://c:8000", 1)).id();
    let (standby, followed) = journaled(64);
    for entry in &all(&led) {
        follows(&standby, &followed, entry);
    }
    let held = standby.row(a).expect("the row");
    let b = identity("http://b:8000", 1);
    let other = WorkerRow {
        id: b,
        facts: facts("http://b:8000", 1),
        ..held.clone()
    };
    let again = WorkerRow {
        id: identity("http://b:8000", 2),
        ..other.clone()
    };
    let next = standby.epoch() + 1;
    let (pending, ready) = (WorkerStatus::Pending, WorkerStatus::Ready);
    let misfits = [
        (
            "an epoch that is not the next",
            next + 1,
            Registered { id: b },
            Some(other.clone()),
        ),
        (
            "a registration of a held id",
            next,
            Registered { id: a },
            Some(held.clone()),
        ),
        (
            "a registration of a held id under another key",
            next,
            Registered { id: a },
            Some(WorkerRow {
                id: a,
                ..other.clone()
            }),
        ),
        (
            "a registration under a held key",
            next,
            Registered { id: b },
            Some(WorkerRow {
                id: b,
                ..held.clone()
            }),
        ),
        (
            "a registration that tells no row",
            next,
            Registered { id: b },
            None,
        ),
        (
            "a row that is not the change's",
            next,
            Registered { id: b },
            Some(again.clone()),
        ),
        (
            "a relabel of a row not held",
            next,
            Relabelled { id: b },
            Some(other.clone()),
        ),
        (
            "a replacement of a row not held",
            next,
            Replaced {
                old: b,
                new: again.id,
            },
            Some(again),
        ),
        (
            "a replacement under another key",
            next,
            Replaced { old: a, new: b },
            Some(other.clone()),
        ),
        (
            "a relabel that carries another row",
            next,
            Relabelled { id: a },
            Some(WorkerRow {
                id: b,
                ..held.clone()
            }),
        ),
        (
            "a relabel under another key",
            next,
            Relabelled { id: a },
            Some(WorkerRow {
                facts: facts("http://b:8000", 1),
                ..held.clone()
            }),
        ),
        (
            "a replacement that carries another row",
            next,
            Replaced { old: a, new: b },
            Some(WorkerRow {
                id: identity("http://a:8000", 9),
                ..held.clone()
            }),
        ),
        (
            "a replacement by a held id",
            next,
            Replaced { old: a, new: c },
            Some(WorkerRow {
                id: c,
                ..held.clone()
            }),
        ),
        ("a removal of a row not held", next, Removed { id: b }, None),
        (
            "a removal that tells a row",
            next,
            Removed { id: a },
            Some(held),
        ),
        (
            "a status change of a row not held",
            next,
            StatusChanged {
                id: b,
                from: pending,
                to: ready,
                overloaded: false,
            },
            None,
        ),
        (
            "a status change from another status",
            next,
            StatusChanged {
                id: a,
                from: ready,
                to: pending,
                overloaded: false,
            },
            None,
        ),
    ];
    let stands = |standby: &MemoryStore| {
        let cut = standby.checkpoint();
        (cut.at, cut.epoch, Twin::of(&cut), all(&followed))
    };
    let before = stands(&standby);
    let at = Position {
        seq: before.0.seq + 1,
        term: 1,
    };
    for (misfit, epoch, change, row) in misfits {
        let adopting = followed.adopt(at).expect("the next position");
        standby.follow(at, epoch, change, row);
        assert!(!adopting.landed(), "{misfit}");
        drop(adopting);
        assert_eq!(stands(&standby), before, "{misfit}");
    }
    let adopting = followed.adopt(at).expect("the next position");
    standby.follow(at, next, Registered { id: b }, Some(other));
    assert!(adopting.landed());
    assert_eq!(standby.epoch(), next);
}

#[test]
fn a_change_over_a_member_that_comes_with_no_row_before_is_not_written() {
    use MembershipChange::{Relabelled, Removed, Replaced, StatusChanged};
    let (leader, led) = journaled(64);
    leader.set_term(1);
    let a = leader.upsert(facts("http://a:8000", 1)).id();
    leader.upsert(facts("http://b:8000", 1));
    let (standby, followed) = journaled(64);
    for entry in &all(&led) {
        follows(&standby, &followed, entry);
    }
    let held = standby.row(a).expect("the row");
    let relabelled = WorkerRow {
        revision: held.revision + 1,
        ..held.clone()
    };
    let next_life = WorkerRow {
        id: identity("http://a:8000", 2),
        facts: facts("http://a:8000", 2),
        ..held.clone()
    };
    let (from, to) = (held.status, WorkerStatus::Ready);
    let replaced = Replaced {
        old: a,
        new: next_life.id,
    };
    let changes = [
        ("a change in place", Relabelled { id: a }, Some(relabelled)),
        ("a key's next life", replaced, Some(next_life)),
        ("a removal", Removed { id: a }, None),
        (
            "a status",
            StatusChanged {
                id: a,
                from,
                to,
                overloaded: false,
            },
            None,
        ),
    ];
    let stands = |standby: &MemoryStore| {
        let cut = standby.checkpoint();
        (cut.at, cut.epoch, Twin::of(&cut), all(&followed))
    };
    let before = stands(&standby);
    let next = standby.epoch() + 1;
    let at = Position {
        seq: before.0.seq + 1,
        term: 1,
    };
    for (kind, change, row) in &changes {
        let adopting = followed.adopt(at).expect("the next position");
        standby.follow_handed(at, next, *change, row.clone(), None);
        assert!(!adopting.landed(), "{kind}");
        drop(adopting);
        assert_eq!(stands(&standby), before, "{kind}");
    }
    let wrong = [
        (
            "another revision",
            WorkerRow {
                revision: held.revision + 7,
                ..held.clone()
            },
        ),
        (
            "another member's key",
            WorkerRow {
                facts: facts("http://b:8000", 1),
                ..held.clone()
            },
        ),
        (
            "a key no member holds",
            WorkerRow {
                facts: facts("http://c:8000", 1),
                ..held.clone()
            },
        ),
    ];
    for (kind, mut handed) in wrong {
        let adopting = followed.adopt(at).expect("the next position");
        standby.follow_handed(at, next, Removed { id: a }, None, Some(&mut handed));
        assert!(!adopting.landed(), "{kind}");
        drop(adopting);
        assert_eq!(stands(&standby), before, "{kind}");
    }
    let (kind, change, row) = &changes[0];
    let adopting = followed.adopt(at).expect("the next position");
    standby.follow_handed(at, next, *change, row.clone(), standby.row(a).as_mut());
    assert!(adopting.landed(), "{kind}");
    assert_eq!(standby.epoch(), next);
    assert_eq!(
        standby.row(a),
        None,
        "the store keeps no row the handed entry laid"
    );
    let words = standby.revision_and_status(a);
    let laid = (held.revision + 1, held.status);
    assert_eq!(words, Some(laid), "its revision and its status stand");
}

#[test]
fn a_bare_change_over_a_member_the_handed_entry_wrote_is_not_written() {
    use MembershipChange::{Registered, Relabelled, Removed, Replaced, StatusChanged};
    let (standby, followed) = journaled(64);
    let at = |seq| Position { seq, term: 1 };
    let row = WorkerRow {
        id: identity("http://a:8000", 1),
        facts: facts("http://a:8000", 1),
        status: WorkerStatus::Pending,
        overloaded: false,
        revision: 1,
        admitted_at: Instant::now(),
        maker: Default::default(),
    };
    let a = row.id;
    let adopting = followed.adopt(at(1)).expect("the next position");
    standby.follow_term(at(1));
    drop(adopting);
    let adopting = followed.adopt(at(2)).expect("the next position");
    standby.follow_handed(at(2), 1, Registered { id: a }, Some(row.clone()), None);
    assert!(adopting.landed(), "a registration comes with no row before");
    drop(adopting);
    assert_eq!(standby.row(a), None, "the store kept no row");
    let relabelled = WorkerRow {
        revision: 2,
        ..row.clone()
    };
    let next_life = WorkerRow {
        id: identity("http://a:8000", 2),
        facts: facts("http://a:8000", 2),
        ..row.clone()
    };
    let (from, to) = (WorkerStatus::Pending, WorkerStatus::Ready);
    let replaced = Replaced {
        old: a,
        new: next_life.id,
    };
    let changes = [
        (
            "a change in place",
            Relabelled { id: a },
            Some(relabelled.clone()),
        ),
        ("a key's next life", replaced, Some(next_life)),
        ("a removal", Removed { id: a }, None),
        (
            "a status",
            StatusChanged {
                id: a,
                from,
                to,
                overloaded: false,
            },
            None,
        ),
    ];
    let stands = |standby: &MemoryStore| {
        let words = standby.revision_and_status(a);
        (standby.epoch(), all(&followed), words)
    };
    let before = stands(&standby);
    assert_eq!(before.2, Some((1, from)));
    for (kind, change, laid) in &changes {
        let adopting = followed.adopt(at(3)).expect("the next position");
        standby.follow(at(3), 2, *change, laid.clone());
        assert!(!adopting.landed(), "{kind}");
        drop(adopting);
        assert_eq!(stands(&standby), before, "{kind}");
    }
    let mut held = row;
    let adopting = followed.adopt(at(3)).expect("the next position");
    let change = Relabelled { id: a };
    standby.follow_handed(at(3), 2, change, Some(relabelled), Some(&mut held));
    assert!(adopting.landed());
    assert_eq!(standby.revision_and_status(a), Some((2, from)));
}

#[test]
fn a_bare_status_of_a_member_the_handed_entry_wrote_lands_where_no_log_is_told() {
    let store = MemoryStore::new();
    let row = WorkerRow {
        id: identity("http://a:8000", 1),
        facts: facts("http://a:8000", 1),
        status: WorkerStatus::Pending,
        overloaded: false,
        revision: 1,
        admitted_at: Instant::now(),
        maker: Default::default(),
    };
    let a = row.id;
    let registered = MembershipChange::Registered { id: a };
    store.follow_handed(Position::default(), 1, registered, Some(row), None);
    assert_eq!(store.epoch(), 1, "the handed registration landed");
    let (from, to) = (WorkerStatus::Pending, WorkerStatus::Ready);
    let status = MembershipChange::StatusChanged {
        id: a,
        from,
        to,
        overloaded: false,
    };
    store.follow(Position::default(), 2, status, None);
    assert_eq!(store.epoch(), 2, "the status landed");
    assert_eq!(store.revision_and_status(a), Some((1, to)));
}

#[cfg(feature = "worker-host")]
#[test]
fn a_told_status_with_no_models_of_a_member_the_handed_entry_wrote_is_not_written() {
    use crate::store::{HealthWrite, LeadWord};
    let (store, log) = journaled(64);
    let at = |seq| Position { seq, term: 1 };
    let row = WorkerRow {
        id: identity("http://a:8000", 1),
        facts: facts("http://a:8000", 1),
        status: WorkerStatus::Pending,
        overloaded: false,
        revision: 1,
        admitted_at: Instant::now(),
        maker: Default::default(),
    };
    let a = row.id;
    let adopting = log.adopt(at(1)).expect("the next position");
    store.follow_term(at(1));
    drop(adopting);
    let adopting = log.adopt(at(2)).expect("the next position");
    let registered = MembershipChange::Registered { id: a };
    store.follow_handed(at(2), 1, registered, Some(row), None);
    assert!(adopting.landed(), "a registration comes with no row before");
    drop(adopting);
    assert_eq!(store.row(a), None, "the store kept no row");
    store.set_term(2);
    let (from, to) = (WorkerStatus::Pending, WorkerStatus::Ready);
    let stands = || (store.epoch(), all(&log), store.revision_and_status(a));
    let before = stands();
    assert_eq!(before.2, Some((1, from)));
    let told = store.status_told(a, to, 1, LeadWord::FREE, None);
    assert_eq!(told, HealthWrite::Stale, "no row names the models to tell");
    assert_eq!(stands(), before);
    let models: Arc<[String]> = Arc::from(vec!["m".to_owned()]);
    let told = store.status_told(a, to, 1, LeadWord::FREE, Some(models));
    assert_eq!(told, HealthWrite::Moved { from, to });
    assert_eq!(store.revision_and_status(a), Some((1, to)));
    assert_eq!(all(&log).len(), before.1.len() + 1, "one entry more");
}

#[test]
fn a_followed_row_keeps_the_instant_it_was_admitted_at() {
    let (standby, followed) = journaled(64);
    let at = |seq| Position { seq, term: 1 };
    let row = WorkerRow {
        id: identity("http://a:8000", 1),
        facts: facts("http://a:8000", 1),
        status: WorkerStatus::Pending,
        overloaded: false,
        revision: 1,
        admitted_at: Instant::now(),
        maker: Default::default(),
    };
    let id = row.id;
    let adopting = followed.adopt(at(1)).expect("the next position");
    standby.follow_term(at(1));
    drop(adopting);
    let adopting = followed.adopt(at(2)).expect("the next position");
    standby.follow(
        at(2),
        1,
        MembershipChange::Registered { id },
        Some(row.clone()),
    );
    drop(adopting);
    // An event's row crosses with the instant of its apply: the instant
    // the row was admitted at stays.
    let relabelled = WorkerRow {
        revision: 2,
        admitted_at: row.admitted_at + Duration::from_secs(5),
        ..row.clone()
    };
    let adopting = followed.adopt(at(3)).expect("the next position");
    standby.follow(
        at(3),
        2,
        MembershipChange::Relabelled { id },
        Some(relabelled),
    );
    assert!(adopting.landed());
    let held = standby.row(id).expect("the row");
    assert_eq!((held.revision, held.admitted_at), (2, row.admitted_at));
}

#[test]
fn a_followed_row_keeps_the_maker_its_leader_wrote() {
    use crate::store::Registrant;

    let (standby, followed) = journaled(64);
    let at = |seq| Position { seq, term: 1 };
    let found = Registrant::provider("cluster", "pods/a").expect("a whole maker");
    let row = WorkerRow {
        id: identity("http://a:8000", 1),
        facts: facts("http://a:8000", 1),
        status: WorkerStatus::Pending,
        overloaded: false,
        revision: 1,
        admitted_at: Instant::now(),
        maker: found.clone(),
    };
    let id = row.id;
    let adopting = followed.adopt(at(1)).expect("the next position");
    standby.follow_term(at(1));
    drop(adopting);
    let adopting = followed.adopt(at(2)).expect("the next position");
    standby.follow(
        at(2),
        1,
        MembershipChange::Registered { id },
        Some(row.clone()),
    );
    drop(adopting);
    let relabelled = WorkerRow { revision: 2, ..row };
    let adopting = followed.adopt(at(3)).expect("the next position");
    standby.follow(
        at(3),
        2,
        MembershipChange::Relabelled { id },
        Some(relabelled),
    );
    assert!(adopting.landed());
    let held = standby.row(id).expect("the row");
    assert_eq!((held.revision, held.maker), (2, found));
}

fn generation(number: u64) -> AppliedSpec {
    let mut document = PolicySpec::preset("round_robin").expect("a preset of this build");
    document.generation = number;
    AppliedSpec::validate(&document).expect("a preset validates")
}

fn generations(log: &Log) -> Vec<(Position, u64)> {
    all(log)
        .iter()
        .filter_map(|entry| match entry.event {
            Event::Generation { generation } => Some((entry.at, generation)),
            _ => None,
        })
        .collect()
}

#[test]
fn a_generation_takes_a_place_under_a_term_and_a_take_tells_the_standing_one() {
    let at = |seq, term| Position { seq, term };
    let (unbound, log) = journaled(16);
    unbound.set_term(1);
    assert_eq!(generations(&log), []);
    assert_eq!(log.head(), at(1, 1));

    let (store, log) = journaled(16);
    store.apply(generation(3)).expect("above the unbound one");
    assert_eq!(log.head(), Position::default());
    store.set_term(1);
    let start = Entry {
        at: at(1, 1),
        event: Event::Term,
    };
    assert_eq!(all(&log)[0], start);
    assert_eq!(generations(&log), [(at(2, 1), 3)]);
    store.upsert(facts("grpc://a:9000", 1));
    store.apply(generation(4)).expect("above the standing one");
    assert_eq!(generations(&log), [(at(2, 1), 3), (at(4, 1), 4)]);
    assert_eq!(log.head(), at(4, 1));
    store
        .apply(generation(4))
        .expect_err("not above the standing one");
    assert_eq!(log.head(), at(4, 1));
    store.set_term(2);
    assert_eq!(generations(&log).last(), Some(&(at(6, 2), 4)));
}

#[test]
fn a_standby_follows_a_generation_at_its_leaders_place() {
    let (leader, led) = journaled(16);
    let (standby, log) = journaled(16);
    leader.set_term(1);
    leader.apply(generation(2)).expect("above the unbound one");
    leader.apply(generation(5)).expect("above the standing one");
    let entries = all(&led);
    let (start, told) = entries.split_first().expect("the term's start");
    log.join(start.at).expect("the leader's first place");
    standby.follow_term(start.at);
    for entry in told {
        let Event::Generation { generation: number } = entry.event else {
            panic!("the leader wrote no row: {entry:?}");
        };
        let adopting = log.adopt(entry.at).expect("the next position");
        standby
            .follow_generation(entry.at, generation(number))
            .expect("above its own");
        assert!(adopting.landed(), "{entry:?}");
    }
    assert_eq!(all(&log), entries, "the leader's history, place by place");
    assert_eq!(standby.snapshot().spec().generation(), 5);
    assert_eq!(log.followed(), Some(1), "it leads nothing by it");

    let next = Position {
        seq: log.head().seq + 1,
        term: 1,
    };
    let adopting = log.adopt(next).expect("the next position");
    standby
        .follow_generation(next, generation(5))
        .expect_err("not above its own");
    assert!(!adopting.landed());
    let adopting = log.adopt(next).expect("the next position");
    standby.follow_generation_place(next, 5);
    assert!(adopting.landed());
    assert_eq!(generations(&log).last(), Some(&(next, 5)));
    assert_eq!(standby.snapshot().spec().generation(), 5);
}
