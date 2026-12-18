//! The first take sets the list's proof state. The first opening after that take starts the
//! timeout only if the list is still unproven.

use std::time::{Duration, Instant};

use super::UNPROVEN_FOR;
use crate::{
    engine::view::WorkerId,
    store::{MemoryStore, WorkerFacts, WorkerStatus},
};

mod after_following;

const SECOND: Duration = Duration::from_secs(1);

/// One step of the store's clock.
const MICRO: Duration = Duration::from_micros(1);

impl MemoryStore {
    pub(crate) const UNPROVEN_FOR: Duration = UNPROVEN_FOR;
}

fn member(key: &str) -> WorkerFacts {
    WorkerFacts {
        key: key.to_owned(),
        engine: key.to_owned(),
        incarnation: 1,
        models: vec!["model-a".to_owned()],
        dp_size: 1,
        ..WorkerFacts::default()
    }
}

fn told(store: &MemoryStore, id: WorkerId, status: WorkerStatus) {
    let row = store.row(id).expect("the row the case registered");
    let moved = store.set_status(id, status, row.revision);
    assert!(moved.is_some(), "the status moves: {status:?}");
}

/// Read the watch last because only it can change the word among these readers.
fn read(store: &MemoryStore, at: Instant) -> [bool; 3] {
    [
        store.list_unproven(at),
        store.decides_nothing(at),
        store.holds_watch(at),
    ]
}

#[test]
fn a_store_that_took_no_lead_holds_no_watch_and_its_first_take_still_starts_the_word() {
    let store = MemoryStore::new();
    let now = Instant::now();
    assert_eq!(read(&store, now), [false; 3]);
    store.lead_opened(now);
    assert_eq!(read(&store, now), [false; 3]);
    store.lead_taken(1, true);
    assert!(store.list_unproven(now));
}

/// Each reader checks the bound without waiting for a task to clear the word.
#[test]
fn a_first_take_over_no_row_starts_the_list_unproven_until_the_bound_from_its_opening() {
    let store = MemoryStore::new();
    let taken = Instant::now();
    store.lead_taken(1, true);
    let opened = taken + 10 * SECOND;
    store.lead_opened(opened);
    let last = opened + UNPROVEN_FOR - MICRO;
    assert!(store.list_unproven(taken));
    assert!(store.list_unproven(last));
    assert_eq!(read(&store, opened + UNPROVEN_FOR), [false; 3]);
    // Reading at the bound leaves the word intact for earlier timestamps.
    assert!(store.list_unproven(last));
}

/// This lead writes no rows before opening. Opening preserves a held watch or explicit proof.
#[test]
fn a_take_whose_lead_has_not_opened_bears_the_word_with_no_bound() {
    let store = MemoryStore::new();
    let taken = Instant::now();
    store.lead_taken(1, true);
    let far = taken + 1_000 * UNPROVEN_FOR;
    assert_eq!(read(&store, far), [true, false, true]);
    assert_eq!(read(&store, far), [true; 3]);
    let opened = taken + 10 * SECOND;
    store.lead_opened(opened);
    assert_eq!(read(&store, opened + UNPROVEN_FOR - MICRO), [true; 3]);
    assert_eq!(read(&store, opened + UNPROVEN_FOR), [false; 3]);

    let proven = MemoryStore::new();
    proven.lead_taken(1, true);
    assert!(proven.list_owes_a_look());
    proven.list_proven();
    proven.lead_opened(taken);
    assert_eq!(read(&proven, taken), [false; 3]);
    assert!(!proven.list_owes_a_look());
}

/// A standby inherits its leader's rows as they stand, even pending ones.
#[test]
fn a_take_over_a_row_leaves_the_list_proven() {
    let standby = MemoryStore::new();
    let id = standby.upsert(member("http://w0:8000")).id();
    let row = standby.row(id).expect("the row the case registered");
    assert_eq!(row.status, WorkerStatus::Pending);
    let taken = Instant::now();
    standby.lead_taken(1, true);
    assert_eq!(read(&standby, taken), [false; 3]);
    standby.lead_opened(taken);
    assert_eq!(read(&standby, taken), [false; 3]);
}

/// Taking the lead again proves nothing, even after local registration, and cannot undo proof.
#[test]
fn a_later_take_and_a_later_opening_keep_the_word_and_its_first_bound() {
    let store = MemoryStore::new();
    let opened = Instant::now();
    store.lead_taken(1, true);
    store.lead_opened(opened);
    assert!(store.holds_watch(opened));
    store.lead_taken(1, true);
    store.lead_opened(opened + SECOND);
    assert_eq!(read(&store, opened + SECOND), [true; 3]);
    store.upsert(member("http://w0:8000"));
    store.lead_taken(1, true);
    store.lead_opened(opened + 2 * SECOND);
    assert_eq!(read(&store, opened + UNPROVEN_FOR - MICRO), [true; 3]);
    assert_eq!(read(&store, opened + UNPROVEN_FOR), [false; 3]);
    store.list_proven();
    store.lead_taken(1, true);
    store.lead_opened(opened + 3 * SECOND);
    assert_eq!(read(&store, opened + 3 * SECOND), [false; 3]);
}

/// The feed ignores the clock when deciding whether to look, so it can detect expiry.
#[test]
fn an_unproven_word_owes_a_look_until_one_turns_it_and_past_its_bound_too() {
    let store = MemoryStore::new();
    assert!(!store.list_owes_a_look(), "no take yet");
    let opened = Instant::now();
    store.lead_taken(1, true);
    assert!(store.list_owes_a_look(), "ahead of the opening");
    store.lead_opened(opened);
    assert!(store.list_owes_a_look());
    assert!(!store.list_unproven(opened + UNPROVEN_FOR), "the bound");
    assert!(store.list_owes_a_look(), "no look said so yet");
    store.list_proven();
    assert!(!store.list_owes_a_look());
    let standby = MemoryStore::new();
    standby.upsert(member("http://w0:8000"));
    standby.lead_taken(1, true);
    assert!(!standby.list_owes_a_look());
}

/// The first watch held for an unproven list pauses decisions until proof or the original bound,
/// even if the watch ends. The store counts no streams.
#[test]
fn the_first_held_watch_turns_the_word_and_the_leader_decides_nothing_until_it_is_proven() {
    let store = MemoryStore::new();
    let opened = Instant::now();
    store.lead_taken(1, true);
    store.lead_opened(opened);
    assert!(!store.decides_nothing(opened));
    assert!(store.holds_watch(opened + SECOND));
    let last = opened + UNPROVEN_FOR - MICRO;
    assert_eq!(read(&store, opened + SECOND), [true; 3]);
    assert_eq!(read(&store, last), [true; 3]);
    assert_eq!(read(&store, opened + UNPROVEN_FOR), [false; 3]);
    store.list_proven();
    assert_eq!(read(&store, opened + SECOND), [false; 3]);
    assert_eq!(read(&store, last), [false; 3]);
}

/// An unchanged epoch rules out both row and status writes since the proof.
#[test]
fn the_rows_read_proven_where_one_stands_and_none_is_pending() {
    let store = MemoryStore::new();
    assert_eq!(store.list_proof(), None, "no row proves nothing");
    let [first, second] =
        ["http://w0:8000", "http://w1:8000"].map(|key| store.upsert(member(key)).id());
    assert_eq!(store.list_proof(), None, "two rows wait for a verdict");
    told(&store, first, WorkerStatus::Ready);
    assert_eq!(store.list_proof(), None, "one row waits still");
    told(&store, second, WorkerStatus::Ready);
    let proven = store.list_proof().expect("no row is pending");
    assert_eq!(proven, store.epoch());
    told(&store, first, WorkerStatus::NotReady);
    let turned = store.list_proof().expect("no row is pending");
    assert_eq!((turned, turned > proven), (store.epoch(), true));
    store.upsert(member("http://w2:8000"));
    assert_eq!(store.list_proof(), None);
    assert!(store.epoch() > turned);
}

#[test]
fn an_unsynced_take_leaves_existing_rows_unproven_and_unprovable_before_opening() {
    let standby = MemoryStore::new();
    let id = standby.upsert(member("http://w0:8000")).id();
    told(&standby, id, WorkerStatus::Ready);
    let taken = Instant::now();
    standby.lead_taken(2, false);
    assert_eq!(standby.list_proof(), None, "unopened lead cannot prove");
    assert_eq!(read(&standby, taken), [true, false, true]);
    let opened = taken + 5 * SECOND;
    standby.lead_opened(opened);
    assert_eq!(standby.list_proof(), Some(standby.list_epoch()));
    assert_eq!(read(&standby, opened + UNPROVEN_FOR - MICRO), [true; 3]);
    assert_eq!(read(&standby, opened + UNPROVEN_FOR), [false; 3]);

    // An unsynced takeover after a proven lead turns the list unproven again.
    standby.list_proven();
    assert_eq!(read(&standby, opened), [false; 3]);
    standby.lead_taken(4, false);
    assert_eq!(standby.list_proof(), None);
    assert_eq!(read(&standby, opened), [true, false, true]);
    let reopened = opened + 10 * SECOND;
    standby.lead_opened(reopened);
    assert_eq!(read(&standby, reopened + UNPROVEN_FOR - MICRO), [true; 3]);
    assert_eq!(read(&standby, reopened + UNPROVEN_FOR), [false; 3]);
}

#[test]
fn stale_proof_or_bound_cannot_overwrite_a_new_unsynced_takeover() {
    let store = MemoryStore::new();
    let id = store.upsert(member("http://w0:8000")).id();
    told(&store, id, WorkerStatus::Ready);
    let first_open = Instant::now();
    store.lead_taken(2, false);
    store.lead_opened(first_open);
    let first_epoch = store.list_proof().expect("first lead is dated");

    // A concurrent unsynced takeover resets the word and bumps list_epoch.
    store.lead_taken(4, false);
    assert!(!store.list_proven_at(first_epoch));
    assert!(!store.list_bound_passed(first_open + UNPROVEN_FOR));
    assert!(store.list_unproven(first_open + UNPROVEN_FOR));

    let second_open = first_open + UNPROVEN_FOR;
    store.lead_opened(second_open);
    assert!(!store.list_proven_at(first_epoch));
    assert!(!store.list_bound_passed(second_open));
    let second_epoch = store.list_proof().expect("second lead is dated");
    assert_ne!(second_epoch, first_epoch);
    assert!(store.list_proven_at(second_epoch));
    assert!(!store.list_unproven(second_open));
}
