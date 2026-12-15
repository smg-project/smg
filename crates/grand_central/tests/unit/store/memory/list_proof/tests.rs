//! The word that says whether a leader's list is proven: which take
//! starts it unproven, which opening dates its bound, what each reader
//! reads of it, where the bound ends it, and that it goes one way.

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

/// What a case of another module reads of the word, which no entry tells.
impl MemoryStore {
    /// How long a list stays unproven at most, from where its replica's
    /// lead first opens.
    pub(crate) const UNPROVEN_FOR: Duration = UNPROVEN_FOR;
}

/// The registration of one worker under `key`.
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

/// Tells the row `id` of `store` the `status`, as a holder tells one.
fn told(store: &MemoryStore, id: WorkerId, status: WorkerStatus) {
    let row = store.row(id).expect("the row the case registered");
    let moved = store.set_status(id, status, row.revision);
    assert!(moved.is_some(), "the status moves: {status:?}");
}

/// What the three readers read at `at`: whether the list is unproven,
/// whether the leader decides nothing, and whether a watch is held. The
/// watch asks last: it is the one reader that turns the word.
fn read(store: &MemoryStore, at: Instant) -> [bool; 3] {
    [
        store.list_unproven(at),
        store.decides_nothing(at),
        store.holds_watch(at),
    ]
}

/// A store whose replica took no lead holds no watch and decides, and a
/// watch that asked left the word as it was: the first take still starts
/// it. An opening bears no word: the take alone does.
#[test]
fn a_store_that_took_no_lead_holds_no_watch_and_its_first_take_still_starts_the_word() {
    let store = MemoryStore::new();
    let now = Instant::now();
    assert_eq!(read(&store, now), [false; 3]);
    store.lead_opened(now);
    assert_eq!(read(&store, now), [false; 3]);
    store.lead_taken();
    assert!(store.list_unproven(now));
}

/// The first take over no row starts the list unproven, and the first
/// opening of its lead dates the bound. The bound ends the word at every
/// reader: none waits for a task to turn it.
#[test]
fn a_first_take_over_no_row_starts_the_list_unproven_until_the_bound_from_its_opening() {
    let store = MemoryStore::new();
    let taken = Instant::now();
    store.lead_taken();
    // The lead opens ten seconds behind the take: the bound counts from
    // there, and the take's ten seconds are none of it.
    let opened = taken + 10 * SECOND;
    store.lead_opened(opened);
    let last = opened + UNPROVEN_FOR - MICRO;
    assert!(store.list_unproven(taken));
    assert!(store.list_unproven(last));
    assert_eq!(read(&store, opened + UNPROVEN_FOR), [false; 3]);
    // The word itself stands as the opening left it: a read inside the
    // bound is still answered by it.
    assert!(store.list_unproven(last));
}

/// A take whose lead has not opened bears the word with no bound: no row
/// is written there, so nothing can prove the list and no clock ends it.
/// A watch held there stays held across the date, to the bound. A proof
/// ends an undated word for good, and no opening behind it dates one.
#[test]
fn a_take_whose_lead_has_not_opened_bears_the_word_with_no_bound() {
    let store = MemoryStore::new();
    let taken = Instant::now();
    store.lead_taken();
    let far = taken + 1_000 * UNPROVEN_FOR;
    assert_eq!(read(&store, far), [true, false, true]);
    assert_eq!(read(&store, far), [true; 3]);
    let opened = taken + 10 * SECOND;
    store.lead_opened(opened);
    assert_eq!(read(&store, opened + UNPROVEN_FOR - MICRO), [true; 3]);
    assert_eq!(read(&store, opened + UNPROVEN_FOR), [false; 3]);

    let proven = MemoryStore::new();
    proven.lead_taken();
    assert!(proven.list_owes_a_look());
    proven.list_proven();
    proven.lead_opened(taken);
    assert_eq!(read(&proven, taken), [false; 3]);
    assert!(!proven.list_owes_a_look());
}

/// A take over a store that holds a row leaves the list proven, whatever
/// the row's status: a standby holds its leader's rows, and a pending one
/// is told as it stands. Its lead's opening dates nothing.
#[test]
fn a_take_over_a_row_leaves_the_list_proven() {
    let standby = MemoryStore::new();
    let id = standby.upsert(member("http://w0:8000")).id();
    let row = standby.row(id).expect("the row the case registered");
    assert_eq!(row.status, WorkerStatus::Pending);
    let taken = Instant::now();
    standby.lead_taken();
    assert_eq!(read(&standby, taken), [false; 3]);
    standby.lead_opened(taken);
    assert_eq!(read(&standby, taken), [false; 3]);
}

/// The word goes one way: a later take turns nothing, and neither does a
/// later opening. A lead given up and taken again proved no row: the word
/// stays unproven under its first bound, a held watch and all, over no
/// row and over a row the replica registered itself meanwhile. A proven
/// list stays proven at every take and at every opening.
#[test]
fn a_later_take_and_a_later_opening_keep_the_word_and_its_first_bound() {
    let store = MemoryStore::new();
    let opened = Instant::now();
    store.lead_taken();
    store.lead_opened(opened);
    assert!(store.holds_watch(opened));
    store.lead_taken();
    store.lead_opened(opened + SECOND);
    assert_eq!(read(&store, opened + SECOND), [true; 3]);
    store.upsert(member("http://w0:8000"));
    store.lead_taken();
    store.lead_opened(opened + 2 * SECOND);
    assert_eq!(read(&store, opened + UNPROVEN_FOR - MICRO), [true; 3]);
    assert_eq!(read(&store, opened + UNPROVEN_FOR), [false; 3]);
    store.list_proven();
    store.lead_taken();
    store.lead_opened(opened + 3 * SECOND);
    assert_eq!(read(&store, opened + 3 * SECOND), [false; 3]);
}

/// An unproven word owes a look until a look turns it, ahead of its date
/// and past its bound too: the feed's task asks no clock for whether it
/// looks, so the look that finds the bound passed is always made.
#[test]
fn an_unproven_word_owes_a_look_until_one_turns_it_and_past_its_bound_too() {
    let store = MemoryStore::new();
    assert!(!store.list_owes_a_look(), "no take yet");
    let opened = Instant::now();
    store.lead_taken();
    assert!(store.list_owes_a_look(), "ahead of the opening");
    store.lead_opened(opened);
    assert!(store.list_owes_a_look());
    assert!(!store.list_unproven(opened + UNPROVEN_FOR), "the bound");
    assert!(store.list_owes_a_look(), "no look said so yet");
    store.list_proven();
    assert!(!store.list_owes_a_look());
    // A list proven at its first take owes none.
    let standby = MemoryStore::new();
    standby.upsert(member("http://w0:8000"));
    standby.lead_taken();
    assert!(!standby.list_owes_a_look());
}

/// The leader decides as it did until it holds its first watch for the
/// word. From there it decides nothing until the list is proven or the
/// bound passes, whether a watch is held at that instant or not: the
/// store counts no stream. The bit moves no bound.
#[test]
fn the_first_held_watch_turns_the_word_and_the_leader_decides_nothing_until_it_is_proven() {
    let store = MemoryStore::new();
    let opened = Instant::now();
    store.lead_taken();
    store.lead_opened(opened);
    assert!(!store.decides_nothing(opened));
    assert!(store.holds_watch(opened + SECOND));
    let last = opened + UNPROVEN_FOR - MICRO;
    assert_eq!(read(&store, opened + SECOND), [true; 3]);
    assert_eq!(read(&store, last), [true; 3]);
    assert_eq!(read(&store, opened + UNPROVEN_FOR), [false; 3]);
    // The proof ends it inside the bound, for good.
    store.list_proven();
    assert_eq!(read(&store, opened + SECOND), [false; 3]);
    assert_eq!(read(&store, last), [false; 3]);
}

/// The rows read proven where one stands and none is pending, and the
/// epoch read with them moves at a row's write and at a status's: a
/// reader that finds it unmoved knows that neither landed.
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
    // A verdict that turns is a verdict: the rows read proven, at the
    // epoch its write stepped.
    told(&store, first, WorkerStatus::NotReady);
    let turned = store.list_proof().expect("no row is pending");
    assert_eq!((turned, turned > proven), (store.epoch(), true));
    // A registration's row waits for its own.
    store.upsert(member("http://w2:8000"));
    assert_eq!(store.list_proof(), None);
    assert!(store.epoch() > turned);
}
