//! What a file of leases remembers behind the end of a dispatch deadline:
//! its two bounds, the ways a lease leaves it, and the places it keeps.

use std::time::{Duration, Instant};

use super::{Key, Remembered, Tables, AGED_AN_END};
use crate::{
    engine::view::WorkerId,
    store::{
        leases::{LeaseRecord, LeaseState, PickRecord, Sides},
        GatewayId,
    },
    tracking::lease::{Lease, LeaseId, REMEMBERED, REMEMBERED_FOR},
};

/// What the store's cases read of what a file remembers.
impl Remembered {
    /// How many leases the file remembers, and how many places stand.
    pub(in crate::store::memory) fn held(&self) -> (usize, usize) {
        let held = |tables: &Tables| (tables.leases.len(), tables.order.len());
        self.0.as_deref().map_or((0, 0), held)
    }

    /// The room each of the two tables holds, in leases and in places.
    fn room(&self) -> (usize, usize) {
        let room = |tables: &Tables| (tables.leases.capacity(), tables.order.capacity());
        self.0.as_deref().map_or((0, 0), room)
    }
}

/// The key of `gateway`'s lease `id`.
fn key(gateway: u64, id: u64) -> Key {
    (GatewayId(gateway), LeaseId(id))
}

/// Both parts of a single's lease under `key`, as the end of its dispatch
/// deadline finds it at `now`.
fn single(key: Key, now: Instant) -> Sides {
    let record = LeaseRecord {
        lease: Lease {
            id: key.1,
            ..Lease::default()
        },
        gateway: key.0,
        request: key.1 .0,
        target: WorkerId(7),
        picked: PickRecord::default(),
        decode: None,
        untold: false,
        term: 1,
        issued_at: now,
        dispatch_deadline: now,
        state: LeaseState::ISSUED,
    };
    Sides {
        record,
        decode: None,
    }
}

/// `table` keeps gateway 1's lease `id`, ended at `ended`: whether its
/// place is the first.
fn keep(table: &mut Remembered, id: u64, ended: Instant) -> bool {
    let key = key(1, id);
    table.keep(key, single(key, ended), false, (false, 0), ended)
}

/// Whether `table` answers gateway 1's lease `id` at `now`.
fn remembers(table: &mut Remembered, id: u64, now: Instant) -> bool {
    table.get(&key(1, id), now).is_some()
}

#[test]
fn a_file_remembers_the_last_4096_ends_and_the_oldest_leaves_first() {
    let (mut table, t0) = (Remembered::default(), Instant::now());
    assert_eq!(REMEMBERED, 4_096);
    let ends = REMEMBERED as u64 + 1;
    for id in 1..=ends {
        keep(&mut table, id, t0);
    }
    assert_eq!(table.held(), (REMEMBERED, REMEMBERED));
    assert!(!remembers(&mut table, 1, t0), "the first end left");
    assert!(remembers(&mut table, 2, t0), "the second stands");
    assert!(remembers(&mut table, ends, t0), "and so does the last");
}

#[test]
fn a_lease_is_found_one_second_inside_its_age_and_is_gone_at_it() {
    let (mut table, t0) = (Remembered::default(), Instant::now());
    assert_eq!(REMEMBERED_FOR, Duration::from_secs(120));
    keep(&mut table, 1, t0);
    keep(&mut table, 2, t0);
    let inside = t0 + REMEMBERED_FOR - Duration::from_secs(1);
    assert!(remembers(&mut table, 1, inside));
    assert!(!remembers(&mut table, 2, t0 + REMEMBERED_FOR), "at its age");
    // A read at the age lets the lease go, and its place stands until the
    // front reaches it.
    assert!(!remembers(&mut table, 2, t0), "the read let it go");
    assert_eq!(table.held(), (1, 2));
}

#[test]
fn the_sweep_lets_every_aged_place_go_and_an_end_two_at_most() {
    let (mut table, t0) = (Remembered::default(), Instant::now());
    assert_eq!(AGED_AN_END, 2);
    for id in 1..=5 {
        keep(&mut table, id, t0);
    }
    assert_eq!(table.first_leaves(), Some(t0 + REMEMBERED_FOR));
    // An end at the first five's age lets two of their places go and takes
    // one: the other three stand, and answer no dispatch.
    let late = t0 + REMEMBERED_FOR;
    assert!(!keep(&mut table, 6, late), "the first place is an aged one");
    assert_eq!(table.held(), (4, 4));
    assert!(
        !remembers(&mut table, 3, late),
        "an aged lease answers none"
    );
    // The sweep's pass lets every aged place go.
    table.forget_aged(late);
    assert_eq!(table.held(), (1, 1));
    assert!(remembers(&mut table, 6, late));
    assert_eq!(table.first_leaves(), Some(late + REMEMBERED_FOR));
}

#[test]
fn a_file_that_remembers_nothing_holds_no_table() {
    let (mut table, t0) = (Remembered::default(), Instant::now());
    // One word in its file, whatever it remembers: a file keeps its size.
    assert_eq!(size_of::<Remembered>(), size_of::<usize>());
    assert_eq!(table.room(), (0, 0), "none before its first end");
    assert!(keep(&mut table, 1, t0), "the first place asks the sweep");
    assert!(!keep(&mut table, 2, t0), "a place behind it asks nothing");
    assert_ne!(table.room(), (0, 0));
    table.forget_aged(t0 + REMEMBERED_FOR);
    assert_eq!((table.held(), table.room()), ((0, 0), (0, 0)));
    assert_eq!(table.first_leaves(), None);
}

#[test]
fn a_lease_leaves_by_a_take_a_word_its_gateway_or_its_files_emptying() {
    let (mut table, t0) = (Remembered::default(), Instant::now());
    for id in 1..=4 {
        keep(&mut table, id, t0);
    }
    let other = key(2, 9);
    table.keep(other, single(other, t0), true, (true, 7), t0);
    // A dispatch takes the lease out, with what its filing said.
    let taken = table.take(&key(1, 1)).expect("remembered");
    assert_eq!((taken.sides, taken.keyed), (single(key(1, 1), t0), false));
    assert_eq!((taken.canary, taken.prefill_row), (false, 0));
    assert!(!remembers(&mut table, 1, t0), "taken once");
    // A release or an end forgets it.
    table.forget(&key(1, 2));
    assert!(!remembers(&mut table, 2, t0));
    // Its gateway goes, and takes no other gateway's lease along.
    table.forget_gateways(&[GatewayId(1)]);
    assert!(!remembers(&mut table, 3, t0) && !remembers(&mut table, 4, t0));
    let kept = table.take(&other).expect("another gateway's stands");
    assert_eq!((kept.keyed, kept.canary, kept.prefill_row), (true, true, 7));
    // Each place stands until the front reaches it, whoever took its lease.
    assert_eq!(table.held(), (0, 5));
    // Its file is emptied.
    keep(&mut table, 5, t0);
    table.clear();
    assert_eq!((table.held(), table.room()), ((0, 0), (0, 0)));
}

#[test]
fn a_lease_kept_again_under_its_key_outlives_the_place_of_its_first_end() {
    let (mut table, t0) = (Remembered::default(), Instant::now());
    keep(&mut table, 1, t0);
    table.take(&key(1, 1)).expect("remembered");
    let again = t0 + Duration::from_secs(60);
    keep(&mut table, 1, again);
    // The first end's place leaves at that end's age: the lease the second
    // end kept is none of its own.
    table.forget_aged(t0 + REMEMBERED_FOR);
    assert_eq!(table.held(), (1, 1));
    assert!(remembers(&mut table, 1, t0 + REMEMBERED_FOR));
    table.forget_aged(again + REMEMBERED_FOR);
    assert_eq!(table.held(), (0, 0));
}

/// A held lease stands in no place. The bound of the places lets it go
/// for no later end, and its own key's place leaves without it. A
/// dispatch takes it, and the last one out of a file that keeps no place
/// takes both tables with it.
#[cfg(feature = "controller")]
#[test]
fn a_held_lease_is_let_go_by_no_later_end_and_leaves_no_table_behind() {
    let (mut table, t0) = (Remembered::default(), Instant::now());
    let later = t0 + Duration::from_secs(1);
    keep(&mut table, 1, t0);
    let held = key(1, 1);
    table.hold(held, single(held, later), true, (true, 7), later);
    for id in 2..=1 + u64::try_from(REMEMBERED).expect("a count") {
        keep(&mut table, id, later);
    }
    // Its first end's place left at the bound: the held lease stands,
    // with the words it was held under.
    assert_eq!(table.held(), (REMEMBERED + 1, REMEMBERED));
    assert!(remembers(&mut table, 1, later) && remembers(&mut table, 2, later));
    let kept = table.take(&held).expect("the held lease");
    assert_eq!((kept.keyed, kept.canary, kept.prefill_row), (true, true, 7));
    assert_eq!(table.held(), (REMEMBERED, REMEMBERED));

    let mut alone = Remembered::default();
    alone.hold(held, single(held, t0), false, (false, 0), t0);
    assert_eq!(alone.held(), (1, 0));
    // No place leaves for it at an end's pass, and it leaves at its age
    // where a word asks for it.
    alone.forget_aged(t0 + REMEMBERED_FOR);
    assert_eq!(alone.held(), (1, 0));
    assert!(alone.take(&held).is_some());
    assert_eq!((alone.held(), alone.room()), ((0, 0), (0, 0)));
}
