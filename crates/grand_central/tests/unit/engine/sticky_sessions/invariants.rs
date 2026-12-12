//! The table's invariants, which a debug build asserts where the state is
//! written. Each case forces the state the invariant rules out.

use std::panic::{catch_unwind, AssertUnwindSafe};

use super::*;

/// A removal stops exactly when the count before it is below the keys removed plus the keys left.
#[test]
fn a_removal_stops_when_the_count_is_below_the_keys_removed_and_left() {
    // (count before, keys removed, keys left in the shard, stops)
    let cases = [
        (0, 1, 0, true),
        (1, 1, 1, true),
        (2, 2, 1, true),
        (1, 1, 0, false),
        (2, 1, 1, false),
        (5, 2, 1, false),
    ];
    for (count, removed, left, stops) in cases {
        let table = SessionTable::new(0);
        table.room.keys.store(count, Ordering::Relaxed);
        let shard: FxHashMap<u64, Entry> = (0..left).map(|key| (key, Entry::default())).collect();
        let removal = catch_unwind(AssertUnwindSafe(|| table.uncount(removed, &shard)));
        assert_eq!(
            removal.is_err(),
            stops,
            "count {count}, removed {removed}, left {left}"
        );
    }
}

/// A count already below the keys held stops the walk that removes one.
#[test]
#[should_panic(expected = "the key count is never below the keys held")]
fn a_removal_from_a_count_below_the_keys_held_stops_in_a_debug_build() {
    let table = SessionTable::new(0);
    table.lookup(s(1), 10, &RULE);
    table.dispatched(s(1), SessionVerdict::Pinned, WorkerId(1), 10);
    table.room.keys.store(0, Ordering::Relaxed);
    table.forget_workers(&[WorkerId(1)]);
}

/// A dispatch that leaves a withdrawn first claim beside a claim stops.
#[test]
#[should_panic(expected = "no claim is held beside a withdrawn first claim")]
fn a_withdrawn_first_claim_beside_a_claim_stops_a_dispatch_in_a_debug_build() {
    let table = SessionTable::new(0);
    let key = s(1).get();
    let entry = Entry {
        pins: [WorkerId(1), WorkerId(0)],
        claim: WorkerId(5),
        leased: WorkerId(9),
        tie: ClaimTie::WithdrawnReturnsToFirstPin,
        ..Entry::default()
    };
    table.shard(key).lock().insert(key, entry);
    table.room.keys.store(1, Ordering::Relaxed);
    table.dispatched(s(1), SessionVerdict::Pinned, WorkerId(1), 0);
}

/// The empty worker id is never an old id the table remembers.
#[test]
#[should_panic(expected = "the renamed-worker map holds no empty id")]
fn remembering_the_empty_id_as_old_stops_in_a_debug_build() {
    SessionTable::new(0).remember(WorkerId(0), WorkerId(5));
}

/// Nor is it a worker's current id there.
#[test]
#[should_panic(expected = "the renamed-worker map holds no empty id")]
fn remembering_the_empty_id_as_new_stops_in_a_debug_build() {
    SessionTable::new(0).remember(WorkerId(5), WorkerId(0));
}
