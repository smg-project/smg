use super::{Named, Placement, SendOwed};

/// The room behind a placement's one pointer keeps the allocation class
/// it had: an encode request's encoders, and under the feature `follower`
/// the tell of a placement its controller did not place, in 32 bytes.
#[test]
fn the_room_behind_a_placements_one_pointer_keeps_its_class() {
    assert!(size_of::<Named>() <= 32);
}

/// What a placement keeps of a send it owes under no lease is 56 bytes,
/// in a room of its own behind that pointer: the encoders' room holds a
/// pointer to it and keeps its class.
#[test]
fn a_send_owed_under_no_lease_keeps_56_bytes_in_a_room_of_its_own() {
    assert_eq!(size_of::<SendOwed>(), 56);
}

/// A kept placement travels with its request: to the task that streams
/// the response, and behind a pointer several threads share.
#[test]
fn a_kept_placement_crosses_threads_and_borrows_nothing() {
    fn travels<T: Send + Sync + 'static>() {}
    travels::<Placement<'static>>();
}
