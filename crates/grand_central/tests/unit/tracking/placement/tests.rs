use super::{Named, Placement, SendOwed};

/// The room behind a placement's one pointer holds an encode request's
/// encoders and the send a placement owes under no lease, in 88 bytes at
/// the most: a placement that owes its send allocates that one room.
/// Under the feature `follower` the room holds a pointer to the tell of a
/// placement its controller did not place, which keeps a room of its own.
#[test]
fn the_room_behind_a_placements_one_pointer_is_88_bytes_at_the_most() {
    assert!(size_of::<Named>() <= 88);
}

/// What a placement keeps of a send it owes under no lease is 56 bytes,
/// in the room behind that pointer.
#[test]
fn a_send_owed_under_no_lease_keeps_56_bytes_behind_that_pointer() {
    assert_eq!(size_of::<SendOwed>(), 56);
}

/// A kept placement travels with its request: to the task that streams
/// the response, and behind a pointer several threads share.
#[test]
fn a_kept_placement_crosses_threads_and_borrows_nothing() {
    fn travels<T: Send + Sync + 'static>() {}
    travels::<Placement<'static>>();
}
