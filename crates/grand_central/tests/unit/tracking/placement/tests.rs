use super::{Encoders, Named, Owed, Placement, SendOwed};

/// Recycling rooms keeps both `Encoders` and `Placement` at their existing sizes.
#[test]
fn recycling_rooms_keeps_placement_and_encoders_at_their_sizes() {
    assert_eq!(size_of::<Encoders>(), size_of::<usize>());
    assert_eq!(size_of::<Placement<'static>>(), 104);
}

/// The room behind a placement's one pointer holds an encode request's
/// encoders and the send a placement owes under no lease, in 88 bytes at
/// the most: a placement that owes its send reuses that room from its
/// thread's slot when one is free, and allocates no other.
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

/// The send a placement owes its session table under no lease takes the
/// slot of one owed to the counts, and the slot is no wider for it: the
/// room behind the pointer stays as wide as it was.
#[test]
fn a_send_owed_to_the_session_table_widens_no_slot_of_the_room() {
    assert_eq!(size_of::<Option<Owed>>(), size_of::<SendOwed>());
}

/// A kept placement travels with its request: to the task that streams
/// the response, and behind a pointer several threads share.
#[test]
fn a_kept_placement_crosses_threads_and_borrows_nothing() {
    fn travels<T: Send + Sync + 'static>() {}
    travels::<Placement<'static>>();
}
