use super::{Encoders, Named, Owed, Placement, SendOwed};

#[test]
fn recycling_rooms_keeps_placement_and_encoders_at_their_sizes() {
    assert_eq!(size_of::<Encoders>(), size_of::<usize>());
    assert_eq!(size_of::<Placement<'static>>(), 104);
}

#[test]
fn the_room_behind_a_placements_one_pointer_is_88_bytes_at_the_most() {
    assert!(size_of::<Named>() <= 88);
}

#[test]
fn a_send_owed_under_no_lease_keeps_56_bytes_behind_that_pointer() {
    assert_eq!(size_of::<SendOwed>(), 56);
}

#[test]
fn a_send_owed_to_the_session_table_widens_no_slot_of_the_room() {
    assert_eq!(size_of::<Option<Owed>>(), size_of::<SendOwed>());
}

#[test]
fn a_kept_placement_crosses_threads_and_borrows_nothing() {
    fn travels<T: Send + Sync + 'static>() {}
    travels::<Placement<'static>>();
}
