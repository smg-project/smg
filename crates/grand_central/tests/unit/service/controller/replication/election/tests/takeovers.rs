//! The takeovers the loop counts: a take of a record an earlier holder
//! wrote, once, by whether this replica's standby was synced.

use super::*;

/// Waits for `taker` to hold the lease, then for five steps more.
fn taken(stood: &mut watch::Receiver<ElectionObservation>, taker: &str) -> [u64; 2] {
    until("the take", || stood.borrow().holder == taker);
    looks(stood, 5);
    stood.borrow().takeovers
}

#[test]
fn a_first_take_of_a_lease_nobody_held_counts_no_takeover() {
    let mut first = Elector::new(Box::new(MemoryLease::new()), "a@127.0.0.1:1", brisk())
        .expect("the settings are in order");
    first.unsynced_at(|_| Some(true));
    let (standing, mut stood) = watch::channel(ElectionObservation::default());
    let looping = looping(first, standing);
    assert_eq!(taken(&mut stood, "a@127.0.0.1:1"), [0, 0]);
    looping.stopped_with("leading");
}

#[test]
fn a_standby_that_takes_a_released_lease_counts_one_takeover_by_its_sync() {
    let held = LeaseRecord {
        holder: "x@127.0.0.1:8".to_owned(),
        term: 5,
        duration_ms: 60_000,
        ..LeaseRecord::default()
    };
    let released = LeaseRecord {
        term: 5,
        ..LeaseRecord::default()
    };
    // Whether the standby is out of sync, or `None` where it runs none.
    for (unsynced, counted) in [(Some(true), [1, 0]), (Some(false), [0, 1]), (None, [1, 0])] {
        let mut lease = MemoryLease::new();
        assert_eq!(
            lease.write(None, &held).expect("a write"),
            ConditionalWriteOutcome::Done
        );
        let mut standby = Elector::new(Box::new(lease.clone()), "b@127.0.0.1:2", brisk())
            .expect("the settings are in order");
        standby.unsynced_at(move |_| unsynced);
        let (standing, mut stood) = watch::channel(ElectionObservation::default());
        let looping = looping(standby, standing);
        until("the first look", || stood.borrow().holder == held.holder);
        assert_eq!(
            lease.write(Some(&held), &released).expect("a write"),
            ConditionalWriteOutcome::Done
        );
        assert_eq!(
            taken(&mut stood, "b@127.0.0.1:2"),
            counted,
            "standby out of sync: {unsynced:?}"
        );
        looping.stopped_with("leading");
    }
}
