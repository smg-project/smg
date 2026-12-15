//! What a hand-off waits for while the leader's replay moves a copy's debt.

use super::*;

/// A policy's copy points on, and the limits return in two copies before its replacement.
#[test]
fn each_copy_of_a_returned_policy_inherits_the_wait_of_the_pointer_it_replaces() {
    let leader = Leader::leading();
    let mut feed = leader.feed(Position { seq: 5, term: 1 }, RING);
    feed.place.seq = 9;
    feed.baseline(10, [11].into_iter(), &[]);
    feed.owe(11, [(11, 13)]);
    feed.baseline(12, [13, 14].into_iter(), &[]);
    feed.place.seq = 14;
    feed.ack(13);
    assert_eq!(feed.owed, vec![(12, 14)]);
    assert_eq!(feed.said.load(Ordering::Relaxed), 11);
    feed.ack(14);
    assert!(feed.owed.is_empty());
    assert_eq!(feed.said.load(Ordering::Relaxed), 14);
}
