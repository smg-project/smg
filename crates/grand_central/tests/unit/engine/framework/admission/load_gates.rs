//! The pool's gate stays open while any worker has room, and closes with the last.

use std::time::{Duration, Instant};

use super::{queued_and_sent, room};

/// Under a limit that counts sends, the pool opens while one worker has room and closes with none.
#[test]
fn a_pool_stays_open_while_one_worker_has_room_and_closes_with_the_last() {
    let room = room(vec![queued_and_sent(4.0)], 2);
    let start = Instant::now();
    let at = |second| start + Duration::from_secs(second);
    room.staffed(&room.loads(&[(0, 1), (1, 1)], start), start);
    assert!(room.load_limits.open());
    let report = |queued: &[(usize, i32)], second| {
        room.admitted
            .reported(&room.loads(queued, at(second)), &room.clock, at(second));
    };
    report(&[(0, 4), (1, 1)], 1);
    assert!(room.overloaded(0) && !room.overloaded(1));
    assert!(room.load_limits.open(), "the second worker has room");
    assert_eq!(room.first(), (5.0, 8.0, 2));
    report(&[(0, 4), (1, 4)], 2);
    assert!(!room.load_limits.open(), "no worker has room");
    report(&[(0, 3), (1, 3)], 3);
    assert!(!room.load_limits.open(), "both over their reopen marks");
    report(&[(0, 3), (1, 2)], 4);
    assert!(
        room.load_limits.open(),
        "one worker back at its reopen mark"
    );
    report(&[(0, 3), (1, 4)], 5);
    assert!(
        !room.load_limits.open(),
        "the reopened worker crosses again"
    );
}
