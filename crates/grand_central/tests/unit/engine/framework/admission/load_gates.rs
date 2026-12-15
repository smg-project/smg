//! Each worker's gate closes at its ceiling and opens at its mark; the pool opens with any open worker.

use std::time::{Duration, Instant};

use super::{load_limit, queued_and_sent, room, QUEUED};

/// Rising under the ceiling closes nothing; only a crossing makes the mark matter.
#[test]
fn a_worker_rising_under_its_ceiling_stays_open_past_its_reopen_mark() {
    let room = room(vec![load_limit(&[(QUEUED, 1.0)], 4.0, None)], 1);
    let start = Instant::now();
    room.staffed(&room.loads(&[(0, 1)], start), start);
    let mut second = 0;
    let mut open_at = |queued: i32| {
        second += 1;
        let at = start + Duration::from_secs(second);
        room.admitted
            .reported(&room.loads(&[(0, queued)], at), &room.clock, at);
        !room.overloaded(0)
    };
    assert!(open_at(3), "over its mark, never crossed");
    assert!(!open_at(4), "at its ceiling");
    assert!(!open_at(3), "over its mark, crossed");
    assert!(open_at(2), "at its mark");
    assert!(
        open_at(3),
        "over its mark again, open until the next crossing"
    );
}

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
    assert!(!room.load_limits.open(), "both over their marks");
    report(&[(0, 3), (1, 2)], 4);
    assert!(room.load_limits.open(), "one worker back at its mark");
}
