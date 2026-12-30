use super::*;

#[test]
fn cursor_at_u64_max_restarts_on_zero_without_wrapping() {
    let mut rank = RankState::default();
    assert_eq!(rank.admit(u64::MAX - 1, false, 0), Admission::Apply);
    assert_eq!(rank.admit(u64::MAX, false, 0), Admission::Apply);
    assert_eq!(rank.cursor(), Cursor::Live(u64::MAX));
    assert_eq!(rank.resume_from(), u64::MAX);
    assert_eq!(rank.admit(0, false, 0), Admission::Restart);
    assert_eq!(rank.cursor(), Cursor::Live(0));
    assert_eq!(rank.admit(1, false, 0), Admission::Apply);
    assert_eq!(rank.cursor(), Cursor::Live(1));

    let mut at_max = RankState::default();
    assert_eq!(at_max.admit(u64::MAX, false, 7), Admission::Apply);
    assert_eq!(at_max.admit(1, false, 7), Admission::Restart);
    assert_eq!(at_max.cursor(), Cursor::Live(1));
}

#[test]
fn cursor_at_u64_max_dedups_repeat_and_handles_flags() {
    let mut rank = RankState::default();
    assert_eq!(rank.admit(u64::MAX, false, 0), Admission::Apply);
    assert_eq!(rank.admit(u64::MAX, false, 0), Admission::Stale);
    assert_eq!(rank.cursor(), Cursor::Live(u64::MAX));

    rank.reconnected();
    assert_eq!(rank.admit(u64::MAX, false, 0), Admission::Stale);
    assert_eq!(rank.cursor(), Cursor::Live(u64::MAX));

    rank.reconnected();
    assert_eq!(rank.admit(u64::MAX - 1, false, 0), Admission::Restart);
    assert_eq!(rank.cursor(), Cursor::Live(u64::MAX - 1));

    let mut cleared = RankState::default();
    assert_eq!(cleared.admit(u64::MAX, false, 0), Admission::Apply);
    assert_eq!(cleared.admit(u64::MAX, true, 0), Admission::Restart);
    assert_eq!(cleared.cursor(), Cursor::Live(u64::MAX));

    let mut reincarnated = RankState::default();
    assert_eq!(reincarnated.admit(u64::MAX, false, 7), Admission::Apply);
    assert_eq!(reincarnated.admit(u64::MAX, false, 8), Admission::Restart);
    assert_eq!(reincarnated.incarnation(), 8);
}

#[test]
fn restart_window_near_u64_max_never_overflows_or_falsely_restarts() {
    let min_overflowing = u64::MAX - RESTART_WINDOW + 1;
    let mut at_threshold = RankState::default();
    assert_eq!(
        at_threshold.admit(min_overflowing, false, 0),
        Admission::Apply
    );
    assert_eq!(
        at_threshold.admit(min_overflowing, false, 0),
        Admission::Stale
    );
    assert_eq!(
        at_threshold.admit(min_overflowing - RESTART_WINDOW + 1, false, 0),
        Admission::Stale
    );
    assert_eq!(
        at_threshold.admit(min_overflowing - RESTART_WINDOW, false, 0),
        Admission::Restart
    );
    assert_eq!(
        at_threshold.cursor(),
        Cursor::Live(min_overflowing - RESTART_WINDOW)
    );

    let just_below = u64::MAX - RESTART_WINDOW;
    let mut below_threshold = RankState::default();
    assert_eq!(
        below_threshold.admit(just_below, false, 0),
        Admission::Apply
    );
    assert_eq!(
        below_threshold.admit(just_below, false, 0),
        Admission::Stale
    );
    assert_eq!(
        below_threshold.admit(just_below - RESTART_WINDOW + 1, false, 0),
        Admission::Stale
    );
    assert_eq!(
        below_threshold.admit(just_below - RESTART_WINDOW, false, 0),
        Admission::Restart
    );

    let mut near_max = RankState::default();
    let near = u64::MAX - 10;
    assert_eq!(near_max.admit(near, false, 0), Admission::Apply);
    assert_eq!(near_max.admit(near - 5, false, 0), Admission::Stale);
    assert_eq!(
        near_max.admit(near - RESTART_WINDOW + 1, false, 0),
        Admission::Stale
    );
    assert_eq!(
        near_max.admit(near - RESTART_WINDOW, false, 0),
        Admission::Restart
    );

    let mut at_max = RankState::default();
    assert_eq!(at_max.admit(u64::MAX, false, 0), Admission::Apply);
    assert_eq!(at_max.admit(u64::MAX - 1, false, 0), Admission::Stale);
    assert_eq!(
        at_max.admit(u64::MAX - RESTART_WINDOW + 1, false, 0),
        Admission::Stale
    );
    assert_eq!(
        at_max.admit(u64::MAX - RESTART_WINDOW, false, 0),
        Admission::Restart
    );
    assert_eq!(at_max.cursor(), Cursor::Live(u64::MAX - RESTART_WINDOW));

    let mut strictly_wider = RankState::default();
    assert_eq!(strictly_wider.admit(u64::MAX, false, 0), Admission::Apply);
    assert_eq!(
        strictly_wider.admit(u64::MAX - RESTART_WINDOW - 1, false, 0),
        Admission::Restart
    );
    assert_eq!(
        strictly_wider.cursor(),
        Cursor::Live(u64::MAX - RESTART_WINDOW - 1)
    );
}

#[test]
fn gaps_spanning_to_u64_max_replay_and_recover_without_overflow() {
    let mut replayed = RankState::default();
    assert_eq!(replayed.admit(u64::MAX - 2, false, 0), Admission::Apply);
    assert_eq!(
        replayed.admit(u64::MAX, false, 0),
        Admission::Replay {
            expected: u64::MAX - 1,
        }
    );
    assert_eq!(replayed.pending_gap(), 1);
    assert_eq!(replayed.admit(u64::MAX - 1, false, 0), Admission::Apply);
    assert_eq!(replayed.admit(u64::MAX, false, 0), Admission::Apply);
    assert_eq!(replayed.admit(u64::MAX, false, 0), Admission::Stale);
    assert!(!replayed.is_degraded());

    let mut unrecovered = RankState::default();
    assert_eq!(unrecovered.admit(u64::MAX - 2, false, 0), Admission::Apply);
    assert_eq!(
        unrecovered.admit(u64::MAX, false, 0),
        Admission::Replay {
            expected: u64::MAX - 1,
        }
    );
    assert_eq!(
        unrecovered.admit(u64::MAX, false, 0),
        Admission::Unrecovered {
            missed: 1,
            cleared: false,
        }
    );
    assert!(unrecovered.is_degraded());
    assert_eq!(unrecovered.cursor(), Cursor::Live(u64::MAX));
    assert_eq!(unrecovered.admit(u64::MAX, false, 0), Admission::Stale);
    assert!(unrecovered.is_degraded());
    assert_eq!(unrecovered.admit(0, false, 0), Admission::Restart);
    assert!(!unrecovered.is_degraded());
    assert_eq!(unrecovered.cursor(), Cursor::Live(0));

    let mut full_span = RankState::default();
    assert_eq!(full_span.admit(0, false, 0), Admission::Apply);
    assert_eq!(full_span.admit(0, false, 0), Admission::Stale);
    assert_eq!(
        full_span.admit(u64::MAX, false, 0),
        Admission::Replay { expected: 1 }
    );
    assert_eq!(full_span.pending_gap(), u64::MAX - 1);
    assert_eq!(
        full_span.admit(u64::MAX, false, 0),
        Admission::Unrecovered {
            missed: u64::MAX - 1,
            cleared: true,
        }
    );
    assert!(!full_span.is_degraded());
    assert_eq!(full_span.cursor(), Cursor::Live(u64::MAX));
}
