use super::*;

#[test]
fn cursor_at_u64_max_restarts_on_zero_without_wrapping() {
    let mut cursor = RankCursor::default();
    assert_eq!(cursor.admit(u64::MAX - 1, false, 0), BatchAdmission::Apply);
    assert_eq!(cursor.admit(u64::MAX, false, 0), BatchAdmission::Apply);
    assert_eq!(cursor.view().applied, u64::MAX);
    assert_eq!(cursor.admit(0, false, 0), BatchAdmission::Restart);
    assert_eq!(cursor.view().applied, 0);
    assert_eq!(cursor.admit(1, false, 0), BatchAdmission::Apply);
    assert_eq!(cursor.view().applied, 1);

    let mut at_max = RankCursor::default();
    assert_eq!(at_max.admit(u64::MAX, false, 7), BatchAdmission::Apply);
    assert_eq!(at_max.admit(1, false, 7), BatchAdmission::Restart);
    assert_eq!(at_max.view().applied, 1);
}

#[test]
fn cursor_at_u64_max_dedups_repeat_and_handles_flags() {
    let mut cursor = RankCursor::default();
    assert_eq!(cursor.admit(u64::MAX, false, 0), BatchAdmission::Apply);
    assert_eq!(cursor.admit(u64::MAX, false, 0), BatchAdmission::Stale);
    assert_eq!(cursor.view().applied, u64::MAX);

    cursor.reconnected();
    assert_eq!(cursor.admit(u64::MAX, false, 0), BatchAdmission::Stale);
    assert_eq!(cursor.view().applied, u64::MAX);

    cursor.reconnected();
    assert_eq!(
        cursor.admit(u64::MAX - 1, false, 0),
        BatchAdmission::Restart
    );
    assert_eq!(cursor.view().applied, u64::MAX - 1);

    let mut cleared = RankCursor::default();
    assert_eq!(cleared.admit(u64::MAX, false, 0), BatchAdmission::Apply);
    assert_eq!(cleared.admit(u64::MAX, true, 0), BatchAdmission::Restart);
    assert_eq!(cleared.view().applied, u64::MAX);

    let mut reincarnated = RankCursor::default();
    assert_eq!(
        reincarnated.admit(u64::MAX, false, 7),
        BatchAdmission::Apply
    );
    assert_eq!(
        reincarnated.admit(u64::MAX, false, 8),
        BatchAdmission::Restart
    );
    assert_eq!(reincarnated.view().publisher_incarnation, 8);
}

#[test]
fn restart_window_near_u64_max_never_overflows_or_falsely_restarts() {
    let min_overflowing = u64::MAX - RESTART_WINDOW + 1;
    let mut at_threshold = RankCursor::default();
    assert_eq!(
        at_threshold.admit(min_overflowing, false, 0),
        BatchAdmission::Apply
    );
    assert_eq!(
        at_threshold.admit(min_overflowing, false, 0),
        BatchAdmission::Stale
    );
    assert_eq!(
        at_threshold.admit(min_overflowing - RESTART_WINDOW + 1, false, 0),
        BatchAdmission::Stale
    );
    assert_eq!(
        at_threshold.admit(min_overflowing - RESTART_WINDOW, false, 0),
        BatchAdmission::Restart
    );
    assert_eq!(
        at_threshold.view().applied,
        min_overflowing - RESTART_WINDOW
    );

    let just_below = u64::MAX - RESTART_WINDOW;
    let mut below_threshold = RankCursor::default();
    assert_eq!(
        below_threshold.admit(just_below, false, 0),
        BatchAdmission::Apply
    );
    assert_eq!(
        below_threshold.admit(just_below, false, 0),
        BatchAdmission::Stale
    );
    assert_eq!(
        below_threshold.admit(just_below - RESTART_WINDOW + 1, false, 0),
        BatchAdmission::Stale
    );
    assert_eq!(
        below_threshold.admit(just_below - RESTART_WINDOW, false, 0),
        BatchAdmission::Restart
    );

    let mut near_max = RankCursor::default();
    let near = u64::MAX - 10;
    assert_eq!(near_max.admit(near, false, 0), BatchAdmission::Apply);
    assert_eq!(near_max.admit(near - 5, false, 0), BatchAdmission::Stale);
    assert_eq!(
        near_max.admit(near - RESTART_WINDOW + 1, false, 0),
        BatchAdmission::Stale
    );
    assert_eq!(
        near_max.admit(near - RESTART_WINDOW, false, 0),
        BatchAdmission::Restart
    );

    let mut at_max = RankCursor::default();
    assert_eq!(at_max.admit(u64::MAX, false, 0), BatchAdmission::Apply);
    assert_eq!(at_max.admit(u64::MAX - 1, false, 0), BatchAdmission::Stale);
    assert_eq!(
        at_max.admit(u64::MAX - RESTART_WINDOW + 1, false, 0),
        BatchAdmission::Stale
    );
    assert_eq!(
        at_max.admit(u64::MAX - RESTART_WINDOW, false, 0),
        BatchAdmission::Restart
    );
    assert_eq!(at_max.view().applied, u64::MAX - RESTART_WINDOW);

    let mut strictly_wider = RankCursor::default();
    assert_eq!(
        strictly_wider.admit(u64::MAX, false, 0),
        BatchAdmission::Apply
    );
    assert_eq!(
        strictly_wider.admit(u64::MAX - RESTART_WINDOW - 1, false, 0),
        BatchAdmission::Restart
    );
    assert_eq!(strictly_wider.view().applied, u64::MAX - RESTART_WINDOW - 1);

    let mut mid = RankCursor::default();
    assert_eq!(mid.admit(3_000, false, 0), BatchAdmission::Apply);
    assert_eq!(
        mid.admit(3_000 - RESTART_WINDOW + 1, false, 0),
        BatchAdmission::Stale
    );
    assert_eq!(
        mid.admit(3_000 - RESTART_WINDOW, false, 0),
        BatchAdmission::Restart
    );
}

#[test]
fn gaps_spanning_to_u64_max_replay_and_recover_without_overflow() {
    let mut replayed = RankCursor::default();
    assert_eq!(
        replayed.admit(u64::MAX - 2, false, 0),
        BatchAdmission::Apply
    );
    assert_eq!(
        replayed.admit(u64::MAX, false, 0),
        BatchAdmission::Replay {
            expected: u64::MAX - 1,
        }
    );
    assert_eq!(replayed.pending_gap(), 1);
    assert_eq!(
        replayed.admit(u64::MAX - 1, false, 0),
        BatchAdmission::Apply
    );
    assert_eq!(replayed.admit(u64::MAX, false, 0), BatchAdmission::Apply);
    assert_eq!(replayed.admit(u64::MAX, false, 0), BatchAdmission::Stale);
    assert!(!replayed.view().degraded);

    let mut unrecovered = RankCursor::default();
    assert_eq!(
        unrecovered.admit(u64::MAX - 2, false, 0),
        BatchAdmission::Apply
    );
    assert_eq!(
        unrecovered.admit(u64::MAX, false, 0),
        BatchAdmission::Replay {
            expected: u64::MAX - 1,
        }
    );
    assert_eq!(
        unrecovered.admit(u64::MAX, false, 0),
        BatchAdmission::Unrecovered {
            missed: 1,
            cleared: false,
        }
    );
    assert!(unrecovered.view().degraded);
    assert_eq!(unrecovered.view().applied, u64::MAX);
    assert_eq!(unrecovered.admit(u64::MAX, false, 0), BatchAdmission::Stale);
    assert!(unrecovered.view().degraded);
    assert_eq!(unrecovered.admit(0, false, 0), BatchAdmission::Restart);
    assert!(!unrecovered.view().degraded);
    assert_eq!(unrecovered.view().applied, 0);

    let mut full_span = RankCursor::default();
    assert_eq!(full_span.admit(0, false, 0), BatchAdmission::Apply);
    assert_eq!(full_span.admit(0, false, 0), BatchAdmission::Stale);
    assert_eq!(
        full_span.admit(u64::MAX, false, 0),
        BatchAdmission::Replay { expected: 1 }
    );
    assert_eq!(full_span.pending_gap(), u64::MAX - 1);
    assert_eq!(
        full_span.admit(u64::MAX, false, 0),
        BatchAdmission::Unrecovered {
            missed: u64::MAX - 1,
            cleared: true,
        }
    );
    assert!(!full_span.view().degraded);
    assert_eq!(full_span.view().applied, u64::MAX);
}

#[test]
fn counter_start_below_cursor_restarts_within_window() {
    let mut cursor = RankCursor::default();
    for seq in 1..=5 {
        assert_eq!(cursor.admit(seq, false, 0), BatchAdmission::Apply);
    }
    assert_eq!(cursor.admit(4, false, 0), BatchAdmission::Stale);
    assert_eq!(cursor.admit(0, false, 0), BatchAdmission::Restart);
    assert_eq!(cursor.admit(1, false, 0), BatchAdmission::Apply);
    assert_eq!(cursor.admit(1, false, 0), BatchAdmission::Stale);
    for seq in 2..=5 {
        assert_eq!(cursor.admit(seq, false, 0), BatchAdmission::Apply);
    }
    assert_eq!(cursor.admit(1, false, 0), BatchAdmission::Restart);
    assert_eq!(cursor.view().applied, 1);
}
