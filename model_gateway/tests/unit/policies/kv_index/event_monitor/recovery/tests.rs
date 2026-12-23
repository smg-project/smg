use super::*;

#[test]
fn first_batch_sets_the_cursor_wherever_it_is() {
    let mut rank = RankState::default();
    assert_eq!(rank.admit(17, false), Admission::Apply);
    assert_eq!(rank.cursor(), Cursor::Live(17));
    assert_eq!(rank.resume_from(), 17);
}

#[test]
fn contiguous_batches_apply_and_duplicates_are_stale() {
    let mut rank = RankState::default();
    for seq in 1..=5 {
        assert_eq!(rank.admit(seq, false), Admission::Apply);
    }
    assert_eq!(rank.admit(4, false), Admission::Stale);
    assert_eq!(rank.admit(5, false), Admission::Stale);
    assert_eq!(rank.admit(6, false), Admission::Apply);
    assert_eq!(rank.cursor(), Cursor::Live(6));
}

/// A servicer that pushes load records sends `load_only` heartbeats with no events and the last
/// sequence it sent; a gateway that predates the field sees a repeat of its cursor.
#[test]
fn a_repeat_of_the_cursor_is_stale_never_a_restart_or_a_gap() {
    let mut rank = RankState::default();
    for seq in 0..=7 {
        assert_eq!(rank.admit(seq, false), Admission::Apply);
    }
    for _ in 0..50 {
        assert_eq!(rank.admit(7, false), Admission::Stale);
    }
    assert_eq!(rank.cursor(), Cursor::Live(7));
    assert!(rank.replay_pending().is_none());
    assert_eq!(rank.admit(8, false), Admission::Apply);
    rank.reconnected();
    assert_eq!(rank.admit(8, false), Admission::Stale);
    assert_eq!(rank.admit(9, false), Admission::Apply);
}

#[test]
fn a_gap_asks_for_one_replay_then_resumes_when_the_server_fills_it() {
    let mut rank = RankState::default();
    for seq in 1..=5 {
        rank.admit(seq, false);
    }
    assert_eq!(rank.admit(8, false), Admission::Replay { expected: 6 });
    assert_eq!(rank.resume_from(), 5);
    assert!(rank.replay_pending().is_some());
    assert_eq!(rank.admit(6, false), Admission::Apply);
    assert!(rank.replay_pending().is_none());
    assert_eq!(rank.admit(7, false), Admission::Apply);
    assert_eq!(rank.admit(8, false), Admission::Apply);
    assert!(!rank.is_degraded());
}

#[test]
fn a_gap_the_server_does_not_fill_keeps_state_and_marks_the_rank_degraded() {
    let mut rank = RankState::default();
    for seq in 1..=5 {
        rank.admit(seq, false);
    }
    assert_eq!(rank.admit(9, false), Admission::Replay { expected: 6 });
    assert_eq!(
        rank.admit(9, false),
        Admission::Unrecovered {
            missed: 3,
            cleared: false
        }
    );
    assert!(rank.is_degraded());
    assert_eq!(rank.cursor(), Cursor::Live(9));
    assert_eq!(rank.admit(10, false), Admission::Apply);
    assert_eq!(rank.admit(12, false), Admission::Replay { expected: 11 });
}

#[test]
fn a_large_unfilled_gap_clears_the_rank_and_marks_it_degraded() {
    let mut rank = RankState::default();
    rank.admit(1, false);
    let far = 2 + GAP_CLEAR_THRESHOLD + 1;
    assert_eq!(rank.admit(far, false), Admission::Replay { expected: 2 });
    assert_eq!(
        rank.admit(far, false),
        Admission::Unrecovered {
            missed: far - 2,
            cleared: true
        }
    );
    assert!(rank.is_degraded());
    assert_eq!(rank.cursor(), Cursor::Live(far));
    assert_eq!(rank.admit(far + 1, false), Admission::Apply);
    assert!(rank.is_degraded());
    assert_eq!(rank.admit(far + 2, true), Admission::Apply);
    assert!(!rank.is_degraded());
}

#[test]
fn an_unfilled_gap_carrying_a_cache_clear_leaves_the_rank_healthy() {
    let mut rank = RankState::default();
    rank.admit(1, false);
    assert_eq!(rank.admit(5, true), Admission::Replay { expected: 2 });
    assert_eq!(
        rank.admit(5, true),
        Admission::Unrecovered {
            missed: 3,
            cleared: false
        }
    );
    assert!(!rank.is_degraded());

    let far = 6 + GAP_CLEAR_THRESHOLD + 1;
    assert_eq!(rank.admit(far, true), Admission::Replay { expected: 6 });
    assert_eq!(
        rank.admit(far, true),
        Admission::Unrecovered {
            missed: far - 6,
            cleared: true
        }
    );
    assert!(!rank.is_degraded());
    assert_eq!(rank.cursor(), Cursor::Live(far));

    assert_eq!(
        rank.admit(far + 5, false),
        Admission::Replay { expected: far + 1 }
    );
    assert_eq!(
        rank.admit(far + 5, false),
        Admission::Unrecovered {
            missed: 4,
            cleared: false
        }
    );
    assert!(rank.is_degraded());
    assert_eq!(
        rank.admit(far + 9, true),
        Admission::Replay { expected: far + 6 }
    );
    assert_eq!(
        rank.admit(far + 9, true),
        Admission::Unrecovered {
            missed: 3,
            cleared: false
        }
    );
    assert!(!rank.is_degraded());
}

#[test]
fn admit_with_separates_restart_from_cache_clear_and_gates_recovery_on_indexed() {
    let mut rank = RankState::default();
    rank.mark_degraded();
    assert_eq!(rank.admit_with(10, false, true, false), Admission::Apply);
    assert_eq!(rank.cursor(), Cursor::Live(10));
    assert!(rank.is_degraded());

    rank.reset();
    rank.mark_degraded();
    assert_eq!(rank.admit_with(10, false, false, true), Admission::Apply);
    assert_eq!(rank.cursor(), Cursor::Live(10));
    assert!(rank.is_degraded());

    rank.reset();
    rank.mark_degraded();
    assert_eq!(rank.admit_with(10, false, true, true), Admission::Apply);
    assert_eq!(rank.cursor(), Cursor::Live(10));
    assert!(!rank.is_degraded());

    let far = 11 + GAP_CLEAR_THRESHOLD + 1;
    assert_eq!(
        rank.admit_with(far, false, false, true),
        Admission::Replay { expected: 11 }
    );
    assert_eq!(
        rank.admit_with(far, false, false, true),
        Admission::Unrecovered {
            missed: far - 11,
            cleared: true,
        }
    );
    assert!(rank.is_degraded());

    assert_eq!(
        rank.admit_with(far - 2, false, true, true),
        Admission::Stale
    );
    assert_eq!(rank.cursor(), Cursor::Live(far));
    assert!(rank.is_degraded());

    assert_eq!(
        rank.admit_with(far + 1, true, true, false),
        Admission::Apply
    );
    assert_eq!(rank.cursor(), Cursor::Live(far + 1));
    assert!(rank.is_degraded());

    assert_eq!(
        rank.admit_with(far + 2, false, false, true),
        Admission::Apply
    );
    assert_eq!(rank.cursor(), Cursor::Live(far + 2));
    assert!(rank.is_degraded());

    assert_eq!(
        rank.admit_with(far + 3, false, true, true),
        Admission::Apply
    );
    assert_eq!(rank.cursor(), Cursor::Live(far + 3));
    assert!(!rank.is_degraded());

    assert_eq!(
        rank.admit_with(far + 7, false, false, true),
        Admission::Replay { expected: far + 4 }
    );
    assert_eq!(
        rank.admit_with(far + 7, false, false, true),
        Admission::Unrecovered {
            missed: 3,
            cleared: false,
        }
    );
    assert!(rank.is_degraded());

    assert_eq!(
        rank.admit_with(far + 11, true, true, false),
        Admission::Replay { expected: far + 8 }
    );
    assert_eq!(
        rank.admit_with(far + 11, true, true, false),
        Admission::Unrecovered {
            missed: 3,
            cleared: false,
        }
    );
    assert_eq!(rank.cursor(), Cursor::Live(far + 11));
    assert!(rank.is_degraded());

    assert_eq!(
        rank.admit_with(far + 9, true, true, false),
        Admission::Restart
    );
    assert_eq!(rank.cursor(), Cursor::Live(far + 9));
    assert!(rank.is_degraded());

    assert_eq!(
        rank.admit_with(far + 7, true, true, true),
        Admission::Restart
    );
    assert_eq!(rank.cursor(), Cursor::Live(far + 7));
    assert!(!rank.is_degraded());

    let far2 = far + 8 + GAP_CLEAR_THRESHOLD + 1;
    assert_eq!(
        rank.admit_with(far2, false, true, true),
        Admission::Replay { expected: far + 8 }
    );
    assert_eq!(
        rank.admit_with(far2, false, true, true),
        Admission::Unrecovered {
            missed: far2 - (far + 8),
            cleared: true,
        }
    );
    assert!(!rank.is_degraded());
}

#[test]
fn a_sequence_far_below_the_cursor_is_a_publisher_restart() {
    let mut rank = RankState::default();
    for seq in 1..=3_000 {
        rank.admit(seq, false);
    }
    assert_eq!(rank.admit(2_999, false), Admission::Stale);
    assert_eq!(
        rank.admit(3_000 - RESTART_WINDOW + 1, false),
        Admission::Stale
    );
    assert_eq!(
        rank.admit(3_000 - RESTART_WINDOW, false),
        Admission::Restart
    );
    assert_eq!(rank.cursor(), Cursor::Live(3_000 - RESTART_WINDOW));
    let mut fresh = RankState::default();
    for seq in 1..=3_000 {
        fresh.admit(seq, false);
    }
    assert_eq!(fresh.admit(1, false), Admission::Restart);
    assert_eq!(fresh.admit(2, false), Admission::Apply);
}

#[test]
fn a_lower_sequence_on_a_fresh_connection_is_a_restart() {
    let mut rank = RankState::default();
    for seq in 1..=5 {
        rank.admit(seq, false);
    }
    rank.reconnected();
    assert_eq!(rank.admit(1, false), Admission::Restart);
    assert_eq!(rank.admit(2, false), Admission::Apply);
    assert_eq!(rank.admit(3, false), Admission::Apply);
    assert_eq!(rank.admit(2, false), Admission::Stale);
    rank.reconnected();
    assert_eq!(rank.admit(3, false), Admission::Stale);
    assert_eq!(rank.admit(4, false), Admission::Apply);
    rank.reconnected();
    assert_eq!(rank.admit(9, false), Admission::Replay { expected: 5 });
}

#[test]
fn a_counter_at_its_start_below_the_cursor_is_a_restart() {
    let mut rank = RankState::default();
    for seq in 1..=5 {
        rank.admit(seq, false);
    }
    // vLLM and SGLang count from 0, the mock engine from 1; neither
    // number can be a replayed duplicate under a cursor of 5.
    assert_eq!(rank.admit(0, false), Admission::Restart);
    assert_eq!(rank.admit(1, false), Admission::Apply);
    for seq in 2..=5 {
        rank.admit(seq, false);
    }
    assert_eq!(rank.admit(1, false), Admission::Restart);
    assert_eq!(rank.cursor(), Cursor::Live(1));
}

#[test]
fn a_clear_below_the_cursor_is_a_restart() {
    let mut rank = RankState::default();
    for seq in 1..=5 {
        rank.admit(seq, false);
    }
    assert_eq!(rank.admit(0, true), Admission::Restart);
    assert_eq!(rank.cursor(), Cursor::Live(0));
    assert_eq!(rank.admit(1, false), Admission::Apply);
    assert_eq!(rank.admit(2, true), Admission::Apply);
}

#[test]
fn a_snapshot_chunk_moves_the_cursor_wherever_it_is_stamped() {
    let mut rank = RankState::default();
    for seq in 1..=5 {
        rank.admit(seq, false);
    }
    assert_eq!(rank.admit(9, false), Admission::Replay { expected: 6 });
    rank.resync_to(40);
    assert_eq!(rank.cursor(), Cursor::Live(40));
    assert!(rank.replay_pending().is_none());
    assert_eq!(rank.admit(41, false), Admission::Apply);
    rank.reconnected();
    rank.resync_to(3);
    assert_eq!(rank.admit(4, false), Admission::Apply);
    assert_eq!(rank.resume_from(), 4);
}

#[test]
fn reset_forgets_the_cursor() {
    let mut rank = RankState::default();
    rank.admit(40, false);
    rank.admit(42, false);
    rank.reset();
    assert_eq!(rank.cursor(), Cursor::Initial);
    assert_eq!(rank.resume_from(), 0);
    assert_eq!(rank.admit(7, false), Admission::Apply);
}
