use super::*;

mod max_sequence;

#[test]
fn first_batch_sets_the_cursor_wherever_it_is() {
    let mut rank = RankState::default();
    assert_eq!(rank.admit(17, false, 0), Admission::Apply);
    assert_eq!(rank.cursor(), Cursor::Live(17));
    assert_eq!(rank.resume_from(), 17);
}

#[test]
fn contiguous_batches_apply_and_duplicates_are_stale() {
    let mut rank = RankState::default();
    for seq in 1..=5 {
        assert_eq!(rank.admit(seq, false, 0), Admission::Apply);
    }
    assert_eq!(rank.admit(4, false, 0), Admission::Stale);
    assert_eq!(rank.admit(5, false, 0), Admission::Stale);
    assert_eq!(rank.admit(6, false, 0), Admission::Apply);
    assert_eq!(rank.cursor(), Cursor::Live(6));
}

/// A servicer that pushes load records sends `load_only` heartbeats with no events and the last
/// sequence it sent; a gateway that predates the field sees a repeat of its cursor.
#[test]
fn a_repeat_of_the_cursor_is_stale_never_a_restart_or_a_gap() {
    let mut rank = RankState::default();
    for seq in 0..=7 {
        assert_eq!(rank.admit(seq, false, 0), Admission::Apply);
    }
    for _ in 0..50 {
        assert_eq!(rank.admit(7, false, 0), Admission::Stale);
    }
    assert_eq!(rank.cursor(), Cursor::Live(7));
    assert!(rank.replay_pending().is_none());
    assert_eq!(rank.admit(8, false, 0), Admission::Apply);
    rank.reconnected();
    assert_eq!(rank.admit(8, false, 0), Admission::Stale);
    assert_eq!(rank.admit(9, false, 0), Admission::Apply);
}

#[test]
fn a_gap_asks_for_one_replay_then_resumes_when_the_server_fills_it() {
    let mut rank = RankState::default();
    for seq in 1..=5 {
        rank.admit(seq, false, 0);
    }
    assert_eq!(rank.admit(8, false, 0), Admission::Replay { expected: 6 });
    assert_eq!(rank.resume_from(), 5);
    assert!(rank.replay_pending().is_some());
    assert_eq!(rank.admit(6, false, 0), Admission::Apply);
    assert!(rank.replay_pending().is_none());
    assert_eq!(rank.admit(7, false, 0), Admission::Apply);
    assert_eq!(rank.admit(8, false, 0), Admission::Apply);
    assert!(!rank.is_degraded());
}

#[test]
fn a_gap_the_server_does_not_fill_keeps_state_and_marks_the_rank_degraded() {
    let mut rank = RankState::default();
    for seq in 1..=5 {
        rank.admit(seq, false, 0);
    }
    assert_eq!(rank.admit(9, false, 0), Admission::Replay { expected: 6 });
    assert_eq!(
        rank.admit(9, false, 0),
        Admission::Unrecovered {
            missed: 3,
            cleared: false
        }
    );
    assert!(rank.is_degraded());
    assert_eq!(rank.cursor(), Cursor::Live(9));
    assert_eq!(rank.admit(10, false, 0), Admission::Apply);
    assert_eq!(rank.admit(12, false, 0), Admission::Replay { expected: 11 });
}

#[test]
fn a_large_unfilled_gap_clears_the_rank_and_marks_it_degraded() {
    let mut rank = RankState::default();
    rank.admit(1, false, 0);
    let far = 2 + GAP_CLEAR_THRESHOLD + 1;
    assert_eq!(rank.admit(far, false, 0), Admission::Replay { expected: 2 });
    assert_eq!(
        rank.admit(far, false, 0),
        Admission::Unrecovered {
            missed: far - 2,
            cleared: true
        }
    );
    assert!(rank.is_degraded());
    assert_eq!(rank.cursor(), Cursor::Live(far));
    assert_eq!(rank.admit(far + 1, false, 0), Admission::Apply);
    assert!(rank.is_degraded());
    assert_eq!(rank.admit(far + 2, true, 0), Admission::Apply);
    assert!(!rank.is_degraded());
}

#[test]
fn an_unfilled_gap_carrying_a_cache_clear_leaves_the_rank_healthy() {
    let mut rank = RankState::default();
    rank.admit(1, false, 0);
    assert_eq!(rank.admit(5, true, 0), Admission::Replay { expected: 2 });
    assert_eq!(
        rank.admit(5, true, 0),
        Admission::Unrecovered {
            missed: 3,
            cleared: false
        }
    );
    assert!(!rank.is_degraded());

    let far = 6 + GAP_CLEAR_THRESHOLD + 1;
    assert_eq!(rank.admit(far, true, 0), Admission::Replay { expected: 6 });
    assert_eq!(
        rank.admit(far, true, 0),
        Admission::Unrecovered {
            missed: far - 6,
            cleared: true
        }
    );
    assert!(!rank.is_degraded());
    assert_eq!(rank.cursor(), Cursor::Live(far));

    assert_eq!(
        rank.admit(far + 5, false, 0),
        Admission::Replay { expected: far + 1 }
    );
    assert_eq!(
        rank.admit(far + 5, false, 0),
        Admission::Unrecovered {
            missed: 4,
            cleared: false
        }
    );
    assert!(rank.is_degraded());
    assert_eq!(
        rank.admit(far + 9, true, 0),
        Admission::Replay { expected: far + 6 }
    );
    assert_eq!(
        rank.admit(far + 9, true, 0),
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
    assert_eq!(rank.admit_with(10, false, true, false, 0), Admission::Apply);
    assert_eq!(rank.cursor(), Cursor::Live(10));
    assert!(rank.is_degraded());

    rank.reset();
    rank.mark_degraded();
    assert_eq!(rank.admit_with(10, false, false, true, 0), Admission::Apply);
    assert_eq!(rank.cursor(), Cursor::Live(10));
    assert!(rank.is_degraded());

    rank.reset();
    rank.mark_degraded();
    assert_eq!(rank.admit_with(10, false, true, true, 0), Admission::Apply);
    assert_eq!(rank.cursor(), Cursor::Live(10));
    assert!(!rank.is_degraded());

    let far = 11 + GAP_CLEAR_THRESHOLD + 1;
    assert_eq!(
        rank.admit_with(far, false, false, true, 0),
        Admission::Replay { expected: 11 }
    );
    assert_eq!(
        rank.admit_with(far, false, false, true, 0),
        Admission::Unrecovered {
            missed: far - 11,
            cleared: true,
        }
    );
    assert!(rank.is_degraded());

    assert_eq!(
        rank.admit_with(far - 2, false, true, true, 0),
        Admission::Stale
    );
    assert_eq!(rank.cursor(), Cursor::Live(far));
    assert!(rank.is_degraded());

    assert_eq!(
        rank.admit_with(far + 1, true, true, false, 0),
        Admission::Apply
    );
    assert_eq!(rank.cursor(), Cursor::Live(far + 1));
    assert!(rank.is_degraded());

    assert_eq!(
        rank.admit_with(far + 2, false, false, true, 0),
        Admission::Apply
    );
    assert_eq!(rank.cursor(), Cursor::Live(far + 2));
    assert!(rank.is_degraded());

    assert_eq!(
        rank.admit_with(far + 3, false, true, true, 0),
        Admission::Apply
    );
    assert_eq!(rank.cursor(), Cursor::Live(far + 3));
    assert!(!rank.is_degraded());

    assert_eq!(
        rank.admit_with(far + 7, false, false, true, 0),
        Admission::Replay { expected: far + 4 }
    );
    assert_eq!(
        rank.admit_with(far + 7, false, false, true, 0),
        Admission::Unrecovered {
            missed: 3,
            cleared: false,
        }
    );
    assert!(rank.is_degraded());

    assert_eq!(
        rank.admit_with(far + 11, true, true, false, 0),
        Admission::Replay { expected: far + 8 }
    );
    assert_eq!(
        rank.admit_with(far + 11, true, true, false, 0),
        Admission::Unrecovered {
            missed: 3,
            cleared: false,
        }
    );
    assert_eq!(rank.cursor(), Cursor::Live(far + 11));
    assert!(rank.is_degraded());

    assert_eq!(
        rank.admit_with(far + 9, true, true, false, 0),
        Admission::Restart
    );
    assert_eq!(rank.cursor(), Cursor::Live(far + 9));
    assert!(!rank.is_degraded());

    rank.mark_degraded();
    assert_eq!(
        rank.admit_with(far + 7, true, true, true, 0),
        Admission::Restart
    );
    assert_eq!(rank.cursor(), Cursor::Live(far + 7));
    assert!(!rank.is_degraded());

    let far2 = far + 8 + GAP_CLEAR_THRESHOLD + 1;
    assert_eq!(
        rank.admit_with(far2, false, true, true, 0),
        Admission::Replay { expected: far + 8 }
    );
    assert_eq!(
        rank.admit_with(far2, false, true, true, 0),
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
        rank.admit(seq, false, 0);
    }
    assert_eq!(rank.admit(2_999, false, 0), Admission::Stale);
    assert_eq!(
        rank.admit(3_000 - RESTART_WINDOW + 1, false, 0),
        Admission::Stale
    );
    assert_eq!(
        rank.admit(3_000 - RESTART_WINDOW, false, 0),
        Admission::Restart
    );
    assert_eq!(rank.cursor(), Cursor::Live(3_000 - RESTART_WINDOW));
    let mut fresh = RankState::default();
    for seq in 1..=3_000 {
        fresh.admit(seq, false, 0);
    }
    assert_eq!(fresh.admit(1, false, 0), Admission::Restart);
    assert_eq!(fresh.admit(2, false, 0), Admission::Apply);
}

#[test]
fn a_lower_sequence_on_a_fresh_connection_is_a_restart() {
    let mut rank = RankState::default();
    for seq in 1..=5 {
        rank.admit(seq, false, 0);
    }
    rank.reconnected();
    assert_eq!(rank.admit(1, false, 0), Admission::Restart);
    assert_eq!(rank.admit(2, false, 0), Admission::Apply);
    assert_eq!(rank.admit(3, false, 0), Admission::Apply);
    assert_eq!(rank.admit(2, false, 0), Admission::Stale);
    rank.reconnected();
    assert_eq!(rank.admit(3, false, 0), Admission::Stale);
    assert_eq!(rank.admit(4, false, 0), Admission::Apply);
    rank.reconnected();
    assert_eq!(rank.admit(9, false, 0), Admission::Replay { expected: 5 });
}

#[test]
fn a_counter_at_its_start_below_the_cursor_is_a_restart() {
    let mut rank = RankState::default();
    for seq in 1..=5 {
        rank.admit(seq, false, 0);
    }
    // vLLM and SGLang count from 0, the mock engine from 1; neither
    // number can be a replayed duplicate under a cursor of 5.
    assert_eq!(rank.admit(0, false, 0), Admission::Restart);
    assert_eq!(rank.admit(1, false, 0), Admission::Apply);
    for seq in 2..=5 {
        rank.admit(seq, false, 0);
    }
    assert_eq!(rank.admit(1, false, 0), Admission::Restart);
    assert_eq!(rank.cursor(), Cursor::Live(1));
}

#[test]
fn a_clear_below_the_cursor_is_a_restart() {
    let mut rank = RankState::default();
    for seq in 1..=5 {
        rank.admit(seq, false, 0);
    }
    assert_eq!(rank.admit(0, true, 0), Admission::Restart);
    assert_eq!(rank.cursor(), Cursor::Live(0));
    assert_eq!(rank.admit(1, false, 0), Admission::Apply);
    assert_eq!(rank.admit(2, true, 0), Admission::Apply);
}

#[test]
fn a_snapshot_chunk_moves_the_cursor_wherever_it_is_stamped() {
    let mut rank = RankState::default();
    for seq in 1..=5 {
        rank.admit(seq, false, 0);
    }
    assert_eq!(rank.admit(9, false, 0), Admission::Replay { expected: 6 });
    rank.resync_to(40, 0);
    assert_eq!(rank.cursor(), Cursor::Live(40));
    assert!(rank.replay_pending().is_none());
    assert_eq!(rank.admit(41, false, 0), Admission::Apply);
    rank.reconnected();
    rank.resync_to(3, 0);
    assert_eq!(rank.admit(4, false, 0), Admission::Apply);
    assert_eq!(rank.resume_from(), 4);
}

#[test]
fn reset_forgets_the_cursor() {
    let mut rank = RankState::default();
    rank.admit(40, false, 7);
    rank.admit(42, false, 7);
    rank.reset();
    assert_eq!(rank.cursor(), Cursor::Initial);
    assert_eq!(rank.incarnation(), 0);
    assert_eq!(rank.resume_from(), 0);
    assert_eq!(rank.admit(7, false, 0), Admission::Apply);
}

#[test]
fn a_new_nonzero_incarnation_restarts_at_any_sequence() {
    let mut rank = RankState::default();
    for seq in 1..=3 {
        assert_eq!(rank.admit(seq, false, 11), Admission::Apply);
    }
    rank.reconnected();
    assert_eq!(rank.admit(4, false, 11), Admission::Apply);
    assert_eq!(rank.incarnation(), 11);

    rank.reconnected();
    assert_eq!(rank.admit(5, false, 22), Admission::Restart);
    assert_eq!(rank.incarnation(), 22);
    assert_eq!(rank.cursor(), Cursor::Live(5));

    assert_eq!(rank.admit(5, false, 33), Admission::Restart);
    assert_eq!(rank.incarnation(), 33);

    assert_eq!(rank.admit(10, false, 44), Admission::Restart);
    assert_eq!(rank.incarnation(), 44);
}

#[test]
fn a_new_incarnation_starts_the_rank_clean_whether_or_not_the_batch_is_indexed() {
    let mut rank = RankState::default();
    assert_eq!(rank.admit_with(5, false, false, true, 7), Admission::Apply);
    for (seq, indexed, incarnation) in [(6, false, 8), (7, true, 9)] {
        rank.mark_degraded();
        assert_eq!(
            rank.admit_with(seq, false, false, indexed, incarnation),
            Admission::Restart
        );
        assert!(!rank.is_degraded());
        assert_eq!(rank.incarnation(), incarnation);
        assert_eq!(rank.cursor(), Cursor::Live(seq));
    }
}

#[test]
fn an_unfinished_snapshot_leaves_a_counted_active_rank_unsettled_until_it_is_settled() {
    // Never heard, or not counted: nothing of the rank was lost, and it keeps an incarnation only
    // if it was heard in it.
    let mut rank = RankState::default();
    rank.start_over_unsettled(true, 7);
    assert!(!rank.is_unsettled());
    assert_eq!(rank.incarnation(), 0);
    assert_eq!(rank.admit(5, false, 7), Admission::Apply);
    rank.start_over_unsettled(false, 7);
    assert!(!rank.is_unsettled());
    assert_eq!(rank.incarnation(), 7);
    rank.settle();
    assert!(!rank.is_degraded());
    assert_eq!(rank.admit(5, false, 7), Admission::Apply);
    rank.start_over_unsettled(false, 8);
    assert!(!rank.is_unsettled());
    assert_eq!(rank.incarnation(), 0);

    // Live, then degraded: unsettled, and not yet degraded; keeps incarnation beside catch-up.
    assert_eq!(rank.admit(5, false, 7), Admission::Apply);
    assert_eq!(rank.admit(9, false, 7), Admission::Replay { expected: 6 });
    rank.start_over_unsettled(true, 8);
    assert!(rank.is_unsettled());
    assert!(!rank.is_degraded());
    assert_eq!(rank.cursor(), Cursor::Initial);
    assert_eq!(rank.replay_pending(), None);
    assert_eq!(rank.incarnation(), 7);
    assert_eq!(rank.catch_up_incarnation(), 8);
    rank.settle();
    assert!(rank.is_degraded());
    assert!(!rank.is_unsettled());
    assert_eq!(rank.catch_up_incarnation(), 8);
    rank.start_over_unsettled(true, 0);
    assert!(rank.is_unsettled());
    assert_eq!(rank.incarnation(), 7);
    assert_eq!(rank.catch_up_incarnation(), 0);
    rank.start_over_unsettled(true, 8);
    assert!(rank.is_unsettled());
    assert!(!rank.is_degraded());
    assert_eq!(rank.incarnation(), 7);
    assert_eq!(rank.catch_up_incarnation(), 8);

    // It stays unsettled where the row stopped counting it, and settling twice changes nothing.
    rank.start_over_unsettled(false, 8);
    assert!(rank.is_unsettled());
    assert_eq!(rank.incarnation(), 7);
    assert_eq!(rank.catch_up_incarnation(), 8);
    rank.settle();
    rank.settle();
    assert!(rank.is_degraded());

    // An unstamped active rank keeps incarnation 0 and no catch-up stamp.
    rank.reset();
    assert_eq!(rank.admit(5, false, 0), Admission::Apply);
    rank.start_over_unsettled(true, 8);
    assert!(rank.is_unsettled());
    assert_eq!(rank.incarnation(), 0);
    assert_eq!(rank.catch_up_incarnation(), 0);

    // A chunk alone does not settle it: the row may not index that chunk.
    rank.start_over_unsettled(true, 8);
    rank.resync_to(3, 8);
    assert!(rank.is_unsettled());
    assert_eq!(rank.incarnation(), 8);
    assert_eq!(rank.catch_up_incarnation(), 0);

    // What replaces the rank's blocks, or drops the rank, settles it as clean.
    let ends: [fn(&mut RankState); 4] = [
        RankState::snapshot_completed,
        RankState::reset,
        RankState::reset_sequence,
        RankState::clear_pending_replay,
    ];
    for end in ends {
        rank.reset();
        rank.mark_degraded();
        rank.start_over_unsettled(true, 8);
        end(&mut rank);
        assert!(!rank.is_unsettled());
        rank.settle();
        assert!(!rank.is_degraded());
    }
}

#[test]
fn a_completed_snapshot_forgets_a_rank_it_had_no_chunk_of_and_keeps_the_others() {
    let mut rank = RankState::default();
    for counted in [true, false] {
        assert_eq!(rank.admit(1, false, 7), Admission::Apply);
        rank.start_over_unsettled(counted, 7);
        assert_eq!(rank.incarnation(), 7);
        rank.snapshot_completed();
        assert_eq!(rank.incarnation(), 0);
        assert!(!rank.is_unsettled());
    }

    rank.resync_to(5, 7);
    rank.mark_degraded();
    rank.snapshot_completed();
    assert_eq!(rank.cursor(), Cursor::Live(5));
    assert_eq!(rank.incarnation(), 7);
    assert!(rank.is_degraded());
}

#[test]
fn a_sibling_gap_reset_records_catch_up_incarnation_and_marks_counted_live_or_degraded_ranks() {
    let mut rank = RankState::default();
    rank.reset_after_sibling_gap(true, 8);
    assert_eq!(rank.cursor(), Cursor::Initial);
    assert_eq!(rank.incarnation(), 0);
    assert_eq!(rank.catch_up_incarnation(), 0);
    assert!(!rank.is_degraded());

    assert_eq!(rank.admit(5, false, 7), Admission::Apply);
    rank.reset_after_sibling_gap(true, 7);
    assert_eq!(rank.cursor(), Cursor::Initial);
    assert_eq!(rank.incarnation(), 7);
    assert_eq!(rank.catch_up_incarnation(), 0);
    assert!(rank.is_degraded());

    rank.reset_after_sibling_gap(true, 0);
    assert!(rank.is_degraded());
    assert_eq!(rank.incarnation(), 7);
    assert_eq!(rank.catch_up_incarnation(), 0);

    rank.reset_after_sibling_gap(true, 8);
    assert!(rank.is_degraded());
    assert_eq!(rank.incarnation(), 7);
    assert_eq!(rank.catch_up_incarnation(), 8);

    rank.reset_after_sibling_gap(false, 9);
    assert!(!rank.is_degraded());
    assert_eq!(rank.incarnation(), 7);
    assert_eq!(rank.catch_up_incarnation(), 9);

    assert_eq!(rank.admit(5, false, 7), Admission::Apply);
    assert_eq!(rank.incarnation(), 7);
    assert_eq!(rank.catch_up_incarnation(), 0);
    rank.reset_after_sibling_gap(false, 7);
    assert_eq!(rank.cursor(), Cursor::Initial);
    assert!(!rank.is_degraded());
    assert_eq!(rank.incarnation(), 7);
    assert_eq!(rank.catch_up_incarnation(), 0);

    assert_eq!(rank.admit(5, false, 7), Admission::Apply);
    assert_eq!(rank.admit(9, false, 7), Admission::Replay { expected: 6 });
    rank.reset_after_sibling_gap(true, 9);
    assert!(rank.is_degraded());
    assert_eq!(rank.replay_pending(), None);
    assert_eq!(rank.cursor(), Cursor::Initial);
    assert_eq!(rank.incarnation(), 7);
    assert_eq!(rank.catch_up_incarnation(), 9);

    // Shared-life catch-up adopts 9 without restarting; a later change to 7 restarts.
    assert_eq!(rank.admit(1, false, 9), Admission::Apply);
    assert!(rank.is_degraded());
    assert_eq!(rank.incarnation(), 9);
    assert_eq!(rank.catch_up_incarnation(), 0);
    assert_eq!(rank.admit(2, false, 7), Admission::Restart);
    assert!(!rank.is_degraded());
    assert_eq!(rank.incarnation(), 7);

    // Independent continuation in 7 clears catch-up 8 so a later batch in 8 restarts.
    rank.reset_after_sibling_gap(true, 8);
    assert_eq!(rank.admit(4, false, 7), Admission::Apply);
    assert!(rank.is_degraded());
    assert_eq!(rank.incarnation(), 7);
    assert_eq!(rank.catch_up_incarnation(), 0);
    assert_eq!(rank.admit(5, false, 8), Admission::Restart);
    assert!(!rank.is_degraded());
    assert_eq!(rank.incarnation(), 8);

    // A third incarnation restarts immediately; any unstamped batch clears catch-up too.
    rank.reset_after_sibling_gap(true, 9);
    assert_eq!(rank.admit(1, false, 10), Admission::Restart);
    assert_eq!(rank.incarnation(), 10);
    assert_eq!(rank.catch_up_incarnation(), 0);

    rank.reset_after_sibling_gap(true, 11);
    assert_eq!(rank.admit(5, false, 0), Admission::Apply);
    assert_eq!(rank.catch_up_incarnation(), 0);
    assert_eq!(rank.admit(2, false, 11), Admission::Restart);
    assert_eq!(rank.incarnation(), 11);
    assert_eq!(rank.catch_up_incarnation(), 0);

    assert_eq!(rank.admit(3, true, 11), Admission::Apply);
    assert!(!rank.is_degraded());
    assert_eq!(rank.admit(9, false, 11), Admission::Replay { expected: 4 });
    rank.reset_after_sibling_gap(false, 11);
    assert!(!rank.is_degraded());
    assert_eq!(rank.replay_pending(), None);
    assert_eq!(rank.incarnation(), 11);
    assert_eq!(rank.catch_up_incarnation(), 0);

    rank.reset();
    assert_eq!(rank.incarnation(), 0);
    assert_eq!(rank.admit(5, false, 0), Admission::Apply);
    rank.reset_after_sibling_gap(true, 8);
    assert!(rank.is_degraded());
    assert_eq!(rank.incarnation(), 0);
    assert_eq!(rank.catch_up_incarnation(), 0);

    let clears: [fn(&mut RankState); 7] = [
        RankState::snapshot_completed,
        RankState::reset,
        RankState::reset_sequence,
        RankState::clear_pending_replay,
        |r| r.start_over_unsettled(true, 7),
        |r| r.start_over_unsettled(false, 7),
        |r| r.resync_to(3, 7),
    ];
    for clear in clears {
        rank.reset();
        assert_eq!(rank.admit(5, false, 7), Admission::Apply);
        rank.reset_after_sibling_gap(true, 8);
        assert_eq!(rank.catch_up_incarnation(), 8);
        clear(&mut rank);
        assert_eq!(rank.catch_up_incarnation(), 0);
        if rank.incarnation() == 7 {
            assert_eq!(rank.admit(6, false, 8), Admission::Restart);
        }
    }
}

#[test]
fn an_unstamped_batch_after_sibling_gap_clears_catch_up_incarnation() {
    let after_unstamped = || {
        let mut rank = RankState::default();
        assert_eq!(rank.admit(5, false, 10), Admission::Apply);
        rank.reset_after_sibling_gap(true, 20);
        assert_eq!(rank.cursor(), Cursor::Initial);
        assert_eq!(rank.incarnation(), 10);
        assert_eq!(rank.catch_up_incarnation(), 20);
        assert!(rank.is_degraded());

        assert_eq!(rank.admit(6, false, 0), Admission::Apply);
        assert_eq!(rank.cursor(), Cursor::Live(6));
        assert_eq!(rank.incarnation(), 10);
        assert!(rank.is_degraded());
        rank
    };

    let mut contiguous = after_unstamped();
    let mut below = after_unstamped();
    assert_eq!(
        (
            contiguous.catch_up_incarnation(),
            contiguous.admit(7, false, 20),
            below.admit(3, false, 20),
        ),
        (0, Admission::Restart, Admission::Restart)
    );
    for (rank, seq) in [(contiguous, 7), (below, 3)] {
        assert_eq!(rank.cursor(), Cursor::Live(seq));
        assert_eq!(rank.incarnation(), 20);
        assert_eq!(rank.catch_up_incarnation(), 0);
        assert!(!rank.is_degraded());
    }

    let mut same_life = after_unstamped();
    assert_eq!(same_life.admit(7, false, 10), Admission::Apply);
    assert_eq!(same_life.cursor(), Cursor::Live(7));
    assert_eq!(same_life.incarnation(), 10);
    assert_eq!(same_life.catch_up_incarnation(), 0);
    assert!(same_life.is_degraded());
}

#[test]
fn abandoning_a_snapshot_preserves_incarnation_and_pending_catch_up() {
    let mut rank = RankState::default();
    rank.abandon_snapshot(true);
    assert!(!rank.is_unsettled());
    assert_eq!(rank.incarnation(), 0);
    assert_eq!(rank.catch_up_incarnation(), 0);

    assert_eq!(rank.admit(5, false, 7), Admission::Apply);
    rank.abandon_snapshot(false);
    assert!(!rank.is_unsettled());
    assert_eq!(rank.cursor(), Cursor::Initial);
    assert_eq!(rank.incarnation(), 7);
    assert_eq!(rank.catch_up_incarnation(), 0);

    assert_eq!(rank.admit(5, false, 7), Admission::Apply);
    rank.reset_after_sibling_gap(true, 8);
    rank.abandon_snapshot(true);
    assert!(rank.is_unsettled());
    assert!(!rank.is_degraded());
    assert_eq!(rank.cursor(), Cursor::Initial);
    assert_eq!(rank.incarnation(), 7);
    assert_eq!(rank.catch_up_incarnation(), 8);

    rank.abandon_snapshot(false);
    assert!(rank.is_unsettled());
    assert_eq!(rank.incarnation(), 7);
    assert_eq!(rank.catch_up_incarnation(), 8);

    rank.settle();
    assert!(rank.is_degraded());
    assert!(!rank.is_unsettled());
    assert_eq!(rank.admit(1, false, 8), Admission::Apply);
    assert_eq!(rank.incarnation(), 8);
    assert_eq!(rank.catch_up_incarnation(), 0);
    assert!(rank.is_degraded());

    rank.reset();
    assert_eq!(rank.admit(5, false, 7), Admission::Apply);
    rank.start_over_unsettled(true, 8);
    rank.abandon_snapshot(true);
    assert!(rank.is_unsettled());
    assert_eq!(rank.incarnation(), 7);
    assert_eq!(rank.catch_up_incarnation(), 8);
    rank.settle();
    assert_eq!(rank.admit(6, false, 7), Admission::Apply);
    assert_eq!(rank.incarnation(), 7);
    assert_eq!(rank.catch_up_incarnation(), 0);
    assert!(rank.is_degraded());
}
