use mock_worker::{engine::Engine, kv_zmq::Wire};

use super::harness::{on_both_wires, Bed, Setup};

/// Clears the engine's cache and serves two prompts, whose blocks are then all there is anywhere.
/// Known gap: standalone gateway `RankState::admit` (`recovery.rs:109-147`) still retains
/// `degraded = true` after an in-order clear, unlike Grand Central (`#14630`, `kv_cursor.rs:77`).
async fn assert_a_clear_repairs(bed: &mut Bed) {
    bed.engine.reset();
    bed.serve(2).await;
    assert_eq!(bed.engine.cache_len(), 8);
    bed.settle().await;
    assert_equal_but_marked(bed).await;
}

/// The indexes equal the engine. A cache clear lifts Grand Central's mark while the gateway keeps
/// its own until a new follower starts.
async fn assert_equal_but_marked(bed: &mut Bed) {
    bed.assert_no_phantom();
    bed.assert_none_missing();
    bed.assert_degraded(true, false);
    bed.stop_followers().await;
    bed.start_followers().await;
    bed.settle().await;
    bed.assert_exact();
}

#[tokio::test(start_paused = true)]
async fn lost_batches_the_publisher_still_holds_are_replayed_page_by_page() {
    on_both_wires(Setup::default(), async |bed| {
        let before = bed.lookups();
        bed.engine.fault_replay_page_cap(Some(2));
        bed.engine.fault_drop(5);
        bed.hold_replay();
        bed.serve(6).await;
        bed.replay_asked().await;
        bed.assert_still_answers(&before);

        bed.release_replay();
        bed.relay_counted("the gap filled", |c| c.gap_batches_recovered, 5)
            .await;
        bed.settle().await;
        assert_eq!(bed.relay_counts().gap_batches_lost, 0);
        assert_eq!(bed.replays_asked(), 3);
        bed.assert_exact();
    })
    .await;
}

/// `lose` has the engine lose two batches for good.
async fn assert_a_loss_degrades(lose: impl Fn(&Engine)) {
    on_both_wires(Setup::default(), async |bed| {
        let before = bed.lookups();
        let before_served = bed.served();
        let before_cached: Vec<u32> = (0..before_served).map(|id| bed.cached(id)).collect();
        lose(&bed.engine);
        bed.hold_replay();
        bed.serve(2).await;
        let after_lost: Vec<u32> = (0..before_served).map(|id| bed.cached(id)).collect();
        bed.serve(1).await;
        bed.replay_asked().await;
        bed.assert_still_answers(&before);

        bed.release_replay();
        bed.relay_counted("the gap given up", |c| c.gap_batches_lost, 2)
            .await;
        bed.settle().await;
        // The lost batches evicted blocks and stored others; the third batch applied.
        assert_eq!((bed.phantoms(), bed.missing()), (4, 4));
        let surviving = bed.served() - 1;
        assert_eq!(bed.score(surviving), 4);
        assert_eq!(bed.central_score(surviving), 4);
        let mut evicted_by_surviving = Vec::new();
        let mut evicted_only_by_lost = Vec::new();
        for id in 0..before_served {
            let (was, mid, now) = (
                before_cached[id as usize],
                after_lost[id as usize],
                bed.cached(id),
            );
            if now < mid {
                evicted_by_surviving.push(id);
                assert_eq!(bed.score(id), now, "gateway prompt {id}");
                assert_eq!(bed.central_score(id), now, "Grand Central prompt {id}");
            } else if mid < was {
                evicted_only_by_lost.push(id);
                assert!(bed.score(id) > now, "gateway phantom prompt {id}");
                assert!(
                    bed.central_score(id) > now,
                    "Grand Central phantom prompt {id}"
                );
            } else {
                assert_eq!(bed.score(id), now, "gateway untouched prompt {id}");
                assert_eq!(
                    bed.central_score(id),
                    now,
                    "Grand Central untouched prompt {id}"
                );
            }
        }
        assert!(!evicted_by_surviving.is_empty());
        assert!(!evicted_only_by_lost.is_empty());
        bed.assert_degraded(true, true);
        assert_a_clear_repairs(bed).await;
    })
    .await;
}

#[tokio::test(start_paused = true)]
async fn lost_batches_the_publisher_does_not_hold_degrade_the_rank() {
    assert_a_loss_degrades(|engine| engine.fault_drop_unreplayable(2)).await;
}

#[tokio::test(start_paused = true)]
async fn lost_batches_whose_replay_is_never_answered_degrade_the_rank() {
    assert_a_loss_degrades(|engine| {
        engine.fault_drop(2);
        engine.fault_replay_drop(1);
    })
    .await;
}

#[tokio::test(start_paused = true)]
async fn repeated_batches_change_nothing() {
    on_both_wires(Setup::default(), async |bed| {
        bed.engine.fault_duplicate(3);
        bed.serve(3).await;
        bed.relay_counted("the copies dropped", |c| c.live_duplicates, 3)
            .await;
        bed.settle().await;
        assert_eq!(bed.relay_counts().publisher_restarts, 0);
        bed.assert_exact();
    })
    .await;
}

#[tokio::test(start_paused = true)]
async fn swapped_batches_rebuild_the_rank() {
    on_both_wires(Setup::default(), async |bed| {
        let before = bed.lookups();
        bed.engine.fault_swap(1);
        bed.hold_replay();
        bed.serve(2).await;
        bed.replay_asked().await;
        bed.assert_still_answers(&before);

        bed.release_replay();
        bed.relay_counted("the late batch", |c| c.publisher_restarts, 1)
            .await;
        // The rebuild ends at the late batch; the next live batch brings back the one after it.
        bed.settle_at(bed.last_sequence() - 1).await;
        bed.serve(1).await;
        bed.settle().await;
        assert_eq!(bed.relay_counts().gap_batches_lost, 0);
        bed.assert_exact();
    })
    .await;
}

#[tokio::test(start_paused = true)]
async fn a_publisher_restart_with_a_cleared_cache_rebuilds_the_rank() {
    on_both_wires(Setup::default(), async |bed| {
        let before = bed.lookups();
        bed.engine.reset();
        bed.restart_publisher_at(0).await;
        bed.assert_still_answers(&before);

        bed.serve(3).await;
        bed.relay_counted("the restart", |c| c.publisher_restarts, 1)
            .await;
        bed.settle().await;
        assert_eq!(bed.relay_counts().gap_batches_lost, 0);
        bed.assert_exact();
    })
    .await;
}

#[tokio::test(start_paused = true)]
async fn a_restart_past_the_cursor_with_a_cleared_cache_leaves_only_the_mark() {
    on_both_wires(Setup::default(), async |bed| {
        let before = bed.lookups();
        let last = bed.last_sequence();
        bed.engine.reset();
        bed.restart_publisher_at(last + 10).await;
        bed.assert_still_answers(&before);

        bed.serve(2).await;
        bed.relay_counted("the skipped sequences", |c| c.gap_batches_lost, 9)
            .await;
        bed.settle().await;
        assert_eq!(bed.relay_counts().publisher_restarts, 0);
        assert_equal_but_marked(bed).await;
    })
    .await;
}

#[tokio::test(start_paused = true)]
async fn a_restart_past_the_cursor_with_a_kept_cache_degrades_the_rank() {
    on_both_wires(Setup::default(), async |bed| {
        let before = bed.lookups();
        let last = bed.last_sequence();
        bed.restart_publisher_at(last + 10).await;
        bed.assert_still_answers(&before);

        bed.serve(2).await;
        bed.relay_counted("the skipped sequences", |c| c.gap_batches_lost, 9)
            .await;
        bed.settle().await;
        bed.assert_no_phantom();
        bed.assert_none_missing();
        bed.assert_degraded(true, true);
        assert_a_clear_repairs(bed).await;
    })
    .await;
}

/// Known gap: vLLM sends no clear at its start, so a new engine whose first sequence is past the
/// cursor reads as lost batches, and the old engine's blocks stay indexed until the next clear.
/// Only the degraded mark tells of them. SGLang's startup clear removes them.
#[tokio::test(start_paused = true)]
async fn a_new_engine_past_the_cursor_leaves_phantoms_until_a_clear() {
    on_both_wires(Setup::default(), async |bed| {
        let before = bed.lookups();
        let last = bed.last_sequence();
        bed.replace_engine_at(last + 10).await;
        bed.assert_still_answers(&before);

        bed.serve(2).await;
        bed.relay_counted("the skipped sequences", |c| c.gap_batches_lost, 9)
            .await;
        bed.settle().await;
        assert_eq!(bed.phantoms() > 0, bed.wire == Wire::Vllm);
        bed.assert_none_missing();
        bed.assert_degraded(true, bed.wire == Wire::Vllm);
        assert_a_clear_repairs(bed).await;
    })
    .await;
}

#[tokio::test(start_paused = true)]
async fn a_new_relay_rebuilds_from_a_replay_that_reaches_the_first_batch() {
    on_both_wires(Setup::default(), async |bed| {
        let before = bed.lookups();
        bed.stop_relay().await;
        bed.serve(4).await;
        bed.assert_still_answers(&before);

        bed.start_relay();
        bed.settle().await;
        assert_eq!(bed.relay_counts().unknown_before_start, 0);
        bed.assert_exact();
        bed.serve(2).await;
        bed.settle().await;
        bed.assert_exact();
    })
    .await;
}

#[tokio::test(start_paused = true)]
async fn a_new_relay_whose_replay_has_rolled_degrades_the_rank() {
    let setup = Setup {
        buffer_steps: 4,
        ..Setup::default()
    };
    on_both_wires(setup, async |bed| {
        let before = bed.lookups();
        bed.stop_relay().await;
        bed.serve(4).await;
        bed.assert_still_answers(&before);

        bed.start_relay();
        bed.settle().await;
        assert!(bed.relay_counts().unknown_before_start > 0);
        bed.assert_no_phantom();
        assert!(bed.missing() > 0);
        bed.assert_degraded(true, true);
        assert_a_clear_repairs(bed).await;
    })
    .await;
}

#[tokio::test(start_paused = true)]
async fn new_followers_rebuild_from_the_relays_history() {
    on_both_wires(Setup::default(), async |bed| {
        bed.stop_followers().await;
        bed.serve(3).await;
        bed.start_followers().await;
        bed.settle().await;
        assert_eq!(bed.relay_counts().served_snapshots, 0);
        bed.assert_exact();
    })
    .await;
}

#[tokio::test(start_paused = true)]
async fn new_followers_rebuild_from_a_snapshot_once_the_history_has_rolled() {
    let setup = Setup {
        history_batches: 4,
        ..Setup::default()
    };
    on_both_wires(setup, async |bed| {
        bed.stop_followers().await;
        bed.serve(3).await;
        bed.start_followers().await;
        bed.assert_no_phantom();
        bed.settle().await;
        assert_eq!(bed.relay_counts().served_snapshots, 2);
        bed.assert_exact();
        bed.serve(2).await;
        bed.settle().await;
        bed.assert_exact();
    })
    .await;
}
