//! A stale view cannot list a fenced worker until the feed names it again or the fence lapses.

use super::*;

#[test]
fn a_view_older_than_a_leave_lists_nobody_splits_nothing_and_places_the_others() {
    let (scorer, pool) = three_classes();
    led(&scorer, &pool, 0, 15 * SECOND);
    scorer.on_membership(&Membership::Removed(pool[1].id));
    assert_eq!(ranges(&scorer), [(0, 0, 400), (1, 401, u32::MAX)]);
    // The stale view still uses the original row numbers for the surviving owners.
    assert_eq!(led(&scorer, &pool, 300, 16 * SECOND), Some(0));
    assert_eq!(led(&scorer, &pool, 2_000, 16 * SECOND), Some(2));
    assert_eq!(ranges(&scorer), [(0, 0, 400), (1, 401, u32::MAX)]);
    assert_eq!(loads(&scorer), (vec![1_000, 3_000], 6_000));
    assert_eq!(scorer.listed.load().len(), 2, "the index names the two");
    // If only the leaver survives filtering, nobody is seated and the picker draws.
    assert_eq!(
        led_by(&scorer, &prefill("m", 300, 16 * SECOND), &pool, &[1]),
        None
    );
    assert_eq!(ranges(&scorer).len(), 2);
}

#[test]
fn a_partition_first_seen_through_a_view_older_than_a_leave_lists_the_others() {
    let scorer = scorer(NEVER, 1.5, 5);
    let pool = pool(3);
    scorer.on_membership(&Membership::Removed(pool[1].id));
    assert_eq!(led(&scorer, &pool, 3_000, SECOND), Some(2));
    assert_eq!(ranges(&scorer), [(0, 0, 2_047), (1, 2_048, u32::MAX)]);
    assert_eq!(loads(&scorer), (vec![0, 0], 0));
}

/// Fence before removal and release the fence lock before walking the partitions.
#[test]
fn a_leaver_is_fenced_while_its_partition_still_lists_it() {
    let scorer = Arc::new(scorer(NEVER, 1.5, 5));
    let pool = pool(3);
    led(&scorer, &pool, 0, SECOND);
    let gone = pool[1].id;
    let partition = of(&scorer, "m");
    let held = partition.lock();
    let feed = {
        let scorer = Arc::clone(&scorer);
        std::thread::spawn(move || scorer.on_membership(&Membership::Removed(gone)))
    };
    let deadline = Instant::now() + std::time::Duration::from_secs(5);
    let mut fenced = false;
    while !fenced && Instant::now() < deadline {
        fenced = scorer
            .fence
            .try_lock_for(std::time::Duration::from_millis(100))
            .is_some_and(|fence| fence.holds(gone));
        std::thread::yield_now();
    }
    assert!(
        held.by_id.contains_key(&gone),
        "the held partition lists it"
    );
    assert!(fenced, "no fence on the leaver while the walk waited");
    // Listing needs the fence lock even while the feed waits for the partition.
    let free = (0..10).all(|_| {
        std::thread::sleep(std::time::Duration::from_millis(20));
        scorer
            .fence
            .try_lock_for(std::time::Duration::from_millis(50))
            .is_some()
    });
    assert!(free, "the fence is held across the walk");
    drop(held);
    feed.join().expect("the feed's call");
    assert!(!partition.lock().by_id.contains_key(&gone));
    led(&scorer, &pool, 0, 2 * SECOND);
    assert_eq!(loads(&scorer).0.len(), 2, "an older view lists it nowhere");
}

/// A snapshot fences indexed leavers before reading the partition table.
#[test]
fn a_snapshot_s_leaver_is_fenced_before_a_partition_made_during_its_walk() {
    let scorer = Arc::new(scorer(NEVER, 1.5, 5));
    let pool = pool(3);
    led(&scorer, &pool, 0, SECOND);
    let gone = pool[1].id;
    let stay = [pool[0].id, pool[2].id];
    let partition = of(&scorer, "m");
    let held = partition.lock();
    let feed = {
        let scorer = Arc::clone(&scorer);
        std::thread::spawn(move || scorer.on_membership(&Membership::Snapshot(&stay)))
    };
    let deadline = Instant::now() + std::time::Duration::from_secs(5);
    let mut fenced = false;
    while !fenced && Instant::now() < deadline {
        fenced = scorer
            .fence
            .try_lock_for(std::time::Duration::from_millis(100))
            .is_some_and(|fence| fence.holds(gone));
        std::thread::yield_now();
    }
    // The walk can miss a partition created after its table read. Model n's stale view
    // still shows the leaver, so the fence must already be in place.
    let _ = led_by(&scorer, &prefill("n", 0, SECOND), &pool, &all(&pool));
    drop(held);
    feed.join().expect("the feed's call");
    let listed = |model: &str| -> Vec<WorkerId> {
        of(&scorer, model)
            .lock()
            .members
            .iter()
            .map(|member| member.id)
            .collect()
    };
    assert_eq!(listed("n"), stay, "the partition made during the walk");
    assert_eq!(listed("m"), stay, "the partition the walk waited for");
    assert!(fenced, "no fence on the leaver while the walk waited");
}

/// The walk must fence an unindexed leaver before removing it from its partition.
#[test]
fn a_snapshot_fences_a_leaver_its_partition_lists_and_the_index_does_not() {
    let scorer = scorer(NEVER, 1.5, 5);
    let pool = pool(3);
    led(&scorer, &pool[..2], 0, SECOND);
    // Simulate a decision between listing under the partition lock and updating the index.
    of(&scorer, "m").lock().list(&pool, |_| false);
    let gone = pool[2].id;
    assert!(!scorer.listed.load().contains_key(&gone));
    scorer.on_membership(&Membership::Snapshot(&[pool[0].id, pool[1].id]));
    assert!(scorer.fence.lock().holds(gone), "the walk fenced nobody");
    led(&scorer, &pool, 0, 2 * SECOND);
    assert_eq!(loads(&scorer).0.len(), 2, "an older view lists it nowhere");
}

/// Listing checks the fence for every unlisted row, including rows dropped by filters.
#[test]
fn a_fenced_row_the_filters_dropped_joins_nowhere_beside_a_new_row() {
    let (scorer, pool) = booked(NEVER, 1.5, &[100, 40]);
    let gone = pool[1].id;
    scorer.on_membership(&Membership::Removed(gone));
    let wider = self::pool(3);
    let _ = led_by(&scorer, &prefill("m", 0, 2 * SECOND), &wider, &[0, 2]);
    let listed: Vec<WorkerId> = of(&scorer, "m")
        .lock()
        .members
        .iter()
        .map(|member| member.id)
        .collect();
    assert_eq!(listed, [wider[0].id, wider[2].id]);
}

#[test]
fn a_view_older_than_two_leaves_places_the_rows_behind_them_as_a_new_view_does() {
    let (scorer, pool) = booked(NEVER, 1.5, &[10, 20, 30, 40, 50, 60]);
    for row in [1, 3] {
        scorer.on_membership(&Membership::Removed(pool[row].id));
    }
    let mut new: Vec<Candidate> = [0, 2, 4, 5].map(|row: usize| pool[row]).to_vec();
    for (position, row) in new.iter_mut().enumerate() {
        row.position = position as u32;
    }
    // Only the first leaver passed the filters in the old view.
    let kept = [0, 1, 2, 4, 5];
    for tokens in [0, 1_000, 2_000, 3_000, 4_000] {
        let facts = prefill("m", tokens, 2 * SECOND);
        let by_new = led(&scorer, &new, tokens, 2 * SECOND).map(|row| new[row as usize].id);
        let by_old = led_by(&scorer, &facts, &pool, &kept).map(|row| pool[row as usize].id);
        assert_eq!(by_old, by_new, "{tokens} tokens");
        assert!(by_old.is_some(), "{tokens} tokens have an owner");
    }
    assert_eq!(loads(&scorer), (vec![10, 30, 50, 60], 210));
}

/// Clearing fenced rows on each listing bounds their count by the size of one view.
#[test]
fn the_fenced_rows_a_partition_keeps_are_its_last_listings_alone() {
    let (scorer, pool) = booked(NEVER, 1.5, &[10, 20, 30]);
    let gone = pool[1].id;
    scorer.on_membership(&Membership::Removed(gone));
    for _ in 0..3 {
        led(&scorer, &pool, 0, 2 * SECOND);
        assert_eq!(of(&scorer, "m").lock().fenced, [(1, gone)]);
    }
    scorer.on_membership(&Membership::Added(gone));
    led(&scorer, &pool, 0, 2 * SECOND);
    assert!(of(&scorer, "m").lock().fenced.is_empty());
    assert_eq!(loads(&scorer).0.len(), 3);
}

#[test]
fn the_feed_naming_a_worker_again_lifts_its_fence() {
    let (scorer, pool) = booked(NEVER, 1.5, &[100, 40]);
    let gone = pool[1].id;
    scorer.on_membership(&Membership::Removed(gone));
    led(&scorer, &pool, 0, 2 * SECOND);
    assert_eq!(loads(&scorer), (vec![100], 140), "fenced");
    scorer.on_membership(&Membership::Added(gone));
    led(&scorer, &pool, 0, 2 * SECOND);
    assert_eq!(loads(&scorer), (vec![100, 0], 140), "named again");
    scorer.on_membership(&Membership::Added(gone));
    led(&scorer, &pool, 0, 2 * SECOND);
    assert_eq!(loads(&scorer), (vec![100, 0], 140), "named twice");

    // The ID returns as the new handle of a worker this model never listed.
    let (scorer, pool) = booked(NEVER, 1.5, &[100, 40]);
    scorer.on_membership(&Membership::Removed(gone));
    scorer.on_membership(&Membership::Replaced {
        old: WorkerId(7),
        new: gone,
    });
    led(&scorer, &pool, 0, 2 * SECOND);
    assert_eq!(loads(&scorer), (vec![100, 0], 140));

    let (scorer, pool) = booked(NEVER, 1.5, &[100, 40]);
    scorer.on_membership(&Membership::Removed(gone));
    scorer.on_membership(&Membership::Snapshot(&[pool[0].id, gone]));
    led(&scorer, &pool, 0, 2 * SECOND);
    assert_eq!(loads(&scorer), (vec![100, 0], 140));
}

#[test]
fn a_replaced_handle_and_a_snapshot_s_leavers_are_fenced_as_a_removed_worker_is() {
    // The old view must not add a second member under the replaced handle.
    let (scorer, pool) = booked(NEVER, 1.5, &[100, 40]);
    let fresh = WorkerId(900);
    scorer.on_membership(&Membership::Replaced {
        old: pool[1].id,
        new: fresh,
    });
    led(&scorer, &pool, 0, 2 * SECOND);
    assert_eq!(loads(&scorer), (vec![100, 40], 140), "it stands once");
    scorer.on_membership(&Membership::Replaced {
        old: fresh,
        new: fresh,
    });
    assert!(!scorer.fence.lock().is_retired(fresh, Instant::now()));

    let (scorer, pool) = three_classes();
    scorer.on_membership(&Membership::Snapshot(&[pool[2].id]));
    assert_eq!(led(&scorer, &pool, 300, 12 * SECOND), Some(2));
    assert_eq!(loads(&scorer), (vec![3_000], 6_000));
}

#[test]
fn the_fence_lapses_after_its_window_and_the_worker_joins_from_a_view_again() {
    let now = Instant::now();
    let (scorer, pool) = booked(NEVER, 1.5, &[100, 40]);
    let gone = pool[1].id;
    let half = now
        .checked_sub(RETIRED_WORKER_TTL / 2)
        .expect("half a fence back");
    scorer.fence.lock().retire(gone, half);
    of(&scorer, "m").lock().remove(gone);
    led(&scorer, &pool, 0, 2 * SECOND);
    assert_eq!(loads(&scorer), (vec![100], 140), "still fenced");

    // The same leave a whole fence back: the id may be a new worker's.
    let (scorer, pool) = booked(NEVER, 1.5, &[100, 40]);
    let whole = now
        .checked_sub(RETIRED_WORKER_TTL)
        .expect("a whole fence back");
    scorer.fence.lock().retire(gone, whole);
    of(&scorer, "m").lock().remove(gone);
    led(&scorer, &pool, 0, 2 * SECOND);
    assert_eq!(loads(&scorer), (vec![100, 0], 140), "lapsed");
    assert!(
        scorer.fence.lock().is_empty(),
        "the decision that listed forgot the lapsed retirement"
    );
}
