use super::*;

#[test]
fn pending_duplicate_stores_survive_partial_removal_and_transfer_to_extra_copies() {
    let view = WorkerGroups::new();
    view.learn(1, Some(WINDOW), 0);

    view.group_stored(1, &[engine(0)]);
    view.group_stored(1, &[engine(0)]);
    view.group_removed(1, &[engine(0)]);
    assert_eq!(view.pending_blocks(), 1);
    assert_eq!(view.main_stored(None, &[(engine(0), ContentHash(100))]), 1);
    assert_eq!(view.pending_blocks(), 0);
    assert_eq!(view.retained_blocks(), 1);
    view.group_removed(1, &[engine(0)]);
    assert_eq!(view.retained_blocks(), 0);

    view.group_stored(1, &[engine(1)]);
    view.group_stored(1, &[engine(1)]);
    assert_eq!(view.main_stored(None, &[(engine(1), ContentHash(101))]), 1);
    assert_eq!(view.retained_blocks(), 1);
    view.group_removed(1, &[engine(1)]);
    assert_eq!(view.retained_blocks(), 1);
    view.group_removed(1, &[engine(1)]);
    assert_eq!(view.retained_blocks(), 0);

    for _ in 0..(usize::from(COPIES_CAP) + 4) {
        view.group_stored(1, &[engine(2)]);
    }
    for _ in 0..(COPIES_CAP - 1) {
        view.group_removed(1, &[engine(2)]);
        assert_eq!(view.pending_blocks(), 1);
    }
    view.group_removed(1, &[engine(2)]);
    assert_eq!(view.pending_blocks(), 0);

    for _ in 0..(usize::from(COPIES_CAP) + 4) {
        view.group_stored(1, &[engine(3)]);
    }
    assert_eq!(view.main_stored(None, &[(engine(3), ContentHash(103))]), 1);
    for _ in 0..(COPIES_CAP - 1) {
        view.group_removed(1, &[engine(3)]);
        assert_eq!(view.retained_blocks(), 1);
    }
    view.group_removed(1, &[engine(3)]);
    assert_eq!(view.retained_blocks(), 0);

    view.main_stored(None, &[(engine(4), ContentHash(104))]);
    for _ in 0..(usize::from(COPIES_CAP) + 4) {
        view.group_stored(1, &[engine(4)]);
    }
    for _ in 0..(COPIES_CAP - 1) {
        view.group_removed(1, &[engine(4)]);
        assert_eq!(view.retained_blocks(), 1);
    }
    view.group_removed(1, &[engine(4)]);
    assert_eq!(view.retained_blocks(), 0);
}

#[test]
fn clear_and_restarted_handle_pending_extra_copies_consistently() {
    let view = WorkerGroups::new();
    view.learn(1, Some(WINDOW), 0);

    view.group_stored(1, &[engine(0)]);
    view.group_stored(1, &[engine(0)]);
    view.clear();
    assert_eq!(view.pending_blocks(), 0);
    view.group_stored(1, &[engine(0)]);
    view.group_removed(1, &[engine(0)]);
    assert_eq!(view.pending_blocks(), 0);

    view.main_stored(None, &[(engine(1), ContentHash(101))]);
    view.group_stored(1, &[engine(1)]);
    view.group_stored(1, &[engine(1)]);
    view.restarted();
    assert_eq!(view.pending_blocks(), 1);
    assert_eq!(view.retained_blocks(), 0);
    view.group_removed(1, &[engine(1)]);
    assert_eq!(view.pending_blocks(), 1);
    assert_eq!(view.main_stored(None, &[(engine(1), ContentHash(101))]), 1);
    assert_eq!(view.retained_blocks(), 1);
    view.group_removed(1, &[engine(1)]);
    assert_eq!(view.retained_blocks(), 0);

    view.main_stored(None, &[(engine(2), ContentHash(102))]);
    view.group_stored(1, &[engine(2)]);
    view.group_stored(1, &[engine(2)]);
    view.restarted();
    assert_eq!(view.main_stored(None, &[(engine(2), ContentHash(102))]), 1);
    view.group_removed(1, &[engine(2)]);
    assert_eq!(view.retained_blocks(), 1);
    view.group_removed(1, &[engine(2)]);
    assert_eq!(view.retained_blocks(), 0);

    view.main_stored(None, &[(engine(5), ContentHash(105))]);
    view.group_stored(1, &[engine(5), engine(5)]);
    assert_eq!(view.waiting(mask_of(1), &[engine(5)]), 1);
    view.restarted();
    assert_eq!(view.main_stored(None, &[(engine(5), ContentHash(105))]), 1);
    view.group_removed(1, &[engine(5)]);
    assert_eq!(view.retained_blocks(), 1);
    view.group_removed(1, &[engine(5)]);
    assert_eq!(view.retained_blocks(), 1);
    view.group_removed(1, &[engine(5)]);
    assert_eq!(view.retained_blocks(), 0);

    view.main_stored(None, &[(engine(6), ContentHash(106))]);
    view.group_stored(1, &[engine(6)]);
    assert_eq!(view.waiting(mask_of(1), &[engine(6)]), 1);
    view.restarted();
    assert_eq!(view.main_stored(None, &[(engine(6), ContentHash(106))]), 1);
    view.group_removed(1, &[engine(6)]);
    assert_eq!(view.retained_blocks(), 1);
    view.group_removed(1, &[engine(6)]);
    assert_eq!(view.retained_blocks(), 0);
}

#[test]
fn restarted_preserves_per_engine_copy_ownership_at_shared_prefix() {
    let view = WorkerGroups::new();
    view.learn(1, Some(WINDOW), 0);

    view.main_stored(None, &[(engine(3), ContentHash(103))]);
    view.group_stored(1, &[engine(3)]);
    view.group_stored(1, &[engine(4)]);
    view.group_stored(1, &[engine(4)]);
    assert_eq!(view.main_stored(None, &[(engine(4), ContentHash(103))]), 1);
    view.restarted();
    assert_eq!(view.pending_blocks(), 2);
    assert_eq!(view.retained_blocks(), 0);

    view.group_removed(1, &[engine(3)]);
    assert_eq!(view.pending_blocks(), 1);
    view.group_removed(1, &[engine(3)]);
    assert_eq!(view.pending_blocks(), 1);
    view.group_removed(1, &[engine(4)]);
    assert_eq!(view.pending_blocks(), 1);
    view.group_removed(1, &[engine(4)]);
    assert_eq!(view.pending_blocks(), 0);

    view.main_stored(None, &[(engine(5), ContentHash(105))]);
    view.group_stored(1, &[engine(5)]);
    view.group_stored(1, &[engine(6)]);
    view.group_stored(1, &[engine(6)]);
    assert_eq!(view.main_stored(None, &[(engine(6), ContentHash(105))]), 1);
    view.restarted();
    assert_eq!(view.main_stored(None, &[(engine(5), ContentHash(105))]), 1);
    assert_eq!(view.main_stored(None, &[(engine(6), ContentHash(105))]), 1);
    view.group_removed(1, &[engine(6)]);
    assert_eq!(view.retained_blocks(), 1);
    view.group_removed(1, &[engine(5)]);
    assert_eq!(view.retained_blocks(), 1);
    view.group_removed(1, &[engine(6)]);
    assert_eq!(view.retained_blocks(), 0);
}

#[test]
fn restarted_respects_pending_cap_for_new_and_existing_hashes() {
    let view = WorkerGroups::new();
    view.learn(1, Some(WINDOW), 0);
    view.learn(2, Some(WINDOW), 0);

    let existing = SequenceHash(0);
    let overflow = SequenceHash(PENDING_CAP as u64 + 1);
    view.main_stored(
        None,
        &[(existing, ContentHash(100)), (overflow, ContentHash(101))],
    );
    view.group_stored(1, &[existing, overflow]);
    view.group_stored(1, &[existing, overflow]);

    let pending_hashes: Vec<SequenceHash> = (0..PENDING_CAP as u64).map(SequenceHash).collect();
    assert_eq!(view.waiting(mask_of(2), &pending_hashes), PENDING_CAP);
    assert_eq!(view.dropped_blocks(), 0);

    view.restarted();
    assert_eq!(view.pending_blocks(), PENDING_CAP);
    assert_eq!(view.dropped_blocks(), 1);
    assert_eq!(view.retained_blocks(), 0);

    assert_eq!(view.main_stored(None, &[(overflow, ContentHash(101))]), 0);
    assert_eq!(view.main_stored(None, &[(existing, ContentHash(100))]), 1);
    assert_eq!(view.retained_blocks(), 1);
    view.group_removed(1, &[existing]);
    assert_eq!(view.retained_blocks(), 1);
    assert_eq!(view.cap(&prefixes(1), 1, 16), Cap { depth: 1, by: None });
    view.group_removed(1, &[existing]);
    assert_eq!(view.retained_blocks(), 1);
    assert_eq!(
        view.cap(&prefixes(1), 1, 16),
        Cap {
            depth: 0,
            by: Some(1)
        }
    );
    view.group_removed(2, &[existing]);
    assert_eq!(view.retained_blocks(), 0);
}

#[test]
fn removing_pending_hash_from_unrelated_group_preserves_pending_and_copies() {
    let view = WorkerGroups::new();
    view.learn(1, Some(WINDOW), 0);
    view.learn(2, Some(WINDOW), 0);

    view.group_stored(1, &[engine(0)]);
    view.group_removed(2, &[engine(0)]);
    assert_eq!(view.pending_blocks(), 1);
    view.group_removed(1, &[engine(0)]);
    assert_eq!(view.pending_blocks(), 0);

    view.group_stored(1, &[engine(1)]);
    view.group_stored(1, &[engine(1)]);
    view.group_removed(2, &[engine(1)]);
    assert_eq!(view.pending_blocks(), 1);
    view.group_removed(1, &[engine(1)]);
    assert_eq!(view.pending_blocks(), 1);
    view.group_removed(1, &[engine(1)]);
    assert_eq!(view.pending_blocks(), 0);
}

#[test]
fn restarted_orders_pending_overflow_deterministically_by_hash() {
    const FREE_SLOTS: usize = 8;
    const RETAINED: usize = 16;
    let view = WorkerGroups::new();
    view.learn(1, Some(WINDOW), 0);
    let pending: Vec<SequenceHash> = (0..(PENDING_CAP - FREE_SLOTS) as u64)
        .map(SequenceHash)
        .collect();
    assert_eq!(view.waiting(mask_of(1), &pending), PENDING_CAP - FREE_SLOTS);

    let base = PENDING_CAP as u64;
    let unretained = SequenceHash(base + 5);
    let hashes: Vec<SequenceHash> = (0..RETAINED as u64)
        .map(|offset| SequenceHash(base + 10 + offset))
        .collect();
    let mut main_blocks: Vec<(SequenceHash, ContentHash)> = hashes
        .iter()
        .rev()
        .enumerate()
        .map(|(idx, &hash)| (hash, ContentHash(200 + idx as u64)))
        .collect();
    main_blocks.push((unretained, ContentHash(102)));
    view.main_stored(None, &main_blocks);
    view.group_stored(1, &hashes);
    view.main_removed(&[hashes[0]]);

    view.restarted();
    assert_eq!(view.pending_blocks(), PENDING_CAP);
    assert_eq!(view.dropped_blocks(), (RETAINED - FREE_SLOTS) as u64);
    for (idx, &hash) in hashes.iter().enumerate() {
        let want = usize::from(idx < FREE_SLOTS);
        assert_eq!(
            view.main_stored(None, &[(hash, ContentHash(300 + idx as u64))]),
            want,
            "hash at index {idx} survival mismatch"
        );
    }
    assert_eq!(view.main_stored(None, &[(unretained, ContentHash(102))]), 0);
}
