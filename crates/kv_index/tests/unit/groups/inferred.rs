use super::*;

#[test]
fn leaf_only_checkpoint_caps_interior_prefixes_and_hits_leaf() {
    let view = WorkerGroups::new();
    view.set_inferred_state(true);
    let main: Vec<(SequenceHash, ContentHash)> = contents(6)
        .into_iter()
        .enumerate()
        .map(|(at, content)| (engine(at), content))
        .collect();
    view.main_stored(None, &main);
    let path = prefixes(6);

    for depth in 1..6 {
        assert_eq!(
            view.cap(&path, depth, 16),
            Cap { depth: 0, by: None },
            "interior depth {depth} has no recurrent state"
        );
    }
    assert_eq!(view.cap(&path, 6, 16), Cap { depth: 6, by: None });
}

#[test]
fn branch_point_becomes_checkpoint_and_longer_prefix_caps_back_to_it() {
    let view = WorkerGroups::new();
    view.set_inferred_state(true);
    let main: Vec<(SequenceHash, ContentHash)> = contents(6)
        .into_iter()
        .enumerate()
        .map(|(at, content)| (engine(at), content))
        .collect();
    view.main_stored(None, &main);

    let branch_contents = [ContentHash(500), ContentHash(501)];
    let branch_blocks = [
        (SequenceHash(2000), branch_contents[0]),
        (SequenceHash(2001), branch_contents[1]),
    ];
    view.main_stored(Some(engine(2)), &branch_blocks);

    let main_path = prefixes(6);
    assert_eq!(view.cap(&main_path, 2, 16).depth, 0);
    assert_eq!(view.cap(&main_path, 3, 16).depth, 3);
    assert_eq!(view.cap(&main_path, 5, 16).depth, 3);
    assert_eq!(view.cap(&main_path, 6, 16).depth, 6);

    let mut branch_all = contents(3);
    branch_all.extend_from_slice(&branch_contents);
    let branch_path = request_prefix_hashes(&branch_all);
    assert_eq!(view.cap(&branch_path, 4, 16).depth, 3);
    assert_eq!(view.cap(&branch_path, 5, 16).depth, 5);
}

#[test]
fn duplicate_stores_and_chunked_extensions_create_no_false_checkpoints() {
    let view = WorkerGroups::new();
    view.set_inferred_state(true);
    let all: Vec<(SequenceHash, ContentHash)> = contents(6)
        .into_iter()
        .enumerate()
        .map(|(at, content)| (engine(at), content))
        .collect();
    view.main_stored(None, &all[..3]);
    view.main_stored(None, &all[..3]);
    let path = prefixes(6);
    assert_eq!(view.cap(&path, 1, 16).depth, 0);
    assert_eq!(view.cap(&path, 2, 16).depth, 0);
    assert_eq!(view.cap(&path, 3, 16).depth, 3);

    view.main_stored(Some(engine(2)), &all[3..]);
    assert_eq!(view.cap(&path, 3, 16).depth, 0);
    assert_eq!(view.cap(&path, 6, 16).depth, 6);
}

#[test]
fn removal_reparent_clear_and_disable_preserve_inferred_invariants() {
    let view = WorkerGroups::new();
    view.set_inferred_state(true);
    let all: Vec<(SequenceHash, ContentHash)> = contents(4)
        .into_iter()
        .enumerate()
        .map(|(at, content)| (engine(at), content))
        .collect();
    view.main_stored(None, &all);
    view.main_stored(Some(engine(1)), &[(SequenceHash(2000), ContentHash(500))]);
    let path = prefixes(4);
    assert_eq!(view.cap(&path, 2, 16).depth, 2);

    view.main_removed(&[SequenceHash(2000)]);
    assert_eq!(view.cap(&path, 2, 16).depth, 0);

    // Middle removal followed by re-store and orphan removal must not underflow or corrupt counts.
    view.main_removed(&[engine(1)]);
    view.main_stored(Some(engine(0)), &[all[1]]);
    view.main_removed(&[engine(2), engine(3)]);
    assert_eq!(view.cap(&path, 2, 16).depth, 2);

    view.main_removed(&[engine(1), engine(0)]);
    {
        let inner = view.inner.read();
        let state = inner.inferred_state.as_ref().expect("inferred state");
        assert!(state.blocks.is_empty());
        assert!(state.checkpoints.is_empty());
    }

    // Clear resets blocks and checkpoints while keeping inferred state active.
    view.main_stored(None, &all);
    assert_eq!(view.cap(&path, 2, 16).depth, 0);
    view.clear();
    view.main_stored(None, &all[..2]);
    assert_eq!(view.cap(&path, 2, 16).depth, 2);

    // Restarted resets blocks and checkpoints while keeping inferred state active.
    view.restarted();
    view.main_stored(None, &all);
    assert_eq!(view.cap(&path, 2, 16).depth, 0);

    // Disabling inferred state lifts the cap so explicit groups alone apply.
    view.set_inferred_state(false);
    assert_eq!(view.cap(&path, 2, 16).depth, 2);

    // Late enable over existing blocks marks the view incomplete until clear.
    view.set_inferred_state(true);
    assert!(!view.is_complete());
    assert_eq!(view.cap(&path, 2, 16).depth, 2);
    view.clear();
    assert!(view.is_complete());
    view.main_stored(None, &all);
    assert_eq!(view.cap(&path, 2, 16).depth, 0);
}

#[test]
fn twin_hashes_at_same_prefix_refcount_checkpoints() {
    let view = WorkerGroups::new();
    view.set_inferred_state(true);
    let content = ContentHash(100);
    view.main_stored(None, &[(SequenceHash(1), content)]);
    view.main_stored(None, &[(SequenceHash(2), content)]);
    let path = request_prefix_hashes(&[content]);
    assert_eq!(view.cap(&path, 1, 16).depth, 1);

    view.main_removed(&[SequenceHash(1)]);
    assert_eq!(view.cap(&path, 1, 16).depth, 1);

    view.main_removed(&[SequenceHash(2)]);
    assert_eq!(view.cap(&path, 1, 16).depth, 0);
}

#[test]
fn restoring_evicted_middle_block_reattaches_surviving_child() {
    let view = WorkerGroups::new();
    view.set_inferred_state(true);
    let all: Vec<(SequenceHash, ContentHash)> = contents(3)
        .into_iter()
        .enumerate()
        .map(|(at, content)| (engine(at), content))
        .collect();
    let path = prefixes(3);
    view.main_stored(None, &all);
    assert_eq!(view.cap(&path, 2, 16).depth, 0);

    view.main_removed(&[engine(1)]);
    assert_eq!(view.cap(&path, 1, 16).depth, 1);

    view.main_stored(Some(engine(0)), &[all[1]]);
    assert_eq!(view.cap(&path, 2, 16).depth, 0);
    assert_eq!(view.cap(&path, 3, 16).depth, 3);

    view.main_removed(&[engine(2)]);
    assert_eq!(view.cap(&path, 2, 16).depth, 2);
}

#[test]
fn moving_existing_hash_to_another_prefix_does_not_carry_old_children() {
    let view = WorkerGroups::new();
    view.set_inferred_state(true);
    let (ha, hb, hc, hd) = (
        SequenceHash(10),
        SequenceHash(20),
        SequenceHash(30),
        SequenceHash(40),
    );
    let (ca, cb, cc, cd) = (
        ContentHash(1),
        ContentHash(2),
        ContentHash(3),
        ContentHash(4),
    );
    view.main_stored(None, &[(hb, cb), (hc, cc)]);
    view.main_stored(None, &[(ha, ca), (hb, cb), (hd, cd)]);

    let ab = request_prefix_hashes(&[ca, cb]);
    assert_eq!(view.cap(&ab, 2, 16).depth, 0);
    let abd = request_prefix_hashes(&[ca, cb, cd]);
    assert_eq!(view.cap(&abd, 3, 16).depth, 3);
}

#[test]
fn group_views_bounded_inferred_lookup_matches_per_worker_cap_and_cleans_on_remove() {
    let groups = GroupViews::new();
    let hashes: Vec<u64> = (1..=64u64).collect();
    let chain: Vec<(SequenceHash, ContentHash)> = hashes
        .iter()
        .enumerate()
        .map(|(i, &h)| (SequenceHash(1000 + i as u64), ContentHash(h)))
        .collect();
    let extra = (SequenceHash(9000), ContentHash(9999));

    // 64 inferred workers share 64 blocks, extending past the request except worker 7 (leaf at 64)
    // and worker 9 (branch at 32); worker 70 is plain (no view) with depth 40.
    for w in 0..64u32 {
        let v = groups.get_or_create(w);
        v.set_inferred_state(true);
        v.main_stored(None, &chain);
        if w != 7 {
            v.main_stored(Some(chain[63].0), &[extra]);
        }
        if w == 9 {
            v.main_stored(
                Some(chain[31].0),
                &[(SequenceHash(9001), ContentHash(8888))],
            );
        }
    }

    let mut prefixes = Vec::new();
    let mut kept: Vec<(u32, u32)> = (0..64u32).map(|w| (w, 64)).chain([(70, 40)]).collect();
    groups.cap_deepest(&hashes, 16, 1, &mut kept, &mut prefixes);
    assert!(kept.contains(&(7, 64)));
    assert!(
        !kept.contains(&(9, 32)),
        "early exit at cap=1 stops above depth 32"
    );

    // With cap=2, worker 7 (64) and plain worker 70 (40) satisfy cap=2 above depth 32.
    let mut kept2: Vec<(u32, u32)> = (0..64u32).map(|w| (w, 64)).chain([(70, 40)]).collect();
    groups.cap_deepest(&hashes, 16, 2, &mut kept2, &mut prefixes);
    assert!(kept2.contains(&(7, 64)) && kept2.contains(&(70, 40)));
    assert!(!kept2.contains(&(9, 32)));

    // Removing worker 7 drops its checkpoint from the shared index; reusing id 7 without a leaf
    // at 64 does not inherit stale checkpoints, so cap=2 now reaches worker 9 (32).
    groups.remove(7);
    {
        let idx = groups.inferred.get().expect("inferred index").read();
        assert!(!idx.active.contains(7));
        assert!(!idx.holders.contains_key(&prefixes[63]));
    }
    let reused = groups.get_or_create(7);
    reused.set_inferred_state(true);
    reused.main_stored(None, &chain);
    reused.main_stored(Some(chain[63].0), &[extra]);
    let mut kept3: Vec<(u32, u32)> = (0..64u32).map(|w| (w, 64)).chain([(70, 40)]).collect();
    groups.cap_deepest(&hashes, 16, 2, &mut kept3, &mut prefixes);
    assert!(!kept3.iter().any(|&(w, _)| w == 7));
    assert!(kept3.contains(&(70, 40)) && kept3.contains(&(9, 32)));
}

#[test]
fn disconnected_checkpoint_on_evicted_rank_is_unpublished_until_restored() {
    let view = WorkerGroups::new();
    view.set_inferred_state(true);
    let all: Vec<(SequenceHash, ContentHash)> = contents(4)
        .into_iter()
        .enumerate()
        .map(|(at, content)| (engine(at), content))
        .collect();
    let path = prefixes(4);

    // Rank 0 stores ABCD; rank 1 stores ABC.
    view.main_stored_for_rank(0, 0, None, &all, false);
    view.main_stored_for_rank(1, 0, None, &all[..3], false);
    assert_eq!(view.cap(&path, 3, 16).depth, 3);

    // Evict B on rank 1: rank 1's orphaned C must not stay published for rank 0's raw ABC overlap.
    view.main_removed_for_rank(1, 0, &[], &[engine(1)]);
    assert_eq!(view.cap(&path, 3, 16).depth, 1);

    // Restoring B on rank 1 reattaches C (no false leaf at B) and republishes C.
    view.main_stored_for_rank(1, 0, Some(engine(0)), &[all[1]], false);
    assert_eq!(view.cap(&path, 2, 16).depth, 0);
    assert_eq!(view.cap(&path, 3, 16).depth, 3);
}

#[test]
fn moving_hash_to_another_prefix_preserves_copy_counts() {
    let view = WorkerGroups::new();
    view.set_inferred_state(true);
    let (ha, hb) = (SequenceHash(10), SequenceHash(20));
    let (ca, cb) = (ContentHash(1), ContentHash(2));
    view.main_stored(None, &[(hb, cb)]);
    view.main_stored(None, &[(ha, ca), (hb, cb)]);

    let ab = request_prefix_hashes(&[ca, cb]);
    assert_eq!(view.cap(&ab, 2, 16).depth, 2);

    // One removal leaves the moved second copy alive; A must not become a leaf yet.
    view.main_removed(&[hb]);
    assert_eq!(view.cap(&ab, 2, 16).depth, 2);
    assert_eq!(view.cap(&ab, 1, 16).depth, 0);

    view.main_removed(&[hb]);
    assert_eq!(view.cap(&ab, 1, 16).depth, 1);
}

#[test]
fn duplicate_store_and_redundant_removal_skip_shared_write_lock() {
    use std::{sync::mpsc, time::Duration};

    let groups = GroupViews::new();
    let view = groups.get_or_create(1);
    view.set_inferred_state(true);
    let chain: Vec<(SequenceHash, ContentHash)> = contents(4)
        .into_iter()
        .enumerate()
        .map(|(at, content)| (engine(at), content))
        .collect();
    view.main_stored(None, &chain);

    let shared = Arc::clone(groups.inferred.get().expect("inferred index"));
    let guard = shared.read();
    let (tx, rx) = mpsc::channel();
    let dup_view = Arc::clone(&view);
    let dup_chain = chain.clone();
    let handle = std::thread::spawn(move || {
        dup_view.main_stored(None, &dup_chain);
        dup_view.main_removed(&[dup_chain[3].0]);
        let _ = tx.send(());
    });
    let completed = rx.recv_timeout(Duration::from_millis(250)).is_ok();
    drop(guard);
    handle.join().expect("worker thread");
    assert!(
        completed,
        "duplicate store and no-flip removal must not block on InferredIndex write lock"
    );
}

#[test]
fn mixed_fleet_keeps_shared_lookup_for_inferred_holders() {
    let groups = GroupViews::new();
    let hashes: Vec<u64> = (1..=8u64).collect();
    let chain: Vec<(SequenceHash, ContentHash)> = hashes
        .iter()
        .enumerate()
        .map(|(i, &h)| (SequenceHash(100 + i as u64), ContentHash(h)))
        .collect();
    let v0 = groups.get_or_create(0);
    v0.set_inferred_state(true);
    v0.main_stored(None, &chain);
    v0.main_stored(Some(chain[4].0), &[(SequenceHash(900), ContentHash(900))]);
    v0.main_stored(Some(chain[7].0), &[(SequenceHash(901), ContentHash(901))]);

    // Explicit worker 80 holds an explicit State group only at depth 2.
    let v80 = groups.get_or_create(80);
    v80.learn(1, Some(GroupKind::State), 16);
    v80.main_stored(None, &chain);
    v80.group_stored(1, &[chain[1].0]);

    // Holding v0.inner.write() proves cap_deepest uses the shared index (never v0.cap()) both when
    // explicit worker 80 is absent from candidates and when worker 80 is also a candidate.
    let _hold_v0 = v0.inner.write();
    let mut prefixes = Vec::new();
    let mut kept = vec![(0u32, 8u32)];
    groups.cap_deepest(&hashes, 16, 1, &mut kept, &mut prefixes);
    assert_eq!(kept, vec![(0, 5)]);

    // Explicit candidate (raw 8 -> capped 2) must not suppress inferred candidate (cp 5) at cap=1.
    let mut mixed = vec![(80u32, 8u32), (0u32, 8u32)];
    groups.cap_deepest(&hashes, 16, 1, &mut mixed, &mut prefixes);
    assert!(mixed.contains(&(0, 5)) && mixed.contains(&(80, 2)));
}

#[test]
fn single_eligible_worker_intersects_bitsets_and_handles_high_worker_ids() {
    let groups = GroupViews::new();
    let hashes: Vec<u64> = (1..=16u64).collect();
    let chain: Vec<(SequenceHash, ContentHash)> = hashes
        .iter()
        .enumerate()
        .map(|(i, &h)| (SequenceHash(1000 + i as u64), ContentHash(h)))
        .collect();
    let extra = (SequenceHash(9000), ContentHash(9999));

    // 128 excluded workers branch at every prefix; eligible worker 1500 has its leaf past the query.
    for w in 0..128u32 {
        let v = groups.get_or_create(w);
        v.set_inferred_state(true);
        v.main_stored(None, &chain);
        for (i, &(h, _)) in chain.iter().enumerate() {
            v.main_stored(
                Some(h),
                &[(
                    SequenceHash(20_000 + u64::from(w) * 32 + i as u64),
                    ContentHash(30_000 + i as u64),
                )],
            );
        }
    }
    let v_hi = groups.get_or_create(1500);
    v_hi.set_inferred_state(true);
    v_hi.main_stored(None, &chain);
    v_hi.main_stored(Some(chain[15].0), &[extra]);

    let v_hit = groups.get_or_create(1501);
    v_hit.set_inferred_state(true);
    v_hit.main_stored(None, &chain[..10]);

    let mut prefixes = Vec::new();
    let mut only_hi = vec![(1500u32, 16u32)];
    groups.cap_deepest(&hashes, 16, 1, &mut only_hi, &mut prefixes);
    assert!(only_hi.is_empty());

    let mut both_hi = vec![(1500u32, 16u32), (1501u32, 10u32)];
    groups.cap_deepest(&hashes, 16, 1, &mut both_hi, &mut prefixes);
    assert_eq!(both_hi, vec![(1501, 10)]);

    // Scratch retains bitset capacity for high worker IDs across repeated calls.
    let cap_before = SWEEP_SCRATCH.with(|c| {
        let s = c.take();
        let cap = s.live.capacity();
        c.set(s);
        cap
    });
    assert!(cap_before > 1500 / 64);
    let mut again = vec![(1500u32, 16u32)];
    groups.cap_deepest(&hashes, 16, 1, &mut again, &mut prefixes);
    let cap_after = SWEEP_SCRATCH.with(|c| {
        let s = c.take();
        let cap = s.live.capacity();
        c.set(s);
        cap
    });
    assert_eq!(cap_before, cap_after);
}
