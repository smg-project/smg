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
    let ab_d = request_prefix_hashes(&[ca, cb, cd]);
    assert_eq!(view.cap(&ab_d, 3, 16).depth, 3);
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

    let prefixes =
        request_prefix_hashes(&hashes.iter().copied().map(ContentHash).collect::<Vec<_>>());
    let mut kept: Vec<(u32, u32)> = (0..64u32).map(|w| (w, 64)).chain([(70, 40)]).collect();
    groups.cap_deepest(&hashes, 16, 1, &mut |_| 0, &mut kept);
    assert_eq!(kept, vec![(7, 64)]);

    // With cap=2, worker 7 (64) and plain worker 70 (40) satisfy cap=2 above depth 32.
    let mut kept2: Vec<(u32, u32)> = (0..64u32).map(|w| (w, 64)).chain([(70, 40)]).collect();
    groups.cap_deepest(&hashes, 16, 2, &mut |_| 0, &mut kept2);
    assert_eq!(kept2, vec![(7, 64), (70, 40)]);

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
    groups.cap_deepest(&hashes, 16, 2, &mut |_| 0, &mut kept3);
    assert_eq!(kept3, vec![(70, 40), (9, 32)]);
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
    let mut kept = vec![(0u32, 8u32)];
    groups.cap_deepest(&hashes, 16, 1, &mut |_| 0, &mut kept);
    assert_eq!(kept, vec![(0, 5)]);

    // Explicit candidate (raw 8 -> capped 2) must not suppress inferred candidate (cp 5) at cap=1.
    let mut mixed = vec![(80u32, 8u32), (0u32, 8u32)];
    groups.cap_deepest(&hashes, 16, 1, &mut |_| 0, &mut mixed);
    assert_eq!(mixed, vec![(0, 5)]);

    let mut mixed2 = vec![(80u32, 8u32), (0u32, 8u32)];
    groups.cap_deepest(&hashes, 16, 2, &mut |_| 0, &mut mixed2);
    assert_eq!(mixed2, vec![(0, 5), (80, 2)]);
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

    let mut only_hi = vec![(1500u32, 16u32)];
    groups.cap_deepest(&hashes, 16, 1, &mut |_| 0, &mut only_hi);
    assert!(only_hi.is_empty());

    let mut both_hi = vec![(1500u32, 16u32), (1501u32, 10u32)];
    groups.cap_deepest(&hashes, 16, 1, &mut |_| 0, &mut both_hi);
    assert_eq!(both_hi, vec![(1501, 10)]);

    // Scratch retains bitset capacity for high worker IDs across repeated calls.
    let cap_before = SWEEP_SCRATCH.with(|c| {
        let s = c.take();
        let cap = s.live.words.capacity();
        c.set(s);
        cap
    });
    assert!(cap_before > 1500 / 64);
    let mut again = vec![(1500u32, 16u32)];
    groups.cap_deepest(&hashes, 16, 1, &mut |_| 0, &mut again);
    let cap_after = SWEEP_SCRATCH.with(|c| {
        let s = c.take();
        let cap = s.live.words.capacity();
        c.set(s);
        cap
    });
    assert_eq!(cap_before, cap_after);
}

#[test]
fn cutoff_tie_at_cap_one_materializes_only_sampled_winner() {
    use crate::{ChainBlockMap, StoredBlock};

    let chain = ChainIndex::with_max_workers(512);
    let groups = GroupViews::new();
    let hashes: Vec<u64> = (1..=8u64).collect();
    let stored: Vec<StoredBlock> = hashes
        .iter()
        .enumerate()
        .map(|(i, &h)| StoredBlock {
            seq_hash: SequenceHash(500 + i as u64),
            content_hash: ContentHash(h),
        })
        .collect();
    let named: Vec<(SequenceHash, ContentHash)> = stored
        .iter()
        .map(|b| (b.seq_hash, b.content_hash))
        .collect();

    let mut within = [0u64; 4];
    for i in 0..256u32 {
        let w = chain.intern_worker(&format!("w-{i}")).expect("intern");
        let mut map = ChainBlockMap::new();
        chain
            .apply_stored(w, &stored, None, &mut map)
            .expect("store");
        let v = groups.get_or_create(w);
        v.set_inferred_state(true);
        v.main_stored(None, &named);
        within[w as usize / 64] |= 1u64 << (w & 63);
    }

    let mut kept = Vec::new();
    let mut draws = Vec::new();
    groups.deepest_into(
        &chain,
        &hashes,
        16,
        &within,
        1,
        &mut |n| {
            draws.push(n);
            137
        },
        &mut kept,
    );
    assert_eq!(kept.len(), 1);
    assert_eq!(kept[0].1, 8);
    assert_eq!(draws, vec![256]);

    let first_winner = kept[0].0;
    let mut kept_other = Vec::new();
    groups.deepest_into(&chain, &hashes, 16, &within, 1, &mut |_| 0, &mut kept_other);
    assert_eq!(kept_other.len(), 1);
    assert_ne!(kept_other[0].0, first_winner);

    let mut draws3 = Vec::new();
    let mut kept3 = Vec::new();
    groups.deepest_into(
        &chain,
        &hashes,
        16,
        &within,
        3,
        &mut |n| {
            draws3.push(n);
            n / 2
        },
        &mut kept3,
    );
    assert_eq!(draws3, vec![256, 255, 254]);
    assert_eq!(kept3.len(), 3);
    assert!(kept3.iter().all(|&(_, d)| d == 8));
    assert_ne!(kept3[0].0, kept3[1].0);
    assert_ne!(kept3[1].0, kept3[2].0);
    assert_ne!(kept3[0].0, kept3[2].0);

    // Partial-run depths on ChainIndex (non-uniform lengths) match per-worker cap rules.
    let mut partial_within = [0u64; 5];
    let w_short = chain.intern_worker("short").expect("short");
    let mut short_map = ChainBlockMap::new();
    chain
        .apply_stored(w_short, &stored[..3], None, &mut short_map)
        .expect("short store");
    let v_short = groups.get_or_create(w_short);
    v_short.set_inferred_state(true);
    v_short.main_stored(None, &named[..3]);

    let w_deep_ext = chain.intern_worker("deep-ext").expect("deep-ext");
    let mut ext_map = ChainBlockMap::new();
    let mut ext_blocks = stored.clone();
    ext_blocks.push(StoredBlock {
        seq_hash: SequenceHash(999),
        content_hash: ContentHash(999),
    });
    chain
        .apply_stored(w_deep_ext, &ext_blocks, None, &mut ext_map)
        .expect("ext store");
    let v_ext = groups.get_or_create(w_deep_ext);
    v_ext.set_inferred_state(true);
    v_ext.main_stored(
        None,
        &ext_blocks
            .iter()
            .map(|b| (b.seq_hash, b.content_hash))
            .collect::<Vec<_>>(),
    );

    for w in [w_short, w_deep_ext] {
        partial_within[w as usize / 64] |= 1u64 << (w & 63);
    }
    let mut partial_kept = Vec::new();
    groups.deepest_into(
        &chain,
        &hashes,
        16,
        &partial_within,
        1,
        &mut |_| 0,
        &mut partial_kept,
    );
    assert_eq!(partial_kept, vec![(w_short, 3)]);
}

#[test]
fn wide_branch_reverse_eviction_stays_linear() {
    let view = WorkerGroups::new();
    view.set_inferred_state(true);
    let root = (SequenceHash(1), ContentHash(1));
    view.main_stored(None, &[root]);
    const FANOUT: u64 = 15_000;
    for i in 0..FANOUT {
        let h = SequenceHash(10 + i);
        let c = ContentHash(10 + i);
        view.main_stored(Some(root.0), &[(h, c)]);
    }
    // Remove a middle child, a front child, then all remaining in reverse order and verify slots.
    view.main_removed(&[SequenceHash(10 + FANOUT / 2), SequenceHash(10)]);
    {
        let inner = view.inner.read();
        let state = inner.inferred_state.as_ref().expect("inferred state");
        let kids = state
            .children
            .get(&(0, root.0, SequenceHash(1)))
            .expect("children");
        assert_eq!(kids.len(), (FANOUT - 2) as usize);
        for (idx, &ch) in kids.iter().enumerate() {
            let block = state.blocks.get(&(0, ch)).expect("child block");
            assert_eq!(block.parent_slot as usize, idx);
        }
    }
    let started = std::time::Instant::now();
    for i in (1..FANOUT).rev() {
        if i == FANOUT / 2 {
            continue;
        }
        view.main_removed(&[SequenceHash(10 + i)]);
    }
    let elapsed = started.elapsed();
    assert!(
        elapsed.as_millis() < 200,
        "reverse-order wide-branch eviction took {elapsed:?} for {FANOUT} children"
    );
    assert_eq!(view.cap(&[SequenceHash(1)], 1, 16).depth, 1);
}

#[test]
fn pending_copy_credit_cancelled_by_removal_before_placement() {
    let view = WorkerGroups::new();
    view.set_inferred_state(true);
    let all: Vec<(SequenceHash, ContentHash)> = contents(3)
        .into_iter()
        .enumerate()
        .map(|(at, content)| (engine(at), content))
        .collect();
    let path = prefixes(3);

    // Credit host C on rank 1 before placement, then remove host C before placement.
    view.main_copies_for_rank(1, 1, &[engine(2)]);
    view.main_removed_for_rank(1, 1, &[], &[engine(2)]);
    {
        let inner = view.inner.read();
        let state = inner.inferred_state.as_ref().expect("inferred state");
        assert!(state.pending_copies.is_empty());
    }

    // Storing device ABC and removing device C must now retire C cleanly.
    view.main_stored_for_rank(1, 0, None, &all, false);
    view.main_removed_for_rank(1, 0, &[], &[engine(2)]);
    assert_eq!(view.cap(&path, 3, 16).depth, 2);
}
