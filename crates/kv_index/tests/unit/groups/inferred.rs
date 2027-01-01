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
    assert!(groups.cap_inferred_deepest(&hashes, 1, &mut kept, &mut prefixes));
    assert!(kept.contains(&(7, 64)));
    assert!(
        !kept.contains(&(9, 32)),
        "early exit at cap=1 stops above depth 32"
    );

    // With cap=2, worker 7 (64) and plain worker 70 (40) satisfy cap=2 above depth 32.
    let mut kept2: Vec<(u32, u32)> = (0..64u32).map(|w| (w, 64)).chain([(70, 40)]).collect();
    assert!(groups.cap_inferred_deepest(&hashes, 2, &mut kept2, &mut prefixes));
    assert!(kept2.contains(&(7, 64)) && kept2.contains(&(70, 40)));
    assert!(!kept2.contains(&(9, 32)));

    // Removing worker 7 drops its checkpoint from the shared index; reusing id 7 without a leaf
    // at 64 does not inherit stale checkpoints, so cap=2 now reaches worker 9 (32).
    groups.remove(7);
    {
        let idx = groups.inferred.get().expect("inferred index").read();
        assert!(!idx.active.contains(&7));
        assert!(!idx.holders.contains_key(&prefixes[63]));
    }
    let reused = groups.get_or_create(7);
    reused.set_inferred_state(true);
    reused.main_stored(None, &chain);
    reused.main_stored(Some(chain[63].0), &[extra]);
    let mut kept3: Vec<(u32, u32)> = (0..64u32).map(|w| (w, 64)).chain([(70, 40)]).collect();
    assert!(groups.cap_inferred_deepest(&hashes, 2, &mut kept3, &mut prefixes));
    assert!(!kept3.iter().any(|&(w, _)| w == 7));
    assert!(kept3.contains(&(70, 40)) && kept3.contains(&(9, 32)));

    // Any worker with an explicit group falls back to per-worker cap.
    groups
        .get_or_create(80)
        .learn(1, Some(GroupKind::State), 16);
    assert!(!groups.cap_inferred_deepest(&hashes, 1, &mut kept3, &mut prefixes));
    groups.remove(80);
    assert!(groups.cap_inferred_deepest(&hashes, 1, &mut kept3, &mut prefixes));
}
