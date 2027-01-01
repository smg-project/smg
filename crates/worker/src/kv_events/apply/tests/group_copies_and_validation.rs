use super::*;

fn with_tier(mut event: KvCacheEvent, tier: KvCacheTier) -> KvCacheEvent {
    match &mut event.data {
        Some(kv_cache_event::Data::Stored(s)) => s.tier = Some(tier as i32),
        Some(kv_cache_event::Data::Removed(r)) => r.tier = Some(tier as i32),
        _ => {}
    }
    event
}

fn with_cache_level(mut event: KvCacheEvent, level: i32) -> KvCacheEvent {
    match &mut event.data {
        Some(kv_cache_event::Data::Stored(s)) => {
            s.tier = None;
            for b in &mut s.blocks {
                b.cache_level = Some(level);
            }
        }
        Some(kv_cache_event::Data::Removed(r)) => {
            r.tier = None;
            r.cache_level = Some(level);
        }
        _ => {}
    }
    event
}

fn with_width(mut event: KvCacheEvent, width: i32) -> KvCacheEvent {
    if let Some(kv_cache_event::Data::Stored(s)) = &mut event.data {
        for b in &mut s.blocks {
            b.block_size = width;
        }
    }
    event
}

fn with_owner(mut event: KvCacheEvent, owner: &str) -> KvCacheEvent {
    match &mut event.data {
        Some(kv_cache_event::Data::Stored(s)) => s.ownership = Some(owner.to_string()),
        Some(kv_cache_event::Data::Removed(r)) => r.ownership = Some(owner.to_string()),
        Some(kv_cache_event::Data::Cleared(c)) => c.ownership = Some(owner.to_string()),
        None => {}
    }
    event
}

fn empty_main(group: Option<u32>) -> KvCacheEvent {
    store_event(KvBlocksStored {
        blocks: Vec::new(),
        group_idx: group,
        kv_cache_spec_kind: Some("full_attention".to_string()),
        ..Default::default()
    })
}

fn nameless_store(hash: i64, tokens: &[u32]) -> KvCacheEvent {
    store_event(stored_event(hash, tokens))
}

#[test]
fn unmatched_tier_group_removal_preserves_other_tier_membership() {
    let idx = KvIndex::chain();
    let w = idx.intern_worker("http://w:8000").unwrap();
    let mut wb = WorkerIndexState::default();
    let mut second = stored_event(2, &SECOND);
    second.parent_block_hash = Some(1);
    second.group_idx = Some(0);
    second.kv_cache_spec_kind = Some("full_attention".to_string());
    apply_events(
        &[
            main_store_in(0, 1, &TOKENS),
            store_event(second),
            group_store(1, Some("mamba"), None, &[1, 2]),
        ],
        w,
        &idx,
        &mut wb,
    );
    let view = wb.groups.clone().expect("view");
    let mut chain = TOKENS.to_vec();
    chain.extend_from_slice(&SECOND);
    let prefixes = request_prefix_hashes(&compute_request_content_hashes(&chain, 4));
    assert_eq!(view.cap(&prefixes, 2, 4).depth, 2);

    // Unmatched Host removal must leave Device-only Mamba memberships intact.
    apply_events(
        &[with_tier(removal_in(1, 2), KvCacheTier::Host)],
        w,
        &idx,
        &mut wb,
    );
    assert_eq!(wb.counters.group_removals, 1);
    assert_eq!(view.cap(&prefixes, 2, 4).depth, 2);

    // Matching Device removal drops block 2 while block 1 stays.
    apply_events(&[removal_in(1, 2)], w, &idx, &mut wb);
    assert_eq!(view.cap(&prefixes, 2, 4).depth, 1);

    // Host-only copy ignores Device removal, then Host removal clears it.
    apply_events(
        &[with_tier(
            group_store(1, Some("mamba"), None, &[2]),
            KvCacheTier::Host,
        )],
        w,
        &idx,
        &mut wb,
    );
    assert_eq!(view.cap(&prefixes, 2, 4).depth, 2);
    apply_events(&[removal_in(1, 2)], w, &idx, &mut wb);
    assert_eq!(view.cap(&prefixes, 2, 4).depth, 2);
    apply_events(
        &[with_tier(removal_in(1, 2), KvCacheTier::Host)],
        w,
        &idx,
        &mut wb,
    );
    assert_eq!(view.cap(&prefixes, 2, 4).depth, 1);

    // Device + Host copies: two Host removals leave the Device copy alive.
    apply_events(
        &[
            group_store(1, Some("mamba"), None, &[2]),
            with_tier(group_store(1, Some("mamba"), None, &[2]), KvCacheTier::Host),
        ],
        w,
        &idx,
        &mut wb,
    );
    apply_events(
        &[
            with_tier(removal_in(1, 2), KvCacheTier::Host),
            with_tier(removal_in(1, 2), KvCacheTier::Host),
        ],
        w,
        &idx,
        &mut wb,
    );
    assert_eq!(view.cap(&prefixes, 2, 4).depth, 2);
    apply_events(&[removal_in(1, 2)], w, &idx, &mut wb);
    assert_eq!(view.cap(&prefixes, 2, 4).depth, 1);

    // COPIES_CAP (8) bounds duplicate Device group copies; 8 removals clear, 7 keep.
    for _ in 0..10 {
        apply_events(
            &[group_store(1, Some("mamba"), None, &[2])],
            w,
            &idx,
            &mut wb,
        );
    }
    for _ in 0..7 {
        apply_events(&[removal_in(1, 2)], w, &idx, &mut wb);
    }
    assert_eq!(view.cap(&prefixes, 2, 4).depth, 2);
    apply_events(&[removal_in(1, 2)], w, &idx, &mut wb);
    assert_eq!(view.cap(&prefixes, 2, 4).depth, 1);

    // Clear resets group_copies cleanly.
    apply_cleared(w, &idx, &mut wb);
    assert_eq!(view.retained_blocks(), 0);
    apply_events(
        &[
            main_store_in(0, 1, &TOKENS),
            group_store(1, Some("mamba"), None, &[1]),
            with_tier(removal_in(1, 1), KvCacheTier::Host),
        ],
        w,
        &idx,
        &mut wb,
    );
    assert_eq!(view.retained_blocks(), 1);
}

#[test]
fn main_group_shown_and_cap_restart_preserve_group_copy_tiers() {
    // Window-only restart migrates Device and Host signal tiers into group_copies.
    let idx = KvIndex::chain();
    let w = idx.intern_worker("http://w:8000").unwrap();
    let mut wb = WorkerIndexState::default();
    apply_events(
        &[
            window_only_store(1, 1, None, &TOKENS),
            with_tier(window_only_store(1, 2, None, &SECOND), KvCacheTier::Host),
        ],
        w,
        &idx,
        &mut wb,
    );
    apply_events(&[main_store_in(0, 10, &THIRD)], w, &idx, &mut wb);
    let view = wb.groups.clone().expect("view");
    assert_eq!(view.pending_blocks(), 2);

    // Unmatched tier removals must leave both migrated pending blocks intact.
    apply_events(
        &[
            with_tier(removal_in(1, 1), KvCacheTier::Host),
            removal_in(1, 2),
        ],
        w,
        &idx,
        &mut wb,
    );
    assert_eq!(view.pending_blocks(), 2);

    // Matching tier removals clear both.
    apply_events(
        &[
            removal_in(1, 1),
            with_tier(removal_in(1, 2), KvCacheTier::Host),
        ],
        w,
        &idx,
        &mut wb,
    );
    assert_eq!(view.pending_blocks(), 0);

    // Cap-emptied restart keeps multi-tier and multi-copy group_copies exact without premature eviction.
    let cap_idx = EmptyingCapIndex {
        inner: KvIndex::chain(),
        empty_next: std::cell::Cell::new(false),
    };
    let cap_w = cap_idx.inner.intern_worker("http://cap:8000").unwrap();
    let mut cap_wb = WorkerIndexState::default();
    let root = main_store_in(0, 1, &TOKENS);
    apply_events(
        &[
            root.clone(),
            group_store(1, Some("mamba"), None, &[1]),
            with_tier(group_store(1, Some("mamba"), None, &[1]), KvCacheTier::Host),
        ],
        cap_w,
        &cap_idx,
        &mut cap_wb,
    );
    cap_idx.empty_next.set(true);
    apply_events(
        &[with_tier(root, KvCacheTier::Host)],
        cap_w,
        &cap_idx,
        &mut cap_wb,
    );
    let cap_view = cap_wb.groups.clone().expect("view");
    assert_eq!(cap_view.pending_blocks(), 1);
    apply_events(
        &[with_tier(removal_in(1, 1), KvCacheTier::Host)],
        cap_w,
        &cap_idx,
        &mut cap_wb,
    );
    assert_eq!(
        cap_view.pending_blocks(),
        1,
        "Device copy survives Host removal"
    );
    apply_events(&[removal_in(1, 1)], cap_w, &cap_idx, &mut cap_wb);
    assert_eq!(cap_view.pending_blocks(), 0);
    assert!(cap_wb.group_copies.is_empty());

    // Same block held on both Device and Host across main_group_shown keeps both tiers alive,
    // and merges with a prior tokenless group store on the same signal group.
    let idx_m = KvIndex::chain();
    let w_m = idx_m.intern_worker("http://wm:8000").unwrap();
    let mut wb_m = WorkerIndexState::default();
    apply_events(
        &[
            group_store(1, Some("mamba"), None, &[1]),
            window_only_store(1, 1, None, &TOKENS),
            with_tier(window_only_store(1, 1, None, &TOKENS), KvCacheTier::Host),
        ],
        w_m,
        &idx_m,
        &mut wb_m,
    );
    apply_events(&[main_store_in(0, 10, &THIRD)], w_m, &idx_m, &mut wb_m);
    let view_m = wb_m.groups.clone().expect("view");
    assert_eq!(view_m.pending_blocks(), 1);
    apply_events(
        &[
            with_tier(removal_in(1, 1), KvCacheTier::Host),
            removal_in(1, 1),
        ],
        w_m,
        &idx_m,
        &mut wb_m,
    );
    assert_eq!(view_m.pending_blocks(), 1, "merged Device copy still alive");
    apply_events(&[removal_in(1, 1)], w_m, &idx_m, &mut wb_m);
    assert_eq!(view_m.pending_blocks(), 0);
    assert!(wb_m.group_copies.is_empty());

    // Two signal groups or an out-of-mask signal group (> 15) must not populate group_copies.
    for setup in [
        vec![
            window_only_store(1, 1, None, &TOKENS),
            window_only_store(2, 2, None, &SECOND),
        ],
        vec![window_only_store(17, 1, None, &TOKENS)],
    ] {
        let idx2 = KvIndex::chain();
        let w2 = idx2.intern_worker("http://w2:8000").unwrap();
        let mut wb2 = WorkerIndexState::default();
        apply_events(&setup, w2, &idx2, &mut wb2);
        apply_events(&[main_store_in(0, 10, &THIRD)], w2, &idx2, &mut wb2);
        assert!(wb2.group_copies.is_empty());
        assert_eq!(wb2.counters.group_view_late, 1);
    }

    // Typed non-main store ahead of its main store defers so group_unplaced stays 0.
    let idx3 = KvIndex::chain();
    let w3 = idx3.intern_worker("http://w3:8000").unwrap();
    let mut wb3 = WorkerIndexState::default();
    apply_events(
        &[
            group_store(1, Some("mamba"), None, &[1]),
            main_store_in(0, 1, &TOKENS),
        ],
        w3,
        &idx3,
        &mut wb3,
    );
    assert_eq!(wb3.counters.group_unplaced, 0);
    assert_eq!(wb3.counters.group_blocks, 1);
}

#[test]
fn disk_tier_main_store_propagates_learned_main_kind_on_next_tracked_store() {
    let prefixes = request_prefix_hashes(&compute_request_content_hashes(&SECOND, 4));
    let seed = |idx: &KvIndex| {
        let w = idx.intern_worker("http://w:8000").unwrap();
        let mut wb = WorkerIndexState::default();
        apply_events(
            &[
                with_width(main_store_in(0, 1, &TOKENS), 4),
                with_width(main_store_in(0, 2, &SECOND), 4),
                group_store(1, Some("mamba"), None, &[1]),
            ],
            w,
            idx,
            &mut wb,
        );
        (w, wb)
    };

    // Cross-batch and same-batch: Disk main store (both explicit tier and cache_level=2)
    // keeps disk block unindexed + State rule intact, then next Device kindless store promotes.
    for same_batch in [false, true] {
        for use_level in [false, true] {
            let idx = KvIndex::chain();
            let (w, mut wb) = seed(&idx);
            let view = wb.groups.clone().expect("view");
            assert_eq!(view.cap(&prefixes, 1, 4).depth, 0);

            let disk = if use_level {
                with_cache_level(with_width(main_store_in(1, 3, &THIRD), 4), 2)
            } else {
                with_tier(
                    with_width(main_store_in(1, 3, &THIRD), 4),
                    KvCacheTier::Disk,
                )
            };
            let device = with_width(kindless_store(1, 3, &THIRD), 4);
            if same_batch {
                apply_events(&[disk, device], w, &idx, &mut wb);
            } else {
                apply_events(&[disk], w, &idx, &mut wb);
                assert!(!wb.blocks.contains_key(SequenceHash(3)));
                assert!(wb.shown.knows_group(1));
                assert_eq!(wb.counters.untracked_tier, 1);
                assert_eq!(view.cap(&prefixes, 1, 4).depth, 0);
                // Removal before tracked store removes from Group(1) without clearing pending_main.
                apply_events(&[removal_in(1, 1)], w, &idx, &mut wb);
                assert_eq!(view.retained_blocks(), 0);
                apply_events(&[device], w, &idx, &mut wb);
            }
            assert!(
                wb.blocks.contains_key(SequenceHash(3)),
                "same_batch={same_batch} use_level={use_level}: device copy must be indexed"
            );
            assert!(!wb.shown.knows_group(1));
            assert_eq!(view.pending_blocks(), 0);
            assert_eq!(view.cap(&prefixes, 1, 4).depth, 1);
        }
    }

    // Sub-block rejection after Disk main preserves pending_main for the next valid width-4 store.
    let idx = KvIndex::chain();
    let (w, mut wb) = seed(&idx);
    apply_events(
        &[with_tier(
            with_width(main_store_in(1, 3, &THIRD), 4),
            KvCacheTier::Disk,
        )],
        w,
        &idx,
        &mut wb,
    );
    apply_events(
        &[with_width(kindless_store(1, 4, &THIRD), 2)],
        w,
        &idx,
        &mut wb,
    );
    assert!(!wb.blocks.contains_key(SequenceHash(4)));
    assert!(wb.shown.knows_group(1));
    apply_events(
        &[with_width(kindless_store(1, 5, &THIRD), 4)],
        w,
        &idx,
        &mut wb,
    );
    assert!(wb.blocks.contains_key(SequenceHash(5)));
    assert!(!wb.shown.knows_group(1));

    // Untracked local tiers (Disk, External, cache_level=2/3, Unspecified+level=2, unknown enum+level=2,
    // and sub-block Disk matching kv_wire's lack of block_of_record) all propagate pending_main.
    for (label, untracked) in [
        (
            "external",
            with_tier(
                with_width(main_store_in(1, 3, &THIRD), 4),
                KvCacheTier::External,
            ),
        ),
        (
            "cache_level_3",
            with_cache_level(with_width(main_store_in(1, 3, &THIRD), 4), 3),
        ),
        ("unspecified_level_2", {
            let mut ev = with_cache_level(with_width(main_store_in(1, 3, &THIRD), 4), 2);
            if let Some(kv_cache_event::Data::Stored(s)) = &mut ev.data {
                s.tier = Some(KvCacheTier::Unspecified as i32);
            }
            ev
        }),
        ("unknown_enum_level_2", {
            let mut ev = with_cache_level(with_width(main_store_in(1, 3, &THIRD), 4), 2);
            if let Some(kv_cache_event::Data::Stored(s)) = &mut ev.data {
                s.tier = Some(99);
            }
            ev
        }),
        (
            "sub_block_disk",
            with_tier(
                with_width(main_store_in(1, 3, &THIRD), 2),
                KvCacheTier::Disk,
            ),
        ),
    ] {
        let idx = KvIndex::chain();
        let (w, mut wb) = seed(&idx);
        apply_events(
            &[untracked, with_width(kindless_store(1, 3, &THIRD), 4)],
            w,
            &idx,
            &mut wb,
        );
        assert!(
            wb.blocks.contains_key(SequenceHash(3)),
            "{label}: must propagate main kind to follow-up device store"
        );
        assert!(!wb.shown.knows_group(1), "{label}: group 1 promoted");
    }

    // Tokenless Disk, foreign Disk, and Remote Disk do NOT set pending_main.
    for (label, bad_main) in [
        (
            "tokenless_disk",
            with_tier(
                group_store(1, Some("full_attention"), None, &[3]),
                KvCacheTier::Disk,
            ),
        ),
        (
            "foreign_disk",
            with_owner(
                with_tier(
                    with_width(main_store_in(1, 3, &THIRD), 4),
                    KvCacheTier::Disk,
                ),
                "kvcr",
            ),
        ),
        ("remote_disk", {
            let mut ev = with_tier(
                with_width(main_store_in(1, 3, &THIRD), 4),
                KvCacheTier::Disk,
            );
            if let Some(kv_cache_event::Data::Stored(s)) = &mut ev.data {
                s.locality = Some(KvCacheLocality::Remote as i32);
            }
            ev
        }),
    ] {
        let idx = KvIndex::chain();
        let (w, mut wb) = seed(&idx);
        apply_events(
            &[bad_main, with_width(kindless_store(1, 3, &THIRD), 4)],
            w,
            &idx,
            &mut wb,
        );
        assert!(
            !wb.blocks.contains_key(SequenceHash(3)),
            "{label}: must not propagate main kind"
        );
        assert!(wb.shown.knows_group(1), "{label}: group 1 stays non-main");
    }

    // Intervening non-main store clears pending_main (both same-batch and cross-batch).
    for same_batch in [false, true] {
        let idx = KvIndex::chain();
        let (w, mut wb) = seed(&idx);
        let disk = with_tier(
            with_width(main_store_in(1, 3, &THIRD), 4),
            KvCacheTier::Disk,
        );
        let mamba = group_store(1, Some("mamba"), None, &[4]);
        let kindless = with_width(kindless_store(1, 5, &THIRD), 4);
        if same_batch {
            apply_events(&[disk, mamba, kindless], w, &idx, &mut wb);
        } else {
            apply_events(&[disk], w, &idx, &mut wb);
            apply_events(&[mamba, kindless], w, &idx, &mut wb);
        }
        assert!(!wb.blocks.contains_key(SequenceHash(5)));
        assert!(wb.shown.knows_group(1));
    }

    // Foreign non-main store must NOT clear pending_main when deferred in apply_events.
    let idx_f = KvIndex::chain();
    let (w_f, mut wb_f) = seed(&idx_f);
    apply_events(
        &[with_tier(
            with_width(main_store_in(1, 3, &THIRD), 4),
            KvCacheTier::Disk,
        )],
        w_f,
        &idx_f,
        &mut wb_f,
    );
    apply_events(
        &[
            with_owner(group_store(1, Some("mamba"), None, &[4]), "kvcr"),
            with_width(kindless_store(1, 5, &THIRD), 4),
        ],
        w_f,
        &idx_f,
        &mut wb_f,
    );
    assert!(wb_f.blocks.contains_key(SequenceHash(5)));
    assert!(!wb_f.shown.knows_group(1));

    // Window-only worker: Disk main alone stays window-only; follow-up kindless restarts cleanly,
    // while an intervening typed non-main store (including rejected Disk window_only) clears prime.
    for same_batch in [false, true] {
        let idx = KvIndex::chain();
        let w = idx.intern_worker("http://w:8000").unwrap();
        let mut wb = WorkerIndexState::default();
        apply_events(
            &[with_width(window_only_store(1, 1, None, &TOKENS), 4)],
            w,
            &idx,
            &mut wb,
        );
        let disk = with_tier(
            with_width(main_store_in(0, 2, &SECOND), 4),
            KvCacheTier::Disk,
        );
        let device = with_width(kindless_store(0, 3, &THIRD), 4);
        if same_batch {
            apply_events(&[disk, device], w, &idx, &mut wb);
        } else {
            apply_events(&[disk], w, &idx, &mut wb);
            assert!(!wb.shown.main_shown);
            assert_eq!(wb.counters.main_signal_dropped, 0);
            assert!(wb.blocks.contains_key(SequenceHash(1)));
            apply_events(&[device], w, &idx, &mut wb);
        }
        assert!(wb.shown.main_shown);
        assert_eq!(wb.counters.main_signal_dropped, 1);
        assert!(wb.blocks.contains_key(SequenceHash(3)));
    }

    let idx = KvIndex::chain();
    let w = idx.intern_worker("http://w:8000").unwrap();
    let mut wb = WorkerIndexState::default();
    apply_events(
        &[with_width(window_only_store(1, 1, None, &TOKENS), 4)],
        w,
        &idx,
        &mut wb,
    );
    apply_events(
        &[with_tier(
            with_width(main_store_in(1, 2, &SECOND), 4),
            KvCacheTier::Disk,
        )],
        w,
        &idx,
        &mut wb,
    );
    // Rejected non-main Disk window_only clears pending_main on group 1.
    apply_events(
        &[with_tier(
            with_width(window_only_store(1, 3, None, &SECOND), 4),
            KvCacheTier::Disk,
        )],
        w,
        &idx,
        &mut wb,
    );
    apply_events(
        &[with_width(kindless_store(1, 4, &THIRD), 4)],
        w,
        &idx,
        &mut wb,
    );
    assert!(!wb.shown.main_shown);
    assert!(wb.blocks.contains_key(SequenceHash(1)));
    assert!(wb.blocks.contains_key(SequenceHash(4)));
}

#[test]
fn rejected_main_stores_roll_back_state_and_preserve_block_of_record() {
    // Wide tokenless main store must not raise block_of_record before rejection.
    let idx = KvIndex::chain();
    let w = idx.intern_worker("http://w:8000").unwrap();
    let mut wb = WorkerIndexState::default();
    apply_events(
        &[
            with_width(group_store(0, Some("full_attention"), None, &[8]), 8),
            with_width(main_store_in(0, 9, &SECOND), 4),
        ],
        w,
        &idx,
        &mut wb,
    );
    assert_eq!(wb.block_of_record(), Some(4));
    assert_eq!(wb.counters.tokenless_stores, 1);
    assert!(wb.blocks.contains_key(SequenceHash(9)));

    // Rejected main stores on a hybrid worker keep knows_group(1) and State rule intact.
    let prefixes = request_prefix_hashes(&compute_request_content_hashes(&SECOND, 4));
    for (label, rejected) in [
        ("empty", empty_main(Some(1))),
        (
            "tokenless",
            group_store(1, Some("full_attention"), None, &[99]),
        ),
        ("sub_block", with_width(main_store_in(1, 99, &THIRD), 2)),
        (
            "external",
            with_tier(
                with_width(main_store_in(1, 99, &THIRD), 4),
                KvCacheTier::External,
            ),
        ),
    ] {
        let idx = KvIndex::chain();
        let w = idx.intern_worker("http://w:8000").unwrap();
        let mut wb = WorkerIndexState::default();
        apply_events(
            &[
                with_width(main_store_in(0, 1, &TOKENS), 4),
                with_width(main_store_in(0, 2, &SECOND), 4),
                group_store(1, Some("mamba"), None, &[1]),
            ],
            w,
            &idx,
            &mut wb,
        );
        let view = wb.groups.clone().expect("view");
        assert_eq!(view.cap(&prefixes, 1, 4).depth, 0);
        apply_event(&rejected, w, &idx, &mut wb);
        assert!(wb.shown.knows_group(1), "{label}: group 1 stays non-main");
        assert_eq!(view.cap(&prefixes, 1, 4).depth, 0, "{label}: cap kept");
        // Subsequent valid main store promotes group 1 and resets WorkerGroups rule.
        apply_event(
            &with_width(main_store_in(1, 10, &THIRD), 4),
            w,
            &idx,
            &mut wb,
        );
        assert!(!wb.shown.knows_group(1), "{label}: promoted");
        assert_eq!(view.cap(&prefixes, 1, 4).depth, 1, "{label}: rule reset");
    }

    // Rejected first main stores on a window-only worker keep main_shown=false and block 1 alive.
    for (label, rejected) in [
        ("empty_main", empty_main(Some(1))),
        (
            "tokenless_main",
            group_store(1, Some("full_attention"), None, &[99]),
        ),
        (
            "sub_block_main",
            with_width(main_store_in(1, 99, &THIRD), 2),
        ),
        ("empty_nameless", empty_main(None)),
        (
            "sub_block_nameless",
            with_width(nameless_store(99, &THIRD), 2),
        ),
        (
            "disk_nameless",
            with_tier(with_width(nameless_store(99, &THIRD), 4), KvCacheTier::Disk),
        ),
    ] {
        let idx = KvIndex::chain();
        let w = idx.intern_worker("http://w:8000").unwrap();
        let mut wb = WorkerIndexState::default();
        apply_events(
            &[with_width(window_only_store(1, 1, None, &TOKENS), 4)],
            w,
            &idx,
            &mut wb,
        );
        apply_events(
            &[rejected, with_width(kindless_store(1, 2, &SECOND), 4)],
            w,
            &idx,
            &mut wb,
        );
        assert!(!wb.shown.main_shown, "{label}: keeps main_shown false");
        assert_eq!(wb.counters.main_signal_dropped, 0, "{label}");
        assert!(wb.blocks.contains_key(SequenceHash(1)), "{label}");
        assert!(wb.blocks.contains_key(SequenceHash(2)), "{label}");
    }
}

#[test]
fn show_batch_at_skips_same_batch_non_main_width_and_respects_foreign_control() {
    let wide = [11u32, 12, 13, 14, 15, 16, 17, 18];

    // All 3 orders of tokenless mamba(2) alongside wide kindless(2, w=8) and main(0, w=4):
    // kindless(2) must not suppress the first main restart.
    for order in 0..3 {
        let idx = KvIndex::chain();
        let w = idx.intern_worker("http://w:8000").unwrap();
        let mut wb = WorkerIndexState::default();
        apply_events(
            &[with_width(window_only_store(1, 1, None, &TOKENS), 4)],
            w,
            &idx,
            &mut wb,
        );

        let mamba = group_store(2, Some("mamba"), None, &[10]);
        let wide_kindless = with_width(kindless_store(2, 11, &wide), 8);
        let main = with_width(main_store_in(0, 12, &THIRD), 4);
        let batch = match order {
            0 => [mamba, wide_kindless, main],
            1 => [wide_kindless, mamba, main],
            _ => [wide_kindless, main, mamba],
        };
        apply_events(&batch, w, &idx, &mut wb);

        assert!(wb.shown.main_shown, "order={order}");
        assert!(!wb.shown.is_main_signal(1), "order={order}");
        assert!(
            wb.shown.knows_group(1) && wb.shown.knows_group(2),
            "order={order}"
        );
        assert_eq!(wb.counters.main_signal_dropped, 1, "order={order}");
        assert_eq!(wb.counters.group_view_late, 0, "order={order}");
        assert!(!wb.blocks.contains_key(SequenceHash(1)), "order={order}");
        assert!(wb.blocks.contains_key(SequenceHash(12)), "order={order}");
    }

    // Foreign mamba(2) must NOT suppress width tracking on kindless(2, w=8), so main(0, w=4)
    // is rejected as sub-block and the window-only worker does not restart.
    let idx = KvIndex::chain();
    let w = idx.intern_worker("http://w:8000").unwrap();
    let mut wb = WorkerIndexState::default();
    apply_events(
        &[with_width(window_only_store(1, 1, None, &TOKENS), 4)],
        w,
        &idx,
        &mut wb,
    );
    apply_events(
        &[
            with_owner(group_store(2, Some("mamba"), None, &[10]), "kvcr"),
            with_width(kindless_store(2, 11, &wide), 8),
            with_width(main_store_in(0, 12, &THIRD), 4),
        ],
        w,
        &idx,
        &mut wb,
    );
    assert!(!wb.shown.main_shown);
    assert_eq!(wb.block_of_record(), Some(8));
    assert!(wb.blocks.contains_key(SequenceHash(1)));
    assert!(wb.blocks.contains_key(SequenceHash(11)));
    assert!(!wb.blocks.contains_key(SequenceHash(12)));

    // Same-batch [Disk main(0), mamba(0), kindless(0)] on window-only worker does NOT restart.
    let idx2 = KvIndex::chain();
    let w2 = idx2.intern_worker("http://w2:8000").unwrap();
    let mut wb2 = WorkerIndexState::default();
    apply_events(
        &[with_width(window_only_store(1, 1, None, &TOKENS), 4)],
        w2,
        &idx2,
        &mut wb2,
    );
    apply_events(
        &[
            with_tier(
                with_width(main_store_in(0, 2, &SECOND), 4),
                KvCacheTier::Disk,
            ),
            group_store(0, Some("mamba"), None, &[3]),
            with_width(kindless_store(0, 4, &THIRD), 4),
        ],
        w2,
        &idx2,
        &mut wb2,
    );
    assert!(!wb2.shown.main_shown);
    assert_eq!(wb2.counters.main_signal_dropped, 0);

    // Direct show_batch delegation pins (None, false) and (Some((1, 1)), true).
    let mut shown = GroupsShown::default();
    assert_eq!(
        shown.show_batch(&[window_only_store(1, 1, None, &TOKENS)]),
        (None, false)
    );
    assert_eq!(
        shown.show_batch(&[main_store_in(0, 2, &SECOND)]),
        (Some((1, 1)), true)
    );
    assert!(shown.main_shown);
}

#[test]
fn multi_tier_pending_copies_cross_tier_cap_and_pending_cap_bounds() {
    // H1.1a: Pending multi-tier group stores keep Device copy alive when Host is removed while pending.
    let idx = KvIndex::chain();
    let w = idx.intern_worker("http://w:8000").unwrap();
    let mut wb = WorkerIndexState::default();
    apply_events(
        &[
            group_store(1, Some("mamba"), None, &[1]),
            with_tier(group_store(1, Some("mamba"), None, &[1]), KvCacheTier::Host),
        ],
        w,
        &idx,
        &mut wb,
    );
    let view = wb.groups.clone().expect("view");
    assert_eq!(
        (wb.counters.group_blocks, wb.counters.group_unplaced),
        (0, 2)
    );
    assert_eq!(view.pending_blocks(), 1);
    apply_events(
        &[with_tier(removal_in(1, 1), KvCacheTier::Host)],
        w,
        &idx,
        &mut wb,
    );
    assert_eq!(
        view.pending_blocks(),
        1,
        "Device pending copy survives Host removal"
    );
    apply_events(&[main_store_in(0, 1, &TOKENS)], w, &idx, &mut wb);
    assert_eq!(view.retained_blocks(), 1);
    assert_eq!(wb.counters.group_blocks, 1);
    assert!(wb.group_copies[&(SequenceHash(1), 1)].1);
    apply_events(&[removal_in(1, 1)], w, &idx, &mut wb);
    assert_eq!(view.retained_blocks(), 0);
    assert!(wb.group_copies.is_empty());

    // H1.1b: Pending multi-tier followed by main store, then Host removal keeps Device copy retained.
    let idx2 = KvIndex::chain();
    let w2 = idx2.intern_worker("http://w2:8000").unwrap();
    let mut wb2 = WorkerIndexState::default();
    apply_events(
        &[
            group_store(1, Some("mamba"), None, &[1]),
            with_tier(group_store(1, Some("mamba"), None, &[1]), KvCacheTier::Host),
        ],
        w2,
        &idx2,
        &mut wb2,
    );
    apply_events(&[main_store_in(0, 1, &TOKENS)], w2, &idx2, &mut wb2);
    let view2 = wb2.groups.clone().expect("view");
    assert_eq!(view2.retained_blocks(), 1);
    apply_events(
        &[
            with_tier(removal_in(1, 1), KvCacheTier::Host),
            with_tier(removal_in(1, 1), KvCacheTier::Host),
        ],
        w2,
        &idx2,
        &mut wb2,
    );
    assert_eq!(view2.retained_blocks(), 1);
    apply_events(&[removal_in(1, 1)], w2, &idx2, &mut wb2);
    assert_eq!(view2.retained_blocks(), 0);

    // H1.3: Cross-tier COPIES_CAP (8 Device + 1 Host = 9): 8 Device removals leave Host copy retained.
    let idx3 = KvIndex::chain();
    let w3 = idx3.intern_worker("http://w3:8000").unwrap();
    let mut wb3 = WorkerIndexState::default();
    apply_events(
        &[
            main_store_in(0, 1, &TOKENS),
            group_store(1, Some("mamba"), None, &[1]),
        ],
        w3,
        &idx3,
        &mut wb3,
    );
    for _ in 0..7 {
        apply_events(
            &[group_store(1, Some("mamba"), None, &[1])],
            w3,
            &idx3,
            &mut wb3,
        );
    }
    apply_events(
        &[with_tier(
            group_store(1, Some("mamba"), None, &[1]),
            KvCacheTier::Host,
        )],
        w3,
        &idx3,
        &mut wb3,
    );
    assert_eq!(
        (wb3.counters.group_blocks, wb3.counters.group_unplaced),
        (9, 0)
    );
    let view3 = wb3.groups.clone().expect("view");
    for _ in 0..9 {
        apply_events(&[removal_in(1, 1)], w3, &idx3, &mut wb3);
    }
    assert_eq!(
        view3.retained_blocks(),
        1,
        "Host copy survives 8+ Device removals"
    );
    apply_events(
        &[with_tier(removal_in(1, 1), KvCacheTier::Host)],
        w3,
        &idx3,
        &mut wb3,
    );
    assert_eq!(view3.retained_blocks(), 0);
    assert!(wb3.group_copies.is_empty());

    // M1.1: Out-of-mask group (>= 16) must not populate group_copies.
    let idx4 = KvIndex::chain();
    let w4 = idx4.intern_worker("http://w4:8000").unwrap();
    let mut wb4 = WorkerIndexState::default();
    apply_events(
        &[
            main_store_in(0, 1, &TOKENS),
            group_store(17, Some("mamba"), None, &[1, 2]),
            removal_in(17, 1),
        ],
        w4,
        &idx4,
        &mut wb4,
    );
    assert!(wb4.group_copies.is_empty());
    assert_eq!(
        (wb4.counters.group_blocks, wb4.counters.group_unplaced),
        (0, 2)
    );

    // M1.2: Full PENDING_CAP (1 << 20) prevents dropped unplaced blocks from leaking into group_copies
    // in both apply_group_stored and main_group_shown.
    let idx5 = KvIndex::chain();
    let w5 = idx5.intern_worker("http://w5:8000").unwrap();
    let mut wb5 = WorkerIndexState::default();
    apply_events(
        &[window_only_store(1, 1, None, &TOKENS)],
        w5,
        &idx5,
        &mut wb5,
    );
    let view5 = wb5.view(&idx5, w5);
    let filler: Vec<SequenceHash> = (100..100 + (1u64 << 20)).map(SequenceHash).collect();
    view5.stored(1 << 2, &filler);
    assert_eq!(view5.pending_blocks(), 1 << 20);
    // Restarting via main_group_shown drops signal block 1 at PENDING_CAP and leaves group_copies empty.
    apply_events(&[main_store_in(0, 2, &SECOND)], w5, &idx5, &mut wb5);
    assert_eq!(wb5.counters.group_dropped, 1);
    assert!(wb5.group_copies.is_empty());
    // Group store mixing already-indexed block 2 (placed) and unplaced block 3 (dropped):
    // block 2 enters group_copies while dropped block 3 does not.
    apply_events(
        &[group_store(1, Some("mamba"), None, &[2, 3])],
        w5,
        &idx5,
        &mut wb5,
    );
    assert_eq!(wb5.counters.group_dropped, 2);
    assert_eq!(wb5.group_copies.len(), 1);
    assert!(wb5.group_copies.contains_key(&(SequenceHash(2), 1)));
}

#[test]
fn show_batch_at_resets_width_on_owned_clear_and_handles_overflow_and_zero_width() {
    let wide = [11u32, 12, 13, 14, 15, 16, 17, 18];
    let cleared = KvCacheEvent {
        data: Some(kv_cache_event::Data::Cleared(KvCacheCleared::default())),
        ..Default::default()
    };

    // H2.1: Owned Cleared resets rec=0 in show_batch_at so narrower main store restarts cleanly.
    let idx = KvIndex::chain();
    let w = idx.intern_worker("http://w:8000").unwrap();
    let mut wb = WorkerIndexState::default();
    apply_events(
        &[with_width(window_only_store(1, 1, None, &wide), 8)],
        w,
        &idx,
        &mut wb,
    );
    apply_events(
        &[cleared.clone(), with_width(main_store_in(0, 2, &SECOND), 4)],
        w,
        &idx,
        &mut wb,
    );
    assert!(wb.shown.main_shown);
    assert!(!wb.shown.is_main_signal(1));
    assert!(wb.shown.knows_group(1));
    assert!(wb.groups.is_some());
    assert!(wb.blocks.contains_key(SequenceHash(2)));

    // H2.2: Foreign Cleared does NOT reset rec, so narrower main store does not restart.
    let idx2 = KvIndex::chain();
    let w2 = idx2.intern_worker("http://w2:8000").unwrap();
    let mut wb2 = WorkerIndexState::default();
    apply_events(
        &[with_width(window_only_store(1, 1, None, &wide), 8)],
        w2,
        &idx2,
        &mut wb2,
    );
    apply_events(
        &[
            with_owner(cleared.clone(), "kvcr"),
            with_width(main_store_in(0, 2, &SECOND), 4),
        ],
        w2,
        &idx2,
        &mut wb2,
    );
    assert!(!wb2.shown.main_shown);
    assert!(wb2.shown.is_main_signal(1));
    assert!(wb2.blocks.contains_key(SequenceHash(1)));
    assert!(!wb2.blocks.contains_key(SequenceHash(2)));

    // H2.3: Owned Cleared preserves primed Disk main kind while resetting rec=0.
    let idx3 = KvIndex::chain();
    let w3 = idx3.intern_worker("http://w3:8000").unwrap();
    let mut wb3 = WorkerIndexState::default();
    apply_events(
        &[with_width(window_only_store(1, 1, None, &wide), 8)],
        w3,
        &idx3,
        &mut wb3,
    );
    apply_events(
        &[
            with_tier(with_width(main_store_in(0, 2, &wide), 8), KvCacheTier::Disk),
            cleared,
            with_width(kindless_store(0, 3, &SECOND), 4),
        ],
        w3,
        &idx3,
        &mut wb3,
    );
    assert!(wb3.shown.main_shown);
    assert!(!wb3.shown.is_main_signal(1));
    assert!(wb3.blocks.contains_key(SequenceHash(3)));

    // L3.2: Zero-width (block_size=0) main store restarts even when block_of_record > 0.
    let idx4 = KvIndex::chain();
    let w4 = idx4.intern_worker("http://w4:8000").unwrap();
    let mut wb4 = WorkerIndexState::default();
    apply_events(
        &[with_width(window_only_store(1, 1, None, &TOKENS), 4)],
        w4,
        &idx4,
        &mut wb4,
    );
    apply_events(
        &[with_width(main_store_in(0, 2, &SECOND), 0)],
        w4,
        &idx4,
        &mut wb4,
    );
    assert!(wb4.shown.main_shown);
    assert_eq!(wb4.counters.main_signal_dropped, 1);

    // L3.8a: Wide kindless + narrow main on the SAME group (no non-main store) does NOT restart.
    let idx5 = KvIndex::chain();
    let w5 = idx5.intern_worker("http://w5:8000").unwrap();
    let mut wb5 = WorkerIndexState::default();
    apply_events(
        &[with_width(window_only_store(1, 1, None, &TOKENS), 4)],
        w5,
        &idx5,
        &mut wb5,
    );
    apply_events(
        &[
            with_width(kindless_store(2, 10, &wide), 8),
            with_width(main_store_in(2, 11, &SECOND), 4),
        ],
        w5,
        &idx5,
        &mut wb5,
    );
    assert!(!wb5.shown.main_shown);
    assert_eq!(wb5.block_of_record(), Some(8));

    // L3.8b: Wide kindless on existing main_signal group 1 does NOT suppress restart.
    let idx6 = KvIndex::chain();
    let w6 = idx6.intern_worker("http://w6:8000").unwrap();
    let mut wb6 = WorkerIndexState::default();
    apply_events(
        &[with_width(window_only_store(1, 1, None, &TOKENS), 4)],
        w6,
        &idx6,
        &mut wb6,
    );
    apply_events(
        &[
            with_width(kindless_store(1, 10, &wide), 8),
            with_width(main_store_in(0, 11, &SECOND), 4),
        ],
        w6,
        &idx6,
        &mut wb6,
    );
    assert!(wb6.shown.main_shown);
    assert!(wb6.blocks.contains_key(SequenceHash(11)));

    // L3.8c: Wide kindless on group 2 known non-main from a prior batch does NOT suppress restart.
    let idx7 = KvIndex::chain();
    let w7 = idx7.intern_worker("http://w7:8000").unwrap();
    let mut wb7 = WorkerIndexState::default();
    apply_events(
        &[
            with_width(window_only_store(1, 1, None, &TOKENS), 4),
            group_store(2, Some("mamba"), None, &[9]),
        ],
        w7,
        &idx7,
        &mut wb7,
    );
    apply_events(
        &[
            with_width(kindless_store(2, 10, &wide), 8),
            with_width(main_store_in(0, 11, &SECOND), 4),
        ],
        w7,
        &idx7,
        &mut wb7,
    );
    assert!(wb7.shown.main_shown);
    assert!(wb7.blocks.contains_key(SequenceHash(11)));

    // L2 / L3.8d: Overflow non-main group (>= 64) in show_batch_at uses overflow set cleanly.
    let idx8 = KvIndex::chain();
    let w8 = idx8.intern_worker("http://w8:8000").unwrap();
    let mut wb8 = WorkerIndexState::default();
    apply_events(
        &[with_width(window_only_store(1, 1, None, &TOKENS), 4)],
        w8,
        &idx8,
        &mut wb8,
    );
    apply_events(
        &[
            group_store(64, Some("mamba"), None, &[9]),
            with_width(kindless_store(64, 10, &wide), 8),
            with_width(main_store_in(0, 11, &SECOND), 4),
        ],
        w8,
        &idx8,
        &mut wb8,
    );
    assert!(wb8.shown.main_shown);
    assert!(wb8.blocks.contains_key(SequenceHash(11)));
}

#[test]
fn pending_main_rollback_parentless_and_overflow_edge_cases() {
    let prefixes = request_prefix_hashes(&compute_request_content_hashes(&SECOND, 4));

    // L3.1: Tokenless mamba(1) followed by MainSignal window_only(1) on !main_shown worker keeps
    // knows_group(1)==true and must NOT reset group 1's State kind in WorkerGroups.
    let idx = KvIndex::chain();
    let w = idx.intern_worker("http://w:8000").unwrap();
    let mut wb = WorkerIndexState::default();
    apply_events(
        &[group_store(1, Some("mamba"), None, &[1])],
        w,
        &idx,
        &mut wb,
    );
    apply_event(&window_only_store(1, 1, None, &TOKENS), w, &idx, &mut wb);
    assert!(wb.shown.knows_group(1));
    assert!(wb.shown.is_main_signal(1));
    let view = wb.groups.clone().expect("view");
    assert_eq!(view.cap(&prefixes, 1, 4).depth, 0);

    // L3.4: Tokenless kindless store on group 1 between Disk main(1) and tokenful kindless(1)
    // must NOT clear pending_main.
    let idx2 = KvIndex::chain();
    let w2 = idx2.intern_worker("http://w2:8000").unwrap();
    let mut wb2 = WorkerIndexState::default();
    apply_events(
        &[
            with_width(main_store_in(0, 1, &TOKENS), 4),
            group_store(1, Some("mamba"), None, &[1]),
        ],
        w2,
        &idx2,
        &mut wb2,
    );
    apply_events(
        &[with_tier(
            with_width(main_store_in(1, 2, &SECOND), 4),
            KvCacheTier::Disk,
        )],
        w2,
        &idx2,
        &mut wb2,
    );
    apply_events(
        &[
            group_store(1, None, None, &[3]),
            with_width(kindless_store(1, 4, &THIRD), 4),
        ],
        w2,
        &idx2,
        &mut wb2,
    );
    assert!(wb2.blocks.contains_key(SequenceHash(4)));
    assert!(!wb2.shown.knows_group(1));

    // L3.5: Parentless main store still returns true from apply_stored, promotes group 1, and
    // resets WorkerGroups's State rule.
    let idx3 = KvIndex::chain();
    let w3 = idx3.intern_worker("http://w3:8000").unwrap();
    let mut wb3 = WorkerIndexState::default();
    apply_events(
        &[
            with_width(main_store_in(0, 1, &TOKENS), 4),
            with_width(main_store_in(0, 2, &SECOND), 4),
            group_store(1, Some("mamba"), None, &[1]),
        ],
        w3,
        &idx3,
        &mut wb3,
    );
    let view3 = wb3.groups.clone().expect("view");
    assert_eq!(view3.cap(&prefixes, 1, 4).depth, 0);
    let mut parentless = stored_event(9, &THIRD);
    parentless.parent_block_hash = Some(999);
    parentless.group_idx = Some(1);
    parentless.kv_cache_spec_kind = Some("full_attention".to_string());
    apply_event(&store_event(parentless), w3, &idx3, &mut wb3);
    assert_eq!(wb3.counters.parentless_stores, 1);
    assert!(!wb3.shown.knows_group(1));
    assert_eq!(view3.cap(&prefixes, 1, 4).depth, 1);

    // L3.6: Rejected typed full_attention stores (sub-block and tokenless) preserve pending_main.
    for rejected in [
        with_width(main_store_in(1, 4, &THIRD), 2),
        group_store(1, Some("full_attention"), None, &[4]),
    ] {
        let idx4 = KvIndex::chain();
        let w4 = idx4.intern_worker("http://w4:8000").unwrap();
        let mut wb4 = WorkerIndexState::default();
        apply_events(
            &[
                with_width(main_store_in(0, 1, &TOKENS), 4),
                group_store(1, Some("mamba"), None, &[1]),
            ],
            w4,
            &idx4,
            &mut wb4,
        );
        apply_events(
            &[with_tier(
                with_width(main_store_in(1, 3, &SECOND), 4),
                KvCacheTier::Disk,
            )],
            w4,
            &idx4,
            &mut wb4,
        );
        apply_event(&rejected, w4, &idx4, &mut wb4);
        assert!(wb4.shown.knows_group(1));
        apply_events(
            &[with_width(kindless_store(1, 5, &THIRD), 4)],
            w4,
            &idx4,
            &mut wb4,
        );
        assert!(wb4.blocks.contains_key(SequenceHash(5)));
        assert!(!wb4.shown.knows_group(1));
    }

    // L3.7: Unshowing an overflow group (>= 64) must keep pending_main for group 1 intact.
    let idx5 = KvIndex::chain();
    let w5 = idx5.intern_worker("http://w5:8000").unwrap();
    let mut wb5 = WorkerIndexState::default();
    apply_events(
        &[
            with_width(main_store_in(0, 1, &TOKENS), 4),
            group_store(1, Some("mamba"), None, &[1]),
            group_store(65, Some("mamba"), None, &[1]),
        ],
        w5,
        &idx5,
        &mut wb5,
    );
    apply_events(
        &[
            with_tier(
                with_width(main_store_in(1, 2, &SECOND), 4),
                KvCacheTier::Disk,
            ),
            with_width(main_store_in(65, 3, &SECOND), 4),
        ],
        w5,
        &idx5,
        &mut wb5,
    );
    assert!(!wb5.shown.knows_group(65));
    assert!(wb5.shown.knows_group(1));
    apply_events(
        &[with_width(kindless_store(1, 4, &THIRD), 4)],
        w5,
        &idx5,
        &mut wb5,
    );
    assert!(wb5.blocks.contains_key(SequenceHash(4)));
    assert!(!wb5.shown.knows_group(1));
    assert!(wb5.shown.overflow.is_none());
}

#[test]
fn restart_drops_prune_group_copies_and_duplicate_counters_and_redemotion_stay_exact() {
    let prefixes_one = request_prefix_hashes(&compute_request_content_hashes(&TOKENS, 4));
    let prefixes_two = request_prefix_hashes(&compute_request_content_hashes(&SECOND, 4));
    let cap = 1usize << 20;

    // M1.a: Full-PENDING_CAP cap-emptied restart prunes dropped block from group_copies so
    // re-storing it restores retained_blocks and cap depth.
    let cap_idx = EmptyingCapIndex {
        inner: KvIndex::chain(),
        empty_next: std::cell::Cell::new(false),
    };
    let cw = cap_idx.inner.intern_worker("http://m1a:8000").unwrap();
    let mut cwb = WorkerIndexState::default();
    let root = main_store_in(0, 1, &TOKENS);
    apply_events(
        &[root.clone(), group_store(1, Some("mamba"), None, &[1])],
        cw,
        &cap_idx,
        &mut cwb,
    );
    let cview = cwb.groups.clone().expect("view");
    let filler: Vec<SequenceHash> = (10_000..10_000 + cap as u64).map(SequenceHash).collect();
    assert_eq!(cview.waiting(1 << 2, &filler), cap);
    cap_idx.empty_next.set(true);
    apply_events(
        &[with_tier(root.clone(), KvCacheTier::Host)],
        cw,
        &cap_idx,
        &mut cwb,
    );
    assert_eq!(cview.dropped_blocks(), 1);
    assert_eq!(cwb.counters.group_dropped, 1);
    assert!(cwb.group_copies.is_empty());
    cap_idx.empty_next.set(false);
    apply_events(
        &[root.clone(), group_store(1, Some("mamba"), None, &[1])],
        cw,
        &cap_idx,
        &mut cwb,
    );
    assert_eq!(cview.retained_blocks(), 1);
    assert_eq!(cview.cap(&prefixes_one, 1, 4).depth, 1);

    // M1.b: Partial-room PENDING_CAP restart (room=1, 2 placed blocks) keeps 1 and drops 1 cleanly.
    let p_idx = EmptyingCapIndex {
        inner: KvIndex::chain(),
        empty_next: std::cell::Cell::new(false),
    };
    let pw = p_idx.inner.intern_worker("http://m1b:8000").unwrap();
    let mut pwb = WorkerIndexState::default();
    let root2 = main_store_in(0, 2, &SECOND);
    apply_events(
        &[
            root.clone(),
            root2.clone(),
            group_store(1, Some("mamba"), None, &[1, 2]),
        ],
        pw,
        &p_idx,
        &mut pwb,
    );
    let pview = pwb.groups.clone().expect("view");
    assert_eq!(pview.waiting(1 << 2, &filler[..cap - 1]), cap - 1);
    p_idx.empty_next.set(true);
    apply_events(
        &[with_tier(root.clone(), KvCacheTier::Host)],
        pw,
        &p_idx,
        &mut pwb,
    );
    assert_eq!(pview.dropped_blocks(), 1);
    assert_eq!(pview.pending_blocks(), cap);
    assert_eq!(pwb.group_copies.len(), 1);
    assert!(pwb.group_copies.values().all(|c| !c.1));
    p_idx.empty_next.set(false);
    apply_events(
        &[
            root.clone(),
            root2,
            group_store(1, Some("mamba"), None, &[1, 2]),
        ],
        pw,
        &p_idx,
        &mut pwb,
    );
    assert_eq!(pview.retained_blocks(), 2);
    assert_eq!(pwb.group_copies.len(), 2);

    // M1.c: main_group_shown with placed group block at full PENDING_CAP drops both without ghosts.
    let idx_mc = KvIndex::chain();
    let w_mc = idx_mc.intern_worker("http://m1c:8000").unwrap();
    let mut wb_mc = WorkerIndexState::default();
    apply_events(
        &[window_only_store(1, 1, None, &TOKENS)],
        w_mc,
        &idx_mc,
        &mut wb_mc,
    );
    let view_mc = wb_mc.view(&idx_mc, w_mc);
    view_mc.main_stored(None, &[(SequenceHash(1), ContentHash(1))]);
    apply_events(
        &[group_store(2, Some("mamba"), None, &[1])],
        w_mc,
        &idx_mc,
        &mut wb_mc,
    );
    assert_eq!(wb_mc.group_copies.len(), 1);
    assert_eq!(view_mc.waiting(1 << 3, &filler), cap);
    apply_events(&[main_store_in(0, 5, &SECOND)], w_mc, &idx_mc, &mut wb_mc);
    assert_eq!(view_mc.dropped_blocks(), 2);
    assert!(wb_mc.group_copies.is_empty());

    // L1.1: Lingering duplicate counts as placed; late-view duplicate counts as unplaced;
    // mixed batch & duplicate-in-one-event track placed/unplaced accurately; re-demoted group
    // reactivates Group::span on the same hash.
    let idx_l1 = KvIndex::chain();
    let w_l1 = idx_l1.intern_worker("http://l1:8000").unwrap();
    let mut wb_l1 = WorkerIndexState::default();
    apply_events(
        &[
            main_store_in(0, 1, &TOKENS),
            group_store(1, Some("mamba"), None, &[1]),
        ],
        w_l1,
        &idx_l1,
        &mut wb_l1,
    );
    apply_events(
        &[
            removal_in(0, 1),
            with_tier(group_store(1, Some("mamba"), None, &[1]), KvCacheTier::Host),
        ],
        w_l1,
        &idx_l1,
        &mut wb_l1,
    );
    assert_eq!(
        (wb_l1.counters.group_blocks, wb_l1.counters.group_unplaced),
        (2, 0)
    );
    apply_events(
        &[
            main_store_in(0, 2, &SECOND),
            group_store(2, Some("mamba"), None, &[1, 2, 9]),
        ],
        w_l1,
        &idx_l1,
        &mut wb_l1,
    );
    assert!(wb_l1.group_copies[&(SequenceHash(1), 2)].1);
    assert!(wb_l1.group_copies[&(SequenceHash(2), 2)].1);
    assert!(!wb_l1.group_copies[&(SequenceHash(9), 2)].1);

    let idx_late = KvIndex::chain();
    let w_late = idx_late.intern_worker("http://late:8000").unwrap();
    let mut wb_late = WorkerIndexState::default();
    apply_events(
        &[main_store_in(0, 1, &TOKENS)],
        w_late,
        &idx_late,
        &mut wb_late,
    );
    apply_events(
        &[
            group_store(1, Some("mamba"), None, &[1, 1]),
            with_tier(group_store(1, Some("mamba"), None, &[1]), KvCacheTier::Host),
        ],
        w_late,
        &idx_late,
        &mut wb_late,
    );
    assert_eq!(
        (
            wb_late.counters.group_blocks,
            wb_late.counters.group_unplaced
        ),
        (0, 3)
    );

    let idx_rd = KvIndex::chain();
    let w_rd = idx_rd.intern_worker("http://rd:8000").unwrap();
    let mut wb_rd = WorkerIndexState::default();
    apply_events(
        &[
            with_width(main_store_in(0, 1, &TOKENS), 4),
            with_width(main_store_in(0, 2, &SECOND), 4),
            group_store(1, Some("mamba"), None, &[1, 1]),
        ],
        w_rd,
        &idx_rd,
        &mut wb_rd,
    );
    assert_eq!(
        (wb_rd.counters.group_blocks, wb_rd.counters.group_unplaced),
        (2, 0)
    );
    let view_rd = wb_rd.groups.clone().expect("view");
    assert_eq!(view_rd.cap(&prefixes_two, 1, 4).depth, 0);
    apply_events(
        &[with_width(main_store_in(1, 3, &THIRD), 4)],
        w_rd,
        &idx_rd,
        &mut wb_rd,
    );
    assert_eq!(view_rd.cap(&prefixes_two, 1, 4).depth, 1);
    apply_events(
        &[group_store(1, Some("mamba"), None, &[1])],
        w_rd,
        &idx_rd,
        &mut wb_rd,
    );
    assert_eq!(view_rd.cap(&prefixes_two, 1, 4).depth, 0);
    apply_events(
        &[with_width(main_store_in(1, 3, &THIRD), 4)],
        w_rd,
        &idx_rd,
        &mut wb_rd,
    );
    assert!(wb_rd.promoted_groups.contains(&1));
    apply_events(
        &[group_store(1, Some("mamba"), None, &[2])],
        w_rd,
        &idx_rd,
        &mut wb_rd,
    );
    assert!(wb_rd.promoted_groups.is_empty());

    // L2: Partial-room insert_pending retains already-pending hash in another group + 1 fresh slot
    // and drops trailing overflow in both store_group_copies and migrate_signal_copies.
    let idx_p = KvIndex::chain();
    let w_p = idx_p.intern_worker("http://part:8000").unwrap();
    let mut wb_p = WorkerIndexState::default();
    apply_events(
        &[group_store(2, Some("mamba"), None, &[7])],
        w_p,
        &idx_p,
        &mut wb_p,
    );
    let view_p = wb_p.groups.clone().expect("view");
    assert_eq!(view_p.waiting(1 << 3, &filler[..cap - 2]), cap - 2);
    apply_events(
        &[group_store(1, Some("mamba"), None, &[8, 9, 7])],
        w_p,
        &idx_p,
        &mut wb_p,
    );
    assert_eq!(view_p.dropped_blocks(), 1);
    assert!(wb_p.group_copies.contains_key(&(SequenceHash(8), 1)));
    assert!(wb_p.group_copies.contains_key(&(SequenceHash(7), 1)));
    assert!(!wb_p.group_copies.contains_key(&(SequenceHash(9), 1)));
    // Second partial-room drop with non-zero prior dropped_blocks pins (after - before).
    apply_events(&[removal_in(1, 8)], w_p, &idx_p, &mut wb_p);
    apply_events(
        &[group_store(1, Some("mamba"), None, &[11, 12])],
        w_p,
        &idx_p,
        &mut wb_p,
    );
    assert_eq!(view_p.dropped_blocks(), 2);
    assert!(wb_p.group_copies.contains_key(&(SequenceHash(11), 1)));
    assert!(!wb_p.group_copies.contains_key(&(SequenceHash(12), 1)));

    // L3.2: migrate_signal_copies merges Host copies additively and clamps both tiers at COPIES_CAP.
    let idx_h = KvIndex::chain();
    let w_h = idx_h.intern_worker("http://hostm:8000").unwrap();
    let mut wb_h = WorkerIndexState::default();
    for _ in 0..2 {
        apply_events(
            &[with_tier(
                group_store(1, Some("mamba"), None, &[1]),
                KvCacheTier::Host,
            )],
            w_h,
            &idx_h,
            &mut wb_h,
        );
    }
    for _ in 0..8 {
        apply_events(
            &[
                group_store(1, Some("mamba"), None, &[2]),
                with_tier(group_store(1, Some("mamba"), None, &[2]), KvCacheTier::Host),
            ],
            w_h,
            &idx_h,
            &mut wb_h,
        );
    }
    apply_events(
        &[
            with_tier(window_only_store(1, 1, None, &TOKENS), KvCacheTier::Host),
            window_only_store(1, 2, None, &SECOND),
            with_tier(window_only_store(1, 2, None, &SECOND), KvCacheTier::Host),
        ],
        w_h,
        &idx_h,
        &mut wb_h,
    );
    apply_events(&[main_store_in(0, 10, &THIRD)], w_h, &idx_h, &mut wb_h);
    assert_eq!(wb_h.group_copies[&(SequenceHash(1), 1)].0.host, 3);
    assert_eq!(
        wb_h.group_copies[&(SequenceHash(2), 1)].0,
        Copies { device: 8, host: 8 }
    );

    // Partial-room migrate_signal_copies keeps already-pending hash + 1 fresh slot and drops overflow.
    let idx_mp = KvIndex::chain();
    let w_mp = idx_mp.intern_worker("http://mp:8000").unwrap();
    let mut wb_mp = WorkerIndexState::default();
    apply_events(
        &[
            group_store(2, Some("mamba"), None, &[7]),
            window_only_store(1, 8, None, &TOKENS),
            window_only_store(1, 7, None, &SECOND),
            window_only_store(1, 9, None, &THIRD),
        ],
        w_mp,
        &idx_mp,
        &mut wb_mp,
    );
    let view_mp = wb_mp.groups.clone().expect("view");
    assert_eq!(view_mp.waiting(1 << 3, &filler[..cap - 2]), cap - 2);
    apply_events(&[main_store_in(0, 20, &TOKENS)], w_mp, &idx_mp, &mut wb_mp);
    assert_eq!(view_mp.dropped_blocks(), 1);
    assert!(wb_mp.group_copies.contains_key(&(SequenceHash(7), 1)));
    assert_eq!(wb_mp.group_copies.len(), 3);
}

#[test]
fn incomplete_view_mixed_batches_lingering_redemotion_and_raw_duplicate_counters() {
    let prefixes_two = request_prefix_hashes(&compute_request_content_hashes(&SECOND, 4));
    let cap = 1usize << 20;
    let filler: Vec<SequenceHash> = (10_000..10_000 + cap as u64).map(SequenceHash).collect();

    // M1 Trigger A: Late/incomplete view with full pending queue does not insert dropped pre-view block.
    let idx_a = KvIndex::chain();
    let wa = idx_a.intern_worker("http://m1ta:8000").unwrap();
    let mut wba = WorkerIndexState::default();
    apply_events(&[main_store_in(0, 1, &TOKENS)], wa, &idx_a, &mut wba);
    apply_events(
        &[group_store(1, Some("mamba"), None, &[50])],
        wa,
        &idx_a,
        &mut wba,
    );
    apply_events(&[main_store_in(0, 2, &SECOND)], wa, &idx_a, &mut wba);
    let va = wba.groups.clone().expect("view");
    assert!(!va.is_complete());
    assert_eq!(va.waiting(1 << 2, &filler[..cap - 1]), cap - 1);
    apply_events(
        &[group_store(1, Some("mamba"), None, &[1, 2])],
        wa,
        &idx_a,
        &mut wba,
    );
    assert_eq!(va.dropped_blocks(), 1);
    assert!(!wba.group_copies.contains_key(&(SequenceHash(1), 1)));
    assert!(wba.group_copies[&(SequenceHash(2), 1)].1);

    // M1 Trigger B: Late/incomplete view at room=1 keeps pre-view block pending and drops trailing block.
    let idx_b = KvIndex::chain();
    let wb_id = idx_b.intern_worker("http://m1tb:8000").unwrap();
    let mut wbb = WorkerIndexState::default();
    apply_events(&[main_store_in(0, 1, &TOKENS)], wb_id, &idx_b, &mut wbb);
    apply_events(
        &[group_store(1, Some("mamba"), None, &[50])],
        wb_id,
        &idx_b,
        &mut wbb,
    );
    apply_events(&[main_store_in(0, 2, &SECOND)], wb_id, &idx_b, &mut wbb);
    let vb = wbb.groups.clone().expect("view");
    assert_eq!(vb.waiting(1 << 2, &filler[..cap - 2]), cap - 2);
    apply_events(
        &[group_store(1, Some("mamba"), None, &[1, 2, 99])],
        wb_id,
        &idx_b,
        &mut wbb,
    );
    assert_eq!(vb.dropped_blocks(), 1);
    assert!(!wbb.group_copies[&(SequenceHash(1), 1)].1);
    assert!(wbb.group_copies[&(SequenceHash(2), 1)].1);
    assert!(!wbb.group_copies.contains_key(&(SequenceHash(99), 1)));

    // M1 Trigger C: Late/incomplete view mixed store followed by restart at room=1 never corrupts Group 0.
    let idx_c = EmptyingCapIndex {
        inner: KvIndex::chain(),
        empty_next: std::cell::Cell::new(false),
    };
    let wc = idx_c.inner.intern_worker("http://m1tc:8000").unwrap();
    let mut wbc = WorkerIndexState::default();
    let root1 = main_store_in(0, 1, &TOKENS);
    apply_events(std::slice::from_ref(&root1), wc, &idx_c, &mut wbc);
    apply_events(
        &[group_store(1, Some("mamba"), None, &[50])],
        wc,
        &idx_c,
        &mut wbc,
    );
    apply_events(&[main_store_in(0, 2, &SECOND)], wc, &idx_c, &mut wbc);
    apply_events(
        &[group_store(1, Some("mamba"), None, &[1, 2])],
        wc,
        &idx_c,
        &mut wbc,
    );
    let vc = wbc.groups.clone().expect("view");
    assert!(!wbc.group_copies[&(SequenceHash(1), 1)].1);
    assert!(wbc.group_copies[&(SequenceHash(2), 1)].1);
    assert_eq!(vc.waiting(1 << 2, &filler[..cap - 3]), cap - 3);
    assert_eq!(vc.pending_blocks(), cap - 1);
    idx_c.empty_next.set(true);
    apply_events(&[with_tier(root1, KvCacheTier::Host)], wc, &idx_c, &mut wbc);
    assert_eq!(vc.dropped_blocks(), 0);
    assert_eq!(vc.pending_blocks(), cap);
    assert!(!wbc.group_copies[&(SequenceHash(1), 1)].1);
    assert!(!wbc.group_copies[&(SequenceHash(2), 1)].1);

    // L1.2: restart_groups preserves existing pending (c.1==false) entries at room==0 while dropping placed.
    let idx_rp = EmptyingCapIndex {
        inner: KvIndex::chain(),
        empty_next: std::cell::Cell::new(false),
    };
    let wrp = idx_rp.inner.intern_worker("http://l1rp:8000").unwrap();
    let mut wbrp = WorkerIndexState::default();
    let root_rp = main_store_in(0, 1, &TOKENS);
    apply_events(
        &[
            root_rp.clone(),
            group_store(1, Some("mamba"), None, &[1]),
            group_store(2, Some("mamba"), None, &[7]),
        ],
        wrp,
        &idx_rp,
        &mut wbrp,
    );
    let vrp = wbrp.groups.clone().expect("view");
    assert_eq!(vrp.waiting(1 << 3, &filler[..cap - 1]), cap - 1);
    assert_eq!(vrp.pending_blocks(), cap);
    idx_rp.empty_next.set(true);
    apply_events(
        &[with_tier(root_rp, KvCacheTier::Host)],
        wrp,
        &idx_rp,
        &mut wbrp,
    );
    assert_eq!(vrp.dropped_blocks(), 1);
    assert!(!wbrp.group_copies.contains_key(&(SequenceHash(1), 1)));
    assert!(!wbrp.group_copies[&(SequenceHash(7), 2)].1);

    // M2: Re-demoting a promoted group on a lingering block preserves lingering/retained and reactivates cap.
    let idx_m2 = KvIndex::chain();
    let wm2 = idx_m2.intern_worker("http://m2:8000").unwrap();
    let mut wbm2 = WorkerIndexState::default();
    apply_events(
        &[
            with_width(main_store_in(0, 1, &TOKENS), 4),
            with_width(main_store_in(0, 2, &SECOND), 4),
            group_store(1, Some("mamba"), None, &[1]),
        ],
        wm2,
        &idx_m2,
        &mut wbm2,
    );
    let vm2 = wbm2.groups.clone().expect("view");
    apply_events(&[removal_in(0, 1)], wm2, &idx_m2, &mut wbm2);
    assert_eq!(vm2.retained_blocks(), 1);
    apply_events(
        &[with_width(main_store_in(1, 3, &THIRD), 4)],
        wm2,
        &idx_m2,
        &mut wbm2,
    );
    assert!(wbm2.promoted_groups.contains(&1));
    assert_eq!(vm2.cap(&prefixes_two, 1, 4).depth, 1);
    apply_events(
        &[group_store(1, Some("mamba"), None, &[1])],
        wm2,
        &idx_m2,
        &mut wbm2,
    );
    assert_eq!(vm2.retained_blocks(), 1);
    assert_eq!(vm2.pending_blocks(), 0);
    assert!(wbm2.group_copies[&(SequenceHash(1), 1)].1);
    assert!(wbm2.promoted_groups.is_empty());
    assert_eq!(vm2.cap(&prefixes_two, 1, 4).depth, 0);

    // M2 + L1.2: promoted_groups tracks only mask!=0 groups, survives p==0 unplaced stores, clears on
    // mark_group_placed (!c.1 -> true only) and on apply_cleared.
    let idx_pg = KvIndex::chain();
    let wpg = idx_pg.intern_worker("http://pg:8000").unwrap();
    let mut wbpg = WorkerIndexState::default();
    apply_events(
        &[
            with_width(main_store_in(0, 1, &TOKENS), 4),
            group_store(1, Some("mamba"), None, &[1]),
            group_store(2, Some("mamba"), None, &[7]),
            group_store(17, Some("mamba"), None, &[1]),
        ],
        wpg,
        &idx_pg,
        &mut wbpg,
    );
    apply_events(
        &[
            with_width(main_store_in(1, 3, &SECOND), 4),
            with_width(main_store_in(2, 4, &THIRD), 4),
            with_width(main_store_in(17, 5, &TOKENS), 4),
        ],
        wpg,
        &idx_pg,
        &mut wbpg,
    );
    assert!(wbpg.promoted_groups.contains(&1));
    assert!(wbpg.promoted_groups.contains(&2));
    assert!(!wbpg.promoted_groups.contains(&17));
    // Unplaced (p==0) store on group 1 leaves 1 in promoted_groups.
    apply_events(
        &[group_store(1, Some("mamba"), None, &[99])],
        wpg,
        &idx_pg,
        &mut wbpg,
    );
    assert!(wbpg.promoted_groups.contains(&1));
    // Re-storing main block 1 alongside pending block 7 promotes (7, 2) (!c.1 -> true, clearing 2)
    // while already-placed (1, 1) leaves 1 in promoted_groups until apply_cleared.
    let mut two = stored_event(1, &TOKENS);
    two.blocks.push(KvBlock {
        block_hash: 7,
        token_ids: SECOND.to_vec(),
        block_size: 4,
        ..Default::default()
    });
    two.group_idx = Some(0);
    two.kv_cache_spec_kind = Some("full_attention".to_string());
    apply_events(&[store_event(two)], wpg, &idx_pg, &mut wbpg);
    assert!(!wbpg.promoted_groups.contains(&2));
    assert!(wbpg.promoted_groups.contains(&1));
    apply_cleared(wpg, &idx_pg, &mut wbpg);
    assert!(wbpg.promoted_groups.is_empty());

    // L2.1: Fresh event with 10 > COPIES_CAP duplicates counts all 10 occurrences while clamping copies to 8.
    let idx_raw = KvIndex::chain();
    let wraw = idx_raw.intern_worker("http://raw:8000").unwrap();
    let mut wbraw = WorkerIndexState::default();
    apply_events(
        &[
            main_store_in(0, 1, &TOKENS),
            group_store(1, Some("mamba"), None, &[1; 10]),
            group_store(1, Some("mamba"), None, &[99; 10]),
        ],
        wraw,
        &idx_raw,
        &mut wbraw,
    );
    assert_eq!(
        (wbraw.counters.group_blocks, wbraw.counters.group_unplaced),
        (10, 10)
    );
    assert_eq!(wbraw.group_copies[&(SequenceHash(1), 1)].0.device, 8);
    assert_eq!(wbraw.group_copies[&(SequenceHash(99), 1)].0.device, 8);
}
