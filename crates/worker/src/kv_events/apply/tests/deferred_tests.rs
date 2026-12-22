use kv_index::{request_prefix_hashes, Cap};

use super::*;

fn main_store_event(hash: i64, parent: Option<i64>, tokens: &[u32]) -> KvCacheEvent {
    let mut stored = stored_event(hash, tokens);
    stored.parent_block_hash = parent;
    stored.group_idx = Some(0);
    stored.kv_cache_spec_kind = Some("full_attention".to_string());
    store_event(stored)
}

fn fill_pending_to_cap(
    group: u32,
    kind: &str,
    window: Option<u32>,
    mut from: i64,
    w1: u32,
    indexer: &KvIndex,
    wb: &mut WorkerIndexState<ChainBlockMap>,
) {
    const BATCH: i64 = 1 << 16;
    let view = wb.groups.clone().expect("group view");
    let mut filled = false;
    for _ in 0..64 {
        let waiting = view.pending_blocks();
        let hashes: Vec<i64> = (from..from + BATCH).collect();
        apply_events(
            &[group_store(group, Some(kind), window, &hashes)],
            w1,
            indexer,
            wb,
        );
        from += BATCH;
        if view.pending_blocks() == waiting {
            filled = true;
            break;
        }
    }
    assert!(filled);
}

#[test]
fn deferred_group_stores_and_removals_preserve_relative_order() {
    let indexer = KvIndex::chain();
    let w1 = indexer.intern_worker("http://w1:8000").unwrap();
    let mut wb = WorkerIndexState::default();

    let cleared = || KvCacheEvent {
        event_id: 1,
        data: Some(kv_cache_event::Data::Cleared(KvCacheCleared::default())),
    };

    apply_events(
        &[
            group_store(1, Some("sliding_window"), Some(64), &[1]),
            removal_in(1, 1),
            group_store(1, Some("sliding_window"), Some(64), &[1]),
        ],
        w1,
        &indexer,
        &mut wb,
    );
    let view = wb.groups.clone().expect("the group store makes the view");
    assert_eq!(view.pending_blocks(), 1);
    assert_eq!(wb.counters.group_unplaced, 2);
    assert_eq!(wb.counters.group_removals, 1);

    let prefixes = request_prefix_hashes(&compute_request_content_hashes(&TOKENS, 4));
    apply_events(&[main_store_event(1, None, &TOKENS)], w1, &indexer, &mut wb);
    assert_eq!(view.retained_blocks(), 1);
    assert_eq!(view.cap(&prefixes, 1, 4), Cap { depth: 1, by: None });

    apply_events(&[removal_in(1, 1)], w1, &indexer, &mut wb);
    assert_eq!(view.retained_blocks(), 0);
    assert_eq!(
        view.cap(&prefixes, 1, 4),
        Cap {
            depth: 0,
            by: Some(1)
        }
    );

    apply_events(
        &[
            group_store(1, Some("sliding_window"), Some(64), &[2]),
            main_store_event(2, None, &SECOND),
        ],
        w1,
        &indexer,
        &mut wb,
    );
    assert_eq!(view.retained_blocks(), 1);
    assert_eq!(
        wb.counters.group_unplaced, 2,
        "group store stays deferred after main store in the same batch"
    );

    apply_events(
        &[
            group_store(1, Some("sliding_window"), Some(64), &[3]),
            cleared(),
        ],
        w1,
        &indexer,
        &mut wb,
    );
    assert_eq!(
        (view.pending_blocks(), view.retained_blocks()),
        (0, 0),
        "a clear flushes deferred group events before emptying the view"
    );

    let foreign_cleared = KvCacheEvent {
        event_id: 2,
        data: Some(kv_cache_event::Data::Cleared(KvCacheCleared {
            ownership: Some("kvcr".to_string()),
        })),
    };
    let mut foreign_removal = removed_event(4);
    foreign_removal.group_idx = Some(1);
    foreign_removal.ownership = Some("kvcr".to_string());
    apply_events(
        &[
            group_store(1, Some("sliding_window"), Some(64), &[4]),
            foreign_cleared,
            main_store_event(4, None, &THIRD),
            remove_event(foreign_removal),
        ],
        w1,
        &indexer,
        &mut wb,
    );
    assert_eq!(view.retained_blocks(), 1);
    assert_eq!(wb.counters.group_unplaced, 3);
    assert_eq!(wb.counters.foreign_owner, 2);

    let w2 = indexer.intern_worker("http://w2:8000").unwrap();
    let mut wb2 = WorkerIndexState::default();
    apply_events(
        &[
            window_only_store(0, 1, None, &TOKENS),
            group_store(0, Some("sliding_window"), Some(64), &[2]),
            removal_in(0, 2),
            group_store(0, Some("sliding_window"), Some(64), &[2]),
            removal_in(0, 1),
        ],
        w2,
        &indexer,
        &mut wb2,
    );
    assert_eq!(wb2.blocks.len(), 0);
    assert_eq!(wb2.counters.window_only_removals, 2);
    let view2 = wb2.groups.clone().expect("hybrid view for signal group");
    assert_eq!(view2.pending_blocks(), 1);
    apply_events(
        &[window_only_store(0, 2, None, &SECOND)],
        w2,
        &indexer,
        &mut wb2,
    );
    assert_eq!(view2.retained_blocks(), 1);
    apply_events(&[removal_in(0, 2)], w2, &indexer, &mut wb2);
    assert_eq!(view2.retained_blocks(), 0);
}

#[test]
fn a_restart_over_multiple_signal_groups_refreshes_group_dropped() {
    let indexer = KvIndex::chain();
    let w1 = indexer.intern_worker("http://w1:8000").unwrap();
    let mut wb = WorkerIndexState::default();

    apply_events(
        &[group_store(3, Some("sliding_window"), Some(64), &[999_999])],
        w1,
        &indexer,
        &mut wb,
    );
    apply_events(
        &[
            window_only_store(0, 1, None, &TOKENS),
            window_only_store(2, 2, None, &SECOND),
            group_store(3, Some("sliding_window"), Some(64), &[1]),
        ],
        w1,
        &indexer,
        &mut wb,
    );
    let view = wb.groups.clone().expect("group view");
    assert_eq!(view.retained_blocks(), 1);

    fill_pending_to_cap(
        3,
        "sliding_window",
        Some(64),
        1_000_000,
        w1,
        &indexer,
        &mut wb,
    );
    let dropped = view.dropped_blocks();
    assert_eq!(wb.counters.group_dropped, dropped);

    let mut main = stored_event(10, &THIRD);
    main.group_idx = Some(1);
    main.kv_cache_spec_kind = Some("full_attention".to_string());
    apply_events(&[store_event(main)], w1, &indexer, &mut wb);
    assert!(!view.is_complete());
    assert_eq!(view.dropped_blocks(), dropped + 1);
    assert_eq!(wb.counters.group_dropped, view.dropped_blocks());
}

#[test]
fn pending_group_removal_ahead_of_main_store_matches_split_batches() {
    let prefixes = request_prefix_hashes(&compute_request_content_hashes(&TOKENS, 4));
    let run_case = |setup: &[KvCacheEvent], batch: &[KvCacheEvent], combined: bool| {
        let indexer = KvIndex::chain();
        let w = indexer.intern_worker("http://w:8000").unwrap();
        let mut wb = WorkerIndexState::default();
        if !setup.is_empty() {
            apply_events(setup, w, &indexer, &mut wb);
        }
        if combined {
            apply_events(batch, w, &indexer, &mut wb);
        } else {
            for event in batch {
                apply_events(std::slice::from_ref(event), w, &indexer, &mut wb);
            }
        }
        let view = wb.groups.clone().expect("group view");
        let placed = |idx: u32| {
            view.groups()
                .into_iter()
                .find(|g| g.index == idx)
                .map(|g| g.placed)
        };
        (
            view.pending_blocks(),
            view.retained_blocks(),
            view.cap(&prefixes, 1, 4),
            placed(1),
            placed(2),
            wb.counters.group_blocks,
            wb.counters.group_removals,
            wb.counters.group_unplaced,
        )
    };

    let seed = [group_store(1, Some("sliding_window"), Some(64), &[1])];
    let pending_evict = [removal_in(1, 1), main_store_event(1, None, &TOKENS)];
    let split = run_case(&seed, &pending_evict, false);
    let combined = run_case(&seed, &pending_evict, true);
    assert_eq!(combined, split);
    assert_eq!(
        combined,
        (0, 0, Cap { depth: 1, by: None }, Some(0), None, 0, 1, 1)
    );

    let cross = [
        group_store(2, Some("sliding_window"), Some(64), &[1]),
        removal_in(1, 1),
        main_store_event(1, None, &TOKENS),
    ];
    let split_cross = run_case(&seed, &cross, false);
    let combined_cross = run_case(&seed, &cross, true);
    assert_eq!(combined_cross, split_cross);
    assert_eq!(
        combined_cross,
        (0, 1, Cap { depth: 1, by: None }, Some(0), Some(1), 1, 1, 2)
    );

    let same_batch_evict = [
        group_store(1, Some("sliding_window"), Some(64), &[1]),
        removal_in(1, 1),
        main_store_event(1, None, &TOKENS),
    ];
    let combined_evict = run_case(&[], &same_batch_evict, true);
    assert_eq!(combined_evict, run_case(&[], &same_batch_evict, false));
    assert_eq!(combined_evict.2, Cap { depth: 1, by: None });
    assert_eq!(combined_evict.3, Some(0));

    let placed_then_evicted = [
        group_store(1, Some("sliding_window"), Some(64), &[1]),
        main_store_event(1, None, &TOKENS),
        removal_in(1, 1),
    ];
    let split_placed = run_case(&[], &placed_then_evicted, false);
    let combined_placed = run_case(&[], &placed_then_evicted, true);
    assert_eq!(
        (
            combined_placed.0,
            combined_placed.1,
            combined_placed.2,
            combined_placed.3
        ),
        (
            split_placed.0,
            split_placed.1,
            split_placed.2,
            split_placed.3
        )
    );
    assert_eq!(
        combined_placed.2,
        Cap {
            depth: 0,
            by: Some(1)
        }
    );
    assert_eq!(combined_placed.3, Some(1));
    assert_eq!(combined_placed.7, 0);
}

#[test]
fn deferred_group_store_claims_shared_prefix_before_main_removal() {
    let indexer = KvIndex::chain();
    let w1 = indexer.intern_worker("http://w1:8000").unwrap();
    let mut wb = WorkerIndexState::default();

    let main_remove = |hash: i64| removal_in(0, hash);
    let prefixes = request_prefix_hashes(&compute_request_content_hashes(&TOKENS, 4));

    apply_events(
        &[
            main_store_event(1, None, &TOKENS),
            group_store(1, Some("sliding_window"), Some(64), &[1]),
            main_remove(1),
            main_store_event(2, None, &TOKENS),
        ],
        w1,
        &indexer,
        &mut wb,
    );
    let view = wb.groups.clone().expect("group view");
    assert_eq!(view.retained_blocks(), 1);
    assert_eq!(view.named_blocks(), 2);

    apply_events(
        &[
            group_store(1, Some("sliding_window"), Some(64), &[3]),
            group_store(1, Some("sliding_window"), Some(64), &[2]),
            main_remove(2),
            main_store_event(3, None, &SECOND),
        ],
        w1,
        &indexer,
        &mut wb,
    );
    assert_eq!(view.pending_blocks(), 0);
    assert_eq!(view.retained_blocks(), 2);
    assert_eq!(view.named_blocks(), 3);
    assert_eq!(
        wb.counters.group_unplaced, 0,
        "flushing B before main_remove(B) leaves unrelated C deferred until main_store(C)"
    );

    apply_events(&[removal_in(1, 1)], w1, &indexer, &mut wb);
    assert_eq!(view.retained_blocks(), 2);
    assert_eq!(view.named_blocks(), 2);
    assert_eq!(view.cap(&prefixes, 1, 4), Cap { depth: 1, by: None });

    apply_events(&[removal_in(1, 2)], w1, &indexer, &mut wb);
    assert_eq!(view.retained_blocks(), 1);
    assert_eq!(view.named_blocks(), 1);
    assert_eq!(
        view.cap(&prefixes, 1, 4),
        Cap {
            depth: 0,
            by: Some(1)
        }
    );

    let mut disk_remove = removed_event(4);
    disk_remove.tier = Some(KvCacheTier::Disk as i32);
    let mut foreign_remove = removed_event(4);
    foreign_remove.ownership = Some("kvcr".to_string());
    let mut remote_remove = removed_event(4);
    remote_remove.locality = Some(KvCacheLocality::Remote as i32);
    apply_events(
        &[
            group_store(1, Some("sliding_window"), Some(64), &[4]),
            remove_event(disk_remove),
            remove_event(foreign_remove),
            remove_event(remote_remove),
            main_store_event(4, None, &THIRD),
        ],
        w1,
        &indexer,
        &mut wb,
    );
    assert_eq!(wb.counters.group_unplaced, 0);
    assert_eq!(wb.counters.untracked_tier, 1);
    assert_eq!(wb.counters.foreign_owner, 1);
    assert_eq!(wb.counters.remote, 1);
    assert_eq!(view.retained_blocks(), 2);

    let w2 = indexer.intern_worker("http://w2:8000").unwrap();
    let mut wb2 = WorkerIndexState::default();
    apply_events(
        &[
            group_store(0, Some("sliding_window"), Some(64), &[1]),
            window_only_store(0, 1, None, &TOKENS),
        ],
        w2,
        &indexer,
        &mut wb2,
    );
    apply_events(
        &[
            group_store(1, Some("sliding_window"), Some(64), &[1]),
            removal_in(0, 1),
        ],
        w2,
        &indexer,
        &mut wb2,
    );
    let view2 = wb2.groups.clone().expect("group view");
    assert_eq!(wb2.counters.window_only_removals, 1);
    assert_eq!(view2.pending_blocks(), 0);
    assert_eq!(view2.retained_blocks(), 1);
    assert_eq!(view2.named_blocks(), 1);
}

#[test]
fn group_removal_flushes_other_groups_queued_store_before_dropping_lingering_name() {
    let prefixes = request_prefix_hashes(&compute_request_content_hashes(&TOKENS, 4));
    let setup = [
        main_store_event(2, None, &TOKENS),
        group_store(1, Some("mamba"), None, &[2]),
        removal_in(0, 2),
        main_store_event(1, None, &TOKENS),
        group_store(1, Some("mamba"), None, &[1]),
        group_store(2, Some("mamba"), None, &[1]),
    ];
    let batch = [
        group_store(2, Some("mamba"), None, &[2]),
        removal_in(1, 2),
        removal_in(2, 1),
    ];

    let run = |combined: bool| {
        let indexer = KvIndex::chain();
        let w = indexer.intern_worker("http://w:8000").unwrap();
        let mut wb = WorkerIndexState::default();
        apply_events(&setup, w, &indexer, &mut wb);
        if combined {
            apply_events(&batch, w, &indexer, &mut wb);
        } else {
            for event in &batch {
                apply_events(std::slice::from_ref(event), w, &indexer, &mut wb);
            }
        }
        let view = wb.groups.clone().expect("group view");
        (
            view.pending_blocks(),
            view.retained_blocks(),
            view.named_blocks(),
            view.cap(&prefixes, 1, 4),
        )
    };

    let combined = run(true);
    assert_eq!(combined, run(false));
    assert_eq!(combined, (0, 1, 2, Cap { depth: 1, by: None }));
}

#[test]
fn matching_one_hash_in_multi_block_store_leaves_other_blocks_deferred_at_pending_cap() {
    let both: Vec<u32> = TOKENS.iter().chain(SECOND.iter()).copied().collect();
    let prefixes = request_prefix_hashes(&compute_request_content_hashes(&both, 4));

    for store_hashes in [&[1, 2][..], &[1, 2, 1][..]] {
        let indexer = KvIndex::chain();
        let w = indexer.intern_worker("http://w:8000").unwrap();
        let mut wb = WorkerIndexState::default();
        apply_events(
            &[
                main_store_event(1, None, &TOKENS),
                group_store(1, Some("mamba"), None, &[999_999]),
            ],
            w,
            &indexer,
            &mut wb,
        );
        fill_pending_to_cap(1, "mamba", None, 1_000_000, w, &indexer, &mut wb);
        let view = wb.groups.clone().expect("group view");
        let dropped_before = view.dropped_blocks();

        apply_events(
            &[
                group_store(1, Some("mamba"), None, store_hashes),
                removal_in(1, 1),
                main_store_event(2, Some(1), &SECOND),
            ],
            w,
            &indexer,
            &mut wb,
        );
        assert_eq!(view.dropped_blocks(), dropped_before);
        assert_eq!(wb.counters.group_dropped, dropped_before);
        assert_eq!(view.cap(&prefixes, 2, 4), Cap { depth: 2, by: None });
    }
}

#[test]
fn group_metadata_applies_in_input_order_despite_selective_flushing() {
    let main_chain = || {
        store_event(KvBlocksStored {
            blocks: vec![
                KvBlock {
                    block_hash: 1,
                    token_ids: TOKENS.to_vec(),
                    block_size: 4,
                    ..Default::default()
                },
                KvBlock {
                    block_hash: 2,
                    token_ids: SECOND.to_vec(),
                    block_size: 4,
                    ..Default::default()
                },
            ],
            parent_block_hash: None,
            group_idx: Some(0),
            kv_cache_spec_kind: Some("full_attention".to_string()),
            ..Default::default()
        })
    };
    let both: Vec<u32> = TOKENS.iter().chain(SECOND.iter()).copied().collect();
    let prefixes = request_prefix_hashes(&compute_request_content_hashes(&both, 4));

    for (first_window, second_window, want_cap) in [
        (
            5,
            64,
            Cap {
                depth: 0,
                by: Some(1),
            },
        ),
        (64, 5, Cap { depth: 2, by: None }),
    ] {
        let batch = [
            group_store(1, Some("sliding_window"), Some(first_window), &[2]),
            group_store(1, Some("sliding_window"), Some(second_window), &[1]),
            main_chain(),
            removal_in(1, 1),
        ];
        let run = |combined: bool| {
            let indexer = KvIndex::chain();
            let w = indexer.intern_worker("http://w:8000").unwrap();
            let mut wb = WorkerIndexState::default();
            if combined {
                apply_events(&batch, w, &indexer, &mut wb);
            } else {
                for event in &batch {
                    apply_events(std::slice::from_ref(event), w, &indexer, &mut wb);
                }
            }
            let view = wb.groups.clone().expect("group view");
            let kind = view
                .groups()
                .into_iter()
                .find(|g| g.index == 1)
                .map(|g| g.kind);
            (kind, view.cap(&prefixes, 2, 4))
        };

        let combined = run(true);
        assert_eq!(combined, run(false));
        assert_eq!(
            combined,
            (
                Some(GroupKind::SlidingWindow {
                    window: second_window
                }),
                want_cap
            )
        );
    }
}

#[test]
fn repeated_cross_group_removals_stay_linear_on_queued_hash() {
    const N: usize = 5_000;
    let indexer = KvIndex::chain();
    let w = indexer.intern_worker("http://w:8000").unwrap();
    let mut wb = WorkerIndexState::default();

    let mut batch = Vec::with_capacity(3 * N + 1);
    batch.push(main_store_event(1, None, &TOKENS));
    for _ in 0..N {
        batch.push(group_store(1, Some("mamba"), None, &[1]));
    }
    for _ in 0..N {
        batch.push(group_store(2, Some("mamba"), None, &[1]));
        batch.push(removal_in(2, 1));
    }

    apply_events(&batch, w, &indexer, &mut wb);
    let view = wb.groups.clone().expect("group view");
    let prefixes = request_prefix_hashes(&compute_request_content_hashes(&TOKENS, 4));
    assert_eq!(wb.counters.group_stores, (2 * N) as u64);
    assert_eq!(wb.counters.group_removals, N as u64);
    assert_eq!(view.retained_blocks(), 1);
    assert_eq!(
        view.cap(&prefixes, 1, 4),
        Cap {
            depth: 0,
            by: Some(2)
        }
    );

    for _ in 0..(COPIES_CAP - 1) {
        apply_events(&[removal_in(1, 1)], w, &indexer, &mut wb);
        assert_eq!(view.retained_blocks(), 1);
    }
    apply_events(&[removal_in(1, 1)], w, &indexer, &mut wb);
    assert_eq!(view.retained_blocks(), 0);
}

#[test]
fn direct_apply_event_and_filtered_group_stores_update_counters() {
    let indexer = KvIndex::chain();
    let w1 = indexer.intern_worker("http://w1:8000").unwrap();
    let mut wb = WorkerIndexState::default();

    let mut direct = group_store(1, Some("mamba"), None, &[1]);
    if let Some(kv_cache_event::Data::Stored(stored)) = &mut direct.data {
        stored.blocks[0].block_size = 32;
    }
    apply_event(&direct, w1, &indexer, &mut wb);
    let view = wb.groups.clone().expect("group view");
    assert_eq!(wb.counters.group_stores, 1);
    assert_eq!(wb.counters.group_unplaced, 1);
    assert_eq!(view.pending_blocks(), 1);

    let wide: Vec<u32> = (0..32).collect();
    let mut main = stored_width(1, 32, &wide, None);
    main.group_idx = Some(0);
    main.kv_cache_spec_kind = Some("full_attention".to_string());
    apply_event(&store_event(main), w1, &indexer, &mut wb);
    assert_eq!(wb.counters.group_blocks, 1);
    assert_eq!(view.retained_blocks(), 1);

    let mut disk = group_store(1, Some("mamba"), None, &[2]);
    if let Some(kv_cache_event::Data::Stored(stored)) = &mut disk.data {
        stored.tier = Some(KvCacheTier::Disk as i32);
        stored.blocks[0].block_size = 32;
    }
    apply_events(&[disk], w1, &indexer, &mut wb);
    assert_eq!(wb.counters.untracked_tier, 1);
    assert_eq!(wb.counters.group_stores, 1);

    apply_events(
        &[group_store(1, Some("mamba"), None, &[3])],
        w1,
        &indexer,
        &mut wb,
    );
    assert_eq!(wb.counters.sub_block_stores, 1);
    assert_eq!(wb.counters.sub_block_blocks, 1);
    assert_eq!(wb.counters.group_stores, 1);
}

#[test]
fn flushing_mixed_groups_places_each_mask_and_counts_placed_blocks() {
    let indexer = KvIndex::chain();
    let w1 = indexer.intern_worker("http://w1:8000").unwrap();
    let mut wb = WorkerIndexState::default();

    apply_events(
        &[
            main_store_event(1, None, &TOKENS),
            group_store(1, Some("mamba"), None, &[1]),
            group_store(2, Some("mamba"), None, &[1]),
        ],
        w1,
        &indexer,
        &mut wb,
    );
    let view = wb.groups.clone().expect("group view");
    let prefixes = request_prefix_hashes(&compute_request_content_hashes(&TOKENS, 4));
    assert_eq!(wb.counters.group_blocks, 2);
    assert_eq!(view.cap(&prefixes, 1, 4), Cap { depth: 1, by: None });

    apply_events(&[removal_in(1, 1)], w1, &indexer, &mut wb);
    assert_eq!(view.retained_blocks(), 1);
    assert_eq!(
        view.cap(&prefixes, 1, 4),
        Cap {
            depth: 0,
            by: Some(1)
        }
    );
    apply_events(&[removal_in(2, 1)], w1, &indexer, &mut wb);
    assert_eq!(view.retained_blocks(), 0);
}
