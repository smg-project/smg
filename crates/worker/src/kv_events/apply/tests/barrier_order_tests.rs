use kv_index::{request_prefix_hashes, Cap};

use super::*;

fn main_store_event(hash: i64, parent: Option<i64>, tokens: &[u32]) -> KvCacheEvent {
    let mut stored = stored_event(hash, tokens);
    stored.parent_block_hash = parent;
    stored.group_idx = Some(0);
    stored.kv_cache_spec_kind = Some("full_attention".to_string());
    store_event(stored)
}

fn full_group_store(group: u32, hash: i64, parent: Option<i64>, tokens: &[u32]) -> KvCacheEvent {
    let mut stored = stored_event(hash, tokens);
    stored.parent_block_hash = parent;
    stored.group_idx = Some(group);
    stored.kv_cache_spec_kind = Some("full_attention".to_string());
    store_event(stored)
}

fn cleared_event(ownership: Option<&str>) -> KvCacheEvent {
    KvCacheEvent {
        event_id: 1,
        data: Some(kv_cache_event::Data::Cleared(KvCacheCleared {
            ownership: ownership.map(str::to_string),
        })),
    }
}

fn group_store_width(group: u32, kind: &str, width: i32, hashes: &[i64]) -> KvCacheEvent {
    let mut event = group_store(group, Some(kind), None, hashes);
    if let Some(kv_cache_event::Data::Stored(stored)) = &mut event.data {
        for block in &mut stored.blocks {
            block.block_size = width;
        }
    }
    event
}

fn main_store_width(group: u32, hash: i64, width: i32, tokens: &[u32]) -> KvCacheEvent {
    let mut stored = stored_width(hash, width, tokens, None);
    stored.group_idx = Some(group);
    stored.kv_cache_spec_kind = Some("full_attention".to_string());
    store_event(stored)
}

fn fill_pending_to_cap(
    group: u32,
    kind: &str,
    window: Option<u32>,
    mut from: i64,
    worker: u32,
    indexer: &KvIndex,
    wb: &mut WorkerIndexState<ChainBlockMap>,
) {
    const CHUNK: i64 = 1 << 16;
    let view = wb.groups.clone().expect("group view");
    let mut filled = false;
    for _ in 0..64 {
        let before = view.pending_blocks();
        let hashes: Vec<i64> = (from..from + CHUNK).collect();
        apply_events(
            &[group_store(group, Some(kind), window, &hashes)],
            worker,
            indexer,
            wb,
        );
        from += CHUNK;
        if view.pending_blocks() == before {
            filled = true;
            break;
        }
    }
    assert!(filled);
}

fn worker_at_pending_cap(
    setup: &[KvCacheEvent],
    one_free: bool,
) -> (KvIndex, u32, WorkerIndexState<ChainBlockMap>) {
    let indexer = KvIndex::chain();
    let worker = indexer.intern_worker("http://w:8000").unwrap();
    let mut wb = WorkerIndexState::default();
    if !setup.is_empty() {
        apply_events(setup, worker, &indexer, &mut wb);
    }
    apply_events(
        &[group_store(1, Some("mamba"), None, &[1_000_000])],
        worker,
        &indexer,
        &mut wb,
    );
    fill_pending_to_cap(1, "mamba", None, 1_000_001, worker, &indexer, &mut wb);
    if one_free {
        apply_events(&[removal_in(1, 1_000_000)], worker, &indexer, &mut wb);
    }
    (indexer, worker, wb)
}

fn apply_whole_or_split(
    batch: &[KvCacheEvent],
    combined: bool,
    worker: u32,
    indexer: &KvIndex,
    wb: &mut WorkerIndexState<ChainBlockMap>,
) {
    if combined {
        apply_events(batch, worker, indexer, wb);
    } else {
        for event in batch {
            apply_events(std::slice::from_ref(event), worker, indexer, wb);
        }
    }
}

#[test]
fn same_run_group_store_places_directly_at_pending_cap_and_across_foreign_clear() {
    let both: Vec<u32> = TOKENS.iter().chain(SECOND.iter()).copied().collect();
    let prefixes = request_prefix_hashes(&compute_request_content_hashes(&both, 4));
    let setup = [
        main_store_event(1, None, &TOKENS),
        group_store(1, Some("mamba"), None, &[1]),
    ];
    let (indexer, worker, mut wb) = worker_at_pending_cap(&setup, false);
    let view = wb.groups.clone().expect("group view");
    let dropped0 = view.dropped_blocks();
    let unplaced0 = wb.counters.group_unplaced;

    apply_events(
        &[
            group_store(1, Some("mamba"), None, &[2]),
            cleared_event(Some("kvcr")),
            main_store_event(2, Some(1), &SECOND),
        ],
        worker,
        &indexer,
        &mut wb,
    );
    assert_eq!(view.dropped_blocks(), dropped0);
    assert_eq!(wb.counters.group_unplaced, unplaced0);
    assert_eq!(wb.counters.foreign_owner, 1);
    assert_eq!(view.cap(&prefixes, 2, 4), Cap { depth: 2, by: None });

    // An owned clear flushes deferred group stores before emptying the view.
    let unplaced_before_clear = wb.counters.group_unplaced;
    apply_events(
        &[
            group_store(1, Some("mamba"), None, &[30]),
            cleared_event(None),
        ],
        worker,
        &indexer,
        &mut wb,
    );
    assert_eq!(view.pending_blocks(), 0);
    assert_eq!(view.retained_blocks(), 0);
    assert_eq!(wb.counters.group_unplaced, unplaced_before_clear + 1);
}

#[test]
fn pending_group_handoff_preserves_slot_at_pending_cap() {
    let prefixes_b = request_prefix_hashes(&compute_request_content_hashes(&TOKENS, 4));
    let prefixes_c = request_prefix_hashes(&compute_request_content_hashes(&SECOND, 4));

    for with_trailing_main in [false, true] {
        let run = |combined: bool| {
            let (indexer, worker, mut wb) = worker_at_pending_cap(&[], false);
            let view = wb.groups.clone().expect("group view");
            let dropped0 = view.dropped_blocks();
            let mut batch = vec![
                group_store(2, Some("mamba"), None, &[1_000_000]),
                removal_in(1, 1_000_000),
                group_store(2, Some("mamba"), None, &[2_500_000]),
                group_store(2, Some("mamba"), None, &[2_500_000]),
                removal_in(2, 2_500_000),
            ];
            if with_trailing_main {
                batch.push(main_store_event(1_000_000, Some(999), &TOKENS));
            }
            apply_whole_or_split(&batch, combined, worker, &indexer, &mut wb);
            let dropped_delta = view.dropped_blocks() - dropped0;
            apply_events(
                &[
                    main_store_event(1_000_000, None, &TOKENS),
                    main_store_event(2_500_000, None, &SECOND),
                ],
                worker,
                &indexer,
                &mut wb,
            );
            (
                dropped_delta,
                view.retained_blocks(),
                view.cap(&prefixes_b, 1, 4),
                view.cap(&prefixes_c, 1, 4),
            )
        };
        let combined = run(true);
        assert_eq!(combined, run(false));
        assert_eq!(
            combined,
            (
                2,
                1,
                Cap { depth: 1, by: None },
                Cap {
                    depth: 0,
                    by: Some(2),
                },
            )
        );
    }
}

#[test]
fn removal_hash_order_does_not_change_capacity_survivors() {
    let prefixes_b = request_prefix_hashes(&compute_request_content_hashes(&TOKENS, 4));
    let prefixes_c = request_prefix_hashes(&compute_request_content_hashes(&SECOND, 4));
    let remove_list = |hashes: &[i64]| {
        let mut removed = removed_event(hashes[0]);
        removed.block_hashes = hashes.to_vec();
        removed.group_idx = Some(1);
        remove_event(removed)
    };

    let run = |order: &[i64], combined: bool| {
        let (indexer, worker, mut wb) = worker_at_pending_cap(&[], true);
        let view = wb.groups.clone().expect("group view");
        let dropped0 = view.dropped_blocks();
        let batch = [
            group_store(1, Some("mamba"), None, &[3_000_000]),
            group_store(1, Some("mamba"), None, &[3_000_000]),
            group_store(1, Some("mamba"), None, &[3_000_000]),
            group_store(1, Some("mamba"), None, &[3_000_001]),
            group_store(1, Some("mamba"), None, &[3_000_001]),
            remove_list(order),
        ];
        apply_whole_or_split(&batch, combined, worker, &indexer, &mut wb);
        let dropped = view.dropped_blocks() - dropped0;
        apply_events(
            &[
                main_store_event(3_000_000, None, &TOKENS),
                main_store_event(3_000_001, None, &SECOND),
            ],
            worker,
            &indexer,
            &mut wb,
        );
        let before = view.cap(&prefixes_b, 1, 4);
        let cap_c = view.cap(&prefixes_c, 1, 4);
        apply_events(&[removal_in(1, 3_000_000)], worker, &indexer, &mut wb);
        let after_one = view.cap(&prefixes_b, 1, 4);
        apply_events(&[removal_in(1, 3_000_000)], worker, &indexer, &mut wb);
        let after_two = view.cap(&prefixes_b, 1, 4);
        (dropped, before, after_one, after_two, cap_c)
    };

    let cb = run(&[3_000_001, 3_000_000], true);
    let bc = run(&[3_000_000, 3_000_001], true);
    let split = run(&[3_000_001, 3_000_000], false);
    assert_eq!(cb, bc);
    assert_eq!(cb, split);
    assert_eq!(
        cb,
        (
            2,
            Cap { depth: 1, by: None },
            Cap { depth: 1, by: None },
            Cap {
                depth: 0,
                by: Some(1),
            },
            Cap {
                depth: 0,
                by: Some(1),
            },
        )
    );
}

#[test]
fn earlier_group_stores_keep_input_order_for_free_pending_slots() {
    let prefixes_b = request_prefix_hashes(&compute_request_content_hashes(&TOKENS, 4));
    let prefixes_c = request_prefix_hashes(&compute_request_content_hashes(&SECOND, 4));

    // Cross-group store order before a multi-hash removal.
    let mut rem_cb = removed_event(4_000_001);
    rem_cb.block_hashes = vec![4_000_001, 4_000_000];
    rem_cb.group_idx = Some(1);
    let cross_batch = [
        group_store(2, Some("mamba"), None, &[4_000_000]),
        group_store(1, Some("mamba"), None, &[4_000_001]),
        group_store(1, Some("mamba"), None, &[4_000_001]),
        group_store(1, Some("mamba"), None, &[4_000_000]),
        remove_event(rem_cb),
    ];
    let run_cross = |combined: bool| {
        let (indexer, worker, mut wb) = worker_at_pending_cap(&[], true);
        let view = wb.groups.clone().expect("group view");
        let dropped0 = view.dropped_blocks();
        apply_whole_or_split(&cross_batch, combined, worker, &indexer, &mut wb);
        let dropped = view.dropped_blocks() - dropped0;
        apply_events(
            &[
                main_store_event(4_000_000, None, &TOKENS),
                main_store_event(4_000_001, None, &SECOND),
            ],
            worker,
            &indexer,
            &mut wb,
        );
        (
            dropped,
            view.cap(&prefixes_b, 1, 4),
            view.cap(&prefixes_c, 1, 4),
        )
    };
    let cross = run_cross(true);
    assert_eq!(cross, run_cross(false));
    assert_eq!(
        cross,
        (
            2,
            Cap { depth: 1, by: None },
            Cap {
                depth: 0,
                by: Some(2),
            },
        )
    );

    // Overflow group store (`group_idx >= 16`, including `>= 64`) never holds back tracked stores.
    for overflow_group in [16u32, 20, 64] {
        let batch = [
            group_store(overflow_group, Some("mamba"), None, &[4_100_000]),
            group_store(1, Some("mamba"), None, &[4_000_000]),
            group_store(1, Some("mamba"), None, &[4_000_001]),
            group_store(1, Some("mamba"), None, &[4_000_001]),
            removal_in(1, 4_000_001),
            main_store_event(4_100_000, None, &THIRD),
        ];
        let run_overflow = |combined: bool| {
            let (indexer, worker, mut wb) = worker_at_pending_cap(&[], true);
            let view = wb.groups.clone().expect("group view");
            let dropped0 = view.dropped_blocks();
            let unplaced0 = wb.counters.group_unplaced;
            apply_whole_or_split(&batch, combined, worker, &indexer, &mut wb);
            let dropped = view.dropped_blocks() - dropped0;
            let unplaced = wb.counters.group_unplaced - unplaced0;
            apply_events(
                &[
                    main_store_event(4_000_000, None, &TOKENS),
                    main_store_event(4_000_001, None, &SECOND),
                ],
                worker,
                &indexer,
                &mut wb,
            );
            (
                dropped,
                unplaced,
                view.cap(&prefixes_b, 1, 4),
                view.cap(&prefixes_c, 1, 4),
            )
        };
        let combined = run_overflow(true);
        assert_eq!(combined, run_overflow(false));
        assert_eq!(
            combined,
            (
                2,
                4,
                Cap { depth: 1, by: None },
                Cap {
                    depth: 0,
                    by: Some(1),
                },
            )
        );
    }
}

#[test]
fn kindless_store_before_removal_and_main_promotion_stays_in_group() {
    // A kindless store before a removal and later full_attention stays in its group.
    let indexer = KvIndex::chain();
    let worker = indexer.intern_worker("http://w1:8000").unwrap();
    let mut wb = WorkerIndexState::default();
    let batch = [
        group_store(1, Some("mamba"), None, &[99]),
        cleared_event(None),
        kindless_store(1, 1, &TOKENS),
        removal_in(1, 1),
        full_group_store(1, 2, None, &SECOND),
    ];
    apply_events(&batch, worker, &indexer, &mut wb);
    assert_eq!(wb.blocks.len(), 1);
    assert!(!wb.blocks.contains_key(SequenceHash::from(1i64)));
    assert!(wb.blocks.contains_key(SequenceHash::from(2i64)));
    assert_eq!(wb.counters.group_removals, 1);

    // Re-stored main block 1 is not evicted by a later group-1 removal before full_attention(1).
    let worker2 = indexer.intern_worker("http://w2:8000").unwrap();
    let mut wb2 = WorkerIndexState::default();
    apply_events(
        &[
            group_store(1, Some("mamba"), None, &[99]),
            cleared_event(None),
            kindless_store(1, 1, &TOKENS),
            removal_in(0, 1),
            main_store_event(1, None, &TOKENS),
            group_store(1, Some("mamba"), None, &[1]),
            removal_in(1, 1),
            full_group_store(1, 2, None, &SECOND),
        ],
        worker2,
        &indexer,
        &mut wb2,
    );
    assert!(wb2.blocks.contains_key(SequenceHash::from(1i64)));
    assert!(wb2.blocks.contains_key(SequenceHash::from(2i64)));
    assert_eq!(wb2.counters.group_removals, 1);
}

#[test]
fn post_clear_non_main_declaration_does_not_redirect_pre_clear_main_eviction() {
    let prefixes_c = request_prefix_hashes(&compute_request_content_hashes(&THIRD, 4));
    let run = |combined: bool| {
        let indexer = KvIndex::chain();
        let worker = indexer.intern_worker("http://w:8000").unwrap();
        let mut wb = WorkerIndexState::default();
        apply_events(
            &[
                main_store_event(1, None, &TOKENS),
                group_store(1, Some("mamba"), None, &[999]),
            ],
            worker,
            &indexer,
            &mut wb,
        );
        let batch = [
            removal_in(0, 1),
            group_store(1, Some("mamba"), None, &[1]),
            cleared_event(None),
            full_group_store(2, 3, None, &THIRD),
            group_store(0, Some("mamba"), None, &[3]),
        ];
        apply_whole_or_split(&batch, combined, worker, &indexer, &mut wb);
        let view = wb.groups.clone().expect("group view");
        let g1_placed = view
            .groups()
            .into_iter()
            .find(|group| group.index == 1)
            .map(|group| group.placed);
        (view.cap(&prefixes_c, 1, 4), g1_placed)
    };
    let combined = run(true);
    assert_eq!(combined, run(false));
    assert_eq!(combined, (Cap { depth: 1, by: None }, Some(0)));
}

#[test]
fn explicit_main_declaration_retires_previous_non_main_routing_cap() {
    let prefixes_b = request_prefix_hashes(&compute_request_content_hashes(&SECOND, 4));
    for (with_clear, combined) in [(true, true), (true, false), (false, true), (false, false)] {
        let indexer = KvIndex::chain();
        let worker = indexer.intern_worker("http://w:8000").unwrap();
        let mut wb = WorkerIndexState::default();
        let mut events = vec![
            main_store_event(1, None, &TOKENS),
            group_store(1, Some("mamba"), None, &[1]),
        ];
        if with_clear {
            events.push(cleared_event(None));
        }
        events.push(full_group_store(1, 2, None, &SECOND));
        apply_whole_or_split(&events, combined, worker, &indexer, &mut wb);
        let view = wb.groups.clone().expect("group view");
        assert_eq!(view.cap(&prefixes_b, 1, 4), Cap { depth: 1, by: None });
        assert!(!wb.shown.knows_group(1));
        assert!(!view.knows(0));
        assert_eq!(
            view.groups()
                .into_iter()
                .find(|group| group.index == 1)
                .map(|group| group.kind),
            Some(GroupKind::Main)
        );
    }

    // Window-only main signal keeps its SlidingWindow kind instead of becoming GroupKind::Main.
    let indexer = KvIndex::chain();
    let worker = indexer.intern_worker("http://w-win:8000").unwrap();
    let mut wb = WorkerIndexState::default();
    apply_events(
        &[
            group_store(0, Some("sliding_window"), Some(64), &[1]),
            window_only_store(0, 1, None, &TOKENS),
        ],
        worker,
        &indexer,
        &mut wb,
    );
    let view = wb.groups.clone().expect("group view");
    assert_eq!(
        view.groups()
            .into_iter()
            .find(|group| group.index == 0)
            .map(|group| group.kind),
        Some(GroupKind::SlidingWindow { window: 64 })
    );
}

#[test]
fn main_removal_forwards_to_group_view_even_after_held_map_empties() {
    struct ClearingRemoveIndex {
        inner: KvIndex,
        clear_on: std::cell::Cell<Option<SequenceHash>>,
    }

    impl BlockIndex for ClearingRemoveIndex {
        type Held = ChainBlockMap;

        fn apply_stored(
            &self,
            worker: u32,
            blocks: &[StoredBlock],
            parent: Option<SequenceHash>,
            held: &mut ChainBlockMap,
        ) -> Result<(), ApplyError> {
            self.inner.apply_stored(worker, blocks, parent, held)
        }

        fn apply_removed(&self, worker: u32, hashes: &[SequenceHash], held: &mut ChainBlockMap) {
            self.inner.apply_removed(worker, hashes, held);
            if self
                .clear_on
                .get()
                .is_some_and(|hash| hashes.contains(&hash))
            {
                self.clear_on.set(None);
                self.inner.apply_cleared(worker, held);
            }
        }

        fn apply_cleared(&self, worker: u32, held: &mut ChainBlockMap) {
            self.inner.apply_cleared(worker, held);
        }

        fn groups(&self, worker: u32) -> Arc<WorkerGroups> {
            BlockIndex::groups(&self.inner, worker)
        }
    }

    let indexer = ClearingRemoveIndex {
        inner: KvIndex::chain(),
        clear_on: std::cell::Cell::new(Some(SequenceHash::from(2i64))),
    };
    let worker = indexer.inner.intern_worker("http://w:8000").unwrap();
    let mut wb = WorkerIndexState::default();
    apply_events(
        &[
            main_store_event(1, None, &TOKENS),
            main_store_event(2, Some(1), &SECOND),
            main_store_event(3, Some(2), &THIRD),
            group_store(1, Some("mamba"), None, &[999]),
        ],
        worker,
        &indexer,
        &mut wb,
    );
    let view = wb.groups.clone().expect("group view");
    apply_events(&[removal_in(0, 2)], worker, &indexer, &mut wb);
    assert_eq!(wb.blocks.len(), 0);
    assert_eq!(view.named_blocks(), 2);
    apply_events(&[removal_in(0, 3)], worker, &indexer, &mut wb);
    assert_eq!(view.named_blocks(), 1);
    apply_events(
        &[group_store(1, Some("mamba"), None, &[3])],
        worker,
        &indexer,
        &mut wb,
    );
    assert_eq!(view.retained_blocks(), 0);
    assert_eq!(view.pending_blocks(), 2);
}

#[test]
fn untracked_disk_overflow_foreign_and_nameless_events_never_flush_same_run_stores() {
    let mut disk_main = stored_width(1, 32, &(0..32).collect::<Vec<_>>(), None);
    disk_main.group_idx = Some(0);
    disk_main.kv_cache_spec_kind = Some("full_attention".to_string());
    disk_main.tier = Some(KvCacheTier::Disk as i32);

    let mut disk_group = group_store_width(1, "mamba", 4, &[77]);
    if let Some(kv_cache_event::Data::Stored(stored)) = &mut disk_group.data {
        stored.tier = Some(KvCacheTier::Disk as i32);
    }

    let mut disk_rem = removed_event(1);
    disk_rem.group_idx = Some(1);
    disk_rem.tier = Some(KvCacheTier::Disk as i32);

    let mut foreign_rem = removed_event(1);
    foreign_rem.group_idx = Some(1);
    foreign_rem.ownership = Some("kvcr".to_string());

    let mut remote_rem = removed_event(1);
    remote_rem.group_idx = Some(1);
    remote_rem.locality = Some(KvCacheLocality::Remote as i32);

    let mut foreign_main = stored_width(1, 32, &(0..32).collect::<Vec<_>>(), None);
    foreign_main.group_idx = Some(1);
    foreign_main.kv_cache_spec_kind = Some("full_attention".to_string());
    foreign_main.ownership = Some("kvcr".to_string());

    let mut nameless = stored_width(99, 32, &(0..32).collect::<Vec<_>>(), None);
    nameless.kv_cache_spec_kind = Some("sliding_window".to_string());

    let no_data = KvCacheEvent {
        event_id: 9,
        data: None,
    };

    // With hash 1 already pending and pending full, none of the no-ops flush G2.store(1) before main(1).
    let (indexer, worker, mut wb) = worker_at_pending_cap(
        &[
            group_store(1, Some("mamba"), None, &[1]),
            group_store(20, Some("mamba"), None, &[99]),
        ],
        false,
    );
    let view = wb.groups.clone().expect("group view");
    let dropped0 = view.dropped_blocks();
    let unplaced0 = wb.counters.group_unplaced;
    apply_events(
        &[
            group_store(2, Some("mamba"), None, &[1]),
            store_event(disk_main),
            disk_group,
            remove_event(disk_rem),
            remove_event(foreign_rem),
            remove_event(remote_rem),
            store_event(foreign_main),
            store_event(nameless),
            removal_in(20, 1),
            no_data,
            main_store_event(1, None, &TOKENS),
        ],
        worker,
        &indexer,
        &mut wb,
    );
    let g2 = view
        .groups()
        .into_iter()
        .find(|group| group.index == 2)
        .expect("group 2");
    assert_eq!((g2.placed, g2.unplaced), (1, 0));
    assert_eq!(view.dropped_blocks(), dropped0);
    assert_eq!(wb.counters.group_unplaced, unplaced0);
    assert_eq!(wb.counters.untracked_tier, 3);
    assert_eq!(wb.counters.foreign_owner, 2);
    assert_eq!(wb.counters.remote, 1);
    assert_eq!(wb.counters.group_nameless, 1);
    assert_eq!(wb.counters.group_removals, 1);

    // An overflow group that is STILL a MainSignal is NOT a no-op removal: it must flush
    // `group_store(1, &[1])` before evicting main block 1 so hash 1 lingers (retained == 1).
    let worker2 = indexer.intern_worker("http://w-ovsig:8000").unwrap();
    let mut wb2 = WorkerIndexState::default();
    apply_events(
        &[
            window_only_store(20, 1, None, &TOKENS),
            group_store(20, Some("sliding_window"), Some(64), &[99]),
        ],
        worker2,
        &indexer,
        &mut wb2,
    );
    let batch = [group_store(1, Some("mamba"), None, &[1]), removal_in(20, 1)];
    apply_events(&batch, worker2, &indexer, &mut wb2);
    let view2 = wb2.groups.clone().expect("view2");
    assert_eq!(wb2.blocks.len(), 0);
    assert_eq!(view2.retained_blocks(), 1);
    assert_eq!(view2.pending_blocks(), 0);
}

#[test]
fn sub_block_main_store_and_already_sub_block_group_store_respect_width_barriers() {
    let wide16: Vec<u32> = (0..16).collect();
    let wide32: Vec<u32> = (0..32).collect();

    // Sub-block main store (w=4 < 32) does not hold back earlier group stores at 1 free slot.
    let sub_batch = [
        group_store_width(1, "mamba", 32, &[4_500_000]),
        group_store_width(1, "mamba", 32, &[4_500_001]),
        group_store_width(1, "mamba", 32, &[4_500_001]),
        removal_in(1, 4_500_001),
        main_store_width(0, 4_500_000, 4, &TOKENS),
    ];
    let run_sub = |combined: bool| {
        let (indexer, worker, mut wb) = worker_at_pending_cap(&[], true);
        apply_events(
            &[main_store_width(0, 1, 32, &wide32)],
            worker,
            &indexer,
            &mut wb,
        );
        let view = wb.groups.clone().expect("group view");
        let dropped0 = view.dropped_blocks();
        apply_whole_or_split(&sub_batch, combined, worker, &indexer, &mut wb);
        view.dropped_blocks() - dropped0
    };
    assert_eq!(run_sub(true), run_sub(false));
    assert_eq!(run_sub(true), 2);

    // Already-sub-block group store (w=4 < record 16) runs immediately and does not cause a
    // wider main store (w=32) to flush a sibling w=32 group store into full pending.
    let (indexer, worker, mut wb) = worker_at_pending_cap(&[], false);
    apply_events(
        &[main_store_width(0, 1, 16, &wide16)],
        worker,
        &indexer,
        &mut wb,
    );
    let view = wb.groups.clone().expect("group view");
    let dropped0 = view.dropped_blocks();
    apply_events(
        &[
            group_store_width(1, "mamba", 32, &[2]),
            group_store_width(1, "mamba", 4, &[3]),
            main_store_width(0, 2, 32, &wide32),
        ],
        worker,
        &indexer,
        &mut wb,
    );
    assert_eq!(view.dropped_blocks(), dropped0);
    assert_eq!(view.retained_blocks(), 1);
    assert_eq!(wb.counters.sub_block_stores, 1);

    // Zero-width deferred store (`narrowest == 0`) is NOT flushed by a wider main store.
    let wide32_other: Vec<u32> = (100..132).collect();
    let dropped1 = view.dropped_blocks();
    apply_events(
        &[
            group_store_width(1, "mamba", 0, &[4]),
            main_store_width(0, 4, 32, &wide32_other),
        ],
        worker,
        &indexer,
        &mut wb,
    );
    assert_eq!(view.dropped_blocks(), dropped1);
    assert_eq!(view.retained_blocks(), 2);
}

#[test]
fn wider_main_store_flushes_narrower_deferred_group_stores_first() {
    let wide16: Vec<u32> = (0..16).collect();
    let wide32: Vec<u32> = (0..32).collect();

    // Deferred stores [w=16, w=4] track narrowest=4 and flush before main(w=16), matching split.
    let batch = [
        group_store_width(1, "mamba", 16, &[1]),
        group_store_width(2, "mamba", 4, &[2]),
        main_store_width(0, 3, 16, &wide16),
    ];
    let run = |combined: bool| {
        let indexer = KvIndex::chain();
        let worker = indexer.intern_worker("http://w:8000").unwrap();
        let mut wb = WorkerIndexState::default();
        apply_whole_or_split(&batch, combined, worker, &indexer, &mut wb);
        let view = wb.groups.clone().expect("group view");
        (
            wb.counters.sub_block_stores,
            wb.counters.group_stores,
            view.pending_blocks(),
            view.knows(2),
        )
    };
    let combined = run(true);
    assert_eq!(combined, run(false));
    assert_eq!(combined, (0, 2, 2, true));

    // Same-width store (w=32 == main w=32) is NOT flushed early at PENDING_CAP.
    let (indexer, worker, mut wb) = worker_at_pending_cap(&[], false);
    let view = wb.groups.clone().expect("group view");
    let dropped0 = view.dropped_blocks();
    apply_events(
        &[
            group_store_width(1, "mamba", 32, &[10]),
            main_store_width(0, 10, 32, &wide32),
        ],
        worker,
        &indexer,
        &mut wb,
    );
    assert_eq!(view.dropped_blocks(), dropped0);
    assert_eq!(view.retained_blocks(), 1);
}

#[test]
fn restart_preserves_preexisting_pending_handoff_at_pending_cap() {
    let prefixes = request_prefix_hashes(&compute_request_content_hashes(&TOKENS, 4));
    let cap_ix = EmptyingCapIndex {
        inner: KvIndex::chain(),
        empty_next: std::cell::Cell::new(false),
    };
    let worker = cap_ix.inner.intern_worker("http://w-restart:8000").unwrap();
    let mut wb = WorkerIndexState::default();
    apply_events(
        &[
            main_store_event(10, None, &TOKENS),
            group_store(1, Some("mamba"), None, &[1_000_000]),
        ],
        worker,
        &cap_ix,
        &mut wb,
    );
    fill_pending_to_cap(1, "mamba", None, 1_000_001, worker, &cap_ix.inner, &mut wb);
    let view = wb.groups.clone().expect("group view");

    cap_ix.empty_next.set(true);
    apply_events(
        &[main_store_event(40, None, &TOKENS)],
        worker,
        &cap_ix,
        &mut wb,
    );
    let dropped0 = view.dropped_blocks();

    let batch = [
        group_store(2, Some("mamba"), None, &[1_000_002]),
        removal_in(1, 1_000_002),
        group_store(2, Some("mamba"), None, &[2_900_001]),
        group_store(2, Some("mamba"), None, &[2_900_001]),
        removal_in(2, 2_900_001),
        main_store_event(1_000_002, Some(999), &TOKENS),
    ];
    apply_events(&batch, worker, &cap_ix, &mut wb);
    assert_eq!(view.dropped_blocks() - dropped0, 2);
    apply_events(
        &[main_store_event(1_000_002, None, &TOKENS)],
        worker,
        &cap_ix,
        &mut wb,
    );
    assert_eq!(view.cap(&prefixes, 1, 4), Cap { depth: 1, by: None });
}

#[test]
fn emptying_cap_refusal_flushes_deferred_group_stores_before_restarting_view() {
    let run = |combined: bool| {
        let cap_ix = EmptyingCapIndex {
            inner: KvIndex::chain(),
            empty_next: std::cell::Cell::new(false),
        };
        let worker = cap_ix.inner.intern_worker("http://w-cap:8000").unwrap();
        let mut wb = WorkerIndexState::default();
        apply_events(
            &[
                main_store_event(2, None, &TOKENS),
                group_store(1, Some("mamba"), None, &[999]),
            ],
            worker,
            &cap_ix,
            &mut wb,
        );
        cap_ix.empty_next.set(true);
        let batch = [
            group_store(2, Some("mamba"), None, &[99, 2]),
            main_store_event(99, None, &SECOND),
        ];
        if combined {
            apply_events(&batch, worker, &cap_ix, &mut wb);
        } else {
            for event in &batch {
                apply_events(std::slice::from_ref(event), worker, &cap_ix, &mut wb);
            }
        }
        let view = wb.groups.clone().expect("group view");
        let g2_placed = view
            .groups()
            .into_iter()
            .find(|group| group.index == 2)
            .map(|group| group.placed);
        (view.pending_blocks(), g2_placed)
    };
    let combined = run(true);
    assert_eq!(combined, run(false));
    assert_eq!(combined, (3, Some(1)));
}

#[test]
fn re_shown_non_main_group_in_same_run_classifies_later_kindless_store_and_role_barrier() {
    let batch = [
        full_group_store(1, 1, None, &TOKENS),
        group_store(1, Some("mamba"), None, &[2]),
        kindless_store(1, 3, &SECOND),
        full_group_store(1, 4, None, &THIRD),
    ];
    let run = |combined: bool| {
        let indexer = KvIndex::chain();
        let worker = indexer.intern_worker("http://w-reshow:8000").unwrap();
        let mut wb = WorkerIndexState::default();
        apply_whole_or_split(&batch, combined, worker, &indexer, &mut wb);
        let view = wb.groups.clone().expect("group view");
        let mut held = wb.blocks.hashes();
        held.sort_unstable();
        (
            held,
            wb.shown.knows_group(1),
            view.pending_blocks(),
            view.groups()
                .into_iter()
                .find(|group| group.index == 1)
                .map(|group| group.kind),
        )
    };
    let combined = run(true);
    assert_eq!(combined, run(false));
    assert_eq!(
        combined,
        (
            vec![SequenceHash::from(1i64), SequenceHash::from(4i64)],
            false,
            2,
            Some(GroupKind::Main),
        )
    );
}

#[test]
fn restart_over_multiple_signal_groups_refreshes_group_dropped() {
    let indexer = KvIndex::chain();
    let worker = indexer.intern_worker("http://w-multi:8000").unwrap();
    let mut wb = WorkerIndexState::default();
    apply_events(
        &[group_store(3, Some("sliding_window"), Some(64), &[999_999])],
        worker,
        &indexer,
        &mut wb,
    );
    apply_events(
        &[
            window_only_store(0, 1, None, &TOKENS),
            window_only_store(2, 2, None, &SECOND),
            group_store(3, Some("sliding_window"), Some(64), &[1]),
        ],
        worker,
        &indexer,
        &mut wb,
    );
    let view = wb.groups.clone().expect("group view");
    fill_pending_to_cap(
        3,
        "sliding_window",
        Some(64),
        1_000_000,
        worker,
        &indexer,
        &mut wb,
    );
    let dropped0 = view.dropped_blocks();
    apply_events(
        &[full_group_store(1, 10, None, &THIRD)],
        worker,
        &indexer,
        &mut wb,
    );
    assert!(!view.is_complete());
    assert_eq!(view.dropped_blocks(), dropped0 + 1);
    assert_eq!(wb.counters.group_dropped, view.dropped_blocks());
}

#[test]
fn overflow_group_stores_and_empty_removals_do_not_trigger_barriers_at_pending_cap() {
    let w16: Vec<u32> = (0..16).collect();
    let (indexer, worker, mut wb) = worker_at_pending_cap(
        &[
            main_store_event(10, None, &TOKENS),
            group_store_width(20, "mamba", 4, &[99]),
        ],
        false,
    );
    let view = wb.groups.clone().expect("group view");
    let dropped0 = view.dropped_blocks();

    // Wider explicit overflow non-main store (09b) must not flush narrower deferred group store.
    apply_events(
        &[
            group_store_width(1, "mamba", 4, &[1]),
            group_store_width(20, "mamba", 16, &[99]),
            main_store_event(1, None, &SECOND),
        ],
        worker,
        &indexer,
        &mut wb,
    );
    assert_eq!(view.dropped_blocks(), dropped0);
    assert_eq!(view.retained_blocks(), 1);

    // Wider kindless store of a known overflow non-main group (09c) must not flush either.
    let mut ov_kindless = group_store(20, None, None, &[99]);
    if let Some(kv_cache_event::Data::Stored(stored)) = &mut ov_kindless.data {
        stored.blocks[0].block_size = 16;
    }
    apply_events(
        &[
            group_store_width(1, "mamba", 4, &[2]),
            ov_kindless,
            main_store_event(2, None, &THIRD),
        ],
        worker,
        &indexer,
        &mut wb,
    );
    assert_eq!(view.dropped_blocks(), dropped0);
    assert_eq!(view.retained_blocks(), 2);

    // An empty removal (11) removes nothing and must not flush same-run group stores.
    let empty_rem = remove_event(KvBlocksRemoved {
        block_hashes: Vec::new(),
        group_idx: Some(1),
        ..Default::default()
    });
    apply_events(
        &[
            group_store_width(1, "mamba", 4, &[3]),
            empty_rem,
            main_store_event(3, None, &[41, 42, 43, 44]),
        ],
        worker,
        &indexer,
        &mut wb,
    );
    assert_eq!(view.dropped_blocks(), dropped0);
    assert_eq!(view.retained_blocks(), 3);

    // Contrast: an overflow MainSignal store IS a main store and still flushes narrower stores.
    let worker2 = indexer.intern_worker("http://w-ovsig-w:8000").unwrap();
    let mut wb2 = WorkerIndexState::default();
    apply_events(
        &[window_only_store(20, 10, None, &TOKENS)],
        worker2,
        &indexer,
        &mut wb2,
    );
    let mut ov_sig = stored_width(2, 16, &w16, None);
    ov_sig.group_idx = Some(20);
    ov_sig.kv_cache_spec_kind = Some("sliding_window".to_string());
    ov_sig.kv_cache_spec_sliding_window = Some(64);
    apply_events(
        &[group_store_width(1, "mamba", 4, &[1]), store_event(ov_sig)],
        worker2,
        &indexer,
        &mut wb2,
    );
    assert_eq!(wb2.counters.sub_block_stores, 0);
    assert_eq!(wb2.groups.as_ref().expect("view2").pending_blocks(), 1);
}

#[test]
fn narrower_overflow_group_store_does_not_shrink_deferred_width_at_pending_cap() {
    let w16: Vec<u32> = (0..16).collect();
    let (indexer, worker, mut wb) = worker_at_pending_cap(
        &[
            main_store_event(10, None, &TOKENS),
            group_store_width(20, "mamba", 4, &[99]),
        ],
        false,
    );
    let view = wb.groups.clone().expect("group view");
    let dropped0 = view.dropped_blocks();

    apply_events(
        &[
            group_store_width(1, "mamba", 16, &[1]),
            group_store_width(20, "mamba", 4, &[99]),
            main_store_width(0, 1, 16, &w16),
        ],
        worker,
        &indexer,
        &mut wb,
    );
    assert_eq!(view.dropped_blocks(), dropped0);
    assert_eq!(view.retained_blocks(), 1);
}

#[test]
fn flush_resets_deferred_narrowest_before_later_wider_run_at_pending_cap() {
    let w16: Vec<u32> = (0..16).collect();
    let (indexer, worker, mut wb) = worker_at_pending_cap(&[], false);
    let view = wb.groups.clone().expect("group view");
    let dropped0 = view.dropped_blocks();

    apply_events(
        &[
            group_store_width(1, "mamba", 4, &[99]),
            removal_in(1, 99),
            group_store_width(1, "mamba", 16, &[1]),
            main_store_width(0, 1, 16, &w16),
        ],
        worker,
        &indexer,
        &mut wb,
    );
    assert_eq!(view.dropped_blocks(), dropped0 + 1);
    assert_eq!(view.retained_blocks(), 1);
}

#[test]
fn narrower_untracked_tier_group_store_does_not_shrink_deferred_width_at_pending_cap() {
    let w16: Vec<u32> = (0..16).collect();
    let (indexer, worker, mut wb) = worker_at_pending_cap(&[], false);
    let view = wb.groups.clone().expect("group view");
    let dropped0 = view.dropped_blocks();

    let mut disk_narrow = group_store_width(1, "mamba", 4, &[88]);
    if let Some(kv_cache_event::Data::Stored(stored)) = &mut disk_narrow.data {
        stored.tier = Some(KvCacheTier::Disk as i32);
    }
    apply_events(
        &[
            group_store_width(1, "mamba", 16, &[2]),
            disk_narrow,
            main_store_width(0, 2, 16, &w16),
        ],
        worker,
        &indexer,
        &mut wb,
    );
    assert_eq!(view.dropped_blocks(), dropped0);
    assert_eq!(view.retained_blocks(), 1);
    assert_eq!(wb.counters.untracked_tier, 1);
}

#[test]
fn mid_run_main_store_freeing_pending_slot_keeps_earlier_deferred_store_in_order() {
    let w16_a: Vec<u32> = (0..16).collect();
    let w16_b: Vec<u32> = (100..116).collect();

    let run = |combined: bool| {
        let indexer = KvIndex::chain();
        let worker = indexer.intern_worker("http://w-slot:8000").unwrap();
        let mut wb = WorkerIndexState::default();
        apply_events(
            &[
                main_store_width(0, 500, 16, &w16_a),
                group_store_width(1, "mamba", 16, &[1]),
            ],
            worker,
            &indexer,
            &mut wb,
        );
        let view = wb.groups.clone().expect("group view");
        const CHUNK: i64 = 1 << 16;
        let mut from = 1_000_000i64;
        for _ in 0..64 {
            let before = view.pending_blocks();
            let hashes: Vec<i64> = (from..from + CHUNK).collect();
            let mut fill = group_store(1, Some("mamba"), None, &hashes);
            if let Some(kv_cache_event::Data::Stored(stored)) = &mut fill.data {
                for block in &mut stored.blocks {
                    block.block_size = 16;
                }
            }
            apply_events(&[fill], worker, &indexer, &mut wb);
            from += CHUNK;
            if view.pending_blocks() == before {
                break;
            }
        }
        let dropped0 = view.dropped_blocks();

        let batch = [
            group_store_width(1, "mamba", 16, &[2]),
            main_store_width(0, 1, 16, &w16_b),
            group_store_width(1, "mamba", 16, &[3]),
            group_store_width(1, "mamba", 16, &[3]),
            group_store_width(1, "mamba", 16, &[3]),
        ];
        apply_whole_or_split(&batch, combined, worker, &indexer, &mut wb);
        let dropped = view.dropped_blocks() - dropped0;
        let promoted_two = view.main_stored(None, &[(SequenceHash::from(2i64), ContentHash(202))]);
        let promoted_three =
            view.main_stored(None, &[(SequenceHash::from(3i64), ContentHash(203))]);
        (dropped, promoted_two, promoted_three)
    };

    // Under the barrier-run rule M0(1) runs ahead of the deferred stores, freeing 1's slot for
    // earlier G1(2) while all three later G1(3) stores drop.
    assert_eq!(run(true), (3, 1, 0));
    // Strict one-by-one drops G1(2) before M0(1) frees the slot, then admits all three G1(3).
    assert_eq!(run(false), (1, 0, 1));
}

#[test]
fn restart_waiting_group_learned_before_deferred_store_on_same_run_promotion() {
    let prefixes_three = request_prefix_hashes(&compute_request_content_hashes(&THIRD, 4));
    let batch = [
        group_store(1, Some("mamba"), None, &[1]),
        main_store_event(2, None, &SECOND),
        main_store_event(1, None, &TOKENS),
        group_store(2, Some("sliding_window"), Some(64), &[9]),
        main_store_event(3, None, &THIRD),
    ];

    let run = |combined: bool| {
        let indexer = KvIndex::chain();
        let worker = indexer.intern_worker("http://w-tie:8000").unwrap();
        let mut wb = WorkerIndexState::default();
        apply_events(
            &[window_only_store(2, 2, None, &TOKENS)],
            worker,
            &indexer,
            &mut wb,
        );
        if combined {
            apply_events(&batch, worker, &indexer, &mut wb);
        } else {
            let (restarted, _) = wb.shown.show_batch(&batch);
            if let Some((group, count)) = restarted {
                main_group_shown(worker, &indexer, &mut wb, group, count);
            }
            for event in &batch {
                apply_event(event, worker, &indexer, &mut wb);
            }
        }
        wb.groups
            .as_ref()
            .expect("group view")
            .cap(&prefixes_three, 1, 4)
    };

    // Both give depth 0; under the barrier-run rule M0(2) promotes waiting group 2 ahead of
    // deferred G1(1), learning group 2 first (`by: Some(2)` vs one-by-one's `by: Some(1)`).
    assert_eq!(
        run(true),
        Cap {
            depth: 0,
            by: Some(2)
        }
    );
    assert_eq!(
        run(false),
        Cap {
            depth: 0,
            by: Some(1)
        }
    );
}

#[test]
fn evicted_pending_group_copy_does_not_survive_final_removal() {
    let prefixes = request_prefix_hashes(&compute_request_content_hashes(&SECOND, 4));
    for separator in [removal_in(1, 50), cleared_event(None)] {
        let indexer = KvIndex::chain();
        let worker = indexer.intern_worker("http://w-phantom:8000").unwrap();
        let mut wb = WorkerIndexState::default();
        apply_events(
            &[
                main_store_event(1, None, &TOKENS),
                group_store(1, Some("mamba"), None, &[999]),
            ],
            worker,
            &indexer,
            &mut wb,
        );
        apply_events(
            &[
                group_store(1, Some("mamba"), None, &[50]),
                separator,
                group_store(1, Some("mamba"), None, &[50]),
            ],
            worker,
            &indexer,
            &mut wb,
        );
        apply_events(
            &[main_store_event(50, None, &SECOND)],
            worker,
            &indexer,
            &mut wb,
        );
        apply_events(&[removal_in(1, 50)], worker, &indexer, &mut wb);
        let view = wb.groups.clone().expect("group view");
        assert_eq!(view.retained_blocks(), 0);
        assert_eq!(
            view.cap(&prefixes, 1, 4),
            Cap {
                depth: 0,
                by: Some(1)
            }
        );
    }
}

#[test]
fn waiting_signal_group_promoted_to_main_retires_unknown_view_kind() {
    let indexer = KvIndex::chain();
    let worker = indexer.intern_worker("http://w-sig-retire:8000").unwrap();
    let mut wb = WorkerIndexState::default();
    apply_events(
        &[
            group_store(2, Some("sliding_window"), Some(64), &[3]),
            window_only_store(1, 2, None, &SECOND),
        ],
        worker,
        &indexer,
        &mut wb,
    );
    apply_events(
        &[
            full_group_store(1, 2, None, &SECOND),
            full_group_store(1, 1, None, &TOKENS),
        ],
        worker,
        &indexer,
        &mut wb,
    );
    let view = wb.groups.clone().expect("group view");
    assert_eq!(
        view.groups()
            .into_iter()
            .find(|group| group.index == 1)
            .map(|group| group.kind),
        Some(GroupKind::Main)
    );
}
