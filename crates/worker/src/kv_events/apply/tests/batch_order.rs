use super::*;

fn cleared_event(ownership: Option<&str>) -> KvCacheEvent {
    KvCacheEvent {
        event_id: 1,
        data: Some(kv_cache_event::Data::Cleared(KvCacheCleared {
            ownership: ownership.map(str::to_string),
        })),
    }
}

fn removal_in_with(group: u32, hashes: &[i64], tier: Option<KvCacheTier>) -> KvCacheEvent {
    let mut removed = KvBlocksRemoved {
        block_hashes: hashes.to_vec(),
        group_idx: Some(group),
        tier: tier.map(|t| t as i32),
        ..Default::default()
    };
    if removed.tier.is_none() {
        removed.cache_level = None;
    }
    remove_event(removed)
}

#[test]
fn group_store_remove_store_on_unnamed_hash_leaves_one_copy() {
    let indexer = KvIndex::chain();
    let w1 = indexer.intern_worker("http://w1:8000").unwrap();
    let mut wb = WorkerIndexState::default();
    apply_events(&[main_store_in(0, 1, &TOKENS)], w1, &indexer, &mut wb);

    // Unnamed hash 9: store -> remove -> store in one batch must leave 1 waiting copy, not 2.
    apply_events(
        &[
            group_store(1, Some("sliding_window"), Some(64), &[9]),
            removal_in(1, 9),
            group_store(1, Some("sliding_window"), Some(64), &[9]),
        ],
        w1,
        &indexer,
        &mut wb,
    );
    let view = wb.groups.clone().expect("the view");
    assert_eq!(view.pending_blocks(), 1);

    apply_events(&[main_store_in(0, 9, &SECOND)], w1, &indexer, &mut wb);
    assert_eq!(view.pending_blocks(), 0);
    assert_eq!(view.retained_blocks(), 1);

    apply_events(&[removal_in(1, 9)], w1, &indexer, &mut wb);
    assert_eq!(view.retained_blocks(), 0, "no phantom copy after removal");
}

#[test]
fn group_store_clear_store_on_unnamed_hash_leaves_one_copy() {
    let indexer = KvIndex::chain();
    let w1 = indexer.intern_worker("http://w1:8000").unwrap();
    let mut wb = WorkerIndexState::default();
    apply_events(&[main_store_in(0, 1, &TOKENS)], w1, &indexer, &mut wb);

    // Unnamed hash 9: store -> clear -> store in one batch leaves 1 copy, not 2.
    apply_events(
        &[
            group_store(1, Some("sliding_window"), Some(64), &[9]),
            cleared_event(None),
            group_store(1, Some("sliding_window"), Some(64), &[9]),
        ],
        w1,
        &indexer,
        &mut wb,
    );
    let view = wb.groups.clone().expect("the view");
    assert_eq!(view.pending_blocks(), 1);
    apply_events(&[removal_in(1, 9)], w1, &indexer, &mut wb);
    assert_eq!(view.pending_blocks(), 0, "no phantom copy after clear");

    // Store followed by clear leaves nothing in the view.
    apply_events(
        &[
            group_store(1, Some("sliding_window"), Some(64), &[10]),
            cleared_event(None),
        ],
        w1,
        &indexer,
        &mut wb,
    );
    assert_eq!(view.pending_blocks(), 0);
    assert_eq!(view.retained_blocks(), 0);
}

#[test]
fn deferred_group_store_flushes_before_same_batch_promotion() {
    let indexer = KvIndex::chain();
    let w1 = indexer.intern_worker("http://w1:8000").unwrap();
    let mut wb = WorkerIndexState::default();
    apply_events(
        &[
            main_store_in(0, 1, &TOKENS),
            group_store(1, Some("sliding_window"), Some(64), &[1]),
        ],
        w1,
        &indexer,
        &mut wb,
    );

    // Group 1 has a deferred group store, then is promoted to main, then removes its main block.
    apply_events(
        &[
            group_store(1, Some("sliding_window"), Some(64), &[1]),
            main_store_in(1, 2, &SECOND),
            removal_in(1, 2),
        ],
        w1,
        &indexer,
        &mut wb,
    );
    assert!(
        !wb.shown.knows_group(1),
        "replaying the deferred store must not undo the promotion"
    );
    assert_eq!(
        indexer.current_size(),
        1,
        "removal after promotion evicts the promoted group's main block"
    );
}

#[test]
fn owned_clear_stops_later_promotion_from_redirecting_earlier_kindless_store() {
    let indexer = KvIndex::chain();
    let w1 = indexer.intern_worker("http://w1:8000").unwrap();
    let mut wb = WorkerIndexState::default();
    apply_events(
        &[
            main_store_in(0, 1, &TOKENS),
            group_store(1, Some("sliding_window"), Some(64), &[1]),
        ],
        w1,
        &indexer,
        &mut wb,
    );

    // An owned clear between a kindless store and a later main store keeps the pre-clear store
    // as a group store (cleared by the clear), not counted as a tokenless main store.
    apply_events(
        &[
            group_store(1, None, None, &[8]),
            cleared_event(None),
            main_store_in(1, 8, &SECOND),
        ],
        w1,
        &indexer,
        &mut wb,
    );
    assert_eq!(wb.counters.tokenless_stores, 0);
    assert!(!wb.shown.knows_group(1));
    assert_eq!(indexer.current_size(), 1);

    // A foreign clear does not block redirection to the later main store.
    let w2 = indexer.intern_worker("http://w2:8000").unwrap();
    let mut wb2 = WorkerIndexState::default();
    apply_events(
        &[
            main_store_in(0, 1, &TOKENS),
            group_store(1, Some("sliding_window"), Some(64), &[1]),
        ],
        w2,
        &indexer,
        &mut wb2,
    );
    apply_events(
        &[
            group_store(1, None, None, &[8]),
            cleared_event(Some("kvcr")),
            main_store_in(1, 8, &SECOND),
        ],
        w2,
        &indexer,
        &mut wb2,
    );
    assert_eq!(wb2.counters.tokenless_stores, 1);
    assert!(!wb2.shown.knows_group(1));

    // A different group's main store, a foreign main store for group 1, or a non-main store for
    // group 1 must not redirect group 1's earlier kindless store to main.
    let w3 = indexer.intern_worker("http://w3:8000").unwrap();
    let mut wb3 = WorkerIndexState::default();
    apply_events(
        &[
            main_store_in(0, 1, &TOKENS),
            group_store(1, Some("sliding_window"), Some(64), &[1]),
        ],
        w3,
        &indexer,
        &mut wb3,
    );
    let mut foreign_main = stored_event(11, &THIRD);
    foreign_main.group_idx = Some(1);
    foreign_main.kv_cache_spec_kind = Some("full_attention".to_string());
    foreign_main.ownership = Some("kvcr".to_string());
    apply_events(
        &[
            group_store(1, None, None, &[11]),
            main_store_in(0, 12, &SECOND),
            store_event(foreign_main),
            group_store(1, Some("sliding_window"), Some(64), &[13]),
        ],
        w3,
        &indexer,
        &mut wb3,
    );
    let view3 = wb3.groups.clone().expect("the view");
    assert_eq!(wb3.counters.tokenless_stores, 0);
    assert!(wb3.shown.knows_group(1));
    assert_eq!(view3.pending_blocks(), 2);
}

#[test]
fn group_store_ahead_of_main_store_in_same_batch_places_without_waiting() {
    let indexer = KvIndex::chain();
    let w1 = indexer.intern_worker("http://w1:8000").unwrap();
    let mut wb = WorkerIndexState::default();
    apply_events(
        &[
            group_store(1, Some("sliding_window"), Some(64), &[1]),
            main_store_in(0, 1, &TOKENS),
        ],
        w1,
        &indexer,
        &mut wb,
    );
    let view = wb.groups.clone().expect("the view");
    assert_eq!(wb.counters.group_unplaced, 0);
    assert_eq!(view.retained_blocks(), 1);
    assert_eq!(view.pending_blocks(), 0);
}

#[test]
fn main_and_group_removal_does_not_double_debit_indexed_and_view_copies() {
    let indexer = KvIndex::chain();
    let w1 = indexer.intern_worker("http://w1:8000").unwrap();
    let mut wb = WorkerIndexState::default();

    // Window-only group 0 stores block 1 both tokenfully (index) and hash-only (view), then
    // removes once in the same batch: index copy goes, view copy stays lingering.
    apply_events(
        &[
            window_only_store(0, 1, None, &TOKENS),
            group_store(0, Some("sliding_window"), Some(64), &[1]),
            removal_in(0, 1),
        ],
        w1,
        &indexer,
        &mut wb,
    );
    let view = wb.groups.clone().expect("the view");
    assert_eq!(wb.counters.window_only_removals, 1);
    assert_eq!(wb.counters.group_removals, 0);
    assert_eq!(indexer.current_size(), 0);
    assert_eq!(
        view.retained_blocks(),
        1,
        "view copy was not double-debited"
    );

    // Second removal clears the lingering view copy.
    apply_events(&[removal_in(0, 1)], w1, &indexer, &mut wb);
    assert_eq!(wb.counters.window_only_removals, 2);
    assert_eq!(wb.counters.group_removals, 1);
    assert_eq!(view.retained_blocks(), 0);

    // Untracked tier removal on MainAndGroup counts once and changes nothing.
    apply_events(
        &[
            window_only_store(0, 2, None, &SECOND),
            group_store(0, Some("sliding_window"), Some(64), &[2]),
            removal_in_with(0, &[2], Some(KvCacheTier::Disk)),
        ],
        w1,
        &indexer,
        &mut wb,
    );
    assert_eq!(wb.counters.untracked_tier, 1);
    assert_eq!(indexer.current_size(), 1);
    assert_eq!(view.retained_blocks(), 1);

    // Host removal when index holds only a device copy debits only the view copy.
    apply_events(
        &[removal_in_with(0, &[2], Some(KvCacheTier::Host))],
        w1,
        &indexer,
        &mut wb,
    );
    assert_eq!(wb.counters.unknown_copy, 0);
    assert_eq!(wb.counters.group_removals, 2);
    assert_eq!(indexer.current_size(), 1);
    assert_eq!(view.retained_blocks(), 0);

    // Duplicate hash in one removal event debits both copies once each.
    apply_events(
        &[
            group_store(0, Some("sliding_window"), Some(64), &[2]),
            removal_in_with(0, &[2, 2], None),
        ],
        w1,
        &indexer,
        &mut wb,
    );
    assert_eq!(indexer.current_size(), 0);
    assert_eq!(view.retained_blocks(), 0);

    // Two indexed copies (device) + one view copy require three removals.
    apply_events(
        &[
            window_only_store(0, 3, None, &THIRD),
            window_only_store(0, 3, None, &THIRD),
            group_store(0, Some("sliding_window"), Some(64), &[3]),
            removal_in(0, 3),
        ],
        w1,
        &indexer,
        &mut wb,
    );
    assert_eq!(indexer.current_size(), 1);
    assert_eq!(view.retained_blocks(), 1);
    apply_events(&[removal_in(0, 3)], w1, &indexer, &mut wb);
    assert_eq!(indexer.current_size(), 0);
    assert_eq!(view.retained_blocks(), 1);
    apply_events(&[removal_in(0, 3)], w1, &indexer, &mut wb);
    assert_eq!(view.retained_blocks(), 0);

    // Host-only indexed block + view copy: device removal debits view; host removal evicts index.
    let mut host_only = window_only_store(0, 4, None, &TOKENS);
    if let Some(kv_cache_event::Data::Stored(stored)) = &mut host_only.data {
        stored.tier = Some(KvCacheTier::Host as i32);
    }
    apply_events(
        &[
            host_only,
            group_store(0, Some("sliding_window"), Some(64), &[4]),
            removal_in_with(0, &[4], Some(KvCacheTier::Device)),
        ],
        w1,
        &indexer,
        &mut wb,
    );
    assert_eq!(wb.counters.unknown_copy, 0);
    assert_eq!(indexer.current_size(), 1, "host copy kept");
    assert_eq!(view.retained_blocks(), 0, "device removal debited view");
    apply_events(
        &[removal_in_with(0, &[4], Some(KvCacheTier::Host))],
        w1,
        &indexer,
        &mut wb,
    );
    assert_eq!(indexer.current_size(), 0, "host removal evicted index");
}

#[test]
fn promotions_are_scoped_per_owned_clear_segment() {
    let indexer = KvIndex::chain();
    let w1 = indexer.intern_worker("http://w1:8000").unwrap();
    let mut wb = WorkerIndexState::default();
    apply_events(
        &[
            main_store_in(0, 1, &TOKENS),
            group_store(1, Some("sliding_window"), Some(64), &[1]),
            group_store(2, Some("mamba"), None, &[1]),
        ],
        w1,
        &indexer,
        &mut wb,
    );

    // Multi-segment batch without an intervening removal: segment 0 promotes group 1; after an
    // owned clear, segment 1 re-shows group 1 via a deferred store, redirects its kindless store
    // before its second promotion, and promotes group 2 as well.
    apply_events(
        &[
            group_store(1, None, None, &[20]),
            main_store_in(1, 21, &SECOND),
            cleared_event(None),
            group_store(1, Some("sliding_window"), Some(64), &[22]),
            group_store(1, None, None, &[23]),
            main_store_in(1, 24, &THIRD),
            group_store(2, None, None, &[25]),
            main_store_in(2, 26, &TOKENS),
        ],
        w1,
        &indexer,
        &mut wb,
    );
    let view1 = wb.groups.clone().expect("the view");
    assert_eq!(wb.counters.tokenless_stores, 3);
    assert!(!wb.shown.knows_group(1));
    assert!(!wb.shown.knows_group(2));
    assert_eq!(indexer.current_size(), 2);
    assert_eq!(view1.pending_blocks(), 1);

    // Same-segment promotion decrements its remaining count to zero so a kindless store after a
    // deferred re-showing store (with no intervening removal) stays a group store; with a second
    // promotion, it redirects.
    let indexer2 = KvIndex::chain();
    let w2 = indexer2.intern_worker("http://w2:8000").unwrap();
    let mut wb2 = WorkerIndexState::default();
    apply_events(
        &[
            main_store_in(0, 1, &TOKENS),
            group_store(1, Some("sliding_window"), Some(64), &[1]),
        ],
        w2,
        &indexer2,
        &mut wb2,
    );
    apply_events(
        &[
            main_store_in(1, 30, &SECOND),
            group_store(1, Some("sliding_window"), Some(64), &[31]),
            group_store(1, None, None, &[32]),
        ],
        w2,
        &indexer2,
        &mut wb2,
    );
    let view2 = wb2.groups.clone().expect("the view");
    assert_eq!(wb2.counters.tokenless_stores, 0);
    assert!(wb2.shown.knows_group(1));
    assert_eq!(view2.pending_blocks(), 2);

    // Same-segment re-promotion after a deferred re-showing store must flush before re-promotion
    // so a subsequent removal evicts the newly promoted main block.
    apply_events(
        &[
            main_store_in(1, 33, &THIRD),
            group_store(1, Some("sliding_window"), Some(64), &[34]),
            main_store_in(1, 35, &TOKENS),
            removal_in(1, 35),
        ],
        w2,
        &indexer2,
        &mut wb2,
    );
    assert!(!wb2.shown.knows_group(1));
    assert_eq!(wb2.blocks.len(), 3, "block 35 was evicted");
    assert!(!wb2.blocks.contains_key(SequenceHash(35)));
    assert_eq!(view2.pending_blocks(), 3);

    // Re-show after an owned clear followed by a kindless store (no removal) keeps both blocks.
    let indexer3 = KvIndex::chain();
    let w3 = indexer3.intern_worker("http://w3:8000").unwrap();
    let mut wb3 = WorkerIndexState::default();
    apply_events(
        &[
            main_store_in(0, 1, &TOKENS),
            group_store(1, Some("sliding_window"), Some(64), &[1]),
        ],
        w3,
        &indexer3,
        &mut wb3,
    );
    apply_events(
        &[
            main_store_in(1, 40, &SECOND),
            cleared_event(None),
            group_store(1, Some("sliding_window"), Some(64), &[41]),
            group_store(1, None, None, &[42]),
        ],
        w3,
        &indexer3,
        &mut wb3,
    );
    let view3 = wb3.groups.clone().expect("the view");
    assert_eq!(wb3.counters.tokenless_stores, 0);
    assert!(wb3.shown.knows_group(1));
    assert_eq!(view3.pending_blocks(), 2);

    // A foreign non-main store after a promotion must not re-show the group.
    let mut foreign_group = group_store(1, Some("sliding_window"), Some(64), &[43]);
    if let Some(kv_cache_event::Data::Stored(stored)) = &mut foreign_group.data {
        stored.ownership = Some("kvcr".to_string());
    }
    apply_events(
        &[
            main_store_in(1, 44, &THIRD),
            foreign_group.clone(),
            removal_in(1, 44),
        ],
        w3,
        &indexer3,
        &mut wb3,
    );
    assert!(!wb3.shown.knows_group(1));
    assert_eq!(indexer3.current_size(), 0, "block 44 was evicted");

    // Two promotions in one segment with a foreign main store between them keep redirecting a
    // kindless store ahead of the second real promotion.
    let indexer4 = KvIndex::chain();
    let w4 = indexer4.intern_worker("http://w4:8000").unwrap();
    let mut wb4 = WorkerIndexState::default();
    apply_events(
        &[
            main_store_in(0, 1, &TOKENS),
            group_store(1, Some("sliding_window"), Some(64), &[1]),
        ],
        w4,
        &indexer4,
        &mut wb4,
    );
    let mut foreign_main = main_store_in(1, 50, &SECOND);
    if let Some(kv_cache_event::Data::Stored(stored)) = &mut foreign_main.data {
        stored.ownership = Some("kvcr".to_string());
    }
    apply_events(
        &[
            main_store_in(1, 51, &SECOND),
            group_store(1, Some("sliding_window"), Some(64), &[52]),
            foreign_main,
            group_store(1, None, None, &[53]),
            main_store_in(1, 54, &THIRD),
        ],
        w4,
        &indexer4,
        &mut wb4,
    );
    assert_eq!(wb4.counters.tokenless_stores, 1);

    // Direct pre-scan checks: a batch of 2,000 kindless group stores (no main store) and a batch
    // where only a foreign non-main store precedes a main store both return None from segment_promotions.
    let mut shown_known = GroupsShown::default();
    shown_known.admit(Some("full_attention"), Some(0), true, None, None);
    shown_known.show_group(1);
    let many: Vec<KvCacheEvent> = (100..2_100i64)
        .map(|hash| group_store(1, None, None, &[hash]))
        .collect();
    assert!(segment_promotions(&many, &shown_known).is_none());

    let mut shown_unshown = GroupsShown::default();
    shown_unshown.admit(Some("full_attention"), Some(0), true, None, None);
    assert!(segment_promotions(
        &[foreign_group, main_store_in(1, 60, &TOKENS)],
        &shown_unshown
    )
    .is_none());
    assert!(segment_promotions(
        &[
            group_store(1, Some("sliding_window"), Some(64), &[61]),
            main_store_in(1, 62, &TOKENS),
        ],
        &shown_unshown
    )
    .is_some());
}
