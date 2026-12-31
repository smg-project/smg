use std::slice;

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

fn with_tier(mut event: KvCacheEvent, tier: KvCacheTier) -> KvCacheEvent {
    if let Some(kv_cache_event::Data::Stored(stored)) = &mut event.data {
        stored.tier = Some(tier as i32);
    }
    event
}

fn with_owner(mut event: KvCacheEvent, owner: &str) -> KvCacheEvent {
    match &mut event.data {
        Some(kv_cache_event::Data::Stored(stored)) => stored.ownership = Some(owner.to_string()),
        Some(kv_cache_event::Data::Removed(removed)) => removed.ownership = Some(owner.to_string()),
        _ => {}
    }
    event
}

#[test]
fn group_events_apply_in_order_across_removals_and_clears() {
    let indexer = KvIndex::chain();
    let w1 = indexer.intern_worker("http://w1:8000").unwrap();
    let mut wb = WorkerIndexState::default();
    apply_events(&[main_store_in(0, 1, &TOKENS)], w1, &indexer, &mut wb);

    apply_events(
        &[
            group_store(1, Some("sliding_window"), Some(64), &[9]),
            removal_in(1, 9),
        ],
        w1,
        &indexer,
        &mut wb,
    );
    let view = wb.groups.clone().expect("the view");
    assert_eq!(view.pending_blocks(), 0, "removal cleared earlier store");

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
    assert_eq!(view.pending_blocks(), 1);
    apply_events(&[main_store_in(0, 9, &SECOND)], w1, &indexer, &mut wb);
    assert_eq!(view.pending_blocks(), 0);
    assert_eq!(view.retained_blocks(), 1);
    apply_events(&[removal_in(1, 9)], w1, &indexer, &mut wb);
    assert_eq!(view.retained_blocks(), 0);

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

    apply_events(
        &[
            group_store(1, Some("sliding_window"), Some(64), &[10]),
            cleared_event(None),
            group_store(1, Some("sliding_window"), Some(64), &[10]),
        ],
        w1,
        &indexer,
        &mut wb,
    );
    assert_eq!(view.pending_blocks(), 1);
    apply_events(&[removal_in(1, 10)], w1, &indexer, &mut wb);
    assert_eq!(view.pending_blocks(), 0);

    apply_events(
        &[
            group_store(1, Some("sliding_window"), Some(64), &[11]),
            main_store_in(0, 11, &THIRD),
        ],
        w1,
        &indexer,
        &mut wb,
    );
    assert_eq!(view.pending_blocks(), 0);
    assert_eq!(view.retained_blocks(), 1);
}

#[test]
fn redirected_kindless_store_is_evicted_by_intervening_removal_without_touching_others() {
    let indexer = KvIndex::chain();
    let w1 = indexer.intern_worker("http://w1:8000").unwrap();
    let mut wb = WorkerIndexState::default();
    apply_events(
        &[
            main_store_in(0, 1, &TOKENS),
            group_store(1, Some("mamba"), None, &[1]),
        ],
        w1,
        &indexer,
        &mut wb,
    );

    apply_events(
        &[
            group_store(1, Some("mamba"), None, &[7]),
            kindless_store(1, 8, &SECOND),
            removal_in(1, 8),
            main_store_in(1, 9, &THIRD),
        ],
        w1,
        &indexer,
        &mut wb,
    );
    let view = wb.groups.clone().expect("the view");
    assert!(!wb.shown.knows_group(1));
    assert!(!wb.blocks.contains_key(SequenceHash(8)), "hash 8 evicted");
    assert!(wb.blocks.contains_key(SequenceHash(9)));
    assert_eq!(view.pending_blocks(), 1, "only mamba(7) waits");

    // Mixed redirected/non-redirected removal evicts redirected 8 and drops 1 from group 1 only.
    let indexer2 = KvIndex::chain();
    let w2 = indexer2.intern_worker("http://w2:8000").unwrap();
    let mut wb2 = WorkerIndexState::default();
    apply_events(
        &[
            main_store_in(0, 1, &TOKENS),
            group_store(1, Some("mamba"), None, &[1]),
        ],
        w2,
        &indexer2,
        &mut wb2,
    );
    apply_events(
        &[
            kindless_store(1, 8, &SECOND),
            removal_in_with(1, &[1, 8], None),
            main_store_in(1, 9, &THIRD),
        ],
        w2,
        &indexer2,
        &mut wb2,
    );
    let view2 = wb2.groups.clone().expect("the view");
    assert!(wb2.blocks.contains_key(SequenceHash(1)), "group 0 kept 1");
    assert!(!wb2.blocks.contains_key(SequenceHash(8)), "hash 8 evicted");
    assert_eq!(view2.retained_blocks(), 0, "group 1 let go of 1");

    // Tier mismatch, untracked tiers on store and removal, and foreign removal.
    let indexer3 = KvIndex::chain();
    let w3 = indexer3.intern_worker("http://w3:8000").unwrap();
    let mut wb3 = WorkerIndexState::default();
    apply_events(
        &[
            main_store_in(0, 1, &TOKENS),
            group_store(1, Some("mamba"), None, &[1]),
        ],
        w3,
        &indexer3,
        &mut wb3,
    );
    apply_events(
        &[
            with_tier(kindless_store(1, 7, &TOKENS), KvCacheTier::Disk),
            with_tier(kindless_store(1, 8, &SECOND), KvCacheTier::Host),
            with_owner(removal_in_with(1, &[8], Some(KvCacheTier::Host)), "kvcr"),
            removal_in_with(1, &[8], Some(KvCacheTier::Disk)),
            removal_in_with(1, &[8], Some(KvCacheTier::Device)),
            removal_in_with(1, &[8], Some(KvCacheTier::Host)),
            main_store_in(1, 9, &THIRD),
        ],
        w3,
        &indexer3,
        &mut wb3,
    );
    assert_eq!(wb3.counters.foreign_owner, 1);
    assert_eq!(wb3.counters.untracked_tier, 2);
    assert!(!wb3.blocks.contains_key(SequenceHash(7)));
    assert!(!wb3.blocks.contains_key(SequenceHash(8)));
    assert!(wb3.blocks.contains_key(SequenceHash(9)));

    // Two redirected copies of block 8 need two removals; 1 redirected copy of shared block 1
    // debits only once so the second removal leaves group 0's copy intact.
    let indexer4 = KvIndex::chain();
    let w4 = indexer4.intern_worker("http://w4:8000").unwrap();
    let mut wb4 = WorkerIndexState::default();
    apply_events(
        &[
            main_store_in(0, 1, &TOKENS),
            group_store(1, Some("mamba"), None, &[1]),
        ],
        w4,
        &indexer4,
        &mut wb4,
    );
    apply_events(
        &[
            kindless_store(1, 1, &TOKENS),
            kindless_store(1, 8, &SECOND),
            kindless_store(1, 8, &SECOND),
            kindless_store(1, 9, &THIRD),
            removal_in(1, 1),
            removal_in(1, 1),
            removal_in(1, 8),
            removal_in(1, 8),
            removal_in(1, 9),
            main_store_in(1, 10, &TOKENS),
        ],
        w4,
        &indexer4,
        &mut wb4,
    );
    assert!(
        wb4.blocks.contains_key(SequenceHash(1)),
        "second removal of 1 must not evict group 0's copy"
    );
    assert!(!wb4.blocks.contains_key(SequenceHash(8)));
    assert!(!wb4.blocks.contains_key(SequenceHash(9)));
    assert!(wb4.blocks.contains_key(SequenceHash(10)));

    // Promoting group 1 drops only group 1's redirected entries; emptying blocks clears all.
    let indexer5 = KvIndex::chain();
    let w5 = indexer5.intern_worker("http://w5:8000").unwrap();
    let mut wb5 = WorkerIndexState::default();
    apply_events(
        &[
            main_store_in(0, 1, &TOKENS),
            group_store(1, Some("mamba"), None, &[1]),
            group_store(2, Some("mamba"), None, &[1]),
        ],
        w5,
        &indexer5,
        &mut wb5,
    );
    apply_events(
        &[
            kindless_store(1, 8, &SECOND),
            kindless_store(2, 9, &THIRD),
            main_store_in(1, 10, &TOKENS),
            group_store(1, Some("mamba"), None, &[8]),
            removal_in(1, 8),
            removal_in(2, 9),
            main_store_in(2, 11, &SECOND),
        ],
        w5,
        &indexer5,
        &mut wb5,
    );
    assert!(wb5.blocks.contains_key(SequenceHash(8)));
    assert!(!wb5.blocks.contains_key(SequenceHash(9)));

    let indexer6 = KvIndex::chain();
    let w6 = indexer6.intern_worker("http://w6:8000").unwrap();
    let mut wb6 = WorkerIndexState::default();
    apply_events(
        &[
            main_store_in(0, 1, &TOKENS),
            group_store(1, Some("mamba"), None, &[1]),
        ],
        w6,
        &indexer6,
        &mut wb6,
    );
    apply_events(
        &[
            kindless_store(1, 8, &SECOND),
            removal_in(0, 1),
            removal_in(0, 8),
            main_store_in(0, 8, &SECOND),
            removal_in(1, 8),
            main_store_in(1, 9, &THIRD),
        ],
        w6,
        &indexer6,
        &mut wb6,
    );
    assert!(
        wb6.blocks.contains_key(SequenceHash(8)),
        "emptying blocks cleared stale redirected copies before block 8 was re-stored"
    );
}

#[test]
fn uncounted_main_store_does_not_consume_later_promotion_in_same_segment() {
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

    apply_events(
        &[
            main_store_in(1, 10, &TOKENS),
            cleared_event(None),
            main_store_in(1, 11, &SECOND),
            group_store(1, Some("sliding_window"), Some(64), &[12]),
            kindless_store(1, 13, &THIRD),
            main_store_in(1, 14, &TOKENS),
        ],
        w1,
        &indexer,
        &mut wb,
    );
    let view = wb.groups.clone().expect("the view");
    assert!(!wb.shown.knows_group(1));
    assert!(wb.blocks.contains_key(SequenceHash(13)));
    assert_eq!(view.pending_blocks(), 1, "only window(12) waits");

    // Owned clear splits show_batch and stops later promotion from redirecting earlier stores;
    // foreign clear does not split.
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
            group_store(1, None, None, &[20]),
            cleared_event(None),
            main_store_in(1, 21, &SECOND),
        ],
        w2,
        &indexer2,
        &mut wb2,
    );
    assert_eq!(wb2.counters.tokenless_stores, 0);
    assert!(!wb2.shown.knows_group(1));

    let w3 = indexer2.intern_worker("http://w3:8000").unwrap();
    let mut wb3 = WorkerIndexState::default();
    apply_events(
        &[
            main_store_in(0, 1, &TOKENS),
            group_store(1, Some("sliding_window"), Some(64), &[1]),
        ],
        w3,
        &indexer2,
        &mut wb3,
    );
    apply_events(
        &[
            group_store(1, None, None, &[22]),
            cleared_event(Some("kvcr")),
            main_store_in(1, 23, &SECOND),
        ],
        w3,
        &indexer2,
        &mut wb3,
    );
    assert_eq!(wb3.counters.tokenless_stores, 1);

    // Same-segment promotion followed by re-show and kindless store (no second promotion).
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
    apply_events(
        &[
            main_store_in(1, 30, &SECOND),
            group_store(1, Some("sliding_window"), Some(64), &[31]),
            group_store(1, None, None, &[32]),
        ],
        w4,
        &indexer4,
        &mut wb4,
    );
    let view4 = wb4.groups.clone().expect("the view");
    assert_eq!(wb4.counters.tokenless_stores, 0);
    assert!(wb4.shown.knows_group(1));
    assert_eq!(view4.pending_blocks(), 2);

    // Direct segment_promotions checks: no promoting store, foreign re-show, and consecutive
    // main stores after a re-show.
    let mut shown = GroupsShown::default();
    shown.admit(Some("full_attention"), Some(0), true, None, None);
    shown.show_group(1);
    let many: Vec<KvCacheEvent> = (100..2_100i64)
        .map(|h| group_store(1, None, None, &[h]))
        .collect();
    assert!(segment_promotions(&many, &shown).is_empty());

    let foreign_reshow = [
        main_store_in(1, 40, &TOKENS),
        with_owner(
            group_store(1, Some("sliding_window"), Some(64), &[41]),
            "kvcr",
        ),
        main_store_in(1, 42, &SECOND),
    ];
    assert_eq!(
        segment_promotions(&foreign_reshow, &shown).get(&1),
        Some(&1)
    );

    let double_promo = [
        main_store_in(1, 43, &TOKENS),
        group_store(1, Some("sliding_window"), Some(64), &[44]),
        main_store_in(1, 45, &SECOND),
        main_store_in(1, 46, &THIRD),
    ];
    assert_eq!(segment_promotions(&double_promo, &shown).get(&1), Some(&2));
}

#[test]
fn random_known_group_batches_match_event_by_event_application() {
    let token_sets: [&[u32]; 4] = [&TOKENS, &SECOND, &THIRD, &[91, 92, 93, 94]];
    let mut rng = 0x5EED_CAFE_1234_5678u64;
    let mut next = || {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        rng
    };

    for _ in 0..200 {
        let len = 2 + (next() as usize % 8);
        let mut batch = Vec::with_capacity(len);
        for _ in 0..len {
            let idx = (next() % 4) as usize;
            let hash = (idx + 1) as i64;
            let toks = token_sets[idx];
            let ev = match next() % 7 {
                0 => main_store_in(0, hash, toks),
                1 => group_store(1, Some("sliding_window"), Some(64), &[hash]),
                2 => group_store(2, Some("mamba"), None, &[hash]),
                3 => removal_in(0, hash),
                4 => removal_in(1, hash),
                5 => removal_in(2, hash),
                _ => cleared_event(None),
            };
            batch.push(ev);
        }

        let seed = [
            main_store_in(0, 1, &TOKENS),
            group_store(1, Some("sliding_window"), Some(64), &[1]),
            group_store(2, Some("mamba"), None, &[1]),
        ];
        let run = |batched: bool| {
            let indexer = KvIndex::chain();
            let w = indexer.intern_worker("http://w:8000").unwrap();
            let mut wb = WorkerIndexState::default();
            apply_events(&seed, w, &indexer, &mut wb);
            if batched {
                apply_events(&batch, w, &indexer, &mut wb);
            } else {
                for ev in &batch {
                    apply_events(slice::from_ref(ev), w, &indexer, &mut wb);
                }
            }
            let view = wb.groups.as_ref().expect("view");
            let mut held: Vec<u64> = wb.blocks.hashes().into_iter().map(|h| h.0).collect();
            held.sort_unstable();
            (
                held,
                view.retained_blocks(),
                view.pending_blocks(),
                view.dropped_blocks(),
                wb.shown.knows_group(1),
                wb.shown.knows_group(2),
            )
        };
        assert_eq!(run(true), run(false), "batch differed from event-by-event");
    }
}
