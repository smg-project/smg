use std::{cell::Cell, slice};

use kv_index::reference::request_prefix_hashes;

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
    remove_event(KvBlocksRemoved {
        block_hashes: hashes.to_vec(),
        group_idx: Some(group),
        tier: tier.map(|t| t as i32),
        ..Default::default()
    })
}

fn with_tier(mut event: KvCacheEvent, tier: KvCacheTier) -> KvCacheEvent {
    if let Some(kv_cache_event::Data::Stored(stored)) = &mut event.data {
        stored.tier = Some(tier as i32);
    }
    event
}

fn with_width(mut event: KvCacheEvent, width: i32) -> KvCacheEvent {
    if let Some(kv_cache_event::Data::Stored(stored)) = &mut event.data {
        for block in &mut stored.blocks {
            block.block_size = width;
        }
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

struct WipeOnHashIndex {
    inner: KvIndex,
    trigger: Cell<Option<SequenceHash>>,
}

impl BlockIndex for WipeOnHashIndex {
    type Held = ChainBlockMap;

    fn apply_stored(
        &self,
        worker: u32,
        blocks: &[StoredBlock],
        parent: Option<SequenceHash>,
        held: &mut ChainBlockMap,
    ) -> Result<(), ApplyError> {
        if self
            .trigger
            .get()
            .is_some_and(|h| blocks.iter().any(|b| b.seq_hash == h))
        {
            self.trigger.set(None);
            self.inner.apply_cleared(worker, held);
            return Err(ApplyError::ArenaCapReached { placed: 0 });
        }
        self.inner.apply_stored(worker, blocks, parent, held)
    }

    fn apply_removed(&self, worker: u32, hashes: &[SequenceHash], held: &mut ChainBlockMap) {
        self.inner.apply_removed(worker, hashes, held);
    }

    fn apply_cleared(&self, worker: u32, held: &mut ChainBlockMap) {
        self.inner.apply_cleared(worker, held);
    }

    fn groups(&self, worker: u32) -> Arc<WorkerGroups> {
        BlockIndex::groups(&self.inner, worker)
    }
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

    // Contiguous duplicate group stores ahead of their main store keep copy multiplicity and
    // place without adding group_unplaced.
    let unplaced_before = wb.counters.group_unplaced;
    apply_events(
        &[
            group_store(1, Some("sliding_window"), Some(64), &[11]),
            group_store(1, Some("sliding_window"), Some(64), &[11]),
            main_store_in(0, 11, &THIRD),
        ],
        w1,
        &indexer,
        &mut wb,
    );
    assert_eq!(view.pending_blocks(), 0);
    assert_eq!(view.retained_blocks(), 1);
    assert_eq!(wb.counters.group_unplaced, unplaced_before);
    apply_events(&[removal_in(1, 11)], w1, &indexer, &mut wb);
    assert_eq!(view.retained_blocks(), 1, "first removal keeps second copy");
    apply_events(&[removal_in(1, 11)], w1, &indexer, &mut wb);
    assert_eq!(view.retained_blocks(), 0, "second removal releases block");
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

    // Promoting group 1 drops only group 1's redirected entries.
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

    // Non-empty worker: group 0 removing block 8 clamps group 1's redirected count to 0 so
    // group 1's later removal does not evict group 0's replacement block 8 (and likewise when
    // group 0 reduces 2 copies to 1).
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
            removal_in(0, 8),
            main_store_in(0, 8, &SECOND),
            removal_in(1, 8),
            kindless_store(1, 9, &THIRD),
            kindless_store(1, 9, &THIRD),
            removal_in(0, 9),
            main_store_in(0, 9, &THIRD),
            removal_in(1, 9),
            removal_in(1, 9),
            main_store_in(1, 10, &TOKENS),
        ],
        w6,
        &indexer6,
        &mut wb6,
    );
    assert!(wb6.blocks.contains_key(SequenceHash(1)));
    assert!(
        wb6.blocks.contains_key(SequenceHash(8)),
        "clamped redirected count must not evict replacement block 8"
    );
    assert!(
        wb6.blocks.contains_key(SequenceHash(9)),
        "clamped 2->1 redirected count must keep replacement block 9"
    );

    // Redirected removal by group 1 also clamps group 2's stale redirected count on the same hash.
    let indexer7 = KvIndex::chain();
    let w7 = indexer7.intern_worker("http://w7:8000").unwrap();
    let mut wb7 = WorkerIndexState::default();
    apply_events(
        &[
            main_store_in(0, 1, &TOKENS),
            group_store(1, Some("mamba"), None, &[1]),
            group_store(2, Some("mamba"), None, &[1]),
        ],
        w7,
        &indexer7,
        &mut wb7,
    );
    apply_events(
        &[
            kindless_store(1, 8, &SECOND),
            kindless_store(2, 8, &SECOND),
            removal_in(0, 8),
            removal_in(1, 8),
            main_store_in(0, 8, &SECOND),
            removal_in(2, 8),
            main_store_in(1, 9, &THIRD),
            main_store_in(2, 10, &TOKENS),
        ],
        w7,
        &indexer7,
        &mut wb7,
    );
    assert!(
        wb7.blocks.contains_key(SequenceHash(8)),
        "group 1 removal clamped group 2's stale redirected count on hash 8"
    );

    // Arena-cap wipe during a store clears redirected entries before the hash is re-stored.
    let indexer8 = WipeOnHashIndex {
        inner: KvIndex::chain(),
        trigger: Cell::new(Some(SequenceHash(9))),
    };
    let w8 = indexer8.inner.intern_worker("http://w8:8000").unwrap();
    let mut wb8 = WorkerIndexState::default();
    apply_events(
        &[
            main_store_in(0, 1, &TOKENS),
            group_store(1, Some("mamba"), None, &[1]),
        ],
        w8,
        &indexer8,
        &mut wb8,
    );
    apply_events(
        &[
            kindless_store(1, 8, &SECOND),
            main_store_in(0, 9, &THIRD),
            main_store_in(0, 8, &SECOND),
            removal_in(1, 8),
            main_store_in(1, 10, &TOKENS),
        ],
        w8,
        &indexer8,
        &mut wb8,
    );
    assert!(
        wb8.blocks.contains_key(SequenceHash(8)),
        "arena-cap wipe cleared stale redirected copies before block 8 was re-stored"
    );
}

#[test]
fn rejected_tokenless_kindless_store_does_not_raise_block_of_record() {
    let indexer = KvIndex::chain();
    let w1 = indexer.intern_worker("http://w1:8000").unwrap();
    let mut wb = WorkerIndexState::default();
    apply_events(
        &[
            main_store_in(0, 1, &TOKENS),
            group_store(1, Some("mamba"), None, &[1]),
            cleared_event(None),
        ],
        w1,
        &indexer,
        &mut wb,
    );
    assert_eq!(wb.block_of_record(), None);

    apply_events(
        &[
            with_width(group_store(1, None, None, &[8]), 8),
            with_width(main_store_in(1, 9, &SECOND), 4),
        ],
        w1,
        &indexer,
        &mut wb,
    );
    assert_eq!(wb.counters.tokenless_stores, 1);
    assert_eq!(wb.counters.sub_block_stores, 0);
    assert_eq!(wb.block_of_record(), Some(4));
    assert!(wb.blocks.contains_key(SequenceHash(9)));
}

#[test]
fn valid_promotion_resets_learned_rule_while_rejected_stores_preserve_it() {
    let indexer = KvIndex::chain();
    let w1 = indexer.intern_worker("http://w1:8000").unwrap();
    let mut wb = WorkerIndexState::default();
    apply_events(
        &[
            main_store_in(0, 1, &TOKENS),
            group_store(1, Some("mamba"), None, &[1]),
            cleared_event(None),
            main_store_in(1, 2, &SECOND),
        ],
        w1,
        &indexer,
        &mut wb,
    );
    let view = wb.groups.clone().expect("the view");
    let content = compute_request_content_hashes(&SECOND, 4);
    let prefixes = request_prefix_hashes(&content);
    assert!(!wb.shown.knows_group(1));
    assert_eq!(view.cap(&prefixes, 1, 4).depth, 1);

    // Rejected main stores (tokenless, untracked tier, empty blocks, sub-block) keep the
    // learned State rule and depth 0 intact.
    let empty_main = store_event(KvBlocksStored {
        blocks: Vec::new(),
        group_idx: Some(1),
        kv_cache_spec_kind: Some("full_attention".to_string()),
        ..Default::default()
    });
    let rejected_cases = [
        group_store(1, Some("full_attention"), None, &[99]),
        with_tier(main_store_in(1, 99, &THIRD), KvCacheTier::Disk),
        empty_main,
        with_width(main_store_in(1, 99, &THIRD), 2),
    ];
    for rejected in rejected_cases {
        let idx = KvIndex::chain();
        let w = idx.intern_worker("http://w:8000").unwrap();
        let mut state = WorkerIndexState::default();
        apply_events(
            &[
                with_width(main_store_in(0, 1, &TOKENS), 4),
                with_width(main_store_in(0, 2, &SECOND), 4),
                group_store(1, Some("mamba"), None, &[1]),
            ],
            w,
            &idx,
            &mut state,
        );
        let v = state.groups.clone().expect("the view");
        assert_eq!(v.cap(&prefixes, 1, 4).depth, 0);
        apply_events(&[rejected], w, &idx, &mut state);
        assert_eq!(v.cap(&prefixes, 1, 4).depth, 0, "rejected store kept cap");
        let g1 = v.groups().into_iter().find(|g| g.index == 1).unwrap();
        assert_eq!(g1.kind, GroupKind::State);
    }

    // A valid parentless main store still resets the promoted group's rule.
    let idx = KvIndex::chain();
    let w = idx.intern_worker("http://w:8000").unwrap();
    let mut state = WorkerIndexState::default();
    apply_events(
        &[
            main_store_in(0, 1, &TOKENS),
            group_store(1, Some("mamba"), None, &[1]),
            cleared_event(None),
        ],
        w,
        &idx,
        &mut state,
    );
    let mut parentless = stored_event(2, &SECOND);
    parentless.parent_block_hash = Some(999);
    parentless.group_idx = Some(1);
    parentless.kv_cache_spec_kind = Some("full_attention".to_string());
    apply_events(&[store_event(parentless)], w, &idx, &mut state);
    let v = state.groups.clone().expect("the view");
    assert_eq!(state.counters.parentless_stores, 1);
    assert_eq!(v.cap(&prefixes, 1, 4).depth, 1);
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

    // Same-segment promotion followed by re-show and kindless store (no second promotion), and
    // followed by a second promotion (re-promote), both see show_group immediately on defer.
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

    apply_events(
        &[
            main_store_in(1, 33, &THIRD),
            group_store(1, Some("sliding_window"), Some(64), &[34]),
            kindless_store(1, 35, &TOKENS),
            main_store_in(1, 36, &SECOND),
        ],
        w4,
        &indexer4,
        &mut wb4,
    );
    assert!(!wb4.shown.knows_group(1));
    assert!(wb4.blocks.contains_key(SequenceHash(35)));
    assert_eq!(view4.pending_blocks(), 3);

    apply_events(
        &[
            group_store(1, Some("sliding_window"), Some(64), &[37]),
            main_store_in(1, 38, &TOKENS),
            group_store(1, Some("sliding_window"), Some(64), &[39]),
            cleared_event(None),
        ],
        w4,
        &indexer4,
        &mut wb4,
    );
    assert_eq!(view4.pending_blocks(), 0, "clear dropped deferred store");

    // Direct segment_promotions checks: no promoting store, foreign re-show, and consecutive
    // main stores after a re-show.
    let mut shown = GroupsShown::default();
    shown.admit(Some("full_attention"), Some(0), true, None, None);
    shown.show_group(1);
    let many: Vec<KvCacheEvent> = (100..2_100i64)
        .map(|h| group_store(1, None, None, &[h]))
        .collect();
    assert!(shown.segment_promotions(&many, 0).is_empty());

    let foreign_reshow = [
        main_store_in(1, 40, &TOKENS),
        with_owner(
            group_store(1, Some("sliding_window"), Some(64), &[41]),
            "kvcr",
        ),
        main_store_in(1, 42, &SECOND),
    ];
    assert_eq!(
        shown.segment_promotions(&foreign_reshow, 0).get(&1),
        Some(&1)
    );

    let double_promo = [
        main_store_in(1, 43, &TOKENS),
        group_store(1, Some("sliding_window"), Some(64), &[44]),
        main_store_in(1, 45, &SECOND),
        main_store_in(1, 46, &THIRD),
    ];
    assert_eq!(shown.segment_promotions(&double_promo, 0).get(&1), Some(&2));

    let mut shown_ov = GroupsShown::default();
    shown_ov.admit(Some("full_attention"), Some(0), true, None, None);
    shown_ov.show_group(64);
    assert_eq!(
        shown_ov
            .segment_promotions(&[main_store_in(64, 47, &TOKENS)], 0)
            .get(&64),
        Some(&1)
    );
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
        let mut run_group_hashes = [0u8; 4];
        for _ in 0..len {
            let idx = (next() % 4) as usize;
            let hash = (idx + 1) as i64;
            let toks = token_sets[idx];
            let ev = match next() % 7 {
                0 => main_store_in(0, hash, toks),
                1 => {
                    if run_group_hashes[idx] & 1 != 0 {
                        removal_in(1, hash)
                    } else {
                        run_group_hashes[idx] |= 1;
                        group_store(1, Some("sliding_window"), Some(64), &[hash])
                    }
                }
                2 => {
                    if run_group_hashes[idx] & 2 != 0 {
                        removal_in(2, hash)
                    } else {
                        run_group_hashes[idx] |= 2;
                        group_store(2, Some("mamba"), None, &[hash])
                    }
                }
                3 => {
                    run_group_hashes = [0; 4];
                    removal_in(0, hash)
                }
                4 => {
                    run_group_hashes = [0; 4];
                    removal_in(1, hash)
                }
                5 => {
                    run_group_hashes = [0; 4];
                    removal_in(2, hash)
                }
                _ => {
                    run_group_hashes = [0; 4];
                    cleared_event(None)
                }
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

#[test]
fn rejected_main_store_preserves_group_until_subsequent_valid_promotion() {
    let content = compute_request_content_hashes(&SECOND, 4);
    let prefixes = request_prefix_hashes(&content);
    let empty_main = || {
        store_event(KvBlocksStored {
            blocks: Vec::new(),
            group_idx: Some(1),
            kv_cache_spec_kind: Some("full_attention".to_string()),
            ..Default::default()
        })
    };
    let rejected_cases = [
        (
            "disk",
            with_tier(main_store_in(1, 99, &THIRD), KvCacheTier::Disk),
        ),
        ("empty", empty_main()),
        (
            "tokenless",
            group_store(1, Some("full_attention"), None, &[99]),
        ),
        ("sub_block", with_width(main_store_in(1, 99, &THIRD), 2)),
    ];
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

    for (label, rejected) in &rejected_cases {
        // Single-event path: rejected store keeps knows_group(1) and State rule; subsequent
        // valid main store promotes group 1 and resets WorkerGroups.
        let idx = KvIndex::chain();
        let (w, mut wb) = seed(&idx);
        let view = wb.groups.clone().expect("view");
        apply_event(rejected, w, &idx, &mut wb);
        assert!(wb.shown.knows_group(1), "{label}: kept group shown");
        assert_eq!(view.cap(&prefixes, 1, 4).depth, 0, "{label}: kept cap");
        let g1 = view.groups().into_iter().find(|g| g.index == 1).unwrap();
        assert_eq!(g1.kind, GroupKind::State, "{label}: kept State kind");

        apply_event(
            &with_width(main_store_in(1, 10, &SECOND), 4),
            w,
            &idx,
            &mut wb,
        );
        assert!(!wb.shown.knows_group(1), "{label}: valid store promoted");
        assert_eq!(view.cap(&prefixes, 1, 4).depth, 1, "{label}: reset rule");

        // Single-event path across an owned clear between rejected and valid stores.
        let idx_clr = KvIndex::chain();
        let (w_clr, mut wb_clr) = seed(&idx_clr);
        let view_clr = wb_clr.groups.clone().expect("view");
        apply_event(rejected, w_clr, &idx_clr, &mut wb_clr);
        apply_event(&cleared_event(None), w_clr, &idx_clr, &mut wb_clr);
        apply_event(&main_store_in(1, 11, &SECOND), w_clr, &idx_clr, &mut wb_clr);
        assert!(!wb_clr.shown.knows_group(1), "{label}: post-clear promoted");
        assert_eq!(
            view_clr.cap(&prefixes, 1, 4).depth,
            1,
            "{label}: post-clear reset rule"
        );

        // Batch path: [kindless(1), rejected_main(1), kindless(1), valid_main(1)] redirects
        // both kindless stores and resets WorkerGroups on the valid store.
        let idx_b = KvIndex::chain();
        let (w_b, mut wb_b) = seed(&idx_b);
        let view_b = wb_b.groups.clone().expect("view");
        apply_events(
            &[
                with_width(kindless_store(1, 20, &TOKENS), 4),
                rejected.clone(),
                with_width(kindless_store(1, 21, &THIRD), 4),
                with_width(main_store_in(1, 22, &SECOND), 4),
            ],
            w_b,
            &idx_b,
            &mut wb_b,
        );
        assert!(!wb_b.shown.knows_group(1), "{label}: batch promoted");
        assert!(wb_b.blocks.contains_key(SequenceHash(20)));
        assert!(wb_b.blocks.contains_key(SequenceHash(21)));
        assert!(wb_b.blocks.contains_key(SequenceHash(22)));
        assert_eq!(view_b.cap(&prefixes, 1, 4).depth, 1, "{label}: batch reset");

        // Batch vs single equivalence when no valid promotion follows: [kindless(1), rejected(1)].
        let run_only_rejected = |batched: bool| {
            let idx_eq = KvIndex::chain();
            let (w_eq, mut wb_eq) = seed(&idx_eq);
            let evs = [
                with_width(kindless_store(1, 30, &TOKENS), 4),
                rejected.clone(),
            ];
            if batched {
                apply_events(&evs, w_eq, &idx_eq, &mut wb_eq);
            } else {
                for ev in &evs {
                    apply_event(ev, w_eq, &idx_eq, &mut wb_eq);
                }
            }
            let v = wb_eq.groups.as_ref().expect("view");
            let mut held: Vec<u64> = wb_eq.blocks.hashes().into_iter().map(|h| h.0).collect();
            held.sort_unstable();
            (
                held,
                wb_eq.shown.knows_group(1),
                v.cap(&prefixes, 1, 4).depth,
                v.pending_blocks(),
            )
        };
        let batch_res = run_only_rejected(true);
        let single_res = run_only_rejected(false);
        assert_eq!(batch_res, single_res, "{label}: batch == single");
        assert!(batch_res.1, "{label}: group stays shown without valid main");
        assert_eq!(batch_res.2, 0, "{label}: State cap stays 0");
    }

    // Rejected main store on an already-main group (was_group == false) must not mark it non-main.
    let idx = KvIndex::chain();
    let (w, mut wb) = seed(&idx);
    apply_event(
        &with_tier(main_store_in(0, 77, &THIRD), KvCacheTier::Disk),
        w,
        &idx,
        &mut wb,
    );
    assert!(!wb.shown.knows_group(0));

    // Unspecified width (block_size == 0) is a valid promotion even when block_of_record == 4:
    // an intervening removal proves the preceding kindless store was redirected to main, not deferred.
    let idx_w0 = KvIndex::chain();
    let (w0, mut wb0) = seed(&idx_w0);
    let view0 = wb0.groups.clone().expect("view");
    let group_stores_before = wb0.counters.group_stores;
    apply_events(
        &[
            kindless_store(1, 40, &TOKENS),
            removal_in(1, 40),
            with_width(main_store_in(1, 41, &SECOND), 0),
        ],
        w0,
        &idx_w0,
        &mut wb0,
    );
    assert!(!wb0.shown.knows_group(1));
    assert_eq!(wb0.counters.group_stores, group_stores_before);
    assert_eq!(view0.cap(&prefixes, 1, 4).depth, 1);

    // Same-segment block_of_record raise (from typed main store, nameless main store, or
    // already-main kindless store) suppresses a narrower sub-block promotion in segment_promotions.
    let idx_seg = KvIndex::chain();
    let w_seg = idx_seg.intern_worker("http://w:8000").unwrap();
    let mut wb_seg = WorkerIndexState::default();
    apply_events(
        &[
            main_store_in(0, 1, &TOKENS),
            group_store(1, Some("mamba"), None, &[1]),
            cleared_event(None),
        ],
        w_seg,
        &idx_seg,
        &mut wb_seg,
    );
    assert_eq!(wb_seg.block_of_record(), None);
    apply_events(
        &[
            with_width(main_store_in(0, 50, &TOKENS), 8),
            with_width(kindless_store(1, 51, &THIRD), 8),
            with_width(main_store_in(1, 52, &SECOND), 4),
            with_width(main_store_in(1, 53, &SECOND), 8),
        ],
        w_seg,
        &idx_seg,
        &mut wb_seg,
    );
    let view_seg = wb_seg.groups.clone().expect("view");
    assert_eq!(wb_seg.counters.sub_block_stores, 1);
    assert!(!wb_seg.shown.knows_group(1));
    assert!(wb_seg.blocks.contains_key(SequenceHash(51)));
    assert!(wb_seg.blocks.contains_key(SequenceHash(53)));
    assert_eq!(view_seg.cap(&prefixes, 1, 4).depth, 1);

    let mut shown = GroupsShown::default();
    shown.admit(Some("full_attention"), Some(0), true, None, None);
    shown.show_group(1);
    assert!(shown
        .segment_promotions(&[with_width(main_store_in(1, 60, &SECOND), 2)], 4)
        .is_empty());
    assert_eq!(
        shown
            .segment_promotions(&[with_width(main_store_in(1, 60, &SECOND), 0)], 4)
            .get(&1),
        Some(&1)
    );
    assert_eq!(
        shown
            .segment_promotions(&[with_width(main_store_in(1, 60, &SECOND), 4)], 4)
            .get(&1),
        Some(&1)
    );
    assert!(shown
        .segment_promotions(&[with_owner(main_store_in(1, 60, &SECOND), "kvcr")], 0)
        .is_empty());
    let mut tokenful_non_main = stored_event(60, &SECOND);
    tokenful_non_main.group_idx = Some(1);
    tokenful_non_main.kv_cache_spec_kind = Some("sliding_window".to_string());
    assert!(promoting_group(&tokenful_non_main, 0).is_none());
    let mut nameless_main = stored_event(61, &TOKENS);
    nameless_main.kv_cache_spec_kind = Some("full_attention".to_string());
    let nameless_seg = [
        with_width(store_event(nameless_main), 8),
        with_width(main_store_in(1, 62, &SECOND), 4),
    ];
    assert!(shown.segment_promotions(&nameless_seg, 0).is_empty());
    let kindless_main_seg = [
        with_width(kindless_store(0, 63, &TOKENS), 8),
        with_width(main_store_in(1, 64, &SECOND), 4),
    ];
    assert!(shown.segment_promotions(&kindless_main_seg, 0).is_empty());
    let kindless_disk_seg = [
        with_tier(
            with_width(kindless_store(0, 67, &TOKENS), 8),
            KvCacheTier::Disk,
        ),
        with_width(main_store_in(1, 68, &SECOND), 4),
    ];
    assert_eq!(
        shown.segment_promotions(&kindless_disk_seg, 0).get(&1),
        Some(&1)
    );

    // A kindless store for another known non-main group does not raise record in segment_promotions.
    shown.show_group(2);
    let kindless_other_group_seg = [
        with_width(kindless_store(2, 65, &TOKENS), 8),
        with_width(main_store_in(1, 66, &SECOND), 4),
    ];
    assert_eq!(
        shown
            .segment_promotions(&kindless_other_group_seg, 0)
            .get(&1),
        Some(&1)
    );
}

#[test]
fn redirected_copies_prune_empty_entries_on_promotion_clamp_and_removal() {
    let mut copies: RedirectedCopies = HashMap::new();
    let h1 = SequenceHash(10);
    let h2 = SequenceHash(20);
    *copies
        .entry(h1)
        .or_default()
        .entry(1)
        .or_default()
        .on(IndexedTier::Device) = 2;
    *copies
        .entry(h1)
        .or_default()
        .entry(1)
        .or_default()
        .on(IndexedTier::Host) = 1;
    *copies
        .entry(h1)
        .or_default()
        .entry(2)
        .or_default()
        .on(IndexedTier::Device) = 1;
    *copies
        .entry(h2)
        .or_default()
        .entry(1)
        .or_default()
        .on(IndexedTier::Device) = 1;

    // take_redirected decrements without dropping while another copy/tier remains, then prunes.
    assert!(take_redirected(&mut copies, 10, 1, IndexedTier::Device));
    assert!(take_redirected(&mut copies, 10, 1, IndexedTier::Device));
    assert!(!take_redirected(&mut copies, 10, 1, IndexedTier::Device));
    assert!(copies[&h1].contains_key(&1), "Host copy still alive");
    assert!(take_redirected(&mut copies, 10, 1, IndexedTier::Host));
    assert!(!copies[&h1].contains_key(&1), "zeroed inner entry pruned");
    assert!(copies[&h1].contains_key(&2), "other group untouched");
    assert!(take_redirected(&mut copies, 10, 2, IndexedTier::Device));
    assert!(!copies.contains_key(&h1), "empty outer map pruned");

    // drop_redirected_group removes the group and prunes empty outer entries.
    assert!(!copies.is_empty());
    drop_redirected_group(&mut copies, 2);
    assert!(copies.contains_key(&h2));
    drop_redirected_group(&mut copies, 1);
    assert!(copies.is_empty());

    // clamp_redirected retains entries with live copies on another tier and prunes zeroed ones.
    *copies
        .entry(h1)
        .or_default()
        .entry(1)
        .or_default()
        .on(IndexedTier::Device) = 2;
    *copies
        .entry(h1)
        .or_default()
        .entry(1)
        .or_default()
        .on(IndexedTier::Host) = 1;
    let empty_wb: WorkerIndexState<<KvIndex as BlockIndex>::Held> = WorkerIndexState::default();
    clamp_redirected(&mut copies, &[10], IndexedTier::Device, &empty_wb);
    assert!(copies.contains_key(&h1), "Host copy keeps entry alive");
    clamp_redirected(&mut copies, &[10], IndexedTier::Host, &empty_wb);
    assert!(copies.is_empty(), "all-zero entries pruned from outer map");
}

#[test]
fn wider_redirected_kindless_store_does_not_block_narrower_promotion() {
    let content = compute_request_content_hashes(&SECOND, 4);
    let prefixes = request_prefix_hashes(&content);

    // 1. Fresh/post-clear worker (block_of_record == 0): [kindless(1, width=8), main(1, width=4)]
    // must promote group 1 at width=4 instead of raising block_of_record to 8 on the redirected
    // kindless store and rejecting the promoting main store.
    let idx0 = KvIndex::chain();
    let w0 = idx0.intern_worker("http://w0:8000").unwrap();
    let mut wb0 = WorkerIndexState::default();
    apply_events(
        &[
            main_store_in(0, 1, &TOKENS),
            group_store(1, Some("mamba"), None, &[1]),
            cleared_event(None),
        ],
        w0,
        &idx0,
        &mut wb0,
    );
    assert_eq!(wb0.block_of_record(), None);
    let view0 = wb0.groups.clone().expect("view");
    apply_events(
        &[
            with_width(kindless_store(1, 70, &THIRD), 8),
            with_width(main_store_in(1, 71, &SECOND), 4),
        ],
        w0,
        &idx0,
        &mut wb0,
    );
    assert_eq!(wb0.counters.sub_block_stores, 0);
    assert!(!wb0.shown.knows_group(1));
    assert_eq!(wb0.block_of_record(), Some(4));
    assert_eq!(wb0.record_before_clear, 0);
    assert!(wb0.blocks.contains_key(SequenceHash(70)));
    assert!(wb0.blocks.contains_key(SequenceHash(71)));
    assert_eq!(view0.cap(&prefixes, 1, 4).depth, 1);

    // 2. Active worker at block_of_record == 4: [kindless(1, width=8), main(1, width=4)] keeps
    // block_of_record == 4 so later width=4 main stores are still accepted.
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
    assert_eq!(wb4.block_of_record(), Some(4));
    let view4 = wb4.groups.clone().expect("view");
    apply_events(
        &[
            with_width(kindless_store(1, 72, &THIRD), 8),
            with_width(main_store_in(1, 73, &SECOND), 4),
        ],
        w4,
        &idx4,
        &mut wb4,
    );
    assert_eq!(wb4.counters.sub_block_stores, 0);
    assert!(!wb4.shown.knows_group(1));
    assert_eq!(wb4.block_of_record(), Some(4));
    assert!(wb4.blocks.contains_key(SequenceHash(72)));
    assert!(wb4.blocks.contains_key(SequenceHash(73)));
    assert_eq!(view4.cap(&prefixes, 1, 4).depth, 1);
    apply_event(
        &with_width(main_store_in(0, 74, &TOKENS), 4),
        w4,
        &idx4,
        &mut wb4,
    );
    assert_eq!(wb4.counters.sub_block_stores, 0);
    assert!(wb4.blocks.contains_key(SequenceHash(74)));

    // 3. Cross-group: [kindless(1, width=8), main(2, width=4), main(1, width=8)] at
    // block_of_record == 4 must promote both group 2 (width=4) and group 1 (width=8).
    let idx_cross = KvIndex::chain();
    let w_cross = idx_cross.intern_worker("http://wc:8000").unwrap();
    let mut wb_cross = WorkerIndexState::default();
    apply_events(
        &[
            with_width(main_store_in(0, 1, &TOKENS), 4),
            group_store(1, Some("mamba"), None, &[1]),
            group_store(2, Some("mamba"), None, &[1]),
        ],
        w_cross,
        &idx_cross,
        &mut wb_cross,
    );
    assert!(wb_cross.shown.knows_group(1));
    assert!(wb_cross.shown.knows_group(2));
    let view_cross = wb_cross.groups.clone().expect("view");
    apply_events(
        &[
            with_width(kindless_store(1, 80, &THIRD), 8),
            with_width(main_store_in(2, 81, &SECOND), 4),
            with_width(main_store_in(1, 82, &TOKENS), 8),
        ],
        w_cross,
        &idx_cross,
        &mut wb_cross,
    );
    assert_eq!(wb_cross.counters.sub_block_stores, 0);
    assert!(!wb_cross.shown.knows_group(1));
    assert!(!wb_cross.shown.knows_group(2));
    assert_eq!(wb_cross.block_of_record(), Some(8));
    assert!(wb_cross.blocks.contains_key(SequenceHash(80)));
    assert!(wb_cross.blocks.contains_key(SequenceHash(81)));
    assert!(wb_cross.blocks.contains_key(SequenceHash(82)));
    assert_eq!(view_cross.cap(&prefixes, 1, 4).depth, 1);

    // 4. Post-promotion kindless store (group 1 already unshown) still raises block_of_record.
    let idx_post = KvIndex::chain();
    let w_post = idx_post.intern_worker("http://wp:8000").unwrap();
    let mut wb_post = WorkerIndexState::default();
    apply_events(
        &[
            main_store_in(0, 1, &TOKENS),
            group_store(1, Some("mamba"), None, &[1]),
            cleared_event(None),
        ],
        w_post,
        &idx_post,
        &mut wb_post,
    );
    apply_events(
        &[
            with_width(main_store_in(1, 90, &SECOND), 4),
            with_width(kindless_store(1, 91, &THIRD), 8),
            with_width(main_store_in(0, 92, &TOKENS), 4),
        ],
        w_post,
        &idx_post,
        &mut wb_post,
    );
    assert!(!wb_post.shown.knows_group(1));
    assert_eq!(wb_post.block_of_record(), Some(8));
    assert_eq!(wb_post.counters.sub_block_stores, 1);
    assert!(wb_post.blocks.contains_key(SequenceHash(90)));
    assert!(wb_post.blocks.contains_key(SequenceHash(91)));
    assert!(!wb_post.blocks.contains_key(SequenceHash(92)));

    // 5. A narrower sub-block redirected kindless store is still rejected against existing record.
    let idx_sub = KvIndex::chain();
    let w_sub = idx_sub.intern_worker("http://ws:8000").unwrap();
    let mut wb_sub = WorkerIndexState::default();
    apply_events(
        &[
            with_width(main_store_in(0, 1, &TOKENS), 4),
            group_store(1, Some("mamba"), None, &[1]),
        ],
        w_sub,
        &idx_sub,
        &mut wb_sub,
    );
    apply_events(
        &[
            with_width(kindless_store(1, 95, &THIRD), 2),
            with_width(main_store_in(1, 96, &SECOND), 4),
        ],
        w_sub,
        &idx_sub,
        &mut wb_sub,
    );
    assert_eq!(wb_sub.counters.sub_block_stores, 1);
    assert!(!wb_sub.shown.knows_group(1));
    assert!(!wb_sub.blocks.contains_key(SequenceHash(95)));
    assert!(wb_sub.blocks.contains_key(SequenceHash(96)));
    assert_eq!(wb_sub.block_of_record(), Some(4));
}
