use std::cell::Cell;

use super::*;

fn tiered_group_store(
    group: u32,
    kind: Option<&str>,
    window: Option<u32>,
    tier: KvCacheTier,
    hashes: &[i64],
) -> KvCacheEvent {
    let mut ev = group_store(group, kind, window, hashes);
    if let Some(kv_cache_event::Data::Stored(stored)) = &mut ev.data {
        stored.tier = Some(tier as i32);
    }
    ev
}

fn tiered_removal_in(group: u32, tier: KvCacheTier, hashes: &[i64]) -> KvCacheEvent {
    KvCacheEvent {
        data: Some(kv_cache_event::Data::Removed(KvBlocksRemoved {
            block_hashes: hashes.to_vec(),
            tier: Some(tier as i32),
            group_idx: Some(group),
            ..Default::default()
        })),
        event_id: 0,
    }
}

fn cleared_event(ownership: Option<&str>) -> KvCacheEvent {
    KvCacheEvent {
        data: Some(kv_cache_event::Data::Cleared(KvCacheCleared {
            ownership: ownership.map(str::to_string),
        })),
        event_id: 0,
    }
}

fn chained_main_store(group: u32, hash: i64, parent: Option<i64>, tokens: &[u32]) -> KvCacheEvent {
    let mut stored = stored_event(hash, tokens);
    stored.parent_block_hash = parent;
    stored.group_idx = Some(group);
    stored.kv_cache_spec_kind = Some("full_attention".to_string());
    store_event(stored)
}

fn prefixes_for(blocks: &[&[u32]]) -> Vec<SequenceHash> {
    let content: Vec<ContentHash> = blocks.iter().map(|t| compute_content_hash(t)).collect();
    request_prefix_hashes(&content)
}

struct SplitRemovingIndex {
    inner: KvIndex,
    drop_from_held_only: Cell<Option<SequenceHash>>,
}

impl SplitRemovingIndex {
    fn new() -> Self {
        Self {
            inner: KvIndex::chain(),
            drop_from_held_only: Cell::new(None),
        }
    }
}

impl BlockIndex for SplitRemovingIndex {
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
        if let Some(extra) = self.drop_from_held_only.replace(None) {
            self.inner.apply_removed(worker, &[extra], held);
            return;
        }
        self.inner.apply_removed(worker, hashes, held);
    }

    fn apply_cleared(&self, worker: u32, held: &mut ChainBlockMap) {
        self.inner.apply_cleared(worker, held);
    }

    fn groups(&self, worker: u32) -> Arc<WorkerGroups> {
        <KvIndex as BlockIndex>::groups(&self.inner, worker)
    }
}

#[test]
fn host_removal_does_not_evict_device_group_copy() {
    let indexer = KvIndex::chain();
    let w1 = indexer.intern_worker("http://w1:8000").unwrap();
    let mut wb = WorkerIndexState::default();
    let prefixes = prefixes_for(&[&TOKENS, &SECOND]);

    apply_events(
        &[
            chained_main_store(0, 1, None, &TOKENS),
            chained_main_store(0, 2, Some(1), &SECOND),
            tiered_group_store(1, Some("mamba"), None, KvCacheTier::Device, &[1, 2]),
        ],
        w1,
        &indexer,
        &mut wb,
    );
    let view = wb.groups.clone().expect("group view");
    assert_eq!(view.cap(&prefixes, 2, 4).depth, 2);

    apply_events(
        &[tiered_removal_in(1, KvCacheTier::Host, &[2])],
        w1,
        &indexer,
        &mut wb,
    );
    assert_eq!(view.cap(&prefixes, 2, 4).depth, 2);
    assert_eq!(wb.counters.group_removals, 1);
    assert_eq!(wb.counters.unknown_copy, 1);

    apply_events(
        &[tiered_removal_in(1, KvCacheTier::Device, &[2])],
        w1,
        &indexer,
        &mut wb,
    );
    assert_eq!(view.cap(&prefixes, 2, 4).depth, 1);
    assert!(!wb.group_copies.contains_key(&(SequenceHash(2), 1)));
}

#[test]
fn pending_device_and_host_group_copies_survive_single_tier_removal() {
    let indexer = KvIndex::chain();
    let w1 = indexer.intern_worker("http://w1:8000").unwrap();
    let mut wb = WorkerIndexState::default();
    let prefixes = prefixes_for(&[&TOKENS]);

    apply_events(
        &[
            main_store_in(0, 10, &SECOND),
            tiered_group_store(1, Some("mamba"), None, KvCacheTier::Device, &[10]),
            tiered_group_store(1, Some("mamba"), None, KvCacheTier::Device, &[1]),
            tiered_group_store(1, Some("mamba"), None, KvCacheTier::Host, &[1]),
        ],
        w1,
        &indexer,
        &mut wb,
    );
    let view = wb.groups.clone().expect("group view");
    assert_eq!(wb.counters.group_blocks, 1);
    assert_eq!(view.pending_blocks(), 1);
    assert!(!wb.group_copies[&(SequenceHash(1), 1)].placed);

    apply_events(
        &[tiered_removal_in(1, KvCacheTier::Host, &[1])],
        w1,
        &indexer,
        &mut wb,
    );
    assert_eq!(view.pending_blocks(), 1);
    assert_eq!(wb.group_copies[&(SequenceHash(1), 1)].copies.device, 1);
    assert_eq!(wb.group_copies[&(SequenceHash(1), 1)].copies.host, 0);

    apply_events(&[main_store_in(0, 1, &TOKENS)], w1, &indexer, &mut wb);
    assert_eq!(wb.counters.group_blocks, 2);
    assert_eq!(view.pending_blocks(), 0);
    assert_eq!(view.retained_blocks(), 2);
    assert!(wb.group_copies[&(SequenceHash(1), 1)].placed);
    assert_eq!(view.cap(&prefixes, 1, 4).depth, 1);

    apply_events(
        &[tiered_removal_in(1, KvCacheTier::Device, &[1, 10])],
        w1,
        &indexer,
        &mut wb,
    );
    assert_eq!(view.retained_blocks(), 0);
    assert!(wb.group_copies.is_empty());
}

#[test]
fn unknown_group_removal_increments_unknown_copy_counter() {
    let indexer = KvIndex::chain();
    let w1 = indexer.intern_worker("http://w1:8000").unwrap();
    let mut wb = WorkerIndexState::default();

    apply_events(
        &[
            main_store_in(0, 1, &TOKENS),
            tiered_group_store(1, Some("mamba"), None, KvCacheTier::Device, &[1]),
        ],
        w1,
        &indexer,
        &mut wb,
    );
    assert_eq!(wb.counters.unknown_copy, 0);

    // Unmatched tier on an existing entry increments unknown_copy.
    apply_events(
        &[tiered_removal_in(1, KvCacheTier::Host, &[1])],
        w1,
        &indexer,
        &mut wb,
    );
    assert_eq!(wb.counters.unknown_copy, 1);

    // Missing hash entry increments unknown_copy.
    apply_events(
        &[tiered_removal_in(1, KvCacheTier::Device, &[999])],
        w1,
        &indexer,
        &mut wb,
    );
    assert_eq!(wb.counters.unknown_copy, 2);

    // Untracked removal tier counts untracked_tier instead of unknown_copy.
    apply_events(
        &[tiered_removal_in(1, KvCacheTier::Disk, &[1])],
        w1,
        &indexer,
        &mut wb,
    );
    assert_eq!(wb.counters.untracked_tier, 1);
    assert_eq!(wb.counters.unknown_copy, 2);
}

#[test]
fn duplicate_group_copies_respect_per_tier_cap_and_unplaced_counters() {
    let indexer = KvIndex::chain();
    let w1 = indexer.intern_worker("http://w1:8000").unwrap();
    let mut wb = WorkerIndexState::default();

    // Ten duplicate fresh blocks in one store cap at COPIES_CAP (8) while counting all 10 blocks.
    let ten_placed = [1i64; 10];
    let ten_pending = [99i64; 10];
    apply_events(
        &[
            main_store_in(0, 1, &TOKENS),
            tiered_group_store(1, Some("mamba"), None, KvCacheTier::Device, &ten_placed),
            tiered_group_store(1, Some("mamba"), None, KvCacheTier::Device, &ten_pending),
        ],
        w1,
        &indexer,
        &mut wb,
    );
    assert_eq!(wb.counters.group_blocks, 10);
    assert_eq!(wb.counters.group_unplaced, 10);
    assert_eq!(wb.counters.capped_copies, 4);
    assert_eq!(wb.group_copies[&(SequenceHash(1), 1)].copies.device, 8);
    assert_eq!(wb.group_copies[&(SequenceHash(99), 1)].copies.device, 8);

    // Additional copies on an existing entry also cap per tier independently across Device and Host.
    apply_events(
        &[
            tiered_group_store(1, Some("mamba"), None, KvCacheTier::Device, &[1, 99]),
            tiered_group_store(1, Some("mamba"), None, KvCacheTier::Host, &[1; 10]),
        ],
        w1,
        &indexer,
        &mut wb,
    );
    assert_eq!(wb.counters.group_blocks, 21);
    assert_eq!(wb.counters.group_unplaced, 11);
    assert_eq!(wb.counters.capped_copies, 8);
    assert_eq!(
        wb.group_copies[&(SequenceHash(1), 1)].copies,
        Copies { device: 8, host: 8 }
    );

    let view = wb.groups.clone().expect("group view");
    // Eight Device removals leave Host intact; eight Host removals then evict from the view.
    for _ in 0..8 {
        apply_events(
            &[tiered_removal_in(1, KvCacheTier::Device, &[1])],
            w1,
            &indexer,
            &mut wb,
        );
    }
    assert_eq!(view.retained_blocks(), 1);
    for _ in 0..7 {
        apply_events(
            &[tiered_removal_in(1, KvCacheTier::Host, &[1])],
            w1,
            &indexer,
            &mut wb,
        );
    }
    assert_eq!(view.retained_blocks(), 1);
    apply_events(
        &[tiered_removal_in(1, KvCacheTier::Host, &[1])],
        w1,
        &indexer,
        &mut wb,
    );
    assert_eq!(view.retained_blocks(), 0);
    assert!(!wb.group_copies.contains_key(&(SequenceHash(1), 1)));
}

#[test]
fn same_batch_host_group_store_and_removal_leaves_no_phantom_copy() {
    let indexer = KvIndex::chain();
    let w1 = indexer.intern_worker("http://w1:8000").unwrap();
    let mut wb = WorkerIndexState::default();

    apply_events(
        &[
            main_store_in(0, 1, &TOKENS),
            tiered_group_store(1, Some("mamba"), None, KvCacheTier::Device, &[1]),
        ],
        w1,
        &indexer,
        &mut wb,
    );
    let view = wb.groups.clone().expect("group view");
    assert_eq!(view.retained_blocks(), 1);

    // Same-batch Host store followed by Host removal must apply in wire order.
    apply_events(
        &[
            tiered_group_store(1, Some("mamba"), None, KvCacheTier::Host, &[1]),
            tiered_removal_in(1, KvCacheTier::Host, &[1]),
        ],
        w1,
        &indexer,
        &mut wb,
    );
    assert_eq!(wb.counters.unknown_copy, 0);
    assert_eq!(
        wb.group_copies[&(SequenceHash(1), 1)].copies,
        Copies { device: 1, host: 0 }
    );

    // Removing the remaining Device copy now evicts the block from the view cleanly.
    apply_events(
        &[tiered_removal_in(1, KvCacheTier::Device, &[1])],
        w1,
        &indexer,
        &mut wb,
    );
    assert_eq!(view.retained_blocks(), 0);
    assert!(wb.group_copies.is_empty());
}

#[test]
fn same_batch_group_store_before_clear_does_not_survive_clear() {
    let indexer = KvIndex::chain();
    let w1 = indexer.intern_worker("http://w1:8000").unwrap();
    let mut wb = WorkerIndexState::default();

    apply_events(
        &[
            main_store_in(0, 1, &TOKENS),
            tiered_group_store(1, Some("mamba"), None, KvCacheTier::Device, &[1]),
        ],
        w1,
        &indexer,
        &mut wb,
    );
    let view = wb.groups.clone().expect("group view");

    apply_events(
        &[
            tiered_group_store(1, Some("mamba"), None, KvCacheTier::Device, &[2]),
            cleared_event(None),
        ],
        w1,
        &indexer,
        &mut wb,
    );
    assert!(wb.group_copies.is_empty());
    assert_eq!(view.retained_blocks(), 0);
    assert_eq!(view.pending_blocks(), 0);
}

#[test]
fn foreign_and_remote_control_events_do_not_flush_deferred_group_stores() {
    let indexer = KvIndex::chain();
    let w1 = indexer.intern_worker("http://w1:8000").unwrap();
    let mut wb = WorkerIndexState::default();

    let mut foreign_rem = tiered_removal_in(1, KvCacheTier::Device, &[1]);
    if let Some(kv_cache_event::Data::Removed(r)) = &mut foreign_rem.data {
        r.ownership = Some("kvcr".to_string());
    }
    let mut remote_rem = tiered_removal_in(1, KvCacheTier::Device, &[1]);
    if let Some(kv_cache_event::Data::Removed(r)) = &mut remote_rem.data {
        r.locality = Some(KvCacheLocality::Remote as i32);
    }

    // Foreign/remote removals and foreign clears must not flush the deferred group store ahead of main.
    apply_events(
        &[
            tiered_group_store(1, Some("mamba"), None, KvCacheTier::Device, &[1]),
            foreign_rem,
            remote_rem,
            cleared_event(Some("kvcr")),
            main_store_in(0, 1, &TOKENS),
        ],
        w1,
        &indexer,
        &mut wb,
    );
    let view = wb.groups.clone().expect("group view");
    assert_eq!(wb.counters.group_unplaced, 0);
    assert_eq!(wb.counters.group_blocks, 1);
    assert_eq!(view.retained_blocks(), 1);
    assert!(wb.group_copies[&(SequenceHash(1), 1)].placed);
}

#[test]
fn twin_device_removal_preserves_host_twin_copy_and_group_view() {
    let indexer = KvIndex::chain();
    let w1 = indexer.intern_worker("http://w1:8000").unwrap();
    let mut wb = WorkerIndexState::default();

    // Store identical root content as Device hash 1 and Host twin hash 2, plus a Mamba entry on 1.
    let mut host_twin = stored_event(2, &TOKENS);
    host_twin.group_idx = Some(0);
    host_twin.kv_cache_spec_kind = Some("full_attention".to_string());
    host_twin.tier = Some(KvCacheTier::Host as i32);
    apply_events(
        &[
            main_store_in(0, 1, &TOKENS),
            store_event(host_twin),
            tiered_group_store(1, Some("mamba"), None, KvCacheTier::Device, &[1]),
        ],
        w1,
        &indexer,
        &mut wb,
    );
    let view = wb.groups.clone().expect("group view");
    assert_eq!(wb.blocks.len(), 2);
    assert_eq!(wb.copies[&SequenceHash(2)], Copies { device: 0, host: 1 });

    // Removing Device 1 empties the held map (primary + twin dropped) without clearing Host 2 or restarting view.
    apply_events(&[removal_in(0, 1)], w1, &indexer, &mut wb);
    assert_eq!(wb.blocks.len(), 0);
    assert_eq!(wb.copies[&SequenceHash(2)], Copies { device: 0, host: 1 });
    assert_eq!(view.pending_blocks(), 0);
    assert_eq!(view.retained_blocks(), 1);
    assert!(wb.group_copies[&(SequenceHash(1), 1)].placed);

    // Re-storing and removing Device 2 must keep the still-resident Host 2 copy alive.
    apply_events(&[main_store_in(0, 2, &TOKENS)], w1, &indexer, &mut wb);
    apply_events(&[removal_in(0, 2)], w1, &indexer, &mut wb);
    assert!(wb.blocks.contains_key(SequenceHash(2)));
    assert_eq!(wb.copies[&SequenceHash(2)], Copies { device: 0, host: 1 });
}

#[test]
fn untracked_and_rejected_promotion_stores_do_not_disable_group_rule() {
    let indexer = KvIndex::chain();
    let w1 = indexer.intern_worker("http://w1:8000").unwrap();
    let mut wb = WorkerIndexState::default();
    let prefixes = prefixes_for(&[&TOKENS, &SECOND]);

    // Seed main chain A -> B (width 4) and Mamba group 1 retaining only A (cap == 1).
    apply_events(
        &[
            chained_main_store(0, 1, None, &TOKENS),
            chained_main_store(0, 2, Some(1), &SECOND),
            tiered_group_store(1, Some("mamba"), None, KvCacheTier::Device, &[1]),
        ],
        w1,
        &indexer,
        &mut wb,
    );
    let view = wb.groups.clone().expect("group view");
    assert_eq!(view.cap(&prefixes, 2, 4).depth, 1);

    // Untracked Disk main store followed by Disk mamba store must keep the active State rule intact.
    let mut disk_main = stored_event(3, &THIRD);
    disk_main.group_idx = Some(1);
    disk_main.kv_cache_spec_kind = Some("full_attention".to_string());
    disk_main.tier = Some(KvCacheTier::Disk as i32);
    apply_events(&[store_event(disk_main)], w1, &indexer, &mut wb);
    assert!(wb.promoted_groups == 0);

    apply_events(
        &[tiered_group_store(
            1,
            Some("mamba"),
            None,
            KvCacheTier::Disk,
            &[1],
        )],
        w1,
        &indexer,
        &mut wb,
    );
    assert_eq!(view.cap(&prefixes, 2, 4).depth, 1);

    // Tokenless and narrower sub-block main stores also must not disable the active State rule.
    let mut tokenless_main = stored_event(4, &[]);
    tokenless_main.group_idx = Some(1);
    tokenless_main.kv_cache_spec_kind = Some("full_attention".to_string());
    apply_events(&[store_event(tokenless_main)], w1, &indexer, &mut wb);
    assert!(wb.promoted_groups == 0);
    assert_eq!(view.cap(&prefixes, 2, 4).depth, 1);

    apply_events(
        &[tiered_group_store(
            1,
            Some("mamba"),
            None,
            KvCacheTier::Disk,
            &[1],
        )],
        w1,
        &indexer,
        &mut wb,
    );
    let mut narrow_main = stored_width(5, 2, &[10, 20], None);
    narrow_main.group_idx = Some(1);
    narrow_main.kv_cache_spec_kind = Some("full_attention".to_string());
    apply_events(&[store_event(narrow_main)], w1, &indexer, &mut wb);
    assert!(wb.promoted_groups == 0);
    assert_eq!(view.cap(&prefixes, 2, 4).depth, 1);
}

#[test]
fn unrelated_disk_and_disjoint_removals_do_not_flush_deferred_group_stores() {
    let indexer = KvIndex::chain();
    let w1 = indexer.intern_worker("http://w1:8000").unwrap();
    let mut wb = WorkerIndexState::default();
    let one = compute_request_content_hashes(&TOKENS, 4);

    apply_events(
        &[
            main_store_in(0, 1, &TOKENS),
            group_store(1, Some("mamba"), None, &[99]),
            group_store(2, Some("mamba"), None, &[88]),
        ],
        w1,
        &indexer,
        &mut wb,
    );

    // Disk removal on same (group, hash), Device removal on disjoint hash, and Device removal on
    // another group must not flush kindless_store(1, 1) ahead of main_store_in(1, 8).
    apply_events(
        &[
            kindless_store(1, 1, &TOKENS),
            tiered_removal_in(1, KvCacheTier::Disk, &[1]),
            tiered_removal_in(1, KvCacheTier::Device, &[999]),
            tiered_removal_in(2, KvCacheTier::Device, &[1]),
            main_store_in(1, 8, &SECOND),
        ],
        w1,
        &indexer,
        &mut wb,
    );
    assert!(!wb.shown.knows_group(1));
    assert_eq!(wb.counters.duplicate_copies, 1);
    assert_eq!(indexer.current_size(), 2);

    apply_events(&[removal_in(1, 1)], w1, &indexer, &mut wb);
    assert!(routable(&indexer, w1, &one));
    assert_eq!(indexer.current_size(), 2);

    // Cross-tier tracked removal on the SAME (group, hash) still flushes to preserve lingering blocks.
    let w2 = indexer.intern_worker("http://w2:8000").unwrap();
    let mut wb2 = WorkerIndexState::default();
    apply_events(
        &[
            main_store_in(0, 1, &TOKENS),
            tiered_group_store(1, Some("mamba"), None, KvCacheTier::Host, &[1]),
        ],
        w2,
        &indexer,
        &mut wb2,
    );
    let view2 = wb2.groups.clone().expect("group view");
    apply_events(&[removal_in(0, 1)], w2, &indexer, &mut wb2);
    assert_eq!(view2.retained_blocks(), 1);
    apply_events(
        &[
            tiered_group_store(1, Some("mamba"), None, KvCacheTier::Device, &[1]),
            tiered_removal_in(1, KvCacheTier::Host, &[1]),
        ],
        w2,
        &indexer,
        &mut wb2,
    );
    assert_eq!(view2.retained_blocks(), 1);
    assert!(wb2.group_copies[&(SequenceHash(1), 1)].placed);
    assert_eq!(
        wb2.group_copies[&(SequenceHash(1), 1)].copies,
        Copies { device: 1, host: 0 }
    );
}

#[test]
fn exact_per_hash_placement_on_split_diverged_complete_view() {
    let indexer = SplitRemovingIndex::new();
    let w1 = indexer.inner.intern_worker("http://w1:8000").unwrap();
    let mut wb = WorkerIndexState::default();

    apply_events(
        &[
            main_store_in(0, 1, &TOKENS),
            main_store_in(0, 2, &SECOND),
            tiered_group_store(1, Some("mamba"), None, KvCacheTier::Device, &[2]),
        ],
        w1,
        &indexer,
        &mut wb,
    );
    let view = wb.groups.clone().expect("group view");
    assert!(view.is_complete());

    // Diverge held from view: drop block 1 from held while block 1 stays named in the complete view.
    indexer.drop_from_held_only.set(Some(SequenceHash(1)));
    apply_events(&[removal_in(0, 999)], w1, &indexer, &mut wb);
    assert!(!wb.blocks.contains_key(SequenceHash(1)));
    assert_eq!(view.named_blocks(), 2);

    // Leave exactly one pending slot open at GROUP_PENDING_CAP - 1.
    let filler: Vec<SequenceHash> = (10_000..10_000 + (GROUP_PENDING_CAP - 1) as u64)
        .map(SequenceHash)
        .collect();
    assert_eq!(view.waiting(1u16 << 2, &filler), GROUP_PENDING_CAP - 1);
    assert_eq!(view.pending_blocks(), GROUP_PENDING_CAP - 1);

    // Store [still-named 1, fresh unplaced 3]: 1 lands placed (0 pending slots), 3 takes the 1 slot.
    apply_events(
        &[tiered_group_store(
            1,
            Some("mamba"),
            None,
            KvCacheTier::Device,
            &[1, 3],
        )],
        w1,
        &indexer,
        &mut wb,
    );
    assert!(wb.group_copies[&(SequenceHash(1), 1)].placed);
    assert!(!wb.group_copies[&(SequenceHash(3), 1)].placed);
    assert_eq!(view.pending_blocks(), GROUP_PENDING_CAP);
    assert_eq!(view.dropped_blocks(), 0);

    // Removing 3 must now find its copy record and evict 3 from the pending queue.
    apply_events(
        &[tiered_removal_in(1, KvCacheTier::Device, &[3])],
        w1,
        &indexer,
        &mut wb,
    );
    assert!(!wb.group_copies.contains_key(&(SequenceHash(3), 1)));
    assert_eq!(view.pending_blocks(), GROUP_PENDING_CAP - 1);
}

#[test]
fn restart_groups_prunes_excess_placed_hashes_and_updates_dropped_count() {
    // Partial room (room = 1) with three placed hashes keeps one and prunes two cleanly.
    let indexer = EmptyingCapIndex {
        inner: KvIndex::chain(),
        empty_next: Cell::new(false),
    };
    let w1 = indexer.inner.intern_worker("http://w1:8000").unwrap();
    let mut wb = WorkerIndexState::default();

    apply_events(
        &[
            main_store_in(0, 1, &TOKENS),
            main_store_in(0, 2, &SECOND),
            main_store_in(0, 3, &THIRD),
            tiered_group_store(1, Some("mamba"), None, KvCacheTier::Device, &[1, 2, 3]),
        ],
        w1,
        &indexer,
        &mut wb,
    );
    let view = wb.groups.clone().expect("group view");
    let filler: Vec<SequenceHash> = (10_000..10_000 + (GROUP_PENDING_CAP - 1) as u64)
        .map(SequenceHash)
        .collect();
    assert_eq!(view.waiting(1u16 << 2, &filler), GROUP_PENDING_CAP - 1);

    indexer.empty_next.set(true);
    let mut host_refusal = stored_event(1, &TOKENS);
    host_refusal.group_idx = Some(0);
    host_refusal.kv_cache_spec_kind = Some("full_attention".to_string());
    host_refusal.tier = Some(KvCacheTier::Host as i32);
    apply_events(&[store_event(host_refusal)], w1, &indexer, &mut wb);

    assert_eq!(wb.blocks.len(), 0);
    assert_eq!(view.pending_blocks(), GROUP_PENDING_CAP);
    assert_eq!(view.dropped_blocks(), 2);
    assert_eq!(wb.counters.group_dropped, 2);
    assert_eq!(wb.group_copies.len(), 1);
    assert!(wb.group_copies.values().all(|entry| !entry.placed));

    // Re-storing all three main and group blocks after the restart restores them without ghosts.
    apply_events(
        &[
            main_store_in(0, 1, &TOKENS),
            main_store_in(0, 2, &SECOND),
            main_store_in(0, 3, &THIRD),
            tiered_group_store(1, Some("mamba"), None, KvCacheTier::Device, &[1, 2, 3]),
        ],
        w1,
        &indexer,
        &mut wb,
    );
    assert_eq!(view.retained_blocks(), 3);
    assert_eq!(wb.group_copies.len(), 3);
    assert!(wb.group_copies.values().all(|entry| entry.placed));
}

#[test]
fn store_group_copies_reuses_other_group_pending_slot_at_full_pending_cap() {
    let indexer = KvIndex::chain();
    let w1 = indexer.intern_worker("http://w1:8000").unwrap();
    let mut wb = WorkerIndexState::default();

    apply_events(
        &[
            main_store_in(0, 1, &TOKENS),
            tiered_group_store(2, Some("mamba"), None, KvCacheTier::Device, &[50]),
        ],
        w1,
        &indexer,
        &mut wb,
    );
    let view = wb.groups.clone().expect("group view");
    let filler: Vec<SequenceHash> = (10_000..10_000 + (GROUP_PENDING_CAP - 1) as u64)
        .map(SequenceHash)
        .collect();
    assert_eq!(view.waiting(1u16 << 3, &filler), GROUP_PENDING_CAP - 1);
    assert_eq!(view.pending_blocks(), GROUP_PENDING_CAP);

    // Block 60 is dropped at full cap, while block 50 reuses group 2's existing pending slot.
    apply_events(
        &[tiered_group_store(
            1,
            Some("mamba"),
            None,
            KvCacheTier::Device,
            &[60, 50],
        )],
        w1,
        &indexer,
        &mut wb,
    );
    assert_eq!(view.dropped_blocks(), 1);
    assert_eq!(wb.counters.group_dropped, 1);
    assert!(!wb.group_copies.contains_key(&(SequenceHash(60), 1)));
    assert!(wb.group_copies.contains_key(&(SequenceHash(50), 1)));
    assert!(!wb.group_copies[&(SequenceHash(50), 1)].placed);
}

#[test]
fn signal_migration_merges_device_and_host_copies_with_cap_and_drops_at_full_pending_cap() {
    let indexer = KvIndex::chain();
    let w1 = indexer.intern_worker("http://w1:8000").unwrap();
    let mut wb = WorkerIndexState::default();

    // Seed group 1 with both a Device+Host main signal copy and an existing Device+Host group copy on block 1.
    let mut host_win = stored_event(1, &TOKENS);
    host_win.group_idx = Some(1);
    host_win.kv_cache_spec_kind = Some("sliding_window".to_string());
    host_win.tier = Some(KvCacheTier::Host as i32);
    apply_events(
        &[
            window_only_store(1, 1, None, &TOKENS),
            store_event(host_win),
            window_only_store(1, 2, None, &SECOND),
            tiered_group_store(
                1,
                Some("sliding_window"),
                Some(64),
                KvCacheTier::Device,
                &[1],
            ),
            tiered_group_store(1, Some("sliding_window"), Some(64), KvCacheTier::Host, &[1]),
        ],
        w1,
        &indexer,
        &mut wb,
    );

    // Main group arrival migrates block 1 additively (device: 2, host: 2) and block 2 fresh (device: 1).
    apply_events(&[main_store_in(0, 1, &TOKENS)], w1, &indexer, &mut wb);
    assert!(wb.copies.is_empty());
    assert_eq!(
        wb.group_copies[&(SequenceHash(1), 1)].copies,
        Copies { device: 2, host: 2 }
    );
    assert!(wb.group_copies[&(SequenceHash(1), 1)].placed);
    assert_eq!(
        wb.group_copies[&(SequenceHash(2), 1)].copies,
        Copies { device: 1, host: 0 }
    );
    assert!(!wb.group_copies[&(SequenceHash(2), 1)].placed);

    // At full PENDING_CAP, dropped fresh signal blocks are not recorded in group_copies.
    let w2 = indexer.intern_worker("http://w2:8000").unwrap();
    let mut wb2 = WorkerIndexState::default();
    apply_events(
        &[window_only_store(1, 1, None, &TOKENS)],
        w2,
        &indexer,
        &mut wb2,
    );
    let view2 = wb2.view(&indexer, w2);
    let filler: Vec<SequenceHash> = (10_000..10_000 + GROUP_PENDING_CAP as u64)
        .map(SequenceHash)
        .collect();
    assert_eq!(view2.waiting(1u16 << 2, &filler), GROUP_PENDING_CAP);
    apply_events(&[main_store_in(0, 2, &SECOND)], w2, &indexer, &mut wb2);
    assert_eq!(view2.dropped_blocks(), 1);
    assert_eq!(wb2.counters.group_dropped, 1);
    assert!(!wb2.group_copies.contains_key(&(SequenceHash(1), 1)));

    // Partial-room signal migration queues fitting hashes and drops overflow past PENDING_CAP.
    let w3 = indexer.intern_worker("http://w3:8000").unwrap();
    let mut wb3 = WorkerIndexState::default();
    apply_events(
        &[
            window_only_store(1, 1, None, &TOKENS),
            window_only_store(1, 2, None, &SECOND),
            window_only_store(1, 3, None, &THIRD),
        ],
        w3,
        &indexer,
        &mut wb3,
    );
    apply_events(
        &[tiered_group_store(
            2,
            Some("mamba"),
            None,
            KvCacheTier::Device,
            &[2],
        )],
        w3,
        &indexer,
        &mut wb3,
    );
    let view3 = wb3.groups.clone().expect("group view");
    assert_eq!(view3.pending_blocks(), 1);
    let partial_filler: Vec<SequenceHash> = (10_000..10_000 + (GROUP_PENDING_CAP - 2) as u64)
        .map(SequenceHash)
        .collect();
    assert_eq!(
        view3.waiting(1u16 << 3, &partial_filler),
        GROUP_PENDING_CAP - 2
    );
    assert_eq!(view3.pending_blocks(), GROUP_PENDING_CAP - 1);

    apply_events(&[main_store_in(0, 99, &THIRD)], w3, &indexer, &mut wb3);
    assert_eq!(view3.pending_blocks(), GROUP_PENDING_CAP);
    assert_eq!(view3.dropped_blocks(), 1);
    assert_eq!(wb3.counters.group_dropped, 1);
    assert!(wb3.group_copies.contains_key(&(SequenceHash(2), 1)));
    assert_eq!(wb3.group_copies.len(), 3);
}

#[test]
fn multi_signal_restart_refreshes_group_dropped_counter() {
    let indexer = KvIndex::chain();
    let w1 = indexer.intern_worker("http://w1:8000").unwrap();
    let mut wb = WorkerIndexState::default();

    apply_events(
        &[
            window_only_store(1, 1, None, &TOKENS),
            tiered_group_store(3, Some("mamba"), None, KvCacheTier::Device, &[99]),
            window_only_store(2, 2, None, &SECOND),
            tiered_group_store(3, Some("mamba"), None, KvCacheTier::Device, &[2]),
        ],
        w1,
        &indexer,
        &mut wb,
    );
    let view = wb.groups.clone().expect("group view");
    assert!(wb.group_copies[&(SequenceHash(2), 3)].placed);
    assert_eq!(wb.counters.group_dropped, 0);

    let filler: Vec<SequenceHash> = (10_000..10_000 + (GROUP_PENDING_CAP - 1) as u64)
        .map(SequenceHash)
        .collect();
    assert_eq!(view.waiting(1u16 << 4, &filler), GROUP_PENDING_CAP - 1);
    assert_eq!(view.pending_blocks(), GROUP_PENDING_CAP);

    apply_events(&[main_store_in(0, 3, &THIRD)], w1, &indexer, &mut wb);
    assert_eq!(view.dropped_blocks(), 1);
    assert_eq!(wb.counters.group_dropped, 1);
    assert!(!wb.group_copies.contains_key(&(SequenceHash(2), 3)));
}

#[test]
fn promoted_group_redemotion_reactivates_view_without_double_counting_copies() {
    let indexer = KvIndex::chain();
    let w1 = indexer.intern_worker("http://w1:8000").unwrap();
    let mut wb = WorkerIndexState::default();
    let prefixes = prefixes_for(&[&TOKENS]);

    apply_events(
        &[
            main_store_in(0, 1, &TOKENS),
            tiered_group_store(1, Some("mamba"), None, KvCacheTier::Device, &[1]),
        ],
        w1,
        &indexer,
        &mut wb,
    );
    let view = wb.groups.clone().expect("group view");
    assert_eq!(view.cap(&prefixes, 1, 4).depth, 1);

    // Promote group 1 to Main, resetting its learned view entry and recording promoted_groups.
    apply_events(&[main_store_in(1, 2, &SECOND)], w1, &indexer, &mut wb);
    assert!(wb.promoted_groups & (1 << 1) != 0);

    // Re-demoting group 1 on existing placed block 1 reactivates the view without extra copies.
    apply_events(
        &[tiered_group_store(
            1,
            Some("mamba"),
            None,
            KvCacheTier::Device,
            &[1],
        )],
        w1,
        &indexer,
        &mut wb,
    );
    assert_eq!(wb.promoted_groups & (1 << 1), 0);
    assert_eq!(view.cap(&prefixes, 1, 4).depth, 1);
    assert_eq!(wb.group_copies[&(SequenceHash(1), 1)].copies.device, 2);

    // Two removals match the two Device copies and leave the view and group_copies empty.
    apply_events(&[removal_in(1, 1), removal_in(1, 1)], w1, &indexer, &mut wb);
    assert_eq!(view.retained_blocks(), 0);
    assert!(wb.group_copies.is_empty());

    // Fresh placed store and main_stored promotion also clear promoted_groups cleanly.
    apply_events(
        &[
            tiered_group_store(1, Some("mamba"), None, KvCacheTier::Device, &[3]),
            main_store_in(1, 4, &THIRD),
        ],
        w1,
        &indexer,
        &mut wb,
    );
    assert!(wb.promoted_groups & (1 << 1) != 0);
    apply_events(&[main_store_in(0, 3, &TOKENS)], w1, &indexer, &mut wb);
    assert_eq!(wb.promoted_groups & (1 << 1), 0);

    apply_events(&[cleared_event(None)], w1, &indexer, &mut wb);
    assert_eq!(wb.promoted_groups, 0);
}

#[test]
fn incomplete_view_places_named_blocks_and_queues_unnamed_blocks_per_hash() {
    let indexer = KvIndex::chain();
    let w1 = indexer.intern_worker("http://w1:8000").unwrap();
    let mut wb = WorkerIndexState::default();

    // Index block 1 before the group view exists so the view starts incomplete.
    apply_events(&[main_store_in(0, 1, &TOKENS)], w1, &indexer, &mut wb);
    apply_events(
        &[
            main_store_in(0, 2, &SECOND),
            tiered_group_store(1, Some("mamba"), None, KvCacheTier::Device, &[1, 2, 9]),
        ],
        w1,
        &indexer,
        &mut wb,
    );
    let view = wb.groups.clone().expect("group view");
    assert!(!view.is_complete());
    assert!(!wb.group_copies[&(SequenceHash(1), 1)].placed);
    assert!(wb.group_copies[&(SequenceHash(2), 1)].placed);
    assert!(!wb.group_copies[&(SequenceHash(9), 1)].placed);
    assert_eq!(wb.counters.group_blocks, 1);
    assert_eq!(wb.counters.group_unplaced, 2);
}

#[test]
fn unmasked_group_index_above_15_bypasses_group_copies_without_leaking() {
    let indexer = KvIndex::chain();
    let w1 = indexer.intern_worker("http://w1:8000").unwrap();
    let mut wb = WorkerIndexState::default();

    apply_events(
        &[
            main_store_in(0, 1, &TOKENS),
            tiered_group_store(16, Some("mamba"), None, KvCacheTier::Device, &[1, 2]),
        ],
        w1,
        &indexer,
        &mut wb,
    );
    assert!(wb.group_copies.is_empty());
    assert_eq!(wb.counters.group_blocks, 0);
    assert_eq!(wb.counters.group_unplaced, 2);

    apply_events(
        &[tiered_removal_in(16, KvCacheTier::Device, &[1])],
        w1,
        &indexer,
        &mut wb,
    );
    assert_eq!(wb.counters.group_removals, 1);
    assert_eq!(wb.counters.unknown_copy, 0);

    apply_events(&[main_store_in(16, 2, &SECOND)], w1, &indexer, &mut wb);
    assert!(wb.promoted_groups == 0);

    // Restarting from a single unmasked signal group (>= 16) marks the view late and incomplete.
    let w2 = indexer.intern_worker("http://w2:8000").unwrap();
    let mut wb2 = WorkerIndexState::default();
    apply_events(
        &[window_only_store(16, 1, None, &TOKENS)],
        w2,
        &indexer,
        &mut wb2,
    );
    apply_events(&[main_store_in(0, 2, &SECOND)], w2, &indexer, &mut wb2);
    let view2 = wb2.groups.clone().expect("group view");
    assert_eq!(wb2.counters.group_view_late, 1);
    assert!(!view2.is_complete());
}

fn host_window_store(group: u32, hash: i64, tokens: &[u32]) -> KvCacheEvent {
    let mut s = stored_event(hash, tokens);
    s.group_idx = Some(group);
    s.kv_cache_spec_kind = Some("sliding_window".to_string());
    s.tier = Some(KvCacheTier::Host as i32);
    store_event(s)
}

#[test]
fn untracked_disk_main_does_not_block_later_tracked_promotion_from_retiring_rule() {
    let indexer = KvIndex::chain();
    let w1 = indexer.intern_worker("http://w1:8000").unwrap();
    let mut wb = WorkerIndexState::default();
    let prefixes = prefixes_for(&[&TOKENS, &SECOND]);

    let seed = [
        chained_main_store(0, 1, None, &TOKENS),
        chained_main_store(0, 2, Some(1), &SECOND),
        tiered_group_store(1, Some("mamba"), None, KvCacheTier::Device, &[1]),
    ];
    apply_events(&seed, w1, &indexer, &mut wb);
    let view = wb.groups.clone().expect("group view");
    assert_eq!(view.cap(&prefixes, 2, 4).depth, 1);

    let mut disk_main = stored_event(3, &THIRD);
    disk_main.group_idx = Some(1);
    disk_main.kv_cache_spec_kind = Some("full_attention".to_string());
    disk_main.tier = Some(KvCacheTier::Disk as i32);
    apply_events(&[store_event(disk_main)], w1, &indexer, &mut wb);
    assert_eq!(view.cap(&prefixes, 2, 4).depth, 1);
    assert_ne!(wb.active_groups & (1 << 1), 0);

    apply_events(&[main_store_in(1, 3, &THIRD)], w1, &indexer, &mut wb);
    assert_eq!(view.cap(&prefixes, 2, 4).depth, 2);
    assert_eq!(wb.active_groups & (1 << 1), 0);
    assert_ne!(wb.promoted_groups & (1 << 1), 0);
}

#[test]
fn unmatched_host_removal_does_not_flush_deferred_device_kindless_store() {
    let indexer = KvIndex::chain();
    let w1 = indexer.intern_worker("http://w1:8000").unwrap();
    let mut wb = WorkerIndexState::default();
    let one = compute_request_content_hashes(&TOKENS, 4);

    let setup = [
        main_store_in(0, 1, &TOKENS),
        group_store(1, Some("mamba"), None, &[99]),
    ];
    apply_events(&setup, w1, &indexer, &mut wb);

    let batch = [
        kindless_store(1, 1, &TOKENS),
        tiered_removal_in(1, KvCacheTier::Host, &[1]),
        main_store_in(1, 8, &SECOND),
    ];
    apply_events(&batch, w1, &indexer, &mut wb);
    assert!(!wb.shown.knows_group(1));
    assert_eq!(wb.counters.duplicate_copies, 1);
    assert_eq!(indexer.current_size(), 2);

    apply_events(&[removal_in(1, 1)], w1, &indexer, &mut wb);
    assert!(routable(&indexer, w1, &one));
    apply_events(&[removal_in(0, 1)], w1, &indexer, &mut wb);
    assert!(!routable(&indexer, w1, &one));

    // When a Host group copy does already exist, a cross-tier Host removal flushes a deferred
    // Device store for the same (group, hash) so the block stays retained on Device.
    let w2 = indexer.intern_worker("http://w2:8000").unwrap();
    let mut wb2 = WorkerIndexState::default();
    let host_seed = [
        main_store_in(0, 1, &TOKENS),
        tiered_group_store(1, Some("mamba"), None, KvCacheTier::Host, &[1]),
    ];
    apply_events(&host_seed, w2, &indexer, &mut wb2);
    let view2 = wb2.groups.clone().expect("group view");
    let flush = [
        tiered_group_store(1, Some("mamba"), None, KvCacheTier::Device, &[1]),
        tiered_removal_in(1, KvCacheTier::Host, &[1]),
    ];
    apply_events(&flush, w2, &indexer, &mut wb2);
    assert_eq!(view2.retained_blocks(), 1);
    assert_eq!(
        wb2.group_copies[&(SequenceHash(1), 1)].copies,
        Copies { device: 1, host: 0 }
    );
}

#[test]
fn deferred_mamba_before_same_group_full_attention_does_not_redirect_main_removal() {
    let indexer = KvIndex::chain();

    // Untracked Disk mamba before same-group full_attention + Device removal in one batch.
    let w1 = indexer.intern_worker("http://w1:8000").unwrap();
    let mut wb1 = WorkerIndexState::default();
    let disk_batch = [
        tiered_group_store(1, Some("mamba"), None, KvCacheTier::Disk, &[1]),
        main_store_in(1, 1, &TOKENS),
        removal_in(1, 1),
    ];
    apply_events(&disk_batch, w1, &indexer, &mut wb1);
    assert!(!wb1.shown.knows_group(1));
    assert_eq!(wb1.blocks.len(), 0);
    assert_eq!(indexer.current_size(), 0);

    // Tracked Device mamba before same-group full_attention + Device removal in one batch.
    let w2 = indexer.intern_worker("http://w2:8000").unwrap();
    let mut wb2 = WorkerIndexState::default();
    let dev_batch = [
        tiered_group_store(1, Some("mamba"), None, KvCacheTier::Device, &[1]),
        main_store_in(1, 1, &TOKENS),
        removal_in(1, 1),
    ];
    apply_events(&dev_batch, w2, &indexer, &mut wb2);
    assert!(!wb2.shown.knows_group(1));
    assert_eq!(wb2.active_groups & (1 << 1), 0);
    assert_eq!(wb2.blocks.len(), 0);

    // Tracked Device mamba on hash X before same-group full_attention on hash Y:
    // a subsequent batch's Device removal of Y must still hit Main and evict Y.
    let w3 = indexer.intern_worker("http://w3:8000").unwrap();
    let mut wb3 = WorkerIndexState::default();
    let split = [
        tiered_group_store(1, Some("mamba"), None, KvCacheTier::Device, &[10]),
        main_store_in(1, 20, &SECOND),
    ];
    apply_events(&split, w3, &indexer, &mut wb3);
    assert!(!wb3.shown.knows_group(1));
    assert_eq!(wb3.active_groups & (1 << 1), 0);
    apply_events(&[removal_in(1, 20)], w3, &indexer, &mut wb3);
    assert_eq!(wb3.blocks.len(), 0);
}

#[test]
fn main_group_shown_migrates_twin_pruned_host_copy_absent_from_blocks() {
    let indexer = KvIndex::chain();
    let w1 = indexer.intern_worker("http://w1:8000").unwrap();
    let mut wb = WorkerIndexState::default();

    let twins = [
        window_only_store(1, 1, None, &TOKENS),
        host_window_store(1, 2, &TOKENS),
    ];
    apply_events(&twins, w1, &indexer, &mut wb);
    // Removing Device A twin-prunes Host B from wb.blocks while wb.copies[B] survives.
    apply_events(&[removal_in(1, 1)], w1, &indexer, &mut wb);
    assert_eq!(wb.blocks.len(), 0);
    assert_eq!(wb.copies[&SequenceHash(2)], Copies { device: 0, host: 1 });

    // Main arrival triggers main_group_shown; Host twin B migrates into view.waiting and promotes on main_stored.
    apply_events(&[main_store_in(0, 2, &TOKENS)], w1, &indexer, &mut wb);
    let view = wb.groups.clone().expect("group view");
    assert_eq!(wb.counters.main_signal_dropped, 0);
    assert_eq!(view.retained_blocks(), 1);
    assert!(wb.group_copies[&(SequenceHash(2), 1)].placed);
    assert_eq!(
        wb.group_copies[&(SequenceHash(2), 1)].copies,
        Copies { device: 0, host: 1 }
    );

    // Device group store + Device group removal of B keeps B retained via its migrated Host copy.
    let dev_cycle = [
        tiered_group_store(
            1,
            Some("sliding_window"),
            Some(64),
            KvCacheTier::Device,
            &[2],
        ),
        tiered_removal_in(1, KvCacheTier::Device, &[2]),
    ];
    apply_events(&dev_cycle, w1, &indexer, &mut wb);
    assert_eq!(view.retained_blocks(), 1);
    assert_eq!(
        wb.group_copies[&(SequenceHash(2), 1)].copies,
        Copies { device: 0, host: 1 }
    );

    // Host group removal of B now drops B cleanly.
    let rem_host = tiered_removal_in(1, KvCacheTier::Host, &[2]);
    apply_events(&[rem_host], w1, &indexer, &mut wb);
    assert_eq!(view.retained_blocks(), 0);
    assert!(wb.group_copies.is_empty());

    // Kindless fallback blocks stored before main arrival also migrate into the single signal group.
    let w2 = indexer.intern_worker("http://w2:8000").unwrap();
    let mut wb2 = WorkerIndexState::default();
    apply_events(
        &[window_only_store(1, 1, None, &TOKENS)],
        w2,
        &indexer,
        &mut wb2,
    );
    apply_events(&[kindless_store(2, 2, &SECOND)], w2, &indexer, &mut wb2);
    apply_events(&[main_store_in(0, 2, &SECOND)], w2, &indexer, &mut wb2);
    let view2 = wb2.groups.clone().expect("group view");
    assert_eq!(view2.retained_blocks(), 1);
    assert!(wb2.group_copies[&(SequenceHash(2), 1)].placed);
    assert_eq!(
        wb2.group_copies[&(SequenceHash(2), 1)].copies,
        Copies { device: 1, host: 0 }
    );
}

#[test]
fn active_group_rule_retires_after_clear_and_resets_when_view_is_replaced() {
    let indexer = KvIndex::chain();
    let w1 = indexer.intern_worker("http://w1:8000").unwrap();
    let mut wb = WorkerIndexState::default();
    let prefixes = prefixes_for(&[&TOKENS, &SECOND]);

    // Seed A -> B on group 0 and Mamba group 1 retaining A (cap == 1).
    let mamba = tiered_group_store(1, Some("mamba"), None, KvCacheTier::Device, &[1]);
    let seed = [
        chained_main_store(0, 1, None, &TOKENS),
        chained_main_store(0, 2, Some(1), &SECOND),
        mamba.clone(),
    ];
    apply_events(&seed, w1, &indexer, &mut wb);
    let view = wb.groups.clone().expect("group view");
    assert_eq!(view.cap(&prefixes, 2, 4).depth, 1);
    assert_ne!(wb.active_groups & (1 << 1), 0);

    // Cleared preserves learned group rules; active_groups stays set so promotion retires group 1.
    apply_events(&[cleared_event(None)], w1, &indexer, &mut wb);
    assert_ne!(wb.active_groups & (1 << 1), 0);
    let reseed = [
        chained_main_store(0, 1, None, &TOKENS),
        chained_main_store(0, 2, Some(1), &SECOND),
        main_store_in(1, 3, &THIRD),
    ];
    apply_events(&reseed, w1, &indexer, &mut wb);
    assert_eq!(view.cap(&prefixes, 2, 4).depth, 2);
    assert_eq!(wb.active_groups & (1 << 1), 0);

    // index_emptied_in keeps active_groups when the view is unchanged, and resets it when replaced.
    apply_events(&[mamba], w1, &indexer, &mut wb);
    assert_ne!(wb.active_groups & (1 << 1), 0);
    wb.index_emptied_in(&indexer, w1);
    assert_ne!(wb.active_groups & (1 << 1), 0);
    indexer.groups().remove(w1);
    wb.index_emptied_in(&indexer, w1);
    let replaced = wb.groups.clone().expect("replaced group view");
    assert!(!Arc::ptr_eq(&view, &replaced));
    assert_eq!(wb.active_groups, 0);
}

#[test]
fn selective_flush_preserves_newer_sliding_window_rule_in_wire_order() {
    let indexer = KvIndex::chain();
    let w1 = indexer.intern_worker("http://w1:8000").unwrap();
    let mut wb = WorkerIndexState::default();
    let prefixes = prefixes_for(&[&TOKENS, &SECOND]);

    // In one width-4 batch, window=4 on B precedes window=8 on C, then C is removed.
    // Learning specs in wire order ensures replaying B does not overwrite window=8 with window=4.
    let batch = [
        chained_main_store(0, 1, None, &TOKENS),
        chained_main_store(0, 2, Some(1), &SECOND),
        tiered_group_store(
            1,
            Some("sliding_window"),
            Some(4),
            KvCacheTier::Device,
            &[2],
        ),
        tiered_group_store(
            1,
            Some("sliding_window"),
            Some(8),
            KvCacheTier::Device,
            &[3],
        ),
        tiered_removal_in(1, KvCacheTier::Device, &[3]),
    ];
    apply_events(&batch, w1, &indexer, &mut wb);
    let view = wb.groups.clone().expect("group view");
    assert_eq!(view.retained_blocks(), 1);
    assert_eq!(view.cap(&prefixes, 2, 4).depth, 0);
}

#[test]
fn large_deferred_store_with_many_disjoint_removals_and_multi_store_wire_order() {
    let indexer = KvIndex::chain();
    let w1 = indexer.intern_worker("http://w1:8000").unwrap();
    let mut wb = WorkerIndexState::default();

    // Seed main block 1 and build a 16,000-hash deferred store followed by 8,000 disjoint removals.
    apply_events(&[main_store_in(0, 1, &TOKENS)], w1, &indexer, &mut wb);
    let hashes: Vec<i64> = (1..=16_000).collect();
    let mut batch = Vec::with_capacity(8_002);
    batch.push(tiered_group_store(
        1,
        Some("mamba"),
        None,
        KvCacheTier::Device,
        &hashes,
    ));
    for disjoint in 100_000..108_000 {
        batch.push(tiered_removal_in(1, KvCacheTier::Device, &[disjoint]));
    }
    apply_events(&batch, w1, &indexer, &mut wb);
    assert_eq!(wb.group_copies.len(), 16_000);
    assert_eq!(wb.counters.unknown_copy, 8_000);

    // Multiple deferred stores matching a removal flush in wire order, including cross-tier chaining
    // ([Host store(1, 2), Device store(1, 2), Host removal(1, 2)] keeps Device copy live).
    let w2 = indexer.intern_worker("http://w2:8000").unwrap();
    let mut wb2 = WorkerIndexState::default();
    let chained = [
        tiered_group_store(1, Some("mamba"), None, KvCacheTier::Host, &[2]),
        tiered_group_store(1, Some("mamba"), None, KvCacheTier::Device, &[2]),
        tiered_removal_in(1, KvCacheTier::Host, &[2]),
        main_store_in(0, 2, &SECOND),
    ];
    apply_events(&chained, w2, &indexer, &mut wb2);
    let view2 = wb2.groups.clone().expect("group view");
    assert_eq!(view2.retained_blocks(), 1);
    assert_eq!(
        wb2.group_copies[&(SequenceHash(2), 1)],
        GroupCopies {
            copies: Copies { device: 1, host: 0 },
            placed: true,
        }
    );
}

#[test]
fn disjoint_group_and_duplicate_cross_tier_removals_stay_linear() {
    let indexer = KvIndex::chain();

    // Disjoint-group case: 8,000 single-hash deferred stores on group 2 + 8,000 removals on group 1.
    let w1 = indexer.intern_worker("http://w1:8000").unwrap();
    let mut wb1 = WorkerIndexState::default();
    apply_events(&[main_store_in(0, 1, &TOKENS)], w1, &indexer, &mut wb1);
    let mut batch1 = Vec::with_capacity(16_000);
    for hash in 1..=8_000 {
        batch1.push(tiered_group_store(
            2,
            Some("mamba"),
            None,
            KvCacheTier::Device,
            &[hash],
        ));
    }
    for hash in 1..=8_000 {
        batch1.push(tiered_removal_in(1, KvCacheTier::Device, &[hash]));
    }
    apply_events(&batch1, w1, &indexer, &mut wb1);
    assert_eq!(wb1.group_copies.len(), 8_000);

    // Cross-tier duplicate-hash case: 4,000 Device stores of (1, 42) + Host removal of [42; 4000].
    let w2 = indexer.intern_worker("http://w2:8000").unwrap();
    let mut wb2 = WorkerIndexState::default();
    let mut batch2 = Vec::with_capacity(4_002);
    for _ in 0..4_000 {
        batch2.push(tiered_group_store(
            1,
            Some("mamba"),
            None,
            KvCacheTier::Device,
            &[42],
        ));
    }
    batch2.push(tiered_removal_in(1, KvCacheTier::Host, &[42; 4_000]));
    batch2.push(main_store_in(0, 42, &TOKENS));
    apply_events(&batch2, w2, &indexer, &mut wb2);
    let view2 = wb2.groups.clone().expect("group view");
    assert_eq!(wb2.group_copies.len(), 1);
    assert_eq!(wb2.counters.capped_copies, 4_000 - u64::from(COPIES_CAP));
    assert_eq!(wb2.counters.unknown_copy, 4_000);
    assert_eq!(view2.retained_blocks(), 1);
    for _ in 0..COPIES_CAP {
        apply_events(
            &[tiered_removal_in(1, KvCacheTier::Device, &[42])],
            w2,
            &indexer,
            &mut wb2,
        );
    }
    assert!(wb2.group_copies.is_empty());
    assert_eq!(view2.retained_blocks(), 0);
}

#[test]
fn sub_block_typed_group_store_after_clear_does_not_overwrite_prior_window_rule() {
    let indexer = KvIndex::chain();
    let w1 = indexer.intern_worker("http://w1:8000").unwrap();
    let mut wb = WorkerIndexState::default();
    let prefixes = prefixes_for(&[&TOKENS, &SECOND]);

    // Seed width-4 main blocks and sliding_window=8 on group 1.
    apply_events(
        &[
            main_store_in(0, 1, &TOKENS),
            chained_main_store(0, 2, Some(1), &SECOND),
            tiered_group_store(
                1,
                Some("sliding_window"),
                Some(8),
                KvCacheTier::Device,
                &[1, 2],
            ),
        ],
        w1,
        &indexer,
        &mut wb,
    );

    // After Cleared(None), a narrower width-2 typed store before width-4 main is rejected as
    // sub-block on replay and must not overwrite group 1's prior sliding_window=8 with window=4.
    let mut narrow = tiered_group_store(
        1,
        Some("sliding_window"),
        Some(4),
        KvCacheTier::Device,
        &[3],
    );
    if let Some(kv_cache_event::Data::Stored(stored)) = &mut narrow.data {
        stored.blocks[0].block_size = 2;
    }
    apply_events(
        &[
            cleared_event(None),
            narrow,
            main_store_in(0, 1, &TOKENS),
            chained_main_store(0, 2, Some(1), &SECOND),
            tiered_group_store(1, None, None, KvCacheTier::Device, &[2]),
        ],
        w1,
        &indexer,
        &mut wb,
    );
    let view = wb.groups.clone().expect("group view");
    assert_eq!(wb.counters.sub_block_stores, 1);
    assert_eq!(view.retained_blocks(), 1);
    assert_eq!(view.cap(&prefixes, 2, 4).depth, 0);

    // Same post-clear sub-block typed store followed immediately by a matching removal BEFORE wider
    // main arrives must also reject without overwriting group 1's prior sliding_window=8 rule.
    let mut narrow_before_rem = tiered_group_store(
        1,
        Some("sliding_window"),
        Some(4),
        KvCacheTier::Device,
        &[3],
    );
    if let Some(kv_cache_event::Data::Stored(stored)) = &mut narrow_before_rem.data {
        stored.blocks[0].block_size = 2;
    }
    apply_events(
        &[
            cleared_event(None),
            narrow_before_rem,
            tiered_removal_in(1, KvCacheTier::Device, &[3]),
            main_store_in(0, 1, &TOKENS),
            chained_main_store(0, 2, Some(1), &SECOND),
            tiered_group_store(1, None, None, KvCacheTier::Device, &[2]),
        ],
        w1,
        &indexer,
        &mut wb,
    );
    assert_eq!(wb.counters.sub_block_stores, 2);
    assert_eq!(view.retained_blocks(), 1);
    assert_eq!(view.cap(&prefixes, 2, 4).depth, 0);

    // On a cold worker, a sub-block mamba store before same-group full_attention + removal must
    // not be deferred into the removal and redirect main removal (block 1 must evict cleanly).
    let w2 = indexer.intern_worker("http://w2:8000").unwrap();
    let mut wb2 = WorkerIndexState::default();
    let mut narrow_mamba = tiered_group_store(1, Some("mamba"), None, KvCacheTier::Device, &[1]);
    if let Some(kv_cache_event::Data::Stored(stored)) = &mut narrow_mamba.data {
        stored.blocks[0].block_size = 2;
    }
    apply_events(
        &[
            narrow_mamba,
            main_store_in(1, 1, &TOKENS),
            tiered_removal_in(1, KvCacheTier::Device, &[1]),
        ],
        w2,
        &indexer,
        &mut wb2,
    );
    assert_eq!(wb2.blocks.len(), 0);
    assert_eq!(wb2.counters.sub_block_stores, 1);
}
