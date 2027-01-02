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
    clear_on_next_remove: Cell<bool>,
    drop_from_held_only: Cell<Option<SequenceHash>>,
}

impl SplitRemovingIndex {
    fn new() -> Self {
        Self {
            inner: KvIndex::chain(),
            clear_on_next_remove: Cell::new(false),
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
        if self.clear_on_next_remove.replace(false) {
            self.inner.apply_cleared(worker, held);
            return;
        }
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
fn main_and_group_removal_debits_at_most_one_copy_per_tier() {
    // Sequence: Device window signal -> tokenless Device group copy -> Device removal -> main promotion.
    let indexer = KvIndex::chain();
    let w1 = indexer.intern_worker("http://w1:8000").unwrap();
    let mut wb = WorkerIndexState::default();

    apply_events(
        &[window_only_store(1, 1, None, &TOKENS)],
        w1,
        &indexer,
        &mut wb,
    );
    apply_events(
        &[tiered_group_store(
            1,
            Some("sliding_window"),
            Some(64),
            KvCacheTier::Device,
            &[1],
        )],
        w1,
        &indexer,
        &mut wb,
    );
    let view = wb.groups.clone().expect("group view");
    assert!(wb.shown.is_main_signal(1));
    assert!(wb.shown.knows_group(1));
    assert_eq!(wb.blocks.len(), 1);
    assert_eq!(wb.group_copies[&(SequenceHash(1), 1)].copies.device, 1);

    // One Device removal debits only the main signal copy, keeping the group copy intact.
    apply_events(
        &[tiered_removal_in(1, KvCacheTier::Device, &[1])],
        w1,
        &indexer,
        &mut wb,
    );
    assert_eq!(wb.blocks.len(), 0);
    assert_eq!(wb.counters.window_only_removals, 1);
    assert_eq!(wb.counters.group_removals, 0);
    assert_eq!(wb.group_copies[&(SequenceHash(1), 1)].copies.device, 1);

    // Main group arrival migrates cleanly and preserves that surviving group copy until removed.
    apply_events(&[main_store_in(0, 1, &TOKENS)], w1, &indexer, &mut wb);
    assert_eq!(view.retained_blocks(), 1);
    assert_eq!(wb.group_copies[&(SequenceHash(1), 1)].copies.device, 1);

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
fn main_and_group_removal_handles_duplicate_hashes_multi_tier_and_unknown_copies() {
    let indexer = KvIndex::chain();
    let w1 = indexer.intern_worker("http://w1:8000").unwrap();
    let mut wb = WorkerIndexState::default();

    // Two Device main copies + one Host main copy on block 1, plus one Device + one Host group copy.
    let mut host_win = stored_event(1, &TOKENS);
    host_win.group_idx = Some(1);
    host_win.kv_cache_spec_kind = Some("sliding_window".to_string());
    host_win.tier = Some(KvCacheTier::Host as i32);
    apply_events(
        &[
            window_only_store(1, 1, None, &TOKENS),
            window_only_store(1, 1, None, &TOKENS),
            store_event(host_win),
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
    let view = wb.groups.clone().expect("group view");

    // Host removal consumes the main Host copy only (block stays in index, group Host copy untouched).
    apply_events(
        &[tiered_removal_in(1, KvCacheTier::Host, &[1])],
        w1,
        &indexer,
        &mut wb,
    );
    assert!(wb.blocks.contains_key(SequenceHash(1)));
    assert_eq!(wb.group_copies[&(SequenceHash(1), 1)].copies.host, 1);
    assert_eq!(wb.counters.unknown_copy, 0);

    // Next Host removal finds 0 Host copies in main and consumes the group Host copy with 0 unknown_copy.
    apply_events(
        &[tiered_removal_in(1, KvCacheTier::Host, &[1])],
        w1,
        &indexer,
        &mut wb,
    );
    assert!(wb.blocks.contains_key(SequenceHash(1)));
    assert_eq!(wb.group_copies[&(SequenceHash(1), 1)].copies.host, 0);
    assert_eq!(wb.counters.unknown_copy, 0);

    // Third Host removal misses both main and group and counts unknown_copy once.
    apply_events(
        &[tiered_removal_in(1, KvCacheTier::Host, &[1])],
        w1,
        &indexer,
        &mut wb,
    );
    assert_eq!(wb.counters.unknown_copy, 1);

    // Three Device hashes in one event debit both main Device copies plus the one group Device copy.
    apply_events(
        &[tiered_removal_in(1, KvCacheTier::Device, &[1, 1, 1])],
        w1,
        &indexer,
        &mut wb,
    );
    assert!(!wb.blocks.contains_key(SequenceHash(1)));
    assert!(wb.copies.is_empty());
    assert!(wb.group_copies.is_empty());
    assert_eq!(view.retained_blocks(), 0);

    // Duplicate implicit single-Device removal in one event debits main once and group once.
    let w2 = indexer.intern_worker("http://w2:8000").unwrap();
    let mut wb2 = WorkerIndexState::default();
    apply_events(
        &[
            window_only_store(1, 2, None, &SECOND),
            tiered_group_store(
                1,
                Some("sliding_window"),
                Some(64),
                KvCacheTier::Device,
                &[2],
            ),
            tiered_group_store(1, Some("sliding_window"), Some(64), KvCacheTier::Host, &[2]),
        ],
        w2,
        &indexer,
        &mut wb2,
    );
    // Implicit Device main copy does not swallow a Host removal; Host hits group_copies directly.
    apply_events(
        &[tiered_removal_in(1, KvCacheTier::Host, &[2])],
        w2,
        &indexer,
        &mut wb2,
    );
    assert!(wb2.blocks.contains_key(SequenceHash(2)));
    assert_eq!(wb2.group_copies[&(SequenceHash(2), 1)].copies.host, 0);
    assert_eq!(wb2.counters.unknown_copy, 0);

    // Same-event [2, 2] Device removal evicts implicit main copy first, then group copy second.
    apply_events(
        &[tiered_removal_in(1, KvCacheTier::Device, &[2, 2])],
        w2,
        &indexer,
        &mut wb2,
    );
    assert!(!wb2.blocks.contains_key(SequenceHash(2)));
    assert!(wb2.group_copies.is_empty());
}

#[test]
fn failed_removal_split_emptying_worker_map_restarts_groups_and_clears_copies() {
    let indexer = SplitRemovingIndex::new();
    let w1 = indexer.inner.intern_worker("http://w1:8000").unwrap();
    let mut wb = WorkerIndexState::default();

    // Seed two main blocks (1 with an extra Host copy, 2) plus a placed group entry on block 2.
    let mut host_main = stored_event(1, &TOKENS);
    host_main.group_idx = Some(0);
    host_main.kv_cache_spec_kind = Some("full_attention".to_string());
    host_main.tier = Some(KvCacheTier::Host as i32);
    apply_events(
        &[
            main_store_in(0, 1, &TOKENS),
            store_event(host_main),
            main_store_in(0, 2, &SECOND),
            tiered_group_store(1, Some("mamba"), None, KvCacheTier::Device, &[2]),
        ],
        w1,
        &indexer,
        &mut wb,
    );
    let view = wb.groups.clone().expect("group view");
    assert_eq!(wb.blocks.len(), 2);
    assert_eq!(view.named_blocks(), 2);

    // Simulate a failed removal split on duplicate removal [2, 2] that empties the held map.
    indexer.clear_on_next_remove.set(true);
    apply_events(
        &[tiered_removal_in(0, KvCacheTier::Device, &[2, 2])],
        w1,
        &indexer,
        &mut wb,
    );
    assert_eq!(wb.blocks.len(), 0);
    assert!(wb.copies.is_empty());
    assert_eq!(view.named_blocks(), 0);
    assert_eq!(view.pending_blocks(), 1);
    assert!(!wb.group_copies[&(SequenceHash(2), 1)].placed);

    // Storing [1, 3] and removing 3 must not drop block 3's copy record.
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
    assert!(wb.group_copies.contains_key(&(SequenceHash(3), 1)));
    apply_events(
        &[tiered_removal_in(1, KvCacheTier::Device, &[3])],
        w1,
        &indexer,
        &mut wb,
    );
    assert!(!wb.group_copies.contains_key(&(SequenceHash(3), 1)));
    assert_eq!(view.pending_blocks(), 2);

    // Removing the sole held block normally must NOT restart the group view.
    let w2 = indexer.inner.intern_worker("http://w2:8000").unwrap();
    let mut wb2 = WorkerIndexState::default();
    apply_events(
        &[
            main_store_in(0, 1, &TOKENS),
            tiered_group_store(1, Some("mamba"), None, KvCacheTier::Device, &[1]),
        ],
        w2,
        &indexer,
        &mut wb2,
    );
    let view2 = wb2.groups.clone().expect("group view");
    apply_events(&[removal_in(0, 1)], w2, &indexer, &mut wb2);
    assert_eq!(wb2.blocks.len(), 0);
    assert_eq!(view2.pending_blocks(), 0);
    assert_eq!(view2.retained_blocks(), 1);
    assert!(wb2.group_copies[&(SequenceHash(1), 1)].placed);

    // Duplicate normal removal [1, 1] of the sole held block also must not restart the view.
    let w2b = indexer.inner.intern_worker("http://w2b:8000").unwrap();
    let mut wb2b = WorkerIndexState::default();
    apply_events(
        &[
            main_store_in(0, 1, &TOKENS),
            tiered_group_store(1, Some("mamba"), None, KvCacheTier::Device, &[1]),
        ],
        w2b,
        &indexer,
        &mut wb2b,
    );
    let view2b = wb2b.groups.clone().expect("group view");
    apply_events(
        &[tiered_removal_in(0, KvCacheTier::Device, &[1, 1])],
        w2b,
        &indexer,
        &mut wb2b,
    );
    assert_eq!(wb2b.blocks.len(), 0);
    assert_eq!(view2b.pending_blocks(), 0);
    assert!(wb2b.group_copies[&(SequenceHash(1), 1)].placed);

    // A failed split on a non-hybrid worker clears extra tier copies even with groups == None.
    let w2c = indexer.inner.intern_worker("http://w2c:8000").unwrap();
    let mut wb2c = WorkerIndexState::default();
    let mut host_main_c = stored_event(1, &TOKENS);
    host_main_c.group_idx = Some(0);
    host_main_c.kv_cache_spec_kind = Some("full_attention".to_string());
    host_main_c.tier = Some(KvCacheTier::Host as i32);
    apply_events(
        &[
            main_store_in(0, 1, &TOKENS),
            store_event(host_main_c),
            main_store_in(0, 2, &SECOND),
        ],
        w2c,
        &indexer,
        &mut wb2c,
    );
    assert!(wb2c.groups.is_none());
    assert!(!wb2c.copies.is_empty());
    indexer.clear_on_next_remove.set(true);
    apply_events(&[removal_in(0, 2)], w2c, &indexer, &mut wb2c);
    assert_eq!(wb2c.blocks.len(), 0);
    assert!(wb2c.copies.is_empty());

    // A failed split triggered by an unknown hash also restarts when another block was held.
    let w3 = indexer.inner.intern_worker("http://w3:8000").unwrap();
    let mut wb3 = WorkerIndexState::default();
    apply_events(
        &[
            main_store_in(0, 1, &TOKENS),
            tiered_group_store(1, Some("mamba"), None, KvCacheTier::Device, &[1]),
        ],
        w3,
        &indexer,
        &mut wb3,
    );
    let view3 = wb3.groups.clone().expect("group view");
    indexer.clear_on_next_remove.set(true);
    apply_events(&[removal_in(0, 999)], w3, &indexer, &mut wb3);
    assert_eq!(wb3.blocks.len(), 0);
    assert_eq!(view3.named_blocks(), 0);
    assert_eq!(view3.pending_blocks(), 1);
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

    // Partial-room signal migration batches fitting hashes and probes overflow hashes per-hash.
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
    assert!(wb.promoted_groups.contains(&1));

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
    assert!(!wb.promoted_groups.contains(&1));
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
    assert!(wb.promoted_groups.contains(&1));
    apply_events(&[main_store_in(0, 3, &TOKENS)], w1, &indexer, &mut wb);
    assert!(!wb.promoted_groups.contains(&1));

    apply_events(&[cleared_event(None)], w1, &indexer, &mut wb);
    assert!(wb.promoted_groups.is_empty());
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
    assert!(wb.promoted_groups.is_empty());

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
