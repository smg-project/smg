use kv_index::{
    compute_content_hash, compute_request_content_hashes, request_prefix_hashes,
    salt::namespaced_request_content_hashes, ChainBlockMap, ChainIndex, ContentHash, GroupViews,
    OverlapScores, WorkerIdExhausted, XXH3_SEED,
};

use super::*;
use crate::common_proto::KvCacheCleared;

struct KvIndex {
    chain: ChainIndex,
    groups: GroupViews,
}

impl KvIndex {
    fn chain() -> Self {
        Self {
            chain: ChainIndex::with_max_workers(1024),
            groups: GroupViews::new(),
        }
    }

    fn intern_worker(&self, url: &str) -> Result<u32, WorkerIdExhausted> {
        self.chain.intern_worker(url)
    }

    fn current_size(&self) -> usize {
        self.chain.current_size()
    }

    fn find_matches(&self, hashes: &[ContentHash], early_exit: bool) -> OverlapScores {
        self.chain.find_matches(hashes, early_exit)
    }

    fn groups(&self) -> &GroupViews {
        &self.groups
    }
}

impl BlockIndex for KvIndex {
    type Held = ChainBlockMap;

    fn apply_stored(
        &self,
        worker: u32,
        blocks: &[StoredBlock],
        parent: Option<SequenceHash>,
        held: &mut ChainBlockMap,
    ) -> Result<(), ApplyError> {
        self.chain.apply_stored(worker, blocks, parent, held)
    }

    fn apply_removed(&self, worker: u32, hashes: &[SequenceHash], held: &mut ChainBlockMap) {
        self.chain.apply_removed(worker, hashes, held);
    }

    fn apply_cleared(&self, worker: u32, held: &mut ChainBlockMap) {
        self.chain.apply_cleared(worker, held);
    }

    fn groups(&self, worker: u32) -> Arc<WorkerGroups> {
        self.groups.get_or_create(worker)
    }
}

impl HeldBlocks for ChainBlockMap {
    fn contains_key(&self, hash: SequenceHash) -> bool {
        Self::contains_key(self, hash)
    }

    fn len(&self) -> usize {
        Self::len(self)
    }

    fn hashes(&self) -> Vec<SequenceHash> {
        self.iter().map(|(hash, _)| hash).collect()
    }
}

#[test]
fn a_proto_block_becomes_its_engine_and_content_hashes() {
    let proto = block(42, &[1, 2, 3, 4]);
    let stored = convert_kv_block(&proto, XXH3_SEED);
    assert_eq!(stored.seq_hash, SequenceHash::from(42i64));
    assert_eq!(stored.content_hash, compute_content_hash(&[1, 2, 3, 4]));
}

#[test]
fn a_negative_engine_hash_keeps_its_bits() {
    let proto = block(-1, &[10, 20]);
    let stored = convert_kv_block(&proto, XXH3_SEED);
    assert_eq!(stored.seq_hash, SequenceHash(u64::MAX));
}

#[test]
fn a_block_without_tokens_hashes_the_empty_content() {
    let proto = block(100, &[]);
    let stored = convert_kv_block(&proto, XXH3_SEED);
    assert_eq!(stored.seq_hash, SequenceHash::from(100i64));
    assert_eq!(stored.content_hash, compute_content_hash(&[]));
}

#[test]
fn a_root_store_indexes_its_blocks() {
    let indexer = KvIndex::chain();
    let w1 = indexer.intern_worker("http://w1:8000").unwrap();
    let mut wb = WorkerIndexState::default();
    let stored = KvBlocksStored {
        blocks: vec![block(1, &[10, 20, 30, 40]), block(2, &[50, 60, 70, 80])],
        parent_block_hash: None,
        ..Default::default()
    };

    apply_stored(&stored, w1, &indexer, &mut wb);
    assert_eq!(indexer.current_size(), 2);
}

#[test]
fn a_chained_store_extends_its_parent() {
    let indexer = KvIndex::chain();
    let w1 = indexer.intern_worker("http://w1:8000").unwrap();
    let mut wb = WorkerIndexState::default();

    let stored1 = KvBlocksStored {
        blocks: vec![block(1, &[10, 20, 30, 40])],
        parent_block_hash: None,
        ..Default::default()
    };
    apply_stored(&stored1, w1, &indexer, &mut wb);

    let stored2 = KvBlocksStored {
        blocks: vec![block(2, &[50, 60, 70, 80])],
        parent_block_hash: Some(1),
        ..Default::default()
    };
    apply_stored(&stored2, w1, &indexer, &mut wb);
    assert_eq!(indexer.current_size(), 2);
}

#[test]
fn a_store_with_an_unknown_parent_is_counted_and_not_indexed() {
    let indexer = KvIndex::chain();
    let w1 = indexer.intern_worker("http://new-worker:8000").unwrap();
    let mut wb = WorkerIndexState::default();

    let stored = KvBlocksStored {
        blocks: vec![block(1, &[10, 20, 30, 40])],
        parent_block_hash: Some(999),
        ..Default::default()
    };
    apply_stored(&stored, w1, &indexer, &mut wb);
    assert_eq!(indexer.current_size(), 0);
    assert_eq!(wb.counters.parentless_stores, 1);
    assert_eq!(wb.counters.parentless_blocks, 1);
}

#[test]
fn a_removal_takes_the_block_out() {
    let indexer = KvIndex::chain();
    let w1 = indexer.intern_worker("http://w1:8000").unwrap();
    let mut wb = WorkerIndexState::default();

    let stored = KvBlocksStored {
        blocks: vec![block(1, &[10, 20, 30, 40]), block(2, &[50, 60, 70, 80])],
        parent_block_hash: None,
        ..Default::default()
    };
    apply_stored(&stored, w1, &indexer, &mut wb);

    let removed = KvBlocksRemoved {
        block_hashes: vec![2],
        cache_level: None,
        ..Default::default()
    };
    apply_removed(&removed, w1, &indexer, &mut wb);
    assert_eq!(indexer.current_size(), 1);
}

#[test]
fn a_clear_empties_the_worker() {
    let indexer = KvIndex::chain();
    let w1 = indexer.intern_worker("http://w1:8000").unwrap();
    let mut wb = WorkerIndexState::default();

    let stored = KvBlocksStored {
        blocks: vec![block(1, &[10, 20, 30, 40])],
        parent_block_hash: None,
        ..Default::default()
    };
    apply_stored(&stored, w1, &indexer, &mut wb);
    assert_eq!(indexer.current_size(), 1);

    apply_cleared(w1, &indexer, &mut wb);
    assert_eq!(indexer.current_size(), 0);
}

#[test]
fn apply_event_dispatches_a_store() {
    let indexer = KvIndex::chain();
    let w1 = indexer.intern_worker("http://w1:8000").unwrap();
    let mut wb = WorkerIndexState::default();
    let event = KvCacheEvent {
        event_id: 1,
        data: Some(kv_cache_event::Data::Stored(KvBlocksStored {
            blocks: vec![block(42, &[1, 2, 3, 4])],
            parent_block_hash: None,
            ..Default::default()
        })),
    };

    apply_event(&event, w1, &indexer, &mut wb);
    assert_eq!(indexer.current_size(), 1);
}

#[test]
fn apply_event_dispatches_a_removal() {
    let indexer = KvIndex::chain();
    let w1 = indexer.intern_worker("http://w1:8000").unwrap();
    let mut wb = WorkerIndexState::default();

    let stored_event = KvCacheEvent {
        event_id: 1,
        data: Some(kv_cache_event::Data::Stored(KvBlocksStored {
            blocks: vec![block(1, &[1, 2, 3, 4])],
            parent_block_hash: None,
            ..Default::default()
        })),
    };
    apply_event(&stored_event, w1, &indexer, &mut wb);

    let removed_event = KvCacheEvent {
        event_id: 2,
        data: Some(kv_cache_event::Data::Removed(KvBlocksRemoved {
            block_hashes: vec![1],
            cache_level: None,
            ..Default::default()
        })),
    };
    apply_event(&removed_event, w1, &indexer, &mut wb);
    assert_eq!(indexer.current_size(), 0);
}

#[test]
fn apply_event_dispatches_a_clear() {
    let indexer = KvIndex::chain();
    let w1 = indexer.intern_worker("http://w1:8000").unwrap();
    let mut wb = WorkerIndexState::default();

    apply_event(
        &KvCacheEvent {
            event_id: 1,
            data: Some(kv_cache_event::Data::Stored(KvBlocksStored {
                blocks: vec![block(1, &[1, 2, 3, 4])],
                parent_block_hash: None,
                ..Default::default()
            })),
        },
        w1,
        &indexer,
        &mut wb,
    );

    apply_event(
        &KvCacheEvent {
            event_id: 2,
            data: Some(kv_cache_event::Data::Cleared(KvCacheCleared::default())),
        },
        w1,
        &indexer,
        &mut wb,
    );
    assert_eq!(indexer.current_size(), 0);
}

#[test]
fn an_event_without_data_is_ignored() {
    let indexer = KvIndex::chain();
    let w1 = indexer.intern_worker("http://w1:8000").unwrap();
    let mut wb = WorkerIndexState::default();
    let event = KvCacheEvent {
        event_id: 1,
        data: None,
    };
    apply_event(&event, w1, &indexer, &mut wb);
    assert_eq!(indexer.current_size(), 0);
}

const TOKENS: [u32; 4] = [10, 20, 30, 40];

fn block(hash: i64, tokens: &[u32]) -> KvBlock {
    KvBlock {
        block_hash: hash,
        token_ids: tokens.to_vec(),
        block_size: tokens.len() as i32,
        ..Default::default()
    }
}

fn stored_event(hash: i64, tokens: &[u32]) -> KvBlocksStored {
    KvBlocksStored {
        blocks: vec![block(hash, tokens)],
        ..Default::default()
    }
}

fn removed_event(hash: i64) -> KvBlocksRemoved {
    KvBlocksRemoved {
        block_hashes: vec![hash],
        ..Default::default()
    }
}

fn routable(indexer: &KvIndex, worker: u32, hashes: &[ContentHash]) -> bool {
    indexer
        .find_matches(hashes, false)
        .scores
        .get(&worker)
        .is_some_and(|&depth| depth > 0)
}

#[test]
fn salted_stores_match_only_their_namespace() {
    let indexer = KvIndex::chain();
    let w1 = indexer.intern_worker("http://w1:8000").unwrap();
    let mut wb = WorkerIndexState::default();
    let mut stored = stored_event(1, &TOKENS);
    stored.lora_name = Some("adapter".to_string());
    stored.cache_salt = Some("tenant-a".to_string());
    apply_stored(&stored, w1, &indexer, &mut wb);

    let same = namespaced_request_content_hashes(&TOKENS, 4, Some("adapter"), Some("tenant-a"));
    assert!(routable(&indexer, w1, &same));
    let plain = compute_request_content_hashes(&TOKENS, 4);
    assert!(!routable(&indexer, w1, &plain));
    let lora_only = namespaced_request_content_hashes(&TOKENS, 4, Some("adapter"), None);
    assert!(!routable(&indexer, w1, &lora_only));
}

#[test]
fn device_removal_keeps_a_block_still_on_the_host() {
    let indexer = KvIndex::chain();
    let w1 = indexer.intern_worker("http://w1:8000").unwrap();
    let mut wb = WorkerIndexState::default();
    let hashes = compute_request_content_hashes(&TOKENS, 4);

    apply_stored(&stored_event(1, &TOKENS), w1, &indexer, &mut wb);
    let mut on_host = stored_event(1, &TOKENS);
    on_host.tier = Some(KvCacheTier::Host as i32);
    apply_stored(&on_host, w1, &indexer, &mut wb);
    assert_eq!(indexer.current_size(), 1);

    apply_removed(&removed_event(1), w1, &indexer, &mut wb);
    assert!(
        routable(&indexer, w1, &hashes),
        "the host copy keeps the block routable"
    );

    let mut from_host = removed_event(1);
    from_host.tier = Some(KvCacheTier::Host as i32);
    apply_removed(&from_host, w1, &indexer, &mut wb);
    assert!(!routable(&indexer, w1, &hashes));
    assert_eq!(indexer.current_size(), 0);
    assert!(wb.copies.is_empty());
}

#[test]
fn cache_level_stands_in_for_the_tier() {
    let indexer = KvIndex::chain();
    let w1 = indexer.intern_worker("http://w1:8000").unwrap();
    let mut wb = WorkerIndexState::default();
    let hashes = compute_request_content_hashes(&TOKENS, 4);

    let mut on_host = stored_event(1, &TOKENS);
    on_host.blocks[0].cache_level = Some(1);
    apply_stored(&on_host, w1, &indexer, &mut wb);
    apply_stored(&stored_event(1, &TOKENS), w1, &indexer, &mut wb);

    let mut from_host = removed_event(1);
    from_host.cache_level = Some(1);
    apply_removed(&from_host, w1, &indexer, &mut wb);
    assert!(
        routable(&indexer, w1, &hashes),
        "the device copy keeps the block routable"
    );

    apply_removed(&removed_event(1), w1, &indexer, &mut wb);
    assert!(!routable(&indexer, w1, &hashes));
}

#[test]
fn host_removal_without_a_host_copy_evicts_nothing() {
    let indexer = KvIndex::chain();
    let w1 = indexer.intern_worker("http://w1:8000").unwrap();
    let mut wb = WorkerIndexState::default();
    let hashes = compute_request_content_hashes(&TOKENS, 4);

    apply_stored(&stored_event(1, &TOKENS), w1, &indexer, &mut wb);
    let mut from_host = removed_event(1);
    from_host.tier = Some(KvCacheTier::Host as i32);
    apply_removed(&from_host, w1, &indexer, &mut wb);
    assert!(routable(&indexer, w1, &hashes));
    assert_eq!(wb.counters.unknown_copy, 1);
}

#[test]
fn disk_and_external_tiers_are_counted_not_indexed() {
    let indexer = KvIndex::chain();
    let w1 = indexer.intern_worker("http://w1:8000").unwrap();
    let mut wb = WorkerIndexState::default();

    let mut on_disk = stored_event(1, &TOKENS);
    on_disk.tier = Some(KvCacheTier::Disk as i32);
    apply_stored(&on_disk, w1, &indexer, &mut wb);
    let mut external = stored_event(2, &TOKENS);
    external.blocks[0].cache_level = Some(3);
    apply_stored(&external, w1, &indexer, &mut wb);
    assert_eq!(indexer.current_size(), 0);

    apply_stored(&stored_event(1, &TOKENS), w1, &indexer, &mut wb);
    let mut from_disk = removed_event(1);
    from_disk.tier = Some(KvCacheTier::Disk as i32);
    apply_removed(&from_disk, w1, &indexer, &mut wb);
    assert_eq!(
        indexer.current_size(),
        1,
        "a disk removal does not touch the device copy"
    );
    assert_eq!(wb.counters.untracked_tier, 3);
}

fn store_event(stored: KvBlocksStored) -> KvCacheEvent {
    KvCacheEvent {
        event_id: 1,
        data: Some(kv_cache_event::Data::Stored(stored)),
    }
}

fn remove_event(removed: KvBlocksRemoved) -> KvCacheEvent {
    KvCacheEvent {
        event_id: 1,
        data: Some(kv_cache_event::Data::Removed(removed)),
    }
}

fn group_store(
    group: u32,
    kind: Option<&str>,
    window: Option<u32>,
    hashes: &[i64],
) -> KvCacheEvent {
    store_event(KvBlocksStored {
        blocks: hashes
            .iter()
            .map(|&hash| KvBlock {
                block_hash: hash,
                token_ids: Vec::new(),
                block_size: 4,
                lora_id: None,
                cache_level: None,
                ..Default::default()
            })
            .collect(),
        parent_block_hash: None,
        group_idx: Some(group),
        kv_cache_spec_kind: kind.map(str::to_string),
        kv_cache_spec_sliding_window: window,
        ..Default::default()
    })
}

#[test]
fn a_kind_less_group_event_never_reaches_the_main_index() {
    let indexer = KvIndex::chain();
    let w1 = indexer.intern_worker("http://w1:8000").unwrap();
    let mut wb = WorkerIndexState::default();
    let mut gone = removed_event(1);
    gone.group_idx = Some(1);
    apply_events(
        &[
            store_event(stored_event(1, &TOKENS)),
            remove_event(gone),
            group_store(1, Some("sliding_window"), Some(5), &[1]),
        ],
        w1,
        &indexer,
        &mut wb,
    );
    assert_eq!(indexer.current_size(), 1, "the main block stays");
    assert_eq!(wb.counters.group_removals, 1);
    let view = indexer.groups().get(w1).expect("the view");
    assert_eq!(view.retained_blocks(), 1);

    let mut second = stored_event(2, &[50, 60, 70, 80]);
    second.parent_block_hash = Some(1);
    apply_events(
        &[
            group_store(17, Some("mamba"), None, &[2]),
            store_event(second),
        ],
        w1,
        &indexer,
        &mut wb,
    );
    assert_eq!(indexer.current_size(), 2);
    let mut gone = removed_event(2);
    gone.group_idx = Some(17);
    apply_event(&remove_event(gone), w1, &indexer, &mut wb);
    assert_eq!(indexer.current_size(), 2, "the main block stays");
    assert_eq!(wb.counters.group_removals, 2);
    assert!(
        view.groups().iter().all(|group| group.index != 17),
        "a group without a bit is shown, never placed, never in the rule"
    );

    let mut bare = stored_event(3, &[]);
    bare.blocks[0].token_ids.clear();
    apply_event(&store_event(bare), w1, &indexer, &mut wb);
    assert_eq!(indexer.current_size(), 2);
    assert_eq!(wb.counters.tokenless_stores, 1);
}

#[test]
fn remote_and_residency_agent_events_are_skipped() {
    let indexer = KvIndex::chain();
    let w1 = indexer.intern_worker("http://w1:8000").unwrap();
    let mut wb = WorkerIndexState::default();

    let mut remote = stored_event(1, &TOKENS);
    remote.locality = Some(KvCacheLocality::Remote as i32);
    apply_event(&store_event(remote), w1, &indexer, &mut wb);
    let mut agent = stored_event(1, &TOKENS);
    agent.ownership = Some("kvcr".to_string());
    apply_event(&store_event(agent), w1, &indexer, &mut wb);
    assert_eq!(indexer.current_size(), 0);

    apply_stored(&stored_event(1, &TOKENS), w1, &indexer, &mut wb);
    let cleared = KvCacheEvent {
        event_id: 1,
        data: Some(kv_cache_event::Data::Cleared(KvCacheCleared {
            ownership: Some("kvcr".to_string()),
        })),
    };
    apply_event(&cleared, w1, &indexer, &mut wb);
    assert_eq!(
        indexer.current_size(),
        1,
        "an agent's clear leaves the engine's blocks"
    );
    assert_eq!(wb.counters.remote, 1);
    assert_eq!(wb.counters.foreign_owner, 2);
}

#[test]
fn clearing_forgets_copies_and_residency() {
    let indexer = KvIndex::chain();
    let w1 = indexer.intern_worker("http://w1:8000").unwrap();
    let mut wb = WorkerIndexState::default();
    let hashes = compute_request_content_hashes(&TOKENS, 4);

    let mut on_host = stored_event(1, &TOKENS);
    on_host.tier = Some(KvCacheTier::Host as i32);
    apply_stored(&on_host, w1, &indexer, &mut wb);
    assert!(!wb.copies.is_empty());

    apply_cleared(w1, &indexer, &mut wb);
    assert_eq!(indexer.current_size(), 0);
    assert!(wb.copies.is_empty());

    apply_stored(&stored_event(1, &TOKENS), w1, &indexer, &mut wb);
    apply_removed(&removed_event(1), w1, &indexer, &mut wb);
    assert!(
        !routable(&indexer, w1, &hashes),
        "no stale host bit survives a clear"
    );
}

#[test]
fn two_copies_need_two_removals() {
    let indexer = KvIndex::chain();
    let w1 = indexer.intern_worker("http://w1:8000").unwrap();
    let mut wb = WorkerIndexState::default();
    let hashes = compute_request_content_hashes(&TOKENS, 4);

    // An engine recomputes the last block of an exact resend into a second
    // physical copy with the same hash and removes the copies one by one.
    apply_stored(&stored_event(1, &TOKENS), w1, &indexer, &mut wb);
    assert!(wb.copies.is_empty(), "a single device copy costs no entry");
    apply_stored(&stored_event(1, &TOKENS), w1, &indexer, &mut wb);
    assert_eq!(wb.counters.duplicate_copies, 1);

    apply_removed(&removed_event(1), w1, &indexer, &mut wb);
    assert!(
        routable(&indexer, w1, &hashes),
        "the other copy is still cached"
    );
    assert_eq!(indexer.current_size(), 1);

    apply_removed(&removed_event(1), w1, &indexer, &mut wb);
    assert!(!routable(&indexer, w1, &hashes));
    assert_eq!(indexer.current_size(), 0);
    assert!(wb.copies.is_empty());
}

#[test]
fn single_device_copies_take_no_memory() {
    let indexer = KvIndex::chain();
    let w1 = indexer.intern_worker("http://w1:8000").unwrap();
    let mut wb = WorkerIndexState::default();

    apply_stored(&stored_event(1, &TOKENS), w1, &indexer, &mut wb);
    apply_stored(&stored_event(2, &[50, 60, 70, 80]), w1, &indexer, &mut wb);
    assert_eq!(indexer.current_size(), 2);
    assert_eq!(
        wb.copies.capacity(),
        0,
        "a worker with single device copies holds no table of copies"
    );
}

#[test]
fn device_and_host_copies_are_counted_per_tier() {
    let indexer = KvIndex::chain();
    let w1 = indexer.intern_worker("http://w1:8000").unwrap();
    let mut wb = WorkerIndexState::default();
    let hashes = compute_request_content_hashes(&TOKENS, 4);
    let mut on_host = stored_event(1, &TOKENS);
    on_host.tier = Some(KvCacheTier::Host as i32);
    let mut from_host = removed_event(1);
    from_host.tier = Some(KvCacheTier::Host as i32);

    apply_stored(&stored_event(1, &TOKENS), w1, &indexer, &mut wb);
    apply_stored(&stored_event(1, &TOKENS), w1, &indexer, &mut wb);
    apply_stored(&on_host, w1, &indexer, &mut wb);
    assert_eq!(
        wb.copies[&SequenceHash::from(1i64)],
        Copies { device: 2, host: 1 }
    );

    apply_removed(&from_host, w1, &indexer, &mut wb);
    assert!(routable(&indexer, w1, &hashes));
    apply_removed(&from_host, w1, &indexer, &mut wb);
    assert!(routable(&indexer, w1, &hashes));
    assert_eq!(wb.counters.unknown_copy, 1);

    apply_removed(&removed_event(1), w1, &indexer, &mut wb);
    assert!(routable(&indexer, w1, &hashes), "one device copy left");
    apply_removed(&removed_event(1), w1, &indexer, &mut wb);
    assert!(!routable(&indexer, w1, &hashes));
}

#[test]
fn clearing_forgets_copy_counts() {
    let indexer = KvIndex::chain();
    let w1 = indexer.intern_worker("http://w1:8000").unwrap();
    let mut wb = WorkerIndexState::default();
    let hashes = compute_request_content_hashes(&TOKENS, 4);

    apply_stored(&stored_event(1, &TOKENS), w1, &indexer, &mut wb);
    apply_stored(&stored_event(1, &TOKENS), w1, &indexer, &mut wb);
    apply_cleared(w1, &indexer, &mut wb);
    assert!(wb.copies.is_empty());

    apply_stored(&stored_event(1, &TOKENS), w1, &indexer, &mut wb);
    apply_removed(&removed_event(1), w1, &indexer, &mut wb);
    assert!(
        !routable(&indexer, w1, &hashes),
        "no count survives a clear"
    );
}

/// The first child lengthens the block's own run, and the table behind that run holds 196,608 more
/// at the most.
const CHILDREN: u32 = 196_609;

fn child_hash(number: u32) -> i64 {
    i64::from(number) + 2
}

fn child(number: u32) -> KvBlocksStored {
    KvBlocksStored {
        blocks: vec![block(child_hash(number), &[number, 0, 0, 1])],
        parent_block_hash: Some(1),
        ..Default::default()
    }
}

fn store_a_full_table(indexer: &KvIndex, worker: u32, wb: &mut WorkerIndexState<ChainBlockMap>) {
    apply_stored(&stored_event(1, &TOKENS), worker, indexer, wb);
    for number in 0..CHILDREN {
        apply_stored(&child(number), worker, indexer, wb);
    }
    assert_eq!(wb.counters.cap_refused_stores, 0);
}

/// A store the index declines at a cap or for a missing parent counts copies for placed or held
/// blocks alone.
#[test]
fn a_store_the_index_declines_counts_no_copy_of_the_blocks_it_left_out() {
    let indexer = KvIndex::chain();
    let w1 = indexer.intern_worker("http://w1:8000").unwrap();
    let mut wb = WorkerIndexState::default();
    store_a_full_table(&indexer, w1, &mut wb);
    assert!(wb.copies.is_empty());

    let mut over = child(CHILDREN);
    over.tier = Some(KvCacheTier::Host as i32);
    apply_stored(&over, w1, &indexer, &mut wb);
    assert_eq!(wb.counters.cap_refused_blocks, 1);
    assert_eq!(wb.copies.len(), 0);

    let mut root_over = child(CHILDREN + 1);
    root_over.blocks.insert(0, block(1, &TOKENS));
    root_over.parent_block_hash = None;
    root_over.tier = Some(KvCacheTier::Host as i32);
    apply_stored(&root_over, w1, &indexer, &mut wb);
    assert_eq!(wb.counters.cap_refused_blocks, 2);
    assert_eq!(wb.copies.len(), 1);
    assert_eq!(
        wb.copies[&SequenceHash::from(1i64)],
        Copies { device: 1, host: 1 }
    );

    let mut orphan = child(CHILDREN + 2);
    orphan.blocks.insert(0, block(1, &TOKENS));
    orphan.parent_block_hash = Some(-1);
    orphan.tier = Some(KvCacheTier::Host as i32);
    apply_stored(&orphan, w1, &indexer, &mut wb);
    assert_eq!(wb.counters.cap_refused_blocks, 2);
    assert_eq!(wb.counters.parentless_stores, 1);
    assert_eq!(wb.counters.parentless_blocks, 2);
    assert_eq!(wb.copies.len(), 1);
    assert_eq!(
        wb.copies[&SequenceHash::from(1i64)],
        Copies { device: 1, host: 2 }
    );

    let mut from_host = removed_event(child_hash(CHILDREN + 1));
    from_host.tier = Some(KvCacheTier::Host as i32);
    apply_removed(&from_host, w1, &indexer, &mut wb);
    assert_eq!(wb.counters.unknown_copy, 1);
    assert_eq!(wb.copies.len(), 1);
}

#[test]
fn a_block_the_worker_holds_keeps_the_copy_a_declined_store_announces() {
    const HELD: i64 = 900_000;
    let indexer = KvIndex::chain();
    let w1 = indexer.intern_worker("http://w1:8000").unwrap();
    let mut wb = WorkerIndexState::default();
    store_a_full_table(&indexer, w1, &mut wb);

    let held = block(HELD, &[7, 7, 7, 7]);
    let early = KvBlocksStored {
        blocks: vec![held.clone()],
        parent_block_hash: None,
        ..Default::default()
    };
    apply_stored(&early, w1, &indexer, &mut wb);
    assert!(wb.blocks.contains_key(SequenceHash::from(HELD)));
    assert!(wb.copies.is_empty());

    let mut over = child(CHILDREN);
    over.blocks.push(held);
    over.tier = Some(KvCacheTier::Host as i32);
    apply_stored(&over, w1, &indexer, &mut wb);
    assert_eq!(wb.counters.cap_refused_blocks, 2);
    assert_eq!(
        wb.copies[&SequenceHash::from(HELD)],
        Copies { device: 1, host: 1 }
    );

    apply_removed(&removed_event(HELD), w1, &indexer, &mut wb);
    assert!(wb.blocks.contains_key(SequenceHash::from(HELD)));
    assert_eq!(
        wb.copies[&SequenceHash::from(HELD)],
        Copies { device: 0, host: 1 }
    );
}

#[test]
fn a_block_left_out_on_the_host_leaves_the_index_with_its_device_copy() {
    let indexer = KvIndex::chain();
    let w1 = indexer.intern_worker("http://w1:8000").unwrap();
    let mut wb = WorkerIndexState::default();
    store_a_full_table(&indexer, w1, &mut wb);
    let left_out = SequenceHash::from(child_hash(CHILDREN));

    let mut on_host = child(CHILDREN);
    on_host.tier = Some(KvCacheTier::Host as i32);
    apply_stored(&on_host, w1, &indexer, &mut wb);
    assert_eq!(wb.counters.cap_refused_blocks, 1);

    apply_removed(&removed_event(child_hash(1)), w1, &indexer, &mut wb);
    apply_stored(&child(CHILDREN), w1, &indexer, &mut wb);
    assert_eq!(wb.counters.cap_refused_blocks, 1);
    assert!(wb.blocks.contains_key(left_out));

    apply_removed(&removed_event(child_hash(CHILDREN)), w1, &indexer, &mut wb);
    assert!(!wb.blocks.contains_key(left_out));
    assert!(wb.copies.is_empty());
    assert_eq!(wb.counters.unknown_copy, 0);
}

#[test]
fn copy_counts_are_capped() {
    let indexer = KvIndex::chain();
    let w1 = indexer.intern_worker("http://w1:8000").unwrap();
    let mut wb = WorkerIndexState::default();
    let hashes = compute_request_content_hashes(&TOKENS, 4);

    // An engine's full report mode re-announces a hit chain on every
    // lookup without removals; the count stops at the cap.
    for _ in 0..20 {
        apply_stored(&stored_event(1, &TOKENS), w1, &indexer, &mut wb);
    }
    assert_eq!(wb.copies[&SequenceHash::from(1i64)].device, COPIES_CAP);
    assert_eq!(wb.counters.capped_copies, 20 - u64::from(COPIES_CAP));

    for _ in 1..COPIES_CAP {
        apply_removed(&removed_event(1), w1, &indexer, &mut wb);
    }
    assert!(routable(&indexer, w1, &hashes));
    apply_removed(&removed_event(1), w1, &indexer, &mut wb);
    assert!(
        !routable(&indexer, w1, &hashes),
        "the cap bounds the extra removals"
    );
}

fn stored_width(hash: i64, width: i32, tokens: &[u32], parent: Option<i64>) -> KvBlocksStored {
    KvBlocksStored {
        blocks: vec![KvBlock {
            block_hash: hash,
            token_ids: tokens.to_vec(),
            block_size: width,
            ..Default::default()
        }],
        parent_block_hash: parent,
        ..Default::default()
    }
}

/// A hybrid engine registers the prompt's tail inside its last block as a prefix entry at its hash
/// granularity, a one-block store narrower than the block of record.
#[test]
fn a_sub_block_store_is_counted_and_not_indexed() {
    let indexer = KvIndex::chain();
    let w1 = indexer.intern_worker("http://w1:8000").unwrap();
    let mut wb = WorkerIndexState::default();
    let first: Vec<u32> = (0..32).collect();
    apply_stored(&stored_width(1, 32, &first, None), w1, &indexer, &mut wb);
    assert_eq!(indexer.current_size(), 1);

    apply_stored(
        &stored_width(77, 4, &[1, 2, 3, 4], Some(555)),
        w1,
        &indexer,
        &mut wb,
    );
    assert_eq!(
        indexer.current_size(),
        1,
        "a sub-block entry is not indexed"
    );
    assert_eq!(wb.counters.sub_block_stores, 1);
    assert_eq!(wb.counters.sub_block_blocks, 1);
    assert_eq!(wb.counters.parentless_stores, 0, "not a parent-less store");
    assert_eq!(wb.counters.parentless_blocks, 0);

    let second: Vec<u32> = (32..64).collect();
    apply_stored(
        &stored_width(2, 32, &second, Some(1)),
        w1,
        &indexer,
        &mut wb,
    );
    assert_eq!(indexer.current_size(), 2);
    assert_eq!(wb.counters.parentless_stores, 0);

    apply_removed(
        &KvBlocksRemoved {
            block_hashes: vec![77],
            ..Default::default()
        },
        w1,
        &indexer,
        &mut wb,
    );
    assert_eq!(indexer.current_size(), 2);
    assert_eq!(wb.counters.sub_block_stores, 1);
}

#[test]
fn the_block_of_record_is_the_widest_block_stored() {
    let indexer = KvIndex::chain();
    let w1 = indexer.intern_worker("http://w1:8000").unwrap();
    let mut wb = WorkerIndexState::default();
    apply_stored(
        &stored_width(1, 4, &[1, 2, 3, 4], None),
        w1,
        &indexer,
        &mut wb,
    );
    assert_eq!(indexer.current_size(), 1, "nothing to compare against yet");
    apply_stored(&stored_width(2, 0, &[5, 6], None), w1, &indexer, &mut wb);
    assert_eq!(indexer.current_size(), 2, "an unknown width is indexed");
    let full: Vec<u32> = (10..42).collect();
    apply_stored(&stored_width(3, 32, &full, None), w1, &indexer, &mut wb);
    assert_eq!(indexer.current_size(), 3, "a wider block raises the record");
    apply_stored(
        &stored_width(4, 4, &[7, 8, 9, 10], Some(3)),
        w1,
        &indexer,
        &mut wb,
    );
    assert_eq!(
        indexer.current_size(),
        3,
        "narrower than the record: left out"
    );
    apply_stored(&stored_width(5, 0, &[11], Some(3)), w1, &indexer, &mut wb);
    assert_eq!(
        indexer.current_size(),
        4,
        "an unknown width is still indexed"
    );
    assert_eq!(wb.counters.sub_block_stores, 1);
    assert_eq!(wb.counters.sub_block_blocks, 1);
    assert_eq!(wb.counters.parentless_stores, 0);
}

#[test]
fn a_clear_resets_the_block_of_record() {
    let indexer = KvIndex::chain();
    let w1 = indexer.intern_worker("http://w1:8000").unwrap();
    let mut wb = WorkerIndexState::default();
    let full: Vec<u32> = (10..42).collect();
    apply_stored(&stored_width(1, 32, &full, None), w1, &indexer, &mut wb);
    assert_eq!(indexer.current_size(), 1);
    apply_cleared(w1, &indexer, &mut wb);
    assert_eq!(indexer.current_size(), 0);
    assert_eq!(
        wb.record_before_clear, 32,
        "kept for the first store's log line"
    );
    apply_stored(
        &stored_width(2, 4, &[1, 2, 3, 4], None),
        w1,
        &indexer,
        &mut wb,
    );
    assert_eq!(
        indexer.current_size(),
        1,
        "the restarted worker's narrower block is indexed, not left out"
    );
    assert_eq!(wb.counters.sub_block_stores, 0);
    assert_eq!(wb.counters.sub_block_blocks, 0);
    assert_eq!(wb.block_of_record, 4);
    assert_eq!(
        wb.record_before_clear, 0,
        "the first store after the clear settles it"
    );
}

fn window_only_store(group: u32, hash: i64, parent: Option<i64>, tokens: &[u32]) -> KvCacheEvent {
    store_event(KvBlocksStored {
        blocks: vec![block(hash, tokens)],
        parent_block_hash: parent,
        group_idx: Some(group),
        kv_cache_spec_kind: Some("sliding_window".to_string()),
        kv_cache_spec_sliding_window: Some(64),
        ..Default::default()
    })
}

fn removal_in(group: u32, hash: i64) -> KvCacheEvent {
    let mut removed = removed_event(hash);
    removed.group_idx = Some(group);
    remove_event(removed)
}

fn overlap(indexer: &KvIndex, worker: u32, hashes: &[ContentHash]) -> u32 {
    indexer
        .find_matches(hashes, false)
        .scores
        .get(&worker)
        .copied()
        .unwrap_or(0)
}

const SECOND: [u32; 4] = [50, 60, 70, 80];
const THIRD: [u32; 4] = [90, 91, 92, 93];

#[test]
fn a_window_only_workers_stores_and_removals_are_the_prefix_indexs() {
    let indexer = KvIndex::chain();
    let w1 = indexer.intern_worker("http://w1:8000").unwrap();
    let mut wb = WorkerIndexState::default();
    let both: Vec<u32> = TOKENS.iter().chain(SECOND.iter()).copied().collect();
    let hashes = compute_request_content_hashes(&both, 4);
    let one = compute_request_content_hashes(&TOKENS, 4);

    apply_events(
        &[
            window_only_store(0, 1, None, &TOKENS),
            window_only_store(0, 2, Some(1), &SECOND),
        ],
        w1,
        &indexer,
        &mut wb,
    );
    assert!(
        wb.groups.is_none(),
        "no view for a worker without a main group"
    );
    assert_eq!(indexer.current_size(), 2);
    let full = overlap(&indexer, w1, &hashes);
    assert!(full > 0 && full > overlap(&indexer, w1, &one));
    assert_eq!(
        (wb.counters.window_only_stores, wb.counters.group_stores),
        (2, 0)
    );

    apply_events(&[removal_in(0, 2)], w1, &indexer, &mut wb);
    assert_eq!(indexer.current_size(), 1);
    assert_eq!(overlap(&indexer, w1, &hashes), overlap(&indexer, w1, &one));
    assert_eq!(
        (wb.counters.window_only_removals, wb.counters.group_removals),
        (1, 0)
    );
}

#[test]
fn a_foreign_store_in_a_batch_shows_no_group() {
    let indexer = KvIndex::chain();
    let w1 = indexer.intern_worker("http://w1:8000").unwrap();
    let mut wb = WorkerIndexState::default();
    let mut agent_main = stored_event(7, &THIRD);
    agent_main.kv_cache_spec_kind = Some("full_attention".to_string());
    agent_main.group_idx = Some(1);
    agent_main.ownership = Some("kvcr".to_string());
    let mut remote_window = window_only_store(2, 8, None, &SECOND);
    if let Some(kv_cache_event::Data::Stored(stored)) = &mut remote_window.data {
        stored.locality = Some(KvCacheLocality::Remote as i32);
    }

    apply_events(
        &[
            store_event(agent_main),
            window_only_store(0, 1, None, &TOKENS),
            remote_window,
        ],
        w1,
        &indexer,
        &mut wb,
    );
    assert!(
        !wb.shown.main_shown,
        "a foreign main store shows no main group"
    );
    assert!(wb.groups.is_none(), "a foreign window store shows no group");
    assert_eq!(
        indexer.current_size(),
        1,
        "the window store is the prefix index's"
    );
    assert_eq!(
        (
            wb.counters.window_only_stores,
            wb.counters.group_stores,
            wb.counters.foreign_owner,
            wb.counters.remote,
        ),
        (1, 0, 1, 1)
    );

    let w2 = indexer.intern_worker("http://w2:8000").unwrap();
    let mut wb = WorkerIndexState::default();
    let mut remote_window = window_only_store(2, 9, None, &THIRD);
    if let Some(kv_cache_event::Data::Stored(stored)) = &mut remote_window.data {
        stored.locality = Some(KvCacheLocality::Remote as i32);
    }
    apply_events(
        &[store_event(stored_event(1, &TOKENS)), remote_window],
        w2,
        &indexer,
        &mut wb,
    );
    assert!(wb.shown.main_shown, "the main store shows the main group");
    assert!(
        wb.groups.is_none(),
        "a foreign window store after the main group shows no group"
    );
    assert_eq!((wb.counters.group_stores, wb.counters.remote), (0, 1));
}

#[test]
fn a_window_only_workers_snapshot_replay_reads_as_its_stream() {
    let indexer = KvIndex::chain();
    let w1 = indexer.intern_worker("http://w1:8000").unwrap();
    let mut wb = WorkerIndexState::default();
    let both: Vec<u32> = TOKENS.iter().chain(SECOND.iter()).copied().collect();
    let hashes = compute_request_content_hashes(&both, 4);
    apply_events(
        &[window_only_store(0, 1, None, &TOKENS)],
        w1,
        &indexer,
        &mut wb,
    );
    let cleared = KvCacheEvent {
        event_id: 1,
        data: Some(kv_cache_event::Data::Cleared(KvCacheCleared::default())),
    };
    apply_events(
        &[
            cleared,
            window_only_store(0, 1, None, &TOKENS),
            window_only_store(0, 2, Some(1), &SECOND),
        ],
        w1,
        &indexer,
        &mut wb,
    );
    assert!(wb.groups.is_none());
    assert_eq!(indexer.current_size(), 2);
    assert!(routable(&indexer, w1, &hashes));
    assert_eq!(wb.counters.window_only_stores, 3);

    apply_events(&[removal_in(0, 1), removal_in(0, 2)], w1, &indexer, &mut wb);
    assert_eq!(indexer.current_size(), 0);
    assert!(!routable(&indexer, w1, &hashes));
    assert_eq!(wb.counters.window_only_removals, 2);
}

#[test]
fn a_main_group_shown_later_moves_the_window_group_to_the_view() {
    let indexer = KvIndex::chain();
    let w1 = indexer.intern_worker("http://w1:8000").unwrap();
    let mut wb = WorkerIndexState::default();
    let one = compute_request_content_hashes(&TOKENS, 4);
    apply_events(
        &[window_only_store(0, 1, None, &TOKENS)],
        w1,
        &indexer,
        &mut wb,
    );
    assert!(routable(&indexer, w1, &one));

    let mut main = stored_event(1, &TOKENS);
    main.group_idx = Some(1);
    main.kv_cache_spec_kind = Some("full_attention".to_string());
    apply_events(&[store_event(main)], w1, &indexer, &mut wb);
    assert!(
        wb.groups.is_some(),
        "the main group makes the worker hybrid"
    );
    assert!(routable(&indexer, w1, &one));
    assert_eq!(indexer.current_size(), 1);
    assert_eq!(wb.counters.main_signal_dropped, 1);
    assert!(
        wb.copies.is_empty(),
        "the main group's copy is the only one"
    );

    apply_events(
        &[group_store(0, Some("sliding_window"), Some(64), &[1])],
        w1,
        &indexer,
        &mut wb,
    );
    assert_eq!(wb.counters.group_stores, 1);
    let mut later = stored_event(4, &[90, 91, 92, 93]);
    later.group_idx = Some(1);
    later.kv_cache_spec_kind = Some("full_attention".to_string());
    apply_events(&[store_event(later)], w1, &indexer, &mut wb);
    apply_events(&[removal_in(0, 1), removal_in(0, 4)], w1, &indexer, &mut wb);
    assert_eq!(
        indexer.current_size(),
        2,
        "the window group's removals leave the index alone"
    );
    assert_eq!(
        (wb.counters.window_only_removals, wb.counters.group_removals),
        (0, 2)
    );
    apply_events(&[removal_in(1, 1)], w1, &indexer, &mut wb);
    assert!(!routable(&indexer, w1, &one), "the main group let it go");
    assert_eq!(indexer.current_size(), 1);
}

#[test]
fn two_signal_groups_leave_the_restarted_view_incomplete() {
    let indexer = KvIndex::chain();
    let w1 = indexer.intern_worker("http://w1:8000").unwrap();
    let mut wb = WorkerIndexState::default();
    apply_events(
        &[
            window_only_store(0, 1, None, &TOKENS),
            window_only_store(2, 2, None, &SECOND),
        ],
        w1,
        &indexer,
        &mut wb,
    );
    let mut main = stored_event(1, &TOKENS);
    main.group_idx = Some(1);
    main.kv_cache_spec_kind = Some("full_attention".to_string());
    apply_events(&[store_event(main)], w1, &indexer, &mut wb);
    let view = wb.groups.clone().expect("the restart makes the view");
    assert!(!view.is_complete(), "whose block is whose is unknown");
    assert_eq!(wb.counters.main_signal_dropped, 2);
    assert_eq!(
        wb.counters.group_view_late, 1,
        "on the record, as a late view"
    );
    assert_eq!(view.retained_blocks(), 0);
    assert!(wb.shown.knows_group(0) && wb.shown.knows_group(2));
}

#[test]
fn a_signal_block_the_restarts_full_wait_refuses_counts_as_dropped() {
    let indexer = KvIndex::chain();
    let w1 = indexer.intern_worker("http://w1:8000").unwrap();
    let mut wb = WorkerIndexState::default();
    apply_events(
        &[window_only_store(0, 1, None, &TOKENS)],
        w1,
        &indexer,
        &mut wb,
    );

    // Blocks the view has no name for wait in it, up to its bound.
    const BATCH: i64 = 1 << 16;
    let waiting_store = |from: i64| {
        let hashes: Vec<i64> = (from..from + BATCH).collect();
        group_store(0, Some("sliding_window"), Some(64), &hashes)
    };
    apply_events(&[waiting_store(1_000)], w1, &indexer, &mut wb);
    let view = wb
        .groups
        .clone()
        .expect("the hashes-only store gives a view");
    let mut from = 1_000 + BATCH;
    let mut filled = false;
    for _ in 0..64 {
        let waiting = view.pending_blocks();
        apply_events(&[waiting_store(from)], w1, &indexer, &mut wb);
        from += BATCH;
        if view.pending_blocks() == waiting {
            filled = true;
            break;
        }
    }
    assert!(filled, "the wait has a bound");
    let full = view.pending_blocks();
    let dropped = view.dropped_blocks();
    assert!(dropped > 0, "the last batch found the wait full");
    assert_eq!(wb.counters.group_dropped, dropped);

    let mut main = stored_event(2, &SECOND);
    main.group_idx = Some(1);
    main.kv_cache_spec_kind = Some("full_attention".to_string());
    apply_events(&[store_event(main)], w1, &indexer, &mut wb);
    assert_eq!(wb.counters.main_signal_dropped, 1);
    assert!(view.is_complete(), "the restart made the view complete");
    assert_eq!(view.pending_blocks(), full, "the wait is still full");
    assert_eq!(
        view.dropped_blocks(),
        dropped + 1,
        "the signal's block found the wait full"
    );
    assert_eq!(
        wb.counters.group_dropped,
        view.dropped_blocks(),
        "the counter reads the view after the restart"
    );
}

#[test]
fn a_restart_over_no_blocks_counts_no_late_view() {
    let indexer = KvIndex::chain();
    let w1 = indexer.intern_worker("http://w1:8000").unwrap();
    let mut wb = WorkerIndexState::default();
    apply_events(
        &[
            window_only_store(0, 1, None, &TOKENS),
            window_only_store(2, 2, None, &SECOND),
        ],
        w1,
        &indexer,
        &mut wb,
    );
    apply_events(&[removal_in(0, 1), removal_in(2, 2)], w1, &indexer, &mut wb);
    assert_eq!(indexer.current_size(), 0, "the signals' blocks left");
    assert_eq!(wb.counters.window_only_removals, 2);

    let mut main = stored_event(1, &TOKENS);
    main.group_idx = Some(1);
    main.kv_cache_spec_kind = Some("full_attention".to_string());
    apply_events(&[store_event(main)], w1, &indexer, &mut wb);
    let view = wb.groups.clone().expect("the restart makes the view");
    assert!(view.is_complete(), "nothing stood under the view");
    assert_eq!(wb.counters.main_signal_dropped, 0);
    assert_eq!(
        wb.counters.group_view_late, 0,
        "no late view over no blocks"
    );
    assert!(wb.shown.knows_group(0) && wb.shown.knows_group(2));
    assert_eq!(indexer.current_size(), 1, "the main group's block is in");
}

#[test]
fn a_window_only_workers_second_copy_needs_a_second_removal() {
    let indexer = KvIndex::chain();
    let w1 = indexer.intern_worker("http://w1:8000").unwrap();
    let mut wb = WorkerIndexState::default();
    let one = compute_request_content_hashes(&TOKENS, 4);
    apply_events(
        &[
            window_only_store(0, 1, None, &TOKENS),
            window_only_store(0, 1, None, &TOKENS),
        ],
        w1,
        &indexer,
        &mut wb,
    );
    assert_eq!(wb.counters.duplicate_copies, 1);
    apply_events(&[removal_in(0, 1)], w1, &indexer, &mut wb);
    assert!(routable(&indexer, w1, &one), "one copy remains");
    apply_events(&[removal_in(0, 1)], w1, &indexer, &mut wb);
    assert!(!routable(&indexer, w1, &one));
    assert_eq!(indexer.current_size(), 0);
    assert!(wb.copies.is_empty());
    assert_eq!(wb.counters.window_only_removals, 2);
}

#[test]
fn a_hybrid_workers_tokenful_window_store_stays_in_the_view() {
    let indexer = KvIndex::chain();
    let w1 = indexer.intern_worker("http://w1:8000").unwrap();
    let mut wb = WorkerIndexState::default();
    let mut main = stored_event(1, &TOKENS);
    main.group_idx = Some(0);
    main.kv_cache_spec_kind = Some("full_attention".to_string());
    apply_events(
        &[window_only_store(1, 1, None, &TOKENS), store_event(main)],
        w1,
        &indexer,
        &mut wb,
    );
    assert!(wb.groups.is_some());
    assert_eq!(indexer.current_size(), 1);
    assert_eq!(
        (wb.counters.window_only_stores, wb.counters.group_stores),
        (0, 1)
    );
}

#[test]
fn a_stores_width_is_its_first_blocks() {
    let store = |widths: &[i32]| KvBlocksStored {
        blocks: widths
            .iter()
            .map(|&block_size| KvBlock {
                block_size,
                ..KvBlock::default()
            })
            .collect(),
        ..KvBlocksStored::default()
    };
    let rows: [(&[i32], Option<u32>); 5] = [
        (&[], None),
        (&[0], None),
        (&[-16], None),
        (&[16], Some(16)),
        (&[16, 32], Some(16)),
    ];
    for (widths, width) in rows {
        assert_eq!(store_width(&store(widths)), width, "{widths:?}");
    }
}

#[derive(Debug, Default, PartialEq)]
struct Marks(Vec<i64>);

impl HeldBlocks for Marks {
    fn contains_key(&self, hash: SequenceHash) -> bool {
        self.0.iter().any(|&mark| SequenceHash::from(mark) == hash)
    }

    fn len(&self) -> usize {
        self.0.len()
    }

    fn hashes(&self) -> Vec<SequenceHash> {
        self.0
            .iter()
            .map(|&mark| SequenceHash::from(mark))
            .collect()
    }
}

#[test]
fn a_lent_map_is_the_states_for_one_call() {
    let mut wb = WorkerIndexState::<Marks>::default();
    wb.blocks.0.push(9);
    let mut lent = Marks(vec![1]);

    let (inside, held) = wb.holding(&mut lent, |wb| {
        wb.blocks.0.push(2);
        wb.blocks.0.clone()
    });
    assert_eq!(inside, [1, 2], "`apply` wrote the lent map");
    assert_eq!(held, 2, "the count is the lent map's at the call's end");
    assert_eq!(lent, Marks(vec![1, 2]), "the lender has its map again");
    assert_eq!(wb.blocks, Marks(vec![9]), "the state has its own map again");
}

#[test]
fn an_apply_that_unwinds_leaves_both_maps_where_they_were() {
    let mut wb = WorkerIndexState::<Marks>::default();
    wb.blocks.0.push(9);
    let mut lent = Marks::default();

    let unwound = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _: ((), usize) = wb.holding(&mut lent, |wb| {
            wb.blocks.0.push(2);
            panic!("the call unwinds")
        });
    }));
    assert!(unwound.is_err());
    assert_eq!(lent, Marks(vec![2]), "the lender has its map again");
    assert_eq!(wb.blocks, Marks(vec![9]), "the state has its own map again");
}

#[test]
fn an_emptied_index_hands_its_view_to_a_state_that_holds_one() {
    let indexer = KvIndex::chain();
    let other = indexer.intern_worker("http://w0:8000").unwrap();
    let w1 = indexer.intern_worker("http://w1:8000").unwrap();
    let mut wb = WorkerIndexState::default();

    wb.index_emptied_in(&indexer, w1);
    assert!(wb.groups.is_none(), "a state without a view takes none");
    assert!(indexer.groups().is_empty(), "and none is made");

    apply_events(
        &[
            store_event(stored_event(1, &TOKENS)),
            group_store(1, Some("sliding_window"), Some(5), &[1]),
        ],
        w1,
        &indexer,
        &mut wb,
    );
    let before = wb.groups.clone().expect("the group's store makes the view");
    assert_eq!(before.retained_blocks(), 1);
    indexer.groups().remove(w1);
    wb.index_emptied_in(&indexer, w1);
    assert_eq!(before.retained_blocks(), 0, "the view before is emptied");
    let after = wb.groups.clone().expect("the state holds a view still");
    assert!(!Arc::ptr_eq(&before, &after), "and it is let go");
    let index = indexer.groups().get(w1).expect("the index's view");
    assert!(
        Arc::ptr_eq(&after, &index),
        "the state's view is the index's view of its worker"
    );
    assert!(
        indexer.groups().get(other).is_none(),
        "no view of another worker is made"
    );
}

#[test]
fn a_snapshot_chunk_does_not_observe_event_lag() {
    use metrics_exporter_prometheus::PrometheusBuilder;

    use crate::common_proto::KvSnapshotChunk;

    const STAMPED_AT: f64 = 1_700_000_000.0;
    const WORKER_URL: &str = "grpc://snap-lag:9000";

    let recorder = PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();
    let count = |name: &str, extra: &[&str]| -> Option<f64> {
        let worker = format!("worker=\"{WORKER_URL}\"");
        handle
            .render()
            .lines()
            .find(|line| {
                line.starts_with(name)
                    && line.contains(&worker)
                    && extra.iter().all(|label| line.contains(label))
            })
            .and_then(|line| line.rsplit(' ').next())
            .and_then(|value| value.parse().ok())
    };

    let indexer = KvIndex::chain();
    let w1 = indexer.intern_worker(WORKER_URL).unwrap();
    let mut wb = WorkerIndexState::default();

    let snapshot_batch = KvEventBatch {
        sequence_number: 1,
        timestamp: STAMPED_AT,
        events: vec![store_event(stored_event(1, &TOKENS))],
        dp_rank: Some(0),
        snapshot: Some(KvSnapshotChunk {
            index: 0,
            count: 1,
            blocks: 1,
            unknown_before: 0,
        }),
        load: None,
        publisher_incarnation: 0,
        replayed: false,
    };
    let live_batch = KvEventBatch {
        sequence_number: 2,
        timestamp: STAMPED_AT,
        events: vec![store_event(stored_event(2, &[5, 6, 7, 8]))],
        dp_rank: Some(0),
        snapshot: None,
        load: None,
        publisher_incarnation: 0,
        replayed: false,
    };

    metrics::with_local_recorder(&recorder, || {
        let measured = apply_batch_measured(&snapshot_batch, WORKER_URL, w1, &indexer, &mut wb);
        assert!(
            measured.lag.is_none(),
            "a snapshot chunk must report no delivery lag"
        );

        let _ = apply_counted(
            &snapshot_batch,
            WORKER_URL,
            w1,
            &indexer,
            &mut wb,
            "snapshot",
            "snapshot",
        );
        assert_eq!(
            count("smg_kv_event_lag_seconds_count{", &[]),
            None,
            "snapshot chunks must not observe smg_kv_event_lag_seconds"
        );
        assert_eq!(
            count("smg_kv_event_batches_total{", &["disposition=\"snapshot\""]),
            Some(1.0)
        );

        let _ = apply_counted(
            &live_batch,
            WORKER_URL,
            w1,
            &indexer,
            &mut wb,
            "stored",
            "applied",
        );
        assert_eq!(
            count("smg_kv_event_lag_seconds_count{", &[]),
            Some(1.0),
            "only the live batch should observe smg_kv_event_lag_seconds"
        );
    });
}

#[test]
fn a_replayed_batch_does_not_observe_event_lag() {
    use metrics_exporter_prometheus::PrometheusBuilder;

    const STAMPED_AT: f64 = 1_700_000_000.0;
    const WORKER_URL: &str = "grpc://replay-lag:9000";

    let recorder = PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();
    let count = |name: &str, extra: &[&str]| -> Option<f64> {
        let worker = format!("worker=\"{WORKER_URL}\"");
        handle
            .render()
            .lines()
            .find(|line| {
                line.starts_with(name)
                    && line.contains(&worker)
                    && extra.iter().all(|label| line.contains(label))
            })
            .and_then(|line| line.rsplit(' ').next())
            .and_then(|value| value.parse().ok())
    };

    let indexer = KvIndex::chain();
    let w1 = indexer.intern_worker(WORKER_URL).unwrap();
    let mut wb = WorkerIndexState::default();

    let replayed_measured = KvEventBatch {
        sequence_number: 1,
        timestamp: STAMPED_AT,
        events: vec![store_event(stored_event(1, &TOKENS))],
        dp_rank: Some(0),
        snapshot: None,
        load: None,
        publisher_incarnation: 0,
        replayed: true,
    };
    let replayed_counted = KvEventBatch {
        sequence_number: 2,
        timestamp: STAMPED_AT,
        events: vec![store_event(stored_event(2, &[5, 6, 7, 8]))],
        dp_rank: Some(0),
        snapshot: None,
        load: None,
        publisher_incarnation: 0,
        replayed: true,
    };
    let live_batch = KvEventBatch {
        sequence_number: 3,
        timestamp: STAMPED_AT,
        events: vec![store_event(stored_event(3, &[9, 10, 11, 12]))],
        dp_rank: Some(0),
        snapshot: None,
        load: None,
        publisher_incarnation: 0,
        replayed: false,
    };

    metrics::with_local_recorder(&recorder, || {
        let measured = apply_batch_measured(&replayed_measured, WORKER_URL, w1, &indexer, &mut wb);
        assert!(
            measured.lag.is_none(),
            "a replayed batch must report no delivery lag"
        );
        assert_eq!(measured.stored_blocks, 1);

        let _ = apply_counted(
            &replayed_counted,
            WORKER_URL,
            w1,
            &indexer,
            &mut wb,
            "stored",
            "applied",
        );
        assert_eq!(
            count("smg_kv_event_lag_seconds_count{", &[]),
            None,
            "replayed batches must not observe smg_kv_event_lag_seconds"
        );
        assert_eq!(
            count("smg_kv_event_batches_total{", &["disposition=\"applied\""]),
            Some(1.0)
        );
        assert_eq!(
            count("smg_kv_event_blocks_total{", &["op=\"stored\""]),
            Some(1.0)
        );
        assert_eq!(indexer.chain.worker_block_count(w1), 2);

        let _ = apply_counted(
            &live_batch,
            WORKER_URL,
            w1,
            &indexer,
            &mut wb,
            "stored",
            "applied",
        );
        assert_eq!(
            count("smg_kv_event_lag_seconds_count{", &[]),
            Some(1.0),
            "live batches must observe smg_kv_event_lag_seconds"
        );
        assert_eq!(indexer.chain.worker_block_count(w1), 3);
    });
}

fn main_store_in(group: u32, hash: i64, tokens: &[u32]) -> KvCacheEvent {
    let mut stored = stored_event(hash, tokens);
    stored.group_idx = Some(group);
    stored.kv_cache_spec_kind = Some("full_attention".to_string());
    store_event(stored)
}

fn kindless_store(group: u32, hash: i64, tokens: &[u32]) -> KvCacheEvent {
    let mut stored = stored_event(hash, tokens);
    stored.group_idx = Some(group);
    store_event(stored)
}

#[test]
fn groups_shown_uses_inline_u64_bitmasks_below_64() {
    assert_eq!(size_of::<GroupsShown>(), 32);

    let mut shown = GroupsShown::default();
    for group in [0, 1, 15, 16, 17, 63, 64, u32::MAX - 1] {
        assert!(!shown.knows_group(group));
        assert!(!shown.is_main_signal(group));
    }
    assert!(shown.overflow.is_none());

    shown.unshow_group(0);
    assert_eq!(shown, GroupsShown::default());

    for group in 0..64 {
        shown.show_group(group);
        shown.show_group(group);
        assert!(shown.knows_group(group));
    }
    assert!(shown.overflow.is_none());
    assert!(!shown.knows_group(64));
    assert!(!shown.knows_group(u32::MAX - 1));
    assert!(shown.overflow.is_none());

    shown.unshow_group(0);
    shown.unshow_group(63);
    assert!(!shown.knows_group(0));
    assert!(!shown.knows_group(63));
    assert!(shown.knows_group(1));
    assert!(shown.knows_group(62));

    let mut signals = GroupsShown::default();
    for group in 0..64 {
        signals.main_signal(group);
        signals.main_signal(group);
        assert!(signals.is_main_signal(group));
    }
    assert!(signals.overflow.is_none());
    assert!(!signals.is_main_signal(64));
    assert!(!signals.is_main_signal(u32::MAX - 1));
    assert_eq!(signals.main_group_shown(), Some((0, 64)));
    assert!(signals.overflow.is_none());
    for group in 0..64 {
        assert!(signals.knows_group(group));
        assert!(!signals.is_main_signal(group));
    }
}

#[test]
fn groups_shown_boundary_indices_and_canonical_overflow_cleanup() {
    let mut expected_main_only = GroupsShown::default();
    assert_eq!(
        expected_main_only.admit(Some("full_attention"), None, true, None, None),
        Admission::Main
    );

    for group in [0, 1, 15, 16, 17, 63, 64, u32::MAX - 1] {
        let mut shown = GroupsShown::default();
        assert_eq!(
            shown.admit(Some("mamba"), Some(group), false, None, None),
            Admission::Group(group)
        );
        assert!(shown.knows_group(group));
        assert!(!shown.knows_group(u32::from(group == 0)));
        assert_eq!(shown.overflow.is_some(), group >= 64);

        assert_eq!(
            shown.admit(Some("full_attention"), Some(group), true, None, None),
            Admission::Main
        );
        assert!(!shown.knows_group(group));
        assert!(shown.overflow.is_none());
        assert_eq!(shown, expected_main_only);
    }

    let mut multi = GroupsShown::default();
    multi.unshow_group(99);
    assert!(multi.overflow.is_none());
    multi.show_group(64);
    multi.show_group(65);
    multi.unshow_group(64);
    assert!(multi.overflow.is_some());
    assert!(!multi.knows_group(64));
    assert!(multi.knows_group(65));
    multi.unshow_group(65);
    assert!(multi.overflow.is_none());
    assert_eq!(multi, GroupsShown::default());

    let mut mixed = GroupsShown::default();
    mixed.show_group(64);
    mixed.main_signal(65);
    mixed.unshow_group(64);
    assert!(mixed.overflow.is_some());
    assert!(!mixed.knows_group(64));
    assert!(mixed.is_main_signal(65));
}

#[test]
fn groups_shown_tracks_exact_first_signal_and_count_across_inline_and_overflow() {
    let mut inline_first = GroupsShown::default();
    inline_first.show_group(5);
    inline_first.main_signal(5);
    inline_first.main_signal(64);
    inline_first.main_signal(u32::MAX - 1);
    assert_eq!(inline_first.main_group_shown(), Some((5, 3)));
    assert!(inline_first.knows_group(5));
    assert!(inline_first.knows_group(64));
    assert!(inline_first.knows_group(u32::MAX - 1));
    assert!(!inline_first.is_main_signal(5));
    assert!(!inline_first.is_main_signal(64));
    assert!(!inline_first.is_main_signal(u32::MAX - 1));

    let mut direct = GroupsShown::default();
    direct.admit(Some("full_attention"), None, true, None, None);
    direct.show_group(5);
    direct.show_group(64);
    direct.show_group(u32::MAX - 1);
    assert_eq!(inline_first, direct);

    let mut overflow_first = GroupsShown::default();
    overflow_first.main_signal(64);
    overflow_first.main_signal(5);
    overflow_first.main_signal(200);
    assert_eq!(overflow_first.main_group_shown(), Some((64, 3)));

    let mut non_main_overflow_only = GroupsShown::default();
    non_main_overflow_only.show_group(70);
    non_main_overflow_only.main_signal(5);
    assert_eq!(non_main_overflow_only.main_group_shown(), Some((5, 1)));
    assert!(non_main_overflow_only.knows_group(5));
    assert!(non_main_overflow_only.knows_group(70));

    let mut zero_first = GroupsShown::default();
    zero_first.main_signal(0);
    zero_first.main_signal(5);
    zero_first.main_signal(64);
    assert_eq!(zero_first.main_group_shown(), Some((0, 3)));

    let mut overflow_only = GroupsShown::default();
    overflow_only.main_signal(64);
    assert_eq!(overflow_only.main_group_shown(), Some((64, 1)));

    let mut already_shown = GroupsShown::default();
    already_shown.admit(Some("sliding_window"), Some(5), true, None, None);
    already_shown.admit(Some("full_attention"), Some(1), true, None, None);
    assert_eq!(already_shown.main_group_shown(), None);
    assert!(already_shown.is_main_signal(5));
}

#[test]
fn overflow_main_transition_and_fallback_restart_stay_exact() {
    let indexer = KvIndex::chain();
    let w1 = indexer.intern_worker("http://w1:8000").unwrap();
    let mut wb = WorkerIndexState::default();
    let overflow_windows: Vec<KvCacheEvent> = (64..=79)
        .map(|group| window_only_store(group, i64::from(group), None, &[group, 20, 30, 40]))
        .collect();
    apply_events(&overflow_windows, w1, &indexer, &mut wb);
    assert_eq!(indexer.current_size(), 16);
    assert!(!wb.shown.main_shown);

    apply_events(&[main_store_in(200, 1000, &SECOND)], w1, &indexer, &mut wb);
    assert!(wb.shown.main_shown);
    assert_eq!(wb.counters.main_signal_dropped, 16);
    assert_eq!(indexer.current_size(), 1);
    assert!(!wb.shown.knows_group(200));
    for group in 64..=79 {
        assert!(wb.shown.knows_group(group));
        assert!(!wb.shown.is_main_signal(group));
    }
    apply_events(&[removal_in(64, 1000)], w1, &indexer, &mut wb);
    assert_eq!(indexer.current_size(), 1);
    assert_eq!(wb.counters.group_removals, 1);
    apply_events(&[removal_in(200, 1000)], w1, &indexer, &mut wb);
    assert_eq!(indexer.current_size(), 0);

    let w2 = indexer.intern_worker("http://w2:8000").unwrap();
    let mut wb2 = WorkerIndexState::default();
    let mut fallback: Vec<KvCacheEvent> = (64..=79)
        .map(|group| kindless_store(group, i64::from(group), &[group, 20, 30, 40]))
        .collect();
    fallback.push(window_only_store(80, 80, None, &SECOND));
    apply_events(&fallback, w2, &indexer, &mut wb2);
    assert_eq!(indexer.current_size(), 17);
    assert!(wb2.shown.is_main_signal(80));

    apply_events(&[main_store_in(0, 1000, &THIRD)], w2, &indexer, &mut wb2);
    assert!(wb2.shown.main_shown);
    assert_eq!(wb2.counters.main_signal_dropped, 17);
    assert_eq!(indexer.current_size(), 1);
    assert!(wb2.shown.knows_group(80));
    apply_events(&[removal_in(80, 1000)], w2, &indexer, &mut wb2);
    assert_eq!(indexer.current_size(), 1);
    assert_eq!(wb2.counters.group_removals, 1);
}

#[test]
fn promoting_a_preseeded_group_preserves_copies_and_drops_tokenless_stores() {
    let one = compute_request_content_hashes(&TOKENS, 4);
    for group in [1u32, 64u32] {
        let indexer = KvIndex::chain();
        let w1 = indexer.intern_worker("http://w1:8000").unwrap();
        let mut wb = WorkerIndexState::default();
        apply_events(
            &[
                main_store_in(0, 1, &TOKENS),
                group_store(group, Some("mamba"), None, &[99]),
            ],
            w1,
            &indexer,
            &mut wb,
        );
        apply_events(
            &[
                kindless_store(group, 1, &TOKENS),
                main_store_in(group, 8, &SECOND),
            ],
            w1,
            &indexer,
            &mut wb,
        );
        assert!(!wb.shown.knows_group(group));
        assert_eq!(wb.counters.duplicate_copies, 1);
        assert_eq!(indexer.current_size(), 2);

        apply_events(&[removal_in(group, 1)], w1, &indexer, &mut wb);
        assert!(routable(&indexer, w1, &one));
        assert_eq!(indexer.current_size(), 2);

        apply_events(&[removal_in(0, 1)], w1, &indexer, &mut wb);
        assert!(!routable(&indexer, w1, &one));
        assert_eq!(indexer.current_size(), 1);
    }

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
    let view = wb.groups.clone().expect("the view");
    assert_eq!(view.retained_blocks(), 1);

    apply_events(
        &[
            group_store(1, None, None, &[8]),
            removal_in(1, 8),
            main_store_in(1, 8, &SECOND),
        ],
        w1,
        &indexer,
        &mut wb,
    );
    assert!(!wb.shown.knows_group(1));
    assert_eq!(wb.counters.tokenless_stores, 1);
    assert_eq!(indexer.current_size(), 2);
    assert_eq!(view.retained_blocks(), 1);
}

#[test]
fn overflow_kindless_duplicate_survives_rewritten_removal() {
    let indexer = KvIndex::chain();
    let w1 = indexer.intern_worker("http://w1:8000").unwrap();
    let mut wb = WorkerIndexState::default();
    let one = compute_request_content_hashes(&TOKENS, 4);

    let mut setup = vec![main_store_in(0, 1, &TOKENS)];
    for group in 64..=79 {
        setup.push(group_store(
            group,
            Some("mamba"),
            None,
            &[100 + i64::from(group)],
        ));
    }
    apply_events(&setup, w1, &indexer, &mut wb);

    apply_events(&[kindless_store(80, 1, &TOKENS)], w1, &indexer, &mut wb);
    assert_eq!(wb.counters.duplicate_copies, 1);
    apply_events(
        &[group_store(80, Some("sliding_window"), Some(64), &[2])],
        w1,
        &indexer,
        &mut wb,
    );
    assert!(wb.shown.knows_group(80));

    apply_events(&[remove_event(removed_event(1))], w1, &indexer, &mut wb);
    assert!(routable(&indexer, w1, &one));
    assert_eq!(indexer.current_size(), 1);

    apply_events(&[removal_in(0, 1)], w1, &indexer, &mut wb);
    assert!(!routable(&indexer, w1, &one));
    assert_eq!(indexer.current_size(), 0);
    assert!(wb.copies.is_empty());
}

#[test]
fn overflow_signals_and_main_groups_stay_isolated_across_many_ids() {
    let indexer = KvIndex::chain();
    let w1 = indexer.intern_worker("http://w1:8000").unwrap();
    let mut wb = WorkerIndexState::default();
    let signal_ids: Vec<u32> = (64..=69).chain(99..=103).collect();
    let signal_stores: Vec<KvCacheEvent> = signal_ids
        .iter()
        .map(|&group| window_only_store(group, i64::from(group), None, &[group, 20, 30, 40]))
        .collect();
    apply_events(&signal_stores, w1, &indexer, &mut wb);
    assert_eq!(indexer.current_size(), signal_ids.len());
    for &group in &signal_ids {
        assert!(wb.shown.is_main_signal(group));
    }
    assert!(!wb.shown.is_main_signal(80));
    let signal_removals: Vec<KvCacheEvent> = signal_ids
        .iter()
        .map(|&group| removal_in(group, i64::from(group)))
        .collect();
    apply_events(&signal_removals, w1, &indexer, &mut wb);
    assert_eq!(indexer.current_size(), 0);
    assert_eq!(wb.counters.window_only_removals, signal_ids.len() as u64);

    let w2 = indexer.intern_worker("http://w2:8000").unwrap();
    let mut wb2 = WorkerIndexState::default();
    let mut pinned = vec![
        main_store_in(200, 8, &TOKENS),
        main_store_in(200, 10, &SECOND),
    ];
    for group in 201..=220 {
        pinned.push(group_store(
            group,
            Some("sliding_window"),
            Some(64),
            &[i64::from(group)],
        ));
    }
    apply_events(&pinned, w2, &indexer, &mut wb2);
    assert!(!wb2.shown.knows_group(200));
    for group in 201..=220 {
        assert!(wb2.shown.knows_group(group));
    }
    let non_main_removals: Vec<KvCacheEvent> =
        (201..=220).map(|group| removal_in(group, 8)).collect();
    apply_events(&non_main_removals, w2, &indexer, &mut wb2);
    assert_eq!(indexer.current_size(), 2);
    assert_eq!(wb2.counters.group_removals, 20);
    apply_events(
        &[removal_in(200, 8), removal_in(200, 10)],
        w2,
        &indexer,
        &mut wb2,
    );
    assert_eq!(indexer.current_size(), 0);

    let w3 = indexer.intern_worker("http://w3:8000").unwrap();
    let mut wb3 = WorkerIndexState::default();
    let six_signals: Vec<KvCacheEvent> = (64..=69)
        .map(|group| window_only_store(group, i64::from(group), None, &[group, 20, 30, 40]))
        .collect();
    apply_events(&six_signals, w3, &indexer, &mut wb3);
    apply_events(
        &[
            group_store(64, Some("sliding_window"), Some(64), &[10]),
            main_store_in(200, 10, &SECOND),
        ],
        w3,
        &indexer,
        &mut wb3,
    );
    assert!(wb3.shown.main_shown);
    assert_eq!(wb3.counters.main_signal_dropped, 6);
    assert_eq!(indexer.current_size(), 1);
    for group in 64..=69 {
        assert!(wb3.shown.knows_group(group));
        assert!(!wb3.shown.is_main_signal(group));
    }
    apply_events(&[removal_in(64, 10)], w3, &indexer, &mut wb3);
    assert_eq!(indexer.current_size(), 1);
    assert_eq!(wb3.counters.group_removals, 1);
    apply_events(&[removal_in(200, 10)], w3, &indexer, &mut wb3);
    assert_eq!(indexer.current_size(), 0);
}

#[test]
fn narrow_descendants_of_dropped_parent_are_not_rerooted() {
    let indexer = KvIndex::chain();
    let w1 = indexer.intern_worker("http://w1:8000").expect("worker id");
    let mut wb = WorkerIndexState::default();
    let second_root = compute_request_content_hashes(&SECOND, 4);
    let third_root = compute_request_content_hashes(&THIRD, 4);

    apply_stored(&stored_event(10, &TOKENS), w1, &indexer, &mut wb);
    assert_eq!(indexer.current_size(), 1);

    let child = KvBlocksStored {
        parent_block_hash: Some(11),
        ..stored_event(12, &SECOND)
    };
    apply_stored(&child, w1, &indexer, &mut wb);
    assert_eq!(indexer.current_size(), 1);
    assert!(!routable(&indexer, w1, &second_root));
    assert_eq!(wb.counters.parentless_stores, 1);
    assert_eq!(wb.counters.parentless_blocks, 1);

    let grandchild = KvBlocksStored {
        parent_block_hash: Some(12),
        ..stored_event(13, &THIRD)
    };
    apply_stored(&grandchild, w1, &indexer, &mut wb);
    assert_eq!(indexer.current_size(), 1);
    assert!(!routable(&indexer, w1, &third_root));
    assert_eq!(wb.counters.parentless_stores, 2);
    assert_eq!(wb.counters.parentless_blocks, 2);

    let sibling = KvBlocksStored {
        parent_block_hash: Some(10),
        ..stored_event(14, &THIRD)
    };
    apply_stored(&sibling, w1, &indexer, &mut wb);
    assert_eq!(indexer.current_size(), 2);
    let chained: Vec<u32> = TOKENS.iter().chain(THIRD.iter()).copied().collect();
    assert_eq!(
        overlap(&indexer, w1, &compute_request_content_hashes(&chained, 4)),
        2
    );
    assert!(!routable(&indexer, w1, &third_root));
}

#[test]
fn parentless_store_on_cold_worker_is_not_rerooted_and_root_chains_work() {
    let indexer = KvIndex::chain();
    let w1 = indexer
        .intern_worker("http://cold:8000")
        .expect("worker id");
    let mut wb = WorkerIndexState::default();
    let second_root = compute_request_content_hashes(&SECOND, 4);
    let third_root = compute_request_content_hashes(&THIRD, 4);

    let child = KvBlocksStored {
        parent_block_hash: Some(10),
        ..stored_event(11, &SECOND)
    };
    apply_stored(&child, w1, &indexer, &mut wb);
    assert_eq!(indexer.current_size(), 0);
    assert!(!routable(&indexer, w1, &second_root));
    assert_eq!(wb.counters.parentless_stores, 1);
    assert_eq!(wb.counters.parentless_blocks, 1);

    let grandchild = KvBlocksStored {
        parent_block_hash: Some(11),
        ..stored_event(12, &THIRD)
    };
    apply_stored(&grandchild, w1, &indexer, &mut wb);
    assert_eq!(indexer.current_size(), 0);
    assert!(!routable(&indexer, w1, &third_root));
    assert_eq!(wb.counters.parentless_stores, 2);
    assert_eq!(wb.counters.parentless_blocks, 2);

    apply_stored(&stored_event(20, &TOKENS), w1, &indexer, &mut wb);
    let next = KvBlocksStored {
        parent_block_hash: Some(20),
        ..stored_event(21, &SECOND)
    };
    apply_stored(&next, w1, &indexer, &mut wb);
    assert_eq!(indexer.current_size(), 2);
    let full: Vec<u32> = TOKENS.iter().chain(SECOND.iter()).copied().collect();
    assert_eq!(
        overlap(&indexer, w1, &compute_request_content_hashes(&full, 4)),
        2
    );
    assert_eq!(wb.counters.parentless_stores, 2);
}

#[test]
fn parentless_store_counts_held_copies_keeps_group_view_and_reattaches_later() {
    let indexer = KvIndex::chain();
    let w1 = indexer
        .intern_worker("http://hybrid:8000")
        .expect("worker id");
    let mut wb = WorkerIndexState::default();
    let second_root = compute_request_content_hashes(&SECOND, 4);

    let mut root_main = stored_event(1, &TOKENS);
    root_main.group_idx = Some(0);
    root_main.kv_cache_spec_kind = Some("full_attention".to_string());
    apply_events(
        &[
            store_event(root_main),
            group_store(1, Some("sliding_window"), Some(64), &[1]),
        ],
        w1,
        &indexer,
        &mut wb,
    );
    let view = wb.groups.clone().expect("hybrid group view");
    assert!(view.is_complete());
    assert_eq!(view.named_blocks(), 1);

    let orphan_host = KvBlocksStored {
        blocks: vec![block(1, &TOKENS), block(2, &SECOND)],
        parent_block_hash: Some(999),
        tier: Some(KvCacheTier::Host as i32),
        group_idx: Some(0),
        kv_cache_spec_kind: Some("full_attention".to_string()),
        ..Default::default()
    };
    apply_events(&[store_event(orphan_host)], w1, &indexer, &mut wb);
    assert_eq!(indexer.current_size(), 1);
    assert!(!routable(&indexer, w1, &second_root));
    assert_eq!(wb.copies.len(), 1);
    assert_eq!(
        wb.copies[&SequenceHash::from(1i64)],
        Copies { device: 1, host: 1 }
    );
    assert_eq!(wb.counters.duplicate_copies, 0);
    assert_eq!(wb.counters.parentless_stores, 1);
    assert_eq!(wb.counters.parentless_blocks, 2);
    assert!(view.is_complete());
    assert_eq!(view.named_blocks(), 1);

    let reattached = KvBlocksStored {
        blocks: vec![block(1, &TOKENS), block(2, &SECOND)],
        parent_block_hash: None,
        group_idx: Some(0),
        kv_cache_spec_kind: Some("full_attention".to_string()),
        ..Default::default()
    };
    apply_events(&[store_event(reattached)], w1, &indexer, &mut wb);
    assert_eq!(indexer.current_size(), 2);
    let full: Vec<u32> = TOKENS.iter().chain(SECOND.iter()).copied().collect();
    assert_eq!(
        overlap(&indexer, w1, &compute_request_content_hashes(&full, 4)),
        2
    );
    assert!(!routable(&indexer, w1, &second_root));

    let mut host_removal = removal_in(0, 1);
    if let Some(kv_cache_event::Data::Removed(removed)) = &mut host_removal.data {
        removed.tier = Some(KvCacheTier::Host as i32);
    }
    apply_events(
        &[removal_in(0, 1), removal_in(0, 1), removal_in(0, 2)],
        w1,
        &indexer,
        &mut wb,
    );
    assert_eq!(indexer.current_size(), 1);
    assert_eq!(
        wb.copies[&SequenceHash::from(1i64)],
        Copies { device: 0, host: 1 }
    );
    apply_events(&[host_removal], w1, &indexer, &mut wb);
    assert_eq!(indexer.current_size(), 0);
    assert!(wb.copies.is_empty());
}

#[test]
fn missing_parent_store_counts_duplicate_copy_of_still_held_block() {
    let indexer = KvIndex::chain();
    let w1 = indexer.intern_worker("http://w1:8000").expect("worker id");
    let mut wb = WorkerIndexState::default();
    let third_root = compute_request_content_hashes(&THIRD, 4);
    let full: Vec<u32> = TOKENS
        .iter()
        .chain(SECOND.iter())
        .chain(THIRD.iter())
        .copied()
        .collect();
    let full_hashes = compute_request_content_hashes(&full, 4);

    apply_stored(&stored_event(1, &TOKENS), w1, &indexer, &mut wb);
    let block_b = KvBlocksStored {
        parent_block_hash: Some(1),
        ..stored_event(2, &SECOND)
    };
    apply_stored(&block_b, w1, &indexer, &mut wb);
    let block_c = KvBlocksStored {
        parent_block_hash: Some(2),
        ..stored_event(3, &THIRD)
    };
    apply_stored(&block_c, w1, &indexer, &mut wb);
    assert_eq!(indexer.current_size(), 3);
    assert_eq!(overlap(&indexer, w1, &full_hashes), 3);

    apply_removed(&removed_event(2), w1, &indexer, &mut wb);
    assert!(!wb.blocks.contains_key(SequenceHash::from(2i64)));
    assert!(wb.blocks.contains_key(SequenceHash::from(3i64)));

    apply_stored(&block_c, w1, &indexer, &mut wb);
    assert_eq!(indexer.current_size(), 2);
    assert!(!routable(&indexer, w1, &third_root));
    assert_eq!(wb.counters.parentless_stores, 1);
    assert_eq!(wb.counters.parentless_blocks, 1);
    assert_eq!(
        wb.copies.get(&SequenceHash::from(3i64)).copied(),
        Some(Copies { device: 2, host: 0 })
    );
    assert_eq!(wb.counters.duplicate_copies, 1);

    apply_stored(&block_b, w1, &indexer, &mut wb);
    assert_eq!(indexer.current_size(), 3);
    assert_eq!(overlap(&indexer, w1, &full_hashes), 3);

    apply_removed(&removed_event(3), w1, &indexer, &mut wb);
    assert!(wb.blocks.contains_key(SequenceHash::from(3i64)));
    assert_eq!(indexer.current_size(), 3);
    assert_eq!(overlap(&indexer, w1, &full_hashes), 3);
    assert_eq!(
        wb.copies.get(&SequenceHash::from(3i64)).copied(),
        Some(Copies { device: 1, host: 0 })
    );

    apply_removed(&removed_event(3), w1, &indexer, &mut wb);
    assert!(!wb.blocks.contains_key(SequenceHash::from(3i64)));
    assert_eq!(indexer.current_size(), 2);
    assert_eq!(overlap(&indexer, w1, &full_hashes), 2);
    assert!(wb.copies.is_empty());
}

#[test]
fn stale_parent_error_from_index_is_not_rerooted_and_counts_held_copies() {
    use std::cell::Cell;

    struct StaleIndex {
        calls: Cell<usize>,
        groups: GroupViews,
    }

    impl BlockIndex for StaleIndex {
        type Held = Marks;

        fn apply_stored(
            &self,
            _: u32,
            _: &[StoredBlock],
            parent: Option<SequenceHash>,
            held: &mut Marks,
        ) -> Result<(), ApplyError> {
            self.calls.set(self.calls.get() + 1);
            if let Some(parent) = parent {
                held.0.retain(|&mark| SequenceHash::from(mark) != parent);
                Err(ApplyError::ParentBlockNotFound)
            } else {
                Ok(())
            }
        }

        fn apply_removed(&self, _: u32, _: &[SequenceHash], _: &mut Marks) {}

        fn apply_cleared(&self, _: u32, _: &mut Marks) {}

        fn groups(&self, worker: u32) -> Arc<WorkerGroups> {
            self.groups.get_or_create(worker)
        }
    }

    let indexer = StaleIndex {
        calls: Cell::new(0),
        groups: GroupViews::new(),
    };
    let mut wb = WorkerIndexState {
        blocks: Marks(vec![1, 3]),
        ..Default::default()
    };
    let stored = KvBlocksStored {
        blocks: vec![block(1, &TOKENS), block(3, &THIRD), block(2, &SECOND)],
        parent_block_hash: Some(1),
        tier: Some(KvCacheTier::Host as i32),
        ..Default::default()
    };
    apply_stored(&stored, 0, &indexer, &mut wb);
    assert_eq!(indexer.calls.get(), 1);
    assert_eq!(wb.copies.len(), 1);
    assert_eq!(
        wb.copies.get(&SequenceHash::from(3i64)).copied(),
        Some(Copies { device: 1, host: 1 })
    );
    assert_eq!(wb.counters.duplicate_copies, 0);
    assert_eq!(wb.counters.parentless_stores, 1);
    assert_eq!(wb.counters.parentless_blocks, 3);
}

struct EmptyingCapIndex {
    inner: KvIndex,
    empty_next: std::cell::Cell<bool>,
}

impl BlockIndex for EmptyingCapIndex {
    type Held = ChainBlockMap;

    fn apply_stored(
        &self,
        worker: u32,
        blocks: &[StoredBlock],
        parent: Option<SequenceHash>,
        held: &mut ChainBlockMap,
    ) -> Result<(), ApplyError> {
        if self.empty_next.replace(false) {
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
fn cap_refusal_that_empties_worker_map_clears_copies_and_restarts_groups() {
    use std::cell::Cell;

    let indexer = EmptyingCapIndex {
        inner: KvIndex::chain(),
        empty_next: Cell::new(false),
    };
    let w1 = indexer
        .inner
        .intern_worker("http://cap-empty:8000")
        .expect("worker id");
    let mut wb = WorkerIndexState::default();
    let tokens_content = compute_request_content_hashes(&TOKENS, 4);
    let tokens_prefixes = request_prefix_hashes(&tokens_content);

    let mut root_main = stored_event(1, &TOKENS);
    root_main.group_idx = Some(0);
    root_main.kv_cache_spec_kind = Some("full_attention".to_string());
    apply_events(
        &[
            store_event(root_main.clone()),
            group_store(1, Some("sliding_window"), Some(64), &[1]),
        ],
        w1,
        &indexer,
        &mut wb,
    );
    let view = wb.groups.clone().expect("hybrid group view");
    assert_eq!(indexer.inner.current_size(), 1);
    assert!(wb.blocks.contains_key(SequenceHash::from(1i64)));
    assert_eq!(view.named_blocks(), 1);
    assert_eq!(view.retained_blocks(), 1);
    let initial = overlap(&indexer.inner, w1, &tokens_content);
    assert_eq!(initial, 1);
    assert_eq!(view.cap(&tokens_prefixes, initial, 4).depth, 1);
    assert_eq!(wb.block_of_record(), Some(4));
    assert!(wb.copies.is_empty());

    apply_events(&[store_event(root_main.clone())], w1, &indexer, &mut wb);
    assert_eq!(
        wb.copies.get(&SequenceHash::from(1i64)),
        Some(&Copies { device: 2, host: 0 })
    );

    indexer.empty_next.set(true);
    let mut refused_host = root_main.clone();
    refused_host.tier = Some(KvCacheTier::Host as i32);
    apply_events(&[store_event(refused_host)], w1, &indexer, &mut wb);
    assert_eq!(wb.counters.cap_refused_stores, 1);
    assert_eq!(wb.counters.cap_refused_blocks, 1);
    assert_eq!(wb.blocks.len(), 0);
    assert_eq!(wb.copies.len(), 0);
    assert_eq!(view.named_blocks(), 0);
    assert_eq!(view.retained_blocks(), 0);
    assert_eq!(view.pending_blocks(), 1);
    assert!(view.is_complete());
    assert_eq!(wb.block_of_record(), Some(4));

    apply_events(&[store_event(root_main)], w1, &indexer, &mut wb);
    assert!(wb.blocks.contains_key(SequenceHash::from(1i64)));
    assert_eq!(indexer.inner.current_size(), 1);
    assert!(wb.copies.is_empty());
    assert_eq!(view.named_blocks(), 1);
    assert_eq!(view.retained_blocks(), 1);
    assert_eq!(view.pending_blocks(), 0);
    let restored = overlap(&indexer.inner, w1, &tokens_content);
    assert_eq!(restored, 1);
    assert_eq!(view.cap(&tokens_prefixes, restored, 4).depth, 1);

    apply_events(&[removal_in(0, 1)], w1, &indexer, &mut wb);
    assert!(!wb.blocks.contains_key(SequenceHash::from(1i64)));
    assert_eq!(indexer.inner.current_size(), 0);
    assert!(wb.copies.is_empty());
    assert_eq!(wb.counters.unknown_copy, 0);
}

#[test]
fn cap_refusal_that_empties_worker_map_refreshes_group_dropped_when_pending_is_full() {
    use std::cell::Cell;

    let indexer = EmptyingCapIndex {
        inner: KvIndex::chain(),
        empty_next: Cell::new(false),
    };
    let w1 = indexer
        .inner
        .intern_worker("http://cap-empty-full-pending:8000")
        .expect("worker id");
    let mut wb = WorkerIndexState::default();

    let mut root_main = stored_event(1, &TOKENS);
    root_main.group_idx = Some(0);
    root_main.kv_cache_spec_kind = Some("full_attention".to_string());
    apply_events(
        &[
            store_event(root_main.clone()),
            group_store(1, Some("sliding_window"), Some(64), &[1]),
        ],
        w1,
        &indexer,
        &mut wb,
    );
    let view = wb.groups.clone().expect("hybrid group view");
    assert_eq!(wb.counters.group_dropped, 0);
    assert_eq!(view.dropped_blocks(), 0);

    // Fill the group view's pending queue to PENDING_CAP (1 << 20) with unrelated hashes so
    // view.restarted() must drop block 1 when emptying the worker map.
    let pending_cap = 1usize << 20;
    let filler: Vec<SequenceHash> = (10_000..10_000 + pending_cap as u64)
        .map(SequenceHash)
        .collect();
    assert_eq!(view.waiting(1u16 << 1, &filler), pending_cap);
    assert_eq!(view.pending_blocks(), pending_cap);
    assert_eq!(view.dropped_blocks(), 0);

    indexer.empty_next.set(true);
    let mut refused_host = root_main;
    refused_host.tier = Some(KvCacheTier::Host as i32);
    apply_events(&[store_event(refused_host)], w1, &indexer, &mut wb);

    assert_eq!(wb.blocks.len(), 0);
    assert_eq!(view.dropped_blocks(), 1);
    assert_eq!(
        wb.counters.group_dropped, 1,
        "cap-emptied restart must refresh counters.group_dropped immediately"
    );
}

struct RecordingIndex {
    inner: KvIndex,
    max_stored: std::cell::Cell<usize>,
    max_removed: std::cell::Cell<usize>,
    stored_calls: std::cell::Cell<usize>,
    removed_calls: std::cell::Cell<usize>,
    last_removed: std::cell::RefCell<Vec<SequenceHash>>,
}

impl RecordingIndex {
    fn new() -> Self {
        Self {
            inner: KvIndex::chain(),
            max_stored: std::cell::Cell::new(0),
            max_removed: std::cell::Cell::new(0),
            stored_calls: std::cell::Cell::new(0),
            removed_calls: std::cell::Cell::new(0),
            last_removed: std::cell::RefCell::new(Vec::new()),
        }
    }
}

impl BlockIndex for RecordingIndex {
    type Held = ChainBlockMap;

    fn apply_stored(
        &self,
        worker: u32,
        blocks: &[StoredBlock],
        parent: Option<SequenceHash>,
        held: &mut ChainBlockMap,
    ) -> Result<(), ApplyError> {
        self.stored_calls.set(self.stored_calls.get() + 1);
        self.max_stored.set(self.max_stored.get().max(blocks.len()));
        self.inner.apply_stored(worker, blocks, parent, held)
    }

    fn apply_removed(&self, worker: u32, hashes: &[SequenceHash], held: &mut ChainBlockMap) {
        self.removed_calls.set(self.removed_calls.get() + 1);
        self.max_removed
            .set(self.max_removed.get().max(hashes.len()));
        *self.last_removed.borrow_mut() = hashes.to_vec();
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
fn a_large_removal_stays_bounded_and_skips_an_empty_worker() {
    const LARGE: usize = 3 * SCRATCH_CAP + 17;
    const PRIME: usize = SCRATCH_CAP / 2 + 100;
    let recorded = RecordingIndex::new();
    let w1 = recorded.inner.intern_worker("http://w1:8000").unwrap();
    let mut wb = WorkerIndexState::default();

    let unknown = KvBlocksRemoved {
        block_hashes: (1..=LARGE as i64).collect(),
        ..Default::default()
    };
    apply_removed(&unknown, w1, &recorded, &mut wb);
    assert_eq!(
        recorded.removed_calls.get(),
        0,
        "an empty worker with no copies or group view should skip apply_removed"
    );
    assert_eq!(wb.scratch_hashes.capacity(), 0);

    let unknown_small = KvBlocksRemoved {
        block_hashes: (1..=8).collect(),
        ..Default::default()
    };
    apply_removed(&unknown_small, w1, &recorded, &mut wb);
    assert_eq!(recorded.removed_calls.get(), 0);
    assert_eq!(wb.scratch_hashes.capacity(), 0);

    let unknown_host = KvBlocksRemoved {
        block_hashes: (1..=LARGE as i64).collect(),
        tier: Some(KvCacheTier::Host as i32),
        ..Default::default()
    };
    apply_removed(&unknown_host, w1, &recorded, &mut wb);
    assert_eq!(recorded.removed_calls.get(), 0);
    assert_eq!(wb.counters.unknown_copy, LARGE as u64);
    assert_eq!(wb.scratch_hashes.capacity(), 0);

    for base in [30_000i64, 40_000i64] {
        apply_stored(
            &KvBlocksStored {
                blocks: (1..=16i64)
                    .map(|i| block(base + i, &[i as u32, 5, 7, 11]))
                    .collect(),
                parent_block_hash: None,
                ..Default::default()
            },
            w1,
            &recorded,
            &mut wb,
        );
        apply_removed(
            &KvBlocksRemoved {
                block_hashes: (1..=16i64).map(|i| base + i).collect(),
                ..Default::default()
            },
            w1,
            &recorded,
            &mut wb,
        );
        assert_eq!(wb.scratch_hashes.capacity(), 16);
        assert!(wb.scratch_hashes.is_empty());
    }

    let prime_stored = KvBlocksStored {
        blocks: (1..=PRIME as i64)
            .map(|i| block(50_000 + i, &[i as u32, 11, 13, 17]))
            .collect(),
        parent_block_hash: None,
        ..Default::default()
    };
    apply_stored(&prime_stored, w1, &recorded, &mut wb);
    apply_removed(
        &KvBlocksRemoved {
            block_hashes: (1..=PRIME as i64).map(|i| 50_000 + i).collect(),
            ..Default::default()
        },
        w1,
        &recorded,
        &mut wb,
    );
    assert_eq!(wb.scratch_hashes.capacity(), PRIME);
    assert!(wb.scratch_hashes.is_empty());

    apply_stored(&stored_event(55_000, &[3, 3, 3, 1]), w1, &recorded, &mut wb);
    apply_removed(&removed_event(55_000), w1, &recorded, &mut wb);
    assert_eq!(wb.scratch_hashes.capacity(), PRIME);
    assert!(wb.scratch_hashes.is_empty());

    apply_stored(
        &KvBlocksStored {
            blocks: (1..=(PRIME + 1) as i64)
                .map(|i| block(56_000 + i, &[i as u32, 7, 11, 13]))
                .collect(),
            parent_block_hash: None,
            ..Default::default()
        },
        w1,
        &recorded,
        &mut wb,
    );
    apply_removed(
        &KvBlocksRemoved {
            block_hashes: (1..=(PRIME + 1) as i64).map(|i| 56_000 + i).collect(),
            ..Default::default()
        },
        w1,
        &recorded,
        &mut wb,
    );
    assert_eq!(wb.scratch_hashes.capacity(), SCRATCH_CAP);
    assert!(wb.scratch_hashes.is_empty());

    apply_stored(&stored_event(70_000, &[7, 0, 0, 1]), w1, &recorded, &mut wb);
    recorded.removed_calls.set(0);
    let over_unknown = KvBlocksRemoved {
        block_hashes: (80_001..=80_000 + SCRATCH_CAP as i64 + 1).collect(),
        ..Default::default()
    };
    apply_removed(&over_unknown, w1, &recorded, &mut wb);
    assert_eq!(recorded.removed_calls.get(), 1);
    assert_eq!(wb.scratch_hashes.capacity(), SCRATCH_CAP);
    assert!(wb.scratch_hashes.is_empty());
    assert_eq!(wb.blocks.len(), 1);
    apply_cleared(w1, &recorded, &mut wb);

    let stored = KvBlocksStored {
        blocks: (1..=LARGE as i64)
            .map(|i| block(i, &[i as u32, 3, 5, 7]))
            .collect(),
        parent_block_hash: None,
        ..Default::default()
    };
    apply_stored(&stored, w1, &recorded, &mut wb);

    let host_blocks = KvBlocksStored {
        blocks: (1..=LARGE as i64)
            .filter(|i| i % 3 == 0)
            .map(|i| block(i, &[i as u32, 3, 5, 7]))
            .collect(),
        parent_block_hash: None,
        tier: Some(KvCacheTier::Host as i32),
        ..Default::default()
    };
    apply_stored(&host_blocks, w1, &recorded, &mut wb);

    recorded.removed_calls.set(0);
    let remove_all = KvBlocksRemoved {
        block_hashes: (1..=LARGE as i64).collect(),
        ..Default::default()
    };
    apply_removed(&remove_all, w1, &recorded, &mut wb);
    assert_eq!(recorded.removed_calls.get(), 1);
    assert_eq!(wb.scratch_hashes.capacity(), SCRATCH_CAP);
    assert!(wb.scratch_hashes.is_empty());
    let host_kept = LARGE / 3;
    assert_eq!(recorded.inner.current_size(), host_kept);

    recorded.removed_calls.set(0);
    let remove_host = KvBlocksRemoved {
        block_hashes: (1..=LARGE as i64).filter(|i| i % 3 == 0).collect(),
        tier: Some(KvCacheTier::Host as i32),
        ..Default::default()
    };
    apply_removed(&remove_host, w1, &recorded, &mut wb);
    assert_eq!(recorded.removed_calls.get(), 1);
    assert_eq!(recorded.inner.current_size(), 0);
    assert!(wb.copies.is_empty());
    assert_eq!(wb.scratch_hashes.capacity(), SCRATCH_CAP);
    assert!(wb.scratch_hashes.is_empty());

    apply_stored(&stored, w1, &recorded, &mut wb);
    recorded.removed_calls.set(0);
    recorded.max_removed.set(0);
    apply_removed(
        &KvBlocksRemoved {
            block_hashes: (1..=LARGE as i64).collect(),
            ..Default::default()
        },
        w1,
        &recorded,
        &mut wb,
    );
    assert_eq!(recorded.removed_calls.get(), 1);
    assert_eq!(recorded.max_removed.get(), LARGE);
    assert_eq!(recorded.inner.current_size(), 0);
    assert_eq!(wb.scratch_hashes.capacity(), SCRATCH_CAP);
    assert!(wb.scratch_hashes.is_empty());
}

#[test]
fn a_large_hybrid_event_reuses_and_bounds_group_scratch() {
    const LARGE: usize = 2 * SCRATCH_CAP + 5;
    const PRIME: usize = SCRATCH_CAP / 2 + 100;
    let recorded = RecordingIndex::new();
    let w1 = recorded.inner.intern_worker("http://w1:8000").unwrap();
    let mut wb = WorkerIndexState::default();

    let mut root_main = stored_event(1, &[0, 2, 4, 6]);
    root_main.kv_cache_spec_kind = Some("full_attention".to_string());
    root_main.group_idx = Some(0);
    let main_ev = KvBlocksStored {
        blocks: (2..=(LARGE + 1) as i64)
            .map(|i| block(i, &[i as u32, 2, 4, 6]))
            .collect(),
        parent_block_hash: Some(1),
        kv_cache_spec_kind: Some("full_attention".to_string()),
        group_idx: Some(0),
        ..Default::default()
    };
    let hashes: Vec<i64> = (1..=(LARGE + 1) as i64).collect();
    let pending_hashes: Vec<i64> = (900_000..900_000 + SCRATCH_CAP as i64 + 3).collect();
    apply_events(
        &[
            store_event(root_main),
            store_event(main_ev),
            group_store(1, Some("sliding_window"), Some(16), &hashes),
            group_store(1, Some("sliding_window"), Some(16), &pending_hashes),
        ],
        w1,
        &recorded,
        &mut wb,
    );
    assert_eq!(recorded.stored_calls.get(), 2);
    assert_eq!(recorded.max_stored.get(), LARGE);
    assert!(wb.scratch_stored.capacity() <= SCRATCH_CAP);
    assert!(wb.scratch_indexed.capacity() <= SCRATCH_CAP);
    assert_eq!(wb.scratch_hashes.capacity(), 0);
    assert!(wb.scratch_hashes.is_empty());
    let view = recorded.inner.groups().get(w1).expect("the view");
    assert_eq!(view.retained_blocks(), LARGE + 1);
    assert_eq!(wb.counters.group_blocks, (LARGE + 1) as u64);
    assert_eq!(wb.counters.group_unplaced, (SCRATCH_CAP + 3) as u64);

    let pending_main = KvBlocksStored {
        blocks: pending_hashes
            .iter()
            .enumerate()
            .map(|(i, &h)| block(h, &[i as u32 + 1, 3, 6, 9]))
            .collect(),
        parent_block_hash: None,
        kv_cache_spec_kind: Some("full_attention".to_string()),
        group_idx: Some(0),
        ..Default::default()
    };
    apply_events(&[store_event(pending_main)], w1, &recorded, &mut wb);
    assert_eq!(recorded.stored_calls.get(), 3);
    assert_eq!(
        wb.counters.group_blocks,
        (LARGE + 1 + SCRATCH_CAP + 3) as u64
    );
    assert_eq!(view.pending_blocks(), 0);
    assert_eq!(view.retained_blocks(), LARGE + 1 + SCRATCH_CAP + 3);

    let mut req_contents = vec![compute_content_hash(&[0, 2, 4, 6])];
    req_contents
        .extend((2..=(LARGE + 1) as i64).map(|i| compute_content_hash(&[i as u32, 2, 4, 6])));
    let prefixes = request_prefix_hashes(&req_contents);
    assert_eq!(
        view.cap(&prefixes, (LARGE + 1) as u32, 4).depth,
        (LARGE + 1) as u32
    );

    let mut all_hashes = hashes.clone();
    all_hashes.extend(pending_hashes);
    let group_gone_ev = remove_event(KvBlocksRemoved {
        block_hashes: all_hashes.clone(),
        group_idx: Some(1),
        ..Default::default()
    });

    wb.scratch_hashes = Vec::new();
    assert_eq!(wb.scratch_hashes.capacity(), 0);
    apply_event(&group_gone_ev, w1, &recorded, &mut wb);
    assert_eq!(wb.scratch_hashes.capacity(), 0);
    assert!(wb.scratch_hashes.is_empty());
    assert_eq!(view.retained_blocks(), 0);

    let over_store = group_store(
        1,
        Some("sliding_window"),
        Some(16),
        &hashes[..SCRATCH_CAP + 1],
    );
    let over_remove = remove_event(KvBlocksRemoved {
        block_hashes: hashes[..SCRATCH_CAP + 1].to_vec(),
        group_idx: Some(1),
        ..Default::default()
    });
    wb.scratch_hashes = Vec::new();
    apply_event(&over_store, w1, &recorded, &mut wb);
    assert_eq!(wb.scratch_hashes.capacity(), 0);
    assert!(wb.scratch_hashes.is_empty());
    assert_eq!(view.retained_blocks(), SCRATCH_CAP + 1);
    apply_event(&over_remove, w1, &recorded, &mut wb);
    assert_eq!(wb.scratch_hashes.capacity(), 0);
    assert!(wb.scratch_hashes.is_empty());
    assert_eq!(view.retained_blocks(), 0);

    wb.scratch_hashes = Vec::new();
    assert_eq!(wb.scratch_hashes.capacity(), 0);
    let cap_store_a = group_store(1, Some("sliding_window"), Some(16), &hashes[..SCRATCH_CAP]);
    let cap_store_b = group_store(
        1,
        Some("sliding_window"),
        Some(16),
        &hashes[SCRATCH_CAP..2 * SCRATCH_CAP],
    );
    let cap_remove_a = remove_event(KvBlocksRemoved {
        block_hashes: hashes[..SCRATCH_CAP].to_vec(),
        group_idx: Some(1),
        ..Default::default()
    });
    let cap_remove_b = remove_event(KvBlocksRemoved {
        block_hashes: hashes[SCRATCH_CAP..2 * SCRATCH_CAP].to_vec(),
        group_idx: Some(1),
        ..Default::default()
    });
    apply_event(&cap_store_a, w1, &recorded, &mut wb);
    assert_eq!(wb.scratch_hashes.capacity(), SCRATCH_CAP);
    assert!(wb.scratch_hashes.is_empty());
    let scratch_ptr = wb.scratch_hashes.as_ptr();
    apply_event(&cap_store_b, w1, &recorded, &mut wb);
    assert_eq!(wb.scratch_hashes.as_ptr(), scratch_ptr);
    assert_eq!(wb.scratch_hashes.capacity(), SCRATCH_CAP);
    assert!(wb.scratch_hashes.is_empty());
    assert_eq!(view.retained_blocks(), 2 * SCRATCH_CAP);

    wb.scratch_hashes = Vec::new();
    assert_eq!(wb.scratch_hashes.capacity(), 0);
    apply_event(&cap_remove_a, w1, &recorded, &mut wb);
    assert_eq!(wb.scratch_hashes.capacity(), SCRATCH_CAP);
    assert!(wb.scratch_hashes.is_empty());
    assert_eq!(view.retained_blocks(), SCRATCH_CAP);
    let remove_ptr = wb.scratch_hashes.as_ptr();
    apply_event(&cap_remove_b, w1, &recorded, &mut wb);
    assert_eq!(wb.scratch_hashes.as_ptr(), remove_ptr);
    assert_eq!(wb.scratch_hashes.capacity(), SCRATCH_CAP);
    assert!(wb.scratch_hashes.is_empty());
    assert_eq!(view.retained_blocks(), 0);

    apply_event(&over_store, w1, &recorded, &mut wb);
    assert_eq!(wb.scratch_hashes.as_ptr(), remove_ptr);
    assert_eq!(wb.scratch_hashes.capacity(), SCRATCH_CAP);
    assert!(wb.scratch_hashes.is_empty());
    assert_eq!(view.retained_blocks(), SCRATCH_CAP + 1);
    apply_event(&over_remove, w1, &recorded, &mut wb);
    assert_eq!(wb.scratch_hashes.as_ptr(), remove_ptr);
    assert_eq!(wb.scratch_hashes.capacity(), SCRATCH_CAP);
    assert!(wb.scratch_hashes.is_empty());
    assert_eq!(view.retained_blocks(), 0);

    wb.scratch_hashes = Vec::with_capacity(PRIME);
    let prime_ptr = wb.scratch_hashes.as_ptr();
    assert_eq!(wb.scratch_hashes.capacity(), PRIME);
    apply_event(&group_gone_ev, w1, &recorded, &mut wb);
    assert_eq!(wb.scratch_hashes.as_ptr(), prime_ptr);
    assert_eq!(wb.scratch_hashes.capacity(), PRIME);
    assert!(wb.scratch_hashes.is_empty());
    assert_eq!(view.retained_blocks(), 0);

    apply_event(
        &group_store(1, Some("sliding_window"), Some(16), &hashes[..PRIME + 1]),
        w1,
        &recorded,
        &mut wb,
    );
    assert_eq!(wb.scratch_hashes.capacity(), SCRATCH_CAP);
    assert!(wb.scratch_hashes.is_empty());
    assert_eq!(view.retained_blocks(), PRIME + 1);
    wb.scratch_hashes = Vec::with_capacity(PRIME);
    apply_event(
        &remove_event(KvBlocksRemoved {
            block_hashes: hashes[..PRIME + 1].to_vec(),
            group_idx: Some(1),
            ..Default::default()
        }),
        w1,
        &recorded,
        &mut wb,
    );
    assert_eq!(wb.scratch_hashes.capacity(), SCRATCH_CAP);
    assert!(wb.scratch_hashes.is_empty());
    assert_eq!(view.retained_blocks(), 0);

    apply_event(&removal_in(0, all_hashes[0]), w1, &recorded, &mut wb);
    assert!(wb.scratch_hashes.is_empty());
    let blocks_before = wb.counters.group_blocks;
    let unplaced_before = wb.counters.group_unplaced;
    apply_event(
        &group_store(1, Some("sliding_window"), Some(16), &[all_hashes[1]]),
        w1,
        &recorded,
        &mut wb,
    );
    assert_eq!(wb.counters.group_blocks, blocks_before + 1);
    assert_eq!(wb.counters.group_unplaced, unplaced_before);
    assert_eq!(view.pending_blocks(), 0);
    assert!(wb.scratch_hashes.is_empty());
    apply_event(&removal_in(1, all_hashes[1]), w1, &recorded, &mut wb);
    assert!(wb.scratch_hashes.is_empty());

    let main_gone = KvBlocksRemoved {
        block_hashes: all_hashes[1..].to_vec(),
        group_idx: Some(0),
        ..Default::default()
    };
    recorded.removed_calls.set(0);
    apply_events(&[remove_event(main_gone)], w1, &recorded, &mut wb);
    assert_eq!(recorded.removed_calls.get(), 1);
    assert_eq!(wb.scratch_hashes.capacity(), SCRATCH_CAP);
    assert!(wb.scratch_hashes.is_empty());
    assert_eq!(recorded.inner.current_size(), 0);
    assert_eq!(view.retained_blocks(), 0);
    assert_eq!(view.named_blocks(), 0);
}

#[test]
fn large_ascending_shared_run_removal_uses_one_call_without_splitting() {
    const RUN_A: usize = SCRATCH_CAP + 5;
    let recorded = RecordingIndex::new();
    let w1 = recorded.inner.intern_worker("http://w1:8000").unwrap();
    let w2 = recorded.inner.intern_worker("http://w2:8000").unwrap();
    let mut wb1 = WorkerIndexState::default();
    let mut wb2 = WorkerIndexState::default();

    let run_a = KvBlocksStored {
        blocks: (1..=RUN_A as i64)
            .map(|i| block(i, &[i as u32, 11, 22, 33]))
            .collect(),
        parent_block_hash: None,
        ..Default::default()
    };
    apply_stored(&run_a, w1, &recorded, &mut wb1);
    apply_stored(&run_a, w2, &recorded, &mut wb2);

    let chain_b = KvBlocksStored {
        blocks: (1..=4i64)
            .map(|i| block(50_000 + i, &[i as u32, 44, 55, 66]))
            .collect(),
        parent_block_hash: None,
        ..Default::default()
    };
    apply_stored(&chain_b, w1, &recorded, &mut wb1);

    let stats_before = recorded.inner.chain.stats();
    assert_eq!(stats_before.runs_live, 2);
    recorded.removed_calls.set(0);

    let remove_a = KvBlocksRemoved {
        block_hashes: (1..=RUN_A as i64).collect(),
        ..Default::default()
    };
    apply_removed(&remove_a, w1, &recorded, &mut wb1);

    let stats_after = recorded.inner.chain.stats();
    assert_eq!(recorded.removed_calls.get(), 1);
    assert_eq!(stats_after.splits_by_hole, stats_before.splits_by_hole);
    assert_eq!(stats_after.runs_allocated, stats_before.runs_allocated);
    assert_eq!(stats_after.runs_live, 2);
    assert_eq!(wb1.blocks.len(), 4);
    assert!(wb1.scratch_hashes.capacity() <= SCRATCH_CAP);

    let b_query: Vec<ContentHash> = (1..=4u32)
        .map(|i| compute_content_hash(&[i, 44, 55, 66]))
        .collect();
    assert_eq!(overlap(&recorded.inner, w1, &b_query), 4);
    let a_query: Vec<ContentHash> = (1..=RUN_A as u32)
        .map(|i| compute_content_hash(&[i, 11, 22, 33]))
        .collect();
    assert_eq!(overlap(&recorded.inner, w2, &a_query), RUN_A as u32);
}

#[test]
fn root_first_removal_of_deep_segmented_chain_fits_small_stack() {
    const DEPTH: usize = 2_000;
    let index = KvIndex::chain();
    let w1 = index.intern_worker("http://w1:8000").unwrap();
    let anchor = index.intern_worker("http://anchor:8000").unwrap();
    let mut wb1 = WorkerIndexState::default();
    let mut wb_anchor = WorkerIndexState::default();

    for i in 0..DEPTH {
        let blk = block(1 + i as i64, &[i as u32 + 1, 70, 71, 72]);
        let ev = KvBlocksStored {
            blocks: vec![blk],
            parent_block_hash: (i > 0).then_some(i as i64),
            ..Default::default()
        };
        apply_stored(&ev, w1, &index, &mut wb1);
        if i + 1 < DEPTH {
            apply_stored(&ev, anchor, &index, &mut wb_anchor);
        }
    }
    apply_cleared(anchor, &index, &mut wb_anchor);
    assert_eq!(index.chain.stats().runs_live, DEPTH);
    assert_eq!(wb1.blocks.len(), DEPTH);

    let remove_root_first = KvBlocksRemoved {
        block_hashes: (1..=DEPTH as i64).collect(),
        ..Default::default()
    };
    let (index, wb1) = std::thread::Builder::new()
        .stack_size(256 * 1024)
        .spawn(move || {
            apply_removed(&remove_root_first, w1, &index, &mut wb1);
            (index, wb1)
        })
        .expect("spawn")
        .join()
        .expect("join");

    assert_eq!(wb1.blocks.len(), 0);
    assert_eq!(index.chain.stats().runs_live, 0);
    assert_eq!(index.current_size(), 0);
    assert!(wb1.scratch_hashes.capacity() <= SCRATCH_CAP);
}

#[test]
fn large_store_moving_root_hash_past_scratch_cap_matches_unsplit_store() {
    const LEN: usize = SCRATCH_CAP + 1;
    let tokens = [42u32, 7, 11, 13];
    let recorded = RecordingIndex::new();
    let reference = KvIndex::chain();
    let w1 = recorded.inner.intern_worker("http://w1:8000").unwrap();
    let w_ref = reference.intern_worker("http://w1:8000").unwrap();
    let mut wb = WorkerIndexState::default();
    let mut wb_ref = WorkerIndexState::default();

    let initial = stored_event(LEN as i64, &tokens);
    apply_stored(&initial, w1, &recorded, &mut wb);
    let initial_ref = [convert_kv_block(&initial.blocks[0], XXH3_SEED)];
    reference
        .chain
        .apply_stored(w_ref, &initial_ref, None, &mut wb_ref.blocks)
        .unwrap();

    recorded.stored_calls.set(0);
    recorded.max_stored.set(0);
    let move_ev = KvBlocksStored {
        blocks: (1..=LEN as i64).map(|i| block(i, &tokens)).collect(),
        parent_block_hash: None,
        ..Default::default()
    };
    apply_stored(&move_ev, w1, &recorded, &mut wb);
    let ref_blocks: Vec<StoredBlock> = move_ev
        .blocks
        .iter()
        .map(|b| convert_kv_block(b, XXH3_SEED))
        .collect();
    reference
        .chain
        .apply_stored(w_ref, &ref_blocks, None, &mut wb_ref.blocks)
        .unwrap();

    assert_eq!(recorded.stored_calls.get(), 1);
    assert_eq!(recorded.max_stored.get(), LEN);
    assert!(wb.scratch_stored.capacity() <= SCRATCH_CAP);
    assert!(wb.scratch_indexed.capacity() <= SCRATCH_CAP);
    assert_eq!(wb.blocks.len(), LEN);
    assert_eq!(recorded.inner.current_size(), LEN);
    let query = vec![compute_content_hash(&tokens); LEN];
    assert_eq!(overlap(&recorded.inner, w1, &query), LEN as u32);
    assert_eq!(
        recorded.inner.chain.debug_blocks(),
        reference.chain.debug_blocks()
    );
}

#[test]
fn large_identical_store_matches_full_run_in_one_call_without_partial_alloc() {
    const LEN: usize = SCRATCH_CAP + 1;
    let recorded = RecordingIndex::new();
    let w1 = recorded.inner.intern_worker("http://w1:8000").unwrap();
    let w2 = recorded.inner.intern_worker("http://w2:8000").unwrap();
    let mut wb1 = WorkerIndexState::default();
    let mut wb2 = WorkerIndexState::default();

    let run = KvBlocksStored {
        blocks: (1..=LEN as i64)
            .map(|i| block(i, &[i as u32, 17, 19, 23]))
            .collect(),
        parent_block_hash: None,
        ..Default::default()
    };
    apply_stored(&run, w1, &recorded, &mut wb1);

    let before = recorded.inner.chain.stats();
    recorded.stored_calls.set(0);
    recorded.max_stored.set(0);
    apply_stored(&run, w2, &recorded, &mut wb2);
    let after = recorded.inner.chain.stats();

    assert_eq!(recorded.stored_calls.get(), 1);
    assert_eq!(recorded.max_stored.get(), LEN);
    assert_eq!(after.arena_bytes, before.arena_bytes);
    assert_eq!(after.arena_free_bytes, before.arena_free_bytes);
    assert_eq!(wb2.blocks.len(), LEN);
    assert_eq!(wb2.counters.cap_refused_stores, 0);
    let query: Vec<ContentHash> = (1..=LEN as u32)
        .map(|i| compute_content_hash(&[i, 17, 19, 23]))
        .collect();
    assert_eq!(overlap(&recorded.inner, w2, &query), LEN as u32);
    assert!(wb2.scratch_stored.capacity() <= SCRATCH_CAP);
    assert!(wb2.scratch_indexed.capacity() <= SCRATCH_CAP);
}

#[test]
fn large_removal_preserves_exact_incoming_order_and_bounds_scratch() {
    let recorded = RecordingIndex::new();
    let w1 = recorded.inner.intern_worker("http://w1:8000").unwrap();
    let mut wb = WorkerIndexState::default();

    apply_stored(
        &KvBlocksStored {
            blocks: vec![block(3, &[3, 1, 2, 4]), block(6, &[6, 1, 2, 4])],
            parent_block_hash: None,
            ..Default::default()
        },
        w1,
        &recorded,
        &mut wb,
    );
    let mut incoming = vec![6i64; SCRATCH_CAP];
    incoming.push(3);
    apply_removed(
        &KvBlocksRemoved {
            block_hashes: incoming.clone(),
            ..Default::default()
        },
        w1,
        &recorded,
        &mut wb,
    );
    let expected: Vec<SequenceHash> = incoming.iter().map(|&h| SequenceHash::from(h)).collect();
    assert_eq!(recorded.removed_calls.get(), 1);
    assert_eq!(*recorded.last_removed.borrow(), expected);
    assert_eq!(wb.scratch_hashes.capacity(), SCRATCH_CAP);
    assert!(wb.scratch_hashes.is_empty());
    assert_eq!(wb.blocks.len(), 0);
    assert_eq!(recorded.inner.current_size(), 0);

    const COUNT: usize = SCRATCH_CAP + 5;
    apply_stored(
        &KvBlocksStored {
            blocks: (1..=COUNT as i64)
                .map(|i| block(i, &[i as u32, 31, 37, 41]))
                .collect(),
            parent_block_hash: None,
            ..Default::default()
        },
        w1,
        &recorded,
        &mut wb,
    );
    apply_stored(
        &KvBlocksStored {
            blocks: (1..=COUNT as i64)
                .filter(|i| i % 2 == 0)
                .map(|i| block(i, &[i as u32, 31, 37, 41]))
                .collect(),
            parent_block_hash: None,
            tier: Some(KvCacheTier::Host as i32),
            ..Default::default()
        },
        w1,
        &recorded,
        &mut wb,
    );
    recorded.removed_calls.set(0);
    let descending: Vec<i64> = (1..=COUNT as i64).rev().collect();
    apply_removed(
        &KvBlocksRemoved {
            block_hashes: descending.clone(),
            ..Default::default()
        },
        w1,
        &recorded,
        &mut wb,
    );
    let expected_odd: Vec<SequenceHash> = descending
        .into_iter()
        .filter(|h| h % 2 != 0)
        .map(SequenceHash::from)
        .collect();
    assert_eq!(recorded.removed_calls.get(), 1);
    assert_eq!(*recorded.last_removed.borrow(), expected_odd);
    assert!(wb.scratch_hashes.capacity() <= SCRATCH_CAP);
    assert!(wb.scratch_hashes.is_empty());
    assert_eq!(wb.blocks.len(), COUNT / 2);
}

#[test]
fn large_removal_forwards_released_hashes_to_group_view_when_map_is_empty() {
    const A: i64 = 10;
    const B: i64 = 11;
    const C: i64 = 12;
    const D: i64 = 13;

    let recorded = RecordingIndex::new();
    let w1 = recorded.inner.intern_worker("http://w1:8000").unwrap();
    let mut wb = WorkerIndexState::default();

    let main_ab = KvBlocksStored {
        blocks: vec![block(A, &[1, 2, 3, 4]), block(B, &[5, 6, 7, 8])],
        parent_block_hash: None,
        kv_cache_spec_kind: Some("full_attention".to_string()),
        group_idx: Some(0),
        ..Default::default()
    };
    apply_events(
        &[
            store_event(main_ab),
            group_store(1, Some("sliding_window"), Some(16), &[B]),
        ],
        w1,
        &recorded,
        &mut wb,
    );
    apply_events(
        &[
            remove_event(KvBlocksRemoved {
                block_hashes: vec![B],
                group_idx: Some(1),
                ..Default::default()
            }),
            removal_in(0, B),
        ],
        w1,
        &recorded,
        &mut wb,
    );
    recorded.inner.apply_cleared(w1, &mut wb.blocks);
    let view = recorded.inner.groups().get(w1).expect("view");
    assert_eq!(wb.blocks.len(), 0);
    assert_eq!(view.named_blocks(), 1);
    assert_eq!(view.retained_blocks(), 0);
    assert_eq!(view.pending_blocks(), 0);

    recorded.removed_calls.set(0);
    let mut over_cap_hashes: Vec<i64> = (50_000..50_000 + SCRATCH_CAP as i64).collect();
    over_cap_hashes.push(A);
    apply_events(
        &[remove_event(KvBlocksRemoved {
            block_hashes: over_cap_hashes,
            group_idx: Some(0),
            ..Default::default()
        })],
        w1,
        &recorded,
        &mut wb,
    );
    assert_eq!(recorded.removed_calls.get(), 0);
    assert_eq!(wb.scratch_hashes.capacity(), SCRATCH_CAP);
    assert!(wb.scratch_hashes.is_empty());
    assert_eq!(view.named_blocks(), 0);

    apply_events(
        &[group_store(1, Some("sliding_window"), Some(16), &[A])],
        w1,
        &recorded,
        &mut wb,
    );
    assert_eq!(view.pending_blocks(), 1);
    assert_eq!(view.retained_blocks(), 0);

    let mut main_c = stored_event(C, &[9, 10, 11, 12]);
    main_c.kv_cache_spec_kind = Some("full_attention".to_string());
    main_c.group_idx = Some(0);
    apply_events(&[store_event(main_c)], w1, &recorded, &mut wb);
    recorded.inner.apply_cleared(w1, &mut wb.blocks);
    assert_eq!(wb.blocks.len(), 0);
    assert_eq!(view.named_blocks(), 1);
    recorded.removed_calls.set(0);
    apply_events(&[removal_in(0, C)], w1, &recorded, &mut wb);
    assert_eq!(recorded.removed_calls.get(), 0);
    assert_eq!(view.named_blocks(), 0);
    apply_events(
        &[group_store(1, Some("sliding_window"), Some(16), &[C])],
        w1,
        &recorded,
        &mut wb,
    );
    assert_eq!(view.pending_blocks(), 2);
    assert_eq!(view.retained_blocks(), 0);

    let mut main_d_dev = stored_event(D, &[13, 14, 15, 16]);
    main_d_dev.kv_cache_spec_kind = Some("full_attention".to_string());
    main_d_dev.group_idx = Some(0);
    let mut main_d_host = main_d_dev.clone();
    main_d_host.tier = Some(KvCacheTier::Host as i32);
    apply_events(
        &[store_event(main_d_dev), store_event(main_d_host)],
        w1,
        &recorded,
        &mut wb,
    );
    assert_eq!(
        wb.copies.get(&SequenceHash::from(D)).copied(),
        Some(Copies { device: 1, host: 1 })
    );
    assert_eq!(view.named_blocks(), 1);

    recorded.removed_calls.set(0);
    let mut over_cap_d: Vec<i64> = (60_000..60_000 + SCRATCH_CAP as i64).collect();
    over_cap_d.push(D);
    apply_events(
        &[remove_event(KvBlocksRemoved {
            block_hashes: over_cap_d.clone(),
            group_idx: Some(0),
            ..Default::default()
        })],
        w1,
        &recorded,
        &mut wb,
    );
    assert_eq!(recorded.removed_calls.get(), 1);
    assert_eq!(recorded.last_removed.borrow().len(), SCRATCH_CAP);
    assert!(!recorded
        .last_removed
        .borrow()
        .contains(&SequenceHash::from(D)));
    assert_eq!(wb.scratch_hashes.capacity(), SCRATCH_CAP);
    assert!(wb.scratch_hashes.is_empty());
    assert!(wb.blocks.contains_key(SequenceHash::from(D)));
    assert_eq!(view.named_blocks(), 1);

    recorded.removed_calls.set(0);
    apply_events(&[removal_in(0, D)], w1, &recorded, &mut wb);
    assert_eq!(recorded.removed_calls.get(), 0);
    assert!(wb.blocks.contains_key(SequenceHash::from(D)));
    assert_eq!(view.named_blocks(), 1);

    apply_events(
        &[group_store(1, Some("sliding_window"), Some(16), &[D])],
        w1,
        &recorded,
        &mut wb,
    );
    assert_eq!(view.retained_blocks(), 1);
    assert_eq!(view.pending_blocks(), 2);
    apply_events(
        &[remove_event(KvBlocksRemoved {
            block_hashes: vec![D],
            group_idx: Some(1),
            ..Default::default()
        })],
        w1,
        &recorded,
        &mut wb,
    );
    assert_eq!(view.retained_blocks(), 0);
    assert_eq!(view.named_blocks(), 1);

    recorded.removed_calls.set(0);
    recorded.max_removed.set(0);
    apply_events(
        &[remove_event(KvBlocksRemoved {
            block_hashes: over_cap_d,
            tier: Some(KvCacheTier::Host as i32),
            group_idx: Some(0),
            ..Default::default()
        })],
        w1,
        &recorded,
        &mut wb,
    );
    assert_eq!(recorded.removed_calls.get(), 1);
    assert_eq!(recorded.max_removed.get(), 1);
    assert_eq!(wb.blocks.len(), 0);
    assert!(wb.copies.is_empty());
    assert_eq!(view.named_blocks(), 0);
    apply_events(
        &[group_store(1, Some("sliding_window"), Some(16), &[D])],
        w1,
        &recorded,
        &mut wb,
    );
    assert_eq!(view.pending_blocks(), 3);
    assert_eq!(view.retained_blocks(), 0);
}

#[cfg(not(miri))]
#[test]
fn concurrent_cap_never_sees_partial_large_state_group_store_or_removal() {
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

    struct DoneGuard<'a>(&'a AtomicBool);
    impl Drop for DoneGuard<'_> {
        fn drop(&mut self) {
            self.0.store(true, Ordering::Release);
        }
    }

    const LEN: usize = 2 * SCRATCH_CAP;
    const WINDOW_TAIL: usize = 4;
    const ROUNDS: u32 = 12;

    let index = KvIndex::chain();
    let w1 = index.intern_worker("http://w1:8000").unwrap();
    let mut wb = WorkerIndexState::default();

    let mut root = stored_event(1, &[1, 2, 3, 4]);
    root.kv_cache_spec_kind = Some("full_attention".to_string());
    root.group_idx = Some(0);
    let chain_ev = KvBlocksStored {
        blocks: (2..=LEN as i64)
            .map(|i| block(i, &[i as u32, 2, 3, 4]))
            .collect(),
        parent_block_hash: Some(1),
        kv_cache_spec_kind: Some("full_attention".to_string()),
        group_idx: Some(0),
        ..Default::default()
    };
    let tail_hashes: Vec<i64> = ((LEN - WINDOW_TAIL + 1) as i64..=LEN as i64).collect();
    apply_events(
        &[
            store_event(root),
            store_event(chain_ev),
            group_store(1, Some("sliding_window"), Some(16), &tail_hashes),
        ],
        w1,
        &index,
        &mut wb,
    );

    let view = index.groups().get(w1).expect("group view");
    let contents: Vec<ContentHash> = (1..=LEN as u32)
        .map(|i| compute_content_hash(&[i, 2, 3, 4]))
        .collect();
    let prefixes = request_prefix_hashes(&contents);
    assert_eq!(view.cap(&prefixes, LEN as u32, 4).depth, LEN as u32);

    let all_hashes: Vec<i64> = (1..=LEN as i64).collect();
    let mamba_stores: Vec<KvCacheEvent> = (2..2 + ROUNDS)
        .map(|group| group_store(group, Some("mamba"), None, &all_hashes))
        .collect();

    let scratch_cap_before = wb.scratch_hashes.capacity();
    let scratch_ptr_before = wb.scratch_hashes.as_ptr();
    assert_eq!(scratch_cap_before, WINDOW_TAIL);

    let reads = AtomicU64::new(0);
    let done = AtomicBool::new(false);
    let min_depth = std::thread::scope(|scope| {
        let guard = DoneGuard(&done);
        let readers: Vec<_> = (0..4)
            .map(|_| {
                scope.spawn(|| {
                    let mut min_depth = u32::MAX;
                    loop {
                        min_depth = min_depth.min(view.cap(&prefixes, LEN as u32, 4).depth);
                        reads.fetch_add(1, Ordering::Release);
                        if done.load(Ordering::Acquire) {
                            break;
                        }
                    }
                    min_depth
                })
            })
            .collect();
        while reads.load(Ordering::Acquire) < 4 {
            std::thread::yield_now();
        }
        for ev in &mamba_stores {
            apply_event(ev, w1, &index, &mut wb);
        }
        drop(guard);
        readers
            .into_iter()
            .map(|h| h.join().expect("reader thread"))
            .min()
            .unwrap()
    });

    assert!(reads.load(Ordering::Acquire) > 0);
    assert_eq!(min_depth, LEN as u32);
    assert_eq!(view.retained_blocks(), LEN);
    assert_eq!(wb.scratch_hashes.capacity(), scratch_cap_before);
    assert_eq!(wb.scratch_hashes.as_ptr(), scratch_ptr_before);
    assert!(wb.scratch_hashes.is_empty());
    assert_eq!(view.cap(&prefixes, LEN as u32, 4).depth, LEN as u32);

    let tail_first_remove = remove_event(KvBlocksRemoved {
        block_hashes: (1..=LEN as i64).rev().collect(),
        group_idx: Some(2),
        ..Default::default()
    });
    let restore_group_2 = group_store(2, Some("mamba"), None, &all_hashes);
    let remove_reads = AtomicU64::new(0);
    let remove_done = AtomicBool::new(false);
    let unexpected_depth = std::thread::scope(|scope| {
        let guard = DoneGuard(&remove_done);
        let readers: Vec<_> = (0..4)
            .map(|_| {
                scope.spawn(|| {
                    let mut unexpected = None;
                    loop {
                        let depth = view.cap(&prefixes, LEN as u32, 4).depth;
                        if depth != LEN as u32 && depth != 0 {
                            unexpected = Some(depth);
                        }
                        remove_reads.fetch_add(1, Ordering::Release);
                        if remove_done.load(Ordering::Acquire) {
                            break;
                        }
                    }
                    unexpected
                })
            })
            .collect();
        while remove_reads.load(Ordering::Acquire) < 4 {
            std::thread::yield_now();
        }
        for _ in 0..ROUNDS {
            apply_event(&tail_first_remove, w1, &index, &mut wb);
            apply_event(&restore_group_2, w1, &index, &mut wb);
        }
        drop(guard);
        readers
            .into_iter()
            .find_map(|h| h.join().expect("reader thread"))
    });

    assert!(remove_reads.load(Ordering::Acquire) > 0);
    assert_eq!(unexpected_depth, None);
    assert_eq!(view.cap(&prefixes, LEN as u32, 4).depth, LEN as u32);

    apply_event(&tail_first_remove, w1, &index, &mut wb);
    assert_eq!(view.cap(&prefixes, LEN as u32, 4).depth, 0);
    assert_eq!(wb.scratch_hashes.capacity(), scratch_cap_before);
    assert_eq!(wb.scratch_hashes.as_ptr(), scratch_ptr_before);
    assert!(wb.scratch_hashes.is_empty());
}
