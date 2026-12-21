use kv_index::{
    compute_content_hash, compute_request_content_hashes, salt::namespaced_request_content_hashes,
    ChainBlockMap, ChainIndex, ContentHash, GroupViews, OverlapScores, WorkerIdExhausted,
    XXH3_SEED,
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
fn a_store_with_an_unknown_parent_starts_a_new_chain() {
    let indexer = KvIndex::chain();
    let w1 = indexer.intern_worker("http://new-worker:8000").unwrap();
    let mut wb = WorkerIndexState::default();

    let stored = KvBlocksStored {
        blocks: vec![block(1, &[10, 20, 30, 40])],
        parent_block_hash: Some(999),
        ..Default::default()
    };
    apply_stored(&stored, w1, &indexer, &mut wb);
    assert_eq!(indexer.current_size(), 1);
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

/// A store the index declines at a cap counts copies for the blocks the
/// index took alone: the blocks it left out stand in no index and open no
/// entry, under a parent the worker holds and on the retry from the root.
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

    let mut orphan = child(CHILDREN + 1);
    orphan.blocks.insert(0, block(1, &TOKENS));
    orphan.parent_block_hash = Some(-1);
    orphan.tier = Some(KvCacheTier::Host as i32);
    apply_stored(&orphan, w1, &indexer, &mut wb);
    assert_eq!(wb.counters.cap_refused_blocks, 2);
    assert_eq!(wb.copies.len(), 1);
    assert_eq!(
        wb.copies[&SequenceHash::from(1i64)],
        Copies { device: 1, host: 1 }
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
        parent_block_hash: Some(child_hash(CHILDREN)),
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
    };
    let live_batch = KvEventBatch {
        sequence_number: 2,
        timestamp: STAMPED_AT,
        events: vec![store_event(stored_event(2, &[5, 6, 7, 8]))],
        dp_rank: Some(0),
        snapshot: None,
        load: None,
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

fn fs(h: &[i64], c: &[u64], sz: u32) -> KvBlocksStored {
    let mut s = KvBlocksStored::default();
    (s.block_hashes, s.content_hashes, s.block_size) = (h.to_vec(), c.to_vec(), sz);
    s
}
fn fg(h: &[i64], c: &[u64], sz: u32, g: u32, k: Option<&str>) -> KvBlocksStored {
    let mut s = fs(h, c, sz);
    (s.tier, s.group_idx) = (Some(KvCacheTier::Device as i32), Some(g));
    s.kv_cache_spec_kind = k.map(str::to_string);
    s
}
fn fge(h: &[i64], c: &[u64], sz: u32, g: u32, k: Option<&str>) -> KvCacheEvent {
    store_event(fg(h, c, sz, g, k))
}
fn ch(t: &[u32]) -> u64 {
    content_hash_with_seed(t, XXH3_SEED).0
}
fn blk(h: i64, t: &[u32], sz: i32) -> KvBlock {
    let mut b = KvBlock::default();
    (b.block_hash, b.token_ids, b.block_size) = (h, t.to_vec(), sz);
    b
}
fn with_blk(mut s: KvBlocksStored, h: i64, t: &[u32], sz: i32) -> KvBlocksStored {
    s.blocks.push(blk(h, t, sz));
    s
}
fn clr(owner: Option<&str>) -> KvCacheEvent {
    let ownership = owner.map(str::to_string);
    let data = Some(kv_cache_event::Data::Cleared(KvCacheCleared { ownership }));
    KvCacheEvent { event_id: 0, data }
}
struct W(KvIndex, u32, WorkerIndexState<ChainBlockMap>);
fn mk_w() -> W {
    let i = KvIndex::chain();
    let w = i.intern_worker("http://w1:8000").unwrap();
    W(i, w, WorkerIndexState::default())
}
fn ev(h: &mut W, e: &KvCacheEvent) {
    apply_event(e, h.1, &h.0, &mut h.2);
}
fn evs(h: &mut W, e: &[KvCacheEvent]) {
    apply_events(e, h.1, &h.0, &mut h.2);
}
fn run(h: &mut W, one: bool, e: &KvCacheEvent) {
    if one {
        ev(h, e);
    } else {
        evs(h, std::slice::from_ref(e));
    }
}
fn st(h: &mut W, s: &KvBlocksStored) {
    apply_stored(s, h.1, &h.0, &mut h.2);
}
fn batch(h: &mut W, seq: u64, s: Vec<KvBlocksStored>) -> AppliedBatchStats {
    let mut b = KvEventBatch::default();
    (b.sequence_number, b.events) = (seq, s.into_iter().map(store_event).collect());
    apply_batch_measured(&b, "http://w1:8000", h.1, &h.0, &mut h.2)
}
fn ok(h: &W, q: &[ContentHash]) -> bool {
    routable(&h.0, h.1, q)
}
fn ret(h: &W) -> usize {
    h.0.groups().get(h.1).expect("view").retained_blocks()
}

#[test]
fn flat_prehashed_stores_match_legacy_content_hashes_and_chain_scores() {
    use prost::Message;

    let (mut l, mut f) = (mk_w(), mk_w());
    for (lora, salt, base) in [
        (None, None, 100),
        (Some("lora-a"), None, 200),
        (None, Some("salt-b"), 300),
        (Some("lora-a"), Some("salt-b"), 400),
    ] {
        let b0: Vec<u32> = (0..16).map(|i| base as u32 * 10 + i).collect();
        let b1: Vec<u32> = (16..32).map(|i| base as u32 * 10 + i).collect();
        let sd = namespace_seed(lora, salt);
        let h0 = content_hash_with_seed(&b0, sd).0;
        let h1 = content_hash_with_seed(&b1, sd).0;
        let mut leg = fg(&[], &[], 0, 0, Some("full_attention"));
        leg.blocks = vec![blk(base, &b0, 16), blk(base + 1, &b1, 16)];
        let mut flat = fg(&[base, base + 1], &[h0, h1], 16, 0, Some("full_attention"));
        for s in [&mut leg, &mut flat] {
            s.lora_name = lora.map(str::to_string);
            s.cache_salt = salt.map(str::to_string);
        }
        assert!(tokenful(&leg) && tokenful(&flat) && store_width(&flat) == Some(16));
        let mut fb = KvEventBatch::default();
        (fb.sequence_number, fb.events) = (base as u64, vec![store_event(flat)]);
        let fb = KvEventBatch::decode(fb.encode_to_vec().as_slice()).unwrap();
        let ls = batch(&mut l, base as u64, vec![leg]);
        let fst = apply_batch_measured(&fb, "http://w1:8000", f.1, &f.0, &mut f.2);
        assert!(ls.stored_blocks == 2 && fst.stored_blocks == 2);
        let p: Vec<u32> = b0.into_iter().chain(b1).collect();
        let q = namespaced_request_content_hashes(&p, 16, lora, salt);
        assert!(l.0.find_matches(&q, false).scores.get(&l.1) == Some(&2));
        assert!(f.0.find_matches(&q, false).scores.get(&f.1) == Some(&2));
    }
    let dev = Some(KvCacheTier::Device as i32);
    let mut sub_l = with_blk(fs(&[], &[], 0), 999, &[1; 8], 8);
    let mut sub_f = fs(&[999], &[ch(&[1; 8])], 8);
    (sub_l.tier, sub_f.tier) = (dev, dev);
    ev(&mut l, &store_event(sub_l));
    ev(&mut f, &store_event(sub_f));
    let mut gl = with_blk(fg(&[], &[], 0, 1, Some("sliding_window")), 100, &[], 16);
    let mut gf = fg(&[100], &[], 16, 1, Some("sliding_window"));
    gl.kv_cache_spec_sliding_window = Some(64);
    gf.kv_cache_spec_sliding_window = Some(64);
    assert!(!tokenful(&gf) && store_width(&gf) == Some(16));
    ev(&mut l, &store_event(gl));
    ev(&mut f, &store_event(gf));
    assert!(l.0.current_size() == f.0.current_size() && l.2.counters == f.2.counters);
    assert!(l.2.block_of_record() == Some(16) && f.2.block_of_record() == Some(16));
}

#[test]
fn flat_prehashed_malformed_and_empty_stores_are_rejected_safely() {
    let mut h = mk_w();
    let bads = [
        fs(&[1, 2], &[11], 32),
        fs(&[1], &[11, 22], 32),
        fs(&[], &[11], 32),
    ];
    for bad in bads {
        assert!(!tokenful(&bad) && store_width(&bad).is_none());
        assert!(stored_tier(&bad).is_none() && stored_len(&bad) == 0);
        st(&mut h, &bad);
    }
    let tl = fs(&[1, 2], &[], 32);
    assert!(!tokenful(&tl) && store_width(&tl) == Some(32));
    st(&mut h, &tl);
    let c = h.2.counters;
    assert!(h.0.current_size() == 0 && h.2.block_of_record().is_none());
    assert!(c.mismatched_hash_stores == 3 && c.tokenless_stores == 1);
    for e in [KvBlocksStored::default(), fs(&[], &[], 32)] {
        assert!(!tokenful(&e) && store_width(&e).is_none());
        st(&mut h, &e);
    }
    assert!(h.0.current_size() == 0 && h.2.counters.sub_block_stores == 0);
    assert!(h.2.block_of_record().is_none());
    let z = fs(&[50], &[ch(&[1, 2, 3, 4])], 0);
    assert!(tokenful(&z) && store_width(&z).is_none());
    st(&mut h, &z);
    assert!(h.0.current_size() == 1 && h.2.block_of_record().is_none());
    for bad_w in [i32::MAX as u32 + 1, u32::MAX] {
        let ov = fs(&[51], &[ch(&[5, 6, 7, 8])], bad_w);
        assert!(store_width(&ov).is_none());
        st(&mut h, &ov);
        assert!(h.2.block_of_record().is_none());
    }
    let rec = fs(&[52], &[ch(&[9, 10, 11, 12])], 64);
    assert!(h.0.current_size() == 2 && store_width(&rec) == Some(64));
    st(&mut h, &rec);
    let en = fs(&[], &[], 8);
    assert!(store_width(&en).is_none());
    st(&mut h, &en);
    assert!(h.2.counters.sub_block_stores == 0 && h.2.block_of_record() == Some(64));
    let leg = with_blk(fs(&[], &[], 0), 53, &[], 8);
    let before = h.2.counters.tokenless_stores;
    st(&mut h, &leg);
    assert!(h.2.counters.tokenless_stores == before + 1 && h.2.counters.sub_block_stores == 0);
}

#[test]
fn mixed_blocks_and_flat_fields_are_rejected_uniformly() {
    let mut h = mk_w();
    let m1 = with_blk(fs(&[2], &[], 0), 1, &[1, 2, 3, 4], 16);
    let m2 = with_blk(fs(&[], &[99], 0), 3, &[5, 6, 7, 8], 16);
    let t3 = [9, 10, 11, 12];
    let g3 = fg(&[4], &[ch(&t3)], 0, 1, Some("sliding_window"));
    let mut m3 = with_blk(g3, 4, &t3, 16);
    m3.kv_cache_spec_sliding_window = Some(64);
    let m4 = with_blk(fs(&[], &[], 16), 5, &[13, 14, 15, 16], 64);
    for mut m in [m1, m2, m3, m4] {
        m.tier = Some(KvCacheTier::Device as i32);
        assert!(!tokenful(&m) && stored_tier(&m).is_none());
        assert!(store_width(&m).is_none() && stored_len(&m) == 0);
        assert!(batch(&mut h, 1, vec![m.clone()]).stored_blocks == 0);
        st(&mut h, &m);
        apply_group_stored(&m, 1 << 1, h.1, &h.0, &mut h.2);
    }
    let exp = WorkerIndexCounters {
        mixed_encoding_stores: 12,
        ..Default::default()
    };
    assert!(h.0.current_size() == 0 && h.2.block_of_record().is_none() && h.2.counters == exp);
    assert!(h.2.groups.is_none() && !h.2.shown.main_shown && h.2.shown.non_main_groups.is_empty());
    assert!(h.2.shown.main_signal_groups.is_empty() && h.2.shown.rejected == vec![1]);
    batch(&mut h, 2, vec![fs(&[6], &[ch(&[1; 16])], 16)]);
    assert!(h.0.current_size() == 1 && h.2.block_of_record() == Some(16));
    assert!(h.2.counters.sub_block_stores == 0);
}

#[test]
fn malformed_or_tokenless_flat_store_does_not_clear_window_only_prefix_index() {
    let mut h = mk_w();
    let win = |id, p, t: &[u32]| {
        let mut s = fg(&[id], &[ch(t)], 4, 0, Some("sliding_window"));
        s.kv_cache_spec_sliding_window = Some(64);
        s.parent_block_hash = p;
        s
    };
    assert!(batch(&mut h, 1, vec![win(1, None, &TOKENS)]).stored_blocks == 1);
    let mut bad_g = fg(&[20, 21], &[88], 4, 1, Some("sliding_window"));
    bad_g.kv_cache_spec_sliding_window = Some(64);
    let r = batch(&mut h, 2, vec![fs(&[10, 11], &[99], 4), bad_g.clone()]);
    assert!(r.stored_blocks == 0 && h.0.current_size() == 1);
    apply_group_stored(&bad_g, 1 << 1, h.1, &h.0, &mut h.2);
    let main_tl = fg(&[11], &[], 4, 1, Some("full_attention"));
    let mut leg_tl = fs(&[], &[], 0);
    leg_tl.blocks = vec![blk(12, &[], 4)];
    let tl = vec![
        fs(&[10], &[], 4),
        main_tl.clone(),
        leg_tl,
        Default::default(),
    ];
    batch(&mut h, 3, tl);
    ev(&mut h, &store_event(main_tl));
    let c = h.2.counters;
    assert!(h.0.current_size() == 1 && c.main_signal_dropped == 0);
    assert!(c.mismatched_hash_stores == 3 && c.tokenless_stores == 4);
    assert!(!h.2.shown.main_shown && h.2.shown.non_main_groups.is_empty());
    assert!(h.2.shown.rejected == vec![1] && h.2.groups.is_none());
    evs(&mut h, &[removal_in(1, 1)]);
    assert!(h.0.current_size() == 1 && h.2.counters.group_removals == 1 && h.2.groups.is_none());
    batch(&mut h, 4, vec![win(2, Some(1), &SECOND)]);
    let c = h.2.counters;
    assert!(h.0.current_size() == 2 && c.window_only_stores == 2 && c.group_stores == 0);
    let q = compute_request_content_hashes(&[10, 20, 30, 40, 50, 60, 70, 80], 4);
    assert!(h.0.find_matches(&q, false).scores.get(&h.1) == Some(&2));
    batch(&mut h, 5, vec![fg(&[1, 2], &[], 8, 1, Some("mamba"))]);
    assert!(!h.2.shown.main_shown && h.2.shown.non_main_groups == vec![1]);
    assert!(h.2.shown.rejected.is_empty() && h.2.groups.is_some());
    assert!(h.0.current_size() == 2 && h.2.counters.group_stores == 1);
}

#[test]
fn malformed_non_main_store_guards_subsequent_removal_from_evicting_main() {
    let mut h = mk_w();
    let q = compute_request_content_hashes(&TOKENS, 4);
    let main0 = fg(&[1], &[ch(&TOKENS)], 4, 0, Some("full_attention"));
    batch(&mut h, 1, vec![main0.clone()]);
    assert!(ok(&h, &q));
    let bad_m = fg(&[1, 2], &[99], 64, 1, Some("mamba"));
    batch(&mut h, 2, vec![bad_m.clone()]);
    evs(&mut h, &[removal_in(1, 1)]);
    let c = h.2.counters;
    assert!(ok(&h, &q) && h.2.groups.is_none() && h.0.current_size() == 1);
    assert!(c.mismatched_hash_stores == 1 && c.group_stores == 0 && c.group_removals == 1);
    let mut mixed_m = fg(&[], &[], 16, 2, Some("mamba"));
    mixed_m.blocks = vec![blk(1, &TOKENS, 64)];
    ev(&mut h, &store_event(mixed_m));
    ev(&mut h, &removal_in(2, 1));
    let c = h.2.counters;
    assert!(ok(&h, &q) && h.2.groups.is_none() && h.0.current_size() == 1);
    assert!(c.mixed_encoding_stores == 1 && c.group_removals == 2);
    let g1 = fg(&[1], &[], 64, 1, None);
    batch(&mut h, 3, vec![g1.clone()]);
    assert!(!h.2.groups.as_ref().expect("late").is_complete());
    assert!(h.2.block_of_record() == Some(4) && h.2.counters.group_stores == 1);
    evs(&mut h, &[removal_in(0, 1)]);
    assert!(h.0.current_size() == 0 && !ok(&h, &q));
    let mut h2 = mk_w();
    let bw = fge(&[1, 2], &[99], 4, 0, Some("sliding_window"));
    let ws = window_only_store(0, 1, None, &TOKENS);
    evs(&mut h2, &[bw]);
    evs(&mut h2, &[ws, removal_in(0, 1)]);
    let c2 = h2.2.counters;
    assert!(h2.0.current_size() == 0 && c2.window_only_removals == 1 && c2.group_removals == 0);
    for kindless in [g1, fg(&[2], &[ch(&SECOND)], 64, 1, None)] {
        let mut hx = mk_w();
        batch(&mut hx, 1, vec![main0.clone()]);
        batch(&mut hx, 2, vec![kindless, bad_m.clone()]);
        let c = hx.2.counters;
        assert!(!hx.2.groups.as_ref().expect("view").is_complete());
        assert!(hx.0.current_size() == 1 && c.group_view_late == 1 && c.group_stores == 1);
    }
}

#[test]
fn flat_hybrid_group_placement_and_parent_chaining_work() {
    let mut h = mk_w();
    let mut grp = fg(&[1, 2], &[], 8, 1, Some("sliding_window"));
    grp.kv_cache_spec_sliding_window = Some(5);
    let m1 = fge(&[1], &[ch(&TOKENS)], 4, 0, Some("full_attention"));
    let mut m2 = fs(&[2], &[ch(&SECOND)], 4);
    m2.parent_block_hash = Some(1);
    evs(&mut h, &[store_event(grp), m1, store_event(m2)]);
    let v = h.0.groups().get(h.1).expect("view");
    let c = h.2.counters;
    assert!(h.0.current_size() == 2 && h.2.block_of_record() == Some(4));
    assert!(v.retained_blocks() == 2 && v.groups()[0].width == 8);
    assert!(c.group_stores == 1 && c.group_blocks == 2 && c.group_unplaced == 0);
    assert!(c.parentless_stores == 0);
    let q = compute_request_content_hashes(&[10, 20, 30, 40, 50, 60, 70, 80], 4);
    assert!(h.0.find_matches(&q, false).scores.get(&h.1) == Some(&2));
}

#[test]
fn cold_start_kindless_hash_only_group_store_protects_main_blocks() {
    let q = compute_request_content_hashes(&TOKENS, 4);
    let mut h1 = mk_w();
    batch(&mut h1, 1, vec![fg(&[1], &[ch(&TOKENS)], 4, 0, None)]);
    assert!(ok(&h1, &q) && h1.2.groups.is_none());
    let g1 = fg(&[1], &[], 64, 1, None);
    batch(&mut h1, 2, vec![g1.clone()]);
    let c = h1.2.counters;
    assert!(!h1.2.groups.as_ref().expect("view").is_complete() && c.tokenless_stores == 0);
    assert!(c.group_view_late == 1 && c.group_stores == 1);
    evs(&mut h1, &[removal_in(1, 1)]);
    assert!(ok(&h1, &q) && h1.2.counters.group_removals == 1);
    evs(&mut h1, &[removal_in(0, 1)]);
    assert!(!ok(&h1, &q) && h1.0.current_size() == 0);
    let mut h2 = mk_w();
    let seq = [
        fge(&[1], &[ch(&TOKENS)], 4, 0, Some("full_attention")),
        store_event(g1),
        removal_in(1, 1),
        group_store(2, None, None, &[1]),
        removal_in(2, 1),
        fge(&[9], &[], 64, 0, None),
    ];
    seq.iter().for_each(|e| ev(&mut h2, e));
    let c = h2.2.counters;
    assert!(ok(&h2, &q) && c.tokenless_stores == 1 && c.group_stores == 2 && c.group_removals == 2);
    ev(&mut h2, &removal_in(0, 1));
    assert!(!ok(&h2, &q) && h2.0.current_size() == 0);
}

#[test]
fn malformed_store_cannot_redirect_removals_of_live_main_group() {
    let q = compute_request_content_hashes(&TOKENS, 4);
    let main_k = fge(&[1], &[ch(&TOKENS)], 4, 0, None);
    let bad = fge(&[1, 2], &[99], 4, 0, Some("sliding_window"));
    for one in [false, true] {
        let mut h = mk_w();
        run(&mut h, one, &main_k);
        run(&mut h, one, &bad);
        assert!(ok(&h, &q) && h.2.shown.main_groups == vec![(0, false)]);
        assert!(h.2.shown.rejected.is_empty() && h.2.counters.mismatched_hash_stores == 1);
        run(&mut h, one, &removal_in(0, 1));
        assert!(!ok(&h, &q) && h.0.current_size() == 0 && h.2.counters.group_removals == 0);
    }
}

#[test]
fn rejected_window_store_recovers_on_valid_kindless_tokenful_store() {
    let q = compute_request_content_hashes(&TOKENS, 4);
    let bad = fge(&[1, 2], &[99], 4, 0, Some("sliding_window"));
    let rec = fge(&[1], &[ch(&TOKENS)], 4, 0, None);
    for one in [false, true] {
        let mut h = mk_w();
        run(&mut h, one, &bad);
        run(&mut h, one, &rec);
        let c = h.2.counters;
        assert!(ok(&h, &q) && h.2.groups.is_none() && h.2.shown.is_main_signal(0));
        assert!(h.2.shown.rejected.is_empty() && c.window_only_stores == 1);
        assert!(c.group_stores == 0);
        run(&mut h, one, &removal_in(0, 1));
        let c = h.2.counters;
        assert!(!ok(&h, &q) && h.0.current_size() == 0);
        assert!(c.window_only_removals == 1 && c.group_removals == 0);
    }
}

#[test]
fn inferred_main_group_expires_on_clear_while_confirmed_main_stays() {
    let q = compute_request_content_hashes(&TOKENS, 4);
    let g1_t = fge(&[1], &[ch(&TOKENS)], 4, 1, None);
    let g0_m = fge(&[1], &[ch(&TOKENS)], 4, 0, Some("full_attention"));
    let g1_h = fge(&[1], &[], 64, 1, None);
    for one in [false, true] {
        let mut h = mk_w();
        run(&mut h, one, &g1_t);
        assert!(h.2.shown.main_groups == vec![(1, false)]);
        run(&mut h, one, &clr(None));
        assert!(h.2.shown.main_groups.is_empty());
        [&g0_m, &g1_h, &removal_in(1, 1)]
            .iter()
            .for_each(|e| run(&mut h, one, e));
        let c = h.2.counters;
        assert!(
            ok(&h, &q) && h.0.current_size() == 1 && c.group_stores == 1 && c.group_removals == 1
        );
        run(&mut h, one, &removal_in(0, 1));
        assert!(!ok(&h, &q) && h.0.current_size() == 0);
    }
    let (mut h3, mut h4) = (mk_w(), mk_w());
    let r1 = removal_in(1, 1);
    evs(&mut h3, &[g1_t, clr(None), g0_m.clone(), g1_h, r1]);
    assert!(ok(&h3, &q) && h3.0.current_size() == 1);
    assert!(h3.2.groups.as_ref().expect("view").is_complete() && ret(&h3) == 0);
    let k0 = fge(&[2], &[ch(&SECOND)], 4, 0, None);
    let t0 = fge(&[9], &[], 64, 0, None);
    evs(&mut h4, &[g0_m.clone(), k0, clr(None), g0_m, t0]);
    assert!(h4.2.shown.main_groups == vec![(0, true)] && h4.2.counters.tokenless_stores == 1);
    evs(&mut h4, &[removal_in(0, 1)]);
    assert!(!ok(&h4, &q) && h4.2.counters.group_removals == 0);
}

#[test]
fn deferred_group_stores_preserve_removal_order_and_replay_before_clear() {
    let q = compute_request_content_hashes(&TOKENS, 4);
    let m0 = fge(&[1], &[ch(&TOKENS)], 4, 0, Some("full_attention"));
    let g1 = fge(&[1], &[], 64, 1, None);
    let (mut h1, mut h2) = (mk_w(), mk_w());
    evs(&mut h1, &[g1.clone(), removal_in(1, 1), m0.clone()]);
    let c = h1.2.counters;
    assert!(ok(&h1, &q) && h1.0.current_size() == 1 && ret(&h1) == 0);
    assert!(c.group_stores == 1 && c.group_removals == 1);
    let r1 = removal_in(1, 1);
    evs(&mut h2, &[g1.clone(), g1.clone(), r1.clone(), m0.clone()]);
    assert!(ret(&h2) == 1);
    evs(&mut h2, &[r1]);
    assert!(ret(&h2) == 0);
    let (mut h3, mut h4, mut h5) = (mk_w(), mk_w(), mk_w());
    let mut sw = fg(&[1], &[], 8, 1, Some("sliding_window"));
    sw.kv_cache_spec_sliding_window = Some(9);
    evs(&mut h3, &[store_event(sw), clr(None), m0.clone()]);
    let v3 = h3.0.groups().get(h3.1).expect("view");
    assert!(ok(&h3, &q) && ret(&h3) == 0 && v3.pending_blocks() == 0);
    assert!(h3.2.counters.group_stores == 1 && v3.groups()[0].width == 8);
    assert!(v3.groups()[0].kind == GroupKind::SlidingWindow { window: 9 });
    let cs = [ch(&TOKENS), ch(&SECOND), ch(&[9; 4]), ch(&[13; 4])];
    let mut rest = fg(&[2, 3, 4], &cs[1..], 4, 0, Some("full_attention"));
    rest.parent_block_hash = Some(1);
    evs(&mut h3, &[fge(&[2], &[], 0, 1, None), store_event(rest)]);
    let pfx = kv_index::request_prefix_hashes(&cs.map(ContentHash));
    let cap = v3.cap(&pfx, 4, 4);
    assert!(cap.depth == 2 && cap.by == Some(1));
    evs(&mut h4, &[g1, clr(Some("kvcr")), m0]);
    assert!(ok(&h4, &q) && ret(&h4) == 1 && h4.2.counters.foreign_owner == 1);
    evs(&mut h5, &[window_only_store(0, 1, None, &TOKENS)]);
    let g0_t = fge(&[2], &[], 4, 0, Some("sliding_window"));
    let w2 = window_only_store(0, 2, Some(1), &SECOND);
    evs(&mut h5, &[g0_t, removal_in(0, 2), w2]);
    let c5 = h5.2.counters;
    assert!(ret(&h5) == 0 && c5.group_removals == 1 && c5.window_only_removals == 1);
}
