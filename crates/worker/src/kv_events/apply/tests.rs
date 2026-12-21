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

fn flat_store(h: &[i64], c: &[u64], block_size: u32) -> KvBlocksStored {
    KvBlocksStored {
        block_hashes: h.to_vec(),
        content_hashes: c.to_vec(),
        block_size,
        ..Default::default()
    }
}

fn flat_grp(h: &[i64], c: &[u64], sz: u32, g: u32, kind: Option<&str>) -> KvBlocksStored {
    KvBlocksStored {
        block_hashes: h.to_vec(),
        content_hashes: c.to_vec(),
        block_size: sz,
        tier: Some(KvCacheTier::Device as i32),
        group_idx: Some(g),
        kv_cache_spec_kind: kind.map(str::to_string),
        ..Default::default()
    }
}

fn ch(tokens: &[u32]) -> u64 {
    content_hash_with_seed(tokens, XXH3_SEED).0
}

fn apply_stores(
    seq: u64,
    stores: Vec<KvBlocksStored>,
    w: u32,
    idx: &KvIndex,
    wb: &mut WorkerIndexState<ChainBlockMap>,
) -> AppliedBatchStats {
    let b = KvEventBatch {
        sequence_number: seq,
        events: stores.into_iter().map(store_event).collect(),
        ..Default::default()
    };
    apply_batch_measured(&b, "http://w1:8000", w, idx, wb)
}

fn kv_blk(block_hash: i64, token_ids: &[u32], block_size: i32) -> KvBlock {
    KvBlock {
        block_hash,
        token_ids: token_ids.to_vec(),
        block_size,
        ..Default::default()
    }
}

fn new_w(idx: &KvIndex, url: &str) -> (u32, WorkerIndexState<ChainBlockMap>) {
    (idx.intern_worker(url).unwrap(), WorkerIndexState::default())
}

fn run_ev(
    one: bool,
    ev: &KvCacheEvent,
    w: u32,
    idx: &KvIndex,
    wb: &mut WorkerIndexState<ChainBlockMap>,
) {
    if one {
        apply_event(ev, w, idx, wb);
    } else {
        apply_events(std::slice::from_ref(ev), w, idx, wb);
    }
}

#[test]
fn flat_prehashed_stores_match_legacy_content_hashes_and_chain_scores() {
    use prost::Message;

    let (lidx, fidx) = (KvIndex::chain(), KvIndex::chain());
    let lw = lidx.intern_worker("http://w1:8000").unwrap();
    let fw = fidx.intern_worker("http://w1:8000").unwrap();
    let (mut lwb, mut fwb) = (WorkerIndexState::default(), WorkerIndexState::default());
    let dev = Some(KvCacheTier::Device as i32);

    for (lora, salt, base) in [
        (None, None, 100),
        (Some("lora-a"), None, 200),
        (None, Some("salt-b"), 300),
        (Some("lora-a"), Some("salt-b"), 400),
    ] {
        let b0: Vec<u32> = (0..16).map(|i| base as u32 * 10 + i).collect();
        let b1: Vec<u32> = (16..32).map(|i| base as u32 * 10 + i).collect();
        let seed = namespace_seed(lora, salt);
        let h0 = content_hash_with_seed(&b0, seed).0;
        let h1 = content_hash_with_seed(&b1, seed).0;
        let mut legacy = flat_grp(&[], &[], 0, 0, Some("full_attention"));
        legacy.blocks = vec![kv_blk(base, &b0, 16), kv_blk(base + 1, &b1, 16)];
        legacy.lora_name = lora.map(str::to_string);
        legacy.cache_salt = salt.map(str::to_string);
        let mut flat = flat_grp(&[base, base + 1], &[h0, h1], 16, 0, Some("full_attention"));
        flat.lora_name = lora.map(str::to_string);
        flat.cache_salt = salt.map(str::to_string);
        assert!(tokenful(&legacy) && tokenful(&flat) && store_width(&flat) == Some(16));
        let fb = KvEventBatch {
            sequence_number: base as u64,
            events: vec![store_event(flat)],
            ..Default::default()
        };
        let fb = KvEventBatch::decode(fb.encode_to_vec().as_slice()).unwrap();
        let ls = apply_stores(base as u64, vec![legacy], lw, &lidx, &mut lwb);
        let fs = apply_batch_measured(&fb, "http://w1:8000", fw, &fidx, &mut fwb);
        assert_eq!((ls.stored_blocks, fs.stored_blocks), (2, 2));
        let prompt: Vec<u32> = b0.into_iter().chain(b1).collect();
        let q = namespaced_request_content_hashes(&prompt, 16, lora, salt);
        assert_eq!(lidx.find_matches(&q, false).scores.get(&lw), Some(&2));
        assert_eq!(fidx.find_matches(&q, false).scores.get(&fw), Some(&2));
    }

    let sub_l = KvBlocksStored {
        blocks: vec![kv_blk(999, &[1; 8], 8)],
        tier: dev,
        ..Default::default()
    };
    let mut sub_f = flat_store(&[999], &[ch(&[1; 8])], 8);
    sub_f.tier = dev;
    apply_event(&store_event(sub_l), lw, &lidx, &mut lwb);
    apply_event(&store_event(sub_f), fw, &fidx, &mut fwb);

    let mut grp_l = flat_grp(&[], &[], 0, 1, Some("sliding_window"));
    grp_l.blocks = vec![kv_blk(100, &[], 16)];
    grp_l.kv_cache_spec_sliding_window = Some(64);
    let mut grp_f = flat_grp(&[100], &[], 16, 1, Some("sliding_window"));
    grp_f.kv_cache_spec_sliding_window = Some(64);
    assert!(!tokenful(&grp_f) && store_width(&grp_f) == Some(16));
    apply_event(&store_event(grp_l), lw, &lidx, &mut lwb);
    apply_event(&store_event(grp_f), fw, &fidx, &mut fwb);

    assert_eq!(lidx.current_size(), fidx.current_size());
    assert_eq!(lwb.block_of_record(), Some(16));
    assert_eq!(fwb.block_of_record(), Some(16));
    assert_eq!(lwb.counters, fwb.counters);
}

#[test]
fn flat_prehashed_malformed_and_empty_stores_are_rejected_safely() {
    let idx = KvIndex::chain();
    let (w1, mut wb) = new_w(&idx, "http://w1:8000");

    for bad in [
        flat_store(&[1, 2], &[11], 32),
        flat_store(&[1], &[11, 22], 32),
        flat_store(&[], &[11], 32),
    ] {
        assert!(!tokenful(&bad) && store_width(&bad).is_none());
        assert_eq!((stored_tier(&bad), stored_len(&bad)), (None, 0));
        apply_stored(&bad, w1, &idx, &mut wb);
    }
    let tl = flat_store(&[1, 2], &[], 32);
    assert!(!tokenful(&tl) && store_width(&tl) == Some(32));
    apply_stored(&tl, w1, &idx, &mut wb);
    let c = wb.counters;
    assert_eq!((idx.current_size(), wb.block_of_record()), (0, None));
    assert_eq!((c.mismatched_hash_stores, c.tokenless_stores), (3, 1));

    for empty in [KvBlocksStored::default(), flat_store(&[], &[], 32)] {
        assert!(!tokenful(&empty) && store_width(&empty).is_none());
        apply_stored(&empty, w1, &idx, &mut wb);
    }
    assert_eq!((idx.current_size(), wb.counters.sub_block_stores), (0, 0));
    assert_eq!(wb.block_of_record(), None);

    let zero_w = flat_store(&[50], &[ch(&[1, 2, 3, 4])], 0);
    assert!(tokenful(&zero_w) && store_width(&zero_w).is_none());
    apply_stored(&zero_w, w1, &idx, &mut wb);
    assert_eq!((idx.current_size(), wb.block_of_record()), (1, None));

    for bad_w in [i32::MAX as u32 + 1, u32::MAX] {
        let ov = flat_store(&[51], &[ch(&[5, 6, 7, 8])], bad_w);
        assert_eq!(store_width(&ov), None);
        apply_stored(&ov, w1, &idx, &mut wb);
        assert_eq!(wb.block_of_record(), None);
    }
    let rec = flat_store(&[52], &[ch(&[9, 10, 11, 12])], 64);
    assert_eq!((idx.current_size(), store_width(&rec)), (2, Some(64)));
    apply_stored(&rec, w1, &idx, &mut wb);
    let en = flat_store(&[], &[], 8);
    assert_eq!(store_width(&en), None);
    apply_stored(&en, w1, &idx, &mut wb);
    assert_eq!(
        (wb.counters.sub_block_stores, wb.block_of_record()),
        (0, Some(64))
    );

    let leg_n = KvBlocksStored {
        blocks: vec![kv_blk(53, &[], 8)],
        ..Default::default()
    };
    let before = wb.counters.tokenless_stores;
    apply_stored(&leg_n, w1, &idx, &mut wb);
    let c = wb.counters;
    assert_eq!((c.tokenless_stores, c.sub_block_stores), (before + 1, 0));
}

#[test]
fn mixed_blocks_and_flat_fields_are_rejected_uniformly() {
    let idx = KvIndex::chain();
    let (w1, mut wb) = new_w(&idx, "http://w1:8000");
    let mut m1 = flat_store(&[2], &[], 32);
    m1.blocks = vec![kv_blk(1, &[1, 2, 3, 4], 16)];
    let mut m2 = flat_store(&[], &[99], 32);
    m2.blocks = vec![kv_blk(3, &[5, 6, 7, 8], 16)];
    let mut m3 = flat_grp(&[4], &[ch(&[9, 10, 11, 12])], 16, 1, Some("sliding_window"));
    m3.blocks = vec![kv_blk(4, &[9, 10, 11, 12], 16)];
    m3.kv_cache_spec_sliding_window = Some(64);
    let mut m4 = flat_store(&[], &[], 16);
    m4.blocks = vec![kv_blk(5, &[13, 14, 15, 16], 64)];
    for mut mixed in [m1, m2, m3, m4] {
        mixed.tier = Some(KvCacheTier::Device as i32);
        assert!(!tokenful(&mixed) && stored_tier(&mixed).is_none());
        assert_eq!((store_width(&mixed), stored_len(&mixed)), (None, 0));
        let st = apply_stores(1, vec![mixed.clone()], w1, &idx, &mut wb);
        assert_eq!(st.stored_blocks, 0);
        apply_stored(&mixed, w1, &idx, &mut wb);
        apply_group_stored(&mixed, 1 << 1, w1, &idx, &mut wb);
    }
    let exp = WorkerIndexCounters {
        mixed_encoding_stores: 12,
        ..Default::default()
    };
    assert_eq!((idx.current_size(), wb.block_of_record()), (0, None));
    assert!(wb.groups.is_none() && !wb.shown.main_shown && wb.shown.non_main_groups.is_empty());
    assert!(wb.shown.main_signal_groups.is_empty() && wb.shown.rejected_groups == vec![1]);
    assert_eq!(wb.counters, exp);
    let ok = flat_store(&[6], &[ch(&[1; 16])], 16);
    apply_stores(2, vec![ok], w1, &idx, &mut wb);
    assert_eq!((idx.current_size(), wb.block_of_record()), (1, Some(16)));
    assert_eq!(wb.counters.sub_block_stores, 0);
}

#[test]
fn malformed_or_tokenless_flat_store_does_not_clear_window_only_prefix_index() {
    let idx = KvIndex::chain();
    let (w1, mut wb) = new_w(&idx, "http://w1:8000");
    let win = |h, p, t: &[u32]| {
        let mut s = flat_grp(&[h], &[ch(t)], 4, 0, Some("sliding_window"));
        s.kv_cache_spec_sliding_window = Some(64);
        s.parent_block_hash = p;
        s
    };
    let s1 = apply_stores(1, vec![win(1, None, &TOKENS)], w1, &idx, &mut wb);
    assert_eq!(s1.stored_blocks, 1);

    let mut bad_g = flat_grp(&[20, 21], &[88], 4, 1, Some("sliding_window"));
    bad_g.kv_cache_spec_sliding_window = Some(64);
    let b = vec![flat_store(&[10, 11], &[99], 4), bad_g.clone()];
    let st = apply_stores(2, b, w1, &idx, &mut wb);
    assert_eq!((st.stored_blocks, idx.current_size()), (0, 1));
    apply_group_stored(&bad_g, 1 << 1, w1, &idx, &mut wb);

    let main_tl = flat_grp(&[11], &[], 4, 1, Some("full_attention"));
    let leg_tl = KvBlocksStored {
        blocks: vec![kv_blk(12, &[], 4)],
        ..Default::default()
    };
    let tl = vec![
        flat_store(&[10], &[], 4),
        main_tl.clone(),
        leg_tl,
        KvBlocksStored::default(),
    ];
    apply_stores(3, tl, w1, &idx, &mut wb);
    apply_event(&store_event(main_tl), w1, &idx, &mut wb);
    let c = wb.counters;
    assert_eq!((idx.current_size(), c.main_signal_dropped), (1, 0));
    assert_eq!((c.mismatched_hash_stores, c.tokenless_stores), (3, 4));
    assert!(!wb.shown.main_shown && wb.shown.non_main_groups.is_empty());
    assert!(wb.shown.rejected_groups == vec![1] && wb.groups.is_none());
    apply_events(&[removal_in(1, 1)], w1, &idx, &mut wb);
    assert_eq!((idx.current_size(), wb.counters.group_removals), (1, 1));
    assert!(wb.groups.is_none());

    apply_stores(4, vec![win(2, Some(1), &SECOND)], w1, &idx, &mut wb);
    let c = wb.counters;
    assert_eq!((idx.current_size(), c.window_only_stores), (2, 2));
    assert_eq!(c.group_stores, 0);
    let q = compute_request_content_hashes(&[10, 20, 30, 40, 50, 60, 70, 80], 4);
    assert_eq!(idx.find_matches(&q, false).scores.get(&w1), Some(&2));

    let g1 = flat_grp(&[1, 2], &[], 8, 1, Some("mamba"));
    apply_stores(5, vec![g1], w1, &idx, &mut wb);
    assert!(!wb.shown.main_shown && wb.shown.non_main_groups == vec![1]);
    assert!(wb.shown.rejected_groups.is_empty() && wb.groups.is_some());
    assert_eq!((idx.current_size(), wb.counters.group_stores), (2, 1));
}

#[test]
fn malformed_non_main_store_guards_subsequent_removal_from_evicting_main() {
    let idx = KvIndex::chain();
    let (w1, mut wb) = new_w(&idx, "http://w1:8000");
    let q = compute_request_content_hashes(&TOKENS, 4);

    let main0 = flat_grp(&[1], &[ch(&TOKENS)], 4, 0, Some("full_attention"));
    apply_stores(1, vec![main0.clone()], w1, &idx, &mut wb);
    assert!(routable(&idx, w1, &q));

    let bad_m = flat_grp(&[1, 2], &[99], 64, 1, Some("mamba"));
    apply_stores(2, vec![bad_m.clone()], w1, &idx, &mut wb);
    apply_events(&[removal_in(1, 1)], w1, &idx, &mut wb);
    let c = wb.counters;
    assert!(routable(&idx, w1, &q) && wb.groups.is_none());
    assert_eq!((idx.current_size(), c.mismatched_hash_stores), (1, 1));
    assert_eq!((c.group_stores, c.group_removals), (0, 1));

    let mut mixed_m = flat_grp(&[], &[], 16, 2, Some("mamba"));
    mixed_m.blocks = vec![kv_blk(1, &TOKENS, 64)];
    apply_event(&store_event(mixed_m), w1, &idx, &mut wb);
    apply_event(&removal_in(2, 1), w1, &idx, &mut wb);
    let c = wb.counters;
    assert!(routable(&idx, w1, &q) && wb.groups.is_none());
    assert_eq!((idx.current_size(), c.mixed_encoding_stores), (1, 1));
    assert_eq!(c.group_removals, 2);

    let g1 = flat_grp(&[1], &[], 64, 1, None);
    apply_stores(3, vec![g1.clone()], w1, &idx, &mut wb);
    assert!(!wb.groups.as_ref().expect("late group view").is_complete());
    assert_eq!(
        (wb.block_of_record(), wb.counters.group_stores),
        (Some(4), 1)
    );
    apply_events(&[removal_in(0, 1)], w1, &idx, &mut wb);
    assert!(idx.current_size() == 0 && !routable(&idx, w1, &q));

    let (w2, mut wb2) = new_w(&idx, "http://w2:8000");
    let bad_w = flat_grp(&[1, 2], &[99], 4, 0, Some("sliding_window"));
    apply_events(&[store_event(bad_w)], w2, &idx, &mut wb2);
    let evs = [window_only_store(0, 1, None, &TOKENS), removal_in(0, 1)];
    apply_events(&evs, w2, &idx, &mut wb2);
    let c2 = wb2.counters;
    assert_eq!((idx.current_size(), c2.window_only_removals), (0, 1));
    assert_eq!(c2.group_removals, 0);

    let g1_t = flat_grp(&[2], &[ch(&SECOND)], 64, 1, None);
    for (url, kindless) in [("http://w3:8000", g1), ("http://w4:8000", g1_t)] {
        let (w, mut wb) = new_w(&idx, url);
        apply_stores(1, vec![main0.clone()], w, &idx, &mut wb);
        apply_stores(2, vec![kindless, bad_m.clone()], w, &idx, &mut wb);
        let c = wb.counters;
        assert!(!wb.groups.as_ref().expect("view").is_complete());
        assert_eq!((c.group_view_late, c.group_stores), (1, 1));
    }
    assert_eq!(idx.current_size(), 2);
}

#[test]
fn flat_hybrid_group_placement_and_parent_chaining_work() {
    let idx = KvIndex::chain();
    let (w1, mut wb) = new_w(&idx, "http://w1:8000");
    let mut grp = flat_grp(&[1, 2], &[], 8, 1, Some("sliding_window"));
    grp.kv_cache_spec_sliding_window = Some(5);
    let main1 = flat_grp(&[1], &[ch(&TOKENS)], 4, 0, Some("full_attention"));
    let mut main2 = flat_store(&[2], &[ch(&SECOND)], 4);
    main2.parent_block_hash = Some(1);
    let evs = [store_event(grp), store_event(main1), store_event(main2)];
    apply_events(&evs, w1, &idx, &mut wb);
    assert_eq!((idx.current_size(), wb.block_of_record()), (2, Some(4)));
    let view = idx.groups().get(w1).expect("the view");
    let c = wb.counters;
    assert_eq!((view.retained_blocks(), view.groups()[0].width), (2, 8));
    assert_eq!((c.group_stores, c.group_blocks), (1, 2));
    assert_eq!((c.group_unplaced, c.parentless_stores), (0, 0));
    let q = compute_request_content_hashes(&[10, 20, 30, 40, 50, 60, 70, 80], 4);
    assert_eq!(idx.find_matches(&q, false).scores.get(&w1), Some(&2));
}

#[test]
fn cold_start_kindless_hash_only_group_store_protects_main_blocks() {
    let idx = KvIndex::chain();
    let q = compute_request_content_hashes(&TOKENS, 4);
    let (w1, mut wb1) = new_w(&idx, "http://w1:8000");
    let main0 = flat_grp(&[1], &[ch(&TOKENS)], 4, 0, None);
    apply_stores(1, vec![main0], w1, &idx, &mut wb1);
    assert!(routable(&idx, w1, &q) && wb1.groups.is_none());
    let g1 = flat_grp(&[1], &[], 64, 1, None);
    apply_stores(2, vec![g1.clone()], w1, &idx, &mut wb1);
    let c = wb1.counters;
    assert!(!wb1.groups.as_ref().expect("late view").is_complete() && c.tokenless_stores == 0);
    assert_eq!((c.group_view_late, c.group_stores), (1, 1));
    apply_events(&[removal_in(1, 1)], w1, &idx, &mut wb1);
    assert!(routable(&idx, w1, &q) && wb1.counters.group_removals == 1);
    apply_events(&[removal_in(0, 1)], w1, &idx, &mut wb1);
    assert!(!routable(&idx, w1, &q) && idx.current_size() == 0);

    let (w2, mut wb2) = new_w(&idx, "http://w2:8000");
    let fa = flat_grp(&[1], &[ch(&TOKENS)], 4, 0, Some("full_attention"));
    for ev in [
        store_event(fa),
        store_event(g1),
        removal_in(1, 1),
        group_store(2, None, None, &[1]),
        removal_in(2, 1),
        store_event(flat_grp(&[9], &[], 64, 0, None)),
    ] {
        apply_event(&ev, w2, &idx, &mut wb2);
    }
    let c = wb2.counters;
    assert!(routable(&idx, w2, &q) && c.tokenless_stores == 1);
    assert_eq!((c.group_stores, c.group_removals), (2, 2));
    apply_event(&removal_in(0, 1), w2, &idx, &mut wb2);
    assert!(!routable(&idx, w2, &q) && idx.current_size() == 0);
}

#[test]
fn malformed_store_cannot_redirect_removals_of_live_main_group() {
    let idx = KvIndex::chain();
    let q = compute_request_content_hashes(&TOKENS, 4);
    let main_k = store_event(flat_grp(&[1], &[ch(&TOKENS)], 4, 0, None));
    let bad = store_event(flat_grp(&[1, 2], &[99], 4, 0, Some("sliding_window")));
    for (url, one) in [("http://w1:8000", false), ("http://w2:8000", true)] {
        let (w, mut wb) = new_w(&idx, url);
        run_ev(one, &main_k, w, &idx, &mut wb);
        run_ev(one, &bad, w, &idx, &mut wb);
        assert!(routable(&idx, w, &q) && wb.shown.main_groups == vec![0]);
        assert!(wb.shown.rejected_groups.is_empty() && wb.counters.mismatched_hash_stores == 1);
        run_ev(one, &removal_in(0, 1), w, &idx, &mut wb);
        assert!(!routable(&idx, w, &q) && idx.current_size() == 0);
        assert_eq!(wb.counters.group_removals, 0);
    }
}

#[test]
fn rejected_window_store_recovers_on_valid_kindless_tokenful_store() {
    let idx = KvIndex::chain();
    let q = compute_request_content_hashes(&TOKENS, 4);
    let bad = store_event(flat_grp(&[1, 2], &[99], 4, 0, Some("sliding_window")));
    let rec = store_event(flat_grp(&[1], &[ch(&TOKENS)], 4, 0, None));
    for (url, one) in [("http://w1:8000", false), ("http://w2:8000", true)] {
        let (w, mut wb) = new_w(&idx, url);
        run_ev(one, &bad, w, &idx, &mut wb);
        run_ev(one, &rec, w, &idx, &mut wb);
        let c = wb.counters;
        assert!(routable(&idx, w, &q) && wb.groups.is_none());
        assert!(wb.shown.is_main_signal(0) && wb.shown.rejected_groups.is_empty());
        assert_eq!((c.window_only_stores, c.group_stores), (1, 0));
        run_ev(one, &removal_in(0, 1), w, &idx, &mut wb);
        let c = wb.counters;
        assert!(!routable(&idx, w, &q) && idx.current_size() == 0);
        assert_eq!((c.window_only_removals, c.group_removals), (1, 0));
    }
}
