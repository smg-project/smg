use kv_index::{
    compute_content_hash, compute_request_content_hashes, salt::namespaced_request_content_hashes,
    ChainBlockMap, ChainIndex, ContentHash, GroupViews, OverlapScores, WorkerIdExhausted,
    XXH3_SEED,
};

use super::*;
use crate::common_proto::KvCacheCleared;

/// A chain index and the cache group views beside it.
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

    // Pass parent_block_hash for an untracked worker — should fallback to no parent.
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

    // Clear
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

/// A block of these tokens at this hash, as wide as its tokens, the rest default.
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

/// A store of `group` of `kind` naming `hashes` without tokens, the way
/// the relay forwards a group other than main attention.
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

/// A kind-less event of a group (a removal never names its kind) is the
/// group's even when it comes earlier in the batch than the group's first
/// store, and even for a group past the view's bit limit: the main block
/// of the same hash stays indexed. A main store without tokens indexes
/// nothing.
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

    // A group past the sixteenth bit: shown, never placed, and its
    // kind-less removal is still not the main group's.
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

    // A main store without tokens is counted, not indexed.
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

    // A host removal consumes the host copy only.
    apply_removed(&from_host, w1, &indexer, &mut wb);
    assert!(routable(&indexer, w1, &hashes));
    // A second host removal has nothing to take and evicts nothing.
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

/// The children of the first block that fill the table behind its run: the
/// first child lengthens the block's own run, and the table behind that run
/// holds 196,608 more at the most.
const CHILDREN: u32 = 196_609;

/// The block hash of a child of the first block, after the child's number.
fn child_hash(number: u32) -> i64 {
    i64::from(number) + 2
}

/// A store of one child of the first block, named after its number.
fn child(number: u32) -> KvBlocksStored {
    KvBlocksStored {
        blocks: vec![block(child_hash(number), &[number, 0, 0, 1])],
        parent_block_hash: Some(1),
        ..Default::default()
    }
}

/// Store the first block and the children that fill the table behind its
/// run, all on the device: the index refuses none of them.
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

    // One child more on the host, under the parent the worker holds.
    let mut over = child(CHILDREN);
    over.tier = Some(KvCacheTier::Host as i32);
    apply_stored(&over, w1, &indexer, &mut wb);
    assert_eq!(wb.counters.cap_refused_blocks, 1);
    assert_eq!(wb.copies.len(), 0);

    // On the retry from the root the first block is taken and its host
    // copy counted; the child behind it is left out again.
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

    // A host removal of the child the index left out finds no entry: it
    // is counted as a copy nobody stored, and the entries stand.
    let mut from_host = removed_event(child_hash(CHILDREN + 1));
    from_host.tier = Some(KvCacheTier::Host as i32);
    apply_removed(&from_host, w1, &indexer, &mut wb);
    assert_eq!(wb.counters.unknown_copy, 1);
    assert_eq!(wb.copies.len(), 1);
}

/// A block the worker holds from an earlier store keeps the copy a store
/// announces where the index declines the block listed before it: the
/// host copy keeps it in the index when its device copy goes.
#[test]
fn a_block_the_worker_holds_keeps_the_copy_a_declined_store_announces() {
    const HELD: i64 = 900_000;
    let indexer = KvIndex::chain();
    let w1 = indexer.intern_worker("http://w1:8000").unwrap();
    let mut wb = WorkerIndexState::default();
    store_a_full_table(&indexer, w1, &mut wb);

    // A block stored before its parent starts a chain of its own.
    let held = block(HELD, &[7, 7, 7, 7]);
    let early = KvBlocksStored {
        blocks: vec![held.clone()],
        parent_block_hash: Some(child_hash(CHILDREN)),
        ..Default::default()
    };
    apply_stored(&early, w1, &indexer, &mut wb);
    assert!(wb.blocks.contains_key(SequenceHash::from(HELD)));
    assert!(wb.copies.is_empty());

    // The host store of that parent and of the block: the index leaves the
    // parent out, and the block listed behind it is one the worker holds.
    let mut over = child(CHILDREN);
    over.blocks.push(held);
    over.tier = Some(KvCacheTier::Host as i32);
    apply_stored(&over, w1, &indexer, &mut wb);
    assert_eq!(wb.counters.cap_refused_blocks, 2);
    assert_eq!(
        wb.copies[&SequenceHash::from(HELD)],
        Copies { device: 1, host: 1 }
    );

    // The device copy goes; the host copy keeps the block in the index.
    apply_removed(&removed_event(HELD), w1, &indexer, &mut wb);
    assert!(wb.blocks.contains_key(SequenceHash::from(HELD)));
    assert_eq!(
        wb.copies[&SequenceHash::from(HELD)],
        Copies { device: 0, host: 1 }
    );
}

/// A block the index left out of a host store, stored again on the device
/// once a place under its parent is free, counts that device copy alone:
/// the copy the declined store announced is forgotten, and the block leaves
/// the index when its device copy goes.
#[test]
fn a_block_left_out_on_the_host_leaves_the_index_with_its_device_copy() {
    let indexer = KvIndex::chain();
    let w1 = indexer.intern_worker("http://w1:8000").unwrap();
    let mut wb = WorkerIndexState::default();
    store_a_full_table(&indexer, w1, &mut wb);
    let left_out = SequenceHash::from(child_hash(CHILDREN));

    // One child more on the host is left out.
    let mut on_host = child(CHILDREN);
    on_host.tier = Some(KvCacheTier::Host as i32);
    apply_stored(&on_host, w1, &indexer, &mut wb);
    assert_eq!(wb.counters.cap_refused_blocks, 1);

    // Another child goes and frees its place: the device store of the
    // child that was left out is taken.
    apply_removed(&removed_event(child_hash(1)), w1, &indexer, &mut wb);
    apply_stored(&child(CHILDREN), w1, &indexer, &mut wb);
    assert_eq!(wb.counters.cap_refused_blocks, 1);
    assert!(wb.blocks.contains_key(left_out));

    // The device copy goes, and the block with it: no entry stands.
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

/// A hybrid engine registers the prompt's tail inside its last block as a
/// prefix entry at its hash granularity: a one-block store narrower than
/// the block of record whose parent is an intermediate hash it never
/// publishes. It is counted and left out of the index, never a
/// parent-less store or a root chain of its own.
#[test]
fn a_sub_block_store_is_counted_and_not_indexed() {
    let indexer = KvIndex::chain();
    let w1 = indexer.intern_worker("http://w1:8000").unwrap();
    let mut wb = WorkerIndexState::default();
    let first: Vec<u32> = (0..32).collect();
    apply_stored(&stored_width(1, 32, &first, None), w1, &indexer, &mut wb);
    assert_eq!(indexer.current_size(), 1);

    // The tail entry: four tokens under a parent the chain never named.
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

    // The chain goes on from the full block as if the entry never came.
    let second: Vec<u32> = (32..64).collect();
    apply_stored(
        &stored_width(2, 32, &second, Some(1)),
        w1,
        &indexer,
        &mut wb,
    );
    assert_eq!(indexer.current_size(), 2);
    assert_eq!(wb.counters.parentless_stores, 0);

    // The engine's eventual removal of the entry finds nothing to take out.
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

/// The block of record is the widest block the worker stored so far: a
/// narrower store before any wider one is indexed as it comes, a wider
/// store raises the record, and a width of zero says nothing either way.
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

/// A clear is the worker's new cache incarnation (its publisher restarted
/// or resynced): the block of record goes with the blocks, so a worker
/// that comes back with a narrower block indexes its stores as they come
/// instead of counting every one as a sub-block store.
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

/// A store of a window group that carries tokens, the way the relay
/// forwards a rank without a main-attention group.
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

/// A kind-less removal naming its group, as the engines publish them.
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

/// A worker whose attention is all sliding window has no main group:
/// its window stores carry tokens and are the prefix index's, as a plain
/// worker's; no view is made for it; a kind-less removal of the group
/// leaves the index.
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

/// A store the index skips (a residency agent's, a remote tier's) shows
/// no group in a batch: a foreign main store ahead of a window-only
/// worker's store leaves that store in the prefix index, and a foreign
/// window store shows no group.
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

    // The group pass's own case: a worker whose main group has shown
    // gets a foreign window store, which would show that group and give
    // the worker a view; skipped, the worker keeps none.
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

/// A relay snapshot replays the stores after a clear in one batch: the
/// batch reads as the stream did, and a removal after it still leaves
/// the index.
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

/// A worker whose first batches carried only a window group's stores
/// (its main signal) and then shows a main group: the index lets the
/// signal's blocks go and the main group's stores rebuild it, the window
/// group moves to the view, and its removals are the view's from then
/// on, never the main group's blocks'.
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

    // The main lane's batch of the same block: the signal's copy goes,
    // the main group's comes, one copy counted, the window group known
    // to the view.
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

    // The window group's later store is the view's, and its removals
    // are the view's: the main group's blocks stand until the main
    // group lets them go.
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

/// Two groups gave a worker its main signal: whose block is whose is
/// unknown at the restart, so the view stays incomplete and the overlap
/// stands until a clear, counted as a late view is.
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

/// The restart's wait is bounded. Hashes-only stores of the window group
/// before any main group fill the worker's view with blocks waiting for
/// a name; when the main group shows, the signal's own block finds the
/// wait full and is counted dropped, and the worker's counter reads the
/// view's count after the restart.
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

    // Blocks the view has no name for wait in it, up to its bound: fill
    // the wait in batches until a batch adds nothing.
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

    // The main group shows: the signal's block leaves the index and
    // asks the full wait for a place; refused, it is counted dropped,
    // and the counter reads the view.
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

/// Two groups gave a worker its main signal and their blocks left the
/// index before the main group showed: the restart finds no block under
/// the view, so the view is complete and no late view is counted.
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

/// A window-only worker's second copy of a block (an engine's resend)
/// needs a second removal, as a main group's does.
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

/// A hybrid worker whose window stores carry tokens (an engine that
/// publishes every group's blocks with their tokens): the main group's
/// store in the same batch keeps them the view's.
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

/// A store's width is its first block's, and a width of zero or less names
/// none.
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

/// A held map of a case's own: the marks pushed into it, in their order.
/// The loan's cases tell the lent map from the state's own by what each
/// holds, with no index beside them.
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

/// A lent map is the state's for one call: `apply` writes it there, the
/// call counts it, and behind the call the lender has it again and the
/// state its own map. This loan holds a mark already, and the count is of
/// the whole map.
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

/// An `apply` that unwinds leaves the two maps as a whole call does: the
/// lender has its map with what `apply` wrote ahead of the unwinding, and
/// the state its own. This loan begins empty.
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

/// An index that emptied a worker's blocks may hold another view for the
/// worker. A state that holds a view empties it and takes the index's view
/// of its own worker. A state that holds none takes none and makes none.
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
    // The index makes the worker's view again, as where its entry for the
    // worker is made again.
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

#[derive(Default)]
struct ExternalMockState {
    live: HashMap<SequenceHash, ContentHash>,
    store_calls: Vec<(Option<SequenceHash>, usize)>,
    removals: Vec<SequenceHash>,
}

struct ExternalMockIndex {
    inner: KvIndex,
    indexes_external: bool,
    cap_per_store: Option<usize>,
    external: std::sync::Mutex<ExternalMockState>,
}

impl ExternalMockIndex {
    fn new(indexes_external: bool) -> Self {
        Self {
            inner: KvIndex::chain(),
            indexes_external,
            cap_per_store: None,
            external: std::sync::Mutex::new(ExternalMockState::default()),
        }
    }

    fn with_cap(mut self, cap_per_store: usize) -> Self {
        self.cap_per_store = Some(cap_per_store);
        self
    }

    fn intern_worker(&self, url: &str) -> Result<u32, WorkerIdExhausted> {
        self.inner.intern_worker(url)
    }

    fn external_live_count(&self) -> usize {
        self.external.lock().unwrap().live.len()
    }

    fn external_contains(&self, seq: i64) -> bool {
        self.external
            .lock()
            .unwrap()
            .live
            .contains_key(&SequenceHash::from(seq))
    }

    fn external_content(&self, seq: i64) -> Option<ContentHash> {
        self.external
            .lock()
            .unwrap()
            .live
            .get(&SequenceHash::from(seq))
            .copied()
    }
}

impl BlockIndex for ExternalMockIndex {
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
    }

    fn apply_cleared(&self, worker: u32, held: &mut ChainBlockMap) {
        self.inner.apply_cleared(worker, held);
    }

    fn groups(&self, worker: u32) -> Arc<WorkerGroups> {
        BlockIndex::groups(&self.inner, worker)
    }

    fn indexes_external(&self) -> bool {
        self.indexes_external
    }

    fn apply_external_stored(
        &self,
        _worker: u32,
        blocks: &[StoredBlock],
        parent: Option<SequenceHash>,
        held: &ChainBlockMap,
    ) -> Result<usize, ApplyError> {
        let mut state = self.external.lock().unwrap();
        state.store_calls.push((parent, blocks.len()));
        if let Some(parent_hash) = parent {
            if !state.live.contains_key(&parent_hash) && !held.contains_key(parent_hash) {
                return Err(if state.live.is_empty() && held.is_empty() {
                    ApplyError::WorkerNotTracked
                } else {
                    ApplyError::ParentBlockNotFound
                });
            }
        }
        let placed = self
            .cap_per_store
            .map_or(blocks.len(), |cap| blocks.len().min(cap));
        for block in blocks.iter().take(placed) {
            state.live.insert(block.seq_hash, block.content_hash);
        }
        if placed < blocks.len() {
            return Err(ApplyError::ArenaCapReached { placed });
        }
        Ok(placed)
    }

    fn apply_external_removed(&self, _worker: u32, hashes: &[SequenceHash]) {
        let mut state = self.external.lock().unwrap();
        for &hash in hashes {
            state.live.remove(&hash);
            state.removals.push(hash);
        }
    }
}

#[test]
fn external_and_remote_events_are_dropped_when_external_indexing_is_off() {
    let indexer = ExternalMockIndex::new(false);
    let w1 = indexer.intern_worker("http://w1:8000").unwrap();
    let mut wb = WorkerIndexState::default();

    let mut ext_tier = stored_event(1, &TOKENS);
    ext_tier.tier = Some(KvCacheTier::External as i32);

    let mut level3 = stored_event(2, &SECOND);
    level3.blocks[0].cache_level = Some(3);

    let mut remote_store = stored_event(3, &THIRD);
    remote_store.locality = Some(KvCacheLocality::Remote as i32);

    let mut ext_removed = removed_event(1);
    ext_removed.tier = Some(KvCacheTier::External as i32);

    let mut remote_removed = removed_event(3);
    remote_removed.locality = Some(KvCacheLocality::Remote as i32);

    apply_events(
        &[
            store_event(ext_tier),
            store_event(level3),
            store_event(remote_store),
            remove_event(ext_removed),
            remove_event(remote_removed),
        ],
        w1,
        &indexer,
        &mut wb,
    );

    assert_eq!(indexer.inner.current_size(), 0);
    assert_eq!(indexer.external_live_count(), 0);
    assert_eq!(wb.counters.untracked_tier, 3);
    assert_eq!(wb.counters.remote, 2);
    assert_eq!(wb.counters.external_stored_blocks, 0);
    assert_eq!(wb.counters.external_removed_blocks, 0);
}

#[test]
fn opt_in_external_indexing_admits_external_level3_and_remote_while_skipping_disk_and_foreign() {
    let indexer = ExternalMockIndex::new(true);
    let w1 = indexer.intern_worker("http://w1:8000").unwrap();
    let mut wb = WorkerIndexState::default();

    let mut ext_tier = stored_event(1, &TOKENS);
    ext_tier.tier = Some(KvCacheTier::External as i32);

    let mut level3 = stored_event(2, &SECOND);
    level3.blocks[0].cache_level = Some(3);
    level3.parent_block_hash = Some(1);

    let mut remote_store = stored_event(3, &THIRD);
    remote_store.locality = Some(KvCacheLocality::Remote as i32);

    // Local Disk remains untracked; Remote + Disk remains skipped as remote; kvcr remains foreign.
    let mut local_disk = stored_event(4, &TOKENS);
    local_disk.tier = Some(KvCacheTier::Disk as i32);

    let mut remote_disk = stored_event(5, &TOKENS);
    remote_disk.tier = Some(KvCacheTier::Disk as i32);
    remote_disk.locality = Some(KvCacheLocality::Remote as i32);

    let mut foreign_ext = stored_event(6, &TOKENS);
    foreign_ext.tier = Some(KvCacheTier::External as i32);
    foreign_ext.ownership = Some("kvcr".to_string());

    let mut foreign_ext_rm = removed_event(1);
    foreign_ext_rm.tier = Some(KvCacheTier::External as i32);
    foreign_ext_rm.ownership = Some("kvcr".to_string());

    apply_events(
        &[
            store_event(ext_tier),
            store_event(level3),
            store_event(remote_store),
            store_event(local_disk),
            store_event(remote_disk),
            store_event(foreign_ext),
            remove_event(foreign_ext_rm),
        ],
        w1,
        &indexer,
        &mut wb,
    );

    assert_eq!(indexer.inner.current_size(), 0);
    assert_eq!(indexer.external_live_count(), 3);
    assert!(indexer.external_contains(1));
    assert!(indexer.external_contains(2));
    assert!(indexer.external_contains(3));
    assert_eq!(wb.counters.external_stored_blocks, 3);
    assert_eq!(wb.counters.untracked_tier, 1);
    assert_eq!(wb.counters.remote, 1);
    assert_eq!(wb.counters.foreign_owner, 2);
    assert!(wb.copies.is_empty());

    let mut rm_ext = removed_event(1);
    rm_ext.tier = Some(KvCacheTier::External as i32);
    let mut rm_level3 = removed_event(2);
    rm_level3.cache_level = Some(3);
    let mut rm_remote = removed_event(3);
    rm_remote.locality = Some(KvCacheLocality::Remote as i32);

    apply_events(
        &[
            remove_event(rm_ext),
            remove_event(rm_level3),
            remove_event(rm_remote),
        ],
        w1,
        &indexer,
        &mut wb,
    );

    assert_eq!(indexer.external_live_count(), 0);
    assert_eq!(wb.counters.external_removed_blocks, 3);
}

#[test]
fn external_stores_honor_namespace_seeding_and_chain_through_local_held_blocks() {
    let indexer = ExternalMockIndex::new(true);
    let w1 = indexer.intern_worker("http://w1:8000").unwrap();
    let mut wb = WorkerIndexState::default();

    // Local Device block 10 with LoRA + cache_salt.
    let mut local_stored = stored_event(10, &TOKENS);
    local_stored.lora_name = Some("adapter-a".to_string());
    local_stored.cache_salt = Some("tenant-x".to_string());

    // Decode offload to external tier chained onto local Device block 10.
    let mut ext_child = stored_event(11, &SECOND);
    ext_child.parent_block_hash = Some(10);
    ext_child.tier = Some(KvCacheTier::External as i32);
    ext_child.lora_name = Some("adapter-a".to_string());
    ext_child.cache_salt = Some("tenant-x".to_string());

    apply_events(
        &[store_event(local_stored), store_event(ext_child)],
        w1,
        &indexer,
        &mut wb,
    );

    assert_eq!(indexer.inner.current_size(), 1);
    assert_eq!(indexer.external_live_count(), 1);
    assert_eq!(wb.counters.external_parentless_stores, 0);

    let expected_hashes = namespaced_request_content_hashes(
        &[10, 20, 30, 40, 50, 60, 70, 80],
        4,
        Some("adapter-a"),
        Some("tenant-x"),
    );
    assert_eq!(indexer.external_content(11), Some(expected_hashes[1]));

    let plain_hashes = compute_request_content_hashes(&[10, 20, 30, 40, 50, 60, 70, 80], 4);
    assert_ne!(indexer.external_content(11), Some(plain_hashes[1]));
}

#[test]
fn external_parentless_fallback_and_arena_cap_reached_are_accounted_accurately() {
    let indexer = ExternalMockIndex::new(true).with_cap(2);
    let w1 = indexer.intern_worker("http://w1:8000").unwrap();
    let mut wb = WorkerIndexState::default();

    // 3 blocks with an unknown seeded parent (e.g. engine root sentinel):
    // fails with WorkerNotTracked -> retries with parent = None -> hits cap at 2 placed.
    let mut stored = KvBlocksStored {
        blocks: vec![block(100, &TOKENS), block(101, &SECOND), block(102, &THIRD)],
        parent_block_hash: Some(999_999),
        tier: Some(KvCacheTier::External as i32),
        ..Default::default()
    };
    apply_event(&store_event(stored.clone()), w1, &indexer, &mut wb);

    assert_eq!(indexer.external_live_count(), 2);
    assert_eq!(wb.counters.external_parentless_stores, 1);
    assert_eq!(wb.counters.external_parentless_blocks, 3);
    assert_eq!(wb.counters.external_stored_blocks, 2);
    assert_eq!(wb.counters.external_cap_refused_stores, 1);
    assert_eq!(wb.counters.external_cap_refused_blocks, 1);
    assert_eq!(wb.counters.cap_refused_stores, 0);
    assert_eq!(wb.counters.cap_refused_blocks, 0);
    assert_eq!(wb.counters.parentless_stores, 0);

    // Direct cap refusal (valid parent 101, 3 blocks -> 2 placed, 1 refused).
    stored.parent_block_hash = Some(101);
    stored.blocks = vec![block(103, &TOKENS), block(104, &SECOND), block(105, &THIRD)];
    apply_event(&store_event(stored), w1, &indexer, &mut wb);

    assert_eq!(indexer.external_live_count(), 4);
    assert_eq!(wb.counters.external_parentless_stores, 1);
    assert_eq!(wb.counters.external_stored_blocks, 4);
    assert_eq!(wb.counters.external_cap_refused_stores, 2);
    assert_eq!(wb.counters.external_cap_refused_blocks, 2);
    assert_eq!(wb.counters.cap_refused_stores, 0);
    assert_eq!(wb.counters.cap_refused_blocks, 0);
}

#[test]
fn external_non_main_hybrid_groups_are_skipped_without_mutating_worker_groups() {
    let indexer = ExternalMockIndex::new(true);
    let w1 = indexer.intern_worker("http://w1:8000").unwrap();
    let mut wb = WorkerIndexState::default();

    // Window-only local signal on group 0, followed by an external main store:
    // show_batch must ignore the external main store so it does not trigger main_group_shown.
    let mut ext_main = stored_event(2, &SECOND);
    ext_main.tier = Some(KvCacheTier::External as i32);
    ext_main.group_idx = Some(1);
    ext_main.kv_cache_spec_kind = Some("full_attention".to_string());

    let mut ext_window = stored_event(3, &THIRD);
    ext_window.tier = Some(KvCacheTier::External as i32);
    ext_window.group_idx = Some(2);
    ext_window.kv_cache_spec_kind = Some("sliding_window".to_string());

    let mut ext_mamba = stored_event(4, &TOKENS);
    ext_mamba.locality = Some(KvCacheLocality::Remote as i32);
    ext_mamba.group_idx = Some(3);
    ext_mamba.kv_cache_spec_kind = Some("mamba".to_string());

    apply_events(
        &[
            window_only_store(0, 1, None, &TOKENS),
            store_event(ext_main),
            store_event(ext_window),
            store_event(ext_mamba),
        ],
        w1,
        &indexer,
        &mut wb,
    );

    assert!(!wb.shown.main_shown);
    assert!(wb.groups.is_none());
    assert_eq!(indexer.inner.current_size(), 1);
    assert_eq!(wb.counters.main_signal_dropped, 0);
    assert_eq!(wb.counters.external_stored_blocks, 1);
    assert_eq!(wb.counters.external_non_main_skipped, 2);

    // Now learn local main group (group 1) + local non-main group (group 2):
    // a kind-less external removal naming group 2 is skipped, while group 1 is admitted.
    let mut local_main = stored_event(10, &TOKENS);
    local_main.group_idx = Some(1);
    local_main.kv_cache_spec_kind = Some("full_attention".to_string());
    let local_group = group_store(2, Some("sliding_window"), Some(64), &[10]);

    let mut ext_rm_non_main = removed_event(2);
    ext_rm_non_main.tier = Some(KvCacheTier::External as i32);
    ext_rm_non_main.group_idx = Some(2);

    let mut ext_rm_main = removed_event(2);
    ext_rm_main.tier = Some(KvCacheTier::External as i32);
    ext_rm_main.group_idx = Some(1);

    apply_events(
        &[
            store_event(local_main),
            local_group,
            remove_event(ext_rm_non_main),
            remove_event(ext_rm_main),
        ],
        w1,
        &indexer,
        &mut wb,
    );

    assert_eq!(wb.counters.external_non_main_skipped, 3);
    assert_eq!(wb.counters.external_removed_blocks, 1);
    assert_eq!(indexer.external_live_count(), 0);
}

#[test]
fn local_kv_cache_cleared_preserves_external_blocks_and_isolates_copies() {
    let indexer = ExternalMockIndex::new(true);
    let w1 = indexer.intern_worker("http://w1:8000").unwrap();
    let mut wb = WorkerIndexState::default();

    let mut ext_store = stored_event(1, &TOKENS);
    ext_store.tier = Some(KvCacheTier::External as i32);

    apply_events(
        &[
            store_event(stored_event(1, &TOKENS)),
            store_event(ext_store),
        ],
        w1,
        &indexer,
        &mut wb,
    );
    assert!(
        wb.copies.is_empty(),
        "external store does not open local copies"
    );
    assert_eq!(indexer.inner.current_size(), 1);
    assert_eq!(indexer.external_live_count(), 1);

    let cleared = KvCacheEvent {
        event_id: 2,
        data: Some(kv_cache_event::Data::Cleared(KvCacheCleared::default())),
    };
    apply_event(&cleared, w1, &indexer, &mut wb);

    assert_eq!(indexer.inner.current_size(), 0);
    assert_eq!(
        indexer.external_live_count(),
        1,
        "local worker clear must not wipe shared external blocks"
    );
    assert!(indexer.external_contains(1));
}

#[test]
fn apply_counted_and_chain_stats_emit_external_metrics() {
    use metrics_exporter_prometheus::PrometheusBuilder;

    use crate::metrics::writers::{describe_series, KvIndexChainStats};

    let recorder = PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();

    metrics::with_local_recorder(&recorder, || {
        describe_series();

        let indexer_on = ExternalMockIndex::new(true);
        let w1 = indexer_on.intern_worker("http://w1:8000").unwrap();
        let mut wb = WorkerIndexState::default();

        let mut ext_store = stored_event(1, &TOKENS);
        ext_store.tier = Some(KvCacheTier::External as i32);
        let mut ext_rm = removed_event(1);
        ext_rm.tier = Some(KvCacheTier::External as i32);

        let batch = KvEventBatch {
            events: vec![store_event(ext_store), remove_event(ext_rm)],
            ..Default::default()
        };
        apply_counted(
            &batch,
            "grpc://w1",
            w1,
            &indexer_on,
            &mut wb,
            "stored",
            "applied",
        );

        let batch_tokenless = KvEventBatch {
            events: vec![store_event(KvBlocksStored {
                blocks: vec![KvBlock {
                    block_hash: 99,
                    token_ids: Vec::new(),
                    ..KvBlock::default()
                }],
                tier: Some(KvCacheTier::External as i32),
                ..KvBlocksStored::default()
            })],
            ..Default::default()
        };
        apply_counted(
            &batch_tokenless,
            "grpc://w1",
            w1,
            &indexer_on,
            &mut wb,
            "stored",
            "applied",
        );

        let mut ext_parentless = stored_event(10, &SECOND);
        ext_parentless.tier = Some(KvCacheTier::External as i32);
        ext_parentless.parent_block_hash = Some(999_999);
        let batch_parentless = KvEventBatch {
            events: vec![store_event(ext_parentless)],
            ..Default::default()
        };
        apply_counted(
            &batch_parentless,
            "grpc://w1",
            w1,
            &indexer_on,
            &mut wb,
            "stored",
            "applied",
        );

        // When OFF, external blocks and external diagnostics are not recorded.
        let indexer_off = ExternalMockIndex::new(false);
        let w2 = indexer_off.intern_worker("http://w2:8000").unwrap();
        let mut wb2 = WorkerIndexState::default();
        let mut ext_store_off = stored_event(2, &TOKENS);
        ext_store_off.tier = Some(KvCacheTier::External as i32);
        let batch_off = KvEventBatch {
            events: vec![store_event(ext_store_off)],
            ..Default::default()
        };
        apply_counted(
            &batch_off,
            "grpc://w2",
            w2,
            &indexer_off,
            &mut wb2,
            "stored",
            "applied",
        );

        Metrics::set_kv_index_chain_stats(
            "llama",
            &KvIndexChainStats {
                external_blocks_live: 12,
                external_evictions: 3,
                external_invalidations: 2,
                ..KvIndexChainStats::default()
            },
        );
    });

    let rendered = handle.render();
    for expected in [
        "smg_kv_event_external_blocks_total{worker=\"grpc://w1\",op=\"stored\"} 2",
        "smg_kv_event_external_blocks_total{worker=\"grpc://w1\",op=\"removed\"} 1",
        "smg_kv_event_external_parentless_stores_total{worker=\"grpc://w1\"} 1",
        "smg_kv_event_external_parentless_blocks_total{worker=\"grpc://w1\"} 1",
        "smg_kv_event_external_not_indexed_total{worker=\"grpc://w1\",reason=\"tokenless\"} 1",
        "smg_kv_event_external_not_indexed_blocks_total{worker=\"grpc://w1\",reason=\"tokenless\"} 1",
        "smg_kv_index_external_blocks{model=\"llama\"} 12",
        "smg_kv_index_external_evictions{model=\"llama\"} 3",
        "smg_kv_index_external_invalidations{model=\"llama\"} 2",
    ] {
        assert!(
            rendered.lines().any(|line| line == expected),
            "missing {expected} in:\n{rendered}"
        );
    }
    assert!(
        !rendered.contains("reason=\"parentless\""),
        "external parentless retries must not emit under smg_kv_event_external_not_indexed_*:\n{rendered}"
    );
    assert!(
        !rendered.contains("smg_kv_event_blocks_total{worker=\"grpc://w1\""),
        "external events must not double-count into smg_kv_event_blocks_total:\n{rendered}"
    );
    assert!(
        !rendered.contains("smg_kv_event_external_blocks_total{worker=\"grpc://w2\""),
        "default-off must not emit external block metrics:\n{rendered}"
    );
}

#[test]
fn external_stores_enforce_sub_block_and_tokenless_guards_without_poisoning_local_record() {
    let indexer = ExternalMockIndex::new(true);
    let w1 = indexer.intern_worker("http://w1:8000").unwrap();
    let mut wb = WorkerIndexState::default();

    // Wide external super-block (64) must not poison local block_of_record (0).
    let ext_tokens: Vec<u32> = (0..64).collect();
    let mut wide_ext = stored_width(1, 64, &ext_tokens, None);
    wide_ext.tier = Some(KvCacheTier::External as i32);
    apply_event(&store_event(wide_ext), w1, &indexer, &mut wb);
    assert_eq!(indexer.external_live_count(), 1);
    assert_eq!(wb.external_block_of_record, 64);
    assert_eq!(wb.block_of_record, 0);

    // Subsequent narrower local Device store (16) is admitted without sub_block rejection.
    let local_tokens: Vec<u32> = (0..16).collect();
    let local_device = stored_width(10, 16, &local_tokens, None);
    apply_event(&store_event(local_device), w1, &indexer, &mut wb);
    assert_eq!(indexer.inner.current_size(), 1);
    assert_eq!(wb.block_of_record, 16);
    assert_eq!(wb.counters.sub_block_stores, 0);

    // Narrower external store (4 < 64) is dropped under external_sub_block_* counters.
    let mut sub = stored_width(2, 4, &TOKENS, Some(1));
    sub.tier = Some(KvCacheTier::External as i32);
    apply_event(&store_event(sub), w1, &indexer, &mut wb);
    assert_eq!(indexer.external_live_count(), 1);
    assert_eq!(wb.counters.external_sub_block_stores, 1);
    assert_eq!(wb.counters.external_sub_block_blocks, 1);
    assert_eq!(wb.counters.sub_block_stores, 0);
    assert_eq!(wb.counters.sub_block_blocks, 0);

    // Tokenless external store is counted under external_tokenless_stores alone.
    let mut bare = stored_width(3, 64, &[], Some(1));
    bare.tier = Some(KvCacheTier::External as i32);
    apply_event(&store_event(bare), w1, &indexer, &mut wb);
    assert_eq!(indexer.external_live_count(), 1);
    assert_eq!(wb.counters.external_tokenless_stores, 1);
    assert_eq!(wb.counters.tokenless_stores, 0);
}

#[test]
fn negative_cache_level_is_rejected_and_unknown_tier_falls_back_to_cache_level() {
    assert!(!is_external_event(None, Some(-1), None));
    assert!(!is_external_event(
        None,
        Some(-1),
        Some(KvCacheLocality::Remote as i32)
    ));
    assert!(!is_external_event(Some(99), Some(-1), None));
    assert!(!is_external_event(
        Some(99),
        Some(-1),
        Some(KvCacheLocality::Remote as i32)
    ));
    assert!(!is_external_event(Some(99), Some(2), None));
    assert!(!is_external_event(
        Some(99),
        Some(2),
        Some(KvCacheLocality::Remote as i32)
    ));
    assert!(!is_external_event(Some(99), None, None));
    assert!(is_external_event(
        Some(99),
        None,
        Some(KvCacheLocality::Remote as i32)
    ));
    assert_eq!(indexed_tier(None, Some(-1)), None);
    assert_eq!(indexed_tier(Some(99), Some(1)), Some(IndexedTier::Host));
    assert_eq!(indexed_tier(Some(99), Some(2)), None);
    assert_eq!(indexed_tier(Some(99), None), Some(IndexedTier::Device));

    let indexer = ExternalMockIndex::new(true);
    let w1 = indexer.intern_worker("http://w1:8000").unwrap();
    let mut wb = WorkerIndexState::default();

    let mut neg_local = stored_event(1, &TOKENS);
    neg_local.blocks[0].cache_level = Some(-1);
    let mut neg_remote = stored_event(2, &TOKENS);
    neg_remote.blocks[0].cache_level = Some(-1);
    neg_remote.locality = Some(KvCacheLocality::Remote as i32);

    let mut unk_disk_remote = stored_event(3, &TOKENS);
    unk_disk_remote.tier = Some(99);
    unk_disk_remote.blocks[0].cache_level = Some(2);
    unk_disk_remote.locality = Some(KvCacheLocality::Remote as i32);

    let mut unk_host = stored_event(4, &TOKENS);
    unk_host.tier = Some(99);
    unk_host.blocks[0].cache_level = Some(1);

    apply_events(
        &[
            store_event(neg_local),
            store_event(neg_remote),
            store_event(unk_disk_remote),
            store_event(unk_host),
        ],
        w1,
        &indexer,
        &mut wb,
    );

    assert_eq!(indexer.external_live_count(), 0);
    assert_eq!(indexer.inner.current_size(), 1);
    assert_eq!(wb.counters.external_stored_blocks, 0);
    assert_eq!(wb.counters.untracked_tier, 1);
    assert_eq!(wb.counters.remote, 2);
}
