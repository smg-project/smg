#![cfg(feature = "runtime")]

#[path = "common/counting_alloc.rs"]
mod counting_alloc;

use std::sync::Arc;

use counting_alloc::calls_of;
use kv_index::{
    ApplyError, ChainBlockMap, ChainIndex, GroupViews, SequenceHash, StoredBlock, WorkerGroups,
};
use smg_worker::{
    common_proto::{kv_cache_event, KvBlock, KvBlocksRemoved, KvBlocksStored, KvCacheEvent},
    kv_events::apply::{apply_event, apply_events, BlockIndex, HeldBlocks, WorkerIndexState},
};

const SCRATCH_CAP: usize = 1024;
const LARGE: usize = 2 * SCRATCH_CAP + 5;

#[derive(Default)]
struct Held(ChainBlockMap);

impl HeldBlocks for Held {
    fn contains_key(&self, hash: SequenceHash) -> bool {
        self.0.contains_key(hash)
    }

    fn len(&self) -> usize {
        self.0.len()
    }

    fn hashes(&self) -> Vec<SequenceHash> {
        self.0.iter().map(|(hash, _)| hash).collect()
    }
}

struct TestIndex {
    chain: ChainIndex,
    groups: GroupViews,
}

impl BlockIndex for TestIndex {
    type Held = Held;

    fn apply_stored(
        &self,
        worker: u32,
        blocks: &[StoredBlock],
        parent: Option<SequenceHash>,
        held: &mut Held,
    ) -> Result<(), ApplyError> {
        self.chain.apply_stored(worker, blocks, parent, &mut held.0)
    }

    fn apply_removed(&self, worker: u32, hashes: &[SequenceHash], held: &mut Held) {
        self.chain.apply_removed(worker, hashes, &mut held.0);
    }

    fn apply_cleared(&self, worker: u32, held: &mut Held) {
        self.chain.apply_cleared(worker, &mut held.0);
    }

    fn groups(&self, worker: u32) -> Arc<WorkerGroups> {
        self.groups.get_or_create(worker)
    }
}

fn token_block(hash: i64, tokens: &[u32]) -> KvBlock {
    KvBlock {
        block_hash: hash,
        token_ids: tokens.to_vec(),
        block_size: tokens.len() as i32,
        ..Default::default()
    }
}

fn group_store(group: u32, kind: &str, window: Option<u32>, hashes: &[i64]) -> KvCacheEvent {
    KvCacheEvent {
        event_id: 1,
        data: Some(kv_cache_event::Data::Stored(KvBlocksStored {
            blocks: hashes
                .iter()
                .map(|&hash| KvBlock {
                    block_hash: hash,
                    block_size: 4,
                    ..Default::default()
                })
                .collect(),
            group_idx: Some(group),
            kv_cache_spec_kind: Some(kind.to_string()),
            kv_cache_spec_sliding_window: window,
            ..Default::default()
        })),
    }
}

fn group_remove(group: u32, hashes: &[i64]) -> KvCacheEvent {
    KvCacheEvent {
        event_id: 1,
        data: Some(kv_cache_event::Data::Removed(KvBlocksRemoved {
            block_hashes: hashes.to_vec(),
            group_idx: Some(group),
            ..Default::default()
        })),
    }
}

#[test]
fn warmed_group_events_reuse_and_bound_scratch_allocations() {
    let index = TestIndex {
        chain: ChainIndex::with_max_workers(16),
        groups: GroupViews::new(),
    };
    let Ok(w1) = index.chain.intern_worker("http://w1:8000") else {
        panic!("worker interning should succeed");
    };
    let mut wb = WorkerIndexState::default();

    let all_hashes: Vec<i64> = (1..=(LARGE + 1) as i64).collect();
    let root_main = KvCacheEvent {
        event_id: 1,
        data: Some(kv_cache_event::Data::Stored(KvBlocksStored {
            blocks: vec![token_block(1, &[0, 2, 4, 6])],
            kv_cache_spec_kind: Some("full_attention".to_string()),
            group_idx: Some(0),
            ..Default::default()
        })),
    };
    let rest_main = KvCacheEvent {
        event_id: 1,
        data: Some(kv_cache_event::Data::Stored(KvBlocksStored {
            blocks: (2..=(LARGE + 1) as i64)
                .map(|i| token_block(i, &[i as u32, 2, 4, 6]))
                .collect(),
            parent_block_hash: Some(1),
            kv_cache_spec_kind: Some("full_attention".to_string()),
            group_idx: Some(0),
            ..Default::default()
        })),
    };
    let large_store = group_store(1, "sliding_window", Some(16), &all_hashes);
    let large_remove = group_remove(1, &all_hashes);
    apply_events(
        &[root_main, rest_main, large_store.clone()],
        w1,
        &index,
        &mut wb,
    );
    apply_event(&large_remove, w1, &index, &mut wb);

    let Some(view) = index.groups.get(w1) else {
        panic!("hybrid worker should have a group view");
    };
    assert_eq!(view.named_blocks(), LARGE + 1);
    assert_eq!(view.retained_blocks(), 0);

    let cap_store = group_store(1, "sliding_window", Some(16), &all_hashes[..SCRATCH_CAP]);
    let cap_remove = group_remove(1, &all_hashes[..SCRATCH_CAP]);
    let over_cap_store = group_store(
        1,
        "sliding_window",
        Some(16),
        &all_hashes[..SCRATCH_CAP + 1],
    );
    let over_cap_remove = group_remove(1, &all_hashes[..SCRATCH_CAP + 1]);
    apply_event(&cap_store, w1, &index, &mut wb);
    apply_event(&cap_remove, w1, &index, &mut wb);
    assert_eq!(view.retained_blocks(), 0);

    let store_calls = calls_of(|| apply_event(&cap_store, w1, &index, &mut wb));
    assert_eq!(
        store_calls, 0,
        "warmed {SCRATCH_CAP}-block group store allocated {store_calls} times"
    );
    assert_eq!(view.retained_blocks(), SCRATCH_CAP);

    let remove_calls = calls_of(|| apply_event(&cap_remove, w1, &index, &mut wb));
    assert_eq!(
        remove_calls, 0,
        "warmed {SCRATCH_CAP}-block group removal allocated {remove_calls} times"
    );
    assert_eq!(view.retained_blocks(), 0);

    let over_cap_store_calls = calls_of(|| apply_event(&over_cap_store, w1, &index, &mut wb));
    assert_eq!(
        over_cap_store_calls,
        1,
        "oversized {}-block group store allocated {over_cap_store_calls} times",
        SCRATCH_CAP + 1
    );
    assert_eq!(view.retained_blocks(), SCRATCH_CAP + 1);

    let over_cap_remove_calls = calls_of(|| apply_event(&over_cap_remove, w1, &index, &mut wb));
    assert_eq!(
        over_cap_remove_calls,
        1,
        "oversized {}-block group removal allocated {over_cap_remove_calls} times",
        SCRATCH_CAP + 1
    );
    assert_eq!(view.retained_blocks(), 0);

    let oversized_store_calls = calls_of(|| apply_event(&large_store, w1, &index, &mut wb));
    assert_eq!(
        oversized_store_calls,
        1,
        "oversized {}-block group store allocated {oversized_store_calls} times",
        LARGE + 1
    );
    assert_eq!(view.retained_blocks(), LARGE + 1);

    let oversized_remove_calls = calls_of(|| apply_event(&large_remove, w1, &index, &mut wb));
    assert_eq!(
        oversized_remove_calls,
        1,
        "oversized {}-block group removal allocated {oversized_remove_calls} times",
        LARGE + 1
    );
    assert_eq!(view.retained_blocks(), 0);

    let settled_store_calls = calls_of(|| apply_event(&cap_store, w1, &index, &mut wb));
    assert_eq!(
        settled_store_calls, 0,
        "post-oversized {SCRATCH_CAP}-block group store allocated {settled_store_calls} times"
    );
    assert_eq!(view.retained_blocks(), SCRATCH_CAP);

    let settled_remove_calls = calls_of(|| apply_event(&cap_remove, w1, &index, &mut wb));
    assert_eq!(
        settled_remove_calls, 0,
        "post-oversized {SCRATCH_CAP}-block group removal allocated {settled_remove_calls} times"
    );
    assert_eq!(view.retained_blocks(), 0);
    assert_eq!(view.named_blocks(), LARGE + 1);
}
