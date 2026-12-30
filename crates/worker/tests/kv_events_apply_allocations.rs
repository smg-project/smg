//! Allocation calls of `apply_events` on warm workers, pinned.
//! `cargo test -p smg-worker --all-features --test kv_events_apply_allocations -- --nocapture` prints
//! them. Its instructions are counted with the bench `apply_events`.

#![cfg(feature = "runtime")]
#![expect(clippy::print_stderr, reason = "report measured allocation counts")]

#[path = "common/counting_alloc.rs"]
mod counting_alloc;

use std::{collections::HashSet, sync::Arc};

use counting_alloc::calls_of;
use kv_index::{ApplyError, GroupViews, SequenceHash, StoredBlock, WorkerGroups};
use smg_worker::{
    common_proto::{kv_cache_event, KvBlock, KvBlocksRemoved, KvBlocksStored, KvCacheEvent},
    kv_events::apply::{apply_events, BlockIndex, HeldBlocks, WorkerIndexState},
};

struct PreSizedHeld(HashSet<SequenceHash>);

impl Default for PreSizedHeld {
    fn default() -> Self {
        Self(HashSet::with_capacity(256))
    }
}

impl HeldBlocks for PreSizedHeld {
    fn contains_key(&self, hash: SequenceHash) -> bool {
        self.0.contains(&hash)
    }

    fn len(&self) -> usize {
        self.0.len()
    }

    fn hashes(&self) -> Vec<SequenceHash> {
        self.0.iter().copied().collect()
    }
}

struct SteadyIndex {
    groups: GroupViews,
}

impl SteadyIndex {
    fn new() -> Self {
        Self {
            groups: GroupViews::new(),
        }
    }
}

impl BlockIndex for SteadyIndex {
    type Held = PreSizedHeld;

    fn apply_stored(
        &self,
        _worker: u32,
        blocks: &[StoredBlock],
        _parent: Option<SequenceHash>,
        held: &mut PreSizedHeld,
    ) -> Result<(), ApplyError> {
        for block in blocks {
            held.0.insert(block.seq_hash);
        }
        Ok(())
    }

    fn apply_removed(&self, _worker: u32, hashes: &[SequenceHash], held: &mut PreSizedHeld) {
        for hash in hashes {
            held.0.remove(hash);
        }
    }

    fn apply_cleared(&self, _worker: u32, held: &mut PreSizedHeld) {
        held.0.clear();
    }

    fn groups(&self, worker: u32) -> Arc<WorkerGroups> {
        self.groups.get_or_create(worker)
    }
}

fn main_store(hashes: &[i64], kind: Option<&str>, group: Option<u32>) -> KvCacheEvent {
    let blocks = hashes
        .iter()
        .map(|&hash| KvBlock {
            block_hash: hash,
            token_ids: vec![hash as u32, 1, 2, 3],
            block_size: 4,
            ..Default::default()
        })
        .collect();
    KvCacheEvent {
        event_id: 1,
        data: Some(kv_cache_event::Data::Stored(KvBlocksStored {
            blocks,
            group_idx: group,
            kv_cache_spec_kind: kind.map(str::to_string),
            ..Default::default()
        })),
    }
}

fn group_store(group: u32, hashes: &[i64]) -> KvCacheEvent {
    let blocks = hashes
        .iter()
        .map(|&hash| KvBlock {
            block_hash: hash,
            block_size: 4,
            ..Default::default()
        })
        .collect();
    KvCacheEvent {
        event_id: 1,
        data: Some(kv_cache_event::Data::Stored(KvBlocksStored {
            blocks,
            group_idx: Some(group),
            kv_cache_spec_kind: Some("mamba".to_string()),
            ..Default::default()
        })),
    }
}

fn removal(group: Option<u32>, hashes: &[i64]) -> KvCacheEvent {
    KvCacheEvent {
        event_id: 1,
        data: Some(kv_cache_event::Data::Removed(KvBlocksRemoved {
            block_hashes: hashes.to_vec(),
            group_idx: group,
            ..Default::default()
        })),
    }
}

#[test]
fn non_hybrid_steady_batch_makes_zero_allocations() {
    let indexer = SteadyIndex::new();
    let mut state = WorkerIndexState::<PreSizedHeld>::default();
    let mut batch = Vec::new();
    for cycle in 0..8i64 {
        let base = cycle * 4 + 1;
        let hashes = [base, base + 1, base + 2, base + 3];
        batch.push(main_store(&hashes, None, None));
        batch.push(removal(None, &hashes));
    }

    for _ in 0..3 {
        apply_events(&batch, 0, &indexer, &mut state);
    }

    let first = calls_of(|| apply_events(&batch, 0, &indexer, &mut state));
    let second = calls_of(|| apply_events(&batch, 0, &indexer, &mut state));
    eprintln!("apply_events non-hybrid (16 events, 32 blocks): calls={first}, repeat={second}");
    assert_eq!(first, second, "steady-state count must repeat");
    assert_eq!(first, 0, "non-hybrid apply_events must not allocate");
}

#[test]
fn hybrid_steady_batch_allocates_the_same_each_time() {
    let indexer = SteadyIndex::new();
    let mut state = WorkerIndexState::<PreSizedHeld>::default();
    let mut batch = Vec::new();
    for cycle in 0..4i64 {
        let base = cycle * 4 + 1;
        let hashes = [base, base + 1, base + 2, base + 3];
        batch.push(group_store(1, &hashes));
        batch.push(group_store(2, &hashes));
        batch.push(main_store(&hashes, Some("full_attention"), Some(0)));
        batch.push(removal(Some(1), &hashes));
        batch.push(removal(Some(2), &hashes));
        batch.push(removal(Some(0), &hashes));
    }

    for _ in 0..4 {
        apply_events(&batch, 0, &indexer, &mut state);
    }

    let first = calls_of(|| apply_events(&batch, 0, &indexer, &mut state));
    let second = calls_of(|| apply_events(&batch, 0, &indexer, &mut state));
    eprintln!(
        "apply_events hybrid (24 events, 4 store-remove cycles): calls={first}, repeat={second}"
    );
    assert_eq!(first, second, "steady-state count must repeat");
    // One list for each event but the main group's removals, and the one of the events that come last.
    assert_eq!(first, 21);
}
