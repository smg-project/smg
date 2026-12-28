use std::{collections::BTreeSet, fmt, sync::Arc};

use kv_index::{
    chain_prefix_hash, request_prefix_hashes, ApplyError, ChainBlockMap, ChainIndexStats,
    ContentHash, GroupCap, GroupViews, OverlapScores, SequenceHash, ShardedChainIndex, StoredBlock,
    WorkerGroups, WorkerIdExhausted,
};
use smg_grand_central::engine::{overlap, CacheIndex, PeerGroups};
use smg_worker::kv_events::apply::{BlockIndex, HeldBlocks};

/// The index's own per-shard ceiling; ids are handed back when a worker is removed, so this bounds
/// workers streaming at once, not lifetime churn.
pub(crate) const CHAIN_INDEX_MAX_WORKERS: usize = 1024;

/// With one shard the sharded type is the plain chain index, with the same ids.
const CHAIN_INDEX_SHARDS: usize = 1;

/// The gateway's KV index: one per model, written by the workers' event subscriptions and read by
/// the cache-aware policy.
pub enum KvIndex {
    Chain(ChainBackend),
    #[cfg(test)]
    Reference(reference::ReferenceBackend),
}

pub struct ChainBackend {
    index: ShardedChainIndex,
    groups: GroupViews,
    peers: PeerGroups,
}

impl ChainBackend {
    fn new() -> Self {
        Self {
            index: ShardedChainIndex::new(CHAIN_INDEX_SHARDS, CHAIN_INDEX_MAX_WORKERS),
            groups: GroupViews::new(),
            peers: PeerGroups::default(),
        }
    }

    fn intern_worker(&self, worker: &str) -> Result<u32, WorkerIdExhausted> {
        self.index.intern_worker(worker)
    }

    fn worker_id(&self, worker: &str) -> Option<u32> {
        self.index.worker_id(worker)
    }

    fn apply_stored(
        &self,
        worker: u32,
        blocks: &[StoredBlock],
        parent: Option<SequenceHash>,
        held: &mut WorkerBlocks,
    ) -> Result<(), ApplyError> {
        self.index
            .apply_stored(worker, blocks, parent, held.chain())
    }

    fn apply_removed(&self, worker: u32, hashes: &[SequenceHash], held: &mut WorkerBlocks) {
        self.index.apply_removed(worker, hashes, held.chain());
    }

    fn apply_cleared(&self, worker: u32, held: &mut WorkerBlocks) {
        self.index.apply_cleared(worker, held.chain());
    }

    fn remove_worker(&self, worker: u32, held: WorkerBlocks) {
        // The blocks go ahead of the number, so a join waits for the number alone.
        let mut blocks = held.chain.unwrap_or_default();
        self.index.apply_cleared(worker, &mut blocks);
        self.peers
            .leave(worker, || self.index.remove_worker(worker, blocks));
    }

    #[inline]
    fn find_matches(&self, content_hashes: &[ContentHash], early_exit: bool) -> OverlapScores {
        self.index.find_matches(content_hashes, early_exit)
    }

    fn worker_block_count(&self, worker: u32) -> usize {
        self.index.worker_block_count(worker)
    }

    #[inline]
    fn is_empty(&self) -> bool {
        self.index.is_empty()
    }

    fn current_size(&self) -> usize {
        self.index.current_size()
    }

    fn entry_count(&self) -> usize {
        self.index.entry_count()
    }

    fn stats(&self) -> ChainIndexStats {
        self.index.stats()
    }

    fn debug_blocks(&self) -> BTreeSet<(u32, usize, ContentHash, SequenceHash)> {
        self.index.debug_blocks()
    }
}

/// One worker's share of a [`KvIndex`]: the per-worker reverse map, created the first time
/// the worker stores a block. It is only ever used with the one index its subscription
/// writes to.
#[derive(Default)]
pub struct WorkerBlocks {
    chain: Option<ChainBlockMap>,
    #[cfg(test)]
    reference: Option<reference::ReferenceBlocks>,
}

impl WorkerBlocks {
    pub fn contains_key(&self, seq_hash: SequenceHash) -> bool {
        if let Some(map) = &self.chain {
            return map.contains_key(seq_hash);
        }
        #[cfg(test)]
        if let Some(held) = &self.reference {
            return held.contains(seq_hash);
        }
        false
    }

    pub fn len(&self) -> usize {
        if let Some(map) = &self.chain {
            return map.len();
        }
        #[cfg(test)]
        if let Some(held) = &self.reference {
            return held.len();
        }
        0
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The engine's hashes of the blocks the worker holds, in no order.
    pub fn hashes(&self) -> Vec<SequenceHash> {
        if let Some(map) = &self.chain {
            return map.iter().map(|(seq_hash, _)| seq_hash).collect();
        }
        #[cfg(test)]
        if let Some(held) = &self.reference {
            return held.hashes();
        }
        Vec::new()
    }

    fn chain(&mut self) -> &mut ChainBlockMap {
        self.chain.get_or_insert_with(ChainBlockMap::default)
    }
}

impl KvIndex {
    pub fn chain() -> Self {
        Self::Chain(ChainBackend::new())
    }

    #[cfg(test)]
    pub fn reference() -> Self {
        Self::Reference(reference::ReferenceBackend::default())
    }

    pub fn name(&self) -> &'static str {
        match self {
            Self::Chain(_) => "chain",
            #[cfg(test)]
            Self::Reference(_) => "reference",
        }
    }

    pub fn intern_worker(&self, worker: &str) -> Result<u32, WorkerIdExhausted> {
        match self {
            Self::Chain(chain) => chain.intern_worker(worker),
            #[cfg(test)]
            Self::Reference(reference) => Ok(reference.intern_worker(worker)),
        }
    }

    pub fn worker_id(&self, worker: &str) -> Option<u32> {
        match self {
            Self::Chain(chain) => chain.worker_id(worker),
            #[cfg(test)]
            Self::Reference(reference) => reference.worker_id(worker),
        }
    }

    /// Store `blocks` for `worker` after `parent` (position 0 when `None`).
    pub fn apply_stored(
        &self,
        worker: u32,
        blocks: &[StoredBlock],
        parent: Option<SequenceHash>,
        held: &mut WorkerBlocks,
    ) -> Result<(), ApplyError> {
        match self {
            Self::Chain(chain) => chain.apply_stored(worker, blocks, parent, held),
            #[cfg(test)]
            Self::Reference(reference) => reference.apply_stored(worker, blocks, parent, held),
        }
    }

    pub fn apply_removed(&self, worker: u32, hashes: &[SequenceHash], held: &mut WorkerBlocks) {
        match self {
            Self::Chain(chain) => chain.apply_removed(worker, hashes, held),
            #[cfg(test)]
            Self::Reference(reference) => reference.apply_removed(worker, hashes, held),
        }
    }

    /// Forget every block of `worker`; the caller keeps the emptied state.
    pub fn apply_cleared(&self, worker: u32, held: &mut WorkerBlocks) {
        match self {
            Self::Chain(chain) => chain.apply_cleared(worker, held),
            #[cfg(test)]
            Self::Reference(reference) => reference.apply_cleared(worker, held),
        }
    }

    pub fn remove_worker(&self, worker: u32, held: WorkerBlocks) {
        self.groups().remove(worker);
        match self {
            Self::Chain(chain) => chain.remove_worker(worker, held),
            #[cfg(test)]
            Self::Reference(reference) => reference.remove_worker(worker),
        }
    }

    #[inline]
    pub fn groups(&self) -> &GroupViews {
        match self {
            Self::Chain(chain) => &chain.groups,
            #[cfg(test)]
            Self::Reference(reference) => &reference.groups,
        }
    }

    /// A holder shrunk to nothing leaves the scores; returns the holders it shrank.
    pub fn cap_by_groups(
        &self,
        content_hashes: &[ContentHash],
        block_size: usize,
        overlap: &mut OverlapScores,
    ) -> Vec<GroupCap> {
        let views = self.groups();
        if views.is_empty() {
            return Vec::new();
        }
        let table = views.read();
        let mut prefixes = Vec::new();
        let mut caps = Vec::new();
        overlap.scores.retain(|&worker, depth| {
            let Some(view) = table.view(worker) else {
                return true;
            };
            if prefixes.is_empty() {
                prefixes = request_prefix_hashes(content_hashes);
            }
            let cap = view.cap(&prefixes, *depth, block_size);
            if cap.depth < *depth {
                caps.push(GroupCap {
                    worker,
                    uncapped: *depth,
                    capped: cap.depth,
                    group: cap.by.unwrap_or(0),
                });
                *depth = cap.depth;
            }
            cap.depth > 0
        });
        caps
    }

    /// Cap `(worker, depth)` scores against active group views, reusing caller buffers.
    pub(crate) fn cap_scores_by_groups(
        &self,
        content_hashes: &[ContentHash],
        block_size: usize,
        scores: &mut Vec<(u32, u32)>,
        prefixes: &mut Vec<SequenceHash>,
        caps: &mut Vec<GroupCap>,
    ) {
        caps.clear();
        let views = self.groups();
        if views.is_empty() {
            return;
        }
        prefixes.clear();
        let table = views.read();
        scores.retain_mut(|&mut (worker, ref mut depth)| {
            let Some(view) = table.view(worker) else {
                return true;
            };
            let needed = (*depth as usize).min(content_hashes.len());
            for &content in &content_hashes[prefixes.len().min(needed)..needed] {
                let prev = prefixes.last().copied();
                let prefix =
                    prev.map_or(SequenceHash(content.0), |p| chain_prefix_hash(p, content));
                prefixes.push(prefix);
            }
            let cap = view.cap(prefixes, *depth, block_size);
            if cap.depth < *depth {
                caps.push(GroupCap {
                    worker,
                    uncapped: *depth,
                    capped: cap.depth,
                    group: cap.by.unwrap_or(0),
                });
                *depth = cap.depth;
            }
            cap.depth > 0
        });
    }

    /// Score every worker into `report` without allocating an intermediate score map.
    #[inline]
    pub(crate) fn score_into(
        &self,
        content_hashes: &[ContentHash],
        early_exit: bool,
        report: impl FnMut(u32, u32),
    ) {
        match self {
            Self::Chain(chain) => {
                chain
                    .index
                    .score_into(content_hashes, |content| content.0, early_exit, report);
            }
            #[cfg(test)]
            Self::Reference(reference) => {
                let mut report = report;
                for (worker, score) in reference.find_matches(content_hashes, early_exit).scores {
                    report(worker, score);
                }
            }
        }
    }

    /// Score every worker by how many leading blocks of the request it holds.
    #[inline]
    pub fn find_matches(&self, content_hashes: &[ContentHash], early_exit: bool) -> OverlapScores {
        match self {
            Self::Chain(chain) => chain.find_matches(content_hashes, early_exit),
            #[cfg(test)]
            Self::Reference(reference) => reference.find_matches(content_hashes, early_exit),
        }
    }

    pub fn worker_block_count(&self, worker: u32) -> usize {
        match self {
            Self::Chain(chain) => chain.worker_block_count(worker),
            #[cfg(test)]
            Self::Reference(reference) => reference.worker_block_count(worker),
        }
    }

    /// Read once per request before the lookup, so it must stay cheap.
    #[inline]
    pub fn is_empty(&self) -> bool {
        match self {
            Self::Chain(chain) => chain.is_empty(),
            #[cfg(test)]
            Self::Reference(reference) => reference.is_empty(),
        }
    }

    /// Not for the request path: see [`is_empty`](Self::is_empty).
    pub fn current_size(&self) -> usize {
        match self {
            Self::Chain(chain) => chain.current_size(),
            #[cfg(test)]
            Self::Reference(reference) => reference.current_size(),
        }
    }

    pub fn entry_count(&self) -> usize {
        match self {
            Self::Chain(chain) => chain.entry_count(),
            #[cfg(test)]
            Self::Reference(reference) => reference.entry_count(),
        }
    }

    #[cfg_attr(
        not(test),
        expect(
            clippy::unnecessary_wraps,
            reason = "the test-only reference variant has no stats"
        )
    )]
    pub fn chain_stats(&self) -> Option<ChainIndexStats> {
        match self {
            Self::Chain(chain) => Some(chain.stats()),
            #[cfg(test)]
            Self::Reference(_) => None,
        }
    }

    #[doc(hidden)]
    pub fn debug_blocks(&self) -> BTreeSet<(u32, usize, ContentHash, SequenceHash)> {
        match self {
            Self::Chain(chain) => chain.debug_blocks(),
            #[cfg(test)]
            Self::Reference(reference) => reference.blocks(),
        }
    }
}

impl BlockIndex for KvIndex {
    type Held = WorkerBlocks;

    #[inline]
    fn apply_stored(
        &self,
        worker: u32,
        blocks: &[StoredBlock],
        parent: Option<SequenceHash>,
        held: &mut WorkerBlocks,
    ) -> Result<(), ApplyError> {
        KvIndex::apply_stored(self, worker, blocks, parent, held)
    }

    #[inline]
    fn apply_removed(&self, worker: u32, hashes: &[SequenceHash], held: &mut WorkerBlocks) {
        KvIndex::apply_removed(self, worker, hashes, held);
    }

    #[inline]
    fn apply_cleared(&self, worker: u32, held: &mut WorkerBlocks) {
        KvIndex::apply_cleared(self, worker, held);
    }

    #[inline]
    fn groups(&self, worker: u32) -> Arc<WorkerGroups> {
        KvIndex::groups(self).get_or_create(worker)
    }
}

impl HeldBlocks for WorkerBlocks {
    #[inline]
    fn contains_key(&self, hash: SequenceHash) -> bool {
        WorkerBlocks::contains_key(self, hash)
    }

    #[inline]
    fn len(&self) -> usize {
        WorkerBlocks::len(self)
    }

    #[inline]
    fn hashes(&self) -> Vec<SequenceHash> {
        WorkerBlocks::hashes(self)
    }
}

impl fmt::Debug for KvIndex {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("KvIndex")
            .field("kind", &self.name())
            .field("blocks", &self.current_size())
            .finish()
    }
}

// Grand Central's capped lookup reads the chain index's one shard, whose ids are the index's own.
const _: () = assert!(CHAIN_INDEX_SHARDS == 1);

impl CacheIndex for KvIndex {
    fn worker_number(&self, address: &str) -> Option<u32> {
        self.worker_id(address)
    }

    fn peers(&self) -> Option<&PeerGroups> {
        match self {
            Self::Chain(chain) => Some(&chain.peers),
            #[cfg(test)]
            Self::Reference(_) => None,
        }
    }

    fn numbers_reused(&self) -> u64 {
        match self {
            Self::Chain(chain) => chain.index.shard(0).ids_reused(),
            #[cfg(test)]
            Self::Reference(_) => 0,
        }
    }

    fn holds_a_block(&self) -> bool {
        !self.is_empty()
    }

    fn worker_blocks(&self, number: u32) -> usize {
        self.worker_block_count(number)
    }

    fn deepest_into(
        &self,
        block_hashes: &[u64],
        block_size: u32,
        within: &[u64],
        cap: usize,
        below: &mut dyn FnMut(u32) -> u32,
        kept: &mut Vec<(u32, u32)>,
    ) {
        match self {
            Self::Chain(chain) => {
                let (index, groups) = (chain.index.shard(0), &chain.groups);
                overlap::deepest_within_groups(
                    index,
                    groups,
                    block_hashes,
                    block_size,
                    within,
                    cap,
                    below,
                    kept,
                );
            }
            #[cfg(test)]
            Self::Reference(reference) => {
                let contents: Vec<ContentHash> =
                    block_hashes.iter().map(|&hash| ContentHash(hash)).collect();
                let scores = self.find_matches(&contents, false).scores;
                overlap::deepest_of_within_groups(
                    scores,
                    &reference.groups,
                    block_hashes,
                    block_size,
                    within,
                    cap,
                    below,
                    kept,
                );
            }
        }
    }
}

#[cfg(test)]
#[path = "../../../tests/unit/policies/kv_index/index_backend/apply_tests.rs"]
mod apply_tests;

#[cfg(test)]
#[path = "../../../tests/unit/policies/kv_index/index_backend/exactness.rs"]
mod exactness;

#[cfg(test)]
#[path = "../../../tests/unit/policies/kv_index/index_backend/mock_streams.rs"]
mod mock_streams;

#[cfg(test)]
#[path = "../../../tests/unit/policies/kv_index/index_backend/reference.rs"]
mod reference;

#[cfg(test)]
#[path = "../../../tests/unit/policies/kv_index/index_backend/tests.rs"]
mod tests;
