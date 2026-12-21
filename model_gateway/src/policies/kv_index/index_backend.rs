use std::{
    collections::BTreeSet,
    fmt,
    sync::{
        atomic::{AtomicU8, Ordering},
        Arc,
    },
};

#[cfg(test)]
use kv_index::request_prefix_hashes;
use kv_index::{
    chain_prefix_hash, ApplyError, ChainBlockMap, ChainIndexStats, ContentHash, GroupCap,
    GroupViews, OverlapScores, SequenceHash, ShardedChainIndex, StoredBlock, WorkerGroups,
    WorkerIdExhausted, SHARD_SHIFT,
};
use parking_lot::Mutex;
#[cfg(test)]
use smg_grand_central::engine::overlap;
use smg_grand_central::engine::CacheIndex;
use smg_worker::kv_events::apply::{BlockIndex, HeldBlocks};

/// Total per-model worker ceiling across shards; removed worker ids return to their shard.
const CHAIN_INDEX_MAX_WORKERS: usize = 1024;
const SHARDS: usize = 8;
const SHARD_WORKERS: usize = CHAIN_INDEX_MAX_WORKERS / SHARDS;
const SHARD_WORDS: usize = SHARD_WORKERS / 64;
const SHARD_BAND: usize = 8;
const _: () = assert!(CHAIN_INDEX_MAX_WORKERS == SHARDS * SHARD_WORKERS && SHARD_WORDS == 2);

thread_local! {
    static GROUP_PREFIXES: std::cell::Cell<Vec<SequenceHash>> = const { std::cell::Cell::new(Vec::new()) };
}

fn to_sharded(dense: u32) -> Option<u32> {
    let s = dense as usize / SHARD_WORKERS;
    (s < SHARDS).then(|| ((s as u32) << SHARD_SHIFT) | (dense % SHARD_WORKERS as u32))
}

fn from_sharded(id: u32) -> u32 {
    ShardedChainIndex::shard_of(id) as u32 * SHARD_WORKERS as u32 + ShardedChainIndex::local_id(id)
}

fn shard_count(live: &[u64; CHAIN_INDEX_MAX_WORKERS / 64], s: usize) -> usize {
    let b = s * SHARD_WORDS;
    (live[b].count_ones() + live[b + 1].count_ones()) as usize
}

fn pick_shard(live: &[u64; CHAIN_INDEX_MAX_WORKERS / 64]) -> Option<usize> {
    let c = |s| shard_count(live, s);
    (0..SHARDS).find(|&s| c(s) < SHARD_BAND).or_else(|| {
        (0..SHARDS)
            .filter(|&s| c(s) < SHARD_WORKERS)
            .min_by_key(|&s| c(s))
    })
}

fn shard_within(within: &[u64], s: usize) -> &[u64] {
    let b = s * SHARD_WORDS;
    within
        .get(b..(b + SHARD_WORDS).min(within.len()))
        .unwrap_or_default()
}

fn for_each_shard(mut mask: u8, mut visit: impl FnMut(usize)) {
    while mask != 0 {
        let shard = mask.trailing_zeros() as usize;
        mask &= mask - 1;
        visit(shard);
    }
}

fn keep_deepest(kept: &mut Vec<(u32, u32)>, cap: usize, below: &mut dyn FnMut(u32) -> u32) {
    if kept.len() <= cap {
        return;
    }
    let (from, until) = if kept.iter().all(|&(_, d)| d == kept[0].1) {
        (0, kept.len())
    } else {
        let (_, &mut (_, cut), _) = kept.select_nth_unstable_by(cap, |a, b| b.1.cmp(&a.1));
        let (mut from, mut until) = (0usize, 0usize);
        for at in 0..kept.len() {
            let d = kept[at].1;
            if d >= cut {
                kept.swap(at, until);
                if d > cut {
                    kept.swap(until, from);
                    from += 1;
                }
                until += 1;
            }
        }
        (from, until)
    };
    for taken in 0..cap.saturating_sub(from) {
        let left = u32::try_from(until - from - taken).unwrap_or(u32::MAX);
        let drawn = below(left).min(left - 1) as usize;
        kept.swap(from + taken, from + taken + drawn);
    }
    kept.truncate(cap);
}

struct DenseSharded {
    index: ShardedChainIndex,
    live: Mutex<[u64; CHAIN_INDEX_MAX_WORKERS / 64]>,
    active: AtomicU8,
}

impl DenseSharded {
    fn new() -> Self {
        Self {
            index: ShardedChainIndex::new(SHARDS, SHARD_WORKERS),
            live: Mutex::new([0u64; CHAIN_INDEX_MAX_WORKERS / 64]),
            active: AtomicU8::new(0),
        }
    }

    fn intern_worker(&self, worker: &str) -> Result<u32, WorkerIdExhausted> {
        if let Some(id) = self.worker_id(worker) {
            return Ok(id);
        }
        let mut live = self.live.lock();
        if let Some(id) = self.worker_id(worker) {
            return Ok(id);
        }
        let s = pick_shard(&live).ok_or(WorkerIdExhausted)?;
        self.active.fetch_or(1u8 << s, Ordering::Release);
        let id = self.index.intern_worker_in(s, worker).inspect_err(|_| {
            if shard_count(&live, s) == 0 {
                self.active.fetch_and(!(1u8 << s), Ordering::Release);
            }
        })?;
        let dense = from_sharded(id);
        live[dense as usize / 64] |= 1u64 << (dense % 64);
        Ok(dense)
    }

    fn worker_id(&self, worker: &str) -> Option<u32> {
        self.index.worker_id(worker).map(from_sharded)
    }

    fn apply_stored(
        &self,
        w: u32,
        blocks: &[StoredBlock],
        parent: Option<SequenceHash>,
        map: &mut ChainBlockMap,
    ) -> Result<(), ApplyError> {
        let id = to_sharded(w).ok_or(ApplyError::WorkerNotTracked)?;
        self.index.apply_stored(id, blocks, parent, map)
    }

    fn apply_removed(&self, worker: u32, hashes: &[SequenceHash], map: &mut ChainBlockMap) {
        if let Some(id) = to_sharded(worker) {
            self.index.apply_removed(id, hashes, map);
        }
    }

    fn apply_cleared(&self, worker: u32, map: &mut ChainBlockMap) {
        if let Some(id) = to_sharded(worker) {
            self.index.apply_cleared(id, map);
        }
    }

    fn remove_worker(&self, worker: u32, mut map: ChainBlockMap) {
        let Some(id) = to_sharded(worker) else {
            return;
        };
        self.index.apply_cleared(id, &mut map);
        let mut live = self.live.lock();
        self.index.remove_worker(id, map);
        live[worker as usize / 64] &= !(1u64 << (worker % 64));
        let s = worker as usize / SHARD_WORKERS;
        if shard_count(&live, s) == 0 {
            self.active.fetch_and(!(1u8 << s), Ordering::Release);
        }
    }

    fn score_into(&self, hashes: &[ContentHash], early: bool, mut report: impl FnMut(u32, u32)) {
        for_each_shard(self.active.load(Ordering::Acquire), |s| {
            let (idx, off) = (self.index.shard(s), (s * SHARD_WORKERS) as u32);
            idx.score_into(hashes, |c| c.0, early, |l, d| report(off + l, d));
        });
    }

    fn collect_deepest(
        &self,
        hashes: &[u64],
        within: &[u64],
        cap: usize,
        no_groups: bool,
        below: &mut dyn FnMut(u32) -> u32,
        kept: &mut Vec<(u32, u32)>,
    ) -> bool {
        let mut mask = 0u8;
        for_each_shard(self.active.load(Ordering::Acquire), |s| {
            if shard_within(within, s).iter().any(|&v| v != 0) && !self.index.shard(s).is_empty() {
                mask |= 1u8 << s;
            }
        });
        if mask == 0 || cap == 0 || hashes.is_empty() {
            kept.clear();
            return true;
        }
        if mask.count_ones() == 1 && no_groups {
            let s = mask.trailing_zeros() as usize;
            let (idx, w) = (self.index.shard(s), shard_within(within, s));
            idx.deepest_into(hashes, |h| *h, w, cap, below, kept);
            let off = (s * SHARD_WORKERS) as u32;
            if off != 0 {
                kept.iter_mut().for_each(|(w, _)| *w += off);
            }
            return true;
        }
        kept.clear();
        for_each_shard(mask, |s| {
            let (idx, w) = (self.index.shard(s), shard_within(within, s));
            let off = (s * SHARD_WORKERS) as u32;
            idx.score_into(
                hashes,
                |h| *h,
                false,
                |l, d| {
                    let bit = 1u64 << (l % 64);
                    if w.get(l as usize / 64).is_some_and(|v| v & bit != 0) {
                        kept.push((off + l, d));
                    }
                },
            );
        });
        false
    }

    fn worker_block_count(&self, worker: u32) -> usize {
        to_sharded(worker).map_or(0, |id| self.index.worker_block_count(id))
    }

    fn ids_reused(&self) -> u64 {
        (0..SHARDS).map(|s| self.index.shard(s).ids_reused()).sum()
    }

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
        let blocks = self.index.debug_blocks().into_iter();
        blocks
            .map(|(w, p, c, s)| (from_sharded(w), p, c, s))
            .collect()
    }
}

/// The gateway's KV index: one per model, written by the workers' event subscriptions and read by
/// the cache-aware policy.
pub enum KvIndex {
    Chain(ChainBackend),
    #[cfg(test)]
    Reference(reference::ReferenceBackend),
}

pub struct ChainBackend {
    index: DenseSharded,
    groups: GroupViews,
}

impl ChainBackend {
    fn new() -> Self {
        Self {
            index: DenseSharded::new(),
            groups: GroupViews::new(),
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
        self.index
            .remove_worker(worker, held.chain.unwrap_or_default());
    }

    #[inline]
    fn find_matches(&self, content_hashes: &[ContentHash], early_exit: bool) -> OverlapScores {
        let mut out = OverlapScores::default();
        self.index.score_into(content_hashes, early_exit, |w, s| {
            out.scores.insert(w, s);
        });
        out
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
        let mut scores: Vec<(u32, u32)> = overlap.scores.drain().collect();
        let caps = self.cap_scores_by_groups(content_hashes, |c| c, block_size, &mut scores);
        overlap.scores.extend(scores);
        caps
    }

    pub(crate) fn cap_scores_by_groups<T: Copy>(
        &self,
        hashes: &[T],
        hash_of: impl Fn(T) -> ContentHash,
        block_size: usize,
        scores: &mut Vec<(u32, u32)>,
    ) -> Vec<GroupCap> {
        let views = self.groups();
        if views.is_empty() {
            return Vec::new();
        }
        let table = views.read();
        let mut prefixes = GROUP_PREFIXES
            .try_with(std::cell::Cell::take)
            .unwrap_or_default();
        prefixes.clear();
        let mut caps = Vec::new();
        scores.retain_mut(|&mut (worker, ref mut depth)| {
            let Some(view) = table.view(worker) else {
                return true;
            };
            let until = (*depth as usize).min(hashes.len());
            for &item in hashes.get(prefixes.len()..until).unwrap_or_default() {
                let c = hash_of(item);
                let next = prefixes
                    .last()
                    .map_or(SequenceHash(c.0), |&p| chain_prefix_hash(p, c));
                prefixes.push(next);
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
        let _ = GROUP_PREFIXES.try_with(|slot| slot.set(prefixes));
        caps
    }

    #[inline]
    pub(crate) fn score_into(
        &self,
        content_hashes: &[ContentHash],
        early_exit: bool,
        report: impl FnMut(u32, u32),
    ) {
        match self {
            Self::Chain(chain) => chain.index.score_into(content_hashes, early_exit, report),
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

impl CacheIndex for KvIndex {
    fn worker_number(&self, address: &str) -> Option<u32> {
        self.worker_id(address)
    }

    fn numbers_reused(&self) -> u64 {
        match self {
            Self::Chain(chain) => chain.index.ids_reused(),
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
                let empty = chain.groups.is_empty();
                let (h, bs) = (block_hashes, block_size as usize);
                if !chain
                    .index
                    .collect_deepest(h, within, cap, empty, below, kept)
                {
                    let _ = self.cap_scores_by_groups(h, ContentHash, bs, kept);
                    keep_deepest(kept, cap, below);
                }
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
