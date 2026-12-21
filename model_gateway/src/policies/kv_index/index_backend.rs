use std::{
    cell::Cell,
    collections::BTreeSet,
    fmt,
    sync::{
        atomic::{AtomicU8, Ordering},
        Arc, OnceLock,
    },
};

use kv_index::{
    chain_prefix_hash, ApplyError, ChainBlockMap, ChainIndex, ChainIndexStats, ContentHash,
    GroupCap, GroupViews, OverlapScores, SequenceHash, StoredBlock, WorkerGroups,
    WorkerIdExhausted,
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
const MAX_WORDS: usize = CHAIN_INDEX_MAX_WORKERS / 64;
// Fill shard 0 to 8 before building later shards: small fleets pay one shard (~220 KiB + arena).
const SHARD_BAND: usize = 8;
const _: () = assert!(SHARDS <= 8 && SHARD_WORDS == 2 && SHARDS * 128 == CHAIN_INDEX_MAX_WORKERS);

thread_local! {
    static GROUP_PREFIXES: Cell<Vec<SequenceHash>> = const { Cell::new(Vec::new()) };
}

fn shard_count(live: &[u64; MAX_WORDS], s: usize) -> usize {
    (live[s * SHARD_WORDS].count_ones() + live[s * SHARD_WORDS + 1].count_ones()) as usize
}

fn within_s(within: &[u64], s: usize) -> &[u64] {
    &within[(s * SHARD_WORDS).min(within.len())..(s * SHARD_WORDS + SHARD_WORDS).min(within.len())]
}

fn prefixes_to<T: Copy>(p: &mut Vec<SequenceHash>, h: &[T], f: impl Fn(T) -> ContentHash, d: u32) {
    let until = (d as usize).min(h.len());
    for &item in &h[p.len().min(until)..until] {
        let (c, prev) = (f(item), p.last().copied());
        p.push(prev.map_or(SequenceHash(c.0), |l| chain_prefix_hash(l, c)));
    }
}

// Once `kept` fills it holds only holders > `cut`, `bits` every holder at `cut`, and
// `kept.len() + count >= cap`; deeper fills drop old ties and `finish` only draws from `bits`.
#[derive(Default)]
struct TopCap {
    cut: u32,
    count: u32,
    bits: [u64; MAX_WORDS],
}

impl TopCap {
    fn add(&mut self, w: u32) {
        let (slot, bit) = (&mut self.bits[w as usize / 64], 1u64 << (w % 64));
        self.count += u32::from(*slot & bit == 0);
        *slot |= bit;
    }

    fn push(&mut self, kept: &mut Vec<(u32, u32)>, cap: usize, w: u32, d: u32) {
        if d <= self.cut {
            if d > 0 && d == self.cut {
                self.add(w);
            }
            return;
        }
        kept.push((w, d));
        if kept.len() == cap {
            let cut = kept.iter().map(|&(_, depth)| depth).min().unwrap_or(0);
            (self.cut, self.count, self.bits) = (cut, 0, [0; MAX_WORDS]);
            for (id, _) in kept.extract_if(.., |&mut (_, depth)| depth == cut) {
                self.add(id);
            }
        }
    }

    fn finish(mut self, kept: &mut Vec<(u32, u32)>, cap: usize, below: &mut dyn FnMut(u32) -> u32) {
        let room = cap.saturating_sub(kept.len());
        let draw = self.count as usize > room;
        for _ in 0..room.min(self.count as usize) {
            let mut nth = if draw { below(self.count) } else { 0 }.min(self.count - 1);
            for (i, word) in self.bits.iter_mut().enumerate() {
                let ones = word.count_ones();
                if nth < ones {
                    let bit = (0..nth).fold(*word, |r, _| r & (r - 1)).trailing_zeros();
                    *word &= !(1u64 << bit);
                    kept.push(((i * 64) as u32 + bit, self.cut));
                    self.count -= 1;
                    break;
                }
                nth -= ones;
            }
        }
    }
}

/// The gateway's KV index: one per model, written by the workers' event subscriptions and read by
/// the cache-aware policy.
pub enum KvIndex {
    Chain(ChainBackend),
    #[cfg(test)]
    Reference(reference::ReferenceBackend),
}

type Slots = Box<[OnceLock<ChainIndex>; SHARDS]>;
// Intern/removal serialize under `live` (.1), mirroring shard registries. Shard 0 is eager; shards
// 1..7 build under `live` before setting their `active` (.2) bit and clear it after last removal.
struct Shards(Slots, Mutex<[u64; MAX_WORDS]>, AtomicU8);

impl Shards {
    fn at(&self, w: u32) -> Option<(&ChainIndex, u32)> {
        let s = w as usize / SHARD_WORKERS;
        Some((self.0.get(s)?.get()?, w % SHARD_WORKERS as u32))
    }

    fn live(&self) -> impl Iterator<Item = (usize, &ChainIndex)> {
        let iter = self.0.iter().enumerate();
        iter.filter_map(|(s, c)| Some((s, c.get()?)))
    }

    fn for_active(&self, mut mask: u8, mut visit: impl FnMut(usize, &ChainIndex)) {
        while mask != 0 {
            let s = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            if let Some(idx) = self.0[s].get() {
                visit(s, idx);
            }
        }
    }

    fn score_into(&self, hashes: &[ContentHash], early: bool, mut report: impl FnMut(u32, u32)) {
        self.for_active(self.2.load(Ordering::Acquire), |s, idx| {
            let off = (s * SHARD_WORKERS) as u32;
            idx.score_into(hashes, |c| c.0, early, |l, d| report(off + l, d));
        });
    }

    fn ids_reused(&self) -> u64 {
        self.live().map(|(_, i)| i.ids_reused()).sum()
    }

    fn deepest_into(
        &self,
        groups: &GroupViews,
        (hashes, bs): (&[u64], usize),
        (within, cap): (&[u64], usize),
        below: &mut dyn FnMut(u32) -> u32,
        kept: &mut Vec<(u32, u32)>,
    ) {
        kept.clear();
        let mut mask = 0u8;
        self.for_active(self.2.load(Ordering::Acquire), |s, idx| {
            mask |= u8::from(within_s(within, s).iter().any(|&v| v != 0) && !idx.is_empty()) << s;
        });
        if mask == 0 || cap == 0 || hashes.is_empty() {
            return;
        }
        let no_groups = groups.is_empty();
        if mask.count_ones() == 1 && no_groups {
            self.for_active(mask, |s, idx| {
                let (w, off) = (within_s(within, s), (s * SHARD_WORKERS) as u32);
                idx.deepest_into(hashes, |h| *h, w, cap, &mut *below, kept);
                kept.iter_mut().for_each(|(w, _)| *w += off);
            });
            return;
        }
        let (table, mut top) = ((!no_groups).then(|| groups.read()), TopCap::default());
        let mut prefixes = GROUP_PREFIXES.try_with(Cell::take).unwrap_or_default();
        prefixes.clear();
        self.for_active(mask, |s, idx| {
            let (w, off) = (within_s(within, s), (s * SHARD_WORKERS) as u32);
            let (w0, w1) = (*w.first().unwrap_or(&0), *w.get(1).unwrap_or(&0));
            let report = |l, mut d| {
                if (if l < 64 { w0 } else { w1 }) & (1u64 << (l & 63)) == 0 || d < top.cut {
                    return;
                }
                if let Some(v) = table.as_ref().and_then(|t| t.view(off + l)) {
                    prefixes_to(&mut prefixes, hashes, ContentHash, d);
                    d = v.cap(&prefixes, d, bs).depth;
                }
                top.push(kept, cap, off + l, d);
            };
            idx.score_into(hashes, |h| *h, false, report);
        });
        drop(table);
        let _ = GROUP_PREFIXES.try_with(|slot| slot.set(prefixes));
        top.finish(kept, cap, below);
    }
}

pub struct ChainBackend {
    index: Shards,
    groups: GroupViews,
}

impl ChainBackend {
    fn new() -> Self {
        let slots = Box::new([const { OnceLock::new() }; SHARDS]);
        let _ = slots[0].set(ChainIndex::with_max_workers(SHARD_WORKERS));
        Self {
            index: Shards(slots, Mutex::new([0u64; MAX_WORDS]), AtomicU8::new(0)),
            groups: GroupViews::new(),
        }
    }

    fn intern_worker(&self, worker: &str) -> Result<u32, WorkerIdExhausted> {
        if let Some(id) = self.worker_id(worker) {
            return Ok(id);
        }
        let mut live = self.index.1.lock();
        if let Some(id) = self.worker_id(worker) {
            return Ok(id);
        }
        let c = |s| shard_count(&live, s);
        let s = (0..SHARDS)
            .filter(|&s| c(s) < SHARD_WORKERS)
            .min_by_key(|&s| (c(s) >= SHARD_BAND, if c(s) < SHARD_BAND { s } else { c(s) }))
            .ok_or(WorkerIdExhausted)?;
        let idx = self.index.0[s].get_or_init(|| ChainIndex::with_max_workers(SHARD_WORKERS));
        self.index.2.fetch_or(1u8 << s, Ordering::Release);
        let local = idx.intern_worker(worker).inspect_err(|_| {
            if shard_count(&live, s) == 0 {
                self.index.2.fetch_and(!(1u8 << s), Ordering::Release);
            }
        })?;
        let dense = (s * SHARD_WORKERS) as u32 + local;
        live[dense as usize / 64] |= 1u64 << (dense % 64);
        Ok(dense)
    }

    fn worker_id(&self, worker: &str) -> Option<u32> {
        self.index
            .live()
            .find_map(|(s, i)| i.worker_id(worker).map(|l| (s * SHARD_WORKERS) as u32 + l))
    }

    fn apply_stored(
        &self,
        worker: u32,
        blocks: &[StoredBlock],
        parent: Option<SequenceHash>,
        held: &mut WorkerBlocks,
    ) -> Result<(), ApplyError> {
        let (idx, l) = self.index.at(worker).ok_or(ApplyError::WorkerNotTracked)?;
        idx.apply_stored(l, blocks, parent, held.chain())
    }

    fn apply_removed(&self, worker: u32, hashes: &[SequenceHash], held: &mut WorkerBlocks) {
        if let Some((idx, l)) = self.index.at(worker) {
            idx.apply_removed(l, hashes, held.chain());
        }
    }

    fn apply_cleared(&self, worker: u32, held: &mut WorkerBlocks) {
        if let Some((idx, l)) = self.index.at(worker) {
            idx.apply_cleared(l, held.chain());
        }
    }

    fn remove_worker(&self, worker: u32, held: WorkerBlocks) {
        let Some((idx, local)) = self.index.at(worker) else {
            return;
        };
        let mut map = held.chain.unwrap_or_default();
        idx.apply_cleared(local, &mut map);
        let mut live = self.index.1.lock();
        idx.remove_worker(local, map);
        live[worker as usize / 64] &= !(1u64 << (worker % 64));
        let s = worker as usize / SHARD_WORKERS;
        if shard_count(&live, s) == 0 {
            self.index.2.fetch_and(!(1u8 << s), Ordering::Release);
        }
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
        self.index
            .at(worker)
            .map_or(0, |(i, l)| i.worker_block_count(l))
    }

    #[inline]
    fn is_empty(&self) -> bool {
        self.index.live().all(|(_, i)| i.is_empty())
    }

    fn current_size(&self) -> usize {
        self.index.live().map(|(_, i)| i.current_size()).sum()
    }

    fn entry_count(&self) -> usize {
        self.index.live().map(|(_, i)| i.entry_count()).sum()
    }

    fn stats(&self) -> ChainIndexStats {
        let mut t = ChainIndexStats::default();
        macro_rules! add {
            (sum => [$($f:ident),+]) => {
                for (_, idx) in self.index.live() {
                    let ChainIndexStats { $($f,)+ max_partials } = idx.stats();
                    $(t.$f += $f;)+
                    t.max_partials = t.max_partials.max(max_partials);
                }
            };
        }
        add!(sum => [
            runs_allocated, runs_free, runs_live, blocks_live, arena_bytes, arena_free_bytes,
            arena_chunk_bytes, header_bytes, slab_bytes, engine_conflicts, cap_refusals,
            landing_mismatches, moved_hashes, splits_by_branch, splits_by_hole,
            splits_by_mid_run_store, splits_by_prefix_holders, runs_died, partial_entries,
            child_entries, child_tombstones
        ]);
        t
    }

    fn debug_blocks(&self) -> BTreeSet<(u32, usize, ContentHash, SequenceHash)> {
        let mut out = BTreeSet::new();
        for (s, i) in self.index.live() {
            for (w, p, c, h) in i.debug_blocks() {
                out.insert(((s * SHARD_WORKERS) as u32 + w, p, c, h));
            }
        }
        out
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
        let caps = self.cap_scores_by_groups(content_hashes, block_size, &mut scores);
        overlap.scores.extend(scores);
        caps
    }

    pub(crate) fn cap_scores_by_groups(
        &self,
        hashes: &[ContentHash],
        block_size: usize,
        scores: &mut Vec<(u32, u32)>,
    ) -> Vec<GroupCap> {
        let views = self.groups();
        if views.is_empty() {
            return Vec::new();
        }
        let table = views.read();
        let mut prefixes = GROUP_PREFIXES.try_with(Cell::take).unwrap_or_default();
        prefixes.clear();
        let mut caps = Vec::new();
        scores.retain_mut(|&mut (worker, ref mut depth)| {
            let Some(view) = table.view(worker) else {
                return true;
            };
            prefixes_to(&mut prefixes, hashes, |c| c, *depth);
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
    pub(crate) fn score_into(&self, h: &[ContentHash], early: bool, f: impl FnMut(u32, u32)) {
        match self {
            Self::Chain(chain) => chain.index.score_into(h, early, f),
            #[cfg(test)]
            Self::Reference(r) => {
                let mut f = f;
                for (w, s) in r.find_matches(h, early).scores {
                    f(w, s);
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
            Self::Chain(c) => {
                let (r, w) = ((block_hashes, block_size as usize), (within, cap));
                c.index.deepest_into(&c.groups, r, w, below, kept);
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
