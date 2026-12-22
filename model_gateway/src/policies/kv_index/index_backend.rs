use std::{
    cell::Cell,
    collections::BTreeSet,
    fmt,
    sync::{
        atomic::{fence, AtomicU8, Ordering},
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
// Fill shard 0 to 8 before building later shards: small fleets pay one shard (~220 KiB + arena).
const SHARD_BAND: usize = 8;
const _: () = assert!(SHARDS <= 8 && SHARD_WORKERS == 128);

thread_local! {
    static GROUP_PREFIXES: Cell<Vec<SequenceHash>> = const { Cell::new(Vec::new()) };
    static SHARD_DEEPEST: Cell<Vec<(u32, u32)>> = const { Cell::new(Vec::new()) };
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
struct Shards(Slots, Mutex<[u64; SHARDS * 2]>, AtomicU8);

impl Shards {
    fn at(&self, w: u32) -> Option<(&ChainIndex, u32)> {
        let s = w as usize / SHARD_WORKERS;
        Some((self.0.get(s)?.get()?, w % SHARD_WORKERS as u32))
    }

    fn live(&self) -> impl Iterator<Item = (usize, &ChainIndex)> {
        let iter = self.0.iter().enumerate();
        iter.filter_map(|(s, c)| Some((s, c.get()?)))
    }

    fn active(&self) -> impl Iterator<Item = (usize, &ChainIndex)> {
        let (m, iter) = (self.2.load(Ordering::Acquire), self.live());
        iter.filter(move |&(s, i)| m & (1 << s) != 0 && !i.is_empty())
    }

    fn score_into(&self, h: &[ContentHash], early: bool, mut f: impl FnMut(u32, u32)) {
        for (s, idx) in self.active() {
            let off = (s * SHARD_WORKERS) as u32;
            idx.score_into(h, |c| c.0, early, |l, d| f(off + l, d));
        }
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
            index: Shards(slots, Mutex::new([0u64; SHARDS * 2]), AtomicU8::new(0)),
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
        let c = |s: usize| (live[s * 2].count_ones() + live[s * 2 + 1].count_ones()) as usize;
        let s = (0..SHARDS)
            .filter(|&s| c(s) < SHARD_WORKERS)
            .min_by_key(|&s| (c(s) >= SHARD_BAND, if c(s) < SHARD_BAND { s } else { c(s) }))
            .ok_or(WorkerIdExhausted)?;
        let idx = self.index.0[s].get_or_init(|| ChainIndex::with_max_workers(SHARD_WORKERS));
        self.index.2.fetch_or(1u8 << s, Ordering::Release);
        let local = idx.intern_worker(worker).inspect_err(|_| {
            (c(s) == 0).then(|| self.index.2.fetch_and(!(1u8 << s), Ordering::Release));
        })?;
        let dense = (s * SHARD_WORKERS) as u32 + local;
        live[dense as usize / 64] |= 1u64 << (dense % 64);
        Ok(dense)
    }

    fn worker_id(&self, worker: &str) -> Option<u32> {
        let mut live = self.index.live();
        live.find_map(|(s, i)| i.worker_id(worker).map(|l| (s * SHARD_WORKERS) as u32 + l))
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
        if let Some((idx, local)) = self.index.at(worker) {
            let mut map = held.chain.unwrap_or_default();
            idx.apply_cleared(local, &mut map);
            let (mut live, s) = (self.index.1.lock(), worker as usize / SHARD_WORKERS);
            idx.remove_worker(local, map);
            live[worker as usize / 64] &= !(1u64 << (worker % 64));
            (live[s * 2] | live[s * 2 + 1] == 0)
                .then(|| self.index.2.fetch_and(!(1u8 << s), Ordering::Release));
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
        let found = self.index.at(worker);
        found.map_or(0, |(i, l)| i.worker_block_count(l))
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
        macro_rules! sum { (s => [$($f:ident),+]) => { self.index.live().fold(
            ChainIndexStats::default(), |mut t, (_, i)| {
                let ChainIndexStats { $($f,)+ max_partials } = i.stats();
                $(t.$f += $f;)+ t.max_partials = t.max_partials.max(max_partials); t }) }; }
        sum!(s => [runs_allocated, runs_free, runs_live, blocks_live, arena_bytes, arena_free_bytes,
            arena_chunk_bytes, header_bytes, slab_bytes, engine_conflicts, cap_refusals, runs_died,
            landing_mismatches, moved_hashes, splits_by_branch, splits_by_hole, partial_entries,
            splits_by_mid_run_store, splits_by_prefix_holders, child_entries, child_tombstones])
    }

    fn debug_blocks(&self) -> BTreeSet<(u32, usize, ContentHash, SequenceHash)> {
        let mut out = BTreeSet::new();
        for (s, i) in self.index.live() {
            let (off, b) = ((s * SHARD_WORKERS) as u32, i.debug_blocks());
            out.extend(b.into_iter().map(|(w, p, c, h)| (off + w, p, c, h)));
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
        let mut scores = overlap.scores.drain().collect();
        let caps = self.cap_scores((content_hashes, block_size), |c| c, &mut scores, true);
        overlap.scores.extend(scores);
        caps
    }

    pub(crate) fn cap_scores<T: Copy>(
        &self,
        (h, block_size): (&[T], usize),
        f: impl Fn(T) -> ContentHash,
        s: &mut Vec<(u32, u32)>,
        keep: bool,
    ) -> Vec<GroupCap> {
        let views = self.groups();
        if views.is_empty() {
            return Vec::new();
        }
        let table = views.read();
        let mut prefixes = GROUP_PREFIXES.try_with(Cell::take).unwrap_or_default();
        prefixes.clear();
        let mut caps = Vec::new();
        s.retain_mut(|&mut (worker, ref mut depth)| {
            let Some(view) = table.view(worker) else {
                return true;
            };
            let until = (*depth as usize).min(h.len());
            for &x in &h[prefixes.len().min(until)..until] {
                let (c, prev) = (f(x), prefixes.last().copied());
                prefixes.push(prev.map_or(SequenceHash(c.0), |l| chain_prefix_hash(l, c)));
            }
            let cap = view.cap(&prefixes, *depth, block_size);
            if cap.depth < *depth {
                let g = GroupCap {
                    worker,
                    uncapped: *depth,
                    capped: cap.depth,
                    group: cap.by.unwrap_or(0),
                };
                caps.extend(keep.then_some(g));
                *depth = cap.depth;
            }
            cap.depth > 0
        });
        let _ = GROUP_PREFIXES.try_with(|slot| slot.set(prefixes));
        caps
    }

    pub(crate) fn score_into(&self, h: &[ContentHash], early: bool, f: impl FnMut(u32, u32)) {
        match self {
            Self::Chain(c) => c.index.score_into(h, early, f),
            #[cfg(test)]
            Self::Reference(r) => {
                let mut f = f;
                for (w, s) in r.find_matches(h, early).scores {
                    f(w, s);
                }
            }
        }
    }

    #[cfg(feature = "test-util")]
    pub fn score_into_buf(&self, h: &[ContentHash], early: bool, out: &mut Vec<(u32, u32)>) {
        out.clear();
        self.score_into(h, early, |w, s| out.push((w, s)));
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
            Self::Chain(c) => c.index.live().map(|(_, i)| i.ids_reused()).sum(),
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
                kept.clear();
                let (h, bs) = (block_hashes, block_size as usize);
                if chain.index.2.load(Ordering::Acquire) == 0 || cap == 0 || h.is_empty() {
                    return;
                }
                let (mut no_groups, mut meta) = (chain.groups.is_empty(), [(0u32, 0u32); SHARDS]);
                let mut pool = SHARD_DEEPEST.try_with(Cell::take).unwrap_or_default();
                for _ in 0..2 {
                    pool.clear();
                    for (s, idx) in chain.index.active() {
                        let w = within.get(s * 2..).unwrap_or(&[]);
                        let m = [*w.first().unwrap_or(&0), *w.get(1).unwrap_or(&0)];
                        if (m[0] | m[1]) == 0 {
                            continue;
                        }
                        let off = (s * SHARD_WORKERS) as u32;
                        if no_groups {
                            // `ChainIndex::deepest_into` calls `below` only on its cut score, first
                            // with the exact tie count, so one walk yields both sample and weight.
                            let mut count = 0u32;
                            let mut spy = |n| (count = count.max(n), below(n)).1;
                            idx.deepest_into(h, |x| *x, w, cap, &mut spy, kept);
                            meta[s] = (kept.iter().map(|x| x.1).min().unwrap_or(0), count);
                            pool.extend(kept.drain(..).map(|(l, d)| (off + l, d)));
                        } else {
                            let hit = |l: u32| m[(l >> 6) as usize] & (1 << (l & 63)) != 0;
                            let f = |l, d| _ = hit(l).then(|| pool.push((off + l, d)));
                            idx.score_into(h, |x| *x, false, f);
                        }
                    }
                    fence(Ordering::Acquire);
                    if !no_groups || chain.groups.is_empty() {
                        break;
                    }
                    (no_groups, meta) = (false, [(0, 0); SHARDS]);
                }
                (!no_groups).then(|| self.cap_scores((h, bs), ContentHash, &mut pool, false));
                if pool.len() > cap {
                    let (top, &mut (_, cut), _) =
                        pool.select_nth_unstable_by(cap - 1, |a, b| b.1.cmp(&a.1));
                    kept.extend(top.iter().copied().filter(|x| x.1 > cut));
                    pool.retain(|x| x.1 == cut);
                }
                let room = cap - kept.len();
                if pool.len() <= room {
                    kept.extend_from_slice(&pool);
                } else {
                    pool.sort_unstable_by_key(|x| x.0 / SHARD_WORKERS as u32);
                    let (mut r, mut start, it) = ([0u32; SHARDS], [0usize; SHARDS], pool.iter());
                    it.for_each(|x| r[x.0 as usize / SHARD_WORKERS] += 1);
                    let (mut c, mut pos, multi) = (r, 0, r.iter().filter(|&&n| n > 0).count() > 1);
                    for (s, &(d, n)) in meta.iter().enumerate() {
                        (start[s], pos) = (pos, pos + r[s] as usize);
                        (multi && r[s] > 0 && pool[0].1 == d).then(|| c[s] = n.max(r[s]));
                    }
                    let mut total: u32 = c.iter().sum();
                    let mut draw = |n| if n < 2 { 0 } else { below(n).min(n - 1) };
                    for _ in 0..room {
                        let (mut k, mut s) = (draw(total), 0);
                        while s + 1 < SHARDS && k >= c[s] {
                            (k, s) = (k - c[s], s + 1);
                        }
                        let pick = if c[s] == r[s] { k } else { draw(r[s]) } as usize;
                        let (at, tail) = (start[s] + pick, pool[start[s] + r[s] as usize - 1]);
                        kept.push(std::mem::replace(&mut pool[at], tail));
                        (c[s], r[s], total) = (c[s] - 1, r[s] - 1, total - 1);
                    }
                }
                let _ = SHARD_DEEPEST.try_with(|slot| slot.set(pool));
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
