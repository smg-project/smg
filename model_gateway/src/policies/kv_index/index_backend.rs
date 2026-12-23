use std::{
    cell::Cell,
    collections::BTreeSet,
    fmt,
    sync::{
        atomic::{fence, AtomicU8, Ordering},
        Arc,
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
const _: () = assert!(SHARDS == 8 && SHARD_WORKERS == 128);

// Bit 31 tags holders already capped on an earlier retry; `cap_in` skips them because recapping
// from a capped depth scans fewer checkpoints and can drop a holder.
const DONE: u32 = 1 << 31;
type Pairs = Vec<(u32, u32)>;
thread_local! {
    static BUF: Cell<([Pairs; 3], Vec<SequenceHash>)> =
        const { Cell::new(([Vec::new(), Vec::new(), Vec::new()], Vec::new())) };
}

#[cfg(test)]
#[derive(Clone, Copy, Default)]
struct DeepestStats {
    rounds: usize,
    shard_candidates: usize,
    cap_visits: usize,
    prefix_hashes: usize,
    peak_pool: usize,
    peak_done: usize,
    peak_p: usize,
}

#[cfg(test)]
thread_local! {
    static DEEPEST_STATS: Cell<DeepestStats> = const {
        Cell::new(DeepestStats {
            rounds: 0,
            shard_candidates: 0,
            cap_visits: 0,
            prefix_hashes: 0,
            peak_pool: 0,
            peak_done: 0,
            peak_p: 0,
        })
    };
}

#[cfg(test)]
fn note_stat(f: impl FnOnce(&mut DeepestStats)) {
    DEEPEST_STATS.with(|cell| {
        let mut s = cell.get();
        f(&mut s);
        cell.set(s);
    });
}

fn extend<T: Copy>(q: &mut Vec<SequenceHash>, h: &[T], d: u32, f: impl Fn(T) -> ContentHash) {
    for &x in &h[q.len()..(d as usize).min(h.len()).max(q.len())] {
        let (c, prev) = (f(x), q.last().copied());
        q.push(prev.map_or(SequenceHash(c.0), |l| chain_prefix_hash(l, c)));
        #[cfg(test)]
        note_stat(|st| st.prefix_hashes += 1);
    }
}

fn take_bit(b: &mut [u64; 16], mut k: u32) -> u32 {
    for (i, w) in b.iter_mut().enumerate() {
        let n = w.count_ones();
        if k < n {
            let mut x = *w;
            (0..k).for_each(|_| x &= x - 1);
            let bit = x.trailing_zeros();
            return (*w &= !(1u64 << bit), (i * 64) as u32 + bit).1;
        }
        k -= n;
    }
    0
}

fn push_done(dn: &mut Pairs, bm: &mut [u64; 16], fl: &mut (u32, u32), cap: usize, w: u32, d: u32) {
    let (wi, bit) = ((w & !DONE) as usize / 64, 1u64 << (w % 64));
    if d == fl.0 && d > 0 {
        (bm[wi], fl.1) = (bm[wi] | bit, fl.1 + 1);
    } else if d > fl.0 && cap == 1 {
        (*fl, *bm) = ((d, 1), [0; 16]);
        bm[wi] = bit;
    } else if d > fl.0 {
        dn.push((w, d));
        #[cfg(test)]
        note_stat(|st| st.peak_done = st.peak_done.max(dn.len()));
        if dn.len() == cap {
            (*fl, *bm) = ((dn.iter().fold(!0, |a, x| a.min(x.1)), 0), [0; 16]);
            dn.retain(|&(x, s)| {
                let i = (x & !DONE) as usize / 64;
                if s == fl.0 {
                    (bm[i], fl.1) = (bm[i] | (1 << (x % 64)), fl.1 + 1);
                }
                s > fl.0
            });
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

type Slots = Box<[std::sync::OnceLock<ChainIndex>; SHARDS]>;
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

    fn score_into(&self, h: &[ContentHash], e: bool, mut f: impl FnMut(u32, u32)) {
        for (s, i) in self.active() {
            i.score_into(h, |c| c.0, e, |l, d| f((s * SHARD_WORKERS) as u32 + l, d));
        }
    }

    fn count_at(&self, s: usize, h: &[u64], m: &[u64], cut: u32) -> u32 {
        let mut c = 0u32;
        if let Some(i) = self.0[s].get() {
            let mut f =
                |l: u32, d| c += u32::from(d == cut && (m[l as usize / 64] >> (l % 64)) & 1 != 0);
            i.score_into(h, |x| *x, false, &mut f);
        }
        c
    }
}

pub struct ChainBackend {
    index: Shards,
    groups: GroupViews,
}

impl ChainBackend {
    fn new() -> Self {
        let slots = Box::new([const { std::sync::OnceLock::new() }; SHARDS]);
        let _ = slots[0].set(ChainIndex::with_max_workers(SHARD_WORKERS));
        Self {
            index: Shards(slots, Mutex::new([0u64; SHARDS * 2]), AtomicU8::new(0)),
            groups: GroupViews::new(),
        }
    }

    fn intern_worker(&self, worker: &str) -> Result<u32, WorkerIdExhausted> {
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
        (live[dense as usize / 64] |= 1u64 << (dense % 64), Ok(dense)).1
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
        let at = self.index.at(worker);
        let _ = at.inspect(|&(i, l)| i.apply_removed(l, hashes, held.chain()));
    }

    fn apply_cleared(&self, worker: u32, held: &mut WorkerBlocks) {
        let at = self.index.at(worker);
        let _ = at.inspect(|&(i, l)| i.apply_cleared(l, held.chain()));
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
        let (mut out, h, e) = (OverlapScores::default(), content_hashes, early_exit);
        let f = |w, s| _ = out.scores.insert(w, s);
        (self.index.score_into(h, e, f), out).1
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
        let (mut s, mut c, h) = (overlap.scores.drain().collect(), Vec::new(), content_hashes);
        self.cap_in((h, block_size, |x| x), (&mut vec![], &mut s), |g| c.push(g));
        (overlap.scores.extend(s), c).1
    }

    pub(crate) fn cap_in<T: Copy>(
        &self,
        (h, block_size, f): (&[T], usize, impl Fn(T) -> ContentHash),
        (prefixes, s): (&mut Vec<SequenceHash>, &mut Pairs),
        mut on_cap: impl FnMut(GroupCap),
    ) {
        let views = self.groups();
        if views.is_empty() {
            return;
        }
        let table = views.read();
        s.retain_mut(|&mut (worker, ref mut depth)| {
            let Some(Some(view)) = (worker & DONE == 0).then(|| table.view(worker)) else {
                return true;
            };
            extend(prefixes, h, *depth, &f);
            #[cfg(test)]
            note_stat(|st| st.cap_visits += 1);
            let cap = view.cap(prefixes, *depth, block_size);
            if cap.depth < *depth {
                on_cap(GroupCap {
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
        let chain = match self {
            Self::Chain(chain) => chain,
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
                return;
            }
        };
        let (h, bs) = (block_hashes, block_size as usize);
        if chain.index.2.load(Ordering::Acquire) == 0 || cap == 0 || h.is_empty() {
            return kept.clear();
        }
        #[cfg(test)]
        DEEPEST_STATS.set(DeepestStats::default());
        let (mut u, mut bm, mut fl) = ([0u64; 16], [0u64; 16], (0u32, 0u32));
        u[..within.len().min(16)].copy_from_slice(&within[..within.len().min(16)]);
        let ([mut v, mut dn, mut p], mut q) = BUF.try_with(Cell::take).unwrap_or_default();
        for round in 0..3u8 {
            #[cfg(test)]
            note_stat(|st| st.rounds += 1);
            let (mut meta, ()) = ([(0u32, 0u32); SHARDS + 1], v.clear());
            if round == 2 {
                // Two capped draws mean the top tier is shrinking; stream remaining workers once
                // under the group read lock, pruning raw depths below `fl.0`.
                let table = self.groups().read();
                for (s, idx) in chain.index.active() {
                    if u[s * 2] | u[s * 2 + 1] != 0 {
                        let off = (s * SHARD_WORKERS) as u32;
                        let mut visit = |l: u32, raw: u32| {
                            let (w, wi, bit) = (off + l, s * 2 + l as usize / 64, 1u64 << (l % 64));
                            if u[wi] & bit == 0 || (u[wi] &= !bit, raw < fl.0).1 {
                                return;
                            }
                            let d = table.view(w).map_or(raw, |view| {
                                extend(&mut q, h, raw, ContentHash);
                                #[cfg(test)]
                                note_stat(|st| st.cap_visits += 1);
                                view.cap(&q, raw, bs).depth
                            });
                            push_done(&mut dn, &mut bm, &mut fl, cap, w, d);
                        };
                        idx.score_into(h, |x| *x, false, &mut visit);
                    }
                }
            } else {
                for (s, idx) in chain.index.active() {
                    let (m, off) = (&u[s * 2..s * 2 + 2], (s * SHARD_WORKERS) as u32);
                    let (mut first, n) = (0u32, cap.min(128) * usize::from(m[0] | m[1] != 0));
                    let mut spy = |k| ((first == 0).then(|| first = k), below(k)).1;
                    idx.deepest_into(h, |x| *x, m, n, &mut spy, &mut p);
                    #[cfg(test)]
                    note_stat(|st| {
                        st.shard_candidates += p.len();
                        st.peak_p = st.peak_p.max(p.len());
                    });
                    if p.len() == n && first > 0 {
                        // `Deepest::push`'s first draw is <= `n + 1`; higher proves `finish`.
                        let w = [u32::MAX, first][usize::from(first > n as u32 + 1)];
                        meta[s] = (p.iter().map(|x| x.1).min().unwrap_or(0), w);
                    }
                    v.extend(p.drain(..).map(|(l, d)| (off + l, d)));
                }
            }
            let ((), ()) = (kept.clear(), v.extend_from_slice(&dn));
            #[cfg(test)]
            note_stat(|st| {
                st.peak_pool = st.peak_pool.max(v.len());
                st.peak_done = st.peak_done.max(dn.len());
            });
            let ex = fl.1 * u32::from(v.iter().filter(|x| x.1 > fl.0).count() < cap);
            let mut cut = fl.0 * u32::from(ex > 0);
            if ex == 0 && v.len() > cap {
                cut = v.select_nth_unstable_by(cap - 1, |a, b| b.1.cmp(&a.1)).1 .1;
            }
            kept.extend(v.iter().copied().filter(|x| x.1 > cut));
            let (room, mut r, mut st) = (cap - kept.len(), [0u32; 9], [0usize; 9]);
            v.retain(|x| x.1 == cut && (r[(x.0 as usize >> 7).min(8)] += 1, true).1);
            v.sort_unstable_by_key(|x| x.0);
            let (mut c, mut pos, mut b) = (r, 0, bm);
            let m = v.len() + ex as usize > room && !r.contains(&(v.len() as u32 + ex));
            for (s, &(d, n)) in meta.iter().enumerate() {
                (st[s], pos, c[SHARDS]) = (pos, pos + r[s] as usize, r[SHARDS].max(ex));
                if s < SHARDS && m && r[s] > 0 && cut == d {
                    let g = |s| chain.index.count_at(s, h, &u[s * 2..], cut);
                    c[s] = (if n < u32::MAX { n } else { g(s) }).max(r[s]);
                }
            }
            let mut tot: u32 = c.iter().sum();
            let mut draw = |n| if n < 2 { 0 } else { below(n).min(n - 1) };
            for rem in (1..=room.min(tot as usize)).rev() {
                let (mut k, mut s) = (draw(tot * u32::from(tot as usize > rem)), 0);
                while s < SHARDS && k >= c[s] {
                    (k, s) = (k - c[s], s + 1);
                }
                kept.push(if s == SHARDS && ex > 0 {
                    (take_bit(&mut b, k) | DONE, fl.0)
                } else {
                    let at = st[s] + if c[s] == r[s] { k } else { draw(r[s]) } as usize;
                    let tl = v[st[s] + r[s] as usize - 1];
                    std::mem::replace(&mut v[at], tl)
                });
                (c[s], r[s], tot) = (c[s] - 1, r[s].saturating_sub(1), tot - 1);
            }
            if round == 2 {
                break;
            }
            // A view is made before the stores it caps: after this fence, a view behind
            // any store a walk saw shows in `is_empty`, and the walks rerun capped.
            fence(Ordering::Acquire);
            let (full, mut hit) = (kept.len() == cap, false);
            self.cap_in((h, bs, ContentHash), (&mut q, kept), |g| {
                let (j, d) = (g.worker as usize, g.capped);
                (hit, u[j / 64]) = (true, u[j / 64] & !(1 << (j % 64)));
                push_done(&mut dn, &mut bm, &mut fl, cap, g.worker | DONE, d);
            });
            if !full || !hit {
                break;
            }
        }
        kept.iter_mut().for_each(|x| x.0 &= !DONE);
        let _ = BUF.try_with(|s| (dn.clear(), q.clear(), s.set(([v, dn, p], q))));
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
