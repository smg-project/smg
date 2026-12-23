//! What a decision reads of the prompts its workers hold, from the gateway's own data. No decision
//! holds a lock across its stages.

mod list_rows;

use std::{
    cell::{Cell, OnceCell, RefCell},
    fmt, mem,
    rc::Rc,
    sync::{
        atomic::{AtomicBool, AtomicU64, AtomicU8, AtomicUsize, Ordering},
        Arc, OnceLock,
    },
    time::{Duration, Instant},
};

use arc_swap::ArcSwapOption;
use kv_index::{
    chain_prefix_hash, hash_token_head, live_holders_in, record_in, salt::content_hash_with_seed,
    ChainIndex, ContentHash, GroupViews, PlacementMap, SequenceHash, TenantId, TokenTree,
    Tree as StringTree,
};
use parking_lot::{Mutex, RwLock, RwLockWriteGuard};
use rustc_hash::{FxHashMap, FxHashSet};
use smg_worker::identity::basic::Worker;
#[cfg(feature = "follower")]
use smg_worker::UNKNOWN_MODEL_ID;

use self::list_rows::{ListRows, RowsByAddress, RowsById};
use crate::{
    document::spec::{AppliedSpec, IndexKind},
    engine::{
        affinity_feed::Feed,
        decision::{Decision, Overlap, Target},
        decision_engine::{DecideOutcome, RequestMaker, TextKey, TokenKey},
        framework::{undecided, NamedBy},
        lease_events,
        prompt_hashes::{HashSeeds, PromptHashes},
        records::PoolRecords,
        selection::{
            state_holders_slow, state_miss_or_slow, state_tree_slow, NamedDepth, TableMeta,
        },
        view::{
            blocks_within, units_within, AffinityFacts, AffinityHolder, AffinityRows, Cap,
            HashKind, Phase, RequestFacts, Session, TreeMatch, WorkerId,
        },
        warm_up::WarmUpState,
    },
    tracking::{lease::Side, prefix_predictor::PrefixPredictor},
    Draw,
};

const NONE: u32 = u32::MAX;

const TABLE_STANDS_MICROS: u64 = 1_000_000;

/// The index numbers a table maps. An index hands numbers out from zero and
/// takes them back, so a number at or past this one is read as not indexed.
const NUMBERS: usize = 1 << 16;

const HOLDERS_STREAM: u64 = 0x3c6e_f372_fe94_f82b;

const WARMING_STREAM: u64 = 0xa54f_f53a_5f1d_36f1;

const SECOND_READ_STREAM: u64 = 0x510e_527f_ade6_82d1;

const MORE_CAPS: usize = 4;

fn drawn(seed: u64, key: u32) -> u64 {
    Draw::new(seed ^ u64::from(key)).next_u64()
}

fn below(draw: &mut Draw, under: u32) -> u32 {
    ((u128::from(draw.next_u64()) * u128::from(under)) >> 64) as u32
}

/// One model's index of cache events, which a gateway implements over its workers' event streams.
pub trait CacheIndex: Send + Sync {
    /// `None` while it holds no place for it; the place is made ahead of the first block, so a
    /// number says nothing of what was heard.
    fn worker_number(&self, address: &str) -> Option<u32>;

    /// A lookup it changed under names nobody, so a number never names its former worker.
    fn numbers_reused(&self) -> u64 {
        0
    }

    /// Asked each time a decision takes a table that has an index, so it must cost no more than
    /// reading a count.
    fn holds_a_block(&self) -> bool {
        true
    }

    /// How many blocks the index holds for the worker of `number`.
    fn worker_blocks(&self, number: u32) -> usize;

    /// At most `cap` holders go to `kept`, emptied first, each with its count of leading blocks, in
    /// no order.
    fn deepest_into(
        &self,
        block_hashes: &[u64],
        block_size: u32,
        within: &[u64],
        cap: usize,
        below: &mut dyn FnMut(u32) -> u32,
        kept: &mut Vec<(u32, u32)>,
    );
}

impl CacheIndex for ChainIndex {
    fn worker_number(&self, address: &str) -> Option<u32> {
        self.worker_id(address)
    }

    fn numbers_reused(&self) -> u64 {
        self.ids_reused()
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
        _: u32,
        within: &[u64],
        cap: usize,
        below: &mut dyn FnMut(u32) -> u32,
        kept: &mut Vec<(u32, u32)>,
    ) {
        Self::deepest_into(self, block_hashes, |hash| *hash, within, cap, below, kept);
    }
}

/// [`CacheIndex::deepest_into`] for a host that keeps its workers' cache groups beside its chain
/// index.
#[inline]
#[expect(
    clippy::too_many_arguments,
    reason = "the lookup's own arguments, beside the index and its groups"
)]
pub fn deepest_within_groups(
    index: &ChainIndex,
    groups: &GroupViews,
    block_hashes: &[u64],
    block_size: u32,
    within: &[u64],
    cap: usize,
    below: &mut dyn FnMut(u32) -> u32,
    kept: &mut Vec<(u32, u32)>,
) {
    #[cfg(all(test, feature = "controller"))]
    let _ = take_lookup_stats();
    if groups.is_empty() {
        index.deepest_into(block_hashes, |hash| *hash, within, cap, below, kept);
        return;
    }
    kept.clear();
    index.score_into(
        block_hashes,
        |hash| *hash,
        false,
        |worker, depth| {
            if is_set(within, worker as usize) {
                kept.push((worker, depth));
                #[cfg(all(test, feature = "controller"))]
                note_stats(|s| {
                    s.candidate_visits += 1;
                    s.peak_buffer = s.peak_buffer.max(kept.len());
                });
            }
        },
    );
    keep_within_groups(Some(groups), block_hashes, block_size, cap, below, kept);
}

#[cfg(all(test, feature = "controller"))]
type ProbeHook = Box<dyn FnOnce(usize)>;

#[cfg(all(test, feature = "controller"))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct LookupStats {
    pub(crate) scans: usize,
    pub(crate) peak_buffer: usize,
    pub(crate) peak_heap: usize,
    pub(crate) candidate_visits: usize,
    pub(crate) heap_steps: usize,
    pub(crate) word_probes: usize,
}

#[cfg(all(test, feature = "controller"))]
impl LookupStats {
    const ZERO: Self = Self {
        scans: 0,
        peak_buffer: 0,
        peak_heap: 0,
        candidate_visits: 0,
        heap_steps: 0,
        word_probes: 0,
    };
}

#[cfg(all(test, feature = "controller"))]
thread_local! {
    static SHARDED_SCAN_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = const { RefCell::new(None) };
    static SHARD_PROBE_HOOK: RefCell<Option<ProbeHook>> = const { RefCell::new(None) };
    static LOOKUP_STATS: Cell<LookupStats> = const { Cell::new(LookupStats::ZERO) };
}

#[cfg(all(test, feature = "controller"))]
fn note_stats(update: impl FnOnce(&mut LookupStats)) {
    LOOKUP_STATS.with(|stats| {
        let mut s = stats.get();
        update(&mut s);
        stats.set(s);
    });
}

#[cfg(all(test, feature = "controller"))]
pub(crate) fn on_sharded_scan(hook: impl FnOnce() + 'static) {
    SHARDED_SCAN_HOOK.with(|held| *held.borrow_mut() = Some(Box::new(hook)));
}

#[cfg(all(test, feature = "controller"))]
pub(crate) fn on_after_shard_probe(hook: impl FnOnce(usize) + 'static) {
    SHARD_PROBE_HOOK.with(|held| *held.borrow_mut() = Some(Box::new(hook)));
}

#[cfg(all(test, feature = "controller"))]
pub(crate) fn take_lookup_stats() -> LookupStats {
    LOOKUP_STATS.with(|stats| stats.replace(LookupStats::ZERO))
}

#[cfg(feature = "controller")]
fn load_gens(gens: &mut [u64; 64], mut m: u64, f: &mut impl FnMut(usize) -> (u64, bool)) -> bool {
    use std::sync::atomic::fence;
    fence(Ordering::Acquire);
    let mut retry = false;
    while m != 0 {
        let s = m.trailing_zeros() as usize;
        m &= m - 1;
        let (g, active) = f(s);
        retry |= mem::replace(&mut gens[s], g) != g || active;
    }
    retry
}

#[derive(Default)]
struct Top {
    stack: [u64; 16],
    heap: Vec<u64>,
    used: usize,
    count: usize,
    cut: u32,
    len: usize,
}

impl Top {
    fn words(&mut self) -> &mut [u64] {
        if self.heap.is_empty() {
            return &mut self.stack[..self.used];
        }
        &mut self.heap[..self.used]
    }

    fn clear_ties(&mut self, cut: u32, len: usize) {
        self.words().fill(0);
        (self.used, self.count, self.cut, self.len) = (0, 0, cut, len);
    }

    fn set_tie(&mut self, worker: u32) {
        let (wi, bit) = (worker as usize / 64, 1u64 << (worker % 64));
        if !self.heap.is_empty() || wi >= self.stack.len() {
            if self.heap.is_empty() {
                self.heap.extend_from_slice(&self.stack[..self.used]);
            }
            self.heap.resize(self.heap.len().max(wi + 1), 0);
        }
        self.used = self.used.max(wi + 1);
        let w = &mut self.words()[wi];
        self.count += usize::from(mem::replace(w, *w | bit) & bit == 0);
    }

    fn push(&mut self, above: &mut Vec<(u32, u32)>, cap: usize, w: u32, d: u32) {
        #[cfg(all(test, feature = "controller"))]
        note_stats(|s| {
            s.candidate_visits += 1;
            s.peak_buffer = s.peak_buffer.max(above.len());
        });
        if d == 0 || d < self.cut || (self.len == cap && d < above[0].1) {
            return;
        }
        if self.len == cap {
            self.clear_ties(above[0].1, self.len);
            while self.len > 0 && above[0].1 == self.cut {
                self.set_tie(above[0].0);
                let (mut i, len) = (0, self.len - 1);
                (self.len, above[0]) = (len, above[len]);
                while 2 * i + 1 < len {
                    #[cfg(all(test, feature = "controller"))]
                    note_stats(|s| s.heap_steps += 1);
                    let mut c = 2 * i + 1;
                    c += usize::from(c + 1 < len && above[c + 1].1 < above[c].1);
                    if above[i].1 <= above[c].1 {
                        break;
                    }
                    above.swap(i, c);
                    i = c;
                }
            }
        }
        if d == self.cut {
            return self.set_tie(w);
        }
        let mut i = self.len;
        match above.get_mut(i) {
            Some(slot) => *slot = (w, d),
            None => above.push((w, d)),
        }
        self.len = i + 1;
        while i > 0 && above[(i - 1) / 2].1 > above[i].1 {
            #[cfg(all(test, feature = "controller"))]
            note_stats(|s| s.heap_steps += 1);
            above.swap(i, (i - 1) / 2);
            i = (i - 1) / 2;
        }
        #[cfg(all(test, feature = "controller"))]
        note_stats(|s| {
            s.peak_buffer = s.peak_buffer.max(above.len());
            s.peak_heap = s.peak_heap.max(self.len);
        });
    }

    fn finish(&mut self, cap: usize, below: &mut dyn FnMut(u32) -> u32, out: &mut Vec<(u32, u32)>) {
        out.truncate(self.len);
        let (count, depth, room, words) = (self.count, self.cut, cap - self.len, self.words());
        if count <= room {
            for (wi, mut w) in words.iter().copied().enumerate() {
                #[cfg(all(test, feature = "controller"))]
                note_stats(|s| s.word_probes += 1);
                while w != 0 {
                    out.push(((wi * 64) as u32 + w.trailing_zeros(), depth));
                    w &= w - 1;
                }
            }
            #[cfg(all(test, feature = "controller"))]
            note_stats(|s| s.peak_buffer = s.peak_buffer.max(out.len()));
            return;
        }
        for left in (count - room + 1..=count).rev() {
            let mut r = below(left as u32).min(left as u32 - 1);
            for (wi, word) in words.iter_mut().enumerate() {
                #[cfg(all(test, feature = "controller"))]
                note_stats(|s| s.word_probes += 1);
                let ones = word.count_ones();
                if r < ones {
                    let bit = (0..r).fold(*word, |w, _| w & (w - 1)).trailing_zeros();
                    *word &= !(1u64 << bit);
                    out.push(((wi * 64) as u32 + bit, depth));
                    break;
                }
                r -= ones;
            }
        }
        #[cfg(all(test, feature = "controller"))]
        note_stats(|s| s.peak_buffer = s.peak_buffer.max(out.len()));
    }
}

/// [`deepest_within_groups`] over a sharded index whose caller numbers workers densely: worker
/// `local` of shard `s` is `s * words_per_shard * 64 + local` in `within`, `groups` and `kept`
/// (at most 64 shards).
#[cfg(feature = "controller")]
#[expect(clippy::too_many_arguments, reason = "sharded lookup args")]
pub(crate) fn deepest_sharded_within_groups(
    index: &kv_index::ShardedChainIndex,
    words_per_shard: usize,
    groups: &GroupViews,
    mut shard_gen: impl FnMut(usize) -> (u64, bool),
    hashes: &[u64],
    block_size: u32,
    within: &[u64],
    cap: usize,
    below: &mut dyn FnMut(u32) -> u32,
    kept: &mut Vec<(u32, u32)>,
) {
    debug_assert!(words_per_shard > 0 && index.shards() <= 64);
    #[cfg(test)]
    let _ = take_lookup_stats();
    let (mut within_mask, limit) = (0u64, index.shards().min(64));
    for (s, c) in within.chunks(words_per_shard).take(limit).enumerate() {
        within_mask |= u64::from(c.iter().any(|&w| w != 0)) << s;
    }
    if within_mask == 0 || cap == 0 || hashes.is_empty() {
        return kept.clear();
    }
    let (multi, mut gens, mut attempt) = (!within_mask.is_power_of_two(), [0u64; 64], 0usize);
    if multi {
        load_gens(&mut gens, within_mask, &mut shard_gen);
    }
    let (mut top, mut use_groups) = (Top::default(), false);
    let mut p = PREFIXES.try_with(Cell::take).unwrap_or_default();
    p.clear();
    loop {
        #[cfg(test)]
        note_stats(|s| s.scans += 1);
        #[cfg(test)]
        if let Some(hook) = SHARDED_SCAN_HOOK.with(|held| held.borrow_mut().take()) {
            hook();
        }
        use_groups |= attempt == 15 || !groups.is_empty();
        kept.clear();
        top.clear_ties(0, 0);
        let mut mask = within_mask;
        while mask != 0 {
            let s = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            let (shard, base) = (index.shard(s), s * words_per_shard);
            if !shard.is_empty() {
                let slice = &within[base..(base + words_per_shard).min(within.len())];
                let (base_id, table) = ((base * 64) as u32, use_groups.then(|| groups.read()));
                let mut hit = |l, d: u32| {
                    if is_set(slice, l as usize) {
                        let w = base_id + l;
                        let d = table.as_ref().and_then(|t| t.view(w)).map_or(d, |v| {
                            let end = (d as usize).min(hashes.len());
                            for &h in hashes.get(p.len()..end).unwrap_or_default() {
                                let h = (SequenceHash(h), ContentHash(h));
                                p.push(p.last().map_or(h.0, |&l| chain_prefix_hash(l, h.1)));
                            }
                            d.min(v.cap(&p, d, block_size as usize).depth)
                        });
                        top.push(kept, cap, w, d);
                    }
                };
                shard.score_into(hashes, |h| *h, false, &mut hit);
            }
            #[cfg(test)]
            if let Some(hook) = SHARD_PROBE_HOOK.with(|held| held.borrow_mut().take()) {
                hook(s);
            }
        }
        attempt += 1;
        let rg = !use_groups && !groups.is_empty();
        use_groups |= rg;
        if attempt >= 16 || (!(multi && load_gens(&mut gens, within_mask, &mut shard_gen)) && !rg) {
            break;
        }
    }
    let _ = PREFIXES.try_with(|list| list.set(p));
    top.finish(cap, below, kept);
}

/// [`deepest_within_groups`] over `holders` a host scored by an index of its own, each a worker's
/// number and its count of leading blocks.
#[cfg(feature = "test-util")]
#[doc(hidden)]
#[expect(
    clippy::too_many_arguments,
    reason = "the lookup's own arguments, beside the holders and their groups"
)]
pub fn deepest_of_within_groups(
    holders: impl IntoIterator<Item = (u32, u32)>,
    groups: &GroupViews,
    block_hashes: &[u64],
    block_size: u32,
    within: &[u64],
    cap: usize,
    below: &mut dyn FnMut(u32) -> u32,
    kept: &mut Vec<(u32, u32)>,
) {
    #[cfg(all(test, feature = "controller"))]
    let _ = take_lookup_stats();
    kept.clear();
    let holders = holders.into_iter();
    kept.extend(holders.filter(|&(worker, _)| is_set(within, worker as usize)));
    #[cfg(all(test, feature = "controller"))]
    note_stats(|s| {
        s.candidate_visits += kept.len();
        s.peak_buffer = s.peak_buffer.max(kept.len());
    });
    let groups = (!groups.is_empty()).then_some(groups);
    keep_within_groups(groups, block_hashes, block_size, cap, below, kept);
}

thread_local! {
    static PREFIXES: Cell<Vec<SequenceHash>> = const { Cell::new(Vec::new()) };
}

fn keep_within_groups(
    groups: Option<&GroupViews>,
    block_hashes: &[u64],
    block_size: u32,
    cap: usize,
    below: &mut dyn FnMut(u32) -> u32,
    kept: &mut Vec<(u32, u32)>,
) {
    #[cfg(all(test, feature = "controller"))]
    note_stats(|s| s.peak_buffer = s.peak_buffer.max(kept.len()));
    if cap == 0 || kept.is_empty() {
        return kept.clear();
    }
    let top = if let Some(groups) = groups {
        let table = groups.read();
        let mut prefixes = PREFIXES.try_with(Cell::take).unwrap_or_default();
        prefixes.clear();
        let top = keep_deepest(kept, cap, |(worker, depth)| {
            let Some(view) = table.view(*worker) else {
                return *depth > 0;
            };
            let until = (*depth as usize).min(block_hashes.len());
            for &hash in block_hashes.get(prefixes.len()..until).unwrap_or_default() {
                let prefix = prefixes.last().map_or(SequenceHash(hash), |&last| {
                    chain_prefix_hash(last, ContentHash(hash))
                });
                prefixes.push(prefix);
            }
            *depth = (*depth).min(view.cap(&prefixes, *depth, block_size as usize).depth);
            *depth > 0
        });
        let _ = PREFIXES.try_with(|list| list.set(prefixes));
        top
    } else {
        keep_deepest(kept, cap, |(_, depth)| *depth > 0)
    };
    if let Some(mut top) = top {
        top.finish(cap, below, kept);
    }
}

fn keep_deepest(
    kept: &mut Vec<(u32, u32)>,
    cap: usize,
    mut f: impl FnMut(&mut (u32, u32)) -> bool,
) -> Option<Top> {
    if kept.len() <= cap {
        kept.retain_mut(|e| {
            #[cfg(all(test, feature = "controller"))]
            note_stats(|s| s.candidate_visits += 1);
            f(e)
        });
        return None;
    }
    let mut top = Top::default();
    for i in 0..kept.len() {
        let mut e = kept[i];
        f(&mut e);
        top.push(kept, cap, e.0, e.1);
    }
    Some(top)
}

/// Where a host keeps its models' indexes of cache events, and its trees of the prompts it sent.
pub trait CacheIndexes: Send + Sync {
    /// A host that keeps [`CacheIndex::holds_a_block`]'s default hands no index while it is empty.
    fn index(&self, model: &str) -> Option<Arc<dyn CacheIndex>>;

    /// The size of one cache block of `model` in tokens, as its workers' events taught it; `None`
    /// where the host knows none.
    fn block_size(&self, model: &str) -> Option<u32>;

    /// A pair's entry is asked once, at the first side's tree page, so a host gives both trees one
    /// page size; the host bounds the tree and removes a worker that left.
    fn token_tree(&self, model: &str, phase: Phase) -> Option<Arc<TokenTree>> {
        let _ = (model, phase);
        None
    }

    /// Generation of the host's lent token trees; advances when fresh trees replace earlier ones.
    fn tree_generation(&self) -> u64 {
        0
    }

    /// The host's string tree of the prompts sent as text to `model`'s workers at `phase`, or
    /// `None` (the default) where it keeps none.
    fn string_tree(&self, model: &str, phase: Phase) -> Option<Arc<StringTree>> {
        let _ = (model, phase);
        None
    }

    /// A head's holders are named under its key's guard: a worker's address method must not read
    /// the map, or it waits on that guard forever.
    fn placement_map(&self, model: &str, phase: Phase) -> Option<Arc<PlacementMap>> {
        let _ = (model, phase);
        None
    }
}

#[cfg(feature = "follower")]
pub(crate) type ModelBlockSizes = FxHashMap<Box<str>, u32>;

#[cfg(feature = "follower")]
#[derive(Debug, Default)]
pub(crate) struct ToldBlockSizes {
    sizes: ArcSwapOption<ModelBlockSizes>,
    present: AtomicBool,
}

#[cfg(feature = "follower")]
impl ToldBlockSizes {
    /// Writers are serialized by the link's state lock: `sizes` and `present` are written one
    /// after the other. The caller drops the returned map after releasing that lock.
    pub(crate) fn set(&self, sizes: Option<Arc<ModelBlockSizes>>) -> Option<Arc<ModelBlockSizes>> {
        let present = sizes.is_some();
        let previous = self.sizes.swap(sizes);
        self.present.store(present, Ordering::Release);
        previous
    }

    #[inline]
    pub(crate) fn get(&self, model: &str) -> Option<u32> {
        if !self.present.load(Ordering::Acquire) {
            return None;
        }
        let key = if model.is_empty() {
            UNKNOWN_MODEL_ID
        } else {
            model
        };
        self.sizes.load().as_deref()?.get(key).copied()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct AffinityEpochs {
    leaves: u64,
    flush: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct RecordEpochs {
    left: u64,
    flush: u64,
}

type WorkerEpochs = FxHashMap<WorkerId, u64>;
type FlushedEpochs = (WorkerEpochs, FxHashMap<Box<str>, WorkerEpochs>);

#[derive(Default)]
struct FlushEpochs {
    epoch: AtomicU64,
    by_worker: ArcSwapOption<FlushedEpochs>,
    updating: Mutex<()>,
}

impl FlushEpochs {
    #[cold]
    #[inline(never)]
    fn flushed_after(&self, model: &str, worker: WorkerId, since: u64) -> bool {
        let map = self.by_worker.load();
        let after = |e: &WorkerEpochs| e.get(&worker).is_some_and(|&at| at > since);
        map.as_deref()
            .is_some_and(|(all, by)| after(all) || by.get(model).is_some_and(after))
    }

    /// The caller holds `updating` through the whole pass, so `forget`/`keep`/`forget_prefixes`
    /// stay serial and a record's `flushed_at` never names a flush it has not taken; the map is
    /// stored ahead of the epoch, which a reader checks first.
    fn advance(&self, model: Option<&str>, workers: &[WorkerId]) -> u64 {
        let next = self.epoch.load(Ordering::Relaxed) + 1;
        let prev = self.by_worker.load();
        let mut map = prev.as_deref().cloned().unwrap_or_default();
        let target = match model {
            Some(name) => map.1.entry(name.into()).or_default(),
            None => &mut map.0,
        };
        target.extend(workers.iter().map(|&w| (w, next)));
        self.by_worker.store(Some(Arc::new(map)));
        self.epoch.store(next, Ordering::Release);
        next
    }
}

/// What the engine keeps for the affinity stages across decisions: the host's
/// indexes of cache events, and its own record of sent prefixes per model.
#[derive(Default)]
pub struct Affinity {
    indexes: OnceLock<Arc<dyn CacheIndexes>>,
    #[cfg(feature = "follower")]
    told: ArcSwapOption<ToldBlockSizes>,
    #[cfg(feature = "follower")]
    mode: AtomicU8,
    /// Each model's record, by the id a list's first worker lists the model under. A naming or a
    /// write never locks this map: it reaches the record through its table, or a kept write.
    records: Mutex<FxHashMap<Box<str>, Arc<PrefixRecord>>>,
    taken: AtomicU64,
    /// What the records that left the map had left out; written under the map's mutex.
    left_out: AtomicU64,
    /// The next record's first count of leaves, past every record that left, so a write never
    /// finds its naming's count in a record made since. Written under the map's mutex.
    left_past: AtomicU64,
    /// How many leaves were notified, each counted before its records' own counts.
    leaves: AtomicU64,
    flushes: Arc<FlushEpochs>,
}

impl fmt::Debug for Affinity {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Affinity")
            .field("indexes", &self.indexes.get().is_some())
            .field("records", &self.records.lock().len())
            .finish()
    }
}

impl Affinity {
    #[cfg(feature = "follower")]
    const HAS_TOLD: u8 = 1;
    #[cfg(feature = "follower")]
    const ASKS_CONTROLLER: u8 = 2;

    /// Set once, at the host's start; a later call is ignored.
    pub fn set_indexes(&self, indexes: Arc<dyn CacheIndexes>) {
        drop(self.indexes.set(indexes));
    }

    #[cfg(feature = "follower")]
    pub(crate) fn set_told_block_sizes(&self, told: Arc<ToldBlockSizes>) {
        self.told.store(Some(told));
        self.mode.fetch_or(Self::HAS_TOLD, Ordering::Release);
    }

    #[cfg(feature = "follower")]
    pub(super) fn set_asks_controller(&self) {
        self.mode.fetch_or(Self::ASKS_CONTROLLER, Ordering::Release);
    }

    #[inline]
    fn local_block_size(&self, model: &str) -> Option<u32> {
        self.indexes.get()?.block_size(model)
    }

    /// The size of one cache block of `model` in tokens, as a controller told it or the host's
    /// indexes know it. It reads no `view.block_size`: a linked host hashes by an explicit one
    /// first. `None` where neither knows one.
    pub fn block_size(&self, model: &str) -> Option<u32> {
        #[cfg(feature = "follower")]
        if self.mode.load(Ordering::Acquire) & Self::HAS_TOLD != 0 {
            if let Some(size) = self.told.load().as_deref().and_then(|t| t.get(model)) {
                return Some(size);
            }
        }
        self.local_block_size(model)
    }

    #[cfg(feature = "follower")]
    #[inline(always)]
    pub(super) fn block_size_from(
        &self,
        spec: &AppliedSpec,
        model: &str,
        told: impl FnOnce() -> Option<u32>,
    ) -> Option<u32> {
        spec.view_block_size()
            .or_else(told)
            .or_else(|| self.local_block_size(model))
    }

    #[inline]
    pub(super) fn block_size_under(&self, spec: &AppliedSpec, model: &str) -> Option<u32> {
        #[cfg(not(feature = "follower"))]
        let _ = spec;
        #[cfg(feature = "follower")]
        {
            let mode = self.mode.load(Ordering::Acquire);
            if mode != 0 {
                return self.block_size_from(spec, model, || {
                    (mode & Self::HAS_TOLD != 0)
                        .then(|| self.told.load().as_deref().and_then(|t| t.get(model)))
                        .flatten()
                });
            }
        }
        self.local_block_size(model)
    }

    /// How many leaves and flushes were notified ([`Self::forget`], [`Self::keep`],
    /// [`Self::forget_prefixes`]): read before an answer [`decide_behind`] is handed.
    pub(super) fn epochs(&self) -> AffinityEpochs {
        AffinityEpochs {
            leaves: self.leaves.load(Ordering::Acquire),
            flush: self.flushes.epoch.load(Ordering::Acquire),
        }
    }

    /// `leaves` is read again after the flush map; see [`PrefixRecord::stands`].
    #[inline(always)]
    fn stands(&self, model: &str, worker: WorkerId, epochs: AffinityEpochs) -> bool {
        self.leaves.load(Ordering::Acquire) == epochs.leaves
            && (self.flushes.epoch.load(Ordering::Acquire) == epochs.flush
                || (!self.flushes.flushed_after(model, worker, epochs.flush)
                    && self.leaves.load(Ordering::Acquire) == epochs.leaves))
    }

    /// Makes every record forget `worker`: call when it leaves the pool, is replaced, or joins with
    /// no leave told before.
    pub fn forget(&self, worker: WorkerId) {
        let _updating = self.flushes.updating.lock();
        self.leaves.fetch_add(1, Ordering::Release);
        for record in self.records.lock().values() {
            record.forget_many(std::slice::from_ref(&worker), None);
        }
        self.flushes.by_worker.store(None);
    }

    /// Clears sent prefixes for each worker in `workers` after a cache flush without invalidating
    /// queued writes of other workers.
    pub fn forget_prefixes(&self, workers: &[WorkerId]) {
        self.forget_prefixes_for_model(None, workers);
    }

    /// Like [`Self::forget_prefixes`], scoped to `model` when `Some`.
    pub(crate) fn forget_prefixes_for_model(&self, model: Option<&str>, workers: &[WorkerId]) {
        if workers.is_empty() {
            return;
        }
        let _updating = self.flushes.updating.lock();
        let epoch = self.flushes.advance(model, workers);
        for (recorded, record) in self.records.lock().iter() {
            if model.is_none_or(|name| recorded.as_ref() == name) {
                record.forget_many(workers, Some(epoch));
            }
        }
    }

    pub(super) fn keep(&self, standing: &[WorkerId]) {
        let _updating = self.flushes.updating.lock();
        self.leaves.fetch_add(1, Ordering::Release);
        if standing.is_empty() {
            let mut records = self.records.lock();
            let gone: Vec<_> = records.drain().map(|(_, r)| r).collect();
            for r in &gone {
                r.retired.store(true, Ordering::Release);
                r.left.fetch_add(1, Ordering::Release);
            }
            self.count_gone(gone.iter());
            drop(records);
            self.flushes.by_worker.store(None);
            return;
        }
        let standing: FxHashSet<WorkerId> = standing.iter().copied().collect();
        for record in self.records.lock().values() {
            record.keep(&standing);
        }
        self.flushes.by_worker.store(None);
    }

    pub(super) fn unstated(&self) -> FxHashMap<Box<str>, u64> {
        let mut records = self.records.lock();
        let unstated = records.iter_mut().filter_map(|(model, record)| {
            let record = Arc::get_mut(record)?;
            record.predictor.get_mut().held().next()?;
            Some((model.clone(), *record.taken.get_mut()))
        });
        unstated.collect()
    }

    pub(super) fn let_go(&self, unstated: &FxHashMap<Box<str>, u64>) {
        let mut records = self.records.lock();
        let left: Vec<_> = unstated
            .iter()
            .filter_map(|(model, taken)| {
                let record = Arc::get_mut(records.get_mut(model)?)?;
                (*record.taken.get_mut() == *taken).then(|| records.remove(model))?
            })
            .collect();
        self.count_gone(left.iter());
        // Freed after the mutex, as at a sweep.
        drop(records);
    }

    fn count_gone<'a>(&self, gone: impl Iterator<Item = &'a Arc<PrefixRecord>>) {
        let (mut left_out, mut past) = (0, None);
        for record in gone {
            left_out += record.left_out.load(Ordering::Relaxed);
            past = past.max(Some(record.left.load(Ordering::Relaxed)));
        }
        self.left_out.fetch_add(left_out, Ordering::Relaxed);
        if let Some(past) = past {
            self.left_past
                .fetch_max(past.saturating_add(1), Ordering::Relaxed);
        }
    }

    /// For the engine's timer: a bounded step of each record's waiting work (placements of workers
    /// that left, blocks past a lowered bound); a record whose lock is held then is passed over.
    pub fn sweep(&self) {
        let mut records = self.records.lock();
        // Records are taken only by a clone under this mutex, so one the map
        // alone holds is read, written and kept by nobody.
        let left: Vec<_> = records
            .extract_if(|_, record| {
                let lone = Arc::get_mut(record)
                    .is_some_and(|record| record.predictor.get_mut().held().next().is_none());
                if !lone && record.sweeping.load(Ordering::Relaxed) {
                    if let Some(mut predictor) = record.predictor.try_write() {
                        record.sweep(&mut predictor);
                    }
                }
                lone
            })
            .collect();
        self.count_gone(left.iter().map(|(_, record)| record));
        // Freed after the mutex, so a table's read waits for no free.
        drop(records);
    }

    /// How many picks' prefixes the records left out in whole or in part, over all models and
    /// including records that left the map.
    pub fn left_out(&self) -> u64 {
        let records = self.records.lock();
        let left_out = |record: &Arc<PrefixRecord>| record.left_out.load(Ordering::Relaxed);
        self.left_out.load(Ordering::Relaxed) + records.values().map(left_out).sum::<u64>()
    }

    fn record_of(
        &self,
        model: &str,
        max_size: u64,
        size: u32,
        behind: bool,
        generation: u64,
        boundaries: Option<&[u32]>,
    ) -> Option<Arc<PrefixRecord>> {
        let bound = |size: u32| {
            let bound = (max_size / u64::from(size.max(1))).max(1);
            usize::try_from(bound).unwrap_or(usize::MAX)
        };
        let (record, gone) = {
            let mut records = self.records.lock();
            let kept = match records.get(model) {
                Some(kept) if generation < kept.generation.load(Ordering::Relaxed) => return None,
                Some(kept) if kept.boundaries.as_deref() == boundaries => {
                    kept.generation.store(generation, Ordering::Relaxed);
                    Some(Arc::clone(kept))
                }
                _ => None,
            };
            let (record, gone) = if let Some(record) = kept {
                (record, None)
            } else {
                let gone = records.remove(model);
                if let Some(old) = &gone {
                    old.retired.store(true, Ordering::Release);
                    old.left.fetch_add(1, Ordering::Release);
                }
                self.count_gone(gone.iter());
                let left = self.left_past.load(Ordering::Relaxed);
                let flushes = Arc::clone(&self.flushes);
                let record = Arc::new(PrefixRecord::new(
                    model.into(),
                    bound(size),
                    left,
                    generation,
                    flushes,
                    boundaries,
                ));
                records.insert(model.into(), Arc::clone(&record));
                (record, gone)
            };
            // Unique across the map, so a record made anew never reads as the one that left.
            let taken = self.taken.fetch_add(1, Ordering::Relaxed) + 1;
            record.taken.store(taken, Ordering::Relaxed);
            (record, gone)
        };
        // Outside the map's mutex: the old record's drop, and the write lock a changed bound takes.
        drop(gone);
        record.hold(size, behind, bound);
        Some(record)
    }
}

struct PrefixRecord {
    model: Box<str>,
    predictor: RwLock<PrefixPredictor>,
    boundaries: Option<Box<[u32]>>,
    bound: AtomicUsize,
    sizes: Mutex<Sizes>,
    sweeping: AtomicBool,
    retired: AtomicBool,
    left: AtomicU64,
    flushed_at: AtomicU64,
    flushes: Arc<FlushEpochs>,
    left_out: AtomicU64,
    taken: AtomicU64,
    generation: AtomicU64,
}

/// `ALONE` (`u32::MAX`) reads sent prefixes only; `EVENTS` (0) also reads cache events untimed; any
/// other value is an accounting time in ms.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Reader(u32);

impl Reader {
    const EVENTS: Self = Self(0);
    const ALONE: Self = Self(u32::MAX);
    /// The longest accounting time in ms: half a stamp clock's range (about 12.4 days), so a stamp
    /// within it is told from a later one across the wrap ([`PrefixPredictor::record_stamped`]).
    const LONGEST: u32 = (1 << 30) - 1;

    fn of(alone: bool, within: u32, timed: bool) -> Self {
        match (alone, timed) {
            (true, _) => Self::ALONE,
            (false, true) => Self(within.min(Self::LONGEST)),
            (false, false) => Self::EVENTS,
        }
    }

    const fn alone(self) -> bool {
        self.0 == u32::MAX
    }

    const fn hears_every_worker(self) -> bool {
        self.0 != 0
    }

    const fn timed(self) -> bool {
        self.0 != 0 && self.0 != u32::MAX
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Speaks {
    No,
    Plain,
    Timed,
}

trait Stamp: Copy {
    fn stated(self) -> Option<u32>;

    #[inline(always)]
    fn kept(self) -> bool {
        false
    }
}

impl Stamp for () {
    #[inline(always)]
    fn stated(self) -> Option<u32> {
        None
    }
}

impl Stamp for u32 {
    #[inline(always)]
    fn stated(self) -> Option<u32> {
        Some(self)
    }
}

#[derive(Clone, Copy)]
struct Kept(u32);

impl Stamp for Kept {
    #[inline(always)]
    fn stated(self) -> Option<u32> {
        Some(self.0)
    }

    #[inline(always)]
    fn kept(self) -> bool {
        true
    }
}

#[derive(Clone, Copy, Debug)]
struct RecordRead {
    tick: u16,
    blocks: u32,
    depth: u32,
    whole: bool,
    fresh: bool,
    epochs: RecordEpochs,
    waits: bool,
    reader: Reader,
}

/// Writes stamp by it and reads ask by it; a block keeps its low 31 bits, so both wrap alike.
const fn stamp_of(now_micros: u64) -> u32 {
    (now_micros / 1_000) as u32
}

#[derive(Clone, Copy, Debug)]
struct PrefixRead {
    read: RecordRead,
}

impl PrefixRead {
    fn found(self, entry: &AffinityFacts) -> bool {
        self.read.depth != 0 && entry.predicted_blocks == self.read.depth
    }
}

/// The record's tick at an instant of the decision clock: about a second.
const fn tick_of(now_micros: u64) -> u16 {
    (now_micros >> 20) as u16
}

struct Sizes {
    smallest: u32,
    shared: bool,
}

impl PrefixRecord {
    /// A write gives the lock back after this many blocks.
    const SLICE: usize = 16;
    const SWEEP: usize = 64;

    fn new(
        model: Box<str>,
        bound: usize,
        left: u64,
        generation: u64,
        flushes: Arc<FlushEpochs>,
        boundaries: Option<&[u32]>,
    ) -> Self {
        let flushed_at = flushes.epoch.load(Ordering::Acquire);
        Self {
            model,
            predictor: RwLock::new(PrefixPredictor::new(bound)),
            boundaries: boundaries.map(Into::into),
            bound: AtomicUsize::new(bound),
            sizes: Mutex::new(Sizes {
                smallest: u32::MAX,
                shared: false,
            }),
            sweeping: AtomicBool::new(false),
            retired: AtomicBool::new(false),
            left: AtomicU64::new(left),
            flushed_at: AtomicU64::new(flushed_at),
            flushes,
            left_out: AtomicU64::new(0),
            taken: AtomicU64::new(0),
            generation: AtomicU64::new(generation),
        }
    }

    #[inline(always)]
    fn retired(&self) -> bool {
        self.retired.load(Ordering::Acquire)
    }

    fn epochs(&self) -> RecordEpochs {
        RecordEpochs {
            left: self.left.load(Ordering::Acquire),
            flush: self.flushed_at.load(Ordering::Acquire),
        }
    }

    /// `left` is read again after the flush map: `forget` and `keep` raise it before they clear
    /// the map, so a read that sees the map cleared or refilled also sees the raise.
    #[inline(always)]
    fn stands(&self, target: WorkerId, epochs: RecordEpochs) -> bool {
        !self.retired()
            && self.left.load(Ordering::Relaxed) == epochs.left
            && (self.flushed_at.load(Ordering::Acquire) == epochs.flush
                || (!self
                    .flushes
                    .flushed_after(&self.model, target, epochs.flush)
                    && self.left.load(Ordering::Acquire) == epochs.left))
    }

    fn bound_to(&self, bound: usize) {
        if self.bound.swap(bound, Ordering::Relaxed) != bound {
            self.predictor.write().set_bound(bound);
            self.sweeping.store(true, Ordering::Relaxed);
        }
    }

    fn hold(&self, size: u32, behind: bool, bound: impl Fn(u32) -> usize) {
        let mut sizes = self.sizes.lock();
        sizes.smallest = sizes.smallest.min(size);
        sizes.shared |= behind;
        let size = if sizes.shared { sizes.smallest } else { size };
        self.bound_to(bound(size));
    }

    /// Marks the leave or flush epoch even where the record holds no place for any of `workers`,
    /// under the guard that reads or clears the places, so no read pairs the new epoch with an old
    /// place.
    fn forget_many(&self, workers: &[WorkerId], flush: Option<u64>) {
        let mark = || match flush {
            Some(epoch) => self.flushed_at.fetch_max(epoch, Ordering::Release),
            None => self.left.fetch_add(1, Ordering::Release),
        };
        let held = self.predictor.read();
        if !workers.iter().any(|&worker| held.holds(worker)) {
            mark();
            return;
        }
        drop(held);
        let mut predictor = self.predictor.write();
        mark();
        for &worker in workers {
            predictor.forget(worker);
        }
        self.sweeping.store(true, Ordering::Relaxed);
    }

    fn keep(&self, standing: &FxHashSet<WorkerId>) {
        let held = self.predictor.read();
        self.left.fetch_add(1, Ordering::Release);
        let gone: Vec<WorkerId> = held
            .held()
            .filter(|worker| !standing.contains(worker))
            .collect();
        drop(held);
        if !gone.is_empty() {
            self.forget_many(&gone, None);
        }
    }

    fn sweep(&self, predictor: &mut PrefixPredictor) {
        if self.sweeping.load(Ordering::Relaxed) && predictor.sweep(Self::SWEEP) < Self::SWEEP {
            self.sweeping.store(false, Ordering::Relaxed);
        }
    }

    fn repeats(&self, read: &RecordRead, held: bool) -> bool {
        if !(read.whole && read.fresh && held) {
            return false;
        }
        if self.sweeping.load(Ordering::Relaxed) {
            if let Some(mut predictor) = self.predictor.try_write() {
                self.sweep(&mut predictor);
            }
        }
        true
    }

    /// A turn that meets the lock held returns the blocks written and the thread keeps the rest;
    /// `None` where the request is whole or a leave or flush of `target` came since the naming.
    fn write<S: Stamp>(
        &self,
        keys: &[u64],
        done: usize,
        target: WorkerId,
        tick: u16,
        epochs: RecordEpochs,
        stamp: S,
    ) -> Option<usize> {
        if keys.is_empty() {
            return None;
        }
        let mut done = done.min(keys.len());
        loop {
            let end = (done + Self::SLICE).min(keys.len());
            let Some(mut predictor) = self.predictor.try_write() else {
                // A stale write returned here would be kept, taking the
                // place of a write that can still succeed.
                return self.stands(target, epochs).then_some(done);
            };
            // Under the lock the count is current.
            if !self.stands(target, epochs) {
                return None;
            }
            match stamp.stated() {
                Some(at) => {
                    let kept = stamp.kept();
                    predictor.record_stamped(&keys[..end], done, target, tick, at, kept);
                }
                None => predictor.record_behind(&keys[..end], done, target, tick),
            }
            if end == keys.len() {
                self.sweep(&mut predictor);
                return None;
            }
            done = end;
            RwLockWriteGuard::unlock_fair(predictor);
        }
    }
}

/// What is kept of one list of workers for the affinity stages, beside the list.
#[derive(Default)]
pub struct PoolAffinity {
    table: ArcSwapOption<Table>,
    reading: AtomicBool,
    rows: OnceLock<Arc<ListRows>>,
    trees: AtomicU8,
    later: OnceLock<Box<[PoolAffinity]>>,
    by: u16,
}

const NO_TREE: u8 = 1;
const A_TREE: u8 = 2;

impl fmt::Debug for PoolAffinity {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PoolAffinity")
            .field("read", &self.table.load().is_some())
            .finish()
    }
}

struct Reading<'a>(&'a AtomicBool);

impl Drop for Reading<'_> {
    fn drop(&mut self) {
        self.0.store(false, Ordering::Release);
    }
}

struct Placed {
    map: Arc<PlacementMap>,
    boundaries: Box<[usize]>,
    ttl: Duration,
}

struct Table {
    model: Box<str>,
    canonical: Option<Box<str>>,
    phase: Phase,
    read_at: u64,
    cap: usize,
    draw_asks: bool,
    draw_asks_looked: bool,
    reads: bool,
    states: bool,
    states_head: bool,
    column: Box<[AffinityFacts]>,
    serial: u64,
    index: Option<Arc<dyn CacheIndex>>,
    holds: bool,
    decides: bool,
    reused: u64,
    row_of: Box<[u32]>,
    within: Box<[u64]>,
    numbers: Box<[u32]>,
    heard: Box<[u64]>,
    heard_any: bool,
    unheard_any: bool,
    record: Option<Arc<PrefixRecord>>,
    reader: Reader,
    side_reader: Reader,
    side_lent: bool,
    column_lent: bool,
    tree_alone: bool,
    lookup: bool,
    hashes: bool,
    boundaries: Option<Box<[u32]>>,
    names: bool,
    sent: [Option<Arc<TokenTree>>; 2],
    tree_generation: u64,
    sent_text: Option<Arc<StringTree>>,
    placed: Option<Placed>,
    /// The spec's block size, in tokens: what a tree's match is counted by
    /// for a request its host counted with none ([`Self::blocks_of`]).
    block: u32,
    selection: TableMeta,
    /// Rows by address, for a worker a tree or a placement map names;
    /// empty where the host lends neither.
    by_address: RowsByAddress,
    by_id: RowsById,
    warming: Box<[(u32, u64)]>,
    ruled: WarmUpState,
    first_end: u64,
}

const fn sent_slot(kind: HashKind) -> usize {
    match kind {
        HashKind::Token => 0,
        HashKind::Text => 1,
    }
}

fn micros(duration: Duration) -> u64 {
    u64::try_from(duration.as_micros()).unwrap_or(u64::MAX)
}

fn millis(micros: u64) -> u32 {
    u32::try_from(micros / 1_000).unwrap_or(u32::MAX)
}

static TABLES_READ: AtomicU64 = AtomicU64::new(0);

fn count(blocks: usize) -> u32 {
    u32::try_from(blocks).unwrap_or(u32::MAX)
}

#[inline]
fn tokens_behind(
    sent: &TokenTree,
    key: &TokenKey<'_>,
    found: &kv_index::TokenMatchResult,
) -> (usize, usize) {
    let matched = found.matched_token_count.saturating_sub(key.marker);
    let of = found.input_token_count.saturating_sub(key.marker);
    match key.page_tokens as usize {
        0 => (matched, of),
        unit => {
            let page = sent.page_size().max(1);
            let marker = key.marker.div_ceil(page);
            let behind = |ids: usize| (ids / page).saturating_sub(marker).saturating_mul(unit);
            (
                behind(found.matched_token_count),
                behind(found.input_token_count),
            )
        }
    }
}

#[inline]
fn stated_by(key: &TokenKey<'_>, kind: HashKind, matched: usize, of: usize) -> TreeMatch {
    match key.page_tokens {
        0 => TreeMatch::new(count(matched), count(of)),
        _ => TreeMatch::new(
            units_within(count(matched), kind),
            units_within(count(of), kind),
        ),
    }
}

fn rows_by_id(ids: &[WorkerId]) -> FxHashMap<WorkerId, u32> {
    let mut ascending: Vec<(WorkerId, u32)> = ids.iter().copied().zip(0u32..).collect();
    ascending.sort_unstable_by_key(|&(id, _)| id);
    let found = |&(id, _): &(WorkerId, u32)| {
        let at = ascending.binary_search_by_key(&id, |&(id, _)| id).ok()?;
        Some((id, ascending.get(at)?.1))
    };
    ascending.iter().filter_map(found).collect()
}

fn set(mask: &mut [u64], at: usize) {
    if let Some(word) = mask.get_mut(at / 64) {
        *word |= 1 << (at % 64);
    }
}

impl Table {
    fn read<const LATER: bool>(asked: &Asked<'_>, by: Option<&NamedBy>, kept: &ListRows) -> Self {
        let Asked {
            affinity,
            spec,
            workers,
            ids,
            model,
            phase,
            now,
        } = *asked;
        let engine = spec.engine();
        let by = if LATER { by } else { None };
        let cap = by.map_or_else(|| engine.affinity_rows_cap(model, phase), |by| by.cap);
        let cap = match cap {
            u32::MAX => usize::MAX,
            cap => cap as usize,
        };
        let reads = cap != 0 || engine.needs_for(model, phase).affinity;
        let draw_asks = !LATER && engine.affinity_rows_join(model, phase, workers.len());
        let mut table = Self {
            model: model.into(),
            canonical: None,
            phase,
            read_at: now,
            cap,
            draw_asks,
            draw_asks_looked: false,
            reads,
            states: engine.profile_reads_affinity(model, phase),
            states_head: false,
            column: Box::default(),
            serial: TABLES_READ.fetch_add(1, Ordering::Relaxed) + 1,
            index: None,
            holds: false,
            decides: false,
            reused: 0,
            row_of: Box::default(),
            within: Box::default(),
            numbers: Box::default(),
            heard: Box::default(),
            heard_any: false,
            unheard_any: false,
            record: None,
            names: false,
            reader: Reader::EVENTS,
            side_reader: Reader::EVENTS,
            side_lent: false,
            column_lent: false,
            tree_alone: false,
            lookup: false,
            hashes: false,
            boundaries: None,
            sent: [None, None],
            tree_generation: 0,
            sent_text: None,
            placed: None,
            block: spec.block_size(),
            selection: TableMeta::default(),
            by_address: RowsByAddress::default(),
            by_id: RowsById::default(),
            warming: Box::default(),
            ruled: WarmUpState::default(),
            first_end: u64::MAX,
        };
        let estimated = phase.takes_estimate();
        let estimates = !LATER && estimated && engine.matches_by_estimate();
        let Some(first) = workers.first().filter(|_| reads || estimates) else {
            return table;
        };
        // The index is its workers' model's, by the id they registered
        // under: a request may name the model by another.
        let registered = first.model_id();
        let mut named = None;
        first.any_model(&mut |card| {
            let id = card.id == model;
            if id || (named.is_none() && card.matches(model)) {
                named = Some(card.id.clone());
            }
            id
        });
        let named = named.as_deref().unwrap_or(registered);
        table.canonical = (named != model).then(|| named.into());
        let settings = spec.index_for(named);
        let hash = settings.kind == IndexKind::Hash;
        let record = by.map_or_else(
            || engine.pool_record_for(model, phase),
            |by| by.sent.then_some(by.sent_alone),
        );
        let lent = affinity.indexes.get();
        let single = phase == Phase::Single;
        let placed = lent
            .filter(|_| hash && single && record.is_some() && cap != 0)
            .and_then(|indexes| indexes.placement_map(named, phase));
        table.states_head = table.states && placed.is_some() && engine.credits_a_remainder();
        table.states &= placed.is_none();
        let index = lent
            .filter(|_| placed.is_none())
            .and_then(|indexes| indexes.index(registered));
        // The flag and the count before the numbers: a change during this pass leaves a stale flag,
        // read again next decision.
        table.holds = index.as_ref().is_some_and(|index| index.holds_a_block());
        table.decides = table.holds && phase == Phase::Single;
        table.reused = index.as_ref().map_or(0, |index| index.numbers_reused());
        let heard_by = index.as_ref().filter(|_| table.holds);
        let rows = workers.len();
        let mut numbers = vec![NONE; rows];
        let mut sizes = vec![0u32; rows];
        let mut growth = vec![0u32; rows];
        let mut admitted = vec![0u64; rows];
        let mut column = vec![AffinityFacts::default(); rows];
        let mut numbered = 0usize;
        for (row, worker) in workers.iter().enumerate() {
            let age = micros(worker.admitted_age());
            admitted[row] = now.saturating_sub(age);
            column[row].admitted_age_ms = millis(age);
            let Some(index) = heard_by else {
                continue;
            };
            let number = index.worker_number(worker.url());
            let Some(number) = number.filter(|&number| (number as usize) < NUMBERS) else {
                continue;
            };
            let blocks = index.worker_blocks(number);
            numbers[row] = number;
            sizes[row] = count(blocks);
            growth[row] = count(worker.warmup_growth(blocks));
            column[row].indexed_blocks = sizes[row];
            column[row].indexed_growth = growth[row];
            numbered = numbered.max(number as usize + 1);
        }
        table.column = column.into();
        let mut row_of = vec![NONE; numbered];
        let mut within = vec![0u64; numbered.div_ceil(64)];
        let mut heard = vec![0u64; rows.div_ceil(64)];
        for (row, (&number, &size)) in numbers.iter().zip(&sizes).enumerate() {
            if number == NONE {
                continue;
            }
            row_of[number as usize] = row as u32;
            if size > 0 {
                set(&mut within, number as usize);
                set(&mut heard, row);
                table.heard_any = true;
            }
        }
        table.unheard_any = (0..rows).any(|row| !is_set(&heard, row));
        table.index = index;
        table.row_of = row_of.into();
        table.within = within.into();
        table.numbers = numbers.into();
        table.heard = heard.into();
        if let Some(map) = placed {
            let tokens = |&boundary: &u32| usize::try_from(boundary).unwrap_or(usize::MAX);
            table.placed = Some(Placed {
                map,
                boundaries: spec.boundaries().iter().map(tokens).collect(),
                ttl: Duration::from_secs(u64::from(settings.ttl_s)),
            });
            table.by_address = kept.by_address(workers);
        }
        // A table that took a lent map keeps no record. Under a hash index the record is keyed at
        // the view's boundaries and no tree is asked for.
        if let Some(alone) = record.filter(|_| table.placed.is_none()) {
            let size = affinity.block_size_under(spec, registered);
            let size = size.unwrap_or_else(|| spec.block_size()).max(1);
            let behind = named != registered;
            let boundaries: Option<Box<[u32]>> = hash.then(|| spec.boundaries().into());
            table.record = affinity.record_of(
                named,
                settings.max_size,
                size,
                behind,
                spec.generation(),
                boundaries.as_deref(),
            );
            // An accounting time is read only under a tree index whose model index holds a block:
            // the classic policy books a dispatch only there.
            let timed = !hash && table.holds;
            let within = by.map_or_else(|| engine.accounting_for(model, phase), |by| by.accounting);
            table.reader = Reader::of(alone, within, timed);
            if let Some((alone, within)) = engine.side_named_by(model, phase) {
                table.side_reader = Reader::of(alone, within, timed);
                table.side_lent = !hash;
            }
            table.names = table.record.is_some() && (boundaries.is_some() || table.reader.timed());
            table.boundaries = boundaries;
            let whole = !LATER && cap == 0 && !hash;
            table.column_lent = whole && engine.reads_sent_for(model, phase);
            let single = cap != 0 && !hash;
            if single {
                table.tree_alone = by.map_or_else(
                    || engine.reads_tree_alone_for(model, phase),
                    |by| by.tree_alone,
                );
            }
            table.tree_generation = lent.map_or(0, |indexes| indexes.tree_generation());
            let lends = single || table.side_lent || table.column_lent;
            if lends && (!table.holds || table.tree_alone) {
                let tree = lent.and_then(|indexes| indexes.token_tree(named, phase));
                table.sent = [tree.clone(), tree];
            }
            let held = table.sent[sent_slot(HashKind::Token)].is_some();
            table.column_lent = table.column_lent && held;
            if single {
                table.sent_text = lent.and_then(|indexes| indexes.string_tree(named, phase));
                if table.sent_text.is_none() && table.holds && !table.tree_alone {
                    table.sent[sent_slot(HashKind::Text)] =
                        lent.and_then(|indexes| indexes.token_tree(named, phase));
                }
            }
            let lent_tokens = table.sent.iter().any(Option::is_some);
            if lent_tokens || table.sent_text.is_some() {
                table.by_address = kept.by_address(workers);
            }
            table.by_id = kept.by_id(ids);
        }
        // No warming row where the index holds no block (the classic policy slices warm-up only on
        // its cache-event path), nor for a reader of a tree alone.
        let warms = table.holds && !table.tree_alone;
        let rule = by.map_or_else(|| engine.pool_rule_for(model, phase), |by| by.rule);
        if let Some(rule) = rule.filter(|_| warms) {
            let (mut level, mut warming) = (Vec::new(), Vec::new());
            table.ruled = rule.list_warming_rows_grown(
                &sizes,
                &growth,
                &admitted,
                now,
                &mut level,
                &mut warming,
            );
            let ends = warming.iter().map(|&(_, until)| until);
            table.first_end = ends.min().unwrap_or(u64::MAX);
            table.warming = warming.into();
        }
        // The naming's two tests, made here once, the lookup's first (the
        // hashes' test reads it); everything they read is set by now.
        table.lookup = table.looks_up();
        table.hashes = table.names_by_hashes();
        // Left to the draw only where a second read has an index to ask.
        table.draw_asks_looked = table.draw_asks && table.lookup && table.index.is_some();
        let pred_only = table.reader.alone();
        let index_active = table.holds && !table.tree_alone && !pred_only;
        let index_only = index_active && (table.decides || table.reader.timed());
        let no_record = record.is_none() || table.placed.is_some();
        table.selection = TableMeta::new(
            engine.profile_affinity_mask(),
            engine.selection_thresholds(),
            table.block,
            (no_record, index_active, index_only, pred_only),
        );
        table
    }

    fn is_of(&self, model: &str, phase: Phase) -> bool {
        self.phase == phase && super::short_eq::eq(&self.model, model)
    }

    fn numbered(&self) -> bool {
        let index = self.index.as_ref();
        index.is_none_or(|index| index.numbers_reused() == self.reused)
    }

    fn stands_by_index(&self) -> bool {
        let Some(index) = self.index.as_ref() else {
            return true;
        };
        index.holds_a_block() == self.holds
            && (!self.holds || index.numbers_reused() == self.reused)
    }

    #[inline(always)]
    fn live_record(&self) -> Option<&Arc<PrefixRecord>> {
        self.record.as_ref().filter(|record| !record.retired())
    }

    fn stands_by_record(&self) -> bool {
        self.record
            .as_deref()
            .is_none_or(|record| !record.retired())
    }

    fn stands_by_trees(&self, affinity: &Affinity) -> bool {
        (self.sent[0].is_none() && self.sent[1].is_none())
            || affinity
                .indexes
                .get()
                .is_none_or(|indexes| indexes.tree_generation() == self.tree_generation)
    }

    fn deepest_held(&self, facts: &RequestFacts<'_>, kept: &mut Vec<(u32, u32)>) -> u32 {
        let tokens = !facts.block_hashes.is_empty() && facts.hash_kind == HashKind::Token;
        let index = self.index.as_deref();
        let Some(index) = index.filter(|_| tokens && self.heard_any) else {
            return 0;
        };
        index.deepest_into(
            facts.block_hashes,
            facts.block_size,
            &self.within,
            1,
            &mut |_| 0,
            kept,
        );
        if !self.numbered() {
            return 0;
        }
        // Counted in the request's own blocks, and stated in tokens here.
        let blocks = kept.first().map_or(0, |&(_, blocks)| blocks);
        blocks.saturating_mul(facts.block_size)
    }

    fn recorded(&self, kind: HashKind, reader: Reader, row: Option<u32>) -> bool {
        match (kind, row) {
            (HashKind::Text, _) => true,
            (HashKind::Token, _) if reader.hears_every_worker() => true,
            (HashKind::Token, _) if self.index_alone() => false,
            (HashKind::Token, Some(row)) => !is_set(&self.heard, row as usize),
            (HashKind::Token, None) => self.unheard_any,
        }
    }

    #[inline(always)]
    fn every_worker(kind: HashKind, reader: Reader) -> bool {
        match kind {
            HashKind::Text => true,
            HashKind::Token => reader.hears_every_worker(),
        }
    }

    /// [`Self::every_worker`] then this is [`Self::recorded`] in two parts: keep them equal to it.
    #[inline(always)]
    fn past_index(&self, row: u32) -> bool {
        !self.index_alone() && !is_set(&self.heard, row as usize)
    }

    #[inline(always)]
    fn speaks(&self, kind: HashKind, reader: Reader, row: Option<u32>) -> Speaks {
        if !self.recorded(kind, reader, row) {
            Speaks::No
        } else if Self::timed(kind, reader) {
            Speaks::Timed
        } else {
            Speaks::Plain
        }
    }

    #[inline(always)]
    fn timed(kind: HashKind, reader: Reader) -> bool {
        reader.timed() && kind == HashKind::Token
    }

    fn index_alone(&self) -> bool {
        self.decides
    }

    fn row_by_id(&self, id: WorkerId) -> Option<u32> {
        self.by_id.row(id)
    }

    fn spoken_row(&self, id: WorkerId, kind: HashKind, reader: Reader) -> Option<u32> {
        let row = self.row_by_id(id)?;
        self.recorded(kind, reader, Some(row)).then_some(row)
    }

    fn name_sent<'a>(
        &self,
        sent: impl IntoIterator<Item = &'a str>,
        blocks: u32,
        workers: &[Arc<dyn Worker>],
        facts: &RequestFacts<'_>,
        places: Option<&[u32]>,
        buffers: &mut Buffers,
    ) -> usize {
        let Buffers {
            holders,
            warming,
            picked,
            live,
            ..
        } = buffers;
        warming.clear();
        let mut draw = Draw::new(facts.seed ^ HOLDERS_STREAM);
        let all = |_| false;
        let cap = self.cap;
        let seen = self.draw_sent(sent, blocks, workers, places, all, cap, &mut draw, holders);
        self.name_warming(facts, places, warming, picked, live);
        seen
    }

    #[inline(always)]
    #[expect(
        clippy::too_many_arguments,
        reason = "the match's tenants and their depth, the list, the request's places, the rows refused, the cap, the draw, and the holders"
    )]
    fn draw_sent<'a>(
        &self,
        sent: impl IntoIterator<Item = &'a str>,
        blocks: u32,
        workers: &[Arc<dyn Worker>],
        places: Option<&[u32]>,
        refused: impl Fn(u32) -> bool,
        cap: usize,
        draw: &mut Draw,
        holders: &mut Vec<AffinityHolder>,
    ) -> usize {
        holders.clear();
        let mut seen = 0usize;
        for address in sent {
            self.by_address.rows_at(workers, address, |row| {
                if !among(places, row) || refused(row) {
                    return;
                }
                let holder = AffinityHolder {
                    row,
                    overlap_blocks: 0,
                    predicted_blocks: blocks,
                };
                seen += 1;
                if seen <= cap {
                    holders.push(holder);
                } else if let Some(slot) = holders.get_mut(below(draw, count(seen)) as usize) {
                    *slot = holder;
                }
            });
        }
        holders.sort_unstable_by_key(|holder| holder.row);
        seen
    }

    #[cold]
    #[inline(never)]
    #[expect(
        clippy::too_many_arguments,
        reason = "what the naming takes, the pass's test, and whether a draw asked it"
    )]
    fn sent_kept<'a>(
        &self,
        sent: impl IntoIterator<Item = &'a str>,
        blocks: u32,
        workers: &[Arc<dyn Worker>],
        facts: &RequestFacts<'_>,
        places: Option<&[u32]>,
        buffers: &mut Buffers,
        kept: &impl Fn(&RequestFacts<'_>, &[AffinityHolder], bool) -> Option<Option<usize>>,
        tested: bool,
    ) {
        let Buffers {
            holders,
            first,
            refused,
            ..
        } = buffers;
        if kept(facts, untested(holders, tested), false) != Some(None) {
            return;
        }
        first.clear();
        first.extend_from_slice(holders);
        let words = workers.len().div_ceil(64);
        if refused.len() < words {
            refused.resize(words, 0);
        }
        for holder in holders.iter() {
            set(refused, holder.row as usize);
        }
        struct ClearRefused<'a> {
            refused: &'a mut [u64],
            first: &'a [AffinityHolder],
        }
        impl Drop for ClearRefused<'_> {
            fn drop(&mut self) {
                for holder in self.first {
                    unset(self.refused, holder.row as usize);
                }
            }
        }
        let guard = ClearRefused { refused, first };
        let seed = facts.seed ^ SECOND_READ_STREAM;
        let mut draw = Draw::new(seed);
        let gone = |row: u32| is_set(guard.refused, row as usize);
        let more = self.cap.saturating_mul(MORE_CAPS);
        self.draw_sent(
            sent, blocks, workers, places, gone, more, &mut draw, holders,
        );
        drop(guard);
        holders.sort_unstable_by_key(|holder| drawn(seed, holder.row));
        let _ = stand_kept(holders, first, self.cap, facts, kept);
    }

    // [`Self::name_kept`] repeats this rule rather than call it: a second caller slowed the naming.
    fn mask<'m>(&'m self, places: Option<&[u32]>, own: &'m mut Vec<u64>) -> &'m [u64] {
        let Some(places) = places else {
            return &self.within;
        };
        own.clear();
        own.resize(self.within.len(), 0);
        for &row in places {
            let number = self.numbers.get(row as usize).copied().unwrap_or(NONE);
            if number != NONE && is_set(&self.within, number as usize) {
                set(own, number as usize);
            }
        }
        own
    }

    fn named_by_record(&self) -> bool {
        self.names
    }

    fn looks_up(&self) -> bool {
        self.heard_any && !self.tree_alone
    }

    fn names_by_hashes(&self) -> bool {
        self.named_by_record() || self.lookup
    }

    fn name(
        &self,
        facts: &RequestFacts<'_>,
        places: Option<&[u32]>,
        buffers: &mut Buffers,
    ) -> Option<RecordRead> {
        let Buffers {
            holders,
            warming,
            kept,
            keys,
            deepest,
            picked,
            live,
            within,
            waiting,
            depth,
            ..
        } = buffers;
        holders.clear();
        warming.clear();
        let (mut max_overlap, mut max_predicted) = (0u32, 0u32);
        let cap = self.cap;
        let mut draw = Draw::new(facts.seed ^ HOLDERS_STREAM);
        let hashed = !facts.block_hashes.is_empty();
        let record = self.live_record().map(Arc::as_ref).filter(|_| {
            self.named_by_record()
                && hashed
                && (self.boundaries.is_some() || facts.hash_kind == HashKind::Token)
                && self.recorded(facts.hash_kind, self.reader, None)
        });
        let mut read = None;
        let mut behind = record;
        if self.reader.alone() {
            behind = None;
            if let Some(record) = record {
                let (r, pred) = self.name_recorded(
                    record, facts, places, keys, deepest, waiting, holders, &mut draw,
                );
                max_predicted = pred;
                read = Some(r);
            }
        }
        // The record's holders named ahead of the index's.
        let first = holders.len();
        let room = cap.saturating_sub(first);
        // An engine's events are token blocks: a request hashed by windows
        // of its text asks the record alone.
        let tokens = hashed && facts.hash_kind == HashKind::Token;
        let index = self.index.as_deref();
        let mut index_complete = false;
        if let Some(index) = index.filter(|_| tokens && room > 0 && self.lookup) {
            index.deepest_into(
                facts.block_hashes,
                facts.block_size,
                self.mask(places, within),
                room,
                &mut |under| below(&mut draw, under),
                kept,
            );
            // A number handed on since the table read it holds its new
            // worker's blocks: such a lookup names nobody.
            if self.numbered() {
                index_complete = kept.len() < room;
            } else {
                kept.clear();
            }
            for &(number, blocks) in kept.iter() {
                let row = self.row_of.get(number as usize).copied().unwrap_or(NONE);
                if row != NONE {
                    max_overlap = max_overlap.max(blocks);
                    holders.push(AffinityHolder {
                        row,
                        overlap_blocks: blocks,
                        predicted_blocks: 0,
                    });
                }
            }
        }
        if let Some(record) = behind {
            let indexed = holders.len();
            let (r, pred) = self.name_recorded(
                record, facts, places, keys, deepest, waiting, holders, &mut draw,
            );
            max_predicted = pred;
            read = Some(r);
            // A timed record can name a worker the index named too: merge
            // them into one holder with both counts.
            if indexed != 0 && indexed != holders.len() && self.reader.timed() {
                holders.sort_unstable_by_key(|holder| holder.row);
                one_holder_a_row(holders);
            }
        }
        holders.sort_unstable_by_key(|holder| holder.row);
        if first != 0 && first != holders.len() {
            one_holder_a_row(holders);
        }
        self.name_warming(facts, places, warming, picked, live);
        *depth = NamedDepth {
            overlap: max_overlap,
            predicted: max_predicted,
            complete: index_complete,
        };
        read
    }

    #[cold]
    #[inline(never)]
    fn name_kept(
        &self,
        facts: &RequestFacts<'_>,
        places: Option<&[u32]>,
        buffers: &mut Buffers,
        kept: &impl Fn(&RequestFacts<'_>, &[AffinityHolder], bool) -> Option<Option<usize>>,
        tested: bool,
    ) {
        let tokens = !facts.block_hashes.is_empty() && facts.hash_kind == HashKind::Token;
        let Some(index) = self.index.as_deref().filter(|_| tokens && self.lookup) else {
            return;
        };
        let Buffers {
            holders,
            kept: read,
            first,
            passing,
            depth,
            ..
        } = buffers;
        if kept(facts, untested(holders, tested), false) != Some(None) {
            return;
        }
        first.clear();
        first.extend_from_slice(holders);
        passing.clear();
        match places {
            None => passing.extend_from_slice(&self.within),
            Some(places) => {
                passing.resize(self.within.len(), 0);
                for &row in places {
                    let number = self.numbers.get(row as usize).copied().unwrap_or(NONE);
                    if number != NONE && is_set(&self.within, number as usize) {
                        set(passing, number as usize);
                    }
                }
            }
        }
        for holder in holders.iter() {
            let number = self.numbers.get(holder.row as usize);
            let number = number.copied().unwrap_or(NONE);
            if number != NONE {
                unset(passing, number as usize);
            }
        }
        let seed = facts.seed ^ SECOND_READ_STREAM;
        let mut draw = Draw::new(seed);
        index.deepest_into(
            facts.block_hashes,
            facts.block_size,
            passing,
            self.cap.saturating_mul(MORE_CAPS),
            &mut |under| below(&mut draw, under),
            read,
        );
        if !self.numbered() {
            read.clear();
        }
        read.sort_unstable_by_key(|&(number, depth)| {
            (std::cmp::Reverse(depth), drawn(seed, number))
        });
        holders.clear();
        for &(number, blocks) in read.iter() {
            let row = self.row_of.get(number as usize).copied().unwrap_or(NONE);
            if row != NONE {
                holders.push(AffinityHolder {
                    row,
                    overlap_blocks: blocks,
                    predicted_blocks: 0,
                });
            }
        }
        if let Some(deepest) = stand_kept(holders, first, self.cap, facts, kept) {
            depth.overlap = deepest;
            depth.predicted = 0;
        }
    }

    fn depths<'a>(
        &'a self,
        boundaries: &'a [u32],
        facts: &'a RequestFacts<'_>,
    ) -> impl Iterator<Item = usize> + 'a {
        let mut last = 0;
        boundaries.iter().filter_map(move |&boundary| {
            let depth = self.blocks_of(boundary as usize, facts) as usize;
            (depth != last).then(|| {
                last = depth;
                depth
            })
        })
    }

    fn under_one_block(&self, facts: &RequestFacts<'_>) -> bool {
        facts.block_hashes.len() < 2
            && facts.hash_kind == HashKind::Token
            && facts.prompt_tokens != 0
            && facts.prompt_tokens < facts.block_size_or(self.block)
    }

    fn fold_keys(&self, keys: &mut Vec<u64>, facts: &RequestFacts<'_>) {
        if self.under_one_block(facts) {
            return keys.clear();
        }
        let hashes = facts.block_hashes;
        let Some(boundaries) = self.boundaries.as_deref() else {
            return PrefixPredictor::fold_into(keys, facts.namespace_seed, hashes);
        };
        let deepest = match facts.hash_kind {
            HashKind::Token => self.depths(boundaries, facts).last().unwrap_or(0),
            HashKind::Text => 0,
        };
        let within = hashes.len().min(deepest);
        PrefixPredictor::fold_into(keys, facts.namespace_seed, &hashes[..within]);
        let mut kept = 0;
        for depth in self.depths(boundaries, facts) {
            if depth > keys.len() {
                break;
            }
            keys[kept] = keys[depth - 1];
            kept += 1;
        }
        keys.truncate(kept);
    }

    fn depth_of(&self, held: u32, facts: &RequestFacts<'_>) -> u32 {
        let Some(boundaries) = self.boundaries.as_deref() else {
            return held;
        };
        let last = (held as usize).checked_sub(1);
        let depth = last.and_then(|last| self.depths(boundaries, facts).nth(last));
        depth.map_or(0, count)
    }

    fn read_record(
        &self,
        record: &PrefixRecord,
        facts: &RequestFacts<'_>,
        reader: Reader,
        keys: &mut Vec<u64>,
        deepest: &mut Vec<WorkerId>,
    ) -> (u32, RecordRead) {
        self.fold_keys(keys, facts);
        let tick = tick_of(facts.now_micros);
        deepest.clear();
        if keys.is_empty() || record.retired() {
            let read = RecordRead {
                tick,
                blocks: 0,
                depth: 0,
                whole: true,
                fresh: false,
                epochs: record.epochs(),
                waits: false,
                reader,
            };
            return (0, read);
        }
        let every = Self::every_worker(facts.hash_kind, reader);
        let usable = |id: WorkerId| {
            self.row_by_id(id).is_some_and(|row| {
                // Not `debug_assert_eq!`: the closure would still capture its
                // operands in a release build.
                #[cfg(debug_assertions)]
                assert_eq!(
                    every || self.past_index(row),
                    self.recorded(facts.hash_kind, reader, Some(row)),
                    "the read's two parts are the rule"
                );
                every || self.past_index(row)
            })
        };
        let predictor = record.predictor.read();
        let found = predictor.deepest_among(keys, &usable);
        deepest.extend(found.holders());
        let (mut blocks, mut fresh) = (found.blocks(), found.fresh(tick));
        if Self::timed(facts.hash_kind, reader) {
            let at = stamp_of(facts.now_micros);
            if !found.stamped_within(at, reader.0) {
                let events = Reader::EVENTS;
                deepest.retain(|&id| self.spoken_row(id, facts.hash_kind, events).is_some());
                if deepest.is_empty() {
                    blocks = 0;
                }
            }
            // A repeat writes nothing and moves no stamp, so under a time the end is fresh only
            // if stamped at this instant.
            fresh = fresh && found.stamped_within(at, 0);
        }
        if record.retired() {
            deepest.clear();
            blocks = 0;
            fresh = false;
        }
        let read = RecordRead {
            tick,
            blocks,
            depth: self.depth_of(blocks, facts),
            whole: blocks as usize == keys.len(),
            fresh,
            // Acquire against the leaves' Release: a raise read here was
            // made behind the holder's own, which a hand-on's compare reads.
            epochs: record.epochs(),
            waits: false,
            reader,
        };
        (blocks, read)
    }

    fn read_written(
        &self,
        record: &PrefixRecord,
        facts: &RequestFacts<'_>,
        reader: Reader,
        (keys, deepest): (&mut Vec<u64>, &mut Vec<WorkerId>),
        waiting: &Waiting,
    ) -> (u32, RecordRead) {
        let (_, mut read) = self.read_record(record, facts, reader, keys, deepest);
        let timed = Self::timed(facts.hash_kind, reader);
        for write in waiting.standing(record, read.epochs.left) {
            let behind = timed && !write.stamped_within(stamp_of(facts.now_micros), reader.0);
            let word = if behind { Reader::EVENTS } else { reader };
            let spoken = self.spoken_row(write.target, facts.hash_kind, word);
            if spoken.is_none() {
                continue;
            }
            let blocks = shared(&write.keys, keys) as u32;
            if blocks < read.blocks || (blocks == read.blocks && !read.waits) {
                continue;
            }
            if blocks > read.blocks {
                deepest.clear();
                read = RecordRead {
                    blocks,
                    depth: self.depth_of(blocks, facts),
                    whole: blocks as usize == keys.len(),
                    fresh: false,
                    waits: true,
                    ..read
                };
            }
            if !deepest.contains(&write.target) {
                deepest.push(write.target);
            }
        }
        (read.depth, read)
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "the record, the request and its places, the read's two buffers and the thread's kept writes, and the naming's list and draw"
    )]
    fn name_recorded(
        &self,
        record: &PrefixRecord,
        facts: &RequestFacts<'_>,
        places: Option<&[u32]>,
        keys: &mut Vec<u64>,
        deepest: &mut Vec<WorkerId>,
        waiting: &Waiting,
        holders: &mut Vec<AffinityHolder>,
        draw: &mut Draw,
    ) -> (RecordRead, u32) {
        // A single decision reads by its table's reader.
        let reader = self.reader;
        let (blocks, read) = self.read_written(record, facts, reader, (keys, deepest), waiting);
        let base = holders.len();
        let room = self.cap.saturating_sub(base);
        if room == 0 {
            return (read, 0);
        }
        let mut seen = 0usize;
        for &id in deepest.iter() {
            let spoken = self.spoken_row(id, facts.hash_kind, reader);
            let Some(row) = spoken.filter(|&row| among(places, row)) else {
                continue;
            };
            let holder = AffinityHolder {
                row,
                overlap_blocks: 0,
                predicted_blocks: blocks,
            };
            seen += 1;
            if seen <= room {
                holders.push(holder);
            } else {
                let drawn = below(draw, count(seen)) as usize;
                if drawn < room {
                    holders[base + drawn] = holder;
                }
            }
        }
        (read, if seen > 0 { blocks } else { 0 })
    }

    #[inline(always)]
    fn name_warming(
        &self,
        facts: &RequestFacts<'_>,
        places: Option<&[u32]>,
        warming: &mut Vec<u32>,
        picked: &mut Vec<u32>,
        live: &mut Vec<(u32, u64)>,
    ) {
        let now = facts.now_micros;
        if self.warming.is_empty() || now < self.ruled.from {
            return;
        }
        let mut rows: &[(u32, u64)] = &self.warming;
        if now >= self.first_end || places.is_some() {
            live.clear();
            let live_among = |&&(row, until): &&(u32, u64)| now < until && among(places, row);
            live.extend(rows.iter().filter(live_among).copied());
            rows = live;
        }
        if rows.len() <= self.cap {
            warming.extend(rows.iter().map(|&(row, _)| row));
            return;
        }
        let mut draw = Draw::new(facts.seed ^ WARMING_STREAM);
        let (all, cap) = (count(rows.len()), count(self.cap));
        picked.clear();
        for last in all - cap..all {
            let at = below(&mut draw, last + 1);
            let taken = picked.contains(&at);
            picked.push(if taken { last } else { at });
        }
        let drawn = picked.iter().filter_map(|&at| rows.get(at as usize));
        warming.extend(drawn.map(|&(row, _)| row));
        warming.sort_unstable();
    }

    fn fill_sent(
        &self,
        sent: &[TenantId],
        blocks: u32,
        (workers, eligible): (&[Arc<dyn Worker>], Eligible<'_>),
        facts: &RequestFacts<'_>,
        column: &mut Column,
    ) {
        let later = millis(facts.now_micros.saturating_sub(self.read_at));
        column.stand(self.serial, &self.column, workers.len(), later);
        if blocks == 0 || sent.is_empty() {
            return;
        }
        let mut run = |mask: Option<&[u64]>| {
            for address in sent {
                self.by_address.rows_at(workers, address, |row| {
                    if let Some(entry) = column.write(row) {
                        entry.predicted_blocks = blocks;
                        column.note(row, blocks, mask);
                    }
                });
            }
        };
        match eligible {
            Eligible::All => run(None),
            Eligible::Bits(bits) => run(Some(bits)),
            Eligible::Places([]) => run(Some(&[])),
            Eligible::Places(_) => {
                with_buffers(|b| run(eligible.mask(workers.len(), &mut b.within, &mut false)));
            }
        }
    }

    fn side_tree(&self) -> Option<&TokenTree> {
        if !self.side_lent || self.holds {
            return None;
        }
        self.sent[sent_slot(HashKind::Token)].as_deref()
    }

    fn side_walks<'p>(
        &self,
        entry: &mut Entry<'p, impl SideKeys<'p>>,
    ) -> Option<(&Self, &TokenTree)> {
        let sent = self.side_tree()?;
        entry.names(sent.page_size()).then_some((self, sent))
    }

    fn prefill_key<'p>(
        &self,
        facts: &RequestFacts<'_>,
        keys: &impl SideKeys<'p>,
    ) -> Option<(TokenKey<'p>, u64)> {
        if facts.hash_kind != HashKind::Token
            || self.record.is_none()
            || !self.recorded(facts.hash_kind, self.side_reader, None)
        {
            return None;
        }
        let key = keys.prefill_token_key(facts.block_size_or(self.block).max(1) as usize)?;
        Some((key, keys.event_seed()))
    }

    #[cold]
    #[inline(never)]
    fn prefill_hashes(
        &self,
        (key, seed): &(TokenKey<'_>, u64),
        facts: &RequestFacts<'_>,
    ) -> Vec<u64> {
        let tokens = (key.page_tokens == 0).then(|| key.tokens.get(key.marker..));
        let Some(Some(tokens)) = tokens else {
            return Vec::new();
        };
        let block = facts.block_size_or(self.block) as usize;
        let end = tokens
            .len()
            .min(facts.block_hashes.len().saturating_mul(block));
        let chunk = block.min(end);
        if chunk == 0 {
            return Vec::new();
        }
        tokens[..end]
            .chunks_exact(chunk)
            .map(|p| content_hash_with_seed(p, *seed).0)
            .collect()
    }

    fn column_tree(&self) -> Option<&TokenTree> {
        if !self.column_lent || self.holds {
            return None;
        }
        self.sent[sent_slot(HashKind::Token)].as_deref()
    }

    #[inline(never)]
    fn column_key<'p>(
        &self,
        token_key: impl FnOnce(usize) -> Option<TokenKey<'p>>,
    ) -> Option<(&TokenTree, TokenKey<'p>)> {
        let sent = self.column_tree()?;
        Some((sent, token_key(sent.page_size())?))
    }

    fn fill(
        &self,
        facts: &RequestFacts<'_>,
        pred: Option<&[u64]>,
        (side, eligible): (bool, Eligible<'_>),
        buffers: &mut Buffers,
        column: &mut Column,
        rows: usize,
    ) -> Option<PrefixRead> {
        let reader = if side { self.side_reader } else { self.reader };
        let Buffers {
            kept,
            keys,
            deepest,
            within,
            waiting,
            ..
        } = buffers;
        let later = millis(facts.now_micros.saturating_sub(self.read_at));
        column.stand(self.serial, &self.column, rows, later);
        if facts.block_hashes.is_empty() {
            return None;
        }
        let mut built = false;
        let tokens = facts.hash_kind == HashKind::Token;
        let index = self.index.as_deref();
        if let Some(index) = index.filter(|_| tokens && self.heard_any) {
            index.deepest_into(
                facts.block_hashes,
                facts.block_size_or(self.block),
                &self.within,
                self.column.len(),
                &mut |_| 0,
                kept,
            );
            if !self.numbered() {
                kept.clear();
            }
            let mask = (!kept.is_empty())
                .then(|| eligible.mask(rows, within, &mut built))
                .flatten();
            for &(number, blocks) in kept.iter() {
                let row = self.row_of.get(number as usize).copied().unwrap_or(NONE);
                if let Some(entry) = column.write(row) {
                    entry.overlap_blocks = blocks;
                    column.note(row, blocks, mask);
                }
            }
        }
        if pred.is_some_and(<[u64]>::is_empty) {
            return None;
        }
        let speaks = self.recorded(facts.hash_kind, reader, None);
        let record = self.live_record().filter(|_| speaks)?;
        let (blocks, read) = with_hashes(facts, pred, |f| {
            self.read_written(record, f, reader, (keys, deepest), waiting)
        });
        let mask = (!deepest.is_empty())
            .then(|| eligible.mask(rows, within, &mut built))
            .flatten();
        for &id in deepest.iter() {
            let Some(row) = self.spoken_row(id, facts.hash_kind, reader) else {
                continue;
            };
            if let Some(entry) = column.write(row) {
                entry.predicted_blocks = blocks;
                column.note(row, blocks, mask);
            }
        }
        Some(PrefixRead { read })
    }
}

fn is_set(mask: &[u64], at: usize) -> bool {
    mask.get(at / 64)
        .is_some_and(|word| word & (1 << (at % 64)) != 0)
}

fn unset(mask: &mut [u64], at: usize) {
    if let Some(word) = mask.get_mut(at / 64) {
        *word &= !(1 << (at % 64));
    }
}

fn among(places: Option<&[u32]>, row: u32) -> bool {
    places.is_none_or(|places| places.binary_search(&row).is_ok())
}

#[derive(Clone, Copy, Debug)]
pub(super) enum Eligible<'a> {
    All,
    Bits(&'a [u64]),
    Places(&'a [u32]),
}

impl<'a> Eligible<'a> {
    pub(super) fn from_places(places: Option<&'a [u32]>, records: &'a PoolRecords) -> Self {
        match places {
            None => Self::All,
            Some([]) => Self::Bits(&[]),
            Some(p) => records.bits_of(p).map_or(Self::Places(p), Self::Bits),
        }
    }

    fn mask(self, rows: usize, own: &'a mut Vec<u64>, built: &mut bool) -> Option<&'a [u64]> {
        match self {
            Self::All => None,
            Self::Bits(bits) => Some(bits),
            Self::Places([]) => Some(&[]),
            Self::Places(places) => {
                if !*built {
                    own.clear();
                    own.resize(rows.div_ceil(64), 0);
                    places.iter().for_each(|&row| set(own, row as usize));
                    *built = true;
                }
                Some(own)
            }
        }
    }
}

fn untested(holders: &[AffinityHolder], tested: bool) -> &[AffinityHolder] {
    if tested {
        &[]
    } else {
        holders
    }
}

fn stand_kept(
    holders: &mut Vec<AffinityHolder>,
    first: &[AffinityHolder],
    cap: usize,
    facts: &RequestFacts<'_>,
    kept: &impl Fn(&RequestFacts<'_>, &[AffinityHolder], bool) -> Option<Option<usize>>,
) -> Option<u32> {
    let (mut stand, mut from) = (0, 0);
    while stand < cap {
        let rest = holders.get(from..).filter(|rest| !rest.is_empty());
        let Some(at) = rest.and_then(|rest| kept(facts, rest, false).flatten()) else {
            break;
        };
        holders.swap(stand, from + at);
        stand += 1;
        from += at + 1;
    }
    holders.truncate(stand);
    if holders.is_empty() {
        holders.extend_from_slice(first);
        None
    } else {
        let deepest = holders[0].overlap_blocks;
        holders.sort_unstable_by_key(|holder| holder.row);
        Some(deepest)
    }
}

#[derive(Debug, Default)]
pub(super) struct Column {
    entries: Vec<AffinityFacts>,
    of: u64,
    read: usize,
    later: u32,
    wrote: Vec<u32>,
    deepest: u32,
    shown: bool,
}

impl Column {
    const fn new() -> Self {
        Self {
            entries: Vec::new(),
            of: 0,
            read: 0,
            later: 0,
            wrote: Vec::new(),
            deepest: 0,
            shown: false,
        }
    }

    pub(super) fn rows(&self) -> &[AffinityFacts] {
        if self.shown {
            &self.entries
        } else {
            &[]
        }
    }

    pub(super) fn deepest(&self) -> u32 {
        self.deepest
    }

    #[inline(always)]
    fn note(&mut self, row: u32, blocks: u32, mask: Option<&[u64]>) {
        if blocks > self.deepest && mask.is_none_or(|bits| is_set(bits, row as usize)) {
            self.deepest = blocks;
        }
    }

    pub(super) fn rest(&mut self) {
        self.shown = false;
        self.deepest = 0;
    }

    #[inline(always)]
    fn stand(&mut self, serial: u64, table: &[AffinityFacts], rows: usize, later: u32) {
        self.shown = true;
        self.deepest = 0;
        let stands = self.of == serial && self.entries.len() == rows && self.later <= later;
        if stands {
            let aged = self.later;
            for &row in &self.wrote {
                let at = row as usize;
                if let (Some(entry), Some(read)) = (self.entries.get_mut(at), table.get(at)) {
                    *entry = AffinityFacts {
                        admitted_age_ms: read.admitted_age_ms.saturating_add(aged),
                        ..*read
                    };
                }
            }
            Self::age(&mut self.entries[..self.read], later - aged);
        } else {
            self.entries.clear();
            self.entries.extend_from_slice(table);
            Self::age(&mut self.entries, later);
            self.entries.resize(rows, AffinityFacts::default());
            self.of = serial;
            self.read = table.len().min(rows);
        }
        self.later = later;
        self.wrote.clear();
    }

    fn age(entries: &mut [AffinityFacts], by: u32) {
        if by > 0 {
            for entry in entries {
                entry.admitted_age_ms = entry.admitted_age_ms.saturating_add(by);
            }
        }
    }

    fn write(&mut self, row: u32) -> Option<&mut AffinityFacts> {
        let entry = self.entries[..self.read].get_mut(row as usize)?;
        self.wrote.push(row);
        Some(entry)
    }
}

#[derive(Default)]
struct Buffers {
    holders: Vec<AffinityHolder>,
    warming: Vec<u32>,
    kept: Vec<(u32, u32)>,
    keys: Vec<u64>,
    deepest: Vec<WorkerId>,
    picked: Vec<u32>,
    live: Vec<(u32, u64)>,
    within: Vec<u64>,
    first: Vec<AffinityHolder>,
    passing: Vec<u64>,
    refused: Vec<u64>,
    /// The column a single decision is handed where its profile is named
    /// no row.
    column: Column,
    waiting: Waiting,
    depth: NamedDepth,
}

impl Buffers {
    fn new() -> Self {
        Self {
            holders: Vec::new(),
            warming: Vec::new(),
            kept: Vec::new(),
            first: Vec::new(),
            keys: Vec::new(),
            deepest: Vec::new(),
            picked: Vec::new(),
            live: Vec::new(),
            within: Vec::new(),
            passing: Vec::new(),
            refused: Vec::new(),
            column: Column::new(),
            waiting: Waiting::new(),
            depth: NamedDepth::default(),
        }
    }
}

struct WaitingWrite {
    record: Arc<PrefixRecord>,
    keys: Vec<u64>,
    done: usize,
    target: WorkerId,
    epochs: RecordEpochs,
    stamp: Option<u32>,
}

impl WaitingWrite {
    fn stamped_within(&self, now: u32, within: u32) -> bool {
        self.stamp
            .is_some_and(|stamp| now.wrapping_sub(stamp) <= within)
    }

    fn stands(&self) -> bool {
        self.record.stands(self.target, self.epochs)
    }

    fn leave_out(&self) {
        if self.stands() {
            self.record.left_out.fetch_add(1, Ordering::Relaxed);
        }
    }
}

/// The calling thread's writes of a record that met a held lock, so no decision waits for that
/// lock; until written only the thread's own reads see them.
#[derive(Default)]
struct Waiting {
    writes: Vec<WaitingWrite>,
    spare: Vec<Vec<u64>>,
}

impl Waiting {
    const MOST: usize = 8;

    const fn new() -> Self {
        Self {
            writes: Vec::new(),
            spare: Vec::new(),
        }
    }

    #[inline]
    fn standing<'w>(
        &'w self,
        record: &'w PrefixRecord,
        left: u64,
    ) -> impl Iterator<Item = &'w WaitingWrite> {
        self.writes.iter().filter(move |w| {
            std::ptr::eq(&*w.record, record) && w.epochs.left == left && w.stands()
        })
    }

    #[inline(always)]
    fn take_leading(
        &mut self,
        record: &PrefixRecord,
        keys: &[u64],
        target: WorkerId,
        epochs: RecordEpochs,
    ) -> Option<usize> {
        let (mut i, mut found) = (0, None);
        while i < self.writes.len() {
            let write = &self.writes[i];
            let last = write.keys.last();
            let leads = last.is_some_and(|key| keys.get(write.keys.len() - 1) == Some(key));
            if !(leads && write.target == target && std::ptr::eq(&*write.record, record)) {
                i += 1;
                continue;
            }
            if !write.stands() {
                self.spare.push(self.writes.remove(i).keys);
                continue;
            }
            found.get_or_insert(i);
            i += 1;
        }
        let at = found.filter(|_| record.stands(target, epochs))?;
        let write = self.writes.remove(at);
        self.spare.push(write.keys);
        Some(write.done)
    }

    fn keep(
        &mut self,
        record: &Arc<PrefixRecord>,
        keys: &mut Vec<u64>,
        done: usize,
        target: WorkerId,
        read: RecordRead,
        stamp: Option<u32>,
    ) {
        if self.writes.len() >= Self::MOST {
            let evict = self.writes.iter().position(|w| !w.stands()).unwrap_or(0);
            let oldest = self.writes.remove(evict);
            oldest.leave_out();
            self.spare.push(oldest.keys);
        }
        let mut kept = self.spare.pop().unwrap_or_default();
        mem::swap(keys, &mut kept);
        self.writes.push(WaitingWrite {
            record: Arc::clone(record),
            keys: kept,
            done,
            target,
            epochs: read.epochs,
            stamp,
        });
    }

    fn write_on(&mut self, tick: u16) {
        while let Some(write) = self.writes.first_mut() {
            let (record, keys) = (&write.record, &write.keys);
            let (from, target, epochs) = (write.done, write.target, write.epochs);
            let done = match write.stamp {
                Some(stamp) => record.write(keys, from, target, tick, epochs, Kept(stamp)),
                None => record.write(keys, from, target, tick, epochs, ()),
            };
            if let Some(done) = done {
                write.done = done;
                return;
            }
            let write = self.writes.remove(0);
            self.spare.push(write.keys);
        }
    }
}

impl Drop for Waiting {
    fn drop(&mut self) {
        for write in &self.writes {
            write.leave_out();
        }
    }
}

#[inline(always)]
fn one_holder_a_row(holders: &mut Vec<AffinityHolder>) {
    holders.dedup_by(|next, named| {
        let same = next.row == named.row;
        if same {
            named.overlap_blocks = named.overlap_blocks.max(next.overlap_blocks);
            named.predicted_blocks = named.predicted_blocks.max(next.predicted_blocks);
        }
        same
    });
}

/// A key folds every block up to its own, so the keys part once.
fn shared(one: &[u64], other: &[u64]) -> usize {
    let (mut low, mut high) = (0, one.len().min(other.len()));
    while low < high {
        let middle = low + (high - low) / 2;
        if one.get(middle) == other.get(middle) {
            low = middle + 1;
        } else {
            high = middle;
        }
    }
    low
}

fn write_behind<S: Stamp>(
    record: &Arc<PrefixRecord>,
    buffers: &mut Buffers,
    read: &RecordRead,
    held: bool,
    target: WorkerId,
    stamp: S,
) {
    let Buffers { keys, waiting, .. } = buffers;
    let waited = waiting.take_leading(record, keys, target, read.epochs);
    let named = if held && !read.waits {
        read.blocks as usize
    } else {
        0
    };
    let known = named.max(waited.unwrap_or(0));
    let done = record.write(keys, known, target, read.tick, read.epochs, stamp);
    if let Some(done) = done.filter(|&done| done < keys.len()) {
        waiting.keep(record, keys, done, target, *read, stamp.stated());
    } else {
        waiting.write_on(read.tick);
    }
}

#[inline(always)]
fn write_picked<S: Stamp>(
    record: &Arc<PrefixRecord>,
    buffers: &mut Buffers,
    read: &RecordRead,
    held: bool,
    target: WorkerId,
    stamp: S,
) {
    if record.repeats(read, held) {
        buffers.waiting.write_on(read.tick);
    } else {
        write_behind(record, buffers, read, held, target, stamp);
    }
}

fn with_buffers<T>(with: impl FnOnce(&mut Buffers) -> T) -> T {
    let buffers = BUFFERS.with(Rc::clone);
    let Ok(mut buffers) = buffers.try_borrow_mut() else {
        // A decision asked for from inside this one, on this thread, takes buffers of its own.
        return with(&mut Buffers::new());
    };
    with(&mut buffers)
}

thread_local! {
    static BUFFERS: Rc<RefCell<Buffers>> = Rc::new(RefCell::new(Buffers::new()));
}

#[derive(Clone, Copy)]
struct Asked<'a> {
    affinity: &'a Affinity,
    spec: &'a AppliedSpec,
    workers: &'a [Arc<dyn Worker>],
    ids: &'a [WorkerId],
    model: &'a str,
    phase: Phase,
    now: u64,
}

/// `decide` keeps nothing of the rows; `token_key` and `text_key` are each called at most once.
#[expect(
    clippy::too_many_arguments,
    reason = "the list, what is kept beside it, the request's facts, its entry in each tree and the target its caller takes, and the decision"
)]
pub fn decide<'p>(
    affinity: &Affinity,
    pool: &PoolAffinity,
    spec: &AppliedSpec,
    workers: &[Arc<dyn Worker>],
    ids: &[WorkerId],
    facts: &mut RequestFacts<'_>,
    places: Option<&[u32]>,
    token_key: impl FnOnce(usize) -> Option<TokenKey<'p>>,
    text_key: impl FnOnce() -> Option<TextKey<'p>>,
    sends_to: impl Fn(&Target) -> bool,
    mut decide: impl FnMut(&mut RequestFacts<'_>) -> Decision,
) -> Decision {
    let engine = spec.engine();
    let mut pool = pool;
    if engine.matches_requests() {
        let rows = engine.names_holders(facts);
        if rows == 0 {
            return decide(facts);
        }
        pool = pool.of_rows(rows, spec);
    } else if engine.canary_holds_alone_for(facts.model, facts.phase) {
        return decide(facts);
    }
    let hashed = || None;
    let kept = |_: &RequestFacts<'_>, _: &[AffinityHolder], _: bool| None;
    decide_hashed::<Never>(
        affinity,
        pool,
        spec,
        workers,
        ids,
        facts,
        places,
        token_key,
        text_key,
        sends_to,
        hashed,
        &kept,
        Instant::now,
        |facts, _| decide(facts),
    )
}

pub(super) type Room = Option<(DecideOutcome, bool)>;

fn written_into(room: &mut Room, decision: Decision) -> &mut Decision {
    let answer = DecideOutcome {
        decision,
        lease: None,
        decode_session: Session::NONE,
    };
    &mut room.insert((answer, false)).0.decision
}

pub(super) trait Keeps<'r> {
    type Test: Fn(&RequestFacts<'_>, &[AffinityHolder], bool) -> Option<Option<usize>>;

    fn test(&self) -> &Self::Test;

    fn keep<'d>(
        &self,
        own: &'d mut Option<Decision>,
        make: impl FnOnce() -> Decision,
    ) -> &'d mut Decision
    where
        'r: 'd;

    fn took(&self) -> bool;
}

impl<'r, T> Keeps<'r> for T
where
    T: Fn(&RequestFacts<'_>, &[AffinityHolder], bool) -> Option<Option<usize>>,
{
    type Test = Self;

    #[inline(always)]
    fn test(&self) -> &Self {
        self
    }

    #[inline(always)]
    fn keep<'d>(
        &self,
        own: &'d mut Option<Decision>,
        make: impl FnOnce() -> Decision,
    ) -> &'d mut Decision
    where
        'r: 'd,
    {
        own.insert(make())
    }

    #[inline(always)]
    fn took(&self) -> bool {
        false
    }
}

pub(super) struct Lending<'a, T> {
    test: T,
    room: Cell<Option<&'a mut Room>>,
    took: Cell<bool>,
}

impl<'a, T> Lending<'a, T>
where
    T: Fn(&RequestFacts<'_>, &[AffinityHolder], bool) -> Option<Option<usize>>,
{
    #[inline(always)]
    pub(super) fn new(test: T, room: Option<&'a mut Room>) -> Self {
        Self {
            test,
            room: Cell::new(room),
            took: Cell::new(false),
        }
    }
}

impl<'a, T> Keeps<'a> for Lending<'a, T>
where
    T: Fn(&RequestFacts<'_>, &[AffinityHolder], bool) -> Option<Option<usize>>,
{
    type Test = T;

    #[inline(always)]
    fn test(&self) -> &T {
        &self.test
    }

    // Make first, then take the room: a panicking maker leaves the room as it was, and `took`
    // always means a room that holds a decision.
    #[inline(always)]
    fn keep<'d>(
        &self,
        own: &'d mut Option<Decision>,
        make: impl FnOnce() -> Decision,
    ) -> &'d mut Decision
    where
        'a: 'd,
    {
        let made = make();
        let Some(room) = self.room.take() else {
            return own.insert(made);
        };
        let kept = written_into(room, made);
        self.took.set(true);
        kept
    }

    #[inline(always)]
    fn took(&self) -> bool {
        self.took.get()
    }
}

pub(super) trait Again {
    const ASKS: bool;
}

pub(super) enum Never {}

impl Again for Never {
    const ASKS: bool = false;
}

#[inline(always)]
#[expect(
    clippy::too_many_arguments,
    reason = "what `decide` takes, the prompt's hashes where the request's making left them out, the pass's test of a holder, and the decision's instant"
)]
pub(super) fn decide_hashed<'p, 'h, A: Again>(
    affinity: &Affinity,
    pool: &PoolAffinity,
    spec: &AppliedSpec,
    workers: &[Arc<dyn Worker>],
    ids: &[WorkerId],
    facts: &mut RequestFacts<'_>,
    places: Option<&[u32]>,
    token_key: impl FnOnce(usize) -> Option<TokenKey<'p>>,
    text_key: impl FnOnce() -> Option<TextKey<'p>>,
    sends_to: impl Fn(&Target) -> bool,
    hashed: impl FnOnce() -> Option<&'h PromptHashes>,
    kept: &impl Fn(&RequestFacts<'_>, &[AffinityHolder], bool) -> Option<Option<usize>>,
    now: impl FnOnce() -> Instant,
    decide: impl FnMut(&mut RequestFacts<'_>, bool) -> Decision,
) -> Decision {
    let sends = |t: &Target, _: &str| sends_to(t);
    decide_hashed_lent::<A>(
        affinity, pool, spec, workers, ids, facts, places, token_key, text_key, sends, hashed,
        kept, now, decide,
    )
}

#[expect(clippy::too_many_arguments, reason = "what `decide_hashed` takes")]
pub(super) fn decide_hashed_lent<'p, 'h, 'r, A: Again>(
    affinity: &Affinity,
    pool: &PoolAffinity,
    spec: &AppliedSpec,
    workers: &[Arc<dyn Worker>],
    ids: &[WorkerId],
    facts: &mut RequestFacts<'_>,
    places: Option<&[u32]>,
    token_key: impl FnOnce(usize) -> Option<TokenKey<'p>>,
    text_key: impl FnOnce() -> Option<TextKey<'p>>,
    sends_to: impl Fn(&Target, &str) -> bool,
    hashed: impl FnOnce() -> Option<&'h PromptHashes>,
    kept: &impl Keeps<'r>,
    now: impl FnOnce() -> Instant,
    mut decide: impl FnMut(&mut RequestFacts<'_>, bool) -> Decision,
) -> Decision {
    let unread = !spec.engine().needs_for_phase(facts.phase).affinity;
    debug_assert!(
        !unread || !spec.engine().needs_for(facts.model, facts.phase).affinity,
        "a phase's needs hold the needs of each of its decisions"
    );
    if unread {
        return decide(facts, false);
    }
    if !facts.affinity.is_empty() || facts.named.is_some() {
        let mut decision = decide(facts, false);
        if spec
            .engine()
            .profile_reads_affinity(facts.model, facts.phase)
        {
            state(&mut decision, facts.feed(), facts, spec.block_size());
        }
        return decision;
    }
    debug_assert_eq!(workers.len(), ids.len(), "one id a worker of the list");
    let asked = Asked {
        affinity,
        spec,
        workers,
        ids,
        model: facts.model,
        phase: facts.phase,
        now: facts.now_micros,
    };
    with_buffers(|buffers| {
        pool.with_table(&asked, |table| {
            let model = table.canonical.as_deref().unwrap_or(&table.model);
            let sends = |t: &Target| sends_to(t, model);
            let keys = (token_key, text_key);
            table.decide::<A>(
                workers, facts, places, buffers, keys, sends, hashed, kept, now, decide,
            )
        })
    })
}

#[expect(
    clippy::too_many_arguments,
    reason = "what `decide_hashed` takes but a request's places, the count of leaves read ahead of the answer, and the answer"
)]
pub(super) fn decide_behind<'p, 'h>(
    affinity: &Affinity,
    pool: &PoolAffinity,
    spec: &AppliedSpec,
    workers: &[Arc<dyn Worker>],
    ids: &[WorkerId],
    facts: &mut RequestFacts<'_>,
    token_key: impl FnOnce(usize) -> Option<TokenKey<'p>>,
    text_key: impl FnOnce() -> Option<TextKey<'p>>,
    sends_to: impl Fn(&Target) -> bool,
    hashed: impl FnOnce() -> Option<&'h PromptHashes>,
    now: impl FnOnce() -> Instant,
    epochs: AffinityEpochs,
    made: Decision,
) -> Decision {
    let refused = Cell::new(false);
    decide_hashed_lent::<Never>(
        affinity,
        pool,
        spec,
        workers,
        ids,
        facts,
        None,
        token_key,
        text_key,
        |target, model| {
            if refused.get()
                || affinity.leaves.load(Ordering::Acquire) != epochs.leaves
                || !sends_to(target)
            {
                return false;
            }
            let stands = affinity.stands(model, target.id, epochs);
            refused.set(!stands);
            stands
        },
        hashed,
        &|_: &RequestFacts<'_>, _: &[AffinityHolder], _: bool| None,
        now,
        |_, _| made,
    )
}

pub(super) fn deepest_held(
    affinity: &Affinity,
    pool: &PoolAffinity,
    spec: &AppliedSpec,
    workers: &[Arc<dyn Worker>],
    ids: &[WorkerId],
    facts: &RequestFacts<'_>,
) -> u32 {
    debug_assert_eq!(workers.len(), ids.len(), "one id a worker of the list");
    let asked = Asked {
        affinity,
        spec,
        workers,
        ids,
        model: facts.model,
        phase: facts.phase,
        now: facts.now_micros,
    };
    with_buffers(|buffers| {
        pool.with_table(&asked, |table| table.deepest_held(facts, &mut buffers.kept))
    })
}

#[expect(
    clippy::too_many_arguments,
    reason = "the list as `decide` takes it, the phase a pair's request does not carry, and the column"
)]
fn column(
    affinity: &Affinity,
    pool: &PoolAffinity,
    spec: &AppliedSpec,
    workers: &[Arc<dyn Worker>],
    ids: &[WorkerId],
    phase: Phase,
    facts: &RequestFacts<'_>,
    column: &mut Column,
) -> Option<PrefixRead> {
    debug_assert_eq!(workers.len(), ids.len(), "one id a worker of the list");
    let asked = Asked {
        affinity,
        spec,
        workers,
        ids,
        model: facts.model,
        phase,
        now: facts.now_micros,
    };
    with_buffers(|b| {
        let all = (true, Eligible::All);
        pool.with_table(&asked, |t| {
            t.fill(facts, None, all, b, column, workers.len())
        })
    })
}

#[derive(Clone, Copy)]
pub(super) struct SideList<'a> {
    pub(super) pool: &'a PoolAffinity,
    pub(super) workers: &'a [Arc<dyn Worker>],
    pub(super) ids: &'a [WorkerId],
}

pub(super) trait SideKeys<'p>: Sized {
    fn token_key(self, page: usize) -> Option<TokenKey<'p>>;

    fn prefill_token_key(&self, page: usize) -> Option<TokenKey<'p>> {
        let _ = page;
        None
    }

    fn event_seed(&self) -> u64 {
        HashSeeds::PLAIN.event
    }
}

impl<'p, F: FnOnce(usize) -> Option<TokenKey<'p>>> SideKeys<'p> for F {
    #[inline(always)]
    fn token_key(self, page: usize) -> Option<TokenKey<'p>> {
        self(page)
    }
}

pub(super) struct MakerKeys<'m, M: RequestMaker + ?Sized>(pub(super) &'m M);

impl<'m, M: RequestMaker + ?Sized> SideKeys<'m> for MakerKeys<'m, M> {
    #[inline(always)]
    fn token_key(self, page: usize) -> Option<TokenKey<'m>> {
        self.0.token_key(page)
    }

    #[inline(always)]
    fn prefill_token_key(&self, page: usize) -> Option<TokenKey<'m>> {
        self.0.prefill_token_key(page)
    }

    #[inline(always)]
    fn event_seed(&self) -> u64 {
        self.0.event_seed()
    }
}

struct Entry<'p, T> {
    ask: Option<T>,
    named: Option<(usize, TokenKey<'p>)>,
}

impl<'p, T: SideKeys<'p>> Entry<'p, T> {
    fn names(&mut self, page: usize) -> bool {
        if let Some(ask) = self.ask.take() {
            self.named = ask.token_key(page).map(|key| (page, key));
        }
        self.named.as_ref().is_some_and(|(of, _)| *of == page)
    }
}

/// The tree holds no lock across `next`, so the other side's walk runs inside this one's.
fn walk_side<'w>(
    walks: Option<((&Table, &TokenTree), &TokenKey<'_>)>,
    workers: (&'w [Arc<dyn Worker>], Eligible<'_>),
    facts: &RequestFacts<'_>,
    column: &mut Column,
    decided: &mut Option<Decision>,
    address: impl Fn(&Decision) -> Option<&'w str>,
    next: impl FnOnce(&Column, &mut Option<Decision>),
) {
    let Some(((table, sent), key)) = walks else {
        return next(column, decided);
    };
    sent.match_and_insert_with(&key.tokens, |found| {
        let (matched, _) = tokens_behind(sent, key, found);
        let blocks = table.blocks_of(matched, facts);
        table.fill_sent(&found.matched_tenants, blocks, workers, facts, column);
        next(column, decided);
        decided.as_ref().and_then(&address)
    });
}

fn in_table<T>(
    (affinity, spec, facts): (&Affinity, &AppliedSpec, &RequestFacts<'_>),
    list: Option<SideList<'_>>,
    phase: Phase,
    with: impl FnOnce(Option<&Table>) -> T,
) -> T {
    let Some(SideList { pool, workers, ids }) = list else {
        return with(None);
    };
    debug_assert_eq!(workers.len(), ids.len(), "one id a worker of the list");
    let asked = Asked {
        affinity,
        spec,
        workers,
        ids,
        model: facts.model,
        phase,
        now: facts.now_micros,
    };
    pool.with_table(&asked, |table| with(Some(table)))
}

#[expect(
    clippy::too_many_arguments,
    reason = "what `decide_by_columns` takes, the request's entry in a tree, and its hashes where its making left them out"
)]
pub(super) fn decide_in_trees<'a, 'p, 'h, S>(
    affinity: &Affinity,
    spec: &AppliedSpec,
    facts: &RequestFacts<'_>,
    prefill: Option<impl Fn() -> SideList<'a>>,
    decode: impl Fn() -> SideList<'a>,
    (columns, places): (&mut [Column; 2], Eligible<'_>),
    scratch: &mut S,
    token_key: impl SideKeys<'p>,
    hashed: impl FnOnce() -> Option<&'h PromptHashes>,
    sends_to: impl Fn(&Target) -> bool,
    mut decide: impl FnMut(&mut S, &Column, &[AffinityFacts], &mut Decision),
    mut turn: impl FnMut(&mut S, &mut Decision, &[AffinityFacts], &[AffinityFacts]),
) -> Decision {
    let reads = |phase| spec.engine().needs_for_phase(phase).affinity;
    let [prefill_column, decode_column] = columns;
    prefill_column.rest();
    decode_column.rest();
    let prefill_list = prefill.filter(|_| reads(Phase::Prefill));
    let prefill_list = prefill_list.map(|list| list());
    let decode_list = reads(Phase::Decode).then(decode);
    let mut entry = Entry {
        ask: Some(token_key),
        named: None,
    };
    let mut hashed = Some(hashed);
    let mut in_tables = |prefill_table: Option<&Table>, decode_table: Option<&Table>| {
        let prefill_own = prefill_table.and_then(|table| {
            let sent = table.side_tree()?;
            let key = entry.ask.as_ref()?.prefill_token_key(sent.page_size())?;
            Some(((table, sent), key))
        });
        let prefill_shared = if prefill_own.is_none() {
            prefill_table.and_then(|table| table.side_walks(&mut entry))
        } else {
            None
        };
        let prefill_key = prefill_table
            .filter(|_| prefill_own.is_none() && prefill_shared.is_none())
            .zip(entry.ask.as_ref())
            .and_then(|(table, ask)| table.prefill_key(facts, ask));
        let decode_walks = decode_table.and_then(|table| table.side_walks(&mut entry));
        let key = entry.named.as_ref().map(|(_, key)| key);
        let prefill_walks = match (&prefill_own, prefill_shared.zip(key)) {
            (Some((side, own)), _) => Some((*side, own)),
            (None, shared) => shared,
        };
        let prefill_unwalked = prefill_table.filter(|_| prefill_walks.is_none());
        let decode_unwalked = decode_table.filter(|_| decode_walks.is_none());
        let unlisted = facts.block_hashes.is_empty()
            && (prefill_unwalked.is_some() || decode_unwalked.is_some());
        let mut whole = None;
        let listed = if unlisted {
            late_list(&mut whole, &mut hashed, facts)
        } else {
            facts
        };
        let prefill_hashes = prefill_unwalked
            .zip(prefill_key.as_ref())
            .map(|(table, key)| table.prefill_hashes(key, listed));
        let prefill_pred = prefill_hashes.as_deref();
        let fill = |table: Option<&Table>, list: Option<SideList<'_>>, c: &mut Column, (p, q)| {
            let (rows, table) = (list?.workers.len(), table?);
            with_buffers(|b| table.fill(listed, p, (true, q), b, c, rows))
        };
        let (p, d) = ((prefill_pred, places), (None, Eligible::All));
        let prefill_read = fill(prefill_unwalked, prefill_list, prefill_column, p);
        let decode_read = fill(decode_unwalked, decode_list, decode_column, d);
        let sent = OnceCell::new();
        let sent_for = |decision: &Decision, side| {
            let told = lease_events::stages_hear(decision, side);
            let to = || *sent.get_or_init(|| sent_to(decision, &sends_to).copied());
            told.then(to).flatten()
        };
        let prefill_workers = prefill_list.map_or(&[][..], |list| list.workers);
        let decode_workers = decode_list.map_or(&[][..], |list| list.workers);
        let prefill_address = |decision: &Decision| {
            let at = sent_for(decision, Side::Prefill)?.position as usize;
            Some(prefill_workers.get(at)?.url())
        };
        let decode_address = |decision: &Decision| {
            let at = sent_for(decision, Side::Decode)?.pair?.decode_position as usize;
            Some(decode_workers.get(at)?.url())
        };
        let mut decide_over = |prefills: &Column, decodes: &[AffinityFacts]| {
            let mut decision = undecided();
            decide(scratch, prefills, decodes, &mut decision);
            turn(scratch, &mut decision, prefills.rows(), decodes);
            decision
        };
        let mut decided = None;
        walk_side(
            prefill_walks,
            (prefill_workers, places),
            facts,
            prefill_column,
            &mut decided,
            prefill_address,
            |prefills, decided| {
                walk_side(
                    decode_walks.zip(key),
                    (decode_workers, Eligible::All),
                    facts,
                    decode_column,
                    decided,
                    decode_address,
                    |decodes, decided| *decided = Some(decide_over(prefills, decodes.rows())),
                );
            },
        );
        let (prefills, decodes) = (prefill_column.rows(), decode_column.rows());
        let decision = decided.unwrap_or_else(|| decide_over(prefill_column, decodes));
        if let (Some(read), Some(list)) = (prefill_read, prefill_list) {
            if let Some(sent) = sent_for(&decision, Side::Prefill) {
                with_hashes(listed, prefill_pred, |f| {
                    record_by_column(list.pool, Phase::Prefill, f, read, prefills, sent.id);
                });
            }
        }
        if let (Some(read), Some(list)) = (decode_read, decode_list) {
            if let Some(pair) = sent_for(&decision, Side::Decode).and_then(|sent| sent.pair) {
                let id = pair.decode_id;
                record_by_column(list.pool, Phase::Decode, listed, read, decodes, id);
            }
        }
        decision
    };
    let kept = (affinity, spec, facts);
    in_table(kept, prefill_list, Phase::Prefill, |prefill_table| {
        in_table(kept, decode_list, Phase::Decode, |decode_table| {
            in_tables(prefill_table, decode_table)
        })
    })
}

#[cold]
#[inline(never)]
fn late_list<'f, 'h: 'f>(
    whole: &'f mut Option<RequestFacts<'f>>,
    hashed: &mut Option<impl FnOnce() -> Option<&'h PromptHashes>>,
    facts: &'f RequestFacts<'f>,
) -> &'f RequestFacts<'f> {
    match hashed.take().and_then(|hashed| hashed()) {
        Some(hashes) => whole.insert(hashes.over(facts)),
        None => facts,
    }
}

pub(super) fn no_list<'h>() -> Option<&'h PromptHashes> {
    None
}

/// `prefill` and `decode` must return the same list on every call: the write after the pick
/// asks again.
#[inline(always)]
#[expect(
    clippy::too_many_arguments,
    reason = "what is kept, the request's facts, the two lists and their columns, the decision's scratch, the target its caller takes, the decision, what its caller turns in it and its room"
)]
pub(super) fn decide_by_columns<'a, 'p, S>(
    affinity: &Affinity,
    spec: &AppliedSpec,
    facts: &RequestFacts<'_>,
    prefill: Option<impl Fn() -> SideList<'a>>,
    decode: impl Fn() -> SideList<'a>,
    (columns, places): (&mut [Column; 2], Eligible<'_>),
    scratch: &mut S,
    token_key: impl SideKeys<'p>,
    sends_to: impl Fn(&Target) -> bool,
    decide: impl FnOnce(&mut S, &Column, &[AffinityFacts], &mut Decision),
    turn: impl FnOnce(&mut S, &mut Decision, &[AffinityFacts], &[AffinityFacts]),
    room: &mut Decision,
) {
    let reads = |phase| spec.engine().needs_for_phase(phase).affinity;
    let fill = |list: SideList<'_>, phase, column_of: &mut Column| {
        let SideList { pool, workers, ids } = list;
        column(affinity, pool, spec, workers, ids, phase, facts, column_of)
    };
    let [prefill_column, decode_column] = columns;
    prefill_column.rest();
    decode_column.rest();
    let mut prefill_hashes = None;
    let prefill_read = match &prefill {
        Some(list) if reads(Phase::Prefill) => {
            let list = list();
            in_table((affinity, spec, facts), Some(list), Phase::Prefill, |t| {
                let table = t?;
                prefill_hashes = table
                    .prefill_key(facts, &token_key)
                    .map(|key| table.prefill_hashes(&key, facts));
                let (pred, side) = (prefill_hashes.as_deref(), (true, places));
                with_buffers(|b| {
                    table.fill(facts, pred, side, b, prefill_column, list.workers.len())
                })
            })
        }
        _ => None,
    };
    let decode_read = if reads(Phase::Decode) {
        fill(decode(), Phase::Decode, decode_column)
    } else {
        None
    };
    let decode_column = decode_column.rows();
    decide(scratch, prefill_column, decode_column, room);
    let prefill_column = prefill_column.rows();
    turn(scratch, room, prefill_column, decode_column);
    let decision = &*room;
    let told = |side| lease_events::stages_hear(decision, side);
    let prefill_read = prefill_read.filter(|_| told(Side::Prefill));
    let decode_read = decode_read.filter(|_| told(Side::Decode));
    if prefill_read.is_none() && decode_read.is_none() {
        return;
    }
    let Some(sent) = sent_to(decision, sends_to) else {
        return;
    };
    if let (Some(read), Some(list)) = (prefill_read, &prefill) {
        let (pool, id) = (list().pool, sent.id);
        with_hashes(facts, prefill_hashes.as_deref(), |f| {
            record_by_column(pool, Phase::Prefill, f, read, prefill_column, id);
        });
    }
    if let (Some(read), Some(pair)) = (decode_read, sent.pair) {
        let (pool, id) = (decode().pool, pair.decode_id);
        record_by_column(pool, Phase::Decode, facts, read, decode_column, id);
    }
}

/// States in a decision's pick what its first target holds of the request ([`Overlap`]): that
/// worker's entry of `feed`, the rows the decision was given, whoever named them; no stage is
/// asked, and a worker the rows do not name states a miss. A worker named among a tree match's rows
/// ([`AffinityRows::tree`]) is stated the match's own two numbers ([`Overlap::in_tree`]), which the
/// classic policy's series divides; that policy observes them whoever it chose, so the two differ
/// where the pick is no holder or a draw past the cap left it out. A pair's first target is its
/// prefill: handed the prefills' column, the pick states what its prefill holds and nothing of the
/// decode. Nothing is stated where nobody was picked or the profile is not notified of the pick
/// ([`told_target`]), as a gateway's sticky map hands a request it places to no policy. `feed` is
/// handed, not the decision's facts, so a decision that reads none (a pin's answer) copies none.
/// `facts` give the request's size; `block` is the spec's block size, for a host that counted with
/// none. Callers ask it where the own profile reads it. It states no selection class.
pub(super) fn state(decision: &mut Decision, feed: Feed<'_>, facts: &RequestFacts<'_>, block: u32) {
    let Some(row) = told_target(decision).map(|target| target.position) else {
        return;
    };
    let tree = match feed {
        Feed::Named(named) => named.tree.filter(|_| named.names(row)),
        Feed::Column(_) => None,
    };
    let stated = match tree {
        Some(tree) => Overlap::in_tree(tree.matched, tree.of, false),
        None => Overlap::held(feed.entry_or_default(row), facts.blocks(block)),
    };
    if let Decision::Pick(pick) = decision {
        pick.targets.state(stated);
    }
}

pub(super) fn deepest(feed: Feed<'_>, places: Option<&[u32]>, request_blocks: u32) -> Overlap {
    let depth = |entry: &AffinityFacts| entry.overlap_blocks.max(entry.predicted_blocks);
    let entry = match feed {
        Feed::Named(named) => {
            let mut held = named
                .holders
                .iter()
                .filter(|holder| among(places, holder.row));
            if let Some(tree) = named.tree {
                return match held.next() {
                    Some(_) => Overlap::in_tree(tree.matched, tree.of, false),
                    None => Overlap::NONE,
                };
            }
            held.map(|holder| holder.facts()).max_by_key(depth)
        }
        Feed::Column(column) => match places {
            Some(places) => {
                let at = |&place: &u32| column.get(place as usize).copied();
                places.iter().filter_map(at).max_by_key(depth)
            }
            None => column.iter().copied().max_by_key(depth),
        },
    };
    entry.map_or(Overlap::NONE, |entry| Overlap::held(entry, request_blocks))
}

fn state_head(decision: &mut Decision, named: AffinityRows<'_>) {
    let Some(row) = told_target(decision).map(|target| target.position) else {
        return;
    };
    let Some(head) = named.tree.filter(|_| named.names(row)) else {
        return;
    };
    if let Decision::Pick(pick) = decision {
        pick.targets.state(Overlap::in_map(head.matched, head.of));
    }
}

pub(super) fn told_target(decision: &Decision) -> Option<&Target> {
    if !lease_events::stages_hear(decision, Side::Single) {
        return None;
    }
    decision.pick()?.targets.first()
}

fn with_hashes<'a, R>(
    facts: &RequestFacts<'a>,
    hashes: Option<&'a [u64]>,
    f: impl FnOnce(&RequestFacts<'a>) -> R,
) -> R {
    match hashes {
        Some(block_hashes) => f(&RequestFacts {
            block_hashes,
            ..*facts
        }),
        None => f(facts),
    }
}

fn record_by_column(
    pool: &PoolAffinity,
    phase: Phase,
    facts: &RequestFacts<'_>,
    read: PrefixRead,
    column: &[AffinityFacts],
    id: WorkerId,
) {
    let standing = pool.table.load();
    let table = standing.as_deref();
    let Some(table) = table.filter(|table| table.is_of(facts.model, phase)) else {
        return;
    };
    table.record_column(facts, read, column, id);
}

#[inline(always)]
fn write_by_column<S: Stamp>(
    table: &Table,
    record: &Arc<PrefixRecord>,
    facts: &RequestFacts<'_>,
    read: &RecordRead,
    held: bool,
    id: WorkerId,
    stamp: S,
) {
    if record.repeats(read, held) {
        return with_buffers(|buffers| buffers.waiting.write_on(read.tick));
    }
    with_buffers(|buffers| {
        table.fold_keys(&mut buffers.keys, facts);
        write_behind(record, buffers, read, held, id, stamp);
    });
}

impl PoolAffinity {
    /// It never goes back to no, so the decision after a request's making reads the same yes.
    #[inline]
    pub(super) fn holds_a_tree(&self) -> bool {
        self.trees.load(Ordering::Relaxed) == A_TREE
    }

    #[inline(always)]
    pub(super) fn of_rows(&self, rows: u16, spec: &AppliedSpec) -> &Self {
        if rows > 1 {
            self.later(rows, spec)
        } else {
            self
        }
    }

    #[cold]
    #[inline(never)]
    fn later(&self, rows: u16, spec: &AppliedSpec) -> &Self {
        let later = self.later.get_or_init(|| {
            let sets = 2..=spec.engine().most_rows();
            let rows = self.rows.get_or_init(Arc::default);
            sets.map(|by| Self {
                by,
                rows: OnceLock::from(Arc::clone(rows)),
                ..Self::default()
            })
            .collect()
        });
        later.get(usize::from(rows) - 2).unwrap_or(self)
    }

    fn with_table<T>(&self, asked: &Asked<'_>, with: impl FnOnce(&Table) -> T) -> T {
        let standing = self.table.load();
        let table = standing.as_deref();
        if let Some(table) = table.filter(|t| {
            t.is_of(asked.model, asked.phase)
                && t.stands_by_record()
                && t.stands_by_trees(asked.affinity)
        }) {
            let stands = asked.now.saturating_sub(table.read_at) < TABLE_STANDS_MICROS
                && table.stands_by_index();
            // One decision reads a new table; meanwhile the others use the current one.
            if stands || self.reading.swap(true, Ordering::AcqRel) {
                return with(table);
            }
            let table = {
                let _reading = Reading(&self.reading);
                self.read(asked)
            };
            return with(&table);
        }
        with(&self.read(asked))
    }

    fn read(&self, asked: &Asked<'_>) -> Arc<Table> {
        let kept = self.rows.get_or_init(Arc::default);
        let table = Arc::new(match self.by {
            0 => Table::read::<false>(asked, None, kept),
            by => Table::read::<true>(asked, asked.spec.engine().rows_named_by(by), kept),
        });
        let found = if table.side_tree().is_some() {
            A_TREE
        } else {
            NO_TREE
        };
        self.trees.fetch_max(found, Ordering::Relaxed);
        self.table.store(Some(Arc::clone(&table)));
        table
    }

    #[inline]
    pub(super) fn sides_may_walk(
        spec: &AppliedSpec,
        kind: HashKind,
        prefill: &Self,
        decode: &Self,
    ) -> bool {
        let words = [prefill, decode].map(|pool| pool.trees.load(Ordering::Relaxed));
        if words == [NO_TREE; 2] {
            return false;
        }
        kind == HashKind::Token && (words.contains(&A_TREE) || Self::settle(spec, prefill, decode))
    }

    #[cold]
    #[inline(never)]
    fn settle(spec: &AppliedSpec, prefill: &Self, decode: &Self) -> bool {
        let mut may = false;
        for (pool, phase) in [(prefill, Phase::Prefill), (decode, Phase::Decode)] {
            if !spec.engine().needs_for_phase(phase).affinity {
                pool.trees.fetch_max(NO_TREE, Ordering::Relaxed);
            }
            may |= pool.trees.load(Ordering::Relaxed) != NO_TREE;
        }
        may
    }
}

pub(super) fn sent_target(
    decision: &Decision,
    sends_to: impl Fn(&Target) -> bool,
) -> Option<&Target> {
    told_target(decision)?;
    sent_to(decision, sends_to)
}

fn sent_to(decision: &Decision, sends_to: impl Fn(&Target) -> bool) -> Option<&Target> {
    let mut targets = decision.pick()?.targets.iter();
    targets.find(|target| sends_to(target))
}

fn sent_address<'w>(
    workers: &'w [Arc<dyn Worker>],
    decision: &Decision,
    sends_to: impl Fn(&Target) -> bool,
) -> Option<&'w str> {
    let target = sent_target(decision, sends_to)?;
    Some(workers.get(target.position as usize)?.url())
}

type Over<'a, 'w> = dyn FnMut(&[TenantId], TreeMatch, u32) -> Option<&'w str> + 'a;

fn bytes_behind(text: &str, marker: usize, matched: usize) -> usize {
    let matched = text.chars().take(matched);
    matched.skip(marker).map(char::len_utf8).sum()
}

impl Table {
    #[inline]
    fn record_column(
        &self,
        facts: &RequestFacts<'_>,
        read: PrefixRead,
        column: &[AffinityFacts],
        id: WorkerId,
    ) {
        let (Some(record), Some(row)) = (self.live_record(), self.row_by_id(id)) else {
            return;
        };
        let held = || {
            column
                .get(row as usize)
                .is_some_and(|sent| read.found(sent))
        };
        match self.speaks(facts.hash_kind, read.read.reader, Some(row)) {
            Speaks::No => {}
            Speaks::Plain => write_by_column(self, record, facts, &read.read, held(), id, ()),
            Speaks::Timed => {
                let stamp = stamp_of(facts.now_micros);
                write_by_column(self, record, facts, &read.read, held(), id, stamp);
            }
        }
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "the list, the request's facts and its places, the buffers, its entry in each tree and the target its caller takes, its hashes where its making left them out, the pass's test of a holder, the decision's instant, and the decision"
    )]
    fn decide<'p, 'h, 'r, A: Again>(
        &self,
        workers: &[Arc<dyn Worker>],
        facts: &mut RequestFacts<'_>,
        places: Option<&[u32]>,
        buffers: &mut Buffers,
        (token_key, text_key): (
            impl FnOnce(usize) -> Option<TokenKey<'p>>,
            impl FnOnce() -> Option<TextKey<'p>>,
        ),
        sends_to: impl Fn(&Target) -> bool,
        hashed: impl FnOnce() -> Option<&'h PromptHashes>,
        kept: &impl Keeps<'r>,
        now: impl FnOnce() -> Instant,
        mut decide: impl FnMut(&mut RequestFacts<'_>, bool) -> Decision,
    ) -> Decision {
        if !self.reads {
            return decide(facts, false);
        }
        if self.cap == 0 {
            let unlisted = facts.block_hashes.is_empty() && facts.hash_kind == HashKind::Token;
            if self.column_lent && unlisted {
                if let Some((sent, key)) = self.column_key(token_key) {
                    let decide = |facts: &mut RequestFacts<'_>| decide(facts, false);
                    let tree = (sent, &key);
                    return self
                        .decide_by_column_in_tree(tree, workers, facts, buffers, sends_to, decide);
                }
            }
            let whole = hashed().map(|hashes| hashes.over(facts));
            let facts = whole.as_ref().unwrap_or(facts);
            let decide = |facts: &mut RequestFacts<'_>| decide(facts, false);
            return self.decide_by_column(facts, buffers, sends_to, decide);
        }
        if let Some(placed) = self.placed.as_ref() {
            let lent = token_key(1).map(|key| (placed, key));
            let facts = &*facts;
            let decide = |facts: &mut RequestFacts<'_>| decide(facts, false);
            return self.decide_in_map(
                lent,
                kept.test(),
                now,
                sends_to,
                workers,
                facts,
                places,
                buffers,
                decide,
            );
        }
        let sent = self.sent[sent_slot(facts.hash_kind)].as_deref();
        let keyed = sent.and_then(|sent| Some((sent, token_key(sent.page_size())?)));
        if let Some((sent, key)) = keyed {
            let facts = &*facts;
            let walk = |over: &mut Over<'_, '_>| {
                sent.match_and_insert_with(&key.tokens, |found| {
                    let (matched, of) = tokens_behind(sent, &key, found);
                    let tree = stated_by(&key, facts.hash_kind, matched, of);
                    over(&found.matched_tenants, tree, self.blocks_of(matched, facts))
                });
            };
            let tree = (walk, sends_to, kept);
            return self.decide_in_tree::<A>(tree, workers, facts, places, buffers, decide);
        }
        let text = facts.hash_kind == HashKind::Text;
        let sent = self.sent_text.as_deref().filter(|_| text);
        if let Some((sent, key)) = sent.and_then(|sent| Some((sent, text_key()?))) {
            let facts = &*facts;
            let walk = |over: &mut Over<'_, '_>| {
                sent.match_and_insert_with(&key.text, |found| {
                    // Both counts are sized in UTF-8 bytes so multi-byte scripts match
                    // `TEXT_BYTES_PER_TOKEN` and the classic gateway's `select_worker_with_text`.
                    let ascii = found.input_char_count == key.text.len();
                    let marker_bytes = if key.marker == 0 {
                        0
                    } else if ascii {
                        key.marker
                    } else {
                        key.text.chars().take(key.marker).map(char::len_utf8).sum()
                    };
                    let of_bytes = key.text.len().saturating_sub(marker_bytes);
                    let chars = found.matched_char_count.saturating_sub(key.marker);
                    let bytes = if chars == 0 {
                        0
                    } else if found.matched_char_count == found.input_char_count {
                        of_bytes
                    } else if ascii {
                        chars
                    } else {
                        bytes_behind(&key.text, key.marker, found.matched_char_count)
                    };
                    let tree = TreeMatch::new(count(bytes), count(of_bytes));
                    over(
                        &found.matched_tenants,
                        tree,
                        self.blocks_of_text(bytes, facts),
                    )
                });
            };
            let tree = (walk, sends_to, kept);
            return self.decide_in_tree::<A>(tree, workers, facts, places, buffers, decide);
        }
        let whole = self.hashes.then(hashed).flatten();
        let whole = whole.map(|hashes| hashes.over(facts));
        let facts = whole.as_ref().unwrap_or(facts);
        let read = self.name(facts, places, buffers);
        let full = buffers.holders.len() >= self.cap;
        if full {
            buffers.depth.complete = false;
        }
        let mut decision;
        if A::ASKS && full && self.draw_asks_looked && places.is_none() {
            let named = AffinityRows {
                cap: Cap::Filled,
                ..self.named_rows(buffers)
            };
            decision = decide(
                &mut RequestFacts {
                    named: Some(named),
                    ..*facts
                },
                true,
            );
            if let Some(tested) = decision.asks_again() {
                let mut capped = |facts: &mut RequestFacts<'_>| decide(facts, true);
                let test = kept.test();
                decision = self.asked_again(tested, facts, places, buffers, test, &mut capped);
            } else {
                self.state_named(&mut decision, buffers, facts);
            }
        } else {
            if full {
                self.name_kept(facts, places, buffers, kept.test(), false);
            }
            let named = self.named_rows(buffers);
            decision = decide(
                &mut RequestFacts {
                    named: Some(named),
                    ..*facts
                },
                false,
            );
            self.state_named(&mut decision, buffers, facts);
        }
        let (Some(read), Some(record)) = (read, self.live_record()) else {
            return decision;
        };
        let (kind, reader) = (facts.hash_kind, read.reader);
        let Some(target) = sent_target(&decision, sends_to) else {
            return decision;
        };
        match self.speaks(kind, reader, Some(target.position)) {
            Speaks::No => {}
            Speaks::Plain => {
                let held = buffers.deepest.contains(&target.id);
                write_picked(record, buffers, &read, held, target.id, ());
            }
            Speaks::Timed => {
                let held = buffers.deepest.contains(&target.id);
                let stamp = stamp_of(facts.now_micros);
                write_picked(record, buffers, &read, held, target.id, stamp);
            }
        }
        decision
    }

    #[cold]
    #[inline(never)]
    fn asked_again(
        &self,
        tested: bool,
        facts: &RequestFacts<'_>,
        places: Option<&[u32]>,
        buffers: &mut Buffers,
        kept: &impl Fn(&RequestFacts<'_>, &[AffinityHolder], bool) -> Option<Option<usize>>,
        decide: &mut impl FnMut(&mut RequestFacts<'_>) -> Decision,
    ) -> Decision {
        debug_assert!(
            buffers.holders.len() >= self.cap,
            "a naming under its cap asks nothing"
        );
        self.name_kept(facts, places, buffers, kept, tested);
        let named = AffinityRows {
            cap: Cap::ReadPast,
            ..self.named_rows(buffers)
        };
        let mut decision = decide(&mut RequestFacts {
            named: Some(named),
            ..*facts
        });
        debug_assert!(
            decision.asks_again().is_none(),
            "a decision that is asked again is made"
        );
        self.state_named(&mut decision, buffers, facts);
        decision
    }

    #[cold]
    #[inline(never)]
    fn sent_drawn<'a>(
        &self,
        (sent, blocks, tree): (impl IntoIterator<Item = &'a str>, u32, Option<TreeMatch>),
        (workers, places): (&[Arc<dyn Worker>], Option<&[u32]>),
        facts: &RequestFacts<'_>,
        buffers: &mut Buffers,
        kept: &impl Fn(&RequestFacts<'_>, &[AffinityHolder], bool) -> Option<Option<usize>>,
        decide: &mut impl FnMut(&mut RequestFacts<'_>) -> Decision,
    ) -> Decision {
        let decision = decide(&mut RequestFacts {
            named: Some(AffinityRows {
                cap: Cap::Filled,
                ..self.named_with(buffers, tree)
            }),
            ..*facts
        });
        let Some(tested) = decision.asks_again() else {
            return decision;
        };
        self.sent_kept(sent, blocks, workers, facts, places, buffers, kept, tested);
        let decision = decide(&mut RequestFacts {
            named: Some(AffinityRows {
                cap: Cap::ReadPast,
                ..self.named_with(buffers, tree)
            }),
            ..*facts
        });
        debug_assert!(
            decision.asks_again().is_none(),
            "a decision that is asked again is made"
        );
        decision
    }

    fn named_rows<'b>(&self, buffers: &'b Buffers) -> AffinityRows<'b> {
        AffinityRows {
            holders: &buffers.holders,
            warming: &buffers.warming,
            thin: self.ruled.thin,
            mean_in_flight: None,
            drawn_idle_peer: false,
            tree: None,
            cap: Cap::Unsaid,
        }
    }

    fn named_with<'b>(&self, buffers: &'b Buffers, tree: Option<TreeMatch>) -> AffinityRows<'b> {
        AffinityRows {
            tree,
            ..self.named_rows(buffers)
        }
    }

    /// States the pick of a decision made over the table's named rows ([`state`]),
    /// where the request's own profile reads affinity.
    #[inline]
    fn state_named(&self, decision: &mut Decision, buffers: &Buffers, facts: &RequestFacts<'_>) {
        if !self.states {
            return;
        }
        if buffers.holders.is_empty() {
            state_miss_or_slow(decision, facts, &self.selection);
            return;
        }
        state_holders_slow(
            decision,
            &buffers.holders,
            facts,
            &self.selection,
            &buffers.depth,
        );
    }

    /// How many of the request's blocks a token tree's match of `tokens`
    /// tokens holds, counted as the stages count ([`blocks_within`]): by the
    /// host's block size, or the spec's where it counted with none. The
    /// tree's page plays no part.
    fn blocks_of(&self, tokens: usize, facts: &RequestFacts<'_>) -> u32 {
        let block = facts.block_size_or(self.block);
        blocks_within(count(tokens), facts.hash_kind, block)
    }

    fn blocks_of_text(&self, bytes: usize, facts: &RequestFacts<'_>) -> u32 {
        count(bytes) / facts.block_size_or(self.block).max(1)
    }

    fn decide_in_tree<'w, 'r, A: Again>(
        &self,
        (walk, sends_to, kept): (
            impl FnOnce(&mut Over<'_, 'w>),
            impl Fn(&Target) -> bool,
            &impl Keeps<'r>,
        ),
        workers: &'w [Arc<dyn Worker>],
        facts: &RequestFacts<'_>,
        places: Option<&[u32]>,
        buffers: &mut Buffers,
        mut decide: impl FnMut(&mut RequestFacts<'_>, bool) -> Decision,
    ) -> Decision {
        let (hand, kept) = (kept, kept.test());
        let mut decide_over =
            |buffers: &mut Buffers, holders: &[TenantId], tree: Option<TreeMatch>, blocks: u32| {
                let found = tree.is_some_and(|tree| tree.matched > 0);
                let holders = if found { holders } else { &[] };
                let sent = holders.iter().map(|tenant| &**tenant);
                let seen = self.name_sent(sent.clone(), blocks, workers, facts, places, buffers);
                if seen > self.cap {
                    if A::ASKS && self.draw_asks && places.is_none() {
                        let (rows, list) = ((sent, blocks, tree), (workers, places));
                        let mut capped = |facts: &mut RequestFacts<'_>| decide(facts, true);
                        return self.sent_drawn(rows, list, facts, buffers, kept, &mut capped);
                    }
                    self.sent_kept(sent, blocks, workers, facts, places, buffers, kept, false);
                }
                decide(
                    &mut RequestFacts {
                        named: Some(self.named_with(buffers, tree)),
                        ..*facts
                    },
                    false,
                )
            };
        let mut decided = None;
        walk(&mut |holders, tree, blocks| {
            // Kept in the keeper's room where one is lent, else in `decided`.
            let decision = hand.keep(&mut decided, || {
                decide_over(buffers, holders, Some(tree), blocks)
            });
            if self.states {
                state_tree_slow(decision, &buffers.holders, &tree, facts, &self.selection);
            }
            sent_address(workers, decision, &sends_to)
        });
        if hand.took() {
            return undecided();
        }
        decided.unwrap_or_else(|| {
            let mut decision = decide_over(buffers, &[], None, 0);
            self.state_named(&mut decision, buffers, facts);
            decision
        })
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "the map with the request's entry in it, the pass's test of a holder, the decision's instant, the target the caller takes, the list, the request's facts and its places, the buffers, and the decision"
    )]
    fn decide_in_map(
        &self,
        lent: Option<(&Placed, TokenKey<'_>)>,
        kept: &impl Fn(&RequestFacts<'_>, &[AffinityHolder], bool) -> Option<Option<usize>>,
        now: impl FnOnce() -> Instant,
        sends_to: impl Fn(&Target) -> bool,
        workers: &[Arc<dyn Worker>],
        facts: &RequestFacts<'_>,
        places: Option<&[u32]>,
        buffers: &mut Buffers,
        mut decide: impl FnMut(&mut RequestFacts<'_>) -> Decision,
    ) -> Decision {
        let reached = lent.as_ref().and_then(|(placed, key)| {
            if key.page_tokens != 0 {
                return None;
            }
            let ids = key.tokens.get(key.marker..)?;
            let marker = match *key.tokens.get(..key.marker)? {
                [] => None,
                [first, second] => Some([first, second]),
                _ => return None,
            };
            let reached = placed.boundaries.partition_point(|&end| end <= ids.len());
            let reached = placed.boundaries.get(..reached)?;
            (!reached.is_empty()).then_some((*placed, marker, ids, reached))
        });
        let reached = reached.map(|reached| (reached, now()));
        let mut head = None;
        if let Some(((placed, marker, ids, reached), now)) = reached {
            for &end in reached.iter().rev() {
                let key = (end, hash_token_head(marker, &ids[..end]));
                let blocks = self.blocks_of(end, facts);
                let named = live_holders_in(&placed.map, key, now, placed.ttl, |holders| {
                    let sent = holders.iter().map(|holder| holder.worker_url.as_str());
                    self.name_sent(sent, blocks, workers, facts, places, buffers);
                    !buffers.holders.is_empty()
                });
                // The test is asked once the key's guard is let go: it
                // reads the workers' records, and nothing of the map.
                if named == Some(true) && kept(facts, &buffers.holders, true) != Some(None) {
                    head = Some(end);
                    break;
                }
            }
        }
        if head.is_none() {
            self.name_sent(std::iter::empty(), 0, workers, facts, places, buffers);
        }
        let tree = reached
            .map(|((_, _, ids, _), _)| TreeMatch::head(count(head.unwrap_or(0)), count(ids.len())));
        let named = self.named_with(buffers, tree);
        let mut decision = decide(&mut RequestFacts {
            named: Some(named),
            ..*facts
        });
        debug_assert!(!self.states, "the table of a lent map states no share");
        if self.states_head {
            state_head(&mut decision, named);
        }
        if let Some(((placed, marker, ids, reached), now)) = reached {
            if let Some(address) = sent_address(workers, &decision, &sends_to) {
                record_in(&placed.map, marker, ids, reached, address, now, placed.ttl);
            }
        }
        decision
    }

    fn decide_by_column(
        &self,
        facts: &RequestFacts<'_>,
        buffers: &mut Buffers,
        sends_to: impl Fn(&Target) -> bool,
        decide: impl FnOnce(&mut RequestFacts<'_>) -> Decision,
    ) -> Decision {
        let mut column = mem::take(&mut buffers.column);
        let n = self.column.len();
        let read = self.fill(facts, None, (false, Eligible::All), buffers, &mut column, n);
        let mut decision = decide(&mut RequestFacts {
            affinity: column.rows(),
            ..*facts
        });
        if self.states {
            state(
                &mut decision,
                Feed::Column(column.rows()),
                facts,
                self.block,
            );
        }
        buffers.column = column;
        let (Some(read), Some(record)) = (read, self.live_record()) else {
            return decision;
        };
        let (kind, reader) = (facts.hash_kind, read.read.reader);
        let Some(target) = sent_target(&decision, sends_to) else {
            return decision;
        };
        let held = |buffers: &Buffers| {
            let sent = buffers.column.rows().get(target.position as usize);
            sent.is_some_and(|sent| read.found(sent))
        };
        match self.speaks(kind, reader, Some(target.position)) {
            Speaks::No => {}
            Speaks::Plain => {
                let held = held(buffers);
                write_picked(record, buffers, &read.read, held, target.id, ());
            }
            Speaks::Timed => {
                let (held, stamp) = (held(buffers), stamp_of(facts.now_micros));
                write_picked(record, buffers, &read.read, held, target.id, stamp);
            }
        }
        decision
    }

    #[inline(never)]
    fn decide_by_column_in_tree(
        &self,
        (sent, key): (&TokenTree, &TokenKey<'_>),
        workers: &[Arc<dyn Worker>],
        facts: &RequestFacts<'_>,
        buffers: &mut Buffers,
        sends_to: impl Fn(&Target) -> bool,
        mut decide: impl FnMut(&mut RequestFacts<'_>) -> Decision,
    ) -> Decision {
        let mut column = mem::take(&mut buffers.column);
        let mut over = |column: &Column| {
            let mut decision = decide(&mut RequestFacts {
                affinity: column.rows(),
                ..*facts
            });
            if self.states {
                state(
                    &mut decision,
                    Feed::Column(column.rows()),
                    facts,
                    self.block,
                );
            }
            decision
        };
        let mut decided = None;
        let w = (workers, Eligible::All);
        sent.match_and_insert_with(&key.tokens, |found| {
            let (matched, _) = tokens_behind(sent, key, found);
            let blocks = self.blocks_of(matched, facts);
            self.fill_sent(&found.matched_tenants, blocks, w, facts, &mut column);
            let decision = decided.insert(over(&column));
            sent_address(workers, decision, &sends_to)
        });
        let decision = decided.unwrap_or_else(|| {
            self.fill_sent(&[], 0, w, facts, &mut column);
            over(&column)
        });
        buffers.column = column;
        decision
    }
}

#[cfg(test)]
#[path = "../../../tests/unit/engine/in_process/overlap/tests.rs"]
mod tests;
