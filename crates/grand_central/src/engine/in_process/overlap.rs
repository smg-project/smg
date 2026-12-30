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
use super::peer_groups::PeerGroups;
#[cfg(test)]
use crate::tracking::prefix_predictor::tests::note_walk_steps;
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
            blocks_within, units_within, AffinityFacts, AffinityHolder, AffinityRows, Candidate,
            Cap, HardExclusions, HashKind, Phase, RequestFacts, Session, TreeMatch, WorkerId,
        },
        warm_up::WarmUpState,
    },
    tracking::{
        lease::Side,
        prefix_predictor::{PrefixPredictor, SweepSim},
    },
    Draw,
};

const NONE: u32 = u32::MAX;

const TABLE_STANDS_MICROS: u64 = 1_000_000;

/// The index numbers a table maps. An index hands numbers out from zero and
/// takes them back, so a number at or past this one is read as not indexed.
pub(super) const NUMBERS: usize = 1 << 16;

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

    /// Which of its workers read from each other. A host that keeps the default names no peer.
    fn peers(&self) -> Option<&PeerGroups> {
        None
    }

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
            }
        },
    );
    keep_within_groups(Some(groups), block_hashes, block_size, cap, below, kept);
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
    kept.clear();
    let holders = holders.into_iter();
    kept.extend(holders.filter(|&(worker, _)| is_set(within, worker as usize)));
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
    if let Some(groups) = groups {
        let table = groups.read();
        let mut prefixes = PREFIXES.try_with(Cell::take).unwrap_or_default();
        prefixes.clear();
        kept.retain_mut(|(worker, depth)| {
            let Some(view) = table.view(*worker) else {
                return true;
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
    }
    keep_deepest(kept, cap, below);
}

fn keep_deepest(kept: &mut Vec<(u32, u32)>, cap: usize, below: &mut dyn FnMut(u32) -> u32) {
    if kept.len() <= cap {
        return;
    }
    kept.sort_unstable_by_key(|&(_, depth)| std::cmp::Reverse(depth));
    let Some(&(_, cut)) = kept.get(cap) else {
        return;
    };
    let from = kept.partition_point(|&(_, depth)| depth > cut);
    let until = kept.partition_point(|&(_, depth)| depth >= cut);
    let room = cap.saturating_sub(from);
    for taken in 0..room {
        let left = until - from - taken;
        if left < 2 {
            break;
        }
        let left = u32::try_from(left).unwrap_or(u32::MAX);
        let drawn = below(left).min(left - 1) as usize;
        kept.swap(from + taken, from + taken + drawn);
    }
    kept.truncate(cap);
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

#[derive(Clone, Default)]
struct FlushedEpochs {
    all_epoch: u64,
    all: WorkerEpochs,
    by_model: FxHashMap<Box<str>, (u64, WorkerEpochs)>,
}

impl FlushedEpochs {
    fn latest_for(&self, model: &str) -> u64 {
        self.all_epoch
            .max(self.by_model.get(model).map_or(0, |&(at, _)| at))
    }

    fn flushed_after(&self, model: &str, worker: WorkerId, since: u64) -> bool {
        let after = |e: &WorkerEpochs| e.get(&worker).is_some_and(|&at| at > since);
        after(&self.all) || self.by_model.get(model).is_some_and(|(_, e)| after(e))
    }
}

struct FlushHistory {
    cur: Arc<FlushedEpochs>,
    prev: Option<Arc<FlushedEpochs>>,
}

#[derive(Default)]
struct FlushEpochs {
    epoch: AtomicU64,
    by_worker: ArcSwapOption<FlushHistory>,
    updating: Mutex<()>,
}

impl FlushEpochs {
    #[cold]
    #[inline(never)]
    fn flushed_after(&self, model: &str, worker: WorkerId, since: u64) -> bool {
        let guard = self.by_worker.load();
        guard
            .as_deref()
            .is_some_and(|h| h.cur.flushed_after(model, worker, since))
    }

    #[cold]
    #[inline(never)]
    fn snapshot_at(&self, model: &str, applied: u64) -> Result<Option<Arc<FlushedEpochs>>, ()> {
        let guard = self.by_worker.load();
        let Some(hist) = guard.as_deref() else {
            return Ok(None);
        };
        if applied >= hist.cur.latest_for(model) {
            Ok(Some(Arc::clone(&hist.cur)))
        } else if applied >= hist.prev.as_deref().map_or(0, |p| p.latest_for(model)) {
            Ok(hist.prev.as_ref().map(Arc::clone))
        } else {
            Err(())
        }
    }

    fn clear(&self) {
        self.by_worker.store(None);
    }

    /// The caller holds `updating` through the whole pass, so `forget`/`keep`/`forget_prefixes`
    /// stay serial and a record's `flushed_at` never names a flush it has not taken; the map is
    /// stored ahead of the epoch, which a reader checks first.
    fn advance(&self, model: Option<&str>, workers: &[WorkerId]) -> u64 {
        let next = self.epoch.load(Ordering::Relaxed) + 1;
        let prev_hist = self.by_worker.load();
        let prev = prev_hist.as_deref().map(|h| Arc::clone(&h.cur));
        let mut map = prev.as_deref().cloned().unwrap_or_default();
        let target = match model {
            Some(name) => {
                let entry = map.by_model.entry(name.into()).or_default();
                entry.0 = next;
                &mut entry.1
            }
            None => {
                map.all_epoch = next;
                &mut map.all
            }
        };
        target.extend(workers.iter().map(|&w| (w, next)));
        self.by_worker.store(Some(Arc::new(FlushHistory {
            cur: Arc::new(map),
            prev,
        })));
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

    pub(super) fn index(&self, model: &str) -> Option<Arc<dyn CacheIndex>> {
        self.indexes.get()?.index(model)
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
        self.flushes.clear();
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
            self.flushes.clear();
            return;
        }
        let standing: FxHashSet<WorkerId> = standing.iter().copied().collect();
        for record in self.records.lock().values() {
            record.keep(&standing);
        }
        self.flushes.clear();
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
    fn stated(self) -> Option<u64>;

    #[inline(always)]
    fn merge(self, _other: u64) -> Self {
        self
    }
}

impl Stamp for () {
    #[inline(always)]
    fn stated(self) -> Option<u64> {
        None
    }
}

impl Stamp for u64 {
    #[inline(always)]
    fn stated(self) -> Option<u64> {
        Some(self)
    }

    #[inline(always)]
    fn merge(self, other: u64) -> Self {
        self.max(other)
    }
}

#[derive(Clone, Copy, Debug)]
struct RecordRead {
    tick: u16,
    blocks: u32,
    depth: u32,
    cut: bool,
    whole: bool,
    fresh: bool,
    epochs: RecordEpochs,
    committed: u32,
    reader: Reader,
}

/// Writes stamp by it and reads ask by it; a block keeps its low 31 bits, so both wrap alike.
const fn stamp_of(now_micros: u64) -> u64 {
    now_micros / 1_000
}

#[derive(Clone, Copy, Debug)]
struct PrefixRead {
    read: RecordRead,
    queued: [WorkerId; Waiting::MOST],
    queued_len: u8,
}

impl PrefixRead {
    fn found(self, entry: &AffinityFacts) -> bool {
        self.read.depth != 0 && entry.predicted_blocks == self.read.depth
    }

    fn committed(self, entry: &AffinityFacts, id: WorkerId) -> bool {
        self.read.committed > 0
            && self.found(entry)
            && !self.queued[..usize::from(self.queued_len)].contains(&id)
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
        if self.retired() || self.left.load(Ordering::Relaxed) != epochs.left {
            return false;
        }
        loop {
            let flushed = self.flushed_at.load(Ordering::Acquire);
            if flushed == epochs.flush {
                return true;
            }
            match self.flushes.snapshot_at(&self.model, flushed) {
                Ok(flushes) => {
                    let flushed_since = flushes
                        .as_deref()
                        .is_some_and(|m| m.flushed_after(&self.model, target, epochs.flush));
                    return !flushed_since && self.left.load(Ordering::Acquire) == epochs.left;
                }
                Err(()) => {
                    if self.retired() || self.left.load(Ordering::Acquire) != epochs.left {
                        return false;
                    }
                }
            }
        }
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

    fn sweep(&self, predictor: &mut PrefixPredictor) -> usize {
        if !self.sweeping.load(Ordering::Relaxed) {
            return 0;
        }
        let steps = predictor.sweep(Self::SWEEP);
        if steps < Self::SWEEP {
            self.sweeping.store(false, Ordering::Relaxed);
        }
        steps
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
        (stamp, ends): (S, &mut Vec<(usize, Option<u64>)>),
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
            let mut placed = match stamp.stated() {
                Some(at) => predictor.record_stamped(keys, end, done, target, tick, (at, ends)),
                None => predictor.record_behind(&keys[..end], done, target, tick),
            };
            if placed < end {
                for &(d, s) in ends.iter().take_while(|&&(d, _)| d < end) {
                    if d > placed {
                        let k = done.min(d);
                        let got = match s.max(stamp.stated()) {
                            Some(at) => {
                                predictor.record_stamped(&keys[..d], d, k, target, tick, (at, ends))
                            }
                            None => predictor.record_behind(&keys[..d], k, target, tick),
                        };
                        placed = placed.max(got);
                    }
                }
            }
            if !ends.is_empty() {
                let past = ends.partition_point(|&(depth, _)| depth <= placed);
                ends.drain(..past);
            }
            if end == keys.len() {
                if self.sweep(&mut predictor) > 0 && !ends.is_empty() {
                    for &(d, s) in ends.iter() {
                        if d > placed {
                            let k = placed.min(d);
                            let got = match s.max(stamp.stated()) {
                                Some(at) => predictor.record_stamped(
                                    &keys[..d],
                                    d,
                                    k,
                                    target,
                                    tick,
                                    (at, ends),
                                ),
                                None => predictor.record_behind(&keys[..d], k, target, tick),
                            };
                            placed = placed.max(got);
                        }
                    }
                    let past = ends.partition_point(|&(depth, _)| depth <= placed);
                    ends.drain(..past);
                }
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

pub(super) fn set(mask: &mut [u64], at: usize) {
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
        let named = first.canonical_model_id(model);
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
                ttl: Duration::from_secs(u64::from(settings.ttl_seconds())),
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
            cut: read.is_some_and(|read| read.cut),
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

    /// Whether a match of `depth` blocks ends at the last hash of a prompt that goes on for a whole
    /// block or more, so it may be longer.
    fn cut(&self, depth: u32, facts: &RequestFacts<'_>) -> bool {
        let block = facts.block_size_or(self.block).max(1);
        depth as usize == facts.block_hashes.len()
            && blocks_within(facts.prompt_size(), facts.hash_kind, block) > depth
    }

    #[cfg(test)]
    fn read_record(
        &self,
        record: &PrefixRecord,
        facts: &RequestFacts<'_>,
        reader: Reader,
        keys: &mut Vec<u64>,
        deepest: &mut Vec<WorkerId>,
        waiting: Option<&Waiting>,
    ) -> (u32, RecordRead) {
        self.read_record_filtered(record, facts, reader, keys, deepest, waiting, None)
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "read_record_filtered takes prefix record, facts, reader, scratch buffers, waiting queue, and optional direct filter"
    )]
    fn read_record_filtered(
        &self,
        record: &PrefixRecord,
        facts: &RequestFacts<'_>,
        reader: Reader,
        keys: &mut Vec<u64>,
        deepest: &mut Vec<WorkerId>,
        waiting: Option<&Waiting>,
        direct: Option<&ColumnFilter<'_>>,
    ) -> (u32, RecordRead) {
        self.fold_keys(keys, facts);
        let tick = tick_of(facts.now_micros);
        deepest.clear();
        if keys.is_empty() || record.retired() {
            let read = RecordRead {
                tick,
                blocks: 0,
                depth: 0,
                cut: false,
                whole: true,
                fresh: false,
                epochs: record.epochs(),
                committed: 0,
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
                (every || self.past_index(row)) && direct.is_none_or(|f| f.admits(row))
            })
        };
        let predictor = record.predictor.read();
        let found = predictor.deepest_among(keys, &usable);
        deepest.extend(found.holders());
        let (mut blocks, mut fresh) = (found.blocks(), found.fresh(tick));
        let timed = Self::timed(facts.hash_kind, reader);
        let (at, mut live) = if timed {
            let at = stamp_of(facts.now_micros);
            // A repeat writes nothing and moves no stamp, so under a time the end is fresh only
            // if stamped at this instant.
            fresh = fresh && found.stamped_within(at, 0);
            (at, found.stamped_within(at, reader.0))
        } else {
            (0, true)
        };
        let (mut committed, epochs) = (deepest.len(), record.epochs());
        if let Some(waiting) = waiting.filter(|w| !w.writes.is_empty()) {
            let mask = waiting.standing_mask(record, epochs.left);
            if mask != 0 {
                let mut replay = Replay::Pending;
                if let Some(filter) = direct {
                    for (_, w) in waiting.standing_from(mask) {
                        let Some(row) = self.spoken_row(w.target, facts.hash_kind, reader) else {
                            continue;
                        };
                        if !filter.admits(row) {
                            continue;
                        }
                        let got = shared(&w.keys, keys) as u32;
                        if got == 0 || got < blocks {
                            continue;
                        }
                        if got > blocks {
                            (blocks, live, fresh, committed) = (got, !timed, false, 0);
                            deepest.clear();
                        }
                        if !deepest.contains(&w.target) {
                            deepest.push(w.target);
                        }
                    }
                    if timed && !live && blocks > 0 {
                        let d = blocks as usize;
                        let prefix = &keys[..d];
                        for (i, w) in waiting.standing_from(mask) {
                            let Some(row) = self.spoken_row(w.target, facts.hash_kind, reader)
                            else {
                                continue;
                            };
                            if shared(&w.keys, prefix) < d {
                                continue;
                            }
                            let unheld = w.stamped_at(d, false, at, reader.0);
                            let held = w.keys.get(d).map(|_| w.stamped_at(d, true, at, reader.0));
                            if !unheld && !held.unwrap_or(false) {
                                continue;
                            }
                            let fresh_at = match (w.keys.get(d), held) {
                                (Some(&next), Some(held))
                                    if unheld != held
                                        && waiting.held_before(
                                            i,
                                            w,
                                            mask,
                                            (d, next, prefix),
                                            &predictor,
                                            &mut replay,
                                        ) =>
                                {
                                    held
                                }
                                _ => unheld,
                            };
                            if !fresh_at {
                                continue;
                            }
                            if filter.admits(row)
                                || waiting.can_stamp_depth(
                                    i,
                                    w,
                                    mask,
                                    (d, prefix),
                                    &predictor,
                                    &mut replay,
                                )
                            {
                                live = true;
                                break;
                            }
                        }
                    }
                } else {
                    for (i, w) in waiting.standing_from(mask) {
                        if self.spoken_row(w.target, facts.hash_kind, reader).is_none() {
                            continue;
                        }
                        let got = shared(&w.keys, keys) as u32;
                        if got == 0 || got < blocks {
                            continue;
                        }
                        if got > blocks {
                            (blocks, live, fresh, committed) = (got, !timed, false, 0);
                            deepest.clear();
                        }
                        if timed && !live {
                            let d = got as usize;
                            let unheld = w.stamped_at(d, false, at, reader.0);
                            let fresh_at = match w.keys.get(d) {
                                Some(&next) => {
                                    let held = w.stamped_at(d, true, at, reader.0);
                                    if unheld != held
                                        && waiting.held_before(
                                            i,
                                            w,
                                            mask,
                                            (d, next, keys.as_slice()),
                                            &predictor,
                                            &mut replay,
                                        )
                                    {
                                        held
                                    } else {
                                        unheld
                                    }
                                }
                                None => unheld,
                            };
                            if fresh_at {
                                live = true;
                            }
                        }
                        if !deepest.contains(&w.target) {
                            deepest.push(w.target);
                        }
                    }
                }
            }
        }
        if timed && !live {
            let events = Reader::EVENTS;
            let (mut idx, mut kept) = (0usize, 0usize);
            deepest.retain(|&id| {
                let keep = self
                    .spoken_row(id, facts.hash_kind, events)
                    .is_some_and(|row| direct.is_none_or(|f| f.admits(row)));
                if keep && idx < committed {
                    kept += 1;
                }
                idx += 1;
                keep
            });
            committed = kept;
            if deepest.is_empty() {
                blocks = 0;
            }
        }
        if record.retired() {
            deepest.clear();
            blocks = 0;
            fresh = false;
            committed = 0;
        }
        let depth = self.depth_of(blocks, facts);
        let read = RecordRead {
            tick,
            blocks,
            depth,
            cut: self.cut(depth, facts),
            whole: blocks as usize == keys.len(),
            fresh,
            // Acquire against the leaves' Release: a raise read here was
            // made behind the holder's own, which a hand-on's compare reads.
            epochs,
            committed: committed as u32,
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
        self.read_written_filtered(record, facts, reader, (keys, deepest), waiting, None)
    }

    fn read_written_filtered(
        &self,
        record: &PrefixRecord,
        facts: &RequestFacts<'_>,
        reader: Reader,
        (keys, deepest): (&mut Vec<u64>, &mut Vec<WorkerId>),
        waiting: &Waiting,
        direct: Option<&ColumnFilter<'_>>,
    ) -> (u32, RecordRead) {
        let (_, read) =
            self.read_record_filtered(record, facts, reader, keys, deepest, Some(waiting), direct);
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

    #[cold]
    fn fill_sent_direct(
        &self,
        sent: &[TenantId],
        blocks: u32,
        workers: &[Arc<dyn Worker>],
        filter: &ColumnFilter<'_>,
        facts: &RequestFacts<'_>,
        column: &mut Column,
    ) {
        let later = millis(facts.now_micros.saturating_sub(self.read_at));
        column.stand(self.serial, &self.column, workers.len(), later);
        if blocks == 0 || sent.is_empty() {
            return;
        }
        for address in sent {
            self.by_address.rows_at(workers, address, |row| {
                if let Some(entry) = column.write(row) {
                    entry.predicted_blocks = blocks;
                    column.note_direct(row, blocks, filter);
                }
            });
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
        self.fill_inner::<false>(facts, pred, (side, eligible), None, buffers, column, rows)
    }

    #[cold]
    fn fill_direct(
        &self,
        facts: &RequestFacts<'_>,
        filter: &ColumnFilter<'_>,
        buffers: &mut Buffers,
        column: &mut Column,
        rows: usize,
    ) -> Option<PrefixRead> {
        self.fill_inner::<true>(
            facts,
            None,
            (false, Eligible::All),
            Some(filter),
            buffers,
            column,
            rows,
        )
    }

    #[inline(always)]
    #[expect(
        clippy::too_many_arguments,
        reason = "shared monomorphized column fill separating direct filtered tracking from masked reads"
    )]
    fn fill_inner<const DIRECT: bool>(
        &self,
        facts: &RequestFacts<'_>,
        pred: Option<&[u64]>,
        (side, eligible): (bool, Eligible<'_>),
        direct: Option<&ColumnFilter<'_>>,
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
        let active_direct = if DIRECT {
            direct.filter(|f| !f.admits_every_row())
        } else {
            None
        };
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
            let mask = (!DIRECT && !kept.is_empty())
                .then(|| eligible.mask(rows, within, &mut built))
                .flatten();
            for &(number, blocks) in kept.iter() {
                let row = self.row_of.get(number as usize).copied().unwrap_or(NONE);
                if let Some(entry) = column.write(row) {
                    entry.overlap_blocks = blocks;
                    if let Some(filter) = active_direct {
                        column.note_direct(row, blocks, filter);
                    } else if DIRECT {
                        column.note_admitted(blocks);
                    } else {
                        column.note(row, blocks, mask);
                    }
                }
            }
        }
        if pred.is_some_and(<[u64]>::is_empty) {
            return None;
        }
        let speaks = self.recorded(facts.hash_kind, reader, None);
        let record = self.live_record().filter(|_| speaks)?;
        let (blocks, read) = with_hashes(facts, pred, |f| {
            self.read_written_filtered(record, f, reader, (keys, deepest), waiting, active_direct)
        });
        let (mut queued, mut queued_len) = ([WorkerId(0); Waiting::MOST], 0u8);
        let committed = read.committed as usize;
        if committed > 0 && committed < deepest.len() {
            let extra = &deepest[committed..];
            let n = extra.len().min(Waiting::MOST);
            queued[..n].copy_from_slice(&extra[..n]);
            queued_len = n as u8;
        }
        let mask = (!DIRECT && !deepest.is_empty())
            .then(|| eligible.mask(rows, within, &mut built))
            .flatten();
        for &id in deepest.iter() {
            let Some(row) = self.spoken_row(id, facts.hash_kind, reader) else {
                continue;
            };
            if active_direct.is_some_and(|filter| !filter.admits(row)) {
                continue;
            }
            if let Some(entry) = column.write(row) {
                (entry.predicted_blocks, entry.cut) = (blocks, read.cut);
                if DIRECT {
                    column.note_admitted(blocks);
                } else {
                    column.note(row, blocks, mask);
                }
            }
        }
        Some(PrefixRead {
            read,
            queued,
            queued_len,
        })
    }
}

fn is_set(mask: &[u64], at: usize) -> bool {
    mask.get(at / 64)
        .is_some_and(|word| word & (1 << (at % 64)) != 0)
}

pub(super) fn unset(mask: &mut [u64], at: usize) {
    if let Some(word) = mask.get_mut(at / 64) {
        *word &= !(1 << (at % 64));
    }
}

fn among(places: Option<&[u32]>, row: u32) -> bool {
    places.is_none_or(|places| places.binary_search(&row).is_ok())
}

pub(super) type HardExclude<'a> = (&'a HardExclusions<'a>, &'a [Candidate]);

#[derive(Clone, Copy, Debug)]
pub(super) struct ColumnFilter<'a> {
    pub(super) eligible: Eligible<'a>,
    pub(super) excluded: Option<HardExclude<'a>>,
}

impl ColumnFilter<'_> {
    #[inline]
    pub(super) fn admits_every_row(&self) -> bool {
        matches!(self.eligible, Eligible::All)
            && self
                .excluded
                .is_none_or(|(hard, _)| hard.places.is_empty() && hard.engines.is_empty())
    }

    #[inline]
    pub(super) fn admits(&self, row: u32) -> bool {
        let in_set = match self.eligible {
            Eligible::All => true,
            Eligible::Bits(bits) => is_set(bits, row as usize),
            Eligible::Places([]) => false,
            Eligible::Places(places) => places.binary_search(&row).is_ok(),
        };
        in_set
            && self.excluded.is_none_or(|(hard, fixed)| {
                fixed
                    .get(row as usize)
                    .is_some_and(|candidate| hard.admits(row, candidate.engine))
            })
    }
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

    #[inline]
    fn note_admitted(&mut self, blocks: u32) {
        if blocks > self.deepest {
            self.deepest = blocks;
        }
    }

    #[inline]
    fn note_direct(&mut self, row: u32, blocks: u32, filter: &ColumnFilter<'_>) {
        if blocks > self.deepest && filter.admits(row) {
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
    ends: Vec<(usize, Option<u64>)>,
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
            ends: Vec::new(),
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
    stamp: Option<u64>,
    ends: Vec<(usize, Option<u64>)>,
}

impl WaitingWrite {
    fn stamped_at(&self, depth: usize, held_past: bool, now: u64, within: u32) -> bool {
        let stamp = if held_past {
            self.ends
                .binary_search_by_key(&depth, |&(d, _)| d)
                .ok()
                .and_then(|at| self.ends[at].1)
        } else {
            self.ends
                .iter()
                .filter(|&&(d, _)| d >= depth)
                .fold(self.stamp, |best, &(_, at)| best.max(at))
        };
        stamp.is_some_and(|s| now.wrapping_sub(s) <= u64::from(within))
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

fn push_end(ends: &mut Vec<(usize, Option<u64>)>, depth: usize, stamp: Option<u64>) {
    match ends.binary_search_by_key(&depth, |&(d, _)| d) {
        Ok(at) => ends[at].1 = ends[at].1.max(stamp),
        Err(at) => ends.insert(at, (depth, stamp)),
    }
}

fn can_merge_ends(ends: &[(usize, Option<u64>)], write: &WaitingWrite, limit: usize) -> bool {
    let extra = write
        .ends
        .iter()
        .map(|&(d, _)| d)
        .chain(Some(write.keys.len()))
        .filter(|&d| d < limit && ends.binary_search_by_key(&d, |&(cur, _)| cur).is_err())
        .count();
    ends.len() + extra <= Waiting::MOST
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
    fn standing_mask(&self, record: &PrefixRecord, left: u64) -> u8 {
        if record.retired() || record.left.load(Ordering::Relaxed) != left {
            return 0;
        }
        loop {
            let flushed = record.flushed_at.load(Ordering::Acquire);
            let (mut same, mut check) = (0u8, false);
            for (idx, w) in self.writes.iter().enumerate() {
                if std::ptr::eq(&*w.record, record) && w.epochs.left == left {
                    same |= 1u8 << idx;
                    check |= w.epochs.flush != flushed;
                }
            }
            if same == 0 || !check {
                return same;
            }
            let flushes = match record.flushes.snapshot_at(&record.model, flushed) {
                Ok(flushes) => flushes,
                Err(()) => {
                    if record.retired() || record.left.load(Ordering::Acquire) != left {
                        return 0;
                    }
                    continue;
                }
            };
            if record.left.load(Ordering::Acquire) != left {
                return 0;
            }
            let Some(flushes) = flushes else {
                return same;
            };
            let mut mask = 0u8;
            for (idx, w) in self.writes.iter().enumerate() {
                if (same & (1u8 << idx)) != 0
                    && !flushes.flushed_after(&record.model, w.target, w.epochs.flush)
                {
                    mask |= 1u8 << idx;
                }
            }
            return mask;
        }
    }

    #[inline]
    fn standing_from(&self, mask: u8) -> impl Iterator<Item = (usize, &WaitingWrite)> {
        self.writes
            .iter()
            .enumerate()
            .filter(move |&(idx, _)| (mask & (1u8 << idx)) != 0)
    }

    #[cfg(test)]
    #[inline]
    fn standing<'w>(
        &'w self,
        record: &PrefixRecord,
        left: u64,
    ) -> impl Iterator<Item = (usize, &'w WaitingWrite)> {
        self.standing_from(self.standing_mask(record, left))
    }

    fn touch_end(touched: &mut [u32; Self::MOST], len: &mut usize, end: u32) {
        if let Some(pos) = touched[..*len].iter().position(|&at| at == end) {
            touched[pos..*len].rotate_left(1);
            return;
        }
        if *len < Self::MOST {
            touched[*len] = end;
            *len += 1;
        }
    }

    fn replay_cost(p: &WaitingWrite, sweeping: bool) -> usize {
        if p.keys.is_empty() {
            return 0;
        }
        let slices = p
            .keys
            .len()
            .saturating_sub(p.done)
            .div_ceil(PrefixRecord::SLICE)
            .max(1);
        let ends = p.ends.iter().fold(0usize, |a, &(ed, _)| {
            a.saturating_add(ed.saturating_mul(2).saturating_add(8))
        });
        let per = p
            .keys
            .len()
            .saturating_mul(2)
            .saturating_add(8)
            .saturating_add(ends);
        slices.saturating_mul(per).saturating_add(if sweeping {
            PrefixRecord::SWEEP.saturating_add(ends)
        } else {
            0
        })
    }

    fn replay_one(sim: &mut PrefixPredictor, p: &WaitingWrite, sweeping: &mut bool) {
        if p.keys.is_empty() {
            return;
        }
        let (mut done, mut ends_at) = (p.done.min(p.keys.len()), 0usize);
        loop {
            let end = (done + PrefixRecord::SLICE).min(p.keys.len());
            let mut placed = sim.record_behind(&p.keys[..end], done, p.target, 0);
            if placed < end {
                for &(ed, _) in p.ends[ends_at..].iter().take_while(|&&(ed, _)| ed < end) {
                    if ed > placed {
                        let got = sim.record_behind(&p.keys[..ed], done.min(ed), p.target, 0);
                        placed = placed.max(got);
                    }
                }
            }
            ends_at += p.ends[ends_at..].partition_point(|&(ed, _)| ed <= placed);
            if end == p.keys.len() {
                if *sweeping {
                    let swept = sim.sweep(PrefixRecord::SWEEP);
                    if swept < PrefixRecord::SWEEP {
                        *sweeping = false;
                    }
                    if swept > 0 && ends_at < p.ends.len() {
                        for &(ed, _) in &p.ends[ends_at..] {
                            if ed > placed {
                                let got =
                                    sim.record_behind(&p.keys[..ed], placed.min(ed), p.target, 0);
                                placed = placed.max(got);
                            }
                        }
                    }
                }
                break;
            }
            done = end;
        }
    }

    fn held_before(
        &self,
        i: usize,
        w: &WaitingWrite,
        mask: u8,
        (d, next, query): (usize, u64, &[u64]),
        pred: &PrefixPredictor,
        replay: &mut Replay,
    ) -> bool {
        let (mut needed, mut any, mut queued) = (0usize, false, false);
        for (j, p) in self.writes[..i].iter().enumerate() {
            if (mask & (1u8 << j)) == 0 {
                continue;
            }
            any = true;
            needed = needed.saturating_add(p.keys.len());
            queued |= p.target == w.target && p.keys.get(d) == Some(&next);
        }
        if !any {
            return pred.holds_key(next, w.target);
        }
        if pred.len().saturating_add(needed) <= pred.bound() {
            return pred.holds_key(next, w.target) || queued;
        }
        if matches!(replay, Replay::Pending) {
            *replay = self.build_replay(i, w, mask, query, pred);
        }
        if let Replay::Active(cur) = replay {
            if i <= cur.until {
                while cur.cursor < i {
                    let idx = cur.cursor;
                    cur.cursor += 1;
                    if (mask & (1u8 << idx)) != 0 {
                        Self::replay_one(&mut cur.sim, &self.writes[idx], &mut cur.sweeping);
                    }
                }
                return cur.sim.holds_key(next, w.target);
            }
            let sweeping = w.record.sweeping.load(Ordering::Relaxed);
            *replay = Replay::Capped(Box::new(CappedCursor::new(pred, sweeping)));
        }
        match replay {
            Replay::Fallback(fb) => fb.held_before(i, w, (d, next), mask, &self.writes, pred),
            Replay::Capped(cur) => {
                let mut failed = false;
                while cur.cursor < i {
                    let idx = cur.cursor;
                    cur.cursor += 1;
                    if (mask & (1u8 << idx)) != 0 && !cur.advance_one(idx, mask, &self.writes, pred)
                    {
                        failed = true;
                        break;
                    }
                    cur.completed = idx + 1;
                }
                if !failed {
                    if let Some(held) =
                        cur.holds_before(i, w, (d, next), (mask, &self.writes), pred)
                    {
                        return held;
                    }
                }
                let fb = cur.take_fallback();
                let res = fb.held_before(i, w, (d, next), mask, &self.writes, pred);
                *replay = Replay::Fallback(Box::new(fb));
                res
            }
            _ => FallbackVictims::default().held_before(i, w, (d, next), mask, &self.writes, pred),
        }
    }

    /// Whether standing writes through `i` let `w` hold or place `prefix[d - 1]`, sharing `replay`
    /// and its work budget with [`Self::held_before`].
    fn can_stamp_depth(
        &self,
        i: usize,
        w: &WaitingWrite,
        mask: u8,
        (d, prefix): (usize, &[u64]),
        pred: &PrefixPredictor,
        replay: &mut Replay,
    ) -> bool {
        let key_d = prefix[d - 1];
        let (mut needed, mut any_before) = (0usize, false);
        for (j, p) in self.writes[..=i].iter().enumerate() {
            if (mask & (1u8 << j)) == 0 {
                continue;
            }
            any_before |= j < i;
            needed = needed.saturating_add(p.keys.len());
        }
        if pred.len().saturating_add(needed) <= pred.bound() {
            return true;
        }
        if !any_before && pred.holds_key(key_d, w.target) {
            return true;
        }
        if matches!(replay, Replay::Pending) {
            *replay = self.build_replay_through(i, w, mask, prefix, pred);
        }
        if let Replay::Active(cur) = replay {
            if i < cur.until {
                while cur.cursor < i {
                    let idx = cur.cursor;
                    cur.cursor += 1;
                    if (mask & (1u8 << idx)) != 0 {
                        Self::replay_one(&mut cur.sim, &self.writes[idx], &mut cur.sweeping);
                    }
                }
                if cur.sim.holds_key(key_d, w.target) {
                    return true;
                }
                cur.cursor = i + 1;
                Self::replay_one(&mut cur.sim, w, &mut cur.sweeping);
                return cur.sim.holds_key(key_d, w.target);
            }
            let sweeping = w.record.sweeping.load(Ordering::Relaxed);
            *replay = Replay::Capped(Box::new(CappedCursor::new(pred, sweeping)));
        }
        match replay {
            Replay::Fallback(fb) => {
                fb.held_before(i, w, (d - 1, key_d), mask, &self.writes, pred)
                    || fb.unstarted_places(i, 0, (d - 1, key_d, w.target), mask, &self.writes, pred)
            }
            Replay::Capped(cur) => {
                let mut failed = false;
                while cur.cursor < i {
                    let idx = cur.cursor;
                    cur.cursor += 1;
                    if (mask & (1u8 << idx)) != 0 && !cur.advance_one(idx, mask, &self.writes, pred)
                    {
                        failed = true;
                        break;
                    }
                    cur.completed = idx + 1;
                }
                if !failed {
                    if let Some(true) =
                        cur.holds_before(i, w, (d - 1, key_d), (mask, &self.writes), pred)
                    {
                        return true;
                    }
                    cur.cursor = i + 1;
                    if cur.advance_one(i, mask, &self.writes, pred) {
                        cur.completed = i + 1;
                        return cur.placed_depth[i] >= d;
                    }
                }
                let fb = cur.take_fallback();
                let res = fb.held_before(i, w, (d - 1, key_d), mask, &self.writes, pred)
                    || fb.unstarted_places(
                        i,
                        0,
                        (d - 1, key_d, w.target),
                        mask,
                        &self.writes,
                        pred,
                    );
                *replay = Replay::Fallback(Box::new(fb));
                res
            }
            _ => {
                let fb = FallbackVictims::default();
                fb.held_before(i, w, (d - 1, key_d), mask, &self.writes, pred)
                    || fb.unstarted_places(i, 0, (d - 1, key_d, w.target), mask, &self.writes, pred)
            }
        }
    }

    fn build_replay_through(
        &self,
        i: usize,
        w: &WaitingWrite,
        mask: u8,
        prefix: &[u64],
        pred: &PrefixPredictor,
    ) -> Replay {
        let sweeping = w.record.sweeping.load(Ordering::Relaxed);
        let (mut order, mut count) = ([0usize; Self::MOST], 0usize);
        for idx in 0..self.writes.len() {
            if (mask & (1u8 << idx)) != 0 {
                order[count] = idx;
                count += 1;
            }
        }
        let cap = PrefixPredictor::REPLAY_WINDOW_CAP;
        let (mut budget, mut pending, mut until, mut tail_next) = (0usize, 0usize, 0usize, None);
        for &idx in &order[..count] {
            let next_pending =
                pending.saturating_add(Self::replay_cost(&self.writes[idx], sweeping));
            if next_pending > cap {
                if idx == until {
                    let nw = &self.writes[idx];
                    let got = shared(&nw.keys, prefix);
                    if got > 0 && nw.keys.len() > got {
                        tail_next = Some(nw.keys[got]);
                    }
                }
                break;
            }
            pending = next_pending;
            budget = pending;
            until = idx + 1;
        }
        if until <= i {
            return Replay::Capped(Box::new(CappedCursor::new(pred, sweeping)));
        }
        let keys = self.writes[..until]
            .iter()
            .enumerate()
            .filter(|&(idx, _)| (mask & (1u8 << idx)) != 0)
            .map(|(_, p)| p.keys.as_slice());
        let probes = tail_next.as_slice();
        match pred.replay_window(keys, probes, budget, cap) {
            Some(sim) => Replay::Active(Box::new(ReplayCursor {
                sim,
                cursor: 0,
                sweeping,
                until,
            })),
            None => Replay::Capped(Box::new(CappedCursor::new(pred, sweeping))),
        }
    }

    fn build_replay(
        &self,
        i: usize,
        w: &WaitingWrite,
        mask: u8,
        query: &[u64],
        pred: &PrefixPredictor,
    ) -> Replay {
        let sweeping = w.record.sweeping.load(Ordering::Relaxed);
        let (mut order, mut count) = ([0usize; Self::MOST], 0usize);
        for idx in 0..self.writes.len() {
            if (mask & (1u8 << idx)) != 0 {
                order[count] = idx;
                count += 1;
            }
        }
        let cap = PrefixPredictor::REPLAY_WINDOW_CAP;
        let (mut budget, mut pending, mut until, mut tail_next) = (0usize, 0usize, order[0], None);
        for pair in order[..count].windows(2) {
            pending = pending.saturating_add(Self::replay_cost(&self.writes[pair[0]], sweeping));
            if pending > cap {
                break;
            }
            let nw = &self.writes[pair[1]];
            let got = shared(&nw.keys, query);
            if got > 0 && nw.keys.len() > got {
                (budget, until, tail_next) = (pending, pair[1], Some(nw.keys[got]));
            }
        }
        if count < 2 || until < i {
            return Replay::Capped(Box::new(CappedCursor::new(pred, sweeping)));
        }
        let keys = self.writes[..until]
            .iter()
            .enumerate()
            .filter(|&(idx, _)| (mask & (1u8 << idx)) != 0)
            .map(|(_, p)| p.keys.as_slice());
        let probes = tail_next.as_slice();
        match pred.replay_window(keys, probes, budget, cap) {
            Some(sim) => Replay::Active(Box::new(ReplayCursor {
                sim,
                cursor: 0,
                sweeping,
                until,
            })),
            None => Replay::Capped(Box::new(CappedCursor::new(pred, sweeping))),
        }
    }

    #[cold]
    #[inline(never)]
    fn take_leading(
        &mut self,
        record: &PrefixRecord,
        keys: &[u64],
        target: WorkerId,
        epochs: RecordEpochs,
        timed: bool,
        ends: &mut Vec<(usize, Option<u64>)>,
    ) -> (usize, Option<u64>) {
        ends.clear();
        let caller_stands = record.stands(target, epochs);
        let (mut done, mut merged) = (0usize, None::<u64>);
        let mut at = 0;
        while at < self.writes.len() {
            let w = &self.writes[at];
            let last = w.keys.last();
            let leads = last.is_some_and(|key| keys.get(w.keys.len() - 1) == Some(key));
            if !(leads && w.target == target && std::ptr::eq(&*w.record, record)) {
                at += 1;
                continue;
            }
            if !w.stands() {
                self.spare.push(self.writes.remove(at).keys);
                continue;
            }
            let keep_timed =
                !timed && (w.stamp.is_some() || w.ends.iter().any(|&(_, s)| s.is_some()));
            if !caller_stands || keep_timed || !can_merge_ends(ends, w, keys.len()) {
                at += 1;
                continue;
            }
            let write = self.writes.remove(at);
            let len = write.keys.len();
            self.spare.push(write.keys);
            done = done.max(write.done);
            for (depth, stamp) in write.ends.into_iter().chain([(len, write.stamp)]) {
                let s = stamp.filter(|_| timed);
                if depth == keys.len() {
                    merged = merged.max(s);
                } else if depth < keys.len() {
                    push_end(ends, depth, s);
                }
            }
        }
        (done, merged)
    }

    fn keep(
        &mut self,
        record: &Arc<PrefixRecord>,
        keys: &mut Vec<u64>,
        done: usize,
        target: WorkerId,
        read: RecordRead,
        (stamp, ends): (Option<u64>, Vec<(usize, Option<u64>)>),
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
            ends,
        });
    }

    fn write_on(&mut self, tick: u16) {
        while let Some(write) = self.writes.first_mut() {
            let (record, keys) = (&write.record, &write.keys);
            let (from, target, epochs) = (write.done, write.target, write.epochs);
            let done = match write.stamp {
                Some(s) => record.write(keys, from, target, tick, epochs, (s, &mut write.ends)),
                None => record.write(keys, from, target, tick, epochs, ((), &mut write.ends)),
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

const _: () = assert!(Waiting::MOST <= u8::BITS as usize);

#[derive(Clone, Copy)]
struct TrieSeg {
    src: u8,
    lo: usize,
    hi: usize,
    parent: Option<u16>,
    children: u8,
    in_pred: bool,
    live: bool,
    new_holders: u8,
    lru: u32,
    cum_pred_prot: usize,
    pred_parent: Option<u32>,
}

#[derive(Clone, Copy, Default)]
struct TrieCursor {
    pos: usize,
    parent: Option<u16>,
    child_hint: Option<u16>,
}

const SLICE_SHIFT: u32 = 24;
const SLICE_MASK: usize = (1 << SLICE_SHIFT) - 1;

#[inline]
const fn replay_stamp(write_idx: usize, seq: usize) -> usize {
    (write_idx << SLICE_SHIFT) | (seq & SLICE_MASK)
}

#[inline]
const fn stamp_write(stamp: usize) -> usize {
    stamp >> SLICE_SHIFT
}

#[derive(Default)]
struct FallbackVictims {
    dropped_at: FxHashMap<u32, usize>,
    evicted_ranges: Vec<(u8, usize, usize, usize)>,
    placed_ranges: Vec<(u8, usize, usize, WorkerId, usize)>,
    completed: usize,
    interrupted_from: usize,
    first_eviction: Option<usize>,
}

impl FallbackVictims {
    fn evicted_before(
        &self,
        limit: usize,
        (d, next): (usize, u64),
        writes: &[WaitingWrite],
        pred: &PrefixPredictor,
    ) -> Option<usize> {
        let mut ev_stamp: Option<usize> = None;
        if let Some(at) = pred.find_block(next) {
            if let Some(&st) = self
                .dropped_at
                .get(&at)
                .filter(|&&st| stamp_write(st) < limit)
            {
                ev_stamp = Some(ev_stamp.map_or(st, |prev| prev.max(st)));
            }
        }
        for &(src, lo, hi, st) in &self.evicted_ranges {
            if stamp_write(st) < limit
                && d >= lo
                && d < hi
                && writes[src as usize].keys.get(d) == Some(&next)
            {
                ev_stamp = Some(ev_stamp.map_or(st, |prev| prev.max(st)));
            }
        }
        ev_stamp
    }

    fn safe_prefix_depth(&self, j: usize, d: usize, mask: u8, writes: &[WaitingWrite]) -> usize {
        if j <= self.completed && self.first_eviction.is_none() {
            return d;
        }
        let mut safe = d;
        for (m, p) in writes[..j].iter().enumerate() {
            if (mask & (1u8 << m)) == 0 {
                continue;
            }
            if m < self.completed && self.first_eviction.is_none_or(|e| m < e) {
                continue;
            }
            safe = safe.min(shared(&p.keys, &writes[j].keys));
            if safe == 0 {
                break;
            }
        }
        safe
    }

    fn unstarted_places(
        &self,
        j: usize,
        min_d: usize,
        (d, next, target): (usize, u64, WorkerId),
        mask: u8,
        writes: &[WaitingWrite],
        pred: &PrefixPredictor,
    ) -> bool {
        if d < min_d || (mask & (1u8 << j)) == 0 {
            return false;
        }
        let p = &writes[j];
        if p.target != target || p.keys.get(d) != Some(&next) {
            return false;
        }
        let safe = self.safe_prefix_depth(j, d, mask, writes);
        pred.can_reach_depth(&p.keys, d, safe, target)
    }

    fn held_before(
        &self,
        i: usize,
        w: &WaitingWrite,
        (d, next): (usize, u64),
        mask: u8,
        writes: &[WaitingWrite],
        pred: &PrefixPredictor,
    ) -> bool {
        let bound = pred.bound();
        if let Some(ev_stamp) = self.evicted_before(i, (d, next), writes, pred) {
            if d >= bound {
                return false;
            }
            if self.placed_ranges.iter().any(|&(src, lo, hi, target, st)| {
                st > ev_stamp
                    && stamp_write(st) < i
                    && (mask & (1u8 << src)) != 0
                    && target == w.target
                    && d >= lo
                    && d < hi
                    && writes[src as usize].keys.get(d) == Some(&next)
            }) {
                return true;
            }
            let ev_write = stamp_write(ev_stamp);
            if self.completed < i
                && self.completed >= ev_write
                && self.unstarted_places(
                    self.completed,
                    self.interrupted_from,
                    (d, next, w.target),
                    mask,
                    writes,
                    pred,
                )
            {
                return true;
            }
            let start = (ev_write + 1).max(self.completed + 1);
            return start < i
                && (start..i)
                    .any(|j| self.unstarted_places(j, 0, (d, next, w.target), mask, writes, pred));
        }
        if pred.holds_key(next, w.target) {
            return true;
        }
        if self.placed_ranges.iter().any(|&(src, lo, hi, target, st)| {
            stamp_write(st) < i
                && (mask & (1u8 << src)) != 0
                && target == w.target
                && d >= lo
                && d < hi
                && writes[src as usize].keys.get(d) == Some(&next)
        }) {
            return true;
        }
        if self.completed < i
            && self.unstarted_places(
                self.completed,
                self.interrupted_from,
                (d, next, w.target),
                mask,
                writes,
                pred,
            )
        {
            return true;
        }
        let start = self.completed + 1;
        start < i
            && (start..i)
                .any(|j| self.unstarted_places(j, 0, (d, next, w.target), mask, writes, pred))
    }
}

#[derive(Clone, Copy)]
struct EvictionStep {
    write_idx: usize,
    stamp: usize,
    keep: Option<u32>,
    own: Option<u32>,
    touched: [u32; Waiting::MOST],
    touched_len: u8,
    excess: usize,
    steps: usize,
}

/// Bounded estimator when `replay_window` exceeds `REPLAY_WINDOW_CAP`, answering whether a
/// block survives earlier standing writes. Pools eviction step budgets across merged slices,
/// tracks queued prefixes in a compressed trie (`segs`), and preserves known victims on
/// `Replay::Fallback`. Units: `est_len`/`remaining_committed`/`cum_excess` are placements;
/// `base_depth`, `placed_depth`, and `TrieSeg::{lo, hi}` are block depths.
struct CappedCursor {
    cursor: usize,
    completed: usize,
    interrupted_from: usize,
    first_eviction: Option<usize>,
    seq: usize,
    last_evict_stamp: usize,
    budget: usize,
    est_len: usize,
    remaining_committed: usize,
    cum_excess: usize,
    cum_steps: usize,
    touched: [u32; Waiting::MOST],
    touched_len: usize,
    pending_touched: Vec<(usize, usize, u32)>,
    sweeping: bool,
    prot_dirty: bool,
    sweep: SweepSim,
    targets: [WorkerId; Waiting::MOST],
    targets_len: u8,
    next_lru: u32,
    live_roots: u16,
    segs: Vec<TrieSeg>,
    cur_blocks: Vec<u32>,
    known_evicted: FxHashMap<u32, usize>,
    evicted_in_pred: Vec<(u8, usize, usize, usize)>,
    evicted_queued: Vec<(u8, usize, usize, usize)>,
    placed_ranges: Vec<(u8, usize, usize, WorkerId, usize)>,
    base_depth: [usize; Waiting::MOST],
    placed_depth: [usize; Waiting::MOST],
    evictions: Vec<EvictionStep>,
}

impl CappedCursor {
    fn new(pred: &PrefixPredictor, sweeping: bool) -> Self {
        Self {
            cursor: 0,
            completed: 0,
            interrupted_from: 0,
            first_eviction: None,
            seq: 0,
            last_evict_stamp: 0,
            budget: PrefixPredictor::REPLAY_WINDOW_CAP,
            est_len: pred.len(),
            remaining_committed: pred.len(),
            cum_excess: 0,
            cum_steps: 0,
            touched: [0; Waiting::MOST],
            touched_len: 0,
            pending_touched: Vec::new(),
            sweeping,
            prot_dirty: false,
            sweep: pred.sweep_sim(),
            targets: [WorkerId(0); Waiting::MOST],
            targets_len: 0,
            next_lru: 0,
            live_roots: 0,
            segs: Vec::new(),
            cur_blocks: Vec::new(),
            known_evicted: FxHashMap::default(),
            evicted_in_pred: Vec::new(),
            evicted_queued: Vec::new(),
            placed_ranges: Vec::new(),
            base_depth: [0; Waiting::MOST],
            placed_depth: [0; Waiting::MOST],
            evictions: Vec::new(),
        }
    }

    fn take_lru(&mut self, override_lru: Option<u32>) -> u32 {
        override_lru.unwrap_or_else(|| {
            self.next_lru += 1;
            self.next_lru
        })
    }

    fn next_stamp(&mut self, write_idx: usize) -> Option<usize> {
        if self.seq >= SLICE_MASK {
            return None;
        }
        self.seq += 1;
        Some(replay_stamp(write_idx, self.seq))
    }

    fn record_placed(&mut self, src: usize, (lo, hi): (usize, usize), target: WorkerId) -> bool {
        if let Some(last) = self.placed_ranges.last_mut() {
            if last.0 == src as u8
                && last.2 == lo
                && last.3 == target
                && last.4 > self.last_evict_stamp
            {
                last.2 = hi;
                return true;
            }
        }
        let Some(st) = self.next_stamp(src) else {
            return false;
        };
        self.placed_ranges.push((src as u8, lo, hi, target, st));
        true
    }

    fn take_fallback(&mut self) -> FallbackVictims {
        let mut dropped_at = self.sweep.take_dropped();
        for (at, st) in mem::take(&mut self.known_evicted) {
            dropped_at
                .entry(at)
                .and_modify(|prev| *prev = (*prev).max(st))
                .or_insert(st);
        }
        let mut evicted_ranges = mem::take(&mut self.evicted_in_pred);
        evicted_ranges.extend(mem::take(&mut self.evicted_queued));
        FallbackVictims {
            dropped_at,
            evicted_ranges,
            placed_ranges: mem::take(&mut self.placed_ranges),
            completed: self.completed,
            interrupted_from: self.interrupted_from,
            first_eviction: self.first_eviction,
        }
    }

    fn charge_budget(&mut self, steps: usize) -> bool {
        if self.budget < steps {
            self.budget = 0;
            return false;
        }
        self.budget -= steps;
        #[cfg(test)]
        note_walk_steps(steps);
        true
    }

    fn kill_seg(&mut self, idx: usize, pred: &PrefixPredictor) {
        self.segs[idx].live = false;
        if let Some(pb) = self.segs[idx].pred_parent.take() {
            pred.remove_queued_child(&mut self.sweep, pb);
        }
        if let Some(p) = self.segs[idx].parent {
            let ps = &mut self.segs[usize::from(p)];
            ps.children = ps.children.saturating_sub(1);
        } else {
            self.live_roots = self.live_roots.saturating_sub(1);
        }
    }

    fn find_target_bit(&self, id: WorkerId) -> Option<u8> {
        self.targets[..usize::from(self.targets_len)]
            .iter()
            .position(|&w| w == id)
            .map(|p| p as u8)
    }

    fn target_bit(&mut self, id: WorkerId) -> u8 {
        if let Some(bit) = self.find_target_bit(id) {
            return bit;
        }
        let bit = self.targets_len;
        self.targets[usize::from(bit)] = id;
        self.targets_len += 1;
        bit
    }

    fn trie_held(&self, target_bit: u8, keys: &[u64], writes: &[WaitingWrite]) -> usize {
        let mut best = 0usize;
        let bit = 1u8 << target_bit;
        for seg in &self.segs {
            if !seg.live || (seg.new_holders & bit) == 0 || seg.hi <= best {
                continue;
            }
            let s = shared(&writes[seg.src as usize].keys[..seg.hi], keys);
            if s > seg.lo {
                best = best.max(s);
            }
        }
        best
    }

    fn refresh_in_pred_prot(&mut self, writes: &[WaitingWrite], pred: &PrefixPredictor) -> bool {
        if !self.prot_dirty {
            return true;
        }
        let n = self.segs.len();
        if !self.segs.iter().any(|s| s.live && s.in_pred) {
            self.prot_dirty = false;
            return true;
        }
        let mut done = vec![false; n];
        let mut stack = Vec::new();
        for start in 0..n {
            if done[start] || !self.segs[start].live || !self.segs[start].in_pred {
                continue;
            }
            let mut cur = start;
            while !done[cur] {
                stack.push(cur);
                match self.segs[cur].parent {
                    Some(p) if !done[usize::from(p)] => cur = usize::from(p),
                    _ => break,
                }
            }
            while let Some(idx) = stack.pop() {
                if done[idx] {
                    continue;
                }
                let seg = self.segs[idx];
                let (base_prot, stop_block) = match seg.parent {
                    Some(p) => {
                        let ps = self.segs[usize::from(p)];
                        let sb = pred.find_block(writes[ps.src as usize].keys[ps.hi - 1]);
                        (ps.cum_pred_prot, sb)
                    }
                    None => (0, None),
                };
                let Some(k) = pred.find_block(writes[seg.src as usize].keys[seg.hi - 1]) else {
                    return false;
                };
                let Some(v) =
                    pred.protected_on_sim(k, stop_block, base_prot, &self.sweep, &mut self.budget)
                else {
                    return false;
                };
                self.segs[idx].cum_pred_prot = v;
                done[idx] = true;
            }
        }
        self.prot_dirty = false;
        true
    }

    fn prot_at_depth(
        &mut self,
        (src, stop): (usize, usize),
        parent: Option<u16>,
        (cur_have, cur_prot): (usize, usize),
        writes: &[WaitingWrite],
        pred: &PrefixPredictor,
    ) -> Option<usize> {
        if stop == 0 {
            return Some(0);
        }
        if stop == cur_have {
            return Some(cur_prot);
        }
        if !self.refresh_in_pred_prot(writes, pred) {
            return None;
        }
        let (base_depth, base_prot, stop_block) = match parent {
            Some(p) => {
                let ps = self.segs[usize::from(p)];
                let sb = self
                    .cur_blocks
                    .get(ps.hi - 1)
                    .copied()
                    .or_else(|| pred.find_block(writes[ps.src as usize].keys[ps.hi - 1]));
                (ps.hi, ps.cum_pred_prot, sb)
            }
            None => (0, 0, None),
        };
        if stop == base_depth {
            return Some(base_prot);
        }
        let k = self
            .cur_blocks
            .get(stop - 1)
            .copied()
            .or_else(|| pred.find_block(writes[src].keys[stop - 1]))?;
        pred.protected_on_sim(k, stop_block, base_prot, &self.sweep, &mut self.budget)
    }

    fn mark_queued_holders(
        &mut self,
        src: usize,
        (lo, hi): (usize, usize),
        bit: u8,
        writes: &[WaitingWrite],
        pred: &PrefixPredictor,
    ) -> bool {
        for (d, &key) in writes[src].keys.iter().enumerate().take(hi).skip(lo) {
            let at = if let Some(&id) = self.cur_blocks.get(d) {
                Some(id)
            } else {
                if !self.charge_budget(1) {
                    return false;
                }
                pred.find_block(key)
            };
            if let Some(at) = at {
                self.sweep.add_queued_holder(at, bit);
            }
        }
        true
    }

    fn materialize_touched(&mut self, writes: &[WaitingWrite], pred: &PrefixPredictor) -> bool {
        if self.pending_touched.is_empty() {
            return true;
        }
        let pending = mem::take(&mut self.pending_touched);
        let saved_blocks = mem::take(&mut self.cur_blocks);
        for (src, mut depth, lru) in pending {
            if self.sweep.has_dropped() {
                depth = self.shrink_dropped_have((0, depth), &writes[src].keys, pred);
            }
            if depth == 0 {
                continue;
            }
            let target_bit = self.target_bit(writes[src].target);
            let mut cursor = TrieCursor::default();
            if !self.insert_trie(
                (src, target_bit),
                (depth, true, Some(lru)),
                (depth, depth, 0, 0),
                &mut cursor,
                writes,
                pred,
            ) {
                self.cur_blocks = saved_blocks;
                return false;
            }
        }
        self.cur_blocks = saved_blocks;
        true
    }

    fn insert_trie(
        &mut self,
        (src, target_bit): (usize, u8),
        (placed, is_end, end_lru): (usize, bool, Option<u32>),
        (pred_have, pred_held, cur_have, cur_prot): (usize, usize, usize, usize),
        cursor: &mut TrieCursor,
        writes: &[WaitingWrite],
        pred: &PrefixPredictor,
    ) -> bool {
        if placed == 0 || cursor.pos >= placed {
            if is_end && cursor.pos == placed {
                if let Some(p) = cursor.parent {
                    self.segs[usize::from(p)].lru = self.take_lru(end_lru);
                }
            }
            return true;
        }
        let bit = 1u8 << target_bit;
        while cursor.pos < placed {
            let pos = cursor.pos;
            let parent = cursor.parent;
            let key = writes[src].keys[pos];
            let mut found = None;
            if let Some(hint) = cursor.child_hint {
                let idx = usize::from(hint);
                if !self.charge_budget(1) {
                    return false;
                }
                if let Some(seg) = self.segs.get(idx) {
                    if seg.live
                        && seg.parent == parent
                        && seg.lo == pos
                        && writes[seg.src as usize].keys[pos] == key
                    {
                        found = Some(idx);
                    }
                }
            }
            if found.is_none()
                && parent.map_or(self.live_roots > 0, |p| {
                    self.segs[usize::from(p)].children > 0
                })
            {
                for idx in 0..self.segs.len() {
                    if Some(idx as u16) == cursor.child_hint {
                        continue;
                    }
                    if !self.charge_budget(1) {
                        return false;
                    }
                    let seg = self.segs[idx];
                    if seg.live
                        && seg.parent == parent
                        && seg.lo == pos
                        && writes[seg.src as usize].keys[pos] == key
                    {
                        found = Some(idx);
                        break;
                    }
                }
            }
            if let Some(idx) = found {
                let seg_hi = self.segs[idx].hi;
                let seg_src = self.segs[idx].src as usize;
                let m = shared(&writes[seg_src].keys[..seg_hi], &writes[src].keys[..placed]);
                let mut stop = m;
                if pos < pred_held && pred_held < stop {
                    stop = pred_held;
                }
                if pos < pred_have && pred_have < stop {
                    stop = pred_have;
                }
                let add_bit = if pos >= pred_held { bit } else { 0 };
                let seg_in_pred = self.segs[idx].in_pred;
                if seg_in_pred
                    && add_bit != 0
                    && (self.segs[idx].new_holders & add_bit) == 0
                    && !self.mark_queued_holders(src, (pos, stop), add_bit, writes, pred)
                {
                    return false;
                }
                if stop < seg_hi {
                    let next_holders = self.segs[idx].new_holders | add_bit;
                    let slide_parent = parent.filter(|&p| {
                        let ps = self.segs[usize::from(p)];
                        ps.live
                            && ps.children == 1
                            && ps.hi == pos
                            && ps.lru == 0
                            && ps.in_pred == seg_in_pred
                            && ps.new_holders == next_holders
                    });
                    if let Some(p) = slide_parent {
                        let pidx = usize::from(p);
                        let new_prot = if seg_in_pred {
                            let Some(v) = self.prot_at_depth(
                                (src, stop),
                                self.segs[pidx].parent,
                                (cur_have, cur_prot),
                                writes,
                                pred,
                            ) else {
                                return false;
                            };
                            v
                        } else {
                            0
                        };
                        self.segs[pidx].src = src as u8;
                        self.segs[pidx].hi = stop;
                        if seg_in_pred {
                            self.segs[pidx].cum_pred_prot = new_prot;
                        }
                        if is_end && stop == placed {
                            self.segs[pidx].lru = self.take_lru(end_lru);
                        }
                        self.segs[idx].lo = stop;
                        cursor.pos = stop;
                        cursor.child_hint = Some(idx as u16);
                        continue;
                    }
                    let old = self.segs[idx];
                    let left_prot = if seg_in_pred {
                        let Some(v) = self.prot_at_depth(
                            (src, stop),
                            parent,
                            (cur_have, cur_prot),
                            writes,
                            pred,
                        ) else {
                            return false;
                        };
                        v
                    } else {
                        0
                    };
                    let child_idx = self.segs.len() as u16;
                    if old.children > 0 {
                        if !self.charge_budget(self.segs.len()) {
                            return false;
                        }
                        for s in &mut self.segs {
                            if s.live && s.parent == Some(idx as u16) {
                                s.parent = Some(child_idx);
                            }
                        }
                    }
                    self.segs[idx].hi = stop;
                    self.segs[idx].children = 1;
                    self.segs[idx].lru = 0;
                    if seg_in_pred {
                        self.segs[idx].cum_pred_prot = left_prot;
                    }
                    self.segs.push(TrieSeg {
                        lo: stop,
                        parent: Some(idx as u16),
                        pred_parent: None,
                        ..old
                    });
                    self.segs[idx].new_holders |= add_bit;
                    if is_end && stop == placed {
                        self.segs[idx].lru = self.take_lru(end_lru);
                    }
                    cursor.pos = stop;
                    cursor.parent = Some(idx as u16);
                    cursor.child_hint = Some(child_idx);
                } else {
                    self.segs[idx].new_holders |= add_bit;
                    if is_end && stop == placed {
                        self.segs[idx].lru = self.take_lru(end_lru);
                    }
                    cursor.pos = stop;
                    cursor.parent = Some(idx as u16);
                    cursor.child_hint = None;
                }
            } else {
                let mut stop = placed;
                if pos < pred_held && pred_held < stop {
                    stop = pred_held;
                }
                if pos < pred_have && pred_have < stop {
                    stop = pred_have;
                }
                let new_holders = if pos >= pred_held { bit } else { 0 };
                let in_pred = stop <= pred_have;
                if in_pred
                    && new_holders != 0
                    && !self.mark_queued_holders(src, (pos, stop), new_holders, writes, pred)
                {
                    return false;
                }
                let seg_prot = if in_pred {
                    let Some(v) =
                        self.prot_at_depth((src, stop), parent, (cur_have, cur_prot), writes, pred)
                    else {
                        return false;
                    };
                    v
                } else {
                    0
                };
                if let Some(p) = parent {
                    let idx = usize::from(p);
                    let ps = self.segs[idx];
                    if ps.children == 0
                        && ps.src == src as u8
                        && ps.hi == pos
                        && ps.in_pred == in_pred
                        && ps.new_holders == new_holders
                    {
                        let lru = if is_end && stop == placed {
                            self.take_lru(end_lru)
                        } else {
                            0
                        };
                        self.segs[idx].hi = stop;
                        self.segs[idx].lru = lru;
                        if in_pred {
                            self.segs[idx].cum_pred_prot = seg_prot;
                        }
                        cursor.pos = stop;
                        cursor.child_hint = None;
                        continue;
                    }
                }
                let mut pred_parent = None;
                if let Some(p) = parent {
                    let idx = usize::from(p);
                    if !in_pred && self.segs[idx].in_pred {
                        let pb =
                            self.cur_blocks
                                .get(self.segs[idx].hi - 1)
                                .copied()
                                .or_else(|| {
                                    pred.find_block(
                                        writes[self.segs[idx].src as usize].keys
                                            [self.segs[idx].hi - 1],
                                    )
                                });
                        if let Some(pb) = pb {
                            self.sweep.add_queued_child(pb);
                            pred_parent = Some(pb);
                        }
                    }
                    if self.segs[idx].children == 0 {
                        self.segs[idx].lru = 0;
                    } else if !self.segs[idx].in_pred {
                        self.next_lru += 1;
                        self.segs[idx].lru = self.next_lru;
                    }
                    self.segs[idx].children += 1;
                } else {
                    self.live_roots += 1;
                }
                let lru = if is_end && stop == placed {
                    self.take_lru(end_lru)
                } else {
                    0
                };
                let new_idx = self.segs.len() as u16;
                self.segs.push(TrieSeg {
                    src: src as u8,
                    lo: pos,
                    hi: stop,
                    parent,
                    children: 0,
                    in_pred,
                    live: true,
                    new_holders,
                    lru,
                    cum_pred_prot: seg_prot,
                    pred_parent,
                });
                cursor.pos = stop;
                cursor.parent = Some(new_idx);
                cursor.child_hint = None;
            }
        }
        true
    }

    fn extra_on(&self, target_bit: u8, prefix: &[u64], writes: &[WaitingWrite]) -> usize {
        let mut total = 0usize;
        let other_mask = !(1u8 << target_bit);
        for seg in &self.segs {
            if !seg.live || seg.lo >= prefix.len() {
                continue;
            }
            let others = (seg.new_holders & other_mask).count_ones() as usize;
            if others == 0 {
                continue;
            }
            let s = shared(&writes[seg.src as usize].keys[..seg.hi], prefix);
            if s > seg.lo {
                total = total.saturating_add((s - seg.lo).saturating_mul(others));
            }
        }
        total
    }

    fn in_pred_unprotected(
        &mut self,
        slice_keys: &[u64],
        (cur_have, cur_prot): (usize, usize),
        writes: &[WaitingWrite],
        pred: &PrefixPredictor,
    ) -> Option<usize> {
        if !self.refresh_in_pred_prot(writes, pred) {
            return None;
        }
        let mut total = 0usize;
        for idx in 0..self.segs.len() {
            let seg = self.segs[idx];
            if !seg.live || !seg.in_pred {
                continue;
            }
            let prot = shared(&writes[seg.src as usize].keys[..seg.hi], slice_keys);
            if prot >= seg.hi {
                continue;
            }
            let base = if prot <= seg.lo {
                seg.parent
                    .map_or(0, |p| self.segs[usize::from(p)].cum_pred_prot)
            } else if prot == cur_have {
                cur_prot
            } else {
                self.prot_at_depth(
                    (seg.src as usize, prot),
                    seg.parent,
                    (cur_have, cur_prot),
                    writes,
                    pred,
                )?
            };
            total = total.saturating_add(seg.cum_pred_prot.saturating_sub(base));
        }
        Some(total)
    }

    fn sync_dropped_segs(
        &mut self,
        ev_stamp: usize,
        writes: &[WaitingWrite],
        pred: &PrefixPredictor,
    ) {
        loop {
            let mut changed = false;
            for idx in 0..self.segs.len() {
                let seg = self.segs[idx];
                if !seg.live || !seg.in_pred || seg.children != 0 {
                    continue;
                }
                let old_hi = seg.hi;
                let mut cur_hi = old_hi;
                let mut dropped_prot = 0usize;
                while cur_hi > seg.lo {
                    let key = writes[seg.src as usize].keys[cur_hi - 1];
                    let Some(at) = pred.find_block(key) else {
                        break;
                    };
                    if self.sweep.dropped_at(at).is_none() {
                        break;
                    }
                    dropped_prot =
                        dropped_prot.saturating_add(pred.remaining_holders(at, &self.sweep));
                    cur_hi -= 1;
                }
                if cur_hi < old_hi {
                    changed = true;
                    self.evicted_in_pred
                        .push((seg.src, cur_hi, old_hi, ev_stamp));
                    self.segs[idx].hi = cur_hi;
                    self.segs[idx].cum_pred_prot =
                        self.segs[idx].cum_pred_prot.saturating_sub(dropped_prot);
                    if cur_hi == seg.lo {
                        self.kill_seg(idx, pred);
                    } else {
                        self.segs[idx].lru = 0;
                    }
                }
            }
            if !changed {
                break;
            }
        }
    }

    fn evict_queued(
        &mut self,
        ev_stamp: usize,
        (mut need, mut max_steps): (usize, usize),
        slice_keys: &[u64],
        writes: &[WaitingWrite],
        pred: &PrefixPredictor,
        max_lru: Option<u32>,
    ) -> Option<(usize, usize, usize)> {
        if !self.sweeping && !self.refresh_in_pred_prot(writes, pred) {
            return None;
        }
        let (mut committed_freed, mut total_freed, mut steps_used) = (0usize, 0usize, 0usize);
        while need > 0 && max_steps > 0 {
            let mut best: Option<(usize, u32, usize)> = None;
            for (idx, seg) in self.segs.iter().enumerate() {
                if !seg.live
                    || seg.children != 0
                    || (!seg.in_pred && seg.new_holders == 0)
                    || max_lru.is_some_and(|cap| seg.lru > cap)
                {
                    continue;
                }
                let prot = shared(&writes[seg.src as usize].keys[..seg.hi], slice_keys);
                let floor = seg.lo.max(prot);
                let evictable = seg.hi.saturating_sub(floor);
                if evictable == 0 {
                    continue;
                }
                if best.is_none_or(|(_, lru, _)| seg.lru < lru) {
                    best = Some((idx, seg.lru, evictable));
                }
            }
            let Some((idx, _, evictable)) = best else {
                break;
            };
            let seg = self.segs[idx];
            let q_holders = seg.new_holders.count_ones() as usize;
            if !seg.in_pred {
                let drop_blocks = need.div_ceil(q_holders).min(evictable).min(max_steps);
                let freed = drop_blocks.saturating_mul(q_holders);
                let old_hi = self.segs[idx].hi;
                let new_hi = old_hi - drop_blocks;
                self.segs[idx].hi = new_hi;
                self.evicted_queued
                    .push((seg.src, new_hi, old_hi, ev_stamp));
                total_freed = total_freed.saturating_add(freed);
                steps_used = steps_used.saturating_add(drop_blocks);
                max_steps -= drop_blocks;
                need = need.saturating_sub(freed);
                if new_hi == self.segs[idx].lo {
                    self.kill_seg(idx, pred);
                } else {
                    self.segs[idx].lru = 0;
                }
                continue;
            }
            let seg_len = seg.hi - seg.lo;
            let parent_prot = seg
                .parent
                .map_or(0, |p| self.segs[usize::from(p)].cum_pred_prot);
            let seg_pred = seg
                .cum_pred_prot
                .saturating_sub(parent_prot)
                .min(self.remaining_committed);
            let whole_total = seg_pred.saturating_add(seg_len.saturating_mul(q_holders));
            if !self.sweeping && evictable == seg_len && max_steps >= seg_len && need >= whole_total
            {
                self.evicted_in_pred
                    .push((seg.src, seg.lo, seg.hi, ev_stamp));
                self.remaining_committed = self.remaining_committed.saturating_sub(seg_pred);
                committed_freed = committed_freed.saturating_add(seg_pred);
                total_freed = total_freed.saturating_add(whole_total);
                steps_used = steps_used.saturating_add(seg_len);
                max_steps -= seg_len;
                need = need.saturating_sub(whole_total);
                self.kill_seg(idx, pred);
                continue;
            }
            let old_hi = seg.hi;
            let floor = old_hi - evictable;
            let mut cur_hi = old_hi;
            while cur_hi > floor && need > 0 && max_steps > 0 {
                if !self.charge_budget(1) {
                    if cur_hi < old_hi {
                        self.evicted_in_pred
                            .push((seg.src, cur_hi, old_hi, ev_stamp));
                    }
                    return None;
                }
                cur_hi -= 1;
                let key = writes[seg.src as usize].keys[cur_hi];
                let mut block_pred = 0usize;
                let mut prot_sub = 0usize;
                if let Some(at) = pred.find_block(key) {
                    prot_sub = pred.remaining_holders(at, &self.sweep);
                    if self.sweep.dropped_at(at).is_none() {
                        block_pred = prot_sub.min(self.remaining_committed);
                    }
                    self.sweep.record_drop(at, ev_stamp);
                    self.sweep.remove_queued_holder(at);
                }
                let block_freed = block_pred.saturating_add(q_holders);
                self.remaining_committed = self.remaining_committed.saturating_sub(block_pred);
                self.segs[idx].cum_pred_prot =
                    self.segs[idx].cum_pred_prot.saturating_sub(prot_sub);
                committed_freed = committed_freed.saturating_add(block_pred);
                total_freed = total_freed.saturating_add(block_freed);
                steps_used += 1;
                max_steps -= 1;
                need = need.saturating_sub(block_freed);
            }
            if cur_hi < old_hi {
                self.evicted_in_pred
                    .push((seg.src, cur_hi, old_hi, ev_stamp));
                self.segs[idx].hi = cur_hi;
                if cur_hi == seg.lo {
                    self.kill_seg(idx, pred);
                } else {
                    self.segs[idx].lru = 0;
                }
            } else {
                break;
            }
        }
        Some((committed_freed, total_freed, steps_used))
    }

    fn apply_eviction(
        &mut self,
        j: usize,
        (over, max_steps): (usize, usize),
        (keep, own, cur_have, cur_prot, exact_committed): (
            Option<u32>,
            Option<u32>,
            usize,
            usize,
            bool,
        ),
        slice_keys: &[u64],
        writes: &[WaitingWrite],
        pred: &PrefixPredictor,
    ) -> Option<(usize, usize)> {
        if !self.materialize_touched(writes, pred) {
            return None;
        }
        let ev_stamp = self.next_stamp(j)?;
        self.last_evict_stamp = ev_stamp;
        let (mut total_freed, mut steps_used, mut lazy_committed) = (0usize, 0usize, 0usize);
        if self.sweeping {
            if self.remaining_committed > cur_prot || self.sweep.maybe_has_waiting() {
                let (c_freed, v_freed, v_steps) = pred.record_eviction_victims(
                    &mut self.sweep,
                    ev_stamp,
                    (keep, own),
                    &self.touched[..self.touched_len],
                    (over, max_steps),
                    &mut self.budget,
                )?;
                self.remaining_committed = self.remaining_committed.saturating_sub(c_freed);
                total_freed = total_freed.saturating_add(v_freed);
                steps_used = steps_used.saturating_add(v_steps);
                if v_freed > 0 || v_steps > 0 {
                    self.sync_dropped_segs(ev_stamp, writes, pred);
                }
            }
            let rem_need = over.saturating_sub(total_freed);
            let rem_steps = max_steps.saturating_sub(steps_used);
            if rem_need > 0 && rem_steps > 0 {
                let (_, q_total, q_steps) = self.evict_queued(
                    ev_stamp,
                    (rem_need, rem_steps),
                    slice_keys,
                    writes,
                    pred,
                    None,
                )?;
                total_freed = total_freed.saturating_add(q_total);
                steps_used = steps_used.saturating_add(q_steps);
            }
        } else {
            let mut zero_steps = 0usize;
            if self
                .segs
                .iter()
                .any(|s| s.live && s.children == 0 && s.lru == 0)
            {
                let (_, z_total, z_steps) = self.evict_queued(
                    ev_stamp,
                    (over, max_steps),
                    slice_keys,
                    writes,
                    pred,
                    Some(0),
                )?;
                total_freed = total_freed.saturating_add(z_total);
                steps_used = steps_used.saturating_add(z_steps);
                zero_steps = z_steps;
            }
            let rem_after_zero = over.saturating_sub(total_freed);
            let rem_steps_after_zero = max_steps.saturating_sub(zero_steps);
            if rem_after_zero > 0 && rem_steps_after_zero > 0 {
                if exact_committed && self.cum_excess == 0 {
                    if self.remaining_committed > cur_prot || self.sweep.maybe_has_waiting() {
                        let (c_freed, v_freed, v_steps) = pred.record_eviction_victims(
                            &mut self.sweep,
                            ev_stamp,
                            (keep, own),
                            &self.touched[..self.touched_len],
                            (rem_after_zero, rem_steps_after_zero),
                            &mut self.budget,
                        )?;
                        self.remaining_committed = self.remaining_committed.saturating_sub(c_freed);
                        total_freed = total_freed.saturating_add(v_freed);
                        steps_used = steps_used.saturating_add(v_steps);
                        if v_freed > 0 || v_steps > 0 {
                            self.sync_dropped_segs(ev_stamp, writes, pred);
                        }
                    }
                } else {
                    let unprot_in_segs =
                        self.in_pred_unprotected(slice_keys, (cur_have, cur_prot), writes, pred)?;
                    let avail_outside = self
                        .remaining_committed
                        .saturating_sub(cur_prot)
                        .saturating_sub(unprot_in_segs);
                    let from_outside = rem_after_zero.min(avail_outside);
                    self.remaining_committed -= from_outside;
                    lazy_committed = from_outside;
                    total_freed = total_freed.saturating_add(from_outside);
                    steps_used = steps_used.saturating_add(from_outside);
                }
            }
            let rem_need = over.saturating_sub(total_freed);
            let rem_steps = if exact_committed && self.cum_excess == 0 {
                max_steps.saturating_sub(steps_used)
            } else {
                max_steps.saturating_sub(zero_steps)
            };
            if rem_need > 0 && rem_steps > 0 {
                let (_, q_total, q_steps) = self.evict_queued(
                    ev_stamp,
                    (rem_need, rem_steps),
                    slice_keys,
                    writes,
                    pred,
                    None,
                )?;
                total_freed = total_freed.saturating_add(q_total);
                steps_used = steps_used.saturating_add(q_steps);
            }
        }
        if total_freed > 0 {
            self.first_eviction.get_or_insert(j);
        }
        if lazy_committed > 0 {
            self.cum_excess = self.cum_excess.saturating_add(lazy_committed);
            self.cum_steps = self.cum_steps.saturating_add(max_steps);
            let snap = EvictionStep {
                write_idx: j,
                stamp: ev_stamp,
                keep,
                own,
                touched: self.touched,
                touched_len: self.touched_len as u8,
                excess: self.cum_excess,
                steps: self.cum_steps,
            };
            if let Some(last) = self
                .evictions
                .last_mut()
                .filter(|e| e.write_idx == j && e.keep == keep && e.own == own)
            {
                *last = snap;
            } else if self.evictions.len() < PrefixPredictor::REPLAY_WINDOW_CAP {
                self.evictions.push(snap);
            } else {
                return None;
            }
        }
        Some((total_freed, steps_used))
    }

    fn sweep_end(
        &mut self,
        j: usize,
        bound: usize,
        writes: &[WaitingWrite],
        pred: &PrefixPredictor,
    ) -> Option<bool> {
        if !self.sweeping {
            return Some(false);
        }
        let mut rem = PrefixRecord::SWEEP;
        let mut worked = false;
        if self.est_len > bound {
            let need = self.est_len - bound;
            let (freed, used) =
                self.apply_eviction(j, (need, rem), (None, None, 0, 0, false), &[], writes, pred)?;
            self.est_len = self.est_len.saturating_sub(freed);
            rem = rem.saturating_sub(used);
            worked |= freed > 0 || used > 0;
        }
        if rem > 0 {
            let ev_stamp = self.next_stamp(j)?;
            let dropped_before = self.sweep.dropped_len();
            let (freed, visited, done) =
                pred.sweep_step(&mut self.sweep, ev_stamp, rem, &mut self.budget);
            self.est_len = self.est_len.saturating_sub(freed);
            self.remaining_committed = self.remaining_committed.saturating_sub(freed);
            worked |= freed > 0 || visited > 0 || self.sweep.dropped_len() > dropped_before;
            if freed > 0 {
                self.prot_dirty = true;
            }
            if freed > 0 || self.sweep.dropped_len() > dropped_before {
                self.last_evict_stamp = ev_stamp;
                self.sync_dropped_segs(ev_stamp, writes, pred);
            }
            if done && self.est_len <= bound {
                self.sweeping = false;
            } else if !done && self.budget == 0 {
                return None;
            }
        }
        Some(worked)
    }

    fn placed_after(
        &self,
        ev_stamp: usize,
        limit: usize,
        mask: u8,
        target: WorkerId,
        (d, next): (usize, u64),
        writes: &[WaitingWrite],
    ) -> bool {
        self.placed_ranges.iter().any(|&(src, lo, hi, who, st)| {
            st > ev_stamp
                && stamp_write(st) < limit
                && (mask & (1u8 << src)) != 0
                && who == target
                && d >= lo
                && d < hi
                && writes[src as usize].keys.get(d) == Some(&next)
        })
    }

    fn shrink_dropped_have(
        &self,
        (floor, have): (usize, usize),
        keys: &[u64],
        pred: &PrefixPredictor,
    ) -> usize {
        let is_dropped = |d: usize| {
            pred.find_block(keys[d])
                .is_some_and(|at| self.sweep.dropped_at(at).is_some())
        };
        if have <= floor || !is_dropped(have - 1) {
            return have;
        }
        if is_dropped(floor) {
            return floor;
        }
        let (mut lo, mut hi) = (floor + 1, have - 1);
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            if is_dropped(mid) {
                hi = mid;
            } else {
                lo = mid + 1;
            }
        }
        lo
    }

    fn committed_evicted_at(
        &mut self,
        limit: usize,
        (d, next): (usize, u64),
        (mask, writes): (u8, &[WaitingWrite]),
        pred: &PrefixPredictor,
    ) -> Option<Option<usize>> {
        let block = pred.find_block(next);
        let mut best: Option<usize> = None;
        if let Some(at) = block {
            if let Some(st) = self
                .sweep
                .dropped_at(at)
                .filter(|&st| stamp_write(st) < limit)
            {
                best = Some(best.map_or(st, |prev| prev.max(st)));
            }
            if let Some(&st) = self
                .known_evicted
                .get(&at)
                .filter(|&&st| stamp_write(st) < limit)
            {
                best = Some(best.map_or(st, |prev| prev.max(st)));
            }
        }
        if let Some(st) = self
            .evicted_in_pred
            .iter()
            .filter(|&&(src, lo, hi, st)| {
                stamp_write(st) < limit
                    && d >= lo
                    && d < hi
                    && writes[src as usize].keys.get(d) == Some(&next)
            })
            .map(|&(_, _, _, st)| st)
            .max()
        {
            best = Some(best.map_or(st, |prev| prev.max(st)));
        }
        if best.is_some() {
            return Some(best);
        }
        for &ev in &self.evictions {
            if ev.write_idx >= limit {
                break;
            }
            let mut shield = 0usize;
            for (m, q) in writes[..ev.write_idx].iter().enumerate() {
                if (mask & (1u8 << m)) != 0
                    && q.keys.get(d) == Some(&next)
                    && self.placed_depth[m] > d + 1
                {
                    shield = shield.saturating_add(
                        self.placed_depth[m].saturating_sub((d + 1).max(self.base_depth[m])),
                    );
                }
            }
            if ev.excess > shield {
                let evicted = pred.evicts_key_sim(
                    next,
                    (ev.keep, ev.own),
                    &ev.touched[..ev.touched_len as usize],
                    (ev.excess - shield, ev.steps),
                    (&self.sweep, ev.stamp, &mut self.budget),
                );
                if !evicted && self.budget == 0 {
                    return None;
                }
                if evicted {
                    if let Some(at) = block {
                        self.known_evicted
                            .entry(at)
                            .and_modify(|prev| *prev = (*prev).max(ev.stamp))
                            .or_insert(ev.stamp);
                    }
                    return Some(Some(ev.stamp));
                }
            }
        }
        Some(None)
    }

    fn surviving_have(
        &mut self,
        limit: usize,
        (floor, have): (usize, usize),
        keys: &[u64],
        (mask, writes): (u8, &[WaitingWrite]),
        pred: &PrefixPredictor,
    ) -> Option<usize> {
        if have <= floor
            || (self.cum_excess == 0
                && !self.sweep.has_dropped()
                && self.evicted_in_pred.is_empty())
        {
            return Some(have);
        }
        if self
            .committed_evicted_at(limit, (have - 1, keys[have - 1]), (mask, writes), pred)?
            .is_none()
        {
            return Some(have);
        }
        if self
            .committed_evicted_at(limit, (floor, keys[floor]), (mask, writes), pred)?
            .is_some()
        {
            return Some(floor);
        }
        let (mut lo, mut hi) = (floor + 1, have - 1);
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            if self
                .committed_evicted_at(limit, (mid, keys[mid]), (mask, writes), pred)?
                .is_some()
            {
                hi = mid;
            } else {
                lo = mid + 1;
            }
        }
        Some(lo)
    }

    fn place_prefix(
        &mut self,
        j: usize,
        target_bit: u8,
        (end, placed, slices): (usize, &mut usize, usize),
        (held_slice, cur_have, cur_keep, cur_own, cur_prot, exact_committed): (
            usize,
            usize,
            Option<u32>,
            Option<u32>,
            usize,
            bool,
        ),
        writes: &[WaitingWrite],
        pred: &PrefixPredictor,
    ) -> Option<usize> {
        let p = &writes[j];
        let bound = pred.bound();
        let extra = self.extra_on(target_bit, &p.keys[..end], writes);
        let own_new = (*placed).min(end).saturating_sub(held_slice);
        let need = end.saturating_sub(*placed);
        let prot = cur_prot.saturating_add(own_new).saturating_add(extra);
        let mut room = bound.saturating_sub(prot);
        if self.cum_excess > 0 && room < need {
            if let Some(k) = cur_keep {
                if let Some(avail) = pred.room_after_evict_sim(
                    k,
                    cur_own,
                    &self.touched[..self.touched_len],
                    (self.cum_excess, self.cum_steps),
                    (&self.sweep, &mut self.budget),
                ) {
                    room = room.max(avail.saturating_sub((*placed).max(held_slice) + extra));
                } else if self.budget == 0 {
                    return None;
                }
            }
        }
        let add = need.min(room);
        if need > 0 {
            let over = self.est_len.saturating_add(need).saturating_sub(bound);
            if over > 0 {
                let steps = need
                    .saturating_mul(2)
                    .saturating_add(slices.saturating_mul(8));
                let (freed, _) = self.apply_eviction(
                    j,
                    (over, steps),
                    (cur_keep, cur_own, cur_have, cur_prot, exact_committed),
                    &p.keys[..end],
                    writes,
                    pred,
                )?;
                self.est_len = self.est_len.saturating_sub(freed);
            }
            let actual = add.min(bound.saturating_sub(self.est_len));
            *placed += actual;
            self.est_len = self.est_len.saturating_add(actual);
        }
        Some(room)
    }

    fn retry_end(
        &mut self,
        (j, target_bit, e): (usize, u8, usize),
        (placed, eff_have, eff_held): (&mut usize, &mut usize, &mut usize),
        trie_cursor: &mut TrieCursor,
        (mask, writes): (u8, &[WaitingWrite]),
        pred: &PrefixPredictor,
    ) -> bool {
        if e <= *placed {
            return true;
        }
        let p = &writes[j];
        let e_have = e.min(*eff_have);
        let e_held = e.min(*eff_held);
        let e_keep = (e_have > 0)
            .then(|| pred.find_block(p.keys[e_have - 1]))
            .flatten();
        let e_own = (e_held > 0)
            .then(|| pred.find_block(p.keys[e_held - 1]))
            .flatten();
        let e_prot = match e_keep {
            Some(k) => match pred.protected_on_sim(k, None, 0, &self.sweep, &mut self.budget) {
                Some(v) => v,
                None => return false,
            },
            None => 0,
        };
        let before_end = *placed;
        let had_ev = (
            self.cum_excess,
            self.sweep.dropped_len(),
            self.evicted_in_pred.len(),
        );
        if self
            .place_prefix(
                j,
                target_bit,
                (e, placed, 1),
                (e_held, e_have, e_keep, e_own, e_prot, *eff_have > e_have),
                writes,
                pred,
            )
            .is_none()
        {
            return false;
        }
        if *placed > before_end && !self.record_placed(j, (before_end, *placed), p.target) {
            return false;
        }
        if *eff_have > e_have
            && (
                self.cum_excess,
                self.sweep.dropped_len(),
                self.evicted_in_pred.len(),
            ) != had_ev
        {
            if self.cum_excess == 0 && self.evicted_in_pred.is_empty() {
                *eff_have = self.shrink_dropped_have((e_have, *eff_have), &p.keys, pred);
            } else {
                let Some(next_have) =
                    self.surviving_have(j + 1, (e_have, *eff_have), &p.keys, (mask, writes), pred)
                else {
                    return false;
                };
                *eff_have = next_have;
            }
            *eff_held = (*eff_held).min(*eff_have);
        }
        if *placed > before_end
            && !self.insert_trie(
                (j, target_bit),
                (*placed, true, None),
                (*eff_have, *eff_held, e_have, e_prot),
                trie_cursor,
                writes,
                pred,
            )
        {
            return false;
        }
        self.interrupted_from = *placed;
        true
    }

    fn advance_one(
        &mut self,
        j: usize,
        mask: u8,
        writes: &[WaitingWrite],
        pred: &PrefixPredictor,
    ) -> bool {
        self.seq = 0;
        self.interrupted_from = 0;
        let p = &writes[j];
        if p.keys.is_empty() {
            return true;
        }
        let bound = pred.bound();
        let target_bit = self.target_bit(p.target);
        let (have_all, held_all, keep_all, own_all) = pred.depths_on(&p.keys, p.target);
        let Some(mut eff_have) =
            self.surviving_have(j, (0, have_all), &p.keys, (mask, writes), pred)
        else {
            return false;
        };
        let mut eff_held = held_all.min(eff_have);
        if eff_held == p.keys.len() {
            self.base_depth[j] = eff_held;
            self.placed_depth[j] = eff_held;
            if let Some(end) = keep_all {
                Waiting::touch_end(&mut self.touched, &mut self.touched_len, end);
                self.next_lru += 1;
                self.pending_touched.push((j, eff_held, self.next_lru));
            }
            self.interrupted_from = p.keys.len();
            return self.sweep_end(j, bound, writes, pred).is_some();
        }
        let prior_held = eff_held.max(self.trie_held(target_bit, &p.keys, writes));
        let mut max_queued_shared = 0usize;
        for seg in &self.segs {
            if seg.live && seg.new_holders != 0 {
                let s = shared(&writes[seg.src as usize].keys[..seg.hi], &p.keys);
                max_queued_shared = max_queued_shared.max(s);
            }
        }
        self.cur_blocks.clear();
        let mut done = p.done.min(p.keys.len());
        let mut placed = prior_held;
        let step = placed.saturating_sub(done) / PrefixRecord::SLICE + 1;
        let mut end = (done + step * PrefixRecord::SLICE).min(p.keys.len());
        let mut ends_at = p.ends.partition_point(|&(e, _)| e <= placed);
        let shared_limit = eff_have.max(max_queued_shared);
        let (mut prev_have, mut prev_keep, mut prev_prot) = (0usize, None::<u32>, 0usize);
        let mut last_touched = None::<u32>;
        let mut trie_cursor = TrieCursor::default();
        loop {
            if self.est_len <= bound && ends_at >= p.ends.len() && done >= shared_limit {
                end = p.keys.len();
            }
            let cur_have = eff_have.min(end);
            if cur_have > prev_have {
                if let Some(k) = pred.find_block(p.keys[cur_have - 1]) {
                    let out = (self.cur_blocks.len() == prev_have).then_some(&mut self.cur_blocks);
                    let Some(prot) = pred.protected_on_into(
                        k,
                        prev_keep,
                        prev_prot,
                        &self.sweep,
                        &mut self.budget,
                        out,
                    ) else {
                        return false;
                    };
                    (prev_have, prev_keep, prev_prot) = (cur_have, Some(k), prot);
                }
            }
            let (cur_keep, cur_prot) = (prev_keep, prev_prot);
            let held_slice = eff_held.min(cur_have);
            let cur_own = if held_slice == 0 {
                None
            } else if held_slice == held_all {
                own_all
            } else {
                pred.find_block(p.keys[held_slice - 1])
            };
            let slices = end
                .saturating_sub(done)
                .div_ceil(PrefixRecord::SLICE)
                .max(1);
            let before_slice = placed;
            let had_ev = (
                self.cum_excess,
                self.sweep.dropped_len(),
                self.evicted_in_pred.len(),
            );
            let Some(slice_room) = self.place_prefix(
                j,
                target_bit,
                (end, &mut placed, slices),
                (
                    held_slice,
                    cur_have,
                    cur_keep,
                    cur_own,
                    cur_prot,
                    eff_have > cur_have,
                ),
                writes,
                pred,
            ) else {
                return false;
            };
            if placed > before_slice && !self.record_placed(j, (before_slice, placed), p.target) {
                return false;
            }
            if eff_have > cur_have
                && (
                    self.cum_excess,
                    self.sweep.dropped_len(),
                    self.evicted_in_pred.len(),
                ) != had_ev
            {
                if self.cum_excess == 0 && self.evicted_in_pred.is_empty() {
                    eff_have = self.shrink_dropped_have((cur_have, eff_have), &p.keys, pred);
                } else {
                    let Some(next_have) = self.surviving_have(
                        j + 1,
                        (cur_have, eff_have),
                        &p.keys,
                        (mask, writes),
                        pred,
                    ) else {
                        return false;
                    };
                    eff_have = next_have;
                }
                eff_held = eff_held.min(eff_have);
            }
            if placed > before_slice
                && !self.insert_trie(
                    (j, target_bit),
                    (placed, false, None),
                    (eff_have, eff_held, cur_have, cur_prot),
                    &mut trie_cursor,
                    writes,
                    pred,
                )
            {
                return false;
            }
            self.interrupted_from = placed;
            last_touched = cur_keep.or(last_touched);
            if placed < end {
                while ends_at < p.ends.len() && p.ends[ends_at].0 < end {
                    let e = p.ends[ends_at].0;
                    ends_at += 1;
                    if !self.retry_end(
                        (j, target_bit, e),
                        (&mut placed, &mut eff_have, &mut eff_held),
                        &mut trie_cursor,
                        (mask, writes),
                        pred,
                    ) {
                        return false;
                    }
                }
            }
            while ends_at < p.ends.len() && p.ends[ends_at].0 <= placed {
                ends_at += 1;
            }
            if end == p.keys.len()
                || (slice_room == 0 && self.est_len <= bound && ends_at >= p.ends.len())
            {
                break;
            }
            done = end;
            end = (done + PrefixRecord::SLICE).min(p.keys.len());
        }
        if placed > prior_held {
            if let Some(end_idx) = trie_cursor.parent {
                self.next_lru += 1;
                self.segs[usize::from(end_idx)].lru = self.next_lru;
            }
            if let Some(end) = last_touched {
                Waiting::touch_end(&mut self.touched, &mut self.touched_len, end);
                if placed < prev_have {
                    self.next_lru += 1;
                    self.pending_touched.push((j, prev_have, self.next_lru));
                }
            }
        } else {
            if placed == prior_held
                && placed > eff_held
                && !self.insert_trie(
                    (j, target_bit),
                    (placed, true, None),
                    (eff_have, eff_held, prev_have, prev_prot),
                    &mut trie_cursor,
                    writes,
                    pred,
                )
            {
                return false;
            }
            if let Some(end) = last_touched {
                Waiting::touch_end(&mut self.touched, &mut self.touched_len, end);
                if placed <= eff_held && prev_have > 0 {
                    self.next_lru += 1;
                    self.pending_touched.push((j, prev_have, self.next_lru));
                }
            }
        }
        self.base_depth[j] = prior_held;
        self.placed_depth[j] = placed;
        let has_unresolved_ends = ends_at < p.ends.len();
        if !has_unresolved_ends {
            self.interrupted_from = p.keys.len();
        }
        let Some(swept) = self.sweep_end(j, bound, writes, pred) else {
            return false;
        };
        if swept && has_unresolved_ends {
            if self.sweep.has_dropped() {
                let Some(next_have) =
                    self.surviving_have(j + 1, (0, eff_have), &p.keys, (mask, writes), pred)
                else {
                    return false;
                };
                eff_have = next_have;
                eff_held = eff_held.min(eff_have);
            }
            while ends_at < p.ends.len() {
                let e = p.ends[ends_at].0;
                ends_at += 1;
                if !self.retry_end(
                    (j, target_bit, e),
                    (&mut placed, &mut eff_have, &mut eff_held),
                    &mut trie_cursor,
                    (mask, writes),
                    pred,
                ) {
                    return false;
                }
            }
            self.placed_depth[j] = placed;
        }
        self.interrupted_from = p.keys.len();
        true
    }

    fn holds_before(
        &mut self,
        i: usize,
        w: &WaitingWrite,
        (d, next): (usize, u64),
        (mask, writes): (u8, &[WaitingWrite]),
        pred: &PrefixPredictor,
    ) -> Option<bool> {
        let mut in_pred_added = false;
        if let Some(bit) = self.find_target_bit(w.target) {
            let bit_mask = 1u8 << bit;
            for seg in &self.segs {
                if !seg.live
                    || seg.lo > d
                    || d >= seg.hi
                    || (seg.new_holders & bit_mask) == 0
                    || writes[seg.src as usize].keys.get(d) != Some(&next)
                {
                    continue;
                }
                if !seg.in_pred {
                    return Some(true);
                }
                in_pred_added = true;
            }
        }
        if !pred.holds_key(next, w.target) && !in_pred_added {
            return Some(false);
        }
        if self.evictions.is_empty() && !self.sweep.has_dropped() && self.evicted_in_pred.is_empty()
        {
            return Some(true);
        }
        match self.committed_evicted_at(i, (d, next), (mask, writes), pred)? {
            None => Some(true),
            Some(ev_stamp) => Some(
                in_pred_added
                    && d < pred.bound()
                    && self.placed_after(ev_stamp, i, mask, w.target, (d, next), writes),
            ),
        }
    }
}

struct ReplayCursor {
    sim: PrefixPredictor,
    cursor: usize,
    sweeping: bool,
    until: usize,
}

enum Replay {
    Pending,
    Active(Box<ReplayCursor>),
    Capped(Box<CappedCursor>),
    Fallback(Box<FallbackVictims>),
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
    mut stamp: S,
) {
    let (keys, waiting, ends) = (&mut buffers.keys, &mut buffers.waiting, &mut buffers.ends);
    let timed = stamp.stated().is_some();
    let waited = if waiting.writes.is_empty() {
        0
    } else {
        let (done, merged) = waiting.take_leading(record, keys, target, read.epochs, timed, ends);
        stamp = merged.map_or(stamp, |m| stamp.merge(m));
        done
    };
    let named = if held { read.blocks as usize } else { 0 };
    let known = named.max(waited);
    let done = record.write(keys, known, target, read.tick, read.epochs, (stamp, ends));
    if let Some(done) = done.filter(|&done| done < keys.len() || timed) {
        let kept = (stamp.stated(), mem::take(ends));
        waiting.keep(record, keys, done, target, *read, kept);
    } else {
        ends.clear();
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

#[inline(always)]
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
    decide: impl FnMut(&mut RequestFacts<'_>, bool) -> Decision,
) -> Decision {
    decide_hashed_lent_inner::<false, A>(
        affinity, pool, spec, workers, ids, facts, places, None, token_key, text_key, sends_to,
        hashed, kept, now, decide,
    )
}

#[inline(never)]
#[expect(
    clippy::too_many_arguments,
    reason = "same arguments as `decide_hashed_lent` plus the direct column eligibility filter"
)]
pub(super) fn decide_hashed_lent_filtered<'p, 'h, 'r, A: Again>(
    affinity: &Affinity,
    pool: &PoolAffinity,
    spec: &AppliedSpec,
    workers: &[Arc<dyn Worker>],
    ids: &[WorkerId],
    facts: &mut RequestFacts<'_>,
    places: Option<&[u32]>,
    column_filter: &ColumnFilter<'_>,
    token_key: impl FnOnce(usize) -> Option<TokenKey<'p>>,
    text_key: impl FnOnce() -> Option<TextKey<'p>>,
    sends_to: impl Fn(&Target, &str) -> bool,
    hashed: impl FnOnce() -> Option<&'h PromptHashes>,
    kept: &impl Keeps<'r>,
    now: impl FnOnce() -> Instant,
    decide: impl FnMut(&mut RequestFacts<'_>, bool) -> Decision,
) -> Decision {
    decide_hashed_lent_inner::<true, A>(
        affinity,
        pool,
        spec,
        workers,
        ids,
        facts,
        places,
        Some(column_filter),
        token_key,
        text_key,
        sends_to,
        hashed,
        kept,
        now,
        decide,
    )
}

#[inline(always)]
#[expect(
    clippy::too_many_arguments,
    reason = "shared monomorphized `decide_hashed_lent` separating unfiltered from filtered column tracking"
)]
fn decide_hashed_lent_inner<'p, 'h, 'r, const FILTERED: bool, A: Again>(
    affinity: &Affinity,
    pool: &PoolAffinity,
    spec: &AppliedSpec,
    workers: &[Arc<dyn Worker>],
    ids: &[WorkerId],
    facts: &mut RequestFacts<'_>,
    places: Option<&[u32]>,
    column_filter: Option<&ColumnFilter<'_>>,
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
        return if facts.affinity.is_empty() {
            decide(facts, false)
        } else {
            with_noted_column(None, || decide(facts, false))
        };
    }
    if !facts.affinity.is_empty() || facts.named.is_some() {
        let mut decision = with_noted_column(None, || decide(facts, false));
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
            table.decide_inner::<FILTERED, A>(
                workers,
                facts,
                places,
                column_filter,
                buffers,
                keys,
                sends,
                hashed,
                kept,
                now,
                decide,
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

type SliceId<T> = (*const T, usize);

#[derive(Clone, Copy, PartialEq, Eq)]
struct NotedKey {
    rows: SliceId<AffinityFacts>,
    places: Option<SliceId<u32>>,
    hard_places: Option<SliceId<u32>>,
    hard_engines: Option<SliceId<u32>>,
    fixed: Option<SliceId<Candidate>>,
}

#[derive(Clone, Copy)]
struct NotedColumn {
    key: NotedKey,
    blocks: u32,
}

fn slice_id<T>(slice: &[T]) -> SliceId<T> {
    (slice.as_ptr(), slice.len())
}

fn noted_key(
    rows: &[AffinityFacts],
    places: Option<&[u32]>,
    excluded: Option<HardExclude<'_>>,
) -> NotedKey {
    NotedKey {
        rows: slice_id(rows),
        places: places.map(slice_id),
        hard_places: excluded.map(|(hard, _)| slice_id(hard.places)),
        hard_engines: excluded.map(|(hard, _)| slice_id(hard.engines)),
        fixed: excluded.map(|(_, fixed)| slice_id(fixed)),
    }
}

thread_local! {
    static COLUMN_SET: Cell<bool> = const { Cell::new(false) };
    static COLUMN_DEEPEST: Cell<Option<NotedColumn>> = const { Cell::new(None) };
}

#[cold]
#[inline(never)]
fn swap_noted_cold(next: Option<NotedColumn>) -> (Option<NotedColumn>, bool) {
    let was_set = COLUMN_SET.with(|flag| flag.replace(next.is_some()));
    let prev = COLUMN_DEEPEST.with(|cell| cell.replace(next));
    (prev, was_set)
}

#[cold]
#[inline(never)]
fn restore_noted_cold(prev: Option<NotedColumn>, was_set: bool) {
    COLUMN_DEEPEST.with(|cell| cell.set(prev));
    COLUMN_SET.with(|flag| flag.set(was_set));
}

fn with_noted_column<R>(next: Option<NotedColumn>, f: impl FnOnce() -> R) -> R {
    struct Guard(Option<(Option<NotedColumn>, bool)>);
    impl Drop for Guard {
        fn drop(&mut self) {
            if let Some((prev, was_set)) = self.0 {
                restore_noted_cold(prev, was_set);
            }
        }
    }
    let saved = (next.is_some() || COLUMN_SET.with(Cell::get)).then(|| swap_noted_cold(next));
    let _guard = Guard(saved);
    f()
}

pub(super) fn deepest(
    feed: Feed<'_>,
    places: Option<&[u32]>,
    excluded: Option<HardExclude<'_>>,
    request_blocks: u32,
) -> Overlap {
    let depth = |entry: &AffinityFacts| entry.overlap_blocks.max(entry.predicted_blocks);
    let admitted_hard = |place: u32| {
        excluded.is_none_or(|(hard, fixed)| {
            fixed
                .get(place as usize)
                .is_some_and(|row| hard.admits(place, row.engine))
        })
    };
    let entry = match feed {
        Feed::Named(named) => {
            let mut held = named
                .holders
                .iter()
                .filter(|holder| among(places, holder.row) && admitted_hard(holder.row));
            if let Some(tree) = named.tree {
                return match held.next() {
                    Some(_) => Overlap::in_tree(tree.matched, tree.of, false),
                    None => Overlap::NONE,
                };
            }
            held.map(|holder| holder.facts()).max_by_key(depth)
        }
        Feed::Column(column) => {
            if !column.is_empty() && COLUMN_SET.with(Cell::get) {
                let want = noted_key(column, places, excluded);
                let noted = COLUMN_DEEPEST.with(|cell| {
                    cell.get()
                        .and_then(|entry| (entry.key == want).then_some(entry.blocks))
                });
                if let Some(blocks) = noted {
                    return Overlap::of(blocks, true, request_blocks, false);
                }
            }
            let mut best: Option<(u32, AffinityFacts)> = None;
            let mut consider = |place: u32, entry: AffinityFacts| {
                let blocks = depth(&entry);
                if blocks > best.map_or(0, |(d, _)| d) && admitted_hard(place) {
                    best = Some((blocks, entry));
                }
            };
            match places {
                Some(places) => {
                    for &place in places {
                        if let Some(&entry) = column.get(place as usize) {
                            consider(place, entry);
                        }
                    }
                }
                None => {
                    for (at, &entry) in column.iter().enumerate() {
                        consider(at as u32, entry);
                    }
                }
            }
            best.map(|(_, entry)| entry)
        }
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
                .is_some_and(|sent| read.committed(sent, id))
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
    #[inline(always)]
    fn decide_inner<'p, 'h, 'r, const FILTERED: bool, A: Again>(
        &self,
        workers: &[Arc<dyn Worker>],
        facts: &mut RequestFacts<'_>,
        places: Option<&[u32]>,
        column_filter: Option<&ColumnFilter<'_>>,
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
                    return if let (true, Some(filter)) = (FILTERED, column_filter) {
                        self.decide_by_column_in_tree_filtered(
                            tree, workers, facts, places, filter, buffers, sends_to, decide,
                        )
                    } else {
                        self.decide_by_column_in_tree(
                            tree, workers, facts, buffers, sends_to, decide,
                        )
                    };
                }
            }
            let whole = hashed().map(|hashes| hashes.over(facts));
            let facts = whole.as_ref().unwrap_or(facts);
            let decide = |facts: &mut RequestFacts<'_>| decide(facts, false);
            return if let (true, Some(filter)) = (FILTERED, column_filter) {
                self.decide_by_column_filtered(facts, places, filter, buffers, sends_to, decide)
            } else {
                self.decide_by_column(facts, buffers, sends_to, decide)
            };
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
                let held = buffers.deepest[..read.committed as usize].contains(&target.id);
                write_picked(record, buffers, &read, held, target.id, ());
            }
            Speaks::Timed => {
                let held = buffers.deepest[..read.committed as usize].contains(&target.id);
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
            cut: buffers.depth.cut,
        }
    }

    fn named_with<'b>(&self, buffers: &'b Buffers, tree: Option<TreeMatch>) -> AffinityRows<'b> {
        AffinityRows {
            tree,
            cut: false,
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
        self.decide_by_column_inner::<false>(facts, None, None, buffers, sends_to, decide)
    }

    #[cold]
    #[inline(never)]
    fn decide_by_column_filtered(
        &self,
        facts: &RequestFacts<'_>,
        places: Option<&[u32]>,
        filter: &ColumnFilter<'_>,
        buffers: &mut Buffers,
        sends_to: impl Fn(&Target) -> bool,
        decide: impl FnOnce(&mut RequestFacts<'_>) -> Decision,
    ) -> Decision {
        self.decide_by_column_inner::<true>(facts, places, Some(filter), buffers, sends_to, decide)
    }

    #[inline(always)]
    fn decide_by_column_inner<const FILTERED: bool>(
        &self,
        facts: &RequestFacts<'_>,
        places: Option<&[u32]>,
        column_filter: Option<&ColumnFilter<'_>>,
        buffers: &mut Buffers,
        sends_to: impl Fn(&Target) -> bool,
        decide: impl FnOnce(&mut RequestFacts<'_>) -> Decision,
    ) -> Decision {
        let mut column = mem::take(&mut buffers.column);
        let n = self.column.len();
        let read = if let (true, Some(filter)) = (FILTERED, column_filter) {
            self.fill_direct(facts, filter, buffers, &mut column, n)
        } else {
            self.fill(facts, None, (false, Eligible::All), buffers, &mut column, n)
        };
        let rows = column.rows();
        let mut decision = if let (true, Some(filter)) = (FILTERED, column_filter) {
            let entry = NotedColumn {
                key: noted_key(rows, places, filter.excluded),
                blocks: column.deepest(),
            };
            with_noted_column(Some(entry), || {
                decide(&mut RequestFacts {
                    affinity: rows,
                    ..*facts
                })
            })
        } else {
            decide(&mut RequestFacts {
                affinity: rows,
                ..*facts
            })
        };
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
            buffers.deepest[..read.read.committed as usize].contains(&target.id)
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
        decide: impl FnMut(&mut RequestFacts<'_>) -> Decision,
    ) -> Decision {
        self.decide_by_column_in_tree_inner::<false>(
            (sent, key),
            workers,
            facts,
            None,
            None,
            buffers,
            sends_to,
            decide,
        )
    }

    #[cold]
    #[inline(never)]
    #[expect(
        clippy::too_many_arguments,
        reason = "tree walk, workers, facts, column eligibility filter, buffers, send check, and decision callback"
    )]
    fn decide_by_column_in_tree_filtered(
        &self,
        (sent, key): (&TokenTree, &TokenKey<'_>),
        workers: &[Arc<dyn Worker>],
        facts: &RequestFacts<'_>,
        places: Option<&[u32]>,
        filter: &ColumnFilter<'_>,
        buffers: &mut Buffers,
        sends_to: impl Fn(&Target) -> bool,
        decide: impl FnMut(&mut RequestFacts<'_>) -> Decision,
    ) -> Decision {
        self.decide_by_column_in_tree_inner::<true>(
            (sent, key),
            workers,
            facts,
            places,
            Some(filter),
            buffers,
            sends_to,
            decide,
        )
    }

    #[inline(always)]
    #[expect(
        clippy::too_many_arguments,
        reason = "shared monomorphized tree column walk separating unfiltered from filtered tracking"
    )]
    fn decide_by_column_in_tree_inner<const FILTERED: bool>(
        &self,
        (sent, key): (&TokenTree, &TokenKey<'_>),
        workers: &[Arc<dyn Worker>],
        facts: &RequestFacts<'_>,
        places: Option<&[u32]>,
        column_filter: Option<&ColumnFilter<'_>>,
        buffers: &mut Buffers,
        sends_to: impl Fn(&Target) -> bool,
        mut decide: impl FnMut(&mut RequestFacts<'_>) -> Decision,
    ) -> Decision {
        let mut column = mem::take(&mut buffers.column);
        let mut over = |column: &Column| {
            let rows = column.rows();
            let mut decision = if let (true, Some(filter)) = (FILTERED, column_filter) {
                let entry = NotedColumn {
                    key: noted_key(rows, places, filter.excluded),
                    blocks: column.deepest(),
                };
                with_noted_column(Some(entry), || {
                    decide(&mut RequestFacts {
                        affinity: rows,
                        ..*facts
                    })
                })
            } else {
                decide(&mut RequestFacts {
                    affinity: rows,
                    ..*facts
                })
            };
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
            if let (true, Some(filter)) = (FILTERED, column_filter) {
                self.fill_sent_direct(
                    &found.matched_tenants,
                    blocks,
                    workers,
                    filter,
                    facts,
                    &mut column,
                );
            } else {
                self.fill_sent(&found.matched_tenants, blocks, w, facts, &mut column);
            }
            let decision = decided.insert(over(&column));
            sent_address(workers, decision, &sends_to)
        });
        let decision = decided.unwrap_or_else(|| {
            if let (true, Some(filter)) = (FILTERED, column_filter) {
                self.fill_sent_direct(&[], 0, workers, filter, facts, &mut column);
            } else {
                self.fill_sent(&[], 0, w, facts, &mut column);
            }
            over(&column)
        });
        buffers.column = column;
        decision
    }
}

#[cfg(test)]
#[path = "../../../tests/unit/engine/in_process/overlap/tests.rs"]
mod tests;
