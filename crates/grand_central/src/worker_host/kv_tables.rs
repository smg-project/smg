//! Lock order is holder, table, lane; production drops the table lock before locking a lane, and no
//! path reverses that order.

#[cfg(feature = "controller")]
use std::sync::atomic::AtomicUsize;
use std::{
    array,
    collections::HashMap,
    hash::BuildHasher,
    sync::{
        atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering},
        Arc, Weak,
    },
};

use arc_swap::ArcSwap;
pub(super) use kv_index::{ApplyError, ChainBlockMap, SequenceHash, StoredBlock, WorkerGroups};
use kv_index::{ChainIndex, GroupViews};
use parking_lot::{Mutex, MutexGuard};
use rustc_hash::{FxBuildHasher, FxHashMap};
use smg_worker::kv_events::port::{BatchFacts, BatchOutcome, KvCursor, ResyncReason, ResyncWatch};
use tokio::sync::watch;

use super::kv_cursor::{BatchAdmission, RankCursor};
use crate::{engine::view::WorkerId, store::workers::WorkerRow};

#[cfg(test)]
#[path = "../../tests/unit/worker_host/kv_tables/tests.rs"]
mod tests;

/// Workers one model's index holds at once (the chain index's ceiling); a row stated past it holds
/// no lane until a later statement of it finds a place.
pub const INDEX_WORKERS: usize = 1_024;

trait Blocks {
    fn cleared(&mut self);
}

struct Held {
    index: Arc<Index>,
    worker: u32,
    map: ChainBlockMap,
    emptied: u64,
}

impl Blocks for Held {
    fn cleared(&mut self) {
        self.index.chain.apply_cleared(self.worker, &mut self.map);
        if let Some(view) = self.index.groups.get(self.worker) {
            view.clear();
        }
        self.emptied = emptying();
    }
}

/// Process-wide and only rising, so no two values read alike; readers test inequality only.
static EMPTYINGS: AtomicU64 = AtomicU64::new(0);

fn emptying() -> u64 {
    EMPTYINGS.fetch_add(1, Ordering::Relaxed) + 1
}

/// A body that takes the map puts it back before it returns, since the tables empty a rank by it.
pub struct LaneWriter<'a> {
    held: &'a mut Held,
}

impl LaneWriter<'_> {
    /// The row's id in its model's index.
    pub fn worker(&self) -> u32 {
        self.held.worker
    }

    /// Moves each time the tables empty the rank and never repeats under a row; a body keeping
    /// state beside the map resets it when the next batch reads another value.
    pub fn emptied(&self) -> u64 {
        self.held.emptied
    }

    pub(crate) fn map(&mut self) -> &mut ChainBlockMap {
        &mut self.held.map
    }

    pub(crate) fn stored(
        &self,
        blocks: &[StoredBlock],
        parent: Option<SequenceHash>,
        map: &mut ChainBlockMap,
    ) -> Result<(), ApplyError> {
        self.held
            .index
            .chain
            .apply_stored(self.held.worker, blocks, parent, map)
    }

    pub(crate) fn removed(&self, hashes: &[SequenceHash], map: &mut ChainBlockMap) {
        self.held
            .index
            .chain
            .apply_removed(self.held.worker, hashes, map);
    }

    pub(crate) fn cleared(&self, map: &mut ChainBlockMap) {
        self.held.index.chain.apply_cleared(self.held.worker, map);
    }

    /// The row's view of its cache groups other than main attention, in the model's group views,
    /// created at the first call.
    pub fn groups(&self) -> Arc<WorkerGroups> {
        self.held.index.groups.get_or_create(self.held.worker)
    }
}

struct Lent<'a> {
    lane: &'a mut Lane,
    whole: bool,
}

impl Lent<'_> {
    fn lend(mut self, body: &mut dyn FnMut(&mut LaneWriter<'_>)) {
        if let Some(held) = &mut self.lane.held {
            body(&mut LaneWriter { held });
        }
        self.whole = true;
    }
}

impl Drop for Lent<'_> {
    fn drop(&mut self) {
        if !self.whole {
            self.lane.start_over();
        }
    }
}

#[derive(Clone, Copy)]
pub(super) struct AdmitFacts {
    pub(super) batch: BatchFacts,
    pub(super) clears_cache: bool,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct AdmitNote {
    pub(super) resync: Option<ResyncReason>,
    pub(super) unrecovered: Option<(u64, bool)>,
    pub(super) missed: u64,
}

#[cfg(test)]
fn admitted<B: Blocks>(
    cursor: &mut RankCursor,
    blocks: &mut B,
    facts: BatchFacts,
) -> Result<AdmitNote, BatchOutcome> {
    admitted_with(cursor, blocks, facts, facts.clears)
}

fn admitted_with<B: Blocks>(
    cursor: &mut RankCursor,
    blocks: &mut B,
    facts: BatchFacts,
    clears_cache: bool,
) -> Result<AdmitNote, BatchOutcome> {
    if let Some(chunk) = facts.snapshot {
        cursor.resync_to(
            facts.sequence,
            chunk.unknown_before,
            facts.publisher_incarnation,
        );
        return Ok(AdmitNote::default());
    }
    let pending = cursor.pending_gap();
    match cursor.admit_clear(
        facts.sequence,
        facts.clears,
        clears_cache,
        facts.publisher_incarnation,
    ) {
        BatchAdmission::Stale => Err(BatchOutcome::Skipped),
        BatchAdmission::Replay { expected } => Err(BatchOutcome::Gap {
            expected,
            received: facts.sequence,
        }),
        BatchAdmission::Restart => {
            blocks.cleared();
            Ok(AdmitNote {
                resync: Some(ResyncReason::PublisherRestart),
                unrecovered: None,
                missed: pending,
            })
        }
        BatchAdmission::Unrecovered { missed, cleared } => {
            if cleared {
                blocks.cleared();
            }
            Ok(AdmitNote {
                resync: cleared.then_some(ResyncReason::GapCleared),
                unrecovered: Some((missed, cleared)),
                missed: 0,
            })
        }
        BatchAdmission::Apply => Ok(AdmitNote::default()),
    }
}

/// `forget()` sets `retired` under the table lock and ahead of the lane lock, so a later admission
/// is refused; one already in its body runs on and `forget` removes what it stored.
struct LaneSlot {
    retired: AtomicBool,
    lane: Mutex<Lane>,
}

impl LaneSlot {
    fn new(lane: Lane) -> Self {
        Self {
            retired: AtomicBool::new(false),
            lane: Mutex::new(lane),
        }
    }

    #[inline]
    fn retire(&self) {
        self.retired.store(true, Ordering::Release);
    }

    #[inline]
    fn is_retired(&self) -> bool {
        self.retired.load(Ordering::Acquire)
    }

    #[inline]
    fn lock(&self) -> MutexGuard<'_, Lane> {
        self.lane.lock()
    }
}

pub(super) struct CachedLane {
    rank: u16,
    lane: Arc<LaneSlot>,
}

struct Lane {
    cursor: RankCursor,
    degraded: Arc<AtomicBool>,
    heard: bool,
    held: Option<Held>,
}

impl Lane {
    fn mark_degraded(&mut self) {
        self.cursor.mark_degraded();
        self.degraded.store(true, Ordering::Relaxed);
    }

    fn start_over(&mut self) {
        self.cursor.reset();
        self.degraded.store(false, Ordering::Relaxed);
        self.heard = false;
        if let Some(held) = &mut self.held {
            held.cleared();
        }
    }
}

struct Entry {
    rank: u16,
    model: Box<str>,
    #[cfg(feature = "controller")]
    index: Arc<Index>,
    #[cfg(feature = "controller")]
    worker: u32,
    #[cfg(feature = "controller")]
    degraded: Arc<AtomicBool>,
    lane: Arc<LaneSlot>,
}

struct Index {
    chain: ChainIndex,
    groups: GroupViews,
}

impl Index {
    fn new() -> Self {
        Self {
            chain: ChainIndex::with_max_workers(INDEX_WORKERS),
            groups: GroupViews::new(),
        }
    }

    fn take(&self, id: u32) {
        // The row does not find the view of the row before it, whatever path that row left by.
        self.groups.remove(id);
    }
}

/// A reader that maps ids to rows reads [`Self::ids_reused`] before the ids and again after a
/// lookup; once it moved, a mapped id may be another row's.
#[cfg(feature = "controller")]
pub(super) struct LentIndex {
    tables: Arc<KvTables>,
    index: Arc<Index>,
}

#[cfg(feature = "controller")]
impl LentIndex {
    pub(super) fn is_empty(&self) -> bool {
        self.index.chain.is_empty()
    }

    pub(super) fn number_of(&self, row: WorkerId) -> Option<u32> {
        let table = self.tables.table.lock();
        let entry = table.lanes.get(&row)?;
        Arc::ptr_eq(&entry.index, &self.index).then_some(entry.worker)
    }

    pub(super) fn ids_reused(&self) -> u64 {
        self.index.chain.ids_reused()
    }

    pub(super) fn blocks(&self, id: u32) -> usize {
        self.index.chain.worker_block_count(id)
    }

    pub(super) fn chain(&self) -> (&ChainIndex, &GroupViews) {
        (&self.index.chain, &self.index.groups)
    }
}

struct ModelIndex {
    index: Arc<Index>,
    lanes: usize,
}

const BLOCK_SIZE_SHARDS: usize = 256;

type BlockSizeShard = FxHashMap<Arc<str>, (u32, u64)>;

struct BlockSizeView(Box<[ArcSwap<BlockSizeShard>; BLOCK_SIZE_SHARDS]>);

impl Default for BlockSizeView {
    fn default() -> Self {
        let empty = Arc::new(FxHashMap::default());
        Self(Box::new(array::from_fn(|_| {
            ArcSwap::new(Arc::clone(&empty))
        })))
    }
}

fn block_size_shard(model: &str) -> usize {
    let bytes = FxBuildHasher.hash_one(model).to_le_bytes();
    usize::from(bytes[0] ^ bytes[4])
}

#[derive(Default)]
struct Table {
    lanes: FxHashMap<WorkerId, Entry>,
    indexes: FxHashMap<Box<str>, ModelIndex>,
    block_sizes: HashMap<String, u32>,
    block_size_rev: u64,
}

const REASONS: usize = 6;

const fn slot(reason: ResyncReason) -> usize {
    match reason {
        ResyncReason::OutOfRange => 0,
        ResyncReason::DataLoss => 1,
        ResyncReason::SnapshotAbandoned => 2,
        ResyncReason::PublisherRestart => 3,
        ResyncReason::GapCleared => 4,
        ResyncReason::Snapshot => 5,
    }
}

fn name_of(id: WorkerId) -> String {
    format!("{:016x}", id.0)
}

pub(crate) fn indexed_under(row: &WorkerRow) -> Option<&String> {
    let facts = &row.facts;
    facts.models.first().filter(|_| facts.signals.events)
}

/// Bit 0 of `seen_low`: the connection served a snapshot. Bits 1..64: the upper ranks below 64 it
/// has seen.
pub(super) const SNAPSHOT_BIT: u64 = 1;

enum SeenPlan {
    None,
    Resync,
    Degrade,
}

pub(super) struct StreamResync {
    tx: watch::Sender<u64>,
    applied: u64,
    generation: u64,
    seen_low: Arc<AtomicU64>,
    seen_high: rustc_hash::FxHashSet<u16>,
    degraded: rustc_hash::FxHashSet<u16>,
}

impl StreamResync {
    fn watch(&self, resynced: bool) -> ResyncWatch {
        ResyncWatch {
            changes: self.tx.subscribe(),
            applied: self.applied,
            resynced,
        }
    }

    fn forget(&mut self, keep: u64) {
        self.seen_low.fetch_and(keep, Ordering::Release);
        self.seen_high.clear();
    }

    /// Plans a late registration of `rank`: reconnects a connection that served a snapshot, or
    /// records `rank` as partial on one that served none.
    fn plan_seen(&mut self, rank: u16) -> SeenPlan {
        let low = self.seen_low.load(Ordering::Acquire);
        let snap = low & SNAPSHOT_BIT != 0;
        let seen = match (rank < 64, snap) {
            (true, true) => {
                let bit = 1u64 << rank;
                self.seen_low.fetch_and(!bit, Ordering::AcqRel) & bit != 0
            }
            (true, false) => low & (1u64 << rank) != 0,
            (false, true) => self.seen_high.remove(&rank),
            (false, false) => self.seen_high.contains(&rank),
        };
        if !seen {
            return SeenPlan::None;
        }
        if snap {
            self.degraded.remove(&rank);
            SeenPlan::Resync
        } else {
            self.degraded.insert(rank);
            SeenPlan::Degrade
        }
    }
}

pub(super) type PendingResyncs = Vec<watch::Sender<u64>>;

pub(super) fn notify_resyncs(pending: PendingResyncs) {
    for tx in pending {
        tx.send_modify(|rev| *rev = rev.wrapping_add(1));
    }
}

/// Leaf-locked per-stream resync watches for late upper-rank registrations.
#[derive(Default)]
pub(super) struct ResyncBook {
    next_gen: AtomicU64,
    pub(super) streams: Mutex<FxHashMap<WorkerId, StreamResync>>,
}

impl ResyncBook {
    pub(super) fn open(&self, id: WorkerId) -> (u64, Arc<AtomicU64>) {
        let generation = self.next_gen.fetch_add(1, Ordering::Relaxed) + 1;
        let seen_low = Arc::new(AtomicU64::new(0));
        let mut streams = self.streams.lock();
        streams.insert(
            id,
            StreamResync {
                tx: watch::channel(0).0,
                applied: 0,
                generation,
                seen_low: Arc::clone(&seen_low),
                seen_high: rustc_hash::FxHashSet::default(),
                degraded: rustc_hash::FxHashSet::default(),
            },
        );
        (generation, seen_low)
    }

    pub(super) fn record_seen_rank(&self, id: WorkerId, generation: u64, rank: u16) -> bool {
        let mut streams = self.streams.lock();
        let Some(e) = streams.get_mut(&id).filter(|e| e.generation == generation) else {
            return false;
        };
        if rank < 64 {
            let bit = 1u64 << rank;
            (e.seen_low.fetch_or(bit, Ordering::AcqRel) & bit) == 0
        } else {
            e.seen_high.insert(rank)
        }
    }

    /// Forgets the ranks the stream has seen; a `keep` of 0 forgets its snapshot too.
    pub(super) fn clear_seen(&self, id: WorkerId, generation: u64, keep: u64) -> bool {
        let mut streams = self.streams.lock();
        let Some(e) = streams.get_mut(&id).filter(|e| e.generation == generation) else {
            return false;
        };
        e.forget(keep);
        true
    }

    pub(super) fn is_degraded(&self, id: WorkerId, generation: u64, rank: u16) -> bool {
        self.streams
            .lock()
            .get(&id)
            .filter(|e| e.generation == generation)
            .is_some_and(|e| e.degraded.contains(&rank))
    }

    pub(super) fn clear_degraded(&self, id: WorkerId, generation: u64, rank: Option<u16>) {
        if let Some(e) = self
            .streams
            .lock()
            .get_mut(&id)
            .filter(|e| e.generation == generation)
        {
            match rank {
                Some(rank) => {
                    e.degraded.remove(&rank);
                }
                None => e.degraded.clear(),
            }
        }
    }

    pub(super) fn take(
        &self,
        id: WorkerId,
        expected_gen: Option<u64>,
        clear: impl FnOnce(),
    ) -> Option<(ResyncWatch, bool)> {
        let (target, generation) = {
            let mut streams = self.streams.lock();
            let e = streams
                .get_mut(&id)
                .filter(|e| expected_gen.is_none_or(|generation| e.generation == generation))?;
            let req = *e.tx.borrow();
            if req == e.applied {
                return Some((e.watch(false), false));
            }
            e.forget(SNAPSHOT_BIT);
            e.degraded.clear();
            (req, e.generation)
        };
        clear();
        let mut streams = self.streams.lock();
        let e = streams
            .get_mut(&id)
            .filter(|e| e.generation == generation)?;
        let fresh = e.applied != target;
        e.applied = target;
        Some((e.watch(true), fresh))
    }
}

/// The worker host's KV tables: the lanes, the indexes they write and the block sizes of record.
#[derive(Default)]
pub struct KvTables {
    table: Mutex<Table>,
    resyncs: [AtomicU64; REASONS],
    pub(super) resync_books: Mutex<Vec<Weak<ResyncBook>>>,
    /// Bumped inside `table` lock on every `block_sizes` change so [`super::kv::KvAdapter`] skips
    /// `learn()` and [`Self::block_sizes`] reads `(epoch, sizes)` atomically.
    block_sizes_epoch: AtomicU32,
    #[cfg(feature = "controller")]
    block_sizes_count: AtomicUsize,
    /// Sharded lock-free mirror of `table.block_sizes` (`model -> (size, rev)`), published eagerly
    /// under `table` ahead of `block_sizes_epoch` so reads never lock or copy.
    sizes_view: BlockSizeView,
}

impl KvTables {
    /// Called under the holder's lock; returns the row's index id when this call interned it, which
    /// a replica must repeat to hold the same ids.
    pub(super) fn member(&self, row: &WorkerRow) -> Option<u32> {
        let facts = &row.facts;
        let model = indexed_under(row);
        let stands = self.table.lock().lanes.get(&row.id).map(|entry| {
            entry.rank == facts.dp_rank && model.is_some_and(|model| **model == *entry.model)
        });
        match stands {
            Some(true) => return None,
            Some(false) => self.forget(row.id),
            None => {}
        }
        let model = model?;
        let mut table = self.table.lock();
        let held = table
            .indexes
            .entry(model.as_str().into())
            .or_insert_with(|| ModelIndex {
                index: Arc::new(Index::new()),
                lanes: 0,
            });
        // An index at its ceiling: the row holds no lane until one of its
        // own later statements finds a place.
        let worker = held.index.chain.intern_worker(&name_of(row.id)).ok()?;
        held.index.take(worker);
        held.lanes += 1;
        let index = Arc::clone(&held.index);
        #[cfg(feature = "controller")]
        let lent = Arc::clone(&index);
        let degraded = Arc::new(AtomicBool::new(false));
        #[cfg(feature = "controller")]
        let entry_degraded = Arc::clone(&degraded);
        let lane = Lane {
            cursor: RankCursor::default(),
            degraded,
            heard: false,
            held: Some(Held {
                index,
                worker,
                map: ChainBlockMap::new(),
                emptied: emptying(),
            }),
        };
        table.lanes.insert(
            row.id,
            Entry {
                rank: facts.dp_rank,
                model: model.as_str().into(),
                #[cfg(feature = "controller")]
                index: lent,
                #[cfg(feature = "controller")]
                worker,
                #[cfg(feature = "controller")]
                degraded: entry_degraded,
                lane: Arc::new(LaneSlot::new(lane)),
            },
        );
        Some(worker)
    }

    /// Called under the holder's lock, which keeps every other statement of a row out between the
    /// steps; the blocks go out under the lane's lock, not the table's.
    pub(super) fn forget(&self, id: WorkerId) {
        let Some(entry) = ({
            let mut table = self.table.lock();
            let entry = table.lanes.remove(&id);
            if let Some(ref entry) = entry {
                entry.lane.retire();
            }
            entry
        }) else {
            return;
        };
        if let Some(Held {
            index, worker, map, ..
        }) = entry.lane.lock().held.take()
        {
            index.chain.remove_worker(worker, map);
            // The index hands the id to a later row: the view goes too.
            index.groups.remove(worker);
        }
        let mut table = self.table.lock();
        let last = table.indexes.get_mut(&entry.model).is_some_and(|model| {
            model.lanes -= 1;
            model.lanes == 0
        });
        if last {
            table.indexes.remove(&entry.model);
        }
    }

    fn lane(&self, id: WorkerId, rank: Option<u16>) -> Option<Arc<LaneSlot>> {
        let table = self.table.lock();
        let entry = table.lanes.get(&id)?;
        rank.is_none_or(|rank| rank == entry.rank)
            .then(|| Arc::clone(&entry.lane))
    }

    pub(super) fn has_lane(&self, id: WorkerId, rank: u16) -> bool {
        self.lane(id, Some(rank)).is_some()
    }

    pub(super) fn rank_of(&self, id: WorkerId) -> Option<u16> {
        self.table.lock().lanes.get(&id).map(|entry| entry.rank)
    }

    pub(super) fn incarnation(&self, id: WorkerId) -> u64 {
        self.lane(id, None)
            .map_or(0, |lane| lane.lock().cursor.view().publisher_incarnation)
    }

    pub(super) fn mark_degraded(&self, id: WorkerId, rank: u16) {
        if let Some(lane) = self.lane(id, Some(rank)) {
            let mut lane = lane.lock();
            if !lane.heard {
                lane.mark_degraded();
            }
        }
    }

    /// `degraded` is read under the lane's lock: a mark it misses waits there and lands after.
    pub(super) fn take_lane(&self, id: WorkerId, degraded: impl FnOnce() -> bool) {
        if let Some(lane) = self.lane(id, None) {
            let mut lane = lane.lock();
            lane.start_over();
            if degraded() {
                lane.mark_degraded();
            }
        }
    }

    pub(super) fn attach_resync(&self, book: &Arc<ResyncBook>) {
        let mut books = self.resync_books.lock();
        books.retain(|weak| weak.strong_count() > 0);
        books.push(Arc::downgrade(book));
    }

    fn live_books(&self) -> Vec<Arc<ResyncBook>> {
        let mut live = Vec::new();
        self.resync_books
            .lock()
            .retain(|w| w.upgrade().map(|b| live.push(b)).is_some());
        live
    }

    pub(super) fn degraded_streams(&self, rank: u16) -> Vec<WorkerId> {
        let mut ids = Vec::new();
        for book in self.live_books() {
            let streams = book.streams.lock();
            for (&id, entry) in &*streams {
                if entry.degraded.contains(&rank) {
                    ids.push(id);
                }
            }
        }
        ids
    }

    /// Plans a late registration of `rank`: reconnects streams whose connection served a snapshot,
    /// and marks the lane degraded when a stream that served none already saw `rank`.
    pub(super) fn plan_rank(&self, ids: &[WorkerId], row: WorkerId, rank: u16) -> PendingResyncs {
        if ids.is_empty() || rank == 0 {
            return Vec::new();
        }
        let mut pending = Vec::new();
        let mut degrade = false;
        for book in self.live_books() {
            let mut streams = book.streams.lock();
            for id in ids {
                if let Some(e) = streams.get_mut(id) {
                    match e.plan_seen(rank) {
                        SeenPlan::Resync => pending.push(e.tx.clone()),
                        SeenPlan::Degrade => degrade = true,
                        SeenPlan::None => {}
                    }
                }
            }
        }
        if degrade {
            self.mark_degraded(row, rank);
        }
        pending
    }

    #[cfg(feature = "controller")]
    pub(super) fn lend(self: &Arc<Self>, model: &str) -> Option<LentIndex> {
        let table = self.table.lock();
        let index = Arc::clone(&table.indexes.get(model)?.index);
        Some(LentIndex {
            tables: Arc::clone(self),
            index,
        })
    }

    #[cfg(test)]
    pub(crate) fn admit_through(
        &self,
        id: WorkerId,
        rank: u16,
        facts: BatchFacts,
        body: &mut dyn FnMut(&mut LaneWriter<'_>),
    ) -> BatchOutcome {
        let facts = AdmitFacts {
            batch: facts,
            clears_cache: facts.clears,
        };
        self.admit_noted_cached(id, rank, &mut None, facts, body).0
    }

    #[cfg(test)]
    pub(super) fn admit_through_cached(
        &self,
        id: WorkerId,
        rank: u16,
        cached: &mut Option<CachedLane>,
        facts: BatchFacts,
        body: &mut dyn FnMut(&mut LaneWriter<'_>),
    ) -> BatchOutcome {
        let facts = AdmitFacts {
            batch: facts,
            clears_cache: facts.clears,
        };
        self.admit_noted_cached(id, rank, cached, facts, body).0
    }

    /// The body runs under the lane's lock and calls nothing of the tables for its own row.
    pub(super) fn admit_noted_cached(
        &self,
        id: WorkerId,
        rank: u16,
        cached: &mut Option<CachedLane>,
        facts: AdmitFacts,
        body: &mut dyn FnMut(&mut LaneWriter<'_>),
    ) -> (BatchOutcome, AdmitNote) {
        if let Some(entry) = cached.as_ref().filter(|entry| entry.rank == rank) {
            if !entry.lane.is_retired() {
                let mut lane = entry.lane.lock();
                if !entry.lane.is_retired() && lane.held.is_some() {
                    return self.admit_locked(&mut lane, facts, body);
                }
            }
            *cached = None;
        }
        let Some(lane_arc) = self.lane(id, Some(rank)) else {
            return (BatchOutcome::Skipped, AdmitNote::default());
        };
        let mut lane = lane_arc.lock();
        if lane_arc.is_retired() || lane.held.is_none() {
            return (BatchOutcome::Skipped, AdmitNote::default());
        }
        let result = self.admit_locked(&mut lane, facts, body);
        drop(lane);
        if !lane_arc.is_retired() {
            *cached = Some(CachedLane {
                rank,
                lane: lane_arc,
            });
        }
        result
    }

    fn admit_locked(
        &self,
        lane: &mut Lane,
        facts: AdmitFacts,
        body: &mut dyn FnMut(&mut LaneWriter<'_>),
    ) -> (BatchOutcome, AdmitNote) {
        let Lane {
            cursor,
            degraded,
            heard,
            held,
        } = lane;
        let Some(held) = held else {
            return (BatchOutcome::Skipped, AdmitNote::default());
        };
        *heard = true;
        let note = match admitted_with(cursor, held, facts.batch, facts.clears_cache) {
            Ok(note) => note,
            Err(outcome) => return (outcome, AdmitNote::default()),
        };
        degraded.store(cursor.view().degraded, Ordering::Relaxed);
        if let Some(reason) = note.resync {
            self.note(reason);
        }
        Lent { lane, whole: false }.lend(body);
        (BatchOutcome::Applied, note)
    }

    pub(super) fn reconnected(&self, id: WorkerId) {
        if let Some(lane) = self.lane(id, None) {
            lane.lock().cursor.reconnected();
        }
    }

    fn reset_lane(&self, id: WorkerId, rank: Option<u16>, clear_blocks: bool) -> u64 {
        let Some(lane) = self.lane(id, rank) else {
            return 0;
        };
        let mut lane = lane.lock();
        let pending = lane.cursor.pending_gap();
        if clear_blocks {
            lane.cursor.reset();
            if let Some(held) = &mut lane.held {
                held.cleared();
            }
        } else {
            lane.cursor.reset_sequence();
        }
        lane.degraded.store(false, Ordering::Relaxed);
        pending
    }

    /// A snapshot its stream did not finish is the one reason that keeps the blocks. A `rank` that
    /// is not the row's resets nothing; `None` asks no check.
    pub(super) fn resync(&self, id: WorkerId, rank: Option<u16>, reason: ResyncReason) -> u64 {
        let pending = self.reset_lane(id, rank, reason != ResyncReason::SnapshotAbandoned);
        self.note(reason);
        pending
    }

    /// Resets the cursor for a stream that starts over from zero. The blocks stay until its
    /// snapshot replaces them, as after a snapshot its stream did not finish.
    pub(super) fn resync_in_place(&self, id: WorkerId) -> u64 {
        self.reset_lane(id, None, false)
    }

    /// The cursor of the row `id` at `rank`, once the rank has been heard from; `None` for a row
    /// that holds no lane at that rank.
    pub fn cursor(&self, id: WorkerId, rank: u16) -> Option<KvCursor> {
        let lane = self.lane(id, Some(rank))?;
        let lane = lane.lock();
        lane.heard.then(|| lane.cursor.view())
    }

    pub(super) fn removed(&self, id: WorkerId) {
        if let Some(lane) = self.lane(id, None) {
            lane.lock().start_over();
        }
    }

    /// Block size in tokens: a registration's, only raised, until a stored block sets it to the
    /// engines' widest stored block; registrations then no longer move it. `None` where none was
    /// named. Reads lock-free from the eagerly published shard without taking `table`.
    pub fn block_size(&self, model: &str) -> Option<u32> {
        let shard = self.sizes_view.0[block_size_shard(model)].load();
        shard.get(model).map(|&(size, _)| size)
    }

    #[cfg(feature = "controller")]
    pub(crate) fn block_size_entry(&self, model: &str) -> Option<(Arc<str>, u32, u64)> {
        let shard = self.sizes_view.0[block_size_shard(model)].load();
        shard
            .get_key_value(model)
            .map(|(k, &(s, r))| (Arc::clone(k), s, r))
    }

    #[cfg(feature = "controller")]
    #[inline]
    pub(crate) fn has_block_sizes(&self) -> bool {
        self.block_sizes_count.load(Ordering::Acquire) != 0
    }

    /// Returns `(block_sizes_epoch, sizes)` under one `table` lock for `Welcome`, `HashingPush`
    /// and `unlike_block_sizes`; writers must bump `block_sizes_epoch` inside that lock.
    #[cfg(feature = "controller")]
    pub(crate) fn block_sizes(&self) -> (u32, Vec<(String, u32)>) {
        let table = self.table.lock();
        let sizes = table.block_sizes.iter();
        let sizes = sizes.map(|(model, size)| (model.clone(), *size)).collect();
        (self.block_sizes_epoch.load(Ordering::Acquire), sizes)
    }

    /// Monotonic counter bumped whenever `block_sizes` is updated or cleared.
    #[inline]
    pub(crate) fn block_sizes_epoch(&self) -> u32 {
        self.block_sizes_epoch.load(Ordering::Acquire)
    }

    fn publish_shard(&self, model: &str, entry: Option<(u32, u64)>, len: usize) {
        let shard = &self.sizes_view.0[block_size_shard(model)];
        let mut next = (**shard.load()).clone();
        match entry {
            Some(entry) => next.insert(Arc::from(model), entry),
            None => next.remove(model),
        };
        shard.store(Arc::new(next));
        #[cfg(feature = "controller")]
        self.block_sizes_count.store(len, Ordering::Release);
        let _ = len;
        self.block_sizes_epoch.fetch_add(1, Ordering::Release);
    }

    pub(super) fn set_block_size(&self, model: &str, size: u32) {
        let mut table = self.table.lock();
        let of_record = table.block_sizes.get(model).copied();
        if of_record.is_none_or(|of_record| size > of_record) {
            table.block_sizes.insert(model.to_string(), size);
            table.block_size_rev = table.block_size_rev.wrapping_add(1);
            let (rev, len) = (table.block_size_rev, table.block_sizes.len());
            self.publish_shard(model, Some((size, rev)), len);
        }
    }

    /// Drop the size of record so a returning model can set it anew.
    pub(super) fn forget_block_size(&self, model: &str) {
        let mut table = self.table.lock();
        if table.block_sizes.remove(model).is_some() {
            self.publish_shard(model, None, table.block_sizes.len());
        }
    }

    fn note(&self, reason: ResyncReason) {
        self.resyncs[slot(reason)].fetch_add(1, Ordering::Relaxed);
    }

    /// How many resyncs were recorded for `reason`.
    pub fn resyncs(&self, reason: ResyncReason) -> u64 {
        self.resyncs[slot(reason)].load(Ordering::Relaxed)
    }

    /// Blocks the index holds for the row of `id` at `rank`; `0` for a row that holds no lane
    /// there.
    pub fn indexed_blocks(&self, id: WorkerId, rank: u16) -> usize {
        let Some(lane) = self.lane(id, Some(rank)) else {
            return 0;
        };
        let lane = lane.lock();
        lane.held
            .as_ref()
            .map_or(0, |held| held.index.chain.worker_block_count(held.worker))
    }

    #[cfg(feature = "controller")]
    pub(crate) fn index_entries(&self) -> Vec<(Box<str>, usize)> {
        let indexes: Vec<(Box<str>, Arc<Index>)> = {
            let table = self.table.lock();
            table
                .indexes
                .iter()
                .map(|(model, entry)| (model.clone(), Arc::clone(&entry.index)))
                .collect()
        };
        indexes
            .into_iter()
            .map(|(model, index)| (model, index.chain.entry_count()))
            .collect()
    }

    #[cfg(feature = "controller")]
    pub(crate) fn lane_metrics(&self) -> FxHashMap<WorkerId, (usize, bool)> {
        let table = self.table.lock();
        table
            .lanes
            .iter()
            .map(|(&id, entry)| {
                let blocks = entry.index.chain.worker_block_count(entry.worker);
                let degraded = entry.degraded.load(Ordering::Relaxed);
                (id, (blocks, degraded))
            })
            .collect()
    }

    /// Never take a lane's lock under the table's lock.
    #[cfg(feature = "controller")]
    pub(crate) fn summary(&self, named: &[String]) -> KvSummary {
        let (ids, indexes) = self.lanes_of(named);
        self.summed(&ids, named, indexes)
    }

    #[cfg(feature = "controller")]
    fn lanes_of(&self, named: &[String]) -> (Vec<WorkerId>, u32) {
        let count = |indexes: usize| u32::try_from(indexes).unwrap_or(u32::MAX);
        let mut ids = Vec::new();
        let mut told = rustc_hash::FxHashSet::default();
        told.reserve(named.len());
        loop {
            let table = self.table.lock();
            let lanes = table.lanes.len();
            if lanes > ids.capacity() {
                // The room is made outside the hold, and the table read anew.
                drop(table);
                ids.reserve(lanes);
                continue;
            }
            if named.is_empty() {
                ids.extend(table.lanes.keys().copied());
                return (ids, count(table.indexes.len()));
            }
            let indexes = named.iter().filter_map(|model| table.indexes.get(&**model));
            told.extend(indexes.map(|model| Arc::as_ptr(&model.index)));
            let lanes = table.lanes.iter();
            let writes = lanes.filter(|(_, entry)| told.contains(&Arc::as_ptr(&entry.index)));
            ids.extend(writes.map(|(id, _)| *id));
            return (ids, count(told.len()));
        }
    }

    #[cfg(feature = "controller")]
    fn lane_under(
        &self,
        id: WorkerId,
        named: &rustc_hash::FxHashSet<&str>,
    ) -> Option<Arc<LaneSlot>> {
        let table = self.table.lock();
        let entry = table.lanes.get(&id)?;
        let told = named.is_empty() || named.contains(&*entry.model);
        told.then(|| Arc::clone(&entry.lane))
    }

    #[cfg(feature = "controller")]
    fn summed(&self, ids: &[WorkerId], named: &[String], indexes: u32) -> KvSummary {
        let mut summary = KvSummary {
            indexes,
            ..KvSummary::default()
        };
        let named: rustc_hash::FxHashSet<&str> = named.iter().map(String::as_str).collect();
        for id in ids {
            let Some(lane) = self.lane_under(*id, &named) else {
                continue;
            };
            let lane = lane.lock();
            let Some(held) = &lane.held else {
                continue;
            };
            let blocks = held.index.chain.worker_block_count(held.worker);
            summary.blocks = summary
                .blocks
                .saturating_add(u64::try_from(blocks).unwrap_or(u64::MAX));
            summary.lanes += 1;
            if lane.heard {
                let cursor = lane.cursor.view();
                if cursor.replay_pending || cursor.degraded {
                    summary.resyncing += 1;
                } else {
                    summary.live += 1;
                }
            }
        }
        summary
    }
}

#[cfg(feature = "controller")]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(crate) struct KvSummary {
    pub(crate) blocks: u64,
    pub(crate) lanes: u32,
    pub(crate) live: u32,
    pub(crate) resyncing: u32,
    pub(crate) indexes: u32,
}
