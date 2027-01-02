//! Lock order is holder, table, lane; production drops the table lock before locking a lane, and no
//! path reverses that order.

#[cfg(feature = "controller")]
use std::sync::atomic::AtomicUsize;
use std::{
    array,
    collections::HashMap,
    hash::BuildHasher,
    mem,
    sync::{
        atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering},
        Arc,
    },
};

use arc_swap::ArcSwap;
pub(super) use kv_index::{ApplyError, ChainBlockMap, SequenceHash, StoredBlock, WorkerGroups};
use kv_index::{ChainIndex, GroupViews};
use parking_lot::{Mutex, MutexGuard};
use rustc_hash::{FxBuildHasher, FxHashMap};
use smg_worker::{
    kv_events::port::{BatchFacts, BatchOutcome, KvCursor, ResyncReason},
    labels::infers_mamba_state_labels,
};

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
    infer_state: bool,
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

    pub(crate) fn infer_state(&self) -> bool {
        self.held.infer_state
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
    pub(super) overflowed: bool,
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
                missed: pending,
                ..AdmitNote::default()
            })
        }
        BatchAdmission::Unrecovered { missed, cleared } => {
            if cleared {
                blocks.cleared();
            }
            Ok(AdmitNote {
                resync: cleared.then_some(ResyncReason::GapCleared),
                unrecovered: Some((missed, cleared)),
                ..AdmitNote::default()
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

/// Kept until the row leaves, then by the row that replaces it at its URL, so the count never
/// falls; `stands` while the row is refused.
#[derive(Default)]
pub(super) struct Overflowed {
    rank: u16,
    model: Box<str>,
    stands: bool,
    #[cfg(feature = "controller")]
    count: u64,
}

/// A row its model's index had no place for; `first` unless the row already stood refused at the
/// same rank and model.
pub(super) struct Refusal {
    first: bool,
}

impl Refusal {
    /// Called once the holder's lock is let go: a subscriber may read the tables through it.
    pub(super) fn report(self, row: &WorkerRow, worker_url: &str) {
        if self.first {
            tracing::warn!(
                worker_url,
                row_id = row.id.0,
                dp_rank = row.facts.dp_rank,
                model = indexed_under(row).map(String::as_str),
                max_workers = INDEX_WORKERS,
                "KV index at per-model worker limit; dropping KV events for this worker until a slot frees and the row is restated"
            );
        }
    }
}

enum LaneLookup {
    Found(Arc<LaneSlot>),
    Overflowed,
    Missing,
}

#[derive(Default)]
struct Table {
    lanes: FxHashMap<WorkerId, Entry>,
    overflowed: FxHashMap<WorkerId, Overflowed>,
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

/// The worker host's KV tables: the lanes, the indexes they write and the block sizes of record.
#[derive(Default)]
pub struct KvTables {
    table: Mutex<Table>,
    resyncs: [AtomicU64; REASONS],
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
    #[cfg(test)]
    pub(super) fn member(&self, row: &WorkerRow) -> Option<Refusal> {
        self.member_with_resync(row).0
    }

    /// Called under the holder's lock; the caller reports the refusal once it has let that go.
    /// The boolean is true when enabling inference cleared a populated lane and needs a resync.
    pub(super) fn member_with_resync(&self, row: &WorkerRow) -> (Option<Refusal>, bool) {
        let facts = &row.facts;
        let model = indexed_under(row);
        let infer_state = infers_mamba_state_labels(|k| facts.labels.get(k).map(String::as_str));
        let stands = self.holds_lane_of(row.id, model.map(String::as_str), facts.dp_rank);
        match stands {
            Some(true) => {
                return (None, self.set_lane_infer_state(row.id, infer_state));
            }
            Some(false) => self.free_lane(row.id),
            None => {}
        }
        let mut table = self.table.lock();
        let table = &mut *table;
        let refused = table.overflowed.get_mut(&row.id);
        let stood = refused.is_some_and(|refused| mem::take(&mut refused.stands));
        let Some(model) = model else {
            return (None, false);
        };
        let held = table
            .indexes
            .entry(model.as_str().into())
            .or_insert_with(|| ModelIndex {
                index: Arc::new(Index::new()),
                lanes: 0,
            });
        // An index at its ceiling: the row holds no lane until one of its
        // own later statements finds a place.
        let Ok(worker) = held.index.chain.intern_worker(&name_of(row.id)) else {
            let refused = table.overflowed.entry(row.id).or_default();
            let first = !stood || refused.rank != facts.dp_rank || *refused.model != **model;
            refused.rank = facts.dp_rank;
            refused.model = model.as_str().into();
            refused.stands = true;
            #[cfg(feature = "controller")]
            {
                refused.count += 1;
            }
            return (Some(Refusal { first }), false);
        };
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
                infer_state,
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
        (None, false)
    }

    fn set_lane_infer_state(&self, id: WorkerId, infer_state: bool) -> bool {
        let slot = self
            .table
            .lock()
            .lanes
            .get(&id)
            .map(|e| Arc::clone(&e.lane));
        let Some(slot) = slot else {
            return false;
        };
        let mut lane = slot.lock();
        let Some(held) = &mut lane.held else {
            return false;
        };
        if held.infer_state == infer_state {
            return false;
        }
        held.infer_state = infer_state;
        if !infer_state {
            if let Some(view) = held.index.groups.get(held.worker) {
                view.set_inferred_state(false);
            }
            false
        } else if !held.map.is_empty()
            && !held
                .index
                .groups
                .get(held.worker)
                .is_some_and(|view| !view.groups().is_empty())
        {
            lane.start_over();
            true
        } else {
            false
        }
    }

    /// Whether the lane the row holds is that of `model` and `rank`; `None` where it holds none.
    pub(super) fn holds_lane_of(
        &self,
        id: WorkerId,
        model: Option<&str>,
        rank: u16,
    ) -> Option<bool> {
        let table = self.table.lock();
        let entry = table.lanes.get(&id)?;
        Some(entry.rank == rank && model == Some(&*entry.model))
    }

    /// Puts the rows that hold a lane ahead of those that hold none, each group in its order.
    pub(super) fn lanes_first(&self, rows: &mut [(u16, WorkerId)]) {
        let table = self.table.lock();
        rows.sort_by_key(|(_, row)| !table.lanes.contains_key(row));
    }

    /// Called under the holder's lock, as the row leaves: its refusals go with its lane.
    pub(super) fn forget(&self, id: WorkerId) {
        self.free_lane(id);
        self.table.lock().overflowed.remove(&id);
    }

    /// Takes the refusals of a row about to leave; its replacement does not stand refused by them.
    pub(super) fn take_refused(&self, id: WorkerId) -> Option<Overflowed> {
        let mut refused = self.table.lock().overflowed.remove(&id)?;
        refused.stands = false;
        Some(refused)
    }

    /// Called ahead of [`Self::member`], which counts on from them.
    pub(super) fn keep_refused(&self, id: WorkerId, refused: Overflowed) {
        self.table.lock().overflowed.insert(id, refused);
    }

    /// Called under the holder's lock, which keeps every other statement of a row out between the
    /// steps; the blocks go out under the lane's lock, not the table's.
    pub(super) fn free_lane(&self, id: WorkerId) {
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

    fn lane_or_overflowed(&self, id: WorkerId, rank: u16) -> LaneLookup {
        let table = self.table.lock();
        if let Some(entry) = table.lanes.get(&id) {
            return if rank == entry.rank {
                LaneLookup::Found(Arc::clone(&entry.lane))
            } else {
                LaneLookup::Missing
            };
        }
        if table
            .overflowed
            .get(&id)
            .is_some_and(|entry| entry.stands && entry.rank == rank)
        {
            LaneLookup::Overflowed
        } else {
            LaneLookup::Missing
        }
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
        let lane_arc = match self.lane_or_overflowed(id, rank) {
            LaneLookup::Found(lane) => lane,
            LaneLookup::Overflowed => {
                return (
                    BatchOutcome::Skipped,
                    AdmitNote {
                        overflowed: true,
                        ..AdmitNote::default()
                    },
                );
            }
            LaneLookup::Missing => return (BatchOutcome::Skipped, AdmitNote::default()),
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

    /// A snapshot its stream did not finish is the one reason that keeps the blocks. A `rank` that
    /// is not the row's resets nothing; `None` asks no check.
    pub(super) fn resync(&self, id: WorkerId, rank: Option<u16>, reason: ResyncReason) -> u64 {
        let pending = if let Some(lane) = self.lane(id, rank) {
            let mut lane = lane.lock();
            let pending = lane.cursor.pending_gap();
            if reason == ResyncReason::SnapshotAbandoned {
                lane.cursor.reset_sequence();
            } else {
                lane.cursor.reset();
            }
            lane.degraded.store(false, Ordering::Relaxed);
            if reason != ResyncReason::SnapshotAbandoned {
                if let Some(held) = &mut lane.held {
                    held.cleared();
                }
            }
            pending
        } else {
            0
        };
        self.note(reason);
        pending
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

    /// Leading matching blocks per worker row for `model` against `hashes`.
    #[cfg(any(test, feature = "test-util"))]
    #[doc(hidden)]
    pub fn overlaps(&self, model: &str, hashes: &[u64]) -> Vec<(WorkerId, u32)> {
        let (index, rows) = {
            let table = self.table.lock();
            let Some(ModelIndex { index, .. }) = table.indexes.get(model) else {
                return Vec::new();
            };
            let rows: FxHashMap<u32, WorkerId> = table
                .lanes
                .iter()
                .filter(|(_, entry)| &*entry.model == model)
                .filter_map(|(id, entry)| Some((entry.lane.lock().held.as_ref()?.worker, *id)))
                .collect();
            (Arc::clone(index), rows)
        };
        let mut held = Vec::new();
        index.chain.score_into(
            hashes,
            |hash| *hash,
            false,
            |worker, blocks| {
                if let Some(id) = rows.get(&worker) {
                    held.push((*id, blocks));
                }
            },
        );
        held.sort_unstable();
        held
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

    /// Whether each row an index ever refused stands refused now, and how often it was refused.
    #[cfg(feature = "controller")]
    pub(crate) fn refused_rows(&self) -> FxHashMap<WorkerId, (bool, u64)> {
        let table = self.table.lock();
        let refused = table.overflowed.iter();
        refused
            .map(|(&id, entry)| (id, (entry.stands, entry.count)))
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
