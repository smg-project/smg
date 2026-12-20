//! The KV index beside the worker objects: one event-fed index a model, each
//! an instance of the `kv-index` crate's chain index.
//!
//! Only lanes write blocks. Each holds one row's rank cursor, reverse map
//! and index id. The holder creates lanes and assigns ids in the order it
//! states rows ([`KvTables::member`]). A departing row loses its lane
//! ([`KvTables::forget`]). A batch with no matching lane writes nothing.
//! The cursor runs first. An admitted batch's body chooses which blocks
//! to write to the chain, in batch order.
//!
//! Before the first snapshot chunk the collector requests a resync for
//! every row the stream writes, even those absent from the snapshot.
//! This empties the lanes and resets their cursors. Chunks only add blocks.
//! An abandoned snapshot resets the cursors but keeps the blocks shown.
//!
//! Lock order is holder, table, lane. With the holder locked, stating or
//! removing a row takes the table lock just to find or change an entry.
//! Batch admission takes it only for lane lookup, outside the holder's lock.
//! The adapter holds its row state lock through lookup and admission.
//! Nothing here takes that lock or calls the holder. A lane's turn reads
//! neither the holder nor the adapter's row list, so the holder waits at
//! most one batch for a lane. Separate lane locks let rows apply at once.
//! Production drops the table lock before locking a lane, so block removal
//! cannot stall other rows at the table. The tests' `overlaps` takes lane
//! locks under the table lock. No path reverses that order.

use std::{
    collections::HashMap,
    sync::{
        atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering},
        Arc,
    },
};

pub(super) use kv_index::{ApplyError, ChainBlockMap, SequenceHash, StoredBlock, WorkerGroups};
use kv_index::{ChainIndex, GroupViews};
use parking_lot::{Mutex, MutexGuard};
use rustc_hash::FxHashMap;
use smg_worker::kv_events::port::{BatchFacts, BatchOutcome, KvCursor, ResyncReason};

use super::kv_cursor::{BatchAdmission, RankCursor};
use crate::{engine::view::WorkerId, store::workers::WorkerRow};

#[cfg(test)]
#[path = "../../tests/unit/worker_host/kv_tables/tests.rs"]
mod tests;

/// Workers one model's index holds at once (the chain index's ceiling); a row
/// stated past it holds no lane until a later statement of it finds a place.
pub const INDEX_WORKERS: usize = 1_024;

/// One worker's blocks in an index, as a lane's cursor empties them.
trait Blocks {
    fn cleared(&mut self);
}

/// A lane's place in its model's index.
struct Held {
    index: Arc<Index>,
    /// The row's id in `index`.
    worker: u32,
    /// The worker's blocks by the engine's hash: the index asks each writer
    /// to keep its own.
    map: ChainBlockMap,
    /// The value the place took where it was made, and takes at each
    /// emptying ([`LaneWriter::emptied`]).
    emptied: u64,
}

impl Blocks for Held {
    fn cleared(&mut self) {
        self.index.chain.apply_cleared(self.worker, &mut self.map);
        // The row's view of its other cache groups goes with its blocks:
        // what a reader can see is emptied in the lane's own turn.
        if let Some(view) = self.index.groups.get(self.worker) {
            view.clear();
        }
        // The one routine that empties a rank says so, whoever asked: a
        // resync, the cursor, the worker reported gone, a lent body that
        // unwound.
        self.emptied = emptying();
    }
}

/// The count lane makings and emptyings draw from: one for the process and only
/// rising, so no two read alike, across a row id's lanes too. Readers test inequality only.
static EMPTYINGS: AtomicU64 = AtomicU64::new(0);

/// The next value of [`EMPTYINGS`].
fn emptying() -> u64 {
    EMPTYINGS.fetch_add(1, Ordering::Relaxed) + 1
}

/// A row's lane, lent to the body of one admitted batch
/// (`KvTables::admit_noted_cached`, which states the body's rules): the chain's
/// calls under the row's id, the row's group view and its reverse map.
///
/// The map is the lane's between batches, since the tables empty a rank by it:
/// a body that takes it puts it back before it returns. The map and the chain's
/// writes stay inside the crate, since each write goes through that map: a write
/// through any other would leave blocks that no emptying finds.
pub struct LaneWriter<'a> {
    held: &'a mut Held,
}

impl LaneWriter<'_> {
    /// The row's id in its model's index.
    pub fn worker(&self) -> u32 {
        self.held.worker
    }

    /// A value that moves each time the tables empty the rank, and where
    /// the lane is made: a resync, a restart or a cleared gap its cursor
    /// read, the worker reported gone, a lent body that unwound. The
    /// emptying this batch's admission made has moved it. It never repeats
    /// under a row, across the lanes the holder makes for it. A body that
    /// keeps state beside the map remembers the value it read, and resets
    /// that state where the next batch reads another.
    pub fn emptied(&self) -> u64 {
        self.held.emptied
    }

    /// The row's blocks by the engine's hash: the reverse map the chain
    /// asks a writer to keep. The cache-event adapter alone takes it.
    pub(crate) fn map(&mut self) -> &mut ChainBlockMap {
        &mut self.held.map
    }

    /// Store `blocks` after `parent`, or from the root when it is absent,
    /// with `map` the row's reverse map.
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

    /// Forget the named blocks of the row.
    pub(crate) fn removed(&self, hashes: &[SequenceHash], map: &mut ChainBlockMap) {
        self.held
            .index
            .chain
            .apply_removed(self.held.worker, hashes, map);
    }

    /// Forget every block of the row.
    pub(crate) fn cleared(&self, map: &mut ChainBlockMap) {
        self.held.index.chain.apply_cleared(self.held.worker, map);
    }

    /// The row's view of its cache groups other than main attention, in
    /// the model's group views, created at the first call.
    pub fn groups(&self) -> Arc<WorkerGroups> {
        self.held.index.groups.get_or_create(self.held.worker)
    }
}

/// A lane lent to a body. A body that unwinds leaves the rank half
/// written, and the state its host keeps beside the map half applied. So,
/// dropped behind such a body, this has the lane start over
/// ([`Lane::start_over`]), which empties the rank through the one routine
/// that does: the next body reads another value of
/// [`LaneWriter::emptied`] and resets what it keeps.
struct Lent<'a> {
    lane: &'a mut Lane,
    /// The body returned.
    whole: bool,
}

impl Lent<'_> {
    /// Lend the lane's place to `body`, once.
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

/// Side effects of admitting a batch through [`KvTables::admit_noted_cached`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct AdmitNote {
    /// Reason the cursor emptied the rank ahead of the batch.
    pub(super) resync: Option<ResyncReason>,
    /// Missed batches and whether the rank was cleared for an unrecovered gap.
    pub(super) unrecovered: Option<(u64, bool)>,
    /// Pending replay batches dropped without an unrecovered gap outcome (publisher restart).
    pub(super) missed: u64,
}

/// Run one batch's header through `cursor`. `Ok` where the batch is
/// admitted, with any cursor resync or unrecovered gap note.
/// `Err` with the batch's outcome where it is not.
fn admitted<B: Blocks>(
    cursor: &mut RankCursor,
    blocks: &mut B,
    facts: BatchFacts,
) -> Result<AdmitNote, BatchOutcome> {
    if let Some(chunk) = facts.snapshot {
        // A chunk only adds: the snapshot's start was said to the row, by
        // a resync, before its first block.
        cursor.resync_to(facts.sequence, chunk.unknown_before);
        return Ok(AdmitNote::default());
    }
    let pending = cursor.pending_gap();
    match cursor.admit(facts.sequence, facts.clears) {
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

/// One lane behind its retirement mark. `forget()` sets `retired` as it
/// unlinks the entry, under the table lock and ahead of the lane lock, so an
/// admission that locks the lane after that is refused. One already in its
/// body when the entry is unlinked runs on: `forget`'s take of `held` waits
/// for it and removes what it stored.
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

/// Cached handle to a row's lane held by [`KvAdapter`](super::kv::KvAdapter) so steady-state
/// batches skip the global `KvTables` table lock.
pub(super) struct CachedLane {
    rank: u16,
    lane: Arc<LaneSlot>,
}

/// One row's writer.
struct Lane {
    cursor: RankCursor,
    degraded: Arc<AtomicBool>,
    /// A batch reached the cursor since creation or [`Lane::start_over`].
    /// Resync keeps the flag. [`KvTables::cursor`] needs it. Index ids don't.
    heard: bool,
    /// `None` once the row left: a batch that found the lane before the
    /// removal writes nothing.
    held: Option<Held>,
}

impl Lane {
    /// The lane starts over: its cursor reads nothing, its row is unheard
    /// and its rank is empty. Where its worker was reported gone, and
    /// where a lent body unwound.
    fn start_over(&mut self) {
        self.cursor.reset();
        self.degraded.store(false, Ordering::Relaxed);
        self.heard = false;
        if let Some(held) = &mut self.held {
            held.cleared();
        }
    }
}

/// A row's lane as the table keeps it.
struct Entry {
    rank: u16,
    model: Box<str>,
    /// The lane's index and id ([`Held`]), set at its making and never changed, so a
    /// reader of the id waits for no batch. The entry leaves before the lane lets them go.
    #[cfg(feature = "controller")]
    index: Arc<Index>,
    #[cfg(feature = "controller")]
    worker: u32,
    #[cfg(feature = "controller")]
    degraded: Arc<AtomicBool>,
    lane: Arc<LaneSlot>,
}

/// One model's index: the chain index and each row's view of its cache
/// groups.
struct Index {
    chain: ChainIndex,
    /// Each row's view of its cache groups other than main attention,
    /// under the row's id: written by a lent body ([`LaneWriter::groups`]).
    groups: GroupViews,
}

impl Index {
    fn new() -> Self {
        Self {
            chain: ChainIndex::with_max_workers(INDEX_WORKERS),
            groups: GroupViews::new(),
        }
    }

    /// A row takes `id`, which the chain just handed out. Said under the
    /// table's lock, before the row's lane exists.
    fn take(&self, id: u32) {
        // The row does not find the view of the row before it, whatever
        // path that row left by.
        self.groups.remove(id);
    }
}

/// One model's index, lent to the engine over worker lists through the
/// worker host's reader ([`super::kv_read`]): the chain the lanes write and
/// its group views, with no copy of a block.
///
/// A row's id here is held from its lane's making, ahead of its first event,
/// and free for the next row once its row leaves. A reader that maps ids to
/// rows reads [`Self::ids_reused`] ahead of the ids and again after a lookup:
/// once it moved, an id the reader mapped may be another row's.
#[cfg(feature = "controller")]
pub(super) struct LentIndex {
    tables: Arc<KvTables>,
    index: Arc<Index>,
}

#[cfg(feature = "controller")]
impl LentIndex {
    /// Whether no row holds a block in the index.
    pub(super) fn is_empty(&self) -> bool {
        self.index.chain.is_empty()
    }

    /// The id of `row` in this index: its lane's place, whether or not a
    /// batch ran through the lane. `None` for a row with no lane, and for
    /// one whose lane writes another index: another model's, or this
    /// model's made again behind its last lane. Read from the table's entry
    /// under the table's lock alone: no lane's lock is taken, so the read
    /// waits for no batch.
    pub(super) fn number_of(&self, row: WorkerId) -> Option<u32> {
        let table = self.tables.table.lock();
        let entry = table.lanes.get(&row)?;
        Arc::ptr_eq(&entry.index, &self.index).then_some(entry.worker)
    }

    /// How many times the index handed an id one row freed to the next row
    /// that asked for one: the chain's own count, which a removal alone
    /// does not move. A row takes its id before its lane is made
    /// ([`KvTables::member`]), so the count moves ahead of the row's first
    /// block. One load, and no lock.
    pub(super) fn ids_reused(&self) -> u64 {
        self.index.chain.ids_reused()
    }

    /// How many blocks the index holds under `id`.
    pub(super) fn blocks(&self, id: u32) -> usize {
        self.index.chain.worker_block_count(id)
    }

    /// The chain index and the group views beside it, for the engine's one
    /// lookup.
    pub(super) fn chain(&self) -> (&ChainIndex, &GroupViews) {
        (&self.index.chain, &self.index.groups)
    }
}

/// One model's index, and how many lanes write it.
struct ModelIndex {
    index: Arc<Index>,
    lanes: usize,
}

#[derive(Default)]
struct Table {
    lanes: FxHashMap<WorkerId, Entry>,
    indexes: FxHashMap<Box<str>, ModelIndex>,
    block_sizes: HashMap<String, u32>,
}

/// The resync reasons, counted apart.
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

/// The name a row is interned under in its model's index: its id, so a
/// replaced incarnation never meets its predecessor's.
fn name_of(id: WorkerId) -> String {
    format!("{:016x}", id.0)
}

/// The model a row is indexed under: its first, when its signals ask for
/// events.
pub(crate) fn indexed_under(row: &WorkerRow) -> Option<&String> {
    let facts = &row.facts;
    facts.models.first().filter(|_| facts.signals.events)
}

/// The worker host's KV tables: the lanes, the indexes they write and the
/// block sizes of record.
///
/// A host builds one and hands it to the holder of its worker objects
/// ([`Objects::with_kv_tables`](super::Objects::with_kv_tables)), which alone
/// makes and retires lanes; the host's cache-event adapter alone writes blocks,
/// cursors and block sizes through them. The public readers answer plain values
/// and hold no lock of the tables past the read, so no caller holds one.
#[derive(Default)]
pub struct KvTables {
    table: Mutex<Table>,
    resyncs: [AtomicU64; REASONS],
    /// Bumped whenever `block_sizes` changes so [`super::kv::KvAdapter`] can skip its
    /// `learn()` lock path on steady-state stores without missing updates from
    /// registrations, departures, or other hosts.
    block_sizes_epoch: AtomicU32,
}

impl KvTables {
    /// Make, keep or retire `row`'s lane as its facts ask: a row is indexed
    /// under its first model name when its signals ask for events. Called
    /// by the holder of the worker objects, under its lock, wherever it
    /// states a row's facts. The row's id in its model's index comes back when
    /// this call interned it: what a replica must repeat to hold the same
    /// ids. A lane made anew holds nothing and is unheard: its cursor reads
    /// `None` until its first batch, which is what tells a collector to
    /// feed it from a snapshot.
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

    /// Take `id`'s lane out, when it has one: its blocks leave the index,
    /// its id there is free for the next row, and a model's index goes with
    /// its last lane. The table's lock is held for the table's own edits
    /// alone: the blocks go out under the lane's lock. Called under the
    /// holder's lock, which keeps every other statement of a row out
    /// between the steps.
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

    /// The lane of `id`, when the tables hold one for `rank` (any rank
    /// under `None`).
    fn lane(&self, id: WorkerId, rank: Option<u16>) -> Option<Arc<LaneSlot>> {
        let table = self.table.lock();
        let entry = table.lanes.get(&id)?;
        rank.is_none_or(|rank| rank == entry.rank)
            .then(|| Arc::clone(&entry.lane))
    }

    /// The index of `model`, lent to the engine over worker lists
    /// ([`LentIndex`]). `None` where the tables hold no index of the model:
    /// one is made with a model's first lane and goes with its last.
    #[cfg(feature = "controller")]
    pub(super) fn lend(self: &Arc<Self>, model: &str) -> Option<LentIndex> {
        let table = self.table.lock();
        let index = Arc::clone(&table.indexes.get(model)?.index);
        Some(LentIndex {
            tables: Arc::clone(self),
            index,
        })
    }

    /// Test entry: [`Self::admit_noted_cached`] with no cache, discarding its note.
    #[cfg(test)]
    pub(crate) fn admit_through(
        &self,
        id: WorkerId,
        rank: u16,
        facts: BatchFacts,
        body: &mut dyn FnMut(&mut LaneWriter<'_>),
    ) -> BatchOutcome {
        self.admit_noted_cached(id, rank, &mut None, facts, body).0
    }

    /// Test entry: [`Self::admit_noted_cached`] discarding its note.
    #[cfg(test)]
    pub(super) fn admit_through_cached(
        &self,
        id: WorkerId,
        rank: u16,
        cached: &mut Option<CachedLane>,
        facts: BatchFacts,
        body: &mut dyn FnMut(&mut LaneWriter<'_>),
    ) -> BatchOutcome {
        self.admit_noted_cached(id, rank, cached, facts, body).0
    }

    /// Run one batch through its row's lane, reusing `cached` to skip the global table lock on
    /// steady-state batches. If the cached lane has retired or changed rank, it is dropped and
    /// re-fetched once from the table.
    ///
    /// A batch the cursor skips or answers with a gap runs no body. The cursor reads `facts`
    /// alone, since it holds no batch to look into: a batch that carries the engine's own clear
    /// says so in [`BatchFacts::clears`]. The body runs under the lane's lock and calls nothing
    /// of the tables for its own row. A body that unwinds has the lane start over ([`Lent`]).
    /// Returns the batch outcome alongside [`AdmitNote`] recording any cursor resync,
    /// unrecovered gap, or pending replay batches dropped on restart.
    pub(super) fn admit_noted_cached(
        &self,
        id: WorkerId,
        rank: u16,
        cached: &mut Option<CachedLane>,
        facts: BatchFacts,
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
        facts: BatchFacts,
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
        let note = match admitted(cursor, held, facts) {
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

    /// A new stream connection was made for the worker: the first batch on
    /// it shows where the publisher stands.
    pub(super) fn reconnected(&self, id: WorkerId) {
        if let Some(lane) = self.lane(id, None) {
            lane.lock().cursor.reconnected();
        }
    }

    /// Starts the lane's cursor over for `reason` and empties the lane, returning any pending
    /// replay gap width dropped by the reset. A snapshot its stream did not finish is the one
    /// reason that keeps the blocks: the stream cannot be trusted, so the next subscription asks
    /// from zero, and what the chunks showed stays until the next snapshot's start empties the
    /// lane. A `rank` that is not the row's resets nothing; `None` asks no check.
    pub(super) fn resync(&self, id: WorkerId, rank: Option<u16>, reason: ResyncReason) -> u64 {
        let pending = if let Some(lane) = self.lane(id, rank) {
            let mut lane = lane.lock();
            let pending = lane.cursor.pending_gap();
            lane.cursor.reset();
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

    /// The cursor of the row `id` at `rank`, once the rank has been heard
    /// from; `None` for a row that holds no lane at that rank.
    pub fn cursor(&self, id: WorkerId, rank: u16) -> Option<KvCursor> {
        let lane = self.lane(id, Some(rank))?;
        let lane = lane.lock();
        lane.heard.then(|| lane.cursor.view())
    }

    /// The worker was reported gone: its blocks leave the index and its
    /// cursor starts over. The lane itself leaves with the row.
    pub(super) fn removed(&self, id: WorkerId) {
        if let Some(lane) = self.lane(id, None) {
            lane.lock().start_over();
        }
    }

    /// The block size of record for `model`, in tokens: the size a request
    /// of the model is hashed by. A registration names it, provisionally
    /// and only upward, while its worker host has learned no size for the
    /// model from a stored block. A stored block confirms it: the host that
    /// took the block puts the size to the engines' own, the widest block
    /// the model's indexed stores named to it. From then that host passes
    /// registrations over.
    ///
    /// The host drops the size when the model's last events subscription
    /// leaves. A collector's stop tells no such leaving. `None` where none
    /// was named.
    pub fn block_size(&self, model: &str) -> Option<u32> {
        self.table.lock().block_sizes.get(model).copied()
    }

    /// Every model's block size of record, read under the table's lock
    /// once: what a controller's sweep holds its standing document's block
    /// size against.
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

    /// Name a model's block size: provisional until a stored block confirms
    /// it, and only ever raised.
    pub(super) fn set_block_size(&self, model: &str, size: u32) {
        let mut table = self.table.lock();
        let of_record = table.block_sizes.get(model).copied();
        if of_record.is_none_or(|of_record| size > of_record) {
            table.block_sizes.insert(model.to_string(), size);
            self.block_sizes_epoch.fetch_add(1, Ordering::Release);
        }
    }

    /// Drop the size of record so a returning model can set it anew.
    pub(super) fn forget_block_size(&self, model: &str) {
        let mut table = self.table.lock();
        if table.block_sizes.remove(model).is_some() {
            self.block_sizes_epoch.fetch_add(1, Ordering::Release);
        }
    }

    fn note(&self, reason: ResyncReason) {
        self.resyncs[slot(reason)].fetch_add(1, Ordering::Relaxed);
    }

    /// How many resyncs were recorded for `reason`.
    pub fn resyncs(&self, reason: ResyncReason) -> u64 {
        self.resyncs[slot(reason)].load(Ordering::Relaxed)
    }

    /// Blocks the index holds for the row of `id` at `rank`; `0` for a row
    /// that holds no lane there.
    pub fn indexed_blocks(&self, id: WorkerId, rank: u16) -> usize {
        let Some(lane) = self.lane(id, Some(rank)) else {
            return 0;
        };
        let lane = lane.lock();
        lane.held
            .as_ref()
            .map_or(0, |held| held.index.chain.worker_block_count(held.worker))
    }

    /// Distinct blocks per indexed model, read without holding the table lock across counts.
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

    /// Per-lane `(blocks, degraded)` read from atomics under one table lock and no lane locks.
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

    /// The indexes of the models `named` summed for an operator's
    /// snapshot, and every index where it names none.
    ///
    /// Two steps, and never a lane's lock under the table's. The first is
    /// one hold of the table's lock for plain words alone
    /// ([`Self::lanes_of`]). Then a lane at a time ([`Self::summed`]): the
    /// table's lock for the one lookup, and that lane's lock alone for
    /// three words. A lane that left between the two steps is counted
    /// nowhere, and so is one made again under its row's id for a model
    /// that is not named. The five counts are not one instant's.
    #[cfg(feature = "controller")]
    pub(crate) fn summary(&self, named: &[String]) -> KvSummary {
        let (ids, indexes) = self.lanes_of(named);
        self.summed(&ids, named, indexes)
    }

    /// The first step of [`Self::summary`]: the ids of the lanes that write an
    /// index of a model `named` (of every lane where it names none) and the count
    /// of those indexes, in one hold of the table's lock that allocates nothing.
    /// A lane is matched by its index, not its name; the hold also grows with
    /// `named`, which the caller bounds (a snapshot names 128 models at most).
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

    /// The lane of `id` where its row is indexed under a model of `named`.
    /// With `named` empty any model does. It is one hold of the table's
    /// lock, as [`Self::lane`] takes it, and one name hashed under it.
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

    /// Read one lane at a time under its own lock ([`Self::summary`]).
    /// When models are named, [`Self::lane_under`] rechecks each match
    /// because a restated row can change models without changing id.
    #[cfg(feature = "controller")]
    fn summed(&self, ids: &[WorkerId], named: &[String], indexes: u32) -> KvSummary {
        let mut summary = KvSummary {
            indexes,
            ..KvSummary::default()
        };
        // The names once, ahead of every lock. With none named the set is
        // empty and allocates nothing.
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

/// The indexes as an operator's snapshot sums them ([`KvTables::summary`]):
/// five plain counts.
#[cfg(feature = "controller")]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(crate) struct KvSummary {
    /// The blocks the lanes told hold. A block two rows hold counts twice.
    pub(crate) blocks: u64,
    /// The lanes told: the worker rows that publish cache events. A rank of
    /// a data-parallel engine is a row.
    pub(crate) lanes: u32,
    /// Heard lanes with no pending replay and no degradation. Resync clears
    /// both flags, so a heard lane counts as live again.
    pub(crate) live: u32,
    /// Heard lanes awaiting replay or degraded by a gap or a partial
    /// snapshot (`unknown_before`).
    pub(crate) resyncing: u32,
    /// The indexes told: one a model that a lane writes.
    pub(crate) indexes: u32,
}
