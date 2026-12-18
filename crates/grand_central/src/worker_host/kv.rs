//! The KV event port over the worker host's KV tables: a lane's cursor reads a batch's header, and
//! an admitted batch is applied in its row's lane by the worker crate's rules, as every index is.
//!
//! A data-parallel engine is one row a rank, with one events stream, its rank 0 row's. A batch
//! names its rank and is written to the rank's row, which the adapter asks the holder for. A
//! stream's reset, new connection and removal reach every row it still writes, skipping any row
//! whose state has been released to another stream or a removal.
//!
//! One stream writes a row, and only while its feed's record ([`Feed`]) stands. A row moves between
//! streams in one hold of the rows' lock, its old state released and its lane cleared there, so it
//! begins from nothing and the clear takes nothing a later stream wrote. Rows leaving a stream are
//! marked, then cleared outside that lock ([`KvAdapter::leave`]). A feed's own row laid again in
//! place as rank 0 of another engine is written by its old stream until that stream's removal is
//! told; its rows of other ranks stand till then, a feed's opening on the row, or a take of one.
//!
//! A batch the tables take that carries a store names its model's block size: the row's block of
//! record, raised by a store on an indexed tier whether or not the index takes its blocks. The
//! engine's word, the widest such block, only rises: a request hashed at the width of an engine's
//! narrower prefix entries matches no whole block. The tables' size is put to the word wherever
//! they differ; a registration raises it only while the adapter keeps no word for the model.
//!
//! Series: the apply routine's under the worker's URL, plus the adapter's pace, index-blocks gauge
//! (moved only at a batch), stale, gap, missed-batch and reset counts. None for a batch the adapter
//! passes over by itself.
//!
//! # Invariants
//!
//! - Lock order: the rows, then a row's state, then its lane. Nothing takes the rows' lock while
//!   it holds a state or a lane.
//! - A batch holds its row's state from ahead of the row's cursor through its body; a release
//!   waits for it, so the row's clear takes what it stored.
//! - A take and an opening ask the holder under the rows' lock: the holder must ask nothing of the
//!   adapter, nor may a host's recorder, which the apply routine calls under a state and lane.
//! - A row's apply state is kept until the row leaves its stream, then released: a batch that
//!   still holds it stores nothing. The row's reverse map is the lane's, lent for a batch alone.
//! - A row a leaving call still clears loses its blocks and cursor at that clear; its feed's
//!   opening waits for the clear's end, so the feed reads no cursor the clear takes away.

use std::{
    collections::{hash_map::Entry, HashMap},
    mem,
    sync::{
        atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering},
        Arc,
    },
};

use arc_swap::ArcSwap;
use parking_lot::{Condvar, Mutex};
use rustc_hash::{FxBuildHasher, FxHashMap};
#[cfg(test)]
use smg_worker::kv_events::apply::apply_counted;
use smg_worker::{
    common_proto::{kv_cache_event::Data, KvEventBatch},
    identity::basic::Worker,
    kv_events::{
        apply::{apply_batch_measured, BlockIndex, HeldBlocks, WorkerIndexState},
        port::{BatchFacts, BatchOutcome, KvCursor, KvEventSink, ResyncReason},
        KvBatchDisposition, KvEventHost, KvEventOpen, KvGapOutcome,
    },
    metrics::writers::Metrics,
    registry::Generation,
    runtime::WorkerRuntime,
};

use super::{
    kv_tables::{
        ApplyError, CachedLane, ChainBlockMap, KvTables, LaneWriter, SequenceHash, StoredBlock,
        WorkerGroups,
    },
    Objects,
};
use crate::engine::view::WorkerId;

/// The worker crate's KV event port over the worker host's KV tables. A
/// host builds [`KvHost`] and never the adapter: its subscriptions get the
/// host's one adapter as their sink.
pub struct KvAdapter {
    /// Each row's stream and each stream's rows, which move together under this one lock.
    rows: Mutex<Rows>,
    /// Lock-free snapshot of `rows.written` published on every mutation under `rows`, so
    /// steady-state [`KvEventSink::admit`] avoids the global `rows` mutex and `Arc` clones.
    written_view: ArcSwap<FxHashMap<WorkerId, WrittenEntry>>,
    /// Woken where a call has forgotten its marks ([`Marks`]): an opening waits here, the rows'
    /// lock let go, while its own row bears a mark ([`Self::leave`]).
    left: Condvar,
    /// Each model's engine word: the widest block its stored blocks named, which only rises. A
    /// learning, a departure and a registration hold it through their calls of the tables.
    sizes: Mutex<HashMap<Arc<str>, u32>>,
    /// Each row's [`Feed`] record. Taken alone, under `sizes` or under the rows' lock; while it is
    /// held, nothing waits for another lock of the adapter, tables or holder, or writes a series.
    feeds: Mutex<FxHashMap<WorkerId, Arc<Feed>>>,
    /// Lock-free snapshot of `feeds` published on open/remove under `feeds`, so steady-state
    /// [`KvEventSink::admit`] avoids the global `feeds` mutex and `Arc` clones.
    feeds_view: ArcSwap<FxHashMap<WorkerId, Arc<Feed>>>,
    /// Where the ranks of an engine stand, where a host handed its holder.
    ranks: Option<Arc<dyn Ranks>>,
    tables: Arc<KvTables>,
}

/// Snapshot entry of one row in [`KvAdapter::written_view`].
#[derive(Clone)]
struct WrittenEntry {
    applied: Arc<AppliedCell>,
    stream: WorkerId,
}

/// The rows the adapter's streams write, both ways.
#[derive(Default)]
struct Rows {
    written: HashMap<WorkerId, Written>,
    /// The rows of other ranks each stream writes, by the stream's row. A row stands in the list
    /// of the stream its `written` entry names, and in no other.
    fed: HashMap<WorkerId, Vec<WorkerId>>,
}

impl Rows {
    /// Writes `stream` as `row`'s stream, from nothing: the row leaves its old stream's list, and
    /// that stream's state of it is released ([`Applied::release`]), waiting for a batch inside its
    /// admission. The caller holds the rows' lock and clears the row's lane next. Returns the new
    /// state, or `None`, with nothing done, where the row bears a leaving mark.
    fn claim(&mut self, stream: WorkerId, row: WorkerId) -> Option<Arc<AppliedCell>> {
        if self.written.get(&row).is_some_and(|before| before.leaving) {
            return None;
        }
        let begun = Written::begun(stream);
        let applied = Arc::clone(&begun.applied);
        if let Some(before) = self.written.insert(row, begun) {
            Applied::release(&before.applied.state);
            if let Some(list) = self.fed.get_mut(&before.stream) {
                list.retain(|&other| other != row);
            }
        }
        if row != stream {
            self.fed.entry(stream).or_default().push(row);
        }
        Some(applied)
    }
}

/// The marks one [`KvAdapter::leave`] made, forgotten at drop, where the call ends or unwinds.
/// Each entry is forgotten by its key: no mark is written over, so it is the one this call wrote.
/// Every waiting opening is then woken to read its own row's mark again.
struct Marks<'a> {
    adapter: &'a KvAdapter,
    rows: &'a [WorkerId],
}

impl Drop for Marks<'_> {
    fn drop(&mut self) {
        let mut rows = self.adapter.rows.lock();
        for row in self.rows {
            rows.written.remove(row);
        }
        self.adapter.publish_written(&rows);
        drop(rows);
        self.adapter.left.notify_all();
    }
}

/// What the adapter keeps of a row a stream writes.
struct Written {
    /// The row's apply state and its last published block count.
    applied: Arc<AppliedCell>,
    /// The stream that writes the row, named by the stream's own row (its engine's rank 0 row).
    stream: WorkerId,
    /// The row is leaving its stream ([`KvAdapter::leave`]): no stream takes the row while this
    /// mark stands, and a feed's opening for the row waits for its end.
    leaving: bool,
}

/// One row's apply state beside its last block count so multi-rank gauge sums read `blocks`
/// without allocating or taking each row's mutex.
#[derive(Default)]
struct AppliedCell {
    state: Mutex<Applied>,
    blocks: AtomicUsize,
}

#[cfg(test)]
impl AppliedCell {
    fn lock(&self) -> parking_lot::MutexGuard<'_, Applied> {
        self.state.lock()
    }

    fn try_lock(&self) -> Option<parking_lot::MutexGuard<'_, Applied>> {
        self.state.try_lock()
    }
}

impl Written {
    fn begun(stream: WorkerId) -> Self {
        Self {
            applied: Arc::default(),
            stream,
            leaving: false,
        }
    }

    /// The mark of a row leaving `stream`, its state released from the start: a batch of the
    /// stream that reads the mark stores nothing.
    fn mark(stream: WorkerId) -> Self {
        let released = Applied {
            released: true,
            ..Applied::default()
        };
        Self {
            applied: Arc::new(AppliedCell {
                state: Mutex::new(released),
                blocks: AtomicUsize::new(0),
            }),
            stream,
            leaving: true,
        }
    }
}

/// A row's state under the worker crate's apply rules.
#[derive(Default)]
struct Applied {
    /// The rules' state of the row; its map is the lane's, here for a batch alone ([`Lending`]).
    state: WorkerIndexState<Lent>,
    /// Cached handle to this row's lane in `KvTables`, avoiding the global table lock per batch.
    lane: Option<CachedLane>,
    /// The lane's [`LaneWriter::emptied`] when the state was last applied, `None` before the first
    /// batch. A batch that reads another resets the state first: the tables emptied the rank.
    emptied: Option<u64>,
    /// The row left the stream this state was written under ([`KvAdapter::leave`],
    /// [`Rows::claim`]): a batch that holds the state stores nothing under it from then on.
    released: bool,
}

impl Applied {
    /// The one routine that releases a standing state (a mark's is made released). It waits for a
    /// batch inside its admission under `state`; a batch that locks it later reads the release.
    fn release(state: &Mutex<Self>) {
        state.lock().released = true;
    }
}

/// The row's reverse map inside the rules' state. The map is the lane's, since the tables empty a
/// rank by it, so this holds it for a batch alone and nothing between batches.
#[derive(Default)]
struct Lent(Option<ChainBlockMap>);

impl Lent {
    /// The map, read inside a batch alone: a read at rest is the adapter's fault.
    fn lent(&self) -> Option<&ChainBlockMap> {
        debug_assert!(
            self.0.is_some(),
            "the row's map is the lane's between batches"
        );
        self.0.as_ref()
    }
}

impl HeldBlocks for Lent {
    fn contains_key(&self, hash: SequenceHash) -> bool {
        self.lent().is_some_and(|map| map.contains_key(hash))
    }

    fn len(&self) -> usize {
        self.lent().map_or(0, ChainBlockMap::len)
    }

    fn hashes(&self) -> Vec<SequenceHash> {
        self.lent()
            .map(|map| map.iter().map(|(hash, _)| hash).collect())
            .unwrap_or_default()
    }
}

/// A lent lane as the apply rules' index. The rules name the row's id in
/// the index, and the lane writes under that id by itself.
struct Lane<'a, 'w>(&'a LaneWriter<'w>);

impl BlockIndex for Lane<'_, '_> {
    type Held = Lent;

    fn apply_stored(
        &self,
        _: u32,
        blocks: &[StoredBlock],
        parent: Option<SequenceHash>,
        held: &mut Lent,
    ) -> Result<(), ApplyError> {
        match &mut held.0 {
            Some(map) => self.0.stored(blocks, parent, map),
            None => Err(ApplyError::WorkerNotTracked),
        }
    }

    fn apply_removed(&self, _: u32, hashes: &[SequenceHash], held: &mut Lent) {
        if let Some(map) = &mut held.0 {
            self.0.removed(hashes, map);
        }
    }

    fn apply_cleared(&self, _: u32, held: &mut Lent) {
        if let Some(map) = &mut held.0 {
            self.0.cleared(map);
        }
    }

    fn groups(&self, _: u32) -> Arc<WorkerGroups> {
        self.0.groups()
    }
}

/// The lane's map, out of the lane for one batch; the row's state holds it for the rules' call
/// alone ([`WorkerIndexState::holding`]). Dropped, this puts the map back, also behind rules that
/// unwound, so the tables empty the rank by a map that names every block the row holds in the
/// chain. The map names nothing of the row's group view: the tables clear it in a step of its own.
struct Lending<'a, 'w> {
    lane: &'a mut LaneWriter<'w>,
    map: Lent,
}

impl<'a, 'w> Lending<'a, 'w> {
    fn new(lane: &'a mut LaneWriter<'w>) -> Self {
        let map = Lent(Some(mem::take(lane.map())));
        Self { lane, map }
    }
}

impl Drop for Lending<'_, '_> {
    fn drop(&mut self) {
        if let Some(map) = self.map.0.take() {
            *self.lane.map() = map;
        }
    }
}

/// Where the ranks of an engine stand: the holder's answer, as the adapter
/// reads it to route a batch.
trait Ranks: Send + Sync {
    /// The row of rank `rank` of the engine `row` is a rank of.
    fn row_of(&self, row: WorkerId, rank: u16) -> Option<WorkerId>;

    /// The rows of every rank of the engine whose rank 0 row is `row`,
    /// its own among them: none where `row` stands at rank 0 no longer.
    fn rows_of(&self, row: WorkerId) -> Vec<WorkerId>;
}

impl<G: Generation> Ranks for Objects<G> {
    fn row_of(&self, row: WorkerId, rank: u16) -> Option<WorkerId> {
        self.rank_row(row, rank)
    }

    fn rows_of(&self, row: WorkerId) -> Vec<WorkerId> {
        self.rank_rows(row)
    }
}

/// What a row's feed was opened with: one record a row, kept from a feed's opening until the
/// removal of the row's last open feed is told. A cut naming a row under another address can open a
/// feed there before the first one's removal, and a collector orders nothing across two addresses,
/// so the record counts open feeds. Both streams then write the row, at every rank, on its one
/// cursor: one's sequence can read as a restart to the other's, which empties the row. A removal
/// that leaves a feed open takes nothing. The last takes the record and marks the rows in one hold
/// of the rows' lock; an opening counts in the hold that begins its row: ahead of it, so the
/// removal takes nothing, or behind it, having waited out any mark the removal put on the row.
struct Feed {
    /// The model the feed's rows stream for: their stored blocks name its block size.
    model: Arc<str>,
    /// The URL the feed's worker is named by in the cache-event series.
    url: Box<str>,
    /// Worker runtime receiving per-worker KV event counters for host-local metrics recorders.
    runtime: Option<Arc<WorkerRuntime>>,
    /// The row's open feeds, this record's own among them. Read and
    /// written only under the lock of the adapter's records.
    open: AtomicU32,
    /// Packed `(1 << 63) | ((block_sizes_epoch & 0x7fff_ffff) << 32) | learned_block_size` last
    /// confirmed with [`KvAdapter::learn`]. `0` until this feed learns a size, skipping
    /// `sizes`/`feeds`/`tables` locks on steady-state stores.
    learned_size: AtomicU64,
    /// Set once this stream writes any rank row besides its own; while false and `row == id`,
    /// `held(id)` is simply the row's own block count with no lock or allocation.
    has_other_ranks: AtomicBool,
}

impl KvAdapter {
    fn over(tables: Arc<KvTables>, ranks: Option<Arc<dyn Ranks>>) -> Self {
        Self {
            rows: Mutex::new(Rows::default()),
            written_view: ArcSwap::from_pointee(FxHashMap::default()),
            left: Condvar::new(),
            sizes: Mutex::new(HashMap::new()),
            feeds: Mutex::new(FxHashMap::default()),
            feeds_view: ArcSwap::from_pointee(FxHashMap::default()),
            ranks,
            tables,
        }
    }

    /// Publish `rows.written` to the lock-free [`Self::written_view`] snapshot.
    /// Caller must hold `self.rows`.
    fn publish_written(&self, rows: &Rows) {
        let mut snap = FxHashMap::with_capacity_and_hasher(rows.written.len(), FxBuildHasher);
        for (&id, written) in &rows.written {
            snap.insert(
                id,
                WrittenEntry {
                    applied: Arc::clone(&written.applied),
                    stream: written.stream,
                },
            );
        }
        self.written_view.store(Arc::new(snap));
    }

    /// Hide `row` from the lock-free `written_view` while its ownership is in
    /// transition (between releasing the previous owner's state and finishing
    /// `tables.removed(row)`), so neither the old nor new owner can take the
    /// fast path until [`Self::publish_written`] publishes the settled entry.
    /// Caller must hold `self.rows`.
    fn unpublish_row(&self, row: WorkerId) {
        let current = self.written_view.load();
        if !current.contains_key(&row) {
            return;
        }
        let mut next = (**current).clone();
        next.remove(&row);
        self.written_view.store(Arc::new(next));
    }

    /// The row a batch of `rank` on `id`'s stream is written to. Rank 0 is
    /// the stream's own row, which alone opens a feed. Another rank is the
    /// holder's answer: none while it has laid no row of that rank.
    fn routed(&self, id: WorkerId, rank: u16) -> Option<WorkerId> {
        match &self.ranks {
            Some(ranks) if rank != 0 => ranks.row_of(id, rank),
            _ => Some(id),
        }
    }

    /// The rows `id`'s stream writes now alongside their apply states, read in
    /// one hold of the lock: its own first, unless another stream took it or it
    /// has left, then the rows of other ranks.
    fn written_by(&self, id: WorkerId) -> Vec<(WorkerId, Arc<AppliedCell>)> {
        let rows = self.rows.lock();
        let own = rows
            .written
            .get(&id)
            .filter(|own| own.stream == id && !own.leaving)
            .map(|own| (id, Arc::clone(&own.applied)));
        let fed = rows.fed.get(&id).into_iter().flatten().filter_map(|&row| {
            rows.written
                .get(&row)
                .filter(|written| written.stream == id && !written.leaving)
                .map(|written| (row, Arc::clone(&written.applied)))
        });
        own.into_iter().chain(fed).collect()
    }

    /// The blocks the rows `id`'s stream writes held behind their last
    /// batches: what its worker's index-blocks gauge says.
    fn held(&self, id: WorkerId) -> usize {
        let rows = self.rows.lock();
        let own = rows
            .written
            .get(&id)
            .filter(|own| own.stream == id)
            .map_or(0, |own| own.applied.blocks.load(Ordering::Acquire));
        let fed: usize = rows
            .fed
            .get(&id)
            .into_iter()
            .flatten()
            .filter_map(|row| rows.written.get(row))
            .map(|written| written.applied.blocks.load(Ordering::Acquire))
            .sum();
        own + fed
    }

    /// The state of `row` for a batch on `id`'s stream, and whether the table keeps it: the
    /// stream's entry where it has one (a leaving row's is its mark's, released), a fresh state for
    /// the stream's own row with no entry, kept once a batch is admitted ([`Self::keep`]), else a
    /// take ([`Self::take`]). `None` where the take refuses, or where another stream took the
    /// stream's own row: the stream is ending and writes no row of any rank.
    fn applied(
        &self,
        id: WorkerId,
        (row, rank): (WorkerId, u16),
    ) -> Option<(Arc<AppliedCell>, bool)> {
        let known = {
            let rows = self.rows.lock();
            if rows.written.get(&id).is_some_and(|own| own.stream != id) {
                return None;
            }
            rows.written
                .get(&row)
                .map(|written| (written.stream == id).then(|| Arc::clone(&written.applied)))
        };
        match known {
            Some(Some(applied)) => Some((applied, true)),
            // The stream's own row that no entry is kept of: `keep` says when.
            None if row == id => Some((Arc::default(), false)),
            _ => self.take(id, (row, rank)).map(|applied| (applied, true)),
        }
    }

    /// `stream` takes `row`, the row of `rank`, another rank than its own row's, for a batch: the
    /// row changes lists and its lane is cleared in one hold, so it begins from nothing, its cursor
    /// too. A row already the stream's in this hold hands back its state (a mark's is released),
    /// uncleared. `None`, nothing done and the batch passed over, where the holder routes `rank`
    /// there no longer, the row's stream could still write it ([`Self::writes`]), or a mark stands.
    fn take(&self, stream: WorkerId, (row, rank): (WorkerId, u16)) -> Option<Arc<AppliedCell>> {
        let mut rows = self.rows.lock();
        let before = rows.written.get(&row);
        if let Some(taken) = before.filter(|before| before.stream == stream) {
            return Some(Arc::clone(&taken.applied));
        }
        // The holder is asked again, once, in the hold: a route it gives no longer takes none. A
        // row it moves behind this read is taken all the same; stood at rank 0 again for an open
        // feed, that feed's batches are passed over until an opening or this stream's last removal.
        if self.routed(stream, rank) != Some(row) {
            return None;
        }
        // The stream that writes the row keeps it while it could still
        // write it, asked in the same hold.
        if before
            .is_some_and(|before| before.leaving || self.writes(&rows, before.stream, (row, rank)))
        {
            return None;
        }
        // Hide `row` from the fast path before `claim` releases the displaced
        // owner's state, so neither the old owner nor a re-routed arrival can
        // read a released entry while the clear runs.
        self.unpublish_row(row);
        let applied = rows.claim(stream, row)?;
        if row != stream {
            if let Some(feed) = self.feeds.lock().get(&stream) {
                feed.has_other_ranks.store(true, Ordering::Release);
            }
        }
        // In the hold that wrote the entry: no stream claims the row, and writes it, ahead of this
        // clear. What the engine told before stays out of the index until it is told again, and
        // the fresh cursor reads no gap and no degraded rank for it.
        self.tables.removed(row);
        // Published after the clear while still holding `rows`: a lock-free fast-path admission
        // sees the entry only once the lane is cleared, and until then waits in `applied`.
        self.publish_written(&rows);
        Some(applied)
    }

    /// Whether `writer`, the stream that writes `row`, could still write a batch of `rank` to it,
    /// by what an admission asks ([`KvEventSink::admit`]): its record stands, no stream took its
    /// own row, and the holder routes its `rank` to `row`, each read once at most in the take's
    /// hold. In a layout that stands, two streams meet at a row only where both dial one engine
    /// address. A stream keeps its rows while all three stand, its connection lost or not.
    fn writes(&self, rows: &Rows, writer: WorkerId, (row, rank): (WorkerId, u16)) -> bool {
        let stands = self.feeds.lock().contains_key(&writer);
        let own = rows
            .written
            .get(&writer)
            .is_none_or(|own| own.stream == writer);
        stands && own && self.routed(writer, rank) == Some(row)
    }

    /// Rows leave `stream`. An `opening` first waits, the rows' lock let go, until its own row
    /// bears no mark. `named` lists the rows, each marked in that one hold of the lock; then, with
    /// no other lock held, each old state is released, each row cleared, and the marks forgotten
    /// ([`Marks`]). What `named` answers beside its rows comes back.
    ///
    /// # Invariants
    ///
    /// - `named` lists no row that bears a mark, so no mark is written over.
    /// - A release comes ahead of its row's clear and waits for a batch inside its admission, so
    ///   the clear takes what it stored; a later batch reads the release and is passed over.
    /// - A stream that would take a marked row passes its batch over, asking no replay, so nothing
    ///   a new stream wrote is cleared here. Only an opening waits out a mark, on its own row.
    /// - The marks are forgotten where the call unwinds too: rows it had not cleared stand as they
    ///   stood, unmarked, and a batch that read its record earlier can write one first, keeping it.
    /// - The clears take every block the stream stored under the states set aside here; a batch
    ///   under a state made for itself ([`Self::applied`]) can store behind them.
    fn leave<T>(
        &self,
        stream: WorkerId,
        opening: Option<WorkerId>,
        named: impl FnOnce(&mut Rows) -> (Vec<WorkerId>, T),
    ) -> T {
        let (leaving, stood, answer) = {
            let mut rows = self.rows.lock();
            // An opening waits out a mark on its own row, whichever
            // stream's, with the lock let go. The holder is asked behind
            // the last wake, in the hold that writes the entry.
            if let Some(own) = opening {
                while rows.written.get(&own).is_some_and(|own| own.leaving) {
                    self.left.wait(&mut rows);
                }
            }
            let (leaving, answer) = named(&mut rows);
            let mut stood = Vec::with_capacity(leaving.len());
            for &row in &leaving {
                let before = rows.written.insert(row, Written::mark(stream));
                stood.extend(before.map(|before| before.applied));
            }
            if !leaving.is_empty() {
                self.publish_written(&rows);
            }
            (leaving, stood, answer)
        };
        // Nothing was marked: nothing is cleared or forgotten, and nobody
        // waits for it.
        if leaving.is_empty() {
            return answer;
        }
        // The marks are forgotten where this call ends, and where it
        // unwinds: no opening waits out a mark nobody forgets.
        let _forgotten = Marks {
            adapter: self,
            rows: &leaving,
        };
        for state in &stood {
            Applied::release(&state.state);
        }
        for &row in &leaving {
            self.tables.removed(row);
        }
        answer
    }

    /// The rows of other ranks that `row`'s stream writes and reaches no
    /// longer, taken out of its list: `reached`, the holder's answer for
    /// `row`'s engine, names none of them.
    fn unreached(rows: &mut Rows, row: WorkerId, reached: &[WorkerId]) -> Vec<WorkerId> {
        let Some(fed) = rows.fed.get_mut(&row) else {
            return Vec::new();
        };
        let (kept, released) = mem::take(fed)
            .into_iter()
            .partition(|other| reached.contains(other));
        *fed = kept;
        released
    }

    /// Test entry: [`Self::begin_with_runtime`] with no runtime.
    #[cfg(test)]
    fn begin(
        &self,
        row: WorkerId,
        (model, url): (&str, &str),
        stands: impl Fn() -> bool,
    ) -> Result<(), SkipReason> {
        self.begin_with_runtime(row, (model, url), None, stands)
    }

    /// A feed's own `row` begins: it waits out a mark on the row, asks the holder in the hold that
    /// writes the row's entry, claims the row where its entry is missing or another stream's (its
    /// lane cleared), and counts the feed ([`Self::opened_with_runtime`]). `runtime` receives
    /// per-worker KV event counters that a host-local recorder reads. Rows of other ranks its
    /// stream still writes that the holder names no longer are first released as at a removal
    /// ([`Self::leave`]).
    ///
    /// # Errors
    ///
    /// - [`SkipReason::NoRow`]: `stands` says the feed's object stands for the row no longer.
    /// - [`SkipReason::UpperRank`]: the holder names no row of the row's engine: it stands the row
    ///   above rank 0, or has it no longer. No feed is counted on an error.
    ///
    /// # Invariants
    ///
    /// - The feed is counted in the hold that begins the row: a removal's hold stands wholly ahead
    ///   of it, its mark waited out, or wholly behind it, finding the feed counted.
    /// - A call that releases rows counts nothing; a second, last call then waits, asks the holder
    ///   again from the top and lists no row. Two feeds of one address keep their rank rows.
    /// - The first call's answer decides the release: a row the stream takes, or the holder moves,
    ///   behind it stays the stream's until another take, a later opening or its last removal.
    /// - A refused second call leaves the first call's rows released and its claim standing, with
    ///   no feed counted, until the row's next opening, another stream's take or last removal.
    fn begin_with_runtime(
        &self,
        row: WorkerId,
        (model, url): (&str, &str),
        runtime: Option<Arc<WorkerRuntime>>,
        stands: impl Fn() -> bool,
    ) -> Result<(), SkipReason> {
        // Two calls at most: the second lists no row.
        let mut releases = true;
        loop {
            let begun = self.leave(row, Some(row), |rows| {
                if !stands() {
                    return (Vec::new(), Some(Err(SkipReason::NoRow)));
                }
                // An adapter with no holder to ask writes no row of another rank. Asked beside
                // `stands`, since an object can stand for a row above rank 0 and state no rank.
                let reached = self.ranks.as_ref().map(|ranks| ranks.rows_of(row));
                if reached.as_ref().is_some_and(Vec::is_empty) {
                    return (Vec::new(), Some(Err(SkipReason::UpperRank)));
                }
                let own = rows
                    .written
                    .get(&row)
                    .is_some_and(|written| written.stream == row);
                // No mark stands on the row in this hold: the opening waited it out. Each call
                // claims ahead of what it lists, since a take asks whether a row's writer holds its
                // own row; the second claims anew where a removal or a take took the entry.
                let mut claimed = false;
                if !own && !rows.written.get(&row).is_some_and(|before| before.leaving) {
                    // Hide `row` from the fast path before `claim` releases the
                    // previous owner's state so no arrival sees a released entry
                    // while the lane clears.
                    self.unpublish_row(row);
                    if rows.claim(row, row).is_some() {
                        claimed = true;
                        // In the hold that wrote the entry, as a take's clear
                        // is, and on the caller's task: it ends before the feed
                        // is handed back.
                        self.tables.removed(row);
                    }
                }
                // The rows the stream reaches no longer leave first, in a call that counts
                // nothing, by this one read of the holder's answer. When rows are leaving,
                // `leave` marks them and publishes both the ownership change and the leaving
                // marks together so departing ranks are never briefly writable.
                if releases {
                    let released = Self::unreached(rows, row, &reached.unwrap_or_default());
                    if !released.is_empty() {
                        return (released, None);
                    }
                }
                if claimed {
                    self.publish_written(rows);
                }
                // Counted in the hold that begins the row, which lists no row to leave. The row's
                // entry is the stream's own here, claimed here or found standing.
                self.opened_with_runtime(
                    row,
                    model,
                    url,
                    runtime.clone(),
                    rows.fed.get(&row).is_some_and(|f| !f.is_empty()),
                );
                (Vec::new(), Some(Ok(())))
            });
            match begun {
                Some(begun) => return begun,
                // The first call released rows.
                None => releases = false,
            }
        }
    }

    /// Keep the state `id`'s own row was applied under, where the table kept none as its batch
    /// began: the batch read its record ahead of its stream's removal and landed behind its end,
    /// or the stream that took the row has left it while the row's own removal is not told yet.
    /// An entry made in between is left: another stream took the row, or its next feed began it.
    fn keep(&self, id: WorkerId, applied: Arc<AppliedCell>) {
        let mut rows = self.rows.lock();
        if let Entry::Vacant(slot) = rows.written.entry(id) {
            slot.insert(Written {
                applied,
                stream: id,
                leaving: false,
            });
            self.publish_written(&rows);
        }
    }

    /// Test entry: [`Self::opened_with_runtime`] with no runtime.
    #[cfg(test)]
    fn opened(&self, row: WorkerId, model: &str, url: &str) {
        let has_other_ranks = self
            .rows
            .lock()
            .fed
            .get(&row)
            .is_some_and(|fed| !fed.is_empty());
        self.opened_with_runtime(row, model, url, None, has_other_ranks);
    }

    /// A feed opened for its own `row`, under `model` and `url`, is counted in the hold that
    /// begins the row ([`Self::begin_with_runtime`]); its removal takes the count back ([`Feed`]).
    /// `runtime` receives per-worker KV event counters that a host-local recorder reads. An
    /// opening whose task ends with no removal (a collector that tells none, a host kept across
    /// two collectors) leaves its row counted, and the row's later removals take nothing.
    fn opened_with_runtime(
        &self,
        row: WorkerId,
        model: &str,
        url: &str,
        runtime: Option<Arc<WorkerRuntime>>,
        has_other_ranks: bool,
    ) {
        let mut feeds = self.feeds.lock();
        let open = feeds
            .get(&row)
            .map_or(0, |before| before.open.load(Ordering::Relaxed));
        let feed = Feed {
            model: Arc::from(model),
            url: Box::from(url),
            runtime,
            open: AtomicU32::new(open + 1),
            learned_size: AtomicU64::new(0),
            has_other_ranks: AtomicBool::new(has_other_ranks),
        };
        feeds.insert(row, Arc::new(feed));
        self.feeds_view.store(Arc::new(feeds.clone()));
    }

    /// The last events subscription of `model` ended: its engine's word and the tables' size go,
    /// so a returning model names its size anew. Both go in one hold of the lock a learning holds:
    /// a learning beside it writes ahead of both or behind both, and behind only where its feed
    /// still stands ([`Self::learn`]).
    fn model_left(&self, model: &str) {
        let mut sizes = self.sizes.lock();
        sizes.remove(model);
        self.tables.forget_block_size(model);
    }

    /// A row of `feed`, the feed its batch found open for `row`, holds a
    /// block of record of `size` tokens: what it says of the model's block
    /// size, by the module's rule. A feed that is no longer `row`'s names
    /// no size: its stream left behind the batch's start, and its model's
    /// departure may have cleared the size since.
    fn learn(&self, row: WorkerId, feed: &Arc<Feed>, size: u32) {
        // Held through the tables' calls: two rows of one model learn in turn.
        let mut sizes = self.sizes.lock();
        // Read under that hold, so a departure behind the stream's removal
        // finds this write done or never made.
        let stands = |held: &Arc<Feed>| Arc::ptr_eq(held, feed);
        if !self.feeds.lock().get(&row).is_some_and(stands) {
            return;
        }
        let model = &feed.model;
        let last = sizes.get(model).copied();
        let word = last.map_or(size, |last| last.max(size));
        // Seqlock order: capture the epoch ahead of validating `block_size` so any external
        // update landing after validation forces a re-check instead of being folded into the cache.
        let epoch = self.tables.block_sizes_epoch();
        let of_record = self.tables.block_size(model);
        let differs = of_record != Some(word);
        if differs {
            // The tables' setter only raises, so a wider size that no stored
            // block named goes first. A request hashed between the two calls
            // reads no size and states no hash.
            if of_record.is_some_and(|of_record| of_record > word) {
                self.tables.forget_block_size(model);
            }
            self.tables.set_block_size(model, word);
        }
        if last != Some(word) {
            sizes.insert(Arc::clone(model), word);
        }
        feed.learned_size.store(
            (1u64 << 63) | (u64::from(epoch & 0x7fff_ffff) << 32) | u64::from(word),
            Ordering::Release,
        );
        // Said with the lock let go: a subscriber's handler may name a size
        // on this adapter, and a registration takes the lock.
        drop(sizes);
        if differs {
            tracing::info!(
                model = %model,
                block_size = word,
                previous = ?of_record,
                "learned a model's block size from a stored block"
            );
        }
    }

    /// One batch of `id`'s stream to `row`, the row of `rank`, under `applied` (and whether the
    /// table keeps it): an admission behind its reads of route, feed and state. The state is
    /// locked ahead of the tables and held through the admission; a released one is read there,
    /// ahead of the row's cursor: the batch is passed over, cursor unmoved, and counted nowhere.
    #[cfg(test)]
    fn admit_under(
        &self,
        id: WorkerId,
        place: (WorkerId, u16),
        feed: &Arc<Feed>,
        (applied, kept): (Arc<AppliedCell>, bool),
        facts: BatchFacts,
        batch: &KvEventBatch,
    ) -> BatchOutcome {
        self.admit_under_ref(id, place, feed, (&applied, kept), facts, batch)
    }

    fn admit_under_ref(
        &self,
        id: WorkerId,
        (row, rank): (WorkerId, u16),
        feed: &Arc<Feed>,
        (applied, kept): (&Arc<AppliedCell>, bool),
        facts: BatchFacts,
        batch: &KvEventBatch,
    ) -> BatchOutcome {
        let url = &*feed.url;
        let snapshot = facts.snapshot.is_some();
        // A batch that carries a store names the model's block size.
        let stores = batch
            .events
            .iter()
            .any(|event| matches!(event.data, Some(Data::Stored(_))));
        let mut record = None;
        let mut stats = None;
        let mut row_blocks = 0usize;
        // Held from this read through the admission: a release behind the
        // read waits for it, and its clear takes what the batch stored.
        let mut locked = applied.state.lock();
        if locked.released {
            return BatchOutcome::Skipped;
        }
        let Applied {
            state,
            lane: cached_lane,
            emptied,
            ..
        } = &mut *locked;
        // The cursor reads the header alone. The body runs where it admits
        // the batch: inside the lane's turn, with the table's lock let go.
        let (outcome, note) =
            self.tables
                .admit_noted_cached(row, rank, cached_lane, facts, &mut |lane| {
                    if *emptied != Some(lane.emptied()) {
                        // The tables emptied the rank since the row's last batch, or the row begins: the
                        // copies, the block of record and the view's blocks go too. A lane made again holds
                        // another view: a state that holds one takes it, and the rules write it.
                        state.index_emptied_in(&Lane(lane), lane.worker());
                    }
                    let worker = lane.worker();
                    {
                        let mut lending = Lending::new(lane);
                        // Applied and accounted for under the worker's name, with
                        // the lane's map the state's for the call.
                        let (measured, count) = state.holding(&mut lending.map, |state| {
                            apply_batch_measured(batch, url, worker, &Lane(lending.lane), state)
                        });
                        stats = Some(measured);
                        row_blocks = count;
                    }
                    *emptied = Some(lane.emptied());
                    record = state.block_of_record();
                });
        if outcome == BatchOutcome::Applied {
            applied.blocks.store(row_blocks, Ordering::Release);
        }
        // Let go ahead of the gauge's sum, which reads each state.
        drop(locked);
        match outcome {
            BatchOutcome::Applied => {
                if !kept {
                    self.keep(id, Arc::clone(applied));
                }
                if let Some(reason) = note.resync {
                    Metrics::record_kv_event_resync(url, reason.as_str());
                    if let Some(runtime) = &feed.runtime {
                        runtime.record_kv_event_resync(reason);
                    }
                }
                if note.missed > 0 {
                    Metrics::record_kv_event_missed_batches(url, note.missed);
                    if let Some(runtime) = &feed.runtime {
                        runtime.record_kv_event_missed_batches(note.missed);
                    }
                }
                if let Some((missed, cleared)) = note.unrecovered {
                    let gap = if cleared {
                        KvGapOutcome::UnrecoveredCleared
                    } else {
                        KvGapOutcome::UnrecoveredKept
                    };
                    Metrics::record_kv_event_gap(url, gap.as_str(), missed);
                    if let Some(runtime) = &feed.runtime {
                        runtime.record_kv_event_gap(gap, missed);
                    }
                }
                // A batch whose feed left since it began names no model.
                if let Some(width) = record.filter(|_| stores) {
                    let epoch = self.tables.block_sizes_epoch() & 0x7fff_ffff;
                    let learned = feed.learned_size.load(Ordering::Acquire);
                    let cached_epoch = ((learned >> 32) as u32) & 0x7fff_ffff;
                    if (learned >> 63) == 0 || cached_epoch != epoch || width > (learned as u32) {
                        self.learn(id, feed, width);
                    }
                }
                // Read the current count at publication time so a batch delayed in `learn`
                // cannot regress the gauge behind a newer removal on an overlapping feed.
                let total_blocks = if row == id && !feed.has_other_ranks.load(Ordering::Acquire) {
                    applied.blocks.load(Ordering::Acquire)
                } else {
                    self.held(id)
                };
                if let Some(measured) = stats {
                    let (op, disposition) = if snapshot {
                        ("snapshot", "snapshot")
                    } else {
                        ("stored", "applied")
                    };
                    // A live batch's duration and lag are the stream's pace. A snapshot
                    // chunk publishes neither.
                    Metrics::record_kv_event_batch_complete(
                        url,
                        op,
                        measured.stored_blocks,
                        measured.removed_blocks,
                        measured.lag.filter(|_| !snapshot),
                        disposition,
                        (!snapshot).then_some(measured.took.as_secs_f64()),
                        Some(total_blocks),
                    );
                }
            }
            BatchOutcome::Skipped => {
                // A batch behind its lane's cursor. A row with no lane
                // skips every batch and counts none.
                if self.tables.cursor(row, rank).is_some() {
                    Metrics::record_kv_event_batch(url, KvBatchDisposition::Stale.as_str());
                    if let Some(runtime) = &feed.runtime {
                        runtime.record_kv_event_batch(KvBatchDisposition::Stale);
                    }
                }
            }
            BatchOutcome::Gap { .. } => {
                // The collector asks the publisher to replay from here.
                Metrics::record_kv_event_gap(url, "replay_requested", 0);
            }
        }
        outcome
    }
}

impl KvEventSink for KvAdapter {
    type Batch = KvEventBatch;
    type Id = WorkerId;

    fn admit(
        &self,
        id: WorkerId,
        rank: u16,
        facts: BatchFacts,
        batch: &KvEventBatch,
    ) -> BatchOutcome {
        // A rank whose row the holder has not laid has no place yet: its index begins with the
        // blocks stored once the row is laid.
        let Some(row) = self.routed(id, rank) else {
            return BatchOutcome::Skipped;
        };
        // A stream writes only while its record stands: none does where no feed was opened for
        // it, or its removal was told. Asked ahead of the row's state, so the batch takes no row.
        let feeds = self.feeds_view.load();
        let Some(feed) = feeds.get(&id) else {
            return BatchOutcome::Skipped;
        };
        let written = self.written_view.load();
        if let Some(entry) = written.get(&row) {
            if entry.stream == id
                && (row == id || written.get(&id).is_some_and(|own| own.stream == id))
            {
                return self.admit_under_ref(
                    id,
                    (row, rank),
                    feed,
                    (&entry.applied, true),
                    facts,
                    batch,
                );
            }
        }
        drop(written);
        let Some((applied, kept)) = self.applied(id, (row, rank)) else {
            return BatchOutcome::Skipped;
        };
        self.admit_under_ref(id, (row, rank), feed, (&applied, kept), facts, batch)
    }

    fn reconnected(&self, id: WorkerId) {
        for (row, applied) in self.written_by(id) {
            let locked = applied.state.lock();
            if locked.released {
                continue;
            }
            self.tables.reconnected(row);
        }
    }

    fn resync(&self, id: WorkerId, rank: Option<u16>, reason: ResyncReason) {
        // The record is read first and its lock let go; the series is written last, with no lock
        // held: a recorder is the host's, and a removal asks for the records' lock under the rows'.
        let feed = self.feeds.lock().get(&id).cloned();
        let mut missed = 0;
        match rank {
            // One rank's reset goes to the row `routed` names for it while this stream still owns
            // it; a rank with no row holds nothing to reset.
            Some(rank) => {
                if let Some(row) = self.routed(id, rank) {
                    let applied = self
                        .rows
                        .lock()
                        .written
                        .get(&row)
                        .filter(|written| written.stream == id && !written.leaving)
                        .map(|written| Arc::clone(&written.applied));
                    if let Some(applied) = applied {
                        let locked = applied.state.lock();
                        if !locked.released {
                            missed = self.tables.resync(row, Some(rank), reason);
                        }
                    }
                }
            }
            // Hold each row's state lock through `tables.resync` so a delayed reset cannot consume
            // a pending gap written by another stream that claimed the row in between.
            None => {
                for (row, applied) in self.written_by(id) {
                    let locked = applied.state.lock();
                    if locked.released {
                        continue;
                    }
                    missed += self.tables.resync(row, None, reason);
                }
            }
        }
        if let Some(feed) = feed {
            // A snapshot carries the state a pending replay would have, and an abandoned snapshot
            // has the next subscription ask from zero; the gateway's sink counts neither as missed.
            if missed > 0
                && !matches!(
                    reason,
                    ResyncReason::Snapshot | ResyncReason::SnapshotAbandoned
                )
            {
                Metrics::record_kv_event_missed_batches(&feed.url, missed);
                if let Some(runtime) = &feed.runtime {
                    runtime.record_kv_event_missed_batches(missed);
                }
            }
            Metrics::record_kv_event_resync(&feed.url, reason.as_str());
        }
    }

    fn cursor(&self, id: WorkerId, rank: u16) -> Option<KvCursor> {
        let row = self.routed(id, rank)?;
        self.tables.cursor(row, rank)
    }

    fn removed(&self, id: WorkerId) {
        self.leave(id, None, |rows| {
            {
                // Read in the hold that marks the rows: they take no batch of a feed counted
                // behind the record's take while their marks stand.
                let mut feeds = self.feeds.lock();
                // Where another feed stays open, this removal takes
                // nothing: the record counts the row's feeds.
                let stays = |feed: &Arc<Feed>| feed.open.fetch_sub(1, Ordering::Relaxed) > 1;
                if feeds.get(&id).is_some_and(stays) {
                    return (Vec::new(), ());
                }
                // A batch that finds no record is passed over.
                if feeds.remove(&id).is_some() {
                    self.feeds_view.store(Arc::new(feeds.clone()));
                }
            }
            // The last feed: the rows of other ranks go, and its own unless another stream took
            // it or an earlier removal still clears it (that removal forgets the row).
            let own = rows
                .written
                .get(&id)
                .is_none_or(|own| own.stream == id && !own.leaving);
            let mut leaving = rows.fed.remove(&id).unwrap_or_default();
            if own {
                leaving.push(id);
            }
            (leaving, ())
        });
    }

    fn block_size(&self, model: &str) -> Option<u32> {
        self.tables.block_size(model)
    }

    /// A registration's size: written, by the tables' setter, only where
    /// the adapter keeps no engine's word for the model. The word is read
    /// and the size written under one hold of the lock a learning holds:
    /// no learning of this adapter writes the tables and keeps its word
    /// between the two.
    fn set_block_size(&self, model: &str, size: u32) {
        let sizes = self.sizes.lock();
        if !sizes.contains_key(model) {
            self.tables.set_block_size(model, size);
        }
    }
}

/// Why a subscription got no feed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum SkipReason {
    /// The holder keeps no row for the worker's object: it laid none, or it
    /// has laid another object in its place.
    NoRow,
    /// The worker's row is a rank above 0 of a data-parallel worker.
    UpperRank,
}

/// The KV collector's host over the tables an events subscription feeds.
pub struct KvHost<G> {
    objects: Arc<Objects<G>>,
    sink: Arc<KvAdapter>,
}

impl<G: Generation> KvHost<G> {
    /// A host whose subscriptions feed the tables `objects` was handed
    /// ([`Objects::with_kv_tables`]), each under the row `objects` holds
    /// for its worker. A batch of another rank of the worker's engine is
    /// written to the row `objects` holds for that rank.
    ///
    /// The holder states the tables once, so the lanes it makes and the
    /// events written here meet in one set. Over a holder that was handed
    /// none, no row has a lane: every batch is skipped and nothing is
    /// indexed.
    pub fn new(objects: Arc<Objects<G>>) -> Self {
        let ranks: Arc<dyn Ranks> = Arc::clone(&objects) as _;
        let tables = objects.kv_tables().unwrap_or_default();
        Self {
            objects,
            sink: Arc::new(KvAdapter::over(tables, Some(ranks))),
        }
    }

    /// The row `worker`'s object stands for: none where the holder keeps no
    /// row for it, or has laid another object in its place.
    fn row_of(&self, worker: &Arc<dyn Worker>) -> Option<WorkerId> {
        let id = self.objects.registry().get_id_by_url(worker.url())?;
        self.objects
            .standing_of(&id, worker)
            .map(|standing| standing.row)
    }
}

impl<G> KvEventHost for KvHost<G>
where
    G: Generation,
{
    type Sink = KvAdapter;
    type Ticket = Result<WorkerId, SkipReason>;

    fn enroll(&self, worker: &Arc<dyn Worker>, model: &str) -> Self::Ticket {
        // A size the tables' width cannot hold is not a size of record.
        if let Some(size) = worker
            .metadata()
            .spec
            .kv_block_size
            .and_then(|size| u32::try_from(size).ok())
            .filter(|&size| size > 0)
        {
            self.sink.set_block_size(model, size);
        }
        // A stream is its engine's and resumes by rank 0: a row above it
        // opens no feed, and its engine's rank 0 stream feeds it.
        if worker.dp_rank().is_some_and(|rank| rank > 0) {
            return Err(SkipReason::UpperRank);
        }
        // The row this very object stands for: one the holder has laid
        // another object in the place of has none.
        self.row_of(worker).ok_or(SkipReason::NoRow)
    }

    /// The feed names the worker's row; a refusal is logged by its reason. Where a leaving stream
    /// still clears the row, this returns behind that clear, waiting on its caller's thread with
    /// no lock held: a one-thread runtime polls nothing else meanwhile, and the batches of the
    /// engine's other ranks wait too. The holder is asked behind the wait
    /// (`KvAdapter::begin_with_runtime`).
    fn open(
        &self,
        ticket: Self::Ticket,
        worker: &Arc<dyn Worker>,
        model: &str,
    ) -> KvEventOpen<Self::Sink> {
        // The ticket is from the enrollment: a row laid again since is another object's and opens
        // nothing, nor does a row the holder stands above rank 0. Both are asked as the row begins.
        let ticket = ticket.and_then(|row| {
            self.sink
                .begin_with_runtime(row, (model, worker.url()), worker.runtime_state(), || {
                    self.row_of(worker) == Some(row)
                })
                .map(|()| row)
        });
        match ticket {
            Ok(row) => KvEventOpen::Feed((Arc::clone(&self.sink), row)),
            Err(SkipReason::NoRow) => {
                tracing::warn!(
                    worker_url = %worker.redacted_url(),
                    "no KV event feed: the holder keeps no row for the worker's object"
                );
                KvEventOpen::Skip
            }
            Err(SkipReason::UpperRank) => {
                tracing::debug!(
                    worker_url = %worker.redacted_url(),
                    "no KV event feed for a rank above 0: its engine's rank 0 stream feeds it"
                );
                KvEventOpen::Skip
            }
        }
    }

    fn model_left(&self, model: &str) {
        self.sink.model_left(model);
    }
}

#[cfg(test)]
#[path = "../../tests/unit/worker_host/kv/tests/mod.rs"]
mod tests;
