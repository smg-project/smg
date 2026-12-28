//! Lock order: the rows, then a row's state, then its lane; nothing takes the rows' lock while it
//! holds a state or a lane. A take and an opening ask the holder under the rows' lock, so the
//! holder must call nothing of the adapter.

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
        apply::{
            apply_batch_measured, Admission as ApplyAdmission, BlockIndex, GroupsShown, HeldBlocks,
            WorkerIndexState,
        },
        port::{BatchFacts, BatchOutcome, KvCursor, KvEventSink, ResyncReason, ResyncWatch},
        KvBatchDisposition, KvEventFeed, KvEventHost, KvGapOutcome,
    },
    metrics::writers::Metrics,
    registry::Generation,
    runtime::WorkerRuntime,
};

use super::{
    kv_tables::{
        notify_resyncs, AdmitFacts, ApplyError, CachedLane, ChainBlockMap, KvTables, LaneWriter,
        ResyncBook, SequenceHash, StoredBlock, WorkerGroups, SNAPSHOT_BIT,
    },
    Objects,
};
use crate::engine::view::WorkerId;

/// The worker crate's KV event port over the worker host's KV tables.
pub struct KvAdapter {
    rows: Arc<Mutex<Rows>>,
    /// Lock-free snapshot of `rows.written`, published on every mutation under `rows`.
    written_view: Arc<ArcSwap<FxHashMap<WorkerId, WrittenEntry>>>,
    left: Arc<Condvar>,
    sizes: Arc<Mutex<HashMap<Arc<str>, u32>>>,
    /// Each row's [`Feed`] record. Taken alone, under `sizes` or under the rows' lock; while it is
    /// held, nothing waits for another lock of the adapter, tables or holder, or writes a series.
    feeds: Arc<Mutex<FxHashMap<WorkerId, Arc<Feed>>>>,
    feeds_view: Arc<ArcSwap<FxHashMap<WorkerId, Arc<Feed>>>>,
    resyncs: Arc<ResyncBook>,
    ranks: Option<Arc<dyn Ranks>>,
    tables: Arc<KvTables>,
    /// Per-open feed identity `(row, generation)` set by [`KvHost::open`] so stale callbacks from
    /// a superseded overlapping feed on the same row are ignored.
    open: Option<(WorkerId, u64)>,
}

#[derive(Clone)]
struct WrittenEntry {
    applied: Arc<AppliedCell>,
    stream: WorkerId,
}

#[derive(Default)]
struct Rows {
    written: HashMap<WorkerId, Written>,
    fed: HashMap<WorkerId, Vec<WorkerId>>,
}

impl Rows {
    /// The caller holds the rows' lock and clears the row's lane next. Returns `None`, with nothing
    /// done, where the row bears a leaving mark.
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

struct Written {
    applied: Arc<AppliedCell>,
    stream: WorkerId,
    leaving: bool,
}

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

#[derive(Default)]
struct Applied {
    state: WorkerIndexState<Lent>,
    lane: Option<CachedLane>,
    /// The lane's [`LaneWriter::emptied`] when the state was last applied, `None` before the first
    /// batch. A batch that reads another resets the state first: the tables emptied the rank.
    emptied: Option<u64>,
    released: bool,
}

impl Applied {
    fn release(state: &Mutex<Self>) {
        state.lock().released = true;
    }
}

#[derive(Default)]
struct Lent(Option<ChainBlockMap>);

impl Lent {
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

trait Ranks: Send + Sync {
    fn row_of(&self, row: WorkerId, rank: u16) -> Option<WorkerId>;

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

/// Counts open feeds: a cut can open a second feed for a row under another address before the first
/// one's removal, and only the last removal takes the record.
struct Feed {
    model: Arc<str>,
    url: Box<str>,
    runtime: Option<Arc<WorkerRuntime>>,
    /// The row's open feeds, this record's own among them; read and written under `feeds` only.
    open: AtomicU32,
    generation: u64,
    /// Epoch and size last confirmed with [`KvAdapter::learn`], packed as `learn` stores them; `0`
    /// until then. Steady-state stores skip the `sizes`, `feeds` and `tables` locks on it.
    learned_size: AtomicU64,
    has_other_ranks: AtomicBool,
    seen_low: Arc<AtomicU64>,
}

impl KvAdapter {
    fn over(tables: Arc<KvTables>, ranks: Option<Arc<dyn Ranks>>) -> Self {
        let resyncs = Arc::new(ResyncBook::default());
        tables.attach_resync(&resyncs);
        Self {
            rows: Arc::new(Mutex::new(Rows::default())),
            written_view: Arc::new(ArcSwap::from_pointee(FxHashMap::default())),
            left: Arc::new(Condvar::new()),
            sizes: Arc::new(Mutex::new(HashMap::new())),
            feeds: Arc::new(Mutex::new(FxHashMap::default())),
            feeds_view: Arc::new(ArcSwap::from_pointee(FxHashMap::default())),
            resyncs,
            ranks,
            tables,
            open: None,
        }
    }

    fn for_open(&self, row: WorkerId, generation: u64) -> Arc<Self> {
        Arc::new(Self {
            rows: Arc::clone(&self.rows),
            written_view: Arc::clone(&self.written_view),
            left: Arc::clone(&self.left),
            sizes: Arc::clone(&self.sizes),
            feeds: Arc::clone(&self.feeds),
            feeds_view: Arc::clone(&self.feeds_view),
            resyncs: Arc::clone(&self.resyncs),
            ranks: self.ranks.clone(),
            tables: Arc::clone(&self.tables),
            open: Some((row, generation)),
        })
    }

    fn open_gen(&self, id: WorkerId) -> Option<u64> {
        self.open
            .and_then(|(row, generation)| (row == id).then_some(generation))
    }

    fn stale_open(&self, id: WorkerId, feed: Option<&Arc<Feed>>) -> bool {
        self.open_gen(id)
            .is_some_and(|generation| feed.is_none_or(|feed| feed.generation != generation))
    }

    /// Publishes `rows.written` to the lock-free [`Self::written_view`]; the caller holds `rows`.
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

    /// Hides `row` from `written_view` while its ownership is in transition, so neither owner takes
    /// the fast path; the caller holds `self.rows`.
    fn unpublish_row(&self, row: WorkerId) {
        let current = self.written_view.load();
        if !current.contains_key(&row) {
            return;
        }
        let mut next = (**current).clone();
        next.remove(&row);
        self.written_view.store(Arc::new(next));
    }

    fn routed(&self, id: WorkerId, rank: u16) -> Option<WorkerId> {
        match &self.ranks {
            Some(ranks) if rank != 0 => ranks.row_of(id, rank),
            _ => Some(id),
        }
    }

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
            None if row == id => Some((Arc::default(), false)),
            _ => self.take(id, (row, rank)).map(|applied| (applied, true)),
        }
    }

    fn take(&self, stream: WorkerId, (row, rank): (WorkerId, u16)) -> Option<Arc<AppliedCell>> {
        let mut rows = self.rows.lock();
        let before = rows.written.get(&row);
        if let Some(taken) = before.filter(|before| before.stream == stream) {
            return Some(Arc::clone(&taken.applied));
        }
        if self.routed(stream, rank) != Some(row) {
            return None;
        }
        if before
            .is_some_and(|before| before.leaving || self.writes(&rows, before.stream, (row, rank)))
        {
            return None;
        }
        let feed_gen = {
            let feeds = self.feeds.lock();
            let feed = feeds.get(&stream);
            if self.stale_open(stream, feed) {
                return None;
            }
            if row != stream {
                if let Some(feed) = feed {
                    feed.has_other_ranks.store(true, Ordering::Release);
                }
            }
            feed.map(|feed| feed.generation)
        };
        // Hidden first (see `unpublish_row`), so no arrival reads a released entry mid-clear.
        self.unpublish_row(row);
        let applied = rows.claim(stream, row)?;
        self.tables.take_lane(row, || {
            rank > 0
                && feed_gen
                    .is_some_and(|generation| self.resyncs.is_degraded(stream, generation, rank))
        });
        // Published after the clear while still holding `rows`: a lock-free fast-path admission
        // sees the entry only once the lane is cleared, and until then waits in `applied`.
        self.publish_written(&rows);
        Some(applied)
    }

    fn writes(&self, rows: &Rows, writer: WorkerId, (row, rank): (WorkerId, u16)) -> bool {
        let stands = self.feeds.lock().contains_key(&writer);
        let own = rows
            .written
            .get(&writer)
            .is_none_or(|own| own.stream == writer);
        stands && own && self.routed(writer, rank) == Some(row)
    }

    /// `named` must list no row that bears a mark: each listed row's entry is dropped at the end.
    fn leave<T>(
        &self,
        stream: WorkerId,
        opening: Option<WorkerId>,
        named: impl FnOnce(&mut Rows) -> (Vec<WorkerId>, T),
    ) -> T {
        let (leaving, stood, answer) = {
            let mut rows = self.rows.lock();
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
        if leaving.is_empty() {
            return answer;
        }
        let _forgotten = Marks {
            adapter: self,
            rows: &leaving,
        };
        for state in &stood {
            Applied::release(&state.state);
        }
        for &row in &leaving {
            self.tables.removed(row);
            if row != stream {
                self.reapply_degraded(row);
            }
        }
        answer
    }

    fn reapply_degraded(&self, row: WorkerId) {
        let Some(rank) = self.tables.rank_of(row).filter(|&rank| rank > 0) else {
            return;
        };
        if self
            .tables
            .degraded_streams(rank)
            .into_iter()
            .any(|stream| self.routed(stream, rank) == Some(row))
        {
            self.tables.mark_degraded(row, rank);
        }
    }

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

    #[cfg(test)]
    fn begin(
        &self,
        row: WorkerId,
        (model, url): (&str, &str),
        stands: impl Fn() -> bool,
    ) -> Result<(), SkipReason> {
        self.begin_with_runtime(row, (model, url), None, stands)
            .map(|_| ())
    }

    fn begin_with_runtime(
        &self,
        row: WorkerId,
        (model, url): (&str, &str),
        runtime: Option<Arc<WorkerRuntime>>,
        stands: impl Fn() -> bool,
    ) -> Result<u64, SkipReason> {
        let mut releases = true;
        loop {
            let begun = self.leave(row, Some(row), |rows| {
                if !stands() {
                    return (Vec::new(), Some(Err(SkipReason::NoRow)));
                }
                let reached = self.ranks.as_ref().map(|ranks| ranks.rows_of(row));
                if reached.as_ref().is_some_and(Vec::is_empty) {
                    return (Vec::new(), Some(Err(SkipReason::UpperRank)));
                }
                let own = rows
                    .written
                    .get(&row)
                    .is_some_and(|written| written.stream == row);
                let mut claimed = false;
                if !own && !rows.written.get(&row).is_some_and(|before| before.leaving) {
                    self.unpublish_row(row);
                    if rows.claim(row, row).is_some() {
                        claimed = true;
                        self.tables.removed(row);
                    }
                }
                if releases {
                    let released = Self::unreached(rows, row, &reached.unwrap_or_default());
                    if !released.is_empty() {
                        return (released, None);
                    }
                }
                if claimed {
                    self.publish_written(rows);
                }
                let generation = self.opened_with_runtime(
                    row,
                    model,
                    url,
                    runtime.clone(),
                    rows.fed.get(&row).is_some_and(|f| !f.is_empty()),
                );
                (Vec::new(), Some(Ok(generation)))
            });
            match begun {
                Some(begun) => return begun,
                None => releases = false,
            }
        }
    }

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

    #[cfg(test)]
    fn opened(&self, row: WorkerId, model: &str, url: &str) {
        let has_other_ranks = self
            .rows
            .lock()
            .fed
            .get(&row)
            .is_some_and(|fed| !fed.is_empty());
        let _ = self.opened_with_runtime(row, model, url, None, has_other_ranks);
    }

    fn opened_with_runtime(
        &self,
        row: WorkerId,
        model: &str,
        url: &str,
        runtime: Option<Arc<WorkerRuntime>>,
        has_other_ranks: bool,
    ) -> u64 {
        let mut feeds = self.feeds.lock();
        let (generation, seen_low) = self.resyncs.open(row);
        let open = feeds
            .get(&row)
            .map_or(0, |before| before.open.load(Ordering::Relaxed));
        let feed = Feed {
            model: Arc::from(model),
            url: Box::from(url),
            runtime,
            open: AtomicU32::new(open + 1),
            generation,
            learned_size: AtomicU64::new(0),
            has_other_ranks: AtomicBool::new(has_other_ranks),
            seen_low,
        };
        feeds.insert(row, Arc::new(feed));
        self.feeds_view.store(Arc::new(feeds.clone()));
        generation
    }

    fn note_skipped_upper_rank(&self, id: WorkerId, rank: u16, snapshot: bool, feed: &Feed) {
        if snapshot {
            feed.seen_low.fetch_or(SNAPSHOT_BIT, Ordering::Release);
        }
        if rank == 0
            || (rank < 64 && (feed.seen_low.load(Ordering::Acquire) & (1u64 << rank)) != 0)
            || !self.resyncs.record_seen_rank(id, feed.generation, rank)
        {
            return;
        }
        if let Some(row) = self
            .routed(id, rank)
            .filter(|&row| self.tables.has_lane(row, rank))
        {
            notify_resyncs(self.tables.plan_rank(&[id], row, rank));
        }
    }

    fn model_left(&self, model: &str) {
        let mut sizes = self.sizes.lock();
        sizes.remove(model);
        self.tables.forget_block_size(model);
    }

    fn learn(&self, row: WorkerId, feed: &Arc<Feed>, size: u32) {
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
            // The tables' setter only raises, so a wider size that no stored block named goes
            // first. A request hashed between the two calls reads no size and states no hash.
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
        let (mut stores, mut clears_cache) = (false, facts.clears);
        for event in &batch.events {
            match &event.data {
                Some(Data::Stored(_)) => stores = true,
                Some(Data::Cleared(cleared)) => {
                    clears_cache |= GroupsShown::default().admit(
                        None,
                        None,
                        false,
                        None,
                        cleared.ownership.as_deref(),
                    ) == ApplyAdmission::Main;
                }
                _ => {}
            }
        }
        let facts = AdmitFacts {
            batch: facts,
            clears_cache,
        };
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
        let (outcome, note) =
            self.tables
                .admit_noted_cached(row, rank, cached_lane, facts, &mut |lane| {
                    if *emptied != Some(lane.emptied()) {
                        if rank > 0 {
                            self.resyncs.record_seen_rank(id, feed.generation, rank);
                        }
                        state.index_emptied_in(&Lane(lane), lane.worker());
                    }
                    let worker = lane.worker();
                    {
                        let mut lending = Lending::new(lane);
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
                if self.tables.cursor(row, rank).is_some() {
                    Metrics::record_kv_event_batch(url, KvBatchDisposition::Stale.as_str());
                    if let Some(runtime) = &feed.runtime {
                        runtime.record_kv_event_batch(KvBatchDisposition::Stale);
                    }
                } else {
                    self.note_skipped_upper_rank(id, rank, false, feed);
                }
            }
            BatchOutcome::Gap { .. } => {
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
        let feeds = self.feeds_view.load();
        let Some(feed) = feeds
            .get(&id)
            .filter(|feed| !self.stale_open(id, Some(feed)))
        else {
            return BatchOutcome::Skipped;
        };
        let Some(row) = self.routed(id, rank) else {
            self.note_skipped_upper_rank(id, rank, facts.snapshot.is_some(), feed);
            return BatchOutcome::Skipped;
        };
        if facts.snapshot.is_some() {
            feed.seen_low.fetch_or(SNAPSHOT_BIT, Ordering::Release);
        }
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
        let feeds = self.feeds_view.load();
        let Some(feed) = feeds
            .get(&id)
            .filter(|feed| !self.stale_open(id, Some(feed)))
        else {
            return;
        };
        // What the connection before served or skipped says nothing of this one.
        if !self.resyncs.clear_seen(id, feed.generation, 0) {
            return;
        }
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
        if self.stale_open(id, feed.as_ref()) {
            return;
        }
        if reason == ResyncReason::Snapshot {
            if let Some(feed) = &feed {
                feed.seen_low.fetch_or(SNAPSHOT_BIT, Ordering::Release);
            }
        }
        let mut missed = 0;
        match rank {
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
                if let Some(feed) = &feed {
                    self.resyncs.clear_seen(id, feed.generation, SNAPSHOT_BIT);
                }
            }
        }
        if reason != ResyncReason::SnapshotAbandoned {
            if let Some(feed) = &feed {
                self.resyncs.clear_degraded(id, feed.generation, rank);
            }
        }
        if let Some(feed) = feed {
            // A snapshot or abandoned snapshot is not counted as missed, as in the gateway's sink.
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

    fn take_resync(&self, id: WorkerId) -> Option<ResyncWatch> {
        let expected = self.open_gen(id);
        let (mut feed, mut missed) = (None, 0);
        let (watch, fresh) = self.resyncs.take(id, expected, || {
            feed = self.feeds.lock().get(&id).cloned();
            if self.stale_open(id, feed.as_ref()) {
                return;
            }
            // Each row's state is held through its reset, as in `resync`.
            for (row, applied) in self.written_by(id) {
                let locked = applied.state.lock();
                if !locked.released {
                    missed += self.tables.resync_in_place(row);
                }
            }
        })?;
        if let Some(feed) = feed {
            let rt = feed.runtime.as_deref();
            if missed > 0 {
                Metrics::record_kv_event_missed_batches(&feed.url, missed);
                if let Some(rt) = rt {
                    rt.record_kv_event_missed_batches(missed);
                }
            }
            if fresh {
                Metrics::record_kv_event_resync(&feed.url, "member_joined");
                if let Some(rt) = rt {
                    rt.record_kv_event_member_joined_resync();
                }
            }
        }
        Some(watch)
    }

    fn cursor(&self, id: WorkerId, rank: u16) -> Option<KvCursor> {
        let row = self.routed(id, rank)?;
        let cursor = self.tables.cursor(row, rank);
        if rank != 0 || self.ranks.is_none() || cursor.is_some_and(|c| c.publisher_incarnation != 0)
        {
            return cursor;
        }
        // A resync in place keeps the upper ranks' blocks, so while rank 0 is unheard their
        // incarnation is named: a restarted relay then refuses the resume, which clears them.
        let inc = self
            .written_by(id)
            .into_iter()
            .filter(|&(fed, _)| fed != id)
            .find_map(|(fed, _)| {
                let inc = self.tables.incarnation(fed);
                (inc != 0).then_some(inc)
            });
        match inc {
            Some(inc) => Some(KvCursor {
                publisher_incarnation: inc,
                ..cursor.unwrap_or_default()
            }),
            None => cursor,
        }
    }

    fn removed(&self, id: WorkerId) {
        self.leave(id, None, |rows| {
            {
                let mut feeds = self.feeds.lock();
                let stays = |feed: &Arc<Feed>| feed.open.fetch_sub(1, Ordering::Relaxed) > 1;
                if feeds.get(&id).is_some_and(stays) {
                    return (Vec::new(), ());
                }
                if feeds.remove(&id).is_some() {
                    self.feeds_view.store(Arc::new(feeds.clone()));
                    self.resyncs.streams.lock().remove(&id);
                }
            }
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

    fn removed_count(&self, id: WorkerId) -> usize {
        self.removed(id);
        0
    }

    fn block_size(&self, model: &str) -> Option<u32> {
        self.tables.block_size(model)
    }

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
    /// The holder keeps no row for the worker's object, or has laid another object in its place.
    NoRow,
    UpperRank,
}

/// The KV collector's host over the tables an events subscription feeds.
pub struct KvHost<G> {
    objects: Arc<Objects<G>>,
    sink: Arc<KvAdapter>,
}

impl<G: Generation> KvHost<G> {
    /// A host whose subscriptions feed the tables `objects` was handed
    /// ([`Objects::with_kv_tables`]), each under the row `objects` holds for its worker.
    pub fn new(objects: Arc<Objects<G>>) -> Self {
        let ranks: Arc<dyn Ranks> = Arc::clone(&objects) as _;
        let tables = objects.kv_tables().unwrap_or_default();
        Self {
            objects,
            sink: Arc::new(KvAdapter::over(tables, Some(ranks))),
        }
    }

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
        if let Some(size) = worker
            .metadata()
            .spec
            .kv_block_size
            .and_then(|size| u32::try_from(size).ok())
            .filter(|&size| size > 0)
        {
            self.sink.set_block_size(model, size);
        }
        if worker.dp_rank().is_some_and(|rank| rank > 0) {
            return Err(SkipReason::UpperRank);
        }
        self.row_of(worker).ok_or(SkipReason::NoRow)
    }

    /// Where a leaving stream still clears the row, this blocks on the caller's thread until that
    /// clear ends; a one-thread runtime polls nothing else meanwhile.
    fn open(
        &self,
        ticket: Self::Ticket,
        worker: &Arc<dyn Worker>,
        model: &str,
    ) -> Option<KvEventFeed<Self::Sink>> {
        let ticket = ticket.and_then(|row| {
            self.sink
                .begin_with_runtime(row, (model, worker.url()), worker.runtime_state(), || {
                    self.row_of(worker) == Some(row)
                })
                .map(|generation| (row, generation))
        });
        match ticket {
            Ok((row, generation)) => Some((self.sink.for_open(row, generation), row)),
            Err(SkipReason::NoRow) => {
                tracing::warn!(
                    worker_url = %worker.redacted_url(),
                    "no KV event feed: the holder keeps no row for the worker's object"
                );
                None
            }
            Err(SkipReason::UpperRank) => {
                tracing::debug!(
                    worker_url = %worker.redacted_url(),
                    "no KV event feed for a rank above 0: its engine's rank 0 stream feeds it"
                );
                None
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
