use super::*;
use crate::worker_host::kv_tables::INDEX_WORKERS;

pub(super) const UPPER: &str = "http://a:8000#1";
const BESIDE: &str = "http://a:8000#0";

pub(super) const OTHER: &str = "http://b:8000";
const THIRD: &str = "http://a:8000#2";
const FOURTH: &str = "http://b:8000#1";
const FIFTH: &str = "http://b:8000#2";

pub(super) fn rank_facts(key: &str, engine: &str, dp_rank: u16) -> WorkerFacts {
    WorkerFacts {
        key: key.into(),
        engine: engine.into(),
        incarnation: 1,
        models: vec![MODEL.into()],
        dp_rank,
        dp_size: 3,
        signals: Signals {
            events: true,
            ..Signals::default()
        },
        ..WorkerFacts::default()
    }
}

pub(super) struct Ranked {
    store: Arc<MemoryStore>,
    pub(super) tables: Arc<KvTables>,
    pub(super) host: KvHost<Members>,
    pub(super) sink: Arc<KvAdapter>,
    pub(super) first: Arc<KvAdapter>,
    pub(super) lower: WorkerId,
}

impl Ranked {
    pub(super) fn new() -> Self {
        let store = Arc::new(MemoryStore::new());
        let tables = Arc::new(KvTables::default());
        let objects = Arc::new(
            Objects::new(Arc::new(WorkerRegistry::new())).with_kv_tables(Arc::clone(&tables)),
        );
        let lower = objects.upsert(&store, rank_facts(URL, URL, 0), Registrant::Control);
        let lower = lower.expect("the store takes the write").id();
        let host = KvHost::new(objects);
        let worker = host
            .objects
            .registry()
            .get_by_url(URL)
            .expect("the rank 0 row's object");
        let (first, row) = host
            .open(host.enroll(&worker, MODEL), &worker, MODEL)
            .expect("the rank 0 row's feed");
        assert_eq!(row, lower);
        let sink = Arc::clone(&host.sink);
        Self {
            store,
            tables,
            host,
            sink,
            first,
            lower,
        }
    }

    pub(super) fn write(&self, facts: WorkerFacts) -> WorkerId {
        let objects = &self.host.objects;
        let written = objects.upsert(&self.store, facts, Registrant::Control);
        written.expect("the store takes the write").id()
    }

    pub(super) fn upper(&self) -> WorkerId {
        self.write(rank_facts(UPPER, URL, 1))
    }

    pub(super) fn other(&self, key: &str) -> WorkerId {
        self.lowest(key, key)
    }

    fn beside(&self) -> WorkerId {
        self.lowest(BESIDE, URL)
    }

    fn lowest(&self, key: &str, engine: &str) -> WorkerId {
        let row = self.write(rank_facts(key, engine, 0));
        let worker = self
            .host
            .objects
            .registry()
            .get_by_url(key)
            .expect("the row's object");
        let (_, opened) = self
            .host
            .open(self.host.enroll(&worker, MODEL), &worker, MODEL)
            .expect("the row's feed");
        assert_eq!(opened, row);
        row
    }

    fn admit(&self, rank: u16, sequence: u64, data: Data) -> BatchOutcome {
        self.sink
            .admit(self.lower, rank, facts(sequence), &batch([data]))
    }

    /// A batch that shows the relay can rebuild: a snapshot's chunk, or one of its history.
    fn rebuilt(&self, rank: u16, sequence: u64, hash: i64, chunk: bool) -> BatchOutcome {
        let sent = KvEventBatch {
            snapshot: chunk.then(KvSnapshotChunk::default),
            replayed: !chunk,
            ..wide(hash, 16)
        };
        let facts = BatchFacts {
            snapshot: chunk.then(SnapshotChunk::default),
            ..facts(sequence)
        };
        self.sink.admit(self.lower, rank, facts, &sent)
    }

    fn live(&self, rank: u16, sequence: u64, hash: i64) -> BatchOutcome {
        self.sink
            .admit(self.lower, rank, facts(sequence), &wide(hash, 16))
    }

    pub(super) fn cleared(&self, rank: u16, sequence: u64) -> BatchOutcome {
        let clear = batch([Data::Cleared(KvCacheCleared::default())]);
        self.sink
            .admit(self.lower, rank, facts_of(sequence, &clear), &clear)
    }

    pub(super) fn reads_degraded(&self, row: WorkerId, rank: u16) -> bool {
        let cursor = self.tables.cursor(row, rank);
        cursor.expect("the rank was heard").degraded
    }

    pub(super) fn lays_anew(&self, row: WorkerId) {
        let stated = self.host.objects.read_row(row).expect("the row");
        self.tables.free_lane(row);
        self.tables.member(&stated);
    }

    fn duplicate(&self) -> WorkerId {
        self.write(rank_facts("http://a:8000#1-again", URL, 1))
    }

    pub(super) fn leaves(&self, row: WorkerId) {
        let objects = &self.host.objects;
        let revision = objects.read_row(row).expect("the row").revision;
        assert!(objects.remove(&self.store, row, revision).is_some());
    }

    fn blocks(&self, upper: WorkerId) -> (usize, usize) {
        (
            self.tables.indexed_blocks(self.lower, 0),
            self.tables.indexed_blocks(upper, 1),
        )
    }

    fn cut_to(&self, address: &str) {
        let mut cut = self.host.objects.checkpoint(&self.store);
        let moved = cut.rows.iter_mut().find(|row| row.id == self.lower);
        moved.expect("the row").facts = rank_facts(address, address, 0);
        assert!(self.host.objects.watch_from(&self.store, cut));
    }

    pub(super) fn move_engine(&self, upper: WorkerId) {
        let mut cut = self.host.objects.checkpoint(&self.store);
        for row in &mut cut.rows {
            if row.id == self.lower {
                row.facts = rank_facts(OTHER, OTHER, 0);
            } else if row.id == upper {
                row.facts = rank_facts(FOURTH, OTHER, 1);
            }
        }
        assert!(self.host.objects.watch_from(&self.store, cut));
    }

    fn open_at(&self, address: &str) {
        let _ = self.feed_at(address);
    }

    pub(super) fn feed_at(&self, address: &str) -> Arc<KvAdapter> {
        let object = self.host.objects.registry().get_by_url(address);
        let object = object.expect("the object at the address");
        let ticket = self.host.enroll(&object, MODEL);
        assert_eq!(ticket, Ok(self.lower));
        let feed = self.host.open(ticket, &object, MODEL);
        feed.expect("the row's feed").0
    }

    fn feed(&self) -> Arc<Feed> {
        let feed = self.sink.feeds.lock().get(&self.lower).cloned();
        feed.expect("the stream's feed")
    }

    fn stream_of(&self, row: WorkerId) -> Option<(WorkerId, usize)> {
        let rows = self.sink.rows.lock();
        let stream = rows.written.get(&row)?.stream;
        Some((stream, rows.fed.get(&stream).map_or(0, Vec::len)))
    }
}

#[test]
fn a_batch_of_rank_one_is_indexed_under_rank_ones_row() {
    let f = Ranked::new();
    let upper = f.upper();
    let store = |hash| Data::Stored(wide_store(hash, 16));
    assert_eq!(f.tables.block_size(MODEL), None);
    assert_eq!(f.admit(1, 1, store(1)), BatchOutcome::Applied);
    assert_eq!(f.tables.block_size(MODEL), Some(16));
    assert_eq!(f.blocks(upper), (0, 1));
    assert_eq!(f.admit(0, 1, store(2)), BatchOutcome::Applied);
    assert_eq!(f.admit(0, 2, store(3)), BatchOutcome::Applied);
    assert_eq!(f.blocks(upper), (2, 1));
}

#[test]
fn a_stream_that_left_takes_its_own_feed_alone() {
    let f = Ranked::new();
    let other = f.other(OTHER);
    f.sink.removed(f.lower);
    let first = f.sink.admit(other, 0, facts(1), &wide(1, 16));
    assert_eq!(first, BatchOutcome::Applied);
    assert_eq!(f.tables.block_size(MODEL), Some(16));
}

#[test]
fn a_batch_of_a_rank_with_no_row_is_passed_over() {
    let f = Ranked::new();
    let store = Data::Stored(wide_store(1, 16));
    assert_eq!(f.admit(1, 1, store.clone()), BatchOutcome::Skipped);
    assert_eq!(f.sink.cursor(f.lower, 1), None);
    let upper = f.upper();
    assert_eq!(f.admit(1, 1, store), BatchOutcome::Applied);
    assert_eq!(f.blocks(upper), (0, 1));
}

#[test]
fn a_ranks_cursor_and_resync_reach_its_own_row() {
    let f = Ranked::new();
    let upper = f.upper();
    let store = |hash| Data::Stored(wide_store(hash, 16));
    assert_eq!(f.admit(0, 3, store(1)), BatchOutcome::Applied);
    assert_eq!(f.admit(1, 7, store(2)), BatchOutcome::Applied);
    let applied = |rank| f.sink.cursor(f.lower, rank).map(|cursor| cursor.applied);
    assert_eq!(
        (applied(0), applied(1), applied(2)),
        (Some(3), Some(7), None)
    );

    f.sink.resync(f.lower, Some(1), ResyncReason::GapCleared);
    assert_eq!(f.blocks(upper), (1, 0));
    f.sink.resync(f.lower, Some(2), ResyncReason::GapCleared);
    assert_eq!(f.tables.resyncs(ResyncReason::GapCleared), 1);

    assert_eq!(f.admit(1, 8, store(3)), BatchOutcome::Applied);
    assert_eq!(f.blocks(upper), (1, 1));
    f.sink.resync(f.lower, None, ResyncReason::OutOfRange);
    assert_eq!(f.blocks(upper), (0, 0));
    assert_eq!(f.tables.resyncs(ResyncReason::OutOfRange), 2);
}

#[test]
fn a_removed_engine_clears_every_rank() {
    let f = Ranked::new();
    let upper = f.upper();
    let store = |hash| Data::Stored(wide_store(hash, 16));
    assert_eq!(f.admit(0, 1, store(1)), BatchOutcome::Applied);
    assert_eq!(f.admit(1, 1, store(2)), BatchOutcome::Applied);
    assert_eq!(f.blocks(upper), (1, 1));
    f.sink.removed(f.lower);
    assert_eq!(f.blocks(upper), (0, 0));
    assert_eq!(f.tables.cursor(upper, 1), None);
    let rows = f.sink.rows.lock();
    assert!(rows.written.is_empty() && rows.fed.is_empty());
}

#[test]
fn a_batch_behind_its_engines_removal_is_passed_over_at_every_rank() {
    let f = Ranked::new();
    let upper = f.upper();
    let store = |hash| Data::Stored(wide_store(hash, 16));
    assert_eq!(f.admit(0, 1, store(1)), BatchOutcome::Applied);
    assert_eq!(f.admit(1, 1, store(2)), BatchOutcome::Applied);
    f.sink.removed(f.lower);
    for rank in [1, 0] {
        assert_eq!(f.admit(rank, 2, store(3)), BatchOutcome::Skipped);
        assert_eq!(f.blocks(upper), (0, 0), "rank {rank}");
        assert_eq!(f.sink.cursor(f.lower, rank), None, "rank {rank}");
        let rows = f.sink.rows.lock();
        let nothing = rows.written.is_empty() && rows.fed.is_empty();
        assert!(nothing, "rank {rank}: a row is kept for the stream");
    }
}

#[test]
fn a_reconnect_reaches_every_rank() {
    let f = Ranked::new();
    let upper = f.upper();
    assert_eq!(
        f.admit(1, 7, Data::Stored(wide_store(1, 16))),
        BatchOutcome::Applied
    );
    f.sink.reconnected(f.lower);
    assert_eq!(
        f.sink.admit(f.lower, 1, facts(6), &batch([])),
        BatchOutcome::Applied
    );
    assert_eq!(f.blocks(upper), (0, 0));
}

#[test]
fn the_admission_state_is_the_routed_rows() {
    let f = Ranked::new();
    let upper = f.upper();
    let shown = batch([
        Data::Stored(main_store(1, 0)),
        Data::Stored(window_store(&[1], 2, false)),
    ]);
    assert_eq!(
        f.sink.admit(f.lower, 1, facts(1), &shown),
        BatchOutcome::Applied
    );
    assert_eq!(
        f.admit(0, 1, Data::Stored(stored(1))),
        BatchOutcome::Applied
    );
    assert_eq!(f.blocks(upper), (1, 1));
    let removal = || Data::Removed(group_removal(&[1], 2));
    assert_eq!(f.admit(1, 2, removal()), BatchOutcome::Applied);
    assert_eq!(f.admit(0, 2, removal()), BatchOutcome::Applied);
    assert_eq!(f.blocks(upper), (0, 1));
}

#[test]
fn a_ranks_row_the_stream_feeds_first_begins_from_nothing() {
    let f = Ranked::new();
    let upper = f.upper();
    let other = KvAdapter::new(Arc::clone(&f.tables));
    open_feed(&other, upper);
    let before = batch([Data::Stored(wide_store(1, 16))]);
    assert_eq!(
        other.admit(upper, 1, facts(7), &before),
        BatchOutcome::Applied
    );
    assert_eq!(f.blocks(upper), (0, 1));
    assert_eq!(
        f.admit(1, 3, Data::Stored(wide_store(2, 16))),
        BatchOutcome::Applied
    );
    assert_eq!(f.blocks(upper), (0, 1));
    let applied = f.sink.cursor(f.lower, 1).map(|cursor| cursor.applied);
    assert_eq!(applied, Some(3));
}

#[test]
fn a_row_that_moves_to_another_engine_is_its_new_streams() {
    let f = Ranked::new();
    let upper = f.upper();
    let store = |hash| Data::Stored(wide_store(hash, 16));
    assert_eq!(f.admit(1, 5, store(1)), BatchOutcome::Applied);
    assert_eq!(f.blocks(upper), (0, 1));

    let other = f.other(OTHER);
    let moved = f.write(rank_facts(UPPER, OTHER, 1));
    assert_eq!(moved, upper);
    assert_eq!(f.admit(1, 6, store(2)), BatchOutcome::Skipped);

    assert_eq!(
        f.sink.admit(other, 1, facts(2), &batch([store(3)])),
        BatchOutcome::Applied
    );
    assert_eq!(f.tables.indexed_blocks(upper, 1), 1);
    let applied = f.sink.cursor(other, 1).map(|cursor| cursor.applied);
    assert_eq!(applied, Some(2));

    f.sink.removed(f.lower);
    assert_eq!(f.tables.indexed_blocks(upper, 1), 1);
    f.sink.resync(other, None, ResyncReason::OutOfRange);
    assert_eq!(f.tables.indexed_blocks(upper, 1), 0);
}

#[test]
fn a_feeds_row_that_becomes_another_engines_rank_leaves_its_own_stream() {
    let f = Ranked::new();
    let own = f.other(OTHER);
    let third = f.write(rank_facts(THIRD, URL, 2));
    let store = |hash| Data::Stored(wide_store(hash, 16));
    let late = |rank, sequence, hash| {
        let one = batch([store(hash)]);
        f.sink.admit(own, rank, facts(sequence), &one)
    };
    assert_eq!(late(0, 5, 1), BatchOutcome::Applied);
    assert_eq!(f.admit(2, 5, store(9)), BatchOutcome::Applied);
    let thirds = || f.tables.indexed_blocks(third, 2);
    assert_eq!(thirds(), 1);

    let moved = f.write(rank_facts(OTHER, URL, 1));
    assert_eq!(moved, own);
    assert_eq!(late(2, 4, 7), BatchOutcome::Skipped);
    assert_eq!(f.admit(1, 2, store(2)), BatchOutcome::Applied);
    assert_eq!(f.tables.indexed_blocks(own, 1), 1);
    assert_eq!(late(0, 6, 3), BatchOutcome::Skipped);
    assert_eq!(late(2, 4, 8), BatchOutcome::Skipped);
    assert_eq!(thirds(), 1);

    let fourth = f.write(rank_facts(FOURTH, OTHER, 1));
    let back = f.write(rank_facts(OTHER, OTHER, 0));
    assert_eq!(back, own);
    assert_eq!(late(1, 1, 4), BatchOutcome::Skipped);
    assert_eq!(f.tables.indexed_blocks(fourth, 1), 0);

    f.sink.removed(own);
    assert_eq!(thirds(), 1);
    f.sink.removed(f.lower);
    assert_eq!(thirds(), 0);
}

#[test]
fn a_ranks_row_stays_with_the_stream_that_took_it_first() {
    let f = Ranked::new();
    let upper = f.upper();
    let third = f.write(rank_facts(THIRD, URL, 2));
    let beside = f.beside();
    for (rank, row) in [(1, upper), (2, third)] {
        assert_eq!(f.sink.routed(f.lower, rank), Some(row));
        assert_eq!(f.sink.routed(beside, rank), Some(row));
    }
    let first = |sequence, hash| f.sink.admit(f.lower, 1, facts(sequence), &wide(hash, 16));
    let other = |sequence, hash| f.sink.admit(beside, 1, facts(sequence), &wide(hash, 16));
    let blocks = || f.tables.indexed_blocks(upper, 1);

    assert_eq!(first(10, 1), BatchOutcome::Applied);
    assert_eq!(other(10, 2), BatchOutcome::Skipped);
    assert_eq!(blocks(), 1);
    assert_eq!(first(11, 3), BatchOutcome::Applied);
    assert_eq!(other(11, 4), BatchOutcome::Skipped);
    assert_eq!((blocks(), f.stream_of(upper)), (2, Some((f.lower, 1))));
    assert_eq!(first(10, 5), BatchOutcome::Skipped);
    let applied = f.sink.cursor(f.lower, 1).map(|cursor| cursor.applied);
    assert_eq!((blocks(), applied), (2, Some(11)));
    let second = |stream, hash| f.sink.admit(stream, 2, facts(1), &wide(hash, 16));
    assert_eq!(second(beside, 6), BatchOutcome::Applied);
    assert_eq!(second(f.lower, 7), BatchOutcome::Skipped);
    assert_eq!(f.stream_of(third), Some((beside, 1)));

    f.sink.removed(f.lower);
    assert_eq!((blocks(), f.stream_of(upper)), (0, None));
    assert_eq!(other(20, 8), BatchOutcome::Applied);
    assert_eq!(other(21, 9), BatchOutcome::Applied);
    assert_eq!((blocks(), f.stream_of(upper)), (2, Some((beside, 2))));
    assert_eq!(f.tables.indexed_blocks(third, 2), 1);
}

#[test]
fn a_ranks_row_leaves_a_stream_whose_own_row_stands_above_rank_0() {
    let f = Ranked::new();
    let upper = f.upper();
    let beside = f.beside();
    let first = |sequence, hash| f.sink.admit(f.lower, 1, facts(sequence), &wide(hash, 16));
    let other = |sequence, hash| f.sink.admit(beside, 1, facts(sequence), &wide(hash, 16));
    let blocks = || f.tables.indexed_blocks(upper, 1);
    assert_eq!(first(10, 1), BatchOutcome::Applied);
    assert_eq!(first(11, 2), BatchOutcome::Applied);
    assert_eq!(blocks(), 2);

    assert_eq!(f.write(rank_facts(URL, URL, 2)), f.lower);
    assert_eq!(f.sink.routed(f.lower, 1), None);
    assert_eq!(other(20, 3), BatchOutcome::Applied);
    assert_eq!((blocks(), f.stream_of(upper)), (1, Some((beside, 1))));
    let cursor = f.sink.cursor(beside, 1).expect("the row's cursor");
    let read = (cursor.applied, cursor.replay_pending, cursor.degraded);
    assert_eq!(read, (20, false, false));
    assert_eq!(first(12, 4), BatchOutcome::Skipped);
    assert_eq!(blocks(), 1);
}

#[test]
fn a_ranks_row_leaves_a_stream_the_holder_routes_to_another_row() {
    let f = Ranked::new();
    let upper = f.upper();
    let beside = f.beside();
    let first = f.sink.admit(f.lower, 1, facts(10), &wide(1, 16));
    assert_eq!(first, BatchOutcome::Applied);

    let fourth = f.write(rank_facts(FOURTH, OTHER, 1));
    assert_eq!(f.write(rank_facts(URL, OTHER, 0)), f.lower);
    assert_eq!(f.sink.routed(f.lower, 1), Some(fourth));
    assert_eq!(f.sink.routed(beside, 1), Some(upper));

    let other = f.sink.admit(beside, 1, facts(20), &wide(2, 16));
    assert_eq!(other, BatchOutcome::Applied);
    let blocks = f.tables.indexed_blocks(upper, 1);
    assert_eq!((blocks, f.stream_of(upper)), (1, Some((beside, 1))));
}

#[test]
fn a_ranks_row_leaves_a_stream_whose_own_row_another_stream_took() {
    let f = Ranked::new();
    let upper = f.upper();
    let beside = f.beside();
    let first = |sequence, hash| f.sink.admit(f.lower, 1, facts(sequence), &wide(hash, 16));
    let other = |rank, hash| f.sink.admit(beside, rank, facts(20), &wide(hash, 16));
    assert_eq!(first(10, 1), BatchOutcome::Applied);

    assert_eq!(f.write(rank_facts(URL, URL, 2)), f.lower);
    assert_eq!(other(2, 2), BatchOutcome::Applied);
    assert_eq!(f.write(rank_facts(URL, URL, 0)), f.lower);
    assert_eq!(f.sink.routed(f.lower, 1), Some(upper));
    assert_eq!(f.stream_of(f.lower), Some((beside, 1)));

    assert_eq!(first(11, 3), BatchOutcome::Skipped);
    assert_eq!(other(1, 4), BatchOutcome::Applied);
    let blocks = f.tables.indexed_blocks(upper, 1);
    assert_eq!((blocks, f.stream_of(upper)), (1, Some((beside, 2))));
}

#[test]
fn a_batch_behind_its_streams_last_removal_takes_no_row_and_another_stream_does() {
    let f = Ranked::new();
    let upper = f.upper();
    let beside = f.beside();
    let blocks = || f.tables.indexed_blocks(upper, 1);
    let first = f.sink.admit(f.lower, 1, facts(10), &wide(1, 16));
    assert_eq!(first, BatchOutcome::Applied);
    f.sink.removed(f.lower);
    assert_eq!((blocks(), f.stream_of(upper)), (0, None));
    assert_eq!(f.sink.routed(f.lower, 1), Some(upper));
    assert!(f.sink.applied(f.lower, (upper, 1)).is_none());
    assert_eq!(f.stream_of(upper), None);

    let other = f.sink.admit(beside, 1, facts(30), &wide(3, 16));
    assert_eq!(other, BatchOutcome::Applied);
    assert_eq!((blocks(), f.stream_of(upper)), (1, Some((beside, 1))));
}

#[test]
fn a_ticket_from_before_the_row_was_laid_again_opens_nothing() {
    let f = Ranked::new();
    let row = f.write(rank_facts(OTHER, OTHER, 0));
    let worker = f
        .host
        .objects
        .registry()
        .get_by_url(OTHER)
        .expect("the other engine's object");
    let ticket = f.host.enroll(&worker, MODEL);
    assert_eq!(ticket, Ok(row));

    let moved = f.write(rank_facts(OTHER, URL, 1));
    assert_eq!(moved, row);
    let store = Data::Stored(wide_store(1, 16));
    assert_eq!(f.admit(1, 2, store), BatchOutcome::Applied);
    assert_eq!(f.tables.indexed_blocks(row, 1), 1);

    assert!(f.host.open(ticket, &worker, MODEL).is_none());
    assert_eq!(f.tables.indexed_blocks(row, 1), 1);
}

#[test]
fn a_row_its_leaving_stream_still_clears_is_passed_over() {
    let f = Ranked::new();
    let upper = f.upper();
    let store = |hash| Data::Stored(wide_store(hash, 16));
    assert_eq!(f.admit(1, 5, store(1)), BatchOutcome::Applied);
    let other = f.other(OTHER);
    let moved = f.write(rank_facts(UPPER, OTHER, 1));
    assert_eq!(moved, upper);
    let late = |sequence, hash| {
        let one = batch([store(hash)]);
        f.sink.admit(other, 1, facts(sequence), &one)
    };

    f.sink
        .rows
        .lock()
        .written
        .get_mut(&upper)
        .expect("the row's entry")
        .leaving = true;
    assert_eq!(late(2, 2), BatchOutcome::Skipped);
    assert_eq!(f.tables.indexed_blocks(upper, 1), 1);

    f.sink.removed(f.lower);
    assert_eq!(f.tables.indexed_blocks(upper, 1), 0);
    assert_eq!(late(3, 3), BatchOutcome::Applied);
    assert_eq!(f.tables.indexed_blocks(upper, 1), 1);
    let rows = f.sink.rows.lock();
    let stream = rows.written.get(&upper).map(|written| written.stream);
    assert_eq!(stream, Some(other));
    assert_eq!(rows.fed.get(&other), Some(&vec![upper]));
    assert_eq!(rows.fed.get(&f.lower), None);
}

#[test]
fn a_feed_opened_under_a_leaving_stream_begins_its_row_behind_the_clear() {
    let f = Ranked::new();
    let upper = f.upper();
    let store = |hash| Data::Stored(wide_store(hash, 16));
    assert_eq!(f.admit(1, 5, store(1)), BatchOutcome::Applied);
    assert_eq!(f.write(rank_facts(UPPER, UPPER, 0)), upper);
    let worker = f
        .host
        .objects
        .registry()
        .get_by_url(UPPER)
        .expect("the row's object");
    let ticket = f.host.enroll(&worker, MODEL);
    let state = {
        let rows = f.sink.rows.lock();
        let written = rows.written.get(&upper).expect("the row's entry");
        Arc::clone(&written.applied)
    };
    let marked = || mark_of(&f.sink, upper)?.then_some(());
    let (waited, woke, fed) = std::thread::scope(|scope| {
        let held = state.lock();
        let removal = scope.spawn(|| f.sink.removed(f.lower));
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        while marked().is_none() && std::time::Instant::now() < deadline {
            std::thread::yield_now();
        }
        let opening = scope.spawn(|| f.host.open(ticket, &worker, MODEL));
        let waited = parked(&f.sink, &[&opening]);
        drop(held);
        removal.join().expect("the removal ends");
        let woke = woken(&f.sink, upper, &opening);
        (waited, woke, opening.join().expect("the opening ends"))
    });
    assert!(waited, "the opening waited on the leaving stream's mark");
    assert!(woke, "the removal's end woke the opening");
    let (sink, row) = fed.expect("the row's feed");
    assert_eq!(row, upper);
    assert_eq!(f.tables.indexed_blocks(upper, 0), 0);
    let own = batch([store(2)]);
    assert_eq!(sink.admit(upper, 0, facts(1), &own), BatchOutcome::Applied);
    assert_eq!(f.tables.indexed_blocks(upper, 0), 1);
    let rows = f.sink.rows.lock();
    let stream = rows.written.get(&upper).map(|written| written.stream);
    assert_eq!(stream, Some(upper));
    assert!(rows.fed.is_empty());
}

#[test]
fn a_removal_that_leaves_a_feed_open_takes_nothing() {
    let f = Ranked::new();
    let store = |hash| Data::Stored(wide_store(hash, 16));
    let mut cut = f.host.objects.checkpoint(&f.store);
    let moved = cut.rows.iter_mut().find(|row| row.id == f.lower);
    moved.expect("the row").facts = rank_facts(OTHER, OTHER, 0);
    assert!(f.host.objects.watch_from(&f.store, cut));
    let registry = f.host.objects.registry();
    assert!(registry.get_by_url(URL).is_none(), "the first address");
    let second = registry.get_by_url(OTHER).expect("the second's object");
    let ticket = f.host.enroll(&second, MODEL);
    assert_eq!(ticket, Ok(f.lower));
    assert!(f.host.open(ticket, &second, MODEL).is_some());
    assert_eq!(f.admit(0, 1, store(1)), BatchOutcome::Applied);

    f.sink.removed(f.lower);
    assert_eq!(f.tables.indexed_blocks(f.lower, 0), 1);
    assert_eq!(f.admit(0, 2, store(2)), BatchOutcome::Applied);
    assert_eq!(f.tables.indexed_blocks(f.lower, 0), 2);

    f.sink.removed(f.lower);
    assert_eq!(f.tables.indexed_blocks(f.lower, 0), 0);
    assert_eq!(f.admit(0, 3, store(3)), BatchOutcome::Skipped);
    let rows = f.sink.rows.lock();
    assert!(rows.written.is_empty() && rows.fed.is_empty());
}

#[test]
fn a_feeds_opening_releases_the_rank_rows_its_stream_reaches_no_longer() {
    let f = Ranked::new();
    let upper = f.upper();
    let store = |hash| Data::Stored(wide_store(hash, 16));
    assert_eq!(f.admit(0, 1, store(1)), BatchOutcome::Applied);
    assert_eq!(f.admit(1, 1, store(2)), BatchOutcome::Applied);
    assert_eq!(f.blocks(upper), (1, 1));
    f.cut_to(OTHER);
    assert_eq!(f.sink.routed(f.lower, 1), None, "the second has no rank 1");
    assert_eq!(f.tables.indexed_blocks(upper, 1), 1, "the cut leaves it");

    f.open_at(OTHER);
    assert_eq!(f.tables.indexed_blocks(upper, 1), 0);
    {
        let rows = f.sink.rows.lock();
        assert!(!rows.written.contains_key(&upper));
        assert!(rows.fed.get(&f.lower).is_none_or(Vec::is_empty));
    }
    assert_eq!(f.admit(0, 2, store(3)), BatchOutcome::Applied);
    assert_eq!(f.sink.held(f.lower), 1);

    f.sink.removed(f.lower);
    assert_eq!(f.tables.indexed_blocks(f.lower, 0), 1);
    assert_eq!(f.admit(0, 3, store(4)), BatchOutcome::Applied);
    f.sink.removed(f.lower);
    assert_eq!(f.blocks(upper), (0, 0));
}

#[test]
fn an_opening_counts_no_feed_through_its_release_of_other_rows() {
    let f = Ranked::new();
    let upper = f.upper();
    let store = |hash| Data::Stored(wide_store(hash, 16));
    assert_eq!(f.admit(0, 1, store(1)), BatchOutcome::Applied);
    assert_eq!(f.admit(1, 1, store(2)), BatchOutcome::Applied);
    f.cut_to(OTHER);
    let record = || {
        let feed = f.feed();
        (feed.open.load(Ordering::Relaxed), feed.url.to_string())
    };
    let opening = || f.open_at(OTHER);
    let through = at_its_clear(&f.tables, upper, 1, 2, opening, || {
        mark_of(&f.sink, upper)?.then(record)
    });
    assert_eq!(through, (1, URL.to_owned()), "the first address's feed");
    assert_eq!(record(), (2, OTHER.to_owned()));
    assert_eq!(f.tables.indexed_blocks(upper, 1), 0);
}

#[test]
fn an_earlier_feeds_removal_through_an_openings_release_is_the_rows_last() {
    let f = Ranked::new();
    let upper = f.upper();
    let store = |hash| Data::Stored(wide_store(hash, 16));
    assert_eq!(f.admit(1, 1, store(1)), BatchOutcome::Applied);
    f.cut_to(OTHER);
    assert_eq!(f.admit(0, 1, store(2)), BatchOutcome::Applied);
    assert_eq!(f.tables.indexed_blocks(f.lower, 0), 1);
    let opening = || f.open_at(OTHER);
    let through = at_its_clear(&f.tables, upper, 1, 2, opening, || {
        mark_of(&f.sink, upper)?.then(|| {
            f.sink.removed(f.lower);
            let taken = f.sink.feeds.lock().is_empty();
            (taken, f.tables.indexed_blocks(f.lower, 0))
        })
    });
    assert_eq!(through, (true, 0), "the record is taken, the row cleared");
    assert_eq!(f.feed().open.load(Ordering::Relaxed), 1);
    assert_eq!(f.stream_of(f.lower), Some((f.lower, 0)));
    assert_eq!(mark_of(&f.sink, f.lower), Some(false));
    assert_eq!(f.admit(0, 1, store(3)), BatchOutcome::Applied);
    assert_eq!(f.blocks(upper), (1, 0));
}

#[test]
fn an_opening_releases_once_and_leaves_the_rows_the_holder_moves_since() {
    let f = Ranked::new();
    let upper = f.upper();
    let store = |hash| Data::Stored(wide_store(hash, 16));
    assert_eq!(f.admit(1, 1, store(1)), BatchOutcome::Applied);
    f.cut_to(OTHER);
    let kept = f.write(rank_facts(FOURTH, OTHER, 1));
    assert_eq!(f.admit(1, 1, store(2)), BatchOutcome::Applied);
    let asked = AtomicU32::new(0);
    let opening = || {
        let stands = || {
            asked.fetch_add(1, Ordering::Relaxed);
            true
        };
        assert_eq!(f.sink.begin(f.lower, (MODEL, OTHER), stands), Ok(()));
    };
    let (moved, since, taken, gone) = at_its_clear(&f.tables, upper, 1, 2, opening, || {
        mark_of(&f.sink, upper)?.then(|| {
            let moved = f.write(rank_facts(FOURTH, FOURTH, 1));
            let since = f.write(rank_facts(FIFTH, OTHER, 1));
            let taken = f.admit(1, 1, store(3));
            (moved, since, taken, f.write(rank_facts(FIFTH, FIFTH, 1)))
        })
    });
    assert_eq!((moved, gone), (kept, since));
    assert_eq!(taken, BatchOutcome::Applied);
    assert_eq!(asked.load(Ordering::Relaxed), 2, "once a call");
    assert_eq!(f.feed().open.load(Ordering::Relaxed), 2);
    assert_eq!(f.tables.indexed_blocks(upper, 1), 0, "the one release");
    let rows = f.sink.rows.lock();
    for row in [kept, since] {
        assert_eq!(f.tables.indexed_blocks(row, 1), 0, "it begins anew");
        let written = rows.written.get(&row);
        let written = written.map(|written| (written.stream, written.leaving));
        assert_eq!(written, Some((f.lower, false)));
    }
    assert_eq!(rows.fed.get(&f.lower), Some(&vec![kept, since]));
}

#[test]
fn an_opening_claims_its_row_ahead_of_its_release_of_other_rows() {
    let f = Ranked::new();
    let upper = f.upper();
    let beside = f.beside();
    let third = f.write(rank_facts(THIRD, URL, 2));
    let store = |hash| Data::Stored(wide_store(hash, 16));
    assert_eq!(f.admit(1, 1, store(1)), BatchOutcome::Applied);
    assert_eq!(f.admit(2, 1, store(2)), BatchOutcome::Applied);
    let other = |rank, hash| f.sink.admit(beside, rank, facts(20), &wide(hash, 16));

    assert_eq!(f.write(rank_facts(THIRD, OTHER, 2)), third);
    assert_eq!(f.write(rank_facts(URL, URL, 2)), f.lower);
    assert_eq!(other(2, 3), BatchOutcome::Applied);
    assert_eq!(f.write(rank_facts(URL, URL, 0)), f.lower);
    assert_eq!(f.stream_of(f.lower), Some((beside, 1)));

    let opening = || assert_eq!(f.sink.begin(f.lower, (MODEL, URL), || true), Ok(()));
    let through = at_its_clear(&f.tables, third, 2, 2, opening, || {
        mark_of(&f.sink, third)?.then(|| other(1, 4))
    });
    assert_eq!(through, BatchOutcome::Skipped);
    assert_eq!(f.tables.indexed_blocks(upper, 1), 0, "it begins anew");
    assert_eq!(f.stream_of(upper), Some((f.lower, 1)));
    assert_eq!(f.stream_of(f.lower), Some((f.lower, 1)));
    assert!(!f.sink.rows.lock().written.contains_key(&third));
    assert_eq!(f.feed().open.load(Ordering::Relaxed), 2);
}

#[test]
fn an_openings_second_call_waits_out_a_mark_on_its_row() {
    let f = Ranked::new();
    let upper = f.upper();
    let store = |hash| Data::Stored(wide_store(hash, 16));
    assert_eq!(f.admit(1, 1, store(1)), BatchOutcome::Applied);
    f.cut_to(OTHER);
    assert_eq!(f.admit(0, 1, store(2)), BatchOutcome::Applied);
    let (sink, tables, lower) = (&f.sink, &f.tables, f.lower);
    let (waited, woke, begun) = std::thread::scope(|scope| {
        let hold = move |row: WorkerId, rank: u16| {
            let (entered, at_body) = mpsc::channel();
            let (release, held) = mpsc::channel::<()>();
            scope.spawn(move || {
                let outcome = tables.admit_through(row, rank, facts(2), &mut |_| {
                    entered.send(()).expect("the case waits for the body");
                    let _ = held.recv();
                });
                assert_eq!(outcome, BatchOutcome::Applied);
            });
            at_body.recv().expect("the body holds the lane");
            release
        };
        let (rank_one, own) = (hold(upper, 1), hold(lower, 0));
        let opening = scope.spawn(|| sink.begin(lower, (MODEL, OTHER), || true));
        let inside = within(|| mark_of(sink, upper) == Some(true));
        let removal = scope.spawn(|| sink.removed(lower));
        let marked = within(|| mark_of(sink, lower) == Some(true));
        drop(rank_one);
        let waited = inside && marked && parked(sink, &[&opening]);
        drop(own);
        removal.join().expect("the removal ends");
        let woke = woken(sink, lower, &opening);
        (waited, woke, opening.join().expect("the opening ends"))
    });
    assert!(waited, "the second call waited on the removal's mark");
    assert!(woke, "the second call ended inside its bound");
    assert_eq!(begun, Ok(()));
    assert_eq!(f.feed().open.load(Ordering::Relaxed), 1);
    assert_eq!(f.stream_of(lower), Some((lower, 0)));
    assert_eq!(f.blocks(upper), (0, 0));
    assert!(f.sink.cursor(lower, 0).is_none());
}

#[test]
fn two_feeds_of_one_address_keep_their_rank_rows() {
    let f = Ranked::new();
    let upper = f.upper();
    let store = |hash| Data::Stored(wide_store(hash, 16));
    assert_eq!(f.admit(1, 1, store(1)), BatchOutcome::Applied);
    f.open_at(URL);
    assert_eq!(f.tables.indexed_blocks(upper, 1), 0);
    assert_eq!(f.sink.rows.lock().fed.get(&f.lower), Some(&vec![upper]));

    f.sink.removed(f.lower);
    assert_eq!(f.admit(1, 2, store(2)), BatchOutcome::Applied);
    assert_eq!(f.tables.indexed_blocks(upper, 1), 1);
    f.sink.removed(f.lower);
    assert_eq!(f.tables.indexed_blocks(upper, 1), 0);
}

#[test]
fn a_released_row_laid_again_as_a_rank_of_the_engine_begins_from_nothing() {
    let f = Ranked::new();
    let upper = f.upper();
    let store = |hash| Data::Stored(wide_store(hash, 16));
    assert_eq!(f.admit(1, 1, store(1)), BatchOutcome::Applied);
    f.cut_to(OTHER);
    f.open_at(OTHER);
    assert!(!f.sink.rows.lock().written.contains_key(&upper));

    assert_eq!(f.write(rank_facts(UPPER, OTHER, 1)), upper);
    assert_eq!(f.sink.routed(f.lower, 1), Some(upper));
    assert_eq!(f.admit(1, 2, store(2)), BatchOutcome::Applied);
    assert_eq!(f.tables.indexed_blocks(upper, 1), 1);
    assert_eq!(f.sink.rows.lock().fed.get(&f.lower), Some(&vec![upper]));
}

#[test]
fn an_opening_keeps_its_engines_rank_row_and_releases_the_other() {
    let f = Ranked::new();
    let upper = f.upper();
    let store = |hash| Data::Stored(wide_store(hash, 16));
    assert_eq!(f.admit(1, 1, store(1)), BatchOutcome::Applied);
    f.cut_to(OTHER);
    let second = f.write(rank_facts(FOURTH, OTHER, 1));
    assert_eq!(f.sink.routed(f.lower, 1), Some(second));
    assert_eq!(f.admit(1, 2, store(2)), BatchOutcome::Applied);
    let both = vec![upper, second];
    assert_eq!(f.sink.rows.lock().fed.get(&f.lower), Some(&both));

    f.open_at(OTHER);
    assert_eq!(f.tables.indexed_blocks(upper, 1), 0);
    assert_eq!(f.tables.indexed_blocks(second, 1), 0, "it begins anew");
    let rows = f.sink.rows.lock();
    assert!(!rows.written.contains_key(&upper));
    assert_eq!(rows.fed.get(&f.lower), Some(&vec![second]));
}

#[test]
fn a_row_laid_again_under_another_engine_releases_its_rank_rows() {
    let f = Ranked::new();
    let upper = f.upper();
    let store = |hash| Data::Stored(wide_store(hash, 16));
    assert_eq!(f.admit(1, 1, store(1)), BatchOutcome::Applied);
    assert_eq!(f.write(rank_facts(URL, OTHER, 0)), f.lower);
    assert_eq!(f.sink.routed(f.lower, 1), None, "the engine has no rank 1");
    assert_eq!(f.tables.indexed_blocks(upper, 1), 1, "the write leaves it");

    f.open_at(URL);
    assert_eq!(f.tables.indexed_blocks(upper, 1), 0);
    assert!(!f.sink.rows.lock().written.contains_key(&upper));
}

#[test]
fn a_stale_route_takes_no_open_feeds_own_row() {
    let f = Ranked::new();
    let upper = f.upper();
    let store = |hash| Data::Stored(wide_store(hash, 16));
    assert_eq!(f.admit(1, 5, store(1)), BatchOutcome::Applied);
    assert_eq!(f.other(UPPER), upper);

    assert!(f.sink.applied(f.lower, (upper, 1)).is_none());
    let own = batch([store(2)]);
    assert_eq!(
        f.sink.admit(upper, 0, facts(1), &own),
        BatchOutcome::Applied
    );
    assert_eq!(f.tables.indexed_blocks(upper, 0), 1);
}

#[test]
fn a_feeds_open_asks_the_holder_in_the_hold_that_writes_its_row() {
    let f = Fixture::single(Some(BLOCK_SIZE));
    let sink = &f.sink;
    let asked = AtomicU32::new(0);
    let held = sink.begin(f.row, (MODEL, URL), || {
        asked.fetch_add(1, Ordering::Relaxed);
        sink.rows.try_lock().is_none()
    });
    assert_eq!(held, Ok(()));
    assert_eq!(asked.load(Ordering::Relaxed), 1, "once: nothing to release");
    {
        let rows = sink.rows.lock();
        let begun = rows.written.get(&f.row).expect("the row's entry");
        assert_eq!((begun.stream, begun.leaving), (f.row, false));
    }
    // Two openings were counted above, the fixture's and this case's, so the row's second removal
    // is its last.
    sink.removed(f.row);
    sink.removed(f.row);
    assert_eq!(
        sink.begin(f.row, (MODEL, URL), || false),
        Err(SkipReason::NoRow)
    );
    assert!(sink.rows.lock().written.is_empty());
    assert!(sink.feeds.lock().is_empty());
}

/// The tables' own lock is the probe: a clear takes its row lane's lock, which a batch body holds
/// until `seen` answers, so the step cannot pass its clear before then.
fn at_its_clear<T>(
    tables: &KvTables,
    row: WorkerId,
    rank: u16,
    sequence: u64,
    step: impl FnOnce() + Send,
    seen: impl Fn() -> Option<T>,
) -> T {
    let (entered, at_body) = mpsc::channel();
    let (release, held) = mpsc::channel::<()>();
    std::thread::scope(|scope| {
        // Owned by this scope, so a panic in `seen` drops it and lets the body go.
        let release = release;
        scope.spawn(move || {
            let outcome = tables.admit_through(row, rank, facts(sequence), &mut |_| {
                entered.send(()).expect("the case waits for the body");
                let _ = held.recv();
            });
            assert_eq!(outcome, BatchOutcome::Applied);
        });
        at_body.recv().expect("the body holds the lane");
        let stepping = scope.spawn(step);
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        let read = loop {
            if let Some(read) = seen() {
                break Some(read);
            }
            if std::time::Instant::now() >= deadline {
                break None;
            }
            std::thread::yield_now();
        };
        // The body is let go before any failure is said, so a case that
        // fails ends: no thread of it waits on the lane.
        release.send(()).expect("the body waits");
        stepping.join().expect("the step ends");
        read.expect("the step never showed what the case waits for")
    })
}

#[test]
fn a_claimed_rows_first_clear_runs_in_the_hold_that_writes_its_entry() {
    let f = Ranked::new();
    let row = f.upper();
    let (sink, tables, lower) = (&f.sink, &f.tables, f.lower);
    // If the list is held, look again after a wait long against a claim's own hold, since a clear
    // inside the hold still holds the list then.
    let held_at_its_clear = |stream: WorkerId| {
        let Some(rows) = sink.rows.try_lock() else {
            std::thread::sleep(std::time::Duration::from_millis(20));
            return Some(sink.rows.try_lock().is_none());
        };
        let written = rows.written.get(&row);
        let wrote = written.is_some_and(|written| written.stream == stream);
        wrote.then_some(false)
    };

    let take = || assert!(sink.take(lower, (row, 1)).is_some());
    let held = at_its_clear(tables, row, 1, 1, take, || held_at_its_clear(lower));
    assert!(held, "a take's clear runs in the hold of its claim");
    assert_eq!(f.write(rank_facts(UPPER, UPPER, 0)), row);
    let begin = || assert_eq!(sink.begin(row, (MODEL, URL), || true), Ok(()));
    let held = at_its_clear(tables, row, 0, 1, begin, || held_at_its_clear(row));
    assert!(held, "a begin's clear runs in the hold of its claim");

    let marked = || {
        let rows = sink.rows.try_lock()?;
        let leaving = rows
            .written
            .get(&row)
            .is_some_and(|written| written.leaving);
        leaving.then_some(())
    };
    at_its_clear(tables, row, 0, 1, || sink.removed(row), marked);
}

#[test]
fn a_released_row_bears_its_mark_while_its_clear_runs() {
    let f = Ranked::new();
    let upper = f.upper();
    let store = |hash| Data::Stored(wide_store(hash, 16));
    assert_eq!(f.admit(1, 1, store(1)), BatchOutcome::Applied);
    f.cut_to(OTHER);
    let (sink, lower) = (&f.sink, f.lower);
    let marked = || {
        let rows = sink.rows.try_lock()?;
        let leaving = rows
            .written
            .get(&upper)
            .is_some_and(|written| written.leaving);
        leaving.then_some(())
    };
    let begin = || assert_eq!(sink.begin(lower, (MODEL, OTHER), || true), Ok(()));
    at_its_clear(&f.tables, upper, 1, 2, begin, marked);
    assert!(!sink.rows.lock().written.contains_key(&upper));
    assert_eq!(f.tables.indexed_blocks(upper, 1), 0);
}

#[test]
fn a_batch_that_took_a_rows_state_ahead_of_its_release_stores_nothing() {
    let f = Ranked::new();
    let upper = f.upper();
    let store = |hash| Data::Stored(wide_store(hash, 16));
    assert_eq!(f.admit(0, 1, store(1)), BatchOutcome::Applied);
    assert_eq!(f.admit(1, 1, store(2)), BatchOutcome::Applied);
    let feed = f.feed();
    let state = f.sink.applied(f.lower, (upper, 1));
    let state = state.expect("the row's state");
    f.cut_to(OTHER);
    f.open_at(OTHER);
    assert_eq!(f.tables.indexed_blocks(upper, 1), 0);
    let held = f.sink.held(f.lower);

    let (late, place) = (batch([store(3)]), (upper, 1));
    let outcome = f
        .sink
        .admit_under(f.lower, place, &feed, state, facts(2), &late);
    assert_eq!(outcome, BatchOutcome::Skipped);
    assert_eq!(f.tables.indexed_blocks(upper, 1), 0);
    assert!(!f.sink.rows.lock().written.contains_key(&upper));
    assert_eq!(f.sink.held(f.lower), held);
}

#[test]
fn a_batch_that_took_its_rows_state_ahead_of_its_removal_stores_nothing() {
    let f = Ranked::new();
    let store = |hash| Data::Stored(wide_store(hash, 16));
    assert_eq!(f.admit(0, 1, store(1)), BatchOutcome::Applied);
    let feed = f.feed();
    let state = f.sink.applied(f.lower, (f.lower, 0));
    let state = state.expect("the row's state");
    f.sink.removed(f.lower);
    assert_eq!(f.tables.indexed_blocks(f.lower, 0), 0);

    let (late, place) = (batch([store(2)]), (f.lower, 0));
    let outcome = f
        .sink
        .admit_under(f.lower, place, &feed, state, facts(2), &late);
    assert_eq!(outcome, BatchOutcome::Skipped);
    assert_eq!(f.tables.indexed_blocks(f.lower, 0), 0);
    assert!(!f.sink.rows.lock().written.contains_key(&f.lower));
    assert_eq!(f.sink.held(f.lower), 0);
}

#[test]
fn a_batch_that_reads_a_leaving_rows_mark_stores_nothing() {
    let f = Ranked::new();
    let upper = f.upper();
    let store = |hash| Data::Stored(wide_store(hash, 16));
    assert_eq!(f.admit(1, 1, store(1)), BatchOutcome::Applied);
    let feed = f.feed();
    f.cut_to(OTHER);
    let (sink, lower) = (&f.sink, f.lower);
    let marked = || {
        let leaving = sink.rows.try_lock()?.written.get(&upper)?.leaving;
        leaving.then(|| sink.applied(lower, (upper, 1)))
    };
    let begin = || assert_eq!(sink.begin(lower, (MODEL, OTHER), || true), Ok(()));
    let state = at_its_clear(&f.tables, upper, 1, 2, begin, marked);
    let state = state.expect("the stream's batch gets the mark's state");
    assert!(state.lock().released, "the mark's state is released");

    let late = batch([store(2)]);
    let outcome = sink.admit_under(lower, (upper, 1), &feed, state, facts(3), &late);
    assert_eq!(outcome, BatchOutcome::Skipped);
    assert_eq!(f.tables.indexed_blocks(upper, 1), 0);
    assert!(!sink.rows.lock().written.contains_key(&upper));
}

#[test]
fn a_leaving_rows_state_is_released_ahead_of_its_clear() {
    let f = Ranked::new();
    let upper = f.upper();
    let store = |hash| Data::Stored(wide_store(hash, 16));
    assert_eq!(f.admit(1, 1, store(1)), BatchOutcome::Applied);
    let state = f.sink.applied(f.lower, (upper, 1));
    let state = state.expect("the row's state");
    f.cut_to(OTHER);
    let (sink, lower) = (&f.sink, f.lower);
    let released = || state.try_lock()?.released.then_some(());
    let begin = || assert_eq!(sink.begin(lower, (MODEL, OTHER), || true), Ok(()));
    at_its_clear(&f.tables, upper, 1, 2, begin, released);
    assert_eq!(f.tables.indexed_blocks(upper, 1), 0);
}

#[test]
fn a_batch_that_holds_a_released_state_leaves_the_cursor_where_it_was() {
    let f = Ranked::new();
    let upper = f.upper();
    let store = |hash| Data::Stored(wide_store(hash, 16));
    assert_eq!(f.admit(1, 1, store(1)), BatchOutcome::Applied);
    let feed = f.feed();
    let state = f.sink.applied(f.lower, (upper, 1));
    let state = state.expect("the row's state");
    f.cut_to(OTHER);
    f.open_at(OTHER);
    assert_eq!(f.write(rank_facts(UPPER, OTHER, 1)), upper);
    assert_eq!(f.admit(1, 10, store(2)), BatchOutcome::Applied);

    let (late, place) = (batch([store(3)]), (upper, 1));
    let applied = || f.sink.cursor(f.lower, 1).map(|cursor| cursor.applied);
    let chunk = BatchFacts {
        snapshot: Some(SnapshotChunk::default()),
        ..facts(20)
    };
    for header in [facts(1), facts(12), chunk] {
        let held = Arc::clone(&state);
        let outcome = f
            .sink
            .admit_under(f.lower, place, &feed, held, header, &late);
        assert_eq!(outcome, BatchOutcome::Skipped);
        assert_eq!(f.tables.indexed_blocks(upper, 1), 1);
        assert_eq!(applied(), Some(10));
    }
    assert_eq!(f.admit(1, 11, store(4)), BatchOutcome::Applied);
}

#[test]
fn two_batches_that_both_missed_a_rows_entry_take_one_state() {
    let f = Ranked::new();
    let upper = f.upper();
    let feed = f.feed();
    let place = (upper, 1);
    let first = f.sink.take(f.lower, place).expect("the stream takes it");
    let stored = batch([Data::Stored(wide_store(1, 16))]);
    let held = Arc::clone(&first);
    let outcome = f
        .sink
        .admit_under(f.lower, place, &feed, held, facts(1), &stored);
    assert_eq!(outcome, BatchOutcome::Applied);
    let second = f.sink.take(f.lower, place).expect("the stream's row");
    assert!(Arc::ptr_eq(&first, &second));
    assert_eq!(f.tables.indexed_blocks(upper, 1), 1, "no second clear");
}

struct Between {
    upper: WorkerId,
    stands: u32,
    asked: AtomicU32,
}

impl Ranks for Between {
    fn row_of(&self, row: WorkerId, rank: u16) -> Option<WorkerId> {
        Some(if rank == 0 { row } else { self.upper })
    }

    fn rows_of(&self, row: WorkerId) -> Vec<WorkerId> {
        let asks = self.asked.fetch_add(1, Ordering::Relaxed);
        if asks < self.stands {
            vec![row]
        } else {
            Vec::new()
        }
    }
}

#[test]
fn an_opening_the_holder_names_no_rows_for_is_refused_and_releases_nothing() {
    let store = Arc::new(MemoryStore::new());
    let tables = Arc::new(KvTables::default());
    let lower = store.upsert(rank_facts(URL, URL, 0)).id();
    let upper = store.upsert(rank_facts(UPPER, URL, 1)).id();
    for id in [lower, upper] {
        tables.member(&store.row(id).expect("the row"));
    }
    let (stands, asked) = (0, AtomicU32::new(0));
    let between = Arc::new(Between {
        upper,
        stands,
        asked,
    });
    let ranks: Arc<dyn Ranks> = Arc::clone(&between) as _;
    let sink = KvAdapter::over(Arc::clone(&tables), Some(ranks));
    sink.opened(lower, MODEL, URL);
    let stored = batch([Data::Stored(wide_store(1, 16))]);
    let outcome = sink.admit(lower, 1, facts(1), &stored);
    assert_eq!(outcome, BatchOutcome::Applied);

    assert_eq!(
        sink.begin(lower, (MODEL, URL), || true),
        Err(SkipReason::UpperRank)
    );
    assert_eq!(between.asked.load(Ordering::Relaxed), 1, "one ask");
    assert_eq!(tables.indexed_blocks(upper, 1), 1);
    assert_eq!(sink.rows.lock().fed.get(&lower), Some(&vec![upper]));
}

#[test]
fn an_opening_refused_at_its_second_call_has_released_its_rows() {
    let store = Arc::new(MemoryStore::new());
    let tables = Arc::new(KvTables::default());
    let lower = store.upsert(rank_facts(URL, URL, 0)).id();
    let upper = store.upsert(rank_facts(UPPER, URL, 1)).id();
    for id in [lower, upper] {
        tables.member(&store.row(id).expect("the row"));
    }
    let (stands, asked) = (1, AtomicU32::new(0));
    let between = Arc::new(Between {
        upper,
        stands,
        asked,
    });
    let ranks: Arc<dyn Ranks> = Arc::clone(&between) as _;
    let sink = KvAdapter::over(Arc::clone(&tables), Some(ranks));
    sink.opened(lower, MODEL, URL);
    let stored = batch([Data::Stored(wide_store(1, 16))]);
    let outcome = sink.admit(lower, 1, facts(1), &stored);
    assert_eq!(outcome, BatchOutcome::Applied);

    assert_eq!(
        sink.begin(lower, (MODEL, URL), || true),
        Err(SkipReason::UpperRank)
    );
    assert_eq!(between.asked.load(Ordering::Relaxed), 2, "once a call");
    assert_eq!(tables.indexed_blocks(upper, 1), 0, "released by the first");
    {
        let rows = sink.rows.lock();
        assert!(!rows.written.contains_key(&upper));
        assert!(rows.fed.get(&lower).is_none_or(Vec::is_empty));
    }
    let feeds = sink.feeds.lock();
    let feed = feeds.get(&lower);
    let open = feed.map(|feed| feed.open.load(Ordering::Relaxed));
    assert_eq!(open, Some(1), "the earlier feed alone");
}

#[test]
fn an_opening_refused_for_its_object_at_its_second_call_has_released_its_rows() {
    let store = Arc::new(MemoryStore::new());
    let tables = Arc::new(KvTables::default());
    let lower = store.upsert(rank_facts(URL, URL, 0)).id();
    let upper = store.upsert(rank_facts(UPPER, URL, 1)).id();
    for id in [lower, upper] {
        tables.member(&store.row(id).expect("the row"));
    }
    let between = Arc::new(Between {
        upper,
        stands: u32::MAX,
        asked: AtomicU32::new(0),
    });
    let ranks: Arc<dyn Ranks> = Arc::clone(&between) as _;
    let sink = KvAdapter::over(Arc::clone(&tables), Some(ranks));
    sink.opened(lower, MODEL, URL);
    let stored = batch([Data::Stored(wide_store(1, 16))]);
    let outcome = sink.admit(lower, 1, facts(1), &stored);
    assert_eq!(outcome, BatchOutcome::Applied);

    let asked = AtomicU32::new(0);
    let stands = || asked.fetch_add(1, Ordering::Relaxed) == 0;
    assert_eq!(
        sink.begin(lower, (MODEL, URL), stands),
        Err(SkipReason::NoRow)
    );
    assert_eq!(asked.load(Ordering::Relaxed), 2, "once a call");
    assert_eq!(between.asked.load(Ordering::Relaxed), 1, "the first call's");
    assert_eq!(tables.indexed_blocks(upper, 1), 0, "released by the first");
    {
        let rows = sink.rows.lock();
        assert!(!rows.written.contains_key(&upper));
        let own = rows.written.get(&lower);
        let own = own.map(|own| (own.stream, own.leaving));
        assert_eq!(own, Some((lower, false)), "the first call's claim");
    }
    let feeds = sink.feeds.lock();
    let feed = feeds.get(&lower);
    let open = feed.map(|feed| feed.open.load(Ordering::Relaxed));
    assert_eq!(open, Some(1), "the earlier feed alone");
}

#[test]
fn a_route_read_ahead_of_a_cut_takes_no_released_row_back() {
    let f = Ranked::new();
    let upper = f.upper();
    let store = Data::Stored(wide_store(1, 16));
    assert_eq!(f.admit(1, 1, store), BatchOutcome::Applied);
    f.cut_to(OTHER);
    f.open_at(OTHER);
    assert!(f.sink.applied(f.lower, (upper, 1)).is_none());
    let rows = f.sink.rows.lock();
    assert!(!rows.written.contains_key(&upper));
    assert!(rows.fed.get(&f.lower).is_none_or(Vec::is_empty));
}

#[test]
fn a_batch_that_took_a_rows_state_ahead_of_its_move_stores_nothing() {
    let f = Ranked::new();
    let upper = f.upper();
    let store = |hash| Data::Stored(wide_store(hash, 16));
    assert_eq!(f.admit(1, 5, store(1)), BatchOutcome::Applied);
    let feed = f.feed();
    let held = f.sink.applied(f.lower, (upper, 1));
    let held = held.expect("the row's state");
    let other = f.other(OTHER);
    assert_eq!(f.write(rank_facts(UPPER, OTHER, 1)), upper);
    let anew = f.sink.admit(other, 1, facts(10), &batch([store(2)]));
    assert_eq!(anew, BatchOutcome::Applied);

    let (late, place) = (batch([store(3)]), (upper, 1));
    let outcome = f
        .sink
        .admit_under(f.lower, place, &feed, held, facts(1), &late);
    assert_eq!(outcome, BatchOutcome::Skipped);
    assert_eq!(f.tables.indexed_blocks(upper, 1), 1);
    let applied = f.sink.cursor(other, 1).map(|cursor| cursor.applied);
    assert_eq!(applied, Some(10));
}

#[test]
fn a_saved_route_takes_no_row_the_holder_names_another_for() {
    let f = Ranked::new();
    let upper = f.upper();
    let other = f.other(OTHER);
    assert_eq!(f.write(rank_facts(UPPER, OTHER, 1)), upper);
    let stored = batch([Data::Stored(wide_store(1, 16))]);
    let anew = f.sink.admit(other, 1, facts(1), &stored);
    assert_eq!(anew, BatchOutcome::Applied);
    let second = f.write(rank_facts(THIRD, URL, 1));
    assert_eq!(f.sink.routed(f.lower, 1), Some(second));

    assert!(f.sink.applied(f.lower, (upper, 1)).is_none());
    assert_eq!(f.tables.indexed_blocks(upper, 1), 1);
    let rows = f.sink.rows.lock();
    let stream = rows.written.get(&upper).map(|written| written.stream);
    assert_eq!(stream, Some(other));
    assert!(rows.fed.get(&f.lower).is_none_or(Vec::is_empty));
}

#[test]
fn a_moved_rows_state_is_released_ahead_of_its_clear() {
    let f = Ranked::new();
    let upper = f.upper();
    let store = Data::Stored(wide_store(1, 16));
    assert_eq!(f.admit(1, 1, store), BatchOutcome::Applied);
    let state = f.sink.applied(f.lower, (upper, 1));
    let state = state.expect("the row's state");
    let other = f.other(OTHER);
    assert_eq!(f.write(rank_facts(UPPER, OTHER, 1)), upper);
    let sink = &f.sink;
    let released = || state.try_lock()?.released.then_some(());
    let take = || assert!(sink.take(other, (upper, 1)).is_some());
    at_its_clear(&f.tables, upper, 1, 2, take, released);
    assert_eq!(f.tables.indexed_blocks(upper, 1), 0);
}

#[test]
fn a_batch_that_took_a_rows_state_ahead_of_its_feeds_opening_stores_nothing() {
    let f = Ranked::new();
    let upper = f.upper();
    let store = |hash| Data::Stored(wide_store(hash, 16));
    assert_eq!(f.admit(1, 1, store(1)), BatchOutcome::Applied);
    let feed = f.feed();
    let held = f.sink.applied(f.lower, (upper, 1));
    let held = held.expect("the row's state");
    assert_eq!(f.other(UPPER), upper);
    assert_eq!(f.upper(), upper);
    assert_eq!(f.sink.routed(f.lower, 1), Some(upper));

    let (late, place) = (batch([store(2)]), (upper, 1));
    let outcome = f
        .sink
        .admit_under(f.lower, place, &feed, held, facts(2), &late);
    assert_eq!(outcome, BatchOutcome::Skipped);
    assert_eq!(f.tables.indexed_blocks(upper, 1), 0);
}

struct Asked {
    upper: WorkerId,
    sink: Mutex<std::sync::Weak<KvAdapter>>,
    free: AtomicU32,
    held: AtomicU32,
}

impl Ranks for Asked {
    fn row_of(&self, _: WorkerId, _: u16) -> Option<WorkerId> {
        let sink = self.sink.lock().upgrade().expect("the adapter");
        // No road of the adapter asks the holder under the records' lock.
        assert!(sink.feeds.try_lock().is_some(), "the records' lock");
        let held = sink.rows.try_lock().is_none();
        let count = if held { &self.held } else { &self.free };
        count.fetch_add(1, Ordering::Relaxed);
        Some(self.upper)
    }

    fn rows_of(&self, _: WorkerId) -> Vec<WorkerId> {
        Vec::new()
    }
}

#[test]
fn a_take_asks_the_holder_in_the_hold_that_writes_its_row() {
    let store = Arc::new(MemoryStore::new());
    let tables = Arc::new(KvTables::default());
    let lower = store.upsert(rank_facts(URL, URL, 0)).id();
    let upper = store.upsert(rank_facts(UPPER, URL, 1)).id();
    for id in [lower, upper] {
        tables.member(&store.row(id).expect("the row"));
    }
    let asked = Arc::new(Asked {
        upper,
        sink: Mutex::default(),
        free: AtomicU32::new(0),
        held: AtomicU32::new(0),
    });
    let ranks: Arc<dyn Ranks> = Arc::clone(&asked) as _;
    let sink = Arc::new(KvAdapter::over(Arc::clone(&tables), Some(ranks)));
    *asked.sink.lock() = Arc::downgrade(&sink);
    let asks = || {
        let free = asked.free.load(Ordering::Relaxed);
        (free, asked.held.load(Ordering::Relaxed))
    };
    sink.opened(lower, MODEL, URL);
    let stored = |hash| batch([Data::Stored(wide_store(hash, 16))]);

    let outcome = sink.admit(lower, 1, facts(1), &stored(1));
    assert_eq!(outcome, BatchOutcome::Applied);
    assert_eq!(asks(), (1, 1), "its route, then the take's read");
    let outcome = sink.admit(lower, 1, facts(2), &stored(2));
    assert_eq!(outcome, BatchOutcome::Applied);
    assert_eq!(asks(), (2, 1), "its route alone");
    sink.opened(lower, MODEL, URL);
    let beside = store.upsert(rank_facts(BESIDE, URL, 0)).id();
    sink.opened(beside, MODEL, BESIDE);
    let outcome = sink.admit(beside, 1, facts(1), &stored(3));
    assert_eq!(outcome, BatchOutcome::Skipped);
    assert_eq!(asks(), (3, 3), "its route, then the take's two reads");
}

#[test]
fn a_take_publishes_its_written_snapshot_only_after_clearing_the_lane() {
    let f = Ranked::new();
    let upper = f.upper();
    let store = |hash| Data::Stored(wide_store(hash, 16));
    let other = f.other(OTHER);
    assert_eq!(f.write(rank_facts(UPPER, OTHER, 1)), upper);
    assert_eq!(
        f.sink.admit(other, 1, facts(1), &batch([store(99)])),
        BatchOutcome::Applied
    );
    assert_eq!(
        f.sink
            .written_view
            .load()
            .get(&upper)
            .map(|entry| entry.stream),
        Some(other)
    );
    assert_eq!(f.write(rank_facts(UPPER, URL, 1)), upper);

    let (sink, lower) = (&f.sink, f.lower);
    let take_call = || {
        assert_eq!(
            sink.admit(lower, 1, facts(1), &batch([store(1)])),
            BatchOutcome::Applied
        );
    };
    let during_clear = || {
        // Wait briefly once `rows` is locked so `take` is parked inside
        // `tables.removed(upper)` before checking `written_view`.
        if sink.rows.try_lock().is_some() {
            return None;
        }
        std::thread::sleep(std::time::Duration::from_millis(20));
        sink.rows.try_lock().is_none().then(|| {
            sink.written_view
                .load()
                .get(&upper)
                .map(|entry| entry.stream)
        })
    };
    let seen_during_clear = at_its_clear(&f.tables, upper, 1, 2, take_call, during_clear);
    assert_eq!(
        seen_during_clear, None,
        "written_view must hide both displaced and new owners until the lane clear completes"
    );
    assert_eq!(
        sink.written_view
            .load()
            .get(&upper)
            .map(|entry| entry.stream),
        Some(lower)
    );
    assert!(
        f.feed().has_other_ranks.load(Ordering::Acquire),
        "take must latch has_other_ranks on the claiming feed"
    );
    assert_eq!(f.admit(0, 1, store(2)), BatchOutcome::Applied);
    assert_eq!(sink.held(lower), 2);
}

/// An engine of two ranks moved to another address: its new stream has filled both rows, and its
/// old one is still open.
fn moved() -> (Ranked, WorkerId, Arc<KvAdapter>) {
    let f = Ranked::new();
    let upper = f.upper();
    for rank in [0, 1] {
        let sent = wide(i64::from(rank) + 1, 16);
        let outcome = f.first.admit(f.lower, rank, facts(1), &sent);
        assert_eq!(outcome, BatchOutcome::Applied);
    }
    f.move_engine(upper);
    let new = f.feed_at(OTHER);
    for rank in [0, 1] {
        let sent = wide(i64::from(rank) + 11, 16);
        let outcome = new.admit(f.lower, rank, facts(10), &sent);
        assert_eq!(outcome, BatchOutcome::Applied);
    }
    assert_eq!(f.blocks(upper), (1, 1));
    (f, upper, new)
}

fn places(f: &Ranked) -> [Option<u64>; 2] {
    [0, 1].map(|rank| f.sink.cursor(f.lower, rank).map(|cursor| cursor.applied))
}

#[test]
fn a_late_reset_of_an_older_feed_leaves_what_the_newer_one_stored() {
    for reason in [
        ResyncReason::OutOfRange,
        ResyncReason::DataLoss,
        ResyncReason::Snapshot,
        ResyncReason::SnapshotAbandoned,
    ] {
        let (f, upper, new) = moved();
        f.first.resync(f.lower, None, reason);
        assert_eq!(f.blocks(upper), (1, 1), "{reason:?}");
        assert_eq!(places(&f), [Some(10), Some(10)], "{reason:?}");
        new.resync(f.lower, None, reason);
        assert_eq!(places(&f), [Some(0), Some(0)], "{reason:?}");
    }
}

#[test]
fn a_rank_row_the_newer_feed_took_is_closed_to_the_older() {
    let f = Ranked::new();
    f.cut_to(OTHER);
    let new = f.feed_at(OTHER);
    let upper = f.write(rank_facts(FOURTH, OTHER, 1));
    let late = f.first.admit(f.lower, 1, facts(1), &wide(1, 16));
    assert_eq!(late, BatchOutcome::Skipped);
    assert_eq!(f.stream_of(upper), None, "the older feed takes no row");

    let sent = new.admit(f.lower, 1, facts(10), &wide(2, 16));
    assert_eq!(sent, BatchOutcome::Applied);
    f.first.resync(f.lower, None, ResyncReason::DataLoss);
    assert_eq!(f.blocks(upper), (0, 1));
}

struct Parked {
    upper: WorkerId,
    asks: AtomicU32,
    entered: mpsc::Sender<()>,
    go: Mutex<mpsc::Receiver<()>>,
}

impl Ranks for Parked {
    fn row_of(&self, _: WorkerId, _: u16) -> Option<WorkerId> {
        if self.asks.fetch_add(1, Ordering::Relaxed) == 0 {
            self.entered.send(()).expect("the case waits for the ask");
            let _ = self.go.lock().recv();
        }
        Some(self.upper)
    }

    fn rows_of(&self, row: WorkerId) -> Vec<WorkerId> {
        vec![row, self.upper]
    }
}

/// While `call` of an older feed stands at its question for rank 1's row, a newer feed opens and
/// stores a block there under sequence 10.
fn overtaken<T: Send>(call: impl FnOnce(&KvAdapter, WorkerId) -> T + Send) -> (T, usize) {
    let store = MemoryStore::new();
    let tables = Arc::new(KvTables::default());
    let lower = store.upsert(rank_facts(URL, URL, 0)).id();
    let upper = store.upsert(rank_facts(UPPER, URL, 1)).id();
    for id in [lower, upper] {
        tables.member(&store.row(id).expect("the row"));
    }
    let ((entered, at_ask), (release, go)) = (mpsc::channel(), mpsc::channel());
    let ranks = Arc::new(Parked {
        upper,
        asks: AtomicU32::new(0),
        entered,
        go: Mutex::new(go),
    });
    let sink = Arc::new(KvAdapter::over(Arc::clone(&tables), Some(ranks)));
    let old = feed_of(&sink, lower, URL);
    let answer = std::thread::scope(|scope| {
        // Owned by this scope, so a failure in it drops the sender and lets the call go.
        let release = release;
        let calling = scope.spawn(|| call(&old, lower));
        let asked = at_ask.recv_timeout(std::time::Duration::from_secs(10));
        asked.expect("the call asks for its row");
        let new = feed_of(&sink, lower, OTHER);
        let outcome = new.admit(lower, 1, facts(10), &wide(1, 16));
        assert_eq!(outcome, BatchOutcome::Applied);
        release.send(()).expect("the call waits");
        calling.join().expect("the call ends")
    });
    (answer, tables.indexed_blocks(upper, 1))
}

#[test]
fn a_reset_under_way_while_a_newer_feed_opens_clears_none_of_its_blocks() {
    let reset = |old: &KvAdapter, row| old.resync(row, Some(1), ResyncReason::OutOfRange);
    assert_eq!(overtaken(reset), ((), 1));
}

#[test]
fn a_cursor_read_under_way_while_a_newer_feed_opens_answers_none() {
    let read = |old: &KvAdapter, row| old.cursor(row, 1).map(|cursor| cursor.applied);
    assert_eq!(overtaken(read), (None, 1));
}

#[test]
fn an_opening_begins_the_rows_an_older_feed_wrote_since_the_move_from_nothing() {
    for snapshot in [None, Some(SnapshotChunk::default())] {
        let f = Ranked::new();
        let upper = f.upper();
        f.move_engine(upper);
        for rank in [0, 1] {
            let facts = BatchFacts {
                snapshot,
                ..facts(9)
            };
            let sent = wide(i64::from(rank) + 1, 16);
            let outcome = f.first.admit(f.lower, rank, facts, &sent);
            assert_eq!(outcome, BatchOutcome::Applied);
        }
        let new = f.feed_at(OTHER);
        let read = [0, 1].map(|rank| new.cursor(f.lower, rank));
        assert_eq!(read, [None, None], "what came before 9 never comes");
        assert_eq!((f.blocks(upper), f.sink.held(f.lower)), ((0, 0), 0));
    }
}

#[test]
fn a_batch_that_missed_its_rows_entry_ahead_of_an_opening_writes_nothing() {
    let f = Ranked::new();
    let beside = f.beside();
    assert_eq!(f.write(rank_facts(URL, URL, 2)), f.lower);
    let taken = f.sink.admit(beside, 2, facts(1), &wide(1, 16));
    assert_eq!(taken, BatchOutcome::Applied);
    f.sink.removed(beside);
    assert_eq!(f.stream_of(f.lower), None, "no entry, and its feed is open");
    assert_eq!(f.write(rank_facts(URL, URL, 0)), f.lower);

    let held = f.first.applied(f.lower, (f.lower, 0));
    let (feed, held) = (f.feed(), held.expect("the row's state"));
    let new = f.feed_at(URL);
    let sent = new.admit(f.lower, 0, facts(10), &wide(2, 16));
    assert_eq!(sent, BatchOutcome::Applied);
    let clear = batch([Data::Cleared(KvCacheCleared::default())]);
    let place = (f.lower, 0);
    let outcome = f
        .first
        .admit_under(f.lower, place, &feed, held, facts_of(11, &clear), &clear);
    assert_eq!(outcome, BatchOutcome::Skipped);
    assert_eq!(f.tables.indexed_blocks(f.lower, 0), 1);
}

#[test]
fn a_late_batch_of_an_older_feed_takes_no_row_from_the_stream_that_feeds_it() {
    let f = Ranked::new();
    let upper = f.upper();
    let beside = f.beside();
    let fed = f.sink.admit(beside, 1, facts(1), &wide(1, 16));
    assert_eq!(fed, BatchOutcome::Applied);
    f.cut_to(OTHER);
    let new = f.feed_at(OTHER);
    assert_eq!(f.write(rank_facts(UPPER, OTHER, 1)), upper);
    // Where a batch stands that passed the feed's check ahead of the opening.
    assert!(f.first.applied(f.lower, (upper, 1)).is_none());
    assert_eq!(f.stream_of(upper), Some((beside, 1)));
    assert_eq!(f.tables.indexed_blocks(upper, 1), 1);
    assert!(new.applied(f.lower, (upper, 1)).is_some());
    assert_eq!(f.stream_of(upper), Some((f.lower, 1)));
}

#[test]
fn an_opening_waits_for_an_older_feeds_call_while_another_engines_stream_goes_on() {
    let f = Ranked::new();
    let upper = f.upper();
    let sent = f.first.admit(f.lower, 1, facts(1), &wide(1, 16));
    assert_eq!(sent, BatchOutcome::Applied);
    let other = f.other(OTHER);
    let beside = f.write(rank_facts(FOURTH, OTHER, 1));
    for row in [f.lower, upper] {
        let cell = Arc::clone(&f.sink.rows.lock().written[&row].applied);
        let before = f.feed().generation;
        std::thread::scope(|scope| {
            // Stands for a call of the older feed; a failure in this scope lets it go too.
            let call = cell.state.lock();
            let opening = scope.spawn(|| f.feed_at(URL));
            let begun = || f.sink.feeds.lock()[&f.lower].generation > before;
            assert!(within(begun), "the opening writes its record");
            // A rank row's take needs the rows' lock.
            let taken = scope.spawn(|| f.sink.applied(other, (beside, 1)).is_some());
            assert!(within(|| taken.is_finished()), "the other stream goes on");
            assert!(taken.join().expect("the take ends"));
            std::thread::sleep(std::time::Duration::from_millis(20));
            assert!(!opening.is_finished(), "the opening waits");
            drop(call);
            opening.join().expect("the opening ends");
        });
        assert_eq!(cell.state.lock().feed, f.feed().generation);
    }
}

#[test]
fn an_opening_that_waited_empties_no_row_a_newer_feed_or_another_stream_has() {
    let f = Ranked::new();
    let upper = f.upper();
    let blocks = || f.tables.indexed_blocks(upper, 1);
    let new = f.feed_at(URL);
    let sent = new.admit(f.lower, 1, facts(10), &wide(1, 16));
    assert_eq!(sent, BatchOutcome::Applied);
    let before = new.applied(f.lower, (upper, 1)).expect("the row's state");
    let newest = f.feed().generation;
    f.sink.hand_over(upper, &before, newest - 1);
    f.first.resync(f.lower, Some(1), ResyncReason::DataLoss);
    assert_eq!(blocks(), 1, "the newer feed's, and still its own");

    let other = f.other(OTHER);
    assert_eq!(f.write(rank_facts(UPPER, OTHER, 1)), upper);
    let taken = f.sink.admit(other, 1, facts(20), &wide(2, 16));
    assert_eq!(taken, BatchOutcome::Applied);
    f.sink.hand_over(upper, &before, newest + 1);
    assert_eq!(blocks(), 1, "the other stream's");
}

#[test]
fn a_late_rank_0_batch_takes_no_row_another_stream_has_claimed() {
    let f = Ranked::new();
    let own = f.feed_at(URL);
    let other = f.other(OTHER);
    assert_eq!(f.write(rank_facts(URL, OTHER, 1)), f.lower);
    let admit = |sequence, hash| f.sink.admit(other, 1, facts(sequence), &wide(hash, 16));
    assert_eq!(admit(1, 1), BatchOutcome::Applied);
    for feed in [&f.first, &own] {
        // Where a batch stands that found the row without an entry ahead of that claim.
        let taken = feed.take(f.lower, (f.lower, 0)).is_some();
        let blocks = f.tables.indexed_blocks(f.lower, 1);
        assert_eq!((taken, blocks), (false, 1));
        assert_eq!(f.stream_of(f.lower), Some((other, 1)));
    }
    assert_eq!(admit(2, 2), BatchOutcome::Applied);
    assert_eq!(f.tables.indexed_blocks(f.lower, 1), 2);
}

#[test]
fn an_older_feeds_batch_is_refused_ahead_of_the_newer_ones_mark_on_its_row() {
    let f = Ranked::new();
    let upper = f.upper();
    let sent = f.first.admit(f.lower, 1, facts(1), &wide(1, 16));
    assert_eq!(sent, BatchOutcome::Applied);
    let cell = Arc::clone(&f.sink.rows.lock().written[&f.lower].applied);
    let before = f.feed().generation;
    std::thread::scope(|scope| {
        // The opening waits for this call on rank 0's row, with rank 1's not marked yet.
        let call = cell.state.lock();
        let opening = scope.spawn(|| f.feed_at(URL));
        assert!(within(|| f.feed().generation > before), "its record");
        let late = f.first.admit(f.lower, 1, facts(2), &wide(2, 32));
        assert_eq!(late, BatchOutcome::Skipped);
        assert_eq!(f.tables.indexed_blocks(upper, 1), 1, "not marked yet");
        drop(call);
        opening.join().expect("the opening ends");
    });
    let size = f.tables.block_size(MODEL);
    assert_eq!(size, Some(16), "nothing learned under the newer feed");
}

const ANEW: fn(u64) -> BatchOutcome = |received| BatchOutcome::Gap {
    expected: 0,
    received,
};

#[test]
fn a_late_rank_asks_a_relay_that_sent_a_snapshot_for_another() {
    let f = Ranked::new();
    f.sink.resync(f.lower, None, ResyncReason::Snapshot);
    assert_eq!(f.rebuilt(0, 10, 1, true), BatchOutcome::Applied);
    assert_eq!(f.rebuilt(1, 10, 2, true), BatchOutcome::Skipped);
    // A connection that resumes is no new start: what it brought before still counts.
    f.sink.reconnected(f.lower);
    let upper = f.upper();
    assert_eq!(f.live(1, 11, 3), ANEW(11));
    assert_eq!(f.blocks(upper), (1, 0), "the batch waits for the snapshot");

    f.sink.reconnected(f.lower);
    f.sink.resync(f.lower, None, ResyncReason::Snapshot);
    for (rank, hash) in [(0, 1), (1, 2), (1, 3)] {
        let chunk = f.rebuilt(rank, 11, hash, true);
        assert_eq!(chunk, BatchOutcome::Applied);
    }
    assert_eq!(f.live(1, 12, 4), BatchOutcome::Applied);
    assert_eq!(f.blocks(upper), (1, 3));
}

#[test]
fn a_late_rank_asks_a_relay_that_sent_its_history_for_it_again() {
    let f = Ranked::new();
    assert_eq!(f.rebuilt(0, 0, 1, false), BatchOutcome::Applied);
    assert_eq!(f.rebuilt(1, 0, 2, false), BatchOutcome::Skipped);
    let upper = f.upper();
    assert_eq!(f.live(1, 1, 3), ANEW(1));

    f.sink.reconnected(f.lower);
    assert_eq!(f.rebuilt(0, 0, 1, false), BatchOutcome::Skipped, "held");
    for (sequence, hash) in [(0, 2), (1, 3)] {
        let again = f.rebuilt(1, sequence, hash, false);
        assert_eq!(again, BatchOutcome::Applied);
    }
    assert_eq!(f.blocks(upper), (1, 2));
    assert!(!f.reads_degraded(upper, 1));
}

#[test]
fn a_replay_from_sequence_zero_shows_a_rebuild_for_a_rank_heard_before() {
    let f = Ranked::new();
    assert_eq!(f.live(1, 0, 1), BatchOutcome::Skipped);
    f.sink.reconnected(f.lower);
    assert_eq!(f.rebuilt(1, 0, 1, false), BatchOutcome::Skipped);
    f.upper();
    assert_eq!(f.live(1, 1, 2), ANEW(1));
}

#[test]
fn a_rank_that_keeps_its_place_is_not_forgotten_by_another_ranks_ask() {
    let f = Ranked::new();
    let stood = f.write(rank_facts(THIRD, URL, 2));
    assert_eq!(f.rebuilt(1, 0, 1, false), BatchOutcome::Skipped);
    for (sequence, hash) in [(0, 2), (1, 3)] {
        let sent = f.rebuilt(2, sequence, hash, false);
        assert_eq!(sent, BatchOutcome::Applied);
    }
    f.upper();
    assert_eq!(f.live(1, 1, 4), ANEW(1));
    f.sink.reconnected(f.lower);
    for (rank, sequence, hash) in [(1, 0, 1), (1, 1, 4), (2, 0, 2), (2, 1, 3)] {
        let sent = f.rebuilt(rank, sequence, hash, false);
        assert_eq!(sent, BatchOutcome::Applied);
    }
    f.lays_anew(stood);
    assert_eq!(f.live(2, 2, 5), ANEW(2));
}

#[test]
fn a_rank_that_holds_no_stored_block_is_missed_by_no_lane() {
    for case in ["a clear alone", "an empty chunk", "a clear behind a block"] {
        let f = Ranked::new();
        f.sink.resync(f.lower, None, ResyncReason::Snapshot);
        assert_eq!(f.rebuilt(0, 10, 1, true), BatchOutcome::Applied);
        if case == "an empty chunk" {
            let sent = KvEventBatch {
                snapshot: Some(KvSnapshotChunk::default()),
                ..KvEventBatch::default()
            };
            let chunk = BatchFacts {
                snapshot: Some(SnapshotChunk::default()),
                ..facts(9)
            };
            let passed = f.sink.admit(f.lower, 1, chunk, &sent);
            assert_eq!(passed, BatchOutcome::Skipped);
        } else {
            if case == "a clear behind a block" {
                assert_eq!(f.live(1, 8, 9), BatchOutcome::Skipped);
            }
            assert_eq!(f.cleared(1, 9), BatchOutcome::Skipped);
        }
        let upper = f.upper();
        assert_eq!(f.live(1, 10, 2), BatchOutcome::Applied, "{case}");
        assert_eq!(f.blocks(upper), (1, 1), "{case}");
    }
}

#[test]
fn a_history_that_comes_again_by_itself_is_not_asked_for() {
    let f = Ranked::new();
    for (sequence, hash) in [(0, 1), (1, 2)] {
        let sent = f.rebuilt(1, sequence, hash, false);
        assert_eq!(sent, BatchOutcome::Skipped);
    }
    let upper = f.upper();
    f.sink.reconnected(f.lower);
    for (sequence, hash) in [(0, 1), (1, 2)] {
        let sent = f.rebuilt(1, sequence, hash, false);
        assert_eq!(sent, BatchOutcome::Applied);
    }
    assert_eq!(f.blocks(upper), (0, 2));
}

#[test]
fn a_stream_that_asked_names_no_place_until_it_brings_a_batch() {
    let f = Ranked::new();
    f.sink.resync(f.lower, None, ResyncReason::Snapshot);
    assert_eq!(f.rebuilt(0, 10, 1, true), BatchOutcome::Applied);
    assert_eq!(f.rebuilt(1, 10, 2, true), BatchOutcome::Skipped);
    let upper = f.upper();
    let place = || f.sink.cursor(f.lower, 0).map(|cursor| cursor.applied);
    assert_eq!(place(), Some(10));
    assert_eq!(f.live(1, 11, 3), ANEW(11));
    assert_eq!(place(), None);
    f.sink.reconnected(f.lower);
    assert_eq!(place(), None, "a stream that ended before its first batch");
    assert_eq!(f.blocks(upper), (1, 0), "the other rank keeps its blocks");
    assert_eq!(f.live(0, 11, 4), BatchOutcome::Applied);
    assert_eq!(place(), Some(11));
}

#[test]
fn a_rank_that_registers_while_its_snapshot_arrives_asks_for_a_whole_one() {
    let f = Ranked::new();
    f.sink.resync(f.lower, None, ResyncReason::Snapshot);
    assert_eq!(f.rebuilt(1, 9, 1, true), BatchOutcome::Skipped);
    let upper = f.upper();
    assert_eq!(f.rebuilt(1, 10, 2, true), ANEW(10));

    // What the collector does with a snapshot it leaves unfinished.
    f.sink
        .resync(f.lower, None, ResyncReason::SnapshotAbandoned);
    f.sink.reconnected(f.lower);
    f.sink.resync(f.lower, None, ResyncReason::Snapshot);
    for (sequence, hash) in [(9, 1), (10, 2)] {
        let chunk = f.rebuilt(1, sequence, hash, true);
        assert_eq!(chunk, BatchOutcome::Applied);
    }
    assert_eq!(f.blocks(upper), (0, 2));
}

#[test]
fn a_rank_that_stands_in_time_asks_for_nothing() {
    for chunk in [true, false] {
        let f = Ranked::new();
        let upper = f.upper();
        for round in 0..2 {
            f.sink.resync(f.lower, None, ResyncReason::Snapshot);
            for (rank, sequence) in [(0, 0), (1, 0), (1, 1)] {
                let sent = f.rebuilt(rank, sequence, round * 2 + 1, chunk);
                assert_eq!(sent, BatchOutcome::Applied, "round {round}");
            }
            f.sink.reconnected(f.lower);
            assert_eq!(f.live(1, 2, round * 2 + 2), BatchOutcome::Applied);
        }
        assert_eq!(f.blocks(upper), (1, 2));
    }
}

#[test]
fn a_relay_that_shows_no_rebuild_is_asked_for_nothing() {
    let f = Ranked::new();
    assert_eq!(f.live(0, 1, 1), BatchOutcome::Applied);
    assert_eq!(f.live(1, 1, 2), BatchOutcome::Skipped);
    // A gap's replay in the middle of a stream is no history from the start.
    assert_eq!(f.rebuilt(1, 2, 3, false), BatchOutcome::Skipped);
    let upper = f.upper();
    assert_eq!(f.live(1, 3, 4), BatchOutcome::Applied);
    assert_eq!(f.blocks(upper), (1, 1));
}

#[test]
fn an_ask_in_vain_leaves_its_lane_degraded_and_is_not_repeated() {
    let f = Ranked::new();
    let mut upper = f.upper();
    for start in 0..3 {
        f.sink.resync(f.lower, None, ResyncReason::Snapshot);
        assert_eq!(f.rebuilt(1, 10, 1, true), BatchOutcome::Applied);
        assert!(!f.reads_degraded(upper, 1), "start {start}");
        f.leaves(upper);
        upper = f.upper();
        assert_eq!(f.live(1, 11, 2), ANEW(11), "start {start}");
        f.sink.reconnected(f.lower);
        for sequence in 12..15 {
            assert_eq!(f.live(1, sequence, 2), BatchOutcome::Applied);
            assert!(f.reads_degraded(upper, 1), "0 to 11 are lost");
        }
    }
    assert_eq!(f.cleared(1, 15), BatchOutcome::Applied);
    assert!(!f.reads_degraded(upper, 1), "a cleared cache lacks nothing");
}

#[test]
fn each_late_lane_asks_a_relay_that_answers_in_vain_once_and_is_marked() {
    let f = Ranked::new();
    f.sink.resync(f.lower, None, ResyncReason::Snapshot);
    for rank in [1, 2] {
        let chunk = f.rebuilt(rank, 10, 1, true);
        assert_eq!(chunk, BatchOutcome::Skipped);
    }
    let rows = [(1, f.upper()), (2, f.write(rank_facts(THIRD, URL, 2)))];
    for (rank, row) in rows {
        assert_eq!(f.live(rank, 11, 2), ANEW(11));
        f.sink.reconnected(f.lower);
        assert_eq!(f.live(rank, 12, 3), BatchOutcome::Applied);
        assert!(f.reads_degraded(row, rank));
    }
}

#[test]
fn a_clear_answers_an_ask() {
    let f = Ranked::new();
    f.sink.resync(f.lower, None, ResyncReason::Snapshot);
    assert_eq!(f.rebuilt(1, 10, 1, true), BatchOutcome::Skipped);
    let upper = f.upper();
    assert_eq!(f.live(1, 11, 2), ANEW(11));
    f.sink.reconnected(f.lower);
    assert_eq!(f.cleared(1, 12), BatchOutcome::Applied);
    assert!(!f.reads_degraded(upper, 1));
}

#[test]
fn a_duplicate_that_becomes_the_routed_row_asks_for_its_blocks() {
    let f = Ranked::new();
    let (upper, duplicate) = (f.upper(), f.duplicate());
    f.sink.resync(f.lower, None, ResyncReason::Snapshot);
    assert_eq!(f.rebuilt(1, 10, 1, true), BatchOutcome::Applied);
    f.sink.reconnected(f.lower);
    assert_eq!(f.live(1, 11, 2), BatchOutcome::Applied);
    f.leaves(upper);
    assert_eq!(f.live(1, 12, 3), ANEW(12));
    f.sink.resync(f.lower, None, ResyncReason::Snapshot);
    assert_eq!(f.rebuilt(1, 12, 1, true), BatchOutcome::Applied);
    assert_eq!(f.blocks(duplicate), (0, 1));
}

#[test]
fn a_row_stated_again_beside_a_duplicate_keeps_its_blocks_and_asks_for_nothing() {
    let f = Ranked::new();
    let (upper, duplicate) = (f.upper(), f.duplicate());
    f.sink.resync(f.lower, None, ResyncReason::Snapshot);
    assert_eq!(f.rebuilt(1, 10, 1, true), BatchOutcome::Applied);
    let mut stated = rank_facts(UPPER, URL, 1);
    stated.labels.insert("zone".into(), "a".into());
    assert_eq!(f.write(stated), upper);
    assert_eq!(f.live(1, 11, 2), BatchOutcome::Applied);
    assert_eq!((f.blocks(upper), f.blocks(duplicate)), ((0, 2), (0, 0)));
}

#[test]
fn a_restated_row_keeps_its_place_and_a_moved_one_gives_it_up() {
    let f = Ranked::new();
    let (first, second) = (f.upper(), f.duplicate());
    let routed = |rank| f.host.objects.rank_row(f.lower, rank);
    let mut stated = rank_facts(UPPER, URL, 1);
    stated.labels.insert("zone".into(), "a".into());
    assert_eq!(f.write(stated), first);
    assert_eq!(routed(1), Some(first));

    assert_eq!(f.write(rank_facts(UPPER, URL, 2)), first);
    assert_eq!((routed(1), routed(2)), (Some(second), Some(first)));
    let rows = f.host.objects.rank_rows(f.lower);
    assert_eq!(rows.len(), 3, "each row once");
}

#[test]
fn a_restated_row_that_lost_its_lane_gives_its_rank_to_the_duplicate() {
    let silent = WorkerFacts {
        signals: Signals::default(),
        ..rank_facts(UPPER, URL, 1)
    };
    let refused = WorkerFacts {
        models: vec!["full".into()],
        ..rank_facts(UPPER, URL, 1)
    };
    for (name, stated) in [("no events", silent), ("a full index", refused)] {
        let f = Ranked::new();
        let (upper, duplicate) = (f.upper(), f.duplicate());
        for n in 0..INDEX_WORKERS {
            let url = format!("http://full-{n}:8000");
            let facts = WorkerFacts {
                models: vec!["full".into()],
                ..rank_facts(&url, &url, 0)
            };
            let row = f.store.upsert(facts).id();
            f.tables.member(&f.store.row(row).expect("the row"));
        }
        assert_eq!(f.write(stated), upper);
        for sequence in 0..3 {
            let hash = i64::try_from(sequence).expect("a small number") + 1;
            let sent = f.live(1, sequence, hash);
            assert_eq!(sent, BatchOutcome::Applied, "{name}");
        }
        assert_eq!(f.blocks(duplicate), (0, 3), "{name}");
        assert_eq!(f.upper(), upper);
        let routed = f.host.objects.rank_row(f.lower, 1);
        assert_eq!(routed, Some(duplicate), "{name}: it keeps what it holds");
    }
}

#[test]
fn a_lane_laid_anew_under_a_stream_asks_for_its_blocks() {
    let f = Ranked::new();
    let upper = f.upper();
    for (rank, row) in [(0, f.lower), (1, upper)] {
        f.sink.resync(f.lower, None, ResyncReason::Snapshot);
        for rank in [0, 1] {
            let chunk = f.rebuilt(rank, 10, 1, true);
            assert_eq!(chunk, BatchOutcome::Applied);
        }
        f.lays_anew(row);
        assert_eq!(f.live(rank, 11, 2), ANEW(11));
        let read = f.sink.cursor(f.lower, rank);
        assert_eq!(read, None, "rank 0 resumes from no place");
    }
}

#[test]
fn a_row_taken_from_another_stream_asks_for_its_blocks() {
    let f = Ranked::new();
    let other = f.other(OTHER);
    let upper = f.write(rank_facts(UPPER, OTHER, 1));
    let sent = f.sink.admit(other, 1, facts(20), &wide(9, 16));
    assert_eq!(sent, BatchOutcome::Applied);
    f.sink.resync(f.lower, None, ResyncReason::Snapshot);
    assert_eq!(f.rebuilt(1, 10, 1, true), BatchOutcome::Skipped);
    assert_eq!(f.write(rank_facts(UPPER, URL, 1)), upper);
    assert_eq!(f.live(1, 11, 2), ANEW(11));
}

#[test]
fn a_newer_feed_does_not_ask_for_what_an_older_one_brought() {
    let f = Ranked::new();
    f.sink.resync(f.lower, None, ResyncReason::Snapshot);
    assert_eq!(f.rebuilt(1, 10, 1, true), BatchOutcome::Skipped);
    let upper = f.upper();
    let new = f.feed_at(URL);
    let outcome = new.admit(f.lower, 1, facts(11), &wide(2, 16));
    assert_eq!(outcome, BatchOutcome::Applied);
    assert_eq!(f.blocks(upper), (0, 1));
}

#[test]
fn a_late_batch_of_an_older_feed_is_passed_over() {
    let (f, upper, new) = moved();
    let late = wide(21, 16);
    for (rank, row) in [(0, f.lower), (1, upper)] {
        let outcome = f.first.admit(f.lower, rank, facts(11), &late);
        assert_eq!(outcome, BatchOutcome::Skipped);
        // The road of a batch that had read its row's state when the newer feed opened.
        let held = new.applied(f.lower, (row, rank)).expect("the row's state");
        let feed = f.feed();
        let outcome = f
            .first
            .admit_under(f.lower, (row, rank), &feed, held, facts(11), &late);
        assert_eq!(outcome, BatchOutcome::Skipped);
    }
    assert_eq!((f.blocks(upper), places(&f)), ((1, 1), [Some(10); 2]));
}

#[test]
fn a_late_reconnect_of_an_older_feed_restarts_no_rank() {
    let (f, upper, new) = moved();
    for rank in [0, 1] {
        let next = new.admit(f.lower, rank, facts(11), &wide(i64::from(rank) + 21, 16));
        assert_eq!(next, BatchOutcome::Applied);
    }
    f.first.reconnected(f.lower);
    for rank in [0, 1] {
        let again = new.admit(f.lower, rank, facts(10), &wide(i64::from(rank) + 11, 16));
        assert_eq!(again, BatchOutcome::Skipped, "a batch sent twice");
    }
    assert_eq!(f.blocks(upper), (2, 2));
}

#[test]
fn an_older_feed_reads_no_cursor_and_its_close_takes_nothing() {
    let (f, upper, new) = moved();
    assert_eq!(f.first.cursor(f.lower, 0), None);
    let read = new.cursor(f.lower, 0).map(|cursor| cursor.applied);
    assert_eq!(read, Some(10));
    f.first.removed(f.lower);
    assert_eq!(f.blocks(upper), (1, 1));
    new.removed(f.lower);
    assert_eq!(f.blocks(upper), (0, 0));
}

#[test]
fn an_older_feed_stays_shut_out_behind_the_newer_ones_close_and_its_own_takes_the_rows() {
    let (f, upper, new) = moved();
    new.removed(f.lower);
    let late = f.first.admit(f.lower, 0, facts(11), &wide(21, 16));
    assert_eq!(late, BatchOutcome::Skipped);
    f.first.resync(f.lower, None, ResyncReason::DataLoss);
    assert_eq!(f.blocks(upper), (1, 1));
    f.first.removed(f.lower);
    assert_eq!(f.blocks(upper), (0, 0));
}

#[test]
fn a_reset_behind_its_feeds_own_close_leaves_a_later_feed() {
    let f = Ranked::new();
    f.first.removed(f.lower);
    let later = f.feed_at(URL);
    let outcome = later.admit(f.lower, 0, facts(10), &wide(1, 16));
    assert_eq!(outcome, BatchOutcome::Applied);
    f.first.resync(f.lower, None, ResyncReason::OutOfRange);
    assert_eq!(f.tables.indexed_blocks(f.lower, 0), 1);
}
