use super::*;
use crate::{
    store::{WorkerRow, WorkerStatus},
    worker_host::{
        kv_cursor::GAP_CLEAR_THRESHOLD, kv_tables::INDEX_WORKERS, objects::tests::held_write_locked,
    },
};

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
        let (_, row) = host
            .open(host.enroll(&worker, MODEL), &worker, MODEL)
            .expect("the rank 0 row's feed");
        assert_eq!(row, lower);
        Self {
            store,
            tables,
            sink: Arc::clone(&host.sink),
            host,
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

    fn open_at(&self, address: &str) {
        let _ = self.open_feed_at(address);
    }

    fn open_feed_at(&self, address: &str) -> Arc<KvAdapter> {
        let object = self.host.objects.registry().get_by_url(address);
        let object = object.expect("the object at the address");
        let ticket = self.host.enroll(&object, MODEL);
        assert_eq!(ticket, Ok(self.lower));
        self.host
            .open(ticket, &object, MODEL)
            .expect("the row's feed")
            .0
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
fn a_ranks_row_taken_anew_behind_a_last_removal_leaves_that_stream() {
    let f = Ranked::new();
    let upper = f.upper();
    let beside = f.beside();
    let (feed, place) = (f.feed(), (upper, 1));
    let blocks = || f.tables.indexed_blocks(upper, 1);
    let first = f.sink.admit(f.lower, 1, facts(10), &wide(1, 16));
    assert_eq!(first, BatchOutcome::Applied);
    f.sink.removed(f.lower);
    assert_eq!((blocks(), f.stream_of(upper)), (0, None));
    let late = f.sink.applied(f.lower, place).expect("the row, anew");
    let outcome = f
        .sink
        .admit_under(f.lower, place, &feed, late, facts(20), &wide(2, 16));
    assert_eq!(outcome, BatchOutcome::Applied);
    assert_eq!((blocks(), f.stream_of(upper)), (1, Some((f.lower, 1))));
    assert_eq!(f.sink.routed(f.lower, 1), Some(upper));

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
        assert_eq!(f.tables.indexed_blocks(row, 1), 1, "it keeps its block");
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
    assert_eq!(f.tables.indexed_blocks(upper, 1), 1, "it keeps its block");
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
    assert_eq!(f.tables.indexed_blocks(upper, 1), 1);
    assert_eq!(f.sink.rows.lock().fed.get(&f.lower), Some(&vec![upper]));

    f.sink.removed(f.lower);
    assert_eq!(f.admit(1, 2, store(2)), BatchOutcome::Applied);
    assert_eq!(f.tables.indexed_blocks(upper, 1), 2);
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
    assert_eq!(f.tables.indexed_blocks(second, 1), 1);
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
    assert!(state.1, "the adapter keeps the state");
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
    assert!(state.0.lock().released, "the mark's state is released");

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
    let (state, _) = state.expect("the row's state");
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
    let (state, kept) = state.expect("the row's state");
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
        let held = (Arc::clone(&state), kept);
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
    let held = (Arc::clone(&first), true);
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
    let (state, _) = state.expect("the row's state");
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

#[test]
fn late_upper_rank_after_skipped_batch_schedules_in_place_resync_once() {
    let f = Ranked::new();
    let store = |hash| Data::Stored(wide_store(hash, 16));
    let snapshot_facts = |sequence| BatchFacts {
        snapshot: Some(SnapshotChunk::default()),
        ..facts(sequence)
    };

    let watch = f
        .sink
        .take_resync(f.lower)
        .expect("rank-0 feed exposes an in-place resync watch");
    assert!(!watch.resynced);
    assert_eq!(watch.applied, 0);
    assert_eq!(*watch.changes.borrow(), 0);

    assert_eq!(
        f.sink
            .admit(f.lower, 0, snapshot_facts(10), &batch([store(1)])),
        BatchOutcome::Applied
    );
    assert_eq!(
        f.sink
            .admit(f.lower, 1, snapshot_facts(10), &batch([store(2)])),
        BatchOutcome::Skipped
    );
    assert_eq!(*watch.changes.borrow(), 0);

    let upper = f.upper();
    assert_eq!(
        *watch.changes.borrow(),
        1,
        "late upper-rank registration advances the resync watch"
    );

    let applied = f.sink.take_resync(f.lower).expect("resync watch");
    assert!(applied.resynced);
    assert_eq!(applied.applied, 1);
    assert_eq!(*applied.changes.borrow(), 1);
    assert_eq!(f.sink.cursor(f.lower, 0).map(|c| c.applied), Some(0));
    assert_eq!(
        f.tables.indexed_blocks(f.lower, 0),
        1,
        "the blocks stay until the fresh snapshot replaces them"
    );

    let second = f.sink.take_resync(f.lower).expect("resync watch");
    assert!(!second.resynced, "second take_resync is a no-op");
    assert_eq!(second.applied, 1);

    assert_eq!(
        f.sink
            .admit(f.lower, 1, snapshot_facts(11), &batch([store(2)])),
        BatchOutcome::Applied
    );
    assert_eq!(f.tables.indexed_blocks(upper, 1), 1);

    // Shadowed duplicate row at rank 1 must not trigger a spurious resync.
    let _shadow = f.write(rank_facts("http://a:8000#1-shadow", URL, 1));
    assert_eq!(*second.changes.borrow(), 1);
}

#[test]
fn competing_rank_zero_preserves_existing_upper_rank_lanes_on_late_registration() {
    let f = Ranked::new();
    let upper = f.upper();
    let beside = f.beside();
    let store = |hash| Data::Stored(wide_store(hash, 16));
    let snapshot_facts = |sequence| BatchFacts {
        snapshot: Some(SnapshotChunk::default()),
        ..facts(sequence)
    };

    assert_eq!(
        f.sink
            .admit(f.lower, 1, snapshot_facts(10), &batch([store(1)])),
        BatchOutcome::Applied
    );
    assert_eq!(f.admit(1, 11, store(2)), BatchOutcome::Applied);
    assert_eq!(f.tables.indexed_blocks(upper, 1), 2);
    assert_eq!(f.stream_of(upper), Some((f.lower, 1)));

    // Only `beside` skips rank 2 before `third` registers.
    assert_eq!(
        f.sink
            .admit(beside, 0, snapshot_facts(10), &batch([store(3)])),
        BatchOutcome::Applied
    );
    assert_eq!(
        f.sink
            .admit(beside, 2, snapshot_facts(10), &batch([store(4)])),
        BatchOutcome::Skipped
    );

    let third = f.write(rank_facts(THIRD, URL, 2));

    let lower_watch = f.sink.take_resync(f.lower).expect("lower rank-0 watch");
    assert!(
        !lower_watch.resynced,
        "competing rank-0 stream that did not skip rank 2 must not resync"
    );
    assert_eq!(f.tables.indexed_blocks(upper, 1), 2);
    assert_eq!(f.stream_of(upper), Some((f.lower, 1)));

    let beside_watch = f.sink.take_resync(beside).expect("beside rank-0 watch");
    assert!(beside_watch.resynced);
    assert_eq!(f.sink.cursor(beside, 0).map(|c| c.applied), Some(0));
    assert_eq!(
        f.tables.indexed_blocks(upper, 1),
        2,
        "resync on competing rank-0 must not clear upper lane owned by live sibling"
    );
    assert_eq!(f.stream_of(upper), Some((f.lower, 1)));

    // Fresh snapshot on `beside` must not steal `upper` from `f.lower`, while populating `third`.
    assert_eq!(
        f.sink
            .admit(beside, 1, snapshot_facts(12), &batch([store(99)])),
        BatchOutcome::Skipped
    );
    assert_eq!(f.tables.indexed_blocks(upper, 1), 2);
    assert_eq!(f.stream_of(upper), Some((f.lower, 1)));
    assert_eq!(
        f.sink
            .admit(beside, 2, snapshot_facts(12), &batch([store(4)])),
        BatchOutcome::Applied
    );
    assert_eq!(f.tables.indexed_blocks(third, 2), 1);
    assert_eq!(f.stream_of(third), Some((beside, 1)));

    // Even when BOTH rank-0 streams skip a late rank 3 and both resync, each preserves ownership
    // of its own existing upper-rank lane.
    assert_eq!(
        f.sink
            .admit(f.lower, 3, snapshot_facts(13), &batch([store(5)])),
        BatchOutcome::Skipped
    );
    assert_eq!(
        f.sink
            .admit(beside, 3, snapshot_facts(13), &batch([store(5)])),
        BatchOutcome::Skipped
    );
    let rank3 = f.write(rank_facts("http://a:8000#3", URL, 3));
    assert!(f.sink.take_resync(f.lower).expect("lower watch").resynced);
    assert!(f.sink.take_resync(beside).expect("beside watch").resynced);
    assert_eq!(f.stream_of(upper), Some((f.lower, 1)));
    assert_eq!(f.stream_of(third), Some((beside, 1)));
    assert_eq!(
        f.sink
            .admit(beside, 1, snapshot_facts(14), &batch([store(88)])),
        BatchOutcome::Skipped,
        "beside cannot steal upper while lower is reconnecting"
    );
    assert_eq!(
        f.sink
            .admit(f.lower, 2, snapshot_facts(14), &batch([store(77)])),
        BatchOutcome::Skipped,
        "lower cannot steal third while beside is reconnecting"
    );
    assert_eq!(
        f.sink
            .admit(f.lower, 3, snapshot_facts(14), &batch([store(5)])),
        BatchOutcome::Applied
    );
    assert_eq!(f.tables.indexed_blocks(rank3, 3), 1);
}

fn fill_index_leaving_zero_slots(tables: &KvTables) -> WorkerId {
    use std::time::Instant;

    let now = Instant::now();
    let mut first = WorkerId(0);
    for n in 1..INDEX_WORKERS {
        let id = WorkerId(10_000 + u64::try_from(n).expect("index slot fits u64"));
        if first.0 == 0 {
            first = id;
        }
        let key = format!("http://fill-{n}:8000");
        let row = WorkerRow {
            id,
            facts: rank_facts(&key, &key, 0),
            status: WorkerStatus::Ready,
            overloaded: false,
            revision: 1,
            admitted_at: now,
            maker: Registrant::Control,
        };
        assert!(tables.member(&row).is_some(), "slot {n} must intern");
    }
    first
}

#[test]
fn late_upper_rank_acquiring_lane_after_full_index_skip_schedules_resync() {
    let f = Ranked::new();
    let store = |hash| Data::Stored(wide_store(hash, 16));
    let snapshot_facts = |sequence| BatchFacts {
        snapshot: Some(SnapshotChunk::default()),
        ..facts(sequence)
    };
    let freed = fill_index_leaving_zero_slots(&f.tables);

    let upper = f.upper();
    assert_eq!(f.host.objects.rank_row(f.lower, 1), Some(upper));
    assert!(!f.tables.has_lane(upper, 1));

    let watch = f.sink.take_resync(f.lower).expect("watch");
    assert_eq!(
        f.sink
            .admit(f.lower, 0, snapshot_facts(10), &batch([store(1)])),
        BatchOutcome::Applied
    );
    assert_eq!(
        f.sink
            .admit(f.lower, 1, snapshot_facts(10), &batch([store(2)])),
        BatchOutcome::Skipped
    );
    assert_eq!(
        *watch.changes.borrow(),
        0,
        "missing-lane skip must not trigger resync before a lane is available"
    );
    assert_eq!(
        f.sink
            .admit(f.lower, 1, snapshot_facts(11), &batch([store(3)])),
        BatchOutcome::Skipped
    );
    assert_eq!(*watch.changes.borrow(), 0);

    f.tables.forget(freed);
    let mut restated = rank_facts(UPPER, URL, 1);
    restated.labels.insert("slot".into(), "open".into());
    assert_eq!(f.write(restated), upper);
    assert!(f.tables.has_lane(upper, 1));
    assert_eq!(
        *watch.changes.borrow(),
        1,
        "acquiring a lane after a missing-lane skip must schedule resync"
    );
    assert!(f.sink.take_resync(f.lower).expect("watch").resynced);
    assert_eq!(
        f.sink
            .admit(f.lower, 1, snapshot_facts(12), &batch([store(2)])),
        BatchOutcome::Applied
    );
    assert_eq!(f.tables.indexed_blocks(upper, 1), 1);
}

#[test]
fn first_batch_records_seen_rank_before_releasing_lane_for_replacement() {
    use std::time::{Duration, Instant};

    let f = Ranked::new();
    let upper = f.upper();
    let store = |hash| Data::Stored(wide_store(hash, 16));
    let snapshot_facts = |sequence| BatchFacts {
        snapshot: Some(SnapshotChunk::default()),
        ..facts(sequence)
    };

    assert_eq!(
        f.sink
            .admit(f.lower, 1, snapshot_facts(10), &batch([store(1)])),
        BatchOutcome::Applied
    );
    f.sink.resync(f.lower, None, ResyncReason::Snapshot);
    let watch = f.sink.take_resync(f.lower).expect("watch");
    assert_eq!(*watch.changes.borrow(), 0);

    let applied = Arc::clone(
        &f.sink
            .rows
            .lock()
            .written
            .get(&upper)
            .expect("upper owned by rank 0")
            .applied,
    );
    let streams = f.sink.resyncs.streams.lock();
    let f_ref = &f;
    let released_early = std::thread::scope(|scope| {
        let admit_thread = scope.spawn(|| {
            assert_eq!(
                f_ref.sink.admit(
                    f_ref.lower,
                    1,
                    snapshot_facts(20),
                    &batch([store(2), store(3)])
                ),
                BatchOutcome::Applied
            );
        });
        let enter_deadline = Instant::now() + Duration::from_secs(2);
        while applied.try_lock().is_some()
            && applied.blocks.load(Ordering::Acquire) < 2
            && Instant::now() < enter_deadline
        {
            std::thread::yield_now();
        }
        let replace_thread = scope.spawn(|| {
            let mut changed = rank_facts(UPPER, URL, 1);
            changed.models = vec!["n".into()];
            assert_eq!(f_ref.write(changed), upper);
        });
        let probe_deadline = Instant::now() + Duration::from_millis(50);
        let mut released = false;
        while Instant::now() < probe_deadline {
            if applied.blocks.load(Ordering::Acquire) >= 2 {
                released = true;
                break;
            }
            std::thread::sleep(Duration::from_millis(1));
        }
        drop(streams);
        admit_thread.join().expect("admit thread");
        replace_thread.join().expect("replace thread");
        released
    });
    assert!(
        !released_early,
        "first batch must record seen_ranks while the admitted lane lock is held"
    );
    assert_eq!(
        *watch.changes.borrow(),
        1,
        "concurrent lane replacement must observe seen_ranks and schedule resync"
    );
    assert!(f.sink.take_resync(f.lower).expect("watch").resynced);
}

#[test]
fn on_time_upper_rank_registration_during_first_snapshot_triggers_no_resync() {
    use std::time::{Duration, Instant};

    let store = |hash| Data::Stored(wide_store(hash, 16));
    let snapshot_facts = |sequence| BatchFacts {
        snapshot: Some(SnapshotChunk::default()),
        ..facts(sequence)
    };

    // Case 1: Objects::put_beside captures prior observations under Objects::held write lock.
    let f = Ranked::new();
    assert_eq!(
        f.sink
            .admit(f.lower, 0, snapshot_facts(10), &batch([store(1)])),
        BatchOutcome::Applied
    );
    let watch = f.sink.take_resync(f.lower).expect("watch");
    let books = f.tables.resync_books.lock();
    let f_ref = &f;
    let (upper, outcome) = std::thread::scope(|scope| {
        let reg_thread = scope.spawn(|| f_ref.upper());
        let deadline = Instant::now() + Duration::from_secs(2);
        let mut held_locked = false;
        while Instant::now() < deadline {
            if held_write_locked(&f_ref.host.objects) {
                std::thread::sleep(Duration::from_millis(10));
                if held_write_locked(&f_ref.host.objects) {
                    held_locked = true;
                    break;
                }
            } else if reg_thread.is_finished() {
                break;
            }
            std::thread::yield_now();
        }
        let (done_tx, done_rx) = mpsc::channel();
        let admit_thread = scope.spawn(move || {
            let outcome = f_ref
                .sink
                .admit(f_ref.lower, 1, snapshot_facts(10), &batch([store(2)]));
            let _ = done_tx.send(outcome);
            outcome
        });
        let admit_waited = if held_locked {
            std::thread::sleep(Duration::from_millis(10));
            done_rx.try_recv().is_err()
        } else {
            let _ = done_rx.recv_timeout(Duration::from_secs(2));
            true
        };
        drop(books);
        let upper = reg_thread.join().expect("put_beside thread");
        let outcome = admit_thread.join().expect("admit thread");
        assert!(
            admit_waited,
            "admit must wait until Objects::held write lock drops"
        );
        (upper, outcome)
    });
    assert_eq!(outcome, BatchOutcome::Applied);
    assert_eq!(f.tables.indexed_blocks(upper, 1), 1);
    assert_eq!(
        *watch.changes.borrow(),
        0,
        "on-time registration via put_beside must not trigger a spurious resync"
    );
    assert!(!f.sink.take_resync(f.lower).expect("watch").resynced);

    // Case 2: Objects::restate captures prior observations under Objects::held write lock.
    let f = Ranked::new();
    let freed = fill_index_leaving_zero_slots(&f.tables);
    let upper = f.upper();
    assert!(!f.tables.has_lane(upper, 1));
    f.tables.forget(freed);
    assert_eq!(
        f.sink
            .admit(f.lower, 0, snapshot_facts(10), &batch([store(1)])),
        BatchOutcome::Applied
    );
    let mut cut = f.host.objects.checkpoint(&f.store);
    let row = cut
        .rows
        .iter_mut()
        .find(|row| row.id == upper)
        .expect("upper row in checkpoint");
    row.maker = Registrant::provider("p", "k").expect("provider");

    let watch = f.sink.take_resync(f.lower).expect("watch");
    let books = f.tables.resync_books.lock();
    let f_ref = &f;
    let outcome = std::thread::scope(|scope| {
        let restate_thread = scope.spawn(|| {
            assert!(f_ref.host.objects.watch_from(&f_ref.store, cut));
        });
        let deadline = Instant::now() + Duration::from_secs(2);
        let mut held_locked = false;
        while Instant::now() < deadline {
            if held_write_locked(&f_ref.host.objects) {
                std::thread::sleep(Duration::from_millis(10));
                if held_write_locked(&f_ref.host.objects) {
                    held_locked = true;
                    break;
                }
            } else if f_ref.tables.has_lane(upper, 1) {
                break;
            }
            std::thread::yield_now();
        }
        let (done_tx, done_rx) = mpsc::channel();
        let admit_thread = scope.spawn(move || {
            let outcome = f_ref
                .sink
                .admit(f_ref.lower, 1, snapshot_facts(10), &batch([store(2)]));
            let _ = done_tx.send(outcome);
            outcome
        });
        let admit_waited = if held_locked {
            std::thread::sleep(Duration::from_millis(10));
            done_rx.try_recv().is_err()
        } else {
            let _ = done_rx.recv_timeout(Duration::from_secs(2));
            true
        };
        drop(books);
        restate_thread.join().expect("restate thread");
        let outcome = admit_thread.join().expect("admit thread");
        assert!(
            admit_waited,
            "admit must wait until Objects::held write lock drops"
        );
        outcome
    });
    assert_eq!(outcome, BatchOutcome::Applied);
    assert_eq!(f.tables.indexed_blocks(upper, 1), 1);
    assert_eq!(
        *watch.changes.borrow(),
        0,
        "on-time lane creation via restate must not trigger a spurious resync"
    );
    assert!(!f.sink.take_resync(f.lower).expect("watch").resynced);
}

#[test]
fn restating_the_active_row_beside_a_shadow_requests_no_resync() {
    let f = Ranked::new();
    let upper = f.upper();
    let shadow = f.write(rank_facts("http://a:8000#1-shadow", URL, 1));
    let store = |hash| Data::Stored(wide_store(hash, 16));
    let chunk = BatchFacts {
        snapshot: Some(SnapshotChunk::default()),
        ..facts(10)
    };
    for rank in [0, 1] {
        assert_eq!(
            f.sink.admit(f.lower, rank, chunk, &batch([store(1)])),
            BatchOutcome::Applied
        );
    }
    let watch = f.sink.take_resync(f.lower).expect("watch");

    let mut relabeled = rank_facts(UPPER, URL, 1);
    relabeled.labels.insert("zone".into(), "a".into());
    assert_eq!(f.write(relabeled), upper);
    assert_eq!(
        f.host.objects.rank_row(f.lower, 1),
        Some(upper),
        "relabeling an active rank must preserve its routing ahead of a duplicate"
    );
    assert_eq!(
        *watch.changes.borrow(),
        0,
        "a row restated in place joins nothing"
    );

    let mut cut = f.host.objects.checkpoint(&f.store);
    let row = cut
        .rows
        .iter_mut()
        .find(|row| row.id == upper)
        .expect("upper row in checkpoint");
    row.maker = Registrant::provider("p", "k").expect("provider");
    assert!(f.host.objects.watch_from(&f.store, cut));
    assert_eq!(
        f.host.objects.rank_row(f.lower, 1),
        Some(upper),
        "restating an active rank must preserve its routing ahead of a duplicate"
    );
    assert_eq!(*watch.changes.borrow(), 0);

    assert_eq!(
        f.admit(1, 11, Data::Removed(removed(&[1]))),
        BatchOutcome::Applied
    );
    assert_eq!(f.tables.indexed_blocks(upper, 1), 0);
    assert_eq!(f.tables.indexed_blocks(shadow, 1), 0);
}

#[test]
fn departing_or_moved_active_upper_rank_promotes_shadow_and_resyncs() {
    let f = Ranked::new();
    let upper = f.upper();
    let shadow = f.write(rank_facts("http://a:8000#1-shadow", URL, 1));
    let store = |hash| Data::Stored(wide_store(hash, 16));
    let chunk = BatchFacts {
        snapshot: Some(SnapshotChunk::default()),
        ..facts(10)
    };
    for rank in [0, 1] {
        assert_eq!(
            f.sink.admit(f.lower, rank, chunk, &batch([store(1)])),
            BatchOutcome::Applied
        );
    }
    let watch = f.sink.take_resync(f.lower).expect("watch");

    let rev = f.host.objects.read_row(upper).expect("active").revision;
    assert!(f.host.objects.remove(&f.store, upper, rev).is_some());
    assert_eq!(f.host.objects.rank_row(f.lower, 1), Some(shadow));
    assert_eq!(
        *watch.changes.borrow(),
        1,
        "departing active rank must promote its duplicate and request a resync"
    );
    assert!(f.sink.take_resync(f.lower).expect("watch").resynced);

    // Same for moving the active row to another rank while a shadow stands behind it.
    let shadow2 = f.write(rank_facts("http://a:8000#1-shadow2", URL, 1));
    assert_eq!(
        f.sink.admit(f.lower, 1, chunk, &batch([store(2)])),
        BatchOutcome::Applied
    );
    let watch = f.sink.take_resync(f.lower).expect("watch");
    assert_eq!(
        f.write(rank_facts("http://a:8000#1-shadow", URL, 2)),
        shadow
    );
    assert_eq!(f.host.objects.rank_row(f.lower, 1), Some(shadow2));
    assert_eq!(
        *watch.changes.borrow(),
        watch.applied + 1,
        "re-ranking an active row must promote its duplicate and request a resync"
    );
    assert!(f.sink.take_resync(f.lower).expect("watch").resynced);
}

#[test]
fn delayed_reconnect_from_superseded_feed_preserves_replacement_observations() {
    let f = Ranked::new();
    let old_feed = f.open_feed_at(URL);
    let store = |hash| Data::Stored(wide_store(hash, 16));
    let chunk = BatchFacts {
        snapshot: Some(SnapshotChunk::default()),
        ..facts(10)
    };
    assert_eq!(
        old_feed.admit(f.lower, 0, chunk, &batch([store(1)])),
        BatchOutcome::Applied
    );

    f.cut_to(OTHER);
    let new_feed = f.open_feed_at(OTHER);
    new_feed.reconnected(f.lower);
    assert_eq!(
        new_feed.admit(f.lower, 0, chunk, &batch([store(2)])),
        BatchOutcome::Applied
    );
    assert_eq!(
        new_feed.admit(f.lower, 1, chunk, &batch([store(3)])),
        BatchOutcome::Skipped
    );
    let watch = new_feed.take_resync(f.lower).expect("new watch");

    // Delayed callbacks from the superseded feed must not erase the replacement's state.
    old_feed.reconnected(f.lower);
    old_feed.resync(f.lower, None, ResyncReason::OutOfRange);
    let _upper = f.write(rank_facts(FOURTH, OTHER, 1));
    assert_eq!(
        *watch.changes.borrow(),
        1,
        "delayed reconnect from an old feed must not wipe the replacement's observations"
    );
    assert_eq!(f.tables.indexed_blocks(f.lower, 0), 1);
    assert_eq!(
        old_feed.admit(f.lower, 0, facts(11), &batch([store(4)])),
        BatchOutcome::Skipped
    );
    assert!(old_feed.take_resync(f.lower).is_none());
    assert!(new_feed.take_resync(f.lower).expect("new watch").resynced);

    old_feed.removed(f.lower);
    assert_eq!(f.feed().open.load(Ordering::Relaxed), 2);
    assert_eq!(
        new_feed.admit(f.lower, 0, chunk, &batch([store(5)])),
        BatchOutcome::Applied
    );
}

#[test]
fn live_only_pending_degradation_survives_previous_writer_removal_until_rebuild() {
    let f = Ranked::new();
    let engine_b = f.other(OTHER);
    let upper = f.upper();
    let store = |hash| Data::Stored(wide_store(hash, 16));

    // Engine A feeds upper cleanly; live-only engine B skips rank 1's delta before upper moves.
    assert_eq!(f.admit(1, 1, store(1)), BatchOutcome::Applied);
    assert_eq!(
        f.sink.admit(engine_b, 1, facts(1), &batch([store(2)])),
        BatchOutcome::Skipped
    );

    // Move upper from engine A to engine B, then close engine A before B claims upper.
    assert_eq!(f.write(rank_facts(UPPER, OTHER, 1)), upper);
    f.sink.removed(f.lower);
    #[cfg(feature = "controller")]
    assert_eq!(
        f.tables.lane_metrics().get(&upper),
        Some(&(0, true)),
        "removing the previous writer must not clear the live-only successor's pending degradation"
    );

    assert_eq!(
        f.sink.admit(engine_b, 1, facts(2), &batch([store(3)])),
        BatchOutcome::Applied
    );
    let cursor = f.tables.cursor(upper, 1).expect("rank 1 cursor");
    assert!(
        cursor.degraded,
        "claiming after the previous writer closed must preserve degradation"
    );
    #[cfg(feature = "controller")]
    assert_eq!(f.tables.lane_metrics().get(&upper), Some(&(1, true)));

    // An authoritative rebuild (publisher restart) clears the degradation.
    assert_eq!(
        f.sink.admit(engine_b, 1, facts(1), &batch([store(4)])),
        BatchOutcome::Applied
    );
    assert!(
        !f.tables
            .cursor(upper, 1)
            .expect("restarted cursor")
            .degraded
    );
    #[cfg(feature = "controller")]
    assert_eq!(f.tables.lane_metrics().get(&upper), Some(&(1, false)));
}

#[test]
fn a_cache_clear_as_a_late_ranks_first_batch_ends_its_degradation() {
    let f = Ranked::new();
    let store = |hash| Data::Stored(wide_store(hash, 16));
    assert_eq!(f.admit(1, 1, store(1)), BatchOutcome::Skipped);
    let upper = f.upper();
    #[cfg(feature = "controller")]
    assert_eq!(f.tables.lane_metrics().get(&upper), Some(&(0, true)));

    let clear = batch([Data::Cleared(KvCacheCleared::default())]);
    assert_eq!(
        f.sink.admit(f.lower, 1, facts_of(2, &clear), &clear),
        BatchOutcome::Applied
    );
    let cursor = f.tables.cursor(upper, 1).expect("rank 1 cursor");
    assert!(
        !cursor.degraded,
        "an engine that cleared its cache holds no block the lane misses"
    );
    assert_eq!(f.admit(1, 3, store(2)), BatchOutcome::Applied);
    assert!(!f.tables.cursor(upper, 1).expect("rank 1 cursor").degraded);
    #[cfg(feature = "controller")]
    assert_eq!(f.tables.lane_metrics().get(&upper), Some(&(1, false)));
}

#[test]
fn a_gap_that_clears_a_late_rank_leaves_its_stream_partial_for_the_next_claim() {
    let f = Ranked::new();
    let engine_b = f.other(OTHER);
    let store = |hash| Data::Stored(wide_store(hash, 16));
    assert_eq!(f.admit(1, 1, store(1)), BatchOutcome::Skipped);
    let upper = f.upper();
    assert_eq!(f.admit(1, 2, store(2)), BatchOutcome::Applied);

    let past_gap = 4 + GAP_CLEAR_THRESHOLD;
    assert!(matches!(
        f.admit(1, past_gap, store(3)),
        BatchOutcome::Gap { expected: 3, .. }
    ));
    assert_eq!(f.admit(1, past_gap, store(3)), BatchOutcome::Applied);
    assert!(f.tables.cursor(upper, 1).expect("rank 1 cursor").degraded);

    // The resumed connection has seen no batch of rank 1 when the row comes back from engine B.
    f.sink.reconnected(f.lower);
    assert_eq!(f.write(rank_facts(UPPER, OTHER, 1)), upper);
    assert_eq!(
        f.sink.admit(engine_b, 1, facts(1), &batch([store(4)])),
        BatchOutcome::Applied
    );
    assert!(!f.tables.cursor(upper, 1).expect("rank 1 cursor").degraded);
    assert_eq!(f.write(rank_facts(UPPER, URL, 1)), upper);
    assert_eq!(f.admit(1, past_gap + 1, store(5)), BatchOutcome::Applied);
    assert_eq!(f.tables.indexed_blocks(upper, 1), 1);
    assert!(
        f.tables.cursor(upper, 1).expect("rank 1 cursor").degraded,
        "a gap that cleared the lane rebuilt nothing"
    );
}

#[test]
fn departing_active_upper_rank_on_live_only_stream_degrades_promoted_shadow() {
    let f = Ranked::new();
    let upper = f.upper();
    let shadow = f.write(rank_facts("http://a:8000#1-shadow", URL, 1));
    let store = |hash| Data::Stored(wide_store(hash, 16));
    assert_eq!(f.admit(1, 1, store(1)), BatchOutcome::Applied);

    let rev = f.host.objects.read_row(upper).expect("active").revision;
    assert!(f.host.objects.remove(&f.store, upper, rev).is_some());
    #[cfg(feature = "controller")]
    assert_eq!(f.tables.lane_metrics().get(&shadow), Some(&(0, true)));

    assert_eq!(f.admit(1, 2, store(2)), BatchOutcome::Applied);
    assert!(
        f.tables.cursor(shadow, 1).expect("shadow cursor").degraded,
        "promoted duplicate on a live-only stream must be marked degraded"
    );
}

#[test]
fn a_feed_at_another_address_requests_no_resync_on_the_snapshot_of_the_one_before() {
    let f = Ranked::new();
    let store = |hash| Data::Stored(wide_store(hash, 16));
    let chunk = BatchFacts {
        snapshot: Some(SnapshotChunk::default()),
        ..facts(10)
    };
    assert_eq!(
        f.sink.admit(f.lower, 0, chunk, &batch([store(1)])),
        BatchOutcome::Applied
    );

    f.cut_to(OTHER);
    let new_feed = f.open_feed_at(OTHER);
    let watch = new_feed.take_resync(f.lower).expect("watch");
    new_feed.reconnected(f.lower);
    assert_eq!(
        new_feed.admit(f.lower, 0, facts(1), &batch([store(2)])),
        BatchOutcome::Applied
    );
    assert_eq!(
        new_feed.admit(f.lower, 1, facts(1), &batch([store(3)])),
        BatchOutcome::Skipped
    );
    let _upper = f.write(rank_facts(FOURTH, OTHER, 1));
    assert_eq!(
        *watch.changes.borrow(),
        0,
        "a connection that served no snapshot is asked for none"
    );
    assert!(!new_feed.take_resync(f.lower).expect("watch").resynced);
    assert_eq!(f.tables.indexed_blocks(f.lower, 0), 1);
}

/// A rank 0 stream whose snapshot skipped rank 1's chunk, as an abandoned snapshot leaves it.
fn skipped_in_a_snapshot() -> Ranked {
    let f = Ranked::new();
    let chunk = BatchFacts {
        snapshot: Some(SnapshotChunk::default()),
        ..facts(10)
    };
    let one = batch([Data::Stored(wide_store(1, 16))]);
    assert_eq!(f.sink.admit(f.lower, 0, chunk, &one), BatchOutcome::Applied);
    assert_eq!(f.sink.admit(f.lower, 1, chunk, &one), BatchOutcome::Skipped);
    f
}

#[test]
fn a_late_join_after_an_abandoned_snapshot_waits_for_its_retry() {
    let f = skipped_in_a_snapshot();
    f.sink
        .resync(f.lower, None, ResyncReason::SnapshotAbandoned);
    let watch = f.sink.take_resync(f.lower).expect("watch");
    let _upper = f.upper();
    assert_eq!(
        *watch.changes.borrow(),
        0,
        "the retry from zero already brings the late rank"
    );
    assert_eq!(f.tables.indexed_blocks(f.lower, 0), 1);
}

#[test]
fn an_in_place_resync_keeps_the_blocks_an_abandoned_snapshot_retained() {
    let f = skipped_in_a_snapshot();
    let _upper = f.upper();
    f.sink
        .resync(f.lower, None, ResyncReason::SnapshotAbandoned);
    assert!(f.sink.take_resync(f.lower).expect("watch").resynced);
    assert_eq!(f.sink.cursor(f.lower, 0).map(|c| c.applied), Some(0));
    assert_eq!(
        f.tables.indexed_blocks(f.lower, 0),
        1,
        "the join's resync resets cursors, never blocks"
    );
    f.sink.resync(f.lower, None, ResyncReason::Snapshot);
    assert_eq!(f.tables.indexed_blocks(f.lower, 0), 0);
}

#[test]
fn an_in_place_resync_holds_a_rows_state_through_its_reset() {
    let f = skipped_in_a_snapshot();
    let _upper = f.upper();
    let state = f.sink.applied(f.lower, (f.lower, 0));
    let (state, _) = state.expect("the row's state");
    // Held again 20 ms later: the reset, which waits at the lane, runs inside the hold.
    let held_at_its_reset = || {
        state.try_lock().is_none().then(|| {
            std::thread::sleep(std::time::Duration::from_millis(20));
            state.try_lock().is_none()
        })
    };
    let resync = || assert!(f.sink.take_resync(f.lower).expect("watch").resynced);
    let held = at_its_clear(&f.tables, f.lower, 0, 11, resync, held_at_its_reset);
    assert!(
        held,
        "another stream could claim the row ahead of the reset"
    );
}

#[test]
fn steady_state_unregistered_upper_rank_skips_without_locking_streams() {
    let f = Ranked::new();
    let store = |hash| Data::Stored(wide_store(hash, 16));
    assert_eq!(
        f.sink.admit(f.lower, 1, facts(1), &batch([store(1)])),
        BatchOutcome::Skipped
    );
    {
        let _streams = f.sink.resyncs.streams.lock();
        assert_eq!(
            f.sink.admit(f.lower, 1, facts(2), &batch([store(2)])),
            BatchOutcome::Skipped
        );
    }
    let generation = f.feed().generation;
    assert!(
        f.sink.resyncs.record_seen_rank(f.lower, generation, 70),
        "first insertion of high rank must return true"
    );
    assert!(
        !f.sink.resyncs.record_seen_rank(f.lower, generation, 70),
        "duplicate insertion of high rank must return false"
    );
}
