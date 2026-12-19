//! Each test records cache events separately using the controller feature's metrics crates.

use metrics_exporter_prometheus::{PrometheusBuilder, PrometheusHandle, PrometheusRecorder};

use super::*;

struct Series {
    recorder: PrometheusRecorder,
    handle: PrometheusHandle,
}

impl Series {
    fn new() -> Self {
        let recorder = PrometheusBuilder::new().build_recorder();
        let handle = recorder.handle();
        Self { recorder, handle }
    }

    fn read(&self, name: &str, labels: &[&str]) -> Option<f64> {
        self.read_for(URL, name, labels)
    }

    fn read_for(&self, worker_url: &str, name: &str, labels: &[&str]) -> Option<f64> {
        let worker = format!("worker=\"{worker_url}\"");
        let open = format!("{name}{{");
        self.handle.render().lines().find_map(|line| {
            let (series, value) = line.rsplit_once(' ')?;
            let named = series.starts_with(&open) && series.contains(&worker);
            let all = labels.iter().all(|label| series.contains(label));
            (named && all).then(|| value.parse().ok()).flatten()
        })
    }

    /// Restrict the search to cache events because the worker object has its own series.
    fn names_the_worker(&self) -> bool {
        let worker = format!("worker=\"{URL}\"");
        let rendered = self.handle.render();
        let mut lines = rendered.lines();
        lines.any(|line| line.starts_with("smg_kv_") && line.contains(&worker))
    }
}

#[test]
fn an_applied_batch_counts_its_blocks_and_sets_the_workers_gauge() {
    let series = Series::new();
    metrics::with_local_recorder(&series.recorder, || {
        let f = Fixture::single(Some(BLOCK_SIZE));
        let (_host, sink) = opened(&f);
        let mut first = wide(1, 32);
        first.events.extend(wide(2, 32).events);
        assert_eq!(
            sink.admit(f.row, 0, facts(1), &first),
            BatchOutcome::Applied
        );
        let stored = series.read("smg_kv_event_blocks_total", &["op=\"stored\""]);
        assert_eq!(stored, Some(2.0));
        let applied = &["disposition=\"applied\""];
        assert_eq!(
            series.read("smg_kv_event_batches_total", applied),
            Some(1.0)
        );
        assert_eq!(series.read("smg_kv_index_blocks", &[]), Some(2.0));
        assert_eq!(
            series.read("smg_kv_event_apply_seconds_count", &[]),
            Some(1.0)
        );

        let gone = batch([Data::Removed(removed(&[2]))]);
        assert_eq!(sink.admit(f.row, 0, facts(2), &gone), BatchOutcome::Applied);
        let removed = series.read("smg_kv_event_blocks_total", &["op=\"removed\""]);
        assert_eq!(removed, Some(1.0));
        assert_eq!(
            series.read("smg_kv_event_batches_total", applied),
            Some(2.0)
        );
        assert_eq!(series.read("smg_kv_index_blocks", &[]), Some(1.0));
    });
}

#[test]
fn a_snapshot_chunk_counts_under_its_own_words_and_publishes_no_pace() {
    let series = Series::new();
    metrics::with_local_recorder(&series.recorder, || {
        let f = Fixture::single(Some(BLOCK_SIZE));
        let (_host, sink) = opened(&f);
        let chunk = BatchFacts {
            snapshot: Some(SnapshotChunk {
                unknown_before: false,
            }),
            ..facts(7)
        };
        assert_eq!(
            sink.admit(f.row, 0, chunk, &wide(1, 32)),
            BatchOutcome::Applied
        );
        let stored = series.read("smg_kv_event_blocks_total", &["op=\"snapshot\""]);
        assert_eq!(stored, Some(1.0));
        let chunks = &["disposition=\"snapshot\""];
        assert_eq!(series.read("smg_kv_event_batches_total", chunks), Some(1.0));
        assert_eq!(series.read("smg_kv_index_blocks", &[]), Some(1.0));
        assert_eq!(series.read("smg_kv_event_apply_seconds_count", &[]), None);
    });
}

#[test]
fn a_snapshot_chunk_publishes_no_event_lag() {
    const STAMPED_AT: f64 = 1_700_000_000.0;

    let series = Series::new();
    metrics::with_local_recorder(&series.recorder, || {
        let f = Fixture::single(Some(BLOCK_SIZE));
        let (_host, sink) = opened(&f);
        let chunk = BatchFacts {
            snapshot: Some(SnapshotChunk {
                unknown_before: false,
            }),
            ..facts(7)
        };
        let mut snapshot_batch = wide(1, 32);
        snapshot_batch.timestamp = STAMPED_AT;
        assert_eq!(
            sink.admit(f.row, 0, chunk, &snapshot_batch),
            BatchOutcome::Applied
        );
        assert_eq!(series.read("smg_kv_event_lag_seconds_count", &[]), None);

        let mut live_batch = wide(2, 32);
        live_batch.timestamp = STAMPED_AT;
        assert_eq!(
            sink.admit(f.row, 0, facts(8), &live_batch),
            BatchOutcome::Applied
        );
        assert_eq!(
            series.read("smg_kv_event_lag_seconds_count", &[]),
            Some(1.0)
        );
    });
}

/// A gap counts the collector's replay request. A batch behind the lane cursor counts as stale.
#[test]
fn a_stale_batch_and_a_gap_count_under_their_own_words() {
    let series = Series::new();
    metrics::with_local_recorder(&series.recorder, || {
        let f = Fixture::single(Some(BLOCK_SIZE));
        let (_host, sink) = opened(&f);
        assert_eq!(
            sink.admit(f.row, 0, facts(1), &wide(1, 32)),
            BatchOutcome::Applied
        );
        assert_eq!(
            sink.admit(f.row, 0, facts(1), &wide(1, 32)),
            BatchOutcome::Skipped
        );
        let stale = &["disposition=\"stale\""];
        assert_eq!(series.read("smg_kv_event_batches_total", stale), Some(1.0));
        assert_eq!(
            sink.admit(f.row, 0, facts(3), &wide(3, 32)),
            BatchOutcome::Gap {
                expected: 2,
                received: 3
            }
        );
        let asked = &["outcome=\"replay_requested\""];
        assert_eq!(series.read("smg_kv_event_gaps_total", asked), Some(1.0));
        let applied = &["disposition=\"applied\""];
        assert_eq!(
            series.read("smg_kv_event_batches_total", applied),
            Some(1.0)
        );
        let stored = series.read("smg_kv_event_blocks_total", &["op=\"stored\""]);
        assert_eq!(stored, Some(1.0));
    });
}

#[test]
fn a_reset_counts_under_its_reason() {
    let series = Series::new();
    metrics::with_local_recorder(&series.recorder, || {
        let f = Fixture::single(Some(BLOCK_SIZE));
        let (_host, sink) = opened(&f);
        sink.resync(f.row, None, ResyncReason::DataLoss);
        sink.resync(f.row, Some(0), ResyncReason::Snapshot);
        sink.resync(f.row, None, ResyncReason::DataLoss);
        let lost = &["reason=\"data_loss\""];
        assert_eq!(series.read("smg_kv_event_resyncs_total", lost), Some(2.0));
        let snapshot = &["reason=\"snapshot\""];
        assert_eq!(
            series.read("smg_kv_event_resyncs_total", snapshot),
            Some(1.0)
        );
    });
}

/// Removal takes the rows lock before the feeds lock. Calling the host recorder under the
/// feeds lock during reset could block removal if the recorder calls back into the adapter.
struct AsksAtItsCounter<'a> {
    sink: &'a KvAdapter,
    row: WorkerId,
    asked: AtomicU32,
    held: AtomicU32,
    ahead: AtomicU32,
}

impl metrics::Recorder for AsksAtItsCounter<'_> {
    fn describe_counter(
        &self,
        _: metrics::KeyName,
        _: Option<metrics::Unit>,
        _: metrics::SharedString,
    ) {
    }

    fn describe_gauge(
        &self,
        _: metrics::KeyName,
        _: Option<metrics::Unit>,
        _: metrics::SharedString,
    ) {
    }

    fn describe_histogram(
        &self,
        _: metrics::KeyName,
        _: Option<metrics::Unit>,
        _: metrics::SharedString,
    ) {
    }

    fn register_counter(&self, _: &metrics::Key, _: &metrics::Metadata<'_>) -> metrics::Counter {
        self.asked.fetch_add(1, Ordering::Relaxed);
        if self.sink.feeds.try_lock().is_none() {
            self.held.fetch_add(1, Ordering::Relaxed);
        }
        if self.sink.tables.indexed_blocks(self.row, 0) != 0 {
            self.ahead.fetch_add(1, Ordering::Relaxed);
        }
        metrics::Counter::noop()
    }

    fn register_gauge(&self, _: &metrics::Key, _: &metrics::Metadata<'_>) -> metrics::Gauge {
        metrics::Gauge::noop()
    }

    fn register_histogram(
        &self,
        _: &metrics::Key,
        _: &metrics::Metadata<'_>,
    ) -> metrics::Histogram {
        metrics::Histogram::noop()
    }
}

/// An early recorder callback could let a feed store blocks that the reset would erase.
#[test]
fn a_reset_writes_its_series_last_with_the_records_let_go() {
    let f = Fixture::single(Some(BLOCK_SIZE));
    let (_host, sink) = opened(&f);
    assert_eq!(
        sink.admit(f.row, 0, facts(1), &wide(1, 32)),
        BatchOutcome::Applied
    );
    // A row without its own feed record emits no reset counter even if another row has a record.
    let other = f.store.upsert(WorkerFacts {
        key: "http://b:8000".into(),
        engine: "http://b:8000".into(),
        incarnation: 1,
        models: vec![MODEL.into()],
        dp_size: 1,
        ..WorkerFacts::default()
    });
    let recorder = AsksAtItsCounter {
        sink: &sink,
        row: f.row,
        asked: AtomicU32::new(0),
        held: AtomicU32::new(0),
        ahead: AtomicU32::new(0),
    };
    let read = |count: &AtomicU32| count.load(Ordering::Relaxed);
    metrics::with_local_recorder(&recorder, || {
        sink.resync(other.id(), None, ResyncReason::DataLoss);
        assert_eq!(read(&recorder.asked), 0, "no record, no series");
        sink.resync(f.row, None, ResyncReason::DataLoss);
    });
    assert_eq!(read(&recorder.asked), 1, "one series");
    assert_eq!(read(&recorder.held), 0, "the records are free");
    assert_eq!(read(&recorder.ahead), 0, "the row is reset");
}

/// The reset counts under the feed's URL even if the last removal takes the record while
/// the reset waits for the lane.
#[test]
fn a_reset_reads_its_record_ahead_of_the_reset() {
    let series = Series::new();
    let f = Fixture::single(Some(BLOCK_SIZE));
    let (_host, sink) = opened(&f);
    let row = f.row;
    assert_eq!(
        sink.admit(row, 0, facts(1), &wide(1, 32)),
        BatchOutcome::Applied
    );
    let record = sink.feeds.lock().get(&row).cloned();
    let record = record.expect("the feed's record");
    let holders = Arc::strong_count(&record);
    let (entered, at_body) = mpsc::channel();
    let (release, held) = mpsc::channel::<()>();
    let bound = || std::time::Instant::now() + std::time::Duration::from_secs(10);
    let tables = &f.tables;
    let (read, taken) = std::thread::scope(|scope| {
        // Own the sender in this scope so unwinding releases the batch before joining threads.
        let release = release;
        scope.spawn(move || {
            let outcome = tables.admit_through(row, 0, facts(2), &mut |_| {
                entered.send(()).expect("the case waits for the body");
                let _ = held.recv();
            });
            assert_eq!(outcome, BatchOutcome::Applied);
        });
        at_body.recv().expect("the body holds the lane");
        let reset = scope.spawn(|| {
            metrics::with_local_recorder(&series.recorder, || {
                sink.resync(row, None, ResyncReason::DataLoss);
            });
        });
        // Look for the reset's extra reference, then for removal. Each check gets ten seconds.
        let (mut read, deadline) = (false, bound());
        while !read && std::time::Instant::now() < deadline {
            read = Arc::strong_count(&record) > holders;
            std::thread::yield_now();
        }
        // Removal takes the record before waiting on the same lane to clear the row.
        let removal = scope.spawn(|| sink.removed(row));
        // Blocking here could hang if the reset held the feeds lock while waiting for the lane.
        let (mut taken, deadline) = (false, bound());
        while !taken && std::time::Instant::now() < deadline {
            let feeds = sink.feeds.try_lock();
            taken = feeds.is_some_and(|feeds| feeds.is_empty());
            std::thread::yield_now();
        }
        // Release the lane before asserting the results so a failure cannot strand a thread.
        release.send(()).expect("the body waits");
        reset.join().expect("the reset ends");
        removal.join().expect("the removal ends");
        (read, taken)
    });
    assert!(read, "the reset held its record while it stood at the lane");
    assert!(taken, "the removal took the record within the bound");
    let lost = &["reason=\"data_loss\""];
    assert_eq!(series.read("smg_kv_event_resyncs_total", lost), Some(1.0));
}

/// If the row lacks the named parent, the new chain can match from its first block.
#[test]
fn a_parentless_store_is_counted_for_the_worker() {
    let series = Series::new();
    metrics::with_local_recorder(&series.recorder, || {
        let f = Fixture::single(Some(BLOCK_SIZE));
        let (_host, sink) = opened(&f);
        let orphan = KvBlocksStored {
            parent_block_hash: Some(99),
            ..wide_store(1, 32)
        };
        let orphan = batch([Data::Stored(orphan)]);
        assert_eq!(
            sink.admit(f.row, 0, facts(1), &orphan),
            BatchOutcome::Applied
        );
        let stores = series.read("smg_kv_event_parentless_stores_total", &[]);
        assert_eq!(stores, Some(1.0));
        let blocks = series.read("smg_kv_event_parentless_blocks_total", &[]);
        assert_eq!(blocks, Some(1.0));
        assert_eq!(first_block_holders(&f, 1), [(f.row, 1)]);
    });
}

/// Each matching row reports its overlap in leading blocks.
fn first_block_holders(f: &Fixture, hash: i64) -> Vec<(WorkerId, u32)> {
    let request = [kv_index::compute_content_hash(&tokens_of(hash)).0];
    f.tables.overlaps(MODEL, &request)
}

#[test]
fn a_parentless_store_behind_held_blocks_is_counted_and_starts_a_chain() {
    let series = Series::new();
    metrics::with_local_recorder(&series.recorder, || {
        let f = Fixture::single(Some(BLOCK_SIZE));
        let (_host, sink) = opened(&f);
        let count = |name: &str| series.read(name, &[]);
        assert_eq!(
            sink.admit(f.row, 0, facts(1), &wide(1, 32)),
            BatchOutcome::Applied
        );
        assert_eq!(count("smg_kv_event_parentless_stores_total"), None);
        let orphan = KvBlocksStored {
            parent_block_hash: Some(99),
            ..wide_store(2, 32)
        };
        let orphan = batch([Data::Stored(orphan)]);
        assert_eq!(
            sink.admit(f.row, 0, facts(2), &orphan),
            BatchOutcome::Applied
        );
        assert_eq!(count("smg_kv_event_parentless_stores_total"), Some(1.0));
        assert_eq!(count("smg_kv_event_parentless_blocks_total"), Some(1.0));
        assert_eq!(f.tables.indexed_blocks(f.row, 0), 2);
        for hash in [1, 2] {
            assert_eq!(first_block_holders(&f, hash), [(f.row, 1)], "block {hash}");
        }
    });
}

/// Both blocks use the fixture's block width.
fn forked(hash: i64, parent: Option<i64>) -> KvBlocksStored {
    let wide = |hash: i64| KvBlock {
        block_size: 32,
        ..block(hash, &tokens_of(hash))
    };
    KvBlocksStored {
        blocks: vec![wide(1), wide(hash)],
        parent_block_hash: parent,
        ..KvBlocksStored::default()
    }
}

/// Size refusals count both at the root and on a retry from the root after a missing parent.
#[test]
fn blocks_declined_at_a_size_cap_are_counted_for_the_worker() {
    // The first chain extends the run. Each later chain's second block needs a table entry.
    // The table holds at most 196,608 entries.
    const CHAINS: i64 = 196_609;
    let series = Series::new();
    metrics::with_local_recorder(&series.recorder, || {
        let f = Fixture::single(Some(BLOCK_SIZE));
        let (_host, sink) = opened(&f);
        let count = |name: &str| series.read(name, &[]);
        let stores = "smg_kv_event_cap_refused_stores_total";
        let blocks = "smg_kv_event_cap_refused_blocks_total";
        let fill = (0..CHAINS).map(|chain| Data::Stored(forked(1_000 + chain, None)));
        assert_eq!(
            sink.admit(f.row, 0, facts(1), &batch(fill)),
            BatchOutcome::Applied
        );
        assert_eq!(
            count(stores),
            None,
            "the table takes its entries up to the cap"
        );
        let held = usize::try_from(CHAINS).expect("a count of chains") + 1;
        assert_eq!(f.tables.indexed_blocks(f.row, 0), held);
        // The first block is held, and the second is declined.
        let over = batch([Data::Stored(forked(2_000_000, None))]);
        assert_eq!(sink.admit(f.row, 0, facts(2), &over), BatchOutcome::Applied);
        assert_eq!((count(stores), count(blocks)), (Some(1.0), Some(1.0)));
        let orphan = batch([Data::Stored(forked(2_000_001, Some(99)))]);
        assert_eq!(
            sink.admit(f.row, 0, facts(3), &orphan),
            BatchOutcome::Applied
        );
        assert_eq!((count(stores), count(blocks)), (Some(2.0), Some(2.0)));
        let parentless = count("smg_kv_event_parentless_stores_total");
        assert_eq!(parentless, Some(1.0));
        assert_eq!(f.tables.indexed_blocks(f.row, 0), held);
    });
}

/// Skip a late batch before consulting the cursor if removal released the state it captured.
#[test]
fn a_batch_that_holds_a_released_state_names_no_series() {
    let series = Series::new();
    metrics::with_local_recorder(&series.recorder, || {
        let f = Fixture::single(Some(BLOCK_SIZE));
        let (_host, sink) = opened(&f);
        let feed = sink.feeds.lock().get(&f.row).cloned();
        let feed = feed.expect("the stream's feed");
        let state = sink.applied(f.row, (f.row, 0)).expect("the row's state");
        sink.removed(f.row);
        let late = wide(1, 32);
        let outcome = sink.admit_under(f.row, (f.row, 0), &feed, state, facts(1), &late);
        assert_eq!(outcome, BatchOutcome::Skipped);
        assert!(!series.names_the_worker());
        assert_eq!(f.tables.cursor(f.row, 0), None);
    });
}

/// With no feed record the adapter skips the batch and attributes the reset to no worker.
#[test]
fn a_stream_that_left_names_no_series() {
    let series = Series::new();
    metrics::with_local_recorder(&series.recorder, || {
        let f = Fixture::single(Some(BLOCK_SIZE));
        let (_host, sink) = opened(&f);
        sink.removed(f.row);
        assert_eq!(
            sink.admit(f.row, 0, facts(1), &wide(1, 32)),
            BatchOutcome::Skipped
        );
        sink.resync(f.row, None, ResyncReason::DataLoss);
        assert!(!series.names_the_worker());
    });
}

/// Refused replay (`OutOfRange`/`DataLoss`) and publisher restart each count the pending gap
/// width once in `smg_kv_event_missed_batches_total` without recording an unrecovered gap outcome.
#[test]
fn a_refused_replay_and_restart_count_pending_gap_as_missed_once() {
    let series = Series::new();
    metrics::with_local_recorder(&series.recorder, || {
        let f = Fixture::single(Some(BLOCK_SIZE));
        let (host, sink) = opened(&f);
        let worker = host
            .objects
            .registry()
            .get_by_url(URL)
            .expect("the worker's object");
        let rt = worker.runtime_state().expect("runtime");
        rt.init_kv_event_stats(true);

        // Gap 3..6 dropped by OutOfRange resync.
        assert_eq!(
            sink.admit(f.row, 0, facts(1), &wide(1, 32)),
            BatchOutcome::Applied
        );
        assert_eq!(
            sink.admit(f.row, 0, facts(2), &wide(2, 32)),
            BatchOutcome::Applied
        );
        assert_eq!(
            sink.admit(f.row, 0, facts(6), &wide(6, 32)),
            BatchOutcome::Gap {
                expected: 3,
                received: 6
            }
        );
        assert_eq!(series.read("smg_kv_event_missed_batches_total", &[]), None);
        assert_eq!(rt.kv_event_totals().expect("stats").missed_batches, 0);

        sink.resync(f.row, None, ResyncReason::OutOfRange);
        assert_eq!(
            series.read("smg_kv_event_missed_batches_total", &[]),
            Some(3.0)
        );
        let totals = rt.kv_event_totals().expect("stats");
        assert_eq!(totals.missed_batches, 3);
        assert_eq!(totals.gaps[KvGapOutcome::UnrecoveredKept as usize], 0);
        assert_eq!(totals.gaps[KvGapOutcome::UnrecoveredCleared as usize], 0);

        // A second resync with no pending gap adds nothing.
        sink.resync(f.row, None, ResyncReason::DataLoss);
        assert_eq!(rt.kv_event_totals().expect("stats").missed_batches, 3);

        // Gap 3..6 dropped by publisher restart.
        assert_eq!(
            sink.admit(f.row, 0, facts(1), &wide(10, 32)),
            BatchOutcome::Applied
        );
        assert_eq!(
            sink.admit(f.row, 0, facts(2), &wide(11, 32)),
            BatchOutcome::Applied
        );
        assert_eq!(
            sink.admit(f.row, 0, facts(6), &wide(12, 32)),
            BatchOutcome::Gap {
                expected: 3,
                received: 6
            }
        );
        sink.reconnected(f.row);
        assert_eq!(
            sink.admit(f.row, 0, facts(1), &wide(13, 32)),
            BatchOutcome::Applied
        );
        assert_eq!(
            series.read("smg_kv_event_missed_batches_total", &[]),
            Some(6.0)
        );
        assert_eq!(rt.kv_event_totals().expect("stats").missed_batches, 6);

        // Gap 3..5 dropped by DataLoss resync.
        assert_eq!(
            sink.admit(f.row, 0, facts(2), &wide(14, 32)),
            BatchOutcome::Applied
        );
        assert_eq!(
            sink.admit(f.row, 0, facts(5), &wide(15, 32)),
            BatchOutcome::Gap {
                expected: 3,
                received: 5
            }
        );
        sink.resync(f.row, None, ResyncReason::DataLoss);
        assert_eq!(
            series.read("smg_kv_event_missed_batches_total", &[]),
            Some(8.0)
        );
        assert_eq!(rt.kv_event_totals().expect("stats").missed_batches, 8);

        // A Snapshot resync delivers the state a pending replay would have: missed count stays 8.
        assert_eq!(
            sink.admit(f.row, 0, facts(1), &wide(16, 32)),
            BatchOutcome::Applied
        );
        assert_eq!(
            sink.admit(f.row, 0, facts(5), &wide(17, 32)),
            BatchOutcome::Gap {
                expected: 2,
                received: 5
            }
        );
        sink.resync(f.row, None, ResyncReason::Snapshot);
        assert_eq!(
            series.read("smg_kv_event_missed_batches_total", &[]),
            Some(8.0)
        );
        assert_eq!(rt.kv_event_totals().expect("stats").missed_batches, 8);

        // An abandoned snapshot resets the cursor to start from zero: missed count stays 8.
        assert_eq!(
            sink.admit(f.row, 0, facts(1), &wide(18, 32)),
            BatchOutcome::Applied
        );
        assert_eq!(
            sink.admit(f.row, 0, facts(5), &wide(19, 32)),
            BatchOutcome::Gap {
                expected: 2,
                received: 5
            }
        );
        sink.resync(f.row, None, ResyncReason::SnapshotAbandoned);
        assert_eq!(
            series.read("smg_kv_event_missed_batches_total", &[]),
            Some(8.0)
        );
        assert_eq!(rt.kv_event_totals().expect("stats").missed_batches, 8);
    });
}

/// A delayed stream-wide reset skips any rank row another stream has already claimed, so it
/// neither clears the new owner's cursor nor charges the new owner's pending gap to the old worker.
#[test]
fn a_delayed_resync_skips_a_rank_claimed_by_another_stream() {
    use super::ranks::{rank_facts, Ranked, OTHER, UPPER};

    let series = Series::new();
    let f = Ranked::new();
    let upper = f.upper();
    let other = f.other(OTHER);
    let rt_a = f
        .host
        .objects
        .registry()
        .get_by_url(URL)
        .expect("engine A worker")
        .runtime_state()
        .expect("engine A runtime");
    let rt_b = f
        .host
        .objects
        .registry()
        .get_by_url(OTHER)
        .expect("engine B worker")
        .runtime_state()
        .expect("engine B runtime");
    rt_a.init_kv_event_stats(true);
    rt_b.init_kv_event_stats(true);

    // Engine A claims rank 0 and rank 1, then layout reassigns rank 1 to engine B.
    assert_eq!(
        f.sink.admit(f.lower, 0, facts(1), &wide(1, 32)),
        BatchOutcome::Applied
    );
    assert_eq!(
        f.sink.admit(f.lower, 1, facts(1), &wide(2, 32)),
        BatchOutcome::Applied
    );
    assert_eq!(f.write(rank_facts(UPPER, OTHER, 1)), upper);

    let cell_a0 = Arc::clone(
        &f.sink
            .rows
            .lock()
            .written
            .get(&f.lower)
            .expect("engine A rank-0 state")
            .applied,
    );
    let (entered, at_body) = mpsc::channel();
    let (release, held) = mpsc::channel::<()>();
    std::thread::scope(|scope| {
        let release = release;
        let tables = &f.tables;
        let lower = f.lower;
        scope.spawn(move || {
            let outcome = tables.admit_through(lower, 0, facts(2), &mut |_| {
                entered.send(()).expect("test waits for rank-0 lane lock");
                let _ = held.recv();
            });
            assert_eq!(outcome, BatchOutcome::Applied);
        });
        at_body.recv().expect("rank-0 lane lock is held");

        // Engine A starts a stream-wide reset; it snapshots its rows and blocks on rank 0's lane.
        let reset = scope.spawn(|| {
            metrics::with_local_recorder(&series.recorder, || {
                f.sink.resync(f.lower, None, ResyncReason::OutOfRange);
            });
        });
        // Rank 0's state lock is held through `tables.resync`, so `try_lock().is_none()` proves
        // `written_by` already snapshotted both rows and `resync` is parked on rank 0's lane lock.
        assert!(within(|| cell_a0.try_lock().is_none()));

        // While A is parked on rank 0, engine B claims rank 1 and opens a pending gap (3..6).
        metrics::with_local_recorder(&series.recorder, || {
            assert_eq!(
                f.sink.admit(other, 1, facts(2), &wide(3, 32)),
                BatchOutcome::Applied
            );
            assert_eq!(
                f.sink.admit(other, 1, facts(6), &wide(4, 32)),
                BatchOutcome::Gap {
                    expected: 3,
                    received: 6
                }
            );
        });

        drop(release);
        reset.join().expect("engine A resync finishes");
    });

    assert_eq!(
        series.read_for(URL, "smg_kv_event_missed_batches_total", &[]),
        None
    );
    assert_eq!(rt_a.kv_event_totals().expect("stats").missed_batches, 0);
    assert_eq!(f.tables.indexed_blocks(upper, 1), 1);
    let cursor_b = f.sink.cursor(other, 1).expect("engine B rank-1 cursor");
    assert_eq!(cursor_b.applied, 2);
    assert!(cursor_b.replay_pending);

    // Engine B's own reset still counts its 3 missed batches under B, not A.
    metrics::with_local_recorder(&series.recorder, || {
        f.sink.resync(other, None, ResyncReason::OutOfRange);
    });
    assert_eq!(
        series.read_for(OTHER, "smg_kv_event_missed_batches_total", &[]),
        Some(3.0)
    );
    assert_eq!(rt_b.kv_event_totals().expect("stats").missed_batches, 3);
    assert_eq!(rt_a.kv_event_totals().expect("stats").missed_batches, 0);
}

/// `KvAdapter::admit_under` records unrecovered kept/cleared gaps, restart and gap-cleared
/// resyncs, missed batches, and stale batches on both the global recorder and `WorkerRuntime`.
#[test]
fn admit_records_unrecovered_gaps_restarts_and_stale_batches_on_runtime() {
    let series = Series::new();
    metrics::with_local_recorder(&series.recorder, || {
        let f = Fixture::single(Some(BLOCK_SIZE));
        let (host, sink) = opened(&f);
        let worker = host
            .objects
            .registry()
            .get_by_url(URL)
            .expect("the worker's object");
        let rt = worker.runtime_state().expect("runtime");
        rt.init_kv_event_stats(true);

        // Unrecovered kept gap: 1 -> 5 (replay), then 5 again -> 3 missed, kept.
        assert_eq!(
            sink.admit(f.row, 0, facts(1), &wide(1, 32)),
            BatchOutcome::Applied
        );
        assert_eq!(
            sink.admit(f.row, 0, facts(5), &wide(2, 32)),
            BatchOutcome::Gap {
                expected: 2,
                received: 5
            }
        );
        assert_eq!(
            sink.admit(f.row, 0, facts(5), &wide(2, 32)),
            BatchOutcome::Applied
        );

        // Unrecovered cleared gap (> 1,024 missed): 5 -> 2_000 (replay), then 2_000 -> 1_994 missed, cleared.
        assert_eq!(
            sink.admit(f.row, 0, facts(2_000), &wide(3, 32)),
            BatchOutcome::Gap {
                expected: 6,
                received: 2_000
            }
        );
        assert_eq!(
            sink.admit(f.row, 0, facts(2_000), &wide(3, 32)),
            BatchOutcome::Applied
        );

        // Restart via clears: true.
        let clear = BatchFacts {
            clears: true,
            ..facts(10)
        };
        assert_eq!(
            sink.admit(f.row, 0, clear, &wide(4, 32)),
            BatchOutcome::Applied
        );

        // Stale duplicate.
        assert_eq!(
            sink.admit(f.row, 0, facts(10), &wide(5, 32)),
            BatchOutcome::Skipped
        );

        let totals = rt.kv_event_totals().expect("stats");
        assert_eq!(totals.gaps[KvGapOutcome::UnrecoveredKept as usize], 1);
        assert_eq!(totals.gaps[KvGapOutcome::UnrecoveredCleared as usize], 1);
        assert_eq!(totals.missed_batches, 3 + 1_994);
        assert_eq!(totals.resyncs[2], 1, "publisher_restart");
        assert_eq!(totals.resyncs[3], 1, "gap_cleared");
        assert_eq!(totals.batches[KvBatchDisposition::Stale as usize], 1);
        assert_eq!(
            series.read("smg_kv_event_gaps_total", &["outcome=\"unrecovered_kept\""]),
            Some(1.0)
        );
        assert_eq!(
            series.read(
                "smg_kv_event_gaps_total",
                &["outcome=\"unrecovered_cleared\""]
            ),
            Some(1.0)
        );
        assert_eq!(
            series.read("smg_kv_event_missed_batches_total", &[]),
            Some(1_997.0)
        );
        assert_eq!(
            series.read(
                "smg_kv_event_resyncs_total",
                &["reason=\"publisher_restart\""]
            ),
            Some(1.0)
        );
        assert_eq!(
            series.read("smg_kv_event_resyncs_total", &["reason=\"gap_cleared\""]),
            Some(1.0)
        );
        assert_eq!(
            series.read("smg_kv_event_batches_total", &["disposition=\"stale\""]),
            Some(1.0)
        );
    });
}
