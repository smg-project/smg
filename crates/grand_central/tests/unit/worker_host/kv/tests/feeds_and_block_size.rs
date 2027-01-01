use super::*;
use crate::tests::logs::subscribe;

#[test]
fn a_batch_the_store_takes_names_the_models_block_size() {
    for stated in [None, Some(16), Some(64)] {
        let f = Fixture::single(stated);
        let (_host, sink) = opened(&f);
        assert_eq!(f.tables.block_size(MODEL), stated);
        let mut first = wide(1, 16);
        first.events.extend(wide(2, 32).events);
        assert_eq!(
            sink.admit(f.row, 0, facts(1), &first),
            BatchOutcome::Applied
        );
        assert_eq!(f.tables.block_size(MODEL), Some(32), "stated: {stated:?}");
        assert_eq!(
            sink.admit(f.row, 0, facts(2), &wide(3, 8)),
            BatchOutcome::Applied
        );
        assert_eq!(f.tables.block_size(MODEL), Some(32));
        assert_eq!(
            sink.admit(f.row, 0, facts(2), &wide(4, 64)),
            BatchOutcome::Skipped
        );
        assert_eq!(f.tables.block_size(MODEL), Some(32));
    }
}

#[test]
fn a_store_the_index_passes_over_names_no_block_size() {
    let f = Fixture::single(None);
    let (_host, sink) = opened(&f);
    let passed_over = KvBlocksStored {
        tier: Some(KvCacheTier::Disk as i32),
        ..wide_store(2, 64)
    };
    let both = batch([Data::Stored(wide_store(1, 16)), Data::Stored(passed_over)]);
    assert_eq!(sink.admit(f.row, 0, facts(1), &both), BatchOutcome::Applied);
    assert_eq!(f.tables.block_size(MODEL), Some(16));
}

#[test]
fn a_stored_block_keeps_the_size_of_record_the_engines_own() {
    let f = Fixture::single(None);
    let (host, sink) = opened(&f);
    let mut sequence: u32 = 0;
    let mut stored = |block_size: i32| {
        sequence += 1;
        let batch = wide(i64::from(sequence), block_size);
        assert_eq!(
            sink.admit(f.row, 0, facts(u64::from(sequence)), &batch),
            BatchOutcome::Applied
        );
        f.tables.block_size(MODEL)
    };
    assert_eq!(stored(16), Some(16));
    sink.set_block_size(MODEL, 64);
    assert_eq!(f.tables.block_size(MODEL), Some(16));
    sink.set_block_size("n", 64);
    assert_eq!(f.tables.block_size("n"), Some(64));
    assert_eq!(stored(16), Some(16));
    host.model_left(MODEL);
    assert_eq!(f.tables.block_size(MODEL), None);
    sink.set_block_size(MODEL, 64);
    assert_eq!(f.tables.block_size(MODEL), Some(64));
    assert_eq!(stored(16), Some(16));
    assert_eq!(stored(32), Some(32));
    sink.set_block_size(MODEL, 64);
    assert_eq!(f.tables.block_size(MODEL), Some(32));
    f.tables.set_block_size(MODEL, 64);
    assert_eq!(f.tables.block_size(MODEL), Some(64));
    assert_eq!(stored(8), Some(32));
}

#[test]
fn a_registration_behind_a_stored_block_names_no_size() {
    const SECOND: &str = "http://b:8000";
    for stated in [64, 16] {
        let f = Fixture::single(Some(stated));
        let (host, sink) = opened(&f);
        assert_eq!(f.tables.block_size(MODEL), Some(stated));
        assert_eq!(
            sink.admit(f.row, 0, facts(1), &wide(1, 16)),
            BatchOutcome::Applied
        );
        assert_eq!(f.tables.block_size(MODEL), Some(16));
        let second = WorkerFacts {
            key: SECOND.into(),
            engine: SECOND.into(),
            incarnation: 1,
            models: vec![MODEL.into()],
            dp_rank: 0,
            dp_size: 1,
            kv_block_size: Some(64),
            signals: Signals {
                events: true,
                ..Signals::default()
            },
            ..WorkerFacts::default()
        };
        let written = host.objects.upsert(&f.store, second, Registrant::Control);
        assert!(written.is_some(), "the store takes the write");
        let registry = host.objects.registry();
        let other = registry.get_by_url(SECOND).expect("the second's object");
        assert!(host.enroll(&other, MODEL).is_ok());
        assert_eq!(f.tables.block_size(MODEL), Some(16), "stated: {stated}");
    }
}

#[test]
fn the_block_size_is_read_and_set_at_the_store() {
    let f = Fixture::new();
    f.tables.set_block_size(MODEL, 16);
    assert_eq!(f.sink.block_size(MODEL), Some(16));
    f.sink.set_block_size(MODEL, 32);
    assert_eq!(f.tables.block_size(MODEL), Some(32));
}

#[test]
fn a_worker_with_a_row_is_enrolled_under_the_rows_id_and_seeds_the_block_size() {
    let f = Fixture::single(Some(BLOCK_SIZE));
    let host = f.host();
    let worker = host
        .objects
        .registry()
        .get_by_url(URL)
        .expect("the worker's object");
    let ticket = host.enroll(&worker, MODEL);
    assert_eq!(ticket, Ok(f.row));
    assert_eq!(f.tables.block_size(MODEL), Some(BLOCK_SIZE));
    let (sink, row) = host.open(ticket, &worker, MODEL).expect("the row's feed");
    assert_eq!(row, f.row);
    assert!(Arc::ptr_eq(&sink.shared, &host.sink.shared));
}

#[test]
fn every_opening_begins_its_row_from_nothing() {
    let f = Fixture::single(Some(BLOCK_SIZE));
    let stores = batch([
        Data::Stored(main_store(1, 0)),
        Data::Stored(window_store(&[1], 2, false)),
    ]);
    assert_eq!(
        f.sink.admit(f.row, 0, facts(7), &stores),
        BatchOutcome::Applied
    );
    assert_eq!(
        f.tables.cursor(f.row, 0).map(|cursor| cursor.applied),
        Some(7)
    );
    assert_eq!(f.tables.indexed_blocks(f.row, 0), 1);

    let host = f.host();
    let worker = host
        .objects
        .registry()
        .get_by_url(URL)
        .expect("the worker's object");
    let (sink, row) = host
        .open(host.enroll(&worker, MODEL), &worker, MODEL)
        .expect("the row's feed");
    assert_eq!(sink.cursor(row, 0), None);
    assert_eq!(f.tables.indexed_blocks(row, 0), 0);
    assert!(begun(&sink, row));

    assert_eq!(sink.admit(row, 0, facts(9), &stores), BatchOutcome::Applied);
    let (sink, row) = host
        .open(host.enroll(&worker, MODEL), &worker, MODEL)
        .expect("the row's feed");
    assert_eq!(sink.cursor(row, 0), None, "the first feed is still open");
    assert_eq!(f.tables.indexed_blocks(row, 0), 0);
    assert_eq!(sink.admit(row, 0, facts(1), &stores), BatchOutcome::Applied);
    assert_eq!(f.tables.indexed_blocks(row, 0), 1);
}

#[test]
fn a_ticket_for_a_row_above_rank_0_opens_no_feed() {
    let f = Fixture::new();
    let stores = batch([
        Data::Stored(main_store(1, 0)),
        Data::Stored(window_store(&[1], 2, false)),
    ]);
    f.applied(7, &stores);
    assert_eq!(
        f.tables.cursor(f.row, RANK).map(|cursor| cursor.applied),
        Some(7)
    );
    assert_eq!(f.blocks(), 1);

    let host = f.host();
    let worker = host
        .objects
        .registry()
        .get_by_url(URL)
        .expect("the worker's object");
    assert!(host.open(Ok(f.row), &worker, MODEL).is_none());
    assert_eq!(
        f.tables.cursor(f.row, RANK).map(|cursor| cursor.applied),
        Some(7)
    );
    assert_eq!(f.blocks(), 1);
}

#[test]
fn a_row_above_rank_0_is_enrolled_for_no_feed() {
    let f = Fixture::new();
    let host = f.host();
    let worker = host
        .objects
        .registry()
        .get_by_url(URL)
        .expect("the worker's object");
    let ticket = host.enroll(&worker, MODEL);
    assert_eq!(ticket, Err(SkipReason::UpperRank));
    assert_eq!(f.tables.block_size(MODEL), Some(BLOCK_SIZE));
    assert!(host.open(ticket, &worker, MODEL).is_none());
}

#[test]
fn an_object_the_holder_replaced_opens_nothing() {
    let f = Fixture::single(Some(BLOCK_SIZE));
    let host = f.host();
    let registry = host.objects.registry();
    let old = registry.get_by_url(URL).expect("the worker's object");
    let moved = WorkerFacts {
        key: URL.into(),
        engine: URL.into(),
        incarnation: 1,
        models: vec![MODEL.into()],
        dp_rank: 0,
        dp_size: 1,
        kv_block_size: Some(BLOCK_SIZE * 2),
        signals: Signals {
            events: true,
            ..Signals::default()
        },
        ..WorkerFacts::default()
    };
    let written = host.objects.upsert(&f.store, moved, Registrant::Control);
    assert!(written.is_some(), "the store takes the write");
    let new = registry.get_by_url(URL).expect("the row's new object");
    assert!(!Arc::ptr_eq(&old, &new));
    assert_eq!(host.enroll(&old, MODEL), Err(SkipReason::NoRow));
    assert_eq!(host.enroll(&new, MODEL), Ok(f.row));
}

#[test]
fn a_worker_the_holder_did_not_lay_opens_nothing() {
    let f = Fixture::new();
    let host = f.host();
    let worker: Arc<dyn Worker> = Arc::new(<BasicWorkerBuilder>::new("http://b:8000").build());
    assert!(host
        .objects
        .registry()
        .register(Arc::clone(&worker))
        .is_some());
    let ticket = host.enroll(&worker, MODEL);
    assert_eq!(ticket, Err(SkipReason::NoRow));
    assert!(host.open(ticket, &worker, MODEL).is_none());
}

#[test]
fn a_host_over_a_holder_handed_no_tables_indexes_nothing() {
    let f = Fixture::single(Some(BLOCK_SIZE));
    let objects = Arc::new(Objects::new(Arc::new(WorkerRegistry::new())));
    lay_standing(&objects, &f.store);
    assert!(objects.kv_tables().is_none());
    let host: KvHost<Members> = KvHost::new(objects);
    let worker = host
        .objects
        .registry()
        .get_by_url(URL)
        .expect("the worker's object");
    let (sink, row) = host
        .open(host.enroll(&worker, MODEL), &worker, MODEL)
        .expect("the row's feed");
    assert_eq!(row, f.row);
    let one = batch([Data::Stored(stored(1))]);
    assert_eq!(sink.admit(row, 0, facts(1), &one), BatchOutcome::Skipped);
    assert_eq!(sink.cursor(row, 0), None);
    assert_eq!(sink.tables.indexed_blocks(row, 0), 0);
}

#[test]
fn a_worker_with_no_positive_block_size_leaves_it_unset() {
    for size in [None, Some(0)] {
        let f = Fixture::single(size);
        let host = f.host();
        let worker = host
            .objects
            .registry()
            .get_by_url(URL)
            .expect("the worker's object");
        assert_eq!(host.enroll(&worker, MODEL), Ok(f.row));
        assert_eq!(f.tables.block_size(MODEL), None);
    }
}

#[test]
fn a_model_that_left_forgets_its_block_size() {
    let f = Fixture::new();
    let host = f.host();
    f.tables.set_block_size(MODEL, 32);
    host.model_left(MODEL);
    assert_eq!(f.tables.block_size(MODEL), None);
    f.tables.set_block_size(MODEL, 16);
    assert_eq!(f.tables.block_size(MODEL), Some(16));
}

#[test]
fn a_model_that_left_takes_its_own_block_size_alone() {
    const OTHER_MODEL: &str = "n";
    let f = Fixture::single(None);
    let (host, sink) = opened(&f);
    let first = sink.admit(f.row, 0, facts(1), &wide(1, 32));
    assert_eq!(first, BatchOutcome::Applied);
    sink.sizes.lock().insert(Arc::from(OTHER_MODEL), (true, 64));
    f.tables.set_block_size(OTHER_MODEL, 64);
    host.model_left(MODEL);
    assert_eq!(f.tables.block_size(MODEL), None);
    assert_eq!(f.tables.block_size(OTHER_MODEL), Some(64));
    let words = sink.sizes.lock();
    assert_eq!(words.get(MODEL), None);
    assert_eq!(words.get(OTHER_MODEL), Some(&(true, 64)));
}

#[test]
fn a_model_that_left_names_its_block_size_anew() {
    let f = Fixture::single(None);
    let (host, sink) = opened(&f);
    let first = sink.admit(f.row, 0, facts(1), &wide(1, 32));
    assert_eq!(first, BatchOutcome::Applied);
    assert_eq!(f.tables.block_size(MODEL), Some(32));
    sink.removed(f.row);
    host.model_left(MODEL);
    assert_eq!(f.tables.block_size(MODEL), None);
    let worker = host
        .objects
        .registry()
        .get_by_url(URL)
        .expect("the worker's object");
    let ticket = host.enroll(&worker, MODEL);
    let (sink, _) = host.open(ticket, &worker, MODEL).expect("the row's feed");
    let again = sink.admit(f.row, 0, facts(1), &wide(2, 16));
    assert_eq!(again, BatchOutcome::Applied);
    assert_eq!(f.tables.block_size(MODEL), Some(16));
}

#[test]
fn a_batch_on_a_stream_no_feed_was_opened_for_is_passed_over() {
    let f = Fixture::single(None);
    let unopened = KvAdapter::new(Arc::clone(&f.tables));
    assert_eq!(
        unopened.admit(f.row, 0, facts(1), &wide(1, 32)),
        BatchOutcome::Skipped
    );
    assert_eq!(f.tables.indexed_blocks(f.row, 0), 0);
    assert_eq!(f.tables.cursor(f.row, 0), None);
    assert!(unopened.rows.lock().written.is_empty());
}

#[test]
fn a_batch_behind_its_streams_removal_is_passed_over() {
    let f = Fixture::single(None);
    let (host, sink) = opened(&f);
    assert_eq!(
        sink.admit(f.row, 0, facts(7), &wide(1, 16)),
        BatchOutcome::Applied
    );
    sink.removed(f.row);
    assert_eq!(
        sink.admit(f.row, 0, facts(8), &wide(2, 32)),
        BatchOutcome::Skipped
    );
    assert_eq!(f.tables.indexed_blocks(f.row, 0), 0);
    assert_eq!(sink.cursor(f.row, 0), None);
    assert_eq!(f.tables.block_size(MODEL), Some(16), "the wider late store");
    {
        let rows = sink.rows.lock();
        assert!(rows.written.is_empty() && rows.fed.is_empty());
    }

    let worker = host
        .objects
        .registry()
        .get_by_url(URL)
        .expect("the worker's object");
    let ticket = host.enroll(&worker, MODEL);
    let (sink, row) = host.open(ticket, &worker, MODEL).expect("the row's feed");
    assert!(begun(&sink, row));
    assert_eq!(
        sink.admit(row, 0, facts(1), &wide(3, 16)),
        BatchOutcome::Applied
    );
    assert_eq!(f.tables.indexed_blocks(row, 0), 1);
}

#[test]
fn a_last_removal_leaves_a_marked_row_to_the_removal_that_marked_it() {
    let f = Fixture::single(Some(BLOCK_SIZE));
    let (_host, sink) = opened(&f);
    let row = f.row;
    let own = |sequence, hash| sink.admit(row, 0, facts(sequence), &wide(hash, 32));
    assert_eq!(own(1, 1), BatchOutcome::Applied);
    let state = sink.applied(row, (row, 0)).expect("the row's state");
    let marked = || mark_of(&sink, row)?.then_some(());
    let outcome = std::thread::scope(|scope| {
        let held = state.lock();
        let first = scope.spawn(|| sink.removed(row));
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        let mut seen = marked();
        while seen.is_none() && std::time::Instant::now() < deadline {
            std::thread::yield_now();
            seen = marked();
        }
        let outcome = seen.map(|()| {
            sink.removed(row);
            marked().is_some()
        });
        // Released before any failure is said, so a failing case ends.
        drop(held);
        first.join().expect("the first removal ends");
        outcome
    });
    assert_eq!(outcome, Some(true));
    assert!(sink.rows.lock().written.is_empty());
    open_feed(&sink, row);
    assert_eq!(own(2, 2), BatchOutcome::Applied);
    assert_eq!(f.tables.indexed_blocks(row, 0), 1);
    let rows = sink.rows.lock();
    let kept = rows.written.get(&row);
    let kept = kept.map(|kept| (kept.stream, kept.leaving));
    assert_eq!(kept, Some((row, false)));
}

#[test]
fn an_opening_waits_for_the_removal_that_marks_its_row() {
    let f = Fixture::single(Some(BLOCK_SIZE));
    let (_host, sink) = opened(&f);
    let row = f.row;
    let own = |sequence, hash| sink.admit(row, 0, facts(sequence), &wide(hash, 32));
    assert_eq!(own(1, 1), BatchOutcome::Applied);
    let state = sink.applied(row, (row, 0)).expect("the row's state");
    let marked = || mark_of(&sink, row)?.then_some(());
    let (waited, woke, at_return) = std::thread::scope(|scope| {
        let held = state.lock();
        let removal = scope.spawn(|| sink.removed(row));
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        while marked().is_none() && std::time::Instant::now() < deadline {
            std::thread::yield_now();
        }
        let opening = scope.spawn(|| {
            let begun = sink.begin(row, (MODEL, URL), || true);
            (begun, KvEventSink::cursor(&*sink, row, 0))
        });
        let waited = parked(&sink, &[&opening]);
        drop(held);
        removal.join().expect("the removal ends");
        let woke = woken(&sink, row, &opening);
        (waited, woke, opening.join().expect("the opening ends"))
    });
    assert!(waited, "the opening waited on the removal's mark");
    assert!(woke, "the removal's end woke the opening");
    assert_eq!(at_return, (Ok(()), None));
    assert_eq!(own(1, 2), BatchOutcome::Applied);
    assert_eq!(f.tables.indexed_blocks(row, 0), 1);
    let rows = sink.rows.lock();
    let kept = rows.written.get(&row);
    let kept = kept.map(|kept| (kept.stream, kept.leaving));
    assert_eq!(kept, Some((row, false)));
}

#[test]
fn an_opening_is_counted_in_the_hold_that_begins_its_row() {
    let f = Fixture::single(Some(BLOCK_SIZE));
    let (_host, sink) = opened(&f);
    let row = f.row;
    assert_eq!(
        sink.admit(row, 0, facts(1), &wide(1, 32)),
        BatchOutcome::Applied
    );
    let (stood, said) = mpsc::channel();
    let (held, begun) = std::thread::scope(|scope| {
        let feeds = sink.feeds.lock();
        let opening = scope.spawn(|| {
            sink.begin(row, (MODEL, URL), || {
                stood.send(()).expect("the case waits for the hold");
                true
            })
        });
        let inside = said.recv_timeout(std::time::Duration::from_secs(10));
        let until = std::time::Instant::now() + std::time::Duration::from_millis(50);
        let mut held = inside.is_ok() && sink.rows.try_lock().is_none();
        while held && std::time::Instant::now() < until {
            std::thread::yield_now();
            held = sink.rows.try_lock().is_none();
        }
        drop(feeds);
        (held, opening.join().expect("the opening ends"))
    });
    assert!(held, "the opening held the rows' lock at its count");
    assert_eq!(begun, Ok(()));
    assert_eq!(
        sink.admit(row, 0, facts(2), &wide(2, 32)),
        BatchOutcome::Applied
    );
    sink.removed(row);
    assert_eq!(f.tables.indexed_blocks(row, 0), 1);
    let open = {
        let feeds = sink.feeds.lock();
        let feed = feeds.get(&row);
        feed.map(|feed| feed.open.load(Ordering::Relaxed))
    };
    assert_eq!(open, Some(1));
    let rows = sink.rows.lock();
    let kept = rows.written.get(&row);
    let kept = kept.map(|kept| (kept.stream, kept.leaving));
    assert_eq!(kept, Some((row, false)));
}

#[test]
fn an_unwound_call_forgets_its_marks_and_wakes_the_opening_that_waits() {
    let f = Fixture::single(Some(BLOCK_SIZE));
    let (_host, sink) = opened(&f);
    let row = f.row;
    assert_eq!(
        sink.admit(row, 0, facts(1), &wide(1, 32)),
        BatchOutcome::Applied
    );
    let other = f
        .store
        .upsert(WorkerFacts {
            key: "http://b:8000".into(),
            engine: "http://b:8000".into(),
            incarnation: 1,
            models: vec![MODEL.into()],
            ..WorkerFacts::default()
        })
        .id();
    for marked in [row, other] {
        let mark = Written::mark(row);
        sink.rows.lock().written.insert(marked, mark);
    }
    let (waited, unwound, woke, begun) = std::thread::scope(|scope| {
        let opening = scope.spawn(|| sink.begin(row, (MODEL, URL), || true));
        let waited = parked(&sink, &[&opening]);
        let unwound = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _forgotten = Marks {
                adapter: &sink,
                rows: &[other, row],
            };
            std::panic::resume_unwind(Box::new("the call unwinds"));
        }));
        let woke = woken(&sink, row, &opening);
        let begun = opening.join().expect("the opening ends");
        (waited, unwound.is_err(), woke, begun)
    });
    assert!(waited, "the opening waited on the mark");
    assert!(unwound, "the guard was dropped by an unwind");
    assert!(woke, "the unwound call woke the opening");
    assert_eq!(begun, Ok(()));
    assert_eq!(f.tables.indexed_blocks(row, 0), 0);
    let rows = sink.rows.lock();
    assert!(!rows.written.contains_key(&other), "each row is forgotten");
    let kept = rows.written.get(&row);
    let kept = kept.map(|kept| (kept.stream, kept.leaving));
    assert_eq!(kept, Some((row, false)));
}

#[test]
fn every_opening_that_waits_out_a_mark_is_woken_at_its_forget() {
    let f = Fixture::single(Some(BLOCK_SIZE));
    let (_host, sink) = opened(&f);
    let row = f.row;
    let other = f
        .store
        .upsert(WorkerFacts {
            key: "http://b:8000".into(),
            engine: "http://b:8000".into(),
            incarnation: 1,
            models: vec![MODEL.into()],
            ..WorkerFacts::default()
        })
        .id();
    for marked in [row, other] {
        let mark = Written::mark(marked);
        sink.rows.lock().written.insert(marked, mark);
    }
    let forget = |marked: WorkerId| {
        drop(Marks {
            adapter: &sink,
            rows: &[marked],
        });
    };
    let (both, again, woke, begun) = std::thread::scope(|scope| {
        let open = || sink.begin(row, (MODEL, URL), || true);
        let (first, second) = (scope.spawn(open), scope.spawn(open));
        let both = parked(&sink, &[&first, &second]);
        forget(other);
        let again = parked(&sink, &[&first, &second]);
        forget(row);
        let woke = woken(&sink, row, &first) && woken(&sink, row, &second);
        let first = first.join().expect("the first opening ends");
        let second = second.join().expect("the second opening ends");
        (both, again, woke, (first, second))
    });
    assert!(both, "two openings waited on the row's mark");
    assert!(again, "woken for another row's mark, both waited on");
    assert!(woke, "the forget of the row's mark woke both");
    assert_eq!(begun, (Ok(()), Ok(())));
    // Three feeds of the row are open: the fixture's, and the two.
    let feeds = sink.feeds.lock();
    let feed = feeds.get(&row);
    let open = feed.map(|feed| feed.open.load(Ordering::Relaxed));
    assert_eq!(open, Some(3));
}

#[test]
fn a_last_removal_takes_its_record_in_the_hold_that_marks_its_rows() {
    let f = Fixture::single(Some(BLOCK_SIZE));
    let (_host, sink) = opened(&f);
    let row = f.row;
    assert_eq!(
        sink.admit(row, 0, facts(1), &wide(1, 32)),
        BatchOutcome::Applied
    );
    let busy = std::thread::scope(|scope| {
        let feeds = sink.feeds.lock();
        let removal = scope.spawn(|| sink.removed(row));
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        let mut busy = false;
        while !busy && std::time::Instant::now() < deadline {
            busy = sink.rows.try_lock().is_none();
            std::thread::yield_now();
        }
        drop(feeds);
        removal.join().expect("the removal ends");
        busy
    });
    assert!(busy, "the removal held the rows' lock within the bound");
    assert_eq!(f.tables.indexed_blocks(row, 0), 0);
    assert!(sink.rows.lock().written.is_empty());
    assert!(sink.feeds.lock().is_empty());
}

#[test]
fn a_removal_takes_nothing_while_any_feed_of_its_row_stays_open() {
    let f = Fixture::single(Some(BLOCK_SIZE));
    let (_host, sink) = opened(&f);
    let row = f.row;
    open_feed(&sink, row);
    open_feed(&sink, row);
    assert_eq!(
        sink.admit(row, 0, facts(1), &wide(1, 32)),
        BatchOutcome::Applied
    );
    for left in [2, 1] {
        sink.removed(row);
        let open = {
            let feeds = sink.feeds.lock();
            let feed = feeds.get(&row);
            feed.map(|feed| feed.open.load(Ordering::Relaxed))
        };
        assert_eq!(open, Some(left));
        assert_eq!(f.tables.indexed_blocks(row, 0), 1);
    }
    sink.removed(row);
    assert!(sink.feeds.lock().is_empty());
    assert_eq!(f.tables.indexed_blocks(row, 0), 0);
}

#[test]
fn a_learning_behind_its_streams_removal_names_no_block_size() {
    let f = Fixture::single(None);
    let (host, sink) = opened(&f);
    let of_row = |sink: &KvAdapter| sink.feeds.lock().get(&f.row).cloned();
    let began = of_row(&sink).expect("the feed the batch found open");
    sink.removed(f.row);
    host.model_left(MODEL);
    sink.learn(f.row, &began, (true, 32));
    assert_eq!(f.tables.block_size(MODEL), None);
    assert!(sink.sizes.lock().is_empty());
    let worker = host
        .objects
        .registry()
        .get_by_url(URL)
        .expect("the worker's object");
    let ticket = host.enroll(&worker, MODEL);
    let (sink, _) = host.open(ticket, &worker, MODEL).expect("the row's feed");
    sink.learn(f.row, &began, (true, 32));
    assert_eq!(f.tables.block_size(MODEL), None);
    let anew = of_row(&sink).expect("the feed opened anew");
    sink.learn(f.row, &anew, (true, 16));
    assert_eq!(f.tables.block_size(MODEL), Some(16));
}

#[test]
fn a_models_departure_holds_the_learnings_lock_through_both_removals() {
    let f = Fixture::single(None);
    let (host, sink) = opened(&f);
    let first = sink.admit(f.row, 0, facts(1), &wide(1, 32));
    assert_eq!(first, BatchOutcome::Applied);
    let held_at_the_tables = || {
        let window = std::time::Instant::now() + std::time::Duration::from_millis(250);
        loop {
            if let Some(sizes) = sink.sizes.try_lock() {
                return (!sizes.contains_key(MODEL)).then_some(false);
            }
            if std::time::Instant::now() >= window {
                return Some(true);
            }
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
    };
    let held = std::thread::scope(|scope| {
        f.tables.locked(|| {
            scope.spawn(|| host.model_left(MODEL));
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
            loop {
                if let Some(held) = held_at_the_tables() {
                    break Some(held);
                }
                if std::time::Instant::now() >= deadline {
                    break None;
                }
                std::thread::yield_now();
            }
        })
    });
    assert_eq!(held, Some(true), "let go ahead of the tables");
    assert_eq!(f.tables.block_size(MODEL), None);
    assert!(sink.sizes.lock().is_empty());
}

#[test]
fn a_registration_holds_the_learnings_lock_at_the_tables() {
    let f = Fixture::single(None);
    let (_host, sink) = opened(&f);
    let held_at_the_tables = || {
        let window = std::time::Instant::now() + std::time::Duration::from_millis(250);
        loop {
            if sink.sizes.try_lock().is_some() {
                return false;
            }
            if std::time::Instant::now() >= window {
                return true;
            }
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
    };
    let held = std::thread::scope(|scope| {
        f.tables.locked(|| {
            scope.spawn(|| sink.set_block_size(MODEL, 64));
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
            loop {
                if held_at_the_tables() {
                    break true;
                }
                if std::time::Instant::now() >= deadline {
                    break false;
                }
                std::thread::yield_now();
            }
        })
    });
    assert!(held, "the lock of sizes is held at the tables");
    assert_eq!(f.tables.block_size(MODEL), Some(64));
}

struct AtTheLearnedLine {
    sink: Arc<KvAdapter>,
    free: Arc<Mutex<Vec<bool>>>,
}

impl tracing::Subscriber for AtTheLearnedLine {
    fn enabled(&self, metadata: &tracing::Metadata<'_>) -> bool {
        *metadata.level() == tracing::Level::INFO && metadata.fields().field("block_size").is_some()
    }
    fn new_span(&self, _: &tracing::span::Attributes<'_>) -> tracing::span::Id {
        tracing::span::Id::from_u64(1)
    }
    fn record(&self, _: &tracing::span::Id, _: &tracing::span::Record<'_>) {}
    fn record_follows_from(&self, _: &tracing::span::Id, _: &tracing::span::Id) {}
    fn event(&self, _: &tracing::Event<'_>) {
        let free = self.sink.sizes.try_lock().is_some();
        if free {
            // Under a held lock this registration would never return.
            self.sink.set_block_size(MODEL, 64);
        }
        self.free.lock().push(free);
    }
    fn enter(&self, _: &tracing::span::Id) {}
    fn exit(&self, _: &tracing::span::Id) {}
}

#[test]
fn a_learning_says_its_log_line_behind_its_hold() {
    let f = Fixture::single(None);
    let (_host, sink) = opened(&f);
    let free = Arc::new(Mutex::new(Vec::new()));
    let heard = AtTheLearnedLine {
        sink: Arc::clone(&sink),
        free: Arc::clone(&free),
    };
    let stored = || {
        let first = sink.admit(f.row, 0, facts(1), &wide(1, 16));
        (first, sink.admit(f.row, 0, facts(2), &wide(2, 16)))
    };
    let kept = subscribe(heard);
    let outcomes = stored();
    drop(kept);
    assert_eq!(outcomes, (BatchOutcome::Applied, BatchOutcome::Applied));
    assert_eq!(*free.lock(), [true], "one line, said with the lock free");
    assert_eq!(f.tables.block_size(MODEL), Some(16));
}

#[test]
fn removed_count_clears_the_stream_and_reports_zero_freed_ids() {
    let f = Fixture::single(None);
    let (_host, sink) = opened(&f);
    assert_eq!(
        sink.admit(f.row, 0, facts(1), &wide(1, 16)),
        BatchOutcome::Applied
    );
    assert_eq!(sink.removed_count(f.row), 0);
    assert_eq!(f.tables.indexed_blocks(f.row, 0), 0);
    assert_eq!(sink.cursor(f.row, 0), None);
}

#[test]
fn main_block_size_supersedes_wider_signal_width_through_fast_path() {
    let f = Fixture::single(None);
    let (_host, sink) = opened(&f);
    let wide_signal = |hash: i64| {
        let mut stored = window_store(&[hash], 1, true);
        stored.blocks[0].block_size = 32;
        batch([Data::Stored(stored)])
    };
    let narrow_main = |hash: i64| {
        let mut stored = main_store(hash, 0);
        stored.blocks[0].block_size = 16;
        batch([Data::Stored(stored)])
    };

    // Kind-less grouped 16-token store stays provisional so a later 32-token sliding_window store
    // on the same group raises the learned signal width to 32.
    let kindless_16 = KvBlocksStored {
        blocks: vec![KvBlock {
            block_size: 16,
            ..block(1, &tokens_of(1))
        }],
        group_idx: Some(1),
        ..KvBlocksStored::default()
    };
    assert_eq!(
        sink.admit(f.row, 0, facts(1), &batch([Data::Stored(kindless_16)])),
        BatchOutcome::Applied
    );
    assert_eq!(f.tables.block_size(MODEL), Some(16));

    // Two 32-token signal batches warm `feed.learned_size` at Signal(32) on the current epoch.
    assert_eq!(
        sink.admit(f.row, 0, facts(2), &wide_signal(2)),
        BatchOutcome::Applied
    );
    assert_eq!(
        sink.admit(f.row, 0, facts(3), &wide_signal(3)),
        BatchOutcome::Applied
    );
    assert_eq!(f.tables.block_size(MODEL), Some(32));

    // A narrower 16-token confirmed main store must supersede Signal(32) even when `learned_size`
    // already cached 32 on the current epoch, and must index the 16-token main block.
    assert_eq!(
        sink.admit(f.row, 0, facts(4), &narrow_main(4)),
        BatchOutcome::Applied
    );
    assert_eq!(
        f.tables.block_size(MODEL),
        Some(16),
        "confirmed main (16) must supersede cached Signal(32)"
    );
    assert_eq!(f.tables.indexed_blocks(f.row, 0), 1);

    // Subsequent 32-token window stores on group 1 must not raise the model size back to 32.
    assert_eq!(
        sink.admit(f.row, 0, facts(5), &wide_signal(5)),
        BatchOutcome::Applied
    );
    assert_eq!(f.tables.block_size(MODEL), Some(16));

    // Confirm single-atomic `learned_size` packs `(valid=1, main=1, epoch, width=16)` and the
    // fast path skips `learn` on steady-state main/signal stores without taking `sizes`.
    assert_eq!(
        sink.admit(f.row, 0, facts(6), &narrow_main(6)),
        BatchOutcome::Applied
    );
    let epoch = f.tables.block_sizes_epoch() & LEARNED_EPOCH_MASK;
    let feed = Arc::clone(sink.feeds.lock().get(&f.row).expect("open feed"));
    let learned = feed.learned_size.load(Ordering::Acquire);
    assert_eq!(unpack_learned_size(learned), Some((true, epoch, 16)));
    assert_eq!(unpack_learned_size(0), None);
    assert_eq!(
        unpack_learned_size(pack_learned_size(false, 0, 16)),
        Some((false, 0, 16))
    );
    assert_eq!(
        unpack_learned_size(pack_learned_size(true, 0, 32)),
        Some((true, 0, 32))
    );
    assert_eq!(
        unpack_learned_size(pack_learned_size(true, LEARNED_EPOCH_MASK + 5, 64)),
        Some((true, 4, 64))
    );

    sink.sizes.lock().insert(Arc::from(MODEL), (true, 999));
    assert_eq!(
        sink.admit(f.row, 0, facts(7), &narrow_main(7)),
        BatchOutcome::Applied
    );
    assert_eq!(
        sink.admit(f.row, 0, facts(8), &wide_signal(8)),
        BatchOutcome::Applied
    );
    assert_eq!(
        f.tables.block_size(MODEL),
        Some(16),
        "steady-state main/signal batches must skip learn via learned_size fast path"
    );
}
