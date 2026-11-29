//! A host's feeds: the row a ticket opens a feed for, what it begins from,
//! and a batch on a stream with no feed open. The block size: the one a
//! model's batches name, until the model leaves.

use super::*;

/// A batch the cursor takes names the model's block size, whatever the
/// worker stated at its registration: none, a narrower size or a wider
/// one. A narrower store behind it moves nothing, and a batch the cursor
/// skips names none.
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
        // A narrower store is a prefix entry.
        assert_eq!(
            sink.admit(f.row, 0, facts(2), &wide(3, 8)),
            BatchOutcome::Applied
        );
        assert_eq!(f.tables.block_size(MODEL), Some(32));
        // A duplicate of the batch the row holds is skipped.
        assert_eq!(
            sink.admit(f.row, 0, facts(2), &wide(4, 64)),
            BatchOutcome::Skipped
        );
        assert_eq!(f.tables.block_size(MODEL), Some(32));
    }
}

/// A store the index passes over names no size. One on a tier the index
/// does not track is wider than the engine's block here, and the size of
/// record stays the indexed store's.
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

/// A registration that names a wider size behind a stored block names
/// nothing: the size of record stays the engines' own, which only rises.
/// Another model's registration names its own size all the same. A model
/// that left names its size anew: a registration's, until a stored block.
/// A size raised at the tables themselves is put back by the next stored
/// block, a prefix entry too.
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
    // Another worker of the model registers and states a wider size.
    sink.set_block_size(MODEL, 64);
    assert_eq!(f.tables.block_size(MODEL), Some(16));
    // A model with no stored block beside it takes its registration's.
    sink.set_block_size("n", 64);
    assert_eq!(f.tables.block_size("n"), Some(64));
    assert_eq!(stored(16), Some(16));
    // The model leaves, and comes back with a registration's size.
    host.model_left(MODEL);
    assert_eq!(f.tables.block_size(MODEL), None);
    sink.set_block_size(MODEL, 64);
    assert_eq!(f.tables.block_size(MODEL), Some(64));
    assert_eq!(stored(16), Some(16));
    // A wider block raises it.
    assert_eq!(stored(32), Some(32));
    // A wider registration names nothing behind the engines' block.
    sink.set_block_size(MODEL, 64);
    assert_eq!(f.tables.block_size(MODEL), Some(32));
    // A size raised at the tables, as another host over them raises it, is
    // put back by the next stored block, a prefix entry too: to the
    // engines' block, not the entry's width.
    f.tables.set_block_size(MODEL, 64);
    assert_eq!(f.tables.block_size(MODEL), Some(64));
    assert_eq!(stored(8), Some(32));
}

/// A worker that registers behind a stored block names no size: the size
/// of record stays the engines' own, whether the stored block replaced the
/// first worker's stated size or was of that very width. A stated size
/// stood only while no stored block had named one.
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
        // A second worker of the model registers and states 64.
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
    assert!(Arc::ptr_eq(&sink, &host.sink));
    assert_eq!(
        host.skipped_subscriptions(),
        SkippedSubscriptions::default()
    );
}

#[test]
fn a_row_the_adapter_never_fed_begins_from_nothing() {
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
    assert_eq!(sink.cursor(row, 0).map(|cursor| cursor.applied), Some(9));
    assert_eq!(f.tables.indexed_blocks(row, 0), 1);
    assert_eq!(
        sink.admit(
            row,
            0,
            facts(10),
            &batch([Data::Removed(group_removal(&[1], 2))])
        ),
        BatchOutcome::Applied
    );
    assert_eq!(f.tables.indexed_blocks(row, 0), 1);
}

/// The tables keep a row's lane at the row's own rank. A row the holder
/// stands above rank 0 is its engine's rank 0 stream's. A ticket for
/// it opens no feed, and what the tables keep of the row stands. It is
/// counted as an upper rank's: the holder keeps the row.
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

    // A host over the same store: its holder stands the row at rank 1,
    // and the row's object stands for it.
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
    let unfed = host.skipped_subscriptions();
    assert_eq!((unfed.no_row, unfed.upper_rank), (0, 1));
}

#[test]
fn a_row_above_rank_0_opens_no_feed_and_is_counted() {
    let f = Fixture::new();
    let host = f.host();
    let worker = host
        .objects
        .registry()
        .get_by_url(URL)
        .expect("the worker's object");
    let ticket = host.enroll(&worker, MODEL);
    assert_eq!(ticket, Err(SkipReason::UpperRank));
    // The model's size is seeded all the same.
    assert_eq!(f.tables.block_size(MODEL), Some(BLOCK_SIZE));
    assert!(host.open(ticket, &worker, MODEL).is_none());
    let unfed = SkippedSubscriptions {
        no_row: 0,
        upper_rank: 1,
    };
    assert_eq!(host.skipped_subscriptions(), unfed);
}

#[test]
fn an_object_the_holder_replaced_opens_nothing() {
    let f = Fixture::single(Some(BLOCK_SIZE));
    let host = f.host();
    let registry = host.objects.registry();
    let old = registry.get_by_url(URL).expect("the worker's object");
    // The row's facts move, so the holder lays another object in the
    // place of the first.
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
    let unfed = SkippedSubscriptions {
        no_row: 1,
        upper_rank: 0,
    };
    assert_eq!(host.skipped_subscriptions(), unfed);
}

/// A host over a holder that was handed no tables indexes nothing. The
/// row's feed opens all the same, since a stream brings more than
/// blocks. No row holds a lane, so its batch is passed over and no
/// cursor stands for it.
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

/// A model that left takes its own word alone: another model keeps the
/// engine's word and the tables' size.
#[test]
fn a_model_that_left_takes_its_own_block_size_alone() {
    const OTHER_MODEL: &str = "n";
    let f = Fixture::single(None);
    let (host, sink) = opened(&f);
    let first = sink.admit(f.row, 0, facts(1), &wide(1, 32));
    assert_eq!(first, BatchOutcome::Applied);
    // What a feed of the other model learned.
    sink.sizes.lock().insert(Arc::from(OTHER_MODEL), 64);
    f.tables.set_block_size(OTHER_MODEL, 64);
    host.model_left(MODEL);
    assert_eq!(f.tables.block_size(MODEL), None);
    assert_eq!(f.tables.block_size(OTHER_MODEL), Some(64));
    let words = sink.sizes.lock();
    assert_eq!(words.get(MODEL), None);
    assert_eq!(words.get(OTHER_MODEL), Some(&64));
}

/// A model that left takes the engine's word with it: the first stored
/// block behind its return names its size, a narrower one too.
#[test]
fn a_model_that_left_names_its_block_size_anew() {
    let f = Fixture::single(None);
    let (host, sink) = opened(&f);
    let first = sink.admit(f.row, 0, facts(1), &wide(1, 32));
    assert_eq!(first, BatchOutcome::Applied);
    assert_eq!(f.tables.block_size(MODEL), Some(32));
    // The model's one worker leaves, and the model with it.
    sink.removed(f.row);
    host.model_left(MODEL);
    assert_eq!(f.tables.block_size(MODEL), None);
    // It returns on the same host with a narrower block.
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

/// A stream no feed was opened for writes nothing: its batch is passed
/// over, and the adapter keeps no row for it.
#[test]
fn a_batch_on_a_stream_no_feed_was_opened_for_is_passed_over() {
    let f = Fixture::single(None);
    // Another adapter over the same tables, which opened no feed.
    let unopened = KvAdapter::new(Arc::clone(&f.tables));
    assert_eq!(
        unopened.admit(f.row, 0, facts(1), &wide(1, 32)),
        BatchOutcome::Skipped
    );
    assert_eq!(f.tables.indexed_blocks(f.row, 0), 0);
    assert_eq!(f.tables.cursor(f.row, 0), None);
    assert!(unopened.rows.lock().written.is_empty());
}

/// A stream that left takes its feed's record with it, and a batch said
/// behind its removal is passed over. It writes nothing: no block, no
/// cursor and no entry of the adapter, and it names no size. The
/// worker's next feed opens on the same row and begins it again: its
/// first batch is taken below the cursor the row held.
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

/// A removal told twice for one row with no feed between. The first
/// marks the row and waits at its release: the case holds the state it
/// set aside. The second finds no record, so it goes on as a last
/// removal, and it leaves the marked row to the first: the mark stands
/// behind it, and the first removal's end forgets it. A feed that opens
/// then begins the row.
#[test]
fn a_last_removal_leaves_a_marked_row_to_the_removal_that_marked_it() {
    let f = Fixture::single(Some(BLOCK_SIZE));
    let (_host, sink) = opened(&f);
    let row = f.row;
    let own = |sequence, hash| sink.admit(row, 0, facts(sequence), &wide(hash, 32));
    assert_eq!(own(1, 1), BatchOutcome::Applied);
    let (state, _) = sink.applied(row, (row, 0)).expect("the row's state");
    let marked = || mark_of(&sink, row)?.then_some(());
    let outcome = std::thread::scope(|scope| {
        let held = state.lock();
        let first = scope.spawn(|| sink.removed(row));
        // The case looks for the first removal's mark for ten seconds.
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        let mut seen = marked();
        while seen.is_none() && std::time::Instant::now() < deadline {
            std::thread::yield_now();
            seen = marked();
        }
        // The second removal is told on the mark, and the mark is looked
        // for again behind it. Not where the mark was not seen.
        let outcome = seen.map(|()| {
            sink.removed(row);
            marked().is_some()
        });
        // The state is let go before any failure is said, so a case that
        // fails ends: the first removal waits on nothing.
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

/// A feed that opens while its row's last removal still runs waits for
/// that removal, and is counted behind it. The removal stands still
/// behind its marks, ahead of its clear: the case holds the state the
/// removal releases there, so the row's cursor still stands. An opening
/// on a thread of its own waits there: the case reads it parked, by the
/// wake's own count. Then the removal goes on. The cursor the opening
/// reads at its return is none: it read none that the clear takes away.
/// On the mark it would read the row's old one, and the removal's clear
/// would take every block behind it. The case looks for the removal's
/// mark, and for the parked opening, for ten seconds each.
#[test]
fn an_opening_waits_for_the_removal_that_marks_its_row() {
    let f = Fixture::single(Some(BLOCK_SIZE));
    let (_host, sink) = opened(&f);
    let row = f.row;
    let own = |sequence, hash| sink.admit(row, 0, facts(sequence), &wide(hash, 32));
    assert_eq!(own(1, 1), BatchOutcome::Applied);
    let (state, _) = sink.applied(row, (row, 0)).expect("the row's state");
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
        // The state is let go before any failure is said, so a case that
        // fails ends: the removal waits on nothing.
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

/// An opening is counted in the hold that begins its row. The records'
/// lock is the probe: the case holds it. The opening says from inside
/// its hold that it stands there, where the holder is asked, and then
/// waits for the records' lock to count its feed. The case reads the
/// rows' lock held behind that word: once at least, and again through
/// fifty milliseconds. Counted behind its hold, an opening lets the
/// rows' lock go first: a tree that counts so passes only where the
/// opening stalls inside its hold through every read. So a removal told
/// behind an opening is not the row's last: the row keeps its blocks and
/// bears no mark, and its record counts the one feed left. The case
/// waits for the opening's word for ten seconds.
#[test]
fn an_opening_is_counted_in_the_hold_that_begins_its_row() {
    let f = Fixture::single(Some(BLOCK_SIZE));
    let (_host, sink) = opened(&f);
    let row = f.row;
    assert_eq!(
        sink.admit(row, 0, facts(1), &wide(1, 32)),
        BatchOutcome::Applied
    );
    // A second feed of the row begins, and nothing more is told of it.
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
        // Read once at least, whatever the clock says by then.
        let mut held = inside.is_ok() && sink.rows.try_lock().is_none();
        while held && std::time::Instant::now() < until {
            std::thread::yield_now();
            held = sink.rows.try_lock().is_none();
        }
        // The record is let go before any failure is said, so a case
        // that fails ends: the opening waits on nothing.
        drop(feeds);
        (held, opening.join().expect("the opening ends"))
    });
    assert!(held, "the opening held the rows' lock at its count");
    assert_eq!(begun, Ok(()));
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

/// The marks a call made are forgotten where it unwinds, and an opening
/// that waits one out is woken: its claim then clears the row before
/// its feed writes. The tables' clear has no road to an unwind that a
/// case can take, so the case drives the guard itself: the row is marked
/// by hand, as a last removal marks it, with one row more, and the guard
/// of both marks is dropped by an unwind. Each row is forgotten, the
/// opening's last. So the case holds what the guard does where a call
/// unwinds, and not where `leave` makes the guard.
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
    // One stream's marks, as its removal writes them on every row it lists.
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

/// Every opening that waits out a mark is woken where the mark is
/// forgotten, and an opening woken for another row's mark waits on. Two
/// openings of one row wait for its mark. The forget of another row's
/// mark wakes both, and each reads its own row's mark again and waits.
/// The probe of a parked opening wakes them too, so the case does not
/// tell that forget's wake from the probe's: either shows that a woken
/// opening reads its mark again.
/// The forget of their row's mark ends both, and each is counted. The
/// marks are made by hand and forgotten by the guard: the case holds the
/// wake, and no removal.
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

/// A last removal takes the rows' lock ahead of its record's. The
/// record's own lock is the probe: the case holds it and sees the rows'
/// lock held. `removed` is one call of `leave`, so that hold is the one
/// that marks the rows. The case looks for that hold for ten seconds,
/// and fails where it sees none.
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
        // The record is let go before any failure is said, so a case
        // that fails ends: the removal waits on nothing.
        drop(feeds);
        removal.join().expect("the removal ends");
        busy
    });
    assert!(busy, "the removal held the rows' lock within the bound");
    assert_eq!(f.tables.indexed_blocks(row, 0), 0);
    assert!(sink.rows.lock().written.is_empty());
    assert!(sink.feeds.lock().is_empty());
}

/// A row's record counts its open feeds. With three open, the first
/// two removals take nothing, and the third takes the record and the
/// row.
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

/// A batch reads its feed's record where it begins and learns at its
/// end. One that began ahead of its stream's removal and learns behind it
/// names no size: the feed is its row's no longer, and the model's
/// departure cleared the size in between. A feed opened anew for the row
/// is another feed, so the old batch's learning is not its either, and
/// its own learning names the size.
#[test]
fn a_learning_behind_its_streams_removal_names_no_block_size() {
    let f = Fixture::single(None);
    let (host, sink) = opened(&f);
    let of_row = |sink: &KvAdapter| sink.feeds.lock().get(&f.row).cloned();
    let began = of_row(&sink).expect("the feed the batch found open");
    sink.removed(f.row);
    host.model_left(MODEL);
    sink.learn(f.row, &began, 32);
    assert_eq!(f.tables.block_size(MODEL), None);
    assert!(sink.sizes.lock().is_empty());
    // The model returns on the same host, under the same row.
    let worker = host
        .objects
        .registry()
        .get_by_url(URL)
        .expect("the worker's object");
    let ticket = host.enroll(&worker, MODEL);
    let (sink, _) = host.open(ticket, &worker, MODEL).expect("the row's feed");
    sink.learn(f.row, &began, 32);
    assert_eq!(f.tables.block_size(MODEL), None);
    let anew = of_row(&sink).expect("the feed opened anew");
    sink.learn(f.row, &anew, 16);
    assert_eq!(f.tables.block_size(MODEL), Some(16));
}

/// A model's departure takes the engine's word and the tables' size in
/// one hold of the lock a learning holds, so no row of the model learns
/// between the two. The table's own lock is the probe: the case holds
/// it, and the departure cannot get past its call of the tables.
#[test]
fn a_models_departure_holds_the_learnings_lock_through_both_removals() {
    let f = Fixture::single(None);
    let (host, sink) = opened(&f);
    let first = sink.admit(f.row, 0, facts(1), &wide(1, 32));
    assert_eq!(first, BatchOutcome::Applied);
    // The engine's words, looked at while the departure stands at the
    // tables. Free, with the model's word gone: the departure let the
    // lock go ahead of the tables. Free, with the word still there: the
    // departure has not begun. Held at every look over a quarter second,
    // which is long against a removal's own hold: the departure holds
    // them, at the tables or still ahead of them.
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
            // The collector's own call: the host's.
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

/// A registration reads the model's word and writes its size in one hold
/// of the lock a learning holds, so no learning writes the tables and
/// keeps its word between the two. The table's own lock is the probe: the
/// case holds it, and the registration cannot get past its write there.
#[test]
fn a_registration_holds_the_learnings_lock_at_the_tables() {
    let f = Fixture::single(None);
    let (_host, sink) = opened(&f);
    // The lock of sizes, looked at while the registration stands at the
    // tables. Free at a look: the registration has not begun, or holds no
    // lock there. Held at every look over a quarter second, which is long
    // against a registration's own hold: it holds the lock at the tables.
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

/// What a case's own subscriber read at each line of a learned size:
/// whether the lock of sizes was free. Where it was, the subscriber named
/// a size on the same adapter, as a host's handler for the line may.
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

/// A learning says its log line with the lock of sizes let go, so a
/// subscriber whose handler for the line names a size on the same adapter
/// returns. The case's subscriber reads the lock at the line and names
/// its size only where the lock is free: a line said under the hold fails
/// the case and hangs nothing. Its size comes behind the stored block, so
/// it is passed over. A second block of that width moves no size and says
/// no line.
#[test]
fn a_learning_says_its_log_line_behind_its_hold() {
    let f = Fixture::single(None);
    let (_host, sink) = opened(&f);
    let free = Arc::new(Mutex::new(Vec::new()));
    let heard = AtTheLearnedLine {
        sink: Arc::clone(&sink),
        free: Arc::clone(&free),
    };
    // A second subscriber stays registered beside the case's own: with one
    // alone a line is on or off by the thread that reaches it first, and a
    // case beside this one reaches it under none.
    let _beside = tracing::Dispatch::new(tracing::subscriber::NoSubscriber::default());
    let stored = || {
        let first = sink.admit(f.row, 0, facts(1), &wide(1, 16));
        (first, sink.admit(f.row, 0, facts(2), &wide(2, 16)))
    };
    let outcomes = tracing::subscriber::with_default(heard, stored);
    assert_eq!(outcomes, (BatchOutcome::Applied, BatchOutcome::Applied));
    assert_eq!(*free.lock(), [true], "one line, said with the lock free");
    assert_eq!(f.tables.block_size(MODEL), Some(16));
}
