use super::*;

fn fresh(pool: &PoolRecords, workers: &[Arc<dyn Worker>], live: &Live<'_>) -> Vec<String> {
    let mut rows = Vec::new();
    let (rows, _) = pool.write(workers, live, &mut rows);
    rows.iter().map(text).collect()
}

#[test]
fn what_was_written_behind_a_write_never_shows_in_the_next() {
    let clock = DecisionClock::new();
    let workers = fleet(3);
    workers[1].increment_routing_key_load("key-a");
    let mut document = PolicySpec::preset("manual").expect("a built-in preset");
    document.rule_mut(0).expect("the preset's rule").assignment = Assignment::MinGroup;
    let (grouped, plain) = (applied_of(document), applied("least_load"));
    assert!(grouped.engine().needs().active_sessions);
    let pool = PoolRecords::new(&workers, &grouped, &clock);
    let (loads, _) = reports(&[10, 20, 30], Duration::from_millis(5));
    let at = Instant::now();
    let counting = Live::at(grouped.engine(), &clock, at, Some(&loads), None);
    let live = Live::at(plain.engine(), &clock, at, Some(&loads), None);

    let keyed = [Some("key-a"), Some("key-b")].map(|counted_key| Live {
        counted_key,
        ..live
    });

    let (mut rows, mut stands) = (Vec::new(), Standing::default());
    for live in [
        &live, &live, &counting, &counting, &keyed[0], &keyed[1], &live,
    ] {
        let (written, _) = pool.write_over::<true, false>(&workers, live, &mut rows, &mut stands);
        let texts: Vec<_> = written.iter().map(text).collect();
        assert_eq!(texts, fresh(&pool, &workers, live));
        for row in written {
            row.health.stalled = true;
            row.health.breaker_open = true;
            row.in_flight = 99;
        }
    }
}

#[test]
fn a_standing_list_is_written_by_its_states_alone_where_no_session_is_counted() {
    let clock = DecisionClock::new();
    let workers = fleet(3);
    let mut document = PolicySpec::preset("manual").expect("a built-in preset");
    document.rule_mut(0).expect("the preset's rule").assignment = Assignment::MinGroup;
    let (grouped, plain) = (applied_of(document), applied("least_load"));
    let pool = PoolRecords::new(&workers, &grouped, &clock);
    assert!(
        pool.counted(&workers).is_some(),
        "the list hands its states"
    );
    let (loads, _) = reports(&[10, 20, 30], Duration::from_millis(5));
    let at = Instant::now();
    let counting = Live::at(grouped.engine(), &clock, at, Some(&loads), None);
    let live = Live::at(plain.engine(), &clock, at, Some(&loads), None);
    let keyed = Live {
        counted_key: Some("key-a"),
        ..live
    };
    for (live, asked) in [(live, false), (counting, true), (keyed, true)] {
        assert_eq!(live.counts_sessions(), asked);
        for live in [
            live,
            Live {
                loads: None,
                ..live
            },
        ] {
            let (mut rows, mut stands) = (Vec::new(), Standing::default());
            let _ = pool.write_over::<true, false>(&workers, &live, &mut rows, &mut stands);
            workers[0].increment_load();
            workers[1].increment_routing_key_load("key-a");
            rows[0].zone = 9;
            let before = RECORDS_WRITTEN.get();
            let (written, _) =
                pool.write_over::<true, false>(&workers, &live, &mut rows, &mut stands);
            assert_eq!(RECORDS_WRITTEN.get() - before, 3, "a record a worker");
            assert_eq!(mem::replace(&mut written[0].zone, 0), 9, "the rows stood");
            let texts: Vec<_> = written.iter().map(text).collect();
            assert_eq!(texts, fresh(&pool, &workers, &live));
        }
    }
}

#[test]
fn a_fronts_decision_stamps_no_age_under_the_stock_stages_alone() {
    let clock = DecisionClock::new();
    let workers = fleet(4);
    let spec = applied("least_load");
    assert!(!spec.engine().reads_report_age(), "the stock stage table");
    let pool = PoolRecords::new(&workers, &spec, &clock);
    let (loads, _) = reports(&[10, 20, 30, 40], Duration::from_millis(40));
    let at = Instant::now();
    let stamped = Live::at(spec.engine(), &clock, at, Some(&loads), None);
    let front = Live::of_front(spec.engine(), &clock, at, Some(&loads), None);
    assert!(stamped.stamps() && !front.stamps());
    let unaged = |row: &Candidate| {
        let mut row = *row;
        let load = row.load.as_mut().expect("a report");
        assert!(load.report_age_ms >= 40, "the write stamped an age");
        load.report_age_ms = 0;
        text(&row)
    };
    let write = |live: &Live<'_>, rows: &mut Vec<Candidate>, stands: &mut Standing| {
        if live.rest {
            let _ = pool.write_over::<true, true>(&workers, live, rows, stands);
        } else {
            let _ = pool.write_over::<true, false>(&workers, live, rows, stands);
        }
    };
    let texts = |rows: &[Candidate]| rows.iter().map(text).collect::<Vec<_>>();
    for rest in [false, true] {
        let (stamped, front) = (Live { rest, ..stamped }, Live { rest, ..front });
        let (mut rows, mut stands) = (Vec::new(), Standing::default());
        let (mut aged, mut marks) = (Vec::new(), Standing::default());
        for stood in [false, true] {
            write(&front, &mut rows, &mut stands);
            assert_eq!(mem::replace(&mut rows[0].zone, 0) == 9, stood);
            write(&stamped, &mut aged, &mut marks);
            assert_eq!(texts(&rows), aged.iter().map(unaged).collect::<Vec<_>>());
            rows[0].zone = 9;
            workers[0].increment_load();
        }
        write(&stamped, &mut rows, &mut stands);
        assert_eq!(mem::replace(&mut rows[0].zone, 0), 9, "the rows stood");
        write(&stamped, &mut aged, &mut marks);
        assert_eq!(texts(&rows), texts(&aged));
    }
    let (mut rows, mut stands) = (Vec::new(), Standing::default());
    let (mut aged, mut marks) = (Vec::new(), Standing::default());
    write(&front, &mut rows, &mut stands);
    write(&stamped, &mut aged, &mut marks);
    workers[1].increment_load();
    let _ = pool.write_held(&workers, &front, &mut rows, &mut stands, &[1]);
    let _ = pool.write_held(&workers, &stamped, &mut aged, &mut marks, &[1]);
    assert_eq!(rows[1].in_flight, 1, "the held place was written");
    assert_eq!(texts(&rows), aged.iter().map(unaged).collect::<Vec<_>>());
    let alone = pool.read(&workers, &front, 2).expect("a worker");
    let dated = pool.read(&workers, &stamped, 2).expect("a worker");
    assert_eq!(text(&alone), unaged(&dated));
    // Before conversion, an individual lookup stamps any report it finds, even for the front.
    let unconverted = PoolRecords::new(&workers, &spec, &clock);
    let alone = unconverted.read(&workers, &front, 2).expect("a worker");
    let dated = unconverted.read(&workers, &stamped, 2).expect("a worker");
    assert_eq!(text(&alone), text(&dated));
    let age = alone.load.map(|load| load.report_age_ms);
    assert!(age.is_some_and(|age| age >= 40), "stamped: {age:?}");
}

#[test]
fn a_callers_own_write_leaves_no_rows_standing() {
    let clock = DecisionClock::new();
    let spec = applied("least_load");
    let workers = fleet(3);
    let pool = PoolRecords::new(&workers, &spec, &clock);
    let (loads, _) = reports(&[10, 20, 30], Duration::from_millis(5));
    let live = Live::at(spec.engine(), &clock, Instant::now(), Some(&loads), None);
    let fresh = fresh(&pool, &workers, &live);
    let stood = |rows: &mut [Candidate]| {
        let stood = mem::replace(&mut rows[0].zone, 0) == 9;
        assert_eq!(rows.iter().map(text).collect::<Vec<_>>(), fresh);
        rows[0].zone = 9;
        stood
    };
    let (mut facts, cx) = (single(), Constraints::default());
    let mut own = Vec::new();
    for second in [false, true] {
        let decided = decide(spec.engine(), &pool, &workers, &live, &mut facts, &cx);
        assert_eq!(picked(&decided).0, 0);
        assert_eq!(with_buffers(|buffers| stood(&mut buffers.whole)), second);
        let (written, _) = pool.write(&workers, &live, &mut own);
        assert!(!stood(written));
        for row in written {
            row.session_hit = true;
            row.has_capacity = false;
            row.has_room = false;
            row.pair_class = 7;
        }
    }
}

#[test]
fn rows_stand_for_their_own_list_and_snapshot_alone() {
    let clock = DecisionClock::new();
    let spec = applied("least_load");
    let (north, south) = (fleet(3), fleet(5));
    south[0].set_status(WorkerStatus::NotReady);
    let pools = [
        PoolRecords::new(&north, &spec, &clock),
        PoolRecords::new(&south, &spec, &clock),
        PoolRecords::new(&north, &spec, &clock),
    ];
    let lists = [&north, &south, &north];
    let (first, _) = reports(&[10, 20, 30, 40, 50], Duration::from_millis(5));
    let (second, _) = reports(&[50, 40, 30, 20, 10], Duration::from_millis(5));
    let mut at = Instant::now();
    let (mut rows, mut stands) = (Vec::new(), Standing::default());
    let mut stood = |list: usize, loads: Option<&Arc<LoadSnapshot>>| {
        at += Duration::from_micros(1);
        let live = Live::at(spec.engine(), &clock, at, loads, None);
        let (written, _) =
            pools[list].write_over::<true, false>(lists[list], &live, &mut rows, &mut stands);
        let stood = mem::replace(&mut written[0].zone, 0) == 9;
        let texts: Vec<_> = written.iter().map(text).collect();
        assert_eq!(texts, fresh(&pools[list], lists[list], &live));
        written[0].zone = 9;
        stood
    };
    assert_eq!(
        [stood(0, Some(&first)), stood(0, Some(&first))],
        [false, true]
    );
    for (list, loads) in [
        (1, Some(&first)),
        (0, Some(&first)),
        (2, Some(&first)),
        (2, Some(&second)),
        (2, None),
    ] {
        assert!(!stood(list, loads), "list {list}");
        assert!(stood(list, loads), "list {list}");
    }
}

#[test]
fn a_decision_asked_inside_a_decision_leaves_its_rows_alone() {
    let clock = DecisionClock::new();
    let spec = applied("least_load");
    let (outer, inner) = (fleet(3), fleet(2));
    let pools = [
        PoolRecords::new(&outer, &spec, &clock),
        PoolRecords::new(&inner, &spec, &clock),
    ];
    let (loads, _) = reports(&[30, 20, 10], Duration::from_millis(5));
    let live = Live::at(spec.engine(), &clock, Instant::now(), Some(&loads), None);
    with_buffers(|buffers| {
        let Buffers { whole, stands, .. } = buffers;
        let (written, _) = pools[0].write_over::<true, false>(&outer, &live, whole, stands);
        let before: Vec<_> = written.iter().map(text).collect();
        let named = *stands;
        let mut facts = single();
        let cx = Constraints::default();
        let asked = decide(spec.engine(), &pools[1], &inner, &live, &mut facts, &cx);
        assert_eq!(picked(&asked).0, 1);
        assert_eq!(whole.iter().map(text).collect::<Vec<_>>(), before);
        assert_eq!(*stands, named);
    });
}

#[cfg(feature = "in-process")]
fn stamped(rows: &mut [Candidate], class: u32) -> Vec<String> {
    for row in rows.iter_mut() {
        row.pair_class = class;
        row.has_capacity = class.is_multiple_of(2);
        row.has_room = class.is_multiple_of(3);
    }
    rows.iter().map(text).collect()
}

#[cfg(feature = "in-process")]
#[test]
fn rows_kept_for_a_pair_read_as_a_fresh_write_at_rest_and_read_whole() {
    let clock = DecisionClock::new();
    let spec = applied("least_load");
    let workers = fleet(3);
    workers[1].increment_load();
    let pool = PoolRecords::new(&workers, &spec, &clock);
    let (loads, _) = reports(&[10, 20, 30], Duration::from_millis(5));
    let turns = [
        (true, true, false, false, true),
        (true, true, false, true, false),
        (false, true, false, true, true),
        (false, true, false, true, true),
        (false, true, true, false, true),
        (false, true, true, true, true),
        (true, true, false, false, true),
        (true, false, false, false, true),
        (true, false, false, true, false),
        (false, false, false, true, true),
        (false, false, false, true, true),
        (true, false, false, true, true),
        (true, true, false, false, true),
    ];
    let mut at = Instant::now();
    let mut kept = KeptRows::default();
    for (turn, (rest, reported, keyed, stands, writes)) in turns.into_iter().enumerate() {
        // A whole millisecond, so each turn's report age moves.
        at += Duration::from_millis(1);
        let live = Live {
            rest,
            counted_key: keyed.then_some("key-a"),
            ..Live::at(spec.engine(), &clock, at, reported.then_some(&loads), None)
        };
        let class = turn as u32 + 1;
        RECORDS_WRITTEN.with(|written| written.set(0));
        let prep = pool.prepare_kept((&workers, &live), (&mut kept, keyed, true));
        let _ = stamped(kept.stamp_rows(), class);
        let (written, _) = pool.finish_kept((&workers, &live), &mut kept, prep, false);
        let read = RECORDS_WRITTEN.with(Cell::get);
        let stood = mem::replace(&mut written[0].zone, 0) == 9;
        assert_eq!(stood, stands, "turn {turn}");
        assert_eq!(read, if writes { 3 } else { 0 }, "turn {turn}");
        let mut fresh = Vec::new();
        let (fresh, _) = pool.write(&workers, &live, &mut fresh);
        assert_eq!(
            written.iter().map(text).collect::<Vec<_>>(),
            stamped(fresh, class),
            "turn {turn}"
        );
        written[0].zone = 9;
        if !rest {
            written[1].health.stalled = true;
            written[1].health.breaker_open = true;
        }
        workers[turn % 3].increment_load();
    }
}

#[cfg(feature = "in-process")]
#[test]
fn a_kept_buffer_another_writer_took_holds_no_standing_rows() {
    let clock = DecisionClock::new();
    let spec = applied("round_robin");
    let lists = [fleet(3), fleet(3)];
    let pools = [&lists[0], &lists[1]].map(|list| PoolRecords::new(list, &spec, &clock));
    let live = Live {
        rest: true,
        ..Live::at(spec.engine(), &clock, Instant::now(), None, None)
    };
    let stood = |list: usize, kept: &mut KeptRows| {
        let prep = pools[list].prepare_kept((&lists[list], &live), (kept, false, true));
        let (written, _) = pools[list].finish_kept((&lists[list], &live), kept, prep, false);
        let stood = mem::replace(&mut written[0].zone, 0) == 9;
        let texts: Vec<_> = written.iter().map(text).collect();
        assert_eq!(texts, fresh(&pools[list], &lists[list], &live));
        written[0].zone = 9;
        stood
    };
    let mut kept = KeptRows::default();
    assert_eq!([stood(0, &mut kept), stood(0, &mut kept)], [false, true]);
    for row in kept.taken().iter_mut() {
        row.in_flight = 99;
        row.health.stalled = true;
    }
    assert_eq!([stood(0, &mut kept), stood(0, &mut kept)], [false, true]);
    let turns = [1, 1, 0].map(|list| stood(list, &mut kept));
    assert_eq!(turns, [false, true, false], "another list's rows");
}

#[cfg(feature = "in-process")]
#[test]
fn a_contended_conversion_defers_report_lookups_until_finish_kept() {
    use std::sync::atomic::AtomicUsize;

    use smg_worker::test_support::counting_url_reads;

    let clock = DecisionClock::new();
    let spec = applied("least_load");
    let url_reads = Arc::new(AtomicUsize::new(0));
    let workers: Vec<Arc<dyn Worker>> = fleet(3)
        .into_iter()
        .map(|w| counting_url_reads(w, Arc::clone(&url_reads)))
        .collect();
    workers[1].increment_load();
    let pool = PoolRecords::new(&workers, &spec, &clock);
    let (loads, _) = reports(&[10, 20, 30], Duration::from_millis(5));
    let at = Instant::now();
    let mut kept = KeptRows::default();
    let _hold = pool.hold_conversion();

    for (turn, rest) in [false, true].into_iter().enumerate() {
        let live = Live {
            rest,
            ..Live::at(spec.engine(), &clock, at, Some(&loads), None)
        };
        let class = turn as u32 + 1;
        url_reads.store(0, Ordering::Relaxed);
        RECORDS_WRITTEN.with(|written| written.set(0));
        let prep = pool.prepare_kept((&workers, &live), (&mut kept, false, true));
        assert_eq!(
            url_reads.load(Ordering::Relaxed),
            0,
            "rest={rest}: contended prepare_kept must defer report lookups until finish_kept"
        );
        let _ = stamped(kept.stamp_rows(), class);
        let (written, reported) = pool.finish_kept((&workers, &live), &mut kept, prep, false);
        assert_eq!(
            url_reads.load(Ordering::Relaxed),
            3,
            "rest={rest}: finish_kept must read each worker's report once"
        );
        assert_eq!(RECORDS_WRITTEN.with(Cell::get), 3, "rest={rest}");
        let mut fresh_rows = Vec::new();
        let (fresh_rows, fresh_facts) = pool.write(&workers, &live, &mut fresh_rows);
        assert_eq!(reported, fresh_facts.reported, "rest={rest}");
        assert_eq!(
            written.iter().map(text).collect::<Vec<_>>(),
            stamped(fresh_rows, class),
            "rest={rest}"
        );
    }

    let basic = fleet(3);
    basic[1].increment_load();
    let basic_pool = PoolRecords::new(&basic, &spec, &clock);
    assert!(basic_pool.stands(&basic, published_word()));
    let _hold_basic = basic_pool.hold_conversion();
    let live = Live::at(spec.engine(), &clock, at, Some(&loads), None);
    let mut basic_kept = KeptRows::default();
    let prep = basic_pool.prepare_kept((&basic, &live), (&mut basic_kept, false, true));
    let _ = stamped(basic_kept.stamp_rows(), 7);
    let (written, reported) = basic_pool.finish_kept((&basic, &live), &mut basic_kept, prep, false);
    let mut fresh_rows = Vec::new();
    let (fresh_rows, fresh_facts) = basic_pool.write(&basic, &live, &mut fresh_rows);
    assert_eq!(reported, fresh_facts.reported);
    assert_eq!(
        written.iter().map(text).collect::<Vec<_>>(),
        stamped(fresh_rows, 7)
    );

    let prep = basic_pool.prepare_kept((&basic, &live), (&mut basic_kept, false, true));
    let _ = stamped(basic_kept.stamp_rows(), 8);
    basic[2].set_status(WorkerStatus::NotReady);
    AVAILABILITY_PROBED.with(|probed| probed.set(0));
    let (written, reported) = basic_pool.finish_kept((&basic, &live), &mut basic_kept, prep, true);
    assert_eq!(
        AVAILABILITY_PROBED.with(Cell::get),
        0,
        "probed contended finish_kept must not rescan availability"
    );
    assert!(written[0].health.healthy && written[1].health.healthy && !written[2].health.healthy);
    let mut fresh_rows = Vec::new();
    let (fresh_rows, fresh_facts) = basic_pool.write(&basic, &live, &mut fresh_rows);
    assert_eq!(reported, fresh_facts.reported);
    assert_eq!(
        written.iter().map(text).collect::<Vec<_>>(),
        stamped(fresh_rows, 8)
    );
}

#[test]
fn a_write_held_to_places_writes_the_rows_at_its_places_alone() {
    const PLACES: [u32; 2] = [1, 4];
    let clock = DecisionClock::new();
    let spec = applied("least_load");
    let workers = fleet(6);
    let pool = PoolRecords::new(&workers, &spec, &clock);
    let (first, _) = reports(&[10, 20, 30, 40, 50, 60], Duration::from_millis(5));
    let (second, _) = reports(&[60, 50, 40, 30, 20, 10], Duration::from_millis(5));
    let mut at = Instant::now();
    let (mut rows, mut stands) = (Vec::new(), Standing::default());
    let mut write = |loads: Option<&Arc<LoadSnapshot>>,
                     counted_key: Option<&'static str>,
                     places: Option<&[u32]>| {
        at += Duration::from_micros(1);
        let live = Live {
            counted_key,
            ..Live::at(spec.engine(), &clock, at, loads, None)
        };
        RECORDS_WRITTEN.with(|written| written.set(0));
        let (written, _) = match places {
            Some(places) => pool.write_held(&workers, &live, &mut rows, &mut stands, places),
            None => pool.write_over::<true, false>(&workers, &live, &mut rows, &mut stands),
        };
        let texts: Vec<_> = written.iter().map(text).collect();
        let read = RECORDS_WRITTEN.with(Cell::get);
        (read, texts, fresh(&pool, &workers, &live))
    };
    let held = Some(&PLACES[..]);

    let (read, whole, fresh_rows) = write(Some(&first), None, held);
    assert_eq!((read, &whole), (6, &fresh_rows), "the first write is whole");

    workers[1].increment_load();
    workers[2].increment_load();
    let (read, written, fresh_rows) = write(Some(&first), None, held);
    assert_eq!(read, 2, "the records at the two places");
    for place in [1, 4] {
        assert_eq!(written[place], fresh_rows[place], "place {place}");
    }
    for place in [0, 2, 3, 5] {
        assert_eq!(written[place], whole[place], "the row at {place} stands");
    }
    assert_ne!(
        written[2], fresh_rows[2],
        "a worker at no place is not read"
    );

    let (read, written, fresh_rows) = write(Some(&first), None, None);
    assert_eq!(
        (read, &written),
        (6, &fresh_rows),
        "every row, written again"
    );

    let (read, written, fresh_rows) = write(Some(&first), None, Some(&[1, 2, 4][..]));
    assert_eq!((read, &written), (6, &fresh_rows), "three places of six");

    let (read, written, fresh_rows) = write(Some(&first), None, Some(&[4, 99][..]));
    assert_eq!(read, 1, "the one place on the list");
    assert_eq!(written[4], fresh_rows[4]);

    workers[4].increment_routing_key_load("key-a");
    for (loads, key) in [
        (Some(&second), None),
        (None, None),
        (Some(&second), None),
        (Some(&second), Some("key-a")),
    ] {
        let (read, written, fresh_rows) = write(loads, key, held);
        assert_eq!((read, &written), (6, &fresh_rows), "whole: {key:?}");
        let (read, written, fresh_rows) = write(loads, key, held);
        assert_eq!(read, 2, "at its places: {key:?}");
        for place in [1, 4] {
            assert_eq!(written[place], fresh_rows[place], "place {place}");
        }
    }
    let (read, written, fresh_rows) = write(Some(&second), Some("key-b"), held);
    assert_eq!(read, 2, "the rows carry a key's count already");
    for place in [1, 4] {
        assert_eq!(written[place], fresh_rows[place], "place {place}");
    }
}
