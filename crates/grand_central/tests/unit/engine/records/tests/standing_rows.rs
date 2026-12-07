//! The rows that stand in a thread's buffer between whole writes: for which
//! list and snapshot they stand, and what a write leaves behind in them.

use super::*;

/// The rows a whole write into a fresh buffer gives: what every write of
/// the same list at the same instant gives, standing rows or none.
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
    for binding in &mut document.bindings {
        if let Some(rule) = &mut binding.sessions {
            rule.assignment = Assignment::MinGroup;
        }
    }
    let (grouped, plain) = (applied_of(document), applied("least_load"));
    assert!(grouped.engine().needs().active_sessions);
    let pool = PoolRecords::new(&workers, &grouped, &clock);
    let (loads, _) = reports(&[10, 20, 30], Duration::from_millis(5));
    let at = Instant::now();
    let counting = Live::at(grouped.engine(), &clock, at, Some(&loads), None);
    let live = Live::at(plain.engine(), &clock, at, Some(&loads), None);

    // A request's key counted on each worker, and another key's.
    let keyed = [Some("key-a"), Some("key-b")].map(|counted_key| Live {
        counted_key,
        ..live
    });

    // The thread's own rows. The vetoes a decision writes into them and
    // its count of requests are written over by the next decision, with
    // the rows standing, and so is the count of its key's requests; a
    // count of sessions the next decision does not read is gone from them.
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

/// A list that stands and hands its workers' states is written over its
/// standing rows by one of two walks, chosen once a write: by each state
/// alone where no stage of the document counts sessions, and by each
/// worker's object too where one does. Either walk writes a record a
/// worker, and what a fresh write gives, with every count moved between
/// the two writes, under a snapshot of reports and under none.
#[test]
fn a_standing_list_is_written_by_its_states_alone_where_no_session_is_counted() {
    let clock = DecisionClock::new();
    let workers = fleet(3);
    let mut document = PolicySpec::preset("manual").expect("a built-in preset");
    for binding in &mut document.bindings {
        if let Some(rule) = &mut binding.sessions {
            rule.assignment = Assignment::MinGroup;
        }
    }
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
            // Every count a record carries moves behind the first write, and
            // a mark in a field no write changes tells that the rows stood.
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

/// A front's own decision under a document of the stock stages alone
/// stamps no row of its list's reported rows the age of its report
/// ([`Live::of_front`]): nothing it runs reads one. Every other field is
/// written what a write that stamps gives: by the whole write, over the
/// rows that stand, at rest, at a held place and in a record read from
/// those rows. A write that stamps finds what such a decision left
/// standing, and stamps every row. A record looked up alone, ahead of its
/// list's conversion, is stamped under every decision.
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
    // A record's text with the age of its report put back at rest.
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
        // The whole write, then the write over the rows that stand, each
        // beside a write that stamps into a buffer of its own. A count
        // moves between the two, and a mark in a field no write changes
        // tells that the rows stood.
        for stood in [false, true] {
            write(&front, &mut rows, &mut stands);
            assert_eq!(mem::replace(&mut rows[0].zone, 0) == 9, stood);
            write(&stamped, &mut aged, &mut marks);
            assert_eq!(texts(&rows), aged.iter().map(unaged).collect::<Vec<_>>());
            rows[0].zone = 9;
            workers[0].increment_load();
        }
        // A write that stamps finds those rows standing, and stamps each.
        write(&stamped, &mut rows, &mut stands);
        assert_eq!(mem::replace(&mut rows[0].zone, 0), 9, "the rows stood");
        write(&stamped, &mut aged, &mut marks);
        assert_eq!(texts(&rows), texts(&aged));
    }
    // A held place and a record read alone carry no age either.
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
    // A record looked up alone, ahead of its list's conversion, is stamped
    // under every decision: the question is not asked there.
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
    // Each write is marked in a field no write changes: where the mark is
    // read again the rows stood. Marked or not, they read as a fresh write.
    let stood = |rows: &mut [Candidate]| {
        let stood = mem::replace(&mut rows[0].zone, 0) == 9;
        assert_eq!(rows.iter().map(text).collect::<Vec<_>>(), fresh);
        rows[0].zone = 9;
        stood
    };
    let (mut facts, cx) = (single(), Constraints::default());
    let mut own = Vec::new();
    for second in [false, true] {
        // The thread's whole write, by a decision: its rows stand from the
        // second on, and carry nothing of the caller's write between.
        let decided = decide(spec.engine(), &pool, &workers, &live, &mut facts, &cx);
        assert_eq!(picked(&decided).0, 0);
        assert_eq!(with_buffers(|buffers| stood(&mut buffers.whole)), second);
        // A caller's own buffer over the same list and snapshot, as a
        // pair's decision writes it: no row stands in it, so the pin, the
        // admission bits and the pair class written behind one write are
        // gone at the next.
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
        // A membership change: new records, here of the same workers.
        PoolRecords::new(&north, &spec, &clock),
    ];
    let lists = [&north, &south, &north];
    let (first, _) = reports(&[10, 20, 30, 40, 50], Duration::from_millis(5));
    let (second, _) = reports(&[50, 40, 30, 20, 10], Duration::from_millis(5));
    let mut at = Instant::now();
    let (mut rows, mut stands) = (Vec::new(), Standing::default());
    // Each write marks a field no write changes: where the mark is read
    // again the rows stood, and nothing was copied. Each decision is later
    // than the one before, so a new snapshot's reports are converted.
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
    // One list under one snapshot: its rows stand from the second write on.
    assert_eq!(
        [stood(0, Some(&first)), stood(0, Some(&first))],
        [false, true]
    );
    // Two lists in turn, new records of the same workers, a new snapshot,
    // and no snapshot at all: each brings its own rows.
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
        // A stage that asks a decision of its own on this thread, over
        // another list: it takes buffers of its own.
        let mut facts = single();
        let cx = Constraints::default();
        let asked = decide(spec.engine(), &pools[1], &inner, &live, &mut facts, &cx);
        assert_eq!(picked(&asked).0, 1);
        assert_eq!(whole.iter().map(text).collect::<Vec<_>>(), before);
        assert_eq!(*stands, named);
    });
}

/// The rows a pair's front hands its decision: `rows` as their write left
/// them, stamped with a pair class and two admission bits of the
/// decision's own, as the front stamps every row behind its write.
#[cfg(feature = "in-process")]
fn stamped(rows: &mut [Candidate], class: u32) -> Vec<String> {
    for row in rows.iter_mut() {
        row.pair_class = class;
        row.has_capacity = class.is_multiple_of(2);
        row.has_room = class.is_multiple_of(3);
    }
    rows.iter().map(text).collect()
}

/// The rows a thread keeps for a list of a pair read, behind the pair's
/// stamp, as a whole write into a fresh buffer reads behind the same
/// stamp: at rest behind a write at rest, read whole behind a write read
/// whole, at every turn from one to the other, under a snapshot of
/// reports and under none. Rows stand where the write before was of the
/// same kind over the same rows, and a write at rest over rows that stand
/// reads no worker object. A key a request counts names no count at rest.
#[cfg(feature = "in-process")]
#[test]
fn rows_kept_for_a_pair_read_as_a_fresh_write_at_rest_and_read_whole() {
    let clock = DecisionClock::new();
    let spec = applied("least_load");
    let workers = fleet(3);
    workers[1].increment_load();
    let pool = PoolRecords::new(&workers, &spec, &clock);
    let (loads, _) = reports(&[10, 20, 30], Duration::from_millis(5));
    // Each write in turn: whether it is at rest, under the snapshot and
    // for a request whose key is counted, and whether its rows stood.
    let turns = [
        (true, true, false, false),
        (true, true, false, true),
        (true, true, true, true),
        (false, true, false, false),
        (false, true, false, true),
        (false, true, true, false),
        (false, true, true, true),
        (true, true, false, false),
        (true, false, false, false),
        (true, false, false, true),
        (false, false, false, false),
        (false, false, false, true),
        (true, true, false, false),
    ];
    let mut at = Instant::now();
    let mut kept = KeptRows::default();
    for (turn, (rest, reported, keyed, stands)) in turns.into_iter().enumerate() {
        // Each decision is later than the one before: a report's age moves.
        at += Duration::from_millis(1);
        let live = Live {
            rest,
            counted_key: keyed.then_some("key-a"),
            ..Live::at(spec.engine(), &clock, at, reported.then_some(&loads), None)
        };
        RECORDS_WRITTEN.with(|written| written.set(0));
        let (written, _) = pool.write_kept(&workers, &live, &mut kept);
        let read = RECORDS_WRITTEN.with(Cell::get);
        // Each write is marked in a field no write changes: where the
        // mark is read again the rows stood, and none was copied.
        let stood = mem::replace(&mut written[0].zone, 0) == 9;
        assert_eq!(stood, stands, "turn {turn}");
        assert_eq!(read, if rest && stands { 0 } else { 3 }, "turn {turn}");
        let class = turn as u32 + 1;
        let mut fresh = Vec::new();
        let (fresh, _) = pool.write(&workers, &live, &mut fresh);
        assert_eq!(
            stamped(written, class),
            stamped(fresh, class),
            "turn {turn}"
        );
        written[0].zone = 9;
        // What a decision read whole writes behind its write: a veto of
        // its host, shown to a plugin in the row.
        if !rest {
            written[1].health.stalled = true;
            written[1].health.breaker_open = true;
        }
        // A worker's count moves between two decisions.
        workers[turn % 3].increment_load();
    }
}

/// A writer that takes a kept buffer itself leaves no rows standing in it,
/// whatever it leaves there: the next write into it is a whole one. So is
/// the write of another list, of as many rows.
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
        let (written, _) = pools[list].write_kept(&lists[list], &live, kept);
        let stood = mem::replace(&mut written[0].zone, 0) == 9;
        let texts: Vec<_> = written.iter().map(text).collect();
        assert_eq!(texts, fresh(&pools[list], &lists[list], &live));
        written[0].zone = 9;
        stood
    };
    let mut kept = KeptRows::default();
    assert_eq!([stood(0, &mut kept), stood(0, &mut kept)], [false, true]);
    // A draw's rows, as many as the list's: it leaves no word of them.
    for row in kept.taken().iter_mut() {
        row.in_flight = 99;
        row.health.stalled = true;
    }
    assert_eq!([stood(0, &mut kept), stood(0, &mut kept)], [false, true]);
    let turns = [1, 1, 0].map(|list| stood(list, &mut kept));
    assert_eq!(turns, [false, true, false], "another list's rows");
}

/// A write held to places writes the records at its places over the rows
/// that stand, and reads no other worker: a row at no place keeps what
/// the write before left, until a write reads it. Over rows that do not
/// stand for it the write is the whole one: a thread's first, the first
/// under a new snapshot or under none, and one that reads another count
/// of sessions than the rows carry. So is a write held to more than a
/// third of its list.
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
    // One write, each later than the one before: held to `places`, or the
    // whole one. How many records it wrote, its rows, and the rows a whole
    // write into a fresh buffer gives at the same instant.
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

    // No rows stand in a thread's buffer at its first write of a list.
    let (read, whole, fresh_rows) = write(Some(&first), None, held);
    assert_eq!((read, &whole), (6, &fresh_rows), "the first write is whole");

    // A worker at a place and one at none take a request each. The write
    // reads the two at its places: the other's row stands as it was left.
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

    // The whole write behind it reads every worker, over the same rows.
    let (read, written, fresh_rows) = write(Some(&first), None, None);
    assert_eq!(
        (read, &written),
        (6, &fresh_rows),
        "every row, written again"
    );

    // Held to more than a third of its list a write is the whole one: its
    // sweep of the list is the cheaper write there.
    let (read, written, fresh_rows) = write(Some(&first), None, Some(&[1, 2, 4][..]));
    assert_eq!((read, &written), (6, &fresh_rows), "three places of six");

    // A place past the list's end names no row.
    let (read, written, fresh_rows) = write(Some(&first), None, Some(&[4, 99][..]));
    assert_eq!(read, 1, "the one place on the list");
    assert_eq!(written[4], fresh_rows[4]);

    // A new snapshot's rows, the list's fixed rows where a decision reads
    // no snapshot, and rows that carry a count of sessions: each is
    // written whole once, and at the places from then on.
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
    // Another key's count is written over the rows at the places.
    let (read, written, fresh_rows) = write(Some(&second), Some("key-b"), held);
    assert_eq!(read, 2, "the rows carry a key's count already");
    for place in [1, 4] {
        assert_eq!(written[place], fresh_rows[place], "place {place}");
    }
}
