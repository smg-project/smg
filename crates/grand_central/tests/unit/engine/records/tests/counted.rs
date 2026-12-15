//! A list that stands, read for its counts alone: each record's count of
//! requests in flight is read of the state its worker handed when the list
//! was made, and no worker object's routing state is read. Every other
//! list is read object by object.

use std::cell::RefCell;

use super::*;
use crate::{
    document::spec::{Needs, ScoreSpec},
    engine::framework::{Scorer, TieBand},
    stages::{registry::StageRegistry, Lifecycle},
};

/// Moves `worker`'s object onto another worker's state, which counts
/// `in_flight` requests: the object reads that count from here on, and the
/// state it handed a list made before reads none.
///
/// The worker crate swaps no state of a worker that takes requests, and a
/// registry swaps a replacement's before it lists it. On every worker a
/// list holds the two counts are one value: the swap is how a case tells a
/// count read of the kept state from one read of the object.
fn moved_onto_another_state(worker: &Arc<dyn Worker>, in_flight: usize) {
    let other = ready_worker("http://another-state:8000", MODEL);
    for _ in 0..in_flight {
        other.increment_load();
    }
    assert!(worker.inherit_shared_state_from(other.as_ref()));
    assert_eq!(worker.load(), in_flight);
}

/// Moves the process's word of published states and leaves every worker
/// available: the next write asks its list's workers again.
fn word_moved_by(worker: &Arc<dyn Worker>) {
    assert!(worker.set_overloaded(true));
    assert!(worker.set_overloaded(false));
}

/// The counts of requests in flight that the records of the first two
/// workers carry, by every write that reads its workers.
struct Counts {
    /// By every write of every record: under a snapshot the list holds no
    /// rows of, under one it holds and under none, into a fresh buffer
    /// and over rows that stand.
    every: Vec<(u32, u32)>,
    /// By one record read alone, under each of the three.
    one: Vec<(u32, u32)>,
}

/// [`Counts`] of `pool`, the list made from `workers`.
fn counts_by_every_write(
    pool: &PoolRecords,
    workers: &[Arc<dyn Worker>],
    spec: &AppliedSpec,
    clock: &DecisionClock,
) -> Counts {
    let (loads, _) = reports(&[10, 20, 30], Duration::from_millis(5));
    let at = Instant::now();
    let reported = Live::at(spec.engine(), clock, at, Some(&loads), None);
    let bare = Live::at(spec.engine(), clock, at, None, None);
    let alone = |live: &Live<'_>| {
        let read = |position| pool.read(workers, live, position).expect("a worker");
        (read(0).in_flight, read(1).in_flight)
    };
    let whole = |live: &Live<'_>| {
        let mut rows = Vec::new();
        let (written, _) = pool.write(workers, live, &mut rows);
        (written[0].in_flight, written[1].in_flight)
    };
    let over_standing_rows = |live: &Live<'_>| {
        let (mut rows, mut stands) = (Vec::new(), Standing::default());
        let _ = pool.write_over::<true, false>(workers, live, &mut rows, &mut stands);
        // A mark in a field no write changes, and a count the next write
        // must write over.
        for row in &mut rows {
            (row.zone, row.in_flight) = (9, 99);
        }
        let (written, _) = pool.write_over::<true, false>(workers, live, &mut rows, &mut stands);
        assert!(written.iter().all(|row| row.zone == 9), "the rows stood");
        (written[0].in_flight, written[1].in_flight)
    };
    let (mut every, mut one) = (Vec::new(), Vec::new());
    // The list holds no rows of the snapshot yet. A record alone looks its
    // report up, and so does every record while another decision converts.
    one.push(alone(&reported));
    let claim = pool.converting.try_lock().expect("the claim is free");
    every.push(whole(&reported));
    drop(claim);
    // This write converts the list's reports, and the ones behind it copy
    // the list's rows.
    every.push(whole(&reported));
    every.push(over_standing_rows(&reported));
    one.push(alone(&reported));
    every.push(whole(&bare));
    every.push(over_standing_rows(&bare));
    one.push(alone(&bare));
    Counts { every, one }
}

/// A list every worker of which has published that it is available reads
/// each record's count of requests in flight of the state the worker
/// handed at the list's making, by every write of the list. A published
/// veto has every such write read every object, the vetoed worker's and
/// the others', and the list reads the states again once the veto lifts.
/// A record read alone is read of its worker's object throughout.
#[test]
fn a_list_that_stands_reads_each_count_of_the_state_its_worker_handed() {
    let spec = applied("least_load");
    let clock = DecisionClock::new();
    let workers = fleet(3);
    let pool = PoolRecords::new(&workers, &spec, &clock);
    workers[1].increment_load();
    // The first worker's object counts two requests on another state from
    // here on. The state it handed the list counts none.
    moved_onto_another_state(&workers[0], 2);
    let counts = || counts_by_every_write(&pool, &workers, &spec, &clock);

    let Counts { every, one } = counts();
    assert_eq!(every, [(0, 1); 5], "each count is the kept state's");
    assert_eq!(one, [(2, 1); 3], "a record alone reads its object");
    assert!(workers[2].set_overloaded(true));
    let Counts { every, one } = counts();
    assert_eq!(every, [(2, 1); 5], "a veto: each count is the object's");
    assert_eq!(one, [(2, 1); 3]);
    let live = Live::at(spec.engine(), &clock, Instant::now(), None, None);
    let vetoed = pool.read(&workers, &live, 2).expect("a worker");
    assert!(vetoed.health.overloaded && !vetoed.health.routable());
    assert!(workers[2].set_overloaded(false));
    let Counts { every, one } = counts();
    assert_eq!(every, [(0, 1); 5], "the list stands again");
    assert_eq!(one, [(2, 1); 3]);
}

/// A read of one record reads its own worker's object and asks no worker
/// whether its list stands: the list's kept answer stays as the read
/// found it. Behind a write of the list, which asks and reads the kept
/// states, the read is of the object still.
#[test]
fn a_read_of_one_record_reads_its_workers_object_and_asks_no_worker() {
    let spec = applied("least_load");
    let clock = DecisionClock::new();
    let workers = fleet(3);
    let pool = PoolRecords::new(&workers, &spec, &clock);
    // The first worker's object counts two requests on another state. The
    // state it handed the list counts none.
    moved_onto_another_state(&workers[0], 2);
    let live = Live::at(spec.engine(), &clock, Instant::now(), None, None);
    let alone = || pool.read(&workers, &live, 0).expect("a worker").in_flight;

    assert_eq!(alone(), 2, "the object's count");
    assert!(!pool.stood(published_word()), "the read asked no worker");
    let mut rows = Vec::new();
    let (written, _) = pool.write(&workers, &live, &mut rows);
    assert_eq!(
        written[0].in_flight, 0,
        "the list's write: the kept state's"
    );
    assert_eq!(alone(), 2, "behind it the read is of the object still");
}

/// Every record of `pool` as `live` reads it, as text: by a whole write,
/// by two writes over rows that stand, and each one read alone.
fn every_record(pool: &PoolRecords, workers: &[Arc<dyn Worker>], live: &Live<'_>) -> Vec<String> {
    let mut rows = Vec::new();
    let (written, _) = pool.write(workers, live, &mut rows);
    let mut texts: Vec<String> = written.iter().map(text).collect();
    let (mut rows, mut stands) = (Vec::new(), Standing::default());
    for _ in 0..2 {
        let (written, _) = pool.write_over::<true, false>(workers, live, &mut rows, &mut stands);
        texts.extend(written.iter().map(text));
        // What a decision leaves on its rows is written over by the next.
        for row in written {
            row.health.stalled = true;
            row.in_flight = 99;
        }
    }
    let alone = |position| text(&pool.read(workers, live, position).expect("a worker"));
    texts.extend((0..workers.len() as u32).map(alone));
    texts
}

/// A record read of its worker's state is the record its object states,
/// field for field: under a document that reads no count of sessions,
/// under one that reads each worker's count of keys, with a request's
/// key counted and with none, under a snapshot and under none.
#[test]
fn a_record_read_of_its_workers_state_is_the_record_its_object_states() {
    let clock = DecisionClock::new();
    let workers = fleet(4);
    for (at, worker) in workers.iter().enumerate() {
        (0..at).for_each(|_| worker.increment_load());
    }
    for (worker, key) in [(1, "key-a"), (1, "key-a"), (3, "key-a"), (3, "key-b")] {
        workers[worker].increment_routing_key_load(key);
    }
    let mut document = PolicySpec::preset("manual").expect("a built-in preset");
    document.rule_mut(0).expect("the preset's rule").assignment = Assignment::MinGroup;
    let (grouped, plain) = (applied_of(document), applied("least_load"));
    assert!(grouped.engine().needs().active_sessions);
    let (loads, _) = reports(&[10, 20, 30, 40], Duration::from_millis(5));
    let at = Instant::now();
    for spec in [&plain, &grouped] {
        let pool = PoolRecords::new(&workers, spec, &clock);
        let live = Live::at(spec.engine(), &clock, at, Some(&loads), None);
        let keyed = Live {
            counted_key: Some("key-a"),
            ..live
        };
        let bare = Live {
            loads: None,
            ..keyed
        };
        for live in [&live, &keyed, &bare] {
            assert!(pool.counted(&workers).is_some(), "the list stands");
            let by_state = every_record(&pool, &workers, live);
            // The word moved and another decision holds the list's claim:
            // this one asks no worker and reads every object.
            word_moved_by(&workers[0]);
            let claim = pool.asking.lock();
            assert!(pool.counted(&workers).is_none(), "each object is read");
            let by_object = every_record(&pool, &workers, live);
            drop(claim);
            assert_eq!(by_state, by_object);
        }
    }
}

/// A list hands its workers' states where it stands, each worker's own by
/// its place, and nowhere else: not under a published veto, not while
/// another decision holds its claim behind a move of the word, not with a
/// worker that publishes no state, and not where it holds no worker.
#[test]
fn a_list_hands_its_states_where_it_stands_and_nowhere_else() {
    let spec = applied("least_load");
    let clock = DecisionClock::new();
    let workers = fleet(3);
    let pool = PoolRecords::new(&workers, &spec, &clock);
    let states = pool.counted(&workers).expect("the list stands");
    assert_eq!(states.len(), workers.len());
    for (state, worker) in states.iter().zip(&workers) {
        let own = worker.runtime_state().expect("the worker's state");
        assert!(Arc::ptr_eq(state, &own), "each worker's own");
    }

    assert!(workers[1].set_overloaded(true));
    assert!(pool.counted(&workers).is_none(), "a published veto");
    assert!(workers[1].set_overloaded(false));
    assert!(pool.counted(&workers).is_some(), "the veto lifted");

    word_moved_by(&workers[1]);
    let claim = pool.asking.lock();
    assert!(pool.counted(&workers).is_none(), "the claim is taken");
    drop(claim);
    assert!(pool.counted(&workers).is_some(), "the claim is free");

    let unpublished = <BasicWorkerBuilder>::new(url(3))
        .health_config(no_health_check())
        .build();
    let mixed: [Arc<dyn Worker>; 2] = [Arc::clone(&workers[0]), Arc::new(unpublished)];
    let pool = PoolRecords::new(&mixed, &spec, &clock);
    assert!(
        pool.counted(&mixed).is_none(),
        "a worker that publishes none"
    );

    let none: [Arc<dyn Worker>; 0] = [];
    let pool = PoolRecords::new(&none, &spec, &clock);
    assert!(pool.counted(&none).is_none(), "no worker");
}

thread_local! {
    /// Each record [`ReadsTheCounts`] was shown on this thread: its place,
    /// its count of requests in flight, its count of the request's key's
    /// requests and its count of keys.
    static SHOWN: RefCell<Vec<(u32, u32, u16, u16)>> = const { RefCell::new(Vec::new()) };
}

/// A scorer of a host's own that reads both counts of sessions a worker
/// object keeps, and keeps what each record it is shown states.
#[derive(Debug)]
struct ReadsTheCounts;

impl Lifecycle for ReadsTheCounts {}

impl Scorer for ReadsTheCounts {
    fn name(&self) -> &'static str {
        "reads-the-counts"
    }

    fn score(
        &self,
        _: &RequestFacts<'_>,
        rows: &[Candidate],
        kept: &[u32],
        out: &mut [f32],
    ) -> TieBand {
        let shown = kept.iter().map(|&at| {
            let row = &rows[at as usize];
            let sessions = (row.session_in_flight, row.active_sessions);
            (row.position, row.in_flight, sessions.0, sessions.1)
        });
        SHOWN.with_borrow_mut(|kept| kept.extend(shown));
        out.fill(0.5);
        TieBand::NORMALIZED
    }

    fn needs(&self) -> Needs {
        Needs {
            session_in_flight: true,
            active_sessions: true,
            ..Needs::default()
        }
    }
}

/// A stage of a host's own is the one reader of the two counts of sessions
/// in its document: no stage of the crate's reads either there. A single
/// request's decision shows it both counts, read of the kept states over a
/// list that stands, and of each worker object over one read object by
/// object.
#[test]
fn a_hosts_own_stage_that_alone_reads_the_session_counts_is_shown_them_by_either_read() {
    let mut catalog = StageRegistry::builtin();
    catalog
        .scorer("reads-the-counts", || Box::new(ReadsTheCounts))
        .expect("a free name");
    // A picker that compares every row it is left: the scorer is shown each.
    let mut document = PolicySpec::preset("least_load").expect("a built-in preset");
    document.generation = 1;
    let stock = applied_of(document.clone());
    let needs = stock.engine().needs();
    assert!(!needs.session_in_flight && !needs.active_sessions);
    for profile in document.profiles.values_mut() {
        let own = ScoreSpec::Name("reads-the-counts".to_owned());
        profile.score.push(own);
    }
    let spec =
        AppliedSpec::validate_in(&document, &catalog, &[]).expect("the catalog holds the scorer");
    let needs = spec.engine().needs();
    assert!(needs.session_in_flight && needs.active_sessions);

    let clock = DecisionClock::new();
    let workers = fleet(3);
    let pool = PoolRecords::new(&workers, &spec, &clock);
    moved_onto_another_state(&workers[0], 2);
    workers[1].increment_load();
    for (worker, key) in [(0, "key-a"), (0, "key-a"), (2, "key-a"), (2, "key-b")] {
        workers[worker].increment_routing_key_load(key);
    }
    let cx = Constraints::default();
    let shown = || {
        let live = Live::at(spec.engine(), &clock, Instant::now(), None, Some("key-a"));
        let mut facts = single();
        let decision = decide(spec.engine(), &pool, &workers, &live, &mut facts, &cx);
        assert!(decision.pick().is_some(), "a pick");
        SHOWN.take()
    };
    let _ = SHOWN.take();
    // The first worker's keys were raised on its object's new state.
    assert_eq!(
        shown(),
        [(0, 0, 0, 0), (1, 1, 0, 0), (2, 0, 1, 2)],
        "the list stands"
    );
    word_moved_by(&workers[1]);
    let claim = pool.asking.lock();
    assert_eq!(
        shown(),
        [(0, 2, 2, 1), (1, 1, 0, 0), (2, 0, 1, 2)],
        "each object is read"
    );
    drop(claim);
}

/// The next value of a xorshift stream: a case's seeded draws.
fn next(state: &mut u64) -> u64 {
    *state ^= *state << 13;
    *state ^= *state >> 7;
    *state ^= *state << 17;
    *state
}

/// A count of sessions as a record carries it.
fn saturated(count: usize) -> u16 {
    u16::try_from(count).unwrap_or(u16::MAX)
}

/// Seed for seed, over lists of 1 to 600 workers that hold random session
/// keys, a list that stands writes each record's two counts of sessions as
/// its worker object states them, with a request's key and with none,
/// under a snapshot and under none. A profile that places on the fewest
/// sessions picks the worker it picks over the same list read object by
/// object, and that worker holds the fewest keys.
#[test]
fn a_list_that_stands_writes_the_session_counts_its_objects_state_seed_for_seed() {
    let mut document = PolicySpec::preset("least_load").expect("a built-in preset");
    for profile in document.profiles.values_mut() {
        profile.score = vec!["fewest-sessions".into()];
        profile.pick = PickSpec::from("best");
    }
    let spec = applied_of(document);
    assert!(spec.engine().needs().active_sessions);
    let clock = DecisionClock::new();
    let cx = Constraints::default();
    for seed in 0..64_u64 {
        let mut state = (seed + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        let size = match seed {
            0 => 1,
            1 => 600,
            _ => 1 + next(&mut state) % 600,
        };
        let workers = fleet(usize::try_from(size).expect("a small size"));
        // Up to five keys a worker, of eight names: counts tie and differ,
        // and a key raised twice on one worker counts two in flight.
        for worker in &workers {
            for _ in 0..next(&mut state) % 6 {
                worker.increment_routing_key_load(&format!("key-{}", next(&mut state) % 8));
            }
        }
        let pool = PoolRecords::new(&workers, &spec, &clock);
        assert!(pool.counted(&workers).is_some(), "the list stands");
        let (loads, _) = reports(&vec![0; workers.len()], Duration::from_millis(5));
        let live = Live::at(spec.engine(), &clock, Instant::now(), None, None);
        for counted_key in [None, Some("key-0")] {
            // The second write under the snapshot copies the list's rows.
            for loads in [None, Some(&loads), Some(&loads)] {
                let live = Live {
                    loads,
                    counted_key,
                    ..live
                };
                let mut rows = Vec::new();
                let (written, _) = pool.write(&workers, &live, &mut rows);
                assert_eq!(written.len(), workers.len());
                for row in &*written {
                    let worker = &workers[row.position as usize];
                    let in_flight = counted_key.map_or(0, |key| worker.routing_key_inflight(key));
                    assert_eq!(
                        (row.session_in_flight, row.active_sessions),
                        (saturated(in_flight), saturated(worker.routing_key_load())),
                        "seed {seed}, place {}",
                        row.position
                    );
                }
            }
        }
        let request = RequestFacts {
            seed: next(&mut state) | 1,
            ..single()
        };
        let pick = || {
            let mut facts = request;
            picked(&decide(
                spec.engine(),
                &pool,
                &workers,
                &live,
                &mut facts,
                &cx,
            ))
        };
        let by_state = pick();
        word_moved_by(&workers[0]);
        let claim = pool.asking.lock();
        assert!(pool.counted(&workers).is_none(), "each object is read");
        let by_object = pick();
        drop(claim);
        assert_eq!(by_state, by_object, "seed {seed}");
        let fewest = workers.iter().map(|worker| worker.routing_key_load()).min();
        let winner = workers[by_state.0 as usize].routing_key_load();
        assert_eq!(Some(winner), fewest, "seed {seed}");
    }
}
