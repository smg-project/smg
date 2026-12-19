//! When all workers publish that they are available and the list stands, whole writes here
//! read in-flight counts from saved states without consulting the objects' routing state.
//! Otherwise they read every object, even if only one worker published a veto.
//! Reading a single count uses its object without checking or updating list availability.

use std::cell::RefCell;

use smg_worker::test_support::without_runtime_state;

use super::*;
use crate::{
    document::spec::{Needs, ScoreSpec},
    engine::framework::{Scorer, TieBand},
    stages::{registry::StageRegistry, Lifecycle},
};

/// The registry swaps a replacement's state before listing it. Workers taking requests keep
/// that state, so both reads normally agree. Swapping after listing lets tests distinguish
/// the object's new count from the zero count in the state the list kept.
fn moved_onto_another_state(worker: &Arc<dyn Worker>, in_flight: usize) {
    let other = ready_worker("http://another-state:8000", MODEL);
    for _ in 0..in_flight {
        other.increment_load();
    }
    assert!(worker.inherit_shared_state_from(other.as_ref()));
    assert_eq!(worker.load(), in_flight);
}

/// Wrap workers so `PoolRecords` falls back to object-by-object reads.
fn opaque_list(workers: &[Arc<dyn Worker>]) -> Vec<Arc<dyn Worker>> {
    workers.iter().cloned().map(without_runtime_state).collect()
}

/// In-flight counts for the first two workers.
struct Counts {
    /// Whole writes, including writes over standing rows.
    every: Vec<(u32, u32)>,
    one: Vec<(u32, u32)>,
}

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
        // Reusing rows preserves the zone marker but must replace the count.
        for row in &mut rows {
            (row.zone, row.in_flight) = (9, 99);
        }
        let (written, _) = pool.write_over::<true, false>(workers, live, &mut rows, &mut stands);
        assert!(written.iter().all(|row| row.zone == 9), "the rows stood");
        (written[0].in_flight, written[1].in_flight)
    };
    let (mut every, mut one) = (Vec::new(), Vec::new());
    // Before conversion, a single read looks up its report. Holding the conversion claim
    // forces the whole write to do the same for every row.
    one.push(alone(&reported));
    let claim = pool.converting.try_lock().expect("the claim is free");
    every.push(whole(&reported));
    drop(claim);
    // Once the claim is free, the next write converts reports for subsequent reads.
    every.push(whole(&reported));
    every.push(over_standing_rows(&reported));
    one.push(alone(&reported));
    every.push(whole(&bare));
    every.push(over_standing_rows(&bare));
    one.push(alone(&bare));
    Counts { every, one }
}

#[test]
fn a_list_that_stands_reads_each_count_of_the_state_its_worker_handed() {
    let spec = applied("least_load");
    let clock = DecisionClock::new();
    let workers = fleet(3);
    let pool = pool_records(&workers, &spec, &clock);
    workers[1].increment_load();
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

#[test]
fn a_read_of_one_record_reads_its_workers_object_and_asks_no_worker() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use smg_worker::test_support::count_worker_reads;

    let spec = applied("least_load");
    let clock = DecisionClock::new();
    let workers = fleet(3);
    let pool = pool_records(&workers, &spec, &clock);
    moved_onto_another_state(&workers[0], 2);
    let per_worker_reads: Vec<Arc<AtomicUsize>> = (0..workers.len())
        .map(|_| Arc::new(AtomicUsize::new(0)))
        .collect();
    let counted: Vec<Arc<dyn Worker>> = workers
        .iter()
        .cloned()
        .zip(&per_worker_reads)
        .map(|(w, counter)| count_worker_reads(w, Arc::clone(counter)))
        .collect();
    let live = Live::at(spec.engine(), &clock, Instant::now(), None, None);
    let alone = || pool.read(&counted, &live, 0).expect("a worker").in_flight;

    assert_eq!(alone(), 2, "the object's count");
    let counts: Vec<usize> = per_worker_reads
        .iter()
        .map(|c| c.load(Ordering::Relaxed))
        .collect();
    assert_eq!(
        counts,
        vec![1, 0, 0],
        "reading one record consults only the selected worker"
    );
    let mut rows = Vec::new();
    let (written, _) = pool.write(&workers, &live, &mut rows);
    assert_eq!(
        written[0].in_flight, 0,
        "the list's write: the kept state's"
    );
    assert_eq!(alone(), 2, "behind it the read is of the object still");
}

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
    let opaque = opaque_list(&workers);
    for spec in [&plain, &grouped] {
        let pool = pool_records(&workers, spec, &clock);
        let opaque_pool = pool_records(&opaque, spec, &clock);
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
            assert!(pool.counted().is_some(), "the list stands");
            let by_state = every_record(&pool, &workers, live);
            assert!(opaque_pool.counted().is_none(), "each object is read");
            let by_object = every_record(&opaque_pool, &opaque, live);
            assert_eq!(by_state, by_object);
        }
    }
}

#[test]
fn a_list_hands_its_states_where_it_stands_and_nowhere_else() {
    let spec = applied("least_load");
    let clock = DecisionClock::new();
    let workers = fleet(3);
    let pool = pool_records(&workers, &spec, &clock);
    let states = pool.counted().expect("the list stands");
    assert_eq!(states.len(), workers.len());
    for (state, worker) in states.iter().zip(&workers) {
        let own = worker.runtime_state().expect("the worker's state");
        assert!(Arc::ptr_eq(state, &own), "each worker's own");
    }

    assert!(workers[1].set_overloaded(true));
    assert!(pool.counted().is_none(), "a published veto");
    assert!(workers[1].set_overloaded(false));
    assert!(pool.counted().is_some(), "the veto lifted");

    // Unrelated worker publications bump published_word without invalidating this pool.
    let unrelated = ready_worker("http://unrelated-model:8000", "other-model");
    let before = published_word();
    assert!(unrelated.set_overloaded(true));
    assert!(published_word() > before);
    assert!(
        pool.counted().is_some(),
        "unrelated publications leave standing pool unaffected"
    );

    let unpublished = <BasicWorkerBuilder>::new(url(3))
        .health_config(no_health_check())
        .build();
    let mixed: [Arc<dyn Worker>; 2] = [Arc::clone(&workers[0]), Arc::new(unpublished)];
    let pool = pool_records(&mixed, &spec, &clock);
    assert!(pool.counted().is_none(), "a worker that publishes none");

    let none: [Arc<dyn Worker>; 0] = [];
    let pool = pool_records(&none, &spec, &clock);
    assert!(pool.counted().is_none(), "no worker");

    // PoolRecords::new takes no routing_summaries lock and leaves the summary unset.
    let runtimes: Vec<_> = workers
        .iter()
        .map(|w| w.runtime_state().expect("basic worker runtime"))
        .collect();
    let guards: Vec<_> = runtimes
        .iter()
        .map(|rt| rt.lock_routing_summaries_for_test())
        .collect();
    let without_summary = PoolRecords::new(&workers, &spec, &clock);
    drop(guards);
    assert!(!without_summary.stands());
    assert!(without_summary.counted().is_none());
}

thread_local! {
    /// Each record [`ReadsTheCounts`] was shown on this thread: its place,
    /// its count of requests in flight, its count of the request's key's
    /// requests and its count of keys.
    static SHOWN: RefCell<Vec<(u32, u32, u16, u16)>> = const { RefCell::new(Vec::new()) };
}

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

/// Both session counts come from the kept states where the list stands, else from worker objects.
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
    let pool = pool_records(&workers, &spec, &clock);
    moved_onto_another_state(&workers[0], 2);
    workers[1].increment_load();
    for (worker, key) in [(0, "key-a"), (0, "key-a"), (2, "key-a"), (2, "key-b")] {
        workers[worker].increment_routing_key_load(key);
    }
    let opaque = opaque_list(&workers);
    let opaque_pool = pool_records(&opaque, &spec, &clock);
    let cx = Constraints::default();
    let shown = |pool: &PoolRecords, list: &[Arc<dyn Worker>]| {
        let live = Live::at(spec.engine(), &clock, Instant::now(), None, Some("key-a"));
        let mut facts = single();
        let decision = decide(spec.engine(), pool, list, &live, &mut facts, &cx);
        assert!(decision.pick().is_some(), "a pick");
        SHOWN.take()
    };
    let _ = SHOWN.take();
    // The first worker's keys were raised on its object's new state.
    assert_eq!(
        shown(&pool, &workers),
        [(0, 0, 0, 0), (1, 1, 0, 0), (2, 0, 1, 2)],
        "the list stands"
    );
    assert_eq!(
        shown(&opaque_pool, &opaque),
        [(0, 2, 2, 1), (1, 1, 0, 0), (2, 0, 1, 2)],
        "each object is read"
    );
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
        let pool = pool_records(&workers, &spec, &clock);
        assert!(pool.counted().is_some(), "the list stands");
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
        let opaque = opaque_list(&workers);
        let opaque_pool = pool_records(&opaque, &spec, &clock);
        let pick = |pool: &PoolRecords, list: &[Arc<dyn Worker>]| {
            let mut facts = request;
            picked(&decide(spec.engine(), pool, list, &live, &mut facts, &cx))
        };
        let by_state = pick(&pool, &workers);
        assert!(opaque_pool.counted().is_none(), "each object is read");
        let by_object = pick(&opaque_pool, &opaque);
        assert_eq!(by_state, by_object, "seed {seed}");
        let fewest = workers.iter().map(|worker| worker.routing_key_load()).min();
        let winner = workers[by_state.0 as usize].routing_key_load();
        assert_eq!(Some(winner), fewest, "seed {seed}");
    }
}

/// Consecutive bounded draws perform zero worker reads after unrelated pool publications.
#[test]
fn bounded_draws_do_not_scan_ready_pool_after_unrelated_publication() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use smg_worker::test_support::count_worker_reads;

    let spec = applied("power_of_two");
    let clock = DecisionClock::new();
    let workers = fleet(64);
    let pool = pool_records(&workers, &spec, &clock);
    let reads = Arc::new(AtomicUsize::new(0));
    let counted: Vec<Arc<dyn Worker>> = workers
        .iter()
        .cloned()
        .map(|w| count_worker_reads(w, Arc::clone(&reads)))
        .collect();
    let unrelated = ready_worker("http://unrelated-draw:8000", "other-model");
    let cx = Constraints::default();
    let live = Live::at(spec.engine(), &clock, Instant::now(), None, None);

    // Warm up the first draw before changing the unrelated worker.
    let mut warmup = RequestFacts {
        seed: 1,
        ..single()
    };
    let _ = decide(spec.engine(), &pool, &counted, &live, &mut warmup, &cx);
    reads.store(0, Ordering::Relaxed);

    for step in 0..4_u64 {
        let before = published_word();
        assert!(unrelated.set_overloaded(step % 2 == 0));
        assert!(
            published_word() > before,
            "step {step} moved published_word"
        );
        let mut facts = RequestFacts {
            seed: step + 2,
            ..single()
        };
        let decision = decide(spec.engine(), &pool, &counted, &live, &mut facts, &cx);
        assert!(decision.trace().drew_first(), "step {step} drew first");
        assert_eq!(
            reads.load(Ordering::Relaxed),
            0,
            "step {step} scanned ready pool after unrelated publication"
        );
    }
}

/// `both_stand` and `all_three_stand` match per-pool `stands()` across every mixed-summary arm.
#[cfg(feature = "in-process")]
#[test]
fn both_stand_and_all_three_stand_cover_all_mixed_summary_arms() {
    #[derive(Clone, Copy, Debug)]
    enum Kind {
        Ready,
        Overloaded,
        Empty,
        Opaque,
    }

    let spec = applied("round_robin");
    let clock = DecisionClock::new();

    let make = |kind: Kind| -> (Vec<Arc<dyn Worker>>, PoolRecords, bool) {
        match kind {
            Kind::Ready => {
                let workers = fleet(2);
                let pool = pool_records(&workers, &spec, &clock);
                (workers, pool, true)
            }
            Kind::Overloaded => {
                let workers = fleet(2);
                let pool = pool_records(&workers, &spec, &clock);
                assert!(workers[0].set_overloaded(true));
                (workers, pool, false)
            }
            Kind::Empty => {
                let workers: Vec<Arc<dyn Worker>> = Vec::new();
                let pool = pool_records(&workers, &spec, &clock);
                (workers, pool, true)
            }
            Kind::Opaque => {
                let workers = opaque_list(&fleet(2));
                let pool = pool_records(&workers, &spec, &clock);
                (workers, pool, false)
            }
        }
    };

    let kinds = [Kind::Ready, Kind::Overloaded, Kind::Empty, Kind::Opaque];
    let first: Vec<_> = kinds.iter().map(|&k| (k, make(k))).collect();
    let second: Vec<_> = kinds.iter().map(|&k| (k, make(k))).collect();
    let third: Vec<_> = kinds.iter().map(|&k| (k, make(k))).collect();

    for (ka, (_, pa, ea)) in &first {
        assert_eq!(pa.stands(), *ea, "stands({ka:?})");
        for (kb, (_, pb, eb)) in &second {
            assert_eq!(pa.both_stand(pb), *ea && *eb, "both_stand({ka:?}, {kb:?})");
            for (kc, (_, pc, ec)) in &third {
                assert_eq!(
                    pa.all_three_stand(pb, pc),
                    *ea && *eb && *ec,
                    "all_three_stand({ka:?}, {kb:?}, {kc:?})"
                );
            }
        }
    }

    // Dynamic transitions in one ready pool drop both/all-three, and recover without affecting
    // unrelated pools.
    let (w_a, p_a, _) = make(Kind::Ready);
    let (w_b, p_b, _) = make(Kind::Ready);
    let (w_c, p_c, _) = make(Kind::Ready);
    let unrelated = ready_worker("http://unrelated-triple:8000", "other-model");
    assert!(p_a.both_stand(&p_b));
    assert!(p_a.all_three_stand(&p_b, &p_c));

    assert!(unrelated.set_overloaded(true));
    assert!(p_a.both_stand(&p_b));
    assert!(p_a.all_three_stand(&p_b, &p_c));

    for (idx, group) in [&w_a, &w_b, &w_c].into_iter().enumerate() {
        assert!(group[1].set_overloaded(true));
        assert!(!p_a.all_three_stand(&p_b, &p_c), "pool {idx} overloaded");
        if idx < 2 {
            assert!(!p_a.both_stand(&p_b), "pool {idx} overloaded");
        }
        assert!(group[1].set_overloaded(false));
        assert!(p_a.both_stand(&p_b), "pool {idx} recovered");
        assert!(p_a.all_three_stand(&p_b, &p_c), "pool {idx} recovered");
    }
}
