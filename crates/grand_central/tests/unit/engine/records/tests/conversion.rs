use super::*;
use crate::{engine::view::LoadReportCutoff, load::load_report::tests::ranked_load};

#[test]
fn a_lists_reports_are_converted_once_a_snapshot_by_the_decision_that_holds_it() {
    let spec = applied("least_load");
    let clock = DecisionClock::new();
    let workers = fleet(3);
    let pool = PoolRecords::new(&workers, &spec, &clock);
    let mut rows = Vec::new();
    let begun = Instant::now();
    let at = |millis: u64| begun + Duration::from_millis(millis);
    assert!(held(&pool).is_none() && pool.conversions() == 0);

    let live = Live::at(spec.engine(), &clock, at(0), None, None);
    let _ = pool.write(&workers, &live, &mut rows);
    assert!(held(&pool).is_none() && pool.conversions() == 0);

    let (first, _) = reports(&[100, 200, 300], Duration::from_millis(40));
    let live = Live::at(spec.engine(), &clock, at(1), Some(&first), None);
    let (written, facts) = pool.write(&workers, &live, &mut rows);
    assert!(facts.reported);
    assert_eq!(
        written[1].load.expect("a report").waiting_uncached_tokens,
        200
    );
    let converted = held(&pool).expect("the rows of the first snapshot");
    assert!(converted.is_of(&first));
    assert_eq!(pool.conversions(), 1);

    for millis in 2..6 {
        let live = Live::at(spec.engine(), &clock, at(millis), Some(&first), None);
        let (written, _) = pool.write(&workers, &live, &mut rows);
        assert_eq!(
            written[2].load.expect("a report").waiting_uncached_tokens,
            300
        );
    }
    assert_eq!(pool.conversions(), 1);
    assert!(Arc::ptr_eq(
        &converted,
        &held(&pool).expect("the same rows")
    ));

    let (second, _) = reports(&[900, 800], Duration::from_millis(10));
    let live = Live::at(spec.engine(), &clock, at(10), Some(&second), None);
    let (written, facts) = pool.write(&workers, &live, &mut rows);
    assert_eq!(
        written[0].load.expect("a report").waiting_uncached_tokens,
        900
    );
    assert!(written[2].load.is_none() && !facts.reported);
    let replaced = held(&pool).expect("the rows of the second snapshot");
    assert!(replaced.is_of(&second) && !replaced.is_of(&first));
    assert_eq!(pool.conversions(), 2);

    let name = Arc::downgrade(&first);
    drop(first);
    assert!(name.upgrade().is_none());
    drop(second);
    assert_eq!(replaced.snapshot.strong_count(), 0);
}

fn by_signals(read: bool) -> AppliedSpec {
    let room = r#",{"has-room":{"used":{"signal.kv_tokens_used":1},
                    "capacity_per_worker":"signal.kv_tokens_capacity"}}"#;
    let document = format!(
        r#"{{"apiVersion":"smg.policy/v1",
            "signals":{{"kv_tokens_capacity":{{"unit":"tokens"}},
                       "kv_tokens_used":{{"unit":"tokens"}}}},
            "profiles":{{"p":{{"filter":["healthy"{}],"pick":"random"}}}}}}"#,
        if read { room } else { "" },
    );
    applied_of(serde_json::from_str(&document).expect("a well-formed document"))
}

fn counts(used: &[i32]) -> (Arc<LoadSnapshot>, Instant) {
    let sampled_at = Instant::now();
    let loads = used
        .iter()
        .enumerate()
        .map(|(at, &used)| {
            let mut report = one_rank_load(0, 0.1, 1_000.0);
            report.sampled_at = Some(sampled_at);
            for rank in &mut report.loads {
                rank.num_used_tokens = used;
                rank.max_total_num_tokens = 1_000;
            }
            (url(at), report)
        })
        .collect();
    (LoadSnapshot::from_loads_for_test(loads), sampled_at)
}

fn counted(cells: &SignalCells) -> Vec<Option<(f64, f64)>> {
    (0..3)
        .map(|row| {
            let row = cells.row(row).expect("a row of cells");
            (!row[0].is_none()).then(|| (row[0].value, row[1].value))
        })
        .collect()
}

#[test]
fn a_conversion_makes_the_lists_signal_cells_under_a_document_that_reads_one() {
    let spec = by_signals(true);
    let clock = DecisionClock::new();
    let workers = fleet(3);
    let pool = PoolRecords::new(&workers, &spec, &clock);
    let begun = Instant::now();
    let at = |millis: u64| begun + Duration::from_millis(millis);

    let (first, sampled_at) = counts(&[100, 200]);
    let live = Live::at(spec.engine(), &clock, at(5), Some(&first), None);
    let _ = pool.write(&workers, &live, &mut Vec::new());
    let converted = held(&pool).expect("the rows of the first snapshot");
    assert!(converted.cells.fits(3) && converted.cells.signals() == 2);
    let stated = [Some((1_000.0, 100.0)), Some((1_000.0, 200.0)), None];
    assert_eq!(counted(&converted.cells), stated);
    let dated = converted.cells.cells().iter().take(4);
    assert!(dated
        .map(|cell| cell.sampled_at_micros)
        .eq([clock.micros(sampled_at); 4]));
    let lent = pool.cells(&workers, &live).expect("held cells");
    let own = ptr::eq(lent.cells().expect("cells"), &converted.cells);
    assert!(own, "the cells the conversion left");

    let (second, _) = counts(&[700, 800, 900]);
    let earlier = Live::at(spec.engine(), &clock, at(1), Some(&second), None);
    let lent = pool.cells(&workers, &earlier).expect("held cells");
    let all = [700.0, 800.0, 900.0].map(|used| Some((1_000.0, used)));
    assert_eq!(counted(lent.cells().expect("cells")), all);
    assert!(held(&pool).is_some_and(|rows| rows.is_of(&first)));
    assert_eq!(CELLS.with(Cell::take).cells_mut().capacity(), 0);
    drop(lent);
    assert!(CELLS.with(Cell::take).cells_mut().capacity() >= 6);
    let later = Live::at(spec.engine(), &clock, at(9), Some(&second), None);
    let lent = pool.cells(&workers, &later).expect("held cells");
    assert_eq!(counted(lent.cells().expect("cells")), all);
    assert!(held(&pool).is_some_and(|rows| rows.is_of(&second)));
    assert_eq!(pool.conversions(), 2);
    let bare = Live::at(spec.engine(), &clock, at(10), None, None);
    assert!(pool.cells(&workers, &bare).is_none());

    let unread = by_signals(false);
    let pool = PoolRecords::new(&workers, &unread, &clock);
    let live = Live::at(unread.engine(), &clock, at(5), Some(&first), None);
    let _ = pool.write(&workers, &live, &mut Vec::new());
    let converted = held(&pool).expect("the rows of the first snapshot");
    assert!(converted.cells.cells().is_empty(), "no cell is made");
}

#[test]
fn a_decision_that_holds_another_snapshot_reads_its_own_reports() {
    let spec = applied("least_load");
    let clock = DecisionClock::new();
    let workers = fleet(2);
    let pool = PoolRecords::new(&workers, &spec, &clock);
    let mut rows = Vec::new();
    let begun = Instant::now();
    let at = |millis: u64| begun + Duration::from_millis(millis);
    let (old, _) = reports(&[100, 200], Duration::from_millis(40));
    let (new, _) = reports(&[900], Duration::from_millis(10));

    let live = Live::at(spec.engine(), &clock, at(10), Some(&new), None);
    let _ = pool.write(&workers, &live, &mut rows);
    let converted = held(&pool).expect("the rows of the new snapshot");
    assert!(converted.is_of(&new));

    let live = Live::at(spec.engine(), &clock, at(9), Some(&old), None);
    let (written, facts) = pool.write(&workers, &live, &mut rows);
    assert_eq!(
        written[0].load.expect("a report").waiting_uncached_tokens,
        100
    );
    assert_eq!(
        written[1].load.expect("a report").waiting_uncached_tokens,
        200
    );
    assert!(facts.reported, "the old snapshot holds a report of each");
    assert!(Arc::ptr_eq(
        &converted,
        &held(&pool).expect("the same rows")
    ));
    assert_eq!(pool.conversions(), 1);
    let alone = pool.read(&workers, &live, 1).expect("a worker");
    assert_eq!(text(&alone), text(&written[1]));

    let live = Live::at(spec.engine(), &clock, at(11), Some(&new), None);
    let (written, facts) = pool.write(&workers, &live, &mut rows);
    assert_eq!(
        written[0].load.expect("a report").waiting_uncached_tokens,
        900
    );
    assert!(written[1].load.is_none() && !facts.reported);
    assert_eq!(pool.conversions(), 1);
}

#[test]
fn a_decision_that_waited_ahead_of_the_claim_leaves_the_rows_of_a_later_decision() {
    let spec = applied("least_load");
    let clock = DecisionClock::new();
    let workers = fleet(2);
    let pool = PoolRecords::new(&workers, &spec, &clock);
    let mut rows = Vec::new();
    let begun = Instant::now();
    let at = |millis: u64| begun + Duration::from_millis(millis);
    let (first, _) = reports(&[100, 200], Duration::from_millis(40));
    let (older, _) = reports(&[300, 400], Duration::from_millis(30));
    let (newer, _) = reports(&[900, 950], Duration::from_millis(10));

    let live = Live::at(spec.engine(), &clock, at(1), Some(&first), None);
    let _ = pool.write(&workers, &live, &mut rows);
    assert_eq!(pool.conversions(), 1);

    let waiting = Live::at(spec.engine(), &clock, at(2), Some(&older), None);
    let read_first = pool.reported.load();

    let live = Live::at(spec.engine(), &clock, at(3), Some(&newer), None);
    let _ = pool.write(&workers, &live, &mut rows);
    let converted = held(&pool).expect("the rows of the newer snapshot");
    assert!(converted.is_of(&newer));
    assert_eq!(pool.conversions(), 2);

    let again = pool.convert(&workers, &older, &waiting, &read_first, 2);
    assert_eq!(pool.conversions(), 2, "its snapshot is no newer");
    assert!(again.is_none());
    assert!(Arc::ptr_eq(
        &converted,
        &held(&pool).expect("the same rows")
    ));

    let (written, _) = pool.write(&workers, &waiting, &mut rows);
    assert_eq!(
        written[0].load.expect("a report").waiting_uncached_tokens,
        300
    );
    assert_eq!(
        written[1].load.expect("a report").waiting_uncached_tokens,
        400
    );
    assert_eq!(pool.conversions(), 2);

    let live = Live::at(spec.engine(), &clock, at(4), Some(&newer), None);
    let (written, _) = pool.write(&workers, &live, &mut rows);
    assert_eq!(
        written[0].load.expect("a report").waiting_uncached_tokens,
        900
    );
    assert_eq!(pool.conversions(), 2);

    let equal = Live::at(spec.engine(), &clock, at(3), Some(&older), None);
    assert!(pool
        .convert(&workers, &older, &equal, &read_first, 2)
        .is_none());
    assert_eq!(pool.conversions(), 2);
    let later = Live::at(spec.engine(), &clock, at(5), Some(&older), None);
    let replaced = pool
        .convert(&workers, &older, &later, &read_first, 2)
        .expect("a decision that began later converts");
    assert!(replaced.is_of(&older));
    assert_eq!(pool.conversions(), 3);
}

#[test]
fn a_decision_that_waited_ahead_of_the_claim_leaves_the_lists_count_of_look_ups() {
    let spec = applied("least_load");
    let clock = DecisionClock::new();
    let workers = fleet(2);
    let pool = PoolRecords::new(&workers, &spec, &clock);
    let mut rows = Vec::new();
    let begun = Instant::now();
    let at = |millis: u64| begun + Duration::from_millis(millis);
    let (first, _) = reports(&[100, 200], Duration::from_millis(40));
    let (older, _) = reports(&[300, 400], Duration::from_millis(30));
    let (newer, _) = reports(&[900, 950], Duration::from_millis(10));
    let (fresh, _) = reports(&[500, 600], Duration::from_millis(5));

    let live = Live::at(spec.engine(), &clock, at(1), Some(&first), None);
    let _ = pool.write(&workers, &live, &mut rows);
    let waiting = Live::at(spec.engine(), &clock, at(2), Some(&older), None);
    let read_first = pool.reported.load();
    let live = Live::at(spec.engine(), &clock, at(3), Some(&newer), None);
    let _ = pool.write(&workers, &live, &mut rows);
    assert_eq!(pool.conversions(), 2);

    let drawn = Live::at(spec.engine(), &clock, at(4), Some(&fresh), None);
    assert!(pool
        .convert(&workers, &fresh, &drawn, &pool.reported.load(), 1)
        .is_none());

    assert!(pool
        .convert(&workers, &older, &waiting, &read_first, 1)
        .is_none());
    assert_eq!(pool.conversions(), 2);

    let second = Live::at(spec.engine(), &clock, at(5), Some(&fresh), None);
    let converted = pool
        .convert(&workers, &fresh, &second, &pool.reported.load(), 1)
        .expect("the second look-up of the fourth snapshot converts");
    assert!(converted.is_of(&fresh));
    assert_eq!(pool.conversions(), 3);
}

#[test]
fn a_decision_that_meets_a_conversion_under_way_converts_nothing_and_waits_for_nothing() {
    let spec = applied("least_load");
    let clock = DecisionClock::new();
    let workers = fleet(2);
    let pool = PoolRecords::new(&workers, &spec, &clock);
    let mut rows = Vec::new();
    let (loads, _) = reports(&[100, 200], Duration::from_millis(40));

    let claim = pool.converting.try_lock().expect("the claim is free");
    assert!(
        pool.converting.try_lock().is_none(),
        "one decision holds it"
    );
    let live = Live::at(spec.engine(), &clock, Instant::now(), Some(&loads), None);
    let (written, facts) = pool.write(&workers, &live, &mut rows);
    assert_eq!(
        written[1].load.expect("a report").waiting_uncached_tokens,
        200
    );
    assert!(facts.reported);
    assert!(held(&pool).is_none() && pool.conversions() == 0);

    drop(claim);
    let live = Live::at(spec.engine(), &clock, Instant::now(), Some(&loads), None);
    let _ = pool.write(&workers, &live, &mut rows);
    assert!(held(&pool).is_some_and(|converted| converted.is_of(&loads)));
    assert_eq!(pool.conversions(), 1);
    assert!(pool.converting.try_lock().is_some(), "given back");
}

fn drawn(
    spec: &AppliedSpec,
    clock: &DecisionClock,
    pool: &PoolRecords,
    workers: &[Arc<dyn Worker>],
    loads: &Arc<LoadSnapshot>,
    seed: u64,
) -> Decision {
    let live = Live::at(spec.engine(), clock, Instant::now(), Some(loads), None);
    let mut facts = RequestFacts { seed, ..single() };
    let cx = Constraints::default();
    decide(spec.engine(), pool, workers, &live, &mut facts, &cx)
}

/// A pick of two looks up two a decision, so the 32nd draw pays the last of the 64 and converts.
#[test]
fn draws_convert_a_lists_reports_once_they_looked_up_a_lists_length() {
    let (spec, clock) = (applied("power_of_two"), DecisionClock::new());
    let workers = fleet(64);
    let pool = PoolRecords::new(&workers, &spec, &clock);
    let queued: Vec<i32> = (0..64).map(|at| at * 10).collect();
    for snapshot in 1..=2 {
        let (loads, _) = reports(&queued, Duration::from_millis(5));
        for seed in 1..=31 {
            let decision = drawn(&spec, &clock, &pool, &workers, &loads, seed);
            assert_eq!(decision.pick().expect("a pick").targets.len(), 2);
            assert_eq!(pool.conversions(), snapshot - 1, "decision {seed}");
        }
        let _ = drawn(&spec, &clock, &pool, &workers, &loads, 32);
        assert_eq!(pool.conversions(), snapshot, "the draw that pays the last");
        assert!(held(&pool).is_some_and(|rows| rows.is_of(&loads)));
        for seed in 33..=200 {
            let _ = drawn(&spec, &clock, &pool, &workers, &loads, seed);
        }
        assert_eq!(pool.conversions(), snapshot, "the rows are copied");
    }
}

/// The list names the snapshot it counted under, so a later snapshot at the same memory place
/// starts the count again.
#[test]
fn a_later_snapshot_does_not_inherit_a_lists_count() {
    let (spec, clock) = (applied("power_of_two"), DecisionClock::new());
    let workers = fleet(64);
    let pool = PoolRecords::new(&workers, &spec, &clock);
    let queued: Vec<i32> = (0..64).map(|at| at * 10).collect();
    let (first, _) = reports(&queued, Duration::from_millis(5));
    for seed in 1..=31 {
        let _ = drawn(&spec, &clock, &pool, &workers, &first, seed);
    }
    // One more decision would convert. The snapshot goes, its place stays named.
    let place = Arc::as_ptr(&first).addr();
    drop(first);
    for later in 0..64 {
        let (loads, _) = reports(&queued, Duration::from_millis(5));
        if later == 0 {
            assert_ne!(Arc::as_ptr(&loads).addr(), place, "the place is named");
        }
        for seed in [100 + later, 200 + later] {
            let _ = drawn(&spec, &clock, &pool, &workers, &loads, seed);
            assert_eq!(pool.conversions(), 0, "snapshot {later}");
        }
    }
}

#[test]
fn a_draw_that_finds_the_claim_taken_counts_nothing() {
    let (spec, clock) = (applied("power_of_two"), DecisionClock::new());
    let workers = fleet(64);
    let pool = PoolRecords::new(&workers, &spec, &clock);
    let queued: Vec<i32> = (0..64).map(|at| at * 10).collect();
    let (loads, _) = reports(&queued, Duration::from_millis(5));
    let claim = pool.converting.try_lock().expect("the claim is free");
    for seed in 1..=40 {
        let _ = drawn(&spec, &clock, &pool, &workers, &loads, seed);
    }
    assert_eq!(claim.records, 0, "80 look-ups, none counted");
    drop(claim);
    for seed in 1..=31 {
        let _ = drawn(&spec, &clock, &pool, &workers, &loads, seed);
    }
    assert_eq!(pool.conversions(), 0, "62 counted");
    let _ = drawn(&spec, &clock, &pool, &workers, &loads, 32);
    assert_eq!(pool.conversions(), 1);
}

#[test]
fn a_report_of_two_ranks_is_as_old_as_its_oldest_rank() {
    let spec = applied("least_load");
    let clock = DecisionClock::new();
    let workers = fleet(1);
    let pool = PoolRecords::new(&workers, &spec, &clock);
    let silent = Instant::now();
    let pushed = silent + Duration::from_secs(20);
    let report = ranked_load(pushed, &[(1, Some(silent)), (1, Some(pushed))]);
    let loads = LoadSnapshot::from_loads_for_test(vec![(url(0), report)]);
    let live = Live::at(spec.engine(), &clock, pushed, Some(&loads), None);
    let mut rows = Vec::new();
    let (written, _) = pool.write(&workers, &live, &mut rows);
    assert_eq!(written[0].load_sampled_at_micros, clock.micros(silent));
    let load = written[0].load.expect("a report");
    assert_eq!(load.queued, 2);
    assert_eq!(load.report_age_ms, 20_000);
    for (limit, fresh) in [(15_000, false), (19_999, false), (20_000, true)] {
        let cutoff = LoadReportCutoff::new(clock.micros(pushed), limit);
        assert_eq!(
            cutoff.load(&written[0]).is_some(),
            fresh,
            "age limit {limit} ms"
        );
    }
}

#[test]
fn pool_records_propagates_load_publication_across_direct_and_cached_writes() {
    let spec = applied("least_load");
    let clock = DecisionClock::new();
    let workers = fleet(2);
    let pool = PoolRecords::new(&workers, &spec, &clock);
    let (loads, _) = reports(&[100, 200], Duration::from_millis(5));
    let expected = [0, 1].map(|i| {
        loads
            .scored_for(workers[i].as_ref())
            .expect("scored sample")
            .0
            .publication
    });
    assert!(expected[0] > 0 && expected[0] == expected[1]);

    let mut rows = Vec::new();
    let claim = pool.converting.try_lock().expect("free");
    let live = Live::at(spec.engine(), &clock, Instant::now(), Some(&loads), None);
    let (direct, _) = pool.write(&workers, &live, &mut rows);
    assert_eq!(
        [direct[0].load_publication, direct[1].load_publication],
        expected
    );
    drop(claim);

    let live = Live::at(spec.engine(), &clock, Instant::now(), Some(&loads), None);
    let (cached, _) = pool.write(&workers, &live, &mut rows);
    assert_eq!(
        [cached[0].load_publication, cached[1].load_publication],
        expected
    );
    assert_eq!(pool.conversions(), 1);

    let live = Live::at(spec.engine(), &clock, Instant::now(), None, None);
    let (empty, _) = pool.write(&workers, &live, &mut rows);
    assert_eq!(
        [empty[0].load_publication, empty[1].load_publication],
        [0, 0]
    );
    assert_eq!(
        [empty[0].load_local_at_sample, empty[1].load_local_at_sample],
        [None, None]
    );
}

#[test]
fn pool_records_propagates_local_at_sample_across_direct_and_cached_writes() {
    use smg_worker::load::state::TestFeed;

    let spec = applied("least_load");
    let clock = DecisionClock::new();
    let workers = fleet(2);
    workers[0].enable_load_timeline();
    workers[1].enable_load_timeline();
    for _ in 0..3 {
        workers[0].increment_load();
    }
    let mut rx = None;
    let feed = TestFeed::attached_to(|r| rx = r);
    feed.publish_with_workers(
        &workers,
        &std::collections::HashMap::from([
            (workers[0].url().to_string(), one_rank_load(0, 0.1, 1_000.0)),
            (workers[1].url().to_string(), one_rank_load(0, 0.1, 1_000.0)),
        ]),
    );
    let loads = rx.expect("receiver").borrow().clone();
    let now = Instant::now();
    let pool = PoolRecords::new(&workers, &spec, &clock);
    let mut rows = Vec::new();
    let claim = pool.converting.try_lock().expect("free");
    let live = Live::at(spec.engine(), &clock, now, Some(&loads), None);
    let (direct, _) = pool.write(&workers, &live, &mut rows);
    assert_eq!(direct[0].load_local_at_sample, NonZeroU32::new(4));
    assert_eq!(direct[1].load_local_at_sample, NonZeroU32::new(1));
    drop(claim);

    let live = Live::at(spec.engine(), &clock, now, Some(&loads), None);
    let (cached, _) = pool.write(&workers, &live, &mut rows);
    assert_eq!(cached[0].load_local_at_sample, NonZeroU32::new(4));
    assert_eq!(cached[1].load_local_at_sample, NonZeroU32::new(1));
}
