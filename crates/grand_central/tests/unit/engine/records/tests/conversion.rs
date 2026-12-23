use super::*;
use crate::load::load_report::tests::ranked_load;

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
    assert_eq!(
        clock.micros(pushed) - written[0].load_sampled_at_micros,
        20_000_000
    );
    let load = written[0].load.expect("a report");
    assert_eq!(load.queued, 2);
    assert_eq!(load.report_age_ms, 20_000);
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
}

#[tokio::test]
async fn pool_cells_date_buffered_burst_signals_by_receipt_freshness() {
    use smg_worker::{
        common_proto::EngineLoad,
        test_support::{LoadReaders, WorkerMonitor, WorkerRegistry},
    };

    let spec = by_signals(true);
    let clock = DecisionClock::new();
    let workers = fleet(1);
    let pool = PoolRecords::new(&workers, &spec, &clock);

    let registry = Arc::new(WorkerRegistry::new());
    registry
        .register(Arc::clone(&workers[0]))
        .expect("a free address");
    let monitor = Arc::new(WorkerMonitor::new(
        registry,
        Arc::new(LoadReaders::Aware),
        1,
        false,
        false,
    ));

    let burst_start = Instant::now();
    let received_at = burst_start + Duration::from_secs(2);
    let record = EngineLoad {
        running_requests: 1,
        num_used_tokens: Some(200),
        max_total_num_tokens: Some(1_000),
        age_ms: 0,
        load_only: true,
        ..EngineLoad::default()
    };
    monitor.apply_pushed_load_sent_by(&workers[0], 0, &record, received_at, burst_start);
    monitor.flush_pushed_for_test();
    let loads = monitor.load_snapshot();

    let live = Live::at(spec.engine(), &clock, received_at, Some(&loads), None);
    let held_cells = pool.cells(&workers, &live).expect("signal cells");
    let row = held_cells
        .cells()
        .expect("cells")
        .row(0)
        .expect("worker 0 row");
    let min_expected = clock.micros(received_at - Duration::from_millis(50));
    assert!(
        row[0].sampled_at_micros >= min_expected && row[1].sampled_at_micros >= min_expected,
        "scoring signal cells must use receipt freshness, not 2s-old burst anchor: \
         cap={}, used={}, min_expected={min_expected}",
        row[0].sampled_at_micros,
        row[1].sampled_at_micros
    );
}

#[tokio::test]
async fn aged_pushed_running_prefill_decays_to_match_rebased_poll_across_cached_reads() {
    use smg_worker::{
        common_proto::EngineLoad,
        test_support::{LoadReaders, WorkerMonitor, WorkerRegistry},
        worker::{LoadReportSource, SchedulerLoadSnapshot, WorkerLoadResponse},
    };

    use crate::{engine::framework::Scorer, policies::least_load::LeastLoad};

    let spec = applied("least_load");
    let clock = DecisionClock::new();
    let workers = fleet(2);
    let pool = PoolRecords::new(&workers, &spec, &clock);
    let registry = Arc::new(WorkerRegistry::new());
    for w in &workers {
        registry.register(Arc::clone(w)).expect("registered");
    }
    let monitor = Arc::new(WorkerMonitor::new(
        registry,
        Arc::new(LoadReaders::Aware),
        3600,
        false,
        false,
    ));

    let t0 = Instant::now();
    let t1 = t0 + Duration::from_secs(1);

    // Worker 0: aged pushed TokenSpeed sample (10,000 tokens draining at 10,000 tokens/s).
    let pushed = EngineLoad {
        running_requests: 1,
        estimated_running_prefill_tokens: Some(10_000.0),
        estimated_prefill_token_rate: Some(10_000.0),
        dp_rank_count: Some(1),
        load_only: true,
        ..EngineLoad::default()
    };
    monitor.apply_pushed_load(&workers[0], 0, &pushed, t0);
    // Worker 1: steady 5,000-token prefill with no decay rate.
    let steady = EngineLoad {
        running_requests: 1,
        estimated_running_prefill_tokens: Some(5_000.0),
        dp_rank_count: Some(1),
        load_only: true,
        ..EngineLoad::default()
    };
    monitor.apply_pushed_load(&workers[1], 0, &steady, t0);
    monitor.flush_pushed_for_test();
    let loads = monitor.load_snapshot();

    let ll = LeastLoad::new(0.15, 1024, 2000.0);
    let mut rows = Vec::new();
    let mut scores = [0.0f32; 2];

    // At t0 (snapshot miss -> convert): worker 0's pushed sample carries the 20ms one-way margin
    // (10,000 - 200 = 9,800 remaining), still heavier than worker 1's 5,000.
    let live0 = Live::at(spec.engine(), &clock, t0, Some(&loads), None);
    let (written0, _) = pool.write(&workers, &live0, &mut rows);
    assert_eq!(written0[0].load.expect("w0").running_prefill_tokens, 9_800);
    ll.score(&RequestFacts::default(), written0, &[0, 1], &mut scores);
    assert_eq!(scores, [0.0, 1.0], "at t0 worker 1 is lighter");
    assert_eq!(pool.conversions(), 1);

    // At t1 (SAME snapshot -> cached Reported hit!): worker 0 drained to 0, beating worker 1.
    let live1 = Live::at(spec.engine(), &clock, t1, Some(&loads), None);
    let (written1, _) = pool.write(&workers, &live1, &mut rows);
    assert_eq!(pool.conversions(), 1, "must reuse cached Reported");
    assert_eq!(written1[0].load.expect("w0").running_prefill_tokens, 0);
    ll.score(&RequestFacts::default(), written1, &[0, 1], &mut scores);
    assert_eq!(scores, [1.0, 0.0], "at t1 drained push must beat steady 5k");

    // Drawn/single-row read on the cached snapshot must also observe decayed tokens.
    let read0 = pool.read(&workers, &live1, 0).expect("row 0");
    assert_eq!(read0.load.expect("w0").running_prefill_tokens, 0);

    // Compare aged push directly against a GetLoads-rebased poll at t1: equal score (tie).
    let mut polled_rank = SchedulerLoadSnapshot {
        dp_rank: 0,
        num_running_reqs: 1,
        estimated_running_prefill_tokens: Some(10_000.0),
        estimated_prefill_token_rate: Some(10_000.0),
        sampled_at: Some(t0),
        ..Default::default()
    };
    polled_rank.rebase_prefill_work(t0, t1);
    polled_rank.sampled_at = Some(t1);
    let poll_resp = WorkerLoadResponse {
        dp_rank_count: 1,
        source: LoadReportSource::Poll,
        sampled_at: Some(t1),
        loads: vec![polled_rank],
        ..Default::default()
    };
    let mut push_resp = WorkerLoadResponse {
        dp_rank_count: 1,
        source: LoadReportSource::Events,
        sampled_at: Some(t0),
        loads: vec![SchedulerLoadSnapshot {
            dp_rank: 0,
            num_running_reqs: 1,
            estimated_running_prefill_tokens: Some(10_000.0),
            estimated_prefill_token_rate: Some(10_000.0),
            sampled_at: Some(t0),
            ..Default::default()
        }],
        ..Default::default()
    };
    push_resp.loads[0].sampled_at = Some(t0);
    let pair_loads = LoadSnapshot::from_loads_for_test(vec![
        (workers[0].url().to_owned(), push_resp),
        (workers[1].url().to_owned(), poll_resp),
    ]);
    let live_pair = Live::at(spec.engine(), &clock, t1, Some(&pair_loads), None);
    let (pair_rows, _) = pool.write(&workers, &live_pair, &mut rows);
    ll.score(&RequestFacts::default(), pair_rows, &[0, 1], &mut scores);
    assert_eq!(scores, [1.0, 1.0], "aged push and rebased poll must tie");
}

fn decaying_snapshot(
    workers: &[Arc<dyn Worker>],
    specs: &[(f64, Option<f64>)],
    sampled_at: Instant,
) -> Arc<LoadSnapshot> {
    use smg_worker::worker::{LoadReportSource, SchedulerLoadSnapshot, WorkerLoadResponse};

    LoadSnapshot::from_loads_for_test(
        workers
            .iter()
            .zip(specs)
            .map(|(w, &(tokens, rate))| {
                (
                    w.url().to_owned(),
                    WorkerLoadResponse {
                        dp_rank_count: 1,
                        source: LoadReportSource::Events,
                        sampled_at: Some(sampled_at),
                        loads: vec![SchedulerLoadSnapshot {
                            dp_rank: 0,
                            num_running_reqs: 1,
                            estimated_running_prefill_tokens: Some(tokens),
                            estimated_prefill_token_rate: rate,
                            sampled_at: Some(sampled_at),
                            ..Default::default()
                        }],
                        ..Default::default()
                    },
                )
            })
            .collect(),
    )
}

#[test]
fn write_held_rebases_only_held_places_without_url_lookups() {
    use std::sync::atomic::{AtomicBool, AtomicUsize};

    use smg_worker::test_support::counting_url_reads;

    #[derive(Debug)]
    struct SwapReported<'a> {
        swapped: AtomicBool,
        pool: &'a PoolRecords,
        workers: &'a [Arc<dyn Worker>],
        live: Live<'a>,
    }

    impl WorkerVerdict for SwapReported<'_> {
        fn overloaded(&self, _: Role, _: (WorkerId, u16)) -> Option<bool> {
            if !self.swapped.swap(true, Ordering::Relaxed) {
                let before = RECORDS_WRITTEN.with(Cell::get);
                let mut other = Vec::new();
                let _ = self.pool.write(self.workers, &self.live, &mut other);
                RECORDS_WRITTEN.with(|w| w.set(before));
            }
            None
        }
    }

    const PLACES: [u32; 2] = [1, 4];
    const OTHER_PLACES: [u32; 2] = [0, 3];
    const RACE_PLACES: [u32; 2] = [3, 5];
    let spec = applied("least_load");
    let clock = DecisionClock::new();
    let plain = fleet(6);
    let url_reads = Arc::new(AtomicUsize::new(0));
    let workers: Vec<Arc<dyn Worker>> = plain
        .iter()
        .map(|w| counting_url_reads(Arc::clone(w), Arc::clone(&url_reads)))
        .collect();
    let t0 = Instant::now();
    let t1 = t0 + Duration::from_secs(1);
    let t_race = t0 + Duration::from_millis(1_500);
    let t2 = t0 + Duration::from_secs(2);
    let loads0 = decaying_snapshot(
        &plain,
        &[
            (10_000.0, Some(10_000.0)),
            (10_000.0, Some(10_000.0)),
            (5_000.0, None),
            (8_000.0, Some(4_000.0)),
            (10_000.0, Some(10_000.0)),
            (10_000.0, Some(5_000.0)),
        ],
        t0,
    );
    let loads1 = decaying_snapshot(
        &plain,
        &[
            (9_000.0, Some(1_000.0)),
            (9_000.0, Some(1_000.0)),
            (9_000.0, None),
            (9_000.0, Some(1_000.0)),
            (9_000.0, Some(1_000.0)),
            (9_000.0, Some(1_000.0)),
        ],
        t2,
    );

    for with_summary in [false, true] {
        let pool = if with_summary {
            pool_records(&plain, &spec, &clock)
        } else {
            PoolRecords::new(&workers, &spec, &clock)
        };
        assert_eq!(
            pool.counted().is_some(),
            with_summary,
            "summary={with_summary}: PoolRoutingSummary must activate counted path"
        );
        let (mut rows, mut stands) = (Vec::new(), Standing::default());
        let live0 = Live::at(spec.engine(), &clock, t0, Some(&loads0), None);
        let (written0, _) = pool.write_held(&workers, &live0, &mut rows, &mut stands, &PLACES);
        assert_eq!(pool.conversions(), 1);
        assert_eq!(written0[0].load.expect("w0").running_prefill_tokens, 10_000);
        assert_eq!(written0[1].load.expect("w1").running_prefill_tokens, 10_000);

        url_reads.store(0, Ordering::Relaxed);
        RECORDS_WRITTEN.with(|w| w.set(0));
        let live1 = Live::at(spec.engine(), &clock, t1, Some(&loads0), None);
        let (written1, _) = pool.write_held(&workers, &live1, &mut rows, &mut stands, &PLACES);
        assert_eq!(
            url_reads.load(Ordering::Relaxed),
            0,
            "summary={with_summary}"
        );
        assert_eq!(RECORDS_WRITTEN.with(Cell::get), 2, "summary={with_summary}");
        assert_eq!(written1[1].load.expect("w1").running_prefill_tokens, 0);
        assert_eq!(written1[4].load.expect("w4").running_prefill_tokens, 0);
        assert_eq!(
            written1[0].load.expect("w0").running_prefill_tokens,
            10_000,
            "summary={with_summary}: non-held place 0 must not be rebased"
        );
        assert_eq!(
            written1[3].load.expect("w3").running_prefill_tokens,
            8_000,
            "summary={with_summary}: non-held place 3 must not be rebased"
        );
        assert_eq!(
            written1[5].load.expect("w5").running_prefill_tokens,
            10_000,
            "summary={with_summary}: non-held place 5 must not be rebased"
        );

        url_reads.store(0, Ordering::Relaxed);
        RECORDS_WRITTEN.with(|w| w.set(0));
        let (written_other, _) =
            pool.write_held(&workers, &live1, &mut rows, &mut stands, &OTHER_PLACES);
        assert_eq!(
            url_reads.load(Ordering::Relaxed),
            0,
            "summary={with_summary}"
        );
        assert_eq!(RECORDS_WRITTEN.with(Cell::get), 2, "summary={with_summary}");
        assert_eq!(written_other[0].load.expect("w0").running_prefill_tokens, 0);
        assert_eq!(
            written_other[3].load.expect("w3").running_prefill_tokens,
            4_000
        );
        assert_eq!(
            written_other[5].load.expect("w5").running_prefill_tokens,
            10_000,
            "summary={with_summary}: untouched place 5 must keep t0 value"
        );

        let swapper = SwapReported {
            swapped: AtomicBool::new(false),
            pool: &pool,
            workers: &plain,
            live: Live::at(spec.engine(), &clock, t2, Some(&loads1), None),
        };
        let live_race = Live::at(spec.engine(), &clock, t_race, Some(&loads0), None)
            .judged_by(Role::Single, Some(&swapper));
        url_reads.store(0, Ordering::Relaxed);
        RECORDS_WRITTEN.with(|w| w.set(0));
        let (written_after, _) =
            pool.write_held(&workers, &live_race, &mut rows, &mut stands, &RACE_PLACES);
        assert!(
            swapper.swapped.load(Ordering::Relaxed),
            "summary={with_summary}: swap must fire during held-row refresh"
        );
        assert_eq!(pool.conversions(), 2, "summary={with_summary}");
        assert!(
            held(&pool).is_some_and(|r| r.is_of(&loads1)),
            "summary={with_summary}: cache must now hold loads1"
        );
        assert_eq!(
            url_reads.load(Ordering::Relaxed),
            0,
            "summary={with_summary}: mid-refresh replacement must stay on held guard"
        );
        assert_eq!(RECORDS_WRITTEN.with(Cell::get), 2, "summary={with_summary}");
        assert_eq!(
            written_after[3].load.expect("w3").running_prefill_tokens,
            2_000,
            "summary={with_summary}: must decay from original loads0 report"
        );
        assert_eq!(
            written_after[5].load.expect("w5").running_prefill_tokens,
            2_500,
            "summary={with_summary}: must decay from original loads0 report"
        );
        assert_eq!(
            written_after[2].load.expect("w2").running_prefill_tokens,
            5_000,
            "summary={with_summary}: untouched place 2 must keep loads0 value"
        );
    }
}

#[test]
fn reported_prefill_decay_indexes_directly_by_position_for_write_held_and_singly() {
    use std::sync::atomic::AtomicUsize;

    use smg_worker::test_support::counting_url_reads;

    let spec = applied("least_load");
    let clock = DecisionClock::new();
    let plain = fleet(6);
    let url_reads = Arc::new(AtomicUsize::new(0));
    let workers: Vec<Arc<dyn Worker>> = plain
        .iter()
        .map(|w| counting_url_reads(Arc::clone(w), Arc::clone(&url_reads)))
        .collect();
    let t0 = Instant::now();
    let t1 = t0 + Duration::from_secs(1);

    let flat = decaying_snapshot(
        &plain,
        &[
            (1_000.0, None),
            (2_000.0, None),
            (3_000.0, None),
            (4_000.0, None),
            (5_000.0, None),
            (6_000.0, None),
        ],
        t0,
    );
    let flat_pool = PoolRecords::new(&workers, &spec, &clock);
    let mut rows = Vec::new();
    let live_flat = Live::at(spec.engine(), &clock, t0, Some(&flat), None);
    let _ = flat_pool.write(&workers, &live_flat, &mut rows);
    let flat_rep = held(&flat_pool).expect("flat converted");
    assert!(flat_rep.prefill_decay.is_empty());
    assert!(flat_rep.decaying.is_empty());

    let sparse = decaying_snapshot(
        &plain,
        &[
            (5_000.0, None),
            (10_000.0, Some(6_000.0)),
            (7_000.0, None),
            (8_000.0, Some(4_000.0)),
            (9_000.0, Some(9_000.0)),
            (3_000.0, None),
        ],
        t0,
    );
    let pool = pool_records(&plain, &spec, &clock);
    let live0 = Live::at(spec.engine(), &clock, t0, Some(&sparse), None);
    let (mut rows, mut stands) = (Vec::new(), Standing::default());
    let _ = pool.write_held(&workers, &live0, &mut rows, &mut stands, &[1, 2]);
    let rep = held(&pool).expect("sparse converted");
    assert_eq!(
        rep.prefill_decay.len(),
        rep.rows.len(),
        "prefill_decay must be directly indexed by worker position"
    );
    let occupied: Vec<bool> = rep.prefill_decay.iter().map(Option::is_some).collect();
    assert_eq!(occupied, [false, true, false, true, true, false]);
    assert_eq!(&*rep.decaying, &[1, 3, 4]);

    url_reads.store(0, Ordering::Relaxed);
    RECORDS_WRITTEN.with(|w| w.set(0));
    let live1 = Live::at(spec.engine(), &clock, t1, Some(&sparse), None);
    let (held_rows, _) = pool.write_held(&workers, &live1, &mut rows, &mut stands, &[1, 2]);
    assert_eq!(url_reads.load(Ordering::Relaxed), 0);
    assert_eq!(RECORDS_WRITTEN.with(Cell::get), 2);
    assert_eq!(held_rows[1].load.expect("w1").running_prefill_tokens, 4_000);
    assert_eq!(held_rows[2].load.expect("w2").running_prefill_tokens, 7_000);
    assert_eq!(held_rows[3].load.expect("w3").running_prefill_tokens, 8_000);
    assert_eq!(held_rows[4].load.expect("w4").running_prefill_tokens, 9_000);

    let expected = [5_000, 4_000, 7_000, 4_000, 0, 3_000];
    for rest in [false, true] {
        url_reads.store(0, Ordering::Relaxed);
        let live_read = Live {
            rest,
            ..Live::at(spec.engine(), &clock, t1, Some(&sparse), None)
        };
        for (pos, &want) in expected.iter().enumerate() {
            let got = pool
                .read(&workers, &live_read, pos as u32)
                .expect("row")
                .load
                .expect("load")
                .running_prefill_tokens;
            assert_eq!(got, want, "Singly::write_as rest={rest} place {pos}");
        }
        assert_eq!(url_reads.load(Ordering::Relaxed), 0, "rest={rest}");
    }
}

#[cfg(feature = "in-process")]
#[test]
fn prepare_and_finish_kept_carry_decay_across_concurrent_convert_without_url_lookups() {
    use std::sync::atomic::AtomicUsize;

    use smg_worker::test_support::counting_url_reads;

    let spec = applied("least_load");
    let clock = DecisionClock::new();
    let plain = fleet(3);
    let url_reads = Arc::new(AtomicUsize::new(0));
    let workers: Vec<Arc<dyn Worker>> = plain
        .iter()
        .map(|w| counting_url_reads(Arc::clone(w), Arc::clone(&url_reads)))
        .collect();
    let t0 = Instant::now();
    let t1 = t0 + Duration::from_secs(1);
    let t2 = t0 + Duration::from_secs(2);
    let loads0 = decaying_snapshot(
        &plain,
        &[
            (10_000.0, Some(10_000.0)),
            (5_000.0, None),
            (6_000.0, Some(3_000.0)),
        ],
        t0,
    );
    let loads1 = decaying_snapshot(
        &plain,
        &[
            (9_000.0, Some(1_000.0)),
            (9_000.0, None),
            (9_000.0, Some(1_000.0)),
        ],
        t2,
    );

    {
        let pool = PoolRecords::new(&workers, &spec, &clock);
        let mut scratch = Vec::new();
        let live0 = Live::at(spec.engine(), &clock, t0, Some(&loads0), None);
        let _ = pool.write(&plain, &live0, &mut scratch);
        assert_eq!(pool.conversions(), 1);

        let mut kept = KeptRows::default();
        let live1 = Live::at(spec.engine(), &clock, t1, Some(&loads0), None);
        url_reads.store(0, Ordering::Relaxed);
        let prep = pool.prepare_kept((&workers, &live1), (&mut kept, false, true));
        assert!(matches!(prep, KeptPrep::Copied(true)));

        let live2 = Live::at(spec.engine(), &clock, t2, Some(&loads1), None);
        let _ = pool.write(&plain, &live2, &mut scratch);
        assert_eq!(pool.conversions(), 2);

        let (written, reported) = pool.finish_kept((&workers, &live1), &mut kept, prep);
        assert!(reported);
        assert_eq!(
            url_reads.load(Ordering::Relaxed),
            0,
            "finish_kept must rebase from carried Reported without URL lookups"
        );
        assert_eq!(written[0].load.expect("w0").running_prefill_tokens, 0);
        assert_eq!(written[1].load.expect("w1").running_prefill_tokens, 5_000);
        assert_eq!(written[2].load.expect("w2").running_prefill_tokens, 3_000);
    }

    {
        let pool = PoolRecords::new(&workers, &spec, &clock);
        let mut kept = KeptRows::default();
        let live0 = Live {
            rest: true,
            ..Live::at(spec.engine(), &clock, t0, Some(&loads0), None)
        };
        let prep0 = pool.prepare_kept((&workers, &live0), (&mut kept, false, true));
        let (w0, _) = pool.finish_kept((&workers, &live0), &mut kept, prep0);
        assert_eq!(w0[0].load.expect("w0").running_prefill_tokens, 10_000);
        assert_eq!(pool.conversions(), 1);

        let live1 = Live {
            rest: true,
            ..Live::at(spec.engine(), &clock, t1, Some(&loads0), None)
        };
        url_reads.store(0, Ordering::Relaxed);
        let prep1 = pool.prepare_kept((&workers, &live1), (&mut kept, false, true));
        assert!(matches!(prep1, KeptPrep::Standing(true)));

        let mut scratch = Vec::new();
        let live2 = Live::at(spec.engine(), &clock, t2, Some(&loads1), None);
        let _ = pool.write(&plain, &live2, &mut scratch);
        assert_eq!(pool.conversions(), 2);

        RECORDS_WRITTEN.with(|w| w.set(0));
        let (written, reported) = pool.finish_kept((&workers, &live1), &mut kept, prep1);
        assert!(reported);
        assert_eq!(
            url_reads.load(Ordering::Relaxed),
            0,
            "standing finish_kept must rebase from carried Reported without URL lookups"
        );
        assert_eq!(RECORDS_WRITTEN.with(Cell::get), 0);
        assert_eq!(written[0].load.expect("w0").running_prefill_tokens, 0);
        assert_eq!(written[1].load.expect("w1").running_prefill_tokens, 5_000);
        assert_eq!(written[2].load.expect("w2").running_prefill_tokens, 3_000);
    }
}

#[test]
fn reported_rebase_visits_only_decaying_positions_on_bulk_refresh() {
    let spec = applied("least_load");
    let clock = DecisionClock::new();
    let workers = fleet(64);
    let t0 = Instant::now();
    let t1 = t0 + Duration::from_secs(1);

    let flat = decaying_snapshot(&workers, &vec![(3_000.0, None); 64], t0);
    let flat_pool = PoolRecords::new(&workers, &spec, &clock);
    let mut rows = Vec::new();
    let live_flat0 = Live::at(spec.engine(), &clock, t0, Some(&flat), None);
    let _ = flat_pool.write(&workers, &live_flat0, &mut rows);
    let live_flat1 = Live::at(spec.engine(), &clock, t1, Some(&flat), None);
    REBASE_VISITS.with(|v| v.set(0));
    let _ = flat_pool.write(&workers, &live_flat1, &mut rows);
    assert_eq!(REBASE_VISITS.with(Cell::get), 0, "no decaying workers");
    #[cfg(feature = "in-process")]
    {
        let mut kept = KeptRows::default();
        let rest0 = Live {
            rest: true,
            ..Live::at(spec.engine(), &clock, t0, Some(&flat), None)
        };
        let p0 = flat_pool.prepare_kept((&workers, &rest0), (&mut kept, false, true));
        let _ = flat_pool.finish_kept((&workers, &rest0), &mut kept, p0);
        let rest1 = Live {
            rest: true,
            ..Live::at(spec.engine(), &clock, t1, Some(&flat), None)
        };
        let p1 = flat_pool.prepare_kept((&workers, &rest1), (&mut kept, false, true));
        assert!(matches!(p1, KeptPrep::Standing(true)));
        REBASE_VISITS.with(|v| v.set(0));
        RECORDS_WRITTEN.with(|w| w.set(0));
        let _ = flat_pool.finish_kept((&workers, &rest1), &mut kept, p1);
        assert_eq!(RECORDS_WRITTEN.with(Cell::get), 0);
        assert_eq!(REBASE_VISITS.with(Cell::get), 0);
    }

    type DecaySpec = (usize, f64, f64, u32);
    let cases: [&[DecaySpec]; 2] = [
        &[(42, 10_000.0, 6_000.0, 4_000)],
        &[
            (5, 10_000.0, 2_000.0, 8_000),
            (31, 8_000.0, 8_000.0, 0),
            (60, 9_000.0, 4_000.0, 5_000),
        ],
    ];
    for decaying in cases {
        let want_visits = decaying.len() as u32;
        let mut specs = vec![(3_000.0, None); 64];
        for &(at, tok, rate, _) in decaying {
            specs[at] = (tok, Some(rate));
        }
        let snap = decaying_snapshot(&workers, &specs, t0);
        let pool = PoolRecords::new(&workers, &spec, &clock);
        let live0 = Live::at(spec.engine(), &clock, t0, Some(&snap), None);
        let _ = pool.write(&workers, &live0, &mut rows);
        assert_eq!(pool.conversions(), 1);

        let live1 = Live::at(spec.engine(), &clock, t1, Some(&snap), None);
        REBASE_VISITS.with(|v| v.set(0));
        let (written, _) = pool.write(&workers, &live1, &mut rows);
        assert_eq!(
            REBASE_VISITS.with(Cell::get),
            want_visits,
            "bulk write rebase must visit only the {want_visits} decaying worker(s)"
        );
        assert_eq!(written[0].load.expect("w0").running_prefill_tokens, 3_000);
        assert_eq!(written[63].load.expect("w63").running_prefill_tokens, 3_000);
        for &(at, _, _, want) in decaying {
            assert_eq!(written[at].load.expect("row").running_prefill_tokens, want);
        }

        #[cfg(feature = "in-process")]
        {
            let mut kept = KeptRows::default();
            let rest0 = Live {
                rest: true,
                ..Live::at(spec.engine(), &clock, t0, Some(&snap), None)
            };
            let p0 = pool.prepare_kept((&workers, &rest0), (&mut kept, false, true));
            let _ = pool.finish_kept((&workers, &rest0), &mut kept, p0);
            let rest1 = Live {
                rest: true,
                ..Live::at(spec.engine(), &clock, t1, Some(&snap), None)
            };
            let p1 = pool.prepare_kept((&workers, &rest1), (&mut kept, false, true));
            assert!(matches!(p1, KeptPrep::Standing(true)));
            REBASE_VISITS.with(|v| v.set(0));
            RECORDS_WRITTEN.with(|w| w.set(0));
            let (stood, reported) = pool.finish_kept((&workers, &rest1), &mut kept, p1);
            assert!(reported);
            assert_eq!(RECORDS_WRITTEN.with(Cell::get), 0);
            assert_eq!(
                REBASE_VISITS.with(Cell::get),
                want_visits,
                "standing finish_kept rebase must visit only the {want_visits} decaying worker(s)"
            );
            assert_eq!(stood[0].load.expect("w0").running_prefill_tokens, 3_000);
            assert_eq!(stood[63].load.expect("w63").running_prefill_tokens, 3_000);
            for &(at, _, _, want) in decaying {
                assert_eq!(stood[at].load.expect("row").running_prefill_tokens, want);
            }
        }
    }
}

#[test]
fn snapshot_miss_reads_precomputed_64_rank_staggered_prefill_decay() {
    use smg_worker::worker::{LoadReportSource, SchedulerLoadSnapshot, WorkerLoadResponse};

    let spec = applied("least_load");
    let clock = DecisionClock::new();
    let workers = fleet(2);
    let t0 = Instant::now();

    let staggered = WorkerLoadResponse {
        dp_rank_count: 64,
        source: LoadReportSource::Events,
        sampled_at: Some(t0),
        loads: (0..64i32)
            .map(|i| {
                let since = t0 + Duration::from_millis((i as u64) * 17);
                let rate = 1_000.0 + f64::from((i * 197) % 1_700);
                let drain_ms = 300 + ((i as u64 * 113) % 6_000);
                SchedulerLoadSnapshot {
                    dp_rank: i,
                    num_running_reqs: 1,
                    sampled_at: Some(since),
                    estimated_running_prefill_tokens: Some(rate * (drain_ms as f64 / 1_000.0)),
                    estimated_prefill_token_rate: Some(rate),
                    ..Default::default()
                }
            })
            .collect(),
        ..Default::default()
    };
    let naive = |now: Instant| -> u32 {
        let sum: f64 = staggered
            .loads
            .iter()
            .map(|r| {
                let w = r.estimated_running_prefill_tokens.unwrap_or(0.0);
                let rate = r.estimated_prefill_token_rate.unwrap_or(0.0);
                let dt = now
                    .saturating_duration_since(r.sampled_at.unwrap_or(t0))
                    .as_secs_f64();
                (w - rate * dt).max(0.0)
            })
            .sum();
        sum.round().clamp(0.0, f64::from(u32::MAX)) as u32
    };
    let other = |tokens: f64| WorkerLoadResponse {
        dp_rank_count: 1,
        source: LoadReportSource::Events,
        sampled_at: Some(t0),
        loads: vec![SchedulerLoadSnapshot {
            dp_rank: 0,
            num_running_reqs: 1,
            sampled_at: Some(t0),
            estimated_running_prefill_tokens: Some(tokens),
            ..Default::default()
        }],
        ..Default::default()
    };

    let snap1 = LoadSnapshot::from_loads_for_test(vec![
        (workers[0].url().to_owned(), staggered.clone()),
        (workers[1].url().to_owned(), other(1_000.0)),
    ]);
    let snap2 = LoadSnapshot::from_loads_for_test(vec![
        (workers[0].url().to_owned(), staggered.clone()),
        (workers[1].url().to_owned(), other(2_000.0)),
    ]);

    let pool = PoolRecords::new(&workers, &spec, &clock);
    let mut rows = Vec::new();
    let t1 = t0 + Duration::from_millis(500);
    let live1 = Live::at(spec.engine(), &clock, t1, Some(&snap1), None);
    let (r1, _) = pool.write(&workers, &live1, &mut rows);
    assert_eq!(pool.conversions(), 1);
    assert_eq!(r1[0].load.expect("w0").running_prefill_tokens, naive(t1));

    let t2 = t0 + Duration::from_millis(1_800);
    let live2 = Live::at(spec.engine(), &clock, t2, Some(&snap1), None);
    let (r2, _) = pool.write(&workers, &live2, &mut rows);
    assert_eq!(pool.conversions(), 1);
    assert_eq!(r2[0].load.expect("w0").running_prefill_tokens, naive(t2));

    // Snapshot miss: worker 1 changed, worker 0 unchanged -> report_into reads precomputed curve.
    let t3 = t0 + Duration::from_millis(3_200);
    let live3 = Live::at(spec.engine(), &clock, t3, Some(&snap2), None);
    let (r3, _) = pool.write(&workers, &live3, &mut rows);
    assert_eq!(pool.conversions(), 2);
    assert_eq!(r3[0].load.expect("w0").running_prefill_tokens, naive(t3));
    assert_eq!(r3[1].load.expect("w1").running_prefill_tokens, 2_000);

    let t4 = t0 + Duration::from_secs(15);
    let live4 = Live::at(spec.engine(), &clock, t4, Some(&snap2), None);
    let (r4, _) = pool.write(&workers, &live4, &mut rows);
    assert_eq!(r4[0].load.expect("w0").running_prefill_tokens, 0);
}
