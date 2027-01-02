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

    let again = pool.convert(&workers, &older, &waiting, &read_first);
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
        .convert(&workers, &older, &equal, &read_first)
        .is_none());
    assert_eq!(pool.conversions(), 2);
    let later = Live::at(spec.engine(), &clock, at(5), Some(&older), None);
    let replaced = pool
        .convert(&workers, &older, &later, &read_first)
        .expect("a decision that began later converts");
    assert!(replaced.is_of(&older));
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
    let pub_claim = pool.publishing.try_lock().expect("publishing is free");
    use std::{sync::mpsc, thread};
    let (tx, rx) = mpsc::channel();
    let result = thread::scope(|s| {
        s.spawn(|| {
            let mut other_rows = Vec::new();
            let live = Live::at(spec.engine(), &clock, Instant::now(), Some(&loads), None);
            let (written, facts) = pool.write(&workers, &live, &mut other_rows);
            let _ = tx.send((
                written[1].load.expect("a report").waiting_uncached_tokens,
                facts.reported,
            ));
        });
        let got = rx.recv_timeout(Duration::from_secs(2));
        if got.is_err() {
            drop(pub_claim);
            panic!("decision blocked waiting on publishing lock");
        }
        let val = got.expect("received");
        assert!(held(&pool).is_none() && pool.conversions() == 0);
        assert!(pool.converting.try_lock().is_some(), "given back");
        drop(pub_claim);
        val
    });
    assert_eq!(result, (200, true));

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

/// Draws read only the two workers they pick and never convert the whole list.
#[test]
fn draws_never_convert_a_lists_reports_even_past_its_length() {
    let (spec, clock) = (applied("power_of_two"), DecisionClock::new());
    let workers = fleet(64);
    let pool = PoolRecords::new(&workers, &spec, &clock);
    let queued: Vec<i32> = (0..64).map(|at| at * 10).collect();
    for snapshot in 1..=2 {
        let (loads, _) = reports(&queued, Duration::from_millis(5));
        for seed in 1..=200 {
            let decision = drawn(&spec, &clock, &pool, &workers, &loads, seed);
            assert_eq!(decision.pick().expect("a pick").targets.len(), 2);
            assert_eq!(pool.conversions(), 0, "snapshot {snapshot} decision {seed}");
        }
        assert!(held(&pool).is_none());
    }
}

#[test]
fn a_later_snapshot_reads_its_own_loads_after_dropping_the_first() {
    let (spec, clock) = (applied("power_of_two"), DecisionClock::new());
    let workers = fleet(64);
    let pool = PoolRecords::new(&workers, &spec, &clock);
    let queued: Vec<i32> = (0..64).map(|at| if at == 0 { 90_000 } else { 0 }).collect();
    let (first, _) = reports(&queued, Duration::from_millis(5));
    for seed in 1..=40 {
        let _ = drawn(&spec, &clock, &pool, &workers, &first, seed);
    }
    drop(first);
    for later in 0..64_usize {
        let heavy = (later + 1) % 64;
        let next_queued: Vec<i32> = (0..64)
            .map(|at| if at == heavy { 90_000 } else { 0 })
            .collect();
        let (loads, _) = reports(&next_queued, Duration::from_millis(5));
        for seed in [100 + later as u64, 200 + later as u64] {
            let decision = drawn(&spec, &clock, &pool, &workers, &loads, seed);
            let first_target = picked(&decision).0 as usize;
            assert_ne!(first_target, heavy, "snapshot {later}");
            assert_eq!(pool.conversions(), 0, "snapshot {later}");
        }
    }
}

#[test]
fn a_draw_succeeds_without_converting_while_the_conversion_claim_is_held() {
    let (spec, clock) = (applied("power_of_two"), DecisionClock::new());
    let workers = fleet(64);
    let pool = PoolRecords::new(&workers, &spec, &clock);
    let queued: Vec<i32> = (0..64).map(|at| at * 10).collect();
    let (loads, _) = reports(&queued, Duration::from_millis(5));
    let claim = pool.converting.try_lock().expect("the claim is free");
    for seed in 1..=80 {
        let decision = drawn(&spec, &clock, &pool, &workers, &loads, seed);
        assert_eq!(decision.pick().expect("a pick").targets.len(), 2);
    }
    drop(claim);
    assert_eq!(pool.conversions(), 0);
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

#[test]
fn preconverted_rows_match_stale_unreported_and_partial_workers_identically() {
    let spec = applied("least_load");
    let clock = DecisionClock::new();
    let base_url = url(2);
    let workers: Vec<Arc<dyn Worker>> = vec![
        ready_worker(&url(0), MODEL),
        ready_worker(&url(1), MODEL),
        Arc::new(
            <BasicWorkerBuilder>::new(base_url.clone())
                .dp_config(0, 2)
                .health_config(no_health_check())
                .build(),
        ),
        Arc::new(
            <BasicWorkerBuilder>::new(base_url)
                .dp_config(1, 2)
                .health_config(no_health_check())
                .build(),
        ),
    ];
    let now = Instant::now();
    let stale_at = now.checked_sub(Duration::from_secs(300)).unwrap_or(now);
    let future_at = now + Duration::from_secs(10);

    let mut stale = one_rank_load(120, 0.2, 1_000.0);
    stale.sampled_at = Some(stale_at);
    let mut future = one_rank_load(340, 0.3, 1_000.0);
    future.sampled_at = Some(future_at);
    let multi = ranked_load(now, &[(2, Some(stale_at)), (5, Some(now))]);

    let cases = [
        ("empty", LoadSnapshot::from_loads_for_test(vec![])),
        (
            "partial_stale_future_ranked",
            LoadSnapshot::from_loads_for_test(vec![
                (url(0), stale),
                (url(1), future),
                (workers[2].url().to_owned(), multi),
            ]),
        ),
    ];
    for (label, loads) in &cases {
        for (clk_label, clk) in [
            ("packed", &clock),
            (
                "unpacked",
                &DecisionClock {
                    origin_packed: i64::MIN,
                    ..DecisionClock::new()
                },
            ),
        ] {
            let pre = PoolRecords::new(&workers, &spec, clk);
            let ref_pool = PoolRecords::new(&workers, &spec, clk);
            pre.preconvert((&workers, loads), (clk, clk.micros(now)));

            for offset in [0u64, 500] {
                let at = now + Duration::from_millis(offset);
                let live = Live::at(spec.engine(), clk, at, Some(loads), None);
                let _ = take_on_path_conversions();
                let mut pre_rows = Vec::new();
                let (pre_w, pre_f) = pre.write(&workers, &live, &mut pre_rows);
                assert_eq!(
                    take_on_path_conversions(),
                    (0, 0),
                    "{label}/{clk_label} +{offset}ms must pay zero on-path conversions"
                );
                let mut ref_rows = Vec::new();
                let (ref_w, ref_f) = ref_pool.write(&workers, &live, &mut ref_rows);
                assert_eq!(pre_f.reported, ref_f.reported, "{label}/{clk_label}");
                assert_eq!(
                    pre_w.iter().map(text).collect::<Vec<_>>(),
                    ref_w.iter().map(text).collect::<Vec<_>>(),
                    "{label}/{clk_label} +{offset}ms"
                );
            }
        }
    }

    // Live health/load changes after preconvert remain immediately visible.
    let pre = PoolRecords::new(&workers, &spec, &clock);
    pre.preconvert((&workers, &cases[1].1), (&clock, clock.micros(now)));
    workers[0].set_status(WorkerStatus::NotReady);
    workers[1].increment_load();
    let _ = take_on_path_conversions();
    let live = Live::at(spec.engine(), &clock, now, Some(&cases[1].1), None);
    let mut rows = Vec::new();
    let (written, _) = pre.write(&workers, &live, &mut rows);
    assert!(!written[0].health.healthy && written[1].in_flight == 1);
    assert_eq!(take_on_path_conversions(), (0, 0));
}

#[tokio::test]
async fn rapid_same_instant_snapshots_and_older_cursor_ordering() {
    use smg_worker::{
        common_proto::EngineLoad,
        test_support::{LoadReaders, WorkerMonitor, WorkerRegistry},
    };

    let spec = applied("least_load");
    let clock = DecisionClock::new();
    let workers = fleet(2);
    let pool = PoolRecords::new(&workers, &spec, &clock);
    let registry = Arc::new(WorkerRegistry::new());
    for w in &workers {
        registry.register(Arc::clone(w)).expect("register");
    }
    let monitor = Arc::new(WorkerMonitor::new(
        registry,
        Arc::new(LoadReaders::Aware),
        1,
        false,
        false,
    ));

    let t0 = Instant::now();
    let push = |q0, q1| {
        monitor.apply_pushed_load(
            &workers[0],
            0,
            &EngineLoad {
                waiting_requests: q0,
                ..EngineLoad::default()
            },
            t0,
        );
        monitor.apply_pushed_load(
            &workers[1],
            0,
            &EngineLoad {
                waiting_requests: q1,
                ..EngineLoad::default()
            },
            t0,
        );
        monitor.flush_pushed_for_test();
        monitor.load_snapshot()
    };
    let snap1 = push(1, 2);
    let snap2 = push(9, 8);
    monitor.stop().await;
    assert!(snap2.cursor().is_after(snap1.cursor()));

    let t0_us = clock.micros(t0);
    pool.preconvert((&workers, &snap1), (&clock, t0_us));
    pool.preconvert((&workers, &snap2), (&clock, t0_us));
    assert_eq!(pool.conversions(), 2);
    assert!(held(&pool).is_some_and(|r| r.is_of(&snap2)));

    // Older cursor at a higher wall-clock instant must never overwrite newer cursor.
    let later = t0 + Duration::from_secs(5);
    pool.preconvert((&workers, &snap1), (&clock, clock.micros(later)));
    assert_eq!(pool.conversions(), 2);
    assert!(held(&pool).is_some_and(|r| r.is_of(&snap2)));

    let _ = take_on_path_conversions();
    let live_old = Live::at(spec.engine(), &clock, later, Some(&snap1), None);
    let mut rows = Vec::new();
    let (w, _) = pool.write(&workers, &live_old, &mut rows);
    assert_eq!(w[0].load.expect("snap1").queued, 1);
    assert_eq!(take_on_path_conversions().0, 0);
    assert!(held(&pool).is_some_and(|r| r.is_of(&snap2)));

    // Stream-0 snapshots published sequentially at the same instant still advance via preconvert.
    let (s0_a, _) = reports(&[11, 22], Duration::from_millis(5));
    let (s0_b, _) = reports(&[33, 44], Duration::from_millis(5));
    let p0 = PoolRecords::new(&workers, &spec, &clock);
    p0.preconvert((&workers, &s0_a), (&clock, t0_us));
    p0.preconvert((&workers, &s0_b), (&clock, t0_us));
    assert_eq!(p0.conversions(), 2);
    assert!(held(&p0).is_some_and(|r| r.is_of(&s0_b)));
}

#[test]
fn preconverted_rows_preserve_running_windows_and_signal_cells_without_on_path_work() {
    let text = r#"{
        "apiVersion": "smg.policy/v1",
        "signals": {
            "kv_tokens_capacity": {"unit": "tokens"},
            "kv_tokens_used": {"unit": "tokens"}
        },
        "profiles": {
            "p": {
                "filter": [
                    "healthy",
                    {"has-capacity": {"limits": [{"limit": "load.max_running", "metrics": [{"name": "candidate.in_flight"}]}]}},
                    {"has-room": {"used": {"signal.kv_tokens_used": 1}, "capacity_per_worker": "signal.kv_tokens_capacity"}}
                ],
                "score": ["least-load"],
                "pick": "best"
            }
        }
    }"#;
    let spec = applied_of(serde_json::from_str(text).expect("valid spec"));
    let clock = DecisionClock::new();
    let workers = fleet(2);
    let pre = PoolRecords::new(&workers, &spec, &clock);
    let ref_pool = PoolRecords::new(&workers, &spec, &clock);

    let now = Instant::now();
    let loads = LoadSnapshot::from_loads_for_test(
        [16i32, 32]
            .into_iter()
            .enumerate()
            .map(|(i, max_running)| {
                let mut r = one_rank_load(50 * (i as i32 + 1), 0.1, 1_000.0);
                r.sampled_at = Some(now);
                r.loads[0].max_running_requests = max_running;
                r.loads[0].num_used_tokens = 250;
                r.loads[0].max_total_num_tokens = 1_000;
                (url(i), r)
            })
            .collect(),
    );
    pre.preconvert((&workers, &loads), (&clock, clock.micros(now)));

    let live = Live::at(spec.engine(), &clock, now, Some(&loads), None);
    let _ = take_on_path_conversions();
    let mut pre_rows = Vec::new();
    let (pre_w, _) = pre.write(&workers, &live, &mut pre_rows);
    let pre_cells = pre.cells(&workers, &live).expect("signal cells");
    assert_eq!(take_on_path_conversions(), (0, 0));

    let mut ref_rows = Vec::new();
    let (ref_w, _) = ref_pool.write(&workers, &live, &mut ref_rows);
    assert_eq!(
        pre_w.iter().map(|r| r.running_window).collect::<Vec<_>>(),
        [16, 32]
    );
    assert_eq!(
        pre_w.iter().map(super::text).collect::<Vec<_>>(),
        ref_w.iter().map(super::text).collect::<Vec<_>>()
    );
    let row0 = pre_cells.cells().expect("cells").row(0).expect("row 0");
    assert_eq!((row0[0].value, row0[1].value), (1_000.0, 250.0));
}

#[test]
fn preconvert_replaces_reported_without_retaining_previous_snapshot_table() {
    let spec = by_signals(true);
    let clock = DecisionClock::new();
    let workers = fleet(3);
    let pool = PoolRecords::new(&workers, &spec, &clock);
    let t0 = Instant::now();
    let (snap1, _) = counts(&[100, 200, 300]);
    let (snap2, _) = counts(&[700, 800, 900]);

    pool.preconvert((&workers, &snap1), (&clock, clock.micros(t0)));
    assert_eq!(Arc::weak_count(&snap1), 1);
    pool.preconvert(
        (&workers, &snap2),
        (&clock, clock.micros(t0 + Duration::from_millis(5))),
    );
    assert_eq!(pool.conversions(), 2);
    assert!(held(&pool).is_some_and(|r| r.is_of(&snap2)));
    assert_eq!(
        Arc::weak_count(&snap1),
        0,
        "replacing reported must drop the previous snapshot's converted table immediately"
    );

    let _ = take_on_path_conversions();
    let live2 = Live::at(
        spec.engine(),
        &clock,
        t0 + Duration::from_millis(6),
        Some(&snap2),
        None,
    );
    let cells2 = pool.cells(&workers, &live2).expect("snap2 signal cells");
    assert_eq!(
        counted(cells2.cells().expect("cells")),
        [700.0, 800.0, 900.0].map(|used| Some((1_000.0, used)))
    );
    assert_eq!(take_on_path_conversions(), (0, 0));

    let live1 = Live::at(
        spec.engine(),
        &clock,
        t0 + Duration::from_millis(2),
        Some(&snap1),
        None,
    );
    let mut rows = Vec::new();
    let (written1, facts1) = pool.write(&workers, &live1, &mut rows);
    assert!(facts1.reported && written1.len() == 3);
    assert_eq!(take_on_path_conversions().0, 0);
    assert_eq!(pool.conversions(), 2);
    assert!(held(&pool).is_some_and(|r| r.is_of(&snap2)));
}
