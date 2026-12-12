//! The conversion of a list's reports under a snapshot: the decision that
//! converts, what a decision beside it reads, and the look-ups draws pay.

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

    // A decision that holds no snapshot converts nothing.
    let live = Live::at(spec.engine(), &clock, at(0), None, None);
    let _ = pool.write(&workers, &live, &mut rows);
    assert!(held(&pool).is_none() && pool.conversions() == 0);

    // The first decision under a snapshot converts the list's reports, and
    // the list holds them under the snapshot's name.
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

    // The decisions behind it under the same snapshot read those rows: no
    // report is converted again, and the rows are the same value.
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

    // The next snapshot replaces the rows whole: one conversion more.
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

    // The rows name their snapshot and do not hold it: the first snapshot
    // is gone with its last holder.
    let name = Arc::downgrade(&first);
    drop(first);
    assert!(name.upgrade().is_none());
    drop(second);
    assert_eq!(replaced.snapshot.strong_count(), 0);
}

/// A document that declares the two token counts a report offers by name,
/// and reads no load report. Where `read`, a stage of its one profile reads
/// both counts. Where not, no stage reads either.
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

/// A snapshot in which each worker of `used`, by position, uses that many
/// of a thousand tokens, sampled now.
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

/// Each row's capacity and what is used of it, as `cells` hold them for
/// three rows under [`by_signals`]: the capacity's column stands first.
fn counted(cells: &SignalCells) -> Vec<Option<(f64, f64)>> {
    (0..3)
        .map(|row| {
            let row = cells.row(row).expect("a row of cells");
            (!row[0].is_none()).then(|| (row[0].value, row[1].value))
        })
        .collect()
}

/// A conversion of a list's reports makes the list's signal cells under a
/// document a stage of which reads a named signal: a cell a worker a
/// signal, each value at its worker's place under its column, dated on the
/// decision's clock. A decision is lent those cells under their snapshot.
/// One that holds another snapshot and is not the one to convert is lent
/// its own snapshot's, in the thread's buffer, which takes them back. One
/// that holds no snapshot is lent none. Under a document that declares the
/// signals and reads neither, a conversion makes no cell.
#[test]
fn a_conversion_makes_the_lists_signal_cells_under_a_document_that_reads_one() {
    let spec = by_signals(true);
    let clock = DecisionClock::new();
    let workers = fleet(3);
    let pool = PoolRecords::new(&workers, &spec, &clock);
    let begun = Instant::now();
    let at = |millis: u64| begun + Duration::from_millis(millis);

    // A decision that writes every record converts: the third worker has
    // no report, and its cells hold no value.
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

    // A decision that began earlier and holds another snapshot leaves the
    // list's rows in place, and reads its own snapshot's values. They
    // stand in the thread's buffer, which has its room back afterwards.
    let (second, _) = counts(&[700, 800, 900]);
    let earlier = Live::at(spec.engine(), &clock, at(1), Some(&second), None);
    let lent = pool.cells(&workers, &earlier).expect("held cells");
    let all = [700.0, 800.0, 900.0].map(|used| Some((1_000.0, used)));
    assert_eq!(counted(lent.cells().expect("cells")), all);
    assert!(held(&pool).is_some_and(|rows| rows.is_of(&first)));
    assert_eq!(CELLS.with(Cell::take).cells_mut().capacity(), 0);
    drop(lent);
    assert!(CELLS.with(Cell::take).cells_mut().capacity() >= 6);
    // A later one that holds it converts, and is lent what it converted.
    let later = Live::at(spec.engine(), &clock, at(9), Some(&second), None);
    let lent = pool.cells(&workers, &later).expect("held cells");
    assert_eq!(counted(lent.cells().expect("cells")), all);
    assert!(held(&pool).is_some_and(|rows| rows.is_of(&second)));
    assert_eq!(pool.conversions(), 2);
    // Under no snapshot a decision is lent no cells.
    let bare = Live::at(spec.engine(), &clock, at(10), None, None);
    assert!(pool.cells(&workers, &bare).is_none());

    // A document that declares the two signals and reads neither: the
    // conversion makes no cell.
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

    // The list holds the new snapshot's rows, converted by a decision that
    // began at the tenth millisecond.
    let live = Live::at(spec.engine(), &clock, at(10), Some(&new), None);
    let _ = pool.write(&workers, &live, &mut rows);
    let converted = held(&pool).expect("the rows of the new snapshot");
    assert!(converted.is_of(&new));

    // A decision that began before it still holds the old snapshot. It
    // reads the old snapshot's reports, every one, never the list's rows,
    // and it leaves the rows in place: its snapshot is no newer.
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
    // One record read alone under the old snapshot is the old report too.
    let alone = pool.read(&workers, &live, 1).expect("a worker");
    assert_eq!(text(&alone), text(&written[1]));

    // The decision under the new snapshot still reads the new rows.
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

    // The list holds the first snapshot's rows.
    let live = Live::at(spec.engine(), &clock, at(1), Some(&first), None);
    let _ = pool.write(&workers, &live, &mut rows);
    assert_eq!(pool.conversions(), 1);

    // A decision under the older of the two snapshots that follow began
    // after those rows were converted, so it may convert. It has read the
    // slot and has not taken the list's claim yet.
    let waiting = Live::at(spec.engine(), &clock, at(2), Some(&older), None);
    let read_first = pool.reported.load();

    // Meanwhile a decision that began later converts the newer snapshot.
    let live = Live::at(spec.engine(), &clock, at(3), Some(&newer), None);
    let _ = pool.write(&workers, &live, &mut rows);
    let converted = held(&pool).expect("the rows of the newer snapshot");
    assert!(converted.is_of(&newer));
    assert_eq!(pool.conversions(), 2);

    // The decision that waited goes on with what it read and pays the
    // list's length, as one that writes every record does. Under the claim it
    // finds the rows of a decision that began later: it converts nothing and
    // leaves them in place.
    let again = pool.convert(&workers, &older, &waiting, &read_first, 2);
    assert_eq!(pool.conversions(), 2, "its snapshot is no newer");
    assert!(again.is_none());
    assert!(Arc::ptr_eq(
        &converted,
        &held(&pool).expect("the same rows")
    ));

    // It writes its records from its own snapshot all the same.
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

    // So the next decision under the newer snapshot converts nothing.
    let live = Live::at(spec.engine(), &clock, at(4), Some(&newer), None);
    let (written, _) = pool.write(&workers, &live, &mut rows);
    assert_eq!(
        written[0].load.expect("a report").waiting_uncached_tokens,
        900
    );
    assert_eq!(pool.conversions(), 2);

    // The rule is of the two instants alone. With the same read, a decision
    // that began at the instant of the rows' conversion converts nothing,
    // and one that began later converts its own snapshot.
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

    // The list holds the first snapshot's rows. A decision under the older
    // snapshot has read the slot and waits ahead of the list's claim, and a
    // decision that began later converts the newer snapshot.
    let live = Live::at(spec.engine(), &clock, at(1), Some(&first), None);
    let _ = pool.write(&workers, &live, &mut rows);
    let waiting = Live::at(spec.engine(), &clock, at(2), Some(&older), None);
    let read_first = pool.reported.load();
    let live = Live::at(spec.engine(), &clock, at(3), Some(&newer), None);
    let _ = pool.write(&workers, &live, &mut rows);
    assert_eq!(pool.conversions(), 2);

    // A draw under a fourth snapshot pays one of the list's two look-ups.
    let drawn = Live::at(spec.engine(), &clock, at(4), Some(&fresh), None);
    assert!(pool
        .convert(&workers, &fresh, &drawn, &pool.reported.load(), 1)
        .is_none());

    // The decision that waited pays one under its older snapshot. Under the
    // claim it finds the rows of a decision that began later, so the list's
    // count of look-ups stays that of the fourth snapshot.
    assert!(pool
        .convert(&workers, &older, &waiting, &read_first, 1)
        .is_none());
    assert_eq!(pool.conversions(), 2);

    // So a second draw under the fourth snapshot pays the last of the
    // list's length and converts.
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

    // Another decision holds the list's claim: it is converting.
    let claim = pool.converting.try_lock().expect("the claim is free");
    assert!(
        pool.converting.try_lock().is_none(),
        "one decision holds it"
    );
    let live = Live::at(spec.engine(), &clock, Instant::now(), Some(&loads), None);
    let (written, facts) = pool.write(&workers, &live, &mut rows);
    // This one wrote its own records from its own snapshot, and left
    // nothing behind.
    assert_eq!(
        written[1].load.expect("a report").waiting_uncached_tokens,
        200
    );
    assert!(facts.reported);
    assert!(held(&pool).is_none() && pool.conversions() == 0);

    // The claim is given back at its drop, and the next decision converts.
    drop(claim);
    let live = Live::at(spec.engine(), &clock, Instant::now(), Some(&loads), None);
    let _ = pool.write(&workers, &live, &mut rows);
    assert!(held(&pool).is_some_and(|converted| converted.is_of(&loads)));
    assert_eq!(pool.conversions(), 1);
    assert!(pool.converting.try_lock().is_some(), "given back");
}

/// One draw of `spec`'s engine over `pool` under `loads`, by `seed`.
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

/// Draws convert a list's reports once they looked up as many as it holds: a
/// pick of two looks up two a decision, so the 32nd pays the last of the 64 and
/// converts. Later draws copy the list's rows, and a new snapshot counts again.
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

/// A snapshot published after one that is gone starts the list's count again,
/// wherever it stands in memory: the list names the snapshot it counted under,
/// so 62 look-ups under one and four under each of 64 later convert nothing.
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

/// A draw that finds the list's claim taken counts nothing and waits for
/// nothing: the count starts with the first draw that takes the claim.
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

/// Multi-rank pushed reports date `load_sampled_at_micros` by their oldest
/// rank's sample, and `TokenSpeed` decode workers opt out of active-KV
/// counting even when a rank carries a retained `active_token_usage`.
#[test]
fn tokenspeed_opt_out_and_report_age_match_classic() {
    use smg_worker::{
        identity::{basic::RuntimeType, builder::BasicWorkerBuilder},
        worker::{SchedulerLoadSnapshot, WorkerLoadResponse, WorkerType},
    };

    let clock = DecisionClock::new();
    let t_old = Instant::now();
    let t_new = t_old + Duration::from_millis(50);

    let rank0 = SchedulerLoadSnapshot {
        dp_rank: 0,
        num_running_reqs: 1,
        num_used_tokens: 45_000,
        max_total_num_tokens: 200_000,
        token_usage: 45_000.0 / 200_000.0,
        sampled_at: Some(t_old),
        ..Default::default()
    };
    let rank1 = SchedulerLoadSnapshot {
        dp_rank: 1,
        num_running_reqs: 0,
        num_used_tokens: 0,
        max_total_num_tokens: 200_000,
        token_usage: 0.0,
        sampled_at: Some(t_new),
        ..Default::default()
    };
    let mut multi = WorkerLoadResponse {
        dp_rank_count: 2,
        loads: vec![rank0, rank1],
        ..Default::default()
    };
    multi.sampled_at = Some(t_new);

    let sglang_worker = <BasicWorkerBuilder>::new("http://decode-sglang:8000")
        .worker_type(WorkerType::Decode)
        .build();
    let (row, sampled_micros) = stated_report(
        &multi,
        t_new,
        Role::Decode,
        load_row_options(sglang_worker.metadata()),
        &clock,
    );
    assert_eq!(sampled_micros, clock.micros(t_old));
    assert!(row.active_kv_tokens_counted);
    assert_eq!(row.active_kv_tokens, 45_000);

    let mut ts_report = one_rank_load(0, 0.1, 0.0);
    ts_report.loads[0].num_running_reqs = 0;
    ts_report.loads[0].max_total_num_tokens = 200_000;
    ts_report.loads[0].active_token_usage = Some(0.1);
    let ts_worker = <BasicWorkerBuilder>::new("http://decode-ts:8000")
        .worker_type(WorkerType::Decode)
        .runtime_type(RuntimeType::TokenSpeed)
        .build();
    let (ts_row, _) = stated_report(
        &ts_report,
        t_new,
        Role::Decode,
        load_row_options(ts_worker.metadata()),
        &clock,
    );
    assert!(!ts_row.active_kv_tokens_counted);
    assert_eq!(ts_row.active_kv_tokens, 0);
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

/// On a multi-rank decode worker, preserving the oldest rank's timestamp in
/// `load_sampled_at_micros` keeps freshness conservative while per-rank
/// active-KV delta reconciliation handles every heartbeat order and edge case:
/// - Order A (destination rank reports 45k before idle sibling): credit for
///   that 45k prompt is not double-counted (beats a 60k peer), even when an
///   older uncredited 1k handoff is also in flight (46k beats 60k, loses to
///   45k), while a post-heartbeat 30k dispatch stays counted (75k loses to 60k).
/// - Order B (idle or busy sibling reports first while destination rank is
///   still stale): full 45k credit is retained (45k loses to 30k; 30k + 45k =
///   75k loses to 60k).
/// - Unequal dispatches (5k + 40k) when rank 0 already holds 40k and advances
///   to 45k (+5k): only the +5k delta is deducted, keeping the 40k unreported
///   dispatch intact (85k loses to 60k, beats 90k).
/// - 3-rank heartbeat order: rank 0 stale at t0, rank 1 reports 60k transfer
///   (running=0) at t1, 45k dispatched at t2, rank 2 reports idle 0 at t3:
///   rank 1's t1 advance never cancels the t2 dispatch (105k loses to 80k).
/// - Mixed landing on an already-busy rank (rank 1 holds 4x65k = 260k, D1+D2
///   of 65k each dispatched, rank 1 advances to 5x65k = 325k): only +65k is
///   deducted (390k loses to 360k, beats 400k), and an unchanged 65k transfer
///   heartbeat (`running == 0`) never cancels a 45k dispatch on the stale rank
///   (110k loses to 80k).
/// - Concurrent release & snapshot isolation: racing a newer snapshot release
///   against an older staggered snapshot never double-counts 90k, a stale
///   pre-advance snapshot never deducts a later snapshot's advance, and
///   releasing through the advance instant clears `decode_kv.has_advances()`.
#[test]
fn multi_rank_decode_credit_reconciles_both_heartbeat_orders() {
    use smg_worker::{
        identity::builder::BasicWorkerBuilder,
        worker::{SchedulerLoadSnapshot, WorkerLoadResponse, WorkerType},
    };

    use crate::{
        engine::{framework::Scorer, view::RequestFacts},
        policies::least_load::LeastLoad,
        stages::pickers::target_of,
        tracking::{Lease, Side},
    };

    let decode_worker = |addr: &str| -> Arc<dyn Worker> {
        Arc::new(
            <BasicWorkerBuilder>::new(addr)
                .worker_type(WorkerType::Decode)
                .build(),
        )
    };
    let rank_snap = |dp_rank: i32, running: i32, active_kv: i32, at: Instant| {
        let cap = 500_000;
        SchedulerLoadSnapshot {
            dp_rank,
            num_running_reqs: running,
            num_used_tokens: active_kv,
            max_total_num_tokens: cap,
            token_usage: f64::from(active_kv) / f64::from(cap),
            sampled_at: Some(at),
            ..Default::default()
        }
    };
    let multi_rank = |ranks: &[(i32, i32, Instant)]| {
        let newest = ranks.iter().map(|r| r.2).max().expect("at least one rank");
        let mut resp = WorkerLoadResponse {
            dp_rank_count: ranks.len() as i32,
            loads: ranks
                .iter()
                .enumerate()
                .map(|(i, &(running, kv, at))| rank_snap(i as i32, running, kv, at))
                .collect(),
            ..Default::default()
        };
        resp.sampled_at = Some(newest);
        resp
    };
    let fresh_env = || {
        let spec = applied("least_load");
        let clock = DecisionClock::new();
        let w0 = decode_worker("http://decode-0:8000");
        let w1 = decode_worker("http://decode-1:8000");
        let workers = vec![Arc::clone(&w0), Arc::clone(&w1)];
        let pool = PoolRecords::new(&workers, &spec, &clock);
        let credit = Arc::clone(&spec.engine().sent_credits[0]);
        let scorer = LeastLoad::of_profile(1.0, 1024, 1000.0, Arc::clone(&credit));
        (spec, clock, w0, w1, workers, pool, credit, scorer)
    };
    let dispatch = |clock: &DecisionClock,
                    credit: &DispatchCredit,
                    row: &Candidate,
                    at: Instant,
                    tokens: u32| {
        let lease = Lease {
            issued_micros: clock.micros(at),
            tokens,
            ..Lease::default()
        };
        credit.dispatched(&lease, &target_of(row), Side::Decode, 0, || true);
    };
    let score_pair = |clock: &DecisionClock,
                      scorer: &LeastLoad,
                      rows: &[Candidate],
                      now: Instant|
     -> (f32, f32) {
        let facts = RequestFacts {
            now_micros: clock.micros(now),
            ..RequestFacts::default()
        };
        let mut out = [0.0f32; 2];
        scorer.score(&facts, rows, &[0, 1], &mut out);
        (out[0], out[1])
    };

    let t0 = Instant::now();
    let t1 = t0 + Duration::from_millis(10);
    let t2 = t0 + Duration::from_millis(50);
    let t3 = t0 + Duration::from_millis(60);
    let t4 = t0 + Duration::from_millis(70);

    // 1. Order A + older 1k handoff still in transit (Codex 4897151816) +
    //    post-heartbeat 30k dispatch.
    {
        let (spec, clock, w0, w1, workers, pool, credit, scorer) = fresh_env();
        let mut rows = Vec::new();
        // Baseline at t0: both ranks idle, older 1k handoff already released.
        let loads_t0 = LoadSnapshot::from_loads_for_test(vec![
            (w0.url().to_string(), multi_rank(&[(0, 0, t0), (0, 0, t0)])),
            (
                w1.url().to_string(),
                multi_rank(&[(1, 60_000, t0), (0, 0, t0)]),
            ),
        ]);
        let live_t0 = Live::at(spec.engine(), &clock, t0, Some(&loads_t0), None);
        let (written_t0, _) = pool.write(&workers, &live_t0, &mut rows);
        let w0_row = written_t0[0];
        // Older 1k handoff is in flight (credit already released at t0), plus
        // new 45k dispatch at t1 (t0 < t1 < t2).
        w0.increment_load();
        w0.increment_load();
        dispatch(&clock, &credit, &w0_row, t1, 45_000);

        // Destination rank 0 reports 45k (running=1) at t2; sibling stays at t0.
        let loads_a = LoadSnapshot::from_loads_for_test(vec![
            (
                w0.url().to_string(),
                multi_rank(&[(1, 45_000, t2), (0, 0, t0)]),
            ),
            (
                w1.url().to_string(),
                multi_rank(&[(1, 60_000, t2), (0, 0, t2)]),
            ),
        ]);
        let live_a = Live::at(spec.engine(), &clock, t3, Some(&loads_a), None);
        let (written_a, _) = pool.write(&workers, &live_a, &mut rows);
        assert_eq!(written_a[0].load_sampled_at_micros, clock.micros(t0));
        let cutoff_stale = LoadReportCutoff::new(clock.micros(t3), 30);
        assert!(
            cutoff_stale.load(&written_a[0]).is_none(),
            "oldest rank (60ms ago) must fail 30ms freshness cutoff"
        );
        // w0 owes 45k + 1,024 (older handoff) = 46,024 < w1's 60,000.
        let (s0_a, s1_a) = score_pair(&clock, &scorer, written_a, t3);
        assert!(
            s0_a > s1_a,
            "Order A + older 1k handoff must score ~46k < 60k peer (not 90k): w0={s0_a} w1={s1_a}"
        );

        // Against a 45k peer, the older 1k handoff keeps w0 slightly pricier
        // (46,024 > 45,000).
        let loads_a_vs_45k = LoadSnapshot::from_loads_for_test(vec![
            (
                w0.url().to_string(),
                multi_rank(&[(1, 45_000, t2), (0, 0, t0)]),
            ),
            (
                w1.url().to_string(),
                multi_rank(&[(1, 45_000, t2), (0, 0, t2)]),
            ),
        ]);
        let live_a45 = Live::at(spec.engine(), &clock, t3, Some(&loads_a_vs_45k), None);
        let (written_a45, _) = pool.write(&workers, &live_a45, &mut rows);
        let (s0_45, s1_45) = score_pair(&clock, &scorer, written_a45, t3);
        assert!(
            s0_45 < s1_45,
            "older 1k handoff must remain priced (46,024 > 45,000): w0={s0_45} w1={s1_45}"
        );

        // Post-heartbeat 30k dispatch at t3 (> t2) must NOT be deducted:
        // w0 owes 45k + 1,024 + 30k = 76,024 > w1's 60,000.
        w0.increment_load();
        dispatch(&clock, &credit, &w0_row, t3, 30_000);
        let live_a2 = Live::at(spec.engine(), &clock, t4, Some(&loads_a), None);
        let (written_a2, _) = pool.write(&workers, &live_a2, &mut rows);
        let (s0_a2, s1_a2) = score_pair(&clock, &scorer, written_a2, t4);
        assert!(
            s0_a2 < s1_a2,
            "post-heartbeat 30k dispatch must stay counted (76k > 60k): w0={s0_a2} w1={s1_a2}"
        );
    }

    // 2. Order B (idle sibling first, and busy sibling heartbeating unchanged).
    {
        let (spec, clock, w0, w1, workers, pool, credit, scorer) = fresh_env();
        let mut rows = Vec::new();
        let loads_b0 = LoadSnapshot::from_loads_for_test(vec![
            (w0.url().to_string(), multi_rank(&[(0, 0, t0), (0, 0, t0)])),
            (
                w1.url().to_string(),
                multi_rank(&[(1, 30_000, t0), (0, 0, t0)]),
            ),
        ]);
        let live_b0 = Live::at(spec.engine(), &clock, t0, Some(&loads_b0), None);
        let (written_b0, _) = pool.write(&workers, &live_b0, &mut rows);
        let w0_row = written_b0[0];
        w0.increment_load();
        dispatch(&clock, &credit, &w0_row, t1, 45_000);

        let loads_b = LoadSnapshot::from_loads_for_test(vec![
            (w0.url().to_string(), multi_rank(&[(0, 0, t0), (0, 0, t2)])),
            (
                w1.url().to_string(),
                multi_rank(&[(1, 30_000, t2), (0, 0, t2)]),
            ),
        ]);
        let live_b = Live::at(spec.engine(), &clock, t3, Some(&loads_b), None);
        let (written_b, _) = pool.write(&workers, &live_b, &mut rows);
        let (s0_b, s1_b) = score_pair(&clock, &scorer, written_b, t3);
        assert!(
            s0_b < s1_b,
            "Order B must retain full 45k credit (45k > 30k): w0={s0_b} w1={s1_b}"
        );
    }
    {
        let (spec, clock, w0, w1, workers, pool, credit, scorer) = fresh_env();
        let mut rows = Vec::new();
        // Sibling rank 1 already holds 30k at t0 and heartbeats unchanged at t2.
        let loads_bb0 = LoadSnapshot::from_loads_for_test(vec![
            (
                w0.url().to_string(),
                multi_rank(&[(0, 0, t0), (1, 30_000, t0)]),
            ),
            (
                w1.url().to_string(),
                multi_rank(&[(1, 60_000, t0), (0, 0, t0)]),
            ),
        ]);
        let live_bb0 = Live::at(spec.engine(), &clock, t0, Some(&loads_bb0), None);
        let (written_bb0, _) = pool.write(&workers, &live_bb0, &mut rows);
        let w0_row = written_bb0[0];
        w0.increment_load();
        w0.increment_load();
        dispatch(&clock, &credit, &w0_row, t1, 45_000);

        let loads_bb = LoadSnapshot::from_loads_for_test(vec![
            (
                w0.url().to_string(),
                multi_rank(&[(0, 0, t0), (1, 30_000, t2)]),
            ),
            (
                w1.url().to_string(),
                multi_rank(&[(1, 60_000, t2), (0, 0, t2)]),
            ),
        ]);
        let live_bb = Live::at(spec.engine(), &clock, t3, Some(&loads_bb), None);
        let (written_bb, _) = pool.write(&workers, &live_bb, &mut rows);
        let (s0_bb, s1_bb) = score_pair(&clock, &scorer, written_bb, t3);
        assert!(
            s0_bb < s1_bb,
            "Order B with busy unchanged sibling must keep 45k credit on top of 30k (75k > 60k): w0={s0_bb} w1={s1_bb}"
        );
    }

    // 3. Unequal dispatches (40k + 5k) when rank 0 already holds 40k and
    //    reports +5k (45k total) while rank 1 is stale (Codex 4897161224).
    {
        let (spec, clock, w0, w1, workers, pool, credit, scorer) = fresh_env();
        let mut rows = Vec::new();
        let loads_0 = LoadSnapshot::from_loads_for_test(vec![
            (
                w0.url().to_string(),
                multi_rank(&[(1, 40_000, t0), (0, 0, t0)]),
            ),
            (
                w1.url().to_string(),
                multi_rank(&[(1, 60_000, t0), (0, 0, t0)]),
            ),
        ]);
        let live_0 = Live::at(spec.engine(), &clock, t0, Some(&loads_0), None);
        let (written_0, _) = pool.write(&workers, &live_0, &mut rows);
        let w0_row = written_0[0];
        w0.increment_load();
        w0.increment_load();
        w0.increment_load();
        dispatch(&clock, &credit, &w0_row, t1, 40_000);
        dispatch(&clock, &credit, &w0_row, t1, 5_000);

        let loads_vs_60k = LoadSnapshot::from_loads_for_test(vec![
            (
                w0.url().to_string(),
                multi_rank(&[(2, 45_000, t2), (0, 0, t0)]),
            ),
            (
                w1.url().to_string(),
                multi_rank(&[(1, 60_000, t2), (0, 0, t2)]),
            ),
        ]);
        let live_1 = Live::at(spec.engine(), &clock, t3, Some(&loads_vs_60k), None);
        let (written_1, _) = pool.write(&workers, &live_1, &mut rows);
        let (s0, s1) = score_pair(&clock, &scorer, written_1, t3);
        assert!(
            s0 < s1,
            "existing 40k must not cancel unreported 40k dispatch (45k + 40k = 85k > 60k): w0={s0} w1={s1}"
        );

        let loads_vs_90k = LoadSnapshot::from_loads_for_test(vec![
            (
                w0.url().to_string(),
                multi_rank(&[(2, 45_000, t2), (0, 0, t0)]),
            ),
            (
                w1.url().to_string(),
                multi_rank(&[(1, 90_000, t2), (0, 0, t2)]),
            ),
        ]);
        let live_2 = Live::at(spec.engine(), &clock, t3, Some(&loads_vs_90k), None);
        let (written_2, _) = pool.write(&workers, &live_2, &mut rows);
        let (s0_90, s1_90) = score_pair(&clock, &scorer, written_2, t3);
        assert!(
            s0_90 > s1_90,
            "reflected +5k must still be deducted (85k < 90k): w0={s0_90} w1={s1_90}"
        );
    }

    // 4. 3-rank heartbeat order (Codex 4897161232): rank 0 stale at t0 (0),
    //    rank 1 reports 60k transfer (running=0) at t1, 45k dispatched at t2,
    //    rank 2 reports idle 0 at t3.
    {
        let (spec, clock, w0, w1, workers, pool, credit, scorer) = fresh_env();
        let mut rows = Vec::new();
        let loads_0 = LoadSnapshot::from_loads_for_test(vec![
            (
                w0.url().to_string(),
                multi_rank(&[(0, 0, t0), (0, 0, t0), (0, 0, t0)]),
            ),
            (
                w1.url().to_string(),
                multi_rank(&[(1, 80_000, t0), (0, 0, t0), (0, 0, t0)]),
            ),
        ]);
        let live_0 = Live::at(spec.engine(), &clock, t0, Some(&loads_0), None);
        let (written_0, _) = pool.write(&workers, &live_0, &mut rows);
        let w0_row = written_0[0];
        w0.increment_load();
        // Dispatch at t2 is strictly after rank 1's t1 transfer sample.
        dispatch(&clock, &credit, &w0_row, t2, 45_000);

        let loads_3r = LoadSnapshot::from_loads_for_test(vec![
            (
                w0.url().to_string(),
                multi_rank(&[(0, 0, t0), (0, 60_000, t1), (0, 0, t3)]),
            ),
            (
                w1.url().to_string(),
                multi_rank(&[(1, 80_000, t3), (0, 0, t3), (0, 0, t3)]),
            ),
        ]);
        let live_3r = Live::at(spec.engine(), &clock, t4, Some(&loads_3r), None);
        let (written_3r, _) = pool.write(&workers, &live_3r, &mut rows);
        let (s0, s1) = score_pair(&clock, &scorer, written_3r, t4);
        assert!(
            s0 < s1,
            "rank 1's t1 60k transfer must not cancel t2 45k dispatch when rank 2 heartbeats at t3 (105k > 80k): w0={s0} w1={s1}"
        );
    }

    // 5. Claude 4897170739 scenarios:
    //    (a) Mixed landing: rank 1 holds 4x65k = 260k at t0; D1+D2 of 65k each
    //        dispatched at t1; rank 1 advances to 5x65k = 325k at t2 -> 390k.
    {
        let (spec, clock, w0, w1, workers, pool, credit, scorer) = fresh_env();
        let mut rows = Vec::new();
        let loads_0 = LoadSnapshot::from_loads_for_test(vec![
            (
                w0.url().to_string(),
                multi_rank(&[(0, 0, t0), (4, 260_000, t0)]),
            ),
            (
                w1.url().to_string(),
                multi_rank(&[(6, 360_000, t0), (0, 0, t0)]),
            ),
        ]);
        let live_0 = Live::at(spec.engine(), &clock, t0, Some(&loads_0), None);
        let (written_0, _) = pool.write(&workers, &live_0, &mut rows);
        let w0_row = written_0[0];
        for _ in 0..6 {
            w0.increment_load();
        }
        dispatch(&clock, &credit, &w0_row, t1, 65_000);
        dispatch(&clock, &credit, &w0_row, t1, 65_000);

        let loads_vs_360k = LoadSnapshot::from_loads_for_test(vec![
            (
                w0.url().to_string(),
                multi_rank(&[(0, 0, t0), (5, 325_000, t2)]),
            ),
            (
                w1.url().to_string(),
                multi_rank(&[(6, 360_000, t2), (0, 0, t2)]),
            ),
        ]);
        let live_1 = Live::at(spec.engine(), &clock, t3, Some(&loads_vs_360k), None);
        let (written_1, _) = pool.write(&workers, &live_1, &mut rows);
        let (s0, s1) = score_pair(&clock, &scorer, written_1, t3);
        assert!(
            s0 < s1,
            "mixed landing must keep unreported 65k dispatch (325k + 65k = 390k > 360k): w0={s0} w1={s1}"
        );

        let loads_vs_400k = LoadSnapshot::from_loads_for_test(vec![
            (
                w0.url().to_string(),
                multi_rank(&[(0, 0, t0), (5, 325_000, t2)]),
            ),
            (
                w1.url().to_string(),
                multi_rank(&[(6, 400_000, t2), (0, 0, t2)]),
            ),
        ]);
        let live_2 = Live::at(spec.engine(), &clock, t3, Some(&loads_vs_400k), None);
        let (written_2, _) = pool.write(&workers, &live_2, &mut rows);
        let (s0_400, s1_400) = score_pair(&clock, &scorer, written_2, t3);
        assert!(
            s0_400 > s1_400,
            "mixed landing must still deduct reflected +65k (390k < 400k): w0={s0_400} w1={s1_400}"
        );
    }
    //    (b) `reported == 0` with released 65k transfer on rank 1 + 45k
    //        dispatch on stale rank 0 -> 110k > 80k peer.
    {
        let (spec, clock, w0, w1, workers, pool, credit, scorer) = fresh_env();
        let mut rows = Vec::new();
        let loads_0 = LoadSnapshot::from_loads_for_test(vec![
            (
                w0.url().to_string(),
                multi_rank(&[(0, 0, t0), (0, 65_000, t0)]),
            ),
            (
                w1.url().to_string(),
                multi_rank(&[(1, 80_000, t0), (0, 0, t0)]),
            ),
        ]);
        let live_0 = Live::at(spec.engine(), &clock, t0, Some(&loads_0), None);
        let (written_0, _) = pool.write(&workers, &live_0, &mut rows);
        let w0_row = written_0[0];
        w0.increment_load();
        w0.increment_load();
        dispatch(&clock, &credit, &w0_row, t1, 45_000);

        let loads_1 = LoadSnapshot::from_loads_for_test(vec![
            (
                w0.url().to_string(),
                multi_rank(&[(0, 0, t0), (0, 65_000, t2)]),
            ),
            (
                w1.url().to_string(),
                multi_rank(&[(1, 80_000, t2), (0, 0, t2)]),
            ),
        ]);
        let live_1 = Live::at(spec.engine(), &clock, t3, Some(&loads_1), None);
        let (written_1, _) = pool.write(&workers, &live_1, &mut rows);
        let (s0, s1) = score_pair(&clock, &scorer, written_1, t3);
        assert!(
            s0 < s1,
            "unchanged 65k transfer heartbeat (running=0) must not cancel 45k dispatch (110k > 80k): w0={s0} w1={s1}"
        );
    }

    // 6. Concurrency race & snapshot isolation (Codex 4897161235):
    //    - A stale pre-advance snapshot S1 scored after S2 is converted must
    //      NOT borrow S2's advance.
    //    - Concurrent scoring of S2 (oldest=t0, rank 0 +45k at t2) against S3
    //      (oldest=t2, releasing the t1 dispatch) must never double-count 90k.
    //    - Releasing through t2 clears `decode_kv.has_advances()`.
    {
        let (spec, clock, w0, w1, workers, pool, credit, scorer) = fresh_env();
        let mut rows_s1 = Vec::new();
        let loads_s1 = LoadSnapshot::from_loads_for_test(vec![
            (w0.url().to_string(), multi_rank(&[(0, 0, t0), (0, 0, t0)])),
            (
                w1.url().to_string(),
                multi_rank(&[(1, 30_000, t0), (0, 0, t0)]),
            ),
        ]);
        let live_s1 = Live::at(spec.engine(), &clock, t1, Some(&loads_s1), None);
        let (written_s1, _) = pool.write(&workers, &live_s1, &mut rows_s1);
        let w0_row = written_s1[0];
        w0.increment_load();
        dispatch(&clock, &credit, &w0_row, t1, 45_000);

        let mut rows_s2 = Vec::new();
        let loads_s2 = LoadSnapshot::from_loads_for_test(vec![
            (
                w0.url().to_string(),
                multi_rank(&[(1, 45_000, t2), (0, 0, t0)]),
            ),
            (
                w1.url().to_string(),
                multi_rank(&[(1, 60_000, t2), (0, 0, t2)]),
            ),
        ]);
        let live_s2 = Live::at(spec.engine(), &clock, t3, Some(&loads_s2), None);
        let (written_s2, _) = pool.write(&workers, &live_s2, &mut rows_s2);
        assert!(credit.credits().decode_kv.has_advances());

        // Stale S1 (active_kv=0) must NOT deduct S2's 45k advance: w0 owes 45k > 30k.
        let (s0_s1, s1_s1) = score_pair(&clock, &scorer, written_s1, t3);
        assert!(
            s0_s1 < s1_s1,
            "stale pre-advance snapshot must not deduct a newer snapshot's advance: w0={s0_s1} w1={s1_s1}"
        );

        // Prepare S3 (both ranks at t2): converting S3 before S2 is scored
        // must not strip S2's reconciliation, and scoring S2 concurrently with
        // S3's release must never double-count 90k against the 60k peer.
        let mut rows_s3 = Vec::new();
        let loads_s3 = LoadSnapshot::from_loads_for_test(vec![
            (
                w0.url().to_string(),
                multi_rank(&[(1, 45_000, t2), (0, 0, t2)]),
            ),
            (
                w1.url().to_string(),
                multi_rank(&[(1, 60_000, t2), (0, 0, t2)]),
            ),
        ]);
        let live_s3 = Live::at(spec.engine(), &clock, t3, Some(&loads_s3), None);
        let (written_s3, _) = pool.write(&workers, &live_s3, &mut rows_s3);

        let s2_rows: [Candidate; 2] = [written_s2[0], written_s2[1]];
        let s3_rows: [Candidate; 2] = [written_s3[0], written_s3[1]];
        std::thread::scope(|scope| {
            let mut handles = Vec::new();
            for i in 0..8 {
                let scorer = &scorer;
                let clock = &clock;
                let rows = if i == 4 { s3_rows } else { s2_rows };
                handles.push(scope.spawn(move || score_pair(clock, scorer, &rows, t3)));
            }
            for handle in handles {
                let (s0, s1) = handle.join().expect("scorer thread");
                assert!(
                    s0 > s1,
                    "concurrent S2/S3 scoring must never double-count 45k against 60k peer: w0={s0} w1={s1}"
                );
            }
        });
        assert!(
            !credit.credits().decode_kv.has_advances(),
            "releasing through t2 must clear stale advances back to fast path"
        );
    }
}
