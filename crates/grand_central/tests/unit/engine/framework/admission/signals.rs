//! The cases of a load limit that names a signal, in its sum or as its
//! limit: where a worker's named values come from, which workers such
//! a load limit counts, and when a value ends.

use smg_worker::worker::NamedValue;

use super::*;
use crate::load::signals::SignalColumn;

/// The age at which the signal `held` ends in these cases.
const HELD_AGE: Duration = Duration::from_secs(2);

/// The document's signals in these cases, in the order of their names, each
/// column its place in that order: `ahead`, which no load limit names, then
/// `held` and `room`. `held` ends at [`HELD_AGE`], the two others at a
/// minute.
fn columns() -> [SignalColumn; 3] {
    let held_age = u32::try_from(HELD_AGE.as_millis()).ok();
    [
        SignalColumn::new("ahead", "tokens", 0, Some(60_000)),
        SignalColumn::new("held", "tokens", 1, held_age),
        SignalColumn::new("room", "tokens", 2, Some(60_000)),
    ]
}

/// A load limit of the plan's one role over `terms` and the signal `held` at
/// the multiplier `held`, where one is given. Each worker holds `bound`, or,
/// where `of_room` names a percent, that percent of what it states as `room`.
fn reading(
    terms: &[(CostTerm, f64)],
    held: Option<f64>,
    bound: f64,
    of_room: Option<u8>,
) -> LoadLimitRule {
    let [_, held_column, room_column] = columns();
    let held = held.map(|coefficient| (held_column, coefficient));
    LoadLimitRule {
        signals: held.into_iter().collect(),
        capacity: of_room.map(|_| OwnLimit::Signal(room_column)),
        rest: of_room.unwrap_or(100),
        ..load_limit(terms, bound, None)
    }
}

/// A room of `workers` workers under `rules`, whose engine keeps the
/// document's signals.
fn naming(rules: Vec<LoadLimitRule>, workers: usize) -> Room {
    let mut room = room(rules, workers);
    room.admitted.name_signals(&columns());
    room
}

/// One value a report states by name, in tokens, with no age of its own.
fn stated(name: &str, value: f64) -> NamedValue {
    NamedValue {
        name: name.into(),
        unit: "tokens".into(),
        value,
        age_ms: None,
    }
}

/// A snapshot in which each worker of `reports` states one request
/// waiting and its values by name, sampled at `at`.
fn stating(room: &Room, reports: &[(usize, Vec<NamedValue>)], at: Instant) -> Arc<LoadSnapshot> {
    let reports = reports.iter().map(|(worker, values)| {
        let mut report = one_rank_load_reqs_only(1, 0.0, 0.0);
        report.sampled_at = Some(at);
        report.loads[0].values.clone_from(values);
        (room.workers[*worker].url().to_owned(), report)
    });
    LoadSnapshot::from_loads_for_test(reports.collect())
}

/// Each load limit as a reader is told it: its use, its ceiling and the workers
/// it counts.
fn told(room: &Room) -> Vec<(f64, f64, u32)> {
    let mut load_limits = Vec::new();
    room.admitted.uses(|load_limit| {
        load_limits.push((load_limit.used, load_limit.ceiling, load_limit.workers));
    });
    load_limits
}

#[test]
fn a_missed_poll_keeps_the_sample_until_it_expires() {
    let rule = load_limit(&[(QUEUED, 1.0)], 4.0, None);
    let room = room(vec![rule], 2);
    let start = Instant::now();
    let loads = room.loads(&[(0, 0), (1, 4)], start);
    room.staffed(&loads, start);
    let end = start + MAX_AGE;
    let tick = Duration::from_micros(1);
    room.admitted.reported(&loads, &room.clock, end - 2 * tick);
    for now in [end - tick, end] {
        room.admitted.refresh(&room.clock, now);
        assert_eq!(room.first(), (4.0, 8.0, 2));
        assert!(!room.overloaded(0) && room.overloaded(1));
    }
    room.admitted.refresh(&room.clock, end + tick);
    assert_eq!(room.first(), (0.0, 0.0, 0));
    assert!(room.overloaded(0) && room.overloaded(1));
    let fresh = end + 2 * tick;
    let loads = room.loads(&[(0, 0), (1, 3)], fresh);
    room.admitted.reported(&loads, &room.clock, fresh);
    assert!(!room.overloaded(0));
    assert!(room.overloaded(1), "still over the reopen mark of two");
}

#[test]
fn a_controller_takes_over_named_signals_even_if_a_local_poll_finishes_late() {
    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let sends = load_limit(&[(CostTerm::SentRequests, 1.0)], 1.0, Some(&tally));
    let signal = reading(&[], Some(1.0), 4.0, None);
    let room = naming(vec![sends, signal], 1);
    let at = Instant::now();
    let full = [(0, vec![stated("held", 4.0)])];
    room.staffed(&stating(&room, &full, at), at);
    assert!(room.overloaded(0));

    room.admitted.hear_no_report();
    room.admitted.refresh(&room.clock, at);
    assert!(!room.overloaded(0));
    let later = at + Duration::from_millis(1);
    let late = stating(&room, &full, later);
    room.admitted.reported(&late, &room.clock, later);
    assert!(!room.overloaded(0));
    room.send(&tally, 0, 1, later);
    assert!(room.overloaded(0));
}

#[test]
fn a_load_limit_sums_a_signals_term_and_scales_its_bound_by_a_signals_capacity() {
    // The sum alone, the limit alone with 25 percent headroom, and
    // both in one load limit.
    let rules = vec![
        reading(&[(QUEUED, 1.0)], Some(0.5), 100.0, None),
        reading(&[(QUEUED, 1.0)], None, 0.75, Some(75)),
        reading(&[(QUEUED, 1.0)], Some(0.5), 0.75, Some(75)),
    ];
    let room = naming(rules, 2);
    let start = Instant::now();
    let values = |held, room| vec![stated("held", held), stated("room", room)];
    let first = [(0, values(30.0, 8.0)), (1, values(50.0, 4.0))];
    room.staffed(&stating(&room, &first, start), start);
    assert_eq!(
        told(&room),
        [(42.0, 200.0, 2), (2.0, 9.0, 2), (42.0, 9.0, 2)],
        "a queue depth and half of the value each, of each one's room less a quarter"
    );
    assert!(room.overloaded(0) && room.overloaded(1));
    assert!(room.load_limits.open());
    // One worker's report restates its own part: its value and its room.
    let later = start + Duration::from_secs(1);
    let next = stating(&room, &[(0, values(10.0, 16.0)), first[1].clone()], later);
    room.admitted.reported(&next, &room.clock, later);
    assert_eq!(
        told(&room),
        [(32.0, 200.0, 2), (2.0, 15.0, 2), (32.0, 15.0, 2)]
    );
    // The first worker's values stand under its reopen mark of the third
    // load limit, half of its limit.
    let last = later + Duration::from_secs(1);
    let fallen = [(0, values(4.0, 16.0)), (1, values(6.0, 4.0))];
    room.admitted
        .reported(&stating(&room, &fallen, last), &room.clock, last);
    assert_eq!(
        told(&room),
        [(7.0, 200.0, 2), (2.0, 15.0, 2), (7.0, 15.0, 2)]
    );
    assert!(!room.overloaded(0) && room.overloaded(1));
}

/// A worker that states less than nothing takes nothing from what the others hold.
#[test]
fn a_signals_value_under_zero_reads_as_zero_in_a_load_limits_sum() {
    let rules = vec![reading(&[(QUEUED, 1.0)], Some(0.5), 100.0, None)];
    let room = naming(rules, 2);
    let start = Instant::now();
    let values = |held| vec![stated("held", held)];
    let first = [(0, values(30.0)), (1, values(-50.0))];
    room.staffed(&stating(&room, &first, start), start);
    assert_eq!(told(&room), [(17.0, 200.0, 2)], "15, nothing, two waiting");
    let later = start + Duration::from_secs(1);
    let next = stating(&room, &[first[0].clone(), (1, values(50.0))], later);
    room.admitted.reported(&next, &room.clock, later);
    assert_eq!(told(&room), [(42.0, 200.0, 2)]);
}

/// A load limit that names a signal counts a worker under a fresh value of it
/// alone. A worker whose report states none is not counted, nor is one
/// that states the value in another unit, and a worker leaves the load limit at
/// the report that leaves the name out. The upkeep's pass ends a value at
/// its signal's own age. The worker's report is fresh still by the view's
/// age: a load limit that names no signal goes on counting it.
#[test]
fn a_load_limit_that_names_a_signal_counts_a_worker_under_a_fresh_value_alone() {
    let rules = vec![
        load_limit(&[(QUEUED, 1.0)], 10.0, None),
        reading(&[(QUEUED, 1.0)], Some(1.0), 100.0, None),
    ];
    let room = naming(rules, 3);
    let start = Instant::now();
    let in_requests = NamedValue {
        unit: "requests".into(),
        ..stated("held", 30.0)
    };
    let first = [
        (0, vec![stated("held", 30.0)]),
        (1, vec![stated("ahead", 30.0)]),
        (2, vec![in_requests]),
    ];
    room.staffed(&stating(&room, &first, start), start);
    assert_eq!(
        told(&room),
        [(3.0, 30.0, 3), (31.0, 100.0, 1)],
        "one worker states the value in its unit"
    );
    // The first worker's next report leaves the name out.
    let later = start + Duration::from_secs(1);
    let mut next = first;
    next[0].1.clear();
    let silent = stating(&room, &next, later);
    room.admitted.reported(&silent, &room.clock, later);
    assert_eq!(told(&room), [(3.0, 30.0, 3), (0.0, 0.0, 0)]);
    assert!(room.overloaded(0));
    // It states the value again. A value at its signal's age is read, and
    // the first pass past that age ends it.
    let again = later + Duration::from_secs(1);
    next[0].1.push(stated("held", 20.0));
    let spoken = stating(&room, &next, again);
    room.admitted.reported(&spoken, &room.clock, again);
    assert_eq!(told(&room), [(3.0, 30.0, 3), (21.0, 100.0, 1)]);
    room.admitted.swept(&room.clock, again + HELD_AGE);
    assert_eq!(told(&room), [(3.0, 30.0, 3), (21.0, 100.0, 1)]);
    let past = again + HELD_AGE + Duration::from_micros(1);
    room.admitted.refresh(&room.clock, past);
    assert!(room.overloaded(0));
    assert_eq!(
        told(&room),
        [(3.0, 30.0, 3), (0.0, 0.0, 0)],
        "the report is fresh by the view's age, and the value has ended"
    );
}

/// A load limit with a signal as its limit, over two workers of which the
/// second states `none` as its `room`: a value that gives no positive limit.
/// That worker is in neither sum, as `has-room` gives such a row no room.
/// Once the first worker states the same, the load limit counts nobody and
/// has no room.
fn counts_no_worker_whose_capacity_reads(none: f64) {
    let room = naming(vec![reading(&[(QUEUED, 1.0)], None, 0.5, Some(50))], 2);
    let start = Instant::now();
    let first = [
        (0, vec![stated("room", 8.0)]),
        (1, vec![stated("room", none)]),
    ];
    room.staffed(&stating(&room, &first, start), start);
    assert_eq!(
        told(&room),
        [(1.0, 4.0, 1)],
        "{none}: the worker that states a positive limit"
    );
    assert!(!room.overloaded(0) && room.overloaded(1));
    let later = start + Duration::from_secs(1);
    let next = stating(&room, &[(0, vec![stated("room", none)])], later);
    room.admitted.reported(&next, &room.clock, later);
    assert_eq!(
        told(&room),
        [(0.0, 0.0, 0)],
        "{none}: nobody states a positive limit"
    );
    assert!(room.overloaded(0) && room.overloaded(1));
}

#[test]
fn a_worker_whose_capacity_reads_zero_is_not_counted() {
    counts_no_worker_whose_capacity_reads(0.0);
}

#[test]
fn a_worker_whose_capacity_reads_under_zero_is_not_counted() {
    counts_no_worker_whose_capacity_reads(-4.0);
}

/// An engine none of whose load limits names a signal keeps no column: it makes
/// no cell of a report that states named values. One whose load limit names a
/// signal makes each worker's row under the document's whole list, a cell
/// a signal: the load limit's own signal is not the first by name.
#[test]
fn an_engine_whose_load_limits_name_no_signal_makes_no_cell() {
    let cells = |room: &Room| {
        let start = Instant::now();
        let reports = [(0, vec![stated("held", 30.0)])];
        room.staffed(&stating(room, &reports, start), start);
        // The load limits are told under the lock the entries stand under: the
        // cells are counted first, and the lock let go.
        let made = {
            let kept = room.admitted.kept.lock();
            let made = kept.workers.values().map(|held| held.cells.signals());
            made.collect::<Vec<_>>()
        };
        (made, told(room))
    };
    let plain = room(vec![load_limit(&[(QUEUED, 1.0)], 4.0, None)], 1);
    assert_eq!(cells(&plain), (vec![0], vec![(1.0, 4.0, 1)]));
    let named = naming(vec![reading(&[], Some(1.0), 4.0, None)], 1);
    assert_eq!(cells(&named), (vec![columns().len()], vec![(30.0, 4.0, 1)]));
}

/// A worker that registers again at its address is a new object under the
/// same key, and its entry is made anew: it begins with no report and with
/// no value. So a load limit that names a signal counts it from its own next
/// report on, and reads no value that the object that left stated.
#[test]
fn a_worker_registered_again_at_its_address_begins_with_no_value() {
    let room = naming(vec![reading(&[], Some(1.0), 100.0, None)], 1);
    let start = Instant::now();
    let loads = stating(&room, &[(0, vec![stated("held", 30.0)])], start);
    room.staffed(&loads, start);
    assert_eq!(told(&room), [(30.0, 100.0, 1)]);
    // The object leaves its registry, and a new one takes its address: the
    // next list holds the new one under the same key, and is asked with no
    // snapshot at hand.
    room.workers[0].set_status(WorkerStatus::NotReady);
    let again = list(0, 1);
    let (admitted, load_limits) = (&room.admitted, &room.load_limits);
    admitted.staffed(
        load_limits,
        0,
        (&again, &room.ids, None),
        None,
        &room.clock,
        start,
    );
    assert_eq!(
        told(&room),
        [(0.0, 0.0, 0)],
        "no value of the object that left"
    );
    admitted.reported(&loads, &room.clock, start);
    assert_eq!(told(&room), [(30.0, 100.0, 1)], "its own report, read anew");
}

/// A signal's value above the bound reads as the bound: 2e12 with 25 percent headroom is 7.5e11.
#[test]
fn a_signal_limit_above_the_bound_reads_as_the_bound() {
    let room = naming(vec![reading(&[(QUEUED, 1.0)], None, 1.0, Some(75))], 1);
    let start = Instant::now();
    room.staffed(
        &stating(&room, &[(0, vec![stated("room", 2e12)])], start),
        start,
    );
    assert_eq!(told(&room), [(1.0, 7.5e11, 1)]);
}

/// A signal's value above zero and under the least reads as the least: 1e-13 is 1e-12.
#[test]
fn a_signal_limit_under_the_least_reads_as_the_least() {
    let room = naming(vec![reading(&[(QUEUED, 1.0)], None, 1.0, Some(100))], 1);
    let start = Instant::now();
    room.staffed(
        &stating(&room, &[(0, vec![stated("room", 1e-13)])], start),
        start,
    );
    assert_eq!(told(&room), [(1.0, 1e-12, 1)]);
}

#[test]
fn two_far_apart_limits_restated_small_hold_each_worker_to_its_own() {
    let u = 2f64.powi(-39);
    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let [_, _, room_column] = columns();
    let rule = LoadLimitRule {
        capacity: Some(OwnLimit::Signal(room_column)),
        ..load_limit(&[(CostTerm::SentRequests, u)], 1.0, Some(&tally))
    };
    let room = naming(vec![rule], 2);
    let start = Instant::now();
    let limits = |first, second| {
        [
            (0, vec![stated("room", first)]),
            (1, vec![stated("room", second)]),
        ]
    };
    room.staffed(
        &stating(&room, &limits(2f64.powi(39), 2f64.powi(-15)), start),
        start,
    );
    let at = start + Duration::from_secs(1);
    let next = stating(&room, &[(0, vec![stated("room", 3.0 * u)])], at);
    room.admitted.reported(&next, &room.clock, at);
    let next = stating(&room, &[(1, vec![stated("room", u)])], at);
    room.admitted.reported(&next, &room.clock, at);
    assert_eq!(told(&room), [(0.0, 4.0 * u, 2)]);
    let judged = || judge(&room.load_limits, &request(-100));
    for _ in 0..3 {
        room.send(&tally, 0, 1, at);
    }
    assert_eq!(judged(), Some(Judged::Passed), "the second has room");
    room.send(&tally, 1, 1, at);
    assert_eq!(judged(), Some(Judged::WouldHold), "each at its own");
}

/// A worker of a runtime that may serve no load report (`external`,
/// `generic`, or none stated) is not judged by a limit of reports before
/// its first report, whether the limit reads a report's load, a signal, or
/// both. One of a runtime known to report is, as no capacity.
#[test]
fn a_runtime_that_may_serve_no_report_is_judged_from_its_first_report() {
    type Made = fn() -> LoadLimitRule;
    let limits: [(&str, Made); 3] = [
        ("load", || load_limit(&[(QUEUED, 1.0)], 4.0, None)),
        ("signal", || reading(&[], Some(1.0), 100.0, None)),
        ("both", || reading(&[(QUEUED, 1.0)], Some(1.0), 100.0, None)),
    ];
    let runtimes = [
        (RuntimeType::Sglang, true),
        (RuntimeType::Vllm, true),
        (RuntimeType::External, false),
        (RuntimeType::Generic, false),
        (RuntimeType::Unspecified, false),
    ];
    for (named, rule) in limits {
        for (runtime, over) in runtimes {
            let mut room = naming(vec![rule()], 0);
            let made = reporting("http://worker-0:8000").runtime_type(runtime);
            room.workers = Arc::from([ready(made)]);
            room.ids = room.workers.iter().map(|w| worker_id(&**w)).collect();
            room.staffed(&LoadSnapshot::default(), Instant::now());
            assert_eq!(room.overloaded(0), over, "{named}, {runtime:?}");
        }
    }
    // Once it has reported, a report gone stale leaves it overloaded.
    let mut stale = room(vec![load_limit(&[(QUEUED, 1.0)], 4.0, None)], 0);
    let made = reporting("http://worker-0:8000").runtime_type(RuntimeType::Generic);
    stale.workers = Arc::from([ready(made)]);
    stale.ids = stale.workers.iter().map(|w| worker_id(&**w)).collect();
    let start = Instant::now();
    stale.staffed(&stale.loads(&[(0, 0)], start), start);
    assert!(!stale.overloaded(0), "a fresh report under the limit");
    stale
        .admitted
        .swept(&stale.clock, start + Duration::from_secs(1) + MAX_AGE);
    assert!(stale.overloaded(0), "a report gone stale");
}
