//! The cases of a load limit that names a signal, in its sum or as its
//! capacity: where a worker's named values come from, which workers such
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

/// A load limit of the plan's one pool over `terms` and the signal `held` at
/// the coefficient `held`, where one is given. Each worker holds `bound`,
/// times what it states as `room` where `scaled`.
fn reading(
    terms: &[(CostTerm, f64)],
    held: Option<f64>,
    bound: f64,
    scaled: bool,
) -> LoadLimitRule {
    let [_, held_column, room_column] = columns();
    let held = held.map(|coefficient| (held_column, coefficient));
    LoadLimitRule {
        signals: held.into_iter().collect(),
        capacity: scaled.then_some(room_column),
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

/// A load limit sums a signal's term by its coefficient beside the fields of a
/// report. A load limit whose capacity is a signal holds for each worker what
/// that worker states, less the headroom. A report restates its own
/// worker's part in both. A load limit that its workers' values cross clears at
/// its reopen mark by the values that land, as any load limit does.
#[test]
fn a_load_limit_sums_a_signals_term_and_scales_its_bound_by_a_signals_capacity() {
    // The sum alone, the capacity alone under a headroom of a quarter, and
    // both in one load limit.
    let rules = vec![
        reading(&[(QUEUED, 1.0)], Some(0.5), 100.0, false),
        reading(&[(QUEUED, 1.0)], None, 0.75, true),
        reading(&[(QUEUED, 1.0)], Some(0.5), 0.75, true),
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
    assert_eq!(
        judge(&room.load_limits, &request(-100)),
        Some(Judged::WouldHold),
        "the third line is crossed"
    );
    // One worker's report restates its own part: its value and its room.
    let later = start + Duration::from_secs(1);
    let next = stating(&room, &[(0, values(10.0, 16.0))], later);
    room.admitted.reported(&next, &room.clock, later);
    assert_eq!(
        told(&room),
        [(32.0, 200.0, 2), (2.0, 15.0, 2), (32.0, 15.0, 2)]
    );
    // The values fall to the third load limit's reopen mark, half of its
    // ceiling.
    let last = later + Duration::from_secs(1);
    let fallen = [(0, values(4.0, 16.0)), (1, values(6.0, 4.0))];
    room.admitted
        .reported(&stating(&room, &fallen, last), &room.clock, last);
    assert_eq!(
        told(&room),
        [(7.0, 200.0, 2), (2.0, 15.0, 2), (7.0, 15.0, 2)]
    );
    assert_eq!(
        judge(&room.load_limits, &request(-100)),
        Some(Judged::Passed),
        "the values that landed clear it"
    );
}

/// A signal's value under 0 reads as 0 in a load limit's sum: a load is a
/// sum of parts that are not negative, and a worker that states less than
/// nothing takes nothing from what the others hold. Two workers state 30
/// and -50 at a coefficient of a half, each with one request waiting: the
/// load limit reads 15 and the two requests, where the plain products
/// read 8 under zero.
#[test]
fn a_signals_value_under_zero_reads_as_zero_in_a_load_limits_sum() {
    let rules = vec![reading(&[(QUEUED, 1.0)], Some(0.5), 100.0, false)];
    let room = naming(rules, 2);
    let start = Instant::now();
    let values = |held| vec![stated("held", held)];
    let first = [(0, values(30.0)), (1, values(-50.0))];
    room.staffed(&stating(&room, &first, start), start);
    assert_eq!(told(&room), [(17.0, 200.0, 2)], "15, nothing, two waiting");
    // The worker's next report states a value above 0: it counts.
    let later = start + Duration::from_secs(1);
    let next = stating(&room, &[(1, values(50.0))], later);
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
        reading(&[(QUEUED, 1.0)], Some(1.0), 100.0, false),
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
    let silent = stating(&room, &[(0, vec![])], later);
    room.admitted.reported(&silent, &room.clock, later);
    assert_eq!(told(&room), [(3.0, 30.0, 3), (0.0, 0.0, 0)]);
    assert_eq!(
        judge(&room.load_limits, &request(-100)),
        Some(Judged::WouldHold),
        "a line that counts nobody has no room"
    );
    // It states the value again. A value at its signal's age is read, and
    // the first pass past that age ends it.
    let again = later + Duration::from_secs(1);
    let spoken = stating(&room, &[(0, vec![stated("held", 20.0)])], again);
    room.admitted.reported(&spoken, &room.clock, again);
    assert_eq!(told(&room), [(3.0, 30.0, 3), (21.0, 100.0, 1)]);
    room.admitted.swept(&room.clock, again + HELD_AGE);
    assert_eq!(told(&room), [(3.0, 30.0, 3), (21.0, 100.0, 1)]);
    let past = again + HELD_AGE + Duration::from_micros(1);
    room.admitted.swept(&room.clock, past);
    assert_eq!(
        told(&room),
        [(3.0, 30.0, 3), (0.0, 0.0, 0)],
        "the report is fresh by the view's age, and the value has ended"
    );
}

/// A load limit whose capacity is a signal, over two workers of which the
/// second states `none` as its `room`: a value that states no capacity.
/// That worker is in neither sum, as `has-room` gives such a row no room.
/// Once the first worker states the same, the load limit counts nobody and
/// has no room.
fn counts_no_worker_whose_capacity_reads(none: f64) {
    let room = naming(vec![reading(&[(QUEUED, 1.0)], None, 0.5, true)], 2);
    let start = Instant::now();
    let first = [
        (0, vec![stated("room", 8.0)]),
        (1, vec![stated("room", none)]),
    ];
    room.staffed(&stating(&room, &first, start), start);
    assert_eq!(
        told(&room),
        [(1.0, 4.0, 1)],
        "{none}: the worker that states a capacity"
    );
    assert_eq!(
        judge(&room.load_limits, &request(-100)),
        Some(Judged::Passed)
    );
    let later = start + Duration::from_secs(1);
    let next = stating(&room, &[(0, vec![stated("room", none)])], later);
    room.admitted.reported(&next, &room.clock, later);
    assert_eq!(
        told(&room),
        [(0.0, 0.0, 0)],
        "{none}: nobody states a capacity"
    );
    assert_eq!(
        judge(&room.load_limits, &request(-100)),
        Some(Judged::WouldHold)
    );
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
    let named = naming(vec![reading(&[], Some(1.0), 4.0, false)], 1);
    assert_eq!(cells(&named), (vec![columns().len()], vec![(30.0, 4.0, 1)]));
}

/// A worker that registers again at its address is a new object under the
/// same key, and its entry is made anew: it begins with no report and with
/// no value. So a load limit that names a signal counts it from its own next
/// report on, and reads no value that the object that left stated.
#[test]
fn a_worker_registered_again_at_its_address_begins_with_no_value() {
    let room = naming(vec![reading(&[], Some(1.0), 100.0, false)], 1);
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
