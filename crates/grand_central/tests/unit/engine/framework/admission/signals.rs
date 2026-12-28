use smg_worker::worker::NamedValue;

use super::*;
use crate::load::signals::SignalColumn;

const HELD_AGE: Duration = Duration::from_secs(2);

/// Ages are in milliseconds.
fn columns() -> [SignalColumn; 3] {
    let held_age = u32::try_from(HELD_AGE.as_millis()).ok();
    [
        SignalColumn::new("ahead", "tokens", 0, Some(60_000)),
        SignalColumn::new("held", "tokens", 1, held_age),
        SignalColumn::new("room", "tokens", 2, Some(60_000)),
    ]
}

/// `of_room` takes a percentage of positive `room` after clamping it to 1e-12 through 1e12.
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

fn naming(rules: Vec<LoadLimitRule>, workers: usize) -> Room {
    let mut room = room(rules, workers);
    room.admitted.name_signals(&columns());
    room
}

fn stated(name: &str, value: f64) -> NamedValue {
    NamedValue {
        name: name.into(),
        unit: "tokens".into(),
        value,
        age_ms: None,
    }
}

fn stating(room: &Room, reports: &[(usize, Vec<NamedValue>)], at: Instant) -> Arc<LoadSnapshot> {
    let reports = reports.iter().map(|(worker, values)| {
        let mut report = one_rank_load_reqs_only(1, 0.0, 0.0);
        report.sampled_at = Some(at);
        report.loads[0].values.clone_from(values);
        (room.workers[*worker].url().to_owned(), report)
    });
    LoadSnapshot::from_loads_for_test(reports.collect())
}

fn told(room: &Room) -> Vec<(f64, f64, u32)> {
    let mut load_limits = Vec::new();
    room.admitted.uses(|load_limit| {
        load_limits.push((load_limit.used, load_limit.ceiling, load_limit.workers));
    });
    load_limits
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
    let later = start + Duration::from_secs(1);
    let next = stating(&room, &[(0, values(10.0, 16.0)), first[1].clone()], later);
    room.admitted.reported(&next, &room.clock, later);
    assert_eq!(
        told(&room),
        [(32.0, 200.0, 2), (2.0, 15.0, 2), (32.0, 15.0, 2)]
    );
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

#[test]
fn a_load_limit_that_names_a_signal_counts_a_worker_under_a_fresh_value_alone() {
    let rules = vec![
        load_limit(&[(QUEUED, 1.0)], 10.0, None),
        reading(&[(QUEUED, 1.0)], Some(1.0), 100.0, None),
    ];
    let room = naming(rules, 3);
    let start = Instant::now();
    // A missing signal or wrong unit excludes the worker from the limit that needs the signal.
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
    let later = start + Duration::from_secs(1);
    let mut next = first;
    next[0].1.clear();
    let silent = stating(&room, &next, later);
    room.admitted.reported(&silent, &room.clock, later);
    assert_eq!(told(&room), [(3.0, 30.0, 3), (0.0, 0.0, 0)]);
    assert!(room.overloaded(0));
    // The age bound is inclusive. The first pass beyond it expires the value.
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
        "the report still counts, and the value has ended"
    );
}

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

#[test]
fn an_engine_whose_load_limits_name_no_signal_makes_no_cell() {
    let cells = |room: &Room| {
        let start = Instant::now();
        let reports = [(0, vec![stated("held", 30.0)])];
        room.staffed(&stating(room, &reports, start), start);
        // Drop the guard before `told` takes the same lock.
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

#[test]
fn a_worker_registered_again_at_its_address_begins_with_no_value() {
    let room = naming(vec![reading(&[], Some(1.0), 100.0, None)], 1);
    let start = Instant::now();
    let loads = stating(&room, &[(0, vec![stated("held", 30.0)])], start);
    room.staffed(&loads, start);
    assert_eq!(told(&room), [(30.0, 100.0, 1)]);
    // The new list reuses the key with no snapshot supplied.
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

#[test]
fn a_worker_with_no_record_is_vetoed_only_by_local_sends_under_known_ceilings() {
    const SENT: CostTerm = CostTerm::SentRequests;
    let cases = [
        ("load", reading(&[(QUEUED, 1.0)], None, 1.0, None), false),
        ("signal", reading(&[], Some(1.0), 1.0, None), false),
        (
            "load and sends",
            reading(&[(QUEUED, 1.0), (SENT, 1.0)], None, 1.0, None),
            true,
        ),
        (
            "signal and sends",
            reading(&[(SENT, 1.0)], Some(1.0), 1.0, None),
            true,
        ),
        (
            "sends against a signalled capacity",
            reading(&[(SENT, 1.0)], None, 1.0, Some(50)),
            false,
        ),
        ("sends", reading(&[(SENT, 1.0)], None, 1.0, None), true),
    ];
    let at = Instant::now();
    for (limit, rule, vetoed) in cases {
        let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
        let sent = Some(Arc::clone(&tally));
        let room = naming(vec![LoadLimitRule { sent, ..rule }], 1);
        room.staffed(&LoadSnapshot::default(), at);
        room.send(&tally, 0, 1, at);
        assert_eq!(room.overloaded(0), vetoed, "{limit}");
    }
}

#[test]
fn an_expired_signal_keeps_the_over_mark_across_the_uncounted_gap() {
    let room = room_of(|admitted| vec![expiring_queued_rule(admitted, 4.0)], 2);
    let snapshot = |queued: &[(usize, i32)], at: Instant| {
        let reports = queued.iter().map(|&(worker, waiting)| {
            let mut report = one_rank_load_reqs_only(waiting, 0.0, 0.0);
            report.sampled_at = Some(at);
            report.loads[0].values = vec![stated("held", 0.0)];
            (room.workers[worker].url().to_owned(), report)
        });
        LoadSnapshot::from_loads_for_test(reports.collect())
    };
    let start = Instant::now();
    let loads = snapshot(&[(0, 0), (1, 4)], start);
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
    let loads = snapshot(&[(0, 0), (1, 3)], fresh);
    room.admitted.reported(&loads, &room.clock, fresh);
    assert!(!room.overloaded(0));
    assert!(room.overloaded(1), "still over the reopen mark of two");
}

#[tokio::test]
async fn sustained_ready_burst_longer_than_max_age_keeps_signal_admission_limit_open() {
    use smg_worker::{
        common_proto::EngineLoad,
        test_support::{LoadReaders, WorkerMonitor, WorkerRegistry},
    };

    let cols = [
        SignalColumn::new("kv_tokens_capacity", "tokens", 0, Some(1_000)),
        SignalColumn::new("kv_tokens_used", "tokens", 1, Some(1_000)),
    ];
    let rule = LoadLimitRule {
        signals: [(cols[1].clone(), 1.0)].into_iter().collect(),
        capacity: Some(OwnLimit::Signal(cols[0].clone())),
        rest: 100,
        ..load_limit(&[], 1.0, None)
    };
    let mut room = room(vec![rule], 0);
    room.admitted.name_signals(&cols);
    let worker = ready_worker("grpc://burst-signal-admission:9000", MODEL);
    room.ids.push(worker_id(worker.as_ref()));
    room.workers = [Arc::clone(&worker)].into();

    let registry = Arc::new(WorkerRegistry::new());
    registry
        .register(Arc::clone(&worker))
        .expect("a free address");
    let monitor = Arc::new(WorkerMonitor::new(
        registry,
        Arc::new(LoadReaders::Aware),
        1,
        false,
        false,
    ));

    let burst_start = Instant::now();
    let t1 = burst_start + Duration::from_secs(2);
    let fresh = EngineLoad {
        running_requests: 1,
        num_used_tokens: Some(200),
        max_total_num_tokens: Some(1_000),
        age_ms: 0,
        load_only: true,
        ..EngineLoad::default()
    };
    monitor.apply_pushed_load_sent_by(&worker, 0, &fresh, t1, burst_start);
    monitor.flush_pushed_for_test();
    room.staffed(&monitor.load_snapshot(), t1);
    assert!(
        !room.overloaded(0),
        "zero-age reading 2s into a continuous burst must keep max_age_ms=1000 limit open"
    );

    let t2 = t1 + Duration::from_millis(400);
    let partial_recent = EngineLoad {
        running_requests: 1,
        age_ms: 0,
        load_only: true,
        ..EngineLoad::default()
    };
    monitor.apply_pushed_load_sent_by(&worker, 0, &partial_recent, t2, burst_start);
    monitor.flush_pushed_for_test();
    room.admitted
        .reported(&monitor.load_snapshot(), &room.clock, t2);
    assert!(
        !room.overloaded(0),
        "retained token count 400ms after being stated must stay open under max_age_ms=1000"
    );

    let t3 = t1 + Duration::from_millis(1_500);
    monitor.apply_pushed_load_sent_by(&worker, 0, &partial_recent, t3, burst_start);
    monitor.flush_pushed_for_test();
    room.admitted
        .reported(&monitor.load_snapshot(), &room.clock, t3);
    assert!(
        room.overloaded(0),
        "retained token count 1500ms after being stated must expire under max_age_ms=1000"
    );

    let t4 = t1 + Duration::from_secs(2);
    let genuinely_stale = EngineLoad {
        running_requests: 1,
        num_used_tokens: Some(200),
        max_total_num_tokens: Some(1_000),
        age_ms: 1_500,
        load_only: true,
        ..EngineLoad::default()
    };
    monitor.apply_pushed_load_sent_by(&worker, 0, &genuinely_stale, t4, burst_start);
    monitor.flush_pushed_for_test();
    room.admitted
        .reported(&monitor.load_snapshot(), &room.clock, t4);
    assert!(
        room.overloaded(0),
        "genuinely stale engine reading must still close max_age_ms=1000 limit"
    );
}
