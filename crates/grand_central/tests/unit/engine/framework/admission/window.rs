//! A load limit whose limit is each worker's own running window (`load.max_running`).

use std::collections::HashMap;

use smg_worker::{
    common_proto::EngineLoad,
    identity::basic::ConnectionMode,
    load::state::{LoadReceiver, TestFeed},
    model_card::ModelCard,
    test_support::{LoadReaders, WorkerMonitor, WorkerRegistry},
    worker::{RuntimeType, SchedulerLoadSnapshot, WorkerLoadResponse, WorkerType},
};

use super::*;
use crate::{
    document::spec::AppliedSpec,
    engine::{
        framework::admission::{
            booked::Measure,
            edges::{self, Said},
            put_out::Carried,
            Since, OVER,
        },
        records::{Live, PoolRecords},
    },
};

const RUNNING: CostTerm = CostTerm::Load(LoadField::Running);
const SENT: CostTerm = CostTerm::SentRequests;

fn worker(place: usize, window: Option<u16>) -> Arc<dyn Worker> {
    let mut made = <BasicWorkerBuilder>::new(format!("http://worker-{place}:8000"))
        .worker_type(WorkerType::Regular)
        .connection_mode(ConnectionMode::Http)
        .model(ModelCard::new(MODEL))
        .health_config(no_health_check());
    if let Some(window) = window {
        made = made.label("max_running_requests", window.to_string());
    }
    let worker = made.build();
    worker.set_status(WorkerStatus::Ready);
    Arc::new(worker)
}

fn windowed(rule: LoadLimitRule, rest: u8, stated: &[Option<u16>]) -> Room {
    windowed_under(COUNT_ONLY, rule, rest, stated)
}

const FOLLOWING: Hold = Hold {
    enforce: true,
    share: Hold::FOLLOWS,
    ..COUNT_ONLY
};

fn windowed_under(hold: Hold, rule: LoadLimitRule, rest: u8, stated: &[Option<u16>]) -> Room {
    let rule = LoadLimitRule {
        capacity: Some(OwnLimit::RunningWindow),
        rest,
        ..rule
    };
    let stated = stated.iter().enumerate();
    let workers: Arc<[_]> = stated
        .map(|(place, window)| worker(place, *window))
        .collect();
    let ids = workers.iter().map(|worker| worker_id(&**worker)).collect();
    Room {
        workers,
        ids,
        ..room_holding(hold, |_| vec![rule], 0)
    }
}

/// A snapshot at `at` of each worker's running requests and window; a window of zero states none.
fn stating(room: &Room, reports: &[(usize, i32, i32)], at: Instant) -> Arc<LoadSnapshot> {
    let reports = reports.iter().map(|&(worker, running, window)| {
        let mut report = one_rank_load_reqs_only(0, 0.0, 0.0);
        report.sampled_at = Some(at);
        report.loads[0].num_running_reqs = running;
        report.loads[0].max_running_requests = window;
        (room.workers[worker].url().to_owned(), report)
    });
    LoadSnapshot::from_loads_for_test(reports.collect())
}

fn without_window(room: &Room) -> u32 {
    let mut first = None;
    room.admitted
        .uses(|load_limit| first = first.or(Some(load_limit.without_window)));
    first.expect("a load limit of a model that was asked")
}

fn judged(room: &Room) -> Option<Judged> {
    judge(&room.load_limits, &request(-100))
}

fn member(room: &Room, worker: usize) -> Arc<Since> {
    let named = (room.ids[worker], 0);
    let member = room.admitted.member_of(&room.load_limits, 0, named);
    member.expect("a load limit counts the worker")
}

fn word(room: &Room, worker: usize) -> u64 {
    member(room, worker).load.over.load(Relaxed)
}

fn stated(room: &Room, worker: usize, rule: usize) -> ((f64, f64), f64) {
    member(room, worker).load.stated[rule].read()
}

#[test]
fn a_limit_of_sends_needs_no_report() {
    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let sends = load_limit(&[(SENT, 1.0)], 1.0, Some(&tally));
    let reports = load_limit(&[(RUNNING, 1.0)], 4.0, None);
    let room = room(vec![sends, reports], 1);
    let at = Instant::now();
    room.staffed(&LoadSnapshot::default(), at);
    assert!(
        !room.overloaded(0),
        "no record: the limit of sends judges alone"
    );
    assert_eq!(judged(&room), Some(Judged::Passed));
    room.send(&tally, 0, 1, at);
    assert!(room.overloaded(0));
    assert_eq!(judged(&room), Some(Judged::WouldHold));
}

#[test]
fn a_role_limit_applies_only_on_that_side_and_keeps_the_worker_veto() {
    let room = windowed(load_limit(&[(RUNNING, 1.0)], 1.0, None), 100, &[None, None]);
    let at = Instant::now();
    let full = stating(&room, &[(0, 8, 8), (1, 1, 8)], at);
    room.staffed(&full, at);
    let spec = AppliedSpec::unbound();
    let records = PoolRecords::new(&room.workers, &spec, &room.clock);
    let verdicts = room.admitted.verdicts(&room.load_limits, Some(-100));
    let live = Live::at(spec.engine(), &room.clock, at, Some(&full), None);
    let mut rows = Vec::new();
    for (role, expected) in [(Role::Prefill, true), (Role::Decode, false)] {
        let read = live.judged_by(role, Some(&verdicts));
        let row = records.read(&room.workers, &read, 0).expect("worker 0");
        assert_eq!(row.health.overloaded, expected);
        let (all, _) = records.write(&room.workers, &read, &mut rows);
        assert_eq!(all[0].health.overloaded, expected);
    }

    let partial = stating(&room, &[(0, 1, 8), (1, 8, 8)], at + Duration::from_secs(1));
    assert!(room.workers[0].set_overloaded(true));
    room.admitted
        .reported(&partial, &room.clock, at + Duration::from_secs(1));
    let live = Live::at(
        spec.engine(),
        &room.clock,
        at + Duration::from_secs(1),
        Some(&partial),
        None,
    );
    for role in [Role::Prefill, Role::Decode] {
        let read = live.judged_by(role, Some(&verdicts));
        let row = records.read(&room.workers, &read, 0).expect("worker 0");
        assert!(row.health.overloaded);
        let (all, _) = records.write(&room.workers, &read, &mut rows);
        assert!(all[0].health.overloaded);
    }

    assert!(room.workers[1].set_overloaded(true));
    room.admitted
        .swept(&room.clock, at + Duration::from_secs(2));
    let live = Live::at(
        spec.engine(),
        &room.clock,
        at + Duration::from_secs(2),
        Some(&partial),
        None,
    );
    for (role, expected) in [(Role::Prefill, [false, true]), (Role::Decode, [true, true])] {
        let read = live.judged_by(role, Some(&verdicts));
        let (all, _) = records.write(&room.workers, &read, &mut rows);
        assert_eq!(
            [all[0].health.overloaded, all[1].health.overloaded],
            expected
        );
    }
}

#[test]
fn a_controller_takes_over_the_report_but_the_host_still_counts_its_sends() {
    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let sends = load_limit(&[(SENT, 1.0)], 1.0, Some(&tally));
    let mixed = load_limit(&[(RUNNING, 1.0), (SENT, 1.0)], 4.0, Some(&tally));
    let room = room(vec![sends, mixed], 1);
    let at = Instant::now();
    room.staffed(&stating(&room, &[(0, 4, 8)], at), at);
    assert!(room.overloaded(0));
    assert_eq!(judged(&room), Some(Judged::WouldHold));

    room.admitted.hear_no_report();
    room.admitted.refresh(&room.clock, at);
    assert!(!room.overloaded(0));
    assert_eq!(judged(&room), Some(Judged::Passed));
    room.send(&tally, 0, 1, at);
    assert!(room.overloaded(0));
    assert_eq!(judged(&room), Some(Judged::WouldHold));
}

#[test]
fn a_controller_host_books_no_turn_on_a_pool_it_cannot_count() {
    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let prefills = load_limit(&[(SENT, 1.0)], 1.0, Some(&tally));
    let decodes = LoadLimitRule {
        role: "decode",
        pool: 1,
        ..queued_and_sent(4.0)
    };
    let room = room(vec![prefills, decodes], 2);
    let decoders = list(2, 1);
    let decode_ids: Vec<_> = decoders.iter().map(|worker| worker_id(&**worker)).collect();
    let at = Instant::now();
    room.admitted.hear_no_report();
    room.staffed(&LoadSnapshot::default(), at);
    let list = (&decoders, &*decode_ids, None);
    let none = LoadSnapshot::default();
    room.admitted
        .staffed(&room.load_limits, 1, list, Some(&none), &room.clock, at);
    let part = Part {
        tokens: 1,
        uncached: 0,
        output: 0,
    };
    assert!(room.load_limits.book(part, FIRST | DECODES));
    assert!(
        room.load_limits.book(part, FIRST | DECODES),
        "a second prefill is free"
    );
}

#[test]
fn a_worker_is_held_to_the_window_that_its_report_states() {
    let room = windowed(load_limit(&[(RUNNING, 1.0)], 1.0, None), 100, &[None]);
    let start = Instant::now();
    let told = |running, window, second| {
        let at = start + Duration::from_secs(second);
        let loads = stating(&room, &[(0, running, window)], at);
        room.admitted.reported(&loads, &room.clock, at);
        (room.first(), room.overloaded(0))
    };
    room.staffed(&stating(&room, &[(0, 7, 8)], start), start);
    assert_eq!(room.first(), (7.0, 8.0, 1));
    assert_eq!(judged(&room), Some(Judged::Passed));
    let full = ((8.0, 8.0, 1), true);
    assert_eq!(told(8, 8, 1), full, "8 running of a window of 8");
    let wider = ((8.0, 16.0, 1), false);
    assert_eq!(told(8, 16, 2), wider, "the window its report states now");
}

#[test]
fn a_headroom_is_kept_free_of_each_workers_own_window() {
    let room = windowed(load_limit(&[(RUNNING, 1.0)], 1.0, None), 75, &[None, None]);
    let start = Instant::now();
    room.staffed(&stating(&room, &[(0, 1, 8), (1, 1, 100)], start), start);
    assert_eq!(room.first(), (2.0, 81.0, 2), "6 of 8, and 75 of 100");
}

/// A window that shrinks leaves the ceiling it states now, not the rounding of the wider one.
#[test]
fn a_shrunk_window_closes_at_its_own_ceiling() {
    let room = windowed(load_limit(&[(RUNNING, 0.7)], 1.0, None), 70, &[None]);
    let start = Instant::now();
    room.staffed(&stating(&room, &[(0, 0, 16384)], start), start);
    let at = start + Duration::from_secs(1);
    room.admitted
        .reported(&stating(&room, &[(0, 1, 1)], at), &room.clock, at);
    assert_eq!(room.first(), (0.7, 0.7, 1), "70 percent of 1");
    assert!(room.overloaded(0));
}

#[test]
fn a_worker_that_states_no_window_is_warned_of_once() {
    let rule = load_limit(&[(RUNNING, 1.0)], 1.0, None);
    let room = windowed(rule, 100, &[None, Some(4)]);
    let start = Instant::now();
    let reports = [(0, 3, 0), (1, 1, 0)];
    let text = edges::tests::logged(|| {
        room.staffed(&stating(&room, &reports, start), start);
        for second in 1..4 {
            let at = start + Duration::from_secs(second);
            room.admitted
                .reported(&stating(&room, &reports, at), &room.clock, at);
            room.admitted.swept(&room.clock, at);
        }
    });
    let of_window = |line: &&str| line.contains("states no running window");
    let warned: Vec<&str> = text.lines().filter(of_window).collect();
    assert_eq!(warned.len(), 1, "one warning a worker: {text}");
    for word in [
        "WARN",
        "worker=http://worker-0:8000",
        "role=",
        "load_limit=0",
    ] {
        assert!(warned[0].contains(word), "{word}: {}", warned[0]);
    }
    assert_eq!(without_window(&room), 1, "and the gauge counts it on");
}

#[test]
fn a_worker_that_states_no_window_is_never_overloaded() {
    let room = windowed(load_limit(&[(RUNNING, 1.0)], 1.0, None), 100, &[None]);
    let start = Instant::now();
    room.staffed(&stating(&room, &[(0, 1000, 0)], start), start);
    assert_eq!(room.first(), (0.0, 0.0, 1), "counted, and in neither sum");
    assert_eq!(without_window(&room), 1);
    assert_eq!(judged(&room), Some(Judged::Passed));
    assert_eq!(word(&room, 0) & OVER, 0, "its word bears no mark");
    assert_eq!(stated(&room, 0, 0), ((1000.0, 0.0), f64::INFINITY));
}

#[test]
fn a_role_that_counts_a_worker_with_no_window_holds_nobody() {
    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let rule = load_limit(&[(RUNNING, 1.0), (SENT, 1.0)], 1.0, Some(&tally));
    let room = windowed(rule, 100, &[None, None]);
    let start = Instant::now();
    let told = |reports: &[(usize, i32, i32)], second| {
        let at = start + Duration::from_secs(second);
        room.admitted
            .reported(&stating(&room, reports, at), &room.clock, at);
        (room.first(), judged(&room))
    };
    room.staffed(&stating(&room, &[(0, 9, 4), (1, 3, 0)], start), start);
    assert_eq!(room.first(), (9.0, 4.0, 2), "the second is in neither sum");
    assert_eq!(without_window(&room), 1);
    assert_eq!(judged(&room), Some(Judged::Passed), "the second has room");
    assert_ne!(word(&room, 0) & OVER, 0, "the first stands over its own");
    assert_eq!(word(&room, 1) & OVER, 0);
    let half = ((12.0, 10.0, 2), Some(Judged::Passed));
    assert_eq!(told(&[(0, 9, 4), (1, 3, 6)], 1), half, "3 of its own 6");
    assert_eq!(without_window(&room), 0, "it states one now");
    let closed = ((15.0, 10.0, 2), Some(Judged::WouldHold));
    assert_eq!(
        told(&[(0, 9, 4), (1, 6, 6)], 2),
        closed,
        "each over its own"
    );
    let open = ((9.0, 4.0, 2), Some(Judged::Passed));
    assert_eq!(told(&[(0, 9, 4), (1, 6, 0)], 3), open);
    room.workers[1].set_status(WorkerStatus::NotReady);
    room.admitted
        .swept(&room.clock, start + Duration::from_secs(4));
    assert_eq!(room.first(), (9.0, 4.0, 1));
    assert_eq!(judged(&room), Some(Judged::WouldHold), "9 over 4");
}

/// A report's window stands over the label's at any age; one stating none leaves it.
#[test]
fn a_registration_states_the_window_where_no_report_states_one() {
    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let room = windowed(
        load_limit(&[(SENT, 1.0)], 1.0, Some(&tally)),
        100,
        &[Some(4)],
    );
    let start = Instant::now();
    let ceiling = || room.first().1;
    let told = |window, second| {
        let at = start + Duration::from_secs(second);
        let loads = stating(&room, &[(0, 0, window)], at);
        room.admitted.reported(&loads, &room.clock, at);
        ceiling()
    };
    room.staffed(&LoadSnapshot::default(), start);
    assert_eq!(
        room.first(),
        (0.0, 4.0, 1),
        "bound at its join, by no report"
    );
    for _ in 0..4 {
        room.send(&tally, 0, 10, start);
    }
    assert_eq!(judged(&room), Some(Judged::WouldHold), "4 sends of 4");
    assert_eq!(told(8, 1), 8.0, "a report's window");
    assert_eq!(told(0, 2), 4.0, "a report that states none");
    assert_eq!(told(8, 3), 8.0);
    room.admitted
        .swept(&room.clock, start + Duration::from_secs(7_200));
    assert_eq!(room.first().1, 8.0, "two hours on, the report's window");
    assert_eq!(room.first().2, 1, "counted all the while");
}

#[test]
fn a_worker_with_no_report_and_no_label_is_unbound() {
    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let room = windowed(load_limit(&[(SENT, 1.0)], 1.0, Some(&tally)), 100, &[None]);
    let start = Instant::now();
    let mut report = one_rank_load_reqs_only(0, 0.0, 0.0);
    report.loads[0].max_running_requests = 8;
    room.workers[0].record_running_window(&report);
    room.staffed(&LoadSnapshot::default(), start);
    assert_eq!((room.first(), without_window(&room)), ((0.0, 0.0, 1), 1));
    let loads = stating(&room, &[(0, 0, 8)], start);
    room.admitted.reported(&loads, &room.clock, start);
    assert_eq!((room.first(), without_window(&room)), ((0.0, 8.0, 1), 0));
}

#[test]
fn a_metric_of_the_report_leaves_a_worker_with_no_report_out() {
    let room = windowed(load_limit(&[(RUNNING, 1.0)], 1.0, None), 100, &[Some(4)]);
    let start = Instant::now();
    room.staffed(&LoadSnapshot::default(), start);
    assert_eq!(room.first(), (0.0, 0.0, 0), "no report yet");
    assert!(!room.overloaded(0), "no record, no veto");
    assert_eq!(judged(&room), Some(Judged::Passed));
    let at = start + Duration::from_secs(1);
    room.admitted
        .reported(&stating(&room, &[(0, 1, 0)], at), &room.clock, at);
    assert_eq!(room.first(), (1.0, 4.0, 1), "the label, beside its report");
}

#[test]
fn a_worker_with_no_window_is_no_measure_and_every_part_fits_it() {
    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let terms = [(RUNNING, 1.0), (CostTerm::SentTokens, 1.0)];
    let rule = load_limit(&terms, 1.0, Some(&tally));
    let room = windowed_under(measure::sizing(COUNT_ONLY), rule, 100, &[None, None]);
    room.load_limits.waits(true);
    let start = Instant::now();
    let mut said = [Said::default()];
    let mut turns = |room: &Room| {
        let mut turns = Vec::new();
        room.load_limits
            .edges(&mut said, |_, edge| turns.push(edge));
        turns
    };
    let of = |tokens| Part {
        tokens,
        uncached: 0,
        output: 0,
    };
    let large = of(u32::MAX);
    room.staffed(&stating(&room, &[(0, 4, 4), (1, 3, 6)], start), start);
    assert_eq!(room.load_limits.measure(0).room, 3.0, "the second's 3 of 6");
    assert!(room.load_limits.fits(of(3), FIRST), "its room");
    assert!(!room.load_limits.fits(of(4), FIRST), "one token over it");
    let at = start + Duration::from_secs(1);
    room.admitted.reported(
        &stating(&room, &[(0, 12, 4), (1, 3, 6)], at),
        &room.clock,
        at,
    );
    assert!(turns(&room).is_empty(), "12 over its own 4: no line");
    let at = at + Duration::from_secs(1);
    room.admitted.reported(
        &stating(&room, &[(0, 12, 4), (1, 3, 0)], at),
        &room.clock,
        at,
    );
    assert_eq!(room.load_limits.measure(0), Measure::NONE);
    assert!(room.load_limits.fits(large, FIRST), "no window sizes it");
    assert!(turns(&room).is_empty());
}

#[test]
fn a_share_bounds_nothing_on_a_worker_with_no_window() {
    let start = Instant::now();
    let part = Part::of(&request(-100));
    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let following = |window: Option<u16>| {
        let rule = load_limit(&[(RUNNING, 1.0), (SENT, 1.0)], 1.0, Some(&tally));
        let room = windowed_under(FOLLOWING, rule, 100, &[window]);
        room.staffed(&stating(&room, &[(0, 0, 0)], start), start);
        assert!(room.admitted.awaits_hosts(), "no count is stated");
        room
    };
    let passes = |room: &Room, seed: u64| room.load_limits.open() && room.pick(seed, 0, part);

    let open = following(None);
    assert_eq!((open.first(), without_window(&open)), ((0.0, 0.0, 1), 1));
    assert!(passes(&open, 0));
    assert!(!passes(&open, 1), "the gateway still awaits the count");
    assert_eq!(word(&open, 0) & OVER, 0);
    open.admitted.turn(|| 4, &open.clock, start);
    open.admitted.swept(&open.clock, start);
    assert!((1..100).all(|seed| passes(&open, seed)));
    assert_eq!(word(&open, 0) & OVER, 0);

    let bound = following(Some(4));
    assert_eq!(bound.first(), (0.0, 4.0, 1));
    assert!(passes(&bound, 0), "one request before a first count");
    assert!(!passes(&bound, 1), "and no second: {:#b}", word(&bound, 0));
    bound.admitted.turn(|| 1, &bound.clock, start);
    bound.admitted.swept(&bound.clock, start);
    let more = (1..5).filter(|seed| passes(&bound, *seed)).count();
    assert_eq!(more, 3, "the window");
}

#[test]
fn losing_the_window_clears_a_mark_even_before_the_first_host_count() {
    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let rule = load_limit(&[(RUNNING, 1.0), (SENT, 1.0)], 1.0, Some(&tally));
    let room = windowed_under(FOLLOWING, rule, 100, &[None]);
    let start = Instant::now();
    room.staffed(&stating(&room, &[(0, 0, 1)], start), start);
    assert!(room.pick(1, 0, Part::of(&request(-100))));
    assert_ne!(word(&room, 0) & OVER, 0);
    let at = start + Duration::from_secs(1);
    room.admitted
        .reported(&stating(&room, &[(0, 1, 0)], at), &room.clock, at);
    assert_eq!(without_window(&room), 1);
    assert_eq!(word(&room, 0) & OVER, 0);
}

#[test]
fn a_load_limit_with_no_window_asks_no_victim_of_an_arrival() {
    let start = Instant::now();
    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let hold = Hold {
        share: Hold::FOLLOWS,
        ..look::putting_out()
    };
    let terms = [(RUNNING, 1.0), (SENT, 1.0)];
    let full = LoadLimitRule {
        reopen: 100,
        ..load_limit(&terms, 4.0, Some(&tally))
    };
    let open = LoadLimitRule {
        capacity: Some(OwnLimit::RunningWindow),
        ..load_limit(&terms, 1.0, Some(&tally))
    };
    let workers: Arc<[_]> = [worker(0, None)].into();
    let ids = workers.iter().map(|worker| worker_id(&**worker)).collect();
    let room = Room {
        workers,
        ids,
        ..room_holding(hold, |_| vec![full, open], 0)
    };
    room.staffed(&stating(&room, &[(0, 3, 0)], start), start);
    assert!(room.admitted.awaits_hosts(), "no count is stated");
    assert_eq!(stated(&room, 0, 0), ((3.0, 0.0), 4.0), "three of four");
    assert_eq!(stated(&room, 0, 1).1, f64::INFINITY, "three of no window");

    let part = Part::of(&request(-100));
    let target = Target {
        id: room.ids[0],
        ..Target::default()
    };
    assert!(room.pick(1, 0, part), "the fourth of four");
    let listed = (part, FIRST, -50);
    let listed = room
        .admitted
        .list_placed(&room.load_limits, listed, &target, Carried::default());
    assert!(listed.is_some(), "listed");
    assert_ne!(word(&room, 0) & OVER, 0, "over the first's mark");
    assert_eq!(room.load_limits.put_out(0, None), Some(-50));
    let list = room.load_limits.put_out_list().expect("a right is stated");
    assert_eq!(list.held(), (1, 0));
}

/// A report of `dp_rank_count` declared ranks carrying `(running, max_running_requests)` per
/// listed rank, sampled at `at`.
fn ranked_report(dp_rank_count: i32, ranks: &[(i32, i32)], at: Instant) -> WorkerLoadResponse {
    let loads = ranks
        .iter()
        .enumerate()
        .map(|(dp_rank, &(running, window))| SchedulerLoadSnapshot {
            dp_rank: dp_rank as i32,
            num_running_reqs: running,
            max_running_requests: window,
            sampled_at: Some(at),
            ..Default::default()
        })
        .collect();
    WorkerLoadResponse {
        dp_rank_count,
        loads,
        sampled_at: Some(at),
        ..Default::default()
    }
}

fn feed_pair() -> (TestFeed, LoadReceiver) {
    let mut rx = None;
    let feed = TestFeed::attached_to(|channel| rx = channel);
    (feed, rx.expect("feed receiver"))
}

fn publish_reports(
    feed: &TestFeed,
    rx: &LoadReceiver,
    reports: impl IntoIterator<Item = (String, WorkerLoadResponse)>,
) -> Arc<LoadSnapshot> {
    let map: HashMap<String, WorkerLoadResponse> = reports.into_iter().collect();
    feed.publish(&map);
    rx.borrow().clone()
}

#[test]
fn a_partial_report_keeps_the_last_complete_window_or_registration_label() {
    let room = windowed(
        load_limit(&[(RUNNING, 1.0)], 1.0, None),
        100,
        &[None, Some(256)],
    );
    let start = Instant::now();
    let (feed, rx) = feed_pair();
    let snap = |first, second| {
        publish_reports(
            &feed,
            &rx,
            [
                (room.workers[0].url().to_owned(), first),
                (room.workers[1].url().to_owned(), second),
            ],
        )
    };

    let w0_full = ranked_report(4, &[(20, 64); 4], start);
    let w1_partial = ranked_report(4, &[(100, 64)], start);
    room.staffed(&snap(w0_full, w1_partial), start);
    assert_eq!(room.first(), (180.0, 512.0, 2));
    assert!(!room.overloaded(0));
    assert!(
        !room.overloaded(1),
        "partial report must not shrink label window"
    );
    assert_eq!(judged(&room), Some(Judged::Passed));

    let t1 = start + Duration::from_secs(1);
    let w0_partial = ranked_report(4, &[(100, 64)], t1);
    let w1_full = ranked_report(4, &[(25, 64); 4], t1);
    room.admitted
        .reported(&snap(w0_partial, w1_full), &room.clock, t1);
    assert_eq!(room.first(), (200.0, 512.0, 2));
    assert!(
        !room.overloaded(0),
        "partial report must keep last whole window"
    );
    assert_eq!(judged(&room), Some(Judged::Passed));

    let t2 = start + Duration::from_secs(2);
    let w0_mixed = ranked_report(4, &[(20, 64), (20, 64), (20, 64), (20, 0)], t2);
    let w1_neg = ranked_report(4, &[(25, 64), (25, 64), (25, 64), (25, -1)], t2);
    room.admitted
        .reported(&snap(w0_mixed, w1_neg), &room.clock, t2);
    assert_eq!(
        room.first(),
        (180.0, 512.0, 2),
        "mixed known/unknown windows must preserve previous complete windows"
    );

    let t3 = start + Duration::from_secs(3);
    let w0_wider = ranked_report(4, &[(20, 80); 4], t3);
    let w1_same = ranked_report(4, &[(25, 64); 4], t3);
    room.admitted
        .reported(&snap(w0_wider, w1_same), &room.clock, t3);
    assert_eq!(room.first(), (180.0, 576.0, 2));

    let t4 = start + Duration::from_secs(4);
    let w0_none = ranked_report(4, &[(20, 0); 4], t4);
    let w1_none = ranked_report(4, &[(25, 0); 4], t4);
    room.admitted
        .reported(&snap(w0_none, w1_none), &room.clock, t4);
    assert_eq!(room.first(), (100.0, 256.0, 2));
    assert_eq!(without_window(&room), 1);
}

#[test]
fn a_width_change_updates_the_window_only_when_complete() {
    let room = windowed(load_limit(&[(RUNNING, 1.0)], 1.0, None), 100, &[None]);
    let start = Instant::now();
    let (feed, rx) = feed_pair();
    let report = |resp| publish_reports(&feed, &rx, [(room.workers[0].url().to_owned(), resp)]);

    room.staffed(&report(ranked_report(4, &[(10, 64); 4], start)), start);
    assert_eq!(room.first(), (40.0, 256.0, 1));

    let t1 = start + Duration::from_secs(1);
    room.admitted.reported(
        &report(ranked_report(2, &[(10, 64); 2], t1)),
        &room.clock,
        t1,
    );
    assert_eq!(room.first(), (20.0, 128.0, 1));

    let t2 = start + Duration::from_secs(2);
    room.admitted.reported(
        &report(ranked_report(4, &[(10, 64); 3], t2)),
        &room.clock,
        t2,
    );
    assert_eq!(room.first(), (30.0, 128.0, 1));

    let t3 = start + Duration::from_secs(3);
    room.admitted.reported(
        &report(ranked_report(4, &[(10, 64); 4], t3)),
        &room.clock,
        t3,
    );
    assert_eq!(room.first(), (40.0, 256.0, 1));
}

#[test]
fn a_kept_window_stays_in_force_across_partial_reports_at_any_age() {
    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let room = windowed(
        load_limit(&[(SENT, 1.0)], 1.0, Some(&tally)),
        100,
        &[Some(64)],
    );
    let start = Instant::now();
    let t10 = start + Duration::from_secs(10);
    let later = start + Duration::from_secs(7_200);
    let (feed, rx) = feed_pair();
    let report = |resp| publish_reports(&feed, &rx, [(room.workers[0].url().to_owned(), resp)]);

    room.staffed(&report(ranked_report(4, &[(10, 64); 4], start)), start);
    assert_eq!(room.first(), (0.0, 256.0, 1));

    // Partial reports keep the last complete window without adding any report age deadline.
    room.admitted.reported(
        &report(ranked_report(4, &[(10, 64)], t10)),
        &room.clock,
        t10,
    );
    assert_eq!(room.first(), (0.0, 256.0, 1));
    assert_eq!(room.admitted.valid_through.load(Relaxed), u64::MAX);

    room.admitted.swept(&room.clock, later);
    assert_eq!(
        room.first(),
        (0.0, 256.0, 1),
        "retained complete window stays in force at any age"
    );
}

#[test]
fn a_starting_record_clears_the_retained_window_across_partial_reports() {
    let room = windowed(load_limit(&[(RUNNING, 1.0)], 1.0, None), 100, &[Some(64)]);
    let start = Instant::now();
    let (feed, rx) = feed_pair();
    let url = room.workers[0].url().to_owned();

    let first = publish_reports(
        &feed,
        &rx,
        [(url.clone(), ranked_report(4, &[(10, 64); 4], start))],
    );
    room.staffed(&first, start);
    assert_eq!(room.first(), (40.0, 256.0, 1));

    // A starting record (after restart or NotReady -> Ready) clears the retained window.
    let t1 = start + Duration::from_secs(1);
    feed.publish_with_starting(&HashMap::new(), &[url.as_str()]);
    let starting = rx.borrow().clone();
    room.admitted.reported(&starting, &room.clock, t1);
    assert_eq!(
        room.first(),
        (0.0, 64.0, 1),
        "starting record must fall back to the registration label"
    );

    // A partial report after the start must keep the label rather than restoring 256.
    let t2 = start + Duration::from_secs(2);
    let partial = publish_reports(&feed, &rx, [(url, ranked_report(4, &[(10, 64)], t2))]);
    room.admitted.reported(&partial, &room.clock, t2);
    assert_eq!(
        room.first(),
        (10.0, 64.0, 1),
        "partial report after start must keep the registration label"
    );
}

#[tokio::test]
async fn a_coalesced_complete_report_before_a_partial_report_updates_the_window() {
    let registry = Arc::new(WorkerRegistry::new());
    let built = <BasicWorkerBuilder>::new("grpc://coalesce:8000")
        .model(ModelCard::new(MODEL))
        .connection_mode(ConnectionMode::Grpc)
        .health_config(no_health_check())
        .build();
    let worker: Arc<dyn Worker> = Arc::new(built);
    registry.register(Arc::clone(&worker)).expect("registered");
    let monitor = Arc::new(WorkerMonitor::new(
        Arc::clone(&registry),
        Arc::new(LoadReaders::Aware),
        3600,
        false,
        false,
    ));
    monitor.start_event_loop();
    let (_, t0) = monitor.load_snapshot().report_for(&worker).expect("start");
    let rule = LoadLimitRule {
        capacity: Some(OwnLimit::RunningWindow),
        rest: 100,
        ..load_limit(&[(RUNNING, 1.0)], 1.0, None)
    };
    let mut room = room(vec![rule], 0);
    room.workers = [Arc::clone(&worker)].into();
    room.ids.push(worker_id(worker.as_ref()));

    // Complete 2-rank report: 128 + 128 = 256.
    let wide = EngineLoad {
        running_requests: 10,
        max_running_requests: 128,
        dp_rank_count: Some(2),
        ..EngineLoad::default()
    };
    monitor.apply_pushed_load(&worker, 0, &wide, t0);
    monitor.apply_pushed_load(&worker, 1, &wide, t0);
    monitor.flush_pushed_for_test();
    room.staffed(&monitor.load_snapshot(), t0);
    assert_eq!(room.first(), (20.0, 256.0, 1));

    // Complete shrink to 64 + 64 = 128, NOT delivered to admission (coalesced in watch channel).
    let t1 = t0 + Duration::from_secs(1);
    let narrow = EngineLoad {
        running_requests: 10,
        max_running_requests: 64,
        dp_rank_count: Some(2),
        ..EngineLoad::default()
    };
    monitor.apply_pushed_load(&worker, 0, &narrow, t1);
    monitor.apply_pushed_load(&worker, 1, &narrow, t1);
    monitor.flush_pushed_for_test();

    // Partial 2-of-4 report delivered to admission after the missed shrink.
    let t2 = t0 + Duration::from_secs(2);
    let partial = EngineLoad {
        running_requests: 15,
        max_running_requests: 64,
        dp_rank_count: Some(4),
        ..EngineLoad::default()
    };
    monitor.apply_pushed_load(&worker, 0, &partial, t2);
    monitor.flush_pushed_for_test();
    room.admitted
        .reported(&monitor.load_snapshot(), &room.clock, t2);
    assert_eq!(
        room.first().1,
        128.0,
        "missed complete shrink must still be observed through the snapshot"
    );
    monitor.stop().await;
}

#[tokio::test]
async fn a_mixed_window_push_after_a_remap_union_does_not_falsely_overload() {
    let registry = Arc::new(WorkerRegistry::new());
    let built = <BasicWorkerBuilder>::new("grpc://remap-mixed-window:8000")
        .model(ModelCard::new(MODEL))
        .connection_mode(ConnectionMode::Grpc)
        .runtime_type(RuntimeType::Vllm)
        .health_config(no_health_check())
        .build();
    let worker: Arc<dyn Worker> = Arc::new(built);
    registry.register(Arc::clone(&worker)).expect("registered");
    let monitor = Arc::new(WorkerMonitor::new(
        Arc::clone(&registry),
        Arc::new(LoadReaders::Aware),
        3600,
        false,
        false,
    ));
    monitor.start_event_loop();
    let (_, t0) = monitor.load_snapshot().report_for(&worker).expect("start");
    let rule = LoadLimitRule {
        capacity: Some(OwnLimit::RunningWindow),
        rest: 100,
        ..load_limit(&[(RUNNING, 1.0)], 1.0, None)
    };
    let mut room = room(vec![rule], 0);
    room.workers = [Arc::clone(&worker)].into();
    room.ids.push(worker_id(worker.as_ref()));

    let pushed = |running, window| EngineLoad {
        running_requests: running,
        max_running_requests: window,
        dp_rank_count: Some(2),
        ..EngineLoad::default()
    };
    for rank in [2, 3] {
        monitor.apply_pushed_load(&worker, rank, &pushed(40, 64), t0);
    }
    monitor.flush_pushed_for_test();
    room.staffed(&monitor.load_snapshot(), t0);
    assert_eq!(room.first(), (80.0, 128.0, 1));
    assert_eq!(judged(&room), Some(Judged::Passed));

    let t1 = t0 + Duration::from_secs(1);
    for rank in [0, 1] {
        monitor.apply_pushed_load(&worker, rank, &pushed(40, 64), t1);
    }
    monitor.flush_pushed_for_test();
    room.admitted
        .reported(&monitor.load_snapshot(), &room.clock, t1);
    assert_eq!(room.first(), (160.0, 256.0, 1));
    assert_eq!(judged(&room), Some(Judged::Passed));

    let t2 = t0 + Duration::from_secs(2);
    monitor.apply_pushed_load(&worker, 0, &pushed(40, 0), t2);
    monitor.flush_pushed_for_test();
    room.admitted
        .reported(&monitor.load_snapshot(), &room.clock, t2);
    assert_eq!(
        room.first(),
        (80.0, 128.0, 1),
        "mixed-window remap union must exclude superseded ranks when using pre-remap 128 window"
    );
    assert_eq!(
        judged(&room),
        Some(Judged::Passed),
        "replacement ranks' 80 running requests must not trigger overload against 128 slots"
    );
    monitor.stop().await;
}

#[test]
fn an_overload_vetoed_healthy_worker_still_warns_of_no_window() {
    let rule = load_limit(&[(RUNNING, 1.0)], 1.0, None);
    let room = windowed(rule, 100, &[None, Some(4)]);
    let start = Instant::now();
    assert!(room.workers[0].set_overloaded(true));
    let reports = [(0, 1, 0), (1, 1, 0)];
    let text = edges::tests::logged(|| {
        room.staffed(&stating(&room, &reports, start), start);
    });
    let of_window = |line: &&str| line.contains("states no running window");
    let warned: Vec<&str> = text.lines().filter(of_window).collect();
    assert_eq!(
        warned.len(),
        1,
        "healthy vetoed worker must still warn of missing running window: {text}"
    );
    assert!(warned[0].contains("worker=http://worker-0:8000"));
}
