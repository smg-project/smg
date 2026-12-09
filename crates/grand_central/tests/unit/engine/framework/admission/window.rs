//! The cases of a load limit whose limit is each worker's own running
//! window (`load.max_running`): where a window is read, what a role reads
//! while a counted worker states none, and what each reader of a ceiling
//! answers in that state with no test of its own.

use smg_worker::{identity::basic::ConnectionMode, model_card::ModelCard, worker::WorkerType};

use super::*;
use crate::engine::framework::admission::{
    booked::Measure,
    edges::{Edge, Said},
    BandTerms,
};

const RUNNING: CostTerm = CostTerm::Load(LoadField::Running);
const SENT: CostTerm = CostTerm::SentRequests;

/// A ready worker at `place` whose registration states the running window
/// `window` by its label, where it states one.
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

/// A room under `rule` with the running window as its limit, at the
/// percent `rest` of each window. Its workers state the windows `stated`
/// by their registration.
fn windowed(rule: LoadLimitRule, rest: u8, stated: &[Option<u16>]) -> Room {
    windowed_under(COUNT_ONLY, rule, rest, stated)
}

/// The words of a hold under `enforce` whose part follows the count of
/// hosts: the share word reads 0 until the engine's first count.
const FOLLOWING: Hold = Hold {
    enforce: true,
    share: Hold::FOLLOWS,
    ..COUNT_ONLY
};

/// [`windowed`], under the words `hold` of its admission.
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

/// A snapshot in which each worker of `reports` states the requests it
/// runs and its running window, sampled at `at`. A window of zero states
/// none.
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

/// How a request of a held band is judged in `room`.
fn judged(room: &Room) -> Option<Judged> {
    judge(&room.load_limits, &request(-100))
}

#[test]
fn a_worker_is_held_to_the_window_that_its_report_states() {
    let room = windowed(load_limit(&[(RUNNING, 1.0)], 1.0, None), 100, &[None]);
    let start = Instant::now();
    let told = |running, window, second| {
        let at = start + Duration::from_secs(second);
        let loads = stating(&room, &[(0, running, window)], at);
        room.admitted.reported(&loads, &room.clock, at);
        (room.first(), judged(&room))
    };
    room.staffed(&stating(&room, &[(0, 7, 8)], start), start);
    assert_eq!(room.first(), (7.0, 8.0, 1));
    assert_eq!(judged(&room), Some(Judged::Passed));
    let full = ((8.0, 8.0, 1), Some(Judged::WouldHold));
    assert_eq!(told(8, 8, 1), full, "8 running of a window of 8");
    // A report that states a new window moves the limit at that report:
    // 8 of 16 stands at the reopen mark of these cases, a half.
    let wider = ((8.0, 16.0, 1), Some(Judged::Passed));
    assert_eq!(told(8, 16, 2), wider, "the window its report states now");
}

#[test]
fn a_headroom_is_kept_free_of_each_workers_own_window() {
    let room = windowed(load_limit(&[(RUNNING, 1.0)], 1.0, None), 75, &[None, None]);
    let start = Instant::now();
    room.staffed(&stating(&room, &[(0, 1, 8), (1, 1, 100)], start), start);
    assert_eq!(room.first(), (2.0, 81.0, 2), "6 of 8, and 75 of 100");
}

#[test]
fn a_worker_that_states_no_window_is_never_overloaded() {
    let room = windowed(load_limit(&[(RUNNING, 1.0)], 1.0, None), 100, &[None]);
    let start = Instant::now();
    room.staffed(&stating(&room, &[(0, 1000, 0)], start), start);
    assert_eq!(room.first(), (1000.0, f64::INFINITY, 1), "counted, unbound");
    assert_eq!(judged(&room), Some(Judged::Passed));
}

/// Ahead of the test of each worker by itself, a load limit judges its
/// role's sum. A role that counts a worker with no window holds nobody,
/// whatever its other workers hold: the judge passes the request, and the
/// profile places it as it places any other.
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
    // The first worker runs more than its window, and the second states
    // none.
    room.staffed(&stating(&room, &[(0, 9, 4), (1, 3, 0)], start), start);
    assert_eq!(room.first(), (12.0, f64::INFINITY, 2));
    assert_eq!(judged(&room), Some(Judged::Passed), "the role stands open");
    // The second states a window: the role's ceiling is the two windows.
    let closed = ((12.0, 10.0, 2), Some(Judged::WouldHold));
    assert_eq!(told(&[(1, 3, 6)], 1), closed, "12 over 4 and 6");
    // It states none again: the crossing clears with no fall of the use.
    let open = ((12.0, f64::INFINITY, 2), Some(Judged::Passed));
    assert_eq!(told(&[(1, 3, 0)], 2), open);
    // It leaves the sums: the first worker's window is the ceiling.
    room.workers[1].set_status(WorkerStatus::NotReady);
    room.admitted
        .swept(&room.clock, start + Duration::from_secs(3));
    assert_eq!(room.first(), (9.0, 4.0, 1));
    assert_eq!(judged(&room), Some(Judged::WouldHold), "9 over 4");
}

/// A worker's registration states its window by a label, with no age: the
/// worker is bound from its join, ahead of its first report. A fresh
/// report's window stands over the label's. A report that states none, and
/// one that grew stale, leave the label's.
#[test]
fn a_registration_states_the_window_where_no_fresh_report_states_one() {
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
    assert_eq!(told(8, 1), 8.0, "a fresh report's window");
    assert_eq!(told(0, 2), 4.0, "a report that states none");
    assert_eq!(told(8, 3), 8.0);
    let stale = start + Duration::from_secs(4) + MAX_AGE;
    room.admitted.swept(&room.clock, stale);
    assert_eq!(room.first().1, 4.0, "a report that grew stale");
    assert_eq!(room.first().2, 1, "counted all the while");
}

/// A worker that states no window in either place is counted and unbound
/// while its report is stale too, under a limit whose metrics read no
/// report.
#[test]
fn a_stale_report_leaves_a_worker_with_no_label_unbound() {
    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let room = windowed(load_limit(&[(SENT, 1.0)], 1.0, Some(&tally)), 100, &[None]);
    let start = Instant::now();
    room.staffed(&stating(&room, &[(0, 0, 8)], start), start);
    assert_eq!(room.first(), (0.0, 8.0, 1));
    room.admitted
        .swept(&room.clock, start + Duration::from_secs(1) + MAX_AGE);
    assert_eq!(room.first(), (0.0, f64::INFINITY, 1));
}

/// Under a limit whose metrics read the report, a worker with no fresh
/// report is left out, as under every such limit: its label binds nobody
/// there, since the load to hold against it is unknown.
#[test]
fn a_metric_of_the_report_leaves_a_worker_with_no_fresh_report_out() {
    let room = windowed(load_limit(&[(RUNNING, 1.0)], 1.0, None), 100, &[Some(4)]);
    let start = Instant::now();
    room.staffed(&LoadSnapshot::default(), start);
    assert_eq!(room.first(), (0.0, 0.0, 0), "no report yet");
    assert_eq!(judged(&room), Some(Judged::WouldHold), "it counts nobody");
    let at = start + Duration::from_secs(1);
    room.admitted
        .reported(&stating(&room, &[(0, 1, 0)], at), &room.clock, at);
    assert_eq!(room.first(), (1.0, 4.0, 1), "the label, beside its report");
    room.admitted
        .swept(&room.clock, at + Duration::from_secs(1) + MAX_AGE);
    assert_eq!(room.first(), (0.0, 0.0, 0), "the report grew stale");
}

/// The role's ceiling through each turn of a part that no ceiling binds.
/// The ceilings of the bound parts are kept beside the infinity that
/// stands, and stand again, whole, behind the last such part.
#[test]
fn the_sums_keep_the_bound_ceilings_while_a_part_states_none() {
    let room = windowed(load_limit(&[(RUNNING, 1.0)], 1.0, None), 100, &[]);
    let sums = &room.load_limits.sums[0];
    let unbound = |used| Some((used, f64::INFINITY, 0.0));
    let (mut first, mut second, mut third) = (None, None, None);
    sums.restated(&mut first, Some((1.0, 4.5, 0.0)));
    sums.restated(&mut second, unbound(2.0));
    assert_eq!(sums.whole(), (3.0, f64::INFINITY), "its first such part");
    // A bound part moves and a second unbound one joins.
    sums.restated(&mut first, Some((1.0, 6.5, 0.0)));
    sums.restated(&mut third, unbound(0.0));
    // One states a window, and one stays as it is.
    sums.restated(&mut second, Some((2.0, 8.0, 0.0)));
    sums.restated(&mut third, unbound(4.0));
    assert_eq!(sums.whole(), (7.0, f64::INFINITY), "one is left");
    sums.restated(&mut third, None);
    assert_eq!(sums.whole(), (3.0, 14.5), "6.5 and 8, kept meanwhile");
    // The last counted worker leaves unbound: nothing is left.
    sums.restated(&mut first, None);
    sums.restated(&mut second, unbound(2.0));
    sums.restated(&mut second, None);
    assert_eq!(sums.whole(), (0.0, 0.0));
    assert_eq!(sums.workers.load(Relaxed), 0);
}

/// The last worker with no window leaves, by two writes: the ceiling falls
/// from infinity to the bound workers' own. A reader between the two reads
/// the pair that stood, the use and the ceiling of one restate.
#[test]
fn a_read_inside_a_restate_that_binds_the_role_reads_the_pair_that_stood() {
    let room = windowed(load_limit(&[(RUNNING, 1.0)], 1.0, None), 100, &[]);
    let sums = &room.load_limits.sums[0];
    let mut unbound = None;
    sums.restated(&mut None, Some((9.0, 10.0, 0.0)));
    sums.restated(&mut unbound, Some((5.0, f64::INFINITY, 0.0)));
    let seen = Rc::new(RefCell::new(Vec::new()));
    let (inside, reader) = (Rc::clone(&seen), Arc::clone(&room.load_limits));
    between(move || inside.borrow_mut().push(reader.sums[0].whole()));
    sums.restated(&mut unbound, None);
    drop(BETWEEN.with(RefCell::take));
    assert_eq!(*seen.borrow(), [(14.0, f64::INFINITY)]);
    assert_eq!(sums.whole(), (9.0, 10.0));
}

/// The readers of a ceiling beside the judge, under a role that stands
/// open. A pass of `best-fit` takes no measure of such a load limit: every
/// part fits it. A crossing that an unbound worker ends is told as a
/// clearing, with the ceiling that stands.
#[test]
fn an_open_role_is_no_measure_and_its_clearing_states_infinity() {
    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let rule = load_limit(&[(RUNNING, 1.0), (SENT, 1.0)], 1.0, Some(&tally));
    let room = windowed(rule, 100, &[None, None]);
    let start = Instant::now();
    let mut said = [Said::default()];
    let mut turns = |room: &Room| {
        let mut turns = Vec::new();
        room.load_limits
            .edges(&mut said, |_, edge| turns.push(edge));
        turns
    };
    room.staffed(&stating(&room, &[(0, 4, 4), (1, 3, 6)], start), start);
    assert!(turns(&room).is_empty(), "7 of 10");
    assert_ne!(room.load_limits.measure(0), Measure::NONE);
    let at = start + Duration::from_secs(1);
    room.admitted
        .reported(&stating(&room, &[(0, 12, 4)], at), &room.clock, at);
    assert_eq!(turns(&room), [Edge::Crossed(15.0, 10.0)]);
    let at = at + Duration::from_secs(1);
    room.admitted
        .reported(&stating(&room, &[(1, 3, 0)], at), &room.clock, at);
    assert_eq!(room.load_limits.measure(0), Measure::NONE);
    assert_eq!(turns(&room), [Edge::Cleared(15.0, f64::INFINITY)]);
}

/// A load limit that no ceiling binds bounds no share either. Under a hold
/// that follows the count of hosts the share word reads 0 until the first
/// count, and a load limit then books one part at a time: so it does over a
/// window of 4, and the whole window from the first count on. Over a worker
/// that states no window the share's side is zero times infinity, no
/// number, and the load limit books every part: the first and the
/// hundredth. A load that is no number refuses under a share still.
#[test]
fn a_share_bounds_nothing_under_a_ceiling_of_infinity() {
    let start = Instant::now();
    let part = Part::of(&request(-100));
    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let following = |load: CostTerm, window: Option<u16>| {
        let rule = load_limit(&[(load, 1.0), (SENT, 1.0)], 1.0, Some(&tally));
        windowed_under(FOLLOWING, rule, 100, &[window])
    };
    let books = |room: &Room| room.load_limits.book(part, FIRST);

    let open = following(RUNNING, None);
    open.staffed(&stating(&open, &[(0, 0, 0)], start), start);
    assert!(open.admitted.awaits_hosts(), "no count is stated");
    assert_eq!(open.first(), (0.0, f64::INFINITY, 1));
    assert!(
        (0..100).all(|_| books(&open)),
        "the first and the hundredth"
    );

    let bound = following(RUNNING, Some(4));
    bound.staffed(&stating(&bound, &[(0, 0, 0)], start), start);
    assert_eq!(bound.first(), (0.0, 4.0, 1));
    assert!(books(&bound) && !books(&bound), "one part, and no second");
    bound.admitted.turn(|| 1, &bound.clock, start);
    assert_eq!((0..4).filter(|_| books(&bound)).count(), 3, "the window");

    // A use that is no number refuses still: the room's own test says no,
    // under a ceiling of infinity as under any. No report states such a
    // use: a row holds whole numbers, a ratio that is no number is rounded
    // to no permille, and a signal's value is finite by rule. So the case
    // states one to the sums by hand.
    let unsaid = following(RUNNING, None);
    unsaid.staffed(&stating(&unsaid, &[(0, 0, 0)], start), start);
    let sums = &unsaid.load_limits.sums[0];
    sums.restated(&mut None, Some((f64::NAN, f64::INFINITY, 0.0)));
    let (used, ceiling, _) = unsaid.first();
    assert!(used.is_nan() && ceiling == f64::INFINITY);
    assert!(!books(&unsaid), "a use that is no number");
}

/// The look for a request to put out lacks by the booking's tests
/// ([`LoadLimits::put_out`]): a load limit that no ceiling binds lacks
/// nothing there either. Two load limits stand here under a hold that
/// follows the count of hosts, ahead of the first count. One holds four
/// requests a worker, and the report states four. The other holds the
/// worker's own running window, and the worker states none. An arrival
/// lacks one request of the first, and a listed request serves it: the
/// open load limit, whose share's side is zero times infinity, asks no
/// victim of any size.
#[test]
fn an_open_load_limit_asks_no_victim_of_an_arrival() {
    let start = Instant::now();
    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    // Two entries, the higher first: its bands may put a request out.
    let entries = [(0, 99), (-100, -1)].map(|bands| BandTerms {
        bands,
        ..BandTerms::default()
    });
    let hold = Hold {
        entries: BandEntries::of(entries).putting_out([true, false]),
        ..FOLLOWING
    };
    let terms = [(RUNNING, 1.0), (SENT, 1.0)];
    let full = load_limit(&terms, 4.0, Some(&tally));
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
    room.staffed(&stating(&room, &[(0, 4, 0)], start), start);
    assert!(room.admitted.awaits_hosts(), "no count is stated");
    let sums = &room.load_limits.sums;
    assert_eq!(sums[0].whole(), (4.0, 4.0), "four of four");
    assert_eq!(sums[1].whole(), (4.0, f64::INFINITY), "four of no window");

    let part = Part::of(&request(-100));
    let list = room.load_limits.put_out_list().expect("a right is stated");
    assert!(list.list(part, FIRST, -50).is_some(), "listed");
    assert_eq!(room.load_limits.put_out(part, FIRST, 0), Some(-50));
    assert_eq!(list.held(), (1, 0));
}
