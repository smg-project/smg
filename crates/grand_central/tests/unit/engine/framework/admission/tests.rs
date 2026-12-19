//! Admission load limits, covering use and ceiling after each of the four
//! events, the latch, judgments for held bands and the counts.

use std::{
    cell::RefCell,
    cmp::Reverse,
    rc::Rc,
    sync::{atomic::Ordering::Relaxed, Arc},
    thread,
    time::{Duration, Instant},
};

use smg_worker::{
    identity::{basic::Worker, builder::BasicWorkerBuilder},
    load::{
        port::{LoadSink, PollMode, PolledMember, PolledRanks},
        state::{one_rank_load_reqs_only, LoadSnapshot},
    },
    test_support::{
        counting_url_reads, no_health_check, ready_worker, WorkerMonitor, WorkerRegistry,
    },
    worker::{
        LoadRecord, LoadTelemetry, NamedValue, SchedulerLoadSnapshot, WorkerLoadResponse,
        WorkerSpec, WorkerStatus,
    },
};

use super::{
    booked::Key, percent_of, AdmissionCount, AdmissionResult, Admitted, BandEntries, Hold, Judged,
    LoadLimitRule, LoadLimits, OwnLimit, Part, TicketEnd, DECODES, ENDS, FIRST,
};
use crate::{
    engine::{
        decision::Target,
        records::{worker_id, DecisionClock, WorkerVerdict},
        view::{Candidate, Phase, RequestFacts, Role, WorkerId},
    },
    stages::cost_terms::{Coefficients, CostTerm, LoadField},
    tracking::{
        dispatch_credit::{DispatchCredit, SentSettings},
        lease::{Lease, Membership, Side},
    },
};

mod charged;
mod drift;
mod follows;
mod interleaved;
mod limited;
mod load_gates;
pub(super) mod look;
mod measure;
mod ranks;
mod reserved;
mod shared;
mod signals;
mod starting;
mod window;
pub(super) use interleaved::run_the_crossing_step;

const MODEL: &str = "model-a";
const QUEUED: CostTerm = CostTerm::Load(LoadField::Queued);
/// The age past which a report is stale in these cases.
const MAX_AGE: Duration = Duration::from_secs(15);
/// The words of an admission that counts and holds nothing (`mode:
/// count-only`): it issues no ticket, so it states no ticket's terms.
const COUNT_ONLY: Hold = Hold::NONE;

/// What the crate's cases read of the admissions' own counts of sends.
impl Admitted {
    /// How many counts of sends the admissions keep as their own.
    pub(crate) fn untold_counts(&self) -> usize {
        self.untold.len()
    }

    /// The sends the admissions' own counts of `pool` hold of `row`.
    pub(crate) fn untold_sent(&self, pool: usize, row: &Candidate) -> u32 {
        let facts = RequestFacts::default();
        let counts = self.untold.iter().filter(|(of, _)| *of == pool);
        counts
            .map(|(_, count)| count.read(&facts, row).requests)
            .sum()
    }

    /// Whether one of the admissions' own counts holds an entry of any
    /// row: a row enters at its first send.
    pub(crate) fn untold_holds(&self) -> bool {
        let facts = RequestFacts::default();
        let mut counts = self.untold.iter();
        counts.any(|(_, count)| count.pass(&facts).holds_any())
    }
}

/// A load limit of the plan's one role over `terms`, each worker holding
/// `capacity`.
fn load_limit(
    terms: &[(CostTerm, f64)],
    capacity: f64,
    sent: Option<&Arc<DispatchCredit>>,
) -> LoadLimitRule {
    LoadLimitRule {
        role: "single",
        index: 0,
        pool: 0,
        terms: Coefficients::of(terms),
        loads: terms.iter().any(|(term, _)| term.reads_load()),
        bound: capacity,
        rest: 100,
        reopen: 50,
        sent: sent.cloned(),
        untold: None,
        uncached: 0.0,
        left: None,
        signals: Box::default(),
        capacity: None,
    }
}

fn queued_and_sent(limit: f64) -> LoadLimitRule {
    let terms = [(QUEUED, 1.0), (CostTerm::SentRequests, 1.0)];
    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    load_limit(&terms, limit, Some(&tally))
}

struct Room {
    admitted: Admitted,
    load_limits: Arc<LoadLimits>,
    clock: DecisionClock,
    workers: Arc<[Arc<dyn Worker>]>,
    ids: Vec<WorkerId>,
}

fn list(from: usize, workers: usize) -> Arc<[Arc<dyn Worker>]> {
    let urls = (from..from + workers).map(|at| format!("http://worker-{at}:8000"));
    urls.map(|url| ready_worker(&url, MODEL)).collect()
}

fn room(rules: Vec<LoadLimitRule>, workers: usize) -> Room {
    room_of(|_| rules, workers)
}

/// [`room`] whose rules are made over the admissions as they stand: a rule
/// that reads the admissions' own count of sends asks them for it.
fn room_of(rules: impl FnOnce(&mut Admitted) -> Vec<LoadLimitRule>, workers: usize) -> Room {
    room_holding(COUNT_ONLY, rules, workers)
}

/// [`room_of`], under the words `hold` of its admission.
fn room_holding(
    hold: Hold,
    rules: impl FnOnce(&mut Admitted) -> Vec<LoadLimitRule>,
    workers: usize,
) -> Room {
    let max_age = u64::try_from(MAX_AGE.as_micros()).expect("a few seconds");
    let mut admitted = Admitted::new(1, max_age);
    let rules = rules(&mut admitted);
    admitted.admit("batch", (i32::MIN, -1), rules, hold, [0]);
    let load_limits = admitted.load_limits(0, MODEL).expect("the admission is on");
    let workers = list(0, workers);
    let ids = workers.iter().map(|worker| worker_id(&**worker)).collect();
    Room {
        admitted,
        load_limits,
        clock: DecisionClock::new(),
        workers,
        ids,
    }
}

impl Room {
    fn overloaded(&self, worker: usize) -> bool {
        let verdicts = self.admitted.verdicts(&self.load_limits, Some(-100));
        verdicts
            .overloaded(Role::Single, (self.ids[worker], 0))
            .expect("a worker with a limit")
    }

    /// A snapshot in which each worker of `queued` reports that queue
    /// depth, sampled at `at`.
    fn loads(&self, queued: &[(usize, i32)], at: Instant) -> Arc<LoadSnapshot> {
        let each: Vec<_> = queued
            .iter()
            .map(|&(worker, queued)| (worker, queued, at))
            .collect();
        self.loads_each(&each)
    }

    /// A snapshot of reports, each a worker, its queue depth and the
    /// instant of its sample.
    fn loads_each(&self, reports: &[(usize, i32, Instant)]) -> Arc<LoadSnapshot> {
        let reports = reports.iter().map(|&(worker, queued, at)| {
            let mut report = one_rank_load_reqs_only(queued, 0.0, 0.0);
            report.sampled_at = Some(at);
            (self.workers[worker].url().to_owned(), report)
        });
        LoadSnapshot::from_loads_for_test(reports.collect())
    }

    /// The room's list is asked first, under `loads`, at `now`.
    fn staffed(&self, loads: &LoadSnapshot, now: Instant) {
        self.staffed_among(None, loads, now);
    }

    /// The room's list is asked first, under bindings that hold their
    /// workers to labels: the workers at the places of `cut` carry them.
    fn staffed_among(&self, cut: Option<&[u32]>, loads: &LoadSnapshot, now: Instant) {
        let list = (&self.workers, &*self.ids, cut.map(|places| (1, places)));
        let (admitted, clock) = (&self.admitted, &self.clock);
        admitted.staffed(
            &self.load_limits,
            (0, Phase::Single),
            list,
            Some(loads),
            clock,
            now,
        );
    }

    /// The first load limit as a reader is told it: its use, its ceiling
    /// and the workers it counts.
    fn first(&self) -> (f64, f64, u32) {
        let mut first = None;
        self.admitted.uses(|load_limit| {
            first = first.or(Some((
                load_limit.used,
                load_limit.ceiling,
                load_limit.workers,
            )));
        });
        first.expect("a load limit of a model that was asked")
    }

    /// One pick of `part` for `worker`, kept under the seed `seed`, as a placing call records it.
    fn pick(&self, seed: u64, worker: usize, part: Part) -> bool {
        let target = Target {
            id: self.ids[worker],
            ..Target::default()
        };
        let load_limits = &self.load_limits;
        self.admitted
            .record(Key::Seed(seed), load_limits, part, FIRST, &target)
    }

    /// One send of `tokens` tokens to `worker`, told to `tally` and then
    /// to the load limits, as the engine tells a dispatch.
    fn send(&self, tally: &DispatchCredit, worker: usize, tokens: u32, at: Instant) {
        let lease = Lease {
            issued_micros: self.clock.micros(at),
            tokens,
            ..Lease::default()
        };
        let target = Target {
            id: self.ids[worker],
            ..Target::default()
        };
        tally.dispatched(&lease, &target, Side::Single, 0, || true);
        let part = Part {
            tokens,
            uncached: 0,
        };
        self.admitted.sent(self.ids[worker], 0, part);
    }

    /// One send of `tokens` tokens to `worker` that no count of sends
    /// takes, told to the admissions' own count and then to the load limits, as
    /// the engine tells the dispatch of a pick its sessions rule keeps
    /// from the profile.
    fn send_untold(&self, worker: usize, tokens: u32, at: Instant) {
        let lease = Lease {
            issued_micros: self.clock.micros(at),
            tokens,
            ..Lease::default()
        };
        let target = Target {
            id: self.ids[worker],
            ..Target::default()
        };
        self.admitted
            .dispatched_untold(&lease, &target, Side::Single, 0, &|| true);
        let part = Part {
            tokens,
            uncached: 0,
        };
        self.admitted.sent(self.ids[worker], 0, part);
    }
}

/// A room of one load limit over `terms` that reads `tally`, its side's
/// count of sends, and the admissions' own count beside it.
fn keeping(
    terms: &[(CostTerm, f64)],
    capacity: f64,
    tally: &Arc<DispatchCredit>,
    workers: usize,
) -> Room {
    let rules = |admitted: &mut Admitted| {
        let untold = Some(admitted.untold_count(0, tally));
        vec![LoadLimitRule {
            untold,
            ..load_limit(terms, capacity, Some(tally))
        }]
    };
    room_of(rules, workers)
}

/// A request of `priority` at its call's first decision.
fn request(priority: i32) -> RequestFacts<'static> {
    RequestFacts {
        model: MODEL,
        priority,
        prompt_tokens: 100,
        ..RequestFacts::default()
    }
}

/// The judgment of the request `facts` state under an admission that
/// keeps no booking, as the step makes it over load limits that count a
/// worker: the latch alone, which each restate, pick and send sets by the
/// workers that have room. The answer is counted. `None` for a request the
/// admission does not hold.
fn judge(load_limits: &LoadLimits, facts: &RequestFacts<'_>) -> Option<Judged> {
    if !load_limits.holds(facts.priority) || facts.attempt != 0 {
        return None;
    }
    let judged = if load_limits.open() {
        Judged::Passed
    } else {
        Judged::WouldHold
    };
    load_limits.count(facts.priority, judged);
    Some(judged)
}

#[test]
fn a_load_limit_tells_its_workers_together_and_a_report_restates_its_own_workers_part() {
    let room = room(vec![load_limit(&[(QUEUED, 1.0)], 4.0, None)], 2);
    let start = Instant::now();
    room.staffed(&room.loads(&[(0, 1), (1, 2)], start), start);
    assert_eq!(
        room.first(),
        (3.0, 8.0, 2),
        "what the two workers hold together, and two capacities"
    );
    // The second worker's report is the one it was told: its part stands
    // though the snapshot states another depth under the same sample.
    let later = start + Duration::from_secs(1);
    let next = room.loads_each(&[(0, 5, later), (1, 9, start)]);
    room.admitted.reported(&next, &room.clock, later);
    assert_eq!(room.first(), (7.0, 8.0, 2), "one worker's part moved");
}

#[test]
fn a_worker_is_overloaded_at_its_limit_and_has_room_again_at_its_reopen_mark() {
    let room = room(vec![load_limit(&[(QUEUED, 1.0)], 4.0, None)], 1);
    let start = Instant::now();
    let judged = |queued, second| {
        let at = start + Duration::from_secs(second);
        room.admitted
            .reported(&room.loads(&[(0, queued)], at), &room.clock, at);
        room.overloaded(0)
    };
    room.staffed(&room.loads(&[(0, 1)], start), start);
    assert!(!room.overloaded(0));
    assert!(!judged(3, 1), "over its reopen mark, never crossed");
    assert!(judged(4, 2), "at its limit");
    assert!(judged(3, 3), "over its reopen mark");
    assert!(!judged(2, 4), "at its reopen mark");
    assert!(
        !judged(3, 5),
        "over its reopen mark again, open until the next crossing"
    );
}

/// A limit of 100 clears at 29 under a mark of 29 percent, and at 99 under one of 100 percent.
#[test]
fn a_crossed_load_limit_is_back_at_its_mark_and_under_its_ceiling() {
    for (reopen, stays, back) in [(29_u8, 30, 29), (100, 100, 99)] {
        let rule = LoadLimitRule {
            reopen,
            ..load_limit(&[(QUEUED, 1.0)], 100.0, None)
        };
        let room = room(vec![rule], 1);
        let start = Instant::now();
        room.staffed(&room.loads(&[(0, 1)], start), start);
        let mut second = 0;
        let mut open_at = |queued: i32| {
            second += 1;
            let at = start + Duration::from_secs(second);
            room.admitted
                .reported(&room.loads(&[(0, queued)], at), &room.clock, at);
            !room.overloaded(0)
        };
        assert!(!open_at(100), "{reopen}: crossed at its ceiling");
        assert!(!open_at(stays), "{reopen}: crossed at {stays}");
        assert!(!open_at(stays), "{reopen}: and at its next report");
        assert!(open_at(back), "{reopen}: back at {back}");
    }
}

/// 0.007 at 100 percent keeps its bits; 29 percent of 100 is 29, where 0.29 times 100 is not.
#[test]
fn a_percent_of_a_value_reads_a_whole_true_number_exactly() {
    let limit = 0.007_f64;
    assert_eq!(percent_of(limit, 100).to_bits(), limit.to_bits());
    for (value, percent, result) in [
        (100.0, 85, 85.0),
        (625.0, 64, 400.0),
        (4.0, 25, 1.0),
        (100.0, 29, 29.0),
        (90.0, 70, 63.0),
        (50.0, 58, 29.0),
        (85.0, 90, 76.5),
        (400_000_000_000_100.0, 99, 396_000_000_000_099.0),
        (5e293, 50, 2.5e293),
        (1e307, 50, 5e306),
    ] {
        assert_eq!(percent_of(value, percent), result, "{percent} of {value}");
    }
}

/// The slack is one part in two to the 40th of the bound; a size beside a bound takes none.
#[test]
fn a_use_within_the_slack_of_a_bound_is_at_it() {
    let pool = (0..10).fold(0.0, |sum, _| sum + percent_of(3.0, 80));
    let weighted = 3.0 * 0.99;
    let ceiling = percent_of(3.0, 99);
    let level = percent_of(0.31, 60);
    assert!(pool < 24.0 && weighted < ceiling && level > 0.186);
    for (used, bound) in [(24.0, pool), (weighted, ceiling), (0.186, level)] {
        assert!(super::fits(used, bound, 0.0), "{used} fits {bound}");
        assert!(super::reaches(used, bound, 0.0), "{used} reaches {bound}");
        assert!(!super::under(used, bound, 0.0), "{used} is at {bound}");
    }
    let bound = 2_000_000.0;
    let near = bound * (1.0 - 1e-9);
    assert!(super::fits(near, bound, 0.0) && super::under(near, bound, 0.0));
    assert!(
        !super::reaches(near, bound, 0.0),
        "{near} is not at {bound}"
    );
    let over = bound * (1.0 + 1e-9);
    assert!(super::reaches(over, bound, 0.0) && !super::under(over, bound, 0.0));
    assert!(!super::fits(over, bound, 0.0), "{over} is not at {bound}");
    assert!(super::fits(0.0, 0.0, 0.0) && super::reaches(0.0, 0.0, 0.0));
    assert!(!super::under(0.0, 0.0, 0.0) && !super::fits(f64::MIN_POSITIVE, 0.0, 0.0));

    let large = 2.0_f64.powi(41);
    assert!(!super::reaches(large, 1.0, large) && super::under(large, 1.0, large));
    assert!(super::fits(large + 1.0, 1.0, large) && !super::fits(large + 2.0, 1.0, large));
}

/// In ten-thousandths both sides are whole, for 1 to 512 workers and one request either side.
#[test]
fn the_tests_of_a_bound_read_sums_and_weighted_uses_as_whole_numbers_do() {
    for limit in 1..=400_u32 {
        for rest in 1..=100_u8 {
            let bound = percent_of(f64::from(limit) / 100.0, rest);
            for workers in [1_u32, 2, 3, 7, 10, 64, 512] {
                let ceiling = (0..workers).fold(0.0, |sum, _| sum + bound);
                let truth = limit * u32::from(rest) * workers;
                for weight in [1_u32, 7, 25, 62, 99, 100, 150, 240] {
                    let unit = weight * 100;
                    let at = truth / unit;
                    for count in at.saturating_sub(1)..=at + 1 {
                        let used = f64::from(count) * (f64::from(weight) / 100.0);
                        let whole = count * unit;
                        let told = (
                            super::fits(used, ceiling, 0.0),
                            super::reaches(used, ceiling, 0.0),
                            super::under(used, ceiling, 0.0),
                        );
                        assert_eq!(
                            told,
                            (whole <= truth, whole >= truth, whole < truth),
                            "{count} at {weight} on {workers} workers, {rest} of {limit}"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn a_load_a_step_under_its_mark_is_at_the_mark() {
    let rule = LoadLimitRule {
        reopen: 100,
        ..load_limit(&[(QUEUED, 0.99)], 2.97, None)
    };
    let room = room(vec![rule], 1);
    let start = Instant::now();
    let judged = |queued, second| {
        let at = start + Duration::from_secs(second);
        room.admitted
            .reported(&room.loads(&[(0, queued)], at), &room.clock, at);
        room.overloaded(0)
    };
    room.staffed(&room.loads(&[(0, 3)], start), start);
    let picked = (room.ids[0], 0);
    let member = room.admitted.member_of(&room.load_limits, 0, picked);
    let member = member.expect("a counted worker");
    let ((load, _), bound) = member.load.stated[0].read();
    assert!(load < bound, "{load} reads under {bound}");
    assert!(room.overloaded(0), "three requests of 0.99 are at 2.97");
    assert!(!judged(2, 1), "under its mark");
    assert!(judged(3, 2), "at it again");
}

#[test]
fn a_load_a_step_under_its_mark_is_at_the_mark_under_a_share() {
    let rule = LoadLimitRule {
        reopen: 100,
        ..load_limit(&[(QUEUED, 0.99)], 2.97, None)
    };
    let half = Hold {
        share: 0.5,
        ..COUNT_ONLY
    };
    let room = room_holding(half, |_| vec![rule], 1);
    let start = Instant::now();
    let judged = |queued, second| {
        let at = start + Duration::from_secs(second);
        room.admitted
            .reported(&room.loads(&[(0, queued)], at), &room.clock, at);
        room.overloaded(0)
    };
    room.staffed(&room.loads(&[(0, 3)], start), start);
    assert!(
        room.overloaded(0),
        "three requests of 0.99 are at 2.97, whatever the share"
    );
    assert!(!judged(2, 1), "under its mark");
    assert!(judged(3, 2), "at it again");
}

#[test]
fn own_sends_a_step_under_a_share_of_the_mark_are_at_it() {
    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let rule = load_limit(&[(CostTerm::SentRequests, 0.99)], 5.94, Some(&tally));
    let half = Hold {
        share: 0.5,
        ..COUNT_ONLY
    };
    let room = room_holding(half, |_| vec![rule], 1);
    let start = Instant::now();
    room.staffed(&room.loads(&[(0, 0)], start), start);
    for _ in 0..2 {
        room.send(&tally, 0, 0, start);
    }
    assert_eq!(
        judge(&room.load_limits, &request(-100)),
        Some(Judged::Passed),
        "two sends of 0.99 stand under 2.97"
    );
    room.send(&tally, 0, 0, start);
    assert_eq!(
        judge(&room.load_limits, &request(-100)),
        Some(Judged::WouldHold),
        "three sends of 0.99 are at the host's share"
    );
}

#[test]
fn a_send_counts_at_once_and_ends_at_the_report_that_states_it() {
    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let terms = [(CostTerm::SentRequests, 1.0), (CostTerm::SentTokens, 0.5)];
    let room = room(vec![load_limit(&terms, 1000.0, Some(&tally))], 1);
    let start = Instant::now();
    room.staffed(&room.loads(&[(0, 0)], start), start);
    assert_eq!(room.first(), (0.0, 1000.0, 1));
    let sent = start + Duration::from_secs(1);
    room.send(&tally, 0, 300, sent);
    assert_eq!(
        room.first().0,
        151.0,
        "one request and 300 tokens, with no restate"
    );
    // The upkeep reads the send in the tally: it is counted once.
    room.admitted.swept(&room.clock, sent);
    assert_eq!(room.first().0, 151.0, "counted once behind a restate");
    // A report sampled behind the send states it: the tally lets it go.
    let reported = sent + Duration::from_secs(1);
    let loads = room.loads(&[(0, 0)], reported);
    room.admitted.reported(&loads, &room.clock, reported);
    assert_eq!(room.first().0, 0.0, "ended by the report");
}

#[test]
fn a_request_of_a_held_band_is_judged_and_any_other_reads_its_band_alone() {
    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let room = room(
        vec![load_limit(
            &[(CostTerm::SentRequests, 1.0)],
            2.0,
            Some(&tally),
        )],
        1,
    );
    let start = Instant::now();
    room.staffed(&room.loads(&[(0, 0)], start), start);
    assert_eq!(
        judge(&room.load_limits, &request(0)),
        None,
        "band 0 is not held"
    );
    let again = RequestFacts {
        attempt: 1,
        ..request(-100)
    };
    assert_eq!(
        judge(&room.load_limits, &again),
        None,
        "a later attempt passes the step"
    );
    assert_eq!(
        judge(&room.load_limits, &request(-100)),
        Some(Judged::Passed)
    );
    room.send(&tally, 0, 100, start);
    assert_eq!(
        judge(&room.load_limits, &request(-50)),
        Some(Judged::Passed),
        "it fits the ceiling"
    );
    room.send(&tally, 0, 100, start);
    assert_eq!(
        judge(&room.load_limits, &request(-100)),
        Some(Judged::WouldHold)
    );
    let mut counts = Vec::new();
    room.admitted
        .counts(|count| counts.push((count.band, count.result, count.count)));
    let (passed, held) = (AdmissionResult::Passed, AdmissionResult::WouldHold);
    let told = [
        (Some(-100), passed, 1),
        (Some(-100), held, 1),
        (None, passed, 1),
        (None, held, 0),
    ];
    assert_eq!(counts, told, "each band the range holds, a zero too");
}

#[test]
fn a_part_is_judged_alike_with_it_booked_and_with_nothing_booked() {
    // One worker under a load limit of 1000 tokens: what was sent ahead,
    // the part's tokens, and whether the request passes.
    let table = [
        (0, 499, true),
        (0, 5000, true),
        (500, 5000, true),
        (501, 5000, true),
        (999, 5000, true),
        (1000, 1, false),
    ];
    for (sent, tokens, passes) in table {
        // The three ways: a turn that is given back, the latch alone, a
        // look.
        let judged = |way: u8| {
            let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
            let rule = load_limit(&[(CostTerm::SentTokens, 1.0)], 1000.0, Some(&tally));
            let room = room(vec![rule], 1);
            let start = Instant::now();
            room.staffed(&room.loads(&[(0, 0)], start), start);
            if sent != 0 {
                room.send(&tally, 0, sent, start);
            }
            let part = Part {
                tokens,
                uncached: 0,
            };
            let answer = match way {
                0 => {
                    let booked = room.load_limits.book(part, FIRST);
                    if booked {
                        room.load_limits.unbook(FIRST);
                    }
                    booked
                }
                1 => room.load_limits.open(),
                _ => room.load_limits.candidate(part),
            };
            let judged = if answer {
                Judged::Passed
            } else {
                Judged::WouldHold
            };
            room.load_limits.count(-100, judged);
            let mut counts = Vec::new();
            room.admitted
                .counts(|count| counts.push((count.band, count.result, count.count)));
            (answer, room.load_limits.open(), room.first(), counts)
        };
        let (booked, free, looked) = (judged(0), judged(1), judged(2));
        assert_eq!(booked, free, "{sent} sent, {tokens} asked");
        assert_eq!(booked, looked, "{sent} sent, {tokens} asked: the look");
        assert_eq!(free.0, passes, "{sent} sent, {tokens} asked");
    }
}

#[test]
fn a_look_judges_beside_every_turn_out_and_writes_no_count() {
    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let rule = load_limit(&[(CostTerm::SentTokens, 1.0)], 1000.0, Some(&tally));
    let room = room(vec![rule], 2);
    let start = Instant::now();
    room.staffed(&room.loads(&[(0, 0), (1, 0)], start), start);
    let part = Part {
        tokens: 600,
        uncached: 0,
    };
    let out = || room.load_limits.pools[0].turns_out.load(Relaxed);
    assert!(room.load_limits.book(part, FIRST), "the first turn");
    for _ in 0..3 {
        assert!(room.load_limits.candidate(part), "one out, two with room");
    }
    assert_eq!(out(), 1, "no look wrote");
    assert!(room.load_limits.book(part, FIRST), "the second turn");
    assert!(!room.load_limits.candidate(part), "two out, two with room");
    assert!(!room.load_limits.book(part, FIRST), "and no third turn");
    assert_eq!(out(), 2, "a turn that does not stand is taken back");
    assert_eq!(room.first(), (0.0, 2000.0, 2), "a turn is no load");
}

#[test]
fn a_part_over_the_whole_cap_fits_a_worker_at_its_reopen_mark() {
    let of = |tokens| Part {
        tokens,
        uncached: 0,
    };
    let waited = |rule: LoadLimitRule, queued: i32| {
        let room = room_holding(measure::sizing(COUNT_ONLY), |_| vec![rule], 1);
        room.load_limits.waits(true);
        let start = Instant::now();
        room.staffed(&room.loads(&[(0, queued)], start), start);
        room
    };
    for (reopen, holds) in [(50_u8, true), (49, false)] {
        let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
        let rule = LoadLimitRule {
            reopen,
            ..load_limit(&[(CostTerm::SentTokens, 0.1)], 0.2, Some(&tally))
        };
        let room = waited(rule, 0);
        assert!(room.pick(1, 0, of(1)), "{reopen}: one token");
        let fits = room.load_limits.fits(of(40_960), FIRST);
        assert_eq!(fits, holds, "{reopen}: the worker at 0.1");
    }
    for (queued, holds) in [(3, false), (2, true)] {
        let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
        let terms = [(QUEUED, 0.25), (CostTerm::SentTokens, 1000.0)];
        let room = waited(load_limit(&terms, 1.0, Some(&tally)), queued);
        let large = of(1_000_000_000);
        let fits = room.load_limits.fits(large, FIRST);
        assert_eq!(fits, holds, "{queued} in the queue: the sized look");
        assert!(
            room.load_limits.candidate(large),
            "{queued}: a turn sizes nothing"
        );
    }
}

#[test]
fn a_host_at_its_share_of_a_worker_is_overloaded_there() {
    let shared = |share: f64, weight: f64, limit: f64| {
        let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
        let sends = Arc::clone(&tally);
        let hold = Hold {
            share,
            ..COUNT_ONLY
        };
        let rules = move |_: &mut Admitted| {
            let terms = [(CostTerm::SentRequests, weight)];
            vec![load_limit(&terms, limit, Some(&tally))]
        };
        let room = room_holding(hold, rules, 1);
        let start = Instant::now();
        room.staffed(&room.loads(&[(0, 0)], start), start);
        (room, sends, start)
    };
    let (room, sends, start) = shared(0.75, 0.99, 6.6);
    let at = start + Duration::from_secs(1);
    for _ in 0..4 {
        room.send(&sends, 0, 1, at);
    }
    room.admitted.swept(&room.clock, at);
    assert!(room.load_limits.open(), "four sends, under its share");
    room.send(&sends, 0, 1, at);
    assert!(!room.load_limits.open(), "the fifth reaches it");
    room.admitted.swept(&room.clock, at);
    assert!(!room.load_limits.open(), "and restated, it stands there");

    let (room, _, _) = shared(0.5, 0.1, 0.6);
    let part = Part {
        tokens: 1,
        uncached: 0,
    };
    assert!(room.pick(1, 0, part) && room.pick(2, 0, part));
    assert!(room.load_limits.open(), "two tenths, under its share");
    assert!(room.pick(3, 0, part));
    assert!(room.first().0 > 0.3, "their sum reads a step over");
    assert!(!room.load_limits.open(), "three tenths reach it");
}

#[test]
fn a_stale_report_and_a_worker_that_is_not_ready_are_counted_no_more() {
    let room = room(vec![load_limit(&[(QUEUED, 1.0)], 4.0, None)], 2);
    let start = Instant::now();
    room.staffed(&room.loads(&[(0, 1), (1, 1)], start), start);
    assert_eq!(room.first(), (2.0, 8.0, 2));
    room.workers[1].set_status(WorkerStatus::NotReady);
    room.admitted
        .swept(&room.clock, start + Duration::from_secs(1));
    assert!(!room.overloaded(1), "health is independent of load");
    assert_eq!(
        room.first(),
        (1.0, 4.0, 1),
        "the worker that is not ready is counted no more"
    );
    room.admitted
        .swept(&room.clock, start + MAX_AGE + Duration::from_secs(1));
    assert_eq!(room.first(), (0.0, 0.0, 0), "a stale report counts nobody");
    assert!(room.overloaded(0));
    assert!(room.overloaded(1));
    assert!(room.load_limits.open());
}

#[test]
fn a_pool_is_the_workers_of_its_lists_that_stand() {
    let mut room = room(vec![load_limit(&[(QUEUED, 1.0)], 4.0, None)], 3);
    let start = Instant::now();
    let loads = room.loads(&[(0, 1), (1, 1), (2, 1)], start);
    let next = Arc::from(&room.workers[1..]);
    room.workers = Arc::from(&room.workers[..2]);
    room.ids.truncate(2);
    room.staffed(&loads, start);
    assert_eq!(room.first().2, 2);
    // The next list holds one worker of the first and one more. While
    // both lists stand the pool is their union.
    let first = std::mem::replace(&mut room.workers, next);
    room.ids = room
        .workers
        .iter()
        .map(|worker| worker_id(&**worker))
        .collect();
    room.staffed(&loads, start);
    assert_eq!(
        room.first(),
        (3.0, 12.0, 3),
        "three workers, the first one's report kept"
    );
    // The first list falls: its worker that no list names leaves.
    drop(first);
    room.admitted.swept(&room.clock, start);
    assert_eq!(room.first(), (2.0, 8.0, 2));
}

/// A worker object of `ranks` ranks at `url`, or of the one rank `rank`.
fn ranked(url: &str, rank: Option<usize>, ranks: Option<usize>) -> Arc<dyn Worker> {
    let mut spec = WorkerSpec::new(url.to_owned());
    (spec.dp_rank, spec.dp_size) = (rank, ranks);
    let worker = <BasicWorkerBuilder>::from_spec(spec)
        .health_config(no_health_check())
        .build();
    worker.set_status(WorkerStatus::Ready);
    Arc::new(worker)
}

/// A worker object is known by its address and its first rank, as a count
/// of sends names its rows. Two objects of one address, a rank each, are
/// two members of a pool: each brings its limit, and a send to either
/// rank stays counted behind a restate. An object that stands for several
/// ranks is one member, whichever of its ranks a send names.
#[test]
fn a_worker_object_is_known_by_its_address_and_its_first_rank() {
    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let mut room = room(
        vec![load_limit(
            &[(CostTerm::SentRequests, 1.0)],
            4.0,
            Some(&tally),
        )],
        0,
    );
    let (by_rank, wide) = ("http://by-rank:8000", "http://wide:8000");
    room.workers = [
        ranked(by_rank, Some(0), None),
        ranked(by_rank, Some(1), None),
        ranked(wide, None, Some(4)),
    ]
    .into();
    room.ids = room
        .workers
        .iter()
        .map(|worker| worker_id(&**worker))
        .collect();
    let start = Instant::now();
    room.staffed(&room.loads(&[], start), start);
    assert_eq!(room.first(), (0.0, 12.0, 3), "three objects, two addresses");
    let send = |worker: usize, dp_rank: u16| {
        let lease = Lease {
            issued_micros: room.clock.micros(start),
            ..Lease::default()
        };
        let target = Target {
            id: room.ids[worker],
            dp_rank,
            ..Target::default()
        };
        tally.dispatched(&lease, &target, Side::Single, 0, || true);
        let part = Part {
            tokens: 0,
            uncached: 0,
        };
        room.admitted.sent(room.ids[worker], dp_rank, part);
    };
    send(1, 1);
    send(2, 3);
    assert_eq!(room.first().0, 2.0, "each send is counted at once");
    room.admitted.swept(&room.clock, start);
    assert_eq!(room.first(), (2.0, 12.0, 3), "and stays behind a restate");
}

#[test]
fn a_later_engine_goes_on_from_the_counts_of_a_name_that_stands() {
    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let rules = || {
        vec![load_limit(
            &[(CostTerm::SentRequests, 1.0)],
            2.0,
            Some(&tally),
        )]
    };
    let standing = room(rules(), 1);
    let start = Instant::now();
    standing.staffed(&standing.loads(&[(0, 0)], start), start);
    assert_eq!(
        judge(&standing.load_limits, &request(-100)),
        Some(Judged::Passed)
    );
    let passed = |admitted: &Admitted| {
        let mut told = Vec::new();
        admitted.counts(|count: AdmissionCount<'_>| {
            if count.result == AdmissionResult::Passed && count.band == Some(-100) {
                told.push((count.admission.to_owned(), count.count));
            }
        });
        told
    };
    let later = room(rules(), 1);
    later.admitted.succeed(&standing.admitted);
    assert_eq!(
        passed(&later.admitted),
        [("batch".to_owned(), 1)],
        "the name stands"
    );
    // The two engines count into the same cells: a request judged under
    // the standing one behind the call is in the later one's count.
    assert_eq!(
        judge(&standing.load_limits, &request(-100)),
        Some(Judged::Passed)
    );
    assert_eq!(passed(&later.admitted), [("batch".to_owned(), 2)]);
    // A name that left starts at zero where it comes back.
    let mut other = Admitted::new(1, 0);
    other.admit("other", (i32::MIN, -1), rules(), COUNT_ONLY, [0]);
    other.succeed(&later.admitted);
    let mut back = Admitted::new(1, 0);
    back.admit("batch", (i32::MIN, -1), rules(), COUNT_ONLY, [0]);
    back.succeed(&other);
    assert_eq!(passed(&back), [("batch".to_owned(), 0)]);
}

/// An admission's tickets as a scrape reads them. Each end is counted
/// under the request's band, and its wait in the first bucket whose bound
/// it does not pass: a wait at a bound is under it, and one past the last
/// bound is behind them all. A band the range can hold is told at zero. A
/// band it cannot hold is told once a ticket of it was counted, so the
/// waits told are as many as the ends told. A later engine that keeps the
/// name reads the same cells.
#[test]
fn an_admissions_tickets_are_told_by_band_and_by_end_with_their_waits() {
    let rules = || vec![load_limit(&[(QUEUED, 1.0)], 2.0, None)];
    let standing = room(rules(), 1);
    let told = |admitted: &Admitted| {
        let mut told = Vec::new();
        admitted.tickets(|tickets| {
            let name = tickets.admission.to_owned();
            told.push((name, tickets.ended, tickets.waits, tickets.waited_micros));
        });
        told
    };
    let zero = [0; ENDS];
    let held = [
        None,
        None,
        None,
        Some((Some(-100), zero)),
        Some((None, zero)),
    ];
    assert_eq!(
        told(&standing.admitted),
        [("batch".to_owned(), held, [0; 13], 0)],
        "each band the range holds, at zero, under count-only too"
    );

    let load_limits = &standing.load_limits;
    let ended = |band, end, micros| load_limits.ended(band, end, Duration::from_micros(micros));
    ended(-100, TicketEnd::Turn, 10_000);
    ended(-100, TicketEnd::Waited, 30_000_000);
    ended(-50, TicketEnd::Client, 10_001);
    ended(0, TicketEnd::Abandoned, 7_200_000_000);
    ended(0, TicketEnd::Closed, 0);
    ended(0, TicketEnd::Closed, 50_000);
    let counted = [
        None,
        None,
        Some((Some(0), [0, 0, 2, 0, 1, 0])),
        Some((Some(-100), [1, 1, 0, 0, 0, 0])),
        Some((None, [0, 0, 0, 1, 0, 0])),
    ];
    let waits = [2, 2, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1];
    let sum = 10_000 + 30_000_000 + 10_001 + 7_200_000_000 + 50_000;
    let all = [("batch".to_owned(), counted, waits, sum)];
    assert_eq!(told(&standing.admitted), all);
    let ends: u64 = counted.iter().flatten().flat_map(|(_, ends)| ends).sum();
    assert_eq!(ends, waits.iter().sum::<u64>(), "one wait an end");

    let later = room(rules(), 1);
    later.admitted.succeed(&standing.admitted);
    assert_eq!(told(&later.admitted), all, "the name stands");
}

/// A ticket that a document holds no more is counted under its
/// admission's name, where an admission of that name is on: under
/// `count-only` too, since a name keeps its counts through a push that ends
/// a hold. A name no admission bears counts nothing.
#[test]
fn a_ticket_the_document_holds_no_more_counts_under_its_admissions_name() {
    let room = room(vec![load_limit(&[(QUEUED, 1.0)], 2.0, None)], 1);
    let waited = Duration::from_secs(2);
    let (batch, other) = ("batch", "other");
    room.admitted
        .ticket_ended(batch, -100, TicketEnd::Turn, waited);
    room.admitted
        .ticket_ended(other, -100, TicketEnd::Turn, waited);
    let mut told = Vec::new();
    room.admitted.tickets(|tickets| {
        let name = tickets.admission.to_owned();
        told.push((name, tickets.ended[3], tickets.waits, tickets.waited_micros));
    });
    // Two seconds stand under the bound of five.
    let waits = [0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0];
    let turn = Some((Some(-100), [1, 0, 0, 0, 0, 0]));
    assert_eq!(told, [(batch.to_owned(), turn, waits, 2_000_000)]);
}

/// A worker that registers again at its address is a new object under the
/// same key. The list asked last holds the object that stands: the load limit
/// counts that one, and not the one that left.
#[test]
fn a_worker_registered_again_at_its_address_is_counted_by_its_new_object() {
    let room = room(vec![load_limit(&[(QUEUED, 1.0)], 10.0, None)], 1);
    let start = Instant::now();
    let loads = room.loads(&[(0, 2)], start);
    room.staffed(&loads, start);
    assert_eq!(room.first(), (2.0, 10.0, 1));
    // The object leaves its registry, and a new one takes its address:
    // the next list holds the new one under the same key.
    room.workers[0].set_status(WorkerStatus::NotReady);
    let again = list(0, 1);
    let (admitted, load_limits) = (&room.admitted, &room.load_limits);
    admitted.staffed(
        load_limits,
        (0, Phase::Single),
        (&again, &room.ids, None),
        Some(&loads),
        &room.clock,
        start,
    );
    assert_eq!(room.first(), (2.0, 10.0, 1), "the object that stands");
}

/// The list of the object that left may be asked first behind the list of
/// the one that took its address: a request was lent it ahead of the
/// change. The entry holds the object of the list asked last only while
/// that list stands. Once it falls, the upkeep's pass gives the entry the
/// object that a standing list names, and the load limit counts that one from
/// its next report on.
#[test]
fn a_list_asked_behind_its_successor_holds_its_object_only_while_it_stands() {
    let mut room = room(vec![load_limit(&[(QUEUED, 1.0)], 10.0, None)], 1);
    let start = Instant::now();
    let loads = room.loads(&[(0, 2)], start);
    // The object that left its registry, in the list that request holds,
    // and the list of the one that took its address, asked first.
    let left = std::mem::replace(&mut room.workers, list(0, 1));
    left[0].set_status(WorkerStatus::NotReady);
    room.staffed(&loads, start);
    assert_eq!(room.first(), (2.0, 10.0, 1));
    let (admitted, load_limits) = (&room.admitted, &room.load_limits);
    admitted.staffed(
        load_limits,
        (0, Phase::Single),
        (&left, &room.ids, None),
        Some(&loads),
        &room.clock,
        start,
    );
    assert_eq!(room.first().2, 0, "the list asked last, while it stands");
    drop(left);
    admitted.swept(&room.clock, start);
    admitted.reported(&loads, &room.clock, start);
    assert_eq!(
        room.first(),
        (2.0, 10.0, 1),
        "the object of the list that stands"
    );
}

/// Where the bindings of a load limit's admission hold their workers to labels,
/// a list's first ask enters the workers of its cut and no other: the
/// load limit sums and counts those. A report and a send of another worker of
/// the list move nothing.
#[test]
fn a_list_asked_under_a_cut_enters_the_workers_of_the_cut_alone() {
    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let terms = [(QUEUED, 1.0), (CostTerm::SentRequests, 1.0)];
    let room = room(vec![load_limit(&terms, 4.0, Some(&tally))], 3);
    let start = Instant::now();
    // The first and the third worker carry the labels.
    let loads = room.loads(&[(0, 1), (1, 3), (2, 2)], start);
    room.staffed_among(Some(&[0, 2]), &loads, start);
    assert_eq!(room.first(), (3.0, 8.0, 2), "the two of the cut");
    let later = start + Duration::from_secs(1);
    room.send(&tally, 1, 100, later);
    let next = room.loads_each(&[(0, 1, start), (1, 9, later), (2, 2, start)]);
    room.admitted.reported(&next, &room.clock, later);
    assert_eq!(room.first(), (3.0, 8.0, 2), "the second moves nothing");
    room.send(&tally, 2, 100, later);
    assert_eq!(room.first().0, 4.0, "a send to a worker of the cut");
    // The upkeep keeps the pool: the cut's two, while the list stands.
    room.admitted.swept(&room.clock, later);
    assert_eq!(room.first(), (4.0, 8.0, 2));
}

/// Under a cut a standing list keeps each member's place in it beside the
/// member's key. The pass behind a fallen list gives an entry the object
/// at that place: its own worker's, and not the object that stands at the
/// member's place among the cut.
#[test]
fn an_entry_takes_the_object_at_its_members_place_in_a_list_under_a_cut() {
    let mut room = room(vec![load_limit(&[(QUEUED, 1.0)], 10.0, None)], 3);
    let start = Instant::now();
    // The second worker stands outside the cut, and reports a depth that
    // no member does.
    let loads = room.loads(&[(0, 1), (1, 7), (2, 2)], start);
    let cut = Some(&[0, 2][..]);
    // The objects that left, in the list a request holds, and the list of
    // those that took their addresses, asked first.
    let left = std::mem::replace(&mut room.workers, list(0, 3));
    for worker in left.iter() {
        worker.set_status(WorkerStatus::NotReady);
    }
    room.staffed_among(cut, &loads, start);
    assert_eq!(room.first(), (3.0, 20.0, 2));
    let (admitted, load_limits, clock) = (&room.admitted, &room.load_limits, &room.clock);
    let behind = (&left, &*room.ids, cut.map(|places| (1, places)));
    admitted.staffed(
        load_limits,
        (0, Phase::Single),
        behind,
        Some(&loads),
        clock,
        start,
    );
    assert_eq!(room.first().2, 0, "the list asked last, while it stands");
    drop(left);
    admitted.swept(clock, start);
    admitted.reported(&loads, clock, start);
    assert_eq!(room.first(), (3.0, 20.0, 2), "each member's own object");
}

/// A standing list names the workers of its cut, and no other object it
/// holds. A list of another model may still hold the object that left,
/// outside its own cut: that list keeps no entry on the object. The pass
/// behind the fall of the list asked last gives the entry the object that
/// a standing list counts.
#[test]
fn a_list_that_holds_an_object_outside_its_cut_keeps_no_entry_on_it() {
    let mut room = room(vec![load_limit(&[(QUEUED, 1.0)], 10.0, None)], 2);
    let start = Instant::now();
    let loads = room.loads(&[(0, 2), (1, 5)], start);
    // Another model's load limits, under labels that the second worker carries
    // alone: that model's list holds the first worker outside its cut.
    let other = room
        .admitted
        .load_limits(0, "model-b")
        .expect("the admission");
    let both = Arc::clone(&room.workers);
    let beside = (&both, &*room.ids, Some((1, &[1][..])));
    let (admitted, clock) = (&room.admitted, &room.clock);
    admitted.staffed(
        &other,
        (0, Phase::Single),
        beside,
        Some(&loads),
        clock,
        start,
    );
    // The first worker registers again. Its model's next list holds the
    // new object and is asked first. The list of the object that left is
    // asked behind it, and falls.
    let left: Arc<[Arc<dyn Worker>]> = room.workers[..1].iter().cloned().collect();
    left[0].set_status(WorkerStatus::NotReady);
    room.workers = list(0, 1);
    room.ids.truncate(1);
    room.staffed(&loads, start);
    assert_eq!(room.first(), (2.0, 10.0, 1));
    let (admitted, load_limits, clock) = (&room.admitted, &room.load_limits, &room.clock);
    let behind = (&left, &*room.ids, None);
    admitted.staffed(
        load_limits,
        (0, Phase::Single),
        behind,
        Some(&loads),
        clock,
        start,
    );
    assert_eq!(room.first().2, 0, "the list asked last, while it stands");
    drop(left);
    admitted.swept(clock, start);
    admitted.reported(&loads, clock, start);
    // The other model's list stands, and holds the object that left.
    assert_eq!(both.len(), 2);
    assert_eq!(room.first(), (2.0, 10.0, 1), "the object a list counts");
}

thread_local! {
    /// What a case runs where two writers of a worker's state may meet:
    /// between a send's read of its table and its adds, inside a worker's
    /// restate behind what it states, and inside a turn behind its count.
    /// It sends or judges inside a restate, takes a turn inside a turn, or
    /// lets a member leave under a send.
    static BETWEEN: RefCell<Option<Box<dyn FnMut()>>> = const { RefCell::new(None) };
}

/// Runs the case's step, where one is set. The step is taken out while it
/// runs, so a send, a restate or a turn of its own runs none.
///
/// Four places of the source call it under the test gate:
/// `Admitted::sent_as`, between the table's read and the adds;
/// `Held::restate`, between what the restate states of a worker and its
/// read of what the host put on that worker; `LoadLimits::book`, between
/// a turn's count and its judgment; and `Tally::shift`, behind each of
/// its two moves. A case reaches the instant
/// between two writers by those calls alone. A hook that every build kept
/// would cost each turn and each send a load and a branch.
pub(super) fn run_the_set_step() {
    if let Some(mut step) = BETWEEN.with(RefCell::take) {
        step();
        BETWEEN.with(|between| *between.borrow_mut() = Some(step));
    }
}

/// Runs `step` at each place of the source that runs a case's step
/// ([`run_the_set_step`]) on this thread, until the case takes it back.
fn between(step: impl FnMut() + 'static) {
    BETWEEN.with(|between| *between.borrow_mut() = Some(Box::new(step)));
}

#[test]
fn a_send_that_lands_behind_its_members_leaving_counts_on_no_worker() {
    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    // A send adds 7 to the load limit.
    let terms = [(QUEUED, 1.0), (CostTerm::SentRequests, 7.0)];
    let mut room = room(vec![load_limit(&terms, 10.0, Some(&tally))], 2);
    let start = Instant::now();
    let loads = room.loads(&[(0, 5), (1, 2)], start);
    room.staffed(&loads, start);
    assert_eq!(room.first(), (7.0, 20.0, 2));
    // The list that held both falls, and no pass has read that yet: the
    // table of senders names the second worker still.
    let second = room.ids[1];
    let stays: Arc<[Arc<dyn Worker>]> = room.workers[..1].iter().cloned().collect();
    drop(std::mem::replace(&mut room.workers, stays));
    room.ids.truncate(1);
    // A send to the second worker reads that table. Ahead of its adds the
    // next list is asked first, so the second worker leaves, and the upkeep
    // passes.
    let room = Rc::new(room);
    let (inside, mut leaves) = (Rc::clone(&room), Some(loads));
    between(move || {
        if let Some(loads) = leaves.take() {
            inside.staffed(&loads, start);
            assert_eq!(inside.first(), (5.0, 10.0, 1), "the second worker left");
            inside.admitted.swept(&inside.clock, start);
        }
    });
    let part = Part {
        tokens: 100,
        uncached: 0,
    };
    room.admitted.sent(second, 0, part);
    drop(BETWEEN.with(RefCell::take));
    // The send landed on the member that left, which no load limit counts:
    // nothing of it is told.
    assert_eq!(room.first(), (5.0, 10.0, 1), "no send behind its member");
    room.admitted.swept(&room.clock, start);
    assert_eq!(room.first(), (5.0, 10.0, 1));
}

#[test]
fn a_judgment_inside_a_restate_reads_the_worker_as_it_stood() {
    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    // The first load limit reads the queue and this host's sends, and the
    // second the requests that run.
    let terms = [(QUEUED, 1.0), (CostTerm::SentRequests, 7.0)];
    let running = [(CostTerm::Load(LoadField::Running), 1.0)];
    let first = load_limit(&terms, 20.0, Some(&tally));
    let room = room(vec![first, load_limit(&running, 20.0, None)], 1);
    let report = |queued, running, at| {
        let mut report = one_rank_load_reqs_only(queued, 0.0, 0.0);
        report.loads[0].num_running_reqs = running;
        report.sampled_at = Some(at);
        let url = room.workers[0].url().to_owned();
        LoadSnapshot::from_loads_for_test(vec![(url, report)])
    };
    let start = Instant::now();
    // The worker stands at the first load limit's mark, and under the
    // second's.
    room.staffed(&report(20, 12, start), start);
    let member = room
        .admitted
        .member_of(&room.load_limits, 0, (room.ids[0], 0))
        .expect("the worker is a member of its pool");
    assert_eq!(member.load.over.load(Relaxed), super::over_bit(0, 0));
    let held = Some(Judged::WouldHold);
    assert_eq!(
        judge(&room.load_limits, &request(-100)),
        held,
        "the first, at 20"
    );
    // The next report lowers the first load limit to 7, under its reopen
    // mark of 10, and raises the second to its mark of 20. A request is
    // judged and a look is taken inside the worker's restate under each
    // load limit: the first load limit states 7 there already.
    let part = Part::of(&request(-100));
    let judged = Rc::new(RefCell::new(Vec::new()));
    let (load_limits, inside) = (Arc::clone(&room.load_limits), Rc::clone(&judged));
    between(move || {
        let looked = load_limits.candidate(part);
        let answer = judge(&load_limits, &request(-100));
        inside.borrow_mut().push((answer, looked));
    });
    let next = start + Duration::from_secs(1);
    room.admitted
        .reported(&report(7, 20, next), &room.clock, next);
    drop(BETWEEN.with(RefCell::take));
    assert_eq!(
        *judged.borrow(),
        [(held, false), (held, false)],
        "inside the restate the worker reads as it stood"
    );
    assert_eq!(
        member.load.over.load(Relaxed),
        super::over_bit(1, 0),
        "the word, written once"
    );
    assert!(room.overloaded(0), "the second, at 20");
    assert_eq!(
        judge(&room.load_limits, &request(-100)),
        Some(Judged::Passed),
        "only the report-only limit is closed"
    );
}

#[test]
fn a_send_inside_a_restate_is_read_by_it_and_marks_its_worker() {
    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    // A send adds 8 to the worker's load.
    let terms = [(QUEUED, 1.0), (CostTerm::SentRequests, 8.0)];
    let room = Rc::new(room(vec![load_limit(&terms, 20.0, Some(&tally))], 1));
    let start = Instant::now();
    room.staffed(&room.loads(&[(0, 12)], start), start);
    let (passed, held) = (Some(Judged::Passed), Some(Judged::WouldHold));
    assert_eq!(judge(&room.load_limits, &request(-100)), passed, "12 of 20");
    // The upkeep's pass runs the step once, inside the worker's restate:
    // behind the 12 that it states. There a send brings the worker to its
    // mark, and a request finds it there.
    let (inside, sender, mut steps) = (Rc::clone(&room), Arc::clone(&tally), 0);
    between(move || {
        steps += 1;
        if steps == 1 {
            inside.send(&sender, 0, 0, start);
            assert_eq!(judge(&inside.load_limits, &request(-100)), held, "20 of 20");
        }
    });
    room.admitted.swept(&room.clock, start);
    drop(BETWEEN.with(RefCell::take));
    assert_eq!(room.first(), (20.0, 20.0, 1), "the restate read the send");
    let judged = judge(&room.load_limits, &request(-100));
    assert_eq!(judged, held, "the worker stands at its mark");
    // A report sampled behind the send states the worker at 12 again: over
    // the reopen mark of 10.
    let later = start + Duration::from_secs(1);
    let loads = room.loads(&[(0, 12)], later);
    room.admitted.reported(&loads, &room.clock, later);
    assert_eq!(room.first(), (12.0, 20.0, 1));
    let judged = judge(&room.load_limits, &request(-100));
    assert_eq!(judged, held, "12, over the reopen mark of 10");
}

#[test]
fn a_restate_writes_its_word_over_no_mark_that_a_send_set_inside_it() {
    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    // A send adds 8 to the worker's load under the first load limit. The
    // second load limit stands far under its mark.
    let terms = [(QUEUED, 1.0), (CostTerm::SentRequests, 8.0)];
    let first = load_limit(&terms, 20.0, Some(&tally));
    let room = Rc::new(room(
        vec![first, load_limit(&[(QUEUED, 1.0)], 100.0, None)],
        1,
    ));
    let start = Instant::now();
    room.staffed(&room.loads(&[(0, 12)], start), start);
    assert_eq!(room.first(), (12.0, 20.0, 1));
    let (passed, held) = (Some(Judged::Passed), Some(Judged::WouldHold));
    assert_eq!(judge(&room.load_limits, &request(-100)), passed, "12 of 20");
    // The upkeep's pass runs the step twice, inside the worker's restate
    // under each load limit. At the second the first load limit is judged
    // already, with no send read, and the worker's word is not written
    // yet. There a send brings the worker to the first load limit's mark.
    let (inside, sender, mut steps) = (Rc::clone(&room), Arc::clone(&tally), 0);
    between(move || {
        steps += 1;
        if steps == 2 {
            inside.send(&sender, 0, 0, start);
            assert_eq!(judge(&inside.load_limits, &request(-100)), held, "20 of 20");
        }
    });
    room.admitted.swept(&room.clock, start);
    drop(BETWEEN.with(RefCell::take));
    assert_eq!(room.first(), (20.0, 20.0, 1), "the send is on the worker");
    let judged = judge(&room.load_limits, &request(-100));
    assert_eq!(judged, held, "the mark stands beside the restate's word");
    // A report sampled behind the send states the worker at 12 again: over
    // the reopen mark of 10.
    let later = start + Duration::from_secs(1);
    let loads = room.loads(&[(0, 12)], later);
    room.admitted.reported(&loads, &room.clock, later);
    assert_eq!(room.first(), (12.0, 20.0, 1));
    let judged = judge(&room.load_limits, &request(-100));
    assert_eq!(judged, held, "12, over the reopen mark of 10");
}

#[test]
fn a_request_that_finds_a_load_limit_at_its_ceiling_does_not_fit_it() {
    let room = room(vec![queued_and_sent(4.0)], 1);
    let start = Instant::now();
    room.staffed(&room.loads(&[(0, 1)], start), start);
    let member = room
        .admitted
        .member_of(&room.load_limits, 0, (room.ids[0], 0))
        .expect("the worker is a member of its pool");
    let free = || room.load_limits.pools[0].free[0].load(Relaxed);
    assert_eq!(
        (member.load.over.load(Relaxed), free()),
        (0, 1),
        "under its mark"
    );
    assert_eq!(
        judge(&room.load_limits, &request(-100)),
        Some(Judged::Passed)
    );
    // The worker's next report reads its load at its mark.
    let later = start + Duration::from_secs(1);
    let loads = room.loads(&[(0, 4)], later);
    room.admitted.reported(&loads, &room.clock, later);
    assert_eq!(
        (member.load.over.load(Relaxed), free()),
        (super::over_bit(0, 0), 0),
        "the worker's word, and nobody has room"
    );
    let ((used, _), cap) = member.load.stated[0].read();
    assert_eq!((used, cap), (4.0, 4.0), "what the restate stated");
    assert!(!room.load_limits.open(), "the pass closed the latch");
    assert_eq!(
        judge(&room.load_limits, &request(-100)),
        Some(Judged::WouldHold)
    );
}

#[test]
fn a_request_that_finds_its_pool_emptied_has_no_room() {
    let room = room(vec![queued_and_sent(4.0)], 1);
    let start = Instant::now();
    room.staffed(&room.loads(&[(0, 1)], start), start);
    assert_eq!(
        judge(&room.load_limits, &request(-100)),
        Some(Judged::Passed)
    );
    let member = room
        .admitted
        .member_of(&room.load_limits, 0, (room.ids[0], 0))
        .expect("the worker is a member of its pool");
    // The worker is not ready: its restate counts it no more.
    room.workers[0].set_status(WorkerStatus::NotReady);
    room.admitted.swept(&room.clock, start);
    assert_eq!(member.load.over.load(Relaxed), super::NOT_READY);
    assert!(!room.overloaded(0));
    assert_eq!(room.load_limits.pools[0].free[0].load(Relaxed), 0);
    assert_eq!(room.first(), (0.0, 0.0, 0), "nobody is counted");
    assert_eq!(
        judge(&room.load_limits, &request(-100)),
        Some(Judged::WouldHold)
    );
}

#[test]
fn a_pools_first_worker_has_room_under_its_limit_though_over_its_reopen_mark() {
    // The limit is 4 and the reopen mark 2.
    let room = room(vec![queued_and_sent(4.0)], 1);
    let start = Instant::now();
    let judged = || judge(&room.load_limits, &request(-100));
    assert_eq!(judged(), Some(Judged::WouldHold), "nobody is counted");
    room.staffed(&room.loads(&[(0, 3)], start), start);
    assert_eq!(room.first(), (3.0, 4.0, 1));
    assert_eq!(judged(), Some(Judged::Passed), "under its limit");
    let stale = start + MAX_AGE + Duration::from_secs(1);
    room.admitted.swept(&room.clock, stale);
    assert_eq!(room.first(), (0.0, 0.0, 0));
    assert_eq!(judged(), Some(Judged::WouldHold), "nobody is counted");
    let fresh = room.loads(&[(0, 3)], stale);
    room.admitted.reported(&fresh, &room.clock, stale);
    assert_eq!(judged(), Some(Judged::Passed), "under its limit again");
}

#[test]
fn a_request_that_finds_a_load_limit_at_its_ceiling_takes_no_turn() {
    let room = room(vec![queued_and_sent(4.0)], 1);
    let start = Instant::now();
    room.staffed(&room.loads(&[(0, 1)], start), start);
    let part = Part::of(&request(-100));
    let out = || room.load_limits.pools[0].turns_out.load(Relaxed);
    assert!(room.load_limits.book(part, FIRST), "under its mark");
    assert_eq!(out(), 1, "its turn is out");
    room.load_limits.unbook(FIRST);
    assert_eq!(out(), 0, "the turn ended");
    // The worker's next report reads its load at its mark.
    let later = start + Duration::from_secs(1);
    let loads = room.loads(&[(0, 4)], later);
    room.admitted.reported(&loads, &room.clock, later);
    assert!(
        !room.load_limits.book(part, FIRST),
        "the worker is at its mark"
    );
    assert_eq!(out(), 0, "no turn stays out");
    assert_eq!(room.first(), (4.0, 4.0, 1), "nothing stays on the worker");
}

#[test]
fn a_request_that_finds_its_pool_emptied_takes_no_turn() {
    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let load_limits = vec![
        load_limit(&[(QUEUED, 1.0)], 4.0, None),
        load_limit(&[(CostTerm::SentRequests, 1.0)], 4.0, Some(&tally)),
    ];
    let room = room(load_limits, 1);
    let start = Instant::now();
    room.staffed(&room.loads(&[(0, 1)], start), start);
    let part = Part::of(&request(-100));
    let out = || room.load_limits.pools[0].turns_out.load(Relaxed);
    assert!(room.load_limits.book(part, FIRST), "under both marks");
    room.load_limits.unbook(FIRST);
    // The worker is not ready: neither load limit counts it.
    room.workers[0].set_status(WorkerStatus::NotReady);
    room.admitted.swept(&room.clock, start);
    assert!(!room.load_limits.book(part, FIRST), "nobody is counted");
    assert_eq!(out(), 0, "no turn stays out");
    let mut used = Vec::new();
    room.admitted.uses(|load_limit| used.push(load_limit.used));
    assert_eq!(used, [0.0, 0.0], "nothing stays on either load limit");
}

#[test]
fn two_turns_asked_at_once_take_the_one_worker_with_room_once() {
    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    // A request adds 7 to a worker's load. The first worker stands at 5 of
    // 10, and the second at its mark.
    let terms = [(QUEUED, 1.0), (CostTerm::SentRequests, 7.0)];
    let room = room(vec![load_limit(&terms, 10.0, Some(&tally))], 2);
    let start = Instant::now();
    room.staffed(&room.loads(&[(0, 5), (1, 10)], start), start);
    assert_eq!(room.first(), (15.0, 20.0, 2));
    let free = || room.load_limits.pools[0].free[0].load(Relaxed);
    let out = || room.load_limits.pools[0].turns_out.load(Relaxed);
    assert_eq!((free(), out()), (1, 0), "one worker has room");
    assert!(room.load_limits.open());
    let part = Part::of(&request(-100));
    // A second request asks its turn inside the first one's, behind the
    // first one's count.
    let booked = Rc::new(RefCell::new(Vec::new()));
    let (load_limits, inside) = (Arc::clone(&room.load_limits), Rc::clone(&booked));
    between(move || inside.borrow_mut().push(load_limits.book(part, FIRST)));
    assert!(room.load_limits.book(part, FIRST), "the first turn stands");
    drop(BETWEEN.with(RefCell::take));
    assert_eq!(*booked.borrow(), [false], "the second reads both counts");
    assert_eq!((free(), out()), (1, 1), "one turn out, no mark set");
    assert!(!room.load_limits.open(), "nobody is left");
    assert_eq!(room.first(), (15.0, 20.0, 2), "a turn is no load");
    room.load_limits.unbook(FIRST);
    assert!(room.load_limits.open(), "the turn ended");
}

/// A pool between two lists of its host is no pool with no worker. The
/// list that was asked falls, the pass finds no list of the pool, and the
/// load limits count nobody. The pool keeps the count its last list left, and
/// says once a pass that no list stands. A list that stands empty is the
/// pool with no worker.
#[test]
fn a_pool_between_two_lists_keeps_its_count_and_says_so_once_a_pass() {
    let mut room = room(vec![queued_and_sent(4.0)], 2);
    let start = Instant::now();
    assert!(
        !room.load_limits.unstaffed() && !room.load_limits.unlisted(),
        "not asked"
    );
    room.staffed(&room.loads(&[(0, 1), (1, 1)], start), start);
    assert_eq!(room.first(), (2.0, 8.0, 2));
    assert!(!room.load_limits.unstaffed() && !room.load_limits.unlisted());

    // The host holds the next list, and no request asked it yet.
    let next = list(2, 2);
    drop(std::mem::replace(&mut room.workers, Arc::clone(&next)));
    room.admitted.swept(&room.clock, start);
    assert_eq!(room.first(), (0.0, 0.0, 0), "the load limits count nobody");
    assert!(!room.load_limits.unstaffed(), "no pool with no worker");
    assert!(room.load_limits.unlisted(), "no list stands");
    assert!(!room.load_limits.unlisted(), "said once");
    room.admitted.swept(&room.clock, start);
    assert!(room.load_limits.unlisted(), "and again by the next pass");

    // The next list is asked: its workers stand in the pool.
    room.ids = next.iter().map(|worker| worker_id(&**worker)).collect();
    room.staffed(&room.loads(&[(0, 1), (1, 1)], start), start);
    assert_eq!(room.first(), (2.0, 8.0, 2));
    assert!(!room.load_limits.unstaffed() && !room.load_limits.unlisted());

    // A list that stands empty: the pool holds no worker at all.
    let empty = list(4, 0);
    drop(std::mem::replace(&mut room.workers, Arc::clone(&empty)));
    drop(next);
    room.ids.clear();
    room.staffed(&room.loads(&[], start), start);
    assert!(room.load_limits.unstaffed(), "its list stands empty");
    assert!(!room.load_limits.unlisted());

    // That list falls too. The pool holds no worker still, by the count
    // its last list left, whether the word that none stands was taken.
    drop(empty);
    drop(std::mem::replace(&mut room.workers, list(6, 2)));
    room.admitted.swept(&room.clock, start);
    assert!(room.load_limits.unstaffed(), "the last list stood empty");
    assert!(room.load_limits.unlisted(), "and no list stands");
    assert!(
        room.load_limits.unstaffed(),
        "the word taken, the count stays"
    );
}

/// Load limits no request asked (and no live list carried over to across a
/// pushed document) count no worker. A whole pass says of them what it says of
/// a pool between two lists, once: one ticket's turn has a list asked. The word
/// ends where a list is asked. A pool never asked beside one that was says
/// none: no request of its model asks it.
#[test]
fn load_limits_no_request_asked_say_once_a_pass_that_no_list_stands() {
    let room = room(vec![queued_and_sent(4.0)], 2);
    let start = Instant::now();
    assert!(!room.load_limits.unlisted(), "no pass ran");
    room.admitted.swept(&room.clock, start);
    assert!(!room.load_limits.unstaffed(), "no pool with no worker");
    assert!(room.load_limits.unlisted(), "no list was asked");
    assert!(!room.load_limits.unlisted(), "said once");
    room.admitted.swept(&room.clock, start);
    assert!(room.load_limits.unlisted(), "and again by the next pass");

    // The list is asked: its workers stand in the pool.
    room.admitted.swept(&room.clock, start);
    room.staffed(&room.loads(&[(0, 1), (1, 1)], start), start);
    assert_eq!(room.first(), (2.0, 8.0, 2));
    assert!(!room.load_limits.unstaffed() && !room.load_limits.unlisted());

    // A second load limit reads the other pool, which no request asks.
    let other = LoadLimitRule {
        pool: 1,
        ..queued_and_sent(4.0)
    };
    let room = self::room(vec![queued_and_sent(4.0), other], 2);
    room.admitted.swept(&room.clock, start);
    room.staffed(&room.loads(&[(0, 1), (1, 1)], start), start);
    assert!(
        !room.load_limits.unlisted(),
        "the word of load limits not asked ended"
    );
    room.admitted.swept(&room.clock, start);
    assert!(
        !room.load_limits.unlisted(),
        "the pool never asked says none"
    );
}

/// A send that no count of sends takes, of a pick its sessions rule keeps
/// from the profile, is in its load limit from its dispatch on and behind each
/// restate: the admissions' own count states it there. It stands beside a
/// send its side's count holds, in one sum. A report sampled behind the
/// two ends both.
#[test]
fn a_send_kept_from_its_profile_counts_until_the_report_that_states_it() {
    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let terms = [(CostTerm::SentRequests, 1.0), (CostTerm::SentTokens, 0.5)];
    let room = keeping(&terms, 1000.0, &tally, 1);
    let start = Instant::now();
    room.staffed(&room.loads(&[(0, 0)], start), start);
    let sent = start + Duration::from_secs(1);
    room.send_untold(0, 300, sent);
    assert_eq!(
        room.first().0,
        151.0,
        "one request and 300 tokens, with no restate"
    );
    let facts = RequestFacts::default();
    assert!(!tally.pass(&facts).holds_any(), "no count of sends took it");
    // Each restate reads the send in the admissions' own count: once.
    room.admitted.swept(&room.clock, sent);
    assert_eq!(room.first().0, 151.0, "behind a restate");
    room.admitted
        .swept(&room.clock, sent + Duration::from_millis(500));
    assert_eq!(room.first().0, 151.0, "and behind the next");
    // A send its stages hear stands beside it, in its side's count.
    room.send(&tally, 0, 100, sent);
    room.admitted
        .swept(&room.clock, sent + Duration::from_millis(600));
    assert_eq!(room.first().0, 202.0, "the two counts, one sum");
    // A report sampled behind both states them: each count lets go.
    let reported = sent + Duration::from_secs(1);
    let loads = room.loads(&[(0, 0)], reported);
    room.admitted.reported(&loads, &room.clock, reported);
    assert_eq!(room.first().0, 0.0, "ended by the report");
}

/// A later engine goes on from the admissions' own count of sends: a send
/// the standing engine counted there is in the later one's load limit at its
/// first restate. So under the same two settings, by the standing count's
/// entries, and under two others, by a copy of the sends that stand. The
/// step is the own counts' ([`Admitted::succeed_untold`]), which an
/// engine runs with its rule for a count's ends: here with none, as
/// under a document that states no load limit. The cases of a push hold that
/// rule (`engine::in_process::admitted::tests::ended`).
#[test]
fn a_later_engine_goes_on_from_the_admissions_own_count_of_sends() {
    let terms = [(CostTerm::SentRequests, 1.0)];
    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let standing = keeping(&terms, 4.0, &tally, 1);
    let start = Instant::now();
    standing.staffed(&standing.loads(&[(0, 0)], start), start);
    let sent = start + Duration::from_secs(1);
    standing.send_untold(0, 0, sent);
    let limited = SentSettings {
        ttl_ms: Some(9_000),
        ..SentSettings::default()
    };
    for settings in [SentSettings::default(), limited] {
        let tally = Arc::new(DispatchCredit::new(settings));
        let later = keeping(&terms, 4.0, &tally, 1);
        let stood = Some(&standing.admitted);
        later.admitted.succeed_untold(stood, |_, _| {});
        later.staffed(&later.loads(&[(0, 0)], start), sent);
        assert_eq!(later.first().0, 1.0, "{settings:?}");
    }
}

/// One kept send to the first worker of `room` at `at`, told as
/// [`Room::send_untold`] tells one, and its lease: an end names it.
fn kept_send(room: &Room, at: Instant) -> Lease {
    let lease = Lease {
        issued_micros: room.clock.micros(at),
        ..Lease::default()
    };
    let target = Target {
        id: room.ids[0],
        ..Target::default()
    };
    room.admitted
        .dispatched_untold(&lease, &target, Side::Single, 0, &|| true);
    let part = Part {
        tokens: 0,
        uncached: 0,
    };
    room.admitted.sent(room.ids[0], 0, part);
    lease
}

/// A kept send told to the standing admissions behind the take-over, as
/// its worker's first, lands in the entries both own counts read: the
/// later count follows the standing one under the same two settings. So
/// the later load limit reads it beside a send of its own, and the end of the
/// early send, told to the later admissions, finds its row.
#[test]
fn a_kept_send_told_to_the_standing_engine_behind_the_take_over_ends_in_its_own_row() {
    let terms = [(CostTerm::SentRequests, 1.0)];
    let own = || Arc::new(DispatchCredit::new(SentSettings::default()));
    let standing = keeping(&terms, 4.0, &own(), 1);
    let later = keeping(&terms, 4.0, &own(), 1);
    let stood = Some(&standing.admitted);
    later.admitted.succeed_untold(stood, |_, _| {});
    let start = Instant::now();
    later.staffed(&later.loads(&[(0, 0)], start), start);
    let second = |after: u64| start + Duration::from_secs(after);
    let early = kept_send(&standing, second(1));
    kept_send(&later, second(2));
    later.admitted.swept(&later.clock, second(2));
    assert_eq!(later.first().0, 2.0, "a send told to either engine");
    let went = (later.ids[0], 0);
    later.admitted.untold_ended(&early, went, Side::Single);
    later.admitted.swept(&later.clock, second(3));
    assert_eq!(later.first().0, 1.0, "the early send's end finds its row");
}

/// A second push under the same two settings: the next own count follows
/// the count its standing one follows, so the three read one set of
/// entries and no chain of followers grows. A push's second run finds
/// the count as the first left it. A count under two other settings takes
/// its copy of the count the standing one follows.
#[test]
fn an_own_count_follows_the_count_its_standing_one_follows() {
    let terms = [(CostTerm::SentRequests, 1.0)];
    let own = |settings| Arc::new(DispatchCredit::new(settings));
    let plain = SentSettings::default();
    let rooms = [(); 3].map(|()| keeping(&terms, 4.0, &own(plain), 1));
    for at in [1, 2] {
        // Both runs of a push.
        for _ in 0..2 {
            let stood = Some(&rooms[at - 1].admitted);
            rooms[at].admitted.succeed_untold(stood, |_, _| {});
        }
    }
    let last = &rooms[2];
    let start = Instant::now();
    last.staffed(&last.loads(&[(0, 0)], start), start);
    let second = |after: u64| start + Duration::from_secs(after);
    let first = kept_send(&rooms[0], second(1));
    last.admitted.swept(&last.clock, second(1));
    assert_eq!(last.first().0, 1.0, "a send told to the first engine");
    let limited = SentSettings {
        ttl_ms: Some(9_000),
        ..plain
    };
    let copied = keeping(&terms, 4.0, &own(limited), 1);
    let stood = Some(&last.admitted);
    copied.admitted.succeed_untold(stood, |_, _| {});
    copied.staffed(&copied.loads(&[(0, 0)], start), second(1));
    assert_eq!(copied.first().0, 1.0, "a copy of the followed count");
    let went = (last.ids[0], 0);
    last.admitted.untold_ended(&first, went, Side::Single);
    last.admitted.swept(&last.clock, second(2));
    assert_eq!(last.first().0, 0.0, "and its end, told to the last");
}

/// A worker that leaves takes its sends out of the admissions' own count,
/// as out of a count of sends: that count hears the change of membership,
/// and the load limit's next restate reads the worker's row empty.
#[test]
fn a_worker_that_leaves_takes_its_sends_out_of_the_admissions_own_count() {
    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let room = keeping(&[(CostTerm::SentRequests, 1.0)], 4.0, &tally, 2);
    let start = Instant::now();
    room.staffed(&room.loads(&[(0, 0), (1, 0)], start), start);
    let sent = start + Duration::from_secs(1);
    room.send_untold(0, 0, sent);
    room.send_untold(1, 0, sent);
    room.admitted.swept(&room.clock, sent);
    assert_eq!(room.first().0, 2.0, "a send to each worker");
    room.admitted.membership(&Membership::Removed(room.ids[0]));
    room.admitted
        .swept(&room.clock, sent + Duration::from_millis(100));
    assert_eq!(room.first().0, 1.0, "the leaver's send left with its row");
}

#[test]
fn an_encoder_limit_never_holds_a_ticket() {
    let encoders = LoadLimitRule {
        pool: LoadLimits::ENCODERS,
        ..load_limit(&[(QUEUED, 1.0)], 4.0, None)
    };
    let room = room(vec![queued_and_sent(4.0), encoders], 2);
    let start = Instant::now();
    let part = Part::of(&request(-100));
    // A snapshot: each prefill reports one request, and each encoder of
    // `encoders` what is stated beside it.
    let reports = |encoders: &[(&Arc<dyn Worker>, i32)]| {
        let stated = |url: &str, queued: i32| {
            let mut report = one_rank_load_reqs_only(queued, 0.0, 0.0);
            report.sampled_at = Some(start);
            (url.to_owned(), report)
        };
        let prefills = room.workers.iter().map(|worker| stated(worker.url(), 1));
        let encoders = encoders.iter();
        let encoders = encoders.map(|(worker, queued)| stated(worker.url(), *queued));
        LoadSnapshot::from_loads_for_test(prefills.chain(encoders).collect())
    };
    // A list of the encoders is asked first, under `loads`.
    let asked = |list: &Arc<[Arc<dyn Worker>]>, loads: &LoadSnapshot| {
        let ids: Vec<WorkerId> = list.iter().map(|worker| worker_id(&**worker)).collect();
        let (admitted, clock, pool) = (&room.admitted, &room.clock, LoadLimits::ENCODERS);
        admitted.staffed(
            &room.load_limits,
            (pool, Phase::Prefill),
            (list, &ids, None),
            Some(loads),
            clock,
            start,
        );
    };
    let closes_nothing = |why: &str| {
        assert!(
            room.load_limits.open() && room.load_limits.candidate(part),
            "{why}"
        );
        let (unstaffed, unlisted) = (room.load_limits.unstaffed(), room.load_limits.unlisted());
        assert!(!unstaffed && !unlisted, "{why}: no word for a ticket");
    };

    room.staffed(&reports(&[]), start);
    closes_nothing("no list of the encoders was asked");

    let empty = list(10, 0);
    asked(&empty, &reports(&[]));
    closes_nothing("the encoders' list stands empty");

    let one = list(10, 1);
    asked(&one, &reports(&[(&one[0], 4)]));
    closes_nothing("a report-only limit cannot hold a ticket");

    // No list of the encoders stands: the encoder's word went with the list.
    drop((empty, one));
    room.admitted.swept(&room.clock, start);
    closes_nothing("between two lists of the encoders");
    room.admitted.swept(&room.clock, start);
    closes_nothing("and at each later pass");

    // The next list's encoder reports three: over the reopen mark of two,
    // and under the limit of four.
    let next = list(20, 1);
    asked(&next, &reports(&[(&next[0], 3)]));
    assert!(
        room.load_limits.open() && room.load_limits.candidate(part),
        "under its limit the next list's encoder has room"
    );
}

/// A worker that leaves its host is among the workers a pool took no more:
/// the one that is removed, the one that is replaced, and each one that a
/// snapshot of the standing ids leaves out. The set takes a new number
/// where a pool takes a worker, and keeps its number where one leaves: a
/// worker that leaves turns no list's kept no into a yes.
#[test]
fn a_worker_that_leaves_is_among_the_workers_a_pool_took_no_more() {
    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let room = keeping(&[(CostTerm::SentRequests, 1.0)], 4.0, &tally, 4);
    let one = |id: &WorkerId| room.admitted.lists_one(&[*id]);
    let listed = || room.ids.iter().map(one).collect::<Vec<_>>();
    assert_eq!(listed(), [false; 4], "no pool took a list");
    let unasked = room.admitted.listed_born();
    let start = Instant::now();
    room.staffed(&room.loads(&[(0, 0)], start), start);
    assert_eq!(listed(), [true; 4], "the pool's first list");
    let took = room.admitted.listed_born();
    assert!(took > unasked, "the pool took four workers");
    room.admitted.membership(&Membership::Removed(room.ids[0]));
    let replaced = Membership::Replaced {
        old: room.ids[1],
        new: WorkerId(9_001),
    };
    room.admitted.membership(&replaced);
    assert_eq!(listed(), [false, false, true, true]);
    room.admitted
        .membership(&Membership::Snapshot(&room.ids[3..]));
    assert_eq!(listed(), [false, false, false, true], "the one that stands");
    assert_eq!(room.admitted.listed_born(), took, "nobody was taken since");
}

/// Whether `admitted` hears each of `changes` within `wait` while this
/// thread holds the restates' lock. A second thread tells them, and ends
/// inside the wait only where none of them asks that lock. The lock is
/// given back ahead of the join: a change that asks it ends behind the
/// wait, and hangs no case.
fn heard_under_the_lock(admitted: &Admitted, changes: &[Membership<'_>], wait: Duration) -> bool {
    thread::scope(|scope| {
        let held = admitted.kept.lock();
        let teller = scope.spawn(|| {
            for change in changes {
                admitted.membership(change);
            }
        });
        let until = Instant::now() + wait;
        while !teller.is_finished() && Instant::now() < until {
            thread::sleep(Duration::from_millis(1));
        }
        let heard = teller.is_finished();
        drop(held);
        heard
    })
}

/// A change that can take no worker from the set asks no lock: a snapshot
/// and a removed id while no pool took a list, each kind that names no
/// leaver, and a removed or replaced id that no pool took. A listed worker
/// that leaves is written under the lock, as every write of the set is.
#[test]
fn a_change_that_takes_no_listed_worker_asks_no_lock() {
    const LONG: Duration = Duration::from_secs(5);
    const SHORT: Duration = Duration::from_millis(100);
    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let room = keeping(&[(CostTerm::SentRequests, 1.0)], 4.0, &tally, 4);
    let (admitted, ids) = (&room.admitted, &room.ids);
    let unasked = [Membership::Snapshot(&ids[3..]), Membership::Removed(ids[0])];
    assert!(
        heard_under_the_lock(admitted, &unasked, LONG),
        "no pool took a list: the set is empty"
    );
    let start = Instant::now();
    room.staffed(&room.loads(&[(0, 0)], start), start);
    let (models, stranger) = ([MODEL.to_owned()], WorkerId(9_001));
    let nobody_leaves = [
        Membership::Added(stranger),
        Membership::Relabelled(ids[0]),
        Membership::Resized(ids[0]),
        Membership::left(ids[0], &models),
        Membership::Removed(stranger),
        Membership::replaced(stranger, WorkerId(9_002)),
    ];
    assert!(
        heard_under_the_lock(admitted, &nobody_leaves, LONG),
        "no listed worker leaves"
    );
    assert!(admitted.lists_one(&ids[..1]), "the first worker stands");
    let leaves = [Membership::Removed(ids[0])];
    assert!(
        !heard_under_the_lock(admitted, &leaves, SHORT),
        "a listed worker's leave waits for the lock"
    );
    assert!(!admitted.lists_one(&ids[..1]), "and is written behind it");
}

/// A snapshot keeps each listed worker it names, in whatever order it
/// names them and beside ids that no pool took, and each listed worker it
/// leaves out leaves the set: the set is tested against a sorted copy of
/// the snapshot's ids.
#[test]
fn a_snapshot_in_any_order_keeps_the_listed_workers_it_names() {
    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let room = keeping(&[(CostTerm::SentRequests, 1.0)], 4.0, &tally, 6);
    let one = |id: &WorkerId| room.admitted.lists_one(&[*id]);
    let listed = || room.ids.iter().map(one).collect::<Vec<_>>();
    let start = Instant::now();
    room.staffed(&room.loads(&[(0, 0)], start), start);
    assert_eq!(listed(), [true; 6], "the pool's first list");
    let took = room.admitted.listed_born();
    // Every listed worker and two ids that no pool took, the greatest id
    // first: an order that a search of ascending ids misses.
    let mut all = room.ids.clone();
    all.extend([WorkerId(0), WorkerId(u64::MAX)]);
    all.sort_unstable_by_key(|id| Reverse(id.0));
    room.admitted.membership(&Membership::Snapshot(&all));
    assert_eq!(listed(), [true; 6], "each listed worker is named");
    // Three of them beside a stranger, in no order.
    let some = [room.ids[4], WorkerId(9_001), room.ids[0], room.ids[2]];
    room.admitted.membership(&Membership::Snapshot(&some));
    assert_eq!(listed(), [true, false, true, false, true, false]);
    assert_eq!(room.admitted.listed_born(), took, "nobody was taken since");
}

#[test]
fn a_booked_send_reaches_every_admission_that_counts_its_worker() {
    let max_age = u64::try_from(MAX_AGE.as_micros()).expect("a few seconds");
    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let rules = || {
        vec![load_limit(
            &[(CostTerm::SentRequests, 1.0)],
            4.0,
            Some(&tally),
        )]
    };
    let mut admitted = Admitted::new(2, max_age);
    admitted.admit("batch", (i32::MIN, -1), rules(), COUNT_ONLY, [0]);
    admitted.admit("other", (i32::MIN, -1), rules(), COUNT_ONLY, [1]);
    let rooms = [0, 1].map(|admission| admitted.load_limits(admission, MODEL));
    let rooms = rooms.map(|room| room.expect("the admission is on"));
    let workers = list(0, 1);
    let ids: Vec<_> = workers.iter().map(|worker| worker_id(&**worker)).collect();
    let (clock, now) = (DecisionClock::new(), Instant::now());
    let staff = |room: &Arc<LoadLimits>| {
        admitted.staffed(
            room,
            (0, Phase::Single),
            (&workers, &*ids, None),
            None,
            &clock,
            now,
        );
    };
    staff(&rooms[0]);
    let loads = || super::booked::tests::on_workers(&admitted).0;
    let part = Part {
        tokens: 100,
        uncached: 0,
    };
    let picked = Target {
        id: ids[0],
        ..Target::default()
    };
    let key = Key::Seed(7);
    assert!(admitted.record(key, &rooms[0], part, FIRST, &picked));
    staff(&rooms[1]);
    assert_eq!(
        loads(),
        [[1.0], [0.0]],
        "the pick stands on its own admission's member"
    );
    assert!(admitted.sent_booked((admitted.generation, key), FIRST, (ids[0], 0), (part, None)));
    assert_eq!(
        loads(),
        [[1.0], [1.0]],
        "the other admission's member takes the send"
    );
    assert!(admitted.record(key, &rooms[0], part, FIRST, &picked));
    assert!(admitted.sent_booked((admitted.generation, key), FIRST, (ids[0], 0), (part, None)));
    assert_eq!(loads(), [[2.0], [2.0]], "both memberships predate the pick");
    admitted.sent(ids[0], 0, part);
    assert_eq!(loads(), [[3.0], [3.0]], "an unbooked send reaches both");
}

struct IncrementalSink;

impl LoadSink for IncrementalSink {
    fn record(&self, _: &Arc<dyn Worker>, _: i32, _: &WorkerLoadResponse, _: Instant, _: Instant) {}
    fn poll_mode(&self, _: &Arc<dyn Worker>, _: Instant, _: Duration) -> PollMode {
        PollMode::Suppressed
    }
    fn report(&self, _: &[PolledMember<'_>], _: Instant) -> PolledRanks {
        PolledRanks::default()
    }
    fn report_empty(&self, _: &[PolledMember<'_>], _: Instant) -> Vec<i32> {
        Vec::new()
    }
    fn fetch_failed(&self, _: &[Arc<dyn Worker>], _: Instant) {}
    fn forget(&self, _: &Arc<dyn Worker>) {}
    fn reset(&self) {}
}

struct QueuedSample(i32);

impl LoadRecord for QueuedSample {
    fn age(&self) -> Duration {
        Duration::ZERO
    }
    fn telemetry(&self) -> LoadTelemetry {
        LoadTelemetry::all()
    }
    fn fields(&self) -> SchedulerLoadSnapshot {
        SchedulerLoadSnapshot {
            dp_rank: 0,
            num_running_reqs: 1,
            num_waiting_reqs: self.0,
            ..Default::default()
        }
    }
    fn values_sent(&self) -> usize {
        0
    }
    fn engine_silence(&self) -> Option<Duration> {
        None
    }
    fn reports_every_step(&self) -> bool {
        false
    }
    fn prefill_pending(&self) -> Option<u64> {
        None
    }
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn a_single_worker_load_publish_reads_only_the_changed_worker() {
    use std::sync::atomic::AtomicUsize;

    const FLEET: usize = 64;
    let registry = Arc::new(WorkerRegistry::new());
    let mut workers: Vec<Arc<dyn Worker>> = Vec::with_capacity(FLEET);
    let mut reads: Vec<Arc<AtomicUsize>> = Vec::with_capacity(FLEET);
    for at in 0..FLEET {
        let count = Arc::new(AtomicUsize::new(0));
        let w = counting_url_reads(
            ready_worker(&format!("http://worker-{at}:8000"), MODEL),
            Arc::clone(&count),
        );
        assert!(registry.register(Arc::clone(&w)).is_some());
        workers.push(w);
        reads.push(count);
    }
    let monitor = Arc::new(WorkerMonitor::with_sink(
        registry,
        Arc::new(IncrementalSink),
        60,
        false,
        false,
    ));
    let clock = DecisionClock::new();
    let now = Instant::now();
    for worker in &workers {
        monitor.apply_pushed_load(worker, 0, &QueuedSample(1), now);
    }
    monitor.flush_pushed_for_test();
    let initial = monitor.load_snapshot();

    let max_age = u64::try_from(MAX_AGE.as_micros()).expect("a few seconds");
    let mut admitted = Admitted::new(1, max_age);
    admitted.admit(
        "batch",
        (i32::MIN, -1),
        vec![load_limit(&[(QUEUED, 1.0)], 5.0, None)],
        COUNT_ONLY,
        [0],
    );
    let load_limits = admitted.load_limits(0, MODEL).expect("admission on");
    let list: Arc<[Arc<dyn Worker>]> = workers.clone().into();
    let ids: Vec<_> = list.iter().map(|w| worker_id(&**w)).collect();
    admitted.staffed(
        &load_limits,
        (0, Phase::Single),
        (&list, &*ids, None),
        Some(&initial),
        &clock,
        now,
    );
    admitted.reported(&initial, &clock, now);

    // Push a single worker's load past its ceiling and reset read counters before intake.
    let later = now + Duration::from_millis(10);
    monitor.apply_pushed_load(&workers[0], 0, &QueuedSample(6), later);
    monitor.flush_pushed_for_test();
    let next = monitor.load_snapshot();
    for count in &reads {
        count.store(0, Relaxed);
    }

    admitted.reported(&next, &clock, later);

    let verdicts = admitted.verdicts(&load_limits, Some(-100));
    assert_eq!(verdicts.overloaded(Role::Single, (ids[0], 0)), Some(true));
    assert_eq!(verdicts.overloaded(Role::Single, (ids[1], 0)), Some(false));
    let unchanged_reads: usize = reads[1..].iter().map(|c| c.load(Relaxed)).sum();
    assert_eq!(
        unchanged_reads, 0,
        "unchanged workers must not be re-read on a single-worker load publish"
    );

    // Coalesced snapshots within the delta window read only the workers changed across them.
    let t2 = later + Duration::from_millis(10);
    for idx in [2, 3, 4] {
        monitor.apply_pushed_load(&workers[idx], 0, &QueuedSample(6), t2);
        monitor.flush_pushed_for_test();
    }
    let coalesced = monitor.load_snapshot();
    for count in &reads {
        count.store(0, Relaxed);
    }
    admitted.reported(&coalesced, &clock, t2);
    let verdicts = admitted.verdicts(&load_limits, Some(-100));
    for idx in [2, 3, 4] {
        assert_eq!(verdicts.overloaded(Role::Single, (ids[idx], 0)), Some(true));
    }
    let untouched: usize = reads
        .iter()
        .enumerate()
        .filter(|&(i, _)| ![2, 3, 4].contains(&i))
        .map(|(_, c)| c.load(Relaxed))
        .sum();
    assert_eq!(
        untouched, 0,
        "coalesced publish must skip unchanged workers"
    );

    // Skipping past the delta window falls back to a full scan and applies every change.
    let t3 = t2 + Duration::from_millis(10);
    monitor.apply_pushed_load(&workers[1], 0, &QueuedSample(1), t3);
    monitor.flush_pushed_for_test();
    for worker in &workers[5..15] {
        monitor.apply_pushed_load(worker, 0, &QueuedSample(6), t3);
        monitor.flush_pushed_for_test();
    }
    let gapped = monitor.load_snapshot();
    admitted.reported(&gapped, &clock, t3);
    let verdicts = admitted.verdicts(&load_limits, Some(-100));
    for &id in &ids[5..15] {
        assert_eq!(verdicts.overloaded(Role::Single, (id, 0)), Some(true));
    }

    // Publish worker 0's fresh sample well before t3's reports expire (accounting for the 20 ms
    // HTTP pushed-sample margin), then assert refresh() expires worker 1 without restating 0.
    let t4 = t3 + MAX_AGE - Duration::from_millis(50);
    monitor.apply_pushed_load(&workers[0], 0, &QueuedSample(1), t4);
    monitor.flush_pushed_for_test();
    admitted.reported(&monitor.load_snapshot(), &clock, t4);
    let verdicts = admitted.verdicts(&load_limits, Some(-100));
    assert_eq!(
        verdicts.overloaded(Role::Single, (ids[1], 0)),
        Some(false),
        "worker 1 must still be fresh before refresh"
    );
    let restates_0 = admitted
        .member_of(&load_limits, 0, (ids[0], 0))
        .expect("member 0")
        .load
        .restating
        .load(Relaxed);
    let restates_1 = admitted
        .member_of(&load_limits, 0, (ids[1], 0))
        .expect("member 1")
        .load
        .restating
        .load(Relaxed);
    let after_expiry = t3 + MAX_AGE + Duration::from_millis(1);
    for count in &reads {
        count.store(0, Relaxed);
    }
    admitted.refresh(&clock, after_expiry);
    let verdicts = admitted.verdicts(&load_limits, Some(-100));
    assert_eq!(
        verdicts.overloaded(Role::Single, (ids[1], 0)),
        Some(true),
        "expired worker must become overloaded across refresh"
    );
    assert_eq!(verdicts.overloaded(Role::Single, (ids[0], 0)), Some(false));
    assert!(
        admitted
            .member_of(&load_limits, 0, (ids[1], 0))
            .expect("member 1")
            .load
            .restating
            .load(Relaxed)
            > restates_1,
        "expired worker must be restated by refresh"
    );
    assert_eq!(
        admitted
            .member_of(&load_limits, 0, (ids[0], 0))
            .expect("member 0")
            .load
            .restating
            .load(Relaxed),
        restates_0,
        "fresh worker must not be restated by refresh"
    );
    assert_eq!(reads[0].load(Relaxed), 0);
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn a_worker_restored_by_a_sweep_reads_its_report_at_the_next_unrelated_publish() {
    let registry = Arc::new(WorkerRegistry::new());
    let a2 = ready_worker("http://restore-0:8000", MODEL);
    let other = ready_worker("http://restore-1:8000", MODEL);
    let a1 = ready_worker("http://restore-0:8000", MODEL);
    assert!(registry.register(Arc::clone(&a2)).is_some());
    assert!(registry.register(Arc::clone(&other)).is_some());
    let monitor = Arc::new(WorkerMonitor::with_sink(
        registry,
        Arc::new(IncrementalSink),
        60,
        false,
        false,
    ));

    let clock = DecisionClock::new();
    let t0 = Instant::now();
    monitor.apply_pushed_load(&a2, 0, &QueuedSample(6), t0);
    monitor.apply_pushed_load(&other, 0, &QueuedSample(1), t0);
    monitor.flush_pushed_for_test();
    let s0 = monitor.load_snapshot();

    let max_age = u64::try_from(MAX_AGE.as_micros()).expect("a few seconds");
    let mut admitted = Admitted::new(1, max_age);
    admitted.admit(
        "batch",
        (i32::MIN, -1),
        vec![load_limit(&[(QUEUED, 1.0)], 5.0, None)],
        COUNT_ONLY,
        [0],
    );
    let load_limits = admitted.load_limits(0, MODEL).expect("admission on");
    let current_list: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&a2), Arc::clone(&other)]);
    let current_ids = [worker_id(&*a2), worker_id(&*other)];
    admitted.staffed(
        &load_limits,
        (0, Phase::Single),
        (&current_list, &current_ids, None),
        Some(&s0),
        &clock,
        t0,
    );
    admitted.reported(&s0, &clock, t0);
    assert_eq!(
        admitted
            .verdicts(&load_limits, Some(-100))
            .overloaded(Role::Single, (current_ids[0], 0)),
        Some(true)
    );

    // An older list naming a1 wins until it drops and a sweep restores a2 without reading a snapshot.
    let t1 = t0 + Duration::from_millis(10);
    let old_list: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&a1)]);
    let old_ids = [worker_id(&*a1)];
    admitted.staffed(
        &load_limits,
        (0, Phase::Single),
        (&old_list, &old_ids, None),
        None,
        &clock,
        t1,
    );
    drop(old_list);
    admitted.swept(&clock, t1);

    // The next publish changes only `other`; a2 must still recover its overloaded report.
    let t2 = t1 + Duration::from_millis(10);
    monitor.apply_pushed_load(&other, 0, &QueuedSample(2), t2);
    monitor.flush_pushed_for_test();
    admitted.reported(&monitor.load_snapshot(), &clock, t2);
    assert_eq!(
        admitted
            .verdicts(&load_limits, Some(-100))
            .overloaded(Role::Single, (current_ids[0], 0)),
        Some(true),
        "restored worker must recover its report on the next unrelated publish"
    );
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn joining_an_empty_or_new_list_does_not_rebuild_existing_workers_url_index() {
    use std::sync::atomic::AtomicUsize;

    const EXISTING: usize = 16;
    let registry = Arc::new(WorkerRegistry::new());
    let mut workers: Vec<Arc<dyn Worker>> = Vec::with_capacity(EXISTING);
    let mut reads: Vec<Arc<AtomicUsize>> = Vec::with_capacity(EXISTING);
    for at in 0..EXISTING {
        let count = Arc::new(AtomicUsize::new(0));
        let w = counting_url_reads(
            ready_worker(&format!("http://join-existing-{at}:8000"), MODEL),
            Arc::clone(&count),
        );
        assert!(registry.register(Arc::clone(&w)).is_some());
        workers.push(w);
        reads.push(count);
    }
    let extra = ready_worker("http://join-extra:8000", "model-b");
    assert!(registry.register(Arc::clone(&extra)).is_some());
    let monitor = Arc::new(WorkerMonitor::with_sink(
        registry,
        Arc::new(IncrementalSink),
        60,
        false,
        false,
    ));

    let clock = DecisionClock::new();
    let now = Instant::now();
    for worker in &workers {
        monitor.apply_pushed_load(worker, 0, &QueuedSample(1), now);
    }
    monitor.flush_pushed_for_test();
    let initial = monitor.load_snapshot();

    let max_age = u64::try_from(MAX_AGE.as_micros()).expect("a few seconds");
    let mut admitted = Admitted::new(2, max_age);
    admitted.admit(
        "batch-a",
        (i32::MIN, -1),
        vec![load_limit(&[(QUEUED, 1.0)], 5.0, None)],
        COUNT_ONLY,
        [0],
    );
    admitted.admit(
        "batch-b",
        (i32::MIN, -1),
        vec![load_limit(&[(QUEUED, 1.0)], 5.0, None)],
        COUNT_ONLY,
        [1],
    );
    let lim_a = admitted.load_limits(0, MODEL).expect("admission a");
    let lim_b = admitted.load_limits(1, "model-b").expect("admission b");
    let list_a: Arc<[Arc<dyn Worker>]> = workers.clone().into();
    let ids_a: Vec<_> = list_a.iter().map(|w| worker_id(&**w)).collect();
    admitted.staffed(
        &lim_a,
        (0, Phase::Single),
        (&list_a, &*ids_a, None),
        Some(&initial),
        &clock,
        now,
    );

    for count in &reads {
        count.store(0, Relaxed);
    }
    let empty: Arc<[Arc<dyn Worker>]> = Arc::from([]);
    admitted.staffed(
        &lim_b,
        (0, Phase::Single),
        (&empty, &[], None),
        None,
        &clock,
        now,
    );
    let empty_reads: usize = reads.iter().map(|c| c.load(Relaxed)).sum();
    assert_eq!(
        empty_reads, 0,
        "joining an empty list must not rebuild the URL index for existing workers"
    );

    let list_b: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&extra)]);
    let ids_b = [worker_id(&*extra)];
    admitted.staffed(
        &lim_b,
        (0, Phase::Single),
        (&list_b, &ids_b, None),
        None,
        &clock,
        now,
    );
    let new_list_reads: usize = reads.iter().map(|c| c.load(Relaxed)).sum();
    assert_eq!(
        new_list_reads, 0,
        "joining a new list must not rebuild the URL index for existing workers"
    );

    // Incremental publication after incremental joins still routes updates via `by_url`.
    admitted.reported(&initial, &clock, now);
    let later = now + Duration::from_millis(10);
    monitor.apply_pushed_load(&extra, 0, &QueuedSample(6), later);
    monitor.flush_pushed_for_test();
    for count in &reads {
        count.store(0, Relaxed);
    }
    admitted.reported(&monitor.load_snapshot(), &clock, later);
    assert_eq!(
        admitted
            .verdicts(&lim_b, Some(-100))
            .overloaded(Role::Single, (ids_b[0], 0)),
        Some(true)
    );
    let incremental_reads: usize = reads.iter().map(|c| c.load(Relaxed)).sum();
    assert_eq!(incremental_reads, 0);
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn a_health_flip_mid_restate_leaves_no_membership_stale_across_a_sweep() {
    let registry = Arc::new(WorkerRegistry::new());
    let worker = ready_worker("http://flip-0:8000", MODEL);
    assert!(registry.register(Arc::clone(&worker)).is_some());
    let monitor = Arc::new(WorkerMonitor::with_sink(
        registry,
        Arc::new(IncrementalSink),
        60,
        false,
        false,
    ));

    let clock = DecisionClock::new();
    let t0 = Instant::now();
    monitor.apply_pushed_load(&worker, 0, &QueuedSample(1), t0);
    monitor.flush_pushed_for_test();
    let s0 = monitor.load_snapshot();

    let max_age = u64::try_from(MAX_AGE.as_micros()).expect("a few seconds");
    let mut admitted = Admitted::new(2, max_age);
    admitted.admit(
        "adm-0",
        (i32::MIN, -1),
        vec![load_limit(&[(QUEUED, 1.0)], 5.0, None)],
        COUNT_ONLY,
        [0],
    );
    admitted.admit(
        "adm-1",
        (i32::MIN, -1),
        vec![load_limit(&[(QUEUED, 1.0)], 5.0, None)],
        COUNT_ONLY,
        [1],
    );
    let lim0 = admitted.load_limits(0, MODEL).expect("adm-0");
    let lim1 = admitted.load_limits(1, "model-b").expect("adm-1");
    let list: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&worker)]);
    let ids = [worker_id(&*worker)];
    admitted.staffed(
        &lim0,
        (0, Phase::Single),
        (&list, &ids, None),
        Some(&s0),
        &clock,
        t0,
    );
    admitted.staffed(
        &lim1,
        (0, Phase::Single),
        (&list, &ids, None),
        Some(&s0),
        &clock,
        t0,
    );
    admitted.reported(&s0, &clock, t0);

    // Flip worker health between the first and second membership during restate.
    let t1 = t0 + Duration::from_millis(10);
    monitor.apply_pushed_load(&worker, 0, &QueuedSample(2), t1);
    monitor.flush_pushed_for_test();
    let s1 = monitor.load_snapshot();
    let flipped = Arc::clone(&worker);
    let mut once = true;
    between(move || {
        if once {
            once = false;
            flipped.set_status(WorkerStatus::NotReady);
        }
    });
    admitted.reported(&s1, &clock, t1);
    BETWEEN.with(|slot| *slot.borrow_mut() = None);

    // A report-only sweep must reconcile every membership to NotReady.
    admitted.swept(&clock, t1 + Duration::from_secs(1));
    let m0 = admitted
        .member_of(&lim0, 0, (ids[0], 0))
        .expect("member in adm-0");
    let m1 = admitted
        .member_of(&lim1, 0, (ids[0], 0))
        .expect("member in adm-1");
    assert_ne!(
        m0.load.over.load(Relaxed) & super::NOT_READY,
        0,
        "first membership must observe NotReady after sweep"
    );
    assert_ne!(
        m1.load.over.load(Relaxed) & super::NOT_READY,
        0,
        "second membership must observe NotReady after sweep"
    );
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn dropping_a_pool_before_a_join_defers_index_pruning_to_sweep() {
    use std::sync::atomic::AtomicUsize;

    const EXISTING: usize = 16;
    let registry = Arc::new(WorkerRegistry::new());
    let mut workers: Vec<Arc<dyn Worker>> = Vec::with_capacity(EXISTING);
    let mut reads: Vec<Arc<AtomicUsize>> = Vec::with_capacity(EXISTING);
    for at in 0..EXISTING {
        let count = Arc::new(AtomicUsize::new(0));
        let w = counting_url_reads(
            ready_worker(&format!("http://depart-{at}:8000"), MODEL),
            Arc::clone(&count),
        );
        assert!(registry.register(Arc::clone(&w)).is_some());
        workers.push(w);
        reads.push(count);
    }
    let monitor = Arc::new(WorkerMonitor::with_sink(
        registry,
        Arc::new(IncrementalSink),
        60,
        false,
        false,
    ));

    let clock = DecisionClock::new();
    let t0 = Instant::now();
    for worker in &workers {
        monitor.apply_pushed_load(worker, 0, &QueuedSample(1), t0);
    }
    monitor.flush_pushed_for_test();
    let s0 = monitor.load_snapshot();

    let max_age = u64::try_from(MAX_AGE.as_micros()).expect("a few seconds");
    let mut admitted = Admitted::new(2, max_age);
    admitted.admit(
        "batch-a",
        (i32::MIN, -1),
        vec![load_limit(&[(QUEUED, 1.0)], 5.0, None)],
        COUNT_ONLY,
        [0],
    );
    admitted.admit(
        "batch-b",
        (i32::MIN, -1),
        vec![load_limit(&[(QUEUED, 1.0)], 5.0, None)],
        COUNT_ONLY,
        [1],
    );
    let lim_a = admitted.load_limits(0, MODEL).expect("admission a");
    let lim_b = admitted.load_limits(1, "model-b").expect("admission b");
    let list_a: Arc<[Arc<dyn Worker>]> = workers.clone().into();
    let ids_a: Vec<_> = list_a.iter().map(|w| worker_id(&**w)).collect();
    admitted.staffed(
        &lim_a,
        (0, Phase::Single),
        (&list_a, &*ids_a, None),
        Some(&s0),
        &clock,
        t0,
    );
    admitted.reported(&s0, &clock, t0);

    for count in &reads {
        count.store(0, Relaxed);
    }
    drop(list_a);
    let empty: Arc<[Arc<dyn Worker>]> = Arc::from([]);
    admitted.staffed(
        &lim_b,
        (0, Phase::Single),
        (&empty, &[], None),
        None,
        &clock,
        t0,
    );
    let empty_reads: usize = reads.iter().map(|c| c.load(Relaxed)).sum();
    assert_eq!(
        empty_reads, 0,
        "joining an empty list after a pool drops must not read departing workers' URLs"
    );

    // Rejoin worker 0 with a later deadline before the sweep; sweep must prune departed entries
    // and the old deadline while keeping worker 0's current binding and deadline.
    let t1 = t0 + Duration::from_secs(1);
    monitor.apply_pushed_load(&workers[0], 0, &QueuedSample(1), t1);
    monitor.flush_pushed_for_test();
    let s1 = monitor.load_snapshot();
    let list_rejoin: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&workers[0])]);
    admitted.staffed(
        &lim_a,
        (0, Phase::Single),
        (&list_rejoin, &ids_a[..1], None),
        Some(&s1),
        &clock,
        t1,
    );

    let t2 = t1 + Duration::from_secs(1);
    admitted.swept(&clock, t2);
    {
        let kept = admitted.kept.lock();
        assert_eq!(kept.by_url.len(), 1, "sweep must prune departed URLs");
        assert_eq!(
            kept.expiries.len(),
            1,
            "sweep must prune departed and superseded deadlines"
        );
    }

    let restates_0 = admitted
        .member_of(&lim_a, 0, (ids_a[0], 0))
        .expect("rejoined member")
        .load
        .restating
        .load(Relaxed);
    admitted.refresh(&clock, t0 + MAX_AGE + Duration::from_millis(1));
    assert_eq!(
        admitted
            .verdicts(&lim_a, Some(-100))
            .overloaded(Role::Single, (ids_a[0], 0)),
        Some(false),
        "pruned old deadline must not expire rejoined worker"
    );
    assert_eq!(
        admitted
            .member_of(&lim_a, 0, (ids_a[0], 0))
            .expect("rejoined member")
            .load
            .restating
            .load(Relaxed),
        restates_0
    );

    admitted.refresh(&clock, t1 + MAX_AGE + Duration::from_millis(1));
    assert_eq!(
        admitted
            .verdicts(&lim_a, Some(-100))
            .overloaded(Role::Single, (ids_a[0], 0)),
        Some(true),
        "rejoined worker's new deadline must survive sweep"
    );

    let t3 = t1 + MAX_AGE + Duration::from_millis(10);
    monitor.apply_pushed_load(&workers[0], 0, &QueuedSample(1), t3);
    monitor.flush_pushed_for_test();
    admitted.reported(&monitor.load_snapshot(), &clock, t3);
    assert_eq!(
        admitted
            .verdicts(&lim_a, Some(-100))
            .overloaded(Role::Single, (ids_a[0], 0)),
        Some(false)
    );

    let t4 = t3 + Duration::from_millis(10);
    monitor.apply_pushed_load(&workers[0], 0, &QueuedSample(6), t4);
    monitor.apply_pushed_load(&workers[1], 0, &QueuedSample(6), t4);
    monitor.flush_pushed_for_test();
    for count in &reads[1..] {
        count.store(0, Relaxed);
    }
    admitted.reported(&monitor.load_snapshot(), &clock, t4);
    assert_eq!(
        admitted
            .verdicts(&lim_a, Some(-100))
            .overloaded(Role::Single, (ids_a[0], 0)),
        Some(true),
        "rejoined worker must remain indexed in by_url after sweep"
    );
    let departed_reads: usize = reads[1..].iter().map(|c| c.load(Relaxed)).sum();
    assert_eq!(departed_reads, 0);

    // A stale expiry from an earlier departure that fires before a sweep must skip the rejoined worker.
    let t5 = t4 + Duration::from_millis(10);
    monitor.apply_pushed_load(&workers[0], 0, &QueuedSample(1), t5);
    monitor.flush_pushed_for_test();
    admitted.reported(&monitor.load_snapshot(), &clock, t5);
    drop(list_rejoin);
    admitted.staffed(
        &lim_b,
        (0, Phase::Single),
        (&empty, &[], None),
        None,
        &clock,
        t5,
    );

    let t6 = t5 + Duration::from_secs(1);
    monitor.apply_pushed_load(&workers[0], 0, &QueuedSample(1), t6);
    monitor.flush_pushed_for_test();
    let s6 = monitor.load_snapshot();
    let list_rejoin2: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&workers[0])]);
    admitted.staffed(
        &lim_a,
        (0, Phase::Single),
        (&list_rejoin2, &ids_a[..1], None),
        Some(&s6),
        &clock,
        t6,
    );
    let restates_before = admitted
        .member_of(&lim_a, 0, (ids_a[0], 0))
        .expect("rejoined member")
        .load
        .restating
        .load(Relaxed);
    admitted.refresh(&clock, t5 + MAX_AGE + Duration::from_millis(1));
    assert_eq!(
        admitted
            .verdicts(&lim_a, Some(-100))
            .overloaded(Role::Single, (ids_a[0], 0)),
        Some(false)
    );
    assert_eq!(
        admitted
            .member_of(&lim_a, 0, (ids_a[0], 0))
            .expect("rejoined member")
            .load
            .restating
            .load(Relaxed),
        restates_before,
        "stale expiry from before rejoin must not restate rejoined worker"
    );
    admitted.refresh(&clock, t6 + MAX_AGE + Duration::from_millis(1));
    assert_eq!(
        admitted
            .verdicts(&lim_a, Some(-100))
            .overloaded(Role::Single, (ids_a[0], 0)),
        Some(true)
    );
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn retired_pool_deadlines_do_not_trigger_refresh_before_sweep() {
    const EXISTING: usize = 16;
    let registry = Arc::new(WorkerRegistry::new());
    let mut workers: Vec<Arc<dyn Worker>> = Vec::with_capacity(EXISTING);
    for at in 0..EXISTING {
        let w = ready_worker(&format!("http://retire-{at}:8000"), MODEL);
        assert!(registry.register(Arc::clone(&w)).is_some());
        workers.push(w);
    }
    let monitor = Arc::new(WorkerMonitor::with_sink(
        registry,
        Arc::new(IncrementalSink),
        60,
        false,
        false,
    ));

    let clock = DecisionClock::new();
    let t0 = Instant::now();
    for worker in &workers {
        monitor.apply_pushed_load(worker, 0, &QueuedSample(1), t0);
    }
    monitor.flush_pushed_for_test();
    let s0 = monitor.load_snapshot();

    let max_age = u64::try_from(MAX_AGE.as_micros()).expect("a few seconds");
    let mut admitted = Admitted::new(2, max_age);
    admitted.admit(
        "batch-a",
        (i32::MIN, -1),
        vec![load_limit(&[(QUEUED, 1.0)], 5.0, None)],
        COUNT_ONLY,
        [0],
    );
    admitted.admit(
        "batch-b",
        (i32::MIN, -1),
        vec![load_limit(&[(QUEUED, 1.0)], 5.0, None)],
        COUNT_ONLY,
        [1],
    );
    let lim_a = admitted.load_limits(0, MODEL).expect("admission a");
    let lim_b = admitted.load_limits(1, "model-b").expect("admission b");
    let list_a: Arc<[Arc<dyn Worker>]> = workers.clone().into();
    let ids_a: Vec<_> = list_a.iter().map(|w| worker_id(&**w)).collect();
    admitted.staffed(
        &lim_a,
        (0, Phase::Single),
        (&list_a, &*ids_a, None),
        Some(&s0),
        &clock,
        t0,
    );
    admitted.reported(&s0, &clock, t0);

    // Retire the pool via an empty join without sweeping.
    drop(list_a);
    let empty: Arc<[Arc<dyn Worker>]> = Arc::from([]);
    admitted.staffed(
        &lim_b,
        (0, Phase::Single),
        (&empty, &[], None),
        None,
        &clock,
        t0,
    );
    assert_eq!(
        admitted.valid_through.load(Relaxed),
        u64::MAX,
        "retiring the only pool must not leave retired deadlines in valid_through"
    );

    // Rejoin the pool with later deadlines before any sweep.
    let t1 = t0 + Duration::from_secs(1);
    for worker in &workers {
        monitor.apply_pushed_load(worker, 0, &QueuedSample(1), t1);
    }
    monitor.flush_pushed_for_test();
    let s1 = monitor.load_snapshot();
    let list_rejoin: Arc<[Arc<dyn Worker>]> = workers.clone().into();
    admitted.staffed(
        &lim_a,
        (0, Phase::Single),
        (&list_rejoin, &*ids_a, None),
        Some(&s1),
        &clock,
        t1,
    );

    // At the retired pool's deadline, valid_through must already stand at the live deadline so
    // refresh returns on the atomic check without popping the retired entries under `kept`.
    let t_old = t0 + MAX_AGE + Duration::from_millis(1);
    assert!(
        admitted.valid_through.load(Relaxed) > clock.micros(t_old),
        "valid_through must reflect live deadlines, not retired pool deadlines"
    );
    admitted.refresh(&clock, t_old);
    assert_eq!(
        admitted.kept.lock().expiries.len(),
        EXISTING * 2,
        "refresh at a retired deadline must not run restate_expired or pop obsolete entries"
    );

    // An incremental background publish before the sweep must also keep valid_through live.
    let t2 = t1 + MAX_AGE + Duration::from_secs(1);
    for worker in &workers {
        monitor.apply_pushed_load(worker, 0, &QueuedSample(1), t2);
    }
    monitor.flush_pushed_for_test();
    let s2 = monitor.load_snapshot();
    admitted.reported(&s2, &clock, t2);
    admitted.swept(&clock, t2);

    drop(list_rejoin);
    admitted.staffed(
        &lim_b,
        (0, Phase::Single),
        (&empty, &[], None),
        None,
        &clock,
        t2,
    );
    let t3 = t2 + Duration::from_secs(1);
    for worker in &workers {
        monitor.apply_pushed_load(worker, 0, &QueuedSample(1), t3);
    }
    monitor.flush_pushed_for_test();
    let s3 = monitor.load_snapshot();
    let list_rejoin2: Arc<[Arc<dyn Worker>]> = workers.clone().into();
    admitted.staffed(
        &lim_a,
        (0, Phase::Single),
        (&list_rejoin2, &*ids_a, None),
        Some(&s3),
        &clock,
        t3,
    );

    let t_pub = t3 + Duration::from_millis(100);
    monitor.apply_pushed_load(&workers[0], 0, &QueuedSample(1), t_pub);
    monitor.flush_pushed_for_test();
    admitted.reported(&monitor.load_snapshot(), &clock, t_pub);

    let t_old2 = t2 + MAX_AGE + Duration::from_millis(1);
    assert!(
        admitted.valid_through.load(Relaxed) > clock.micros(t_old2),
        "incremental publish must not republish retired pool deadlines"
    );
    admitted.refresh(&clock, t_old2);
    assert_eq!(
        admitted
            .verdicts(&lim_a, Some(-100))
            .overloaded(Role::Single, (ids_a[1], 0)),
        Some(false)
    );

    admitted.refresh(&clock, t3 + MAX_AGE + Duration::from_millis(1));
    assert_eq!(
        admitted
            .verdicts(&lim_a, Some(-100))
            .overloaded(Role::Single, (ids_a[1], 0)),
        Some(true),
        "live deadline must still fire after t3 + MAX_AGE"
    );
    assert_eq!(
        admitted
            .verdicts(&lim_a, Some(-100))
            .overloaded(Role::Single, (ids_a[0], 0)),
        Some(false),
        "worker refreshed at t_pub must stay fresh until t_pub + MAX_AGE"
    );
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn a_live_expiry_before_a_retired_batch_does_not_drain_retired_expiries() {
    const RETIRED: usize = 16;
    let registry = Arc::new(WorkerRegistry::new());
    let mut retired: Vec<Arc<dyn Worker>> = Vec::with_capacity(RETIRED);
    for at in 0..RETIRED {
        let w = ready_worker(&format!("http://retire-batch-{at}:8000"), MODEL);
        assert!(registry.register(Arc::clone(&w)).is_some());
        retired.push(w);
    }
    let live: [Arc<dyn Worker>; 2] = [
        ready_worker("http://live-early:8000", "model-b"),
        ready_worker("http://live-late:8000", "model-b"),
    ];
    for w in &live {
        assert!(registry.register(Arc::clone(w)).is_some());
    }
    let monitor = Arc::new(WorkerMonitor::with_sink(
        registry,
        Arc::new(IncrementalSink),
        60,
        false,
        false,
    ));

    let clock = DecisionClock::new();
    let t0 = Instant::now();
    let t1 = t0 + Duration::from_secs(1);
    let t2 = t1 + Duration::from_secs(1);
    monitor.apply_pushed_load(&live[0], 0, &QueuedSample(1), t0);
    for worker in &retired {
        monitor.apply_pushed_load(worker, 0, &QueuedSample(1), t1);
    }
    monitor.apply_pushed_load(&live[1], 0, &QueuedSample(1), t2);
    monitor.flush_pushed_for_test();
    let snapshot = monitor.load_snapshot();

    let max_age = u64::try_from(MAX_AGE.as_micros()).expect("a few seconds");
    let mut admitted = Admitted::new(3, max_age);
    for (idx, name) in [(0, "batch-a"), (1, "batch-b"), (2, "batch-c")] {
        admitted.admit(
            name,
            (i32::MIN, -1),
            vec![load_limit(&[(QUEUED, 1.0)], 5.0, None)],
            COUNT_ONLY,
            [idx],
        );
    }
    let lim_a = admitted.load_limits(0, MODEL).expect("admission a");
    let lim_b = admitted.load_limits(1, "model-b").expect("admission b");
    let lim_c = admitted.load_limits(2, "model-c").expect("admission c");
    let list_a: Arc<[Arc<dyn Worker>]> = retired.clone().into();
    let ids_a: Vec<_> = list_a.iter().map(|w| worker_id(&**w)).collect();
    let list_b: Arc<[Arc<dyn Worker>]> = Arc::from(live.clone());
    let ids_b: Vec<_> = list_b.iter().map(|w| worker_id(&**w)).collect();
    admitted.staffed(
        &lim_a,
        (0, Phase::Single),
        (&list_a, &*ids_a, None),
        Some(&snapshot),
        &clock,
        t2,
    );
    admitted.staffed(
        &lim_b,
        (0, Phase::Single),
        (&list_b, &*ids_b, None),
        Some(&snapshot),
        &clock,
        t2,
    );
    admitted.reported(&snapshot, &clock, t2);

    drop(list_a);
    let empty: Arc<[Arc<dyn Worker>]> = Arc::from([]);
    admitted.staffed(
        &lim_c,
        (0, Phase::Single),
        (&empty, &[], None),
        None,
        &clock,
        t2,
    );
    assert_eq!(admitted.kept.lock().expiries.len(), RETIRED + 2);
    assert!(admitted.valid_through.load(Relaxed) < clock.micros(t1 + MAX_AGE));

    let restates_live1 = admitted
        .member_of(&lim_b, 0, (ids_b[1], 0))
        .expect("live[1]")
        .load
        .restating
        .load(Relaxed);
    admitted.refresh(&clock, t0 + MAX_AGE + Duration::from_millis(1));
    assert_eq!(
        admitted
            .verdicts(&lim_b, Some(-100))
            .overloaded(Role::Single, (ids_b[0], 0)),
        Some(true),
        "live[0] must expire at its deadline"
    );
    assert_eq!(
        admitted
            .verdicts(&lim_b, Some(-100))
            .overloaded(Role::Single, (ids_b[1], 0)),
        Some(false)
    );
    assert_eq!(
        admitted
            .member_of(&lim_b, 0, (ids_b[1], 0))
            .expect("live[1]")
            .load
            .restating
            .load(Relaxed),
        restates_live1,
        "fresh live[1] must not be restated by refresh"
    );
    assert!(
        admitted.valid_through.load(Relaxed)
            > clock.micros(t1 + MAX_AGE + Duration::from_millis(1)),
        "valid_through must advance to live[1]'s deadline, skipping retired deadlines"
    );
    assert_eq!(
        admitted.kept.lock().expiries.len(),
        RETIRED + 2,
        "refreshing a live expiry must not drain retired future deadlines from expiries"
    );

    admitted.refresh(&clock, t1 + MAX_AGE + Duration::from_millis(1));
    assert_eq!(admitted.kept.lock().expiries.len(), RETIRED + 2);
    assert_eq!(
        admitted
            .verdicts(&lim_b, Some(-100))
            .overloaded(Role::Single, (ids_b[1], 0)),
        Some(false)
    );

    admitted.refresh(&clock, t2 + MAX_AGE + Duration::from_millis(1));
    assert_eq!(
        admitted
            .verdicts(&lim_b, Some(-100))
            .overloaded(Role::Single, (ids_b[1], 0)),
        Some(true),
        "live[1] must expire at its deadline"
    );
    assert_eq!(admitted.valid_through.load(Relaxed), u64::MAX);
    assert_eq!(
        admitted.kept.lock().expiries.len(),
        RETIRED + 2,
        "second live expiry before sweep must still leave retired entries for sweep"
    );

    admitted.swept(&clock, t2 + MAX_AGE + Duration::from_millis(10));
    assert_eq!(
        admitted.kept.lock().expiries.len(),
        0,
        "sweep must prune retired and expired deadlines off the request path"
    );
}

struct SignalSample(i32, f64);

impl LoadRecord for SignalSample {
    fn age(&self) -> Duration {
        Duration::ZERO
    }
    fn telemetry(&self) -> LoadTelemetry {
        LoadTelemetry::all()
    }
    fn fields(&self) -> SchedulerLoadSnapshot {
        SchedulerLoadSnapshot {
            dp_rank: 0,
            num_running_reqs: 1,
            num_waiting_reqs: self.0,
            values: vec![NamedValue {
                name: "held".into(),
                unit: "tokens".into(),
                value: self.1,
                age_ms: None,
            }],
            ..Default::default()
        }
    }
    fn values_sent(&self) -> usize {
        1
    }
    fn engine_silence(&self) -> Option<Duration> {
        None
    }
    fn reports_every_step(&self) -> bool {
        false
    }
    fn prefill_pending(&self) -> Option<u64> {
        None
    }
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn mixed_age_signal_expiry_does_not_grow_expiries_during_refresh() {
    use crate::load::signals::SignalColumn;

    const FLEET: usize = 16;
    const SIGNAL_AGE: Duration = Duration::from_secs(2);
    let registry = Arc::new(WorkerRegistry::new());
    let mut fleet: Vec<Arc<dyn Worker>> = Vec::with_capacity(FLEET);
    for at in 0..FLEET {
        let w = ready_worker(&format!("http://mixed-age-{at}:8000"), MODEL);
        assert!(registry.register(Arc::clone(&w)).is_some());
        fleet.push(w);
    }
    let other = ready_worker("http://mixed-age-other:8000", "model-b");
    assert!(registry.register(Arc::clone(&other)).is_some());
    let monitor = Arc::new(WorkerMonitor::with_sink(
        registry,
        Arc::new(IncrementalSink),
        60,
        false,
        false,
    ));

    let held_col = SignalColumn::new("held", "tokens", 0, Some(2_000));
    let max_age = u64::try_from(MAX_AGE.as_micros()).expect("a few seconds");
    let mut admitted = Admitted::new(2, max_age);
    admitted.name_signals(std::slice::from_ref(&held_col));
    let signal_rule = LoadLimitRule {
        signals: [(held_col, 1.0)].into_iter().collect(),
        ..load_limit(&[], 10.0, None)
    };
    admitted.admit(
        "mixed",
        (i32::MIN, -1),
        vec![load_limit(&[(QUEUED, 1.0)], 10.0, None), signal_rule],
        COUNT_ONLY,
        [0],
    );
    admitted.admit(
        "other",
        (i32::MIN, -1),
        vec![load_limit(&[(QUEUED, 1.0)], 10.0, None)],
        COUNT_ONLY,
        [1],
    );
    let lim_a = admitted.load_limits(0, MODEL).expect("admission a");
    let lim_b = admitted.load_limits(1, "model-b").expect("admission b");
    let list_a: Arc<[Arc<dyn Worker>]> = fleet.clone().into();
    let ids_a: Vec<_> = list_a.iter().map(|w| worker_id(&**w)).collect();
    let list_b: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&other)]);
    let ids_b: Vec<_> = list_b.iter().map(|w| worker_id(&**w)).collect();

    let counts = |a: &Admitted| -> Vec<u32> {
        let mut out = Vec::new();
        a.uses(|u| out.push(u.workers));
        out
    };

    let clock = DecisionClock::new();
    let t0 = Instant::now();
    for worker in &fleet {
        monitor.apply_pushed_load(worker, 0, &SignalSample(1, 2.0), t0);
    }
    monitor.apply_pushed_load(&other, 0, &QueuedSample(1), t0);
    monitor.flush_pushed_for_test();
    let s0 = monitor.load_snapshot();
    admitted.staffed(
        &lim_a,
        (0, Phase::Single),
        (&list_a, &*ids_a, None),
        Some(&s0),
        &clock,
        t0,
    );
    admitted.staffed(
        &lim_b,
        (0, Phase::Single),
        (&list_b, &*ids_b, None),
        Some(&s0),
        &clock,
        t0,
    );
    admitted.reported(&s0, &clock, t0);
    assert_eq!(counts(&admitted), [16, 16, 1]);
    assert_eq!(admitted.kept.lock().expiries.len(), FLEET + 1);

    // Phase 1: signal expiry during request refresh must not grow expiries; background publish promotes.
    let t1 = t0 + SIGNAL_AGE + Duration::from_millis(1);
    admitted.refresh(&clock, t1);
    assert_eq!(counts(&admitted), [16, 0, 1]);
    assert!(admitted.valid_through.load(Relaxed) > clock.micros(t1));
    assert!(admitted.valid_through.load(Relaxed) <= clock.micros(t0 + MAX_AGE));
    assert_eq!(
        admitted.kept.lock().expiries.len(),
        FLEET + 1,
        "synchronous refresh must not insert successor deadlines into expiries"
    );

    let restates_before_pub = admitted
        .member_of(&lim_a, 0, (ids_a[0], 0))
        .expect("fleet[0]")
        .load
        .restating
        .load(Relaxed);
    let t_pub = t0 + Duration::from_secs(3);
    monitor.apply_pushed_load(&other, 0, &QueuedSample(1), t_pub);
    monitor.flush_pushed_for_test();
    admitted.reported(&monitor.load_snapshot(), &clock, t_pub);
    assert_eq!(
        admitted.kept.lock().expiries.len(),
        FLEET + 1,
        "background publish must promote successor deadlines in place without growing expiries"
    );
    assert_eq!(
        admitted
            .member_of(&lim_a, 0, (ids_a[0], 0))
            .expect("fleet[0]")
            .load
            .restating
            .load(Relaxed),
        restates_before_pub,
        "promoting a future successor deadline must not restate the worker again"
    );
    assert!(admitted.valid_through.load(Relaxed) <= clock.micros(t0 + MAX_AGE));

    let t_exp = t0 + MAX_AGE + Duration::from_millis(1);
    monitor.apply_pushed_load(&other, 0, &QueuedSample(1), t_exp);
    monitor.flush_pushed_for_test();
    admitted.reported(&monitor.load_snapshot(), &clock, t_exp);
    assert_eq!(
        counts(&admitted),
        [0, 0, 1],
        "promoted report deadline must fire on incremental publication"
    );

    // Phase 2: sweep before any publication must also promote successor deadlines.
    let t2 = t_exp + Duration::from_secs(1);
    for worker in &fleet {
        monitor.apply_pushed_load(worker, 0, &SignalSample(1, 2.0), t2);
    }
    monitor.apply_pushed_load(&other, 0, &QueuedSample(1), t2);
    monitor.flush_pushed_for_test();
    admitted.reported(&monitor.load_snapshot(), &clock, t2);
    admitted.swept(&clock, t2);
    assert_eq!(counts(&admitted), [16, 16, 1]);
    assert_eq!(admitted.kept.lock().expiries.len(), FLEET + 1);

    let t3 = t2 + SIGNAL_AGE + Duration::from_millis(1);
    admitted.refresh(&clock, t3);
    assert_eq!(counts(&admitted), [16, 0, 1]);
    assert_eq!(admitted.kept.lock().expiries.len(), FLEET + 1);

    let t_sweep = t2 + Duration::from_secs(3);
    admitted.swept(&clock, t_sweep);
    assert_eq!(
        admitted.kept.lock().expiries.len(),
        FLEET + 1,
        "sweep must index successor deadlines after pruning expired refresh entries"
    );

    let t_pub2 = t2 + Duration::from_secs(4);
    monitor.apply_pushed_load(&other, 0, &QueuedSample(1), t_pub2);
    monitor.flush_pushed_for_test();
    admitted.reported(&monitor.load_snapshot(), &clock, t_pub2);
    assert!(
        admitted.valid_through.load(Relaxed) <= clock.micros(t2 + MAX_AGE),
        "sweep-promoted deadlines must stay visible to subsequent incremental publishes"
    );

    let t_exp2 = t2 + MAX_AGE + Duration::from_millis(1);
    monitor.apply_pushed_load(&other, 0, &QueuedSample(1), t_exp2);
    monitor.flush_pushed_for_test();
    admitted.reported(&monitor.load_snapshot(), &clock, t_exp2);
    assert_eq!(
        counts(&admitted),
        [0, 0, 1],
        "sweep-promoted report deadline must fire on incremental publication"
    );
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn follower_publication_drains_forgotten_expiries_without_walking_workers() {
    const FLEET: usize = 16;
    let registry = Arc::new(WorkerRegistry::new());
    let mut workers: Vec<Arc<dyn Worker>> = Vec::with_capacity(FLEET);
    for at in 0..FLEET {
        let w = ready_worker(&format!("http://follower-{at}:8000"), MODEL);
        assert!(registry.register(Arc::clone(&w)).is_some());
        workers.push(w);
    }
    let monitor = Arc::new(WorkerMonitor::with_sink(
        registry,
        Arc::new(IncrementalSink),
        60,
        false,
        false,
    ));

    let clock = DecisionClock::new();
    let t0 = Instant::now();
    for worker in &workers {
        monitor.apply_pushed_load(worker, 0, &QueuedSample(1), t0);
    }
    monitor.flush_pushed_for_test();
    let s0 = monitor.load_snapshot();

    let max_age = u64::try_from(MAX_AGE.as_micros()).expect("a few seconds");
    let mut admitted = Admitted::new(1, max_age);
    admitted.admit(
        "follower",
        (i32::MIN, -1),
        vec![load_limit(&[(QUEUED, 1.0)], 5.0, None)],
        COUNT_ONLY,
        [0],
    );
    let lim = admitted.load_limits(0, MODEL).expect("admission");
    let list: Arc<[Arc<dyn Worker>]> = workers.clone().into();
    let ids: Vec<_> = list.iter().map(|w| worker_id(&**w)).collect();
    admitted.staffed(
        &lim,
        (0, Phase::Single),
        (&list, &*ids, None),
        Some(&s0),
        &clock,
        t0,
    );
    admitted.reported(&s0, &clock, t0);

    admitted.hear_no_report();
    assert_eq!(admitted.kept.lock().expiries.len(), FLEET);

    let t1 = t0 + Duration::from_millis(10);
    monitor.apply_pushed_load(&workers[0], 0, &QueuedSample(2), t1);
    monitor.flush_pushed_for_test();
    admitted.reported(&monitor.load_snapshot(), &clock, t1);
    assert_eq!(
        admitted.kept.lock().expiries.len(),
        0,
        "follower publication must drain forgotten (0, key) entries via restate_expired"
    );
    assert_eq!(admitted.valid_through.load(Relaxed), u64::MAX);

    let restates = admitted
        .member_of(&lim, 0, (ids[0], 0))
        .expect("worker 0")
        .load
        .restating
        .load(Relaxed);
    let t2 = t1 + Duration::from_millis(10);
    monitor.apply_pushed_load(&workers[0], 0, &QueuedSample(3), t2);
    monitor.flush_pushed_for_test();
    admitted.reported(&monitor.load_snapshot(), &clock, t2);
    assert_eq!(admitted.kept.lock().expiries.len(), 0);
    assert_eq!(
        admitted
            .member_of(&lim, 0, (ids[0], 0))
            .expect("worker 0")
            .load
            .restating
            .load(Relaxed),
        restates
    );
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn succeed_lists_indexes_by_url_and_expiries_for_incremental_publications() {
    use crate::{
        document::spec::{AppliedSpec, PolicySpec},
        stages::registry::StageRegistry,
    };

    let registry = Arc::new(WorkerRegistry::new());
    let w0 = ready_worker("http://succ-0:8000", MODEL);
    let w1 = ready_worker("http://succ-1:8000", MODEL);
    assert!(registry.register(Arc::clone(&w0)).is_some());
    assert!(registry.register(Arc::clone(&w1)).is_some());
    let monitor = Arc::new(WorkerMonitor::with_sink(
        registry,
        Arc::new(IncrementalSink),
        60,
        false,
        false,
    ));

    let make_spec = |generation: u64| {
        let mut doc = PolicySpec::preset("round_robin").expect("preset");
        doc.generation = generation;
        doc.view.max_report_age_ms = Some(5_000);
        let admission = serde_json::json!({
            "load_limits": {
                "single": [{ "limit": 5, "metrics": [{ "name": "load.queued" }, { "name": "sent.requests" }] }]
            },
            "scheduler": {
                "mode": "enforce",
                "retry_after_s": { "min": 1, "max": 2 },
                "queues": [{ "priority": -1, "size": 8, "timeout_ms": 60_000 }],
            },
        });
        doc.admissions.insert(
            "gate".to_owned(),
            serde_json::from_value(admission).unwrap(),
        );
        doc.bindings[0].admission = Some("gate".to_owned());
        let catalog = StageRegistry::builtin().holding_requests();
        AppliedSpec::validate_in(&doc, &catalog, &[]).expect("valid spec")
    };

    let clock = DecisionClock::new();
    let t0 = Instant::now();
    monitor.apply_pushed_load(&w0, 0, &QueuedSample(1), t0);
    monitor.apply_pushed_load(&w1, 0, &QueuedSample(1), t0);
    monitor.flush_pushed_for_test();
    let s0 = monitor.load_snapshot();

    let spec1 = make_spec(1);
    let spec2 = make_spec(2);
    let stood = spec1.engine().admitted().expect("stood admitted");
    let next = spec2.engine().admitted().expect("next admitted");
    let lim1 = stood.load_limits(0, MODEL).expect("lim1");
    let list: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&w0), Arc::clone(&w1)]);
    let ids = [worker_id(&*w0), worker_id(&*w1)];

    // Reporting task is behind at s0 (queued 1); a request supplies a newer s1 with w0 overloaded (6).
    stood.reported(&s0, &clock, t0);
    let t1 = t0 + Duration::from_millis(100);
    monitor.apply_pushed_load(&w0, 0, &QueuedSample(6), t1);
    monitor.flush_pushed_for_test();
    let s1 = monitor.load_snapshot();
    stood.staffed(
        &lim1,
        (0, Phase::Single),
        (&list, &ids, None),
        Some(&s1),
        &clock,
        t1,
    );

    next.succeed_lists(
        stood,
        (spec1.engine(), spec1.lists()),
        (spec2.engine(), spec2.lists()),
        Some(Arc::clone(&s0)),
        &clock,
        t1,
    );
    let lim2 = next.load_limits(0, MODEL).expect("lim2");
    {
        let kept = next.kept.lock();
        assert_eq!(
            kept.by_url.len(),
            2,
            "succeed_lists must index every inherited worker in by_url"
        );
        assert_eq!(
            kept.expiries.len(),
            2,
            "succeed_lists must schedule expiries for carried observed and snapshot reports"
        );
    }
    assert_eq!(
        next.verdicts(&lim2, Some(-100))
            .overloaded(Role::Single, (ids[0], 0)),
        Some(true),
        "carried observed report keeps w0 overloaded at apply"
    );
    assert_eq!(
        next.verdicts(&lim2, Some(-100))
            .overloaded(Role::Single, (ids[1], 0)),
        Some(false)
    );

    // First post-reload publication primes `last_cursor` (stream 0 -> monitor stream).
    let t2 = t1 + Duration::from_millis(10);
    monitor.apply_pushed_load(&w1, 0, &QueuedSample(2), t2);
    monitor.flush_pushed_for_test();
    let s2 = monitor.load_snapshot();
    next.reported(&s2, &clock, t2);

    // Incremental update to w0 alone must route through `by_url` and clear its overload.
    let t3 = t2 + Duration::from_millis(10);
    monitor.apply_pushed_load(&w0, 0, &QueuedSample(0), t3);
    monitor.flush_pushed_for_test();
    let s3 = monitor.load_snapshot();
    assert!(
        s3.changed_since(s2.cursor()).is_some(),
        "monitor publication must use incremental cursor path"
    );
    next.reported(&s3, &clock, t3);
    assert_eq!(
        next.verdicts(&lim2, Some(-100))
            .overloaded(Role::Single, (ids[0], 0)),
        Some(false),
        "incremental publication must update inherited w0 via by_url"
    );

    // After max_report_age_ms, an incremental update to w1 alone must expire w0 via `expiries`.
    let t4 = t3 + Duration::from_millis(5_100);
    monitor.apply_pushed_load(&w1, 0, &QueuedSample(1), t4);
    monitor.flush_pushed_for_test();
    let s4 = monitor.load_snapshot();
    assert!(s4.changed_since(s3.cursor()).is_some());
    next.reported(&s4, &clock, t4);
    assert_eq!(
        next.verdicts(&lim2, Some(-100))
            .overloaded(Role::Single, (ids[0], 0)),
        Some(true),
        "expired w0 report must be evicted via expiries on an unrelated incremental publish"
    );
    assert_eq!(
        next.verdicts(&lim2, Some(-100))
            .overloaded(Role::Single, (ids[1], 0)),
        Some(false)
    );

    // A second reload where two inherited lists carry a re-registered worker at the same URL
    // exercises `rebind_held` while keeping `by_url` and `expiries` consistent.
    let spec3 = make_spec(3);
    let spec4 = make_spec(4);
    let s3_adm = spec3.engine().admitted().expect("s3 admitted");
    let s4_adm = spec4.engine().admitted().expect("s4 admitted");
    let lim3_a = s3_adm.load_limits(0, MODEL).expect("lim3_a");
    let lim3_b = s3_adm.load_limits(0, "model-b").expect("lim3_b");
    let w0_reborn = ready_worker("http://succ-0:8000", "model-b");
    let list_a: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&w0)]);
    let list_b: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&w0_reborn)]);
    let id0 = [worker_id(&*w0)];
    s3_adm.staffed(
        &lim3_a,
        (0, Phase::Single),
        (&list_a, &id0, None),
        Some(&s4),
        &clock,
        t4,
    );
    s3_adm.staffed(
        &lim3_b,
        (0, Phase::Single),
        (&list_b, &id0, None),
        Some(&s4),
        &clock,
        t4,
    );
    s4_adm.succeed_lists(
        s3_adm,
        (spec3.engine(), spec3.lists()),
        (spec4.engine(), spec4.lists()),
        Some(Arc::clone(&s4)),
        &clock,
        t4,
    );
    let kept4 = s4_adm.kept.lock();
    assert!(
        kept4.workers[&(id0[0], 0)].holds(&w0_reborn),
        "rebind_held in succeed_lists must bind the newer registration"
    );
    assert_eq!(kept4.by_url.len(), 1);
}
