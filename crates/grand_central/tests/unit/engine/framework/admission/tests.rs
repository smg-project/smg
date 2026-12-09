//! The cases of an admission's load limits: each load limit's use and ceiling
//! as the four events restate them, the latch, the judge of a request of a
//! held band, and the counts.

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
    load::state::{one_rank_load_reqs_only, LoadSnapshot},
    test_support::{no_health_check, ready_worker},
    worker::{WorkerSpec, WorkerStatus},
};

use super::{
    percent_of, AdmissionCount, AdmissionResult, Admitted, BandEntries, Hold, Judged,
    LoadLimitRule, LoadLimits, OwnLimit, Part, Sums, TicketEnd, DECODES, ENDS, FIRST,
};
use crate::{
    engine::{
        decision::Target,
        records::{worker_id, DecisionClock},
        view::{Candidate, RequestFacts, WorkerId},
    },
    stages::cost_terms::{Coefficients, CostTerm, LoadField},
    tracking::{
        dispatch_credit::{DispatchCredit, SentSettings},
        lease::{Lease, Membership, Side},
    },
};

mod charged;
mod follows;
mod limited;
mod measure;
mod reserved;
mod shared;
mod signals;
mod window;

const MODEL: &str = "model-a";
const QUEUED: CostTerm = CostTerm::Load(LoadField::Queued);
/// The age past which a report is stale in these cases.
const MAX_AGE: Duration = Duration::from_secs(15);
/// The words of an admission that counts and holds nothing (`mode:
/// count-only`): it issues no ticket, so it states no ticket's terms.
const COUNT_ONLY: Hold = Hold {
    enforce: false,
    share: 1.0,
    queue_timeout_ms: 0,
    queue_size: 0,
    retry_after_s: (0, 0),
    entries: BandEntries::NONE,
};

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

/// One admission, `batch`, which holds every band below zero, with its
/// load limits for one model and a list of ready workers.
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
        let list = (&self.workers, &*self.ids, cut);
        let (admitted, clock) = (&self.admitted, &self.clock);
        admitted.staffed(&self.load_limits, 0, list, Some(loads), clock, now);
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

/// Whether `part` fits `load_limits` on both pools, as the step of an admission
/// that keeps no booking judges it ([`LoadLimits::fits`]).
fn fits(load_limits: &LoadLimits, part: Part) -> bool {
    load_limits.fits(part, FIRST | DECODES)
}

/// The judgment of the request `facts` state under an admission that
/// keeps no booking, as the step makes it over load limits that count a worker:
/// the latch, then the booking's own rule with nothing booked. The answer
/// is counted. `None` for a request the admission does not hold.
fn judge(load_limits: &LoadLimits, facts: &RequestFacts<'_>) -> Option<Judged> {
    if !load_limits.holds(facts.priority) || facts.attempt != 0 {
        return None;
    }
    let judged = if load_limits.open() && fits(load_limits, Part::of(facts)) {
        Judged::Passed
    } else {
        Judged::WouldHold
    };
    load_limits.count(facts.priority, judged);
    Some(judged)
}

#[test]
fn a_load_limit_sums_its_pool_and_a_report_restates_its_own_workers_part() {
    let room = room(vec![load_limit(&[(QUEUED, 1.0)], 4.0, None)], 2);
    let start = Instant::now();
    room.staffed(&room.loads(&[(0, 1), (1, 2)], start), start);
    assert_eq!(
        room.first(),
        (3.0, 8.0, 2),
        "the pool's sum, and two workers' limits"
    );
    // The second worker's report is the one it was told: its part stands
    // though the snapshot states another depth under the same sample.
    let later = start + Duration::from_secs(1);
    let next = room.loads_each(&[(0, 5, later), (1, 9, start)]);
    room.admitted.reported(&next, &room.clock, later);
    assert_eq!(room.first(), (7.0, 8.0, 2), "one worker's part moved");
}

#[test]
fn a_load_limit_is_crossed_at_its_ceiling_and_clears_at_its_reopen_mark() {
    let room = room(vec![load_limit(&[(QUEUED, 1.0)], 4.0, None)], 1);
    let start = Instant::now();
    let judged = |queued, second| {
        let at = start + Duration::from_secs(second);
        room.admitted
            .reported(&room.loads(&[(0, queued)], at), &room.clock, at);
        judge(&room.load_limits, &request(-100))
    };
    room.staffed(&room.loads(&[(0, 1)], start), start);
    assert_eq!(
        judge(&room.load_limits, &request(-100)),
        Some(Judged::Passed)
    );
    assert_eq!(judged(4, 1), Some(Judged::WouldHold), "at its ceiling");
    assert_eq!(
        judged(3, 2),
        Some(Judged::WouldHold),
        "over its reopen mark"
    );
    assert_eq!(judged(2, 3), Some(Judged::Passed), "at its reopen mark");
}

/// The way back takes two tests: a crossed load limit clears where its use
/// is at or under its reopen mark and under its ceiling. Under a mark of 29
/// percent a limit of 100 stays crossed at 30 and clears at 29, at the
/// mark. At 100 percent the mark is the ceiling: the load limit stays
/// crossed at 100, through another report of it, and clears at 99.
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
            room.load_limits.open()
        };
        assert!(!open_at(100), "{reopen}: crossed at its ceiling");
        assert!(!open_at(stays), "{reopen}: crossed at {stays}");
        assert!(!open_at(stays), "{reopen}: and at its next report");
        assert!(open_at(back), "{reopen}: back at {back}");
    }
}

/// A percent of a value. At 100 the value stands as written: a limit of
/// 0.007 keeps its own bits, where 0.007 times 100 over 100 is another
/// number. Under 100 a result that is whole in true arithmetic is read as
/// that number: 29 percent of 100 is 29, where the share 0.29 times 100
/// stands a step under it. So is one past two to the 53rd, where a product
/// rounds: 99 percent of 400,000,000,000,100, and half of 5e293. Half of
/// 1e307 is finite.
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

/// The three tests of a bound take a use within one part in two to the
/// 40th of a bound for at it. Ten bounds of 2.4 add up to a step under 24,
/// and three requests weighted 0.99 to a step under 2.97; 60 percent of
/// 0.31 reads a step over 0.186. Each use fits its bound, reaches it and
/// is not under it. A use one part in ten to the ninth under a bound is
/// not at it: it does not reach the bound, and is under it. So is one as
/// far over it: it does not fit. At a bound of 0 the three are the plain
/// compares.
#[test]
fn a_use_within_the_slack_of_a_bound_is_at_it() {
    let pool = (0..10).fold(0.0, |sum, _| sum + percent_of(3.0, 80));
    let weighted = 3.0 * 0.99;
    let ceiling = percent_of(3.0, 99);
    let level = percent_of(0.31, 60);
    assert!(pool < 24.0 && weighted < ceiling && level > 0.186);
    for (used, bound) in [(24.0, pool), (weighted, ceiling), (0.186, level)] {
        assert!(super::fits(used, bound), "{used} fits {bound}");
        assert!(super::reaches(used, bound), "{used} reaches {bound}");
        assert!(!super::under(used, bound), "{used} is at {bound}");
    }
    let bound = 2_000_000.0;
    let near = bound * (1.0 - 1e-9);
    assert!(super::fits(near, bound) && super::under(near, bound));
    assert!(!super::reaches(near, bound), "{near} is not at {bound}");
    let over = bound * (1.0 + 1e-9);
    assert!(super::reaches(over, bound) && !super::under(over, bound));
    assert!(!super::fits(over, bound), "{over} is not at {bound}");
    assert!(super::fits(0.0, 0.0) && super::reaches(0.0, 0.0));
    assert!(!super::under(0.0, 0.0) && !super::fits(f64::MIN_POSITIVE, 0.0));
}

/// Each of the three tests reads a pool's sum and a weighted use as whole
/// numbers do. One worker's bound is a limit in hundredths at the rest
/// that a headroom leaves, and a pool's ceiling adds it once a worker,
/// for 1 to 512 workers. A use is a count of requests times a weight of
/// two places, at the ceiling and one request to either side. In
/// ten-thousandths both are whole numbers, and each test says of the two
/// doubles what the plain compare says of those.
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
                            super::fits(used, ceiling),
                            super::reaches(used, ceiling),
                            super::under(used, ceiling),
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
fn a_part_over_a_load_limits_whole_ceiling_fits_at_its_reopen_mark() {
    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let room = room(
        vec![load_limit(
            &[(CostTerm::SentTokens, 1.0)],
            1000.0,
            Some(&tally),
        )],
        1,
    );
    let start = Instant::now();
    room.staffed(&room.loads(&[(0, 0)], start), start);
    let large = |tokens| Part {
        tokens,
        uncached: 0,
    };
    assert!(
        fits(&room.load_limits, large(5000)),
        "a quiet load limit takes it"
    );
    room.send(&tally, 0, 500, start);
    assert!(fits(&room.load_limits, large(5000)), "at the reopen mark");
    room.send(&tally, 0, 1, start);
    assert!(
        !fits(&room.load_limits, large(5000)),
        "over the reopen mark"
    );
    assert!(fits(&room.load_limits, large(499)), "a part that fits");
}

/// One rule judges a part with it booked, with nothing booked, and at a
/// look ([`LoadLimits::book`], [`LoadLimits::fits`],
/// [`LoadLimits::candidate`]). Over load limits that nobody books, the
/// three give the same answer, mark the same crossing, leave the same use
/// and count alike: a request of an admission that keeps no booking is
/// judged as one that keeps it, and a look says what the booking behind
/// it would. The rule's body stands once in the source, and each of the
/// three hands it its own words.
#[test]
fn a_part_is_judged_alike_with_it_booked_and_with_nothing_booked() {
    // A load limit of 1000 tokens that clears at 500: what was sent ahead, the
    // part's tokens, and whether the part holds.
    let table = [
        (0, 499, true),
        (0, 5000, true),
        (500, 5000, true),
        (501, 5000, false),
        (501, 499, true),
        (501, 500, false),
        (1000, 1, false),
    ];
    for (sent, tokens, holds) in table {
        // The three ways: a booking, a judgment with nothing booked, a look.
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
                        room.load_limits.unbook(part, FIRST);
                    }
                    booked
                }
                1 => room.load_limits.fits(part, FIRST),
                _ => room.load_limits.candidate(part, FIRST),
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
        assert_eq!(free.0, holds, "{sent} sent, {tokens} asked");
    }
    // One body: no copy of the rule stands beside it. The share's bound
    // is stated once, and the look for a request to put out reads it
    // where the booking does.
    let booking = include_str!("../../../../../src/engine/framework/admission/booked.rs");
    let load_limits = include_str!("../../../../../src/engine/framework/admission.rs");
    let look = include_str!("../../../../../src/engine/framework/admission/put_out.rs");
    let sources = [booking, load_limits, look];
    let stands = |text: &str| {
        sources
            .iter()
            .map(|source| source.matches(text).count())
            .sum::<usize>()
    };
    assert_eq!(stands("fn holds_booked("), 1, "one body");
    assert_eq!(stands("self.holds_booked(part, pools, true, true)"), 1);
    assert_eq!(stands("self.holds_booked(part, pools, false, false)"), 1);
    assert_eq!(stands("self.holds_booked(part, pools, true, false)"), 1);
    let reopen = "super::fits(used + tried, mark)";
    assert_eq!(stands(reopen), 1, "one reopen compare");
    let fit = "super::fits(above + with, top)";
    assert_eq!(stands(fit), 1, "one fit of a room");
    assert_eq!(
        stands("+ (1.0 - share) * sent"),
        1,
        "one bound under a share"
    );
    assert_eq!(stands("self.own_sides("), 2, "the booking and the look");
}

/// A look judges a part beside every part that stands booked, and writes
/// no sum ([`LoadLimits::candidate`]). The judgment of an admission that
/// keeps no booking reads no booked part ([`LoadLimits::fits`]), so it is
/// no look. A second look says what the first said, and the booking
/// behind a look that said yes holds.
#[test]
fn a_look_judges_beside_every_booked_part_and_writes_no_sum() {
    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let rule = load_limit(&[(CostTerm::SentTokens, 1.0)], 1000.0, Some(&tally));
    let room = room(vec![rule], 1);
    let start = Instant::now();
    room.staffed(&room.loads(&[(0, 0)], start), start);
    let of = |tokens| Part {
        tokens,
        uncached: 0,
    };
    assert!(room.load_limits.book(of(600), FIRST), "600 of 1000");

    assert!(!room.load_limits.candidate(of(500), FIRST), "600 and 500");
    assert!(room.load_limits.fits(of(500), FIRST), "no booked part read");
    for _ in 0..3 {
        assert!(room.load_limits.candidate(of(400), FIRST), "600 and 400");
    }
    assert!(room.load_limits.book(of(400), FIRST), "no look wrote");
    assert!(!room.load_limits.candidate(of(1), FIRST), "it is full");
}

/// A part that fits a room to the digit is judged by sums that do not
/// cancel. Under a limit of 0.1, a report of 40,960 requests in the queue
/// at a weight of -0.1 stands against a booked part of 40,960 tokens at
/// 0.1: the use is 0, and a part of one token is the whole ceiling. No
/// side of the test subtracts: what the workers hold under 0 stands with
/// the ceiling, and 4096.1 reads alike on both sides. As one sum against
/// the ceiling, -4096 + (4096 + 0.1) reads a step over 0.1. Behind that
/// part the load limit is at its ceiling.
#[test]
fn a_part_that_fits_to_the_digit_is_judged_by_sums_that_do_not_cancel() {
    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let terms = [(QUEUED, -0.1), (CostTerm::SentTokens, 0.1)];
    let room = room(vec![load_limit(&terms, 0.1, Some(&tally))], 1);
    let start = Instant::now();
    room.staffed(&room.loads(&[(0, 40_960)], start), start);
    let of = |tokens| Part {
        tokens,
        uncached: 0,
    };
    // A part over the whole ceiling books on a pool under its mark.
    assert!(room.load_limits.book(of(40_960), FIRST), "a quiet pool");
    assert_eq!(room.first().0, 0.0, "the two sizes cancel");
    assert!(room.load_limits.candidate(of(1), FIRST), "an exact fit");
    assert!(room.load_limits.book(of(1), FIRST), "and its booking");
    assert!(!room.load_limits.candidate(of(1), FIRST), "at its ceiling");
}

/// The same judgment where no size is a double to the digit. Under a
/// limit of 0.3, 40,962 requests in the queue at -0.1 stand against 40,963
/// booked tokens at 0.1: the use is 0.1, and a part of two tokens fills
/// the ceiling. As one sum, the use first, the three read a step over 0.3.
/// On two sides they fit, and the load limit is at its ceiling behind
/// them.
#[test]
fn a_part_that_fits_is_held_where_no_size_is_exact() {
    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let terms = [(QUEUED, -0.1), (CostTerm::SentTokens, 0.1)];
    let room = room(vec![load_limit(&terms, 0.3, Some(&tally))], 1);
    let start = Instant::now();
    room.staffed(&room.loads(&[(0, 40_962)], start), start);
    let of = |tokens| Part {
        tokens,
        uncached: 0,
    };
    assert!(room.load_limits.book(of(40_963), FIRST), "a quiet pool");
    let told = room.first().0;
    assert!(!super::fits(told + 0.2, 0.3), "one sum reads a step over");
    assert!(room.load_limits.candidate(of(2), FIRST), "the part fits");
    assert!(room.load_limits.book(of(2), FIRST), "and its booking");
    assert!(!room.load_limits.candidate(of(1), FIRST), "at its ceiling");
}

/// A use at its ceiling is read on two sides where its parts cancel. Under
/// a limit of 0.1, 40,961 requests in the queue at -0.1 stand against
/// 40,962 booked tokens at 0.1: the use is 0.1, at the ceiling. As one sum
/// the two read 0.0999999999994543, a step under it. On two sides the
/// booked tokens stand against the ceiling with the queue's part. So the
/// judge closes the gate at the next part, a restate's pass crosses the
/// load limit, and the series' reader is told that the use reaches its
/// ceiling.
#[test]
fn a_use_at_its_ceiling_is_read_on_two_sides_where_its_parts_cancel() {
    let of = |tokens| Part {
        tokens,
        uncached: 0,
    };
    let pool = || {
        let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
        let terms = [(QUEUED, -0.1), (CostTerm::SentTokens, 0.1)];
        let room = room(vec![load_limit(&terms, 0.1, Some(&tally))], 1);
        let start = Instant::now();
        room.staffed(&room.loads(&[(0, 40_961)], start), start);
        assert!(room.load_limits.book(of(40_962), FIRST), "a quiet pool");
        assert!(room.first().0 < 0.1, "one sum reads a step under");
        assert!(room.load_limits.open(), "no judge and no pass ran");
        (room, start)
    };
    let (judged, _) = pool();
    assert!(
        !judged.load_limits.candidate(of(1), FIRST),
        "at its ceiling"
    );
    assert!(!judged.load_limits.open(), "the judge closes the gate");

    let (restated, start) = pool();
    let at = start + Duration::from_secs(1);
    let loads = restated.loads(&[(0, 40_961)], at);
    restated.admitted.reported(&loads, &restated.clock, at);
    assert!(!restated.load_limits.open(), "the pass crosses it");
    let mut told = Vec::new();
    restated.admitted.uses_told(|load_limit, _, reached| {
        told.push((load_limit.used < load_limit.ceiling, reached));
    });
    assert_eq!(told, [(true, true)], "the word beside the use");
}

/// A part over the whole ceiling is judged with its own size on the mark's
/// side. Under a limit of 0.2 that reopens at 50 percent, one booked token
/// at 0.1 stands at the mark. A part of 40,960 tokens stands among the
/// tried ones at its booking: 4096.1 on either side. Taken out of that sum
/// again, the others read 0.1000000000003638, a step over their mark. At 49
/// percent the mark is 0.098, and the one token is over it.
#[test]
fn a_part_over_the_whole_ceiling_is_judged_with_its_size_on_the_marks_side() {
    for (reopen, holds) in [(50_u8, true), (49, false)] {
        let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
        let rule = LoadLimitRule {
            reopen,
            ..load_limit(&[(CostTerm::SentTokens, 0.1)], 0.2, Some(&tally))
        };
        let room = room(vec![rule], 1);
        let start = Instant::now();
        room.staffed(&room.loads(&[(0, 0)], start), start);
        let of = |tokens| Part {
            tokens,
            uncached: 0,
        };
        assert!(room.load_limits.book(of(1), FIRST), "{reopen}: one token");
        let booked = room.load_limits.book(of(40_960), FIRST);
        assert_eq!(booked, holds, "{reopen}: the others at 0.1");
    }
}

/// A host at its share is judged on two sums. Under a share of 0.75 a
/// worker bounded at 6.6 leaves the host 4.95. Five of its requests
/// weighted 0.99 stand in what the worker holds: the host is at its
/// share, and one part more is held. Worked as the room's part less the
/// host's sends, the share's bound reads a step under 0 there, and that
/// part waited. A second part beside the first waits. So it is with three
/// booked requests at 0.1 under half of 0.6, whose sum reads a step over
/// 0.3.
#[test]
fn a_host_at_its_share_is_judged_on_two_sums() {
    let of = |tokens| Part {
        tokens,
        uncached: 0,
    };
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
    // Five sends that a restate read.
    let (room, sends, start) = shared(0.75, 0.99, 6.6);
    let at = start + Duration::from_secs(1);
    for _ in 0..5 {
        room.send(&sends, 0, 1, at);
    }
    room.admitted.swept(&room.clock, at);
    assert!(room.load_limits.candidate(of(1), FIRST), "at its share");
    assert!(room.load_limits.book(of(1), FIRST), "one part over it");
    assert!(!room.load_limits.candidate(of(1), FIRST), "and no second");

    // Three parts booked since the last report.
    let (room, _, _) = shared(0.5, 0.1, 0.6);
    for _ in 0..3 {
        assert!(room.load_limits.book(of(1), FIRST), "inside its share");
    }
    assert!(room.first().0 > 0.3, "their sum reads a step over");
    assert!(room.load_limits.candidate(of(1), FIRST), "at its share");
    assert!(room.load_limits.book(of(1), FIRST), "one part over it");
    assert!(!room.load_limits.candidate(of(1), FIRST), "and no second");
}

#[test]
fn a_stale_report_and_a_worker_that_is_not_ready_leave_both_sums() {
    let room = room(vec![load_limit(&[(QUEUED, 1.0)], 4.0, None)], 2);
    let start = Instant::now();
    room.staffed(&room.loads(&[(0, 1), (1, 1)], start), start);
    assert_eq!(room.first(), (2.0, 8.0, 2));
    room.workers[1].set_status(WorkerStatus::NotReady);
    room.admitted
        .swept(&room.clock, start + Duration::from_secs(1));
    assert_eq!(
        room.first(),
        (1.0, 4.0, 1),
        "the worker that is not ready is in no sum"
    );
    room.admitted
        .swept(&room.clock, start + MAX_AGE + Duration::from_secs(1));
    assert_eq!(room.first(), (0.0, 0.0, 0), "a stale report counts nobody");
    assert_eq!(
        judge(&room.load_limits, &request(-100)),
        Some(Judged::WouldHold),
        "the gate is closed"
    );
}

#[test]
fn a_pool_is_the_workers_of_its_lists_that_stand() {
    let mut room = room(vec![load_limit(&[(QUEUED, 1.0)], 4.0, None)], 2);
    let start = Instant::now();
    room.staffed(&room.loads(&[(0, 1), (1, 1)], start), start);
    assert_eq!(room.first().2, 2);
    // The next list holds one worker of the first and one more. While
    // both lists stand the pool is their union.
    let next: Arc<[Arc<dyn Worker>]> = [
        Arc::clone(&room.workers[1]),
        ready_worker("http://worker-9:8000", MODEL),
    ]
    .into();
    let first = std::mem::replace(&mut room.workers, next);
    room.ids = room
        .workers
        .iter()
        .map(|worker| worker_id(&**worker))
        .collect();
    room.staffed(&room.loads(&[(0, 1), (1, 1)], start), start);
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
/// under the ticket's band, and its wait in the first bucket whose bound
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
        0,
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
        0,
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
    let behind = (&left, &*room.ids, cut);
    admitted.staffed(load_limits, 0, behind, Some(&loads), clock, start);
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
    let beside = (&both, &*room.ids, Some(&[1][..]));
    let (admitted, clock) = (&room.admitted, &room.clock);
    admitted.staffed(&other, 0, beside, Some(&loads), clock, start);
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
    admitted.staffed(load_limits, 0, behind, Some(&loads), clock, start);
    assert_eq!(room.first().2, 0, "the list asked last, while it stands");
    drop(left);
    admitted.swept(clock, start);
    admitted.reported(&loads, clock, start);
    // The other model's list stands, and holds the object that left.
    assert_eq!(both.len(), 2);
    assert_eq!(room.first(), (2.0, 10.0, 1), "the object a list counts");
}

/// A restate takes a member's sends out of its pool's sum behind their new
/// part. Taken, they still stand in the pool's sum: a request judged
/// between the two steps reads them twice, and never in neither.
#[test]
fn a_members_sends_stay_in_its_pools_sum_until_they_are_given_back() {
    let read = |sums: &Sums| (sums.requests.load(Relaxed), sums.tokens.load(Relaxed));
    let (member, pool) = (Sums::default(), Sums::default());
    let part = Part {
        tokens: 7,
        uncached: 0,
    };
    member.add(part);
    pool.add(part);
    let taken = member.take();
    assert_eq!((taken, read(&member)), ((1, 7), (0, 0)));
    assert_eq!(read(&pool), (1, 7), "still in the pool's sum");
    pool.less(taken);
    assert_eq!(read(&pool), (0, 0));
}

thread_local! {
    /// What a case runs between the first two words of a load limit's sums,
    /// at each read of them and at each write, and between a send's read
    /// of its table and its adds: it judges inside a restate, restates
    /// inside a judgment, or lets a member leave under a send.
    static BETWEEN: RefCell<Option<Box<dyn FnMut()>>> = const { RefCell::new(None) };
}

/// Runs the case's step, where one is set. The step is taken out while it
/// runs, so a read or a write of its own runs none.
///
/// Four places of the source call it under the test gate:
/// `LoadLimitSums::whole`, `LoadLimitSums::whole_and_sent`,
/// `LoadLimitSums::restated` and `Admitted::sent_as`. A case reaches the
/// instant between two words by those calls alone. A hook that every
/// build kept would cost each judgment and each send a load and a branch.
pub(super) fn run_the_set_step() {
    if let Some(mut step) = BETWEEN.with(RefCell::take) {
        step();
        BETWEEN.with(|between| *between.borrow_mut() = Some(step));
    }
}

/// Runs `step` between the first two words of a load limit's sums, at each
/// read and at each write of them on this thread, until the case takes it
/// back.
fn between(step: impl FnMut() + 'static) {
    BETWEEN.with(|between| *between.borrow_mut() = Some(Box::new(step)));
}

/// A removal lowers a load limit's use and its ceiling, by two writes. A
/// request judged between the two reads the sums that stood ahead of the
/// removal. The lowered use under the ceiling that stood would pass it,
/// where the pool holds it ahead of the removal and behind it.
#[test]
fn a_judgment_inside_a_removal_reads_the_sums_that_stood() {
    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    // A request adds 7 to the load limit.
    let terms = [(QUEUED, 1.0), (CostTerm::SentRequests, 7.0)];
    let room = room(vec![load_limit(&terms, 10.0, Some(&tally))], 2);
    let start = Instant::now();
    room.staffed(&room.loads(&[(0, 5), (1, 9)], start), start);
    assert_eq!(room.first(), (14.0, 20.0, 2));
    let held = Some(Judged::WouldHold);
    assert_eq!(
        judge(&room.load_limits, &request(-100)),
        held,
        "14 and 7, over 20"
    );
    // The second worker leaves. A request is judged inside each restate of
    // the pass, and at the read that sets its latch.
    room.workers[1].set_status(WorkerStatus::NotReady);
    let judged = Rc::new(RefCell::new(Vec::new()));
    let (load_limits, inside) = (Arc::clone(&room.load_limits), Rc::clone(&judged));
    between(move || {
        inside
            .borrow_mut()
            .push(judge(&load_limits, &request(-100)));
    });
    room.admitted.swept(&room.clock, start);
    drop(BETWEEN.with(RefCell::take));
    assert_eq!(
        *judged.borrow(),
        [held; 3],
        "no use under another's ceiling"
    );
    assert_eq!(room.first(), (5.0, 10.0, 1));
    assert_eq!(
        judge(&room.load_limits, &request(-100)),
        held,
        "5 and 7, over 10"
    );
}

/// A worker that leaves its pool takes its part and its limit out of the
/// sums first, and its sends since its last restate out of the pool's sum
/// behind them. A request judged between the two reads those sends still,
/// under the ceiling that counts the worker no more. The other order would
/// pass it: the lowered use under the ceiling that stood.
#[test]
fn a_judgment_inside_a_leaving_reads_the_leavers_sends_under_the_new_limit() {
    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    // A send adds 7 to the load limit, and so does a request.
    let terms = [(QUEUED, 1.0), (CostTerm::SentRequests, 7.0)];
    let mut room = room(vec![load_limit(&terms, 10.0, Some(&tally))], 2);
    let start = Instant::now();
    let loads = room.loads(&[(0, 5), (1, 2)], start);
    room.staffed(&loads, start);
    let sent = start + Duration::from_secs(1);
    room.send(&tally, 1, 100, sent);
    assert_eq!(room.first(), (14.0, 20.0, 2), "5 and 2, and one send");
    let held = Some(Judged::WouldHold);
    assert_eq!(
        judge(&room.load_limits, &request(-100)),
        held,
        "14 and 7, over 20"
    );
    // The second worker leaves: the next list holds the first alone, and
    // the list that held both falls. A request is judged inside the
    // leaving, inside the first worker's restate and at the latch's read.
    let stays: Arc<[Arc<dyn Worker>]> = room.workers[..1].iter().cloned().collect();
    drop(std::mem::replace(&mut room.workers, stays));
    room.ids.truncate(1);
    let judged = Rc::new(RefCell::new(Vec::new()));
    let (load_limits, inside) = (Arc::clone(&room.load_limits), Rc::clone(&judged));
    between(move || {
        inside
            .borrow_mut()
            .push(judge(&load_limits, &request(-100)));
    });
    room.staffed(&loads, sent);
    drop(BETWEEN.with(RefCell::take));
    assert_eq!(
        *judged.borrow(),
        [held; 3],
        "no use under another's ceiling"
    );
    assert_eq!(room.first(), (5.0, 10.0, 1));
    assert_eq!(
        judge(&room.load_limits, &request(-100)),
        held,
        "5 and 7, over 10"
    );
}

/// A send reads the table of senders and then adds its part, under no lock.
/// Its member may leave between the two, and the upkeep may pass. The send
/// still lands in the pool's sum, and in the sums of the member that left.
/// Those sums are held by every table that names the member, and they take
/// what they hold out of the pool's sum when the last of them falls. So no
/// send stays in a pool's sum behind its member.
#[test]
fn a_send_that_lands_behind_its_members_leaving_leaves_the_pools_sum() {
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
    // The send's table was the last to name the member that left: as it
    // fell, the member's sums took the send out of the pool's.
    assert_eq!(room.first(), (5.0, 10.0, 1), "no send behind its member");
    room.admitted.swept(&room.clock, start);
    assert_eq!(room.first(), (5.0, 10.0, 1));
}

/// A join raises a load limit's use and its ceiling. A judgment whose read
/// of the two a join overtakes reads them again. The use that stood under
/// the raised ceiling would pass a request that the pool holds ahead of the
/// join and behind it.
#[test]
fn a_judgment_that_a_restate_overtakes_reads_the_sums_again() {
    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let terms = [(QUEUED, 1.0), (CostTerm::SentRequests, 7.0)];
    let room = room(vec![load_limit(&terms, 10.0, Some(&tally))], 1);
    let start = Instant::now();
    room.staffed(&room.loads(&[(0, 5)], start), start);
    assert_eq!(room.first(), (5.0, 10.0, 1));
    // A worker that holds 9 of its 10 joins between the judgment's two
    // reads, as its restate writes it.
    let (load_limits, mut joins) = (Arc::clone(&room.load_limits), Some((9.0, 10.0, 0.0)));
    between(move || {
        if let Some(part) = joins.take() {
            load_limits.sums[0].restated(&mut None, Some(part));
        }
    });
    let judged = judge(&room.load_limits, &request(-100));
    drop(BETWEEN.with(RefCell::take));
    assert_eq!(judged, Some(Judged::WouldHold), "14 and 7, over 20");
    assert_eq!(room.first(), (14.0, 20.0, 2));
}

/// One report of one worker restates each load limit of its pool by a write
/// of its own, a pair each. A request judged between two of them reads one
/// load limit as the report leaves it and the other as it stood. So it may
/// pass where it fits neither the state before nor the state behind. The
/// module's rule is one load limit's, and two load limits of a pool may be
/// read one restate apart: the design reads one number a load limit, and a
/// report may be seconds old. This case pins that bound as it stands.
#[test]
fn a_judgment_between_two_load_limits_writes_reads_them_one_restate_apart() {
    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    // A request adds 7 to the first load limit and nothing to the second, which
    // reads the requests that run.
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
    room.staffed(&report(14, 12, start), start);
    let (passed, held) = (Some(Judged::Passed), Some(Judged::WouldHold));
    assert_eq!(
        judge(&room.load_limits, &request(-100)),
        held,
        "14 and 7, over 20"
    );
    // The next report lowers the first load limit to 7 and raises the second to
    // its ceiling of 20: the request fits the first then, and not the
    // second. A request is judged inside each load limit's write, at each
    // load limit's read as the latch is set, and at the log's read of the
    // second load limit, whose crossing the restate says.
    let judged = Rc::new(RefCell::new(Vec::new()));
    let (load_limits, inside) = (Arc::clone(&room.load_limits), Rc::clone(&judged));
    between(move || {
        inside
            .borrow_mut()
            .push(judge(&load_limits, &request(-100)));
    });
    let next = start + Duration::from_secs(1);
    room.admitted
        .reported(&report(7, 20, next), &room.clock, next);
    drop(BETWEEN.with(RefCell::take));
    // Inside the first load limit's write both load limits read as they
    // stood. Inside the second's the first reads 7, and the second reads 12
    // still.
    assert_eq!(*judged.borrow(), [held, passed, held, held, held]);
    assert_eq!(
        judge(&room.load_limits, &request(-100)),
        held,
        "the second, at 20"
    );
}

/// The pass that sets the latch reads a load limit's flag and its use, and
/// stores the flag where its word differs. A request may mark the load
/// limit between the read and the store: a send took the load limit to its
/// ceiling behind the pass's read. The pass stores its word over no such
/// mark: the store is an exchange from the value it read, and one that
/// fails found a mark. So a load limit that crossed at its ceiling clears
/// at its reopen mark, and not under its ceiling at the next pass.
#[test]
fn a_pass_stores_a_load_limits_flag_over_no_mark_that_a_request_set_inside_it() {
    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    // A send adds 8 to the load limit, and so does a request.
    let terms = [(QUEUED, 1.0), (CostTerm::SentRequests, 8.0)];
    let room = Rc::new(room(vec![load_limit(&terms, 20.0, Some(&tally))], 1));
    let start = Instant::now();
    room.staffed(&room.loads(&[(0, 12)], start), start);
    let (passed, held) = (Some(Judged::Passed), Some(Judged::WouldHold));
    assert_eq!(
        judge(&room.load_limits, &request(-100)),
        passed,
        "12 and 8, at 20"
    );
    // The upkeep's pass runs the step twice: at the load limit's restate,
    // and at its read as the latch is set, behind the pass's read of its
    // flag. There a send takes the load limit to its ceiling, and a request
    // finds it there and marks it.
    let (inside, mut steps) = (Rc::clone(&room), 0);
    between(move || {
        steps += 1;
        if steps == 2 {
            let send = Part {
                tokens: 0,
                uncached: 0,
            };
            inside.load_limits.since[0].add(send);
            assert_eq!(judge(&inside.load_limits, &request(-100)), held, "20 of 20");
        }
    });
    room.admitted.swept(&room.clock, start);
    drop(BETWEEN.with(RefCell::take));
    // The send ends, and the next pass reads the load limit under its ceiling.
    room.load_limits.since[0].less((1, 0));
    room.admitted.swept(&room.clock, start);
    assert_eq!(room.first(), (12.0, 20.0, 1));
    let judged = judge(&room.load_limits, &request(-100));
    assert_eq!(judged, held, "12, over the reopen mark of 10");
}

/// A pass stores each load limit's flag and writes the latch behind them
/// all. A request may mark a load limit between the two: it read the load
/// limit at its ceiling, by a send that a restate was taking out. The pass
/// opens the latch over no such mark: behind its open it reads the flags
/// once more, and closes the latch where one is set. So a request behind
/// the mark is held, as the one that marked was, and as the next pass holds
/// it.
#[test]
fn a_pass_opens_the_latch_over_no_mark_that_a_request_set_inside_it() {
    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    // A send adds 8 to the first load limit, and so does a request. The second
    // load limit stands far under its ceiling.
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
    assert_eq!(
        judge(&room.load_limits, &request(-100)),
        passed,
        "12 and 8, at 20"
    );
    // The upkeep's pass runs the step four times: at each load limit's
    // restate, and at each load limit's read as the latch is set. The
    // fourth is the second load limit's read: the first load limit's flag
    // is stored clear, and the latch is not written yet. There a request
    // reads the first load limit with a send that a restate takes out
    // behind the read: it finds the load limit at its ceiling, and it marks
    // it.
    let (inside, mut steps) = (Rc::clone(&room), 0);
    between(move || {
        steps += 1;
        if steps == 4 {
            let send = Part {
                tokens: 0,
                uncached: 0,
            };
            inside.load_limits.since[0].add(send);
            assert_eq!(judge(&inside.load_limits, &request(-100)), held, "20 of 20");
            inside.load_limits.since[0].less((1, 0));
        }
    });
    room.admitted.swept(&room.clock, start);
    drop(BETWEEN.with(RefCell::take));
    assert_eq!(room.first(), (12.0, 20.0, 1), "under its ceiling again");
    let judged = judge(&room.load_limits, &request(-100));
    assert_eq!(judged, held, "the latch is closed over the mark");
    room.admitted.swept(&room.clock, start);
    let judged = judge(&room.load_limits, &request(-100));
    assert_eq!(judged, held, "12, over the reopen mark of 10");
}

/// A load limit is crossed from the moment its use reaches its ceiling, and
/// the pass that restates it sets the latch behind every restate. A request
/// judged between the two finds the load limit at its ceiling. It does not
/// fit, though it adds nothing to that load limit, and it marks the load
/// limit crossed for the requests behind it.
#[test]
fn a_request_that_finds_a_load_limit_at_its_ceiling_does_not_fit_it() {
    let room = room(vec![load_limit(&[(QUEUED, 1.0)], 4.0, None)], 1);
    let start = Instant::now();
    room.staffed(&room.loads(&[(0, 1)], start), start);
    assert_eq!(
        judge(&room.load_limits, &request(-100)),
        Some(Judged::Passed)
    );
    // The worker's part reaches its limit, as its restate writes it,
    // and no pass has set the latch yet.
    room.load_limits.sums[0].restated(&mut Some((1.0, 4.0, 0.0)), Some((4.0, 4.0, 0.0)));
    assert_eq!(
        room.load_limits.latch.load(Relaxed),
        0,
        "the latch is the pass's"
    );
    assert_eq!(
        judge(&room.load_limits, &request(-100)),
        Some(Judged::WouldHold)
    );
    assert_ne!(
        room.load_limits.latch.load(Relaxed),
        0,
        "marked for the next"
    );
}

/// A load limit that counts no worker has no room. A pool's last worker leaves,
/// and a request judged ahead of the pass's latch finds the load limit with
/// nobody. It is counted as one the admission would hold, as every request
/// behind the latch is. This build holds no request: it is placed at once
/// all the same. The request makes no mark: an empty load limit's crossing is
/// its pass's word, which the load limit's first counted worker ends.
#[test]
fn a_request_that_finds_its_pool_emptied_has_no_room_ahead_of_the_latch() {
    let room = room(vec![load_limit(&[(QUEUED, 1.0)], 4.0, None)], 1);
    let start = Instant::now();
    room.staffed(&room.loads(&[(0, 1)], start), start);
    assert_eq!(
        judge(&room.load_limits, &request(-100)),
        Some(Judged::Passed)
    );
    // The worker's part leaves the sums, as its restate writes it, and no
    // pass has set the latch yet.
    room.load_limits.sums[0].restated(&mut Some((1.0, 4.0, 0.0)), None);
    assert_eq!(
        judge(&room.load_limits, &request(-100)),
        Some(Judged::WouldHold)
    );
    assert_eq!(
        room.load_limits.latch.load(Relaxed),
        0,
        "the latch is the pass's"
    );
}

/// A load limit is crossed while it counts no worker, and its first worker
/// ends that crossing: the load limit is open under its ceiling, though
/// over its reopen mark. That mark clears a crossing by use alone. A pool
/// whose reports all grew stale counts nobody, and the next report is its
/// first worker again.
#[test]
fn a_pools_first_worker_ends_the_crossing_of_an_empty_pool() {
    // The ceiling is 4 and the reopen mark 2.
    let room = room(vec![load_limit(&[(QUEUED, 1.0)], 4.0, None)], 1);
    let start = Instant::now();
    let judged = || judge(&room.load_limits, &request(-100));
    assert_eq!(judged(), Some(Judged::WouldHold), "nobody is counted");
    room.staffed(&room.loads(&[(0, 3)], start), start);
    assert_eq!(room.first(), (3.0, 4.0, 1));
    assert_eq!(judged(), Some(Judged::Passed), "under its ceiling");
    let stale = start + MAX_AGE + Duration::from_secs(1);
    room.admitted.swept(&room.clock, stale);
    assert_eq!(room.first(), (0.0, 0.0, 0));
    assert_eq!(judged(), Some(Judged::WouldHold), "nobody is counted");
    let fresh = room.loads(&[(0, 3)], stale);
    room.admitted.reported(&fresh, &room.clock, stale);
    assert_eq!(judged(), Some(Judged::Passed), "under its ceiling again");
}

/// A request that finds a load limit at its ceiling books nothing
/// ([`LoadLimits::book`]), though it adds nothing to that load limit, and
/// it marks the load limit crossed for the requests behind it. No part
/// stays on the load limits.
#[test]
fn a_request_that_finds_a_load_limit_at_its_ceiling_books_nothing() {
    let room = room(vec![load_limit(&[(QUEUED, 1.0)], 4.0, None)], 1);
    let start = Instant::now();
    room.staffed(&room.loads(&[(0, 1)], start), start);
    let part = Part::of(&request(-100));
    assert!(room.load_limits.book(part, FIRST), "under its ceiling");
    room.load_limits.unbook(part, FIRST);
    // The worker's part reaches its limit, as its restate writes it,
    // and no pass has set the latch yet.
    room.load_limits.sums[0].restated(&mut Some((1.0, 4.0, 0.0)), Some((4.0, 4.0, 0.0)));
    assert_eq!(
        room.load_limits.latch.load(Relaxed),
        0,
        "the latch is the pass's"
    );
    assert!(
        !room.load_limits.book(part, FIRST),
        "the load limit is at its ceiling"
    );
    assert_ne!(
        room.load_limits.latch.load(Relaxed),
        0,
        "marked for the next"
    );
    assert_eq!(room.first(), (4.0, 4.0, 1), "nothing stays booked");
}

/// A load limit that counts no worker has no room. A pool's last worker
/// leaves, and a request that books ahead of the pass's latch finds the
/// load limit with nobody: it books nothing there, on a load limit that
/// prices its send and on one that does not. It makes no mark, as a
/// judgment makes none: an empty load limit's crossing is its pass's word,
/// which the load limit's first counted worker ends.
#[test]
fn a_request_that_finds_its_pool_emptied_books_nothing() {
    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let load_limits = vec![
        load_limit(&[(QUEUED, 1.0)], 4.0, None),
        load_limit(&[(CostTerm::SentRequests, 1.0)], 4.0, Some(&tally)),
    ];
    let room = room(load_limits, 1);
    let start = Instant::now();
    room.staffed(&room.loads(&[(0, 1)], start), start);
    let part = Part::of(&request(-100));
    assert!(room.load_limits.book(part, FIRST), "under both ceilings");
    room.load_limits.unbook(part, FIRST);
    // The worker's part leaves both load limits' sums, as its restates write
    // it, and no pass has set the latch yet.
    room.load_limits.sums[0].restated(&mut Some((1.0, 4.0, 0.0)), None);
    room.load_limits.sums[1].restated(&mut Some((0.0, 4.0, 0.0)), None);
    assert_eq!(
        room.load_limits.latch.load(Relaxed),
        0,
        "the latch is the pass's"
    );
    assert!(!room.load_limits.book(part, FIRST), "nobody is counted");
    assert_eq!(
        room.load_limits.latch.load(Relaxed),
        0,
        "and so is the mark"
    );
    let mut used = Vec::new();
    room.admitted.uses(|load_limit| used.push(load_limit.used));
    assert_eq!(
        used,
        [0.0, 0.0],
        "nothing stays booked on either load limit"
    );
}

/// A removal lowers a load limit's use and its ceiling, by two writes. A part
/// booked between the two is judged by the sums that stood ahead of the
/// removal, as a judgment is: the lowered use under the ceiling that stood
/// would book a part the pool holds neither ahead of the removal nor
/// behind it. No part stays on the load limits.
#[test]
fn a_booking_inside_a_removal_reads_the_sums_that_stood() {
    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    // A request adds 7 to the load limit.
    let terms = [(QUEUED, 1.0), (CostTerm::SentRequests, 7.0)];
    let room = room(vec![load_limit(&terms, 10.0, Some(&tally))], 2);
    let start = Instant::now();
    room.staffed(&room.loads(&[(0, 5), (1, 9)], start), start);
    assert_eq!(room.first(), (14.0, 20.0, 2));
    let part = Part::of(&request(-100));
    assert!(!room.load_limits.book(part, FIRST), "14 and 7, over 20");
    // The second worker leaves. A part is booked inside each restate of
    // the pass, and at the read that sets its latch.
    room.workers[1].set_status(WorkerStatus::NotReady);
    let booked = Rc::new(RefCell::new(Vec::new()));
    let (load_limits, inside) = (Arc::clone(&room.load_limits), Rc::clone(&booked));
    between(move || inside.borrow_mut().push(load_limits.book(part, FIRST)));
    room.admitted.swept(&room.clock, start);
    drop(BETWEEN.with(RefCell::take));
    assert_eq!(
        *booked.borrow(),
        [false; 3],
        "no use under another's ceiling"
    );
    assert_eq!(room.first(), (5.0, 10.0, 1), "nothing stays booked");
    assert!(!room.load_limits.book(part, FIRST), "5 and 7, over 10");
}

/// A part is tried ahead of its judgment, and a part that is tried is in no
/// load limit's use. A request that books while another's part is tried is
/// held back by that part, and finds no load limit at its ceiling by it: it
/// marks none. Neither part fits here and each is taken back, so the load
/// limit stands open under what its workers hold. Read as booked, the first
/// part would cross the load limit for the second: 14 and 7 and 7 of 20.
#[test]
fn a_part_that_is_tried_holds_back_a_booking_and_marks_no_load_limit() {
    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    // A request adds 7 to the load limit.
    let terms = [(QUEUED, 1.0), (CostTerm::SentRequests, 7.0)];
    let room = room(vec![load_limit(&terms, 10.0, Some(&tally))], 2);
    let start = Instant::now();
    room.staffed(&room.loads(&[(0, 5), (1, 9)], start), start);
    assert_eq!(room.first(), (14.0, 20.0, 2));
    assert_eq!(room.load_limits.latch.load(Relaxed), 0, "14 of 20");
    let part = Part::of(&request(-100));
    // A second request books inside the first one's judgment.
    let booked = Rc::new(RefCell::new(Vec::new()));
    let (load_limits, inside) = (Arc::clone(&room.load_limits), Rc::clone(&booked));
    between(move || inside.borrow_mut().push(load_limits.book(part, FIRST)));
    assert!(!room.load_limits.book(part, FIRST), "14 and 7, over 20");
    drop(BETWEEN.with(RefCell::take));
    assert_eq!(*booked.borrow(), [false], "held back by the part tried");
    assert_eq!(
        room.load_limits.latch.load(Relaxed),
        0,
        "no load limit at its ceiling"
    );
    assert_eq!(room.first(), (14.0, 20.0, 2), "no part stays");
}

/// No pass reads a part that is tried. A pass inside a booking's judgment
/// finds the load limit under its ceiling, by what its workers hold, and
/// leaves the latch open. Read as booked, a part that is taken back the
/// next instant would cross the load limit for that pass: 14 and 7 of 20.
#[test]
fn a_pass_reads_no_part_that_is_tried() {
    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    // A request adds 7 to the load limit.
    let terms = [(QUEUED, 1.0), (CostTerm::SentRequests, 7.0)];
    let room = room(vec![load_limit(&terms, 10.0, Some(&tally))], 2);
    let start = Instant::now();
    room.staffed(&room.loads(&[(0, 5), (1, 9)], start), start);
    assert_eq!(room.first(), (14.0, 20.0, 2));
    let part = Part::of(&request(-100));
    let load_limits = Arc::clone(&room.load_limits);
    between(move || load_limits.latched());
    assert!(!room.load_limits.book(part, FIRST), "14 and 7, over 20");
    drop(BETWEEN.with(RefCell::take));
    assert_eq!(
        room.load_limits.latch.load(Relaxed),
        0,
        "the pass read 14 of 20"
    );
    assert_eq!(room.first(), (14.0, 20.0, 2), "no part stays");
}

/// A pool between two lists of its host is no pool with no worker. The
/// list that was asked falls, the pass finds no list of the pool, and the
/// load limits count nobody. The pool keeps the count its last list left, and
/// says once a pass that no list stands. A list that stands empty is the
/// pool with no worker.
#[test]
fn a_pool_between_two_lists_keeps_its_count_and_says_so_once_a_pass() {
    let mut room = room(vec![load_limit(&[(QUEUED, 1.0)], 4.0, None)], 2);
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

/// Load limits no request asked count no worker: a ticket that waits across
/// a pushed document stands on such load limits. A whole pass says of them
/// what it says of a pool between two lists, once: one ticket's turn has a
/// list asked. The word ends where a list is asked. A pool never asked
/// beside one that was says none: no request of its model asks it.
#[test]
fn load_limits_no_request_asked_say_once_a_pass_that_no_list_stands() {
    let room = room(vec![load_limit(&[(QUEUED, 1.0)], 4.0, None)], 2);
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
        ..load_limit(&[(QUEUED, 1.0)], 4.0, None)
    };
    let room = self::room(vec![load_limit(&[(QUEUED, 1.0)], 4.0, None), other], 2);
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

/// A load limit of the encoders closes nothing while its pool holds no list
/// with a worker: no list of it was asked, the list that stands is empty,
/// or none stands between two. Beside a prefills' load limit with room the
/// latch is open and a part fits, and that pool says neither word of the
/// file of tickets. Over a list that holds a worker the load limit gates. Its
/// flag clears with its list: at its next list the load limit is open while
/// its use is under its ceiling, above its reopen mark too.
#[test]
fn a_load_limit_of_the_encoders_closes_nothing_while_its_pool_holds_no_worker() {
    let encoders = LoadLimitRule {
        pool: LoadLimits::ENCODERS,
        ..load_limit(&[(QUEUED, 1.0)], 4.0, None)
    };
    let room = room(vec![load_limit(&[(QUEUED, 1.0)], 4.0, None), encoders], 2);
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
            pool,
            (list, &ids, None),
            Some(loads),
            clock,
            start,
        );
    };
    let closes_nothing = |why: &str| {
        assert!(
            room.load_limits.open() && fits(&room.load_limits, part),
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

    // A list with one encoder: the load limit gates, and is crossed at its
    // ceiling.
    let one = list(10, 1);
    asked(&one, &reports(&[(&one[0], 4)]));
    assert!(!room.load_limits.open(), "four wait where four fit");

    // No list of the encoders stands: the flag clears with the list.
    drop((empty, one));
    room.admitted.swept(&room.clock, start);
    closes_nothing("between two lists of the encoders");
    room.admitted.swept(&room.clock, start);
    closes_nothing("and at each later pass");

    // The next list's encoder reports three: over the reopen mark of two,
    // and under the ceiling of four.
    let next = list(20, 1);
    asked(&next, &reports(&[(&next[0], 3)]));
    assert!(
        room.load_limits.open() && fits(&room.load_limits, part),
        "under its ceiling the load limit is open at its next list"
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
