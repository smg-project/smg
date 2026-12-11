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
    booked::Key, percent_of, AdmissionCount, AdmissionResult, Admitted, BandEntries, Hold, Judged,
    LoadLimitRule, LoadLimits, OwnLimit, Part, TicketEnd, DECODES, ENDS, FIRST,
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
mod drift;
mod follows;
mod interleaved;
mod limited;
pub(super) mod look;
mod measure;
mod reserved;
mod shared;
mod signals;
mod window;

pub(super) use interleaved::run_the_crossing_step;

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
        judge(&room.load_limits, &request(-100))
    };
    room.staffed(&room.loads(&[(0, 1)], start), start);
    assert_eq!(
        judge(&room.load_limits, &request(-100)),
        Some(Judged::Passed)
    );
    assert_eq!(judged(4, 1), Some(Judged::WouldHold), "at its limit");
    assert_eq!(
        judged(3, 2),
        Some(Judged::WouldHold),
        "over its reopen mark"
    );
    assert_eq!(judged(2, 3), Some(Judged::Passed), "at its reopen mark");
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
            room.load_limits.open()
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

/// A load within the slack of a mark is at it. One worker is bounded at
/// 2.97, and each queued request weighs 0.99: three of them read a step
/// under 2.97, and the worker is overloaded all the same. With two it is
/// back: under its mark, which is its reopen mark too.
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
        judge(&room.load_limits, &request(-100))
    };
    room.staffed(&room.loads(&[(0, 3)], start), start);
    let picked = (room.ids[0], 0);
    let member = room.admitted.member_of(&room.load_limits, 0, picked);
    let (member, _) = member.expect("a counted worker");
    let ((load, _), bound) = member.stated[0].read();
    assert!(load < bound, "{load} reads under {bound}");
    assert_eq!(
        judge(&room.load_limits, &request(-100)),
        Some(Judged::WouldHold),
        "three requests of 0.99 are at 2.97"
    );
    assert_eq!(judged(2, 1), Some(Judged::Passed), "under its mark");
    assert_eq!(judged(3, 2), Some(Judged::WouldHold), "at it again");
}

/// Under a share the same holds: both sides of the test stand at the scale
/// of the mark. A host keeps a half of a worker bounded at 2.97, and has
/// sent it nothing. Three queued requests of 0.99 read a step under 2.97:
/// the worker's whole load is at its mark, so it is overloaded for this
/// host too. With two it has room.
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
        judge(&room.load_limits, &request(-100))
    };
    room.staffed(&room.loads(&[(0, 3)], start), start);
    assert_eq!(
        judge(&room.load_limits, &request(-100)),
        Some(Judged::WouldHold),
        "three requests of 0.99 are at 2.97, whatever the share"
    );
    assert_eq!(judged(2, 1), Some(Judged::Passed), "under its mark");
    assert_eq!(judged(3, 2), Some(Judged::WouldHold), "at it again");
}

/// A host's own side is read at the scale of the mark too. A host keeps a
/// half of a worker bounded at 5.94: its share is 2.97. Each of its own
/// sends weighs 0.99. Two leave the worker room for it, and three read a
/// step under 2.97: the host is at its share.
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

/// A request is judged alike by a turn, by the latch alone and by a look
/// ([`LoadLimits::book`], [`LoadLimits::open`], [`LoadLimits::candidate`]).
/// Over load limits on which no turn is out, the three give the same
/// answer, leave the same latch and the same use, and count alike: a
/// request of an admission that keeps no booking is judged as one that
/// takes a turn, and a look says what the turn behind it would. No number
/// of the part is read: a worker under its mark takes the next request
/// whatever its size, and a worker at its mark takes none.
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

/// A look judges beside every turn that is out, and writes no count
/// ([`LoadLimits::candidate`]): one request goes for each worker that has
/// room. A second look says what the first said, and the turn behind a
/// look that said yes stands. A turn is no load on a worker.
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

/// The sized look sets a part over a load limit's whole cap against the worker's reopen mark:
/// the part's own size stands on no side of the compare. A turn sizes nothing.
#[test]
fn a_part_over_the_whole_cap_fits_a_worker_at_its_reopen_mark() {
    let of = |tokens| Part {
        tokens,
        uncached: 0,
    };
    let waited = |rule: LoadLimitRule, queued: i32| {
        let room = room(vec![rule], 1);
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

/// A share's mark is the load and the share of the mark, two sums and no difference: five sends
/// at 0.99 reach three quarters of 6.6, and three picks at a tenth reach half of 0.6, where their
/// sum reads a step over.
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
    assert_eq!(
        room.first(),
        (1.0, 4.0, 1),
        "the worker that is not ready is counted no more"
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

/// A send reads the table of senders and then adds its part, under no lock.
/// Its member may leave between the two, and the upkeep may pass. The send
/// still lands on the member that left, whose tallies take the part. No
/// load limit counts that member any more: the part moves no count, and
/// nothing of it is told. So no send stands among the counted workers'
/// loads behind its member.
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

/// One report of one worker restates the worker under each load limit of
/// its pool, and writes the worker's word once, behind them all. So a
/// request judged inside the restate reads the worker as the report before
/// left it, and the next one as this report leaves it. None reads one load
/// limit as the report leaves it and the other as it stood: none passes
/// where the worker has room neither ahead of the report nor behind it.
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
    let (member, _) = room
        .admitted
        .member_of(&room.load_limits, 0, (room.ids[0], 0))
        .expect("the worker is a member of its pool");
    assert_eq!(member.over.load(Relaxed), super::over_bit(0, 0));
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
        member.over.load(Relaxed),
        super::over_bit(1, 0),
        "the word, written once"
    );
    assert_eq!(
        judge(&room.load_limits, &request(-100)),
        held,
        "the second, at 20"
    );
}

/// A send that lands inside its worker's restate, behind what the restate
/// states and ahead of its read of what the host put on the worker, is
/// read twice and never in neither: the send judges the worker by the
/// restate's words, and the restate reads the send. So a worker that a
/// send brought to its mark stays overloaded behind that restate. It has
/// room again at its reopen mark, and not under its mark at its next
/// restate.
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

/// A restate judges a worker under each load limit of its pool, and writes
/// the worker's word behind them all. A send may mark the worker between
/// the two: it lands behind the restate's read of what the host put on the
/// worker. The restate writes its word over no such mark: the write is an
/// exchange from the word it read, and one that fails found a mark, which
/// stands beside the restate's word. So a request behind the mark would
/// be held, as the one that the send's own judgment held, and as the
/// worker's next restate holds it.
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

/// A worker is overloaded from the restate that reads its load at its
/// mark. The restate writes the worker's word, which takes the worker out
/// of those that have room, and its pass sets the latch behind every
/// restate. A request behind the pass would be held, though it adds
/// nothing to that load limit.
#[test]
fn a_request_that_finds_a_load_limit_at_its_ceiling_does_not_fit_it() {
    let room = room(vec![load_limit(&[(QUEUED, 1.0)], 4.0, None)], 1);
    let start = Instant::now();
    room.staffed(&room.loads(&[(0, 1)], start), start);
    let (member, _) = room
        .admitted
        .member_of(&room.load_limits, 0, (room.ids[0], 0))
        .expect("the worker is a member of its pool");
    let free = || room.load_limits.pools[0].free[0].load(Relaxed);
    assert_eq!(
        (member.over.load(Relaxed), free()),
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
        (member.over.load(Relaxed), free()),
        (super::over_bit(0, 0), 0),
        "the worker's word, and nobody has room"
    );
    let ((used, _), cap) = member.stated[0].read();
    assert_eq!((used, cap), (4.0, 4.0), "what the restate stated");
    assert_ne!(
        room.load_limits.latch.load(Relaxed),
        0,
        "the pass closed the latch"
    );
    assert_eq!(
        judge(&room.load_limits, &request(-100)),
        Some(Judged::WouldHold)
    );
}

/// A pool that counts no worker has nobody with room. A pool's one worker
/// is not ready, and its restate says that no load limit counts it: a
/// request behind the pass is counted as one the admission would hold.
/// This build holds no request: it is placed at once all the same. The
/// crossing of a pool with nobody is its pass's word, which the pool's
/// first counted worker ends.
#[test]
fn a_request_that_finds_its_pool_emptied_has_no_room() {
    let room = room(vec![load_limit(&[(QUEUED, 1.0)], 4.0, None)], 1);
    let start = Instant::now();
    room.staffed(&room.loads(&[(0, 1)], start), start);
    assert_eq!(
        judge(&room.load_limits, &request(-100)),
        Some(Judged::Passed)
    );
    let (member, _) = room
        .admitted
        .member_of(&room.load_limits, 0, (room.ids[0], 0))
        .expect("the worker is a member of its pool");
    // The worker is not ready: its restate counts it no more.
    room.workers[0].set_status(WorkerStatus::NotReady);
    room.admitted.swept(&room.clock, start);
    assert_eq!(member.over.load(Relaxed), super::uncounted_bit(0));
    assert_eq!(room.load_limits.pools[0].free[0].load(Relaxed), 0);
    assert_eq!(room.first(), (0.0, 0.0, 0), "nobody is counted");
    assert_eq!(
        judge(&room.load_limits, &request(-100)),
        Some(Judged::WouldHold)
    );
}

/// No request passes while a load limit counts no worker. Its first counted
/// worker has room where it stands under its limit, though over its reopen
/// mark: that mark is the way back of a worker that stood over its limit,
/// and of no other. A pool whose reports all grew stale counts nobody, and
/// the next report counts its first worker again.
#[test]
fn a_pools_first_worker_has_room_under_its_limit_though_over_its_reopen_mark() {
    // The limit is 4 and the reopen mark 2.
    let room = room(vec![load_limit(&[(QUEUED, 1.0)], 4.0, None)], 1);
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

/// A request that finds its pool's one worker at its mark takes no turn
/// ([`LoadLimits::book`]), though it adds nothing to that load limit: the
/// turn it counted is taken back, and nothing of it stays on the load
/// limits.
#[test]
fn a_request_that_finds_a_load_limit_at_its_ceiling_takes_no_turn() {
    let room = room(vec![load_limit(&[(QUEUED, 1.0)], 4.0, None)], 1);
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

/// A pool that counts no worker has nobody with room. A pool's one worker
/// is not ready, and a request finds the pool with nobody: it takes no
/// turn there, under a load limit that prices its send and under one that
/// does not.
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

/// A turn counts ahead of its judgment, and is judged behind its own
/// count. Two requests come together to a pool where one worker has room:
/// the second counts its turn inside the first one's, and reads both
/// counts. One turn stands and never both, and the turn that does not
/// stand is taken back. A turn is no load on a worker: it sets no worker's
/// mark.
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
    assert_eq!(room.load_limits.latch.load(Relaxed), 0);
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
    assert_ne!(room.load_limits.latch.load(Relaxed), 0, "nobody is left");
    assert_eq!(room.first(), (15.0, 20.0, 2), "a turn is no load");
    room.load_limits.unbook(FIRST);
    assert_eq!(room.load_limits.latch.load(Relaxed), 0, "the turn ended");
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
/// file of tickets. Over a list that holds a worker the load limit gates. An
/// encoder's word goes with its list: the next list's encoder has room while
/// its load is under its limit, above its reopen mark too.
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

    // A list with one encoder: the load limit gates, and the encoder is
    // overloaded at its limit.
    let one = list(10, 1);
    asked(&one, &reports(&[(&one[0], 4)]));
    assert!(!room.load_limits.open(), "four wait where four fit");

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

/// A send whose request's part stood on its picked worker reaches every
/// load limit that counts that worker. Two admissions count one worker
/// here. A request of the first is picked for it: its part stands on the
/// first admission's member alone. Its send moves that part among the
/// member's sends, and the second admission's member takes the send as it
/// takes any send to its worker. A send that booked nothing reaches both.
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
    for room in &rooms {
        admitted.staffed(room, 0, (&workers, &*ids, None), None, &clock, now);
    }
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
    assert_eq!(
        loads(),
        [[1.0], [0.0]],
        "the pick stands on its own admission's member"
    );
    assert!(admitted.sent_booked(key, FIRST, (ids[0], 0), (part, None)));
    assert_eq!(
        loads(),
        [[1.0], [1.0]],
        "the other admission's member takes the send"
    );
    admitted.sent(ids[0], 0, part);
    assert_eq!(
        loads(),
        [[2.0], [2.0]],
        "a send that booked nothing reaches both"
    );
}
